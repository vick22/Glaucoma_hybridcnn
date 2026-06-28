"""
Training Engine:
  - train_epoch  : 1 epoch dengan Mixup + CutMix
  - evaluate     : evaluasi dengan AUC, Se@Sp0.85, Acc
  - run_kfold    : 5-fold CV dengan 3-phase training + SWA
  - evaluate_tta : 5-Fold × 5-TTA ensemble evaluation
"""
import os, sys, time
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.optim.swa_utils import AveragedModel, SWALR, update_bn
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (N_FOLDS, SEED, BATCH_SIZE, LABEL_SMOOTHING,
                    EPOCHS_FROZEN, LR_FROZEN, WD,
                    EPOCHS_UNFROZEN, LR_BACKBONE, LR_HEAD, PATIENCE, GRAD_CLIP,
                    EPOCHS_SWA, LR_SWA, MIXUP_ALPHA, CUTMIX_ALPHA, MIX_PROB,
                    TTA_PHASES)
from src.dataset import RIMONEDataset, get_transforms
from src.model import GlaucomaNet
from src.metrics import compute_metrics

# ── Device ────────────────────────────────────────────────────
if torch.cuda.is_available():
    DEVICE = torch.device('cuda')
elif torch.backends.mps.is_available():
    DEVICE = torch.device('mps')
else:
    DEVICE = torch.device('cpu')
print(f'Device: {DEVICE}')

USE_AMP = DEVICE.type == 'cuda'


def _autocast():
    if USE_AMP:
        return torch.amp.autocast('cuda')
    import contextlib
    return contextlib.nullcontext()


# ── Augmentation ──────────────────────────────────────────────
def mixup(imgs, labels, alpha=MIXUP_ALPHA):
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(imgs.size(0), device=imgs.device)
    return lam * imgs + (1 - lam) * imgs[idx], labels, labels[idx], lam


def cutmix(imgs, labels, alpha=CUTMIX_ALPHA):
    lam = np.random.beta(alpha, alpha)
    B, C, H, W = imgs.shape
    idx = torch.randperm(B, device=imgs.device)
    cx, cy = np.random.randint(W), np.random.randint(H)
    bw = int(W * np.sqrt(1 - lam)); bh = int(H * np.sqrt(1 - lam))
    x1, x2 = max(0, cx - bw // 2), min(W, cx + bw // 2)
    y1, y2 = max(0, cy - bh // 2), min(H, cy + bh // 2)
    imgs = imgs.clone()
    imgs[:, :, y1:y2, x1:x2] = imgs[idx, :, y1:y2, x1:x2]
    lam = 1 - (x2 - x1) * (y2 - y1) / (W * H)
    return imgs, labels, labels[idx], lam


# ── Train One Epoch ───────────────────────────────────────────
def train_epoch(model, loader, optimizer, criterion, scheduler):
    model.train()
    scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)
    loss_sum, n, nan_skip = 0.0, 0, 0

    for imgs, labels in loader:
        imgs   = imgs.to(DEVICE)
        labels = labels.to(DEVICE).long()

        r = np.random.rand()
        if r < MIX_PROB:
            imgs2, ya, yb, lam = mixup(imgs, labels)
        elif r < MIX_PROB * 2:
            imgs2, ya, yb, lam = cutmix(imgs, labels)
        else:
            imgs2, ya, yb, lam = imgs, labels, labels, 1.0

        optimizer.zero_grad()
        with _autocast():
            logits = model(imgs2)
            if torch.any(torch.isnan(logits)):
                nan_skip += 1; continue
            loss = lam * criterion(logits, ya) + (1 - lam) * criterion(logits, yb)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        scaler.step(optimizer); scaler.update()
        optimizer.zero_grad(); scheduler.step()

        loss_sum += loss.item() * imgs.size(0)
        n        += imgs.size(0)

    if nan_skip:
        print(f'  ⚠️  Skipped {nan_skip} NaN batches')
    return loss_sum / max(n, 1)


# ── Evaluate ──────────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    probs, labs = [], []
    for imgs, labels in loader:
        with _autocast():
            logits = model(imgs.to(DEVICE))
        logits = torch.nan_to_num(logits, nan=0.0)
        probs.extend(torch.softmax(logits, 1)[:, 1].cpu().numpy())
        labs.extend(labels.numpy())
    return compute_metrics(np.array(labs), np.array(probs))


# ── TTA Ensemble ──────────────────────────────────────────────
@torch.no_grad()
def evaluate_tta(models, split_dir, phase='test', num_workers=0):
    """5-Fold × 5-TTA ensemble evaluation."""
    all_fold_probs = []
    labels_ref = None

    for fold_idx, model in enumerate(models):
        model = model.to(DEVICE); model.eval()
        fold_probs = []

        for tp in TTA_PHASES:
            ds  = RIMONEDataset(split_dir, phase, get_transforms(tp), verbose=False)
            ldr = DataLoader(ds, BATCH_SIZE, shuffle=False,
                             num_workers=num_workers,
                             pin_memory=(DEVICE.type == 'cuda'))
            if labels_ref is None:
                labels_ref = ds.labels
            probs = []
            for imgs, _ in ldr:
                with _autocast():
                    logits = model(imgs.to(DEVICE))
                logits = torch.nan_to_num(logits, nan=0.0)
                probs.extend(torch.softmax(logits, 1)[:, 1].cpu().numpy())
            fold_probs.append(probs)

        fold_avg = np.mean(fold_probs, axis=0)
        all_fold_probs.append(fold_avg)
        fm = compute_metrics(labels_ref, fold_avg)
        print(f'  Fold {fold_idx+1} (5-TTA) | '
              f'AUC={fm["AUC"]:.4f} Se={fm["Se@Sp0.85"]:.4f} Acc={fm["Acc"]:.4f}')

    y_prob = np.mean(all_fold_probs, axis=0)
    return compute_metrics(labels_ref, y_prob), labels_ref, y_prob


# ── 5-Fold Training ───────────────────────────────────────────
def run_kfold(split_dir, ckpt_dir, split_name='random', num_workers=0):
    """
    5-Fold Cross Validation:
      Phase 1: Frozen backbone
      Phase 2: Full fine-tune (layer-wise LR)
      Phase 3: SWA
    """
    os.makedirs(ckpt_dir, exist_ok=True)
    torch.manual_seed(SEED); np.random.seed(SEED)

    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    full_ds   = RIMONEDataset(split_dir, 'train', get_transforms('train'))
    labels    = full_ds.labels
    skf       = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)

    trained_models, fold_results = [], []
    t0 = time.time()

    for fold, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(len(labels)), labels)):
        print(f'\n{"="*55}\n  FOLD {fold+1}/{N_FOLDS} [{split_name.upper()}]\n{"="*55}')

        # DataLoaders
        fl  = labels[tr_idx]; cnt = np.bincount(fl)
        sw  = torch.FloatTensor((1.0 / cnt)[fl])
        sampler = WeightedRandomSampler(sw, len(sw), replacement=True)
        tr_loader = DataLoader(Subset(full_ds, tr_idx), BATCH_SIZE, sampler=sampler,
                               num_workers=num_workers, pin_memory=(DEVICE.type == 'cuda'))
        va_ds = RIMONEDataset(split_dir, 'train', get_transforms('test'), verbose=False)
        va_loader = DataLoader(Subset(va_ds, va_idx), BATCH_SIZE, shuffle=False,
                               num_workers=num_workers, pin_memory=(DEVICE.type == 'cuda'))

        model = GlaucomaNet(pretrained=True).to(DEVICE)
        best_auc, best_state, pat = 0.0, None, 0

        # Phase 1: Frozen
        model.freeze_backbone()
        opt = AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                    lr=LR_FROZEN, weight_decay=WD)
        sch = OneCycleLR(opt, LR_FROZEN, steps_per_epoch=len(tr_loader),
                         epochs=EPOCHS_FROZEN)
        print(f'\nPhase 1 — Frozen ({EPOCHS_FROZEN} epochs)')
        for ep in range(EPOCHS_FROZEN):
            loss = train_epoch(model, tr_loader, opt, criterion, sch)
            vm   = evaluate(model, va_loader)
            if vm['AUC'] > best_auc:
                best_auc   = vm['AUC']
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            print(f'  Ep{ep+1:02d} | loss={loss:.4f} | AUC={vm["AUC"]:.4f} acc={vm["Acc"]:.3f}')

        # Phase 2: Full fine-tune
        model.unfreeze_all()
        opt = AdamW(model.get_param_groups(LR_BACKBONE, LR_HEAD, WD))
        sch = OneCycleLR(opt, LR_HEAD, steps_per_epoch=len(tr_loader),
                         epochs=EPOCHS_UNFROZEN)
        print(f'\nPhase 2 — Full fine-tune ({EPOCHS_UNFROZEN} epochs, patience={PATIENCE})')
        for ep in range(EPOCHS_UNFROZEN):
            loss = train_epoch(model, tr_loader, opt, criterion, sch)
            vm   = evaluate(model, va_loader)
            imp  = vm['AUC'] > best_auc
            if imp:
                best_auc   = vm['AUC']
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}
                pat = 0
            else:
                pat += 1
            print(f'  Ep{ep+1:02d} | loss={loss:.4f} | AUC={vm["AUC"]:.4f} '
                  f'Se={vm["Se@Sp0.85"]:.4f} acc={vm["Acc"]:.3f} {"★" if imp else ""}')
            if pat >= PATIENCE:
                print(f'  Early stop at epoch {ep+1}'); break

        # Phase 3: SWA
        print(f'\nPhase 3 — SWA ({EPOCHS_SWA} epochs)')
        model.load_state_dict(best_state)
        swa_model = AveragedModel(model)
        swa_opt   = AdamW(model.parameters(), lr=LR_SWA, weight_decay=WD)
        swa_sch   = SWALR(swa_opt, swa_lr=LR_SWA, anneal_epochs=EPOCHS_SWA)
        for ep in range(EPOCHS_SWA):
            ep_sch = OneCycleLR(swa_opt, LR_SWA, steps_per_epoch=len(tr_loader), epochs=1)
            train_epoch(model, tr_loader, swa_opt, criterion, ep_sch)
            swa_model.update_parameters(model)
            swa_sch.step()
        update_bn(tr_loader, swa_model, device=DEVICE)
        vm_swa = evaluate(swa_model, va_loader)
        print(f'  SWA val AUC={vm_swa["AUC"]:.4f} Se={vm_swa["Se@Sp0.85"]:.4f}')

        if vm_swa['AUC'] > best_auc:
            print(f'  ★ SWA improved: {best_auc:.4f} → {vm_swa["AUC"]:.4f}')
            best_auc   = vm_swa['AUC']
            best_state = {k: v.cpu() for k, v in swa_model.state_dict().items()}
            final_model = swa_model
        else:
            print(f'  Original kept ({best_auc:.4f})')
            model.load_state_dict(best_state)
            final_model = model

        ckpt_path = os.path.join(ckpt_dir, f'fold{fold+1}.pt')
        torch.save(best_state, ckpt_path)
        fold_results.append(best_auc)
        final_model.eval()
        trained_models.append(final_model)
        print(f'\n✅ Fold {fold+1} Best Val AUC: {best_auc:.4f} → {ckpt_path}')

    elapsed = (time.time() - t0) / 60
    print(f'\n{"="*55}')
    print(f'  {split_name.upper()} — 5-Fold Results')
    print(f'  Mean AUC : {np.mean(fold_results):.4f} ± {np.std(fold_results):.4f}')
    print(f'  Per fold : {[f"{a:.4f}" for a in fold_results]}')
    print(f'  Time     : {elapsed:.1f} min')
    print(f'{"="*55}')

    return trained_models, fold_results
