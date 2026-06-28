"""
main.py — Entry point untuk training + evaluasi
================================================
Usage:
    python main.py                        # train kedua split
    python main.py --split random         # random split saja
    python main.py --split hospital       # hospital split saja
    python main.py --eval_only            # evaluasi dari checkpoint
    python main.py --workers 0            # Windows/Mac M1
"""
import os, sys, json, argparse
import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from config import (RANDOM_SPLIT_DIR, HOSPITAL_SPLIT_DIR,
                    CKPT_DIR, RESULT_DIR,
                    BENCHMARK_RANDOM, BENCHMARK_HOSPITAL,
                    RESULTS_RANDOM, RESULTS_HOSPITAL)
from src.trainer  import run_kfold, evaluate_tta, DEVICE
from src.model    import GlaucomaNet
from src.visualize import generate_all_figures


def print_results(m, bench, split_name):
    print(f'\n{"="*62}')
    print(f'  FINAL TEST — {split_name} (5-Fold × 5-TTA)')
    print(f'{"="*62}')
    print(f'  {"Model":<38} {"AUC":>7} {"Se@Sp0.85":>10} {"Acc":>7}')
    print(f'  {"-"*60}')
    print(f'  {"Hybrid CNN-Transformer (Ours)":<38} '
          f'{m["AUC"]:>7.4f} {m["Se@Sp0.85"]:>10.4f} {m["Acc"]:>7.4f}')
    for name, v in bench.items():
        print(f'  {name:<38} {v["AUC"]:>7.4f} {v["Se"]:>10.4f} {v["Acc"]:>7.4f}')
    print(f'{"="*62}')


def load_checkpoints(ckpt_dir, n_folds=5):
    models = []
    for fold in range(1, n_folds+1):
        path = os.path.join(ckpt_dir, f'fold{fold}.pt')
        if not os.path.exists(path):
            print(f'  ⚠️  Not found: {path}')
            continue
        model = GlaucomaNet(pretrained=False).to(DEVICE)
        state = torch.load(path, map_location=DEVICE)
        model.load_state_dict(state, strict=False)
        model.eval()
        models.append(model)
        print(f'  ✅ Loaded: fold{fold}.pt')
    return models


def train_split(split_dir, ckpt_dir, split_name, num_workers):
    print(f'\n{"#"*62}')
    print(f'  TRAINING: {split_name.upper()} SPLIT | Device: {DEVICE}')
    print(f'{"#"*62}')
    models, fold_results = run_kfold(split_dir, ckpt_dir, split_name, num_workers)

    print(f'\n── Final Test: {split_name} (5-Fold × 5-TTA) ──')
    metrics, y_true, y_prob = evaluate_tta(models, split_dir, 'test', num_workers)

    bench = BENCHMARK_RANDOM if split_name == 'random' else BENCHMARK_HOSPITAL
    print_results(metrics, bench, split_name.capitalize())

    vgg19_auc = 0.9867 if split_name == 'random' else 0.9272
    delta = metrics['AUC'] - vgg19_auc
    if delta > 0:   print(f'\n🏆 BEATS VGG19! (+{delta:.4f})')
    elif delta > -0.03: print(f'\n📈 Very close! Gap: {delta:.4f}')
    else:           print(f'\n✅ Result: {metrics["AUC"]:.4f}')

    return metrics, fold_results, y_true, y_prob


def main():
    parser = argparse.ArgumentParser(
        description='Hybrid CNN-Transformer — Glaucoma Detection')
    parser.add_argument('--split',     default='both',
                        choices=['random','hospital','both'])
    parser.add_argument('--eval_only', action='store_true')
    parser.add_argument('--workers',   type=int, default=4,
                        help='DataLoader workers (0 for Windows/Mac M1)')
    args = parser.parse_args()

    for d in [CKPT_DIR, RESULT_DIR]:
        os.makedirs(d, exist_ok=True)

    ckpt_r = os.path.join(CKPT_DIR, 'random')
    ckpt_h = os.path.join(CKPT_DIR, 'hospital')

    y_true_r = y_prob_r = y_true_h = y_prob_h = None
    m_r = m_h = None
    fold_r = fold_h = []

    # ── Random Split ──────────────────────────────────────────
    if args.split in ['random', 'both']:
        if args.eval_only:
            models_r = load_checkpoints(ckpt_r)
            m_r, y_true_r, y_prob_r = evaluate_tta(
                models_r, RANDOM_SPLIT_DIR, 'test', args.workers)
            print_results(m_r, BENCHMARK_RANDOM, 'Random')
        else:
            m_r, fold_r, y_true_r, y_prob_r = train_split(
                RANDOM_SPLIT_DIR, ckpt_r, 'random', args.workers)

    # ── Hospital Split ────────────────────────────────────────
    if args.split in ['hospital', 'both']:
        if args.eval_only:
            models_h = load_checkpoints(ckpt_h)
            m_h, y_true_h, y_prob_h = evaluate_tta(
                models_h, HOSPITAL_SPLIT_DIR, 'test', args.workers)
            print_results(m_h, BENCHMARK_HOSPITAL, 'Hospital')
        else:
            m_h, fold_h, y_true_h, y_prob_h = train_split(
                HOSPITAL_SPLIT_DIR, ckpt_h, 'hospital', args.workers)

    # ── Summary ───────────────────────────────────────────────
    print(f'\n{"="*62}')
    print('  SUMMARY')
    print(f'{"="*62}')
    if m_r:
        print(f'  Random   | AUC={m_r["AUC"]:.4f} Se={m_r["Se@Sp0.85"]:.4f} Acc={m_r["Acc"]:.4f}')
    if m_h:
        print(f'  Hospital | AUC={m_h["AUC"]:.4f} Se={m_h["Se@Sp0.85"]:.4f} Acc={m_h["Acc"]:.4f}')
    print(f'{"="*62}')

    # ── Save JSON ─────────────────────────────────────────────
    save_data = {}
    if m_r: save_data['random_split']   = {**m_r, 'fold_val_aucs': fold_r}
    if m_h: save_data['hospital_split'] = {**m_h, 'fold_val_aucs': fold_h}
    if save_data:
        path = os.path.join(RESULT_DIR, 'final_results.json')
        with open(path, 'w') as f:
            json.dump(save_data, f, indent=2)
        print(f'✅ Results saved: {path}')

    # ── Generate Figures ──────────────────────────────────────
    generate_all_figures(y_true_r, y_prob_r, y_true_h, y_prob_h)


if __name__ == '__main__':
    main()
