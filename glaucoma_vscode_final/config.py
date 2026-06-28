"""
Configuration — Hybrid CNN-Transformer for Glaucoma Detection
Semua hyperparameter terpusat di sini
"""
import os

# ── Paths ──────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')
CKPT_DIR    = os.path.join(BASE_DIR, 'checkpoints')
RESULT_DIR  = os.path.join(BASE_DIR, 'results')
LOG_DIR     = os.path.join(BASE_DIR, 'logs')

RANDOM_SPLIT_DIR   = os.path.join(DATASET_DIR, 'random_split')
HOSPITAL_SPLIT_DIR = os.path.join(DATASET_DIR, 'hospital_split')

# ── Dataset ────────────────────────────────────────────────────
CLASSES      = ['Normal', 'Glaucoma']
CLASS_TO_IDX = {'Normal': 0, 'Glaucoma': 1}
IMG_SIZE     = 224

# ── Model ──────────────────────────────────────────────────────
BACKBONE     = 'efficientnet_b3'
FEAT_DIM     = 1536
EMBED_DIM    = 256
NUM_HEADS    = 4
FF_DIM       = 512
DROPOUT      = 0.3
HEAD_DROPOUT = [0.4, 0.0, 0.0]

# ── Training ───────────────────────────────────────────────────
BATCH_SIZE      = 16
N_FOLDS         = 5
SEED            = 42
LABEL_SMOOTHING = 0.05

EPOCHS_FROZEN   = 15
LR_FROZEN       = 5e-4
WD              = 1e-3

EPOCHS_UNFROZEN = 80
LR_BACKBONE     = 1e-5
LR_HEAD         = 1e-4
PATIENCE        = 20
GRAD_CLIP       = 0.5

EPOCHS_SWA      = 15
LR_SWA          = 5e-6

MIXUP_ALPHA     = 0.4
CUTMIX_ALPHA    = 1.0
MIX_PROB        = 0.35

TTA_PHASES = ['test', 'tta1', 'tta2', 'tta3', 'tta4', 'tta5']

# ── Benchmark Results (Fumero et al., 2020) ────────────────────
BENCHMARK_RANDOM = {
    'VGG19':             {'AUC': 0.9867, 'Se': 1.0000, 'Acc': 0.9315},
    'VGG16':             {'AUC': 0.9834, 'Se': 0.9615, 'Acc': 0.9247},
    'Xception':          {'AUC': 0.9771, 'Se': 0.9808, 'Acc': 0.9178},
    'ResNet50':          {'AUC': 0.9755, 'Se': 0.9808, 'Acc': 0.9110},
    'MobileNetV2':       {'AUC': 0.9738, 'Se': 0.9423, 'Acc': 0.9041},
    'DenseNet':          {'AUC': 0.9726, 'Se': 0.9615, 'Acc': 0.9041},
    'MobileNet':         {'AUC': 0.9712, 'Se': 0.9615, 'Acc': 0.9315},
    'InceptionResNetV2': {'AUC': 0.9685, 'Se': 0.9808, 'Acc': 0.9110},
    'InceptionV3':       {'AUC': 0.9597, 'Se': 0.9423, 'Acc': 0.8904},
    'NASNetMobile':      {'AUC': 0.9290, 'Se': 0.9231, 'Acc': 0.7534},
}

BENCHMARK_HOSPITAL = {
    'VGG19':             {'AUC': 0.9272, 'Se': 0.8750, 'Acc': 0.8563},
    'VGG16':             {'AUC': 0.9177, 'Se': 0.8214, 'Acc': 0.8506},
    'InceptionV3':       {'AUC': 0.9015, 'Se': 0.7500, 'Acc': 0.8046},
    'Xception':          {'AUC': 0.8982, 'Se': 0.7500, 'Acc': 0.7989},
    'DenseNet':          {'AUC': 0.8919, 'Se': 0.7143, 'Acc': 0.7816},
    'MobileNet':         {'AUC': 0.8912, 'Se': 0.7500, 'Acc': 0.8276},
    'ResNet50':          {'AUC': 0.8855, 'Se': 0.7321, 'Acc': 0.8333},
    'InceptionResNetV2': {'AUC': 0.8396, 'Se': 0.6250, 'Acc': 0.7644},
    'NASNetMobile':      {'AUC': 0.7969, 'Se': 0.6071, 'Acc': 0.7989},
    'MobileNetV2':       {'AUC': 0.7765, 'Se': 0.4464, 'Acc': 0.5287},
}

# ── Experimental Results (Ours) ────────────────────────────────
RESULTS_RANDOM = {
    'AUC': 0.9588, 'Se@Sp0.85': 0.9615, 'Acc': 0.8767,
    'fold_val_aucs': [0.9621, 0.9924, 0.9962, 0.9782, 0.9622],
    'mean_val_auc': 0.9782, 'std_val_auc': 0.0144,
}

RESULTS_HOSPITAL = {
    'AUC': 0.8998, 'Se@Sp0.85': 0.7857, 'Acc': 0.8391,
    'fold_val_aucs': [0.9514, 0.9889, 0.9833, 0.9509, 0.9877],
    'mean_val_auc': 0.9724, 'std_val_auc': 0.0175,
}
