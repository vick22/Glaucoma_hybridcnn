"""
Metrics sesuai Fumero et al. (2020):
  - AUC (Area Under ROC Curve) — metrik utama
  - Se@Sp0.85 — Sensitivity at Specificity = 0.85
  - Accuracy

Se@Sp0.85: mengukur berapa persen kasus glaukoma terdeteksi benar
ketika model diatur agar 85% kasus normal juga teridentifikasi benar.
Metrik ini lebih relevan secara klinis karena false negative
(glaukoma tidak terdeteksi) lebih berbahaya dari false positive.
"""
import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score, roc_curve
from sklearn.metrics import auc as sklearn_auc


def compute_metrics(y_true, y_prob, target_sp=0.85, sp_tol=0.015):
    """
    Hitung AUC, Se@Sp0.85, dan Accuracy.

    Args:
        y_true  : array label (0=Normal, 1=Glaucoma)
        y_prob  : array probabilitas kelas Glaucoma
        target_sp: target specificity (default 0.85)
        sp_tol  : toleransi specificity (default ±0.015)

    Returns:
        dict dengan key 'AUC', 'Se@Sp0.85', 'Acc'
    """
    y_prob = np.array(y_prob, dtype=np.float32)
    y_true = np.array(y_true, dtype=np.int32)
    y_prob = np.where(np.isnan(y_prob) | np.isinf(y_prob), 0.5, y_prob)

    auc = roc_auc_score(y_true, y_prob)
    acc = accuracy_score(y_true, (y_prob >= 0.5).astype(int))

    # Se @ Sp=0.85
    best_se = 0.0
    for thr in np.linspace(0, 1, 2000):
        p  = (y_prob >= thr).astype(int)
        tn = ((p == 0) & (y_true == 0)).sum()
        fp = ((p == 1) & (y_true == 0)).sum()
        tp = ((p == 1) & (y_true == 1)).sum()
        fn = ((p == 0) & (y_true == 1)).sum()
        sp = tn / (tn + fp + 1e-8)
        se = tp / (tp + fn + 1e-8)
        if abs(sp - target_sp) < sp_tol:
            best_se = max(best_se, se)

    return {'AUC': float(auc), 'Se@Sp0.85': float(best_se), 'Acc': float(acc)}


def get_roc_data(y_true, y_prob):
    """Return FPR, TPR, AUC untuk plotting ROC curve."""
    y_prob = np.where(np.isnan(y_prob) | np.isinf(y_prob), 0.5, y_prob)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = sklearn_auc(fpr, tpr)
    return fpr, tpr, auc
