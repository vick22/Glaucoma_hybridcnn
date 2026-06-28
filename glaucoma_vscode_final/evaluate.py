"""
evaluate.py — Generate visualisasi dari hasil training yang sudah ada
=====================================================================
Tidak memerlukan dataset atau GPU. Langsung generate semua figure.

Usage:
    python evaluate.py
"""
import os, sys, json
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from config import RESULT_DIR, RESULTS_RANDOM, RESULTS_HOSPITAL
from src.visualize import generate_all_figures


def main():
    print('='*60)
    print('  Hybrid CNN-Transformer — Results Visualization')
    print('='*60)

    print('\n📊 Results Summary:')
    print(f'  Random Split  | AUC={RESULTS_RANDOM["AUC"]:.4f} '
          f'Se={RESULTS_RANDOM["Se@Sp0.85"]:.4f} Acc={RESULTS_RANDOM["Acc"]:.4f}')
    print(f'  Hospital Split| AUC={RESULTS_HOSPITAL["AUC"]:.4f} '
          f'Se={RESULTS_HOSPITAL["Se@Sp0.85"]:.4f} Acc={RESULTS_HOSPITAL["Acc"]:.4f}')
    print(f'\n  Random  5-Fold Val AUC: {RESULTS_RANDOM["mean_val_auc"]:.4f} ± {RESULTS_RANDOM["std_val_auc"]:.4f}')
    print(f'  Hospital 5-Fold Val AUC: {RESULTS_HOSPITAL["mean_val_auc"]:.4f} ± {RESULTS_HOSPITAL["std_val_auc"]:.4f}')

    # Generate semua figure
    generate_all_figures()

    # Save JSON
    os.makedirs(RESULT_DIR, exist_ok=True)
    all_results = {
        'random_split':   RESULTS_RANDOM,
        'hospital_split': RESULTS_HOSPITAL,
        'method': 'EfficientNet-B3 + AttentionPool + Transformer + SWA + 5Fold x 5TTA',
    }
    json_path = os.path.join(RESULT_DIR, 'final_results.json')
    with open(json_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f'  ✅ Saved: {json_path}')

    print('\n' + '='*60)
    print('  Output files:')
    print(f'  results/fig1_roc_both.png')
    print(f'  results/fig2_auc_both.png')
    print(f'  results/fig3_fold_auc_both.png')
    print(f'  results/fig4_confusion_matrix.png')
    print(f'  results/fig5_summary_table.png')
    print(f'  results/final_results.json')
    print('='*60)


if __name__ == '__main__':
    main()
