# Hybrid CNN-Transformer for Glaucoma Detection
### RIM-ONE DL Dataset — Complete VS Code Project

> **Paper:** *Hybrid CNN-Transformer for Glaucoma Assessment Using Retinal Fundus Images: An Improvement Study on RIM-ONE DL Database*
> **Authors:** Muhamad Taufik Hidayat (Universitas Nusa Mandiri)

---

## Architecture

```
Input Image (224×224×3)
        ↓
EfficientNet-B3 Backbone     ← CNN: local feature extraction
        ↓ (B, 1536, H, W)
Attention Pooling             ← Conv1×1 → Softmax → weighted sum
        ↓ (B, 1536)
Linear Projection (1536→256)
        ↓ (B, 1, 256)
Transformer Encoder Layer     ← global contextual reasoning
(d_model=256, nhead=4, FFN=512)
        ↓
Classification Head           ← LayerNorm → Dropout → Linear → GELU → Linear
        ↓
Normal / Glaucoma
```

---

## Experimental Results

### Random Split (70:30)

| Model | AUC | Se@Sp0.85 | Acc |
|---|---|---|---|
| VGG19 (Fumero, 2020) | 0.9867 | 1.0000 | 0.9315 |
| VGG16 (Fumero, 2020) | 0.9834 | 0.9615 | 0.9247 |
| Xception (Fumero, 2020) | 0.9771 | 0.9808 | 0.9178 |
| ResNet50 (Fumero, 2020) | 0.9755 | 0.9808 | 0.9110 |
| MobileNetV2 (Fumero, 2020) | 0.9738 | 0.9423 | 0.9041 |
| DenseNet (Fumero, 2020) | 0.9726 | 0.9615 | 0.9041 |
| MobileNet (Fumero, 2020) | 0.9712 | 0.9615 | 0.9315 |
| InceptionResNetV2 (Fumero, 2020) | 0.9685 | 0.9808 | 0.9110 |
| InceptionV3 (Fumero, 2020) | 0.9597 | 0.9423 | 0.8904 |
| **Hybrid CNN-Transformer (Ours)** | **0.9588** | **0.9615** | **0.8767** |
| NASNetMobile (Fumero, 2020) | 0.9290 | 0.9231 | 0.7534 |

**5-Fold Validation AUC:**

| Fold | Val AUC |
|---|---|
| Fold 1 | 0.9621 |
| Fold 2 | 0.9924 |
| Fold 3 | 0.9962 |
| Fold 4 | 0.9782 |
| Fold 5 | 0.9622 |
| **Mean** | **0.9782 ± 0.0144** |

### Hospital Split (HUC → HUMS + HCSC)

| Model | AUC | Se@Sp0.85 | Acc |
|---|---|---|---|
| VGG19 (Fumero, 2020) | 0.9272 | 0.8750 | 0.8563 |
| VGG16 (Fumero, 2020) | 0.9177 | 0.8214 | 0.8506 |
| InceptionV3 (Fumero, 2020) | 0.9015 | 0.7500 | 0.8046 |
| Xception (Fumero, 2020) | 0.8982 | 0.7500 | 0.7989 |
| DenseNet (Fumero, 2020) | 0.8919 | 0.7143 | 0.7816 |
| MobileNet (Fumero, 2020) | 0.8912 | 0.7500 | 0.8276 |
| ResNet50 (Fumero, 2020) | 0.8855 | 0.7321 | 0.8333 |
| **Hybrid CNN-Transformer (Ours)** | **0.8998** | **0.7857** | **0.8391** |
| InceptionResNetV2 (Fumero, 2020) | 0.8396 | 0.6250 | 0.7644 |
| NASNetMobile (Fumero, 2020) | 0.7969 | 0.6071 | 0.7989 |
| MobileNetV2 (Fumero, 2020) | 0.7765 | 0.4464 | 0.5287 |

**5-Fold Validation AUC (Hospital):**

| Fold | Val AUC |
|---|---|
| Fold 1 | 0.9514 |
| Fold 2 | 0.9889 |
| Fold 3 | 0.9833 |
| Fold 4 | 0.9509 |
| Fold 5 | 0.9877 |
| **Mean** | **0.9724 ± 0.0175** |

> **Se@Sp0.85** = Sensitivity at Specificity 0.85.
> Mengukur berapa persen kasus glaukoma terdeteksi benar ketika model diatur agar 85% kasus normal teridentifikasi benar. Metrik ini lebih relevan secara klinis karena false negative (glaukoma tidak terdeteksi) lebih berbahaya dari false positive.

---

## Project Structure

```
glaucoma_vscode_final/
├── main.py                  ← Entry point: train + evaluate
├── evaluate.py              ← Evaluasi dari hasil yang sudah ada
├── config.py                ← Semua hyperparameter
├── requirements.txt
├── README.md
├── src/
│   ├── __init__.py
│   ├── model.py             ← GlaucomaNet (Hybrid CNN-Transformer)
│   ├── dataset.py           ← RIMONEDataset + transforms
│   ├── trainer.py           ← Training loop (Mixup, CutMix, SWA)
│   ├── metrics.py           ← AUC, Se@Sp0.85, Accuracy
│   └── visualize.py         ← Matplotlib figures
├── dataset/                 ← Tambahkan dataset di sini
│   ├── random_split/
│   │   ├── train/Normal/    ← 219 gambar
│   │   ├── train/Glaucoma/  ← 120 gambar
│   │   ├── test/Normal/     ← 94 gambar
│   │   └── test/Glaucoma/   ← 52 gambar
│   └── hospital_split/
│       ├── train/Normal/    ← 195 gambar
│       ├── train/Glaucoma/  ← 116 gambar
│       ├── test/Normal/     ← 118 gambar
│       └── test/Glaucoma/   ← 56 gambar
├── checkpoints/             ← Model weights (otomatis)
│   ├── random/fold1.pt ... fold5.pt
│   └── hospital/fold1.pt ... fold5.pt
├── results/                 ← Figures + JSON
└── .vscode/launch.json      ← Debug configurations
```

---

## Setup

### 1. Install Dependencies

```bash
# Buat virtual environment
python -m venv venv

# Activate
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows

# Install
pip install -r requirements.txt
```

### 2. Cek Device

```bash
python -c "
import torch
print('CUDA:', torch.cuda.is_available())
print('MPS:', torch.backends.mps.is_available())
"
```

### 3. Tambahkan Dataset

Download: https://bit.ly/rim-one-dl-images

Letakkan gambar sesuai struktur di atas. Nama folder harus `Normal` dan `Glaucoma` (kapital).

---

## Usage

```bash
# Generate semua visualisasi dari hasil yang sudah ada (tanpa training)
python evaluate.py

# Train kedua split
python main.py --workers 0

# Train hanya random split
python main.py --split random --workers 0

# Train hanya hospital split
python main.py --split hospital --workers 0

# Evaluasi dari checkpoint
python main.py --eval_only --workers 0
```

> **Windows / Apple M1:** selalu tambahkan `--workers 0`

---

## Training Configuration

| Setting | Value |
|---|---|
| Backbone | EfficientNet-B3 (pretrained ImageNet) |
| Embed dim | 256 |
| Transformer heads | 4 |
| FFN dim | 512 |
| Batch size | 16 |
| Phase 1 epochs | 15 (frozen backbone) |
| Phase 2 epochs | 80 max (early stop patience=20) |
| Phase 3 epochs | 15 (SWA) |
| Optimizer | AdamW |
| LR backbone | 1e-5 |
| LR head | 1e-4 |
| SWA LR | 5e-6 |
| Augmentation | Mixup(α=0.4) + CutMix(α=1.0) + RandomErasing |
| CV folds | 5 |

---

## Output Files

```
results/
├── final_results.json          ← Semua metrik
├── fig1_roc_both.png           ← ROC Curve (Random + Hospital)
├── fig2_auc_both.png           ← AUC comparison bar chart
├── fig3_fold_auc_both.png      ← Val AUC per fold
└── fig4_summary_table.png      ← Ranking semua model
```

---

## Reference

```
Fumero F, Diaz-Aleman T, Sigut J, Alayon S, Arnay R, Angel-Pereira D (2020).
RIM-ONE DL: A unified retinal image database for assessing glaucoma using deep learning.
Image Analysis and Stereology 39:161–167.
https://doi.org/10.5566/ias.2346
```
