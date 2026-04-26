# MSAFE-GC: Compression-Robust and Explainable Deepfake Face Detection

<p align="center">
  <img src="gradcam_figure_v2.png" alt="Grad-CAM Visualization" width="800"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Dataset-FaceForensics++-blue" />
  <img src="https://img.shields.io/badge/Accuracy-96.30%25-brightgreen" />
  <img src="https://img.shields.io/badge/AUC-0.9903-brightgreen" />
  <img src="https://img.shields.io/badge/Format-IEEE Journal-orange" />
</p>

---

## Overview

This repository contains the implementation of **MSAFE-GC**, a deepfake face detection framework that directly addresses two critical limitations of the FaceForensics++ (FF++) benchmark:

1. **Compression Robustness** — The state-of-the-art XceptionNet detector drops from 99.26% accuracy on raw video to just 81.00% on compressed video. MSAFE-GC achieves **96.30% on the same compressed data** — a +15.30 percentage point improvement.

2. **Explainability** — Existing detectors are black boxes. MSAFE-GC integrates **Grad-CAM visualization** that generates spatial heatmaps showing exactly which facial regions triggered the detection decision.

---
## Base Paper & Research Gaps

**Base Paper:**  
Rössler et al., *FaceForensics++: Learning to Detect Manipulated Facial Images*  
IEEE/CVF ICCV 2019 — DOI: [10.1109/ICCV.2019.00009](https://doi.org/10.1109/ICCV.2019.00009)

---

### Gap 1 — Compression Robustness (Unsolved by Base Paper)

FaceForensics++ demonstrated that XceptionNet accuracy drops from **99.26% → 81.00%** on low-quality compressed video — an 18.26 percentage point decline. The authors identified this as a critical problem but did not propose a solution. Most follow-up work ignores it and tests only on high-quality data.

**Our fix:** Multi-Scale Adaptive Feature Extraction (MSAFE) processes face regions at three resolutions simultaneously. When compression destroys fine-grained pixel cues, coarser-scale features remain detectable. Result: **96.30% accuracy on the same compressed data** — a +15.30 pp improvement.

---

### Gap 2 — No Explainability (Unsolved by Base Paper)

The XceptionNet detector in FF++ is a black box — it outputs "real" or "fake" with no indication of which facial regions triggered the decision. This makes it unusable in forensic or legal contexts where decisions must be justified.

**Our fix:** Grad-CAM visualization layer generates spatial heatmaps over the face for every prediction, showing exactly which regions the model focused on. Fake faces produce concentrated activations over manipulation artifacts. Real faces produce diffuse, low-intensity activations.
## Key Results

### Detection Accuracy (FaceForensics++ LQ Compressed Data)

| Method | Raw | HQ | LQ | Avg |
|--------|-----|----|----|-----|
| Steg. + SVM | 97.63 | 70.97 | 55.98 | 74.86 |
| Cozzolino et al. | 98.57 | 78.45 | 58.69 | 78.57 |
| Bayar & Stamm | 98.74 | 82.97 | 66.84 | 82.85 |
| MesoNet | 95.23 | 83.10 | 70.47 | 82.93 |
| XceptionNet (baseline) | 99.26 | 95.73 | 81.00 | 91.99 |
| **MSAFE-GC (ours)** | — | — | **96.30** | — |

### Full Evaluation Metrics (LQ Test Set)

| Metric | MSAFE-GC | XceptionNet Baseline |
|--------|----------|----------------------|
| Accuracy | **96.30%** | 81.00% |
| AUC | **0.9903** | 0.831 |
| Precision | **95.90%** | — |
| Recall | **99.62%** | — |
| F1-Score | **97.73%** | — |

### Ablation Study

| Variant | LQ Accuracy | LQ AUC |
|---------|-------------|--------|
| XceptionNet Baseline | 81.00% | 0.831 |
| Single-Scale + Adaptive Training | 94.90% | 0.9838 |
| MSAFE Equal Weights | 95.70% | 0.9847 |
| **MSAFE-GC Full (ours)** | **96.30%** | **0.9903** |

---

## Method

### Architecture

MSAFE-GC extends the FF++ detection pipeline with two contributions:

**1. Multi-Scale Adaptive Feature Extraction (MSAFE)**

Instead of processing face crops at a single resolution, MSAFE uses three parallel XceptionNet streams at different scales simultaneously:

- **Fine scale** — 299×299 pixels (captures subtle pixel-level artifacts)
- **Medium scale** — 149×149 pixels (captures mid-level texture inconsistencies)  
- **Coarse scale** — 75×75 pixels (captures structural and identity-level anomalies)

A squeeze-and-excitation attention module learns to dynamically weight each scale. This means when compression destroys fine-grained cues, the model automatically shifts reliance to coarser, more compression-resistant features.

**2. Grad-CAM Visualization**

Gradient-weighted Class Activation Mapping generates spatial heatmaps over the input face, highlighting which regions motivated the fake/real decision. This makes the detection process transparent and forensically useful.

### Why It Works

Video compression (H.264) destroys high-frequency pixel information — precisely what single-scale deepfake detectors rely on. By distributing detection capacity across multiple frequency bands, MSAFE-GC maintains accuracy even when compression removes fine-grained artifact cues.

---

## Grad-CAM Visualization

<p align="center">
  <img src="gradcam_figure_v2.png" alt="Grad-CAM Results" width="700"/>
</p>

- **Real faces (columns 1-2):** Diffuse, low-intensity activations — model finds no manipulation signal
- **Fake faces (columns 3-4):** Concentrated high-intensity activations over facial regions — model correctly localizes synthesis artifacts

---

## Dataset

This project uses the **FaceForensics++** dataset by Rössler et al. (ICCV 2019).

Request access here: [github.com/ondyari/FaceForensics](https://github.com/ondyari/FaceForensics)

The dataset contains 1,000 real YouTube videos manipulated with four methods:
- DeepFakes
- Face2Face  
- FaceSwap
- NeuralTextures

We evaluate on the **LQ (c40) compression** setting — the hardest and most realistic condition.

---

## Setup & Usage

### Requirements

```bash
pip install torch torchvision timm grad-cam scikit-learn opencv-python tqdm Pillow
```

### Quick Start

```python
import torch
import timm
import torch.nn as nn

class MSAFEModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.stream_fine   = timm.create_model('legacy_xception', pretrained=True, num_classes=0)
        self.stream_med    = timm.create_model('legacy_xception', pretrained=True, num_classes=0)
        self.stream_coarse = timm.create_model('legacy_xception', pretrained=True, num_classes=0)
        feat_dim = self.stream_fine.num_features
        self.attn = nn.Sequential(nn.Linear(feat_dim * 3, 3), nn.Softmax(dim=1))
        self.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(feat_dim, 1))

    def forward(self, x):
        x_med    = nn.functional.interpolate(x, size=(149, 149))
        x_coarse = nn.functional.interpolate(x, size=(75, 75))
        x_med    = nn.functional.interpolate(x_med,    size=(299, 299))
        x_coarse = nn.functional.interpolate(x_coarse, size=(299, 299))
        f_fine   = self.stream_fine(x)
        f_med    = self.stream_med(x_med)
        f_coarse = self.stream_coarse(x_coarse)
        combined = torch.cat([f_fine, f_med, f_coarse], dim=1)
        weights  = self.attn(combined)
        fused = (weights[:, 0:1] * f_fine +
                 weights[:, 1:2] * f_med  +
                 weights[:, 2:3] * f_coarse)
        return self.classifier(fused).squeeze(1)

model = MSAFEModel()
```

### Run Full Pipeline

Open `msafe_gc_clean.ipynb` in Kaggle or Google Colab with GPU enabled and run all cells in order:

| Cell | Description | Time |
|------|-------------|------|
| 1 | Install dependencies | 2 min |
| 2 | Download FF++ dataset | 80 min |
| 3 | Extract frames | 20 min |
| 4 | Build dataset | 2 min |
| 5 | Define models | 1 min |
| 6 | Training function | 1 min |
| 7 | Train Ablation 1 (Single Scale) | 25 min |
| 8 | Train Ablation 2 (Equal Weights) | 60 min |
| 9 | Train Full MSAFE-GC | 60 min |
| 10 | Print final results | 1 min |

**Recommended:** Kaggle with T4 x2 GPU or Google Colab Pro

---

## Training Details

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam |
| Learning Rate | 1e-4 |
| Batch Size | 4 |
| Epochs | 10 |
| Loss | BCEWithLogitsLoss |
| Augmentation | Flip, Rotation, ColorJitter, JPEG compression |
| Split | 80/10/10 train/val/test |

---

## Paper

**Title:** Compression-Robust and Explainable Deepfake Face Detection: A Multi-Scale Adaptive Framework with Grad-CAM Visualization Extending FaceForensics++

**Author:** Monum Hashmi  
**Institution:** Department of Artificial Intelligence, University of Management and Technology, Lahore, Pakistan  
**Format:** IEEE Journal  
**Year:** 2025

**Base Paper:** Rössler et al., *FaceForensics++: Learning to Detect Manipulated Facial Images*, ICCV 2019. DOI: [10.1109/ICCV.2019.00009](https://doi.org/10.1109/ICCV.2019.00009)

---
## Notebook

Full implementation with complete outputs available on Kaggle:  
🔗 [MSAFE-GC Kaggle Notebook](https://www.kaggle.com/code/monumhashmi/msafe-gc-deepfake-detection-on-faceforensics)

## Limitations & Future Work

- Per-frame processing — temporal modeling (LSTM/3D-CNN) not yet implemented
- Evaluated on H.264 compression only — cross-codec generalization pending
- Grad-CAM is post-hoc and approximate — causal explanation methods to be explored
- Cross-dataset evaluation (DFDC, Celeb-DF) planned for future work

---

## Citation

If you use this work, please cite:

```bibtex
@article{hashmi2025msafegc,
  title={Compression-Robust and Explainable Deepfake Face Detection: 
         A Multi-Scale Adaptive Framework with Grad-CAM Visualization 
         Extending FaceForensics++},
  author={Hashmi, Monum},
  journal={Journal of AI and Digital Forensics Research},
  year={2025},
  institution={University of Management and Technology}
}
```

---

## Acknowledgment

The FaceForensics++ team for providing the dataset and benchmark. Rössler et al. (2019) for the base paper that motivated this work.

---

<p align="center">
  Made by <a href="https://github.com/monum-hashmi">Monum Hashmi</a> · UMT Lahore · 2025
</p>
