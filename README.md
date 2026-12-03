# DermBridge-X

**Physics-Guided Optical Standardisation, Cross-View Latent Bridging, and Evidential Multimodal Fusion for Skin Lesion Triage**

[![GitHub](https://img.shields.io/badge/GitHub-DermBridge--X-181717?logo=github)](https://github.com/Sabbirhossansani/DermBridge-X)
[![Hugging Face Model](https://img.shields.io/badge/HF%20Model-sani0185%2FDermBridge--X-FFD21E?logo=huggingface)](https://huggingface.co/sani0185/DermBridge-X)
[![Hugging Face Space](https://img.shields.io/badge/Live%20Demo-ZeroGPU%20Space-0B5FFF?logo=huggingface)](https://huggingface.co/spaces/sani0185/DermBridge-X-Demo)
[![Website](https://img.shields.io/badge/Website-dermbridge--x--ai.vercel.app-000000?logo=vercel)](https://dermbridge-x-ai.vercel.app)
[![License: MIT / CC BY-NC 4.0](https://img.shields.io/badge/Code-MIT%20%7C%20Weights-CC%20BY--NC%204.0-green)](LICENSE)

> **IMPORTANT — WHAT THIS MODEL MUST NOT BE USED FOR**
> DermBridge-X is an **academic research prototype** developed for an undergraduate Final Year Design Project (Department of Computer Science and Engineering, Daffodil International University). It is **NOT a medical device** (no FDA, CE MDR, or DGDA clearance) and **MUST NOT** be used for clinical diagnosis, skin cancer screening, biopsy decisions, treatment planning, or any patient-facing medical workflow. Prospective multi-hospital clinical validation and regulatory approval are required before any real-world clinical use.

---

## Overview

DermBridge-X is a multimodal evidential deep learning framework for 11-class skin lesion classification and selective triage across paired clinical close-up photographs, polarized dermoscopy, and patient metadata (`MILK10k`: 5,240 unique lesions, 10,480 images). It combines:

1. **DermNorm-Phys** — deterministic 5-stage optical standardization (circular FOV masking, anisotropic vascular-safe hair removal, specular glare inpainting, purple biopsy-ink suppression, pre-color-constancy perilesional $\text{ITA}^\circ$ skin-tone metering, and bounded Minkowski $p=6$ Shades-of-Gray color constancy).
2. **Dual-Scale Hybrid Encoding & Missing-Modality Bridging** — couples dermatology vision-language features (`DermFM-Zero`) with fine-grained local CNN texture (`ConvNeXt-V2-Base`), a four-group missing-aware clinical tokenizer, and bidirectional cross-view imputation bridges (`Clinical <-> Dermoscopy`) for clinics lacking dermatoscopes.
3. **Calibrated Subjective Logic Dempster-Shafer Triage** — fuses branch Dirichlet opinions to produce calibrated probabilities (`0.0290` AdaECE unified; `0.0164` end-to-end) and epistemic vacuity $u$ for blind 80%-coverage specialist deferral, alongside dual-scale hybrid spatial saliency (`ConvNeXt-V2 Layer-CAM` + `ViT SVD Eigen-CAM`).

---

## Main Results (MILK10k 5-Fold Lesion-Disjoint Cross-Validation, $N = 5,240$)

| System | Accuracy (%) | Macro-F1 (%) | Macro-AUROC (%) | AdaECE (↓) | 80%-Cov. Acc. (%) | Thick Melanoma Capture (>1.0 mm) |
|---|---:|---:|---:|---:|---:|---:|
| **DermBridge-X (Unified Multi-Foundation + E2E)** | **81.79** | **62.02** | **94.97** | **0.0290** | **88.88** | **58 / 63 (92.06%)** |
| **DermBridge-X (Focused Branch B, Live Demo Weights)** | **80.76** | **61.65** | **92.35** | **0.0301** | **88.17** | — |
| **DermBridge-X (E2E Dual-View Branch C)** | **80.76** | **57.79** | **93.60** | **0.0164** | **87.17** | **55 / 63 (87.30%)** |
| MetaBlock (Pacheco & Krohling, JBHI) | 81.51 | 61.18 | 93.39 | 0.0695 | 88.81 | — |
| IRENE Multimodal Transformer | 80.53 | 61.40 | 92.50 | 0.0392 | 88.24 | — |
| DermFM-Zero (Single-View Dermoscopy Probe) | 80.46 | 59.03 | 92.62 | 0.0419 | 88.07 | — |
| SwinV2-Base (End-to-End Dual-View) | 75.57 | 51.56 | 91.97 | 0.0438 | 83.47 | — |
| ResNet-50 (End-to-End Unimodal Baseline) | 65.95 | 30.41 | 86.06 | 0.0986 | 73.90 | — |

- **Missing-Modality Resilience (E2E Dual-View):** `73.49%` accuracy without dermoscopy (`Clinical + Metadata`) and `79.01%` accuracy without clinical close-ups (`Dermoscopy + Metadata`).
- **Dark-Skin Subgroup Parity:** Malignant sensitivity on darker skin phototypes (tones `0–2`) rises from `62.70%` (ResNet-50) to `82.38%` (DermBridge-X Unified).

---

## Project Links

- **GitHub Repository:** https://github.com/Sabbirhossansani/DermBridge-X
- **Frozen Model Weights (Hugging Face Hub):** https://huggingface.co/sani0185/DermBridge-X
- **Live ZeroGPU Demo (Hugging Face Space — Free `zero-a10g`):** https://huggingface.co/spaces/sani0185/DermBridge-X-Demo
- **Backup Static Demo (Hugging Face Space — Free Static Tier):** https://huggingface.co/spaces/sani0185/DermBridge-X
- **Full GPU Gradio Demo (Free Google Colab T4):** [Open in Colab](https://colab.research.google.com/github/Sabbirhossansani/DermBridge-X/blob/main/space/DermBridge_X_Colab_Demo.ipynb)
- **Project Website (Vercel):** https://dermbridge-x-ai.vercel.app *(also mirrored at https://sani0185-dermbridge-x.static.hf.space/)*

---

## Installation

1. Accept the non-commercial academic access terms on [`redlessone/DermFM-Zero`](https://huggingface.co/redlessone/DermFM-Zero) and create a Hugging Face read token (set as `HF_TOKEN`).
2. Clone and install dependencies:

```bash
git clone https://github.com/Sabbirhossansani/DermBridge-X.git
cd DermBridge-X
python -m venv .venv
# Linux/macOS: source .venv/bin/activate | Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(Note: `dermbridge_x.predict` automatically caches the official `SiyuanYan1/DermFM-Zero` `open_clip` fork on first live pixel run.)*

---

## Run on One Example

Fast check using the bundled pre-extracted MILK10k example embeddings (no gated upstream model download required):

```bash
python -m dermbridge_x.predict --cached-example example_1_mel
```

Full live pixel-to-prediction run (downloads `redlessone/DermFM-Zero` + `convnextv2_base` at runtime):

```bash
export HF_TOKEN=your_huggingface_read_token   # Windows PowerShell: $env:HF_TOKEN="..."
python -m dermbridge_x.predict \
  --clinical space/examples/example_1_mel_clinical.jpg \
  --dermoscopic space/examples/example_1_mel_dermoscopic.jpg \
  --age 65 --sex male --site trunk
```

You can also omit `--dermoscopic` (clinical-only primary care mode) or omit `--clinical` (dermoscopy-only mode); DermBridge-X automatically activates its cross-view latent bridge.

---

## Smoke Test

```bash
pytest tests/test_release_smoke.py -v
```

---

## Reproducing the Thesis Results

1. Obtain the public **MILK10k** dataset from the ISIC Archive (CC BY-NC 4.0) and place it under `data/milk10k/`.
2. Generate deterministic lesion-disjoint 5-fold splits:
   ```bash
   python scripts/make_splits.py
   ```
3. Run DermNorm-Phys preprocessing across clinical and dermoscopic pairs using `dermbridge_x.preprocessing.DermNormPhys`.
4. Run evaluation metrics, bootstrap 95% confidence intervals, DeLong/McNemar/Friedman tests, AdaECE, AURC, and skin-tone fairness audits with `scripts/evaluate_metrics.py`.

---

## Repository Structure

```text
DermBridge-X/
├── dermbridge_x/       # Core package: DermNorm-Phys, model, DS fusion, XAI, CLI predictor
├── scripts/            # Leak-free split generation & statistical evaluation scripts
├── space/              # Gradio demo app for Hugging Face Spaces (in-memory upload handling)
├── web/                # Static Vercel website connected to the public Space
├── tests/              # End-to-end release smoke test
├── requirements.txt    # Pinned dependencies
├── LICENSE             # MIT License (source code)
└── MODEL_LICENSE.md    # CC BY-NC 4.0 weights notice & upstream encoder attributions
```

---

## Licences & Data Compliance

- **Code:** [MIT License](LICENSE)
- **Trained Weights & 3 Example Pairs:** [CC BY-NC 4.0](MODEL_LICENSE.md) (Non-Commercial; inherits CC BY-NC 4.0 from MILK10k).
- **Upstream Encoders:** `redlessone/DermFM-Zero` is **not** redistributed; our Hub checkpoint stores only fine-tuned residual delta tensors (`W_ft - W_base`) applied at runtime onto upstream `redlessone/DermFM-Zero`.

---

## Citation

```bibtex
@misc{sani2026dermbridgex,
  title  = {Multimodal Skin Lesion Classification with Optical Standardisation and Evidential Deep Learning (DermBridge-X)},
  author = {Sani, Sabbir Hossan},
  year   = {2026},
  school = {Department of Computer Science and Engineering, Daffodil International University},
  url    = {https://github.com/Sabbirhossansani/DermBridge-X}
}
```
