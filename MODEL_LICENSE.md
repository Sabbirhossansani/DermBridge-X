# Model Weights, Upstream Encoders & Example Data Licence

## 1. DermBridge-X Trained Adapter & Fusion Weights
- **Licence:** Creative Commons Attribution-NonCommercial 4.0 International (**CC BY-NC 4.0**)
- **Scope:** Applies to the fine-tuned ConvNeXt-V2 weights, DermBridge-X multimodal fusion/bridge/evidential head weights, and the fine-tuned residual delta tensors (`W_ft - W_base`) hosted at `https://huggingface.co/sani0185/DermBridge-X`.
- **Non-Commercial Requirement:** Because DermBridge-X was trained on the ISIC MILK10k cohort (CC BY-NC 4.0) and adapts upstream non-commercial dermatology foundation features, these weights are strictly for **non-commercial academic research and educational use**.

## 2. Upstream Foundation Models (Loaded at Runtime — NOT Redistributed)
No original third-party foundation weights are redistributed in this repository or on our Hugging Face Hub model page:
- **DermFM-Zero (`redlessone/DermFM-Zero`):** Gated academic research model (Model Card specifies CC BY-NC-ND 4.0 / metadata CC BY-NC 4.0). Users must accept the upstream access terms on Hugging Face and provide their own `HF_TOKEN` at runtime.
- **ConvNeXt-V2-Base (`convnextv2_base.fcmae_ft_in22k_in1k_384` via `timm`):** MIT License.
- **SwinV2-Base (`swinv2_base_window12to16_192to256.ms_in22k_ft_in1k` via `timm`):** MIT License (used in full 5-fold reproduction script).
- **PanDerm ViT-L/16 & MONET:** Referenced in training/reproduction scripts; loaded directly from their upstream repositories by users who accept upstream terms.

## 3. Training & Benchmark Datasets (NOT Redistributed)
- **MILK10k (ISIC 2025/2026):** CC BY-NC 4.0. Only three de-identified public example lesion pairs are bundled in `examples/` for demonstration, with attribution to the MILK Study Team / ISIC Archive under CC BY-NC 4.0.
- **Derm7pt:** Academic research only; redistribution forbidden by original authors. Not included in this release; obtain directly from `http://derm.cs.sfu.ca/`.
- **PAD-UFES-20:** CC BY 4.0 (obtain from Mendeley Data). Not mirrored here.
- **HAM10000:** CC BY-NC 4.0 (obtain from ISIC Archive / Harvard Dataverse). Not mirrored here.

## 4. Clinical & Regulatory Disclaimer
DermBridge-X is an **academic research prototype** developed for a Final Year Design Project. It is **not** a cleared or approved medical device (FDA, CE MDR, or DGDA) and **must not** be used for clinical diagnosis, screening, biopsy decisions, or patient management.
