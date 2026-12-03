---
title: DermBridge-X Live Demo
emoji: 🔬
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.23.3
python_version: "3.10"
app_file: app.py
suggested_hardware: zero-a10g
models:
  - sani0185/DermBridge-X
pinned: false
license: mit
short_description: Multimodal evidential skin lesion triage on ZeroGPU
---

# DermBridge-X Live ZeroGPU Demo

Live academic research demo of **DermBridge-X** running on Hugging Face **ZeroGPU** (`zero-a10g`):

1. **DermNorm-Phys** deterministic 5-stage optical standardization (hair, glare, purple biopsy-ink suppression, pre-CC perilesional ITA° metering, Minkowski color constancy).
2. **Dual-Scale Encoding** (`redlessone/DermFM-Zero` + `convnextv2_base.fcmae_ft_in22k_in1k_384`) downloaded at runtime — no third-party base weights redistributed.
3. **Frozen 5-Fold DermBridgeXV2** evidential fusion weights downloaded directly from the public model repo [`sani0185/DermBridge-X`](https://huggingface.co/sani0185/DermBridge-X) via `hf_hub_download`.
4. **Instant Precomputed Results + Live ZeroGPU Inference**: Stored results for 3 public, de-identified **MILK10k** (`CC BY-NC 4.0`) examples load instantly without using GPU quota; visitors can click **Run It Live** or upload images to run the full neural pipeline on ZeroGPU.

> **Research Prototype Only — Not a Medical Device:** For non-commercial academic research and educational use only. Never use for clinical diagnosis, screening, or patient care. Uploaded images are processed strictly in memory and never stored. Only public, de-identified MILK10k example images are included.
