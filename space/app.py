"""
DermBridge-X Live Research Demo (Hugging Face Spaces — Free CPU Tier).

- Loads the frozen 5-fold DermBridge-X Branch B model from Hugging Face Hub
  (`sani0185/DermBridge-X`) and runs upstream `redlessone/DermFM-Zero` +
  `convnextv2_base.fcmae_ft_in22k_in1k_384` at runtime without redistributing third-party weights.
- Processes all uploaded images strictly in memory (never saved to disk).
- Exposes a clean Gradio UI and named API endpoint (`api_name="predict"`) so the
  static Vercel site can call the public Space via `@gradio/client` with zero keys.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

import gradio as gr
from PIL import Image

# Support running both from repo root (`python space/app.py`) and Space root (`python app.py`)
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
for p in (str(HERE), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from dermbridge_x.predict import DermBridgeXPredictor

REPO_ID = os.environ.get("DERMBRIDGE_REPO_ID", "sani0185/DermBridge-X")
LOCAL_BUNDLE = os.environ.get("DERMBRIDGE_LOCAL_DIR")
EXAMPLES_DIR = HERE / "examples"

SITE_CHOICES = [
    "Unknown",
    "trunk",
    "head_neck_face",
    "lower_extremity",
    "upper_extremity",
    "hand",
    "foot",
    "genital",
]

_PREDICTOR: Optional[DermBridgeXPredictor] = None


def get_predictor() -> DermBridgeXPredictor:
    global _PREDICTOR
    if _PREDICTOR is None:
        # Keep backbones warm in RAM (~2.2 GB total on free 16 GB cpu-basic Space)
        # and use single-view extraction on CPU for fast interactive latency.
        _PREDICTOR = DermBridgeXPredictor(
            repo_id=REPO_ID,
            variant="focused",
            local_dir=LOCAL_BUNDLE if LOCAL_BUNDLE else None,
            keep_backbones_loaded=True,
            use_tta=False,
        )
    return _PREDICTOR


def run_prediction(
    clinical_img: Optional[Image.Image],
    dermoscopic_img: Optional[Image.Image],
    age: Optional[float],
    sex: str,
    site: str,
    generate_xai: bool = True,
):
    """In-memory inference handler for Gradio UI and @gradio/client."""
    if clinical_img is None and dermoscopic_img is None:
        raise gr.Error("Please upload at least one image (clinical close-up or dermoscopic view).")

    t0 = time.time()
    sex_val = "Unknown" if (not sex or sex == "Unknown") else sex.lower()
    site_val = "Unknown" if (not site or site == "Unknown") else site
    age_val = float(age) if (age is not None and float(age) > 0) else None

    predictor = get_predictor()
    res = predictor.predict_images(
        clinical_image=clinical_img,
        dermoscopic_image=dermoscopic_img,
        age=age_val,
        sex=sex_val,
        site=site_val,
    )
    elapsed = round(time.time() - t0, 2)

    # Top-5 calibrated classes for gr.Label
    top5_labels = {
        f"{item['code']} — {item['name']}": float(item["probability"])
        for item in res["top5"]
    }

    opt_c = res.get("biomarkers_clinical")
    opt_d = res.get("biomarkers_dermoscopic")
    opt_lines = []
    if opt_c:
        opt_lines.append(
            f"- **Clinical View:** Perilesional ITA = `{opt_c['ita_deg']:.1f}°`, "
            f"Hair repaired = `{opt_c['hair_fraction']*100:.2f}%`, Glare = `{opt_c['glare_fraction']*100:.2f}%`, "
            f"Purple ink = `{opt_c['ink_fraction']*100:.2f}%`"
        )
    if opt_d:
        opt_lines.append(
            f"- **Dermoscopic View:** Perilesional ITA = `{opt_d['ita_deg']:.1f}°`, "
            f"Hair repaired = `{opt_d['hair_fraction']*100:.2f}%`, Glare = `{opt_d['glare_fraction']*100:.2f}%`, "
            f"Purple ink = `{opt_d['ink_fraction']*100:.2f}%`"
        )

    defer_flag = bool(res["defer_to_dermatologist"])
    triage_icon = "🔴" if defer_flag else "🟢"
    concepts_str = ", ".join(
        f"**{k}**: `{v*100:.0f}%`" for k, v in res["diagnostic_concepts"].items()
    )
    summary_md = (
        f"### {triage_icon} Triage Decision: **{res['triage_decision']}**\n\n"
        f"- **Input Regime:** `{res['regime']}`\n"
        f"- **Top Prediction:** `{res['predicted_class']}` ({res['predicted_name']}) — **{res['confidence']*100:.2f}%**\n"
        f"- **Aggregate Malignant Risk (MEL+BCC+SCCKA+MAL_OTH):** **{res['malignant_probability']*100:.2f}%**\n"
        f"- **Epistemic Vacuity (u):** `{res['epistemic_vacuity']:.4f}` "
        f"(80%-coverage deferral threshold τ₈₀ = `{res['vacuity_threshold_80cov']:.4f}`)\n"
        f"- **Cross-Modal Conflict (C):** `{res['cross_modal_conflict']:.4f}`\n"
        f"- **Diagnostic Concepts:** {concepts_str}\n"
        f"- **Runtime:** `{elapsed:.2f}s` on `{predictor.device}`\n\n"
        f"#### DermNorm-Phys Optical Audit\n" + "\n".join(opt_lines)
    )

    repaired_pil = Image.fromarray(res["repaired_image"])
    xai_pil = Image.fromarray(res["saliency_image"]) if generate_xai else repaired_pil

    json_payload = {
        "predicted_class": res["predicted_class"],
        "predicted_name": res["predicted_name"],
        "confidence": res["confidence"],
        "malignant_probability": res["malignant_probability"],
        "premalignant_probability": res["premalignant_probability"],
        "epistemic_vacuity": res["epistemic_vacuity"],
        "vacuity_threshold_80cov": res["vacuity_threshold_80cov"],
        "cross_modal_conflict": res["cross_modal_conflict"],
        "defer": defer_flag,
        "triage_decision": res["triage_decision"],
        "regime": res["regime"],
        "diagnostic_concepts": res["diagnostic_concepts"],
        "top5": res["top5"],
        "inference_seconds": elapsed,
        "device": str(predictor.device),
        "variant": res["variant"],
    }
    return (
        summary_md,
        top5_labels,
        repaired_pil,
        xai_pil,
        json.dumps(json_payload, indent=2),
    )


def _load_examples():
    meta_file = EXAMPLES_DIR / "examples_meta.json"
    if not meta_file.exists():
        return []
    rows = []
    for item in json.loads(meta_file.read_text(encoding="utf-8")):
        c_path = str(EXAMPLES_DIR / item["clinical_file"])
        d_path = str(EXAMPLES_DIR / item["dermoscopic_file"])
        site_val = item["site"] if item["site"] in SITE_CHOICES else "Unknown"
        sex_val = item["sex"] if item["sex"] in ("Male", "Female", "Unknown") else "Unknown"
        rows.append([c_path, d_path, item["age"], sex_val, site_val, True])
    return rows


DISCLAIMER_HTML = """
<div style="background:#fff4e5;border:1px solid #f59e0b;border-left:5px solid #d97706;padding:12px 16px;border-radius:8px;color:#78350f;font-size:14px;margin-bottom:12px;">
  <strong>Research &amp; Educational Prototype Only — Not a Medical Device:</strong>
  This demo illustrates the <strong>DermBridge-X</strong> multimodal evidential skin lesion triage pipeline
  (DermNorm-Phys optical standardization, calibrated Subjective Logic 11-class prediction, epistemic vacuity triage,
  and ConvNeXt-V2 spatial Eigen-CAM saliency). It is <strong>NOT</strong> cleared for clinical diagnosis, screening,
  or patient care. Uploaded images are processed strictly in memory and are never stored.
</div>
"""

with gr.Blocks(title="DermBridge-X — Multimodal Evidential Skin Lesion Triage", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# DermBridge-X: Multimodal Evidential Skin Lesion Triage\n"
        "Upload a **clinical close-up**, a **polarized dermoscopic image**, or **both** (paired or single-view "
        "missing-modality mode via CrossMod-Bridge) to run **DermNorm-Phys** optical repair, frozen 5-fold "
        "**DermBridge-X** evidential fusion (`DermFM-Zero + ConvNeXt-V2-Base`), epistemic vacuity triage, and spatial saliency."
    )
    gr.HTML(DISCLAIMER_HTML)

    with gr.Row():
        with gr.Column(scale=1):
            clin_in = gr.Image(type="pil", label="Clinical Close-Up Photo (optional if dermoscopy provided)")
            derm_in = gr.Image(type="pil", label="Dermoscopic Image (optional if clinical photo provided)")
            with gr.Row():
                age_in = gr.Number(value=60, minimum=0, maximum=100, label="Patient Age (0 = unknown)")
                sex_in = gr.Dropdown(choices=["Unknown", "Male", "Female"], value="Unknown", label="Sex")
                site_in = gr.Dropdown(choices=SITE_CHOICES, value="Unknown", label="Anatomical Site")
            xai_in = gr.Checkbox(value=True, label="Generate ConvNeXt-V2 Spatial Saliency Overlay")
            run_btn = gr.Button("Run DermBridge-X Pipeline", variant="primary")

        with gr.Column(scale=1):
            summary_out = gr.Markdown(label="Triage & Optical Audit Summary")
            probs_out = gr.Label(num_top_classes=5, label="Top-5 Calibrated Class Probabilities")
            with gr.Row():
                repaired_out = gr.Image(type="pil", label="DermNorm-Phys Optically Repaired View")
                xai_out = gr.Image(type="pil", label="ConvNeXt-V2 Eigen-CAM Spatial Saliency")
            raw_json_out = gr.Code(language="json", label="Structured JSON Output")

    examples = _load_examples()
    if examples:
        gr.Examples(
            examples=examples,
            inputs=[clin_in, derm_in, age_in, sex_in, site_in, xai_in],
            label="De-Identified Public MILK10k Example Pairs (CC BY-NC 4.0 Attribution)",
        )

    run_btn.click(
        fn=run_prediction,
        inputs=[clin_in, derm_in, age_in, sex_in, site_in, xai_in],
        outputs=[summary_out, probs_out, repaired_out, xai_out, raw_json_out],
        api_name="predict",
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")))
