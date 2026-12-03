"""
DermBridge-X Live ZeroGPU Demo (Hugging Face Spaces — Free `zero-a10g`).

ZeroGPU Rules Observed:
  - `import spaces` is placed strictly BEFORE `import torch` and any torch-importing module.
  - All weights, config, and stored MILK10k example JSONs are downloaded at startup from the
    public model repo `sani0185/DermBridge-X` via `hf_hub_download` (no weights inside Space).
  - All neural models are loaded ONCE at module level on CPU; GPU execution is wrapped in
    `@spaces.GPU(duration=35)` to keep visitor free quota usage minimal.
  - Exposes `/examples`, `/run_example` (no GPU), `/run_example_live`, and `/predict`,
    always returning one structured JSON object with `"ok"` and `"error"` fields.
"""
from __future__ import annotations

import spaces  # MUST precede `import torch` on Hugging Face ZeroGPU

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import gradio as gr
import numpy as np
import timm
from PIL import Image, ImageOps
from huggingface_hub import hf_hub_download
from torchvision import transforms

# Support running both from repo root (`python space/app.py`) and HF Space root (`python app.py`)
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
for _p in (str(HERE), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dermbridge_x.losses import CLASS_SEVERITY
from dermbridge_x.model import (
    CLASS_DISPLAY_NAMES,
    DIAGNOSTIC_CONCEPT_NAMES,
    build_single_tabular,
    l2_norm_np,
    load_dermbridge_x,
    prior_adjust,
)
from dermbridge_x.predict import _ensure_dermfm_open_clip_on_path, _to_rgb_uint8
from dermbridge_x.preprocessing import DermNormPhys
from dermbridge_x.xai import render_saliency_overlay, spatial_eigencam

MODEL_REPO_ID = os.environ.get("DERMBRIDGE_REPO_ID", "sani0185/DermBridge-X")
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

# ---------------------------------------------------------------------------
# Startup Initialization (Module Level — Executed ONCE on CPU)
# ---------------------------------------------------------------------------
print(f"[DermBridge-X] Loading public model artifacts from {MODEL_REPO_ID}...", flush=True)
_T0 = time.time()

# 1. Public example metadata + stored precomputed JSON results + example images (token=False)
_EXAMPLES_META_PATH = Path(
    hf_hub_download(repo_id=MODEL_REPO_ID, filename="examples/examples_meta.json", token=False)
)
EXAMPLES_META: List[Dict[str, Any]] = json.loads(_EXAMPLES_META_PATH.read_text(encoding="utf-8"))
EXAMPLE_IDS: List[str] = [ex["id"] for ex in EXAMPLES_META]
EXAMPLE_BY_ID: Dict[str, Dict[str, Any]] = {ex["id"]: ex for ex in EXAMPLES_META}

STORED_RESULTS: Dict[str, Dict[str, Any]] = {}
EXAMPLE_ASSETS: Dict[str, Dict[str, str]] = {}
for _ex in EXAMPLES_META:
    _slug = _ex["id"]
    _res_path = Path(
        hf_hub_download(repo_id=MODEL_REPO_ID, filename=f"examples/results/{_slug}.json", token=False)
    )
    STORED_RESULTS[_slug] = json.loads(_res_path.read_text(encoding="utf-8"))
    EXAMPLE_ASSETS[_slug] = {
        "clinical": hf_hub_download(
            repo_id=MODEL_REPO_ID, filename=f"examples/{_ex['clinical_file']}", token=False
        ),
        "dermoscopic": hf_hub_download(
            repo_id=MODEL_REPO_ID, filename=f"examples/{_ex['dermoscopic_file']}", token=False
        ),
        "repaired": hf_hub_download(
            repo_id=MODEL_REPO_ID, filename=f"examples/results/{_slug}_repaired.jpg", token=False
        ),
        "saliency": hf_hub_download(
            repo_id=MODEL_REPO_ID, filename=f"examples/results/{_slug}_saliency.jpg", token=False
        ),
    }

# 2. Deterministic DermNorm-Phys preprocessor + Frozen 5-Fold DermBridgeXV2 Branch B (CPU)
NORM_PHYS = DermNormPhys()
FUSION_MODELS, FUSION_META = load_dermbridge_x(
    repo_id=MODEL_REPO_ID,
    variant="focused",
    local_dir=None,
    device="cpu",
)

# 3. Upstream Vision Backbones loaded ONCE at module startup on CPU
_ensure_dermfm_open_clip_on_path()
import open_clip  # noqa: E402 (imported after SiyuanYan1/DermFM-Zero/src is added to sys.path)

print("[DermBridge-X] Loading redlessone/DermFM-Zero (CPU startup)...", flush=True)
DERMFM_MODEL, _, DERMFM_PREPROCESS = open_clip.create_model_and_transforms("hf-hub:redlessone/DermFM-Zero")
DERMFM_MODEL.eval()
DERMFM_HAS_PREHEAD = hasattr(DERMFM_MODEL.visual, "use_prehead_features")

print("[DermBridge-X] Loading convnextv2_base.fcmae_ft_in22k_in1k_384 (CPU startup)...", flush=True)
CONVNEXT_MODEL = timm.create_model(
    "convnextv2_base.fcmae_ft_in22k_in1k_384", pretrained=True, num_classes=0
).eval()
_CNX_CFG = timm.data.resolve_model_data_config(CONVNEXT_MODEL)
CONVNEXT_TFM = transforms.Compose([
    transforms.Resize((384, 384), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize(mean=_CNX_CFG["mean"], std=_CNX_CFG["std"]),
])

print(
    f"[DermBridge-X] Startup complete in {time.time() - _T0:.1f}s "
    f"({len(FUSION_MODELS)} folds, {len(EXAMPLES_META)} MILK10k examples ready).",
    flush=True,
)


# ---------------------------------------------------------------------------
# Formatting Helpers
# ---------------------------------------------------------------------------
def _format_summary_md(payload: Dict[str, Any]) -> str:
    if not payload.get("ok", False):
        return f"### ⚠️ Notice\n\n{payload.get('error', 'Inference could not be completed.')}"

    defer_flag = bool(payload.get("defer", False))
    icon = "🔴" if defer_flag else "🟢"
    mode_badge = (
        "⚡ Instant Stored Result (0 GPU quota used)"
        if payload.get("mode") == "stored_precomputed"
        else f"🚀 Live ZeroGPU Inference (`{payload.get('inference_seconds', 0):.2f}s` on `{payload.get('device', 'cuda')}`)"
    )

    opt_lines = []
    opt_c = payload.get("biomarkers_clinical")
    opt_d = payload.get("biomarkers_dermoscopic")
    if opt_c:
        opt_lines.append(
            f"- **Clinical View:** Perilesional ITA = `{opt_c['ita_deg']:.1f}°`, "
            f"Hair = `{opt_c['hair_fraction']*100:.2f}%`, Glare = `{opt_c['glare_fraction']*100:.2f}%`, "
            f"Purple ink = `{opt_c['ink_fraction']*100:.2f}%`"
        )
    if opt_d:
        opt_lines.append(
            f"- **Dermoscopic View:** Perilesional ITA = `{opt_d['ita_deg']:.1f}°`, "
            f"Hair = `{opt_d['hair_fraction']*100:.2f}%`, Glare = `{opt_d['glare_fraction']*100:.2f}%`, "
            f"Purple ink = `{opt_d['ink_fraction']*100:.2f}%`"
        )

    concepts = payload.get("diagnostic_concepts", {})
    concepts_str = ", ".join(f"**{k}**: `{v*100:.0f}%`" for k, v in concepts.items())

    return (
        f"### {icon} {payload.get('triage_decision', 'Triage Complete')}\n\n"
        f"- **Execution Mode:** {mode_badge}\n"
        f"- **Input Regime:** `{payload.get('regime', 'Paired Clinical + Dermoscopic')}`\n"
        f"- **Top Prediction:** `{payload['predicted_class']}` ({payload['predicted_name']}) — "
        f"**{payload['confidence']*100:.2f}%**\n"
        f"- **Aggregate Malignant Risk (MEL+BCC+SCCKA+MAL_OTH):** **{payload['malignant_probability']*100:.2f}%**\n"
        f"- **Epistemic Vacuity (u):** `{payload['epistemic_vacuity']:.4f}` "
        f"(80%-coverage threshold τ₈₀ = `{payload['vacuity_threshold_80cov']:.4f}`)\n"
        f"- **Cross-Modal Conflict (C):** `{payload['cross_modal_conflict']:.4f}`\n"
        f"- **Diagnostic Concepts:** {concepts_str}\n\n"
        f"#### DermNorm-Phys Optical Audit\n" + ("\n".join(opt_lines) if opt_lines else "- Optical descriptors computed.")
    )


def _format_top5_labels(payload: Dict[str, Any]) -> Dict[str, float]:
    if not payload.get("ok", False):
        return {}
    return {
        f"{item['code']} — {item['name']}": float(item["probability"])
        for item in payload.get("top5", [])
    }


def _error_response(message: str, extra: Optional[Dict[str, Any]] = None) -> Tuple[str, Dict[str, float], None, None, str]:
    payload: Dict[str, Any] = {"ok": False, "error": str(message)}
    if extra:
        payload.update(extra)
    return _format_summary_md(payload), {}, None, None, json.dumps(payload, indent=2)


# ---------------------------------------------------------------------------
# Core GPU Inference (Runs INSIDE @spaces.GPU)
# ---------------------------------------------------------------------------
def _execute_live_pipeline_on_device(
    clinical_img: Optional[Image.Image],
    dermoscopic_img: Optional[Image.Image],
    age: Optional[float],
    sex: str,
    site: str,
    generate_xai: bool = True,
    use_tta: bool = True,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[str, Dict[str, float], Optional[Image.Image], Optional[Image.Image], str]:
    t0 = time.time()
    if clinical_img is None and dermoscopic_img is None:
        return _error_response("Please provide at least one clinical close-up or dermoscopic lesion image.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    has_clin = 1.0 if clinical_img is not None else 0.0
    has_derm = 1.0 if dermoscopic_img is not None else 0.0

    clin_raw = _to_rgb_uint8(clinical_img, 384) if clinical_img is not None else None
    derm_raw = _to_rgb_uint8(dermoscopic_img, 384) if dermoscopic_img is not None else None

    clin_norm, clin_desc_dict = None, None
    derm_norm, derm_desc_dict = None, None
    if clin_raw is not None:
        clin_norm, c_desc = NORM_PHYS(clin_raw, view_type="clinical_close_up")
        clin_desc_dict = c_desc.to_dict()
    if derm_raw is not None:
        derm_norm, d_desc = NORM_PHYS(derm_raw, view_type="dermoscopic")
        derm_desc_dict = d_desc.to_dict()

    batch_imgs: List[np.ndarray] = []
    slots: Dict[str, int] = {}
    for key, arr in (
        ("c_raw", clin_raw), ("c_norm", clin_norm),
        ("d_raw", derm_raw), ("d_norm", derm_norm),
    ):
        if arr is not None:
            slots[key] = len(batch_imgs)
            batch_imgs.append(arr)

    try:
        # 1. DermFM-Zero feature extraction (1024-d prehead + 768-d CLIP)
        DERMFM_MODEL.to(device)
        vit_vecs: List[np.ndarray] = []
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=use_amp):
            for arr in batch_imgs:
                pil = Image.fromarray(arr)
                views = [DERMFM_PREPROCESS(pil)]
                if use_tta:
                    views.append(DERMFM_PREPROCESS(ImageOps.mirror(pil)))
                x = torch.stack(views, dim=0).to(device)

                if DERMFM_HAS_PREHEAD:
                    DERMFM_MODEL.visual.use_prehead_features = False
                fc = DERMFM_MODEL.encode_image(x)
                fc = fc / fc.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                fc = fc.mean(dim=0, keepdim=True)
                fc = fc / fc.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                clip_np = fc[0].detach().cpu().float().numpy()

                if DERMFM_HAS_PREHEAD:
                    DERMFM_MODEL.visual.use_prehead_features = True
                    fp = DERMFM_MODEL.encode_image(x)
                    fp = fp.mean(dim=0).detach().cpu().float().numpy()
                    pre_np = l2_norm_np(fp[None, :])[0]
                else:
                    pre_np = np.zeros(1024, dtype=np.float32)

                vit_vecs.append(l2_norm_np(np.concatenate([pre_np, clip_np], axis=0)[None, :])[0])
        DERMFM_MODEL.to("cpu")

        # 2. ConvNeXt-V2-Base feature extraction + spatial Eigen-CAM
        CONVNEXT_MODEL.to(device)
        cnn_vecs: List[np.ndarray] = []
        cnn_cams: List[Optional[np.ndarray]] = []
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=use_amp):
            for arr in batch_imgs:
                pil = Image.fromarray(arr)
                x1 = CONVNEXT_TFM(pil).unsqueeze(0).to(device)
                feat_map = CONVNEXT_MODEL.forward_features(x1)
                f1 = CONVNEXT_MODEL.forward_head(feat_map, pre_logits=True)
                if use_tta:
                    x2 = CONVNEXT_TFM(ImageOps.mirror(pil)).unsqueeze(0).to(device)
                    f2 = CONVNEXT_MODEL(x2)
                    f = 0.5 * (f1 + f2)
                else:
                    f = f1
                cnn_vecs.append(l2_norm_np(f.detach().cpu().float().numpy())[0])
                cnn_cams.append(spatial_eigencam(feat_map) if generate_xai else None)
        CONVNEXT_MODEL.to("cpu")

        # 3. 5-Fold Frozen DermBridgeXV2 Evidential Fusion
        z_vit = np.zeros(1792, dtype=np.float32)
        z_cnn = np.zeros(1024, dtype=np.float32)

        def _t(a: np.ndarray, dtype=torch.float32) -> torch.Tensor:
            arr = np.asarray(a)
            if arr.ndim == 1:
                arr = arr[None, :]
            return torch.tensor(arr, dtype=dtype, device=device)

        cont_v, cont_m, cat_v = build_single_tabular(
            clin_desc=clin_desc_dict,
            derm_desc=derm_desc_dict,
            age=float(age) if (age is not None and float(age) > 0) else None,
            sex="Unknown" if (not sex or sex == "Unknown") else sex.lower(),
            site="Unknown" if (not site or site == "Unknown") else site,
        )

        t_vr_c = _t(vit_vecs[slots["c_raw"]] if "c_raw" in slots else z_vit)
        t_vn_c = _t(vit_vecs[slots["c_norm"]] if "c_norm" in slots else z_vit)
        t_cr_c = _t(cnn_vecs[slots["c_raw"]] if "c_raw" in slots else z_cnn)
        t_cn_c = _t(cnn_vecs[slots["c_norm"]] if "c_norm" in slots else z_cnn)
        t_vr_d = _t(vit_vecs[slots["d_raw"]] if "d_raw" in slots else z_vit)
        t_vn_d = _t(vit_vecs[slots["d_norm"]] if "d_norm" in slots else z_vit)
        t_cr_d = _t(cnn_vecs[slots["d_raw"]] if "d_raw" in slots else z_cnn)
        t_cn_d = _t(cnn_vecs[slots["d_norm"]] if "d_norm" in slots else z_cnn)
        t_cv = _t(cont_v)
        t_cm = _t(cont_m)
        t_cat = _t(cat_v, dtype=torch.long)
        hc = torch.tensor([has_clin], dtype=torch.float32, device=device)
        hd = torch.tensor([has_derm], dtype=torch.float32, device=device)
        hm = torch.tensor([1.0], dtype=torch.float32, device=device)

        fold_probs, vacs, confs, g_clins, g_derms, concepts = [], [], [], [], [], []
        tau = float(FUSION_META["prior_tau"])
        with torch.no_grad():
            for model, pri in zip(FUSION_MODELS, FUSION_META["fold_train_priors"]):
                model.to(device)
                out = model(
                    t_vr_c, t_vn_c, t_cr_c, t_cn_c,
                    t_vr_d, t_vn_d, t_cr_d, t_cn_d,
                    t_cv, t_cm, t_cat,
                    has_clin=hc, has_derm=hd, has_meta=hm,
                )
                p_cal = prior_adjust(out["probs"][0].detach().cpu().numpy(), pri, tau=tau)
                fold_probs.append(p_cal)
                vacs.append(float(out["vacuity"][0].item()))
                confs.append(float(out["conflict"][0].item()))
                g_clins.append(float(out["gamma_clin"][0].item()))
                g_derms.append(float(out["gamma_derm"][0].item()))
                concepts.append(out["diag_concept_probs"][0].detach().cpu().numpy())
                model.to("cpu")
    finally:
        DERMFM_MODEL.to("cpu")
        CONVNEXT_MODEL.to("cpu")
        for _m in FUSION_MODELS:
            _m.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    probs = np.mean(fold_probs, axis=0)
    probs = probs / max(float(probs.sum()), 1e-8)
    vac = float(np.mean(vacs))
    conf = float(np.mean(confs))
    con_vec = np.mean(concepts, axis=0)

    classes = FUSION_META["class_names"]
    top_idx = int(np.argmax(probs))
    top_code = classes[top_idx]
    mal_prob = float(sum(probs[k] for k, c in enumerate(classes) if CLASS_SEVERITY.get(c, 0) == 2))
    premal_prob = float(sum(probs[k] for k, c in enumerate(classes) if CLASS_SEVERITY.get(c, 0) == 1))
    tau_80 = float(FUSION_META["vacuity_tau_80"])
    defer_flag = bool(vac > tau_80)

    ranked = sorted(
        [
            {
                "code": classes[k],
                "name": CLASS_DISPLAY_NAMES.get(classes[k], classes[k]),
                "probability": round(float(probs[k]), 4),
                "severity": int(CLASS_SEVERITY.get(classes[k], 0)),
            }
            for k in range(len(classes))
        ],
        key=lambda item: item["probability"],
        reverse=True,
    )

    primary_norm = derm_norm if derm_norm is not None else clin_norm
    primary_cam = cnn_cams[slots["d_norm"]] if "d_norm" in slots else cnn_cams[slots["c_norm"]]
    saliency_rgb = render_saliency_overlay(primary_norm, primary_cam) if generate_xai else primary_norm

    elapsed = round(time.time() - t0, 2)
    regime = (
        "Paired Clinical + Dermoscopic"
        if (has_clin and has_derm)
        else ("Clinical-Only (CrossMod-Bridge Active)" if has_clin else "Dermoscopic-Only (CrossMod-Bridge Active)")
    )

    payload: Dict[str, Any] = {
        "ok": True,
        "error": None,
        "mode": "live_zerogpu",
        "regime": regime,
        "predicted_class": top_code,
        "predicted_name": CLASS_DISPLAY_NAMES.get(top_code, top_code),
        "confidence": round(float(probs[top_idx]), 4),
        "malignant_probability": round(mal_prob, 4),
        "premalignant_probability": round(premal_prob, 4),
        "epistemic_vacuity": round(vac, 4),
        "vacuity_threshold_80cov": round(tau_80, 4),
        "cross_modal_conflict": round(conf, 4),
        "defer": defer_flag,
        "triage_decision": (
            "DEFER FOR SPECIALIST REVIEW (High Epistemic Uncertainty)"
            if defer_flag
            else "AUTONOMOUS TRIAGE CANDIDATE (Low Epistemic Uncertainty — Research Only)"
        ),
        "photometric_gate_clinical": round(float(np.mean(g_clins)), 4),
        "photometric_gate_dermoscopic": round(float(np.mean(g_derms)), 4),
        "diagnostic_concepts": {
            DIAGNOSTIC_CONCEPT_NAMES[i]: round(float(con_vec[i]), 4)
            for i in range(min(len(DIAGNOSTIC_CONCEPT_NAMES), len(con_vec)))
        },
        "top5": ranked[:5],
        "all_probabilities": {classes[k]: round(float(probs[k]), 4) for k in range(len(classes))},
        "biomarkers_clinical": clin_desc_dict,
        "biomarkers_dermoscopic": derm_desc_dict,
        "inference_seconds": elapsed,
        "device": str(device),
        "variant": "focused",
    }
    if extra_meta:
        payload.update(extra_meta)

    return (
        _format_summary_md(payload),
        _format_top5_labels(payload),
        Image.fromarray(primary_norm),
        Image.fromarray(saliency_rgb),
        json.dumps(payload, indent=2),
    )


# ---------------------------------------------------------------------------
# Public API Endpoints (/examples, /run_example, /run_example_live, /predict)
# ---------------------------------------------------------------------------
def api_examples() -> str:
    """List available de-identified public MILK10k examples (NO GPU used)."""
    try:
        items = [
            {
                "id": ex["id"],
                "title": ex["title"],
                "milk10k_lesion_id": ex["milk10k_lesion_id"],
                "true_class": ex["true_class"],
                "age": ex["age"],
                "sex": ex["sex"],
                "site": ex["site"],
                "licence": ex["licence"],
            }
            for ex in EXAMPLES_META
        ]
        return json.dumps(
            {"ok": True, "error": None, "model_repo": MODEL_REPO_ID, "examples": items},
            indent=2,
        )
    except Exception as exc:
        return json.dumps({"ok": False, "error": f"Failed to list examples: {exc}", "examples": []})


def api_run_example(example_id: str):
    """Return precomputed stored JSON result + preview images for an example (NO GPU used)."""
    try:
        slug = (example_id or "").strip()
        if slug not in STORED_RESULTS:
            slug = EXAMPLE_IDS[0]
        payload = dict(STORED_RESULTS[slug])
        payload["ok"] = True
        payload["error"] = None
        assets = EXAMPLE_ASSETS[slug]
        return (
            _format_summary_md(payload),
            _format_top5_labels(payload),
            Image.open(assets["clinical"]).convert("RGB"),
            Image.open(assets["dermoscopic"]).convert("RGB"),
            Image.open(assets["repaired"]).convert("RGB"),
            Image.open(assets["saliency"]).convert("RGB"),
            json.dumps(payload, indent=2),
        )
    except Exception as exc:
        err_json = json.dumps({"ok": False, "error": f"Failed to load stored example '{example_id}': {exc}"})
        return f"### ⚠️ Error\n\n{exc}", {}, None, None, None, None, err_json


@spaces.GPU(duration=35)
def api_run_example_live(example_id: str):
    """Run the real DermBridge-X model live on ZeroGPU (A10G) for a stored MILK10k example."""
    try:
        slug = (example_id or "").strip()
        if slug not in EXAMPLE_BY_ID:
            return _error_response(f"Unknown example_id '{example_id}'. Valid IDs: {EXAMPLE_IDS}")
        ex = EXAMPLE_BY_ID[slug]
        assets = EXAMPLE_ASSETS[slug]
        c_pil = Image.open(assets["clinical"]).convert("RGB")
        d_pil = Image.open(assets["dermoscopic"]).convert("RGB")
        return _execute_live_pipeline_on_device(
            clinical_img=c_pil,
            dermoscopic_img=d_pil,
            age=ex.get("age"),
            sex=ex.get("sex", "Unknown"),
            site=ex.get("site", "Unknown"),
            generate_xai=True,
            use_tta=True,
            extra_meta={
                "example_id": slug,
                "title": ex["title"],
                "milk10k_lesion_id": ex["milk10k_lesion_id"],
                "true_class": ex["true_class"],
            },
        )
    except Exception as exc:
        return _error_response(f"Live ZeroGPU run failed: {exc}", extra={"example_id": example_id})


@spaces.GPU(duration=35)
def api_predict(
    clinical_img: Optional[Image.Image],
    dermoscopic_img: Optional[Image.Image],
    age: Optional[float] = 60,
    sex: str = "Unknown",
    site: str = "Unknown",
    generate_xai: bool = True,
):
    """Run the real DermBridge-X model live on ZeroGPU (A10G) on uploaded image(s) in memory."""
    try:
        return _execute_live_pipeline_on_device(
            clinical_img=clinical_img,
            dermoscopic_img=dermoscopic_img,
            age=age,
            sex=sex,
            site=site,
            generate_xai=bool(generate_xai),
            use_tta=True,
        )
    except Exception as exc:
        return _error_response(f"Prediction failed: {exc}")


# ---------------------------------------------------------------------------
# Gradio User Interface
# ---------------------------------------------------------------------------
DISCLAIMER_HTML = """
<div style="background:#fff4e5;border:1px solid #f59e0b;border-left:5px solid #d97706;padding:12px 16px;border-radius:8px;color:#451a03 !important;font-size:14px;line-height:1.5;margin-bottom:12px;">
  <strong style="color:#451a03 !important;">Research &amp; Educational Prototype Only — Not a Medical Device:</strong>
  <span style="color:#451a03 !important;">DermBridge-X is a thesis research model and is <strong style="color:#7c2d12 !important;">NOT</strong> intended for clinical diagnosis, skin cancer screening, or patient care.
  Uploaded images are processed strictly in memory and are never stored. All example cases are public, de-identified images from <strong style="color:#451a03 !important;">MILK10k (CC BY-NC 4.0)</strong>.</span>
</div>
"""

EXAMPLE_CHOICES = [(f"{ex['title']} ({ex['id']})", ex["id"]) for ex in EXAMPLES_META]

with gr.Blocks(title="DermBridge-X — ZeroGPU Live Demo", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# DermBridge-X — ZeroGPU Skin Lesion Triage\n"
        "Inspect **instant precomputed results** for public de-identified MILK10k lesions (zero GPU quota) "
        "or click **Run It Live on ZeroGPU** / upload your own clinical & dermoscopic images to execute the "
        "complete `DermNorm-Phys` + `DermFM-Zero` + `ConvNeXt-V2-Base` + 5-Fold `DermBridgeXV2` pipeline on free A10G ZeroGPU."
    )
    gr.HTML(DISCLAIMER_HTML)

    with gr.Tabs():
        with gr.Tab("Instant Examples + Run Live (ZeroGPU)"):
            with gr.Row():
                ex_selector = gr.Dropdown(
                    choices=EXAMPLE_CHOICES,
                    value=EXAMPLE_IDS[0],
                    label="Select Public De-Identified MILK10k Example (CC BY-NC 4.0)",
                    scale=3,
                )
                ex_stored_btn = gr.Button("Load Stored Result (Instant, 0 GPU)", variant="secondary", scale=1)
                ex_live_btn = gr.Button("Run It Live on ZeroGPU (A10G)", variant="primary", scale=1)

            with gr.Row():
                ex_clin_img = gr.Image(type="pil", label="Clinical Input", interactive=False)
                ex_derm_img = gr.Image(type="pil", label="Dermoscopic Input", interactive=False)

            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("#### Stored Precomputed Result (Always Available, 0 GPU Quota)")
                    ex_summary_out = gr.Markdown()
                    ex_probs_out = gr.Label(num_top_classes=5, label="Stored Top-5 Calibrated Probabilities")
                    with gr.Row():
                        ex_rep_out = gr.Image(type="pil", label="Repaired View", interactive=False)
                        ex_xai_out = gr.Image(type="pil", label="Saliency Overlay", interactive=False)
                    ex_json_out = gr.Code(language="json", label="Stored Result JSON")

                with gr.Column(scale=1):
                    gr.Markdown("#### Live ZeroGPU Result (Click 'Run It Live on ZeroGPU')")
                    ex_live_summary = gr.Markdown(
                        value="Click **Run It Live on ZeroGPU (A10G)** above to execute the full neural pipeline live on GPU. "
                        "If your free daily ZeroGPU quota is exhausted, the stored result on the left remains available."
                    )
                    ex_live_probs = gr.Label(num_top_classes=5, label="Live ZeroGPU Top-5 Probabilities")
                    with gr.Row():
                        ex_live_rep = gr.Image(type="pil", label="Live Repaired", interactive=False)
                        ex_live_xai = gr.Image(type="pil", label="Live Eigen-CAM", interactive=False)
                    ex_live_json = gr.Code(language="json", label="Live ZeroGPU JSON")

        with gr.Tab("Upload Your Own Image(s) — Live ZeroGPU"):
            with gr.Row():
                with gr.Column(scale=1):
                    clin_in = gr.Image(type="pil", label="Clinical Close-Up Photo (optional if dermoscopy provided)")
                    derm_in = gr.Image(type="pil", label="Dermoscopic Image (optional if clinical photo provided)")
                    with gr.Row():
                        age_in = gr.Number(value=60, minimum=0, maximum=100, label="Patient Age (0 = unknown)")
                        sex_in = gr.Dropdown(choices=["Unknown", "Male", "Female"], value="Unknown", label="Sex")
                        site_in = gr.Dropdown(choices=SITE_CHOICES, value="Unknown", label="Anatomical Site")
                    xai_in = gr.Checkbox(value=True, label="Generate ConvNeXt-V2 Eigen-CAM Spatial Saliency Overlay")
                    predict_btn = gr.Button("Run Live Prediction on ZeroGPU (A10G)", variant="primary")

                with gr.Column(scale=1):
                    pred_summary_out = gr.Markdown(
                        value="Upload a clinical close-up, a dermoscopic image, or both, then click **Run Live Prediction on ZeroGPU**."
                    )
                    pred_probs_out = gr.Label(num_top_classes=5, label="Top-5 Calibrated Class Probabilities")
                    with gr.Row():
                        pred_rep_out = gr.Image(type="pil", label="DermNorm-Phys Repaired View", interactive=False)
                        pred_xai_out = gr.Image(type="pil", label="ConvNeXt-V2 Eigen-CAM Saliency", interactive=False)
                    pred_json_out = gr.Code(language="json", label="Structured JSON Output")

        with gr.Tab("API Reference"):
            gr.Markdown(
                "Named Gradio API endpoints exposed for `gradio_client` and `@gradio/client`:\n"
                "- `/examples` — List public MILK10k example cases (no GPU)\n"
                "- `/run_example` — Return precomputed stored JSON + images for an `example_id` (no GPU)\n"
                "- `/run_example_live` — Run the full model live on ZeroGPU for an `example_id`\n"
                "- `/predict` — Run the full model live on ZeroGPU for uploaded image(s)\n"
            )
            list_btn = gr.Button("Inspect /examples JSON (No GPU)")
            examples_json_box = gr.Code(language="json", label="/examples Output")

    # Wire all 4 required API endpoints + instant startup load
    list_btn.click(fn=api_examples, inputs=[], outputs=[examples_json_box], api_name="examples")

    ex_selector.change(
        fn=api_run_example,
        inputs=[ex_selector],
        outputs=[ex_summary_out, ex_probs_out, ex_clin_img, ex_derm_img, ex_rep_out, ex_xai_out, ex_json_out],
        api_name=False,
    )
    ex_stored_btn.click(
        fn=api_run_example,
        inputs=[ex_selector],
        outputs=[ex_summary_out, ex_probs_out, ex_clin_img, ex_derm_img, ex_rep_out, ex_xai_out, ex_json_out],
        api_name="run_example",
    )
    ex_live_btn.click(
        fn=api_run_example_live,
        inputs=[ex_selector],
        outputs=[ex_live_summary, ex_live_probs, ex_live_rep, ex_live_xai, ex_live_json],
        api_name="run_example_live",
    )
    predict_btn.click(
        fn=api_predict,
        inputs=[clin_in, derm_in, age_in, sex_in, site_in, xai_in],
        outputs=[pred_summary_out, pred_probs_out, pred_rep_out, pred_xai_out, pred_json_out],
        api_name="predict",
    )

    demo.load(
        fn=api_run_example,
        inputs=[ex_selector],
        outputs=[ex_summary_out, ex_probs_out, ex_clin_img, ex_derm_img, ex_rep_out, ex_xai_out, ex_json_out],
        api_name=False,
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")))
