"""
Release smoke test for DermBridge-X.

Verifies:
  1. DermNorm-Phys optical standardization & 8-d skin-optics descriptor extraction
     runs cleanly on a real public MILK10k CC BY-NC 4.0 example image.
  2. Frozen 5-fold DermBridgeXV2 weights load cleanly from local Hub bundle
     (via DERMBRIDGE_LOCAL_BUNDLE or sibling DermBridge-X-Hub-Bundle) or HF Hub.
  3. Forward inference produces valid calibrated 11-class probabilities, epistemic
     vacuity in (0, 1), cross-modal conflict in [0, 1), and a lesion saliency overlay.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from dermbridge_x import (
    MILK10K_CLASSES,
    DermBridgeXPredictor,
    DermNormPhys,
    render_saliency_overlay,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOCAL_BUNDLE = REPO_ROOT.parent / "DermBridge-X-Hub-Bundle"


def _resolve_bundle() -> Path | None:
    env_dir = os.environ.get("DERMBRIDGE_LOCAL_BUNDLE")
    if env_dir and (Path(env_dir) / "config.json").exists():
        return Path(env_dir)
    if (DEFAULT_LOCAL_BUNDLE / "config.json").exists():
        return DEFAULT_LOCAL_BUNDLE
    return None


def test_dermnorm_phys_optical_repair_and_saliency():
    img_path = REPO_ROOT / "space" / "examples" / "example_1_mel_dermoscopic.jpg"
    assert img_path.exists(), f"Bundled example image missing: {img_path}"
    rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
    norm = DermNormPhys()
    repaired, desc = norm(rgb, view_type="dermoscopic")
    assert repaired.shape == rgb.shape and repaired.dtype == np.uint8
    d = desc.to_dict()
    assert -90.0 <= d["ita_deg"] <= 90.0
    assert 0.0 <= d["hair_fraction"] <= 1.0
    assert 0.0 <= d["ink_fraction"] <= 1.0
    overlay = render_saliency_overlay(repaired)
    assert overlay.shape == repaired.shape and overlay.dtype == np.uint8


def test_frozen_model_loads_and_runs_one_example():
    local_bundle = _resolve_bundle()
    predictor = DermBridgeXPredictor(
        repo_id="sani0185/DermBridge-X",
        variant="focused",
        local_dir=local_bundle,
        device="cpu",
    )
    assert len(predictor.models) == 5

    if local_bundle is not None:
        emb_file = local_bundle / "examples" / "example_embeddings.npz"
        meta_file = local_bundle / "examples" / "examples_meta.json"
    else:
        from huggingface_hub import hf_hub_download

        emb_file = Path(hf_hub_download(repo_id="sani0185/DermBridge-X", filename="examples/example_embeddings.npz"))
        meta_file = Path(hf_hub_download(repo_id="sani0185/DermBridge-X", filename="examples/examples_meta.json"))

    z = np.load(emb_file)
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    ex = meta[0]
    slug = ex["id"]

    res = predictor.predict_from_embeddings(
        z[f"{slug}__focused_vit_raw_c"].astype(np.float32),
        z[f"{slug}__focused_vit_norm_c"].astype(np.float32),
        z[f"{slug}__focused_cnn_raw_c"].astype(np.float32),
        z[f"{slug}__focused_cnn_norm_c"].astype(np.float32),
        z[f"{slug}__focused_vit_raw_d"].astype(np.float32),
        z[f"{slug}__focused_vit_norm_d"].astype(np.float32),
        z[f"{slug}__focused_cnn_raw_d"].astype(np.float32),
        z[f"{slug}__focused_cnn_norm_d"].astype(np.float32),
        z[f"{slug}__cont_v"].astype(np.float32),
        z[f"{slug}__cont_m"].astype(np.float32),
        z[f"{slug}__cat_v"].astype(np.int64),
    )

    assert res["predicted_class"] in MILK10K_CLASSES
    assert res["predicted_class"] == ex["true_class"]
    probs_sum = sum(res["all_probabilities"].values())
    assert abs(probs_sum - 1.0) < 0.02
    assert 0.0 < res["epistemic_vacuity"] < 1.0
    assert 0.0 <= res["cross_modal_conflict"] < 1.0
    assert 0.0 <= res["malignant_probability"] <= 1.0
    assert len(res["top5"]) == 5
