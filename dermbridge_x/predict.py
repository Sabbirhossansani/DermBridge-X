"""
End-to-End Inference Pipeline & CLI for DermBridge-X.

Supports two execution modes:
  1. Live pixel inference (`predict_images`):
     RGB image(s) -> DermNorm-Phys optical repair + 8-d biomarkers ->
     DermFM-Zero (1024-d prehead + 768-d CLIP) + ConvNeXt-V2-Base (1024-d + spatial Eigen-CAM) ->
     Frozen 5-fold DermBridgeXV2 Branch B ensemble -> Bayes prior calibration ->
     Epistemic vacuity triage & interpretability output.
  2. Cached-embedding inference (`predict_from_embeddings`):
     Fast, deterministic execution directly on pre-extracted embeddings for bundled MILK10k
     examples and automated CI/release smoke tests.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from dermbridge_x.losses import CLASS_SEVERITY, MILK10K_CLASSES
from dermbridge_x.model import (
    CLASS_DISPLAY_NAMES,
    DIAGNOSTIC_CONCEPT_NAMES,
    build_single_tabular,
    l2_norm_np,
    load_dermbridge_x,
    prior_adjust,
)
from dermbridge_x.preprocessing import DermNormPhys
from dermbridge_x.xai import render_saliency_overlay, spatial_eigencam


def _ensure_dermfm_open_clip_on_path() -> Path:
    """
    Ensure the official SiyuanYan1/DermFM-Zero bundled open_clip fork is on sys.path.
    Upstream PyPI open_clip_torch cannot load redlessone/DermFM-Zero checkpoints.
    """
    cache_root = Path(os.environ.get("DERMBRIDGE_CACHE_DIR", Path.home() / ".cache" / "dermbridge_x"))
    repo_dir = cache_root / "DermFM-Zero"
    src_dir = repo_dir / "src"
    if not (src_dir / "open_clip").exists():
        cache_root.mkdir(parents=True, exist_ok=True)
        cloned = False
        try:
            subprocess.run(
                ["git", "clone", "--depth", "1", "https://github.com/SiyuanYan1/DermFM-Zero.git", str(repo_dir)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            cloned = (src_dir / "open_clip").exists()
        except Exception:
            cloned = False

        if not cloned:
            zip_path = cache_root / "dermfm_zero.zip"
            urllib.request.urlretrieve(
                "https://github.com/SiyuanYan1/DermFM-Zero/archive/refs/heads/main.zip",
                str(zip_path),
            )
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(cache_root)
            extracted = cache_root / "DermFM-Zero-main"
            if extracted.exists() and not repo_dir.exists():
                extracted.rename(repo_dir)
            if zip_path.exists():
                zip_path.unlink()

    src_str = str(src_dir)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)
    return src_dir


def _to_rgb_uint8(img: Image.Image | np.ndarray | str | Path, size: int = 384) -> np.ndarray:
    if isinstance(img, (str, Path)):
        pil = Image.open(img).convert("RGB")
        arr = np.asarray(pil, dtype=np.uint8)
    elif isinstance(img, Image.Image):
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    else:
        arr = np.asarray(img)
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        elif arr.shape[-1] == 4:
            arr = arr[..., :3]
        arr = arr.astype(np.uint8)
    if arr.shape[0] != size or arr.shape[1] != size:
        arr = cv2.resize(arr, (size, size), interpolation=cv2.INTER_AREA)
    return arr


class DermBridgeXPredictor:
    """High-level DermBridge-X inference engine (Branch B live + offline cached)."""

    def __init__(
        self,
        repo_id: str = "sani0185/DermBridge-X",
        variant: str = "focused",
        local_dir: Optional[str | Path] = None,
        device: Optional[str] = None,
        keep_backbones_loaded: bool = False,
        use_tta: bool = True,
    ):
        self.repo_id = repo_id
        self.variant = variant
        self.local_dir = Path(local_dir) if local_dir is not None else None
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.keep_backbones_loaded = keep_backbones_loaded
        self.use_tta = use_tta

        self.norm = DermNormPhys()
        self.models, self.meta = load_dermbridge_x(
            repo_id=repo_id,
            variant=variant,
            local_dir=local_dir,
            device=self.device,
        )
        self._dermfm_model = None
        self._dermfm_preprocess = None
        self._convnext_model = None
        self._convnext_tfm = None

    def _load_dermfm(self):
        if self._dermfm_model is not None:
            return self._dermfm_model, self._dermfm_preprocess
        _ensure_dermfm_open_clip_on_path()
        # Clear any previously imported incompatible open_clip module if needed
        import open_clip

        model, _, preprocess = open_clip.create_model_and_transforms("hf-hub:redlessone/DermFM-Zero")
        model = model.to(self.device).eval()
        if self.keep_backbones_loaded:
            self._dermfm_model = model
            self._dermfm_preprocess = preprocess
        return model, preprocess

    def _load_convnext(self):
        if self._convnext_model is not None:
            return self._convnext_model, self._convnext_tfm
        import timm
        from torchvision import transforms

        model = timm.create_model(
            "convnextv2_base.fcmae_ft_in22k_in1k_384", pretrained=True, num_classes=0
        ).to(self.device).eval()
        cfg = timm.data.resolve_model_data_config(model)
        tfm = transforms.Compose([
            transforms.Resize((384, 384), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=cfg["mean"], std=cfg["std"]),
        ])
        if self.keep_backbones_loaded:
            self._convnext_model = model
            self._convnext_tfm = tfm
        return model, tfm

    @torch.no_grad()
    def _extract_dermfm_batch(self, images_rgb: List[np.ndarray]) -> List[np.ndarray]:
        model, preprocess = self._load_dermfm()
        has_prehead = hasattr(model.visual, "use_prehead_features")
        out_vecs: List[np.ndarray] = []

        for arr in images_rgb:
            pil = Image.fromarray(arr)
            views = [preprocess(pil)]
            if self.use_tta:
                views.append(preprocess(ImageOps.mirror(pil)))
            x = torch.stack(views, dim=0).to(self.device)

            if has_prehead:
                model.visual.use_prehead_features = False
            fc = model.encode_image(x)
            fc = fc / fc.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            fc = fc.mean(dim=0, keepdim=True)
            fc = fc / fc.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            clip_np = fc[0].detach().cpu().float().numpy()

            if has_prehead:
                model.visual.use_prehead_features = True
                fp = model.encode_image(x)
                fp = fp.mean(dim=0).detach().cpu().float().numpy()
                pre_np = l2_norm_np(fp[None, :])[0]
            else:
                pre_np = np.zeros(1024, dtype=np.float32)

            vec = l2_norm_np(np.concatenate([pre_np, clip_np], axis=0)[None, :])[0]
            out_vecs.append(vec)

        if not self.keep_backbones_loaded:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return out_vecs

    @torch.no_grad()
    def _extract_convnext_batch(
        self, images_rgb: List[np.ndarray], return_cams: bool = True
    ) -> Tuple[List[np.ndarray], List[Optional[np.ndarray]]]:
        model, tfm = self._load_convnext()
        out_vecs: List[np.ndarray] = []
        out_cams: List[Optional[np.ndarray]] = []

        for arr in images_rgb:
            pil = Image.fromarray(arr)
            x1 = tfm(pil).unsqueeze(0).to(self.device)
            feat_map = model.forward_features(x1)
            f1 = model.forward_head(feat_map, pre_logits=True)
            if self.use_tta:
                x2 = tfm(ImageOps.mirror(pil)).unsqueeze(0).to(self.device)
                f2 = model(x2)
                f = 0.5 * (f1 + f2)
            else:
                f = f1
            vec = l2_norm_np(f.detach().cpu().float().numpy())[0]
            out_vecs.append(vec)
            out_cams.append(spatial_eigencam(feat_map) if return_cams else None)

        if not self.keep_backbones_loaded:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return out_vecs, out_cams

    @torch.no_grad()
    def predict_from_embeddings(
        self,
        vit_raw_c: np.ndarray,
        vit_norm_c: np.ndarray,
        cnn_raw_c: np.ndarray,
        cnn_norm_c: np.ndarray,
        vit_raw_d: np.ndarray,
        vit_norm_d: np.ndarray,
        cnn_raw_d: np.ndarray,
        cnn_norm_d: np.ndarray,
        cont_v: np.ndarray,
        cont_m: np.ndarray,
        cat_v: np.ndarray,
        has_clin: float = 1.0,
        has_derm: float = 1.0,
        has_meta: float = 1.0,
    ) -> Dict[str, Any]:
        """Run the frozen 5-fold DermBridgeXV2 ensemble directly on prepared embeddings."""
        def _t(a: np.ndarray, dtype=torch.float32) -> torch.Tensor:
            arr = np.asarray(a)
            if arr.ndim == 1:
                arr = arr[None, :]
            return torch.tensor(arr, dtype=dtype, device=self.device)

        t_vr_c = _t(vit_raw_c)
        t_vn_c = _t(vit_norm_c)
        t_cr_c = _t(cnn_raw_c)
        t_cn_c = _t(cnn_norm_c)
        t_vr_d = _t(vit_raw_d)
        t_vn_d = _t(vit_norm_d)
        t_cr_d = _t(cnn_raw_d)
        t_cn_d = _t(cnn_norm_d)
        t_cv = _t(cont_v)
        t_cm = _t(cont_m)
        t_cat = _t(cat_v, dtype=torch.long)
        hc = torch.tensor([has_clin], dtype=torch.float32, device=self.device)
        hd = torch.tensor([has_derm], dtype=torch.float32, device=self.device)
        hm = torch.tensor([has_meta], dtype=torch.float32, device=self.device)

        fold_probs = []
        vacs, confs, g_clins, g_derms, concepts = [], [], [], [], []
        tau = float(self.meta["prior_tau"])

        for model, pri in zip(self.models, self.meta["fold_train_priors"]):
            out = model(
                t_vr_c, t_vn_c, t_cr_c, t_cn_c,
                t_vr_d, t_vn_d, t_cr_d, t_cn_d,
                t_cv, t_cm, t_cat,
                has_clin=hc, has_derm=hd, has_meta=hm,
            )
            p_raw = out["probs"][0].detach().cpu().numpy()
            p_cal = prior_adjust(p_raw, pri, tau=tau)
            fold_probs.append(p_cal)
            vacs.append(float(out["vacuity"][0].item()))
            confs.append(float(out["conflict"][0].item()))
            g_clins.append(float(out["gamma_clin"][0].item()))
            g_derms.append(float(out["gamma_derm"][0].item()))
            concepts.append(out["diag_concept_probs"][0].detach().cpu().numpy())

        probs = np.mean(fold_probs, axis=0)
        probs = probs / max(float(probs.sum()), 1e-8)
        vac = float(np.mean(vacs))
        conf = float(np.mean(confs))
        g_c = float(np.mean(g_clins))
        g_d = float(np.mean(g_derms))
        con_vec = np.mean(concepts, axis=0)

        classes = self.meta["class_names"]
        top_idx = int(np.argmax(probs))
        top_code = classes[top_idx]
        mal_prob = float(sum(probs[k] for k, c in enumerate(classes) if CLASS_SEVERITY.get(c, 0) == 2))
        premal_prob = float(sum(probs[k] for k, c in enumerate(classes) if CLASS_SEVERITY.get(c, 0) == 1))
        tau_80 = float(self.meta["vacuity_tau_80"])
        defer = bool(vac > tau_80)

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

        return {
            "predicted_class": top_code,
            "predicted_name": CLASS_DISPLAY_NAMES.get(top_code, top_code),
            "confidence": round(float(probs[top_idx]), 4),
            "malignant_probability": round(mal_prob, 4),
            "premalignant_probability": round(premal_prob, 4),
            "epistemic_vacuity": round(vac, 4),
            "vacuity_threshold_80cov": round(tau_80, 4),
            "cross_modal_conflict": round(conf, 4),
            "defer_to_dermatologist": defer,
            "triage_decision": (
                "DEFER FOR SPECIALIST REVIEW (High Epistemic Uncertainty)"
                if defer
                else "AUTONOMOUS TRIAGE CANDIDATE (Low Epistemic Uncertainty — Research Only)"
            ),
            "photometric_gate_clinical": round(g_c, 4),
            "photometric_gate_dermoscopic": round(g_d, 4),
            "diagnostic_concepts": {
                DIAGNOSTIC_CONCEPT_NAMES[i]: round(float(con_vec[i]), 4)
                for i in range(min(len(DIAGNOSTIC_CONCEPT_NAMES), len(con_vec)))
            },
            "top5": ranked[:5],
            "all_probabilities": {classes[k]: round(float(probs[k]), 4) for k in range(len(classes))},
            "variant": self.variant,
        }

    def predict_images(
        self,
        clinical_image: Optional[Image.Image | np.ndarray | str | Path] = None,
        dermoscopic_image: Optional[Image.Image | np.ndarray | str | Path] = None,
        age: Optional[float] = None,
        sex: str = "Unknown",
        site: str = "Unknown",
    ) -> Dict[str, Any]:
        """Run the full live pixel-to-prediction pipeline on 1 or 2 uploaded lesion images."""
        if clinical_image is None and dermoscopic_image is None:
            raise ValueError("Provide at least one clinical or dermoscopic lesion image.")
        if self.variant != "focused":
            raise ValueError("Live pixel extraction uses variant='focused' (DermFM-Zero + ConvNeXt-V2-Base).")

        has_clin = 1.0 if clinical_image is not None else 0.0
        has_derm = 1.0 if dermoscopic_image is not None else 0.0

        clin_raw = _to_rgb_uint8(clinical_image, 384) if clinical_image is not None else None
        derm_raw = _to_rgb_uint8(dermoscopic_image, 384) if dermoscopic_image is not None else None

        clin_norm, clin_desc_dict = None, None
        derm_norm, derm_desc_dict = None, None

        if clin_raw is not None:
            clin_norm, c_desc = self.norm(clin_raw, view_type="clinical_close_up")
            clin_desc_dict = c_desc.to_dict()
        if derm_raw is not None:
            derm_norm, d_desc = self.norm(derm_raw, view_type="dermoscopic")
            derm_desc_dict = d_desc.to_dict()

        # Batch only present views through each backbone sequentially to stay well under 16 GB CPU RAM
        batch_imgs: List[np.ndarray] = []
        slots: Dict[str, int] = {}
        for name, img in [
            ("c_raw", clin_raw), ("c_norm", clin_norm),
            ("d_raw", derm_raw), ("d_norm", derm_norm),
        ]:
            if img is not None:
                slots[name] = len(batch_imgs)
                batch_imgs.append(img)

        vit_vecs = self._extract_dermfm_batch(batch_imgs)
        cnn_vecs, cnn_cams = self._extract_convnext_batch(batch_imgs, return_cams=True)

        z_vit = np.zeros(1792, dtype=np.float32)
        z_cnn = np.zeros(1024, dtype=np.float32)

        vit_raw_c = vit_vecs[slots["c_raw"]] if "c_raw" in slots else z_vit
        vit_norm_c = vit_vecs[slots["c_norm"]] if "c_norm" in slots else z_vit
        cnn_raw_c = cnn_vecs[slots["c_raw"]] if "c_raw" in slots else z_cnn
        cnn_norm_c = cnn_vecs[slots["c_norm"]] if "c_norm" in slots else z_cnn

        vit_raw_d = vit_vecs[slots["d_raw"]] if "d_raw" in slots else z_vit
        vit_norm_d = vit_vecs[slots["d_norm"]] if "d_norm" in slots else z_vit
        cnn_raw_d = cnn_vecs[slots["d_raw"]] if "d_raw" in slots else z_cnn
        cnn_norm_d = cnn_vecs[slots["d_norm"]] if "d_norm" in slots else z_cnn

        cont_v, cont_m, cat_v = build_single_tabular(
            clin_desc=clin_desc_dict,
            derm_desc=derm_desc_dict,
            age=age,
            sex=sex,
            site=site,
        )

        res = self.predict_from_embeddings(
            vit_raw_c, vit_norm_c, cnn_raw_c, cnn_norm_c,
            vit_raw_d, vit_norm_d, cnn_raw_d, cnn_norm_d,
            cont_v, cont_m, cat_v,
            has_clin=has_clin,
            has_derm=has_derm,
            has_meta=1.0,
        )

        # Build visual outputs (repaired image + ConvNeXt-V2 Eigen-CAM overlay)
        primary_norm = derm_norm if derm_norm is not None else clin_norm
        primary_cam = cnn_cams[slots["d_norm"]] if "d_norm" in slots else cnn_cams[slots["c_norm"]]
        saliency_rgb = render_saliency_overlay(primary_norm, primary_cam)

        res["repaired_image"] = primary_norm
        res["saliency_image"] = saliency_rgb
        res["biomarkers_clinical"] = clin_desc_dict
        res["biomarkers_dermoscopic"] = derm_desc_dict
        res["regime"] = (
            "Paired Clinical + Dermoscopic"
            if (has_clin and has_derm)
            else ("Clinical-Only (CrossMod-Bridge Active)" if has_clin else "Dermoscopic-Only (CrossMod-Bridge Active)")
        )
        return res


def main():
    parser = argparse.ArgumentParser(description="DermBridge-X Single-Example CLI")
    parser.add_argument("--clinical", type=str, default=None, help="Path to clinical photo")
    parser.add_argument("--dermoscopic", type=str, default=None, help="Path to dermoscopic image")
    parser.add_argument("--age", type=float, default=60.0, help="Patient age (years)")
    parser.add_argument("--sex", type=str, default="Unknown", help="male | female | Unknown")
    parser.add_argument("--site", type=str, default="trunk", help="Anatomic site")
    parser.add_argument("--repo-id", type=str, default="sani0185/DermBridge-X")
    parser.add_argument("--local-dir", type=str, default=None, help="Local Hub bundle directory")
    parser.add_argument("--variant", type=str, default="focused", choices=["focused", "multifound"])
    parser.add_argument("--cached-example", type=str, default=None, help="Bundled example ID (e.g. example_1_mel)")
    args = parser.parse_args()

    predictor = DermBridgeXPredictor(
        repo_id=args.repo_id,
        variant=args.variant,
        local_dir=args.local_dir,
    )

    if args.cached_example:
        base = Path(args.local_dir) / "examples" if args.local_dir else None
        if base is not None and (base / "example_embeddings.npz").exists():
            emb_file = base / "example_embeddings.npz"
        else:
            from huggingface_hub import hf_hub_download

            emb_file = Path(hf_hub_download(repo_id=args.repo_id, filename="examples/example_embeddings.npz"))
        z = np.load(emb_file)
        slug = args.cached_example
        prefix = "focused_" if args.variant == "focused" else ""
        res = predictor.predict_from_embeddings(
            z[f"{slug}__{prefix}vit_raw_c"].astype(np.float32),
            z[f"{slug}__{prefix}vit_norm_c"].astype(np.float32),
            z[f"{slug}__{prefix}cnn_raw_c"].astype(np.float32),
            z[f"{slug}__{prefix}cnn_norm_c"].astype(np.float32),
            z[f"{slug}__{prefix}vit_raw_d"].astype(np.float32),
            z[f"{slug}__{prefix}vit_norm_d"].astype(np.float32),
            z[f"{slug}__{prefix}cnn_raw_d"].astype(np.float32),
            z[f"{slug}__{prefix}cnn_norm_d"].astype(np.float32),
            z[f"{slug}__cont_v"].astype(np.float32),
            z[f"{slug}__cont_m"].astype(np.float32),
            z[f"{slug}__cat_v"].astype(np.int64),
        )
        print(json.dumps(res, indent=2))
        return

    res = predictor.predict_images(
        clinical_image=args.clinical,
        dermoscopic_image=args.dermoscopic,
        age=args.age,
        sex=args.sex,
        site=args.site,
    )
    printable = {k: v for k, v in res.items() if k not in ("repaired_image", "saliency_image")}
    print(json.dumps(printable, indent=2))


if __name__ == "__main__":
    main()
