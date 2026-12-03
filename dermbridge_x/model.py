"""
DermBridge-X v2: Artifact-Adaptive Dual-Photometric Evidential Multimodal Architecture.

Loads frozen 5-fold FP16 .safetensors fusion weights from either a local bundle or the
Hugging Face Hub (sani0185/DermBridge-X) without redistributing third-party foundation weights.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from dermbridge_x.losses import CLASS_SEVERITY, MILK10K_CLASSES, multi_opinion_ds_fusion

CLASS_DISPLAY_NAMES: Dict[str, str] = {
    "AKIEC": "Actinic Keratosis / Intraepidermal Carcinoma (Premalignant)",
    "BCC": "Basal Cell Carcinoma (Malignant)",
    "BEN_OTH": "Other Benign Skin Lesion",
    "BKL": "Benign Keratosis / Seborrheic Keratosis (Benign)",
    "DF": "Dermatofibroma (Benign)",
    "INF": "Inflammatory / Infectious Lesion (Benign)",
    "MAL_OTH": "Other Malignant Skin Tumor (Malignant)",
    "MEL": "Melanoma (Malignant)",
    "NV": "Melanocytic Nevus (Benign)",
    "SCCKA": "Squamous Cell Carcinoma / Keratoacanthoma (Malignant)",
    "VASC": "Vascular Lesion / Angioma (Benign)",
}

DIAGNOSTIC_CONCEPT_NAMES: List[str] = [
    "Pigment Network",
    "Blue-White Veil",
    "Vascular Structures",
    "Ulceration / Regression",
]

SEX_MAP: Dict[str, int] = {"male": 0, "m": 0, "female": 1, "f": 1}
SITE_MAP: Dict[str, int] = {
    "trunk": 0, "back": 0, "chest": 0, "abdomen": 0, "anterior torso": 0,
    "posterior torso": 0, "lateral torso": 0, "buttocks": 0,
    "head_neck_face": 1, "head/neck": 1, "face": 1, "scalp": 1, "ear": 1,
    "neck": 1, "lip": 1, "nose": 1,
    "lower_extremity": 2, "lower extremity": 2, "thigh": 2, "leg": 2,
    "upper_extremity": 3, "upper extremity": 3, "arm": 3, "forearm": 3,
    "hand": 4, "palms/soles": 4, "acral": 4,
    "foot": 5,
    "genital": 6,
}


class _GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float = 0.25) -> torch.Tensor:
    return _GradReverseFn.apply(x, lambd)


def l2_norm_np(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / np.maximum(norm, 1e-6)).astype(np.float32)


def prior_adjust(probs: np.ndarray, train_priors: np.ndarray, tau: float = 0.32) -> np.ndarray:
    if tau <= 0.0:
        return probs
    p = np.asarray(probs, dtype=np.float64)
    pri = np.clip(np.asarray(train_priors, dtype=np.float64), 1e-6, 1.0)
    if p.ndim == 1:
        adj = p / np.power(pri, tau)
        return (adj / max(float(adj.sum()), 1e-8)).astype(np.float32)
    adj = p / np.power(pri, tau)[None, :]
    return (adj / np.maximum(adj.sum(axis=1, keepdims=True), 1e-8)).astype(np.float32)


def build_single_tabular(
    clin_desc: Optional[Dict[str, float]] = None,
    derm_desc: Optional[Dict[str, float]] = None,
    age: Optional[float] = None,
    sex: str = "Unknown",
    site: str = "Unknown",
    skin_tone_class: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build single-patient 18-d continuous tabular vector, mask, and 2-d categorical indices."""
    cv = np.zeros((1, 18), dtype=np.float32)
    cm = np.zeros((1, 18), dtype=np.float32)
    cat = np.array([[3, 9]], dtype=np.int64)

    if age is not None and not np.isnan(age):
        cv[0, 0] = (float(age) - 55.0) / 20.0
        cm[0, 0] = 1.0

    # Derive approximate ITA skin-tone class (0..5) from biomarkers if not explicitly supplied
    if skin_tone_class is None:
        ref = clin_desc or derm_desc
        if ref is not None and "ita_deg" in ref:
            ita = float(ref["ita_deg"])
            # Chardon ITA bands mapped to MILK10k 0..5 ordinal scale
            if ita < -30:
                skin_tone_class = 0.0
            elif ita < 10:
                skin_tone_class = 1.0
            elif ita < 28:
                skin_tone_class = 2.0
            elif ita < 41:
                skin_tone_class = 3.0
            elif ita < 55:
                skin_tone_class = 4.0
            else:
                skin_tone_class = 5.0

    if skin_tone_class is not None and not np.isnan(skin_tone_class):
        cv[0, 1] = (float(skin_tone_class) - 3.0) / 1.5
        cm[0, 1] = 1.0

    for off, desc in ((2, clin_desc), (10, derm_desc)):
        if desc is not None:
            cv[0, off:off + 8] = np.array([
                float(desc.get("ita_deg", 0.0)) / 90.0,
                float(desc.get("lesion_skin_delta_e", 0.0)) / 50.0,
                float(desc.get("delta_L", 0.0)) / 50.0,
                float(desc.get("delta_a", 0.0)) / 30.0,
                float(desc.get("delta_b", 0.0)) / 30.0,
                float(desc.get("color_variegation", 0.0)) / 25.0,
                float(desc.get("hair_fraction", 0.0)),
                float(desc.get("glare_fraction", 0.0)) + float(desc.get("ink_fraction", 0.0)),
            ], dtype=np.float32)
            cm[0, off:off + 8] = 1.0

    cat[0, 0] = SEX_MAP.get(str(sex or "").strip().lower(), 3)
    cat[0, 1] = SITE_MAP.get(str(site or "").strip().lower(), 9)
    return np.nan_to_num(cv, 0.0), cm, cat


class ArtifactAdaptivePhotometricFusion(nn.Module):
    """Physics-conditioned scalar gate blending raw and DermNorm-Phys embeddings."""

    def __init__(self, feat_dim: int, phys_dim: int = 8):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(phys_dim, 24),
            nn.GELU(),
            nn.Linear(24, 1),
            nn.Sigmoid(),
        )
        nn.init.constant_(self.gate_net[-2].bias, -0.6)

    def forward(
        self, z_raw: torch.Tensor, z_norm: torch.Tensor, q_phys: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        g = self.gate_net(q_phys)
        w = 0.50 * g
        fused = (1.0 - w) * z_raw + w * z_norm
        return F.normalize(fused, p=2, dim=-1), g.squeeze(-1)


class LightCrossGate(nn.Module):
    def __init__(self, D: int = 384, drop: float = 0.28):
        super().__init__()
        self.nq = nn.LayerNorm(D)
        self.nkv = nn.LayerNorm(D)
        self.gate = nn.Sequential(
            nn.Linear(D * 2, D), nn.GELU(), nn.Dropout(drop), nn.Linear(D, D), nn.Sigmoid()
        )
        self.val = nn.Sequential(
            nn.Linear(D * 2, D), nn.GELU(), nn.Dropout(drop), nn.Linear(D, D)
        )
        self.ls = nn.Parameter(torch.full((D,), 0.22))

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.nq(q), self.nkv(kv)], dim=-1)
        return q + self.ls * self.gate(h) * self.val(h)


class FastGroupClinicalEncoder(nn.Module):
    def __init__(self, D: int = 384, drop: float = 0.28):
        super().__init__()
        self.sex_emb = nn.Embedding(4, 16)
        self.site_emb = nn.Embedding(10, 32)
        self.demo_proj = nn.Sequential(nn.Linear(20, D), nn.LayerNorm(D), nn.GELU())
        self.site_proj = nn.Sequential(nn.Linear(32, D), nn.LayerNorm(D), nn.GELU())
        self.cphys_proj = nn.Sequential(nn.Linear(16, D), nn.LayerNorm(D), nn.GELU())
        self.dphys_proj = nn.Sequential(nn.Linear(16, D), nn.LayerNorm(D), nn.GELU())
        self.miss_toks = nn.Parameter(torch.randn(4, D) * 0.02)
        self.attn_score = nn.Linear(D, 1)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(D), nn.Dropout(drop), nn.Linear(D, D), nn.GELU(), nn.LayerNorm(D)
        )

    def forward(
        self, cv: torch.Tensor, cm: torch.Tensor, cat: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = cv.shape[0]
        sx = self.sex_emb(cat[:, 0].clamp(0, 3))
        st = self.site_emb(cat[:, 1].clamp(0, 9))

        t0 = self.demo_proj(torch.cat([cv[:, 0:2] * cm[:, 0:2], cm[:, 0:2], sx], -1))
        has0 = ((cm[:, 0:2].sum(-1) > 0) | (cat[:, 0] < 3)).float().view(B, 1)
        t0 = has0 * t0 + (1.0 - has0) * self.miss_toks[0].unsqueeze(0)

        t1 = self.site_proj(st)
        has1 = (cat[:, 1] < 9).float().view(B, 1)
        t1 = has1 * t1 + (1.0 - has1) * self.miss_toks[1].unsqueeze(0)

        t2 = self.cphys_proj(torch.cat([cv[:, 2:10] * cm[:, 2:10], cm[:, 2:10]], -1))
        has2 = (cm[:, 2:10].sum(-1) > 0).float().view(B, 1)
        t2 = has2 * t2 + (1.0 - has2) * self.miss_toks[2].unsqueeze(0)

        t3 = self.dphys_proj(torch.cat([cv[:, 10:18] * cm[:, 10:18], cm[:, 10:18]], -1))
        has3 = (cm[:, 10:18].sum(-1) > 0).float().view(B, 1)
        t3 = has3 * t3 + (1.0 - has3) * self.miss_toks[3].unsqueeze(0)

        toks = torch.stack([t0, t1, t2, t3], dim=1)
        w = F.softmax(self.attn_score(toks), dim=1)
        return self.out_proj((w * toks).sum(dim=1)), toks


class SharpCalibratedDirichletHead(nn.Module):
    def __init__(self, D: int, K: int = 11, drop: float = 0.28):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(D), nn.Dropout(drop), nn.Linear(D, D // 2), nn.GELU(), nn.Linear(D // 2, K)
        )
        self.strength = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 1))

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.net(z)
        p_dir = F.softmax(logits, dim=-1)
        total_ev = F.softplus(self.strength(z)).clamp(max=20.0) + 1.0
        return p_dir * total_ev + 1.0, logits


@dataclass
class DermBridgeV2Cfg:
    vit_dim: int = 1792
    cnn_dim: int = 1024
    num_classes: int = 11
    embed_dim: int = 320
    dropout: float = 0.30
    photometric_mode: str = "adaptive"
    use_cnn: bool = True
    use_vit: bool = True
    use_cross_attn: bool = True
    use_bridge: bool = True
    use_grl: bool = True
    use_concepts: bool = True
    use_evidential: bool = True
    use_taxonomic_risk: bool = True
    grl_lambda: float = 0.25
    prior_tau: float = 0.32


class DermBridgeXV2(nn.Module):
    """Dual-scale artifact-adaptive evidential multimodal fusion architecture."""

    def __init__(self, cfg: DermBridgeV2Cfg):
        super().__init__()
        self.cfg = cfg
        D, K, drop = cfg.embed_dim, cfg.num_classes, cfg.dropout
        self.photo_vit = ArtifactAdaptivePhotometricFusion(cfg.vit_dim, 8)
        self.photo_cnn = ArtifactAdaptivePhotometricFusion(cfg.cnn_dim, 8)

        self.vit_proj = nn.Sequential(
            nn.LayerNorm(cfg.vit_dim), nn.Dropout(drop), nn.Linear(cfg.vit_dim, D), nn.GELU(), nn.LayerNorm(D)
        )
        self.cnn_proj = nn.Sequential(
            nn.LayerNorm(cfg.cnn_dim), nn.Dropout(drop), nn.Linear(cfg.cnn_dim, D), nn.GELU(), nn.LayerNorm(D)
        )
        self.cnn_gate = nn.Sequential(
            nn.Linear(D * 2, D), nn.GELU(), nn.Linear(D, D), nn.Sigmoid()
        )
        self.vis_norm = nn.LayerNorm(D)

        self.clin_ad = nn.Sequential(nn.Linear(D, D), nn.LayerNorm(D), nn.GELU())
        self.derm_ad = nn.Sequential(nn.Linear(D, D), nn.LayerNorm(D), nn.GELU())
        self.ve_c = nn.Parameter(torch.randn(1, D) * 0.02)
        self.ve_d = nn.Parameter(torch.randn(1, D) * 0.02)

        self.meta_enc = FastGroupClinicalEncoder(D, drop)
        self.b_c2d = nn.Sequential(
            nn.LayerNorm(D * 2), nn.Linear(D * 2, D * 2), nn.GELU(), nn.Dropout(drop), nn.Linear(D * 2, D), nn.LayerNorm(D)
        )
        self.b_d2c = nn.Sequential(
            nn.LayerNorm(D * 2), nn.Linear(D * 2, D * 2), nn.GELU(), nn.Dropout(drop), nn.Linear(D * 2, D), nn.LayerNorm(D)
        )

        self.c_from_m = LightCrossGate(D, drop)
        self.d_from_m = LightCrossGate(D, drop)
        self.m_from_v = LightCrossGate(D, drop)
        self.cat_proj = nn.Sequential(nn.LayerNorm(D * 2), nn.Linear(D * 2, D), nn.GELU())

        self.diag_head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D // 2), nn.GELU(), nn.Linear(D // 2, 4))
        self.art_head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D // 2), nn.GELU(), nn.Linear(D // 2, 3))
        self.con_emb = nn.Sequential(nn.Linear(4, D // 2), nn.GELU(), nn.Linear(D // 2, D), nn.LayerNorm(D))
        self.concept_ls = nn.Parameter(torch.full((D,), 0.12))

        self.synergy_proj = nn.Sequential(
            nn.LayerNorm(D * 5), nn.Dropout(drop), nn.Linear(D * 5, D), nn.GELU(), nn.LayerNorm(D)
        )
        self.h_clin = SharpCalibratedDirichletHead(D, K, drop)
        self.h_derm = SharpCalibratedDirichletHead(D, K, drop)
        self.h_syn = SharpCalibratedDirichletHead(D, K, drop)
        self.sm_head = nn.Sequential(
            nn.LayerNorm(D * 5), nn.Dropout(drop), nn.Linear(D * 5, D), nn.GELU(), nn.Linear(D, K)
        )

    def _select_photo(
        self, raw_f: torch.Tensor, norm_f: torch.Tensor, q_phys: torch.Tensor, module: ArtifactAdaptivePhotometricFusion
    ):
        if self.cfg.photometric_mode == "raw":
            return raw_f, torch.zeros(raw_f.shape[0], device=raw_f.device)
        if self.cfg.photometric_mode == "single_norm":
            return norm_f, torch.ones(raw_f.shape[0], device=raw_f.device)
        return module(raw_f, norm_f, q_phys)

    def _vis(self, fv_raw, fv_norm, fc_raw, fc_norm, q_phys):
        fv, gv = self._select_photo(fv_raw, fv_norm, q_phys, self.photo_vit)
        fc, _ = self._select_photo(fc_raw, fc_norm, q_phys, self.photo_cnn)
        zv, zc = self.vit_proj(fv), self.cnn_proj(fc)
        if self.cfg.use_vit and self.cfg.use_cnn:
            return self.vis_norm(zv + 0.50 * self.cnn_gate(torch.cat([zv, zc], dim=-1)) * zc), gv
        return self.vis_norm(zv if self.cfg.use_vit else zc), gv

    def forward(
        self,
        vc_vr, vc_vn, vc_cr, vc_cn,
        vd_vr, vd_vn, vd_cr, vd_cn,
        cv, cm, cat,
        has_clin: Optional[torch.Tensor] = None,
        has_derm: Optional[torch.Tensor] = None,
        has_meta: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B, dev = cv.shape[0], cv.device
        hc = torch.ones(B, device=dev) if has_clin is None else has_clin
        hd = torch.ones(B, device=dev) if has_derm is None else has_derm
        _ = has_meta

        qc = cv[:, 2:10] * cm[:, 2:10]
        qd = cv[:, 10:18] * cm[:, 10:18]
        zm0, _ = self.meta_enc(cv, cm, cat)
        vc_emb, g_clin = self._vis(vc_vr, vc_vn, vc_cr, vc_cn, qc)
        vd_emb, g_derm = self._vis(vd_vr, vd_vn, vd_cr, vd_cn, qd)
        zc0 = self.clin_ad(vc_emb) + self.ve_c
        zd0 = self.derm_ad(vd_emb) + self.ve_d
        zd_hat = self.b_c2d(torch.cat([zc0, zm0], dim=-1))
        zc_hat = self.b_d2c(torch.cat([zd0, zm0], dim=-1))

        hcv, hdv = hc.view(B, 1), hd.view(B, 1)
        if self.cfg.use_bridge:
            zd_e = hdv * zd0 + (1.0 - hdv) * (hcv * zd_hat)
            zc_e = hcv * zc0 + (1.0 - hcv) * (hdv * zc_hat)
        else:
            zd_e, zc_e = hdv * zd0, hcv * zc0

        if self.cfg.use_cross_attn:
            zc = self.c_from_m(zc_e, zm0)
            zd = self.d_from_m(zd_e, zm0)
            zm = self.m_from_v(zm0, 0.5 * (zc + zd))
        else:
            zc = self.cat_proj(torch.cat([zc_e, zm0], dim=-1))
            zd = self.cat_proj(torch.cat([zd_e, zm0], dim=-1))
            zm = zm0

        z_sh = (hcv * zc + hdv * zd) / (hcv + hdv).clamp(min=1.0)
        d_log = self.diag_head(z_sh)
        a_log = self.art_head(grad_reverse(z_sh, self.cfg.grl_lambda) if self.cfg.use_grl else z_sh)
        c_log = torch.cat([d_log, a_log], dim=-1)
        zmc = zm + (self.concept_ls * self.con_emb(torch.sigmoid(d_log)) if self.cfg.use_concepts else 0.0)

        syn_in = torch.cat([zc, zd, zc * zd, torch.abs(zc - zd), zmc], dim=-1)
        z_syn = self.synergy_proj(syn_in)

        ac, lc = self.h_clin(zc)
        ad, ld = self.h_derm(zd)
        as_, ls = self.h_syn(z_syn)

        eff_c = torch.clamp(hc + (0.20 * (1.0 - hc) * hd if self.cfg.use_bridge else 0.0), 0.0, 1.0)
        eff_d = torch.clamp(hd + (0.60 * (1.0 - hd) * hc if self.cfg.use_bridge else 0.0), 0.0, 1.0)
        eff_s = torch.ones(B, device=dev)

        if self.cfg.use_evidential:
            af, vac, conf = multi_opinion_ds_fusion([ac, ad, as_], [eff_c, eff_d, eff_s])
            b_f = (af - 1.0).clamp(min=1e-7)
            probs = 0.35 * (af / af.sum(dim=-1, keepdim=True)) + 0.65 * (b_f / b_f.sum(dim=-1, keepdim=True))
            logits = torch.log(probs.clamp(min=1e-7))
        else:
            logits = self.sm_head(syn_in)
            probs = F.softmax(logits, dim=-1)
            af = F.softplus(logits) + 1.0
            vac = 1.0 - probs.max(dim=-1).values
            conf = torch.zeros_like(vac)

        return {
            "probs": probs,
            "logits": logits,
            "alpha_fused": af,
            "vacuity": vac,
            "conflict": conf,
            "lc": lc,
            "ld": ld,
            "ls": ls,
            "z_shared": z_sh,
            "gamma_derm": g_derm,
            "gamma_clin": g_clin,
            "concept_logits": c_log,
            "diag_concept_probs": torch.sigmoid(d_log),
            "z_clin_true": zc0,
            "z_derm_true": zd0,
            "z_clin_hat": zc_hat,
            "z_derm_hat": zd_hat,
        }


def load_dermbridge_x(
    repo_id: str = "sani0185/DermBridge-X",
    variant: str = "focused",
    local_dir: Optional[str | Path] = None,
    device: str | torch.device = "cpu",
    folds: Optional[List[int]] = None,
) -> Tuple[List[DermBridgeXV2], Dict[str, Any]]:
    """
    Load frozen DermBridge-X v2 5-fold safetensors weights from local_dir or Hugging Face Hub.

    Parameters
    ----------
    repo_id : str
        Hugging Face model repository ID (default: "sani0185/DermBridge-X").
    variant : str
        "focused" (Branch B: DermFM-Zero + ConvNeXt-V2-Base, default for live Spaces)
        or "multifound" (Branch A: Multi-Foundation 4-backbone fusion).
    local_dir : Optional[str | Path]
        If given and contains config.json + weight files, loads offline without network.
    device : str | torch.device
        Target PyTorch device ("cpu" or "cuda").
    folds : Optional[List[int]]
        Fold indices to load (default: [0, 1, 2, 3, 4]).
    """
    dev = torch.device(device)
    fold_ids = folds if folds is not None else [0, 1, 2, 3, 4]

    if local_dir is not None and (Path(local_dir) / "config.json").exists():
        root = Path(local_dir)
        cfg_all = json.loads((root / "config.json").read_text(encoding="utf-8"))
        v_cfg = cfg_all["variants"][variant] if "variants" in cfg_all and variant in cfg_all["variants"] else cfg_all
        weight_paths = [root / v_cfg["weight_files"][f] for f in fold_ids]
    else:
        from huggingface_hub import hf_hub_download

        cfg_file = hf_hub_download(repo_id=repo_id, filename="config.json")
        cfg_all = json.loads(Path(cfg_file).read_text(encoding="utf-8"))
        v_cfg = cfg_all["variants"][variant] if "variants" in cfg_all and variant in cfg_all["variants"] else cfg_all
        weight_paths = [
            Path(hf_hub_download(repo_id=repo_id, filename=v_cfg["weight_files"][f]))
            for f in fold_ids
        ]

    m_cfg = DermBridgeV2Cfg(
        vit_dim=int(v_cfg["vit_dim"]),
        cnn_dim=int(v_cfg["cnn_dim"]),
        num_classes=int(v_cfg.get("num_classes", 11)),
        embed_dim=int(v_cfg.get("embed_dim", 320)),
        dropout=float(v_cfg.get("dropout", 0.30)),
        photometric_mode=str(v_cfg.get("photometric_mode", "adaptive")),
        prior_tau=float(v_cfg.get("prior_tau", 0.32)),
    )

    models: List[DermBridgeXV2] = []
    for wp in weight_paths:
        model = DermBridgeXV2(m_cfg)
        sd = load_file(str(wp), device="cpu")
        sd_f32 = {k: v.float() for k, v in sd.items()}
        model.load_state_dict(sd_f32, strict=True)
        model.to(dev).eval()
        models.append(model)

    meta = {
        "variant": variant,
        "folds": fold_ids,
        "prior_tau": m_cfg.prior_tau,
        "fold_train_priors": [np.asarray(v_cfg["fold_train_priors"][f], dtype=np.float32) for f in fold_ids],
        "vacuity_tau_80": float(v_cfg["vacuity_tau_80"]),
        "class_names": list(cfg_all.get("class_names", MILK10K_CLASSES)),
        "metrics": v_cfg.get("verified_5fold_milk10k_metrics", {}),
    }
    return models, meta


__all__ = [
    "ArtifactAdaptivePhotometricFusion",
    "CLASS_DISPLAY_NAMES",
    "CLASS_SEVERITY",
    "DIAGNOSTIC_CONCEPT_NAMES",
    "DermBridgeV2Cfg",
    "DermBridgeXV2",
    "FastGroupClinicalEncoder",
    "LightCrossGate",
    "MILK10K_CLASSES",
    "SEX_MAP",
    "SITE_MAP",
    "SharpCalibratedDirichletHead",
    "build_single_tabular",
    "grad_reverse",
    "l2_norm_np",
    "load_dermbridge_x",
    "prior_adjust",
]
