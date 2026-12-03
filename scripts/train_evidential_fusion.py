"""
Clean Parameterized 5-Fold Lesion-Disjoint Evidential Training Script for DermBridge-X v2.

Reproduces the frozen 5-fold DermBridge-X v2 fusion checkpoints from pre-extracted
foundation/CNN embeddings and DermNorm-Phys optical biomarkers without hardcoded local paths.

Example:
    python scripts/train_evidential_fusion.py \
        --splits-csv path/to/milk10k_5fold_splits.csv \
        --biomarkers-csv path/to/milk10k_train_biomarkers.csv \
        --emb-dir path/to/embeddings_dir \
        --variant focused \
        --output-dir ./checkpoints_focused
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from dermbridge_x.losses import (
    CLASS_SEVERITY,
    MILK10K_CLASSES,
    CrossViewBridgeLoss,
    build_taxonomic_risk_matrix,
)
from dermbridge_x.model import (
    SEX_MAP,
    SITE_MAP,
    DermBridgeV2Cfg,
    DermBridgeXV2,
    l2_norm_np,
    prior_adjust,
)

DIAGNOSTIC_CONCEPTS = [
    "MONET_ulceration_crust",
    "MONET_vasculature_vessels",
    "MONET_erythema",
    "MONET_pigmented",
]
ARTIFACT_CONCEPTS = [
    "MONET_hair",
    "MONET_gel_water_drop_fluid_dermoscopy_liquid",
    "MONET_skin_markings_pen_ink_purple_pen",
]


def load_emb_dict(npz_path: Path, split_prefix: str) -> Dict[str, np.ndarray]:
    z = np.load(npz_path, allow_pickle=True)
    ids = [str(x) for x in z[f"{split_prefix}_ids"]]
    arr = z[f"{split_prefix}_emb"].astype(np.float32)
    return {iid: arr[i] for i, iid in enumerate(ids)}


def align_embeddings(id_list: List[str], emb_dict: Dict[str, np.ndarray]) -> np.ndarray:
    dim = next(iter(emb_dict.values())).shape[-1]
    out = np.zeros((len(id_list), dim), dtype=np.float32)
    for i, iid in enumerate(id_list):
        if iid in emb_dict:
            out[i] = emb_dict[iid]
    return out


def build_tabular(df: pd.DataFrame, bio_csv: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    bio = pd.read_csv(bio_csv).set_index("item_id")
    N = len(df)
    cv = np.zeros((N, 18), dtype=np.float32)
    cm = np.zeros((N, 18), dtype=np.float32)
    cat = np.zeros((N, 2), dtype=np.int64)
    for i, r in df.reset_index(drop=True).iterrows():
        if pd.notna(r.get("age_approx")):
            cv[i, 0] = (float(r["age_approx"]) - 55.0) / 20.0
            cm[i, 0] = 1.0
        if pd.notna(r.get("skin_tone_class")):
            cv[i, 1] = (float(r["skin_tone_class"]) - 3.0) / 1.5
            cm[i, 1] = 1.0
        for off, col in ((2, "clin_isic_id"), (10, "derm_isic_id")):
            iid = str(r[col])
            if iid in bio.index:
                b = bio.loc[iid]
                cv[i, off:off + 8] = np.array([
                    b["ita_deg"] / 90.0,
                    b["lesion_skin_delta_e"] / 50.0,
                    b["delta_L"] / 50.0,
                    b["delta_a"] / 30.0,
                    b["delta_b"] / 30.0,
                    b["color_variegation"] / 25.0,
                    b["hair_fraction"],
                    b["glare_fraction"] + b.get("ink_fraction", 0.0),
                ], dtype=np.float32)
                cm[i, off:off + 8] = 1.0
        cat[i, 0] = SEX_MAP.get(str(r.get("sex", "")).lower(), 3)
        cat[i, 1] = SITE_MAP.get(str(r.get("site", "")).lower(), 9)
    return np.nan_to_num(cv, 0.0), cm, cat


def train_5fold(
    tensors: Tuple[np.ndarray, ...],
    labels: np.ndarray,
    concepts: np.ndarray,
    folds: np.ndarray,
    cfg: DermBridgeV2Cfg,
    output_dir: Path,
    seed: int = 42,
    epochs: int = 50,
    batch_size: int = 128,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    counts = np.bincount(labels, minlength=cfg.num_classes).astype(np.float64)
    ew = (1.0 - 0.99) / (1.0 - np.power(0.99, np.maximum(counts, 1.0)))
    cw = torch.tensor(np.clip((ew / ew.mean()) ** 0.65, 0.5, 3.0), dtype=torch.float32, device=device)
    risk_mat = build_taxonomic_risk_matrix().to(device)
    bridge_crit = CrossViewBridgeLoss().to(device)

    vc_vr, vc_vn, vc_cr, vc_cn, vd_vr, vd_vn, vd_cr, vd_cn, cv, cm, cat = tensors
    N = len(labels)
    oof_probs = np.zeros((N, cfg.num_classes), dtype=np.float32)
    oof_vac = np.zeros(N, dtype=np.float32)
    output_dir.mkdir(parents=True, exist_ok=True)

    for f in range(5):
        tr_idx = np.where(folds != f)[0]
        va_idx = np.where(folds == f)[0]
        tr_counts = np.bincount(labels[tr_idx], minlength=cfg.num_classes).astype(np.float64)
        pri = (tr_counts / tr_counts.sum()).astype(np.float32)

        model = DermBridgeXV2(cfg).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

        best_loss = float("inf")
        best_state = None

        for ep in range(epochs):
            model.train()
            perm = np.random.permutation(tr_idx)
            for s in range(0, len(perm), batch_size):
                b = perm[s:s + batch_size]
                y_b = torch.tensor(labels[b], dtype=torch.long, device=device)
                con_b = torch.tensor(concepts[b], dtype=torch.float32, device=device)
                hc = (torch.rand(len(b), device=device) > 0.15).float()
                hd = (torch.rand(len(b), device=device) > 0.15).float()
                both_off = (hc + hd) == 0
                hd[both_off] = 1.0

                out = model(
                    torch.tensor(vc_vr[b], device=device), torch.tensor(vc_vn[b], device=device),
                    torch.tensor(vc_cr[b], device=device), torch.tensor(vc_cn[b], device=device),
                    torch.tensor(vd_vr[b], device=device), torch.tensor(vd_vn[b], device=device),
                    torch.tensor(vd_cr[b], device=device), torch.tensor(vd_cn[b], device=device),
                    torch.tensor(cv[b], device=device), torch.tensor(cm[b], device=device),
                    torch.tensor(cat[b], device=device),
                    has_clin=hc, has_derm=hd,
                )
                y_oh = F.one_hot(y_b, cfg.num_classes).float()
                af = out["alpha_fused"]
                S = af.sum(-1, keepdim=True)
                p_dir = (af / S).clamp(min=1e-7)
                p = out["probs"].clamp(min=1e-7)
                y_sm = 0.96 * y_oh + 0.04 / float(cfg.num_classes)
                nll = -(y_sm * torch.log(p)).sum(-1)
                edl_mse = ((y_oh - p_dir) ** 2 + p_dir * (1.0 - p_dir) / (S + 1.0)).sum(-1)
                risk = (risk_mat[y_b] * p).sum(-1).mean()
                loss = ((0.75 * nll + edl_mse) * cw[y_b]).mean() + 0.12 * risk
                if cfg.use_bridge:
                    loss = loss + 0.15 * (
                        bridge_crit(out["z_derm_hat"], out["z_derm_true"])
                        + bridge_crit(out["z_clin_hat"], out["z_clin_true"])
                    )
                valid_c = ~torch.isnan(con_b)
                if valid_c.any():
                    loss = loss + 0.10 * F.binary_cross_entropy_with_logits(
                        out["concept_logits"][valid_c], con_b[valid_c].clamp(0.0, 1.0)
                    )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                vout = model(
                    torch.tensor(vc_vr[va_idx], device=device), torch.tensor(vc_vn[va_idx], device=device),
                    torch.tensor(vc_cr[va_idx], device=device), torch.tensor(vc_cn[va_idx], device=device),
                    torch.tensor(vd_vr[va_idx], device=device), torch.tensor(vd_vn[va_idx], device=device),
                    torch.tensor(vd_cr[va_idx], device=device), torch.tensor(vd_cn[va_idx], device=device),
                    torch.tensor(cv[va_idx], device=device), torch.tensor(cm[va_idx], device=device),
                    torch.tensor(cat[va_idx], device=device),
                )
                vloss = float(F.nll_loss(torch.log(vout["probs"].clamp(min=1e-7)), torch.tensor(labels[va_idx], device=device)).item())
                if vloss < best_loss:
                    best_loss = vloss
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            vout = model(
                torch.tensor(vc_vr[va_idx], device=device), torch.tensor(vc_vn[va_idx], device=device),
                torch.tensor(vc_cr[va_idx], device=device), torch.tensor(vc_cn[va_idx], device=device),
                torch.tensor(vd_vr[va_idx], device=device), torch.tensor(vd_vn[va_idx], device=device),
                torch.tensor(vd_cr[va_idx], device=device), torch.tensor(vd_cn[va_idx], device=device),
                torch.tensor(cv[va_idx], device=device), torch.tensor(cm[va_idx], device=device),
                torch.tensor(cat[va_idx], device=device),
            )
            oof_probs[va_idx] = prior_adjust(vout["probs"].cpu().numpy(), pri, tau=cfg.prior_tau)
            oof_vac[va_idx] = vout["vacuity"].cpu().numpy()

        sd_fp16 = {k: v.half().contiguous() for k, v in best_state.items()}
        save_file(sd_fp16, str(output_dir / f"dermbridge_x_fold{f}.safetensors"))
        print(f"[Fold {f}] best_val_nll={best_loss:.4f} saved.", flush=True)

    acc = float((oof_probs.argmax(1) == labels).mean())
    print(f"5-Fold OOF Accuracy: {acc * 100:.2f}% | Mean Vacuity: {oof_vac.mean():.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Train DermBridge-X v2 5-Fold Evidential Fusion")
    parser.add_argument("--splits-csv", type=Path, required=True)
    parser.add_argument("--biomarkers-csv", type=Path, required=True)
    parser.add_argument("--emb-dir", type=Path, required=True)
    parser.add_argument("--variant", choices=["focused", "multifound"], default="focused")
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()

    df = pd.read_csv(args.splits_csv)
    labels = df["label_idx"].values.astype(np.int64)
    folds = df["fold"].values.astype(np.int64)
    concepts = df[DIAGNOSTIC_CONCEPTS + ARTIFACT_CONCEPTS].values.astype(np.float32)
    clin_ids = df["clin_isic_id"].astype(str).tolist()
    derm_ids = df["derm_isic_id"].astype(str).tolist()
    cv, cm, cat = build_tabular(df, args.biomarkers_csv)

    def _pair(fname: str, split: str):
        d = load_emb_dict(args.emb_dir / fname, split)
        return l2_norm_np(align_embeddings(clin_ids, d)), l2_norm_np(align_embeddings(derm_ids, d))

    dp_nc, dp_nd = _pair("emb_dermfm_prehead.npz", "milk10k_train_norm")
    dc_nc, dc_nd = _pair("emb_dermfm_clip.npz", "milk10k_train_norm")
    dp_rc, dp_rd = _pair("emb_dermfm_prehead.npz", "milk10k_train_raw")
    dc_rc, dc_rd = _pair("emb_dermfm_clip.npz", "milk10k_train_raw")
    cx_nc, cx_nd = _pair("emb_convnextv2_base.npz", "milk10k_train_norm")
    cx_rc, cx_rd = _pair("emb_convnextv2_base.npz", "milk10k_train_raw")

    if args.variant == "focused":
        vr_c = l2_norm_np(np.concatenate([dp_rc, dc_rc], axis=1))
        vn_c = l2_norm_np(np.concatenate([dp_nc, dc_nc], axis=1))
        vr_d = l2_norm_np(np.concatenate([dp_rd, dc_rd], axis=1))
        vn_d = l2_norm_np(np.concatenate([dp_nd, dc_nd], axis=1))
        cr_c, cn_c, cr_d, cn_d = cx_rc, cx_nc, cx_rd, cx_nd
    else:
        pan_nc, pan_nd = _pair("emb_panderm_l.npz", "milk10k_train_norm")
        sw_nc, sw_nd = _pair("emb_swinv2_base.npz", "milk10k_train_norm")
        vr_c = l2_norm_np(np.concatenate([dp_rc, dc_rc, pan_nc], axis=1))
        vn_c = l2_norm_np(np.concatenate([dp_nc, dc_nc, pan_nc], axis=1))
        vr_d = l2_norm_np(np.concatenate([dp_rd, dc_rd, pan_nd], axis=1))
        vn_d = l2_norm_np(np.concatenate([dp_nd, dc_nd, pan_nd], axis=1))
        cr_c = l2_norm_np(np.concatenate([cx_rc, sw_nc], axis=1))
        cn_c = l2_norm_np(np.concatenate([cx_nc, sw_nc], axis=1))
        cr_d = l2_norm_np(np.concatenate([cx_rd, sw_nd], axis=1))
        cn_d = l2_norm_np(np.concatenate([cx_nd, sw_nd], axis=1))

    cfg = DermBridgeV2Cfg(vit_dim=vr_c.shape[1], cnn_dim=cr_c.shape[1], prior_tau=0.32)
    train_5fold(
        (vr_c, vn_c, cr_c, cn_c, vr_d, vn_d, cr_d, cn_d, cv, cm, cat),
        labels, concepts, folds, cfg, args.output_dir, seed=args.seed, epochs=args.epochs,
    )


if __name__ == "__main__":
    main()
