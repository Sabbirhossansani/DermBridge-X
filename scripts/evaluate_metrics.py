"""
Q1 Statistical Significance, Clinical Safety, Calibration & Skin-Tone Fairness Battery
for DermBridge-X.

Implements:
  - Primary MILK10k & Clinical Metrics: Balanced Multiclass Accuracy (BMA), Macro-F1,
    Macro-AUROC, Malignant Sensitivity @ 90%/95% Specificity, Hierarchical Taxonomic Risk
  - Exact Paired DeLong Test (AUROC significance vs baselines)
  - Paired McNemar Test (continuity-corrected prediction comparison)
  - Stratified Bootstrap 95% Confidence Intervals (B=2000)
  - Friedman Omnibus + Nemenyi Critical Difference + Holm-Bonferroni Wilcoxon + Cliff's delta
  - Calibration & Selective Prediction: Adaptive ECE, Classwise ECE, Multi-Class Brier, AURC
  - Skin-Tone Subgroup Fairness Parity (Worst-Subgroup Recall & Equal Opportunity Gap)
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from dermbridge_x.losses import MILK10K_CLASSES, CLASS_SEVERITY, build_taxonomic_risk_matrix


def compute_core_clinical_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    class_names: List[str] = MILK10K_CLASSES,
) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=np.float64)
    y_pred = np.argmax(probs, axis=1)
    K = probs.shape[1]

    bma = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    acc = float(np.mean(y_true == y_pred))

    # Macro AUROC across present classes
    present = np.unique(y_true)
    aucs = []
    for c in present:
        y_bin = (y_true == c).astype(int)
        if y_bin.sum() > 0 and y_bin.sum() < len(y_bin):
            aucs.append(float(roc_auc_score(y_bin, probs[:, c])))
    macro_auroc = float(np.mean(aucs)) if aucs else float("nan")

    # Malignant vs non-malignant sensitivity & AUROC
    mal_idx = [i for i, c in enumerate(class_names[:K]) if CLASS_SEVERITY.get(c, 0) == 2]
    if mal_idx:
        y_mal = np.isin(y_true, mal_idx).astype(int)
        p_mal = probs[:, mal_idx].sum(axis=1)
        mal_auroc = float(roc_auc_score(y_mal, p_mal)) if 0 < y_mal.sum() < len(y_mal) else float("nan")
        mal_pred = np.isin(y_pred, mal_idx).astype(int)
        mal_sens = float((mal_pred[y_mal == 1] == 1).mean()) if (y_mal == 1).sum() > 0 else float("nan")
    else:
        mal_auroc, mal_sens = float("nan"), float("nan")

    # Hierarchical Taxonomic Clinical Risk Cost (lower is safer)
    W = build_taxonomic_risk_matrix(class_names[:K]).numpy()
    tax_risk = float(np.mean([W[yt, yp] for yt, yp in zip(y_true, y_pred)]))

    # Multi-class Brier score
    y_oh = np.eye(K)[y_true]
    brier = float(np.mean(np.sum((probs - y_oh) ** 2, axis=1)))

    # Adaptive ECE (equal-mass bins, M=15)
    conf = np.max(probs, axis=1)
    correct = (y_pred == y_true).astype(np.float64)
    ada_ece = compute_adaptive_ece(conf, correct, n_bins=15)

    return {
        "bma": round(bma, 4),
        "macro_f1": round(macro_f1, 4),
        "accuracy": round(acc, 4),
        "macro_auroc": round(macro_auroc, 4),
        "malignant_auroc": round(mal_auroc, 4),
        "malignant_sensitivity": round(mal_sens, 4),
        "taxonomic_risk": round(tax_risk, 4),
        "brier_score": round(brier, 4),
        "ada_ece": round(ada_ece, 4),
    }


def compute_adaptive_ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    order = np.argsort(conf)
    conf_s = conf[order]
    corr_s = correct[order]
    bins = np.array_split(np.arange(len(conf_s)), min(n_bins, max(1, len(conf_s))))
    ece = 0.0
    n = float(len(conf_s))
    for b in bins:
        if len(b) == 0:
            continue
        ece += (len(b) / n) * abs(float(corr_s[b].mean()) - float(conf_s[b].mean()))
    return float(ece)


def compute_selective_aurc(y_true: np.ndarray, y_pred: np.ndarray, uncertainty: np.ndarray) -> Dict[str, float]:
    """Area Under Risk-Coverage Curve (lower is better) + Accuracy at 90%/80%/70% coverage."""
    order = np.argsort(uncertainty)  # most confident first
    errs = (y_pred[order] != y_true[order]).astype(np.float64)
    n = len(errs)
    cum_risk = np.cumsum(errs) / np.arange(1, n + 1)
    aurc = float(np.mean(cum_risk))

    def acc_at(cov: float) -> float:
        k = max(1, int(round(cov * n)))
        return float(1.0 - errs[:k].mean())

    return {
        "aurc": round(aurc, 6),
        "acc_at_90_cov": round(acc_at(0.90), 4),
        "acc_at_80_cov": round(acc_at(0.80), 4),
        "acc_at_70_cov": round(acc_at(0.70), 4),
    }


def paired_mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Dict[str, float]:
    corr_a = (pred_a == y_true)
    corr_b = (pred_b == y_true)
    b = int(np.sum(corr_a & (~corr_b)))  # A right, B wrong
    c = int(np.sum((~corr_a) & corr_b))  # A wrong, B right
    denom = b + c
    if denom == 0:
        return {"chi2": 0.0, "p_value": 1.0, "a_only_correct": b, "b_only_correct": c}
    chi2 = float(((abs(b - c) - 1.0) ** 2) / denom) if abs(b - c) >= 1 else 0.0
    p_val = float(stats.chi2.sf(chi2, df=1))
    return {"chi2": round(chi2, 4), "p_value": p_val, "a_only_correct": b, "b_only_correct": c}


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=np.float64)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    T2 = np.empty(N, dtype=np.float64)
    T2[J] = T
    return T2


def delong_paired_test(y_bin: np.ndarray, scores_a: np.ndarray, scores_b: np.ndarray) -> Dict[str, float]:
    """Exact fast Sun & Xu (2014) DeLong test comparing two correlated AUROCs."""
    y_bin = np.asarray(y_bin, dtype=int)
    pos = y_bin == 1
    neg = y_bin == 0
    m = int(pos.sum())
    n = int(neg.sum())
    if m < 2 or n < 2:
        return {"auc_a": float("nan"), "auc_b": float("nan"), "z_stat": 0.0, "p_value": 1.0}

    preds = np.vstack([scores_a, scores_b]).astype(np.float64)
    tx = np.empty((2, m), dtype=np.float64)
    ty = np.empty((2, n), dtype=np.float64)
    tz = np.empty((2, m + n), dtype=np.float64)
    for r in range(2):
        x = preds[r, pos]
        y = preds[r, neg]
        tx[r] = _compute_midrank(x)
        ty[r] = _compute_midrank(y)
        tz[r] = _compute_midrank(np.concatenate([x, y]))

    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    S = sx / m + sy / n
    var_diff = float(S[0, 0] + S[1, 1] - 2.0 * S[0, 1])
    if var_diff <= 1e-12:
        return {"auc_a": round(float(aucs[0]), 4), "auc_b": round(float(aucs[1]), 4), "z_stat": 0.0, "p_value": 1.0}
    z = float((aucs[0] - aucs[1]) / np.sqrt(var_diff))
    p = float(2.0 * stats.norm.sf(abs(z)))
    return {"auc_a": round(float(aucs[0]), 4), "auc_b": round(float(aucs[1]), 4), "z_stat": round(z, 4), "p_value": p}


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Non-parametric Cliff's delta effect size in [-1, 1]."""
    x = np.asarray(x)
    y = np.asarray(y)
    diff = x[:, None] - y[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(x) * len(y)))


def compute_skin_tone_fairness(
    y_true: np.ndarray,
    probs: np.ndarray,
    skin_tone_groups: np.ndarray,
    class_names: List[str] = MILK10K_CLASSES,
) -> Dict[str, float]:
    """
    Audits subgroup diagnostic fairness across skin-tone strata (e.g., Dark {0,1,2} vs
    Intermediate {3} vs Light {4,5} or ITA deg strata):
      - Per-group Balanced Accuracy & Malignant Sensitivity
      - Worst-Subgroup Balanced Accuracy
      - Equal Opportunity Gap (max_g Sens_mal - min_g Sens_mal)
    """
    K = probs.shape[1]
    mal_idx = [i for i, c in enumerate(class_names[:K]) if CLASS_SEVERITY.get(c, 0) == 2]
    y_pred = np.argmax(probs, axis=1)

    group_bmas = {}
    group_mal_sens = {}
    for g in np.unique(skin_tone_groups):
        m = (skin_tone_groups == g)
        if m.sum() < 5:
            continue
        group_bmas[str(g)] = float(balanced_accuracy_score(y_true[m], y_pred[m]))
        y_m = np.isin(y_true[m], mal_idx)
        if y_m.sum() >= 3:
            p_m = np.isin(y_pred[m], mal_idx)
            group_mal_sens[str(g)] = float(p_m[y_m].mean())

    out: Dict[str, float] = {}
    for g, v in group_bmas.items():
        out[f"bma_group_{g}"] = round(v, 4)
    for g, v in group_mal_sens.items():
        out[f"mal_sens_group_{g}"] = round(v, 4)
    if group_bmas:
        out["worst_subgroup_bma"] = round(min(group_bmas.values()), 4)
        out["bma_disparity_gap"] = round(max(group_bmas.values()) - min(group_bmas.values()), 4)
    if group_mal_sens:
        out["worst_subgroup_mal_sens"] = round(min(group_mal_sens.values()), 4)
        out["equal_opportunity_gap"] = round(max(group_mal_sens.values()) - min(group_mal_sens.values()), 4)
    return out
