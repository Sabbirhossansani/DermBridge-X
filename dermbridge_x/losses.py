"""
Multi-Objective Loss Suite for DermBridge-X:
  1. Evidential Dempster-Shafer (Subjective Logic) Fusion & Class-Balanced EDL Loss
     - Combines clinical-view evidence, dermoscopic-view evidence, and metadata evidence
       via exact Dempster-Shafer rule of combination (returning fused Dirichlet alpha,
       epistemic vacuity u = K/S, and cross-modal conflict C_conflict in [0, 1]).
  2. Asymmetric Hierarchical Taxonomic Risk Penalty
     - Penalizes Malignant (MEL, BCC, SCCKA, MAL_OTH) misclassified as Benign/Inflammatory
       more heavily than intra-benign confusion, directly optimizing clinical safety.
  3. Privileged Cross-View Latent Bridge Loss (Cosine + Symmetric InfoNCE)
     - Trains the Bridge Projector B(z_clin, z_meta) -> z_derm_hat so when dermoscopy is
       absent at deployment (e.g., PAD-UFES-20 smartphone primary care), the hallucinated
       dermoscopic embedding aligns closely with the true privileged dermoscopy manifold.
  4. MONET Clinical Concept Bottleneck Loss (Masked Smooth-L1 / BCE-with-Soft-Targets)
     - Supervises interpretable dermatology concept predictions on MILK10k MONET scores.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# Official 11 MILK10k diagnostic classes (canonical order)
MILK10K_CLASSES: List[str] = [
    "AKIEC", "BCC", "BEN_OTH", "BKL", "DF", "INF",
    "MAL_OTH", "MEL", "NV", "SCCKA", "VASC",
]

# Clinical severity tiers: 2=Malignant, 1=Premalignant, 0=Benign/Inflammatory
CLASS_SEVERITY: Dict[str, int] = {
    "MEL": 2,
    "BCC": 2,
    "SCCKA": 2,
    "MAL_OTH": 2,
    "AKIEC": 1,
    "NV": 0,
    "BKL": 0,
    "DF": 0,
    "VASC": 0,
    "BEN_OTH": 0,
    "INF": 0,
}


def build_taxonomic_risk_matrix(class_names: List[str] = MILK10K_CLASSES) -> torch.Tensor:
    """
    Build asymmetric clinical cost matrix W[true_y, pred_k]:
      - Missing a malignant lesion (true=2, pred=0): cost 2.5
      - Downgrading malignant to premalignant (true=2, pred=1): cost 1.5
      - Confusing melanoma (MEL) with non-melanoma malignancy: cost 1.4
      - Missing premalignant (true=1, pred=0): cost 1.4
      - False positive benign -> malignant (true=0, pred=2): cost 1.15
      - Benign <-> Benign confusion: cost 1.0
      - Correct class: cost 0.0
    """
    K = len(class_names)
    W = torch.ones((K, K), dtype=torch.float32)
    for i, ci in enumerate(class_names):
        si = CLASS_SEVERITY.get(ci, 0)
        for j, cj in enumerate(class_names):
            if i == j:
                W[i, j] = 0.0
                continue
            sj = CLASS_SEVERITY.get(cj, 0)
            if si == 2 and sj == 0:
                W[i, j] = 2.5 if ci != "MEL" else 3.0
            elif si == 2 and sj == 1:
                W[i, j] = 1.6 if ci != "MEL" else 2.0
            elif si == 2 and sj == 2:
                W[i, j] = 1.4 if ci == "MEL" else 1.15
            elif si == 1 and sj == 0:
                W[i, j] = 1.4
            elif si == 0 and sj == 2:
                W[i, j] = 1.15
            else:
                W[i, j] = 1.0
    return W


def dempster_shafer_combine(
    alpha1: torch.Tensor, alpha2: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact Subjective Logic / Dempster-Shafer combination of two Dirichlet opinions.
    Inputs:
      alpha1, alpha2: [B, K] Dirichlet parameters (alpha_k = e_k + 1 >= 1).
    Returns:
      alpha_fused: [B, K] combined Dirichlet parameters (>= 1)
      conflict:    [B] pairwise cross-modal belief conflict C in [0, 1)
    """
    K = alpha1.shape[-1]
    S1 = alpha1.sum(dim=-1, keepdim=True)
    S2 = alpha2.sum(dim=-1, keepdim=True)
    b1 = (alpha1 - 1.0) / S1
    b2 = (alpha2 - 1.0) / S2
    u1 = K / S1
    u2 = K / S2

    # Conflict C = sum_{i != j} b1_i * b2_j = (sum b1)(sum b2) - sum_k b1_k b2_k
    sum_b1 = b1.sum(dim=-1, keepdim=True)
    sum_b2 = b2.sum(dim=-1, keepdim=True)
    agree = (b1 * b2).sum(dim=-1, keepdim=True)
    C = (sum_b1 * sum_b2 - agree).clamp(min=0.0, max=0.999)
    denom = (1.0 - C).clamp(min=1e-4)

    b_fused = (b1 * b2 + b1 * u2 + b2 * u1) / denom
    u_fused = (u1 * u2) / denom
    S_fused = K / u_fused.clamp(min=1e-4)
    alpha_fused = (b_fused * S_fused + 1.0).clamp(min=1.0, max=1e4)
    return alpha_fused, C.squeeze(-1)


def multi_opinion_ds_fusion(
    alphas: List[torch.Tensor],
    present_masks: Optional[List[torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fuse M Dirichlet modality opinions cleanly, automatically skipping absent modalities
    (an absent modality carries pure vacuity: alpha = 1, b = 0, u = 1 — exact identity
    element of Dempster-Shafer fusion!).

    Returns:
      alpha_fused: [B, K]
      vacuity:     [B] epistemic vacuity u = K / S_fused in (0, 1]
      mean_conflict: [B] mean pairwise cross-modal conflict across active modalities
    """
    assert len(alphas) >= 1
    B, K = alphas[0].shape
    device = alphas[0].device

    masked_alphas = []
    for idx, a in enumerate(alphas):
        if present_masks is not None and present_masks[idx] is not None:
            m = present_masks[idx].to(device=device, dtype=a.dtype).view(B, 1)
            # Absent modality becomes pure vacuity alpha = ones (b=0, u=1)
            a_eff = m * a + (1.0 - m) * torch.ones_like(a)
        else:
            a_eff = a
        masked_alphas.append(a_eff)

    fused = masked_alphas[0]
    conflicts = []
    for a_next in masked_alphas[1:]:
        fused, c = dempster_shafer_combine(fused, a_next)
        conflicts.append(c)

    S = fused.sum(dim=-1)
    vacuity = (K / S).clamp(min=0.0, max=1.0)
    if conflicts:
        mean_conflict = torch.stack(conflicts, dim=0).mean(dim=0)
    else:
        mean_conflict = torch.zeros(B, device=device, dtype=fused.dtype)
    return fused, vacuity, mean_conflict


class EvidentialTaxonomicLoss(nn.Module):
    """
    Class-balanced Evidential Dirichlet loss + KL regularization to uniform vacuity +
    asymmetric clinical taxonomic risk regularization.
    """

    def __init__(
        self,
        num_classes: int = 11,
        class_weights: Optional[torch.Tensor] = None,
        kl_weight_max: float = 0.20,
        risk_weight: float = 0.25,
        anneal_epochs: int = 10,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.kl_weight_max = kl_weight_max
        self.risk_weight = risk_weight
        self.anneal_epochs = max(1, anneal_epochs)
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.float())
        else:
            self.register_buffer("class_weights", torch.ones(num_classes, dtype=torch.float32))
        self.register_buffer("risk_matrix", build_taxonomic_risk_matrix()[:num_classes, :num_classes])

    @staticmethod
    def _kl_dirichlet(alpha: torch.Tensor) -> torch.Tensor:
        K = alpha.shape[-1]
        ones = torch.ones((1, K), device=alpha.device, dtype=alpha.dtype)
        S_alpha = alpha.sum(dim=-1, keepdim=True)
        S_beta = ones.sum(dim=-1, keepdim=True)
        lnB = torch.lgamma(S_alpha) - torch.lgamma(alpha).sum(dim=-1, keepdim=True)
        lnB_uni = torch.lgamma(ones).sum(dim=-1, keepdim=True) - torch.lgamma(S_beta)
        dg0 = torch.digamma(S_alpha)
        dg1 = torch.digamma(alpha)
        kl = ((alpha - ones) * (dg1 - dg0)).sum(dim=-1, keepdim=True) + lnB + lnB_uni
        return kl.squeeze(-1)

    def forward(
        self, alpha: torch.Tensor, target: torch.Tensor, epoch: int = 0
    ) -> torch.Tensor:
        y_oh = F.one_hot(target, num_classes=self.num_classes).float()
        S = alpha.sum(dim=-1, keepdim=True)
        p_hat = alpha / S

        # Expected digamma cross-entropy under Dirichlet(alpha)
        edl_ce = (y_oh * (torch.digamma(S) - torch.digamma(alpha))).sum(dim=-1)
        sample_w = self.class_weights[target]
        edl_ce = (edl_ce * sample_w).mean()

        # KL divergence on misleading evidence only: alpha_tilde = y + (1 - y) * alpha
        alpha_tilde = y_oh + (1.0 - y_oh) * alpha
        anneal = min(1.0, float(epoch + 1) / float(self.anneal_epochs))
        kl_loss = self._kl_dirichlet(alpha_tilde).mean()

        # Asymmetric clinical taxonomic risk penalty: E_k[ W[y, k] * p_hat_k ]
        row_costs = self.risk_matrix[target]  # [B, K]
        risk_loss = (row_costs * p_hat).sum(dim=-1).mean()

        return edl_ce + (self.kl_weight_max * anneal) * kl_loss + self.risk_weight * risk_loss


class CrossViewBridgeLoss(nn.Module):
    """
    Privileged Cross-View Distillation Loss:
    Aligns hallucinated dermoscopic latent z_derm_hat = Bridge(z_clin, z_meta)
    to the true privileged dermoscopic latent z_derm (detached target) via
    Cosine distance + temperature-scaled InfoNCE contrastive alignment.
    """

    def __init__(self, temperature: float = 0.12):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        z_pred: torch.Tensor,
        z_target: torch.Tensor,
        both_present_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if both_present_mask is not None:
            valid = both_present_mask.bool()
            if valid.sum() < 2:
                return z_pred.new_tensor(0.0)
            z_pred = z_pred[valid]
            z_target = z_target[valid]

        p = F.normalize(z_pred, dim=-1)
        t = F.normalize(z_target.detach(), dim=-1)

        cos_loss = (1.0 - (p * t).sum(dim=-1)).mean()
        logits = (p @ t.T) / self.temperature
        labels = torch.arange(logits.shape[0], device=logits.device)
        nce_loss = F.cross_entropy(logits, labels)
        return 0.5 * cos_loss + 0.5 * nce_loss


class DermBridgeMultiTaskLoss(nn.Module):
    """Combined Q1 multi-objective loss for DermBridge-X."""

    def __init__(
        self,
        num_classes: int = 11,
        class_weights: Optional[torch.Tensor] = None,
        lambda_branch_edl: float = 0.35,
        lambda_bridge: float = 0.30,
        lambda_concept: float = 0.25,
        kl_weight_max: float = 0.20,
        risk_weight: float = 0.25,
    ):
        super().__init__()
        self.edl_loss = EvidentialTaxonomicLoss(
            num_classes=num_classes,
            class_weights=class_weights,
            kl_weight_max=kl_weight_max,
            risk_weight=risk_weight,
        )
        self.bridge_loss = CrossViewBridgeLoss()
        self.lambda_branch_edl = lambda_branch_edl
        self.lambda_bridge = lambda_bridge
        self.lambda_concept = lambda_concept

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        target: torch.Tensor,
        concept_targets: Optional[torch.Tensor] = None,
        concept_mask: Optional[torch.Tensor] = None,
        both_views_present: Optional[torch.Tensor] = None,
        epoch: int = 0,
    ) -> Dict[str, torch.Tensor]:
        l_fused = self.edl_loss(outputs["alpha_fused"], target, epoch=epoch)

        # Deep supervision on individual modality opinions so each branch stays calibrated standalone
        l_branches = l_fused.new_tensor(0.0)
        branch_keys = ["alpha_clin", "alpha_derm", "alpha_meta"]
        active_b = 0
        for bk in branch_keys:
            if bk in outputs and outputs[bk] is not None:
                l_branches = l_branches + self.edl_loss(outputs[bk], target, epoch=epoch)
                active_b += 1
        if active_b > 0:
            l_branches = l_branches / float(active_b)

        # Cross-view privileged bridge distillation (clin+meta -> derm AND derm+meta -> clin)
        l_bridge = l_fused.new_tensor(0.0)
        if "z_derm_hat" in outputs and "z_derm_true" in outputs:
            l_bridge = l_bridge + self.bridge_loss(
                outputs["z_derm_hat"], outputs["z_derm_true"], both_views_present
            )
        if "z_clin_hat" in outputs and "z_clin_true" in outputs:
            l_bridge = l_bridge + 0.5 * self.bridge_loss(
                outputs["z_clin_hat"], outputs["z_clin_true"], both_views_present
            )

        # MONET clinical concept supervision (soft probabilities in [0, 1])
        l_concept = l_fused.new_tensor(0.0)
        if (
            concept_targets is not None
            and "concept_logits" in outputs
            and outputs["concept_logits"] is not None
        ):
            preds = torch.sigmoid(outputs["concept_logits"])
            if concept_mask is not None:
                m = concept_mask.float()
                denom = m.sum().clamp(min=1.0)
                l_concept = (F.smooth_l1_loss(preds, concept_targets.float(), reduction="none") * m).sum() / denom
            else:
                l_concept = F.smooth_l1_loss(preds, concept_targets.float())

        total = (
            l_fused
            + self.lambda_branch_edl * l_branches
            + self.lambda_bridge * l_bridge
            + self.lambda_concept * l_concept
        )
        return {
            "total": total,
            "edl_fused": l_fused.detach(),
            "edl_branches": l_branches.detach(),
            "bridge": l_bridge.detach(),
            "concept": l_concept.detach(),
        }
