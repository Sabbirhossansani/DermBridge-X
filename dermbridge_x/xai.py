"""
Visual Explainability (XAI) Utilities for DermBridge-X.

Generates lesion-localized saliency overlays from:
  1. ConvNeXt-V2 spatial feature maps (Eigen-CAM / L2 activation energy over final stage [C, H, W]),
     highlighting localized pigment, border, and vascular morphology; or
  2. CIE-Lab optical lesion-contrast energy fallback when executing in cached-embedding mode.
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
import torch


def spatial_eigencam(feat_map: torch.Tensor) -> np.ndarray:
    """
    Compute 2D Eigen-CAM saliency from a spatial CNN feature tensor [1, C, H, W] or [C, H, W].
    Uses the first principal singular vector across channels (class-agnostic, deterministic,
    and requires zero extra backward pass on CPU).
    """
    fm = feat_map.detach().float().cpu()
    if fm.ndim == 4:
        fm = fm[0]
    C, H, W = fm.shape
    mat = fm.reshape(C, H * W)
    mat_centered = mat - mat.mean(dim=1, keepdim=True)
    try:
        _, _, vh = torch.linalg.svd(mat_centered, full_matrices=False)
        cam = vh[0].reshape(H, W).numpy()
        # Orient sign so higher mean activation corresponds to positive saliency
        energy = fm.pow(2).mean(dim=0).numpy()
        if np.corrcoef(cam.ravel(), energy.ravel())[0, 1] < 0:
            cam = -cam
        cam = np.maximum(cam, 0.0)
    except Exception:
        cam = fm.pow(2).mean(dim=0).numpy()

    lo, hi = float(cam.min()), float(cam.max())
    if hi - lo < 1e-6:
        return np.zeros((H, W), dtype=np.float32)
    return ((cam - lo) / (hi - lo)).astype(np.float32)


def optical_contrast_saliency(rgb: np.ndarray) -> np.ndarray:
    """CIE-Lab chromatic & luminance contrast saliency map (fast CPU fallback)."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    # Peripheral skin ring reference
    H, W = rgb.shape[:2]
    yy, xx = np.ogrid[:H, :W]
    cy, cx = H / 2.0, W / 2.0
    r = np.sqrt(((yy - cy) / (0.5 * H)) ** 2 + ((xx - cx) / (0.5 * W)) ** 2)
    periph = (r >= 0.72) & (r <= 0.96)
    if periph.sum() < 50:
        ref = lab.reshape(-1, 3).mean(axis=0)
    else:
        ref = lab[periph].mean(axis=0)
    de = np.linalg.norm(lab - ref[None, None, :], axis=-1)
    # Soft central Gaussian prior to suppress corner vignette
    center_w = np.exp(-0.5 * (r / 0.78) ** 2)
    sal = cv2.GaussianBlur((de * center_w).astype(np.float32), (21, 21), 0)
    lo, hi = float(sal.min()), float(sal.max())
    if hi - lo < 1e-6:
        return np.zeros((H, W), dtype=np.float32)
    return ((sal - lo) / (hi - lo)).astype(np.float32)


def render_saliency_overlay(
    rgb: np.ndarray,
    cam_2d: Optional[np.ndarray] = None,
    alpha: float = 0.42,
) -> np.ndarray:
    """Blend a normalized [0, 1] saliency heatmap onto an RGB image using Turbo colormap."""
    H, W = rgb.shape[:2]
    if cam_2d is None:
        cam_2d = optical_contrast_saliency(rgb)
    cam_resized = cv2.resize(cam_2d.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    cam_resized = np.clip(cam_resized, 0.0, 1.0)
    heat_bgr = cv2.applyColorMap((cam_resized * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    # Weight blend stronger on salient pixels so background skin remains legible
    w = (alpha * (0.25 + 0.75 * cam_resized))[..., None]
    blended = (1.0 - w) * rgb.astype(np.float32) + w * heat_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)
