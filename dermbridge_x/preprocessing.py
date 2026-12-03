"""
DermNorm-Phys: Physics-Grounded Dual-View Dermatological Preprocessing & Quantitative Metering.

Five view-aware, mathematically grounded stages tailored for paired Clinical Close-Up
and Polarized/Contact Dermoscopic skin lesion images:
  1. Vignette-Safe FOV Masking (isolates valid tissue pixels from circular dermatoscope borders)
  2. Anisotropic, Vascular- & Globule-Preserving DullRazor-Plus:
       H_aniso(x) = max_theta BH_theta(L) - min_theta BH_theta(L)
     Isotropic round features (dark-skin pores & diagnostic melanocytic dots/globules) yield
     max - min ~ 0 and are 100% PRESERVED, while linear hairs yield high anisotropy!
     Paired with a CIELAB (a*, L*) vascular veto that preserves red BCC/VASC arborizing vessels.
  3. Adaptive HSV Specular Glare Suppression (bounded-area highlight inpainting preserving
     true white regression / scar structures)
  4. Purple Surgical Marker Ink Attenuation (suppresses Clever-Hans biopsy pen rings in
     MILK10k while sparing melanin and erythema)
  5. Pre-CC Objective Perilesional ITA deg Skin-Tone Metering & Bounded Minkowski
     Shades-of-Gray Color Constancy (p=6, chromaticity-safe skin-tone preservation) +
     ABCD-Lab Quantitative Contrast Biomarkers.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Tuple

import cv2
import numpy as np


@dataclass
class DermPhysDescriptors:
    ita_deg: float
    ita_category: int          # 0 (Dark <-30) .. 5 (Very Light >55)
    lesion_skin_delta_e: float # CIELAB Euclidean contrast between lesion core & perilesional ring
    delta_L: float             # Lesion L* minus perilesional L* (negative = pigmented)
    delta_a: float             # Lesion a* minus perilesional a* (positive = erythematous/vascular)
    delta_b: float             # Lesion b* minus perilesional b* (positive = yellow/crust/keratin)
    color_variegation: float   # Mean std across (L*, a*, b*) inside lesion core
    hair_fraction: float       # Fraction of FOV pixels repaired as hair
    glare_fraction: float      # Fraction of FOV pixels repaired as specular glare
    ink_fraction: float        # Fraction of FOV pixels repaired as purple surgical pen ink
    fov_fraction: float        # Fraction of non-vignette image pixels

    def to_vector(self) -> np.ndarray:
        return np.array([
            self.ita_deg / 90.0,
            self.lesion_skin_delta_e / 50.0,
            self.delta_L / 50.0,
            self.delta_a / 30.0,
            self.delta_b / 30.0,
            self.color_variegation / 25.0,
            self.hair_fraction,
            self.glare_fraction + self.ink_fraction,
        ], dtype=np.float32)

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def ita_to_category(ita_deg: float) -> int:
    """Del Bino / Chardon 6-level ITA phototype scale (0=Dark .. 5=Very Light)."""
    if ita_deg > 55.0:
        return 5
    if ita_deg > 41.0:
        return 4
    if ita_deg > 28.0:
        return 3
    if ita_deg > 10.0:
        return 2
    if ita_deg > -30.0:
        return 1
    return 0


class DermNormPhys:
    """Physics-grounded preprocessing pipeline for dermoscopic and clinical skin images."""

    def __init__(
        self,
        minkowski_p: float = 6.0,
        enable_hair_removal: bool = True,
        enable_glare_removal: bool = True,
        enable_ink_removal: bool = True,
        enable_color_constancy: bool = True,
        hair_kernel_size: int = 15,
        hair_aniso_thresh: int = 14,
        vascular_a_veto_delta: float = 1.8,
        glare_max_area_frac: float = 0.025,
    ):
        self.minkowski_p = float(minkowski_p)
        self.enable_hair_removal = enable_hair_removal
        self.enable_glare_removal = enable_glare_removal
        self.enable_ink_removal = enable_ink_removal
        self.enable_color_constancy = enable_color_constancy
        self.hair_kernel_size = int(hair_kernel_size)
        self.hair_aniso_thresh = int(hair_aniso_thresh)
        self.vascular_a_veto_delta = float(vascular_a_veto_delta)
        self.glare_max_area_frac = float(glare_max_area_frac)
        self._hair_kernels = self._build_oriented_kernels(self.hair_kernel_size)

    @staticmethod
    def _build_oriented_kernels(k: int):
        """Four 1D oriented structuring elements (0, 45, 90, 135 deg) to detect linear hairs."""
        k = max(5, k | 1)
        c = k // 2
        k0 = np.zeros((k, k), dtype=np.uint8)
        k0[c, :] = 1
        k90 = k0.T.copy()
        k45 = np.eye(k, dtype=np.uint8)
        k135 = np.fliplr(k45).copy()
        return [k0, k45, k90, k135]

    @staticmethod
    def _compute_fov_mask(rgb: np.ndarray) -> np.ndarray:
        """Identify valid tissue FOV pixels, excluding black circular dermatoscope corners."""
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        fov = (gray > 12).astype(np.uint8)
        if fov.mean() < 0.96:
            fov = cv2.morphologyEx(fov, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fov, connectivity=8)
            if num_labels > 1:
                largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                fov = (labels == largest).astype(np.uint8)
        if fov.sum() < 64:
            fov = np.ones(gray.shape, dtype=np.uint8)
        return fov

    def _remove_hair_anisotropic(
        self, rgb: np.ndarray, fov: np.ndarray, thresh: int
    ) -> Tuple[np.ndarray, float]:
        """
        Anisotropic DullRazor-Plus:
          H_aniso = max_theta BH_theta(L) - min_theta BH_theta(L)
        Zero on isotropic round pores & melanocytic dots/globules; high strictly on linear hairs!
        Guarded by CIELAB a* vascular chromaticity veto so red BCC/VASC vessels are preserved.
        """
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        L_u8 = np.clip(lab[:, :, 0], 0, 255).astype(np.uint8)
        a_ch = lab[:, :, 1]  # OpenCV [0..255], neutral=128

        bhs = [cv2.morphologyEx(L_u8, cv2.MORPH_BLACKHAT, ker).astype(np.int16) for ker in self._hair_kernels]
        bh_stack = np.stack(bhs, axis=0)
        bh_aniso = (bh_stack.max(axis=0) - bh_stack.min(axis=0)).clip(0, 255).astype(np.uint8)

        # Vascular chromaticity veto: protect red capillaries/arborizing vessels
        local_a = cv2.medianBlur(a_ch.astype(np.uint8), 15).astype(np.float32)
        not_vascular = (a_ch - local_a) < self.vascular_a_veto_delta

        # Additional color guard: true hairs are neutral/dark (low R-G excess compared to blood vessels)
        r_minus_g = rgb[:, :, 0].astype(np.float32) - rgb[:, :, 1].astype(np.float32)
        local_rg = cv2.medianBlur(np.clip(r_minus_g + 128, 0, 255).astype(np.uint8), 15).astype(np.float32) - 128.0
        not_erythema_vessel = (r_minus_g - local_rg) < 10.0

        hair_mask = ((bh_aniso > thresh) & not_vascular & not_erythema_vessel & (fov > 0)).astype(np.uint8)
        if hair_mask.sum() > 0:
            # Remove tiny isotropic specks (<10 px) while retaining elongated hair strokes
            num_l, labels, stats, _ = cv2.connectedComponentsWithStats(hair_mask, connectivity=8)
            clean_h = np.zeros_like(hair_mask)
            for lbl in range(1, num_l):
                area = int(stats[lbl, cv2.CC_STAT_AREA])
                bw = max(1, int(stats[lbl, cv2.CC_STAT_WIDTH]))
                bh = max(1, int(stats[lbl, cv2.CC_STAT_HEIGHT]))
                aspect = max(bw / bh, bh / bw)
                if area >= 14 or (area >= 8 and aspect >= 2.0):
                    clean_h[labels == lbl] = 1
            hair_mask = clean_h

            hair_frac = float(hair_mask.sum()) / max(float(fov.sum()), 1.0)
            if hair_frac > 0.14:
                hi = int(np.percentile(bh_aniso[fov > 0], 93))
                hair_mask = ((bh_aniso > max(hi, thresh + 8)) & not_vascular & not_erythema_vessel & (fov > 0)).astype(np.uint8)
                hair_frac = float(hair_mask.sum()) / max(float(fov.sum()), 1.0)
            if hair_mask.sum() > 0:
                hair_mask = cv2.dilate(hair_mask, np.ones((3, 3), np.uint8), iterations=1)
                repaired = cv2.inpaint(rgb, (hair_mask * 255).astype(np.uint8), 3, cv2.INPAINT_TELEA)
                return repaired, hair_frac
        return rgb, 0.0

    def _suppress_specular_glare(
        self, rgb: np.ndarray, fov: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """Detect small, desaturated bright specular flash/oil highlights and inpaint cleanly."""
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        S = hsv[:, :, 1]
        V = hsv[:, :, 2]
        raw_glare = ((V > 242) & (S < 32) & (fov > 0)).astype(np.uint8)
        if raw_glare.sum() == 0:
            return rgb, 0.0

        max_pixels = int(self.glare_max_area_frac * float(fov.sum()))
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_glare, connectivity=8)
        clean_mask = np.zeros_like(raw_glare)
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if 2 <= area <= max_pixels:
                clean_mask[labels == lbl] = 1

        glare_frac = float(clean_mask.sum()) / max(float(fov.sum()), 1.0)
        if clean_mask.sum() > 0:
            clean_mask = cv2.dilate(clean_mask, np.ones((3, 3), np.uint8), iterations=1)
            repaired = cv2.inpaint(rgb, (clean_mask * 255).astype(np.uint8), 3, cv2.INPAINT_TELEA)
            return repaired, glare_frac
        return rgb, 0.0

    def _attenuate_surgical_ink(
        self, rgb: np.ndarray, fov: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """
        Detect & inpaint purple/blue-violet surgical marker pen ink (Clever-Hans biopsy shortcut
        quantified by MILK10k MONET_skin_markings_pen_ink_purple_pen).
        Targets vivid blue/violet ink (OpenCV H in [105, 162], S >= 60, b* < -10 in CIELAB)
        so red erythema, brown melanin, and desaturated blue-white veil are spared.
        """
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        b_cie = lab[:, :, 2] - 128.0

        # Real surgical marker pen ink is DARK & VIVID blue-violet (V <= 155, S >= 85, b* < -18);
        # pale lavender-pink polarized dermoscopy backgrounds have high V (>160) and low S (<80).
        ink_mask = (
            (H >= 105) & (H <= 160) & (S >= 85) & (V >= 15) & (V <= 155) & (b_cie < -18.0) & (fov > 0)
        ).astype(np.uint8)
        if ink_mask.sum() < 16:
            return rgb, 0.0

        ink_mask = cv2.morphologyEx(ink_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        ink_mask = cv2.dilate(ink_mask, np.ones((7, 7), np.uint8), iterations=1)
        ink_frac = float(ink_mask.sum()) / max(float(fov.sum()), 1.0)
        if ink_frac > 0.28 or ink_mask.sum() < 16:
            return rgb, 0.0
        repaired = cv2.inpaint(rgb, (ink_mask * 255).astype(np.uint8), 7, cv2.INPAINT_TELEA)
        return repaired, ink_frac

    def _shades_of_gray_bounded(self, rgb: np.ndarray, fov: np.ndarray) -> np.ndarray:
        """
        Chromaticity-Bounded FOV-Masked Minkowski Shades-of-Gray (p=6).
        Normalizes severe ambient illuminant color casts while gently bounding channel gains
        to [0.88, 1.15] (damping factor 0.55) so healthy pink/melanin skin never turns green!
        """
        img_f = rgb.astype(np.float32)
        valid = fov > 0
        if valid.sum() < 64:
            return rgb

        gray = img_f.mean(axis=2)
        lo, hi = np.percentile(gray[valid], [2.0, 98.0])
        omega = valid & (gray >= max(lo, 10.0)) & (gray <= min(hi, 250.0))
        if omega.sum() < 64:
            omega = valid

        p = self.minkowski_p
        pixels = np.maximum(img_f[omega], 1.0) / 255.0
        illum = np.power(np.mean(np.power(pixels, p), axis=0), 1.0 / p)
        norm = np.linalg.norm(illum)
        if norm < 1e-6:
            return rgb
        illum_unit = illum / norm
        raw_scale = (1.0 / np.sqrt(3.0)) / np.maximum(illum_unit, 1e-4)
        # Soft-damped chromaticity preservation (avoids unnatural green tint on warm skin)
        scale = 1.0 + 0.55 * (raw_scale - 1.0)
        scale = np.clip(scale, 0.88, 1.15)
        out = np.clip(img_f * scale.reshape(1, 1, 3), 0.0, 255.0).astype(np.uint8)
        out[~valid] = rgb[~valid]
        return out

    @staticmethod
    def _extract_phys_descriptors(
        rgb_pre_cc: np.ndarray,
        rgb_post_cc: np.ndarray,
        fov: np.ndarray,
        hair_frac: float,
        glare_frac: float,
        ink_frac: float,
    ) -> DermPhysDescriptors:
        """
        Measure objective perilesional ITA deg strictly on PRE-color-constancy tissue pixels
        (preserving true melanin L* and b*!), and lesion-vs-skin contrast on post-CC pixels.
        """
        # 1. Pre-CC CIELAB for accurate melanin ITA deg
        lab_pre = cv2.cvtColor(rgb_pre_cc, cv2.COLOR_RGB2LAB).astype(np.float32)
        L_pre = lab_pre[:, :, 0] * (100.0 / 255.0)
        a_pre = lab_pre[:, :, 1] - 128.0
        b_pre = lab_pre[:, :, 2] - 128.0

        h, w = fov.shape
        yy, xx = np.ogrid[:h, :w]
        cy, cx = h / 2.0, w / 2.0
        r_norm = np.sqrt(((yy - cy) / max(h / 2.0, 1.0)) ** 2 + ((xx - cx) / max(w / 2.0, 1.0)) ** 2)

        outer_ring = (fov > 0) & (r_norm >= 0.62) & (r_norm <= 0.96)
        center_core = (fov > 0) & (r_norm <= 0.45)
        if outer_ring.sum() < 32:
            outer_ring = fov > 0
        if center_core.sum() < 32:
            center_core = fov > 0

        ref_L = float(np.median(L_pre[outer_ring]))
        ref_a = float(np.median(a_pre[outer_ring]))
        ref_b = float(np.median(b_pre[outer_ring]))

        dist_map = np.sqrt((L_pre - ref_L) ** 2 + (a_pre - ref_a) ** 2 + (b_pre - ref_b) ** 2)
        thresh = float(np.percentile(dist_map[fov > 0], 70.0))
        lesion_mask = (fov > 0) & (r_norm <= 0.75) & (dist_map >= thresh)
        peri_mask = (fov > 0) & (~lesion_mask)
        if lesion_mask.sum() < 32:
            lesion_mask = center_core
        if peri_mask.sum() < 32:
            peri_mask = outer_ring

        # Use median perilesional L* and positive-floored b* for robust Del Bino ITA deg
        peri_L = L_pre[peri_mask]
        peri_b = b_pre[peri_mask]
        q20, q85 = np.percentile(peri_L, [20.0, 85.0])
        clean_p = (peri_L >= q20) & (peri_L <= q85)
        if clean_p.sum() < 16:
            clean_p = np.ones_like(peri_L, dtype=bool)
        med_L = float(np.median(peri_L[clean_p]))
        med_b = float(np.median(peri_b[clean_p]))
        # Standard dermatology ITA formula (with floor on b* for rare cool-white dermatoscopes)
        b_safe = max(med_b, 2.0)
        ita_deg = float(np.clip(np.degrees(np.arctan((med_L - 50.0) / b_safe)), -75.0, 80.0))

        # 2. Post-CC CIELAB for illumination-invariant ABCD contrast biomarkers
        lab_post = cv2.cvtColor(rgb_post_cc, cv2.COLOR_RGB2LAB).astype(np.float32)
        Lp = lab_post[:, :, 0] * (100.0 / 255.0)
        ap = lab_post[:, :, 1] - 128.0
        bp = lab_post[:, :, 2] - 128.0

        dL = float(np.mean(Lp[lesion_mask]) - np.mean(Lp[peri_mask]))
        da = float(np.mean(ap[lesion_mask]) - np.mean(ap[peri_mask]))
        db = float(np.mean(bp[lesion_mask]) - np.mean(bp[peri_mask]))
        delta_e = float(np.sqrt(dL ** 2 + da ** 2 + db ** 2))
        variegation = float(
            (np.std(Lp[lesion_mask]) + np.std(ap[lesion_mask]) + np.std(bp[lesion_mask])) / 3.0
        )

        return DermPhysDescriptors(
            ita_deg=round(ita_deg, 2),
            ita_category=ita_to_category(ita_deg),
            lesion_skin_delta_e=round(delta_e, 2),
            delta_L=round(dL, 2),
            delta_a=round(da, 2),
            delta_b=round(db, 2),
            color_variegation=round(variegation, 2),
            hair_fraction=round(hair_frac, 4),
            glare_fraction=round(glare_frac, 4),
            ink_fraction=round(ink_frac, 4),
            fov_fraction=round(float(fov.mean()), 4),
        )

    def __call__(
        self, rgb: np.ndarray, view_type: str = "dermoscopic"
    ) -> Tuple[np.ndarray, DermPhysDescriptors]:
        assert rgb.ndim == 3 and rgb.shape[2] == 3, f"Expected HxWx3 RGB image, got {rgb.shape}"
        img = rgb.copy()
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)

        fov = self._compute_fov_mask(img)
        hair_frac = 0.0
        glare_frac = 0.0
        ink_frac = 0.0

        if self.enable_ink_removal:
            img, ink_frac = self._attenuate_surgical_ink(img, fov)

        if self.enable_hair_removal:
            t = self.hair_aniso_thresh if view_type == "dermoscopic" else self.hair_aniso_thresh + 6
            img, hair_frac = self._remove_hair_anisotropic(img, fov, thresh=t)

        if self.enable_glare_removal:
            img, glare_frac = self._suppress_specular_glare(img, fov)

        # Snapshot artifact-repaired image BEFORE color constancy for true melanin ITA deg
        img_pre_cc = img
        if self.enable_color_constancy:
            img_post_cc = self._shades_of_gray_bounded(img, fov)
        else:
            img_post_cc = img

        desc = self._extract_phys_descriptors(
            img_pre_cc, img_post_cc, fov, hair_frac, glare_frac, ink_frac
        )
        return img_post_cc, desc
