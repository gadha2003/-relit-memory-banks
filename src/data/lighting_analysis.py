"""Descriptive checks on how the lighting conditions of MVTec AD 2 relate to each other.

Why: our method assumes that a lighting change is (mostly) a smooth photometric
change of an otherwise identical, aligned image. Before building on that, we
measure on test_public scenes (same object, several lightings):
  1. alignment   - is the object at the same pixel position in every lighting?
                   (if not, the reference-patch comparison needs alignment)
  2. mask IoU    - are defect masks identical across lightings? (same physical defect)
  3. global fit  - how much of the change does ONE global per-channel
                   gain/offset explain (R^2)? Low R^2 means the change is local
                   (spotlights, gradients, reflections), which is the motivation for
                   a spatially varying illumination field rather than a global one.
These are descriptive statistics for the paper's data section. They must NOT be
used to pick any hyperparameter of the method (project plan rule 1).
"""
from __future__ import annotations

import cv2
import numpy as np


def downscale(img: np.ndarray, factor: int) -> np.ndarray:
    """Shrink by an integer factor with area averaging (no aliasing)."""
    h, w = img.shape[:2]
    return cv2.resize(img, (w // factor, h // factor), interpolation=cv2.INTER_AREA)


def estimate_shift(ref: np.ndarray, mov: np.ndarray) -> tuple[float, float, float]:
    """Translation (dx, dy) of `mov` relative to `ref`, plus a confidence in [0, 1].

    We correlate gradient magnitudes rather than raw intensities, because the
    intensities themselves change with lighting while edges mostly stay put.
    """
    def grad(x: np.ndarray) -> np.ndarray:
        g = x.astype(np.float32) if x.ndim == 2 else x.astype(np.float32).mean(axis=2)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        return cv2.magnitude(gx, gy)

    return phase_correlation(grad(ref), grad(mov))


def _parabolic_offset(left: float, centre: float, right: float) -> float:
    """Sub-pixel position of a peak from its two neighbours (fit a parabola through 3 points)."""
    denom = left - 2 * centre + right
    return 0.0 if denom == 0 else 0.5 * (left - right) / denom


def phase_correlation(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Shift (dx, dy) such that b(x, y) ≈ a(x - dx, y - dy), plus the peak height as confidence.

    Written by hand instead of cv2.phaseCorrelate: on 2026-12-04 we found that
    OpenCV returns a spurious 0.5 px shift when an image of width 612 is
    compared with ITSELF (see tests/test_lighting_analysis.py).
    """
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    fa, fb = np.fft.fft2(a * win), np.fft.fft2(b * win)
    cross = fb * np.conj(fa)
    corr = np.real(np.fft.ifft2(cross / (np.abs(cross) + 1e-12)))
    py, px = np.unravel_index(np.argmax(corr), corr.shape)
    h, w = corr.shape
    dy = py + _parabolic_offset(corr[(py - 1) % h, px], corr[py, px], corr[(py + 1) % h, px])
    dx = px + _parabolic_offset(corr[py, (px - 1) % w], corr[py, px], corr[py, (px + 1) % w])
    # Peaks past the middle are negative shifts (the FFT wraps around).
    dy = dy - h if dy > h / 2 else dy
    dx = dx - w if dx > w / 2 else dx
    return float(dx), float(dy), float(corr[py, px])


def global_affine_fit(ref: np.ndarray, mov: np.ndarray, valid: np.ndarray) -> dict:
    """Fit mov ≈ gain * ref + offset per channel by least squares on `valid` pixels.

    Returns per-channel gains/offsets and the overall R^2 (share of the
    variance of `mov` explained by the global photometric model).
    """
    ref_c = ref[..., None] if ref.ndim == 2 else ref
    mov_c = mov[..., None] if mov.ndim == 2 else mov
    gains, offsets, ss_res, ss_tot = [], [], 0.0, 0.0
    for c in range(ref_c.shape[2]):
        x = ref_c[..., c][valid].astype(np.float64)
        y = mov_c[..., c][valid].astype(np.float64)
        if x.size < 100 or x.std() < 1e-6:
            return {"gains": [], "offsets": [], "r2": float("nan"), "n_valid": int(x.size)}
        gain, offset = np.polyfit(x, y, 1)
        pred = gain * x + offset
        ss_res += float(((y - pred) ** 2).sum())
        ss_tot += float(((y - y.mean()) ** 2).sum())
        gains.append(float(gain))
        offsets.append(float(offset))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"gains": gains, "offsets": offsets, "r2": r2, "n_valid": int(valid.sum())}


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else float("nan")
