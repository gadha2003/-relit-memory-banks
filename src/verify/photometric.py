"""Photometric fit: how much brighter/darker (gain) and shifted (offset) is a test patch than its reference?

Model, per colour channel c:   test_c ≈ gain_c * reference_c + offset_c
  * gain  models exposure / light intensity changes (multiplicative),
  * offset models added light such as a spotlight or ambient light (additive).
Gamma is not modelled yet (planned ablation).

How it is fitted (vectorised over N patches and C channels):
  1. clipped pixels (in test OR reference) get weight 0: their true value is unknown;
  2. weighted least squares, with a small "shrinkage" towards gain = 1:
        gain = (cov(x, y) + eps) / (var(x) + eps)
     (eps = 4 = (2 grey levels)^2.) For a textured patch var(x) >> eps and this is
     ordinary least squares. For
     an almost flat patch the gain cannot be told apart from the offset, and the
     shrinkage then prefers "same exposure, different offset" instead of an
     arbitrary gain;
  3. a few rounds of Huber re-weighting: pixels with large residuals (e.g. a
     small defect inside the patch, or misaligned texture) count less;
  4. gain and offset are clipped to physically plausible bounds (config).
"""
from __future__ import annotations

import numpy as np


def fit_gain_offset(x: np.ndarray, y: np.ndarray, valid: np.ndarray, eps: float = 4.0, huber_iters: int = 3,
                    gain_bounds: tuple[float, float] = (0.25, 4.0),
                    offset_bounds: tuple[float, float] = (-128.0, 128.0)) -> dict[str, np.ndarray]:
    """x = reference, y = test: N x P x C arrays (P pixels per patch). valid: N x P bool.

    Returns gain (N x C), offset (N x C), residual (N x P x C: y - prediction),
    scale (N: robust residual size in grey levels) and valid_frac (N).
    """
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    w = np.repeat(valid[..., None].astype(np.float64), x.shape[2], axis=2)        # N x P x C
    for _ in range(huber_iters + 1):
        sw = w.sum(1) + 1e-9                                                        # N x C
        mx = (w * x).sum(1) / sw
        my = (w * y).sum(1) / sw
        cov = (w * (x - mx[:, None]) * (y - my[:, None])).sum(1) / sw
        var = (w * (x - mx[:, None]) ** 2).sum(1) / sw
        gain = np.clip((cov + eps) / (var + eps), *gain_bounds)
        offset = np.clip(my - gain * mx, *offset_bounds)
        res = y - (gain[:, None] * x + offset[:, None])
        # Huber weights: 1 for small residuals, delta/|r| beyond delta = 1.345 * robust sigma.
        sigma = 1.4826 * _weighted_median_abs(res, valid) + 1.0                     # N, +1 grey level floor
        delta = 1.345 * sigma[:, None, None]
        hub = np.minimum(1.0, delta / (np.abs(res) + 1e-9))
        w = hub * valid[..., None]
    scale = _weighted_median_abs(res, valid)
    return {"gain": gain, "offset": offset, "residual": res, "scale": scale,
            "valid_frac": valid.mean(1)}


def _weighted_median_abs(res: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Median absolute residual per patch over valid pixels and all channels (N)."""
    a = np.abs(res).mean(-1)                         # N x P (mean over channels)
    a = np.where(valid, a, np.nan)
    out = np.nanmedian(a, axis=1)
    return np.nan_to_num(out, nan=0.0)


def apply_correction(test: np.ndarray, gain: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """Undo a lighting change: corrected = (test - offset) / gain (broadcast per channel)."""
    return (test.astype(np.float64) - offset) / gain
