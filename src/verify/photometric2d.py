"""Image-space (2-D) photometric transforms: the control for our physically relit memory bank.

Why: our novelty claim is that SHAPE-DEPENDENT relighting (shading + highlights from the object's depth,
src/verify/relight.py) is what helps. The obvious objection is "any lighting augmentation would do".
To test that, this module produces the same number of augmented copies with the 2-D transform family of
TRAC-AD (Chen et al., Electronics 2026, Sec. 3.6), which ignores geometry: brightness, contrast, gamma,
normalised RGB gains, directional ramp gradient, vignetting and a soft Gaussian shadow. Ranges are copied
from that paper (fixed a priori, nothing tuned here). Everything else in the pipeline stays identical, so
any difference between the two runs is due to geometry-aware vs 2-D lighting.
"""
from __future__ import annotations

import cv2
import numpy as np

KINDS = ("brightness", "contrast", "gamma", "rgb_gain", "gradient", "vignette", "shadow")


def _grid(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    return y / max(h - 1, 1), x / max(w - 1, 1)


def transform_2d(image: np.ndarray, rng: np.random.Generator, kind: str | None = None) -> tuple[np.ndarray, str]:
    """Apply one randomly drawn 2-D transform. image: uint8 HxW or HxWx3. Returns (uint8 image, kind)."""
    kind = kind or str(rng.choice(KINDS))
    x = image.astype(np.float32)
    h, w = x.shape[:2]
    field = None                                           # multiplicative per-pixel field, if spatial
    if kind == "brightness":
        x = x * rng.uniform(0.78, 1.22)
    elif kind == "contrast":
        m = x.mean()
        x = (x - m) * rng.uniform(0.80, 1.20) + m
    elif kind == "gamma":
        x = 255.0 * (x / 255.0) ** rng.uniform(0.82, 1.18)
    elif kind == "rgb_gain":
        if x.ndim == 3:
            g = rng.uniform(0.90, 1.10, 3)
            x = x * (g / g.mean())
    elif kind == "gradient":
        yy, xx = _grid(h, w)
        a = rng.uniform(0, 2 * np.pi)
        ramp = (xx - 0.5) * np.cos(a) + (yy - 0.5) * np.sin(a)
        ramp = ramp / max(np.abs(ramp).max(), 1e-6)        # normalised to [-1, 1]
        field = 1.0 + rng.uniform(0.10, 0.22) * ramp
    elif kind == "vignette":
        yy, xx = _grid(h, w)
        r2 = ((xx - 0.5) ** 2 + (yy - 0.5) ** 2) / 0.5
        field = 1.0 - rng.uniform(0.10, 0.28) * np.clip(r2, 0, 1)
    elif kind == "shadow":
        yy, xx = _grid(h, w)
        cy, cx = rng.uniform(0.2, 0.8, 2)
        s = rng.uniform(0.18, 0.40)
        blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s)).astype(np.float32)
        sigma = 0.02 * max(h, w)
        blob = cv2.GaussianBlur(blob, (0, 0), sigmaX=sigma, sigmaY=sigma)
        field = 1.0 - rng.uniform(0.10, 0.25) * blob
    else:
        raise ValueError(kind)
    if field is not None:
        x = x * (field if x.ndim == 2 else field[..., None])
    return np.clip(x, 0, 255).astype(np.uint8), kind
