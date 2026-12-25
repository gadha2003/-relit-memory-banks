"""Illumination normalisation of the input image (method 4, a Retinex-style competitor).

Why: an image is roughly reflectance x illumination. Lighting changes that are SMOOTH across the
image (gradients, broad glare, exposure) live in the low spatial frequencies; defects are local.
Dividing the image by a heavily blurred copy of its own brightness removes the smooth part and
keeps the local detail. Applied identically to memory-bank and test images, so both are compared
in the same "lighting-flattened" space.

Limits (by design): it cannot restore clipped pixels, it cannot remove sharp shadows or highlights
smaller than the blur, and very large defects (bigger than the blur) are partly flattened too.

Parameter fixed a priori (2026-12-05), not tuned on test data:
  sigma = 0.1 x the shorter image side (a "smooth" lighting change varies over >= 10% of the image).
"""
from __future__ import annotations

import cv2
import numpy as np


def illumination_normalise(image: np.ndarray, sigma_frac: float = 0.1, eps: float = 4.0) -> np.ndarray:
    """uint8 HxW or HxWxC -> uint8, same shape. Colour ratios are kept (one shading map for all channels)."""
    x = image.astype(np.float32)
    lum = x if x.ndim == 2 else x.mean(-1)
    sigma = sigma_frac * min(lum.shape)
    shading = cv2.GaussianBlur(lum, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT)
    gain = shading.mean() / (shading + eps)          # brings every region to the image's mean brightness
    out = x * (gain if x.ndim == 2 else gain[..., None])
    return np.clip(out, 0, 255).astype(np.uint8)
