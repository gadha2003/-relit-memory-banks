"""Clipping mask: find pixels where the camera sensor saturated (white) or saw nothing (black).

Why: in a clipped pixel the true brightness is lost. If a defect sits inside
an overexposed highlight, no lighting correction can recover it, so the
lighting check must not judge those pixels ("cannot inspect"), and they must
be left out of every photometric fit (they would bias gain/offset estimates).

Definition used here:
  * work on the raw 8-bit image (0..255), before any normalisation;
  * a pixel is "high-clipped" if ANY channel is >= high, "low-clipped" if ANY
    channel is <= low. We use ANY (not ALL) because one saturated channel is
    already enough to break a per-channel colour fit;
  * optionally dilate the mask by a few pixels, because pixels right next to a
    saturated area are often affected by blooming / lens blur.
The thresholds low/high and the dilation radius are hyperparameters: they must
be chosen on train/validation data only (project plan rule 1).
"""
from __future__ import annotations

import cv2
import numpy as np


def clipping_masks(image: np.ndarray, low: int = 0, high: int = 255,
                   dilate_px: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Return (low_mask, high_mask) as boolean HxW arrays.

    image: uint8 array, HxW (grey) or HxWxC (colour).
    low/high: a pixel counts as clipped if any channel is <= low or >= high.
    dilate_px: grow each mask by this many pixels (elliptical structuring element).
    """
    if image.dtype != np.uint8:
        raise TypeError(f"clipping must be computed on the raw 8-bit image, got {image.dtype}")
    if image.ndim == 2:
        image = image[..., None]
    low_mask = (image <= low).any(axis=-1)
    high_mask = (image >= high).any(axis=-1)
    if dilate_px > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        low_mask = cv2.dilate(low_mask.astype(np.uint8), kernel).astype(bool)
        high_mask = cv2.dilate(high_mask.astype(np.uint8), kernel).astype(bool)
    return low_mask, high_mask


def clipping_mask(image: np.ndarray, low: int = 0, high: int = 255, dilate_px: int = 0) -> np.ndarray:
    """Union of low- and high-clipped pixels (the 'cannot use this pixel' mask)."""
    low_mask, high_mask = clipping_masks(image, low, high, dilate_px)
    return low_mask | high_mask
