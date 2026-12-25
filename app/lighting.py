"""Simulated lighting for the demo sliders: exposure, gamma and one glare spot.

Why these three: they are the changes an operator can picture (lamp too bright or dark, camera curve, a
reflection), and the glare formula is the one of our corruption suite (scripts/14). They are 2-D edits: they do
NOT use the part's shape. Real changes of light direction are shown with the dataset's own shift_* photos.
"""
from __future__ import annotations

import numpy as np


def apply_lighting(image: np.ndarray, exposure: float = 1.0, gamma: float = 1.0, glare: float = 0.0,
                   glare_x: float = 0.5, glare_y: float = 0.5) -> np.ndarray:
    """uint8 HxW or HxWx3 -> uint8, same shape. Neutral settings return the image unchanged.

    exposure: multiplies brightness (values above 255 clip, as in a real camera).
    gamma:    > 1 darkens the mid-tones, < 1 lifts them.
    glare:    brightness added at the centre of a soft spot; glare_x / glare_y = its position (0..1)."""
    if exposure == 1.0 and gamma == 1.0 and glare == 0.0:
        return image
    x = 255.0 * (image.astype(np.float32) / 255.0) ** gamma * exposure
    if glare > 0:
        h, w = image.shape[:2]
        sigma = 0.15 * min(h, w)                                  # same spot size as scripts/14
        gy = np.exp(-((np.arange(h, dtype=np.float32) - glare_y * h) ** 2) / (2 * sigma ** 2))
        gx = np.exp(-((np.arange(w, dtype=np.float32) - glare_x * w) ** 2) / (2 * sigma ** 2))
        spot = glare * np.outer(gy, gx)
        x = x + (spot if x.ndim == 2 else spot[..., None])
    return np.clip(x, 0, 255).astype(np.uint8)
