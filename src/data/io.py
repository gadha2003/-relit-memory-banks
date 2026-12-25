"""Image loading in one place, so every module gets images in the same format."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def load_image(path: str | Path) -> np.ndarray:
    """Load an 8-bit image as uint8: HxW for grey, HxWx3 in RGB order for colour.

    cv2 is used because it decodes large PNGs faster than PIL; it returns BGR,
    so we flip to RGB to avoid channel-order bugs later.
    """
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.dtype != np.uint8:
        raise TypeError(f"expected 8-bit image, got {img.dtype}: {path}")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def load_mask(path: str | Path) -> np.ndarray:
    """Ground-truth masks are stored as 0/255 greyscale PNGs; return a boolean array."""
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(path)
    return m > 127
