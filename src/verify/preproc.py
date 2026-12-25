"""Image pre-processing competitors: CLAHE and global histogram matching (project plan section 6, "simple competitors").

Why: the first question a reviewer asks about a lighting-robust detector is "why not just normalise the images?".
These are the two standard answers. Each is applied IDENTICALLY to every image the detector sees: the memory-bank
images, the held-out threshold images and the test images. Everything else stays exactly B2. So any difference
from B2 is caused by the pre-processing alone.

Parameters are fixed a priori (2026-12-14), before any run, and never tuned:
  * CLAHE: OpenCV's usual setting, clip limit 2.0 on an 8 x 8 tile grid, applied to the lightness channel
    (L of CIE Lab) so colours are not shifted; grey images are equalised directly.
  * Histogram matching: every image is mapped, channel by channel, onto ONE reference histogram per category:
    the average histogram of that category's memory-bank training images (normal images only, no test data).
"""
from __future__ import annotations

import cv2
import numpy as np

CLAHE_CLIP = 2.0
CLAHE_TILES = (8, 8)


def clahe(image: np.ndarray, clip: float = CLAHE_CLIP, tiles: tuple[int, int] = CLAHE_TILES) -> np.ndarray:
    """Contrast-limited adaptive histogram equalisation. uint8 HxW or HxWx3 (RGB) -> uint8, same shape.

    CLAHE equalises the histogram in each tile separately, so a dark corner and a bright corner both get full
    contrast. The clip limit stops it from amplifying noise in flat regions."""
    op = cv2.createCLAHE(clipLimit=clip, tileGridSize=tiles)
    if image.ndim == 2:
        return op.apply(image)
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    lab[..., 0] = op.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def channel_histograms(image: np.ndarray) -> np.ndarray:
    """C x 256 normalised histograms (each row sums to 1). Grey images give C = 1."""
    x = image[..., None] if image.ndim == 2 else image
    return np.stack([np.bincount(x[..., c].ravel(), minlength=256)[:256] / x[..., c].size
                     for c in range(x.shape[-1])]).astype(np.float64)


def reference_histogram(images) -> np.ndarray:
    """Average of channel_histograms() over an iterable of images: the category's 'typical training exposure'."""
    total, n = None, 0
    for im in images:
        h = channel_histograms(im)
        total = h if total is None else total + h
        n += 1
    if n == 0:
        raise ValueError("no images for the reference histogram")
    return total / n


def match_histogram(image: np.ndarray, ref_hist: np.ndarray) -> np.ndarray:
    """Map each channel so its cumulative histogram follows ref_hist (C x 256). uint8 in, uint8 out.

    For every grey level v of the image we look up the fraction of pixels at or below v (its CDF value) and
    replace v by the reference grey level with the same CDF value. This is a monotone look-up table per channel,
    so the order of brightness is kept; only the overall exposure/contrast/colour balance changes."""
    x = image[..., None] if image.ndim == 2 else image
    if ref_hist.shape[0] != x.shape[-1]:
        raise ValueError(f"reference has {ref_hist.shape[0]} channels, image has {x.shape[-1]}")
    out = np.empty_like(x)
    levels = np.arange(256, dtype=np.float64)
    for c in range(x.shape[-1]):
        src_cdf = np.cumsum(np.bincount(x[..., c].ravel(), minlength=256)[:256]) / x[..., c].size
        ref_cdf = np.cumsum(ref_hist[c])
        lut = np.interp(src_cdf, ref_cdf, levels)          # same CDF value -> reference grey level
        out[..., c] = np.clip(np.round(lut), 0, 255).astype(np.uint8)[x[..., c]]
    return out[..., 0] if image.ndim == 2 else out
