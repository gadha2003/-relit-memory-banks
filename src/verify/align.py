"""Crop extraction and alignment of reference patches (ZNCC search).

Why: the nearest normal patch is found on a coarse token grid (about 11 px at
verify resolution), often from a different physical object. Before comparing
brightness pixel by pixel, we shift the reference crop by up to +-`radius`
pixels to where it matches the test crop best.

The match score is ZNCC (zero-mean normalised cross-correlation) on the grey
image: it ignores brightness and contrast, so a lighting change does not
disturb the alignment. 1 = identical pattern, 0 = unrelated.
Everything is vectorised over N patches at once (numpy), with a loop only over
the (2r+1)^2 candidate shifts.
"""
from __future__ import annotations

import numpy as np


def extract_crops(image: np.ndarray, centers: np.ndarray, size: int) -> np.ndarray:
    """Square crops of `size` px centred at `centers` (N x 2, y/x). image HxWxC -> N x size x size x C.

    Border handling: the image is reflect-padded, so crops near the edge are still full size.
    """
    pad = size // 2 + 1
    padded = np.pad(image, ((pad, pad), (pad, pad), (0, 0)), mode="reflect") if image.ndim == 3 else \
        np.pad(image, ((pad, pad), (pad, pad)), mode="reflect")
    cy = np.round(centers[:, 0]).astype(int) + pad - size // 2
    cx = np.round(centers[:, 1]).astype(int) + pad - size // 2
    cy = np.clip(cy, 0, padded.shape[0] - size)
    cx = np.clip(cx, 0, padded.shape[1] - size)
    offs = np.arange(size)
    yy = cy[:, None, None] + offs[None, :, None]
    xx = cx[:, None, None] + offs[None, None, :]
    return padded[yy, xx]


def _zncc(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """ZNCC between N pairs of equally sized grey crops (N x P). Returns N values in [-1, 1]."""
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    denom = np.sqrt((a * a).sum(1) * (b * b).sum(1)) + 1e-6
    return (a * b).sum(1) / denom


def align_references(test_crops: np.ndarray, ref_windows: np.ndarray, radius: int
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find, for each patch, the shift of the reference that best matches the test crop.

    test_crops:  N x s x s x C            (centred on the test token)
    ref_windows: N x (s+2r) x (s+2r) x C  (centred on the reference token, r px larger on each side)
    Returns (aligned reference crops N x s x s x C, best ZNCC N, best shift N x 2).
    """
    n, s = test_crops.shape[0], test_crops.shape[1]
    t = test_crops.mean(-1).reshape(n, -1)
    best = np.full(n, -np.inf)
    best_shift = np.zeros((n, 2), int)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            sub = ref_windows[:, radius + dy:radius + dy + s, radius + dx:radius + dx + s]
            z = _zncc(t, sub.mean(-1).reshape(n, -1))
            better = z > best
            best[better] = z[better]
            best_shift[better] = (dy, dx)
    rows = np.arange(n)[:, None, None]
    oy = (radius + best_shift[:, 0])[:, None, None] + np.arange(s)[None, :, None]
    ox = (radius + best_shift[:, 1])[:, None, None] + np.arange(s)[None, None, :]
    aligned = ref_windows[rows, oy, ox]
    return aligned, best, best_shift
