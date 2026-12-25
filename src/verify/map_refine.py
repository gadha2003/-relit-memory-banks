"""Post-processing of finished anomaly maps, aimed at SegF1 (step 20). No learning, all constants fixed a priori.

Why each piece exists:
* per_image_normalise: under shifted light the whole map of an image can sit higher or lower than under
  training light (the background "floor" moves). Subtracting the image's own median score removes that floor,
  so one global threshold fits all lightings better. Most of an image is normal, so its median is a normal level.
* guided_filter: maps have one score per ViT patch (about 22 original pixels), so defect borders are blurry and
  SegF1 pays for every wrong border pixel. The guided filter (He et al., ECCV 2010 / TPAMI 2013) lets the map
  follow the edges of the photo. Radius and eps are textbook values, not tuned.
* lighting_descriptor / lighting_distance: a cheap measure of "how different is this image's lighting from the
  training images". Used by the lighting switch: training-like light -> B2 map, changed light -> our map.
  The descriptor is the low-frequency log-luminance pattern with its mean removed, so a pure exposure change
  (whole image brighter/darker, which B2 already handles) gives distance about 0, while extra lights (shift_*),
  which add local highlights and shadows, give a large distance.
"""
from __future__ import annotations

import cv2
import numpy as np

GF_RADIUS = 4          # pixels at map resolution (1/4 of the image); a ViT patch is about 5.6 map pixels
GF_EPS = 1e-2          # on a guide scaled to [0, 1]; standard value for edge-preserving smoothing
DESC_SIZE = 32         # descriptor grid (32 x 32 cells)


def per_image_normalise(amap: np.ndarray) -> np.ndarray:
    """Subtract the image's own median anomaly score (its normal 'floor')."""
    return amap - np.median(amap)


def _box(x: np.ndarray, r: int) -> np.ndarray:
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def guided_filter(amap: np.ndarray, image: np.ndarray, r: int = GF_RADIUS, eps: float = GF_EPS) -> np.ndarray:
    """Edge-aware smoothing of `amap` guided by the (grey) photo, resized to the map's resolution."""
    grey = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    g = cv2.resize(grey, (amap.shape[1], amap.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    p = amap.astype(np.float32)
    mean_g, mean_p = _box(g, r), _box(p, r)
    cov_gp = _box(g * p, r) - mean_g * mean_p
    var_g = _box(g * g, r) - mean_g * mean_g
    a = cov_gp / (var_g + eps)
    b = mean_p - a * mean_g
    return _box(a, r) * g + _box(b, r)


def lighting_descriptor(image: np.ndarray) -> np.ndarray:
    """Low-frequency log-luminance pattern with its mean removed (exposure-invariant), DESC_SIZE x DESC_SIZE."""
    grey = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(grey, (DESC_SIZE, DESC_SIZE), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = np.log1p(small)
    return d - d.mean()


def lighting_distance(desc: np.ndarray, reference: np.ndarray) -> float:
    """Mean absolute difference between an image's descriptor and the training reference (median descriptor)."""
    return float(np.abs(desc - reference).mean())
