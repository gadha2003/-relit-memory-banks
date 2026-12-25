"""Turn an anomaly map into a binary defect mask (SuperADD post-processing, from their code).

Why: SegF1 needs a binary mask. Thresholding alone gives fragmented, noisy
blobs. SuperADD therefore:
  1. thresholds the map;
  2. applies a morphological CLOSING with thin line-shaped elements in 16
     directions (radius 26 px at 1/4 resolution) and takes the pixelwise max.
     This joins pieces of elongated defects (scratches, cracks) without
     blowing up round blobs;
  3. keeps the closed result only where the score is at least 0.8 x threshold,
     so closing cannot invent defects in clearly normal areas;
  4. fills holes inside regions;
  5. erodes with a 3x3 ellipse to remove 1-pixel fringes.
"""
from __future__ import annotations

import cv2
import numpy as np


def _line_kernel(radius: int, angle_deg: float, thickness: int) -> np.ndarray:
    size = 2 * radius + 1
    k = np.zeros((size, size), np.uint8)
    dx = radius * np.cos(np.deg2rad(angle_deg))
    dy = radius * np.sin(np.deg2rad(angle_deg))
    p0 = (int(round(radius - dx)), int(round(radius - dy)))
    p1 = (int(round(radius + dx)), int(round(radius + dy)))
    cv2.line(k, p0, p1, 1, thickness=thickness)
    return k


def multi_oriented_closing(mask: np.ndarray, radius: int, angles: int, thickness: int = 2) -> np.ndarray:
    """Pixelwise max of closings with line kernels at `angles` orientations over 180 degrees."""
    pad = radius + 1
    m = cv2.copyMakeBorder(mask.astype(np.uint8), pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    out = np.zeros_like(m)
    for i in range(angles):
        k = _line_kernel(radius, 180.0 * i / angles, thickness)
        out = np.maximum(out, cv2.morphologyEx(m, cv2.MORPH_CLOSE, k))
    return out[pad:-pad, pad:-pad].astype(bool)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(out, contours, -1, 1, thickness=cv2.FILLED)
    return out.astype(bool)


def binarize(anomaly_map: np.ndarray, threshold: float, closing_radius: int = 26, closing_angles: int = 16,
             lower_factor: float = 0.8, erosion: int = 1) -> np.ndarray:
    """Full SuperADD binarisation of one anomaly map (at evaluation resolution)."""
    mask = anomaly_map > threshold
    if closing_radius > 0 and mask.any():
        mask = multi_oriented_closing(mask, closing_radius, closing_angles)
        mask &= anomaly_map > lower_factor * threshold
        mask = fill_holes(mask)
    if erosion > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erosion + 1, 2 * erosion + 1))
        mask = cv2.erode(mask.astype(np.uint8), k).astype(bool)
    return mask
