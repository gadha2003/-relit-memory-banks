"""Synthetic lighting changes and synthetic defects, applied to NORMAL validation images.

Why: project plan rule 1 forbids tuning anything on test_public. The lighting
check's thresholds are therefore tuned on validation images that we relight
and damage ourselves, where we KNOW what is lighting and what is a defect.

The lighting family is fixed in advance, from physics, not from test images:
  * exposure:   one global gain, log-uniform in [0.6, 1.6];
  * tint:       small per-channel gain differences (colour images only), std 5%;
  * gradient:   a smooth multiplicative field 1 + a * q(x, y), q a random
                quadratic scaled to [-1, 1], a in [0, 0.3];
  * spotlight:  with probability 0.5, an additive Gaussian light blob,
                amplitude 20-120 grey levels, width 10-40% of the image;
  * gamma:      with probability 0.3, gamma in [0.8, 1.25].
The result is clipped to 0..255, so strong light creates REAL clipping.

Synthetic defects (applied before the lighting, because the defect is on the part):
  * cut-paste: a patch from elsewhere in the same image, pasted at a new spot;
  * scratch:   a thin dark or bright line;
  * stain:     a soft-edged darker or brighter ellipse.
These are rough stand-ins for real defects; they only serve to check that the
lighting check does not "explain away" local changes.
"""
from __future__ import annotations

import cv2
import numpy as np


def _quadratic_field(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    v, u = np.mgrid[-1:1:complex(0, h), -1:1:complex(0, w)]
    a = rng.normal(0, 1, 6)
    q = a[0] * u + a[1] * v + a[2] * u * u + a[3] * u * v + a[4] * v * v
    q -= q.mean()
    return q / (np.abs(q).max() + 1e-9)


def random_lighting(image: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    """Relight an 8-bit image. Returns (uint8 image, parameters)."""
    h, w = image.shape[:2]
    x = image.astype(np.float32)
    grey = x.ndim == 2
    if grey:
        x = x[..., None]
    p: dict = {"gain": float(np.exp(rng.uniform(np.log(0.6), np.log(1.6))))}
    tint = np.ones(x.shape[2]) if grey else np.exp(rng.normal(0, 0.05, 3))
    p["tint"] = tint.round(3).tolist()
    p["gradient"] = float(rng.uniform(0, 0.3))
    field = 1 + p["gradient"] * _quadratic_field(h, w, rng)
    x = x * (p["gain"] * tint)[None, None, :] * field[..., None]
    if rng.random() < 0.5:
        amp, sig = rng.uniform(20, 120), rng.uniform(0.1, 0.4) * min(h, w)
        cy, cx = rng.uniform(0, h), rng.uniform(0, w)
        yy, xx = np.mgrid[0:h, 0:w]
        x = x + (amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sig ** 2)))[..., None]
        p["spot"] = {"amp": round(float(amp), 1), "sigma": round(float(sig), 1)}
    if rng.random() < 0.3:
        p["gamma"] = float(rng.uniform(0.8, 1.25))
        x = 255.0 * np.clip(x / 255.0, 0, 1) ** p["gamma"]
    out = np.clip(x, 0, 255).astype(np.uint8)
    return (out[..., 0] if grey else out), p


def random_defect(image: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, str]:
    """Add one synthetic defect. Returns (uint8 image, bool mask, kind)."""
    h, w = image.shape[:2]
    out = image.copy()
    mask = np.zeros((h, w), np.uint8)
    kind = rng.choice(["cutpaste", "scratch", "stain"])
    m = min(h, w)
    if kind == "cutpaste":
        ph, pw = (rng.uniform(0.03, 0.08, 2) * m).astype(int) + 4
        y0, x0 = rng.integers(0, h - ph), rng.integers(0, w - pw)
        y1, x1 = rng.integers(0, h - ph), rng.integers(0, w - pw)
        patch = np.rot90(image[y0:y0 + ph, x0:x0 + pw], k=int(rng.integers(1, 4)))
        ph2, pw2 = patch.shape[:2]
        y1, x1 = min(y1, h - ph2), min(x1, w - pw2)
        out[y1:y1 + ph2, x1:x1 + pw2] = patch
        mask[y1:y1 + ph2, x1:x1 + pw2] = 1
    elif kind == "scratch":
        length = rng.uniform(0.05, 0.2) * m
        ang = rng.uniform(0, np.pi)
        cy, cx = rng.uniform(0.1, 0.9) * h, rng.uniform(0.1, 0.9) * w
        p0 = (int(cx - length / 2 * np.cos(ang)), int(cy - length / 2 * np.sin(ang)))
        p1 = (int(cx + length / 2 * np.cos(ang)), int(cy + length / 2 * np.sin(ang)))
        cv2.line(mask, p0, p1, 1, thickness=int(rng.integers(3, 9)))
    else:
        ax = (int(rng.uniform(0.01, 0.04) * m) + 3, int(rng.uniform(0.01, 0.04) * m) + 3)
        center = (int(rng.uniform(0.1, 0.9) * w), int(rng.uniform(0.1, 0.9) * h))
        cv2.ellipse(mask, center, ax, float(rng.uniform(0, 180)), 0, 360, 1, -1)
    if kind in ("scratch", "stain"):
        delta = rng.choice([-1, 1]) * rng.uniform(40, 90)
        soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.5)
        x = out.astype(np.float32)
        x = x + delta * (soft[..., None] if x.ndim == 3 else soft)
        out = np.clip(x, 0, 255).astype(np.uint8)
    return out, mask.astype(bool), str(kind)
