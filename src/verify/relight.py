"""Method 3: physically based relighting of NORMAL training images, driven by surface orientation.

Why (evidence: results/20261204-1033_lighting_overview, docs/method_notes.md): the MVTec AD 2
shift_* conditions change the light DIRECTION. A global gain/offset explains only R^2 0.62-0.90 of
them (vs >= 0.99 for over/underexposure), and the pictures show shadows and highlights moving
with each part's shape. A smooth image-wide field cannot model that; shading that depends on
the surface normal can. So we relight the training images with new light directions and put the
relit copies into the memory bank: the detector then "has seen" each normal part under other lights.

Model (Lambert + ambient, per pixel with unit normal n):
    observed  x       = albedo * (a + (1 - a) * max(0, n . l_ref))      l_ref = (0, 0, 1): regular light
                                                                     assumed roughly frontal
    relit     x'      = gain * albedo * (a' + (1 - a') * max(0, n . l_new))  [+ optional highlight]
so x' = x * gain * S_new / S_ref, with S_ref clamped from below so dark-facing pixels are not
amplified without limit.

Normals come from a monocular depth estimate (Depth Anything V2-Small), treated as a height map z:
n ~ (-k dz/dx, -k dz/dy, 1), k = relief scale (unknown -> sampled). Image axes: x right, y down. Cast shadows are NOT modelled (a known limitation).

All ranges are fixed a priori from physics/geometry, never from test images.
"""
from __future__ import annotations

import cv2
import numpy as np


def normals_from_depth(depth: np.ndarray, relief: float) -> np.ndarray:
    """depth: HxW relative depth-like map (LARGER = CLOSER to the camera, as Depth Anything outputs),
    normalised here to [0, 1]. relief: how strongly depth differences tilt the normals.
    Returns HxWx3 unit normals pointing towards the camera (z > 0)."""
    d = depth.astype(np.float32)
    d = (d - d.min()) / max(1e-6, float(d.max() - d.min()))
    d = cv2.GaussianBlur(d, (0, 0), 1.5)
    gy, gx = np.gradient(d * relief * max(d.shape))           # relief 1 = full depth range per image width
    n = np.stack([-gx, -gy, np.ones_like(d)], -1)             # surface z = d(x, y): normal (-dz/dx, -dz/dy, 1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def light_dir(elevation_deg: float, azimuth_deg: float) -> np.ndarray:
    """Unit vector towards the light. elevation 90 = from the camera direction."""
    e, a = np.deg2rad(elevation_deg), np.deg2rad(azimuth_deg)
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], np.float32)


def shading(normals: np.ndarray, l: np.ndarray, ambient: float) -> np.ndarray:
    return ambient + (1 - ambient) * np.clip(normals @ l, 0, None)


def relight_from_depth(image: np.ndarray, depth: np.ndarray, rng: np.random.Generator, cfg: dict | None = None
                       ) -> tuple[np.ndarray, dict]:
    """Sample a relief scale (log-uniform in cfg['relief']), build normals from a (low-res) depth map at
    the image's size, and relight. Returns (uint8 image, params)."""
    lo, hi = (cfg or {}).get("relief", (0.05, 0.5))
    relief = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    h, w = image.shape[:2]
    d = cv2.resize(depth.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    out, p = random_relight(image, normals_from_depth(d, relief), rng, cfg)
    return out, {**p, "relief": relief}


def random_relight(image: np.ndarray, normals: np.ndarray, rng: np.random.Generator, cfg: dict | None = None
                   ) -> tuple[np.ndarray, dict]:
    """Relight an 8-bit image (grey HxW or RGB HxWx3) under a random new light. Returns (uint8, params).
    normals must have the image's height and width."""
    c = {"elevation": (30, 75), "ambient": (0.2, 0.5), "gain": (0.6, 1.25), "ref_floor": 0.4, "relief": (0.05, 0.5),
         "highlight_p": 0.3, "highlight_strength": (20, 80), "shininess": (10, 60), **(cfg or {})}
    # azimuth range: (0, 360) by default; lighting-matched retrieval passes one 45-degree sector per copy
    p = {"elevation": float(rng.uniform(*c["elevation"])), "azimuth": float(rng.uniform(*c.get("azimuth", (0, 360)))),
         "ambient": float(rng.uniform(*c["ambient"])), "gain": float(rng.uniform(*c["gain"]))}
    l = light_dir(p["elevation"], p["azimuth"])
    s_ref = np.maximum(shading(normals, np.array([0, 0, 1], np.float32), p["ambient"]), c["ref_floor"])
    s_new = shading(normals, l, p["ambient"])
    ratio = p["gain"] * s_new / s_ref
    x = image.astype(np.float32)
    x = x * (ratio if x.ndim == 2 else ratio[..., None])
    if rng.random() < c["highlight_p"]:                          # Blinn-Phong highlight (shiny plastic/metal)
        h = l + np.array([0, 0, 1], np.float32)
        h /= np.linalg.norm(h)
        p["shininess"] = float(rng.uniform(*c["shininess"]))
        p["highlight"] = float(rng.uniform(*c["highlight_strength"]))
        spec = p["highlight"] * np.clip(normals @ h, 0, None) ** p["shininess"]
        x = x + (spec if x.ndim == 2 else spec[..., None])
    return np.clip(x, 0, 255).astype(np.uint8), p
