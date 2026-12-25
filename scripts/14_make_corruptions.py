"""Step 14: controlled lighting-corruption suite on MVTec AD test images (our own derived data).

Why: on real datasets we never know the true lighting or which pixels clipping destroyed. Here we
apply KNOWN lighting changes to clean MVTec AD test images, so (a) the clipped pixels are known
exactly (ground truth for the "cannot inspect" verdict) and (b) each lighting type is isolated.

Fixed a priori (2026-12-04), before any result on this suite:
  categories : bottle, cable, hazelnut, metal_nut, screw (objects), carpet, tile (textures)
  conditions : under       gain 0.5
               over        gain 1.6                       (clips highlights)
               gamma       x -> x ** 1.6                  (darkens mid-tones)
               gradient    multiplicative field 1 + 0.5 * q(u, v), q a fixed-seed quadratic in [-1, 1]
               glare       additive Gaussian spot, amplitude 160, sigma 15% of the image, random centre (clips)
               directional Lambert relighting from monocular depth (src/verify/relight.py), relief 0.3,
                           elevation 45, random azimuth.  CIRCULAR for method 3 (same physics): never
                           used as evidence for method 3, reported separately.
  Training images are NOT corrupted (unsupervised setting: train on clean normal images).
Clip ground truth: pixels that are clipped (any channel <= 5 or >= 250) after corruption but not before.

Writes data/mvtec_ad_corrupt/<condition>/<cat>/test/<defect>/<stem>.png, .../clip/<...>.png and
results/manifest_mvtec_ad_corrupt.csv (paths relative to data/; pass data/ as data_root).
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.io import load_image  # noqa: E402
from src.run_utils import PROJECT_ROOT  # noqa: E402
from src.verify.clipping import clipping_mask  # noqa: E402
from src.verify.relight import light_dir, normals_from_depth, shading  # noqa: E402

CATS = ["bottle", "cable", "hazelnut", "metal_nut", "screw", "carpet", "tile"]
CONDS = ["under", "over", "gamma", "gradient", "glare", "directional"]
DATA = PROJECT_ROOT / "data"
OUT = DATA / "mvtec_ad_corrupt"


def quad_field(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    v, u = np.mgrid[-1:1:complex(0, h), -1:1:complex(0, w)]
    a = rng.normal(0, 1, 5)
    q = a[0] * u + a[1] * v + a[2] * u * u + a[3] * u * v + a[4] * v * v
    q -= q.mean()
    return q / (np.abs(q).max() + 1e-9)


def corrupt(img: np.ndarray, cond: str, rng: np.random.Generator, depth: np.ndarray | None) -> np.ndarray:
    x = img.astype(np.float32)
    ch = (lambda f: f) if x.ndim == 2 else (lambda f: f[..., None])
    h, w = img.shape[:2]
    if cond == "under":
        x = x * 0.5
    elif cond == "over":
        x = x * 1.6
    elif cond == "gamma":
        x = 255 * (x / 255) ** 1.6
    elif cond == "gradient":
        x = x * ch(1 + 0.5 * quad_field(h, w, rng))
    elif cond == "glare":
        cy, cx, s = rng.uniform(0.2, 0.8) * h, rng.uniform(0.2, 0.8) * w, 0.15 * min(h, w)
        yy, xx = np.mgrid[0:h, 0:w]
        x = x + ch(160 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * s * s)))
    elif cond == "directional":
        n = normals_from_depth(cv2.resize(depth, (w, h)), 0.3)
        amb = 0.3
        ratio = shading(n, light_dir(45, rng.uniform(0, 360)), amb) / np.maximum(
            shading(n, np.array([0, 0, 1], np.float32), amb), 0.4)
        x = x * ch(ratio)
    return np.clip(x, 0, 255).astype(np.uint8)


def main() -> None:
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    proc = AutoImageProcessor.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf")
    model = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf").eval().cuda().half()
    m = pd.read_csv(PROJECT_ROOT / "results" / "manifest_mvtec_ad.csv", keep_default_na=False)
    m = m[m["category"].isin(CATS)]
    rows = []
    for _, r in m.iterrows():
        base = {**r.to_dict(), "image_path": "mvtec_ad/" + r["image_path"],
                "mask_path": ("mvtec_ad/" + r["mask_path"]) if r["mask_path"] else "", "clip_path": ""}
        rows.append(base)                                  # clean train + clean test ("regular")
        if r["split"] != "test_public":
            continue
        img = load_image(DATA / base["image_path"])
        rgb = np.stack([img] * 3, -1) if img.ndim == 2 else img
        with torch.no_grad():
            depth = model(pixel_values=proc(images=rgb, return_tensors="pt")["pixel_values"].cuda().half()
                          ).predicted_depth[0].float().cpu().numpy()
        before = clipping_mask(img, 5, 250)
        for ci, cond in enumerate(CONDS):
            rng = np.random.default_rng([int(r["scene_id"]), ci])          # deterministic per image & condition
            out = corrupt(img, cond, rng, depth)
            rel = Path(cond) / r["image_path"]
            p = OUT / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(p), out if out.ndim == 2 else cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
            new_clip = clipping_mask(out, 5, 250) & ~before
            cp = OUT / "clip" / rel
            cp.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(cp), new_clip.astype(np.uint8) * 255)
            rows.append({**base, "lighting": cond if cond != "directional" else "circular_directional",
                         "image_path": "mvtec_ad_corrupt/" + rel.as_posix(),
                         "clip_path": "mvtec_ad_corrupt/clip/" + rel.as_posix()})
    df = pd.DataFrame(rows)
    # 'shift' prefix -> pooled in shift_all by the evaluation (directional kept OUT of the pool: circular)
    df["lighting"] = df["lighting"].replace({c: "shift_" + c for c in ["under", "over", "gamma", "gradient", "glare"]})
    df.to_csv(PROJECT_ROOT / "results" / "manifest_mvtec_ad_corrupt.csv", index=False)
    print(df.groupby(["category", "split", "lighting"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
