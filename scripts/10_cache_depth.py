"""Step 10: monocular depth for TRAINING images (method 3 needs surface normals to relight them).

Model: Depth Anything V2-Small (HF id depth-anything/Depth-Anything-V2-Small-hf, Apache-2.0, ~100 MB).
Output: results/cache/depth/<category>/<stem>.npy, float16, 1/4 of the original resolution
(the relighting is smooth at that scale; it is upsampled when used). Depth is relative ("larger = closer").
Only train images are processed: test images are never touched by this step.

Usage: python scripts/10_cache_depth.py [--categories ...]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.io import load_image  # noqa: E402
from src.run_utils import PROJECT_ROOT, cached_file, get_data_root  # noqa: E402

MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
ALL = ["can", "fabric", "fruit_jelly", "rice", "sheet_metal", "vial", "wallplugs", "walnuts"]


def depth_path(cat: str, image_path: str) -> Path:
    return cached_file(PROJECT_ROOT / "results" / "cache" / "depth" / cat, image_path)


@torch.no_grad()
def main() -> None:
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", nargs="+", default=ALL)
    ap.add_argument("--manifest", default="results/manifest.csv")
    ap.add_argument("--data-root", default=None, help="dataset folder (default: DATA_ROOT)")
    args = ap.parse_args()
    root = get_data_root(args.data_root)
    proc = AutoImageProcessor.from_pretrained(MODEL)
    model = AutoModelForDepthEstimation.from_pretrained(MODEL).eval().cuda().half()
    m = pd.read_csv(PROJECT_ROOT / args.manifest, keep_default_na=False)
    for cat in args.categories:
        t = time.time()
        rows = m[(m["category"] == cat) & (m["split"] == "train")]
        for _, r in rows.iterrows():
            out = depth_path(cat, r["image_path"])
            if out.exists():
                continue
            img = load_image(root / r["image_path"])
            rgb = np.stack([img] * 3, -1) if img.ndim == 2 else img
            inp = proc(images=rgb, return_tensors="pt")["pixel_values"].cuda().half()
            d = model(pixel_values=inp).predicted_depth[0].float().cpu().numpy()
            h, w = img.shape[:2]
            d = cv2.resize(d, (w // 4, h // 4), interpolation=cv2.INTER_CUBIC)
            out.parent.mkdir(parents=True, exist_ok=True)
            np.save(out, d.astype(np.float16))
        print(f"{cat}: {len(rows)} images, {time.time() - t:.0f}s, peak VRAM "
              f"{torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
