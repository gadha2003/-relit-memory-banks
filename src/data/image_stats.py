"""Per-image brightness and clipping statistics (descriptive, for the paper's data analysis).

Why: the paper needs to show (a) how strongly each lighting condition changes
the images and (b) how many pixels are clipped, because clipped pixels are
exactly where any lighting correction (ours included) must give up. We also
measure how much of each ground-truth defect lies in clipped pixels: this is
the upper bound on what "cannot inspect" can cost us in recall.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.data.io import load_image, load_mask
from src.verify.clipping import clipping_masks


def image_stats(image_path: Path, mask_path: Path | None, thresholds: dict[str, dict]) -> dict:
    """Compute statistics for one image.

    thresholds: e.g. {"exact": {"low": 0, "high": 255}, "near": {"low": 5, "high": 250}}
    Returns a flat dict (one row of the per-image CSV).
    """
    img = load_image(image_path)
    grey = img if img.ndim == 2 else img.mean(axis=2)
    out = {
        "min_value": int(img.min()), "max_value": int(img.max()),
        "mean": float(grey.mean()),
        "p01": float(np.percentile(grey, 1)), "p50": float(np.percentile(grey, 50)),
        "p99": float(np.percentile(grey, 99)),
    }
    defect = load_mask(mask_path) if mask_path else None
    if defect is not None:
        out["defect_pixels"] = int(defect.sum())
    for name, t in thresholds.items():
        low_m, high_m = clipping_masks(img, low=t["low"], high=t["high"])
        out[f"frac_low_{name}"] = float(low_m.mean())
        out[f"frac_high_{name}"] = float(high_m.mean())
        out[f"frac_clipped_{name}"] = float((low_m | high_m).mean())
        if defect is not None and defect.any():
            # Share of ground-truth defect pixels that are clipped.
            out[f"defect_frac_clipped_{name}"] = float((low_m | high_m)[defect].mean())
    return out
