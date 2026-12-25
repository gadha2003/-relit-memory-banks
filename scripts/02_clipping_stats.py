"""Step 2: clipped-pixel and brightness statistics per category / split / lighting.

Usage:  python scripts/02_clipping_stats.py [--config configs/02_clipping_stats.yaml] [--limit N]
--limit N processes only the first N images per category and split (smoke test).
"""
from __future__ import annotations

import argparse
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.image_stats import image_stats  # noqa: E402
from src.run_utils import PROJECT_ROOT, get_data_root, load_config, make_run_dir, save_json  # noqa: E402


def _worker(row: dict, root: Path, thresholds: dict) -> dict:
    mask = root / row["mask_path"] if row["mask_path"] else None
    return {**row, **image_stats(root / row["image_path"], mask, thresholds)}


def summarise(per_image: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    """Average the per-image numbers per (category, split, label, lighting)."""
    agg = {"image_path": "count", "mean": "mean", "p01": "mean", "p99": "mean"}
    for name in thresholds:
        agg[f"frac_low_{name}"] = "mean"
        agg[f"frac_high_{name}"] = "mean"
        agg[f"frac_clipped_{name}"] = "mean"
        if f"defect_frac_clipped_{name}" in per_image:
            agg[f"defect_frac_clipped_{name}"] = "mean"
    g = per_image.groupby(["category", "split", "label", "lighting"])
    out = g.agg(agg).rename(columns={"image_path": "n_images", "mean": "mean_brightness"})
    # Share of images where more than 1% of the pixels are clipped (any definition = "near").
    out["share_images_over_1pct_clipped_near"] = g["frac_clipped_near"].apply(lambda s: (s > 0.01).mean())
    out["share_images_max_255"] = g["max_value"].apply(lambda s: (s == 255).mean())
    return out.reset_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/02_clipping_stats.yaml")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    root = get_data_root(cfg.get("data_root"))
    name = cfg["name"] + ("_smoke" if args.limit else "")
    run_dir, log = make_run_dir(name, {**cfg, "limit": args.limit, "resolved_data_root": str(root)})

    manifest = pd.read_csv(PROJECT_ROOT / cfg["manifest"], keep_default_na=False)
    manifest = manifest[manifest["split"].isin(cfg["splits"])]
    if args.limit:
        manifest = manifest.groupby(["category", "split"]).head(args.limit)
    rows = manifest.to_dict("records")
    log.info("processing %d images with %d workers", len(rows), cfg["workers"])

    work = partial(_worker, root=root, thresholds=cfg["thresholds"])
    with Pool(cfg["workers"]) as pool:
        results = list(tqdm(pool.imap(work, rows, chunksize=4), total=len(rows)))

    per_image = pd.DataFrame(results)
    per_image.to_csv(run_dir / "per_image.csv", index=False)
    summary = summarise(per_image, cfg["thresholds"])
    summary.to_csv(run_dir / "per_condition.csv", index=False)

    # Headline table for the log: test_public, near-clipping, per category x lighting.
    tp = summary[summary["split"] == "test_public"]
    table = tp.groupby(["category", "lighting"])["frac_clipped_near"].mean().unstack() * 100
    table.round(2).to_csv(run_dir / "test_public_pct_clipped_near.csv")
    log.info("test_public, %% pixels clipped (near: <=5 or >=250):\n%s", table.round(2).to_string())
    if "defect_frac_clipped_near" in tp:
        dtab = tp[tp["label"] == "bad"].set_index(["category", "lighting"])["defect_frac_clipped_near"].unstack() * 100
        dtab.round(2).to_csv(run_dir / "test_public_pct_defect_pixels_clipped_near.csv")
        log.info("test_public bad, %% of defect pixels clipped (near):\n%s", dtab.round(2).to_string())

    save_json({
        "n_images": len(per_image),
        "mean_pct_clipped_near_by_split": (per_image.groupby("split")["frac_clipped_near"].mean() * 100).round(3).to_dict(),
        "mean_pct_clipped_near_test_public_by_lighting":
            (per_image[per_image["split"] == "test_public"].groupby("lighting")["frac_clipped_near"].mean() * 100).round(3).to_dict(),
    }, run_dir / "metrics.json")


if __name__ == "__main__":
    main()
