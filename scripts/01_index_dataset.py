"""Step 1: index MVTec AD 2 into results/manifest.csv and check the dataset layout.

Usage:  python scripts/01_index_dataset.py [--config configs/01_index_dataset.yaml]
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.manifest import build_manifest, check_manifest  # noqa: E402
from src.run_utils import PROJECT_ROOT, get_data_root, load_config, make_run_dir, save_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/01_index_dataset.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    root = get_data_root(cfg.get("data_root"))
    run_dir, log = make_run_dir(cfg["name"], {**cfg, "resolved_data_root": str(root)})

    df = build_manifest(root)
    problems = check_manifest(df, root)
    for p in problems:
        log.warning("CHECK FAILED: %s", p)
    log.info("indexed %d images, %d problems", len(df), len(problems))

    df.to_csv(run_dir / "manifest.csv", index=False)
    # Stable copy that later scripts read by default.
    shutil.copy(run_dir / "manifest.csv", PROJECT_ROOT / "results" / "manifest.csv")

    counts = df.pivot_table(index=["category", "split", "label"], columns="lighting",
                            values="image_path", aggfunc="count", fill_value=0)
    counts.to_csv(run_dir / "counts_per_condition.csv")
    sizes = df.groupby("category")[["width", "height", "channels"]].first()
    sizes.to_csv(run_dir / "image_sizes.csv")
    log.info("\n%s", counts.to_string())
    log.info("\n%s", sizes.to_string())

    save_json({
        "n_images": len(df),
        "n_per_split": df["split"].value_counts().to_dict(),
        "n_test_public_bad": int(((df["split"] == "test_public") & (df["label"] == "bad")).sum()),
        "grey_categories": sorted(df.loc[df["channels"] == 1, "category"].unique()),
        "problems": problems,
    }, run_dir / "metrics.json")


if __name__ == "__main__":
    main()
