"""Step 3: lighting overview figures + descriptive checks on test_public (alignment, mask IoU, global fit).

Usage:  python scripts/03_lighting_overview.py [--config configs/03_lighting_overview.yaml]
DESCRIPTIVE ONLY - see the warning in configs/03_lighting_overview.yaml.
"""
from __future__ import annotations

import argparse
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from tqdm import tqdm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.io import load_image, load_mask  # noqa: E402
from src.data.lighting_analysis import downscale, estimate_shift, global_affine_fit, mask_iou  # noqa: E402
from src.run_utils import PROJECT_ROOT, get_data_root, load_config, make_run_dir, save_json  # noqa: E402
from src.verify.clipping import clipping_mask  # noqa: E402

LIGHTING_ORDER = ["regular", "underexposed", "overexposed", "shift_1", "shift_2", "shift_3", "shift_4"]


def analyse_scene(group: list[dict], root: Path, cfg: dict) -> list[dict]:
    """Compare every lighting of one scene against its regular-lighting image."""
    f = cfg["downscale"]
    by_light = {r["lighting"]: r for r in group}
    ref_row = by_light["regular"]
    ref_full = load_image(root / ref_row["image_path"])
    ref = downscale(ref_full, f)
    ref_mask = load_mask(root / ref_row["mask_path"]) if ref_row["mask_path"] else None
    rows = []
    for light, r in by_light.items():
        if light == "regular":
            continue
        mov = downscale(load_image(root / r["image_path"]), f)
        dx, dy, conf = estimate_shift(ref, mov)
        # Exclude pixels that are clipped in EITHER image: their true value is unknown.
        valid = ~(clipping_mask(ref, cfg["clip_low"], cfg["clip_high"])
                  | clipping_mask(mov, cfg["clip_low"], cfg["clip_high"]))
        fit = global_affine_fit(ref, mov, valid)
        out = {
            "category": r["category"], "label": r["label"], "scene_id": r["scene_id"], "lighting": light,
            "shift_dx_px": dx * f, "shift_dy_px": dy * f, "shift_conf": conf,
            "global_r2": fit["r2"], "valid_frac": float(valid.mean()),
            "mean_gain": float(np.mean(fit["gains"])) if fit["gains"] else np.nan,
            "mean_offset": float(np.mean(fit["offsets"])) if fit["offsets"] else np.nan,
        }
        if ref_mask is not None:
            out["mask_iou_vs_regular"] = mask_iou(ref_mask, load_mask(root / r["mask_path"]))
        rows.append(out)
    return rows


def overview_figure(manifest: pd.DataFrame, root: Path, cfg: dict, path: Path) -> None:
    """Grid: one row per category, one column per lighting, same scene in every column."""
    tp = manifest[(manifest["split"] == "test_public") & (manifest["label"] == cfg["figure_scene_label"])
                  & (manifest["scene_id"] == cfg["figure_scene_id"])]
    cats = sorted(tp["category"].unique())
    fig, axes = plt.subplots(len(cats), len(LIGHTING_ORDER), figsize=(2.2 * len(LIGHTING_ORDER), 1.9 * len(cats)))
    for i, cat in enumerate(cats):
        rows = tp[tp["category"] == cat].set_index("lighting")
        for j, light in enumerate(LIGHTING_ORDER):
            ax = axes[i, j]
            ax.set_xticks([]), ax.set_yticks([])
            if light in rows.index:
                img = downscale(load_image(root / rows.loc[light, "image_path"]), 8)
                ax.imshow(img, cmap="gray" if img.ndim == 2 else None, vmin=0, vmax=255)
            else:
                ax.axis("off")
            if i == 0:
                ax.set_title(light, fontsize=9)
            if j == 0:
                ax.set_ylabel(cat, fontsize=9)
    fig.suptitle(f"MVTec AD 2 test_public, {cfg['figure_scene_label']} scene {cfg['figure_scene_id']:03d}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/03_lighting_overview.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    root = get_data_root(cfg.get("data_root"))
    run_dir, log = make_run_dir(cfg["name"], {**cfg, "resolved_data_root": str(root)})

    manifest = pd.read_csv(PROJECT_ROOT / cfg["manifest"], keep_default_na=False)
    overview_figure(manifest, root, cfg, run_dir / "lighting_overview.png")
    log.info("saved lighting_overview.png")

    tp = manifest[manifest["split"] == "test_public"]
    groups = [g.to_dict("records") for _, g in tp.groupby(["category", "label", "scene_id"])]
    with Pool(cfg["workers"]) as pool:
        nested = list(tqdm(pool.imap(partial(analyse_scene, root=root, cfg=cfg), groups), total=len(groups)))
    per_pair = pd.DataFrame([r for rows in nested for r in rows])
    per_pair["shift_abs_px"] = np.hypot(per_pair["shift_dx_px"], per_pair["shift_dy_px"])
    per_pair.to_csv(run_dir / "per_pair.csv", index=False)

    agg = {"shift_abs_px": ["median", "max"], "global_r2": "median", "mean_gain": "median",
           "mean_offset": "median", "valid_frac": "median"}
    summary = per_pair.groupby(["category", "lighting"]).agg(agg)
    summary.columns = ["_".join(c) for c in summary.columns]
    if "mask_iou_vs_regular" in per_pair:
        summary["mask_iou_median"] = per_pair.groupby(["category", "lighting"])["mask_iou_vs_regular"].median()
    summary = summary.round(3)
    summary.to_csv(run_dir / "per_condition.csv")
    log.info("\n%s", summary.to_string())

    save_json({
        "n_pairs": len(per_pair),
        "median_shift_px": float(per_pair["shift_abs_px"].median()),
        "share_pairs_shift_over_2px": float((per_pair["shift_abs_px"] > 2).mean()),
        "median_global_r2_by_lighting": per_pair.groupby("lighting")["global_r2"].median().round(3).to_dict(),
        "median_mask_iou_by_lighting": per_pair.groupby("lighting")["mask_iou_vs_regular"].median().round(3).to_dict()
        if "mask_iou_vs_regular" in per_pair else {},
    }, run_dir / "metrics.json")


if __name__ == "__main__":
    main()
