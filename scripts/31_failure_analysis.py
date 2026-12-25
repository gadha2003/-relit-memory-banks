"""Step 31: WHY a category loses SegF1 (DIAGNOSIS ONLY: it uses test labels, so nothing here may tune the method).

For each map (B2, relit bank, keep bank, 2-D control; raw and guided-filtered) of one category:
  1. score levels in units of the map's own threshold: normal pixels, defect pixels, share of defect pixels above it;
  2. SegF1 at the method's own threshold vs at the best possible threshold (needs labels). A large gap means the map
     separates defects well but the threshold is too high; equally low best values mean the map itself is the problem;
  3. the same per defect size (recall of defect pixels).
Plain thresholding at map resolution, without SuperADD post-processing, so values differ from the scored SegF1.
Also draws the photos, true masks and maps of a few defective images.
Usage: python scripts/31_failure_analysis.py --category fruit_jelly
"""
from __future__ import annotations

import argparse
import sys
from importlib import import_module
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.data.io import load_image, load_mask  # noqa: E402
from src.eval.evaluate import map_path  # noqa: E402
from src.eval.metrics import resize_to  # noqa: E402
from src.run_utils import PROJECT_ROOT, get_data_root, load_config, make_run_dir  # noqa: E402
from src.verify.map_refine import guided_filter  # noqa: E402

s22 = import_module("22_adaptive_verdicts")
RUNS = {"b2": "b2_vitl14", "relit": "b2_vitl14_relight_illumnorm", "keep": "b2_vitl14_relight_illumnorm_keep",
        "2d": "b2_vitl14_aug2d_illumnorm"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True)
    ap.add_argument("--figure-images", type=int, default=6)
    args = ap.parse_args()
    cat, root = args.category, get_data_root()
    out, log = make_run_dir(f"failure_analysis_{cat}", {"category": cat, "runs": RUNS, "note": "diagnosis only"})
    man = pd.read_csv(PROJECT_ROOT / "results/manifest.csv", keep_default_na=False)
    test = man[(man.category == cat) & (man.split == "test_public")].reset_index(drop=True)
    runs = {k: s22.run_for(n, cat) for k, n in RUNS.items()}
    cfg = load_config(runs["b2"] / "config.yaml")
    pct, factor = cfg["threshold_percentile"], cfg["threshold_factor"]

    maps, th, held_lv = {}, {}, {}
    hw = np.load(map_path(runs["b2"] / "maps", test.iloc[0])).shape

    def guide(p: str) -> np.ndarray:            # grey photo at map size: all the guided filter needs (saves RAM)
        im = load_image(root / p)
        im = im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        return cv2.resize(im, (hw[1], hw[0]), interpolation=cv2.INTER_AREA)
    guides = [guide(p) for p in test.image_path]
    for k, run in runs.items():
        idx = pd.read_csv(run / "heldout_maps" / cat / "index.csv")
        held = [np.load(run / "heldout_maps" / cat / f"{i}.npy").astype(np.float32) for i in idx["i"]]
        raw = [np.load(map_path(run / "maps", r)).astype(np.float32) for _, r in test.iterrows()]
        heldg = [guided_filter(m, guide(p)) for m, p in zip(held, idx["image_path"])]
        for name, h, t in ((k, held, raw), (k + "_gf", heldg, [guided_filter(m, i) for m, i in zip(raw, guides)])):
            th[name] = s22.p95(h, pct) * factor
            held_lv[name] = float(np.median(np.concatenate([m.ravel() for m in h])))
            maps[name] = t
    gts = [resize_to(load_mask(root / r.mask_path), hw, nearest=True).astype(bool) if r.mask_path
           else np.zeros(hw, bool) for _, r in test.iterrows()]

    rows, per_img = [], []
    y = np.concatenate([g.ravel() for g in gts])
    for name, ms in maps.items():
        x = np.concatenate([m.ravel() for m in ms]) / th[name]
        grid = np.linspace(0.2, 2.0, 91)
        hp, _ = np.histogram(x[y], np.append(grid, np.inf))
        hn, _ = np.histogram(x[~y], np.append(grid, np.inf))
        tp, fp = hp[::-1].cumsum()[::-1], hn[::-1].cumsum()[::-1]
        f1 = 2 * tp / (tp + fp + y.sum())
        own = int(np.argmin(np.abs(grid - 1)))
        rows.append({"map": name, "threshold": th[name], "normal median": np.median(x[~y]), "normal P99": np.percentile(x[~y], 99),
                     "defect median": np.median(x[y]), "defect P90": np.percentile(x[y], 90), "recall": tp[own] / y.sum(),
                     "F1 own": f1[own], "F1 best": f1.max(), "best threshold (x own)": grid[f1.argmax()],
                     "heldout median": held_lv[name] / th[name]})
        for i, (m, g) in enumerate(zip(ms, gts)):
            if g.any():
                per_img.append({"image": test.image_path[i], "lighting": test.lighting[i], "map": name, "gt_share": g.mean(),
                                "recall": (m[g] > th[name]).mean(), "defect_median": np.median(m[g]) / th[name]})
    d = pd.DataFrame(rows); d.to_csv(out / "levels.csv", index=False)
    pi = pd.DataFrame(per_img); pi.to_csv(out / "per_image.csv", index=False)
    log.info("\n%s", d.round(3).to_string(index=False))
    pi["size"] = pd.qcut(pi.gt_share, 3, labels=["small", "medium", "large"])
    log.info("\nrecall by defect size\n%s", pi.pivot_table(index="map", columns="size", values="recall", observed=True).round(3))
    w = pi[pi.lighting == "regular"].pivot(index="image", columns="map", values="recall")
    w.insert(0, "gt_share", pi.groupby("image").gt_share.first().reindex(w.index).to_numpy())
    log.info("\nregular light, recall per image\n%s", w.round(3).to_string())

    pick = test.index[(test.lighting == "regular") & (test.mask_path != "")]
    pick = pick[np.linspace(0, len(pick) - 1, min(args.figure_images, len(pick))).round().astype(int)]
    cols = ["b2", "relit", "relit_gf", "keep_gf"]
    fig, ax = plt.subplots(len(pick), 1 + len(cols), figsize=(3.6 * (1 + len(cols)), 2.7 * len(pick)), squeeze=False)
    for a, i in zip(ax, pick):
        photo = cv2.resize(load_image(root / test.image_path[i]), (hw[1], hw[0]), interpolation=cv2.INTER_AREA)
        a[0].imshow(photo, cmap="gray"); a[0].contour(gts[i], [0.5], colors="cyan", linewidths=1)
        a[0].set_title(Path(test.image_path[i]).stem + " (cyan: true defect)", fontsize=9)
        for b, c in zip(a[1:], cols):
            b.imshow(maps[c][i] / th[c], vmin=0.3, vmax=1.3, cmap="viridis"); b.contour(gts[i], [0.5], colors="cyan", linewidths=1)
            if (maps[c][i] > th[c]).any():
                b.contour(maps[c][i] > th[c], [0.5], colors="red", linewidths=1)
            b.set_title(f"{c} / threshold (red: detected)", fontsize=9)
        for b in a:
            b.axis("off")
    fig.tight_layout(); fig.savefig(out / "examples.png", dpi=75)
    log.info("saved %s", out)


if __name__ == "__main__":
    main()
