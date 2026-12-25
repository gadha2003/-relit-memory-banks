"""Step 15: paired, scene-level comparison of two runs on the same test images.

Why: each lighting condition has only ~25 test images, so the separate 95% intervals of two runs
overlap even when one run is better on almost every scene. Both runs score the SAME scenes, so the
right question is "is the difference B - A reliably above zero?". We resample whole scenes (with
replacement), recompute the metric for A and for B on the same resample, and report the 95%
interval of B - A and the share of resamples where B > A.

Metrics: SegF1 (pooled TP/FP/FN counts from per_image_<cat>.csv, per threshold rule) and image
AUROC (per-image scores). AU-PRO is not included: its per-image curves are not saved.

Usage: python scripts/15_paired_compare.py RUN_A RUN_B [--rule superadd] [--n-boot 2000]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.run_utils import PROJECT_ROOT  # noqa: E402

SEED = 42


def seg_f1(d: pd.DataFrame, rule: str) -> float:
    tp, fp, fn = d[f"tp_{rule}"].sum(), d[f"fp_{rule}"].sum(), d[f"fn_{rule}"].sum()
    return 2 * tp / max(2 * tp + fp + fn, 1)


def auroc(d: pd.DataFrame) -> float:
    y = (d["label"] == "bad").astype(int)
    return float(roc_auc_score(y, d["score"])) if 0 < y.sum() < len(y) else float("nan")


def paired(a: pd.DataFrame, b: pd.DataFrame, metric, n_boot: int, rng: np.random.Generator) -> dict:
    """a, b: per-image rows of the same images (same order). Resamples scenes, not images."""
    scenes = a["scene"].unique()
    idx = {s: np.flatnonzero(a["scene"].to_numpy() == s) for s in scenes}
    diffs = []
    for _ in range(n_boot):
        rows = np.concatenate([idx[s] for s in rng.choice(scenes, len(scenes))])
        diffs.append(metric(b.iloc[rows]) - metric(a.iloc[rows]))
    diffs = np.array(diffs)
    diffs = diffs[~np.isnan(diffs)]
    return {"A": metric(a), "B": metric(b), "diff": metric(b) - metric(a),
            "diff_lo": float(np.percentile(diffs, 2.5)), "diff_hi": float(np.percentile(diffs, 97.5)),
            "p_B_better": float((diffs > 0).mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    ap.add_argument("--rule", default="superadd")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--a-label", default=None, help="name for A in the output file (default: A's folder name);"
                    " needed when several A folders share a name, e.g. <variants>/b2 of different competitors")
    args = ap.parse_args()
    ra, rb = PROJECT_ROOT / args.run_a, PROJECT_ROOT / args.run_b
    rng = np.random.default_rng(SEED)
    rows = []
    for fa in sorted(ra.glob("per_image_*.csv")):
        fb = rb / fa.name
        if not fb.exists():
            continue
        cat = fa.stem.removeprefix("per_image_")
        a = pd.read_csv(fa).set_index("image_path")
        b = pd.read_csv(fb).set_index("image_path").loc[a.index]   # same images, same order
        groups = {lt: a["lighting"] == lt for lt in sorted(a["lighting"].unique())}
        groups["shift_all"] = a["lighting"].str.startswith("shift")
        groups["ALL"] = a["lighting"].notna()
        for g, sel in groups.items():
            if sel.sum() == 0:
                continue
            ga, gb = a[sel].reset_index(), b[sel].reset_index()
            for name, fn in ((f"seg_f1_{args.rule}", lambda d: seg_f1(d, args.rule)), ("image_auroc", auroc)):
                rows.append({"category": cat, "lighting": g, "metric": name, **paired(ga, gb, fn, args.n_boot, rng)})
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(f"A = {args.run_a}\nB = {args.run_b}")
    print(out.round(3).to_string(index=False))
    dest = rb / f"paired_vs_{args.a_label or ra.name}_{args.rule}.csv"
    out.to_csv(dest, index=False)
    print(f"saved {dest}")


if __name__ == "__main__":
    main()
