"""Step 18 (DIAGNOSTIC ONLY, never a reported result): is low SegF1 a threshold problem or a map problem?

For each run we sweep the threshold factor f (threshold = f x the run's held-out normal P95) over a fixed
grid and compute pooled SegF1 on test_public per lighting group, with the exact evaluation protocol
(SuperADD binarisation, counts at full resolution). The best value over the grid is an ORACLE: it
peeks at test labels, so it may only be used to answer "how much SegF1 could a better threshold rule
recover?", never as a result and never to pick a threshold (project plan rule 1).

If two runs are given, a third variant "fused" is added: each map divided by its own run's P95 (so
both are in units of "normal level"), then averaged; its P95 is 1 by construction. This tests whether
B2 and the combo carry complementary information.

Usage: python scripts/18_threshold_diagnostic.py RUN_A [RUN_B] --categories wallplugs ...
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baselines.postprocess import binarize  # noqa: E402
from src.data.io import load_mask  # noqa: E402
from src.eval.evaluate import map_path  # noqa: E402
from src.eval.metrics import f1_from_counts, resize_to, seg_counts  # noqa: E402
from src.run_utils import PROJECT_ROOT, get_data_root, load_config  # noqa: E402

FACTORS = np.round(np.arange(0.6, 3.01, 0.1), 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--categories", nargs="+", required=True)
    ap.add_argument("--out", default="results/threshold_diagnostic.csv")
    args = ap.parse_args()
    runs = [PROJECT_ROOT / r for r in args.runs]
    cfg = load_config(runs[0] / "config.yaml")
    root = get_data_root(cfg.get("data_root"))
    manifest = pd.read_csv(PROJECT_ROOT / cfg["manifest"], keep_default_na=False)
    rows = []
    for cat in args.categories:
        p95 = [json.loads((r / "thresholds.json").read_text())[cat]["superadd"] / load_config(r / "config.yaml")["threshold_factor"]
               for r in runs]
        names = [r.name for r in runs] + (["fused"] if len(runs) == 2 else [])
        test = manifest[(manifest["category"] == cat) & (manifest["split"] == "test_public")]
        test = test[[all(map_path(r / "maps", x).exists() for r in runs) for _, x in test.iterrows()]]
        counts = {(n, g): np.zeros((len(FACTORS), 3), np.int64) for n in names for g in ("regular", "shift_all")}
        for _, x in test.iterrows():
            g = "regular" if x["lighting"] == "regular" else "shift_all" if x["lighting"].startswith("shift") else None
            if g is None:
                continue
            h, w = int(x["height"]), int(x["width"])
            gt = load_mask(root / x["mask_path"]) if x["mask_path"] else np.zeros((h, w), bool)
            maps = [np.load(map_path(r / "maps", x)).astype(np.float32) / p for r, p in zip(runs, p95)]
            if len(runs) == 2:
                maps.append(0.5 * (maps[0] + maps[1]))
            for n, m in zip(names, maps):
                for j, f in enumerate(FACTORS):
                    b = binarize(m, f, cfg["closing_radius"], cfg["closing_angles"],
                                 cfg["closing_lower_factor"], cfg["binary_erosion"])
                    counts[(n, g)][j] += seg_counts(resize_to(b, (h, w), nearest=True).astype(bool), gt)
        for (n, g), c in counts.items():
            for f, cc in zip(FACTORS, c):
                rows.append({"category": cat, "run": n, "lighting": g, "factor": f, "seg_f1": f1_from_counts(*cc),
                             "tp": cc[0], "fp": cc[1], "fn": cc[2]})
        d = pd.DataFrame(rows)
        d.to_csv(PROJECT_ROOT / args.out, index=False)
        d = d[d.category == cat]
        at = d[np.isclose(d.factor, 1.4)].set_index(["run", "lighting"])["seg_f1"]
        best = d.loc[d.groupby(["run", "lighting"])["seg_f1"].idxmax()].set_index(["run", "lighting"])
        print(f"== {cat}\n", pd.DataFrame({"f1_at_1.4": at, "ORACLE_best_f1": best["seg_f1"],
                                           "oracle_factor": best["factor"]}).round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
