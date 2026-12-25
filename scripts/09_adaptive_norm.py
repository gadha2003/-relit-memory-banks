"""Step 9 (method 2): per-image score normalisation of a host detector's saved maps.

Why: a lighting shift raises the anomaly score over the WHOLE image, a defect only LOCALLY.
So the image's own median score measures how "off" the whole image is, and dividing by it
(relative to normal images) removes the global part while keeping local peaks.

    factor  = min(1, ref_median / median(map))      (never scales UP: we only remove global elevation)
    map'    = map * factor

ref_median = median over held-out NORMAL training images (i % 8 == 0, the same images the
SuperADD threshold uses) of their per-image median score. Threshold unchanged.
No parameter is fitted on test_public.

Usage: python scripts/09_adaptive_norm.py <host run with banks/ and maps/> [--categories ...] [--stat median]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baselines.b2_dino_knn import DinoKnnDetector  # noqa: E402
from src.data.io import load_image  # noqa: E402
from src.eval.evaluate import evaluate_category, map_path  # noqa: E402
from src.run_utils import PROJECT_ROOT, get_data_root, load_config, make_run_dir, save_json  # noqa: E402

STATS = {"median": lambda a: float(np.median(a)), "p75": lambda a: float(np.percentile(a, 75))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("host_run")
    ap.add_argument("--categories", nargs="+", default=None)
    ap.add_argument("--stat", default="median", choices=list(STATS))
    args = ap.parse_args()
    host = Path(args.host_run)
    cfg = load_config(host / "config.yaml")
    cats = args.categories or [p.stem for p in sorted((host / "banks").glob("*.pt"))]
    root = get_data_root(cfg.get("data_root"))
    run_dir, log = make_run_dir(f"adanorm_{args.stat}_{cfg['name']}", {"host_run": str(host), "stat": args.stat,
                                                                       "categories": cats, **cfg})
    stat = STATS[args.stat]
    manifest = pd.read_csv(PROJECT_ROOT / cfg["manifest"], keep_default_na=False)
    rows, refs = [], {}
    for cat in cats:
        det = DinoKnnDetector.load(host / "banks" / f"{cat}.pt", log=log)
        train = manifest[(manifest["category"] == cat) & (manifest["split"] == "train")]
        held = [root / p for i, p in enumerate(train["image_path"]) if i % cfg["threshold_fraction"] == 0]
        ref = float(np.median([stat(det.predict(load_image(p))) for p in held]))
        refs[cat] = ref
        test = manifest[(manifest["category"] == cat) & (manifest["split"] == "test_public")]
        factors = []
        for _, r in test.iterrows():
            a = np.load(map_path(host / "maps", r)).astype(np.float32)
            f = min(1.0, ref / max(stat(a), 1e-12))
            factors.append({"image_path": r["image_path"], "lighting": r["lighting"], "label": r["label"], "factor": f})
            p = map_path(run_dir / "maps", r, for_writing=True)
            p.parent.mkdir(parents=True, exist_ok=True)
            np.save(p, (a * f).astype(np.float16))
        fdf = pd.DataFrame(factors)
        fdf.to_csv(run_dir / f"factors_{cat}.csv", index=False)
        log.info("%s: ref %s = %.5f (%d held-out normal images); factor by lighting:\n%s", cat, args.stat, ref,
                 len(held), fdf.groupby("lighting")["factor"].median().round(3).to_string())
        per_cond, per_image = evaluate_category(test, run_dir / "maps", root, det.thresholds, cfg)
        per_image.to_csv(run_dir / f"per_image_{cat}.csv", index=False)
        rows += [{"category": cat, **x} for x in per_cond.to_dict("records")]
        log.info("\n%s", per_cond[["lighting", "seg_f1_superadd", "au_pro_005", "image_auroc"]].round(3).to_string(index=False))
        pd.DataFrame(rows).to_csv(run_dir / "per_condition.csv", index=False)
        del det
    save_json({"ref": refs, "ALL": pd.DataFrame(rows).query("lighting == 'ALL'").set_index("category")
               [["seg_f1_superadd", "au_pro_005", "image_auroc"]].round(4).to_dict("index")}, run_dir / "metrics.json")


if __name__ == "__main__":
    main()
