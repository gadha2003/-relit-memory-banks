"""Step 5: (re-)evaluate the saved anomaly maps of an existing run folder, without recomputing features.

Usage:  python scripts/05_evaluate_maps.py results/<run_folder> [--categories fabric ...]
Thresholds come from <run>/thresholds.json, or from <run>/banks/<cat>.pt for older runs.
Writes a new run folder (results/<stamp>_eval_<source run name>/) so the original stays untouched.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.evaluate import evaluate_category, map_path  # noqa: E402
from src.run_utils import PROJECT_ROOT, get_data_root, load_config, make_run_dir, save_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--categories", nargs="+", default=None)
    ap.add_argument("--thresholds", default=None, help="extra thresholds.json (e.g. from scripts/16), merged per category")
    args = ap.parse_args()
    src = Path(args.run)
    cfg = load_config(src / "config.yaml")
    root = get_data_root(cfg.get("data_root"))
    cats = args.categories or sorted(p.name for p in (src / "maps").iterdir())
    run_dir, log = make_run_dir("eval_" + src.name.split("_", 1)[1], {"source_run": str(src), "categories": cats,
                                                                      **cfg})
    th_file = src / "thresholds.json"
    thresholds = json.loads(th_file.read_text()) if th_file.exists() else {}
    if args.thresholds:   # extra rules (e.g. synthcal) override / extend the run's own rules
        for cat, rules in json.loads(Path(args.thresholds).read_text()).items():
            thresholds[cat] = {**thresholds.get(cat, {}), **rules}
    manifest = pd.read_csv(PROJECT_ROOT / cfg["manifest"], keep_default_na=False)

    all_rows = []
    for cat in cats:
        if cat not in thresholds:
            thresholds[cat] = float(torch.load(src / "banks" / f"{cat}.pt", weights_only=False)["threshold"])
        test = manifest[(manifest["category"] == cat) & (manifest["split"] == "test_public")]
        test = test[[map_path(src / "maps", r).exists() for _, r in test.iterrows()]]   # smoke runs have fewer maps
        th = thresholds[cat] if isinstance(thresholds[cat], dict) else {"superadd": float(thresholds[cat])}
        per_cond, per_image = evaluate_category(test, src / "maps", root, th, cfg)
        per_image.to_csv(run_dir / f"per_image_{cat}.csv", index=False)
        all_rows += [{"category": cat, **r} for r in per_cond.to_dict("records")]
        log.info("%s (thresholds %s, %d images)\n%s", cat, th, len(test),
                 per_cond.round(4).to_string(index=False))
    df = pd.DataFrame(all_rows)
    df.to_csv(run_dir / "per_condition.csv", index=False)
    save_json({"source_run": str(src), "thresholds": thresholds,
               "per_category_ALL": df[df["lighting"] == "ALL"].set_index("category")
               [["seg_f1", "au_pro_005", "image_auroc"]].round(4).to_dict("index")}, run_dir / "metrics.json")


if __name__ == "__main__":
    main()
