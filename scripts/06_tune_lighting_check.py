"""Step 6: tune the lighting check's verdict thresholds on SYNTHETIC lighting of VALIDATION images.

No test data is used (project plan rule 1). For every validation image of each category
we create variants:
  light         - random relighting only            -> every candidate region is a false alarm
  light_defect  - synthetic defect, then relighting -> regions touching the defect are real
  defect        - synthetic defect, regular light   -> regions touching the defect are real
The lighting check runs once per variant and stores each region's features
(d_dev, d_res, d_rescore, clipping shares). We then pick (tau_dev, tau_res) that
let the most false-alarm regions be labelled "just lighting" while at least
`target_jl_precision` of all "just lighting" regions are truly not defects
(pooled over categories; one setting for all categories, like SuperADD).

Usage:  python scripts/06_tune_lighting_check.py [--config configs/lc_b2_vits14.yaml] [--max-images N]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baselines.b2_dino_knn import DinoKnnDetector  # noqa: E402
from src.data.io import load_image  # noqa: E402
from src.run_utils import PROJECT_ROOT, get_data_root, load_config, make_run_dir, save_json  # noqa: E402
from src.verify.geometry import ReferenceStore, max_pool  # noqa: E402
from src.verify.pipeline import LightingCheck, decide_verdict  # noqa: E402
from src.verify.synthetic import random_defect, random_lighting  # noqa: E402


def make_variant(img: np.ndarray, kind: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    mask = np.zeros(img.shape[:2], bool)
    if "defect" in kind:
        img, mask, _ = random_defect(img, rng)
    if "light" in kind:
        img, _ = random_lighting(img, rng)
    return img, mask


def choose_thresholds(df: pd.DataFrame, tcfg: dict, tau_clip: float) -> tuple[dict, pd.DataFrame]:
    """Grid search. A region labelled just_lighting that overlaps a synthetic defect is an error."""
    rows = []
    feats = df[["d_dev", "d_res", "d_rescore", "clip_explained", "clip_unexplained"]].to_dict("records")
    for td, tr, trs in [(a, b, c) for a in tcfg["tau_dev_grid"] for b in tcfg["tau_res_grid"]
                        for c in tcfg["tau_rescore_grid"]]:
        verdicts = [decide_verdict(g, td, tr, tau_clip, trs) for g in feats]
        jl = pd.Series([v == "just_lighting" for v in verdicts], index=df.index)
        n_jl = int(jl.sum())
        n_err = int((jl & df["is_defect"]).sum())
        n_fa = int((~df["is_defect"]).sum())
        rows.append({"tau_dev": td, "tau_res": tr, "tau_rescore": trs, "n_just_lighting": n_jl, "n_errors": n_err,
                     "jl_precision": 1 - n_err / n_jl if n_jl else float("nan"),
                     "false_alarms_explained": (n_jl - n_err) / n_fa if n_fa else float("nan"),
                     "defects_explained_away": n_err / max(1, int(df["is_defect"].sum()))})
    grid = pd.DataFrame(rows)
    ok = grid[grid["jl_precision"] >= tcfg["target_jl_precision"]]
    if ok.empty:
        best = {"tau_dev": 0.0, "tau_res": 0.0, "tau_rescore": 0.0,
                "note": "no setting reaches the precision target: just_lighting disabled"}
    else:
        # most false alarms explained; ties -> the strictest thresholds
        b = ok.sort_values(["false_alarms_explained", "tau_rescore", "tau_dev", "tau_res"],
                           ascending=[False, True, True, True]).iloc[0]
        best = {k: float(b[k]) for k in ("tau_dev", "tau_res", "tau_rescore", "jl_precision",
                                         "false_alarms_explained", "defects_explained_away")}
    return best, grid


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/lc_b2_vits14.yaml")
    ap.add_argument("--max-images", type=int, default=None, help="validation images per category (smoke test)")
    ap.add_argument("--from-regions", default=None, help="reuse regions.csv of an earlier tuning run (no recompute)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    root = get_data_root(cfg.get("data_root"))
    run_dir, log = make_run_dir("tune_" + cfg["name"] + ("_smoke" if args.max_images else "")
                                + ("_reselect" if args.from_regions else ""),
                                {**cfg, "max_images": args.max_images, "from_regions": args.from_regions})
    manifest = pd.read_csv(PROJECT_ROOT / cfg["manifest"], keep_default_na=False)
    rng = np.random.default_rng(cfg["seed"])
    records = []
    for cat in ([] if args.from_regions else cfg["categories"]):
        t0 = time.time()
        det = DinoKnnDetector.load(PROJECT_ROOT / cfg["host_run"] / "banks" / f"{cat}.pt", log=log)
        store = ReferenceStore(det.train_paths, cfg["verify_downscale"], cfg["clip_low"], cfg["clip_high"])
        check = LightingCheck(det, store, cfg)
        val = manifest[(manifest["category"] == cat) & (manifest["split"] == "validation")]
        if args.max_images:
            val = val.head(args.max_images)
        log.info("=== %s: %d validation images x %d variants (store %d images, %.0fs)", cat, len(val),
                 len(cfg["tune"]["variants"]), len(store), time.time() - t0)
        for _, r in val.iterrows():
            base = load_image(root / r["image_path"])
            for kind in cfg["tune"]["variants"]:
                img, mask = make_variant(base, kind, rng)
                res = check.run(img)
                gt_map = max_pool(mask, cfg["eval_downscale"])
                gt_map = np.pad(gt_map, ((0, res.labels.shape[0] - gt_map.shape[0]),
                                         (0, res.labels.shape[1] - gt_map.shape[1])))
                unusable = res.unusable if res.unusable is not None else np.zeros_like(gt_map)
                for g in res.regions:
                    rmask = res.labels == g["region"]
                    records.append({"category": cat, "image": r["image_path"], "variant": kind,
                                    # the verdict applies to the judged part of the region only
                                    "is_defect": bool(gt_map[rmask & ~unusable].any()),
                                    "defect_in_cannot_inspect": bool(gt_map[rmask & unusable].any()), **g})
                if mask.any():   # synthetic defects the host missed entirely (for information)
                    hit = any(gt_map[res.labels == g["region"]].any() for g in res.regions)
                    records.append({"category": cat, "image": r["image_path"], "variant": kind,
                                    "is_defect": True, "missed_by_host": not hit, "region": -1})
        log.info("%s done in %.0fs", cat, time.time() - t0)
        del det, store, check

    allrec = pd.read_csv(Path(args.from_regions) / "regions.csv") if args.from_regions else pd.DataFrame(records)
    allrec.to_csv(run_dir / "regions.csv", index=False)
    df = allrec[allrec["region"] != -1].copy()
    best, grid = choose_thresholds(df, cfg["tune"], cfg["tau_clip"])
    grid.to_csv(run_dir / "grid.csv", index=False)
    miss = allrec[allrec["region"] == -1]
    summary = {
        "share_synthetic_defect_regions_touching_cannot_inspect":
            float(df.loc[df["is_defect"] | df["defect_in_cannot_inspect"], "defect_in_cannot_inspect"].mean())
            if len(df) else None,
        "n_regions": len(df), "n_false_alarm_regions": int((~df["is_defect"]).sum()),
        "n_defect_regions": int(df["is_defect"].sum()),
        "synthetic_defects_missed_by_host": float(miss["missed_by_host"].mean()) if len(miss) else None,
        "regions_per_variant": df.groupby("variant").size().to_dict(),
        "chosen": best,
    }
    save_json(summary, run_dir / "metrics.json")
    save_json(best, run_dir / "tuned_thresholds.json")
    log.info("summary: %s", summary)
    log.info("top of grid:\n%s", grid.sort_values("false_alarms_explained", ascending=False).head(12).round(3)
             .to_string(index=False))


if __name__ == "__main__":
    main()
