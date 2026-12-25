"""Step 7: run the lighting check on test_public (pilot categories) and evaluate it against its host (B2).

Thresholds tau_dev / tau_res come from a tuning run (scripts/06, synthetic validation data only).
Nothing here is tuned on test_public.

Usage:  python scripts/07_run_lighting_check.py --tuned results/<tune run> [--config configs/lc_b2_vits14.yaml]
        [--categories ...] [--no-rescore]

Writes results/<stamp>_<name>/:
  maps/<cat>/<label>/<stem>.npy      final anomaly maps (float16, 1/4 res) - same layout as B2, so
                                     scripts/05_evaluate_maps.py can re-evaluate them
  abstain/<cat>/<label>/<stem>.npy   cannot-inspect masks (bool, 1/4 res)
  regions_<cat>.csv                  one row per candidate region: features, verdict, ground-truth overlap
  per_condition.csv                  SegF1 / AU-PRO / AUROC (+ 95% intervals) per lighting, shift_all, ALL
  trust.csv                          verdict counts, just-lighting precision, defect pixels in cannot-inspect
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baselines.b2_dino_knn import DinoKnnDetector  # noqa: E402
from src.data.io import load_image, load_mask  # noqa: E402
from src.eval.evaluate import evaluate_category, map_path  # noqa: E402
from src.run_utils import PROJECT_ROOT, get_data_root, load_config, make_run_dir, save_json  # noqa: E402
from src.verify.geometry import ReferenceStore, max_pool  # noqa: E402
from src.verify.pipeline import LightingCheck  # noqa: E402


def trust_metrics(reg: pd.DataFrame, pix: pd.DataFrame) -> pd.DataFrame:
    """Per lighting (+ shift_all, ALL): verdict counts and the two trust numbers of the paper."""
    out = []
    groups = [(lt, reg["lighting"] == lt, pix["lighting"] == lt) for lt in sorted(pix["lighting"].unique())]
    groups.append(("shift_all", reg["lighting"].str.startswith("shift"), pix["lighting"].str.startswith("shift")))
    groups.append(("ALL", reg["lighting"].notna(), pix["lighting"].notna()))
    for name, rsel, psel in groups:
        r, p = reg[rsel], pix[psel]
        jl = r[r["verdict"] == "just_lighting"]
        out.append({
            "lighting": name, "n_regions": len(r),
            "n_defect": int((r["verdict"] == "defect").sum()), "n_just_lighting": len(jl),
            "n_cannot_inspect": int((r["verdict"] == "cannot_inspect").sum()),
            # share of "just lighting" regions whose judged part has NO ground-truth defect pixel
            "just_lighting_precision": float((~jl["gt_in_judged"]).mean()) if len(jl) else float("nan"),
            # share of all ground-truth defect pixels that fall inside cannot-inspect areas
            "defect_px_in_cannot_inspect": float(p["gt_px_in_abstain"].sum() / max(1, p["gt_px"].sum())),
            "area_abstained": float(p["abstain_px"].sum() / p["px"].sum()),
        })
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/lc_b2_vits14.yaml")
    ap.add_argument("--tuned", required=True, help="tuning run folder with tuned_thresholds.json")
    ap.add_argument("--categories", nargs="+", default=None)
    ap.add_argument("--no-rescore", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    tuned = json.loads((Path(args.tuned) / "tuned_thresholds.json").read_text())
    cfg["tau_dev"], cfg["tau_res"] = float(tuned["tau_dev"]), float(tuned["tau_res"])
    cfg["tau_rescore"] = float(tuned.get("tau_rescore", 1.0))
    if args.no_rescore:
        cfg["rescore"] = False
    if args.categories:
        cfg["categories"] = args.categories
    root = get_data_root(cfg.get("data_root"))
    name = cfg["name"] + ("_norescore" if args.no_rescore else "")
    run_dir, log = make_run_dir(name, {**cfg, "tuned_from": args.tuned})
    log.info("tau_dev %.3f, tau_res %.3f, tau_rescore %.3f (from %s), rescore %s", cfg["tau_dev"], cfg["tau_res"],
             cfg["tau_rescore"], args.tuned, cfg["rescore"])
    manifest = pd.read_csv(PROJECT_ROOT / cfg["manifest"], keep_default_na=False)
    ds = cfg["eval_downscale"]

    all_cond, all_trust, thresholds = [], [], {}
    for cat in cfg["categories"]:
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        det = DinoKnnDetector.load(PROJECT_ROOT / cfg["host_run"] / "banks" / f"{cat}.pt", log=log)
        thresholds[cat] = det.thresholds
        store = ReferenceStore(det.train_paths, cfg["verify_downscale"], cfg["clip_low"], cfg["clip_high"])
        check = LightingCheck(det, store, cfg)
        test = manifest[(manifest["category"] == cat) & (manifest["split"] == "test_public")]
        regs, pix = [], []
        for _, r in test.iterrows():
            res = check.run(load_image(root / r["image_path"]))
            for sub, arr in (("maps", res.final_map.astype(np.float16)), ("abstain", res.abstain)):
                p = map_path(run_dir / sub, r, for_writing=True)
                p.parent.mkdir(parents=True, exist_ok=True)
                np.save(p, arr)
            h, w = int(r["height"]), int(r["width"])
            gt = load_mask(root / r["mask_path"]) if r["mask_path"] else np.zeros((h, w), bool)
            gtm = max_pool(gt, ds)
            gtm = np.pad(gtm, ((0, res.labels.shape[0] - gtm.shape[0]), (0, res.labels.shape[1] - gtm.shape[1])))
            unusable = res.unusable if res.unusable is not None else np.zeros_like(gtm)
            for g in res.regions:
                rm = res.labels == g["region"]
                regs.append({"category": cat, "image_path": r["image_path"], "label": r["label"],
                             "lighting": r["lighting"], "gt_in_judged": bool(gtm[rm & ~unusable].any()),
                             "gt_in_cannot_inspect": bool(gtm[rm & unusable].any()), **g})
            pix.append({"image_path": r["image_path"], "lighting": r["lighting"], "px": gtm.size,
                        "gt_px": int(gtm.sum()), "abstain_px": int(res.abstain.sum()),
                        "gt_px_in_abstain": int((gtm & res.abstain).sum())})
        reg_df, pix_df = pd.DataFrame(regs), pd.DataFrame(pix)
        reg_df.to_csv(run_dir / f"regions_{cat}.csv", index=False)
        t_run = time.time() - t0
        per_cond, per_image = evaluate_category(test, run_dir / "maps", root, det.thresholds, cfg)
        per_image.to_csv(run_dir / f"per_image_{cat}.csv", index=False)
        tr = trust_metrics(reg_df, pix_df) if len(reg_df) else pd.DataFrame()
        all_cond += [{"category": cat, **x} for x in per_cond.to_dict("records")]
        all_trust += [{"category": cat, **x} for x in tr.to_dict("records")]
        log.info("%s: %d images in %.0fs (%.1f s/img) | peak VRAM %.2f GB | RAM %.2f GB", cat, len(test), t_run,
                 t_run / len(test), torch.cuda.max_memory_allocated() / 1e9, psutil.Process().memory_info().rss / 1e9)
        log.info("\n%s", per_cond[["lighting", "seg_f1_superadd", "au_pro_005", "image_auroc"]].round(3)
                 .to_string(index=False))
        log.info("\n%s", tr.round(3).to_string(index=False))
        pd.DataFrame(all_cond).to_csv(run_dir / "per_condition.csv", index=False)
        pd.DataFrame(all_trust).to_csv(run_dir / "trust.csv", index=False)
        save_json(thresholds, run_dir / "thresholds.json")
        del det, store, check

    save_json({"tau_dev": cfg["tau_dev"], "tau_res": cfg["tau_res"], "tau_rescore": cfg["tau_rescore"],
               "rescore": cfg["rescore"],
               "ALL": pd.DataFrame(all_cond).query("lighting == 'ALL'").set_index("category")
               [["seg_f1_superadd", "au_pro_005", "image_auroc"]].round(4).to_dict("index")},
              run_dir / "metrics.json")


if __name__ == "__main__":
    main()
