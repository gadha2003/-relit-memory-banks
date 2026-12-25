"""Step 17: "cannot inspect" where the camera saw nothing: abstain on dark-clipped pixels of any host's maps.

Why: in a pixel that is black (<= clip_low in some channel) the sensor recorded no information,
so neither the detector nor a human can judge it. Measured 2026-12-05 on B2 wallplugs: 32% of the
false-alarm pixels under shift_* lighting lie on dark-clipped pixels, only 4% of defect pixels.
For the official metrics an abstained pixel counts as NORMAL (project plan rule 5), so its score is
set to 0; the abstention mask is saved and the share of ground-truth defect pixels inside it is
reported as a trust metric.

Only DARK clipping by default: a bright saturated spot can itself be the defect (sheet_metal
scratches reflect light), whereas a black pixel carries no evidence either way. --mode both also
abstains on bright clipping, for the ablation.
All constants are the ones fixed for the lighting check (configs/lc_b2_vits14.yaml) before this
step existed: clip_low 5, clip_high 250, a map cell abstains if more than tau_clip = 0.5 of its
pixels are clipped. Nothing is chosen on test_public.

Usage: python scripts/17_clip_abstain.py HOST_RUN [--mode low|both] [--thresholds extra.json] [--categories ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.io import load_image, load_mask  # noqa: E402
from src.eval.evaluate import evaluate_category, map_path  # noqa: E402
from src.run_utils import PROJECT_ROOT, get_data_root, load_config, make_run_dir, save_json  # noqa: E402
from src.verify.clipping import clipping_masks  # noqa: E402

CLIP_LOW, CLIP_HIGH, TAU_CLIP = 5, 250, 0.5


def abstain_mask(image: np.ndarray, map_hw: tuple[int, int], mode: str) -> np.ndarray:
    """Map cells (at anomaly-map resolution) where more than TAU_CLIP of the pixels are clipped."""
    low, high = clipping_masks(image, CLIP_LOW, CLIP_HIGH)
    clipped = low | high if mode == "both" else low
    share = cv2.resize(clipped.astype(np.float32), (map_hw[1], map_hw[0]), interpolation=cv2.INTER_AREA)
    return share > TAU_CLIP


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("host_run")
    ap.add_argument("--mode", default="low", choices=["low", "both"])
    ap.add_argument("--thresholds", default=None, help="extra thresholds.json merged per category (e.g. scripts/16)")
    ap.add_argument("--categories", nargs="+", default=None)
    args = ap.parse_args()
    host = PROJECT_ROOT / args.host_run
    cfg = load_config(host / "config.yaml")
    root = get_data_root(cfg.get("data_root"))
    thresholds = json.loads((host / "thresholds.json").read_text())
    if args.thresholds:
        for cat, rules in json.loads(Path(args.thresholds).read_text()).items():
            thresholds[cat] = {**thresholds.get(cat, {}), **rules}
    cats = args.categories or sorted(p.name for p in (host / "maps").iterdir())
    run_dir, log = make_run_dir(f"clipabstain_{args.mode}_{host.name.split('_', 1)[1]}",
                                {"host_run": str(host), "mode": args.mode, "thresholds_file": args.thresholds,
                                 "clip_low": CLIP_LOW, "clip_high": CLIP_HIGH, "tau_clip": TAU_CLIP, **cfg})
    manifest = pd.read_csv(PROJECT_ROOT / cfg["manifest"], keep_default_na=False)
    rows, trust = [], []
    for cat in cats:
        test = manifest[(manifest["category"] == cat) & (manifest["split"] == "test_public")]
        test = test[[map_path(host / "maps", r).exists() for _, r in test.iterrows()]]
        for _, r in test.iterrows():
            a = np.load(map_path(host / "maps", r)).astype(np.float32)
            ab = abstain_mask(load_image(root / r["image_path"]), a.shape, args.mode)
            gt = (cv2.resize(load_mask(root / r["mask_path"]).astype(np.uint8), (a.shape[1], a.shape[0]),
                             interpolation=cv2.INTER_NEAREST).astype(bool) if r["mask_path"] else np.zeros(a.shape, bool))
            trust.append({"category": cat, "lighting": r["lighting"], "abstain_share": float(ab.mean()),
                          "gt_px": int(gt.sum()), "gt_px_abstained": int((gt & ab).sum())})
            a[ab] = 0.0
            p = map_path(run_dir / "maps", r, for_writing=True)
            p.parent.mkdir(parents=True, exist_ok=True)
            np.save(p, a.astype(np.float16))
        per_cond, per_image = evaluate_category(test, run_dir / "maps", root, thresholds[cat], cfg)
        per_image.to_csv(run_dir / f"per_image_{cat}.csv", index=False)
        rows += [{"category": cat, **x} for x in per_cond.to_dict("records")]
        pd.DataFrame(rows).to_csv(run_dir / "per_condition.csv", index=False)
        log.info("%s\n%s", cat, per_cond.round(3).iloc[:, :9].to_string(index=False))
    t = pd.DataFrame(trust)
    t.to_csv(run_dir / "abstention.csv", index=False)
    g = t.groupby(["category", "lighting"]).agg(abstain_share=("abstain_share", "mean"), gt_px=("gt_px", "sum"),
                                                gt_px_abstained=("gt_px_abstained", "sum"))
    g["gt_share_abstained"] = g["gt_px_abstained"] / g["gt_px"].clip(lower=1)
    g.to_csv(run_dir / "abstention_summary.csv")
    log.info("abstention (share of image, share of defect pixels inside):\n%s",
             g[["abstain_share", "gt_share_abstained"]].round(3).to_string())
    save_json({"thresholds": thresholds}, run_dir / "thresholds.json")
    log.info("saved %s", run_dir)


if __name__ == "__main__":
    main()
