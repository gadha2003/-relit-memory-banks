"""Step 16: choose each category's SegF1 threshold on SYNTHETIC defects + SYNTHETIC lighting of VALIDATION images.

Why: the SuperADD rule (95th percentile of held-out normal scores x 1.421) was tuned for a ViT-H+
backbone. With our ViT-S it is far too strict under regular light (wallplugs: precision 0.89,
recall 0.05) and it does not anticipate lighting at all. Instead of guessing a factor, we measure:
for every normal VALIDATION image (never test_public, project plan rule 1) we make two variants
  light         random lighting only (src/verify/synthetic.py)  -> every detection is a false alarm
  light_defect  synthetic defect, then random lighting          -> the defect mask is the ground truth
run the fitted host detector, binarise with the SAME post-processing as the evaluation, and keep the
threshold factor f (threshold = f x P95 of held-out normal scores) with the best pooled SegF1.
The lighting family and defect types are the a-priori ones in synthetic.py; nothing is fitted to test data.

The result is written as an extra rule "synthcal" in <this run>/thresholds.json, and
scripts/05_evaluate_maps.py --thresholds <that file> evaluates any saved test maps with it.

Usage: python scripts/16_calibrate_threshold.py HOST_RUN [--categories ...] [--max-images N]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baselines.b2_dino_knn import DinoKnnDetector  # noqa: E402
from src.baselines.postprocess import binarize  # noqa: E402
from src.data.io import load_image  # noqa: E402
from src.eval.metrics import f1_from_counts, resize_to, seg_counts  # noqa: E402
from src.run_utils import PROJECT_ROOT, get_data_root, load_config, make_run_dir, save_json  # noqa: E402
from src.verify.synthetic import random_defect, random_lighting  # noqa: E402

FACTORS = np.round(np.arange(0.50, 2.51, 0.05), 2)   # grid fixed a priori; SuperADD's 1.421 lies inside


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("host_run")
    ap.add_argument("--categories", nargs="+", default=None)
    ap.add_argument("--max-images", type=int, default=None, help="validation images per category (smoke test)")
    args = ap.parse_args()
    host = PROJECT_ROOT / args.host_run
    cfg = load_config(host / "config.yaml")
    root = get_data_root(cfg.get("data_root"))
    cats = args.categories or [p.stem for p in sorted((host / "banks").glob("*.pt"))]
    run_dir, log = make_run_dir("synthcal_" + host.name.split("_", 1)[1],
                                {"host_run": str(host), "categories": cats, "factors": FACTORS.tolist(), **cfg})
    manifest = pd.read_csv(PROJECT_ROOT / cfg["manifest"], keep_default_na=False)
    rng = np.random.default_rng(cfg.get("seed", 42))
    host_th = json.loads((host / "thresholds.json").read_text())
    out_th, rows = {}, []
    for cat in cats:
        t0 = time.time()
        det = DinoKnnDetector.load(host / "banks" / f"{cat}.pt", log=log)
        p95 = det.thresholds["superadd"] / cfg["threshold_factor"]     # the held-out normal P95 the host measured
        val = manifest[(manifest["category"] == cat) & (manifest["split"] == "validation")]
        if len(val) == 0:
            log.warning("%s: no validation images, skipped", cat)
            continue
        if args.max_images:
            val = val.head(args.max_images)
        counts = np.zeros((len(FACTORS), 3), np.int64)                  # pooled TP, FP, FN per factor
        for _, r in val.iterrows():
            base = load_image(root / r["image_path"])
            for kind in ("light", "light_defect"):
                if kind == "light_defect":
                    img, mask, _ = random_defect(base, rng)
                else:
                    img, mask = base, np.zeros(base.shape[:2], bool)
                img, _ = random_lighting(img, rng)
                amap = det.predict(img).astype(np.float32)
                gt = resize_to(mask.astype(np.uint8), amap.shape, nearest=True).astype(bool)
                for j, f in enumerate(FACTORS):
                    b = binarize(amap, f * p95, cfg["closing_radius"], cfg["closing_angles"],
                                 cfg["closing_lower_factor"], cfg["binary_erosion"])
                    counts[j] += seg_counts(b, gt)
        f1 = np.array([f1_from_counts(*c) for c in counts])
        best = int(np.nanargmax(f1))
        out_th[cat] = {**host_th.get(cat, {}), "synthcal": float(FACTORS[best] * p95)}
        rows += [{"category": cat, "factor": f, "seg_f1": s, "tp": c[0], "fp": c[1], "fn": c[2]}
                 for f, s, c in zip(FACTORS, f1, counts)]
        log.info("%s: %d validation images, best factor %.2f (synthetic SegF1 %.3f; at SuperADD 1.421: %.3f), %.0fs",
                 cat, len(val), FACTORS[best], f1[best], f1[np.argmin(np.abs(FACTORS - 1.421))], time.time() - t0)
        del det
        torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(run_dir / "grid.csv", index=False)
    save_json(out_th, run_dir / "thresholds.json")
    log.info("saved %s", run_dir)


if __name__ == "__main__":
    main()
