"""Step 28: AU-PRO@0.05 on MVTec AD 2 test_public for B2, ours_gf and step 22, from saved maps (CPU, nothing tuned).

Why: AU-PRO is the second standard metric (project plan section 5). It was computed for raw B2 / ours maps when those
runs were made (per_condition.csv), but never for the final variants ours_gf and step 22.

Maps (identical to what the server received, built by scripts/26.image_maps):
  b2      - raw B2 map / its threshold (a constant per category, so AU-PRO equals the raw-map AU-PRO; used as a check)
  ours_gf - guided-filtered OURS map / its own threshold
  step22  - the step-22 continuous map: gate picks ours_gf or keep_gf, divided by that map's threshold, and
            just-lighting / cannot-inspect regions set to 0 (normal), exactly as submitted.
AU-PRO is computed like src/eval/evaluate.py: full resolution (bilinear upsampling), StreamingAuPro with
tail-dense thresholds per lighting group, official MVTec trapezoid integration to FPR 0.05.
Output: results/<ts>_aupro_variants/aupro.csv (category, method, lighting, au_pro_005).
"""
from __future__ import annotations

import argparse
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.io import load_image, load_mask  # noqa: E402
from src.eval.metrics import StreamingAuPro, resize_to, tail_dense_thresholds  # noqa: E402
from src.run_utils import PROJECT_ROOT, get_data_root, load_config, make_run_dir  # noqa: E402
from src.verify.map_refine import guided_filter  # noqa: E402
from src.eval.evaluate import map_path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
s22 = import_module("22_adaptive_verdicts")
s26 = import_module("26_make_submission")
CATS = s26.CATS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", nargs="+", default=CATS)
    ap.add_argument("--methods", nargs="+", default=["b2", "ours_gf", "step22"])
    args = ap.parse_args()
    names = {"b2": "b2_vitl14", "keep": "b2_vitl14_relight_illumnorm_keep", "ours": "b2_vitl14_relight_illumnorm"}
    cfg = load_config(s22.run_for(names["b2"], args.categories[0]) / "config.yaml")
    root = get_data_root(cfg.get("data_root"))
    manifest = pd.read_csv(PROJECT_ROOT / cfg["manifest"], keep_default_na=False)
    bin_args = (cfg["closing_radius"], cfg["closing_angles"], cfg["closing_lower_factor"], cfg["binary_erosion"])
    out = make_run_dir("aupro_variants", {"methods": args.methods, **names})[0]
    rows = []
    for cat in args.categories:
        runs = {k: s22.run_for(n, cat) for k, n in names.items()}
        th = {**s26.heldout_thresholds("b2", {"b2": runs["b2"]}, cat, root, cfg["threshold_percentile"],
                                       cfg["threshold_factor"]),
              **s26.heldout_thresholds("step22", runs, cat, root, cfg["threshold_percentile"], cfg["threshold_factor"])}
        dual = pd.read_csv(runs["keep"] / "dual_maps" / f"index_{cat}.csv").query("split == 'test'") \
            .set_index("image_path")
        test = manifest[(manifest["category"] == cat) & (manifest["split"] == "test_public")].reset_index(drop=True)
        maps = {m: [] for m in args.methods}
        for _, r in test.iterrows():                     # pass 1: low-resolution continuous maps
            image = load_image(root / r["image_path"])
            if "b2" in args.methods:
                maps["b2"].append(s26.image_maps("b2", {"b2": runs["b2"]}, r, image, th, None, bin_args)[0])
            if "ours_gf" in args.methods:
                o = guided_filter(np.load(map_path(runs["ours"] / "maps", r)).astype(np.float32), image)
                maps["ours_gf"].append(o / th["ours_gf"])
            if "step22" in args.methods:
                maps["step22"].append(s26.image_maps("step22", runs, r, image, th, dual, bin_args)[0])
        groups = {"regular": test.index[test["lighting"] == "regular"].tolist(),
                  "shift_all": test.index[test["lighting"].str.startswith("shift")].tolist(),
                  "ALL": test.index.tolist()}
        acc = {(m, g): StreamingAuPro(tail_dense_thresholds(np.concatenate([maps[m][i].ravel() for i in idx])))
               for m in args.methods for g, idx in groups.items()}
        for i, r in test.iterrows():                     # pass 2: full-resolution PRO counts
            h, w = int(r["height"]), int(r["width"])
            gt = load_mask(root / r["mask_path"]) if r["mask_path"] else np.zeros((h, w), bool)
            for m in args.methods:
                full = resize_to(maps[m][i], (h, w), nearest=False)
                for g, idx in groups.items():
                    if i in idx:
                        acc[(m, g)].update(full, gt)
        for (m, g), a in acc.items():
            rows.append({"category": cat, "method": m, "lighting": g, "au_pro_005": a.compute(0.05)})
            print(f"{cat} {m:8s} {g:9s} AU-PRO {rows[-1]['au_pro_005']:.4f}", flush=True)
        pd.DataFrame(rows).to_csv(out / "aupro.csv", index=False)
    print(f"written {out / 'aupro.csv'}")


if __name__ == "__main__":
    main()
