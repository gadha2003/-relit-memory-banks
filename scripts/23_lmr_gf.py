"""Step 23: guided-filter SegF1 of the four lighting-matched-retrieval maps (docs/prereg_lmr.md), from saved maps.

Why: the pre-registered LMR criterion compares variants AFTER the guided filter (r=4, eps=0.01, fixed 2026-12-06),
exactly like ours_gf. For each run and variant (orig, keep8, matched, allbins): guided-filter the held-out normal
maps (saved by scripts/04 under variants/<v>/heldout_maps) -> threshold = P95 x 1.421 -> guided-filter and binarise
each test map (SuperADD binarisation) -> TP/FP/FN at full resolution. No test labels are used except for scoring.

Output: <out>/<v>_gf/per_image_<cat>.csv (scripts/15 format) and <out>/summary.csv.
Usage: python scripts/23_lmr_gf.py RUN_DIR [RUN_DIR ...]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baselines.postprocess import binarize  # noqa: E402
from src.data.io import load_image, load_mask  # noqa: E402
from src.eval.evaluate import map_path  # noqa: E402
from src.eval.metrics import f1_from_counts, resize_to, seg_counts  # noqa: E402
from src.run_utils import PROJECT_ROOT, get_data_root, load_config, make_run_dir  # noqa: E402
from src.verify.map_refine import guided_filter  # noqa: E402

VARIANTS = ["orig", "keep8", "matched", "allbins"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    args = ap.parse_args()
    out, log = make_run_dir("lmr_gf_vits14", {"runs": args.runs, "variants": VARIANTS, "prereg": "docs/prereg_lmr.md"})
    rows = []
    for run_s in args.runs:
        run = PROJECT_ROOT / run_s
        cfg = load_config(run / "config.yaml")
        root = get_data_root(cfg.get("data_root"))
        manifest = pd.read_csv(PROJECT_ROOT / cfg["manifest"], keep_default_na=False)
        bin_args = (cfg["closing_radius"], cfg["closing_angles"], cfg["closing_lower_factor"], cfg["binary_erosion"])
        for cat in cfg["categories"]:
            test = manifest[(manifest["category"] == cat) & (manifest["split"] == "test_public")]
            idx = pd.read_csv(run / "variants" / "matched" / "heldout_maps" / cat / "index.csv")
            held_imgs = [load_image(root / p) for p in idx["image_path"]]
            th = {}
            for v in VARIANTS:
                hd = run / "variants" / v / "heldout_maps" / cat
                m = [guided_filter(np.load(hd / f"{i}.npy").astype(np.float32), im) for i, im in zip(idx["i"], held_imgs)]
                th[v] = float(np.percentile(np.concatenate([x.ravel() for x in m]), cfg["threshold_percentile"])
                              * cfg["threshold_factor"])
            del held_imgs
            log.info("%s %s: gf thresholds %s", run.name, cat, {k: round(x, 5) for k, x in th.items()})
            recs = {v: [] for v in VARIANTS}
            for _, r in test.iterrows():
                image = load_image(root / r["image_path"])
                h, w = int(r["height"]), int(r["width"])
                gt = load_mask(root / r["mask_path"]) if r["mask_path"] else np.zeros((h, w), bool)
                base = {"image_path": r["image_path"], "label": r["label"], "lighting": r["lighting"],
                        "scene": f"{r['label']}_{int(r['scene_id']):03d}"}
                for v in VARIANTS:
                    m = guided_filter(np.load(map_path(run / "variants" / v / "maps", r)).astype(np.float32), image)
                    b = binarize(m, th[v], *bin_args)
                    tp, fp, fn = seg_counts(resize_to(b, (h, w), nearest=True).astype(bool), gt)
                    recs[v].append({**base, "score": float(m.max()), "tp_superadd": tp, "fp_superadd": fp,
                                    "fn_superadd": fn})
            for v in VARIANTS:
                vd = out / f"{v}_gf"
                vd.mkdir(exist_ok=True)
                d = pd.DataFrame(recs[v])
                d.to_csv(vd / f"per_image_{cat}.csv", index=False)
                for g, sel in {"regular": d["lighting"] == "regular", "shift_all": d["lighting"].str.startswith("shift"),
                               "ALL": d["lighting"].notna()}.items():
                    tp, fp, fn = (int(d.loc[sel, f"{x}_superadd"].sum()) for x in ("tp", "fp", "fn"))
                    rows.append({"category": cat, "variant": f"{v}_gf", "lighting": g,
                                 "seg_f1": f1_from_counts(tp, fp, fn), "precision": tp / max(tp + fp, 1),
                                 "recall": tp / max(tp + fn, 1), "threshold": th[v]})
            pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    s = pd.DataFrame(rows)
    log.info("\n%s", s.pivot_table(index=["category", "lighting"], columns="variant", values="seg_f1")
             .round(3)[[f"{v}_gf" for v in VARIANTS]].to_string())
    log.info("saved %s", out)


if __name__ == "__main__":
    main()
