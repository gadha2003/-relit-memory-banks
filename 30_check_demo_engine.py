"""Step 30: check that the demo app's LIVE result equals the scored runs (a correctness check, not an experiment).

For a few test_public images: live B2 and full-method masks must give (almost) the same TP/FP/FN counts as the saved
per-image files, and the same Accept / Reject / Retake as scripts/27. GPU rounding may move single pixels, so the
check allows a difference of 0.1% of the image's pixels.
Usage: python scripts/30_check_demo_engine.py --categories walnuts wallplugs [--per-lighting 1]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.engine import ROOT, Inspector  # noqa: E402
from src.data.io import load_image, load_mask  # noqa: E402
from src.eval.metrics import resize_to, seg_counts  # noqa: E402
from src.run_utils import get_data_root  # noqa: E402

SAVED = {"b2": ROOT / "results/20261207-0017_segf1_variants_vitl14_v2/b2",
         "ours": ROOT / "results/20261209-1017_adaptive_verdicts_vitl14/adaptive_jl_ci"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", nargs="+", required=True)
    ap.add_argument("--per-lighting", type=int, default=1, help="defective images checked per lighting condition")
    ap.add_argument("--lightings", nargs="+", default=None, help="only these lighting conditions (default: all)")
    args = ap.parse_args()
    data, man = get_data_root(), pd.read_csv(ROOT / "results/manifest.csv", keep_default_na=False)
    image_level = sorted((ROOT / "results").glob("*_image_level_vitl14"))[-1]
    ins, bad = Inspector(), 0
    for cat in args.categories:
        t0 = time.time()
        ins.load(cat)
        print(f"{cat}: loaded in {time.time() - t0:.0f}s", flush=True)
        saved = {k: pd.read_csv(d / f"per_image_{cat}.csv").set_index("image_path") for k, d in SAVED.items()}
        dec = {k: pd.read_csv(image_level / m / f"per_image_{cat}.csv").set_index("image_path")["decision"]
               for k, m in (("b2", "b2"), ("ours", "step22"))}
        rows = man[(man.category == cat) & (man.split == "test_public")]
        if args.lightings:
            rows = rows[rows.lighting.isin(args.lightings)]
        rows = rows.groupby(["label", "lighting"]).head(args.per_lighting)
        for _, r in rows.iterrows():
            t0 = time.time()
            image = load_image(data / r.image_path)
            res = ins.inspect(image)
            dt = time.time() - t0
            hw = image.shape[:2]
            gt = load_mask(data / r.mask_path) if r.mask_path else np.zeros(hw, bool)
            good = np.array([True] + [x.verdict != "defect" for x in res.regions])     # label -> counts as normal
            masks = {"b2": res.b2_mask, "ours": ~good[res.labels]}
            live_dec = {"b2": res.b2_decision, "ours": res.decision}
            msg, ok = [], True
            for k, m in masks.items():
                live = np.array(seg_counts(resize_to(m, hw, nearest=True).astype(bool), gt))
                ref = saved[k].loc[r.image_path, ["tp_superadd", "fp_superadd", "fn_superadd"]].to_numpy(int)
                off = int(np.abs(live - ref).max())
                ok &= off <= 1e-3 * hw[0] * hw[1]
                msg.append(f"{k} max count diff {off}")
                same = live_dec[k].split()[0].lower() == dec[k][r.image_path]
                ok &= same
                msg.append(f"{live_dec[k]}{'' if same else ' != saved ' + dec[k][r.image_path]}")
            bad += not ok
            print(f"  {'ok  ' if ok else 'DIFF'} {r.image_path} {dt:.1f}s | " + " | ".join(msg), flush=True)
        print(f"  peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)
    print("DEMO ENGINE OK" if not bad else f"DEMO ENGINE: {bad} image(s) differ")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
