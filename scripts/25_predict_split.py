"""Step 25: anomaly maps of a finished run for another split (test_private / test_private_mixed), no refit.

Why: the official server scores test_private (regular light) and test_private_mixed (random seen/unseen light).
Their labels are hidden from us, so they are the clean test of a FROZEN method. The saved memory bank of each
category is reloaded (scripts/04 saved it, save_bank: true) and only predict() runs: same code, same bank, same
settings as the test_public maps. For an original-preserving (keep) run use scripts/21 --split instead: it also
writes the dual maps step 22 needs.

Output: RUN/maps/<cat>/unknown/<key>.npy (float16, same naming as the test_public maps). Resumable per image.
Usage: python scripts/25_predict_split.py RUN_DIR --split test_private [--categories c ...] [--limit N]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baselines.b2_dino_knn import DinoKnnDetector  # noqa: E402
from src.data.io import load_image  # noqa: E402
from src.eval.evaluate import map_path  # noqa: E402
from src.run_utils import PROJECT_ROOT, get_data_root, load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--split", required=True, choices=["test_private", "test_private_mixed"])
    ap.add_argument("--categories", nargs="+", default=None)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: only the first N images")
    args = ap.parse_args()
    run = PROJECT_ROOT / args.run
    cfg = load_config(run / "config.yaml")
    root = get_data_root(cfg.get("data_root"))
    manifest = pd.read_csv(PROJECT_ROOT / cfg["manifest"], keep_default_na=False)
    cats = args.categories or [p.stem for p in sorted((run / "banks").glob("*.pt"))]
    for cat in cats:
        rows = manifest[(manifest["category"] == cat) & (manifest["split"] == args.split)]
        if args.limit:
            rows = rows.head(args.limit)
        todo = [r for _, r in rows.iterrows() if not map_path(run / "maps", r).exists()]
        if not todo:
            print(f"[skip] {run.name} {cat} {args.split}: all {len(rows)} maps exist", flush=True)
            continue
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        det = DinoKnnDetector.load(run / "banks" / f"{cat}.pt")
        for r in todo:
            p = map_path(run / "maps", r, for_writing=True)
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(p.stem + "_tmp.npy")
            np.save(tmp, det.predict(load_image(root / r["image_path"])).astype(np.float16))
            os.replace(tmp, p)
        print(f"{run.name} {cat} {args.split}: {len(todo)} maps, peak VRAM "
              f"{torch.cuda.max_memory_allocated() / 1e9:.2f} GB, {time.time() - t0:.0f}s", flush=True)
        del det
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
