"""Step 19: save the anomaly maps of the HELD-OUT NORMAL training images of a finished run.

Why: the SuperADD threshold is P95 of the pixel scores of the held-out 1/8 of the training images (every
8th image, i % 8 == 0) x 1.421. scripts/04 used those maps only to compute the number and did not keep
them. To post-process maps in new ways (scripts/20: per-image normalisation, edge-aware refinement,
fusion, lighting switch) we must apply the SAME rule to the post-processed maps, so we need the held-out
maps themselves. They are normal training images: no test data is involved (project plan rule 1).

Sanity check: P95 x factor of the recomputed maps must equal the run's saved SuperADD threshold; the
script prints both, so we know the bank was reloaded correctly and the held-out split is the same.

Usage: python scripts/19_heldout_maps.py RUN_DIR [--categories wallplugs ...]
Output: RUN_DIR/heldout_maps/<category>/<i>.npy (float16) + RUN_DIR/heldout_maps/<category>/index.csv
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
from src.data.io import load_image  # noqa: E402
from src.run_utils import PROJECT_ROOT, get_data_root, load_config  # noqa: E402


def heldout_rows(manifest: pd.DataFrame, cat: str, fraction: int) -> pd.DataFrame:
    """The held-out threshold images, in exactly the order DinoKnnDetector.fit() uses (manifest order)."""
    train = manifest[(manifest["category"] == cat) & (manifest["split"] == "train")].reset_index(drop=True)
    return train[train.index % fraction == 0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--categories", nargs="+", default=None)
    args = ap.parse_args()
    run = PROJECT_ROOT / args.run
    cfg = load_config(run / "config.yaml")
    root = get_data_root(cfg.get("data_root"))
    manifest = pd.read_csv(PROJECT_ROOT / cfg["manifest"], keep_default_na=False)
    saved = json.loads((run / "thresholds.json").read_text())
    cats = args.categories or [p.stem for p in sorted((run / "banks").glob("*.pt"))]
    for cat in cats:
        out = run / "heldout_maps" / cat
        if (out / "index.csv").exists():
            print(f"[skip] {run.name} {cat}: held-out maps exist", flush=True)
            continue
        t0 = time.time()
        det = DinoKnnDetector.load(run / "banks" / f"{cat}.pt")
        held = heldout_rows(manifest, cat, cfg["threshold_fraction"])
        out.mkdir(parents=True, exist_ok=True)
        scores = []
        for i, (_, r) in enumerate(held.iterrows()):
            m = det.predict(load_image(root / r["image_path"])).astype(np.float32)
            np.save(out / f"{i}.npy", m.astype(np.float16))
            scores.append(m.ravel())
        th = float(np.percentile(np.concatenate(scores), cfg["threshold_percentile"]) * cfg["threshold_factor"])
        pd.DataFrame({"i": range(len(held)), "image_path": held["image_path"].values}).to_csv(out / "index.csv",
                                                                                            index=False)
        print(f"{run.name} {cat}: {len(held)} held-out maps, threshold recomputed {th:.5f} vs saved "
              f"{saved[cat]['superadd']:.5f}, {time.time() - t0:.0f}s", flush=True)
        del det
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
