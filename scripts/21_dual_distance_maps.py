"""Step 21 (item #1, lighting attribution): dual-distance maps from a finished ORIGINAL-PRESERVING run (step 4).

Why: the step-4 bank stores, per layer, 100k patches under the ORIGINAL training light followed by 50k physically
relit patches. Scoring a test patch against each half separately gives two maps:
  orig  = how unusual the patch is for the real training images
  relit = how unusual it is for the same images under simulated light
A region that is unusual for the originals but normal for the relit copies is "explained by a plausible lighting
change" (verdict 'just lighting'); unusual for both = 'defect'; clipped pixels = 'cannot inspect' (scripts/22).
The share of tokens whose nearest patch is relit measures, without labels, how much an image's lighting changed.

Nothing is refitted: the saved banks are reloaded. Held-out NORMAL training images (i % 8 == 0, as in scripts/19)
are processed too, because every later threshold must come from normal training images only (project plan rule 1).
Sanity check: per image, the per-layer min of the two distances is exactly the run's ordinary map; the script
compares it with the saved map of the first test image of each category and stops if they differ.

Output: RUN/dual_maps/{orig,relit}/<cat>/<label>/<key>.npy (test, float16, same naming as RUN/maps)
        RUN/dual_maps/{orig,relit}/<cat>/heldout/<i>.npy, RUN/dual_maps/index_<cat>.csv (one row per image,
        incl. share_relit). Resumable: a finished category (index csv exists) is skipped; finished images too.
Usage: python scripts/21_dual_distance_maps.py RUN_DIR [--categories c ...] [--limit N]  (--limit: smoke test)
--split test_private / test_private_mixed (added 2026-12-10 for the server submission): only the test images of that
       split, no held-out images and no sanity check (those images have no saved map); the union map (= the run's
       ordinary map) is ALSO written to RUN/maps so scripts/26 finds it; index file index_<cat>_<split>.csv.
--save-union (added 2026-12-17, AeBAD-S): same for test_public, for a run made with scripts/04 --fit-only. Every test
       image is then scored once instead of twice. The first image is still scored both ways and compared.
"""
from __future__ import annotations

import argparse
import json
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

KINDS = ("orig", "relit")


def heldout_rows(manifest: pd.DataFrame, cat: str, fraction: int) -> pd.DataFrame:
    train = manifest[(manifest["category"] == cat) & (manifest["split"] == "train")].reset_index(drop=True)
    return train[train.index % fraction == 0]


def save_atomic(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + "_tmp.npy")
    np.save(tmp, arr.astype(np.float16))
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--categories", nargs="+", default=None)
    ap.add_argument("--split", default="test_public")
    ap.add_argument("--save-union", action="store_true", help="also write the ordinary maps of test_public")
    ap.add_argument("--limit", type=int, default=None, help="smoke test: only the first N test + N held-out images")
    args = ap.parse_args()
    run = PROJECT_ROOT / args.run
    cfg = load_config(run / "config.yaml")
    assert cfg.get("relit_bank"), "needs an original-preserving run (config relit_bank)"
    root = get_data_root(cfg.get("data_root"))
    manifest = pd.read_csv(PROJECT_ROOT / cfg["manifest"], keep_default_na=False)
    out = run / "dual_maps"
    cats = args.categories or [p.stem for p in sorted((run / "banks").glob("*.pt"))]
    for cat in cats:
        private = args.split != "test_public"
        index_file = out / f"index_{cat}{'_' + args.split if private else ''}{'_smoke' if args.limit else ''}.csv"
        if index_file.exists():
            print(f"[skip] {run.name} {cat}: dual maps exist", flush=True)
            continue
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        det = DinoKnnDetector.load(run / "banks" / f"{cat}.pt")
        test = manifest[(manifest["category"] == cat) & (manifest["split"] == args.split)]
        held = heldout_rows(manifest, cat, cfg["threshold_fraction"])
        if private:
            held = held.iloc[:0]            # held-out maps exist already (test_public pass)
        if args.limit:
            test, held = test.head(args.limit), held.head(args.limit)
        share_file = out / f"share_{cat}.json"                 # share_relit per finished image (resume)
        shares = json.loads(share_file.read_text()) if share_file.exists() else {}
        jobs = [("test", r["image_path"], r["label"], r["lighting"], {k: map_path(out / k, r, for_writing=True)
                                                                      for k in KINDS}, r)
                for _, r in test.iterrows()]
        jobs += [("heldout", r["image_path"], "good", "train", {k: out / k / cat / "heldout" / f"{i}.npy"
                                                                for k in KINDS}, None)
                 for i, (_, r) in enumerate(held.iterrows())]
        checked = private                   # private images have no saved map to compare with
        rows = []
        for split, img_path, label, lighting, paths, r in jobs:
            union_path = map_path(run / "maps", r, for_writing=True) if private or (
                args.save_union and split == "test") else None
            if args.save_union and split == "test" and not checked and not union_path.exists():
                save_atomic(union_path, det.predict(load_image(root / img_path)))     # ordinary route, for the check
            done = all(p.exists() for p in paths.values()) and img_path in shares and (
                union_path is None or union_path.exists())
            if not done or (split == "test" and not checked):
                pred = det.predict_split(load_image(root / img_path))
                if split == "test" and not checked:          # union of the two halves == the run's own map
                    saved = np.load(map_path(run / "maps", r)).astype(np.float32)
                    diff = float(np.abs(pred["union"] - saved).max())
                    print(f"{cat}: sanity check union vs saved map, max |diff| {diff:.2e} "
                          f"(map max {saved.max():.4f})", flush=True)
                    if diff > 1e-3 * max(float(saved.max()), 1e-6) + 1e-4:
                        raise SystemExit(f"[FAIL] {cat}: dual maps do not reproduce the saved map")
                    checked = True
                if not done:
                    for k in KINDS:
                        save_atomic(paths[k], pred[k])
                    if union_path is not None and not union_path.exists():
                        save_atomic(union_path, pred["union"])
                    shares[img_path] = float(pred["share_relit"])
                    share_file.write_text(json.dumps(shares))
            rows.append({"split": split, "image_path": img_path, "label": label, "lighting": lighting,
                         "orig_path": str(paths["orig"].relative_to(run)),
                         "relit_path": str(paths["relit"].relative_to(run)), "share_relit": shares[img_path]})
        pd.DataFrame(rows).to_csv(index_file, index=False)
        d = pd.DataFrame(rows)
        t = d[d.split == "test"]
        print(f"{run.name} {cat}: {len(t)} test + {len(d) - len(t)} held-out images, share of tokens matched "
              f"to relit patches: held-out {d[d.split == 'heldout'].share_relit.mean():.3f}, "
              f"test regular {t[t.lighting == 'regular'].share_relit.mean():.3f}, "
              f"test shift {t[t.lighting.str.startswith('shift')].share_relit.mean():.3f}; "
              f"peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.2f} GB, {time.time() - t0:.0f}s", flush=True)
        del det
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
