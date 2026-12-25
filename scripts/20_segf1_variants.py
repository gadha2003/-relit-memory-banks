"""Step 20: cheap SegF1 fixes on SAVED maps of a B2 run and our run (same backbone), no new features.

Variants (src/verify/map_refine.py explains each):
  b2, ours            unchanged maps (sanity check: must reproduce the runs' own SegF1)
  fused               mean of the two maps, each divided by its own held-out P95 ("units of normal level")
  switch              lighting switch: B2 map if the image's lighting looks like training, else our map
                      (gate = image lighting descriptor, src/verify/map_refine.py)
  switchB, switchB_gf lighting switch with a different gate: the median of the B2 map ("B2's normal floor").
                      Changed light raises B2's score everywhere, so a floor above every held-out normal
                      image's floor means "lighting changed" -> our map (switchB_gf: our refined map)
  b2_gf, ours_gf      edge-aware refinement with a guided filter
  (per-image normalisation was tested 2026-12-07 on ViT-L and failed; removed from the default list)
Every variant gets the SAME threshold rule as the runs: P95 of the variant's scores on the held-out normal
training images (scripts/19) x 1.421, then SuperADD binarisation, counts at full resolution.
Both switch thresholds (tau, tau_b) = the largest gate value among the held-out NORMAL training images (all
of them under training light), so every training-like image goes to B2. Reference = median descriptor of the
memory (non-held-out) training images. Nothing here looks at test labels or is tuned on test_public.

Output per variant: <out>/<variant>/per_image_<cat>.csv (same columns as scripts/04, rule 'superadd'), so
scripts/15_paired_compare.py works on any two variant folders; <out>/summary.csv; <out>/gate_<cat>.csv.

Usage: python scripts/20_segf1_variants.py --categories wallplugs ... [--out results/<existing dir>]
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baselines.postprocess import binarize  # noqa: E402
from src.data.io import load_image, load_mask  # noqa: E402
from src.eval.evaluate import map_path  # noqa: E402
from src.eval.metrics import f1_from_counts, resize_to, seg_counts  # noqa: E402
from src.run_utils import PROJECT_ROOT, get_data_root, load_config, make_run_dir  # noqa: E402
from src.verify.map_refine import guided_filter, lighting_descriptor, lighting_distance  # noqa: E402

VARIANTS = ["b2", "ours", "b2_gf", "ours_gf", "fused", "switch", "switchB", "switchB_gf"]


def find_run(name: str) -> Path:
    hits = sorted(glob.glob(str(PROJECT_ROOT / "results" / f"20??????-????_{name}")))
    if not hits:
        raise FileNotFoundError(name)
    return Path(hits[-1])


def base_maps(b2: np.ndarray, ours: np.ndarray, image: np.ndarray) -> dict[str, np.ndarray]:
    """All single-run map versions that do not need the held-out P95 yet."""
    return {"b2": b2, "ours": ours, "b2_gf": guided_filter(b2, image), "ours_gf": guided_filter(ours, image)}


def combine(m: dict[str, np.ndarray], p95: dict[str, float], use_ours: bool, use_ours_b: bool) -> dict[str, np.ndarray]:
    """Add the two-run variants; p95 holds each single-run version's held-out P95 (maps in units of normal level)."""
    m = dict(m)
    b2n = m["b2"] / p95["b2"]
    m["fused"] = 0.5 * (b2n + m["ours"] / p95["ours"])
    m["switch"] = m["ours"] / p95["ours"] if use_ours else b2n
    m["switchB"] = m["ours"] / p95["ours"] if use_ours_b else b2n
    m["switchB_gf"] = m["ours_gf"] / p95["ours_gf"] if use_ours_b else b2n
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--b2-name", default="b2_vitl14")
    ap.add_argument("--ours-name", default="b2_vitl14_relight_illumnorm")
    ap.add_argument("--categories", nargs="+", required=True)
    ap.add_argument("--out", default=None, help="existing output dir to continue (finished categories skipped)")
    ap.add_argument("--b2-run", default=None, help="one multi-category B2 run dir (instead of --b2-name)")
    ap.add_argument("--ours-run", default=None, help="one multi-category run dir of ours (instead of --ours-name)")
    ap.add_argument("--tag", default=None, help="output folder suffix")
    args = ap.parse_args()
    first = PROJECT_ROOT / args.ours_run if args.ours_run else find_run(f"{args.ours_name}_{args.categories[0]}")
    cfg = load_config(first / "config.yaml")
    root = get_data_root(cfg.get("data_root"))
    manifest = pd.read_csv(PROJECT_ROOT / cfg["manifest"], keep_default_na=False)
    if args.out:
        out = PROJECT_ROOT / args.out
    else:
        out, _ = make_run_dir("segf1_variants_" + (args.tag or args.b2_name.removeprefix("b2_")),
                              {"b2_name": args.b2_name, "ours_name": args.ours_name, "variants": VARIANTS, **cfg})
    bin_args = (cfg["closing_radius"], cfg["closing_angles"], cfg["closing_lower_factor"], cfg["binary_erosion"])
    factor, pct = cfg["threshold_factor"], cfg["threshold_percentile"]
    summary_file = out / "summary.csv"
    summary = pd.read_csv(summary_file) if summary_file.exists() else pd.DataFrame()

    for cat in args.categories:
        if not summary.empty and cat in set(summary["category"]):
            print(f"[skip] {cat}", flush=True)
            continue
        t0 = time.time()
        rb = PROJECT_ROOT / args.b2_run if args.b2_run else find_run(f"{args.b2_name}_{cat}")
        ro = PROJECT_ROOT / args.ours_run if args.ours_run else find_run(f"{args.ours_name}_{cat}")
        train = manifest[(manifest["category"] == cat) & (manifest["split"] == "train")].reset_index(drop=True)
        frac = cfg["threshold_fraction"]
        # --- lighting reference (memory images) and switch threshold (held-out images), training data only
        ref = np.median(np.stack([lighting_descriptor(load_image(root / p))
                                  for p in train.loc[train.index % frac != 0, "image_path"]]), 0)
        idx = pd.read_csv(rb / "heldout_maps" / cat / "index.csv")
        assert (idx["image_path"].values == pd.read_csv(ro / "heldout_maps" / cat / "index.csv")["image_path"].values).all()
        held_imgs = [load_image(root / p) for p in idx["image_path"]]
        tau = max(lighting_distance(lighting_descriptor(im), ref) for im in held_imgs)
        # --- held-out P95 of every single-run version, then of the two-run versions
        held = [base_maps(np.load(rb / "heldout_maps" / cat / f"{i}.npy").astype(np.float32),
                          np.load(ro / "heldout_maps" / cat / f"{i}.npy").astype(np.float32), im)
                for i, im in zip(idx["i"], held_imgs)]
        del held_imgs
        p95 = {k: float(np.percentile(np.concatenate([h[k].ravel() for h in held]), pct)) for k in held[0]}
        tau_b = max(float(np.median(h["b2"])) for h in held)          # B2-floor gate threshold
        held2 = [combine(h, p95, False, False) for h in held]         # every held-out image is training-like
        for k in ("fused", "switch", "switchB", "switchB_gf"):
            p95[k] = float(np.percentile(np.concatenate([h[k].ravel() for h in held2]), pct))
        del held, held2
        th = {v: p95[v] * factor for v in VARIANTS}
        saved_b2 = json.loads((rb / "thresholds.json").read_text())[cat]["superadd"]
        saved_ours = json.loads((ro / "thresholds.json").read_text())[cat]["superadd"]
        print(f"{cat}: tau {tau:.4f}, tau_b {tau_b:.5f}; threshold b2 {th['b2']:.5f} (run {saved_b2:.5f}), "
              f"ours {th['ours']:.5f} (run {saved_ours:.5f})", flush=True)

        # --- test images
        test = manifest[(manifest["category"] == cat) & (manifest["split"] == "test_public")]
        recs = {v: [] for v in VARIANTS}
        gate = []
        for _, r in test.iterrows():
            image = load_image(root / r["image_path"])
            dist = lighting_distance(lighting_descriptor(image), ref)
            use_ours = dist > tau
            bm = base_maps(np.load(map_path(rb / "maps", r)).astype(np.float32),
                           np.load(map_path(ro / "maps", r)).astype(np.float32), image)
            floor = float(np.median(bm["b2"]))
            use_ours_b = floor > tau_b
            gate.append({"image_path": r["image_path"], "lighting": r["lighting"], "distance": dist,
                         "tau": tau, "uses_ours": use_ours, "b2_floor": floor, "tau_b": tau_b,
                         "uses_ours_b": use_ours_b})
            m = combine(bm, p95, use_ours, use_ours_b)
            h, w = int(r["height"]), int(r["width"])
            gt = load_mask(root / r["mask_path"]) if r["mask_path"] else np.zeros((h, w), bool)
            base = {"image_path": r["image_path"], "label": r["label"], "lighting": r["lighting"],
                    "scene": f"{r['label']}_{int(r['scene_id']):03d}"}
            for v in VARIANTS:
                b = binarize(m[v], th[v], *bin_args)
                tp, fp, fn = seg_counts(resize_to(b, (h, w), nearest=True).astype(bool), gt)
                recs[v].append({**base, "score": float(m[v].max()), "tp_superadd": tp, "fp_superadd": fp,
                                "fn_superadd": fn})
        pd.DataFrame(gate).to_csv(out / f"gate_{cat}.csv", index=False)
        rows = []
        for v in VARIANTS:
            (out / v).mkdir(exist_ok=True)
            d = pd.DataFrame(recs[v])
            d.to_csv(out / v / f"per_image_{cat}.csv", index=False)
            groups = {"regular": d["lighting"] == "regular", "shift_all": d["lighting"].str.startswith("shift"),
                      "ALL": d["lighting"].notna()}
            for g, sel in groups.items():
                s = d[sel]
                tp, fp, fn = (int(s[f"{k}_superadd"].sum()) for k in ("tp", "fp", "fn"))
                rows.append({"category": cat, "variant": v, "lighting": g, "seg_f1": f1_from_counts(tp, fp, fn),
                             "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
                             "threshold": th[v]})
        summary = pd.concat([summary, pd.DataFrame(rows)], ignore_index=True)
        summary.to_csv(summary_file, index=False)
        gd = pd.DataFrame(gate)
        print(pd.DataFrame(rows).pivot(index="variant", columns="lighting", values="seg_f1").loc[VARIANTS]
              .round(3).to_string(), flush=True)
        reg, sh = gd[gd.lighting == "regular"], gd[gd.lighting.str.startswith("shift")]
        print(f"share routed to ours  descriptor gate: regular {reg.uses_ours.mean():.2f} shift {sh.uses_ours.mean():.2f}"
              f" | B2-floor gate: regular {reg.uses_ours_b.mean():.2f} shift {sh.uses_ours_b.mean():.2f}; "
              f"{time.time() - t0:.0f}s", flush=True)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
