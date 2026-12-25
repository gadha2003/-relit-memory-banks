"""Step 22: severity-adaptive map + per-region verdicts (defect / just lighting / cannot inspect) from saved maps.

The rule was fixed in docs/prereg_step22.md BEFORE this script was run; read that first. In short:
  Idea 1 ("adaptive"): per image, the share of tokens matched to RELIT bank patches (scripts/21) measures how
     much the lighting changed. Above the largest share seen on held-out NORMAL training images -> use our
     relit-bank map (ours_gf), otherwise the original-preserving map (keep_gf). Each map keeps its own threshold.
  Idea 2 (verdicts): every connected region of the adaptive binary mask gets
     cannot inspect - more than half of its pixels are dark-clipped (camera saw nothing; constants of scripts/17)
     just lighting - the relit-only map never crosses its own threshold inside the region (the change is fully
                     explained by physically relit training patches)
     real defect   - everything else.
Every threshold comes from held-out normal training images (project plan rule 1); test labels are used only to score.

Output: <out>/<variant>/per_image_<cat>.csv (scripts/15 format), <out>/summary.csv (SegF1 per variant x lighting),
        <out>/regions_<cat>.csv (one row per region: verdict, size, GT overlap), <out>/trust.csv,
        <out>/gate_<cat>.csv (share_relit, tau_s, route per image).
--cell-abstain (EXPLORATORY, added 2026-12-10 after the pre-registered run; not part of docs/prereg_step22.md):
        also blank, before binarisation, every map cell whose dark-clipped share > 0.5 (method A, scripts/17), on
        both guided-filtered maps. Thresholds unchanged (as in scripts/17). Variant names get the suffix "_A".
Usage: python scripts/22_adaptive_verdicts.py --categories wallplugs ... [--out results/<existing dir>] [--cell-abstain]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baselines.postprocess import binarize  # noqa: E402
from src.data.io import load_image, load_mask  # noqa: E402
from src.eval.evaluate import map_path  # noqa: E402
from src.eval.metrics import f1_from_counts, resize_to, seg_counts  # noqa: E402
from src.run_utils import PROJECT_ROOT, get_data_root, load_config, make_run_dir  # noqa: E402
from src.verify.clipping import clipping_masks  # noqa: E402
from src.verify.map_refine import guided_filter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from importlib import import_module  # noqa: E402

find_run = import_module("20_segf1_variants").find_run


def run_for(name: str, cat: str) -> Path:
    """Run folder of category `cat`: per-category runs are called <config name>_<cat>; older runs (ViT-S RobustAD /
    corruption suite) hold all categories in one folder called <config name>."""
    try:
        return find_run(f"{name}_{cat}")
    except FileNotFoundError:
        return find_run(name)

CLIP_LOW, TAU_CLIP = 5, 0.5          # scripts/17 constants (fixed 2026-12-04)
VARIANTS = ["keep_gf", "ours_gf", "adaptive", "adaptive_jl", "adaptive_jl_ci"]
VERDICTS = ["defect", "just_lighting", "cannot_inspect"]


def p95(maps: list[np.ndarray], pct: float) -> float:
    return float(np.percentile(np.concatenate([m.ravel() for m in maps]), pct))


def dark_share(image: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    """Per map cell: share of its pixels that are dark-clipped (any channel <= CLIP_LOW)."""
    low, _ = clipping_masks(image, CLIP_LOW, 255)
    return cv2.resize(low.astype(np.float32), (hw[1], hw[0]), interpolation=cv2.INTER_AREA)


def region_verdicts(mask: np.ndarray, dark: np.ndarray, relit: np.ndarray, th_relit: float
                    ) -> tuple[np.ndarray, list[str]]:
    """Label 8-connected regions of `mask`; return the label image and one verdict per region (label i+1)."""
    n, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    verdicts = []
    for i in range(1, n):
        sel = labels == i
        if dark[sel].mean() > TAU_CLIP:
            verdicts.append("cannot_inspect")
        elif relit[sel].max() < th_relit:
            verdicts.append("just_lighting")
        else:
            verdicts.append("defect")
    return labels, verdicts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep-name", default="b2_vitl14_relight_illumnorm_keep")
    ap.add_argument("--ours-name", default="b2_vitl14_relight_illumnorm")
    ap.add_argument("--categories", nargs="+", required=True)
    ap.add_argument("--out", default=None, help="existing output dir to continue (finished categories skipped)")
    ap.add_argument("--tag", default="vitl14", help="output folder name: adaptive_verdicts_<tag>")
    ap.add_argument("--cell-abstain", action="store_true", help="EXPLORATORY: method A cell blanking before binarising")
    args = ap.parse_args()
    cfg = load_config(run_for(args.keep_name, args.categories[0]) / "config.yaml")
    root = get_data_root(cfg.get("data_root"))
    manifest = pd.read_csv(PROJECT_ROOT / cfg["manifest"], keep_default_na=False)
    out = PROJECT_ROOT / args.out if args.out else make_run_dir(
        "adaptive_verdicts_" + args.tag + ("_cellA" if args.cell_abstain else ""), {"cell_abstain": args.cell_abstain,"keep_name": args.keep_name, "ours_name": args.ours_name,
                                     "variants": VARIANTS, "clip_low": CLIP_LOW, "tau_clip": TAU_CLIP,
                                     "prereg": "docs/prereg_step22.md", **cfg})[0]
    bin_args = (cfg["closing_radius"], cfg["closing_angles"], cfg["closing_lower_factor"], cfg["binary_erosion"])
    factor, pct = cfg["threshold_factor"], cfg["threshold_percentile"]
    summary_file = out / "summary.csv"
    summary = pd.read_csv(summary_file) if summary_file.exists() else pd.DataFrame()

    for cat in args.categories:
        if not summary.empty and cat in set(summary["category"]):
            print(f"[skip] {cat}", flush=True)
            continue
        t0 = time.time()
        rk, ro = run_for(args.keep_name, cat), run_for(args.ours_name, cat)
        dual = pd.read_csv(rk / "dual_maps" / f"index_{cat}.csv")
        idx = pd.read_csv(rk / "heldout_maps" / cat / "index.csv")
        assert (idx["image_path"].values == pd.read_csv(ro / "heldout_maps" / cat / "index.csv")["image_path"].values).all()
        dh = dual[dual.split == "heldout"].reset_index(drop=True)
        assert (dh["image_path"].values == idx["image_path"].values).all(), "held-out order differs"

        # --- thresholds and gate, held-out normal training images only
        kg, og, rel = [], [], []
        for i, p in zip(idx["i"], idx["image_path"]):
            im = load_image(root / p)
            kg.append(guided_filter(np.load(rk / "heldout_maps" / cat / f"{i}.npy").astype(np.float32), im))
            og.append(guided_filter(np.load(ro / "heldout_maps" / cat / f"{i}.npy").astype(np.float32), im))
            rel.append(np.load(rk / dh.loc[i, "relit_path"]).astype(np.float32))
        th = {"keep_gf": p95(kg, pct) * factor, "ours_gf": p95(og, pct) * factor, "relit": p95(rel, pct) * factor}
        tau_s = float(dh["share_relit"].max())
        del kg, og, rel
        print(f"{cat}: tau_s {tau_s:.4f}; thresholds keep_gf {th['keep_gf']:.5f}, ours_gf {th['ours_gf']:.5f}, "
              f"relit-only {th['relit']:.5f}", flush=True)

        # --- test images
        dt = dual[dual.split == "test"].set_index("image_path")
        test = manifest[(manifest["category"] == cat) & (manifest["split"] == "test_public")]
        recs = {v: [] for v in VARIANTS}
        gate, regions = [], []
        for _, r in test.iterrows():
            image = load_image(root / r["image_path"])
            k = guided_filter(np.load(map_path(rk / "maps", r)).astype(np.float32), image)
            o = guided_filter(np.load(map_path(ro / "maps", r)).astype(np.float32), image)
            relit = np.load(rk / dt.loc[r["image_path"], "relit_path"]).astype(np.float32)
            s = float(dt.loc[r["image_path"], "share_relit"])
            dark = dark_share(image, k.shape)
            if args.cell_abstain:                      # method A: cells the camera saw as black are not judged
                k, o = np.where(dark > TAU_CLIP, 0.0, k), np.where(dark > TAU_CLIP, 0.0, o)
            routed = s > tau_s
            masks = {"keep_gf": binarize(k, th["keep_gf"], *bin_args), "ours_gf": binarize(o, th["ours_gf"], *bin_args)}
            masks["adaptive"] = masks["ours_gf"] if routed else masks["keep_gf"]
            labels, verdicts = region_verdicts(masks["adaptive"], dark, relit, th["relit"])
            vmap = np.array(["none"] + verdicts)[labels]
            masks["adaptive_jl"] = masks["adaptive"] & (vmap != "just_lighting")
            masks["adaptive_jl_ci"] = masks["adaptive_jl"] & (vmap != "cannot_inspect")

            h, w = int(r["height"]), int(r["width"])
            gt = load_mask(root / r["mask_path"]) if r["mask_path"] else np.zeros((h, w), bool)
            gt_small = resize_to(gt, k.shape, nearest=True).astype(bool)
            for i, v in enumerate(verdicts):
                sel = labels == i + 1
                regions.append({"image_path": r["image_path"], "lighting": r["lighting"], "verdict": v,
                                "area": int(sel.sum()), "gt_overlap": int((sel & gt_small).sum())})
            gate.append({"image_path": r["image_path"], "lighting": r["lighting"], "share_relit": s,
                         "tau_s": tau_s, "uses_ours": routed, "gt_px": int(gt_small.sum()),
                         "gt_px_jl": int((gt_small & (vmap == "just_lighting")).sum()),
                         "gt_px_ci": int((gt_small & (vmap == "cannot_inspect")).sum())})
            base = {"image_path": r["image_path"], "label": r["label"], "lighting": r["lighting"],
                    "scene": f"{r['label']}_{int(r['scene_id']):03d}"}
            for v in VARIANTS:
                tp, fp, fn = seg_counts(resize_to(masks[v], (h, w), nearest=True).astype(bool), gt)
                score = float((o if (v == "ours_gf" or (v != "keep_gf" and routed)) else k).max())
                recs[v].append({**base, "score": score, "tp_superadd": tp, "fp_superadd": fp, "fn_superadd": fn})

        pd.DataFrame(gate).to_csv(out / f"gate_{cat}.csv", index=False)
        pd.DataFrame(regions, columns=["image_path", "lighting", "verdict", "area", "gt_overlap"]).to_csv(
            out / f"regions_{cat}.csv", index=False)
        rows = []
        for v in VARIANTS:
            (out / v).mkdir(exist_ok=True)
            d = pd.DataFrame(recs[v])
            d.to_csv(out / v / f"per_image_{cat}.csv", index=False)
            for g, sel in {"regular": d["lighting"] == "regular", "shift_all": d["lighting"].str.startswith("shift"),
                           "ALL": d["lighting"].notna()}.items():
                tp, fp, fn = (int(d.loc[sel, f"{x}_superadd"].sum()) for x in ("tp", "fp", "fn"))
                rows.append({"category": cat, "variant": v, "lighting": g, "seg_f1": f1_from_counts(tp, fp, fn),
                             "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
                             "threshold": th.get(v, float("nan"))})
        summary = pd.concat([summary, pd.DataFrame(rows)], ignore_index=True)
        summary.to_csv(summary_file, index=False)
        gd = pd.DataFrame(gate)
        print(pd.DataFrame(rows).pivot(index="variant", columns="lighting", values="seg_f1").loc[VARIANTS]
              .round(3).to_string(), flush=True)
        rg = pd.DataFrame(regions, columns=["verdict"])
        print(f"routed to ours_gf: regular {gd[gd.lighting == 'regular'].uses_ours.mean():.2f}, shift "
              f"{gd[gd.lighting.str.startswith('shift')].uses_ours.mean():.2f}; regions "
              f"{rg.verdict.value_counts().to_dict()}; {time.time() - t0:.0f}s", flush=True)

    # --- trust metrics over all finished categories
    trust = []
    for cat in sorted(set(summary["category"])):
        rg, gd = pd.read_csv(out / f"regions_{cat}.csv"), pd.read_csv(out / f"gate_{cat}.csv")
        for g in ("regular", "shift_all", "ALL"):
            sr = rg if g == "ALL" else rg[rg.lighting.str.startswith("shift")] if g == "shift_all" else rg[rg.lighting == g]
            sg = gd if g == "ALL" else gd[gd.lighting.str.startswith("shift")] if g == "shift_all" else gd[gd.lighting == g]
            jl = sr[sr.verdict == "just_lighting"]
            trust.append({"category": cat, "lighting": g, **{f"n_{v}": int((sr.verdict == v).sum()) for v in VERDICTS},
                          "jl_precision": float((jl.gt_overlap == 0).mean()) if len(jl) else float("nan"),
                          "gt_share_in_jl": sg.gt_px_jl.sum() / max(sg.gt_px.sum(), 1),
                          "gt_share_in_ci": sg.gt_px_ci.sum() / max(sg.gt_px.sum(), 1)})
    pd.DataFrame(trust).to_csv(out / "trust.csv", index=False)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
