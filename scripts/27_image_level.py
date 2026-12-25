"""Step 27: image-level Accept / Reject / Retake from an IMAGE score (rule fixed in docs/prereg_image_level.md).

Why: step 24 rejected a part only when a pixel survived the strict pixel threshold, so our cautious maps missed many
defective parts. Here every method gets one number per image (the maximum of its map, in units of its own pixel
threshold) and one threshold per category: the largest score of any held-out NORMAL training image. Nothing is
tuned; test labels are used only to score.

Methods: b2, ours_gf, step22 (map of scripts/26: just-lighting / cannot-inspect regions set to normal).
Output (new run folder): <method>/per_image_<cat>.csv (score = image score; scripts/15 format, SegF1 counts copied
from the scored step-22 / B2 files), decisions_<cat>.csv, summary.csv, paired_*.csv (scripts/15 is run separately).
Usage: python scripts/27_image_level.py --tag vitl14 --categories ... [--keep-name --ours-name --b2-name
       --step22 results/<dir> --b2-files results/<dir>/b2]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.io import load_image  # noqa: E402
from src.eval.evaluate import map_path  # noqa: E402
from src.run_utils import PROJECT_ROOT, get_data_root, load_config, make_run_dir  # noqa: E402
from src.verify.map_refine import guided_filter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from importlib import import_module  # noqa: E402

s22 = import_module("22_adaptive_verdicts")
s26 = import_module("26_make_submission")
METHODS = ["b2", "ours_gf", "step22"]
GROUPS = {"regular": lambda d: d["lighting"] == "regular",
          "shift_all": lambda d: d["lighting"].str.startswith("shift"),
          "ALL": lambda d: d["lighting"].notna()}


def heldout_scores(runs: dict, cat: str, root: Path, th: dict, bin_args: tuple) -> dict[str, list[float]]:
    """Image scores of the held-out normal training images, with exactly the test-time pipeline."""
    idx = pd.read_csv(runs["keep"] / "heldout_maps" / cat / "index.csv")
    dual = pd.read_csv(runs["keep"] / "dual_maps" / f"index_{cat}.csv")
    dh = dual[dual.split == "heldout"].reset_index(drop=True)
    b2_idx = pd.read_csv(runs["b2"] / "heldout_maps" / cat / "index.csv")
    assert (b2_idx["image_path"].values == idx["image_path"].values).all(), "held-out order differs"
    out = {m: [] for m in METHODS}
    for i, p in zip(idx["i"], idx["image_path"]):
        im = load_image(root / p)
        out["b2"].append(float(np.load(runs["b2"] / "heldout_maps" / cat / f"{i}.npy").max()) / th["b2"])
        o = guided_filter(np.load(runs["ours"] / "heldout_maps" / cat / f"{i}.npy").astype(np.float32), im)
        out["ours_gf"].append(float(o.max()) / th["ours_gf"])
        k = guided_filter(np.load(runs["keep"] / "heldout_maps" / cat / f"{i}.npy").astype(np.float32), im)
        m, t = (o, th["ours_gf"]) if float(dh.loc[i, "share_relit"]) > th["tau_s"] else (k, th["keep_gf"])
        relit = np.load(runs["keep"] / dh.loc[i, "relit_path"]).astype(np.float32)
        labels, verdicts = s22.region_verdicts(s22.binarize(m, t, *bin_args), s22.dark_share(im, k.shape), relit,
                                               th["relit"])
        normal = np.isin(np.array(["none"] + verdicts)[labels], ["just_lighting", "cannot_inspect"])
        out["step22"].append(float(np.where(normal, 0.0, m / t).max()))
    return out


def metrics(d: pd.DataFrame) -> dict:
    bad, dec = d["label"] == "bad", d["decision"] != "retake"
    wrong = ((d["decision"] == "accept") & bad) | ((d["decision"] == "reject") & ~bad)
    y = bad.astype(int)
    return {"n": len(d), "auroc": float(roc_auc_score(y, d["score"])) if 0 < y.sum() < len(y) else float("nan"),
            "coverage": dec.mean(), "risk": wrong[dec].mean(),
            "miss_rate": ((d["decision"] == "accept") & bad).sum() / max(bad.sum(), 1),
            "false_reject_rate": ((d["decision"] == "reject") & ~bad).sum() / max((~bad).sum(), 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--categories", nargs="+", required=True)
    ap.add_argument("--keep-name", default="b2_vitl14_relight_illumnorm_keep")
    ap.add_argument("--ours-name", default="b2_vitl14_relight_illumnorm")
    ap.add_argument("--b2-name", default="b2_vitl14")
    ap.add_argument("--step22", default="results/20261209-1017_adaptive_verdicts_vitl14")
    ap.add_argument("--b2-files", default="results/20261207-0017_segf1_variants_vitl14_v2/b2")
    args = ap.parse_args()
    names = {"keep": args.keep_name, "ours": args.ours_name, "b2": args.b2_name}
    cfg = load_config(s22.run_for(args.keep_name, args.categories[0]) / "config.yaml")
    root = get_data_root(cfg.get("data_root"))
    manifest = pd.read_csv(PROJECT_ROOT / cfg["manifest"], keep_default_na=False)
    bin_args = (cfg["closing_radius"], cfg["closing_angles"], cfg["closing_lower_factor"], cfg["binary_erosion"])
    pct, factor = cfg["threshold_percentile"], cfg["threshold_factor"]
    out, _ = make_run_dir(f"image_level_{args.tag}", {**vars(args), "prereg": "docs/prereg_image_level.md"})
    s22dir, rows = PROJECT_ROOT / args.step22, []
    for cat in args.categories:
        runs = {k: s22.run_for(n, cat) for k, n in names.items()}
        th = {**s26.heldout_thresholds("step22", runs, cat, root, pct, factor),
              **s26.heldout_thresholds("b2", runs, cat, root, pct, factor)}
        T = {m: max(v) for m, v in heldout_scores(runs, cat, root, th, bin_args).items()}
        print(f"{cat}: image thresholds " + ", ".join(f"{m} {v:.3f}" for m, v in T.items()), flush=True)
        dual = pd.read_csv(runs["keep"] / "dual_maps" / f"index_{cat}.csv").query("split == 'test'") \
            .set_index("image_path")
        test = manifest[(manifest["category"] == cat) & (manifest["split"] == "test_public")]
        src = {"b2": pd.read_csv(PROJECT_ROOT / args.b2_files / f"per_image_{cat}.csv"),
               "ours_gf": pd.read_csv(s22dir / "ours_gf" / f"per_image_{cat}.csv"),
               "step22": pd.read_csv(s22dir / "adaptive_jl_ci" / f"per_image_{cat}.csv")}
        src = {m: d.set_index("image_path").loc[test["image_path"]].reset_index() for m, d in src.items()}
        scores = {m: [] for m in METHODS}
        ci = []
        for _, r in test.iterrows():
            im = load_image(root / r["image_path"])
            scores["b2"].append(float(np.load(map_path(runs["b2"] / "maps", r)).max()) / th["b2"])
            o = guided_filter(np.load(map_path(runs["ours"] / "maps", r)).astype(np.float32), im)
            scores["ours_gf"].append(float(o.max()) / th["ours_gf"])
            cont, _, has_ci = s26.image_maps("step22", runs, r, im, th, dual, bin_args, with_ci=True)
            scores["step22"].append(float(cont.max()))
            ci.append(has_ci)
        for m in METHODS:
            d = src[m].copy()
            d["score"] = scores[m]
            rej = d["score"] > T[m]
            d["decision"] = np.where(rej, "reject", np.where(np.array(ci) & (m == "step22"), "retake", "accept"))
            (out / m).mkdir(exist_ok=True)
            d.to_csv(out / m / f"per_image_{cat}.csv", index=False)
            for g, sel in GROUPS.items():
                rows.append({"category": cat, "method": m, "lighting": g, "T": T[m], **metrics(d[sel(d)])})
        print(pd.DataFrame(rows).query("category == @cat and lighting == 'ALL'")
              .drop(columns=["category", "lighting"]).round(3).to_string(index=False), flush=True)
    summ = pd.DataFrame(rows)
    summ = pd.concat([summ, summ.groupby(["method", "lighting"], sort=False).mean(numeric_only=True).reset_index()
                      .assign(category="MEAN")], ignore_index=True)
    summ.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(summ[summ.category == "MEAN"].drop(columns=["category", "T"]).round(3).to_string(index=False))
    print(f"output: {out}")


if __name__ == "__main__":
    main()
