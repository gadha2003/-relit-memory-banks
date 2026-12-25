"""Step 24: image-level Accept / Reject / Retake decisions, coverage-risk curves, paired test of the 8-category mean.

The rule was fixed in docs/prereg_decisions.md BEFORE this script was run; read that first. In short:
  Reject = the image has a region the step-22 verdicts call "defect";
  Retake = no defect region but a "cannot inspect" region (part of the object was too dark to see);
  Accept = otherwise. Baselines (no verdicts) can only Reject (mask non-empty) or Accept.
Why: a factory needs one decision per part, and "take the photo again" is the honest answer when the camera saw
nothing. The coverage-risk curve asks: if we refuse the darkest images first, do the remaining decisions get safer?
Test labels are used only to score; nothing is tuned.

Output (new run folder): decisions_<cat>.csv (one row per image), decisions_summary.csv, coverage_risk.csv
(curve points), aurc.csv, paired_mean.csv.
Usage: python scripts/24_decisions.py [--step22 results/<dir>] [--b2 results/<dir>/b2]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.io import load_image  # noqa: E402
from src.run_utils import PROJECT_ROOT, get_data_root, load_config, make_run_dir  # noqa: E402
from src.verify.clipping import clipping_masks  # noqa: E402

CLIP_LOW = 5                       # scripts/17 constant (fixed 2026-12-04)
CATS = ["can", "fabric", "fruit_jelly", "rice", "sheet_metal", "vial", "wallplugs", "walnuts"]
BASELINES = ["keep_gf", "ours_gf", "adaptive"]       # step-22 maps without verdicts (+ B2 from its own run)
GROUPS = {"regular": lambda d: d["lighting"] == "regular",
          "shift_all": lambda d: d["lighting"].str.startswith("shift"),
          "ALL": lambda d: d["lighting"].notna()}
N_BOOT, SEED = 2000, 42


def decide_baseline(d: pd.DataFrame) -> pd.Series:
    """No verdicts: a non-empty binary mask (any predicted pixel) means Reject."""
    return np.where(d["tp_superadd"] + d["fp_superadd"] > 0, "reject", "accept")


def decide_step22(d: pd.DataFrame, regions: pd.DataFrame) -> pd.Series:
    """Reject if any defect region, else Retake if any cannot-inspect region, else Accept."""
    has = regions.groupby("image_path")["verdict"].agg(set)
    out = []
    for p in d["image_path"]:
        v = has.get(p, set())
        out.append("reject" if "defect" in v else "retake" if "cannot_inspect" in v else "accept")
    return pd.Series(out, index=d.index)


def decision_metrics(d: pd.DataFrame, col: str) -> dict:
    bad, dec = d["label"] == "bad", d[col] != "retake"
    wrong = ((d[col] == "accept") & bad) | ((d[col] == "reject") & ~bad)
    return {"n": len(d), "coverage": dec.mean(), "risk": wrong[dec].mean() if dec.any() else float("nan"),
            "miss_rate": ((d[col] == "accept") & bad).sum() / max(bad.sum(), 1),
            "false_reject_rate": ((d[col] == "reject") & ~bad).sum() / max((~bad).sum(), 1),
            "retake_good": (d.loc[~bad, col] == "retake").mean() if (~bad).any() else float("nan"),
            "retake_bad": (d.loc[bad, col] == "retake").mean() if bad.any() else float("nan")}


def risk_curve(dark: np.ndarray, wrong: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Abstain on the darkest images first; return (coverage, risk of the kept images) for every cut."""
    order = np.argsort(-dark, kind="stable")                    # darkest first = first to be refused
    w = wrong[order][::-1]                                      # kept set = the last k images of `order`
    k = np.arange(1, len(w) + 1)
    return k[::-1] / len(w), (np.cumsum(w) / k)[::-1]


def risk_at(cov: np.ndarray, risk: np.ndarray, c: float) -> float:
    return float(risk[np.argmin(np.abs(cov - c))])


def seg_f1(d: pd.DataFrame) -> float:
    tp, fp, fn = d["tp_superadd"].sum(), d["fp_superadd"].sum(), d["fn_superadd"].sum()
    return 2 * tp / max(2 * tp + fp + fn, 1)


def paired_mean(a: dict, b: dict, group: str, rng: np.random.Generator) -> dict:
    """Mean over categories of SegF1(B) - SegF1(A); scenes resampled within each category."""
    obs, boots = [], np.zeros((N_BOOT, len(a)))
    for j, cat in enumerate(a):
        da, db = a[cat][GROUPS[group](a[cat])], b[cat][GROUPS[group](b[cat])]
        obs.append(seg_f1(db) - seg_f1(da))
        scenes = da["scene"].unique()
        ga, gb = dict(tuple(da.groupby("scene"))), dict(tuple(db.groupby("scene")))
        for i in range(N_BOOT):
            s = rng.choice(scenes, len(scenes), replace=True)
            boots[i, j] = seg_f1(pd.concat([gb[x] for x in s])) - seg_f1(pd.concat([ga[x] for x in s]))
    m = boots.mean(axis=1)
    return {"lighting": group, "diff": float(np.mean(obs)), "ci_low": float(np.percentile(m, 2.5)),
            "ci_high": float(np.percentile(m, 97.5)), "p_B_better": float((m > 0).mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step22", default="results/20261209-1017_adaptive_verdicts_vitl14")
    ap.add_argument("--b2", default="results/20261207-0017_segf1_variants_vitl14_v2/b2")
    args = ap.parse_args()
    s22, b2dir = PROJECT_ROOT / args.step22, PROJECT_ROOT / args.b2
    cfg = load_config(s22 / "config.yaml")
    root = get_data_root(cfg.get("data_root"))
    out, _ = make_run_dir("decisions_vitl14", {"step22": args.step22, "b2": args.b2, "clip_low": CLIP_LOW,
                                               "prereg": "docs/prereg_decisions.md", "n_boot": N_BOOT})
    rows, curves, aurc = [], [], []
    per = {m: {} for m in ["b2", "adaptive", "adaptive_jl_ci"]}
    for cat in CATS:
        d = pd.read_csv(s22 / "adaptive_jl_ci" / f"per_image_{cat}.csv")
        regions = pd.read_csv(s22 / f"regions_{cat}.csv")
        b2 = pd.read_csv(b2dir / f"per_image_{cat}.csv").set_index("image_path").loc[d["image_path"]].reset_index()
        dec = pd.DataFrame({"image_path": d["image_path"], "label": d["label"], "lighting": d["lighting"]})
        dec["b2"] = decide_baseline(b2)
        for v in BASELINES:
            dv = pd.read_csv(s22 / v / f"per_image_{cat}.csv")
            assert (dv["image_path"].values == d["image_path"].values).all()
            dec[v] = decide_baseline(dv)
        dec["step22"] = decide_step22(d, regions)
        dec["jl_ci_mask"] = decide_baseline(d)           # adaptive_jl_ci mask alone, for the curve
        dec["dark_share"] = [float(clipping_masks(load_image(root / p), CLIP_LOW, 255)[0].mean())
                             for p in dec["image_path"]]
        dec.to_csv(out / f"decisions_{cat}.csv", index=False)
        per["b2"][cat] = b2.assign(scene=d["scene"].values)
        per["adaptive"][cat] = pd.read_csv(s22 / "adaptive" / f"per_image_{cat}.csv")
        per["adaptive_jl_ci"][cat] = d

        for g, sel in GROUPS.items():
            dg = dec[sel(dec)]
            for m in ["b2", *BASELINES, "step22"]:
                rows.append({"category": cat, "lighting": g, "method": m, **decision_metrics(dg, m)})
            for m in ["b2", "jl_ci_mask"]:
                wrong = (((dg[m] == "accept") & (dg["label"] == "bad")) |
                         ((dg[m] == "reject") & (dg["label"] == "good"))).values.astype(float)
                cov, risk = risk_curve(dg["dark_share"].values, wrong)
                curves += [{"category": cat, "lighting": g, "method": m, "coverage": c, "risk": r}
                           for c, r in zip(cov, risk)]
                aurc.append({"category": cat, "lighting": g, "method": m, "aurc": float(np.trapezoid(risk[::-1], cov[::-1])),
                             **{f"risk@{c}": risk_at(cov, risk, c) for c in (1.0, 0.9, 0.8)}})
        print(f"{cat} done", flush=True)

    summ = pd.DataFrame(rows)
    mean = summ.groupby(["lighting", "method"], sort=False).mean(numeric_only=True).reset_index()
    summ = pd.concat([summ, mean.assign(category="MEAN8")], ignore_index=True)
    summ.to_csv(out / "decisions_summary.csv", index=False)
    pd.DataFrame(curves).to_csv(out / "coverage_risk.csv", index=False)
    au = pd.DataFrame(aurc)
    au = pd.concat([au, au.groupby(["lighting", "method"], sort=False).mean(numeric_only=True).reset_index()
                    .assign(category="MEAN8")], ignore_index=True)
    au.to_csv(out / "aurc.csv", index=False)

    rng = np.random.default_rng(SEED)
    pm = [{"A": "b2", "B": b, **paired_mean(per["b2"], per[b], g, rng)}
          for b in ["adaptive_jl_ci", "adaptive"] for g in ("regular", "shift_all")]
    pd.DataFrame(pm).to_csv(out / "paired_mean.csv", index=False)

    pd.set_option("display.width", 200)
    print(summ[summ.category == "MEAN8"].drop(columns="category").round(3).to_string(index=False))
    print(au[au.category == "MEAN8"].drop(columns="category").round(3).to_string(index=False))
    print(pd.DataFrame(pm).round(4).to_string(index=False))
    print(f"output: {out}")


if __name__ == "__main__":
    main()
