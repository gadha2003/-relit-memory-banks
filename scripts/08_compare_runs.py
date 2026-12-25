"""Step 8: compare the lighting check with its host detector, per category and lighting, and apply the
Dec-9 go/no-go rule from project plan mechanically.

Rule (project plan §9): GO if the check improves shifted-lighting SegF1 or AU-PRO on test_public in >= 2 of 3
pilot categories, without lowering regular-lighting scores by more than ~1 point (0.01).
"Improves" needs a real margin: at least +MIN_GAIN (0.01 = 1 point, the same size as the allowed drop).
Without a margin, numerical noise (e.g. +0.00000006) would count as an improvement.
"Shifted lighting" = the pooled shift_all group. Both runs must have been evaluated with the same code.

Usage:  python scripts/08_compare_runs.py <host eval run> <lighting-check run>
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.run_utils import make_run_dir, save_json  # noqa: E402

METRICS = ["seg_f1_superadd", "au_pro_005", "image_auroc"]
MIN_GAIN = 0.01


def main() -> None:
    host_dir, ours_dir = Path(sys.argv[1]), Path(sys.argv[2])
    host = pd.read_csv(host_dir / "per_condition.csv")
    ours = pd.read_csv(ours_dir / "per_condition.csv")
    run_dir, log = make_run_dir("compare", {"host": str(host_dir), "ours": str(ours_dir)})
    m = host.merge(ours, on=["category", "lighting"], suffixes=("_host", "_ours"))
    if "shift_all" not in set(m["lighting"]):
        raise SystemExit("host run has no shift_all group: re-evaluate it with scripts/05_evaluate_maps.py")
    for k in METRICS:
        m[f"delta_{k}"] = m[f"{k}_ours"] - m[f"{k}_host"]
    cols = ["category", "lighting"] + [c for k in METRICS for c in (f"{k}_host", f"{k}_ours", f"delta_{k}")]
    m[cols].to_csv(run_dir / "comparison.csv", index=False)
    pd.set_option("display.width", 250)
    log.info("\n%s", m[cols].round(3).to_string(index=False))

    decision = []
    for cat, g in m.groupby("category"):
        sh = g[g["lighting"] == "shift_all"].iloc[0]
        rg = g[g["lighting"] == "regular"].iloc[0]
        improves = (sh["delta_seg_f1_superadd"] >= MIN_GAIN) or (sh["delta_au_pro_005"] >= MIN_GAIN)
        regular_ok = (rg["delta_seg_f1_superadd"] >= -0.01) and (rg["delta_au_pro_005"] >= -0.01)
        decision.append({"category": cat, "shift_delta_segf1": sh["delta_seg_f1_superadd"],
                         "shift_delta_aupro": sh["delta_au_pro_005"], "regular_delta_segf1": rg["delta_seg_f1_superadd"],
                         "regular_delta_aupro": rg["delta_au_pro_005"], "improves_shifted": bool(improves),
                         "regular_not_hurt": bool(regular_ok), "counts": bool(improves and regular_ok)})
    dec = pd.DataFrame(decision)
    dec.to_csv(run_dir / "go_no_go.csv", index=False)
    n = int(dec["counts"].sum())
    verdict = "GO" if n >= 2 else "NO-GO (Plan B)"
    log.info("\n%s\nCategories meeting the rule: %d of %d -> %s (mechanical; the decision is made by hand)",
             dec.round(4).to_string(index=False), n, len(dec), verdict)
    save_json({"n_categories_meeting_rule": n, "mechanical_verdict": verdict, "min_gain": MIN_GAIN,
               "note": "point estimates only; see bootstrap intervals in per_condition.csv"}, run_dir / "metrics.json")


if __name__ == "__main__":
    main()
