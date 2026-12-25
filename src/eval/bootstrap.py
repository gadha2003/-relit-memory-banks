"""Bootstrap confidence intervals for SegF1, AU-PRO and image AUROC.

Why: each lighting condition has only 19-27 test images (about 15 defective),
so a difference of a few points between methods can be pure chance. A 95%
bootstrap interval shows how much a score would move if we had drawn a
different set of test scenes.

The resampling unit is the SCENE (category, label, scene id), not the image:
the same scene appears under every lighting, so its images are not independent.
For a per-lighting group each scene has one image, so this is the usual image
bootstrap; for the 'ALL' group whole scenes (all their lightings) are drawn together.
For each resample we re-sum the per-image counts (TP/FP/FN for SegF1, the
per-image PRO contributions for AU-PRO) and recompute the metric, which is
exact and cheap.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.eval.metrics import StreamingAuPro, f1_from_counts, image_auroc


def bootstrap_ci(pim: pd.DataFrame, contribs: list[dict], rules: list[str], n_boot: int = 1000,
                 seed: int = 0, alpha: float = 0.05) -> dict[str, tuple[float, float]]:
    """pim: per-image table of ONE group (columns scene, label, score, tp_<rule>, ...).
    contribs: per-image AU-PRO contributions, same order as pim.
    Returns {metric: (low, high)} percentile intervals."""
    rng = np.random.default_rng(seed)
    pim = pim.reset_index(drop=True)
    scenes = pim["scene"].to_numpy()
    uniq = np.unique(scenes)
    members = {s: np.flatnonzero(scenes == s) for s in uniq}
    fp = np.stack([c["fp"] for c in contribs]); ov = np.stack([c["overlap"] for c in contribs])
    n_ok = np.array([c["n_ok"] for c in contribs]); n_reg = np.array([c["n_regions"] for c in contribs])
    y = (pim["label"] == "bad").astype(int).to_numpy(); score = pim["score"].to_numpy()

    out: dict[str, list[float]] = {f"seg_f1_{r}": [] for r in rules}
    out["au_pro_005"], out["image_auroc"] = [], []
    for _ in range(n_boot):
        idx = np.concatenate([members[s] for s in rng.choice(uniq, size=len(uniq), replace=True)])
        for r in rules:
            out[f"seg_f1_{r}"].append(f1_from_counts(int(pim[f"tp_{r}"].to_numpy()[idx].sum()),
                                                     int(pim[f"fp_{r}"].to_numpy()[idx].sum()),
                                                     int(pim[f"fn_{r}"].to_numpy()[idx].sum())))
        out["au_pro_005"].append(StreamingAuPro.compute_from(fp[idx].sum(0), int(n_ok[idx].sum()),
                                                             ov[idx].sum(0), int(n_reg[idx].sum())))
        out["image_auroc"].append(image_auroc(score[idx].tolist(), y[idx].tolist()))
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {k: (float(np.nanpercentile(v, lo)), float(np.nanpercentile(v, hi))) if np.isfinite(v).any()
            else (float("nan"), float("nan")) for k, v in out.items()}
