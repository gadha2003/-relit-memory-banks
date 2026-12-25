"""Evaluation metrics for MVTec AD 2 test_public, per lighting condition and overall.

* SegF1: pixel-level F1 of the binary masks, POOLED over all pixels of all
  images in the group (good images included: their false positives count).
  There is no official local SegF1 code; whether the server pools or averages
  per image is not documented (see docs/reference_notes.md). Computed at full
  resolution: binary masks are upsampled with nearest-neighbour.
* AU-PRO@0.05: MVTec's official PRO-curve code (third_party, BSD licence),
  integrated to FPR 0.05 and divided by 0.05.
  - per lighting condition: full resolution (about 20-27 images fit in RAM);
  - overall: maps and masks downscaled x2 (the official code needs about 16 GB
    for a whole category at full resolution). The masks are max-pooled so that
    tiny defects are not lost. Listed in docs/deviations.md.
* Image AUROC: image score = maximum of the anomaly map (as in the MVTec AD 2 paper).
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score

_EVAL_DIR = Path(__file__).resolve().parents[2] / "third_party" / "mvtec_ad_evaluation" / "mvtec_ad_evaluation"


def _official():
    """Import MVTec's official PRO code (downloaded by scripts/00_fetch_official_code.sh)."""
    if not _EVAL_DIR.is_dir():
        raise FileNotFoundError(f"{_EVAL_DIR} missing - run: bash scripts/00_fetch_official_code.sh")
    if str(_EVAL_DIR) not in sys.path:
        sys.path.insert(0, str(_EVAL_DIR))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        import generic_util  # type: ignore
        import pro_curve_util  # type: ignore
    return pro_curve_util, generic_util


def resize_to(arr: np.ndarray, hw: tuple[int, int], nearest: bool) -> np.ndarray:
    interp = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    return cv2.resize(arr.astype(np.float32 if not nearest else np.uint8), (hw[1], hw[0]), interpolation=interp)


def seg_counts(pred: np.ndarray, gt: np.ndarray) -> tuple[int, int, int]:
    """(TP, FP, FN) pixel counts of a binary prediction vs ground truth (same shape)."""
    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    return tp, fp, fn


def f1_from_counts(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return 2 * tp / denom if denom else float("nan")


def au_pro(maps: list[np.ndarray], gts: list[np.ndarray], limit: float = 0.05) -> float:
    """Official AU-PRO up to FPR `limit`, normalised to [0, 1]. Needs at least one defect pixel."""
    if not any(g.any() for g in gts):
        return float("nan")
    pro, util = _official()
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):          # the official code prints progress
        fprs, pros = pro.compute_pro(anomaly_maps=maps, ground_truth_maps=gts)
        value = util.trapezoid(fprs, pros, x_max=limit) / limit
    return float(value)


class StreamingAuPro:
    """Memory-lean AU-PRO: one image at a time, scores counted at fixed thresholds.

    Why: the official code keeps every full-resolution map in RAM (several GB per
    category); on 2026-12-04 a B2 run was killed for running out of RAM in that step.
    Here each image only adds to two histograms over a fixed list of thresholds:
      * false positives: how many NORMAL pixels score above each threshold;
      * per-region overlap: for each ground-truth region (8-connected, as in the
        official code), the share of its pixels above each threshold.
    The PRO curve is then built from these counts and integrated with the
    official trapezoid function. With thousands of thresholds, packed densely
    in the high-score tail that decides FPR <= 0.05, the result matches the
    official value closely (checked in tests/test_b2_parts.py).
    """

    def __init__(self, thresholds: np.ndarray):
        self.t = np.unique(np.asarray(thresholds, np.float64))   # ascending
        self.fp = np.zeros(len(self.t), np.int64)                  # normal pixels with score > t
        self.n_ok = 0
        self.overlap = np.zeros(len(self.t), np.float64)           # sum over regions of overlap share
        self.n_regions = 0

    def _count_above(self, scores: np.ndarray) -> np.ndarray:
        """For every threshold t: number of scores strictly greater than t."""
        s = np.sort(scores.ravel())
        return len(s) - np.searchsorted(s, self.t, side="right")

    def update(self, amap: np.ndarray, gt: np.ndarray) -> dict:
        """Add one image. Returns its own contribution (kept by the caller for bootstrapping)."""
        from scipy.ndimage import label
        labeled, n = label(gt, np.ones((3, 3), int))
        ok = labeled == 0
        contrib = {"fp": self._count_above(amap[ok]), "n_ok": int(ok.sum()),
                   "overlap": np.zeros(len(self.t)), "n_regions": n}
        for k in range(1, n + 1):
            region = amap[labeled == k]
            contrib["overlap"] += self._count_above(region) / len(region)
        self.add(contrib)
        return contrib

    def add(self, c: dict) -> None:
        self.fp += c["fp"]; self.n_ok += c["n_ok"]
        self.overlap += c["overlap"]; self.n_regions += c["n_regions"]

    def compute(self, limit: float = 0.05) -> float:
        return self.compute_from(self.fp, self.n_ok, self.overlap, self.n_regions, limit)

    @staticmethod
    def compute_from(fp: np.ndarray, n_ok: int, overlap: np.ndarray, n_regions: int, limit: float = 0.05) -> float:
        if n_regions == 0 or n_ok == 0:
            return float("nan")
        _, util = _official()
        fpr = fp[::-1] / n_ok                         # thresholds descending -> FPR ascending
        pro = overlap[::-1] / n_regions
        fpr = np.concatenate([[0.0], fpr, [1.0]])
        pro = np.concatenate([[0.0], pro, [1.0]])
        return float(util.trapezoid(fpr, pro, x_max=limit) / limit)


def tail_dense_thresholds(sample_scores: np.ndarray, n: int = 4000) -> np.ndarray:
    """Thresholds at quantiles of a score sample, packed densely towards the top.

    The high-score tail matters most, because AU-PRO only integrates up to FPR = 0.05.
    """
    q = np.concatenate([np.linspace(0.0, 0.9, n // 8, endpoint=False),
                        1.0 - np.logspace(-1, -7, n - n // 8)])
    lo, hi = float(sample_scores.min()), float(sample_scores.max())
    t = np.quantile(sample_scores, np.clip(q, 0, 1))
    return np.unique(np.concatenate([t, np.linspace(lo, hi, 200), [hi * 1.0001 + 1e-12]]))


def image_auroc(scores: list[float], labels: list[int]) -> float:
    if len(set(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def downscale_pair(amap: np.ndarray, gt: np.ndarray, f: int) -> tuple[np.ndarray, np.ndarray]:
    """Downscale an anomaly map (area average) and a mask (max-pool: keep tiny defects) by integer f."""
    h, w = gt.shape[0] // f, gt.shape[1] // f
    m = cv2.resize(amap, (w, h), interpolation=cv2.INTER_AREA)
    g = gt[:h * f, :w * f].reshape(h, f, w, f).max(axis=(1, 3))
    return m, g
