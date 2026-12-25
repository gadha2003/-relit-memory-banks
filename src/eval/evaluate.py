"""Evaluate saved anomaly maps of one category on test_public, per lighting condition and overall.

Works from maps on disk (float16 .npy at 1/4 resolution), so any run can be
re-evaluated without recomputing features. Memory stays low: low-resolution
maps are kept (about 200 MB per category), and the full-resolution versions
are made one image at a time.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.baselines.postprocess import binarize
from src.data.io import load_mask
from src.run_utils import cached_file
from src.eval.bootstrap import bootstrap_ci
from src.eval.metrics import (StreamingAuPro, f1_from_counts, image_auroc, resize_to, seg_counts,
                              tail_dense_thresholds)


def map_path(maps_dir: Path, row: pd.Series, for_writing: bool = False) -> Path:
    """Where the anomaly map of one test image is stored (unique name, see run_utils.file_key)."""
    return cached_file(maps_dir / row["category"] / row["label"], row["image_path"], for_writing)


def evaluate_category(test: pd.DataFrame, maps_dir: Path, root: Path, thresholds: dict[str, float] | float,
                      cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (per_condition table incl. an 'ALL' row, per_image table).

    thresholds: {rule name: value}. SegF1 is reported per rule (column seg_f1_<rule>);
    AU-PRO and image AUROC do not depend on the threshold. The first rule is also
    reported as plain 'seg_f1'. Every metric also gets a 95% bootstrap interval
    (<metric>_lo / <metric>_hi), resampling scenes (see src/eval/bootstrap.py).
    """
    if not isinstance(thresholds, dict):
        thresholds = {"superadd": float(thresholds)}
    rules = list(thresholds)
    test = test.reset_index(drop=True)
    lowres = [np.load(map_path(maps_dir, r)).astype(np.float32) for _, r in test.iterrows()]

    groups = {light: test.index[test["lighting"] == light].tolist() for light in sorted(test["lighting"].unique())}
    shift_idx = test.index[test["lighting"].str.startswith("shift")].tolist()
    if shift_idx:
        groups["shift_all"] = shift_idx            # all shift_* conditions pooled (more images per group)
    groups["ALL"] = test.index.tolist()
    aupro = {g: StreamingAuPro(tail_dense_thresholds(np.concatenate([lowres[i].ravel() for i in idx])))
             for g, idx in groups.items()}

    contribs: dict[str, dict[int, dict]] = {g: {} for g in groups}
    per_image = []
    for i, r in test.iterrows():
        amap = lowres[i]
        h, w = int(r["height"]), int(r["width"])
        gt = load_mask(root / r["mask_path"]) if r["mask_path"] else np.zeros((h, w), bool)
        rec = {"image_path": r["image_path"], "label": r["label"], "lighting": r["lighting"],
               "scene": f"{r['label']}_{int(r['scene_id']):03d}", "score": float(amap.max())}
        for rule, th in thresholds.items():
            binary = binarize(amap, th, cfg["closing_radius"], cfg["closing_angles"],
                              cfg["closing_lower_factor"], cfg["binary_erosion"])
            tp, fp, fn = seg_counts(resize_to(binary, (h, w), nearest=True).astype(bool), gt)
            rec.update({f"tp_{rule}": tp, f"fp_{rule}": fp, f"fn_{rule}": fn})
        full = resize_to(amap, (h, w), nearest=False)
        contribs[r["lighting"]][i] = aupro[r["lighting"]].update(full, gt)
        if r["lighting"].startswith("shift"):
            contribs["shift_all"][i] = aupro["shift_all"].update(full, gt)
        contribs["ALL"][i] = aupro["ALL"].update(full, gt)    # each group has its own threshold grid
        per_image.append(rec)
    pim = pd.DataFrame(per_image)

    rows = []
    for g, idx in groups.items():
        sub = pim.loc[idx]
        f1 = {f"seg_f1_{k}": f1_from_counts(int(sub[f"tp_{k}"].sum()), int(sub[f"fp_{k}"].sum()),
                                            int(sub[f"fn_{k}"].sum())) for k in rules}
        rows.append({"lighting": g, "n_images": len(sub), "n_bad": int((sub["label"] == "bad").sum()),
                     "seg_f1": f1[f"seg_f1_{rules[0]}"], **f1,
                     "au_pro_005": aupro[g].compute(0.05),
                     "image_auroc": image_auroc(sub["score"].tolist(), (sub["label"] == "bad").astype(int).tolist())})
        ci = bootstrap_ci(sub, [contribs[g][i] for i in idx], rules, n_boot=cfg.get("n_bootstrap", 1000),
                          seed=cfg.get("seed", 0))
        for metric, (lo, hi) in ci.items():
            rows[-1][f"{metric}_lo"], rows[-1][f"{metric}_hi"] = lo, hi
    return pd.DataFrame(rows), pim
