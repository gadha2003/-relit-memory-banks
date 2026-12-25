"""Live inspection for the demo app: one image in, B2's and our verdicts out.

This file adds NO new method. It runs the same steps as the paper's pipeline (full method = step 22), live instead of
from saved maps, and calls the same functions:
  maps        DinoKnnDetector.predict / predict_split on the saved memory banks (nothing is refitted)
  thresholds  scripts/26 heldout_thresholds, scripts/27 heldout_scores (held-out NORMAL training images only)
  verdicts    scripts/22 region_verdicts
  decision    docs/prereg_image_level.md: Reject if the image score is above every held-out normal image;
              otherwise Retake if a region cannot be inspected; otherwise Accept.
scripts/30_check_demo_engine.py checks that the live result equals the scored runs.

Memory: three banks (B2, relit, original-preserving) stay in CPU RAM (~3 GB) and go to the GPU one layer at a time;
the three detectors share ONE copy of the backbone. Only one category is loaded at a time.
"""
from __future__ import annotations

import gc
import json
import sys
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from src.baselines import b2_dino_knn  # noqa: E402
from src.baselines.postprocess import binarize  # noqa: E402
from src.data.io import load_image  # noqa: E402
from src.memory.bank import GpuKnn, LayerBank  # noqa: E402
from src.run_utils import get_data_root  # noqa: E402
from src.verify.map_refine import guided_filter  # noqa: E402

s22 = import_module("22_adaptive_verdicts")
s26 = import_module("26_make_submission")
s27 = import_module("27_image_level")

RUNS = {"b2": "b2_vitl14", "ours": "b2_vitl14_relight_illumnorm", "keep": "b2_vitl14_relight_illumnorm_keep"}
CATEGORIES = s26.CATS
CACHE = ROOT / "results" / "cache" / "demo"


@dataclass
class Region:
    """One suspicious region and the numbers behind its verdict (all scores: 1.0 = threshold)."""
    verdict: str                      # defect / just_lighting / cannot_inspect
    box: tuple[int, int, int, int]    # x0, y0, x1, y1 in image pixels
    peak: tuple[int, int]             # x, y of the highest score, image pixels
    score: float                      # highest score of the map that was used
    relit_score: float                # highest score against the relit patches only
    dark: float                       # share of black-clipped pixels


@dataclass
class Result:
    image: np.ndarray
    b2_mask: np.ndarray               # map resolution, bool
    b2_decision: str
    b2_score: float                   # image score / image threshold: above 1 = Reject
    labels: np.ndarray                # map resolution, 0 = background, i + 1 = regions[i]
    regions: list[Region]
    decision: str
    score: float
    share_relit: float
    tau_s: float
    routed: bool                      # True: the gate chose the relit bank
    grid: torch.Tensor = field(repr=False)   # deepest-layer features, for the evidence lookup


class Inspector:
    def __init__(self) -> None:
        self.category: str | None = None
        self.det: dict[str, b2_dino_knn.DinoKnnDetector] = {}
        self._model = None

    # ---------- loading ----------
    def _detector(self, bank_file: Path) -> b2_dino_knn.DinoKnnDetector:
        """Like DinoKnnDetector.load, but shares the backbone and keeps every bank in CPU RAM (4 GB GPU)."""
        state = torch.load(bank_file, weights_only=False)        # our own file, written by scripts/04
        det = b2_dino_knn.DinoKnnDetector.__new__(b2_dino_knn.DinoKnnDetector)
        if self._model is None:
            self._model = b2_dino_knn.load_dinov2(state["cfg"]["backbone"], "cuda")
        det.cfg, det.device, det.model, det.patch = state["cfg"], "cuda", self._model, self._model.patch_size
        det.trac, det.hist_ref = None, None
        det.train_paths = state["train_paths"]
        det.banks = [LayerBank(f, s) for f, s in state["banks"]]
        det.knns = [GpuKnn(b, "cuda", on_demand=True) for b in det.banks]
        return det

    def load(self, category: str) -> None:
        if category == self.category:
            return
        self.category, self.det = None, {}                       # free the previous banks first (RAM)
        gc.collect()
        torch.cuda.empty_cache()
        self.runs = {k: s22.run_for(name, category) for k, name in RUNS.items()}
        det = {k: self._detector(run / "banks" / f"{category}.pt") for k, run in self.runs.items()}
        # ours and keep see identical features, so they are computed once per image
        feature_keys = ("illum_norm", "backbone", "layers", "resize_factor", "tile_px", "overlap_px", "eval_downscale")
        assert all(det["ours"].cfg.get(k) == det["keep"].cfg.get(k) for k in feature_keys)
        c = det["keep"].cfg
        self.bin_args = (c["closing_radius"], c["closing_angles"], c["closing_lower_factor"], c["binary_erosion"])
        self.th = self._thresholds(category, c)
        self.det, self.category = det, category

    def _thresholds(self, category: str, cfg: dict) -> dict:
        """Pixel thresholds, gate and image thresholds. They never change for a finished run, so they are cached."""
        file = CACHE / f"{category}.json"
        names = {k: r.name for k, r in self.runs.items()}
        if file.exists():
            saved = json.loads(file.read_text())
            if saved["runs"] == names:
                return saved["th"]
        root = get_data_root()
        pct, factor = cfg["threshold_percentile"], cfg["threshold_factor"]
        th = {**s26.heldout_thresholds("b2", self.runs, category, root, pct, factor),
              **s26.heldout_thresholds("step22", self.runs, category, root, pct, factor)}
        held = s27.heldout_scores(self.runs, category, root, th, self.bin_args)
        th |= {"image_b2": max(held["b2"]), "image_ours": max(held["step22"])}
        th = {k: float(v) for k, v in th.items()}
        CACHE.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps({"runs": names, "th": th}, indent=2))
        return th

    # ---------- inspection ----------
    def inspect(self, image: np.ndarray) -> Result:
        assert self.category, "load a category first"
        th, det = self.th, self.det
        as_saved = lambda m: m.astype(np.float16).astype(np.float32)   # noqa: E731  (the scored maps were float16)

        b2 = as_saved(det["b2"].predict(image))
        b2_mask = binarize(b2, th["b2"], *self.bin_args).astype(bool)
        b2_score = float(b2.max()) / th["b2"] / th["image_b2"]

        grids = det["keep"].features(image)
        for k in ("ours", "keep"):
            det[k].features = lambda _img, gain=1.0: grids         # reuse instead of running the network twice
        try:
            ours = guided_filter(as_saved(det["ours"].predict(image)), image)
            split = det["keep"].predict_split(image)
        finally:
            for k in ("ours", "keep"):
                del det[k].features                                # back to the class method
        keep, relit = guided_filter(as_saved(split["union"]), image), as_saved(split["relit"])

        routed = float(split["share_relit"]) > th["tau_s"]
        m, t = (ours, th["ours_gf"]) if routed else (keep, th["keep_gf"])
        dark = s22.dark_share(image, m.shape)
        labels, verdicts = s22.region_verdicts(binarize(m, t, *self.bin_args), dark, relit, th["relit"])
        normal = np.isin(np.array(["none"] + verdicts)[labels], ["just_lighting", "cannot_inspect"])
        score = float(np.where(normal, 0.0, m / t).max()) / th["image_ours"]

        sy, sx = image.shape[0] / m.shape[0], image.shape[1] / m.shape[1]
        regions = []
        for i, v in enumerate(verdicts):
            ys, xs = np.nonzero(labels == i + 1)
            j = int(m[ys, xs].argmax())
            regions.append(Region(v, (int(xs.min() * sx), int(ys.min() * sy), int((xs.max() + 1) * sx),
                                      int((ys.max() + 1) * sy)),
                                  (int((xs[j] + 0.5) * sx), int((ys[j] + 0.5) * sy)), float(m[ys, xs].max() / t),
                                  float(relit[ys, xs].max() / th["relit"]), float(dark[ys, xs].mean())))
        decision = "Reject" if score > 1 else "Retake photo" if "cannot_inspect" in verdicts else "Accept"
        return Result(image, b2_mask, "Reject" if b2_score > 1 else "Accept", b2_score, labels, regions, decision,
                      score, float(split["share_relit"]), th["tau_s"], routed, grids[-1])

    # ---------- evidence ----------
    @torch.no_grad()
    def evidence(self, res: Result, region: Region) -> dict[str, np.ndarray]:
        """Test crop, and the normal training crop closest to the region's peak (deepest layer), once among the
        original patches and once among the relit ones. The relit image itself is not stored, so for the relit
        match we show the training photo it was made from."""
        det = self.det["keep"]
        h, w = res.image.shape[:2]
        gh, gw, _ = res.grid.shape
        x, y = region.peak
        q = res.grid[min(y * gh // h, gh - 1), min(x * gw // w, gw - 1)].to(torch.float32)
        bank = det.banks[-1]
        n_orig = int(det.cfg["max_bank"])
        half = int(np.clip(max(region.box[2] - region.box[0], region.box[3] - region.box[1]) * 0.65, 110, min(h, w) // 2))
        out = {"test": crop(res.image, x, y, half)}
        for name, lo, hi in (("original", 0, n_orig), ("relit", n_orig, len(bank.feats))):
            best = lo + min(((float(d.min()), s + int(d.argmin())) for s in range(0, hi - lo, 20000)
                             for d in [((bank.feats[lo + s:min(lo + s + 20000, hi)].float() - q) ** 2).sum(1)]))[1]
            img_idx, r, c = (int(v) for v in bank.source[best])
            ref = load_image(det.train_paths[img_idx])
            out[name] = crop(ref, int((c + 0.5) * ref.shape[1] / gw), int((r + 0.5) * ref.shape[0] / gh), half)
        return out


def crop(image: np.ndarray, x: int, y: int, half: int) -> np.ndarray:
    """Square crop around (x, y), shifted inwards at the image border so that it always has the full size."""
    h, w = image.shape[:2]
    x0, y0 = int(np.clip(x - half, 0, max(w - 2 * half, 0))), int(np.clip(y - half, 0, max(h - 2 * half, 0)))
    return image[y0:y0 + 2 * half, x0:x0 + 2 * half]


# ---------- drawing ----------
COLOURS = {"defect": (214, 39, 40), "just_lighting": (245, 196, 0), "cannot_inspect": (135, 135, 135)}
NAMES = {"defect": "Real defect", "just_lighting": "Just lighting", "cannot_inspect": "Cannot inspect"}
VIEW_WIDTH = 1100


def to_view(image: np.ndarray) -> np.ndarray:
    """RGB copy at display size."""
    rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB) if image.ndim == 2 else image
    s = min(1.0, VIEW_WIDTH / rgb.shape[1])
    return cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else rgb.copy()


def paint(view: np.ndarray, mask: np.ndarray, colour: tuple[int, int, int]) -> None:
    """Tint `mask` (map resolution) on `view` in place and draw its outline."""
    m = cv2.resize(mask.astype(np.uint8), (view.shape[1], view.shape[0]), interpolation=cv2.INTER_NEAREST)
    sel = m.astype(bool)
    view[sel] = (0.55 * view[sel] + 0.45 * np.array(colour)).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(view, contours, -1, colour, 3)


def outline(view: np.ndarray, truth: np.ndarray) -> None:
    """True defect outline (blue), only for dataset images that have a ground-truth mask."""
    m = cv2.resize(truth.astype(np.uint8), (view.shape[1], view.shape[0]), interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(view, contours, -1, (0, 110, 255), 3)


def draw_ours(res: Result, truth: np.ndarray | None = None) -> np.ndarray:
    view = to_view(res.image)
    for i, r in enumerate(res.regions):
        paint(view, res.labels == i + 1, COLOURS[r.verdict])
    if truth is not None:
        outline(view, truth)
    s = view.shape[1] / res.image.shape[1]
    for i, r in enumerate(res.regions):                          # numbers last, so nothing covers them
        org = (max(4, int(r.box[0] * s)), max(26, int(r.box[1] * s) - 6))
        cv2.putText(view, str(i + 1), org, cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(view, str(i + 1), org, cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return view


def draw_b2(res: Result, truth: np.ndarray | None = None) -> np.ndarray:
    view = to_view(res.image)
    paint(view, res.b2_mask, COLOURS["defect"])
    if truth is not None:
        outline(view, truth)
    return view
