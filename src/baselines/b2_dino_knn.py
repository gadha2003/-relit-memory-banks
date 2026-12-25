"""B2: SuperADD-style training-free detector (DINOv2 features + nearest-neighbour distance).

Pipeline for one category:
  fit()
    * split training images: every 8th image (i % 8 == 0) is held out for the
      threshold, the other 7/8 build the memory bank (as in SuperADD);
    * every memory image is brightened/darkened once by a random factor in
      [0.8, 1.2], so the bank already contains mild exposure changes;
    * features -> pre-sampling -> density subsampling -> one bank per layer;
    * threshold = 95th percentile of all pixel scores of the held-out images x 1.421 (SuperADD);
    if validation images are given, also mean + 3 std of their pixel scores
    (the MVTec AD 2 paper's baseline rule). Both use normal images only.
  predict()
    * per layer: distance of each test token to its nearest bank token, divided
      by the channel count; maps are upsampled to 1/4 of the original resolution
      and averaged over layers.
Everything about the recipe is in the YAML config; differences from SuperADD
are listed in docs/deviations.md.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.data.io import load_image
from src.features.backbone import extract_feature_grids, load_dinov2, preprocess
from src.memory.bank import GpuKnn, LayerBank, density_subsample, presample_rate, random_token_subset
from src.verify.illum_norm import illumination_normalise
from src.verify.preproc import clahe, match_histogram, reference_histogram


class DinoKnnDetector:
    def __init__(self, cfg: dict, device: str = "cuda", log: logging.Logger | None = None):
        self.cfg, self.device = cfg, device
        self.log = log or logging.getLogger(__name__)
        self.model = load_dinov2(cfg["backbone"], device)
        self.patch = self.model.patch_size
        self.banks: list[LayerBank] = []
        self.knns: list[GpuKnn] = []
        self.threshold: float | None = None          # primary rule (SuperADD)
        self.thresholds: dict[str, float] = {}       # all rules, by name
        self.train_paths: list[str] = []
        self.hist_ref: np.ndarray | None = None      # histogram-matching competitor: reference of the memory images
        self.trac: dict | None = None                # TRAC-AD-style competitor: response basis of the last layer
        self.bank_from: str | None = None            # TRAC: the B2 bank file the banks were taken from
        self.heldout_maps: list[np.ndarray] | None = None

    # ---------- features ----------
    def features(self, image: np.ndarray, gain: float = 1.0) -> list[torch.Tensor]:
        c = self.cfg
        if c.get("illum_norm"):   # method 4: same lighting flattening for bank and test images
            image = illumination_normalise(image, float(c["illum_norm"]))
        if c.get("preproc") == "clahe":       # competitor: CLAHE on every image (src/verify/preproc.py)
            image = clahe(image)
        elif c.get("preproc") == "histmatch":  # competitor: match every image to the training histogram
            image = match_histogram(image, self.hist_ref)
        x = preprocess(image, c["resize_factor"], self.patch, gain)
        return extract_feature_grids(self.model, x, c["layers"], self.patch, c["tile_px"], c["overlap_px"],
                                     self.device)

    # ---------- training ----------
    def fit(self, train_paths: list[Path], val_paths: list[Path] | None = None, augment=None) -> None:
        """augment: optional callable (image, path, rng) -> list of extra uint8 images of the same normal
        part (e.g. physically relit copies, method 3). Their tokens go into the same candidate pool, so
        the bank keeps its size but covers more appearances. Held-out threshold images are NOT augmented."""
        c = self.cfg
        rng = np.random.default_rng(c["seed"])
        held = [p for i, p in enumerate(train_paths) if i % c["threshold_fraction"] == 0]
        mem = [p for i, p in enumerate(train_paths) if i % c["threshold_fraction"] != 0]
        self.train_paths = [str(p) for p in mem]
        self.log.info("memory images: %d, threshold images: %d", len(mem), len(held))
        if c.get("preproc") == "histmatch":   # reference = average histogram of the MEMORY images (normal only)
            self.hist_ref = reference_histogram(load_image(p) for p in mem)
            self.log.info("histogram reference from %d memory images", len(mem))

        if augment is not None and c.get("light_bins"):
            self.banks = self._banks_lighting_bins(mem, augment, rng)
        elif augment is not None and c.get("relit_bank"):
            self.banks = self._banks_keep_original(mem, augment, rng)
        else:
            self.banks = self._banks_shared_pool(mem, augment, rng)
        self.knns = [GpuKnn(b, self.device, on_demand=bool(c.get("knn_on_demand"))) for b in self.banks]
        self._fit_thresholds(held, val_paths)

    def fit_trac_on_saved_bank(self, bank_file: Path, train_paths: list[Path],
                               val_paths: list[Path] | None = None) -> None:
        """TRAC-AD-style competitor (src/baselines/trac_ad.py) on top of an EXISTING B2 bank.

        Why reuse the bank: TRAC-AD does not change the memory bank, only the deepest-layer score. B2's fit is
        deterministic, so loading its saved bank gives exactly the bank a refit would build, and saves hours.
        Steps: load banks -> responses of up to trac.max_images memory images -> basis (parallel analysis)
        -> thresholds from the held-out images scored WITH the correction (same SuperADD rule as B2)."""
        from src.baselines.trac_ad import collect_responses, response_basis
        c = self.cfg
        self.knns, self.banks = [], []                       # free the previous category's GPU bank first
        torch.cuda.empty_cache()
        state = torch.load(bank_file, weights_only=False)
        for key in ("backbone", "layers", "resize_factor", "tile_px", "overlap_px", "max_bank", "seed",
                    "threshold_fraction", "brightness_augmentation"):
            assert state["cfg"][key] == c[key], f"bank file differs from this config in {key}"
        self.banks = [LayerBank(f, s) for f, s in state["banks"]]
        self.bank_from = str(bank_file)
        held = [p for i, p in enumerate(train_paths) if i % c["threshold_fraction"] == 0]
        mem = [p for i, p in enumerate(train_paths) if i % c["threshold_fraction"] != 0]
        # full run: identical lists; smoke test: the first few training images only, so a prefix
        assert state["train_paths"][:len(mem)] == [str(p) for p in mem], "memory images differ from the saved bank's"
        if len(mem) < len(state["train_paths"]):
            self.log.info("SMOKE: responses from %d of the bank's %d memory images", len(mem), len(state["train_paths"]))
        self.train_paths = state["train_paths"]
        t = c["trac"]
        rng = np.random.default_rng(c["seed"] + 7)          # own stream: positions, image subset, transforms
        pick = sorted(rng.choice(len(mem), size=min(int(t["max_images"]), len(mem)), replace=False))
        resp = collect_responses(self.features, (load_image(mem[i]) for i in pick), rng, int(t["positions"]))
        self.trac = response_basis(resp, int(t["n_perm"]), float(t["quantile"]), seed=c["seed"] + 7,
                                   device=self.device)
        del resp
        torch.cuda.empty_cache()
        self.log.info("TRAC basis: %d responses from %d images, rank k = %d (top eigenvalues %s, null %s)",
                      self.trac["n"], len(pick), self.trac["k"], np.round(self.trac["eigvals"][:5], 4).tolist(),
                      np.round(self.trac["null_thresholds"][:5], 4).tolist())
        self._U_dev = self.trac["U"].to(self.device)
        self.knns = [GpuKnn(b, self.device, on_demand=bool(c.get("knn_on_demand"))) for b in self.banks]
        self._fit_thresholds(held, val_paths)

    def _banks_shared_pool(self, mem: list[Path], augment, rng: np.random.Generator) -> list[LayerBank]:
        """Original recipe: originals and augmented copies share one candidate pool and one bank of max_bank."""
        c = self.cfg
        pools_f: list[list[torch.Tensor]] = [[] for _ in c["layers"]]
        pools_s: list[list[torch.Tensor]] = [[] for _ in c["layers"]]
        rate = None
        lo, hi = c["brightness_augmentation"]
        copies = 1 + int(c.get("relight_copies", 0) or c.get("aug2d_copies", 0)) if augment else 1
        for img_idx, path in enumerate(mem):
            image = load_image(path)
            variants = [image] + (augment(image, path, rng) if augment else [])
            for v in variants:
                grids = self.features(v, gain=float(rng.uniform(lo, hi)))
                gh, gw, _ = grids[0].shape
                if rate is None:
                    rate = presample_rate(len(mem) * copies, gh * gw, c["max_pool"])
                    self.log.info("token grid %dx%d, %d variants per image, pre-sampling rate %.3f", gh, gw,
                                  copies, rate)
                sel = random_token_subset((gh, gw), rate, rng)
                rows, cols = np.divmod(sel, gw)
                # source keeps pointing at the ORIGINAL training image (the lighting check reads raw pixels)
                src = torch.from_numpy(np.stack([np.full_like(sel, img_idx), rows, cols], 1).astype(np.int32))
                for li, g in enumerate(grids):
                    pools_f[li].append(g.reshape(-1, g.shape[-1])[torch.from_numpy(sel)])
                    pools_s[li].append(src)

        banks = []
        for li in range(len(c["layers"])):
            feats, src = torch.cat(pools_f[li]), torch.cat(pools_s[li])
            idx = density_subsample(feats, c["max_bank"], c["subsampling_iterations"], c["subsampling_knn"],
                                    seed=c["seed"] + li, device=self.device)
            banks.append(LayerBank(feats[idx].contiguous(), src[idx].contiguous()))
            self.log.info("layer %d: pool %d -> bank %d", c["layers"][li], len(feats), len(idx))
        del pools_f, pools_s
        return banks

    def _banks_keep_original(self, mem: list[Path], augment, rng: np.random.Generator) -> list[LayerBank]:
        """Original-preserving bank (step 4, 2026-12-07).

        Why: with one shared pool and one bank of max_bank, the relit copies take two thirds of the pool
        (pre-sampling rate 0.036 instead of B2's 0.107 per image) and density subsampling, which keeps RARE
        patches, favours them further. So the bank holds far fewer patches under the ORIGINAL light than B2's,
        which can raise normal scores, raise the threshold and cost recall, especially under regular light.
        Here the originals get exactly B2's sampling (same rate, same random draws: the relighting and the
        relit copies use a separate random stream) and their own bank of max_bank; the relit copies get a
        separate pool (relit_pool) and are subsampled to an EXTRA relit_bank patches. Final bank per layer =
        max_bank + relit_bank. Sizes are fixed a priori (configs/b2_vitl14_relight_illumnorm_keep.yaml).
        """
        c = self.cfg
        rng_aug = np.random.default_rng(c["seed"] + 1)
        lo, hi = c["brightness_augmentation"]
        n_layers, n_rel = len(c["layers"]), int(c["relight_copies"])
        pf = {k: [[] for _ in range(n_layers)] for k in ("orig", "relit")}
        ps = {k: [[] for _ in range(n_layers)] for k in ("orig", "relit")}
        rate = {}
        for img_idx, path in enumerate(mem):
            image = load_image(path)
            relit = augment(image, path, rng_aug)
            for kind, v in [("orig", image)] + [("relit", r) for r in relit]:
                g = rng if kind == "orig" else rng_aug        # originals: the same draws as B2
                grids = self.features(v, gain=float(g.uniform(lo, hi)))
                gh, gw, _ = grids[0].shape
                if not rate:
                    rate = {"orig": presample_rate(len(mem), gh * gw, c["max_pool"]),
                            "relit": presample_rate(len(mem) * n_rel, gh * gw, c["relit_pool"])}
                    self.log.info("token grid %dx%d, pre-sampling rate originals %.3f, relit copies %.3f",
                                  gh, gw, rate["orig"], rate["relit"])
                sel = random_token_subset((gh, gw), rate[kind], g)
                rows, cols = np.divmod(sel, gw)
                src = torch.from_numpy(np.stack([np.full_like(sel, img_idx), rows, cols], 1).astype(np.int32))
                for li, gr in enumerate(grids):
                    pf[kind][li].append(gr.reshape(-1, gr.shape[-1])[torch.from_numpy(sel)])
                    ps[kind][li].append(src)
        banks = []
        for li in range(n_layers):
            parts = []
            for kind, target, off in (("orig", c["max_bank"], 0), ("relit", c["relit_bank"], 1000)):
                feats, src = torch.cat(pf[kind][li]), torch.cat(ps[kind][li])
                pf[kind][li], ps[kind][li] = [], []          # free the pool as soon as possible (RAM)
                idx = density_subsample(feats, target, c["subsampling_iterations"], c["subsampling_knn"],
                                        seed=c["seed"] + li + off, device=self.device)
                parts.append((feats[idx], src[idx]))
                self.log.info("layer %d %s: pool %d -> bank %d", c["layers"][li], kind, len(feats), len(idx))
                del feats, src
            banks.append(LayerBank(torch.cat([p[0] for p in parts]).contiguous(),
                                   torch.cat([p[1] for p in parts]).contiguous()))
        return banks

    # ---------- lighting-matched retrieval (docs/prereg_lmr.md) ----------
    LMR_VARIANTS = ("matched", "keep8", "allbins", "orig")

    def bin_bounds(self) -> list[int]:
        """Row blocks of an LMR bank: [originals | keep8 control | bin 0 | ... | bin B-1], set by the fit.
        (Block sizes equal max_bank / relit_bank, except in a smoke test where the pools are smaller.)"""
        return self.lmr_bounds

    def _banks_lighting_bins(self, mem: list[Path], augment, rng: np.random.Generator) -> list[LayerBank]:
        """Lighting-matched retrieval bank (2026-12-09, rule fixed in docs/prereg_lmr.md).

        Why: the step-4 bank holds 50k relit patches per layer covering ALL simulated light directions, so the
        directions a given test image needs are thinly covered. Here every memory image gets one relit copy per
        light-direction bin (augment returns them in bin order); each bin gets its own 50k bank. At test time
        only the bin that fits the image best is used, so the query-time bank is as large as step 4's but dense
        in the right lighting. Originals: exactly B2's sampling (same random draws) and their own max_bank bank.
        Control 'keep8': a random relit_pool of the union of all bin pools -> relit_bank (step-4 recipe, same
        copies, no matching). Bank rows per layer: [originals | keep8 | bin 0 | ... | bin B-1] (bin_bounds()).
        """
        c = self.cfg
        rng_aug = np.random.default_rng(c["seed"] + 1)
        lo, hi = c["brightness_augmentation"]
        n_layers, n_bins = len(c["layers"]), int(c["light_bins"])
        kinds = ["orig"] + [f"bin{b}" for b in range(n_bins)]
        pf = {k: [[] for _ in range(n_layers)] for k in kinds}
        ps = {k: [[] for _ in range(n_layers)] for k in kinds}
        rate = {}
        for img_idx, path in enumerate(mem):
            image = load_image(path)
            relit = augment(image, path, rng_aug)
            assert len(relit) == n_bins, "augment must return one copy per light bin"
            for kind, v in [("orig", image)] + [(f"bin{b}", r) for b, r in enumerate(relit)]:
                g = rng if kind == "orig" else rng_aug
                grids = self.features(v, gain=float(g.uniform(lo, hi)))
                gh, gw, _ = grids[0].shape
                if not rate:
                    rate = {"orig": presample_rate(len(mem), gh * gw, c["max_pool"]),
                            "bin": presample_rate(len(mem), gh * gw, c["relit_pool"])}
                    self.log.info("token grid %dx%d, pre-sampling rate originals %.3f, each light bin %.3f",
                                  gh, gw, rate["orig"], rate["bin"])
                sel = random_token_subset((gh, gw), rate["orig" if kind == "orig" else "bin"], g)
                rows, cols = np.divmod(sel, gw)
                src = torch.from_numpy(np.stack([np.full_like(sel, img_idx), rows, cols], 1).astype(np.int32))
                for li, gr in enumerate(grids):
                    pf[kind][li].append(gr.reshape(-1, gr.shape[-1])[torch.from_numpy(sel)])
                    ps[kind][li].append(src)
        banks = []
        for li in range(n_layers):
            pools = {k: (torch.cat(pf[k][li]), torch.cat(ps[k][li])) for k in kinds}
            for k in kinds:
                pf[k][li], ps[k][li] = [], []
            # keep8 control: random relit_pool tokens from the union of the bin pools (fixed seed)
            uf = torch.cat([pools[f"bin{b}"][0] for b in range(n_bins)])
            us = torch.cat([pools[f"bin{b}"][1] for b in range(n_bins)])
            pick = torch.randperm(len(uf), generator=torch.Generator().manual_seed(c["seed"] + 500 + li))[:c["relit_pool"]]
            pools["keep8"] = (uf[pick], us[pick])
            del uf, us
            parts = []
            order = [("orig", c["max_bank"], 0), ("keep8", c["relit_bank"], 1000)] + \
                    [(f"bin{b}", c["relit_bank"], 2000 + b) for b in range(n_bins)]
            for kind, target, off in order:
                feats, src = pools.pop(kind)
                idx = density_subsample(feats, target, c["subsampling_iterations"], c["subsampling_knn"],
                                        seed=c["seed"] + li + off, device=self.device)
                parts.append((feats[idx], src[idx]))
                self.log.info("layer %d %s: pool %d -> bank %d", c["layers"][li], kind, len(feats), len(idx))
                del feats, src
            bounds = [0] + np.cumsum([len(p[0]) for p in parts]).tolist()
            assert li == 0 or bounds == self.lmr_bounds, "block sizes differ between layers"
            self.lmr_bounds = bounds
            banks.append(LayerBank(torch.cat([p[0] for p in parts]).contiguous(),
                                   torch.cat([p[1] for p in parts]).contiguous()))
        return banks

    @torch.no_grad()
    def predict_bins(self, image: np.ndarray) -> dict:
        """All LMR maps of one image (same size/scaling as predict()) + the chosen light bin.

        b* = the bin whose bank gives the smallest mean nearest-neighbour distance over all tokens and layers
        (no labels: 'which simulated light direction explains this image best'). Maps per layer:
        orig = d_orig, keep8 = min(d_orig, d_keep8), matched = min(d_orig, d_bin*), allbins = min(d_orig, min_b d_b).
        """
        c = self.cfg
        bounds = self.bin_bounds()
        h, w = image.shape[:2]
        out_hw = (h // c["eval_downscale"], w // c["eval_downscale"])
        per_layer = []
        for grid, knn in zip(self.features(image), self.knns):
            gh, gw, ch = grid.shape
            per_layer.append(((knn.query_segments(grid.reshape(-1, ch), bounds) / ch), gh, gw))
        bin_cost = torch.stack([d[:, 2:].mean(0) for d, _, _ in per_layer]).mean(0)      # B values
        b = int(bin_cost.argmin())
        maps = {v: [] for v in self.LMR_VARIANTS}
        wins = 0
        for d, gh, gw in per_layer:
            cols = {"orig": d[:, 0], "keep8": torch.minimum(d[:, 0], d[:, 1]),
                    "matched": torch.minimum(d[:, 0], d[:, 2 + b]),
                    "allbins": torch.minimum(d[:, 0], d[:, 2:].min(1).values)}
            wins += int((d[:, 2 + b] < d[:, 0]).sum())
            for v, x in cols.items():
                maps[v].append(F.interpolate(x.reshape(1, 1, gh, gw), size=out_hw, mode="bilinear",
                                             align_corners=False)[0, 0])
        res = {v: torch.stack(m).mean(0).numpy().astype(np.float32) for v, m in maps.items()}
        res["bin"] = b
        res["bin_cost"] = bin_cost.numpy().tolist()
        res["share_relit"] = wins / sum(len(d) for d, _, _ in per_layer)
        return res

    def _fit_thresholds(self, held: list[Path], val_paths: list[Path] | None) -> None:
        c = self.cfg
        if c.get("light_bins"):        # LMR: one threshold per map variant; held-out maps kept for later (gf)
            self.heldout = {v: [] for v in self.LMR_VARIANTS}
            self.heldout_bins = []
            for p in held:
                r = self.predict_bins(load_image(p))
                for v in self.LMR_VARIANTS:
                    self.heldout[v].append(r[v])
                self.heldout_bins.append(r["bin"])
            self.variant_thresholds = {
                v: {"superadd": float(np.percentile(np.concatenate([m.ravel() for m in self.heldout[v]]),
                                                    c["threshold_percentile"]) * c["threshold_factor"])}
                for v in self.LMR_VARIANTS}
            self.threshold = self.variant_thresholds["matched"]["superadd"]
            self.thresholds = {"superadd": self.threshold}
            self.log.info("LMR thresholds %s; held-out bins %s", {v: round(t["superadd"], 5) for v, t in
                          self.variant_thresholds.items()}, np.bincount(self.heldout_bins, minlength=int(c["light_bins"])).tolist())
            return
        # Threshold from held-out NORMAL training images only (no test data).
        maps = [self.predict(load_image(p)) for p in held]
        if c.get("keep_heldout_maps"):       # written by scripts/04 in the scripts/19 layout (no bank on disk)
            self.heldout_maps = maps
        scores = np.concatenate([m.ravel() for m in maps])
        self.threshold = float(np.percentile(scores, c["threshold_percentile"]) * c["threshold_factor"])
        self.thresholds = {"superadd": self.threshold}
        self.log.info("threshold superadd = P%g x %.3f = %.5f", c["threshold_percentile"], c["threshold_factor"],
                      self.threshold)
        if val_paths:
            v = np.concatenate([self.predict(load_image(p)).ravel() for p in val_paths])
            self.thresholds["val_mean3std"] = float(v.mean() + 3 * v.std())
            self.log.info("threshold val_mean3std = %.5f (%d validation images)", self.thresholds["val_mean3std"],
                          len(val_paths))

    # ---------- inference ----------
    @torch.no_grad()
    def predict(self, image: np.ndarray, return_nn: bool = False):
        """Anomaly map at 1/eval_downscale of the original resolution (float32 HxW).

        With return_nn=True also returns, per layer, the bank index of the nearest
        neighbour of every token (gh x gw int64) - the lighting check uses these.
        """
        c = self.cfg
        if c.get("light_bins"):        # LMR bank: the main map is the lighting-matched one
            assert not return_nn, "return_nn is not supported for the LMR bank"
            return self.predict_bins(image)["matched"]
        h, w = image.shape[:2]
        out_hw = (h // c["eval_downscale"], w // c["eval_downscale"])
        maps, nns = [], []
        n_layers = len(self.knns)
        for li, (grid, knn) in enumerate(zip(self.features(image), self.knns)):
            gh, gw, ch = grid.shape
            d, idx = knn.query(grid.reshape(-1, ch), k=1)
            if self.trac is not None and li == n_layers - 1:   # TRAC-AD-style: correct the deepest layer only
                d = self._trac_distance(grid.reshape(-1, ch), idx[:, 0], li)[:, None]
            m = (d[:, 0] / ch).reshape(1, 1, gh, gw)
            maps.append(F.interpolate(m, size=out_hw, mode="bilinear", align_corners=False)[0, 0])
            nns.append(idx[:, 0].reshape(gh, gw))
        amap = torch.stack(maps).mean(0).numpy().astype(np.float32)
        return (amap, nns) if return_nn else amap

    @torch.no_grad()
    def _trac_distance(self, q: torch.Tensor, nn_idx: torch.Tensor, li: int, chunk: int = 4096) -> torch.Tensor:
        """|| (I - U U^T)(q - m) || with m = the token's nearest bank patch (kept fixed). M-vector on CPU."""
        from src.baselines.trac_ad import corrected_norm
        bank = self.banks[li].feats
        out = []
        for s in range(0, len(q), chunk):
            delta = (q[s:s + chunk].to(self.device, torch.float32)
                     - bank[nn_idx[s:s + chunk]].to(self.device, torch.float32))
            out.append(corrected_norm(delta, self._U_dev).cpu())
        return torch.cat(out)

    @torch.no_grad()
    def predict_split(self, image: np.ndarray) -> dict[str, np.ndarray | float]:
        """Dual-distance prediction for the original-preserving bank (cfg relit_bank; lighting attribution).

        Per layer and token: d_orig = distance to the nearest ORIGINAL-light bank patch, d_relit = to the
        nearest relit patch. Returns maps (same size/scaling as predict()):
          'orig'  - anomaly map against the originals only (what B2-with-our-features would see)
          'relit' - anomaly map against the relit copies only
          'union' - per-layer min(d_orig, d_relit), averaged: identical to predict() (sanity check)
        and 'share_relit' = share of tokens (all layers) whose nearest patch is a relit one: a label-free
        measure of how much the image's lighting differs from training.
        """
        c = self.cfg
        n_orig = int(c["max_bank"])
        h, w = image.shape[:2]
        out_hw = (h // c["eval_downscale"], w // c["eval_downscale"])
        maps = {"orig": [], "relit": [], "union": []}
        relit_wins, n_tok = 0, 0
        for grid, knn, bank in zip(self.features(image), self.knns, self.banks):
            assert len(bank.feats) == n_orig + int(c["relit_bank"]), "bank is not [originals | relit]"
            gh, gw, ch = grid.shape
            d_o, d_r = knn.query_split(grid.reshape(-1, ch), n_orig)
            relit_wins += int((d_r < d_o).sum())
            n_tok += d_o.numel()
            for k, d in (("orig", d_o), ("relit", d_r), ("union", torch.minimum(d_o, d_r))):
                m = (d / ch).reshape(1, 1, gh, gw)
                maps[k].append(F.interpolate(m, size=out_hw, mode="bilinear", align_corners=False)[0, 0])
        out: dict[str, np.ndarray | float] = {k: torch.stack(v).mean(0).numpy().astype(np.float32)
                                              for k, v in maps.items()}
        out["share_relit"] = relit_wins / n_tok
        return out

    # ---------- persistence ----------
    @classmethod
    def load(cls, path: Path, device: str = "cuda", log: logging.Logger | None = None,
             on_demand: bool = False) -> "DinoKnnDetector":
        """Rebuild a fitted detector from save(): same config, banks, thresholds and training-image list.
        on_demand=True keeps the banks in RAM instead of VRAM even if the saved config did not (same numbers)."""
        state = torch.load(path, weights_only=False)
        det = cls({**state["cfg"], **({"knn_on_demand": True} if on_demand else {})}, device, log)
        det.threshold = state["threshold"]
        det.thresholds = state.get("thresholds", {"superadd": state["threshold"]})
        det.train_paths = state["train_paths"]
        det.variant_thresholds = state.get("variant_thresholds")
        det.lmr_bounds = state.get("lmr_bounds")
        det.hist_ref = state.get("hist_ref")
        det.trac = state.get("trac")
        det.bank_from = state.get("bank_from")
        if det.trac is not None:
            det._U_dev = det.trac["U"].to(device)
        banks = state["banks"] if state.get("banks") is not None else torch.load(det.bank_from, weights_only=False)["banks"]
        det.banks = [LayerBank(f, s) for f, s in banks]
        det.knns = [GpuKnn(b, device, on_demand=bool(det.cfg.get("knn_on_demand"))) for b in det.banks]
        return det

    def save(self, path: Path) -> None:
        torch.save({"cfg": self.cfg, "threshold": self.threshold, "thresholds": self.thresholds, "train_paths": self.train_paths,
                    "variant_thresholds": getattr(self, "variant_thresholds", None),
                    "lmr_bounds": getattr(self, "lmr_bounds", None),
                    "hist_ref": self.hist_ref, "trac": self.trac, "bank_from": self.bank_from,
                    # TRAC: the banks are B2's unchanged -> store only a pointer to B2's bank file (saves ~0.8 GB)
                    "banks": None if self.bank_from else [(b.feats, b.source) for b in self.banks]}, path)
