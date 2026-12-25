"""Method 1: test-time illumination inversion in feature space.

Idea in one sentence: for each test image, find the smooth, physically plausible lighting
correction that makes the image look most NORMAL to the memory bank, undo it, then score.

Why this should work where the per-patch check failed (docs/method_notes.md):
  * the per-patch check compared each region with ONE nearest normal patch, usually from a
    different physical part, so texture mismatch swamped the lighting signal;
  * here the "reference" is the whole memory bank: the objective is the detector's own
    anomaly score, so no single pixel reference is needed.

Why it cannot simply erase defects:
  * the correction is a LOW-ORDER smooth field (a degree-2 polynomial over the image, plus a
    global gamma and, for colour, per-channel gains): it cannot create a local bump that
    cancels a scratch or a stain;
  * the objective is a TRIMMED mean of token scores: the most anomalous `trim` share of tokens
    (where defects live) does not pull on the fit.

Correction model (applied to the test image x in [0, 1], per pixel (u, v) in [-1, 1]^2):
    y = clip( exp(Gpoly(u, v) + g_c) * x ** gamma + Opoly(u, v), 0, 1 )
Gpoly (log-gain field) and Opoly (offset field) share the polynomial terms; g_c is a per-channel
log-gain (colour only, mean-zero so it does not duplicate the global gain); gamma = exp(lg).
At the start every parameter is 0 -> identity.

Gradients flow: correction -> ImageNet normalisation -> DINOv2 tiles -> features ->
distance to the (fixed) nearest bank feature. The nearest-neighbour index is recomputed
without gradient at every step (it can change as the correction changes).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from src.features.backbone import IMAGENET_MEAN, IMAGENET_STD, axis_tile_starts


def poly_basis(h: int, w: int, degree: int, device: str) -> torch.Tensor:
    """K x h x w polynomial terms in normalised coordinates, WITHOUT the constant term
    (the constant is a separate global parameter)."""
    v, u = torch.meshgrid(torch.linspace(-1, 1, h, device=device), torch.linspace(-1, 1, w, device=device),
                          indexing="ij")
    terms = [u ** i * v ** j for i in range(degree + 1) for j in range(degree + 1 - i) if i + j > 0]
    return torch.stack(terms)


@dataclass
class InversionResult:
    params: dict                     # fitted parameters (numpy)
    loss_start: float                # trimmed score before / after (same token subset definition)
    loss_end: float
    history: list = field(default_factory=list)


class IlluminationInverter:
    def __init__(self, detector, cfg: dict):
        """detector: a fitted DinoKnnDetector (its model, banks and config are reused).
        cfg keys: inv_degree, inv_iters, inv_lr, inv_trim, inv_tiles_per_step, inv_reg, inv_seed,
                  inv_gamma (bool), inv_offset (bool)."""
        self.det, self.cfg = detector, cfg
        self.dev = detector.device
        self.banks = [k.bank for k in detector.knns]          # float32, on the GPU
        self.mean = torch.tensor(IMAGENET_MEAN, device=self.dev).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=self.dev).view(1, 3, 1, 1)
        for p in self.det.model.parameters():
            p.requires_grad_(False)

    # ---------- the correction ----------
    def _init_params(self, n_terms: int, colour: bool) -> dict[str, torch.Tensor]:
        z = lambda *s: torch.zeros(*s, device=self.dev, requires_grad=True)   # noqa: E731
        p = {"g0": z(1), "g": z(n_terms)}
        if self.cfg.get("inv_offset", True):
            p["o0"] = z(1); p["o"] = z(n_terms)
        if self.cfg.get("inv_gamma", True):
            p["lg"] = z(1)
        if colour:
            p["gc"] = z(3)
        return p

    @staticmethod
    def apply(x: torch.Tensor, p: dict[str, torch.Tensor], basis: torch.Tensor) -> torch.Tensor:
        """x: 1x3xhxw in [0, 1]; basis: K x h x w. Returns the corrected image in [0, 1]."""
        logg = p["g0"] + torch.einsum("k,khw->hw", p["g"], basis)
        y = x.clamp_min(1e-4) ** torch.exp(p["lg"]) if "lg" in p else x
        gain = torch.exp(logg)[None, None]
        if "gc" in p:
            gain = gain * torch.exp(p["gc"] - p["gc"].mean()).view(1, 3, 1, 1)
        y = y * gain
        if "o0" in p:
            y = y + (p["o0"] + torch.einsum("k,khw->hw", p["o"], basis))[None, None]
        return y.clamp(0, 1)

    # ---------- the objective ----------
    def _tile_scores(self, xn: torch.Tensor, y0: int, x0: int, gh: int, gw: int) -> torch.Tensor:
        """Per-token anomaly scores (averaged over layers) of the kept centre of one tile, with grad."""
        c, patch = self.det.cfg, self.det.patch
        tt, ot = c["tile_px"] // patch, c["overlap_px"] // patch
        th, tw = min(tt, gh), min(tt, gw)
        tile = xn[:, :, y0 * patch:(y0 + th) * patch, x0 * patch:(x0 + tw) * patch]
        with torch.autocast("cuda", dtype=torch.float16):
            feats = self.det.model.get_intermediate_layers(tile, n=c["layers"], reshape=True, norm=False)
        ky0, kx0 = (0 if y0 == 0 else ot), (0 if x0 == 0 else ot)
        ky1, kx1 = (th if y0 + th >= gh else th - ot), (tw if x0 + tw >= gw else tw - ot)
        score = 0
        for f, bank, knn in zip(feats, self.banks, self.det.knns):
            q = f[0, :, ky0:ky1, kx0:kx1].reshape(f.shape[1], -1).T.float()          # M x C
            with torch.no_grad():
                _, idx = knn.query(q.detach(), k=1)
            nn = bank[idx[:, 0].to(self.dev)]
            score = score + (q - nn).norm(dim=1) / q.shape[1]
        return score / len(feats)

    def _trimmed(self, s: torch.Tensor) -> torch.Tensor:
        k = max(1, int(round(len(s) * (1 - self.cfg["inv_trim"]))))
        return torch.topk(s, k, largest=False).values.mean()

    # ---------- fitting ----------
    def fit(self, image: np.ndarray) -> InversionResult:
        c, dc = self.cfg, self.det.cfg
        patch = self.det.patch
        rng = np.random.default_rng(c.get("inv_seed", 0))
        colour = image.ndim == 3
        x = torch.from_numpy(image).to(self.dev).float() / 255.0
        x = x[None, None] if x.ndim == 2 else x.permute(2, 0, 1)[None]
        h, w = image.shape[:2]
        nh = max(patch, round(h * dc["resize_factor"] / patch) * patch)
        nw = max(patch, round(w * dc["resize_factor"] / patch) * patch)
        # Resize once (no grad); the smooth correction is applied at model resolution. A smooth gain/offset
        # commutes with resizing; gamma nearly does (differences only at sharp edges).
        x = F.interpolate(x, size=(nh, nw), mode="bicubic", antialias=True, align_corners=False).clamp(0, 1)
        if x.shape[1] == 1:
            x = x.expand(-1, 3, -1, -1)
        basis = poly_basis(nh, nw, c["inv_degree"], self.dev)
        p = self._init_params(len(basis), colour)
        opt = torch.optim.Adam(p.values(), lr=c["inv_lr"])
        gh, gw = nh // patch, nw // patch
        tt, ot = dc["tile_px"] // patch, dc["overlap_px"] // patch
        tiles = [(a, b) for a in axis_tile_starts(gh, tt, ot) for b in axis_tile_starts(gw, tt, ot)]
        hist = []
        for it in range(c["inv_iters"]):
            pick = rng.choice(len(tiles), size=min(c["inv_tiles_per_step"], len(tiles)), replace=False)
            opt.zero_grad(set_to_none=True)
            total = 0.0
            for ti in pick:
                xn = (self.apply(x, p, basis) - self.mean) / self.std
                loss = self._trimmed(self._tile_scores(xn, *tiles[ti], gh, gw)) / len(pick)
                loss.backward()                      # one tile at a time keeps the activation memory small
                total += float(loss)
            reg = c["inv_reg"] * sum((v ** 2).sum() for v in p.values())
            reg.backward()
            opt.step()
            hist.append(total)
        with torch.no_grad():
            final = self._full_loss(x, p, basis, tiles, gh, gw)
            start = self._full_loss(x, {k: torch.zeros_like(v) for k, v in p.items()}, basis, tiles, gh, gw)
        return InversionResult({k: v.detach().cpu().numpy() for k, v in p.items()}, start, final, hist)

    @torch.no_grad()
    def _full_loss(self, x, p, basis, tiles, gh, gw) -> float:
        xn = (self.apply(x, p, basis) - self.mean) / self.std
        return float(self._trimmed(torch.cat([self._tile_scores(xn, a, b, gh, gw) for a, b in tiles])))

    # ---------- applying the fitted correction at full resolution ----------
    def correct_image(self, image: np.ndarray, params: dict) -> np.ndarray:
        """Apply the fitted correction to the full-resolution uint8 image (same model, finer grid)."""
        h, w = image.shape[:2]
        p = {k: torch.from_numpy(v).to(self.dev) for k, v in params.items()}
        basis = poly_basis(h, w, self.cfg["inv_degree"], self.dev)
        x = torch.from_numpy(image).to(self.dev).float() / 255.0
        x = x[None, None].expand(-1, 3, -1, -1) if x.ndim == 2 else x.permute(2, 0, 1)[None]
        with torch.no_grad():
            y = self.apply(x, p, basis)
        y = (y[0].permute(1, 2, 0) * 255 + 0.5).clamp(0, 255).byte().cpu().numpy()
        return y[..., 0] if image.ndim == 2 else y

    def gain_map(self, params: dict, h: int, w: int) -> np.ndarray:
        """The fitted multiplicative field exp(Gpoly) (no gamma/offset), for figures and the demo."""
        basis = poly_basis(h, w, self.cfg["inv_degree"], "cpu")
        g = float(params["g0"][0]) + np.einsum("k,khw->hw", params["g"], basis.numpy())
        return np.exp(g)
