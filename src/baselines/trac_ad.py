"""TRAC-AD-style residual correction, re-implemented on our B2 host (competitor; project plan section 6).

Source: Chen, Zhu, Tian, "TRAC-AD", Electronics 2026, 15, 5488, Sections 3.3-3.5 (full text read 2026-12-14).

The idea in plain words:
  1. Take normal training images and apply simple lighting edits that keep every pixel in place (brightness,
     contrast, gamma, colour gains, a ramp gradient, vignetting, a soft shadow; src/verify/photometric2d.py).
  2. At the same token positions, record how the DEEPEST-layer feature changes: r = f(T(x), p) - f(x, p).
     These "responses" show in which feature directions lighting moves a normal patch.
  3. PCA of the responses gives a few main directions U (the "response subspace"). How many to keep (k) is
     decided by parallel analysis: keep a direction only if it is stronger than the same-rank direction of
     shuffled data (where each feature dimension is shuffled independently, so no real structure is left).
  4. At test time, after the nearest normal patch is found, the deepest-layer residual delta = q - m is
     scored as || delta - U U^T delta ||: the part of the difference that looks like lighting is removed,
     the rest still counts. The other layers are not changed, and the memory bank is not changed.

What is the same as the paper: the transform family and ranges, 64 token positions per fitting image reused
across the 7 transformed views (one view per transform type), centring before PCA, parallel analysis with
100 permutation replicates and the 95th percentile, correction of the deepest layer only (block 23 of
ViT-L/14), scoring by the norm of the projected residual.
What differs (all listed in docs/deviations.md): the HOST is our B2 (SuperADD recipe), not the paper's base
pipeline (no fused-feature retrieval, no feature l2-normalisation, no dual-scale Hann-window fusion, no quantile
calibration); the reference patch for the deepest layer is that layer's own nearest neighbour (B2 retrieves
per layer); responses come from at most `max_images` fitting images (paper: all), to bound GPU time.
"""
from __future__ import annotations

import numpy as np
import torch

from src.verify.photometric2d import KINDS, transform_2d


@torch.no_grad()
def collect_responses(features_fn, images, rng: np.random.Generator, positions: int = 64,
                      layer: int = -1) -> torch.Tensor:
    """Paired responses r = f(T(x), p) - f(x, p) of one feature layer. Returns n x d float32 (CPU).

    features_fn: image -> list of per-layer grids (gh x gw x d), i.e. the detector's own feature function,
    so the responses live in exactly the space the detector scores in. For every image, `positions` token
    positions are drawn once and reused for all 7 transform types (one transformed view per type)."""
    out = []
    for image in images:
        base = features_fn(image)[layer]
        gh, gw, d = base.shape
        flat = base.reshape(-1, d).float()
        pos = torch.from_numpy(rng.choice(gh * gw, size=min(positions, gh * gw), replace=False))
        for kind in KINDS:
            moved = features_fn(transform_2d(image, rng, kind)[0])[layer]
            assert moved.shape == base.shape, "a transform changed the token grid"
            out.append(moved.reshape(-1, d).float()[pos] - flat[pos])
    return torch.cat(out)


@torch.no_grad()
def response_basis(responses: torch.Tensor, n_perm: int = 100, quantile: float = 0.95, seed: int = 0,
                   device: str = "cuda") -> dict:
    """PCA basis of the centred responses with the rank chosen by parallel analysis (paper Eqs. 4-5).

    Returns {'U': d x k float32 CPU, 'k', 'eigvals' (top 50), 'null_thresholds' (top 50), 'n'}.
    k = number of leading eigenvalues that each exceed the `quantile` of the null eigenvalues at the same rank;
    the count stops at the first one that does not (k = 0 is possible: then nothing is corrected)."""
    r = responses.to(device, torch.float32)
    n, d = r.shape
    rc = r - r.mean(0, keepdim=True)
    evals, evecs = torch.linalg.eigh(rc.T @ rc / (n - 1))           # ascending order
    evals, evecs = evals.flip(0), evecs.flip(1)
    gen = torch.Generator(device=device).manual_seed(seed)
    null = torch.empty(n_perm, d, device=device)
    for b in range(n_perm):
        # permute the observations independently within every feature dimension (column)
        order = torch.argsort(torch.rand(n, d, generator=gen, device=device), dim=0)
        rp = torch.gather(rc, 0, order)
        rp = rp - rp.mean(0, keepdim=True)                           # unchanged in theory; guards rounding
        null[b] = torch.linalg.eigvalsh(rp.T @ rp / (n - 1)).flip(0)
        del order, rp
    tau = torch.quantile(null, quantile, dim=0)
    above = (evals > tau).cpu().numpy()
    k = int(np.argmin(above)) if not above.all() else d               # first False = number kept
    return {"U": evecs[:, :k].float().cpu().contiguous(), "k": k, "n": n,
            "eigvals": evals[:50].cpu().tolist(), "null_thresholds": tau[:50].cpu().tolist()}


def corrected_norm(delta: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
    """|| delta - U (U^T delta) || per row (paper Eqs. 6 and 11). delta: M x d, U: d x k (same device)."""
    if U.shape[1] == 0:
        return delta.norm(dim=1)
    return (delta - (delta @ U) @ U.T).norm(dim=1)
