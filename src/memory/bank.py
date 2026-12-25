"""Memory bank of normal patch features: building, subsampling and nearest-neighbour search.

Why: a test patch is anomalous if no patch from the normal training images
looks like it. We store features of normal patches ("memory bank") and score
each test patch by its distance to the nearest stored patch.

Two practical problems on our laptop, and how we solve them:
1. Too many patches: a category has about 300 training images x about 10k tokens
   = about 3M patches per layer (about 2.3 GB per layer in float16). We
   (a) randomly pre-sample tokens per image so the candidate pool stays below
   `max_pool` patches, then (b) apply SuperADD's density-based subsampling down
   to `max_bank` patches. It keeps rare patches and thins out the very common
   ones (e.g. plain background), so the bank stays diverse.
2. Retrieval for the lighting check: for every stored patch we also keep where
   it came from (training image index, token row, token column). The lighting
   check can then fetch the matching pixel crop from the normal image.

Nearest-neighbour search runs on the GPU in float32 chunks with plain torch
(like SuperADD). 100k x 384 float32 = 154 MB per layer, which fits in 4 GB.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class LayerBank:
    feats: torch.Tensor      # N x C float16 (CPU) - normal patch features
    source: torch.Tensor     # N x 3 int32 (CPU)   - (train image index, token row, token col)


def density_subsample(feats: torch.Tensor, target: int, iterations: int = 100, knn: int = 100,
                      seed: int = 0, device: str = "cuda") -> torch.Tensor:
    """Return indices of about `target` points, preferring points in sparse regions of feature space.

    Follows SuperADD's code (nearest_neighbor.subsampling_distance_based_fast):
      * split the candidates randomly into `iterations` subsets;
      * in each subset, the starting radius tau = mean(distance to the `knn` nearest neighbours) / 10;
      * grow tau by x1.1 until the expected number kept, sum(1 / (neighbours within tau + 1)),
        is at most the subset's share of the target;
      * keep each point with probability 1 / (neighbours within tau + 1);
      * if too few points were kept overall, add random points back.
    A point with many near-duplicates has a low keep probability; a rare point is almost always kept.
    """
    n = feats.shape[0]
    if n <= target:
        return torch.arange(n)
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=gen)
    subsets = torch.tensor_split(perm, iterations)
    kept = []
    for sub in subsets:
        x = feats[sub].to(device, torch.float32)
        d = torch.cdist(x, x)                                   # m x m distances
        k = min(knn + 1, x.shape[0])
        tau = d.topk(k, largest=False).values[:, 1:].mean() / 10
        share = target * len(sub) / n
        while True:
            counts = (d < tau).sum(1) - 1                       # neighbours within tau, excluding itself
            keep_p = 1.0 / (counts.float() + 1.0)
            if keep_p.sum() <= share or counts.min() >= len(sub) - 1:   # second test: cannot shrink further
                break
            tau = tau * 1.1
        draw = torch.rand(len(sub), generator=gen).to(device) < keep_p
        kept.append(sub[draw.cpu()])
        del d, x
    idx = torch.cat(kept)
    if len(idx) < target:                                       # top up with random points
        rest = perm[~torch.isin(perm, idx)]
        extra = rest[torch.randperm(len(rest), generator=gen)[:target - len(idx)]]
        idx = torch.cat([idx, extra])
    return idx


class GpuKnn:
    """Exact L2 nearest-neighbour search against one layer's bank, on the GPU in float32 chunks."""

    def __init__(self, bank: LayerBank, device: str = "cuda", chunk: int = 1024, on_demand: bool = False):
        """on_demand: keep the bank in CPU RAM and copy it to the GPU only during query(). Needed when all
        layers' banks together do not fit in 4 GB VRAM (e.g. ViT-L with the larger original-preserving bank,
        step 4); costs one CPU->GPU copy per layer per image. Results are identical."""
        self.on_demand = on_demand
        self.device = device
        if on_demand:   # keep the float16 bank in RAM (half the memory); converted to float32 on the GPU per query,
            self.bank = bank.feats                # which gives exactly the same numbers (the bank IS float16)
            self.bank_sq = (bank.feats.to(torch.float32) ** 2).sum(1)
        else:
            self.bank = bank.feats.to(device, torch.float32)
            self.bank_sq = (self.bank ** 2).sum(1)
        self.chunk = chunk // 2 if on_demand else chunk

    @torch.no_grad()
    def query(self, q: torch.Tensor, k: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
        """q: M x C. Returns (distances M x k, bank indices M x k) on CPU, nearest first."""
        bank = self.bank.to(self.device, torch.float32) if self.on_demand else self.bank
        bank_sq = self.bank_sq.to(self.device) if self.on_demand else self.bank_sq
        dists, idxs = [], []
        for start in range(0, q.shape[0], self.chunk):
            x = q[start:start + self.chunk].to(self.device, torch.float32)
            # ||x - b||^2 = ||x||^2 + (||b||^2 - 2 x.b). The bracket is one fused matrix op (addmm);
            # ||x||^2 is the same for every b, so it is added only after the nearest b is found.
            part = torch.addmm(bank_sq[None], x, bank.T, beta=1.0, alpha=-2.0)
            if k == 1:
                val, ind = part.min(dim=1, keepdim=True)
            else:
                val, ind = part.topk(k, dim=1, largest=False)
            d2 = (val + (x ** 2).sum(1, keepdim=True)).clamp_min_(0)   # rounding can give tiny negatives
            dists.append(d2.sqrt().cpu())
            idxs.append(ind.cpu())
        return torch.cat(dists), torch.cat(idxs)

    @torch.no_grad()
    def query_split(self, q: torch.Tensor, n_first: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Nearest-neighbour distance to the first n_first bank rows and, separately, to the rest.

        Used with the original-preserving bank (rows [0, n_first) = patches under the ORIGINAL training light,
        the rest = physically relit copies): d_orig says how unusual a test patch is for the real training
        images, d_relit how unusual it is for the same images under simulated light. min(d_orig, d_relit) is
        exactly the distance query() returns. Returns two M-vectors on CPU."""
        bank = self.bank.to(self.device, torch.float32) if self.on_demand else self.bank
        bank_sq = self.bank_sq.to(self.device) if self.on_demand else self.bank_sq
        d_first, d_rest = [], []
        for start in range(0, q.shape[0], self.chunk):
            x = q[start:start + self.chunk].to(self.device, torch.float32)
            part = torch.addmm(bank_sq[None], x, bank.T, beta=1.0, alpha=-2.0)
            xx = (x ** 2).sum(1)
            for out, sl in ((d_first, part[:, :n_first]), (d_rest, part[:, n_first:])):
                out.append((sl.min(dim=1).values + xx).clamp_min_(0).sqrt().cpu())
        return torch.cat(d_first), torch.cat(d_rest)


    @torch.no_grad()
    def query_segments(self, q: torch.Tensor, bounds: list[int]) -> torch.Tensor:
        """Nearest-neighbour distance to each consecutive block of bank rows, in one pass.

        bounds = [0, b1, b2, ..., N]: block s is rows [bounds[s], bounds[s+1]). Used by lighting-matched retrieval
        (blocks = originals, keep8 control, one block per light-direction bin). Returns M x S distances on CPU.
        query_split(q, n) is the special case bounds = [0, n, N]."""
        bank = self.bank.to(self.device, torch.float32) if self.on_demand else self.bank
        bank_sq = self.bank_sq.to(self.device) if self.on_demand else self.bank_sq
        out = []
        for start in range(0, q.shape[0], self.chunk):
            x = q[start:start + self.chunk].to(self.device, torch.float32)
            part = torch.addmm(bank_sq[None], x, bank.T, beta=1.0, alpha=-2.0)
            xx = (x ** 2).sum(1, keepdim=True)
            mins = torch.stack([part[:, a:b].min(dim=1).values for a, b in zip(bounds[:-1], bounds[1:])], 1)
            out.append((mins + xx).clamp_min_(0).sqrt().cpu())
            del part
        return torch.cat(out)


def presample_rate(n_images: int, tokens_per_image: int, max_pool: int) -> float:
    """Fraction of tokens to keep per image so that the candidate pool stays below max_pool."""
    return min(1.0, max_pool / max(1, n_images * tokens_per_image))


def random_token_subset(grid_hw: tuple[int, int], rate: float, rng: np.random.Generator) -> np.ndarray:
    """Flat indices of a random subset of the tokens of one image."""
    n = grid_hw[0] * grid_hw[1]
    m = max(1, int(round(n * rate)))
    return np.sort(rng.choice(n, size=m, replace=False))
