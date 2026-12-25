"""query_segments (lighting-matched retrieval) must equal brute-force per-block nearest-neighbour distances."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.memory.bank import GpuKnn, LayerBank  # noqa: E402


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GpuKnn needs CUDA")
def test_query_segments_matches_bruteforce():
    torch.manual_seed(0)
    feats, q = torch.randn(1000, 16).half(), torch.randn(300, 16)
    knn = GpuKnn(LayerBank(feats, torch.zeros(1000, 3, dtype=torch.int32)), "cuda", on_demand=True)
    bounds = [0, 400, 500, 800, 1000]
    got = knn.query_segments(q, bounds)
    ref = torch.stack([torch.cdist(q, feats[a:b].float()).min(1).values for a, b in zip(bounds[:-1], bounds[1:])], 1)
    assert torch.allclose(got, ref, atol=1e-4)
    d_first, d_rest = knn.query_split(q, 400)
    assert torch.allclose(got[:, 0], d_first) and torch.allclose(got[:, 1:].min(1).values, d_rest)
