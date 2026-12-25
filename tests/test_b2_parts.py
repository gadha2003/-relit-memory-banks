"""Unit tests for B2 building blocks: tiling, subsampling, kNN, post-processing, metrics."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baselines.postprocess import binarize  # noqa: E402
from src.eval.metrics import downscale_pair, f1_from_counts, seg_counts  # noqa: E402
from src.features.backbone import axis_tile_starts, extract_feature_grids  # noqa: E402
from src.memory.bank import GpuKnn, LayerBank, density_subsample  # noqa: E402


class FakeViT(torch.nn.Module):
    """Returns, per layer, a feature map whose channels encode the absolute token position."""
    patch_size = 14

    def __init__(self):
        super().__init__()
        self.offset = (0, 0)

    def get_intermediate_layers(self, x, n, reshape, norm):
        _, _, h, w = x.shape
        gh, gw = h // 14, w // 14
        # Encode the pixel position of the tile's top-left token through the input itself:
        # channel 0 of x holds the absolute row index, channel 1 the column index (set in the test).
        rows = x[:, 0, ::14, ::14][:, :gh, :gw]
        cols = x[:, 1, ::14, ::14][:, :gh, :gw]
        f = torch.stack([rows, cols], 1)
        return [f for _ in n]


@pytest.mark.parametrize("gh,gw", [(91, 109), (46, 46), (30, 200), (73, 132)])
def test_tiling_covers_every_token_with_correct_position(gh, gw):
    """Every token of the stitched grid must be written, and with the feature of ITS position."""
    rows = torch.arange(gh).repeat_interleave(14)[:, None].expand(gh * 14, gw * 14).float()
    cols = torch.arange(gw).repeat_interleave(14)[None, :].expand(gh * 14, gw * 14).float()
    x = torch.stack([rows, cols, torch.zeros_like(rows)])[None]
    grids = extract_feature_grids(FakeViT(), x, [0], 14, 644, 126, device="cpu")
    g = grids[0].float()
    assert torch.equal(g[..., 0], torch.arange(gh)[:, None].expand(gh, gw).float())
    assert torch.equal(g[..., 1], torch.arange(gw)[None, :].expand(gh, gw).float())


def test_tile_starts_end_at_border():
    s = axis_tile_starts(109, 46, 9)
    assert s[0] == 0 and s[-1] == 109 - 46
    assert all(b - a <= 46 - 18 for a, b in zip(s, s[1:]))


def test_density_subsample_keeps_rare_points():
    torch.manual_seed(0)
    common = torch.randn(5000, 8) * 0.01            # one dense blob
    rare = torch.randn(20, 8) * 0.01 + 10.0         # a few far-away points
    feats = torch.cat([common, rare])
    idx = density_subsample(feats, target=500, iterations=5, knn=20, device="cpu")
    assert 450 <= len(idx) <= 520
    kept_rare = (idx >= 5000).sum().item()
    assert kept_rare >= 15                          # rare points survive


def test_knn_exact():
    torch.manual_seed(0)
    bank = torch.randn(300, 16)
    q = bank[[5, 17, 200]] + 0.001
    knn = GpuKnn(LayerBank(bank.half(), torch.zeros(300, 3, dtype=torch.int32)), device="cpu", chunk=2)
    d, i = knn.query(q, k=1)
    assert i[:, 0].tolist() == [5, 17, 200]
    assert (d[:, 0] < 0.05).all()


def test_binarize_joins_line_and_rejects_low_scores():
    amap = np.zeros((100, 100), np.float32)
    amap[50, 10:40] = 2.0
    amap[50, 44:80] = 2.0       # gap of 4 px in a line -> closing should join it
    amap[50, 40:44] = 0.9       # gap scores just above 0.8 x threshold
    m = binarize(amap, threshold=1.0, closing_radius=5, closing_angles=8, erosion=0)
    assert m[50, 41]
    amap2 = amap.copy(); amap2[50, 40:44] = 0.1   # gap far below threshold -> stays open
    assert not binarize(amap2, 1.0, 5, 8, erosion=0)[50, 41]


def test_f1_and_downscale():
    pred = np.zeros((4, 4), bool); pred[0, :2] = True
    gt = np.zeros((4, 4), bool); gt[0, 1:3] = True
    tp, fp, fn = seg_counts(pred, gt)
    assert (tp, fp, fn) == (1, 1, 1) and f1_from_counts(tp, fp, fn) == pytest.approx(0.5)
    gt2 = np.zeros((4, 4), bool); gt2[3, 3] = True          # a single-pixel defect
    _, g = downscale_pair(np.zeros((4, 4), np.float32), gt2, 2)
    assert g[1, 1]                                           # survives max-pooling


def test_streaming_aupro_matches_official():
    """The memory-lean AU-PRO must agree with MVTec's official implementation."""
    from scipy.ndimage import gaussian_filter
    from src.eval.metrics import StreamingAuPro, au_pro, tail_dense_thresholds
    rng = np.random.default_rng(0)
    maps, gts = [], []
    for i in range(12):
        gt = np.zeros((120, 160), bool)
        if i % 3:                                   # 2/3 of the images have 1-2 defects
            for _ in range(1 + i % 2):
                y, x = rng.integers(10, 100), rng.integers(10, 140)
                gt[y:y + rng.integers(3, 15), x:x + rng.integers(3, 25)] = True
        amap = gaussian_filter(rng.random((120, 160)), 2) + 0.15 * gaussian_filter(gt.astype(float), 1.5)
        maps.append(amap.astype(np.float32)); gts.append(gt)
    official = au_pro(maps, gts, 0.05)
    s = StreamingAuPro(tail_dense_thresholds(np.concatenate([m.ravel() for m in maps])))
    for m, g in zip(maps, gts):
        s.update(m, g)
    assert 0.05 < official < 0.95                  # a non-trivial case
    assert s.compute(0.05) == pytest.approx(official, abs=0.005)


def test_bootstrap_interval_contains_estimate_and_groups_scenes():
    import pandas as pd
    from src.eval.bootstrap import bootstrap_ci
    from src.eval.metrics import StreamingAuPro, f1_from_counts
    rng = np.random.default_rng(0)
    rows, contribs = [], []
    t = np.linspace(0, 1, 50)
    for s in range(20):
        for light in ("regular", "shift_1"):          # 2 images per scene -> scene clusters
            bad = s % 2 == 0
            score = rng.random() + (0.5 if bad else 0.0)
            rows.append({"scene": f"{'bad' if bad else 'good'}_{s:03d}", "label": "bad" if bad else "good",
                         "score": score, "tp_r": int(bad) * 50, "fp_r": int(rng.integers(0, 30)),
                         "fn_r": int(bad) * int(rng.integers(0, 40))})
            amap = rng.random((10, 10)) + (0.3 if bad else 0)
            gt = np.zeros((10, 10), bool)
            if bad:
                gt[2:5, 2:5] = True
            contribs.append(StreamingAuPro(t).update(amap, gt))
    pim = pd.DataFrame(rows)
    ci = bootstrap_ci(pim, contribs, ["r"], n_boot=300)
    point = f1_from_counts(pim.tp_r.sum(), pim.fp_r.sum(), pim.fn_r.sum())
    assert ci["seg_f1_r"][0] <= point <= ci["seg_f1_r"][1]
    for k in ("au_pro_005", "image_auroc"):
        assert 0 <= ci[k][0] <= ci[k][1] <= 1


def test_query_split_matches_full_query():
    """d_orig / d_relit from query_split: their minimum must equal the ordinary nearest-neighbour distance,
    and each must equal a plain search restricted to its half of the bank."""
    g = torch.Generator().manual_seed(0)
    bank = torch.randn(300, 16, generator=g)
    q = torch.randn(40, 16, generator=g)
    for od in (False, True):
        knn = GpuKnn(LayerBank(bank.half(), torch.zeros(300, 3, dtype=torch.int32)), device="cpu", chunk=8,
                     on_demand=od)
        d_o, d_r = knn.query_split(q, 200)
        d_all, _ = knn.query(q)
        b = bank.half().float()
        assert torch.allclose(torch.minimum(d_o, d_r), d_all[:, 0], atol=1e-4)
        assert torch.allclose(d_o, torch.cdist(q, b[:200]).min(1).values, atol=1e-3)
        assert torch.allclose(d_r, torch.cdist(q, b[200:]).min(1).values, atol=1e-3)
