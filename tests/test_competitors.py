"""Unit tests for the competitors: CLAHE, histogram matching, TRAC-AD-style basis and correction."""
import numpy as np
import torch

from src.baselines.trac_ad import corrected_norm, response_basis
from src.verify.preproc import channel_histograms, clahe, match_histogram, reference_histogram


def _image(seed=0, h=64, w=80):
    rng = np.random.default_rng(seed)
    return rng.integers(30, 200, (h, w, 3), dtype=np.uint8)


def test_clahe_keeps_shape_and_dtype():
    im = _image()
    for x in (im, im[..., 0]):
        out = clahe(x)
        assert out.shape == x.shape and out.dtype == np.uint8


def test_histmatch_undoes_a_global_exposure_change():
    """A darker copy matched to the original's histogram should come back close to the original."""
    im = _image(1)
    dark = np.clip(im.astype(np.float32) * 0.6, 0, 255).astype(np.uint8)
    back = match_histogram(dark, reference_histogram([im]))
    assert np.abs(back.astype(int) - im.astype(int)).mean() < 2.0
    assert np.abs(dark.astype(int) - im.astype(int)).mean() > 20     # the test is not trivial


def test_histmatch_is_monotone_and_reaches_reference():
    im, ref = _image(2), _image(3)
    ref = np.clip(ref.astype(np.float32) * 1.2, 0, 255).astype(np.uint8)
    out = match_histogram(im, reference_histogram([ref]))
    for c in range(3):   # brightness order kept: a brighter input pixel never becomes darker
        order = np.argsort(im[..., c].ravel(), kind="stable")
        assert np.all(np.diff(out[..., c].ravel()[order].astype(int)) >= 0)
    assert abs(out.mean() - ref.mean()) < 2.0
    assert channel_histograms(im[..., 0]).shape == (1, 256)


def test_basis_finds_planted_directions_and_correction_removes_them():
    """Responses = 3 strong planted directions + small noise: parallel analysis keeps ~3, and the
    corrected norm ignores any residual inside that span but keeps a residual outside it."""
    g = torch.Generator().manual_seed(0)
    d, n = 64, 2000
    planted = torch.linalg.qr(torch.randn(d, 3, generator=g))[0]
    resp = torch.randn(n, 3, generator=g) * torch.tensor([5.0, 3.0, 2.0]) @ planted.T + 0.1 * torch.randn(n, d, generator=g)
    b = response_basis(resp, n_perm=20, seed=0, device="cpu")
    assert b["k"] == 3
    U = b["U"]
    inside = planted @ torch.tensor([[1.0], [2.0], [-1.0]])
    outside = torch.randn(d, 1, generator=g)
    outside = outside - planted @ (planted.T @ outside)
    assert corrected_norm(inside.T, U).item() < 0.05 * inside.norm().item()
    assert abs(corrected_norm(outside.T, U).item() - outside.norm().item()) < 0.05 * outside.norm().item()


def test_basis_on_pure_noise_keeps_almost_nothing():
    resp = torch.randn(3000, 32, generator=torch.Generator().manual_seed(1))
    assert response_basis(resp, n_perm=20, seed=1, device="cpu")["k"] <= 1


def test_zero_rank_means_no_correction():
    delta = torch.randn(5, 16)
    assert torch.allclose(corrected_norm(delta, torch.zeros(16, 0)), delta.norm(dim=1))
