"""Unit tests for the lighting check: photometric fit, alignment, illumination field (project plan §8)."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.verify.align import align_references, extract_crops  # noqa: E402
from src.verify.field import SmoothField  # noqa: E402
from src.verify.photometric import apply_correction, fit_gain_offset  # noqa: E402


def _texture(n, p, c, seed=0):
    rng = np.random.default_rng(seed)
    img = gaussian_filter(rng.random((n, 30, 30, c)), (0, 2, 2, 0))
    img = (img - img.min()) / (img.max() - img.min()) * 180 + 30      # 30..210, no clipping
    return img[:, :p, :p].reshape(n, p * p, c) if p else img


@pytest.mark.parametrize("gain,offset", [((0.8, 1.0, 1.25), (5, 0, -10)), ((1.5, 1.5, 1.5), (-20, -20, -20))])
def test_recovers_known_gain_offset(gain, offset):
    x = _texture(8, 24, 3)
    y = x * np.array(gain) + np.array(offset)
    fit = fit_gain_offset(x, y, np.ones(x.shape[:2], bool))
    assert fit["gain"] == pytest.approx(np.tile(gain, (8, 1)), abs=0.01)
    assert fit["offset"] == pytest.approx(np.tile(offset, (8, 1)), abs=2.0)   # = tiny gain shrinkage x mean level
    corrected = apply_correction(y, fit["gain"][:, None], fit["offset"][:, None])
    assert np.abs(corrected - x).max() < 1.0


def test_clipped_pixels_are_ignored():
    """Pixels saturated at 255 must not bias the fit."""
    x = _texture(4, 24, 1)
    y = x * 1.6 + 10
    clipped = y > 255
    y = np.minimum(y, 255)
    assert clipped.mean() > 0.05                    # the test really contains clipping
    fit = fit_gain_offset(x, y, ~clipped[..., 0])
    assert fit["gain"] == pytest.approx(np.full((4, 1), 1.6), abs=0.02)


def test_small_defect_is_downweighted():
    """A local stain inside the patch should barely move the fit (Huber weights)."""
    x = _texture(1, 24, 1)
    y = x * 0.9 + 4
    y = y.reshape(1, 24, 24, 1)
    y[0, 2:6, 2:6] -= 80                            # a dark spot on 16 of 576 pixels
    fit = fit_gain_offset(x, y.reshape(1, -1, 1), np.ones((1, 576), bool))
    assert fit["gain"][0, 0] == pytest.approx(0.9, abs=0.03)


def test_flat_patch_shrinks_gain_to_one():
    x = np.full((1, 100, 1), 120.0)
    y = x + 30
    fit = fit_gain_offset(x, y, np.ones((1, 100), bool))
    assert fit["gain"][0, 0] == pytest.approx(1.0, abs=1e-6)
    assert fit["offset"][0, 0] == pytest.approx(30, abs=1e-3)


def test_alignment_finds_shift_despite_brightness_change():
    rng = np.random.default_rng(1)
    big = gaussian_filter(rng.random((80, 80, 1)), (1.5, 1.5, 0)) * 255
    centers = np.array([[40.0, 40.0], [30.0, 45.0]])
    test = extract_crops(big * 0.6 + 20, centers, 16)                       # darker test
    ref_w = extract_crops(big, centers + np.array([2, -3]), 16 + 2 * 4)    # reference window shifted by (2, -3)
    aligned, z, shift = align_references(test, ref_w, radius=4)
    assert shift.tolist() == [[-2, 3], [-2, 3]]
    assert (z > 0.99).all()


def test_field_recovers_smooth_trend_and_ignores_outliers():
    rng = np.random.default_rng(2)
    yx = rng.random((400, 2)) * [100, 200]
    u, v = 2 * yx[:, 1] / 200 - 1, 2 * yx[:, 0] / 100 - 1
    truth = 1.0 + 0.2 * u - 0.1 * v + 0.15 * u * v
    values = truth + rng.normal(0, 0.01, 400)
    values[:30] += 0.8                               # 7.5% local outliers ("defects")
    f = SmoothField(degree=2).fit(yx, values[:, None], np.ones(400), (100, 200))
    pred = f.predict(yx)[:, 0]
    assert np.abs(pred[30:] - truth[30:]).max() < 0.02
    assert f.sigma[0] < 0.03                         # spread of inliers, not inflated by outliers


def test_verdict_rule():
    from src.verify.pipeline import decide_verdict
    base = {"d_dev": 1.0, "d_res": 1.0, "d_rescore": 0.8, "clip_explained": 0.0, "clip_unexplained": 0.0}
    assert decide_verdict(base, 2, 2, 0.5) == "just_lighting"
    assert decide_verdict({**base, "d_res": float("inf")}, 2, 2, 0.5) == "defect"          # no evidence
    assert decide_verdict({**base, "d_dev": 3.0}, 2, 2, 0.5) == "defect"                   # disagrees with field
    assert decide_verdict({**base, "d_rescore": 1.2}, 2, 2, 0.5) == "defect"               # still anomalous
    assert decide_verdict({**base, "d_rescore": float("nan")}, 2, 2, 0.5) == "just_lighting"  # rescoring off
    assert decide_verdict({**base, "clip_explained": 0.6}, 2, 2, 0.5) == "cannot_inspect"
    assert decide_verdict({**base, "clip_unexplained": 0.6}, 2, 2, 0.5) == "defect"        # saturated defect
