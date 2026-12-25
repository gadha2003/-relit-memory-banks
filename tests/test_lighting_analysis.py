"""Tests for the descriptive lighting analysis helpers."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.lighting_analysis import estimate_shift, global_affine_fit, phase_correlation  # noqa: E402


def _texture(h, w, seed=0):
    rng = np.random.default_rng(seed)
    img = rng.random((h + 40, w + 40))
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(img, 2) * 255


@pytest.mark.parametrize("shape", [(512, 612), (256, 558), (475, 350)])  # 612 triggered the OpenCV bug
def test_self_shift_is_zero(shape):
    img = _texture(*shape)[:shape[0], :shape[1]]
    dx, dy, _ = phase_correlation(img, img)
    assert abs(dx) < 1e-6 and abs(dy) < 1e-6


@pytest.mark.parametrize("dx,dy", [(3, 0), (0, -5), (7, 4)])
def test_known_integer_shift(dx, dy):
    big = _texture(300, 300)
    a = big[20:320, 20:320]
    b = big[20 - dy:320 - dy, 20 - dx:320 - dx]       # b(x, y) = a(x - dx, y - dy)
    est_dx, est_dy, _ = phase_correlation(a, b)
    assert est_dx == pytest.approx(dx, abs=0.2) and est_dy == pytest.approx(dy, abs=0.2)


def test_shift_survives_brightness_change():
    big = _texture(300, 300).astype(np.uint8)
    a = big[20:320, 20:320]
    b = np.clip(big[18:318, 20:320] * 0.6 + 10, 0, 255).astype(np.uint8)   # darker + shifted 2 px down
    dx, dy, _ = estimate_shift(a, b)
    assert dx == pytest.approx(0, abs=0.3) and dy == pytest.approx(2, abs=0.3)


def test_global_affine_fit_recovers_gain_offset():
    rng = np.random.default_rng(1)
    ref = rng.integers(20, 200, (64, 64, 3)).astype(np.uint8)
    mov = ref.astype(float) * np.array([0.8, 1.0, 1.2]) + np.array([5, 0, -3])
    fit = global_affine_fit(ref, mov, np.ones((64, 64), bool))
    assert fit["gains"] == pytest.approx([0.8, 1.0, 1.2], abs=1e-6)
    assert fit["offsets"] == pytest.approx([5, 0, -3], abs=1e-4)
    assert fit["r2"] == pytest.approx(1.0)
