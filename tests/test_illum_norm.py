import numpy as np

from src.verify.illum_norm import illumination_normalise


def test_smooth_gradient_is_removed_and_local_detail_kept():
    h, w = 200, 300
    base = np.full((h, w), 120.0)
    base[90:110, 140:160] = 60.0                                   # a small dark "defect"
    grad = np.linspace(0.6, 1.4, w)[None, :]                       # smooth lighting gradient
    img = np.clip(base * grad, 0, 255).astype(np.uint8)
    out = illumination_normalise(img).astype(np.float32)
    left, right = out[20:60, 20:60].mean(), out[20:60, -60:-20].mean()
    assert abs(left - right) / max(left, right) < 0.15             # was 0.6 vs 1.4 (a 57% difference)
    assert out[95:105, 145:155].mean() < 0.75 * out[95:105, 100:120].mean()   # defect still darker


def test_colour_shape_kept():
    img = np.random.default_rng(0).integers(0, 255, (64, 80, 3), dtype=np.uint8)
    assert illumination_normalise(img).shape == img.shape
