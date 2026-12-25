"""The demo's simulated lighting: neutral settings change nothing, each slider does what its label says."""
import numpy as np

from app.lighting import apply_lighting

IMG = np.full((100, 120, 3), 100, np.uint8)


def test_neutral_is_identity():
    assert np.array_equal(apply_lighting(IMG), IMG)


def test_exposure_and_clipping():
    assert apply_lighting(IMG, exposure=1.5).max() == 150
    assert apply_lighting(IMG, exposure=3.0).min() == 255


def test_gamma_darkens_midtones():
    assert apply_lighting(IMG, gamma=2.0).max() < 100


def test_glare_is_brightest_where_placed_and_works_on_grey():
    out = apply_lighting(IMG[..., 0], glare=100, glare_x=0.25, glare_y=0.75)
    assert out.shape == (100, 120)
    assert out[75, 30] == out.max() and out[0, 119] == 100
