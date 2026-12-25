import numpy as np

from src.verify.map_refine import (guided_filter, lighting_descriptor, lighting_distance, per_image_normalise)


def test_per_image_normalise_removes_floor():
    m = np.full((20, 30), 5.0, np.float32)
    m[5:8, 5:8] = 9.0
    out = per_image_normalise(m)
    assert np.isclose(np.median(out), 0.0) and np.isclose(out.max(), 4.0)


def test_guided_filter_keeps_constant_map_and_follows_edges():
    img = np.zeros((40, 40), np.uint8)
    img[:, 20:] = 255                                   # sharp vertical edge in the photo
    flat = np.full((40, 40), 0.3, np.float32)
    assert np.allclose(guided_filter(flat, img), 0.3, atol=1e-4)
    blurry = np.tile(np.linspace(0, 1, 40, dtype=np.float32), (40, 1))   # map with a soft ramp
    out = guided_filter(blurry, img)
    # the step between columns 19 and 20 (the photo edge) becomes sharper than in the input ramp
    assert (out[:, 20] - out[:, 19]).mean() > (blurry[:, 20] - blurry[:, 19]).mean()


def test_lighting_descriptor_ignores_exposure_but_sees_local_light():
    rng = np.random.default_rng(0)
    img = rng.integers(60, 120, (64, 64, 3)).astype(np.uint8)
    ref = lighting_descriptor(img)
    brighter = np.clip(img.astype(np.float32) * 1.5, 0, 255).astype(np.uint8)
    spot = img.astype(np.float32)
    spot[:20, :20] *= 2.0
    spot = np.clip(spot, 0, 255).astype(np.uint8)
    d_exposure = lighting_distance(lighting_descriptor(brighter), ref)
    d_spot = lighting_distance(lighting_descriptor(spot), ref)
    assert d_exposure < 0.02 and d_spot > 3 * d_exposure
