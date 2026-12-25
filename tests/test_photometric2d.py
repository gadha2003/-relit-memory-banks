import numpy as np

from src.verify.photometric2d import KINDS, transform_2d


def test_all_kinds_keep_shape_and_dtype():
    rng = np.random.default_rng(0)
    img = rng.integers(30, 220, (64, 80, 3), dtype=np.uint8)
    for k in KINDS:
        out, kind = transform_2d(img, rng, k)
        assert kind == k and out.shape == img.shape and out.dtype == np.uint8


def test_transforms_are_smooth_not_local():
    """A 2-D lighting change must not create sharp structure: neighbouring pixel ratios stay close to 1."""
    rng = np.random.default_rng(1)
    img = np.full((100, 100), 128, np.uint8)
    for k in ("gradient", "vignette", "shadow"):
        out, _ = transform_2d(img, rng, k)
        assert np.abs(np.diff(out.astype(float), axis=1)).max() <= 2
