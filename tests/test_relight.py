"""Relighting sanity checks: frontal light = identity; tilted light darkens surfaces facing away."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.verify.relight import light_dir, normals_from_depth, random_relight, shading  # noqa: E402


def test_flat_depth_gives_frontal_normals():
    n = normals_from_depth(np.zeros((20, 30)), relief=5.0)
    assert np.allclose(n, [0, 0, 1])


def test_frontal_light_without_highlight_is_identity():
    img = np.random.default_rng(0).integers(20, 200, (16, 16), dtype=np.uint8)
    n = np.zeros((16, 16, 3), np.float32); n[..., 2] = 1
    cfg = {"elevation": (90, 90), "gain": (1, 1), "highlight_p": 0.0}
    out, _ = random_relight(img, n, np.random.default_rng(1), cfg)
    assert np.abs(out.astype(int) - img).max() <= 1


def test_light_from_the_left_brightens_left_facing_slope():
    # a ramp rising (getting closer) to the right: its surface faces left (towards -x)
    depth = np.tile(np.linspace(0, 1, 50), (40, 1))
    n = normals_from_depth(depth, relief=20.0)
    assert n[20, 25, 0] < -0.1
    s_from_left = shading(n, light_dir(30, 180), 0.2).mean()    # azimuth 180 = light towards -x
    s_from_right = shading(n, light_dir(30, 0), 0.2).mean()
    assert s_from_left > s_from_right
