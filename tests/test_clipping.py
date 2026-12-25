"""Unit tests for the clipping mask (project plan §8 requires these)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.verify.clipping import clipping_mask, clipping_masks  # noqa: E402


def test_grey_exact():
    img = np.full((5, 5), 128, np.uint8)
    img[0, 0], img[4, 4] = 0, 255
    low, high = clipping_masks(img)
    assert low.sum() == 1 and low[0, 0]
    assert high.sum() == 1 and high[4, 4]


def test_colour_any_channel_counts():
    """One saturated channel is enough: the colour fit for that channel is broken."""
    img = np.full((3, 3, 3), 100, np.uint8)
    img[1, 1, 2] = 255
    assert clipping_mask(img)[1, 1]
    assert clipping_mask(img).sum() == 1


def test_near_thresholds():
    img = np.array([[4, 6, 249, 251]], np.uint8)
    low, high = clipping_masks(img, low=5, high=250)
    assert low.tolist() == [[True, False, False, False]]
    assert high.tolist() == [[False, False, False, True]]


def test_dilation_grows_mask():
    img = np.full((11, 11), 128, np.uint8)
    img[5, 5] = 255
    m = clipping_mask(img, dilate_px=2)
    assert m[5, 5] and m[5, 7] and m[3, 5]
    assert not m[5, 8]          # outside radius 2
    assert not m[3, 3]          # corner of the square, outside the ellipse


def test_rejects_float_images():
    with pytest.raises(TypeError):
        clipping_mask(np.zeros((2, 2), np.float32))
