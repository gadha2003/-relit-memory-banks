"""Where things are: token <-> pixel coordinates, and a store of reference (normal) images.

Why: the detector works on a grid of tokens in a RESIZED image; the lighting check
works on PIXELS. To compare a suspicious test patch with its nearest normal
patch, we must map both token positions back to pixel positions.

Resolutions involved (for one image of size H x W):
  * full:    the original image;
  * token grid: H' x W' tokens, each covering 14 px of the resized image
    (resize factor 0.625), i.e. about 22 px of the original;
  * map:     anomaly maps at 1/4 resolution (eval_downscale);
  * verify:  the lighting check works at 1/verify_downscale (default 1/2), which is
    plenty for brightness fits and keeps all reference images in RAM.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.data.io import load_image
from src.verify.clipping import clipping_mask


def token_grid_shape(h: int, w: int, resize_factor: float, patch: int) -> tuple[int, int]:
    """Same rounding as src.features.backbone.preprocess."""
    new_h = max(patch, round(h * resize_factor / patch) * patch)
    new_w = max(patch, round(w * resize_factor / patch) * patch)
    return new_h // patch, new_w // patch


def token_centers(h: int, w: int, gh: int, gw: int, rows: np.ndarray, cols: np.ndarray,
                  downscale: int) -> np.ndarray:
    """Pixel centre (y, x) of tokens (rows, cols) in an image downscaled by `downscale`. Returns N x 2 float."""
    sy, sx = h / gh, w / gw                      # original pixels per token (exact, incl. rounding)
    y = (rows + 0.5) * sy / downscale
    x = (cols + 0.5) * sx / downscale
    return np.stack([y, x], 1)


def max_pool(mask: np.ndarray, f: int) -> np.ndarray:
    """Downscale a boolean mask by integer f: a cell is True if ANY of its pixels is True."""
    h, w = mask.shape[0] // f, mask.shape[1] // f
    return mask[:h * f, :w * f].reshape(h, f, w, f).max(axis=(1, 3))


def to_verify_res(image: np.ndarray, f: int, clip_low: int, clip_high: int) -> tuple[np.ndarray, np.ndarray]:
    """(image at 1/f as float32 HxWxC, clipping mask at 1/f).

    The clipping mask is computed on the RAW full-resolution 8-bit image and then
    max-pooled, so a clipped pixel is never averaged away.
    """
    clip = max_pool(clipping_mask(image, clip_low, clip_high), f)
    h, w = clip.shape
    small = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    if small.ndim == 2:
        small = small[..., None]
    return small, clip


class ReferenceStore:
    """All memory-bank training images, RAW (no brightness augmentation), at verify resolution.

    The bank stores (train image index, token row, token col) for every entry; this
    store turns that into a pixel crop. Raw images are used on purpose: the
    reference should show the part under REGULAR lighting, so the fitted gain is
    "test lighting relative to regular lighting".
    """

    def __init__(self, paths: list[str], f: int, clip_low: int, clip_high: int):
        self.images, self.clips = [], []
        for p in paths:
            img, clip = to_verify_res(load_image(Path(p)), f, clip_low, clip_high)
            self.images.append(img.astype(np.uint8))
            self.clips.append(clip)
        self.full_hw = load_image(Path(paths[0])).shape[:2]

    def __len__(self) -> int:
        return len(self.images)
