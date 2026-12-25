"""DINOv2 feature extraction on overlapping tiles (SuperADD-style, adapted to a 4 GB GPU).

Why tiles: MVTec AD 2 images are 1.4-4.5 MP. A ViT's memory grows with the
square of the number of tokens, so we cut the (resized) image into overlapping
tiles, run each tile separately, and stitch the token features back into one
feature grid for the whole image. Tile borders are discarded where tiles
overlap, because tokens near a tile edge see less context (SuperADD does the same).

Why several layers: early layers describe fine texture, late layers describe
object parts. SuperADD scores every layer separately and averages the scores.
SuperADD takes layers [7, 15, 23, 31] of a 32-block ViT-H+, i.e. evenly spaced
from 1/4 depth to the end. For our 12-block ViT-S we use the same fractions:
[2, 5, 8, 11] (0-based block indices).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_dinov2(name: str, device: str = "cuda") -> torch.nn.Module:
    """Load a DINOv2 model from torch.hub (downloads code + weights on first use, ViT-S about 85 MB)."""
    model = torch.hub.load("facebookresearch/dinov2", name)
    return model.eval().to(device)


def axis_tile_starts(length_tokens: int, tile_tokens: int, overlap_tokens: int) -> list[int]:
    """Start positions (in tokens) of tiles along one axis.

    Same rule as SuperADD (PatchedExecution.axis_patch_split): enough tiles so
    that the kept centres (tile minus overlap at each side) cover the axis,
    spread evenly from 0 to the end, with no padding.
    """
    if length_tokens <= tile_tokens:
        return [0]
    n = math.ceil((length_tokens - tile_tokens) / (tile_tokens - 2 * overlap_tokens)) + 1
    return [round(s) for s in np.linspace(0, length_tokens - tile_tokens, n)]


def preprocess(image: np.ndarray, resize_factor: float, patch: int, gain: float = 1.0) -> torch.Tensor:
    """uint8 HxW(xC) image -> normalised 1x3xH'xW' float tensor, size a multiple of the patch size.

    gain: brightness augmentation factor. Applied to the [0, 1] image and clipped,
    BEFORE ImageNet normalisation (this is what SuperADD's code does).
    """
    x = torch.from_numpy(image).float() / 255.0
    x = x[None, None] if x.ndim == 2 else x.permute(2, 0, 1)[None]
    if x.shape[1] == 1:                       # greyscale -> 3 identical channels for the backbone
        x = x.expand(-1, 3, -1, -1)
    if gain != 1.0:
        x = torch.clip(x * gain, 0, 1)
    h, w = image.shape[:2]
    new_h = max(patch, round(h * resize_factor / patch) * patch)
    new_w = max(patch, round(w * resize_factor / patch) * patch)
    x = F.interpolate(x, size=(new_h, new_w), mode="bicubic", antialias=True, align_corners=False)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (x - mean) / std


@torch.no_grad()
def extract_feature_grids(model: torch.nn.Module, x: torch.Tensor, layers: list[int], patch: int,
                          tile_px: int, overlap_px: int, device: str = "cuda") -> list[torch.Tensor]:
    """Run the backbone on overlapping tiles and return one HxWxC feature grid per layer (float16, CPU).

    x: preprocessed 1x3xHxW tensor (CPU). H, W multiples of `patch`.
    tile_px / overlap_px must be multiples of `patch`.
    """
    assert tile_px % patch == 0 and overlap_px % patch == 0 and tile_px > 2 * overlap_px
    _, _, H, W = x.shape
    gh, gw = H // patch, W // patch
    tt, ot = tile_px // patch, overlap_px // patch
    ys, xs = axis_tile_starts(gh, tt, ot), axis_tile_starts(gw, tt, ot)
    out: list[torch.Tensor | None] = [None] * len(layers)

    for y0 in ys:
        for x0 in xs:
            th, tw = min(tt, gh), min(tt, gw)
            tile = x[:, :, y0 * patch:(y0 + th) * patch, x0 * patch:(x0 + tw) * patch].to(device)
            with torch.autocast("cuda", dtype=torch.float16):
                feats = model.get_intermediate_layers(tile, n=layers, reshape=True, norm=False)
            # Keep only the centre of each tile, except at the image border.
            ky0 = 0 if y0 == 0 else ot
            kx0 = 0 if x0 == 0 else ot
            ky1 = th if y0 + th >= gh else th - ot
            kx1 = tw if x0 + tw >= gw else tw - ot
            for i, f in enumerate(feats):             # f: 1 x C x th x tw
                if out[i] is None:
                    out[i] = torch.zeros(gh, gw, f.shape[1], dtype=torch.float16)
                out[i][y0 + ky0:y0 + ky1, x0 + kx0:x0 + kx1] = \
                    f[0, :, ky0:ky1, kx0:kx1].permute(1, 2, 0).half().cpu()
    return out  # type: ignore[return-value]
