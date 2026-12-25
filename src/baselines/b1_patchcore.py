"""B1: PatchCore (WideResNet-50, layers 2+3) using anomalib 2.8.0's PatchcoreModel.

Why this is the "weak" baseline: it is the standard PatchCore recipe that the
MVTec AD 2 paper evaluated (3.7 / 3.4 SegF1 on test_private / test_private_mixed),
with images squashed to 256 x 256, so small defects on 5 MP images are hard to see.

What we take from anomalib, unchanged: the feature extractor (ImageNet
WideResNet-50, layer2 + layer3, 3x3 average pooling), the coreset sampler
(greedy k-center, 10% of the patches) and the anomaly-map generator (upsample
to the input size + Gaussian blur, sigma 4).
What we do ourselves, so B1 and B2 are compared on equal terms:
  * the same image loading and the same 7/8 (bank) / 1/8 (threshold) split of the
    training images as B2; the same two threshold rules; the same evaluation;
  * patch embeddings are collected on the CPU before coreset sampling (stacking
    all patches on the 4 GB GPU would run out of memory for categories with
    many training images).
No brightness augmentation: plain PatchCore does not use it.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.data.io import load_image
from src.features.backbone import IMAGENET_MEAN, IMAGENET_STD


class PatchCoreDetector:
    def __init__(self, cfg: dict, device: str = "cuda", log: logging.Logger | None = None):
        from anomalib.models.image.patchcore.torch_model import PatchcoreModel
        self.cfg, self.device = cfg, device
        self.log = log or logging.getLogger(__name__)
        self._model_cls = PatchcoreModel
        self.model = None
        self.threshold: float | None = None
        self.thresholds: dict[str, float] = {}

    def _new_model(self):
        c = self.cfg
        return self._model_cls(layers=c["layers"], backbone=c["backbone"], pre_trained=True,
                               num_neighbors=c["num_neighbors"]).to(self.device)

    def _tensor(self, image: np.ndarray) -> torch.Tensor:
        """uint8 image -> 1x3xSxS normalised tensor (anomalib's default pre-processing: resize + ImageNet norm)."""
        x = torch.from_numpy(image).float() / 255.0
        x = x[None, None] if x.ndim == 2 else x.permute(2, 0, 1)[None]
        if x.shape[1] == 1:
            x = x.expand(-1, 3, -1, -1)
        x = F.interpolate(x, size=tuple(self.cfg["image_size"]), mode="bilinear", antialias=True,
                          align_corners=False)
        mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        return ((x - mean) / std).to(self.device)

    def fit(self, train_paths: list[Path], val_paths: list[Path] | None = None) -> None:
        c = self.cfg
        held = [p for i, p in enumerate(train_paths) if i % c["threshold_fraction"] == 0]
        mem = [p for i, p in enumerate(train_paths) if i % c["threshold_fraction"] != 0]
        self.log.info("memory images: %d, threshold images: %d", len(mem), len(held))

        self.model = self._new_model()
        self.model.train()                     # train mode: forward() stores patch embeddings
        store = []
        with torch.no_grad():
            for p in mem:
                emb = self.model(self._tensor(load_image(p)))
                store.append(emb.half().cpu())  # keep on CPU in float16 (4 GB GPU, 16 GB RAM)
                self.model.embedding_store.clear()
        self.model.memory_bank = self._coreset(torch.vstack(store))
        n_patches = sum(len(e) for e in store)
        del store
        self.model.eval()
        self.log.info("patches %d -> coreset %d (dim %d)", n_patches, len(self.model.memory_bank),
                      self.model.memory_bank.shape[1])

        scores = np.concatenate([self.predict(load_image(p)).ravel() for p in held])
        self.threshold = float(np.percentile(scores, c["threshold_percentile"]) * c["threshold_factor"])
        self.thresholds = {"superadd": self.threshold}
        if val_paths:
            v = np.concatenate([self.predict(load_image(p)).ravel() for p in val_paths])
            self.thresholds["val_mean3std"] = float(v.mean() + 3 * v.std())
        self.log.info("thresholds %s", self.thresholds)

    def _coreset(self, patches: torch.Tensor) -> torch.Tensor:
        """anomalib's greedy k-center coreset (same steps as PatchcoreModel.subsample_embedding).

        Run on the GPU when it fits (about 7x faster; the time grows with the square of the
        number of patches). The backbone is moved to the CPU meanwhile to free VRAM.
        Falls back to the CPU on out-of-memory.
        """
        from anomalib.models.components.sampling.k_center_greedy import KCenterGreedy
        ratio = self.cfg["coreset_sampling_ratio"]
        torch.manual_seed(self.cfg["seed"])           # the greedy search starts from a random point
        self.model.cpu()
        torch.cuda.empty_cache()
        try:
            coreset = KCenterGreedy(patches.to(self.device).float(), ratio).sample_coreset()
            where = "GPU"
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            torch.manual_seed(self.cfg["seed"])
            coreset = KCenterGreedy(patches.float(), ratio).sample_coreset()
            where = "CPU (GPU out of memory)"
        self.log.info("coreset computed on %s", where)
        self.model.to(self.device)
        torch.cuda.empty_cache()
        return coreset.to(self.device)

    @torch.no_grad()
    def predict(self, image: np.ndarray) -> np.ndarray:
        """Anomaly map at 1/eval_downscale of the original resolution (float32 HxW)."""
        h, w = image.shape[:2]
        out = self.model(self._tensor(image))
        amap = out.anomaly_map                   # 1 x 1 x S x S (input size), blurred
        ds = self.cfg["eval_downscale"]
        amap = F.interpolate(amap, size=(h // ds, w // ds), mode="bilinear", align_corners=False)
        return amap[0, 0].float().cpu().numpy()

    def save(self, path: Path) -> None:
        torch.save({"cfg": self.cfg, "threshold": self.threshold, "thresholds": self.thresholds,
                    "memory_bank": self.model.memory_bank.half().cpu()}, path)
