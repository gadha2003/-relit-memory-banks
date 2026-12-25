"""Smooth illumination field: gain and offset as low-order 2D polynomials over the image.

Key idea of the method: real lighting varies SMOOTHLY across an image (a
spotlight, a gradient, a different exposure), while a defect is LOCAL. If we
let every suspicious patch fit its own gain/offset, a stain could be
"explained away" as darker lighting. Instead we fit ONE smooth field to many
patch fits across the whole image and ask:
  (a) does the suspicious patch's own fit agree with the field at that spot?
  (b) after applying the field's correction, does the patch match its reference?

Robustness: defects (and bad patch fits) are outliers for the field. We fit by
iteratively re-weighted least squares with Tukey biweights, so patches that
disagree strongly with the smooth trend get zero weight, and we start from the
patches' own quality weights (alignment ZNCC x share of usable pixels).

Coordinates are normalised to [-1, 1] so that coefficients are comparable
across image sizes.
"""
from __future__ import annotations

import numpy as np


def poly_terms(u: np.ndarray, v: np.ndarray, degree: int) -> np.ndarray:
    """Design matrix [1, u, v, u^2, uv, v^2, ...] with total degree <= `degree`. Shape N x T."""
    cols = [u ** i * v ** j for d in range(degree + 1) for i in range(d, -1, -1) for j in [d - i]]
    return np.stack(cols, 1)


def normalise(yx: np.ndarray, hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    return 2 * yx[:, 1] / hw[1] - 1, 2 * yx[:, 0] / hw[0] - 1     # u = x, v = y


class SmoothField:
    """One scalar field per (quantity, channel), e.g. gain of the red channel."""

    def __init__(self, degree: int = 2, iters: int = 6, tukey_c: float = 4.685, ridge: float = 1e-3):
        self.degree, self.iters, self.tukey_c, self.ridge = degree, iters, tukey_c, ridge
        self.coef: np.ndarray | None = None          # T x C
        self.sigma: np.ndarray | None = None         # C: robust spread of patch values around the field
        self.hw: tuple[int, int] | None = None

    def fit(self, yx: np.ndarray, values: np.ndarray, weights: np.ndarray, hw: tuple[int, int]) -> "SmoothField":
        """yx: N x 2 positions, values: N x C, weights: N (>= 0), hw: image size in the same pixel units."""
        self.hw = hw
        u, v = normalise(yx, hw)
        A = poly_terms(u, v, self.degree)
        n_t, n_c = A.shape[1], values.shape[1]
        self.coef = np.zeros((n_t, n_c))
        self.sigma = np.zeros(n_c)
        for c in range(n_c):
            w = weights.astype(np.float64).copy()
            coef = np.zeros(n_t)
            for _ in range(self.iters):
                Aw = A * w[:, None]
                coef = np.linalg.solve(A.T @ Aw + self.ridge * np.eye(n_t) * max(w.sum(), 1.0), Aw.T @ values[:, c])
                r = values[:, c] - A @ coef
                s = 1.4826 * np.median(np.abs(r[w > 0])) + 1e-6 if (w > 0).any() else 1.0
                t = r / (self.tukey_c * s)
                w = weights * np.where(np.abs(t) < 1, (1 - t ** 2) ** 2, 0.0)   # Tukey biweight
            self.coef[:, c] = coef
            r = values[:, c] - A @ coef
            ok = weights > 0
            self.sigma[c] = 1.4826 * np.median(np.abs(r[ok])) + 1e-6 if ok.any() else 1.0
        return self

    def predict(self, yx: np.ndarray) -> np.ndarray:
        u, v = normalise(yx, self.hw)
        return poly_terms(u, v, self.degree) @ self.coef            # N x C

    def predict_grid(self, h: int, w: int) -> np.ndarray:
        """Field on a full h x w pixel grid (in the units of `hw` scaled to h x w). Returns h x w x C."""
        ys, xs = np.mgrid[0:h, 0:w]
        yx = np.stack([(ys.ravel() + 0.5) * self.hw[0] / h, (xs.ravel() + 0.5) * self.hw[1] / w], 1)
        return self.predict(yx).reshape(h, w, -1)
