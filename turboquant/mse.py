"""TurboQuant MSE-optimal quantizer (Algorithm 1 of the paper).

Torch implementation (batched, GPU optional) plus a NumPy reference
implementation used for cross-checking.
"""

from __future__ import annotations

import numpy as np
import torch

from .codebook import lloyd_max
from .rotations import random_rotation

__all__ = ["TurboQuantMSE", "TurboQuantMSENumPy"]


class TurboQuantMSE:
    def __init__(self, d: int, b: int, density: str = "gaussian", seed: int = 0, device=None):
        self.d = d
        self.b = b
        self.density = density
        self.device = device if device is not None else torch.device("cpu")
        self.Pi = random_rotation(d, seed=seed, device=self.device)
        self.codebook = lloyd_max(d, b, density=density).to(self.device)

    def quantize(self, x: torch.Tensor):
        """x: (..., d). Returns (idx, norms)."""
        norms = x.norm(dim=-1, keepdim=True)
        safe_norms = torch.where(norms > 0, norms, torch.ones_like(norms))
        x_unit = x / safe_norms
        y = x_unit @ self.Pi.T
        idx = torch.argmin(torch.abs(y.unsqueeze(-1) - self.codebook), dim=-1)
        return idx, norms.squeeze(-1)

    def dequantize(self, idx: torch.Tensor, norms: torch.Tensor) -> torch.Tensor:
        y_hat = self.codebook[idx]
        x_hat = y_hat @ self.Pi
        return x_hat * norms.unsqueeze(-1)

    def quantize_dequantize(self, x: torch.Tensor) -> torch.Tensor:
        idx, norms = self.quantize(x)
        return self.dequantize(idx, norms)


class TurboQuantMSENumPy:
    def __init__(self, d: int, b: int, density: str = "gaussian", seed: int = 0):
        self.d = d
        self.b = b
        self.density = density
        g = np.random.default_rng(seed)
        A = g.standard_normal((d, d))
        Q, R = np.linalg.qr(A)
        signs = np.sign(np.diag(R))
        signs[signs == 0] = 1
        self.Pi = Q * signs[None, :]
        self.codebook = lloyd_max(d, b, density=density).numpy()

    def quantize(self, x: np.ndarray):
        norms = np.linalg.norm(x, axis=-1)
        safe = np.where(norms > 0, norms, 1.0)
        x_unit = x / safe[..., None]
        y = x_unit @ self.Pi.T
        idx = np.argmin(np.abs(y[..., None] - self.codebook), axis=-1)
        return idx, norms

    def dequantize(self, idx: np.ndarray, norms: np.ndarray) -> np.ndarray:
        y_hat = self.codebook[idx]
        x_hat = y_hat @ self.Pi
        return x_hat * norms[..., None]

    def quantize_dequantize(self, x: np.ndarray) -> np.ndarray:
        idx, norms = self.quantize(x)
        return self.dequantize(idx, norms)
