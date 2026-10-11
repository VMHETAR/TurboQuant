"""TurboQuant inner-product-optimal quantizer (Algorithm 2: MSE stage + QJL)."""

from __future__ import annotations

import math

import numpy as np
import torch

from .mse import TurboQuantMSE, TurboQuantMSENumPy

__all__ = ["TurboQuantProd", "TurboQuantProdNumPy"]


class TurboQuantProd:
    def __init__(self, d: int, b: int, density: str = "gaussian", seed: int = 0, device=None):
        if b < 1:
            raise ValueError("Prod needs b >= 1 (QJL consumes 1 bit)")
        self.d = d
        self.b = b
        self.density = density
        self.device = device if device is not None else torch.device("cpu")
        self.base = TurboQuantMSE(d, b - 1, density=density, seed=seed, device=self.device)
        g = torch.Generator(device="cpu").manual_seed(seed + 1)
        self.S = torch.randn(d, d, generator=g).to(self.device)

    def quantize(self, x: torch.Tensor):
        idx, norms = self.base.quantize(x)
        x_hat_mse = self.base.dequantize(idx, norms)
        r = x - x_hat_mse
        z = r @ self.S.T
        qjl = torch.sign(z)
        qjl[qjl == 0] = 1
        # gamma = ||r|| must be stored and restored: the paper's QJL inverse
        # sqrt(pi/2)/d * S^T sign(S x) is calibrated for ||x|| = 1, so for a
        # general residual we scale by ||r|| to keep E[<y, r_hat>] = <y, r>.
        gamma = r.norm(dim=-1)
        return idx, qjl, gamma, norms

    def dequantize(self, idx, qjl, gamma, norms) -> torch.Tensor:
        x_mse = self.base.dequantize(idx, norms)
        scale = (math.sqrt(math.pi / 2) / self.d) * gamma.unsqueeze(-1)
        residual_hat = scale * (qjl @ self.S)
        return x_mse + residual_hat

    def quantize_dequantize(self, x: torch.Tensor) -> torch.Tensor:
        return self.dequantize(*self.quantize(x))

    def estimate_inner_product(self, y: torch.Tensor, idx, qjl, gamma, norms) -> torch.Tensor:
        x_hat = self.dequantize(idx, qjl, gamma, norms)
        return (y * x_hat).sum(dim=-1)


class TurboQuantProdNumPy:
    def __init__(self, d: int, b: int, density: str = "gaussian", seed: int = 0):
        if b < 1:
            raise ValueError("Prod needs b >= 1 (QJL consumes 1 bit)")
        self.d = d
        self.b = b
        self.base = TurboQuantMSENumPy(d, b - 1, density=density, seed=seed)
        rng = np.random.default_rng(seed + 1)
        self.S = rng.standard_normal((d, d))

    def quantize(self, x: np.ndarray):
        idx, norms = self.base.quantize(x)
        x_hat_mse = self.base.dequantize(idx, norms)
        r = x - x_hat_mse
        qjl = np.sign(r @ self.S.T)
        qjl[qjl == 0] = 1
        gamma = np.linalg.norm(r, axis=-1)
        return idx, qjl, gamma, norms

    def dequantize(self, idx, qjl, gamma, norms) -> np.ndarray:
        x_mse = self.base.dequantize(idx, norms)
        scale = (math.sqrt(math.pi / 2) / self.d) * gamma[..., None]
        return x_mse + scale * (qjl @ self.S)

    def quantize_dequantize(self, x: np.ndarray) -> np.ndarray:
        return self.dequantize(*self.quantize(x))
