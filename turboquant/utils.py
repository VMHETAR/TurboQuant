"""Shared utilities: seeding, devices, random vector generation, metrics."""

from __future__ import annotations

import os
import random

import numpy as np
import torch

__all__ = [
    "set_seed",
    "get_device",
    "random_unit_vectors_torch",
    "random_vectors_torch",
    "random_unit_vectors_np",
    "total_mse",
    "inner_product_stats",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer: str = "auto") -> torch.device:
    if prefer == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(prefer)


def random_unit_vectors_torch(n: int, d: int, seed: int = 0, device=None) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(n, d, generator=g)
    x = x / x.norm(dim=1, keepdim=True)
    return x.to(device) if device is not None else x


def random_vectors_torch(n: int, d: int, seed: int = 0, device=None) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(n, d, generator=g)
    return x.to(device) if device is not None else x


def random_unit_vectors_np(n: int, d: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, d))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def total_mse(x: torch.Tensor, x_hat: torch.Tensor) -> torch.Tensor:
    """Total squared error ||x - x_hat||^2, shape (n,) for inputs (n, d)."""
    return ((x - x_hat) ** 2).sum(dim=-1)


def inner_product_stats(y: torch.Tensor, x: torch.Tensor, x_hat: torch.Tensor) -> dict:
    """Mean signed error (bias), variance, and MSE of the inner-product estimate."""
    true_ip = (y * x).sum(dim=-1)
    est_ip = (y * x_hat).sum(dim=-1)
    err = est_ip - true_ip
    return {
        "bias": err.mean().item(),
        "variance": err.var(unbiased=False).item(),
        "mse": (err**2).mean().item(),
        "errors": err.detach().cpu().numpy(),
    }
