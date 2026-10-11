"""Random rotation matrices.

- dense: QR of i.i.d. Gaussian (paper's approach).
- hadamard: structured random signed Hadamard (fast, no dense d x d matmul);
  requires d to be a power of two.
"""

from __future__ import annotations

import math

import torch

__all__ = ["random_rotation", "hadamard_matrix", "random_hadamard_rotation", "apply_hadamard"]


def random_rotation(d: int, seed: int = 0, device=None) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    A = torch.randn(d, d, generator=g)
    Q, R = torch.linalg.qr(A)
    # Make the rotation a proper Haar draw w.r.t. signs (QR signs are not uniform).
    signs = torch.sign(torch.diag(R))
    signs[signs == 0] = 1
    Q = Q * signs.unsqueeze(0)
    return Q.to(device) if device is not None else Q


def hadamard_matrix(d: int) -> torch.Tensor:
    if d & (d - 1) != 0:
        raise ValueError("Hadamard requires d to be a power of two")
    H = torch.ones(1, 1)
    while H.shape[0] < d:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(d)


def apply_hadamard(x: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    return x @ H.T


def random_hadamard_rotation(d: int, seed: int = 0, device=None) -> torch.Tensor:
    """D1 @ H @ D2 with D1, D2 random sign diagonals, H normalized Hadamard."""
    H = hadamard_matrix(d)
    g = torch.Generator(device="cpu").manual_seed(seed)
    d1 = torch.sign(torch.randn(d, generator=g))
    d2 = torch.sign(torch.randn(d, generator=g))
    d1[d1 == 0] = 1
    d2[d2 == 0] = 1
    Q = torch.diag(d1) @ H @ torch.diag(d2)
    return Q.to(device) if device is not None else Q
