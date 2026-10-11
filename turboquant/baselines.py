"""Baselines: no-rotation Lloyd-Max, uniform scalar quantization, PQ."""

from __future__ import annotations

import numpy as np
import torch

from .codebook import lloyd_max

__all__ = ["NoRotationLloydMax", "UniformScalarQuantizer", "PQBaseline"]


class NoRotationLloydMax:
    """Lloyd-Max on the raw coordinates of the data (no random rotation)."""

    def __init__(self, d: int, b: int, train_vectors: np.ndarray, seed: int = 0):
        self.d = d
        self.b = b
        K = 2**b
        rng = np.random.default_rng(seed)
        flat = train_vectors.reshape(-1)
        # Quantile-based init per K centroids, then Lloyd iterations on samples.
        cents = np.quantile(flat, (np.arange(K) + 0.5) / K)
        for _ in range(100):
            idx = np.argmin(np.abs(flat[:, None] - cents[None, :]), axis=1)
            new = cents.copy()
            for k in range(K):
                mask = idx == k
                if mask.any():
                    new[k] = flat[mask].mean()
                else:
                    new[k] = flat[rng.integers(len(flat))]
            new.sort()
            if np.allclose(new, cents):
                cents = new
                break
            cents = new
        self.codebook = torch.tensor(cents, dtype=torch.float32)

    def quantize_dequantize(self, x: torch.Tensor) -> torch.Tensor:
        norms = x.norm(dim=-1, keepdim=True)
        safe = torch.where(norms > 0, norms, torch.ones_like(norms))
        xu = x / safe
        idx = torch.argmin(torch.abs(xu.unsqueeze(-1) - self.codebook), dim=-1)
        return self.codebook[idx] * norms


class UniformScalarQuantizer:
    def __init__(self, d: int, b: int):
        self.d = d
        self.b = b
        K = 2**b
        # Coordinates of a unit vector lie in (-1, 1); uniform grid.
        self.codebook = torch.linspace(-1 + 1 / K, 1 - 1 / K, K)

    def quantize_dequantize(self, x: torch.Tensor) -> torch.Tensor:
        norms = x.norm(dim=-1, keepdim=True)
        safe = torch.where(norms > 0, norms, torch.ones_like(norms))
        xu = x / safe
        idx = torch.argmin(torch.abs(xu.unsqueeze(-1) - self.codebook), dim=-1)
        return self.codebook[idx] * norms


class PQBaseline:
    """Product quantization: m subvectors, k-means with 2^(b*d/m) centroids each,
    chosen so the total bits per vector match b*d."""

    def __init__(self, d: int, b: int, m: int = 8, seed: int = 0):
        assert d % m == 0
        self.d = d
        self.b = b
        self.m = m
        self.sub = d // m
        self.train_seed = seed
        # standard PQ: 8 bits (256 centroids) per subquantizer; match the total
        # bit budget b*d by choosing m = b*d/8 (largest divisor of d that fits).
        target_m = max(1, (b * d) // 8)
        m = max(k for k in range(1, target_m + 1) if d % k == 0)
        self.m = m
        self.sub = d // m
        self.ksub = 256
        self.centroids = None

    def fit(self, train: np.ndarray):
        from sklearn.cluster import KMeans

        self.centroids = []
        for j in range(self.m):
            sub = train[:, j * self.sub:(j + 1) * self.sub]
            km = KMeans(n_clusters=self.ksub, n_init=4, random_state=self.train_seed)
            km.fit(sub)
            self.centroids.append(km.cluster_centers_)

    def quantize_dequantize(self, x: torch.Tensor) -> torch.Tensor:
        norms = x.norm(dim=-1, keepdim=True)
        safe = torch.where(norms > 0, norms, torch.ones_like(norms))
        xu = (x / safe).numpy()
        out = np.zeros_like(xu)
        for j in range(self.m):
            sub = xu[:, j * self.sub:(j + 1) * self.sub]
            d2 = ((sub[:, None, :] - self.centroids[j][None, :, :]) ** 2).sum(-1)
            out[:, j * self.sub:(j + 1) * self.sub] = self.centroids[j][d2.argmin(1)]
        return torch.tensor(out, dtype=torch.float32) * norms
