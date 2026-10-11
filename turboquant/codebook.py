"""Lloyd-Max codebook construction for the coordinate distribution of a randomly
rotated vector (paper: arXiv:2504.19874, Eq. for f_X).

Coordinate distribution of a uniform point on S^{d-1}:
    f_X(x) = Gamma(d/2) / (sqrt(pi) Gamma((d-1)/2)) * (1 - x^2)^((d-3)/2), x in [-1, 1]

which converges to N(0, 1/d) for large d. We support both densities and solve the
1-D continuous k-means (Lloyd-Max) problem with quantile initialization and
explicit empty-cluster handling.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.special import betainc
from scipy.stats import norm

__all__ = ["gaussian_pdf", "beta_pdf", "density_quantiles", "lloyd_max", "codebook_cost"]


def gaussian_pdf(x: np.ndarray, d: int) -> np.ndarray:
    sigma = 1.0 / np.sqrt(d)
    return np.exp(-0.5 * (x / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))


def beta_pdf(x: np.ndarray, d: int) -> np.ndarray:
    from math import lgamma

    log_c = lgamma(d / 2) - 0.5 * np.log(np.pi) - lgamma((d - 1) / 2)
    exponent = (d - 3) / 2.0
    body = np.where(np.abs(x) < 1.0, np.maximum(1 - x**2, 0.0) ** exponent, 0.0)
    return np.exp(log_c) * body


def _bin_mass_and_moment(density: str, d: int, lo: float, hi: float):
    """Return (mass=P[X in (lo,hi)], first_moment=E[X 1_{X in (lo,hi)}])."""
    lo = max(lo, -1.0)
    hi = min(hi, 1.0)
    if hi <= lo:
        return 0.0, 0.0
    if density == "gaussian":
        sigma = 1.0 / np.sqrt(d)
        mass = norm.cdf(hi / sigma) - norm.cdf(lo / sigma)
        # E[X 1_{X in (lo,hi)}] = integral_lo^hi x f(x) dx
        #   = sigma * (phi(lo/sigma) - phi(hi/sigma)), phi standard normal pdf
        first = sigma * (np.exp(-0.5 * (lo / sigma) ** 2) - np.exp(-0.5 * (hi / sigma) ** 2)) / np.sqrt(2 * np.pi)
        return float(mass), float(first)
    elif density == "beta":
        # x = 1 - 2t, t ~ Beta(alpha, alpha), alpha = (d-1)/2
        alpha = (d - 1) / 2.0
        t_lo = (1 - hi) / 2.0
        t_hi = (1 - lo) / 2.0
        beta2a = 2 * alpha
        # P[t in (t_lo, t_hi)] via regularized incomplete beta
        i_hi = betainc(alpha, alpha, t_hi)
        i_lo = betainc(alpha, alpha, t_lo)
        mass_t = i_hi - i_lo
        # E[t 1_{t in I}] = alpha/(alpha+beta) * (I_{t_hi}(alpha+1, alpha) - I_{t_lo}(...))
        e_t = (alpha / (2 * alpha)) * (
            betainc(alpha + 1, alpha, t_hi) - betainc(alpha + 1, alpha, t_lo)
        )
        mass = mass_t
        first = mass_t - 2 * e_t  # E[(1-2t) 1] = P - 2 E[t 1]
        return float(mass), float(first)
    raise ValueError(density)


def density_quantiles(density: str, d: int, K: int) -> np.ndarray:
    """Quantile-based initialization: c_i = F^{-1}((i + 0.5) / K)."""
    probs = (np.arange(K) + 0.5) / K
    if density == "gaussian":
        return norm.ppf(probs, scale=1.0 / np.sqrt(d))
    alpha = (d - 1) / 2.0
    from scipy.stats import beta as beta_dist

    t = beta_dist.ppf(probs, alpha, alpha)
    return 1.0 - 2.0 * t


def lloyd_max(d: int, b: int, density: str = "gaussian", max_iter: int = 200, tol: float = 1e-12) -> torch.Tensor:
    """Solve the continuous Lloyd-Max problem. Returns sorted centroids (K=2^b)."""
    K = 2**b
    centroids = np.sort(density_quantiles(density, d, K))
    for _ in range(max_iter):
        bounds = np.concatenate([[-1.0], 0.5 * (centroids[:-1] + centroids[1:]), [1.0]])
        new = centroids.copy()
        for i in range(K):
            mass, first = _bin_mass_and_moment(density, d, bounds[i], bounds[i + 1])
            if mass > 0:
                new[i] = first / mass
            else:
                # Empty cluster: re-split the adjacent bin with the largest mass.
                # Move this centroid to the midpoint of the largest neighboring cell.
                masses = [
                    _bin_mass_and_moment(density, d, bounds[j], bounds[j + 1])[0] for j in range(K)
                ]
                j = int(np.argmax(masses))
                new[i] = 0.5 * (bounds[j] + bounds[j + 1])
        new = np.sort(new)
        if np.max(np.abs(new - centroids)) < tol:
            centroids = new
            break
        centroids = new
    return torch.tensor(centroids, dtype=torch.float32)


def codebook_cost(centroids: torch.Tensor, d: int, density: str = "gaussian") -> float:
    """Distortion C(f, b) = sum_i integral |x - c_i|^2 f(x) dx over the Voronoi cells."""
    c = centroids.numpy()
    bounds = np.concatenate([[-1.0], 0.5 * (c[:-1] + c[1:]), [1.0]])
    total = 0.0
    for i in range(len(c)):
        # E[(X - c)^2 1_I] = E[X^2 1_I] - 2 c E[X 1_I] + c^2 P(I)
        # compute second moment numerically with high-resolution quadrature
        xs = np.linspace(bounds[i], bounds[i + 1], 512)
        if density == "gaussian":
            w = gaussian_pdf(xs, d)
        else:
            w = beta_pdf(xs, d)
        dx = xs[1] - xs[0] if len(xs) > 1 else 0.0
        mass = np.trapezoid(w, xs)
        m1 = np.trapezoid(xs * w, xs)
        m2 = np.trapezoid(xs**2 * w, xs)
        total += m2 - 2 * c[i] * m1 + c[i] ** 2 * mass
    return float(total)
