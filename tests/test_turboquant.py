"""Pytest suite: codebook sanity, no dead centroids, unbiasedness, shapes, np-vs-torch."""

import numpy as np
import pytest
import torch

from turboquant.codebook import (beta_pdf, codebook_cost, density_quantiles,
                                 gaussian_pdf, lloyd_max)
from turboquant.mse import TurboQuantMSE, TurboQuantMSENumPy
from turboquant.prod import TurboQuantProd, TurboQuantProdNumPy
from turboquant.rotations import random_rotation
from turboquant.utils import random_unit_vectors_np, random_unit_vectors_torch


def test_densities_integrate_to_one():
    xs = np.linspace(-1, 1, 20001)
    for d in (16, 128, 1536):
        assert np.trapezoid(gaussian_pdf(xs, d), xs) == pytest.approx(1.0, abs=1e-3)
        assert np.trapezoid(beta_pdf(xs, d), xs) == pytest.approx(1.0, abs=1e-6)


def test_codebook_sorted_and_finite():
    for density in ("gaussian", "beta"):
        for b in (1, 2, 3, 4):
            c = lloyd_max(128, b, density=density).numpy()
            assert c.shape == (2**b,)
            assert np.all(np.isfinite(c))
            assert np.all(np.diff(c) > 0)


def test_no_dead_centroids():
    d = 128
    for density in ("gaussian", "beta"):
        for b in (1, 2, 3, 4):
            c = lloyd_max(d, b, density=density).numpy()
            probs = np.zeros(len(c))
            xs = random_unit_vectors_np(2000, d, seed=1)
            y = xs @ random_rotation(d, seed=0).numpy().T
            idx = np.argmin(np.abs(y[..., None] - c), axis=-1)
            for k in range(len(c)):
                probs[k] = (idx == k).mean()
            # every centroid should capture a non-trivial share of coordinates
            assert probs.min() > 0.005, (density, b, probs)


def test_lloyd_beats_linspace_init():
    d, b = 128, 2
    c = lloyd_max(d, b)
    lin = torch.linspace(-1, 1, 2**b)
    assert codebook_cost(c, d) < codebook_cost(lin, d)


def test_mse_shapes_and_norm_scaling():
    d, b, n = 64, 2, 32
    m = TurboQuantMSE(d, b, seed=0)
    x = random_unit_vectors_torch(n, d, seed=0) * 3.0
    xh = m.quantize_dequantize(x)
    assert xh.shape == x.shape
    # scaling x by 3 must scale reconstruction by 3
    xh1 = m.quantize_dequantize(x / 3.0)
    assert torch.allclose(xh, xh1 * 3.0, atol=1e-4)


def test_prod_unbiased_inner_product():
    d, b = 256, 3
    m = TurboQuantProd(d, b, seed=0)
    rng_errors = []
    x = random_unit_vectors_torch(200, d, seed=1)
    y = random_unit_vectors_torch(200, d, seed=2)
    est = []
    for s in range(5):
        m.S = torch.randn(d, d, generator=torch.Generator().manual_seed(100 + s))
        idx, qjl, gamma, norms = m.quantize(x)
        xh = m.dequantize(idx, qjl, gamma, norms)
        est.append(((y * xh).sum(-1) - (y * x).sum(-1)).mean().item())
    mean_err = np.mean(est)
    # averaged over quantizer randomness the estimator should be ~unbiased
    assert abs(mean_err) < 0.02, mean_err


def test_prod_mse_inner_product_better_than_mse_only_bias():
    d, b = 128, 3
    mp = TurboQuantProd(d, b, seed=0)
    from turboquant.mse import TurboQuantMSE
    mm = TurboQuantMSE(d, b, seed=0)
    x = random_unit_vectors_torch(500, d, seed=3)
    y = random_unit_vectors_torch(500, d, seed=4)
    xh_p = mp.quantize_dequantize(x)
    xh_m = mm.quantize_dequantize(x)
    bias_p = ((y * xh_p).sum(-1) - (y * x).sum(-1)).mean().item()
    bias_m = ((y * xh_m).sum(-1) - (y * x).sum(-1)).mean().item()
    # MSE-only estimator systematically underestimates <x,x> = ||x||^2
    # (shrinkage bias); Prod should be ~unbiased for the same quantity.
    assert (x * x).sum(-1).mean().item() == pytest.approx(1.0, abs=0.05)
    self_ip_m = (x * xh_m).sum(-1).mean().item()
    self_ip_p = (x * xh_p).sum(-1).mean().item()
    assert self_ip_m < 0.99  # visible shrinkage bias
    assert abs(self_ip_p - 1.0) < abs(self_ip_m - 1.0)


def test_torch_numpy_mse_agree():
    d, b = 64, 3
    mt = TurboQuantMSE(d, b, seed=0)
    mn = TurboQuantMSENumPy(d, b, seed=0)
    mn.Pi = mt.Pi.numpy()
    mn.codebook = mt.codebook.numpy()
    x = random_unit_vectors_torch(16, d, seed=5)
    xt, nt = mt.quantize(x)
    xn, nn_ = mn.quantize(x.numpy())
    assert np.allclose(nt.numpy(), nn_)
    assert (xt.numpy() == xn).all()
    xh_t = mt.dequantize(xt, nt).numpy()
    xh_n = mn.dequantize(xn, nn_)
    assert np.allclose(xh_t, xh_n, atol=1e-5)


def test_torch_numpy_prod_agree():
    d, b = 64, 3
    pt = TurboQuantProd(d, b, seed=0)
    pn = TurboQuantProdNumPy(d, b, seed=0)
    pn.S = pt.S.numpy()
    pn.base.Pi = pt.base.Pi.numpy()
    pn.base.codebook = pt.base.codebook.numpy()
    x = random_unit_vectors_torch(16, d, seed=6)
    qt = pt.quantize(x)
    qn = pn.quantize(x.numpy())
    assert np.allclose(qt[0].numpy(), qn[0])
    assert np.allclose(qt[1].numpy(), qn[1])
    xh_t = pt.dequantize(*qt).numpy()
    xh_n = pn.dequantize(*qn)
    assert np.allclose(xh_t, xh_n, atol=1e-5)


def test_prod_rejects_zero_bits():
    with pytest.raises(ValueError):
        TurboQuantProd(32, 0)
