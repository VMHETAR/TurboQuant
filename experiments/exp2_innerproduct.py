"""Experiment 2: inner-product error & bias — MSE-only vs Prod at the same total bits.

Compare b=3 MSE vs b=3 Prod (2-bit MSE + 1-bit QJL). Report mean signed error
(bias), variance, and a histogram of signed errors. Verify the unbiasedness
claim of Prod (bias -> 0 as quantizer seeds are averaged).
"""
import csv, os, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from turboquant.mse import TurboQuantMSE
from turboquant.prod import TurboQuantProd
from turboquant.utils import random_unit_vectors_torch

D, B, N, RUNS = 128, 3, 4000, 5
os.makedirs("results/data", exist_ok=True)
os.makedirs("results/figures", exist_ok=True)

errs_mse, errs_prod = [], []
rows = []
for r in range(RUNS):
    x = random_unit_vectors_torch(N, D, seed=2000 + r)
    y = random_unit_vectors_torch(N, D, seed=3000 + r)
    true_ip = (y * x).sum(-1)

    m = TurboQuantMSE(D, B, seed=500 + r)
    xh = m.quantize_dequantize(x)
    e_m = ((y * xh).sum(-1) - true_ip)

    p = TurboQuantProd(D, B, seed=500 + r)
    xh_p = p.quantize_dequantize(x)
    e_p = ((y * xh_p).sum(-1) - true_ip)

    errs_mse.append(e_m.numpy()); errs_prod.append(e_p.numpy())
    # self inner-product (y = x): exposes the shrinkage bias of MSE-only
    self_m = ((x * xh).sum(-1) - 1.0)
    self_p = ((x * xh_p).sum(-1) - 1.0)
    rows.append({
        "run": r,
        "mse_bias": e_m.mean().item(), "mse_var": e_m.var(unbiased=False).item(),
        "prod_bias": e_p.mean().item(), "prod_var": e_p.var(unbiased=False).item(),
        "mse_self_ip_bias": self_m.mean().item(),
        "prod_self_ip_bias": self_p.mean().item(),
    })
    print(rows[-1])

with open("results/data/exp2.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)

em = np.concatenate(errs_mse); ep = np.concatenate(errs_prod)
print(f"MSE-only: bias={em.mean():.5f} var={em.var():.5f}")
print(f"Prod:     bias={ep.mean():.5f} var={ep.var():.5f}")

plt.figure(figsize=(12, 4.5))
plt.subplot(1, 2, 1)
plt.hist(em, bins=80, alpha=0.6, label=f"MSE-only (b={B})", density=True)
plt.hist(ep, bins=80, alpha=0.6, label=f"Prod (b={B})", density=True)
plt.xlabel(r"$\langle y,\hat{x}\rangle - \langle y,x\rangle$")
plt.ylabel("density"); plt.legend(); plt.title("Random-y inner-product error")
plt.subplot(1, 2, 2)
sm = [r["mse_self_ip_bias"] for r in rows]
sp = [r["prod_self_ip_bias"] for r in rows]
plt.bar(["MSE-only", "Prod"], [np.mean(sm), np.mean(sp)],
        yerr=[np.std(sm), np.std(sp)], capsize=6, color=["C0", "C1"])
plt.ylabel(r"$\mathbb{E}[\langle x,\hat{x}\rangle] - \|x\|^2$")
plt.title("Self-IP bias (y=x): shrinkage test")
plt.tight_layout()
plt.savefig("results/figures/exp2_innerproduct.png", dpi=150)
plt.savefig("results/figures/exp2_innerproduct.pdf")
print("saved")
