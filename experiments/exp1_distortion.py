"""Experiment 1: Distortion (total MSE) vs bit-width, with the paper's bounds.

Paper bounds (arXiv:2504.19874):
  upper: D_mse <= (sqrt(3)*pi/2) * 4^-b
  lower: D_mse >= 4^-b
  small-b refined: b=1..4 -> 0.36, 0.117, 0.03, 0.009
"""
import csv, math, sys, os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from turboquant.mse import TurboQuantMSE
from turboquant.utils import random_unit_vectors_torch

D = 128
N = 10000
RUNS = 5
BITS = [1, 2, 3, 4, 5, 6, 7, 8]

os.makedirs("results/data", exist_ok=True)
os.makedirs("results/figures", exist_ok=True)

rows = []
for b in BITS:
    vals = []
    for r in range(RUNS):
        torch.manual_seed(100 * b + r)
        m = TurboQuantMSE(D, b, density="gaussian", seed=100 * b + r)
        x = random_unit_vectors_torch(N, D, seed=1000 + r)
        mse = []
        for chunk in torch.split(x, 512):
            xh = m.quantize_dequantize(chunk)
            mse.append(((chunk - xh) ** 2).sum(-1))
        vals.append(torch.cat(mse).mean().item())
    rows.append((b, np.mean(vals), np.std(vals)))
    print(f"b={b}: MSE={np.mean(vals):.5f} +- {np.std(vals):.5f}")

with open("results/data/exp1.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["b", "mse_mean", "mse_std"])
    w.writerows(rows)

bs = [r[0] for r in rows]
means = [r[1] for r in rows]
stds = [r[2] for r in rows]
bgrid = np.linspace(1, 8, 50)
upper = (math.sqrt(3) * math.pi / 2) / 4 ** bgrid
lower = 1.0 / 4 ** bgrid

plt.figure(figsize=(7, 5))
plt.errorbar(bs, means, yerr=stds, marker="o", capsize=4, label="TurboQuant-MSE (empirical)")
plt.plot(bgrid, upper, "--", label=r"upper bound $\frac{\sqrt{3}\pi}{2}4^{-b}$")
plt.plot(bgrid, lower, ":", label=r"lower bound $4^{-b}$")
paper = {1: 0.36, 2: 0.117, 3: 0.03, 4: 0.009}
plt.scatter(list(paper), list(paper.values()), marker="x", s=80, color="red",
            label="paper refined values (b=1..4)", zorder=5)
plt.yscale("log")
plt.xlabel("bits per coordinate b")
plt.ylabel(r"$D_{\mathrm{mse}} = \mathbb{E}\|x-\hat{x}\|^2$")
plt.title(f"Exp1: distortion vs bits (d={D}, {N} vectors, {RUNS} runs)")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()
plt.savefig("results/figures/exp1_distortion.png", dpi=150)
plt.savefig("results/figures/exp1_distortion.pdf")
print("saved results/figures/exp1_distortion.{png,pdf}")
