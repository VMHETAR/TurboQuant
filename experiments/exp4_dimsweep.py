"""Experiment 4: dimension sweep; Gaussian vs exact-Beta codebooks."""
import csv, os, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from turboquant.mse import TurboQuantMSE
from turboquant.utils import random_unit_vectors_torch

DS = [16, 32, 64, 128, 768, 1536]
BITS = [2, 3]
RUNS = 5
os.makedirs("results/data", exist_ok=True)
os.makedirs("results/figures", exist_ok=True)

rows = []
for d in DS:
    for b in BITS:
        for density in ["gaussian", "beta"]:
            vals = []
            for r in range(RUNS):
                m = TurboQuantMSE(d, b, density=density, seed=700 + r)
                x = random_unit_vectors_torch(2000, d, seed=5000 + r)
                xh = m.quantize_dequantize(x)
                vals.append(((x - xh) ** 2).sum(-1).mean().item())
            rows.append({"d": d, "b": b, "density": density,
                         "mse_mean": float(np.mean(vals)), "mse_std": float(np.std(vals))})
            print(rows[-1])

with open("results/data/exp4.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)

plt.figure(figsize=(12, 5))
for i, b in enumerate(BITS):
    plt.subplot(1, 2, i + 1)
    for density, style in [("gaussian", "o-"), ("beta", "s-")]:
        sub = [r for r in rows if r["b"] == b and r["density"] == density]
        sub.sort(key=lambda r: r["d"])
        plt.errorbar([r["d"] for r in sub], [r["mse_mean"] for r in sub],
                     yerr=[r["mse_std"] for r in sub], fmt=style, capsize=3, label=density)
    plt.xscale("log"); plt.yscale("log")
    plt.xlabel("dimension d"); plt.ylabel(r"$D_{\mathrm{mse}}$ (b=%d)" % b)
    plt.title(f"Exp4 bits b={b}")
    plt.legend(); plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()
plt.savefig("results/figures/exp4_dimsweep.png", dpi=150)
plt.savefig("results/figures/exp4_dimsweep.pdf")
print("saved")
