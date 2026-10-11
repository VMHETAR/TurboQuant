"""Experiment 3: baselines at the same total bit budget, d=128.

- no-rotation Lloyd-Max (scalar, data-fitted)
- uniform scalar quantization
- PQ (m=8 subvectors)
- TurboQuant-MSE (rotated, Beta/Gaussian codebook)
"""
import csv, os, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from turboquant.mse import TurboQuantMSE
from turboquant.baselines import NoRotationLloydMax, UniformScalarQuantizer, PQBaseline
from turboquant.utils import random_unit_vectors_torch

D, N, RUNS = 128, 5000, 3
BITS = [1, 2, 3, 4]
os.makedirs("results/data", exist_ok=True)
os.makedirs("results/figures", exist_ok=True)

rows = []
for b in BITS:
    for name in ["turboquant", "no_rotation", "uniform", "pq"]:
        vals = []
        for r in range(RUNS):
            x = random_unit_vectors_torch(N, D, seed=4000 + r)
            if name == "turboquant":
                m = TurboQuantMSE(D, b, seed=600 + r)
                xh = m.quantize_dequantize(x)
            elif name == "no_rotation":
                m = NoRotationLloydMax(D, b, x.numpy(), seed=r)
                xh = m.quantize_dequantize(x)
            elif name == "uniform":
                m = UniformScalarQuantizer(D, b)
                xh = m.quantize_dequantize(x)
            else:
                m = PQBaseline(D, b, seed=r); m.fit(x.numpy())
                xh = m.quantize_dequantize(x)
            vals.append(((x - xh) ** 2).sum(-1).mean().item())
            b_eff = (8 * m.m / D) if name == "pq" else b
        rows.append({"b": b, "b_eff": b_eff, "method": name,
                     "mse_mean": np.mean(vals), "mse_std": np.std(vals)})
        print(rows[-1])

with open("results/data/exp3.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)

plt.figure(figsize=(7, 5))
for name, label in [("turboquant", "TurboQuant-MSE"), ("no_rotation", "No-rotation Lloyd-Max"),
                    ("uniform", "Uniform scalar"), ("pq", "PQ (m=8)")]:
    sub = [r for r in rows if r["method"] == name]
    plt.errorbar([r["b_eff"] for r in sub], [r["mse_mean"] for r in sub],
                 yerr=[r["mse_std"] for r in sub], marker="o", capsize=4, label=label)
plt.yscale("log")
plt.xlabel("bits per coordinate b"); plt.ylabel(r"$D_{\mathrm{mse}}$")
plt.title(f"Exp3: baselines (d={D})")
plt.legend(); plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()
plt.savefig("results/figures/exp3_baselines.png", dpi=150)
plt.savefig("results/figures/exp3_baselines.pdf")
print("saved")
