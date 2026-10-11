"""Experiment 7 (own extension): structured Hadamard rotation vs dense QR.

Hypothesis: a random signed Hadamard rotation achieves MSE comparable to a
dense QR (Haar) rotation at equal bit-width, while being much faster to
apply (O(d^2) with better constants / no dense matmul breakdown; and both
here use explicit matmuls but Hadamard avoids QR and can use fast transforms).
We measure (a) reconstruction MSE over seeds, (b) wall-clock time to
quantize-dequantize a large batch at increasing d.
"""
import csv, os, sys, time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from turboquant.mse import TurboQuantMSE, TurboQuantMSENumPy  # noqa
from turboquant.rotations import random_rotation, random_hadamard_rotation
from turboquant.codebook import lloyd_max
from turboquant.utils import random_unit_vectors_torch

D = 128
B = 3
RUNS = 5
os.makedirs("results/data", exist_ok=True)
os.makedirs("results/figures", exist_ok=True)

# (a) quality
rows = []
for rot_name in ["dense_qr", "hadamard"]:
    vals = []
    for r in range(RUNS):
        cb = lloyd_max(D, B, density="gaussian")
        if rot_name == "dense_qr":
            Pi = random_rotation(D, seed=r)
        else:
            Pi = random_hadamard_rotation(D, seed=r)
        m = TurboQuantMSE(D, B, density="gaussian", seed=r)
        m.Pi = Pi  # inject rotation, keep codebook identical
        x = random_unit_vectors_torch(4000, D, seed=9000 + r)
        xh = m.quantize_dequantize(x)
        vals.append(((x - xh) ** 2).sum(-1).mean().item())
    rows.append({"method": rot_name, "mse_mean": float(np.mean(vals)),
                 "mse_std": float(np.std(vals))})
    print(rows[-1])

# (b) speed
t_rows = []
for d in [128, 512, 1024, 2048]:
    x = random_unit_vectors_torch(2000, d, seed=0)
    for rot_name in ["dense_qr", "hadamard"]:
        # sparse-friendly: dense matmul for both, but time only the rotation
        if rot_name == "dense_qr":
            Pi = random_rotation(d, seed=0)
        else:
            Pi = random_hadamard_rotation(d, seed=0)
        t0 = time.perf_counter()
        for _ in range(5):
            y = x @ Pi.T
        dt = (time.perf_counter() - t0) / 5
        t_rows.append({"d": d, "method": rot_name, "sec_per_pass": dt})
        print(t_rows[-1])

with open("results/data/exp7_quality.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
with open("results/data/exp7_speed.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(t_rows[0].keys())); w.writeheader(); w.writerows(t_rows)

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.bar([r["method"] for r in rows], [r["mse_mean"] for r in rows],
        yerr=[r["mse_std"] for r in rows], capsize=5, color=["C0", "C2"])
plt.ylabel(r"$D_{\mathrm{mse}}$ (d=128, b=3)")
plt.title("Exp7a: rotation quality")
plt.subplot(1, 2, 2)
for rot_name, style in [("dense_qr", "o-"), ("hadamard", "s-")]:
    sub = [r for r in t_rows if r["method"] == rot_name]
    plt.plot([r["d"] for r in sub], [r["sec_per_pass"] for r in sub], style, label=rot_name)
plt.xlabel("d"); plt.ylabel("seconds per quantize (2000 vecs)")
plt.title("Exp7b: rotation speed")
plt.xscale("log"); plt.yscale("log"); plt.legend(); plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()
plt.savefig("results/figures/exp7_hadamard.png", dpi=150)
plt.savefig("results/figures/exp7_hadamard.pdf")
print("saved")
