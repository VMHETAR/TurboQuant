"""Run the unbiased-inner-product experiment.

Reads research_unbiased/config.yaml, generates synthetic unit-vector pairs,
evaluates TurboQuant MSE vs Prod at matched total bit-widths, and streams
per-pair raw results to CSV.

Each CSV row traces one vector pair:
  d, b, rep, pair_id, x_seed, y_seed, qseed, true_ip, est_mse, est_prod,
  err_mse, err_prod

Determinism: all RNG comes from torch.Generator seeds recorded per row;
quantizer codebooks/rotations are seeded by qseed (see config header).
"""
import csv
import json
import os
import sys

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import turboquant.codebook as _cb
import turboquant.mse as _mse_mod

# Memoize Lloyd-Max codebooks: deterministic in (d, b, density), so compute
# once per cell instead of once per rep (b=8, K=256 takes ~6s per call).
_lloyd_memo = {}
_lloyd_orig = _cb.lloyd_max


def _lloyd_cached(d, b, density="gaussian", max_iter=200, tol=1e-12):
    key = (d, b, density, max_iter, tol)
    if key not in _lloyd_memo:
        _lloyd_memo[key] = _lloyd_orig(d, b, density=density, max_iter=max_iter, tol=tol)
    return _lloyd_memo[key].clone()


_cb.lloyd_max = _lloyd_cached
_mse_mod.lloyd_max = _lloyd_cached
from turboquant.mse import TurboQuantMSE
from turboquant.prod import TurboQuantProd
from turboquant.utils import random_unit_vectors_torch

HERE = os.path.dirname(os.path.abspath(__file__))


def load_config(path=None):
    path = path or os.path.join(HERE, "config.yaml")
    with open(path) as f:
        return yaml.safe_load(f), path


def main():
    cfg, cfg_path = load_config()
    dims = cfg["dimensions"]
    bits = cfg["bit_widths"]
    n = cfg["n_pairs_per_rep"]
    reps = cfg["seeds"]
    bs = cfg["batch_size"]
    density = cfg.get("density", "gaussian")
    device = torch.device(cfg.get("device", "cpu"))

    out_raw = os.path.join(os.path.dirname(HERE), cfg["out_raw"]) \
        if not os.path.isabs(cfg["out_raw"]) else cfg["out_raw"]
    out_manifest = os.path.join(os.path.dirname(HERE), cfg["out_manifest"]) \
        if not os.path.isabs(cfg["out_manifest"]) else cfg["out_manifest"]
    # config paths are relative to repo root
    repo_root = os.path.dirname(HERE)
    out_raw = os.path.join(repo_root, cfg["out_raw"])
    out_manifest = os.path.join(repo_root, cfg["out_manifest"])
    os.makedirs(os.path.dirname(out_raw), exist_ok=True)

    import torch as _t, numpy as _np, scipy as _sp, matplotlib as _mp
    versions = {
        "torch": _t.__version__, "numpy": _np.__version__,
        "scipy": _sp.__version__, "matplotlib": _mp.__version__,
        "python": sys.version.split()[0],
    }

    fieldnames = ["d", "b", "rep", "pair_id", "x_seed", "y_seed", "qseed",
                  "true_ip", "est_mse", "est_prod", "err_mse", "err_prod"]
    manifest_cells = []
    total_rows = 0
    with open(out_raw, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for di, d in enumerate(dims):
            for bi, b in enumerate(bits):
                for ri, rep in enumerate(reps):
                    cell_index = (di * len(bits) + bi) * len(reps) + ri
                    x_seed = 10000 + 2 * cell_index
                    y_seed = 10000 + 2 * cell_index + 1
                    qseed = 5000 + cell_index
                    manifest_cells.append({"d": d, "b": b, "rep": rep,
                                           "x_seed": x_seed, "y_seed": y_seed,
                                           "qseed": qseed})
                    mse = TurboQuantMSE(d, b, density=density, seed=qseed, device=device)
                    prod = TurboQuantProd(d, b, density=density, seed=qseed, device=device)
                    x = random_unit_vectors_torch(n, d, seed=x_seed, device=device)
                    y = random_unit_vectors_torch(n, d, seed=y_seed, device=device)
                    with torch.no_grad():
                        for s in range(0, n, bs):
                            xb = x[s:s + bs]
                            yb = y[s:s + bs]
                            true = (yb * xb).sum(-1)
                            xh_m = mse.quantize_dequantize(xb)
                            est_m = (yb * xh_m).sum(-1)
                            xh_p = prod.quantize_dequantize(xb)
                            est_p = (yb * xh_p).sum(-1)
                            true_l = true.cpu().tolist()
                            est_ml = est_m.cpu().tolist()
                            est_pl = est_p.cpu().tolist()
                            for k in range(len(true_l)):
                                pid = s + k
                                em = est_ml[k] - true_l[k]
                                ep = est_pl[k] - true_l[k]
                                w.writerow({"d": d, "b": b, "rep": rep,
                                            "pair_id": pid, "x_seed": x_seed,
                                            "y_seed": y_seed, "qseed": qseed,
                                            "true_ip": repr(float(true_l[k])),
                                            "est_mse": repr(float(est_ml[k])),
                                            "est_prod": repr(float(est_pl[k])),
                                            "err_mse": repr(float(em)),
                                            "err_prod": repr(float(ep))})
                                total_rows += 1
                    print(f"done d={d} b={b} rep={rep} rows={total_rows}", flush=True)
                    del mse, prod, x, y

    manifest = {"config": cfg, "config_path": cfg_path, "versions": versions,
                "cells": manifest_cells, "total_rows": total_rows,
                "columns": fieldnames,
                "notes": ("Matched-bits: MSE(d,b) vs Prod(d,b)=(b-1)-bit MSE+1-bit QJL. "
                          "y kept exact (asymmetric); only x is quantized. "
                          "Norms (MSE) and residual norms gamma (Prod) stored unquantized "
                          "and excluded from the bit budget -- see report limitations.")}
    with open(out_manifest, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"wrote {total_rows} rows -> {out_raw}")
    print(f"wrote manifest -> {out_manifest}")


if __name__ == "__main__":
    main()
