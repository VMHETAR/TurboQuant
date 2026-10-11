"""Analyze raw per-pair errors into all report statistics and figures.

Reads research_unbiased/config.yaml + results/raw_errors.csv, writes:
  results/summary.csv   per (d,b,quantizer): n, mean, bootstrap 95% CI, t, p, p_holm
  results/paired.csv    per (d,b): Wilcoxon on absolute errors + Cliff's delta
  results/slopes.csv    per (quantizer,b): OLS slope of log(var)~log(d) + 95% CI
  results/power.csv     (folded into summary.csv as n_for_bias_0.01)
  figures/fig_a_bias_vs_bits.{png,pdf}
  figures/fig_b_var_vs_dim.{png,pdf}
  figures/fig_c_histograms.{png,pdf}
  results/stats.json    full numeric dump for the report
"""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))


def holm(pvals):
    """Holm step-down adjusted p-values. Returns array aligned with input."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        a = (m - rank) * p[idx]
        running = max(running, min(a, 1.0))
        adj[idx] = running
    return adj


def bootstrap_mean_ci(errs, n_boot, rng, chunk=1000):
    """95% percentile bootstrap CI of the mean, chunked to bound memory."""
    errs = np.asarray(errs, dtype=np.float64)
    n = len(errs)
    means = np.empty(n_boot)
    for s in range(0, n_boot, chunk):
        c = min(chunk, n_boot - s)
        idx = rng.integers(0, n, size=(c, n))
        means[s:s + c] = errs[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), means


def cliffs_delta_paired(a, b):
    """Paired Cliff's delta on absolute errors: P(a>b)-P(b>a) ignoring ties."""
    a = np.asarray(a)
    b = np.asarray(b)
    gt = int((a > b).sum())
    lt = int((a < b).sum())
    n = len(a)
    return (gt - lt) / n, gt, lt, n - gt - lt


def main():
    with open(os.path.join(HERE, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    repo = os.path.dirname(HERE)
    raw = os.path.join(repo, cfg["out_raw"])
    res_dir = os.path.join(repo, "research_unbiased", "results")
    fig_dir = os.path.join(repo, "research_unbiased", "figures")
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    n_boot = int(cfg.get("bootstrap_resamples", 10000))
    boot_seed = int(cfg.get("bootstrap_seed", 12345))
    delta = float(cfg.get("target_bias", 0.01))
    alpha = float(cfg.get("alpha", 0.05))
    z_a = float(stats.norm.ppf(1 - alpha / 2))
    z_b = float(stats.norm.ppf(float(cfg.get("power", 0.8))))
    dims = list(cfg["dimensions"])
    bits = list(cfg["bit_widths"])

    # --- load raw CSV (streaming, no pandas needed) ---
    from collections import defaultdict
    cells = defaultdict(lambda: {"mse": [], "prod": []})
    with open(raw, newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            key = (int(row["d"]), int(row["b"]))
            cells[key]["mse"].append(float(row["err_mse"]))
            cells[key]["prod"].append(float(row["err_prod"]))
    for k in cells:
        cells[k]["mse"] = np.asarray(cells[k]["mse"], dtype=np.float64)
        cells[k]["prod"] = np.asarray(cells[k]["prod"], dtype=np.float64)
    print(f"loaded {len(cells)} cells from {raw}")

    # --- per-cell summary: mean, bootstrap CI, t-test, power ---
    rng = np.random.default_rng(boot_seed)
    summary = []
    raw_p = []
    keys_order = sorted(cells.keys(), key=lambda t: (dims.index(t[0]), bits.index(t[1])))
    for (d, b) in keys_order:
        for q in ("mse", "prod"):
            errs = cells[(d, b)][q]
            n = len(errs)
            mean = float(errs.mean())
            var = float(errs.var(ddof=0))
            std = float(errs.std(ddof=1)) if n > 1 else float("nan")
            lo, hi, _ = bootstrap_mean_ci(errs, n_boot, rng)
            tstat, pval = stats.ttest_1samp(errs, 0.0)
            n_req = ((z_a + z_b) * std / delta) ** 2 if std > 0 else float("nan")
            summary.append({"d": d, "b": b, "quantizer": q, "n": n,
                            "mean": mean, "ci_lo": lo, "ci_hi": hi,
                            "var": var, "std": std, "t": float(tstat),
                            "p": float(pval), "n_for_bias_0.01": float(n_req)})
            raw_p.append(float(pval))
    adj = holm(raw_p)
    for row, a in zip(summary, adj):
        row["p_holm"] = float(a)
        row["reject_holm_0.05"] = bool(a < 0.05)

    with open(os.path.join(res_dir, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    # --- paired Wilcoxon on absolute errors + Cliff's delta ---
    paired = []
    praw = []
    for (d, b) in keys_order:
        am = np.abs(cells[(d, b)]["mse"])
        ap = np.abs(cells[(d, b)]["prod"])
        try:
            res = stats.wilcoxon(am, ap, zero_method="wilcox", alternative="two-sided")
            wstat, pval = float(res.statistic), float(res.pvalue)
        except Exception as e:  # pragma: no cover - degenerate cell
            wstat, pval = float("nan"), 1.0
        cd, gt, lt, tie = cliffs_delta_paired(am, ap)
        med_diff = float(np.median(am - ap))
        mean_abs_m = float(am.mean())
        mean_abs_p = float(ap.mean())
        paired.append({"d": d, "b": b, "n": len(am), "wilcoxon_W": wstat, "p": pval,
                       "cliffs_delta": float(cd), "n_mse_worse": gt,
                       "n_prod_worse": lt, "n_ties": tie,
                       "median_absdiff_mse_minus_prod": med_diff,
                       "mean_abs_mse": mean_abs_m, "mean_abs_prod": mean_abs_p})
        praw.append(float(pval))
    padj = holm(praw)
    for row, a in zip(paired, padj):
        row["p_holm"] = float(a)
    with open(os.path.join(res_dir, "paired.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(paired[0].keys()))
        w.writeheader()
        w.writerows(paired)

    # --- H3: OLS log(var) ~ log(d) per (quantizer, b) ---
    slopes = []
    var_lookup = {(r["d"], r["b"], r["quantizer"]): r["var"] for r in summary}
    for q in ("mse", "prod"):
        for b in bits:
            xs, ys = [], []
            for d in dims:
                v = var_lookup[(d, b, q)]
                if v > 0:
                    xs.append(np.log(d))
                    ys.append(np.log(v))
            xs = np.array(xs)
            ys = np.array(ys)
            lr = stats.linregress(xs, ys)
            df = len(xs) - 2
            tcrit = float(stats.t.ppf(0.975, df)) if df > 0 else float("nan")
            ci_lo = lr.slope - tcrit * lr.stderr if df > 0 else float("nan")
            ci_hi = lr.slope + tcrit * lr.stderr if df > 0 else float("nan")
            slopes.append({"quantizer": q, "b": b, "n_points": len(xs),
                           "slope": float(lr.slope), "stderr": float(lr.stderr),
                           "ci_lo": float(ci_lo), "ci_hi": float(ci_hi),
                           "intercept": float(lr.intercept),
                           "r_squared": float(lr.rvalue ** 2),
                           "p_slope": float(lr.pvalue)})
    with open(os.path.join(res_dir, "slopes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(slopes[0].keys()))
        w.writeheader()
        w.writerows(slopes)

    with open(os.path.join(res_dir, "stats.json"), "w") as f:
        json.dump({"summary": summary, "paired": paired, "slopes": slopes,
                   "config": cfg, "n_boot": n_boot}, f, indent=2)

    # ================= figures =================
    # (a) bias vs bit-width with bootstrap CIs, one panel per dimension
    fig, axes = plt.subplots(1, len(dims), figsize=(4 * len(dims), 4), sharey=True)
    if len(dims) == 1:
        axes = [axes]
    lut = {(r["d"], r["b"], r["quantizer"]): r for r in summary}
    for ax, d in zip(axes, dims):
        for q, marker, color in (("mse", "o", "C0"), ("prod", "s", "C1")):
            ys = [lut[(d, b, q)]["mean"] for b in bits]
            lo = [lut[(d, b, q)]["ci_lo"] for b in bits]
            hi = [lut[(d, b, q)]["ci_hi"] for b in bits]
            ax.errorbar(bits, ys, yerr=[np.array(ys) - np.array(lo), np.array(hi) - np.array(ys)],
                        marker=marker, color=color, capsize=4, label=q.upper())
        ax.axhline(0, color="k", lw=0.8, ls="--")
        ax.set_title(f"d={d}")
        ax.set_xlabel("bit-width b")
        ax.set_xscale("linear")
    axes[0].set_ylabel("mean signed error (est - true)")
    axes[0].legend()
    fig.suptitle("Bias vs bit-width with 95% bootstrap CIs (pooled over 5 seeds)")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig_a_bias_vs_bits.png"), dpi=150)
    fig.savefig(os.path.join(fig_dir, "fig_a_bias_vs_bits.pdf"))
    plt.close(fig)

    # (b) error variance vs dimension, log-log, with OLS fits; one panel per bit-width
    fig, axes = plt.subplots(1, len(bits), figsize=(4 * len(bits), 4), sharey=True)
    if len(bits) == 1:
        axes = [axes]
    for ax, b in zip(axes, bits):
        for q, marker, color in (("mse", "o", "C0"), ("prod", "s", "C1")):
            vs = [lut[(d, b, q)]["var"] for d in dims]
            ax.loglog(dims, vs, marker + "-", color=color, label=q.upper())
            srow = next(s for s in slopes if s["quantizer"] == q and s["b"] == b)
            xx = np.array(dims, dtype=float)
            fit = np.exp(srow["intercept"]) * xx ** srow["slope"]
            ax.loglog(xx, fit, "--", color=color, alpha=0.6)
            ax.text(0.05, 0.95 if q == "mse" else 0.82,
                    f"{q}: s={srow['slope']:.2f} [{srow['ci_lo']:.2f},{srow['ci_hi']:.2f}]",
                    transform=ax.transAxes, fontsize=8, color=color, va="top")
        ax.set_title(f"b={b}")
        ax.set_xlabel("dimension d")
    axes[0].set_ylabel("error variance")
    axes[0].legend()
    fig.suptitle("Error variance vs dimension (log-log) with OLS slopes")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig_b_var_vs_dim.png"), dpi=150)
    fig.savefig(os.path.join(fig_dir, "fig_b_var_vs_dim.pdf"))
    plt.close(fig)

    # (c) error histograms for representative cell
    rd = int(cfg["representative_cell"]["d"])
    rb = int(cfg["representative_cell"]["b"])
    em = cells[(rd, rb)]["mse"]
    ep = cells[(rd, rb)]["prod"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    rng_h = np.histogram_bin_edges(np.concatenate([em, ep]), bins=120)
    axes[0].hist(em, bins=rng_h, alpha=0.7, color="C0", density=True)
    axes[0].axvline(em.mean(), color="C0", ls="--", label=f"mean={em.mean():.4f}")
    axes[0].axvline(0, color="k", lw=0.8)
    axes[0].set_title(f"MSE signed errors (d={rd}, b={rb}, n={len(em)})")
    axes[0].set_xlabel("est - true")
    axes[0].legend()
    axes[1].hist(ep, bins=rng_h, alpha=0.7, color="C1", density=True)
    axes[1].axvline(ep.mean(), color="C1", ls="--", label=f"mean={ep.mean():.4f}")
    axes[1].axvline(0, color="k", lw=0.8)
    axes[1].set_title(f"Prod signed errors (d={rd}, b={rb}, n={len(ep)})")
    axes[1].set_xlabel("est - true")
    axes[1].legend()
    fig.suptitle(f"Error distributions, representative cell d={rd} b={rb}")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig_c_histograms.png"), dpi=150)
    fig.savefig(os.path.join(fig_dir, "fig_c_histograms.pdf"))
    plt.close(fig)

    # --- console digest ---
    print("\n== summary (mean [95% boot CI], Holm p) ==")
    for r in summary:
        print(f"d={r['d']} b={r['b']} {r['quantizer']:4s} mean={r['mean']:+.5f} "
              f"[{r['ci_lo']:+.5f},{r['ci_hi']:+.5f}] var={r['var']:.6f} "
              f"p={r['p']:.3g} p_holm={r['p_holm']:.3g} npow={r['n_for_bias_0.01']:.0f}")
    print("\n== slopes log(var)~log(d) ==")
    for s in slopes:
        print(f"{s['quantizer']:4s} b={s['b']} slope={s['slope']:+.3f} "
              f"[{s['ci_lo']:+.3f},{s['ci_hi']:+.3f}] R2={s['r_squared']:.3f} p={s['p_slope']:.3g}")
    print("\n== paired Wilcoxon on |err| ==")
    for p in paired:
        print(f"d={p['d']} b={p['b']} W={p['wilcoxon_W']:.3g} p={p['p']:.3g} "
              f"p_holm={p['p_holm']:.3g} cliff={p['cliffs_delta']:+.3f} "
              f"meddiff={p['median_absdiff_mse_minus_prod']:+.5f}")
    print(f"\nwrote {os.path.join(res_dir, 'summary.csv')}, paired.csv, slopes.csv, stats.json")
    print(f"figures in {fig_dir}")


if __name__ == "__main__":
    main()
