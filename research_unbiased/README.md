# Unbiased Inner-Product Estimation: Prod vs MSE in TurboQuant

Research study on top of the TurboQuant implementation in this repo
(`turboquant/`: MSE + Prod quantizers).

**Research question.** Does the Prod quantizer give an unbiased estimate of
inner products at low bit-widths, and does its estimation error differ
significantly from the MSE quantizer's error as dimension grows?

## Hypotheses

- **H1:** Mean signed error of the Prod inner-product estimate is zero (unbiased).
- **H2:** The MSE inner-product estimate is biased, with bias not vanishing as
  bit-width increases.
- **H3:** Variance of Prod's error decreases with dimension at a rate consistent
  with theory; MSE's does not.

## Layout

```
research_unbiased/
  config.yaml          pinned experiment config (dims, bits, n, seeds, rules)
  run_experiments.py   generates results/raw_errors.csv + results/manifest.json
  analyze.py           computes results/{summary,paired,slopes}.csv + stats.json
                       and figures/fig_{a,b,c}.*
  results/             raw_errors.csv (1M rows: 20 cells x 5 reps x 10k pairs),
                       manifest.json, summary.csv, paired.csv, slopes.csv
  figures/             fig_a_bias_vs_bits, fig_b_var_vs_dim, fig_c_histograms
  REPORT.md            3-5 page write-up (abstract → verdicts → limitations)
```

## One-command reproduction

```bash
bash research_unbiased/reproduce.sh
# equivalent to:
#   .venv/bin/python research_unbiased/run_experiments.py
#   .venv/bin/python research_unbiased/analyze.py
```

`run_experiments.py` reads `research_unbiased/config.yaml` and writes
`research_unbiased/results/raw_errors.csv` (~1M rows) plus `manifest.json`
(seeds, package versions, column docs). `analyze.py` reads only those two
files and regenerates every number in the report
(`summary.csv`, `paired.csv`, `slopes.csv`, `stats.json`) and all figures.
No network, no GPU required (CPU-only, ~10-20 min total).

## Design (exact)

- Synthetic unit vectors: `x, y ~ N(0,I_d)`, normalized; independent pairs.
- Grid: `d ∈ {64,128,256,512}`, `b ∈ {2,3,4,6,8}`, 10,000 pairs × 5 seeds
  per cell (50,000 pooled per cell; 1M rows total).
- Seed rule (logged per row + manifest): `cell_index` over the grid;
  `x_seed=10000+2*cell_index`, `y_seed=+1`, `qseed=5000+cell_index`.
- Matched total bits: `MSE(d,b)` vs `Prod(d,b)=(b-1)`-bit MSE + 1-bit QJL;
  same `qseed` ⇒ same rotation family, paired comparison valid.
- Asymmetric evaluation: only `x` quantized, `y` exact;
  `err = <y,xhat> - <y,x>`.
- Code: `turboquant/mse.py:18`, `turboquant/prod.py:15`,
  `turboquant/utils.py:36`.

## Statistics

- H1/H2: mean ± 95% bootstrap CI (10,000 resamples, seed 12345);
  one-sample t-test vs 0 per cell/quantizer, Holm over 40 tests.
- H3: OLS `log(var) ~ log(d)` per (quantizer, bit-width); slope ± 95% CI
  (t, df=2), R².
- MSE vs Prod per cell: paired Wilcoxon signed-rank on absolute errors +
  paired Cliff's delta `P(|e_mse|>|e_prod|)-P(<)`.
- Power: `n = ((z_.975+z_.8)·σ/0.01)²` from observed σ per cell/quantizer.

## Results (all from `results/*.csv`, regenerable via `reproduce.sh`)

Verdicts: **H1 supported** (Prod unbiased — fail-to-reject, max |bias| 4.2e-4,
all Holm p ≥ 0.257); **H2 rejected** (MSE unbiased too on random pairs, max
|bias| 6.1e-5, all Holm p = 1.0); **H3 rejected as stated** (both scale ≈ 1/d);
MSE has strictly smaller absolute error in all 20 cells (Wilcoxon Holm p ≈ 0).
Details: `REPORT.md`.

### (a) Bias vs bit-width with 95% bootstrap CIs (n = 50,000/cell)

![Bias vs bit-width](figures/fig_a_bias_vs_bits.png)

Mean signed error (`est − true`); Prod table below, MSE beneath it.
Full CIs + t/Holm p-values: `results/summary.csv`.

| d | b=2 | b=3 | b=4 | b=6 | b=8 |
|---|---|---|---|---|---|
| **Prod** 64 | −4.21e-4 | +3.54e-4 | −1.46e-4 | −2.87e-5 | −2.16e-6 |
| **Prod** 128 | −3.47e-4 | +1.01e-4 | −4.92e-5 | −8.29e-6 | +9.14e-6 |
| **Prod** 256 | +1.24e-4 | +2.02e-5 | −1.77e-4 † | +1.62e-5 | +1.93e-6 |
| **Prod** 512 | +2.31e-4 | +1.37e-4 | −1.16e-5 | −6.24e-6 | −2.94e-6 |
| **MSE** 64 | −6.03e-5 | −3.46e-6 | +3.94e-5 | +3.69e-6 | −7.36e-6 |
| **MSE** 128 | +1.39e-5 | +4.60e-5 | +2.58e-5 | −2.34e-5 | −6.16e-7 |
| **MSE** 256 | −1.55e-5 | −4.18e-6 | −2.12e-5 | +1.61e-6 | +3.56e-6 |
| **MSE** 512 | −1.14e-5 | +5.30e-5 | −2.41e-5 | +3.63e-6 | −2.21e-6 |

† only cell whose CI excludes 0 (`[−3.1e-4, −4.8e-5]`, raw p = 0.0064) —
not significant after Holm (p = 0.257). All other 39/40 CIs cover 0.

### (b) Error variance vs dimension, log-log, with OLS slopes

![Variance vs dimension](figures/fig_b_var_vs_dim.png)

`log(var) ~ log(d)` per (quantizer, b), 4 points each (`results/slopes.csv`).
Prod variance is 3.9–5.9× MSE's in every cell (ratio table, Prod/MSE):

| d | b=2 | b=3 | b=4 | b=6 | b=8 |
|---|---|---|---|---|---|
| MSE slope | −0.99 [−1.02,−0.95] | −0.98 [−1.00,−0.97] | −0.97 [−1.00,−0.95] | −0.97 [−1.01,−0.93] | −0.94 [−0.97,−0.91] |
| Prod slope | −1.00 [−1.03,−0.98] | −0.99 [−0.99,−0.98] | −0.99 [−1.00,−0.97] | −0.98 [−0.99,−0.97] | −0.95 [−0.99,−0.91] |
| Var ratio | 5.03/4.89/4.87/4.81 (d=64/128/256/512, b=2) · 5.42/5.36/5.38/5.40 (b=3) · 5.86/5.67/5.73/5.70 (b=4) · 4.89/4.74/4.77/4.76 (b=6) · 3.98/3.96/3.95/3.91 (b=8) |

All slopes p < 1.1e-4, R² ≥ 0.9997. Both decay ≈ 1/d; the quantizers differ in
level, not rate.

### (c) Error distributions, representative cell (d=256, b=3, n=50,000)

![Error histograms](figures/fig_c_histograms.png)

Both centered at 0 (means −0.0000 / +0.0000), Prod visibly wider
(var 1.34e-4 vs 7.19e-4) — unbiasedness with a variance price.

### Head-to-head: paired Wilcoxon on |error| (`results/paired.csv`)

All 20 cells p ≈ 0 (Holm p ≈ 0), always favoring MSE. Paired Cliff's δ
(negative = MSE's |error| smaller more often):

| d | b=2 | b=3 | b=4 | b=6 | b=8 |
|---|---|---|---|---|---|
| 64 | −0.464 | −0.487 | −0.503 | −0.457 | −0.409 |
| 128 | −0.453 | −0.474 | −0.492 | −0.456 | −0.418 |
| 256 | −0.463 | −0.475 | −0.499 | −0.448 | −0.413 |
| 512 | −0.457 | −0.479 | −0.497 | −0.453 | −0.413 |

Median `|e_mse| − |e_prod|` is negative in every cell (e.g. −3.2e-2 at d=64/b=2,
−9.4e-3 at d=256/b=3, −3.0e-4 at d=512/b=8).

### Power analysis (`summary.csv`, `n_for_bias_0.01`)

Samples needed to detect bias 0.01 (α = 0.05, 80% power): <1 (b=8) to 700
(d=64/b=2 Prod). Representative: d=256/b=3 → 10 (MSE) / 56 (Prod).
With n = 50,000/cell the null bias findings are informative: CIs rule out
|bias| ≥ 0.001 in 37/40 groups.

## Implementation deviations from the paper (flagged)

1. `norms` (MSE) and residual norms `gamma` (Prod, `prod.py:37`) are stored
   unquantized (float) and excluded from the bit budget; `b` counts direction
   bits only. For unit vectors `norms≈1` so the effect is small, but `gamma`
   is a real per-vector side channel for Prod.
2. Default codebook density is Gaussian `N(0,1/d)` (`codebook.py`), an
   approximation of the exact Beta coordinate distribution of `S^{d-1}`;
   Beta supported but not used here (logged in manifest).
3. `S` is a dense Gaussian `d×d` matrix, not a fast structured sketch.
4. Unbiasedness in the paper is over quantizer randomness for fixed `(x,y)`;
   we test pooled signed error over random pairs with one quantizer draw per
   rep — a joint expectation, strictly weaker.
