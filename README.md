# TurboQuant — Unbiased Inner-Product Estimation Study (Prod vs MSE)

Final-year research project built on the TurboQuant implementation in `turboquant/`
(MSE + Prod quantizers, paper: arXiv:2504.19874).

**Research question.** Does the Prod quantizer give an unbiased estimate of inner
products at low bit-widths, and does its estimation error differ significantly from
the MSE quantizer's error as dimension grows?

**Verdicts:** H1 (Prod unbiased) **supported** · H2 (MSE biased) **rejected** ·
H3 (only Prod variance decays) **rejected as stated** — both scale ≈ 1/d, while MSE
has strictly smaller absolute error in all 20 cells. Details: [`REPORT.md`](research_unbiased/REPORT.md).

## Results

Grid: `d ∈ {64, 128, 256, 512}` × `b ∈ {2, 3, 4, 6, 8}`, 10,000 pairs × 5 seeds per
cell (50,000 pooled; 1M rows), matched total bits, `y` kept exact.
Every number below traces to [`raw_errors.csv`](research_unbiased/results/raw_errors.csv)
via [`summary.csv`](research_unbiased/results/summary.csv),
[`paired.csv`](research_unbiased/results/paired.csv),
[`slopes.csv`](research_unbiased/results/slopes.csv).

### (a) Bias vs bit-width, 95% bootstrap CIs (n = 50,000/cell)

![Bias vs bit-width](research_unbiased/figures/fig_a_bias_vs_bits.png)

Mean signed error per cell (Prod rows, then MSE rows):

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

† only cell whose CI excludes 0 (raw p = 0.0064) — not significant after Holm
correction (p = 0.257). All other 39/40 CIs cover 0; all t-tests vs 0 non-significant
after Holm (m = 40).

### (b) Error variance vs dimension, log-log, with OLS slopes

![Variance vs dimension](research_unbiased/figures/fig_b_var_vs_dim.png)

| b | MSE slope [95% CI] | Prod slope [95% CI] |
|---|---|---|
| 2 | −0.99 [−1.02, −0.95] | −1.00 [−1.03, −0.98] |
| 3 | −0.98 [−1.00, −0.97] | −0.99 [−0.99, −0.98] |
| 4 | −0.97 [−1.00, −0.95] | −0.99 [−1.00, −0.97] |
| 6 | −0.97 [−1.01, −0.93] | −0.98 [−0.99, −0.97] |
| 8 | −0.94 [−0.97, −0.91] | −0.95 [−0.99, −0.91] |

All slopes p < 1.1e-4, R² ≥ 0.9997. Both decay ≈ 1/d — the quantizers differ in
**level**, not rate: Prod variance is 3.9–5.9× MSE's in every cell.

### (c) Error distributions, representative cell (d=256, b=3, n=50,000)

![Error histograms](research_unbiased/figures/fig_c_histograms.png)

Both centered at 0 (means −0.0000 / +0.0000); Prod visibly wider (var 1.34e-4 vs
7.19e-4) — unbiasedness with a variance price.

### Head-to-head: paired Wilcoxon on |error| — Cliff's δ (negative favors MSE)

| d | b=2 | b=3 | b=4 | b=6 | b=8 |
|---|---|---|---|---|---|
| 64 | −0.464 | −0.487 | −0.503 | −0.457 | −0.409 |
| 128 | −0.453 | −0.474 | −0.492 | −0.456 | −0.418 |
| 256 | −0.463 | −0.475 | −0.499 | −0.448 | −0.413 |
| 512 | −0.457 | −0.479 | −0.497 | −0.453 | −0.413 |

All 20 cells p ≈ 0 (Holm p ≈ 0). Power analysis: detecting bias 0.01 needs n from
<1 (b=8) to 700 (d=64/b=2 Prod) — with n = 50,000/cell the null bias findings are
informative, ruling out |bias| ≥ 0.001 in 37/40 groups.

## Reproduce everything with one command

```bash
bash research_unbiased/reproduce.sh
```

CPU-only, ~15 min, no network. Runs `run_experiments.py` (writes 1M-row
`results/raw_errors.csv` + `manifest.json` with seeds/versions) then `analyze.py`
(regenerates `summary/paired/slopes.csv`, `stats.json`, all figures).
Requires: torch, numpy, scipy, matplotlib, pandas, pyyaml
(pinned versions in [`manifest.json`](research_unbiased/results/manifest.json)).

## Layout

```
turboquant/            MSE + Prod quantizers, Lloyd-Max codebooks, rotations
research_unbiased/
  config.yaml          pinned grid, seeds, seed-derivation rule, stats settings
  run_experiments.py   experiment runner (streams per-pair raw CSV)
  analyze.py           bootstrap CIs, t-tests+Holm, OLS slopes, Wilcoxon/Cliff, power
  reproduce.sh         one-command full reproduction
  README.md            study guide (design, statistics, full result tables)
  REPORT.md            3–5 page write-up: hypotheses, results, verdicts, limitations
  results/             raw_errors.csv, manifest.json, summary/paired/slopes.csv
  figures/             fig_a/b/c (PNG + PDF)
experiments/           prior exp1–exp7 scripts (distortion, baselines, KV-cache, …)
tests/                 pytest suite (codebooks, unbiasedness, np-vs-torch agreement)
```

Study interfaces: `turboquant/mse.py:18`, `turboquant/prod.py:15`,
`turboquant/utils.py:36`. Known deviations from the paper (unquantized
`norms`/`γ` side channel, Gaussian codebook default, dense `S`, joint-expectation
test) are flagged in [`REPORT.md`](research_unbiased/REPORT.md) §5–6 and
[`research_unbiased/README.md`](research_unbiased/README.md).
