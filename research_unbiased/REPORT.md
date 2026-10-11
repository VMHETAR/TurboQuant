# Does the Prod quantizer give unbiased inner-product estimates at low bit-widths?

*Final-year research study built on the TurboQuant implementation in this repo
(`turboquant/`). Every number below traces to `research_unbiased/results/raw_errors.csv`
(1M rows: 20 cells × 5 seeds × 10,000 pairs) via `results/summary.csv`,
`results/paired.csv`, `results/slopes.csv` (`stats.json` mirrors them).
Reproduce: `bash research_unbiased/reproduce.sh`.*

## Abstract

We tested three hypotheses about TurboQuant's Prod vs MSE quantizers on synthetic
unit-vector pairs (`d ∈ {64,128,256,512}`, `b ∈ {2,3,4,6,8}`, 50,000 pooled pairs/cell,
matched total bits, asymmetric evaluation with `y` exact). **H1 (Prod unbiased) is
supported** in the fail-to-reject sense: no cell rejects zero mean signed error after
Holm correction (all Holm `p = 1.0` except one cell at `0.257`; max |bias| `4.2e-4`).
**H2 (MSE biased) is rejected**: MSE is equally unbiased on random pairs
(max |bias| `6.0e-5`, all Holm `p = 1.0`) — the MSE shrinkage bias only exists for
coherent queries (`y = x`), which this random-`y` design cannot see. **H3 is rejected
as stated**: both quantizers' error variances scale as `≈ 1/d` (all slopes in
`[−1.03, −0.91]`, `R² ≥ 0.9997`), so Prod's decrease is theory-consistent but MSE
behaves identically. Head-to-head, MSE has strictly smaller absolute error in every
cell (Wilcoxon Holm `p ≈ 0`, Cliff's δ `−0.41…−0.50`, Prod variance 3.9–5.9× MSE):
at matched bits, Prod pays 4–6× variance for an unbiasedness correction that random
queries do not need.

## 1. Hypotheses (formal)

- **H1 (Prod unbiased):** per cell `(d,b)`, `E[est_prod − true] = 0`. One-sample
  t-test vs 0 on pooled signed errors (`n = 50,000`/cell), Holm over 40 tests;
  95% bootstrap CI (10,000 resamples, seed 12345).
- **H2 (MSE biased, persistent):** `E[est_mse − true] ≠ 0` and `|bias|` does not
  → 0 over `b ∈ {2,3,4,6,8}`. Same tests.
- **H3 (variance scaling):** `log Var(err) = a + s·log d` per (quantizer, `b`);
  Prod `s < 0` (theory-consistent decrease), MSE `s ≈ 0`.

## 2. Method

**Data.** `x, y ~ N(0,I_d)` normalized to `S^{d-1}`, independent pairs.
Seed rule (per-row + `manifest.json`): `x_seed = 10000+2·cell_index`,
`y_seed = +1`, `qseed = 5000+cell_index`. **Matched bits:** `MSE(d,b)` vs
`Prod(d,b) = (b−1)`-bit MSE + 1-bit QJL, same `qseed` ⇒ same rotation family
(paired design). Asymmetric: only `x` quantized. Interfaces:
`turboquant/mse.py:18`, `turboquant/prod.py:15`, vectors `turboquant/utils.py:36`,
codebook `turboquant/codebook.py:81` (Gaussian density default).
**Stats.** Bootstrap mean CIs; t-tests + Holm (`m = 40`); OLS slopes per
(quantizer,`b`) with t-CIs (`df = 2`); paired Wilcoxon on `|err|` + paired
Cliff's δ `= P(|e_mse|>|e_prod|) − P(<)`; power
`n = ((z_.975 + z_.8)·σ/0.01)²`, `z_.975 = 1.96`, `z_.8 = 0.84`.

## 3. Results

### H1: Prod bias (Table 1, Fig. a)

Mean signed error with 95% bootstrap CI, `n = 50,000`/cell (`summary.csv`):

| d | b=2 | b=3 | b=4 | b=6 | b=8 |
|---|---|---|---|---|---|
| 64 | −4.2e-4 [−1.25e-3, +4.1e-4] | +3.5e-4 [−1.1e-4, +8.1e-4] | −1.5e-4 [−4.0e-4, +1.1e-4] | −2.9e-5 [−9.6e-5, +3.9e-5] | −2.2e-6 [−2.5e-5, +2.1e-5] |
| 128 | −3.5e-4 [−9.3e-4, +2.4e-4] | +1.0e-4 [−2.3e-4, +4.4e-4] | −4.9e-5 [−2.3e-4, +1.3e-4] | −8.3e-6 [−5.7e-5, +3.9e-5] | +9.1e-6 [−7.9e-6, +2.6e-5] |
| 256 | +1.2e-4 [−2.9e-4, +5.4e-4] | +2.4e-5 [−2.1e-4, +2.6e-4] | −1.8e-4 [−3.1e-4, −4.8e-5]† | +1.6e-5 [−1.6e-5, +4.8e-5] | +1.9e-6 [−9.7e-6, +1.4e-5] |
| 512 | +2.3e-4 [−6.2e-5, +5.2e-4] | +1.4e-4 [−3.4e-5, +3.0e-4] | −1.2e-5 [−1.0e-4, +7.9e-5] | −6.2e-6 [−3.3e-5, +2.0e-5] | −2.9e-6 [−1.2e-5, +6.3e-6] |

† single cell whose CI excludes 0; raw `p = 0.0064` but Holm `p = 0.257` ⇒ not
significant after correction. All other Holm `p = 1.0`. Max Prod |bias| `4.2e-4`
(d=64, b=2). CIs shrink with `b` (width `≈ 1.7e-3` at b=2 → `≈ 4e-5` at b=8).

### H2: MSE bias (Table 1 continued, Fig. a)

MSE means are *smaller* than Prod's everywhere: max |bias| `6.0e-5` (d=64, b=2);
all 20 CIs cover 0 (e.g. d=256 b=3: `−3e-6 [−1.1e-4, +1.0e-4]`); all Holm `p = 1.0`
(one raw `p = 0.039`, d=128 b=6, also `1.0` after Holm). There is no bias to
persist across bit-widths. **Why:** with independent random `y`, quantization noise
`x̂ − x` is approximately mean-orthogonal to `y`, so `E[<y, x̂−x>] ≈ 0` for *any*
symmetric quantizer. The known MSE shrinkage (`E[<x,x̂>] < ‖x‖²`) appears only for
coherent queries (`y = x`; cf. repo `experiments/exp2_innerproduct.py`, self-IP
panel). This design cannot detect it — H2 as stated is rejected by construction,
not by tuning.

### H3: variance scaling (Table 2, Fig. b)

| b | MSE slope [95% CI] | R² | Prod slope [95% CI] | R² |
|---|---|---|---|---|
| 2 | −0.99 [−1.02, −0.95] | 0.9999 | −1.00 [−1.03, −0.98] | 0.9999 |
| 3 | −0.98 [−1.00, −0.97] | 1.0000 | −0.99 [−0.99, −0.98] | 1.0000 |
| 4 | −0.97 [−1.00, −0.95] | 0.9999 | −0.99 [−1.00, −0.97] | 1.0000 |
| 6 | −0.97 [−1.01, −0.93] | 0.9998 | −0.98 [−0.99, −0.97] | 1.0000 |
| 8 | −0.94 [−0.97, −0.91] | 0.9999 | −0.95 [−0.99, −0.91] | 0.9998 |

All slopes `p < 1.1e-4` vs 0. Both quantizers scale as `Var ≈ C(b)/d` — expected,
since the estimand scale itself is `Var(<y,x>) = 1/d`. Prod's decrease is
theory-consistent, but the "MSE does not" clause fails: MSE is indistinguishable
in rate. Level differs: Prod variance is 3.9–5.9× MSE's in every cell (e.g. d=256
b=3: `1.34e-4` vs `7.19e-4`; d=64 b=2: `1.78e-3` vs `8.92e-3`).

### Head-to-head absolute error (Table 3, Fig. c)

Wilcoxon signed-rank on paired `|err|`, `n = 50,000`/cell: **all 20 cells
`p ≈ 0` (Holm `p ≈ 0`) in favor of smaller MSE error.** Paired Cliff's δ ranges
`−0.41` (b=8) to `−0.50` (b=4); median `|e_mse| − |e_prod|` is negative in every
cell (e.g. d=256 b=3: `−9.4e-3`; d=64 b=2: `−3.2e-2`; d=512 b=8: `−3.0e-4`).
Mean `|err|` likewise (d=256 b=3: MSE `9.2e-3` vs Prod `2.1e-2`). Fig. c
(d=256, b=3, `n = 50,000`) shows both distributions centered at 0 (means
`−0.0000`/`+0.0000`) with Prod visibly wider — unbiasedness with a variance price.
**Interpretation:** at matched total bits the QJL bit is bought by coarsening the
MSE stage a full bit, and the residual correction adds noise; for random queries
where MSE is already unbiased, that trade is pure loss.

### Power analysis (`summary.csv`, `n_for_bias_0.01`)

With `n = 50,000`/cell the study is overpowered for `δ = 0.01`: required `n`
ranges from `< 1` (b=8, σ `≈ 1e-3`) to `700` (d=64 b=2 Prod, σ `≈ 0.094`).
Representative: d=256 b=3 needs `n = 10` (MSE) / `56` (Prod); d=64 b=2 needs
`139`/`700`. Hence the null bias results are informative: CIs rule out
`|bias| ≥ 0.001` in 37/40 groups (all b ≥ 3 cells).

## 4. Verdicts

- **H1 — SUPPORTED (fail-to-reject).** No Prod cell differs from zero after Holm;
  19/20 CIs cover 0; biases are `≤ 4.2e-4`. Caveat: this bounds bias below
  `~1e-3`, it does not prove exact unbiasedness; and the test is joint over
  random pairs, weaker than the paper's per-`(x,y)` claim.
- **H2 — REJECTED.** MSE shows zero bias on random pairs (max `6.0e-5`),
  so nothing persists with bit-width. Implication: MSE's known shrinkage bias is
  query-dependent (coherent/adversarial queries); Prod's unbiasedness guarantee
  only buys robustness where MSE is actually biased. A follow-up must include a
  `y = x` arm.
- **H3 — REJECTED as stated.** Prod's `≈ −1` slope is theory-consistent, but MSE
  matches it (`−0.94…−0.99`, all `R² ≥ 0.9997`), so error variance decays with
  dimension for both. The real dimension finding is the *level*: Prod/MSE variance
  ratio stays 4–6× across all `d`.

## 5. Limitations

- Synthetic isotropic Gaussian unit vectors only; no real embedding distributions
  (anisotropy, outliers, heavy tails).
- Bit-widths `{2,3,4,6,8}` only; Prod at `b = 2` rests on a 1-bit MSE base.
- H3 fits use 4 dimension points (`df = 2`) ⇒ wide slope CIs; descriptive.
- Joint-expectation unbiasedness test, not conditional per-`(x,y)` over quantizer
  randomness (paper's claim); one quantizer draw per rep.
- Random-`y` pairs are near-orthogonal; no coherent/adversarial-query arm.
- `norms` (MSE) and residual norms `γ` (Prod, `prod.py:37`) stored unquantized,
  outside the bit budget; Gaussian (not exact Beta) codebook; dense `S`.

## 6. Implementation deviations from the paper

1. `γ = ‖r‖` (`prod.py:37–44`) and per-vector `norms` (`mse.py:29`) are stored as
   unquantized floats — a real per-vector side channel for Prod, excluded from `b`.
2. Default codebook density Gaussian `N(0,1/d)` (`codebook.py:22`) approximates the
   exact Beta coordinate law (`codebook.py:27`); Beta supported, not used (manifest).
3. `S` is dense Gaussian `d×d` (`prod.py:25`), not a fast structured sketch.
4. Scale `√(π/2)/d` (`prod.py:42,75`) taken as matching the paper's QJL inverse.

## 7. Reproducibility

`bash research_unbiased/reproduce.sh` reruns `run_experiments.py` → `analyze.py`
(CPU-only, ~15 min). Pinned config, seeds, versions: `config.yaml`,
`results/manifest.json`. Analysis stack: torch 2.14.1+cpu, numpy 2.5.3,
scipy 1.18.1, matplotlib 3.11.2, pandas 3.0.6, pyyaml 6.0.3.
