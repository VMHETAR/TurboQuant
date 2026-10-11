# TurboQuant Reproduction Plan

## 0. Findings on the current repository

The repo on disk does **not** match the description in the task message:

- Actual layout: `FNN/Algorithm.py` (TurboQuantMSE), `FNN/experiment.py` (FNN training
  script that runs at import time), `Experiment Notebook/` (Algorithm.py + two notebooks,
  one containing TurboQuantPROD). No `OptimizedMSE.py`, no `prod.py`, no README, no tests,
  no `experiments/`.
- The code is already **PyTorch**, not NumPy.
- The "codebook" is `torch.linspace(-1, 1, 2**b)` — it is **not a Lloyd-Max codebook at
  all**, and there is no Gaussian/Beta density in use. So the "dead centroid" bug from the
  feedback maps to: we need a *real* Lloyd-Max solver whose initialization must be fixed
  (quantile init, empty-cluster handling, no-dead-centroid test).
- `TurboQuantPROD` (in the notebook) already uses a (b−1)-bit MSE stage + 1-bit QJL with
  scale `sqrt(pi/2)/d`, matching the paper, but: no seeds, no batching, `S` is a dense
  d×d Gaussian matrix (fine, but kept as-is), `gamma` is not the outer norm, and the MSE
  input norm is not stored (needed for arbitrary-norm vectors).
- Metrics in the existing code: per-coordinate mean squared error; the paper defines
  `D_mse = E||x - x_hat||^2` (total squared error) and
  `D_prod = E[ ( <y,x> - <y,x_hat> )^2 ]` plus unbiasedness `E[<y,x_hat>] = <y,x>`.

Metric definitions verified from the paper (arXiv:2504.19874v1), quoted in REPORT.md.

## 1. What I will build

New package (alongside the original files, which stay untouched and committed in git):

```
turboquant/
  codebook.py   # Lloyd-Max solver: quantile init, empty-cluster handling,
                # density="gaussian"|"beta", exact Beta density f(x) ~ (1-x^2)^((d-3)/2)
  rotations.py  # dense QR rotation (seeded); optional structured Hadamard
  mse.py        # TurboQuantMSETorch (batched, stores norms) + TurboQuantMSENumPy reference
  prod.py       # TurboQuantProdTorch + NumPy reference; importing does NOT run experiments
  baselines.py  # no-rotation Lloyd-Max, uniform scalar quantization, PQ (via sklearn or easy PQ)
  utils.py      # seeds, device, random unit vectors, metric helpers
experiments/    # exp1..exp7 scripts, each regenerates its figure + CSV/JSON
tests/          # pytest: codebook sanity, no dead centroids, unbiasedness, shapes, np-vs-torch agreement
results/        # figures (PNG+PDF) + raw CSV/JSON
report/REPORT.md
README.md, requirements.txt, Makefile (`make reproduce`)
```

## 2. Stage order

1. `git init` + commit original (done). Preserve `FNN/` and `Experiment Notebook/`.
2. Package skeleton + Lloyd-Max with quantile init; tests (no dead centroids, codebook
   sortedness, cost decreases vs linspace init, Gaussian vs Beta densities integrate to 1).
3. MSE quantizer (torch + numpy) + batching + norm storage; prod quantizer; numpy-vs-torch
   agreement test; refactor so `prod.py` import has no side effects; seed everything.
4. exp1 distortion vs bits with paper bounds; exp2 inner-product error/bias (MSE vs Prod at
   matched total bits); exp3 baselines; exp4 dimension sweep d={16,32,64,128,768,1536},
   Gaussian vs Beta codebooks.
5. exp5 NN recall (GloVe or similar, programmatic); exp6 KV-cache quantization on a small
   open LLM if the environment allows (otherwise documented reduced version); exp7
   structured Hadamard vs dense QR.
6. Figures/tables from `experiments/`, README with methodology/results/discrepancies,
   report/REPORT.md, full test run, `make reproduce`.

## 3. Honesty rules I will follow

- No fabricated numbers; every number in README/report comes from a script in experiments/.
- Paper results, theoretical bounds, and our measured results are always labeled.
- Where our results disagree with the paper, we report both and investigate, not tune.
- If exp6 cannot run in this environment, I will scale it down and say so explicitly.
