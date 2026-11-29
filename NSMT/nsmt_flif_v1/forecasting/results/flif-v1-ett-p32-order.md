# Test-time order / memory evaluation at patch 32 (stored ETT models, no training)

See the docstring of order_eval_p32.py. R = 5 repeats (generator seed 1000 + r); a random token order per row. Run shas: 146d0a22d, 8f5e555be, ebcf18399. r = changed test MSE / normal test MSE - 1 (%), mean of the R repeats per run (memoff: deterministic).

- body: tokens shuffled for both paths, the hippocampus output put back before the head (does the body rely on the order?)
- neo: only the Neocortex reads the tokens in the random order (pop LIF models)
- memoff: the Neocortex runs every token alone, no state crosses tokens (pop LIF models)
- all: as body, not put back (the flat head also reads the tokens at the wrong positions)

Pre-registered reading: "relies" = mean r >= +0.5 % and r > 0 in >= 10 of 12 runs, else "barely relies". Reliance is not gain.

| model | tokens | normal MSE (mean of 12) | body r % (min .. max) | runs r > 0 | order reading | neo r % | memoff r % (min .. max) | runs r > 0 | memory reading | all r % |
|---|---|---|---|---|---|---|---|---|---|---|
| tuned pop LIF (나), patch 32 | 6 | 0.3204 | -0.07 (-1.44 .. +1.50) | 5/12 | barely relies | -0.07 | +0.10 (-1.17 .. +2.17) | 6/12 | barely relies | +22.7 |
| pop LIF (나), patch 8 | 24 | 0.3230 | +1.67 (-0.55 .. +4.30) | 11/12 | relies | +1.67 | +2.34 (-0.16 .. +5.22) | 11/12 | relies | +21.4 |
| pop LIF (나)+aux, patch 32 | 6 | 0.3204 | -0.35 (-2.25 .. +0.63) | 7/12 | barely relies | -0.35 | -0.31 (-2.33 .. +0.72) | 8/12 | barely relies | +23.1 |
| Spikformer(DE), patch 32 | 6 | 0.3197 | +0.00 (+0.00 .. +0.00) | 0/12 | — (check: 0) | — | — | — | — | +23.0 |
| pop LIF (나) memoryless Neocortex, patch 32 | 6 | 0.3193 | +0.00 (+0.00 .. +0.00) | 0/12 | — (check: 0) | — | — | — | — | +23.1 |

### body r % per cell (mean of 3 seeds; seeds 42 / 7 / 2026 in brackets)

| model | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 |
|---|---|---|---|---|
| tuned pop LIF (나), patch 32 | -1.27 (-0.97 / -1.44 / -1.39) | -0.27 (-0.15 / -0.34 / -0.33) | +1.08 (+1.50 / +0.73 / +1.01) | +0.18 (-0.01 / +0.40 / +0.16) |
| pop LIF (나), patch 8 | +0.64 (-0.55 / +2.25 / +0.23) | +1.65 (+0.69 / +2.99 / +1.26) | +3.53 (+3.68 / +2.62 / +4.30) | +0.87 (+0.66 / +1.68 / +0.26) |
| pop LIF (나)+aux, patch 32 | -1.76 (-2.25 / -1.60 / -1.42) | -0.19 (+0.01 / -0.48 / -0.09) | +0.47 (+0.38 / +0.39 / +0.63) | +0.09 (+0.11 / +0.07 / +0.08) |
| Spikformer(DE), patch 32 | +0.00 (+0.00 / +0.00 / +0.00) | +0.00 (+0.00 / +0.00 / +0.00) | +0.00 (+0.00 / +0.00 / +0.00) | +0.00 (+0.00 / +0.00 / +0.00) |
| pop LIF (나) memoryless Neocortex, patch 32 | +0.00 (+0.00 / +0.00 / +0.00) | +0.00 (+0.00 / +0.00 / +0.00) | +0.00 (+0.00 / +0.00 / +0.00) | +0.00 (+0.00 / +0.00 / +0.00) |

### memoff r % per cell (mean of 3 seeds; seeds 42 / 7 / 2026 in brackets)

| model | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 |
|---|---|---|---|---|
| tuned pop LIF (나), patch 32 | -1.10 (-1.10 / -1.04 / -1.17) | -0.26 (-0.00 / -0.29 / -0.48) | +1.50 (+2.17 / +0.95 / +1.38) | +0.26 (+0.04 / +0.49 / +0.24) |
| pop LIF (나), patch 8 | +1.92 (-0.16 / +5.22 / +0.69) | +2.09 (+0.84 / +3.87 / +1.56) | +4.33 (+4.37 / +3.44 / +5.17) | +1.04 (+0.76 / +1.75 / +0.60) |
| pop LIF (나)+aux, patch 32 | -1.83 (-2.33 / -1.77 / -1.39) | -0.13 (+0.02 / -0.56 / +0.16) | +0.56 (+0.47 / +0.49 / +0.72) | +0.14 (+0.18 / +0.11 / +0.15) |

run time per model: 12-216 s
