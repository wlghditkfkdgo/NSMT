# Test-time order / memory reliance of the (나) suite models at patch 32 (no training)

See order_eval_taum.py / order_eval_p32.py. R = 5; r = changed test MSE / normal - 1 (%). body: tokens shuffled for both paths, hippocampus output put back; memoff: Neocortex runs every token alone; all: as body, not put back.

| model | normal MSE (mean of 12) | body r % (min .. max) | runs r > 0 | order reading | memoff r % (min .. max) | runs r > 0 | memory reading | all r % |
|---|---|---|---|---|---|---|---|---|
| pop LIF (나), tau matched (taum) | 0.3202 | +0.10 (-3.07 .. +1.82) | 8/12 | barely relies | +0.13 (-3.06 .. +1.89) | 8/12 | barely relies | +22.7 |
| pop LIF (나), tau matched, memoryless Neocortex | 0.3192 | +0.00 (+0.00 .. +0.00) | 0/12 | — (check: 0) | — | — | — | +23.2 |
| LIF Neocortex, patch 32 | 0.3203 | +0.20 (-1.12 .. +1.25) | 9/12 | barely relies | +0.09 (-1.68 .. +1.36) | 8/12 | barely relies | +22.6 |
| f-LIF Neocortex, patch 32 | 0.3198 | +0.16 (-0.50 .. +0.67) | 10/12 | barely relies | +0.24 (-0.42 .. +0.62) | 11/12 | barely relies | +22.9 |

### body r % per cell (mean of 3 seeds; seeds 42 / 7 / 2026 in brackets)

| model | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 |
|---|---|---|---|---|
| pop LIF (나), tau matched (taum) | -1.72 (-1.20 / -3.07 / -0.88) | -0.04 (+0.22 / +0.18 / -0.53) | +1.56 (+1.61 / +1.26 / +1.82) | +0.58 (+0.88 / +0.53 / +0.33) |
| LIF Neocortex, patch 32 | -0.70 (-1.12 / -0.28 / -0.70) | +0.22 (+0.24 / +0.26 / +0.18) | +1.15 (+1.25 / +0.96 / +1.23) | +0.15 (+0.12 / +0.17 / +0.16) |
| f-LIF Neocortex, patch 32 | -0.21 (-0.30 / -0.50 / +0.16) | +0.35 (+0.33 / +0.04 / +0.67) | +0.47 (+0.57 / +0.51 / +0.32) | +0.04 (+0.02 / +0.07 / +0.04) |

### memoff r % per cell (mean of 3 seeds; seeds 42 / 7 / 2026 in brackets)

| model | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 |
|---|---|---|---|---|
| pop LIF (나), tau matched (taum) | -1.80 (-1.26 / -3.06 / -1.07) | -0.01 (+0.36 / +0.26 / -0.63) | +1.67 (+1.89 / +1.38 / +1.75) | +0.64 (+0.93 / +0.58 / +0.41) |
| LIF Neocortex, patch 32 | -1.20 (-1.68 / -0.69 / -1.22) | +0.06 (+0.16 / +0.13 / -0.10) | +1.27 (+1.36 / +1.10 / +1.33) | +0.24 (+0.26 / +0.23 / +0.24) |
| f-LIF Neocortex, patch 32 | +0.02 (+0.11 / -0.42 / +0.37) | +0.33 (+0.33 / +0.03 / +0.62) | +0.53 (+0.61 / +0.59 / +0.39) | +0.10 (+0.05 / +0.19 / +0.07) |
