# qa15 (MIT-BIH): token end points x samples per token, Neocortex gaps with / without the position bias, 5 seeds (sha 6de61f99b)

Gates PASS: 7 rows, seed 42, each = its stored row in every field but time_s / sha / dir (rd_pop_lif_memd, rd_pop_lif_memd_nml, rd_pop_lif_memd_nshuf, rd_pop_lif_memd_nqu, rd_pop_lif_memd_ntrep, spkall_lif, rd_pop_lif_memd (val)). 93 new rows read; 93 run folders checked (config.pt, weight file).

## Part A, validation stage (validation macro-F1, seeds 42 / 7 / 2026)

| comparison | per seed (%p) | mean | verdict | energy | bar |
|---|---|---|---|---|---|
| A1 c8 (24 end points, 8 samples) - b11 | -1.88 / -2.44 / -2.76 | -2.36 | worse | 1.591x | below |
| A1 c16 (24, 16 samples) - b11 | -0.67 / -1.62 / -0.87 | -1.05 | worse | 1.732x | below |
| A1 c32 (24, 32 samples) - b11 | +0.90 / -0.55 / +0.51 | +0.29 | no clear difference | 2.164x | below |
| A1 p8 (46, 8 samples) - b11 (stored) | -2.69 / -2.93 / -1.54 | -2.39 | worse | 3.184x | below |
| A1 lp (46, 32 samples) - b11 (stored) | +0.91 / -0.03 / -0.04 | +0.28 | no clear difference | 4.254x | below |
| A2 24 end points: 32 - 8 samples | +2.78 / +1.89 / +3.27 | +2.65 | better | 1.360x | pass |
| A2 24 end points: 16 - 8 samples | +1.21 / +0.82 / +1.89 | +1.31 | better | 1.089x | pass |
| A2 24 end points: 32 - 16 samples | +1.57 / +1.07 / +1.38 | +1.34 | better | 1.249x | pass |
| A2 46 end points: 32 - 8 samples (stored) | +3.61 / +2.90 / +1.50 | +2.67 | better | 1.336x | pass |
| A3 8 samples: 46 - 24 end points (p8 - c8) | -0.82 / -0.49 / +1.22 | -0.03 | no clear difference | 2.002x | below |
| A3 32 samples: 46 - 24 end points (lp - c32) | +0.01 / +0.52 / -0.55 | -0.01 | no clear difference | 1.966x | below |
| A3 32 samples: 11 tokens - 24 end points (b11 - c32) | -0.90 / +0.55 / -0.51 | -0.29 | no clear difference | 0.462x | below |

| interaction | per seed (%p) | mean | verdict |
|---|---|---|---|
| A4 (lp - p8) - (c32 - c8) | +0.83 / +1.01 / -1.77 | +0.02 | no clear interaction |

label (more samples per token at the same end points; not a single-cause identification): samples per token (with the overlap that follows from it): at the same 24 end points 32 samples per token are clearly better than 8, and at 8 samples per token 46 end points are not clearly lower than 24; c8 - b11: worse (-2.36 %p)

samples-per-token steps: monotone (8 < 16 < 32 samples per token: both steps positive in the mean and in >= 2 of 3 seeds)

### A5 Neocortex gaps (validation macro-F1)

| cell, bias | gap | per seed (%p) | mean | verdict | energy | bar |
|---|---|---|---|---|---|---|
| 24 end points, 8 samples, bias off | model - memoryless | +2.91 / +1.25 / +1.70 | +1.95 | better | 1.164x | pass |
| 24 end points, 8 samples, bias off | model - Neocortex removed | +3.32 / +2.37 / +1.24 | +2.31 | better | 1.140x | pass |
| 24 end points, 8 samples, bias off | model - order-shuffled | +2.61 / +1.78 / +2.02 | +2.13 | better | 1.037x | pass |
| 24 end points, 8 samples, bias on | model - memoryless | +0.24 / +0.71 / +0.03 | +0.33 | no clear difference | 1.040x | pass |
| 24 end points, 8 samples, bias on | model - Neocortex removed | -0.42 / +0.65 / +0.69 | +0.31 | no clear difference | 1.038x | pass |
| 24 end points, 8 samples, bias on | model - order-shuffled | +1.95 / +1.32 / +0.36 | +1.21 | better | 1.014x | pass |
| 24 end points, 32 samples, bias off | model - memoryless | +0.52 / -0.01 / +1.25 | +0.59 | better | 1.055x | pass |
| 24 end points, 32 samples, bias off | model - Neocortex removed | +0.17 / -0.11 / +1.14 | +0.40 | no clear difference | 1.067x | pass |
| 24 end points, 32 samples, bias off | model - order-shuffled | +1.11 / +0.20 / +0.64 | +0.65 | better | 0.990x | pass |
| 24 end points, 32 samples, bias on | model - memoryless | +0.40 / +0.55 / +0.21 | +0.38 | no clear difference | 1.015x | pass |
| 24 end points, 32 samples, bias on | model - Neocortex removed | +0.51 / -0.18 / -0.27 | +0.02 | no clear difference | 1.030x | below |
| 24 end points, 32 samples, bias on | model - order-shuffled | +0.36 / -0.21 / -0.03 | +0.04 | no clear difference | 0.993x | below |
| 11 tokens (stored), bias off | model - memoryless | +0.62 / +0.75 / +0.06 | +0.48 | no clear difference | 1.053x | pass |
| 11 tokens (stored), bias off | model - Neocortex removed | +0.43 / +0.31 / -0.17 | +0.19 | no clear difference | 1.062x | pass |
| 46 end points, 32 samples (stored), bias off | model - memoryless | +1.08 / -0.10 / -0.34 | +0.21 | no clear difference | 1.046x | pass |
| 46 end points, 32 samples (stored), bias off | model - Neocortex removed | +0.67 / +1.37 / +0.18 | +0.74 | better | 1.075x | pass |

### A6 bias effect (bias on - bias off, validation macro-F1)

| cell | model | per seed (%p) | mean | verdict | energy | bar |
|---|---|---|---|---|---|---|
| c8 | model | +1.36 / +1.11 / +1.86 | +1.44 | better | 0.994x | pass |
| c8 | memoryless | +4.03 / +1.64 / +3.54 | +3.07 | better | 1.113x | pass |
| c8 | Neocortex removed | +5.11 / +2.82 / +2.41 | +3.45 | better | 1.091x | pass |
| c8 | order-shuffled | +2.02 / +1.56 / +3.51 | +2.37 | better | 1.017x | pass |
| c8 | Spikformer(DE) | +2.48 / +1.95 / +3.31 | +2.58 | better | 1.208x | pass |
| c32 | model | +0.17 / +0.61 / +0.07 | +0.28 | no clear difference | 1.000x | pass |
| c32 | memoryless | +0.30 / +0.05 / +1.12 | +0.49 | no clear difference | 1.039x | pass |
| c32 | Neocortex removed | -0.17 / +0.68 / +1.49 | +0.66 | better | 1.036x | pass |
| c32 | order-shuffled | +0.93 / +1.02 / +0.74 | +0.90 | better | 0.997x | pass |
| c32 | Spikformer(DE) | +0.78 / +1.26 / +1.00 | +1.02 | better | 1.045x | pass |

### A8 model - Spikformer(DE) on the same tokens (validation macro-F1)

| cell | comparison | per seed (%p) | mean | verdict | energy | bar |
|---|---|---|---|---|---|---|
| c8 | both without the bias | +1.89 / +1.48 / +1.49 | +1.62 | better | 1.050x | pass |
| c8 | both with the bias | +0.77 / +0.63 / +0.04 | +0.48 | no clear difference | 0.864x | pass |
| c8 | model without the bias - Spikformer(DE) with the bias | -0.59 / -0.47 / -1.82 | -0.96 | worse | 0.869x | below |
| c32 | both without the bias | +1.08 / +0.05 / +0.70 | +0.61 | better | 1.020x | pass |
| c32 | both with the bias | +0.47 / -0.60 / -0.23 | -0.12 | no clear difference | 0.976x | below |
| c32 | model without the bias - Spikformer(DE) with the bias | +0.29 / -1.21 / -0.30 | -0.41 | no clear difference | 0.975x | below |

### A9 cells with the bias on - the stored 11-token model without bias (validation macro-F1)

| cell | per seed (%p) | mean | verdict | energy | bar |
|---|---|---|---|---|---|
| c8 with the bias - b11 | -0.52 / -1.33 / -0.90 | -0.92 | worse | 1.581x | below |
| c32 with the bias - b11 | +1.07 / +0.06 / +0.58 | +0.57 | better | 2.164x | below |

direction label: weak: the memory gap with the bias on passes the adoption bar only (no clear difference) -> no structural claim from this stage; dual resolution stays a candidate that needs its own decisive control [m bar only +0.33, n bar only +0.31, s no clear difference +0.48 (kept), a worse -0.92 (not kept) %p; other gaps with the bias on: c8 ord shown, c32 mem bar only, c32 neo not shown, c32 ord not shown]

### A7 readings

- gaps with the bias on at c8: model - memoryless: bar only, model - Neocortex removed: bar only, model - order-shuffled: shown
- gaps with the bias on at c32: model - memoryless: bar only, model - Neocortex removed: not shown, model - order-shuffled: not shown

| interaction | per seed (%p) | mean | verdict |
|---|---|---|---|
| bias on: gap(c8) - gap(c32), model - memoryless | -0.16 / +0.16 / -0.18 | -0.06 | no clear interaction |
| bias on: gap(c8) - gap(c32), model - Neocortex removed | -0.93 / +0.83 / +0.96 | +0.29 | no clear interaction |
| bias on: gap(c8) - gap(c32), model - order-shuffled | +1.59 / +1.53 / +0.40 | +1.17 | gap larger at 8-sample tokens |
| bias off: gap(c8) - gap(c32), model - memoryless | +2.38 / +1.26 / +0.45 | +1.36 | gap larger at 8-sample tokens |
| bias off: gap(c8) - gap(c32), model - Neocortex removed | +3.16 / +2.48 / +0.09 | +1.91 | gap larger at 8-sample tokens |
| bias off: gap(c8) - gap(c32), model - order-shuffled | +1.49 / +1.58 / +1.38 | +1.49 | gap larger at 8-sample tokens |
| c8: gap(bias on) - gap(bias off), model - memoryless | -2.67 / -0.54 / -1.68 | -1.63 | gap smaller with the bias |
| c8: gap(bias on) - gap(bias off), model - Neocortex removed | -3.75 / -1.72 / -0.55 | -2.00 | gap smaller with the bias |
| c8: gap(bias on) - gap(bias off), model - order-shuffled | -0.66 / -0.46 / -1.66 | -0.93 | gap smaller with the bias |
| c32: gap(bias on) - gap(bias off), model - memoryless | -0.13 / +0.56 / -1.05 | -0.21 | no clear interaction |
| c32: gap(bias on) - gap(bias off), model - Neocortex removed | +0.34 / -0.07 / -1.41 | -0.38 | no clear interaction |
| c32: gap(bias on) - gap(bias off), model - order-shuffled | -0.75 / -0.41 / -0.67 | -0.61 | gap smaller with the bias |

### report only: the same comparisons on the test file (models trained on 80 % of the training file)

| comparison | per seed (%p) | mean | verdict | energy | bar |
|---|---|---|---|---|---|
| c8 - b11 | -2.52 / -3.46 / -2.96 | -2.98 | worse | 1.591x | below |
| c16 - b11 | -1.00 / -1.44 / -1.42 | -1.28 | worse | 1.732x | below |
| c32 - b11 | -0.21 / -0.31 / +0.29 | -0.08 | no clear difference | 2.164x | below |
| p8 - b11 | -1.62 / -1.88 / -2.08 | -1.86 | worse | 3.184x | below |
| lp - b11 | +0.46 / +0.06 / +0.33 | +0.29 | no clear difference | 4.254x | below |
| c32 - c8 | +2.30 / +3.14 / +3.24 | +2.90 | better | 1.360x | pass |
| c16 - c8 | +1.52 / +2.02 / +1.54 | +1.69 | better | 1.089x | pass |
| c32 - c16 | +0.79 / +1.12 / +1.71 | +1.20 | better | 1.249x | pass |
| lp - p8 | +2.09 / +1.95 / +2.42 | +2.15 | better | 1.336x | pass |
| c8, bias off: model - memoryless | +2.05 / +1.08 / +1.71 | +1.61 | better | 1.164x | pass |
| c8, bias off: model - Neocortex removed | +2.33 / +1.63 / +1.11 | +1.69 | better | 1.140x | pass |
| c8, bias off: model - order-shuffled | +1.81 / +0.96 / +1.27 | +1.35 | better | 1.037x | pass |
| c8, bias on: model - memoryless | +0.31 / -0.06 / +0.89 | +0.38 | no clear difference | 1.040x | pass |
| c8, bias on: model - Neocortex removed | +0.44 / -0.43 / +0.59 | +0.20 | no clear difference | 1.038x | pass |
| c8, bias on: model - order-shuffled | +0.68 / +1.03 / +0.78 | +0.83 | better | 1.014x | pass |
| c32, bias off: model - memoryless | +0.14 / +0.10 / +0.65 | +0.30 | no clear difference | 1.055x | pass |
| c32, bias off: model - Neocortex removed | -0.15 / +0.16 / +1.13 | +0.38 | no clear difference | 1.067x | pass |
| c32, bias off: model - order-shuffled | +0.50 / +0.30 / +0.76 | +0.52 | better | 0.990x | pass |
| c32, bias on: model - memoryless | -0.58 / -0.22 / +0.61 | -0.06 | no clear difference | 1.015x | below |
| c32, bias on: model - Neocortex removed | -0.71 / -0.07 / -0.04 | -0.27 | no clear difference | 1.030x | below |
| c32, bias on: model - order-shuffled | -0.83 / -0.23 / +0.36 | -0.23 | no clear difference | 0.993x | below |
| c8: model - Spikformer(DE), both without the bias | +0.96 / +0.42 / +0.68 | +0.69 | better | 1.050x | pass |
| c8: model - Spikformer(DE), both with the bias | +0.30 / -0.65 / -0.33 | -0.23 | no clear difference | 0.864x | below |
| c8: model - Spikformer(DE), model without the bias - Spikformer(DE) with the bias | -1.43 / -2.47 / -2.83 | -2.24 | worse | 0.869x | below |
| c32: model - Spikformer(DE), both without the bias | -0.09 / +0.34 / +0.32 | +0.19 | no clear difference | 1.020x | pass |
| c32: model - Spikformer(DE), both with the bias | -0.90 / -0.74 / +0.43 | -0.40 | no clear difference | 0.976x | below |
| c32: model - Spikformer(DE), model without the bias - Spikformer(DE) with the bias | -0.83 / -0.86 / +0.27 | -0.48 | no clear difference | 0.975x | below |

## Part B, stored protocol (test macro-F1, 11 tokens, seeds 42 / 7 / 2026 / 123 / 1024)

| gap | per seed (%p) | mean | verdict (5 seeds) | energy | bar | verdict (3 seeds) | mean of seeds 123 / 1024 |
|---|---|---|---|---|---|---|---|
| bias off: model - order-shuffled | +0.81 / +0.71 / +0.50 / -0.09 / +0.25 | +0.43 | no clear difference | 1.012x | pass | better (+0.67) | +0.08 |
| bias off: model - memoryless | +0.67 / +0.16 / +0.22 / +0.55 / -0.21 | +0.28 | no clear difference | 1.040x | pass | no clear difference (+0.35) | +0.17 |
| bias off: model - per-token repeat | +0.77 / +0.27 / +0.85 / +0.48 / +0.38 | +0.55 | better | 0.801x | pass | better (+0.63) | +0.43 |
| bias off: model - Neocortex removed | +0.92 / +0.46 / +0.64 / +1.02 / -0.35 | +0.54 | better | 1.051x | pass | better (+0.67) | +0.34 |
| bias off: model - Spikformer(DE) | +0.51 / +0.41 / +0.62 / +0.99 / +0.25 | +0.56 | better | 1.047x | pass | better (+0.51) | +0.62 |
| bias on: model - order-shuffled | -0.22 / -0.16 / -0.33 / -0.50 / +0.16 | -0.21 | no clear difference | 1.010x | below | no clear difference (-0.23) | -0.17 |
| bias on: model - memoryless | -0.31 / +0.02 / -0.18 / -0.40 / +0.19 | -0.14 | no clear difference | 1.032x | below | no clear difference (-0.16) | -0.11 |
| bias on: model - per-token repeat | +0.14 / +0.10 / -0.49 / -0.02 / -0.25 | -0.10 | no clear difference | 0.789x | below | no clear difference (-0.08) | -0.13 |
| bias on: model - Neocortex removed | -0.13 / +0.18 / +0.20 / -0.12 / -0.13 | -0.00 | no clear difference | 1.041x | below | no clear difference (+0.08) | -0.13 |
| bias on: model - Spikformer(DE) | -0.54 / -0.14 / -0.54 / -0.38 / -0.39 | -0.40 | no clear difference | 1.008x | below | no clear difference (-0.41) | -0.39 |

| bias effect (on - off) | per seed (%p) | mean | verdict (5 seeds) | energy | bar | verdict (3 seeds) | mean of seeds 123 / 1024 |
|---|---|---|---|---|---|---|---|
| model | -0.35 / +0.30 / -0.03 / -0.28 / +0.65 | +0.06 | no clear difference | 1.007x | below | no clear difference (-0.03) | +0.19 |
| order-shuffled | +0.68 / +1.16 / +0.80 / +0.13 / +0.74 | +0.70 | better | 1.009x | pass | better (+0.88) | +0.43 |
| memoryless | +0.64 / +0.44 / +0.37 / +0.68 / +0.25 | +0.48 | no clear difference | 1.015x | pass | no clear difference (+0.48) | +0.47 |
| per-token repeat | +0.28 / +0.46 / +1.32 / +0.23 / +1.28 | +0.71 | better | 1.022x | pass | better (+0.69) | +0.75 |
| Neocortex removed | +0.70 / +0.58 / +0.42 / +0.87 / +0.43 | +0.60 | better | 1.016x | pass | better (+0.57) | +0.65 |
| Spikformer(DE) | +0.70 / +0.85 / +1.14 / +1.10 / +1.29 | +1.01 | better | 1.046x | pass | better (+0.89) | +1.19 |

| interaction gap(bias on) - gap(bias off) | per seed (%p) | mean | verdict |
|---|---|---|---|
| model - order-shuffled | -1.03 / -0.86 / -0.83 / -0.40 / -0.08 | -0.64 | gap smaller with the bias |
| model - memoryless | -0.99 / -0.14 / -0.40 / -0.96 / +0.40 | -0.42 | no clear interaction |
| model - per-token repeat | -0.63 / -0.17 / -1.34 / -0.50 / -0.62 | -0.65 | gap smaller with the bias |
| model - Neocortex removed | -1.05 / -0.28 / -0.44 / -1.15 / +0.23 | -0.54 | gap smaller with the bias |
| model - Spikformer(DE) | -1.04 / -0.55 / -1.17 / -1.37 / -0.64 | -0.95 | gap smaller with the bias |

| report only | per seed (%p) | mean | verdict | energy | bar |
|---|---|---|---|---|---|
| model without bias - Spikformer(DE) with bias | -0.19 / -0.43 / -0.52 / -0.11 / -1.04 | -0.46 | no clear difference | 1.001x | below |
| memoryless with bias - model without bias | -0.03 / +0.27 / +0.15 / +0.13 / +0.46 | +0.20 | no clear difference | 0.976x | pass |
| Neocortex removed with bias - model without bias | -0.21 / +0.12 / -0.22 / -0.15 / +0.78 | +0.06 | no clear difference | 0.967x | below |

readings, bias on: model - order-shuffled: not shown, model - memoryless: not shown, model - per-token repeat: not shown, model - Neocortex removed: not shown, model - Spikformer(DE): not shown

readings, bias off: model - order-shuffled: bar only, model - memoryless: bar only, model - per-token repeat: shown, model - Neocortex removed: shown, model - Spikformer(DE): shown

3-seed vs 5-seed verdict: bias off model - order-shuffled: changed; bias off model - memoryless: same; bias off model - per-token repeat: same; bias off model - Neocortex removed: same; bias off model - Spikformer(DE): same; bias on model - order-shuffled: same; bias on model - memoryless: same; bias on model - per-token repeat: same; bias on model - Neocortex removed: same; bias on model - Spikformer(DE): same

## cells

| model | macro-F1 % per seed (validation for part A, test for part B) | energy uJ (mean) | Neocortex firing (mean) |
|---|---|---|---|
| F0 | 91.96 / 91.67 / 91.51 / 91.82 / 91.00 | 7.85 | 0.0852 |
| M0 | 91.28 / 91.51 / 91.29 / 91.27 / 91.20 | 7.55 | 0.0028 |
| S0 | 91.15 / 90.96 / 91.01 / 91.92 / 90.75 | 7.75 | 0.0229 |
| U0 | 91.04 / 91.22 / 90.87 / 90.80 / 91.35 | 7.47 | - |
| R0 | 91.19 / 91.40 / 90.66 / 91.34 / 90.62 | 9.81 | 0.0175 |
| D0 | 91.45 / 91.26 / 90.89 / 90.84 / 90.75 | 7.50 | - |
| F1 | 91.61 / 91.97 / 91.48 / 91.55 / 91.65 | 7.90 | 0.0590 |
| M1 | 91.92 / 91.94 / 91.66 / 91.95 / 91.46 | 7.66 | 0.0028 |
| U1 | 91.74 / 91.79 / 91.29 / 91.67 / 91.78 | 7.59 | - |
| D1 | 92.15 / 92.11 / 92.03 / 91.93 / 92.04 | 7.84 | - |
| S1 | 91.83 / 92.12 / 91.81 / 92.04 / 91.49 | 7.82 | 0.0206 |
| R1 | 91.47 / 91.87 / 91.97 / 91.57 / 91.90 | 10.02 | 0.0173 |
| A:b11 | 91.22 / 91.69 / 91.31 | 7.91 | 0.0736 |
| A:n11 | 90.60 / 90.95 / 91.25 | 7.51 | 0.0024 |
| A:u11 | 90.79 / 91.38 / 91.48 | 7.45 | - |
| A:p8 | 88.53 / 88.77 / 89.76 | 25.19 | 0.1231 |
| A:lp | 92.13 / 91.66 / 91.27 | 33.65 | 0.0947 |
| A:lpn | 91.05 / 91.77 / 91.61 | 32.17 | 0.0029 |
| A:lpu | 91.46 / 90.29 / 91.09 | 31.30 | - |
| A:c8F0 | 89.34 / 89.25 / 88.55 | 12.58 | 0.1115 |
| A:c8M0 | 86.44 / 88.00 / 86.84 | 10.81 | 0.0034 |
| A:c8U0 | 86.02 / 86.88 / 87.31 | 11.04 | - |
| A:c8S0 | 86.74 / 87.48 / 86.53 | 12.14 | 0.0347 |
| A:c8D0 | 87.45 / 87.78 / 87.05 | 11.99 | - |
| A:c32F0 | 92.12 / 91.15 / 91.82 | 17.11 | 0.0702 |
| A:c32M0 | 91.60 / 91.15 / 90.56 | 16.22 | 0.0035 |
| A:c32U0 | 91.95 / 91.26 / 90.67 | 16.04 | - |
| A:c32S0 | 91.01 / 90.95 / 91.18 | 17.29 | 0.0270 |
| A:c32D0 | 91.04 / 91.09 / 91.12 | 16.78 | - |
| A:c16F0 | 90.55 / 90.08 / 90.44 | 13.70 | 0.0866 |
| A:c8F1 | 90.70 / 90.36 / 90.41 | 12.51 | 0.0898 |
| A:c8M1 | 90.47 / 89.64 / 90.38 | 12.03 | 0.0037 |
| A:c8U1 | 91.12 / 89.71 / 89.72 | 12.04 | - |
| A:c8S1 | 88.76 / 89.04 / 90.04 | 12.34 | 0.0353 |
| A:c8D1 | 89.93 / 89.73 / 90.36 | 14.48 | - |
| A:c32F1 | 92.29 / 91.76 / 91.89 | 17.12 | 0.0595 |
| A:c32M1 | 91.90 / 91.21 / 91.68 | 16.86 | 0.0038 |
| A:c32U1 | 91.78 / 91.94 / 92.16 | 16.62 | - |
| A:c32S1 | 91.93 / 91.97 / 91.92 | 17.24 | 0.0281 |
| A:c32D1 | 91.83 / 92.36 / 92.12 | 17.54 | - |

## rounding boundaries

- none
