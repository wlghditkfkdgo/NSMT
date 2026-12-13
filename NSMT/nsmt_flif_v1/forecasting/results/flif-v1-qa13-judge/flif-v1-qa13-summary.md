# qa13: items 1 (time constants), 3 (readouts), 5 (Neocortex x position bias), 6 (MIT-BIH tokens), 7 (idea B ablations)

gate PASS (2 runs, sha 6ea4f79c1): G1 34 fields, G2 39 fields

## item 1 — branch time constants 2 / 4 / 8 / 16 (tauh) and + learnable offsets (teps)

### ETT

| comparison | R | lower | verdict | margin MSE / MAE | energy | bar | R ETTh1 / ETTh2 / ETTm1 / ETTm2 |
|---|---|---|---|---|---|---|---|
| tauh - base | +0.179 % | 4 / 12 | no clear difference | -0.000779 / -0.000497 | 0.999x | fail | +1.14 / -0.11 / -0.42 / +0.11 |
| teps - tauh | -0.042 % | 6 / 12 | no clear difference | +0.000205 / +0.000295 | 1.000x | fail | +0.07 / +0.26 / -0.26 / -0.23 |
| teps - base (report / bar) | +0.133 % | 3 / 12 | no clear difference | -0.000574 / -0.000202 | 0.999x | fail | +1.20 / +0.16 / -0.69 / -0.13 |

### MIT-BIH

| comparison | per seed 42 / 7 / 2026 (%p) | mean | verdict | energy | bar |
|---|---|---|---|---|---|
| tauh - base | -0.48 / +0.01 / +0.07 | -0.13 | no clear difference | 0.997x | below |
| teps - tauh | -0.28 / -0.08 / -0.14 | -0.17 | no clear difference | 1.004x | below |
| teps - base (report / bar) | -0.76 / -0.07 / -0.07 | -0.30 | no clear difference | 1.001x | below |

## item 3 — MIT-BIH readouts through BatchNorm only (vs the stored pre-reset membrane)

| comparison | per seed 42 / 7 / 2026 (%p) | mean | verdict | energy | bar |
|---|---|---|---|---|---|
| post-reset membrane - pre-reset | -0.74 / -0.47 / +0.19 | -0.34 | no clear difference | 1.003x | below |
| spike - pre-reset | -0.44 / +0.22 / -0.03 | -0.08 | no clear difference | 0.990x | below |
| spike - post-reset (report) | +0.29 / +0.68 / -0.21 | +0.26 | no clear difference | 0.987x | pass |

decision: keep the pre-reset membrane readout (no new readout passes the bar)

## item 5 — Neocortex path x relative position bias

### ETT (bias on - off per path)

| comparison | R | lower | verdict | margin MSE / MAE | energy | bar | R ETTh1 / ETTh2 / ETTm1 / ETTm2 |
|---|---|---|---|---|---|---|---|
| full: PE=1 - PE=0 | +0.318 % | 7 / 12 | no clear difference | -0.001404 / -0.001244 | 1.002x | fail | +1.76 / +0.30 / -0.75 / -0.04 |
| removed: PE=1 - PE=0 | -0.202 % | 6 / 12 | no clear difference | +0.000825 / +0.000170 | 1.000x | fail | -0.15 / -1.82 / +1.02 / +0.14 |
| memoryless: PE=1 - PE=0 | +0.618 % | 4 / 12 | no clear difference | -0.002786 / -0.001192 | 1.000x | fail | +1.56 / +0.40 / +0.38 / +0.13 |
| Spikformer(DE): PE=1 - PE=0 | -0.162 % | 8 / 12 | no clear difference | +0.000728 / +0.000265 | 1.001x | fail | -0.66 / -0.24 / +0.47 / -0.22 |
| Neocortex effect at PE=0 (base - removed) | -0.629 % | 8 / 12 | no clear difference | +0.002776 / +0.001238 | 1.003x | pass | -1.24 / -1.09 / +0.39 / -0.58 |
| Neocortex effect at PE=1 | -0.101 % | 5 / 12 | no clear difference | +0.000547 / -0.000175 | 1.005x | fail | +0.65 / +1.04 / -1.33 / -0.76 |
| base (no bias) - Spikformer(DE) PE=1 | -0.544 % | 7 / 12 | no clear difference | +0.002501 / +0.000777 | 0.998x | fail | -1.32 / -0.29 / -0.45 / -0.12 |
| base PE=1 - Spikformer(DE) PE=1 | -0.243 % | 8 / 12 | no clear difference | +0.001096 / -0.000466 | 1.001x | fail | +0.40 / -0.01 / -1.20 / -0.16 |

| interaction (100 ln MSE ratio) | mean | signs | verdict | per dataset h1 / h2 / m1 / m2 | leave-one-out h1 / h2 / m1 / m2 |
|---|---|---|---|---|---|
| I_U = gain(removed) - gain(full) | +0.524 | 8 + / 4 - of 12 | no clear interaction | +1.88 / +2.13 / -1.74 / -0.18 | +0.07 / -0.01 / +1.28 / +0.76 |
| I_M = gain(memoryless) - gain(full) | -0.305 | 4 + / 8 - of 12 | no clear interaction | +0.18 / -0.09 / -1.14 / -0.17 | -0.47 / -0.37 / -0.03 / -0.35 |

label: no clear task benefit of the bias in either path: not identified in this setting (not "the same" or "both unneeded")

### MIT-BIH

| comparison | per seed 42 / 7 / 2026 (%p) | mean | verdict | energy | bar |
|---|---|---|---|---|---|
| full: PE=1 - PE=0 | -0.35 / +0.30 / -0.03 | -0.03 | no clear difference | 1.007x | below |
| removed: PE=1 - PE=0 | +0.70 / +0.58 / +0.42 | +0.57 | better | 1.010x | pass |
| memoryless: PE=1 - PE=0 | +0.64 / +0.44 / +0.37 | +0.48 | no clear difference | 1.015x | pass |
| Spikformer(DE): PE=1 - PE=0 | +0.70 / +0.85 / +1.14 | +0.89 | better | 1.044x | pass |
| Neocortex effect at PE=0 (base - removed) | +0.92 / +0.46 / +0.64 | +0.67 | better | 1.048x | pass |
| Neocortex effect at PE=1 | -0.13 / +0.18 / +0.20 | +0.08 | no clear difference | 1.045x | below |
| base (no bias) - Spikformer(DE) PE=1 | -0.19 / -0.43 / -0.52 | -0.38 | no clear difference | 0.998x | below |
| base PE=1 - Spikformer(DE) PE=1 | -0.54 / -0.14 / -0.54 | -0.41 | no clear difference | 1.005x | below |

| interaction (%p) | per seed 42 / 7 / 2026 | mean | verdict |
|---|---|---|---|
| I_U | +1.05 / +0.28 / +0.44 | +0.59 | positive |
| I_M | +0.99 / +0.14 / +0.40 | +0.51 | positive |

label: consistent with partially overlapping task benefits (each helps alone; the bias helps less when the Neocortex is present)

## item 6 — MIT-BIH token count (validation macro-F1, fold 0; test columns not read)

| comparison | per seed 42 / 7 / 2026 (%p) | mean | verdict | energy | bar |
|---|---|---|---|---|---|
| patch 8 (46 tokens) - base (11): the drop | -2.69 / -2.93 / -1.54 | -2.39 | worse | 3.184x | below |
| 46 anchors, 32-sample context - patch 8 | +3.61 / +2.90 / +1.50 | +2.67 | better | 1.336x | pass |
| 46 anchors, 32-sample context - base | +0.91 / -0.03 / -0.04 | +0.28 | no clear difference | 4.254x | below |
| patch 8 + attention scale x 11/46 - patch 8 | +0.33 / +0.59 / -0.50 | +0.14 | no clear difference | 0.992x | pass |
| patch 8 + attention scale x 11/46 - base | -2.36 / -2.34 / -2.04 | -2.25 | worse | 3.160x | below |
| patch 8, 90 epochs - patch 8 | +1.61 / +2.08 / +0.72 | +1.47 | better | 0.989x | pass |
| patch 8, 90 epochs - base | -1.09 / -0.84 / -0.83 | -0.92 | worse | 3.150x | below |

| intervention | X - patch 8 mean | r_pooled | r per seed | status |
|---|---|---|---|---|
| lp | +2.67 | 1.117 | 1.34 / 0.99 / 0.97 | partial recovery |
| asm | +0.14 | 0.059 | 0.12 / 0.20 / -0.32 | no partial recovery |
| e90 | +1.47 | 0.615 | 0.60 / 0.71 / 0.46 | partial recovery |

retrain at VAL=0 (later stage): lp

| comparison | per seed 42 / 7 / 2026 (%p) | mean | verdict | energy | bar |
|---|---|---|---|---|---|
| 46 anchors: model - memoryless | +1.08 / -0.10 / -0.34 | +0.21 | no clear difference | 1.046x | pass |
| 46 anchors: model - Neocortex removed | +0.67 / +1.37 / +0.18 | +0.74 | better | 1.075x | pass |
| 11 tokens: model - memoryless | +0.62 / +0.75 / +0.06 | +0.48 | no clear difference | 1.053x | pass |
| 11 tokens: model - Neocortex removed | +0.43 / +0.31 / -0.17 | +0.19 | no clear difference | 1.062x | pass |

| interaction (%p) | per seed 42 / 7 / 2026 | mean | verdict |
|---|---|---|---|
| gap(memoryless) 46 - 11 | +0.46 / -0.85 / -0.40 | -0.26 | no clear interaction |
| gap(Neocortex removed) 46 - 11 | +0.24 / +1.06 / +0.36 | +0.55 | larger at 46 anchors |

## item 7 — idea B ablations (gap = model vs its ablation; interaction = kd gap - base gap)

performance: not adopted (stored: ETT no clear difference, bar fail; MIT-BIH no clear difference, bar below); not a mechanistic-variant candidate

### ETT

| comparison | R | lower | verdict | margin MSE / MAE | energy | bar | R ETTh1 / ETTh2 / ETTm1 / ETTm2 |
|---|---|---|---|---|---|---|---|
| order: base - ablation | -0.492 % | 6 / 12 | no clear difference | +0.002345 / +0.000539 | 0.998x | fail | -2.61 / -0.76 / +1.16 / +0.24 |
| order: kd - ablation | -0.963 % | 8 / 12 | no clear difference | +0.004514 / +0.001852 | 0.999x | pass | -1.63 / -0.38 / -1.80 / -0.04 |
| memory: base - ablation | -0.103 % | 8 / 12 | no clear difference | +0.000427 / -0.000122 | 1.002x | fail | -1.01 / -0.59 / +1.30 / -0.11 |
| memory: kd - ablation | +0.242 % | 6 / 12 | no clear difference | -0.001023 / -0.000202 | 1.002x | fail | +0.19 / +0.96 / +0.21 / -0.39 |
| T=N: base - ablation | -0.323 % | 8 / 12 | no clear difference | +0.001357 / +0.000886 | 0.956x | fail | -0.85 / -1.26 / +1.17 / -0.36 |
| T=N: kd - ablation | -0.104 % | 5 / 12 | no clear difference | +0.000439 / -0.000031 | 0.954x | fail | +0.71 / -0.85 / -0.27 / -0.02 |
| Neocortex: base - ablation | -0.629 % | 8 / 12 | no clear difference | +0.002776 / +0.001238 | 1.003x | pass | -1.24 / -1.09 / +0.39 / -0.58 |
| Neocortex: kd - ablation | -0.364 % | 8 / 12 | no clear difference | +0.001565 / +0.000869 | 1.006x | fail | +0.22 / -0.57 / -0.43 / -0.68 |
| kd - base (stored) | +0.281 % | 7 / 12 | no clear difference | -0.001211 / -0.000369 | 1.003x | fail | +1.48 / +0.55 / -0.80 / -0.10 |

| interaction (100 ln MSE ratio) | mean | signs | verdict | per dataset h1 / h2 / m1 / m2 | leave-one-out h1 / h2 / m1 / m2 |
|---|---|---|---|---|---|
| order (primary) | -0.467 | 4 + / 8 - of 12 | no clear interaction | +0.99 / +0.40 / -2.97 / -0.28 | -0.95 / -0.75 / +0.37 / -0.53 |
| memory | +0.343 | 6 + / 6 - of 12 | no clear interaction | +1.18 / +1.54 / -1.07 / -0.28 | +0.06 / -0.06 / +0.82 / +0.55 |
| T=N | +0.219 | 9 + / 3 - of 12 | no clear interaction | +1.56 / +0.40 / -1.42 / +0.34 | -0.23 / +0.16 / +0.77 / +0.18 |
| Neocortex (= kd - base) | +0.270 | 5 + / 7 - of 12 | no clear interaction | +1.46 / +0.53 / -0.81 / -0.10 | -0.13 / +0.18 / +0.63 / +0.39 |

### MIT-BIH

| comparison | per seed 42 / 7 / 2026 (%p) | mean | verdict | energy | bar |
|---|---|---|---|---|---|
| order: base - ablation | +0.81 / +0.71 / +0.50 | +0.67 | better | 1.006x | pass |
| order: kd - ablation | +0.49 / +0.20 / +0.15 | +0.28 | no clear difference | 0.992x | pass |
| memory: base - ablation | +0.67 / +0.16 / +0.22 | +0.35 | no clear difference | 1.042x | pass |
| memory: kd - ablation | -0.20 / +0.11 / +0.61 | +0.18 | no clear difference | 1.037x | pass |
| T=N: base - ablation | +0.77 / +0.27 / +0.85 | +0.63 | better | 0.803x | pass |
| T=N: kd - ablation | +0.01 / +0.13 / -0.09 | +0.01 | no clear difference | 0.809x | below |
| Neocortex: base - ablation | +0.92 / +0.46 / +0.64 | +0.67 | better | 1.048x | pass |
| Neocortex: kd - ablation | +0.58 / +0.23 / +0.63 | +0.48 | no clear difference | 1.058x | pass |
| kd - base (stored) | -0.34 / -0.22 / -0.01 | -0.19 | no clear difference | 1.009x | below |

| interaction (%p) | per seed 42 / 7 / 2026 | mean | verdict |
|---|---|---|---|
| order (primary) | -0.32 / -0.51 / -0.35 | -0.39 | no clear interaction |
| memory | -0.87 / -0.05 / +0.39 | -0.18 | no clear interaction |
| T=N | -0.76 / -0.14 / -0.95 | -0.62 | kd gap smaller |
| Neocortex (= kd - base) | -0.34 / -0.22 / -0.01 | -0.19 | no clear interaction |

## MIT-BIH cells (macro-F1 % test, or validation for the item-6 runs; energy uJ; rho_neo)

| model | F1 42 / 7 / 2026 | energy | rho_neo |
|---|---|---|---|
| base | 91.96 / 91.67 / 91.51 | 7.71 / 7.93 / 7.94 | 0.076269 / 0.082897 / 0.087118 |
| D | 91.45 / 91.26 / 90.89 | 7.44 / 7.55 / 7.64 | None / None / None |
| nml | 91.28 / 91.51 / 91.29 | 7.46 / 7.66 / 7.50 | 0.002550 / 0.002530 / 0.003296 |
| nshuf | 91.15 / 90.96 / 91.01 | 7.76 / 7.77 / 7.90 | 0.026314 / 0.026228 / 0.020776 |
| nqu | 91.04 / 91.22 / 90.87 | 7.39 / 7.45 / 7.65 | None / None / None |
| kd | 91.62 / 91.45 / 91.50 | 7.74 / 8.01 / 8.05 | 0.079581 / 0.082438 / 0.083039 |
| ht | 91.48 / 91.68 / 91.58 | 7.68 / 7.85 / 7.99 | 0.122445 / 0.112412 / 0.107281 |
| teps | 91.20 / 91.60 / 91.44 | 7.86 / 7.75 / 8.00 | 0.125024 / 0.094565 / 0.120321 |
| memr | 91.22 / 91.21 / 91.70 | 7.89 / 7.81 / 7.95 | 0.098898 / 0.092964 / 0.100582 |
| spkd | 91.52 / 91.89 / 91.48 | 7.76 / 7.78 / 7.80 | 0.092445 / 0.099215 / 0.090195 |
| F1 | 91.61 / 91.97 / 91.48 | 7.82 / 7.97 / 7.95 | 0.056538 / 0.059302 / 0.063454 |
| U1 | 91.74 / 91.79 / 91.29 | 7.62 / 7.51 / 7.59 | None / None / None |
| M1 | 91.92 / 91.94 / 91.66 | 7.57 / 7.64 / 7.74 | 0.002702 / 0.003364 / 0.002055 |
| D1 | 92.15 / 92.11 / 92.03 | 7.74 / 7.85 / 8.04 | None / None / None |
| kd_nml | 91.82 / 91.34 / 90.88 | 7.80 / 7.54 / 7.62 | 0.041370 / 0.043510 / 0.040356 |
| kd_nshuf | 91.13 / 91.25 / 91.35 | 7.85 / 8.03 / 8.11 | 0.074787 / 0.080265 / 0.077415 |
| kd_ntrep | 91.61 / 91.32 / 91.59 | 9.77 / 9.73 / 9.91 | 0.044006 / 0.042263 / 0.043788 |
| ntrep | 91.19 / 91.40 / 90.66 | 9.77 / 9.70 / 9.89 | 0.017013 / 0.019114 / 0.016476 |
| b11 (val) | 91.22 / 91.69 / 91.31 | 7.86 / 7.90 / 7.97 | 0.075623 / 0.079740 / 0.065418 |
| n11 (val) | 90.60 / 90.95 / 91.25 | 7.43 / 7.55 / 7.55 | 0.002279 / 0.002772 / 0.002291 |
| u11 (val) | 90.79 / 91.38 / 91.48 | 7.47 / 7.38 / 7.50 | None / None / None |
| p8 (val) | 88.53 / 88.77 / 89.76 | 24.78 / 25.97 / 24.81 | 0.115567 / 0.122084 / 0.131768 |
| asm (val) | 88.86 / 89.35 / 89.27 | 25.06 / 25.18 / 24.75 | 0.151214 / 0.134576 / 0.125210 |
| e90 (val) | 90.13 / 90.85 / 90.48 | 24.27 / 25.72 / 24.75 | 0.126012 / 0.120889 / 0.138691 |
| lp (val) | 92.13 / 91.66 / 91.27 | 34.12 / 33.21 / 33.61 | 0.097382 / 0.101301 / 0.085476 |
| lpn (val) | 91.05 / 91.77 / 91.61 | 32.41 / 32.23 / 31.86 | 0.001838 / 0.003212 / 0.003761 |
| lpu (val) | 91.46 / 90.29 / 91.09 | 31.35 / 30.88 / 31.67 | None / None / None |

## rounding boundaries (Codex audit 12-13 P2-9: labels that flip when each printed value moves by half its last digit)

- none
