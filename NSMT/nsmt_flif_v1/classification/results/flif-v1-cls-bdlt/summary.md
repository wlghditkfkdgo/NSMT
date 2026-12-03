# Bidirectional Neocortex (5 membrane merges) and learnable tau — pre-registered reading

Pre-registered: docs/MODI_PROJECT_LOG.md 2026-11-30. Primary merge: bdmean. Clear difference: MIT-BIH mean ≥ +0.5 %p and ≥ 2/3 seeds, ETT R ≤ −1 % and ≥ 8/12 (worse mirrored). Adoption bar: MIT-BIH ≥ +0.1 %p, ETT margins ≥ 0.001 on MSE and MAE; energy (syops) ≤ 1.5×.

## MIT-BIH

Reproduction: pop LIF unidirectional, fixed tau equals the stored run in all 39 compared fields; LIF unidirectional, fixed tau equals the stored run in all 39 compared fields. Code version of the new runs: 59c3693a1.

| model | macro-F1 % per seed (42 / 7 / 2026) | mean | energy µJ (syops) | × Spikformer(DE) | merge ops µJ (not in syops) | Neocortex firing (rho_neo) |
|---|---|---|---|---|---|---|
| pop LIF unidirectional, fixed tau | 91.96 / 91.67 / 91.51 | 91.71 | 7.86 | 1.042 | 0 | 0.0821 |
| pop LIF bidirectional, mean | 92.01 / 91.84 / 91.51 | 91.79 | 7.94 | 1.053 | 0.039 | 0.0512 |
| pop LIF bidirectional, sum | 92.06 / 91.65 / 91.56 | 91.75 | 7.93 | 1.052 | 0.019 | 0.0501 |
| pop LIF bidirectional, BN per direction + sum | 91.97 / 91.82 / 91.66 | 91.82 | 7.99 | 1.059 | 0.019 | 0.0495 |
| pop LIF bidirectional, half-width concat | 91.34 / 91.70 / 91.74 | 91.59 | 7.73 | 1.025 | 0.000 | 0.0705 |
| pop LIF bidirectional, per-channel gate | 91.55 / 91.56 / 91.32 | 91.48 | 7.99 | 1.059 | 0.136 | 0.0507 |
| pop LIF learnable tau | 91.62 / 91.71 / 91.92 | 91.75 | 7.83 | 1.038 | 0.000 | 0.0820 |
| LIF unidirectional, fixed tau | 91.69 / 91.67 / 91.59 | 91.65 | 7.83 | 1.038 | 0 | 0.1063 |
| LIF bidirectional, mean | 91.92 / 91.29 / 91.16 | 91.46 | 8.14 | 1.079 | 0.039 | 0.1147 |
| LIF bidirectional, sum | 91.65 / 91.57 / 91.28 | 91.50 | 8.16 | 1.082 | 0.019 | 0.1115 |
| LIF bidirectional, BN per direction + sum | 91.11 / 91.56 / 91.13 | 91.27 | 8.24 | 1.092 | 0.019 | 0.1133 |
| LIF bidirectional, half-width concat | 91.19 / 91.67 / 90.97 | 91.28 | 7.85 | 1.040 | 0.000 | 0.1336 |
| LIF bidirectional, per-channel gate | 91.44 / 91.33 / 91.01 | 91.26 | 8.17 | 1.084 | 0.136 | 0.1089 |
| LIF learnable tau | 91.39 / 91.46 / 91.78 | 91.54 | 7.81 | 1.036 | 0.000 | 0.0979 |
| Spikformer(DE) | 91.45 / 91.26 / 90.89 | 91.20 | 7.54 | 1.000 | 0 | — |

| A | B | mean A − B | A better | clear difference | adoption gain | energy A/B | adoption |
|---|---|---|---|---|---|---|---|
| pop LIF bidirectional, mean | pop LIF unidirectional, fixed tau | +0.07 %p | 3/3 | no clear difference | +0.07 %p | 1.011 | **below** |
| pop LIF bidirectional, sum | pop LIF unidirectional, fixed tau | +0.04 %p | 2/3 | no clear difference | +0.04 %p | 1.009 | **below** |
| pop LIF bidirectional, BN per direction + sum | pop LIF unidirectional, fixed tau | +0.10 %p | 3/3 | no clear difference | +0.10 %p | 1.017 | **pass** |
| pop LIF bidirectional, half-width concat | pop LIF unidirectional, fixed tau | -0.12 %p | 2/3 | no clear difference | -0.12 %p | 0.983 | **below** |
| pop LIF bidirectional, per-channel gate | pop LIF unidirectional, fixed tau | -0.23 %p | 0/3 | no clear difference | -0.23 %p | 1.016 | **below** |
| pop LIF learnable tau | pop LIF unidirectional, fixed tau | +0.04 %p | 2/3 | no clear difference | +0.04 %p | 0.996 | **below** |
| pop LIF bidirectional, mean | Spikformer(DE) | +0.59 %p | 3/3 | better | +0.59 %p | 1.053 | **pass** |
| pop LIF bidirectional, sum | Spikformer(DE) | +0.55 %p | 3/3 | better | +0.55 %p | 1.052 | **pass** |
| pop LIF bidirectional, BN per direction + sum | Spikformer(DE) | +0.62 %p | 3/3 | better | +0.62 %p | 1.059 | **pass** |
| pop LIF bidirectional, half-width concat | Spikformer(DE) | +0.39 %p | 2/3 | no clear difference | +0.39 %p | 1.025 | **pass** |
| pop LIF bidirectional, per-channel gate | Spikformer(DE) | +0.28 %p | 3/3 | no clear difference | +0.28 %p | 1.059 | **pass** |
| pop LIF learnable tau | Spikformer(DE) | +0.55 %p | 3/3 | better | +0.55 %p | 1.038 | **pass** |
| pop LIF unidirectional, fixed tau | Spikformer(DE) | +0.51 %p | 3/3 | better | +0.51 %p | 1.042 | **pass** |
| pop LIF bidirectional, sum | pop LIF bidirectional, mean | -0.03 %p | 2/3 | no clear difference | -0.03 %p | 0.999 | **below** |
| pop LIF bidirectional, per-channel gate | pop LIF bidirectional, mean | -0.31 %p | 0/3 | no clear difference | -0.31 %p | 1.005 | **below** |
| LIF bidirectional, mean | LIF unidirectional, fixed tau | -0.19 %p | 1/3 | no clear difference | -0.19 %p | 1.039 | **below** |
| LIF bidirectional, sum | LIF unidirectional, fixed tau | -0.15 %p | 0/3 | no clear difference | -0.15 %p | 1.042 | **below** |
| LIF bidirectional, BN per direction + sum | LIF unidirectional, fixed tau | -0.38 %p | 0/3 | no clear difference | -0.38 %p | 1.052 | **below** |
| LIF bidirectional, half-width concat | LIF unidirectional, fixed tau | -0.37 %p | 1/3 | no clear difference | -0.37 %p | 1.002 | **below** |
| LIF bidirectional, per-channel gate | LIF unidirectional, fixed tau | -0.39 %p | 0/3 | no clear difference | -0.39 %p | 1.043 | **below** |
| LIF learnable tau | LIF unidirectional, fixed tau | -0.11 %p | 1/3 | no clear difference | -0.11 %p | 0.997 | **below** |
| LIF bidirectional, mean | Spikformer(DE) | +0.26 %p | 3/3 | no clear difference | +0.26 %p | 1.079 | **pass** |
| LIF bidirectional, sum | Spikformer(DE) | +0.30 %p | 3/3 | no clear difference | +0.30 %p | 1.082 | **pass** |
| LIF bidirectional, BN per direction + sum | Spikformer(DE) | +0.07 %p | 2/3 | no clear difference | +0.07 %p | 1.092 | **below** |
| LIF bidirectional, half-width concat | Spikformer(DE) | +0.08 %p | 2/3 | no clear difference | +0.08 %p | 1.040 | **below** |
| LIF bidirectional, per-channel gate | Spikformer(DE) | +0.06 %p | 2/3 | no clear difference | +0.06 %p | 1.084 | **below** |
| LIF learnable tau | Spikformer(DE) | +0.34 %p | 2/3 | no clear difference | +0.34 %p | 1.036 | **pass** |
| LIF unidirectional, fixed tau | Spikformer(DE) | +0.45 %p | 3/3 | no clear difference | +0.45 %p | 1.038 | **pass** |
| LIF bidirectional, sum | LIF bidirectional, mean | +0.05 %p | 2/3 | no clear difference | +0.05 %p | 1.003 | **below** |
| LIF bidirectional, per-channel gate | LIF bidirectional, mean | -0.20 %p | 1/3 | no clear difference | -0.20 %p | 1.005 | **below** |

- **pop LIF unidirectional, fixed tau**: bidirectional (primary bdmean vs unidirectional): **not shown**; other merges passing the bar (chosen on test): bdbnsum; learnable tau: **not adopted**
- **LIF unidirectional, fixed tau**: bidirectional (primary bdmean vs unidirectional): **not shown**; other merges passing the bar (chosen on test): none; learnable tau: **not adopted**

Run time (s): pop LIF bidirectional, mean 1364-1460, pop LIF bidirectional, sum 1563-1579, pop LIF bidirectional, BN per direction + sum 1555-1602, pop LIF bidirectional, half-width concat 1261-1287, pop LIF bidirectional, per-channel gate 1468-1558, pop LIF learnable tau 1031-1048, LIF bidirectional, mean 894-961, LIF bidirectional, sum 863-930, LIF bidirectional, BN per direction + sum 881-901, LIF bidirectional, half-width concat 800-847, LIF bidirectional, per-channel gate 736-890, LIF learnable tau 578-765

## ETT (ETTh2 / ETTm2 x H96 / H720, patch 32)

Reproduction: pop LIF unidirectional, fixed tau equals the stored run in all 33 compared fields. Code version of the new runs: 59c3693a1.

| model | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | 4-cell MSE / MAE | energy µJ (syops) | × Spikformer(DE) | merge ops µJ (not in syops) | Neocortex firing (rho_neo) |
|---|---|---|---|---|---|---|---|---|---|
| pop LIF unidirectional, fixed tau | 0.2887 / 0.3331 | 0.4167 / 0.4330 | 0.1756 / 0.2526 | 0.4005 / 0.3937 | 0.3204 / 0.3531 | 7.98 | 1.040 | 0 | 0.0022 |
| pop LIF bidirectional, mean | 0.2889 / 0.3329 | 0.4168 / 0.4334 | 0.1756 / 0.2534 | 0.3994 / 0.3934 | 0.3202 / 0.3533 | 8.02 | 1.045 | 0.025 | 0.0047 |
| pop LIF bidirectional, sum | 0.2883 / 0.3327 | 0.4165 / 0.4329 | 0.1751 / 0.2528 | 0.4000 / 0.3937 | 0.3200 / 0.3530 | 8.02 | 1.045 | 0.012 | 0.0044 |
| pop LIF bidirectional, BN per direction + sum | 0.2879 / 0.3329 | 0.4155 / 0.4323 | 0.1753 / 0.2532 | 0.4005 / 0.3936 | 0.3198 / 0.3530 | 8.07 | 1.051 | 0.012 | 0.0044 |
| pop LIF bidirectional, half-width concat | 0.2874 / 0.3328 | 0.4167 / 0.4331 | 0.1751 / 0.2524 | 0.4004 / 0.3936 | 0.3199 / 0.3530 | 7.98 | 1.039 | 0.000 | 0.0029 |
| pop LIF bidirectional, per-channel gate | 0.2894 / 0.3332 | 0.4168 / 0.4330 | 0.1749 / 0.2526 | 0.3999 / 0.3933 | 0.3202 / 0.3530 | 8.02 | 1.045 | 0.087 | 0.0043 |
| pop LIF learnable tau | 0.2884 / 0.3330 | 0.4179 / 0.4340 | 0.1751 / 0.2523 | 0.4005 / 0.3931 | 0.3205 / 0.3531 | 7.98 | 1.039 | 0.000 | 0.0036 |
| Spikformer(DE) | 0.2880 / 0.3326 | 0.4150 / 0.4325 | 0.1753 / 0.2532 | 0.4006 / 0.3937 | 0.3197 / 0.3530 | 7.68 | 1.000 | 0 | — |

| A | B | R (MSE) | A lower | clear difference | margins MSE / MAE (B − A) | energy A/B | adoption |
|---|---|---|---|---|---|---|---|
| pop LIF bidirectional, mean | pop LIF unidirectional, fixed tau | R -0.04 % | 8/12 | no clear difference | +0.0002 / -0.0002 | 1.004 | **below** |
| pop LIF bidirectional, sum | pop LIF unidirectional, fixed tau | R -0.15 % | 8/12 | no clear difference | +0.0004 / +0.0001 | 1.005 | **below** |
| pop LIF bidirectional, BN per direction + sum | pop LIF unidirectional, fixed tau | R -0.18 % | 10/12 | no clear difference | +0.0006 / +0.0001 | 1.011 | **below** |
| pop LIF bidirectional, half-width concat | pop LIF unidirectional, fixed tau | R -0.19 % | 8/12 | no clear difference | +0.0005 / +0.0001 | 1.000 | **below** |
| pop LIF bidirectional, per-channel gate | pop LIF unidirectional, fixed tau | R -0.08 % | 8/12 | no clear difference | +0.0001 / +0.0001 | 1.005 | **below** |
| pop LIF learnable tau | pop LIF unidirectional, fixed tau | R -0.02 % | 6/12 | no clear difference | -0.0001 / -0.0000 | 0.999 | **below** |
| pop LIF bidirectional, mean | Spikformer(DE) | R +0.15 % | 5/12 | no clear difference | -0.0004 / -0.0003 | 1.045 | **below** |
| pop LIF bidirectional, sum | Spikformer(DE) | R +0.05 % | 9/12 | no clear difference | -0.0002 / -0.0000 | 1.045 | **below** |
| pop LIF bidirectional, BN per direction + sum | Spikformer(DE) | R +0.01 % | 6/12 | no clear difference | -0.0001 / +0.0000 | 1.051 | **below** |
| pop LIF bidirectional, half-width concat | Spikformer(DE) | R +0.00 % | 7/12 | no clear difference | -0.0002 / +0.0000 | 1.039 | **below** |
| pop LIF bidirectional, per-channel gate | Spikformer(DE) | R +0.12 % | 7/12 | no clear difference | -0.0005 / -0.0000 | 1.045 | **below** |
| pop LIF learnable tau | Spikformer(DE) | R +0.17 % | 6/12 | no clear difference | -0.0008 / -0.0001 | 1.039 | **below** |
| pop LIF unidirectional, fixed tau | Spikformer(DE) | R +0.20 % | 5/12 | no clear difference | -0.0006 / -0.0001 | 1.040 | **below** |
| pop LIF bidirectional, sum | pop LIF bidirectional, mean | R -0.10 % | 6/12 | no clear difference | +0.0002 / +0.0002 | 1.000 | **below** |
| pop LIF bidirectional, per-channel gate | pop LIF bidirectional, mean | R -0.03 % | 5/12 | no clear difference | -0.0001 / +0.0003 | 1.000 | **below** |

- **pop LIF unidirectional, fixed tau**: bidirectional (primary bdmean vs unidirectional): **not shown**; other merges passing the bar (chosen on test): none; learnable tau: **not adopted**; validation-selected merge bdgate (val loss -0.05 %, test no clear difference, adoption below)

Run time (s): pop LIF bidirectional, mean 441-1441, pop LIF bidirectional, sum 556-1750, pop LIF bidirectional, BN per direction + sum 594-1311, pop LIF bidirectional, half-width concat 603-1304, pop LIF bidirectional, per-channel gate 538-1575, pop LIF learnable tau 435-1649

## Learned time constants (tau_report_bdlt.py)


| task | neuron | Neocortex neuron | tau | initial | median | 10 % .. 90 % | units shorter by > 10 % | units longer by > 10 % | runs | units |
|---|---|---|---|---|---|---|---|---|---|---|
| ett | pop_lif | input | branch 0 | 4 | 3.978 | 3.805 .. 4.054 | 1.7 % | 0.1 % | 12 | 768 |
| ett | pop_lif | input | branch 1 | 8 | 7.940 | 7.508 .. 8.120 | 3.8 % | 0.3 % | 12 | 768 |
| ett | pop_lif | input | branch 2 | 16 | 15.866 | 14.923 .. 16.247 | 5.5 % | 0.5 % | 12 | 768 |
| ett | pop_lif | input | branch 3 | 32 | 31.721 | 29.755 .. 32.511 | 6.4 % | 0.5 % | 12 | 768 |
| ett | pop_lif | input | soma | 2 | 1.994 | 1.938 .. 2.018 | 0.1 % | 0.0 % | 12 | 768 |
| ett | pop_lif | layer 0 | branch 0 | 4 | 3.998 | 3.899 .. 4.081 | 0.3 % | 0.0 % | 12 | 768 |
| ett | pop_lif | layer 0 | branch 1 | 8 | 7.985 | 7.735 .. 8.199 | 1.0 % | 0.0 % | 12 | 768 |
| ett | pop_lif | layer 0 | branch 2 | 16 | 15.980 | 15.465 .. 16.482 | 1.8 % | 0.1 % | 12 | 768 |
| ett | pop_lif | layer 0 | branch 3 | 32 | 31.977 | 30.829 .. 33.018 | 2.3 % | 0.3 % | 12 | 768 |
| ett | pop_lif | layer 0 | soma | 2 | 2.000 | 1.968 .. 2.029 | 0.0 % | 0.0 % | 12 | 768 |
| ett | pop_lif | layer 1 | branch 0 | 4 | 4.025 | 3.890 .. 4.225 | 0.0 % | 3.6 % | 6 | 384 |
| ett | pop_lif | layer 1 | branch 1 | 8 | 8.053 | 7.808 .. 8.480 | 0.0 % | 7.3 % | 6 | 384 |
| ett | pop_lif | layer 1 | branch 2 | 16 | 16.037 | 15.663 .. 16.623 | 0.3 % | 0.8 % | 6 | 384 |
| ett | pop_lif | layer 1 | branch 3 | 32 | 31.956 | 30.402 .. 33.141 | 2.9 % | 0.3 % | 6 | 384 |
| ett | pop_lif | layer 1 | soma | 2 | 2.009 | 1.968 .. 2.061 | 0.0 % | 0.3 % | 6 | 384 |
| mitbih | lif | input | membrane | 2 | 2.061 | 1.803 .. 2.418 | 9.6 % | 28.1 % | 3 | 1152 |
| mitbih | lif | layer 0 | membrane | 2 | 2.083 | 1.738 .. 2.489 | 15.6 % | 34.8 % | 3 | 1152 |
| mitbih | lif | layer 1 | membrane | 2 | 2.462 | 1.868 .. 4.383 | 7.3 % | 65.6 % | 3 | 1152 |
| mitbih | pop_lif | input | branch 0 | 4 | 4.128 | 3.614 .. 4.947 | 9.2 % | 29.8 % | 3 | 1152 |
| mitbih | pop_lif | input | branch 1 | 8 | 8.229 | 7.020 .. 9.966 | 12.4 % | 31.0 % | 3 | 1152 |
| mitbih | pop_lif | input | branch 2 | 16 | 16.425 | 13.731 .. 20.333 | 14.8 % | 30.8 % | 3 | 1152 |
| mitbih | pop_lif | input | branch 3 | 32 | 32.794 | 27.325 .. 41.089 | 16.0 % | 31.8 % | 3 | 1152 |
| mitbih | pop_lif | input | soma | 2 | 2.070 | 1.896 .. 2.381 | 4.3 % | 26.7 % | 3 | 1152 |
| mitbih | pop_lif | layer 0 | branch 0 | 4 | 4.418 | 3.562 .. 5.185 | 10.7 % | 51.1 % | 3 | 1152 |
| mitbih | pop_lif | layer 0 | branch 1 | 8 | 8.884 | 6.905 .. 10.419 | 12.4 % | 53.7 % | 3 | 1152 |
| mitbih | pop_lif | layer 0 | branch 2 | 16 | 17.844 | 13.528 .. 21.239 | 14.2 % | 53.9 % | 3 | 1152 |
| mitbih | pop_lif | layer 0 | branch 3 | 32 | 35.847 | 26.612 .. 42.756 | 15.4 % | 54.9 % | 3 | 1152 |
| mitbih | pop_lif | layer 0 | soma | 2 | 2.128 | 1.794 .. 2.400 | 10.4 % | 33.6 % | 3 | 1152 |
| mitbih | pop_lif | layer 1 | branch 0 | 4 | 4.357 | 3.278 .. 6.071 | 16.9 % | 47.9 % | 3 | 1152 |
| mitbih | pop_lif | layer 1 | branch 1 | 8 | 8.345 | 5.682 .. 12.290 | 26.7 % | 41.5 % | 3 | 1152 |
| mitbih | pop_lif | layer 1 | branch 2 | 16 | 15.411 | 9.749 .. 22.843 | 40.4 % | 30.1 % | 3 | 1152 |
| mitbih | pop_lif | layer 1 | branch 3 | 32 | 29.861 | 17.507 .. 43.395 | 45.6 % | 23.8 % | 3 | 1152 |
| mitbih | pop_lif | layer 1 | soma | 2 | 2.009 | 1.646 .. 2.566 | 22.2 % | 27.7 % | 3 | 1152 |
