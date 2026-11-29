# Patch-32 batch: same-patch Spikformer(DE) / pop LIF (나)+aux and the Neocortex order / memory controls (pre-registered reading)

Pre-registered: docs/MODI_PROJECT_LOG.md 2026-11-29. Code versions: {'tuned': ['8f5e555be'], 'flif-v1-ett-p32': ['146d0a22d'], 'flif-v1-ett-rd': ['ebcf18399'], 'flif-v1-ett-r1': ['546d16ba5']}.

## Readings

- **F1 (item 1) tuned pop LIF (나) vs Spikformer(DE), both patch 32: no same-patch lead** (adoption below; R +0.20 %, 5/12 pairs lower, no clear difference; margins -0.0006 / -0.0001; energy 1.04x)
- **G1 memory (tuned vs memoryless Neocortex): no gain shown**; **G2 order (tuned vs order-shuffled Neocortex): no gain shown**

## Comparisons (A vs B; R = mean(A / B - 1) of MSE over 12 pairs; margin = B - A, positive = A better)

| id | A | B | R % | A lower | verdict | margin MSE / MAE | energy A/B | A adopted over B | B adopted over A |
|---|---|---|---|---|---|---|---|---|---|
| F1 | tuned pop LIF (나), patch 32 | Spikformer(DE), patch 32 | +0.20 | 5/12 | no clear difference | -0.0006 / -0.0001 | 1.04 | below | below |
| F2 | Spikformer(DE), patch 32 | Spikformer(DE), patch 8 | -1.22 | 12/12 | better | +0.0044 / +0.0034 | 0.30 | pass | below |
| F3 | pop LIF (나)+aux, patch 32 | tuned pop LIF (나), patch 32 | +0.00 | 9/12 | no clear difference | +0.0000 / -0.0001 | 1.00 | below | below |
| F4 | pop LIF (나)+aux, patch 32 | pop LIF (나)+aux, patch 8 | -0.50 | 9/12 | no clear difference | +0.0018 / +0.0017 | 0.31 | pass | below |
| G1 | tuned pop LIF (나), patch 32 | tuned, memoryless Neocortex | +0.37 | 3/12 | no clear difference | -0.0011 / -0.0006 | 1.00 | below | below |
| G2 | tuned pop LIF (나), patch 32 | tuned, Neocortex order shuffled | +0.04 | 4/12 | no clear difference | -0.0001 / +0.0002 | 1.00 | below | below |

## Per cell (test MSE / MAE, mean of 3 seeds)

| model | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | 4-cell | energy µJ | SpikF threshold |
|---|---|---|---|---|---|---|---|
| tuned pop LIF (나), patch 32 | 0.2887 / 0.3331 | 0.4167 / 0.4330 | 0.1756 / 0.2526 | 0.4005 / 0.3937 | 0.3204 / 0.3531 | 7.98 | pass |
| Spikformer(DE), patch 32 | 0.2880 / 0.3326 | 0.4150 / 0.4325 | 0.1753 / 0.2532 | 0.4006 / 0.3937 | 0.3197 / 0.3530 | 7.68 | pass |
| pop LIF (나)+aux, patch 32 | 0.2894 / 0.3332 | 0.4169 / 0.4332 | 0.1754 / 0.2527 | 0.3998 / 0.3936 | 0.3204 / 0.3532 | 7.99 | pass |
| tuned, memoryless Neocortex | 0.2865 / 0.3315 | 0.4149 / 0.4322 | 0.1751 / 0.2526 | 0.4006 / 0.3936 | 0.3193 / 0.3525 | 7.95 | pass |
| tuned, Neocortex order shuffled | 0.2883 / 0.3328 | 0.4173 / 0.4334 | 0.1755 / 0.2533 | 0.4000 / 0.3938 | 0.3203 / 0.3533 | 7.98 | pass |
| pop LIF (나), patch 8 | 0.2912 / 0.3352 | 0.4208 / 0.4371 | 0.1763 / 0.2530 | 0.4037 / 0.3954 | 0.3230 / 0.3552 | 25.90 |  |
| pop LIF (나)+aux, patch 8 | 0.2881 / 0.3341 | 0.4216 / 0.4372 | 0.1767 / 0.2533 | 0.4022 / 0.3951 | 0.3222 / 0.3549 | 25.95 |  |
| Spikformer(DE), patch 8 | 0.2903 / 0.3355 | 0.4249 / 0.4403 | 0.1767 / 0.2534 | 0.4048 / 0.3963 | 0.3242 / 0.3564 | 25.82 |  |
| SpikF (paper) | 0.2900 / 0.3360 | 0.4160 / 0.4360 | 0.1750 / 0.2510 | 0.4050 / 0.3970 | 0.3215 / 0.3550 | — | |
| SpikF rerun | 0.2905 / 0.3355 | 0.4183 / 0.4358 | 0.1749 / 0.2524 | 0.4053 / 0.3965 | 0.3222 / 0.3551 | 934.59 | |
| SpikF-LIF rerun | 0.2861 / 0.3311 | 0.4177 / 0.4360 | 0.1728 / 0.2507 | 0.4030 / 0.3956 | 0.3199 / 0.3533 | 785.46 | |

## Patch-32 models vs the SpikF references (margin = reference - model; adoption bar 0.001)

| model | SpikF (paper) | SpikF rerun | SpikF-LIF rerun |
|---|---|---|---|
| tuned pop LIF (나), patch 32 | +0.0011 / +0.0019 (pass) | +0.0019 / +0.0019 (pass) | -0.0005 / +0.0002 (not passed) |
| Spikformer(DE), patch 32 | +0.0018 / +0.0020 (pass) | +0.0025 / +0.0020 (pass) | +0.0002 / +0.0003 (not passed) |
| pop LIF (나)+aux, patch 32 | +0.0011 / +0.0018 (pass) | +0.0019 / +0.0019 (pass) | -0.0005 / +0.0002 (not passed) |
| tuned, memoryless Neocortex | +0.0022 / +0.0025 (pass) | +0.0030 / +0.0026 (pass) | +0.0006 / +0.0008 (not passed) |
| tuned, Neocortex order shuffled | +0.0012 / +0.0017 (pass) | +0.0020 / +0.0017 (pass) | -0.0004 / -0.0000 (not passed) |

## Reliance (no training; order_eval_p32.py; r = test MSE change %, 12 runs)

| model | body r % | runs r > 0 | order | memoff r % | runs r > 0 | memory |
|---|---|---|---|---|---|---|
| tuned | -0.07 | 5/12 | barely relies | +0.10 | 6/12 | barely relies |
| untuned | +1.67 | 11/12 | relies | +2.34 | 11/12 | relies |
| aux32 | -0.35 | 7/12 | barely relies | -0.31 | 8/12 | barely relies |
| sf32 | +0.00 | 0/12 | — (check: 0) | — | — | — |
| nml32 | +0.00 | 0/12 | — (check: 0) | — | — | — |

Best epoch : best val : epochs run : step (patch-32 suite):

- Spikformer(DE), patch 32: ETTh2 H96 s42 5:0.309891:16:100/133, ETTh2 H96 s7 4:0.309781:15:34/133, ETTh2 H96 s2026 7:0.310270:18:133/133, ETTh2 H720 s42 2:0.535618:13:62/123, ETTh2 H720 s7 4:0.534458:15:123/123, ETTh2 H720 s2026 2:0.536018:13:123/123, ETTm2 H96 s42 4:0.235612:15:135/538, ETTm2 H96 s7 3:0.235662:14:538/538, ETTm2 H96 s2026 2:0.235694:13:269/538, ETTm2 H720 s42 2:0.359634:13:264/528, ETTm2 H720 s7 0:0.360217:11:528/528, ETTm2 H720 s2026 1:0.360420:12:528/528
- pop LIF (나)+aux, patch 32: ETTh2 H96 s42 5:0.309594:16:100/133, ETTh2 H96 s7 3:0.309516:14:133/133, ETTh2 H96 s2026 4:0.310321:15:100/133, ETTh2 H720 s42 2:0.534871:13:62/123, ETTh2 H720 s7 4:0.535316:15:123/123, ETTh2 H720 s2026 5:0.535107:16:123/123, ETTm2 H96 s42 5:0.235741:16:269/538, ETTm2 H96 s7 3:0.235973:14:269/538, ETTm2 H96 s2026 2:0.235883:13:269/538, ETTm2 H720 s42 2:0.359322:13:264/528, ETTm2 H720 s7 1:0.360085:12:528/528, ETTm2 H720 s2026 1:0.360146:12:528/528
- tuned, memoryless Neocortex: ETTh2 H96 s42 5:0.310443:16:100/133, ETTh2 H96 s7 4:0.310905:15:34/133, ETTh2 H96 s2026 6:0.309674:17:34/133, ETTh2 H720 s42 2:0.535103:13:62/123, ETTh2 H720 s7 4:0.535746:15:123/123, ETTh2 H720 s2026 5:0.535204:16:123/123, ETTm2 H96 s42 2:0.235992:13:404/538, ETTm2 H96 s7 3:0.236110:14:538/538, ETTm2 H96 s2026 7:0.236047:18:538/538, ETTm2 H720 s42 2:0.359292:13:264/528, ETTm2 H720 s7 1:0.360178:12:528/528, ETTm2 H720 s2026 0:0.360340:11:396/528
- tuned, Neocortex order shuffled: ETTh2 H96 s42 6:0.309762:17:100/133, ETTh2 H96 s7 5:0.310150:16:34/133, ETTh2 H96 s2026 4:0.309390:15:100/133, ETTh2 H720 s42 3:0.534307:14:93/123, ETTh2 H720 s7 4:0.534877:15:123/123, ETTh2 H720 s2026 8:0.534589:19:62/123, ETTm2 H96 s42 5:0.235742:16:135/538, ETTm2 H96 s7 3:0.236017:14:538/538, ETTm2 H96 s2026 7:0.236050:18:538/538, ETTm2 H720 s42 2:0.359388:13:264/528, ETTm2 H720 s7 1:0.360036:12:528/528, ETTm2 H720 s2026 1:0.360204:12:528/528
