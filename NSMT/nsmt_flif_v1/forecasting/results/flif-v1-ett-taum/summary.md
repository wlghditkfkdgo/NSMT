# (나): Neocortex time constants matched to the token step, patch 32 / stride 16 (pre-registered reading)

Pre-registered: docs/MODI_PROJECT_LOG.md 2026-11-30. Code shas: taum ab70bb531; taum_nml ab70bb531; taum_nshuf ab70bb531; lif32 ab70bb531; flif32 ab70bb531; current 8f5e555be; sf32 146d0a22d; nml32 146d0a22d; nshuf32 146d0a22d

## Decisions

- **D1 base model: base unchanged (tuned pop LIF (나), tau 4-32)** (T1 adoption below)
- **D2 Neocortex contribution at patch 32: not shown** (T2 below, T3 below, T4 below)
- D3 LIF Neocortex: not shown; f-LIF Neocortex: not shown

## Comparisons (A vs B; R = mean(A / B - 1) of MSE over 12 pairs; margin = B - A, positive = A better)

| id | A | B | R % | A lower | verdict | margin MSE / MAE | energy A/B | adoption |
|---|---|---|---|---|---|---|---|---|
| T1 | pop LIF (나), tau matched | pop LIF (나), tau 4-32 (current base) | -0.12 | 8/12 | no clear difference | +0.0002 / +0.0003 | 1.00 | below |
| T2 | pop LIF (나), tau matched | Spikformer(DE) (SF-de) | +0.08 | 6/12 | no clear difference | -0.0005 / +0.0002 | 1.04 | below |
| T3 | pop LIF (나), tau matched | tau matched, memoryless Neocortex | +0.22 | 6/12 | no clear difference | -0.0010 / -0.0001 | 1.00 | below |
| T4 | pop LIF (나), tau matched | tau matched, order-shuffled Neocortex | +0.19 | 4/12 | no clear difference | -0.0008 / +0.0002 | 1.00 | below |
| T5 | LIF Neocortex | Spikformer(DE) (SF-de) | +0.16 | 4/12 | no clear difference | -0.0006 / -0.0003 | 1.04 | below |
| T6 | f-LIF Neocortex | Spikformer(DE) (SF-de) | -0.03 | 7/12 | no clear difference | -0.0001 / +0.0000 | 1.04 | below |
| T7 | LIF Neocortex | pop LIF (나), tau 4-32 (current base) | -0.04 | 7/12 | no clear difference | +0.0001 / -0.0002 | 1.00 | below |
| T8 | f-LIF Neocortex | pop LIF (나), tau 4-32 (current base) | -0.23 | 6/12 | no clear difference | +0.0006 / +0.0001 | 1.00 | below |
| T9 | tau matched, memoryless Neocortex | Spikformer(DE) (SF-de) | -0.13 | 8/12 | no clear difference | +0.0005 / +0.0002 | 1.04 | below |
| R1 | pop LIF (나), tau 4-32 (current base) | Spikformer(DE) (SF-de) | +0.20 | 5/12 | no clear difference | -0.0006 / -0.0001 | 1.04 | below |
| R2 | pop LIF (나), tau 4-32 (current base) | tau 4-32, memoryless Neocortex | +0.37 | 3/12 | no clear difference | -0.0011 / -0.0006 | 1.00 | below |

## Per cell (test MSE / MAE, mean of 3 seeds) and Neocortex spike rates

| model | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | 4-cell | energy µJ | vs SpikF paper | Neocortex input % | layer 0 % | layer 1 % (ETTm2) |
|---|---|---|---|---|---|---|---|---|---|---|
| pop LIF (나), tau matched | 0.2885 / 0.3325 | 0.4180 / 0.4340 | 0.1748 / 0.2521 | 0.3995 / 0.3927 | 0.3202 / 0.3528 | 7.98 | +0.0013 / +0.0022 (pass) | 2.194 (1.787 .. 2.735) | 5.476 (4.213 .. 6.573) | 10.269 (9.469 .. 11.077) |
| tau matched, memoryless Neocortex | 0.2874 / 0.3324 | 0.4139 / 0.4316 | 0.1755 / 0.2532 | 0.4000 / 0.3938 | 0.3192 / 0.3528 | 7.98 | +0.0023 / +0.0022 (pass) | 0.417 (0.293 .. 0.699) | 1.382 (1.102 .. 1.957) | 1.661 (1.378 .. 1.882) |
| tau matched, order-shuffled Neocortex | 0.2874 / 0.3327 | 0.4150 / 0.4321 | 0.1750 / 0.2531 | 0.4003 / 0.3940 | 0.3194 / 0.3530 | 7.99 | +0.0021 / +0.0020 (pass) | 2.662 (2.133 .. 3.119) | 7.107 (5.601 .. 9.245) | 12.127 (9.995 .. 14.001) |
| LIF Neocortex | 0.2880 / 0.3332 | 0.4174 / 0.4336 | 0.1755 / 0.2529 | 0.4005 / 0.3936 | 0.3203 / 0.3533 | 8.00 | +0.0012 / +0.0017 (pass) | 3.594 (2.591 .. 4.429) | 6.839 (4.923 .. 8.125) | 11.411 (10.472 .. 12.621) |
| f-LIF Neocortex | 0.2864 / 0.3322 | 0.4167 / 0.4333 | 0.1752 / 0.2527 | 0.4010 / 0.3938 | 0.3198 / 0.3530 | 8.00 | +0.0017 / +0.0020 (pass) | 4.116 (3.275 .. 5.308) | 7.565 (6.170 .. 8.612) | 11.710 (10.853 .. 12.640) |
| pop LIF (나), tau 4-32 (current base) | 0.2887 / 0.3331 | 0.4167 / 0.4330 | 0.1756 / 0.2526 | 0.4005 / 0.3937 | 0.3204 / 0.3531 | 7.98 | +0.0011 / +0.0019 (pass) | 0.036 (0.010 .. 0.104) | 0.274 (0.056 .. 0.638) | 0.611 (0.298 .. 1.168) |
| tau 4-32, memoryless Neocortex | 0.2865 / 0.3315 | 0.4149 / 0.4322 | 0.1751 / 0.2526 | 0.4006 / 0.3936 | 0.3193 / 0.3525 | 7.95 | +0.0022 / +0.0025 (pass) | 0.004 (0.002 .. 0.005) | 0.010 (0.008 .. 0.012) | 0.013 (0.011 .. 0.015) |
| tau 4-32, order-shuffled Neocortex | 0.2883 / 0.3328 | 0.4173 / 0.4334 | 0.1755 / 0.2533 | 0.4000 / 0.3938 | 0.3203 / 0.3533 | 7.98 | +0.0012 / +0.0017 (pass) | 0.058 (0.023 .. 0.097) | 0.411 (0.147 .. 0.587) | 0.465 (0.217 .. 0.617) |
| Spikformer(DE) (SF-de) | 0.2880 / 0.3326 | 0.4150 / 0.4325 | 0.1753 / 0.2532 | 0.4006 / 0.3937 | 0.3197 / 0.3530 | 7.68 | +0.0018 / +0.0020 (pass) | — | — | — |

SpikF references (4-cell): SpikF (paper) 0.3215 / 0.3550, SpikF rerun 0.3222 / 0.3551, SpikF-LIF rerun 0.3199 / 0.3533

Best epoch : best val : epochs run : step (new suite):

- pop LIF (나), tau matched: ETTh2 H96 s42 5:0.310306:16:100/133, ETTh2 H96 s7 4:0.310775:15:100/133, ETTh2 H96 s2026 4:0.310792:15:100/133, ETTh2 H720 s42 3:0.534213:14:93/123, ETTh2 H720 s7 1:0.536129:12:62/123, ETTh2 H720 s2026 5:0.535549:16:123/123, ETTm2 H96 s42 5:0.235781:16:269/538, ETTm2 H96 s7 2:0.235933:13:404/538, ETTm2 H96 s2026 2:0.236423:13:269/538, ETTm2 H720 s42 2:0.359954:13:264/528, ETTm2 H720 s7 0:0.360490:11:396/528, ETTm2 H720 s2026 0:0.360356:11:396/528
- tau matched, memoryless Neocortex: ETTh2 H96 s42 4:0.310240:15:34/133, ETTh2 H96 s7 4:0.310260:15:34/133, ETTh2 H96 s2026 4:0.310307:15:100/133, ETTh2 H720 s42 3:0.535594:14:93/123, ETTh2 H720 s7 4:0.535791:15:123/123, ETTh2 H720 s2026 6:0.535309:17:31/123, ETTm2 H96 s42 5:0.235881:16:269/538, ETTm2 H96 s7 3:0.236206:14:538/538, ETTm2 H96 s2026 2:0.235732:13:269/538, ETTm2 H720 s42 2:0.359348:13:264/528, ETTm2 H720 s7 1:0.359870:12:528/528, ETTm2 H720 s2026 1:0.360195:12:528/528
- tau matched, order-shuffled Neocortex: ETTh2 H96 s42 6:0.309628:17:100/133, ETTh2 H96 s7 4:0.309565:15:34/133, ETTh2 H96 s2026 4:0.310085:15:100/133, ETTh2 H720 s42 3:0.535097:14:93/123, ETTh2 H720 s7 4:0.535790:15:123/123, ETTh2 H720 s2026 5:0.535239:16:123/123, ETTm2 H96 s42 4:0.235412:15:135/538, ETTm2 H96 s7 3:0.235641:14:538/538, ETTm2 H96 s2026 5:0.235685:16:269/538, ETTm2 H720 s42 2:0.359337:13:264/528, ETTm2 H720 s7 1:0.360061:12:528/528, ETTm2 H720 s2026 1:0.360226:12:528/528
- LIF Neocortex: ETTh2 H96 s42 3:0.310901:14:100/133, ETTh2 H96 s7 3:0.310043:14:133/133, ETTh2 H96 s2026 6:0.311251:17:34/133, ETTh2 H720 s42 2:0.535273:13:62/123, ETTh2 H720 s7 1:0.536703:12:62/123, ETTh2 H720 s2026 5:0.535868:16:123/123, ETTm2 H96 s42 4:0.235963:15:135/538, ETTm2 H96 s7 3:0.235920:14:538/538, ETTm2 H96 s2026 2:0.236010:13:269/538, ETTm2 H720 s42 2:0.359492:13:264/528, ETTm2 H720 s7 1:0.360363:12:528/528, ETTm2 H720 s2026 0:0.360404:11:396/528
- f-LIF Neocortex: ETTh2 H96 s42 6:0.310937:17:133/133, ETTh2 H96 s7 3:0.310963:14:133/133, ETTh2 H96 s2026 4:0.310747:15:100/133, ETTh2 H720 s42 3:0.535358:14:93/123, ETTh2 H720 s7 1:0.536328:12:62/123, ETTh2 H720 s2026 5:0.535823:16:123/123, ETTm2 H96 s42 4:0.235757:15:404/538, ETTm2 H96 s7 4:0.235802:15:538/538, ETTm2 H96 s2026 6:0.236121:17:269/538, ETTm2 H720 s42 2:0.359224:13:264/528, ETTm2 H720 s7 1:0.360126:12:528/528, ETTm2 H720 s2026 0:0.360466:11:396/528
- run time (s): pop LIF (나), tau matched 420-1257, tau matched, memoryless Neocortex 527-999, tau matched, order-shuffled Neocortex 588-1253, LIF Neocortex 504-1074, f-LIF Neocortex 391-1387
