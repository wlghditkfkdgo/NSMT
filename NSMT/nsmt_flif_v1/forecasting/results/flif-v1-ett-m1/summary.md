# ETTh1 / ETTm1 order use, order-blind head, learnable tau at other patch / stride (pre-registered reading)

Pre-registered: docs/MODI_PROJECT_LOG.md 2026-12-01. Code sha (all three suites): bda15a523. Reproductions (3, fixed tau, ETTh2 H96 seed 42 at patch / stride 8 / 4, 32 / 8, 32 / 16): string-identical to the stored runs.

## Decisions

- **DA1 order gain (ETTh1 / ETTm1): shown**
- **DA2 memory gain (ETTh1 / ETTm1): not shown**
- **DA3 Neocortex contribution (ETTh1 / ETTm1): not shown**
- **DA secondary ETTh1: order / memory / contribution: not shown / not shown / not shown**
- **DA secondary ETTm1: order / memory / contribution: shown / shown / shown**
- **DB1 order use pays off, order-blind head (ETTm1): shown**
- **DB2 Neocortex contribution, order-blind head (ETTm1): shown**
- **DB1 order use pays off, order-blind head (ETTm2): shown**
- **DB2 Neocortex contribution, order-blind head (ETTm2): shown**
- **DB3 ETTm1 needs the body order more than ETTm2 (descriptive): supported**
- **DC learnable tau at patch / stride 8/4: not adopted**
- **DC learnable tau at patch / stride 16/8: not adopted**
- **DC learnable tau at patch / stride 32/8: not adopted**

## Comparisons (A vs B; R = mean(A / B - 1) of MSE; margin = B - A of the cell means, positive = A better)

| id | cells | A | B | R % | A lower | verdict | margin MSE / MAE | energy A/B | adoption |
|---|---|---|---|---|---|---|---|---|---|
| A1 | ETTh1 + ETTm1 | pop LIF (나) | order-shuffled Neocortex | -0.38 | 9/12 | no clear difference | +0.0015 / +0.0011 | 1.00 | pass |
| A1 | ETTh1 | pop LIF (나) | order-shuffled Neocortex | -0.32 | 4/6 | no clear difference | +0.0013 / +0.0006 | 1.00 | below |
| A1 | ETTm1 | pop LIF (나) | order-shuffled Neocortex | -0.45 | 5/6 | no clear difference | +0.0016 / +0.0016 | 1.00 | pass |
| A1 | ETTh2 + ETTm2 (stored) | pop LIF (나) | order-shuffled Neocortex | +0.04 | 4/12 | no clear difference | -0.0001 / +0.0002 | 1.00 | below |
| A1 | ETTh2 (stored) | pop LIF (나) | order-shuffled Neocortex | -0.00 | 3/6 | no clear difference | +0.0001 / +0.0001 | 1.00 | below |
| A1 | ETTm2 (stored) | pop LIF (나) | order-shuffled Neocortex | +0.09 | 1/6 | no clear difference | -0.0003 / +0.0004 | 1.00 | below |
| A2 | ETTh1 + ETTm1 | pop LIF (나) | memoryless Neocortex | +0.08 | 6/12 | no clear difference | -0.0007 / +0.0002 | 1.01 | below |
| A2 | ETTh1 | pop LIF (나) | memoryless Neocortex | +0.63 | 1/6 | no clear difference | -0.0030 / -0.0007 | 1.01 | below |
| A2 | ETTm1 | pop LIF (나) | memoryless Neocortex | -0.47 | 5/6 | no clear difference | +0.0017 / +0.0012 | 1.01 | pass |
| A2 | ETTh2 + ETTm2 (stored) | pop LIF (나) | memoryless Neocortex | +0.37 | 3/12 | no clear difference | -0.0011 / -0.0006 | 1.00 | below |
| A2 | ETTh2 (stored) | pop LIF (나) | memoryless Neocortex | +0.60 | 1/6 | no clear difference | -0.0020 / -0.0012 | 1.00 | below |
| A2 | ETTm2 (stored) | pop LIF (나) | memoryless Neocortex | +0.13 | 2/6 | no clear difference | -0.0002 / -0.0000 | 1.01 | below |
| A3 | ETTh1 + ETTm1 | pop LIF (나) | Spikformer(DE) | +0.55 | 6/12 | no clear difference | -0.0027 / -0.0005 | 1.04 | below |
| A3 | ETTh1 | pop LIF (나) | Spikformer(DE) | +1.52 | 2/6 | worse | -0.0073 / -0.0024 | 1.05 | below |
| A3 | ETTm1 | pop LIF (나) | Spikformer(DE) | -0.41 | 4/6 | no clear difference | +0.0018 / +0.0013 | 1.04 | pass |
| A3 | ETTh2 + ETTm2 (stored) | pop LIF (나) | Spikformer(DE) | +0.20 | 5/12 | no clear difference | -0.0006 / -0.0001 | 1.04 | below |
| A3 | ETTh2 (stored) | pop LIF (나) | Spikformer(DE) | +0.33 | 2/6 | no clear difference | -0.0012 / -0.0005 | 1.04 | below |
| A3 | ETTm2 (stored) | pop LIF (나) | Spikformer(DE) | +0.07 | 3/6 | no clear difference | -0.0001 / +0.0003 | 1.04 | below |
| A4 | ETTh1 + ETTm1 | order-shuffled Neocortex | memoryless Neocortex | +0.47 | 4/12 | no clear difference | -0.0021 / -0.0009 | 1.01 | below |
| A4 | ETTh1 | order-shuffled Neocortex | memoryless Neocortex | +0.95 | 1/6 | no clear difference | -0.0044 / -0.0014 | 1.01 | below |
| A4 | ETTm1 | order-shuffled Neocortex | memoryless Neocortex | -0.02 | 3/6 | no clear difference | +0.0001 / -0.0004 | 1.01 | below |
| A4 | ETTh2 + ETTm2 (stored) | order-shuffled Neocortex | memoryless Neocortex | +0.33 | 4/12 | no clear difference | -0.0010 / -0.0009 | 1.00 | below |
| A4 | ETTh2 (stored) | order-shuffled Neocortex | memoryless Neocortex | +0.61 | 1/6 | no clear difference | -0.0021 / -0.0013 | 1.00 | below |
| A4 | ETTm2 (stored) | order-shuffled Neocortex | memoryless Neocortex | +0.05 | 3/6 | no clear difference | +0.0001 / -0.0005 | 1.00 | below |
| A5 | ETTh1 + ETTm1 | memoryless Neocortex | Spikformer(DE) | +0.47 | 5/12 | no clear difference | -0.0020 / -0.0008 | 1.03 | below |
| A5 | ETTh1 | memoryless Neocortex | Spikformer(DE) | +0.89 | 2/6 | no clear difference | -0.0042 / -0.0016 | 1.04 | below |
| A5 | ETTm1 | memoryless Neocortex | Spikformer(DE) | +0.06 | 3/6 | no clear difference | +0.0002 / +0.0001 | 1.03 | below |
| A5 | ETTh2 + ETTm2 (stored) | memoryless Neocortex | Spikformer(DE) | -0.17 | 8/12 | no clear difference | +0.0005 / +0.0005 | 1.04 | below |
| A5 | ETTh2 (stored) | memoryless Neocortex | Spikformer(DE) | -0.27 | 4/6 | no clear difference | +0.0008 / +0.0007 | 1.04 | below |
| A5 | ETTm2 (stored) | memoryless Neocortex | Spikformer(DE) | -0.06 | 4/6 | no clear difference | +0.0001 / +0.0004 | 1.04 | below |
| B1 | ETTm1 | pop LIF (나), mean head | order-shuffled Neocortex, mean head | -11.92 | 6/6 | better | +0.0522 / +0.0293 | 1.00 | pass |
| B1 | ETTm2 | pop LIF (나), mean head | order-shuffled Neocortex, mean head | -3.27 | 6/6 | better | +0.0090 / +0.0101 | 1.00 | pass |
| B1 | ETTm1 + ETTm2 | pop LIF (나), mean head | order-shuffled Neocortex, mean head | -7.59 | 12/12 | better | +0.0306 / +0.0197 | 1.00 | pass |
| B2 | ETTm1 | pop LIF (나), mean head | memoryless Neocortex, mean head | -10.80 | 6/6 | better | +0.0469 / +0.0265 | 1.01 | pass |
| B2 | ETTm2 | pop LIF (나), mean head | memoryless Neocortex, mean head | -2.57 | 6/6 | better | +0.0072 / +0.0079 | 1.01 | pass |
| B2 | ETTm1 + ETTm2 | pop LIF (나), mean head | memoryless Neocortex, mean head | -6.69 | 12/12 | better | +0.0271 / +0.0172 | 1.01 | pass |
| B3 | ETTm1 | pop LIF (나), mean head | Spikformer(DE), mean head | -12.65 | 6/6 | better | +0.0558 / +0.0314 | 1.07 | pass |
| B3 | ETTm2 | pop LIF (나), mean head | Spikformer(DE), mean head | -2.84 | 6/6 | better | +0.0079 / +0.0092 | 1.07 | pass |
| B3 | ETTm1 + ETTm2 | pop LIF (나), mean head | Spikformer(DE), mean head | -7.74 | 12/12 | better | +0.0318 / +0.0203 | 1.07 | pass |
| B6 | ETTm1 | order-shuffled Neocortex, mean head | memoryless Neocortex, mean head | +1.45 | 3/6 | no clear difference | -0.0053 / -0.0027 | 1.01 | below |
| B6 | ETTm2 | order-shuffled Neocortex, mean head | memoryless Neocortex, mean head | +0.72 | 0/6 | no clear difference | -0.0017 / -0.0022 | 1.01 | below |
| B6 | ETTm1 + ETTm2 | order-shuffled Neocortex, mean head | memoryless Neocortex, mean head | +1.09 | 3/12 | worse | -0.0035 / -0.0024 | 1.01 | below |
| B4 | ETTm1 | pop LIF (나), mean head | pop LIF (나), flat head | +3.41 | 0/6 | worse | -0.0119 / -0.0130 | 0.53 | below |
| B4 | ETTm2 | pop LIF (나), mean head | pop LIF (나), flat head | +2.41 | 0/6 | worse | -0.0067 / -0.0069 | 0.50 | below |
| B5 | ETTm1 | Spikformer(DE), mean head | Spikformer(DE), flat head | +18.44 | 0/6 | worse | -0.0658 / -0.0431 | 0.51 | below |
| B5 | ETTm2 | Spikformer(DE), mean head | Spikformer(DE), flat head | +5.47 | 0/6 | worse | -0.0146 / -0.0159 | 0.48 | below |
| C 8/4 | ETTh2 + ETTm2 | learnable tau, 8/4 | fixed tau, 8/4 | +0.17 | 6/12 | no clear difference | -0.0006 / -0.0002 | 1.00 | below |
| C 8/4 vs base | ETTh2 + ETTm2 | learnable tau, 8/4 | fixed tau, 32/16 (base) | +0.94 | 1/12 | no clear difference | -0.0032 / -0.0023 | 3.24 | below |
| C 16/8 | ETTh2 + ETTm2 | learnable tau, 16/8 | fixed tau, 16/8 | +0.12 | 8/12 | no clear difference | -0.0004 / -0.0000 | 1.00 | below |
| C 16/8 vs base | ETTh2 + ETTm2 | learnable tau, 16/8 | fixed tau, 32/16 (base) | +0.20 | 4/12 | no clear difference | -0.0008 / -0.0008 | 1.75 | below |
| C 32/8 | ETTh2 + ETTm2 | learnable tau, 32/8 | fixed tau, 32/8 | +0.02 | 5/12 | no clear difference | +0.0001 / -0.0000 | 1.00 | below |
| C 32/8 vs base | ETTh2 + ETTm2 | learnable tau, 32/8 | fixed tau, 32/16 (base) | +0.18 | 4/12 | no clear difference | -0.0007 / -0.0006 | 1.66 | below |
| C 32/16 | ETTh2 + ETTm2 | learnable tau, 32/16 | fixed tau, 32/16 | -0.02 | 6/12 | no clear difference | -0.0001 / -0.0000 | 1.00 | below |
| C 32/16 vs base | ETTh2 + ETTm2 | learnable tau, 32/16 | fixed tau, 32/16 (base) | -0.02 | 6/12 | no clear difference | -0.0001 / -0.0000 | 1.00 | below |

## Per cell (test MSE / MAE, mean of 3 seeds)

### flat head, new

| model | ETTh1 H96 | ETTh1 H720 | ETTm1 H96 | ETTm1 H720 | mean | energy µJ |
|---|---|---|---|---|---|---|
| pop LIF (나) | 0.3842 / 0.3937 | 0.4980 / 0.4692 | 0.3172 / 0.3443 | 0.4708 / 0.4333 | 0.4176 / 0.4101 | 6.06 |
| memoryless Neocortex | 0.3840 / 0.3948 | 0.4922 / 0.4667 | 0.3195 / 0.3462 | 0.4718 / 0.4338 | 0.4169 / 0.4104 | 6.01 |
| order-shuffled Neocortex | 0.3860 / 0.3943 | 0.4990 / 0.4699 | 0.3195 / 0.3467 | 0.4717 / 0.4342 | 0.4190 / 0.4113 | 6.05 |
| Spikformer(DE) | 0.3836 / 0.3942 | 0.4840 / 0.4639 | 0.3178 / 0.3454 | 0.4739 / 0.4348 | 0.4148 / 0.4096 | 5.82 |
| SpikF (paper) | 0.3790 / 0.3910 | 0.4740 / 0.4590 | 0.3170 / 0.3450 | 0.4610 / 0.4300 | 0.4078 / 0.4062 | — |

### flat head, stored

| model | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | mean | energy µJ |
|---|---|---|---|---|---|---|
| pop LIF (나) | 0.2887 / 0.3331 | 0.4167 / 0.4330 | 0.1756 / 0.2526 | 0.4005 / 0.3937 | 0.3204 / 0.3531 | 7.98 |
| memoryless Neocortex | 0.2865 / 0.3315 | 0.4149 / 0.4322 | 0.1751 / 0.2526 | 0.4006 / 0.3936 | 0.3193 / 0.3525 | 7.95 |
| order-shuffled Neocortex | 0.2883 / 0.3328 | 0.4173 / 0.4334 | 0.1755 / 0.2533 | 0.4000 / 0.3938 | 0.3203 / 0.3533 | 7.98 |
| Spikformer(DE) | 0.2880 / 0.3326 | 0.4150 / 0.4325 | 0.1753 / 0.2532 | 0.4006 / 0.3937 | 0.3197 / 0.3530 | 7.68 |
| SpikF (paper) | 0.2900 / 0.3360 | 0.4160 / 0.4360 | 0.1750 / 0.2510 | 0.4050 / 0.3970 | 0.3215 / 0.3550 | — |

### mean head, new

| model | ETTm1 H96 | ETTm1 H720 | ETTm2 H96 | ETTm2 H720 | mean | energy µJ |
|---|---|---|---|---|---|---|
| pop LIF (나) | 0.3344 / 0.3605 | 0.4774 / 0.4431 | 0.1802 / 0.2591 | 0.4092 / 0.4011 | 0.3503 / 0.3660 | 4.15 |
| memoryless Neocortex | 0.3886 / 0.3915 | 0.5170 / 0.4652 | 0.1859 / 0.2667 | 0.4181 / 0.4093 | 0.3774 / 0.3832 | 4.10 |
| order-shuffled Neocortex | 0.4015 / 0.3976 | 0.5147 / 0.4646 | 0.1879 / 0.2700 | 0.4194 / 0.4103 | 0.3809 / 0.3856 | 4.15 |
| Spikformer(DE) | 0.4056 / 0.4008 | 0.5177 / 0.4657 | 0.1867 / 0.2686 | 0.4185 / 0.4101 | 0.3821 / 0.3863 | 3.87 |

### learnable tau (ETTh2 / ETTm2)

| model | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | mean | energy µJ |
|---|---|---|---|---|---|---|
| ltau 8/4 | 0.2896 / 0.3344 | 0.4237 / 0.4381 | 0.1772 / 0.2537 | 0.4038 / 0.3954 | 0.3236 / 0.3554 | 25.90 |
| fixed 8/4 | 0.2912 / 0.3352 | 0.4208 / 0.4371 | 0.1763 / 0.2530 | 0.4037 / 0.3954 | 0.3230 / 0.3552 | 25.90 |
| ltau 16/8 | 0.2900 / 0.3343 | 0.4178 / 0.4341 | 0.1754 / 0.2522 | 0.4014 / 0.3950 | 0.3211 / 0.3539 | 13.96 |
| fixed 16/8 | 0.2895 / 0.3338 | 0.4163 / 0.4337 | 0.1752 / 0.2525 | 0.4020 / 0.3954 | 0.3208 / 0.3539 | 13.96 |
| ltau 32/8 | 0.2895 / 0.3338 | 0.4193 / 0.4344 | 0.1753 / 0.2531 | 0.4003 / 0.3935 | 0.3211 / 0.3537 | 13.27 |
| fixed 32/8 | 0.2888 / 0.3330 | 0.4201 / 0.4350 | 0.1750 / 0.2533 | 0.4010 / 0.3934 | 0.3212 / 0.3537 | 13.27 |
| ltau 32/16 | 0.2884 / 0.3330 | 0.4179 / 0.4340 | 0.1751 / 0.2523 | 0.4005 / 0.3931 | 0.3205 / 0.3531 | 7.98 |
| fixed 32/16 | 0.2887 / 0.3331 | 0.4167 / 0.4330 | 0.1756 / 0.2526 | 0.4005 / 0.3937 | 0.3204 / 0.3531 | 7.98 |

## Neocortex spike rates % (mean, min .. max over runs)

| model | input | layer 0 | layer 1 |
|---|---|---|---|
| A base | 0.12 (0.03 .. 0.30) | 0.48 (0.19 .. 0.77) | 0.51 (0.16 .. 1.15) |
| A nml | 0.00 (0.00 .. 0.00) | 0.00 (0.00 .. 0.02) | 0.01 (0.00 .. 0.02) |
| A nshuf | 0.04 (0.01 .. 0.11) | 0.31 (0.11 .. 0.48) | 0.32 (0.11 .. 0.61) |
| B base | 3.22 (0.95 .. 4.95) | 8.48 (4.03 .. 12.17) | 22.98 (10.55 .. 33.88) |
| B nml | 0.05 (0.00 .. 0.28) | 0.23 (0.01 .. 0.92) | 0.05 (0.01 .. 0.15) |
| B nshuf | 0.42 (0.05 .. 1.06) | 1.21 (0.66 .. 2.08) | 0.83 (0.10 .. 2.47) |
| C ltau 8/4 | 1.31 (0.55 .. 2.31) | 3.97 (2.32 .. 7.05) | 9.55 (7.26 .. 12.91) |
| C ltau 16/8 | 0.35 (0.17 .. 0.63) | 2.05 (1.28 .. 3.22) | 4.39 (2.72 .. 6.82) |
| C ltau 32/8 | 0.28 (0.12 .. 0.45) | 1.70 (1.06 .. 2.62) | 3.18 (2.01 .. 3.81) |

## Learned time constants (part C; tau = 1 + exp(rho); runs / units = the checkpoints and units behind each row: ETTh2 has one Neocortex layer, so layer 1 rows come from the 6 ETTm2 runs only)

| point | Neocortex neuron | tau | runs | units | initial | median | 10 % .. 90 % | units shorter by > 10 % | longer by > 10 % |
|---|---|---|---|---|---|---|---|---|---|
| 8/4 | input | branch 0 | 12 | 768 | 4 | 4.000 | 3.899 .. 4.083 | 0.4 % | 0.5 % |
| 8/4 | input | branch 1 | 12 | 768 | 8 | 8.001 | 7.745 .. 8.141 | 0.4 % | 0.0 % |
| 8/4 | input | branch 2 | 12 | 768 | 16 | 15.995 | 15.443 .. 16.254 | 1.2 % | 0.0 % |
| 8/4 | input | branch 3 | 12 | 768 | 32 | 31.974 | 30.899 .. 32.469 | 1.0 % | 0.0 % |
| 8/4 | input | soma | 12 | 768 | 2 | 1.998 | 1.951 .. 2.017 | 0.0 % | 0.0 % |
| 8/4 | layer 0 | branch 0 | 12 | 768 | 4 | 3.996 | 3.925 .. 4.113 | 0.1 % | 2.5 % |
| 8/4 | layer 0 | branch 1 | 12 | 768 | 8 | 7.987 | 7.754 .. 8.176 | 0.3 % | 0.4 % |
| 8/4 | layer 0 | branch 2 | 12 | 768 | 16 | 15.964 | 15.395 .. 16.260 | 0.5 % | 0.0 % |
| 8/4 | layer 0 | branch 3 | 12 | 768 | 32 | 31.916 | 30.629 .. 32.534 | 1.6 % | 0.0 % |
| 8/4 | layer 0 | soma | 12 | 768 | 2 | 1.996 | 1.957 .. 2.015 | 0.0 % | 0.0 % |
| 8/4 | layer 1 | branch 0 | 6 | 384 | 4 | 4.013 | 3.884 .. 4.178 | 0.3 % | 2.1 % |
| 8/4 | layer 1 | branch 1 | 6 | 384 | 8 | 8.002 | 7.698 .. 8.339 | 1.0 % | 3.4 % |
| 8/4 | layer 1 | branch 2 | 6 | 384 | 16 | 15.957 | 14.704 .. 16.401 | 6.8 % | 0.3 % |
| 8/4 | layer 1 | branch 3 | 6 | 384 | 32 | 31.840 | 29.573 .. 32.590 | 6.0 % | 0.3 % |
| 8/4 | layer 1 | soma | 6 | 384 | 2 | 1.998 | 1.920 .. 2.022 | 0.3 % | 0.0 % |
| 16/8 | input | branch 0 | 12 | 768 | 4 | 3.987 | 3.817 .. 4.046 | 1.4 % | 0.0 % |
| 16/8 | input | branch 1 | 12 | 768 | 8 | 7.960 | 7.592 .. 8.108 | 1.2 % | 0.1 % |
| 16/8 | input | branch 2 | 12 | 768 | 16 | 15.904 | 15.121 .. 16.232 | 1.4 % | 0.1 % |
| 16/8 | input | branch 3 | 12 | 768 | 32 | 31.793 | 30.226 .. 32.472 | 1.8 % | 0.1 % |
| 16/8 | input | soma | 12 | 768 | 2 | 1.995 | 1.940 .. 2.016 | 0.1 % | 0.0 % |
| 16/8 | layer 0 | branch 0 | 12 | 768 | 4 | 3.991 | 3.817 .. 4.076 | 1.2 % | 0.0 % |
| 16/8 | layer 0 | branch 1 | 12 | 768 | 8 | 7.973 | 7.618 .. 8.150 | 2.0 % | 0.0 % |
| 16/8 | layer 0 | branch 2 | 12 | 768 | 16 | 15.950 | 15.216 .. 16.329 | 2.3 % | 0.0 % |
| 16/8 | layer 0 | branch 3 | 12 | 768 | 32 | 31.917 | 30.427 .. 32.718 | 2.6 % | 0.0 % |
| 16/8 | layer 0 | soma | 12 | 768 | 2 | 1.997 | 1.950 .. 2.022 | 0.1 % | 0.0 % |
| 16/8 | layer 1 | branch 0 | 6 | 384 | 4 | 4.016 | 3.876 .. 4.202 | 0.8 % | 2.6 % |
| 16/8 | layer 1 | branch 1 | 6 | 384 | 8 | 8.009 | 7.596 .. 8.334 | 1.8 % | 1.8 % |
| 16/8 | layer 1 | branch 2 | 6 | 384 | 16 | 15.892 | 14.866 .. 16.439 | 4.4 % | 0.0 % |
| 16/8 | layer 1 | branch 3 | 6 | 384 | 32 | 31.741 | 29.747 .. 33.039 | 5.5 % | 0.5 % |
| 16/8 | layer 1 | soma | 6 | 384 | 2 | 1.996 | 1.932 .. 2.037 | 0.0 % | 0.0 % |
| 32/8 | input | branch 0 | 12 | 768 | 4 | 3.997 | 3.917 .. 4.057 | 0.0 % | 0.0 % |
| 32/8 | input | branch 1 | 12 | 768 | 8 | 7.997 | 7.810 .. 8.125 | 0.0 % | 0.0 % |
| 32/8 | input | branch 2 | 12 | 768 | 16 | 16.000 | 15.588 .. 16.265 | 0.0 % | 0.0 % |
| 32/8 | input | branch 3 | 12 | 768 | 32 | 32.004 | 31.157 .. 32.532 | 0.0 % | 0.0 % |
| 32/8 | input | soma | 12 | 768 | 2 | 1.999 | 1.972 .. 2.020 | 0.0 % | 0.0 % |
| 32/8 | layer 0 | branch 0 | 12 | 768 | 4 | 3.992 | 3.905 .. 4.055 | 0.0 % | 0.0 % |
| 32/8 | layer 0 | branch 1 | 12 | 768 | 8 | 7.988 | 7.784 .. 8.136 | 0.1 % | 0.0 % |
| 32/8 | layer 0 | branch 2 | 12 | 768 | 16 | 15.978 | 15.553 .. 16.254 | 0.3 % | 0.0 % |
| 32/8 | layer 0 | branch 3 | 12 | 768 | 32 | 31.959 | 31.052 .. 32.535 | 0.3 % | 0.0 % |
| 32/8 | layer 0 | soma | 12 | 768 | 2 | 1.998 | 1.971 .. 2.019 | 0.0 % | 0.0 % |
| 32/8 | layer 1 | branch 0 | 6 | 384 | 4 | 4.006 | 3.924 .. 4.110 | 0.0 % | 0.0 % |
| 32/8 | layer 1 | branch 1 | 6 | 384 | 8 | 8.002 | 7.759 .. 8.182 | 0.0 % | 0.0 % |
| 32/8 | layer 1 | branch 2 | 6 | 384 | 16 | 16.000 | 15.423 .. 16.313 | 1.0 % | 0.0 % |
| 32/8 | layer 1 | branch 3 | 6 | 384 | 32 | 31.988 | 30.714 .. 32.738 | 1.6 % | 0.0 % |
| 32/8 | layer 1 | soma | 6 | 384 | 2 | 2.000 | 1.958 .. 2.027 | 0.0 % | 0.0 % |
| 32/16 | input | branch 0 | 12 | 768 | 4 | 3.978 | 3.805 .. 4.054 | 1.7 % | 0.1 % |
| 32/16 | input | branch 1 | 12 | 768 | 8 | 7.940 | 7.508 .. 8.120 | 3.8 % | 0.3 % |
| 32/16 | input | branch 2 | 12 | 768 | 16 | 15.866 | 14.923 .. 16.247 | 5.5 % | 0.5 % |
| 32/16 | input | branch 3 | 12 | 768 | 32 | 31.721 | 29.755 .. 32.511 | 6.4 % | 0.5 % |
| 32/16 | input | soma | 12 | 768 | 2 | 1.994 | 1.938 .. 2.018 | 0.1 % | 0.0 % |
| 32/16 | layer 0 | branch 0 | 12 | 768 | 4 | 3.998 | 3.899 .. 4.081 | 0.3 % | 0.0 % |
| 32/16 | layer 0 | branch 1 | 12 | 768 | 8 | 7.985 | 7.735 .. 8.199 | 1.0 % | 0.0 % |
| 32/16 | layer 0 | branch 2 | 12 | 768 | 16 | 15.980 | 15.465 .. 16.482 | 1.8 % | 0.1 % |
| 32/16 | layer 0 | branch 3 | 12 | 768 | 32 | 31.977 | 30.829 .. 33.018 | 2.3 % | 0.3 % |
| 32/16 | layer 0 | soma | 12 | 768 | 2 | 2.000 | 1.968 .. 2.029 | 0.0 % | 0.0 % |
| 32/16 | layer 1 | branch 0 | 6 | 384 | 4 | 4.025 | 3.890 .. 4.225 | 0.0 % | 3.6 % |
| 32/16 | layer 1 | branch 1 | 6 | 384 | 8 | 8.053 | 7.808 .. 8.480 | 0.0 % | 7.3 % |
| 32/16 | layer 1 | branch 2 | 6 | 384 | 16 | 16.037 | 15.663 .. 16.623 | 0.3 % | 0.8 % |
| 32/16 | layer 1 | branch 3 | 6 | 384 | 32 | 31.956 | 30.402 .. 33.141 | 2.9 % | 0.3 % |
| 32/16 | layer 1 | soma | 6 | 384 | 2 | 2.009 | 1.968 .. 2.061 | 0.0 % | 0.3 % |

Reliance (no training): see flif-v1-ett-m1-order.md

Best epoch : best val : epochs run : step, run time (new suites):

- A base: time 778-2229 s; ETTh1 H720 s2026 4:0.850804:15:93/123, ETTh1 H720 s42 3:0.850822:14:93/123, ETTh1 H720 s7 11:0.850039:22:93/123, ETTh1 H96 s2026 20:0.547807:31:34/133, ETTh1 H96 s42 9:0.548801:20:100/133, ETTh1 H96 s7 14:0.547640:25:34/133, ETTm1 H720 s2026 5:0.648921:16:396/528, ETTm1 H720 s42 3:0.648356:14:132/528, ETTm1 H720 s7 8:0.649318:19:396/528, ETTm1 H96 s2026 4:0.398269:15:269/538, ETTm1 H96 s42 4:0.395833:15:269/538, ETTm1 H96 s7 2:0.396998:13:538/538
- B base: time 1466-3918 s; ETTm1 H720 s2026 24:0.655169:35:132/528, ETTm1 H720 s42 17:0.653787:28:396/528, ETTm1 H720 s7 15:0.656120:26:264/528, ETTm1 H96 s2026 15:0.411449:26:135/538, ETTm1 H96 s42 16:0.411469:27:404/538, ETTm1 H96 s7 19:0.410456:30:269/538, ETTm2 H720 s2026 5:0.366081:16:528/528, ETTm2 H720 s42 8:0.368239:19:264/528, ETTm2 H720 s7 5:0.366019:16:264/528, ETTm2 H96 s2026 13:0.243398:24:269/538, ETTm2 H96 s42 16:0.242533:27:269/538, ETTm2 H96 s7 13:0.242623:24:135/538
- A nml: time 696-1751 s; ETTh1 H720 s2026 3:0.849599:14:123/123, ETTh1 H720 s42 3:0.849625:14:93/123, ETTh1 H720 s7 3:0.849731:14:123/123, ETTh1 H96 s2026 16:0.548586:27:133/133, ETTh1 H96 s42 10:0.548396:21:34/133, ETTh1 H96 s7 14:0.547667:25:34/133, ETTm1 H720 s2026 1:0.650266:12:396/528, ETTm1 H720 s42 6:0.648977:17:264/528, ETTm1 H720 s7 4:0.647839:15:132/528, ETTm1 H96 s2026 0:0.398343:11:538/538, ETTm1 H96 s42 4:0.397628:15:269/538, ETTm1 H96 s7 1:0.397249:12:404/538
- B nml: time 1391-3484 s; ETTm1 H720 s2026 30:0.671586:41:396/528, ETTm1 H720 s42 25:0.672967:36:132/528, ETTm1 H720 s7 25:0.673738:36:396/528, ETTm1 H96 s2026 32:0.433814:43:538/538, ETTm1 H96 s42 28:0.436363:39:269/538, ETTm1 H96 s7 30:0.436932:41:404/538, ETTm2 H720 s2026 5:0.374880:16:528/528, ETTm2 H720 s42 5:0.374841:16:396/528, ETTm2 H720 s7 7:0.374775:18:264/528, ETTm2 H96 s2026 18:0.250200:29:269/538, ETTm2 H96 s42 20:0.250160:31:135/538, ETTm2 H96 s7 23:0.248381:34:135/538
- A nshuf: time 832-1826 s; ETTh1 H720 s2026 3:0.851485:14:123/123, ETTh1 H720 s42 4:0.850554:15:123/123, ETTh1 H720 s7 4:0.850655:15:93/123, ETTh1 H96 s2026 20:0.548557:31:34/133, ETTh1 H96 s42 16:0.547701:27:100/133, ETTh1 H96 s7 14:0.548566:25:34/133, ETTm1 H720 s2026 2:0.649661:13:132/528, ETTm1 H720 s42 6:0.649923:17:528/528, ETTm1 H720 s7 4:0.648927:15:528/528, ETTm1 H96 s2026 2:0.399144:13:269/538, ETTm1 H96 s42 4:0.399125:15:269/538, ETTm1 H96 s7 1:0.399936:12:404/538
- B nshuf: time 3239-6186 s; ETTm1 H720 s2026 44:0.671107:50:396/528, ETTm1 H720 s42 34:0.672595:45:396/528, ETTm1 H720 s7 38:0.671147:49:132/528, ETTm1 H96 s2026 32:0.447889:43:538/538, ETTm1 H96 s42 39:0.434534:50:269/538, ETTm1 H96 s7 49:0.438738:50:269/538, ETTm2 H720 s2026 7:0.375827:18:528/528, ETTm2 H720 s42 9:0.375705:20:264/528, ETTm2 H720 s7 7:0.374576:18:528/528, ETTm2 H96 s2026 22:0.252333:33:135/538, ETTm2 H96 s42 21:0.252960:32:404/538, ETTm2 H96 s7 22:0.251177:33:269/538
- A sf: time 706-1384 s; ETTh1 H720 s2026 3:0.849115:14:123/123, ETTh1 H720 s42 4:0.850628:15:93/123, ETTh1 H720 s7 3:0.850018:14:123/123, ETTh1 H96 s2026 7:0.550456:18:100/133, ETTh1 H96 s42 8:0.548593:19:100/133, ETTh1 H96 s7 14:0.547672:25:34/133, ETTm1 H720 s2026 3:0.649299:14:396/528, ETTm1 H720 s42 2:0.649340:13:528/528, ETTm1 H720 s7 4:0.649353:15:528/528, ETTm1 H96 s2026 3:0.400372:14:538/538, ETTm1 H96 s42 4:0.400966:15:404/538, ETTm1 H96 s7 1:0.399253:12:404/538
- B sf: time 2153-7294 s; ETTm1 H720 s2026 23:0.673565:34:528/528, ETTm1 H720 s42 42:0.671208:50:396/528, ETTm1 H720 s7 24:0.675163:35:528/528, ETTm1 H96 s2026 34:0.441791:45:135/538, ETTm1 H96 s42 31:0.441152:42:538/538, ETTm1 H96 s7 25:0.446656:36:538/538, ETTm2 H720 s2026 7:0.375339:18:528/528, ETTm2 H720 s42 6:0.374674:17:264/528, ETTm2 H720 s7 8:0.375279:19:528/528, ETTm2 H96 s2026 23:0.250439:34:538/538, ETTm2 H96 s42 34:0.250021:45:269/538, ETTm2 H96 s7 21:0.250409:32:269/538
- C ltau 8/4: time 730-3036 s; ETTh2 H720 s2026 2:0.538993:13:31/123, ETTh2 H720 s42 0:0.535204:11:93/123, ETTh2 H720 s7 1:0.533757:12:62/123, ETTh2 H96 s2026 2:0.311193:13:100/133, ETTh2 H96 s42 1:0.312565:12:133/133, ETTh2 H96 s7 1:0.311465:12:34/133, ETTm2 H720 s2026 0:0.361588:11:396/528, ETTm2 H720 s42 0:0.361701:11:264/528, ETTm2 H720 s7 0:0.361361:11:396/528, ETTm2 H96 s2026 5:0.237896:16:269/538, ETTm2 H96 s42 4:0.237086:15:135/538, ETTm2 H96 s7 3:0.237200:14:538/538
- C ltau 16/8: time 731-3422 s; ETTh2 H720 s2026 2:0.537796:13:93/123, ETTh2 H720 s42 2:0.535619:13:62/123, ETTh2 H720 s7 1:0.533840:12:62/123, ETTh2 H96 s2026 4:0.310185:15:100/133, ETTh2 H96 s42 2:0.310259:13:100/133, ETTh2 H96 s7 2:0.309190:13:100/133, ETTm2 H720 s2026 1:0.359940:12:528/528, ETTm2 H720 s42 2:0.360376:13:264/528, ETTm2 H720 s7 1:0.359951:12:528/528, ETTm2 H96 s2026 6:0.236351:17:269/538, ETTm2 H96 s42 4:0.236183:15:135/538, ETTm2 H96 s7 6:0.236251:17:538/538
- C ltau 32/8: time 690-2722 s; ETTh2 H720 s2026 3:0.536945:14:93/123, ETTh2 H720 s42 2:0.535104:13:62/123, ETTh2 H720 s7 1:0.533125:12:62/123, ETTh2 H96 s2026 2:0.310135:13:100/133, ETTh2 H96 s42 2:0.309721:13:100/133, ETTh2 H96 s7 2:0.310280:13:100/133, ETTm2 H720 s2026 1:0.360300:12:528/528, ETTm2 H720 s42 0:0.359694:11:528/528, ETTm2 H720 s7 0:0.359653:11:396/528, ETTm2 H96 s2026 2:0.236311:13:269/538, ETTm2 H96 s42 4:0.235664:15:269/538, ETTm2 H96 s7 2:0.236120:13:404/538
