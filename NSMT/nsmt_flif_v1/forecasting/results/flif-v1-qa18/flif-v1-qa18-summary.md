# qa18: patch 32 with more tokens (stride 16 / 8 / 4 / 2 / 1) and SpikF temporal synchronization alone, ETT input 96 (sha 8633c526a)

Gates PASS: 3 rows, seed 42, each = its stored row in every field but time_s / sha / dir (G:F8:ETTh2:96, G:D8:ETTh2:96, G:F32s32:ETTh2:96). 144 new rows read; 144 run folders checked; data sha256 = registered.

Rule (12 pairs = ETTh2 / ETTm2 x H96 / H720 x 3 seeds): better = R <= -1 % and >= 8 / 12 lower; bar = 4-cell mean margins of MSE and MAE >= 0.001 and energy <= 1.5x; efficiency = R <= +0.5 %, >= 8 / 12 with r <= +1 %, energy <= 0.70x. A label that flips within the output rounding, or any label of a comparison with a collapsed run, is shown as withheld.

## PS: patch 32, stride S (tokens 6 / 10 / 18 / 34 / 66) vs the final recipe P8 / S4 (24 tokens)

| comparison | r per pair (%) | R (%) | A lower | verdict | margin MSE / MAE | margin >= 0.001 | energy (<= 1.5x) | bar | efficiency (worst cell R) | withheld |
|---|---|---|---|---|---|---|---|---|---|---|
| T1 F32/S16 (6 tok) - F8 | -0.16 / -0.54 / +0.70 / -1.09 / -2.15 / +1.92 / -0.15 / -0.38 / +0.25 / -0.44 / +0.35 / -0.67 | -0.20 | 8 / 12 | no clear difference | +0.0008 / +0.0003 | not met | 0.310x (<= 1.5x) | below | met (worst ETTh2 H96 +0.00 %) | - |
| T1 F32/S8 (10 tok) - F8 | +0.89 / +0.08 / +0.97 / -0.97 / -1.43 / +2.28 / -0.36 / -0.80 / -0.24 / -0.19 / -0.15 / -0.01 | +0.01 | 8 / 12 | no clear difference | -0.0001 / -0.0002 | not met | 0.513x (<= 1.5x) | below | met (worst ETTh2 H96 +0.65 %) | - |
| T1 F32/S4 (18 tok) - F8 | +2.37 / +1.21 / +3.34 / -1.10 / -0.46 / +3.65 / -1.03 / -0.38 / -0.27 / -0.52 / -0.12 / -0.37 | +0.53 | 8 / 12 | no clear difference | -0.0018 / -0.0009 | not met | 0.917x (<= 1.5x) | below | not met (worst ETTh2 H96 +2.30 %) | - |
| T1 F32/S2 (34 tok) - F8 | +0.30 / +0.51 / +0.36 / -0.78 / +0.32 / +4.12 / -1.12 / -0.99 / -0.70 / -0.32 / +0.52 / +0.29 | +0.21 | 5 / 12 | no clear difference | -0.0013 / -0.0011 | not met | 1.722x (> 1.5x) | below | not met (worst ETTh2 H720 +1.22 %) | - |
| T1 F32/S1 (66 tok) - F8 | +3.30 / -0.49 / +4.08 / +1.22 / -1.81 / +5.69 / -0.62 / -0.03 / -0.26 / -0.69 / +0.24 / +0.41 | +0.92 | 6 / 12 | no clear difference | -0.0032 / -0.0029 | not met | 3.340x (> 1.5x) | below | not met (worst ETTh2 H96 +2.30 %) | - |
| T2 F32/S16 - D32/S16 (6 tok) | +1.79 / +0.85 / +0.07 / -0.02 / +0.70 / +0.51 / -0.08 / -0.48 / -0.52 / -0.49 / -0.36 / -0.65 | +0.11 | 7 / 12 | no clear difference | -0.0004 / +0.0002 | not met | 1.031x (<= 1.5x) | below | - | - |
| T2 F32/S8 - D32/S8 (10 tok) | +1.32 / +1.17 / +0.84 / +0.32 / -0.15 / +0.91 / -0.57 / -0.78 / -0.17 / -0.38 / -0.30 / -0.26 | +0.16 | 7 / 12 | no clear difference | -0.0006 / -0.0002 | not met | 1.036x (<= 1.5x) | below | - | - |
| T2 F32/S4 - D32/S4 (18 tok) | +4.11 / +0.38 / +5.30 / -0.86 / +0.16 / -0.31 / -0.29 / -0.51 / -0.49 / +0.09 / -0.35 / -0.20 | +0.59 | 7 / 12 | no clear difference | -0.0016 / -0.0008 | not met | 1.039x (<= 1.5x) | below | - | - |
| T2 F32/S2 - D32/S2 (34 tok) | +0.02 / +0.73 / +0.47 / +0.23 / -0.17 / -0.12 / -0.58 / -0.72 / +0.18 / -0.57 / -0.03 / +0.20 | -0.03 | 6 / 12 | no clear difference | +0.0000 / +0.0003 | not met | 1.041x (<= 1.5x) | below | - | - |
| T2 F32/S1 - D32/S1 (66 tok) | +2.68 / +1.81 / +4.41 / +1.70 / -1.27 / -0.39 / +0.19 / -0.07 / +0.06 / -0.66 / -0.17 / +0.14 | +0.70 | 5 / 12 | no clear difference | -0.0019 / -0.0013 | not met | 1.046x (<= 1.5x) | below | - | - |
| T3 D32/S16 (6 tok) - D8 (report) | +0.94 / -0.93 / +1.04 / -0.22 / -3.03 / -0.89 / +0.54 / +0.94 / +1.68 / -0.14 / +0.02 / -0.14 | -0.02 | 6 / 12 | no clear difference | +0.0008 / +0.0001 | not met | 0.300x (<= 1.5x) | below | met (worst ETTm2 H96 +1.05 %) | - |
| T3 D32/S8 (10 tok) - D8 (report) | +2.47 / -0.62 / +0.53 / -0.44 / -1.49 / -0.94 / +0.82 / +0.82 / +0.83 / -0.00 / -0.54 / +0.13 | +0.13 | 6 / 12 | no clear difference | +0.0002 / +0.0000 | not met | 0.493x (<= 1.5x) | below | met (worst ETTm2 H96 +0.83 %) | - |
| T3 D32/S4 (18 tok) - D8 (report) | +1.19 / +1.28 / -1.47 / +0.62 / -0.83 / +1.61 / -0.14 / +0.97 / +1.13 / -0.80 / -0.46 / -0.30 | +0.23 | 6 / 12 | no clear difference | -0.0005 / -0.0001 | not met | 0.880x (<= 1.5x) | below | not met (worst ETTm2 H96 +0.65 %) | - |
| T3 D32/S2 (34 tok) - D8 (report) | +3.19 / +0.24 / +0.30 / -0.16 / +0.28 / +1.88 / +0.06 / +0.57 / +0.02 / +0.05 / -0.14 / -0.04 | +0.52 | 3 / 12 | no clear difference | -0.0016 / -0.0013 | not met | 1.649x (> 1.5x) | below | not met (worst ETTh2 H96 +1.24 %) | - |
| T3 D32/S1 (66 tok) - D8 (report) | +3.53 / -1.81 / +0.09 / +0.38 / -0.76 / +3.70 / -0.21 / +0.88 / +0.58 / -0.22 / -0.28 / +0.14 | +0.50 | 5 / 12 | no clear difference | -0.0016 / -0.0016 | not met | 3.181x (> 1.5x) | below | not met (worst ETTh2 H720 +1.11 %) | - |
| F32/S32 - F8 (qa17, report) | +0.01 / +0.55 / +1.15 / -1.98 / -1.87 / +2.78 / +0.37 / +0.16 / +0.56 / -0.51 / +0.36 / -0.12 | +0.12 | 4 / 12 | no clear difference | -0.0001 / -0.0008 | not met | 0.208x (<= 1.5x) | below | met (worst ETTh2 H96 +0.57 %) | - |
| F32/S32 - D32/S32 (qa17, report) | +0.64 / +1.09 / +0.11 / +0.11 / +0.64 / +0.63 / -0.20 / -0.66 / -0.21 / -0.55 / -0.49 / -0.17 | +0.08 | 6 / 12 | no clear difference | -0.0004 / +0.0000 | not met | 1.031x (<= 1.5x) | below | - | - |
| F8 - D8 (report) | +2.90 / +0.46 / +0.41 / +0.86 / -0.21 / -2.27 / +0.61 / +0.84 / +0.90 / -0.19 / -0.69 / -0.13 | +0.29 | 5 / 12 | no clear difference | -0.0003 / -0.0000 | not met | 0.997x (<= 1.5x) | below | - | - |
| F32/S16 - F32/S32 (report) | -0.17 / -1.09 / -0.44 / +0.91 / -0.29 / -0.84 / -0.51 / -0.54 / -0.31 / +0.07 / -0.00 / -0.55 | -0.31 | 10 / 12 | no clear difference | +0.0009 / +0.0011 | not met | 1.491x (<= 1.5x) | below | - | - |
| F32/S8 - F32/S32 (report) | +0.88 / -0.47 / -0.18 / +1.03 / +0.44 / -0.48 / -0.72 / -0.96 / -0.79 / +0.32 / -0.51 / +0.11 | -0.11 | 7 / 12 | no clear difference | -0.0000 / +0.0006 | not met | 2.464x (> 1.5x) | below | - | - |
| F32/S4 - F32/S32 (report) | +2.36 / +0.65 / +2.16 / +0.90 / +1.44 / +0.85 / -1.39 / -0.54 / -0.82 / -0.00 / -0.48 / -0.25 | +0.41 | 6 / 12 | no clear difference | -0.0017 / -0.0001 | not met | 4.407x (> 1.5x) | below | - | - |
| F32/S2 - F32/S32 (report) | +0.28 / -0.04 / -0.77 / +1.22 / +2.23 / +1.31 / -1.48 / -1.15 / -1.25 / +0.19 / +0.17 / +0.41 | +0.09 | 5 / 12 | no clear difference | -0.0012 / -0.0003 | not met | 8.274x (> 1.5x) | below | - | - |
| F32/S1 - F32/S32 (report) | +3.29 / -1.04 / +2.90 / +3.26 / +0.05 / +2.83 / -0.99 / -0.19 / -0.81 / -0.17 / -0.12 / +0.53 | +0.80 | 6 / 12 | no clear difference | -0.0032 / -0.0022 | not met | 16.050x (> 1.5x) | below | - | - |

validation-loss ratio F32/S - F8 (%): S16 +0.185, S8 -0.113, S4 -0.080, S2 +0.064, S1 +0.419
trend (report): tokens [6, 10, 18, 34, 66]; R(T1) [-0.2, 0.01, 0.53, 0.21, 0.92]; R(T2) [0.11, 0.16, 0.59, -0.03, 0.7]; energy(T1) [0.31, 0.513, 0.917, 1.722, 3.34]; Spearman(tokens, R T1) +0.90, (tokens, R T2) +0.40
Neocortex firing rate (rho_neo, 12-run mean): F32s16 0.0063, F32s8 0.0190, F32s4 0.0403, F32s2 0.0787, F32s1 0.1268, F32s32 0.0028, F8 0.0397

candidacy per stride: S16 not eligible, S8 not eligible, S4 not eligible, S2 not eligible, S1 not eligible

item 3 label: no eligible adoption candidate -> keep P8 / S4; efficiency criterion met at S16, S8 (comparable accuracy at <= 0.70x energy; no accuracy claim)

Neocortex at the same tokens: F not clearly better than D at any patch-32 stride

collapsed runs: none

### per cell (report, 3 seeds)

| comparison | r per pair (%) | R (%) | A lower | verdict | margin MSE / MAE | margin >= 0.001 | energy (<= 1.5x) | bar | efficiency (worst cell R) | withheld |
|---|---|---|---|---|---|---|---|---|---|---|
| T1 S16 ETTh2 H96 | -0.16 / -0.54 / +0.70 | +0.00 | 2 / 3 | no clear difference | +0.0000 / -0.0011 | not met | 0.398x (<= 1.5x) | below | - | - |
| T1 S16 ETTh2 H720 | -1.09 / -2.15 / +1.92 | -0.44 | 2 / 3 | no clear difference | +0.0020 / +0.0017 | pass | 0.287x (<= 1.5x) | pass | - | - |
| T1 S16 ETTm2 H96 | -0.15 / -0.38 / +0.25 | -0.09 | 2 / 3 | no clear difference | +0.0002 / -0.0006 | not met | 0.393x (<= 1.5x) | below | - | - |
| T1 S16 ETTm2 H720 | -0.44 / +0.35 / -0.67 | -0.25 | 2 / 3 | no clear difference | +0.0010 / +0.0011 | pass | 0.288x (<= 1.5x) | pass | - | - |
| T1 S8 ETTh2 H96 | +0.89 / +0.08 / +0.97 | +0.65 | 0 / 3 | no clear difference | -0.0019 / -0.0014 | not met | 0.659x (<= 1.5x) | below | - | - |
| T1 S8 ETTh2 H720 | -0.97 / -1.43 / +2.28 | -0.04 | 2 / 3 | no clear difference | +0.0003 / +0.0008 | not met | 0.477x (<= 1.5x) | below | - | - |
| T1 S8 ETTm2 H96 | -0.36 / -0.80 / -0.24 | -0.47 | 3 / 3 | no clear difference | +0.0008 / -0.0003 | not met | 0.637x (<= 1.5x) | below | - | - |
| T1 S8 ETTm2 H720 | -0.19 / -0.15 / -0.01 | -0.12 | 3 / 3 | no clear difference | +0.0005 / +0.0003 | not met | 0.477x (<= 1.5x) | below | - | - |
| T1 S4 ETTh2 H96 | +2.37 / +1.21 / +3.34 | +2.30 | 0 / 3 | worse | -0.0067 / -0.0035 | not met | 1.178x (<= 1.5x) | below | - | - |
| T1 S4 ETTh2 H720 | -1.10 / -0.46 / +3.65 | +0.70 | 2 / 3 | no clear difference | -0.0028 / -0.0002 | not met | 0.858x (<= 1.5x) | below | - | - |
| T1 S4 ETTm2 H96 | -1.03 / -0.38 / -0.27 | -0.56 | 3 / 3 | no clear difference | +0.0010 / -0.0004 | not met | 1.123x (<= 1.5x) | below | - | - |
| T1 S4 ETTm2 H720 | -0.52 / -0.12 / -0.37 | -0.34 | 3 / 3 | no clear difference | +0.0014 / +0.0004 | not met | 0.854x (<= 1.5x) | below | - | - |
| T1 S2 ETTh2 H96 | +0.30 / +0.51 / +0.36 | +0.39 | 0 / 3 | no clear difference | -0.0011 / -0.0006 | not met | 2.211x (> 1.5x) | below | - | - |
| T1 S2 ETTh2 H720 | -0.78 / +0.32 / +4.12 | +1.22 | 1 / 3 | no clear difference | -0.0049 / -0.0018 | not met | 1.616x (> 1.5x) | below | - | - |
| T1 S2 ETTm2 H96 | -1.12 / -0.99 / -0.70 | -0.94 | 3 / 3 | no clear difference | +0.0017 / -0.0013 | not met | 2.070x (> 1.5x) | below | - | - |
| T1 S2 ETTm2 H720 | -0.32 / +0.52 / +0.29 | +0.16 | 1 / 3 | no clear difference | -0.0007 / -0.0006 | not met | 1.609x (> 1.5x) | below | - | - |
| T1 S1 ETTh2 H96 | +3.30 / -0.49 / +4.08 | +2.30 | 1 / 3 | no clear difference | -0.0066 / -0.0050 | not met | 4.284x (> 1.5x) | below | - | - |
| T1 S1 ETTh2 H720 | +1.22 / -1.81 / +5.69 | +1.70 | 1 / 3 | no clear difference | -0.0069 / -0.0036 | not met | 3.139x (> 1.5x) | below | - | - |
| T1 S1 ETTm2 H96 | -0.62 / -0.03 / -0.26 | -0.30 | 3 / 3 | no clear difference | +0.0005 / -0.0023 | not met | 4.001x (> 1.5x) | below | - | - |
| T1 S1 ETTm2 H720 | -0.69 / +0.24 / +0.41 | -0.02 | 1 / 3 | no clear difference | +0.0001 / -0.0009 | not met | 3.122x (> 1.5x) | below | - | - |

## SY: temporal synchronization alone (--step_loss 1) on P8 / S4

| comparison | r per pair (%) | R (%) | A lower | verdict | margin MSE / MAE | margin >= 0.001 | energy (<= 1.5x) | bar | efficiency (worst cell R) | withheld |
|---|---|---|---|---|---|---|---|---|---|---|
| S1 F8y - F8 | -2.22 / -0.53 / -1.14 / -0.78 / -1.16 / +1.51 / -0.71 / -0.73 / -0.19 / -0.42 / -0.21 / -0.09 | -0.56 | 11 / 12 | no clear difference | +0.0016 / +0.0006 | not met | 1.005x (<= 1.5x) | below | - | - |
| S2 D8y - D8 | +0.26 / +0.19 / -0.44 / -1.69 / -1.02 / -1.83 / -0.80 / -0.09 / -0.15 / -0.48 / -0.73 / -0.65 | -0.62 | 10 / 12 | no clear difference | +0.0024 / +0.0009 | not met | 1.008x (<= 1.5x) | below | - | - |
| S3 F8y - D8y (report) | +0.36 / -0.27 / -0.30 / +1.78 / -0.35 / +1.06 / +0.70 / +0.20 / +0.86 / -0.13 / -0.17 / +0.44 | +0.35 | 5 / 12 | no clear difference | -0.0011 / -0.0003 | not met | 0.993x (<= 1.5x) | below | - | - |

interaction R(S1) - R(S2) (report): +0.06 %p

item 1 label: pop LIF (나): no basis to use the step loss (no clear difference, bar not passed); Spikformer(DE): no basis to use the step loss (no clear difference, bar not passed)

collapsed runs: none

### per cell (report, 3 seeds)

| comparison | r per pair (%) | R (%) | A lower | verdict | margin MSE / MAE | margin >= 0.001 | energy (<= 1.5x) | bar | efficiency (worst cell R) | withheld |
|---|---|---|---|---|---|---|---|---|---|---|
| F8y-F8 ETTh2 H96 | -2.22 / -0.53 / -1.14 | -1.30 | 3 / 3 | better | +0.0038 / +0.0011 | pass | 0.998x (<= 1.5x) | pass | - | - |
| F8y-F8 ETTh2 H720 | -0.78 / -1.16 / +1.51 | -0.15 | 2 / 3 | no clear difference | +0.0007 / -0.0004 | not met | 0.999x (<= 1.5x) | below | - | - |
| F8y-F8 ETTm2 H96 | -0.71 / -0.73 / -0.19 | -0.54 | 3 / 3 | no clear difference | +0.0010 / +0.0008 | not met | 1.030x (<= 1.5x) | below | - | - |
| F8y-F8 ETTm2 H720 | -0.42 / -0.21 / -0.09 | -0.24 | 3 / 3 | no clear difference | +0.0010 / +0.0010 | not met | 1.005x (<= 1.5x) | below | - | - |
| D8y-D8 ETTh2 H96 | +0.26 / +0.19 / -0.44 | +0.00 | 1 / 3 | no clear difference | -0.0000 / -0.0008 | not met | 1.001x (<= 1.5x) | below | - | - |
| D8y-D8 ETTh2 H720 | -1.69 / -1.02 / -1.83 | -1.51 | 3 / 3 | better | +0.0063 / +0.0022 | pass | 1.001x (<= 1.5x) | pass | - | - |
| D8y-D8 ETTm2 H96 | -0.80 / -0.09 / -0.15 | -0.35 | 3 / 3 | no clear difference | +0.0006 / +0.0007 | not met | 1.029x (<= 1.5x) | below | - | - |
| D8y-D8 ETTm2 H720 | -0.48 / -0.73 / -0.65 | -0.62 | 3 / 3 | no clear difference | +0.0025 / +0.0014 | pass | 1.011x (<= 1.5x) | pass | - | - |

## predictions (15:45, scored by the registered rules): right 15 / 15, excluded 0

| ID | result | basis |
|---|---|---|
| P1 | right | T1 S16: no clear difference, R -0.197 %, bar below, efficiency met, energy 0.310x |
| P2 | right | T1 S8: no clear difference, R +0.006 %, bar below, efficiency met, energy 0.513x |
| P3 | right | T1 S4: no clear difference, R +0.526 %, bar below, efficiency not met, energy 0.917x |
| P4 | right | T1 S2: no clear difference, R +0.209 %, bar below, efficiency not met, energy 1.722x |
| P5 | right | T1 S1: no clear difference, R +0.919 %, bar below, efficiency not met, energy 3.340x |
| P6 | right | eligible [], efficiency met ['16', '8'] |
| P7 | right | S16 no clear difference / below / 1.031x; S8 no clear difference / below / 1.036x; S4 no clear difference / below / 1.039x; S2 no clear difference / below / 1.041x; S1 no clear difference / below / 1.046x |
| P8 | right | T2 better at no non-withheld stride (judged over S16, S8, S4, S2, S1) |
| P9 | right | S16 no clear difference; S8 no clear difference; S4 no clear difference; S2 no clear difference; S1 no clear difference |
| P10 | right | R(T1, S1) +0.9193 vs R(T1, S16) -0.1965 |
| P11 | right | rho_neo F32/S1 0.126830 vs F32/S16 0.006287 |
| P12 | right | S1 F8y - F8: no clear difference, bar below, energy 1.005x |
| P13 | right | S2 D8y - D8: no clear difference, bar below, energy 1.008x |
| P14 | right | F no basis, D no basis |
| P15 | right | interaction +0.0640 %p |

## cells

| cell | MSE per seed (42 / 7 / 2026) | energy uJ (mean) | params | MSE / recent-mean MSE |
|---|---|---|---|---|
| D32s32:ETTh2:720 | 0.414011 / 0.414009 / 0.415015 | 7.714 | 207680 | 0.918 / 0.918 / 0.920 |
| D32s32:ETTh2:96 | 0.288974 / 0.288966 / 0.290179 | 2.625 | 47936 | 0.819 / 0.819 / 0.822 |
| D32s32:ETTm2:720 | 0.403212 / 0.404108 / 0.403464 | 7.900 | 211840 | 0.931 / 0.933 / 0.932 |
| D32s32:ETTm2:96 | 0.177676 / 0.177867 / 0.177546 | 2.923 | 52096 | 0.774 / 0.775 / 0.774 |
| D8:ETTh2:720 | 0.419220 / 0.425492 / 0.415762 | 41.039 | 1127744 | 0.930 / 0.943 / 0.922 |
| D8:ETTh2:96 | 0.282573 / 0.289198 / 0.286036 | 10.313 | 169280 | 0.801 / 0.819 / 0.810 |
| D8:ETTm2:720 | 0.403836 / 0.403493 / 0.403779 | 41.889 | 1131904 | 0.932 / 0.932 / 0.932 |
| D8:ETTm2:96 | 0.175605 / 0.174936 / 0.174613 | 11.960 | 173440 | 0.765 / 0.763 / 0.761 |
| F32s32:ETTh2:720 | 0.414454 / 0.416679 / 0.417628 | 7.885 | 212544 | 0.919 / 0.924 / 0.926 |
| F32s32:ETTh2:96 | 0.290818 / 0.292120 / 0.290488 | 2.780 | 52800 | 0.824 / 0.828 / 0.823 |
| F32s32:ETTm2:720 | 0.400986 / 0.402137 / 0.402789 | 8.103 | 221184 | 0.926 / 0.929 / 0.930 |
| F32s32:ETTm2:96 | 0.177319 / 0.176694 / 0.177172 | 3.051 | 61440 | 0.773 / 0.770 / 0.772 |
| F8:ETTh2:720 | 0.422825 / 0.424603 / 0.406330 | 41.089 | 1129536 | 0.938 / 0.941 / 0.901 |
| F8:ETTh2:96 | 0.290777 / 0.290516 / 0.287195 | 10.336 | 171072 | 0.824 / 0.823 / 0.814 |
| F8:ETTm2:720 | 0.403057 / 0.400713 / 0.403273 | 41.904 | 1138176 | 0.931 / 0.925 / 0.931 |
| F8:ETTm2:96 | 0.176672 / 0.176404 / 0.176191 | 11.528 | 179712 | 0.770 / 0.769 / 0.768 |
| PS:D32s16:ETTh2:720 | 0.418300 / 0.412580 / 0.412043 | 11.526 | 299840 | 0.928 / 0.915 / 0.914 |
| PS:D32s16:ETTh2:96 | 0.285222 / 0.286502 / 0.288997 | 3.893 | 60224 | 0.808 / 0.812 / 0.819 |
| PS:D32s16:ETTm2:720 | 0.403252 / 0.403587 / 0.403197 | 11.795 | 304000 | 0.931 / 0.932 / 0.931 |
| PS:D32s16:ETTm2:96 | 0.176554 / 0.176582 / 0.177547 | 4.334 | 64384 | 0.770 / 0.770 / 0.774 |
| PS:D32s1:ETTh2:720 | 0.420830 / 0.422258 / 0.431139 | 125.421 | 3064640 | 0.933 / 0.936 / 0.956 |
| PS:D32s1:ETTh2:96 | 0.292544 / 0.283956 / 0.286306 | 40.762 | 428864 | 0.829 / 0.804 / 0.811 |
| PS:D32s1:ETTm2:720 | 0.402945 / 0.402363 / 0.404352 | 126.572 | 3068800 | 0.930 / 0.929 / 0.934 |
| PS:D32s1:ETTm2:96 | 0.175239 / 0.176470 / 0.175624 | 41.932 | 433024 | 0.764 / 0.769 / 0.766 |
| PS:D32s2:ETTh2:720 | 0.418536 / 0.426690 / 0.423595 | 64.649 | 1590080 | 0.928 / 0.946 / 0.939 |
| PS:D32s2:ETTh2:96 | 0.291589 / 0.289883 / 0.286896 | 21.087 | 232256 | 0.826 / 0.821 / 0.813 |
| PS:D32s2:ETTm2:720 | 0.404054 / 0.402945 / 0.403629 | 65.445 | 1594240 | 0.933 / 0.930 / 0.932 |
| PS:D32s2:ETTm2:96 | 0.175712 / 0.175927 / 0.174640 | 22.279 | 236416 | 0.766 / 0.767 / 0.761 |
| PS:D32s4:ETTh2:720 | 0.421829 / 0.421967 / 0.422473 | 34.366 | 852800 | 0.935 / 0.936 / 0.937 |
| PS:D32s4:ETTh2:96 | 0.285925 / 0.292903 / 0.281841 | 11.283 | 133952 | 0.810 / 0.830 / 0.798 |
| PS:D32s4:ETTm2:720 | 0.400594 / 0.401625 / 0.402581 | 34.844 | 856960 | 0.925 / 0.927 / 0.930 |
| PS:D32s4:ETTm2:96 | 0.175367 / 0.176636 / 0.176583 | 12.083 | 138112 | 0.764 / 0.770 / 0.770 |
| PS:D32s8:ETTh2:720 | 0.417392 / 0.419132 / 0.411849 | 19.122 | 484160 | 0.925 / 0.929 / 0.913 |
| PS:D32s8:ETTh2:96 | 0.289545 / 0.287395 / 0.287542 | 6.342 | 84800 | 0.820 / 0.814 / 0.815 |
| PS:D32s8:ETTm2:720 | 0.403822 / 0.401329 / 0.404294 | 19.502 | 488320 | 0.932 / 0.927 / 0.933 |
| PS:D32s8:ETTm2:96 | 0.177040 / 0.176376 / 0.176071 | 6.931 | 88960 | 0.772 / 0.769 / 0.767 |
| PS:F32s16:ETTh2:720 | 0.418218 / 0.415462 / 0.414124 | 11.812 | 304704 | 0.927 / 0.921 / 0.918 |
| PS:F32s16:ETTh2:96 | 0.290318 / 0.288945 / 0.289208 | 4.110 | 65088 | 0.822 / 0.819 / 0.819 |
| PS:F32s16:ETTm2:720 | 0.401277 / 0.402131 / 0.400581 | 12.075 | 313344 | 0.927 / 0.928 / 0.925 |
| PS:F32s16:ETTm2:96 | 0.176414 / 0.175733 / 0.176623 | 4.536 | 73728 | 0.769 / 0.766 / 0.770 |
| PS:F32s1:ETTh2:720 | 0.427982 / 0.416898 / 0.429449 | 128.975 | 3069504 | 0.949 / 0.924 / 0.952 |
| PS:F32s1:ETTh2:96 | 0.300380 / 0.289085 / 0.298924 | 44.281 | 433728 | 0.851 / 0.819 / 0.847 |
| PS:F32s1:ETTm2:720 | 0.400285 / 0.401661 / 0.404909 | 130.831 | 3078144 | 0.924 / 0.927 / 0.935 |
| PS:F32s1:ETTm2:96 | 0.175570 / 0.176350 / 0.175738 | 46.119 | 442368 | 0.765 / 0.769 / 0.766 |
| PS:F32s2:ETTh2:720 | 0.419517 / 0.425977 / 0.423088 | 66.418 | 1594944 | 0.930 / 0.945 / 0.938 |
| PS:F32s2:ETTh2:96 | 0.291641 / 0.291993 / 0.288237 | 22.854 | 237120 | 0.826 / 0.827 / 0.817 |
| PS:F32s2:ETTm2:720 | 0.401750 / 0.402815 / 0.404431 | 67.408 | 1603584 | 0.928 / 0.930 / 0.934 |
| PS:F32s2:ETTm2:96 | 0.174686 / 0.174659 / 0.174950 | 23.858 | 245760 | 0.761 / 0.761 / 0.763 |
| PS:F32s4:ETTh2:720 | 0.418185 / 0.422661 / 0.421166 | 35.249 | 857664 | 0.927 / 0.937 / 0.934 |
| PS:F32s4:ETTh2:96 | 0.297670 / 0.294019 / 0.296777 | 12.174 | 138816 | 0.843 / 0.833 / 0.841 |
| PS:F32s4:ETTm2:720 | 0.400966 / 0.400215 / 0.401783 | 35.777 | 866304 | 0.926 / 0.924 / 0.928 |
| PS:F32s4:ETTm2:96 | 0.174851 / 0.175738 / 0.175714 | 12.946 | 147456 | 0.762 / 0.766 / 0.766 |
| PS:F32s8:ETTh2:720 | 0.418718 / 0.418516 / 0.415613 | 19.610 | 489024 | 0.928 / 0.928 / 0.922 |
| PS:F32s8:ETTh2:96 | 0.293377 / 0.290754 / 0.289970 | 6.811 | 89664 | 0.831 / 0.824 / 0.821 |
| PS:F32s8:ETTm2:720 | 0.402275 / 0.400106 / 0.403243 | 19.987 | 497664 | 0.929 / 0.924 / 0.931 |
| PS:F32s8:ETTm2:96 | 0.176034 / 0.174997 / 0.175770 | 7.349 | 98304 | 0.767 / 0.763 / 0.766 |
| SY:D8y:ETTh2:720 | 0.412156 / 0.421131 / 0.408137 | 41.088 | 1127744 | 0.914 / 0.934 / 0.905 |
| SY:D8y:ETTh2:96 | 0.283309 / 0.289747 / 0.284784 | 10.325 | 169280 | 0.803 / 0.821 / 0.807 |
| SY:D8y:ETTm2:720 | 0.401880 / 0.400542 / 0.401139 | 42.356 | 1131904 | 0.928 / 0.925 / 0.926 |
| SY:D8y:ETTm2:96 | 0.174193 / 0.174770 / 0.174346 | 12.308 | 173440 | 0.759 / 0.762 / 0.760 |
| SY:F8y:ETTh2:720 | 0.419510 / 0.419659 / 0.412452 | 41.033 | 1129536 | 0.930 / 0.931 / 0.915 |
| SY:F8y:ETTh2:96 | 0.284330 / 0.288964 / 0.283923 | 10.320 | 171072 | 0.806 / 0.819 / 0.804 |
| SY:F8y:ETTm2:720 | 0.401377 / 0.399868 / 0.402908 | 42.131 | 1138176 | 0.927 / 0.923 / 0.930 |
| SY:F8y:ETTm2:96 | 0.175421 / 0.175112 / 0.175850 | 11.875 | 179712 | 0.765 / 0.763 / 0.767 |

## rounding boundaries

- none
