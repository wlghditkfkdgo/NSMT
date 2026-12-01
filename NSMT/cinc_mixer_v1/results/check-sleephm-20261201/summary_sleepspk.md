# Sleep-EDF SpkMixer order test (suite flif-v1-sleep-spk)

## Learning rate (validation macro-F1, fold mean)

| arm | lr 0.001 | lr 0.003 | selected |
|---|---|---|---|
| base | 75.18 | 74.55 | 0.001 |
| memoryless | 68.82 | 68.61 | 0.001 |
| cshuf | 73.55 | 74.11 | 0.003 |
| sfde | 75.60 | 76.00 | 0.003 |
| sfde_pe0 | 74.65 | 74.43 | 0.001 |

## Test (selected lr; macro-F1 % per fold 0-4, mean; accuracy; per-class F1 W / N1 / N2 / N3 / REM; syops energy)

| arm | lr | folds | macro-F1 | acc | F1 per class | energy uJ |
|---|---|---|---|---|---|---|
| base | 0.001 | 78.21 / 73.92 / 69.12 / 74.08 / 69.21 | 72.91 | 79.92 | 84.8 / 35.1 / 85.0 / 86.4 / 73.2 | 18.778 |
| memoryless | 0.001 | 71.45 / 72.37 / 69.13 / 71.34 / 63.27 | 69.51 | 78.92 | 81.2 / 22.9 / 86.0 / 86.1 / 71.3 | 15.363 |
| cshuf | 0.003 | 77.19 / 73.84 / 72.37 / 74.55 / 66.38 | 72.86 | 80.05 | 84.3 / 33.5 / 85.9 / 87.7 / 72.9 | 19.704 |
| sfde | 0.003 | 77.03 / 76.75 / 72.08 / 76.30 / 68.51 | 74.13 | 80.78 | 84.6 / 36.9 / 85.8 / 87.1 / 76.3 | 16.589 |
| sfde_pe0 | 0.001 | 76.56 / 74.18 / 72.64 / 75.67 / 66.26 | 73.06 | 79.75 | 83.6 / 36.6 / 85.2 / 86.4 / 73.5 | 16.142 |

## Comparisons (selected lr)

| comparison | d per fold %p | mean | + / - | verdict | d acc %p | energy A/B | adoption |
|---|---|---|---|---|---|---|---|
| C1 base vs memoryless | +6.76 / +1.54 / -0.01 / +2.75 / +5.95 | +3.40 | 4 / 1 | A better | +1.01 | 1.222 | pass |
| C2 base vs cshuf | +1.02 / +0.08 / -3.25 / -0.47 / +2.83 | +0.04 | 3 / 2 | no clear difference | -0.12 | 0.953 | no |
| C3 base vs sfde | +1.18 / -2.83 / -2.96 / -2.22 / +0.71 | -1.22 | 2 / 3 | no clear difference | -0.85 | 1.132 | no |
| C4 base vs sfde_pe0 | +1.65 / -0.27 / -3.52 / -1.58 / +2.95 | -0.15 | 2 / 3 | no clear difference | +0.17 | 1.163 | no |
| C5 sfde vs sfde_pe0 | +0.48 / +2.56 / -0.56 / +0.63 / +2.24 | +1.07 | 4 / 1 | A better | +1.03 | 1.028 | pass |

### Report only: both arms at lr 0.001

| comparison | mean d %p | + / - | verdict | energy A/B | adoption |
|---|---|---|---|---|---|
| C1 base vs memoryless | +3.40 | 4 / 1 | A better | 1.222 | pass |
| C2 base vs cshuf | +0.45 | 3 / 2 | no clear difference | 0.973 | pass |
| C3 base vs sfde | -1.60 | 0 / 5 | A worse | 1.152 | no |
| C4 base vs sfde_pe0 | -0.15 | 2 / 3 | no clear difference | 1.163 | no |
| C5 sfde vs sfde_pe0 | +1.45 | 4 / 1 | A better | 1.010 | pass |

### Report only: both arms at lr 0.003

| comparison | mean d %p | + / - | verdict | energy A/B | adoption |
|---|---|---|---|---|---|
| C1 base vs memoryless | +5.20 | 5 / 0 | A better | 1.234 | pass |
| C2 base vs cshuf | +1.72 | 5 / 0 | A better | 1.011 | pass |
| C3 base vs sfde | +0.45 | 3 / 2 | no clear difference | 1.200 | pass |
| C4 base vs sfde_pe0 | +0.55 | 4 / 1 | no clear difference | 1.236 | pass |
| C5 sfde vs sfde_pe0 | +0.10 | 3 / 2 | no clear difference | 1.029 | pass |

## Order (test-time context shuffle, no training; rho = macro-F1 drop %p)

| arm | rho per fold | mean | folds drop | max abs | verdict |
|---|---|---|---|---|---|
| base | +2.16 / +1.03 / +0.04 / +0.59 / +0.46 | +0.86 | 5 / 5 | 2.163 | no evidence |
| memoryless | +0.00 / -0.00 / -0.00 / -0.00 / -0.00 | +0.00 | 1 / 5 | 0.000 | no evidence |
| sfde | +1.97 / +3.87 / +2.56 / +1.83 / +2.10 | +2.47 | 5 / 5 | 3.866 | order used |
| sfde_pe0 | -0.00 / -0.00 / +0.00 / -0.00 / -0.00 | -0.00 | 1 / 5 | 0.000 | no evidence |

D1 (main) base: **no evidence**
D2 rho_base - rho_sfde: +0.19 / -2.83 / -2.51 / -1.25 / -1.64, mean -1.61 %p, larger 1 / smaller 4 -> **SF-de depends more**

Order claim on Sleep-EDF: **not supported**
