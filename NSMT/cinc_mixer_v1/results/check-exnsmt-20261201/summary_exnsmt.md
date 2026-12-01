# Exchange order test, NSMT exchange_96.sh settings (suite flif-v1-fc-exchange-nsmt)

## Learning rate (NSMT script, fixed)

| arm | lr | score |
|---|---|---|
| base | 0.0005 | 1.0000 |
| memoryless | 0.0005 | 1.0000 |
| sfde | 0.0005 | 1.0000 |
| sfde_pe0 | 0.0005 | 1.0000 |

## Test accuracy (seed means)

| arm | H96 MSE / MAE | H192 MSE / MAE | H336 MSE / MAE | H720 MSE / MAE | avg MSE / MAE | energy uJ (syops) |
|---|---|---|---|---|---|---|
| base | 0.0829 / 0.2000 | 0.1772 / 0.2973 | 0.3336 / 0.4167 | 0.9508 / 0.7299 | 0.3861 / 0.4110 | 22.45 |
| memoryless | 0.0826 / 0.1999 | 0.1778 / 0.2977 | 0.3366 / 0.4181 | 0.8757 / 0.7052 | 0.3682 / 0.4052 | 22.37 |
| sfde | 0.0823 / 0.1995 | 0.1779 / 0.2977 | 0.3426 / 0.4219 | 0.8590 / 0.6981 | 0.3655 / 0.4043 | 21.24 |
| sfde_pe0 | 0.0822 / 0.1994 | 0.1776 / 0.2976 | 0.3450 / 0.4232 | 0.8571 / 0.6972 | 0.3655 / 0.4044 | 21.23 |

## Accuracy comparisons

| comparison | MSE R % (H96 / 192 / 336 / 720) | lower / higher | verdict | MAE R % | verdict | mean d MSE / MAE | energy A/B | adoption |
|---|---|---|---|---|---|---|---|---|
| C1 base vs memoryless | +1.87 (+0.36 / -0.34 / -0.84 / +8.29) | 5 / 7 | no clear difference | +0.76 | no clear difference | +0.01794 / +0.00576 | 1.001 | no |
| C2 base vs sfde_pe0 | +2.09 (+0.86 / -0.24 / -3.24 / +10.97) | 5 / 7 | no clear difference | +0.84 | no clear difference | +0.02063 / +0.00661 | 1.066 | no |
| C3 base vs sfde | +2.11 (+0.73 / -0.41 / -2.58 / +10.69) | 5 / 7 | no clear difference | +0.87 | no clear difference | +0.02065 / +0.00668 | 1.065 | no |
| C4 sfde vs sfde_pe0 | -0.01 (+0.14 / +0.18 / -0.59 / +0.22) | 5 / 7 | no clear difference | -0.02 | no clear difference | -0.00002 / -0.00007 | 1.001 | no |

## Order (test-time shuffle, no training)

| arm | shuffle | MSE R % (H96 / 192 / 336 / 720) | runs higher | max abs % | MAE R % | verdict |
|---|---|---|---|---|---|---|
| base | mixer | -2.21 (-0.59 / -0.22 / -0.21 / -7.84) | 1 / 12 | 21.814 | -1.14 | no evidence |
| base | head | +36.83 (+61.01 / +39.54 / +29.35 / +17.43) | 12 / 12 | 70.642 | +18.70 | order used |
| base | full | +34.39 (+60.12 / +39.53 / +29.25 / +8.68) | 11 / 12 | 70.771 | +17.47 | order used |
| memoryless | mixer | -0.00 (+0.00 / +0.00 / +0.00 / -0.00) | 0 / 12 | 0.000 | +0.00 | no evidence |
| memoryless | head | +34.35 (+54.52 / +34.83 / +30.88 / +17.16) | 12 / 12 | 57.037 | +17.54 | order used |
| memoryless | full | +34.35 (+54.52 / +34.83 / +30.88 / +17.16) | 12 / 12 | 57.037 | +17.54 | order used |
| sfde | mixer | -0.05 (-0.01 / -0.04 / -0.12 / -0.01) | 4 / 12 | 0.379 | -0.03 | no evidence |
| sfde | head | +34.36 (+62.55 / +32.32 / +25.89 / +16.68) | 12 / 12 | 72.498 | +17.68 | order used |
| sfde | full | +34.45 (+62.58 / +32.47 / +26.00 / +16.76) | 12 / 12 | 72.497 | +17.71 | order used |
| sfde_pe0 | mixer | -0.00 (+0.00 / -0.00 / +0.00 / +0.00) | 1 / 12 | 0.000 | +0.00 | no evidence |
| sfde_pe0 | head | +35.88 (+62.93 / +35.73 / +27.82 / +17.02) | 12 / 12 | 72.520 | +18.30 | order used |
| sfde_pe0 | full | +35.88 (+62.93 / +35.73 / +27.82 / +17.02) | 12 / 12 | 72.520 | +18.30 | order used |

D1 (main) base mixer shuffle: **no evidence**
D2 d_base(mixer) - d_sfde(SSA): mean -2.17 %p (cells -0.58 / -0.17 / -0.08 / -7.83), larger 3 / smaller 9 -> **SF-de depends more**

Order claim on Exchange: **not supported**
