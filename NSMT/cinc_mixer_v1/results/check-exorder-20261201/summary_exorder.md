# Exchange order test (suite flif-v1-fc-exchange)

## Selected learning rates (validation only)

| arm | lr | score per lr (1e-4 / 2.5e-4 / 5e-4 / 1e-3) |
|---|---|---|
| base | 0.0005 | 1.0157 / 1.0111 / 1.0032 / 1.0153 |
| memoryless | 0.001 | 1.0125 / 1.0079 / 1.0068 / 1.0045 |
| sfde | 0.00025 | 1.0025 / 1.0015 / 1.0072 / 1.0045 |
| sfde_pe0 | 0.00025 | 1.0091 / 1.0035 / 1.0085 / 1.0057 |

## Test accuracy at the selected lr (seed means)

| arm | H96 MSE / MAE | H192 MSE / MAE | H336 MSE / MAE | H720 MSE / MAE | avg MSE / MAE | energy uJ (syops) |
|---|---|---|---|---|---|---|
| base | 0.0837 / 0.2010 | 0.1772 / 0.2973 | 0.3406 / 0.4208 | 0.9463 / 0.7274 | 0.3870 / 0.4116 | 22.49 |
| memoryless | 0.0858 / 0.2038 | 0.1792 / 0.2991 | 0.3492 / 0.4260 | 0.8711 / 0.7028 | 0.3713 / 0.4079 | 22.28 |
| sfde | 0.0823 / 0.1992 | 0.1766 / 0.2967 | 0.3412 / 0.4209 | 0.8694 / 0.7013 | 0.3674 / 0.4045 | 21.34 |
| sfde_pe0 | 0.0823 / 0.1992 | 0.1812 / 0.2999 | 0.3512 / 0.4265 | 0.8607 / 0.6981 | 0.3689 / 0.4059 | 21.34 |

## Accuracy comparisons

| comparison | MSE R % (H96 / 192 / 336 / 720) | lower / higher | verdict | MAE R % | verdict | mean d MSE / MAE | energy A/B | adoption |
|---|---|---|---|---|---|---|---|---|
| C1 base vs memoryless | +0.66 (-2.43 / -1.15 / -2.42 / +8.62) | 10 / 2 | no clear difference | +0.07 | no clear difference | +0.01563 / +0.00366 | 1.008 | no |
| C2 base vs sfde_pe0 | +1.63 (+1.70 / -2.09 / -2.89 / +9.80) | 5 / 7 | no clear difference | +0.73 | no clear difference | +0.01809 / +0.00570 | 1.062 | no |
| C3 base vs sfde | +2.62 (+1.68 / +0.34 / -0.11 / +8.59) | 3 / 9 | A worse | +1.19 | A worse | +0.01958 / +0.00708 | 1.062 | no |
| C4 sfde vs sfde_pe0 | -1.04 (+0.02 / -2.42 / -2.74 / +1.00) | 6 / 6 | no clear difference | -0.47 | no clear difference | -0.00150 / -0.00139 | 1.000 | pass |
| R1 base vs memoryless at base lr (report) | +1.81 (+1.76 / -1.66 / -1.19 / +8.36) | 5 / 7 | no clear difference | +0.76 | no clear difference | +0.01747 / +0.00556 | 1.005 | no |

## Order (test-time shuffle, no training)

| arm | shuffle | MSE R % (H96 / 192 / 336 / 720) | runs higher | max abs % | MAE R % | verdict |
|---|---|---|---|---|---|---|
| base | mixer | -2.92 (-1.37 / -0.22 / -1.76 / -8.34) | 1 / 12 | 21.814 | -1.44 | no evidence |
| base | head | +34.46 (+54.97 / +39.54 / +24.98 / +18.35) | 12 / 12 | 59.440 | +17.77 | order used |
| base | full | +31.57 (+53.10 / +39.53 / +24.18 / +9.48) | 11 / 12 | 58.268 | +16.32 | order used |
| memoryless | mixer | +0.00 (+0.00 / +0.00 / +0.00 / +0.00) | 3 / 12 | 0.000 | +0.00 | no evidence |
| memoryless | head | +28.82 (+41.16 / +32.85 / +23.90 / +17.36) | 12 / 12 | 47.209 | +15.24 | order used |
| memoryless | full | +28.82 (+41.16 / +32.85 / +23.90 / +17.36) | 12 / 12 | 47.209 | +15.24 | order used |
| sfde | mixer | -0.02 (-0.01 / -0.02 / -0.00 / -0.03) | 5 / 12 | 0.161 | -0.01 | no evidence |
| sfde | head | +36.90 (+60.88 / +36.34 / +27.70 / +22.67) | 12 / 12 | 63.007 | +18.89 | order used |
| sfde | full | +36.98 (+60.96 / +36.37 / +27.82 / +22.76) | 12 / 12 | 62.972 | +18.92 | order used |
| sfde_pe0 | mixer | +0.00 (+0.00 / +0.00 / +0.00 / +0.00) | 3 / 12 | 0.000 | +0.00 | no evidence |
| sfde_pe0 | head | +34.38 (+61.05 / +28.19 / +27.51 / +20.77) | 12 / 12 | 62.976 | +17.82 | order used |
| sfde_pe0 | full | +34.38 (+61.05 / +28.19 / +27.51 / +20.77) | 12 / 12 | 62.976 | +17.82 | order used |

D1 (main) base mixer shuffle: **no evidence**
D2 d_base(mixer) - d_sfde(SSA): mean -2.90 %p (cells -1.36 / -0.19 / -1.75 / -8.31), larger 1 / smaller 11 -> **SF-de depends more**

Order claim on Exchange: **not supported**
