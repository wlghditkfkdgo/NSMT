# AD batch (suite flif-v1-ad, code 416a42457): pop LIF (나) vs pop LIF (나) + aux, SMD / MSL / SMAP / PSM x seeds 42 / 7 / 2026

Values in % (AUC-PR, AUC-ROC, F1); per cell: mean of 3 seeds (42 / 7 / 2026).

## AUC-PR (main, threshold-free)

| model | SMD | MSL | SMAP | PSM | 4-dataset mean |
|---|---|---|---|---|---|
| pop LIF (나) | 14.88 (14.89 / 14.82 / 14.93) | 15.07 (15.15 / 15.07 / 14.99) | 11.88 (11.85 / 11.85 / 11.95) | 39.02 (39.04 / 39.05 / 38.98) | 20.21 |
| pop LIF (나) + aux | 14.93 (14.94 / 14.84 / 15.01) | 15.11 (15.11 / 15.03 / 15.18) | 11.86 (11.85 / 11.84 / 11.90) | 39.03 (39.06 / 39.06 / 38.98) | 20.23 |

## point-adjusted F1 (NSMT Table 9 metric)

| model | SMD | MSL | SMAP | PSM | 4-dataset mean |
|---|---|---|---|---|---|
| pop LIF (나) | 85.82 (85.59 / 85.41 / 86.48) | 75.34 (75.90 / 74.14 / 75.99) | 74.92 (75.51 / 69.36 / 79.87) | 95.93 (95.72 / 96.36 / 95.71) | 83.00 |
| pop LIF (나) + aux | 86.38 (86.43 / 86.25 / 86.47) | 75.23 (74.10 / 75.88 / 75.71) | 74.99 (73.46 / 75.64 / 75.86) | 95.68 (95.66 / 95.68 / 95.69) | 83.07 |

## AUC-ROC

| model | SMD | MSL | SMAP | PSM | 4-dataset mean |
|---|---|---|---|---|---|
| pop LIF (나) | 74.12 (74.13 / 74.11 / 74.11) | 61.66 (61.91 / 61.68 / 61.40) | 45.31 (45.20 / 45.23 / 45.49) | 60.57 (60.60 / 60.61 / 60.50) | 60.41 |
| pop LIF (나) + aux | 74.19 (74.17 / 74.19 / 74.22) | 61.99 (62.03 / 61.86 / 62.06) | 45.21 (45.15 / 45.29 / 45.21) | 60.58 (60.62 / 60.61 / 60.50) | 60.49 |

## raw F1 (no point adjustment)

| model | SMD | MSL | SMAP | PSM | 4-dataset mean |
|---|---|---|---|---|---|
| pop LIF (나) | 10.74 (10.77 / 10.78 / 10.68) | 6.63 (6.61 / 6.61 / 6.68) | 2.93 (2.90 / 2.95 / 2.94) | 4.25 (4.25 / 4.26 / 4.23) | 6.14 |
| pop LIF (나) + aux | 10.74 (10.74 / 10.79 / 10.69) | 6.52 (6.51 / 6.43 / 6.61) | 2.91 (2.95 / 2.86 / 2.93) | 4.26 (4.26 / 4.28 / 4.25) | 6.11 |

## A1: aux - base (12 pairs; pre-registered)

| metric | mean d (%p) | pairs d > 0 / d < 0 | clear difference | energy aux / base | adoption bar |
|---|---|---|---|---|---|
| aucpr | +0.02 | 8 / 4 | no clear difference | 1.008x | below |
| pa_f1 | +0.07 | 4 / 8 | no clear difference | 1.008x | below |

## A2: test-time Neocortex variants of the same weights (report only; drop = AUC-PR normal - variant)

| model | variant | mean drop (%p) | runs drop > 0 / < 0 | reading | runs with any score change |
|---|---|---|---|---|---|
| pop LIF (나) | neozero | +0.024 | 5 / 7 | no clear reliance | 12 / 12 |
| pop LIF (나) | memoff | +0.011 | 4 / 8 | no clear reliance | 12 / 12 |
| pop LIF (나) | neoshuf | +0.048 | 4 / 8 | no clear reliance | 12 / 12 |
| pop LIF (나) + aux | neozero | +0.069 | 6 / 6 | no clear reliance | 12 / 12 |
| pop LIF (나) + aux | memoff | +0.052 | 6 / 6 | no clear reliance | 12 / 12 |
| pop LIF (나) + aux | neoshuf | +0.084 | 5 / 7 | no clear reliance | 12 / 12 |

## per run: energy, firing, epochs, variants

| dataset | model | seed | syn energy uJ | rho_neo | best epoch / run | time s | neozero dAUC-PR / fchg | memoff dAUC-PR | neoshuf dAUC-PR |
|---|---|---|---|---|---|---|---|---|---|
| SMD | pop LIF (나) | 42 | 35.423 | 3.744 % | 9 / 10 | 1609 | -0.020 / 0.999 | -0.018 | -0.009 |
| SMD | pop LIF (나) | 7 | 35.462 | 3.603 % | 9 / 10 | 1613 | -0.014 / 0.999 | -0.019 | -0.062 |
| SMD | pop LIF (나) | 2026 | 35.387 | 4.303 % | 9 / 10 | 1376 | -0.072 / 0.998 | -0.064 | -0.025 |
| SMD | pop LIF (나) + aux | 42 | 35.461 | 9.135 % | 9 / 10 | 1624 | -0.067 / 1.000 | -0.039 | -0.033 |
| SMD | pop LIF (나) + aux | 7 | 35.548 | 10.192 % | 9 / 10 | 1598 | -0.042 / 1.000 | -0.042 | -0.099 |
| SMD | pop LIF (나) + aux | 2026 | 35.494 | 9.234 % | 9 / 10 | 1380 | -0.089 / 0.997 | -0.070 | -0.063 |
| MSL | pop LIF (나) | 42 | 68.351 | 6.043 % | 9 / 10 | 6465 | -0.331 / 0.826 | -0.043 | -0.092 |
| MSL | pop LIF (나) | 7 | 68.274 | 4.819 % | 9 / 10 | 6579 | +0.111 / 1.000 | +0.009 | +0.181 |
| MSL | pop LIF (나) | 2026 | 68.609 | 3.676 % | 9 / 10 | 6245 | +0.011 / 0.997 | -0.050 | -0.098 |
| MSL | pop LIF (나) + aux | 42 | 68.426 | 5.581 % | 9 / 10 | 6541 | +0.162 / 0.996 | -0.044 | +0.030 |
| MSL | pop LIF (나) + aux | 7 | 68.336 | 4.114 % | 9 / 10 | 8161 | +0.001 / 1.000 | +0.055 | -0.007 |
| MSL | pop LIF (나) + aux | 2026 | 68.412 | 4.474 % | 9 / 10 | 11272 | +0.067 / 1.000 | +0.016 | +0.248 |
| SMAP | pop LIF (나) | 42 | 75.291 | 1.275 % | 5 / 9 | 39252 | +0.161 / 0.840 | +0.125 | +0.210 |
| SMAP | pop LIF (나) | 7 | 74.903 | 0.864 % | 6 / 10 | 40965 | +0.249 / 0.841 | +0.085 | +0.092 |
| SMAP | pop LIF (나) | 2026 | 75.746 | 0.687 % | 9 / 10 | 48248 | +0.288 / 0.841 | +0.178 | +0.507 |
| SMAP | pop LIF (나) + aux | 42 | 75.393 | 3.383 % | 5 / 9 | 37323 | +0.204 / 0.841 | +0.216 | +0.304 |
| SMAP | pop LIF (나) + aux | 7 | 75.916 | 4.046 % | 6 / 10 | 52484 | +0.139 / 0.843 | +0.192 | +0.243 |
| SMAP | pop LIF (나) + aux | 2026 | 77.356 | 5.226 % | 9 / 10 | 42935 | +0.484 / 0.848 | +0.326 | +0.420 |
| PSM | pop LIF (나) | 42 | 30.600 | 6.646 % | 9 / 10 | 11168 | -0.005 / 1.000 | -0.018 | -0.032 |
| PSM | pop LIF (나) | 7 | 30.520 | 6.073 % | 9 / 10 | 11444 | -0.066 / 1.000 | -0.039 | -0.059 |
| PSM | pop LIF (나) | 2026 | 30.546 | 6.039 % | 9 / 10 | 10845 | -0.019 / 1.000 | -0.019 | -0.030 |
| PSM | pop LIF (나) + aux | 42 | 31.290 | 23.618 % | 9 / 10 | 10922 | -0.002 / 1.000 | +0.034 | -0.003 |
| PSM | pop LIF (나) + aux | 7 | 31.251 | 23.343 % | 9 / 10 | 11181 | -0.013 / 1.000 | -0.007 | -0.006 |
| PSM | pop LIF (나) + aux | 2026 | 31.314 | 24.142 % | 9 / 10 | 10794 | -0.017 / 1.000 | -0.007 | -0.026 |

## references (report only)

| row | SMD AUC-PR / PA-F1 | MSL AUC-PR / PA-F1 | SMAP AUC-PR / PA-F1 | PSM AUC-PR / PA-F1 |
|---|---|---|---|---|
| uniform random scores (5 draws) | 4.16 / 79.81 | 10.54 / 84.57 | 12.79 / 93.82 | 27.73 / 95.91 |

Published PA-F1 (point-adjusted F1 (%), copied 2026-12-02 from pdftotext -layout of arXiv 2210.02186v3 (TimesNet, ICLR 2023) Table 15 (Informer, Autoformer, ETSformer, FEDformer) and arXiv 2302.11939v6 (One Fits All, NeurIPS 2023) Table 27 (PatchTST); the five DNN rows of NSMT Table 9, whose PSM column is wrong for ETSformer / PatchTST (swapped with SWaT) and Informer / Autoformer / FEDformer (= their SWaT values). NSMT row = NSMT Table 9 (internal reference only, not a paper baseline)):

| row | SMD | MSL | SMAP | PSM | mean |
|---|---|---|---|---|---|
| Informer | 81.65 | 84.06 | 69.92 | 77.10 | 78.18 |
| Autoformer | 85.11 | 79.05 | 71.12 | 93.29 | 82.14 |
| ETSformer | 83.13 | 85.03 | 69.50 | 91.76 | 82.36 |
| FEDformer | 85.08 | 78.57 | 70.76 | 97.23 | 82.91 |
| PatchTST | 84.62 | 78.70 | 68.82 | 96.08 | 82.06 |
| NSMT (Table 9; internal reference only) | 86.94 | 76.51 | 75.75 | 95.46 | 83.66 |
