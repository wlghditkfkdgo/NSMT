# AD: TSLib DNN baselines in our pipeline vs the LIF SpkMixer (flif-v1-ad-dnn)

DNN suite sha 38d787d6b; TSLib commit 2665a31; original settings, no tuning. Rules: this file's docstring.

## AUC-PR / AUC-ROC % (seed means)

| row | MSL | SMAP | PSM | mean AUC-PR | mean AUC-ROC |
|---|---|---|---|--:|--:|
| SpkMixer tuned (OR, test-selected) | 16.04 / 65.42 | 12.21 / 46.77 | 39.61 / 60.15 | 22.62 | 57.45 |
| SpkMixer IAND-all (tune3 res stage) | 15.32 / 62.90 | 11.67 / 44.44 | 39.55 / 60.23 | 22.18 | 55.86 |
| SpkMixer start (11-19 G5) | 14.53 / 60.86 | 11.82 / 44.75 | 39.14 / 59.86 | 21.83 | 55.15 |
| SF-de (11-18, lr only) | 14.21 / 59.36 | 11.57 / 44.29 | 39.15 / 59.82 | 21.64 | 54.49 |
| DNN ETSformer | 14.20 / 59.84 | 10.95 / 39.95 | 40.80 / 61.67 | 21.98 | 53.82 |
| DNN PatchTST | 14.35 / 59.93 | 11.48 / 44.07 | 37.45 / 58.29 | 21.09 | 54.09 |
| DNN Informer | 17.24 / 60.00 | 12.29 / 49.33 | 53.61 / 73.34 | 27.72 | 60.89 |
| DNN Autoformer | 14.17 / 54.68 | 11.59 / 45.75 | 47.31 / 66.09 | 24.35 | 55.51 |
| DNN FEDformer | 14.49 / 55.73 | 11.17 / 44.20 | 47.20 / 66.23 | 24.29 | 55.39 |
| training-free random (11-03; AUC-PR only) | 10.53 / — | 12.79 / — | 27.75 / — | 17.02 | — |
| training-free window-mean distance (11-03; AUC-PR only) | 14.96 / — | 10.84 / — | 38.12 / — | 21.31 | — |
| training-free train-deviation distance (11-03; AUC-PR only) | 14.02 / — | 10.56 / — | 47.26 / — | 23.95 | — |

## point-adjusted P / R / F1 % (seed means) and the paper rows

| row | MSL | SMAP | PSM | mean F1 |
|---|---|---|---|--:|
| SpkMixer tuned (OR, test-selected) | 86.06 / 66.08 / **74.75** | 89.54 / 53.72 / **67.15** | 98.34 / 93.00 / **95.59** | 79.16 |
| SpkMixer IAND-all (tune3 res stage) | 86.11 / 67.88 / **75.92** | 89.77 / 54.20 / **67.59** | 98.16 / 90.03 / **93.91** | 79.14 |
| SpkMixer start (11-19 G5) | 70.72 / 29.15 / **41.29** | 89.72 / 55.19 / **68.35** | 98.01 / 87.82 / **92.63** | 67.42 |
| SF-de (11-18, lr only) | 73.55 / 33.41 / **45.92** | 89.62 / 55.05 / **68.21** | 97.96 / 87.29 / **92.31** | 68.81 |
| DNN ETSformer | 84.64 / 55.40 / **66.86** | 90.59 / 53.54 / **67.30** | 98.20 / 91.73 / **94.86** | 76.34 |
| DNN PatchTST | 88.30 / 71.89 / **79.25** | 90.73 / 55.45 / **68.83** | 98.86 / 92.99 / **95.84** | 81.31 |
| DNN Informer | 88.19 / 63.43 / **73.66** | 90.55 / 61.45 / **73.21** | 99.10 / 83.09 / **90.39** | 79.09 |
| DNN Autoformer | 90.16 / 73.33 / **80.88** | 91.09 / 65.70 / **76.32** | 99.99 / 78.96 / **88.24** | 81.81 |
| DNN FEDformer | 91.33 / 72.60 / **80.89** | 89.98 / 55.46 / **68.62** | 99.98 / 81.89 / **90.04** | 79.85 |
| ETSformer paper (TimesNet Table 15) | 85.13 / 84.93 / 85.03 | 92.25 / 55.75 / 69.50 | 99.31 / 85.28 / 91.76 | 82.10 |
| PatchTST paper (One Fits All Table 27) | 88.34 / 70.96 / 78.70 | 90.64 / 55.46 / 68.82 | 98.84 / 93.47 / 96.08 | 81.20 |
| Informer paper (TimesNet Table 15) | 81.77 / 86.48 / 84.06 | 90.11 / 57.13 / 69.92 | 64.27 / 96.33 / 77.10 | 77.03 |
| Autoformer paper (TimesNet Table 15) | 77.27 / 80.92 / 79.05 | 90.40 / 58.62 / 71.12 | 99.08 / 88.15 / 93.29 | 81.15 |
| FEDformer paper (TimesNet Table 15) | 77.14 / 80.07 / 78.57 | 90.47 / 58.10 / 70.76 | 97.31 / 97.16 / 97.23 | 82.19 |

## Reproduction: DNN rerun − paper, point-adjusted F1 %p

| model | MSL | SMAP | PSM | mean |
|---|--:|--:|--:|--:|
| ETSformer | -18.17 | -2.20 | +3.10 | -5.76 |
| PatchTST | +0.55 | +0.01 | -0.24 | +0.11 |
| Informer | -10.40 | +3.29 | +13.29 | +2.06 |
| Autoformer | +1.83 | +5.20 | -5.05 | +0.66 |
| FEDformer | +2.32 | -2.14 | -7.19 | -2.34 |

## raw F1 % / syops energy µJ (DNN: module ops only, lower bound) / epochs run / params

| row | MSL | SMAP | PSM |
|---|---|---|---|
| SpkMixer tuned (OR, test-selected) | 7.47 / 16.06 / 1.0 / 55040 | 2.70 / 6.79 / 1.0 / 44672 | 5.45 / 7.13 / 3.0 / 98816 |
| SpkMixer IAND-all (tune3 res stage) | 7.45 / 16.14 / 1.0 / 55040 | 3.11 / 7.10 / 1.0 / 44672 | 5.26 / 7.36 / 3.0 / 98816 |
| SpkMixer start (11-19 G5) | 7.60 / 15.15 / 10.0 / 67712 | 2.92 / 7.13 / 10.0 / 44672 | 5.17 / 7.55 / 7.3 / 44672 |
| SF-de (11-18, lr only) | 7.68 / 15.36 / 10.0 / 68104 | 2.57 / 7.18 / 10.0 / 45064 | 5.38 / 7.48 / 10.0 / 45064 |
| DNN ETSformer | 6.68 / 126.29 / 10.0 / 271355 | 3.30 / 106.86 / 3.0 / 232565 | 5.35 / 106.86 / 3.0 / 232565 |
| DNN PatchTST | 6.53 / 942.76 / 10.0 / 454756 | 2.90 / 428.53 / 3.0 / 454756 | 4.31 / 428.53 / 3.0 / 454756 |
| DNN Informer | 9.28 / 148.97 / 10.0 / 504174 | 1.85 / 141.90 / 3.0 / 484914 | 14.59 / 141.90 / 3.0 / 484914 |
| DNN Autoformer | 8.33 / 149.05 / 10.0 / 325431 | 1.87 / 141.99 / 3.0 / 310041 | 3.23 / 141.99 / 3.0 / 310041 |
| DNN FEDformer | 8.60 / 149.05 / 10.0 / 857838 | 2.03 / 141.99 / 3.0 / 827058 | 3.19 / 141.99 / 3.0 / 827058 |

## Comparisons (AD rule; A vs each DNN)

| metric | A | B | R % | per-dataset r % | higher / lower | verdict | mean Δ | energy A/B (upper bound) |
|---|---|---|--:|---|---|---|--:|--:|
| aucpr | SpkMixer tuned (OR, test-selected) | DNN ETSformer | +7.22 | +13.00 / +11.53 / -2.88 | 6 / 3 | A better | +0.0064 | 0.086 |
| aucpr | SpkMixer tuned (OR, test-selected) | DNN PatchTST | +7.98 | +11.83 / +6.34 / +5.76 | 9 / 0 | A better | +0.0153 | 0.017 |
| aucpr | SpkMixer tuned (OR, test-selected) | DNN Informer | -11.24 | -6.93 / -0.69 / -26.11 | 1 / 8 | A worse | -0.0509 | 0.069 |
| aucpr | SpkMixer tuned (OR, test-selected) | DNN Autoformer | +0.80 | +13.24 / +5.42 / -16.27 | 6 / 3 | no clear difference | -0.0173 | 0.069 |
| aucpr | SpkMixer tuned (OR, test-selected) | DNN FEDformer | +1.32 | +10.72 / +9.31 / -16.08 | 6 / 3 | no clear difference | -0.0167 | 0.069 |
| aucroc | SpkMixer tuned (OR, test-selected) | DNN ETSformer | +8.00 | +9.34 / +17.08 / -2.42 | 6 / 3 | A better | +0.0363 | 0.086 |
| aucroc | SpkMixer tuned (OR, test-selected) | DNN PatchTST | +6.17 | +9.18 / +6.14 / +3.20 | 9 / 0 | A better | +0.0336 | 0.017 |
| aucroc | SpkMixer tuned (OR, test-selected) | DNN Informer | -4.70 | +9.06 / -5.18 / -17.98 | 3 / 6 | A worse | -0.0344 | 0.069 |
| aucroc | SpkMixer tuned (OR, test-selected) | DNN Autoformer | +4.31 | +19.65 / +2.27 / -8.99 | 5 / 4 | no clear difference | +0.0194 | 0.069 |
| aucroc | SpkMixer tuned (OR, test-selected) | DNN FEDformer | +4.68 | +17.39 / +5.84 / -9.18 | 6 / 3 | A better | +0.0206 | 0.069 |
| pa_f1 | SpkMixer tuned (OR, test-selected) | DNN ETSformer | +4.27 | +12.23 / -0.19 / +0.78 | 7 / 2 | A better | +0.0283 | 0.086 |
| pa_f1 | SpkMixer tuned (OR, test-selected) | DNN PatchTST | -2.79 | -5.68 / -2.44 / -0.25 | 1 / 8 | A worse | -0.0214 | 0.017 |
| pa_f1 | SpkMixer tuned (OR, test-selected) | DNN Informer | -0.26 | +1.75 / -8.28 / +5.76 | 5 / 4 | no clear difference | +0.0008 | 0.069 |
| pa_f1 | SpkMixer tuned (OR, test-selected) | DNN Autoformer | -3.73 | -7.57 / -11.95 / +8.33 | 3 / 6 | A worse | -0.0265 | 0.069 |
| pa_f1 | SpkMixer tuned (OR, test-selected) | DNN FEDformer | -1.19 | -7.60 / -2.15 / +6.17 | 3 / 6 | no clear difference | -0.0069 | 0.069 |
| raw_f1 | SpkMixer tuned (OR, test-selected) | DNN ETSformer | -1.56 | +11.73 / -18.30 / +1.89 | 6 / 3 | no clear difference | +0.0009 | 0.086 |
| raw_f1 | SpkMixer tuned (OR, test-selected) | DNN PatchTST | +11.32 | +14.33 / -6.72 / +26.35 | 7 / 2 | A better | +0.0062 | 0.017 |
| raw_f1 | SpkMixer tuned (OR, test-selected) | DNN Informer | -12.09 | -19.57 / +45.93 / -62.63 | 3 / 6 | A worse | -0.0337 | 0.069 |
| raw_f1 | SpkMixer tuned (OR, test-selected) | DNN Autoformer | +34.74 | -10.36 / +45.98 / +68.61 | 6 / 3 | A better | +0.0072 | 0.069 |
| raw_f1 | SpkMixer tuned (OR, test-selected) | DNN FEDformer | +30.57 | -13.03 / +34.00 / +70.75 | 6 / 3 | A better | +0.0060 | 0.069 |
| aucpr | SpkMixer start (11-19 G5) | DNN ETSformer | +2.10 | +2.36 / +7.97 / -4.03 | 6 / 3 | A better | -0.0015 | 0.086 |
| aucpr | SpkMixer start (11-19 G5) | DNN PatchTST | +2.92 | +1.29 / +2.94 / +4.51 | 8 / 1 | A better | +0.0074 | 0.017 |
| aucpr | SpkMixer start (11-19 G5) | DNN Informer | -15.52 | -15.71 / -3.87 / -26.98 | 0 / 9 | A worse | -0.0588 | 0.068 |
| aucpr | SpkMixer start (11-19 G5) | DNN Autoformer | -4.21 | +2.57 / +2.05 / -17.26 | 5 / 4 | no clear difference | -0.0252 | 0.068 |
| aucpr | SpkMixer start (11-19 G5) | DNN FEDformer | -3.65 | +0.30 / +5.82 / -17.07 | 5 / 4 | no clear difference | -0.0246 | 0.068 |
| aucroc | SpkMixer start (11-19 G5) | DNN ETSformer | +3.61 | +1.71 / +12.03 / -2.90 | 6 / 3 | A better | +0.0134 | 0.086 |
| aucroc | SpkMixer start (11-19 G5) | DNN PatchTST | +1.93 | +1.56 / +1.56 / +2.69 | 9 / 0 | no clear difference | +0.0106 | 0.017 |
| aucroc | SpkMixer start (11-19 G5) | DNN Informer | -8.74 | +1.44 / -9.27 / -18.39 | 2 / 7 | A worse | -0.0574 | 0.068 |
| aucroc | SpkMixer start (11-19 G5) | DNN Autoformer | -0.10 | +11.30 / -2.15 / -9.44 | 4 / 5 | no clear difference | -0.0035 | 0.068 |
| aucroc | SpkMixer start (11-19 G5) | DNN FEDformer | +0.28 | +9.20 / +1.27 / -9.63 | 5 / 4 | no clear difference | -0.0023 | 0.068 |
| pa_f1 | SpkMixer start (11-19 G5) | DNN ETSformer | -12.92 | -38.01 / +1.58 / -2.34 | 3 / 6 | A worse | -0.0892 | 0.086 |
| pa_f1 | SpkMixer start (11-19 G5) | DNN PatchTST | -17.32 | -47.90 / -0.70 / -3.34 | 0 / 9 | A worse | -0.1388 | 0.017 |
| pa_f1 | SpkMixer start (11-19 G5) | DNN Informer | -15.97 | -43.76 / -6.65 / +2.48 | 3 / 6 | A worse | -0.1167 | 0.068 |
| pa_f1 | SpkMixer start (11-19 G5) | DNN Autoformer | -18.13 | -48.95 / -10.40 / +4.98 | 3 / 6 | A worse | -0.1439 | 0.068 |
| pa_f1 | SpkMixer start (11-19 G5) | DNN FEDformer | -15.49 | -48.96 / -0.41 / +2.89 | 3 / 6 | A worse | -0.1243 | 0.068 |
| raw_f1 | SpkMixer start (11-19 G5) | DNN ETSformer | -0.35 | +13.78 / -11.56 / -3.28 | 3 / 6 | no clear difference | +0.0012 | 0.086 |
| raw_f1 | SpkMixer start (11-19 G5) | DNN PatchTST | +12.33 | +16.39 / +0.65 / +19.94 | 7 / 2 | A better | +0.0065 | 0.017 |
| raw_f1 | SpkMixer start (11-19 G5) | DNN Informer | -8.28 | -18.11 / +57.82 / -64.54 | 3 / 6 | A worse | -0.0334 | 0.068 |
| raw_f1 | SpkMixer start (11-19 G5) | DNN Autoformer | +35.94 | -8.75 / +56.54 / +60.04 | 6 / 3 | A better | +0.0075 | 0.068 |
| raw_f1 | SpkMixer start (11-19 G5) | DNN FEDformer | +31.58 | -11.53 / +44.21 / +62.05 | 6 / 3 | A better | +0.0062 | 0.068 |

## Count over the five DNNs

| A | metric | mean higher | mean higher by >= 0.001 | better (AD rule) | worse (AD rule) |
|---|---|--:|--:|--:|--:|
| SpkMixer tuned (OR, test-selected) | aucpr | 2 / 5 | 2 / 5 | 2 / 5 | 1 / 5 |
| SpkMixer tuned (OR, test-selected) | aucroc | 4 / 5 | 4 / 5 | 3 / 5 | 1 / 5 |
| SpkMixer tuned (OR, test-selected) | pa_f1 | 2 / 5 | 1 / 5 | 1 / 5 | 2 / 5 |
| SpkMixer tuned (OR, test-selected) | raw_f1 | 4 / 5 | 3 / 5 | 3 / 5 | 1 / 5 |
| SpkMixer start (11-19 G5) | aucpr | 1 / 5 | 1 / 5 | 2 / 5 | 1 / 5 |
| SpkMixer start (11-19 G5) | aucroc | 2 / 5 | 2 / 5 | 1 / 5 | 1 / 5 |
| SpkMixer start (11-19 G5) | pa_f1 | 0 / 5 | 0 / 5 | 0 / 5 | 5 / 5 |
| SpkMixer start (11-19 G5) | raw_f1 | 4 / 5 | 4 / 5 | 3 / 5 | 1 / 5 |
