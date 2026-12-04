# Remaining NSMT forecasting datasets: summary (summarize_fcrest.py)

training sha b99853cbf; 48 head refits; ours = seed means (42 / 7 / 2026), head weight decay 3 (fixed in advance from ETT) unless noted

## K1 (SNN, main): ours vs SpikF (SpikF Table 11), dataset Avg; margin = SpikF - ours

| dataset | ours (wd 3) MSE / MAE | ours (trained head) | SpikF | margin MSE / MAE | verdict | cells lower MSE / MAE (of 4) |
|---|---|---|---|---|---|---|
| Weather | 0.2565 / 0.2738 | 0.2572 / 0.2744 | 0.245 / 0.265 | -0.0115 / -0.0088 | **SpikF better** | 0 / 0 |
| Electricity | 0.1918 / 0.2727 | 0.1939 / 0.2751 | 0.183 / 0.275 | -0.0088 / +0.0023 | **within 0.001 / mixed** | 0 / 3 |
| Traffic | 0.4914 / 0.2861 | 0.4936 / 0.2910 | 0.497 / 0.296 | +0.0056 / +0.0099 | **ours better** | 4 / 4 |
| Exchange | 0.3673 / 0.4035 | 0.3861 / 0.4110 | 0.360 / 0.402 | -0.0073 / -0.0015 | **SpikF better** | 2 / 2 |

## K2 (DNN): ours (wd 3) vs the 5 DNN rows, dataset Avg; margin = row - ours (MSE / MAE)

| dataset | Informer | FEDformer | PatchTST | ETSformer | Autoformer | rows beaten (both >= 0.001) |
|---|---|---|---|---|---|---|
| Weather | +0.3775 / +0.2742 ✓ | +0.0525 / +0.0862 ✓ | +0.0025 / +0.0072 ✓ | +0.0145 / +0.0602 ✓ | +0.0815 / +0.1082 ✓ | 5 / 5 |
| Electricity | +0.1192 / +0.1243 ✓ | +0.0222 / +0.0543 ✓ | +0.0132 / +0.0173 ✓ | +0.0162 / +0.0503 ✓ | +0.0352 / +0.0653 ✓ | 5 / 5 |
| Traffic | +0.2726 / +0.1299 ✓ | +0.1186 / +0.0899 ✓ | -0.0104 / +0.0179 | +0.1296 / +0.1099 ✓ | +0.1366 / +0.0929 ✓ | 4 / 5 |
| Exchange | +1.1827 / +0.5945 ✓ | +0.1517 / +0.0965 ✓ | -0.0003 / +0.0005 | +0.0427 / +0.0235 ✓ | +0.2457 / +0.1355 ✓ | 4 / 5 |

## K4 (report): head weight decay 3 vs trained head (A = wd 3, B = trained)

| dataset | MSE R % | MSE pairs lower (of 12) | MAE R % | MAE pairs lower | Avg d MSE / MAE |
|---|--:|--:|--:|--:|---|
| Weather | -0.338 | 9 | -0.249 | 8 | -0.00079 / -0.00064 |
| Electricity | -1.062 | 12 | -0.860 | 12 | -0.00210 / -0.00237 |
| Traffic | -0.441 | 11 | -1.701 | 12 | -0.00217 / -0.00493 |
| Exchange | -1.871 | 8 | -1.040 | 8 | -0.01885 / -0.00745 |

## Energy of ours (syops, uJ; logged, seed mean); SpikF energy not measured on these datasets

| dataset | H720 | mean of 4 horizons |
|---|--:|--:|
| Weather | 283.29 | 170.93 |
| Electricity | 7657.92 | 5449.87 |
| Traffic | 16070.47 | 11317.57 |
| Exchange | 36.88 | 22.45 |
