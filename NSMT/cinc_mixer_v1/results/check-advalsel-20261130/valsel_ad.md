# AD: label-free re-selection by validation MSE (valsel_ad.py; rule in the docstring)

## Selected settings (lowest seed-mean validation MSE in the tune3 pool)

| dataset | pool size | selected (val-MSE) | test-selected (tuned) | Spearman(val MSE, test AUC-PR) | selected rank by test AUC-PR | tuned rank by val MSE |
|---|--:|---|---|--:|--:|--:|
| MSL | 15 | `spkmx_lif_muxlin_or_lr0.002_L1_ep30` | `spkmx_lif_muxlin_or_lr0.001_L2_p4_ep1` | -0.100 | 13 / 15 | 9 / 15 |
| SMAP | 15 | `spkmx_lif_muxlin_or_lr0.002_L1_ep30` | `spkmx_lif_muxlin_or_lr0.002_L1_ep1` | +0.132 | 10 / 15 | 11 / 15 |
| PSM | 15 | `spkmx_lif_muxlin_iand_lr0.002_L1_e128_ep3` | `spkmx_lif_muxlin_or_lr0.004_L1_b2_p20_ep3` | +0.628 | 12 / 15 | 15 / 15 |

## Pool (seed means; sorted by validation MSE)

### MSL

| tag | first stage | val MSE | test AUC-PR % | energy µJ |
|---|---|--:|--:|--:|
| `spkmx_lif_muxlin_or_lr0.002_L1_ep30` **(selected)** | epochs | 0.016976 | 14.62 | 15.18 |
| `spkmx_lif_muxlin_or_lr0.002_L1` | epochs | 0.020087 | 14.53 | 15.15 |
| `spkmx_lif_muxlin_or_lr0.004_L2_p4_ep1` | lr | 0.022660 | 15.00 | 16.05 |
| `spkmx_lif_muxlin_add_lr0.001_L2_p4_ep1` | res | 0.026516 | 15.40 | 19.84 |
| `spkmx_lif_muxlin_or_lr0.002_L1_e128_ep1` | width | 0.030206 | 14.66 | 30.61 |
| `spkmx_lif_muxlin_or_lr0.002_L2_p4_ep1` | patch | 0.031018 | 15.94 | 16.04 |
| `spkmx_lif_muxlin_iand_lr0.001_L2_p4_ep1` | res | 0.035011 | 15.32 | 16.14 |
| `spkmx_lif_muxlin_or_lr0.002_L1_ep3` | epochs | 0.037316 | 14.86 | 15.16 |
| `spkmx_lif_muxlin_or_lr0.001_L2_p4_ep1` (tuned) | lr | 0.050297 | 16.04 | 16.06 |
| `spkmx_lif_muxlin_or_lr0.002_L2_mlp2_ep1` | patch | 0.067353 | 14.89 | 15.45 |
| `spkmx_lif_muxlin_or_lr0.002_L2_ep1` | depth | 0.070328 | 14.97 | 15.34 |
| `spkmx_lif_muxlin_or_lr0.002_L1_ep1` | epochs | 0.071690 | 14.96 | 15.18 |
| `spkmx_lif_muxlin_or_lr0.002_L1_b2_ep1` | depth | 0.086718 | 14.84 | 15.69 |
| `spkmx_lif_muxlin_or_lr0.002_L1_e32_ep1` | width | 0.151840 | 14.67 | 7.55 |
| `spkmx_lif_muxlin_or_lr0.002_L2_p20_ep1` | patch | 0.174899 | 14.45 | 14.90 |

### SMAP

| tag | first stage | val MSE | test AUC-PR % | energy µJ |
|---|---|--:|--:|--:|
| `spkmx_lif_muxlin_or_lr0.002_L1_ep30` **(selected)** | epochs | 0.010936 | 11.88 | 7.16 |
| `spkmx_lif_muxlin_or_lr0.002_L1` | epochs | 0.012058 | 11.82 | 7.13 |
| `spkmx_lif_muxlin_or_lr0.002_L1_e128_ep1` | width | 0.016379 | 11.68 | 14.38 |
| `spkmx_lif_muxlin_or_lr0.002_L1_p4_ep1` | patch | 0.018979 | 12.18 | 7.55 |
| `spkmx_lif_muxlin_or_lr0.002_L1_ep3` | epochs | 0.022650 | 12.03 | 7.05 |
| `spkmx_lif_muxlin_add_lr0.002_L1_ep1` | res | 0.024501 | 11.86 | 8.44 |
| `spkmx_lif_muxlin_iand_lr0.002_L1_ep1` | res | 0.028620 | 11.67 | 7.10 |
| `spkmx_lif_muxlin_or_lr0.004_L1_ep1` | lr | 0.030822 | 12.08 | 6.98 |
| `spkmx_lif_muxlin_or_lr0.002_L2_ep1` | depth | 0.039579 | 12.03 | 6.91 |
| `spkmx_lif_muxlin_or_lr0.002_L1_mlp2_ep1` | patch | 0.039713 | 12.20 | 7.03 |
| `spkmx_lif_muxlin_or_lr0.002_L1_ep1` (tuned) | epochs | 0.040598 | 12.21 | 6.79 |
| `spkmx_lif_muxlin_or_lr0.002_L1_b2_ep1` | depth | 0.045074 | 11.93 | 7.18 |
| `spkmx_lif_muxlin_or_lr0.001_L1_ep1` | lr | 0.053363 | 12.01 | 6.95 |
| `spkmx_lif_muxlin_or_lr0.002_L1_e32_ep1` | width | 0.078861 | 11.66 | 3.33 |
| `spkmx_lif_muxlin_or_lr0.002_L1_p20_ep1` | patch | 0.089338 | 11.89 | 6.45 |

### PSM

| tag | first stage | val MSE | test AUC-PR % | energy µJ |
|---|---|--:|--:|--:|
| `spkmx_lif_muxlin_iand_lr0.002_L1_e128_ep3` **(selected)** | width | 0.006893 | 39.10 | 15.55 |
| `spkmx_lif_muxlin_iand_lr0.002_L1_b2_p4_ep3` | patch | 0.008437 | 38.87 | 9.84 |
| `spkmx_lif_muxlin_iand_lr0.002_L1` | epochs | 0.012616 | 39.14 | 7.55 |
| `spkmx_lif_muxlin_iand_lr0.002_L1_ep30` | epochs | 0.012616 | 39.14 | 7.55 |
| `spkmx_lif_muxlin_iand_lr0.002_L1_ep3` | epochs | 0.012914 | 39.30 | 7.52 |
| `spkmx_lif_muxlin_iand_lr0.002_L2_ep3` | depth | 0.013645 | 39.18 | 7.81 |
| `spkmx_lif_muxlin_iand_lr0.002_L1_b2_ep3` | depth | 0.014523 | 39.36 | 8.31 |
| `spkmx_lif_muxlin_iand_lr0.002_L1_b2_mlp2_ep3` | patch | 0.014906 | 39.22 | 8.62 |
| `spkmx_lif_muxlin_iand_lr0.002_L1_ep1` | epochs | 0.019655 | 38.86 | 7.47 |
| `spkmx_lif_muxlin_add_lr0.004_L1_b2_p20_ep3` | res | 0.026426 | 39.45 | 10.24 |
| `spkmx_lif_muxlin_iand_lr0.002_L1_e32_ep3` | width | 0.026773 | 38.79 | 3.66 |
| `spkmx_lif_muxlin_iand_lr0.002_L1_b2_p20_ep3` | patch | 0.028983 | 39.51 | 7.33 |
| `spkmx_lif_muxlin_iand_lr0.004_L1_b2_p20_ep3` | lr | 0.029790 | 39.55 | 7.36 |
| `spkmx_lif_muxlin_iand_lr0.001_L1_b2_p20_ep3` | lr | 0.029821 | 39.39 | 7.32 |
| `spkmx_lif_muxlin_or_lr0.004_L1_b2_p20_ep3` (tuned) | res | 0.036512 | 39.61 | 7.13 |

## Test metrics % (seed means) and energy µJ

| row | MSL AUC-PR / ROC / PA-F1 | SMAP | PSM | mean AUC-PR | mean AUC-ROC | mean PA-F1 | mean raw F1 | mean energy |
|---|---|---|---|--:|--:|--:|--:|--:|
| SpkMixer val-MSE selected (label-free) | 14.62 / 61.26 / 41.69 | 11.88 / 44.97 / 67.88 | 39.10 / 59.78 / 93.57 | 21.87 | 55.34 | 67.72 | 5.13 | 12.63 |
| SpkMixer tuned (OR, test-selected) | 16.04 / 65.42 / 74.75 | 12.21 / 46.77 / 67.15 | 39.61 / 60.15 / 95.59 | 22.62 | 57.45 | 79.16 | 5.20 | 9.99 |
| SpkMixer start (11-19 G5) | 14.53 / 60.86 / 41.29 | 11.82 / 44.75 / 68.35 | 39.14 / 59.86 / 92.63 | 21.83 | 55.15 | 67.42 | 5.23 | 9.95 |
| DNN ETSformer | 14.20 / 59.84 / 66.86 | 10.95 / 39.95 / 67.30 | 40.80 / 61.67 / 94.86 | 21.98 | 53.82 | 76.34 | 5.11 | 113.33 |
| DNN PatchTST | 14.35 / 59.93 / 79.25 | 11.48 / 44.07 / 68.83 | 37.45 / 58.29 / 95.84 | 21.09 | 54.09 | 81.31 | 4.58 | 599.94 |
| DNN Informer | 17.24 / 60.00 / 73.66 | 12.29 / 49.33 / 73.21 | 53.61 / 73.34 / 90.39 | 27.72 | 60.89 | 79.09 | 8.57 | 144.26 |
| DNN Autoformer | 14.17 / 54.68 / 80.88 | 11.59 / 45.75 / 76.32 | 47.31 / 66.09 / 88.24 | 24.35 | 55.51 | 81.81 | 4.48 | 144.34 |
| DNN FEDformer | 14.49 / 55.73 / 80.89 | 11.17 / 44.20 / 68.62 | 47.20 / 66.23 / 90.04 | 24.29 | 55.39 | 79.85 | 4.61 | 144.34 |

## Readings of "comparable" (11-29 14:37): (가) >= weakest DNN, (나) % vs the DNN mean, (다) "A worse" for <= 2 of 5

| row | metric | mean | DNN min / mean / max | rank of 6 | (가) | (나) % | worse | (다) |
|---|---|--:|---|--:|---|--:|--:|---|
| SpkMixer val-MSE selected (label-free) | aucpr | 21.87 | 21.09 / 23.89 / 27.72 | 5 | pass | -8.46 | 1 / 5 | pass |
| SpkMixer val-MSE selected (label-free) | aucroc | 55.34 | 53.82 / 55.94 / 60.89 | 4 | pass | -1.08 | 1 / 5 | pass |
| SpkMixer val-MSE selected (label-free) | pa_f1 | 67.72 | 76.34 / 79.68 / 81.81 | 6 | fail | -15.01 | 5 / 5 | fail |
| SpkMixer val-MSE selected (label-free) | raw_f1 | 5.13 | 4.48 / 5.47 / 8.57 | 2 | pass | -6.24 | 2 / 5 | pass |
| SpkMixer tuned (OR, test-selected) | aucpr | 22.62 | 21.09 / 23.89 / 27.72 | 4 | pass | -5.30 | 1 / 5 | pass |
| SpkMixer tuned (OR, test-selected) | aucroc | 57.45 | 53.82 / 55.94 / 60.89 | 2 | pass | +2.70 | 1 / 5 | pass |
| SpkMixer tuned (OR, test-selected) | pa_f1 | 79.16 | 76.34 / 79.68 / 81.81 | 4 | pass | -0.65 | 2 / 5 | pass |
| SpkMixer tuned (OR, test-selected) | raw_f1 | 5.20 | 4.48 / 5.47 / 8.57 | 2 | pass | -4.86 | 1 / 5 | pass |
| SpkMixer start (11-19 G5) | aucpr | 21.83 | 21.09 / 23.89 / 27.72 | 5 | pass | -8.60 | 1 / 5 | pass |
| SpkMixer start (11-19 G5) | aucroc | 55.15 | 53.82 / 55.94 / 60.89 | 4 | pass | -1.40 | 1 / 5 | pass |
| SpkMixer start (11-19 G5) | pa_f1 | 67.42 | 76.34 / 79.68 / 81.81 | 6 | fail | -15.38 | 5 / 5 | fail |
| SpkMixer start (11-19 G5) | raw_f1 | 5.23 | 4.48 / 5.47 / 8.57 | 2 | pass | -4.40 | 1 / 5 | pass |

## AD rule, A vs each DNN

| A | metric | B | R % | per-dataset r % | higher / lower | verdict | mean Δ | energy A/B (upper bound) |
|---|---|---|--:|---|---|---|--:|--:|
| SpkMixer val-MSE selected (label-free) | aucpr | DNN ETSformer | +2.45 | +2.96 / +8.52 / -4.14 | 6 / 3 | A better | -0.0012 | 0.111 |
| SpkMixer val-MSE selected (label-free) | aucroc | DNN ETSformer | +3.97 | +2.39 / +12.56 / -3.02 | 6 / 3 | A better | +0.0152 | 0.111 |
| SpkMixer val-MSE selected (label-free) | pa_f1 | DNN ETSformer | -12.62 | -37.39 / +0.87 / -1.35 | 3 / 6 | A worse | -0.0862 | 0.111 |
| SpkMixer val-MSE selected (label-free) | raw_f1 | DNN ETSformer | -2.10 | +13.63 / -10.60 / -9.32 | 3 / 6 | A worse | +0.0002 | 0.111 |
| SpkMixer val-MSE selected (label-free) | aucpr | DNN PatchTST | +3.25 | +1.89 / +3.46 / +4.40 | 9 / 0 | A better | +0.0077 | 0.023 |
| SpkMixer val-MSE selected (label-free) | aucroc | DNN PatchTST | +2.28 | +2.23 / +2.04 / +2.57 | 9 / 0 | A better | +0.0124 | 0.023 |
| SpkMixer val-MSE selected (label-free) | pa_f1 | DNN PatchTST | -17.04 | -47.39 / -1.38 / -2.36 | 0 / 9 | A worse | -0.1359 | 0.023 |
| SpkMixer val-MSE selected (label-free) | raw_f1 | DNN PatchTST | +10.11 | +16.24 / +1.66 / +12.44 | 8 / 1 | A better | +0.0055 | 0.023 |
| SpkMixer val-MSE selected (label-free) | aucpr | DNN Informer | -15.22 | -15.22 / -3.38 / -27.06 | 0 / 9 | A worse | -0.0585 | 0.087 |
| SpkMixer val-MSE selected (label-free) | aucroc | DNN Informer | -8.40 | +2.12 / -8.85 / -18.48 | 3 / 6 | A worse | -0.0555 | 0.087 |
| SpkMixer val-MSE selected (label-free) | pa_f1 | DNN Informer | -15.66 | -43.22 / -7.28 / +3.52 | 3 / 6 | A worse | -0.1137 | 0.087 |
| SpkMixer val-MSE selected (label-free) | raw_f1 | DNN Informer | -8.49 | -18.22 / +59.50 / -66.75 | 3 / 6 | A worse | -0.0344 | 0.087 |
| SpkMixer val-MSE selected (label-free) | aucpr | DNN Autoformer | -3.87 | +3.17 / +2.56 / -17.35 | 6 / 3 | no clear difference | -0.0249 | 0.087 |
| SpkMixer val-MSE selected (label-free) | aucroc | DNN Autoformer | +0.27 | +12.04 / -1.69 / -9.55 | 3 / 6 | no clear difference | -0.0017 | 0.087 |
| SpkMixer val-MSE selected (label-free) | pa_f1 | DNN Autoformer | -17.81 | -48.45 / -11.03 / +6.04 | 3 / 6 | A worse | -0.1410 | 0.087 |
| SpkMixer val-MSE selected (label-free) | raw_f1 | DNN Autoformer | +33.03 | -8.86 / +57.92 / +50.04 | 6 / 3 | A better | +0.0065 | 0.087 |
| SpkMixer val-MSE selected (label-free) | aucpr | DNN FEDformer | -3.31 | +0.88 / +6.35 / -17.16 | 6 / 3 | no clear difference | -0.0242 | 0.087 |
| SpkMixer val-MSE selected (label-free) | aucroc | DNN FEDformer | +0.65 | +9.93 / +1.75 / -9.74 | 6 / 3 | no clear difference | -0.0005 | 0.087 |
| SpkMixer val-MSE selected (label-free) | pa_f1 | DNN FEDformer | -15.20 | -48.46 / -1.08 / +3.93 | 3 / 6 | A worse | -0.1214 | 0.087 |
| SpkMixer val-MSE selected (label-free) | raw_f1 | DNN FEDformer | +28.60 | -11.65 / +45.50 / +51.93 | 6 / 3 | A better | +0.0052 | 0.087 |
| SpkMixer tuned (OR, test-selected) | aucpr | DNN ETSformer | +7.22 | +13.00 / +11.53 / -2.88 | 6 / 3 | A better | +0.0064 | 0.086 |
| SpkMixer tuned (OR, test-selected) | aucroc | DNN ETSformer | +8.00 | +9.34 / +17.08 / -2.42 | 6 / 3 | A better | +0.0363 | 0.086 |
| SpkMixer tuned (OR, test-selected) | pa_f1 | DNN ETSformer | +4.27 | +12.23 / -0.19 / +0.78 | 7 / 2 | A better | +0.0283 | 0.086 |
| SpkMixer tuned (OR, test-selected) | raw_f1 | DNN ETSformer | -1.56 | +11.73 / -18.30 / +1.89 | 6 / 3 | no clear difference | +0.0009 | 0.086 |
| SpkMixer tuned (OR, test-selected) | aucpr | DNN PatchTST | +7.98 | +11.83 / +6.34 / +5.76 | 9 / 0 | A better | +0.0153 | 0.017 |
| SpkMixer tuned (OR, test-selected) | aucroc | DNN PatchTST | +6.17 | +9.18 / +6.14 / +3.20 | 9 / 0 | A better | +0.0336 | 0.017 |
| SpkMixer tuned (OR, test-selected) | pa_f1 | DNN PatchTST | -2.79 | -5.68 / -2.44 / -0.25 | 1 / 8 | A worse | -0.0214 | 0.017 |
| SpkMixer tuned (OR, test-selected) | raw_f1 | DNN PatchTST | +11.32 | +14.33 / -6.72 / +26.35 | 7 / 2 | A better | +0.0062 | 0.017 |
| SpkMixer tuned (OR, test-selected) | aucpr | DNN Informer | -11.24 | -6.93 / -0.69 / -26.11 | 1 / 8 | A worse | -0.0509 | 0.069 |
| SpkMixer tuned (OR, test-selected) | aucroc | DNN Informer | -4.70 | +9.06 / -5.18 / -17.98 | 3 / 6 | A worse | -0.0344 | 0.069 |
| SpkMixer tuned (OR, test-selected) | pa_f1 | DNN Informer | -0.26 | +1.75 / -8.28 / +5.76 | 5 / 4 | no clear difference | +0.0008 | 0.069 |
| SpkMixer tuned (OR, test-selected) | raw_f1 | DNN Informer | -12.09 | -19.57 / +45.93 / -62.63 | 3 / 6 | A worse | -0.0337 | 0.069 |
| SpkMixer tuned (OR, test-selected) | aucpr | DNN Autoformer | +0.80 | +13.24 / +5.42 / -16.27 | 6 / 3 | no clear difference | -0.0173 | 0.069 |
| SpkMixer tuned (OR, test-selected) | aucroc | DNN Autoformer | +4.31 | +19.65 / +2.27 / -8.99 | 5 / 4 | no clear difference | +0.0194 | 0.069 |
| SpkMixer tuned (OR, test-selected) | pa_f1 | DNN Autoformer | -3.73 | -7.57 / -11.95 / +8.33 | 3 / 6 | A worse | -0.0265 | 0.069 |
| SpkMixer tuned (OR, test-selected) | raw_f1 | DNN Autoformer | +34.74 | -10.36 / +45.98 / +68.61 | 6 / 3 | A better | +0.0072 | 0.069 |
| SpkMixer tuned (OR, test-selected) | aucpr | DNN FEDformer | +1.32 | +10.72 / +9.31 / -16.08 | 6 / 3 | no clear difference | -0.0167 | 0.069 |
| SpkMixer tuned (OR, test-selected) | aucroc | DNN FEDformer | +4.68 | +17.39 / +5.84 / -9.18 | 6 / 3 | A better | +0.0206 | 0.069 |
| SpkMixer tuned (OR, test-selected) | pa_f1 | DNN FEDformer | -1.19 | -7.60 / -2.15 / +6.17 | 3 / 6 | no clear difference | -0.0069 | 0.069 |
| SpkMixer tuned (OR, test-selected) | raw_f1 | DNN FEDformer | +30.57 | -13.03 / +34.00 / +70.75 | 6 / 3 | A better | +0.0060 | 0.069 |
| SpkMixer start (11-19 G5) | aucpr | DNN ETSformer | +2.10 | +2.36 / +7.97 / -4.03 | 6 / 3 | A better | -0.0015 | 0.086 |
| SpkMixer start (11-19 G5) | aucroc | DNN ETSformer | +3.61 | +1.71 / +12.03 / -2.90 | 6 / 3 | A better | +0.0134 | 0.086 |
| SpkMixer start (11-19 G5) | pa_f1 | DNN ETSformer | -12.92 | -38.01 / +1.58 / -2.34 | 3 / 6 | A worse | -0.0892 | 0.086 |
| SpkMixer start (11-19 G5) | raw_f1 | DNN ETSformer | -0.35 | +13.78 / -11.56 / -3.28 | 3 / 6 | no clear difference | +0.0012 | 0.086 |
| SpkMixer start (11-19 G5) | aucpr | DNN PatchTST | +2.92 | +1.29 / +2.94 / +4.51 | 8 / 1 | A better | +0.0074 | 0.017 |
| SpkMixer start (11-19 G5) | aucroc | DNN PatchTST | +1.93 | +1.56 / +1.56 / +2.69 | 9 / 0 | no clear difference | +0.0106 | 0.017 |
| SpkMixer start (11-19 G5) | pa_f1 | DNN PatchTST | -17.32 | -47.90 / -0.70 / -3.34 | 0 / 9 | A worse | -0.1388 | 0.017 |
| SpkMixer start (11-19 G5) | raw_f1 | DNN PatchTST | +12.33 | +16.39 / +0.65 / +19.94 | 7 / 2 | A better | +0.0065 | 0.017 |
| SpkMixer start (11-19 G5) | aucpr | DNN Informer | -15.52 | -15.71 / -3.87 / -26.98 | 0 / 9 | A worse | -0.0588 | 0.068 |
| SpkMixer start (11-19 G5) | aucroc | DNN Informer | -8.74 | +1.44 / -9.27 / -18.39 | 2 / 7 | A worse | -0.0574 | 0.068 |
| SpkMixer start (11-19 G5) | pa_f1 | DNN Informer | -15.97 | -43.76 / -6.65 / +2.48 | 3 / 6 | A worse | -0.1167 | 0.068 |
| SpkMixer start (11-19 G5) | raw_f1 | DNN Informer | -8.28 | -18.11 / +57.82 / -64.54 | 3 / 6 | A worse | -0.0334 | 0.068 |
| SpkMixer start (11-19 G5) | aucpr | DNN Autoformer | -4.21 | +2.57 / +2.05 / -17.26 | 5 / 4 | no clear difference | -0.0252 | 0.068 |
| SpkMixer start (11-19 G5) | aucroc | DNN Autoformer | -0.10 | +11.30 / -2.15 / -9.44 | 4 / 5 | no clear difference | -0.0035 | 0.068 |
| SpkMixer start (11-19 G5) | pa_f1 | DNN Autoformer | -18.13 | -48.95 / -10.40 / +4.98 | 3 / 6 | A worse | -0.1439 | 0.068 |
| SpkMixer start (11-19 G5) | raw_f1 | DNN Autoformer | +35.94 | -8.75 / +56.54 / +60.04 | 6 / 3 | A better | +0.0075 | 0.068 |
| SpkMixer start (11-19 G5) | aucpr | DNN FEDformer | -3.65 | +0.30 / +5.82 / -17.07 | 5 / 4 | no clear difference | -0.0246 | 0.068 |
| SpkMixer start (11-19 G5) | aucroc | DNN FEDformer | +0.28 | +9.20 / +1.27 / -9.63 | 5 / 4 | no clear difference | -0.0023 | 0.068 |
| SpkMixer start (11-19 G5) | pa_f1 | DNN FEDformer | -15.49 | -48.96 / -0.41 / +2.89 | 3 / 6 | A worse | -0.1243 | 0.068 |
| SpkMixer start (11-19 G5) | raw_f1 | DNN FEDformer | +31.58 | -11.53 / +44.21 / +62.05 | 6 / 3 | A better | +0.0062 | 0.068 |

## val-MSE selected vs test-selected tuned (AD rule)

| metric | R % | higher / lower | verdict | mean Δ | energy ratio |
|---|--:|---|---|--:|--:|
| aucpr | -4.28 | 0 / 9 | A worse | -0.0076 | 1.394 |
| aucroc | -3.60 | 0 / 9 | A worse | -0.0211 | 1.394 |
| pa_f1 | -15.07 | 2 / 7 | A worse | -0.1145 | 1.394 |
| raw_f1 | +0.26 | 4 / 5 | no clear difference | -0.0008 | 1.394 |
