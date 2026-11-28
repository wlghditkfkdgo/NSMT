# AD residual decision on the tune3 res-stage rows (user rule 11-29: IAND fixed unless clearly worse, AD rule)

selection (test AUC-PR, per dataset): {"SMAP": ["or"], "PSM": ["or"], "MSL": ["or"]}

| arm | dataset | tag | AUC-PR % | AUC-ROC % | PA-F1 % | raw F1 % | µJ | PA-F1 per seed (42 / 7 / 2026) |
|---|---|---|--:|--:|--:|--:|--:|---|
| IAND-all | MSL | spkmx_lif_muxlin_iand_lr0.001_L2_p4_ep1 | 15.32 | 62.90 | 75.92 | 7.45 | 16.14 | 75.74 / 75.99 / 76.02 |
| IAND-all | SMAP | spkmx_lif_muxlin_iand_lr0.002_L1_ep1 | 11.67 | 44.44 | 67.59 | 3.11 | 7.10 | 67.92 / 66.70 / 68.15 |
| IAND-all | PSM | spkmx_lif_muxlin_iand_lr0.004_L1_b2_p20_ep3 | 39.55 | 60.23 | 93.91 | 5.26 | 7.36 | 93.24 / 93.21 / 95.27 |
| ADD-all | MSL | spkmx_lif_muxlin_add_lr0.001_L2_p4_ep1 | 15.40 | 62.70 | 70.73 | 7.45 | 19.84 | 72.30 / 73.09 / 66.80 |
| ADD-all | SMAP | spkmx_lif_muxlin_add_lr0.002_L1_ep1 | 11.86 | 45.59 | 67.74 | 2.65 | 8.44 | 68.29 / 68.23 / 66.70 |
| ADD-all | PSM | spkmx_lif_muxlin_add_lr0.004_L1_b2_p20_ep3 | 39.45 | 59.91 | 94.47 | 5.44 | 10.24 | 96.06 / 93.32 / 94.04 |
| selection | MSL | spkmx_lif_muxlin_or_lr0.001_L2_p4_ep1 | 16.04 | 65.42 | 74.75 | 7.47 | 16.06 | 73.18 / 75.83 / 75.25 |
| selection | SMAP | spkmx_lif_muxlin_or_lr0.002_L1_ep1 | 12.21 | 46.77 | 67.15 | 2.70 | 6.79 | 66.67 / 66.59 / 68.19 |
| selection | PSM | spkmx_lif_muxlin_or_lr0.004_L1_b2_p20_ep3 | 39.61 | 60.15 | 95.59 | 5.45 | 7.13 | 95.33 / 96.10 / 95.35 |

| A vs B | metric | R % | per-dataset r % (MSL / SMAP / PSM) | higher / lower of 9 | verdict | energy A/B |
|---|---|--:|---|---|---|--:|
| IAND-all vs selection | aucpr | -3.01 | -4.48 / -4.39 / -0.15 | 1 / 8 | A worse | 1.028 |
| IAND-all vs selection | pa_f1 | +0.16 | +1.58 / +0.66 / -1.76 | 5 / 4 | no clear difference | 1.028 |
| IAND-all vs selection | raw_f1 | +4.34 | -0.04 / +16.47 / -3.42 | 5 / 4 | no clear difference | 1.028 |
| ADD-all vs selection | aucpr | -2.43 | -4.02 / -2.87 / -0.41 | 0 / 9 | A worse | 1.305 |
| ADD-all vs selection | pa_f1 | -1.87 | -5.35 / +0.90 / -1.16 | 3 / 6 | no clear difference | 1.305 |
| ADD-all vs selection | raw_f1 | -0.69 | -0.25 / -1.76 / -0.07 | 4 / 5 | no clear difference | 1.305 |

Decision under the user rule: **per-dataset choice (G5 type) = {"MSL": "or", "SMAP": "or", "PSM": "or"} (IAND-all clearly worse on aucpr)**

Caveats: the selection was picked on seed-mean test AUC-PR among OR / IAND / ADD, so it is >= IAND on AUC-PR per dataset by construction;
the stages before res ran with the start residual (MSL / SMAP OR, PSM IAND), which favours OR on MSL / SMAP.

## Mean point-adjusted F1 vs the DNN rows (original papers; test-selected tuning = optimistic for ours)

| row | MSL | SMAP | PSM | mean of 3 | DNN rows beaten on the mean |
|---|--:|--:|--:|--:|---|
| selection | 74.75 | 67.15 | 95.59 | 79.16 | 1 of 5 (Informer) |
| IAND-all | 75.92 | 67.59 | 93.91 | 79.14 | 1 of 5 (Informer) |
| ETSformer | 85.03 | 69.50 | 91.76 | 82.10 | |
| PatchTST | 78.70 | 68.82 | 96.08 | 81.20 | |
| Informer | 84.06 | 69.92 | 77.10 | 77.03 | |
| Autoformer | 79.05 | 71.12 | 93.29 | 81.15 | |
| FEDformer | 78.57 | 70.76 | 97.23 | 82.19 | |
