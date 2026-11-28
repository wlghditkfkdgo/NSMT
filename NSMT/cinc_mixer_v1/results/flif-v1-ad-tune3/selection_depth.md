# AD tuning stage depth (bl, ml): selection on seed-mean test AUC-PR (user decision; optimistic)

| dataset | value | tag | AUC-PR % | point-adjusted F1 % | raw F1 % | energy µJ (syops) | epochs run | suites |
|---|---|---|--:|--:|--:|--:|---|---|
| SMAP | (1, 1) **(selected)** | spkmx_lif_muxlin_or_lr0.002_L1_ep1 | 12.209 | 67.15 | 2.70 | 6.79 | [1, 1, 1] | flif-v1-ad-tune3 |
| SMAP | (1, 2) | spkmx_lif_muxlin_or_lr0.002_L2_ep1 | 12.030 | 66.51 | 2.21 | 6.91 | [1, 1, 1] | flif-v1-ad-tune3 |
| SMAP | (2, 1) | spkmx_lif_muxlin_or_lr0.002_L1_b2_ep1 | 11.934 | 67.15 | 2.25 | 7.18 | [1, 1, 1] | flif-v1-ad-tune3 |
| PSM | (1, 1) (current) | spkmx_lif_muxlin_iand_lr0.002_L1_ep3 | 39.296 | 92.64 | 5.18 | 7.52 | [3, 3, 3] | flif-v1-ad-tune3 |
| PSM | (1, 2) | spkmx_lif_muxlin_iand_lr0.002_L2_ep3 | 39.176 | 92.66 | 5.14 | 7.81 | [3, 3, 3] | flif-v1-ad-tune3 |
| PSM | (2, 1) **(selected)** | spkmx_lif_muxlin_iand_lr0.002_L1_b2_ep3 | 39.365 | 92.59 | 5.27 | 8.31 | [3, 3, 3] | flif-v1-ad-tune3 |
| MSL | (1, 1) (current) | spkmx_lif_muxlin_or_lr0.002_L1_ep1 | 14.962 | 58.57 | 7.39 | 15.18 | [1, 1, 1] | flif-v1-ad-tune2 |
| MSL | (1, 2) **(selected)** | spkmx_lif_muxlin_or_lr0.002_L2_ep1 | 14.968 | 58.79 | 7.48 | 15.34 | [1, 1, 1] | flif-v1-ad-tune3 |
| MSL | (2, 1) | spkmx_lif_muxlin_or_lr0.002_L1_b2_ep1 | 14.844 | 68.93 | 7.03 | 15.69 | [1, 1, 1] | flif-v1-ad-tune3 |

selected_depth.json: {"SMAP": [1, 1], "PSM": [2, 1], "MSL": [1, 2]}
