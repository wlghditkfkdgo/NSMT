# AD tuning stage width (emb): selection on seed-mean test AUC-PR (user decision; optimistic)

| dataset | value | tag | AUC-PR % | point-adjusted F1 % | raw F1 % | energy µJ (syops) | epochs run | suites |
|---|---|---|--:|--:|--:|--:|---|---|
| SMAP | (32,) | spkmx_lif_muxlin_or_lr0.002_L1_e32_ep1 | 11.655 | 66.60 | 2.12 | 3.33 | [1, 1, 1] | flif-v1-ad-tune3 |
| SMAP | (64,) **(selected)** | spkmx_lif_muxlin_or_lr0.002_L1_ep1 | 12.209 | 67.15 | 2.70 | 6.79 | [1, 1, 1] | flif-v1-ad-tune3 |
| SMAP | (128,) | spkmx_lif_muxlin_or_lr0.002_L1_e128_ep1 | 11.684 | 68.09 | 2.84 | 14.38 | [1, 1, 1] | flif-v1-ad-tune3 |
| PSM | (32,) | spkmx_lif_muxlin_iand_lr0.002_L1_e32_ep3 | 38.793 | 92.97 | 5.06 | 3.66 | [3, 3, 3] | flif-v1-ad-tune3 |
| PSM | (64,) **(selected)** | spkmx_lif_muxlin_iand_lr0.002_L1_ep3 | 39.296 | 92.64 | 5.18 | 7.52 | [3, 3, 3] | flif-v1-ad-tune3 |
| PSM | (128,) | spkmx_lif_muxlin_iand_lr0.002_L1_e128_ep3 | 39.101 | 93.57 | 4.85 | 15.55 | [3, 3, 3] | flif-v1-ad-tune3 |
| MSL | (32,) | spkmx_lif_muxlin_or_lr0.002_L1_e32_ep1 | 14.665 | 74.95 | 6.60 | 7.55 | [1, 1, 1] | flif-v1-ad-tune2 |
| MSL | (64,) **(selected)** | spkmx_lif_muxlin_or_lr0.002_L1_ep1 | 14.962 | 58.57 | 7.39 | 15.18 | [1, 1, 1] | flif-v1-ad-tune2 |
| MSL | (128,) | spkmx_lif_muxlin_or_lr0.002_L1_e128_ep1 | 14.661 | 51.87 | 7.58 | 30.61 | [1, 1, 1] | flif-v1-ad-tune2 |

selected_width.json: {"SMAP": [64], "PSM": [64], "MSL": [64]}
