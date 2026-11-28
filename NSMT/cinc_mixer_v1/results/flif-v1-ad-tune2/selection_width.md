# AD tuning stage width (emb): selection on seed-mean test AUC-PR (user decision; optimistic)

| dataset | value | tag | AUC-PR % | point-adjusted F1 % | raw F1 % | energy µJ (syops) | epochs run | suites |
|---|---|---|--:|--:|--:|--:|---|---|
| SMAP | (32,) **(selected)** | spkmx_lif_muxlin_or_lr0.002_L1_e32_nmnone | 14.171 | 67.88 | 1.47 | 3.53 | [10, 10, 10] | flif-v1-ad-tune2 |
| SMAP | (64,) (current) | spkmx_lif_muxlin_or_lr0.002_L1_nmnone | 13.380 | 68.38 | 1.67 | 7.16 | [10, 10, 10] | flif-v1-ad-tune2 |
| SMAP | (128,) | spkmx_lif_muxlin_or_lr0.002_L1_e128_nmnone | 13.417 | 69.15 | 1.79 | 14.71 | [10, 10, 10] | flif-v1-ad-tune2 |
| PSM | (32,) | spkmx_lif_muxlin_iand_lr0.002_L1_e32_nmnone_ep1 | 52.701 | 91.47 | 10.18 | 3.65 | [1, 1, 1] | flif-v1-ad-tune2 |
| PSM | (64,) (current) | spkmx_lif_muxlin_iand_lr0.002_L1_nmnone_ep1 | 53.193 | 92.65 | 11.78 | 7.47 | [1, 1, 1] | flif-v1-ad-tune2 |
| PSM | (128,) **(selected)** | spkmx_lif_muxlin_iand_lr0.002_L1_e128_nmnone_ep1 | 54.062 | 91.26 | 13.49 | 15.59 | [1, 1, 1] | flif-v1-ad-tune2 |
| MSL | (32,) | spkmx_lif_muxlin_or_lr0.002_L1_e32_ep1 | 14.665 | 74.95 | 6.60 | 7.55 | [1, 1, 1] | flif-v1-ad-tune2 |
| MSL | (64,) **(selected)** | spkmx_lif_muxlin_or_lr0.002_L1_ep1 | 14.962 | 58.57 | 7.39 | 15.18 | [1, 1, 1] | flif-v1-ad-tune2 |
| MSL | (128,) | spkmx_lif_muxlin_or_lr0.002_L1_e128_ep1 | 14.661 | 51.87 | 7.58 | 30.61 | [1, 1, 1] | flif-v1-ad-tune2 |

selected_width.json: {"SMAP": [32], "PSM": [128], "MSL": [64]}
