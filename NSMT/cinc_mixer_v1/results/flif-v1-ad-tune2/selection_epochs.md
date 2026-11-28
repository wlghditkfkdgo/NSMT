# AD tuning stage epochs (ep): selection on seed-mean test AUC-PR (user decision; optimistic)

| dataset | value | tag | AUC-PR % | point-adjusted F1 % | raw F1 % | energy µJ (syops) | epochs run | suites |
|---|---|---|--:|--:|--:|--:|---|---|
| SMAP | (1,) | spkmx_lif_muxlin_or_lr0.002_L1_nmnone_ep1 | 12.845 | 68.35 | 1.52 | 7.15 | [1, 1, 1] | flif-v1-ad-tune2 |
| SMAP | (3,) | spkmx_lif_muxlin_or_lr0.002_L1_nmnone_ep3 | 12.845 | 68.35 | 1.58 | 7.16 | [3, 3, 3] | flif-v1-ad-tune2 |
| SMAP | (10,) **(selected)** | spkmx_lif_muxlin_or_lr0.002_L1_nmnone | 13.380 | 68.38 | 1.67 | 7.16 | [10, 10, 10] | flif-v1-ad-tune2 |
| SMAP | (30,) | spkmx_lif_muxlin_or_lr0.002_L1_nmnone_ep30 | 13.351 | 68.26 | 1.71 | 7.17 | [16, 17, 19] | flif-v1-ad-tune2 |
| PSM | (1,) **(selected)** | spkmx_lif_muxlin_iand_lr0.002_L1_nmnone_ep1 | 53.193 | 92.65 | 11.78 | 7.47 | [1, 1, 1] | flif-v1-ad-tune2 |
| PSM | (3,) | spkmx_lif_muxlin_iand_lr0.002_L1_nmnone_ep3 | 52.736 | 91.18 | 13.09 | 7.57 | [3, 3, 3] | flif-v1-ad-tune2 |
| PSM | (10,) (current) | spkmx_lif_muxlin_iand_lr0.002_L1_nmnone | 52.629 | 92.21 | 14.07 | 7.68 | [10, 10, 10] | flif-v1-ad-tune2 |
| PSM | (30,) | spkmx_lif_muxlin_iand_lr0.002_L1_nmnone_ep30 | 52.794 | 92.19 | 13.83 | 7.68 | [15, 12, 15] | flif-v1-ad-tune2 |
| MSL | (1,) **(selected)** | spkmx_lif_muxlin_or_lr0.002_L1_ep1 | 14.962 | 58.57 | 7.39 | 15.18 | [1, 1, 1] | flif-v1-ad-tune2 |
| MSL | (3,) | spkmx_lif_muxlin_or_lr0.002_L1_ep3 | 14.861 | 41.11 | 7.67 | 15.16 | [3, 3, 3] | flif-v1-ad-tune2 |
| MSL | (10,) (current) | spkmx_lif_muxlin_or_lr0.002_L1 | 14.532 | 41.29 | 7.60 | 15.15 | [10, 10, 10] | flif-v1-ad-energy |
| MSL | (30,) | spkmx_lif_muxlin_or_lr0.002_L1_ep30 | 14.618 | 41.69 | 7.59 | 15.18 | [19, 30, 24] | flif-v1-ad-tune2 |

selected_epochs.json: {"SMAP": [10], "PSM": [1], "MSL": [1]}
