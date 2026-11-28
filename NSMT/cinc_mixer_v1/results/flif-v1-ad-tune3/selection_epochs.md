# AD tuning stage epochs (ep): selection on seed-mean test AUC-PR (user decision; optimistic)

| dataset | value | tag | AUC-PR % | point-adjusted F1 % | raw F1 % | energy µJ (syops) | epochs run | suites |
|---|---|---|--:|--:|--:|--:|---|---|
| SMAP | (1,) **(selected)** | spkmx_lif_muxlin_or_lr0.002_L1_ep1 | 12.209 | 67.15 | 2.70 | 6.79 | [1, 1, 1] | flif-v1-ad-tune3 |
| SMAP | (3,) | spkmx_lif_muxlin_or_lr0.002_L1_ep3 | 12.033 | 68.27 | 2.61 | 7.05 | [3, 3, 3] | flif-v1-ad-tune3 |
| SMAP | (10,) (current) | spkmx_lif_muxlin_or_lr0.002_L1 | 11.819 | 68.35 | 2.92 | 7.13 | [10, 10, 10] | flif-v1-ad-energy |
| SMAP | (30,) | spkmx_lif_muxlin_or_lr0.002_L1_ep30 | 11.879 | 67.88 | 2.95 | 7.16 | [17, 20, 18] | flif-v1-ad-tune3 |
| PSM | (1,) | spkmx_lif_muxlin_iand_lr0.002_L1_ep1 | 38.861 | 93.22 | 5.28 | 7.47 | [1, 1, 1] | flif-v1-ad-tune3 |
| PSM | (3,) **(selected)** | spkmx_lif_muxlin_iand_lr0.002_L1_ep3 | 39.296 | 92.64 | 5.18 | 7.52 | [3, 3, 3] | flif-v1-ad-tune3 |
| PSM | (10,) (current) | spkmx_lif_muxlin_iand_lr0.002_L1 | 39.142 | 92.63 | 5.17 | 7.55 | [8, 7, 7] | flif-v1-ad-energy |
| PSM | (30,) | spkmx_lif_muxlin_iand_lr0.002_L1_ep30 | 39.142 | 92.63 | 5.17 | 7.55 | [8, 7, 7] | flif-v1-ad-tune3 |
| MSL | (1,) **(selected)** | spkmx_lif_muxlin_or_lr0.002_L1_ep1 | 14.962 | 58.57 | 7.39 | 15.18 | [1, 1, 1] | flif-v1-ad-tune2 |
| MSL | (3,) | spkmx_lif_muxlin_or_lr0.002_L1_ep3 | 14.861 | 41.11 | 7.67 | 15.16 | [3, 3, 3] | flif-v1-ad-tune2 |
| MSL | (10,) (current) | spkmx_lif_muxlin_or_lr0.002_L1 | 14.532 | 41.29 | 7.60 | 15.15 | [10, 10, 10] | flif-v1-ad-energy |
| MSL | (30,) | spkmx_lif_muxlin_or_lr0.002_L1_ep30 | 14.618 | 41.69 | 7.59 | 15.18 | [19, 30, 24] | flif-v1-ad-tune2 |

selected_epochs.json: {"SMAP": [1], "PSM": [3], "MSL": [1]}
