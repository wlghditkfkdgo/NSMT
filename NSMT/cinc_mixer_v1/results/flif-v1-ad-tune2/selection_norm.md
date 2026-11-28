# AD tuning stage norm (norm): selection on seed-mean test AUC-PR (user decision; optimistic)

| dataset | value | tag | AUC-PR % | point-adjusted F1 % | raw F1 % | energy µJ (syops) | epochs run | suites |
|---|---|---|--:|--:|--:|--:|---|---|
| SMAP | ('window',) (current) | spkmx_lif_muxlin_or_lr0.002_L1 | 11.819 | 68.35 | 2.92 | 7.13 | [10, 10, 10] | flif-v1-ad-energy |
| SMAP | ('mean',) | spkmx_lif_muxlin_or_lr0.002_L1_nmmean | 11.488 | 68.40 | 2.80 | 6.96 | [10, 10, 9] | flif-v1-ad-tune2 |
| SMAP | ('none',) **(selected)** | spkmx_lif_muxlin_or_lr0.002_L1_nmnone | 13.380 | 68.38 | 1.67 | 7.16 | [10, 10, 10] | flif-v1-ad-tune2 |
| PSM | ('window',) (current) | spkmx_lif_muxlin_iand_lr0.002_L1 | 39.142 | 92.63 | 5.17 | 7.55 | [8, 7, 7] | flif-v1-ad-energy |
| PSM | ('mean',) | spkmx_lif_muxlin_iand_lr0.002_L1_nmmean | 39.168 | 92.67 | 5.53 | 7.73 | [7, 6, 8] | flif-v1-ad-tune2 |
| PSM | ('none',) **(selected)** | spkmx_lif_muxlin_iand_lr0.002_L1_nmnone | 52.629 | 92.21 | 14.07 | 7.68 | [10, 10, 10] | flif-v1-ad-tune2 |
| MSL | ('window',) **(selected)** | spkmx_lif_muxlin_or_lr0.002_L1 | 14.532 | 41.29 | 7.60 | 15.15 | [10, 10, 10] | flif-v1-ad-energy |
| MSL | ('mean',) | spkmx_lif_muxlin_or_lr0.002_L1_nmmean | 14.323 | 72.52 | 7.17 | 15.25 | [10, 10, 10] | flif-v1-ad-tune2 |
| MSL | ('none',) | spkmx_lif_muxlin_or_lr0.002_L1_nmnone | 14.012 | 74.77 | 6.86 | 15.26 | [10, 10, 10] | flif-v1-ad-tune2 |

selected_norm.json: {"SMAP": ["none"], "PSM": ["none"], "MSL": ["window"]}
