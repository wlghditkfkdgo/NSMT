# AD tuning stage lr (lr): selection on seed-mean test AUC-PR (user decision; optimistic)

| dataset | value | tag | AUC-PR % | point-adjusted F1 % | raw F1 % | energy µJ (syops) | epochs run | suites |
|---|---|---|--:|--:|--:|--:|---|---|
| SMAP | ('0.001',) | spkmx_lif_muxlin_or_lr0.001_L1_ep1 | 12.005 | 68.22 | 2.61 | 6.95 | [1, 1, 1] | flif-v1-ad-tune3 |
| SMAP | ('0.002',) **(selected)** | spkmx_lif_muxlin_or_lr0.002_L1_ep1 | 12.209 | 67.15 | 2.70 | 6.79 | [1, 1, 1] | flif-v1-ad-tune3 |
| SMAP | ('0.004',) | spkmx_lif_muxlin_or_lr0.004_L1_ep1 | 12.080 | 67.60 | 2.47 | 6.98 | [1, 1, 1] | flif-v1-ad-tune3 |
| PSM | ('0.001',) | spkmx_lif_muxlin_iand_lr0.001_L1_b2_p20_ep3 | 39.386 | 93.37 | 5.22 | 7.32 | [3, 3, 3] | flif-v1-ad-tune3 |
| PSM | ('0.002',) (current) | spkmx_lif_muxlin_iand_lr0.002_L1_b2_p20_ep3 | 39.511 | 93.93 | 5.26 | 7.33 | [3, 3, 3] | flif-v1-ad-tune3 |
| PSM | ('0.004',) **(selected)** | spkmx_lif_muxlin_iand_lr0.004_L1_b2_p20_ep3 | 39.552 | 93.91 | 5.26 | 7.36 | [3, 3, 3] | flif-v1-ad-tune3 |
| MSL | ('0.001',) **(selected)** | spkmx_lif_muxlin_or_lr0.001_L2_p4_ep1 | 16.044 | 74.75 | 7.47 | 16.06 | [1, 1, 1] | flif-v1-ad-tune3 |
| MSL | ('0.002',) (current) | spkmx_lif_muxlin_or_lr0.002_L2_p4_ep1 | 15.938 | 63.44 | 7.21 | 16.04 | [1, 1, 1] | flif-v1-ad-tune3 |
| MSL | ('0.004',) | spkmx_lif_muxlin_or_lr0.004_L2_p4_ep1 | 14.997 | 43.22 | 7.39 | 16.05 | [1, 1, 1] | flif-v1-ad-tune3 |

selected_lr.json: {"SMAP": ["0.002"], "PSM": ["0.004"], "MSL": ["0.001"]}
