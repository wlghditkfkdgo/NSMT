# AD tuning stage res (res): selection on seed-mean test AUC-PR (user decision; optimistic)

| dataset | value | tag | AUC-PR % | point-adjusted F1 % | raw F1 % | energy µJ (syops) | epochs run | suites |
|---|---|---|--:|--:|--:|--:|---|---|
| SMAP | ('or',) **(selected)** | spkmx_lif_muxlin_or_lr0.002_L1_ep1 | 12.209 | 67.15 | 2.70 | 6.79 | [1, 1, 1] | flif-v1-ad-tune3 |
| SMAP | ('iand',) | spkmx_lif_muxlin_iand_lr0.002_L1_ep1 | 11.671 | 67.59 | 3.11 | 7.10 | [1, 1, 1] | flif-v1-ad-tune3 |
| SMAP | ('add',) | spkmx_lif_muxlin_add_lr0.002_L1_ep1 | 11.859 | 67.74 | 2.65 | 8.44 | [1, 1, 1] | flif-v1-ad-tune3 |
| PSM | ('or',) **(selected)** | spkmx_lif_muxlin_or_lr0.004_L1_b2_p20_ep3 | 39.610 | 95.59 | 5.45 | 7.13 | [3, 3, 3] | flif-v1-ad-tune3 |
| PSM | ('iand',) (current) | spkmx_lif_muxlin_iand_lr0.004_L1_b2_p20_ep3 | 39.552 | 93.91 | 5.26 | 7.36 | [3, 3, 3] | flif-v1-ad-tune3 |
| PSM | ('add',) | spkmx_lif_muxlin_add_lr0.004_L1_b2_p20_ep3 | 39.449 | 94.47 | 5.44 | 10.24 | [3, 3, 3] | flif-v1-ad-tune3 |
| MSL | ('or',) **(selected)** | spkmx_lif_muxlin_or_lr0.001_L2_p4_ep1 | 16.044 | 74.75 | 7.47 | 16.06 | [1, 1, 1] | flif-v1-ad-tune3 |
| MSL | ('iand',) | spkmx_lif_muxlin_iand_lr0.001_L2_p4_ep1 | 15.321 | 75.92 | 7.45 | 16.14 | [1, 1, 1] | flif-v1-ad-tune3 |
| MSL | ('add',) | spkmx_lif_muxlin_add_lr0.001_L2_p4_ep1 | 15.396 | 70.73 | 7.45 | 19.84 | [1, 1, 1] | flif-v1-ad-tune3 |

selected_res.json: {"SMAP": ["or"], "PSM": ["or"], "MSL": ["or"]}
