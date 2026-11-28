# AD tuning stage patch (pt, mlp): selection on seed-mean test AUC-PR (user decision; optimistic)

| dataset | value | tag | AUC-PR % | point-adjusted F1 % | raw F1 % | energy µJ (syops) | epochs run | suites |
|---|---|---|--:|--:|--:|--:|---|---|
| SMAP | (8, '1') **(selected)** | spkmx_lif_muxlin_or_lr0.002_L1_ep1 | 12.209 | 67.15 | 2.70 | 6.79 | [1, 1, 1] | flif-v1-ad-tune3 |
| SMAP | (4, '1') | spkmx_lif_muxlin_or_lr0.002_L1_p4_ep1 | 12.176 | 68.42 | 3.13 | 7.55 | [1, 1, 1] | flif-v1-ad-tune3 |
| SMAP | (20, '1') | spkmx_lif_muxlin_or_lr0.002_L1_p20_ep1 | 11.888 | 66.47 | 2.59 | 6.45 | [1, 1, 1] | flif-v1-ad-tune3 |
| SMAP | (8, '2') | spkmx_lif_muxlin_or_lr0.002_L1_mlp2_ep1 | 12.200 | 67.07 | 2.81 | 7.03 | [1, 1, 1] | flif-v1-ad-tune3 |
| PSM | (8, '1') (current) | spkmx_lif_muxlin_iand_lr0.002_L1_b2_ep3 | 39.365 | 92.59 | 5.27 | 8.31 | [3, 3, 3] | flif-v1-ad-tune3 |
| PSM | (4, '1') | spkmx_lif_muxlin_iand_lr0.002_L1_b2_p4_ep3 | 38.868 | 93.68 | 4.93 | 9.84 | [3, 3, 3] | flif-v1-ad-tune3 |
| PSM | (20, '1') **(selected)** | spkmx_lif_muxlin_iand_lr0.002_L1_b2_p20_ep3 | 39.511 | 93.93 | 5.26 | 7.33 | [3, 3, 3] | flif-v1-ad-tune3 |
| PSM | (8, '2') | spkmx_lif_muxlin_iand_lr0.002_L1_b2_mlp2_ep3 | 39.219 | 92.83 | 5.19 | 8.62 | [3, 3, 3] | flif-v1-ad-tune3 |
| MSL | (8, '1') (current) | spkmx_lif_muxlin_or_lr0.002_L2_ep1 | 14.968 | 58.79 | 7.48 | 15.34 | [1, 1, 1] | flif-v1-ad-tune3 |
| MSL | (4, '1') **(selected)** | spkmx_lif_muxlin_or_lr0.002_L2_p4_ep1 | 15.938 | 63.44 | 7.21 | 16.04 | [1, 1, 1] | flif-v1-ad-tune3 |
| MSL | (20, '1') | spkmx_lif_muxlin_or_lr0.002_L2_p20_ep1 | 14.450 | 75.75 | 6.93 | 14.90 | [1, 1, 1] | flif-v1-ad-tune3 |
| MSL | (8, '2') | spkmx_lif_muxlin_or_lr0.002_L2_mlp2_ep1 | 14.892 | 63.81 | 7.40 | 15.45 | [1, 1, 1] | flif-v1-ad-tune3 |

selected_patch.json: {"SMAP": [8, "1"], "PSM": [20, "1"], "MSL": [4, "1"]}
