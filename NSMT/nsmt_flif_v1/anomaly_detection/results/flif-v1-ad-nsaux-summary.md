# AD: NSMT aux vs accumulation aux vs no aux on pop LIF (나), SMD / PSM, cap 100 (suite flif-v1-ad-nsaux, code bb78ab9fe)

Cap 100, patience 3 (validation MSE), best-validation weights tested. Values in %; per cell: mean (42 / 7 / 2026).

Reproduction gates: PASS (SMD rd_pop_lif_memd seed 42 (cap 10) vs flif-v1-ad: 54 fields identical; SMD spkall_lif seed 42 (cap 10) vs flif-v1-ad-sfde: 42 fields identical).

## firing (test pass; F1 / F2 pre-registered): r = rho_A / rho_B per pair, G = geometric mean of 6

| comparison | field | G | pairs r > 1 / r < 1 | reading (G >= 1.2 or <= 1 / 1.2 with 4 / 6) | SMD G | PSM G |
|---|---|---|---|---|---|---|
| F1 NSMT aux / no aux | rho_neo | 4.129 | 6 / 0 | higher | 4.348 | 3.922 |
| F1 NSMT aux / no aux | rho_hippo | 0.944 | 2 / 4 | no clear change | 0.969 | 0.919 |
| F2 NSMT aux / accumulation aux | rho_neo | 0.886 | 1 / 5 | no clear change | 0.925 | 0.849 |
| F2 NSMT aux / accumulation aux | rho_hippo | 1.031 | 4 / 2 | no clear change | 1.017 | 1.045 |
| F0 accumulation aux / no aux (report only) | rho_neo | 4.659 | 6 / 0 | higher | 4.701 | 4.617 |
| F0 accumulation aux / no aux (report only) | rho_hippo | 0.916 | 1 / 5 | no clear change | 0.953 | 0.880 |

| model | rho_neo SMD | rho_neo PSM | rho_hippo SMD | rho_hippo PSM |
|---|---|---|---|---|
| pop LIF (나) + NSMT aux (SMD a 0.2 / keep 0, PSM a 0.9 / keep 0.25) | 0.2268 (0.2228 / 0.2222 / 0.2355) | 0.3772 (0.3757 / 0.3771 / 0.3788) | 0.0836 (0.0834 / 0.0803 / 0.0871) | 0.1237 (0.1272 / 0.1267 / 0.1174) |
| pop LIF (나) + accumulation aux (w 0.1) | 0.2455 (0.2526 / 0.2535 / 0.2302) | 0.4442 (0.4395 / 0.4365 / 0.4566) | 0.0824 (0.0899 / 0.0802 / 0.0770) | 0.1184 (0.1161 / 0.1151 / 0.1240) |
| pop LIF (나), no aux | 0.0522 (0.0537 / 0.0495 / 0.0534) | 0.0962 (0.1011 / 0.0944 / 0.0933) | 0.0862 (0.0893 / 0.0868 / 0.0826) | 0.1347 (0.1341 / 0.1264 / 0.1435) |

### per-layer firing rate, SMD (mean of 3 seeds; log/neuron_energy.csv)

| layer | NSMT aux | accumulation aux | no aux | NSMT aux / no aux |
|---|---|---|---|---|
| hippo:data_block.0.mlp.fc1.lif.neuron | 0.0832 | 0.0827 | 0.0842 | 0.988 |
| hippo:data_block.0.mlp.fc2.lif.neuron | 0.0735 | 0.0745 | 0.0712 | 1.033 |
| hippo:data_block.0.ssa.attn_lif.neuron | 0.0448 | 0.0380 | 0.0416 | 1.077 |
| hippo:data_block.0.ssa.k_lif.neuron | 0.0871 | 0.0877 | 0.1019 | 0.855 |
| hippo:data_block.0.ssa.proj_linear.lif.neuron | 0.0488 | 0.0441 | 0.0551 | 0.885 |
| hippo:data_block.0.ssa.v_lif.neuron | 0.0884 | 0.0857 | 0.0948 | 0.933 |
| hippo:encoding.emb_lif.neuron | 0.1607 | 0.1627 | 0.1612 | 0.997 |
| neo:encoding_neo.emb_lif.neuron | 0.1339 | 0.1508 | 0.0296 | 4.529 |
| neo:time_block.Mem.0.lif.neuron | 0.2421 | 0.2609 | 0.0528 | 4.586 |
| neo:time_block.Mem.1.lif.neuron | 0.3045 | 0.3246 | 0.0742 | 4.103 |

### per-layer firing rate, PSM (mean of 3 seeds; log/neuron_energy.csv)

| layer | NSMT aux | accumulation aux | no aux | NSMT aux / no aux |
|---|---|---|---|---|
| hippo:data_block.0.mlp.fc1.lif.neuron | 0.1649 | 0.1560 | 0.1720 | 0.958 |
| hippo:data_block.0.mlp.fc2.lif.neuron | 0.0579 | 0.0594 | 0.0577 | 1.005 |
| hippo:data_block.0.ssa.attn_lif.neuron | 0.0666 | 0.0510 | 0.0808 | 0.824 |
| hippo:data_block.0.ssa.k_lif.neuron | 0.1345 | 0.1323 | 0.1580 | 0.851 |
| hippo:data_block.0.ssa.proj_linear.lif.neuron | 0.0382 | 0.0359 | 0.0736 | 0.519 |
| hippo:data_block.0.ssa.v_lif.neuron | 0.1203 | 0.1160 | 0.1256 | 0.958 |
| hippo:encoding.emb_lif.neuron | 0.1604 | 0.1653 | 0.1629 | 0.984 |
| neo:encoding_neo.emb_lif.neuron | 0.2538 | 0.3884 | 0.0168 | 15.091 |
| neo:time_block.Mem.0.lif.neuron | 0.3361 | 0.4673 | 0.0677 | 4.962 |
| neo:time_block.Mem.1.lif.neuron | 0.4051 | 0.3882 | 0.1294 | 3.130 |
| neo:time_block.Mem.2.lif.neuron | 0.4454 | 0.4036 | 0.1407 | 3.165 |
| neo:time_block.Mem.3.lif.neuron | 0.4456 | 0.5736 | 0.1265 | 3.522 |

## AUC-PR (main, threshold-free)

| model | SMD | PSM | 2-dataset mean |
|---|---|---|---|
| pop LIF (나) + NSMT aux (SMD a 0.2 / keep 0, PSM a 0.9 / keep 0.25) | 16.76 (16.70 / 16.74 / 16.84) | 40.54 (40.55 / 40.48 / 40.59) | 28.65 |
| pop LIF (나) + accumulation aux (w 0.1) | 17.02 (17.14 / 16.99 / 16.92) | 40.46 (40.42 / 40.54 / 40.43) | 28.74 |
| pop LIF (나), no aux | 16.81 (16.94 / 16.76 / 16.74) | 40.51 (40.52 / 40.64 / 40.38) | 28.66 |
| uniform random scores (5 draws; reference) | 4.16 | 27.73 | 15.95 |

## point-adjusted F1 (NSMT Table 9 metric)

| model | SMD | PSM | 2-dataset mean |
|---|---|---|---|
| pop LIF (나) + NSMT aux (SMD a 0.2 / keep 0, PSM a 0.9 / keep 0.25) | 84.81 (84.38 / 85.41 / 84.63) | 95.10 (95.10 / 95.10 / 95.09) | 89.95 |
| pop LIF (나) + accumulation aux (w 0.1) | 84.89 (84.68 / 84.68 / 85.31) | 95.17 (95.03 / 95.47 / 95.01) | 90.03 |
| pop LIF (나), no aux | 84.30 (84.80 / 83.53 / 84.56) | 95.20 (95.48 / 95.14 / 94.99) | 89.75 |
| uniform random scores (5 draws; reference) | 79.81 | 95.91 | 87.86 |

## AUC-ROC

| model | SMD | PSM | 2-dataset mean |
|---|---|---|---|
| pop LIF (나) + NSMT aux (SMD a 0.2 / keep 0, PSM a 0.9 / keep 0.25) | 76.11 (76.11 / 76.14 / 76.09) | 61.11 (61.10 / 61.09 / 61.14) | 68.61 |
| pop LIF (나) + accumulation aux (w 0.1) | 76.22 (76.54 / 76.22 / 75.90) | 61.08 (61.08 / 61.08 / 61.07) | 68.65 |
| pop LIF (나), no aux | 76.05 (76.12 / 76.12 / 75.90) | 61.14 (61.12 / 61.17 / 61.12) | 68.59 |
| uniform random scores (5 draws; reference) | 49.95 | 49.99 | 49.97 |

## raw F1 (no point adjustment)

| model | SMD | PSM | 2-dataset mean |
|---|---|---|---|
| pop LIF (나) + NSMT aux (SMD a 0.2 / keep 0, PSM a 0.9 / keep 0.25) | 12.22 (12.19 / 12.11 / 12.37) | 4.46 (4.42 / 4.45 / 4.49) | 8.34 |
| pop LIF (나) + accumulation aux (w 0.1) | 12.33 (12.25 / 12.32 / 12.41) | 4.43 (4.43 / 4.44 / 4.42) | 8.38 |
| pop LIF (나), no aux | 12.25 (12.23 / 12.08 / 12.44) | 4.46 (4.48 / 4.49 / 4.42) | 8.36 |
| uniform random scores (5 draws; reference) | 0.93 | 1.92 | 1.43 |

## verdicts (6 pairs; N1 / N2 pre-registered; d = A - B)

| comparison | metric | mean d (%p) | pairs d > 0 / d < 0 | clear difference (need 4) | energy A / B | bar (+0.1 %p, <= 1.5x) | SMD d | PSM d |
|---|---|---|---|---|---|---|---|---|
| N1 NSMT aux - accumulation aux (cap 100) | aucpr | -0.09 | 2 / 4 | no clear difference | 0.998x | below | -0.26 | +0.08 |
| N1 NSMT aux - accumulation aux (cap 100) | pa_f1 | -0.08 | 3 / 3 | no clear difference | 0.998x | below | -0.08 | -0.07 |
| N1 NSMT aux - accumulation aux (cap 100) | aucroc (report only) | -0.04 | 4 / 2 | no clear difference | 0.998x | below | -0.11 | +0.03 |
| N1 NSMT aux - accumulation aux (cap 100) | raw_f1 (report only) | -0.04 | 2 / 4 | no clear difference | 0.998x | below | -0.11 | +0.03 |
| N2 NSMT aux - no aux (cap 100) | aucpr | -0.01 | 3 / 3 | no clear difference | 1.020x | below | -0.05 | +0.03 |
| N2 NSMT aux - no aux (cap 100) | pa_f1 | +0.20 | 3 / 3 | no clear difference | 1.020x | pass | +0.51 | -0.11 |
| N2 NSMT aux - no aux (cap 100) | aucroc (report only) | +0.02 | 3 / 3 | no clear difference | 1.020x | below | +0.06 | -0.03 |
| N2 NSMT aux - no aux (cap 100) | raw_f1 (report only) | -0.02 | 2 / 4 | no clear difference | 1.020x | below | -0.03 | -0.01 |
| N0 accumulation aux - no aux (report only) | aucpr (report only) | +0.08 | 4 / 2 | no clear difference | 1.023x | below | +0.21 | -0.05 |
| N0 accumulation aux - no aux (report only) | pa_f1 (report only) | +0.28 | 4 / 2 | no clear difference | 1.023x | pass | +0.59 | -0.03 |
| N0 accumulation aux - no aux (report only) | aucroc (report only) | +0.06 | 2 / 4 | no clear difference | 1.023x | below | +0.17 | -0.06 |
| N0 accumulation aux - no aux (report only) | raw_f1 (report only) | +0.02 | 3 / 3 | no clear difference | 1.023x | below | +0.08 | -0.03 |

## test-time Neocortex variants (report only): AUC-PR drop = normal - variant (%p), runs with drop > 0 of 6

| model | neozero | memoff | neoshuf |
|---|---|---|---|
| pop LIF (나) + NSMT aux (SMD a 0.2 / keep 0, PSM a 0.9 / keep 0.25) | +0.199 (6 / 6) | +0.096 (5 / 6) | +0.062 (5 / 6) |
| pop LIF (나) + accumulation aux (w 0.1) | +0.185 (6 / 6) | +0.121 (5 / 6) | +0.095 (6 / 6) |
| pop LIF (나), no aux | +0.293 (3 / 6) | +0.008 (4 / 6) | +0.164 (5 / 6) |

Runs stopped early (epochs run < 100): NSMT aux 6 / 6, accumulation aux 6 / 6, no aux 6 / 6.

## per run: best / run epochs, validation MSE, energy (uJ), time (s)

| dataset | seed | NSMT aux | accumulation aux | no aux |
|---|---|---|---|---|
| SMD | 42 | 60 / 64, 0.011018, 36.79, 3691 | 71 / 75, 0.009925, 37.03, 9292 | 62 / 66, 0.010626, 36.52, 8204 |
| SMD | 7 | 58 / 62, 0.011405, 36.58, 2098 | 61 / 65, 0.010585, 36.73, 7949 | 68 / 72, 0.010294, 36.50, 10371 |
| SMD | 2026 | 71 / 75, 0.009894, 36.81, 1689 | 51 / 55, 0.011615, 36.54, 7756 | 72 / 76, 0.009418, 36.27, 9227 |
| PSM | 42 | 59 / 63, 0.002599, 32.98, 12175 | 57 / 61, 0.002483, 32.92, 39261 | 66 / 70, 0.002509, 31.87, 23293 |
| PSM | 7 | 75 / 79, 0.002305, 32.98, 15147 | 49 / 53, 0.002664, 33.07, 41801 | 61 / 65, 0.002503, 31.57, 20423 |
| PSM | 2026 | 58 / 62, 0.002663, 32.83, 31111 | 63 / 67, 0.002560, 33.19, 45225 | 67 / 71, 0.002612, 32.12, 19711 |
