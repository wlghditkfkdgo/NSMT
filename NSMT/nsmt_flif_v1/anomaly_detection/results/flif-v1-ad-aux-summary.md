# AD: ETT main recipe on pop LIF (나) + aux at NSMT epoch cap 100, SMD / PSM (suites flif-v1-ad-auxhd01 / flif-v1-ad-auxcap code 6a4e891da)

Seeds 42 / 7 / 2026; cap 100, patience 3 (validation MSE), best-validation weights tested. Values in %; per cell: mean of 3 seeds (42 / 7 / 2026).

Reproduction gate: PASS (SMD rd_pop_lif_memd_acc seed 42 (cap 10) rerun with the new code: 54 fields identical to the stored run, stored sha 416a42457).

## AUC-PR (main, threshold-free)

| model | SMD | PSM | 2-dataset mean |
|---|---|---|---|
| pop LIF (나) + aux + recipe (head wd 10, dropout 0.1), cap 100 | 14.49 (14.40 / 14.54 / 14.52) | 36.50 (36.48 / 36.50 / 36.52) | 25.49 |
| pop LIF (나) + aux, cap 100 | 17.02 (17.14 / 16.99 / 16.92) | 40.46 (40.42 / 40.54 / 40.43) | 28.74 |
| pop LIF (나) + recipe, cap 100 (12-09, stored) | 14.56 (14.53 / 14.47 / 14.70) | 36.53 (36.50 / 36.48 / 36.62) | 25.55 |
| pop LIF (나), cap 100 (stored) | 16.81 (16.94 / 16.76 / 16.74) | 40.51 (40.52 / 40.64 / 40.38) | 28.66 |
| pop LIF (나) + aux, cap 10 (12-02, stored; report) | 14.93 (14.94 / 14.84 / 15.01) | 39.03 (39.06 / 39.06 / 38.98) | 26.98 |
| pop LIF (나), cap 10 (12-02, stored; report) | 14.88 (14.89 / 14.82 / 14.93) | 39.02 (39.04 / 39.05 / 38.98) | 26.95 |
| uniform random scores (5 draws) | 4.16 | 27.73 | 15.95 |

## point-adjusted F1 (NSMT Table 9 metric)

| model | SMD | PSM | 2-dataset mean |
|---|---|---|---|
| pop LIF (나) + aux + recipe (head wd 10, dropout 0.1), cap 100 | 85.60 (85.40 / 85.40 / 86.00) | 96.45 (96.43 / 96.47 / 96.44) | 91.02 |
| pop LIF (나) + aux, cap 100 | 84.89 (84.68 / 84.68 / 85.31) | 95.17 (95.03 / 95.47 / 95.01) | 90.03 |
| pop LIF (나) + recipe, cap 100 (12-09, stored) | 85.60 (86.01 / 85.40 / 85.39) | 96.43 (96.43 / 96.45 / 96.41) | 91.02 |
| pop LIF (나), cap 100 (stored) | 84.30 (84.80 / 83.53 / 84.56) | 95.20 (95.48 / 95.14 / 94.99) | 89.75 |
| pop LIF (나) + aux, cap 10 (12-02, stored; report) | 86.38 (86.43 / 86.25 / 86.47) | 95.68 (95.66 / 95.68 / 95.69) | 91.03 |
| pop LIF (나), cap 10 (12-02, stored; report) | 85.82 (85.59 / 85.41 / 86.48) | 95.93 (95.72 / 96.36 / 95.71) | 90.88 |
| uniform random scores (5 draws) | 79.81 | 95.91 | 87.86 |

## AUC-ROC

| model | SMD | PSM | 2-dataset mean |
|---|---|---|---|
| pop LIF (나) + aux + recipe (head wd 10, dropout 0.1), cap 100 | 73.75 (73.67 / 73.78 / 73.80) | 58.40 (58.35 / 58.42 / 58.43) | 66.08 |
| pop LIF (나) + aux, cap 100 | 76.22 (76.54 / 76.22 / 75.90) | 61.08 (61.08 / 61.08 / 61.07) | 68.65 |
| pop LIF (나) + recipe, cap 100 (12-09, stored) | 73.85 (73.88 / 73.78 / 73.90) | 58.47 (58.43 / 58.43 / 58.54) | 66.16 |
| pop LIF (나), cap 100 (stored) | 76.05 (76.12 / 76.12 / 75.90) | 61.14 (61.12 / 61.17 / 61.12) | 68.59 |
| pop LIF (나) + aux, cap 10 (12-02, stored; report) | 74.19 (74.17 / 74.19 / 74.22) | 60.58 (60.62 / 60.61 / 60.50) | 67.39 |
| pop LIF (나), cap 10 (12-02, stored; report) | 74.12 (74.13 / 74.11 / 74.11) | 60.57 (60.60 / 60.61 / 60.50) | 67.34 |
| uniform random scores (5 draws) | 49.95 | 49.99 | 49.97 |

## raw F1 (no point adjustment)

| model | SMD | PSM | 2-dataset mean |
|---|---|---|---|
| pop LIF (나) + aux + recipe (head wd 10, dropout 0.1), cap 100 | 10.20 (10.16 / 10.21 / 10.23) | 4.22 (4.23 / 4.21 / 4.22) | 7.21 |
| pop LIF (나) + aux, cap 100 | 12.33 (12.25 / 12.32 / 12.41) | 4.43 (4.43 / 4.44 / 4.42) | 8.38 |
| pop LIF (나) + recipe, cap 100 (12-09, stored) | 10.30 (10.28 / 10.28 / 10.34) | 4.23 (4.24 / 4.22 / 4.24) | 7.27 |
| pop LIF (나), cap 100 (stored) | 12.25 (12.23 / 12.08 / 12.44) | 4.46 (4.48 / 4.49 / 4.42) | 8.36 |
| pop LIF (나) + aux, cap 10 (12-02, stored; report) | 10.74 (10.74 / 10.79 / 10.69) | 4.26 (4.26 / 4.28 / 4.25) | 7.50 |
| pop LIF (나), cap 10 (12-02, stored; report) | 10.74 (10.77 / 10.78 / 10.68) | 4.25 (4.25 / 4.26 / 4.23) | 7.50 |
| uniform random scores (5 draws) | 0.93 | 1.92 | 1.43 |

## verdicts (6 pairs; K1 pre-registered; d = A - B)

| comparison | metric | mean d (%p) | pairs d > 0 / d < 0 | clear difference (need 4) | energy A / B | bar (+0.1 %p, <= 1.5x) | SMD d | PSM d |
|---|---|---|---|---|---|---|---|---|
| K1 aux + recipe - aux (cap 100) | aucpr | -3.25 | 0 / 6 | worse | 1.091x | below | -2.53 | -3.97 |
| K1 aux + recipe - aux (cap 100) | pa_f1 | +0.99 | 6 / 0 | no clear difference | 1.091x | pass | +0.71 | +1.28 |
| K1 aux + recipe - aux (cap 100) | aucroc (report only) | -2.57 | 0 / 6 | worse | 1.091x | below | -2.47 | -2.68 |
| K1 aux + recipe - aux (cap 100) | raw_f1 (report only) | -1.17 | 0 / 6 | worse | 1.091x | below | -2.13 | -0.21 |
| K2 aux + recipe - pop LIF (나) + recipe (report only) | aucpr (report only) | -0.06 | 2 / 4 | no clear difference | 1.017x | below | -0.08 | -0.04 |
| K2 aux + recipe - pop LIF (나) + recipe (report only) | pa_f1 (report only) | +0.01 | 4 / 1 | no clear difference | 1.017x | below | +0.00 | +0.02 |
| K2 aux + recipe - pop LIF (나) + recipe (report only) | aucroc (report only) | -0.08 | 1 / 5 | no clear difference | 1.017x | below | -0.10 | -0.07 |
| K2 aux + recipe - pop LIF (나) + recipe (report only) | raw_f1 (report only) | -0.06 | 0 / 6 | no clear difference | 1.017x | below | -0.10 | -0.01 |
| K3 aux - pop LIF (나), no recipe (report only) | aucpr (report only) | +0.08 | 4 / 2 | no clear difference | 1.023x | below | +0.21 | -0.05 |
| K3 aux - pop LIF (나), no recipe (report only) | pa_f1 (report only) | +0.28 | 4 / 2 | no clear difference | 1.023x | pass | +0.59 | -0.03 |
| K3 aux - pop LIF (나), no recipe (report only) | aucroc (report only) | +0.06 | 2 / 4 | no clear difference | 1.023x | below | +0.17 | -0.06 |
| K3 aux - pop LIF (나), no recipe (report only) | raw_f1 (report only) | +0.02 | 3 / 3 | no clear difference | 1.023x | below | +0.08 | -0.03 |
| K4 aux + recipe - pop LIF (나) no recipe (report only) | aucpr (report only) | -3.17 | 0 / 6 | worse | 1.115x | below | -2.33 | -4.02 |
| K4 aux + recipe - pop LIF (나) no recipe (report only) | pa_f1 (report only) | +1.27 | 6 / 0 | better | 1.115x | pass | +1.30 | +1.24 |
| K4 aux + recipe - pop LIF (나) no recipe (report only) | aucroc (report only) | -2.52 | 0 / 6 | worse | 1.115x | below | -2.30 | -2.73 |
| K4 aux + recipe - pop LIF (나) no recipe (report only) | raw_f1 (report only) | -1.15 | 0 / 6 | worse | 1.115x | below | -2.05 | -0.24 |
| K0 pop LIF (나) + recipe - pop LIF (나) (report only) | aucpr (report only) | -3.11 | 0 / 6 | worse | 1.097x | below | -2.25 | -3.98 |
| K0 pop LIF (나) + recipe - pop LIF (나) (report only) | pa_f1 (report only) | +1.27 | 6 / 0 | better | 1.097x | pass | +1.30 | +1.23 |
| K0 pop LIF (나) + recipe - pop LIF (나) (report only) | aucroc (report only) | -2.43 | 0 / 6 | worse | 1.097x | below | -2.20 | -2.67 |
| K0 pop LIF (나) + recipe - pop LIF (나) (report only) | raw_f1 (report only) | -1.09 | 0 / 6 | worse | 1.097x | below | -1.95 | -0.23 |

## test-time Neocortex variants (report only): AUC-PR drop = normal - variant (%p), runs with drop > 0 of 6

| model | neozero | memoff | neoshuf |
|---|---|---|---|
| pop LIF (나) + aux + recipe (head wd 10, dropout 0.1), cap 100 | -0.159 (0 / 6) | -0.016 (1 / 6) | -0.132 (0 / 6) |
| pop LIF (나) + aux, cap 100 | +0.185 (6 / 6) | +0.121 (5 / 6) | +0.095 (6 / 6) |
| pop LIF (나) + recipe, cap 100 (12-09, stored) | -0.233 (1 / 6) | -0.141 (1 / 6) | -0.271 (0 / 6) |
| pop LIF (나), cap 100 (stored) | +0.293 (3 / 6) | +0.008 (4 / 6) | +0.164 (5 / 6) |

Runs stopped early (epochs run < 100): pop LIF (나) + aux + recipe (head wd 10, dropout 0.1) 6 / 6, pop LIF (나) + aux 6 / 6, pop LIF (나) + recipe 6 / 6, pop LIF (나) 6 / 6.

## per run: epochs, validation MSE, energy, firing, time

| dataset | seed | aux + recipe: best / run, val MSE | aux: best / run, val MSE | energy uJ aux + recipe / aux / pop + recipe / pop | rho_neo / rho_hippo aux + recipe | rho_neo / rho_hippo aux | time s aux + recipe / aux |
|---|---|---|---|---|---|---|---|
| SMD | 42 | 25 / 29, 0.064855 | 71 / 75, 0.009925 | 37.61 / 37.03 / 37.52 / 36.52 | 0.1788 / 0.0838 | 0.2526 / 0.0899 | 3230 / 9292 |
| SMD | 7 | 29 / 33, 0.064422 | 61 / 65, 0.010585 | 38.12 / 36.73 / 37.72 / 36.50 | 0.2037 / 0.0906 | 0.2535 / 0.0802 | 3522 / 7949 |
| SMD | 2026 | 24 / 28, 0.067460 | 51 / 55, 0.011615 | 37.48 / 36.54 / 37.76 / 36.27 | 0.1665 / 0.0831 | 0.2302 / 0.0770 | 2905 / 7756 |
| PSM | 42 | 24 / 28, 0.015952 | 57 / 61, 0.002483 | 38.43 / 32.92 / 37.26 / 31.87 | 0.3693 / 0.1429 | 0.4395 / 0.1161 | 22648 / 39261 |
| PSM | 7 | 24 / 28, 0.015959 | 49 / 53, 0.002664 | 38.42 / 33.07 / 37.22 / 31.57 | 0.3730 / 0.1425 | 0.4365 / 0.1151 | 22658 / 41801 |
| PSM | 2026 | 24 / 28, 0.015931 | 63 / 67, 0.002560 | 38.37 / 33.19 / 37.21 / 32.12 | 0.3766 / 0.1394 | 0.4566 / 0.1240 | 24104 / 45225 |
