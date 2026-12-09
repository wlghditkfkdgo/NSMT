# AD: ETT main recipe on pop LIF (나) at NSMT epoch caps (suites flif-v1-ad-hd01 / flif-v1-ad-nsmtcap code 27c9afc97; SMD no recipe = flif-v1-ad-ep100 code 4d01ade9e)

SMD / MSL / SMAP / PSM x seeds 42 / 7 / 2026; caps SMD / MSL / PSM 100, SMAP 50, patience 3 (validation MSE), best-validation weights tested. Values in %; per cell: mean of 3 seeds (42 / 7 / 2026).

Reproduction gate: PASS (SMD rd_pop_lif_memd seed 42 (cap 10) rerun with the new code: 54 fields identical to the stored run, stored sha 416a42457).

## AUC-PR (main, threshold-free)

| model | SMD | MSL | SMAP | PSM | 4-dataset mean |
|---|---|---|---|---|---|
| pop LIF (나) + recipe (head wd 10, dropout 0.1), NSMT caps | 14.56 (14.53 / 14.47 / 14.70) | 13.98 (14.03 / 14.08 / 13.83) | 11.17 (11.17 / 11.15 / 11.20) | 36.53 (36.50 / 36.48 / 36.62) | 19.06 |
| pop LIF (나), NSMT caps | 16.81 (16.94 / 16.76 / 16.74) | 15.00 (15.02 / 15.03 / 14.96) | 11.88 (11.85 / 11.85 / 11.95) | 40.51 (40.52 / 40.64 / 40.38) | 21.05 |
| pop LIF (나), cap 10 (12-02, stored) | 14.88 (14.89 / 14.82 / 14.93) | 15.07 (15.15 / 15.07 / 14.99) | 11.88 (11.85 / 11.85 / 11.95) | 39.02 (39.04 / 39.05 / 38.98) | 20.21 |
| Spikformer(DE) (PE off), cap 10 (12-03, stored; reference) | 14.96 (14.93 / 14.96 / 14.97) | 15.09 (15.06 / 14.99 / 15.21) | 11.87 (11.81 / 11.88 / 11.94) | 38.99 (38.87 / 39.02 / 39.08) | 20.23 |
| uniform random scores (5 draws) | 4.16 | 10.54 | 12.79 | 27.73 | 13.81 |

## point-adjusted F1 (NSMT Table 9 metric)

| model | SMD | MSL | SMAP | PSM | 4-dataset mean |
|---|---|---|---|---|---|
| pop LIF (나) + recipe (head wd 10, dropout 0.1), NSMT caps | 85.60 (86.01 / 85.40 / 85.39) | 81.50 (81.53 / 81.56 / 81.43) | 67.89 (67.33 / 68.99 / 67.35) | 96.43 (96.43 / 96.45 / 96.41) | 82.86 |
| pop LIF (나), NSMT caps | 84.30 (84.80 / 83.53 / 84.56) | 74.50 (73.73 / 75.59 / 74.20) | 74.92 (75.51 / 69.36 / 79.87) | 95.20 (95.48 / 95.14 / 94.99) | 82.23 |
| pop LIF (나), cap 10 (12-02, stored) | 85.82 (85.59 / 85.41 / 86.48) | 75.34 (75.90 / 74.14 / 75.99) | 74.92 (75.51 / 69.36 / 79.87) | 95.93 (95.72 / 96.36 / 95.71) | 83.00 |
| Spikformer(DE) (PE off), cap 10 (12-03, stored; reference) | 86.07 (86.58 / 84.97 / 86.67) | 74.43 (76.32 / 72.67 / 74.28) | 78.35 (77.61 / 77.61 / 79.82) | 95.71 (95.72 / 95.72 / 95.70) | 83.64 |
| uniform random scores (5 draws) | 79.81 | 84.57 | 93.82 | 95.91 | 88.53 |
| Informer (published) | 81.65 | 84.06 | 69.92 | 77.10 | 78.18 |
| Autoformer (published) | 85.11 | 79.05 | 71.12 | 93.29 | 82.14 |
| ETSformer (published) | 83.13 | 85.03 | 69.50 | 91.76 | 82.36 |
| FEDformer (published) | 85.08 | 78.57 | 70.76 | 97.23 | 82.91 |
| PatchTST (published) | 84.62 | 78.70 | 68.82 | 96.08 | 82.06 |

## AUC-ROC

| model | SMD | MSL | SMAP | PSM | 4-dataset mean |
|---|---|---|---|---|---|
| pop LIF (나) + recipe (head wd 10, dropout 0.1), NSMT caps | 73.85 (73.88 / 73.78 / 73.90) | 59.86 (59.86 / 60.17 / 59.54) | 43.44 (43.33 / 43.50 / 43.49) | 58.47 (58.43 / 58.43 / 58.54) | 58.90 |
| pop LIF (나), NSMT caps | 76.05 (76.12 / 76.12 / 75.90) | 61.45 (61.38 / 61.56 / 61.42) | 45.31 (45.20 / 45.23 / 45.49) | 61.14 (61.12 / 61.17 / 61.12) | 60.99 |
| pop LIF (나), cap 10 (12-02, stored) | 74.12 (74.13 / 74.11 / 74.11) | 61.66 (61.91 / 61.68 / 61.40) | 45.31 (45.20 / 45.23 / 45.49) | 60.57 (60.60 / 60.61 / 60.50) | 60.41 |
| Spikformer(DE) (PE off), cap 10 (12-03, stored; reference) | 74.23 (74.21 / 74.21 / 74.26) | 61.73 (61.78 / 61.70 / 61.71) | 45.23 (45.14 / 44.99 / 45.57) | 60.54 (60.46 / 60.57 / 60.59) | 60.43 |
| uniform random scores (5 draws) | 49.95 | 49.98 | 50.00 | 49.99 | 49.98 |

## raw F1 (no point adjustment)

| model | SMD | MSL | SMAP | PSM | 4-dataset mean |
|---|---|---|---|---|---|
| pop LIF (나) + recipe (head wd 10, dropout 0.1), NSMT caps | 10.30 (10.28 / 10.28 / 10.34) | 5.14 (5.27 / 5.27 / 4.88) | 2.38 (2.48 / 2.28 / 2.38) | 4.23 (4.24 / 4.22 / 4.24) | 5.51 |
| pop LIF (나), NSMT caps | 12.25 (12.23 / 12.08 / 12.44) | 6.60 (6.67 / 6.66 / 6.47) | 2.93 (2.90 / 2.95 / 2.94) | 4.46 (4.48 / 4.49 / 4.42) | 6.56 |
| pop LIF (나), cap 10 (12-02, stored) | 10.74 (10.77 / 10.78 / 10.68) | 6.63 (6.61 / 6.61 / 6.68) | 2.93 (2.90 / 2.95 / 2.94) | 4.25 (4.25 / 4.26 / 4.23) | 6.14 |
| Spikformer(DE) (PE off), cap 10 (12-03, stored; reference) | 10.68 (10.68 / 10.63 / 10.74) | 6.51 (6.35 / 6.38 / 6.79) | 2.97 (2.92 / 3.10 / 2.87) | 4.27 (4.25 / 4.24 / 4.30) | 6.10 |
| uniform random scores (5 draws) | 0.93 | 1.82 | 1.85 | 1.92 | 1.63 |

## verdicts (12 pairs; H1 pre-registered; d = A - B)

| comparison | metric | mean d (%p) | pairs d > 0 / d < 0 | clear difference | energy A / B | bar (+0.1 %p, <= 1.5x) | SMD d | MSL d | SMAP d | PSM d |
|---|---|---|---|---|---|---|---|---|---|---|
| H1 recipe - no recipe (NSMT caps) | aucpr | -1.99 | 0 / 12 | worse | 1.397x | below | -2.25 | -1.03 | -0.71 | -3.98 |
| H1 recipe - no recipe (NSMT caps) | pa_f1 | +0.63 | 9 / 3 | no clear difference | 1.397x | pass | +1.30 | +7.00 | -7.03 | +1.23 |
| H1 recipe - no recipe (NSMT caps) | aucroc (report only) | -2.08 | 0 / 12 | worse | 1.397x | below | -2.20 | -1.59 | -1.87 | -2.67 |
| H1 recipe - no recipe (NSMT caps) | raw_f1 (report only) | -1.05 | 0 / 12 | worse | 1.397x | below | -1.95 | -1.46 | -0.55 | -0.23 |
| H2 no recipe: NSMT caps - cap 10 (report only) | aucpr (report only) | +0.84 | 6 / 3 | no clear difference | 1.011x | pass | +1.93 | -0.07 | +0.00 | +1.49 |
| H2 no recipe: NSMT caps - cap 10 (report only) | pa_f1 (report only) | -0.77 | 1 / 8 | no clear difference | 1.011x | below | -1.53 | -0.84 | +0.00 | -0.73 |
| H2 no recipe: NSMT caps - cap 10 (report only) | aucroc (report only) | +0.57 | 7 / 2 | no clear difference | 1.011x | pass | +1.93 | -0.21 | +0.00 | +0.57 |
| H2 no recipe: NSMT caps - cap 10 (report only) | raw_f1 (report only) | +0.42 | 8 / 1 | no clear difference | 1.011x | pass | +1.51 | -0.03 | +0.00 | +0.22 |
| H3 recipe (NSMT caps) - no recipe (cap 10) (report only) | aucpr (report only) | -1.15 | 0 / 12 | worse | 1.412x | below | -0.32 | -1.09 | -0.71 | -2.49 |
| H3 recipe (NSMT caps) - no recipe (cap 10) (report only) | pa_f1 (report only) | -0.15 | 7 / 5 | no clear difference | 1.412x | below | -0.23 | +6.17 | -7.03 | +0.50 |
| H3 recipe (NSMT caps) - no recipe (cap 10) (report only) | aucroc (report only) | -1.51 | 0 / 12 | worse | 1.412x | below | -0.27 | -1.81 | -1.87 | -2.10 |
| H3 recipe (NSMT caps) - no recipe (cap 10) (report only) | raw_f1 (report only) | -0.62 | 1 / 11 | no clear difference | 1.412x | below | -0.44 | -1.49 | -0.55 | -0.01 |

Runs stopped early (epochs run < cap): recipe 12 / 12, no recipe 12 / 12.

## per run: epochs, validation MSE, energy, time

| dataset | seed | cap | recipe: best epoch / run, val MSE | no recipe: best epoch / run, val MSE | cap 10: best / run | energy uJ recipe / no recipe | time s recipe / no recipe |
|---|---|---|---|---|---|---|---|
| SMD | 42 | 100 | 26 / 30, 0.064171 | 62 / 66, 0.010626 | 9 / 10 | 37.52 / 36.52 | 1466 / 8204 |
| SMD | 7 | 100 | 26 / 30, 0.064587 | 68 / 72, 0.010294 | 9 / 10 | 37.72 / 36.50 | 1436 / 10371 |
| SMD | 2026 | 100 | 29 / 33, 0.065578 | 72 / 76, 0.009418 | 9 / 10 | 37.76 / 36.27 | 1607 / 9227 |
| MSL | 42 | 100 | 1 / 5, 0.184100 | 29 / 33, 0.004065 | 9 / 10 | 69.17 / 68.06 | 4298 / 15538 |
| MSL | 7 | 100 | 1 / 5, 0.183592 | 17 / 21, 0.005157 | 9 / 10 | 69.11 / 68.28 | 4304 / 12867 |
| MSL | 2026 | 100 | 3 / 7, 0.178281 | 13 / 17, 0.005462 | 9 / 10 | 70.33 / 68.63 | 5302 / 10263 |
| SMAP | 42 | 50 | 5 / 9, 0.088923 | 5 / 9, 0.000766 | 5 / 9 | 143.76 / 75.29 | 22179 / 26851 |
| SMAP | 7 | 50 | 6 / 10, 0.082948 | 6 / 10, 0.000744 | 6 / 10 | 150.56 / 74.90 | 27775 / 23294 |
| SMAP | 2026 | 50 | 9 / 13, 0.077421 | 9 / 13, 0.000524 | 9 / 10 | 160.60 / 75.75 | 27739 / 27718 |
| PSM | 42 | 100 | 24 / 28, 0.015846 | 66 / 70, 0.002509 | 9 / 10 | 37.26 / 31.87 | 10964 / 23293 |
| PSM | 7 | 100 | 24 / 28, 0.015730 | 61 / 65, 0.002503 | 9 / 10 | 37.22 / 31.57 | 11049 / 20423 |
| PSM | 2026 | 100 | 24 / 28, 0.015914 | 67 / 71, 0.002612 | 9 / 10 | 37.21 / 32.12 | 9956 / 19711 |

Published PA-F1 source: point-adjusted F1 (%), copied 2026-12-02 from pdftotext -layout of arXiv 2210.02186v3 (TimesNet, ICLR 2023) Table 15 (Informer, Autoformer, ETSformer, FEDformer) and arXiv 2302.11939v6 (One Fits All, NeurIPS 2023) Table 27 (PatchTST); the five DNN rows of NSMT Table 9, whose PSM column is wrong for ETSformer / PatchTST (swapped with SWaT) and Informer / Autoformer / FEDformer (= their SWaT values). NSMT row = NSMT Table 9 (internal reference only, not a paper baseline)
