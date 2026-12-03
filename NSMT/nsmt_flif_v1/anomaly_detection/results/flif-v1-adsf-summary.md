# AD: Spikformer(DE) (PE off; suite flif-v1-ad-sfde, code 4d01ade9e) vs pop LIF (나) / + aux (suite flif-v1-ad, code 416a42457)

SMD / MSL / SMAP / PSM x seeds 42 / 7 / 2026, the 12-02 AD protocol (10 epochs, patience 3, NSMT AD hyperparameters). Values in %; per cell: mean of 3 seeds (42 / 7 / 2026).

Reproduction gate: PASS (SMD rd_pop_lif_memd seed 42 rerun with the new code: 54 fields identical to the stored run).

## AUC-PR (main, threshold-free)

| model | SMD | MSL | SMAP | PSM | 4-dataset mean |
|---|---|---|---|---|---|
| Spikformer(DE) (PE off) | 14.96 (14.93 / 14.96 / 14.97) | 15.09 (15.06 / 14.99 / 15.21) | 11.87 (11.81 / 11.88 / 11.94) | 38.99 (38.87 / 39.02 / 39.08) | 20.23 |
| pop LIF (나) | 14.88 (14.89 / 14.82 / 14.93) | 15.07 (15.15 / 15.07 / 14.99) | 11.88 (11.85 / 11.85 / 11.95) | 39.02 (39.04 / 39.05 / 38.98) | 20.21 |
| pop LIF (나) + aux | 14.93 (14.94 / 14.84 / 15.01) | 15.11 (15.11 / 15.03 / 15.18) | 11.86 (11.85 / 11.84 / 11.90) | 39.03 (39.06 / 39.06 / 38.98) | 20.23 |
| uniform random scores (5 draws) | 4.16 | 10.54 | 12.79 | 27.73 | 13.81 |

## point-adjusted F1 (NSMT Table 9 metric)

| model | SMD | MSL | SMAP | PSM | 4-dataset mean |
|---|---|---|---|---|---|
| Spikformer(DE) (PE off) | 86.07 (86.58 / 84.97 / 86.67) | 74.43 (76.32 / 72.67 / 74.28) | 78.35 (77.61 / 77.61 / 79.82) | 95.71 (95.72 / 95.72 / 95.70) | 83.64 |
| pop LIF (나) | 85.82 (85.59 / 85.41 / 86.48) | 75.34 (75.90 / 74.14 / 75.99) | 74.92 (75.51 / 69.36 / 79.87) | 95.93 (95.72 / 96.36 / 95.71) | 83.00 |
| pop LIF (나) + aux | 86.38 (86.43 / 86.25 / 86.47) | 75.23 (74.10 / 75.88 / 75.71) | 74.99 (73.46 / 75.64 / 75.86) | 95.68 (95.66 / 95.68 / 95.69) | 83.07 |
| uniform random scores (5 draws) | 79.81 | 84.57 | 93.82 | 95.91 | 88.53 |
| Informer (published) | 81.65 | 84.06 | 69.92 | 77.10 | 78.18 |
| Autoformer (published) | 85.11 | 79.05 | 71.12 | 93.29 | 82.14 |
| ETSformer (published) | 83.13 | 85.03 | 69.50 | 91.76 | 82.36 |
| FEDformer (published) | 85.08 | 78.57 | 70.76 | 97.23 | 82.91 |
| PatchTST (published) | 84.62 | 78.70 | 68.82 | 96.08 | 82.06 |

## AUC-ROC

| model | SMD | MSL | SMAP | PSM | 4-dataset mean |
|---|---|---|---|---|---|
| Spikformer(DE) (PE off) | 74.23 (74.21 / 74.21 / 74.26) | 61.73 (61.78 / 61.70 / 61.71) | 45.23 (45.14 / 44.99 / 45.57) | 60.54 (60.46 / 60.57 / 60.59) | 60.43 |
| pop LIF (나) | 74.12 (74.13 / 74.11 / 74.11) | 61.66 (61.91 / 61.68 / 61.40) | 45.31 (45.20 / 45.23 / 45.49) | 60.57 (60.60 / 60.61 / 60.50) | 60.41 |
| pop LIF (나) + aux | 74.19 (74.17 / 74.19 / 74.22) | 61.99 (62.03 / 61.86 / 62.06) | 45.21 (45.15 / 45.29 / 45.21) | 60.58 (60.62 / 60.61 / 60.50) | 60.49 |
| uniform random scores (5 draws) | 49.95 | 49.98 | 50.00 | 49.99 | 49.98 |

## raw F1 (no point adjustment)

| model | SMD | MSL | SMAP | PSM | 4-dataset mean |
|---|---|---|---|---|---|
| Spikformer(DE) (PE off) | 10.68 (10.68 / 10.63 / 10.74) | 6.51 (6.35 / 6.38 / 6.79) | 2.97 (2.92 / 3.10 / 2.87) | 4.27 (4.25 / 4.24 / 4.30) | 6.10 |
| pop LIF (나) | 10.74 (10.77 / 10.78 / 10.68) | 6.63 (6.61 / 6.61 / 6.68) | 2.93 (2.90 / 2.95 / 2.94) | 4.25 (4.25 / 4.26 / 4.23) | 6.14 |
| pop LIF (나) + aux | 10.74 (10.74 / 10.79 / 10.69) | 6.52 (6.51 / 6.43 / 6.61) | 2.91 (2.95 / 2.86 / 2.93) | 4.26 (4.26 / 4.28 / 4.25) | 6.11 |
| uniform random scores (5 draws) | 0.93 | 1.82 | 1.85 | 1.92 | 1.63 |

## verdicts (12 pairs; pre-registered; d = ours - Spikformer(DE))

| comparison | metric | mean d (%p) | pairs d > 0 / d < 0 | clear difference | energy ours / SF(DE) | bar (+0.1 %p, <= 1.5x) | SMD d | MSL d | SMAP d | PSM d |
|---|---|---|---|---|---|---|---|---|---|---|
| S1 pop LIF (나) - Spikformer(DE) | aucpr | -0.01 | 6 / 6 | no clear difference | 1.031x | below | -0.07 | -0.02 | +0.01 | +0.03 |
| S1 pop LIF (나) - Spikformer(DE) | pa_f1 | -0.64 | 6 / 6 | no clear difference | 1.031x | below | -0.24 | +0.91 | -3.43 | +0.22 |
| S1 pop LIF (나) - Spikformer(DE) | aucroc (report only) | -0.02 | 5 / 7 | no clear difference | 1.031x | below | -0.11 | -0.07 | +0.07 | +0.03 |
| S1 pop LIF (나) - Spikformer(DE) | raw_f1 (report only) | +0.03 | 6 / 6 | no clear difference | 1.031x | below | +0.06 | +0.12 | -0.04 | -0.02 |
| S2 pop LIF (나) + aux - Spikformer(DE) | aucpr | +0.01 | 7 / 5 | no clear difference | 1.040x | below | -0.03 | +0.02 | -0.01 | +0.05 |
| S2 pop LIF (나) + aux - Spikformer(DE) | pa_f1 | -0.57 | 3 / 9 | no clear difference | 1.040x | below | +0.31 | +0.80 | -3.36 | -0.04 |
| S2 pop LIF (나) + aux - Spikformer(DE) | aucroc (report only) | +0.06 | 7 / 5 | no clear difference | 1.040x | below | -0.03 | +0.25 | -0.02 | +0.04 |
| S2 pop LIF (나) + aux - Spikformer(DE) | raw_f1 (report only) | +0.00 | 8 / 4 | no clear difference | 1.040x | below | +0.06 | +0.01 | -0.05 | -0.00 |

## per run: energy, epochs, time

| dataset | model | seed | syn energy uJ | best epoch / run | val MSE best | time s |
|---|---|---|---|---|---|---|
| SMD | Spikformer(DE) (PE off) | 42 | 34.780 | 9 / 10 | 0.041788 | 676 |
| SMD | Spikformer(DE) (PE off) | 7 | 34.837 | 9 / 10 | 0.040129 | 556 |
| SMD | Spikformer(DE) (PE off) | 2026 | 34.865 | 9 / 10 | 0.038938 | 485 |
| SMD | pop LIF (나) | 42 | 35.423 | 9 / 10 | 0.041905 | 1609 |
| SMD | pop LIF (나) | 7 | 35.462 | 9 / 10 | 0.039417 | 1613 |
| SMD | pop LIF (나) | 2026 | 35.387 | 9 / 10 | 0.040694 | 1376 |
| SMD | pop LIF (나) + aux | 42 | 35.461 | 9 / 10 | 0.042544 | 1624 |
| SMD | pop LIF (나) + aux | 7 | 35.548 | 9 / 10 | 0.039719 | 1598 |
| SMD | pop LIF (나) + aux | 2026 | 35.494 | 9 / 10 | 0.040819 | 1380 |
| MSL | Spikformer(DE) (PE off) | 42 | 64.599 | 9 / 10 | 0.005573 | 6428 |
| MSL | Spikformer(DE) (PE off) | 7 | 64.356 | 9 / 10 | 0.005584 | 6488 |
| MSL | Spikformer(DE) (PE off) | 2026 | 64.909 | 9 / 10 | 0.005646 | 6344 |
| MSL | pop LIF (나) | 42 | 68.351 | 9 / 10 | 0.005520 | 6465 |
| MSL | pop LIF (나) | 7 | 68.274 | 9 / 10 | 0.006911 | 6579 |
| MSL | pop LIF (나) | 2026 | 68.609 | 9 / 10 | 0.007010 | 6245 |
| MSL | pop LIF (나) + aux | 42 | 68.426 | 9 / 10 | 0.006898 | 6541 |
| MSL | pop LIF (나) + aux | 7 | 68.336 | 9 / 10 | 0.006941 | 8161 |
| MSL | pop LIF (나) + aux | 2026 | 68.412 | 9 / 10 | 0.007012 | 11272 |
| SMAP | Spikformer(DE) (PE off) | 42 | 74.233 | 5 / 9 | 0.000641 | 22747 |
| SMAP | Spikformer(DE) (PE off) | 7 | 74.036 | 6 / 10 | 0.000614 | 23700 |
| SMAP | Spikformer(DE) (PE off) | 2026 | 74.923 | 9 / 10 | 0.000464 | 23808 |
| SMAP | pop LIF (나) | 42 | 75.291 | 5 / 9 | 0.000766 | 39252 |
| SMAP | pop LIF (나) | 7 | 74.903 | 6 / 10 | 0.000744 | 40965 |
| SMAP | pop LIF (나) | 2026 | 75.746 | 9 / 10 | 0.000524 | 48248 |
| SMAP | pop LIF (나) + aux | 42 | 75.393 | 5 / 9 | 0.000735 | 37323 |
| SMAP | pop LIF (나) + aux | 7 | 75.916 | 6 / 10 | 0.000736 | 52484 |
| SMAP | pop LIF (나) + aux | 2026 | 77.356 | 9 / 10 | 0.000524 | 42935 |
| PSM | Spikformer(DE) (PE off) | 42 | 29.515 | 9 / 10 | 0.005641 | 5301 |
| PSM | Spikformer(DE) (PE off) | 7 | 29.425 | 9 / 10 | 0.005548 | 4934 |
| PSM | Spikformer(DE) (PE off) | 2026 | 29.485 | 9 / 10 | 0.005596 | 5192 |
| PSM | pop LIF (나) | 42 | 30.600 | 9 / 10 | 0.005608 | 11168 |
| PSM | pop LIF (나) | 7 | 30.520 | 9 / 10 | 0.005576 | 11444 |
| PSM | pop LIF (나) | 2026 | 30.546 | 9 / 10 | 0.005726 | 10845 |
| PSM | pop LIF (나) + aux | 42 | 31.290 | 9 / 10 | 0.005536 | 10922 |
| PSM | pop LIF (나) + aux | 7 | 31.251 | 9 / 10 | 0.005570 | 11181 |
| PSM | pop LIF (나) + aux | 2026 | 31.314 | 9 / 10 | 0.005722 | 10794 |

## energy (mean of 3 seeds, uJ)

| model | SMD | MSL | SMAP | PSM | mean |
|---|---|---|---|---|---|
| Spikformer(DE) (PE off) | 34.83 | 64.62 | 74.40 | 29.48 | 50.83 |
| pop LIF (나) | 35.42 | 68.41 | 75.31 | 30.56 | 52.43 |
| pop LIF (나) + aux | 35.50 | 68.39 | 76.22 | 31.28 | 52.85 |

## epoch-cap pilot (suite flif-v1-ad-ep100): SMD, cap 100 (patience 3) vs cap 10; report only

| model | metric | cap 10 (42 / 7 / 2026) | cap 100 (42 / 7 / 2026) | mean d (%p) | seeds d > 0 / < 0 | reading |
|---|---|---|---|---|---|---|
| pop LIF (나) | aucpr | 14.88 (14.89 / 14.82 / 14.93) | 16.81 (16.94 / 16.76 / 16.74) | +1.93 | 3 / 0 | up |
| pop LIF (나) | pa_f1 | 85.82 (85.59 / 85.41 / 86.48) | 84.30 (84.80 / 83.53 / 84.56) | -1.53 | 0 / 3 | down |
| pop LIF (나) | aucroc | 74.12 (74.13 / 74.11 / 74.11) | 76.05 (76.12 / 76.12 / 75.90) | +1.93 | 3 / 0 | up (report only) |
| pop LIF (나) | raw_f1 | 10.74 (10.77 / 10.78 / 10.68) | 12.25 (12.23 / 12.08 / 12.44) | +1.51 | 3 / 0 | up (report only) |
| pop LIF (나) + aux | aucpr | 14.93 (14.94 / 14.84 / 15.01) | 17.02 (17.14 / 16.99 / 16.92) | +2.09 | 3 / 0 | up |
| pop LIF (나) + aux | pa_f1 | 86.38 (86.43 / 86.25 / 86.47) | 84.89 (84.68 / 84.68 / 85.31) | -1.49 | 0 / 3 | down |
| pop LIF (나) + aux | aucroc | 74.19 (74.17 / 74.19 / 74.22) | 76.22 (76.54 / 76.22 / 75.90) | +2.03 | 3 / 0 | up (report only) |
| pop LIF (나) + aux | raw_f1 | 10.74 (10.74 / 10.79 / 10.69) | 12.33 (12.25 / 12.32 / 12.41) | +1.59 | 3 / 0 | up (report only) |
| Spikformer(DE) (PE off) | aucpr | 14.96 (14.93 / 14.96 / 14.97) | 16.96 (16.84 / 16.98 / 17.05) | +2.00 | 3 / 0 | up |
| Spikformer(DE) (PE off) | pa_f1 | 86.07 (86.58 / 84.97 / 86.67) | 86.17 (86.54 / 85.16 / 86.80) | +0.10 | 2 / 1 | no clear change |
| Spikformer(DE) (PE off) | aucroc | 74.23 (74.21 / 74.21 / 74.26) | 76.15 (76.20 / 76.03 / 76.20) | +1.92 | 3 / 0 | up (report only) |
| Spikformer(DE) (PE off) | raw_f1 | 10.68 (10.68 / 10.63 / 10.74) | 12.31 (12.26 / 12.31 / 12.36) | +1.63 | 3 / 0 | up (report only) |

| model | seed | cap 10: best epoch / run, val MSE | cap 100: best epoch / run, val MSE | energy uJ cap 10 / 100 | time s cap 100 |
|---|---|---|---|---|---|
| pop LIF (나) | 42 | 9 / 10, 0.041905 | 62 / 66, 0.010626 | 35.42 / 36.52 | 8204 |
| pop LIF (나) | 7 | 9 / 10, 0.039417 | 68 / 72, 0.010294 | 35.46 / 36.50 | 10371 |
| pop LIF (나) | 2026 | 9 / 10, 0.040694 | 72 / 76, 0.009418 | 35.39 / 36.27 | 9227 |
| pop LIF (나) + aux | 42 | 9 / 10, 0.042544 | 71 / 75, 0.009925 | 35.46 / 37.03 | 9292 |
| pop LIF (나) + aux | 7 | 9 / 10, 0.039719 | 61 / 65, 0.010585 | 35.55 / 36.73 | 7949 |
| pop LIF (나) + aux | 2026 | 9 / 10, 0.040819 | 51 / 55, 0.011615 | 35.49 / 36.54 | 7756 |
| Spikformer(DE) (PE off) | 42 | 9 / 10, 0.041788 | 44 / 48, 0.012671 | 34.78 / 35.86 | 2328 |
| Spikformer(DE) (PE off) | 7 | 9 / 10, 0.040129 | 61 / 65, 0.009590 | 34.84 / 36.06 | 3341 |
| Spikformer(DE) (PE off) | 2026 | 9 / 10, 0.038938 | 53 / 57, 0.010611 | 34.86 / 36.05 | 2865 |

| at cap 100 (SMD, 3 pairs) | metric | mean d (%p) | seeds d > 0 / < 0 |
|---|---|---|---|
| pop LIF (나) - Spikformer(DE) (PE off) | aucpr | -0.14 | 1 / 2 |
| pop LIF (나) - Spikformer(DE) (PE off) | pa_f1 | -1.87 | 0 / 3 |
| pop LIF (나) + aux - Spikformer(DE) (PE off) | aucpr | +0.06 | 2 / 1 |
| pop LIF (나) + aux - Spikformer(DE) (PE off) | pa_f1 | -1.28 | 0 / 3 |

Published PA-F1 source: point-adjusted F1 (%), copied 2026-12-02 from pdftotext -layout of arXiv 2210.02186v3 (TimesNet, ICLR 2023) Table 15 (Informer, Autoformer, ETSformer, FEDformer) and arXiv 2302.11939v6 (One Fits All, NeurIPS 2023) Table 27 (PatchTST); the five DNN rows of NSMT Table 9, whose PSM column is wrong for ETSformer / PatchTST (swapped with SWaT) and Informer / Autoformer / FEDformer (= their SWaT values). NSMT row = NSMT Table 9 (internal reference only, not a paper baseline)
