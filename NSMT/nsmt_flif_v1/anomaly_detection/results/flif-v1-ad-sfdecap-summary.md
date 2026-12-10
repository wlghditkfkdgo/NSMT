# AD: pop LIF (나) vs Spikformer(DE) at NSMT epoch caps (suite flif-v1-ad-sfdecap, code bb78ab9fe; SMD Spikformer(DE) = stored flif-v1-ad-ep100)

NSMT lr and caps (SMD / MSL / PSM 100, SMAP 50), patience 3 on the validation MSE, best-validation weights tested. Values in %; per cell: mean (42 / 7 / 2026).

Reproduction gates: PASS (SMD rd_pop_lif_memd seed 42 (cap 10) vs flif-v1-ad: 54 fields identical, stored sha 416a42457; SMD spkall_lif seed 42 (cap 10) vs flif-v1-ad-sfde: 42 fields identical, stored sha 4d01ade9e).

## AUC-PR (main, threshold-free)

| model | SMD | MSL | SMAP | PSM | 4-dataset mean |
|---|---|---|---|---|---|
| pop LIF (나), NSMT caps | 16.81 (16.94 / 16.76 / 16.74) | 15.00 (15.02 / 15.03 / 14.96) | 11.88 (11.85 / 11.85 / 11.95) | 40.51 (40.52 / 40.64 / 40.38) | 21.05 |
| Spikformer(DE) (PE off), NSMT caps | 16.96 (16.84 / 16.98 / 17.05) | 14.98 (14.87 / 15.02 / 15.04) | 11.87 (11.81 / 11.88 / 11.94) | 40.55 (40.55 / 40.51 / 40.59) | 21.09 |
| pop LIF (나), cap 10 (12-02, stored; report) | 14.88 (14.89 / 14.82 / 14.93) | 15.07 (15.15 / 15.07 / 14.99) | 11.88 (11.85 / 11.85 / 11.95) | 39.02 (39.04 / 39.05 / 38.98) | 20.21 |
| Spikformer(DE), cap 10 (12-03, stored; report) | 14.96 (14.93 / 14.96 / 14.97) | 15.09 (15.06 / 14.99 / 15.21) | 11.87 (11.81 / 11.88 / 11.94) | 38.99 (38.87 / 39.02 / 39.08) | 20.23 |
| uniform random scores (5 draws; reference) | 4.16 | 10.54 | 12.79 | 27.73 | 13.81 |

## point-adjusted F1 (NSMT Table 9 metric)

| model | SMD | MSL | SMAP | PSM | 4-dataset mean |
|---|---|---|---|---|---|
| pop LIF (나), NSMT caps | 84.30 (84.80 / 83.53 / 84.56) | 74.50 (73.73 / 75.59 / 74.20) | 74.92 (75.51 / 69.36 / 79.87) | 95.20 (95.48 / 95.14 / 94.99) | 82.23 |
| Spikformer(DE) (PE off), NSMT caps | 86.17 (86.54 / 85.16 / 86.80) | 74.95 (75.94 / 75.04 / 73.87) | 78.35 (77.61 / 77.61 / 79.82) | 95.24 (95.18 / 95.44 / 95.10) | 83.68 |
| pop LIF (나), cap 10 (12-02, stored; report) | 85.82 (85.59 / 85.41 / 86.48) | 75.34 (75.90 / 74.14 / 75.99) | 74.92 (75.51 / 69.36 / 79.87) | 95.93 (95.72 / 96.36 / 95.71) | 83.00 |
| Spikformer(DE), cap 10 (12-03, stored; report) | 86.07 (86.58 / 84.97 / 86.67) | 74.43 (76.32 / 72.67 / 74.28) | 78.35 (77.61 / 77.61 / 79.82) | 95.71 (95.72 / 95.72 / 95.70) | 83.64 |
| uniform random scores (5 draws; reference) | 79.81 | 84.57 | 93.82 | 95.91 | 88.53 |

## AUC-ROC

| model | SMD | MSL | SMAP | PSM | 4-dataset mean |
|---|---|---|---|---|---|
| pop LIF (나), NSMT caps | 76.05 (76.12 / 76.12 / 75.90) | 61.45 (61.38 / 61.56 / 61.42) | 45.31 (45.20 / 45.23 / 45.49) | 61.14 (61.12 / 61.17 / 61.12) | 60.99 |
| Spikformer(DE) (PE off), NSMT caps | 76.15 (76.20 / 76.03 / 76.20) | 61.25 (61.11 / 61.41 / 61.25) | 45.23 (45.14 / 44.99 / 45.57) | 61.12 (61.07 / 61.13 / 61.15) | 60.94 |
| pop LIF (나), cap 10 (12-02, stored; report) | 74.12 (74.13 / 74.11 / 74.11) | 61.66 (61.91 / 61.68 / 61.40) | 45.31 (45.20 / 45.23 / 45.49) | 60.57 (60.60 / 60.61 / 60.50) | 60.41 |
| Spikformer(DE), cap 10 (12-03, stored; report) | 74.23 (74.21 / 74.21 / 74.26) | 61.73 (61.78 / 61.70 / 61.71) | 45.23 (45.14 / 44.99 / 45.57) | 60.54 (60.46 / 60.57 / 60.59) | 60.43 |
| uniform random scores (5 draws; reference) | 49.95 | 49.98 | 50.00 | 49.99 | 49.98 |

## raw F1 (no point adjustment)

| model | SMD | MSL | SMAP | PSM | 4-dataset mean |
|---|---|---|---|---|---|
| pop LIF (나), NSMT caps | 12.25 (12.23 / 12.08 / 12.44) | 6.60 (6.67 / 6.66 / 6.47) | 2.93 (2.90 / 2.95 / 2.94) | 4.46 (4.48 / 4.49 / 4.42) | 6.56 |
| Spikformer(DE) (PE off), NSMT caps | 12.31 (12.26 / 12.31 / 12.36) | 6.54 (6.44 / 6.59 / 6.59) | 2.97 (2.92 / 3.10 / 2.87) | 4.54 (4.59 / 4.46 / 4.55) | 6.59 |
| pop LIF (나), cap 10 (12-02, stored; report) | 10.74 (10.77 / 10.78 / 10.68) | 6.63 (6.61 / 6.61 / 6.68) | 2.93 (2.90 / 2.95 / 2.94) | 4.25 (4.25 / 4.26 / 4.23) | 6.14 |
| Spikformer(DE), cap 10 (12-03, stored; report) | 10.68 (10.68 / 10.63 / 10.74) | 6.51 (6.35 / 6.38 / 6.79) | 2.97 (2.92 / 3.10 / 2.87) | 4.27 (4.25 / 4.24 / 4.30) | 6.10 |
| uniform random scores (5 draws; reference) | 0.93 | 1.82 | 1.85 | 1.92 | 1.63 |

## verdicts (12 pairs; S1 pre-registered; d = A - B)

| comparison | metric | mean d (%p) | pairs d > 0 / d < 0 | clear difference (need 8) | energy A / B | bar (+0.1 %p, <= 1.5x) | SMD d | MSL d | SMAP d | PSM d |
|---|---|---|---|---|---|---|---|---|---|---|
| S1 pop LIF (나) - Spikformer(DE), NSMT caps | aucpr | -0.04 | 6 / 6 | no clear difference | 1.031x | below | -0.14 | +0.02 | +0.01 | -0.04 |
| S1 pop LIF (나) - Spikformer(DE), NSMT caps | pa_f1 | -1.45 | 4 / 8 | worse | 1.031x | below | -1.87 | -0.44 | -3.43 | -0.04 |
| S1 pop LIF (나) - Spikformer(DE), NSMT caps | aucroc (report only) | +0.05 | 8 / 4 | no clear difference | 1.031x | below | -0.10 | +0.20 | +0.07 | +0.02 |
| S1 pop LIF (나) - Spikformer(DE), NSMT caps | raw_f1 (report only) | -0.03 | 5 / 7 | no clear difference | 1.031x | below | -0.06 | +0.06 | -0.04 | -0.07 |
| S0 pop LIF (나) - Spikformer(DE), cap 10 (stored 12-03; report only) | aucpr (report only) | -0.01 | 6 / 6 | no clear difference | 1.031x | below | -0.07 | -0.02 | +0.01 | +0.03 |
| S0 pop LIF (나) - Spikformer(DE), cap 10 (stored 12-03; report only) | pa_f1 (report only) | -0.64 | 6 / 6 | no clear difference | 1.031x | below | -0.24 | +0.91 | -3.43 | +0.22 |
| S0 pop LIF (나) - Spikformer(DE), cap 10 (stored 12-03; report only) | aucroc (report only) | -0.02 | 5 / 7 | no clear difference | 1.031x | below | -0.11 | -0.07 | +0.07 | +0.03 |
| S0 pop LIF (나) - Spikformer(DE), cap 10 (stored 12-03; report only) | raw_f1 (report only) | +0.03 | 6 / 6 | no clear difference | 1.031x | below | +0.06 | +0.12 | -0.04 | -0.02 |
| C1 Spikformer(DE): NSMT caps - cap 10 (report only) | aucpr (report only) | +0.86 | 7 / 2 | no clear difference | 1.011x | pass | +2.00 | -0.11 | +0.00 | +1.56 |
| C1 Spikformer(DE): NSMT caps - cap 10 (report only) | pa_f1 (report only) | +0.04 | 3 / 6 | no clear difference | 1.011x | below | +0.10 | +0.52 | +0.00 | -0.47 |
| C1 Spikformer(DE): NSMT caps - cap 10 (report only) | aucroc (report only) | +0.51 | 6 / 3 | no clear difference | 1.011x | pass | +1.92 | -0.48 | +0.00 | +0.58 |
| C1 Spikformer(DE): NSMT caps - cap 10 (report only) | raw_f1 (report only) | +0.48 | 8 / 1 | no clear difference | 1.011x | pass | +1.63 | +0.03 | +0.00 | +0.27 |
| C2 pop LIF (나): NSMT caps - cap 10 (report only) | aucpr (report only) | +0.84 | 6 / 3 | no clear difference | 1.011x | pass | +1.93 | -0.07 | +0.00 | +1.49 |
| C2 pop LIF (나): NSMT caps - cap 10 (report only) | pa_f1 (report only) | -0.77 | 1 / 8 | no clear difference | 1.011x | below | -1.53 | -0.84 | +0.00 | -0.73 |
| C2 pop LIF (나): NSMT caps - cap 10 (report only) | aucroc (report only) | +0.57 | 7 / 2 | no clear difference | 1.011x | pass | +1.93 | -0.21 | +0.00 | +0.57 |
| C2 pop LIF (나): NSMT caps - cap 10 (report only) | raw_f1 (report only) | +0.42 | 8 / 1 | no clear difference | 1.011x | pass | +1.51 | -0.03 | +0.00 | +0.22 |

Runs stopped early (epochs run < cap): pop LIF (나), NSMT caps 12 / 12, Spikformer(DE) (PE off), NSMT caps 12 / 12.

## per run: best / run epochs, validation MSE, energy (uJ), time (s)

| dataset | seed | pop LIF (나) | Spikformer(DE) |
|---|---|---|---|
| SMD | 42 | 62 / 66, 0.010626, 36.52, 8204 | 44 / 48, 0.012671, 35.86, 2328 |
| SMD | 7 | 68 / 72, 0.010294, 36.50, 10371 | 61 / 65, 0.009590, 36.06, 3341 |
| SMD | 2026 | 72 / 76, 0.009418, 36.27, 9227 | 53 / 57, 0.010611, 36.05, 2865 |
| MSL | 42 | 29 / 33, 0.004065, 68.06, 15538 | 19 / 23, 0.004361, 64.54, 8125 |
| MSL | 7 | 17 / 21, 0.005157, 68.28, 12867 | 23 / 27, 0.004083, 64.26, 8537 |
| MSL | 2026 | 13 / 17, 0.005462, 68.63, 10263 | 31 / 35, 0.003705, 65.17, 6666 |
| SMAP | 42 | 5 / 9, 0.000766, 75.29, 26851 | 5 / 9, 0.000641, 74.23, 9760 |
| SMAP | 7 | 6 / 10, 0.000744, 74.90, 23294 | 6 / 10, 0.000614, 74.04, 17232 |
| SMAP | 2026 | 9 / 13, 0.000524, 75.75, 27718 | 9 / 13, 0.000464, 74.92, 20970 |
| PSM | 42 | 66 / 70, 0.002509, 31.87, 23293 | 46 / 50, 0.002885, 30.47, 10643 |
| PSM | 7 | 61 / 65, 0.002503, 31.57, 20423 | 64 / 68, 0.002510, 30.40, 15279 |
| PSM | 2026 | 67 / 71, 0.002612, 32.12, 19711 | 40 / 44, 0.002967, 30.61, 9136 |
