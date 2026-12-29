# qa38 part 2: anomaly detection on the clean split (36 runs)

Training = the first 80 % of the training file, validation = the rest, scaler from the first part; weights of the lowest validation MSE (patience 3, NSMT caps); one score per test row (mean over the windows that contain it). Values in %, mean of the seeds (42 / 7 / 2026).

Reproduction gates: {'gate-train-SMD-F-s42': 'equal', 'gate-train-SMD-D-s42': 'equal', 'gate-test-SMD-F-s42': 'equal'}

## AP (main)

| model | SMD | MSL | SMAP | PSM | mean of the 4 datasets |
|---|---|---|---|---|---|
| NSMT (F) | 15.66 (15.75 / 15.68 / 15.56) | 16.75 (16.67 / 16.84 / 16.73) | 13.02 (13.11 / 13.18 / 12.77) | 46.49 (46.57 / 46.37 / 46.52) | 22.98 |
| reset at every patch, retrained (R) | 15.79 (15.68 / 15.90 / 15.80) | 16.41 (16.42 / 16.37 / 16.45) | 13.14 (13.13 / 13.02 / 13.25) | 46.20 (46.34 / 45.90 / 46.37) | 22.89 |
| Spikformer(DE) (D) | 15.60 (15.72 / 15.35 / 15.75) | 16.38 (16.49 / 16.40 / 16.24) | 13.12 (13.09 / 13.07 / 13.21) | 46.35 (46.33 / 46.71 / 46.01) | 22.86 |
| uniform random scores (5 draws) | 4.14 | 10.56 | 12.76 | 27.83 | 13.82 |
| share of anomalous rows | 4.16 | 10.53 | 12.79 | 27.76 | 13.81 |

## ROC-AUC

| model | SMD | MSL | SMAP | PSM | mean of the 4 datasets |
|---|---|---|---|---|---|
| NSMT (F) | 74.74 (74.80 / 74.80 / 74.61) | 64.44 (63.98 / 64.59 / 64.75) | 46.15 (46.07 / 46.70 / 45.68) | 66.14 (66.17 / 66.07 / 66.17) | 62.86 |
| reset at every patch, retrained (R) | 74.78 (74.80 / 74.78 / 74.76) | 63.94 (64.08 / 63.74 / 64.01) | 46.03 (45.89 / 46.39 / 45.81) | 65.95 (65.97 / 65.78 / 66.08) | 62.68 |
| Spikformer(DE) (D) | 74.64 (74.79 / 74.42 / 74.71) | 63.68 (63.86 / 63.64 / 63.56) | 46.13 (45.82 / 46.69 / 45.89) | 66.05 (66.07 / 66.21 / 65.87) | 62.63 |
| uniform random scores (5 draws) | 49.91 | 50.00 | 49.93 | 50.07 | 49.98 |

## F1 without point adjustment

| model | SMD | MSL | SMAP | PSM | mean of the 4 datasets |
|---|---|---|---|---|---|
| NSMT (F) | 13.84 (14.21 / 13.89 / 13.43) | 9.69 (10.27 / 9.66 / 9.13) | 5.64 (6.12 / 5.57 / 5.23) | 5.99 (6.14 / 5.88 / 5.95) | 8.79 |
| reset at every patch, retrained (R) | 14.18 (13.70 / 14.67 / 14.18) | 8.41 (8.37 / 8.78 / 8.09) | 6.02 (6.11 / 5.62 / 6.34) | 5.83 (5.92 / 5.64 / 5.94) | 8.61 |
| Spikformer(DE) (D) | 13.28 (13.45 / 12.70 / 13.68) | 9.06 (9.57 / 9.46 / 8.15) | 6.02 (6.28 / 5.42 / 6.36) | 5.88 (5.79 / 6.02 / 5.83) | 8.56 |
| uniform random scores (5 draws) | 0.84 | 1.83 | 1.87 | 1.92 | 1.62 |

## F1 with point adjustment

| model | SMD | MSL | SMAP | PSM | mean of the 4 datasets |
|---|---|---|---|---|---|
| NSMT (F) | 85.26 (84.77 / 84.69 / 86.34) | 22.73 (22.22 / 23.59 / 22.37) | 70.42 (67.59 / 71.49 / 72.18) | 89.93 (89.98 / 89.87 / 89.95) | 67.09 |
| reset at every patch, retrained (R) | 85.24 (85.60 / 84.25 / 85.86) | 20.69 (20.02 / 21.93 / 20.12) | 70.62 (71.98 / 67.91 / 71.97) | 90.01 (89.93 / 90.14 / 89.96) | 66.64 |
| Spikformer(DE) (D) | 86.42 (86.19 / 86.75 / 86.33) | 22.59 (22.94 / 22.89 / 21.95) | 71.81 (71.39 / 72.12 / 71.92) | 89.96 (89.93 / 89.90 / 90.03) | 67.69 |
| uniform random scores (5 draws) | 79.46 | 90.01 | 95.57 | 97.53 | 90.64 |

## Differences (12 pairs of dataset and seed, %p)

| pair | metric | mean | pairs + / - | reading | SMD (seeds) | MSL (seeds) | SMAP (seeds) | PSM (seeds) |
|---|---|---|---|---|---|---|---|---|
| F - R (registered) | AP (main) | +0.09 | 8 / 4 | no clear difference | -0.13 (+0.08 / -0.23 / -0.24), no clear change | +0.33 (+0.25 / +0.47 / +0.27), no clear change | -0.12 (-0.03 / +0.15 / -0.48), no clear change | +0.29 (+0.23 / +0.48 / +0.15), no clear change |
| F - R (registered) | ROC-AUC | +0.19 | 9 / 3 | report only | -0.04 (+0.00 / +0.02 / -0.15) | +0.50 (-0.10 / +0.85 / +0.74) | +0.11 (+0.17 / +0.30 / -0.14) | +0.19 (+0.20 / +0.29 / +0.09) |
| F - R (registered) | F1 without point adjustment | +0.18 | 8 / 4 | report only | -0.34 (+0.51 / -0.78 / -0.75) | +1.27 (+1.90 / +0.88 / +1.04) | -0.38 (+0.01 / -0.05 / -1.11) | +0.15 (+0.22 / +0.24 / +0.01) |
| F - R (registered) | F1 with point adjustment | +0.45 | 8 / 4 | report only | +0.03 (-0.84 / +0.44 / +0.48) | +2.04 (+2.20 / +1.66 / +2.25) | -0.19 (-4.39 / +3.59 / +0.21) | -0.08 (+0.05 / -0.27 / -0.01) |
| F - D (registered) | AP (main) | +0.12 | 9 / 3 | no clear difference | +0.06 (+0.04 / +0.33 / -0.18), no clear change | +0.37 (+0.18 / +0.44 / +0.48), no clear change | -0.10 (+0.02 / +0.11 / -0.44), no clear change | +0.14 (+0.24 / -0.34 / +0.51), no clear change |
| F - D (registered) | ROC-AUC | +0.24 | 9 / 3 | report only | +0.09 (+0.01 / +0.38 / -0.10) | +0.75 (+0.12 / +0.95 / +1.19) | +0.02 (+0.25 / +0.01 / -0.21) | +0.09 (+0.10 / -0.14 / +0.30) |
| F - D (registered) | F1 without point adjustment | +0.23 | 8 / 4 | report only | +0.57 (+0.77 / +1.18 / -0.25) | +0.63 (+0.70 / +0.21 / +0.97) | -0.38 (-0.16 / +0.14 / -1.12) | +0.11 (+0.35 / -0.14 / +0.12) |
| F - D (registered) | F1 with point adjustment | -0.61 | 5 / 7 | report only | -1.16 (-1.42 / -2.06 / +0.01) | +0.13 (-0.73 / +0.70 / +0.43) | -1.38 (-3.79 / -0.63 / +0.27) | -0.02 (+0.05 / -0.04 / -0.08) |
| R - D (context) | AP (main) | +0.02 | 7 / 5 | no clear difference | +0.19 (-0.04 / +0.55 / +0.06), no clear change | +0.04 (-0.07 / -0.03 / +0.21), no clear change | +0.02 (+0.05 / -0.04 / +0.04), no clear change | -0.15 (+0.01 / -0.82 / +0.36), no clear change |
| R - D (context) | ROC-AUC | +0.05 | 8 / 4 | report only | +0.14 (+0.00 / +0.36 / +0.05) | +0.26 (+0.22 / +0.10 / +0.45) | -0.10 (+0.07 / -0.30 / -0.07) | -0.10 (-0.10 / -0.43 / +0.21) |
| R - D (context) | F1 without point adjustment | +0.05 | 6 / 6 | report only | +0.91 (+0.26 / +1.96 / +0.50) | -0.65 (-1.19 / -0.68 / -0.07) | +0.00 (-0.17 / +0.19 / -0.01) | -0.05 (+0.13 / -0.38 / +0.11) |
| R - D (context) | F1 with point adjustment | -1.06 | 4 / 8 | report only | -1.19 (-0.59 / -2.50 / -0.47) | -1.90 (-2.92 / -0.96 / -1.83) | -1.19 (+0.59 / -4.21 / +0.05) | +0.05 (+0.00 / +0.23 / -0.07) |

## Training and cost

| dataset | model | best epoch / epochs run (seeds) | stop | validation MSE (seeds) | energy uJ per window | ratio to D | Neocortex firing % | test rows flagged % | hours |
|---|---|---|---|---|---|---|---|---|---|
| SMD | F | 60 of 64 / 66 of 70 / 44 of 48 | patience / patience / patience | 0.01515 / 0.01463 / 0.01776 | 36.24 | 1.014 | 4.74 / 4.99 / 4.40 | 1.07 / 1.13 / 0.97 | 1.3 / 1.4 / 0.9 |
| SMD | R | 48 of 52 / 69 of 73 / 65 of 69 | patience / patience / patience | 0.01667 / 0.01421 / 0.01459 | 36.16 | 1.012 | 0.39 / 0.37 / 0.36 | 1.06 / 1.10 / 1.11 | 0.4 / 0.6 / 0.7 |
| SMD | D | 55 of 59 / 43 of 47 / 54 of 58 | patience / patience / patience | 0.01634 / 0.01827 / 0.01594 | 35.75 | 1.000 | - | 0.98 / 0.90 / 1.00 | 0.6 / 0.5 / 0.5 |
| MSL | F | 27 of 31 / 25 of 29 / 13 of 17 | patience / patience / patience | 0.00972 / 0.00944 / 0.01119 | 68.44 | 1.058 | 5.46 / 4.30 / 5.79 | 1.70 / 1.51 / 1.53 | 8.7 / 7.6 / 4.8 |
| MSL | R | 38 of 42 / 34 of 38 / 17 of 21 | patience / patience / patience | 0.00811 / 0.00802 / 0.01043 | 68.12 | 1.054 | 0.48 / 0.53 / 0.48 | 1.39 / 1.42 / 1.31 | 4.9 / 4.2 / 2.6 |
| MSL | D | 26 of 30 / 25 of 29 / 27 of 31 | patience / patience / patience | 0.00773 / 0.00770 / 0.00782 | 64.66 | 1.000 | - | 1.55 / 1.57 / 1.38 | 2.5 / 1.8 / 2.4 |
| SMAP | F | 3 of 7 / 4 of 8 / 2 of 6 | patience / patience / patience | 0.00101 / 0.00081 / 0.00088 | 82.34 | 1.012 | 1.26 / 1.05 / 1.06 | 1.81 / 1.63 / 1.55 | 6.6 / 7.6 / 5.5 |
| SMAP | R | 3 of 7 / 4 of 8 / 5 of 9 | patience / patience / patience | 0.00098 / 0.00080 / 0.00075 | 82.71 | 1.016 | 0.14 / 0.13 / 0.16 | 1.75 / 1.66 / 1.82 | 1.8 / 2.2 / 2.4 |
| SMAP | D | 3 of 7 / 4 of 8 / 5 of 9 | patience / patience / patience | 0.00095 / 0.00067 / 0.00081 | 81.38 | 1.000 | - | 1.87 / 1.62 / 1.87 | 1.8 / 2.2 / 2.4 |
| PSM | F | 88 of 92 / 74 of 78 / 82 of 86 | patience / patience / patience | 0.00333 / 0.00345 / 0.00337 | 31.78 | 1.036 | 9.70 / 9.90 / 9.78 | 1.35 / 1.32 / 1.34 | 11.9 / 12.0 / 12.6 |
| PSM | R | 73 of 77 / 45 of 49 / 65 of 69 | patience / patience / patience | 0.00350 / 0.00396 / 0.00344 | 31.75 | 1.035 | 0.90 / 0.77 / 1.18 | 1.35 / 1.22 / 1.33 | 7.9 / 5.0 / 6.9 |
| PSM | D | 71 of 75 / 93 of 97 / 52 of 56 | patience / patience / patience | 0.00350 / 0.00325 / 0.00376 | 30.67 | 1.000 | - | 1.33 / 1.32 / 1.31 | 6.5 / 6.4 / 4.3 |

Validation MSE, relative difference over the 12 pairs (report only): F-R +5.27 % (4 / 12 lower); F-D +8.55 % (4 / 12 lower)
Same order of the training windows in the three models at every common epoch: 12 of 12 dataset x seed cells.

