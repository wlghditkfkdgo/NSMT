# AD DNN rows: our copy (from NSMT Table 9) vs the original papers

| model | dataset | our copy P / R / F1 | original P / R / F1 | source | equal | original SWaT P / R / F1 |
|---|---|---|---|---|---|---|
| ETSformer | MSL | 85.13 / 84.93 / 85.03 | 85.13 / 84.93 / 85.03 | TimesNet Table 15 | yes |  |
| ETSformer | SMAP | 92.25 / 55.75 / 69.50 | 92.25 / 55.75 / 69.50 | TimesNet Table 15 | yes |  |
| ETSformer | PSM | 90.02 / 80.36 / 84.91 | 99.31 / 85.28 / 91.76 | TimesNet Table 15 | **no** | 90.02 / 80.36 / 84.91 |
| PatchTST | MSL | 88.34 / 70.96 / 78.70 | 88.34 / 70.96 / 78.70 | One Fits All Table 27 | yes |  |
| PatchTST | SMAP | 90.64 / 55.46 / 68.82 | 90.64 / 55.46 / 68.82 | One Fits All Table 27 | yes |  |
| PatchTST | PSM | 91.10 / 80.94 / 85.72 | 98.84 / 93.47 / 96.08 | One Fits All Table 27 | **no** | 91.10 / 80.94 / 85.72 |
| Informer | MSL | 81.77 / 86.48 / 84.06 | 81.77 / 86.48 / 84.06 | TimesNet Table 15 | yes |  |
| Informer | SMAP | 90.11 / 57.13 / 69.92 | 90.11 / 57.13 / 69.92 | TimesNet Table 15 | yes |  |
| Informer | PSM | 64.27 / 96.33 / 77.10 | 64.27 / 96.33 / 77.10 | TimesNet Table 15 | yes | 70.29 / 96.75 / 81.43 |
| Autoformer | MSL | 77.27 / 80.92 / 79.05 | 77.27 / 80.92 / 79.05 | TimesNet Table 15 | yes |  |
| Autoformer | SMAP | 90.40 / 58.62 / 71.12 | 90.40 / 58.62 / 71.12 | TimesNet Table 15 | yes |  |
| Autoformer | PSM | 99.08 / 88.15 / 93.29 | 99.08 / 88.15 / 93.29 | TimesNet Table 15 | yes | 89.85 / 95.81 / 92.74 |
| FEDformer | MSL | 77.14 / 80.07 / 78.57 | 77.14 / 80.07 / 78.57 | TimesNet Table 15 | yes |  |
| FEDformer | SMAP | 90.47 / 58.10 / 70.76 | 90.47 / 58.10 / 70.76 | TimesNet Table 15 | yes |  |
| FEDformer | PSM | 97.31 / 97.16 / 97.23 | 97.31 / 97.16 / 97.23 | TimesNet Table 15 | yes | 90.17 / 96.42 / 93.19 |

Mismatches: 2 of 15 (model, dataset) cells: [('ETSformer', 'PSM'), ('PatchTST', 'PSM')]. Our copy equals NSMT Table 9 in all 15 cells (checked).

NSMT Table 9 vs the originals, PSM and SWaT columns:

| model | NSMT PSM | NSMT SWaT | original PSM | original SWaT |
|---|---|---|---|---|
| ETSformer | 90.02 / 80.36 / 84.91 | 99.31 / 85.28 / 91.76 | 99.31 / 85.28 / 91.76 | 90.02 / 80.36 / 84.91 |
| PatchTST | 91.10 / 80.94 / 85.72 | 98.84 / 93.47 / 96.08 | 98.84 / 93.47 / 96.08 | 91.10 / 80.94 / 85.72 |
| Informer | 64.27 / 96.33 / 77.10 | 64.27 / 96.33 / 77.10 | 64.27 / 96.33 / 77.10 | 70.29 / 96.75 / 81.43 |
| Autoformer | 99.08 / 88.15 / 93.29 | 99.08 / 88.15 / 93.29 | 99.08 / 88.15 / 93.29 | 89.85 / 95.81 / 92.74 |
| FEDformer | 97.31 / 97.16 / 97.23 | 97.31 / 97.16 / 97.23 | 97.31 / 97.16 / 97.23 | 90.17 / 96.42 / 93.19 |

## Our models (11-19 / 11-28 runs, 3-seed means, point-adjusted F1 %) vs the DNN rows

| row | MSL | SMAP | PSM | mean of 3 |
|---|--:|--:|--:|--:|
| G5 (MSL / SMAP OR, PSM IAND) | 41.29 | 68.35 | 92.63 | 67.42 |
| IAND-all | 45.57 | 67.76 | 92.63 | 68.65 |
| ETSformer (original) | 85.03 | 69.50 | 91.76 | 82.10 |
| PatchTST (original) | 78.70 | 68.82 | 96.08 | 81.20 |
| Informer (original) | 84.06 | 69.92 | 77.10 | 77.03 |
| Autoformer (original) | 79.05 | 71.12 | 93.29 | 81.15 |
| FEDformer (original) | 78.57 | 70.76 | 97.23 | 82.19 |
| ETSformer (NSMT copy) | 85.03 | 69.50 | 84.91 | 79.81 |
| PatchTST (NSMT copy) | 78.70 | 68.82 | 85.72 | 77.75 |
| Informer (NSMT copy) | 84.06 | 69.92 | 77.10 | 77.03 |
| Autoformer (NSMT copy) | 79.05 | 71.12 | 93.29 | 81.15 |
| FEDformer (NSMT copy) | 78.57 | 70.76 | 97.23 | 82.19 |

## Differences (ours - DNN, F1 %p; positive = ours higher), original rows

| ours | DNN | MSL | SMAP | PSM | mean of 3 |
|---|---|--:|--:|--:|--:|
| G5 (MSL / SMAP OR, PSM IAND) | ETSformer | -43.74 | -1.15 | +0.87 | -14.68 |
| G5 (MSL / SMAP OR, PSM IAND) | PatchTST | -37.41 | -0.47 | -3.45 | -13.78 |
| G5 (MSL / SMAP OR, PSM IAND) | Informer | -42.77 | -1.57 | +15.53 | -9.61 |
| G5 (MSL / SMAP OR, PSM IAND) | Autoformer | -37.76 | -2.77 | -0.66 | -13.73 |
| G5 (MSL / SMAP OR, PSM IAND) | FEDformer | -37.28 | -2.41 | -4.60 | -14.77 |
| IAND-all | ETSformer | -39.46 | -1.74 | +0.87 | -13.44 |
| IAND-all | PatchTST | -33.13 | -1.06 | -3.45 | -12.55 |
| IAND-all | Informer | -38.49 | -2.16 | +15.53 | -8.37 |
| IAND-all | Autoformer | -33.48 | -3.36 | -0.66 | -12.50 |
| IAND-all | FEDformer | -33.00 | -3.00 | -4.60 | -13.53 |

Rows beaten on the mean F1 of the three datasets: G5 (MSL / SMAP OR, PSM IAND) 0 of 5, IAND-all 0 of 5

