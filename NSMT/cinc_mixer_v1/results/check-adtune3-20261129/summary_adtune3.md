# AD tuning of the LIF SpkMixer (flif-v1-ad-tune3, window normalisation fixed): final report (test AUC-PR selected per dataset: optimistic)

Rules: summarize_adtune3.py and adtune.py docstrings.

## Selected path (per dataset)

| stage | MSL | SMAP | PSM |
|---|---|---|---|
| norm (fixed by the user decision 11-29, not tuned) | ('window',) | ('window',) | ('window',) |
| epochs (ep) | (1,) | (1,) | (3,) |
| width (emb) | (64,) | (64,) | (64,) |
| depth (bl, ml) | (1, 2) | (1, 1) | (2, 1) |
| patch (pt, mlp) | (4, '1') | (8, '1') | (20, '1') |
| lr (lr) | ('0.001',) | ('0.002',) | ('0.004',) |
| res (res) | ('or',) | ('or',) | ('or',) |

Final tags: MSL `spkmx_lif_muxlin_or_lr0.001_L2_p4_ep1`; SMAP `spkmx_lif_muxlin_or_lr0.002_L1_ep1`; PSM `spkmx_lif_muxlin_or_lr0.004_L1_b2_p20_ep3`

## point-adjusted P / R / F1 (TSLib / TimesNet convention)

| row | MSL | SMAP | PSM | avg F1 |
|---|---|---|---|--:|
| SpkMixer tuned (test-selected) | 86.06 / 66.08 / **74.75** | 89.54 / 53.72 / **67.15** | 98.34 / 93.00 / **95.59** | 79.16 |
| SpkMixer start (11-19 G5) | 70.72 / 29.15 / **41.29** | 89.72 / 55.19 / **68.35** | 98.01 / 87.82 / **92.63** | 67.42 |
| SF-de (11-18, lr only) | 73.55 / 33.41 / **45.92** | 89.62 / 55.05 / **68.21** | 97.96 / 87.29 / **92.31** | 68.81 |
| ETSformer (TimesNet Table 15) | 85.13 / 84.93 / 85.03 | 92.25 / 55.75 / 69.50 | 99.31 / 85.28 / 91.76 | 82.10 |
| PatchTST (One Fits All Table 27) | 88.34 / 70.96 / 78.70 | 90.64 / 55.46 / 68.82 | 98.84 / 93.47 / 96.08 | 81.20 |
| Informer (TimesNet Table 15) | 81.77 / 86.48 / 84.06 | 90.11 / 57.13 / 69.92 | 64.27 / 96.33 / 77.10 | 77.03 |
| Autoformer (TimesNet Table 15) | 77.27 / 80.92 / 79.05 | 90.40 / 58.62 / 71.12 | 99.08 / 88.15 / 93.29 | 81.15 |
| FEDformer (TimesNet Table 15) | 77.14 / 80.07 / 78.57 | 90.47 / 58.10 / 70.76 | 97.31 / 97.16 / 97.23 | 82.19 |
| NSMT (paper) (NSMT Table 9) | 88.24 / 67.54 / 76.51 | 91.61 / 64.57 / 75.75 | 98.54 / 92.56 / 95.46 | 82.57 |
| training-free random (11-03) | — / — / 84.60 | — / — / 93.75 | — / — / 95.89 | 91.41 |
| training-free window-mean distance (11-03) | — / — / 81.79 | — / — / 67.39 | — / — / 92.42 | 80.53 |
| training-free train-deviation distance (11-03) | — / — / 82.06 | — / — / 67.07 | — / — / 88.32 | 79.15 |

## raw P / R / F1

| row | MSL | SMAP | PSM | avg F1 |
|---|---|---|---|--:|
| SpkMixer tuned (test-selected) | 28.63 / 4.29 / **7.47** | 18.79 / 1.45 / **2.70** | 64.44 / 2.84 / **5.45** | 5.20 |
| SpkMixer start (11-19 G5) | 26.83 / 4.43 / **7.60** | 19.92 / 1.57 / **2.92** | 60.20 / 2.70 / **5.17** | 5.23 |
| SF-de (11-18, lr only) | 27.22 / 4.47 / **7.68** | 17.84 / 1.39 / **2.57** | 60.75 / 2.81 / **5.38** | 5.21 |
| training-free random (11-03) | — / — / 1.82 | — / — / 1.86 | — / — / 1.93 | 1.87 |
| training-free window-mean distance (11-03) | — / — / 4.47 | — / — / 1.18 | — / — / 4.19 | 3.28 |
| training-free train-deviation distance (11-03) | — / — / 6.43 | — / — / 1.23 | — / — / 3.30 | 3.65 |

## AUC-PR / AUC-ROC / energy (seed means)

| row | MSL AUC-PR / AUC-ROC / µJ / epochs run | SMAP AUC-PR / AUC-ROC / µJ / epochs run | PSM AUC-PR / AUC-ROC / µJ / epochs run |
|---|---|---|---|
| SpkMixer tuned (test-selected) | 16.04 / 65.42 / 16.06 / 1.0 | 12.21 / 46.77 / 6.79 / 1.0 | 39.61 / 60.15 / 7.13 / 3.0 |
| SpkMixer start (11-19 G5) | 14.53 / 60.86 / 15.15 / 10.0 | 11.82 / 44.75 / 7.13 / 10.0 | 39.14 / 59.86 / 7.55 / 7.3 |
| SF-de (11-18, lr only) | 14.21 / 59.36 / 15.36 / 10.0 | 11.57 / 44.29 / 7.18 / 10.0 | 39.15 / 59.82 / 7.48 / 10.0 |
| training-free random (11-03) | 10.53 / — / 0 / — | 12.79 / — / 0 / — | 27.75 / — / 0 / — |
| training-free window-mean distance (11-03) | 14.96 / — / 0 / — | 10.84 / — / 0 / — | 38.12 / — / 0 / — |
| training-free train-deviation distance (11-03) | 14.02 / — / 0 / — | 10.56 / — / 0 / — | 47.26 / — / 0 / — |

## Comparisons (AD rule form)

| metric | A vs B | R % | per-dataset r % | pairs higher | verdict | mean Δ | energy A/B |
|---|---|--:|---|--:|---|--:|--:|
| aucpr | SpkMixer tuned (test-selected) vs SpkMixer start (11-19 G5) | +4.98 | +10.43 / +3.30 / +1.20 | 9/9 | A better | +0.0079 | 0.985 |
| aucpr | SpkMixer tuned (test-selected) vs SF-de (11-18, lr only) | +6.53 | +12.91 / +5.50 / +1.18 | 9/9 | A better | +0.0098 | 0.981 |
| pa_f1 | SpkMixer tuned (test-selected) vs SpkMixer start (11-19 G5) | +27.51 | +81.07 / -1.75 / +3.19 | 6/9 | A better | +0.1174 | 0.985 |
| pa_f1 | SpkMixer tuned (test-selected) vs SF-de (11-18, lr only) | +21.85 | +63.53 / -1.55 / +3.57 | 7/9 | A better | +0.1035 | 0.981 |
| raw_f1 | SpkMixer tuned (test-selected) vs SpkMixer start (11-19 G5) | -1.23 | -1.76 / -7.30 / +5.38 | 5/9 | no clear difference | -0.0003 | 0.985 |
| raw_f1 | SpkMixer tuned (test-selected) vs SF-de (11-18, lr only) | +1.12 | -2.81 / +4.83 / +1.36 | 6/9 | no clear difference | -0.0001 | 0.981 |
