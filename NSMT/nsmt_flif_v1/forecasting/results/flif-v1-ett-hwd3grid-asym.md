# pop LIF (나) with the wd3 head refit vs Spikformer(DE) with its trained head (no refit) -- post hoc, report only

Source: flif-v1-ett-hwd3grid run JSONs (code sha 0ecbc31ea); ETTh2 / ETTm2 x H96 / H720 x seeds 42 / 7 / 2026; 4-cell means.
Only pop LIF (나) gets the refit; this asymmetric treatment is what was asked, not a fair comparison.

## A. same combination

| comparison A - B | A MSE / MAE | B MSE / MAE | R | A lower / higher | verdict | margin MSE / MAE (+ = A better) | energy A / B | bar |
|---|---|---|---|---|---|---|---|---|
| P32/S16: pop wd3 - SF(DE) trained | 0.31965 / 0.35235 | 0.31974 / 0.35301 | -0.09 % | 7 / 5 | no clear difference | +0.0001 / +0.0007 | 1.04x | below |
| P8/S4: pop wd3 - SF(DE) trained | 0.32034 / 0.35320 | 0.32418 / 0.35639 | -1.16 % | 12 / 0 | better | +0.0038 / +0.0032 | 1.00x | pass |
| 11-29 choices (ETTh2 P12/S12, ETTm2 P32/S8): pop wd3 - SF(DE) trained | 0.31898 / 0.35268 | 0.32044 / 0.35367 | -0.50 % | 12 / 0 | no clear difference | +0.0015 / +0.0010 | 1.03x | below |

for reference, both trained heads (no refit) and both wd3:

| comparison A - B | A MSE / MAE | B MSE / MAE | R | A lower / higher | verdict | margin MSE / MAE (+ = A better) | energy A / B | bar |
|---|---|---|---|---|---|---|---|---|
| P32/S16: pop trained - SF(DE) trained | 0.32038 / 0.35311 | 0.31974 / 0.35301 | +0.20 % | 5 / 7 | no clear difference | -0.0006 / -0.0001 | 1.04x | below |
| P32/S16: pop wd3 - SF(DE) wd3 | 0.31965 / 0.35235 | 0.31847 / 0.35201 | +0.35 % | 3 / 9 | no clear difference | -0.0012 / -0.0003 | 1.04x | below |
| P8/S4: pop trained - SF(DE) trained | 0.32301 / 0.35520 | 0.32418 / 0.35639 | -0.27 % | 8 / 4 | no clear difference | +0.0012 / +0.0012 | 1.00x | pass |
| 11-29 choices: pop trained - SF(DE) trained | 0.32098 / 0.35387 | 0.32044 / 0.35367 | +0.10 % | 5 / 7 | no clear difference | -0.0005 / -0.0002 | 1.03x | below |

## B. every pop combination (wd3) - Spikformer(DE) P32/S16 trained head

(the combination column for pop; Spikformer(DE) is always P32/S16 trained, 0.31974 / 0.35301, 7.68 uJ)

| comparison A - B | A MSE / MAE | B MSE / MAE | R | A lower / higher | verdict | margin MSE / MAE (+ = A better) | energy A / B | bar |
|---|---|---|---|---|---|---|---|---|
| pop P4/S2 wd3 | 0.32195 / 0.35515 | 0.31974 / 0.35301 | +0.64 % | 1 / 11 | no clear difference | -0.0022 / -0.0021 | 6.48x | below |
| pop P8/S2 wd3 | 0.32039 / 0.35356 | 0.31974 / 0.35301 | +0.14 % | 5 / 7 | no clear difference | -0.0007 / -0.0006 | 6.46x | below |
| pop P8/S4 wd3 | 0.32034 / 0.35320 | 0.31974 / 0.35301 | +0.07 % | 6 / 6 | no clear difference | -0.0006 / -0.0002 | 3.37x | below |
| pop P8/S8 wd3 | 0.31971 / 0.35277 | 0.31974 / 0.35301 | -0.10 % | 5 / 7 | no clear difference | +0.0000 / +0.0002 | 1.84x | below |
| pop P12/S3 wd3 | 0.32098 / 0.35365 | 0.31974 / 0.35301 | +0.26 % | 5 / 7 | no clear difference | -0.0012 / -0.0006 | 4.37x | below |
| pop P12/S6 wd3 | 0.31875 / 0.35198 | 0.31974 / 0.35301 | -0.37 % | 8 / 4 | no clear difference | +0.0010 / +0.0010 | 2.34x | below |
| pop P12/S12 wd3 | 0.31930 / 0.35268 | 0.31974 / 0.35301 | -0.18 % | 8 / 4 | no clear difference | +0.0004 / +0.0003 | 1.32x | below |
| pop P16/S4 wd3 | 0.31971 / 0.35276 | 0.31974 / 0.35301 | -0.12 % | 6 / 6 | no clear difference | +0.0000 / +0.0002 | 3.32x | below |
| pop P16/S8 wd3 | 0.31860 / 0.35192 | 0.31974 / 0.35301 | -0.41 % | 11 / 1 | no clear difference | +0.0011 / +0.0011 | 1.82x | below |
| pop P16/S16 wd3 | 0.31828 / 0.35219 | 0.31974 / 0.35301 | -0.48 % | 11 / 1 | no clear difference | +0.0015 / +0.0008 | 1.06x | below |
| pop P24/S6 wd3 | 0.31973 / 0.35259 | 0.31974 / 0.35301 | -0.05 % | 7 / 5 | no clear difference | +0.0000 / +0.0004 | 2.27x | below |
| pop P24/S12 wd3 | 0.31862 / 0.35198 | 0.31974 / 0.35301 | -0.36 % | 9 / 3 | no clear difference | +0.0011 / +0.0010 | 1.30x | pass |
| pop P24/S24 wd3 | 0.31936 / 0.35239 | 0.31974 / 0.35301 | -0.11 % | 7 / 5 | no clear difference | +0.0004 / +0.0006 | 0.81x | below |
| pop P32/S8 wd3 | 0.31963 / 0.35268 | 0.31974 / 0.35301 | -0.09 % | 7 / 5 | no clear difference | +0.0001 / +0.0003 | 1.73x | below |
| pop P32/S16 wd3 | 0.31965 / 0.35235 | 0.31974 / 0.35301 | -0.09 % | 7 / 5 | no clear difference | +0.0001 / +0.0007 | 1.04x | below |
| pop P32/S32 wd3 | 0.31870 / 0.35209 | 0.31974 / 0.35301 | -0.38 % | 9 / 3 | no clear difference | +0.0010 / +0.0009 | 0.69x | below |
| pop P48/S12 wd3 | 0.32030 / 0.35275 | 0.31974 / 0.35301 | +0.12 % | 5 / 7 | no clear difference | -0.0006 / +0.0003 | 1.17x | below |
| pop P48/S24 wd3 | 0.31913 / 0.35188 | 0.31974 / 0.35301 | -0.22 % | 10 / 2 | no clear difference | +0.0006 / +0.0011 | 0.78x | below |
| pop P48/S48 wd3 | 0.32003 / 0.35270 | 0.31974 / 0.35301 | +0.09 % | 7 / 5 | no clear difference | -0.0003 / +0.0003 | 0.59x | below |

## C. per cell, P32/S16 (mean of 3 seeds; MSE / MAE)

| row | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | 4-cell mean |
|---|---|---|---|---|---|
| pop LIF (나) wd3 | 0.2883 / 0.3323 | 0.4165 / 0.4325 | 0.1745 / 0.2521 | 0.3994 / 0.3925 | 0.31965 / 0.35235 |
| pop LIF (나) trained | 0.2887 / 0.3331 | 0.4167 / 0.4330 | 0.1756 / 0.2526 | 0.4005 / 0.3937 | 0.32038 / 0.35311 |
| Spikformer(DE) trained | 0.2880 / 0.3326 | 0.4150 / 0.4325 | 0.1753 / 0.2532 | 0.4006 / 0.3937 | 0.31974 / 0.35301 |
| Spikformer(DE) wd3 | 0.2856 / 0.3311 | 0.4143 / 0.4315 | 0.1746 / 0.2527 | 0.3993 / 0.3927 | 0.31847 / 0.35201 |
| SpikF (paper) | 0.2900 / 0.3360 | 0.4160 / 0.4360 | 0.1750 / 0.2510 | 0.4050 / 0.3970 | 0.32150 / 0.35500 |
