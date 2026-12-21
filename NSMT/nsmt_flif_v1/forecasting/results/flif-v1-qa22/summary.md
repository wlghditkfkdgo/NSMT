# qa22 / E24 multi-timescale query screen -- judge output, sha 4c72bdf0a

Accuracy readings are validation only (MIT-BIH val_f1, ETT val_loss_best); the energy condition uses the registered syops estimate total_fft_uJ, measured on the test inputs (ETT: the best-validation checkpoint). The gates compare every RESULT field (test columns included) by string; this summary prints no test column. Arithmetic: exact rationals of the printed 6-decimal strings.

## Checks

- G1 MIT-BIH F VAL=1 seed 42: PASS (41 fields equal; time_s / sha / dir free)
- G2 ETTh1 H96 F seed 42 rule (b): PASS (39 fields equal; time_s / sha / dir free)
- logargs: 43 runs equal to their twin runs but paths / date and the varied option
- run files: 55 rows (new + 12 stored qa21 F) match their own csv / epoch files and the registered field list

## Verdicts

bar = the accuracy bar; energy ok / over / withheld = E <= 1.5 in the whole rounding box / > 1.5 in the whole box / across 1.5; screen bar = met only if both hold.

| variant | MIT-BIH bias off | MIT-BIH bias on | ETT (12 pairs) | screen |
|---|---|---|---|---|
| MQ-m | no clear difference; mean +0.324 %p; seeds +1.099 / -0.107 / -0.019; bar not met; energy 0.993x (ok); screen bar not | no clear difference; mean +0.063 %p; seeds +0.221 / -0.554 / +0.521; bar not met; energy 1.002x (ok); screen bar not | no clear difference; R -0.10 %; lower in 7 / 12; bar not met; energy 1.001x (ok); screen bar not | stop (no bar met (with energy <= 1.5)) |
| MQ-s | no clear difference; mean +0.382 %p; seeds +0.845 / +0.545 / -0.242; bar met; energy 0.999x (ok); screen bar met | no clear difference; mean -0.050 %p; seeds -0.803 / +0.073 / +0.578; bar not met; energy 1.003x (ok); screen bar not | no clear difference; R -0.06 %; lower in 6 / 12; bar not met; energy 1.000x (ok); screen bar not | pass (bar met with energy <= 1.5: mit pe0) |

## ETT per dataset / horizon (report only, no verdict): mean r over 3 seeds, pairs lower

| variant | ETTh1 H96 | ETTh1 H720 | ETTm1 H96 | ETTm1 H720 |
|---|---|---|---|---|
| MQ-m | +0.02 %, 1 / 3 | +0.07 %, 1 / 3 | -0.30 %, 2 / 3 | -0.19 %, 3 / 3 |
| MQ-s | +0.32 %, 1 / 3 | +0.05 %, 1 / 3 | -0.48 %, 2 / 3 | -0.12 %, 2 / 3 |

## MIT-BIH validation macro-F1 (last epoch), seeds 42 / 7 / 2026

| bias | F | MQ-m | MQ-s |
|---|---|---|---|
| off | 0.912215 / 0.916922 / 0.913096 | 0.923202 / 0.915855 / 0.912907 | 0.920663 / 0.922369 / 0.910675 |
| on | 0.921210 / 0.921957 / 0.910008 | 0.923420 / 0.916415 / 0.915221 | 0.913184 / 0.922688 / 0.915790 |

## ETT best validation L1, seeds 42 / 7 / 2026 (F = stored qa21 rows)

| cell | F | MQ-m | MQ-s |
|---|---|---|---|
| ETTh1 H96 | 0.547088 / 0.549440 / 0.551223 | 0.550036 / 0.550041 / 0.548059 | 0.551429 / 0.551713 / 0.549926 |
| ETTh1 H720 | 0.849051 / 0.848165 / 0.851201 | 0.850491 / 0.849033 / 0.850554 | 0.848329 / 0.849785 / 0.851638 |
| ETTm1 H96 | 0.403516 / 0.402996 / 0.399902 | 0.401607 / 0.399794 / 0.401352 | 0.400780 / 0.398850 / 0.401000 |
| ETTm1 H720 | 0.648942 / 0.647051 / 0.648047 | 0.646915 / 0.647032 / 0.646314 | 0.647565 / 0.648646 / 0.645477 |

## Report only (no verdict): best epoch : best val : epochs run (ETT), rho_neo, time_s

- ETTh1 H96 F: 12:0.547088:16 rho_neo 0.017952 3503 s; 4:0.549440:8 rho_neo 0.040221 1448 s; 7:0.551223:11 rho_neo 0.021086 1893 s
- ETTh1 H96 MQ-m: 8:0.550036:12 rho_neo 0.025854 801 s; 4:0.550041:8 rho_neo 0.019377 1097 s; 7:0.548059:11 rho_neo 0.036713 982 s
- ETTh1 H96 MQ-s: 4:0.551429:8 rho_neo 0.022609 564 s; 4:0.551713:8 rho_neo 0.029520 690 s; 8:0.549926:12 rho_neo 0.041879 887 s
- ETTh1 H720 F: 6:0.849051:10 rho_neo 0.026921 1811 s; 7:0.848165:11 rho_neo 0.027552 2218 s; 5:0.851201:9 rho_neo 0.016548 1735 s
- ETTh1 H720 MQ-m: 3:0.850491:7 rho_neo 0.014598 1584 s; 7:0.849033:11 rho_neo 0.029688 2364 s; 4:0.850554:8 rho_neo 0.022997 1797 s
- ETTh1 H720 MQ-s: 6:0.848329:10 rho_neo 0.026048 2197 s; 7:0.849785:11 rho_neo 0.029956 1045 s; 2:0.851638:6 rho_neo 0.015461 1430 s
- ETTm1 H96 F: 0:0.403516:4 rho_neo 0.054757 3493 s; 1:0.402996:5 rho_neo 0.080628 4110 s; 2:0.399902:6 rho_neo 0.084549 6143 s
- ETTm1 H96 MQ-m: 0:0.401607:4 rho_neo 0.054222 1830 s; 8:0.399794:12 rho_neo 0.086901 6037 s; 0:0.401352:4 rho_neo 0.067787 1227 s
- ETTm1 H96 MQ-s: 0:0.400780:4 rho_neo 0.067243 1233 s; 4:0.398850:8 rho_neo 0.077244 2806 s; 2:0.401000:6 rho_neo 0.073536 1611 s
- ETTm1 H720 F: 5:0.648942:9 rho_neo 0.062257 7959 s; 4:0.647051:8 rho_neo 0.071887 7204 s; 4:0.648047:8 rho_neo 0.064711 6768 s
- ETTm1 H720 MQ-m: 7:0.646915:11 rho_neo 0.050060 5741 s; 4:0.647032:8 rho_neo 0.053004 4195 s; 3:0.646314:7 rho_neo 0.063750 5534 s
- ETTm1 H720 MQ-s: 7:0.647565:11 rho_neo 0.070516 5135 s; 2:0.648646:6 rho_neo 0.052098 3240 s; 3:0.645477:7 rho_neo 0.058136 5536 s
- MIT-BIH pe0 F: rho_neo 0.075623 firing 0.4990 3350 s; rho_neo 0.079740 firing 0.4986 2327 s; rho_neo 0.065418 firing 0.4979 1818 s
- MIT-BIH pe0 MQ-m: rho_neo 0.056197 firing 0.4982 3924 s; rho_neo 0.069494 firing 0.4988 3868 s; rho_neo 0.060561 firing 0.4976 1946 s
- MIT-BIH pe0 MQ-s: rho_neo 0.070828 firing 0.4970 1977 s; rho_neo 0.061416 firing 0.4998 1975 s; rho_neo 0.057902 firing 0.4993 2480 s
- MIT-BIH pe1 F: rho_neo 0.059747 firing 0.4993 1935 s; rho_neo 0.052156 firing 0.4990 2498 s; rho_neo 0.067863 firing 0.4986 1935 s
- MIT-BIH pe1 MQ-m: rho_neo 0.048902 firing 0.4998 1602 s; rho_neo 0.050532 firing 0.4988 1602 s; rho_neo 0.040387 firing 0.4998 1824 s
- MIT-BIH pe1 MQ-s: rho_neo 0.043961 firing 0.4976 2331 s; rho_neo 0.046556 firing 0.4977 2815 s; rho_neo 0.048166 firing 0.5000 2719 s
