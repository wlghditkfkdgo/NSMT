# NSMT public-script patch setting (P8/S4) on ETTh2 / ETTm2 x H96 / H720 -- post hoc, report only

hwd3grid code sha 0ecbc31ea; flif-v1-ett-rd runs at ebcf18399, flif-v1-ett-r1 Spikformer(DE) at 546d16ba5. "(na)" = (나).
check pop P8/S4 grid head vs raw max diff 4.92587101219577e-07
check SF P8/S4 grid head vs raw max diff 4.830136123290529e-07

## per cell (mean of seeds 42 / 7 / 2026; MSE / MAE), 4-cell mean, syn energy (syops)

| model | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | mean MSE / MAE | energy uJ | vs SpikF paper MSE / MAE |
|---|---|---|---|---|---|---|---|
| LIF P8/S4 | 0.2919 / 0.3362 | 0.4227 / 0.4384 | 0.1781 / 0.2539 | 0.4054 / 0.3966 | 0.32454 / 0.35627 | 25.96 | -0.0030 / -0.0013 |
| f-LIF P8/S4 | 0.2974 / 0.3394 | 0.4261 / 0.4391 | 0.1772 / 0.2541 | 0.4049 / 0.3963 | 0.32638 / 0.35722 | 25.96 | -0.0049 / -0.0022 |
| pop LIF (na) P8/S4 | 0.2912 / 0.3352 | 0.4208 / 0.4371 | 0.1763 / 0.2530 | 0.4037 / 0.3954 | 0.32301 / 0.35520 | 25.90 | -0.0015 / -0.0002 |
| pop LIF (na) P8/S4 wd3 | 0.2862 / 0.3312 | 0.4178 / 0.4347 | 0.1749 / 0.2523 | 0.4024 / 0.3946 | 0.32034 / 0.35320 | 25.90 | +0.0012 / +0.0018 |
| SF(DE) P8/S4 | 0.2903 / 0.3355 | 0.4249 / 0.4403 | 0.1767 / 0.2534 | 0.4048 / 0.3963 | 0.32418 / 0.35639 | 25.82 | -0.0027 / -0.0014 |
| SF(DE) P8/S4 wd3 | 0.2871 / 0.3321 | 0.4182 / 0.4344 | 0.1753 / 0.2526 | 0.4031 / 0.3945 | 0.32092 / 0.35340 | 25.82 | +0.0006 / +0.0016 |
| pop LIF (na) P32/S16 | 0.2887 / 0.3331 | 0.4167 / 0.4330 | 0.1756 / 0.2526 | 0.4005 / 0.3937 | 0.32038 / 0.35311 | 7.98 | +0.0011 / +0.0019 |
| pop LIF (na) P32/S16 wd3 | 0.2883 / 0.3323 | 0.4165 / 0.4325 | 0.1745 / 0.2521 | 0.3994 / 0.3925 | 0.31965 / 0.35235 | 7.98 | +0.0018 / +0.0026 |
| SF(DE) P32/S16 | 0.2880 / 0.3326 | 0.4150 / 0.4325 | 0.1753 / 0.2532 | 0.4006 / 0.3937 | 0.31974 / 0.35301 | 7.68 | +0.0018 / +0.0020 |
| SpikF paper | 0.290 / 0.336 | 0.416 / 0.436 | 0.175 / 0.251 | 0.405 / 0.397 | 0.3215 / 0.3550 | | |

## comparisons (report only)

| A - B | R | A lower / higher | verdict | margin MSE / MAE | energy A/B | bar |
|---|---|---|---|---|---|---|
| pop LIF (na) P8/S4 - SF(DE) P8/S4 | -0.274 % | 8 / 4 | no clear difference | +0.00117 / +0.00119 | 1.00x | pass |
| LIF P8/S4 - SF(DE) P8/S4 | +0.264 % | 3 / 9 | no clear difference | -0.00036 / +0.00012 | 1.01x | below |
| f-LIF P8/S4 - SF(DE) P8/S4 | +0.770 % | 5 / 7 | no clear difference | -0.00220 / -0.00083 | 1.01x | below |
| pop LIF (na) P8/S4 - LIF P8/S4 | -0.529 % | 9 / 3 | no clear difference | +0.00153 / +0.00107 | 1.00x | pass |
| pop LIF (na) P8/S4 - f-LIF P8/S4 | -0.996 % | 11 / 1 | no clear difference | +0.00337 / +0.00202 | 1.00x | pass |
| pop LIF (na) P8/S4 - pop LIF (na) P32/S16 | +0.767 % | 0 / 12 | no clear difference | -0.00263 / -0.00209 | 3.25x | below |
| SF(DE) P8/S4 - SF(DE) P32/S16 | +1.254 % | 0 / 12 | worse | -0.00444 / -0.00338 | 3.36x | below |
| pop LIF (na) P8/S4 - SF(DE) P32/S16 | +0.966 % | 0 / 12 | no clear difference | -0.00328 / -0.00219 | 3.37x | below |
| pop LIF (na) P8/S4 wd3 - SF(DE) P8/S4 wd3 | -0.194 % | 8 / 4 | no clear difference | +0.00058 / +0.00021 | 1.00x | below |
