# Order / memory controls of the final forecasting recipe, ETTh1 / ETTm1 (pre-registered 2026-12-09)

Recipe: input 96, patch 8 / stride 4 (24 tokens), end-to-end, head wd 10 + head dropout 0.1. Pool sha dabcd397f; gate: G1 34 fields (mse 0.379023); G2 34 fields (mse 0.477835).

## Main comparisons (12 pairs = ETTh1 / ETTm1 x H96 / H720 x seeds 42 / 7 / 2026)

| id | A − B | R | A lower | clear difference | margin MSE / MAE (B − A) | energy A/B | adoption |
|---|---|---|---|---|---|---|---|
| O1 | F − S (order gain) | -0.37 % | 8/12 | no clear difference | +0.00189 / +0.00021 | 0.998 | **below** |
| O2 | F − M (memory gain) | +0.08 % | 6/12 | no clear difference | -0.00029 / -0.00097 | 1.004 | **below** |
| O3 | F − D (vs Spikformer(DE)) | -0.50 % | 9/12 | no clear difference | +0.00243 / +0.00036 | 0.999 | **below** |

- order gain shown: **no**; memory gain shown: **no**; Neocortex contribution shown (O3 pass and O1 or O2 pass): **no**

### per dataset (6 pairs, report)

| id | dataset | R | A lower | clear difference | margin MSE / MAE | energy A/B | adoption |
|---|---|---|---|---|---|---|---|
| O1 | ETTh1 | -1.56 % | 6/6 | better | +0.00719 / +0.00314 | 0.999 | **pass** |
| O1 | ETTm1 | +0.83 % | 2/6 | no clear difference | -0.00340 / -0.00271 | 0.997 | **below** |
| O2 | ETTh1 | -0.61 % | 4/6 | no clear difference | +0.00275 / +0.00017 | 1.005 | **below** |
| O2 | ETTm1 | +0.77 % | 2/6 | no clear difference | -0.00333 / -0.00211 | 1.003 | **below** |
| O3 | ETTh1 | -1.23 % | 6/6 | better | +0.00560 / +0.00242 | 1.003 | **pass** |
| O3 | ETTm1 | +0.23 % | 3/6 | no clear difference | -0.00073 / -0.00169 | 0.998 | **below** |

### cell means (MSE / MAE, mean of seeds 42 / 7 / 2026; seed MSEs in brackets)

| model | ETTh1 H96 | ETTh1 H720 | ETTm1 H96 | ETTm1 H720 | energy µJ (mean) | rho_neo (mean) |
|---|---|---|---|---|---|---|
| pop LIF (나), final recipe | 0.3792 / 0.3881 (0.3790 / 0.3800 / 0.3785) | 0.4630 / 0.4556 (0.4630 / 0.4660 / 0.4602) | 0.3168 / 0.3428 (0.3201 / 0.3145 / 0.3159) | 0.4623 / 0.4320 (0.4691 / 0.4586 / 0.4592) | 20.24 | 0.0532 |
| order-shuffled Neocortex | 0.3811 / 0.3895 (0.3795 / 0.3840 / 0.3798) | 0.4755 / 0.4605 (0.4785 / 0.4745 / 0.4735) | 0.3153 / 0.3415 (0.3117 / 0.3149 / 0.3194) | 0.4570 / 0.4278 (0.4636 / 0.4544 / 0.4530) | 20.29 | 0.0246 |
| memoryless Neocortex | 0.3799 / 0.3875 (0.3787 / 0.3792 / 0.3819) | 0.4678 / 0.4566 (0.4687 / 0.4690 / 0.4655) | 0.3161 / 0.3419 (0.3151 / 0.3164 / 0.3167) | 0.4564 / 0.4287 (0.4586 / 0.4569 / 0.4537) | 20.17 | 0.0005 |
| Spikformer(DE) | 0.3810 / 0.3883 (0.3835 / 0.3805 / 0.3790) | 0.4724 / 0.4603 (0.4778 / 0.4676 / 0.4718) | 0.3154 / 0.3414 (0.3152 / 0.3170 / 0.3140) | 0.4623 / 0.4300 (0.4713 / 0.4563 / 0.4593) | 20.26 | — |

## Report: the same comparisons in the 12-02 old configuration (flif-v1-ett-m1: patch 32, flat head, no head wd / dropout)

| id | A − B | R | A lower | clear difference | margin MSE / MAE | energy A/B | adoption |
|---|---|---|---|---|---|---|---|
| O1 | F − S (order gain) | -0.38 % | 9/12 | no clear difference | +0.00146 / +0.00115 | 1.001 | **pass** |
| O2 | F − M (memory gain) | +0.08 % | 6/12 | no clear difference | -0.00069 / +0.00023 | 1.007 | **below** |
| O3 | F − D (vs Spikformer(DE)) | +0.55 % | 6/12 | no clear difference | -0.00273 / -0.00052 | 1.040 | **below** |

## Report: test-time reliance (order_eval_ordctl.py, no training; r = changed / normal test MSE − 1)

| model | body r % (runs > 0) | order reading | memoff r % (runs > 0) | memory reading |
|---|---|---|---|---|
| pop LIF (나), final recipe | +6.18 (12/12) | relies | +7.66 (12/12) | relies |
| Spikformer(DE) | +0.00 (0/12) | — (check) | — | — |
| memoryless Neocortex | +0.00 (3/12) | — (check) | — | — |

## Report: frozen-state recall probe (probe_recall.py; accumulation aux as a readout)

| lag d | R2 input | R2 F | R2 Fmemoff | R2 M | K_mem | K_dyn |
|---|---|---|---|---|---|---|
| 0 | 0.9995 | 0.6163 | 0.9993 | 0.9982 | -0.3819 (report) | -0.3830 (report) |
| 1 | 0.7493 | 0.5921 | 0.7494 | 0.7491 | -0.1570 (report) | -0.1572 (report) |
| 2 | 0.3514 | 0.5493 | 0.3519 | 0.3525 | +0.1969 shown | +0.1974 shown |
| 3 | 0.1644 | 0.4970 | 0.1652 | 0.1663 | +0.3307 shown | +0.3318 shown |
| 4 | 0.1122 | 0.4288 | 0.1131 | 0.1143 | +0.3144 shown | +0.3157 shown |
| 6 | 0.1391 | 0.3753 | 0.1396 | 0.1401 | +0.2352 not shown | +0.2357 not shown |
| 8 | 0.1188 | 0.3473 | 0.1189 | 0.1195 | +0.2278 shown | +0.2283 shown |
| 12 | 0.1692 | 0.2988 | 0.1693 | 0.1718 | +0.1270 not shown | +0.1295 not shown |
| 16 | 0.1339 | 0.2966 | 0.1340 | 0.1352 | +0.1614 shown | +0.1626 shown |
| 20 | 0.0734 | 0.3363 | 0.0749 | 0.0753 | +0.2610 shown | +0.2614 shown |

memory horizon (lags >= 2): **4 tokens**
