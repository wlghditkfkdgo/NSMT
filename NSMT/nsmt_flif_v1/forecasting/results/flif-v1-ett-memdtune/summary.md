# ETT tuning of pop LIF (나): pre-registered reading

Pre-registered: docs/MODI_PROJECT_LOG.md 2026-11-29. Code versions: tuning ['8f5e555be'], reference {'flif-v1-ett-rd': ['ebcf18399'], 'flif-v1-ett-r1': ['546d16ba5']}. Selection on validation only (select_memdtune.py); test read here.

## Decision (user rule 11-29)

- tuned pop LIF (나), 4-cell mean: MSE 0.32038, MAE 0.35311
- SpikF paper 0.3215 / 0.3550 -> threshold 0.3210 / 0.3545
- **passed -> base model = tuned pop LIF (나)**

## Chosen settings (validation; score = mean relative change of the best validation L1 vs the current setting)

| dataset | chosen | lr | emb | patch | Neocortex layers | score % |
|---|---|---|---|---|---|---|
| ETTm2 | patch 32 | 0.0005 | 64 | 32 | 2 | -0.572 |
| ETTh2 | patch 32 | 0.0005 | 64 | 32 | 1 | -0.275 |

| dataset | config | val score % | test MSE change % (post hoc) | energy µJ |
|---|---|---|---|---|
| ETTm2 | current | +0.000 | +0.000 | 26.23 |
| ETTm2 | lr 0.00025 | +0.024 | +0.198 | 26.27 |
| ETTm2 | lr 0.001 | +0.056 | +0.072 | 26.19 |
| ETTm2 | emb 32 | -0.116 | -0.234 | 12.91 |
| ETTm2 | emb 128 | +0.308 | +0.515 | 54.04 |
| ETTm2 | patch 4 | +0.296 | +1.000 | 50.42 |
| ETTm2 | patch 16 | -0.446 | -0.514 | 14.12 |
| ETTm2 | tl 1 | -0.073 | -0.045 | 26.14 |
| ETTm2 | tl 3 | -0.011 | +0.192 | 26.39 |
| ETTm2 | patch 32 | -0.572 | -0.599 | 8.06 |
| ETTm2 | emb 32, patch 32, tl 1 | -0.445 | -0.363 | 3.95 |
| ETTm2 | Spearman (val, test) | +0.95 over 11 configs | | |
| ETTh2 | current | +0.000 | +0.000 | 25.57 |
| ETTh2 | lr 0.00025 | +0.119 | -0.552 | 25.56 |
| ETTh2 | lr 0.001 | +0.110 | -0.035 | 25.54 |
| ETTh2 | emb 32 | -0.141 | -0.439 | 12.63 |
| ETTh2 | emb 128 | +0.422 | +1.258 | 52.11 |
| ETTh2 | patch 4 | +0.502 | +1.113 | 49.12 |
| ETTh2 | patch 16 | -0.213 | -0.833 | 13.80 |
| ETTh2 | tl 2 | -0.029 | +0.492 | 25.67 |
| ETTh2 | tl 3 | +0.098 | +0.355 | 25.81 |
| ETTh2 | patch 32 | -0.275 | -0.920 | 7.91 |
| ETTh2 | emb 32, patch 32, tl 2 | +0.063 | -0.988 | 3.92 |
| ETTh2 | Spearman (val, test) | +0.58 over 11 configs | | |

## Per cell (test MSE / MAE, mean of 3 seeds)

| model | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | 4-cell | energy µJ |
|---|---|---|---|---|---|---|
| tuned pop LIF (나) | 0.2887 / 0.3331 | 0.4167 / 0.4330 | 0.1756 / 0.2526 | 0.4005 / 0.3937 | 0.3204 / 0.3531 | 7.98 |
| pop LIF (나), current | 0.2912 / 0.3352 | 0.4208 / 0.4371 | 0.1763 / 0.2530 | 0.4037 / 0.3954 | 0.3230 / 0.3552 | 25.90 |
| pop LIF (나)+aux | 0.2881 / 0.3341 | 0.4216 / 0.4372 | 0.1767 / 0.2533 | 0.4022 / 0.3951 | 0.3222 / 0.3549 | 25.95 |
| Spikformer(DE) | 0.2903 / 0.3355 | 0.4249 / 0.4403 | 0.1767 / 0.2534 | 0.4048 / 0.3963 | 0.3242 / 0.3564 | 25.82 |
| SpikF (paper) | 0.2900 / 0.3360 | 0.4160 / 0.4360 | 0.1750 / 0.2510 | 0.4050 / 0.3970 | 0.3215 / 0.3550 | — |
| SpikF rerun | 0.2905 / 0.3355 | 0.4183 / 0.4358 | 0.1749 / 0.2524 | 0.4053 / 0.3965 | 0.3222 / 0.3551 | 934.59 |
| SpikF-LIF rerun | 0.2861 / 0.3311 | 0.4177 / 0.4360 | 0.1728 / 0.2507 | 0.4030 / 0.3956 | 0.3199 / 0.3533 | 785.46 |

## Also reported

| comparison | statistic | lower pairs | verdict | margin MSE / MAE | energy × | adoption |
|---|---|---|---|---|---|---|
| T tuned − current | -0.76 % | 12/12 | **no clear difference** | +0.0026 / +0.0021 | 0.31 | pass |
| tuned − Spikformer(DE) (untuned; not fair) | -1.03 % | 11/12 | **better** | +0.0038 / +0.0033 | 0.31 | pass |
| tuned − pop LIF (나)+aux | | | | +0.0018 / +0.0018 | 0.31 | |
| tuned vs SpikF (paper) | | | | +0.0011 / +0.0019 | — | pass |
| tuned vs SpikF rerun | | | | +0.0019 / +0.0019 | 0.009 | pass |
| tuned vs SpikF-LIF rerun | | | | -0.0005 / +0.0002 | 0.010 | not passed |

Best epoch : best val : epochs run : step (tuned runs):

- ETTh2 H96 seed 42: 5:0.309971:16:100/133 (472 s)
- ETTh2 H96 seed 7: 3:0.310127:14:133/133 (416 s)
- ETTh2 H96 seed 2026: 4:0.310022:15:100/133 (437 s)
- ETTh2 H720 seed 42: 3:0.535044:14:93/123 (428 s)
- ETTh2 H720 seed 7: 4:0.535950:15:123/123 (430 s)
- ETTh2 H720 seed 2026: 5:0.536146:16:123/123 (422 s)
- ETTm2 H96 seed 42: 2:0.235590:13:404/538 (1090 s)
- ETTm2 H96 seed 7: 3:0.235901:14:269/538 (1206 s)
- ETTm2 H96 seed 2026: 7:0.235646:18:538/538 (1387 s)
- ETTm2 H720 seed 42: 2:0.359350:13:264/528 (1290 s)
- ETTm2 H720 seed 7: 1:0.360295:12:528/528 (1296 s)
- ETTm2 H720 seed 2026: 0:0.360444:11:396/528 (1152 s)
