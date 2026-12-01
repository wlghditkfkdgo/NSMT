# Test-time order / memory reliance, suite flif-v1-ett-m1 (no training)

See order_eval_m1.py / order_eval_p32.py. R = 5; r = changed test MSE / normal - 1 (%). body: tokens shuffled for both paths, hippocampus output put back before the head; memoff: the Neocortex runs every token alone; all: as body, not put back (= body for the mean head).

| model | cells | normal MSE (mean of 12) | body r % (min .. max) | runs r > 0 | order reading | memoff r % (min .. max) | runs r > 0 | memory reading | all r % |
|---|---|---|---|---|---|---|---|---|---|
| pop LIF (나), flat head | ETTh1 / ETTm1 | 0.4176 | +0.40 (-0.67 .. +1.20) | 9/12 | barely relies | +0.89 (+0.05 .. +1.84) | 12/12 | relies | +110.8 |
| Spikformer(DE), flat head | ETTh1 / ETTm1 | 0.4148 | +0.00 (+0.00 .. +0.00) | 0/12 | — (check: 0) | — | — | — | +110.3 |
| pop LIF (나), mean head | ETTm1 / ETTm2 | 0.3503 | +66.76 (+7.22 .. +153.09) | 12/12 | relies | +86.86 (+6.91 .. +296.03) | 12/12 | relies | +66.8 |
| Spikformer(DE), mean head | ETTm1 / ETTm2 | 0.3821 | +0.00 (+0.00 .. +0.00) | 0/12 | — (check: 0) | — | — | — | +0.0 |

### body r % per cell (mean of 3 seeds; seeds 42 / 7 / 2026 in brackets)

| model | cell 1 | cell 2 | cell 3 | cell 4 |
|---|---|---|---|---|
| pop LIF (나), flat head | ETTh1 H96: +0.20 (+0.05 / +0.17 / +0.36) | ETTh1 H720: -0.35 (-0.23 / -0.14 / -0.67) | ETTm1 H96: +1.03 (+1.02 / +1.20 / +0.88) | ETTm1 H720: +0.74 (+0.87 / +0.56 / +0.78) |
| Spikformer(DE), flat head | ETTh1 H96: +0.00 (+0.00 / +0.00 / +0.00) | ETTh1 H720: +0.00 (+0.00 / +0.00 / +0.00) | ETTm1 H96: +0.00 (+0.00 / +0.00 / +0.00) | ETTm1 H720: +0.00 (+0.00 / +0.00 / +0.00) |
| pop LIF (나), mean head | ETTm1 H96: +150.06 (+146.55 / +150.55 / +153.09) | ETTm1 H720: +83.95 (+77.14 / +87.23 / +87.47) | ETTm2 H96: +25.04 (+25.88 / +24.12 / +25.13) | ETTm2 H720: +7.97 (+7.22 / +8.67 / +8.02) |
| Spikformer(DE), mean head | ETTm1 H96: +0.00 (+0.00 / +0.00 / +0.00) | ETTm1 H720: +0.00 (+0.00 / +0.00 / +0.00) | ETTm2 H96: +0.00 (+0.00 / +0.00 / +0.00) | ETTm2 H720: +0.00 (+0.00 / +0.00 / +0.00) |

### memoff r % per cell (mean of 3 seeds; seeds 42 / 7 / 2026 in brackets)

| model | cell 1 | cell 2 | cell 3 | cell 4 |
|---|---|---|---|---|
| pop LIF (나), flat head | ETTh1 H96: +1.00 (+0.22 / +0.94 / +1.84) | ETTh1 H720: +0.40 (+0.80 / +0.05 / +0.34) | ETTm1 H96: +1.06 (+1.01 / +1.20 / +0.96) | ETTm1 H720: +1.11 (+0.96 / +1.45 / +0.93) |
| pop LIF (나), mean head | ETTm1 H96: +212.64 (+296.03 / +212.83 / +129.06) | ETTm1 H720: +98.51 (+100.45 / +87.96 / +107.13) | ETTm2 H96: +28.22 (+26.58 / +23.03 / +35.06) | ETTm2 H720: +8.08 (+6.91 / +8.79 / +8.53) |

### all r % per cell (mean of 3 seeds; seeds 42 / 7 / 2026 in brackets)

| model | cell 1 | cell 2 | cell 3 | cell 4 |
|---|---|---|---|---|
| pop LIF (나), flat head | ETTh1 H96: +107.49 (+108.38 / +108.08 / +106.03) | ETTh1 H720: +63.79 (+64.25 / +63.22 / +63.90) | ETTm1 H96: +181.11 (+179.02 / +185.17 / +179.13) | ETTm1 H720: +90.87 (+90.09 / +90.54 / +91.98) |
| Spikformer(DE), flat head | ETTh1 H96: +107.41 (+107.55 / +106.74 / +107.94) | ETTh1 H720: +65.57 (+68.12 / +63.63 / +64.95) | ETTm1 H96: +177.89 (+178.68 / +175.68 / +179.32) | ETTm1 H720: +90.17 (+89.57 / +89.46 / +91.47) |
| pop LIF (나), mean head | ETTm1 H96: +150.06 (+146.55 / +150.55 / +153.09) | ETTm1 H720: +83.95 (+77.14 / +87.23 / +87.47) | ETTm2 H96: +25.04 (+25.88 / +24.12 / +25.13) | ETTm2 H720: +7.97 (+7.22 / +8.67 / +8.02) |
| Spikformer(DE), mean head | ETTm1 H96: +0.00 (+0.00 / +0.00 / +0.00) | ETTm1 H720: +0.00 (+0.00 / +0.00 / +0.00) | ETTm2 H96: +0.00 (+0.00 / +0.00 / +0.00) | ETTm2 H720: +0.00 (+0.00 / +0.00 / +0.00) |
