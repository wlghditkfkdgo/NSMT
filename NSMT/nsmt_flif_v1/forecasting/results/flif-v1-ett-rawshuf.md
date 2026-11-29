# Test-time shuffle of the original 96 input time steps (stored ETT models, no training)

See the docstring of order_eval_raw.py. rand: a random permutation of the 96 time steps per window (same for its 7 channels), R = 5 repeats (generator seed 1000 + r; every model sees the same shuffled windows); fixed: the permutation written in the SpikF code. r = shuffled test MSE / normal test MSE - 1 (%), per run; table values are means over the 12 runs.

Pre-registered reading: "relies on the input order" = mean r >= +0.5 % and r > 0 in >= 10 of 12 runs.

| model | tokens | normal MSE / MAE (4-cell) | shuffled MSE / MAE (rand, 4-cell) | rand r % MSE (min .. max) | rand r % MAE | runs r > 0 | fixed r % MSE | reading |
|---|---|---|---|---|---|---|---|---|
| pop LIF (나), patch 32 (current) | 6 | 0.3204 / 0.3531 | 0.3779 / 0.4009 | +21.5 (+9.2 .. +39.0) | +15.0 | 12/12 | +23.2 | relies |
| pop LIF (나), patch 8 | 24 | 0.3230 / 0.3552 | 0.3830 / 0.4036 | +22.5 (+9.1 .. +42.4) | +15.2 | 12/12 | +22.5 | relies |
| pop LIF (나) memoryless Neocortex, patch 32 | 6 | 0.3193 / 0.3525 | 0.3780 / 0.4009 | +22.0 (+9.1 .. +39.4) | +15.2 | 12/12 | +23.5 | relies |
| Spikformer(DE), patch 32 | 6 | 0.3197 / 0.3530 | 0.3781 / 0.4010 | +21.9 (+9.5 .. +38.7) | +15.0 | 12/12 | +23.2 | relies |
| Spikformer(DE), patch 8 | 24 | 0.3242 / 0.3564 | 0.3844 / 0.4043 | +22.5 (+7.0 .. +41.0) | +15.0 | 12/12 | +22.7 | relies |
| SpikF rerun (GELU) | 48 | 0.3222 / 0.3551 | 0.3833 / 0.4040 | +22.5 (+10.3 .. +40.1) | +15.2 | 12/12 | +22.0 | relies |
| SpikF-LIF rerun | 48 | 0.3199 / 0.3533 | 0.3781 / 0.4011 | +22.4 (+8.6 .. +43.4) | +15.2 | 12/12 | +21.9 | relies |

## Per cell (rand r % of MSE, mean of 3 seeds; seeds 42 / 7 / 2026 in brackets)

| model | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 |
|---|---|---|---|---|
| pop LIF (나), patch 32 (current) | +28.1 (+29.5 / +27.5 / +27.4) | +10.7 (+10.7 / +10.3 / +11.0) | +37.6 (+37.1 / +36.8 / +39.0) | +9.6 (+9.6 / +10.1 / +9.2) |
| pop LIF (나), patch 8 | +28.9 (+29.2 / +28.4 / +29.2) | +10.8 (+9.6 / +9.8 / +13.0) | +41.1 (+39.5 / +42.4 / +41.4) | +9.4 (+9.2 / +9.7 / +9.1) |
| pop LIF (나) memoryless Neocortex, patch 32 | +29.0 (+30.4 / +28.1 / +28.5) | +11.2 (+10.0 / +11.2 / +12.4) | +38.3 (+37.9 / +37.6 / +39.4) | +9.6 (+9.6 / +10.1 / +9.1) |
| Spikformer(DE), patch 32 | +29.0 (+29.6 / +28.5 / +28.8) | +10.8 (+10.0 / +11.9 / +10.4) | +38.0 (+38.7 / +37.8 / +37.5) | +9.7 (+9.5 / +9.6 / +9.9) |
| Spikformer(DE), patch 8 | +28.5 (+29.7 / +28.4 / +27.5) | +10.9 (+12.7 / +7.0 / +13.1) | +40.9 (+40.9 / +41.0 / +40.9) | +9.8 (+10.0 / +9.7 / +9.6) |
| SpikF rerun (GELU) | +28.2 (+28.8 / +28.0 / +27.8) | +11.1 (+11.0 / +11.4 / +10.9) | +39.2 (+38.8 / +40.1 / +38.8) | +11.6 (+14.0 / +10.3 / +10.6) |
| SpikF-LIF rerun | +27.5 (+28.2 / +27.3 / +27.1) | +9.1 (+9.0 / +8.6 / +9.5) | +41.9 (+39.3 / +43.4 / +43.0) | +10.9 (+11.2 / +10.0 / +11.6) |

## Shuffled test MSE per cell (rand, mean of 3 seeds) vs normal

| model | ETTh2 H96 normal -> shuffled | ETTh2 H720 normal -> shuffled | ETTm2 H96 normal -> shuffled | ETTm2 H720 normal -> shuffled |
|---|---|---|---|---|
| pop LIF (나), patch 32 (current) | 0.2887 -> 0.3698 | 0.4167 -> 0.4612 | 0.1756 -> 0.2417 | 0.4005 -> 0.4391 |
| pop LIF (나), patch 8 | 0.2912 -> 0.3755 | 0.4208 -> 0.4662 | 0.1763 -> 0.2488 | 0.4037 -> 0.4415 |
| pop LIF (나) memoryless Neocortex, patch 32 | 0.2865 -> 0.3696 | 0.4149 -> 0.4613 | 0.1751 -> 0.2422 | 0.4006 -> 0.4391 |
| Spikformer(DE), patch 32 | 0.2880 -> 0.3714 | 0.4150 -> 0.4597 | 0.1753 -> 0.2419 | 0.4006 -> 0.4394 |
| Spikformer(DE), patch 8 | 0.2903 -> 0.3730 | 0.4249 -> 0.4712 | 0.1767 -> 0.2489 | 0.4048 -> 0.4443 |
| SpikF rerun (GELU) | 0.2905 -> 0.3725 | 0.4183 -> 0.4647 | 0.1749 -> 0.2435 | 0.4053 -> 0.4524 |
| SpikF-LIF rerun | 0.2861 -> 0.3649 | 0.4177 -> 0.4555 | 0.1728 -> 0.2452 | 0.4030 -> 0.4471 |

## Model comparisons (pre-registered: A uses the input order more than B = mean r_A - r_B >= 1 %p and r_A > r_B in >= 8 of 12 (cell, seed) pairs)

| A | B | mean r_A - r_B (%p) | pairs r_A > r_B | reading |
|---|---|---|---|---|
| pop LIF (나), patch 32 (current) | Spikformer(DE), patch 32 | -0.34 | 5/12 | no clear difference |
| pop LIF (나), patch 32 (current) | SpikF rerun (GELU) | -1.04 | 3/12 | A uses it less |
| pop LIF (나), patch 32 (current) | SpikF-LIF rerun | -0.84 | 7/12 | no clear difference |
| Spikformer(DE), patch 32 | SpikF rerun (GELU) | -0.70 | 4/12 | no clear difference |
| pop LIF (나), patch 32 (current) | pop LIF (나) memoryless Neocortex, patch 32 | -0.52 | 2/12 | no clear difference |
| pop LIF (나), patch 8 | Spikformer(DE), patch 8 | +0.02 | 6/12 | no clear difference |
| pop LIF (나), patch 8 | pop LIF (나), patch 32 (current) | +1.04 | 6/12 | no clear difference |
| Spikformer(DE), patch 8 | Spikformer(DE), patch 32 | +0.67 | 8/12 | no clear difference |
| pop LIF (나), patch 8 | SpikF rerun (GELU) | -0.00 | 7/12 | no clear difference |

run time per run: 5-220 s; model shas: tuned 8f5e555be; untuned ebcf18399; nml32 146d0a22d; sf32 146d0a22d; sf8 546d16ba5; spikf ff425911c; spikflif ff425911c
