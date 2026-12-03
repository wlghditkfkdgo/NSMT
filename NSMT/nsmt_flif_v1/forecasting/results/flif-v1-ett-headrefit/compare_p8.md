# Patch 8 with a refitted head vs Spikformer(DE) (no training; head_refit.py results)

| comparison A - B | R (12 pairs) | A lower | verdict | A MSE / MAE | B MSE / MAE | margin MSE / MAE | energy A / B | adoption bar |
|---|---|---|---|---|---|---|---|---|
| Q1 pop LIF P8 + refit - Spikformer(DE) P8 + refit | -0.26 % | 9 / 12 | no clear difference | 0.31951 / 0.35270 | 0.32021 / 0.35309 | +0.0007 / +0.0004 | 1.00x | below |
| Q2 pop LIF P8 + refit - Spikformer(DE) P32 + refit | +0.21 % | 3 / 12 | no clear difference | 0.31951 / 0.35270 | 0.31867 / 0.35203 | -0.0008 / -0.0007 | 3.37x | below |
| Q3 pop LIF P8 + refit - current base (pop LIF P32, trained head) | -0.36 % | 9 / 12 | no clear difference | 0.31951 / 0.35270 | 0.32038 / 0.35311 | +0.0009 / +0.0004 | 3.25x | below |
| Q4 trained heads: pop LIF P8 - Spikformer(DE) P8 | -0.27 % | 8 / 12 | no clear difference | 0.32301 / 0.35520 | 0.32418 / 0.35639 | +0.0012 / +0.0012 | 1.00x | pass |
| ref: Spikformer(DE) P8 + refit - Spikformer(DE) P32 + refit | +0.47 % | 3 / 12 | no clear difference | 0.32021 / 0.35309 | 0.31867 / 0.35203 | -0.0015 / -0.0011 | 3.36x | below |
| ref: pop LIF P32 + refit - Spikformer(DE) P32 + refit | +0.41 % | 4 / 12 | no clear difference | 0.31990 / 0.35246 | 0.31867 / 0.35203 | -0.0012 / -0.0004 | 1.04x | below |

Q5 margins to the SpikF paper 4-cell mean 0.3215 / 0.355 (positive = better than SpikF):

| model | 4-cell MSE / MAE | margin MSE / MAE | energy uJ (mean of 12) |
|---|---|---|---|
| pop LIF (나) P8 + refit | 0.31951 / 0.35270 | +0.0020 / +0.0023 | 25.90 |
| pop LIF (나) P8, trained head | 0.32301 / 0.35520 | -0.0015 / -0.0002 | 25.90 |
| Spikformer(DE) P8 + refit | 0.32021 / 0.35309 | +0.0013 / +0.0019 | 25.82 |
| Spikformer(DE) P8, trained head | 0.32418 / 0.35639 | -0.0027 / -0.0014 | 25.82 |
| pop LIF (나) P32 + refit | 0.31990 / 0.35246 | +0.0016 / +0.0025 | 7.98 |
| pop LIF (나) P32, trained head (current base) | 0.32038 / 0.35311 | +0.0011 / +0.0019 | 7.98 |
| Spikformer(DE) P32 + refit | 0.31867 / 0.35203 | +0.0028 / +0.0030 | 7.68 |
| Spikformer(DE) P32, trained head | 0.31974 / 0.35301 | +0.0018 / +0.0020 | 7.68 |
