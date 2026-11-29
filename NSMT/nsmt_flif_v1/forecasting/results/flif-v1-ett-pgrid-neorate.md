# Token count vs test error, energy and Neocortex spike rate (tuned pop LIF (나), input 96, stored runs, no training)

Script: neo_rate_by_tokens.py (docstring). 17 (patch P, stride S) points x 12 runs; test values = mean of 3 seeds per cell, then the 4 cells. Spike rate = output spikes / output elements, mean of the 12 runs (Mem.1: ETTm2 only, 6 runs).

| P | S | tokens N | test MSE | test MAE | energy µJ | Neocortex input rate % | Neocortex layer 0 rate % | layer 1 rate % (ETTm2) | hippocampus input rate % |
|---|---|---|---|---|---|---|---|---|---|
| 48 | 48 | 3 | 0.3208 | 0.3532 | 4.49 | 0.025 | 0.112 | 0.164 | 12.77 |
| 32 | 32 | 4 | 0.3192 | 0.3525 | 5.33 | 0.029 | 0.156 | 0.284 | 12.65 |
| 48 | 24 | 4 | 0.3197 | 0.3525 | 5.99 | 0.147 | 0.468 | 0.380 | 12.54 |
| 24 | 24 | 5 | 0.3201 | 0.3532 | 6.25 | 0.262 | 0.885 | 0.941 | 12.70 |
| 32 | 16 | 6 | 0.3204 | 0.3531 | 7.98 | 0.036 | 0.274 | 0.611 | 12.02 |
| 48 | 12 | 6 | 0.3212 | 0.3534 | 8.96 | 0.179 | 0.901 | 0.714 | 11.52 |
| 16 | 16 | 7 | 0.3202 | 0.3536 | 8.17 | 0.132 | 0.837 | 1.953 | 12.51 |
| 24 | 12 | 8 | 0.3206 | 0.3534 | 9.98 | 0.250 | 1.286 | 1.622 | 11.62 |
| 12 | 12 | 9 | 0.3214 | 0.3540 | 10.14 | 0.259 | 1.383 | 1.708 | 12.52 |
| 32 | 8 | 10 | 0.3212 | 0.3537 | 13.27 | 0.259 | 1.628 | 2.701 | 10.74 |
| 8 | 8 | 13 | 0.3222 | 0.3547 | 14.09 | 0.232 | 1.708 | 3.872 | 11.98 |
| 24 | 6 | 14 | 0.3222 | 0.3542 | 17.41 | 0.611 | 2.575 | 5.655 | 10.36 |
| 12 | 6 | 16 | 0.3219 | 0.3542 | 17.95 | 0.563 | 2.645 | 6.050 | 10.93 |
| 16 | 4 | 22 | 0.3233 | 0.3552 | 25.52 | 1.451 | 4.237 | 9.637 | 9.82 |
| 8 | 4 | 24 | 0.3230 | 0.3552 | 25.90 | 1.260 | 3.915 | 9.436 | 10.37 |
| 12 | 3 | 30 | 0.3231 | 0.3556 | 33.56 | 2.300 | 5.340 | 11.980 | 9.57 |
| 8 | 2 | 46 | 0.3255 | 0.3570 | 49.58 | 3.760 | 7.203 | 14.899 | 9.23 |

- energy fit over the 17 points: E = 1.53 + 1.051 N µJ (Pearson r = 0.9980)
- Spearman rank correlation with N: mse +0.91, mae +0.96, emb +0.89, mem0 +0.98, mem1 +0.98, hip -0.91

- P32 S16 (N = 6) per-run range %: emb 0.010 .. 0.104, mem0 0.056 .. 0.638, mem1 0.298 .. 1.168
- P8 S4 (N = 24) per-run range %: emb 0.610 .. 2.053, mem0 2.205 .. 5.976, mem1 6.391 .. 11.404

## LIF charge of the Neocortex members (tau 4 / 8 / 16 / 32, arithmetic)

| steps n | charge tau 4 % | charge tau 8 % | charge tau 16 % | charge tau 32 % | first-token weight tau 4 | first-token weight tau 8 | first-token weight tau 16 | first-token weight tau 32 |
|---|---|---|---|---|---|---|---|---|
| 3 | 57.8 | 33.0 | 17.6 | 9.1 | 0.562 | 0.766 | 0.879 | 0.938 |
| 4 | 68.4 | 41.4 | 22.8 | 11.9 | 0.422 | 0.670 | 0.824 | 0.909 |
| 6 | 82.2 | 55.1 | 32.1 | 17.3 | 0.237 | 0.513 | 0.724 | 0.853 |
| 10 | 94.4 | 73.7 | 47.6 | 27.2 | 0.075 | 0.301 | 0.559 | 0.751 |
| 24 | 99.9 | 95.9 | 78.8 | 53.3 | 0.001 | 0.046 | 0.227 | 0.482 |
| 46 | 100.0 | 99.8 | 94.9 | 76.8 | 0.000 | 0.002 | 0.055 | 0.240 |

- constant current needed to reach the threshold within n steps (member alone, threshold 1): 1 / (1 - (1 - 1/tau)^n); n = 6: tau 4 1.22, tau 8 1.81, tau 16 3.11, tau 32 5.77; n = 24: tau 4 1.00, tau 8 1.04, tau 16 1.27, tau 32 1.88

