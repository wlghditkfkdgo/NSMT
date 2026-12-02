# nswap Neocortex: firing rate per layer and learned time constants (report only; code e39f0d32d)

## (A) Neocortex firing rate per layer (test set, tested model; mean over runs; runs with rho exactly 0 in brackets)

| task | model | point | input | layer 0 | layer 1 | runs with a silent layer | runs silent in all 3 |
|---|---|---|---|---|---|---|---|
| ETT | DH-SNN Neocortex | p32 | 0.00208 (10/12) | 0.00102 (11/12) | 0.00000 (12/12) | 12/12 | 10/12 |
| ETT | pop LIF (나) learnable tau, tau lr 0.02 | p32 | 0.02287 (0/12) | 0.03653 (0/12) | 0.06108 (0/12) | 0/12 | 0/12 |
| ETT | pop LIF (나) | p32 | 0.00122 (0/12) | 0.00478 (0/12) | 0.00511 (0/12) | 0/12 | 0/12 |
| ETT | memory+f-LIF | 8/4 | 0.12291 (0/12) | 0.17904 (0/12) | 0.22500 (0/12) | 0/12 | 0/12 |
| ETT | f-LIF q = 1 (alpha 0.7) | 8/4 | 0.05740 (0/12) | 0.09325 (0/12) | 0.14332 (0/12) | 0/12 | 0/12 |
| ETT | pop LIF (나) | 8/4 | 0.01498 (0/12) | 0.04592 (0/12) | 0.08336 (0/12) | 0/12 | 0/12 |
| ETT | memory+f-LIF | 16/8 | 0.08308 (0/12) | 0.13371 (0/12) | 0.18315 (0/12) | 0/12 | 0/12 |
| ETT | f-LIF q = 1 (alpha 0.7) | 16/8 | 0.04718 (0/12) | 0.09218 (0/12) | 0.14243 (0/12) | 0/12 | 0/12 |
| ETT | pop LIF (나) | 16/8 | 0.00713 (0/12) | 0.02797 (0/12) | 0.05288 (0/12) | 0/12 | 0/12 |
| MIT-BIH | DH-SNN Neocortex | p32 | 0.00319 (0/3) | 0.00175 (0/3) | 0.01529 (0/3) | 0/3 | 0/3 |
| MIT-BIH | pop LIF (나) learnable tau, tau lr 0.02 | p32 | 0.03073 (0/3) | 0.04796 (0/3) | 0.17370 (0/3) | 0/3 | 0/3 |
| MIT-BIH | pop LIF (나) | p32 | 0.02389 (0/3) | 0.05184 (0/3) | 0.17056 (0/3) | 0/3 | 0/3 |
| MIT-BIH | memory+f-LIF | 8/4 | 0.28295 (0/3) | 0.33416 (0/3) | 0.35895 (0/3) | 0/3 | 0/3 |
| MIT-BIH | f-LIF q = 1 (alpha 0.7) | 8/4 | 0.04237 (0/3) | 0.08188 (0/3) | 0.17390 (0/3) | 0/3 | 0/3 |
| MIT-BIH | pop LIF (나) | 8/4 | 0.04415 (0/3) | 0.10850 (0/3) | 0.21819 (0/3) | 0/3 | 0/3 |
| MIT-BIH | memory+f-LIF | 16/8 | 0.10901 (0/3) | 0.15840 (0/3) | 0.22655 (0/3) | 0/3 | 0/3 |
| MIT-BIH | f-LIF q = 1 (alpha 0.7) | 16/8 | 0.04444 (0/3) | 0.08082 (0/3) | 0.16878 (0/3) | 0/3 | 0/3 |
| MIT-BIH | pop LIF (나) | 16/8 | 0.03148 (0/3) | 0.08349 (0/3) | 0.19997 (0/3) | 0/3 | 0/3 |

### DH-SNN Neocortex per run

| task | run | input | layer 0 | layer 1 | test MSE / macro-F1 |
|---|---|---|---|---|---|
| ETT | ETTh1 720 2026 | 0.000000 | 0.000000 | 0.000000 | 0.490419 |
| ETT | ETTh1 720 42 | 0.000000 | 0.000000 | 0.000000 | 0.487687 |
| ETT | ETTh1 720 7 | 0.000000 | 0.000000 | 0.000000 | 0.493279 |
| ETT | ETTh1 96 2026 | 0.000000 | 0.000000 | 0.000000 | 0.385974 |
| ETT | ETTh1 96 42 | 0.001179 | 0.000000 | 0.000000 | 0.383464 |
| ETT | ETTh1 96 7 | 0.000000 | 0.000000 | 0.000000 | 0.383268 |
| ETT | ETTm1 720 2026 | 0.000000 | 0.000000 | 0.000000 | 0.468303 |
| ETT | ETTm1 720 42 | 0.000000 | 0.000000 | 0.000000 | 0.469406 |
| ETT | ETTm1 720 7 | 0.000000 | 0.000000 | 0.000000 | 0.470671 |
| ETT | ETTm1 96 2026 | 0.000000 | 0.000000 | 0.000000 | 0.317507 |
| ETT | ETTm1 96 42 | 0.023747 | 0.012199 | 0.000000 | 0.319152 |
| ETT | ETTm1 96 7 | 0.000000 | 0.000000 | 0.000000 | 0.319292 |
| MIT-BIH | 2026 | 0.005598 | 0.003149 | 0.009369 | 0.917681 |
| MIT-BIH | 42 | 0.002226 | 0.000543 | 0.023399 | 0.915346 |
| MIT-BIH | 7 | 0.001756 | 0.001571 | 0.013101 | 0.920695 |

## (B) learned time constants

p = the trained parameter (DH tau_n, tau_m; pop LIF rho); tau = 1 + exp(p) in time steps. |dp| in parameter units; reach = AdamW lr x steps (ETT, to the tested checkpoint, plateau decay ignored) or the warm-up + cosine sum (MIT-BIH), median over runs. up / down 10 % = share of elements whose tau grew / shrank by more than 10 %.

| task | model | runs (init) | element | n | tau start median (10-90 %) | tau end median (10-90 %) | median abs dp | p90 | max | reach | median / reach | up 10 % | down 10 % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ETT | DH-SNN Neocortex, tau lr 0.02 | 12/12 (plain) | input tau_m (soma) | 576 | 8.18 (2.45-41.05) | 7.88 (2.30-40.79) | 0.0057 | 0.0742 | 3.4664 | 29.26 | 0.0002 | 1.4 % | 6.4 % |
| ETT | DH-SNN Neocortex, tau lr 0.02 | 12/12 (plain) | input tau_n (branch) | 2304 | 55.65 (12.32-276.79) | 54.96 (11.61-276.28) | 0.0024 | 0.0421 | 4.8759 | 29.26 | 0.0001 | 1.3 % | 4.0 % |
| ETT | DH-SNN Neocortex, tau lr 0.02 | 12/12 (plain) | layer 0 tau_m (soma) | 576 | 8.79 (2.51-35.98) | 6.83 (2.08-33.60) | 0.1770 | 0.9637 | 5.4892 | 29.26 | 0.0061 | 21.5 % | 36.6 % |
| ETT | DH-SNN Neocortex, tau lr 0.02 | 12/12 (plain) | layer 0 tau_n (branch) | 2304 | 57.58 (11.74-274.32) | 54.23 (9.48-276.68) | 0.0768 | 0.6991 | 4.8628 | 29.26 | 0.0026 | 18.6 % | 25.3 % |
| ETT | DH-SNN Neocortex, tau lr 0.02 | 12/12 (plain) | layer 1 tau_m (soma) | 576 | 6.94 (2.47-34.78) | 6.96 (1.75-17.16) | 0.8594 | 2.1311 | 3.7218 | 29.26 | 0.0294 | 34.7 % | 58.0 % |
| ETT | DH-SNN Neocortex, tau lr 0.02 | 12/12 (plain) | layer 1 tau_n (branch) | 2304 | 53.99 (12.53-265.04) | 24.50 (7.00-325.85) | 0.8666 | 2.0286 | 4.4903 | 29.26 | 0.0296 | 34.8 % | 59.5 % |
| ETT | pop LIF (나), tau lr 0.02 | 12/12 (fixed init) | input branch | 2304 | 8.00 (4.00-32.00) | 9.20 (2.52-37.99) | 0.4387 | 1.5541 | 4.5084 | 43.90 | 0.0100 | 40.0 % | 46.6 % |
| ETT | pop LIF (나), tau lr 0.02 | 12/12 (fixed init) | input soma | 576 | 2.00 (2.00-2.00) | 1.91 (1.22-2.97) | 0.4385 | 1.5285 | 4.4543 | 43.90 | 0.0100 | 33.0 % | 41.7 % |
| ETT | pop LIF (나), tau lr 0.02 | 12/12 (fixed init) | layer 0 branch | 2304 | 8.00 (4.00-32.00) | 11.52 (3.16-45.74) | 0.4757 | 1.2347 | 4.5337 | 43.90 | 0.0108 | 53.8 % | 34.2 % |
| ETT | pop LIF (나), tau lr 0.02 | 12/12 (fixed init) | layer 0 soma | 576 | 2.00 (2.00-2.00) | 2.19 (1.32-3.10) | 0.4963 | 1.1994 | 3.6523 | 43.90 | 0.0113 | 49.3 % | 29.2 % |
| ETT | pop LIF (나), tau lr 0.02 | 12/12 (fixed init) | layer 1 branch | 2304 | 8.00 (4.00-32.00) | 12.31 (2.31-69.01) | 0.7207 | 1.9823 | 5.8208 | 43.90 | 0.0164 | 49.8 % | 41.0 % |
| ETT | pop LIF (나), tau lr 0.02 | 12/12 (fixed init) | layer 1 soma | 576 | 2.00 (2.00-2.00) | 1.70 (1.14-4.74) | 0.9311 | 2.2741 | 4.9206 | 43.90 | 0.0212 | 31.9 % | 54.7 % |
| ETT | pop LIF (나) learnable tau, model lr (bdlt, reference) | 12/12 (fixed init) | input branch | 3072 | 8.00 (4.00-32.00) | 8.96 (3.96-31.90) | 0.0167 | 0.0763 | 0.2683 | 0.38 | 0.0436 | 0.4 % | 4.3 % |
| ETT | pop LIF (나) learnable tau, model lr (bdlt, reference) | 12/12 (fixed init) | input soma | 768 | 2.00 (2.00-2.00) | 1.99 (1.94-2.02) | 0.0153 | 0.0663 | 0.2374 | 0.38 | 0.0401 | 0.0 % | 0.1 % |
| ETT | pop LIF (나) learnable tau, model lr (bdlt, reference) | 12/12 (fixed init) | layer 0 branch | 3072 | 8.00 (4.00-32.00) | 8.67 (3.98-32.15) | 0.0140 | 0.0481 | 0.2720 | 0.38 | 0.0366 | 0.1 % | 1.4 % |
| ETT | pop LIF (나) learnable tau, model lr (bdlt, reference) | 12/12 (fixed init) | layer 0 soma | 768 | 2.00 (2.00-2.00) | 2.00 (1.97-2.03) | 0.0146 | 0.0437 | 0.1934 | 0.38 | 0.0381 | 0.0 % | 0.0 % |
| ETT | pop LIF (나) learnable tau, model lr (bdlt, reference) | 6/12 (fixed init) | layer 1 branch | 1536 | 8.00 (4.00-32.00) | 11.48 (4.01-32.07) | 0.0163 | 0.0664 | 0.4036 | 0.38 | 0.0427 | 3.0 % | 0.8 % |
| ETT | pop LIF (나) learnable tau, model lr (bdlt, reference) | 6/12 (fixed init) | layer 1 soma | 384 | 2.00 (2.00-2.00) | 2.01 (1.97-2.06) | 0.0196 | 0.0720 | 0.2817 | 0.38 | 0.0512 | 0.3 % | 0.0 % |
| MIT-BIH | DH-SNN Neocortex, tau lr 0.02 | 3/3 (plain) | input tau_m (soma) | 1152 | 8.60 (2.61-36.12) | 6.93 (2.26-30.61) | 0.3224 | 0.9336 | 4.3774 | 48.00 | 0.0067 | 27.1 % | 50.1 % |
| MIT-BIH | DH-SNN Neocortex, tau lr 0.02 | 3/3 (plain) | input tau_n (branch) | 4608 | 55.84 (11.90-271.93) | 54.49 (10.47-285.54) | 0.1366 | 0.5611 | 4.3266 | 48.00 | 0.0028 | 28.5 % | 28.8 % |
| MIT-BIH | DH-SNN Neocortex, tau lr 0.02 | 3/3 (plain) | layer 0 tau_m (soma) | 1152 | 8.08 (2.57-37.54) | 8.00 (2.53-36.68) | 0.3252 | 0.8423 | 2.1675 | 48.00 | 0.0068 | 42.9 % | 36.5 % |
| MIT-BIH | DH-SNN Neocortex, tau lr 0.02 | 3/3 (plain) | layer 0 tau_n (branch) | 4608 | 55.87 (12.14-268.82) | 59.55 (11.62-288.01) | 0.2337 | 0.6614 | 3.1925 | 48.00 | 0.0049 | 46.5 % | 30.9 % |
| MIT-BIH | DH-SNN Neocortex, tau lr 0.02 | 3/3 (plain) | layer 1 tau_m (soma) | 1152 | 7.92 (2.44-36.68) | 6.82 (2.11-28.04) | 0.4206 | 1.3673 | 3.5438 | 48.00 | 0.0088 | 30.2 % | 52.4 % |
| MIT-BIH | DH-SNN Neocortex, tau lr 0.02 | 3/3 (plain) | layer 1 tau_n (branch) | 4608 | 55.42 (12.03-272.42) | 43.86 (8.36-250.68) | 0.3517 | 1.2672 | 4.9966 | 48.00 | 0.0073 | 30.8 % | 51.4 % |
| MIT-BIH | pop LIF (나), tau lr 0.02 | 3/3 (fixed init) | input branch | 4608 | 8.00 (4.00-32.00) | 12.05 (4.08-35.29) | 0.1687 | 0.5138 | 2.0071 | 48.00 | 0.0035 | 39.8 % | 23.3 % |
| MIT-BIH | pop LIF (나), tau lr 0.02 | 3/3 (fixed init) | input soma | 1152 | 2.00 (2.00-2.00) | 2.13 (1.83-2.75) | 0.1986 | 0.6098 | 1.7491 | 48.00 | 0.0041 | 42.7 % | 8.2 % |
| MIT-BIH | pop LIF (나), tau lr 0.02 | 3/3 (fixed init) | layer 0 branch | 4608 | 8.00 (4.00-32.00) | 13.07 (4.45-43.84) | 0.3105 | 0.6439 | 2.1863 | 48.00 | 0.0065 | 66.6 % | 17.1 % |
| MIT-BIH | pop LIF (나), tau lr 0.02 | 3/3 (fixed init) | layer 0 soma | 1152 | 2.00 (2.00-2.00) | 2.26 (1.64-3.09) | 0.3396 | 0.8061 | 1.7511 | 48.00 | 0.0071 | 56.9 % | 15.9 % |
| MIT-BIH | pop LIF (나), tau lr 0.02 | 3/3 (fixed init) | layer 1 branch | 4608 | 8.00 (4.00-32.00) | 10.89 (3.82-37.79) | 0.4027 | 1.1450 | 2.7737 | 48.00 | 0.0084 | 43.9 % | 38.5 % |
| MIT-BIH | pop LIF (나), tau lr 0.02 | 3/3 (fixed init) | layer 1 soma | 1152 | 2.00 (2.00-2.00) | 1.97 (1.46-3.73) | 0.4188 | 1.1772 | 3.5472 | 48.00 | 0.0087 | 33.9 % | 37.1 % |
| MIT-BIH | pop LIF (나) learnable tau, model lr (bdlt, reference) | 3/3 (fixed init) | input branch | 4608 | 8.00 (4.00-32.00) | 11.43 (4.05-34.02) | 0.0947 | 0.2892 | 0.9160 | 24.00 | 0.0039 | 30.8 % | 13.1 % |
| MIT-BIH | pop LIF (나) learnable tau, model lr (bdlt, reference) | 3/3 (fixed init) | input soma | 1152 | 2.00 (2.00-2.00) | 2.07 (1.90-2.38) | 0.1090 | 0.3523 | 1.2051 | 24.00 | 0.0045 | 26.7 % | 4.3 % |
| MIT-BIH | pop LIF (나) learnable tau, model lr (bdlt, reference) | 3/3 (fixed init) | layer 0 branch | 4608 | 8.00 (4.00-32.00) | 11.25 (4.28-37.12) | 0.1613 | 0.3412 | 1.0152 | 24.00 | 0.0067 | 53.4 % | 13.2 % |
| MIT-BIH | pop LIF (나) learnable tau, model lr (bdlt, reference) | 3/3 (fixed init) | layer 0 soma | 1152 | 2.00 (2.00-2.00) | 2.13 (1.79-2.40) | 0.1688 | 0.4040 | 0.8836 | 24.00 | 0.0070 | 33.6 % | 10.4 % |
| MIT-BIH | pop LIF (나) learnable tau, model lr (bdlt, reference) | 3/3 (fixed init) | layer 1 branch | 4608 | 8.00 (4.00-32.00) | 11.01 (4.10-32.02) | 0.2148 | 0.6298 | 1.9005 | 24.00 | 0.0090 | 35.8 % | 32.4 % |
| MIT-BIH | pop LIF (나) learnable tau, model lr (bdlt, reference) | 3/3 (fixed init) | layer 1 soma | 1152 | 2.00 (2.00-2.00) | 2.01 (1.65-2.57) | 0.2017 | 0.6230 | 1.4610 | 24.00 | 0.0084 | 27.7 % | 22.2 % |

### P2 check (pop LIF (나) branch rho, median |drho| over all branch elements of all runs)

- ETT: input: tau lr 0.02 0.4387 (12 runs) vs bdlt 0.0167 (12 runs), ratio 26.3x; layer 0: tau lr 0.02 0.4757 (12 runs) vs bdlt 0.0140 (12 runs), ratio 34.0x; layer 1: tau lr 0.02 0.7207 (12 runs) vs bdlt 0.0163 (6 runs), ratio 44.1x
- MIT-BIH: input: tau lr 0.02 0.1687 (3 runs) vs bdlt 0.0947 (3 runs), ratio 1.8x; layer 0: tau lr 0.02 0.3105 (3 runs) vs bdlt 0.1613 (3 runs), ratio 1.9x; layer 1: tau lr 0.02 0.4027 (3 runs) vs bdlt 0.2148 (3 runs), ratio 1.9x

bdlt reference: ETT = ETTh2 / ETTm2 at patch 32 / stride 16 (another dataset pair than this batch); MIT-BIH = the same task.
