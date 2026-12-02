# dhtau: ETT DH-SNN Neocortex with time constants matched to the token count (code f042d86ed; comparators e39f0d32d)

## G: does the DH Neocortex carry the input? (test pass, rate % per layer: input / layer 0 / layer 1; seeds 42 / 7 / 2026)

| cell | tau init matched (taum) | official init (nswap) |
|---|---|---|
| ETTh1 H96 | 11.87/2.36/0.00 ; 10.08/1.86/0.00 ; 14.05/5.49/0.00 | 0.12/0.00/0.00 ; 0.00/0.00/0.00 ; 0.00/0.00/0.00 |
| ETTh1 H720 | 1.14/0.00/0.00 ; 0.87/0.00/0.00 ; 3.14/0.01/0.00 | 0.00/0.00/0.00 ; 0.00/0.00/0.00 ; 0.00/0.00/0.00 |
| ETTm1 H96 | 12.41/4.10/0.00 ; 10.96/9.71/0.00 ; 15.98/13.58/0.28 | 2.37/1.22/0.00 ; 0.00/0.00/0.00 ; 0.00/0.00/0.00 |
| ETTm1 H720 | 15.31/10.05/0.00 ; 11.82/4.79/0.00 ; 11.69/8.07/0.01 | 0.00/0.00/0.00 ; 0.00/0.00/0.00 ; 0.00/0.00/0.00 |

runs whose input layer and layer 0 both fire: taum 10 / 12, official 1 / 12 -> G holds (need >= 10 / 12)

## Decisions (both verdicts)

- F1 DH-SNN Neocortex, tau init matched (taum) - pop LIF (나): R -0.50 % (7/12 lower), margin MSE +0.0026 MAE +0.0008, energy 0.99x -> no clear difference; adoption bar: below
- F2 DH-SNN Neocortex, tau init matched (taum) - DH-SNN Neocortex, official init: R -0.17 % (7/12 lower), margin MSE +0.0007 MAE +0.0007, energy 1.00x -> no clear difference; adoption bar: below
- F3 DH-SNN Neocortex, tau init matched (taum) - Spikformer(DE): R +0.04 % (6/12 lower), margin MSE -0.0002 MAE +0.0002, energy 1.03x -> no clear difference; adoption bar: below
- F4 DH-SNN Neocortex, tau init matched (taum) - pop LIF (나) learnable tau, tau lr 0.02: R -0.77 % (10/12 lower), margin MSE +0.0036 MAE +0.0012, energy 0.99x -> no clear difference; adoption bar: pass

## 4-cell means

| model | MSE | MAE | energy uJ (syops) | rho_neo % |
|---|---|---|---|---|
| DH-SNN Neocortex, tau init matched (taum) | 0.41501 | 0.40937 | 6.018 | 4.990 |
| DH-SNN Neocortex, official init | 0.41570 | 0.41005 | 5.996 | 0.103 |
| pop LIF (나) | 0.41756 | 0.41012 | 6.055 | 0.370 |
| pop LIF (나) learnable tau, tau lr 0.02 | 0.41865 | 0.41057 | 6.061 | 4.016 |
| Spikformer(DE) | 0.41483 | 0.40960 | 5.821 | nan |
