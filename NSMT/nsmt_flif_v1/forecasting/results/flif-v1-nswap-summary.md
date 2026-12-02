# nswap summary (code e39f0d32d)

## Decisions (pre-registered)

- ETT D1: DH-SNN Neocortex p32 vs pop LIF (나) p32: R -0.33 % (6/12 lower), margin MSE +0.0019 MAE +0.0001, energy 0.99x -> no clear difference; adoption bar: below
- ETT D2: DH-SNN Neocortex p32 vs pop LIF (나) learnable tau, tau lr 0.02 p32: R -0.60 % (9/12 lower), margin MSE +0.0029 MAE +0.0005, energy 0.99x -> no clear difference; adoption bar: below
- ETT D3: pop LIF (나) learnable tau, tau lr 0.02 p32 vs pop LIF (나) p32: R +0.27 % (4/12 lower), margin MSE -0.0011 MAE -0.0005, energy 1.00x -> no clear difference; adoption bar: below
- ETT D4 dh: DH-SNN Neocortex p32 vs Spikformer(DE) p32: R +0.21 % (6/12 lower), margin MSE -0.0009 MAE -0.0004, energy 1.03x -> no clear difference; adoption bar: below
- ETT D4 tl: pop LIF (나) learnable tau, tau lr 0.02 p32 vs Spikformer(DE) p32: R +0.82 % (5/12 lower), margin MSE -0.0038 MAE -0.0010, energy 1.04x -> no clear difference; adoption bar: below
- ETT E1 8/4: memory+f-LIF 8/4 vs f-LIF q = 1 (alpha 0.7) 8/4: R +0.09 % (6/12 lower), margin MSE -0.0003 MAE +0.0001, energy 1.00x -> no clear difference; adoption bar: below
- ETT E2 8/4: memory+f-LIF 8/4 vs pop LIF (나) 8/4: R +0.16 % (5/12 lower), margin MSE -0.0009 MAE +0.0003, energy 1.00x -> no clear difference; adoption bar: below
- ETT E3 8/4: memory+f-LIF 8/4 vs Spikformer(DE) 8/4: R +0.14 % (4/12 lower), margin MSE -0.0005 MAE +0.0001, energy 1.01x -> no clear difference; adoption bar: below
- ETT E1 16/8: memory+f-LIF 16/8 vs f-LIF q = 1 (alpha 0.7) 16/8: R -0.27 % (6/12 lower), margin MSE +0.0017 MAE +0.0006, energy 1.00x -> no clear difference; adoption bar: below
- ETT E2 16/8: memory+f-LIF 16/8 vs pop LIF (나) 16/8: R +0.61 % (5/12 lower), margin MSE -0.0028 MAE -0.0010, energy 1.00x -> no clear difference; adoption bar: below
- ETT E3 16/8: memory+f-LIF 16/8 vs Spikformer(DE) 16/8: R -0.00 % (6/12 lower), margin MSE -0.0000 MAE +0.0001, energy 1.02x -> no clear difference; adoption bar: below
- MIT-BIH D1: DH-SNN Neocortex p32 vs pop LIF (나) p32: d +0.08 %p (2/3 higher; 42 -0.42, 7 +0.40, 2026 +0.26), energy 0.97x -> no clear difference; adoption bar: below
- MIT-BIH D2: DH-SNN Neocortex p32 vs pop LIF (나) learnable tau, tau lr 0.02 p32: d +0.28 %p (3/3 higher; 42 +0.16, 7 +0.21, 2026 +0.46), energy 0.97x -> no clear difference; adoption bar: pass
- MIT-BIH D3: pop LIF (나) learnable tau, tau lr 0.02 p32 vs pop LIF (나) p32: d -0.20 %p (1/3 higher; 42 -0.58, 7 +0.18, 2026 -0.20), energy 1.00x -> no clear difference; adoption bar: below
- MIT-BIH D4 dh: DH-SNN Neocortex p32 vs Spikformer(DE) p32: d +0.59 %p (3/3 higher; 42 +0.08, 7 +0.81, 2026 +0.88), energy 1.01x -> better; adoption bar: pass
- MIT-BIH D4 tl: pop LIF (나) learnable tau, tau lr 0.02 p32 vs Spikformer(DE) p32: d +0.31 %p (2/3 higher; 42 -0.08, 7 +0.60, 2026 +0.42), energy 1.04x -> no clear difference; adoption bar: pass
- MIT-BIH E1 8/4: memory+f-LIF 8/4 vs f-LIF q = 1 (alpha 0.7) 8/4: d -1.64 %p (0/3 higher; 42 -2.04, 7 -1.59, 2026 -1.31), energy 1.16x -> worse; adoption bar: below
- MIT-BIH E2 8/4: memory+f-LIF 8/4 vs pop LIF (나) 8/4: d -2.45 %p (0/3 higher; 42 -3.44, 7 -1.87, 2026 -2.05), energy 1.12x -> worse; adoption bar: below
- MIT-BIH E3 8/4: memory+f-LIF 8/4 vs Spikformer(DE) 8/4: d -1.08 %p (0/3 higher; 42 -1.14, 7 -0.88, 2026 -1.23), energy 1.03x -> worse; adoption bar: below
- MIT-BIH E1 16/8: memory+f-LIF 16/8 vs f-LIF q = 1 (alpha 0.7) 16/8: d -0.11 %p (1/3 higher; 42 -0.46, 7 -0.13, 2026 +0.27), energy 1.03x -> no clear difference; adoption bar: below
- MIT-BIH E2 16/8: memory+f-LIF 16/8 vs pop LIF (나) 16/8: d -0.40 %p (1/3 higher; 42 -0.32, 7 -0.99, 2026 +0.12), energy 1.03x -> no clear difference; adoption bar: below
- MIT-BIH E3 16/8: memory+f-LIF 16/8 vs Spikformer(DE) 16/8: d +0.37 %p (2/3 higher; 42 -0.02, 7 +0.40, 2026 +0.73), energy 0.97x -> no clear difference; adoption bar: pass

## Report only

- ETT E4 8/4: memory+f-LIF 8/4 vs pop LIF (나) p32: R -0.97 % (7/12 lower), margin MSE +0.0051 MAE +0.0015, energy 3.26x -> no clear difference; adoption bar: energy over
- ETT E4 16/8: memory+f-LIF 16/8 vs pop LIF (나) p32: R -0.80 % (7/12 lower), margin MSE +0.0040 MAE +0.0006, energy 1.76x -> no clear difference; adoption bar: below
- ETT info 8/4 q1 - pop: f-LIF q = 1 (alpha 0.7) 8/4 vs pop LIF (나) 8/4: R +0.08 % (5/12 lower), margin MSE -0.0006 MAE +0.0002, energy 1.00x -> no clear difference; adoption bar: below
- ETT info 16/8 q1 - pop: f-LIF q = 1 (alpha 0.7) 16/8 vs pop LIF (나) 16/8: R +0.90 % (5/12 lower), margin MSE -0.0045 MAE -0.0016, energy 1.00x -> no clear difference; adoption bar: below
- ETT info 8/4 pop - pop p32: pop LIF (나) 8/4 vs pop LIF (나) p32: R -1.11 % (9/12 lower), margin MSE +0.0060 MAE +0.0012, energy 3.25x -> better; adoption bar: energy over
- ETT info 16/8 pop - pop p32: pop LIF (나) 16/8 vs pop LIF (나) p32: R -1.39 % (9/12 lower), margin MSE +0.0068 MAE +0.0016, energy 1.75x -> better; adoption bar: energy over
- ETT info 8/4 sf - sf p32: Spikformer(DE) 8/4 vs Spikformer(DE) p32: R -0.55 % (8/12 lower), margin MSE +0.0028 MAE +0.0008, energy 3.35x -> no clear difference; adoption bar: below
- ETT info 16/8 sf - sf p32: Spikformer(DE) 16/8 vs Spikformer(DE) p32: R -0.26 % (6/12 lower), margin MSE +0.0012 MAE -0.0001, energy 1.79x -> no clear difference; adoption bar: below
- MIT-BIH E4 8/4: memory+f-LIF 8/4 vs pop LIF (나) p32: d -4.49 %p (0/3 higher; 42 -5.21, 7 -4.26, 2026 -3.99), energy 3.49x -> worse; adoption bar: below
- MIT-BIH E4 16/8: memory+f-LIF 16/8 vs pop LIF (나) p32: d -1.83 %p (0/3 higher; 42 -2.10, 7 -2.01, 2026 -1.37), energy 1.76x -> worse; adoption bar: below
- MIT-BIH info 8/4 q1 - pop: f-LIF q = 1 (alpha 0.7) 8/4 vs pop LIF (나) 8/4: d -0.81 %p (0/3 higher; 42 -1.40, 7 -0.28, 2026 -0.75), energy 0.96x -> worse; adoption bar: below
- MIT-BIH info 16/8 q1 - pop: f-LIF q = 1 (alpha 0.7) 16/8 vs pop LIF (나) 16/8: d -0.29 %p (1/3 higher; 42 +0.14, 7 -0.86, 2026 -0.14), energy 0.99x -> no clear difference; adoption bar: below
- MIT-BIH info 8/4 pop - pop p32: pop LIF (나) 8/4 vs pop LIF (나) p32: d -2.03 %p (0/3 higher; 42 -1.77, 7 -2.40, 2026 -1.94), energy 3.12x -> worse; adoption bar: below
- MIT-BIH info 16/8 pop - pop p32: pop LIF (나) 16/8 vs pop LIF (나) p32: d -1.43 %p (0/3 higher; 42 -1.78, 7 -1.02, 2026 -1.49), energy 1.71x -> worse; adoption bar: below
- MIT-BIH info 8/4 sf - sf p32: Spikformer(DE) 8/4 vs Spikformer(DE) p32: d -2.89 %p (0/3 higher; 42 -3.56, 7 -2.97, 2026 -2.14), energy 3.54x -> worse; adoption bar: below
- MIT-BIH info 16/8 sf - sf p32: Spikformer(DE) 16/8 vs Spikformer(DE) p32: d -1.69 %p (0/3 higher; 42 -1.58, 7 -2.01, 2026 -1.48), energy 1.88x -> worse; adoption bar: below

## Means (per model and point; ETT 4-cell mean MSE / MAE, MIT-BIH macro-F1 %; energy uJ syops; Neocortex firing rate)

- ETT DH-SNN Neocortex p32: MSE 0.41570 MAE 0.41005 energy 5.996 rho_neo 0.0010
- ETT pop LIF (나) 16/8: MSE 0.41077 MAE 0.40855 energy 10.599 rho_neo 0.0293
- ETT pop LIF (나) 8/4: MSE 0.41156 MAE 0.40895 energy 19.677 rho_neo 0.0481
- ETT pop LIF (나) p32: MSE 0.41756 MAE 0.41012 energy 6.055 rho_neo 0.0037
- ETT f-LIF q = 1 (alpha 0.7) 16/8: MSE 0.41527 MAE 0.41018 energy 10.619 rho_neo 0.0939
- ETT f-LIF q = 1 (alpha 0.7) 8/4: MSE 0.41220 MAE 0.40879 energy 19.709 rho_neo 0.0980
- ETT memory+f-LIF 16/8: MSE 0.41360 MAE 0.40957 energy 10.634 rho_neo 0.1333
- ETT memory+f-LIF 8/4: MSE 0.41246 MAE 0.40864 energy 19.751 rho_neo 0.1756
- ETT Spikformer(DE) 16/8: MSE 0.41360 MAE 0.40969 energy 10.396
- ETT Spikformer(DE) 8/4: MSE 0.41199 MAE 0.40879 energy 19.521
- ETT Spikformer(DE) p32: MSE 0.41483 MAE 0.40960 energy 5.821
- ETT pop LIF (나) learnable tau, tau lr 0.02 p32: MSE 0.41865 MAE 0.41057 energy 6.061 rho_neo 0.0402
- MIT-BIH DH-SNN Neocortex p32: macro-F1 91.79 (seeds 42 / 7 / 2026: 91.53 / 92.07 / 91.77) energy 7.630 rho_neo 0.0067
- MIT-BIH pop LIF (나) 16/8: macro-F1 90.28 (seeds 42 / 7 / 2026: 90.18 / 90.65 / 90.02) energy 13.437 rho_neo 0.1050
- MIT-BIH pop LIF (나) 8/4: macro-F1 89.68 (seeds 42 / 7 / 2026: 90.19 / 89.28 / 89.57) energy 24.560 rho_neo 0.1236
- MIT-BIH pop LIF (나) p32: macro-F1 91.71 (seeds 42 / 7 / 2026: 91.96 / 91.67 / 91.51) energy 7.860 rho_neo 0.0821
- MIT-BIH f-LIF q = 1 (alpha 0.7) 16/8: macro-F1 89.99 (seeds 42 / 7 / 2026: 90.32 / 89.78 / 89.87) energy 13.350 rho_neo 0.0980
- MIT-BIH f-LIF q = 1 (alpha 0.7) 8/4: macro-F1 88.87 (seeds 42 / 7 / 2026: 88.79 / 89.00 / 88.82) energy 23.573 rho_neo 0.0994
- MIT-BIH memory+f-LIF 16/8: macro-F1 89.88 (seeds 42 / 7 / 2026: 89.86 / 89.66 / 90.14) energy 13.807 rho_neo 0.1647
- MIT-BIH memory+f-LIF 8/4: macro-F1 87.23 (seeds 42 / 7 / 2026: 86.75 / 87.41 / 87.52) energy 27.460 rho_neo 0.3254
- MIT-BIH Spikformer(DE) 16/8: macro-F1 89.51 (seeds 42 / 7 / 2026: 89.88 / 89.26 / 89.41) energy 14.197
- MIT-BIH Spikformer(DE) 8/4: macro-F1 88.31 (seeds 42 / 7 / 2026: 87.89 / 88.29 / 88.75) energy 26.740
- MIT-BIH Spikformer(DE) p32: macro-F1 91.20 (seeds 42 / 7 / 2026: 91.45 / 91.26 / 90.89) energy 7.543
- MIT-BIH pop LIF (나) learnable tau, tau lr 0.02 p32: macro-F1 91.51 (seeds 42 / 7 / 2026: 91.37 / 91.86 / 91.31) energy 7.857 rho_neo 0.0841
