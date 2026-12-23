# qa32 SHD judge (keys from the Neocortex membrane: K_m graded / K_ms spikes vs F)

sha 396486b8c (exp/nsmt-flif-neo-20261224-qa32-prereg); code = f8baf6425 + the registered change; gate re-checked (1 row, 35 fields); artifacts verified (10 new runs, manifest.json); weight list 44 files re-hashed; stored qa30 rows sha256 2da96542e1ea, qa31 rows 4b4f4b18ca94; key = official test accuracy (%p); tested weights = checkpoint.pth (the first best speaker-9 validation epoch)

| comparison | per seed (%p) | mean | + / - | accuracy verdict | energy A / B | bar A | bar B | reading |
|---|---|---|---|---|---|---|---|---|
| H1  F - Km | +2.21 / -2.34 / +6.27 / -4.46 / -8.35 | -1.334 | 2 / 3 | no clear difference | 0.9755x | below | pass | reverse bar only |
| H2  Km - Kms | -0.66 / +0.62 / -0.27 / -2.74 / -4.15 | -1.440 | 1 / 4 | worse | 1.0000x | below | pass | reversed |
| H3  F - Kms | +1.55 / -1.72 / +6.01 / -7.20 / -12.50 | -2.774 | 2 / 3 | no clear difference | 0.9755x | below | pass | reverse bar only |

## registered labels

- contribution-1 cost label: **supported** — SHD, 100 tokens, relative position bias off: F (keys from the hippocampus spikes) is cheaper than K_m (graded keys from the same Neocortex membrane the query reads) in estimated synaptic energy without a clear accuracy loss (H1 F - K_m -1.334 %p (F higher in 2, lower in 3 of 5 seeds), verdict no clear difference, reading reverse bar only; K_m passed the reverse adoption bar B (K_m mean accuracy >= 0.1 %p higher at <= 1.5x energy); not an equivalence, non-inferiority or significance claim; one design comparison on one task, a single fixed test set) [H1 F - K_m -1.334 %p (F higher in 2, lower in 3 of 5 seeds), verdict no clear difference, reading reverse bar only; K_m passed the reverse adoption bar B (K_m mean accuracy >= 0.1 %p higher at <= 1.5x energy); syops synaptic energy F / K_m x0.9755 (corners 0.9755 / 0.9755); attention products are not in syops (report only)]
- key label (H2, adding the key LIF to the same membrane key current): SHD, 100 tokens, relative position bias off: passing the membrane key current through the key LIF (K_ms) is clearly better than the graded key (K_m); same parameter count and initial values, trained separately; K_ms key firing at the tested epoch 11.39 / 9.873 / 12.29 / 11.03 / 10.74 % (activity pass) [K_m - K_ms -1.440 %p, energy x1.0000, H2 reading reversed]
- reference label (H3, spike keys from two input paths; per seed H3 = H1 + H2): SHD, 100 tokens, relative position bias off: no clear difference between F and K_ms (spike keys from two input paths; not an equivalence) (reverse adoption bar B passed only; no accuracy claim) [F - K_ms -2.774 %p, energy x0.9755, H3 reading reverse bar only; per seed H3 = H1 + H2, not an independent result]

MAC counts of the new rows: all 47.0886 M (registered); K_m MAC-only energy 216.6076 uJ vs stored F mean synaptic energy 216.2536 uJ (structure of the cost part)

K_ms key activity (low-activity warning at 0.001): pass
K_ms key-LIF test firing (neuron_energy.csv, report only): 9.846 / 9.608 / 10.5 / 10.08 / 10.44 %

Report only (no verdict, bar or reading):

| comparison | per seed (%p) | mean | + / - | energy A / B |
|---|---|---|---|---|
| Km - Q0 | +1.50 / +2.25 / -5.12 / -2.39 / +0.80 | -0.592 | 3 / 2 | 0.9906x |
| Km - Q1 | -1.24 / +3.09 / -5.48 / -0.27 / +0.93 | -0.592 | 2 / 3 | 0.9005x |
| Km - Q2 | -0.88 / +1.41 / -5.92 / -3.14 / -0.13 | -1.731 | 1 / 4 | 0.8998x |
| Km - L | -4.06 / +2.12 / -3.18 / -2.25 / -0.53 | -1.581 | 1 / 4 | 1.0240x |
| Km - D | +12.63 / +12.68 / +0.88 / +5.39 / +12.15 | +8.746 | 5 / 0 | 1.2606x |
| Km - S | +10.03 / +15.28 / +4.51 / +9.94 / +8.57 | +9.664 | 5 / 0 | 1.0234x |
| Kms - Q0 | +2.16 / +1.63 / -4.86 / +0.35 / +4.95 | +0.848 | 4 / 1 | 0.9906x |
| Kms - Q1 | -0.57 / +2.47 / -5.21 / +2.47 / +5.08 | +0.848 | 3 / 2 | 0.9005x |
| Kms - Q2 | -0.22 / +0.80 / -5.65 / -0.40 / +4.02 | -0.292 | 2 / 3 | 0.8998x |
| Kms - L | -3.40 / +1.50 / -2.92 / +0.49 / +3.62 | -0.141 | 3 / 2 | 1.0240x |
| Kms - D | +13.30 / +12.06 / +1.15 / +8.13 / +16.30 | +10.186 | 5 / 0 | 1.2606x |
| Kms - S | +10.69 / +14.66 / +4.77 / +12.68 / +12.72 | +11.104 | 5 / 0 | 1.0234x |

## report only (subsets and macro-F1; no verdict)

| comparison | per seed (%p) | mean | + / - | |
|---|---|---|---|---|
| F - Km [acc_unseen45] | +2.72 / -3.32 / +6.90 / -5.60 / -8.91 | -1.641 | 2 / 3 |  |
| F - Km [macro_f1] | +2.28 / -2.75 / +7.13 / -4.60 / -8.09 | -1.207 | 2 / 3 |  |
| Km - Kms [acc_unseen45] | -0.82 / +0.87 / +0.27 / -2.17 / -4.46 | -1.261 | 2 / 3 |  |
| Km - Kms [macro_f1] | -0.70 / +0.64 / -0.78 / -2.47 / -4.43 | -1.546 | 1 / 4 |  |
| F - Kms [acc_unseen45] | +1.90 / -2.45 / +7.17 / -7.77 / -13.37 | -2.902 | 2 / 3 |  |
| F - Kms [macro_f1] | +1.58 / -2.11 / +6.35 / -7.07 / -12.51 | -2.754 | 2 / 3 |  |

## cells (5-seed means)

| cond | acc % per seed | acc % | speakers 4 / 5 | syn uJ | MAC M | AC M | total uJ | Neocortex firing | Hippocampus firing | params | best epochs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| F | 83.66 / 83.61 / 84.58 / 77.03 / 74.91 | 80.76 | 78.12 | 216.25 | 45.5270 | 7.5880 | 223.58 | 0.1669 | 0.1386 | 390144 / 300544 | [42, 32, 38, 19, 13] |
| Km | 81.45 / 85.95 / 78.31 / 81.49 / 83.26 | 82.09 | 79.76 | 221.69 | 47.0886 | 5.6505 | 228.43 | 0.1589 | 0.1523 | 390144 / 300544 | [25, 30, 15, 12, 25] |
| Kms | 82.11 / 85.34 / 78.58 / 84.23 / 87.41 | 83.53 | 81.02 | 221.69 | 47.0886 | 5.6456 | 229.02 | 0.1666 | 0.1397 | 390144 / 300544 | [29, 29, 14, 42, 37] |
| Q0 | 79.95 / 83.70 / 83.44 / 83.88 / 82.46 | 82.69 | 80.37 | 223.79 | 47.1654 | 7.5841 | 231.10 | 0.1391 | 0.1370 | 406528 / 316928 | [25, 34, 49, 42, 27] |
| Q1 | 82.69 / 82.86 / 83.79 / 81.76 / 82.33 | 82.69 | 80.52 | 246.18 | 52.0806 | 7.3462 | 253.48 | 0.1308 | 0.1335 | 455680 / 366080 | [18, 34, 30, 19, 22] |
| Q2 | 82.33 / 84.54 / 84.23 / 84.63 / 83.39 | 83.83 | 81.63 | 246.37 | 52.0806 | 7.5580 | 254.30 | 0.1263 | 0.1342 | 455680 / 366080 | [22, 21, 19, 42, 22] |
| L | 85.51 / 83.83 / 81.49 / 83.75 / 83.79 | 83.67 | 81.21 | 216.49 | 45.5526 | 7.7204 | 223.83 | 0.1386 | 0.1443 | 390400 / 300800 | [26, 21, 19, 25, 15] |
| D | 68.82 / 73.28 / 77.43 / 76.10 / 71.11 | 73.35 | 70.68 | 175.86 | 36.5670 | 8.5061 | 180.92 |  | 0.1323 | 192256 / 192256 | [15, 31, 49, 19, 18] |
| S | 71.42 / 70.67 / 73.81 / 71.55 / 74.69 | 72.43 | 68.55 | 216.62 | 45.5270 | 7.9918 | 223.98 | 0.1119 | 0.1533 | 390144 / 300544 | [20, 25, 39, 15, 19] |

Attention products (report only; not in syops; estimates of the non-zero products over the T_h steps, not the dense GPU operation count): F (stored qa30 mean) 0.7239 uJ (additions); Km 23.8994 uJ as run / 6.2354 uJ once per token pair (graded x graded MACs at 4.6 pJ; q and k are the same at every step); Kms 0.7421 uJ (additions at 0.9 pJ; its key spikes differ between steps: no once value)
(syops + attention) / F: Km x1.1319 as run, x1.0505 once; Kms x1.0251

Energy: syops synaptic estimate (0.9 pJ AC, 4.6 pJ MAC); K_m / K_ms add k_linear on the real-valued membrane once per token (MAC) and drop it on the hippocampus spikes (AC); q k^T and A v are not counted by syops.

flags: none
