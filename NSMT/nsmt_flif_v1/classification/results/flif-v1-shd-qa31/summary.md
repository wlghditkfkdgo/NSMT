# qa31 SHD judge (dendrite proposal stage 1: query readouts Q0 / Q1 / Q2)

sha a35181d8b; gate re-checked (1 row, 35 fields); artifacts verified (15 new runs, manifest.json); stored qa30 rows sha256 2da96542e1ea; key = official test accuracy (%p); tested weights = checkpoint.pth (the first best speaker-9 validation epoch)

| comparison | per seed (%p) | mean | + / - | accuracy verdict | energy A / B | bar A | bar B | reading |
|---|---|---|---|---|---|---|---|---|
| G1  Q1 - Q0 | +2.74 / -0.84 / +0.35 / -2.12 / -0.13 | +0.000 | 2 / 3 | no clear difference | 1.100x | below | below | not shown |
| G2  Q1 - Q2 | +0.35 / -1.68 / -0.44 / -2.87 / -1.06 | -1.140 | 1 / 4 | worse | 0.999x | below | pass | reversed |
| G3  Q1 - F | -0.97 / -0.75 / -0.80 / +4.73 / +7.42 | +1.926 | 2 / 3 | no clear difference | 1.138x | pass | below | bar only |
| G4  Q0 - F | -3.71 / +0.09 / -1.15 / +6.85 / +7.55 | +1.926 | 3 / 2 | no clear difference | 1.035x | pass | below | bar only |

Report only (no verdict, bar or reading; Codex BN P2-5):

| comparison | per seed (%p) | mean | + / - | energy A / B |
|---|---|---|---|---|
| Q2 - F | -1.33 / +0.93 / -0.35 / +7.60 / +8.48 | +3.065 | 3 / 2 | 1.139x |
| Q1 - L | -2.83 / -0.97 / +2.30 / -1.99 / -1.46 | -0.989 | 1 / 4 | 1.137x |
| Q1 - D | +13.87 / +9.58 / +6.36 / +5.65 / +11.22 | +9.337 | 5 / 0 | 1.400x |

## registered labels

- branch_label: SHD, 100 tokens, relative position bias off: no clear difference between the branch-state query (Q1) and the soma-membrane query (Q0) (not an equivalence); Q1 reads 4 D values per unit through W1 (+49,152 parameters vs W0): input information, projection capacity and the use of the last soma's integration / reset path change together (the last soma is not on Q1's task-loss path); not a test of stage 2 [Q1 - Q0 +0.000 %p, energy x1.100]
- spike_label: SHD, 100 tokens, relative position bias off: in stage 1 (soma kept), adding the query LIF (Q2) gave a clearly higher accuracy than the graded query (Q1); same parameters (the query LIF has none); Q2 query firing at the tested epoch 12.44 / 13.83 / 15.02 / 15.79 / 15.42 % (activity pass) [Q1 - Q2 -1.140 %p, energy x0.999, G2 reading reversed]
- reference_label: SHD, 100 tokens, relative position bias off: no clear difference between the branch-state query model (Q1) and the reference F (adoption bar A passed only; no accuracy claim); Q0 - F (a learned projection on the soma membrane): bar only [+1.926 %p]; G3 = G1 + G4 seed by seed (not independent evidence); Q1 has +65,536 parameters vs F [Q1 - F +1.926 %p, energy x1.138]

Q2 query activity (low-activity warning at 0.001): pass

## report only (subsets and macro-F1; no verdict)

| comparison | per seed (%p) | mean | + / - | |
|---|---|---|---|---|
| Q1 - Q0 [acc_unseen45] | +3.80 / -1.30 / +0.65 / -2.07 / -0.33 | +0.152 | 2 / 3 |  |
| Q1 - Q0 [macro_f1] | +2.99 / -0.94 / +0.03 / -2.31 / -0.21 | -0.088 | 2 / 3 |  |
| Q1 - Q2 [acc_unseen45] | +1.03 / -2.01 / -0.65 / -2.72 / -1.20 | -1.109 | 1 / 4 |  |
| Q1 - Q2 [macro_f1] | +0.70 / -2.06 / -0.67 / -2.96 / -1.36 | -1.270 | 1 / 4 |  |
| Q1 - F [acc_unseen45] | -0.49 / -0.71 / -0.33 / +5.98 / +7.55 | +2.402 | 2 / 3 |  |
| Q1 - F [macro_f1] | -0.77 / -0.79 / -1.07 / +4.64 / +7.01 | +1.803 | 2 / 3 |  |
| Q0 - F [acc_unseen45] | -4.29 / +0.60 / -0.98 / +8.04 / +7.88 | +2.250 | 3 / 2 |  |
| Q0 - F [macro_f1] | -3.76 / +0.15 / -1.11 / +6.96 / +7.22 | +1.891 | 3 / 2 |  |

## cells (5-seed means)

| cond | acc % per seed | acc % | speakers 4 / 5 | syn uJ | total uJ | Neocortex firing | Hippocampus firing | params | best epochs |
|---|---|---|---|---|---|---|---|---|---|
| F | 83.66 / 83.61 / 84.58 / 77.03 / 74.91 | 80.76 | 78.12 | 216.3 | 223.6 | 0.1669 | 0.1386 | 390144 / 300544 | [42, 32, 38, 19, 13] |
| L | 85.51 / 83.83 / 81.49 / 83.75 / 83.79 | 83.67 | 81.21 | 216.5 | 223.8 | 0.1386 | 0.1443 | 390400 / 300800 | [26, 21, 19, 25, 15] |
| D | 68.82 / 73.28 / 77.43 / 76.10 / 71.11 | 73.35 | 70.68 | 175.9 | 180.9 |  | 0.1323 | 192256 / 192256 | [15, 31, 49, 19, 18] |
| Q0 | 79.95 / 83.70 / 83.44 / 83.88 / 82.46 | 82.69 | 80.37 | 223.8 | 231.1 | 0.1391 | 0.1370 | 406528 / 316928 | [25, 34, 49, 42, 27] |
| Q1 | 82.69 / 82.86 / 83.79 / 81.76 / 82.33 | 82.69 | 80.52 | 246.2 | 253.5 | 0.1308 | 0.1335 | 455680 / 366080 | [18, 34, 30, 19, 22] |
| Q2 | 82.33 / 84.54 / 84.23 / 84.63 / 83.39 | 83.83 | 81.63 | 246.4 | 254.3 | 0.1263 | 0.1342 | 455680 / 366080 | [22, 21, 19, 42, 22] |

W1 branch-block weight shares (tau 4 / 8 / 16 / 32; report only, a weight-size description of the tested weights):
- Q1 seed 42: 0.191 / 0.180 / 0.248 / 0.381
- Q1 seed 7: 0.183 / 0.169 / 0.242 / 0.406
- Q1 seed 2026: 0.180 / 0.167 / 0.245 / 0.409
- Q1 seed 123: 0.187 / 0.165 / 0.242 / 0.406
- Q1 seed 1024: 0.200 / 0.174 / 0.240 / 0.386
- Q2 seed 42: 0.197 / 0.172 / 0.247 / 0.384
- Q2 seed 7: 0.193 / 0.172 / 0.238 / 0.398
- Q2 seed 2026: 0.192 / 0.167 / 0.248 / 0.393
- Q2 seed 123: 0.189 / 0.161 / 0.242 / 0.408
- Q2 seed 1024: 0.197 / 0.171 / 0.243 / 0.389

Energy: syops synaptic estimate (0.9 pJ AC, 4.6 pJ MAC); q k^T and A v are not counted; the query Linear of Q0 / Q1 / Q2 reads real-valued membranes (MAC).

flags: none
