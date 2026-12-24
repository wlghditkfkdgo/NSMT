# qa35 SHD judge (dendrite proposal stage 2: soma-free Neocortex S2 / S2q vs Q1 / F)

sha 81f03ddc9 (exp/nsmt-flif-neo-20261224-qa35-prereg); code = f543121da + the registered change; gate re-checked (1 row, 35 fields); artifacts verified (10 new runs, manifest.json); weight list 44 files re-hashed; stored qa30 rows sha256 2da96542e1ea, qa31 rows 4b4f4b18ca94; key = official test accuracy (%p); tested weights = checkpoint.pth (the first best speaker-9 validation epoch)

| comparison | per seed (%p) | mean | + / - | accuracy verdict | energy A / B | bar A | bar B | reading |
|---|---|---|---|---|---|---|---|---|
| G1  S2 - Q1 | -7.55 / -0.80 / -2.43 / +2.03 / -2.61 | -2.270 | 1 / 4 | worse | 1.0023x | below | pass | reversed |
| G2  S2 - F | -8.52 / -1.55 / -3.22 / +6.76 / +4.81 | -0.345 | 2 / 3 | no clear difference | 1.1410x | below | pass | reverse bar only |
| G3  S2 - S2q | -5.65 / +1.46 / +7.07 / +2.56 / +4.81 | +2.049 | 4 / 1 | better | 0.9998x | pass | below | shown |

## registered labels

- G1 soma label (S2 - Q1): SHD, 100 tokens, relative position bias off: the soma-kept branch-state readout (Q1) is clearly better than the soma-free Neocortex (S2); the same parameter count (455,680 / 366,080 used) and query projection form (BN(Linear(4D, D)), graded); Q1 keeps the non-resetting branches and the soma (its query reads the last site's branch states only), S2 has self-firing, resetting branches: the branch dynamics and reset, the 4 spike streams through the shared W_i, per-branch BN and the removal of the soma and its mixing change together (not a single-factor test); S2 runs the sequential loop, Q1 the linear recurrence (an implementation path, not the same arithmetic as S2) [S2 - Q1 -2.270 %p, energy x1.0023, reading reversed; activity S2 pass]
- G2 reference label (S2 - F): SHD, 100 tokens, relative position bias off: no clear difference between the soma-free Neocortex (S2) and the reference F (not an equivalence) (reverse adoption bar B passed only; no accuracy claim); S2 has +65,536 parameters vs F [S2 - F -0.345 %p, energy x1.1410, reading reverse bar only; activity S2 pass]
- G3 spike label (S2 - S2q, positive = graded better): SHD, 100 tokens, relative position bias off: on the soma-free Neocortex the graded query (S2) is clearly better than the same query through a query LIF (S2q); same parameters (the query LIF has none) [S2 - S2q +2.049 %p, energy x0.9998, reading shown; activity S2 pass, S2q pass]

MAC counts: every new row 52.2342 M (registered; stored F 45.5270, Q1 52.0806)

activity (registered, test firing in [0.001, 0.5]): S2 pass, S2q pass
- S2 test firing (%), seeds 42 / 7 / 2026 / 123 / 1024: encoding_neo.emb_lif 2.19 / 2.61 / 2.12 / 2.08 / 2.71; time_block.Mem.0.lif 1.03 / 1.17 / 0.971 / 0.952 / 0.848; time_block.Mem.1.lif 1.58 / 1.94 / 1.66 / 1.64 / 1.61
- S2q test firing (%), seeds 42 / 7 / 2026 / 123 / 1024: encoding_neo.emb_lif 2.77 / 2.94 / 2.14 / 2.14 / 1.93; time_block.Mem.0.lif 1.23 / 1.25 / 1.02 / 0.942 / 0.832; time_block.Mem.1.lif 1.56 / 1.67 / 1.42 / 1.33 / 1.33; data_block.0.ssa.q_lif.neuron 14.2 / 15.6 / 14.3 / 16 / 14.2

Report only (no verdict, bar or reading):

| comparison | per seed (%p) | mean | + / - | energy A / B |
|---|---|---|---|---|
| S2 - Q0 | -4.81 / -1.63 / -2.08 / -0.09 / -2.74 | -2.270 | 0 / 5 | 1.1026x |
| S2q - Q2 | -1.55 / -3.93 / -9.94 / -3.40 / -8.48 | -5.459 | 0 / 5 | 1.0017x |
| S2q - F | -2.87 / -3.00 / -10.29 / +4.20 / +0.00 | -2.394 | 1 / 3 | 1.1412x |
| S2q - Q1 | -1.90 / -2.25 / -9.50 / -0.53 / -7.42 | -4.320 | 0 / 5 | 1.0025x |
| S2 - D | +6.32 / +8.79 / +3.93 / +7.69 / +8.61 | +7.067 | 5 / 0 | 1.4030x |
| S2 - L | -10.38 / -1.77 / -0.13 / +0.04 / -4.06 | -3.260 | 1 / 4 | 1.1397x |
| Q1 - F | -0.97 / -0.75 / -0.80 / +4.73 / +7.42 | +1.926 | 2 / 3 | 1.1384x |

Report-only interaction (S2 - S2q) - (Q1 - Q2) (how much the query-LIF gap differs between the soma-free network and the stage-1 readout; no verdict): per seed -6.007 / +3.136 / +7.509 / +5.433 / +5.875 %p, mean +3.189 %p, > 0 / < 0 / n 4 / 1 / 5.

## report only (subsets and macro-F1; no verdict)

| comparison | per seed (%p) | mean | + / - | |
|---|---|---|---|---|
| S2 - Q1 [acc_unseen45] | -9.13 / -0.71 / -2.50 / +2.12 / -2.72 | -2.587 | 1 / 4 |  |
| S2 - Q1 [macro_f1] | -7.60 / -0.31 / -1.86 / +2.22 / -2.28 | -1.964 | 1 / 4 |  |
| S2 - F [acc_unseen45] | -9.62 / -1.41 / -2.83 / +8.10 / +4.84 | -0.185 | 2 / 3 |  |
| S2 - F [macro_f1] | -8.37 / -1.10 / -2.93 / +6.86 / +4.73 | -0.161 | 2 / 3 |  |
| S2 - S2q [acc_unseen45] | -6.47 / +1.14 / +8.86 / +2.83 / +4.84 | +2.239 | 4 / 1 |  |
| S2 - S2q [macro_f1] | -5.36 / +1.77 / +8.59 / +2.25 / +5.15 | +2.483 | 4 / 1 |  |

## cells (5-seed means)

| cond | acc % per seed | acc % | speakers 4 / 5 | syn uJ | MAC M | AC M | total uJ | Neocortex firing | Hippocampus firing | params | best epochs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| F | 83.66 / 83.61 / 84.58 / 77.03 / 74.91 | 80.76 | 78.12 | 216.25 | 45.5270 | 7.5880 | 223.58 | 0.1669 | 0.1386 | 390144 / 300544 | [42, 32, 38, 19, 13] |
| Q1 | 82.69 / 82.86 / 83.79 / 81.76 / 82.33 | 82.69 | 80.52 | 246.18 | 52.0806 | 7.3462 | 253.48 | 0.1308 | 0.1335 | 455680 / 366080 | [18, 34, 30, 19, 22] |
| S2 | 75.13 / 82.07 / 81.36 / 83.79 / 79.73 | 80.42 | 77.93 | 246.74 | 52.2342 | 7.1839 | 252.87 | 0.0167 | 0.1295 | 455680 / 366080 | [25, 26, 24, 42, 28] |
| S2q | 80.79 / 80.61 / 74.29 / 81.23 / 74.91 | 78.37 | 75.70 | 246.80 | 52.2342 | 7.2417 | 253.57 | 0.0163 | 0.1345 | 455680 / 366080 | [37, 23, 19, 25, 12] |
| Q0 | 79.95 / 83.70 / 83.44 / 83.88 / 82.46 | 82.69 | 80.37 | 223.79 | 47.1654 | 7.5841 | 231.10 | 0.1391 | 0.1370 | 406528 / 316928 | [25, 34, 49, 42, 27] |
| Q2 | 82.33 / 84.54 / 84.23 / 84.63 / 83.39 | 83.83 | 81.63 | 246.37 | 52.0806 | 7.5580 | 254.30 | 0.1263 | 0.1342 | 455680 / 366080 | [22, 21, 19, 42, 22] |
| L | 85.51 / 83.83 / 81.49 / 83.75 / 83.79 | 83.67 | 81.21 | 216.49 | 45.5526 | 7.7204 | 223.83 | 0.1386 | 0.1443 | 390400 / 300800 | [26, 21, 19, 25, 15] |
| D | 68.82 / 73.28 / 77.43 / 76.10 / 71.11 | 73.35 | 70.68 | 175.86 | 36.5670 | 8.5061 | 180.92 |  | 0.1323 | 192256 / 192256 | [15, 31, 49, 19, 18] |
| S | 71.42 / 70.67 / 73.81 / 71.55 / 74.69 | 72.43 | 68.55 | 216.62 | 45.5270 | 7.9918 | 223.98 | 0.1119 | 0.1533 | 390144 / 300544 | [20, 25, 39, 15, 19] |

Per-branch firing at the tested epoch (report only; diag.csv, the first 256 validation samples; 5-seed means, tau 4 / 8 / 16 / 32; silent = units that never fire):
- S2 encoding_neo.emb_lif: 7.49 / 3.36 / 1.41 / 0.489 %, silent 14.8 %
- S2 time_block.Mem.0.lif: 2.43 / 0.827 / 0.373 / 0.224 %, silent 12.5 %
- S2 time_block.Mem.1.lif: 4.47 / 1.49 / 0.769 / 0.438 %, silent 6.09 %
- S2q encoding_neo.emb_lif: 8.02 / 3.63 / 1.54 / 0.547 %, silent 14.6 %
- S2q time_block.Mem.0.lif: 2.41 / 0.827 / 0.389 / 0.24 %, silent 11.4 %
- S2q time_block.Mem.1.lif: 3.41 / 1.11 / 0.653 / 0.427 %, silent 6.56 %

W_q branch-block weight shares (tau 4 / 8 / 16 / 32; checkpoint.pth; report only, a weight-size description, not a utility measure; Codex BX-15):
- S2 seed 42: 0.216 / 0.195 / 0.266 / 0.323
- S2 seed 7: 0.221 / 0.193 / 0.243 / 0.343
- S2 seed 2026: 0.212 / 0.192 / 0.290 / 0.307
- S2 seed 123: 0.226 / 0.192 / 0.255 / 0.327
- S2 seed 1024: 0.206 / 0.187 / 0.280 / 0.327
- S2q seed 42: 0.184 / 0.185 / 0.266 / 0.366
- S2q seed 7: 0.196 / 0.187 / 0.264 / 0.353
- S2q seed 2026: 0.197 / 0.190 / 0.263 / 0.350
- S2q seed 123: 0.190 / 0.188 / 0.281 / 0.341
- S2q seed 1024: 0.206 / 0.191 / 0.275 / 0.328

Attention products (report only; not in syops; estimates of the non-zero products over the T_h steps, not the dense GPU operation count; binary keys = additions at 0.9 pJ): F (stored qa30 mean) 0.7239 uJ; S2 0.7504 uJ; S2q 0.2075 uJ
(syops + attention) / F: S2 x1.1406; S2q x1.1384

Energy: syops synaptic estimate (0.9 pJ AC, 4.6 pJ MAC); the soma-free sites are counted as 4 D LIF units each by the neuron recorder; q k^T and A v are not counted by syops. Time and memory (the user's stated reason) are measured separately (qa35_efficiency.py), not here.

flags: none
