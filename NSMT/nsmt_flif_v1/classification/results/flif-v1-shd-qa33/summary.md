# qa33 SHD judge (parts A T_h 1 / 2, B relative position bias, C causal mask)

sha f543121da (exp/nsmt-flif-neo-20261224-qa33-prereg); code = e6169f471 + the registered change; gate re-checked (2 rows, 35 fields, both run folders); artifacts verified (40 new runs); weight list 329 files (168 SHD) re-hashed; stored qa30 rows sha256 2da96542e1ea; key = official test accuracy (exact counts / 2,264, %p); tested weights = checkpoint.pth

| comparison A - B | per seed (%p; 42 / 7 / 2026 / 123 / 1024) | mean | + / - | verdict | energy A / B | bar A | bar B | reading |
|---|---|---|---|---|---|---|---|---|
| A1 F4 - F1 | +4.37 / +8.79 / +0.88 / -5.48 / -6.49 | +0.415 | 3 / 2 | no clear difference | 2.5298x | below | below | not shown |
| A2 F4 - F2 | +2.34 / +9.01 / +1.06 / -6.40 / -10.03 | -0.804 | 3 / 2 | no clear difference | 1.6749x | below | pass | reverse bar only |
| A3 D4 - D1 | -4.73 / +0.97 / +4.02 / +3.49 / +0.18 | +0.786 | 4 / 1 | better | 4.0230x | below | below | shown |
| A4 D4 - D2 | -5.17 / +0.62 / +1.68 / -0.18 / -2.25 | -1.060 | 2 / 3 | no clear difference | 2.0045x | below | pass | reverse bar only |
| A5 F1 - D1 | +5.74 / +2.52 / +10.29 / +9.89 / +10.47 | +7.783 | 5 / 0 | better | 1.9555x | below | below | shown |
| A6 F2 - D2 | +7.33 / +1.94 / +7.77 / +7.16 / +11.57 | +7.155 | 5 / 0 | better | 1.4717x | pass | below | shown |
| A7 (F1 - D1) - (F4 - D4) | -9.10 / -7.82 / +3.14 / +8.97 / +6.67 | +0.371 | 3 / 2 | no clear difference | (inter) | |  | not shown |
| A8 (F2 - D2) - (F4 - D4) | -7.51 / -8.39 / +0.62 / +6.23 / +7.77 | -0.256 | 3 / 2 | no clear difference | (inter) | |  | not shown |
| B1 Fb - Db | +2.74 / +1.02 / +1.55 / +6.27 / +10.56 | +4.426 | 5 / 0 | better | 1.2235x | pass | below | shown |
| B2 F4 - Db | +2.25 / +2.74 / +0.53 / -4.90 / +1.59 | +0.442 | 4 / 1 | no clear difference | 1.2232x | pass | below | bar only |
| B3 Db - D4 | +12.59 / +7.60 / +6.63 / +5.83 / +2.21 | +6.970 | 5 / 0 | better | 1.0053x | pass | below | shown |
| B4 Fb - F4 | +0.49 / -1.72 / +1.02 / +11.17 / +8.97 | +3.984 | 4 / 1 | better | 1.0003x | pass | below | shown |
| B5 (Fb - Db) - (F4 - D4) | -12.10 / -9.32 / -5.61 / +5.34 / +6.76 | -2.986 | 2 / 3 | no clear difference | (inter) | |  | not shown |
| C1 F4 - Dc | +9.23 / +2.56 / +13.07 / -2.39 / -4.15 | +3.666 | 3 / 2 | no clear difference | 1.2268x | pass | below | bar only |
| C2 Dc - D4 | +5.61 / +7.77 / -5.92 / +3.31 / +7.95 | +3.746 | 4 / 1 | better | 1.0023x | pass | below | shown |
| C3 Fc - F4 | -9.05 / -1.86 / -2.08 / +5.61 / +10.73 | +0.671 | 2 / 3 | no clear difference | 1.0002x | pass | below | bar only |
| C4 Fc - Dc | +0.18 / +0.71 / +11.00 / +3.22 / +6.58 | +4.337 | 5 / 0 | better | 1.2270x | pass | below | shown |
| C5 (Fc - F4) - (Dc - D4) | -14.66 / -9.63 / +3.84 / +2.30 / +2.78 | -3.074 | 3 / 2 | no clear difference | (inter) | |  | not shown |
| A9 F2 - F1 | +2.03 / -0.22 / -0.18 / +0.93 / +3.53 | +1.219 | 3 / 2 | no clear difference | 1.5104x | below | below | not shown |
| A10 D2 - D1 | +0.44 / +0.35 / +2.34 / +3.67 / +2.43 | +1.846 | 5 / 0 | better | 2.0070x | below | below | shown |

## registered labels

- rep_label: **not shown** — SHD, 100 tokens, bias off: no clear difference between F at T_h 4 and T_h 1 (not an equivalence) [A1 F4 - F1 +0.415 %p (3 seeds positive, 2 negative of 5), verdict no clear difference, reading not shown, energy A / B x2.5298, bar A below, bar B below; A2 F4 - F2 -0.804 %p (3 seeds positive, 2 negative of 5), verdict no clear difference, reading reverse bar only, energy A / B x1.6749, bar A below, bar B pass; A3 D4 - D1 +0.786 %p (4 seeds positive, 1 negative of 5), verdict better, reading shown, energy A / B x4.0230, bar A below, bar B below; A4 D4 - D2 -1.060 %p (2 seeds positive, 3 negative of 5), verdict no clear difference, reading reverse bar only, energy A / B x2.0045, bar A below, bar B pass; A9 F2 - F1 +1.219 %p (3 seeds positive, 2 negative of 5), verdict no clear difference, reading not shown, energy A / B x1.5104, bar A below, bar B below; A10 D2 - D1 +1.846 %p (5 seeds positive, 0 negative of 5), verdict better, reading shown, energy A / B x2.0070, bar A below, bar B below; A9 / A10 are readings only (no label)]
- th1_cost_label: **supported** — SHD, 100 tokens, bias off: F at T_h 1 is cheaper than F at T_h 4 in estimated synaptic energy without a clear accuracy loss (not an equivalence, non-inferiority or significance claim; one comparison on one task, a single fixed test set; the observed mean, the seed signs and both bars stand beside) [A1 F4 - F1 +0.415 %p (3 seeds positive, 2 negative of 5), verdict no clear difference, reading not shown, energy A / B x2.5298, bar A below, bar B below; syops synaptic energy E(F1) / E(F4) x0.3953 (corners 0.3953 / 0.3953); bar A = T_h 4 >= +0.1 %p at <= 1.5x energy, bar B = T_h 1 >= +0.1 %p at <= 1.5x energy; attention products are not in syops (report only)]
- th2_cost_label: **supported** — SHD, 100 tokens, bias off: F at T_h 2 is cheaper than F at T_h 4 in estimated synaptic energy without a clear accuracy loss (not an equivalence, non-inferiority or significance claim; one comparison on one task, a single fixed test set; the observed mean, the seed signs and both bars stand beside) [A2 F4 - F2 -0.804 %p (3 seeds positive, 2 negative of 5), verdict no clear difference, reading reverse bar only, energy A / B x1.6749, bar A below, bar B pass; syops synaptic energy E(F2) / E(F4) x0.5971 (corners 0.5971 / 0.5971); bar A = T_h 4 >= +0.1 %p at <= 1.5x energy, bar B = T_h 2 >= +0.1 %p at <= 1.5x energy; attention products are not in syops (report only)]
- split_label: **not shown** — SHD, 100 tokens, bias off: not shown: no clear change of F's gap over D between T_h 1 and T_h 4 (A7; not an equivalence) [A7 (F1 - D1) - (F4 - D4) +0.371 %p (3 seeds positive, 2 negative of 5), verdict no clear difference, reading not shown; beside: A5 F1 - D1 +7.783 %p (5 seeds positive, 0 negative of 5), verdict better, reading shown, energy A / B x1.9555, bar A below, bar B below; A8 (F2 - D2) - (F4 - D4) -0.256 %p (3 seeds positive, 2 negative of 5), verdict no clear difference, reading not shown]
- bias_label: **shown** — SHD, 100 tokens, relative position bias on: F is clearly better than D (Fb - Db) [B1 Fb - Db +4.426 %p (5 seeds positive, 0 negative of 5), verdict better, reading shown, energy A / B x1.2235, bar A pass, bar B below; beside: B2 F4 - Db +0.442 %p (4 seeds positive, 1 negative of 5), verdict no clear difference, reading bar only, energy A / B x1.2232, bar A pass, bar B below; B3 Db - D4 +6.970 %p (5 seeds positive, 0 negative of 5), verdict better, reading shown, energy A / B x1.0053, bar A pass, bar B below; B4 Fb - F4 +3.984 %p (4 seeds positive, 1 negative of 5), verdict better, reading shown, energy A / B x1.0003, bar A pass, bar B below; B5 (Fb - Db) - (F4 - D4) -2.986 %p (2 seeds positive, 3 negative of 5), verdict no clear difference, reading not shown; change of F's gap over D with the bias (B5 = B1 - (F4 - D4)): B5 not shown -> no clear change (not an equivalence); a smaller gap is claimed only when B5 is 'reversed' (a registered interaction), never from a 'not shown' pair; which side moved: B3 (D with - without the bias) and B4 (F with - without), read separately]
- causal_label: **not shown** — SHD, 100 tokens, bias off: no clear difference between F (no mask) and D with the causal mask (Dc) (not an equivalence) (adoption bar A passed only; no accuracy claim) [C1 F4 - Dc +3.666 %p (3 seeds positive, 2 negative of 5), verdict no clear difference, reading bar only, energy A / B x1.2268, bar A pass, bar B below; beside: C2 Dc - D4 +3.746 %p (4 seeds positive, 1 negative of 5), verdict better, reading shown, energy A / B x1.0023, bar A pass, bar B below; C3 Fc - F4 +0.671 %p (2 seeds positive, 3 negative of 5), verdict no clear difference, reading bar only, energy A / B x1.0002, bar A pass, bar B below; C4 Fc - Dc +4.337 %p (5 seeds positive, 0 negative of 5), verdict better, reading shown, energy A / B x1.2270, bar A pass, bar B below; C5 (Fc - F4) - (Dc - D4) -3.074 %p (3 seeds positive, 2 negative of 5), verdict no clear difference, reading not shown; change of F's gap over D when both use the mask (C5 = C4 - (F4 - D4)): C5 not shown -> no clear change (not an equivalence); a smaller gap is claimed only when C5 is 'reversed' (a registered interaction), never from a 'not shown' pair; for C1 itself C1 - (F4 - D4) = -C2 (D's own mask effect); which side moved: C2 (D with - without the mask) and C3 (F with - without), read separately]

## report only (no verdict)

| condition / twin | mean syn energy ratio | corners |
|---|---|---|
| F1 / F4 | 0.3953 | 0.3953 / 0.3953 |
| F2 / F4 | 0.5971 | 0.5971 / 0.5971 |
| Fb / F4 | 1.0003 | 1.0003 / 1.0003 |
| Fc / F4 | 1.0002 | 1.0002 / 1.0002 |
| D1 / D4 | 0.2486 | 0.2486 / 0.2486 |
| D2 / D4 | 0.4989 | 0.4989 / 0.4989 |
| Db / D4 | 1.0053 | 1.0053 / 1.0053 |
| Dc / D4 | 1.0023 | 1.0023 / 1.0023 |

| cond | acc % per seed | acc % | syn uJ | MAC M per seed (registered) | rho_hippo per seed | params |
|---|---|---|---|---|---|---|
| F4 | 83.66 / 83.61 / 84.58 / 77.03 / 74.91 | 80.76 | 216.25 | 45.5270 / 45.5270 / 45.5270 / 45.5270 / 45.5270 (45.5270) | 0.1452 / 0.1400 / 0.1454 / 0.1355 / 0.1269 | 390144 / 300544 |
| D4 | 68.82 / 73.28 / 77.43 / 76.10 / 71.11 | 73.35 | 175.86 | 36.5670 / 36.5670 / 36.5670 / 36.5670 / 36.5670 (36.5670) | 0.1264 / 0.1361 / 0.1347 / 0.1335 / 0.1308 | 192256 / 192256 |
| F1 | 79.28 / 74.82 / 83.70 / 82.51 / 81.40 | 80.34 | 85.48 | 18.1786 / 18.1786 / 18.1786 / 18.1786 / 18.1786 (18.1786) | 0.1072 / 0.1049 / 0.1059 / 0.1077 / 0.1113 | 390144 / 300544 |
| F2 | 81.32 / 74.60 / 83.52 / 83.44 / 84.94 | 81.56 | 129.12 | 27.2947 / 27.2947 / 27.2947 / 27.2947 / 27.2947 (27.2947) | 0.1301 / 0.1278 / 0.1318 / 0.1330 / 0.1293 | 390144 / 300544 |
| D1 | 73.54 / 72.31 / 73.41 / 72.61 / 70.94 | 72.56 | 43.71 | 9.1418 / 9.1418 / 9.1418 / 9.1418 / 9.1418 (9.1418) | 0.1132 / 0.1108 / 0.0984 / 0.1114 / 0.0950 | 192256 / 192256 |
| D2 | 73.98 / 72.66 / 75.75 / 76.28 / 73.37 | 74.41 | 87.73 | 18.2835 / 18.2835 / 18.2835 / 18.2835 / 18.2835 (18.2835) | 0.1300 / 0.1175 / 0.1139 / 0.1232 / 0.1164 | 192256 / 192256 |
| Fb | 84.14 / 81.89 / 85.60 / 88.21 / 83.88 | 84.74 | 216.31 | 45.5270 / 45.5270 / 45.5270 / 45.5270 / 45.5270 (45.5270) | 0.1442 / 0.1362 / 0.1381 / 0.1407 / 0.1417 | 391736 / 302136 |
| Db | 81.40 / 80.87 / 84.05 / 81.93 / 73.32 | 80.32 | 176.79 | 36.5670 / 36.5670 / 36.5670 / 36.5670 / 36.5670 (36.5670) | 0.1623 / 0.1502 / 0.1518 / 0.1538 / 0.1396 | 193848 / 193848 |
| Fc | 74.60 / 81.76 / 82.51 / 82.64 / 85.64 | 81.43 | 216.29 | 45.5270 / 45.5270 / 45.5270 / 45.5270 / 45.5270 (45.5270) | 0.1297 / 0.1398 / 0.1390 / 0.1321 / 0.1329 | 390144 / 300544 |
| Dc | 74.43 / 81.05 / 71.51 / 79.42 / 79.06 | 77.09 | 176.27 | 36.5670 / 36.5670 / 36.5670 / 36.5670 / 36.5670 (36.5670) | 0.1359 / 0.1438 / 0.1355 / 0.1425 / 0.1389 | 192256 / 192256 |

Energy: syops synaptic estimate (0.9 pJ AC, 4.6 pJ MAC); q k^T and A v are not counted by syops (attn_ops.csv, report only; under the causal mask the q k^T count is of the full product). Interaction rows carry the 5-seed verdict only.

flags: none
