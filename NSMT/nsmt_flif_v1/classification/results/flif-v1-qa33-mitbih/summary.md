# qa33 MIT-BIH judge (parts A T_h 1 / 2 and K keys from the membrane; sha f543121da)

registered reading: exp/nsmt-flif-neo-20261224-qa33-prereg; code = e6169f471 + the registered change; 2 gates = their stored rows; 30 new rows; 32 run folders checked; weight list 329 files (160 MIT-BIH) re-hashed; DATA = the read-only snapshot /dev/shm/claude_scratch_29521dc8/qa33_data/mitbih; re-evaluation json 32 runs (max |dF1| 5.06e-07, max |d rho| 0.00e+00)

d = 100 (f1_A - f1_B) %p, f1 = last-epoch test macro-F1; energy = mean syn_energy_uJ A / B; seeds 42 / 7 / 2026 / 123 / 1024; rule |mean| >= 0.5 %p and >= 4 of 5 seeds; bar A mean >= +0.1 %p at <= 1.5x, bar B the reverse; exact rounding corners; a withheld comparison is withheld in its verdict, bars and reading (one effective result). A9 / A10: readings only.

| comparison A - B | per seed (%p) | mean | + / - | verdict | energy A / B | bar A | bar B | reading |
|---|---|---|---|---|---|---|---|---|
| A1 F4 - F1 | +1.9029 / +2.3337 / +2.0546 / +1.9513 / +0.6566 | +1.7798 | 5 / 0 | better | 3.4370x | below | below | shown |
| A2 F4 - F2 | +1.1555 / +0.9893 / +0.4802 / +0.6328 / -0.1231 | +0.6269 | 4 / 1 | better | 1.9316x | below | below | shown |
| A3 D4 - D1 | +2.3046 / +1.6943 / +0.9132 / +1.7432 / +1.6538 | +1.6618 | 5 / 0 | better | 4.8675x | below | below | shown |
| A4 D4 - D2 | +1.2505 / +0.8112 / +0.1963 / +0.4738 / -0.1508 | +0.5162 | 4 / 1 | better | 2.1690x | below | below | shown |
| A5 F1 - D1 | +0.9072 / -0.2280 / -0.5195 / +0.7798 / +1.2455 | +0.4370 | 3 / 2 | no clear difference | 1.4831x | pass | below | bar only |
| A6 F2 - D2 | +0.6005 / +0.2333 / +0.3380 / +0.8289 / +0.2206 | +0.4443 | 5 / 0 | no clear difference | 1.1759x | pass | below | bar only |
| A7 (F1 - D1) - (F4 - D4) | +0.4017 / -0.6394 / -1.1414 / -0.2081 / +0.9972 | -0.1180 | 2 / 3 | no clear difference | (inter) | | | not shown |
| A8 (F2 - D2) - (F4 - D4) | +0.0950 / -0.1781 / -0.2839 / -0.1590 / -0.0277 | -0.1107 | 1 / 4 | no clear difference | (inter) | | | not shown |
| H1 F4 - Km | +0.2825 / +0.1072 / -0.0617 / +0.0630 / -1.2130 | -0.1644 | 3 / 2 | no clear difference | 0.5509x | below | below | not shown |
| H2 Km - Kms | -0.1273 / +0.3241 / +0.1040 / +0.1514 / +0.5825 | +0.2069 | 4 / 1 | no clear difference | 1.0134x | pass | below | bar only |
| H3 F4 - Kms | +0.1552 / +0.4313 / +0.0423 / +0.2144 / -0.6305 | +0.0425 | 4 / 1 | no clear difference | 0.5582x | below | below | not shown |
| A9 F2 - F1 | +0.7474 / +1.3444 / +1.5744 / +1.3185 / +0.7797 | +1.1529 | 5 / 0 | better | 1.7793x | below | below | shown |
| A10 D2 - D1 | +1.0541 / +0.8831 / +0.7169 / +1.2694 / +1.8046 | +1.1456 | 5 / 0 | better | 2.2442x | below | below | shown |

## registered labels

- rep_label: **shown** — MIT-BIH, 11 tokens, relative position bias off: repetition helps F at the 5-seed rule (F at T_h 4 clearly above T_h 1) [A1 F4 - F1 +1.7798 %p (5 seeds positive, 0 negative of 5), verdict better, reading shown, energy A / B x3.4370, bar A below, bar B below; A2 F4 - F2 +0.6269 %p (4 seeds positive, 1 negative of 5), verdict better, reading shown, energy A / B x1.9316, bar A below, bar B below; A3 D4 - D1 +1.6618 %p (5 seeds positive, 0 negative of 5), verdict better, reading shown, energy A / B x4.8675, bar A below, bar B below; A4 D4 - D2 +0.5162 %p (4 seeds positive, 1 negative of 5), verdict better, reading shown, energy A / B x2.1690, bar A below, bar B below; A9 F2 - F1 +1.1529 %p (5 seeds positive, 0 negative of 5), verdict better, reading shown, energy A / B x1.7793, bar A below, bar B below; A10 D2 - D1 +1.1456 %p (5 seeds positive, 0 negative of 5), verdict better, reading shown, energy A / B x2.2442, bar A below, bar B below; A9 / A10 are readings only (no label)]
- th1_cost_label: **not supported (accuracy)** — MIT-BIH, 11 tokens, relative position bias off: not supported (accuracy): F at T_h 4 is clearly more accurate than at T_h 1; cost part: F at T_h 1 cheaper [A1 F4 - F1 +1.7798 %p (5 seeds positive, 0 negative of 5), verdict better, reading shown, energy A / B x3.4370, bar A below, bar B below; syops synaptic energy E(F at T_h 1) / E(F at T_h 4) x0.2910 (corners 0.2901 / 0.2918); attention products are not in syops]
- th2_cost_label: **not supported (accuracy)** — MIT-BIH, 11 tokens, relative position bias off: not supported (accuracy): F at T_h 4 is clearly more accurate than at T_h 2; cost part: F at T_h 2 cheaper [A2 F4 - F2 +0.6269 %p (4 seeds positive, 1 negative of 5), verdict better, reading shown, energy A / B x1.9316, bar A below, bar B below; syops synaptic energy E(F at T_h 2) / E(F at T_h 4) x0.5177 (corners 0.5167 / 0.5187); attention products are not in syops]
- split_label: **not shown** — MIT-BIH, 11 tokens, relative position bias off: not shown: no clear change of F's gap over D between T_h 1 and T_h 4 (A7; not an equivalence) [A7 (F1 - D1) - (F4 - D4) -0.1180 %p (2 seeds positive, 3 negative of 5), verdict no clear difference, reading not shown; beside: A5 F1 - D1 +0.4370 %p (3 seeds positive, 2 negative of 5), verdict no clear difference, reading bar only, energy A / B x1.4831, bar A pass, bar B below; A8 (F2 - D2) - (F4 - D4) -0.1107 %p (1 seeds positive, 4 negative of 5), verdict no clear difference, reading not shown]
- cost_label: **supported** — MIT-BIH, 11 tokens, relative position bias off: F (keys from the hippocampus spikes) is cheaper than K_m (graded keys from the Neocortex membrane) in estimated synaptic energy without a clear accuracy loss (not an equivalence, non-inferiority or significance claim; one comparison on one task, a single fixed test set; the observed mean, the seed signs and both bars stand beside) [H1 F4 - Km -0.1644 %p (3 seeds positive, 2 negative of 5), verdict no clear difference, reading not shown, energy A / B x0.5509, bar A below, bar B below; syops synaptic energy E(F (keys from the hippocampus spikes)) / E(K_m (graded keys from the Neocortex membrane)) x0.5509 (corners 0.5514 / 0.5503); attention products are not in syops]
- key_label: **bar only** — MIT-BIH, 11 tokens, relative position bias off: no clear difference between the graded membrane key (K_m) and a key current produced the same way through the key LIF (K_ms; separately trained models; not an equivalence) (adoption bar A passed only; no accuracy claim); same parameter count and initial values, trained separately (a key current produced the same way, not a numerically identical current); K_ms key-LIF test firing 10.89 / 10.92 / 11.69 / 8.163 / 10.65 % (neuron_energy.csv + re-evaluation; activity pass) [H2 Km - Kms +0.2069 %p (4 seeds positive, 1 negative of 5), verdict no clear difference, reading bar only, energy A / B x1.0134, bar A pass, bar B below]
- reference_label: **not shown** — MIT-BIH, 11 tokens, relative position bias off: no clear difference between F and K_ms (spike keys from two input paths; not an equivalence) [H3 F4 - Kms +0.0425 %p (4 seeds positive, 1 negative of 5), verdict no clear difference, reading not shown, energy A / B x0.5582, bar A below, bar B below; per seed H3 = H1 + H2, not an independent result]

K_ms key activity (>= 0.001; neuron_energy.csv + re-evaluation): pass

## report only (no verdict)

| condition / twin | mean syn energy ratio | corners |
|---|---|---|
| F1 / F4 | 0.2910 | 0.2918 / 0.2901 |
| F2 / F4 | 0.5177 | 0.5187 / 0.5167 |
| Km / F4 | 1.8153 | 1.8171 / 1.8135 |
| Kms / F4 | 1.7913 | 1.7931 / 1.7896 |
| D1 / D4 | 0.2054 | 0.2062 / 0.2046 |
| D2 / D4 | 0.4610 | 0.4620 / 0.4601 |

Seed concentration (d_123 + d_1024) / sum d (report only; NA if the sum is 0; can exceed 100 %): H2 70.9 %, H3 -195.6 %

| cond | macro-F1 % per seed | mean | syn uJ | rho_hippo per seed | params | sha |
|---|---|---|---|---|---|---|
| F4 | 91.96 / 91.67 / 91.51 / 91.82 / 91.00 | 91.592 | 7.850 | 0.1047 / 0.1060 / 0.1011 / 0.1028 / 0.1049 | 1083264 | 6de61f99b ebcf18399 |
| D4 | 91.45 / 91.26 / 90.89 / 90.84 / 90.75 | 91.037 | 7.496 | 0.1098 / 0.1058 / 0.1068 / 0.1062 / 0.1044 | 904320 | 546d16ba5 6de61f99b |
| F1 | 90.06 / 89.34 / 89.46 / 89.87 / 90.34 | 89.812 | 2.284 | 0.0565 / 0.0596 / 0.0609 / 0.0620 / 0.0591 | 1083264 | f543121da |
| F2 | 90.80 / 90.68 / 91.03 / 91.19 / 91.12 | 90.965 | 4.064 | 0.0858 / 0.0838 / 0.0888 / 0.0908 / 0.0813 | 1083264 | f543121da |
| D1 | 89.15 / 89.57 / 89.98 / 89.09 / 89.09 | 89.375 | 1.540 | 0.0566 / 0.0585 / 0.0554 / 0.0616 / 0.0560 | 904320 | f543121da |
| D2 | 90.20 / 90.45 / 90.69 / 90.36 / 90.90 | 90.521 | 3.456 | 0.0791 / 0.0770 / 0.0878 / 0.0805 / 0.0895 | 904320 | f543121da |
| Km | 91.68 / 91.56 / 91.57 / 91.76 / 92.21 | 91.756 | 14.250 | 0.1054 / 0.1034 / 0.1104 / 0.1105 / 0.1062 | 1083264 | f543121da |
| Kms | 91.80 / 91.24 / 91.47 / 91.61 / 91.63 | 91.549 | 14.062 | 0.1026 / 0.1000 / 0.1019 / 0.0996 / 0.1004 | 1083264 | f543121da |

MAC counts (final+result.csv MACop; registered F4 0.92, F1 0.36, F2 0.54, D4 0.78, D1 0.20, D2 0.39, Km 2.52, Kms 2.52): gateF seed 42 0.92, gateD seed 42 0.78, F1 seed 42 0.36, F1 seed 7 0.36, F1 seed 2026 0.36, F1 seed 123 0.36, F1 seed 1024 0.36, F2 seed 42 0.54, F2 seed 7 0.54, F2 seed 2026 0.54, F2 seed 123 0.54, F2 seed 1024 0.54, D1 seed 42 0.20, D1 seed 7 0.20, D1 seed 2026 0.20, D1 seed 123 0.20, D1 seed 1024 0.20, D2 seed 42 0.39, D2 seed 7 0.39, D2 seed 2026 0.39, D2 seed 123 0.39, D2 seed 1024 0.39, Km seed 42 2.52, Km seed 7 2.52, Km seed 2026 2.52, Km seed 123 2.52, Km seed 1024 2.52, Kms seed 42 2.52, Kms seed 7 2.52, Kms seed 2026 2.52, Kms seed 123 2.52, Kms seed 1024 2.52; label MAC scope {'th1': True, 'th2': True, 'cost': True}

## rounding boundaries

- none
