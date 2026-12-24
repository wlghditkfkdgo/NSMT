# qa35 (MIT-BIH): dendrite proposal stage 2, the soma-free Neocortex S2 / S2q, 5 seeds (sha 81f03ddc9)



Gate PASS: 1 row, seed 42, = its stored row in every field but time_s / sha / dir (rd_pop_lif_memd). 10 new rows read; 11 run folders checked.

d = 100 (f1_A - f1_B) %p, f1 = last-epoch test macro-F1; energy = mean syn_energy_uJ of A / of B; 11 tokens, no relative position bias, seeds 42 / 7 / 2026 / 123 / 1024; rule: |mean| >= 0.5 %p and >= 4 of 5 seeds of that sign (zero gaps count for neither); bar A: mean >= +0.1 %p and energy <= 1.5x; bar B (reverse): mean <= -0.1 %p and energy B / A <= 1.5x; exact 4-corner rounding check.

| comparison A - B | per seed (%p) | mean (%p) | d > 0 / d < 0 / n | verdict | energy A / B | bar A | bar B | reading |
|---|---|---|---|---|---|---|---|---|
| G1 soma-free - soma-kept branch readout (S2 - Q1) | -0.0613 / +0.6413 / +0.1747 / +0.3028 / -0.0439 | +0.2027 | 3 / 2 / 5 | no clear difference | 1.0049x | pass | below | bar only |
| G2 soma-free - reference (S2 - F) | -0.6168 / +0.2606 / -0.0273 / +0.0318 / +0.7658 | +0.0828 | 3 / 2 / 5 | no clear difference | 4.8171x | below | below | not shown |
| G3 graded - spike query, soma-free (S2 - S2q) | -0.2442 / +0.1363 / -0.2892 / +0.2042 / +0.5827 | +0.0780 | 3 / 2 / 5 | no clear difference | 1.0013x | below | below | not shown |

Report only (5 seeds; per-seed gaps, mean, sign counts and the energy ratio only, no verdict):

| comparison A - B | per seed (%p) | mean (%p) | d > 0 / d < 0 / n | energy A / B |
|---|---|---|---|---|
| S2 - Q0 | -0.0543 / +0.5696 / +0.4139 / +0.6241 / +0.4908 | +0.4088 | 4 / 1 / 5 | 2.4715x |
| S2q - Q2 | +0.3288 / +0.5440 / +0.4442 / +0.2142 / -0.2204 | +0.2622 | 4 / 1 / 5 | 1.0052x |
| S2q - F | -0.3726 / +0.1243 / +0.2619 / -0.1724 / +0.1831 | +0.0049 | 3 / 2 / 5 | 4.8110x |
| S2q - Q1 | +0.1829 / +0.5050 / +0.4639 / +0.0986 / -0.6266 | +0.1248 | 4 / 1 / 5 | 1.0037x |
| Q1 - F | -0.5555 / -0.3807 / -0.2020 / -0.2710 / +0.8097 | -0.1199 | 1 / 4 / 5 | 4.7934x |

Report-only interaction (S2 - S2q) - (Q1 - Q2) (how much the query-LIF gap differs between the soma-free network and the stage-1 readout; no verdict): per seed -0.3901 / +0.0973 / -0.2695 / +0.0886 / +0.1765 %p, mean -0.0594 %p, > 0 / < 0 / n 3 / 2 / 5.

soma label (G1): MIT-BIH, 11 tokens, relative position bias off: no clear difference between the soma-free Neocortex (S2) and the soma-kept branch-state readout (Q1) (not an equivalence) (adoption bar A passed only; no accuracy claim); the same parameter count (1,673,088) and query projection form (BN(Linear(4D, D)), graded); Q1 keeps the non-resetting branches and the soma (its query reads the last site's branch states only), S2 has self-firing, resetting branches: the branch dynamics and reset, the 4 spike streams through the shared W_i, per-branch BN and the removal of the soma and its mixing change together (not a single-factor test) [S2 - Q1 +0.20 %p, energy x1.005; activity S2 pass]

reference label (G2): MIT-BIH, 11 tokens, relative position bias off: no clear difference between the soma-free Neocortex (S2) and the reference F; S2 has +589,824 parameters vs F [S2 - F +0.08 %p, energy x4.817; activity S2 pass]

spike label (G3): MIT-BIH, 11 tokens, relative position bias off: no clear difference between the graded (S2) and the spike (S2q) query on the soma-free Neocortex (not an equivalence); same parameters (the query LIF has none) [S2 - S2q +0.08 %p, energy x1.001; activity S2 pass, S2q pass]

activity S2 (test firing in [0.001, 0.5] every seed): **pass** -- seed 42: 0.0042 / 0.0076 / 0.0141; seed 7: 0.0038 / 0.0096 / 0.0153; seed 2026: 0.0046 / 0.0082 / 0.0102; seed 123: 0.0035 / 0.0065 / 0.0099; seed 1024: 0.0040 / 0.0073 / 0.0113
activity S2q (test firing in [0.001, 0.5] every seed): **pass** -- seed 42: 0.0048 / 0.0082 / 0.0127 / 0.1906; seed 7: 0.0051 / 0.0086 / 0.0154 / 0.1944; seed 2026: 0.0044 / 0.0078 / 0.0142 / 0.2116; seed 123: 0.0042 / 0.0082 / 0.0129 / 0.1756; seed 1024: 0.0049 / 0.0074 / 0.0130 / 0.1987

rho_neo / rho_hippo = the neuron-weighted mean firing of all Neocortex / Hippocampus-path neurons (q_lif in rho_hippo); energy = syops synaptic estimate without the attention matmuls (the query Linear reads real-valued membranes: MAC).

## cells

| model | macro-F1 % per seed | energy uJ (mean) | rho_neo (mean) | rho_hippo (mean) | params |
|---|---|---|---|---|---|
| F q = BN(soma membrane) (pop LIF (나), stored) | 91.96 / 91.67 / 91.51 / 91.82 / 91.00 | 7.850 | 0.0852 | 0.1039 | 1083264 |
| Q0 q = BN(W0 soma membrane) (qa31, stored) | 91.40 / 91.36 / 91.07 / 91.23 / 91.27 | 15.300 | 0.0527 | 0.1041 | 1230720 |
| Q1 q = BN(W1 [4 branch states]), soma kept (qa31, stored) | 91.40 / 91.29 / 91.31 / 91.55 / 91.81 | 37.628 | 0.0480 | 0.1009 | 1673088 |
| Q2 Q1 + query LIF (qa31, stored) | 91.26 / 91.25 / 91.33 / 91.44 / 91.40 | 37.572 | 0.0506 | 0.1152 | 1673088 |
| S2 soma-free, q = BN(W_q [4 branch pre-reset membranes]) | 91.34 / 91.93 / 91.48 / 91.86 / 91.76 | 37.814 | 0.0080 | 0.1029 | 1673088 |
| S2q S2 + query LIF | 91.59 / 91.80 / 91.77 / 91.65 / 91.18 | 37.766 | 0.0088 | 0.1134 | 1673088 |

W_q branch-block weight shares (tau 4 / 8 / 16 / 32; report only, a weight-size description):
- S2 seed 42: 0.226 / 0.215 / 0.256 / 0.302
- S2 seed 7: 0.228 / 0.209 / 0.253 / 0.311
- S2 seed 2026: 0.187 / 0.188 / 0.270 / 0.354
- S2 seed 123: 0.205 / 0.194 / 0.251 / 0.350
- S2 seed 1024: 0.196 / 0.217 / 0.273 / 0.314
- S2q seed 42: 0.252 / 0.221 / 0.266 / 0.260
- S2q seed 7: 0.244 / 0.262 / 0.241 / 0.253
- S2q seed 2026: 0.236 / 0.227 / 0.268 / 0.270
- S2q seed 123: 0.250 / 0.223 / 0.254 / 0.272
- S2q seed 1024: 0.242 / 0.227 / 0.251 / 0.280

## rounding boundaries

- none
