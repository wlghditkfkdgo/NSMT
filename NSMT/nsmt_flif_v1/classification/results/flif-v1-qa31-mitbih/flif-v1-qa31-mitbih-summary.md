# qa31 (MIT-BIH): dendrite proposal stage 1, query readouts Q0 / Q1 / Q2, 5 seeds (sha a35181d8b)

Gate PASS: 1 row, seed 42, = its stored row in every field but time_s / sha / dir (rd_pop_lif_memd). 15 new rows read; 16 run folders checked (gate + new runs: config.pt, weight file, best_log_0.csv epochs 0..29, final+result.csv against the row).

d = 100 (f1_A - f1_B) %p, f1 = last-epoch test macro-F1; energy = mean syn_energy_uJ of A / of B; 11 tokens, no relative position bias, seeds 42 / 7 / 2026 / 123 / 1024; rule: |mean| >= 0.5 %p and >= 4 of 5 seeds of that sign (zero gaps count for neither); bar A: mean >= +0.1 %p and energy <= 1.5x; bar B (reverse): mean <= -0.1 %p and energy B / A <= 1.5x; exact 4-corner rounding check.

| comparison A - B | per seed (%p) | mean (%p) | d > 0 / d < 0 / n | verdict | energy A / B | bar A | bar B | reading |
|---|---|---|---|---|---|---|---|---|
| G1 branch states - soma membrane, both projected (Q1 - Q0) | +0.0070 / -0.0717 / +0.2392 / +0.3213 / +0.5347 | +0.2061 | 4 / 1 / 5 | no clear difference | 2.4593x | below | below | not shown |
| G2 graded - spike query, branch states (Q1 - Q2) | +0.1459 / +0.0390 / -0.0197 / +0.1156 / +0.4062 | +0.1374 | 4 / 1 / 5 | no clear difference | 1.0015x | pass | below | bar only |
| G3 stage-1 readout - reference (Q1 - F) | -0.5555 / -0.3807 / -0.2020 / -0.2710 / +0.8097 | -0.1199 | 1 / 4 / 5 | no clear difference | 4.7934x | below | pass | reverse bar only |
| G4 projected soma - reference (Q0 - F) | -0.5625 / -0.3090 / -0.4412 / -0.5923 / +0.2750 | -0.3260 | 1 / 4 / 5 | no clear difference | 1.9490x | below | pass | reverse bar only |

G3 = G1 + G4 seed by seed (exact): True

Report only (5 seeds; per-seed gaps, mean, sign counts and the energy ratio only, no verdict, Codex BN P2-5):

| comparison A - B | per seed (%p) | mean (%p) | d > 0 / d < 0 / n | energy A / B |
|---|---|---|---|---|
| Q2 - F | -0.7014 / -0.4197 / -0.1823 / -0.3866 / +0.4035 | -0.2573 | 1 / 4 / 5 | 4.7862x |
| Q1 - L (late additive fusion, qa16) | -0.1784 / +0.1003 / +0.0575 / -0.4481 / +0.0904 | -0.0757 | 3 / 2 / 5 | 4.8155x |
| Q2 - Qs (spike query: branch states vs soma spikes) | -0.2280 / +0.3208 / -0.4120 / +0.2328 / +0.0599 | -0.0053 | 3 / 2 / 5 | 4.2628x |

branch label (G1): MIT-BIH, 11 tokens, relative position bias off: no clear difference between the branch-state query (Q1) and the soma-membrane query (Q0) (not an equivalence); Q1 reads 4 D values per unit through W1 (+442,368 parameters vs W0): input information, projection capacity and the use of the last soma's integration / reset path change together (the last soma is not on Q1's task-loss path); not a test of stage 2 [Q1 - Q0 +0.21 %p, energy x2.459]

spike label (G2): MIT-BIH, 11 tokens, relative position bias off: no clear difference between the graded (Q1) and the spike (Q2) branch-state query (not an equivalence) (adoption bar A passed only; no accuracy claim); same parameters (the query LIF has none); Q2 query activity not checked on MIT-BIH (no per-module firing record; Codex BN P2-7) [Q1 - Q2 +0.14 %p, energy x1.001]

reference label (G3 / G4): MIT-BIH, 11 tokens, relative position bias off: no clear difference between the branch-state query model (Q1) and the reference F (reverse adoption bar B passed only; no accuracy claim); Q0 - F (a learned projection on the soma membrane): reverse bar only [-0.33 %p]; G3 = G1 + G4 seed by seed (not independent evidence); Q1 has +589,824 parameters vs F [Q1 - F -0.12 %p, energy x4.793]

rho_neo / rho_hippo = the neuron-weighted mean firing of all Neocortex / Hippocampus-path neurons (q_lif included in rho_hippo), not the last soma spike rate; energy = syops synaptic estimate without the attention matmuls (the query Linear reads real-valued membranes: MAC).

## cells

| model | macro-F1 % per seed | energy uJ (mean) | rho_neo (mean) | rho_hippo (mean) | params |
|---|---|---|---|---|---|
| F q = BN(soma membrane) (pop LIF (나), stored) | 91.96 / 91.67 / 91.51 / 91.82 / 91.00 | 7.850 | 0.0852 | 0.1039 | 1083264 |
| Q0 q = BN(W0 soma membrane) | 91.40 / 91.36 / 91.07 / 91.23 / 91.27 | 15.300 | 0.0527 | 0.1041 | 1230720 |
| Q1 q = BN(W1 [4 branch states]) | 91.40 / 91.29 / 91.31 / 91.55 / 91.81 | 37.628 | 0.0480 | 0.1009 | 1673088 |
| Q2 q = LIF_q(BN(W1 [4 branch states])) | 91.26 / 91.25 / 91.33 / 91.44 / 91.40 | 37.572 | 0.0506 | 0.1152 | 1673088 |
| Qs spike-projected query (qa29, stored) | 91.48 / 90.93 / 91.74 / 91.21 / 91.34 | 8.814 | 0.0752 | 0.1257 | 1230720 |
| L late additive fusion (qa16, stored) | 91.58 / 91.19 / 91.25 / 92.00 / 91.72 | 7.814 | 0.1101 | 0.1126 | 1084032 |

W1 branch-block weight shares (tau 4 / 8 / 16 / 32; report only, a weight-size description):
- Q1 seed 42: 0.209 / 0.230 / 0.268 / 0.293
- Q1 seed 7: 0.205 / 0.235 / 0.269 / 0.291
- Q1 seed 2026: 0.222 / 0.238 / 0.262 / 0.279
- Q1 seed 123: 0.198 / 0.232 / 0.271 / 0.298
- Q1 seed 1024: 0.206 / 0.234 / 0.269 / 0.292
- Q2 seed 42: 0.227 / 0.244 / 0.260 / 0.269
- Q2 seed 7: 0.226 / 0.242 / 0.261 / 0.271
- Q2 seed 2026: 0.208 / 0.238 / 0.268 / 0.286
- Q2 seed 123: 0.231 / 0.242 / 0.259 / 0.269
- Q2 seed 1024: 0.218 / 0.240 / 0.264 / 0.278

## rounding boundaries

- none
