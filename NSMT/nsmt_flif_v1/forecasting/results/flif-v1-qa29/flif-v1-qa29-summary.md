# qa29 (MIT-BIH): X1, spike-projected query (Qs) and Q+K routing (QKs) from the Neocortex, 5 seeds (sha f3b081f37)

Gate PASS: 1 row, seed 42, = its stored row in every field but time_s / sha / dir (rd_pop_lif_memd). 10 new rows read; 11 run folders checked (gate + new runs: config.pt, weight file, best_log_0.csv epochs 0..29, final+result.csv against the row).

d = 100 (f1_A - f1_B) %p, f1 = last-epoch test macro-F1; energy = mean syn_energy_uJ of A / of B; 11 tokens, no relative position bias, seeds 42 / 7 / 2026 / 123 / 1024; rule: |mean| >= 0.5 %p and >= 4 of 5 seeds of that sign (zero gaps count for neither); bar A: mean >= +0.1 %p and energy <= 1.5x; bar B (reverse): mean <= -0.1 %p and energy B / A <= 1.5x; exact 4-corner rounding check. Not a SpikeWeave reproduction.

| comparison A - B | per seed (%p) | mean (%p) | d > 0 / d < 0 / n | verdict | energy A / B | bar A | bar B | reading |
|---|---|---|---|---|---|---|---|---|
| C1 graded direct - spike-projected query (F - Qs) | +0.4734 / +0.7405 / -0.2297 / +0.6194 / -0.3436 | +0.2520 | 3 / 2 / 5 | no clear difference | 0.8906x | pass | below | bar only |
| C2 Q-only - Q+K routing (Qs - QKs) | -0.1012 / -0.5763 / +0.1590 / -0.4299 / -0.5232 | -0.2943 | 1 / 4 / 5 | no clear difference | 0.9935x | below | pass | reverse bar only |
| C3 graded Q-only - SW-inspired spike Q/K (F - QKs) | +0.3722 / +0.1642 / -0.0707 / +0.1895 / -0.8668 | -0.0423 | 3 / 2 / 5 | no clear difference | 0.8848x | below | below | not shown |

Report only (3 seeds 42 / 7 / 2026; rule |mean| >= 0.5 %p and >= 2 of 3; B trained at 6ea4f79c1):

| comparison A - B | per seed (%p) | mean (%p) | d > 0 / d < 0 / n | verdict | energy A / B | bar A | bar B | reading |
|---|---|---|---|---|---|---|---|---|
| F - B (graded vs spike, both BN only; = N50) | +0.4414 / -0.2167 / +0.0269 | +0.0839 | 2 / 1 / 3 | no clear difference | 1.0103x | below | below | not shown |
| B - Qs (BN only vs projection + query neuron on the spikes) | +0.0320 / +0.9572 / -0.2566 | +0.2442 | 2 / 1 / 3 | no clear difference | 0.8788x | pass | below | bar only |
| F - Qs on seeds 42 / 7 / 2026 | +0.4734 / +0.7405 / -0.2297 | +0.3281 | 2 / 1 / 3 | no clear difference | 0.8878x | pass | below | bar only |

readout label (C1): MIT-BIH, 11 tokens, relative position bias off: no clear difference between the graded direct membrane query and the spike-projected query -> the graded direct query stays a design feature, not an accuracy advantage (not an equivalence) (adoption bar A passed only; no accuracy claim); the value read out, the projection and the query neuron change together; Qs / QKs have 147,456 more parameters (q_linear 384 x 384) than F; no claim that graded membranes are necessary or that spikes are better in general [F - Qs +0.25 %p, energy x0.891]

routing label (C2): MIT-BIH, 11 tokens, relative position bias off, spike-projected queries: the model that keeps the Hippocampus keys (Qs) was compared with the model whose keys are replaced by keys from the Neocortex spikes (QKs) -> no clear difference (not an equivalence) (reverse adoption bar B passed only; no accuracy claim); not separated: adding memory to the keys vs removing the Hippocampus content from them, the key input changing from per-step spikes to one copy repeated over the T_h steps, the key-BN input distribution and the gradient path into the Neocortex; no claim for graded queries, for spikes in general or for a key source in general [Qs - QKs -0.29 %p, energy x0.993]

topology label (C3): MIT-BIH, 11 tokens, relative position bias off: no clear difference between the graded direct Q-only routing and the SpikeWeave-inspired spike Q/K routing; readout, projection, query neuron and key source differ together; Qs / QKs have 147,456 more parameters (q_linear 384 x 384) than F; C3 = C1 + C2 seed by seed (not independent evidence); not a SpikeWeave reproduction [F - QKs -0.04 %p, energy x0.885]

Qs reproduction note (report only): the new Qs rows equal the stored Qs rows (flif-v1-mitbih-r1, 546d16ba5) in every field but cond / time_s / sha / dir for 3 / 3 seeds

rho_neo / rho_hippo = the neuron-weighted mean firing of all Neocortex / Hippocampus-path neurons (q_lif, k_lif included in rho_hippo), not the last soma spike rate; energy = syops synaptic estimate without the attention matmuls.

## cells

| model | macro-F1 % per seed | energy uJ (mean) | rho_neo (mean) | rho_hippo (mean) | params |
|---|---|---|---|---|---|
| F graded direct query (pop LIF (나)) | 91.96 / 91.67 / 91.51 / 91.82 / 91.00 | 7.850 | 0.0852 | 0.1039 | 1083264 |
| Qs spike-projected query, Hippocampus K | 91.48 / 90.93 / 91.74 / 91.21 / 91.34 | 8.814 | 0.0752 | 0.1257 | 1230720 |
| QKs spike-projected query + Neocortex K | 91.59 / 91.51 / 91.58 / 91.64 / 91.86 | 8.872 | 0.0892 | 0.1287 | 1230720 |
| B spike readout through BN only (N50, stored) | 91.52 / 91.89 / 91.48 | 7.780 | 0.0940 | 0.1002 | 1083264 |
| QsOld spike-projected query (stored r1, 546d16ba5) | 91.48 / 90.93 / 91.74 | 8.853 | 0.0785 | 0.1271 | 1230720 |

## rounding boundaries

- none
