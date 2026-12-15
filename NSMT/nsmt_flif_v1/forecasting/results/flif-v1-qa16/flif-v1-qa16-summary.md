# qa16 (MIT-BIH): direct membrane query vs late additive fusion, position-only control, 5 seeds (sha f96bcf639)

Gates PASS: 4 rows, seed 42, each = its stored row in every field but time_s / sha / dir (rd_pop_lif_memd pe0, rd_pop_lif_memd_nml pe0, rd_pop_lif_memd_nqu pe0, rd_pop_lif_memd pe1). 30 new rows read; 30 run folders checked (config.pt, weight file).

Test macro-F1, 11 tokens, seeds 42 / 7 / 2026 / 123 / 1024; rule: |mean| >= 0.5 %p and >= 4 of 5 seeds; bar: mean >= +0.1 %p and energy <= 1.5x.

| bias | comparison | per seed (%p) | mean | verdict | energy | bar | reading |
|---|---|---|---|---|---|---|---|
| off | G1 direct - late fusion (F - L) | +0.38 / +0.48 / +0.26 / -0.18 / -0.72 | +0.04 | no clear difference | 1.005x | below | not shown |
| off | G2 direct memory gap (F - M) | +0.67 / +0.16 / +0.22 / +0.55 / -0.21 | +0.28 | no clear difference | 1.040x | pass | bar only |
| off | G2 late-fusion memory gap (L - LM) | +0.50 / -0.34 / +0.19 / +0.90 / +0.43 | +0.33 | no clear difference | 1.035x | pass | bar only |
| off | G4 late state vs no state (L - U) | +0.54 / -0.03 / +0.38 / +1.20 / +0.37 | +0.49 | no clear difference | 1.046x | pass | bar only |
| off | G4 late memoryless state vs no state (LM - U) | +0.05 / +0.31 / +0.19 / +0.30 / -0.06 | +0.16 | no clear difference | 1.010x | pass | bar only |
| off | G4 direct vs no state (F - U) | +0.92 / +0.46 / +0.64 / +1.02 / -0.35 | +0.54 | better | 1.051x | pass | shown |
| off | G5 direct memoryless - late memoryless (M - LM) | +0.20 / -0.02 / +0.22 / +0.17 / -0.08 | +0.10 | no clear difference | 1.000x | below | not shown |
| off | P1 history - position-only (F - P) | -0.40 / -0.19 / -0.20 / +0.25 / -0.72 | -0.25 | no clear difference | 1.031x | below | not shown |
| off | P2 position-only - memoryless (P - M) | +1.07 / +0.35 / +0.43 / +0.30 / +0.51 | +0.53 | better | 1.009x | pass | shown |
| off | ref direct - Spikformer(DE) (F - D) | +0.51 / +0.41 / +0.62 / +0.99 / +0.25 | +0.56 | better | 1.047x | pass | shown |
| off | ref late fusion - Spikformer(DE) (L - D) | +0.13 / -0.07 / +0.36 / +1.16 / +0.97 | +0.51 | better | 1.042x | pass | shown |
| off | ref position-only - Spikformer(DE) (P - D) | +0.91 / +0.60 / +0.83 / +0.74 / +0.96 | +0.81 | better | 1.016x | pass | shown |
| on | G1 direct - late fusion (F - L) | -0.51 / +0.04 / +0.03 / +0.06 / -0.16 | -0.11 | no clear difference | 1.012x | below | not shown |
| on | G2 direct memory gap (F - M) | -0.31 / +0.02 / -0.18 / -0.40 / +0.19 | -0.14 | no clear difference | 1.032x | below | not shown |
| on | G2 late-fusion memory gap (L - LM) | +0.69 / +0.40 / -0.31 / -0.22 / +0.45 | +0.20 | no clear difference | 1.016x | pass | bar only |
| on | G4 late state vs no state (L - U) | +0.38 / +0.13 / +0.17 / -0.18 / +0.03 | +0.10 | no clear difference | 1.029x | pass | bar only |
| on | G4 late memoryless state vs no state (LM - U) | -0.31 / -0.27 / +0.48 / +0.03 / -0.42 | -0.10 | no clear difference | 1.013x | below | not shown |
| on | G4 direct vs no state (F - U) | -0.13 / +0.18 / +0.20 / -0.12 / -0.13 | -0.00 | no clear difference | 1.041x | below | not shown |
| on | G5 direct memoryless - late memoryless (M - LM) | +0.49 / +0.42 / -0.11 / +0.24 / +0.10 | +0.23 | no clear difference | 0.997x | pass | bar only |
| on | P1 history - position-only (F - P) | -0.48 / -0.10 / -0.31 / -0.51 / +0.06 | -0.27 | no clear difference | 1.034x | below | not shown |
| on | P2 position-only - memoryless (P - M) | +0.17 / +0.13 / +0.14 / +0.11 / +0.13 | +0.13 | no clear difference | 0.998x | pass | bar only |
| on | ref direct - Spikformer(DE) (F - D) | -0.54 / -0.14 / -0.54 / -0.38 / -0.39 | -0.40 | no clear difference | 1.008x | below | not shown |
| on | ref late fusion - Spikformer(DE) (L - D) | -0.03 / -0.18 / -0.57 / -0.44 / -0.23 | -0.29 | no clear difference | 0.996x | below | not shown |
| on | ref position-only - Spikformer(DE) (P - D) | -0.05 / -0.03 / -0.23 / +0.12 / -0.45 | -0.13 | no clear difference | 0.974x | below | not shown |

| interaction | per seed (%p) | mean | verdict |
|---|---|---|---|
| G3 bias off: (F - M) - (L - LM) | +0.18 / +0.50 / +0.04 / -0.34 / -0.63 | -0.05 | no clear interaction |
| G3 bias on: (F - M) - (L - LM) | -1.00 / -0.38 / +0.14 / -0.19 / -0.26 | -0.34 | no clear interaction |
| G1 gap(bias on) - gap(bias off) | -0.88 / -0.44 / -0.23 / +0.24 / +0.56 | -0.15 | no clear interaction |
| P1 gap(bias on) - gap(bias off) | -0.08 / +0.09 / -0.11 / -0.76 / +0.78 | -0.02 | no clear interaction |

| bias effect (on - off) | per seed (%p) | mean | verdict | energy | bar | reading |
|---|---|---|---|---|---|---|
| direct query (pop LIF (나)) | -0.35 / +0.30 / -0.03 / -0.28 / +0.65 | +0.06 | no clear difference | 1.007x | below | not shown |
| late additive fusion | +0.54 / +0.73 / +0.20 / -0.51 / +0.09 | +0.21 | no clear difference | 0.999x | pass | bar only |
| late fusion, memoryless state | +0.35 / -0.00 / +0.70 / +0.60 / +0.07 | +0.34 | no clear difference | 1.018x | pass | bar only |
| position-only (memoryless + learned position) | -0.26 / +0.21 / +0.08 / +0.48 / -0.12 | +0.08 | no clear difference | 1.003x | below | not shown |
| direct, memoryless | +0.64 / +0.44 / +0.37 / +0.68 / +0.25 | +0.48 | no clear difference | 1.015x | pass | bar only |
| Neocortex removed (q = q_bn(u0)) | +0.70 / +0.58 / +0.42 / +0.87 / +0.43 | +0.60 | better | 1.016x | pass | shown |

coupling label: no clear difference between the direct membrane query and late additive fusion (both settings) -> the direct interface stays a concrete design feature, not a superior coupling [F - L: without the bias not shown +0.04, with the bias not shown -0.11 %p]

memory note: the gap to the memoryless control F - M is not shown in either setting -> no "memory improves accuracy" claim from this pool [F - M: without the bias bar only +0.28, with the bias not shown -0.14; L - LM: bar only +0.33 / bar only +0.20 %p]

position label: without the position bias: no clear difference between the state-carrying model and the memoryless + learned-position control [F - P -0.25; F - M bar only +0.28; P - M shown +0.53 %p]; with the position bias: no clear difference between the state-carrying model and the memoryless + learned-position control [F - P -0.27; F - M not shown -0.14; P - M bar only +0.13 %p] (not a claim that past content adds beyond position: state carrying, Neocortex activity and the position table differ together)

## cells

| model | macro-F1 % per seed | energy uJ (mean) | Neocortex firing (mean) | params |
|---|---|---|---|---|
| D0 Spikformer(DE), bias off | 91.45 / 91.26 / 90.89 / 90.84 / 90.75 | 7.50 | - | 904320 |
| F0 direct query (pop LIF (나)), bias off | 91.96 / 91.67 / 91.51 / 91.82 / 91.00 | 7.85 | 0.0852 | 1083264 |
| L0 late additive fusion, bias off | 91.58 / 91.19 / 91.25 / 92.00 / 91.72 | 7.81 | 0.1101 | 1084032 |
| LM0 late fusion, memoryless state, bias off | 91.08 / 91.53 / 91.06 / 91.10 / 91.29 | 7.55 | 0.0028 | 1084032 |
| M0 direct, memoryless, bias off | 91.28 / 91.51 / 91.29 / 91.27 / 91.20 | 7.55 | 0.0028 | 1083264 |
| P0 position-only (memoryless + learned position), bias off | 92.36 / 91.86 / 91.71 / 91.58 / 91.71 | 7.62 | 0.0024 | 1087488 |
| U0 Neocortex removed (q = q_bn(u0)), bias off | 91.04 / 91.22 / 90.87 / 90.80 / 91.35 | 7.47 | - | 1083264 |
| D1 Spikformer(DE), bias on | 92.15 / 92.11 / 92.03 / 91.93 / 92.04 | 7.84 | - | 904488 |
| F1 direct query (pop LIF (나)), bias on | 91.61 / 91.97 / 91.48 / 91.55 / 91.65 | 7.90 | 0.0590 | 1083432 |
| L1 late additive fusion, bias on | 92.12 / 91.93 / 91.45 / 91.49 / 91.81 | 7.81 | 0.0862 | 1084200 |
| LM1 late fusion, memoryless state, bias on | 91.43 / 91.52 / 91.77 / 91.71 / 91.35 | 7.68 | 0.0024 | 1084200 |
| M1 direct, memoryless, bias on | 91.92 / 91.94 / 91.66 / 91.95 / 91.46 | 7.66 | 0.0028 | 1083432 |
| P1 position-only (memoryless + learned position), bias on | 92.10 / 92.07 / 91.80 / 92.06 / 91.59 | 7.64 | 0.0024 | 1087656 |
| U1 Neocortex removed (q = q_bn(u0)), bias on | 91.74 / 91.79 / 91.29 / 91.67 / 91.78 | 7.59 | - | 1083432 |

## rounding boundaries

- none
