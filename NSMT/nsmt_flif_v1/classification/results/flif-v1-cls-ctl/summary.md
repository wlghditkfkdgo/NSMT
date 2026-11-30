# Neocortex memory / order controls of pop LIF (나) on MIT-BIH and Sleep-EDF (pre-registered reading)

Pre-registered: docs/MODI_PROJECT_LOG.md 2026-11-30. A − B in macro-F1 %p over the pairs (MIT-BIH 3 seeds, Sleep-EDF 5 folds). Clear difference: MIT-BIH mean ≥ +0.5 %p and ≥ 2/3 positive, Sleep ≥ +1.0 %p and ≥ 4/5 (worse mirrored). Adoption bar: mean gain ≥ +0.1 %p and energy ≤ 1.5×.

## MIT-BIH

Reproduction: the new rd_pop_lif_memd run (seed 42) equals the stored one in all 39 compared fields. Code versions: {'flif-v1-mitbih-rd': ['ebcf18399'], 'flif-v1-mitbih-r1': ['546d16ba5'], 'flif-v1-mitbih-ctl': ['c75bce3a9']}.

| model | macro-F1 42/7/2026 | mean | energy µJ | × Spikformer(DE) | Neocortex firing (rho_neo) | firing rate |
|---|---|---|---|---|---|---|
| pop LIF (나) | 91.96 / 91.67 / 91.51 | 91.71 | 7.86 | 1.04 | 0.0821 | 0.4989 |
| memoryless Neocortex | 91.28 / 91.51 / 91.29 | 91.36 | 7.54 | 1.00 | 0.0028 | 0.4943 |
| order-shuffled Neocortex | 91.15 / 90.96 / 91.01 | 91.04 | 7.81 | 1.04 | 0.0244 | 0.4982 |
| Spikformer(DE) | 91.45 / 91.26 / 90.89 | 91.20 | 7.54 | 1.00 | — | 0.4395 |

| id | A − B | mean %p | positive pairs | clear difference | gain %p | energy A/B | adoption |
|---|---|---|---|---|---|---|---|
| C1 | pop LIF (나) − memoryless Neocortex | +0.35 | 3/3 | no clear difference | +0.35 | 1.04 | **pass** |
| C2 | pop LIF (나) − order-shuffled Neocortex | +0.67 | 3/3 | better | +0.67 | 1.01 | **pass** |
| C3 | pop LIF (나) − Spikformer(DE) | +0.51 | 3/3 | better | +0.51 | 1.04 | **pass** |
| C4 | memoryless Neocortex − Spikformer(DE) | +0.16 | 2/3 | no clear difference | +0.16 | 1.00 | **pass** |
| C5 | order-shuffled Neocortex − Spikformer(DE) | -0.16 | 1/3 | no clear difference | -0.16 | 1.04 | **below** |

- memory gain (C1): **shown**; order gain (C2): **shown**; Neocortex contribution on MIT-BIH (C3 pass and C1 or C2 pass): **shown**

## Sleep-EDF

Reproduction: the new q_pop_lif_memd run (fold 0) equals the stored one in all 37 compared fields. Code versions: {'flif-v1-sleep-lr': ['ff583b0bc'], 'flif-v1-sleep': ['ff583b0bc'], 'flif-v1-sleep2': ['43afbb75e'], 'flif-v1-sleep3': ['3db4bebde'], 'flif-v1-sleep4': ['091d93529'], 'flif-v1-sleep5': ['ebcf18399'], 'flif-v1-sleep-ctl': ['c75bce3a9']}.

| model | macro-F1 0/1/2/3/4 | mean | energy µJ | × Spikformer(DE) | Neocortex firing (rho_neo) | firing rate |
|---|---|---|---|---|---|---|
| pop LIF (나) | 77.32 / 78.24 / 73.43 / 76.73 / 67.80 | 74.70 | 16.79 | 1.04 | 0.1500 | 0.4761 |
| memoryless Neocortex | 75.07 / 76.81 / 72.94 / 75.56 / 69.57 | 73.99 | 16.06 | 1.00 | 0.0039 | 0.4316 |
| order-shuffled Neocortex | 77.43 / 74.89 / 73.77 / 75.62 / 69.54 | 74.25 | 16.38 | 1.02 | 0.0480 | 0.4712 |
| Spikformer(DE) | 77.98 / 76.23 / 72.83 / 74.66 / 68.45 | 74.03 | 16.12 | 1.00 | — | 0.4055 |

| id | A − B | mean %p | positive pairs | clear difference | gain %p | energy A/B | adoption |
|---|---|---|---|---|---|---|---|
| C1 | pop LIF (나) − memoryless Neocortex | +0.71 | 4/5 | no clear difference | +0.71 | 1.05 | **pass** |
| C2 | pop LIF (나) − order-shuffled Neocortex | +0.45 | 2/5 | no clear difference | +0.45 | 1.03 | **pass** |
| C3 | pop LIF (나) − Spikformer(DE) | +0.67 | 3/5 | no clear difference | +0.67 | 1.04 | **pass** |
| C4 | memoryless Neocortex − Spikformer(DE) | -0.04 | 4/5 | no clear difference | -0.04 | 1.00 | **below** |
| C5 | order-shuffled Neocortex − Spikformer(DE) | +0.22 | 3/5 | no clear difference | +0.22 | 1.02 | **pass** |

- memory gain (C1): **shown**; order gain (C2): **shown**; Neocortex contribution on Sleep-EDF (C3 pass and C1 or C2 pass): **shown**

