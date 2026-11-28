# mitbih: Neocortex readout x accumulation aux (3 neurons) vs Spikformer(DE)

Pre-registered: docs/MODI_PROJECT_LOG.md 2026-11-28. Code versions: {'flif-v1-mitbih-rd': ['ebcf18399'], 'flif-v1-mitbih-r1': ['546d16ba5']}. Pairs: 3.

| model | macro-F1 | accuracy | energy µJ | × Spikformer(DE) | firing rate |
|---|---|---|---|---|---|
| Spikformer(DE) | 91.20 ± 0.23 | 98.32 | 7.54 | 1.00 | 0.4395 |
| lif spk | 91.31 ± 0.17 | 98.37 | 8.95 | 1.19 | 0.4476 |
| lif spk+acc | 91.58 ± 0.23 | 98.40 | 9.14 | 1.21 | 0.4121 |
| lif mem | 91.42 ± 0.12 | 98.39 | 15.27 | 2.02 | 0.4680 |
| lif mem+acc | 91.37 ± 0.29 | 98.37 | 15.33 | 2.03 | 0.4291 |
| lif memd | 91.65 ± 0.04 | 98.44 | 7.83 | 1.04 | 0.4626 |
| lif memd+acc | 91.29 ± 0.25 | 98.37 | 7.87 | 1.04 | 0.4211 |
| flif spk | 91.50 ± 0.22 | 98.41 | 8.85 | 1.17 | 0.4439 |
| flif spk+acc | 91.34 ± 0.02 | 98.38 | 8.87 | 1.18 | 0.4090 |
| flif mem | 91.47 ± 0.15 | 98.39 | 15.20 | 2.02 | 0.4664 |
| flif mem+acc | 91.49 ± 0.21 | 98.36 | 15.19 | 2.01 | 0.4270 |
| flif memd | 91.38 ± 0.21 | 98.39 | 7.78 | 1.03 | 0.4619 |
| flif memd+acc | 91.45 ± 0.29 | 98.39 | 7.76 | 1.03 | 0.4186 |
| pop_lif spk | 91.39 ± 0.34 | 98.40 | 8.85 | 1.17 | 0.4778 |
| pop_lif spk+acc | 91.29 ± 0.28 | 98.39 | 8.98 | 1.19 | 0.4359 |
| pop_lif mem | 91.34 ± 0.07 | 98.37 | 15.31 | 2.03 | 0.5048 |
| pop_lif mem+acc | 91.22 ± 0.14 | 98.39 | 15.37 | 2.04 | 0.4588 |
| pop_lif memd | 91.71 ± 0.19 | 98.42 | 7.86 | 1.04 | 0.4989 |
| pop_lif memd+acc | 91.37 ± 0.17 | 98.37 | 7.81 | 1.04 | 0.4506 |

| test | statistic | positive / lower pairs | verdict |
|---|---|---|---|
| E lif spk+acc − lif spk | +0.27 %p | 3/3 | **no clear difference** |
| E lif mem − lif spk | +0.11 %p | 2/3 | **no clear difference** |
| E lif mem+acc − lif spk | +0.06 %p | 2/3 | **no clear difference** |
| E lif memd − lif spk | +0.34 %p | 3/3 | **no clear difference** |
| E lif memd+acc − lif spk | -0.01 %p | 1/3 | **no clear difference** |
| Efactor lif memd − lif mem | +0.23 %p | 3/3 | **no clear difference** |
| Efactor lif memd+acc − lif mem+acc | -0.07 %p | 1/3 | **no clear difference** |
| Efactor lif spk+acc − lif spk (aux on − off) | +0.27 %p | 3/3 | **no clear difference** |
| Efactor lif mem+acc − lif mem (aux on − off) | -0.05 %p | 1/3 | **no clear difference** |
| Efactor lif memd+acc − lif memd (aux on − off) | -0.35 %p | 0/3 | **no clear difference** |
| E flif spk+acc − flif spk | -0.16 %p | 1/3 | **no clear difference** |
| E flif mem − flif spk | -0.03 %p | 1/3 | **no clear difference** |
| E flif mem+acc − flif spk | -0.02 %p | 1/3 | **no clear difference** |
| E flif memd − flif spk | -0.12 %p | 1/3 | **no clear difference** |
| E flif memd+acc − flif spk | -0.05 %p | 1/3 | **no clear difference** |
| Efactor flif memd − flif mem | -0.09 %p | 1/3 | **no clear difference** |
| Efactor flif memd+acc − flif mem+acc | -0.03 %p | 1/3 | **no clear difference** |
| Efactor flif spk+acc − flif spk (aux on − off) | -0.16 %p | 1/3 | **no clear difference** |
| Efactor flif mem+acc − flif mem (aux on − off) | +0.01 %p | 1/3 | **no clear difference** |
| Efactor flif memd+acc − flif memd (aux on − off) | +0.07 %p | 2/3 | **no clear difference** |
| E pop_lif spk+acc − pop_lif spk | -0.09 %p | 1/3 | **no clear difference** |
| E pop_lif mem − pop_lif spk | -0.04 %p | 1/3 | **no clear difference** |
| E pop_lif mem+acc − pop_lif spk | -0.16 %p | 1/3 | **no clear difference** |
| E pop_lif memd − pop_lif spk | +0.33 %p | 2/3 | **no clear difference** |
| E pop_lif memd+acc − pop_lif spk | -0.01 %p | 1/3 | **no clear difference** |
| Efactor pop_lif memd − pop_lif mem | +0.37 %p | 3/3 | **no clear difference** |
| Efactor pop_lif memd+acc − pop_lif mem+acc | +0.15 %p | 2/3 | **no clear difference** |
| Efactor pop_lif spk+acc − pop_lif spk (aux on − off) | -0.09 %p | 1/3 | **no clear difference** |
| Efactor pop_lif mem+acc − pop_lif mem (aux on − off) | -0.12 %p | 1/3 | **no clear difference** |
| Efactor pop_lif memd+acc − pop_lif memd (aux on − off) | -0.34 %p | 0/3 | **no clear difference** |
| S lif spk − Spikformer(DE) | +0.11 %p | 2/3 | **no clear difference** |
| S lif spk+acc − Spikformer(DE) | +0.38 %p | 3/3 | **no clear difference** |
| S lif mem − Spikformer(DE) | +0.21 %p | 2/3 | **no clear difference** |
| S lif mem+acc − Spikformer(DE) | +0.17 %p | 2/3 | **no clear difference** |
| S lif memd − Spikformer(DE) | +0.45 %p | 3/3 | **no clear difference** |
| S lif memd+acc − Spikformer(DE) | +0.09 %p | 3/3 | **no clear difference** |
| S flif spk − Spikformer(DE) | +0.30 %p | 3/3 | **no clear difference** |
| S flif spk+acc − Spikformer(DE) | +0.14 %p | 2/3 | **no clear difference** |
| S flif mem − Spikformer(DE) | +0.27 %p | 3/3 | **no clear difference** |
| S flif mem+acc − Spikformer(DE) | +0.29 %p | 3/3 | **no clear difference** |
| S flif memd − Spikformer(DE) | +0.18 %p | 2/3 | **no clear difference** |
| S flif memd+acc − Spikformer(DE) | +0.25 %p | 3/3 | **no clear difference** |
| S pop_lif spk − Spikformer(DE) | +0.18 %p | 2/3 | **no clear difference** |
| S pop_lif spk+acc − Spikformer(DE) | +0.09 %p | 2/3 | **no clear difference** |
| S pop_lif mem − Spikformer(DE) | +0.14 %p | 2/3 | **no clear difference** |
| S pop_lif mem+acc − Spikformer(DE) | +0.02 %p | 2/3 | **no clear difference** |
| S pop_lif memd − Spikformer(DE) | +0.51 %p | 3/3 | **better** |
| S pop_lif memd+acc − Spikformer(DE) | +0.17 %p | 2/3 | **no clear difference** |
| N lif spk − pop_lif spk | -0.08 %p | 1/3 | **no clear difference** |
| N flif spk − pop_lif spk | +0.12 %p | 2/3 | **no clear difference** |
| N lif spk+acc − pop_lif spk+acc | +0.29 %p | 3/3 | **no clear difference** |
| N flif spk+acc − pop_lif spk+acc | +0.05 %p | 2/3 | **no clear difference** |
| N lif mem − pop_lif mem | +0.07 %p | 2/3 | **no clear difference** |
| N flif mem − pop_lif mem | +0.13 %p | 2/3 | **no clear difference** |
| N lif mem+acc − pop_lif mem+acc | +0.15 %p | 3/3 | **no clear difference** |
| N flif mem+acc − pop_lif mem+acc | +0.27 %p | 3/3 | **no clear difference** |
| N lif memd − pop_lif memd | -0.06 %p | 1/3 | **no clear difference** |
| N flif memd − pop_lif memd | -0.33 %p | 1/3 | **no clear difference** |
| N lif memd+acc − pop_lif memd+acc | -0.08 %p | 1/3 | **no clear difference** |
| N flif memd+acc − pop_lif memd+acc | +0.08 %p | 2/3 | **no clear difference** |

## Adoption bar vs Spikformer(DE) (user 11-27)

| model | gain %p | energy × | adoption |
|---|---|---|---|
| lif spk | +0.11 | 1.19 | **pass** |
| lif spk+acc | +0.38 | 1.21 | **pass** |
| lif mem | +0.21 | 2.02 | **energy over** |
| lif mem+acc | +0.17 | 2.03 | **energy over** |
| lif memd | +0.45 | 1.04 | **pass** |
| lif memd+acc | +0.09 | 1.04 | **below** |
| flif spk | +0.30 | 1.17 | **pass** |
| flif spk+acc | +0.14 | 1.18 | **pass** |
| flif mem | +0.27 | 2.02 | **energy over** |
| flif mem+acc | +0.29 | 2.01 | **energy over** |
| flif memd | +0.18 | 1.03 | **pass** |
| flif memd+acc | +0.25 | 1.03 | **pass** |
| pop_lif spk | +0.18 | 1.17 | **pass** |
| pop_lif spk+acc | +0.09 | 1.19 | **below** |
| pop_lif mem | +0.14 | 2.03 | **energy over** |
| pop_lif mem+acc | +0.02 | 2.04 | **below** |
| pop_lif memd | +0.51 | 1.04 | **pass** |
| pop_lif memd+acc | +0.17 | 1.04 | **pass** |
