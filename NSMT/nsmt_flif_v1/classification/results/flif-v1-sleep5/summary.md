# sleep: Neocortex readout x accumulation aux (3 neurons) vs Spikformer(DE)

Pre-registered: docs/MODI_PROJECT_LOG.md 2026-11-28. Code versions: {'flif-v1-sleep-lr': ['ff583b0bc'], 'flif-v1-sleep': ['ff583b0bc'], 'flif-v1-sleep2': ['43afbb75e'], 'flif-v1-sleep3': ['3db4bebde'], 'flif-v1-sleep4': ['091d93529'], 'flif-v1-sleep5': ['ebcf18399']}. Pairs: 5.

| model | macro-F1 | accuracy | energy µJ | × Spikformer(DE) | firing rate |
|---|---|---|---|---|---|
| Spikformer(DE) | 74.03 ± 3.27 | 81.06 | 16.12 | 1.00 | 0.4055 |
| lif spk | 73.39 ± 4.44 | 80.42 | 19.53 | 1.21 | 0.4287 |
| lif spk+acc | 75.41 ± 1.98 | 81.89 | 19.70 | 1.22 | 0.3946 |
| lif mem | 73.45 ± 4.19 | 79.94 | 27.92 | 1.73 | 0.4541 |
| lif mem+acc | 74.65 ± 3.19 | 81.30 | 27.88 | 1.73 | 0.4144 |
| lif memd | 75.91 ± 2.63 | 82.43 | 16.99 | 1.05 | 0.4471 |
| lif memd+acc | 75.37 ± 3.17 | 81.95 | 16.86 | 1.05 | 0.4069 |
| flif spk | 74.40 ± 3.66 | 81.29 | 19.22 | 1.19 | 0.4262 |
| flif spk+acc | 75.00 ± 2.60 | 81.63 | 19.55 | 1.21 | 0.3952 |
| flif mem | 74.04 ± 4.05 | 80.61 | 27.77 | 1.72 | 0.4502 |
| flif mem+acc | 75.40 ± 3.01 | 81.59 | 27.89 | 1.73 | 0.4154 |
| flif memd | 73.91 ± 4.76 | 80.19 | 16.95 | 1.05 | 0.4470 |
| flif memd+acc | 74.51 ± 2.49 | 81.02 | 16.93 | 1.05 | 0.4065 |
| pop_lif spk | 74.16 ± 3.26 | 80.50 | 18.55 | 1.15 | 0.4531 |
| pop_lif spk+acc | 73.87 ± 3.79 | 80.51 | 19.29 | 1.20 | 0.4151 |
| pop_lif mem | 74.63 ± 3.40 | 81.51 | 27.84 | 1.73 | 0.4801 |
| pop_lif mem+acc | 74.17 ± 3.72 | 81.00 | 27.88 | 1.73 | 0.4369 |
| pop_lif memd | 74.70 ± 3.81 | 81.55 | 16.79 | 1.04 | 0.4761 |
| pop_lif memd+acc | 74.31 ± 3.54 | 80.67 | 16.95 | 1.05 | 0.4315 |

| test | statistic | positive / lower pairs | verdict |
|---|---|---|---|
| E lif spk+acc − lif spk | +2.02 %p | 3/5 | **no clear difference** |
| E lif mem − lif spk | +0.06 %p | 3/5 | **no clear difference** |
| E lif mem+acc − lif spk | +1.26 %p | 4/5 | **better** |
| E lif memd − lif spk | +2.52 %p | 5/5 | **better** |
| E lif memd+acc − lif spk | +1.98 %p | 5/5 | **better** |
| Efactor lif memd − lif mem | +2.46 %p | 5/5 | **better** |
| Efactor lif memd+acc − lif mem+acc | +0.72 %p | 5/5 | **no clear difference** |
| Efactor lif spk+acc − lif spk (aux on − off) | +2.02 %p | 3/5 | **no clear difference** |
| Efactor lif mem+acc − lif mem (aux on − off) | +1.20 %p | 4/5 | **better** |
| Efactor lif memd+acc − lif memd (aux on − off) | -0.54 %p | 2/5 | **no clear difference** |
| E flif spk+acc − flif spk | +0.60 %p | 3/5 | **no clear difference** |
| E flif mem − flif spk | -0.35 %p | 2/5 | **no clear difference** |
| E flif mem+acc − flif spk | +1.00 %p | 4/5 | **better** |
| E flif memd − flif spk | -0.48 %p | 3/5 | **no clear difference** |
| E flif memd+acc − flif spk | +0.11 %p | 2/5 | **no clear difference** |
| Efactor flif memd − flif mem | -0.13 %p | 2/5 | **no clear difference** |
| Efactor flif memd+acc − flif mem+acc | -0.89 %p | 2/5 | **no clear difference** |
| Efactor flif spk+acc − flif spk (aux on − off) | +0.60 %p | 3/5 | **no clear difference** |
| Efactor flif mem+acc − flif mem (aux on − off) | +1.36 %p | 4/5 | **better** |
| Efactor flif memd+acc − flif memd (aux on − off) | +0.60 %p | 1/5 | **no clear difference** |
| E pop_lif spk+acc − pop_lif spk | -0.28 %p | 1/5 | **no clear difference** |
| E pop_lif mem − pop_lif spk | +0.48 %p | 4/5 | **no clear difference** |
| E pop_lif mem+acc − pop_lif spk | +0.01 %p | 3/5 | **no clear difference** |
| E pop_lif memd − pop_lif spk | +0.54 %p | 1/5 | **no clear difference** |
| E pop_lif memd+acc − pop_lif spk | +0.15 %p | 1/5 | **no clear difference** |
| Efactor pop_lif memd − pop_lif mem | +0.07 %p | 2/5 | **no clear difference** |
| Efactor pop_lif memd+acc − pop_lif mem+acc | +0.14 %p | 2/5 | **no clear difference** |
| Efactor pop_lif spk+acc − pop_lif spk (aux on − off) | -0.28 %p | 1/5 | **no clear difference** |
| Efactor pop_lif mem+acc − pop_lif mem (aux on − off) | -0.46 %p | 1/5 | **no clear difference** |
| Efactor pop_lif memd+acc − pop_lif memd (aux on − off) | -0.39 %p | 2/5 | **no clear difference** |
| S lif spk − Spikformer(DE) | -0.64 %p | 1/5 | **no clear difference** |
| S lif spk+acc − Spikformer(DE) | +1.38 %p | 3/5 | **no clear difference** |
| S lif mem − Spikformer(DE) | -0.58 %p | 2/5 | **no clear difference** |
| S lif mem+acc − Spikformer(DE) | +0.62 %p | 4/5 | **no clear difference** |
| S lif memd − Spikformer(DE) | +1.88 %p | 5/5 | **better** |
| S lif memd+acc − Spikformer(DE) | +1.34 %p | 5/5 | **better** |
| S flif spk − Spikformer(DE) | +0.37 %p | 2/5 | **no clear difference** |
| S flif spk+acc − Spikformer(DE) | +0.97 %p | 4/5 | **no clear difference** |
| S flif mem − Spikformer(DE) | +0.01 %p | 3/5 | **no clear difference** |
| S flif mem+acc − Spikformer(DE) | +1.37 %p | 4/5 | **better** |
| S flif memd − Spikformer(DE) | -0.12 %p | 2/5 | **no clear difference** |
| S flif memd+acc − Spikformer(DE) | +0.48 %p | 2/5 | **no clear difference** |
| S pop_lif spk − Spikformer(DE) | +0.13 %p | 4/5 | **no clear difference** |
| S pop_lif spk+acc − Spikformer(DE) | -0.16 %p | 3/5 | **no clear difference** |
| S pop_lif mem − Spikformer(DE) | +0.60 %p | 3/5 | **no clear difference** |
| S pop_lif mem+acc − Spikformer(DE) | +0.14 %p | 3/5 | **no clear difference** |
| S pop_lif memd − Spikformer(DE) | +0.67 %p | 3/5 | **no clear difference** |
| S pop_lif memd+acc − Spikformer(DE) | +0.28 %p | 2/5 | **no clear difference** |
| N lif spk − pop_lif spk | -0.77 %p | 1/5 | **no clear difference** |
| N flif spk − pop_lif spk | +0.24 %p | 2/5 | **no clear difference** |
| N lif spk+acc − pop_lif spk+acc | +1.54 %p | 4/5 | **LIF better** |
| N flif spk+acc − pop_lif spk+acc | +1.12 %p | 4/5 | **f-LIF better** |
| N lif mem − pop_lif mem | -1.19 %p | 1/5 | **pop LIF better** |
| N flif mem − pop_lif mem | -0.59 %p | 1/5 | **no clear difference** |
| N lif mem+acc − pop_lif mem+acc | +0.48 %p | 3/5 | **no clear difference** |
| N flif mem+acc − pop_lif mem+acc | +1.23 %p | 4/5 | **f-LIF better** |
| N lif memd − pop_lif memd | +1.21 %p | 4/5 | **LIF better** |
| N flif memd − pop_lif memd | -0.79 %p | 1/5 | **no clear difference** |
| N lif memd+acc − pop_lif memd+acc | +1.06 %p | 4/5 | **LIF better** |
| N flif memd+acc − pop_lif memd+acc | +0.20 %p | 2/5 | **no clear difference** |

## Adoption bar vs Spikformer(DE) (user 11-27)

| model | gain %p | energy × | adoption |
|---|---|---|---|
| lif spk | -0.64 | 1.21 | **below** |
| lif spk+acc | +1.38 | 1.22 | **pass** |
| lif mem | -0.58 | 1.73 | **below** |
| lif mem+acc | +0.62 | 1.73 | **energy over** |
| lif memd | +1.88 | 1.05 | **pass** |
| lif memd+acc | +1.34 | 1.05 | **pass** |
| flif spk | +0.37 | 1.19 | **pass** |
| flif spk+acc | +0.97 | 1.21 | **pass** |
| flif mem | +0.01 | 1.72 | **below** |
| flif mem+acc | +1.37 | 1.73 | **energy over** |
| flif memd | -0.12 | 1.05 | **below** |
| flif memd+acc | +0.48 | 1.05 | **pass** |
| pop_lif spk | +0.13 | 1.15 | **pass** |
| pop_lif spk+acc | -0.16 | 1.20 | **below** |
| pop_lif mem | +0.60 | 1.73 | **energy over** |
| pop_lif mem+acc | +0.14 | 1.73 | **energy over** |
| pop_lif memd | +0.67 | 1.04 | **pass** |
| pop_lif memd+acc | +0.28 | 1.05 | **pass** |
