# ett: Neocortex readout x accumulation aux (3 neurons) vs Spikformer(DE)

Pre-registered: docs/MODI_PROJECT_LOG.md 2026-11-28. Code versions: {'flif-v1-ett-rd': ['ebcf18399'], 'flif-v1-ett-r1': ['546d16ba5']}. Pairs: 12.

| model | 4-cell MSE | 4-cell MAE | energy µJ | × Spikformer(DE) | firing rate |
|---|---|---|---|---|---|
| Spikformer(DE) | 0.3242 | 0.3564 | 25.82 | 1.00 | 0.4164 |
| lif spk | 0.3222 | 0.3551 | 26.59 | 1.03 | 0.4243 |
| lif spk+acc | 0.3240 | 0.3560 | 27.03 | 1.05 | 0.4013 |
| lif mem | 0.3226 | 0.3555 | 29.46 | 1.14 | 0.4541 |
| lif mem+acc | 0.3237 | 0.3561 | 29.52 | 1.14 | 0.4218 |
| lif memd | 0.3245 | 0.3563 | 25.96 | 1.01 | 0.4492 |
| lif memd+acc | 0.3251 | 0.3566 | 26.02 | 1.01 | 0.4149 |
| flif spk | 0.3229 | 0.3554 | 26.58 | 1.03 | 0.4243 |
| flif spk+acc | 0.3227 | 0.3553 | 27.01 | 1.05 | 0.4005 |
| flif mem | 0.3235 | 0.3557 | 29.45 | 1.14 | 0.4533 |
| flif mem+acc | 0.3232 | 0.3554 | 29.52 | 1.14 | 0.4209 |
| flif memd | 0.3264 | 0.3572 | 25.96 | 1.01 | 0.4487 |
| flif memd+acc | 0.3249 | 0.3566 | 26.01 | 1.01 | 0.4143 |
| pop_lif spk | 0.3222 | 0.3550 | 26.38 | 1.02 | 0.4515 |
| pop_lif spk+acc | 0.3223 | 0.3550 | 26.96 | 1.04 | 0.4194 |
| pop_lif mem | 0.3238 | 0.3557 | 29.41 | 1.14 | 0.4839 |
| pop_lif mem+acc | 0.3227 | 0.3550 | 29.44 | 1.14 | 0.4408 |
| pop_lif memd | 0.3230 | 0.3552 | 25.90 | 1.00 | 0.4814 |
| pop_lif memd+acc | 0.3222 | 0.3549 | 25.95 | 1.01 | 0.4358 |

| test | statistic | positive / lower pairs | verdict |
|---|---|---|---|
| E lif spk+acc − lif spk | +0.52 % (R, MSE) | 2/12 | **no clear difference** |
| E lif mem − lif spk | +0.12 % (R, MSE) | 6/12 | **no clear difference** |
| E lif mem+acc − lif spk | +0.41 % (R, MSE) | 4/12 | **no clear difference** |
| E lif memd − lif spk | +0.82 % (R, MSE) | 2/12 | **no clear difference** |
| E lif memd+acc − lif spk | +0.90 % (R, MSE) | 1/12 | **no clear difference** |
| Efactor lif memd − lif mem | +0.70 % (R, MSE) | 3/12 | **no clear difference** |
| Efactor lif memd+acc − lif mem+acc | +0.49 % (R, MSE) | 3/12 | **no clear difference** |
| Efactor lif spk+acc − lif spk (aux on − off) | +0.52 % (R, MSE) | 2/12 | **no clear difference** |
| Efactor lif mem+acc − lif mem (aux on − off) | +0.29 % (R, MSE) | 5/12 | **no clear difference** |
| Efactor lif memd+acc − lif memd (aux on − off) | +0.09 % (R, MSE) | 7/12 | **no clear difference** |
| E flif spk+acc − flif spk | -0.01 % (R, MSE) | 6/12 | **no clear difference** |
| E flif mem − flif spk | +0.11 % (R, MSE) | 7/12 | **no clear difference** |
| E flif mem+acc − flif spk | +0.14 % (R, MSE) | 6/12 | **no clear difference** |
| E flif memd − flif spk | +1.05 % (R, MSE) | 3/12 | **worse** |
| E flif memd+acc − flif spk | +0.65 % (R, MSE) | 4/12 | **no clear difference** |
| Efactor flif memd − flif mem | +0.96 % (R, MSE) | 4/12 | **no clear difference** |
| Efactor flif memd+acc − flif mem+acc | +0.51 % (R, MSE) | 6/12 | **no clear difference** |
| Efactor flif spk+acc − flif spk (aux on − off) | -0.01 % (R, MSE) | 6/12 | **no clear difference** |
| Efactor flif mem+acc − flif mem (aux on − off) | +0.04 % (R, MSE) | 5/12 | **no clear difference** |
| Efactor flif memd+acc − flif memd (aux on − off) | -0.40 % (R, MSE) | 8/12 | **no clear difference** |
| E pop_lif spk+acc − pop_lif spk | +0.03 % (R, MSE) | 6/12 | **no clear difference** |
| E pop_lif mem − pop_lif spk | +0.49 % (R, MSE) | 4/12 | **no clear difference** |
| E pop_lif mem+acc − pop_lif spk | +0.14 % (R, MSE) | 5/12 | **no clear difference** |
| E pop_lif memd − pop_lif spk | +0.28 % (R, MSE) | 2/12 | **no clear difference** |
| E pop_lif memd+acc − pop_lif spk | +0.02 % (R, MSE) | 5/12 | **no clear difference** |
| Efactor pop_lif memd − pop_lif mem | -0.21 % (R, MSE) | 7/12 | **no clear difference** |
| Efactor pop_lif memd+acc − pop_lif mem+acc | -0.12 % (R, MSE) | 7/12 | **no clear difference** |
| Efactor pop_lif spk+acc − pop_lif spk (aux on − off) | +0.03 % (R, MSE) | 6/12 | **no clear difference** |
| Efactor pop_lif mem+acc − pop_lif mem (aux on − off) | -0.34 % (R, MSE) | 9/12 | **no clear difference** |
| Efactor pop_lif memd+acc − pop_lif memd (aux on − off) | -0.26 % (R, MSE) | 6/12 | **no clear difference** |
| S lif spk − Spikformer(DE) | -0.55 % (R, MSE) | 8/12 | **no clear difference** |
| S lif spk+acc − Spikformer(DE) | -0.04 % (R, MSE) | 6/12 | **no clear difference** |
| S lif mem − Spikformer(DE) | -0.43 % (R, MSE) | 8/12 | **no clear difference** |
| S lif mem+acc − Spikformer(DE) | -0.14 % (R, MSE) | 7/12 | **no clear difference** |
| S lif memd − Spikformer(DE) | +0.26 % (R, MSE) | 3/12 | **no clear difference** |
| S lif memd+acc − Spikformer(DE) | +0.33 % (R, MSE) | 4/12 | **no clear difference** |
| S flif spk − Spikformer(DE) | -0.29 % (R, MSE) | 6/12 | **no clear difference** |
| S flif spk+acc − Spikformer(DE) | -0.30 % (R, MSE) | 6/12 | **no clear difference** |
| S flif mem − Spikformer(DE) | -0.19 % (R, MSE) | 7/12 | **no clear difference** |
| S flif mem+acc − Spikformer(DE) | -0.15 % (R, MSE) | 7/12 | **no clear difference** |
| S flif memd − Spikformer(DE) | +0.77 % (R, MSE) | 5/12 | **no clear difference** |
| S flif memd+acc − Spikformer(DE) | +0.36 % (R, MSE) | 5/12 | **no clear difference** |
| S pop_lif spk − Spikformer(DE) | -0.55 % (R, MSE) | 9/12 | **no clear difference** |
| S pop_lif spk+acc − Spikformer(DE) | -0.52 % (R, MSE) | 9/12 | **no clear difference** |
| S pop_lif mem − Spikformer(DE) | -0.07 % (R, MSE) | 8/12 | **no clear difference** |
| S pop_lif mem+acc − Spikformer(DE) | -0.41 % (R, MSE) | 8/12 | **no clear difference** |
| S pop_lif memd − Spikformer(DE) | -0.27 % (R, MSE) | 8/12 | **no clear difference** |
| S pop_lif memd+acc − Spikformer(DE) | -0.53 % (R, MSE) | 7/12 | **no clear difference** |
| N lif spk − pop_lif spk | -0.00 % (R, MSE) | 4/12 | **no clear difference** |
| N flif spk − pop_lif spk | +0.26 % (R, MSE) | 4/12 | **no clear difference** |
| N lif spk+acc − pop_lif spk+acc | +0.50 % (R, MSE) | 3/12 | **no clear difference** |
| N flif spk+acc − pop_lif spk+acc | +0.23 % (R, MSE) | 3/12 | **no clear difference** |
| N lif mem − pop_lif mem | -0.36 % (R, MSE) | 8/12 | **no clear difference** |
| N flif mem − pop_lif mem | -0.12 % (R, MSE) | 7/12 | **no clear difference** |
| N lif mem+acc − pop_lif mem+acc | +0.27 % (R, MSE) | 4/12 | **no clear difference** |
| N flif mem+acc − pop_lif mem+acc | +0.27 % (R, MSE) | 4/12 | **no clear difference** |
| N lif memd − pop_lif memd | +0.54 % (R, MSE) | 3/12 | **no clear difference** |
| N flif memd − pop_lif memd | +1.04 % (R, MSE) | 1/12 | **pop LIF better** |
| N lif memd+acc − pop_lif memd+acc | +0.88 % (R, MSE) | 2/12 | **no clear difference** |
| N flif memd+acc − pop_lif memd+acc | +0.90 % (R, MSE) | 3/12 | **no clear difference** |

## Adoption bar vs Spikformer(DE) (user 11-27)

| model | margin MSE | margin MAE | energy × | adoption |
|---|---|---|---|---|
| lif spk | +0.0019 | +0.0012 | 1.03 | **pass** |
| lif spk+acc | +0.0002 | +0.0004 | 1.05 | **below** |
| lif mem | +0.0016 | +0.0009 | 1.14 | **below** |
| lif mem+acc | +0.0005 | +0.0003 | 1.14 | **below** |
| lif memd | -0.0004 | +0.0001 | 1.01 | **below** |
| lif memd+acc | -0.0010 | -0.0002 | 1.01 | **below** |
| flif spk | +0.0013 | +0.0010 | 1.03 | **below** |
| flif spk+acc | +0.0015 | +0.0011 | 1.05 | **pass** |
| flif mem | +0.0007 | +0.0007 | 1.14 | **below** |
| flif mem+acc | +0.0010 | +0.0010 | 1.14 | **below** |
| flif memd | -0.0022 | -0.0008 | 1.01 | **below** |
| flif memd+acc | -0.0007 | -0.0002 | 1.01 | **below** |
| pop_lif spk | +0.0020 | +0.0014 | 1.02 | **pass** |
| pop_lif spk+acc | +0.0019 | +0.0014 | 1.04 | **pass** |
| pop_lif mem | +0.0004 | +0.0007 | 1.14 | **below** |
| pop_lif mem+acc | +0.0015 | +0.0014 | 1.14 | **pass** |
| pop_lif memd | +0.0012 | +0.0012 | 1.00 | **pass** |
| pop_lif memd+acc | +0.0020 | +0.0015 | 1.01 | **pass** |

## Adoption bar vs SpikF (ETT; reference − ours ≥ 0.001 for both MSE and MAE; energy ≤ 1.5x where the reference has one)

| model | reference | margin MSE | margin MAE | energy × | adoption |
|---|---|---|---|---|---|
| lif spk | SpikF (paper) | -0.0007 | -0.0001 | — | **not passed** |
| lif spk | SpikF rerun | +0.0000 | -0.0001 | 0.028 | **not passed** |
| lif spk | SpikF-LIF rerun | -0.0023 | -0.0018 | 0.034 | **not passed** |
| lif spk+acc | SpikF (paper) | -0.0025 | -0.0010 | — | **not passed** |
| lif spk+acc | SpikF rerun | -0.0018 | -0.0009 | 0.029 | **not passed** |
| lif spk+acc | SpikF-LIF rerun | -0.0041 | -0.0027 | 0.034 | **not passed** |
| lif mem | SpikF (paper) | -0.0011 | -0.0005 | — | **not passed** |
| lif mem | SpikF rerun | -0.0003 | -0.0004 | 0.032 | **not passed** |
| lif mem | SpikF-LIF rerun | -0.0027 | -0.0021 | 0.038 | **not passed** |
| lif mem+acc | SpikF (paper) | -0.0022 | -0.0011 | — | **not passed** |
| lif mem+acc | SpikF rerun | -0.0015 | -0.0010 | 0.032 | **not passed** |
| lif mem+acc | SpikF-LIF rerun | -0.0038 | -0.0027 | 0.038 | **not passed** |
| lif memd | SpikF (paper) | -0.0030 | -0.0013 | — | **not passed** |
| lif memd | SpikF rerun | -0.0023 | -0.0012 | 0.028 | **not passed** |
| lif memd | SpikF-LIF rerun | -0.0046 | -0.0029 | 0.033 | **not passed** |
| lif memd+acc | SpikF (paper) | -0.0036 | -0.0016 | — | **not passed** |
| lif memd+acc | SpikF rerun | -0.0029 | -0.0015 | 0.028 | **not passed** |
| lif memd+acc | SpikF-LIF rerun | -0.0052 | -0.0032 | 0.033 | **not passed** |
| flif spk | SpikF (paper) | -0.0014 | -0.0004 | — | **not passed** |
| flif spk | SpikF rerun | -0.0006 | -0.0004 | 0.028 | **not passed** |
| flif spk | SpikF-LIF rerun | -0.0030 | -0.0021 | 0.034 | **not passed** |
| flif spk+acc | SpikF (paper) | -0.0012 | -0.0003 | — | **not passed** |
| flif spk+acc | SpikF rerun | -0.0005 | -0.0003 | 0.029 | **not passed** |
| flif spk+acc | SpikF-LIF rerun | -0.0028 | -0.0020 | 0.034 | **not passed** |
| flif mem | SpikF (paper) | -0.0020 | -0.0007 | — | **not passed** |
| flif mem | SpikF rerun | -0.0013 | -0.0006 | 0.032 | **not passed** |
| flif mem | SpikF-LIF rerun | -0.0036 | -0.0023 | 0.037 | **not passed** |
| flif mem+acc | SpikF (paper) | -0.0017 | -0.0004 | — | **not passed** |
| flif mem+acc | SpikF rerun | -0.0009 | -0.0003 | 0.032 | **not passed** |
| flif mem+acc | SpikF-LIF rerun | -0.0033 | -0.0020 | 0.038 | **not passed** |
| flif memd | SpikF (paper) | -0.0049 | -0.0022 | — | **not passed** |
| flif memd | SpikF rerun | -0.0041 | -0.0022 | 0.028 | **not passed** |
| flif memd | SpikF-LIF rerun | -0.0065 | -0.0039 | 0.033 | **not passed** |
| flif memd+acc | SpikF (paper) | -0.0034 | -0.0016 | — | **not passed** |
| flif memd+acc | SpikF rerun | -0.0027 | -0.0015 | 0.028 | **not passed** |
| flif memd+acc | SpikF-LIF rerun | -0.0050 | -0.0032 | 0.033 | **not passed** |
| pop_lif spk | SpikF (paper) | -0.0007 | -0.0000 | — | **not passed** |
| pop_lif spk | SpikF rerun | +0.0000 | +0.0000 | 0.028 | **not passed** |
| pop_lif spk | SpikF-LIF rerun | -0.0023 | -0.0017 | 0.034 | **not passed** |
| pop_lif spk+acc | SpikF (paper) | -0.0008 | -0.0000 | — | **not passed** |
| pop_lif spk+acc | SpikF rerun | -0.0000 | +0.0000 | 0.029 | **not passed** |
| pop_lif spk+acc | SpikF-LIF rerun | -0.0024 | -0.0017 | 0.034 | **not passed** |
| pop_lif mem | SpikF (paper) | -0.0023 | -0.0007 | — | **not passed** |
| pop_lif mem | SpikF rerun | -0.0016 | -0.0007 | 0.031 | **not passed** |
| pop_lif mem | SpikF-LIF rerun | -0.0039 | -0.0024 | 0.037 | **not passed** |
| pop_lif mem+acc | SpikF (paper) | -0.0012 | -0.0000 | — | **not passed** |
| pop_lif mem+acc | SpikF rerun | -0.0005 | +0.0000 | 0.032 | **not passed** |
| pop_lif mem+acc | SpikF-LIF rerun | -0.0028 | -0.0017 | 0.037 | **not passed** |
| pop_lif memd | SpikF (paper) | -0.0015 | -0.0002 | — | **not passed** |
| pop_lif memd | SpikF rerun | -0.0008 | -0.0001 | 0.028 | **not passed** |
| pop_lif memd | SpikF-LIF rerun | -0.0031 | -0.0019 | 0.033 | **not passed** |
| pop_lif memd+acc | SpikF (paper) | -0.0007 | +0.0001 | — | **not passed** |
| pop_lif memd+acc | SpikF rerun | +0.0001 | +0.0001 | 0.028 | **not passed** |
| pop_lif memd+acc | SpikF-LIF rerun | -0.0023 | -0.0016 | 0.033 | **not passed** |
