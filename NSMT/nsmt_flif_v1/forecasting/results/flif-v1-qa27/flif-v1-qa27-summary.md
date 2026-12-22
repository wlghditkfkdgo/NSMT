# flif-v1-qa27: memoryless control with a training-only Neocortex firing calibration (sha ed2189d07)

Gates: rd_pop_lif_memd_nml seed 42 = stored row (flif-v1-mitbih-ctl, 39 fields), f1 0.912847; qa29 rd_pop_lif_memd seed 42 at f3b081f37 (exp/nsmt-flif-neo-20261223-qa29-prereg) = stored row (flif-v1-mitbih-rd), f1 0.919580.

| comparison | mean %p | seeds + / - | verdict | energy x | bar | rounding | reading |
|---|---|---|---|---|---|---|---|
| F - Mcal (primary) | +0.216 | 5 / 0 | no clear difference | 1.0500 | pass | stable | bar only |
| Mcal - M (secondary) | +0.065 | 2 / 3 | no clear difference | 0.9905 | below | stable | not shown |
| F - M (stored, report) | +0.281 | 4 / 1 | no clear difference | 1.0400 | pass | stable | bar only |

Per seed A1 + A2 = R (per seed A1 + A2 = R: not independent evidence, not a decomposition of R).

Activation check: rho_neo F 0.085157, Mcal 0.033474, M 0.002844; kept >= 0.028386, low_at_end <= 0.008533 -> kept (stable; Mcal / F 0.393, Mcal / M 11.77).

Label 7: 두 비교 모두 뚜렷한 차이 기준을 충족하지 못했다 (neither comparison met the clear-difference criterion)

Not claimed by any outcome: 상태를 이어 가는 것이 정확도를 올린다 (carrying the state raises accuracy) / 기존 F − M 차이는 발화 부족 때문에 생겼다 (the stored F - M gap came from the missing firing).

Gain multiplications not in syops: 12672 per sample (3 sites x 11 tokens x 384 channels).

| seed | gain emb / L0 / L1 | excess spikes | init target % | final rho % (emb / L0 / L1) | train rate % epoch 0 -> 29 (emb / L0 / L1) | zero-grad at init (F / M / Mcal) |
|---|---|---|---|---|---|---|
| 42 | 3.4883 / 2.8480 / 2.6548 | 0 / 0 / 0 | 1.554 / 2.521 / 3.333 | 1.674 / 2.628 / 3.438 | 1.56 -> 1.70 / 2.54 -> 2.72 / 3.39 -> 3.50 | 0 / 4 / 0 |
| 7 | 3.4420 / 2.7268 / 2.6635 | 0 / 0 / 0 | 1.421 / 2.279 / 3.402 | 2.424 / 3.877 / 5.870 | 1.42 -> 2.41 / 2.29 -> 3.86 / 3.42 -> 5.82 | 0 / 4 / 0 |
| 2026 | 3.3724 / 2.6282 / 2.5162 | 0 / 0 / 0 | 1.346 / 2.223 / 3.159 | 2.085 / 2.471 / 4.509 | 1.35 -> 2.08 / 2.24 -> 2.55 / 3.18 -> 4.45 | 0 / 4 / 0 |
| 123 | 3.4617 / 2.7276 / 2.5958 | 0 / 0 / 0 | 1.463 / 2.473 / 3.460 | 2.076 / 3.364 / 5.323 | 1.47 -> 2.07 / 2.48 -> 3.34 / 3.47 -> 5.33 | 0 / 4 / 0 |
| 1024 | 3.5232 / 2.8608 / 2.6679 | 0 / 0 / 0 | 1.567 / 2.629 / 3.503 | 2.383 / 3.774 / 4.314 | 1.57 -> 2.38 / 2.62 -> 3.78 / 3.52 -> 4.32 | 0 / 4 / 0 |
