# qa13 item 6, retrain stage (VAL=0, stored protocol): 46 anchors / 32-sample context vs 11 tokens (sha 1dc0255c7)

qa13 judge built (sha 6ea4f79c1, retrain = lp). Gate PASS: flif-v1-mitbih-tok0-repro seed 42 = stored flif-v1-mitbih-rd row in 39 fields (f1 0.919580). 18 rows audited (schema, ranges, config.pt, weight files); 9 new config.pt hold the stored protocol and equal their validation-stage runs apart from ['date', 'mitbih_val', 'save_log_path', 'save_model_state_path', 'save_result_path']; stored weights = the qa13 manifest.

| comparison (test macro-F1) | per seed 42 / 7 / 2026 (%p) | mean | verdict | energy | bar |
|---|---|---|---|---|---|
| T1 46 anchors - 11 tokens (lp0 - base) | +0.22 / -0.27 / +0.24 | +0.06 | no clear difference | 4.207x | below |
| T2 46: model - memoryless | +1.10 / +0.22 / +0.22 | +0.51 | better | 1.036x | pass |
| T2 46: model - Neocortex removed | +0.61 / -0.11 / +0.48 | +0.33 | no clear difference | 1.061x | pass |
| T2 11: model - memoryless (stored) | +0.67 / +0.16 / +0.22 | +0.35 | no clear difference | 1.042x | pass |
| T2 11: model - Neocortex removed (stored) | +0.92 / +0.46 / +0.64 | +0.67 | better | 1.048x | pass |
| T4 memoryless 46 - 11 | -0.21 / -0.32 / +0.25 | -0.10 | no clear difference | 4.232x | below |
| T4 Neocortex removed 46 - 11 | +0.52 / +0.30 / +0.40 | +0.41 | no clear difference | 4.157x | below |

| interaction (%p) | per seed 42 / 7 / 2026 | mean | verdict |
|---|---|---|---|
| T3 gap(memoryless) 46 - 11 | +0.43 / +0.06 / -0.01 | +0.16 | no clear interaction |
| T3 gap(Neocortex removed) 46 - 11 | -0.31 / -0.57 / -0.16 | -0.34 | no clear interaction |

validation stage (qa13 item 6): lp - b11 no clear difference; gaps {'nml46': 'no clear difference', 'nqu46': 'better', 'nml11': 'no clear difference', 'nqu11': 'no clear difference'}; I_nml no clear interaction; I_nqu larger at 46 anchors

label (solution): the 46-anchor model shows no clear difference from the 11-token model on the stored protocol (no clear drop at 46 anchors with a 32-sample context; equality is not shown); adoption bar below (mean +0.06 %p, energy 4.21x)

label (Neocortex): no clear difference of the Neocortex-removal gap between the 46-anchor and the 11-token setting on the test (not shown)

| model | F1 42 / 7 / 2026 | energy uJ | rho_neo |
|---|---|---|---|
| lp0 | 92.17 / 91.40 / 91.75 | 32.52 / 33.21 / 33.46 | 0.090205 / 0.086633 / 0.084364 |
| lpn0 | 91.07 / 91.18 / 91.53 | 31.74 / 32.12 / 31.86 | 0.004033 / 0.003352 / 0.004109 |
| lpu0 | 91.56 / 91.52 / 91.27 | 31.46 / 31.33 / 30.70 | None / None / None |
| base | 91.96 / 91.67 / 91.51 | 7.71 / 7.93 / 7.94 | 0.076269 / 0.082897 / 0.087118 |
| nml | 91.28 / 91.51 / 91.29 | 7.46 / 7.66 / 7.50 | 0.002550 / 0.002530 / 0.003296 |
| nqu | 91.04 / 91.22 / 90.87 | 7.39 / 7.45 / 7.65 | None / None / None |

## rounding boundaries

- none
