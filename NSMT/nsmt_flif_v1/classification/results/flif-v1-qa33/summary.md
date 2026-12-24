# qa33 joint part-A table (sha f543121da; exp/nsmt-flif-neo-20261224-qa33-prereg; both judges re-run with every check on)

- th1_joint: **one task (SHD)** — th1 cost label (T_h 1 cheaper without a clear loss) supported in one task (SHD) (supported 1 / 2, withheld 0 / 2) [SHD supported; MIT-BIH not supported (accuracy)] (a count of the registered task labels; no new verdict, no equivalence or cross-task claim)
- split_joint: **neither** — split label (F's gap over D larger at T_h 1, A7) supported in neither (supported 0 / 2, withheld 0 / 2) [SHD not shown; MIT-BIH not shown] (a count of the registered task labels; no new verdict, no equivalence or cross-task claim)

| task | rep_label | th1_cost_label | th2_cost_label | split_label |
|---|---|---|---|---|
| SHD | not shown | supported | supported | not shown |
| MIT-BIH | shown | not supported (accuracy) | not supported (accuracy) | not shown |

| task | A1 | A2 | A3 | A4 | A5 | A6 | A7 | A8 | A9 | A10 |
|---|---|---|---|---|---|---|---|---|---|---|
| SHD | not shown | reverse bar only | shown | reverse bar only | shown | shown | not shown | not shown | not shown | shown |
| MIT-BIH | shown | shown | shown | shown | bar only | bar only | not shown | not shown | shown | shown |

Other part labels (shown, not combined): SHD: bias_label shown, causal_label not shown; MIT-BIH: cost_label supported, key_label bar only, reference_label not shown

Metric: SHD test accuracy (exact counts / 2,264), MIT-BIH last-epoch test macro-F1; readings per the task judges.

## predictions (results/flif-v1-qa33-prereg/predictions_qa33.md, sha256 6768d24e135d; scored by the registered rules, Codex BV Q5)

Denominators: verdict 10 / 14 hit (0 not scored); range 14 / 18 hit (0 not scored); label 1 / 1 hit (0 not scored); run 1 / 1 hit (0 not scored); activity 5 / 5 hit (0 not scored)

| ID | category | comparison | expected | observed | score | note |
|---|---|---|---|---|---|---|
| PA1 | verdict | MIT-BIH A1 F4 - F1 | no clear difference | better | miss |  |
| PA1 | range | MIT-BIH A1 F4 - F1 | [-0.3, 0.8] %p | +1.7798 %p | miss |  |
| PA2 | verdict | SHD A1 F4 - F1 | no clear difference | no clear difference | hit |  |
| PA2 | range | SHD A1 F4 - F1 | [-1.5, 1.5] %p | +0.4152 %p | hit |  |
| PA3 | verdict | MIT-BIH A3 D4 - D1 | better | better | hit |  |
| PA3 | range | MIT-BIH A3 D4 - D1 | [0.5, 2.0] %p | +1.6618 %p | hit |  |
| PA4 | verdict | SHD A3 D4 - D1 | no clear difference | better | miss |  |
| PA4 | range | SHD A3 D4 - D1 | [-1.5, 1.5] %p | +0.7862 %p | hit |  |
| PA5 | verdict | MIT-BIH A7 (F1 - D1) - (F4 - D4) | no clear difference | no clear difference | hit |  |
| PA5 | range | MIT-BIH A7 (F1 - D1) - (F4 - D4) | [-0.5, 1.5] %p | -0.1180 %p | hit |  |
| PA5 | verdict | SHD A7 (F1 - D1) - (F4 - D4) | no clear difference | no clear difference | hit |  |
| PA5 | range | SHD A7 (F1 - D1) - (F4 - D4) | [-2, 2] %p | +0.3710 %p | hit |  |
| PB1 | verdict | SHD B1 Fb - Db | better | better | hit |  |
| PB1 | range | SHD B1 Fb - Db | [2, 6] %p | +4.4258 %p | hit |  |
| PB2 | verdict | SHD B3 Db - D4 | better | better | hit |  |
| PB2 | range | SHD B3 Db - D4 | [2, 7] %p | +6.9700 %p | hit |  |
| PB3 | verdict | SHD B4 Fb - F4 | no clear difference | better | miss |  |
| PB3 | range | SHD B4 Fb - F4 | [-1.5, 1.5] %p | +3.9841 %p | miss |  |
| PC1 | verdict | SHD C1 F4 - Dc | better | no clear difference | miss |  |
| PC1 | range | SHD C1 F4 - Dc | [2, 6] %p | +3.6661 %p | hit |  |
| PC2 | verdict | SHD C2 Dc - D4 | better | better | hit |  |
| PC2 | range | SHD C2 Dc - D4 | [1.5, 6] %p | +3.7456 %p | hit |  |
| PC3 | verdict | SHD C3 Fc - F4 | no clear difference | no clear difference | hit |  |
| PC3 | range | SHD C3 Fc - F4 | [-2, 1] %p | +0.6714 %p | hit |  |
| PK1 | verdict | MIT-BIH H1 F4 - Km | no clear difference | no clear difference | hit |  |
| PK1 | range | MIT-BIH H1 F4 - Km | [-0.5, 0.5] %p | -0.1644 %p | hit |  |
| PK2 | verdict | MIT-BIH H2 Km - Kms | no clear difference | no clear difference | hit |  |
| PK2 | range | MIT-BIH H2 Km - Kms | [-0.5, 0.5] %p | +0.2069 %p | hit |  |
| PA6 | range | MIT-BIH syn energy F1 / F4 (condition means) | 0.30 - 0.40 | 0.2910 (corners 0.2918 / 0.2901) | miss |  |
| PA6 | range | MIT-BIH syn energy D1 / D4 (condition means) | 0.22 - 0.32 | 0.2054 (corners 0.2062 / 0.2046) | miss |  |
| PA6 | range | SHD syn energy F1 / F4 (condition means) | 0.30 - 0.45 | 0.3953 (corners 0.3953 / 0.3953) | hit |  |
| PA6 | range | SHD syn energy D1 / D4 (condition means) | 0.22 - 0.32 | 0.2486 (corners 0.2486 / 0.2486) | hit |  |
| PA7 | run | part-A RESULT rows (SHD + MIT-BIH, F1 / F2 / D1 / D2 x 5 seeds) | 40 / 40 | 40 / 40 | hit |  |
| PA7 | activity | SHD mean rho_hippo F1 < F4 | T_h 1 < T_h 4 | 0.107402 vs 0.138615 | hit |  |
| PA7 | activity | SHD mean rho_hippo D1 < D4 | T_h 1 < T_h 4 | 0.105744 vs 0.132305 | hit |  |
| PA7 | activity | MIT-BIH mean rho_hippo F1 < F4 | T_h 1 < T_h 4 | 0.059614 vs 0.103904 | hit |  |
| PA7 | activity | MIT-BIH mean rho_hippo D1 < D4 | T_h 1 < T_h 4 | 0.057637 vs 0.106600 | hit |  |
| PK1 | label | MIT-BIH cost_label (H1) | supported | supported | hit |  |
| PK3 | activity | MIT-BIH K_ms key-LIF activity (>= 0.001, every seed; neuron_energy.csv + re-evaluation) | pass | pass | hit |  |
