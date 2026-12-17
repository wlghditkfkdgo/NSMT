# qa20 (E22) summary — protocol (b): patience 2, one validation per epoch, last weights; sha 833eb160b

- gate D8y ETTh2 H96 seed 42: PASS (35 fields equal)
- gate F8y ETTh2 H96 seed 42: PASS (35 fields equal)

## Registered (20 pairs, last weights)

- **S1** F8y vs F8 (step loss on pop LIF (na)): no clear difference; bar pass | R -0.984 %, lower 17 / 20 (need 14), MSE margin +0.003461, MAE margin +0.001927, energy 1.005x
  - cells: ETTh2 H96 -0.922 % (3 / 5); ETTh2 H720 -1.104 % (5 / 5); ETTm2 H96 -0.555 % (5 / 5); ETTm2 H720 -1.354 % (4 / 5)
- **S2** D8y vs D8 (step loss on Spikformer(DE)): no clear difference; bar below | R -0.457 %, lower 17 / 20 (need 14), MSE margin +0.001340, MAE margin +0.000439, energy 1.005x
  - cells: ETTh2 H96 -0.118 % (3 / 5); ETTh2 H720 -0.378 % (4 / 5); ETTm2 H96 -0.850 % (5 / 5); ETTm2 H720 -0.482 % (5 / 5)
- **S4** F8 vs D8 (pop LIF (na) vs Spikformer(DE)): no clear difference; bar below | R +0.636 %, lower 7 / 20 (need 14), MSE margin -0.002061, MAE margin -0.001199, energy 0.997x
  - cells: ETTh2 H96 +1.175 % (2 / 5); ETTh2 H720 +0.275 % (2 / 5); ETTm2 H96 +0.267 % (1 / 5); ETTm2 H720 +0.826 % (2 / 5)

**S1 label:** S1 no basis for the step loss under protocol (b) (bar pass without a clear difference)
  - beside it (Codex AH P2-8), new seeds 123 / 1024 only (8 pairs, report only): better; bar pass | R -1.009 %, lower 8 / 8 (need 6), MSE margin +0.003576, MAE margin +0.002061, energy 1.005x

Note: 14 / 20 is a 2/3 rule, not a significance test (the pairs share one test period and the seeds).

## Reported only

- S3 interaction R(S1) - R(S2): -0.527 pp
- S5: no clear difference; bar below | R +0.093 %, lower 10 / 20 (need 14), MSE margin +0.000060, MAE margin +0.000289, energy 0.997x
- S1_3seed_qa18rule: no clear difference; bar pass | R -0.967 %, lower 9 / 12 (need 8), MSE margin +0.003385, MAE margin +0.001838, energy 1.005x
- S2_3seed_qa18rule: no clear difference; bar below | R -0.358 %, lower 10 / 12 (need 8), MSE margin +0.001172, MAE margin +0.000522, energy 1.006x
- S4_3seed_qa18rule: no clear difference; bar below | R +0.579 %, lower 5 / 12 (need 8), MSE margin -0.001798, MAE margin -0.000862, energy 0.998x
- S5_3seed_qa18rule: no clear difference; bar below | R -0.046 %, lower 7 / 12 (need 8), MSE margin +0.000416, MAE margin +0.000454, energy 0.997x
- S1_newseeds_123_1024: better; bar pass | R -1.009 %, lower 8 / 8 (need 6), MSE margin +0.003576, MAE margin +0.002061, energy 1.005x
- S2_newseeds_123_1024: no clear difference; bar below | R -0.605 %, lower 7 / 8 (need 6), MSE margin +0.001592, MAE margin +0.000313, energy 1.004x
- S4_newseeds_123_1024: no clear difference; bar below | R +0.721 %, lower 2 / 8 (need 6), MSE margin -0.002457, MAE margin -0.001705, energy 0.997x
- S5_newseeds_123_1024: no clear difference; bar below | R +0.303 %, lower 3 / 8 (need 6), MSE margin -0.000472, MAE margin +0.000043, energy 0.997x
- S1_bestweights: no clear difference; bar below | R -0.507 %, lower 16 / 20 (need 14), MSE margin +0.001672, MAE margin +0.000828, energy 1.005x
- S2_bestweights: no clear difference; bar below | R -0.486 %, lower 15 / 20 (need 14), MSE margin +0.001649, MAE margin +0.000898, energy 1.005x
- S4_bestweights: no clear difference; bar below | R +0.040 %, lower 10 / 20 (need 14), MSE margin -0.000004, MAE margin +0.000306, energy 0.998x
- S5_bestweights: no clear difference; bar below | R +0.017 %, lower 9 / 20 (need 14), MSE margin +0.000018, MAE margin +0.000236, energy 0.998x

## Epochs (best epoch / epochs run, seeds 42 / 7 / 2026 / 123 / 1024)

- F8 ETTh2 H96: best [3, 1, 3, 3, 3], run [6, 4, 6, 6, 6]
- F8 ETTh2 H720: best [4, 0, 2, 1, 0], run [7, 3, 5, 4, 3]
- F8 ETTm2 H96: best [3, 3, 2, 1, 6], run [6, 6, 5, 4, 9]
- F8 ETTm2 H720: best [1, 0, 1, 0, 2], run [4, 3, 4, 3, 5]
- F8y ETTh2 H96: best [1, 1, 3, 3, 3], run [4, 4, 6, 6, 6]
- F8y ETTh2 H720: best [3, 0, 2, 1, 0], run [6, 3, 5, 4, 3]
- F8y ETTm2 H96: best [6, 6, 2, 2, 6], run [9, 9, 5, 5, 9]
- F8y ETTm2 H720: best [2, 2, 1, 3, 1], run [5, 5, 4, 6, 4]
- D8 ETTh2 H96: best [3, 1, 3, 2, 3], run [6, 4, 6, 5, 6]
- D8 ETTh2 H720: best [4, 0, 6, 6, 0], run [7, 3, 9, 9, 3]
- D8 ETTm2 H96: best [3, 6, 2, 5, 6], run [6, 9, 5, 8, 9]
- D8 ETTm2 H720: best [2, 2, 1, 0, 0], run [5, 5, 4, 3, 3]
- D8y ETTh2 H96: best [3, 1, 3, 2, 3], run [6, 4, 6, 5, 6]
- D8y ETTh2 H720: best [4, 0, 2, 1, 0], run [7, 3, 5, 4, 3]
- D8y ETTm2 H96: best [6, 6, 2, 7, 9], run [9, 9, 5, 10, 12]
- D8y ETTm2 H720: best [4, 3, 1, 0, 0], run [7, 6, 4, 3, 3]

## Learning-rate drops before the stop (report only; from the run stdout)

- D8 ETTh2 H720: 0 / 5 runs, first drop epochs []
- D8 ETTh2 H96: 0 / 5 runs, first drop epochs []
- D8 ETTm2 H720: 0 / 5 runs, first drop epochs []
- D8 ETTm2 H96: 1 / 5 runs, first drop epochs [8]
- D8y ETTh2 H720: 0 / 5 runs, first drop epochs []
- D8y ETTh2 H96: 0 / 5 runs, first drop epochs []
- D8y ETTm2 H720: 0 / 5 runs, first drop epochs []
- D8y ETTm2 H96: 0 / 5 runs, first drop epochs []
- F8 ETTh2 H720: 0 / 5 runs, first drop epochs []
- F8 ETTh2 H96: 0 / 5 runs, first drop epochs []
- F8 ETTm2 H720: 0 / 5 runs, first drop epochs []
- F8 ETTm2 H96: 0 / 5 runs, first drop epochs []
- F8y ETTh2 H720: 0 / 5 runs, first drop epochs []
- F8y ETTh2 H96: 0 / 5 runs, first drop epochs []
- F8y ETTm2 H720: 0 / 5 runs, first drop epochs []
- F8y ETTm2 H96: 0 / 5 runs, first drop epochs []

- 6-decimal validation ties after the best epoch: {'runs': 80, 'runs_with_a_6_decimal_tie_after_best': 0, 'where': []}

## Predictions (section 8; None = scoring withheld)

- {'P1': False, 'P1_direction_12of20': True, 'P2': True, 'P3': True, 'P4_hits_of_4': 0, 'P5_medians': {'ETTh2': 5.0, 'ETTm2': 5.0}, 'P5': True}

## Protocol (b) vs (a) (report only; seeds 42 / 7 / 2026, 12 pairs; (a) = qa18 settings, patience 10, VPE 4)

- F8: (b) last vs (a) best = registered under (a): R -0.221 %, lower 5 / 12
- F8: (b) last vs (a) last: R -0.166 %, lower 6 / 12
- F8: (b) best vs (a) best: R -0.297 %, lower 8 / 12
- F8y: (b) last vs (a) best = registered under (a): R -0.641 %, lower 7 / 12
- F8y: (b) last vs (a) last: R -0.065 %, lower 5 / 12
- F8y: (b) best vs (a) best: R -0.111 %, lower 7 / 12
- D8: (b) last vs (a) best = registered under (a): R -0.512 %, lower 5 / 12
- D8: (b) last vs (a) last: R -0.125 %, lower 6 / 12
- D8: (b) best vs (a) best: R +0.145 %, lower 4 / 12
- D8y: (b) last vs (a) best = registered under (a): R -0.249 %, lower 4 / 12
- D8y: (b) last vs (a) last: R +0.248 %, lower 4 / 12
- D8y: (b) best vs (a) best: R +0.301 %, lower 5 / 12
- S1 under (a), best weights: no clear difference; bar below | R -0.557 %, lower 11 / 12 (need 8), MSE margin +0.001599, MAE margin +0.000625, energy 1.005x
- S1 under (a), last weights (no energy: the (a) rows have none for the last weights; bar N/A): better; bar N/A | R -1.080 %, lower 12 / 12 (need 8), MSE margin +0.003652, MAE margin +0.001741, energy N/A
- S2 under (a), best weights: no clear difference; bar below | R -0.621 %, lower 10 / 12 (need 8), MSE margin +0.002367, MAE margin +0.000865, energy 1.008x
- S2 under (a), last weights (no energy: the (a) rows have none for the last weights; bar N/A): no clear difference; bar N/A | R -0.729 %, lower 10 / 12 (need 8), MSE margin +0.002746, MAE margin +0.001405, energy N/A
- S4 under (a), best weights: no clear difference; bar below | R +0.291 %, lower 5 / 12 (need 8), MSE margin -0.000334, MAE margin -0.000026, energy 0.997x
- S4 under (a), last weights (no energy: the (a) rows have none for the last weights; bar N/A): no clear difference; bar N/A | R +0.630 %, lower 5 / 12 (need 8), MSE margin -0.001623, MAE margin -0.000148, energy N/A
- S5 under (a), best weights: no clear difference; bar below | R +0.349 %, lower 5 / 12 (need 8), MSE margin -0.001103, MAE margin -0.000266, energy 0.993x
- S5 under (a), last weights (no energy: the (a) rows have none for the last weights; bar N/A): no clear difference; bar N/A | R +0.265 %, lower 1 / 12 (need 8), MSE margin -0.000717, MAE margin +0.000188, energy N/A
