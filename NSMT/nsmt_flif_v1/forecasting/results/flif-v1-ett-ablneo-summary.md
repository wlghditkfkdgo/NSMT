# Neocortex-removal ablation, ETT H720 (ETTh1 / ETTh2 / ETTm1 / ETTm2, input 96, seeds 42 / 7 / 2026)

Full = pop LIF (나) (rd_pop_lif_memd); w/o Neocortex = the same model without the Neocortex path (hippocampus queries from the hippocampus itself = spkall_lif). wd3 = body-frozen head refit with weight decay 3. No training; 12 new refits (w/o Neocortex, ETTh1 / ETTm1), the rest from committed refit JSONs.

refit code sha of the new refits: ['dcea605cf']

## main (both models with the wd3 head)

| A - B | A MSE / MAE | B MSE / MAE | R | A lower / higher | verdict | margin MSE / MAE (+ = A better) | energy A / B | bar | R per dataset (%) |
|---|---|---|---|---|---|---|---|---|---|
| M1 full - w/o Neocortex, P8/S4 | 0.43577 / 0.42910 | 0.43570 / 0.42869 | +0.009 % | 6 / 6 | no clear difference | -0.00007 / -0.00041 | 1.00x | below | ETTh1 +0.16, ETTh2 -0.11, ETTm1 +0.15, ETTm2 -0.16 |
| M2 full - w/o Neocortex, P32/S16 | 0.44082 / 0.43062 | 0.43795 / 0.42930 | +0.623 % | 4 / 8 | no clear difference | -0.00287 / -0.00132 | 1.03x | below | ETTh1 +2.10, ETTh2 +0.52, ETTm1 -0.14, ETTm2 +0.02 |

| M3 Neocortex effect, P8/S4 - P32/S16 (%p per pair) | mean g | negative / positive | verdict |
|---|---|---|---|
| full wd3 vs w/o wd3 | -0.614 | 8 / 4 | no change |

## report only

| A - B | A MSE / MAE | B MSE / MAE | R | A lower / higher | verdict | margin MSE / MAE (+ = A better) | energy A / B | bar | R per dataset (%) |
|---|---|---|---|---|---|---|---|---|---|
| full wd3 - w/o trained head, P8/S4 (24 tokens) | 0.43577 / 0.42910 | 0.44440 / 0.43365 | -1.850 % | 12 / 0 | better | +0.00862 / +0.00455 | 1.00x | pass | ETTh1 -4.00, ETTh2 -1.66, ETTm1 -1.15, ETTm2 -0.59 |
| full wd3 - w/o trained head, P32/S16 (6 tokens) | 0.44082 / 0.43062 | 0.44339 / 0.43124 | -0.540 % | 8 / 4 | no clear difference | +0.00256 / +0.00062 | 1.03x | below | ETTh1 -0.05, ETTh2 +0.35, ETTm1 -2.16, ETTm2 -0.29 |
| full trained - w/o trained, P8/S4 (24 tokens) | 0.44243 / 0.43212 | 0.44440 / 0.43365 | -0.416 % | 7 / 5 | no clear difference | +0.00197 / +0.00152 | 1.00x | pass | ETTh1 -1.72, ETTh2 -0.95, ETTm1 +1.28, ETTm2 -0.28 |
| full trained - w/o trained, P32/S16 (6 tokens) | 0.44651 / 0.43228 | 0.44339 / 0.43124 | +0.657 % | 5 / 7 | no clear difference | -0.00313 / -0.00104 | 1.03x | below | ETTh1 +2.89, ETTh2 +0.40, ETTm1 -0.65, ETTm2 -0.01 |
| full wd3 - full trained, P8/S4 (24 tokens) | 0.43577 / 0.42910 | 0.44243 / 0.43212 | -1.437 % | 11 / 1 | better | +0.00666 / +0.00303 | 1.00x | pass | ETTh1 -2.32, ETTh2 -0.72, ETTm1 -2.40, ETTm2 -0.31 |
| full wd3 - full trained, P32/S16 (6 tokens) | 0.44082 / 0.43062 | 0.44651 / 0.43228 | -1.177 % | 10 / 2 | better | +0.00569 / +0.00166 | 1.00x | pass | ETTh1 -2.86, ETTh2 -0.05, ETTm1 -1.51, ETTm2 -0.28 |
| w/o wd3 - w/o trained, P8/S4 (24 tokens) | 0.43570 / 0.42869 | 0.44440 / 0.43365 | -1.857 % | 12 / 0 | better | +0.00869 / +0.00496 | 1.00x | pass | ETTh1 -4.15, ETTh2 -1.55, ETTm1 -1.30, ETTm2 -0.43 |
| w/o wd3 - w/o trained, P32/S16 (6 tokens) | 0.43795 / 0.42930 | 0.44339 / 0.43124 | -1.152 % | 11 / 1 | better | +0.00543 / +0.00194 | 1.00x | pass | ETTh1 -2.10, ETTh2 -0.17, ETTm1 -2.02, ETTm2 -0.31 |
| P8/S4 - P32/S16, full wd3 | 0.43577 / 0.42910 | 0.44082 / 0.43062 | -1.019 % | 7 / 5 | no clear difference | +0.00505 / +0.00152 | 3.49x | below | ETTh1 -3.10, ETTh2 +0.31, ETTm1 -2.05, ETTm2 +0.76 |
| P8/S4 - P32/S16, w/o wd3 | 0.43570 / 0.42869 | 0.43795 / 0.42930 | -0.419 % | 6 / 6 | no clear difference | +0.00225 / +0.00061 | 3.57x | below | ETTh1 -1.22, ETTh2 +0.94, ETTm1 -2.33, ETTm2 +0.94 |
| P8/S4 - P32/S16, full trained | 0.44243 / 0.43212 | 0.44651 / 0.43228 | -0.754 % | 6 / 6 | no clear difference | +0.00408 / +0.00016 | 3.49x | below | ETTh1 -3.63, ETTh2 +0.98, ETTm1 -1.16, ETTm2 +0.79 |
| P8/S4 - P32/S16, w/o trained | 0.44440 / 0.43365 | 0.44339 / 0.43124 | +0.327 % | 5 / 7 | no clear difference | -0.00101 / -0.00241 | 3.57x | below | ETTh1 +0.91, ETTh2 +2.39, ETTm1 -3.05, ETTm2 +1.06 |

gap change with the w/o-Neocortex trained head: -1.310 %p (9 / 3), larger at P8/S4

## per dataset (mean of 3 seeds), MSE / MAE, energy uJ

| model | setting | ETTh1 | ETTh2 | ETTm1 | ETTm2 | 4-dataset mean | energy uJ |
|---|---|---|---|---|---|---|---|
| full wd3 | P8/S4 (24 tokens) | 0.4687 / 0.4583 | 0.4178 / 0.4347 | 0.4541 / 0.4288 | 0.4024 / 0.3946 | 0.43577 / 0.42910 | 36.24 |
| full wd3 | P32/S16 (6 tokens) | 0.4838 / 0.4674 | 0.4165 / 0.4325 | 0.4636 / 0.4300 | 0.3994 / 0.3925 | 0.44082 / 0.43062 | 10.39 |
| full trained head | P8/S4 (24 tokens) | 0.4799 / 0.4605 | 0.4208 / 0.4371 | 0.4653 / 0.4355 | 0.4037 / 0.3954 | 0.44243 / 0.43212 | 36.24 |
| full trained head | P32/S16 (6 tokens) | 0.4980 / 0.4692 | 0.4167 / 0.4330 | 0.4708 / 0.4333 | 0.4005 / 0.3937 | 0.44651 / 0.43228 | 10.39 |
| w/o Neocortex wd3 | P8/S4 (24 tokens) | 0.4680 / 0.4578 | 0.4182 / 0.4344 | 0.4535 / 0.4280 | 0.4031 / 0.3945 | 0.43570 / 0.42869 | 36.13 |
| w/o Neocortex wd3 | P32/S16 (6 tokens) | 0.4738 / 0.4633 | 0.4143 / 0.4315 | 0.4643 / 0.4297 | 0.3993 / 0.3927 | 0.43795 / 0.42930 | 10.11 |
| w/o Neocortex trained head | P8/S4 (24 tokens) | 0.4884 / 0.4650 | 0.4249 / 0.4403 | 0.4594 / 0.4330 | 0.4048 / 0.3963 | 0.44440 / 0.43365 | 36.13 |
| w/o Neocortex trained head | P32/S16 (6 tokens) | 0.4840 / 0.4639 | 0.4150 / 0.4325 | 0.4739 / 0.4348 | 0.4006 / 0.3937 | 0.44339 / 0.43124 | 10.11 |
| SpikF (paper) | | 0.474 / 0.459 | 0.416 / 0.436 | 0.461 / 0.430 | 0.405 / 0.397 | 0.43900 / 0.43050 | |

## per seed MSE (seeds 42, 7, 2026)

| model | setting | ETTh1 | ETTh2 | ETTm1 | ETTm2 |
|---|---|---|---|---|---|
| full wd3 | P8/S4 (24 tokens) | 0.4705, 0.4683, 0.4674 | 0.4158, 0.4197, 0.4178 | 0.4548, 0.4536, 0.4541 | 0.4027, 0.4025, 0.4022 |
| full wd3 | P32/S16 (6 tokens) | 0.4790, 0.4847, 0.4875 | 0.4162, 0.4173, 0.4160 | 0.4620, 0.4665, 0.4625 | 0.3995, 0.4003, 0.3984 |
| w/o Neocortex wd3 | P8/S4 (24 tokens) | 0.4688, 0.4717, 0.4635 | 0.4182, 0.4189, 0.4176 | 0.4558, 0.4517, 0.4529 | 0.4032, 0.4036, 0.4025 |
| w/o Neocortex wd3 | P32/S16 (6 tokens) | 0.4722, 0.4734, 0.4758 | 0.4152, 0.4119, 0.4159 | 0.4667, 0.4635, 0.4626 | 0.3999, 0.3987, 0.3995 |
| w/o Neocortex trained head | P8/S4 (24 tokens) | 0.4797, 0.4996, 0.4859 | 0.4186, 0.4349, 0.4213 | 0.4606, 0.4586, 0.4590 | 0.4065, 0.4045, 0.4035 |
| w/o Neocortex trained head | P32/S16 (6 tokens) | 0.4812, 0.4823, 0.4884 | 0.4171, 0.4128, 0.4153 | 0.4763, 0.4755, 0.4699 | 0.4021, 0.4000, 0.3997 |

wd3 refit epochs (ETTh1 x3, ETTh2 x3, ETTm1 x3, ETTm2 x3): full | p8_s4 [10, 2, 2, 3, 1, 1, 2, 2, 3, 2, 2, 2]; full | p32_s16 [8, 8, 8, 9, 6, 8, 3, 3, 3, 2, 0, 2]; wo | p8_s4 [2, 3, 3, 1, 3, 1, 3, 1, 3, 0, 0, 0]; wo | p32_s16 [8, 14, 8, 9, 8, 9, 3, 2, 2, 2, 2, 1]
