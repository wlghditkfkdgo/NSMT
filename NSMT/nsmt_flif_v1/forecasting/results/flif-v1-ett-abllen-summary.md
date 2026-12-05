# Neocortex-removal ablation at long inputs (patch 8 / stride 4, ETTh1 / ETTm1, seeds 42 / 7 / 2026, both with the wd3 head)

Full = pop LIF (나); w/o Neocortex = spkall_lif (same model without the Neocortex). Main = H720 (6 pairs per input length); input 96 / 336 / 720 = 24 / 84 / 180 tokens. Refit code shas (w/o): ['0967e960f', 'dcea605cf']

**claim (main, H720): supported**

## main: H720

| comparison | full MSE / MAE | w/o MSE / MAE | R | full lower / higher | verdict | margin MSE / MAE (+ = full better) | energy | bar | R ETTh1 / ETTm1 (%) |
|---|---|---|---|---|---|---|---|---|---|
| input 96 | 0.46143 / 0.44355 | 0.46074 / 0.44289 | +0.153 % | 2 / 4 | no clear difference | -0.00069 / -0.00066 | 1.00x | below | +0.16 / +0.15 |
| input 336 | 0.44711 / 0.44373 | 0.45210 / 0.44538 | -1.085 % | 4 / 2 | better | +0.00499 / +0.00165 | 1.01x | pass | -1.07 / -1.10 |
| input 720 | 0.46664 / 0.45076 | 0.49236 / 0.45679 | -4.553 % | 6 / 0 | better | +0.02573 / +0.00602 | 1.01x | pass | -7.98 / -1.13 |

| Neocortex effect, input L - input 96 | mean g (%p) | negative / positive | verdict | g ETTh1 / ETTm1 |
|---|---|---|---|---|
| input 336 | -1.239 | 4 / 2 | grows | -1.23 / -1.24 |
| input 720 | -4.707 | 6 / 0 | grows | -8.14 / -1.28 |

## report only

### both wd3, H96 + H720 (12 pairs) (claim by the same rule: supported)

| comparison | full MSE / MAE | w/o MSE / MAE | R | full lower / higher | verdict | margin MSE / MAE (+ = full better) | energy | bar | R ETTh1 / ETTm1 (%) |
|---|---|---|---|---|---|---|---|---|---|
| input 96 | 0.40324 / 0.40480 | 0.40321 / 0.40434 | +0.001 % | 5 / 7 | no clear difference | -0.00003 / -0.00046 | 1.01x | below | -0.16 / +0.16 |
| input 336 | 0.39535 / 0.40718 | 0.39602 / 0.40620 | -0.030 % | 5 / 7 | no clear difference | +0.00067 / -0.00097 | 1.01x | below | +0.14 / -0.20 |
| input 720 | 0.40754 / 0.41525 | 0.42199 / 0.41754 | -2.746 % | 8 / 4 | better | +0.01445 / +0.00229 | 1.01x | pass | -4.19 / -1.30 |

| Neocortex effect, input L - input 96 | mean g (%p) | negative / positive | verdict | g ETTh1 / ETTm1 |
|---|---|---|---|---|
| input 336 | -0.030 | 5 / 7 | no change | +0.30 / -0.37 |
| input 720 | -2.747 | 10 / 2 | grows | -4.03 / -1.47 |

### both wd3, H96 (6 pairs) (claim by the same rule: opposite)

| comparison | full MSE / MAE | w/o MSE / MAE | R | full lower / higher | verdict | margin MSE / MAE (+ = full better) | energy | bar | R ETTh1 / ETTm1 (%) |
|---|---|---|---|---|---|---|---|---|---|
| input 96 | 0.34505 / 0.36604 | 0.34569 / 0.36578 | -0.152 % | 3 / 3 | no clear difference | +0.00064 / -0.00026 | 1.02x | below | -0.48 / +0.18 |
| input 336 | 0.34358 / 0.37062 | 0.33994 / 0.36702 | +1.026 % | 1 / 5 | worse | -0.00364 / -0.00360 | 1.02x | below | +1.36 / +0.70 |
| input 720 | 0.34845 / 0.37973 | 0.35162 / 0.37828 | -0.939 % | 2 / 4 | no clear difference | +0.00317 / -0.00145 | 1.02x | below | -0.40 / -1.48 |

| Neocortex effect, input L - input 96 | mean g (%p) | negative / positive | verdict | g ETTh1 / ETTm1 |
|---|---|---|---|---|
| input 336 | +1.178 | 1 / 5 | shrinks | +1.84 / +0.51 |
| input 720 | -0.787 | 4 / 2 | no change | +0.08 / -1.66 |

### trained heads, H720 (claim by the same rule: supported)

| comparison | full MSE / MAE | w/o MSE / MAE | R | full lower / higher | verdict | margin MSE / MAE (+ = full better) | energy | bar | R ETTh1 / ETTm1 (%) |
|---|---|---|---|---|---|---|---|---|---|
| input 96 | 0.47260 / 0.44800 | 0.47391 / 0.44900 | -0.219 % | 3 / 3 | no clear difference | +0.00131 / +0.00100 | 1.00x | below | -1.72 / +1.28 |
| input 336 | 0.46026 / 0.44791 | 0.46132 / 0.44694 | +0.044 % | 3 / 3 | no clear difference | +0.00106 / -0.00097 | 1.01x | below | -3.10 / +3.19 |
| input 720 | 0.46881 / 0.45419 | 0.50050 / 0.46556 | -5.828 % | 5 / 1 | better | +0.03169 / +0.01137 | 1.01x | pass | -9.77 / -1.88 |

| Neocortex effect, input L - input 96 | mean g (%p) | negative / positive | verdict | g ETTh1 / ETTm1 |
|---|---|---|---|---|
| input 336 | +0.264 | 3 / 3 | no change | -1.38 / +1.90 |
| input 720 | -5.609 | 5 / 1 | grows | -8.05 / -3.16 |

### trained heads, H96 + H720 (claim by the same rule: supported)

| comparison | full MSE / MAE | w/o MSE / MAE | R | full lower / higher | verdict | margin MSE / MAE (+ = full better) | energy | bar | R ETTh1 / ETTm1 (%) |
|---|---|---|---|---|---|---|---|---|---|
| input 96 | 0.41156 / 0.40895 | 0.41199 / 0.40879 | -0.009 % | 6 / 6 | no clear difference | +0.00043 / -0.00016 | 1.01x | below | -1.17 / +1.15 |
| input 336 | 0.40352 / 0.41080 | 0.40354 / 0.40945 | +0.172 % | 5 / 7 | no clear difference | +0.00002 / -0.00135 | 1.01x | below | -1.25 / +1.59 |
| input 720 | 0.41092 / 0.42025 | 0.43219 / 0.42630 | -4.282 % | 9 / 3 | better | +0.02127 / +0.00605 | 1.01x | pass | -6.98 / -1.58 |

| Neocortex effect, input L - input 96 | mean g (%p) | negative / positive | verdict | g ETTh1 / ETTm1 |
|---|---|---|---|---|
| input 336 | +0.181 | 6 / 6 | no change | -0.08 / +0.44 |
| input 720 | -4.273 | 10 / 2 | grows | -5.81 / -2.74 |

### full wd3 - w/o trained head, H720 (claim by the same rule: supported)

| comparison | full MSE / MAE | w/o MSE / MAE | R | full lower / higher | verdict | margin MSE / MAE (+ = full better) | energy | bar | R ETTh1 / ETTm1 (%) |
|---|---|---|---|---|---|---|---|---|---|
| input 96 | 0.46143 / 0.44355 | 0.47391 / 0.44900 | -2.575 % | 6 / 0 | better | +0.01248 / +0.00544 | 1.00x | pass | -4.00 / -1.15 |
| input 336 | 0.44711 / 0.44373 | 0.46132 / 0.44694 | -2.922 % | 5 / 1 | better | +0.01421 / +0.00321 | 1.01x | pass | -4.64 / -1.21 |
| input 720 | 0.46664 / 0.45076 | 0.50050 / 0.46556 | -6.450 % | 6 / 0 | better | +0.03386 / +0.01479 | 1.01x | pass | -8.84 / -4.06 |

| Neocortex effect, input L - input 96 | mean g (%p) | negative / positive | verdict | g ETTh1 / ETTm1 |
|---|---|---|---|---|
| input 336 | -0.347 | 4 / 2 | no change | -0.64 / -0.06 |
| input 720 | -3.876 | 5 / 1 | grows | -4.84 / -2.91 |

### each model, input L - input 96 (H720)

| comparison | full MSE / MAE | w/o MSE / MAE | R | full lower / higher | verdict | margin MSE / MAE (+ = full better) | energy | bar | R ETTh1 / ETTm1 (%) |
|---|---|---|---|---|---|---|---|---|---|
| full wd3 L336 | 0.44711 / 0.44373 | 0.46143 / 0.44355 | -3.182 % | 3 / 3 | no clear difference | +0.01432 / -0.00018 | 3.49x | below | +1.86 / -8.22 |
| full wd3 L720 | 0.46664 / 0.45076 | 0.46143 / 0.44355 | +1.005 % | 3 / 3 | no clear difference | -0.00521 / -0.00721 | 7.49x | below | +8.86 / -6.85 |
| w/o wd3 L336 | 0.45210 / 0.44538 | 0.46074 / 0.44289 | -1.945 % | 3 / 3 | no clear difference | +0.00864 / -0.00249 | 3.49x | below | +3.17 / -7.06 |
| w/o wd3 L720 | 0.49236 / 0.45679 | 0.46074 / 0.44289 | +6.674 % | 3 / 3 | no clear difference | -0.03163 / -0.01389 | 7.47x | below | +19.00 / -5.65 |

## per cell (mean of 3 seeds), MSE / MAE; energy uJ (mean of the 4 cells)

| model | input | ETTh1 H96 | ETTh1 H720 | ETTm1 H96 | ETTm1 H720 | energy |
|---|---|---|---|---|---|---|
| full wd3 | 96 | 0.3749 / 0.3877 | 0.4687 / 0.4583 | 0.3152 / 0.3444 | 0.4541 / 0.4288 | 19.68 |
| full wd3 | 336 | 0.3920 / 0.4031 | 0.4774 / 0.4732 | 0.2952 / 0.3382 | 0.4168 / 0.4143 | 68.71 |
| full wd3 | 720 | 0.3962 / 0.4136 | 0.5103 / 0.4833 | 0.3007 / 0.3458 | 0.4230 / 0.4182 | 147.35 |
| w/o Neocortex wd3 | 96 | 0.3767 / 0.3876 | 0.4680 / 0.4578 | 0.3146 / 0.3440 | 0.4535 / 0.4280 | 19.52 |
| w/o Neocortex wd3 | 336 | 0.3867 / 0.3989 | 0.4828 / 0.4754 | 0.2932 / 0.3351 | 0.4215 / 0.4154 | 68.12 |
| w/o Neocortex wd3 | 720 | 0.3979 / 0.4127 | 0.5569 / 0.4942 | 0.3054 / 0.3438 | 0.4278 / 0.4193 | 145.89 |
| full trained head | 96 | 0.3753 / 0.3884 | 0.4799 / 0.4605 | 0.3258 / 0.3514 | 0.4653 / 0.4355 | 19.68 |
| full trained head | 336 | 0.3883 / 0.4039 | 0.4852 / 0.4717 | 0.3053 / 0.3435 | 0.4354 / 0.4241 | 68.71 |
| full trained head | 720 | 0.3971 / 0.4202 | 0.5051 / 0.4822 | 0.3089 / 0.3524 | 0.4325 / 0.4262 | 147.35 |
| w/o Neocortex trained head | 96 | 0.3777 / 0.3882 | 0.4884 / 0.4650 | 0.3225 / 0.3489 | 0.4594 / 0.4330 | 19.52 |
| w/o Neocortex trained head | 336 | 0.3860 / 0.4010 | 0.5007 / 0.4760 | 0.3055 / 0.3429 | 0.4220 / 0.4178 | 68.12 |
| w/o Neocortex trained head | 720 | 0.4145 / 0.4219 | 0.5599 / 0.5017 | 0.3133 / 0.3522 | 0.4411 / 0.4294 | 145.89 |

## per seed MSE, H720 (seeds 42, 7, 2026)

| model | input | ETTh1 | ETTm1 |
|---|---|---|---|
| full wd3 | 96 | 0.4705, 0.4683, 0.4674 | 0.4548, 0.4536, 0.4541 |
| full wd3 | 336 | 0.4728, 0.4836, 0.4758 | 0.4133, 0.4141, 0.4230 |
| full wd3 | 720 | 0.5038, 0.5153, 0.5116 | 0.4194, 0.4205, 0.4292 |
| w/o Neocortex wd3 | 96 | 0.4688, 0.4717, 0.4635 | 0.4558, 0.4517, 0.4529 |
| w/o Neocortex wd3 | 336 | 0.4753, 0.4784, 0.4945 | 0.4191, 0.4251, 0.4201 |
| w/o Neocortex wd3 | 720 | 0.6050, 0.5245, 0.5412 | 0.4281, 0.4258, 0.4295 |

wd3 refit epochs, H720 (ETTh1 x3, ETTm1 x3): full L96 [10, 2, 2, 2, 2, 3]; full L336 [0, 0, 0, 0, 0, 0]; full L720 [1, 1, 1, 0, 0, 0]; wo L96 [2, 3, 3, 3, 1, 3]; wo L336 [0, 0, 0, 1, 1, 1]; wo L720 [1, 2, 0, 0, 0, 0]
