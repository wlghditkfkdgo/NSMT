# Input-length test at patch 8 / stride 4 (ETTh1 / ETTm1, H96 / H720, seeds 42 / 7 / 2026)

A = pop LIF (나) with the wd3 head refit, B = Spikformer(DE) with its trained head (user decision 1 (나)).
code shas: {'96': ['e39f0d32d'], '336': ['89bd3e61a'], '720': ['89bd3e61a']}, refit ['89bd3e61a']; tokens per input length: {'96': [24], '336': [84], '720': [180]}

**overall: not supported**

## G1 (main): pop LIF (나) wd3, input L - input 96

| A - B | A MSE / MAE | B MSE / MAE | R | A lower / higher | verdict | margin MSE / MAE (+ = A better) | energy A / B | bar |
|---|---|---|---|---|---|---|---|---|
| A input 336 - A input 96 | 0.39535 / 0.40718 | 0.40324 / 0.40480 | -2.039 % | 6 / 6 | no clear difference | +0.00789 / -0.00238 | 3.49x | below |
| A input 720 - A input 96 | 0.40754 / 0.41525 | 0.40324 / 0.40480 | +0.773 % | 6 / 6 | no clear difference | -0.00430 / -0.01045 | 7.49x | below |

## G2 (main): gap change, (A - B at input L) - (A - B at input 96), %p per pair

| input | mean g (%p) | negative / positive | verdict |
|---|---|---|---|
| 336 | +0.131 | 7 / 5 | no change |
| 720 | -3.272 | 10 / 2 | grows |

## G3: A - B at each input length

| A - B | A MSE / MAE | B MSE / MAE | R | A lower / higher | verdict | margin MSE / MAE (+ = A better) | energy A / B | bar |
|---|---|---|---|---|---|---|---|---|
| input 96 | 0.40324 / 0.40480 | 0.41199 / 0.40879 | -2.029 % | 11 / 1 | better | +0.00875 / +0.00400 | 1.01x | pass |
| input 336 | 0.39535 / 0.40718 | 0.40354 / 0.40945 | -1.898 % | 9 / 3 | better | +0.00820 / +0.00228 | 1.01x | pass |
| input 720 | 0.40754 / 0.41525 | 0.43219 / 0.42630 | -5.301 % | 12 / 0 | better | +0.02465 / +0.01105 | 1.01x | pass |

## G4: Spikformer(DE), input L - input 96

| A - B | A MSE / MAE | B MSE / MAE | R | A lower / higher | verdict | margin MSE / MAE (+ = A better) | energy A / B | bar |
|---|---|---|---|---|---|---|---|---|
| B input 336 - B input 96 | 0.40354 / 0.40945 | 0.41199 / 0.40879 | -2.151 % | 7 / 5 | no clear difference | +0.00845 / -0.00066 | 3.49x | below |
| B input 720 - B input 96 | 0.43219 / 0.42630 | 0.41199 / 0.40879 | +4.398 % | 6 / 6 | no clear difference | -0.02020 / -0.01751 | 7.47x | below |

## report only

| A - B | A MSE / MAE | B MSE / MAE | R | A lower / higher | verdict | margin MSE / MAE (+ = A better) | energy A / B | bar |
|---|---|---|---|---|---|---|---|---|
| trained pop head: A input 336 - A input 96 | 0.40352 / 0.41080 | 0.41156 / 0.40895 | -2.035 % | 6 / 6 | no clear difference | +0.00804 / -0.00185 | 3.49x | below |
| trained pop head: A input 720 - A input 96 | 0.41092 / 0.42025 | 0.41156 / 0.40895 | -0.277 % | 6 / 6 | no clear difference | +0.00064 / -0.01129 | 7.49x | below |
| trained pop head: A - B at input 96 | 0.41156 / 0.40895 | 0.41199 / 0.40879 | -0.009 % | 6 / 6 | no clear difference | +0.00043 / -0.00016 | 1.01x | below |
| trained pop head: A - B at input 336 | 0.40352 / 0.41080 | 0.40354 / 0.40945 | +0.172 % | 5 / 7 | no clear difference | +0.00002 / -0.00135 | 1.01x | below |
| trained pop head: A - B at input 720 | 0.41092 / 0.42025 | 0.43219 / 0.42630 | -4.282 % | 9 / 3 | better | +0.02127 / +0.00605 | 1.01x | pass |
| A input 720 - A input 336 | 0.40754 / 0.41525 | 0.39535 / 0.40718 | +2.828 % | 0 / 12 | worse | -0.01220 / -0.00807 | 2.14x | below |
| B input 720 - B input 336 | 0.43219 / 0.42630 | 0.40354 / 0.40945 | +6.596 % | 2 / 10 | worse | -0.02865 / -0.01685 | 2.14x | below |
| pop wd3 - pop trained head, input 96 | 0.40324 / 0.40480 | 0.41156 / 0.40895 | -2.016 % | 10 / 2 | better | +0.00832 / +0.00416 | 1.00x | pass |
| pop wd3 - pop trained head, input 336 | 0.39535 / 0.40718 | 0.40352 / 0.41080 | -2.053 % | 9 / 3 | better | +0.00817 / +0.00363 | 1.00x | pass |
| pop wd3 - pop trained head, input 720 | 0.40754 / 0.41525 | 0.41092 / 0.42025 | -0.971 % | 10 / 2 | no clear difference | +0.00338 / +0.00500 | 1.00x | pass |

| trained pop head gap change | mean g (%p) | negative / positive | verdict |
|---|---|---|---|
| input 336 | +0.181 | 6 / 6 | no change |
| input 720 | -4.273 | 10 / 2 | grows |

## per cell (mean of 3 seeds, MSE / MAE)

| model | input | ETTh1 H96 | ETTh1 H720 | ETTm1 H96 | ETTm1 H720 | 4-cell mean |
|---|---|---|---|---|---|---|
| pop LIF (나) wd3 | input 96 | 0.3749 / 0.3877 | 0.4687 / 0.4583 | 0.3152 / 0.3444 | 0.4541 / 0.4288 | 0.40324 / 0.40480 |
| pop LIF (나) wd3 | input 336 | 0.3920 / 0.4031 | 0.4774 / 0.4732 | 0.2952 / 0.3382 | 0.4168 / 0.4143 | 0.39535 / 0.40718 |
| pop LIF (나) wd3 | input 720 | 0.3962 / 0.4136 | 0.5103 / 0.4833 | 0.3007 / 0.3458 | 0.4230 / 0.4182 | 0.40754 / 0.41525 |
| pop LIF (나) trained head | input 96 | 0.3753 / 0.3884 | 0.4799 / 0.4605 | 0.3258 / 0.3514 | 0.4653 / 0.4355 | 0.41156 / 0.40895 |
| pop LIF (나) trained head | input 336 | 0.3883 / 0.4039 | 0.4852 / 0.4717 | 0.3053 / 0.3435 | 0.4354 / 0.4241 | 0.40352 / 0.41080 |
| pop LIF (나) trained head | input 720 | 0.3971 / 0.4202 | 0.5051 / 0.4822 | 0.3089 / 0.3524 | 0.4325 / 0.4262 | 0.41092 / 0.42025 |
| Spikformer(DE) trained head | input 96 | 0.3777 / 0.3882 | 0.4884 / 0.4650 | 0.3225 / 0.3489 | 0.4594 / 0.4330 | 0.41199 / 0.40879 |
| Spikformer(DE) trained head | input 336 | 0.3860 / 0.4010 | 0.5007 / 0.4760 | 0.3055 / 0.3429 | 0.4220 / 0.4178 | 0.40354 / 0.40945 |
| Spikformer(DE) trained head | input 720 | 0.4145 / 0.4219 | 0.5599 / 0.5017 | 0.3133 / 0.3522 | 0.4411 / 0.4294 | 0.43219 / 0.42630 |
| SpikF (paper) | | 0.379 / 0.391 | 0.474 / 0.459 | 0.317 / 0.345 | 0.461 / 0.430 | 0.40775 / 0.40625 |

## energy (syn_energy_uJ, 4-cell mean)

| model | input 96 | input 336 | input 720 |
|---|---|---|---|
| pop | 19.68 | 68.71 | 147.35 |
| sf | 19.52 | 68.12 | 145.89 |

## per seed MSE (seeds 42, 7, 2026)

| model | input | ETTh1 H96 | ETTh1 H720 | ETTm1 H96 | ETTm1 H720 |
|---|---|---|---|---|---|
| pop wd3 | input 96 | 0.3753, 0.3751, 0.3742 | 0.4705, 0.4683, 0.4674 | 0.3132, 0.3166, 0.3158 | 0.4548, 0.4536, 0.4541 |
| pop wd3 | input 336 | 0.3896, 0.4025, 0.3838 | 0.4728, 0.4836, 0.4758 | 0.2927, 0.2954, 0.2975 | 0.4133, 0.4141, 0.4230 |
| pop wd3 | input 720 | 0.3987, 0.4056, 0.3842 | 0.5038, 0.5153, 0.5116 | 0.2980, 0.3000, 0.3042 | 0.4194, 0.4205, 0.4292 |
| sf | input 96 | 0.3767, 0.3825, 0.3739 | 0.4797, 0.4996, 0.4859 | 0.3270, 0.3210, 0.3195 | 0.4606, 0.4586, 0.4590 |
| sf | input 336 | 0.3847, 0.3840, 0.3894 | 0.5031, 0.4964, 0.5026 | 0.2969, 0.3012, 0.3184 | 0.4198, 0.4279, 0.4182 |
| sf | input 720 | 0.4045, 0.4236, 0.4153 | 0.5698, 0.5517, 0.5582 | 0.3242, 0.3006, 0.3151 | 0.4456, 0.4458, 0.4318 |

wd3 refit epochs per input length (ETTh1 H96 x3, ETTh1 H720 x3, ETTm1 H96 x3, ETTm1 H720 x3): {'96': [7, 12, 7, 10, 2, 2, 1, 3, 1, 2, 2, 3], '336': [4, 6, 3, 0, 0, 0, 1, 1, 1, 0, 0, 0], '720': [2, 7, 4, 1, 1, 1, 3, 1, 2, 0, 0, 0]}
