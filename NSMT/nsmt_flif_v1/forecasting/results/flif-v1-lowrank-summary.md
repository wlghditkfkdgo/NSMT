# S3 low-rank head at patch 8 (suite flif-v1-ett-lowrank, code 1f18b5ef8): pop LIF (나) and Spikformer(DE), ETTh2 / ETTm2 x H96 / H720 x seeds 42 / 7 / 2026

reproduction Spikformer(DE) ETTh2 H96 seed 42: 31 shared fields equal (mse 0.287915, mae 0.333078)
reproduction pop LIF (나) ETTh2 H96 seed 42: 31 shared fields equal (mse 0.289432, mae 0.333364)

## rank chosen on validation (mean best-validation L1 over H96 / H720 x 3 seeds)

| model | dataset | r=16 | r=64 | chosen |
|---|---|---|---|---|
| pop LIF (나) | ETTh2 | 0.427821 | 0.425552 | 64 |
| pop LIF (나) | ETTm2 | 0.300405 | 0.300124 | 64 |
| Spikformer(DE) | ETTh2 | 0.425662 | 0.424736 | 64 |
| Spikformer(DE) | ETTm2 | 0.299451 | 0.299402 | 64 |

## pre-registered verdicts

| comparison A - B | R | A lower / higher | verdict | A MSE / MAE | B MSE / MAE | margin MSE / MAE | energy A / B | adoption bar |
|---|---|---|---|---|---|---|---|---|
| L1 pop LIF (나) P8 low-rank - Spikformer(DE) P8 low-rank | +0.57 % | 5 / 7 | no clear difference | 0.32403 / 0.35627 | 0.32202 / 0.35539 | -0.0020 / -0.0009 | 1.01x | below |
| L2 pop LIF (나) P8 low-rank - pop LIF (나) P8 flat | +0.27 % | 7 / 5 | no clear difference | 0.32403 / 0.35627 | 0.32301 / 0.35520 | -0.0010 / -0.0011 | 0.38x | below |
| L3 pop LIF (나) P8 low-rank - pop LIF (나) P32 flat (current base) | +1.04 % | 1 / 11 | worse | 0.32403 / 0.35627 | 0.32038 / 0.35311 | -0.0036 / -0.0032 | 1.22x | below |

## report only

| comparison A - B | R | A lower / higher | verdict | A MSE / MAE | B MSE / MAE | margin MSE / MAE | energy A / B | adoption bar |
|---|---|---|---|---|---|---|---|---|
| Spikformer(DE) P8 low-rank - Spikformer(DE) P8 flat | -0.57 % | 9 / 3 | no clear difference | 0.32202 / 0.35539 | 0.32418 / 0.35639 | +0.0022 / +0.0010 | 0.37x | below |
| Spikformer(DE) P8 low-rank - Spikformer(DE) P32 flat | +0.68 % | 4 / 8 | no clear difference | 0.32202 / 0.35539 | 0.31974 / 0.35301 | -0.0023 / -0.0024 | 1.26x | below |
| pop LIF (나) P8 low-rank - Spikformer(DE) P32 flat | +1.24 % | 1 / 11 | worse | 0.32403 / 0.35627 | 0.31974 / 0.35301 | -0.0043 / -0.0033 | 1.27x | below |
| flat heads: pop LIF (나) P8 - Spikformer(DE) P8 | -0.27 % | 8 / 4 | no clear difference | 0.32301 / 0.35520 | 0.32418 / 0.35639 | +0.0012 / +0.0012 | 1.00x | pass |
| pop LIF (나) P8 low-rank r16 - pop LIF (나) P8 flat | +0.55 % | 5 / 7 | no clear difference | 0.32487 / 0.35668 | 0.32301 / 0.35520 | -0.0019 / -0.0015 | 0.26x | below |
| pop LIF (나) P8 low-rank r64 - pop LIF (나) P8 flat | +0.27 % | 7 / 5 | no clear difference | 0.32403 / 0.35627 | 0.32301 / 0.35520 | -0.0010 / -0.0011 | 0.38x | below |
| Spikformer(DE) P8 low-rank r16 - Spikformer(DE) P8 flat | -0.35 % | 8 / 4 | no clear difference | 0.32269 / 0.35539 | 0.32418 / 0.35639 | +0.0015 / +0.0010 | 0.26x | below |
| Spikformer(DE) P8 low-rank r64 - Spikformer(DE) P8 flat | -0.57 % | 9 / 3 | no clear difference | 0.32202 / 0.35539 | 0.32418 / 0.35639 | +0.0022 / +0.0010 | 0.37x | below |

## per cell: test MSE / MAE, mean (seeds 42 / 7 / 2026 MSE)

| model | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | 4-cell mean | energy uJ | rho_neo | best epochs |
|---|---|---|---|---|---|---|---|---|
| pop LIF (나) P8 low-rank (r*) | 0.2930 / 0.3366 (0.2918 / 0.2983 / 0.2890) | 0.4238 / 0.4392 (0.4200 / 0.4227 / 0.4286) | 0.1761 / 0.2535 (0.1760 / 0.1765 / 0.1759) | 0.4032 / 0.3958 (0.4033 / 0.4015 / 0.4049) | 0.32403 / 0.35627 | 9.74 | 3.521 % | median 1.0 |
| Spikformer(DE) P8 low-rank (r*) | 0.2875 / 0.3339 (0.2864 / 0.2876 / 0.2886) | 0.4200 / 0.4380 (0.4114 / 0.4289 / 0.4196) | 0.1769 / 0.2538 (0.1768 / 0.1764 / 0.1774) | 0.4037 / 0.3959 (0.4039 / 0.4037 / 0.4036) | 0.32202 / 0.35539 | 9.66 | nan % | median 1.0 |
| pop LIF (나) P8 flat | 0.2912 / 0.3352 (0.2894 / 0.2932 / 0.2911) | 0.4208 / 0.4371 (0.4214 / 0.4234 / 0.4177) | 0.1763 / 0.2530 (0.1766 / 0.1767 / 0.1756) | 0.4037 / 0.3954 (0.4037 / 0.4026 / 0.4048) | 0.32301 / 0.35520 | 25.90 | 3.599 % | median 1.5 |
| Spikformer(DE) P8 flat | 0.2903 / 0.3355 (0.2879 / 0.2890 / 0.2940) | 0.4249 / 0.4403 (0.4186 / 0.4349 / 0.4213) | 0.1767 / 0.2534 (0.1767 / 0.1768 / 0.1765) | 0.4048 / 0.3963 (0.4065 / 0.4045 / 0.4035) | 0.32418 / 0.35639 | 25.82 | nan % | median 1.5 |
| pop LIF (나) P32 flat (base) | 0.2887 / 0.3331 (0.2877 / 0.2892 / 0.2892) | 0.4167 / 0.4330 (0.4151 / 0.4183 / 0.4167) | 0.1756 / 0.2526 (0.1759 / 0.1764 / 0.1745) | 0.4005 / 0.3937 (0.4017 / 0.3996 / 0.4003) | 0.32038 / 0.35311 | 7.98 | 0.224 % | median 3.0 |
| Spikformer(DE) P32 flat | 0.2880 / 0.3326 (0.2869 / 0.2876 / 0.2894) | 0.4150 / 0.4325 (0.4171 / 0.4128 / 0.4153) | 0.1753 / 0.2532 (0.1749 / 0.1757 / 0.1754) | 0.4006 / 0.3937 (0.4021 / 0.4000 / 0.3997) | 0.31974 / 0.35301 | 7.68 | nan % | median 2.5 |
| pop LIF (나) P8 low-rank r16 | 0.2959 / 0.3397 (0.2981 / 0.2982 / 0.2914) | 0.4227 / 0.4375 (0.4328 / 0.4186 / 0.4165) | 0.1761 / 0.2530 (0.1755 / 0.1771 / 0.1756) | 0.4049 / 0.3966 (0.4052 / 0.4056 / 0.4039) | 0.32487 / 0.35668 | 6.83 | 3.654 % | median 1.5 |
| pop LIF (나) P8 low-rank r64 | 0.2930 / 0.3366 (0.2918 / 0.2983 / 0.2890) | 0.4238 / 0.4392 (0.4200 / 0.4227 / 0.4286) | 0.1761 / 0.2535 (0.1760 / 0.1765 / 0.1759) | 0.4032 / 0.3958 (0.4033 / 0.4015 / 0.4049) | 0.32403 / 0.35627 | 9.74 | 3.521 % | median 1.0 |
| Spikformer(DE) P8 low-rank r16 | 0.2908 / 0.3358 (0.2872 / 0.2936 / 0.2916) | 0.4209 / 0.4374 (0.4202 / 0.4221 / 0.4203) | 0.1765 / 0.2531 (0.1759 / 0.1770 / 0.1767) | 0.4025 / 0.3953 (0.4043 / 0.4017 / 0.4016) | 0.32269 / 0.35539 | 6.81 | nan % | median 2.0 |
| Spikformer(DE) P8 low-rank r64 | 0.2875 / 0.3339 (0.2864 / 0.2876 / 0.2886) | 0.4200 / 0.4380 (0.4114 / 0.4289 / 0.4196) | 0.1769 / 0.2538 (0.1768 / 0.1764 / 0.1774) | 0.4037 / 0.3959 (0.4039 / 0.4037 / 0.4036) | 0.32202 / 0.35539 | 9.66 | nan % | median 1.0 |

SpikF paper 4-cell mean 0.3215 / 0.355: margins (positive = better) pop LIF (나) P8 low-rank (r*) -0.0025 / -0.0013; Spikformer(DE) P8 low-rank (r*) -0.0005 / -0.0004; pop LIF (나) P8 flat -0.0015 / -0.0002; Spikformer(DE) P8 flat -0.0027 / -0.0014; pop LIF (나) P32 flat (base) +0.0011 / +0.0019; Spikformer(DE) P32 flat +0.0018 / +0.0020
