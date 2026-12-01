# ETT token-mean head (suite flif-v1-ett-hmean, NSMT script settings)

## Test accuracy (seed means; cells ETTh1 H96 / ETTh1 H720 / ETTm1 H96 / ETTm1 H720)

| arm | head | ETTh1 H96 MSE / MAE | ETTh1 H720 MSE / MAE | ETTm1 H96 MSE / MAE | ETTm1 H720 MSE / MAE | avg MSE / MAE | energy uJ (syops) |
|---|---|---|---|---|---|---|---|
| base | flat | 0.3783 / 0.3889 | 0.4843 / 0.4607 | 0.3240 / 0.3496 | 0.4636 / 0.4346 | 0.4125 / 0.4084 | 20.49 |
| base | mean | 0.7333 / 0.5210 | 0.7072 / 0.5734 | 0.3614 / 0.3816 | 0.4956 / 0.4587 | 0.5744 / 0.4837 | 6.87 |
| memoryless | flat | 0.3824 / 0.3894 | 0.4898 / 0.4609 | 0.3222 / 0.3507 | 0.4600 / 0.4327 | 0.4136 / 0.4084 | 20.22 |
| memoryless | mean | 0.7328 / 0.5227 | 0.7017 / 0.5705 | 0.7343 / 0.5066 | 0.7728 / 0.5418 | 0.7354 / 0.5354 | 5.72 |
| sfde | flat | 0.3798 / 0.3885 | 0.4828 / 0.4616 | 0.3268 / 0.3530 | 0.4660 / 0.4343 | 0.4138 / 0.4093 | 19.49 |
| sfde | mean | 0.6665 / 0.5030 | 0.7034 / 0.5654 | 0.3484 / 0.3731 | 0.4828 / 0.4506 | 0.5503 / 0.4730 | 6.01 |
| sfde_pe0 | flat | 0.3757 / 0.3876 | 0.4893 / 0.4644 | 0.3270 / 0.3527 | 0.4616 / 0.4322 | 0.4134 / 0.4092 | 19.47 |
| sfde_pe0 | mean | 0.7414 / 0.5239 | 0.7048 / 0.5671 | 0.6572 / 0.4933 | 0.7650 / 0.5412 | 0.7171 / 0.5314 | 5.33 |

## Accuracy comparisons

| comparison | MSE R % (ETTh1 H96 / ETTh1 H720 / ETTm1 H96 / ETTm1 H720) | lower / higher | verdict | MAE R % | verdict | mean d MSE / MAE | energy A/B | adoption |
|---|---|---|---|---|---|---|---|---|
| M1 base vs memoryless (mean head) | -21.44 (+0.09 / +0.79 / -50.77 / -35.87) | 9 / 3 | A better | -9.95 | A better | -0.16103 / -0.05170 | 1.152 | pass |
| M2 base vs sfde_pe0 (mean head) | -20.24 (-1.09 / +0.35 / -45.00 / -35.21) | 11 / 1 | A better | -9.33 | A better | -0.14271 / -0.04770 | 1.248 | pass |
| M3 base vs sfde (mean head) | +4.99 (+13.03 / +0.55 / +3.73 / +2.66) | 3 / 9 | A worse | +2.35 | A worse | +0.02410 / +0.01067 | 1.136 | no |
| M4 sfde vs sfde_pe0 (mean head) | -23.53 (-10.06 / -0.19 / -46.98 / -36.89) | 9 / 3 | A better | -11.35 | A better | -0.16681 / -0.05837 | 1.097 | pass |
| F1 base vs memoryless (flat head) | -0.20 (-1.08 / -1.09 / +0.57 / +0.81) | 8 / 4 | no clear difference | -0.01 | no clear difference | -0.00105 / +0.00003 | 1.015 | no |
| F2 base vs sfde_pe0 (flat head) | -0.20 (+0.68 / -1.02 / -0.93 / +0.47) | 6 / 6 | no clear difference | -0.19 | no clear difference | -0.00086 / -0.00077 | 1.075 | no |
| F3 base vs sfde (flat head) | -0.36 (-0.40 / +0.30 / -0.84 / -0.49) | 6 / 6 | no clear difference | -0.24 | no clear difference | -0.00131 / -0.00090 | 1.074 | no |
| F4 sfde vs sfde_pe0 (flat head) | +0.16 (+1.09 / -1.33 / -0.08 / +0.96) | 6 / 6 | no clear difference | +0.05 | no clear difference | +0.00045 / +0.00013 | 1.001 | no |
| H base: mean head vs flat head | +39.60 (+93.88 / +46.08 / +11.55 / +6.91) | 0 / 12 | A worse | +18.29 | A worse | +0.16183 / +0.07524 | 0.453 | no |
| H memoryless: mean head vs flat head | +82.74 (+91.63 / +43.29 / +128.02 / +68.02) | 0 / 12 | A worse | +31.93 | A worse | +0.32181 / +0.12698 | 0.399 | no |
| H sfde: mean head vs flat head | +32.93 (+75.74 / +45.73 / +6.64 / +3.62) | 0 / 12 | A worse | +15.35 | A worse | +0.13642 / +0.06367 | 0.436 | no |
| H sfde_pe0: mean head vs flat head | +77.03 (+97.32 / +44.06 / +100.94 / +65.77) | 0 / 12 | A worse | +30.60 | A worse | +0.30368 / +0.12217 | 0.397 | no |

## Order (test-time shuffle, no training)

| arm | head | shuffle | MSE R % (ETTh1 H96 / ETTh1 H720 / ETTm1 H96 / ETTm1 H720) | runs higher | max abs % | MAE R % | verdict |
|---|---|---|---|---|---|---|---|
| base | flat | mixer | +6.50 (+2.58 / +3.29 / +8.39 / +11.74) | 12 / 12 | 16.620 | +2.86 | order used |
| base | flat | head | +93.78 (+103.30 / +62.66 / +136.89 / +72.26) | 12 / 12 | 138.364 | +45.45 | order used |
| base | flat | full | +98.45 (+105.21 / +65.03 / +143.42 / +80.12) | 12 / 12 | 149.823 | +48.13 | order used |
| base | mean | mixer | +59.76 (+0.25 / +0.64 / +170.19 / +67.96) | 10 / 12 | 182.530 | +27.29 | order used |
| base | mean | head | -0.00 (-0.00 / +0.00 / +0.00 / +0.00) | 1 / 12 | 0.000 | +0.00 | no evidence |
| base | mean | full | +59.76 (+0.25 / +0.64 / +170.19 / +67.96) | 10 / 12 | 182.530 | +27.29 | order used |
| memoryless | flat | mixer | +0.00 (-0.00 / +0.00 / +0.00 / +0.00) | 2 / 12 | 0.000 | -0.00 | no evidence |
| memoryless | flat | head | +94.98 (+102.52 / +61.57 / +141.64 / +74.18) | 12 / 12 | 143.732 | +45.58 | order used |
| memoryless | flat | full | +94.98 (+102.52 / +61.57 / +141.64 / +74.18) | 12 / 12 | 143.732 | +45.58 | order used |
| memoryless | mean | mixer | +0.00 (+0.00 / +0.00 / +0.00 / +0.00) | 3 / 12 | 0.000 | +0.00 | no evidence |
| memoryless | mean | head | +0.00 (+0.00 / +0.00 / +0.00 / +0.00) | 3 / 12 | 0.000 | +0.00 | no evidence |
| memoryless | mean | full | +0.00 (+0.00 / +0.00 / +0.00 / +0.00) | 3 / 12 | 0.000 | +0.00 | no evidence |
| sfde | flat | mixer | +3.13 (+0.92 / +1.01 / +1.33 / +9.26) | 12 / 12 | 13.104 | +1.19 | order used |
| sfde | flat | head | +94.34 (+103.77 / +64.03 / +136.63 / +72.93) | 12 / 12 | 139.284 | +45.68 | order used |
| sfde | flat | full | +96.72 (+103.85 / +64.79 / +138.85 / +79.42) | 12 / 12 | 143.148 | +47.15 | order used |
| sfde | mean | mixer | +49.50 (+13.61 / +0.14 / +116.92 / +67.32) | 11 / 12 | 119.679 | +22.56 | order used |
| sfde | mean | head | -0.00 (+0.00 / -0.00 / -0.00 / -0.00) | 0 / 12 | 0.000 | -0.00 | no evidence |
| sfde | mean | full | +49.50 (+13.61 / +0.14 / +116.92 / +67.32) | 11 / 12 | 119.679 | +22.56 | order used |
| sfde_pe0 | flat | mixer | +0.00 (+0.00 / +0.00 / +0.00 / -0.00) | 3 / 12 | 0.000 | +0.00 | no evidence |
| sfde_pe0 | flat | head | +94.44 (+104.63 / +63.07 / +136.97 / +73.11) | 12 / 12 | 140.410 | +45.33 | order used |
| sfde_pe0 | flat | full | +94.44 (+104.63 / +63.07 / +136.97 / +73.11) | 12 / 12 | 140.410 | +45.33 | order used |
| sfde_pe0 | mean | mixer | +0.00 (+0.00 / +0.00 / +0.00 / +0.00) | 2 / 12 | 0.000 | +0.00 | no evidence |
| sfde_pe0 | mean | head | +0.00 (+0.00 / +0.00 / +0.00 / +0.00) | 2 / 12 | 0.000 | +0.00 | no evidence |
| sfde_pe0 | mean | full | +0.00 (+0.00 / +0.00 / +0.00 / +0.00) | 2 / 12 | 0.000 | +0.00 | no evidence |

D1 (main) base mean-head mixer shuffle: **order used**
D2 d_base(mixer) - d_sfde(SSA), mean head: mean +10.26 %p (cells -13.36 / +0.50 / +53.27 / +0.64), larger 6 / smaller 6 -> **no difference**

Order claim with the order-blind (token-mean) head: **supported with accuracy**
