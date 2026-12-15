# qa17: E18 bounded attention + prefix (ETTh2 H96), P32 / S32 (ETT, MIT-BIH validation stage) (sha 713b3c335)

Gates PASS: 4 rows, seed 42, each = its stored row in every field but time_s / sha / dir (G:F:ETTh2:96, G:F:ETTh2:720, G:D:ETTh2:720, G:MIT:F16:0). 75 new rows read; 75 run folders checked.

## E18 (ETTh2 H96, input 336 = prefix 240 + recent 96, bias on, 3 seeds)

Rule: r = MSE_A / MSE_B - 1 per seed; better = R <= -1 % and 3 / 3 seeds; bar = MSE and MAE margins >= 0.001 and energy <= 1.5x.

| comparison | r per seed (%) | R (%) | A lower | verdict | margin MSE / MAE | energy | bar | efficiency | rounding |
|---|---|---|---|---|---|---|---|---|---|
| A: D83 - D24 (all tokens in attention vs recent only) | -3.35 / -2.94 / -2.84 | -3.04 | 3 / 3 | better | +0.0087 / +0.0006 | 2.415x | below | - | stable |
| HU: F-FR | +3.32 / +2.00 / +1.25 | +2.19 | 0 / 3 | worse | -0.0063 / -0.0049 | 1.181x | below | - | stable |
| HU: F-P | +3.35 / +2.66 / +0.02 | +2.01 | 0 / 3 | worse | -0.0058 / -0.0047 | 1.184x | below | - | stable |
| HU: F-FC | +1.74 / -0.93 / -0.60 | +0.07 | 2 / 3 | no clear difference | -0.0002 / -0.0021 | 1.032x | below | - | stable |
| direct: F - L | +3.82 / +0.79 / -0.37 | +1.41 | 1 / 3 | no clear difference | -0.0040 / -0.0013 | 0.990x | below | - | stable |
| report: F-M | +3.43 / +2.97 / -1.04 | +1.78 | 1 / 3 | no clear difference | -0.0051 / -0.0039 | 1.182x | below | - | stable |
| report: F-FS | +2.94 / +2.31 / -2.83 | +0.81 | 1 / 3 | no clear difference | -0.0022 / -0.0005 | 1.002x | below | - | stable |
| report: L-LR | -0.97 / +1.67 / +0.75 | +0.49 | 1 / 3 | no clear difference | -0.0014 / -0.0032 | 1.183x | below | - | stable |
| report: FS-FR | +0.37 / -0.30 / +4.21 | +1.42 | 1 / 3 | no clear difference | -0.0041 / -0.0044 | 1.179x | below | - | stable |
| report: FC-FR | +1.56 / +2.96 / +1.86 | +2.13 | 0 / 3 | worse | -0.0061 / -0.0029 | 1.144x | below | - | stable |
| report: P-M | +0.07 / +0.30 / -1.06 | -0.23 | 1 / 3 | no clear difference | +0.0007 / +0.0008 | 0.998x | below | - | stable |
| report: FR-D24 | +0.43 / +0.84 / -0.22 | +0.35 | 1 / 3 | no clear difference | -0.0010 / -0.0006 | 0.998x | below | - | stable |
| report: F-D24 | +3.77 / +2.86 / +1.03 | +2.55 | 0 / 3 | worse | -0.0073 / -0.0055 | 1.179x | below | - | stable |
| report: F-D83 | +7.36 / +5.97 / +3.99 | +5.77 | 0 / 3 | worse | -0.0160 / -0.0061 | 0.488x | below | - | stable |

E18 label: stage A passed (the longer input helps the registered Spikformer(DE) setting) but history utility failed (the Neocortex state does not beat the boundary reset, the position-only control and the content-free prefix together) -> (라): re-scope the claim sentences; no dataset / length / bias search to rescue the structure

order: order sensitivity not shown (history aggregation at most); practicality: F vs FR adoption bar: below

collapsed E18 runs (test MSE and MAE within 0.1 % of the recent-mean forecast): none

## P32 / S32, ETT (input 96; 12 pairs = ETTh2 / ETTm2 x H96 / H720 x 3 seeds)

Rule: better = R <= -1 % and >= 8 / 12 lower; bar = 4-cell mean margins >= 0.001 and energy <= 1.5x; efficiency = R <= +0.5 %, >= 8 / 12 with r <= +1 %, energy <= 0.70x.

| comparison | r per pair (%) | R (%) | A lower | verdict | margin MSE / MAE | energy | bar | efficiency | rounding |
|---|---|---|---|---|---|---|---|---|---|
| C1 F32-F8 | +0.01 / +0.55 / +1.15 / -1.98 / -1.87 / +2.78 / +0.37 / +0.16 / +0.56 / -0.51 / +0.36 / -0.12 | +0.12 | 4 / 12 | no clear difference | -0.0001 / -0.0008 | 0.208x | below | met | stable |
| C2 D32-D8 | +2.27 / -0.08 / +1.45 / -1.24 / -2.70 / -0.18 / +1.18 / +1.68 / +1.68 / -0.15 / +0.15 / -0.08 | +0.33 | 6 / 12 | no clear difference | -0.0000 / -0.0008 | 0.201x | below | not met | stable |
| C3 F32-D32 | +0.64 / +1.09 / +0.11 / +0.11 / +0.64 / +0.63 / -0.20 / -0.66 / -0.21 / -0.55 / -0.49 / -0.17 | +0.08 | 6 / 12 | no clear difference | -0.0004 / +0.0000 | 1.031x | below | not met | stable |
| C4 F8-D8 (report) | +2.90 / +0.46 / +0.41 / +0.86 / -0.21 / -2.27 / +0.61 / +0.84 / +0.90 / -0.19 / -0.69 / -0.13 | +0.29 | 5 / 12 | no clear difference | -0.0003 / -0.0000 | 0.997x | below | - | stable |

| cell (report, 3 seeds) | r per seed (%) | R (%) | A lower | verdict | margin MSE / MAE | energy | bar | efficiency | rounding |
|---|---|---|---|---|---|---|---|---|---|
| F32-F8 ETTh2 H96 | +0.01 / +0.55 / +1.15 | +0.57 | 0 / 3 | no clear difference | -0.0016 / -0.0027 | 0.269x | below | - | stable |
| F32-F8 ETTh2 H720 | -1.98 / -1.87 / +2.78 | -0.36 | 2 / 3 | no clear difference | +0.0017 / +0.0009 | 0.192x | below | - | stable |
| F32-F8 ETTm2 H96 | +0.37 / +0.16 / +0.56 | +0.36 | 0 / 3 | no clear difference | -0.0006 / -0.0025 | 0.265x | below | - | stable |
| F32-F8 ETTm2 H720 | -0.51 / +0.36 / -0.12 | -0.09 | 2 / 3 | no clear difference | +0.0004 / +0.0012 | 0.193x | below | - | stable |
| D32-D8 ETTh2 H96 | +2.27 / -0.08 / +1.45 | +1.21 | 1 / 3 | no clear difference | -0.0034 / -0.0034 | 0.255x | below | - | stable |
| D32-D8 ETTh2 H720 | -1.24 / -2.70 / -0.18 | -1.37 | 3 / 3 | better | +0.0058 / +0.0021 | 0.188x | pass | - | stable |
| D32-D8 ETTm2 H96 | +1.18 / +1.68 / +1.68 | +1.51 | 0 / 3 | worse | -0.0026 / -0.0033 | 0.244x | below | - | stable |
| D32-D8 ETTm2 H720 | -0.15 / +0.15 / -0.08 | -0.03 | 2 / 3 | no clear difference | +0.0001 / +0.0013 | 0.189x | below | - | stable |

worst cell (report; energy = ratio of the mean energies): F32-F8 F32-F8 ETTh2 H96 R +0.57 %; D32-D8 D32-D8 ETTm2 H96 R +1.51 %

collapsed P32 runs: none

pop LIF (나) ETT: P32 / S32 meets the efficiency criterion (comparable accuracy at <= 0.70x energy); no accuracy claim

Spikformer(DE) ETT: no basis to switch (no clear difference, efficiency criterion not met)

## P32 / S32, MIT-BIH validation stage (VAL=1, last-epoch validation macro-F1, 3 seeds)

Rule: |mean| >= 0.5 %p and >= 2 / 3 seeds; bar: mean >= +0.1 %p and energy <= 1.5x; efficiency: mean >= -0.2 %p, >= 2 / 3 seeds >= -0.2 %p, energy <= 0.70x. MIT-BIH energy = syops estimate on the test-file inputs (no labels; Codex W P1-2).

| comparison | per seed (%p) | mean | verdict | energy | bar | efficiency | rounding |
|---|---|---|---|---|---|---|---|
| E1 F32-F16 bias off | +0.87 / +0.26 / +0.72 | +0.62 | better | 0.536x | pass | met | stable |
| E2 F32-F16 bias on | +0.22 / +0.12 / +1.04 | +0.46 | no clear difference | 0.535x | pass | met | stable |
| E3 F32-D32 bias on | -0.67 / +0.07 / +0.81 | +0.07 | no clear difference | 1.011x | below | not met | stable |
| E4 D32-D16 bias on | +0.72 / +0.42 / -0.03 | +0.37 | no clear difference | 0.528x | pass | met | stable |
| E5 F32 off - D32 on (report) | -0.91 / -0.30 / +0.80 | -0.14 | no clear difference | 1.008x | below | not met | stable |
| F16 on - D16 on (report) | -0.16 / +0.36 / -0.25 | -0.02 | no clear difference | 0.997x | below | not met | stable |
| F16 bias on - off (report) | +0.90 / +0.50 / -0.31 | +0.36 | no clear difference | 1.004x | pass | not met | stable |
| F32 bias on - off (report) | +0.25 / +0.37 / +0.01 | +0.21 | no clear difference | 1.003x | pass | not met | stable |

MIT-BIH: bias off: 6 tokens clearly better than 11 (validation stage) -> a VAL=0 5-seed confirmation is registered as a later step; bias on: 6 tokens meet the efficiency criterion (validation stage) -> a VAL=0 5-seed confirmation is registered as a later step

## cells

| cell | metric per seed (42 / 7 / 2026) | energy uJ (mean) | params | MSE / recent-mean MSE (ETT) |
|---|---|---|---|---|
| E18:D24 | 0.285562 / 0.286041 / 0.285476 | 10.245 | 169656 | 0.809 / 0.810 / 0.809 |
| E18:D83 | 0.275996 / 0.277637 / 0.277359 | 24.739 | 170600 | 0.782 / 0.787 / 0.786 |
| E18:F | 0.296321 / 0.294219 / 0.288415 | 12.075 | 171448 | 0.839 / 0.834 / 0.817 |
| E18:FC | 0.291255 / 0.296990 / 0.290146 | 11.698 | 171448 | 0.825 / 0.841 / 0.822 |
| E18:FR | 0.286787 / 0.288447 / 0.284841 | 10.223 | 171448 | 0.812 / 0.817 / 0.807 |
| E18:FS | 0.287844 / 0.287575 / 0.296823 | 12.054 | 171448 | 0.815 / 0.815 / 0.841 |
| E18:L | 0.285415 / 0.291912 / 0.289495 | 12.201 | 171576 | 0.809 / 0.827 / 0.820 |
| E18:LR | 0.288198 / 0.287104 / 0.287333 | 10.317 | 171576 | 0.816 / 0.813 / 0.814 |
| E18:M | 0.286504 / 0.285741 / 0.291459 | 10.220 | 171448 | 0.812 / 0.810 / 0.826 |
| E18:P | 0.286710 / 0.286585 / 0.288358 | 10.203 | 172984 | 0.812 / 0.812 / 0.817 |
| MIT:D16:1 | 0.922800 / 0.918338 / 0.912555 | 7.967 | 904488 | - |
| MIT:D32:1 | 0.930042 / 0.922520 / 0.912251 | 4.203 | 904408 | - |
| MIT:F16:0 | 0.912215 / 0.916922 / 0.913096 | 7.910 | 1083264 | - |
| MIT:F16:1 | 0.921210 / 0.921957 / 0.910008 | 7.943 | 1083432 | - |
| MIT:F32:0 | 0.920920 / 0.919499 / 0.920280 | 4.237 | 1083264 | - |
| MIT:F32:1 | 0.923389 / 0.923175 / 0.920394 | 4.250 | 1083352 | - |
| P32:D32:ETTh2:720 | 0.414011 / 0.414009 / 0.415015 | 7.714 | 207680 | 0.918 / 0.918 / 0.920 |
| P32:D32:ETTh2:96 | 0.288974 / 0.288966 / 0.290179 | 2.625 | 47936 | 0.819 / 0.819 / 0.822 |
| P32:D32:ETTm2:720 | 0.403212 / 0.404108 / 0.403464 | 7.900 | 211840 | 0.931 / 0.933 / 0.932 |
| P32:D32:ETTm2:96 | 0.177676 / 0.177867 / 0.177546 | 2.923 | 52096 | 0.774 / 0.775 / 0.774 |
| P32:D8:ETTh2:720 | 0.419220 / 0.425492 / 0.415762 | 41.039 | 1127744 | 0.930 / 0.943 / 0.922 |
| P32:D8:ETTh2:96 | 0.282573 / 0.289198 / 0.286036 | 10.313 | 169280 | 0.801 / 0.819 / 0.810 |
| P32:D8:ETTm2:720 | 0.403836 / 0.403493 / 0.403779 | 41.889 | 1131904 | 0.932 / 0.932 / 0.932 |
| P32:D8:ETTm2:96 | 0.175605 / 0.174936 / 0.174613 | 11.960 | 173440 | 0.765 / 0.763 / 0.761 |
| P32:F32:ETTh2:720 | 0.414454 / 0.416679 / 0.417628 | 7.885 | 212544 | 0.919 / 0.924 / 0.926 |
| P32:F32:ETTh2:96 | 0.290818 / 0.292120 / 0.290488 | 2.780 | 52800 | 0.824 / 0.828 / 0.823 |
| P32:F32:ETTm2:720 | 0.400986 / 0.402137 / 0.402789 | 8.103 | 221184 | 0.926 / 0.929 / 0.930 |
| P32:F32:ETTm2:96 | 0.177319 / 0.176694 / 0.177172 | 3.051 | 61440 | 0.773 / 0.770 / 0.772 |
| P32:F8:ETTh2:720 | 0.422825 / 0.424603 / 0.406330 | 41.089 | 1129536 | 0.938 / 0.941 / 0.901 |
| P32:F8:ETTh2:96 | 0.290777 / 0.290516 / 0.287195 | 10.336 | 171072 | 0.824 / 0.823 / 0.814 |
| P32:F8:ETTm2:720 | 0.403057 / 0.400713 / 0.403273 | 41.904 | 1138176 | 0.931 / 0.925 / 0.931 |
| P32:F8:ETTm2:96 | 0.176672 / 0.176404 / 0.176191 | 11.528 | 179712 | 0.770 / 0.769 / 0.768 |

## rounding boundaries

- none
