# qa34 (C-i) — registered reading (summarize_qa34.py)

Evaluation commit 25d08bfb8965d617f2aa20ae47d5516732c14a44 (= exp/nsmt-flif-neo-20261224-qa34-prereg). Test-time interventions on 20 fixed checkpoints; not retraining, not a task-contribution proof. J2 compares with the three prespecified matched random masks only.

## J1 / J2 (d = 100 (metric_A - metric_B) %p; MIT-BIH macro-F1, SHD accuracy k / 2,264)

| cell | J1 causal - full: d per seed (42 / 7 / 2026 / 123 / 1024) | mean | + / - | J1 | J2 causal - matched random: d per seed | mean | + / - | J2 | cell label |
|---|---|---|---|---|---|---|---|---|---|
| mb:F | -1.654 / -1.535 / -0.517 / -0.642 / +0.021 | -0.865 | 1 / 4 | drop shown | +3.441 / +2.408 / +2.631 / +4.009 / +2.856 | +3.069 | 5 / 0 | causal higher shown | causal less harmful than matched random masking |
| mb:D | -2.746 / -2.959 / -2.103 / -1.580 / -2.137 | -2.305 | 0 / 5 | drop shown | +7.473 / +11.627 / +9.635 / +14.366 / +14.070 | +11.434 | 5 / 0 | causal higher shown | causal less harmful than matched random masking |
| shd:F | -9.364 / -10.954 / -10.027 / -8.348 / -16.608 | -11.060 | 0 / 5 | drop shown | +0.177 / +2.753 / -1.193 / -1.575 / -1.178 | -0.203 | 2 / 3 | not shown | causal drop shown, selectivity not shown |
| shd:D | -10.512 / -12.809 / -13.383 / -16.784 / -12.942 | -13.286 | 0 / 5 | drop shown | +4.991 / -1.413 / +3.843 / +4.829 / +3.004 | +3.051 | 4 / 1 | causal higher shown | causal less harmful than matched random masking |

## J4 (F, predecessor permutation, mean R_q over the registered positions per seed; a demonstration of query order sensitivity)

| task | v per seed | seeds >= 0.05 | J4 |
|---|---|---|---|
| mb | 0.4179 / 0.3771 / 0.4181 / 0.4785 / 0.3870 | 5 / 5 | shown |
| shd | 1.4560 / 1.1838 / 1.2943 / 1.3269 / 1.1790 | 5 / 5 | shown |

## Report only

### mean(random) - full, per-draw and leave-one-draw-out (same 5-seed rule, no verdict on the cell)

| cell | random - full: mean (+ / -) label | causal - rand0 / rand1 / rand2: mean label | rand0 / rand1 / rand2 - full: mean | J2 without rand0 / rand1 / rand2: mean label |
|---|---|---|---|---|
| mb:F | -3.934 (0 / 5) random drop shown | +3.173 causal higher shown / +2.304 causal higher shown / +3.730 causal higher shown | -4.038 / -3.169 / -4.595 | +3.017 causal higher shown / +3.451 causal higher shown / +2.739 causal higher shown |
| mb:D | -13.739 (0 / 5) random drop shown | +12.474 causal higher shown / +12.022 causal higher shown / +9.806 causal higher shown | -14.779 / -14.327 / -12.111 | +10.914 causal higher shown / +11.140 causal higher shown / +12.248 causal higher shown |
| shd:F | -10.857 (0 / 5) random drop shown | -0.141 not shown / +0.080 not shown / -0.548 not shown | -10.919 / -11.140 / -10.512 | -0.234 not shown / -0.345 not shown / -0.031 not shown |
| shd:D | -16.337 (0 / 5) random drop shown | +2.553 causal higher shown / +4.002 causal higher shown / +2.597 causal higher shown | -15.839 / -17.288 / -15.883 | +3.299 causal higher shown / +2.575 causal higher shown / +3.277 causal higher shown |

### 5-seed means

| key | metric full / causal / rand mean | pred flip causal / rand mean | attn firing full / causal / rand mean | future score share (uniform-pair reference) | diagonal score share | future current share pooled / non-zero-row mean (zero-row fraction) |
|---|---|---|---|---|---|---|
| mb:F | 0.9159 / 0.9073 / 0.8766 | 0.0073 / 0.0198 | 0.0319 / 0.0246 / 0.0173 | 0.2349 (0.4545) | 0.0768 | 0.2306 / 0.2633 (0.0000) |
| mb:D | 0.9104 / 0.8873 / 0.7730 | 0.0141 / 0.0404 | 0.0181 / 0.0093 / 0.0050 | 0.3706 (0.4545) | 0.1331 | 0.3911 / 0.2603 (0.0004) |
| shd:F | 0.8076 / 0.6970 / 0.6990 | 0.2555 / 0.2866 | 0.0973 / 0.0662 / 0.0496 | 0.2930 (0.4950) | 0.0129 | 0.3689 / 0.2543 (0.0000) |
| shd:D | 0.7335 / 0.6006 / 0.5701 | 0.3522 / 0.3992 | 0.0984 / 0.0667 / 0.0450 | 0.4067 (0.4950) | 0.0205 | 0.4364 / 0.2626 (0.1497) |

### Suffix replacement (prefix t < c; 5-seed means): attention-current relative change / attention spike flips / prediction flips / changed-sample fraction / changed-token fraction

| key | c0 | c1 | c2 |
|---|---|---|---|
| mb:F full | c=3: 0.6333 / 0.0179 / 0.0927 / 0.9999 / 0.4867 | c=6: 0.3577 / 0.0112 / 0.0422 / 0.9104 / 0.2154 | c=9: 0.1143 / 0.0016 / 0.0028 / 0.2330 / 0.0322 |
| mb:F causal | c=3: 0.0000 / 0.0000 / 0.0765 / 0.9999 / 0.4867 | c=6: 0.0000 / 0.0000 / 0.0300 / 0.9104 / 0.2154 | c=9: 0.0000 / 0.0000 / 0.0016 / 0.2330 / 0.0322 |
| mb:D full | c=3: 0.5388 / 0.0213 / 0.0852 / 0.9999 / 0.4867 | c=6: 0.3858 / 0.0130 / 0.0466 / 0.9104 / 0.2154 | c=9: 0.1423 / 0.0018 / 0.0036 / 0.2330 / 0.0322 |
| mb:D causal | c=3: 0.0000 / 0.0000 / 0.0577 / 0.9999 / 0.4867 | c=6: 0.0000 / 0.0000 / 0.0324 / 0.9104 / 0.2154 | c=9: 0.0000 / 0.0000 / 0.0038 / 0.2330 / 0.0322 |
| shd:F full | c=25: 0.5804 / 0.0639 / 0.5515 / 1.0000 / 0.5278 | c=50: 0.1991 / 0.0115 / 0.0972 / 1.0000 / 0.2778 | c=75: 0.0195 / 0.0002 / 0.0041 / 0.5693 / 0.0553 |
| shd:F causal | c=25: 0.0000 / 0.0000 / 0.4475 / 1.0000 / 0.5278 | c=50: 0.0000 / 0.0000 / 0.0815 / 1.0000 / 0.2778 | c=75: 0.0000 / 0.0000 / 0.0027 / 0.5693 / 0.0553 |
| shd:D full | c=25: 0.5885 / 0.0540 / 0.7087 / 1.0000 / 0.5278 | c=50: 0.1786 / 0.0117 / 0.1993 / 1.0000 / 0.2778 | c=75: 0.0165 / 0.0002 / 0.0089 / 0.5693 / 0.0553 |
| shd:D causal | c=25: 0.0000 / 0.0000 / 0.4771 / 1.0000 / 0.5278 | c=50: 0.0000 / 0.0000 / 0.0990 / 1.0000 / 0.2778 | c=75: 0.0000 / 0.0000 / 0.0021 / 0.5693 / 0.0553 |

### Predecessor reorder at position d (5-seed means): R_q mean / median / p10 / p90 / frac >= 0.05 ; R_q between-sample reference mean ; query norm min ; attention-current change mean ; prediction flips ; last non-zero predecessor distance before -> after ; swap: identical pair fraction

| key | d1 | d2 | d3 | d4 |
|---|---|---|---|---|
| mb:F perm | d=3: 0.1554 / 0.1372 / 0.0820 / 0.2540 / 0.9841 ; 0.9779 ; 15.0746 ; 0.1082 ; 0.0061 ; 1.0014 -> 1.0000 | d=6: 0.4144 / 0.3917 / 0.2229 / 0.6310 / 1.0000 ; 1.2152 ; 17.8027 ; 0.3148 ; 0.0469 ; 1.1623 -> 1.0000 | d=9: 0.5649 / 0.4959 / 0.2635 / 0.9770 / 1.0000 ; 1.2205 ; 21.1465 ; 0.4483 ; 0.0769 ; 2.7761 -> 1.0000 | d=10: 0.5282 / 0.4812 / 0.2458 / 0.8930 / 1.0000 ; 1.1964 ; 21.9704 ; 0.4481 ; 0.0974 ; 3.6516 -> 1.5566 |
| mb:F swap | d=3: 0.1177 / 0.1028 / 0.0476 / 0.2080 / 0.8739 ; 0.9779 ; 15.0746 ; 0.0769 ; 0.0040 ; 1.0014 -> 1.0001 ; 0.0000 | d=6: 0.1504 / 0.1398 / 0.0243 / 0.2866 / 0.8178 ; 1.2152 ; 17.8027 ; 0.1037 ; 0.0031 ; 1.1623 -> 1.0684 ; 0.0297 | d=9: 0.0413 / 0.0000 / 0.0000 / 0.1275 / 0.3446 ; 1.2205 ; 21.1465 ; 0.0275 ; 0.0008 ; 2.7761 -> 2.5552 ; 0.5489 | d=10: 0.0186 / 0.0000 / 0.0000 / 0.0825 / 0.1654 ; 1.1964 ; 21.9704 ; 0.0120 ; 0.0003 ; 3.6516 -> 3.5459 ; 0.7697 |
| mb:D perm | d=3: 0.0000 / 0.0000 / 0.0000 / 0.0000 / 0.0000 ; 1.0787 ; 5.4440 ; 0.0000 ; 0.0000 ; 1.0014 -> 1.0000 | d=6: 0.0000 / 0.0000 / 0.0000 / 0.0000 / 0.0000 ; 1.5552 ; 5.4090 ; 0.0000 ; 0.0000 ; 1.1623 -> 1.0000 | d=9: 0.0000 / 0.0000 / 0.0000 / 0.0000 / 0.0000 ; 0.4629 ; 5.4406 ; 0.0000 ; 0.0000 ; 2.7761 -> 1.0000 | d=10: 0.0000 / 0.0000 / 0.0000 / 0.0000 / 0.0000 ; 0.2533 ; 5.5296 ; 0.0000 ; 0.0000 ; 3.6516 -> 1.5566 |
| mb:D swap | d=3: 0.0000 / 0.0000 / 0.0000 / 0.0000 / 0.0000 ; 1.0787 ; 5.4440 ; 0.0000 ; 0.0000 ; 1.0014 -> 1.0001 ; 0.0000 | d=6: 0.0000 / 0.0000 / 0.0000 / 0.0000 / 0.0000 ; 1.5552 ; 5.4090 ; 0.0000 ; 0.0000 ; 1.1623 -> 1.0684 ; 0.0297 | d=9: 0.0000 / 0.0000 / 0.0000 / 0.0000 / 0.0000 ; 0.4629 ; 5.4406 ; 0.0000 ; 0.0000 ; 2.7761 -> 2.5552 ; 0.5489 | d=10: 0.0000 / 0.0000 / 0.0000 / 0.0000 / 0.0000 ; 0.2533 ; 5.5296 ; 0.0000 ; 0.0000 ; 3.6516 -> 3.5459 ; 0.7697 |
| shd:F perm | d=25: 0.3965 / 0.3948 / 0.1811 / 0.6134 / 1.0000 ; 1.1063 ; 7.9498 ; 0.4888 ; 0.2391 ; 1.0013 -> 1.0004 | d=50: 0.8125 / 0.7338 / 0.4153 / 1.3228 / 1.0000 ; 1.2923 ; 6.1861 ; 1.0843 ; 0.5635 ; 1.0446 -> 1.0013 | d=75: 1.6111 / 1.5328 / 0.8489 / 2.4864 / 1.0000 ; 1.1259 ; 5.6403 ; 2.1869 ; 0.6054 ; 7.4788 -> 1.0261 | d=99: 2.3319 / 2.3741 / 1.5944 / 3.0320 / 1.0000 ; 0.6769 ; 6.1811 ; 3.1932 ; 0.6736 ; 28.3750 -> 2.3004 |
| shd:F swap | d=25: 0.0383 / 0.0352 / 0.0182 / 0.0598 / 0.1890 ; 1.1063 ; 7.9498 ; 0.0324 ; 0.0089 ; 1.0013 -> 1.0004 ; 0.0000 | d=50: 0.0325 / 0.0315 / 0.0030 / 0.0574 / 0.1699 ; 1.2923 ; 6.1861 ; 0.0284 ; 0.0016 ; 1.0446 -> 1.0415 ; 0.0057 | d=75: 0.0133 / 0.0000 / 0.0000 / 0.0487 / 0.0923 ; 1.1259 ; 5.6403 ; 0.0106 ; 0.0001 ; 7.4788 -> 7.4461 ; 0.5932 | d=99: 0.0005 / 0.0000 / 0.0000 / 0.0000 / 0.0027 ; 0.6769 ; 6.1811 ; 0.0004 ; 0.0000 ; 28.3750 -> 28.3728 ; 0.9845 |
| shd:D perm | d=25: 0.0000 / 0.0000 / 0.0000 / 0.0000 / 0.0000 ; 0.9934 ; 2.7754 ; 0.0000 ; 0.0000 ; 1.0013 -> 1.0004 | d=50: 0.0000 / 0.0000 / 0.0000 / 0.0000 / 0.0000 ; 1.8364 ; 2.9472 ; 0.0000 ; 0.0000 ; 1.0446 -> 1.0013 | d=75: 0.0000 / 0.0000 / 0.0000 / 0.0000 / 0.0000 ; 0.3296 ; 3.0507 ; 0.0000 ; 0.0000 ; 7.4788 -> 1.0261 | d=99: 0.0000 / 0.0000 / 0.0000 / 0.0000 / 0.0000 ; 0.0101 ; 3.1773 ; 0.0000 ; 0.0000 ; 28.3750 -> 2.3004 |
| shd:D swap | d=25: 0.0000 / 0.0000 / 0.0000 / 0.0000 / 0.0000 ; 0.9934 ; 2.7754 ; 0.0000 ; 0.0000 ; 1.0013 -> 1.0004 ; 0.0000 | d=50: 0.0000 / 0.0000 / 0.0000 / 0.0000 / 0.0000 ; 1.8364 ; 2.9472 ; 0.0000 ; 0.0000 ; 1.0446 -> 1.0415 ; 0.0057 | d=75: 0.0000 / 0.0000 / 0.0000 / 0.0000 / 0.0000 ; 0.3296 ; 3.0507 ; 0.0000 ; 0.0000 ; 7.4788 -> 7.4461 ; 0.5932 | d=99: 0.0000 / 0.0000 / 0.0000 / 0.0000 / 0.0000 ; 0.0101 ; 3.1773 ; 0.0000 ; 0.0000 ; 28.3750 -> 28.3728 ; 0.9845 |

### F - D of the J1 deltas per seed (report only; F and D are separate trainings, the seed pairing is a convention)

- mb: +1.092 / +1.425 / +1.587 / +0.938 / +2.158 %p
- shd: +1.148 / +1.855 / +3.357 / +8.436 / -3.666 %p

## Predictions (written 2026-12-24 10:58:24 KST; scored per registered unit)

| # | prediction | units | overall |
|---|---|---|---|
| P1 | J1 drop shown in each of the four cells | {"mb:F": "right", "mb:D": "right", "shd:F": "right", "shd:D": "right"} | right |
| P2 | J2 not shown in each cell (low confidence) | {"mb:F": "wrong", "mb:D": "wrong", "shd:F": "right", "shd:D": "wrong"} | wrong |
| P3 | J4 shown on each task | {"mb": "right", "shd": "right"} | right |
| P4 | D invariance gates pass 10 / 10 | {} | prerequisite passed (not scored) |
| P5 | D future score share within +-10 %p of (N - 1) / 2N (10 / 10) | {"mb:D:42": "wrong", "mb:D:7": "right", "mb:D:2026": "right", "mb:D:123": "right", "mb:D:1024": "right", "shd:D:42": "right", "shd:D:7": "wrong", "shd:D:2026": "wrong", "shd:D:123": "right", "shd:D:1024": "right"} | wrong |
| P6 | causal prediction flips > 1 % (MIT-BIH) / > 10 % (SHD), 5-seed mean per cell | {"mb:F": "wrong", "mb:D": "right", "shd:F": "right", "shd:D": "right"} | wrong |
| P7 | D attention-LIF firing lower than full under causal and each random mask (10 / 10) | {"mb:D:42": "right", "mb:D:7": "right", "mb:D:2026": "right", "mb:D:123": "right", "mb:D:1024": "right", "shd:D:42": "right", "shd:D:7": "right", "shd:D:2026": "right", "shd:D:123": "right", "shd:D:1024": "right"} | right |
