# qa30 SHD judge

sha 72a795f44; artifacts verified (30 runs, manifest.json); key = official test accuracy (%p); checkpoint = best speaker-9 validation accuracy

| comparison | per seed (%p) | mean | + / - | accuracy verdict | energy F / C (5-seed means) | adoption bar |
|---|---|---|---|---|---|---|
| F - S | +12.23 / +12.94 / +10.78 / +5.48 / +0.22 | +8.330 | 5 / 0 | better | 0.998x | pass |
| F - P | +6.93 / +9.41 / +9.01 / +2.43 / -3.05 | +4.947 | 4 / 1 | better | 1.003x | pass |
| F - L | -1.86 / -0.22 / +3.09 / -6.71 / -8.88 | -2.915 | 1 / 4 | worse | 0.999x | below |
| F - M | +7.33 / +9.36 / +13.47 / -1.37 / -2.83 | +5.194 | 3 / 2 | no clear difference | 1.003x | pass |
| F - D | +14.84 / +10.34 / +7.16 / +0.93 / +3.80 | +7.412 | 5 / 0 | better | 1.230x | pass |

## registered readings

- order_position: F - S better; F - P better as a number only (P activity fail): the consistent label is blocked
- coupling: reversed: the registered late fusion was clearly above
- memory_note: F - M not shown (adoption bar passed): reported, not interpreted alone (M activity fail)
- reference_D: F - D shown

## allowed sentences (BD P3-1)

- 정상 순서로 학습한 F가 지정된 shuffle 대조보다 높았다.
- 해당 순서 불변 대조(Spikformer(DE) D)보다 높았다.

## activity: rho_neo(C) >= 0.1 x rho_neo(F) in every seed, rounding corners

- M: fail (42 0.003368 / 0.157658 fail, 7 0.001894 / 0.170879 fail, 2026 0.002386 / 0.166041 fail, 123 0.001797 / 0.169469 fail, 1024 0.003112 / 0.170446 fail)
- P: fail (42 0.001506 / 0.157658 fail, 7 0.001349 / 0.170879 fail, 2026 0.001999 / 0.166041 fail, 123 0.001528 / 0.169469 fail, 1024 0.001446 / 0.170446 fail)

## feature baseline (report only, no verdict)

- baseline acc 54.06 %; F - baseline per seed +29.59 / +29.55 / +30.52 / +22.97 / +20.85 (mean +26.696, 5 / 0): higher -- F가 순서 정보를 쓰지 않는 단순 특징 분류기보다 높았다.

## report only (4-corner rounding)

| comparison | per seed (%p) | mean | + / - | verdict | | |
|---|---|---|---|---|---|---|
| F - S [acc_unseen45] | +14.02 / +14.67 / +12.39 / +6.09 / +0.65 | +9.565 | 5 / 0 | better | |  |
| F - S [macro_f1] | +12.64 / +12.75 / +10.68 / +5.08 / -0.10 | +8.207 | 4 / 1 | better | |  |
| F - P [acc_unseen45] | +7.50 / +10.05 / +9.73 / +2.01 / -2.72 | +5.315 | 4 / 1 | better | |  |
| F - P [macro_f1] | +6.56 / +9.26 / +8.92 / +1.79 / -2.87 | +4.729 | 4 / 1 | better | |  |
| F - L [acc_unseen45] | -2.01 / +0.05 / +3.42 / -7.39 / -9.51 | -3.087 | 2 / 3 | no clear difference | |  |
| F - L [macro_f1] | -1.97 / -0.01 / +3.00 / -6.83 / -8.90 | -2.944 | 1 / 4 | worse | |  |
| F - M [acc_unseen45] | +7.77 / +10.49 / +14.24 / -1.96 / -2.77 | +5.554 | 3 / 2 | no clear difference | |  |
| F - M [macro_f1] | +7.36 / +9.10 / +13.91 / -1.44 / -2.70 | +5.247 | 3 / 2 | no clear difference | |  |
| F - D [acc_unseen45] | +15.71 / +10.60 / +7.55 / -0.43 / +3.75 | +7.435 | 4 / 1 | better | |  |
| F - D [macro_f1] | +15.61 / +10.08 / +6.75 / +0.45 / +3.40 | +7.259 | 5 / 0 | better | |  |

## cells (5-seed means)

| cond | acc % | speakers 4 / 5 | 4 | 5 | training speakers | speaker 9 (43, descriptive) | syn uJ | total uJ | + attention (aux) uJ | Neocortex firing | best epochs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| F | 80.76 | 78.12 | 71.09 | 84.85 | 94.23 | 74.42 | 216.3 | 223.6 | 224.3 | 0.1669 | [42, 32, 38, 19, 13] |
| M | 75.57 | 72.57 | 64.58 | 80.21 | 91.50 | 62.79 | 215.6 | 222.8 | 223.6 | 0.0025 | [25, 31, 15, 36, 46] |
| S | 72.43 | 68.55 | 61.98 | 74.85 | 91.92 | 65.58 | 216.6 | 224.0 | 224.6 | 0.1119 | [20, 25, 39, 15, 19] |
| P | 75.81 | 72.80 | 62.98 | 82.21 | 91.18 | 68.37 | 215.6 | 222.8 | 223.5 | 0.0016 | [26, 19, 14, 22, 46] |
| L | 83.67 | 81.21 | 78.44 | 83.85 | 96.06 | 79.53 | 216.5 | 223.8 | 224.5 | 0.1386 | [26, 21, 19, 25, 15] |
| D | 73.35 | 70.68 | 61.60 | 79.38 | 87.35 | 63.26 | 175.9 | 180.9 | 181.1 |  | [15, 31, 49, 19, 18] |

Energy (BD P2-7): the adoption ratio is the 5-seed mean syops synaptic energy of F over that of C (0.9 pJ AC, 4.6 pJ MAC). syops does not count q k^T and A v; the aux column adds them from attn_ops.csv (additions x 0.9 pJ) and is not an inference-energy claim. rho_neo = the element-weighted mean firing of the Neocortex neurons (FiringRateRecorder).

flags: none
