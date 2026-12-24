# qa33 뒤 baseline 비교 표 (보고용; 저장 행만, 새 학습 없음)

### MIT-BIH (11 token, 상대 위치 bias 끔, test, 5 seed 42 / 7 / 2026 / 123 / 1024)

| 모델 | macro-F1 % (5 seed 평균 ± SD) | accuracy % | energy µJ (syops) | params | F − 모델 (%p) | F가 높은 seed | 등록 판독 (출처) |
|---|---|---|---|---|---|---|---|
| F: pop LIF (나), q = BN(soma membrane) [기준] | 91.592 ± 0.37 | 98.40 | 7.85 | 1083264 | — | — | — |
| Q0: q = BN(W0 · soma membrane) (qa31) | 91.266 ± 0.13 | 98.35 | 15.30 | 1230720 | +0.326 | 4 / 5 | reverse bar only (G4 Q0 − F; qa31) |
| Q1: q = BN(W1 · branch 4개 state) (qa31) | 91.472 ± 0.21 | 98.39 | 37.63 | 1673088 | +0.120 | 4 / 5 | reverse bar only (G3 Q1 − F; qa31) |
| Q2: Q1 + query LIF (qa31) | 91.335 ± 0.08 | 98.37 | 37.57 | 1673088 | +0.257 | 4 / 5 | 보고만 |
| L: late additive fusion (qa16) | 91.548 ± 0.34 | 98.45 | 7.81 | 1084032 | +0.044 | 3 / 5 | not shown (qa16 G1) |
| Qs: spike-projected query (qa29) | 91.340 ± 0.30 | 98.38 | 8.81 | 1230720 | +0.252 | 3 / 5 | bar only (qa29 C1) |
| QKs: Qs + key도 Neocortex spike (qa29) | 91.634 ± 0.14 | 98.44 | 8.87 | 1230720 | -0.042 | 3 / 5 | not shown (qa29 C3) |
| M: 기억 없음 (memoryless) | 91.311 ± 0.12 | 98.35 | 7.55 | 1083264 | +0.281 | 4 / 5 | bar only (qa15 / qa16 G2) |
| LM: late fusion + 기억 없음 (qa16) | 91.213 ± 0.20 | 98.34 | 7.55 | 1084032 | +0.379 | 4 / 5 | 보고만 |
| S: 순서 섞어 학습 (order-shuffled) | 91.158 ± 0.45 | 98.31 | 7.75 | 1083264 | +0.434 | 4 / 5 | bar only (qa15) |
| R: token별 독립 4회 반복 | 91.043 ± 0.38 | 98.32 | 9.81 | 1083264 | +0.549 | 5 / 5 | shown (qa15) |
| U: Neocortex 제거 (query = 현재 token 입력) | 91.055 ± 0.23 | 98.32 | 7.47 | 1083264 | +0.537 | 4 / 5 | shown (qa15 / qa16 G4) |
| P: 기억 없음 + 학습 위치표 (qa16) | 91.844 ± 0.30 | 98.52 | 7.62 | 1087488 | -0.252 | 1 / 5 | not shown (qa16 P1) |
| D: Spikformer(DE) | 91.037 ± 0.30 | 98.30 | 7.50 | 904320 | +0.555 | 5 / 5 | shown (qa15 / qa16) |
| F2: F, Hippocampus 반복 T_h 2 (qa33) | 90.965 ± 0.22 | 98.31 | 4.06 | 1083264 | +0.627 | 4 / 5 | shown (A2 F4 − F2; qa33; F4가 높음) |
| F1: F, Hippocampus 반복 T_h 1 (qa33) | 89.812 ± 0.42 | 98.01 | 2.28 | 1083264 | +1.780 | 5 / 5 | shown (A1 F4 − F1; qa33; F4가 높음) |
| D2: Spikformer(DE), T_h 2 (qa33) | 90.521 ± 0.28 | 98.15 | 3.46 | 904320 | +1.071 | 5 / 5 | 보고만 |
| D1: Spikformer(DE), T_h 1 (qa33) | 89.375 ± 0.39 | 97.87 | 1.54 | 904320 | +2.217 | 5 / 5 | 보고만 |
| K_m: key = BN(W_k · Neocortex membrane), graded (qa33) | 91.756 ± 0.27 | 98.46 | 14.25 | 1083264 | -0.164 | 3 / 5 | not shown (H1 F4 − K_m; qa33; cost_label supported) |
| K_ms: K_m 전류 + key LIF, spike (qa33) | 91.550 ± 0.21 | 98.42 | 14.06 | 1083264 | +0.043 | 4 / 5 | not shown (H3 F4 − K_ms; qa33) |

### MIT-BIH (같은 protocol, 상대 위치 bias 켬)

| 모델 | macro-F1 % (5 seed 평균 ± SD) | accuracy % | energy µJ (syops) | params | F − 모델 (%p) | F가 높은 seed | 등록 판독 (출처) |
|---|---|---|---|---|---|---|---|
| F (bias 켬) | 91.652 ± 0.19 | 98.45 | 7.90 | 1083432 | — | — | — |
| L (bias 켬) | 91.759 ± 0.29 | 98.50 | 7.81 | 1084200 | -0.107 | 3 / 5 | not shown (qa16 G1) |
| M (bias 켬) | 91.788 ± 0.22 | 98.50 | 7.66 | 1083432 | -0.135 | 2 / 5 | not shown (qa15 / qa16) |
| LM (bias 켬) | 91.557 ± 0.18 | 98.45 | 7.68 | 1084200 | +0.095 | 3 / 5 | 보고만 |
| S (bias 켬) | 91.860 ± 0.25 | 98.48 | 7.82 | 1083432 | -0.207 | 1 / 5 | not shown (qa15) |
| R (bias 켬) | 91.756 ± 0.22 | 98.49 | 10.02 | 1083432 | -0.104 | 2 / 5 | not shown (qa15) |
| U (bias 켬) | 91.654 ± 0.21 | 98.48 | 7.59 | 1083432 | -0.002 | 2 / 5 | not shown (qa15 / qa16) |
| P (bias 켬) | 91.922 ± 0.22 | 98.51 | 7.64 | 1087656 | -0.270 | 1 / 5 | not shown (qa16 P1) |
| D: Spikformer(DE) (bias 켬) | 92.050 ± 0.08 | 98.53 | 7.84 | 904488 | -0.398 | 0 / 5 | not shown (qa15 / qa16) |

### SHD (10 ms bin 100개 = 처음 1 s, 5 seed, 화자 9 validation으로 checkpoint 선택, 공식 test 2,264개; 상대 위치 bias 끔 — Fb / Db 행만 켬, Fc / Dc 행은 causal mask)

| 모델 | test accuracy % (평균 ± SD) | seed별 | macro-F1 % | energy µJ (syn / total) | params (used) | F − 모델 (%p) | F가 높은 seed | 등록 판독 (출처) |
|---|---|---|---|---|---|---|---|---|
| F: pop LIF (나), q = BN(soma membrane) [기준] | 80.76 ± 4.45 | 83.66 / 83.61 / 84.58 / 77.03 / 74.91 | 80.22 | 216.3 / 223.6 | 390144 (300544) | — | — | — |
| Q0: q = BN(W0 · soma membrane) (qa31) | 82.69 ± 1.63 | 79.95 / 83.70 / 83.44 / 83.88 / 82.46 | 82.11 | 223.8 / 231.1 | 406528 (316928) | -1.926 | 2 / 5 | bar only (G4 Q0 − F; qa31) |
| Q1: q = BN(W1 · branch 4개 state) (qa31) | 82.69 ± 0.75 | 82.69 / 82.86 / 83.79 / 81.76 / 82.33 | 82.02 | 246.2 / 253.5 | 455680 (366080) | -1.926 | 3 / 5 | bar only (G3 Q1 − F; qa31) |
| Q2: Q1 + query LIF (qa31) | 83.83 ± 0.97 | 82.33 / 84.54 / 84.23 / 84.63 / 83.39 | 83.29 | 246.4 / 254.3 | 455680 (366080) | -3.065 | 2 / 5 | 보고만 |
| K_m: key = BN(W_k · soma membrane), graded (qa32) | 82.09 ± 2.80 | 81.45 / 85.95 / 78.31 / 81.49 / 83.26 | 81.42 | 221.7 / 228.4 | 390144 (300544) | -1.334 | 2 / 5 | reverse bar only (H1 F − K_m; qa32; K_m가 bar B 통과) |
| K_ms: K_m 전류 + key LIF, spike (qa32) | 83.53 ± 3.37 | 82.11 / 85.34 / 78.58 / 84.23 / 87.41 | 82.97 | 221.7 / 229.0 | 390144 (300544) | -2.774 | 2 / 5 | reverse bar only (H3 F − K_ms; qa32; K_ms가 bar B 통과) |
| L: late additive fusion (qa30) | 83.67 ± 1.43 | 85.51 / 83.83 / 81.49 / 83.75 / 83.79 | 83.16 | 216.5 / 223.8 | 390400 (300800) | -2.915 | 1 / 5 | reversed (qa30; L가 높음) |
| M: 기억 없음 (qa30; 활성 fail) | 75.57 ± 2.95 | 76.33 / 74.25 / 71.11 / 78.40 / 77.74 | 74.97 | 215.6 / 222.8 | 390144 (300544) | +5.194 | 3 / 5 | 수치 비교만 (qa30; M 활성 fail) |
| S: 순서 섞어 학습 (qa30) | 72.43 ± 1.72 | 71.42 / 70.67 / 73.81 / 71.55 / 74.69 | 72.01 | 216.6 / 224.0 | 390144 (300544) | +8.330 | 5 / 5 | shown (qa30) |
| P: 기억 없음 + 위치표 (qa30; 활성 fail) | 75.81 ± 1.54 | 76.72 / 74.20 / 75.57 / 74.60 / 77.96 | 75.49 | 215.6 / 222.8 | 402944 (313344) | +4.947 | 4 / 5 | better 수치만 (qa30; P 활성 fail) |
| D: Spikformer(DE) (qa30) | 73.35 ± 3.53 | 68.82 / 73.28 / 77.43 / 76.10 / 71.11 | 72.96 | 175.9 / 180.9 | 192256 (192256) | +7.412 | 5 / 5 | shown (qa30) |
| F2: F, T_h 2 (qa33) | 81.56 ± 4.10 | 81.32 / 74.60 / 83.52 / 83.44 / 84.94 | 80.85 | 129.1 / 134.2 | 390144 (300544) | -0.804 | 3 / 5 | reverse bar only (A2 F4 − F2; qa33; F2가 bar B 통과) |
| F1: F, T_h 1 (qa33) | 80.34 ± 3.49 | 79.28 / 74.82 / 83.70 / 82.51 / 81.40 | 79.65 | 85.5 / 89.5 | 390144 (300544) | +0.415 | 3 / 5 | not shown (A1 F4 − F1; qa33; th1_cost_label supported) |
| D2: Spikformer(DE), T_h 2 (qa33) | 74.41 ± 1.55 | 73.98 / 72.66 / 75.75 / 76.28 / 73.37 | 74.00 | 87.7 / 90.2 | 192256 (192256) | +6.352 | 5 / 5 | 보고만 |
| D1: Spikformer(DE), T_h 1 (qa33) | 72.56 ± 1.05 | 73.54 / 72.31 / 73.41 / 72.61 / 70.94 | 72.35 | 43.7 / 44.9 | 192256 (192256) | +8.198 | 5 / 5 | 보고만 |
| Fb: F + 상대 위치 bias (qa33) | 84.74 ± 2.34 | 84.14 / 81.89 / 85.60 / 88.21 / 83.88 | 84.11 | 216.3 / 223.6 | 391736 (302136) | -3.984 | 1 / 5 | 반대 방향 shown (B4 Fb − F4; qa33; Fb가 높음) |
| Db: Spikformer(DE) + 상대 위치 bias (qa33) | 80.32 ± 4.09 | 81.40 / 80.87 / 84.05 / 81.93 / 73.32 | 79.75 | 176.8 / 181.9 | 193848 (193848) | +0.442 | 4 / 5 | bar only (B2 F4 − Db; qa33) |
| Fc: F + causal mask (qa33) | 81.43 ± 4.10 | 74.60 / 81.76 / 82.51 / 82.64 / 85.64 | 80.89 | 216.3 / 223.6 | 390144 (300544) | -0.671 | 3 / 5 | bar only 반대 방향 (C3 Fc − F4; qa33; Fc의 bar A) |
| Dc: Spikformer(DE) + causal mask (qa33) | 77.09 ± 3.98 | 74.43 / 81.05 / 71.51 / 79.42 / 79.06 | 76.50 | 176.3 / 181.4 | 192256 (192256) | +3.666 | 3 / 5 | bar only (C1 F4 − Dc; qa33; causal_label not shown) |

### 설정별 F − Spikformer(DE) (같은 설정끼리; MIT-BIH = test macro-F1, SHD = test accuracy)

| 과제 | 설정 | F % | D % | F − D (%p) | F가 높은 seed | energy F / D | 등록 판독 (출처) |
|---|---|---|---|---|---|---|---|
| MIT-BIH | T_h 4 (저장 행) | 91.592 | 91.037 | +0.555 | 5 / 5 | 1.047x | shown (qa15 / qa16) |
| MIT-BIH | T_h 2 | 90.965 | 90.521 | +0.444 | 5 / 5 | 1.176x | bar only (A6; qa33) |
| MIT-BIH | T_h 1 | 89.812 | 89.375 | +0.437 | 3 / 5 | 1.483x | bar only (A5; qa33) |
| SHD | T_h 4 (저장 행) | 80.760 | 73.348 | +7.412 | 5 / 5 | 1.230x | shown (qa30) |
| SHD | T_h 2 | 81.564 | 74.408 | +7.155 | 5 / 5 | 1.472x | shown (A6; qa33) |
| SHD | T_h 1 | 80.345 | 72.562 | +7.783 | 5 / 5 | 1.956x | shown (A5; qa33) |
| SHD | 상대 위치 bias 켬 | 84.744 | 80.318 | +4.426 | 5 / 5 | 1.224x | shown (B1; qa33; bias_label shown) |
| SHD | causal mask (둘 다) | 81.431 | 77.094 | +4.337 | 5 / 5 | 1.227x | shown (C4; qa33) |

### 추가 비교 — D에만 bias / causal mask 적용 (같은 설정 비교가 아님; F는 bias · mask 없음)

| 과제 | 설정 | F % | D % | F − D (%p) | F가 높은 seed | energy F / D | 등록 판독 (출처) |
|---|---|---|---|---|---|---|---|
| SHD | F는 mask 없음, D만 causal mask | 80.760 | 77.094 | +3.666 | 3 / 5 | 1.227x | bar only (C1; qa33; causal_label not shown) |
| SHD | F는 bias 없음, D만 bias 켬 | 80.760 | 80.318 | +0.442 | 4 / 5 | 1.223x | bar only (B2; qa33) |

### 참고: 발표 수치 (다른 protocol · 다른 논문의 보고값; 우리 행과 판정하지 않음)

**MIT-BIH** (NSMT preprint Table 5에 실린 값; preprint는 "taken from the corresponding papers"라고 적음. class 수 5, 분할 · 전처리 · energy 계산 방식이 논문마다 다를 수 있음. NSMT 행은 seed 한 번)

| 모델 | accuracy % | F1 % | energy |
|---|---|---|---|
| Y. Xing et al. [44] | 98.26 | 89.09 | 346.33 µJ |
| A. Rana and K. Kim [30] | 93.8 | 86.4 | 278 mW |
| M. Scrugli et al. [33] | 98.4 | – | 50.98 µJ |
| K. Buettner and A. George [5] | 97.8 | 87.9 | 34.5 µJ |
| B. Reddy et al. [32] | 85.94 | – | – |
| NSMT (preprint) | 98.45 | 91.91 | 19.05 µJ |

**SHD** (SpikeWeave 원문 Table 1의 값; 우리 protocol(처음 1 s, 10 ms bin 100개, 화자 9 validation, 50 epoch, augmentation 없음)과 다름. SpikeWeave 원문은 SHD의 시간 표현을 "must be specified separately"라고만 쓰고 자세한 binning을 밝히지 않음)

| 모델 (Table 1 표기) | neuron · 구조 | param | T × N | accuracy % |
|---|---|---|---|---|
| Zenke & Vogels, 2021 | LIF, recurrent | 249.0K | 250 × 1 | 84.00 |
| Yin et al., 2021 | ALIF, recurrent | 141.3K | 250 × 1 | 84.40 |
| Fang et al., 2023 (PSN) | PSN, FF | 232.5K | 250 × 1 | 89.75 |
| Wang et al., 2026 (SpikCommander) | LIF | 0.19M | 100 × 1 | 96.41 |
| SpikeWeave | multi-dendrite, attention | 0.27M | 100 × 1 | 96.43 |
