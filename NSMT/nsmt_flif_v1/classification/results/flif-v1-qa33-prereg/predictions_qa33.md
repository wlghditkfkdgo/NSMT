# qa33 / E35 사전 예상 (작성 2026-12-24 10:55 KST; qa33 code 변경 · build check · smoke 전; 이 파일 작성 후 처음 고치는 code는 runner와 train_shd_qa30.py)

근거: 저장 결과(MIT-BIH bias 끔 F − D +0.555 %p shown, F − R +0.549; SHD F 80.76 / D 73.35 / L 83.67 %), qa32 SHD K_m 82.09 / K_ms 83.53, 기존 T_h 실험 없음. blind 아님(저장 결과를 앎).
d = A − B (MIT-BIH test macro-F1 %p, SHD test accuracy %p), 5 seed 규칙 |평균| ≥ 0.5 %p + 4 / 5 seed.

| ID | 비교 | 예상 판정 | 예상 평균 범위 | 비고 |
|---|---|---|---|---|
| PA1 | MIT-BIH A1 F(T4) − F(T1) | no clear difference | [−0.3, +0.8] | |
| PA2 | SHD A1 F(T4) − F(T1) | no clear difference | [−1.5, +1.5] | |
| PA3 | MIT-BIH A3 D(T4) − D(T1) | better (T4 높음) | [+0.5, +2.0] | |
| PA4 | SHD A3 D(T4) − D(T1) | no clear difference | [−1.5, +1.5] | |
| PA5 | 두 과제 A7 상호작용 (F1 − D1) − (F4 − D4) | no clear difference | MIT-BIH [−0.5, +1.5], SHD [−2, +2] | |
| PA6 | energy 비 F(T1) / F(T4) | — | MIT-BIH 0.30–0.40, SHD 0.30–0.45; D(T1) / D(T4) 0.22–0.32 | syops |
| PA7 | 실행 | 40 / 40 RESULT, hippocampus 발화율 T1 < T4 | | |
| PB1 | SHD B1 F_pe1 − D_pe1 | better (F 높음) | [+2, +6] | |
| PB2 | SHD B3 D_pe1 − D_pe0 | better | [+2, +7] | |
| PB3 | SHD B4 F_pe1 − F_pe0 | no clear difference | [−1.5, +1.5] | |
| PC1 | SHD C1 F − D_C | better (F 높음) | [+2, +6] | |
| PC2 | SHD C2 D_C − D | better | [+1.5, +6] | |
| PC3 | SHD C3 F_C − F | no clear difference | [−2, +1] | |
| PK1 | MIT-BIH H1 F − K_m | no clear difference; cost label supported | [−0.5, +0.5] | |
| PK2 | MIT-BIH H2 K_m − K_ms | no clear difference | [−0.5, +0.5] | |
| PK3 | MIT-BIH K_ms key LIF 활성 | pass | | |

채점: 판정이 같으면 맞음; 범위는 따로 셈(맞음 / 틀림); 실행 · 활성 항목은 pass / fail.
