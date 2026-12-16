# qa18 사전 예상 (2026-12-16 15:45 KST, smoke 51행 중 test 점수를 본 것: D S1 ETTm2 H720 0.400203 / H96 0.180142, D S2 ETTm2 H96 0.176900 — 3행; 나머지 smoke 행과 판정 결과를 보기 전에 적음; 맹검 아님)

근거로 본 것: 11-29 patch 격자(옛 recipe, P32 / S8 −0.70 / −0.51 %, P32 / S16 −0.60 / −0.92 %, P32 / S32 −1.09 / −1.17 %, P8 / S2(46 token) +0.53 / +0.87 % vs P8 / S4), qa17 N60(F32 / S32 − F8 +0.12 %, 4 / 12, 0.208배; D32 / S32 − D8 +0.33 %; F32 / S32 − D32 / S32 +0.08 %; F8 − D8 +0.29 %), SpikF Table 8(synchronization 제거 → 원래: ETTh1 0.444 → 0.440, ETTm1 0.391 → 0.388, Weather 0.246 → 0.245), smoke energy(D S1 ETTm2 H720 126.6 µJ vs 저장 D8 41.9 µJ).

| ID | 비교 | 예상 판정 | 예상 bar | 예상 효율 (T1 / T3) | 예상 energy 비 |
|---|---|---|---|---|---|
| P1 | T1 F32/S16 − F8 (6 token) | no clear difference | below | met | 0.20–0.40배 |
| P2 | T1 F32/S8 − F8 (10) | no clear difference | below | met | 0.35–0.60배 |
| P3 | T1 F32/S4 − F8 (18) | no clear difference | below | not met (energy > 0.70배) | 0.70–1.00배 |
| P4 | T1 F32/S2 − F8 (34) | no clear difference | below | not met | 1.2–1.8배 |
| P5 | T1 F32/S1 − F8 (66) | no clear difference, R > 0 | below | not met | 2.5–3.5배 |
| P6 | item 3 label | "no patch-32 stride passes the adoption bar against P8 / S4 -> keep P8 / S4"; efficiency met at S16, S8 | | | |
| P7 | T2 F32/S − D32/S, 5 stride 모두 | no clear difference | below | — | 0.95–1.10배 |
| P8 | neo label | "F not clearly better than D at any patch-32 stride" | | | |
| P9 | T3 D32/S − D8, 5 stride 모두 (보고) | no clear difference | | | |
| P10 | 경향 | R(T1, S1) > R(T1, S16) (token이 많을수록 낫지 않음) | | | |
| P11 | F의 Neocortex 발화율(rho_neo, 12 run 평균) | S1 > S16 | | | |
| P12 | S1 F8y − F8 (sync, F) | no clear difference | below | — | 0.95–1.05배 |
| P13 | S2 D8y − D8 (sync, D) | no clear difference | below | — | 0.95–1.05배 |
| P14 | sync label | F, D 모두 "no basis to use the step loss" | | | |
| P15 | interaction R(S1) − R(S2) | 절댓값 < 1 %p | | | |

채점: 등록 판정 · label 문자열이 예상과 같으면 맞음, 다르면 틀림, 반올림 보류는 채점하지 않음. energy 범위는 범위 안이면 맞음. P10 · P11은 판정기의 보고 수치로 채점.
