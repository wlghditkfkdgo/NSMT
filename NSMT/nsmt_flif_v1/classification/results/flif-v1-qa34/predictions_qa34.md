# qa34 (C-i) 사전 예상 — 작성 2026-12-24 10:58:24 KST

작성 시점: qa34 code 작성 전, smoke · 평가 출력을 하나도 보기 전. 저장 run의 RESULT 행(정확도 · macro-F1)은 이전 판정에서 이미 알려진 값이다. 이 파일은 작성 후 내용을 고치지 않는다(고칠 일이 생기면 사전 등록 항목에 따로 적는다).

대상: 저장 checkpoint 20개(MIT-BIH F = rd_pop_lif_memd, D = spkall_lif; SHD F_pe0, D_pe0; relative position bias 끔; seed 42 / 7 / 2026 / 123 / 1024). 평가 시점 개입(test, eval mode, BN 통계 고정), 재학습 없음.

| # | 예상 | 채점 방법 |
|---|---|---|
| P1 | J1(causal − full 지표 차이)는 네 칸(MIT-BIH F · D, SHD F · D) 모두 **drop shown**(평균 ≤ −0.5 %p, 5 seed 중 4개 이상 음수). 이유: softmax가 없어 mask가 합산 항 수를 평균 (N + 1) / 2N로 줄여 attention current 크기 · 발화가 학습 분포에서 벗어난다. | 네 칸의 J1 판독이 모두 drop shown이면 맞음(칸별로도 채점) |
| P2 | J2(causal − matched random)는 네 칸 모두 **not shown**. 연결 수를 맞추면 미래 연결이 특별히 더 중요하다는 근거는 나오지 않을 것이다(확신 낮음, 특히 SHD는 뒤쪽 bin이 비어 있는 sample이 많아 방향을 예측하기 어렵다). | 칸별 J2 판독이 not shown이면 맞음 |
| P3 | J4(F의 predecessor permutation query 변화 R_q)는 두 과제 모두 **shown**(5 / 5 seed에서 등록 위치 평균 R_q ≥ 0.05). | 과제별 J4 label |
| P4 | D의 sanity gate(predecessor permutation에서 위치 d의 query가 bitwise 그대로, attention current 상대 변화 ≤ 1e-5)는 10 / 10 checkpoint에서 통과한다. | gate 결과 |
| P5 | full 조건의 미래 score 비중(Σ_{j>i}|A_ij| / Σ_j|A_ij|, 전체 합의 비)은 D에서 미래 pair 비율((N − 1) / 2N: MIT-BIH 45.5 %, SHD 49.5 %) ± 10 %p 안이다. | D 10개 checkpoint 모두 범위 안이면 맞음 |
| P6 | causal 조건의 prediction flip(full 대비 argmax가 바뀐 sample 비율)은 MIT-BIH 1 % 초과, SHD 10 % 초과(각 과제 F · D의 5 seed 평균). | 과제 × model 네 칸 평균 |
| P7 | attention LIF 발화율은 causal과 random 조건 모두 full보다 낮다: D는 10 / 10 checkpoint, F는 방향이 섞인다(signed query라 current가 커질 수도 있음). | D 10개에서 두 조건 모두 감소면 맞음; F는 채점하지 않음(서술 예상) |
