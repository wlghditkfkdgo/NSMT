# 감사 요청 C (read-only): 사용자 질문 6 / 7 — MIT-BIH patch 원인 실험과 아이디어 B의 기여 ablation

(공통 배경은 아래 붙인 내용과 같다.)

## 사용자 원문 (2026-12-12, 해당 항목만)
> 6. 너가 [7. MIT-BIH에서 patch 개수를 늘리면 성능이 떨어지는 이유]에 제안한 가설들의 원인을 가를 수 있는 실험을 수행하고 이 문제점을 해결할 수 있는 방안을 제시해줘. patch개수 11개는 우리가 Neocortex의 역할을 주장하기에는 다소 주장을 약화시키는 약점이라고 생각해.
> 7. 아이디어 B에서 '대표적인 contribution'들에 대한 실험을 진행해보고 채택할지 말지를 정해보자. - 순서에 대한 ablation - T=N를 통한 시간 정보 습득에 대한 ablation - memory(state간) 에 대한 ablation - Neocortex 역할에 관한 ablation 등

## 질문 6 — MIT-BIH patch 수와 성능
지난 분석(`NSMT/nsmt_flif_v1/forecasting/qa_20261211/codex/out_mitpatch.md`, 너의 이전 답): 기준 model patch 32 / stride 16 (token 11) 91.713, 16 / 8 (23) 90.281, 8 / 4 (46) 89.679; Spikformer(DE) 91.200 / 89.515 / 88.310. 가설: 짧은 국소 문맥(patch 8 = 64 ms), 평균 희석(단순 1/N은 반증), attention 합 크기(softmax·key 수 나눗셈 없음, scale 384^−1/2 고정), 최적화(같은 lr / epoch에서 마지막 train CE 4.6배), 소수 class(상심실성 −6.45 %p), 공통 부분(Spikformer(DE)도 하락), energy. 너는 12 run(+6) 최소 실험을 제안했다.
내 초안(pop LIF (나), seed 3, 나머지는 저장 protocol):
- A patch 32 / stride 4 (token 40, `PATCH=32 STRIDE=4`, 끝 replicate padding 1 stride): token 하나의 범위는 기준과 같고 token 수만 많다 → 짧은 국소 문맥 가설 검사.
- B patch 8 / stride 4 + hippocampus attention 점수 scale × 11/46(새 flag `--attn_scale_mult`, 기본 1 = 지금과 bit 동일): query마다 합해지는 key 수를 token 11개 수준으로 맞춤 → attention 합 크기 가설.
- C patch 8 / stride 4, 90 epoch(`EPOCHS=90`, cosine도 90에 맞춤) → 최적화(덜 학습) 가설.
- A 설정에서 Neocortex 기여 측정(보고): A + 기억 없는 대조, A + Neocortex 층을 뺀 model, A + Spikformer(DE) — token 40에서 Neocortex의 몫이 token 11보다 큰지.
- 읽기 후보: 회복 비율 r = (X − patch 8 결과) / (기준 − patch 8 결과)를 seed마다; "회복" = 평균 r ≥ 0.5 & X − patch 8 뚜렷한 차이(+0.5 %p, 2 / 3). 해결책 = 기준과 뚜렷한 차이 없거나 나은 token 많은 설정(energy 보고; 1.5배 기준은 넘을 가능성이 큼).
- run: A / B / C / A 대조 3개 = 6 조건 × 3 = 18 run(C는 약 3.5시간짜리).
검토해 줄 것:
1. 이 조건들이 가설을 실제로 가르는지(특히 A가 "token 수 효과"와 "국소 문맥 효과"를 가르는지 — patch 32 / stride 4는 이웃 token이 7/8 겹쳐 token 사이 정보가 중복됨; B의 scale 선택; C에 lr 변화가 필요한지), 빠진 핵심 조건(예: patch 16 / stride 16, 같은 token 수에서 국소 문맥만 바꾼 비교), 줄일 수 있는 조건.
2. 해결책 관점: "token이 많은 분류 설정에서 Neocortex 역할을 보여 준다"는 사용자 목표에 대해 무엇을 해결책으로 제시해야 하는지(token 많은 설정의 정확도·energy, Neocortex 기여의 크기). validation split 없이 test로 고르는 위험과 대안.
3. 사전 판정 규칙과 해석표.

## 질문 7 — 아이디어 B의 대표 contribution ablation과 채택 결정
아이디어 B(`rd_pop_lif_memd_kd`): 마지막 Neocortex 층 spike → 작은 decoder(Dropout 0.1 → D/8 → D, bias 없음, 자기 AdamW group wd 1.0) → hippocampus 마지막 block 출력의 T_h 평균(detach)과 MSE, λ = MIT-BIH 5 / ETTh1 2 / ETTh2 1 / ETTm1 1 / ETTm2 0.9, 학습 때만. 결과(2026-12-12): ETT R +0.28 % (7 / 12 낮음), MIT-BIH −0.19 %p, 둘 다 뚜렷한 차이 없음, 채택 기준 미달; Neocortex 발화 ETT 0.039 → 0.125.
기준 model의 기여(저장): MIT-BIH 기준 − 기억 없는 대조 +0.35 %p (3 / 3, 뚜렷하지 않음), − 순서 섞은 대조 +0.67 (3 / 3, better), − Neocortex 층 뺀 model +0.67 (better), − Spikformer(DE) +0.51 (better). ETT(입력 96, H720, 4 dataset): − 층 뺀 model R −0.63 % (8 / 12), − 기억 없는 대조 −0.10 % 근처(입력 96 보고), − Spikformer(DE) −0.71 % (10 / 12). ETTh1 / ETTm1 × H96 / H720(12쌍): 순서 −0.37 %, 기억 +0.08 %.
내 초안:
- 아이디어 B model에 같은 ablation을 건다: (i) 순서: kd + 순서 섞은 Neocortex(`--neo_shuffle`), (ii) 기억(state 간): kd + 기억 없는 Neocortex(`--neo_memoryless`, token마다 1 step, 0에서 시작), (iii) T = N: kd + "token 축이 아니라 반복 축 시간"(새 `--neo_trep 1`: 각 token을 따로, hippocampus처럼 T_h = 4번 반복 입력해 그 4 step 동안만 state가 흐르고 token 사이로는 흐르지 않음; hippocampus step k의 query = 같은 token의 Neocortex step k의 reset 전 membrane — 아이디어 A가 쓴 per-step query 배치 재사용), (iv) Neocortex 역할: Neocortex 층을 뺀 model(kd는 Neocortex가 없으면 정의되지 않으므로 저장 run 재사용).
- 기준 model 쪽 짝: (iii) 기준 + T = N ablation(새), 순서 섞은 대조 ETTh2 / ETTm2(없어서 새로), 나머지는 저장.
- kd decoder 입력 정렬: 순서 섞은 경로에서는 spike를 원래 token 위치로 되돌리고, 기억 없는 경로는 [1, N·B] → [N, B]로, T = N ablation은 T_h 4 step 평균.
- run: kd + 순서 / kd + 기억 / kd + T = N / 기준 + T = N 각 15(MIT-BIH 3 + ETT 12) = 60, 기준 순서 섞은 대조 ETTh2 / ETTm2 6 → 66.
- 읽기 후보: 기여 c마다 기준 쪽 간격 = 기준 − 기준의 ablation, kd 쪽 간격 = kd − kd의 ablation(Neocortex 역할은 둘 다 층 뺀 model과 비교). 각 간격에 위 판정 규칙. 상호작용 = kd 쪽 간격 − 기준 쪽 간격(MIT-BIH %p, ETT 로그비 %)을 seed / 쌍마다.
- 채택 규칙 후보: 아이디어 B 채택 = (a) kd − 기준이 어느 과제에서도 worse가 아님(이미 충족), (b) 네 기여 중 2개 이상에서 kd 쪽이 더 뚜렷함(kd 쪽 간격이 보이고 기준 쪽은 안 보임, 또는 상호작용이 뚜렷함: MIT-BIH ≥ +0.5 %p & 2 / 3, ETT ≤ −1 % & 8 / 12), (c) 반대로 뚜렷해진 기여가 없음. 정확도 채택 기준(+0.1 %p / 0.001)은 이미 미달이므로 별도 보고.
검토해 줄 것:
1. "T = N를 통한 시간 정보 습득"의 ablation 정의. 기억 없는 대조(1 step)와 무엇이 다른지, 반복 축 4 step + per-step query가 맞는 대조인지(계산량 4배, 발화 증가), 더 나은 정의(예: 마지막 step query를 T_h에 복사, 반복 수 1 / 4 둘 다, token 축 길이와 같은 수의 반복 등). 기억 없는 대조가 population Neocortex에서 거의 발화하지 않는다는 기존 지적(2026-11-03 log)과의 관계.
2. kd와 각 ablation의 조합에서 kd 손실의 의미가 유지되는지(특히 순서 섞은 경로, 반복 축 경로), 정렬 방식.
3. 채택 규칙의 타당성(3 seed / 12쌍에서 "간격의 차이"를 판정하는 통계적 힘, 다중 비교), 더 나은 규칙. 정확도 기준 미달인 아이디어 B를 "기여가 뚜렷해지면 채택"하는 것이 논리적으로 맞는지.
4. 66 run 규모가 필요한지, 줄일 방법.

## 전체 실행 계획 검사
질문 1 / 3 / 5 / 6 / 7의 학습 run(약 30 + 6 + 30 + 18 + 66 = 150)과 질문 2 / 4 / 3(보고)의 학습 없는 평가를 사전 등록 commit 하나 + pool 하나(단계: 재현 점검 2 run → 학습 없는 평가 → 학습 → 요약)로 돌릴 계획이다. 순서·규모·우선순위(예: 일부를 줄이거나 뒤로 미루기), 재현 점검, fail-closed 요소를 검토해 달라.

## 답의 형식
항목마다: (1) 판정(승인 / 수정 / 다시 설계), (2) 고칠 점(P1 / P2 / P3), (3) 기대효과와 가설, (4) 분석 방법·사전 판정 규칙, (5) 쓸 수 있는 주장 / 없는 주장. code에서 확인한 사실과 추론을 구분.
