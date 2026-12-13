# 감사 요청 B (read-only): 사용자 질문 2 / 4 — 학습 없는 분석 2종의 설계 검사

(공통 배경은 아래 붙인 내용과 같다.)

## 사용자 원문 (2026-12-12, 해당 항목만)
> 2. [첫 token으로 branch를 미리 채우기] 실험에서 "위치 구조가 크게 줄어든 이유"에 대하여 분석해.
> 4. [과거 바꾸기는 과거–현재 연결(반쯤 겹치는 patch의 일관성)도 깹니다. 그래서 이것은 "자기 과거와 맞아야 한다"는 민감도이지, 과거 내용만의 인과적 몫이나 정확도 이득의 근거가 아닙니다.] 이니까 오히려 우리의 주장에 약간 역행하는 결과로 비춰질 수 있다는 것이네. 그렇다면 Neo 출력에서 현재 token이 과거 token과 "인과적 관계"에 놓여있다고 주장할 수 있는 실험이 있을까? 그 실험을 계획하고 우리가 얻을 수 있는 "기대효과"와 그에 따른 주장들을 정리해줘. 그리고 감사 에이전트에게 검증을 받아.

## 질문 2 — fill model에서 위치 구조가 줄어든 이유
사실(2026-12-12 01:24 log 4–6절, `cvp_eval.py`): MIT-BIH 기준 model의 Neocortex 출력(마지막 층 soma reset 전 membrane, BatchNorm 전)에서 token 번호를 맞히는 정확도 0.727, fill model 0.505; 위치별 평균의 분산 몫 0.076 → 0.015; 출력 크기(L2, token당 평균) 기준 28.51 / fill 77.31; Neocortex 발화율 0.0821 → 0.2261. 기억을 끈 출력에서는 기준 0.323, fill 0.420(fill이 더 높음, 사전 예상과 반대). ETT는 기준 0.119, fill 0.115(거의 같음; 우연 0.042).
fill의 정의: Neocortex의 모든 population neuron의 branch 초기값 = 그 neuron 자신의 token 0 입력 전류(soma는 0에서 시작). 기준은 branch 0에서 시작해 τ 4–32로 충전된다.
내 초안 분석(`fillpos_eval.py`, 새 script, 학습 없음, 저장 checkpoint만):
- 대상: MIT-BIH 기준 / fill × seed 3, ETT 기준 / fill × 12 run.
- (a) 층별·양별 위치 구조: embedding neuron, Neocortex 층 1, 층 2 각각에서 branch state(branch마다), soma reset 전 membrane, spike의 위치 해독 정확도(`cvp_eval.pos_accuracy`와 같은 ridge)와 위치별 평균의 분산 몫. 분산 몫은 분자(위치 간 분산, 절대값)와 분모(전체 분산)를 따로 보고.
- (b) test 때 초기값 교환(2 × 2): 기준 model을 fill 초기값으로, fill model을 0 초기값으로 돌려 같은 양을 잰다. 정확도(macro-F1 / MSE)는 보고만.
- (c) 학습 안 한 network(같은 seed 초기 weight, BatchNorm 통계 다시 잼 — `probe_mb.py` / `probe_ab.py`와 같은 방식)에서 0 초기값 vs fill 초기값.
- (d) 충전 곡선: 기준 model에서 branch별 위치별 평균 / 늦은 위치 평균을 1 − (1 − 1/τ)^(t+1)과 비교.
- 가설: H2-1 기준 model의 위치 신호 대부분은 0에서 시작하는 충전 과도 구간(느린 branch τ 16 / 32가 11 token 안에 다 차지 않음)에서 온다 → 기준 model에 test 때 fill을 넣으면 위치 해독이 크게 떨어지고, fill model에 0 초기값을 넣으면 오른다, 학습 안 한 network에서도 같은 방향. H2-2 분모 효과: fill은 발화와 출력 크기를 키워 위치 간 분산은 비슷한데 전체 분산만 커졌다 → 분자는 그대로, 분모만 커짐. H2-3 학습 적응: fill model이 위치를 덜 쓰도록 학습됨 → 초기값 교환으로 되돌아오지 않음.
- 사전 판정 후보: "초기값이 원인" = MIT-BIH에서 (기준 model, 0 초기값) − (기준 model, fill 초기값) 위치 해독 차이 ≥ 0.1 & 3 / 3, 그리고 (fill model, 0 초기값) − (fill model, fill 초기값) ≥ 0.1 & 3 / 3. ETT는 기준·fill이 거의 같아 보고만.
검토해 줄 것: 원인 가설 목록이 빠짐없는지(예: MIT-BIH 입력 자체의 위치 구조 — beat가 R-peak에 맞춰 있고 뒤가 0으로 채워짐 — 와 상호작용), 각 측정이 가설을 가르는지, 판정 후보의 타당성, 교환 실험의 분포 이동 문제, 더 간단하거나 더 강한 분석.

## 질문 4 — Neocortex 출력이 과거 token과 인과 관계에 있음을 보이는 실험
지난 결과의 약점: 과거 바꾸기(같은 위치, 다른 sample의 과거 0..t−1 + 자기 t..)는 과거–현재 연결을 깨서 분포 밖 입력을 만든다. 그래서 하락은 "자기 과거와 맞아야 한다"는 민감도일 뿐이다. 기존의 recall probe(과거 token을 선형으로 읽어 냄)는 상관 근거다.
내 초안(`causal_eval.py`, 학습 없음, 저장 기준 model: MIT-BIH seed 3, ETT 12 run; 비교로 같은 weight의 기억 끔, 학습 안 한 network):
- K1 개입 영향 행렬(interventional influence): source token s 하나만 Neocortex 입력에서 바꾼다(do(x_s := x'_s); hippocampus 입력은 그대로). x'_s는 두 종류: (i) 다른 sample의 같은 위치 token(draw 3), (ii) 작은 Gaussian 잡음(그 위치 token 표준편차 × 0.1). 모든 t에서 Neocortex 출력 변화 I(t, s) = E‖o_t(do) − o_t‖ / E‖o_t‖. lag 곡선 I(lag) = s 평균. 점검: t < s에서 정확히 0(미래 의존 없음), 기억 끔 model은 t ≠ s에서 0. 보고: 영향이 I(0)의 5 % 이상인 최대 lag. 겹치는 patch 때문에 lag 1은 직접 경로가 섞일 수 있어 lag ≥ 2를 주로 본다(MIT-BIH patch 32 / stride 16, ETT 8 / 4: lag 2부터 patch가 겹치지 않음).
- K2 경로별 효과(path-specific effect, activation patching): 같은 개입을 Neocortex 입력에만 넣되 (carried) source 위치 s의 query는 원래 값으로 되돌려, 바뀌는 것은 s 뒤 token의 query뿐(= state가 실어 나른 과거)이게 한다; (direct) s의 query만 바뀌고 뒤 query는 원래 값; (total) 둘 다. 결과 변화: MIT-BIH 예측 분포의 KL(원래 ‖ 개입), 예측이 바뀐 beat 비율, macro-F1 변화; ETT 상대 MSE 변화, 예측 변화 크기. 기억 끔 model은 carried = 0(점검).
- K3 자연 반사실(natural counterfactual, MIT-BIH만): beat 뒤쪽 0으로 채워진 token(patch 32에서 token의 32.6 %)은 현재 입력이 모든 sample에서 똑같다. 그 위치의 Neocortex 출력 차이는 과거에서만 온다. (a) 그 위치 출력의 sample 간 분산(기억 끔이면 0), 그 출력만으로 class를 읽는 선형 probe 정확도; (b) 그 위치의 query를 같은 위치에서 현재 token도 0인 다른 beat의 query로 바꿔 macro-F1 변화 — 바꾼 query는 실제 data에서 같은 현재 입력·같은 위치에 나타나는 값이라 이어 붙임(splice)이 없다.
- 읽기 후보(사전 등록용): K1 lag ≥ 2에서 I > 0 (모든 run) & 기억 끔 0; K2 carried 효과 > 0이고 같은 크기의 무작위 query 잡음보다 큼(대조 필요?); K3 (b) 하락 ≥ 0.5 %p & 2 / 3.
- 기대효과와 주장 후보: "Neocortex 출력은 과거 token의 개입에 인과적으로 반응하고(lag L까지), 그 반응은 token 사이 state가 실어 나른다(기억 끔에서 0)", "예측은 state가 뒤 query로 실어 나른 과거 내용에 반응한다(경로별 효과)", "현재 입력이 같은 자리에서도 query에는 sample별 과거가 남고 분류에 쓰인다".
검토해 줄 것:
1. 각 실험이 "인과"라는 말을 쓸 자격이 있는지(구조상 당연한 결과와 비자명한 결과 구분: recurrent model에서 o_t가 과거에 의존하는 것 자체는 구조상 당연하다), 어떤 대조가 있어야 비자명해지는지(학습 안 한 network, 기억 끔, 순서 섞은 대조, 잡음 크기를 맞춘 무작위 query 변경 등).
2. 개입 x'_s의 분포 문제(다른 sample token = 겹치는 이웃 patch와 불일치; 잡음 = 작고 국소적)와 더 나은 개입(예: raw 신호의 stride 구간을 바꾸고 다시 patch로 자르기).
3. K2 경로 분해가 맞게 정의됐는지(hippocampus attention은 window 안 모든 token을 보므로 "과거"는 hippocampus에도 직접 있다 — 이것이 해석에 주는 제약), 측정 지표 선택.
4. K3의 타당성(0 token에서도 patch는 겹치므로 직전 token이 0이 아닐 수 있음; 같은 현재 입력인지 정확히 정의; donor 조건), ETT에서 비슷한 자연 반사실을 만들 방법이 있는지.
5. 결과별로 쓸 수 있는 주장, 쓸 수 없는 주장. 가장 대표적인 실험 하나를 고른다면 무엇인지.
6. "과거 바꾸기" 결과가 우리 주장에 역행하는가에 대한 판단.

## 답의 형식
항목마다: (1) 판정(승인 / 수정 / 다시 설계), (2) 고칠 점(P1 / P2 / P3), (3) 기대효과와 가설, (4) 분석 방법·사전 판정 규칙 제안, (5) 쓸 수 있는 주장 / 없는 주장. code에서 확인한 사실과 추론을 구분.
