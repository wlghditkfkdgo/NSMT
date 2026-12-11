# 감사 요청 (읽기 전용, 사용자 직접 요청 2026-12-11 저녁): recall probe로 무엇을 주장할 수 있나, 그리고 Hippocampus + Neocortex 두 경로를 합친 구조의 contribution

당신은 이 저장소의 정규 감사자(Codex)와 같은 역할입니다. 사용자가 직접 요청했습니다(원문):

"3. 'accumulation aux 기반 probe'는 "현재 token은 과거 token의 영향을 크게 받아 연산됨"을 보일 수 있잖아. 이를 논문에서 주장할 수 있는 표현으로는 무엇이 있을까? 그리고 그것을 주장하기에 충분히 뒷받침되는 실험일까?
- (a)에 의해서 "과거를 담는 것은 LIF 동역학 자체의 성질"임이 드러난다면, 이 것을 "정량적으로" 밝혀낸 것도 하나의 evidence가 될 수 있지 않을까? "우리 모델은 이러한 LIF 동역학의 natural한 성질을 적극적으로 활용하기 위해 Neocortex path(T=N)를 구축했다"라고.
- 그렇다면, Hippocampus와 Neocortex path를 합치는 것은, 즉 결국 Hippocampus는 기존의 SNN기반 Transformer 모델들과 동일한 연산 방식(T번 반복 or encoding하여 spiking 시간 축 생성) 을 취한다는 점에서 어떤 (1) 구조적 이득 혹은 (2) 차별성이 있을까? 매력적으로 주장할 수 있는 분명한 contribution에 대해서 서술해줘. 그리고 감사 에이전트와 논의해줘."

## 규칙
- 읽기만 하세요. 파일 쓰기, git 상태 변경, 학습, GPU 사용, 프로세스 조작을 하지 마세요. `NSMT/docs/ASSESMENT.md`에 append하지 마세요. 결과는 최종 답변 본문으로만 내세요.
- 수치는 저장소의 log / 결과 파일에서 직접 확인한 것만 쓰고, 확인 못 한 것은 "미확인"이라고 쓰세요. 문헌을 말할 때는 확인한 출처(논문 이름·연도·절, 공식 code 경로)를 달고, 기억에만 의존하면 "기억에 의존, 미확인"이라고 쓰세요.
- 사용자는 한국어로 읽습니다. 문장은 한국어로, 논문 용어(token, patch, attention, query, membrane potential, Neocortex, hippocampus, positional encoding, time step 등)는 영어로. **설명 없는 약어·내부 기호(F / M / U / D, N21, C1 같은 것)를 답변에 쓰지 마세요.** 꼭 필요하면 처음에 풀어 쓰세요. model은 "기준 model(pop LIF (나))", "Neocortex 제거 model(Spikformer(DE))", "기억 없는 대조(token 사이 state를 끊고 다시 학습)", "Neocortex 층만 뺀 model(query = Neocortex 입력 전류)"처럼 부르세요.
- 논문 문장 후보는 영어로 쓰고 바로 아래에 한국어 뜻을 다세요.

## 읽을 것
- 실험 기록: 저장소 루트 `docs/MODI_PROJECT_LOG.md`. 관련 항목의 줄 번호:
  - 18761행~ (12-10 04:38) 순서 / 기억 대조와 recall probe 결과
  - 21100행~ (12-10 23:11) 이전 검토: probe가 뒷받침하는 범위
  - 22226행~ (12-11 01:37) probe (a): 학습 안 한 weight 대조
  - 22361행~ (12-11 02:33) probe (b): 과거 정보 방향 지우기
  - 22409행~ (12-11 02:43) "Neocortex 층만 뺀 model" 결과
- 논문 초안: `NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md` (1절 전체 주장, 2.1 구조 표, 3절 주장 C1 / C2 / C5, 6절 수치 등록부).
- code: `NSMT/nsmt_flif_v1/classification/model.py` (`NeoLayer.forward_ms` 501행, `TemporalBlock.forward` 586행, `neo_forward` 1336행), `layers.py` (attention `SSA_rel_scl`, `q_direct`), `probe_recall.py`, `probe_ab.py`.

## 지금까지의 사실 (log에서; 직접 다시 확인하세요)
구조: hippocampus 경로는 모든 token을 병렬로 T_h = 4번 반복 처리하는 spiking attention(기존 spiking Transformer와 같은 방식, positional encoding 없음). Neocortex 경로는 token 하나를 time step 하나로(T = N) 순서대로 LIF 층(embedding LIF → population LIF 2층, membrane shortcut)에 넣고, 마지막 층 soma의 reset 전 membrane을 BatchNorm만 거쳐 hippocampus attention의 query로 준다(key / value는 hippocampus spike).

recall probe (ETTh1 / ETTm1 × horizon 96 / 720 × seed 3 = 12 run, 입력 96, token 24개, 학습 없음; 얼린 Neocortex state에서 ridge로 d token 전 원 token을 읽은 R²):
| d | 현재 token만 | 학습 model | 학습 model, token 사이 state 끊음 | 학습 전(같은 seed 초기 weight) | 학습 전, state 끊음 |
|---|---|---|---|---|---|
| 2 | 0.3514 | 0.5493 | 0.3519 | 0.4801 | 0.3515 |
| 3 | 0.1644 | 0.4970 | 0.1652 | 0.4463 | 0.1645 |
| 4 | 0.1122 | 0.4288 | 0.1131 | 0.3883 | 0.1125 |
- d = 0(현재 token 자신): 학습 model 0.616, state 끊으면 1.000.
- 학습 model이 현재 token보다 더 담는 몫 중 학습 전에 이미 있는 비율: 65 / 85 / 87 %. 학습이 더하는 몫 +0.069 / +0.051 / +0.041 (12 / 12 양수).
- dataset별(학습 model, d = 2 / 3 / 4): ETTh1 0.331 / 0.254 / 0.161 (현재 token만 0.196 / 0.051 / 0.083), ETTm1 0.768 / 0.740 / 0.696 (현재 token만 0.507 / 0.278 / 0.141).

개입 실험(같은 12 run, 학습 없음): test 때 Neocortex token 순서를 섞으면 test MSE +6.18 % (12 / 12), token 사이 state를 끄면 +7.66 % (12 / 12). dataset별 state 끄기: ETTh1 +4.41 / +6.52 %, ETTm1 +10.94 / +8.78 %.

다시 학습한 대조(정확도): 입력 96에서 기준 model − 기억 없는 대조 = +0.08 % (6 / 12, 뚜렷한 차이 없음). 입력 336(horizon 720, 4 dataset): −1.72 % (8 / 12, 기준 model이 나음; ETTh1 −5.06 %; 단 입력 336은 validation이 첫 0.25–1 epoch에 바닥을 찍어 고른 checkpoint 대부분이 첫 epoch임). MIT-BIH: +0.35 %p(뚜렷한 차이 없음).

과거 정보 방향 지우기(probe (b), k = 8): 지운 뒤 다시 맞춘 R² ≈ 0. test MSE 증가는 probe 방향 +2.29 %, 무작위 8차원 +1.19 %, 차이 +1.10 % (7 / 12) → 사전 기준(≥ 1 %이고 8 / 12)으로 "보이지 않음". ETTh1: 차이 −1.62 / −2.08 %; ETTm1: +2.78 / +5.31 %이지만 현재 token 방향을 지워도 비슷(+4.06 vs +4.43 %).

Neocortex 제거 관련(정확도): MIT-BIH에서 기준 model − Neocortex 제거 model +0.51 %p(나음), 그중 기준 model − Neocortex 층만 뺀 model +0.67 %p(3 / 3), Neocortex 층만 뺀 model − Neocortex 제거 model −0.16 %p. ETT 입력 96 horizon 720: 기준 model − Neocortex 제거 model −0.71 % (10 / 12, 뚜렷한 차이 없음, 채택 기준 통과). energy(syops): 기준 model / Neocortex 제거 model ≈ 1.00–1.04배.

## 내(Claude) 초안 — 독립적으로 판정하고 틀린 곳을 고쳐 주세요
(가) probe로 쓸 수 있는 문장: "In the T = N pathway the query of token t is a causal summary of the tokens seen so far, not a function of that token alone: a frozen linear probe recovers the raw content of tokens 2–4 steps back from the membrane state with R² 0.43–0.55, against 0.11–0.35 from the current token, and the excess vanishes when the inter-token state is reset with the same weights." → "표현이 과거에 의존한다(담는다)"는 충분히 뒷받침. 사용자의 "현재 token은 과거 token의 영향을 크게 받아 연산됨"은 "표현(query)" 수준에서는 맞지만, "model 출력이 과거에 크게 좌우된다"는 뜻이라면 probe가 아니라 개입 실험(state 끄기 +7.66 %)이 근거이고, 정확도 이득은 주장할 수 없다.
(나) (a)에 대해: "This memory is an inductive bias of the architecture rather than a learned behaviour: 65–87 % of the excess is already present at random initialisation (12 / 12 runs); training adds +0.04–0.07." 는 쓸 수 있는 정량 근거. 단 (1) leaky integrator가 과거를 담는 것 자체는 새 사실이 아니다(reservoir computing의 echo state 성질 등) — 새로움은 "spiking Transformer의 T = N 경로에서 얼마나 담기는지 재고, 같은 weight에서 state만 끊으면 0이 됨을 보인 것". (2) "적극적으로 활용"은 지나치다 — "쓴다"의 근거는 state 끄기뿐이고, 기억 없이 다시 학습해도 입력 96 정확도는 같다. "드러내도록 설계했다(designed to expose)" 정도가 맞다.
(다) 두 경로를 합친 구조의 차별성 후보:
  1. "Two clocks in one network": 기존 spiking Transformer는 시간 축이 하나(반복 / encoding 축 T)이고 token 축과 직교하며, 순서는 positional encoding에서 온다. 이 model은 같은 LIF 동역학을 두 시간 축에 쓴다 — 반복 축(T_h = 4, 병렬 attention)과 token 축(T = N, 순차 누적). 뒤의 것이 positional encoding을 대신한다.
  2. "History-conditioned retrieval": attention의 query가 "지금까지 본 token의 인과적 요약"(실수값 membrane)이고 key / value는 병렬 경로의 spike다. 그래서 attention이 "문맥이 묻고, 병렬 표현에서 꺼내는" 구조가 된다(CLS 비유: 느리게 통합된 쪽이 빠른 쪽의 인출을 이끈다).
  3. "Memory at near-zero cost": 순서 / 과거 정보 경로를 synaptic operation 약 0–4 % 추가로 얻는다(token당 한 step).
  4. 분업의 증거: 병렬 경로는 구조상 token 사이 과거를 담을 수 없다(state 끊은 대조의 초과분 0). Neocortex 동역학의 정확도 몫은 MIT-BIH에서 뚜렷(+0.67 %p), ETT 입력 96에서는 뚜렷하지 않다.
  약점: (i) T = N 정렬 자체는 선행 연구가 있다(예: Lv et al. ICML 2024 SeqSNN류의 time-series SNN, spiking RNN; 미확인). (ii) "complementary"를 말하려면 hippocampus만 뺀(Neocortex만 있는) 대조가 필요한데 이 workstream에는 없는 것 같다(확인 요청). (iii) 정확도 이득이 과제마다 다르다(MIT-BIH 뚜렷, ETT 입력 96 불명확, AD 없음).

## 질문
1. 사용자 문장 "현재 token은 과거 token의 영향을 크게 받아 연산됨"을 지금 증거로 논문에 쓸 수 있는 가장 강한 형태와 가장 안전한 형태로 각각 써 주세요(영어 + 한국어 뜻). 각 문장이 기대는 실험과, 그 문장이 **말하지 않는 것**을 적으세요. probe만으로 충분한 부분과 부족한 부분을 나눠 판정하세요(등급 A–D).
2. (a) 학습 전 대조를 "LIF 동역학의 자연스러운 성질을 정량화한 evidence"로 쓰는 것, 그리고 "이 성질을 활용하려고 T = N Neocortex 경로를 만들었다"는 동기 문장이 타당한가? 예상되는 reviewer 반론(예: 무작위 RNN / reservoir도 같다, 학습이 거의 안 보탠다면 왜 필요한가, BatchNorm 통계 재추정의 영향)과 그에 대한 방어, 추가로 필요한 대조(예: 같은 probe를 LIF가 아닌 leaky integrator, 또는 hippocampus 경로의 state에 거는 것)를 제안하세요.
3. 내 초안 (다) 1–4를 하나씩 판정하세요(동의 / 부분 동의 / 반대, 이유). 선행 연구와 겹치는 곳을 확인하세요: Spikformer(Zhou et al. 2023), Spike-driven Transformer(Yao et al. 2023), Lv et al. 2024(time-series SNN; SpikF / iSpikformer), spiking RNN / DH-SNN, 그리고 dual-path / CLS에서 영감을 받은 model. 확인한 것과 기억에 의존한 것을 나누세요.
4. "두 경로를 합친 것"의 **구조적 이득**을 지금 수치로 어디까지 말할 수 있는지, 그리고 그것을 논문의 분명한 contribution으로 만들려면 빠진 실험이 무엇인지(예: Neocortex만 있는 model, hippocampus에 positional encoding을 준 Neocortex 제거 model, 같은 query 인터페이스에서 spike query vs membrane query) 우선순위와 run 수로 적으세요. 저장소에 이미 있는 결과는 찾아서 쓰세요(예: positional encoding을 켠 Spikformer(DE) 결과가 있는지).
5. 최종적으로 논문 contribution 목록(3–4개 bullet, 영어 + 한국어 뜻)을 "지금 증거로 쓸 수 있는 판"과 "빠진 실험이 긍정적일 때의 판"으로 나눠 제안하세요.

## 출력 형식
- 맨 앞에 "0. 결론 먼저" 6줄 이내.
- 질문 1–5 순서로 번호 단 절. 표는 마크다운. code / 기록 위치는 `파일:행`.
- 마지막에 "확인하지 못한 것" 목록.
