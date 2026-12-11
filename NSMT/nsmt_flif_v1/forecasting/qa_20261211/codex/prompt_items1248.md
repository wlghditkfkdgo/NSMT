# 감사 요청 (read-only): 사용자 질문 1 · 2 · 4 · 8에 대한 내 답안 초안 검증

너는 이 저장소의 감사 에이전트다. **읽기만 한다.** 파일을 만들거나 고치지 않는다. `NSMT/docs/ASSESMENT.md`에 아무것도 덧붙이지 않는다. 결과는 마지막 답(markdown, 한국어 문장 + 영어 paper 용어)으로만 낸다. 답에 F/M/U/D, N38 같은 기록 속 약어를 쓰지 말고 풀어 쓴다("기준 model", "기억 없는 대조", "Neocortex 층만 뺀 model", "Spikformer(DE)" 등).

## 배경
- branch `exp/nsmt-flif-neo`, HEAD 2c151cfa2. code는 `NSMT/nsmt_flif_v1/classification/` (model.py, layers.py, neurons.py, train.py, train_forecast.py, forecast_wrap.py).
- 기록: `docs/MODI_PROJECT_LOG.md` (append-only, 12-10 ~ 12-11 항목이 최신). 논문 초안: `NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md` v0.3.16.
- 기준 model = "pop LIF (나)" (`rd_pop_lif_memd`): hippocampus(spiking attention, T_h = 4 반복, hippo block 1개) + Neocortex(token 축 T = N, membrane shortcut `--neo_res ms`, 마지막 층 soma의 reset 전 membrane이 `q_bn`만 거쳐 attention query, `--neo_readout memd`).
- Neocortex neuron = `PopulationFLIF` (alpha 1, method pred): branch 4개 τ (4, 8, 16, 32) token, reset 없음, Euler u_{t+1} = u_t + (I_t − u_t)/τ; soma τ_s = 2, subtractive reset. 모든 neuron state는 window마다 0에서 시작.
- MIT-BIH: patch 32 / stride 16 → token 11개, 187 sample window. ETT: 입력 96, patch 8 / stride 4 → token 24개, flat head.

## 검증할 내 답안 초안

### 질문 1. "Membrane Shortcut에서 첫 embedding layer의 membrane potential도 연결되어 있는거야?"
내 답: **아니다.** 줄기 u는 embedding neuron의 **입력 전류** u0 = BN(W_emb p_t)에서 시작한다(`Embedding.forward(return_pre=True)`의 `pre`, neuron 앞). Mem.0: u ← u0 + BN0(W0 s_emb), s_emb = embedding pop-LIF의 spike; Mem.0 neuron은 u를 입력으로 받는다. Mem.1: u ← u + BN1(W1 s_0); query = Mem.1 soma의 reset 전 membrane. embedding neuron의 membrane(branch, soma)은 줄기에 더해지지 않는다. 전달되는 것은 그 neuron의 입력 전류와 출력 spike뿐이다. Mem.0의 membrane도 마찬가지로 직접 전달되지 않는다(줄기는 전류의 합이고, 각 neuron은 그 줄기를 자기 안에서 적분한다). Spike-driven Transformer의 membrane shortcut도 spike neuron의 입력(BN 출력)을 잇는다는 점에서 같은 개념이다.
- 확인 요청: model.py `neo_forward`, `TemporalBlock.forward`, `NeoLayer.forward_ms`, layers/model의 `Embedding.forward`로 정확한지. "embedding neuron의 membrane"이라는 말이 branch 상태 / soma 상태 중 무엇을 가리킬 수 있는지도 짚어 달라.

### 질문 2. "token이 11개 정도라면 Population LIF neuron에서 굳이 시간 상수가 그렇게 긴 것이 필요해? {0.5, 1, 2, 4}로 구성하는 것은?"
내 답:
1. 우리 이산화(Euler, decay factor 1 − 1/τ)에서 τ = 0.5는 decay −1(부호가 매 step 뒤집힘, 누설 적분기가 아님), τ = 1은 decay 0(기억 없음, branch = 현재 입력). code도 τ > 1을 요구(learnable τ, Soma). 그래서 글자 그대로는 못 쓴다.
2. 연속시간 τ로 보고 정확한 지수 감쇠 e^{−1/τ}를 쓰면 의미가 있다. 같은 per-step 감쇠를 주는 Euler τ는 τ_eff = 1/(1 − e^{−1/τ}) ≈ {1.1565, 1.5820, 2.5415, 4.5208}. 한 step 뒤 남는 비율 0.135 / 0.368 / 0.607 / 0.779.
3. 긴 τ가 필요한가: 0 시작에서 n token 뒤 충전 비율 1 − (1 − 1/τ)^n (τ 8/16/32, n = 11에서 77 / 51 / 30 %). 느린 branch는 window 안에서 다 차지 못해 "몇 번째 token인가"의 시계 역할을 겸한다. probe(학습 없는 선형 probe)는 MIT-BIH에서 10 token 전까지 읽힌다. 다만 기억 없이 다시 학습한 대조와의 macro-F1 차이는 +0.35 %p(뚜렷하지 않음)이고, Neocortex 층만 뺀 model보다 +0.67 %p(3/3, 뚜렷)다.
4. 제안: 짧은 τ 집합(위 2의 τ_eff)을 MIT-BIH 3 seed + ETT 4 dataset × H720 × 3 seed로 실제로 학습해 본다. 사전 예상: 두 과제 모두 뚜렷한 차이 없음, MIT-BIH에서 약간 하락 가능.
- 확인 요청: 수식, 수치, code의 τ > 1 요구가 맞는지; τ_eff 변환이 사용자의 의도({0.5, 1, 2, 4}를 짧은 기억으로)에 맞는 최선의 해석인지, 다른 합리적 해석(예: 같은 비율로 축소한 {1.5, 2, 3, 5}, 또는 exact-exponential 이산화를 code에 새로 넣기)이 있는지; 이 비교를 학습 실험으로 하는 것이 맞는지.

### 질문 4. 아래 두 문장의 충분한 근거가 되기 위한 "대표적이고 가장 중요한 실험"을 논의해 달라.
- S1: "A substantial fraction of the measured excess linear recall is already present before weight training, indicating an architectural temporal inductive bias that training further strengthens."
- S2: "We align neuronal updates with the token sequence to expose the pathway's intrinsic temporal state to attention through a pre-reset membrane query."

지금 있는 증거(기록에서 확인해 달라):
- ETT 입력 96 probe (a)(학습 안 한 weight, 12 run): 학습 전에도 과거가 읽히고 학습이 +0.04–0.07 R²를 더함. MIT-BIH probe (c)(3 seed, 12-11 19:59 항목): 2 / 3 / 4 token 전 R² — 현재 token만 0.395 / 0.234 / 0.150, 기준 model 0.797 / 0.777 / 0.771, 학습 안 한 model 0.717 / 0.700 / 0.683, 학습 안 한 model + 기억 끔은 현재 token 수준. test 때 기억 끄기 −41.34 %p.
- 순서를 섞은 Neocortex로 학습한 대조(`flif-v1-mitbih-ctl`의 `rd_pop_lif_memd_nshuf`), 기억 없는 대조(`_nml`), Neocortex 층만 뺀 model(`flif-v1-mitbih-nqu`), Neocortex 제거 model(`flif-v1-mitbih-r1`의 `spkall_lif`), spike / membrane / reset 전 membrane readout 비교(`flif-v1-mitbih-rd`의 `rd_pop_lif_{spk,mem,memd}`).

내 초안:
- S1에 가장 중요한 것: (i) 학습 안 한 model의 초과 회상 / 학습된 model의 초과 회상 비율을 seed별로 보고(MIT-BIH ≈ 80 %), (ii) "architectural"을 받치려면 **같은 위치의 표현을 Neocortex가 없는 model(Spikformer(DE))에서도 학습 전 / 후로 probe**해서 token 사이 섞기(attention) 자체도 과거를 담는지 대조, (iii) 학습 안 한 model + 기억 끔(이미 있음)으로 그 몫이 token 축 state 전달에서 온다는 것을 보임. (iv) 단일 LIF / reset 없는 leaky integrator / branch 수를 바꾼 학습 안 한 neuron으로 "어떤 구조 성분이 bias를 만드나".
- S2에 가장 중요한 것: (i) 순서를 섞은 Neocortex 대조("align with the token sequence"의 근거), (ii) Neocortex 층만 뺀 model 대조("intrinsic temporal state"가 입력 전류만 쓰는 것보다 나은가), (iii) reset 전 membrane query 대 spike query 대 reset 뒤 membrane query("pre-reset membrane query"의 근거), (iv) test 때 기억 끄기("expose ... to attention": attention이 그 state를 실제로 씀).
- S2는 설계 서술 문장이라 "근거"는 설계 선택 각각이 성능이나 의존도로 정당화되는지다. 지금 결과에서 어느 것이 이미 있고 어느 것이 없는지 표로 정리해 달라.

요청: (1) 내 초안의 실험 목록이 맞는지, 빠진 결정적 대조가 있는지, (2) 문장별로 **가장 중요한 실험 하나**와 그 다음 둘, (3) 이미 있는 결과로 문장을 지금 그대로 쓸 수 있는지, 고쳐야 한다면 고친 문장, (4) 필요한 새 실험이 있다면 최소 설계(run 수, 비교, 판정 규칙). 수치는 반드시 repo의 결과 파일에서 확인하고 경로를 적어라.

### 질문 8. "입력 336, 720에서는 학습 설정을 바꿔서 실험해봐야 한다는 것이야? 그런데 ablation은 한 변수의 효과를 보려면 다른 변수를 모두 고정해야 한다. 어떻게 하면 '입력 길이가 길어질수록 Neocortex는 더 기여한다'를 증명할 수 있을까?"
배경: 입력 336에서 validation 최저점이 첫 epoch 근처(기준 model 12 run 중 10이 epoch 0)라 checkpoint 선택이 test를 가려내지 못한다(기록 12-11 19:12 항목 8번, results `flif-v1-ett-*abl*`, `flif-v1-ett-nqu336*` 등). 입력 720에서는 이득 없음(+0.09 %).

내 초안:
1. 주장은 "Neocortex 효과 Δ(L) = loss(Neocortex 제거, L) − loss(기준, L)가 L에 따라 커진다"는 **상호작용(interaction)**이다. ablation의 "다른 변수 고정"은 같은 L 안에서 두 arm이 Neocortex 하나만 다르면 지켜진다. L은 조절 변수(moderator)라서 L마다 바뀌는 것(head 크기 = token 수 × D × H 등)은 두 arm에 똑같이 바뀌면 된다.
2. 학습 설정을 L마다 바꾸는 것 자체는 ablation 위반이 아니다. 단 (a) 바꾸는 규칙이 사전에 고정되고 (b) 두 arm에 같은 규칙이 적용되어야 한다. 두 가지 길: (가) 모든 L, 두 arm에 같은 고정 학습량(early stopping 없이 고정 epoch / step, 마지막 checkpoint 또는 같은 step의 test)으로 checkpoint 선택 문제를 없앤다; (나) L마다 같은 예산의 tuning(lr, head wd)을 두 arm에 각각 validation으로 한 뒤 비교(equal-budget tuning).
3. 정보 대조: 입력 336에서 오래된 240 점을 가린(mask) 입력 대 전체 입력. 구조·token 수·head가 같고 정보만 다르다. Δ(전체) − Δ(가림)이 양수면 "Neocortex가 늘어난 과거를 쓴다".
4. 길이별 기울기 검정: L ∈ {96, 192, 336, 720}, seed ≥ 3, Δ(L)의 기울기를 사전 등록.
5. flat head 문제: flat head는 모든 token을 직접 보므로 L이 길어질수록 head가 과거를 직접 읽어 Neocortex 기억의 필요가 줄어드는 교란이 있다. 기억이 몸통을 거쳐야 하는 head(token 평균 head 등)에서도 같이 볼 것.
6. 합성 과제(기억 길이를 아는 지연 회상)에서 lag를 키우며 Δ를 재는 것이 가장 깨끗한 증명.
- 요청: 이 설계 논리가 맞는지(특히 "L마다 학습 설정을 바꾸는 것은 위반이 아니다"는 주장), 가장 설득력 있는 최소 설계 하나를 run 수와 판정 규칙까지 제안하라. 이번에는 **설계만** 하고 실행하지 않는다.

## 출력 형식
질문별로: (A) 내 초안에서 틀린 곳 / 과장된 곳 (근거 파일·줄), (B) 맞는 곳, (C) 네 독립 판정과 제안. 끝에 "사용자에게 그대로 전해도 되는 핵심 문장" 3–5개.
