# 감사 요청 A (read-only): 사용자 질문 1 / 3 / 5 — 설계 검사와 논리 검증

(공통 배경은 아래 붙인 내용과 같다.)

## 사용자 원문 (2026-12-12, 해당 항목만)
> 1. 지금 값을 절반{2, 4, 8, 16}을 pop LIF neuron의 가지들로 구성하는 것은 어때? 아니면 {2+a, 4+b, 8+c, 16+d} 등 -1<a,b,c,d<1 의 "학습가능한 epsilon 값을" 더해주는 형식인 가지 구성은 어때? - 감사 에이전트와 논의해줘.
> 3. [4. 두 문장의 근거가 되는 대표 실험]에 대한 답안을 MODI_PROJECT_LOG.md에 정리해줘. - query 경로를 "BatchNorm만"으로 고정하고 읽어 내는 값만 바꿈, reset 전 membrane / reset 후 membrane / spike를 MIT-BIH 3 seed로 비교하는 실험을 설계하고 그 설계안을 감사 에이전트에게 확인받은 뒤(기대효과, 결과 분석 방법 등 까지) 실행. - 우리가 현재 취하고 있는 "reset 전 membrane potential"이 설계상 옳고, 논리적으로 옳은지 감사 에이전트와 검증하고 근거들을 정리해줘.
> 5. 그렇다면 Neo의 역할이 PE의 역할과 겹친다는 주장은 할 수 없는거야?
>
> (마지막 문단) 실험결과와 대답이 전부 준비될때까지(감사에이전트의 감사까지 완료) 대답하지 말고 … "기대효과" 및 "가설"을 설명하고 "실험 결과"를 제시한 다음 "실험 결과에 대한 분석 내용을 감사 에이전트와 논의한 것"을 제시.

## 질문 1 — branch 시간 상수 {2, 4, 8, 16}과 학습되는 ε
내 초안:
- (1-가) 고정 절반: `rd_pop_lif_memd` + `PT=2,4,8,16`(runner에 이미 있음; `--pop_taus`, Neocortex의 모든 population neuron(embedding neuron, 층 2개 — ETTh2는 층 1개) branch에 적용, soma τ 2 그대로). Euler 한 step에 남는 비율 0.5 / 0.75 / 0.875 / 0.9375. 지금 값(4 / 8 / 16 / 32)과 비교.
- (1-나) 학습되는 ε: τ_{d,k} = τ0_k + tanh(θ_{d,k}), τ0 = (2, 4, 8, 16), θ는 unit d × branch k마다 하나([D, 4]), 0에서 시작(처음에는 (1-가)와 bit 단위로 같은 model). Neocortex population neuron 3개에 각자. soma τ는 고정. θ는 model lr, weight decay 0 (기존 learnable τ의 `tau_rho`처럼 no-decay group). 범위 (−1, 1)은 tanh로 강제. τ ∈ (1, 3)인 첫 branch는 τ → 1이면 기억 없는 branch가 된다.
- run: 각각 ETT 12 + MIT-BIH 3 = 15, 합 30. 비교: (1-가) − 지금 값, (1-나) − (1-가)(학습되는 ε의 몫), (1-나) − 지금 값(보고).
- 보고: θ의 이동(|tanh θ| 분포, ±0.9 넘는 비율, branch별 평균), Neocortex 발화율, energy.
- 사전 예상: 둘 다 뚜렷한 차이 없음(지난 짧은 τ 결과와 2026-12-01 learnable τ 결과가 둘 다 차이 없음), θ는 MIT-BIH(lr 0.01)에서 ETT(lr 5e-4 / 1e-3)보다 많이 움직임.
검토해 줄 것:
1. 두 구성의 의미(11 / 24 token에서 τ 2–16의 기억 길이, Euler 해석, ε 범위가 τ0 대비 상대적으로 얼마나 큰지: 2±1은 ±50 %, 16±1은 ±6 %)와 사용자에게 줄 의견. "절반"이 무엇을 바꾸고 무엇을 바꾸지 않는지.
2. θ를 unit마다 둘지([D, 4]), 층마다 branch 4개만 둘지(사용자 표기 {2+a, …}는 4개로 읽힐 수 있음). 어느 쪽이 사용자 의도와 실험 목적에 맞는지, 아니면 둘 다인지.
3. lr / weight decay / gradient 크기(∂(1/τ)/∂θ = −(1 − tanh²θ)/τ², τ0 16이면 1/256), Adam에서의 실제 이동, saturation 위험. 기존 learnable τ(τ = 1 + exp(ρ))가 거의 움직이지 않았다는 기록(2026-12-02 log "Q3")과의 관계.
4. 비교 설계(세 비교의 위계, 무엇이 주 질문인지)와 사전 예상의 타당성. 30 run이 이 질문에 맞는 규모인지.

## 질문 3 — readout 비교 (reset 전 / reset 후 / spike, query 경로 = BatchNorm만)
내 초안:
- 조건(MIT-BIH, 저장 protocol, seed 42 / 7 / 2026; 나머지 모두 기준과 같음, query 경로 = 마지막 Neocortex 층 soma 값 → `q_bn` → query, q_linear / query LIF 없음):
  - reset 전 membrane: 기준 model 그대로(저장 run 재사용).
  - reset 후 membrane(`--neo_readout memr`): soma가 subtractive reset을 한 뒤 값 `charge − θ·s`(`analog='analog'`의 soma). 학습 때 gradient는 `s.detach()`라 reset 전과 같은 경로(charge)로 흐른다.
  - spike(`--neo_readout spkd`): 마지막 층 soma spike(0/1) → `q_bn` → query(실수값; BN이 affine이라 query는 2값). gradient는 arctan surrogate로.
  - `q_direct` 경로(`model.py` 1046행 근처)를 셋이 공유: parameter 수와 초기값이 같다(q_linear / q_lif는 만든 뒤 지움).
  - 새 run 6개.
- 판정: reset 전 − reset 후, reset 전 − spike 각각 위 MIT-BIH 규칙(뚜렷한 차이, 채택 기준). energy는 syops.
- 보고(학습 없음): 학습된 세 model 각각에서 query의 분포(평균, 표준편차, 0 비율), Neocortex 발화율, class별 F1; 저장된 기준 model 하나에서 세 값(reset 전 / 후 / spike)을 같은 위치에서 꺼내 (a) class를 읽는 선형 probe(ridge, 학습 data fit, test score), (b) 2–4 token 전 token을 읽는 위치별 recall probe(`probe_mb.py` 방식) — 같은 model의 세 값이 담은 정보량 비교.
- 기대효과(내 가설):
  - 정보량: 같은 step에서 spike s = H(m − θ)와 reset 후 값 m − θs는 둘 다 reset 전 값 m의 결정적 함수다. 그래서 reset 전 값은 나머지 둘이 담은 정보를 모두 담는다(data processing inequality). 반대는 아니다: reset 후 값 ∈ [0, θ) 근처는 "발화 안 함, m"과 "발화, m − θ"가 겹친다; spike는 1 bit.
  - 학습 뒤 정확도: BatchNorm affine + 뒤쪽 attention이 적응하므로 차이가 작을 수 있다. 예상: reset 전 − reset 후 뚜렷한 차이 없음, reset 전 − spike 뚜렷한 차이 없음 또는 reset 전이 좋음(2026-11-29 기록: membrane readout − spike readout +0.33 %p, 다만 그때 spike는 q_linear + LIF 경로).
- 논리 검증 질문: "reset 전 membrane potential을 query로 쓰는 것이 설계상 / 논리적으로 옳은가"에 대한 근거와 반론을 독립적으로 정리해 달라. 내 근거 후보: (i) 위 정보 포함 관계, (ii) reset 전 값은 neuron이 threshold와 비교하는 값 자체(발화 결정의 근거, graded evidence), (iii) 같은 step에서 인과적으로 사용 가능(미래 정보 없음), (iv) reset 후 값은 발화한 unit의 크기 정보를 잃는다(subtractive면 θ만큼, zero reset이면 전부), (v) energy: query가 실수여도 key / value가 0/1이면 q·k는 덧셈(AC)이다. 반론 후보: 정보가 많다고 학습이 잘 되는 것은 아니다; 실수 query는 "spike-driven" 순수성을 깬다; BatchNorm 뒤에서는 크기 정보 일부가 사라진다; reset 전 값은 발화 직후 크게 튀어 분산이 크다; 하드웨어에서 reset 전 값을 읽으려면 추가 저장이 필요할 수 있다.
검토해 줄 것:
1. 설계가 "읽어 내는 값만 바꾼" 비교인지(초기값, parameter 수, gradient 경로, BN 통계, energy 계산), 빠진 통제가 있는지. reset 후 값의 gradient가 reset 전과 같은 것이 문제인지.
2. 기대효과와 결과 분석 방법(판정, 보고, 학습 없는 정보량 probe)이 질문에 맞는지. probe를 기준 model 하나에서만 하는 것의 편향(그 model은 reset 전 값으로 학습됨)과 대안.
3. 위 논리의 옳고 그름(특히 data processing inequality 적용의 정확한 조건 — 같은 step의 값끼리만 성립하는지, 다음 step 이후의 state까지 포함하면 어떻게 되는지), 논문에 쓸 수 있는 문장과 쓸 수 없는 문장.
4. ETT에도 같은 비교를 넣어야 하는지(사용자는 MIT-BIH 3 seed만 요청).

## 질문 5 — "Neocortex의 역할이 positional encoding과 겹친다"는 주장
지난 답에서 나는 "위치 신호의 몫은 작다"고 했다. 사용자는 그렇다면 겹친다는 주장을 할 수 없느냐고 묻는다. 지금 근거:
- query의 위치 해독(token 번호를 선형으로 맞히는 정확도): MIT-BIH 기준 model 0.727 / 기억 끔 0.323 / 현재 token만 0.283 / 우연 0.091; ETT 0.119 / 0.044 / 0.044 / 0.042. 즉 Neocortex 출력에는 위치 정보가 있다(MIT-BIH에서 크게).
- test 때 기억을 끈 뒤 위치별 평균 profile을 되돌리면 MIT-BIH 하락의 절반이 돌아오지만, 그 대부분(76 %)은 위치와 무관한 평균 수준이고 위치에 따라 바뀌는 부분은 하락의 12 %만 되돌린다(사후). ETT에서는 profile이 돕지 않는다.
- 2026-11-28 기록: 구 설정(SpkMixer 계열)에서 MIT-BIH Spikformer(DE)의 relative position bias를 끄면 −0.67 %p.
- 2026-12-11 Codex 감사: "positional encoding을 대신한다"는 같은 설정의 positional encoding 켠 비교가 있어야 한다.
내 초안 실험(2 × 2, 학습):
- Neocortex 동역학 {있음 = 기준 model, 없음 = Neocortex 층을 뺀 model(query = embedding 입력 전류 → BatchNorm)} × hippocampus attention의 learned relative position bias {끔(저장 run), 켬(`PE=1`, `--ssa_pe` 1)}. 새 run: 기준 + bias, 층 뺀 model + bias; 각각 MIT-BIH 3 + ETT 12 = 15, 합 30.
- 읽기(사전 등록 후보): (가) bias의 이득이 Neocortex가 있을 때 더 작은가(상호작용 = (층 뺀 model + bias − 층 뺀 model) − (기준 + bias − 기준); MIT-BIH ≥ +0.5 %p & 2 / 3, ETT 로그비 ≥ 1 % & 8 / 12면 "겹침(중복) 보임"); (나) Neocortex만 있는 model(bias 없음)이 bias만 있는 model(층 뺀 model + bias)보다 나쁘지 않은가("대체" 판정); (다) bias를 켠 뒤에도 Neocortex 이득(기준 + bias − 층 뺀 model + bias)이 남는가.
- 사전 예상: MIT-BIH에서 겹침이 일부 보임(bias가 층 뺀 model을 더 돕는다), ETT에서는 둘 다 작음.
검토해 줄 것:
1. "겹친다"를 주장하려면 무엇이 필요한가(위치 정보를 담는다 vs 같은 일을 한다 vs 서로 대체된다). 지금 근거만으로 쓸 수 있는 문장과 없는 문장.
2. 2 × 2 설계의 타당성, 대조의 선택(Neocortex 층을 뺀 model vs Spikformer(DE)), relative bias가 이 model에서 하는 일(query는 Neocortex token i, key는 hippocampus token j인 cross-attention의 bias), 판정 규칙, 3 seed의 한계.
3. 결과별 해석표(각 결과 조합에서 쓸 수 있는 주장).

## 답의 형식
항목마다: (1) 판정(설계 승인 / 수정 필요 / 다시 설계), (2) 고쳐야 할 점(구체적으로, 우선순위 P1 / P2 / P3), (3) 기대효과와 그 근거, (4) 결과 분석 방법, (5) 논문에 쓸 수 있는 문장 / 쓸 수 없는 문장. code를 읽고 확인한 사실과 추론을 구분해 표시.
