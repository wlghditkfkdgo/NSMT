# contribution 논의 5차 (Y) — Introduction 흐름에 맞춘 contribution과 novelty 위치, 그리고 SpikF temporal synchronization만 가져오기

당신은 이 연구의 감사 에이전트입니다. **읽기 전용**으로 일합니다. 파일을 만들거나 고치지 말고, `NSMT/docs/ASSESMENT.md`에 덧붙이지 마십시오(append 금지). 학습과 checkpoint 추론은 하지 않습니다.
- 답은 한국어로 쓰고, 논문 용어와 주장 문장은 영어로 씁니다. 내부 약어는 처음 나올 때 풀어 주십시오.
- **내 제안에 동의하지 않는 곳을 먼저** 적어 주십시오.
- 선행 연구는 web search로 원문(arXiv / PMLR / OpenReview / 공식 GitHub)을 확인하고 URL을 붙여 주십시오. 확인하지 못한 것은 "확인 못 함"이라고 쓰십시오.

## 사용자 요청 (2026-12-16, 원문 그대로)
> 1. SpikF의 Temporal synchronization mechanism만 취하는 것은 어떻게 생각해?
> 2. Introduction을 아래와 같은 흐름으로 작성할거야.
>
> 시계열의 본질은 시간적 의존성이다.
> ↓
> SNN은 본질적으로 시간적 동역학을 가진다.
> ↓
> 그렇다면 데이터의 시간과 뉴런의 시간을 정렬하면?
> ↓
> Token-wise neuronal state update
> ↓
> 그런데 과거를 얼마나 오래 기억해야 하는가?
> ↓
> Multi-timescale Population LIF
> ↓
> 그렇게 형성된 기억을 어떻게 활용할 것인가?
> ↓
> Membrane-guided Spiking Attention
> ↓
> NSMT
>
> 이런 흐름으로 주장을 전개하려고 할 때, 매력적인 contribution은 무엇인지, 그리고 novelty를 어디에서 강조할 수 있을지 다시 한번 감사 에이전트와 논의해줘.
>
> 내가 가장 강조하고 싶은 (논문을 관통하는) 큰 줄기는
> - Neuron의 시간 별 상태 업데이트에 맞추어 token 입력하여 시간처리능력 적극 활용 -> 시계열의 시간 정보 학습(순서, 축적 등등 다양한 측면에서) -> 이를 population LIF neuron(Spike-DE 영감) 을 활용해서 다양한 해상도로 하나의 patch를 학습할 수 있도록
>
> 넓은 범위에서의 contribution은 계속해서 위의 것으로 주장할 예정이야. 실제 논문에 실릴 세부 contribution 주장에 대한 문장의 디테일은 실험 결과에 따라 달라질 수 있겠지.

- 사용자는 **넓은 범위의 주장(큰 줄기)은 위로 정했습니다.** 이 틀 자체를 바꾸라고 권하지 말고, 이 틀 안에서 (i) 어디에 novelty를 세울지, (ii) 세부 문장을 지금 근거로 어디까지 쓸 수 있는지, (iii) 어떤 실험이 가장 싸게 약한 고리를 메우는지를 답해 주십시오. 틀 안에서 위험한 곳(리뷰어가 공격할 곳)은 분명히 말해 주십시오.
- 이전 조건은 그대로입니다: 실험 protocol(반증 절차 등)을 contribution으로 삼지 않음; top-tier journal 리뷰어의 흥미; 근거가 조금 약하거나 표현을 조금 키우는 것은 허용하되 근거와 모순되는 문장은 쓰지 않음.

## 자료
- 저장소(읽기 전용): `/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning`. 이 실험 branch의 최신 commit은 `1561e94f5`(tag `exp/nsmt-flif-neo-20261216-qa17`)입니다. 작업 트리는 다른 branch일 수 있으니 `git show 1561e94f5:<path>`로 읽으십시오.
  - 실험 기록: `docs/MODI_PROJECT_LOG.md`(2026-09 ~ 12-16 03:45). 
  - 주장 · 수치 등록부: `NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md` v0.3.30(T0, C1–C7, X1–X5, N01–N60, E1–E19).
- 같은 내용의 사본과 추가 자료: `/home/yschoi/codex_audit_qa16_20261215/Y/files/`
  - `PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md` (v0.3.30 사본), `log_qa17_results_entry.md` (qa17 결과 항목, 마지막 항목)
  - 이전 contribution 논의와 감사: `out_story_S.md`(세 축 4차), `out_design_T.md`(P32 / S32 논의), `out_results_V.md`(qa16 결과 감사), `out_plan_W.md`(qa17 계획 감사), `out_results_X.md`(qa17 결과 감사, 문장 후보와 쓰면 안 되는 문장)
  - 선행 연구: `lit_novelty_check.md`(12-15 novelty 점검), `report_poplif_math.md`와 `notes_multi_timescale_prior_art.md`(population LIF의 수학적 검증 — 분수 차수 kernel의 sum-of-exponentials 근사 — 과 multi-timescale 선행 연구)
  - SpikF: `spikf_paper.txt`(ICML 2025 원문 text; 3.5절 MLP decoder와 temporal synchronization은 약 255–330행, ablation은 약 440–475행과 부록 Table 8 약 1145–1200행), 공식 code 발췌 `spikf_official_decoder_SpikF.py.txt`(release 041e398, `models/SpikF.py`의 Model.forward), `spikf_official_exp_ETT_train_eval.py.txt`(`exp/exp_ETT.py`의 학습 · 평가 loop: 학습 때 `true.repeat(T, ...)`, 평가 때 `pred.mean(dim=0)`)
  - 우리 code 발췌: `our_forecast_wrap.py.txt`(ETT Forecaster: hippocampus step 출력 [T_h, B', N, D]를 `.mean(0)`한 뒤 flatten → (학습 때만 dropout 0.1) → 선형 flat head; 학습 loss는 `nn.L1Loss`), `our_model_head_pool.py.txt`(분류: `self.head(self._pool(x_hippo)).mean(0)` — step마다 선형 head를 적용한 logit의 평균에 CE)

## 지금 상태 (내 요약 — 원문으로 확인해 주십시오)
- 기준 model(PAPER_DRAFT 2.1): Neocortex는 token t = neuron time step t(T = N)로 도는 population LIF(reset 없는 LIF branch 4개, τ 4 / 8 / 16 / 32 token, + reset 있는 soma τ 2, 섞는 weight 학습)와 membrane shortcut. 마지막 Neocortex 층 soma의 reset 전 membrane을 BatchNorm만 거쳐 hippocampus(spiking attention, T_h = 4 반복, IAND residual)의 cross-attention query로 직접 씀. positional encoding 없음(relative position bias는 실험 변수).
- 근거 요약 (PAPER_DRAFT 3절과 log; 수치는 원문으로 확인):
  - 담음 · 씀: 학습 전 고정된 neuron state에서 linear probe가 과거 token을 복원; 학습된 model에서 개입(intervention)으로 과거 입력 → 뒤의 membrane query → 예측 경로를 보임.
  - 정확도 이득: MIT-BIH 11 token 5 seed에서 bias 끔이면 Neocortex 제거 · token별 4회 반복 대조 · Spikformer(DE) 대비 뚜렷한 이득(+0.5 %p대), 기억 없음 대조 대비는 채택 기준만; **relative position bias를 켜면 다섯 gap이 모두 보이지 않음.** direct query vs late additive fusion은 두 bias 설정 모두 no clear difference. 기억 없음 + 학습 위치 table(P)이 관측 평균으로 F보다 높음.
  - **E18 (12-16):** ETTh2 H96 bounded attention에서 Neocortex가 attention 창 밖 prefix를 state로 들고 오는 F가 경계 reset FR보다 +2.19 %(0 / 3) worse, P보다 +2.01 % worse → history utility 실패, 등록 규칙상 다음 단계 (라) = 주장 문장 다시 잡기.
  - C4 multi-timescale population neuron: DH-SNN과 no clear difference, learnable τ 이득 없음, branch τ를 절반으로 / 0.5–4로 줄여도 no clear difference → "긴 τ가 필요하다"도 "다중 τ가 필요하다"도 아직 지지 안 됨(단 구 설정 patch 32 근거가 섞여 있음).
  - 효율: ETT에서 SpikF 대비 낮은 추정 synaptic energy, 그러나 같은 틀 Spikformer(DE)와 energy가 같음. 4회 반복 대조 대비 −19.95 % energy(MIT-BIH, bias 끔 +0.549 %p) — 단 그 대조도 query를 공유하므로 절감은 "token 사이 state 전달 + token당 1 step" 대 "token별 독립 4 step"의 차이로만 귀속 가능(Codex X).
  - P32 / S32(qa17): pop LIF (나) ETT 효율 기준 충족이지만 H96 6 / 6 쌍 악화; Spikformer(DE)도 같은 energy 절감 → tokenization 효율이지 Neocortex 고유 이점 아님. MIT-BIH validation 단계 6 token이 bias 끔에서 11 token보다 better(+0.62 %p), F − D(6 token, bias 켬) no clear difference.

## 질문 1 — SpikF temporal synchronization만 가져오기
내 1차 판단(반박해 주십시오):
- SpikF의 temporal synchronization = target을 spike step 수 T_s만큼 반복(upsample)해 step마다 같은 decoder 출력과 loss(L1)를 계산하고 평균; 추론은 step 출력 평균. 논문 ablation에서 제거 시 평균 차이는 작음(논문 서술 "0.5 %"; Table 8의 ETTh1 평균 0.440 vs 0.444).
- 우리 model에 옮기면: 대상은 data 시간이 아닌 **hippocampus의 T_h = 4 반복 step**뿐이다(Neocortex의 token step은 이미 data 시간). 우리 head는 선형이라 dropout이 없는 평가에서는 "step 평균 후 head"와 "head 후 step 평균"이 같다. 그래서 실질 변화는 **학습 loss만**: L1에서 mean_t |ŷ_t − y| ≥ |mean_t ŷ_t − y|(Jensen), MSE라면 mean_t‖ŷ_t − y‖² = ‖ȳ − y‖² + mean_t‖ŷ_t − ȳ‖², 즉 step 사이 예측 불일치에 대한 벌점을 더하는 것과 같다. 분류(CE)에서는 step마다 CE를 평균하는 것이라 logit 평균의 CE와 다르다.
- parameter와 추론 energy는 그대로(선형 head). 학습 중 per-step head 적용 비용만 늘어난다. 다만 앞쪽 step도 혼자 예측하도록 밀면 hippocampus 발화율이 바뀌어 syops가 바뀔 수 있다(추측).
- 이야기와의 관계: Introduction 흐름(데이터 시간 = 뉴런 시간)과 직접 관련이 없는 **학습 recipe**이고 SpikF의 것이라 novelty가 되지 않는다. 넣는다면 모든 대조 arm(F, Spikformer(DE), 기억 없음, Neocortex 제거, 반복 대조, P, L …)에 같은 loss를 적용해야 저장된 gap과 비교가 가능하므로, 저장 비교를 모두 다시 돌려야 한다. 예상 효과(≈0.5–0.9 %)는 우리 판정 문턱(ETT R ≤ −1 %, MIT-BIH ±0.5 %p) 아래일 가능성이 크다.
- 그래서 내 권고: 지금 우선순위로 넣지 않음. 넣는다면 "모든 arm에 같은 loss" 조건으로 따로 사전 등록하는 recipe ablation 하나(ETT 4칸 × 3 seed, MIT-BIH 3 seed)로.
질문:
- (1a) SpikF 원문과 공식 code로 위 요약(무엇이 synchronization인지, target 반복, 평가 평균, BN이 T × B에 걸리는 것 등)이 맞는지.
- (1b) 우리 model에서의 동등성 / 차이 분석이 맞는지(우리 code 발췌로 확인). 특히 ETT head 입력 dropout, IAND, 분류 head 경로에서 내가 놓친 차이.
- (1c) 이것이 사용자의 이야기(데이터 시간과 뉴런 시간의 정렬)에 보탬이 되는 해석이 있는지. 예: "hippocampus 반복 step은 data 시간이 아니므로 step마다 같은 target을 요구해 시간 정렬을 Neocortex 쪽에만 두는 설계를 분명히 한다" 같은 서술이 설득력이 있는지, 아니면 억지인지.
- (1d) 권고: 넣을지, 넣는다면 어떤 형태 · 어떤 대조와 판정으로.

## 질문 2 — Introduction 흐름에서의 contribution과 novelty 위치
- (2a) **흐름의 각 단계별 선행 연구와 novelty 강도.** 특히 확인해 주십시오:
  - "데이터 시간과 뉴런 시간 정렬 / token-wise neuronal state update": SeqSNN(Lv et al., ICML 2024)의 temporal alignment, recurrent SNN 문헌의 입력 1 step = spiking step 1(NSA 등, `lit_novelty_check.md` 참조), TS-LIF, SpikF(patch 반복 T), Spikformer 계열의 static 반복 T, CPG-PE, iSpikformer 등. 우리 것이 "spiking Transformer 안에서, patch token 축에 neuronal time을 맞추고 attention은 반복 step으로 둔 dual-path"라는 조합에서만 새로운지, 아니면 더 좁은지/넓은지.
  - "multi-timescale population LIF (Spike-DE 영감)": spikeDE(Ge et al., ICLR 2026; 분수 차수 f-LIF)의 power-law 기억을 τ 4 / 8 / 16 / 32 branch의 지수 합으로 근사한다는 해석(`report_poplif_math.md`)이 맞는지, DH-SNN · TC-LIF · multi-compartment · PLIF · adaptive LIF · SRM 계열과 비교해 novelty가 어디에 있는지. 사용자가 말한 "다양한 해상도로 하나의 patch를 학습"을 이 neuron에 대해 정확히 어떻게 써야 맞는지(예: 같은 token 입력을 여러 시간 상수로 적분해 한 token의 표현이 여러 history horizon을 동시에 담는다 — "multi-resolution in history horizon", 다중 patch 크기와는 다름). 이것이 multi-scale patching(Pathformer, MTST 등)과 혼동되지 않게 쓰는 방법.
  - "membrane-guided spiking attention": 막전위를 attention에 쓰는 선행(예: membrane potential 기반 attention / spiking attention 변형들, `lit_novelty_check.md`)과 비교해 "reset 전 soma membrane을 BN만 거쳐 query로 직접 씀"의 novelty 강도. direct 대 late fusion이 두 과제에서 no clear difference인 것을 어떻게 처리할지.
- (2b) **가장 매력적이면서 방어 가능한 novelty 위치 하나를 고르고**, 그것을 중심으로 contribution 3개(사용자 흐름의 세 단계와 대응)를 영어 문장으로 제안해 주십시오. 문장마다 (i) 지금 근거로 쓸 수 있는 형태, (ii) 실험 X가 성공하면 쓸 수 있는 강한 형태, (iii) 쓰면 안 되는 형태를 함께. 근거는 PAPER_DRAFT의 N 번호로.
- (2c) **흐름의 약한 고리**: 내 판단으로는 (가) "시간 정보 학습(순서, 축적)"의 정확도 이득이 bias를 켜면 보이지 않고 E18에서도 실패, (나) "multi-timescale"의 필요성이 아직 보이지 않음(C4), (다) "membrane-guided"가 late fusion보다 낫지 않음. 각 고리를 Introduction에서 어떻게 정직하게 세우면서도 매력을 유지할지(예: "positional encoding 없이 동역학이 순서 · 축적을 담는다"를 bias 설정과 함께 어떻게 쓸지; "accuracy" 대신 "mechanism + efficiency"로 무게를 옮기는 것의 장단).
- (2d) **가장 싸게 약한 고리를 메울 실험** 1–3개(각각 run 수, 판정 규칙의 골자, 실패 시 문장). 특히 multi-timescale 고리(예: 단일 τ population vs 다중 τ, τ 범위 vs token 길이, branch별 기여 · probe의 history horizon 분포)를 지금 기준 model 설정에서 어떻게 보일 수 있는지. 실험 protocol 자체를 contribution으로 삼지 않습니다.
- (2e) 리뷰어가 가장 먼저 물을 질문 5개와 각각에 대한 지금의 답(근거가 없으면 없다고).
- (2f) T0 문장(v1)과 C1 v1의 문제(Codex X: "linear cost" 모순, "without positional encoding"은 bias 끔에만 맞음)를 고친 **T0 v2 후보** 하나(영어 2–3문장).

## 출력 형식
1. 동의하지 않는 곳 (먼저)
2. 질문 1 답 (1a–1d)
3. 질문 2 답 (2a 표: 단계 | 가장 가까운 선행 연구(URL) | 우리와의 차이 | novelty 강도 상 / 중 / 하 | 근거 N 번호)
4. 2b–2f
5. 확인하지 못한 것 목록
