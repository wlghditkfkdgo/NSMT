# contribution 정리 6차 (AA) — SNN · 시계열 학계에 대한 기여부터, Introduction 흐름에 맞춘 contribution 3개, 그리고 그 contribution이 가장 필요한 dataset · task의 조건

당신은 이 연구의 감사 에이전트입니다. **읽기 전용**으로 일합니다.
- 파일을 만들거나 고치지 마십시오. `NSMT/docs/ASSESMENT.md`에 덧붙이지 마십시오(append 금지).
- 학습, checkpoint 추론, data 내려받기는 하지 않습니다.
- 답은 한국어로 쓰십시오. 논문 용어와 주장 문장은 영어로 씁니다. 내부 약어는 처음 나올 때 풀어 주십시오.
- **내 요약이나 제안에 동의하지 않는 곳을 먼저** 적어 주십시오.
- 선행 연구는 web search로 원문(arXiv / PMLR / OpenReview / 학회 proceedings / 공식 GitHub)을 확인하고 URL을 붙여 주십시오. 확인하지 못한 것은 "확인 못 함"이라고 쓰십시오. 기억으로 채우지 마십시오.

## 사용자 요청 (2026-12-16 오후, 원문 그대로)
> 1. novelty 때문이 아니라, 예측 task에서의 성능을 올리기 위해서 SpikF temporal synchoronization만 취해보려고 했던 거야.
> 2. 좋아. 내가 제시한 Introduction 흐름을 바탕으로, 이에 따른 contribution을 다시 한 번 '감사 에이전트'와 정리해줘.
> - contribution은 분명한 novelty를 갖고 있어야 하며, 에디터/리뷰어가 읽고 '논리적으로 허점 없이 납득이 가능하도록' "매우 매력적인 주장"을 해야 해.
> - SNN, 그리고 시계열 도메인의 학술계에 우리 연구가 "어떤 새로운 기여를 할 수 있을지"를 고민하고 정리하는 것을 먼저 시작으로 해서 contribution을 정리하면 좋아.
> - 그리고 정리한 contribution을 가장 필요로 하는 dataset과 task가 무엇인지 학술DB를 전수 탐색을 해줘. 그리고감사 에이전트의 검수를 받도록 해.
> 3. [patch 32 + slide 8] 혹은 [patch 32 + slide 1] 과 같이 patch size는 늘리되, patch overlap을 축소하고 token 개수를 늘리는 실험을 지시했어야 했는데, 내가 잘못 지시했어. 다시 실험을 해야 할 것 같아.

같은 날 오전 메시지에서 사용자가 정한 Introduction 흐름과 큰 줄기(원문):
> 시계열의 본질은 시간적 의존성이다 → SNN은 본질적으로 시간적 동역학을 가진다 → 그렇다면 데이터의 시간과 뉴런의 시간을 정렬하면? → Token-wise neuronal state update → 그런데 과거를 얼마나 오래 기억해야 하는가? → Multi-timescale Population LIF → 그렇게 형성된 기억을 어떻게 활용할 것인가? → Membrane-guided Spiking Attention → NSMT
>
> 내가 가장 강조하고 싶은 (논문을 관통하는) 큰 줄기는
> - Neuron의 시간 별 상태 업데이트에 맞추어 token 입력하여 시간처리능력 적극 활용 -> 시계열의 시간 정보 학습(순서, 축적 등등 다양한 측면에서) -> 이를 population LIF neuron(Spike-DE 영감) 을 활용해서 다양한 해상도로 하나의 patch를 학습할 수 있도록
>
> 넓은 범위에서의 contribution은 계속해서 위의 것으로 주장할 예정이야. 실제 논문에 실릴 세부 contribution 주장에 대한 문장의 디테일은 실험 결과에 따라 달라질 수 있겠지.

**이번 감사(AA)의 범위는 요청 2번의 앞 두 단계입니다.**
1. 학계에 대한 기여 정리.
2. contribution 정리. 그 결과로 **dataset · task 전수 탐색에 쓸 조건(요구 profile)**을 정합니다.

전수 탐색 자체는 이 감사 뒤에 별도의 조사 agent들이 하고, 그 보고서는 다음 감사(AB)가 검수합니다. 그러니 탐색 조건은 조사 agent가 그대로 쓸 수 있을 만큼 구체적으로 써 주십시오. 1번과 3번은 다음 실험(qa18)으로 따로 사전 등록하며, 여기서는 contribution과의 관계만 묻습니다(질문 5).

### 지켜야 할 틀 (사용자 결정)
- 큰 줄기와 Introduction 흐름은 사용자가 정했습니다. 이 틀을 바꾸라고 권하지 마십시오. 틀 안에서 novelty를 어디에 세우고, 어떤 문장으로, 어떤 근거로 쓸지를 답해 주십시오.
- 실험 protocol(반증 절차, 사전 등록 등)은 contribution으로 삼지 않습니다.
- 독자는 top-tier journal과 학회의 에디터와 리뷰어입니다.
- 근거가 조금 약하거나 표현을 조금 키우는 것은 허용합니다. **근거와 모순되는 문장은 쓰지 않습니다.**
- "매우 매력적"과 "허점 없음"이 부딪히는 곳이 있으면, 어디서 부딪히는지와 그 둘을 함께 만족시킬 수 있는 문장 · 실험을 분명히 말해 주십시오. 부딪힘을 숨기지 마십시오.

## 자료
- **저장소** (읽기 전용): `/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning`
  - 이 실험 branch의 최신 commit은 `9565bfd18`입니다. 작업 트리는 다른 branch일 수 있으니 `git show 9565bfd18:<path>`로 읽으십시오.
  - 실험 기록: `docs/MODI_PROJECT_LOG.md`(마지막 항목 2026-12-16 14:43 = 오전 논의 기록).
  - 주장 · 수치 등록부: `NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md` v0.3.30. 내용은 T0, C1–C7, X1–X5, N01–N60, E1–E19입니다.
- **사본** (`/home/yschoi/codex_audit_qa16_20261215/AA/files/`)
  - **바로 앞 논의:**
    - `out_story_Y.md`: 감사 Y — Introduction 흐름별 novelty, SpikF temporal synchronization, T0 v2 후보, 실험 A/B/C.
    - `out_datasets_Z.md`: 감사 Z — dataset 후보 CAP Sleep / Electric Motor Temperature / DWC 등, V1–V3 기준, 합성 과제.
    - `log_1216_discussion_entry.md`: 내가 Y와 Z를 받아 정리한 기록. 내 실수(CinC 요약 누락 등)도 여기 있습니다.
  - **이전 논의와 감사:**
    - `out_story_S.md`: 세 축 4차.
    - `out_design_T.md`
    - `out_results_V.md`: qa16 결과 감사.
    - `out_plan_W.md`
    - `out_results_X.md`: qa17 결과 감사, 쓰면 안 되는 문장.
    - `log_qa17_results_entry.md`
    - `flif-v1-qa17-summary.md`
  - **선행 연구와 수학:**
    - `lit_novelty_check.md`
    - `notes_multi_timescale_prior_art.md`
    - `report_poplif_math.md`: population LIF kernel과 분수 차수 kernel의 관계.
  - **SpikF와 우리 code 발췌:**
    - `spikf_paper.txt`, `spikf_official_*.txt`
    - `our_forecast_wrap.py.txt`, `our_model_head_pool.py.txt`
  - **등록부 사본:** `PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md`
- **이전 dataset 조사 보고서** (저장소 `NSMT/reports/`와 `NSMT/research_notes/`; 사본은 `/home/yschoi/codex_audit_qa16_20261215/Z/files/`)
  - `순서와 축적이 중요한 시계열 과제 후보.md` (11-26)
  - `SNN 장기 기억 과제 재검토.md` (11-11)
  - 그 밖의 보고서들

## 지금 상태 (내 요약 — 반드시 원문으로 확인하고, 틀린 곳은 1번 항목에 적어 주십시오)

### model
- **Neocortex:** token t = neuron step t(T = N)로 돕니다. 각 층은 population LIF와 membrane shortcut으로 되어 있습니다.
  - population LIF는 reset 없는 LIF branch 4개(τ 4 / 8 / 16 / 32 token)를 학습된 weight(초기 0.5)로 섞어 reset 있는 soma(τ 2) 하나에 넣습니다.
  - 마지막 층 soma의 **reset 전 membrane**이 BatchNorm만 거쳐 hippocampus의 cross-attention query가 됩니다.
- **hippocampus:** spiking attention입니다. softmax가 없고, 같은 입력을 T_h = 4 step 반복하며, IAND residual x·(1 − f(x))를 씁니다. relative position bias는 실험 변수이고, positional encoding은 없습니다.
- **같은 틀 baseline:** Spikformer(DE) = 같은 tokenization과 같은 head에서 Neocortex 없이 spiking attention만 쓴 model.
- **ETT 설정:** 입력 96, patch 8 / stride 4로 token 24개, flat linear head, L1 loss.
- **MIT-BIH 설정:** patch 32 / stride 16으로 token 11개, emb 384.
- **population LIF kernel** (report_poplif_math, 감사 Y):
  - kernel은 h[d] = Σ_k (w_k/τ_k)(1 − 1/τ_k)^d입니다.
  - 초기 weight에서는 token 6 / 11 / 24개 범위에서 단일 지수(τ ≈ 6.1–7.5)와 상대 오차 1–8 %로 가깝습니다.
  - h[0]과 정상 상태 gain이 같은 단일 τ는 128/15 ≈ 8.53입니다.
  - 지금 구현은 과거 증분을 다시 더합니다(token 수의 제곱). 다만 reset 없는 branch는 수학적으로 1차 recurrence이므로, token당 O(1)인 streaming 구현이 가능합니다(구현하지 않았습니다).

### 근거 요약 (N 번호로 원문 확인)
- **담음 · 씀:**
  - 학습 전 고정 neuron state의 linear probe가 과거 token을 복원합니다.
  - 학습된 model에서 개입(intervention)으로 과거 입력 → 뒤 token의 membrane query → 예측으로 이어지는 경로를 보였습니다.
  - reset 전 membrane query가 spike query보다 정보가 많습니다(N50 등).
- **MIT-BIH 11 token, 5 seed (qa15, qa16):**
  - relative position bias를 끄면 Neocortex 제거, token별 4회 반복, Spikformer(DE)에 대해 뚜렷한 이득입니다(+0.5 %p대). 기억 없음 대조에 대해서는 +0.281로 채택 기준만 넘습니다.
  - **bias를 켜면 다섯 gap이 모두 보이지 않습니다.**
  - direct membrane query 대 late additive fusion(F − L)은 두 설정 모두 no clear difference입니다.
  - 기억 없음 + 학습 위치 table(P)이 관측 평균으로 F보다 높습니다(F − P −0.25 / −0.27, 뚜렷하지 않음).
- **E18 (qa17, 12-16):**
  - ETTh2 H96 bounded attention에서, attention 창 밖 prefix를 Neocortex state로 들고 오는 F가 경계 reset 대조보다 worse였습니다.
  - history utility 실패이고, 등록 규칙상 다음 단계는 (라) = 주장 문장 다시 잡기입니다.
- **C4 multi-timescale:**
  - DH-SNN과 no clear difference, learnable τ 이득 없음, branch τ를 줄여도 no clear difference입니다(구 설정 근거가 섞여 있음).
  - **단일 τ 대 다중 τ를 지금 설정에서 비교한 적은 없습니다** (감사 Y의 실험 A 제안: 11 token, bias 끔, 5 seed, 단일 τ 8.533 / 32, 10 run; 아직 돌리지 않음).
- **효율:**
  - ETT에서 SpikF 대비 추정 synaptic energy가 낮지만, 같은 틀 Spikformer(DE)와 energy가 같습니다.
  - MIT-BIH bias 끔에서 4회 반복 대조 대비 −19.95 % energy, +0.549 %p입니다. 이 절감은 "token 사이 state 전달 + token당 1 step" 대 "token별 독립 4 step"의 차이로만 귀속됩니다.
- **P32 (qa17):**
  - patch 32 / stride 32(token 4개)는 ETT 효율 기준을 충족했지만 Spikformer(DE)도 같은 절감을 얻었습니다. 즉 tokenization 효율입니다.
  - Neocortex 발화율은 0.04–0.53 %로 거의 침묵했습니다.
- **CinC 2017** (오전 감사 Z 요약에서 내가 빠뜨린 것; log 11-01, 11-03):
  - query form pop LIF가 Spikformer@30 대비 5 fold +1.99 %p였습니다.
  - 기억 몫 +2.40, 순서 몫 +1.65였습니다.
  - 단 90 대 30 epoch, fold 0 test가 이미 본 것, 기억 없음 대조가 거의 침묵, 당시 query form이 지금과 다름이라는 한계가 있습니다.

## 질문

### 1. 동의하지 않는 곳 (먼저)
내 요약, 감사 Y · Z의 결론, 사용자 요청의 전제 가운데 동의하지 않는 곳을 적어 주십시오.

### 2. 학계에 대한 기여 (contribution 정리의 출발점)
- **(2a) SNN 학계의 열린 문제:** 우리 연구가 기여할 수 있는 열린 문제(gap)를 3–5개 들어 주십시오. 각 문제에 대해 다음을 적어 주십시오.
  - 그것이 정말 열린 문제라는 근거(최근 survey · position paper · 논문의 limitation 문장, URL).
  - 이미 누가 어디까지 했는지(가장 가까운 선행 연구, URL).
  - 우리가 더하는 것.
  - 예시 후보를 확인 · 반박 · 보완해 주십시오.
    - 시계열용 spiking Transformer 대부분이 SNN의 time step을 같은 입력의 반복(static T)에 쓰고 data 시간에는 쓰지 않습니다(Spikformer 계열, SpikF의 patch 반복). 반면 SeqSNN, TS-LIF, recurrent SNN은 data 시간에 맞춥니다. 그렇다면 "spiking attention과 neuron 시간 정렬을 한 model 안에서 어떻게 역할 분담하는가"가 열린 문제인가?
    - 연속값 시계열에서 neuron state(membrane)를 spike 출력이 아닌 계산 신호로 쓰는 것(membrane readout · membrane attention)이 어디까지 연구되었는가?
    - multi-timescale neuron(DH-SNN, TC-LIF, multi-compartment, learnable τ)의 이득이 "언제 필요한가"는 열린 문제인가?
    - SNN의 streaming / online 추론(token당 상수 비용)과 attention의 결합은 열린 문제인가?
- **(2b) 시계열 학계의 열린 문제:** 같은 형식으로 3–5개 들어 주십시오. 예시 후보:
  - positional encoding 없이 순서를 담는 stateful token encoder.
  - attention query를 내용만이 아니라 누적 문맥에 맞추는 것(state-conditioned query). SSM / linear attention / xLSTM / RWKV 계열과의 관계를 꼭 다뤄 주십시오. 리뷰어가 "이건 SSM / RNN 문맥 + attention과 무엇이 다른가?"라고 물을 것입니다.
  - 저전력 edge · wearable 시계열.
  - patch 안 · 사이의 여러 시간 척도.
- **(2c) 판정:** 위 gap 가운데 다음 셋을 모두 만족하는 것을 골라, 한 문장의 **community-level contribution**(영어)으로 써 주십시오.
  - 우리 근거로 지금 말할 수 있다.
  - 사용자 흐름과 맞는다.
  - 리뷰어에게 "새롭다"로 읽힌다.
  - 함께 적을 것: SNN 쪽 한 문장, 시계열 쪽 한 문장, 둘을 잇는 thesis 한 문장.

### 3. Introduction 흐름에 맞춘 thesis와 contribution 3개
사용자 흐름의 세 단계에 대응해 contribution 3개를 영어 문장으로 써 주십시오.
- C-a: token-wise neuronal state update(시간 정렬)
- C-b: multi-timescale population LIF
- C-c: membrane-guided spiking attention

그 위에 논문을 관통하는 thesis 1–2문장을 두십시오. 감사 Y의 "the same patch can generate different attention queries depending on what came before it"를 출발점으로 삼되, 더 매력적이고 허점 없는 형태가 있으면 바꿔도 됩니다.

각 contribution마다 다음을 적어 주십시오.
1. **novelty delta:** 가장 가까운 선행 연구 2–4개(URL)와 한 줄 차이. 후보는 SeqSNN, TS-LIF, SpikF, Spikformer / Spike-driven Transformer, SpikeGPT, NSA, SEDformer, SpikeLite, PMSN, DH-SNN, TC-LIF, PLIF, spikeDE, CPG-PE, Gray / Log-PE, Mamba · S4 · LRU · RWKV · xLSTM, multi-scale patching(Pathformer, MTST)입니다. 빠진 더 가까운 선행 연구가 있으면 추가해 주십시오.
2. **논리 사슬:** 전제 → 설계 → 관측 근거(N 번호) → 결론. **빈 고리가 있으면 "빈 고리"라고 표시**하고, 그 고리를 메울 실험(run 수, 판정 골자, 실패 시 문장)을 적어 주십시오.
3. **세 단계 문장:**
   - (i) 지금 근거로 쓸 수 있는 문장.
   - (ii) 특정 실험이 성공하면 쓸 수 있는 강한 문장.
   - (iii) 쓰면 안 되는 문장과 그 이유(어느 N · E와 모순되는지).
4. **리뷰어 공격과 방어:** 가장 날카로운 반론 2–3개와 지금의 답. 답이 없으면 없다고 쓰십시오.
5. **"매력"의 원천:** 그 contribution이 왜 흥미로운가(새로운 관점, 일반화 가능성, 다른 분야로의 파급)를 한두 줄로.

꼭 다룰 긴장:
- **(가) 순서 · 축적의 정확도 이득:** bias를 켜면 보이지 않고, P(위치 table)가 F와 같거나 높으며, E18도 실패했습니다. 그런데도 "시계열의 시간 정보 학습"을 세울 수 있는 정직하고 매력적인 형태가 무엇인지 답해 주십시오.
  - 예: 순서 · 위치 정보가 별도 parameter 없이 동역학에서 나온다는 주장. 이것을 "동등"으로 쓰려면 비열등(non-inferiority) 사전 등록이 필요합니다. "not shown"은 동등이 아닙니다.
  - 예: 같은 patch가 문맥에 따라 다른 query를 낸다는 표현 수준의 주장.
- **(나) multi-timescale:** 필요성이 아직 보이지 않습니다. 사용자의 "다양한 해상도로 하나의 patch를 학습"을 허점 없이 쓰는 표현과, 그 주장을 세울 가장 싼 실험을 답해 주십시오.
- **(다) direct membrane query:** late fusion보다 낫지 않습니다. 그래도 C-c를 독립 contribution으로 세울 수 있는지 답해 주십시오. 예: 설계 단순성 · parameter · energy, reset 전 membrane의 정보량(N50), 개입 경로.
- **(라) 효율:** energy 이점이 Spikformer(DE)와 같거나 tokenization 효율이라는 점을 반영해, 효율을 contribution에 넣는다면 어디까지 쓸 수 있는지 답해 주십시오.
- **(마) streaming:** "token당 O(1) streaming 추론 가능"을 contribution의 일부로 쓸 수 있는지 답해 주십시오. 지금 구현은 그렇지 않고, hippocampus attention은 모든 token을 봅니다.

### 4. 그 contribution이 가장 필요한 dataset · task의 요구 profile (전수 탐색 조건)
위 contribution 3개와 thesis가 **가장 필요한**(즉 이 contribution이 없으면 풀기 어렵고, 있으면 차이가 드러날 것으로 기대되는) dataset · task의 조건을 정해 주십시오. 조사 agent가 그대로 쓰도록 다음을 주십시오.
- **(4a) 요구 조건:** 필수 · 가점 · 제외로 나눠 주십시오.
  - 각 조건이 어느 contribution(C-a / C-b / C-c, thesis)을 시험하는지 표시하십시오.
  - 감사 Z의 V1–V3를 이 contribution 체계에 맞게 고쳐 써도 됩니다.
  - 고정 조건:
    - 연속값 시계열이어야 합니다(event / spike로 이미 주어진 data 제외 — 사용자 결정).
    - 신뢰할 공개 baseline과 표준 분할이 있어야 합니다.
    - 우리 서버 규모(GPU 4개 공유, run당 수십 분 ~ 수 시간)여야 합니다.
    - 학습 전에 싸게 진단할 수 있어야 합니다.
  - 꼭 넣을 것: "attention + 위치 정보로 풀리는 순서"와 "누적 · 적분 · 상태 추정이 필요한 정보"를 구분하는 조건. relative position bias와 learned position table이 쉽게 메우지 못할 과제여야 우리 thesis가 드러납니다.
- **(4b) task 형태:** 분류 / 회귀 / 예측 / 이상 탐지 / streaming(online) 예측 / 가변 길이 등 가운데, 우리 contribution이 가장 필요할 형태와 이유를 답해 주십시오. "같은 dataset에서 문맥 길이 · token 수 · bias를 정해진 대로 바꾸는 설계"가 새 dataset보다 나은 경우도 판단해 주십시오.
- **(4c) 탐색할 학술 DB와 source:** 예시는 Google Scholar, Semantic Scholar, arXiv, IEEE Xplore, ACM DL, PubMed, OpenReview, NeurIPS Datasets & Benchmarks track, PhysioNet, UCR / UEA archive, Monash TSF / TSER archive, TFB / Time-Series-Library / BasicTS, OpenML, Papers with Code dataset index, Zenodo / Kaggle입니다. 빠진 것을 더하고 우선순위를 정해 주십시오.
- **(4d) 검색어:** 영어 query 20–40개를 주십시오. 조건별로 묶고, 동의어와 domain(생체 신호, 산업 · 에너지, 교통, 기후 · 수문, 금융, 음성 아닌 연속 신호, 운동 · IMU, 뇌 신호 등)을 포함하십시오.
- **(4e) 포함 · 제외 기준과 점수표:** 조사 agent가 후보마다 매길 rubric을 주십시오(조건별 점수, 가중치, 근거 URL 요구).
- **(4f) 이미 시도했거나 추천하지 않은 dataset의 처리:** CinC 2017, SHD / SSC, PPG-DaLiA, Speech Commands, Sleep-EDF, PTB, MIT-BIH, ETT, AD(SMD / MSL / SMAP / PSM)와 11-26 보고서의 비추천 목록, 감사 Z의 상위 후보(CAP Sleep, Electric Motor Temperature, DWC, Apnea-ECG, CAMELS-US)를 어떻게 다룰지(다시 볼 조건 / 제외) 적어 주십시오.
- **(4g) "구조를 살리는 dataset 탐색"으로 보이지 않게 하는 조건:** qa17 등록 label에 "no dataset / length / bias search to rescue the structure"가 있습니다. 시도한 모든 dataset 보고, 판정 규칙과 실패 문장의 사전 고정 등을 contribution 문장과 연결해 적어 주십시오.

### 5. 1번 · 3번 실험(qa18)과 contribution의 관계 (짧게)
- **1번 (temporal synchronization):** 사용자는 performance 목적으로 시험합니다. 계획은 hippocampus 반복 step마다 같은 target으로 L1을 계산하고, dropout mask는 step 사이에 공유하며, 평가는 그대로 두는 것입니다. ETTh2 / ETTm2 × H96 / H720 × 3 seed로 F와 저장된 F를 비교합니다. 이 결과가 contribution 문장에 영향을 주는 경우와 주지 않는 경우를 답해 주십시오. 예를 들어 모든 대조에 같은 loss를 써야 하는지, 논문 main recipe를 바꿀 조건은 무엇인지.
- **3번 (patch 32, 더 작은 stride):** 계획은 ETT 입력 96, patch 32 / stride 8(token 10개), stride 1(token 66개), 아마 stride 4(token 18개)입니다. 대상은 F와 Spikformer(DE)이고, 저장된 patch 8 / stride 4(token 24개) 행과 비교합니다.
  - 사용자 문장의 "overlap 축소"는 예시(stride 8, 1)와 반대 방향입니다. 이 예시들은 overlap을 늘립니다. 나는 예시(token 수 증가)를 따르고 사용자에게 알릴 예정입니다.
  - MIT-BIH에는 이미 patch 32 / stride 8(qa15, token 24개, validation, +0.29 no clear difference, energy 2.16×)과 patch 32 / stride 4(qa13tok0, token 46개, test, +0.06 no clear difference, energy 4.21×) 결과가 있습니다.
  - 질문: 이 실험의 결과가 C-a / C-b("한 patch를 여러 해상도로", "token 수와 τ 범위")의 문장에 어떻게 연결되는지, 결과별로 미리 써 둘 해석 문장 2–3개를 주십시오.
  - 질문: 이 실험에 꼭 넣어야 할 대조가 있는지 답해 주십시오. 예: token이 많은 설정에서 기억 없음 대조, 단일 τ 대조.

### 6. 확인하지 못한 것 목록

## 출력 형식
1. 동의하지 않는 곳 (먼저)
2. 학계에 대한 기여: 2a 표, 2b 표(열 = 열린 문제 | 근거 URL | 가장 가까운 선행 연구 URL | 우리가 더하는 것 | 지금 근거 N 번호 | 강도 상 / 중 / 하), 2c 문장
3. thesis와 C-a / C-b / C-c: 각 1–5 항목, 긴장 (가)–(마)에 대한 답
4. 요구 profile: 4a 표, 4b–4g
5. qa18과의 관계
6. 확인하지 못한 것
