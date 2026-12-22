# 논문 초안 — NSMT 개정판 (population LIF Neocortex + membrane query)

- 문서 버전: v0.3.52 (2026-12-09 생성, 2026-12-10 E1 / E2 결과 반영, 2026-12-10 17:12 E3 / AD 결과 반영, 2026-12-10 19:30 E4 상태, 2026-12-10 20:42 MIT-BIH ETT recipe / patch 8 결과, 2026-12-10 21:40 MIT-BIH (A)+(B) 결과, 2026-12-10 23:11 C3 등급 정정, 2026-12-10 23:18 MIT-BIH 약한 head 정규화 결과, 2026-12-10 23:36 MIT-BIH Neocortex 발화 / 의존도 측정, 2026-12-10 23:41 E6 사전 등록, 2026-12-11 00:56 E7 / E8 사전 등록, 2026-12-11 01:37 E8 (a) 결과, 2026-12-11 02:15 MIT-BIH 약한 head 정규화 + patch 8 결과, 2026-12-11 02:30 MIT-BIH head dropout만 / wd만 결과, 2026-12-11 02:33 E8 (b) 결과, 2026-12-11 02:43 E6 결과, 2026-12-11 19:12 입력 336 checkpoint 선택 분석 / Codex 감사 2건 / 문헌 조사 반영, 2026-12-11 19:47 E8 (c) MIT-BIH 부분 사전 등록, 2026-12-11 19:59 E8 (c) MIT-BIH 결과, 2026-12-11 21:31 E13 사전 등록, 2026-12-12 01:24 E13 결과, 2026-12-13 E14 사전 등록 / C5 문장 v2, 2026-12-13 17:55 E14 학습 없는 평가 1부 결과, 2026-12-13 21:09 E14 학습 뒤 진단 사전 등록, 2026-12-14 02:29 E14 요청 6 재학습(VAL=0) 사전 등록, 2026-12-14 02:44 E14 학습 결과 해석과 학습 뒤 진단, 2026-12-14 04:22 E14 요청 6 재학습 결과, 2026-12-15 01:41 E15 사전 등록, 2026-12-15 07:14 E15 결과 / C6 문장 v2 / contribution 정리 반영, 2026-12-15 20:46 E16 / E17 사전 등록과 기억 없음 대조 단서, 2026-12-15 22:35 E16 / E17 결과, 2026-12-16 01:17 E18 / E19 사전 등록, 2026-12-16 03:45 E18 / E19 결과, 2026-12-17 00:28 E20 결과, 2026-12-17 11:29 1A 도입 근거 절 / E21 사전 등록, 2026-12-17 12:44 E21 결과, 2026-12-17 16:09 E22 사전 등록 / SpikeWeave 공개 기록 반영, 2026-12-17 17:11 E22 결과, 2026-12-21 17:38 E23 사전 등록, 2026-12-21 18:06 E23 판정기 v2 정정, 2026-12-22 00:17 E24 사전 등록, 2026-12-22 05:53 E24 결과, 2026-12-22 06:06 E25 사전 등록, 2026-12-22 07:24 E25 결과, 2026-12-22 15:34 E23 결과, 2026-12-22 15:48 checkpoint 규칙 (a) 결정, 2026-12-23 01:36 E29 사전 등록, 2026-12-23 01:46 E26 · E27 사전 등록, 2026-12-23 02:13 E30 사전 등록, 2026-12-23 02:16 E29 결과, 2026-12-23 02:24 E28 사전 등록, 2026-12-23 03:08 E26 결과, 2026-12-23 03:19 E31 사전 등록, 2026-12-23 03:34 E32 사전 등록, 2026-12-23 03:37 E30 결과)
- 원 논문: NSMT preprint "Fast Spikes, Slow Trends: Neuro-Inspired Spiking Memory Transformer for Time-Series Analysis".
  - 사용자 본인의 논문이고 아직 출판되지 않았다. 파일은 main checkout의 `NSMT/papers/NSMT.pdf`다(local 파일, Git에 없음).
- 이 문서의 목적: NSMT를 고쳐 더 완성된 논문을 쓰기 위해, 논문 전체를 관통하는 **주장**과 그 **근거 상태**를 한곳에 모은다.
- 실험 기록 원본: `docs/MODI_PROJECT_LOG.md` (branch `exp/nsmt-flif-neo`). 이 문서는 그 log를 따라간다. 둘은 항상 같은 commit에서 함께 바뀐다(0절).

---

## 0. 이 문서를 고치는 규칙 (뒤늦게 고치다 내용이 꼬이지 않도록)

1. **숫자는 6절 수치 등록부에만 적는다.**
   - 본문(1–5절)은 `[N07]`처럼 등록부 ID로만 숫자를 가리킨다.
   - 수치가 바뀌면 등록부 한 행만 고친다. 그 ID를 쓰는 주장은 `grep N07`로 찾아 상태를 다시 본다.
2. **ID는 바꾸거나 지우지 않는다.**
   - 주장(T0, C1–C7, X1–X5), 수치(N01–), 실험(E1–)의 ID는 고정이다.
   - 주장을 버릴 때는 지우지 않는다. 상태를 `withdrawn`으로 바꾸고 이유와 log 항목을 적는다.
3. **주장 문장은 버전을 단다.**
   - 문장을 고치면 `v2`로 올리고, 이전 문장은 8절 변경 이력에 그대로 옮긴다.
4. **결과가 나오면 이 순서로 고친다.**
   1. log에 결과 항목을 쓴다.
   2. 6절 수치 등록부에 행을 더하거나 고친다.
   3. 3절 주장의 상태와 근거 등급을 고친다.
   4. 5절 실험 대기열의 상태를 고친다.
   5. 8절 변경 이력에 한 줄을 남긴다.
   6. log 항목에 "PAPER_DRAFT 갱신: …"을 적는다.
   7. 이 모두를 같은 commit에 넣는다.
5. **기준 model(2절)이 바뀌면 2절부터 고친다.**
   - 그 이전 설정에서 얻은 근거는 등급을 C로 내린다(아래 등급 정의).
6. **이 문서에는 실험 결과를 새로 만들지 않는다.** log와 결과 파일에 없는 숫자는 적지 않는다.
   - 예외: NSMT preprint의 표 값. 출처를 `NSMT.pdf Table k`로 적는다.

**주장 상태 (status)**

| 값 | 뜻 |
|---|---|
| supported | 최종 설정에서 사전 등록한 판정을 통과했다 |
| partial | 근거가 있으나 조건(과제, 입력 길이, 구 설정)이 붙는다 |
| pending | 근거가 될 실험이 돌고 있거나 아직 없다 |
| not supported | 사전 등록한 실험이 주장을 지지하지 않았다 |
| withdrawn | 주장을 버렸다 (이유 기록) |

**근거 등급**

| 등급 | 뜻 |
|---|---|
| A | 최종 설정 + 사전 등록 + seed 3개 이상 + 두 판정(뚜렷한 차이 규칙, 채택 기준) 모두 통과 |
| B | 최종 설정 + 사전 등록, 한 판정만 통과 |
| C | 다른(구) 설정이거나 사후 분석 |
| D | 근거 없음 |

**판정 용어** (log와 같다)
- **R:** 쌍마다 (MSE_A / MSE_B − 1)을 구해 평균한 값.
- **뚜렷한 차이:** R ≤ −1 %이고 2/3 이상의 쌍에서 A가 낮으면 "better", 반대 방향이면 "worse".
- **채택 기준:** 평균 이득이 MSE와 MAE 모두 0.001 이상이고 energy가 1.5배 이하.
- **energy:** syops로 센 synapse 연산 energy다(실측 전력이 아니다).

---

## 1. 논문 전체의 주장 (T0)

**T0 (v1, 2026-12-09)** — 상태 `partial`
> Spiking neurons already carry a clock. Aligning the neuronal time axis with the token axis turns the intrinsic membrane dynamics of a spiking pathway into a positional-encoding-free sequence memory, which — paired with a fast spike-driven attention pathway in a complementary-learning-systems design — gives a single, task-general spiking model with Transformer-level accuracy at a small fraction of the energy.

- 한국어 요지: SNN neuron에는 원래 시간이 있다. 그 시간 축을 token 축에 맞추면 membrane 동역학이 그대로 순서를 담는 기억이 된다. 이 기억 경로(Neocortex)가 빠른 spike attention 경로(hippocampus)를 이끄는 구조로, 세 과제를 낮은 energy로 처리한다.
- NSMT preprint와 비교한 위치:
  - 뼈대(T = N 정렬, CLS dual path, IAND, 저전력)는 같다.
  - 다음 셋은 버린다(4절): window를 넘는 long-term memory, 저주파 성분 선택 저장, AD에서의 normality.
  - 그 대신 "window 안의 token 축 기억이 실제로 쓰인다"는 근거를 새로 세운다.

---

## 1A. Introduction 흐름 · 기여별 delta · 도입 근거 (v0.3.32, 2026-12-17; 사용자 요청 12-17의 3번)

- **이 절의 목적.** 사용자가 정한 Introduction 흐름(log 2026-12-16 14:43)을 따라, 기여마다 두 가지를 한곳에 둔다.
  - delta: 선행 연구보다 무엇을 더했는가.
  - 도입 근거: 왜 그 구성 요소를 넣었는가.
- **도입 근거의 출처.** 실험 결과가 아니어도 된다. 선행 문헌이 제기한 문제와 원리에 기댈 수 있다(사용자 지침 12-17). 어느 기여도 "최초"를 주장하지 않는다. 작더라도 실제로 나아간 점을 이야기로 엮는다(사용자 지침 12-17).
- **규칙.**
  - 숫자는 6절 등록부 ID로만 가리킨다(0절 규칙 1).
  - 문헌은 1A.7 목록에 확인 상태를 적은 것만 쓴다.
  - 3절 주장 문장(C1–C7)은 (라) 결정 전까지 바꾸지 않는다. 이 절의 영어 문장은 모두 **후보**다.
- **기여 코드.** 3절과의 대응: C-a → C1, C-b → C4, C-c → C5(C2와 함께), 평가 protocol → C7.

### 1A.1 이야기의 척추 — 기억을 key/value에서 query로

- **이전 NSMT.** 원고 p.5에 "the original hippocampal embedding X_h acts as the query to retrieve relevant historical information, while the fused signal X_f serves as both the key and value"라고 되어 있다. Neocortex 기억은 **읽히는 쪽**(key/value)에 있었다.
- **개정판.** Neocortex 경로는 patch마다 한 step씩 갱신된다. 그 reset 전 soma 막전위가 BatchNorm만 거쳐 query가 된다. key/value는 Hippocampus 경로의 binary spike다. Hippocampus는 같은 창을 T_h = 4번 반복 simulation한다. 기억은 **무엇을 읽을지 묻는 쪽**(query)으로 옮겨 갔다.
- **이 이동이 자연스러운 이유.**
  - attention에서 query는 "지금 무엇이 필요한가"를 정하는 쪽이다 [R3].
  - recurrent state를 query로 써서 무엇을 읽을지 정하는 것은 ANN attention의 출발점이다 [R4]. 시계열 예측에도 같은 방식이 있다 [R5].
  - 신경과학에서는 기억이 attention이 향하는 곳을 이끈다는 연구가 쌓여 있다(memory-guided attention) [R25, R26, RE4]. 경쟁하는 입력 사이의 선택은 top-down 신호로 편향되며, 그 신호의 주된 출처가 working memory 체계일 수 있다고 제안되었다(biased competition) [RE3; R27].
  - 이전 NSMT가 이름을 빌린 complementary learning systems 이론[R28]의 말로 바꾸면 이렇다: 천천히 누적하는 경로가, 빠른 경로의 spike를 어떻게 읽을지 정한다.
- **이전 프로젝트 단계의 직접 근거.** 사전 등록 비교에서 Neocortex를 query에 둔 형태가 key/value에 둔 형태보다 macro-F1이 높았다 [N62].
  - 단서: 구 설정이다. 그때 query는 대부분 spike readout이었다. key/value 쪽은 원래 X_f 융합이 아니라 바꿔 넣는 형태였다. CinC는 fold 하나였다. ETT에서는 차이가 없었다.

| 순서 | Introduction 고리 | 그 고리가 던지는 질문 | 우리 구성 요소 | 기여 | 3절 |
|---|---|---|---|---|---|
| 1 | 시계열의 본질은 시간 의존성이다 | Transformer는 순서를 따로 넣어야 한다 | — | — | — |
| 2 | SNN neuron에는 시간 동역학이 있다 | spiking Transformer는 그 시간을 같은 입력의 반복에 쓴다 | — | — | — |
| 3 | data 시간과 neuron 시간을 맞춘다 | patch마다 neuronal state를 한 번 갱신 | token-wise neuronal state update | C-a | C1 |
| 4 | 과거를 얼마나 오래 기억하나? | 시간 상수 하나는 기억 범위 하나 | multi-timescale population LIF | C-b | C4 |
| 5 | 기억을 어떻게 쓰나? | 기억이 무엇을 읽을지 정하게 | membrane-guided spiking attention | C-c | C5, C2 |
| 6 | 기억 주장을 어떻게 검증하나? | 담음 · 접근 · 효용을 따로 | 반증 protocol | protocol | C7 |

### 1A.2 C-a. Token-wise neuronal state update (data 시간 = neuron 시간)

**이야기로 잇기.** 시계열에서 중요한 것은 순서다. Transformer는 순서를 모르므로 positional encoding으로 따로 알려 준다. SNN neuron은 다르다. 막전위가 이전 입력을 줄어들며 누적하므로 neuron에는 이미 시계가 있다. 그런데 spiking Transformer는 그 시계를 같은 입력을 몇 번 반복하는 데 쓴다. 우리는 그 시계를 data의 시계에 맞춘다. patch 하나가 오면 neuron이 한 step 나아간다. 그러면 각 patch의 neuronal state는 그 patch까지의 이력을 요약한 것이 된다. 이 state를 위치마다 남겨 두면 다음 두 기여가 쓸 재료가 된다.

**도입 근거**

1. **시계열 쪽 문제.**
   - positional encoding이 없는 self-attention은 token 순서를 바꾸면 출력도 같은 방식으로 바뀔 뿐이다(permutation-equivariant) [RE1]. 그래서 순서는 positional encoding으로 따로 넣어야 한다 [R3].
   - 시계열 예측에서는 positional encoding과 sub-series token을 써도 "permutation-invariant self-attention" 때문에 시간 정보 손실이 불가피하다는 비판이 있다(Zeng 외의 표현) [R1].
   - spike 표현에서는 positional encoding을 넣기도 쉽지 않다. 기존 spiking positional encoding은 위치마다 spike code가 모호하거나 상대 위치를 빠뜨리고, RoPE · ALiBi 같은 상대 위치 부호화는 잘 옮겨지지 않는다 [R11].
   - patch를 token으로 쓰는 방식이 표준이 되었다 [R2]. 그래도 patch 사이의 순서는 여전히 positional encoding에 기댄다.
2. **SNN 쪽 문제.**
   - LIF neuron은 그 자체로 leaky integrator다. 입력이 없으면 막전위는 지수적으로 줄어든다. 즉 막전위는 과거 입력의 지수 가중 합이고, neuron은 원래 시간을 가진다 [R30].
   - 그런데 대표적인 spiking Transformer는 같은 입력을 T step 반복해 넣는다 [R7, R8]. neuron 시간을 data의 시간 축이 아니라 반복 축으로 쓰는 것이다.
   - spiking self-attention이 시간 처리를 충분히 쓰지 못한다는 지적도 있다(TIM; NSA §3.2 — 1A.7 "재조사 보고서에서 확인한 문헌").
3. **원리.**
   - 처리 회로 자체가 과거를 누적하는 기억이 될 수 있다 [R23].
   - ANN에서도 국소 recurrence가 positional encoding 없이 순서 정보를 준다 [R6].
4. **선행의 정렬.**
   - SpikeGPT: token을 순서대로 흘려 넣는다(spiking RWKV) [R10].
   - SeqSNN: series 시간 축과 SNN 시간 축을 맞추되, series step 하나를 SNN sub-step T_s개로 나눈다(ΔT = T_s Δt) [R9].
   - sEMG online spiking transformer: token 번호로 갱신되는 LIF의 spike로 Q/K/V를 만든다.
   - SpikeLite: 관측 축에서 branch를 돌린 뒤 압축한다.
   - SpikeWeave(ICLR 2027 투고작, 심사 중; 초록과 저자 공개 comment로 확인, v0.3.34): sequence 위치 하나에 neuronal step 하나를 쓴다. 동기도 같다(direct encoding이 같은 입력의 재부호화에 neuron 시간을 씀). 저자 comment로 보면 dendritic 상태 · soma · attention이 같은 위치의 한 stack에서 도는 것으로 보인다(구조도 미확인).
   - 이전 NSMT: T = N 정렬은 있었으나 기억은 key/value 쪽이었다.

**delta (우리가 더한 것)**

- patch 하나에 neuronal step 하나를 쓴다. sub-step이 없다. (SpikeWeave도 같으므로 이 줄만으로는 delta가 아니다. 아래 두 줄의 위상이 delta다.)
- 모든 patch 위치의 state를 압축하지 않고 남긴다.
- 그 위치의 state가 다른 경로에서 그 위치의 query가 된다(C-c로 이어짐). 그래서 "어느 과거가 어느 뒤 patch의 계산에 들어갔는가"를 위치마다 추적할 수 있다. 개입 분석이 그 예다 [N48]. K/V를 고정하고 query 크기를 head별로 맞춘 개입에서도, 과거 구간 하나가 뒤 patch에서 key 사이의 상대 가중을 바꿨다 [N64].

**도입 근거 문장 (후보)**
> Spiking neurons integrate their input history in the membrane potential, yet spiking Transformers typically spend this neuronal time on repeated presentations of the same input. We instead advance one neuronal step per chronological patch, so that the neuronal state at each patch summarizes the preceding patches and is retained at every position.

**지금 근거와 반대 근거**

- 담음: 학습 전에도 과거 patch가 선형으로 복원된다 [N22], [N34], [N42].
- 쓰임(경로): 과거 구간을 바꾸면 뒤 query를 거쳐 예측이 바뀐다 [N48].
- 쓰임(접근, 크기 통제): K/V를 고정하고 query 크기를 맞춰도 key 쌍의 순서와 1위 key가 바뀌고, 일부 예측이 바뀐다(bias 끔 · 켬) [N64].
- 반대 근거:
  - 기억 없는 막전위에 학습 절대 위치를 준 대조가 평균에서 앞선다 [N58].
  - bias를 켜면 기억 · 순서 gap이 보이지 않는다 [N57].
  - attention 창 밖 과거의 효용 시험(E18)이 실패했다 [N59].
  - 크기를 맞춘 개입에서 원래 query의 정답 margin이 더 컸지만, 같은 각도의 무작위 회전이 margin을 더 낮췄다 [N64]. 그래서 이 margin 차이만으로 과거 내용에 특이적인 정답 이득을 확립하지 못한다.
- 쓰지 않는 문장: "replaces positional encoding", "order-aware context without positional encoding improves accuracy", "first to align one neuronal step with one token / patch in a spiking Transformer"(SpikeGPT, 2303.11860, SpikeWeave).

### 1A.3 C-b. Multi-timescale population LIF

**이야기로 잇기.** patch마다 한 step 나아가면, 막전위가 과거를 얼마나 오래 기억하는지는 τ 하나가 정한다. 그런데 시계열에는 짧은 변화와 긴 추세가 함께 있다. 뇌도 영역과 neuron마다 서로 다른 시간척도를 쓴다. 고전 RNN과 최근 선형 recurrence도 시간척도를 여러 개 펼쳐 두는 것이 긴 기억에 유리하다고 보였다. 그래서 neuron 하나 안에 서로 다른 속도로 잊는 branch를 두고, soma 하나가 그것을 모아 spike를 낸다. 시간척도를 학습에 맡기지 않고 기하 격자로 고정한 이유는 둘이다. 물리 시간으로 읽을 수 있고, 같은 크기의 단일 시간척도 대조를 결과 전에 정할 수 있다.

**도입 근거**

1. **문제.**
   - LIF neuron 하나의 시간 상수 τ는 기억 범위 하나를 정한다 [R30].
   - 시계열에는 여러 시간척도의 구조가 함께 있다. 그래서 다중 해상도 model이 나왔다(Pathformer, MTST — 1A.7 재조사 문헌).
   - patch 길이 선택은 여전히 경험적이다(Patch Attention Wisely — 같음).
2. **신경과학.**
   - 피질 영역마다 고유한 시간척도가 다르다. 감각 영역은 짧고 전전두 영역은 길다 [R12]. 연결 자료로 만든 대규모 model에서도 같은 위계가 나타난다 [R24].
   - 같은 영역 안에서도 neuron마다 기억 흔적(과거 보상)의 시간 상수가 다르다. neuron 하나는 시간 상수를 한두 개 가지지만, neuron 전체로는 수백 ms에서 수십 초까지 power-law로 분포한다 [R13].
   - SNN에서도 막전위 · synapse 시간 상수의 이질성이 시간 구조가 풍부한 과제의 학습을 돕는다 [R14].
   - 수상돌기 branch마다 다른 시간척도를 주는 DH-SNN이 있다 [R15].
3. **ANN · state-space 원리.**
   - 시간 상수가 서로 다른 hidden unit을 두면 느린 unit이 전역 구조를 잡는다 [R17].
   - 지수 함수를 섞으면 power-law에 가까운 기억 감쇠를 만들 수 있고, unit마다 시간척도를 미리 배정할 수 있다 [R16].
   - 대각 선형 recurrence에서 고유값(decay)을 1에 가까운 고리 위에 퍼뜨려 초기화하면 더 긴 상호작용을 배운다 [R20]. S4D는 channel마다 시간 간격 Δ를 log-uniform으로 뽑아 시간척도를 퍼뜨린다 [R19].
   - 자료의 시간척도 범위를 알면 gate의 시간 상수를 그 범위에 맞춰 초기화하라는 권고가 있다(chrono initialization) [R18].
4. **Spike-DE에서 받은 영감(사용자).**
   - fractional LIF는 과거 막전위에 power-law 기억을 준다 [R22].
   - population LIF는 그 기억을 고정된 지수 branch 몇 개로 나눈 형태로 볼 수 있다.
   - 단, 초기 섞는 weight에서 4-branch kernel은 짧은 token 수에서 단일 지수 하나로 잘 근사된다 [N63]. 그래서 "fractional memory를 근사한다"는 쓰지 않는다.

**delta (PMSN, DH-SNN, SpikeLite, SpikeWeave 대비)**

- PMSN에 이미 있는 계산 골격: 공통 입력, reset 없는 trace, 선형 혼합, resetting soma 하나.
- SpikeWeave(투고작, 저자 공개 comment)에도 "soma reset 뒤에도 남는 다중 시간척도 dendritic trace → spike를 내는 soma"가 있다. decay는 MEGA 방식으로 학습한다. 그래서 "reset을 견디는 dendritic trace"는 우리 기여로 쓰지 않는다.
- 우리가 더한 것:
  - 고정 실수 decay와 고정 입력 gain
  - 기하 τ 격자(4 / 8 / 16 / 32 token)
  - 결합 없는 병렬 branch
  - 이 basis를 patch query의 기억 바탕으로 둔 배치
- 고정이라서 생기는 이점:
  - 시간척도가 학습 뒤가 아니라 설계 때 정해진다.
  - τ × stride / sampling rate로 물리 시간(초)에 대응시킬 수 있다.
  - 같은 parameter 수의 단일 시간척도 대조를 결과 전에 정의할 수 있다.

**큰 줄기 문구 고치기 권고 (사용자 결정 대기).** "다양한 해상도로 하나의 patch를 학습"을 "각 patch를 여러 neuronal 시간척도의 과거 문맥과 함께 표현한다(multi-timescale neuronal context for each patch)"로 바꾸기를 권한다. branch는 patch 하나를 잘게 나누지 않는다. 앞선 patch들의 이력을 서로 다른 속도로 잊는다.

**도입 근거 문장 (후보)**
> Because a single membrane time constant fixes a single memory horizon, each neocortical unit combines non-resetting branches with fixed time constants on a geometric grid (4–32 patches) that converge on a resetting soma. The fixed horizons map to physical time and allow matched single-timescale controls to be defined in advance.

**지금 근거와 반대 근거**

- DH-SNN과 뚜렷한 차이가 없다. 공식 초기값의 DH는 ETT에서 침묵했다 [N11].
- learnable τ는 이득이 없다 [N12]. τ를 바꿔도 차이가 없다 [N44], [N49].
- 그래서 "여러 시간척도가 필요하다"는 아직 보이지 않았다. 가장 약한 고리다.
- 남은 대조:
  - matched homogeneous τ(H / L32 / H-fit)
  - PMSM cold start에서 단일 대 다중 decay(train / validation만; 2026-12-17 01:24 항목)
- SpikeWeave 심사에서도 단일 시간척도 대조가 요구되었고, 저자 보고로는 긴 단일 τ(1024)와 다중 branch(K = 16, PS-MNIST 설정)의 차이가 −0.12 ± 0.91 %p(3 seed)였다(저자 보고이며 동등성 검정이 아니다). 그래서 matched homogeneous τ 대조 없이 "여러 시간척도가 필요하다"를 쓰지 않는다.

### 1A.4 C-c. Membrane-guided spiking attention (기억을 query로)

**이야기로 잇기.** 위치마다 남긴 state를 어디에 쓸까? attention에서 "지금 무엇이 필요한가"를 정하는 것은 query다. ANN attention은 처음부터 recurrent state로 무엇을 읽을지 정했고, 뇌에서도 기억이 attention의 방향을 이끈다. 그런데 spiking self-attention의 query는 현재 token의 binary spike라서 과거를 담지 않는다. 막전위는 다르다. 과거를 누적한 실수값이고, spike로 양자화할 때 잃는 정보를 아직 담고 있다. 그래서 Neocortex의 reset 전 막전위를 BatchNorm만 거쳐 query로 쓰고, 같은 창을 반복 처리하는 Hippocampus의 spike를 key/value로 둔다. 이전 NSMT는 기억을 읽히는 쪽에 두었다. 개정판은 기억이 무엇을 읽을지 묻게 한다. 이 배치는 분석에도 쓸모가 있다. key/value를 고정하면 과거의 효과가 query 한 곳으로 모이므로, "과거가 어느 token을 상대적으로 더 읽게 했는가"를 직접 잴 수 있다.

**도입 근거**

1. **spiking attention의 query 문제.**
   - Spikformer의 spiking self-attention은 Q, K, V를 모두 spike로 만들고 softmax를 쓰지 않는다 [R7]. 후속 Spike-driven Transformer도 spike 기반 attention이다 [R8]. 이런 query는 현재 token의 spike라서 과거를 담지 않는다.
   - 막전위를 0 / 1 spike로 양자화하면 정보가 줄어든다 [R29].
2. **ANN 원리.**
   - decoder의 직전 recurrent hidden state가 입력 annotation의 score를 정한다(후대 용어로 query) [R4].
   - 시계열에서는 encoder LSTM의 직전 hidden · cell state를 보고 여러 입력 series에 가중을 주고, decoder state로 시간 축 attention을 정한다 [R5].
   - Mega는 EMA로 누적한 표현에서 query와 key를 만든다(1A.7 재조사 문헌).
3. **신경과학 원리.**
   - 장기 기억이 공간 attention을 이끌어 지각을 돕는다 [R25].
   - 암묵적으로 학습된 시각 문맥이 attention을 과제 관련 위치로 이끈다 [R26]. 여러 기억 체계가 attention을 조절한다는 정리도 있다 [RE4].
   - 경쟁하는 입력 사이의 선택은 top-down 신호로 편향된다 [RE3; R27].
4. **SNN에서 쓰기 좋은 재료는 막전위다.**
   - 막전위는 이미 과거를 누적한 실수값이다.
   - 같은 step의 spike와 reset 뒤 값은 reset 전 막전위의 결정적 함수다(C5의 Codex A 문장).

**delta (이전 NSMT, MASSANet, SEDformer, TIM, TDFormer, SpikeLite, Mega 대비)**

- 이전 NSMT: 기억이 key/value 쪽에 있었다. 개정판은 query 쪽이다.
- MASSANet(ECG): reset 전 막전위를 attention score 구성에 쓴다. 초록은 감사 보고이고, 전문은 읽지 못했다. 우리 차이는 구체적 역할이다. 그 막전위가 **별도 patch-recurrent 경로**에서 오고, projection 없이 **BatchNorm만 거쳐 query 자체**가 된다.
- SEDformer: 같은 token 경로를 따라 누설 적분한 projection이다.
- TIM: simulation step 사이에 query를 섞는다.
- TDFormer: 이력이 key로 간다.
- SpikeLite: graded 막전위는 encoder에만 있고 Q는 spike다.
- Mega: 비스파이킹이고, decay를 학습하며, reset이 없다.
- SpikeWeave(투고작, 저자 공개 comment): dendritic readout이 soma를 거쳐 spike가 되고, 그 spike가 Q · K와 gate로 간다. Q · K · V와 gate는 binary 또는 ternary 사건이다. comment로 보면 한 stack으로 보이나 구조도는 확인하지 못했다. 우리는 별도 경로의 graded reset 전 막전위를 BN만 거쳐 query로 쓴다. 2026-12-17 현재 전문(PDF) 미확보(자동 접근 403).
- **분석상의 이점.** key/value를 고정하면 이력의 효과가 ΔZ = γ ΔQ Kᵀ V로 모인다(relative position bias는 query와 무관해 상쇄된다). 이 성질이 K/V 고정 query 개입 진단(E21)을 가능하게 한다. 결과는 [N64]다.

**도입 근거 문장 (후보; 감사 AE 권고)**
> NSMT gives neuronal memory a direct role in attention by using the evolving pre-reset membrane potential of each patch as its query. This design allows us to investigate when retained history changes information access and whether those changes improve time-series prediction.

> In the earlier NSMT formulation, neuronal memory contributed to the key–value representation. We move this memory to the query, giving the recurrent pathway a direct role in determining how the observation window is read.

**지금 근거와 반대 근거**

- 이전 단계의 사전 등록 비교에서 query 형태가 key/value 형태보다 높았다 [N62].
- MIT-BIH에서 membrane query가 입력 전류 query보다 뚜렷하게 나았다 [N39].
- reset 전 · reset 후 · spike readout은 서로 뚜렷한 차이가 없다 [N50]. 그래서 reset 전을 고른 것은 설계 근거(결정적 함수)이지 정확도 근거가 아니다.
- direct query와 late additive fusion도 차이가 없다 [N58], [N59].
- K/V 고정 · query 크기 통제 개입(E21, 학습 없음) [N64]: bias 끔 · 켬 모두 다음이 등록 기준을 넘었다.
  - 과거 원신호 한 구간이 뒤 patch의 query를 거쳐 key 사이의 score 차이 · 순서 · 1위 key를 바꿨다.
  - 같은 각도의 무작위 회전보다 key 쌍의 순서를 더 많이 바꿨다.
  - 그 상대 score 부분만 넣어도 일부 예측이 바뀌었다(매개나 기여율은 확정하지 않음).
  - 그러나 정답 class margin은 같은 각도의 무작위 회전이 더 낮췄다.
  - 그래서 "기억이 query로 들어가 무엇을 읽을지 바꾼다"(접근)까지는 쓸 수 있다. "더 쓸모 있는 것을 고른다"(효용 · 선택)는 쓸 수 없다.
- 쓰지 않는 문장: "first membrane attention", "superior coupling", "selective / optimal access".

### 1A.5 평가 protocol (C7)

**이야기로 잇기.** 기억 model이 정확도를 올렸다는 말만으로는 기억이 쓰였는지 알 수 없다. 무엇이 담기는가(저장), 그것이 어떤 경로로 읽히는가(접근), 결과에 도움이 되는가(효용)는 서로 다른 질문이다. NSMT의 구조는 셋을 따로 묻기 좋다. state가 위치마다 남아 있어 저장을 probe로 잰다. 기억이 query 한 곳으로만 attention에 들어가므로 접근을 개입으로 잰다. 기억 없는 대조를 같은 구조로 만들 수 있어 효용을 재학습으로 잰다.

- **도입 근거.**
  - 시계열 memory survey(2026)는 store, access, predictor가 task accuracy 안에 섞여 있다고 지적했다. 기억이 있는 model과 없는 model의 짝, 그리고 dynamic selection 평가가 부족하다고도 썼다.
  - EBES는 실제 자료에서 순서가 생각보다 덜 중요하다는 반대 증거를 냈다(둘 다 1A.7 재조사 문헌).
- **delta.** 한 model 안에서 세 가지를 따로 잰다.
  - 저장: 학습 전후의 선형 복원 [N34], [N42]
  - 접근: 과거 → 뒤 query 경로 개입 [N48], K/V를 고정한 크기 통제 개입 [N64](접근 경로는 shown; 정답에 유리한 선택은 확립하지 못함)
  - 효용: 재학습 대조 [N57], [N58]
- **조건.** 이 protocol은 공통 과제 하나에서 주요 대조를 함께 돌려야 기여가 된다(2026-12-17 01:24 항목).

### 1A.6 두 학계에 주는 것

- **SNN 학계.**
  - neuronal time의 배분: 한 경로는 data 시간에, 다른 경로는 반복 simulation에 쓰고, 둘을 patch마다 query로 잇는다.
  - graded 막전위를 버리지 않고 쓰는 자리: attention query.
- **시계열 학계.** 같은 model 안에서 "표현된 과거"와 "실제로 쓰인 과거"를 구별해 재는 방법.

### 1A.7 문헌 목록 (확인 상태)

**(가) 이번에 확인한 문헌 (2026-12-17).**
- 확인 방법: 학술 API(arXiv, Crossref, OpenAlex, OpenReview, PubMed / PMC)와 공개 proceedings 쪽에서 서지 정보를 맞추고, 쓰임새를 받치는 원문 문장을 하나씩 읽었다.
- 원문 문장과 확인 경로: `NSMT/research_notes/PAPER_DRAFT 도입근거 문헌 확인/citations_verified.md`
- 상태: **확인** = 서지 정보와 원문 문장을 모두 맞춤. **서지만** = 원문을 읽지 못함(403 / 초록 없음). 403이나 login 요구는 우회하지 않았다.
- "쓰임" 열은 이 절에서 그 문헌을 쓰는 범위다. 원문이 받치지 않는 쓰임은 고쳤다(아래 "고친 쓰임").

| ID | 문헌 | 상태 | 쓰임 |
|---|---|---|---|
| R1 | Zeng, Chen, Zhang, Xu. Are Transformers Effective for Time Series Forecasting? AAAI 2023. [doi](https://doi.org/10.1609/aaai.v37i9.26317) | 확인 | 순서 불변 self-attention 때문에 시간 정보 손실이 불가피하다는 비판(그들의 표현으로 인용) |
| R2 | Nie et al. A Time Series is Worth 64 Words (PatchTST). ICLR 2023. [OpenReview](https://openreview.net/forum?id=Jbdc0vTOcol) | 확인 | subseries patch를 token으로 |
| R3 | Vaswani et al. Attention Is All You Need. NeurIPS 2017. [arXiv](https://arxiv.org/abs/1706.03762) | 확인 | 순서를 쓰려면 위치 정보를 넣어야 함; query · key · value |
| R4 | Bahdanau, Cho, Bengio. Neural Machine Translation by Jointly Learning to Align and Translate. ICLR 2015. [arXiv](https://arxiv.org/abs/1409.0473) | 확인 | decoder의 직전 hidden state가 annotation score를 정함 ("query"는 후대 용어) |
| R5 | Qin et al. A Dual-Stage Attention-Based Recurrent Neural Network for Time Series Prediction (DA-RNN). IJCAI 2017. [doi](https://doi.org/10.24963/ijcai.2017/366) | 확인 | encoder 직전 state로 입력 series 가중, decoder state로 시간 attention |
| R6 | Wang, Ma, Liu, Tang. R-Transformer. arXiv 1907.05572, 2019 (preprint). [arXiv](https://arxiv.org/abs/1907.05572) | 확인 | 국소 RNN이 position embedding 없이 순서 정보를 줌 |
| R7 | Zhou et al. Spikformer. ICLR 2023. [OpenReview](https://openreview.net/forum?id=frE4fUwz_h) | 확인 | spike-form Q · K · V, softmax 없음 |
| R8 | Yao et al. Spike-driven Transformer. NeurIPS 2023. [proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/ca0f5358dbadda74b3049711887e9ead-Abstract-Conference.html) | 확인 | spike-driven self-attention (membrane shortcut의 출처는 RE2) |
| R9 | Lv et al. Efficient and Effective Time-Series Forecasting with Spiking Neural Networks (SeqSNN). ICML 2024. [PMLR](https://proceedings.mlr.press/v235/lv24d.html) | 확인 | series와 SNN의 시간 축 정렬. series step 하나를 sub-step T_s개로 나눔 |
| R10 | Zhu, Zhao, Li, Eshraghian. SpikeGPT. TMLR 2024. [OpenReview](https://openreview.net/forum?id=gcf1anBL9e) | 확인 | token을 순서대로 흘려 넣음 |
| R11 | Lv et al. Toward Relative Positional Encoding in Spiking Transformers. NeurIPS 2025. [proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/6fdbdaf19f4f3f8e2e08aa87987e459c-Abstract-Conference.html) | 확인 | spike 표현의 positional encoding 어려움 |
| R12 | Murray et al. A hierarchy of intrinsic timescales across primate cortex. Nat. Neurosci. 2014. [doi](https://doi.org/10.1038/nn.3862) | 확인 | 피질 영역별 고유 시간척도 위계(측정) |
| R13 | Bernacchia, Seo, Lee, Wang. A reservoir of time constants for memory traces in cortical neurons. Nat. Neurosci. 2011. [doi](https://doi.org/10.1038/nn.2752) | 확인 | 보상 기억 흔적. neuron당 시간 상수 한두 개, neuron 전체로 수백 ms–수십 초 |
| R14 | Perez-Nieves, Leung, Dragotti, Goodman. Neural heterogeneity promotes robust learning. Nat. Commun. 2021. [doi](https://doi.org/10.1038/s41467-021-26022-3) | 확인 | 막전위 · synapse 시간 상수 이질성이 시간 과제 학습을 도움 |
| R15 | Zheng et al. Temporal dendritic heterogeneity … (DH-SNN). Nat. Commun. 2024. [doi](https://doi.org/10.1038/s41467-023-44614-z) | 확인 | branch별 시간척도 학습 |
| R16 | Mahto, Vo, Turek, Huth. Multi-timescale Representation Learning in LSTM Language Models. ICLR 2021. [OpenReview](https://openreview.net/forum?id=9ITXiTrAoT) | 확인 | 지수 함수 조합으로 power-law 감쇠; unit 시간척도 배정 |
| R17 | Mozer. Induction of Multiscale Temporal Structure. NIPS 4 (1991). [proceedings](https://proceedings.neurips.cc/paper_files/paper/1991/hash/53fde96fcc4b4ce72d7739202324cd49-Abstract.html) | 확인 | 서로 다른 시간 상수의 hidden unit |
| R18 | Tallec, Ollivier. Can recurrent neural networks warp time? ICLR 2018. [arXiv](https://arxiv.org/abs/1804.11188) | 확인 | 자료 시간척도 범위에 맞춘 gate 초기화 |
| R19 | Gu, Gupta, Goel, Ré. On the Parameterization and Initialization of Diagonal State Space Models (S4D). NeurIPS 2022. [arXiv](https://arxiv.org/abs/2206.11893) | 확인 | channel별 Δ를 log-uniform으로 뽑아 시간척도를 퍼뜨림 (decay 실수부는 공통) |
| R20 | Orvieto et al. Resurrecting Recurrent Neural Networks for Long Sequences (LRU). ICML 2023. [PMLR](https://proceedings.mlr.press/v202/orvieto23a.html) | 확인 | 고유값을 1 근처 고리에 퍼뜨린 초기화 → 긴 상호작용 |
| R21 | Fang et al. Incorporating Learnable Membrane Time Constant … (PLIF). ICCV 2021. [doi](https://doi.org/10.1109/ICCV48922.2021.00266) | 확인 | 학습되는 막 시간 상수 (C4의 learnable τ 대조) |
| R22 | Teka, Marinov, Santamaria. Neuronal spike timing adaptation described with a fractional leaky integrate-and-fire model. PLoS Comput. Biol. 2014. [doi](https://doi.org/10.1371/journal.pcbi.1003526) | 확인 | fractional LIF의 power-law 기억 |
| R23 | Hasson, Chen, Honey. Hierarchical process memory. Trends Cogn. Sci. 2015. [doi](https://doi.org/10.1016/j.tics.2015.04.006) | 확인 | 기억은 처리 회로에 내재하고 여러 시간척도로 펼쳐짐 |
| R24 | Chaudhuri et al. A Large-Scale Circuit Mechanism for Hierarchical Dynamical Processing in the Primate Cortex. Neuron 2015. [doi](https://doi.org/10.1016/j.neuron.2015.09.008) | 확인 | 연결 자료 기반 model에서 시간척도 위계가 나타남 |
| R25 | Summerfield et al. Orienting Attention Based on Long-Term Memory Experience. Neuron 2006. [doi](https://doi.org/10.1016/j.neuron.2006.01.021) | 확인 | 장기 기억이 공간 attention을 이끎 |
| R26 | Chun, Jiang. Contextual Cueing. Cogn. Psychol. 1998. [doi](https://doi.org/10.1006/cogp.1998.0681) | 확인 | 암묵 학습된 문맥이 attention을 이끎 |
| R27 | Desimone, Duncan. Neural Mechanisms of Selective Visual Attention. Annu. Rev. Neurosci. 1995. [doi](https://doi.org/10.1146/annurev.ne.18.030195.001205) | **서지만** | biased competition의 통상 출처. 문장 근거는 RE3로 받침 |
| R28 | McClelland, McNaughton, O'Reilly. Why there are complementary learning systems … Psychol. Rev. 1995. [doi](https://doi.org/10.1037/0033-295X.102.3.419) | 확인 | 느린 neocortex · 빠른 hippocampus |
| R29 | Guo et al. Reducing Information Loss for Spiking Neural Networks. ECCV 2022 (저자 9명). [doi](https://doi.org/10.1007/978-3-031-20083-0_3) | 확인 | 막전위를 0 / 1 spike로 양자화할 때의 정보 손실 |
| R30 | Gerstner, Kistler, Naud, Paninski. Neuronal Dynamics. Cambridge Univ. Press 2014. [online](https://neuronaldynamics.epfl.ch/online/Ch1.S3.html) | 확인 | 막전위는 leaky integrator, 입력이 없으면 지수 감쇠 |
| R31 | Maass. Networks of spiking neurons: the third generation of neural network models. Neural Networks 1997. [doi](https://doi.org/10.1016/S0893-6080(97)00011-7) | **서지만** | 이 절에서는 쓰지 않음 |
| R32 | Lim, Zohren. Time-series forecasting with deep learning: a survey. Phil. Trans. R. Soc. A 2021. [doi](https://doi.org/10.1098/rsta.2020.0209) | 확인 | (쓸 때) 예측 model은 과거 정보를 잠재 표현에 담고, 구조마다 시간 정보를 넣는 방식이 다름 |
| RE1 | Yun et al. Are Transformers universal approximators of sequence-to-sequence functions? ICLR 2020. [OpenReview](https://openreview.net/forum?id=ByxRM0Ntvr) | 확인 | Transformer block은 permutation-equivariant (증명) |
| RE2 | Hu, Deng, Wu, Yao, Li. Advancing Spiking Neural Networks Toward Deep Residual Learning (MS-ResNet). IEEE TNNLS 2025. [doi](https://doi.org/10.1109/TNNLS.2024.3355393) | 확인 | membrane shortcut의 출처 (2.1 표의 출처 표기를 고칠 때 씀) |
| RE3 | Desimone. Visual attention mediated by biased competition in extrastriate visual cortex. Phil. Trans. R. Soc. B 1998. [doi](https://doi.org/10.1098/rstb.1998.0280) | 확인 | 경쟁 입력의 선택이 top-down으로 편향되며, 그 출처가 working memory일 수 있음 |
| RE4 | Hutchinson, Turk-Browne. Memory-guided attention: control from multiple memory systems. Trends Cogn. Sci. 2012. [doi](https://doi.org/10.1016/j.tics.2012.10.003) | 확인 | memory-guided attention 정리 |

- **고친 쓰임 (확인 결과).**
  - R19 S4D는 decay(실수부)를 상태마다 퍼뜨리지 않는다. 퍼뜨리는 것은 주파수와 channel별 Δ다. "decay를 넓게 퍼뜨린 초기화"의 근거는 R20(LRU)이다.
  - R9 SeqSNN의 정렬은 series step 하나를 sub-step T_s개로 나눈다. "step 하나에 step 하나"의 선례로 쓰지 않는다.
  - R13은 보상 기억 흔적이다. 넓은 분포는 neuron 사이의 분포다.
  - R24는 model 연구다. 측정된 위계는 R12로 인용한다.
  - R1의 "permutation-invariant"는 Zeng 외의 표현이다. 우리 목소리로는 permutation-equivariant라고 쓰고 RE1을 붙인다.
- **서지 정정.**
  - R10 SpikeGPT는 TMLR 2024다(arXiv는 2023).
  - R6은 학회 논문이 아니라 arXiv preprint다.
  - R17은 NIPS 4(1991; 인쇄본 1992)다.
  - R29의 ECCV판 저자는 9명이다.
- **2.1 표 정정 후보(이번에 고치지 않음).** "membrane shortcut 자체는 Spike-driven Transformer(Yao et al., NeurIPS 2023)에 선례가 있다"는 원출처 MS-ResNet(RE2)을 함께 적어야 한다. 2.1은 기준 model 정의라 다음 정리 때 고친다.

**(나) 재조사 보고서에서 확인한 문헌 (2026-12-16–17, 감사 AB · AE 검토).** 출처와 확인 범위는 `NSMT/reports/기여별 데이터셋 감사 반영 재조사.md`를 따른다.
- **C-a 선행:**
  - SeqSNN §3.3 (= R9)
  - SpikeGPT §3.4 (= R10)
  - sEMG online spiking transformer ([arXiv 2303.11860](https://arxiv.org/html/2303.11860))
  - SpikeLite ([arXiv 2609.35097](https://arxiv.org/html/2609.35097))
  - SpikeWeave ([OpenReview](https://openreview.net/forum?id=NzTRW1A1Js), ICLR 2027 Submission41322, 심사 중; 초록 + 저자 공개 comment 11건을 공개 API로 확인(2026-12-17), PDF 미열람; `NSMT/research_notes/SpikeWeave 공개 기록 확인/spikeweave_public_record.md`). C-b · C-c 목록에도 해당한다.
- **C-b 선행:**
  - PMSN §IV–V ([arXiv 2408.14917v2](https://arxiv.org/html/2408.14917v2))
  - DH-SNN (= R15)
  - SpikeLite
  - Mega ([arXiv 2209.10655](https://arxiv.org/html/2209.10655))
  - 다중 해상도: Pathformer ([arXiv 2402.05956](https://arxiv.org/abs/2402.05956)), MTST ([PMLR v238](https://proceedings.mlr.press/v238/zhang24l.html))
  - Patch Attention Wisely ([arXiv 2611.08160](https://arxiv.org/abs/2611.08160))
- **C-c 선행:**
  - MASSANet (ICONIP 2026, LNCS; [doi](https://doi.org/10.1007/978-981-92-8122-0_16); 서지는 조정자 확인, 초록은 감사 AE 보고(간접); 2026-12-17 현재 전문 미확보 — 유료, 사용자도 접근 불가(12-17). 비교 문장은 초록이 말하는 범위만 쓴다)
  - SEDformer §4.3.1 ([arXiv 2602.02230v2](https://arxiv.org/html/2602.02230v2))
  - TIM Eq. 7 ([arXiv 2401.11687](https://arxiv.org/html/2401.11687v3))
  - TDFormer Eqs. 15–17 ([arXiv 2505.15840](https://arxiv.org/html/2505.15840))
  - Spikformer Eq. 14 (= R7)
  - Mega
  - Sci. Sin. Inf. 2026 "Spiking transformer with membrane spatio-temporal attention" ([doi](https://doi.org/10.1360/ssi-2025-0376); 서지 확인; 2026-12-17 현재 전문 미확보 — 유료, 사용자도 접근 불가(12-17). 서지 수준)
- **시간 처리 문제 제기:** TIM, NSA §3.2 ([arXiv 2505.22035](https://arxiv.org/pdf/2505.22035#page=6))
- **protocol:**
  - Memory in Deep Time-Series Models §§10–11 ([arXiv 2609.06006](https://arxiv.org/pdf/2609.06006))
  - EBES §5.2.3 ([arXiv 2410.03399v2](https://arxiv.org/html/2410.03399v2))
- **제출 전에 읽어야 할 열린 novelty 위험:** MASSANet 전문, SpikeWeave 전문, Sci. Sin. Inf. 2026.
  - (v0.3.34) SpikeWeave: PDF는 browser로 열릴 수 있다(사용자 확인 요청). 저자 comment 범위에서는 C-a 정렬이 겹치고, C-b는 부분적으로 겹치며, C-c는 겹침이 낮다(1A.2–1A.4).
  - (v0.3.34) MASSANet, Sci. Sin. Inf. 2026: 2026-12-17 현재 전문 미확보(유료, 사용자도 접근 불가 12-17). MASSANet은 서지 직접 확인 · 초록 간접 확인, Sci. Sin. Inf.는 서지 확인 수준으로 인용하고, 그 범위를 넘는 차이를 주장하지 않는다.

---

## 2. 기준 model 정의 (paper model)

**이름 (가칭):** NSMT-v2. 문서명의 "POP_LIF_MEM_QUERY"는 population LIF Neocortex + membrane query를 뜻한다. 이름은 미정이다.

### 2.1 구조 (code에서 확인; log 2026-12-09 19:40 항목)

| 부분 | NSMT preprint | 이 논문 (현재) |
|---|---|---|
| hippocampus | spiking attention, T_h = 4 반복, IAND residual | 같다 (IAND x·(1 − f(x))) |
| Neocortex neuron | LIF | **population LIF**: reset 없는 LIF branch 4개(τ 4 / 8 / 16 / 32 token) + reset 있는 LIF soma(τ 2), 섞는 weight 학습(초기 0.5) |
| Neocortex residual | 없음 (SpikingMLP 쌓기) | **membrane shortcut**: u ← u + BN(W s), s = neuron(u). 층마다 학습되는 Linear(W)에는 앞 neuron의 0/1 spike가 들어가고, 실수값 stream u는 층 사이로 그대로 전달된다(v0.3.14 정정: "다음 layer는 0/1 spike만 받는다"는 부정확했다). shortcut은 층 방향 연결이고 token 사이 기억은 neuron state에 있다. membrane shortcut 자체는 Spike-driven Transformer(Yao et al., NeurIPS 2023)에 선례가 있다 |
| Neocortex 시간 축 | T = N (token t = time step t) | 같다 |
| Neocortex → hippocampus | X_neoᵀ ⊙ X^h를 key / value로 | **soma의 reset 전 membrane(memd)을 BN만 거쳐 cross-attention query로** (q_linear, query LIF 없음) |
| positional encoding | 없음 | 없음 (`ssa_pe 0`) |
| 보조 손실 | DCT 저주파 복원 (α, keep_ratio dataset마다) | **없음** (`aux_alpha 0`) |
| 모든 spiking neuron | spikingjelly LIF | LIF (SpikeDE 구현, `--neuron_all lif`) |

### 2.2 과제별 최종 설정

| 과제 | 설정 | 상태 |
|---|---|---|
| 예측 (ETT) | 입력 96, patch 8 / stride 4 (token 24), end-to-end, head weight decay 10 + head dropout 0.1. dataset별 emb / head / lr은 runner 값 | **확정** (log 2026-12-08 17:35 사용자 결정; dropout 0.1은 test로 고른 값) |
| 분류 (MIT-BIH, Sleep-EDF) | 지금 근거는 patch 32 / stride 16, MIT-BIH lr 0.01, 30 epoch cosine. ETT 설정의 두 요소(head wd 10 + dropout 0.1, patch 8 / stride 4)는 MIT-BIH에서 둘 다 기준보다 낮아 채택하지 않음 [N28]. 둘을 함께 넣은 (A)+(B)도 채택하지 않음 [N29]. ETT와 step당 세기를 맞춘 약한 head 정규화(wd 0.5 / 1 + dropout 0.1, patch 32)도 채택하지 않음 [N32]. head dropout 0.1만, head wd 0.5만, head wd 1만도 각각 채택하지 않음 [N36]. 후보는 지금 기준(patch 32 / stride 16, recipe 없음) | **미확정** (최종 설정으로 다시 돌릴지 정해야 함) |
| 이상 탐지 (SMD / MSL / SMAP / PSM) | 학습 상한(NSMT 값 vs 10) 미정. ETT recipe는 AD에 채택하지 않음 [N16], [N25]. aux(accumulation, NSMT)는 정확도 효과 없음 [N25], [N27]. NSMT 상한에서 Spikformer(DE)와 AUC-PR 같음, PA-F1 낮음 [N26] | **미확정** |

---

## 3. 주장 목록 (claim register)

| ID | 짧은 이름 | 상태 | 등급 | 핵심 근거 | 남은 실험 |
|---|---|---|---|---|---|
| T0 | 전체 주장 | partial | C | C1–C6 | E4, E5 |
| C1 | token 시간 축 spiking memory | partial (담음·씀 supported, 정확도 이득 not shown) | B (담음·씀) / C (이득) | N19, N20, N21, N22, N06, N07, N08, N09, N34, N37, N38, N39, N41, N42, N43, N45, N46, N47, N48, N51, N52, N53, N54, N55, N56, N57, N58, N59, N64, N70, N71 | E4; E16 · E17 완료 [N58]; task 교체 첫 관문 E18 완료 [N59] (history utility 실패 → (라)); E26 완료 [N70] (고정 weight E18 F: 경계 state 제거 · blank prefix에서 test MSE 감소, donor는 query 접근만; 접근 ≠ 효용, 등급 그대로) E30 완료 [N71] (직접 query 경로 대 spike Q / spike Q·K routing: 정확도 차이 불명확, 등급 그대로) |
| C2 | CLS = spiking 시간의 두 쓰임 | partial | B | N03, N04, N06, N19, N20, N24, N40 | E11 (제안) |
| C3 | 문맥 길이에 따라 커지는 Neocortex 기여 | partial (입력 336, 4 dataset 평균 supported; ETTh2 / ETTm2만 not supported; 입력 720 성립 안 함) | C (입력 336, 4 dataset 평균; E2는 12쌍 중 6쌍이 등록 전에 본 결과라 집계) / not supported (ETTh2 / ETTm2만; E1) | N04, N05, N24, N30, N31, N38, N40 | E9 (제안); 철회 권고: log 2026-12-10 19:48, 23:11, 2026-12-11 19:12; 사용자 결정 대기 |
| C4 | 다중 시간척도 population neuron | partial | C | N11, N12, N44, N49, N63, N66, N70 | E4; E24 screen 완료 [N66]; E26 완료 [N70] (τ4 absolute window gain 비중이 초기 · 학습 모두 최대, 최대 변화 0.049 / 0.053; 고정 weight 억제는 τ4 상대 손해 큼; 이질 τ 필요성 주장 제한, 등급 그대로) |
| C5 | pre-reset membrane query (v0.3.19: 이름 정정, 이전 'sub-threshold membrane query') | partial | C | N10, N38, N39, N44, N50, N57, N58, N59, N62, N64, N66, N71 | E4; E16 완료 [N58]; E18 F − L [N59]; E21 완료 [N64]; E24 screen 완료 [N66]; E30 완료 [N71] (graded 직접 query의 정확도 우위 5 seed에서도 미확립; 차이는 parameter 147,456개 · 추정 energy 0.89×; 등급 그대로) |
| C6 | 저전력 + 과제 범용 | partial (예측 supported, AD는 Spikformer(DE) 대비 이점 없음) | A (예측) / C (분류) / D (AD) | N01, N02, N06, N16, N18, N25, N26, N27, N57, N60 | E4, E5; MIT-BIH 6 token VAL=0 확인 (제안) |
| C7 | 기억 주장을 반증하는 절차 (분석 기여) | partial | B | N09, N15, N16, N20, N21, N22, N27, N64, N69, N70 | E21 완료 [N64] (접근 측정); E29 완료 [N69] (합성 과제의 진단 방향 민감도, 등급 그대로); E26 완료 [N70] (접근 · 오차 · 재학습을 분리한 고정 weight 개입 사례, 등급 그대로) |

### C1. Time-as-token spiking memory

**문장 (v1, 2026-12-09)**
> We show that the intrinsic dynamics of spiking neurons can act as the sequence memory of a spiking Transformer. By aligning the neuronal time axis with the token axis (T = N), a neocortical pathway integrates the patch sequence into its membrane potentials in a single pass, providing an order-aware context without positional encoding at a cost linear in the number of tokens.

- **주장하는 것:** Neocortex가 token 순서와 과거 token을 실제로 담고, model이 그것을 쓴다.
- **근거 (최종 설정, 사전 등록; v0.2):**
  - [N22] 담는다: 고정된 Neocortex state에서 2–4 token 전 원 token이 입력보다 훨씬 잘 읽히고(12쌍 모두), 같은 weight에서 기억만 끄면 입력 수준으로 떨어진다. 기억 범위 4 token.
    - 이 4 token은 "2..d의 모든 lag에서 연속 통과"라는 사전 규칙의 값이다. 기억의 상한이 아니다(d = 8, 16, 20에서도 shown) [N22]. 입력 96에서 20 token 넘어서는 재지 않았다(log 2026-12-10 23:11).
  - [N21] 쓴다: test 때 Neocortex 순서를 섞거나 기억을 끄면 12 run 모두 오차가 커진다("relies").
  - [N19] 그러나 순서 없이 / 기억 없이 다시 학습한 대조는 두 dataset 평균에서 정확도가 같다(이득 not shown).
  - [N20] dataset별로는 ETTh1에서만 순서 이득이 뚜렷하다.
- **근거 (구 설정):**
  - [N06] MIT-BIH: 순서를 섞어 다시 학습한 대조가 뚜렷하게 낮다(better). test 때 순서를 섞으면 크게 떨어진다.
  - [N07] Sleep-EDF: test 때 순서를 섞으면 5 fold 모두 떨어진다. 다시 학습한 대조는 뚜렷한 차이가 없다.
  - [N08] ETT(구 설정): 순서 이득은 채택 기준만 넘었다(ETTm1이 만든 이득).
  - [N09] head가 순서를 볼 수 없게 막으면 Neocortex가 순서를 실어 나르는 몫이 뚜렷하다.
- **근거 (최종 설정, 학습 없는 대조, 사전 등록; v0.3.9):**
  - [N34] 담는 과거의 대부분은 학습 전부터 있다: 같은 seed의 학습 안 한 weight에서도 2–4 token 전 원 token이 현재 token보다 훨씬 잘 읽히고(12 / 12), 그 몫은 token 사이 state를 끊으면 사라진다. 학습은 2–3 token 전에서 조금 더 늘린다(+0.07 / +0.05, 12 / 12). 즉 "담는다"는 주로 LIF 동역학(구조)의 성질이다.
    - 한계: ETTh1 / ETTm1, 입력 96만. BatchNorm 통계를 다시 잰 것은 설계 선택이다(기본 통계 변형도 비슷하다). "쓴다"와 "정확도 이득"과는 별개다.
  - [N37] "담는 과거"를 지워도 "쓴다"는 직접 보이지 않는다: probe가 2–4 token 전 원 token을 읽는 방향을 test 때 query에서 지우면 다시 맞춘 probe도 과거를 거의 못 읽는다(R² ≈ 0). 그래도 test 오차 증가는 같은 수의 무작위 방향을 지운 것과 사전 기준만큼 다르지 않다(not shown). ETTh1에서는 지워도 오차가 거의 늘지 않고(무작위보다 작음), ETTm1에서는 늘지만 현재 token 방향을 지워도 거의 같은 만큼 는다.
    - 한계: ETTm1에서는 과거 token과 현재 token 정보가 크게 겹치고, 지운 방향이 무작위 방향보다 원래 state 분산을 4–5배 더 담는다. 그래서 "과거 내용" 몫과 "분산이 큰 방향" 몫을 나눌 수 없다. 선형으로 읽히는 정보만 지운다. 입력 96만. dataset별 수치는 등록하지 않은 보고다.
- **근거 (분류 후보 설정, 학습 없는 측정; v0.3.6):**
  - [N33] MIT-BIH(patch 32 / stride 16, token 11개): Neocortex가 넘기는 spike의 발화율은 낮지만, test 때 그 spike의 sample별 내용을 지우면 3 seed 모두 크게 떨어진다. query stream 변동의 대부분이 spike에서 온다. "쓴다"의 분류 근거다.
    - 한계: 바꾼 spike는 학습 때 없던 입력이라 drop에 분포 이동의 몫이 섞인다. 정확도 이득의 근거가 아니다.
- **근거 (분류 후보 설정, 학습 없는 probe, 사전 등록; v0.3.16):**
  - [N42] MIT-BIH에서도 담는다: token 위치를 읽어서는 점수가 나지 않는 위치별 probe에서, 2–4 token 전 token이 현재 token보다 훨씬 잘 읽히고(3 / 3), 기억을 끊으면(같은 weight든 재학습이든) 현재 token 수준으로 떨어진다. 목록의 가장 먼 lag(10 token 전)까지 통과한다. 그 대부분은 학습 안 한 weight에도 있고, 학습이 조금 늘린다(3 / 3). test 때 기억을 끄면 macro-F1이 크게 떨어진다(relies).
  - [N43] 담는 과거를 지우면 같은 분산의 무작위 방향을 지운 것보다 더 떨어진다(사전 기준 shown, 3 / 3). "담는다"와 "쓴다"를 직접 잇는 첫 근거다.
    - 한계: 약하다. seed 하나는 차이가 사실상 0이고, 방향 수를 64로 늘린 보고 행에서는 not shown이다. 하락의 대부분은 과거 내용이 아니라 분산이 큰 방향을 지운 몫이다. 설계(위치별 방향)와 예상을 seed 42 smoke 뒤에 정했고 그 seed가 가장 큰 차이를 냈다. 정확도 이득의 근거가 아니다 [N39].
- **근거 (과거 내용 vs 위치 신호, 학습 없음, 사전 등록; v0.3.18):**
  - [N45] 기준 model은 두 과제 모두 test 때 query가 자기 sample의 과거와 맞기를 요구한다: 위치(지난 token 수)는 그대로 두고 과거만 다른 sample의 것으로 바꾸면 MIT-BIH와 ETT 모두 사전 기준 이상 나빠진다(3 / 3, 12 / 12). ETTh1은 작다.
  - [N45], [N46] "기억의 몫이 token 수(충전 곡선) 위치 신호"라는 설명은 약하다: 위치별 평균 profile을 되돌리면 MIT-BIH 기억 끄기 하락의 절반이 돌아오지만(등록 판정 shown, 경계), 그 대부분은 위치와 무관한 평균 수준이고 위치에 따라 바뀌는 부분은 12 %만 되돌린다(사후). ETT에서는 평균 profile이 돕지 않는다. 첫 token으로 branch를 채워 충전 곡선을 없앤 model(fill)도 정확도가 뚜렷이 다르지 않고 [N44], MIT-BIH에서 자기 과거 내용에 전부 기댄다.
  - 한계: 과거 바꾸기는 과거–현재 연속성도 깬다(민감도이지 과거 내용만의 인과적 몫이 아님). 기준 model의 기억 끄기는 query 크기를 5–6배 줄여 "과거 없음"과 "크기 변화"가 섞인다. 정확도 이득의 근거가 아니다. ETT fill model은 test 때 Neocortex 과거에 거의 기대지 않는데도 정확도가 같다(ETT에서 기억이 필요하지 않다는 기존 결과 [N19]와 맞음).
- **근거 (과거 → 뒤 표현 개입, fill의 위치 구조; 학습 없음, 사전 등록; v0.3.20):**
  - [N48] model 안의 인과 영향(경로 개입): MIT-BIH에서 과거 원신호 한 구간만 바꾸면(뒤 원신호와 hippocampus 입력은 그대로) 바뀌지 않은 뒤 token의 Neocortex 출력이 바뀌고(3 / 3), token 사이 state 전달을 끄면 그 변화는 정확히 0이다. 뒤 표현에서 나온 query만 바꿔도 logit과 일부 예측이 바뀐다(3 / 3). [N45]의 과거 바꾸기와 달리 뒤 표현 변화에 patch 겹침 불일치가 필요 없다.
  - (v0.3.33) [N64] K/V · bias · BN 통계 · 현재 patch를 고정하고 query 크기를 head별로 맞춰도, 과거 구간 하나의 변화가 뒤 patch의 key 사이 상대 score와 일부 예측을 바꾼다(seed 5개, bias 끔 · 켬 모두). 같은 각도의 무작위 회전이 정답 margin을 더 낮췄으므로(4 / 5), 정답에 유리한 선택이나 "쓸모 있는 기억"의 근거는 아니다.
    - 한계: 다른 sample의 변화량을 넣은 대조도 비슷한 크기의 logit 변화와 margin 감소를 내므로 자기 과거 특이성은 주장하지 않는다. 학습 전 network에도 상당한 전달이 있고, 학습 전후 순위는 척도(자기 spread로 나눈 값 / 절대값)와 개입 종류에 따라 바뀐다. ETT에서는 뒤 표현과 예측 vector는 바뀌지만 source 평균 예측오차 변화가 작고 부호가 섞인다(수치만). 정확도 이득이나 유용한 장기 기억의 근거가 아니다. 크기를 맞춘 무작위 방향 대조, ±bump 짝 대조는 not run(Codex 결과 감사 H, log 2026-12-13 17:55 4절).
  - [N47] fill model에서 위치 구조가 줄어든 이유: 같은 checkpoint(parameter와 BatchNorm 고정)에서 branch 시작만 0에서 첫 token으로 바꾸면 두 weight 모두 위치의 ridge 선형 해독이 크게 낮아진다. 그래서 학습된 checkpoint 차이만으로 설명하는 단순 가설은 지지되지 않는다. MIT-BIH에서 낮아진 위치 분산 몫은 주로 위치 안 분산 증가와 함께 나타났고, 고정 전류 재생에서는 느린 branch에 남는 sample별 첫 token 잔여가 그 분산을 만든다. 위치 정보는 여전히 선형으로 해독된다(우연보다 높음). 출력의 위치 해독에는 입력의 위치별 차이(beat 정렬, 뒤쪽 0)도 들어 있어, 그 전부를 충전 곡선의 몫으로 읽지 않는다.
    - 한계: 교환 칸은 학습 때 보지 않은 상태다. 선형 probe만 썼다(정보량, 비선형 해독 not run). ETT에서는 위치 사이 분산도 크게 올라 같은 결론이 아니다(수치만).
- **근거 (E14 학습, 사전 등록; v0.3.23):**
  - [N53] 대표 ablation: MIT-BIH(분류 후보 설정)에서 기준 model은 순서를 섞어 읽는 대조, token마다 따로 입력을 4번 반복하는 대조(T = N 대조), Neocortex를 뺀 대조보다 뚜렷하게 낫다(두 판정 모두 통과). 기억 없는 대조와의 차이는 채택 기준만 통과한다(뚜렷한 차이 아님). ETT에서는 네 대조 모두 뚜렷한 차이가 없고, Neocortex를 뺀 대조와의 차이만 채택 기준을 통과한다.
    - 한계: Neocortex를 뺀 대조는 state 전달과 함께 층 깊이와 비선형 변환도 뺀다. 순서 / T = N 대조 대비 이득은 기억(state 전달)만의 몫이 아니다(기억 gap은 뚜렷하지 않다). 아이디어 B(보조 재구성 loss)는 채택하지 않았고, 그 model에서 T = N gap이 줄어든 것은 전체 성능 하락과 대조 성능 상승이 함께 만든 결과다.
  - [N51] relative position bias와의 관계: MIT-BIH 결과는 Neocortex와 bias의 task benefit이 부분적으로 겹친다는 해석과 일치한다. 각각은 혼자 있을 때 뚜렷하게 돕고, 함께 있으면 한쪽이 더하는 몫이 뚜렷하지 않다. ETT에서는 bias의 이득이 확인되지 않아 판단할 수 없다.
    - 한계: 상호작용의 문턱 충족은 seed 하나에 기댄다(사후 민감도). 같은 정보 / 같은 기전이라거나 Neocortex가 PE를 대체한다고 쓰지 않는다. test 때 bias를 빼면 전체 model의 손해가 가장 작다는 진단은 기전 겹침의 독립 증거가 아니다.
  - [N52] token 수(MIT-BIH, validation 단계): patch 8(46 token)에서 생긴 하락은 같은 46 끝점에서 token마다 32-sample 문맥을 주면 회복된다. attention scale 보정으로는 회복되지 않았다. 46 끝점 구성에서는 Neocortex를 뺀 gap이 11 token보다 컸다(validation). 저장 protocol(test) 재학습에서는 이 label이 확인되지 않았다 [N54].
    - 한계: 문맥 길이와 함께 padding, 입력 중복, embedding, parameter 수, 연산량이 바뀌어 주된 원인을 확정하지 못한다. energy가 기준의 4배 이상이라 채택 대상이 아니다. 상호작용은 seed 하나에 민감하다(사후).
  - [N54] token 수(MIT-BIH, 저장 protocol test 재학습): 46 끝점 + 32-sample 문맥 model은 11 token model과 뚜렷한 차이가 없다(채택 기준 미달, energy 4.21배; 같음을 보인 것은 아님). 46 끝점에서 Neocortex를 뺀 gap은 뚜렷하지 않고, 11 token gap과의 상호작용도 등록 기준을 충족하지 않았다. 그래서 token을 늘릴 때 Neocortex 기여가 커지는 것을 확인하지 못했다(커지지 않음을 입증한 것은 아님). 기억 없는 대조와의 gap은 46에서 뚜렷하지만(seed 하나에 기댐) 11 token과의 상호작용은 기준 미충족이다.
    - 한계: validation 단계와 test 단계는 학습량, 평가 집합, 저장 비교 run(서로 다른 batch와 commit)이 달라 두 단계가 엇갈린 원인을 가를 수 없다. Neocortex의 11 token 근거(ablation, 과거 입력 개입)는 그 설정의 범위로만 쓴다. 많은 token에서의 기여나 token 수와 무관한 일반 법칙으로 넓히지 않는다.
  - [N55] token 끝점과 token당 sample(MIT-BIH, validation 단계): 같은 끝점에서 token당 sample 수(와 그에 따르는 overlap, padding)를 늘리면 정확도가 단계마다 오르고, 같은 sample 수에서 끝점 수를 늘려도 뚜렷한 평균 이득이 없다. patch 8의 하락은 token 수보다 token 하나가 보는 구간의 길이와 함께 간다. 32-sample을 유지하며 끝점을 늘린 설정은 energy 때문에 채택 기준 밖이다.
    - 한계: 단일 원인 식별이 아니다(overlap, padding, embedding 차원, 끝점 범위가 함께 바뀜). "no clear difference"는 token 수 효과가 없다는 증명이 아니다. validation fold 하나.
  - [N56] 24 끝점에서의 Neocortex gap(MIT-BIH, validation 단계): relative position bias가 없으면 8-sample token에서 세 gap(기억 없음, Neocortex 제거, 순서 섞기)이 모두 뚜렷하고 32-sample token에서보다 크다. bias를 켜면 8-sample token에서 순서 섞기 gap만 뚜렷하고 기억 없음 / Neocortex 제거 gap은 채택 기준만 통과하며, 32-sample token에서는 뚜렷한 gap이 없다. 등록된 방향 label은 "weak"다(구조 주장으로 넘어갈 근거 없음).
    - 한계: 조건 둘(8, 32 sample)뿐이라 단조 증가를 말할 수 없다. 순서 섞기 대조는 재학습 대조라 "틀린 history의 해로움"만을 재지 않는다. 8-sample token의 절대 정확도는 기준보다 뚜렷하게 낮다.
  - [N57] token 11개, seed 5개, relative position bias 끔 / 켬(MIT-BIH, 저장 protocol test): bias가 없으면 전체 model이 token별 반복, Neocortex 제거, Spikformer(DE) 대조보다 뚜렷하게 높고, 순서 섞기와 기억 없음 대조와의 차이는 채택 기준만 통과한다(순서 섞기 gap은 3 seed의 better에서 내려옴). bias를 켜면 다섯 gap 모두 not shown이고, 5-seed 평균으로 다섯 대조가 전체 model 이상이다. bias는 전체 model을 거의 바꾸지 않고 다섯 대조를 올린다(다섯 gap의 interaction 모두 음수, 넷이 등록 기준 충족).
    - 한계: "the tested relative position bias and the recurrent pathway exhibit partially overlapping task benefits"까지만 쓴다. bias는 query를 거치지 않는 value 혼합 경로도 만들기 때문에 "Neocortex가 주던 것이 위치 정보였다"로 좁힐 수 없다. dataset 하나, bias 종류 하나.
  - [N58] (E16 / E17, 사전 등록; v0.3.28) token 11개, seed 5개, relative position bias 끔 / 켬(MIT-BIH, 저장 protocol test): state를 전달하는 model은 어느 설정에서도 자기 기억 없음 대조보다 뚜렷하게 낫지 않다(bias 끔은 채택 기준만 통과). 같은 state를 뒤에 더하는 late fusion model도 자기 기억 없음 대조보다 뚜렷하게 낫지 않다. 기억 없음 membrane에 token별 학습 절대 위치 vector를 더한 대조(position-only)는 두 설정 모두 관측 평균이 state 전달 model보다 높고(seed 5개 중 4개), 그 차이는 등록 기준에 못 미친다. 위치 table만 더한 효과(position-only − 기억 없음)는 bias가 없을 때 뚜렷하다.
    - 쓸 수 있는 문장(Codex 결과 감사 V): "On this protocol, we did not establish an accuracy advantage of the state-carrying model over the memoryless model with learned absolute position. The observed mean differences favored the latter, but neither equivalence nor an upper bound on the benefit of carried state was established."
    - 한계: position-only 대조도 model 전체의 history / content 접근을 없앤 것이 아니다(query에 현재 token 내용, attention은 모든 token). not shown은 equivalence, non-inferiority, 효과의 상한이 아니다. state 전달 + 위치 table 조건이 없어 둘의 보완성은 모른다. 기억 없음 조작은 Neocortex spike도 거의 끈다(아래 v0.3.27 한계). 사후 대비(bias 효과가 state 전달 model과 position-only에서 작게 관측됨)는 "partially overlapping predictive functions"와 맞지만 같은 정보나 기전을 식별하지 않는다.
  - [N59] (E18, 사전 등록; v0.3.30) task 교체 첫 관문(ETTh2 H96, 입력 336 = prefix 240 + 최근 96, attention · query · head는 최근 24 token만, bias 켬): 등록한 Spikformer(DE)는 attention에 83 token을 다 주면 validation으로 고른 checkpoint에서 test MSE가 뚜렷하게 낮다(stage A 통과, 채택 기준 below). Neocortex가 prefix를 읽고 state를 최근 구간까지 들고 오는 model은 따로 학습한 경계 reset 대조와 기억 없음 + 학습 위치 대조보다 뚜렷하게 나쁘고(worse), 내용 없는 0 prefix와는 뚜렷한 차이가 없다. history utility 실패, 등록 label에 따라 (라).
    - 쓸 수 있는 문장(Codex 결과 감사 X): "The registered 83-token Spikformer(DE) configuration achieved lower test MSE than its 24-token counterpart. Under bounded attention, carrying the prefix through the Neocortex state failed the history-utility criterion and increased error relative to the boundary-reset control. Whether useful prefix information was retained in the state remains unresolved."
    - 한계: dataset · horizon · prefix 길이 · bias 설정 각 하나, 3 seed. stage A의 이득은 checkpoint 선택에 민감하다(마지막 epoch에서는 사라짐; 사후, [N59]). D83에는 BN 통계, 합산 길이, relative table 크기, 경계 간격이 함께 바뀐다. 경계 reset 대조는 prefix 계산을 건너뛰고 따로 학습한 model이다. 0 prefix도 경계 reset보다 나빠(보고 비교) 손해의 기제는 정하지 못했다(prefix 처리, 경계 state, 정규화, checkpoint 선택). state가 prefix 정보를 담는지는 재지 않았다.
- **한계:**
  - **정확도 이득을 주장하지 않는다.** 최종 설정 ETT 두 dataset 평균에서 순서 이득, 기억 이득 모두 not shown이다 [N19]. "쓴다"와 "필요하다"가 갈리는 과제는 ETT(최종 설정)와 Sleep이다.
  - [N51] MIT-BIH에서 relative position bias를 켠 Spikformer(DE)가 우리 model(bias 없음, bias 켬 모두)보다 3 seed 모두 높다(뚜렷한 차이는 아님). 문장의 "without positional encoding"을 PE가 있는 비교 대상보다 낫다는 뜻으로 쓰지 않는다(v0.3.23).
  - [N57] seed 5개에서도 같다: bias를 켠 Spikformer(DE)가 우리 model(bias 없음, bias 켬 모두)보다 5 seed 모두 높다(뚜렷한 차이 기준에는 못 미침). bias를 켠 대조(기억 없음, 순서 섞기, token별 반복, Neocortex 제거)도 평균이 전체 model 이상이다. "위치 정보를 넘어서는 기억의 정확도 이득"과 "bias가 불필요하다"는 주장하지 않는다(v0.3.26; 8-sample token에서는 전체 model도 bias로 뚜렷하게 오른다 [N56]).
  - (v0.3.27) **population Neocortex의 기억 없음 대조는 "기억만 없앤 대조"가 아니다.** token마다 0 state에서 한 step만 가면 Neocortex가 거의 발화하지 않는다. MIT-BIH 저장 run에서 Neocortex 발화율은 기억 없음 0.21–0.34 %, 전체 model 5.6–9.5 %다. 초기화 직후에는 Neocortex layer 입력 weight의 gradient가 0이고, 첫 step loss가 Neocortex 제거 대조와 같다. 이 문제는 이미 CinC(log 2026-11-03 08:57)에 기록되어 있었다. 그래서 "전체 − 기억 없음" gap([N53], [N54], [N56], [N57])을 "token 사이 state 전달만의 몫"으로 쓰지 않는다. Neocortex layer들이 계산에 참여하는 몫이 함께 들어 있다(log 2026-12-15 20:46 0절).
  - (v0.3.28) [N58] MIT-BIH token 11개에서 "과거 내용이 위치를 넘어 정확도를 높인다", "neuronal memory가 positional encoding을 대신한다", "state가 위치만 담는다"는 모두 쓰지 않는다. 기억 없음 + 학습 위치 대조의 관측 평균이 더 높았다(뚜렷한 차이 아님).
  - (v0.3.28) 문장 후보(Codex V, 주장 문장 교체는 사용자 결정 뒤 (라)에서): "Aligning neuronal updates with tokens produces within-window membrane states containing decodable past-token information. This representational property does not by itself establish predictive utility: on the preregistered 11-token MIT-BIH protocol, the state-carrying model did not establish an accuracy advantage over either its memoryless control or the memoryless learned-position control under either relative-position-bias setting." 쓰면 안 되는 문장: "Intrinsic neuronal dynamics replace positional encoding and provide superior sequence memory at linear cost."(linear cost는 현재 구현이 뒷받침하지 않음)
  - ETTh1의 이득 [N20]은 dataset별 보고이고, 사전 등록한 결정 규칙이 아니다.
  - 분류 근거 [N06], [N07]은 구 설정(patch 32 / stride 16, head regularization 없음)이다.
  - probe의 긴 lag는 주기성의 영향을 받는다(ETTh1 하루 = 6 token) [N22].
  - [N38] 입력 336에서는 기억 없는 대조보다 기억 있는 model이 뚜렷하게 낫다(보고 행; 사전 예상은 no clear difference였다). ETTh1이 크게 만든 값이고, 입력 336에서는 고른 checkpoint 대부분이 첫 epoch다. [N39] MIT-BIH에서 기억만의 몫(F − M)은 뚜렷하지 않다.
  - [N41] probe (b)는 dataset별로 갈린다(등록하지 않은 보고). ETTm1: 지운 방향이 state 분산의 절반을 차지하는 느린 성분이고, 현재 token 방향을 지워도 같은 만큼 오차가 는다("과거를 써서"와 "현재를 써서"를 가를 수 없다). ETTh1: 지운 분산이 무작위와 거의 같은데도 과거 방향을 지우면 오차가 늘지 않는다. 그런데 state를 끄면 오차가 는다. model이 쓰는 것이 선형으로 읽히는 과거 내용이 아닐 수 있다(위치 신호 가설, 미검증).
  - Codex 감사(log 2026-12-11 19:12 3절): 문장은 "raw token"이 아니라 "normalized token", "query를 공급하는 membrane"으로 써야 한다. "LIF가 과거를 담는다"는 새 발견이 아니다(recurrent / reservoir 문헌). 학습 전 대조 [N34]는 "구조의 시간적 inductive bias를 정량화한 evidence"로 쓴다.
  - (v0.3.30) [N59] "Neuronal state extends the effective attention context beyond the attention window and improves forecasting."은 쓰지 않는다. 반대 방향의 "E18 proves that neuronal state cannot represent useful history."도 쓰지 않는다(Codex X).
  - (v0.3.30, Codex X P1) **문장 v1의 "at a cost linear in the number of tokens"는 현재 구현과 모순된다.** 이 구현의 population LIF(`PopulationFLIF`의 α = 1 경로)는 과거 증분을 다시 합산해 step T까지 T(T − 1) / 2항을 더한다(24 step 276항, 83 step 3,403항; log 2026-12-15 01:41에 내가 기록한 것과 같음). "without positional encoding"도 bias를 끈 설정에만 맞는다(E18은 bias 켬). (라)에서 문장을 고칠 때 뺀다. 그 전까지 이 문장을 인용하지 않는다.
- **남은 실험:** E4(분류 최종 설정). E6 완료 [N38], [N39]. E16 / E17 완료 [N58]. E18 완료 [N59](history utility 실패; 등록 규칙에 따라 seed 확장 · task 재교체 없이 (라)).

### C2. Complementary learning systems as two uses of spiking time

**문장 (v1)**
> We reinterpret complementary learning systems as two distinct uses of spiking time within one network: a fast hippocampal pathway that processes all tokens in parallel with a few repeated steps (T_h = 4) through spike-driven attention, and a slow neocortical pathway that integrates tokens sequentially and steers the fast pathway by supplying its attention queries.

- **근거:**
  - [N03] 최종 설정, 입력 96에서 Neocortex를 빼면 12쌍 중 10쌍이 나빠진다. 채택 기준은 통과, 뚜렷한 차이는 없다.
  - [N04] 입력 336에서는 better.
  - [N06] MIT-BIH에서 Spikformer(DE)보다 better.
- **한계:**
  - w/o model(Spikformer(DE))은 Neocortex와 함께 attention query 경로도 바뀐다. 그래서 "Neocortex만의 효과"라고 쓰지 않는다(log 2026-12-08 23:15 정정 2).
  - [N19] ETTh1 / ETTm1 × H96 / H720 12쌍에서는 Spikformer(DE) 대비 뚜렷한 차이가 없고 채택 기준도 MAE에서 못 미친다. [N20] ETTh1에서만 better다. [N03]의 기준 통과는 H720 4 dataset 기준이다.
  - [N24] 입력 336 H720에서 4 dataset 평균은 better이고 채택 기준도 통과한다. ETTh2 / ETTm2만 보면 뚜렷한 차이가 없고, ETTh2는 반대 방향이다.
  - [N40] 입력 336의 근거([N04], [N24])는 잠정이다: 입력 336에서는 validation이 checkpoint를 가려내지 못하고, model 사이 차이가 고른 시점과 겹친다.
  - Codex 감사(log 2026-12-11 19:12 3절): (i) 가장 분명한 차별성은 "누적 state가 병렬 spiking attention의 query를 정하는 비대칭 연결"(history-conditioned attention queries)이다. (ii) "두 경로가 각 단독 경로보다 낫다"는 지금 설정에서 근거가 없다(단독 경로 비교는 구 설정뿐이고, 거기서는 Neocortex 단독이 더 나빴다). (iii) "positional encoding을 대신한다"는 같은 설정의 positional encoding 켠 Spikformer(DE)와 비교해야 한다(구 MIT-BIH 설정에서 켜면 더 높았다). (iv) "빠른 spike + 느린 memory 경로"는 선례가 있다(Sun et al., Nat. Mach. Intell. 2026; Lv et al., ICML 2024의 Spike-RNN). (v) CLS는 "CLS-inspired architectural separation" 정도로 쓴다.
- **남은 실험:** E11(제안, 등록 전). E3 완료.

### C3. Context-length scaling of neocortical memory

**문장 (v1)**
> The contribution of the neocortical pathway grows with the context length, suggesting a route to long-context benefit that does not rely on enlarging the attention window.

- **근거:**
  - [N04] 입력 336에서 Neocortex 기여가 입력 96보다 크다(ETTh1 / ETTm1, G(336) grows).
  - [N24] 4 dataset 12쌍으로 넓혀도 입력 336에서 Neocortex를 빼면 뚜렷하게 나빠지고(better, 채택 기준 통과), 기여가 입력 96보다 크다(grows). 사전 등록한 E2 판정 "supported"다.
- **한계:**
  - [N24] ETTh2 / ETTm2만으로는 not supported다(사전 등록한 질문 E1). ETTh2는 반대 방향이다. 4 dataset 평균은 ETTh1 / ETTm1이 만든다.
  - [N05] 입력 720에서는 dataset마다 방향이 반대다. 입력 720은 두 model 모두 입력 96보다 MSE가 높다(full은 worse, w/o는 no clear difference).
  - [N24] 긴 입력(336)은 Neocortex가 없는 model에도 크게 도움이 된다(ETTh2 / ETTm2에서 두 model 모두 뚜렷하게 낮아진다). Neocortex 기여는 그 위에 얹히는 작은 차이다.
  - 문장 v1의 "grows with the context length"는 근거(입력 96 → 336, 4 dataset 평균)보다 넓다. 범위를 좁힐지는 사용자와 정한다.
  - **E2는 확인이 아니라 집계다(등급 C, v0.3.4).** 12쌍 중 ETTh1 / ETTm1 6쌍은 E2를 등록하기 전에 본 결과다(log 2026-12-10 19:48 3절, 23:11). 새 dataset만 본 E1은 not supported다.
  - [N30] 같은 checkpoint의 validation과 마지막 epoch에서는 방향이 반대다(사후). "선택된 checkpoint의 test 이득이 validation과 마지막 checkpoint에서 유지되지 않았다"까지만 말할 수 있다. checkpoint 선택이 원인이라고 단정하지 않는다.
  - [N31] 입력 96에서는 기억 없는 대조 M도 Spikformer(DE)보다 비슷한 만큼 낫다(사후). D와의 차이 일부는 기억이 아니라 query 경로 몫일 수 있다. 입력 336의 M은 아직 없다(not run).
  - "does not rely on enlarging the attention window"는 검증되지 않았다. 입력이 길면 token 수와 attention 행렬이 함께 커진다.
  - [N38] 원인 분리(E6, 사전 등록): 입력 336의 Neocortex 제거 차이는 query 인터페이스 몫이 아니다(인터페이스만 남긴 U는 Spikformer(DE)와 뚜렷한 차이 없고 점추정은 오히려 나쁨). 차이의 점추정은 Neocortex 동역학 몫(F − U)에 있다. 그러나 F − U는 12쌍 중 7쌍만 낮아 사전 규칙으로 no clear difference이고, 길이 변화도 no change다. 입력 336에서 고른 checkpoint 대부분이 첫 epoch다(F 10 / 12).
  - [N40] **입력 336의 근거 전체가 잠정이다(v0.3.14).** 입력 336에서는 validation L1이 첫 0.25–2 epoch에 최저를 찍고 이후 2–4 % 오르며, validation 최저값과 test MSE의 순위 상관이 dataset마다 부호가 다르다. ETTm1에서는 일찍 골라진 model일수록 test MSE가 낮고 마지막 epoch에서는 F와 Spikformer(DE)가 같다. ETTh2 / ETTm2는 모든 model이 약 1 epoch 안에 골라진다. "ETTh1 / ETTm1에서만"은 "Spikformer(DE)만 늦게 골라지는 dataset에서만"과 겹친다. 어느 쪽이 원인인지는 가를 수 없다(같은 학습량의 test 기록이 없다).
  - 문헌(log 2026-12-11 19:12 5절): ETTh1 / ETTm1이 주기성이 강하고 분포 이동이 작으며 입력 shuffle에 더 민감하다는 보고는 있다. 그러나 look-back 96 → 336의 개선이 ETTh1 / ETTm1에서 더 크다는 보고는 없다(공개된 표는 비슷하거나 반대).
- **남은 실험:** E9(제안, 등록 전). E3, E6 완료. 철회 권고(log 2026-12-11 19:12), 사용자 결정 대기.

### C4. Multi-timescale population neuron

**문장 (v1)**
> We introduce a population LIF neuron in which non-resetting dendritic branches with heterogeneous, fixed time constants (4–32 tokens) converge on a resetting soma, giving each unit a bank of short- to long-horizon traces. It performs on par with dendritic-heterogeneity SNNs (DH-SNN) and learnable-time-constant variants without their extra parameters, and remains active on short token sequences where DH-SNN with its official initialization fell silent.

- **근거:**
  - [N11] DH-SNN과 뚜렷한 차이가 없다. 공식 초기값의 DH는 ETT에서 대부분 발화하지 않았다.
  - [N12] learnable τ는 이득이 없어 채택하지 않았다.
  - [N44] branch τ를 연속 0.5–4(Euler 1.16–4.52)로 줄여도 ETT(입력 96, H720)와 MIT-BIH 모두 뚜렷한 차이가 없다(채택 기준 미달). "긴 τ가 필요하다"도 "짧은 τ가 낫다"도 지지되지 않는다(v0.3.18).
  - [N49] branch τ를 절반(2 / 4 / 8 / 16)으로 바꾸거나, 그 위에 층별 학습 offset(tanh로 ±1 안)을 더해도 ETT와 MIT-BIH 모두 뚜렷한 차이가 없다(채택 기준 미달). offset은 과제와 층에 따라 움직였다(MIT-BIH 마지막 층: 빠른 branch는 느리게, 가장 느린 branch는 빠르게; ETTm1 embedding: 빠른 branch가 더 빠르게). 사전 정의한 포화 기준에 닿은 branch는 1개다. 지금 고정값을 유지한다(v0.3.23).
- **보고 (E24, validation 단계 screen; v0.3.39):** [N66] 마지막 Neocortex 층의 query를 branch τ별 reset 없는 state로 나눠 읽거나(MQ-m), soma가 자기 block의 branch만 읽게 해도(MQ-s) MIT-BIH(bias 끔 / 켬)와 ETT(규칙 (b)) 여섯 읽기가 모두 no clear difference다. MQ-s는 MIT-BIH bias 끔에서 느슨한 screen bar 하나를 넘어 test 단계 확인 후보가 됐을 뿐이다. "시간척도를 query에서 나눠 쓰면 낫다"는 지지되지 않는다(효과가 없다는 증명도 아니다).
- **한계:**
  - "on par"는 "뚜렷한 차이 없음"을 뜻한다. 우월하다고 쓰지 않는다.
  - 구 설정(patch 32)의 근거다.
  - (v0.3.32) [N63] 초기 섞는 weight에서 4-branch 합 kernel은 token 수가 짧을 때 단일 지수 하나로 잘 근사된다. 학습된 weight의 계산은 아니지만, "여러 시간척도를 실제로 쓴다"에는 아직 답이 없다(1A.3).

### C5. Pre-reset membrane readout as the attention query (v0.3.19: 제목 정정, 이전 'Sub-threshold membrane readout as the attention query')

**문장 (v2; v1은 8절 변경 이력)**
> We read the soma's pre-reset membrane potential of the last neocortical layer, a graded summary of the token history, and pass it after BatchNorm directly as the attention query of the fast pathway, without a query projection or query neuron, while retaining subtractive reset in the recurrent state update. Against a spike readout through a query projection and query neuron, this pre-reset membrane readout showed no clear difference in accuracy under the predefined criterion, at lower energy.

- **v2로 고친 이유 (log 2026-12-13 ★ 항목, Codex 설계 감사 A):** (1) 읽는 값은 threshold 이상도 포함하므로 "sub-threshold"가 틀렸다. (2) "matches … in accuracy"는 동등성을 입증한 표현인데 근거는 사전 기준의 "no clear difference"다. (3) "Membrane shortcuts keep inter-layer signals binary"는 2.1의 v0.3.14 정정(실수값 stream u가 층 사이로 전달됨)과 맞지 않아 뺐다. (4) [N10]의 spike readout은 query 경로(Linear → BatchNorm → query LIF)도 달랐다. 같은 경로에서 읽는 값만 바꾼 비교는 E14(요청 3)다.
- **쓸 수 있는 근거 문장 (Codex A):** "For a fixed trajectory and threshold, the same-step spike and post-reset membrane are deterministic functions of the pre-reset membrane." 정확도 우위의 근거로는 쓰지 않는다.

- **근거:** [N10] MIT-BIH에서 memd는 spike readout보다 macro-F1 평균이 높고(뚜렷한 차이는 아님) energy가 낮다(7.86 vs 8.85 µJ).
- **한계:** "더 정확하다"고 쓰지 않는다(MIT-BIH, ETT 모두 no clear difference; ETT는 spike 쪽이 낮은 쌍이 더 많다). 구 설정의 근거다.
- **근거 (E6, 사전 등록; v0.3.13):** [N39] MIT-BIH에서 Neocortex membrane을 query로 쓰는 model이 Neocortex 입력 전류(u0)를 바로 query로 쓰는 model보다 뚜렷하게 낫다(3 / 3). 인터페이스만 남긴 model은 Spikformer(DE)와 같다. [N38] ETT에서는 입력 96 / 336 모두 뚜렷한 차이가 없다(점추정은 membrane 쪽이 낮은 오차, 채택 기준 통과).
  - 한계: U는 Neocortex 전체를 뺀 것이라 F − U는 "Neocortex 동역학 + membrane readout"의 합이다. membrane readout과 spike readout의 비교([N10])가 아니다.
- **보고 (E13; v0.3.18):** [N44] Neocortex를 hippocampus embedding에 붙이고 hippocampus step마다 query를 내는 변형(아이디어 A)은 ETT에서 worse, MIT-BIH에서 no clear difference다. 지금처럼 Neocortex가 따로 embedding을 갖는 설계를 유지한다.
- **근거 (E14 요청 3, 사전 등록; v0.3.23):** [N50] query 경로를 BatchNorm만으로 고정하고 읽는 값만 바꾸면(MIT-BIH 3 seed), reset 후 membrane과 spike readout 모두 reset 전 membrane과 뚜렷한 차이가 없고 채택 기준 미달이다. 그래서 reset 전 membrane을 유지한다. 같은 checkpoint와 입력 전류에 linear probe를 대면, 과거 token 복원은 연속값 readout(reset 전 ≈ reset 후)이 spike보다 높고, token 평균 class probe는 spike가 높다.
  - 한계: probe별 linear decodability 차이일 뿐이다. 정확도나 정보량이 더 낫다는 근거가 아니다. reset 후의 과거 복원은 reset 전보다 조금 높다. 설계 근거는 위 Codex A 문장(같은 step의 spike와 reset 후 값은 reset 전 값의 결정적 함수)이고, 유일하게 옳은 선택이라는 뜻이 아니다.
- **근거 (E15, 사전 등록; v0.3.26):** [N57] MIT-BIH token 11개, seed 5개에서 전체 model − Neocortex 제거(query interface 유지)는 bias가 없으면 뚜렷하고, bias를 켜면 보이지 않는다. 경로 전체의 기여는 positional-bias 설정에 달려 있다.
  - 한계: 경로 전체(동역학 + 깊이 + 변환)의 비교이고 readout만의 효과가 아니다. "query로 연결하는 것이 다른 연결 방식보다 낫다"는 근거는 아직 없다(E16 제안: direct query 대 late additive fusion).
- **근거 (E16, 사전 등록; v0.3.28):** [N58] direct membrane query와 late additive fusion(query는 입력 전류의 BatchNorm, 같은 Neocortex state를 BatchNorm 뒤 output projection neuron 앞에 더함)의 차이는 bias 끔 / 켬 모두 등록 기준에 못 미치고 채택 기준 아래다(등록 coupling label: "no clear difference between the direct membrane query and late additive fusion (both settings) -> the direct interface stays a concrete design feature, not a superior coupling").
  - 쓸 수 있는 문장(Codex V; 숫자는 규칙 1에 따라 [N58]로 옮김): "The pre-reset soma membrane supplies the attention query through BatchNorm alone, without a separate query projection or query neuron. In the preregistered direct-versus-late comparison, the mean macro-F1 differences met the criterion for a clear difference in neither relative-position-bias setting [N58]. The bias-free gain over Neocortex removal therefore does not establish superiority of the direct coupling location."
  - 한계: late fusion은 한 형태(IAND residual의 projection neuron을 거침)이고 일반 analog residual fusion이 아니다. 두 model은 따로 학습했다(같은 학습된 state 값을 다른 자리에 꽂은 실험이 아님). bias 끔에서 Neocortex 제거 대비 gap이 direct는 뚜렷하고 late는 채택 기준만 통과하지만, 직접 비교의 차이는 거의 0이라 문턱 양쪽에 놓인 것을 direct 우위로 읽지 않는다. 쓰면 안 되는 문장: "The Neocortex-removal result demonstrates that direct pre-reset querying is the superior way to use memory."
- **근거 (E18, 사전 등록; v0.3.30):** [N59] bounded-attention ETTh2 H96(bias 켬)에서도 direct membrane query − late additive fusion은 no clear difference다(관측 평균은 late fusion의 오차가 낮음). direct coupling 위치가 낫다는 근거는 두 과제 모두 없다.
  - 한계: prefix를 읽을 때의 손해가 late fusion에서 작게 관측된 것(F − 경계 reset 대 L − L의 경계 reset; 숫자는 [N59])은 interaction을 시험하지 않은 사후 관찰이다. "Late fusion is more robust to prefix memory."는 쓰지 않는다.
- **근거 (이전 단계, 구 설정; v0.3.32):** [N62] 사전 등록 결합 형태 비교에서 Neocortex를 query에 둔 형태가 key/value에 둔 형태보다 CinC(neuron 4종, 3 / 3)와 Sleep-EDF(두 neuron, 4 / 5)에서 높았다. ETT에서는 차이가 없었다.
  - 한계: 구 설정이다. 그때 query는 대부분 spike readout이었고, key/value 쪽은 원래 NSMT의 융합 X_f가 아니라 바꿔 넣는 형태였다. CinC는 fold 하나다. 지금 model(reset 전 membrane query)의 비교가 아니다.
- **근거 (E21, 사전 등록, 학습 없음; v0.3.33):** [N64] 저장 MIT-BIH checkpoint(seed 5개)에서 K/V · bias · BN 통계 · 현재 patch를 고정하고 과거 원신호 한 구간을 바꾼 뒤, 뒤 patch의 membrane query를 head별 원래 크기로 맞춰 넣었다. bias 끔 · 켬 모두 다음이 등록 기준을 넘었다.
  - key 사이의 중심화 score · 순서 · 1위 key가 바뀌었다(Q1).
  - 일부 예측이 바뀌었다(Q2). 상대 score 부분만 넣어도 바뀌었다(Q2r).
  - 같은 각도의 무작위 회전보다 key 쌍의 순서를 더 많이 바꿨다(Q5aux).
  - 원래 query의 정답 margin이 4 / 5 seed에서 더 컸다(Q3).
  - 그러나 같은 각도의 무작위 회전이 정답 margin을 더 낮췄다(Q3p, 4 / 5, 두 설정).
  - 쓸 수 있는 문장(등록 8절 + Q3p 문장; log 2026-12-17 12:44 항목 6절): "In the trained models meeting the preregistered criteria, perturbing an earlier input segment changed pairwise attention-score differences and key rankings at later patches while preserving each query's per-head norm. Injecting these norm-controlled queries also changed some predictions."
  - 한계: 접근 경로의 존재를 보인 것이다. 효용 · 선택적 접근 · 정확도 이득의 근거가 아니다. Q3의 margin 차이는 일반적인 query 교란 효과와 양립하며, 과거 내용에 특이적인 정답 이득을 확립하지 못한다(Q3p; Q3과 Q3p가 함께 성립한 seed는 3 / 5). 상대 score 성분만 넣어도 예측이 바뀌지만(Q2r) 공통 이동 부분도 예측을 바꾸므로, 상대 성분의 매개나 기여율은 확정하지 않는다. 등록 개입 조건과 이 F에 한정한다. 개입은 인공 bump 하나(0.3σ)이고, token 11개라 lag ≤ 9다. MIT-BIH 하나다. "selective / optimal access", "the re-weighting mediates the prediction change"는 쓰지 않는다.
- **보고 (E24, validation 단계 screen; v0.3.39):** [N66] reset 전 soma membrane 대신 branch state를 block별로 읽는 query(MQ-m)는 세 읽기 모두 no clear difference이고 screen stop이다. C5의 query 정의는 그대로 둔다.
- **남은 실험:** E4. E16 완료 [N58]. E18 F − L [N59]. E14 요청 3은 끝났다 [N50]. E21 완료 [N64]. E24 screen 완료 [N66]; MQ-s의 test 단계 확인은 제안(등록 아님).

### C6. Efficiency with task generality

**문장 (v2, 2026-12-15; v1은 8절 변경 이력)**
> A single spiking architecture handles forecasting, classification and anomaly detection. Across 16 ETT dataset–horizon settings its average error is competitive with, and on average slightly below, the published results of the spiking forecaster SpikF and five DNN baselines, at about 2 % of the archived synaptic-operation energy estimate for a SpikF implementation.

- **v2로 고친 이유 (log 2026-12-15 07:14, Codex contribution 논의 Q / R):** (1) "the strongest published spiking forecaster"는 근거 없는 최상급이다(SpikF는 attention이 없는 Spiking Fourier Network이고, 최신 방법 전체와 비교하지 않았다). (2) SpikF의 정확도는 논문 표 값이고 energy는 SpikF 구현에 같은 syops 계산을 적용한 저장 추정치라 출처가 다르다. (3) 차이가 작고 recipe를 test로 골랐으므로 중심 표현은 "competitive"다.

- **근거:**
  - [N01] 예측: 최종 설정, 비교 8행 모두 통과, energy 규칙 통과(등급 A).
  - [N06] MIT-BIH.
- **한계:**
  - [N02] 16칸 중 6칸은 우리 MSE가 SpikF보다 낮지 않다.
  - SpikF energy의 출처(v0.3.26): 16 설정 중 학습된 SpikF checkpoint로 잰 것은 H720의 4개다. 나머지 12개는 H720 checkpoint에 출력층 크기만 바꿔 잰 추정이다(출력층의 dense 연산 수는 weight와 무관; 발화율은 H720 학습 encoder의 것). 같은 틀의 Spikformer(DE)와는 energy가 거의 같으므로 SpikF와의 큰 차이를 membrane 경로의 효과로 쓰지 않는다. 실제 전력, 속도, 시스템 전체 energy의 차이로도 쓰지 않는다(log 2026-12-15 07:14 9절).
  - recipe는 test로 골랐다.
  - [N16] AD는 약하다(Neocortex 의존 없음, SMAP은 무작위보다 낮음, ETT recipe 부적합).
  - [N26] NSMT 상한 AD에서 Spikformer(DE)와 AUC-PR이 같고 PA-F1은 뚜렷하게 낮다(worse). AD에서 우리 구조의 이점은 보이지 않는다.
  - [N25] ETT recipe는 aux model에서도 AD AUC-PR을 낮춘다. [N27] aux(accumulation, NSMT)는 AD 정확도를 바꾸지 않는다.
  - [N18] NSMT preprint의 ETT 값보다 4개 dataset 모두 MSE가 높다(우리는 3 seed 평균, NSMT는 seed 한 번).
  - [N28] ETT 최종 설정(head regularization, patch 8 / stride 4)을 MIT-BIH에 옮기면 둘 다 macro-F1이 뚜렷하게 낮고 energy가 오른다. [N29] 둘을 함께 넣으면 더 낮고 energy는 7배다. [N32] head 정규화를 ETT와 같은 step당 세기로 약하게 해도(wd 0.5 / 1 + dropout 0.1) macro-F1이 기준보다 낮다. [N36] dropout만, wd만 따로 넣어도 셋 다 기준보다 낮다(뚜렷한 차이는 아님). energy 증가는 wd 몫이다(dropout만 1.008배, wd만 1.25 / 1.34배). 과제마다 설정이 다르다.
  - 비용 표현(Codex 감사, log 2026-12-11 19:12 3절 / 4절; 내가 따로 검증하지 않음): MIT-BIH에서 F / Spikformer(DE)는 syops로 약 1.042배지만 neuron update 추정을 넣으면 약 1.115배다. "거의 공짜인 기억"이 아니라 "추정 synaptic-operation energy의 소폭 순증가"로 쓴다. syops 집계에는 attention의 두 행렬곱이 빠져 있고(보완 열 `attn_ops.py`), population LIF의 실행 code는 token 수에 선형이 아니다.
- **보고 (E19, 사전 등록; v0.3.30):** [N60] 겹치지 않는 patch 32 / stride 32. ETT(입력 96)에서 pop LIF (나)는 운영 효율 기준(평균 R ≤ +0.5 %, 12쌍 중 8쌍 이상 r ≤ +1 %, energy ≤ 0.70배)을 충족하고, Spikformer(DE)는 같은 energy 감소에도 쌍별 기준을 충족하지 못한다. MIT-BIH validation 단계에서 pop LIF (나)는 bias 끔에서 6 token이 11 token보다 뚜렷하게 낫고, bias 켬에서 효율 기준을 충족한다.
  - 한계: tokenization 효율의 근거이지 Neocortex 고유의 비용 이점이 아니다(Spikformer(DE)도 같은 tokenization에서 energy가 비슷한 비율로 줄고, 같은 6 token에서 두 model의 차이는 no clear difference). ETT는 H96 6쌍 모두 MSE · MAE가 나빠졌고, energy 비는 H720이 대부분을 차지하며, flat head 용량이 함께 줄고, 넷째 token은 마지막 sample의 복사다. MIT-BIH는 validation fold 하나, energy는 test 입력, test F1 열을 결과 확인 중 보았다(이후 VAL=0 확인은 비맹검). 쓰면 안 되는 문장: "Meeting the efficiency criterion establishes equivalent accuracy.", "Non-overlapping patches demonstrate the efficiency of neuronal memory."
- **보고 (E20, 사전 등록; v0.3.31):** [N61] ETT 입력 96에서 patch 32의 stride를 16 / 8 / 4 / 2 / 1(token 6 / 10 / 18 / 34 / 66)로 줄여도 P8 / S4(24 token) 대비 다섯 구성 모두 no clear difference, 채택 기준 미달이다. S16 · S8만 효율 기준을 충족한다(0.310배 · 0.513배; worst cell ETTh2 H96). 같은 token에서 pop LIF (나)가 Spikformer(DE)보다 뚜렷이 나은 stride는 없다. SpikF의 step별 L1 loss(temporal synchronization)만 넣으면 두 model 모두 다수의 쌍에서 개선 방향(11 / 12, 10 / 12)이지만 등록된 효과 크기와 채택 기준에 못 미친다.
  - 한계: tokenization 묶음(flat head 크기 · overlap · sequence 길이 · padding이 함께 바뀜)의 결과이고, token 수 하나나 Neocortex의 효과가 아니다. 입력 96에서는 patch 확대 · overlap 축소 · token 증가를 함께 이룰 수 없어 사용자가 원한 조합은 시험되지 않았다. 사후 checkpoint 민감도(마지막 checkpoint)에서 token이 많을수록 상대 MSE가 커지고(S1 +5.96 %, 0 / 12), step loss F는 −1.08 %(12 / 12)다. 등록 판정이 아니다. 쓰면 안 되는 문장: "Temporal synchronization consistently improves forecasting accuracy by strengthening Neocortical memory.", "Increasing token count while reducing patch overlap improves forecasting accuracy through more effective neuronal memory utilization."
- **보고 (E22, 사전 등록; v0.3.35):** [N65] 원래 NSMT의 종료 · 평가 규칙 (b)(patience 2, epoch당 validation 1회, 마지막 weight)로 최종 ETT recipe를 seed 5개(20쌍) 다시 학습했다. step loss는 pop LIF (나)에서 R −0.984 %(17 / 20), 채택 기준 pass지만 better 문턱 −1 %에 0.016 %p 못 미쳐 no clear difference다. 등록 label은 "no basis"다. Spikformer(DE)에서는 −0.457 %(17 / 20), below다. 같은 규칙에서 pop LIF (나)는 Spikformer(DE)보다 MSE가 평균 +0.636 % 높고(13 / 20쌍 높음) no clear difference다. 두 checkpoint 규칙 모두에서 Spikformer(DE) 대비 정확도 우위는 확인되지 않는다.
  - 한계: 규칙 (a)(patience 10, VPE 4, 최저 weight)와 (b)의 test MSE 차이는 dataset별로 방향이 갈렸다(사후 분할: ETTh2 (b)가 20 / 24쌍 낮음, ETTm2 23 / 24쌍 높음). 그래서 checkpoint 규칙이 정확도를 보전한다고 쓰지 않는다. 이전 ETT 판정(N01, N60, N61 등)은 규칙 (a)이고, 규칙 선택은 사용자 결정 대기다. 쓰면 안 되는 문장: "Temporal synchronization improves forecasting accuracy under the original NSMT protocol.", "Protocol (b) preserves test accuracy relative to protocol (a)."
- (v0.3.30, Codex X) **token별 독립 4회 반복 대조와의 비교 범위:** [N57]의 반복 대조도 마지막 반복의 membrane을 4개 attention step에 똑같이 공유한다(`neo_trep` 경로). 그 비교에서 달라지는 것은 token 사이 state 전달 여부와 Neocortex 반복 계산 횟수(token당 1 step 대 4 step)다. "Sharing the membrane query accounts for the observed energy savings."는 쓰지 않는다. query 공유만 떼는 실험은 등록하거나 돌리지 않았다.
- **보고 (E25, 사전 등록; v0.3.41):** [N67] 저장 checkpoint에 SWA(pretrained AdamW 변형)를 더한 validation 단계 screen에서 F와 Spikformer(DE) 모두 MIT-BIH · ETT 네 읽기가 no clear difference였고 어느 설정도 improvement bar를 충족하지 못했다. 평균 inference energy 비는 1.0009–1.0030배였다. 두 model 모두 stop이고 test 단계로 가지 않았다. 성능 보조 실험이며 C6 주장 문장, 상태, 등급과 직접 연결되지 않는다.
  - 한계: 등록한 K · lr 한 값만 봤고, lr · optimizer 재시작 · 추가 epoch의 효과를 분리하지 않았다. 쓰면 안 되는 문장: "SWA is ineffective for SNNs.", "SWA matches the original model.", "SWA significantly improves F on ETT.", "SWA reduces energy.", "No test data were used."
- **보고 (E23, 사전 등록; v0.3.42):** [N68] 규칙 (b)(NSMT의 dataset별 patience, 학습이 멈춘 weight로 test)로 ETT 16칸과 AD 4 dataset main table을 만들었다. ETT C1(F8 vs D8)과 AD C3(AUC-PR)는 no clear difference다. 규칙 (b)에서 pop LIF (나)는 SpikF 공개 인쇄값 대비 16칸 평균 margin이 +0.0000676 / −0.0000119로 등록 line을 충족하지 못했다(규칙 (a)에서는 pass). synaptic energy 추정은 16칸 모두 SpikF 추정보다 낮다(평균 0.0222배).
  - 한계: 규칙은 채택하지 않았다(사용자 결정). 어느 규칙을 고르든 이번 test 결과를 본 뒤의 선택이다. SpikF energy 12칸은 H720 checkpoint의 shape-only 추정이다. AD PA-F1은 4 dataset 평균에서 무작위 점수보다 낮아 참고 지표로만 쓴다. 쓰면 안 되는 문장: "Under protocol (b) our model is less accurate than SpikF.", "Protocol (b) reproduces the original NSMT training procedure.", "Our model beats random scoring on every AD dataset."
- **checkpoint 규칙 (사용자 결정 2026-12-22; v0.3.43):** main table 규칙은 (a)다. ETT는 patience 10 · epoch당 validation 4회 · validation loss 최저 weight이고, AD는 NSMT AD 학습(patience 3)의 validation loss 최저 weight다(= N26 행). [N68]의 test 결과(규칙 (b)에서 SpikF line fail, (a)에서 pass)를 본 뒤의 사후 선택이다. 규칙 (b) table을 checkpoint 규칙 민감도 분석으로 함께 낸다.
  - 한계: (a)의 SpikF line pass는 공개 인쇄값으로 계산한 것이다. 공개값의 인쇄 오차(±0.0005)를 두면 MAE margin의 하한이 line에 못 미친다(Codex AL 참고 분석, 등록 판정 아님; log 2026-12-22 15:34). (a)에서는 ETT 16칸 F8 / D8 비교가 없다(D8의 (a) 행은 H720 4칸뿐). AD (a)의 PA-F1은 Spikformer(DE)보다 worse다([N68]의 최저 weight 옆 읽기). (a)는 원래 NSMT 절차가 아니다(ETT는 patience · validation 횟수 · 평가 weight, AD는 평가 weight가 다름). 쓰면 안 되는 문장: "The checkpoint rule was fixed before the test set was evaluated.", "Our model is more accurate than SpikF in both MSE and MAE beyond reporting precision.", "We follow the original NSMT training and evaluation protocol."
- **남은 실험:** E4(분류 최종 설정), E5(AD 설정). MIT-BIH 6 token VAL=0 5 seed 확인(제안, 비맹검; 사용자 결정).

### C7. A falsification protocol for memory claims (분석 기여)

**문장 (v1)**
> We provide a falsification protocol for memory claims in spiking time-series models: retrained memoryless and order-shuffled controls, test-time shuffling, pathway zeroing, frozen-state recall probes and target-dependence analysis. With it we show that benchmarks differ sharply in whether token order matters, and that window-local reconstruction objectives can be solved almost entirely from the current patch, so they do not by themselves induce memory.

- **근거:**
  - [N22] frozen-state recall probe(accumulation aux를 학습 손실이 아닌 readout으로 사용): 동역학(같은 weight 기억 끔)과 학습(기억 없는 대조)을 나눠 기억을 잰다. 최종 설정에서 기억 범위 4 token.
  - [N20], [N21] test 때 의존이 큰 dataset(ETTm1)에서 다시 학습한 이득이 없고, 의존이 작은 dataset(ETTh1)에서 이득이 있다. test 때 섞기만으로 "필요"를 말할 수 없다는 사례다.
  - [N09] ETTm1이 ETTm2보다 순서를 더 필요로 한다.
  - [N15] 저주파 / 원 patch 복원 target은 자기 patch로 대부분 설명된다.
  - [N16] AD에서 Neocortex를 꺼도 결과가 같다.
  - [N27] aux를 켜면 Neocortex 발화율이 크게 오르지만(higher) AD 정확도는 같다. 발화율만으로 경로가 "쓰인다"고 말할 수 없다는 사례다.
- **근거 (E21, 사전 등록, 학습 없음; v0.3.33):** [N64] "접근"을 K/V 고정 · query 크기 통제 개입으로 따로 쟀다. 같은 model에서 접근은 shown이고, 정답에 유리한 선택은 확립하지 못했다(같은 각도의 무작위 회전이 정답 margin을 더 낮춤). qa19에는 효용의 등록 판정이 없고, 효용은 재학습 대조([N57], [N58])가 따로 다룬다. 접근 경로와 과제 효용을 구분해 평가해야 하는 사례다.
- **한계:** 예측 ETTh1 / ETTm1(최종 설정)과 구 설정 분류의 근거다. probe는 담는 능력만 잰다. [N64]는 MIT-BIH 하나이고 학습 없는 진단이다.
- **남은 실험:** E21 완료 [N64]. E4에서 분류에도 같은 절차를 적용할 수 있다.

---

## 4. NSMT preprint에서 가져오지 않는 주장

| ID | NSMT preprint 주장 (원문 요지) | 가져오지 않는 이유 | 근거 |
|---|---|---|---|
| X1 | neocortical **long-term memory**가 shuffled sliding window의 continuity 손실을 해결 (Contribution 2) | Neocortex state가 window마다 0으로 초기화된다(NSMT code와 우리 code 모두). window를 넘는 정보는 weight에만 남을 수 있는데, 그것을 요구하는 학습 목표도 시험도 없다 | code (`functional.reset_net`), [N15] |
| X2 | dominant low-frequency 성분을 **selectively storing** | 고르는 주체는 고정된 DCT mask다. 우리 model은 저주파 aux를 쓰지 않는다 | [N14], [N15] |
| X3 | 저주파 aux가 window 학습에서 **long-range dependency**를 돕는다 (Contribution 1의 일부) | target의 81–100 %가 자기 patch로 설명되고, 켬 / 끔 차이도 없다. AD에서 NSMT aux를 붙여도 Neocortex 발화만 오르고 정확도는 같다 | [N14], [N15], [N27] |
| X4 | AD 성공은 Neocortex가 배운 **notion of normality** 덕분 | Neocortex 출력을 0으로 바꿔도 AUC-PR이 그대로다(recipe를 쓰면 오히려 오른다). AD에서 Spikformer(DE)와 AUC-PR이 같다 | [N16], [N25], [N26] |
| X5 | IAND residual을 우리 기여로 | IAND는 SEW-ResNet(Fang et al., NeurIPS 2021)의 연결 방식이다. 우리 IAND vs ADD 실험도 없다. 쓰는 사실만 적는다 | — |

**preprint와 다른 점 (참고)**
- 공개 SMD script는 원 patch target(`keep_ratio=0`)을 쓴다.
- 그런데 Table 8은 SMD의 "(A) full"(저주파)이 "(C) raw-window target"보다 좋다고 보고한다.
- 개정판에서는 이 불일치를 정리해야 한다(log 2026-12-09 19:40).

---

## 5. 실험 대기열 (주장과 연결)

| ID | 실험 | 연결 주장 | 상태 | log / tag |
|---|---|---|---|---|
| E1 | 최종 예측 설정의 ETTh1 / ETTm1 순서 / 기억 대조 (O1 F − 순서 섞은 대조, O2 F − 기억 없는 대조, O3 F − Spikformer(DE)) + test 때 순서 섞기 | C1, C2 | **완료**: 셋 다 not shown, test 때 의존 relies [N19]–[N21] | 사전 등록 2026-12-09 19:40 (tag `exp/nsmt-flif-neo-20261209-ordctl-prereg`); 결과 2026-12-10 04:38 (tag `exp/nsmt-flif-neo-20261210-ordctl`) |
| E2 | frozen-state recall probe (Neocortex state → t − d 원 token, ridge, R²) | C1, C7 | **완료**: d = 2–4 shown, 기억 범위 4 token [N22] | 같음 |
| E3 | ETTh2 / ETTm2 입력 336 Neocortex 제거 ablation | C3 | **완료**: ETTh2 / ETTm2만 not supported(E1), 4 dataset 평균 supported(E2) [N24]; E2는 등록 전에 본 결과를 포함한 집계라 등급 C (v0.3.4) | 사전 등록 2026-12-09 16:16 (6a4e891da); 결과 2026-12-10 17:12 (tag `exp/nsmt-flif-neo-20261210-abl336b`) |
| E4 | 분류 최종 설정에서 순서 / 기억 대조 + readout / neuron 비교 | C1, C4, C5, C6 | 준비 중: 분류 최종 설정을 정하기 위한 MIT-BIH 시험. (A) ETT recipe, (B) patch 8 / stride 4는 둘 다 worse로 채택 안 함 [N28]. (A)+(B)도 worse로 채택 안 함 [N29]. 약한 head 정규화(wd 0.5 / 1 + dropout 0.1)도 채택 안 함 [N32]; 같은 정규화 + patch 8도 worse로 채택 안 함 [N35]. dropout만 / wd만(E7)도 채택 안 함 [N36]. 분류 설정 확정(사용자)과 순서 / 기억 대조는 미시작 | 사전 등록 2026-12-10 19:30; 결과 (A) / (B) 2026-12-10 20:42 (tag `exp/nsmt-flif-neo-20261210-mitreg-ab`), (A)+(B) 2026-12-10 21:40 (tag `exp/nsmt-flif-neo-20261210-mitreg-c`) |
| E5 | AD 최종 설정 (학습 상한, aux) | C6 | 일부 완료: recipe 채택 안 함 [N25], aux 효과 없음 [N27], NSMT 상한에서 Spikformer(DE)와 AUC-PR 같음 [N26]. 남은 것: 학습 상한 결정(사용자) | 사전 등록 2026-12-09 16:16, 17:42; 결과 2026-12-10 17:12 (tag `exp/nsmt-flif-neo-20261210-adaux`, `-adnsaux`) |
| E6 | Neocortex 제거의 원인 분리: U(Neocortex neuron / layer 없음, query = q_bn(u0)), 입력 336 기억 없는 대조 M; ETT 입력 96 / 336 H720 + MIT-BIH. F − U(동역학 몫), U − Spikformer(DE)(인터페이스 몫), M − U | C1, C3, C5 | **완료**: ETT 입력 96 / 336 모두 F − U, U − D, M − U no clear difference; 입력 336의 Neocortex 제거 차이는 인터페이스 몫이 아님 [N38]; MIT-BIH F − U better, U − D no clear difference [N39] | 사전 등록 2026-12-10 23:41 (tag `exp/nsmt-flif-neo-20261210-nqu-prereg`); 결과 2026-12-11 02:43 (tag `exp/nsmt-flif-neo-20261211-nqu`) |
| E7 | MIT-BIH head dropout 0.1만 / head wd 0.5만 / head wd 1만 (patch 32, 함께 적용한 [N32]을 성분별로 분리) | C6 | **완료**: 셋 다 기준보다 낮고(뚜렷한 차이 없음) 채택 기준 미달; energy 증가는 wd 몫 [N36] | 사전 등록 2026-12-11 00:56 (tag `exp/nsmt-flif-neo-20261211-mitsep-prereg`); 결과 2026-12-11 02:30 (tag `exp/nsmt-flif-neo-20261211-mitsep`) |
| E8 | recall probe 보강 (학습 없음): (a) 같은 seed의 학습 안 한 weight 대조, (b) probe가 과거를 읽는 방향을 query에서 지우기(LEACE 방식) vs 무작위 방향; 뚜렷한 결과가 없으면 (c) 입력 336 / MIT-BIH 확장 | C1, C7 | (a) **완료**: 학습 전 동역학이 담는 과거 shown, 학습이 늘린 몫 d = 2, 3 shown / d = 4 not shown [N34]; (b) **완료**: not shown [N37]; (c) MIT-BIH 부분 **완료**: 담는 과거 shown(10 token 전까지), 학습 전 몫 shown, 학습이 늘린 몫 shown [N42]; 과거 방향 지우기 shown이나 약함(seed 하나 ≈ 0, k = 64 not shown) [N43]; 입력 336 부분은 보류(checkpoint 선택 문제 [N40], E9 결정 뒤) | 같음 |
| E9 | 입력 336 checkpoint 선택 진단: ETTh1 / ETTm1, F / M / U / Spikformer(DE) × seed 3 = 24 run, 학습 길이 고정, 매 validation 시점에 test 기록(선택에는 쓰지 않음) → 같은 학습량에서 model 차이가 있는가; 그 뒤 입력 336용 학습 설정을 validation으로 다시 정함 | C2, C3 | **제안, 등록 전** (사용자 결정 대기) [N40] | log 2026-12-11 19:12 8절 |
| E10 | Neocortex neuron 초기 state: MIT-BIH patch 32, seed 3, (나) 학습되는 초기값 / (다) 첫 token으로 branch 채우기 / (라) 무작위(학습 때만) = 9 run; (다)는 위치 신호(충전 곡선) 제거를 겸함 | C1, C4 | **제안, 등록 전** (사용자 결정 대기). (다)는 사용자 요청(12-11)으로 E13에서 MIT-BIH와 ETT(입력 96, H720)로 진행 | log 2026-12-11 19:12 2절, 6절; E13 |
| E11 | 두 경로 contribution 대조: 지금 recipe의 Spikformer(DE) + relative positional encoding, Neocortex 단독 model (조건당 ETT 12 + MIT-BIH 3 = 15 run, 합 30); 이어서 membrane query 대 binary query, 단순 결합 | C2, C5 | **제안, 등록 전** (사용자 결정 대기) | log 2026-12-11 19:12 3절 |
| E12 | local-context 대조: token 축 causal depthwise Conv(kernel 3)를 F / M / Spikformer(DE)에 넣기, MIT-BIH 9 + ETT 36 + 재현 6 = 51 run; probe는 4 token 전부터 | C1 | **제안, 등록 전** (사용자 결정 대기; 추천은 E11 뒤) | log 2026-12-11 19:12 4절 |
| E13 | pop LIF (나)에 변경 하나씩: (1) 첫 token으로 branch 채우기, (2) 짧은 branch 시간 상수(연속 0.5 / 1 / 2 / 4의 Euler 값), (3) 아이디어 A: Neocortex를 hippocampus embedding에서 받고 hippocampus step마다 query, (4) 아이디어 B: 마지막 Neocortex 층 spike → hippocampus 출력(T 평균, detach) MSE 보조 loss. ETT 입력 96 / H720 12 run + MIT-BIH 3 run씩 = 60 run + 재현 2; 학습 없는 '과거 내용 vs 위치 신호' 분석(swap / 평균 위치 profile 되돌리기, 기준 model과 (1) model) 18 job | C1, C4, C5 | **완료**: 학습 변경 4개 모두 채택 안 됨, hq는 ETT worse [N44]; 과거 내용 R1 기준 model 두 과제 모두 shown, 위치 profile R2 MIT-BIH 기준만 shown(경계) [N45]이나 회복 대부분은 위치가 아닌 평균 수준 [N46] | 사전 등록 2026-12-11 21:31 (tag `exp/nsmt-flif-neo-20261211-fabk-prereg`); 결과 2026-12-12 01:24 (tag `exp/nsmt-flif-neo-20261212-fabk`) |
| E14 | 사용자 요청 12-12 묶음 (pop LIF (나)에 변경 하나씩, 저장 run과 비교): (1) branch τ 2 / 4 / 8 / 16 고정과 그 위 층별 학습 offset tanh(ε); (3) MIT-BIH readout 비교(query 경로 BatchNorm만, reset 전 / reset 후 membrane / spike); (5) relative position bias를 전체 / Neocortex 뺀 / 기억 없는 경로와 Spikformer(DE)에 켜기(2 × 2 + 1); (6) MIT-BIH token 수(11 vs 46)와 하락 원인 분리(32 sample 문맥, attention scale × 11/46, 90 epoch), 46 끝점에서의 Neocortex 기여, validation fold로 판정; (7) 아이디어 B의 순서 / 기억 / T = N ablation. ETT 126 + MIT-BIH 63 = 189 run + 재현 2. 학습 없는 평가(요청 2 fill 위치 구조 분해, 요청 4 과거 → 현재 개입, readout probe, bias 분해)는 따로 등록 | C1, C4, C5 | **사전 등록**; 학습 없는 평가 1부(요청 2 fill 위치 구조, 요청 4 과거 → 뒤 표현 개입) 완료 [N47], [N48]; 학습 결과(요청 1 / 3 / 5 / 6 validation 단계 / 7)와 학습 뒤 진단 해석 완료 [N49]–[N53]; 학습 뒤 진단(readout / bias 분해 / token 수 / τ offset / kd, 보고만) 사전 등록; 요청 6 재학습(46 anchor + 32-sample 문맥과 두 대조, 저장 protocol VAL=0, MIT-BIH 9 run) 완료 [N54](해결책 아님, Neocortex 기여 증가 확인 못 함) | 사전 등록 2026-12-13 (tag `exp/nsmt-flif-neo-20261213-qa13-prereg`); 평가 1부 사전 등록 2026-12-13 17:00 (tag `exp/nsmt-flif-neo-20261213-qa13eval-prereg`), 결과 2026-12-13 17:55; 학습 뒤 진단 사전 등록 2026-12-13 21:09 (tag `exp/nsmt-flif-neo-20261213-qa13diag-prereg`, Codex 감사 I / J); 요청 6 재학습 사전 등록 2026-12-14 02:29 (tag `exp/nsmt-flif-neo-20261214-qa13tok0-prereg`, Codex 감사 K); 학습 결과 판정 2026-12-14 02:03, 해석 2026-12-14 02:44 (tag `exp/nsmt-flif-neo-20261214-qa13`, Codex 결과 감사 L); 요청 6 재학습 결과 2026-12-14 04:22 (tag `exp/nsmt-flif-neo-20261214-qa13tok0`, Codex 재감사 M1, 결과 감사 M2) |
| E15 | 사용자 요청 12-15 4 · 5번 (MIT-BIH, pop LIF (나)): (4) token 끝점 24개(7, 15, …, 191)에서 token당 sample 8 / 16 / 32(겹침 0 / 50 / 75 %)와 저장된 11 token / 46 끝점 칸의 비교; 끝점 24개 · token당 8 / 32 sample에서의 Neocortex 대조(기억 없음 / Neocortex 제거 / 순서 섞기)와 같은 token의 Spikformer(DE), relative position bias 끔 / 켬; validation fold로 판정(63 run); 다음 구조 단계를 정하는 방향 label. (5) 저장 protocol(11 token)에서 bias를 켠 순서 섞기 / token별 반복 대조와 seed 3 → 5(42 / 7 / 2026 / 123 / 1024; 30 run). 재현 gate 7 run | C1, C5 | **완료**: patch 8의 하락은 token 수보다 token당 sample 수와 함께 감 [N55]; 24 끝점의 Neocortex gap은 bias가 없을 때만 큼, 방향 label "weak" [N56]; token 11개 5 seed에서 bias를 켜면 다섯 gap not shown, 순서 섞기 gap은 5 seed에서 뚜렷한 차이 아님 [N57] | 사전 등록 2026-12-15 01:41 (tag `exp/nsmt-flif-neo-20261215-qa15-prereg`, Codex 설계 논의 N, 계획 감사 P); 결과 2026-12-15 07:14 (tag `exp/nsmt-flif-neo-20261215-qa15`, Codex 결과 감사 R) |
| E16 | (Codex R의 "가장 먼저 할 하나"; 사용자 요청 12-15 20:1x (가)) query 연결 위치: direct membrane query 대 late additive fusion(q = q_bn(u0)로 attention을 한 뒤, 같은 Neocortex state를 BN 뒤 output projection neuron 전류에 더함) × state 전달 / 기억 없음, relative position bias 끔 / 켬, MIT-BIH token 11개, seed 5개(새 20 run + gate). 주 비교 direct − late fusion, 등록 coupling label | C5, C1 | **완료** [N58]: direct − late fusion은 두 설정 모두 not shown(coupling label "no clear difference … (both settings)") | 사전 등록 2026-12-15 20:46 (tag `exp/nsmt-flif-neo-20261215-qa16-prereg`); 결과 2026-12-15 22:35 (tag `exp/nsmt-flif-neo-20261215-qa16`) |
| E17 | history 대신 위치를 query에 주는 대조(position-only): 기억 없음 membrane(현재 token)에 학습 절대 위치 vector(token마다 384차원, 0에서 시작)를 더해 q_bn에 넣음, bias 끔 / 켬, MIT-BIH token 11개, seed 5개(제안의 3 seed에서 늘림; 새 10 run). "과거 내용"과 "진행 위치"를 가름, 등록 position label. neuron 진행 state 대조는 not run | C1 | **완료** [N58]: state 전달 − position-only는 두 설정 모두 not shown, 관측 평균은 position-only가 높음; position-only − 기억 없음은 bias 끔에서 shown | 사전 등록 2026-12-15 20:46 (tag `exp/nsmt-flif-neo-20261215-qa16-prereg`); 결과 2026-12-15 22:35 (tag `exp/nsmt-flif-neo-20261215-qa16`) |
| E18 | (사용자 순서 "(가) → task 교체 → (라)"의 둘째; Codex T 1순위, Codex V 수정, Codex W 수정; 사용자 요청 12-15 22:45 3번) task 교체 첫 관문: ETTh2 horizon 96, 입력 336 = prefix 240 + 최근 96, attention · query · head는 최근 24 token만, Neocortex가 prefix 59 token → 최근 24 token을 순차 처리, patch 8 / stride 4, bias 켬, 최근 창 통계로 정규화한 prefix를 ±√95로 자름(Codex W: 자르지 않으면 1 epoch smoke의 D83이 최근 평균 예측으로 무너짐). 10조건 × 3 seed(30 run): Spikformer(DE) 최근만 / 83 token(stage A = 등록한 Spikformer(DE) 설정이 긴 입력에서 나아지는가), F, F의 경계 reset, L, L의 경계 reset, 기억 없음, position-only, 내용 없는 prefix, prefix 순서 섞기 재학습(HU = F가 경계 reset · position-only · 내용 없는 prefix를 각각 이김; R ≤ −1 %, 3 / 3). recipe 실패(최근 평균 예측과 0.1 % 안) 보류 규칙. 통과하면 seed 2개 추가(20 run). 실패하면 (라) | C1, C5 | **완료** [N59]: stage A better(validation으로 고른 checkpoint; 마지막 epoch에서는 사라짐), history utility 실패(F − 경계 reset, F − position-only 모두 worse; F − 0 prefix no clear difference) → (라) | log 2026-12-15 22:35 4절; 사전 등록 2026-12-16 01:17 (tag `exp/nsmt-flif-neo-20261216-qa17-prereg`); 결과 2026-12-16 03:45 (tag `exp/nsmt-flif-neo-20261216-qa17`) |
| E19 | (사용자 요청 12-15 22:45 4번; Codex T) 겹치지 않는 patch 32 / stride 32: ETT 입력 96(token 4개, 마지막 1개는 복사), pop LIF (나) · Spikformer(DE) × ETTh2 / ETTm2 × H96 / H720 × 3 seed와 Spikformer(DE) patch 8 H96(새 30 run, 저장 patch 8 행과 12쌍 비교); MIT-BIH validation 단계(VAL=1, token 6 vs 11, bias 끔 / 켬, 새 15 run). better / worse 또는 효율 기준(R ≤ +0.5 %, 8 / 12, energy ≤ 0.70배; MIT-BIH −0.2 %p) | C6 | **완료** [N60]: ETT pop LIF (나) 효율 기준 충족(정확도 주장 없음), Spikformer(DE) 미충족; MIT-BIH validation 단계 6 token bias 끔 better, 켬 효율 충족(VAL=0 확인은 제안) | 사전 등록 2026-12-16 01:17 (tag `exp/nsmt-flif-neo-20261216-qa17-prereg`); 결과 2026-12-16 03:45 (tag `exp/nsmt-flif-neo-20261216-qa17`) |
| E20 | (사용자 요청 12-16 오후 1 · 3번; Codex AA / AC) ETT 입력 96, 최종 recipe: (PS) patch 32 / stride 16 / 8 / 4 / 2 / 1(token 6 / 10 / 18 / 34 / 66), pop LIF (나) · Spikformer(DE) × ETTh2 / ETTm2 × H96 / H720 × 3 seed(120 run)를 저장 P8 / S4와 12쌍 비교; (SY) SpikF temporal synchronization만(--step_loss 1) P8 / S4의 두 model(24 run); 재현 gate 3. better / worse, 채택 기준, 효율 기준, 결정 표(채택 후보 → 5-seed 확인 · 기전 대조) | C6 | **완료** [N61]: 채택 후보 없음 → P8 / S4 유지, 효율 기준 S16 · S8 충족(정확도 주장 없음); 같은 token에서 F가 D보다 뚜렷이 낫지 않음; step loss 두 model 모두 no basis(개선 방향 11 / 12 · 10 / 12, 효과 크기 · MAE margin 미달); 등록 후속 없음 | 사전 등록 2026-12-16 16:33 (tag `exp/nsmt-flif-neo-20261216-qa18-prereg`); 결과 2026-12-17 00:28 (tag `exp/nsmt-flif-neo-20261217-qa18`) |
| E21 | (사용자 요청 12-17 2번; 감사 AA §3 빈 고리 1, AE P1-4; Codex AF 수정) 저장 MIT-BIH checkpoint 20개(F · M × relative position bias 끔 / 켬 × seed 5개), 학습 없음: K/V · bias · BN 통계 · 현재 patch 고정, 과거 raw 구간 bump 개입 뒤 뒤 patch query를 head별 원래 크기로 맞춰(nc) 주입. Q1 상대 score(차이 · 순서 · 1위) 복합, Q2 예측 도달, Q3 정답 margin 방향(4 / 5 부호); 보조 Q2r(상대 score 부분만 attention LIF 입력에), Q5aux(같은 각도 무작위 회전 대비 뒤집힘), Q3p(쌍 margin); M은 점검(뒤 변화 정확히 0) | C5, C7 (C1) | **완료** [N64] (Q1 · Q2 · Q2r shown, Q3 real history 4 / 5, Q5aux more, Q3p lowers less; 두 bias 설정) | 사전 등록 2026-12-17 11:29 (tag `exp/nsmt-flif-neo-20261217-qa19-prereg`); 결과 2026-12-17 12:44 (tag `exp/nsmt-flif-neo-20261217-qa19`, Codex 결과 감사 AG) |
| E22 | (사용자 결정 12-17 "우선 (b)를 해보고 결과를 보자") 원래 NSMT의 종료 · 평가 규칙 (b): early stopping patience 2, epoch당 validation 1회, 학습이 멈춘 epoch의 weight로 test(동점 처리 · scheduler 입력 등 차이는 남음). 최종 ETT recipe(HWD 10, DROP 0.1, P8 / S4, bias 끔)에서 pop LIF (나) · Spikformer(DE) × SpikF step loss 없음 / 있음 × ETTh2 / ETTm2 × H96 / H720 × seed 5개(80 run) + 재현 gate 2(규칙 (a)의 qa18 SY 행). 등록: S1 F8y − F8(주), S2 D8y − D8, S4 F8 − D8, 20쌍(better 14 / 20), 채택 기준, 4 모서리 반올림 보류(Decimal 정확 계산), 붕괴 run이 든 비교 보류. 보고: 규칙 (a) 대 (b), 3-seed / 새 seed 부분집합, 최저 weight 판정, 멈추기 전 학습률 감소 | | C6 | **완료** [N65]: S1 · S2 · S4 모두 no clear difference(S1 채택 기준 pass, R −0.984 %로 문턱 미달 → "no basis"); 규칙 (a) 대 (b)는 dataset별로 방향이 갈림(사후); checkpoint 규칙 선택은 사용자 결정 대기 | 사전 등록 2026-12-17 16:09 (tag `exp/nsmt-flif-neo-20261217-qa20-prereg`); 결과 2026-12-17 17:11 (tag `exp/nsmt-flif-neo-20261217-qa20`, Codex 결과 감사 AI) |
| E23 | (사용자 요청 12-21 "ETT 남은 12칸과 AD를 (b)로 재학습해줘. (아직 (b)가 확정은 아님. 결과를 보고 다시 논의)") 규칙 (b)로 main table 완성: ETT 남은 12칸(ETTh1 / ETTm1 × 4 horizon, ETTh2 / ETTm2 × H192 / 336; patience = 원래 NSMT의 dataset별 값 ETTh1 3 · ETTh2 2 · ETTm1 3 · ETTm2 2, VPE 1, 마지막 weight) × pop LIF (나) · Spikformer(DE) × seed 3개(72 run) + AD 4 dataset × 두 model × seed 3개(24 run; NSMT 상한, patience 3, `--test_last 1`로 마지막 weight도 test; 최저 weight field는 저장 N26 행과 같아야 함) + ETT 재현 gate 2. 등록: T1 규칙 (b) ETT 16칸 표, C1 F8 − D8 48쌍(better 32 / 48), C2 규칙 (b) − (a) 보고, T2 AD 표, C3 AD pop LIF − Spikformer(DE) 12쌍(A1 규칙), C4 마지막 − 최저 보고 | | C6, C7 | **완료 [N68]: C1 · C3 no clear difference, 규칙 (b)에서 SpikF line fail, 규칙 미채택**; 사용자 결정 2026-12-22 15:48: 규칙 (a) 채택(test를 본 뒤의 사후 선택) | 사전 등록 2026-12-21 17:38 (tag `exp/nsmt-flif-neo-20261221-qa21-prereg`); 판정기 v2 정정 18:06 (4f5a644cb); 결과 2026-12-22 15:34 (tag `exp/nsmt-flif-neo-20261222-qa21`; Codex 결과 감사 AL) |
| E24 | (사용자 요청 12-21 "세 task 성능을 올릴 값싼 방법 - multi-timescale query를 시도해보자") multi-timescale query의 validation 단계 screen: MQ-m(non-resetting branch-state query: 마지막 Neocortex 층의 query channel 4 block이 branch τ 4 / 8 / 16 / 32의 reset 없는 state를 하나씩 읽음; C5 이름과 맞지 않고, 감쇠 상태 query라는 점에서 Mega · RetNet과 겹침, 최초성 주장 없음) · MQ-s(unit마다 soma가 자기 block의 branch만 읽음, query는 그대로 reset 전 soma membrane; 남는 weight 시작값 = 행 합 2.0, 초기 soma 구동 크기는 block마다 달라짐) × MIT-BIH VAL=1(bias 끔 / 켬, seed 3개; F 5 run 새로) + ETT 규칙 (b)(ETTh1 / ETTm1 × H96 / H720 × seed 3개; F = 저장 qa21 행 12개, 행 hash 고정) = 41 run + 재현 gate 2. 정확도 판정은 validation 지표만(energy 조건은 test 입력 syops, 재현 gate는 test 열 포함 모든 field 비교; 새 행의 test 열은 screen 전에 열람하지 않음); 결론은 규칙 (b) 학습 조건에 한정. 등록: MIT-BIH label(±0.5 %p, 2 / 3)과 bar(+0.1 %p, 2 / 3), ETT label(R ±1 %, 8 / 12)과 bar(R ≤ −0.5 %, 7 / 12), energy ≤ 1.5, 반올림 보류; screen pass = worse 없음 + bar 하나 이상(energy ok) → 별도 등록 test 단계 확인(AD 포함; 둘 다 pass면 둘 다), 채택 아님; withheld는 넘기지 않음 | C4, C5, C6 | **screen 완료** [N66]: 여섯 읽기 모두 no clear difference; MQ-m stop, MQ-s pass(MIT-BIH bias 끔 bar 하나; 채택 아님); MQ-s test 단계 확인은 제안(새 seed · 새 run, 등록 아님) | 사전 등록 2026-12-22 00:17 (tag `exp/nsmt-flif-neo-20261222-qa22-prereg`; v0.3.38의 'HHMM' 자리표시 정정); 결과 2026-12-22 05:53 (tag `exp/nsmt-flif-neo-20261222-qa22`, Codex 결과 감사 AR) |
| E25 | (사용자 요청 12-21 2번 "[SWA (Stochastic Weight Averaging, Izmailov et al., UAI 2018)]를 일부 task에 대해서 진행해보자") SWA의 validation 단계 screen(원 논문 Algorithm 1에서 착안한 pretrained AdamW 변형; "원 알고리즘 그대로" 아님): F · Spikformer(DE) × MIT-BIH VAL=1 bias 끔(seed 42 / 7 / 2026; F 원본 = qa22, Spikformer(DE) 원본 = 새로 학습 S1) + ETT 규칙 (b) ETTh1 / ETTm1 × H96 / H720(seed 3개; 원본 = qa21). 저장 weight ŵ에서 K = ceil(B / 4) epoch(MIT-BIH 8, ETT run마다 1–5)를 base lr × 0.1 일정 lr의 새 AdamW로 더 학습하고 epoch 끝마다 capture, ŵ 포함 균등 평균, BN 재계산. 주 판정 SWA − A0(각 model의 자기 원본; validation 지표만), qa22와 같은 label · bar · energy · 반올림 규칙; 분해(평균 · 추가 학습 · BN 재계산)는 보고만. F pass면 별도 등록 test 단계 확인(비교하는 모든 model에 SWA), 채택 아님. S1 3 + S2 24 + S3 6 = 33 run. AD 없음. 사전 등록 전 smoke에서 Spikformer(DE) ETTh1 H96 seed 42 쌍의 validation 값을 이미 봄(log 0절) | C6 (성능 보조; 주장 문장과 직접 연결 없음) | **완료 [N67]: 두 model stop** | 사전 등록 2026-12-22 06:06 (tag `exp/nsmt-flif-neo-20261222-qa23-prereg`; Codex 계획 감사 AN, 코드 감사 AQ); S3 원본 pin 06:53 (tag `…-qa23-pins`); driver 정정 06:55; 결과 2026-12-22 07:24 (tag `exp/nsmt-flif-neo-20261222-qa23`; Codex 결과 감사 AT) |
| E26 | (사용자 요청 12-23 "[4. 통합 실험 우선순위]에 적힌 내용대로 진행. 최대한 빠르게 우선순위가 구분 없는 작업들을 병렬적으로 착수해줘") qa26, 학습 없음: 고정 weight state 개입. (A) E18 F checkpoint(ETTh2 H96, 입력 336 = prefix 240 + 최근 96, seed 3)에서 prefix / 최근 경계(b = 59)의 branch reset(R_d: 상태 0 + 증분 history 창을 b에서 자름) · soma reset(R_s) · 둘 다(R_ds = prefix 없는 계산과 bitwise 같음)와 prefix 교체(blank · donor · shuffle), 뒤 query → 중심화 score → Z → 예측 → MSE의 단계별 변화; L · FC는 보고만; naive reset(SpikeWeave 식, history 유지)은 보고만. (B) 저장 MIT-BIH F 10개 · ETT F 12개에서 branch별 readout 억제(전체 · carry만 · RMS 맞춤 · random)와 학습된 branch kernel 기술. 고정 weight 의존 ≠ 필요성(학습 때 없던 state = 분포 이동); 재학습 결과(E18 FR, F − M)와 나란히 읽음. 예상 B1 · gain은 weight 기술 값을 본 뒤 작성(따로 채점) | C1 · C4 · C7 | **완료** [N70]: (A) F Rd / Rds / blank / shuffle better (R −5.33 / −4.82 / −3.89 / −1.32 %, 3 / 3), Rs · donor no clear difference, 네 단계 모두 reached; (B) B1 τ4 상대 손해 큼 (MIT 끔 / 켬 / ETT shown), B3 MIT 반대 방향 shown (+0.54 / +0.69 %p, 여유 작음) · ETT ncd; 예상 주 항목 틀림 | 사전 등록 2026-12-23 01:46 (tag `exp/nsmt-flif-neo-20261223-qa26-prereg`; Codex 계획 감사 AZ); 결과 2026-12-23 03:08 (tag `exp/nsmt-flif-neo-20261223-qa26`; Codex 결과 감사 BG) |
| E27 | (사용자 요청 12-23 "[4. 통합 실험 우선순위]에 적힌 내용대로 진행. 최대한 빠르게 우선순위가 구분 없는 작업들을 병렬적으로 착수해줘") qa24, 학습 없음: X0-M + N64 쌍 score 분해. 저장 MIT-BIH checkpoint 20개(qa19와 같음)에서 마지막 Neocortex 층 soma spike가 그대로인 channel(I)의 graded membrane 변화만 query에 넣어도 score와 예측이 바뀌는가 — 관찰값(R)과 I 안 norm 통제(N) 각각 G1–G4, 같은 각도 회전 기준(rI · rIR), natural same-spike heads(보고); beat · source별 relative / common 성분 효과를 같은 관측 단위로 저장(local npz, 행에는 hash). qa19 지정 항목 정확 일치 gate. 성공해도 "graded query가 필요 / spike보다 낫다", "정답 과거 검색"은 쓰지 않음. 등록 전 실행 이탈(smoke checkpoint 2개, M 4,096 beat 1회) 공개 | C5 · C7 | 사전 등록 | 사전 등록 2026-12-23 01:46 (tag `exp/nsmt-flif-neo-20261223-qa24-prereg`; Codex 계획 감사 BA) |
| E28 | (사용자 요청 12-23 "[4. 통합 실험 우선순위]에 적힌 내용대로 진행. 최대한 빠르게 우선순위가 구분 없는 작업들을 병렬적으로 착수해줘") qa25 / X0, 학습 없음: N64(qa19) 개입의 ETT 확장. 저장 forecaster 24개(F · M × ETTh1 / ETTm1 × H96 / H720 × seed 42 / 7 / 2026; F = 규칙 (a) main table checkpoint, 최저 validation weight)에서 K/V와 window 정규화 통계를 고정하고 Neocortex 입력의 과거 구간(정규화 step [4k, 4k+4), k = 4 … 20)에 bump(A = 0.3 주, 1.0 보고)를 더한 뒤 뒤 patch query를 head별 원래 크기로 맞춰(nc) 넣음. Q1 상대 score(중심화 변화 ≥ 0.01 · 뒤집힘 ≥ 1 · 1위 변화 ≥ 1), Q2 예측 도달(dz_rel ≥ 0.01 · robust 방향 뒤집힘 ≥ 1), Q2r 상대 부분만 주입; dataset별 6 / 6 shown; 방향(Q3 · Q5aux · Q3p) 5 / 6. M은 구조 점검. flat head가 위치별 weight를 써서 예측 도달은 선택을 뜻하지 않음; 예상은 저장 causal 평가와 qa19를 본 뒤의 후속 예상 | C7 (접근 측정의 ETT 확장), C1 · C5 보조 | 사전 등록 | 사전 등록 2026-12-23 02:24 (tag `exp/nsmt-flif-neo-20261223-qa25-prereg`; Codex 계획 감사 BC) |
| E29 | (사용자 요청 12-23 "[4. 통합 실험 우선순위]에 적힌 내용대로 진행. 최대한 빠르게 우선순위가 구분 없는 작업들을 병렬적으로 착수해줘") X+(qa28): 정답 주소(생성기가 지정한 후보 slot)를 아는 합성 검색 과제(8 token × 32 sample: cue key → 후보 2개 + filler 4개 → query 위치 readout, 4 class)에서 N64식 개입(K/V 고정, head별 norm 통제 nc, 같은 각도 무작위 회전)이 cue가 가리키는 후보 쪽의 상대 score 이득(G; R1)과 예측 전환(R2)을 검출하는가. Neocortex는 value-blind(후보 value 차원 0), Hippocampus 입력의 cue token과 K/V의 cue 열 제거(평가 mode 기준 cue 경로는 Neocortex query뿐). 해석적 양성 · 음성 대조 5개(data seed 1, driver 첫 단계에서 처음 계산) + F / M / L × seed 5 = 15 run(폭 128). 진단의 방향 민감도 검증일 뿐 MIT-BIH의 정답 검색 · 정확도 이득 주장이 아님. pilot(data seed 9, 학습 seed 99, 30 epoch)에서 L도 과제를 풀었다 → 직접 query가 필요조건이라는 주장 불가. 판정 지표 v1 → v2 → v3 변경과 R2 전환 쌍 문턱 변경은 pilot seed 9의 해석적 대조를 본 뒤(log 0절) | C7 (진단 검증), C1 · C5 보조 | **완료** [N69]: detected in 5/5 registered F seeds, abs 5/5; 해석적 5개 · M / L 구조적 0 예상대로; L도 query 밖 경로로 과제를 풂 | 사전 등록 2026-12-23 01:36 (tag `exp/nsmt-flif-neo-20261223-qa28-prereg`; Codex 계획 감사 AY); 결과 2026-12-23 02:16 (tag `exp/nsmt-flif-neo-20261223-qa28`; Codex 결과 감사 BF) |
| E30 | (사용자 요청 12-23 "[4. 통합 실험 우선순위]에 적힌 내용대로 진행. 최대한 빠르게 우선순위가 구분 없는 작업들을 병렬적으로 착수해줘") X1(qa29): Neocortex 상태가 attention에 들어가는 경로. MIT-BIH 11 token, relative position bias off, 5 seed. C1 = F − Qs(graded 직접 query vs soma spike → Linear → BN → LIF query; Qs = 11-27 이전 기준 model과 같은 option, N10 3 seed의 5 seed 재실행, +147,456 parameter), C2 = Qs − QKs(핵심: spike-projected Q에서 Hippocampus K 유지 vs Neocortex spike로 K 대체; V는 Hippocampus), C3 = F − QKs(= C1 + C2, 독립 증거 아님). 신규 Qs 5 + QKs 5 = 10 run + F seed 42 재현 gate. SpikeWeave 재현이 아니며 Q/K 위상만 빌림. 기억 · 위치 · bias 주장 없음(memoryless 대조와 bias-on 없음) | C1 (직접 query 경로), SpikeWeave와의 routing 차이 | **완료** [N71]: MIT-BIH 11 token · bias 끔 · 5 seed, C1 F − Qs +0.252 %p (bar only), C2 Qs − QKs −0.294 %p (reverse bar only; QKs 평균이 높으나 정확도 주장 아님), C3 F − QKs −0.042 %p (not shown), 모두 no clear difference; F energy Qs의 0.891×, QKs의 0.885× (syops, attention matmul 제외); 예상 C2 방향 · C3 틀림 | 사전 등록 2026-12-23 02:13 (tag `exp/nsmt-flif-neo-20261223-qa29-prereg`; Codex 계획 감사 BB); 결과 2026-12-23 03:37 (tag `exp/nsmt-flif-neo-20261223-qa29`; Codex 결과 감사 BH) |
| E31 | (사용자 요청 12-23 "[4. 통합 실험 우선순위]에 적힌 내용대로 진행. 최대한 빠르게 우선순위가 구분 없는 작업들을 병렬적으로 착수해줘") qa27 M_cal: memoryless 대조(M, `rd_pop_lif_memd_nml`)의 Neocortex 세 site(emb · L0 · L1) 입력에 고정 scalar gain(학습 안 하는 buffer)을 곱해, 학습 data 고정 2,048개에서 같은 seed · 같은 초기 weight의 F 초기 spike 수에 맞춤(M은 초기 spike 0, gradient 0 텐서 4개). MIT-BIH 11 token, bias 끔, seed 42 / 7 / 2026 / 123 / 1024(5 run) + qa27 M seed 42 재현 gate + qa29 F seed 42 gate(공동 증거). A1 = F − M_cal (주), A2 = M_cal − M (부), seed마다 A1 + A2 = R(저장 F − M +0.281 %p, bar only; 독립 증거 · 기여율 아님); 학습 후 rho_neo 활성 분류(kept / partial / low_at_end). 맞추는 것은 초기 spike 수뿐(state 분포 · 최적화 경로는 같지 않음); "상태를 이어 가는 것이 정확도를 올린다" · "F − M 차이는 발화 부족 때문" 금지 | C1 (memoryless 대조의 공정성) | 사전 등록 | 사전 등록 2026-12-23 03:19 (tag `exp/nsmt-flif-neo-20261223-qa27-prereg`; Codex 계획 감사 BE) |
| E32 | (사용자 요청 12-23 "[4. 통합 실험 우선순위]에 적힌 내용대로 진행. 최대한 빠르게 우선순위가 구분 없는 작업들을 병렬적으로 착수해줘") qa30 SHD 외부 기전 검증: F(pop LIF (나) memd query)와 같은 backbone 재학습 대조 S(Neocortex 순서 shuffle) · P(memoryless + 학습 절대 위치) · L(late additive fusion) · M(memoryless) · D(Spikformer(DE)), 6 조건 × seed 42 / 7 / 2026 / 123 / 1024 = 30 run(50 epoch, D 128, lr 1e-3, 화자 9 validation 최고 weight로 test 1회) + F · D gate 2 run + 특징 분류기(보고만). Neocortex population neuron은 정확한 선형 recurrence(`--neo_linrec 1`). 판정 = test accuracy ±0.5 %p · 4/5, bar +0.1 %p · energy ≤ 1.5×, M · P 활성 검사(rho_neo ≥ 0.1 × F). SpikeWeave 96.43 %는 목표 아님(protocol 다름); "SHD에서 경쟁력" · "순서 정보 사용 입증" · F − M / F − D를 기억 효용으로 읽기 금지 | C1 · C4 (외부 dataset 기전 검증) | 사전 등록 | 사전 등록 2026-12-23 03:34 (tag `exp/nsmt-flif-neo-20261223-qa30-prereg`; Codex 계획 감사 BD) |

---

## 6. 수치 등록부

숫자는 여기에만 둔다. "출처"는 log 항목 시각, 결과 파일, tag다.

| ID | 내용 | 값 | 설정 | 출처 |
|---|---|---|---|---|
| N01 | ETT 16칸 평균 MSE / MAE, 우리 vs SpikF | 0.3682 / 0.3804 vs 0.3700 / 0.3819 (margin +0.00183 / +0.00149); MSE 기준 우리가 낮은 칸 10 / 16; 비교 8행 모두 통과; energy 20.13 µJ = SpikF의 0.0222배 | 최종 | 2026-12-08 23:15; `forecasting/results/flif-v1-ett-hd01-summary.md`; tag `exp/nsmt-flif-neo-20261208-hd01` |
| N02 | 우리 MSE가 SpikF보다 낮지 않은 칸 | 6칸: ETTh1 96, ETTh1 192, ETTh2 720, ETTm1 720, ETTm2 96, ETTm2 192 | 최종 | 같음 |
| N03 | Neocortex 제거, 입력 96 (H720, 4 dataset, 12쌍) | R −0.708 %, full 낮음 10 / 12, no clear difference, margin +0.00323 / +0.00104 (채택 기준 통과), energy 0.999배 | 최종 | 같음 |
| N04 | Neocortex 제거, 입력 336 (ETTh1 / ETTm1, 6쌍) | R −4.386 %, 5 / 6, **better**, margin +0.02030 / +0.00793; G(336) −3.407 %p (grows) | 최종 | 같음 |
| N05 | Neocortex 제거, 입력 720 (ETTh1 / ETTm1, 6쌍) | R +0.089 %, 3 / 3, no clear difference (ETTh1 −4.35 %, ETTm1 +4.53 %); G(720) +1.069 %p, no change. 입력 720 − 입력 96 (같은 6칸): full R +5.011 % (worse), w/o +4.317 % (no clear difference) | 최종 | 같음 |
| N06 | MIT-BIH 순서 / 기억 대조 (macro-F1, seed 42 / 7 / 2026) | pop LIF (나) 91.71 (accuracy 98.42, 7.86 µJ); − 기억 없는 대조 +0.35 %p (3 / 3, no clear difference); − 순서 섞은 대조 +0.67 %p (3 / 3, **better**); − Spikformer(DE) +0.51 %p (3 / 3, **better**); test 때 순서 섞기 −18.93 %p, 기억 끄기 −41.34 %p | 구 (P32 / S16) | 2026-11-30 10:58; `classification/results/flif-v1-cls-ctl/summary.md`, `flif-v1-cls-ctl-order.md`; tag `exp/nsmt-flif-neo-20261130-ctl` |
| N07 | Sleep-EDF 순서 / 기억 대조 (macro-F1, fold 5) | pop LIF (나) 74.70; − 기억 없는 대조 +0.71 %p (4 / 5); − 순서 섞은 대조 +0.45 %p (2 / 5); − Spikformer(DE) +0.67 %p (3 / 5); 모두 no clear difference, 채택 기준 통과; test 때 순서 섞기 −5.28 %p (5 / 5 fold 하락), 기억 끄기 −13.55 %p | 구 | 같음 |
| N08 | ETTh1 / ETTm1 순서 / 기억 대조 (12쌍) | 순서 이득 R −0.38 %, 9 / 12, margin +0.0015 / +0.0011 (채택 기준 통과, ETTm1이 만든 이득); 기억 이득 R +0.08 %, 기준 미달; ETTh1에서 pop LIF (나)가 Spikformer(DE)보다 나쁨 (R +1.52 %); test 때 순서 섞기 r +0.40 % (9 / 12), 기억 끄기 +0.89 % (12 / 12) | 구 (P32, head 정규화 없음) | 2026-12-02 02:44; `forecasting/results/flif-v1-ett-m1-order.md` |
| N09 | token 평균 head (순서를 head가 못 봄) | 순서 섞은 대조 대비 ETTm1 R −11.92 % (6 / 6), ETTm2 −3.27 % (6 / 6); test 때 순서 섞기 r +66.76 % | 구 | 2026-12-02 02:44 |
| N10 | Neocortex readout 비교 (pop LIF, seed 3) | MIT-BIH: memd 91.71 / 7.86 µJ; spike 91.39 / 8.85 µJ; membrane via q_linear (가) 91.34 / 15.31 µJ; memd − spike +0.33 %p (2 / 3, no clear difference); memd − (가) +0.37 %p (3 / 3, no clear difference). ETT: memd − spike R +0.28 % (spike 쪽이 낮은 쌍 10 / 12, no clear difference) | 구 | 2026-11-29 04:18; `classification/results/flif-v1-mitbih-rd/summary.md` |
| N11 | DH-SNN Neocortex vs pop LIF (나) | ETT R −0.33 % (6 / 12), MIT-BIH +0.08 %p (2 / 3), 둘 다 no clear difference; ETT에서 공식 초기값 DH는 10 / 12 run에서 세 layer 모두 spike 0; τ 초기값을 맞춘 DH: R −0.50 % (7 / 12), 이득 없음 | 구 (P32) | 2026-12-02 11:39, 15:57 |
| N12 | learnable τ | 채택 안 함 (이득 없음) | 구 | 2026-12-01 14:18, 2026-12-02 02:44 |
| N13 | accumulation aux를 학습 손실로 | ETT 켬 − 끔 R −0.40 ~ +0.52 % (no clear difference); MIT-BIH 91.71 → 91.37; AD AUC-PR +0.02 %p; SMD Neocortex 발화율 0.052 → 0.245 (상한 100, seed 3개 평균) | 구 | 2026-11-29 04:18; 2026-12-03 09:30; `anomaly_detection/results/flif-v1-ad-ep100/raw.txt` (`rho_neo`) |
| N14 | NSMT 저주파 aux 켬 / 끔 | ETT R +0.11 ~ +0.46 %, MIT-BIH −0.34 ~ +0.07 %p (모두 차이 없음); ETT Neocortex 발화율 0.032–0.037 → 0.130–0.143 | 이전 기준 model | 2026-11-19 10:51 |
| N15 | aux target을 자기 patch로 설명하는 R² (AD 학습 data) | SMD(원 patch) 1.000; MSL 0.892 / SMAP 0.808 / PSM 0.971 (과거를 더하면 +0.057 / +0.107 / +0.016); accumulation aux target(t − 3)은 0.002–0.115 | 분석 | 2026-12-09 19:40; `anomaly_detection/diag_aux_target_r2.py`, `anomaly_detection/results/aux-target-r2-20261209.txt` |
| N16 | AD | test 때 Neocortex 출력을 0으로: AUC-PR −0.02 / −0.07 %p; SMAP AUC-PR 11.88 < 무작위 12.79; vs Spikformer(DE) AUC-PR −0.01 / +0.01 %p; ETT recipe 적용 시 AUC-PR −1.99 %p (0 / 12) | 상한 10 / NSMT 상한 | 2026-12-03 09:30, 19:02; 2026-12-09 11:35 |
| N17 | NSMT preprint 표 값 | Table 1 IAND vs ADD (ETTh1 0.435 / 21.49 µJ vs 0.445 / 234.98 µJ; ETTm2 0.279 / 41.36 vs 0.284 / 508.72); Table 5 MIT-BIH 98.45 / 91.91 / 19.05 µJ; Table 6 41.90 vs 1050.41 µJ; Table 8 (A / B / C) ETTm1 0.446 / 0.451 / 0.454, SMD 86.94 / 86.73 / 86.69 | preprint | `NSMT/papers/NSMT.pdf` |
| N18 | ETT dataset 평균 MSE, 우리 vs NSMT preprint | ETTh1 0.4373 vs 0.435; ETTh2 0.3693 vs 0.365; ETTm1 0.3854 vs 0.380; ETTm2 0.2806 vs 0.279 (4개 모두 우리가 높음) | 최종 vs preprint | N01 출처 + `NSMT.pdf` Tables 2 / 4 / 13 / 14 |
| N19 | E1 주 비교 (최종 설정, ETTh1 / ETTm1 × H96 / H720 × seed 3 = 12쌍) | O1 F − 순서 섞은 대조 R −0.37 %, 8 / 12, no clear difference, margin +0.00189 / +0.00021 (기준 below); O2 F − 기억 없는 대조 R +0.08 %, 6 / 12, margin −0.00029 / −0.00097 (below); O3 F − Spikformer(DE) R −0.50 %, 9 / 12, margin +0.00243 / +0.00036 (below); energy 배율 0.998–1.004; 결정: 순서 / 기억 / Neocortex 기여 모두 not shown | 최종 | 2026-12-10 04:38; `forecasting/results/flif-v1-ett-ordctl-summary.md`, `-decision.json`; tag `exp/nsmt-flif-neo-20261210-ordctl` |
| N20 | E1 dataset별 (6쌍, 보고) | O1 ETTh1 −1.56 % (6 / 6, **better**, +0.00719 / +0.00314 pass), ETTm1 +0.83 % (2 / 6); O2 ETTh1 −0.61 % (4 / 6), ETTm1 +0.77 % (2 / 6); O3 ETTh1 −1.23 % (6 / 6, **better**, +0.00560 / +0.00242 pass), ETTm1 +0.23 % (3 / 6) | 최종 | 같음 |
| N21 | E1 test 때 의존 (F, 12 run) | body 순서 섞기 r +6.18 % (+0.40 .. +14.85, 12 / 12, relies; ETTh1 H96 +1.27, H720 +0.70, ETTm1 H96 +12.18, H720 +10.56); 기억 끄기 +7.66 % (+2.32 .. +23.79, 12 / 12, relies); Spikformer(DE)·기억 없는 대조는 0 (점검) | 최종 | 같음; `flif-v1-ett-ordctl-order.md` |
| N22 | E2 recall probe (R² 12 run 평균; K = F − 대조) | d = 2 / 3 / 4: F 0.549 / 0.497 / 0.429 vs input 0.351 / 0.164 / 0.112; K_mem +0.197 / +0.331 / +0.314, K_dyn +0.197 / +0.332 / +0.316 (모두 12 / 12); d = 8, 16, 20 shown (12 / 11 / 11), d = 6, 12 not shown (6 / 12, 0 이하는 모두 ETTh1); 기억 범위 4 token (16 sample); d = 0 F 0.616 vs input 0.9995; ETTm1 d = 20 F 0.559 vs input 0.049; Fmemoff·M은 모든 lag에서 input과 0.003 이내 | 최종 | 같음; `flif-v1-ett-ordctl-probe.md` |
| N23 | E1 칸별 평균 MSE (F / 순서 섞음 / 기억 없음 / Spikformer(DE)) | ETTh1 H96 0.3792 / 0.3811 / 0.3799 / 0.3810; ETTh1 H720 0.4630 / 0.4755 / 0.4678 / 0.4724; ETTm1 H96 0.3168 / 0.3153 / 0.3161 / 0.3154; ETTm1 H720 0.4623 / 0.4570 / 0.4564 / 0.4623; energy 20.17–20.29 µJ; Neocortex 발화율 0.0532 / 0.0246 / 0.0005 / — | 최종 | 같음 |
| N24 | E3 Neocortex 제거, 입력 336 H720 (E1: ETTh2 / ETTm2 6쌍; E2: 4 dataset 12쌍) | E1: R −0.495 %, full 낮음 4 / 6, no clear difference, margin +0.00179 / −0.00044 (기준 fail), energy 1.003배; G(336) −0.058 %p (5 / 1, no change) → not supported. dataset별 R: ETTh1 −3.87 %, ETTh2 +1.07 %, ETTm1 −4.90 %, ETTm2 −2.06 %. E2: R −2.441 %, 9 / 12, **better**, margin +0.01105 / +0.00375 (pass), energy 1.001배; G(336) −1.732 %p (10 / 2, grows) → supported. 입력 336 − 입력 96 (ETTh2 / ETTm2 6쌍): full R −7.657 %, w/o −7.621 % (둘 다 6 / 0, better) | 최종 | 2026-12-10 17:12; `forecasting/results/flif-v1-ett-abl336b-summary.md`, `-decision.json`; tag `exp/nsmt-flif-neo-20261210-abl336b` |
| N25 | AD: ETT recipe를 aux model에 (SMD / PSM, 상한 100, 6쌍) | K1 aux + recipe − aux: AUC-PR −3.25 %p (0 / 6, **worse**, 기준 below), PA-F1 +0.99 %p (6 / 0, no clear difference, 기준 pass), energy 1.091배; K2 aux + recipe − pop LIF (나) + recipe: −0.06 / +0.01 %p; K3 aux − pop LIF (나): +0.08 / +0.28 %p (둘 다 no clear difference); recipe를 넣으면 validation MSE 약 6배, test 때 Neocortex 출력을 0으로 해도 AUC-PR이 내려가지 않음 (감소 0 / 6) | AD 후보 (상한 100) | 2026-12-10 17:12; `anomaly_detection/results/flif-v1-ad-aux-summary.md`, `-decision.json`; tag `exp/nsmt-flif-neo-20261210-adaux` |
| N26 | AD: pop LIF (나) − Spikformer(DE), NSMT 상한 (4 dataset × 3 seed = 12쌍; S1) | AUC-PR 21.05 vs 21.09, d −0.04 %p (6 / 6, no clear difference, 기준 below); PA-F1 82.23 vs 83.68, d −1.45 %p (4 / 8, **worse**; SMD −1.87, MSL −0.44, SMAP −3.43, PSM −0.04); energy 1.031배; 무작위 점수 AUC-PR 13.81, PA-F1 88.53; 상한 10 (S0): −0.01 / −0.64 %p (둘 다 no clear difference) | NSMT 상한 | 2026-12-10 17:12; `anomaly_detection/results/flif-v1-ad-sfdecap-summary.md`, `-decision.json`; tag `exp/nsmt-flif-neo-20261210-adnsaux` |
| N27 | AD: NSMT AD aux (SMD α 0.2 / keep 0, PSM α 0.9 / keep 0.25)를 pop LIF (나)에, 상한 100, 6쌍 | Neocortex 발화율 NSMT aux / aux 없음 4.129배 (6 / 0, higher; SMD 0.052 → 0.227, PSM 0.096 → 0.377), hippocampus 0.944배 (no clear change); NSMT aux / accumulation aux: Neocortex 0.886배 (1 / 5), hippocampus 1.031배 (둘 다 no clear change); accumulation aux / aux 없음 Neocortex 4.659배; 정확도 N1 (− accumulation aux) AUC-PR −0.09, PA-F1 −0.08 %p; N2 (− aux 없음) −0.01 / +0.20 %p (모두 no clear difference); energy 1.020배 (aux 없음 대비) | AD 후보 (상한 100) | 2026-12-10 17:12; `anomaly_detection/results/flif-v1-ad-nsaux-summary.md`, `-decision.json`, `-firing.md`; tag `exp/nsmt-flif-neo-20261210-adnsaux` |
| N28 | MIT-BIH: ETT 최종 설정 요소를 pop LIF (나)에 (기준 patch 32 / stride 16, recipe 없음, 91.71 %), seed 3쌍 | (A) head wd 10 + head dropout 0.1: macro-F1 91.14 %, d −0.57 %p (0 / 3, worse), energy 15.36 µJ = 1.955배 (hippocampus 입력 LIF 발화 약 0.18–0.19 → 0.61–0.62); (B) patch 8 / stride 4 (token 46): 89.68 %, d −2.03 %p (0 / 3, worse), energy 24.56 µJ = 3.125배, class S F1 −6.44 %p; 둘 다 채택 기준 below | 분류 후보 | 2026-12-10 20:42; `classification/results/flif-v1-mitbih-mitreg-summary.md`, `-decision.json`; tag `exp/nsmt-flif-neo-20261210-mitreg-ab` |
| N29 | MIT-BIH: (A)+(B) = patch 8 / stride 4 + head wd 10 + head dropout 0.1, pop LIF (나), seed 3쌍 (기준 N28과 같음) | macro-F1 88.87 %, d −2.84 %p (0 / 3, worse), energy 55.41 µJ = 7.050배, 채택 기준 below; (A)+(B) − (B) −0.81 %p (0 / 3, worse, 보고만); class S F1 −8.92 %p; hippocampus 입력 LIF 발화 (B) 약 0.19–0.21 → 약 0.61–0.63 | 분류 후보 | 2026-12-10 21:40; `classification/results/flif-v1-mitbih-mitreg-c-summary.md`, `-c-decision.json`; tag `exp/nsmt-flif-neo-20261210-mitreg-c` |
| N30 | E2(입력 336 H720, 4 dataset × seed 3 = 12쌍, F − Spikformer(DE))의 같은 checkpoint validation과 마지막 epoch (사후) | 선택 checkpoint의 validation L1 R +0.469 % (F 우세 2 / 12), validation MSE R +0.649 % (3 / 12; Codex 재계산), 마지막 epoch test MSE R +0.902 % (3 / 12); 선택 epoch 0인 run: F 10 / 12, D 5 / 12; 같은 checkpoint test MSE R −2.441 % (9 / 12, [N24]와 같음) | 최종 (사후) | 2026-12-10 19:48, 23:11; `forecasting/c3audit_20261210/` (`valcurve.py`, `becorr.py`) |
| N31 | 기억 없는 대조 M − Spikformer(DE), 입력 96 (ETTh1 / ETTm1 × H96 / H720 × seed 3 = 12쌍; 저장 run을 사후에 짝지음) | R −0.572 %, M 우세 8 / 12, no clear difference; margin MSE +0.002726 / MAE +0.001332 (채택 기준 pass); energy 0.9956배. 같은 12쌍의 F − M은 R +0.08 % [N19] | 최종 (사후) | 2026-12-10 19:48, 23:11; `forecasting/c3audit_20261210/ordpairs.py`; `forecasting/results/flif-v1-ett-{ordctl,hd01-wo96,hdrop0.1,hdrop0.1h96}/raw.txt` |
| N32 | MIT-BIH: head 정규화를 ETT와 같은 step당 세기로 (head wd 0.5 / 1 + head dropout 0.1), patch 32 / stride 16, pop LIF (나), seed 3쌍 (기준 N28과 같음) | (A05) wd 0.5: macro-F1 91.17 %, d −0.55 %p (0 / 3, worse), energy 1.251배, 기준 below; (A1) wd 1: 91.33 %, d −0.39 %p (0 / 3, no clear difference), energy 1.360배, 기준 below; (A05) − (A10) +0.03, (A1) − (A10) +0.19 %p (보고, 둘 다 no clear difference); head 평균 |w| 기준 0.37–0.39 → wd 0.5 0.11, wd 1 0.086, wd 10 0.036; hippocampus 입력 LIF 발화 0.19 → 0.30 / 0.35 | 분류 후보 | 2026-12-10 23:18; `classification/results/flif-v1-mitbih-mitwd-s1-summary.md`, `-s1-decision.json`; tag `exp/nsmt-flif-neo-20261210-mitwd-s1` |
| N33 | MIT-BIH Neocortex 발화와 test 중 개입 (저장된 pop LIF (나), 학습 없음; token 11 / 23 / 46 = patch 32 / 16 / 8, seed 3개씩) | token 11: 발화율 embedding LIF 0.0239, Mem.0 0.0518 (Mem.1 0.1706은 안 쓰임); 침묵 channel embedding 43.8 %, Mem.0 36.3 %; query stream 분산의 spike 몫 0.6564, u0 몫 0.2875; macro-F1 drop(%p, 3 seed 모두 > 0): 평균값 대체 +14.53, 무작위 spike +14.83, sample 교환 +21.90, 0 대체 +24.46, embedding만 평균 +5.99, Mem.0만 평균 +9.01. token 23 / 46: Mem.0 발화 0.0835 / 0.1085, 평균값 대체 drop +27.09 / +41.42, normal macro-F1 90.28 / 89.68 (token 11: 91.71) | 분류 후보 (측정) | 2026-12-10 23:36; `classification/results/flif-v1-mitbih-neofire.md`, `.json`; `classification/neo_fire_eval.py` |
| N34 | E8 (a) 학습 안 한 weight 대조: recall probe R² (최종 설정, ETTh1 / ETTm1 × H96 / H720 × seed 3 = 12 run, 입력 96, 학습 없음, 사전 등록) | d = 2 / 3 / 4: 학습 model 0.549 / 0.497 / 0.429, 학습 전(같은 seed 초기 weight, BatchNorm 통계만 다시 잼) 0.480 / 0.446 / 0.388, 학습 전 + token 사이 state 없음 0.352 / 0.165 / 0.113, 현재 token만 0.351 / 0.164 / 0.112; 학습 전 동역학의 몫(학습 전 − state 없음) +0.129 / +0.282 / +0.276 (모두 12 / 12, shown); 학습이 늘린 몫(학습 model − 학습 전) +0.069 / +0.051 / +0.041 (모두 12 / 12; d = 2, 3 shown, d = 4 not shown, 기준 0.05); 학습 model이 현재 token보다 더 담는 몫 중 학습 전에 이미 있는 비율 65 / 85 / 87 %; 기본 BatchNorm 통계 변형 0.461 / 0.436 / 0.411; 학습 전 test MSE 0.70–0.76 (학습 model 0.31–0.47) | 최종 | 2026-12-11 01:37; `forecasting/results/flif-v1-ett-probeinit.md`, `.json`; `classification/probe_ab.py` |
| N35 | MIT-BIH: patch 8 / stride 4 (token 46) + 약한 head 정규화 (head wd 0.5 / 1 + head dropout 0.1), pop LIF (나), seed 3쌍 (기준 N28과 같음) | (C05) wd 0.5: macro-F1 89.34 %, d −2.37 %p (0 / 3, worse), energy 31.97 µJ = 4.067배, 기준 below; (C1) wd 1: 89.41 %, d −2.30 %p (0 / 3, worse), 35.89 µJ = 4.566배, below; 보고: (C05) − (B: patch 8만) −0.33, (C1) − (B) −0.27 %p (둘 다 no clear difference, energy 1.302 / 1.461배); (C1) − (C10: patch 8 + wd 10) +0.54 %p (3 / 3, better, 0.648배); class S F1 76.84 / 77.37 (기준 84.25); hippocampus 입력 LIF 발화 0.30 / 0.35 (기준 0.19) | 분류 후보 | 2026-12-11 02:15; `classification/results/flif-v1-mitbih-mitwd-s2-summary.md`, `-decision.json` |
| N36 | MIT-BIH: head dropout 0.1만 / head wd 0.5만 / head wd 1만 (N32을 성분별로 분리), patch 32 / stride 16, pop LIF (나), seed 3쌍 (기준 N28과 같음, macro-F1 91.71 %) | (D) dropout만: 91.25 %, d −0.46 %p (0 / 3, no clear difference), energy 1.008배, 기준 below; (W05) wd 0.5만: 91.52 %, d −0.19 %p (0 / 3, no clear difference), 1.246배, below; (W1) wd 1만: 91.41 %, d −0.30 %p (양 2 / 음 1, no clear difference), 1.341배, below; 보고: 함께 적용 [N32] − 성분 하나: (A05) − (W05) −0.35, (A05) − (D) −0.08, (A1) − (W1) −0.09, (A1) − (D) +0.07 %p (모두 no clear difference); 상호작용(함께 − dropout만 − wd만 + 기준) wd 0.5 +0.11, wd 1 +0.38 %p; hippocampus 입력 LIF 발화 기준 0.187 → (D) 0.190, (W05) 0.297, (W1) 0.339; class F F1 기준 80.54 → (D) 78.63, (W05) 80.05, (W1) 78.96 | 분류 후보 | 2026-12-11 02:30; `classification/results/flif-v1-mitbih-mitsep-summary.md`, `-decision.json`; tag `exp/nsmt-flif-neo-20261211-mitsep` |
| N37 | E8 (b) amnesic probe: 학습 model의 query에서 probe가 2–4 token 전 원 token을 읽는 k개 방향(표준화 + whitening 공간의 cross-covariance 위 k개, LEACE 방식)을 test 때 모든 token에서 지움 vs 같은 공간의 무작위 k차원 5개 (최종 설정, ETTh1 / ETTm1 × H96 / H720 × seed 3 = 12 run, 입력 96, 학습 없음, 사전 등록) | k = 8(주): 지운 뒤 다시 맞춘 R² d = 2 / 3 / 4 0.0003 / 0.0001 / 0.0003 (지우기 전 0.549 / 0.497 / 0.429, 무작위 지운 뒤 0.473 / 0.429 / 0.374); test MSE 변화 probe 방향 +2.29 %, 무작위 +1.19 %, 차이 G +1.10 % (양수 7 / 12, not shown; 기준 평균 ≥ 1 %이고 8 / 12 이상); MAE G +0.79 % (7 / 12); 현재 token 방향 +1.93 %; 지운 표준화 state 분산 probe 0.383, 무작위 0.158, 현재 0.270; dataset별(등록 안 한 보고): ETTh1 G −1.62 / −2.08 % (H96 / H720; probe +0.15 %, 무작위 +1.99 %, 현재 −0.20 %; 지운 분산 0.282 / 0.212), ETTm1 G +2.78 / +5.31 % (probe +4.43 %, 현재 +4.06 %, 무작위 +0.38 %; 지운 분산 0.484 / 0.104; 지우기 전 R² 0.77 / 0.74 / 0.70); k = 4: G +1.47 % (6 / 12), k = 16: +0.48 % (6 / 12), 둘 다 not shown | 최종 | 2026-12-11 02:33; `forecasting/results/flif-v1-ett-probeamn.md`, `.json`, `flif-v1-ett-probeamn/`; `classification/probe_ab.py`; tag `exp/nsmt-flif-neo-20261211-probeab` |
| N38 | E6 ETT H720 원인 분리 (최종 recipe, ETTh1 / ETTh2 / ETTm1 / ETTm2 × seed 3 = 12쌍, 사전 등록): F = pop LIF (나), U = Neocortex neuron / layer 없이 query만 Neocortex 입력 전류 u0에서 받음, M = 기억 없는 대조, D = Spikformer(DE) | 입력 96: F − U R −0.63 % (낮은 쌍 8 / 12, no clear difference; MSE / MAE 차 +0.0028 / +0.0012, bar pass), U − D −0.06 % (4 / 12, ncd, bar fail), M − U −0.53 % (7 / 12, ncd); 입력 336: F − U −2.74 % (7 / 12, ncd; +0.0127 / +0.0054, bar pass; ETTh1 −4.64 / ETTh2 +0.29 / ETTm1 −4.90 / ETTm2 −1.72), U − D +0.37 % (6 / 12, ncd, bar fail), M − U −1.01 % (7 / 12, ncd); F − U 길이 변화 −2.12 %p (6 / 12, no change); 보고: F − D 입력 96 −0.71 % (10 / 12, ncd) / 336 −2.44 % (9 / 12, better), F − M 96 −0.10 % (ncd) / 336 −1.72 % (8 / 12, better; ETTh1 −5.06); 100 × ln(F / D) = 100 × ln(F / U) + 100 × ln(U / D): 입력 96 −0.72 = −0.64 − 0.08, 입력 336 −2.53 = −2.87 + 0.35; energy U / F 0.997 (96), 0.996 (336); 입력 336에서 고른 checkpoint가 첫 epoch(best epoch 0)인 칸 F 10 / 12, U 6, M 8, D 5 (입력 96 F 0 / 12) | 최종 | 2026-12-11 02:43; `forecasting/results/flif-v1-nqu-summary.md`, `-decision.json`; tag `exp/nsmt-flif-neo-20261211-nqu` |
| N39 | E6 MIT-BIH 원인 분리 (분류 후보 설정 patch 32 / stride 16, seed 3쌍, 사전 등록; 모델 이름은 N38과 같음) | F − U +0.67 %p (+0.92 / +0.46 / +0.64, better, energy F / U 1.048배, bar pass); U − D −0.16 %p (ncd); M − U +0.32 %p (ncd); 보고 F − M +0.35 (ncd), F − D +0.51 (better); macro-F1 F 91.71, U 91.04, M 91.36, D 91.20 % | 분류 후보 | 2026-12-11 02:43; 같은 summary; `classification/results/flif-v1-mitbih-nqu/raw.txt` |
| N40 | 입력 336 checkpoint 선택 분석 (사후, 학습 없음; H720, 최종 recipe, 저장 run의 `val_inner.csv` / RESULT; F = pop LIF (나), M = 기억 없는 대조, U = Neocortex 층만 뺀 model, D = Spikformer(DE)) | F의 validation L1 최저 시점(3 seed 평균, epoch): 입력 96 ETTh1 6.25 / ETTh2 3.34 / ETTm1 5.83 / ETTm2 2.33, 입력 336 1.59 / 0.67 / 0.58 / 0.67. 입력 336에서 끝 validation / 최저 − 1 = +3.54 / +3.41 / +2.04 / +4.42 % (입력 96: +0.64 / +2.44 / +0.25 / +0.60 %). train L1 첫 epoch → 끝: ETTm1 입력 336 0.4345 → 0.3785, 입력 96 0.4688 → 0.4341. params ETTm1 1.138 M → 3.902 M. ETTm1 입력 336의 최저 시점 / 고른 test MSE / 마지막 test MSE: F 0.58 / 0.4244 / 0.4516, M 0.83 / 0.4271 / 0.4664, U 1.17 / 0.4463 / 0.4664, D 4.33 / 0.4462 / 0.4516; ETTh1: F 1.59 / 0.4678 / 0.5046, M 2.84 / 0.4940 / 0.4919, U 2.59 / 0.4914 / 0.4994, D 5.75 / 0.4866 / 0.4962. 입력 336 12 run(4 model × 3 seed)의 Spearman(validation 최저값, test MSE): ETTh1 −0.01, ETTm1 +0.27, ETTh2 +0.53, ETTm2 −0.51 (모두 p > 0.05) | 최종 recipe, 사후 (등급 C) | 2026-12-11 19:12; `forecasting/qa_20261211/sel_curves_fd.txt`, `sel_curves_mu.txt`, `sel_time_vs_test.txt` |
| N41 | E8 (b) dataset별 보고 (등록하지 않은 보고 + 사후 계산; k = 8, 입력 96; ETTh1 / ETTm1 각 6 run 평균) | 2 / 3 / 4 token 전 R²: 현재 token만 ETTh1 0.196 / 0.051 / 0.083, ETTm1 0.507 / 0.278 / 0.141; 학습 model state ETTh1 0.331 / 0.254 / 0.161, ETTm1 0.768 / 0.740 / 0.696; 학습 전 ETTh1 0.285 / 0.228 / 0.139, ETTm1 0.675 / 0.664 / 0.637. test MSE 변화: 과거 방향 지우기 ETTh1 +0.15 %, ETTm1 +4.43 %; 무작위 +1.99 %, +0.38 %; 현재 token 방향 −0.21 %, +4.06 %. 지운 표준화 분산(과거 / 무작위, run별): ETTh1 0.189–0.342 / 0.176–0.229, ETTm1 0.430–0.517 / 0.085–0.112. test 때 state 끄기(H96 / H720): ETTh1 +4.41 / +6.52 %, ETTm1 +10.94 / +8.78 %. lag 8 / 12 / 16 step 자기상관(7 변수 평균, train 구간): ETTh1 0.538 / 0.498 / 0.520, ETTm1 0.868 / 0.802 / 0.735 | 최종 recipe, 사후 (등급 C) | 2026-12-11 19:12 (7절), 02:33; `forecasting/results/flif-v1-ett-probeamn.md`, `flif-v1-ett-probeinit/`, `flif-v1-ett-ordctl-order.json`, `forecasting/qa_20261211/ett_acf.txt` |
| N42 | E8 (c) MIT-BIH part p: 위치별 recall probe(lag와 token 위치마다 ridge 하나; beat 사이 차이만 잼)와 학습 안 한 weight 대조 (분류 후보 설정 patch 32 / stride 16 = token 11개, seed 42 / 7 / 2026, 사전 등록; 판정 = 평균 ≥ 0.05이고 3 / 3 양수) | 2 / 3 / 4 token 전 R²: 현재 token만 0.3949 / 0.2336 / 0.1502; 기준 model 0.7969 / 0.7765 / 0.7714; 같은 weight에서 기억 끔 0.4303 / 0.2678 / 0.1882; 기억 없는 대조(재학습) 0.4150 / 0.2611 / 0.1837; 학습 안 한 model 0.7171 / 0.6996 / 0.6827; 그 model에서 기억 끔 0.3953 / 0.2333 / 0.1498. 기준 − 기억 없는 대조 +0.3819 / +0.5154 / +0.5877 (shown), 기준 − 기억 끔 +0.3667 / +0.5087 / +0.5831 (shown), 기준 − 학습 안 한 model +0.0798 / +0.0769 / +0.0887 (shown), 학습 안 한 model − 기억 끔 +0.3218 / +0.4663 / +0.5328 (shown); 모두 3 / 3. 연속 통과 범위 10 token(목록 끝). 위치를 합친 probe(보고): 기준 model 0.7376 / 0.6891 / 0.6570, 판정 같음. test 때 기억 끄기 macro-F1 −41.34 %p (−42.73 / −38.86 / −42.43), 예측이 바뀐 beat 13.0–14.1 % | 분류 후보 설정, 학습 없음, 사전 등록 (등급 B; 예상은 seed 42 smoke 뒤) | 2026-12-11 19:59 (2절), 사전 등록 19:47; `classification/results/flif-v1-mitbih-probec-p.md`, tag `-probec` |
| N43 | E8 (c) MIT-BIH part b: 기준 model의 Neocortex 출력에서 2–4 token 전 token을 읽는 방향을 token 위치(t ≥ 2)마다 k개 지움(LEACE 꼴, 위치별 평균 state 불변) vs 지운 분산을 맞춘 무작위 방향 5벌(주 대조) / 균등 무작위 5벌 (seed 42 / 7 / 2026, 사전 등록; 판정 = 평균 G ≥ +0.5 %p이고 2 / 3 이상 양수) | macro-F1 하락(%p): k = 32 과거 방향 +8.40 (+11.25 / +6.40 / +7.54), 분산 맞춘 무작위 +6.68 (+7.46 / +6.34 / +6.22), 균등 무작위 +0.19, 현재 token 방향 +1.83; **G +1.72 (+3.79 / +0.06 / +1.32) → shown**. 보고: k = 16 G +1.76 (+3.20 / −0.17 / +2.24) shown, k = 64 G +0.69 (+3.23 / −0.81 / −0.34) not shown. 지운 분산 비율 k = 32: 과거 0.600, 분산 맞춘 0.600, 균등 0.026, 현재 0.366. 다시 맞춘 R²(2 / 3 / 4 token 전): 지우기 전 0.7969 / 0.7765 / 0.7714 → 과거 방향 −0.0001 / −0.0002 / −0.0001, 분산 맞춘 0.4912 / 0.4586 / 0.4438, 균등 0.7828 / 0.7621 / 0.7564. 분산 맞춘 무작위의 seed 안 범위(k = 32, 등록하지 않은 보고): +6.98–+8.48, +6.08–+6.81, +5.27–+7.04 | 분류 후보 설정, 학습 없음, 사전 등록 (등급 C: 방향을 위치별로 구하는 설계와 예상을 seed 42 smoke 뒤에 정했고, seed 7은 +0.06, k = 64에서는 not shown) | 2026-12-11 19:59 (3절), 사전 등록 19:47; `classification/results/flif-v1-mitbih-probec-b.md`, tag `-probec` |
| N44 | E13 학습: pop LIF (나)에 변경 하나씩 — fill(첫 token으로 Neocortex branch 채우기), spt(branch τ = 연속 0.5 / 1 / 2 / 4의 Euler 값 1.157 / 1.582 / 2.541 / 4.521), hq(아이디어 A: Neocortex가 hippocampus embedding을 받고 hippocampus step마다 query), kd(아이디어 B: 마지막 Neocortex 층 spike → hippocampus 출력 T 평균 MSE 보조 loss, λ ETTh1 2 / ETTh2 1 / ETTm1 1 / ETTm2 0.9 / MIT-BIH 5) vs 저장된 기준 run (사전 등록; ETT 입력 96 H720 recipe 12쌍, MIT-BIH patch 32 3 seed) | ETT R(변경 / 기준 − 1): fill +0.333 % (낮음 6 / 12), hq **+1.410 % (3 / 12) worse**, kd +0.281 % (7 / 12), spt +0.403 % (6 / 12); 4 dataset 평균 MSE / MAE: 기준 0.436410 / 0.429097, fill 0.437917 / 0.429864, hq 0.442429 / 0.431990, kd 0.437621 / 0.429466, spt 0.438083 / 0.430257; energy 1.003–1.015배; 채택 기준 모두 미달. MIT-BIH macro-F1 − 기준(%p, 42 / 7 / 2026): fill −0.33 (−0.48 / −0.53 / +0.02), hq −0.22, kd −0.19, spt −0.10, 모두 no clear difference, 채택 기준 미달; 평균 기준 91.713, fill 91.385, hq 91.498, kd 91.523, spt 91.618; energy 1.009–1.076배. Neocortex 발화율 ETT 기준 0.0387 → fill 0.1768 / hq 0.0825 / kd 0.1254 / spt 0.1620; MIT-BIH 0.0821 → 0.2261 / 0.1235 / 0.0817 / 0.1624. kd 항 첫 epoch → 마지막: ETTh1 0.0560 → 0.0651, ETTm1 0.0371 → 0.0521, MIT-BIH 0.0332 → 0.0202 | 최종 recipe(ETT) / 분류 후보 설정(MIT-BIH), 사전 등록 (등급 B: 뚜렷한 차이 판정만, 채택 없음) | 2026-12-12 01:24 (2–3절), 사전 등록 2026-12-11 21:31; `forecasting/results/flif-v1-fabk-summary.md`, tag `-fabk` |
| N45 | E13 과거 내용 vs 위치 신호 (학습 없음, 사전 등록; test 때 Neocortex 출력만 바꿈: 기억 끄기 / 과거 바꾸기(같은 위치, 다른 sample의 과거; draw 3) / 평균 위치 profile 되돌리기; 기준 model과 fill model) | 하락(MIT-BIH macro-F1 %p / ETT MSE %): MIT-BIH 기준 기억 끄기 41.34, 과거 바꾸기 26.95 (3 / 3), 평균 profile 20.26, share_pos 0.511 (0.508 / 0.558 / 0.468) → R1 shown, R2 shown(경계); MIT-BIH fill 51.52 / 54.37 / 53.99, share_pos −0.051 → R1 shown, R2 not shown; ETT 기준 4.94 / **2.59 (12 / 12)** / 7.72, share_pos ≥ 0.5 0 / 12 → R1 shown, R2 not shown (dataset별 과거 바꾸기 ETTh1 0.34 / ETTh2 2.85 / ETTm1 6.08 / ETTm2 1.08); ETT fill 0.22 / 0.50 (10 / 12) / 0.87 → 둘 다 not shown. 출력 크기(기준 / 기억 끔): MIT-BIH 28.51 / 5.58, ETT 5.36 / 0.92; fill 77.31 / 55.66, 16.44 / 12.52. 위치 해독(기준 출력 / 기억 끔 / 현재 token / 우연): MIT-BIH 기준 0.727 / 0.323 / 0.283 / 0.091, fill 0.505 / 0.420; ETT 기준 0.119 / 0.044 / 0.044 / 0.042. 위치별 평균의 분산 몫 MIT-BIH 기준 0.076, fill 0.015 | 최종 recipe(ETT) / 분류 후보 설정(MIT-BIH), 학습 없음, 사전 등록 (등급 B; 예상은 seed 42 smoke 뒤, 2개 틀림) | 2026-12-12 01:24 (4–5절); `classification/results/flif-v1-mitbih-cvp.md`, `forecasting/results/flif-v1-ett-cvp.md`, tag `-fabk` |
| N46 | 평균 위치 profile 회복의 분해 (사후, 등록 안 함; 위치와 무관한 평균 수준만 / 위치에 따라 바뀌는 부분만 되돌림) | MIT-BIH 기준: 기억 끔 41.34, 전체 profile 20.26, 평균 수준만 25.37, 위치 변화 부분만 36.39 %p → 회복 21.08 중 평균 수준 15.97 (76 %), 위치 변화 4.95 (기억 끄기 하락의 12 %; seed별 1.67 / 7.17 / 6.02). MIT-BIH fill 51.52 / 53.99 / 51.69 / 52.58. ETT 기준 4.94 / 7.72 / 8.17 / 5.10 % (ETTm1 8.78 / 19.70 / 21.07 / 9.80) | 사후 (등급 C) | 2026-12-12 01:24 (6절); `classification/cvp_posdecomp.py`, `classification/results/flif-v1-cvp-posdecomp/` |
| N47 | E14 요청 2: fill model에서 위치 구조가 줄어든 이유 (학습 없음, 사전 등록; MIT-BIH 판정, ETT 수치만; weight {기준, fill} × branch 시작 {0, 첫 token}, checkpoint와 BatchNorm 고정; memd = 마지막 Neocortex 층 reset 전 membrane) | MIT-BIH memd 위치 해독(11 위치, 우연 0.091) / share(V_pos / (V_pos + V_within)) / V_pos / V_within, seed 평균: 기준·0 0.727 / 0.076 / 72.8 / 889, 기준·첫 token 0.475 / 0.055 / 836 / 14,460, fill·0 0.759 / 0.360 / 137.8 / 245, fill·첫 token 0.505 / 0.015 / 78.1 / 4,967. F1 시작만 바꾼 효과(위치 해독): 기준 −0.252 (−0.238 / −0.245 / −0.272), fill −0.255 (−0.261 / −0.257 / −0.247) → 두 weight 모두 감소 기준 충족. F2 native fill / 기준 ln ρ_pos 0.114 / 0.169 / −0.063 (유지), ln ρ_within 1.752 / 1.714 / 1.696 (증가) → 주로 분모. F3 원신호 첫 token ridge R²(t ≥ 3): 기준·0 0.9275, fill·첫 token 0.9939; native 차 0.0664 shown, 기준 안 교환 0.0632 shown, fill 안 교환 0.0403 not shown(ceiling: 가능한 최대 0.0463). 재생 분해(fill 마지막 층, τ 4 / 8 / 16 / 32): 잔여 sample 편차의 V_within 53.6 / 129 / 230 / 320 (0 시작 186 / 86 / 31 / 9.6); 2cov_pos −43.7 / −48.3 / −25.6 / −9.3 (기준 weight와 embedding은 대부분 양수). 원신호 token share 0.304, 위치 해독 0.283; 전부 0인 원신호 token 비율 위치 7 / 8 / 9 / 10: 0.545 / 0.776 / 0.884 / 0.944. ETT(수치만, 24 위치): native fill / 기준 V_pos 비 8.7 / 54.1 / 4.4 / 6.2배, V_within 비 8.6 / 11.3 / 7.3 / 7.6배(ETTh1 / ETTh2 / ETTm1 / ETTm2) | 분류 후보 설정(MIT-BIH) / 최종 recipe(ETT, 수치만), 학습 없음, 사전 등록 (등급 B; 예상은 seed 42 smoke 뒤; 교환 칸은 학습 때 보지 않은 상태) | 2026-12-13 17:55 (2절), 사전 등록 17:00; `classification/results/flif-v1-mitbih-fillpos/`, `forecasting/results/flif-v1-ett-fillpos/`, `classification/results/flif-v1-qa13eval-part1-tables.md` |
| N48 | E14 요청 4: 과거 원신호 구간 하나를 바꾸면(bump = 0.3 σ × sin² 창, 다시 patch로 만들어 Neocortex에만; hippocampus 입력과 뒤 원신호는 그대로) 뒤 Neocortex 출력과 예측이 바뀌는가 (학습 없음, 사전 등록; MIT-BIH 판정, ETT 수치만) | MIT-BIH(42 / 7 / 2026; source 7개 평균): K1 carried(뒤 위치 변화 / 위치별 RMS spread) 0.0699 / 0.0709 / 0.0778 shown, 기억 끄면 0. K2 뒤 query만: logit 변화 / logit spread 0.0521 / 0.0465 / 0.0509, 바뀐 예측 77 / 70 / 57 (분모 7 source × 4096 beat = 28,672) shown. K3 정답 margin 변화 −0.0185 / −0.0176 / −0.0187 shown (95 % 구간 < 0인 source 5 / 6 / 5개); 뒤 경로 macro-F1 −0.48 / −0.27 / −0.45 %p. K4 other(다른 sample 변화량) margin −0.0409 / −0.0151 / −0.0200, logit 변화 비 later / other 1.021 / 1.009 / 1.020. K5 상대 carried 학습 전 0.132 / 0.131 / 0.127; 절대 변화 학습 후 2.465 / 2.667 / 2.871, 학습 전 2.444 / 2.522 / 2.419; spread 학습 후 35.9–38.4, 학습 전 18.6–19.4. bump 0.1 / 0.3 / 1.0 carried 0.0405 / 0.0729 / 0.1688 (3 seed 평균). 영향 행렬(Neocortex token 0을 다른 beat 것으로) lag 10: 학습 후 0.373, 학습 전 0.286. ETT(수치만, source k = 4..20): carried 0.080–0.148, 뒤 경로 예측 vector 변화 / spread 0.009–0.028, MSE 변화 −0.041 … +0.032 % (source 평균) | 분류 후보 설정(MIT-BIH) / 최종 recipe(ETT, 수치만), 학습 없음, 사전 등록 (등급 B; 예상은 seed 42 smoke 뒤, K3와 ETT MSE 예상은 틀림; 크기를 맞춘 대조 없음) | 2026-12-13 17:55 (3절), 사전 등록 17:00; `classification/results/flif-v1-mitbih-causal/`, `forecasting/results/flif-v1-ett-causal/`, Codex `forecasting/qa_20261213/codex/out_results_H.md` |
| N49 | E14 요청 1: Neocortex branch τ 절반(2 / 4 / 8 / 16 고정)과 그 위 층별 학습 offset tanh(ε) vs 저장 기준(4 / 8 / 16 / 32) | ETT R: τ 절반 − 기준 +0.179 % (낮음 4 / 12), offset − τ 절반 −0.042 % (6 / 12), offset − 기준 +0.133 % (3 / 12); 4 dataset 평균 MSE / MAE 기준 0.436410 / 0.429097, τ 절반 0.437189 / 0.429594, offset 0.436984 / 0.429299; 모두 no clear difference, 채택 기준 fail, energy 0.999–1.000배. MIT-BIH macro-F1 차(%p, 42 / 7 / 2026): τ 절반 − 기준 −0.13 (−0.48 / +0.01 / +0.07), offset − τ 절반 −0.17 (−0.28 / −0.08 / −0.14), offset − 기준 −0.30 (−0.76 / −0.07 / −0.07); 모두 no clear difference, 채택 기준 below, energy 0.997–1.004배. 진단(τ_eff = τ + tanh ε; ETT best-validation, MIT-BIH 마지막 epoch checkpoint): 포화(\|tanh ε\| > 0.9) 1 / 168; run별 최대 \|ε\| ETT 0.025–0.974, MIT-BIH 1.31 / 1.37 / 1.68; \|tanh ε\| > 0.5 ETT 9 / 132, MIT-BIH 16 / 36; ETTm1 embedding τ 2 → 1.346–1.517, τ 4 → 3.25–3.46; MIT-BIH 마지막 층 τ 2 → 2.71–2.82, τ 4 → 4.80–4.88, τ 16 → 15.07–15.14 | 최종 recipe(ETT 입력 96 H720, 12쌍) / 분류 후보 설정(MIT-BIH patch 32, 3 seed), 사전 등록(6ea4f79c1; 진단 f342105ba, 보고만) | log 2026-12-14 02:03(판정), 2026-12-14 02:44(해석, Codex 결과 감사 L); `forecasting/results/flif-v1-qa13-judge/`, `forecasting/results/flif-v1-qa13-diag/teps-*` |
| N50 | E14 요청 3: MIT-BIH readout(query 경로를 BatchNorm만으로 고정하고 읽는 값만 바꿈): reset 전 membrane(기준) / reset 후 membrane / spike | test macro-F1 차(%p, 42 / 7 / 2026): reset 후 − reset 전 −0.34 (−0.74 / −0.47 / +0.19), spike − reset 전 −0.08 (−0.44 / +0.22 / −0.03), spike − reset 후 +0.26 (+0.29 / +0.68 / −0.21); 모두 no clear difference; reset 전 대비 채택 기준 below(spike − reset 후는 pass); energy 0.987–1.003배. 진단(9 checkpoint, 입력 전류 재생, 사전 고정 linear probe): 과거 token 복원 R²(lag 2 / 3 / 4) 27칸 모두 연속값 > spike, reset 전 − spike 0.046–0.081(≥ 0.05: 24 / 27), reset 후 > reset 전 25 / 27칸(최대 차 0.0082); 기준 model 평균 R² reset 전 0.797 / 0.777 / 0.771, spike 0.721 / 0.710 / 0.711; token 평균 class probe macro-F1 9 / 9 spike > reset 후 > reset 전(기준 model 60.72 / 59.58 / 55.37 %) | 분류 후보 설정(MIT-BIH patch 32, 3 seed), 사전 등록(6ea4f79c1; 진단 f342105ba) | log 2026-12-14 02:03(판정), 2026-12-14 02:44(해석, Codex 결과 감사 L); `forecasting/results/flif-v1-qa13-judge/`, `forecasting/results/flif-v1-qa13-diag/readout-*` |
| N51 | E14 요청 5: Neocortex × relative position bias({전체, 기억 없는, Neocortex 뺀, Spikformer(DE)} × bias {끔, 켬}) | MIT-BIH bias 켬 − 끔(%p): 전체 −0.03 (−0.35 / +0.30 / −0.03; below), 기억 없는 +0.48 (+0.64 / +0.44 / +0.37; no clear difference, 채택 기준 pass), Neocortex 뺀 +0.57 (+0.70 / +0.58 / +0.42; better), Spikformer(DE) +0.89 (+0.70 / +0.85 / +1.14; better). Neocortex 효과 bias 끔 +0.67 (+0.92 / +0.46 / +0.64; better, pass), 켬 +0.08 (no clear difference, below). 상호작용 I_U +0.59 (+1.05 / +0.28 / +0.44), I_M +0.51 (+0.99 / +0.14 / +0.40), 둘 다 positive; seed 42를 빼면 +0.361 / +0.270(사후). Spikformer(DE) bias 켬 92.15 / 92.11 / 92.03 % (평균 92.09); 기준(bias 없음) − Spikformer(DE) bias 켬 −0.38 (−0.19 / −0.43 / −0.52), bias 켠 전체 − Spikformer(DE) bias 켬 −0.41 (−0.54 / −0.14 / −0.54); 둘 다 no clear difference, below; energy 0.998 / 1.005배. ETT R(bias 켬 − 끔): 전체 +0.318 %, 기억 없는 +0.618 %, Neocortex 뺀 −0.202 %, Spikformer(DE) −0.162 %, 모두 no clear difference, fail; Neocortex 효과 bias 끔 −0.629 % (8 / 12, no clear difference, 채택 기준 pass: MSE 0.436410 대 0.439187, MAE 0.429097 대 0.430335, energy 1.003배), 켬 −0.101 % (fail); 기준 − Spikformer(DE) bias 켬 −0.544 % (7 / 12, fail); 상호작용 none. 진단(test 때 bias 변형; MIT-BIH %p, 전체 / 기억 없는 / Neocortex 뺀 / Spikformer(DE)): 전체 제거 −10.16 / −24.60 / −23.48 / −22.42, 위치 성분 제거('상수만') −8.08 / −16.08 / −18.50 / −23.51, 상수 성분 제거('위치만') −5.76 / −4.27 / −2.66 / −5.25; ETT MSE % 전체 제거 +2.363 / +0.517 / +0.453 / +6.134(Spikformer(DE)는 ETTm1 seed 7 +41.234 %가 크게 기여, 빼면 +2.944), '위치만' +0.693 / +0.441 / +0.002 / +1.749(전체 model ETTh1 +2.256 / +2.941 / +4.517); 위치 성분 std MIT-BIH 0.44–0.61, ETT 0.075–0.096 | 최종 recipe(ETT 입력 96 H720, 12쌍) / 분류 후보 설정(MIT-BIH patch 32, 3 seed), 사전 등록(6ea4f79c1; 진단 f342105ba, 보고만) | log 2026-12-14 02:03(판정), 2026-12-14 02:44(해석, Codex 결과 감사 L); `forecasting/results/flif-v1-qa13-judge/`, `forecasting/results/flif-v1-qa13-diag/pe-*` |
| N52 | E14 요청 6(validation 단계): MIT-BIH token 수, patch 8 / stride 4(46 token) 하락과 원인 가르기(VAL=1: 학습 file 80 %로 학습, validation macro-F1로 판정) | patch 8 − 기준(11 token) −2.39 %p (−2.69 / −2.93 / −1.54) worse, energy 3.18배. 회복률(회복 / 하락): 46 끝점 + 32-sample 문맥(stride 4, 왼쪽 replication pad 24) 1.117 (1.338 / 0.990 / 0.974; 기준 대비 +0.28 (+0.91 / −0.03 / −0.04) no clear difference; energy 기준의 4.254배, patch 8의 1.336배; parameter 1,083,264, patch 8 1,055,616), attention scale × 11/46 0.059 (기준 대비 −2.25 worse), 90 epoch 0.615 (기준 대비 −0.92 worse). gap(validation, 모두 채택 기준 pass): Neocortex 뺀 46 +0.74 (+0.67 / +1.37 / +0.18) better, 11 +0.19; 기억 없는 46 +0.21, 11 +0.48. 상호작용(46 − 11): Neocortex 뺀 +0.55 (+0.24 / +1.06 / +0.36) 'larger at 46 anchors'(seed 7을 빼면 약 +0.30, 사후), 기억 없는 −0.26 none. 진단: attention 덧셈 / beat 조건 평균 11 token 31,909–33,586, 46 token 384,915–570,050(개별 run 30,082–35,311 / 359,652–623,769; 46 / 11 비 12 / 12가 ≥ 10배, 11.670–14.894); attention energy 추정(0.9 pJ / 덧셈) 46 token 0.346–0.513 µJ, syops 24.9–33.7 µJ; attention neuron 입력 평균 절댓값 patch 8 0.5471, scale 보정 0.2744 | 분류 후보 설정의 validation 단계(MIT-BIH, 3 seed), 사전 등록(6ea4f79c1; 진단 f342105ba). test 재학습은 따로 사전 등록(tag `exp/nsmt-flif-neo-20261214-qa13tok0-prereg`) | log 2026-12-14 02:03(판정), 2026-12-14 02:44(해석, Codex 결과 감사 L); `forecasting/results/flif-v1-qa13-judge/`, `forecasting/results/flif-v1-qa13-diag/tok-*` |
| N53 | E14 요청 7: 대표 contribution ablation(model − 대조: 순서를 섞어 읽음 / 기억 없음 / token마다 입력 4번 반복(T = N 대조) / Neocortex 뺌), 기준 model과 아이디어 B(Neocortex spike로 hippocampus 출력을 재구성하는 보조 loss) model | MIT-BIH(%p): 기준 gap 순서 +0.67 (+0.81 / +0.71 / +0.50) better, 기억 +0.35 (+0.67 / +0.16 / +0.22) no clear difference, T = N +0.63 (+0.77 / +0.27 / +0.85) better(energy 0.80배), Neocortex +0.67 better; 채택 기준 4 / 4 pass. 아이디어 B gap 순서 +0.28, 기억 +0.18, T = N +0.01, Neocortex +0.48, 모두 no clear difference(T = N만 below). 상호작용: T = N −0.62 (−0.76 / −0.14 / −0.95) 'kd gap smaller' = (아이디어 B − 기준 −0.19) − (반복 대조에 아이디어 B − 반복 대조 +0.43); Neocortex −0.19(같은 대조를 써서 = 아이디어 B − 기준); 순서 / 기억 none. 아이디어 B − 기준 −0.19 (−0.34 / −0.22 / −0.01) no clear difference, below. ETT R: 기준 gap 순서 −0.492 % (6 / 12), 기억 −0.103 % (8 / 12), T = N −0.323 % (8 / 12), Neocortex −0.629 % (8 / 12), 모두 no clear difference(Neocortex만 채택 기준 pass); 아이디어 B gap 순서 −0.963 % (8 / 12, pass), 기억 +0.242 %, T = N −0.104 %, Neocortex −0.364 %; 상호작용 모두 none; 아이디어 B − 기준 +0.281 % no clear difference, fail. 진단(고정 training subset, BatchNorm train mode, Dropout 끔): λ × 보조 / task loss 조건 평균 ETT 0.082–0.157(run 0.041–0.289), MIT-BIH 6.18–13.32(run 5.28–14.00); gradient cosine model × dataset 3 seed 평균 \|·\| 최대 0.138(run 0.190); gradient norm 비(보조 / task) MIT-BIH 0.118–0.700(12 / 12 < 1), ETT 최대 1.793; 재구성 오차 대 위치 · unit 평균 baseline: MIT-BIH 0.0193 대 0.0469, ETT 0.0497 대 0.0774(ETT run 2개는 baseline보다 큼) | 최종 recipe(ETT 입력 96 H720, 12쌍) / 분류 후보 설정(MIT-BIH patch 32, 3 seed), 사전 등록(6ea4f79c1; 진단 f342105ba, 보고만) | log 2026-12-14 02:03(판정), 2026-12-14 02:44(해석, Codex 결과 감사 L); `forecasting/results/flif-v1-qa13-judge/`, `forecasting/results/flif-v1-qa13-diag/kd-*` |
| N54 | E14 요청 6(저장 protocol test 재학습): 46 끝점 + 32-sample 문맥(patch 32 / stride 4 / 왼쪽 replication pad 24; VAL=0, 학습 file 전체, 30 epoch, 마지막 epoch test macro-F1)과 두 대조(기억 없는, Neocortex 뺀) vs 저장 11 token 행 | T1 46 − 11: +0.06 %p (+0.22 / −0.27 / +0.24) no clear difference, energy 4.207배, below. T2 gap 46: 기억 없는 +0.51 (+1.10 / +0.22 / +0.22) better(seed 42를 빼면 +0.22), Neocortex 뺀 +0.33 (+0.61 / −0.11 / +0.48) no clear difference; 11(저장): 기억 없는 +0.35 no clear difference, Neocortex 뺀 +0.67 better; 네 gap 모두 채택 기준 pass. T3 상호작용(46 − 11): 기억 없는 +0.16 (+0.43 / +0.06 / −0.01), Neocortex 뺀 −0.34 (−0.31 / −0.57 / −0.16), 둘 다 no clear interaction. macro-F1(%): 46 model 92.17 / 91.40 / 91.75, 11 기준 91.96 / 91.67 / 91.51. 보고만: 46 model − Spikformer(DE) bias 없음 +0.58 (energy 4.38배), relative position bias −0.32 (+0.03 / −0.70 / −0.28; energy 4.20배); − 저장 patch 8 run(sha 6d891801d, 다른 code 시점) +2.10. 재현 gate: 저장 11 token seed 42 행과 39 field 일치. 반올림 경계 없음 | 분류 후보 설정(MIT-BIH, 3 seed), 사전 등록(1dc0255c7; 예상은 VAL=1 run의 test-file 점수를 본 뒤 작성). 저장 11 token 비교 run은 서로 다른 batch와 commit(ebcf18399 / c75bce3a9 / 486de068d) | log 2026-12-14 03:03(판정기 절차 보강, Codex 재감사 M1), 04:22(결과, Codex 결과 감사 M2); `forecasting/results/flif-v1-qa13-tok0/`(등록판 판정기), `forecasting/results/flif-v1-qa13-tok0-m1/`(고친 판정기, 같은 판정) |
| N55 | E15 요청 4(validation 단계): MIT-BIH token 끝점 수 × token당 sample 수(VAL=1: 학습 file 80 %로 학습, validation macro-F1, seed 42 / 7 / 2026). c8 / c16 / c32 = 끝점 24개(7, 15, …, 191)에 token당 8 / 16 / 32 sample(overlap 0 / 50 / 75 %, 왼쪽 replication pad 0 / 8 / 24); b11 = 기준 11 token; p8 / lp = 저장된 46 끝점 8 / 32 sample | 전체 model 평균(%): b11 91.408, c8 89.048, c16 90.357, c32 91.695, p8 89.019, lp 91.688. b11 대비(%p): c8 −2.360 (−1.88 / −2.44 / −2.76) worse, energy 1.591배; c16 −1.051 (−0.67 / −1.62 / −0.87) worse, 1.732배; c32 +0.287 (+0.90 / −0.55 / +0.51) no clear difference, 2.164배(below); lp +0.280, 4.254배(below). 같은 24 끝점: 32 − 8 sample +2.647 (+2.78 / +1.89 / +3.27), 16 − 8 +1.309, 32 − 16 +1.338, 모두 better("monotone"). 같은 sample 수에서 끝점 수: p8 − c8 −0.029 (−0.82 / −0.49 / +1.22), lp − c32 −0.007, b11 − c32 −0.287, 모두 no clear difference; interaction (lp − p8) − (c32 − c8) +0.02 no clear interaction. label "samples per token (with the overlap that follows from it)". test file 점수(보고만): c8 − b11 −2.98, c16 − b11 −1.28, c32 − b11 −0.08. 반올림 경계 없음 | 분류 후보 설정(MIT-BIH, 3 seed), 사전 등록(6de61f99b), validation fold 하나(stratified 5-fold의 fold 0, 행 단위). 재현 gate 7행 일치 | log 2026-12-15 07:14 2절; `forecasting/results/flif-v1-qa15/`; tag `exp/nsmt-flif-neo-20261215-qa15` |
| N56 | E15 요청 4(validation 단계): 24 끝점에서의 Neocortex 대조와 같은 token의 Spikformer(DE), relative position bias 끔 / 켬(validation macro-F1, 3 seed) | cell 평균(%), 전체 / 기억 없음 / Neocortex 제거 / 순서 섞기 / Spikformer(DE): c8 bias 끔 89.048 / 87.093 / 86.738 / 86.914 / 87.427; c8 bias 켬 90.489 / 90.163 / 90.183 / 89.280 / 90.007; c32 bias 끔 91.695 / 91.105 / 91.296 / 91.046 / 91.085; c32 bias 켬 91.980 / 91.596 / 91.960 / 91.942 / 92.101. gap 전체 − 대조(%p; 기억 없음 / Neocortex 제거 / 순서 섞기 / Spikformer(DE) 같은 bias): c8 끔 +1.955 / +2.310 / +2.134 / +1.621 모두 better(3 / 3); c8 켬 +0.326 (3 / 3, bar only) / +0.306 (2 / 3, bar only) / +1.209 better / +0.483 (3 / 3, bar only, energy 0.864배); c32 끔 +0.590 better / +0.399 / +0.649 better / +0.610 better; c32 켬 +0.384 (3 / 3, bar only) / +0.019 / +0.038 / −0.121. bias 효과(켬 − 끔): c8 전체 +1.442, 기억 없음 +3.070, Neocortex 제거 +3.445, 순서 섞기 +2.367, Spikformer(DE) +2.580(모두 better); c32 전체 +0.285, 기억 없음 +0.491(둘 no clear difference), Neocortex 제거 +0.665, 순서 섞기 +0.895, Spikformer(DE) +1.016(셋 better). interaction gap(c8) − gap(c32): bias 끔 +1.365 / +1.911 / +1.486 모두 "larger at 8-sample tokens"; bias 켬 −0.057 / +0.287 no clear interaction, 순서 섞기 +1.171 larger. 전체(bias 끔) − Spikformer(DE)(bias 켬): c8 −0.959 worse, c32 −0.406. bias 켠 c8 − b11 −0.919 worse; bias 켠 c32 − b11 +0.572 better(energy 2.164배, below). 방향 label "weak". test file 점수(보고만): c8 bias 켬 gap +0.379 / +0.199 / +0.830 better / Spikformer(DE) −0.226; c32 bias 켬 −0.063 / −0.273 / −0.233 / −0.401 | N55와 같음. Spikformer(DE)는 aux 0.1(저장 recipe), 나머지 0. bias parameter +376. 순서 섞기 대조는 학습 때 sample마다 무작위 순열, 평가 때 고정 순열 | log 2026-12-15 07:14 3절; 같은 폴더와 tag |
| N57 | E15 요청 5(저장 protocol): MIT-BIH token 11개, test macro-F1, seed 42 / 7 / 2026 / 123 / 1024, relative position bias 끔 / 켬. 전체 model과 다섯 대조(순서 섞기, 기억 없음, token별 4회 반복, Neocortex 제거, Spikformer(DE)) | 5-seed 평균(%), bias 끔 / 켬: 전체 91.592 / 91.652, 기억 없음 91.311 / 91.788, 순서 섞기 91.158 / 91.860, Neocortex 제거 91.055 / 91.654, 반복 91.043 / 91.756, Spikformer(DE) 91.037 / 92.050. gap 전체 − 대조(%p), bias 끔: 순서 섞기 +0.434 (+0.81 / +0.71 / +0.50 / −0.09 / +0.25) no clear difference, bar pass(3 seed는 +0.673 better; 새 seed 평균 +0.08); 기억 없음 +0.281 (4 / 5) no clear difference, bar pass; 반복 +0.549 (5 / 5) better, energy 0.8005배; Neocortex 제거 +0.537 (4 / 5) better; Spikformer(DE) +0.555 (5 / 5) better. bias 켬: −0.207 / −0.135 / −0.104 / −0.002 / −0.398(5 / 5 음수), 다섯 모두 no clear difference, bar below, 읽기 "not shown". bias 효과(켬 − 끔): 전체 +0.060 (−0.35 / +0.30 / −0.03 / −0.28 / +0.65) no clear difference; 순서 섞기 +0.702, 반복 +0.714, Neocortex 제거 +0.599, Spikformer(DE) +1.013(넷 better, 5 / 5); 기억 없음 +0.477(5 / 5, no clear difference). interaction gap(켬) − gap(끔): 순서 섞기 −0.642, 반복 −0.653, Neocortex 제거 −0.539, Spikformer(DE) −0.953(넷 "gap smaller with the bias"), 기억 없음 −0.416(no clear interaction). 보고만: 전체(bias 끔) − Spikformer(DE)(bias 켬) −0.458 (0 / 5 양수), energy 1.001배; 기억 없음(bias 켬) − 전체(bias 끔) +0.196 (4 / 5). 3 seed 대 5 seed: 열 판정 중 bias 끔의 순서 섞기 gap만 바뀜. Neocortex 발화율 평균: 전체 bias 끔 0.0852, 켬 0.0590. 반올림 경계 없음 | 분류 후보 설정(MIT-BIH, 5 seed; seed 42 / 7 / 2026의 저장 행은 여러 commit, 재현 gate는 seed 42), 사전 등록(6de61f99b; 예상은 맹검 아님). bias parameter +168 | log 2026-12-15 07:14 4절; 같은 폴더와 tag |
| N58 | E16 / E17(MIT-BIH token 11개, 저장 protocol test, seed 42 / 7 / 2026 / 123 / 1024, relative position bias 끔 / 켬): direct membrane query F(저장), late additive fusion L, 기억 없음 M(저장)과 LM, 기억 없음 + 학습 절대 위치 P, Neocortex 제거 U(저장), Spikformer(DE) D(저장) | 5-seed 평균(%), bias 끔 / 켬: F 91.592 / 91.652, L 91.548 / 91.759, LM 91.213 / 91.557, M 91.311 / 91.788, P 91.844 / 91.922, U 91.055 / 91.654, D 91.037 / 92.050. 비교(%p, 앞쪽이 높은 seed, 읽기) bias 끔: F − L +0.044 (3 / 5) not shown; F − M +0.281 (4 / 5) bar only; L − LM +0.334 (4 / 5) bar only; L − U +0.493 (4 / 5) bar only; LM − U +0.159 (4 / 5) bar only; F − U +0.537 (4 / 5) shown; M − LM +0.098 (3 / 5) not shown; F − P −0.252 (1 / 5) not shown; P − M +0.533 (5 / 5) shown; F − D +0.555 (5 / 5), L − D +0.511 (4 / 5), P − D +0.807 (5 / 5) 모두 shown. bias 켬: F − L −0.107 (3 / 5) not shown; F − M −0.135 (2 / 5) not shown; L − LM +0.202 (3 / 5) bar only; L − U +0.105 (4 / 5) bar only; LM − U −0.097 (2 / 5) not shown; F − U −0.002 (2 / 5) not shown; M − LM +0.231 (4 / 5) bar only; F − P −0.270 (1 / 5) not shown; P − M +0.135 (5 / 5) bar only; F − D −0.398 (0 / 5), L − D −0.291 (0 / 5), P − D −0.128 (1 / 5) 모두 not shown. 상호작용: (F − M) − (L − LM) bias 끔 −0.053, 켬 −0.337; G1 켬 − 끔 −0.151; P1 켬 − 끔 −0.018, 모두 no clear interaction. bias 효과(켬 − 끔): F +0.060, L +0.211, LM +0.344, P +0.078, M +0.477, U +0.599(U만 shown). 등록 label: coupling "no clear difference … (both settings)"; memory note "F − M not shown in either setting"; position label 두 설정 모두 "no clear difference"(관찰 문장). 사후(등록 아님): P − U +0.790 대 F − U +0.537(차이 = P − F); bias 효과 차이 M − P +0.399 (5 / 5), U − P +0.521 (5 / 5), M − F +0.416 (4 / 5), U − F +0.539 (4 / 5). Neocortex 발화율 평균(bias 끔 / 켬): F 8.516 / 5.903 %, L 11.015 / 8.622 %, LM 0.283 / 0.235 %, M 0.284 / 0.281 %, P 0.244 / 0.243 %. syops energy 평균(µJ, 끔 / 켬): F 7.850 / 7.902, L 7.814 / 7.810, LM 7.548 / 7.684, M 7.548 / 7.658, P 7.616 / 7.640. 반올림 경계 없음. 사전 예상: 평균 18 / 24, seed 방향 13 / 16, 비교 판정 14 / 18, label 1 / 2 맞음 | 분류 후보 설정(MIT-BIH, 5 seed; seed 42 / 7 / 2026의 저장 행은 여러 commit, 재현 gate는 seed 42 네 조건의 39 field 문자열), 사전 등록(f96bcf639; 예상은 맹검 아님). L · LM +768 parameter(lf_bn), P +4,224(위치 table, token 11개에 묶임). late fusion은 한 형태(output projection neuron 앞 BN 뒤 덧셈, IAND 경로). 새 덧셈은 syops에 없음 | log 2026-12-15 22:35; tag `exp/nsmt-flif-neo-20261215-qa16` |
| N59 | E18(ETTh2 H96, 입력 336 = prefix 240 + 최근 96, patch 8 / stride 4, relative position bias 켬, 최근 창 정규화 + prefix ±√95 clipping, TailStatBN, seed 42 / 7 / 2026): Spikformer(DE) 최근 24 token D24 / 83 token D83, F(Neocortex가 prefix를 읽음), FR(경계 reset), L / LR(late fusion, prefix 읽음 / 안 읽음), M(기억 없음), P(기억 없음 + 학습 위치 table), FC(0 prefix), FS(prefix 순서 섞기 재학습) | 평균 MSE / MAE: D24 0.285693 / 0.331705, D83 0.276997 / 0.331082, F 0.292985 / 0.337185, FR 0.286692 / 0.332256, L 0.288941 / 0.335913, LR 0.287545 / 0.332736, M 0.287901 / 0.333268, P 0.287218 / 0.332438, FC 0.292797 / 0.335127, FS 0.290747 / 0.336666. 비교 R(%, A가 낮은 seed, 판정; validation으로 고른 checkpoint, 등록): A D83 − D24 −3.04 (3 / 3) better, energy 2.415배, MAE margin +0.0006, 채택 below; HU F − FR +2.19 (0 / 3) worse; F − P +2.01 (0 / 3) worse; F − FC +0.07 (2 / 3) no clear difference(MAE는 F가 0.0021 높음); F − L +1.41 (1 / 3), F − M +1.78 (1 / 3), F − FS +0.81 (1 / 3), L − LR +0.49 (1 / 3), FS − FR +1.42 (1 / 3), P − M −0.23 (1 / 3), FR − D24 +0.35 (1 / 3) 모두 no clear difference; FC − FR +2.13 (0 / 3), F − D24 +2.55 (0 / 3), F − D83 +5.77 (0 / 3) worse; 모든 비교 채택 below. 등록 label: "stage A passed (the longer input helps the registered Spikformer(DE) setting) but history utility failed (the Neocortex state does not beat the boundary reset, the position-only control and the content-free prefix together) -> (라)"; order "order sensitivity not shown (history aggregation at most)"; practicality below. 사후(등록 아님; Codex X, 내가 raw로 다시 계산): 마지막 epoch test MSE로 D83 − D24 +0.50 (1 / 3), F − FR +3.68 (0 / 3), F − P +3.23 (0 / 3), F − FC +2.85 (0 / 3), FC − FR +0.81 (1 / 3), F − D24 +4.86 (0 / 3); D83의 validation 최선 loss 평균 0.313312가 D24 0.310285보다 3 / 3 높음; 고른 checkpoint 30개 중 19개가 epoch 중간 평가 시점; seed별 (F − FR) − (L − LR) +4.29 / +0.33 / +0.50 %p. syops energy 평균(µJ): D24 10.245, D83 24.739, F 12.075, FR 10.223, L 12.201, LR 10.317, M 10.220, P 10.203, FC 11.698, FS 12.054; F / FR `total_direct_uJ` 1.390배(재합산 미포함), run 시간 2.30배. rho_neo(기록된 layer · 실제 step 가중 평균; prefix 포함): F 0.1614, FR 0.0176, L 0.1566, LR 0.0188, M · P 0.0001, FC 0.0061(prefix 평균 ≤ 약 0.0086), FS 0.1592. recipe 실패(최근 평균 예측과 0.1 % 안) 0, 반올림 경계 없음. 사전 예상(qa17 전체): 평균 7 / 14, seed 방향 10 / 13, 판정 10 / 14, label 2 / 4 | 과제 교체 첫 관문(ETTh2 하나, H96, 3 seed), 사전 등록(713b3c335; 예상은 맹검 아님). gate는 seed 42 ETT 3 run · MIT-BIH 1 run의 RESULT field 문자열(checkpoint 동일성은 시험 안 함). FR은 prefix 계산을 건너뛰고 따로 학습. P +1,536 parameter(위치 table [24, 1, 1, 64]), L · LR +128(lf_bn), D83 +944(relative table) | log 2026-12-16 03:45; tag `exp/nsmt-flif-neo-20261216-qa17` |
| N60 | E19 P32 / S32(겹치지 않는 patch 32 / stride 32, seed 42 / 7 / 2026): ETT 입력 96(token 4개, 넷째는 마지막 sample 복사), pop LIF (나) F32와 Spikformer(DE) D32 × ETTh2 / ETTm2 × H96 / H720, 비교 P8 / S4(24 token; F8 저장, D8 H96 새 run · H720 저장); MIT-BIH validation 단계(VAL=1, 마지막 epoch validation macro-F1), F / D, token 6(patch 32 / stride 32) vs 11(patch 32 / stride 16), bias 끔 / 켬 | ETT(12쌍 R %, 앞쪽이 낮은 쌍, 판정, energy 비, r ≤ +1 %인 쌍, 효율): C1 F32 − F8 +0.12 (4 / 12) no clear difference, 0.208배, 10 / 12, met; C2 D32 − D8 +0.33 (6 / 12) no clear difference, 0.201배, 7 / 12, not met; C3 F32 − D32 +0.08 (6 / 12) no clear difference, 1.031배, 11 / 12, not met; C4 F8 − D8(보고) +0.29 (5 / 12). 칸(3 seed): F32 − F8 ETTh2 H96 +0.57, H720 −0.36, ETTm2 H96 +0.36, H720 −0.09(모두 no clear difference; H96 6쌍 모두 MSE · MAE 악화); D32 − D8 ETTh2 H96 +1.21, H720 −1.37 better(채택 통과), ETTm2 H96 +1.51 worse, H720 −0.03(쌍별 허용 초과 5쌍 모두 H96). 등록 label: "pop LIF (나) ETT: P32 / S32 meets the efficiency criterion (comparable accuracy at <= 0.70x energy); no accuracy claim"; "Spikformer(DE) ETT: no basis to switch (no clear difference, efficiency criterion not met)". MIT-BIH(%p, seed별, 판정, energy 비): E1 F 6 − 11 bias 끔 +0.62 (+0.87 / +0.26 / +0.72) better, 0.536배, 채택 pass, 효율 met; E2 F 6 − 11 bias 켬 +0.46 (+0.22 / +0.12 / +1.04) no clear difference, 0.535배, 효율 met; E3 F − D 6 token bias 켬 +0.0715 (−0.67 / +0.07 / +0.81) no clear difference, 1.011배; E4 D 6 − 11 bias 켬 +0.37 (+0.72 / +0.42 / −0.03) no clear difference, 0.528배, 효율 met. 평균 val_f1: F 11 끔 0.914078(저장), F 6 끔 0.920233, F 6 켬 0.922319, F 11 켬 0.917725, D 6 켬 0.921604, D 11 켬 0.917898. 등록 label: "bias off: 6 tokens clearly better than 11 (validation stage) -> a VAL=0 5-seed confirmation is registered as a later step"; "bias on: 6 tokens meet the efficiency criterion (validation stage) -> a VAL=0 5-seed confirmation is registered as a later step". recipe 실패 0, 반올림 경계 없음 | 효율 설정 후보, 사전 등록(713b3c335). ETT: flat head 용량이 함께 줄어듦(ETTh2 H96 head 147,456 → 24,576, 전체 171,072 → 52,800), energy 비는 평균 energy의 비라 H720이 약 79 % 가중. MIT-BIH: validation fold 하나(행 단위 stratified), energy는 test 입력의 syops, test F1 열을 결과 확인 중 봄(이후 VAL=0 확인은 비맹검) | log 2026-12-16 03:45; tag `exp/nsmt-flif-neo-20261216-qa17` |
| N61 | E20 qa18(seed 42 / 7 / 2026, ETT 입력 96, 최종 recipe): PS = F32 / S와 D32 / S(S = 16 / 8 / 4 / 2 / 1, token 6 / 10 / 18 / 34 / 66) 대 저장 F8 / D8(P8 / S4, 24 token); SY = F8y · D8y(step별 L1) 대 F8 · D8 | 12쌍 R %(MSE가 낮은 쌍 / 12, energy 비): T1 F32 / S − F8: S16 −0.197 (8, 0.310배, 효율 met), S8 +0.006 (8, 0.513배, met), S4 +0.526 (8, 0.917배), S2 +0.209 (5, 1.722배), S1 +0.919 (6, 3.340배); T2 F32 / S − D32 / S: +0.110 (7), +0.163 (7), +0.586 (7), −0.031 (6), +0.702 (5), energy 1.031–1.046배; T3 D32 / S − D8: −0.018 (6, 0.300배, met), +0.130 (6, 0.493배, met), +0.234 (6), +0.521 (3), +0.502 (5). 모두 no clear difference, bar 미달. T1 validation 비 +0.185 / −0.113 / −0.080 / +0.064 / +0.419 %; Spearman(token, R T1) +0.90(n = 5 구성); rho_neo S16 0.006287 … S1 0.126830. SY: F8y − F8 −0.557 (11, margin MSE / MAE +0.001599 / +0.000625, 1.005배), D8y − D8 −0.621 (10, +0.002367 / +0.000865, 1.008배), 둘 다 no clear difference · bar 미달; F8y − D8y +0.349 (5); interaction +0.0640 %p. 칸별(보고): T1 S4 ETTh2 H96 +2.304 worse, SY F ETTh2 H96 −1.297 better, SY D ETTh2 H720 −1.515 better. 사후 마지막 checkpoint(등록 아님): T1 S16 … S1 −0.421 / +0.130 / +1.182 / +3.562 / +5.963 (S2 1 / 12, S1 0 / 12); SY F −1.080 (12 / 12), D −0.729 (10 / 12). 등록 label: "no eligible adoption candidate -> keep P8 / S4; efficiency criterion met at S16, S8"; "F not clearly better than D at any patch-32 stride"; "no basis to use the step loss"(F · D). recipe 실패 0, 반올림 경계 0, 예상 15 / 15(비맹검, 중복 있음) | 효율 설정 후보(S16 · S8), 사전 등록(8633c526a). tokenization 묶음(head 크기 · overlap · sequence 길이 · padding 동시 변화); 입력 96에서 overlap 축소 + token 증가 조합은 시험 불가; energy는 syops 추정(H720 약 79 % 가중); 같은 test split, 3 seed | log 2026-12-17 00:28; tag `exp/nsmt-flif-neo-20261217-qa18` |
| N62 | 이전 단계 결합 형태 비교(사전 등록): Neocortex를 attention query로 둔 형태 − key/value에 둔 형태 | CinC fold 0(seed 42 / 7 / 2026, macro-F1 %p): neuron 4종(LIF, f-LIF, pop LIF, pop f-LIF) 모두 query − key/value 바꿔 넣기 +2.33 ~ +5.84(각 3 / 3); query − B형(덧붙이기) f-LIF · pop LIF · pop f-LIF +1.00 ~ +1.23, LIF 차이 없음; ETT ETTh2 2칸은 주 비교 모두 차이 없음. Sleep-EDF(seed 5개): query − key/value pop LIF +1.83, pop f-LIF +1.43(각 4 / 5) | 구(query는 대부분 spike readout, key/value 쪽은 바꿔 넣기 형태, CinC fold 하나) | 2026-10-31 09:24; 2026-11-26 23:31 |
| N63 | pop LIF 4-branch 합 kernel h[d] = Σ_k (w_k / τ_k)(1 − 1/τ_k)^d(초기 섞는 weight 0.5, τ = 4 / 8 / 16 / 32)의 단일 지수 근사 (Codex Y 계산, 내가 다시 계산해 같음) | token 6 / 11 / 24: 가장 맞는 단일 τ 6.11 / 6.63 / 7.49, 상대 L2 오차 1.12 / 3.29 / 8.33 %, τ 16 · τ 32 branch kernel의 cosine 0.9985 / 0.9949 / 0.9801 | 초기값 계산(학습된 weight 아님) | 2026-12-16 14:43 |
| N64 | E21 (qa19): K/V · relative position bias · BN 통계 · 현재 patch를 고정하고, 과거 원신호 구간 하나(0.3σ bump)를 바꾼 뒤 뒤 patch의 membrane query를 head별 원래 크기로 맞춰(nc) 넣음 (학습 없음, 사전 등록; F 10개 판정, M 10개 점검) | bias 끔 / 켬 (seed 42 / 7 / 2026 / 123 / 1024 범위): Q1 shown 5 / 5 · 5 / 5: 중심화 score 상대 변화 0.082–0.098 / 0.029–0.041, key 쌍 뒤집힘률 1.89–2.25 % / 0.64–0.99 %, 1위 key 변화(유일 1위 행 대비) 4.2–5.0 % / 2.2–3.2 %. Q2 shown: dz_rel 0.042–0.046 / 0.043–0.049, 바뀐 예측 51–62 / 27–52 (분모 7 원천 × 4,096 beat = 28,672). Q2r shown: dz_rel 0.035–0.038 / 0.037–0.043, 뒤집힘 35–58 / 25–62. Q3 real history larger margin (size held) 4 / 5 · 4 / 5: margin 변화 평균 −0.0084 / −0.0042 (seed 1024 +0.0003 / +0.0026). Q5aux more reversals than matched-angle random rotations 5 / 5 · 5 / 5: 뒤집힘률 비 nc / rand 1.24–1.38 / 1.38–1.41. Q3p altered-history query lowers the margin less than a matched-angle random rotation 4 / 5 · 4 / 5: 쌍 margin(nc − rand) 평균 +0.0028 / +0.0070; Q3과 Q3p가 함께 성립(원래 > nc > rand)한 seed 3 / 5 · 3 / 5. 보고: query 각도 5.5–6.3°(다른 beat query 69–75°); 다른 beat query의 뒤집힘률 35–38 % / 12–16 %; bias를 뺀 내용 score 뒤집힘률(켬) 2.1–2.6 %; Q4 dz 비 nc / raw 0.85–0.91 / 0.93–0.96; lag 1 → 9 nc 뒤집힘률(seed 평균) 1.88 → 2.07 % (최대 2.18) / 0.64 → 0.88 % (최대 0.92); A = 1.0 쌍 margin 음수 5 / 5 · 3 / 5. M 10개: 뒤 변화 정확히 0 | 저장 MIT-BIH checkpoint(token 11, test 32,833 중 4,096 beat), 학습 없음, 사전 등록 (등급 B; Q3p "lowers less"의 문장은 결과 뒤에 정함; 사전 예상 18개 중 13개 맞음) | 2026-12-17 12:44, 사전 등록 11:29; `classification/results/flif-v1-mitbih-qint/`, 재계산 `forecasting/qa_20261217/recompute_qa19.py`, Codex `forecasting/qa_20261217/codex/out_results_AG.md` |
| N65 | E22 (qa20): 원래 NSMT의 종료 · 평가 규칙 (b)(early stopping patience 2, epoch당 validation 1회, 멈춘 epoch의 마지막 weight로 test), 최종 ETT recipe(HWD 10, DROP 0.1, P8 / S4, bias 끔), F8 = pop LIF (나) · D8 = Spikformer(DE), y = SpikF step별 L1 loss 더함; ETTh2 / ETTm2 × H96 / H720 × seed 42 / 7 / 2026 / 123 / 1024 (80 run, 20쌍) | 등록(마지막 weight, R %, A가 낮은 쌍 / 20, MSE / MAE margin, energy 비): S1 F8y − F8 −0.984 (17), +0.003461 / +0.001927, 1.005배, no clear difference, 채택 기준 pass(better 문턱 −1 %에 0.016 %p 미달, 4 모서리 −0.984103 ~ −0.983406); S2 D8y − D8 −0.457 (17), +0.001340 / +0.000439, 1.005배, no clear difference, below; S4 F8 − D8 +0.636 (7), −0.0020615 / −0.00119915, 0.997배, no clear difference, below. S1 칸별 ETTh2 H96 −0.922 (3 / 5), H720 −1.104 (5 / 5), ETTm2 H96 −0.555 (5 / 5), H720 −1.354 (4 / 5). 등록 label: "S1 no basis for the step loss under protocol (b) (bar pass without a clear difference)"; 옆(보고) 새 seed 123 / 1024만 −1.009 (8 / 8) better · pass. 보고: S3 −0.527 %p; S5 F8y − D8y +0.093 (10); 3-seed S1 −0.967 (9 / 12) pass; 최저 weight S1 −0.507 (16), S2 −0.486 (15), S4 +0.040 (10). 규칙 (b) 마지막 vs (a) 최저(qa18 등록값, seed 3개, 조건별 12쌍): F8 −0.221 (5), F8y −0.641 (7), D8 −0.512 (5), D8y −0.249 (4); 사후 dataset 분할 ETTh2 −1.484 (20 / 24 낮음), ETTm2 +0.672 (1 / 24 낮음), seed 퍼짐 (b)가 큰 칸 ETTh2 1 / 8 · ETTm2 7 / 8. 학습 epoch 중앙값 (b) 5(범위 3–12, 최대 도달 0; 공통 48행 (a) 15 → (b) 5), 최저 epoch 0인 run 14 / 80(모두 H720), 학습률 감소 1 / 80(줄어든 학습률로 학습한 epoch 0), 동점 0, 붕괴 0, 반올림 보류 0. 사전 예상: P1 틀림, P1 방향 · P2 · P3 · P5 맞음, P4 0 / 4 | 규칙 비교, 사전 등록(833eb160b). (a) 대 (b)는 validation 빈도 · patience · 종료 시점 · 평가 weight · 실행 batch가 함께 다름; dataset 분할과 마지막 / 최저 분해는 사후; 원래 NSMT와 동점 처리 · scheduler 입력 · L1 계산 · validation mode 차이가 남음; 같은 test split; energy는 syops 추정 | 2026-12-17 17:11, 사전 등록 16:09; `forecasting/results/flif-v1-qa20/`, 재계산 `forecasting/qa_20261217/recompute_qa20.py`, 사후 `bydataset_qa20.py`, Codex `forecasting/qa_20261217/codex/out_results_AI.md`; tag `exp/nsmt-flif-neo-20261217-qa20` |
| N66 | E24 (qa22): multi-timescale query의 validation 단계 screen. F = pop LIF (나); MQ-m(마지막 Neocortex 층 query를 branch τ별 reset 없는 state로 block마다 읽음) · MQ-s(soma가 자기 block의 branch만 읽음); MIT-BIH VAL=1 bias 끔 / 켬, ETT 규칙 (b) ETTh1 / ETTm1 × H96 / H720; seed 42 / 7 / 2026 (41 run + 재현 gate 2; ETT F = 저장 qa21 행 12개) | 등록(validation 지표; d = 변형 − F macro-F1 %p, seed 42 / 7 / 2026; R = 쌍별 L1 비 − 1의 평균, 낮은 쌍 / 12): MQ-m bias 끔 +0.324 (+1.099 / −0.107 / −0.019), 켬 +0.063 (+0.221 / −0.554 / +0.521), ETT R −0.10 % (7 / 12) → 셋 다 no clear difference, bar 미충족 → **stop**; MQ-s bias 끔 +0.382 (+0.845 / +0.545 / −0.242, bar 충족), 켬 −0.050 (−0.803 / +0.073 / +0.578), ETT R −0.06 % (6 / 12) → 셋 다 no clear difference → **screen pass**(MIT-BIH bias 끔 bar 하나). energy 비(test 입력 syops 추정) 0.9929–1.0032배, parameter 수 같음, 반올림 보류 0. 칸별(보고): MQ-m ETTh1 H96 +0.02 % (1 / 3), H720 +0.07 % (1 / 3), ETTm1 H96 −0.30 % (2 / 3), H720 −0.19 % (3 / 3); MQ-s +0.32 % (1 / 3), +0.05 % (1 / 3), −0.48 % (2 / 3), −0.12 % (2 / 3). 사전 예상 P1 · P3 · P5 맞음, P2 부분적으로 틀림, P4 틀림 | 느슨한 screen(변형마다 bar 하나면 pass; 채택 · 개선 근거 아님); 'no clear difference'는 동등성이 아님; MIT-BIH beat 단위 분할(환자 분리 아님); ETT는 규칙 (b)의 최저 validation L1; MQ-s는 branch 제한과 block별 초기 구동 크기를 함께 바꿈; AD 없음; 판정 출력 뒤 · 확인 등록 전 새 행 9개의 test 열 일부 열람(log 05:53 0절) | 2026-12-22 05:53; `forecasting/results/flif-v1-qa22/{summary.md, decision.json}`; tag `exp/nsmt-flif-neo-20261222-qa22`; Codex 결과 감사 AR |
| N67 | E25 (qa23): 저장 checkpoint에 더한 SWA(원 논문 Algorithm 1에서 착안한 pretrained AdamW 변형)의 validation 단계 screen. F = pop LIF (나), Spikformer(DE); MIT-BIH VAL=1 bias 끔(seed 42 / 7 / 2026; K 8) + ETT 규칙 (b) ETTh1 / ETTm1 × H96 / H720(seed 3개; K 1–5); 각 model의 자기 원본 A0 대비 (S1 3 + S2 24 + S3 6 = 33 run) | 등록(validation 지표; d = SWA − A0 macro-F1 %p, seed 42 / 7 / 2026; R = 쌍별 MAE 비 − 1의 평균, 낮은 쌍 / 12): F MIT-BIH −0.062 (−0.2098 / −0.2815 / +0.3067), ETT R −0.368 % (9 / 12; 쌍 수 조건은 충족, 평균 조건 ≤ −0.5 % 미달); Spikformer(DE) MIT-BIH −0.143 (−0.1902 / −0.3998 / +0.1616), ETT R −0.170 % (8 / 12) → 네 읽기 모두 no clear difference, bar 미충족 → 두 model 모두 **stop**(test 단계 없음). energy 비(test 입력 syops + neuron 추정) F 1.0030 / 1.0009, Spikformer(DE) 1.0024 / 1.0012; 반올림 보류 0. 분해(보고; 평균 / 재시작 포함 추가 학습 / BN 재계산): F MIT-BIH +0.183 (3 / 3 양수) / −0.425 (3 / 3 음수) / +0.181, Spikformer(DE) +0.374 / −0.368 / −0.149; ETT F −0.088 / −0.324 / +0.044 %, Spikformer(DE) −0.107 / −0.179 / +0.116 %. 칸별(보고): F ETTh1 H96 +0.075 % (1 / 3), H720 −0.038 % (2 / 3), ETTm1 H96 −1.113 % (3 / 3), H720 −0.395 % (3 / 3). 사전 예상 P1–P3 맞음, P4 절반 틀림 | 등록 K(0.25 budget)와 lr(base × 0.1) 한 값만; 원본 optimizer state가 없어 새 AdamW로 재시작(원래 학습을 이어 평균한 SWA 아님); 'no clear difference'는 동등성이 아님; ETT A0는 같은 validation의 batch 평균 L1로 고른 checkpoint이고 K도 같은 validation에서 정해짐(선택 편향); ETT 12쌍은 독립 표본이 아님; MIT-BIH VAL=1은 층화 fold(환자 분리 아님); lr · 재시작 · 추가 epoch의 효과는 분리되지 않음; Spikformer(DE) ETTh1 H96 seed 42 쌍은 등록 전 smoke에서 값을 봄(빼도 R −0.167 %, 7 / 11); test 성능은 실행 중 계산해 sealed에 저장, 열람 안 함; PART B는 driver 한 줄(git ls-tree --full-tree)을 고친 repo 밖 사본으로 실행(log 06:55) | 2026-12-22 07:24; `forecasting/results/flif-v1-qa23/{summary.md, decision.json, groups_qa23.txt}`; tag `exp/nsmt-flif-neo-20261222-qa23`; Codex 결과 감사 AT |
| N68 | E23 (qa21): 규칙 (b)(NSMT의 dataset별 patience ETTh1 3 · ETTh2 2 · ETTm1 3 · ETTm2 2 · AD 3, epoch당 validation 1회, 학습이 멈춘 weight로 test; 학습 loop의 다른 차이는 남음) main table. ETT 입력 96 16칸(새 12칸 72 run + qa20 4칸, seed 42 / 7 / 2026), AD SMD / MSL / SMAP / PSM × seed 3개(24 run, 마지막 / 최저 weight 모두 test), 재현 gate 2 | 등록: C1 F8(pop LIF (나)) vs D8(Spikformer(DE)) 48쌍 R +0.215 %(F8 낮음 22 / 높음 26) → no clear difference, below; C3 AD AUC-PR 평균 d −0.009 %p(7 / 5) no clear difference, PA-F1 −0.953 %p(4 / 8) no clear difference(최저 weight = N26: PA-F1 −1.446 %p worse). T1 규칙 (b) 16칸 평균 MSE / MAE 0.3699 / 0.3819(규칙 (a) 0.3682 / 0.3804); SpikF 공개 인쇄값 대비 margin +0.0000676 / −0.0000119 → 11-24 line **fail**(규칙 (a) +0.00183 / +0.00149 pass); 다른 공개 7행 line pass; 9행 중 1위 칸 MSE 4 / 16, MAE 8 / 16; energy 규칙 pass(16칸 평균 20.18 µJ = SpikF 추정의 0.0222배). 보고: C2 F8 (b) − (a) R +0.494 %(19 / 29) no clear difference(부분: ETTm1 +1.139 % worse, ETTh2 −0.559 % 채택 기준식 pass); C4 마지막 − 최저 PA-F1 pop LIF (나) −1.005 %p(SMAP seed 2026 −11.26 %p에 집중), Spikformer(DE) −1.497 %p worse; AD 4 dataset 평균 PA-F1은 네 행 모두 무작위(88.53 %)보다 낮음(SMD는 반대), AUC-PR 평균은 무작위(13.81 %)보다 높음(SMAP은 낮음). 판정기 v1 = v2 판정; P2-3 재평가(MSL seed 42 두 model, 마지막 / 최저) 모든 csv 열 같음. 사전 예상 P3 · P4 · P5 · P7 맞음, P1 · P6 일부 틀림, P2 틀림 | 규칙을 채택하지 않음(사용자 결정 (a) / (b) / (c)); 'no clear difference'는 동등성이 아님; 공개 행은 저자 protocol · 소수 셋째 자리; SpikF energy 12칸은 H720 checkpoint의 shape-only 추정; 규칙 (a)의 ETT 16칸 F8 / D8 비교는 없음; C2는 여러 학습 조건을 분리하지 않음; 비맹검(qa20 4칸 결과를 앎, 판정 전 AD test 2행 열람, 그중 1행이 재평가 표본); AD window 겹침; energy는 syops 추정 | 2026-12-22 15:34; `forecasting/results/flif-v1-qa21/{summary.md, decision.json}`(v2), `registered_v1/`; tag `exp/nsmt-flif-neo-20261222-qa21`; Codex 결과 감사 AL |
| N69 | E29 (qa28, X+): 정답 주소를 아는 합성 검색 과제(8 token × 32 sample, cue → 후보 2 + filler 4 → query 위치 readout, 4 class, 폭 128; 평가 mode에서 F의 cue 경로는 query뿐), data seed 1, test 2,048쌍; N64식 개입(K/V 고정, head별 norm 통제 nc vs 같은 각도 무작위 회전 3개); F / M / L × seed 42 / 7 / 2026 / 123 / 1024(15 run) + 해석적 대조 5개 | 등록: detected in 5/5 registered F seeds (learned and detected); abs 5/5. F fG_nc 0.913–0.992 (rand 0.303–0.422), fS_nc 0.999–1.000, conv_nc 0.659–0.943 (rand 0.247–0.273; raw conv 1.000); 해석적 POS detected (acc 0.9939, pair 0.9906), NEG_ROT · NEG_ROTP not detected, NEG_ANTI directed away, NEG_BLIND no change; M · L no change 5/5; L learned 5/5 (pair acc 0.892–0.963), F − L acc +3.096 %p 5/5 (참고 규칙 better, 보고만). 예상 6개 하위 항목 틀림(R2 자동 통과 예상 철회) | 합성 과제 · 평가 mode의 경로 제한 · data seed 하나 · 작은 고정 어휘 · rotation draw 3개; 지표 v1 → v2(G 추가)가 pilot 관찰 뒤 판정을 바꿨다(v1이면 F 5/5 not detected); head별 fG < 0.5인 head 7 / 40; "새 후보 score 상승" · "재가중이 예측 변화를 일으킴" · "직접 query가 late fusion보다 낫다 / 필요하다" · MIT-BIH 검색 주장 금지; 판정기 내부 산술 일관성 검사 부분적(실제 결과에는 불일치 없음) | 2026-12-23 02:16; `classification/results/flif-v1-xplus-qa28/{judge.json, rows/, analytic.json, raw.txt, recompute_qa28.*, codex/}`; tag `exp/nsmt-flif-neo-20261223-qa28`; Codex 결과 감사 BF "수정 후 사용" |
| N70 | E26 (qa26, 학습 없음): 고정 weight state 개입. (A) E18 F(ETTh2 H96, 입력 336 = prefix 240 + 최근 96, seed 42 / 7 / 2026)에서 경계 b = 59의 branch reset Rd · soma reset Rs · 둘 다 Rds(= prefix 없는 원본 forward, bitwise) · blank · donor(3 draw) · shuffle(3 draw); L · FC 보고만. (B) 저장 MIT-BIH F 10(bias 끔 / 켬 × 5 seed) · ETT F 12에서 branch readout 억제(full · carry · 학습 표본 RMS 맞춤 · random), weight 기술 | (A) F R: Rd −5.334 % (−6.44 / −5.62 / −3.94), Rds −4.815 %, blank −3.887 %, shuffle −1.324 % 모두 better (3 / 3); Rs −0.509, donor −0.240 no clear difference; 모든 조건 Q · S · Z · P reached (donor Q 1.469 최대); Rds FR 표 줄 "in this F the boundary state may have increased the error"; 최근 발화율 orig 6.03 / 14.43 % → Rd 0.97 / 2.71, Rds 0.80 / 2.17, blank 0.83 / 4.65, shuffle 7.32 / 16.54 %; Rd_naive +0.436 % (보고). L: Q · S · Z 구조적 0, donor +2.00 worse, shuffle −1.50 better (보고). FC: reset 3개 ncd. (B) B1 full32 − full4: MIT 끔 −12.245 / 켬 −6.536 %p (5 / 5), ETT −2.719 %p (12 / 12) → τ4 상대 손해 큼; B2 MIT −4.936 / −2.072 shown, ETT −0.904 ncd; B3 mfull32 − mfull4: MIT +0.539 (4 / 5) / +0.687 (5 / 5) shown(반대 방향), ETT +0.080 ncd; B4 MIT −6.607 / −1.602, ETT −1.467 shown; gain label MIT "direction reversed after RMS matching", ETT "shown under full suppression, unclear after RMS matching"; carryall MIT 38.23 / 21.34 %p, ETT +3.81 % (11 / 12). weight: τ4 absolute window gain 비중이 초기와 학습 모든 neuron에서 최대, 초기 대비 최대 변화 MIT 0.0491 / ETT 0.0527; 유효 kernel 단일 지수 잔차 중앙값 MIT 2.97–3.29 % / ETT 7.47–8.36 % (초기 3.29 / 8.33 %). 탐색(미등록): F + Rds vs FR −2.74 %, F + blank vs FC −3.83 %. 예상 (가) 판정 6 / 15, (나) 3 / 6 | 고정 weight 의존 ≠ 필요성(학습 때 없던 state, 발화 · query 크기 동시 변화, shuffle은 발화 증가에도 better → 발화 감소를 공통 원인으로 읽지 않음); E18 dataset · horizon · prefix 하나, 3 seed, test set 하나; B3은 τ32 전부 vs τ4 일부(0.15–0.32) 제거, 맞춤은 학습 표본 개입 없는 forward RMS, test 실제 정규화 제거 비율 차 MIT ≤ 0.25 %p · ETT ≤ 1.0 %p, 뒤 neuron 절대 제거량 복원 불가; MIT 끔 B3 여유 0.039 %p · seed 42 반대; carryall 손해를 memory의 독립 가치로 쓰지 않음(ETT carryall 발화 0.005–0.14 %); 탐색 비교는 결과를 본 뒤 추가 · validation 근거 없음 → reset을 방법 · 일반화 이득으로 쓰지 않음; "prefix memory is harmful" · "slow branch carries more information" · "requires heterogeneous τ" · "did not learn to select timescales" · "late fusion is more robust" 금지; energy 안 잼 | 2026-12-23 03:08; `forecasting/results/flif-v1-qa26/{flif-v1-qa26-decision.json, recompute_qa26.*, codex/}`, `forecasting/results/flif-v1-ett-qa26e18/A_shard0of1.jsonl`, `forecasting/results/flif-v1-qa26br-shards/B_shard{0,1}of2.jsonl`; tag `exp/nsmt-flif-neo-20261223-qa26`; Codex 결과 감사 BG "수정 후 사용" |
| N71 | E30 (qa29, X1): MIT-BIH 11 token, relative position bias 끔, seed 42 / 7 / 2026 / 123 / 1024. F = graded 직접 pre-reset membrane query(`rd_pop_lif_memd`, 저장 행), Qs = Neocortex soma spike → q_linear → BN → q_lif(`rd_pop_lif_spk`, 신규 5), QKs = Qs + K를 Neocortex spike에서(`--neo_key_neo 1`, 신규 5; SpikeWeave-inspired, 재현 아님). 마지막 epoch test macro-F1, 5-seed 규칙 ±0.5 %p · 4 / 5, bar +0.1 %p · energy ≤ 1.5× | C1 F − Qs +0.4734 / +0.7405 / −0.2297 / +0.6194 / −0.3436 → +0.2520 (3 / 2) no clear difference, energy 0.8906×, bar only; C2 Qs − QKs −0.1012 / −0.5763 / +0.1590 / −0.4299 / −0.5232 → −0.2943 (1 / 4) no clear difference, 0.9935×, reverse bar only; C3 F − QKs → −0.0423 (3 / 2) not shown, 0.8848×; 보고(3 seed) F − B +0.084 (N50 역방향), B − Qs +0.244 bar only, F − Qs +0.328 (= N10); macro-F1 평균 F 91.592 / Qs 91.340 / QKs 91.634 %; energy µJ 7.850 / 8.814 / 8.872; params 1,083,264 / 1,230,720 / 1,230,720; gate 39 field PASS, Qs seed 42 / 7 / 2026 = 저장 Qs* (C1의 새 seed는 123 · 1024뿐); 반올림 보류 0 / 24 | "graded 직접 query는 spike-projected query · SpikeWeave-inspired spike Q/K routing과 등록 기준의 분명한 차이 없음(동등성 아님); parameter와 attention matmul 제외 syops 추정 energy가 작음". C1: readout 값 · q_linear · q_lif가 함께 바뀜; C2: K에 기억 넣기 / Hippocampus 내용 빼기, per-step spike / T_h 반복 복사, k_bn 분포, gradient 경로 비분리; Q-only 진입점은 F · Qs 공유 구조. 금지: 정확도 동등 · 우위, "Neocortex key가 정확도를 높인다", SpikeWeave 우열 · 재현, graded membrane 필요성, hardware energy 감소 · 무손실, 기억 > 위치. 공개: coordinator가 02:54에 판정기 전 RESULT 6행 열람(예측 · 규칙은 02:14:38 commit에 고정, 변경 없음) | 2026-12-23 03:37; `classification/results/flif-v1-mitbih-qa29{-repro,t}/raw.txt`, `forecasting/results/flif-v1-qa29/{flif-v1-qa29-decision.json, flif-v1-qa29-summary.md, recompute_qa29.*, codex/}`; tag `exp/nsmt-flif-neo-20261223-qa29`; Codex 결과 감사 BH "수정 후 사용" |

---

## 7. 용어 (논문에서 쓰는 영어 용어)

| 용어 | 이 논문에서의 뜻 |
|---|---|
| token-aligned dynamics (T = N) | Neocortex가 token t를 time step t에 받는다. token을 T번 반복해 넣지 않는다 |
| memd readout | Neocortex 마지막 layer soma의 reset 전 membrane potential |
| membrane shortcut | neuron 입력 전류 쪽의 실수값 residual. layer 사이 신호는 spike로 남는다 |
| population LIF | reset 없는 LIF branch 여러 개(τ 4–32)와 reset 있는 soma 하나로 된 neuron |
| order-shuffled / memoryless control | Neocortex만 token 순서를 섞어 / token마다 state를 지우고 다시 학습한 대조 |
| test-time shuffling | 학습된 model에서 test 때만 token 순서를 섞어 오차가 얼마나 커지는지 보는 평가 (reliance) |
| recall probe | 고정된 Neocortex state에서 과거 token을 선형으로 읽어 내는 진단 (accumulation aux를 학습 손실이 아니라 readout으로 씀) |

---

## 8. 변경 이력 (append-only)

| 날짜 | 바뀐 것 | 이전 → 이후 | log 항목 |
|---|---|---|---|
| 2026-12-09 | 문서 생성 (v0.1): T0, C1–C7, X1–X5, E1–E5, N01–N18 | — | 2026-12-09 19:40 (사전 등록 E1 / E2와 같은 commit) |
| 2026-12-10 | v0.2: E1 / E2 결과 반영. N19–N23 추가. C1 상태 partial 유지, 등급 C → B(담음·씀) / C(이득), 근거·한계 갱신(정확도 이득을 주장하지 않음). C2 한계에 N19 / N20 추가. C7 등급 C → B, 근거에 N20–N22 추가. E1 / E2 완료. T0 남은 실험 E1–E5 → E3–E5 | C1 등급 C, 근거 N06–N09 → 위와 같음 (문장 v1은 그대로) | 2026-12-10 04:38 |
| 2026-12-10 | v0.3: E3 / AD 결과 반영. N24–N27 추가. C3 근거에 N24, 등급 B → A (입력 336, 4 dataset 평균) / not supported (ETTh2 / ETTm2만), 한계에 문장 범위 문제. C2 근거에 N24. C6 AD 근거에 N25–N27 (등급 D 유지). C7 근거에 N27. X3 / X4 근거 추가. 2.2 AD 행 갱신. E3 완료, E5 일부 완료. T0 남은 실험 E3–E5 → E4, E5 | C3 등급 B (ETTh1 / ETTm1, 입력 336만), 남은 실험 E3 → 위와 같음 (문장 v1은 모두 그대로) | 2026-12-10 17:12 |
| 2026-12-10 | v0.3.1: E4 상태만 갱신 (MIT-BIH ETT recipe / patch 8 시험 사전 등록). 주장 문장과 N 항목은 그대로 | 미시작 → 준비 중 | 2026-12-10 19:30 (사전 등록 mitreg) |
| 2026-12-10 | v0.3.2: MIT-BIH (A) / (B) 결과. N28 추가. 2.2 분류 행, C6 한계에 N28, E4 상태 갱신. 주장 문장, 상태, 등급은 그대로 | E4 (A) / (B) 학습 중 → 둘 다 채택 안 함, (A)+(B) 시작 직전 | 2026-12-10 20:42 |
| 2026-12-10 | v0.3.3: MIT-BIH (A)+(B) 결과. N29 추가. 2.2 분류 행, C6 한계에 N29, E4 상태 갱신. 주장 문장, 상태, 등급은 그대로 | E4 (A)+(B) 시작 직전 → 채택 안 함, 분류 설정 후보 = 지금 기준 | 2026-12-10 21:40 |
| 2026-12-10 | v0.3.4: C3 근거 등급 정정과 한계 추가(학습 없음). E2는 등록 전에 본 결과를 포함한 집계라 등급 A → C(내 17:12 실수; 19:48 검토와 Codex 23:03 검토가 같은 판단). C3 한계에 N30(validation 반전), N31(입력 96 M − D), attention window 문구 미검증을 더함. C1 근거에 "기억 범위 4 token은 상한이 아니다"를 더함. N30, N31 추가(둘 다 사후). E3 행 보충. 주장 문장과 상태는 그대로(C3 철회 또는 축소는 사용자 결정) | C3 등급 A (E2) / not supported (E1) → C (E2) / not supported (E1) | 2026-12-10 23:11 |
| 2026-12-10 | v0.3.5: MIT-BIH 약한 head 정규화(mitwd 1단계) 결과. N32 추가. 2.2 분류 행, C6 한계, E4 상태에 N32. 주장 문장, 상태, 등급은 그대로 | E4 약한 정규화 사전 등록 → 1단계 채택 안 함, 2단계(patch 8) 진행 중 | 2026-12-10 23:18 |
| 2026-12-10 | v0.3.6: MIT-BIH Neocortex 발화 / 의존도 측정(요청 2, 학습 없음). N33 추가. C1 근거에 분류 후보 설정의 "쓴다" 근거(N33)와 한계. 주장 문장, 상태, 등급은 그대로 | 없음 | 2026-12-10 23:36 |
| 2026-12-10 | v0.3.7: E6(U 조건 원인 분리) 사전 등록. 5절 E6 행, C1 / C3 / C5 남은 실험에 E6. 주장 문장, 상태, 등급, N 항목은 그대로 | C3 남은 실험: 사전 등록 예정 → E6 진행 중 | 2026-12-10 23:41 |
| 2026-12-11 | v0.3.8: E7(MIT-BIH head dropout / wd 분리), E8(recall probe 보강 (a) / (b)) 사전 등록. 5절 E7 / E8 행. 주장 문장, 상태, 등급, N 항목은 그대로 | 없음 | 2026-12-11 00:56 |
| 2026-12-11 | v0.3.9: E8 (a) 결과. N34 추가. C1 근거에 "담는 과거의 대부분은 학습 전 LIF 동역학이 준다"(N34)와 한계. 주장 문장, 상태, 등급은 그대로 | 없음 | 2026-12-11 01:37 |
| 2026-12-11 | v0.3.10: MIT-BIH patch 8 + 약한 head 정규화 결과(worse, 채택 안 함). N35 추가, E4 행 갱신. 주장 문장, 상태, 등급은 그대로 | 없음 | 2026-12-11 02:15 |
| 2026-12-11 | v0.3.11: E7 결과(MIT-BIH head dropout만 / wd만, 셋 다 채택 안 함). N36 추가. 2.2 분류 행, C6 한계, E4 / E7 행 갱신(E4 상태 칸의 중복 문장 하나 삭제). 주장 문장, 상태, 등급은 그대로 | E7 진행 중 → 완료 | 2026-12-11 02:30 |
| 2026-12-11 | v0.3.12: E8 (b) 결과(not shown). N37 추가. C1 근거에 N37과 한계. E8 행 갱신((c) 조건 충족). 주장 문장, 상태, 등급은 그대로 | E8 (b) 진행 중 → 완료 | 2026-12-11 02:33 |
| 2026-12-11 | v0.3.13: E6 결과. N38, N39 추가. C1 한계·남은 실험, C3 한계·남은 실험, C5 근거·한계·남은 실험, E6 행, 주장 요약표의 근거·남은 실험 칸 갱신(C1 칸에 빠져 있던 N34, N37도 넣음). 주장 문장, 상태, 등급은 그대로(C3 처리는 사용자 결정 대기) | E6 진행 중 → 완료 | 2026-12-11 02:43 |
| 2026-12-11 | v0.3.14: 학습 없는 분석과 감사 반영. 2.1 membrane shortcut 설명 정정. N40(입력 336 checkpoint 선택 분석), N41(probe (b) dataset별) 추가. C1 / C2 / C3 / C6 한계 추가, C2 / C3 남은 실험, 주장 요약표, E9–E12(제안, 등록 전) 추가. 주장 문장, 상태, 등급은 그대로(C3 철회 등은 사용자 결정 대기) | 2.1 표의 "다음 layer는 0/1 spike만 받는다" → 정정 | 2026-12-11 19:12 |
| 2026-12-11 | v0.3.15: E8 (c)의 MIT-BIH 부분 사전 등록(E8 행). 입력 336 부분은 보류. 주장 문장, 상태, 등급, 수치 등록부는 그대로 | E8 행 "(c) … 따로 설계·등록 예정(입력 336 기억 없는 대조 checkpoint가 E6에서 생긴 뒤)" | 2026-12-11 19:47 |
| 2026-12-11 | v0.3.16: E8 (c) MIT-BIH 결과. N42, N43 추가. C1 근거(분류 후보 설정 probe)와 그 한계, 주장 요약표 C1 근거 칸, E8 행 갱신. 주장 문장, 상태, 등급은 그대로 | E8 행 (c) 사전 등록 → 완료(MIT-BIH 부분) | 2026-12-11 19:59 |
| 2026-12-11 | v0.3.17: E13 사전 등록(5절 행 추가). E10 행에 (다)가 E13에서 진행된다는 줄 추가. 주장 문장, 상태, 등급, 수치 등록부는 그대로 | E10 상태 칸 "제안, 등록 전 (사용자 결정 대기)" → 같은 문장 + E13 연결 | 2026-12-11 21:31 |
| 2026-12-12 | v0.3.18: E13 결과. N44–N46 추가. C1 근거(과거 내용 vs 위치 신호)와 한계, C4 근거(짧은 τ), C5 보고(아이디어 A), 주장 요약표 C1 / C4 / C5 근거 칸, E13 행 갱신. 주장 문장, 상태, 등급은 그대로 | E13 상태 "사전 등록" → "완료" | 2026-12-12 01:24 |
| 2026-12-13 | v0.3.19: E14 사전 등록(5절 행). C5 문장 v1 → v2, 제목과 주장 요약표 이름 정정, C5 남은 실험, 주장 요약표 C1 / C4 / C5 남은 실험 칸에 E14. 상태, 등급, 수치 등록부는 그대로 | C5 v1: "We propose a sub-threshold readout that passes the soma's pre-reset membrane potential, a graded summary of the token history, directly as the attention query of the fast pathway, without a query projection or query neuron. Membrane shortcuts keep inter-layer signals binary. The graded readout matches a spike readout in accuracy at lower energy." | 2026-12-13 |
| 2026-12-13 | v0.3.20: E14 학습 없는 평가 1부 결과. N47, N48 추가. C1 근거(과거 → 뒤 표현 개입, fill 위치 구조)와 한계, 주장 요약표 C1 근거 칸, E14 행 갱신. 주장 문장, 상태, 등급은 그대로 | E14 상태 "사전 등록" → "사전 등록; 평가 1부 완료" | 2026-12-13 17:55 |
| 2026-12-13 | v0.3.21: E14 상태와 기록 칸에 학습 뒤 진단(qa13diag, 보고만) 사전 등록을 더함. 등록부, 주장 상태, 등급은 그대로 | — | 2026-12-13 |
| 2026-12-14 | v0.3.22: E14 상태와 기록 칸에 요청 6 재학습(VAL=0) 사전 등록을 더함. 등록부, 주장 상태, 등급은 그대로 | — | 2026-12-14 02:29 |
| 2026-12-14 | v0.3.23: E14 학습 결과 해석과 학습 뒤 진단. N49–N53 추가. C1 근거(대표 ablation, relative position bias와의 관계, token 수)와 한계(bias를 켠 Spikformer(DE)), C4 근거 [N49], C5 근거 [N50]과 남은 실험, 주장 요약표 근거 · 남은 실험 칸, E14 행 갱신. 주장 문장, 상태, 등급은 그대로 | — | 2026-12-14 02:44 |
| 2026-12-14 | v0.3.24: E14 요청 6 재학습 결과. N54 추가. C1 근거 [N52] 문장(validation label이 test에서 확인되지 않음)과 [N54] bullet(한계 포함), 주장 요약표 C1 근거 칸, E14 행(완료) 갱신. 주장 문장, 상태, 등급은 그대로 | — | 2026-12-14 04:22 |
| 2026-12-15 | v0.3.25: E15(사용자 요청 12-15 4 · 5번: MIT-BIH token 끝점 × token당 sample 짝 실험, bias 켠 대조, seed 5개) 사전 등록을 실험 대기열에 더함. 등록부, 주장 문장, 상태, 등급은 그대로 | — | 2026-12-15 01:41 |
| 2026-12-15 | v0.3.26: E15 결과. N55–N57 추가. C1 근거 [N55]–[N57]과 한계 [N57](bias를 켜면 token 11개에서 다섯 gap not shown; 주장하지 않는 것 두 가지), C5 근거 [N57], 주장 요약표 C1 / C5 근거 · 남은 실험 칸, E15 행(완료), E16 / E17 제안 행. C6 문장 v2(최상급 삭제, energy 출처 표기, "competitive")와 SpikF energy 출처 한계. 상태와 등급은 그대로 | C6 v1: "A single spiking architecture handles forecasting, classification and anomaly detection. On 16 ETT settings it attains lower average error than the strongest published spiking forecaster (SpikF) and five DNN baselines while using about 2 % of SpikF's synaptic-operation energy." | 2026-12-15 07:14 |
| 2026-12-15 | v0.3.27: E16 / E17 행을 "사전 등록 (qa16)"으로 바꿈(late fusion 형태, position-only의 학습 위치 table, seed 5개, bias 끔 / 켬). 주장 요약표 C1 / C5의 남은 실험 칸. C1 한계에 기억 없음 대조의 발화 단서(기억 없음 Neocortex 발화 0.21–0.34 %, 초기 gradient 0; 11-03 CinC 기록을 MIT-BIH gap 읽기에 다시 붙임). 주장 문장, 상태, 등급은 그대로 | E16 / E17: 제안, 사용자 결정 대기 → 사전 등록 (qa16) | 2026-12-15 20:46 |
| 2026-12-15 | v0.3.28: E16 / E17 결과. N58 추가. C1 근거 · 한계(관측 평균은 position-only가 높음, 쓰면 안 되는 문장, Codex V 문장 후보)와 남은 실험, C5 근거(direct − late fusion not shown, coupling label)와 남은 실험, 주장 요약표의 근거 · 남은 실험 칸, E16 / E17 행, E18 행(제안). 주장 문장, 상태, 등급은 그대로(문장 교체는 사용자 결정 뒤 (라)) | E16 / E17: 사전 등록 (qa16) → 완료; E18 제안 | 2026-12-15 22:35 |
| 2026-12-16 | v0.3.29: E18 행을 "사전 등록 (qa17)"로 바꿈(prefix clipping, stage A 범위를 좁힘, recipe 실패 보류; Codex W), E19(patch 32 / stride 32) 행 추가, 주장 요약표 C1의 남은 실험 칸, C1 남은 실험. 등록부, 주장 문장, 상태, 등급은 그대로 | E18: 제안 → 사전 등록 (qa17); E19 사전 등록 (qa17) | 2026-12-16 01:17 |
| 2026-12-16 | v0.3.30: E18 / E19 결과. N59, N60 추가. C1 근거 · 한계(history utility 실패, stage A의 checkpoint 민감도, 쓰면 안 되는 문장, 문장 v1의 "linear cost"와 "without positional encoding" 범위 — Codex X P1, (라)에서 고침), C5 근거(E18 F − L), C6 근거 · 한계(tokenization 효율, 반복 대조도 query를 공유하므로 비교 범위는 state 전달 + 반복 횟수), 주장 요약표(근거 · 남은 실험 칸), E18 / E19 행. 주장 문장, 상태, 등급은 그대로(문장 교체는 사용자 결정 뒤 (라)) | E18 / E19: 사전 등록 (qa17) → 완료 | 2026-12-16 03:45 |
| 2026-12-17 | v0.3.31: E20(qa18) 결과. N61 추가. C6에 보고 줄(tokenization 효율 후보, Neocortex 고유 이점 아님, 쓰면 안 되는 문장 둘). E20 행 추가(사전 등록 11절은 "E19로 적는다"고 했으나 E19는 qa17 P32 / S32라 E20으로 정정). 주장 문장, 상태, 등급은 그대로 | E20: 완료 | 2026-12-17 00:28 |
| 2026-12-17 | v0.3.32: (1) 1A절 신설(사용자 요청 12-17 3번): Introduction 흐름, 기여별 이야기 · 도입 근거 · delta · 후보 문장 · 근거와 반대 근거, 확인한 문헌 목록 R1–R32 · RE1–RE4(30 + 4 확인, 2 서지만; 원문 문장은 `NSMT/research_notes/PAPER_DRAFT 도입근거 문헌 확인/citations_verified.md`)와 재조사 문헌. (2) E21(qa19) 사전 등록 행. (3) N62(이전 단계 결합 형태 비교), N63(4-branch kernel 단일 지수 근사) 추가, C4 한계 [N63], C5 근거 [N62]와 남은 실험, C7 남은 실험, 주장 요약표 C4 / C5 / C7 칸. 주장 문장, 상태, 등급은 그대로 | E21: 없음 → 사전 등록 (qa19) | 2026-12-17 11:29 |
| 2026-12-17 | v0.3.33: E21(qa19) 결과. N64 추가. 1A.2 · 1A.4 · 1A.5의 E21 언급을 [N64]로 바꿈. C1 근거, C5 근거 · 한계 · 남은 실험, C7 근거 · 한계 · 남은 실험, 주장 요약표 C1 / C5 / C7 칸. 주장 문장, 상태, 등급은 그대로 | E21: 사전 등록 → 완료 | 2026-12-17 12:44 |
| 2026-12-17 | v0.3.34: (1) E22(qa20) 사전 등록 행. (2) SpikeWeave 공개 기록 반영(존재 여부에 이견이 있어 공개 기록을 재확인: 공개 OpenReview API에 투고 1건 + 저자 comment 11건; research note `NSMT/research_notes/SpikeWeave 공개 기록 확인/`): 1A.2 선행 정렬 · delta 단서 · 쓰지 않는 문장, 1A.3 delta · 남은 대조 근거, 1A.4 delta, 1A.7 상태와 열린 위험. (3) MASSANet · Sci. Sin. Inf. 2026 전문 접근 불가 표시(사용자 확인). 수치 등록부, 주장 문장, 상태, 등급은 그대로 | E22: 없음 → 사전 등록 | 2026-12-17 16:09 |
| 2026-12-17 | v0.3.35: E22(qa20) 결과. N65 추가. C6 보고(E22) 줄과 한계(규칙 (a) 대 (b)의 dataset별 방향 차이, 쓰면 안 되는 문장 2개). 주장 문장, 상태, 등급은 그대로 | E22: 사전 등록 → 완료 | 2026-12-17 17:11 |
| 2026-12-21 | v0.3.36: E23(qa21) 사전 등록 행. 수치 등록부, 주장 문장, 상태, 등급은 그대로 | E23: 없음 → 사전 등록 | 2026-12-21 17:38 |
| 2026-12-21 | v0.3.37: E23 판정기 v2 정정 기록(Codex 계획 감사 AJ "고친 뒤 승인", 학습 중 · 판정 전; 원래 NSMT의 마지막 weight test 경로 확인). 수치 등록부, 주장 문장, 상태, 등급, §5 E23 행은 그대로 | E23: 사전 등록 (판정기 v2) | 2026-12-21 18:06 |
| 2026-12-22 | v0.3.38: E24(qa22) 사전 등록 행. 수치 등록부, 주장 문장, 상태, 등급은 그대로 | E24: 없음 → 사전 등록 | 2026-12-22 00:17 |
| 2026-12-22 | v0.3.39: E24(qa22) 결과. N66 추가. C4 · C5 보고 줄, C5 남은 실험, 주장 요약표 C4 / C5 칸. §5 E24 행의 사전 등록 시각 자리표시 'HHMM'(2026-12-21로 잘못 적힘)을 실제 2026-12-22 00:17로 정정. 주장 문장, 상태, 등급은 그대로 | E24: 사전 등록 → screen 완료 | 2026-12-22 05:53 |
| 2026-12-22 | v0.3.40: E25(qa23) 사전 등록 행. 수치 등록부, 주장 문장, 상태, 등급은 그대로 | E25: 없음 → 사전 등록 | 2026-12-22 06:06 |
| 2026-12-22 | v0.3.41: E25(qa23) 결과. N67 추가. C6 보고(E25) 줄과 한계(쓰면 안 되는 문장 5개). 주장 요약표, 주장 문장, 상태, 등급은 그대로 | E25: 사전 등록 → 완료(두 model stop) | 2026-12-22 07:24 |
| 2026-12-22 | v0.3.42: E23(qa21) 결과. N68 추가. C6 보고(E23) 줄과 한계(쓰면 안 되는 문장 3개). 주장 요약표, 주장 문장, 상태, 등급은 그대로 | E23: 사전 등록 → 완료 | 2026-12-22 15:34 |
| 2026-12-22 | v0.3.43: checkpoint 규칙 결정(사용자: (a); qa21 test 결과를 본 뒤의 사후 선택). C6에 결정 줄(한계, 쓰면 안 되는 문장 3개), E23 행 상태. 수치 등록부, 주장 문장, 상태, 등급은 그대로 | E23: 완료(규칙 미채택) → 완료(규칙 (a) 채택) | 2026-12-22 15:48 |
| 2026-12-23 | v0.3.44: E29(qa28) 사전 등록 행. 수치 등록부, 주장 문장, 상태, 등급은 그대로 | E29: 없음 → 사전 등록 | 2026-12-23 01:36 |
| 2026-12-23 | v0.3.45: E26(qa26) · E27(qa24) 사전 등록 행. 수치 등록부, 주장 문장, 상태, 등급은 그대로 | E26 · E27: 없음 → 사전 등록 | 2026-12-23 01:46 |
| 2026-12-23 | v0.3.46: E30(qa29) 사전 등록 행. 수치 등록부, 주장 문장, 상태, 등급은 그대로 | E30: 없음 → 사전 등록 | 2026-12-23 02:13 |
| 2026-12-23 | v0.3.47: E29(qa28) 결과 — §5 E29 행 완료 [N69], §6 N69, §3 C7 근거에 N69. 주장 문장과 등급은 그대로(C1 · C5 · C7) | E29: 사전 등록 → 완료 | 2026-12-23 02:16 |
| 2026-12-23 | v0.3.48: E28(qa25) 사전 등록 행. 수치 등록부, 주장 문장, 상태, 등급은 그대로 | E28: 없음 → 사전 등록 | 2026-12-23 02:24 |
| 2026-12-23 | v0.3.49: E26(qa26) 결과 — §5 E26 행 완료 [N70], §6 N70, §3 C1 · C4 · C7 근거에 N70. 주장 문장과 등급은 그대로(C1 · C4 · C7; 결정은 사용자의 contribution 재확립 단계) | E26: 사전 등록 → 완료 | 2026-12-23 03:08 |
| 2026-12-23 | v0.3.50: E31(qa27) 사전 등록 행. 수치 등록부, 주장 문장, 상태, 등급은 그대로 | E31: 없음 → 사전 등록 | 2026-12-23 03:19 |
| 2026-12-23 | v0.3.51: E32(qa30) 사전 등록 행. 수치 등록부, 주장 문장, 상태, 등급은 그대로 | E32: 없음 → 사전 등록 | 2026-12-23 03:34 |
| 2026-12-23 | v0.3.52: E30(qa29) 결과 — §5 E30 행 완료 [N71], §6 N71, §3 C1 · C5 근거에 N71. 주장 문장과 등급은 그대로(C1 · C5; 결정은 사용자의 contribution 재확립 단계) | E30: 사전 등록 → 완료 | 2026-12-23 03:37 |
