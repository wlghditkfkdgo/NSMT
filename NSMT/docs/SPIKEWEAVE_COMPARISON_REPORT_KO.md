# SpikeWeave와 우리 모델(NSMT)의 비교 보고서

- 작성: 2026-12-24 (KST)
- 대상 독자: 이 연구를 처음 보는 프로젝트 매니저
- 상태: 별도 감사 agent(Codex)의 검토를 두 번 받았다. 1차 감사 BR은 "수정 후 사용"(지적 55건)이었고, 고친 판을 다시 본 재확인 BS도 "수정 후 사용"(새 사실 오류 6건, 과장 7건, 요약본 11곳)이었다. 이 판은 두 검토의 지적을 모두 반영한 것이다. 처리 내역은 `fixes_BR.md`와 log 항목에 있다.
- 비교 대상 논문: "SpikeWeave: Spiking Self-attention across Thousands of Timesteps" (익명 저자, ICLR 2027 투고, OpenReview Submission 41322, 투고 기록 생성일 2026-09-18)

**근거 표기 규칙**
- "원문 N행"은 SpikeWeave PDF의 왼쪽 여백에 인쇄된 행 번호다. 표 번호와 식 번호도 원문을 따른다.
- SpikeWeave의 숫자는 모두 **원문 보고값**이다. 우리가 다시 실행해 확인한 숫자가 아니다.
- 우리 숫자에는 출처를 붙인다. N 번호는 논문 초안 `NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md`(v0.3.58)의 근거 행이다. log는 `docs/MODI_PROJECT_LOG.md`의 항목 시각이다.
- 우리 숫자 뒤의 괄호에는 실험 전에 등록한 규칙으로 내린 판독을 적는다. 규칙은 실험마다 다르다.
  - 분류 과제의 5 seed 비교: 평균 차이가 0.5 %p 이상이고 5개 seed 중 4개 이상이 같은 방향이면 뚜렷한 차이다. 채택 기준은 평균 이득 0.1 %p 이상, energy 1.5배 이하다.
  - 예측 과제(ETT)의 일반 비교: 쌍마다 오차 비율(앞 모델 MSE / 뒤 모델 MSE − 1)을 구해 평균한 값이 −1 % 이하이고 3분의 2 이상의 쌍에서 오차가 낮으면 better, 반대 방향이면 worse다. E18과 N70의 MSE 판정은 세 seed 모두 같은 방향이어야 한다.
  - 3 seed 비교와 진단(학습 없는 개입 측정)은 각 실험에 등록한 규칙을 따른다.
- 판독 용어
  - **shown / better**: 성능 비교에서는 등록 기준에서 앞 모델이 뚜렷하게 나았다는 뜻이다. 학습 없는 접근 진단(N64, N72)에서 shown은 점수나 예측의 변화가 등록 기준을 충족했다는 뜻이다.
  - **worse**: 등록 기준에서 앞 모델이 뚜렷하게 나빴다.
  - **reversed**: 우리가 기대한 방향의 반대로 뚜렷한 차이가 났다.
  - **not shown / no clear difference**: 기준을 넘지 못했다. 차이가 있다고 말할 수 없다는 뜻이며, 같다는 뜻은 아니다.
  - **bar only**: 뚜렷한 차이는 아니지만 채택 기준만 넘었다. **reverse bar only**는 반대 방향으로 채택 기준만 넘었다는 뜻이다.
  - **mixed**: checkpoint나 seed의 일부만 기준을 충족했다.
  - **보고만**: 등록에서 판정하지 않기로 한 비교다.
- 근거가 없는 항목은 "시험 안 함" 또는 "미확인"으로 적는다.

**논문의 상태**
- PDF 각 쪽 머리말에는 "Under review as a conference paper at ICLR 2027"이라고 적혀 있다.
- 사용자(연구 책임자)는 이 논문이 최근 채택(accept)되었다고 전했다.
- 우리는 채택 여부를 독립적으로 확인하지 못했다. OpenReview 공개 기록(2026-12-17 확인)에는 투고 1건과 저자 답변 11건이 있었다. 심사자 원문은 보지 못했다.

---

## 0. 요약

### 한 줄로
SpikeWeave와 우리 모델은 핵심 설계 두 가지가 겹친다. 우리의 차이는 기억을 attention의 query에 연결하는 방식이다. 이 연결이 정확도에서 낫다는 근거는 아직 없다.

### 불리한 점

| 항목 | 내용 | 근거 |
|---|---|---|
| 시간 정렬과 그 동기가 겹침 | 데이터의 한 위치마다 neuron을 한 번 갱신한다는 설계와 그 이유를 SpikeWeave 공개 투고본이 이미 제시했다 | 원문 015–016, 086–087행 |
| 다중 시간척도 dendrite가 겹침 | reset 뒤에도 남는 dendrite 흔적과 별도 soma를 SpikeWeave가 더 크게 구현하고 재학습 대조까지 했다 | 원문 088–090, 272–295, 1134–1146행 |
| 유일한 공통 benchmark(SHD)에서 크게 낮음 | 우리 최고 평균 83.83 %, SpikeWeave 96.43 %. 12.6 %p 낮고 protocol도 다르다 | N76, `baseline_table_qa31.md`; 원문 377행 |
| SHD에서 우리 연결 방식에 불리한 결과 | 기억을 뒤쪽에 더하는 대조(L)가 F보다 2.92 %p 높았다. spike query(Q2)가 연속값 query(Q1)보다 1.14 %p 높았다 | N75, N76 (둘 다 reversed) |
| 긴 기억의 증거가 약함 | SpikeWeave는 기억을 지우면 큰 손실이 났다. 우리는 attention 창 밖 기억의 효용 시험이 실패했고, 학습된 모델에서 경계 기억을 지우자 오차가 오히려 줄었다 | 원문 456–457행; N59, N70 |

### 남는 차별점

| 항목 | 내용 | 근거의 강도 |
|---|---|---|
| 기억이 attention에 들어가는 방식 | 별도 경로의 reset 전 membrane을 BatchNorm만 거쳐 query로만 쓴다. key · value는 다른 경로의 spike다 | 설계상 사실. 정확도 우위는 확인되지 않았다(N71 not shown). 비용이 작다는 근거는 MIT-BIH 하나이고, 그 비용 차이가 query만 쓰는 구조 때문인지는 분리하지 못했다 |
| 경로별 시간 사용 | 기억 경로는 token마다 1번 갱신하고, attention 경로는 같은 입력을 4번 반복한다 | 기억 경로 쪽 근거 하나(N57). attention 경로의 반복이 필요한지는 시험 안 함 |
| 순서 정보가 들어가는 길 | 명시적 위치 인코딩과 mask 없이, query를 통해 순서가 들어간다 | 구조는 code로 확인. SHD의 순서 대조 두 개에서 shown. 위치 정보의 효과는 판정하지 못했다 |
| 시계열 과제 | 시계열 예측, 심전도 분류, 이상 탐지를 평가했다. SpikeWeave는 평가하지 않았다 | 예측은 등록 기준을 통과했지만 학습 설정과 최종 checkpoint 규칙을 test 결과를 본 뒤 골랐다. 이상 탐지는 AUC-PR 개선이 확인되지 않았고, PA-F1은 Spikformer(DE)보다 1.45 %p 낮았다. 네 dataset 평균 PA-F1은 무작위 점수보다도 낮아 참고 지표로만 쓴다(worse) |

### 정해진 것과 정해지지 않은 것
- 정해진 것: 진단 · 평가 절차 자체는 contribution에서 제외한다(사용자 결정 2026-12-24).
- 정해지지 않은 것: contribution의 최종 배치와 문장은 사용자 결정을 기다린다. 이 보고서의 처리 방향은 모두 제안이다.
- 진행 중: key도 기억에서 만드는 대조(qa32)를 사전 등록하고 있다. 나머지 후보 실험은 제안 단계다.

---

## 1. 두 모델 한눈에

### 1.1 처음 읽는 분을 위한 용어
- **token**: 모델이 한 번에 읽는 입력 단위다. 시계열을 일정 길이로 자른 조각(patch) 하나가 token 하나다.
- **benchmark와 protocol**: benchmark는 여러 연구가 같이 쓰는 표준 시험 과제다. protocol은 그 과제의 데이터 처리, 학습, 평가 규칙이다.
- **seed**: 학습을 시작할 때 쓰는 난수의 초기값이다. seed를 바꿔 여러 번 학습하면 결과가 우연인지 볼 수 있다.
- **validation과 test, checkpoint**: validation은 학습 중 설정을 고르는 데 쓰는 자료다. test는 최종 성능 평가를 위한 자료다. 이 연구에서는 일부 설정 선택과 구현 점검에도 test 결과를 사용했다(3.9절). checkpoint는 학습 중 저장한 weight다.
- **SNN (spiking neural network)**: neuron이 0과 1의 신호(spike)로 정보를 주고받는 신경망이다. 곱셈 대신 덧셈이 많아 energy가 적게 든다는 것이 장점으로 꼽힌다.
- **membrane potential (막전위)**: neuron 안에 쌓이는 연속값이다. 입력이 들어오면 오르고, 시간이 지나면 줄어든다. 문턱을 넘으면 spike를 낸다.
- **LIF neuron**: 위와 같이 쌓고, 새고, 문턱을 넘으면 spike를 내는 가장 흔한 neuron이다.
- **reset**: spike를 낸 뒤 막전위를 낮추는 것이다. 방식에 따라 막전위에 담긴 과거 흔적의 일부 또는 전부가 지워진다. 두 모델이 쓰는 subtractive reset은 문턱만큼만 빼므로 전부를 지우지는 않는다.
- **dendrite branch와 soma**: neuron 안을 둘로 나눈 설계다. branch는 reset 없이 과거를 서로 다른 속도로 잊으면서 흔적을 보관한다. soma는 branch 흔적을 모아 spike를 내고 reset한다. 두 모델 모두 branch 흔적이 soma reset 뒤에도 남는다.
- **attention의 query, key, value**: attention은 각 위치가 다른 위치에서 정보를 가져오는 연산이다. query는 "무엇을 찾는가", key는 "각 위치가 무엇을 가졌는가", value는 "가져올 내용"이다.
- **spiking attention**: softmax(점수를 확률로 바꾸는 정규화) 없이 spike로 계산하는 attention이다. Spikformer의 spiking self-attention(SSA)이 대표적이다(원문 156–164행). SpikeWeave는 query · key · value가 모두 spike인 SSA를 쓴다. 우리 모델은 별도 기억 경로의 연속값을 query로 쓰고, key · value는 다른 경로의 spike로 쓰는 cross-attention이다.
- **projection**: 값에 학습되는 행렬을 곱해 다른 공간으로 옮기는 층이다.
- **BatchNorm, LayerNorm**: 값의 크기를 일정하게 맞추는 정규화 층이다.
- **상대 위치 bias**: attention 점수에 두 token 사이의 거리 정보를 더해 주는 장치다. 위치 정보를 명시적으로 주는 방법 중 하나다.
- **direct encoding (반복 입력)**: 정지한 입력을 neuron 시간축 위에 여러 번(T번) 반복해 넣는 관행이다.
- **chunk와 causal mask**: chunk는 긴 sequence를 일정 길이로 자른 구간이다. causal mask는 각 위치가 자기와 그 앞 위치만 보게 막는 장치다.
- **평가 지표**: MIT-BIH 심전도 분류는 macro-F1(각 class의 F1을 같은 비중으로 평균한 값이다. F1은 정밀도와 재현율의 조화평균이다), SHD 음성 분류는 accuracy(맞힌 비율)를 쓴다. ETT 예측은 MSE · MAE(예측 오차, 낮을수록 좋음)를 쓴다. 이상 탐지는 AUC-PR과 PA-F1을 쓴다.
- **syops와 AC · MAC**: syops는 synapse 연산 수로 energy를 추정하는 방법이다. AC는 덧셈 한 번(0.9 pJ), MAC은 곱셈-덧셈 한 번(4.6 pJ)으로 계산한다. 두 논문 모두 이 45 nm 계수를 쓴다(원문 510–511행). 실제 칩에서 잰 전력이 아니다.
- **claim 등급**: 우리 초안이 주장마다 매긴 근거 등급이다. A는 최종 설정 · 사전 등록 · 3 seed 이상 · 두 판정 통과, C는 이전 설정이거나 사후 분석, D는 근거 없음이다(초안 §0, §3).

### 1.2 구조 비교

| 항목 | SpikeWeave (원문) | NSMT F (우리 기준 모델) |
|---|---|---|
| 목표 | 수천 step의 긴 sequence 처리 (원문 제목 001–002행, 025–027행) | 짧은 시계열 창에서 과거 맥락을 attention에 넣기. 주 설정은 MIT-BIH 11 token, ETT 24 token, SHD 100 token (N57, N75; log 2026-12-04 23:23) |
| 큰 구조 | 한 줄로 쌓은 block L개. 각 block 안에서 DEMA(dendrite 기억) → soma → attention 순서로 처리 (원문 213–215행, Figure 2) | 경로 두 개. Neocortex 경로는 기억을 맡고, Hippocampus 경로는 spiking attention을 맡는다 |
| 시간 사용 | 위치마다 neuron을 1번 갱신한다. 별도 반복 축이 없다 (원문 086–087, 898행) | Neocortex는 token마다 1번 갱신한다. Hippocampus는 같은 창을 T_h = 4번 반복한다 |
| 기억 단위 | LRA 설정에서 feature당 dendrite branch K = 16개. decay를 학습하며, 2–1024 위치의 log 격자로 초기화한다 (원문 866, 893–894, 912–913행). SHD 설정의 K는 원문에서 확인하지 못했다 | unit마다 branch 4개. τ 4 / 8 / 16 / 32 token으로 고정한다 |
| soma | 별도 spiking soma, subtractive reset. branch 흔적은 reset 뒤에도 유지된다 (원문 293–295, 917행) | 같은 형태다. soma τ 2, subtractive reset |
| 기억이 attention에 들어가는 곳 | soma spike S → projection + LayerNorm + ternary LIF → **query와 key**. value는 입력 event E에서 만든다. S에서 ternary context gate R, binary update gate U, 연속값 candidate C도 만든다 (원문 243–248, 255–263행) | 마지막 Neocortex 층 soma의 **reset 전 membrane** → BatchNorm만 → **query만**. key · value는 Hippocampus의 spike다 |
| query · key · value의 형태 | 셋 다 −1 / 0 / 1 spike(ternary) | query는 연속값, key · value는 0 / 1 spike |
| attention 범위 | chunk 안에서만 causal하게 본다. 앞 chunk의 key · value는 직접 보지 못한다. 앞 chunk의 정보는 dendrite, soma, 다른 LIF의 state로 넘어온다 (원문 326–338, 352–356행). 따로 호출한 입력 사이에는 state를 유지하지 않는다 (원문 535–536행) | 창 전체를 mask 없이 본다. 미래 token의 key · value도 보인다 |
| 위치 정보 | 원문에서 positional encoding 언급을 찾지 못했다(문자열 검색). 위치 대조 실험도 없다 | 상대 위치 bias를 끄고 켜는 두 설정을 모두 평가한다. 기억 없이 위치표만 준 대조도 있다 |
| 정규화 | LayerNorm, RMSNorm. Image 과제는 BatchNorm이며 학습 때 batch와 sequence 전체 통계를 쓴다 (원문 Table 5, 900–903행) | BatchNorm |
| 평가 과제 | S-MNIST, PS-MNIST, SHD, LRA 5개 (원문 108–110행) | ETT 예측 16칸, MIT-BIH 심전도 분류, 이상 탐지 4개 dataset, SHD |
| 비용 보고 | token당 MAC · AC 추정(45 nm 계수), 같은 조건에서 GPU 학습 · 추론 시간과 peak memory 비교 (원문 5.3–5.4절) | syops 추정 energy로 판정한다. attention 연산은 따로 세어 보고만 한다. run 시간과 GPU peak 기록은 일부 있으나, 모델별로 같은 조건에서 잰 시간 · memory 비교는 없다 |
| seed | LRA preset은 과제마다 seed 1개를 명시한다 (원문 943–946행). 별도 PS-MNIST 단일 시간척도 대조는 3 seed다 (원문 1173행). SHD 주 결과의 반복 횟수는 미확인 | 주요 분류 비교는 5 seed, ETT 주 결과표는 3 seed다. 별도 비교의 반복 횟수는 실험마다 다르다 |
| code | "will be made publicly available in a future release" (원문 560–561행) | 우리 Git 저장소(`exp/nsmt-flif-neo` branch)에 있다. 공개 여부는 이 보고서에서 다루지 않는다 |

### 1.3 SpikeWeave의 대표 결과 (원문 보고값)

| 과제 | 결과 | 원문 |
|---|---|---|
| S-MNIST / PS-MNIST | 99.46 % / 98.44 %, parameter 0.97M | 372행 |
| SHD | 96.43 %, 100 step, parameter 0.27M | 377행 |
| LRA 5개 평균 | 82.40 %. 비교한 bidirectional S4(84.03 %)보다 낮다 | 109–110행, Table 2(414–422행) |
| LRA Text | 87.64 %, 비교 대상 중 최고 | 109–110행 |

---

## 2. 중복되는 주장 (우리에게 불리한 것부터)

### 2.1 token 순서에 neuron 시간을 맞춘다 — 가장 큰 겹침
- **SpikeWeave의 주장**: direct encoding에서는 "Neuronal dynamics are thus spent on re-encoding a static input rather than on modeling temporal structure"(원문 015–016행). 그래서 위치마다 neuron을 한 번 갱신하고, 같은 network 크기에서 neuron 갱신 수가 O(TN)에서 O(N)으로 준다고 쓴다(원문 071–073, 086–087행, Figure 1).
- **우리 주장 (초안 C-a)**: patch(token)마다 Neocortex를 한 step 진행해, 데이터 시간과 neuron 시간을 같게 한다. 동기가 겹친다.
- **불리한 점 1**: 이 시간 정렬 자체를 우리 기여로 주장하기 어렵다.
  - SpikeWeave 공개 투고본(2026-09-18)이 이미 제시했다.
  - 시계열 SNN에서는 Lv et al.(ICML 2024)의 "Temporal Alignment"가 먼저 썼다(log 2026-12-23 01:36).
  - 이전 NSMT preprint에도 같은 정렬(T = N)이 있었다(초안 §1).
  - 초안도 이미 "이 줄만으로는 delta가 아니다"라고 정리했다(초안 1A.2).
- **불리한 점 2**: 시간 사용 방식에서 SpikeWeave가 더 철저하다. 우리 Hippocampus 경로는 여전히 같은 창을 4번 반복한다. SpikeWeave의 Figure 1이 비판하는 반복이 우리 모델 안에 남아 있다. 두 모델 전체의 neuron 갱신 수는 모델 크기가 달라 비교하지 않았다.

### 2.2 "spike를 내면 흔적이 지워진다"는 문제 제기와 그 해법
- **SpikeWeave**: LIF가 query · key spike를 만들 때 각 spike가 reset 방식에 따라 시간 흔적을 일부 또는 전부 지운다고 짚는다(원문 077–081행). "How to retain multiscale context while generating query and key spikes for SSA remains an open question"이라고 쓴다(원문 083–084행). 해법은 reset 없는 dendrite branch와 별도 soma다(원문 088–090행).
- **우리**: 같은 문제를 membrane query의 근거로 써 왔다. spike는 reset으로 흔적을 줄이지만, reset 전 membrane에는 남아 있다는 설명이다(초안 1A.4).
- **불리한 점**: 문제 제기 자체는 새롭지 않다. 우리가 내세울 수 있는 것은 해법의 형태(연속값 membrane을 query로 직접 쓴다)다.

### 2.3 다중 시간척도 branch — 상대가 더 크고 더 많이 시험했다
- **SpikeWeave**: LRA 설정에서 branch 16개의 decay를 학습한다. 단일 시간척도 대조도 재학습으로 시험했다(PS-MNIST, 3 seed, 원문 Table 10).
  - 이 대조는 주 결과보다 작은 설정(D 64, 2층, 5,000 update)에서 했다. 16-branch 모델의 정확도는 90.41 ± 0.28 %다(원문 1140, 1170–1174행).
  - 고정 단일 τ 2 · 32는 16-branch 모델보다 각각 6.92 · 2.78 %p 낮았다. 학습 단일 τ(초기값 2 · 32)는 각각 7.68 · 2.62 %p 낮았다(원문 1141–1145행).
  - 긴 단일 τ는 차이가 작았다. 고정 τ 1024는 −0.12 ± 0.91 %p, 학습 τ(초기값 1024)는 −0.42 ± 0.75 %p였다(원문 1143, 1146행).
  - 저자도 "identify long-retention single-branch memory as a competitive choice"라고 썼다(원문 1188행).
- **우리 (초안 C-b)**: branch 4개, τ 고정. 여러 시간척도가 필요하다는 근거가 없다.
  - DH-SNN neuron과 비교해 뚜렷한 차이가 확인되지 않았다(N11, no clear difference).
  - 학습되는 τ는 이득이 없어 채택하지 않았다(N12).
  - τ를 짧게 바꾸거나 절반으로 줄인 변형과 뚜렷한 차이가 확인되지 않았다(N44, N49, no clear difference).
  - 마지막 층 query를 branch τ별 state로 나눠 읽는 MQ-m과, soma가 자기 block의 branch만 읽게 하고 query에는 기존 reset 전 soma membrane을 쓰는 MQ-s는 validation screen에서 모두 no clear difference였다. MQ-s는 느슨한 screen 기준 하나를 넘었지만 개선은 확립되지 않았다(N66). branch state를 projection으로 읽은 Q1과 soma membrane을 projection으로 읽은 Q0의 차이는 두 과제 모두 not shown이었다(N76).
  - 초기 weight에서 4-branch kernel은 6 · 11 · 24 token 길이에서 단일 지수 하나로 근사하면 상대 오차가 1.12 · 3.29 · 8.33 %다(N63, 계산값). 학습 뒤의 근사 잔차 중앙값은 MIT-BIH 2.97–3.29 %, ETT 7.47–8.36 %였다(N70, 기술 통계).
- **불리한 점**: 이 꼭지를 독립 기여로 뒷받침할 실험 근거가 없다. method 절로 옮기자는 제안이 있다(log 2026-12-23 18:42, 2026-12-24 03:48; 결정 대기).

### 2.4 기억 state가 attention의 질문을 정한다
- **SpikeWeave**: dendrite 기억이 실린 soma spike로 query와 key를 만든다(원문 245–248행).
- **우리**: 기억 state(membrane)로 query를 만든다.
- **불리한 점**: "기억이 attention의 query를 만든다"는 큰 틀은 겹친다. 차이는 세부(query만, 연속값, 별도 경로)에 있다. 이 세부가 정확도에 도움이 된다는 근거는 아직 없다(3.3, 3.4절).

### 2.5 유일한 공통 benchmark(SHD)에서 크게 낮다
- **SpikeWeave**: SHD 96.43 %, parameter 0.27M, 100 step(원문 377행, Table 1).
- **우리**: 5 seed test accuracy 평균은 기준 모델 F가 80.76 ± 4.45 %, 최고 평균인 Q2가 83.83 ± 0.97 %다(N75, N76, `baseline_table_qa31.md`; Q2 − F는 보고만).
- 우리 Q2의 5 seed 평균 83.83 %는 SpikeWeave가 보고한 96.43 %보다 12.60 %p 낮다. SpikeWeave 값의 반복 횟수는 미확인이다.
- protocol이 다르다.
  - 우리는 처음 1초만 쓰고, 10 ms 구간 100개로 나누고, 화자 1명(화자 9)을 validation으로 쓰고, augmentation 없이 50 epoch 학습한다(N75).
  - SpikeWeave는 100 step을 명시했지만, 시간 표현은 "must be specified separately"라고만 썼다(원문 862–863행). binning, 절단, validation, checkpoint 선택의 세부는 미확인이다.
- **불리한 점**: 모델 우열을 판정할 수 없고, "SHD에서 경쟁력이 있다"고도 쓸 수 없다. SHD는 우리에게 기전 확인용 과제다.

### 2.6 긴 sequence의 기억 증거 — 상대가 더 강하다
- **SpikeWeave**: 학습된 weight를 고정하고 chunk 경계마다 dendrite state를 0으로 지웠다(soma와 다른 LIF state는 유지).
  - ListOps는 D = 80, chunk 512의 별도 참조 모델에서 validation 512개로 쟀다. 57.42 %에서 36.72 %로 떨어졌다(−20.70 %p). ListOps 주 설정(D 128, chunk 128)과 다른 모델이다(원문 449–457, 873, 953–959행).
  - Text는 D = 256 주 구조에서 25,000개로 쟀다. −0.696 %p였다. Text는 validation과 test가 같은 자료다(원문 456–457, 961–966행).
  - Text를 길이별로 나누면 3,584 위치 초과 구간에서 −4.52 %p, 3,073–3,584 구간에서 −3.00 %p였다(원문 465–466행).
- **우리 (재학습 비교)**: attention 창 밖 과거의 효용을 시험한 E18(ETTh2, 입력 336 = 앞부분 240 + 최근 96, 3 seed)이 실패했다. 앞부분을 읽은 F의 MSE는, 앞부분을 건너뛰고 0 state에서 시작하도록 따로 학습한 FR보다 쌍별 평균 2.19 % 높았다(N59, worse). 등록 판독은 "history utility failed"였다.
- **우리 (고정 weight 개입, SpikeWeave의 방식에 가장 가까움)**: 같은 E18 F의 weight를 고정하고 경계에서 기억을 지웠더니 오차가 오히려 줄었다. dendrite(branch) reset 뒤 MSE가 5.334 %, branch와 soma를 함께 reset한 뒤 4.815 % 낮아졌다(N70, 둘 다 better, 3 / 3). 이 설정에서 앞부분 기억의 효용은 지지되지 않았다.
- **불리한 점**: "긴 과거를 기억해서 쓴다"는 주장에서는 SpikeWeave가 앞선다. 우리는 짧은 창의 기억만 다룬다.

### 2.7 energy 추정 계수는 같고 집계 범위는 다르다. 실측은 상대가 더 했다
- 두 논문 모두 45 nm AC · MAC 계수로 energy를 추정한다(원문 510–511행). 계수는 같지만 세는 범위가 다르다(5.3절).
- SpikeWeave는 같은 조건에서 모델별 학습 step 시간, 추론 latency, peak memory를 비교했다(원문 Table 3). 우리에게는 일부 run 시간과 GPU peak 기록만 있다(log 2026-12-16 03:45, 2026-12-22 07:24). 같은 조건의 모델별 비교는 없다.
- 우리 ETT의 낮은 energy(SpikF 추정의 0.0222배, N01)는 같은 뼈대의 Spikformer(DE)에도 거의 그대로 있다. 그래서 기억 경로의 효과로 쓰지 않는다(초안 C6 한계).

### 2.8 학습된 모델에 개입해 기억 사용을 재는 분석
- **SpikeWeave**: 경계 reset과 branch 억제로 학습된 모델이 무엇에 의존하는지 잰다(원문 5.2절, 부록 C).
  - ListOps에서 느린 1/4 억제는 −4.30 %p, 빠른 1/4 억제는 +0.98 %p(95 % 구간이 0을 포함), 무작위 1/4 억제(1회)는 −7.81 %p였다(원문 459–461, 981–983행). 억제로 없어진 branch gain의 양도 조건마다 달랐다(원문 1101–1105행).
- **우리**: 고정 weight에서 state와 query를 바꾸는 진단을 여러 번 했다(N48, N64, N70, N72, N73). N70에서는 학습 표본에서 제거할 신호의 RMS를 맞추도록 억제 비율을 조정하자, MIT-BIH에서 빠른 branch와 느린 branch의 상대 손해 방향이 뒤집혔다.
- **불리한 점**: 분석 방식 자체는 새롭지 않다. 사용자 결정(2026-12-24)으로 진단 · 평가 절차는 contribution에서 뺐다.

### 2.9 softmax 없는 spiking attention과 causal attention 변형
- 두 모델 모두 Spikformer 계열의 softmax 없는 attention을 쓴다.
- Codex 논의 BP(2026-12-24, code와 문헌을 읽은 논의)는 causal mask, 대각 아래(lower-triangular) attention, 행렬곱 순서 바꾸기, 누적합 형태에 각각 선행 연구가 있다고 확인했다(SpikeWeave Eq. 21, Katharopoulos et al. 2020, Spikformer, Decision SpikeFormer). 그래서 이것들을 처음 제안했다고 주장할 근거가 없다.

### 2.10 겹침이 우리 주장에 주는 영향

| 우리 초안의 꼭지 | 겹침 정도 | 처리 방향 |
|---|---|---|
| C-a token 순서 = neuron 시간 | 동기와 정렬 자체가 겹침 | 제안: SpikeWeave와 Lv et al.(2024)을 인용하고 method로 둔다. "경로별 시간 사용"은 구조상 차이로 남긴다 |
| C-b 다중 시간척도 neuron | 대부분 | 제안: method 절로 옮긴다 |
| C-c 기억을 query로 | 큰 틀만 겹침 | 제안: 주 차별점 후보로 둔다 |
| C6 시계열 과제 · 저전력 | 과제 범위는 겹치지 않음. energy 추정은 공통 요소 | 제안: 적용 범위 꼭지로 둔다 |
| C7 진단 · 평가 절차 | 분석 방식이 겹침 | 확정: 사용자 결정으로 contribution에서 제외 |

---

## 3. 구별되는 점

각 항목 끝에 근거의 강도를 적는다. "설계 사실"은 구조가 다르다는 뜻일 뿐이고, 그것이 낫다는 뜻은 아니다.

### 3.1 구조: 경로 두 개 대 한 줄
- **차이**: SpikeWeave는 기억, soma, attention이 한 block 안에서 같은 위치를 차례로 처리한다. 우리는 기억 경로(Neocortex)와 attention 경로(Hippocampus)를 따로 두고, 둘은 query에서만 만난다.
- **의미**: 기억의 영향이 attention에 들어가는 지점이 query 하나다. 그래서 key · value를 고정하고 query만 바꾸는 진단으로, 기억이 attention이 읽는 대상을 바꾸는지 직접 잴 수 있다.
- **진단 결과**
  - MIT-BIH: 과거 입력을 바꾸면 query의 key별 점수와 순위가 바뀌었다(N64, bias 끔 · 켬 모두 shown).
  - ETT: 같은 진단에서 점수 변화는 ETTh1 · ETTm1 모두 shown이었다. 예측 변화는 ETTm1에서 shown, ETTh1에서 mixed(checkpoint 6개 중 5개가 기준 충족)였다(N72).
- **근거의 강도**: 설계 사실과 접근 진단이다. 이 구조가 정확도에 이득이라는 근거는 없다.

### 3.2 시간 사용: 경로별로 나눈다
- **차이**: SpikeWeave에는 별도 반복 축이 없다. 우리는 기억 경로만 sequence 시간(token마다 1 step)으로 돌리고, attention 경로에는 반복(T_h = 4)을 남겼다.
- **근거가 있는 쪽**: Neocortex를 token마다 독립적으로 4번 반복 계산하고 token 사이 state를 넘기지 않은 대조(R)와 비교했다.
  - MIT-BIH, bias 끔: F의 macro-F1이 0.549 %p 높았다(shown). F의 추정 energy는 R의 0.8005배였다(N57).
  - bias 켬: −0.104 %p로 not shown이었다(N57).
  - 이 비교에서는 반복 횟수와 state 전달이 함께 달라진다. 두 요인의 효과는 분리되지 않았다(초안 C6 범위 주석).
- **근거가 없는 쪽**: attention 경로에 반복이 필요한지는 시험 안 함. T_h = 1 / 2 대조가 제안되어 있다(등록 안 함).
- **근거의 강도**: 기억 경로 쪽 비교 하나다. SpikeWeave와 달리 우리 모델에는 위치당 4회 반복이 남아 있다(2.1절).

### 3.3 기억 → attention 연결: query에만 넣는다
- **차이**: SpikeWeave는 기억을 query와 key 둘 다에 넣고, value는 입력에서 만든다. 우리는 기억을 query에만 넣고, key · value는 다른 경로의 spike로 둔다.
- **비교한 대조 (MIT-BIH, 11 token, bias 끔, 5 seed, test macro-F1, N71)**
  - Qs: Neocortex soma spike를 projection과 query LIF에 통과시켜 query를 만든다.
  - QKs: Qs에 더해 key도 Neocortex spike에서 만든다. SpikeWeave를 본뜬 대조이며 재현은 아니다.
- **결과**
  - F − QKs: −0.042 %p, not shown. F의 추정 energy는 QKs의 0.8848배, parameter는 1,083,264개 대 1,230,720개로 147,456개(12 %) 적었다.
  - Qs − QKs: −0.294 %p, reverse bar only. 추정 energy 0.9935배. key 출처를 바꾸면서 key 입력의 반복 방식, 정규화 입력 분포, 학습 신호의 전달 경로도 함께 달라졌다.
- **해석의 한계**: F와 QKs는 query 값(연속값 대 spike), projection, query neuron, key 출처가 함께 다르다. 비용 차이가 "query에만 넣는다"는 점 때문인지는 분리하지 못했다.
- **진행 중**: SHD에서 key를 membrane으로 만드는 두 조건(연속값 key, spike key; 각 5 seed)을 비교하는 qa32를 사전 등록하고 있다. 아직 학습 전이다.
- **근거의 강도**: F가 QKs보다 parameter와 추정 energy가 작다는 사실은 MIT-BIH 한 과제에서만 있다. 정확도 우위는 없다.

### 3.4 연속값 readout: projection 없이 membrane을 그대로 쓴다
- **차이**: SpikeWeave의 query는 soma spike를 projection + LayerNorm + ternary LIF에 통과시킨 spike다. 우리 query는 reset 전 membrane에 BatchNorm만 거친 연속값이다. query용 projection과 neuron이 없다.
- **비교한 변형 (qa31, N76)**
  - Q0: soma membrane에 projection을 더했다.
  - Q1: 마지막 층 branch 4개의 state를 projection으로 읽는다(읽는 state와 입력 차원도 바뀐다).
  - Q2: Q1에 query LIF를 더해 spike query로 만든다.
- **유리한 근거**
  - MIT-BIH macro-F1에서 세 변형 모두 F보다 평균이 낮았다. Q0 − F −0.326 %p, Q1 − F −0.120 %p(둘 다 reverse bar only), Q2 − F −0.257 %p(보고만). energy는 F의 1.95–4.79배였다(N76).
  - Qs 대조와 비교하면 F − Qs +0.252 %p로 bar only였다. energy는 0.8906배였다(N71).
  - 과거 token을 선형으로 복원하는 정도(R²)는 9개 checkpoint × 3개 lag의 27칸 모두 membrane이 spike보다 높았다. 차이는 0.046–0.081이었다(N50, 진단).
- **불리한 근거**
  - 같은 N50 진단에서 class를 맞히는 선형 probe는 9개 checkpoint 모두 spike 쪽이 높았다.
  - SHD에서는 Q0와 Q1이 둘 다 F보다 1.93 %p 높았다(N76, bar only). 추정 energy는 F의 1.035배와 1.138배였다.
  - SHD에서 Q1 − Q2는 −1.140 %p였다. spike query Q2가 연속값 Q1보다 높았다(N76, worse / reversed).
  - SHD에서 F − L은 −2.915 %p였다. late additive fusion(L)이 F보다 높았다(N75, worse / reversed). L은 query를 기억 없이 만들고, 따로 정규화한 Neocortex state를 output projection의 Linear · BN 뒤, LIF 직전에 더한다. query 출처, 결합 위치, parameter 수가 함께 달라 결합 위치만의 효과는 분리되지 않았다.
  - MIT-BIH의 Q1 − Q2는 +0.137 %p로 bar only였다(N76).
- **근거의 강도**: projection이 없는 연속값 query가 더 싸다는 근거는 MIT-BIH에 있다. 정확도는 과제마다 섞여 있고, SHD에서는 반대 방향이다.

### 3.5 attention 범위와 순서 정보
- **차이**: SpikeWeave는 chunk 안에서 causal하게 보고, chunk 밖은 state로만 받는다. 저자도 한계로 "context from earlier chunks is compressed into finite-dimensional states, which do not provide direct attention to individual earlier positions"라고 쓴다(원문 534–535행). 우리는 창 전체를 mask 없이 직접 본다.
- **순서가 들어가는 길 (Codex BP가 code로 검토한 표현)**
  - 상대 위치 bias를 끄면 우리 attention 연산 자체는 token 순서를 모른다.
  - query가 Neocortex의 순차적 state에서 나오므로, 명시적 위치 인코딩이나 mask 없이도 token 순서에 민감한 표현을 만들 수 있다.
  - 평가 모드(BatchNorm 통계 고정)에서 token i의 query는 token 0..i만의 함수다. 학습 중에는 BatchNorm이 sequence 전체 통계를 쓰므로 엄밀히 causal하지는 않다.
  - mask처럼 미래 정보를 막지는 않는다. key · value는 미래 token에서도 온다.
  - bias를 끄고 평균 pooling을 쓰는 Spikformer(DE)는 token 순서를 바꿔도 출력이 같다. F의 query는 그렇지 않다.
- **근거**
  - SHD: Neocortex 입력 순서를 섞어 재학습한 대조(S)보다 F가 8.33 %p 높았다(shown, N75). frame 순서를 쓸 수 없는 Spikformer(DE)보다 7.41 %p 높았다(shown, N75).
  - SHD의 기억 없음 대조(M)와 위치표 대조(P)는 Neocortex 활성 검사에서 실패했다. 그래서 SHD에서 기억과 위치 정보의 효과는 판정하지 못했다(N75).
  - MIT-BIH: 기억 없이 학습 위치표만 준 대조(P)가 macro-F1 평균에서 F보다 0.252 %p 높았다(not shown, N58).
- **해석의 한계**
  - 초안은 SHD 결과를 "순서 정보를 쓴다는 입증"으로 쓰지 않기로 했다(N75 금지 표현).
  - 순서에 민감하다는 것과 절대 위치를 학습했다는 것은 다르다(BP). query가 주는 정보 중 얼마가 위치이고 얼마가 과거 내용인지는 나누지 못했다.
  - 여기 인용한 순서 대조는 MIT-BIH 11 token과 SHD 100 token 설정이다. ETT에서는 별도 길이 시험으로 입력 720(180 token)까지 평가했다(N05; log 2026-12-04 23:23).
- **근거의 강도**: 구조상 순서에 민감하다는 점은 code로 확인했고, SHD의 두 순서 대조가 이를 뒷받침한다(shown). 위치 인코딩보다 낫다는 근거는 없다.

### 3.6 위치 정보를 통제한 대조
- **차이**: SpikeWeave 원문에는 위치 대조가 없다. 우리는 상대 위치 bias를 끈 설정과 켠 설정, 기억 없이 학습 위치표만 준 대조(P), 순서를 섞어 학습한 대조(S)를 함께 평가한다.
- **우리 결과 (MIT-BIH, 11 token, 5 seed, macro-F1)**
  - bias 끔: F − 기억 없음(M) +0.281 %p, F − 순서 섞기(S) +0.434 %p로 둘 다 bar only였다(N57).
  - bias 켬: 순서 섞기, 기억 없음, 반복, Neocortex 제거, Spikformer(DE)와의 다섯 차이가 모두 not shown이었다(N57).
  - F − M의 차이가 bias를 켜면 줄어드는지는 등록 기준에서 확인되지 않았다(N57, no clear interaction).
  - 위치표만 준 P는 bias 끔에서 F보다 평균 0.252 %p 높았다(not shown, N58).
- **근거의 강도**: 사실이다. 이것은 평가 · 분석에 가까워 사용자 결정에 따라 contribution으로 쓰지 않고, 실험 절의 결과로 둔다.

### 3.7 비용
- **연산 회계상 차이**: 우리 query는 token마다 한 번 계산해 4번 복사한다. query용 projection과 neuron이 없다. key · value가 0 / 1 spike이므로 attention의 두 행렬곱을 덧셈으로 셀 수 있다. 실제 GPU 구현은 일반 행렬곱(dense matmul)을 한다(BP). SpikeWeave도 Q · K · V가 event라 "projections and attention require only accumulations"라고 답했다(저자 공개 답변). 덧셈으로 셀 수 있다는 점은 차별점이 아니다.
- **측정된 비교 (MIT-BIH, 같은 code 안)**: F는 QKs의 0.8848배, Qs의 0.8906배다(N71).
- **SpikeWeave와 직접 비교한 energy는 없다.** SpikeWeave의 Table 4는 자기 모델만 보고한다. 우리는 SpikeWeave를 구현해 재지 않았다.
- **불리한 점 1**: 아래 비교에서 기억 경로는 추정 energy를 늘렸다. MIT-BIH bias 끔과 SHD에서 F는 Spikformer(DE)보다 각각 4.7 %, 23.0 % 높았다. 과제 전체로 일반화하지는 않는다(ETT에는 이 비가 1보다 작은 비교도 있다).
  - MIT-BIH bias 끔 5 seed에서 F / Spikformer(DE)의 syops 추정은 1.047배다(log 2026-12-15 22:35).
  - 이전 Codex 재집계는 F / Neocortex 제거 모델을 syops 약 1.042배, neuron 갱신 추정 포함 약 1.115배로 계산했다(log 2026-12-11 19:12). 초안 C6은 같은 값을 F / Spikformer(DE)로 적었다. 두 기록의 비교 대상이 다르고, 우리가 따로 검증하지 않았다.
  - SHD에서 F는 Spikformer(DE)의 1.230배였다(N75).
  - 그래서 "기억이 거의 공짜"라고 쓸 수 없다.
- **불리한 점 2**: energy 식은 Neocortex를 선형 recurrence 비용으로 센다. 그런데 기본 실행 code는 매 token에서 과거 증분을 다시 합산한다(Codex 지적, log 2026-12-11 19:12). "실행 code가 선형 비용"이라고 쓸 수 없다.
- **근거의 강도**: 같은 code 안에서 기억 연결 방식끼리 비교한 근거만 있다.

### 3.8 과제 영역: 시계열
- **차이**: SpikeWeave는 시계열 예측, 심전도, 이상 탐지를 평가하지 않았다. 시계열 spiking 연구는 인용만 했다(원문 038, 131–133행).
- **ETT 예측**
  - 16칸 평균 MSE / MAE 0.3682 / 0.3804로 SpikF 공개 표의 0.3700 / 0.3819보다 조금 낮았다. 등록 기준을 통과했고 초안 등급은 A다(N01).
  - checkpoint 규칙 (a)에서 나온 결과다. 이 규칙은 규칙 (b)의 test 결과를 본 뒤 사용자가 고른 사후 선택이다(log 2026-12-22 15:48). recipe도 test로 골랐다(초안 C6).
  - 원래 NSMT 절차인 규칙 (b)에서는 SpikF 대비 오차 기준을 넘지 못했다(N68).
  - MAE 기준 통과는 공개값의 인쇄 반올림(±0.0005)을 고려하면 하한이 기준에 못 미친다(초안 C6 한계, Codex AL 참고 분석).
  - 16칸 중 6칸은 우리 MSE가 SpikF보다 낮지 않았다(N02).
  - 추정 energy는 SpikF의 0.0222배였다(N01). SpikF의 정확도는 논문 표 값이고 energy는 우리가 SpikF 구현에 같은 syops 계산을 적용한 값이라 출처가 다르다. 16칸 중 12칸은 H720 checkpoint에 출력층 크기만 바꾼 추정이다(초안 C6).
  - ETT 입력 96의 등록 주 비교 12쌍(ETTh1 · ETTm1 × H96 · H720)에서 순서 섞기, 기억 없음, Spikformer(DE) 대비 차이가 모두 not shown이었다(N19). 다른 입력 길이와 과제에서 better가 일부 관찰됐으나 일관된 기여는 확립되지 않았다.
- **MIT-BIH 분류**: bias를 끄면 F가 Spikformer(DE)보다 macro-F1 0.555 %p 높았다(shown, N57). bias를 켜면 −0.398 %p로 not shown이었다.
- **이상 탐지**
  - AUC-PR은 Spikformer(DE) 대비 개선이 확인되지 않았다(N26, no clear difference).
  - PA-F1은 Spikformer(DE)보다 1.45 %p 낮았다(N26, worse).
  - 네 dataset 평균 PA-F1은 무작위 점수보다도 낮아 참고 지표로만 쓴다(N68, 보고).
- **근거의 강도**: "SpikeWeave가 다루지 않은 시계열 예측에서, 등록 기준을 통과한 경쟁력 있는 오차를 낮은 추정 energy로 냈다"까지 쓸 수 있다. 위의 사후 선택과 반올림 한계를 함께 적어야 한다. 기억 경로의 독립 기여는 확인되지 않았다. "시계열 SNN 중 처음"이라고 쓰려면 문헌 확인이 먼저다.

### 3.9 평가 설계
- **SpikeWeave**
  - LRA preset은 과제마다 seed 1개라고 원문이 밝힌다(원문 943–946행).
  - Text 분석에서는 validation과 test가 같은 25,000개이고, 그 collection의 정확도로 checkpoint를 골랐다(원문 963–965행).
  - 원문이 반복 횟수를 밝힌 것은 LRA preset의 과제당 seed 1개와 PS-MNIST 단일 시간척도 대조의 3 seed다(원문 943–946, 1173행). SHD 주 결과의 반복 횟수는 미확인이다.
- **우리**
  - 주요 분류 비교에 5 seed와 사전 등록 규칙을 썼다.
  - 재학습 대조로 기억 없음, 순서 섞기, token별 반복, Neocortex 제거, 위치표, late fusion, Spikformer(DE)를 둔다.
  - 주요 실험은 판정기를 실행한 뒤 내 독립 재계산과 Codex 감사를 거쳤다. 원자료 접근과 재계산 범위는 실험마다 달랐다(log 2026-12-24 03:48).
- **우리 쪽 한계**
  - MIT-BIH 저장 protocol은 별도 validation 없이(VAL=0) 마지막 epoch weight를 쓰고, 학습 중 test 곡선을 기록한다(log 2026-12-24 03:48).
  - SHD는 화자 1명으로 checkpoint를 고르고, 등록 전 구현 점검(1-epoch smoke)에서 test 수치를 열람했다(log 2026-12-23 07:23).
  - ETT의 recipe와 checkpoint 규칙은 test 결과를 본 뒤 골랐다(3.8절).
- **근거의 강도**: seed 수와 등록 절차는 사실이다. 평가가 모든 면에서 엄격하다고 쓸 수는 없다. 사용자 결정(2026-12-24)으로 평가 절차 자체는 contribution으로 쓰지 않는다.

### 3.10 neuron 세부
- **차이**
  - feature당 branch 수는 우리 4개, SpikeWeave LRA 설정 16개다.
  - decay와 입력 gain은 우리가 고정, SpikeWeave가 학습이다.
  - SpikeWeave에는 현재 입력을 soma에 바로 더하는 항(ω)이 있다(원문 291–293행).
  - τ의 뜻이 다르다. SpikeWeave의 τ는 decay ρ에서 계산한 유효 시간 상수 τ = −1 / log ρ다(원문 297–300행). 우리 τ는 갱신식 (1 − 1/τ)의 분모다(N63).
- **의미**: feature당 dendrite branch 수는 4개 대 16개다. 전체 state 크기와 memory 사용량은 비교하지 않았다.
- **근거의 강도**: 설계 사실뿐이다. 같은 조건에서 잰 비교는 없다.

### 3.11 구별점 정리

| 구별점 | 근거 | 강도 | 우리에게 |
|---|---|---|---|
| 경로 두 개, query에서만 만남 | 설계 사실, N64, N72 | 접근 진단 | 분석에 유리. 정확도 이득은 미확인 |
| 경로별 시간 사용 | N57 (R 대조) | 기억 경로 쪽 하나 | 반복 쪽 근거 없음 |
| 기억을 query에만 | N71 (MIT-BIH) | 비용만, 과제 1개, 원인 미분리 | qa32로 SHD 확인 예정 |
| 연속값 membrane, projection 없음 | N50, N71, N76 | 섞임 | SHD에서는 반대 |
| 명시적 위치 인코딩 · mask 없이 순서 민감 | N75, BP | SHD 순서 대조 shown | 위치 정보 효과는 미판정 |
| 위치 통제 대조 | N57, N58 | 사실 | contribution 아님 |
| 시계열 과제 | N01, N02, N19, N26, N68 | 초안 등급 예측 A, 분류 C, 이상 탐지 D | 예측에 한해 적용 범위로 유효. 사후 선택 한계 |
| 평가 설계 | 원문 943–946, 963–965행; log | 사실, 우리 쪽 한계도 있음 | contribution 아님 |

---

## 4. 시사점
이 절의 처리 방향은 모두 제안이며 사용자 결정을 기다린다. 확정된 것은 C7 제외뿐이다.

### 4.1 contribution을 세우는 방향 (제안)
1. **시간 정렬(C-a)**: SpikeWeave와 Lv et al.(2024)을 인용하고 method로 두는 방안이다. "경로별 시간 사용"은 구조상 차이로 남길 수 있다. 다만 이를 독립 기여로 쓰려면 Hippocampus 반복의 필요성을 보이는 실험이 필요하다.
2. **다중 시간척도(C-b)**: method 절로 옮기는 방안이다. SpikeWeave에서도 긴 단일 τ와 차이가 작았고, 우리도 근거가 없다.
3. **기억 → attention 연결 방식(C-c)**: 주 차별점 후보다. 정확도가 아니라 구조와 비용을 중심으로 쓰는 방안이다. 이때 다음을 함께 적어야 한다.
   - 비용 차이의 원인(query만 쓰는 구조 대 projection · neuron 제거)은 분리되지 않았다.
   - SHD의 반대 결과 두 가지(Q2 > Q1, L > F)가 있다.
4. **순서 표현**: BP가 검토한 문장은 "F는 순차적 Neocortex state에서 query를 생성하므로 명시적 positional encoding이나 causal attention mask 없이도 token permutation에 민감한 표현을 구성할 수 있다"이다(BP 출력 885행). 위치 정보 대비 이점은 아직 없다.

### 4.2 SpikeWeave 저자 답변의 주제는 우리도 받을 질문이다
SpikeWeave 저자 공개 답변(OpenReview, 2026-11-14 ~ 11-19)의 제목에는 다음 주제가 나온다. 심사자 원문은 보지 못했다.
- 같은 조건에서의 실행 시간, 처리량, peak memory
- energy 측정 방식
- 기억 recurrence의 구현
- 더 단순한 시간 기억 대안과의 통제 비교
- 국소 attention과 장거리 기억의 효과 분리
- LIF, TC-LIF, TS-LIF와의 비교

저자는 답변에서 대조 실험도 더 냈다. PS-MNIST에서 단일 시간척도 대조, chunk 안 attention(diagonal SSA)을 뺀 대조, matched 연속값(ANN hybrid) 대조다. chunk 안 attention을 빼면 정확도가 떨어지고, ANN hybrid가 더 높았다고 보고했다(공개 답변, 우리가 수치를 확인하지 않음).

우리 원고도 같은 주제의 질문을 받을 가능성이 높다. 지금 우리에게 없는 것은 넷이다.
- 같은 조건에서 모델별 실행 시간 · memory 비교
- 더 단순한 neuron(TC-LIF, TS-LIF)과의 비교
- 단일 시간척도 대조
- 같은 구조의 연속값(ANN) 대조

### 4.3 주장의 범위를 짧은 창과 시계열로 한정한다
- SpikeWeave는 수천 step을 다루고, 긴 과거에 의존한다는 개입 증거도 있다.
- 우리 attention은 창 전체를 보므로 비용이 token 수의 제곱으로 는다. 창 밖 기억 효용 시험(E18)은 실패했다(N59). E18의 고정 weight 모델에서는 경계 기억을 제거한 뒤 MSE가 감소했고, 이 설정에서 앞부분 기억의 효용은 지지되지 않았다(N70).
- 그래서 "긴 sequence"나 "장거리 기억"을 주장하지 않는다. 짧은 시계열 창 안에서 과거 맥락을 attention에 넣는 방식으로 범위를 정한다.

### 4.4 차별점을 확인할 실험의 상태

| 실험 | 확인하는 것 | 상태 |
|---|---|---|
| qa32: key를 membrane에서 만들기 (SHD, 연속값 key와 spike key 두 조건 × 5 seed) | 기억을 query와 key 둘 다에 넣는 연결과 F의 정확도 · 비용 차이 | 사전 등록 준비 중, 학습 전 |
| Hippocampus 반복 T_h = 1 / 2 (SHD + MIT-BIH, 40 run) | 경로별 시간 사용에서 반복 쪽이 필요한지 | 제안, 등록 안 함 |
| SHD에서 위치를 아는 Spikformer(DE) (10 run) | SHD의 F − D 차이에 순서 정보가 얼마나 관여하는지 | 제안, 등록 안 함 |
| causal mask 2 × 2 (D와 F, mask 유무) | mask 유무에 따른 성능 차이. 정보가 같은지와 streaming 비용은 이 실험만으로 확인할 수 없다 | BP 제안, 등록 안 함 |
| SHD 단일 τ 대 pop LIF | 다중 시간척도가 더 긴 sequence에서 필요한지 | 제안, 등록 안 함 |

### 4.5 구현과 측정에서 배울 점
- SpikeWeave는 dendrite recurrence를 causal FFT convolution으로 병렬 계산하고, LIF는 fused Triton kernel로 위치를 따라 scan한다(원문 1210–1214행).
- H100 MIG에서 B = 4 학습 step은 SpikeWeave 272 ms, SDT 99 ms였다. B = 1 추론에서 LIF scan이 GPU kernel 시간의 80.4 %였다(원문 482–485행).
- Python loop와 fused kernel 비교(303.9 ms 대 2.95 ms 추론)는 별도 RTX 5090에서 LIF 하나만 잰 값이다(원문 Table 13, 1283–1292행).
- 우리 pop LIF 기본 구현은 과거 증분을 다시 더하는 방식이라 token 수의 제곱으로 계산량이 는다(log 2026-12-15 01:41의 정정). SHD 실험에서는 선형 recurrence 판을 썼다(N75, `--neo_linrec 1`).
- energy 추정과 함께 GPU 시간과 peak memory를 같은 절차로 재야 한다. 4.2절의 질문에 답하려면 필요하다.

---

## 5. 참고할 만한 내용

### 5.1 실험 방식
- **고정 weight 개입 두 가지를 짝으로 쓴다** (원문 5.2절, 부록 C.1).
  - 경계 reset: chunk 경계마다 모든 층의 dendrite state를 0으로 만든다. soma와 다른 LIF state, attention 연결, pooling은 그대로 둔다(원문 452–454, 971, 992–993행).
  - branch 억제: 학습된 τ 순서로 branch를 나눠 빠른 1/4, 느린 1/4의 readout을 0으로 만든다. 같은 비율의 무작위 억제를 대조로 둔다. ListOps는 무작위 mask 1개, Text는 20개를 썼다(원문 995–1000행).
- **paired bootstrap 신뢰구간**: 같은 예제의 개입 전후 예측을 짝지어 재표본한다. ListOps Table 7은 2,000회, 빠름 · 느림 · 무작위의 직접 비교는 100,000회, Text는 10,000회를 썼다. seed를 명시한 것은 Text(20261114)다(원문 1006–1010행).
- **정확도 외 지표를 같이 낸다.** 아래는 ListOps 참조 모델의 값이다.
  - cross-entropy(원문 Table 9)
  - 경계 reset 뒤 맞던 예측이 틀린 수 122개, 그 반대 16개(원문 1075행)
  - soma 발화율: 개입 전 4.53–13.78 %, 경계 reset 후 4.23–12.98 %(원문 1079행)
  - 억제로 없어진 branch gain의 비율: 빠름 · 느림 · 무작위 10.34 · 35.44 · 26.07 %(원문 1101–1102행)
- **입력 길이별로 나눠 본다**: 경계 reset 효과를 길이 구간별로 보고하고, chunk가 하나뿐인 구간은 예측이 그대로임을 함께 보인다(원문 Table 8, Figure 4).
- **학습 전후 시간척도 분포를 보고한다**: ListOps 참조 모델의 branch 7,680개에서 학습된 τ의 중앙값은 48.51 위치다. 초기 log τ와 학습된 log τ의 상관은 0.945, 79.10 %가 초기값의 2배 안에 있다(원문 1108–1114행, Figure 5).
- **재학습 대조로 필요성을 따로 잰다**: 단일 시간척도 대조를 고정 / 학습 × 초기 τ 3개로 만들고, seed별 짝 차이의 평균과 표준편차를 낸다(원문 C.4절, Table 10).
- **"학습된 모델이 무엇에 의존하는가"와 "그 구조가 다시 학습해도 필요한가"를 구분한다**: 원문 C.4절 첫 문단(원문 1151–1153행)이 이 구분을 명시한다.

### 5.2 데이터셋과 protocol
- **과제와 설정** (원문 Table 5, 864–876행). 최대 길이는 설정상 입력 상한이다. Retrieval 길이는 문서별 길이이고, 두 문서의 state는 공유하지 않는다(원문 864–868, 884–886행).

| 과제 | 최대 길이 | class | D | chunk 길이 | 정규화 |
|---|---|---|---|---|---|
| S/PS-MNIST | 784 | 10 | 128 | 49 | Post-LN |
| SHD | 100 | 20 | 128 | 10 | Post-LN |
| ListOps | 2,048 | 10 | 128 | 128 | Post-LN |
| Text | 4,096 | 2 | 256 | 512 | Pre-LN |
| Retrieval | 4,000 | 2 | 256 | 512 | Pre-LN |
| Image | 1,024 | 10 | 512 | 128 | Post-BN |
| Pathfinder | 1,024 | 2 | 256 | 128 | Pre-LN |

- **학습 설정** (LRA preset, 원문 931–946행): AdamW, 최대 learning rate 3 × 10⁻³, warm-up 3,000 update, 최대 90,000 update, early stopping, label smoothing 0.05, gradient clipping 1.0, FP32, GPU 4개, seed 131071 하나.
- **PS-MNIST**: 고정된 pixel 순열 하나를 쓴다. 단일 τ 대조는 학습 자료에서 validation 6,000개를 떼고, test 10,000개를 한 번 평가했다(원문 1170–1173행).
- **SHD의 시간 표현은 밝히지 않았다** (원문 862–863행). 우리 SHD protocol과 직접 비교할 수 없는 이유다.
- **분류 head**: 유효 위치의 평균을 낸 뒤 hidden layer 하나와 GELU를 둔다(원문 905–910행).
- **초기화**: dendrite τ는 2–1024 log 격자, soma τ는 2에서 시작하고, 문턱도 학습한다(원문 912–917행).

### 5.3 효율 측정
- **energy 추정의 범위** (원문 5.4절, Table 4)
  - SpikeWeave는 token당 MAC · AC 수를 세고 45 nm 계수를 곱한다. spike projection과 attention뿐 아니라 dendrite 적분과 readout, 정규화, membrane 갱신, FFN 출력 projection까지 센다(원문 507–510행).
  - 2층 모델(D 64)은 token당 0.066 µJ, 6층 모델(D 256)은 1.366 µJ이고, 6층 모델에서는 MAC이 energy의 50.2 %였다(원문 517–522행).
  - 우리 판정 energy(syops)는 attention의 두 행렬곱(QKᵀ, AV)을 빼고 센다. LIF 입력 원소 수는 AC로 더하지만, 따로 모델링한 neuron dynamics 비용은 들어 있지 않다(log 2026-12-23 03:37).
  - 계수는 같아도 세는 범위가 달라 두 논문의 µJ 값을 나란히 비교할 수 없다.
- **실행 시간과 memory** (원문 5.3절, 부록 D)
  - H100 MIG 3g.40gb에서 길이 4,000으로 잰다.
  - warm-up 5회 뒤 20회를 재서 중앙값을 낸다. host 시계와 `torch.cuda.synchronize()`를 쓴다.
  - peak memory는 `torch.cuda.max_memory_allocated()`로 재고, warm-up 뒤 통계를 초기화한다(원문 1233–1241행).
  - TF32 설정과 software version까지 적는다(원문 1215–1221행).
- **불리한 결과도 그대로 보고한다**: SpikeWeave는 학습 step이 SDT보다 느리다고 썼고, LIF scan이 kernel 시간의 대부분이라는 profiling도 냈다(원문 482–485행).

### 5.4 주장의 형태
- **선행 연구에서 가져온 것을 명시한다**: "SpikeWeave adopts this EMA formulation and chunkwise organization"(원문 148행). 저자 공개 답변에는 EMA와 chunk 분할이 "not a contribution of this work"라고 적혀 있다. 우리도 C-a, C-b에 같은 방식을 쓸 수 있다.
- **contribution을 세 줄로 나눈다**: 구조(O(N) 갱신), 기억과 attention의 연결, 평가 결과(원문 102–110행).
- **한계를 구체적으로 쓴다**: chunk 밖 직접 접근 불가, 별도 호출 사이 state 비보존, chunk만으로는 학습 memory가 일정하지 않음(원문 534–538행).
- **대조 결과를 정직하게 쓴다**: 단일 시간척도 대조가 경쟁력 있다는 결과를 그대로 적었다(원문 1184–1189행).
- **개입 결과의 범위를 한정한다**: "Our interventions provide initial evidence for the role of dendritic states in temporal memory"(원문 538–539행).

### 5.5 쓸 만한 문장 (그대로 쓰지 않고, 표현을 바꾸고 인용한다)
- 반복 입력의 문제: "Neuronal dynamics are thus spent on re-encoding a static input rather than on modeling temporal structure."(원문 015–016행)
- 두 시간 조직의 비교: "For a sequence of length N and a fixed network size, these organizations require O(TN) and O(N) neuronal updates, respectively."(원문 071–073행)
- 문제 제기: "How to retain multiscale context while generating query and key spikes for SSA remains an open question."(원문 083–084행)
- chunk 밖 정보의 경로: "earlier chunks can influence the current output through these states, although their keys and values are not directly accessed by the current attention block."(원문 354–356행)
- 평가의 구성: "We organize the evaluation around predictive accuracy and the use of temporal memory."(원문 363행)
- 우리 쪽에서 BP가 검토한 문장: "At inference, each query is conditioned on the observed prefix and retrieves information from the entire input window."(BP B5)

### 5.6 표와 그림의 구성
- **Figure 1**: 반복 입력과 sequence 시간 진행을 나란히 그리고, 갱신 횟수(O(TN) 대 O(N))를 그림 설명에 적는다. 우리 그림은 "기억 경로는 sequence 시간, attention 경로는 반복"을 같은 틀로 그릴 수 있다.
- **Table 1의 열**: neuron 종류, 구조, parameter 수, Parallel, SD, T × N을 둔다(원문 382행). SpikeWeave의 Parallel 표시(∗)는 DEMA와 chunk 안 SSA만 병렬이고 LIF는 순차 kernel이라는 뜻이다(원문 378–380행). SD 열의 정확한 뜻은 추출본에서 확인하지 못했다. T × N 열은 시간 사용을 한눈에 보여 준다. 우리 모델은 두 경로의 값을 따로 적어야 한다.
- **Table 7**: 개입 조건마다 정확도, 차이, 짝 신뢰구간을 한 표에 둔다.
- **Table 10**: 재학습 대조마다 초기 τ, 최종 τ, 정확도 ± 표준편차, 짝 차이 ± 표준편차를 둔다.
- **Figure 4, 5**: 길이별 효과와 시간척도 분포를 그림으로 보인다.

---

## 6. 한계와 미확인 사항
- **논문 상태**: PDF 머리말은 심사 중이다. 채택 여부는 사용자 전언이고 우리가 확인하지 못했다. 원문에 공개 code 주소는 없다.
- **SpikeWeave 재현 없음**: 우리는 SpikeWeave를 구현해 같은 데이터로 돌리지 않았다. 우리 QKs와 qa32는 SpikeWeave를 본뜬 대조이고 재현이 아니다. 두 논문의 숫자를 나란히 둔 곳은 참고용이다.
- **심사 기록**: OpenReview에서 저자 답변만 확인했다. 심사자 원문은 보지 못했다.
- **원문 추출**: 행 대조는 PDF 텍스트 추출본으로 했다. 추출 과정에서 일부 수식, 표 칸, 그림 내부 표시가 빠졌다.
- **protocol 차이**: SHD 시간 표현, 분할, checkpoint 선택이 다르거나 밝혀지지 않았다. SHD 설정의 branch 수와 주 결과의 반복 횟수도 미확인이다.
- **우리 근거의 범위**
  - 대부분 MIT-BIH(11 token)와 SHD(100 bin)의 결과다.
  - seed 차이는 고정된 test set 위의 학습 잡음이다.
  - energy는 모두 추정이다.
  - 비용 이점(N71)은 과제 하나이고 원인이 분리되지 않았다.
- **BP 논의**: 2.9절, 3.5절, 3.7절의 BP 내용은 code와 문헌을 읽은 논의다. 실험 결과가 아니다.
- **문헌**: "시계열 spiking attention 중 처음" 같은 최초성 주장은 확인하지 않았다.

---

## 부록. 출처 목록
- **SpikeWeave 원문**
  - PDF: `NSMT/papers/41322_SpikeWeave_Spiking_Self_ (1).pdf` (sha256 `ef4d5d898bfacb5a4731c052a555b294bb76471204ec912e2d2c5676226b5a0f`, 24쪽)
  - 행 대조에 쓴 텍스트 추출본: Codex 감사 폴더 `BR/in/spikeweave.txt`
- **SpikeWeave 공개 기록**: `NSMT/research_notes/SpikeWeave 공개 기록 확인/spikeweave_public_record.md` (2026-12-17)
- **Codex 감사 · 논의** (모두 `/home/yschoi/codex_audit_qa16_20261215/` 아래)
  - AX: SpikeWeave 정독, 2026-12-22
  - AW: novelty, 2026-12-22
  - BP: causal attention과 membrane query, 2026-12-24
  - BR: 이 보고서 검토, 2026-12-24
- **우리 근거**
  - `NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md` v0.3.58: §0 판정 용어, §1, §1A.2–1A.4, §3 claim register, C6 절, §6 N01, N02, N05, N11, N12, N19, N26, N44, N48, N49, N50, N57, N58, N59, N63, N64, N66, N68, N70, N71, N72, N73, N75, N76
  - `NSMT/nsmt_flif_v1/classification/results/flif-v1-qa31/baseline_table_qa31.md`
- **실험 기록**: `docs/MODI_PROJECT_LOG.md`
  - 2026-12-04 23:23 (ETT 입력 길이 96 / 336 / 720, token 24 / 84 / 180)
  - 2026-12-11 19:12 (Codex 재집계의 비용 비, energy 식과 실행 code의 차이)
  - 2026-12-15 01:41 (pop LIF 구현의 제곱 계산량 정정)
  - 2026-12-15 22:35 (qa16 결과, MIT-BIH F / Spikformer(DE) energy 1.047배)
  - 2026-12-16 03:45 (E18 결과, run 시간 기록)
  - 2026-12-22 07:24 (GPU peak 기록)
  - 2026-12-22 15:48 (checkpoint 규칙 (a) 사후 선택)
  - 2026-12-23 01:36 (C-a 선행 연구 Lv et al. 2024)
  - 2026-12-23 03:37 (qa29 결과, syops 집계 범위)
  - 2026-12-23 07:23 (qa30 결과, SHD)
  - 2026-12-23 18:42 (C-b 격하 제안, Codex BM)
  - 2026-12-24 03:48 (qa31 결과, contribution 재검토 논의, MIT-BIH VAL=0 공개)
  - 2026-12-24 04:43 (다중 시간척도의 이유, 다섯 가지 질문, Codex BP 요약)
- **작업 note (Git 밖)**: SpikeWeave 대비 novelty note (2026-12-22)
