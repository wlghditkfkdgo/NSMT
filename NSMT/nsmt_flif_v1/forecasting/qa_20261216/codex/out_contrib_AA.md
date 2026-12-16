# AA 감사 — Contribution 정리 6차

## 1. 동의하지 않는 곳

**현재 가장 강한 novelty 후보는 neuronal state가 과거를 기억한다는 사실보다, 그 기억이 현재 patch에서 시작하는 attention의 query 자체를 형성한다는 점입니다.** 여기에 서로 다른 시간척도의 기억을 만드는 설계를 연결하는 것이 사용자께서 정한 Introduction의 흐름을 가장 잘 살립니다.

다만 감사 Y 이후에도 novelty의 범위를 한 번 더 좁혀야 하는 선행 연구가 있습니다. 특히 **Mega, ICLR 2023**입니다.

### 1.1 핵심 이견과 원문 검증 결과

| 우선순위 | 대상 | 감사 판정 |
|---|---|---|
| P1 | Y의 핵심 novelty | [Mega](https://arxiv.org/pdf/2209.10655#page=5)는 서로 다른 감쇠율의 exponential moving average를 결합하여 attention의 query와 key를 만듭니다. **여러 exponential trace로 history-conditioned query를 구성한다는 발상까지 선행 연구가 있습니다.** |
| P1 | “Reset 전 membrane이 spike보다 정보가 많다” | **N50과 맞지 않습니다.** 과거 token의 선형 복원에서는 membrane이 우세하지만 class probe에서는 spike가 우세합니다. 일반적인 정보량 우위로 확대하면 안 됩니다. |
| P1 | “시계열의 시간 정보를 학습했다” | 표현 수준에서 성립합니다. 다만 N34·N42에서 상당 부분은 학습 이전에 이미 존재합니다. *Intrinsic temporal representation*, *task-dependent refinement*, *predictive utility*를 구분해야 합니다. |
| P1 | “하나의 patch를 다양한 해상도로 학습한다” | 현재 구현에서 달라지는 것은 이전 patch들의 시간적 가중치입니다. 한 patch 내부의 sampling resolution이나 frequency resolution이 달라지지 않습니다. |
| P1 | “시계열용 spiking Transformer 대부분은 static T를 쓴다” | **확인 못 함.** [Spikformer](https://arxiv.org/pdf/2209.15425)는 주로 vision 연구이고 [SpikF](https://proceedings.mlr.press/v267/wu25m.html)는 attention-free Fourier model입니다. 두 논문으로 시계열용 spiking Transformer 전반의 비율을 주장할 수 없습니다. |
| P1 | Z의 CAP Sleep 1순위 | CAP에서 과거 간격이 필요할 가능성은 높습니다. 그러나 Z의 두 간격을 사용하는 파생 과제는 두 간격의 순서를 바꿔도 정답이 같습니다. 순서 기여를 직접 검증하기에 부족합니다. |
| P1 | “우리 contribution이 없으면 풀기 어려운 dataset” | 구조의 필요성을 dataset 자체가 보장할 수 없습니다. 같은 정보를 recurrent neural network, state-space model, position-aware attention도 표현할 수 있습니다. 탐색 대상은 **해당 계산이 필요한 과제이며, 그 계산을 우리 구조가 더 잘 수행하는지는 실험 결과**입니다. |
| P2 | Spikformer(DE)를 완전히 동일한 틀의 대조로 설명 | tokenization과 head는 맞췄습니다. 그러나 MIT-BIH의 저장 recipe에서는 Spikformer(DE)만 auxiliary loss 계수 0.1입니다. 직접적인 Neocortex 제거 대조 U와 구분해야 합니다. |
| P2 | bias를 켜면 gap이 사라지는 이유 | 위치 정보의 대체 가능성은 있지만, 원인이 식별되지는 않았습니다. relative position bias는 query를 거치지 않는 추가적인 value 혼합 경로도 만들어 냅니다. |
| P2 | P32에서 Spikformer도 동일한 효율을 얻음 | energy 감소율은 비슷합니다. 그러나 N60에서 등록된 **복합 효율 기준**은 F만 통과했습니다. D는 12쌍 중 7쌍만 허용 오차 안에 들어 기준 8쌍을 충족하지 못했습니다. |
| P2 | 발화율이 낮으므로 Neocortex가 사실상 꺼짐 | spike 활동은 매우 낮습니다. 연속값 membrane query가 여전히 작동할 수 있으므로 경로 전체가 비활성이라는 결론은 불가능합니다. |
| P2 | Z의 시간 간격 두 배에 따른 τ 절반 조정 | 물리적 감쇠 시간의 근사입니다. 현재 discrete Euler dynamics에는 정확한 변환식이 있습니다. 5절에 제시합니다. |
| P2 | patch 32, stride 8·1로 overlap 축소 | 사용자께서 지적하신 대로 반대입니다. 각각 overlap 75%, 96.875%입니다. |

### 1.2 지정된 commit에서 확인한 사실

감사 기준은 `9565bfd18`, 등록부 v0.3.30입니다. `docs/MODI_PROJECT_LOG.md`의 2026-12-16 14:43 항목과 이전 실험 기록, 등록부 N01–N60, 모델 구현을 대조했습니다. Git에 포함되지 않은 기존 NSMT 논문도 로컬 PDF에서 확인했습니다.

이하 약어는 다음 의미로 사용합니다.

| 표기 | 의미 |
|---|---|
| NSMT | Neuro-Inspired Spiking Memory Transformer |
| SNN | Spiking Neural Network |
| LIF | Leaky Integrate-and-Fire |
| BN | Batch Normalization |
| F | Full model, population LIF와 direct pre-reset membrane query를 사용하는 기준 모델 |
| M | Memoryless control, token마다 Neocortex state를 초기화하는 대조 |
| P | Position-only control, M의 현재 token 표현에 학습 절대 위치 벡터를 더하는 대조 |
| U | Neocortex-removed control, 입력 전류 \(u_0\)를 BN을 거쳐 query로 쓰는 대조 |
| D | Spikformer(DE), spikeDE의 LIF 구현을 사용하는 저장소 내부 Spikformer-style 대조 |
| L | Late additive fusion, Neocortex state를 attention 뒤 output projection neuron 입력에 더하는 대조 |
| LM | Memoryless late additive fusion |
| PE | Positional Encoding |
| ETT | Electricity Transformer Temperature |
| H96·H720 | Forecast horizon 96·720 |
| N·E 번호 | 논문 등록부의 수치 기록과 실험 번호 |

[spikeDE](https://github.com/PhysAGI/spikeDE)는 Ge 등의 fractional-order neuron 연구에 사용된 구현 도구입니다. 이 프로젝트의 DE 표기는 해당 구현을 가리킵니다.

**모델 설명의 큰 부분은 사용자 요약과 일치합니다.** 특히 다음을 확인했습니다.

- `classification/neurons.py:86–130, 525–543, 560–602`에서 non-resetting branch와 resetting soma, 과거 증분의 재합산을 확인했습니다.
- `classification/layers.py:238–361, 662–677`에서 실수값 query, binary key/value, query의 simulation step 공유, late fusion 위치를 확인했습니다.
- `classification/model.py:1096–1122, 1531–1550`에서 direct readout과 token 생성 방식을 확인했습니다.
- `classification/forecast_wrap.py:257–300`에서 observation window 정규화, channel-independent 처리, simulation step 평균과 flat linear head를 확인했습니다.
- 기존 NSMT 원고에는 이미 \(T=N\) 정렬과 dual pathway가 있습니다. 기존 원고에서는 hippocampus가 query를 만들고 Neocortex와 결합한 신호가 key/value였습니다.

따라서 개정판의 가장 중요한 변화는 **기억이 attention에서 담당하는 역할의 변화**입니다.

### 1.3 수치 해석에서 반드시 보존할 구분

| 근거 | 원문에서 확인한 결과 | 허용되는 해석 |
|---|---|---|
| N34 | ETT lag 2/3/4에서 학습 전 \(R^2=0.480/0.446/0.388\), 학습 후 \(0.549/0.497/0.429\) | intrinsic dynamics가 과거 표현을 제공하며 학습이 일부 lag의 복원력을 높임 |
| N42 | MIT-BIH에서 학습 전 \(0.717/0.700/0.683\), 학습 후 \(0.797/0.777/0.771\) | 위치별 probe에서도 학습에 따른 추가적인 복원력 확인 |
| N37·N43 | 과거 방향 제거 효과가 ETT에서는 등록 기준 미달, MIT-BIH에서는 \(k=32\)에서만 주 판정 통과 | 읽히는 과거와 실제 사용되는 과거 사이의 관계는 부분적으로만 확인 |
| N48 | MIT-BIH에서 과거 구간 변경이 뒤 query를 거쳐 logit에 영향을 줌. 해당 경로 개입으로 28,672건 중 77/70/57건의 예측 변경 | 모델 내부의 실제 계산 경로 확인. 효과가 모든 표본에서 크다는 의미는 없음 |
| N50 | 27개 비교 모두 연속값 readout의 과거 복원력이 spike보다 높음. 반대로 class probe는 9개 checkpoint 모두 spike 우세 | readout 종류에 따른 선형 해독 가능성의 차이 |
| N57 | bias off에서 F−U +0.537, F−D +0.555, F−반복 +0.549%p. F−M +0.281, F−순서 섞기 +0.434%p | 경로 전체와 반복 방식에는 조건부 이득. 기억과 순서 각각의 정확도 이득은 미확립 |
| N58 | F−L +0.044/−0.107%p, F−P −0.252/−0.270%p | direct coupling 우위 및 위치 대조 대비 우위 미확립 |
| N59 | ETTh2 H96에서 F−경계 reset의 MSE 상대 변화 +2.19%, F−P +2.01%, F−0 prefix +0.07% | 등록된 history utility 실패 |
| N60 | ETT F32/F8 energy 0.208배, D32/D8 0.201배 | tokenization과 head 축소가 함께 만든 절감 |

여기서 MSE는 Mean Squared Error입니다. 이후 MAE는 Mean Absolute Error를 뜻합니다.

CinC 2017의 +1.99, +2.40, +1.65%p도 각각 11-01과 11-03 원문에서 확인했습니다. 다만 사용자가 11-25에 main result에서 제외한 결정도 유지해야 합니다. 15개 fold-seed 쌍을 독립적인 15개 환자 집단으로 해석하면 안 됩니다.

---

# 2. 학계에 대한 기여

## 2a. SNN 학계의 열린 문제

먼저 중요한 구분이 있습니다. 이미 제안된 계산 원리와, 그 원리를 어느 위치에 배치해야 유용한지에 관한 연구 질문은 다릅니다.

아래 강도는 **현시점에서 우리 연구가 해당 문제에 더할 수 있는 기여의 강도**입니다. 분야 자체의 중요도나 기존 등록부의 실험 근거 등급과는 별개입니다.

| 열린 문제 | 근거 URL | 가장 가까운 선행 연구 URL | 우리가 더하는 것 | 지금 근거 N 번호 | 강도 |
|---|---|---|---|---|---|
| **① Neuronal time을 sequence processing과 spike simulation에 어떻게 배분할 것인가?** | [TIM](https://arxiv.org/abs/2401.11687)은 spiking self-attention의 시간 처리 활용 부족을 지적합니다. [Neuromorphic Sequential Arena, NSA §3.2](https://arxiv.org/pdf/2505.22035#page=6)는 평가한 Spike-driven Transformer의 temporal dependency 한계를 보고합니다. | [SeqSNN](https://arxiv.org/pdf/2402.01533#page=5), [TS-LIF](https://arxiv.org/html/2503.05108v1), [SpikeGPT](https://arxiv.org/abs/2302.13939), [SpikeLite](https://arxiv.org/html/2609.35097v1) | 시간순 patch 경로와 반복 attention 경로를 분리하고 모든 patch 위치의 neuronal state를 query로 연결 | N22, N34, N42, N48, N53, N57 | **중** |
| **② Spike로 이산화하기 전의 graded information을 어느 계산에 남겨야 하는가?** | [Information-Preserving Spiking](https://www.mdpi.com/2079-9292/15/8/1597)은 continuous forecasting에서 spike sparsity와 신호 손실을 문제로 제시합니다. [Guo et al., CVPR 2025](https://arxiv.org/abs/2503.00226)도 binary attention의 표현력 문제를 다룹니다. | [SEDformer §4.3.1](https://arxiv.org/pdf/2602.02230#page=5), [Spike-driven Transformer](https://arxiv.org/pdf/2307.01694#page=5), [TIM](https://arxiv.org/pdf/2401.11687#page=4) | 별도 recurrent pathway의 pre-reset soma potential을 직접 query에 사용하고, spike와 membrane의 과거 복원력 차이 및 예측 영향 경로를 제시 | N10, N33, N48, N50, N58 | **중, 가장 유망** |
| **③ 여러 neuronal timescale이 어떤 시간 구조에서 실제 이득을 주는가?** | [TS-LIF](https://arxiv.org/abs/2503.05108)는 conventional LIF의 장기·다중 시간척도 한계를 지적합니다. [Time-Variant Spiking Neuron](https://arxiv.org/abs/2610.23981)은 내부 상태가 풍부해져도 고정된 dynamics의 한계가 남는다고 지적합니다. | [DH-SNN](https://www.nature.com/articles/s41467-023-44614-z), [PMSN](https://arxiv.org/html/2408.14917v1), [TC-LIF](https://arxiv.org/abs/2308.13250), [HetSyn](https://arxiv.org/abs/2508.11644) | 같은 patch 전류를 여러 고정 decay로 통합하고, 이를 recurrent attention query의 시간 문맥으로 사용 | N11, N12, N44, N49 | **하** |
| **④ Stateful SNN과 명시적 위치 정보는 언제 서로의 역할을 보완하는가?** | [Central Pattern Generator Positional Encoding, CPG-PE](https://arxiv.org/pdf/2405.14362#page=7)는 recurrent SNN에서도 PE의 추가 이득을 보고합니다. [Toward Relative Positional Encoding](https://arxiv.org/abs/2501.16745)은 SNN의 상대 위치 표현 문제를 다룹니다. | [Gray-PE·Log-PE](https://arxiv.org/pdf/2501.16745#page=5), [CPG-PE](https://arxiv.org/abs/2405.14362) | 별도 위치 벡터 없이 발생하는 history-dependent state와 명시적 위치 신호의 관계를 실증적으로 분리 | N42, N45–47, N51, N56–58 | **중** |
| **⑤ 온라인으로 갱신 가능한 neuronal memory와 attention을 어떻게 결합할 것인가?** | [SpikeLite Appendix H](https://arxiv.org/html/2609.35097v1#A8)는 완전한 입력 창에 한정된 평가와 실제 하드웨어 측정의 부재를 명시합니다. [SNN ubiquitous computing survey](https://arxiv.org/html/2506.01737v1)는 실시간 센서 처리의 제약을 다룹니다. | [SpikySpace](https://arxiv.org/abs/2601.02411), [P-SpikeSSM](https://arxiv.org/abs/2406.02923), [LRF-Dyn](https://arxiv.org/html/2603.19290v1) | 고정 크기 recurrence로 표현 가능한 memory front end와 반복 attention의 결합 설계 | N57, N59, N60. 실제 streaming 근거 없음 | **하** |

### SNN 분야에 대한 판정

①은 열린 문제로 인정할 수 있습니다. 다만 질문을 더 구체화해야 합니다.

> **How should a spiking Transformer allocate neuronal dynamics between evolving temporal context and repeated spike-based computation?**

[SeqSNN](https://arxiv.org/pdf/2402.01533#page=5)은 데이터 시간 간격을 여러 neuronal step으로 세분하고 Spike-RNN에서 막전위를 유지합니다. [TS-LIF Appendix A.12](https://arxiv.org/html/2503.05108v1#A1.SS12) 역시 temporal alignment를 명시합니다. [SpikeGPT](https://arxiv.org/abs/2302.13939)는 언어 token의 진행을 SNN 시간축에 대응시킵니다.

더 가까운 [SpikeLite](https://arxiv.org/html/2609.35097v1)는 원 관측 시간축에서 여러 학습 가능한 decay를 적용한 뒤, 변수별 표현으로 압축하여 simulation step에 반복합니다.

따라서 **시간축 분리 자체의 최초성은 방어하기 어렵습니다.**

우리에게 남는 질문은 이렇습니다.

> **Can a recurrent spiking pathway preserve a distinct history-dependent query for every patch while a separate spiking pathway processes the observation window?**

현 근거로 답할 수 있는 문제는 여기까지입니다. 이 질문을 중심으로 ①·②·④를 연결하는 것이 가장 좋습니다.

---

## 2b. 시계열 학계의 열린 문제

| 열린 문제 | 근거 URL | 가장 가까운 선행 연구 URL | 우리가 더하는 것 | 지금 근거 N 번호 | 강도 |
|---|---|---|---|---|---|
| **① 긴 입력에서 어떤 과거가 표현되고 실제 예측에 사용되는가?** | [Memory in Deep Time-Series Models §§10–11](https://arxiv.org/pdf/2609.06006#page=43)는 task accuracy만으로 memory retention과 access를 구별하기 어렵다고 지적합니다. [Why Do Time Series Models Need Long Context Windows?](https://arxiv.org/abs/2606.01999)는 긴 입력의 이득이 생성 과정 식별에서 올 수도 있음을 보입니다. | [Temporal Fusion Transformer, TFT](https://arxiv.org/pdf/1912.09363), [S4](https://arxiv.org/abs/2111.00396), [Mamba](https://arxiv.org/abs/2312.00752) | 하나의 모델에서 학습 전후의 과거 복원력, 이후 query를 통과하는 영향, 재학습 대조의 성능을 구별한 실증적 발견 | N19–22, N34, N37, N42–43, N48, N59 | **중, 가장 유망** |
| **② 현재 관측과 과거 문맥이 attention의 정보 접근을 어떻게 결정하는가?** | [Tokenization and Architecture Jointly Allocate Component Roles](https://arxiv.org/pdf/2611.31730#page=21)는 inter-token routing의 구체적 기전 분석을 후속 문제로 남깁니다. [Memory survey](https://arxiv.org/pdf/2609.06006#page=43)도 저장과 접근을 구분합니다. | [Mega](https://arxiv.org/pdf/2209.10655#page=6), [DA-RNN](https://arxiv.org/pdf/1704.02971#page=2), [TFT](https://arxiv.org/pdf/1912.09363), [Temporal Query Network](https://arxiv.org/abs/2505.12917) | token별 neuronal history가 직접 query를 형성하고 별도 spike key/value와 상호작용하는 구체적인 계산 구조 | N45, N48, N50, N58 | **중** |
| **③ 명시적 위치와 내용에 의존하는 기억은 언제 각각 도움이 되는가?** | [TFT §6.6](https://arxiv.org/pdf/1912.09363#page=17)은 recurrent local processing의 영향이 dataset에 따라 달라지며 Electricity의 일부 지표에서는 제거가 유리하다고 보고합니다. | [TFT](https://arxiv.org/abs/1912.09363), [MTST](https://proceedings.mlr.press/v238/zhang24l.html), [Mega](https://arxiv.org/abs/2209.10655) | 위치 신호가 없는 설정에서 발생하는 표현과, 위치 신호를 추가했을 때 달라지는 성능 기여를 같은 모델 계열에서 관찰 | N45–47, N51, N56–58 | **중** |
| **④ 관측의 해상도와 기억의 시간척도를 어떻게 선택해야 하는가?** | [Patch Attention Wisely](https://arxiv.org/abs/2611.08160)는 patch length 선택이 여전히 상당 부분 경험적이라고 지적합니다. [Tokenization and Architecture](https://arxiv.org/pdf/2611.31730#page=21)는 patch overlap만으로도 일부 과거 관련 정보가 복원될 수 있음을 보입니다. | [Pathformer](https://arxiv.org/abs/2402.05956), [MTST](https://proceedings.mlr.press/v238/zhang24l.html), [Mega](https://arxiv.org/pdf/2209.10655#page=5) | 하나의 patch grid에서 neuronal decay에 의해 서로 다른 시간 범위의 이력을 구성 | N44, N49, N54–56, N60 | **하–중** |
| **⑤ 제한된 edge 환경에서 temporal state와 연속 신호의 정밀도를 어떻게 유지하는가?** | [SNN survey](https://arxiv.org/html/2506.01737v1), [SpikySpace](https://arxiv.org/abs/2601.02411)는 실시간 센서 처리의 계산·전력 제약을 다룹니다. | [NanoHydra](https://arxiv.org/abs/2510.20038)는 microcontroller 실측을, [SpikF](https://proceedings.mlr.press/v267/wu25m.html)는 효율적인 forecasting을 보고합니다. | real-valued query와 binary key/value를 결합하고 제한된 조건에서 추정 synaptic cost를 보고 | N01, N19, N57, N58, N60 | **하–중** |

### 가장 중요한 선행 연구 보완 — Mega

감사 Y의 novelty 지도에 반드시 추가해야 합니다.

[**Mega: Moving Average Equipped Gated Attention**](https://arxiv.org/pdf/2209.10655#page=5)의 §3.1–3.2, Eq. 5–10은 다음 구조입니다.

\[
X'=\operatorname{EMA}(X)
\]

\[
Z=\operatorname{SiLU}(X'W_z+b_z)
\]

\[
Q=\kappa_q\odot Z+\mu_q,\qquad
K=\kappa_k\odot Z+\mu_k
\]

\[
V=\operatorname{SiLU}(XW_v+b_v)
\]

EMA는 Exponential Moving Average입니다. 이 논문은 다차원 exponential state를 이용하여 문맥이 포함된 표현을 구성하고 그 표현에서 query와 key를 생성합니다.

| 비교 지점 | Mega | NSMT |
|---|---|---|
| History dynamics | Multi-dimensional damped EMA | Fixed-decay population LIF + resetting soma |
| State update | 연속값 recurrence | 연속값 branch와 threshold·reset dynamics |
| Query | EMA 출력의 학습 projection과 변환 | 마지막 soma의 pre-reset membrane, BN만 적용 |
| Key | EMA로 만든 문맥 표현 | 별도 hippocampus의 spike |
| Value | 원 입력의 변환 | 별도 hippocampus의 spike |
| 시간축 | Sequence recurrence | Patch recurrence와 별도 simulation step |
| 차별화의 중심 | EMA-equipped gated attention | Graded neuronal query와 spike-based key/value의 결합 |

이 선행 연구 때문에 다음 문장은 위험합니다.

> We introduce a new attention mechanism that uses multiple exponentially decaying memories to construct history-aware queries.

대신 다음처럼 범위를 설정할 수 있습니다.

> We construct each attention query directly from the pre-reset membrane of a recurrent spiking pathway, while a separate pathway supplies spike-based keys and values.

### 리뷰어가 제기할 SSM·RNN 비교

SSM은 State-Space Model, RNN은 Recurrent Neural Network입니다.

| 선행 연구 | 이미 해결한 부분 | NSMT와의 구체적 차이 |
|---|---|---|
| [S4](https://arxiv.org/abs/2111.00396) | 구조화된 선형 상태 전이로 긴 이력을 표현 | NSMT의 branch는 훨씬 제한된 diagonal recurrence이고, 이후 resetting soma를 거침 |
| [LRU](https://arxiv.org/abs/2303.06349) | Linear Recurrent Unit의 diagonal state와 학습 가능한 시간 동역학 | NSMT는 고정된 실수 decay와 학습된 혼합을 사용 |
| [Mamba](https://arxiv.org/abs/2312.00752) | 입력에 따른 selective state dynamics | NSMT의 branch decay와 학습 완료 후 혼합 계수는 입력에 따라 바뀌지 않음 |
| [Linear Transformer](https://proceedings.mlr.press/v119/katharopoulos20a.html) | 누적된 key-value 상태를 query로 읽는 recurrence | NSMT는 별도 recurrent state가 query를 생성하고 관측 창의 key/value를 읽음 |
| [RWKV](https://arxiv.org/abs/2305.13048) | Receptance Weighted Key Value의 recurrent aggregation | NSMT는 recurrent query와 반복 spiking attention을 분리 |
| [xLSTM](https://arxiv.org/abs/2405.04517) | Extended Long Short-Term Memory의 matrix memory와 query 기반 접근 | NSMT는 recurrent neuronal state를 query로 사용하고 memory matrix를 별도로 학습하지 않음 |
| [DA-RNN](https://arxiv.org/pdf/1704.02971#page=2) | 이전 decoder state에 조건화된 temporal attention | NSMT는 모든 chronological patch의 pre-reset soma state에서 query를 직접 구성 |
| [TFT](https://arxiv.org/pdf/1912.09363) | LSTM으로 위치 부호를 대신하고 문맥 표현을 attention에 전달 | NSMT는 recurrent history를 query 쪽에 직접 배치하고 spike key/value 경로를 유지 |
| [Mega](https://arxiv.org/pdf/2209.10655#page=6) | 여러 감쇠 기억에 조건화된 query와 key | NSMT는 단일 resetting soma의 graded output을 query로 사용 |

**리뷰어에게 줄 정직한 답은 다음과 같습니다.**

> The linear branches can be interpreted as a restricted diagonal state-space model. Our contribution lies in how their outputs drive a resetting spiking soma and how its pre-reset state interfaces with a separate spike-based attention pathway.

이 문장은 SSM과의 수학적 친족 관계를 인정하면서 연구의 구체적인 차이를 남깁니다.

한 가지 중요한 제한이 더 있습니다. 현재 우리 실험에는 **동일한 네 decay를 유지하고 spiking soma의 역할만 제거한 analog EMA-query 대조**가 없습니다. 따라서 spiking dynamics 자체가 일반적인 recurrent context보다 우수하다는 질문에는 아직 답이 없습니다.

---

## 2c. Community-level contribution 판정

제가 선택하는 중심은 SNN의 ①·②, 시계열의 ①·②입니다. C-b는 이 두 문제를 연결하는 설계 요소로 두되, 기능적 필요성은 별도로 검증해야 합니다.

### SNN community

> **We show how the evolving membrane state of a spiking sequence encoder can directly supply history-dependent queries to a separate spiking attention pathway, preserving graded temporal information at the interface between the two.**

### Time-series community

> **We show that earlier observations can remain linearly recoverable from later patch representations and influence predictions through subsequent attention queries, even when retraining controls do not establish a corresponding accuracy advantage.**

### 두 학계를 연결하는 thesis

> **A patch can ask a different question of the same observation window depending on the neuronal history that precedes it.**

여기서 *ask a different question*은 Introduction이나 그림 제목에는 매력적입니다. Abstract와 정식 contribution에서는 아래의 더 정확한 기술 문장을 권합니다.

> **The same patch can generate different attention queries at the same sequence position because preceding observations alter the membrane state from which the query is formed.**

이것이 지금 자료에서 **매력도와 방어 가능성의 균형이 가장 좋은 주장**입니다.

---

# 3. Introduction 흐름에 맞춘 thesis와 contribution 3개

## 3.0 권장 T0와 contribution 원문

### Thesis — T0 v2 권고안

> **In time series, the meaning of a local observation can depend on the history that precedes it. NSMT turns this dependence into an explicit computation by advancing neuronal states with successive patches, integrating their history over multiple decay timescales, and using the resulting pre-reset membrane potentials to form the queries of spiking attention.**

Introduction의 마지막에 다음 실증 문장을 붙일 수 있습니다.

> **We find that earlier patches are recoverable from later neuronal states even before task training, and that perturbing earlier inputs in trained models can alter predictions through subsequent membrane queries.**

### Contribution 3개 — 현재 제출 가능한 표현

**C-a. Token-wise neuronal state update**

> We assign distinct roles to neuronal time in a dual-path spiking Transformer. A recurrent pathway advances once per chronological patch, retaining linearly decodable information about preceding patches, while a separate pathway performs repeated spike-based attention over the observation window.

**C-b. Multi-timescale population LIF**

> At a fixed patch resolution, we integrate each patch into multiple non-resetting neuronal traces with distinct decay constants and learn their mixture to drive a single resetting soma, providing each patch representation with multiple temporal contexts.

**C-c. Membrane-guided spiking attention**

> We use the batch-normalized pre-reset soma potential directly as the attention query for spike-based keys and values, without a separate query projection or query neuron. Interventions demonstrate that earlier inputs can influence predictions through the membrane queries of subsequent patches.

세 문장은 제시된 Introduction의 순서를 그대로 따릅니다.

다만 현재 세 contribution의 무게는 동일하지 않습니다.

| Contribution | 구조적 차별성 | 작동 근거 | 정확도상 필요성 | 논문 내 역할 |
|---|---|---|---|---|
| C-a | 중하 | 강함 | 조건부 | 핵심 원리 |
| C-b | 중하 | 수학적으로 명확 | 미확립 | 핵심 설계, 가장 중요한 검증 대상 |
| C-c | 중 | 강함 | 미확립 | **가장 전면에 내세울 구체적 novelty** |
| C-a → C-b → C-c 전체 연결 | 중상 후보 | 중상 | 미확립 | 논문 전체의 중심 기여 |

구성 요소 세 개가 각각 독립적인 최초 발명이라는 형태로 소개하면 선행 연구 공격을 견디기 어렵습니다. 각 단계가 하나의 구체적인 계산을 완성한다는 형태가 더 설득력 있습니다.

---

## 3.1 C-a — Token-wise neuronal state update

### ① Novelty delta

| 가장 가까운 연구 | 선행 연구와의 차이 |
|---|---|
| [SeqSNN, ICML 2024](https://proceedings.mlr.press/v235/lv24d.html) | 데이터 시간과 neuronal time을 대응시킵니다. NSMT는 chronological patch마다 하나의 state update를 수행하고 그 위치별 출력을 반복 attention의 query로 연결합니다. |
| [TS-LIF, ICLR 2025](https://arxiv.org/html/2503.05108v1) | Temporal alignment와 multi-compartment neuron을 함께 다룹니다. NSMT와 동일한 두 경로 및 patch별 direct query 구조는 확인되지 않았습니다. |
| [SpikeLite](https://arxiv.org/html/2609.35097v1) | 원 관측 축의 여러 decay와 반복 spiking processing을 결합합니다. NSMT는 patch별 membrane trajectory를 그대로 유지합니다. |
| [SpikeGPT](https://arxiv.org/abs/2302.13939) | 한 token이 한 neuronal step에 대응하는 선례입니다. NSMT는 별도의 반복 attention 경로를 둡니다. |

기존 NSMT에도 \(T=N\)이 있으므로, 개정판의 차이는 **그 상태가 무엇을 담고 있으며 어느 계산으로 사용되는지**로 제시합니다.

### ② 논리 사슬

| 단계 | 내용 |
|---|---|
| 전제 | 시간적으로 동일한 국소 신호라도 그 이전 관측에 따라 의미가 달라질 수 있음 |
| 설계 | patch \(x_t\)당 한 번 state를 갱신하고 위치마다 상태를 보존 |
| 관측 1 | N34·N42에서 학습 전에도 과거가 복원됨 |
| 관측 2 | N34·N42에서 task training 이후 일부 lag의 복원력이 추가로 상승 |
| 관측 3 | N45·N48에서 같은 위치에 있는 뒤 표현과 예측이 이전 입력의 변화에 반응 |
| 결론 | within-window neuronal dynamics가 history-dependent patch representation을 형성함 |
| **빈 고리** | 이 표현에 포함된 과거의 순서와 축적 정보가 position-aware 대조를 넘어서는 정확도 이득을 제공하는가? |

N34의 결과는 오히려 논문의 매력적인 부분입니다. 예를 들어 ETT lag 3에서는 학습된 model이 현재 patch보다 추가로 읽어 내는 과거 정보 중 약 85%가 이미 초기 dynamics에 존재합니다.

이것을 다음과 같이 표현할 수 있습니다.

> **Temporal integration is an architectural inductive bias that is present before task training and can be refined by learning.**

#### 빈 고리를 메우는 실험

새로운 독립 과제 하나를 고정한다는 조건에서 다음을 권합니다.

| 조건 | 목적 | 5 seed run |
|---|---|---:|
| F | 전체 모델 | 5 |
| M | state 전달 제거 | 5 |
| M-calibrated | 발화율·입력 크기 차이를 줄인 memoryless 대조 | 5 |
| P-calibrated | 동일 보정 + learned absolute position | 5 |
| Shuffle | Neocortex만 순서를 섞어서 재학습 | 5 |
| D | 동일한 tokenization·head의 spiking attention | 5 |
| 합계 | relative position bias on을 주 비교로 고정 | **30** |

보정은 training data에서만 정하며, 보정하지 않은 M도 그대로 보고합니다. 기존처럼 M이 거의 침묵하는 상황에서 기억의 순수 효과를 주장하지 않기 위해서입니다.

주 판정은 F가 P-calibrated, M-calibrated, Shuffle, D를 모두 사전 정의된 실질적 차이 이상으로 이기는 것입니다. 4절에서 수치 기준을 제안합니다.

독립적인 효용 입증보다 저렴한 기전 확인을 먼저 한다면 저장된 F·M·P의 bias off/on × 5 seed를 사용하는 **신규 학습 0회, 30 checkpoint 평가**로 동일 위치·현재 patch 고정 실험을 설계할 수 있습니다.

### ③ 세 단계 주장 문장

**현재 가능**

> Token-aligned neuronal dynamics generate history-dependent patch representations, with preceding patches remaining linearly decodable even before task training.

**강한 대조를 통과하면 가능**

> Token-aligned neuronal state updates improve prediction beyond matched memoryless and position-aware attention controls on tasks requiring the ordered integration of past observations.

**쓰면 안 됨**

> Neuronal dynamics eliminate the need for positional encoding and consistently improve time-series prediction.

N19·N51·N57·N58·N59가 지지하지 않습니다. 특히 P와의 비교에서 F가 우위였던 seed는 두 bias 설정 모두 1/5입니다.

**실패 시 유지할 문장**

> Neuronal dynamics encode preceding observations, although their incremental predictive benefit over position-aware controls was not established.

### ④ 리뷰어 공격과 방어

| 반론 | 현재의 답 |
|---|---|
| “Isn’t this simply a recurrent SNN?” | recurrent principle에는 동의합니다. 차이는 patch-indexed state trajectory가 별도 spiking attention의 query를 직접 생성한다는 점입니다. |
| “Is the model merely counting positions?” | N42의 위치별 probe와 N48의 동일 위치 개입은 위치만으로 설명되지 않는 sample-specific history를 보여 줍니다. 정확도상 위치 대조를 이기는지는 미확립입니다. |
| “Why should I care if position-aware attention performs equally well?” | 현재는 기전과 조건부 정확도 관측으로 답할 수 있습니다. position-aware attention 이상의 실용적 가치에는 아직 답이 없습니다. |

### ⑤ 매력의 원천

시간 정보를 학습하는 별도 위치 벡터를 설계하기 전에, spiking neuron에 이미 존재하는 상태 변화가 어느 정도의 시간 문맥을 제공하는지 보여 줍니다. 학습 이전의 기억 능력까지 관찰했다는 점이 중요합니다.

---

## 3.2 C-b — Multi-timescale population LIF

### ① Novelty delta

| 가장 가까운 연구 | 선행 연구와의 차이 |
|---|---|
| [DH-SNN, Nature Communications 2024](https://www.nature.com/articles/s41467-023-44614-z) | 분기마다 서로 다른 입력 부분집합과 학습 가능한 timing factor를 사용합니다. NSMT의 모든 분기는 같은 전류를 받습니다. |
| [PMSN](https://arxiv.org/html/2408.14917v1) | 여러 linear hidden compartment를 결합하여 하나의 spiking output compartment를 구동합니다. NSMT는 고정된 네 개의 실수 decay와 단순한 weighted sum을 사용합니다. |
| [SpikeLite](https://arxiv.org/html/2609.35097v1) | 같은 시계열에서 여러 learnable decay branch를 사용하지만, branch 자체가 발화하고 reset합니다. |
| [Mega](https://arxiv.org/pdf/2209.10655#page=5) | 같은 입력의 다차원 exponential trace를 attention에 연결합니다. NSMT는 혼합된 전류로 resetting soma를 구동하여 query에 연결합니다. |

추가로 다음 선행을 관련 연구에서 다뤄야 합니다.

- [PLIF](https://arxiv.org/abs/2007.05785) — Parametric LIF, membrane time constant 자체를 학습합니다.
- [TC-LIF](https://arxiv.org/abs/2308.13250) — Two-Compartment LIF, 두 compartment 사이의 결합 dynamics를 사용합니다.
- [LT-Gate](https://arxiv.org/html/2510.12843v1) — 빠른 상태와 느린 상태의 혼합을 학습합니다.
- [HetSyn](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3a4e2c6a07ede771fbe53201d31df1e9-Abstract-Conference.html) — synapse 단위의 시간상수 다양성을 연구합니다.
- [Ge et al., Theorem 2](https://arxiv.org/html/2507.16937v3) — 일반 입력에 대해 fractional integrate-and-fire dynamics를 유한한 고전적 LIF 집합으로 정확히 재현할 수 없음을 보입니다. 유한 구간의 근사 가능성과 구별해야 합니다.

**Population LIF 자체를 새로운 neuron family로 주장하는 것은 권하지 않습니다.** 가장 방어 가능한 기여는 이 구조를 patch별 recurrent query의 기억 형성에 사용한 점입니다.

### ② 논리 사슬

먼저 정확한 수학적 의미를 확정할 필요가 있습니다.

각 unit의 branch를 \(b_{t,k}\), 입력 전류를 \(I_t\)라고 두면,

\[
b_{t,k}
=
\left(1-\frac{1}{\tau_k}\right)b_{t-1,k}
+\frac{1}{\tau_k}I_t.
\]

\[
a_t=\sum_{k=1}^{4}w_k b_{t,k}.
\]

\[
v_t^-=
\left(1-\frac{1}{\tau_s}\right)v_{t-1}^+
+\frac{a_t}{\tau_s},
\qquad
v_t^+=v_t^- -\theta s_t.
\]

이때 \(a_t\)까지의 kernel은 사용자 요약과 일치합니다.

\[
h[d]=\sum_k\frac{w_k}{\tau_k}
\left(1-\frac1{\tau_k}\right)^d.
\]

이 kernel은 **branch 혼합 전류의 kernel**입니다. reset과 여러 층, shortcut이 포함된 최종 query의 impulse response로 그대로 사용하면 안 됩니다.

#### 이번 감사에서 추가로 확인한 수학적 성질

초기 \(w_k=0.5\)에서

\[
a_k=\frac{w_k}{\tau_k}, \qquad q_k=1-\frac1{\tau_k}
\]

라고 놓으면,

\[
h[0]h[2]-h[1]^2
=
\sum_{i<j}a_i a_j(q_i-q_j)^2.
\]

모든 \(a_k>0\)이고 decay가 서로 다르면 우변은 양수입니다. 단일 지수 \(h[d]=cq^d\)에서는 항상 0입니다.

현재 초기 설정에서는

\[
h[0]h[2]-h[1]^2 \approx 0.00036955.
\]

따라서 **초기 branch 혼합 kernel은 수학적으로 단일 지수와 다릅니다.** 이 성질은 최적 단일 지수 근사가 상당히 정확하다는 이전 감사 결과와 양립합니다.

데이터나 모델을 사용하지 않고 위 수식으로 상대 \(L_2\) 근사 오차를 다시 계산했습니다.

| Token 수 | 최적 단일 지수의 \(\tau\) | 상대 근사 오차 |
|---:|---:|---:|
| 4 | 5.88 | 0.47% |
| 6 | 6.11 | 1.12% |
| 10 | 6.53 | 2.83% |
| 11 | 6.63 | 3.29% |
| 18 | 7.19 | 6.34% |
| 24 | 7.49 | 8.33% |
| 66 | 7.82 | 12.07% |

초기값만의 결과이며, \(c\)와 \(q\)를 모두 최적화한 값입니다. 학습된 음수 mixing weight가 존재한다면 위 양수 조건도 다시 확인해야 합니다.

이 결과에서 얻는 새로운 실험적 예측은 다음과 같습니다.

> **The distinction between heterogeneous and homogeneous decay becomes more observable when the token sequence spans the decay horizons of the branch population.**

성능이 향상된다는 예측과는 구분합니다.

| 단계 | 내용 |
|---|---|
| 전제 | 현재 patch의 의미를 결정하는 과거의 범위가 한 가지로 고정되지 않을 수 있음 |
| 설계 | 동일 patch 전류를 네 개의 decay trace에 입력하고 learned mixture를 구성 |
| 관측 | 구조적으로 서로 다른 temporal weighting function을 제공 |
| 기존 실험 | N11·N12·N44·N49에서 다른 neuron, 학습 τ, 짧은 τ의 뚜렷한 정확도 이득이 없음 |
| **빈 고리 1** | 학습된 mixture가 실제로 구분 가능한 다수 decay를 사용하는가? |
| **빈 고리 2** | 단일 decay보다 여러 lag의 과거 표현이 좋아지는가? |
| **빈 고리 3** | 그 차이가 실제 과제 정확도에 기여하는가? |

#### 가장 저렴한 검증

감사 Y의 실험 A에 동의합니다. 다만 세 번째 대조를 추가하는 것을 권합니다.

| Arm | Branch τ | 검증 질문 | 신규 run |
|---|---|---|---:|
| F | 4/8/16/32 | 저장된 기준 | 0 |
| H | 8.533/8.533/8.533/8.533 | 초기 순간 gain·정상상태 gain 일치 | 5 |
| L32 | 32/32/32/32 | 가장 느린 decay로 충분한가 | 5 |
| H-fit | 6.63/6.63/6.63/6.63 | 11-token 초기 kernel에 가장 가까운 decay로 충분한가 | 5 |
| 합계 | MIT-BIH 11 token, bias off | | **15** |

가장 싼 시작은 H의 5 run이고, Y의 기본안은 10 run입니다.

H-fit은 decay만 근사 최적값에 맞추면 자유로운 계수 \(c\)까지 최적화한 kernel과 정확히 일치하지 않습니다. 이를 보완하려면 H-fit의 initial mixing gain도 수학적 근사값에 맞춘 별도 대조를 사전에 정의해야 합니다.

또한 동일 τ를 가진 4개 branch는 같은 초기 상태와 입력에서 동일한 궤적을 갖습니다. 이렇게 해도 resetting soma에는 별도의 τ가 있으므로 정확한 이름은 *homogeneous branch decay*입니다.

**권장 판정**

- 주 비교는 F−H와 F−L32입니다.
- 평균 macro-F1 차이 ≥ +0.5%p, 5 seed 중 4개 이상 우세를 기존 프로젝트의 operational criterion으로 유지합니다.
- H-fit까지 능가하면 단일 지수 근사에 대한 반론을 더 강하게 방어할 수 있습니다.
- 추가 학습 없이 각 checkpoint에서 동일 차원의 query probe를 사용하여 lag 2–4와 6–8의 복원력을 비교합니다.
- 학습된 kernel의 single-exponential fit residual, branch 기여율, unit 간 차이, 실제 전류에 대한 branch correlation을 함께 보고합니다.

5 seed의 방향 일치는 통계적 유의성의 증명이 아닙니다. 강한 논문 주장에는 독립적인 시험 자료에 대한 불확실성 분석이 필요합니다.

### ③ 세 단계 주장 문장

**현재 가능**

> At a fixed patch resolution, each patch updates multiple neuronal traces that weight preceding observations over distinct temporal horizons.

이 문장이 사용자께서 강조한 “다양한 해상도로 하나의 patch를 학습”을 가장 정확히 살립니다.

**표현과 정확도 실험까지 성공하면 가능**

> Heterogeneous neuronal decay improves the recoverability of both recent and distant patches and increases predictive accuracy over matched homogeneous-decay alternatives at the same patch resolution.

**쓰면 안 됨**

> Our population LIF learns multiple temporal resolutions within each patch and approximates fractional-order memory, enabling superior long-term prediction.

현재 구조와 N11·N12·N44·N49·N59가 뒷받침하지 않습니다.

**실패 시 문장**

> The population provides a fixed basis of temporal decay functions, although an accuracy advantage from heterogeneous decay was not established.

### ④ 리뷰어 공격과 방어

| 반론 | 현재의 답 |
|---|---|
| “Isn’t this just a four-pole linear filter followed by a LIF neuron?” | Branch와 soma의 결합에 대한 정확한 수학적 설명입니다. 이 해석을 논문에 포함하고, 해당 구조가 patch query를 구성하는 방식을 기여로 제시하는 편이 좋습니다. |
| “Why four time constants?” | 지금은 강한 답이 없습니다. 고정된 geometric grid라는 설계 근거는 있으나 최적성이나 필요성은 미확립입니다. |
| “Could a single slower neuron do the same?” | 초기 kernel 근사 결과 때문에 특히 강한 반론입니다. H·L32·H-fit 대조가 필요합니다. |

### ⑤ 매력의 원천

[Pathformer](https://arxiv.org/abs/2402.05956)나 [MTST](https://proceedings.mlr.press/v238/zhang24l.html)가 관측 단위의 크기를 바꾸어 여러 시간 해상도를 다루는 방식과 달리, NSMT에서는 **한 번 정한 tokenization 안에서도 기억의 시간적 가중치를 다르게 구성**할 수 있습니다.

관측 해상도와 기억 해상도를 분리한다는 관점은 충분히 흥미롭습니다. 그 분리가 실제로 유용하다는 근거가 추가되면 C-b의 가치가 크게 올라갑니다.

---

## 3.3 C-c — Membrane-guided spiking attention

### ① Novelty delta

| 가장 가까운 연구 | 선행 연구와의 차이 |
|---|---|
| [SEDformer](https://arxiv.org/pdf/2602.02230#page=5) | 불규칙 관측 간격을 반영하는 Event-Aligned LIF와 membrane-based linear attention을 결합합니다. Q/K/V projection과 Q/K의 softplus 처리 등이 있습니다. NSMT는 별도 recurrent soma의 pre-reset state를 BN만 거쳐 query로 사용합니다. |
| [Mega](https://arxiv.org/pdf/2209.10655#page=6) | EMA 문맥에서 query와 key를 함께 만듭니다. NSMT에는 별도의 spike key/value 경로가 있습니다. |
| [TIM](https://arxiv.org/pdf/2401.11687#page=4) | simulation step 사이에서 이전 query와 현재 query를 결합합니다. NSMT의 history는 chronological patch 사이에서 형성됩니다. |
| [LRF-Dyn](https://arxiv.org/html/2603.19290v1) | 누적 key-value 정보를 neuronal dynamics와 연결합니다. NSMT에서는 neuronal history가 query를 공급합니다. |

[Spike-driven Transformer](https://arxiv.org/pdf/2307.01694#page=5)의 membrane shortcut도 선례가 명확합니다. [SEW-ResNet](https://proceedings.neurips.cc/paper/2021/hash/afe434653a898da20044041262b3ac74-Abstract.html)의 IAND 연결은 \(x(1-f(x))\) 형태로 사용하는 기존 residual 방식입니다. 이 둘은 별도 novelty로 세우지 않습니다.

### ② 논리 사슬

현재 구현의 한 attention head를 단순화하면 다음과 같습니다.

\[
Q_t=\operatorname{BN}(v_t^-)
\]

\[
A^{(r)}=\gamma Q(K^{(r)})^\top+B_{\rm rel}
\]

\[
Z^{(r)}=A^{(r)}V^{(r)}, \qquad r=1,\ldots,4.
\]

\(Q\)는 실수값이고 \(K,V\)는 spike입니다. \(B_{\rm rel}\)은 bias on 조건에서만 존재합니다.

이 구조에서 흥미로운 점은 history를 개입할 수 있는 위치가 명확하다는 것입니다.

동일한 key/value를 유지한 채 이전 neuronal history만 바꾸면

\[
\Delta Z^{(r)}
=
\gamma \Delta Q(K^{(r)})^\top V^{(r)}.
\]

이 식은 과거가 현재 attention 계산에 참여하는 방식을 직접 보여 줍니다.

| 단계 | 내용 |
|---|---|
| 전제 | 현재 patch가 다른 관측과 맺어야 하는 관계는 이전 문맥에 의존할 수 있음 |
| 설계 | 과거 상태가 반영된 pre-reset potential을 query로 사용 |
| 관측 1 | N50에서 연속값 membrane의 과거 선형 복원력이 spike보다 높음 |
| 관측 2 | N48에서 과거 입력 변화가 뒤 membrane query를 거쳐 예측으로 전달 |
| 관측 3 | N58에서 late fusion 대비 정확도 차이는 미확립 |
| 결론 | 실제 예측 계산에 참여하는 history-conditioned query 경로가 존재함 |
| **빈 고리 1** | history 변화가 attention의 크기뿐 아니라 다른 patch 간 상대적 weighting까지 변화시키는가? |
| **빈 고리 2** | 그 변화가 정답에 유리한 선택적 접근인가? |
| **빈 고리 3** | 같은 정보를 late fusion에 넣거나 analog recurrence로 만들 때보다 좋은가? |

#### 가장 우선할 기전 실험 — Y의 실험 C 보완

**신규 학습 0회.** 저장된 F·M, bias off/on, 5 seed씩 총 20 checkpoint를 기본 대상으로 합니다.

1. 현재 patch, 해당 위치, normalization 통계, hippocampus 입력을 고정합니다.
2. Neocortex에 들어가는 이전 raw signal만 변경합니다.
3. 현재 patch와 직접 겹치지 않는 과거 구간을 사용합니다.
4. 원래 query와 변경된 query를 비교합니다.
5. 각 head의 query norm을 원래 값으로 복원한 조건을 둡니다.
6. key/value를 고정하고 상대적 score 변화, 출력, logit 변화를 측정합니다.

측정항목은 다음과 같습니다.

- Query angular change.
- Tie를 제외한 pairwise key ranking reversal.
- Attention output의 방향 변화.
- 정답 margin과 최종 logit 변화.
- Memoryless 및 sham intervention에서의 동일 지표.

Softmax가 없으므로 attention score를 확률로 해석하지 않습니다. 특히 음수 score, sparse key의 동점, zero-norm query를 처리하는 규칙이 필요합니다.

**추가로 권하는 분석은 history와 key/value 내용의 상호작용입니다.**

서로 다른 history \(H_1,H_2\)와 서로 다른 고정 key/value 집합 \(C_1,C_2\)를 준비합니다. 한 attention head에서 \(S_j=K_j^\top V_j\)라 하면,

\[
\begin{aligned}
&Z(H_1,C_1)-Z(H_2,C_1)\\
&\quad-Z(H_1,C_2)+Z(H_2,C_2)\\
&=\gamma(Q_1-Q_2)(S_1-S_2).
\end{aligned}
\]

이 값은 같은 history 변화가 어떤 관측을 읽느냐에 따라 다른 영향을 주는지 보여 줍니다. 단순 additive fusion의 해당 덧셈 지점에서는 이러한 교차항이 없습니다. 이후의 nonlinear layer에서는 late fusion에도 상호작용이 생길 수 있으므로 비교 위치를 명시해야 합니다.

이 분석이 성공하면 C-c를 *history-conditioned information access*라는 더 강한 개념으로 발전시킬 수 있습니다.

#### Spiking 고유성을 검증할 추가 대조

Mega를 고려하면 다음 두 대조도 가치가 높습니다.

| 대조 | 바꾸는 것 | 신규 run |
|---|---|---:|
| Analog EMA-query | 같은 branch와 혼합을 유지하고 마지막 soma를 reset 없는 선형 accumulator로 변경 | 5 |
| Recurrent analog query | 같은 입력, 출력 폭, query interface를 사용하는 작은 recurrent encoder | 5 |

기존 F를 재사용할 수 있는 한 설정에서 **10 run**입니다.

첫 대조는 마지막 resetting soma의 역할만 검증합니다. 전체 network에서 spiking dynamics의 필요성을 검증하려면 모든 해당 layer를 대응시키는 별도 실험이 필요합니다.

### ③ 세 단계 주장 문장

**현재 가능**

> The pre-reset soma potential provides a direct, graded interface between recurrent neuronal history and spike-based attention. Earlier inputs can influence predictions through the queries of later patches.

**상대 score 변화와 과제 효용까지 성공하면 가능**

> Earlier observations alter which patches receive greater attention, even after controlling query magnitude, and this history-dependent weighting improves prediction over matched late-fusion controls.

**쓰면 안 됨**

> Pre-reset membrane queries preserve more task-relevant information than spikes and outperform alternative memory fusion mechanisms.

N50의 class probe와 N58·N59의 direct-versus-late 결과가 지지하지 않습니다.

**실패 시 문장**

> Neuronal history influences the attention pathway, although a change in relative key weighting or a predictive advantage over late fusion was not established.

### ④ 리뷰어 공격과 방어

| 반론 | 현재의 답 |
|---|---|
| “Membrane attention already exists.” | 인정해야 합니다. SEDformer와의 차이는 별도 patch recurrence, pre-reset readout, BN-only direct query, spike K/V와 simulation 공유의 구체적인 결합입니다. |
| “Does history merely rescale attention?” | 현재 답이 없습니다. N48은 계산 영향의 근거입니다. norm-controlled score intervention이 필요합니다. |
| “Why direct querying if late fusion works just as well?” | Direct query는 더 단순한 interface이고, N58의 L에는 추가 BN parameter 768개가 있습니다. 정확도 우위나 energy 우위는 확인되지 않았습니다. |

### ⑤ 매력의 원천

기억이 이미 지나간 관측을 저장하는 기능을 넘어, 지금 어떤 관측을 읽을지 결정하는 계산에 직접 참여할 수 있다는 관점입니다.

특히 이 모델에서는 기억의 형성과 사용을 분리해서 관찰할 수 있습니다. 이 점은 SNN과 일반 시계열 attention 연구 모두에 의미가 있습니다.

---

## 3.4 다섯 가지 긴장에 대한 최종 판정

### (가) 순서·축적을 통한 정확도 이득

가장 큰 위험은 다음 세 문장을 같은 강도로 사용하는 것입니다.

1. *The model represents temporal history.*
2. *The trained model uses temporal history.*
3. *Temporal history improves predictive accuracy.*

현재는 첫 번째가 가장 강하고, 두 번째는 모델 내부 경로 수준에서 성립하며, 세 번째는 비교 조건에 따라 제한됩니다.

특히 N57·N58은 다음과 같습니다.

| MIT-BIH 11 token, 5 seed | Bias off | Bias on |
|---|---:|---:|
| F | 91.592 | 91.652 |
| D | 91.037 | 92.050 |
| M | 91.311 | 91.788 |
| P | 91.844 | 91.922 |
| L | 91.548 | 91.759 |
| F−P | −0.252 | −0.270 |
| F−L | +0.044 | −0.107 |

F에는 별도 위치 table이 없어도 history와 위치에 관련된 표현이 생깁니다. 그러나 F와 P가 동등하다는 결론은 아직 없습니다.

추가로,

\[
Z=\gamma QK^\top V+B_{\rm rel}V
\]

이므로 bias를 켰을 때 생기는 \(B_{\rm rel}V\)는 query에 의존하지 않는 정보 전달 경로입니다. 이에 따라 gap이 작아진 결과를 순수한 위치 정보의 대체로 설명하면 안 됩니다.

ETT의 flat head도 token마다 다른 weight를 사용할 수 있습니다. 따라서 bias off의 ETT 전체 모델을 *position-free model*이라고 쓰는 것은 과합니다.

**권장 문장**

> The recurrent pathway provides position-sensitive and history-dependent representations without dedicated positional parameters.

비열등성을 주장하려면 독립적인 평가 자료에서 허용 손실 \(\delta\)를 결과 확인 전에 결정하고, paired confidence interval의 하한이 \(-\delta\)를 초과해야 합니다. 예를 들어 분류 과제에서 0.3%p를 허용하려면 그 값의 실용적 근거부터 정해야 합니다. 기존 −0.252/−0.270%p를 보고 0.3을 선택하면 확인적 근거가 될 수 없습니다.

### (나) Multi-timescale의 필요성

현재 가장 약한 고리입니다.

- 구조적 사실은 확립되어 있습니다.
- 시간척도별 표현의 분화는 미확립입니다.
- 단일 decay 대비 정확도 이득은 미확립입니다.

가장 먼저 필요한 실험은 **기존 11-token 설정에서 H 대조 5 run**입니다. 그다음 L32를 포함한 10 run, H-fit까지 15 run으로 확대하는 순서가 합리적입니다.

### (다) Direct membrane query의 독립 contribution 가능 여부

**가능합니다. 다만 architectural contribution이라는 경계를 지켜야 합니다.**

N58에서 bias off F와 L의 추정 energy는 7.850 대 7.814µJ이고, bias on에서는 7.902 대 7.810µJ입니다. 관측 평균상 F의 추정치가 조금 더 높습니다. L의 추가 덧셈이 syops에 포함되지 않은 점도 있습니다.

따라서 현재 C-c의 가치 순서는 다음과 같습니다.

1. 직접적인 computational interface.
2. 과거가 이후 query에 영향을 주는 실증 근거.
3. 별도 query projection과 query neuron이 없는 설계.
4. 비교한 L보다 적은 parameter.

Energy 우위와 정확도 우위는 이 목록에 포함하지 않습니다.

### (라) 효율

효율은 C-a의 부수적인 실증 결과와 전체 모델의 practical evidence로 사용하는 것이 적절합니다.

| 비교 | 가능한 주장 |
|---|---|
| N01, SpikF | ETT 16개 조건에서 평균 MSE 0.3682 대 0.3700, 저장된 추정 synaptic energy의 2.22% |
| N19, D | 동일 틀의 Spikformer(DE)와 추정 synaptic energy가 근접 |
| N57, 4회 반복 | MIT-BIH bias off에서 macro-F1 +0.549%p, 추정 synaptic energy −19.95% |
| N60, P32/S32 | F에서 등록된 효율 기준 충족. D에도 유사한 energy 감소 존재 |

SpikF 비교에는 반드시 다음 단서를 넣어야 합니다.

- 정확도는 발표 논문 수치입니다.
- Energy는 저장소에 보관된 별도 구현 기반 추정치입니다.
- 16개 조건 중 해당 horizon으로 학습한 SpikF checkpoint를 사용한 조건은 H720의 네 개입니다.
- 나머지 12개는 H720 encoder를 바탕으로 출력층 크기를 변경한 추정입니다.
- 현재 synaptic-operation energy에는 attention의 두 행렬곱 등 일부 계산이 빠집니다.
- ETT head dropout 0.1은 test 결과를 보고 채택한 설정입니다.

**허용 문장**

> In the bias-free MIT-BIH setting, advancing the recurrent state once per patch achieved a 0.549 percentage-point gain in macro-F1 and a 19.95% reduction in estimated synaptic-operation energy relative to independently processing each patch for four neuronal steps.

반복 대조도 마지막 membrane query를 네 attention step에 공유합니다. 따라서 이 수치를 query 공유의 효과로 귀속할 수 없습니다.

### (마) Streaming

현재는 다음 문장까지 가능합니다.

> The non-resetting branch dynamics admit a fixed-state recurrent formulation whose per-token update cost is independent of the preceding sequence length.

고정된 branch 수 \(K\)와 unit 수 \(D\)에서 branch state는 \(O(KD)\)이고 이력 길이에 따라 증가하지 않습니다. Resetting soma도 1차 상태 갱신으로 구현할 수 있습니다.

그러나 현재 실행 코드와 전체 모델은 별개입니다.

| 대상 | 현재 상태 |
|---|---|
| Population branch의 수학적 표현 | 고정 크기 recurrence 가능 |
| 실제 `PopulationFLIF` 코드 | 과거 증분 재합산 \(O(N^2)\) |
| Hippocampus attention | 전체 관측 token 간 score 계산 |
| ETT normalization | 전체 입력 창 통계 사용 |
| ETT head | 길이에 의존하는 flat linear head |
| Window 간 상태 전달 | 현재 없음 |

Bias off의 softmax-free attention에는 \(Q(K^\top V)\) 형태의 연산 재배치 가능성이 있지만, 전체 관측을 읽는 현재 의미를 그대로 유지하면서 미래 token이 추가될 때 과거 출력까지 증분 갱신하는 문제는 따로 해결해야 합니다.

**현 단계에서 end-to-end constant-cost streaming inference를 contribution으로 넣는 것은 반대합니다.**

---

# 4. Dataset·task 전수 탐색에 사용할 요구 profile

## 4.0 탐색의 핵심 질문

조사 agent에게 다음 한 문장을 최우선 지침으로 주는 것을 권합니다.

> **Find continuous-valued time-series tasks in which locally similar observations require different predictions because of the ordered, accumulated, or selectively relevant history that precedes them, with established public benchmarks and feasible evaluation costs.**

이 문장에서 중요한 단어는 *locally similar*, *different predictions*, *ordered or accumulated history*, *selectively relevant*입니다.

단순히 긴 시계열을 찾는 방식으로는 부족합니다.

### 이상적인 과제의 구조

\[
S_t^{(k)}=f_k(S_{t-1}^{(k)},x_t),
\qquad
y_t=g(x_t,S_t^{(1)},\ldots,S_t^{(K)},C_t).
\]

여기서 \(C_t\)는 현재 접근 가능한 다른 관측을 뜻합니다.

이상적인 dataset에서는 다음 세 현상이 함께 나타납니다.

- **C-a** — 현재 관측이 같아도 축적 과정에 따라 정답이 달라집니다.
- **C-b** — 최근 변화와 더 오래된 누적 이력의 역할이 다릅니다.
- **C-c** — 이전 문맥에 따라 현재의 여러 관측 중 관련 있는 정보가 달라집니다.

이 셋을 모두 만족하는 실제 dataset은 드물 수 있습니다. 따라서 각 contribution에 특화된 dataset과 전체 연결을 검증할 dataset을 구분해 조사해야 합니다.

---

## 4a. 요구 조건

### 필수 조건

| ID | 조건 | 조사 agent가 확보할 증거 | 시험 대상 |
|---|---|---|---|
| M1 | 연속값 시간축 | 원자료가 실제 시간 순서의 센서·파형·연속 측정값. 사전 변환된 spike/event 입력 제외 | 전체 |
| M2 | 공개성과 재현성 | 공식 dataset URL, version, license, 다운로드 가능 여부, 공개 baseline 원논문 | 전체 |
| M3 | 신뢰할 표준 분할 | 공식 split 또는 재현 가능한 발표 split. Subject, machine, session, basin, chronology 등 분리 단위 명시 | 전체 |
| M4 | 과거 이력의 필요성 | Local-only 대 full-context 결과, history 제거 실험, 물리적 상태방정식 또는 정답 생성 규칙 중 하나 이상 | C-a |
| M5 | 위치와 내용의 분리 가능성 | 같은 상대 위치·진행률·최근 파형을 가진 사례에서 다른 과거 이력이 존재 | C-a, thesis |
| M6 | 강한 shortcut 검증 가능성 | 현재값, 위치, 전체 통계, 최근 기울기, 주기성, 단순 적분을 대조할 수 있음 | C-a, C-b |
| M7 | 실험 규모 | 공유 GPU 4개 환경에서 run당 수십 분~수 시간으로 예상되는 모델과 입력 길이. 근거 없는 시간 추정 금지 | 전체 |
| M8 | 저비용 진단 가능성 | 학습 전 annotation·통계 진단이 가능하고, 이후 작은 모델로 구조적 가설을 선별할 수 있음 | 전체 |
| M9 | 평가의 인과적 정합성 | 예측 시점 이후 정보, 미래 정규화, 정답에서 생성된 입력, 중복 window 누수를 식별할 수 있음 | 전체 |
| M10 | 적어도 하나의 기여에 대한 명시적 가설 | C-a, C-b, C-c 중 primary hypothesis 하나를 선정할 수 있음 | 전체 |

M2·M3가 확인되지 않은 후보는 *pending verification*으로 둡니다. 높은 이론적 점수만으로 주 실험에 올리지 않습니다.

### 가점 조건

| 조건 | 좋은 증거의 예 | 시험 대상 |
|---|---|---|
| 시간순서의 비가환성 | 같은 사건 집합과 총량이라도 발생 순서가 달라지면 정답이 달라짐 | C-a |
| 물리적 누적 상태 | 온도, 저장량, 피로, 압력, 누적 부하, 회복 상태가 별도 센서로 측정됨 | C-a, C-b |
| 복수의 시간척도 | 빠른 변화와 느린 회복, 단기와 장기 영향을 구별하는 측정값이나 ablation | C-b |
| 내용 의존적인 선택 | 이전의 cue, 운전 상태, 운동 종류, 생리 상태가 현재 관련 신호를 결정 | C-c |
| 긴 지연의 실질성 | 일정 길이 이후에도 과거를 추가한 이득이 유지됨 | C-a, C-b |
| 동일 dataset 내의 다양한 history 길이 | 원자료를 바꾸지 않고 짧은·중간·긴 문맥을 구성 가능 | 전체 |
| 표본별 가변 지연 | 특정 위치나 고정 offset으로 정답을 찾기 어려움 | C-a, C-c |
| 독립적인 test group | 충분한 피험자·기계·유역·세션 수 | 전체 |
| 강한 비스파이킹 baseline | 위치 attention, recurrent model, SSM, domain-specific model의 결과가 공개됨 | 전체 |
| 공개 SNN baseline | 비교 가능한 SNN 결과 및 코드 | 전체 |
| 실제 edge 활용 가능성 | Wearable, 산업 센서, on-device monitoring 등 | 효율 |
| 개입 가능한 annotation | 과거의 특정 사건, 부하, cue, 상태 전환을 식별 가능 | C-a, C-c |

### 제외·보류 조건

| 조건 | 처리 |
|---|---|
| 이미 spike/event로 제공되는 데이터 | 제외 |
| 파장축, 이미지 직렬화, 임의 feature 순서 | 실제 연속 시계열 main result에서 제외 |
| 무작위 행 분할에 따른 피험자·인접 window 누수 | 독립 분할이 없으면 제외 |
| 현재 관측만으로 정답이 결정됨 | 주 후보에서 제외 |
| 고정된 시간 위치나 단일 사건의 존재로 충분함 | C-a·C-c 주 후보에서 제외 |
| 총량·평균·최댓값만으로 풀리는 과제 | 순서와 선택적 접근의 근거에서 제외 |
| 미래 신호를 사용해 만든 label을 causal prediction으로 평가 | 과제 재정의 전 보류 |
| 발표 baseline의 전처리·분할·target이 불명확 | 보류 |
| 너무 작은 독립 표본 수, 심각한 ceiling/floor | 안정성 확인 전 보류 |
| 예상 실험비가 공유 서버 범위를 초과 | 공식 소규모 protocol 또는 경량화 근거 확보 전 보류 |
| 특정 architecture에 유리하도록 인위적으로 고른 test subset | 확인 실험에서 제외 |

### 가장 중요한 구별 — 위치로 풀리는 순서와 상태가 필요한 정보

| 과제 구조 | 강한 지름길 | 우리 기여에 대한 가치 |
|---|---|---|
| 첫 번째 사건과 마지막 사건 구분 | Absolute PE | 낮음 |
| 두 사건 사이의 일정한 거리 인식 | Relative position bias | 낮음 |
| 특정 단어 또는 주기 검출 | Local CNN, spectral features | 낮음 |
| 전체 발생 횟수 | Sum pooling | C-a 낮음 |
| 전체 누적 전력량 | 단순 numerical integration | C-b의 제한적 진단 |
| 같은 현재 부하와 같은 총에너지에도 온도가 다름 | 여러 decay의 상태 추정 필요 가능성 | **C-a·C-b 높음** |
| 총강수량은 같지만 선행 토양 수분과 강수 순서에 따라 유량이 달라짐 | 다양한 물리적 상태의 결합 | **C-a·C-b 높음** |
| 같은 관측 집합 중 어떤 사건을 세어야 할지가 앞선 cue로 달라짐 | Content-dependent selection | **C-c 높음** |
| 현재 관측의 관련 channel이 앞선 상태 변화에 따라 달라짐 | History-conditioned selection | **전체 thesis에 높음** |

여기서도 position-aware Transformer가 풀 수 없다는 보장은 없습니다. 강한 baseline이 제공할 수 있는 계산과 그 학습 비용을 실제로 비교해야 합니다.

---

## 4b. 권장 task 형태

### 우선순위

| 순위 | Task | 가장 필요한 기여 | 이유 |
|---:|---|---|---|
| **1** | Continuous latent-state estimation / regression | C-a, C-b | 누적 상태를 물리적으로 정의하거나 별도 센서로 측정할 수 있음 |
| **2** | History-conditioned classification / detection | C-a, C-c | 비슷한 현재 관측이 이력에 따라 다른 의미를 갖는 사례를 구성하기 쉬움 |
| **3** | Exemplar-conditioned regression / counting | C-c | 어떤 과거를 참조하는지가 정답을 직접 바꿀 수 있음 |
| **4** | State-dependent forecasting | 전체 | 예측 대상이 단순 주기·추세보다 숨은 상태에 의존할 때 적합 |
| **5** | Fixed-weight online prediction | C-a, C-b, 효율 | 상태 전달의 실용적 가치가 명확하나 현재 구현 수정 필요 |
| **6** | Variable-length sequence classification | C-a, C-c | 절대 위치 table에 대한 의존을 줄일 수 있으나 길이 자체의 label leakage 위험 |
| **7** | Contextual anomaly detection | C-a, C-c | 조건부 이상을 정의할 수 있으면 유망. 통상적인 point anomaly benchmark는 우선순위 낮음 |

### 가장 이상적인 하나를 고르면

**현재 측정 가능한 입력으로 직접 관측하기 어려운 내부 상태를 추정하는 multivariate regression**을 먼저 찾겠습니다.

예를 들어 motor temperature estimation은 다음 구조를 가집니다.

- 현재 전류와 회전속도는 같을 수 있습니다.
- 앞선 부하와 냉각 과정에 따라 내부 온도는 달라질 수 있습니다.
- 서로 다른 부품의 온도는 다른 시간척도로 반응할 수 있습니다.
- 정답이 실제로 측정됩니다.

C-a와 C-b를 정면으로 시험할 수 있습니다.

반면 C-c까지 강하게 검증하려면 그 내부 상태가 **어떤 입력 channel이나 과거 사건을 중요하게 볼 것인지**까지 바꾸는 과제가 더 좋습니다. 단순 열 적분 하나만으로는 C-c의 필요성이 약할 수 있습니다.

또한 현재 ETT wrapper는 channel-independent 처리입니다. Motor처럼 여러 입력의 상호작용이 필수적인 회귀에는 적절한 multivariate input과 regression head가 필요합니다. 이 수정 비용과 다른 대조에도 동일한 입력을 제공하는 조건을 탐색 단계에서 기록해야 합니다.

### 같은 dataset의 통제 설계가 더 좋은 경우

다음 세 질문에는 dataset을 추가하는 것보다 같은 dataset에서 통제하는 편이 낫습니다.

| 질문 | 권장 설계 |
|---|---|
| 여러 decay가 실제로 필요한가? | 같은 관측, 같은 label, 같은 patch grid에서 homogeneous/heterogeneous 비교 |
| 더 많은 token이 neuronal memory에 유리한가? | 같은 물리적 구간에서 stride만 바꾸고 F−M, F−D 상호작용 측정 |
| PE가 기억 경로의 역할을 대체하는가? | 같은 split·seed에서 bias off/on × F/M/P/D 비교 |

반대로 E18처럼 **특정 과제에서 history utility가 실패한 상태에서 유리한 길이를 찾으려는 목적**이라면 같은 dataset의 추가 탐색도 피해야 합니다.

### 조사 agent가 요구할 저비용 진단

다음은 향후 선별 절차의 제안이며 이번 감사에서 수행한 실험은 아닙니다.

**Stage 0 — 모델 학습 전**

- 독립 표본 수와 recording length 분포.
- Subject·session·machine·시간 구간 중복.
- 현재값, 최근 구간, 전체 평균·합계·표준편차와 정답의 관계.
- Local suffix가 유사하지만 history와 정답이 다른 표본의 빈도.
- 같은 길이, 같은 phase, 같은 운전 조건에서의 정답 차이.
- 공식 target의 생성 규칙과 미래 관측 사용 여부.
- 하나의 patch에 포함되는 실제 시간과 branch 시간척도 대응.

**Stage 1 — 저비용 모델 진단**

| 번호 | 비교 |
|---|---|
| 1 | Local-only model |
| 2 | Full-window position-aware Transformer |
| 3 | Full-window small gated recurrent unit, GRU |
| 4 | 동일한 full-window 모델의 sample-wise block-shuffle 재학습 |
| 5 | Permutation-invariant pooling + local suffix |
| 6 | 현재값·시각·진행률·기울기·누적량 기반 회귀 |
| 7 | 단일 exponential moving average |
| 8 | 다중 exponential moving average |
| 9 | Domain-specific baseline |

확률적 모델은 우선 3 seed, 결정적 회귀는 한 번으로 구성합니다. 최대 약 15–25 fits에서 선별할 수 있도록 권합니다.

Shuffle은 label의 정의가 유지되는지 확인해야 합니다. 블록 순서를 바꾸면 실제 물리 과정 자체가 불가능해지는 경우에는 *predictive information ablation*으로만 해석합니다.

**제안하는 선별 기준**

- Classification에서 full context가 local-only보다 macro-F1 +2%p 또는 AUROC +0.02 이상.
- Regression에서 full context가 local-only보다 주 오차 지표 5% 이상 감소.
- C-a 후보는 순서 없는 강한 대조보다 +1%p 또는 오차 3% 이상의 추가 이득.
- C-b 후보는 validation으로 고른 단일 decay보다 다중 시간척도 또는 서로 다른 history 구간이 추가 설명력을 제공.
- C-c 후보는 cue·과거 상태와 현재 관측의 상호작용이 단순 additive model이나 유사도 합산보다 우수.

AUROC는 Area Under the Receiver Operating Characteristic Curve입니다.

이 수치는 이번 감사의 **제안값**입니다. 특정 분야의 임상적·산업적 최소 유효 차이와 baseline 분산을 확인한 다음, 실제 선별 결과를 보기 전에 고정해야 합니다.

---

## 4c. 탐색할 학술 DB와 source

| 우선순위 | Source | 조사 목적 |
|---|---|---|
| 1 | [Google Scholar](https://scholar.google.com/), [Semantic Scholar](https://www.semanticscholar.org/), [OpenAlex](https://openalex.org/), Scopus, Web of Science | 분야 전체 후보와 인용·후속 연구 추적 |
| 1 | [PubMed](https://pubmed.ncbi.nlm.nih.gov/), [PhysioNet](https://physionet.org/), [OpenNeuro](https://openneuro.org/) | 생체신호, 수면, 신경·심장 상태 |
| 1 | [IEEE Xplore](https://ieeexplore.ieee.org/), [ACM Digital Library](https://dl.acm.org/) | 산업 물리 상태, wearable, embedded sensing, activity recognition |
| 1 | [OpenReview](https://openreview.net/), [PMLR](https://proceedings.mlr.press/), [NeurIPS Proceedings](https://proceedings.neurips.cc/), [arXiv](https://arxiv.org/) | 최신 SNN·SSM·Transformer, benchmark와 ablation |
| 1 | [UCR/UEA Archive](https://timeseriesclassification.com/), [Monash Forecasting](https://forecastingdata.org/), [TSER Archive](https://zenodo.org/records/4632512) | 표준 classification, forecasting, time-series extrinsic regression |
| 2 | [UCI Repository](https://archive.ics.uci.edu/), [OpenML](https://www.openml.org/), [Zenodo](https://zenodo.org/), Figshare, Dryad | 실제 dataset version과 재현 자료 |
| 2 | NASA Prognostics Data Repository, NREL, NOAA, USGS, HydroShare, Copernicus Climate Data Store | 산업·에너지·수문·기후의 물리 상태 과제 |
| 2 | [TFB](https://github.com/decisionintelligence/TFB), [Time-Series-Library](https://github.com/thuml/Time-Series-Library), [BasicTS](https://github.com/GestaltCogTeam/BasicTS), [ProbTS](https://github.com/microsoft/ProbTS) | 동일 protocol의 forecasting baseline과 공개 구현 |
| 2 | [SpikingTSF](https://github.com/spikora/SpikingTSF), [NSA 논문](https://arxiv.org/abs/2505.22035), 선행 연구 공식 GitHub | 기존 SNN 실험의 데이터·조건 추출 |
| 3 | [Hugging Face Datasets](https://huggingface.co/datasets), Kaggle, [Papers with Code 자료 archive](https://github.com/paperswithcode/paperswithcode-data) | 후보 발굴 및 원출처 역추적 |

기존 Papers with Code 웹서비스를 유일한 dataset index로 사용하는 것은 권하지 않습니다. [기존 데이터 archive](https://huggingface.co/datasets/pwc-archive/datasets)를 사용하는 편이 적절합니다.

전수 탐색의 재현성을 위해 각 agent는 검색일, DB, 검색식, 필터, 반환 건수, 실제 검토 건수, 중복 제거 수, 접근 실패 출처를 기록해야 합니다. 접근하지 못한 유료 DB까지 검색 완료로 보고해서는 안 됩니다.

---

## 4d. 조사 agent용 영어 검색어 36개

각 검색식은 기본적으로 `dataset`, `benchmark`, `open source`, `public`, `baseline`, `ablation`, `subject-independent`를 조합하여 반복합니다.

### A. History 필요성과 순서·축적 구분

1. `"time series" "history dependence" benchmark continuous signals`
2. `"time series classification" "temporal order" shuffled training ablation`
3. `"time series" "memoryless" recurrent model benchmark`
4. `"time series forecasting" "context length" ablation long history`
5. `"temporal state estimation" partial observability public dataset`
6. `"time series" "permutation invariant" pooling temporal order benchmark`
7. `"time series" hysteresis path dependence state estimation dataset`
8. `"history-dependent" "same input" different output dynamical systems benchmark`

### B. Multi-timescale과 물리적 기억

9. `"multi-timescale" system identification real-world benchmark dataset`
10. `"multiple time constants" sensor regression continuous time series`
11. `"thermal dynamics" motor temperature estimation public dataset neural network`
12. `"battery state of charge" hysteresis dynamic load public benchmark`
13. `"battery thermal state estimation" driving cycle dataset multi timescale`
14. `"industrial soft sensor" time delay cumulative process benchmark`
15. `"remaining useful life" operating history load sequence ablation`
16. `"building thermal inertia" indoor temperature prediction benchmark dataset`

### C. 생체신호·수면·뇌 신호

17. `"physiological time series" temporal context ablation subject independent`
18. `"sleep EEG" cyclic alternating pattern sequence detection benchmark`
19. `"sleep staging" long context transition history ablation leave one subject out`
20. `"apnea ECG" temporal context adjacent minutes classification ablation`
21. `"ECG" rhythm classification beat sequence order temporal context benchmark`
22. `"EEG seizure detection" causal temporal context inter patient benchmark`
23. `"physiological state estimation" cumulative workload wearable sensor dataset`
24. `"electromyography" fatigue estimation continuous regression history dataset`

### D. 운동·IMU·선택적 문맥 활용

25. `"wearable" exemplar conditioned repetition counting dataset`
26. `"IMU" activity recognition long temporal context subject independent benchmark`
27. `"inertial sensors" action segmentation temporal dependencies public dataset`
28. `"multivariate sensor" context dependent channel selection attention benchmark`
29. `"time series" conditional counting distractor exemplar sensor sequence`
30. `"continuous signal" temporal motif retrieval context dependent classification`

IMU는 Inertial Measurement Unit입니다.

### E. 수문·교통·에너지·금융·이상 탐지

31. `"rainfall runoff" antecedent soil moisture long memory CAMELS benchmark`
32. `"hydrology" snow accumulation melt multiple timescales LSTM ablation`
33. `"traffic forecasting" congestion hysteresis historical state benchmark`
34. `"electricity demand" thermal inertia long context forecasting ablation`
35. `"financial time series" volatility long memory multiple horizons public benchmark`
36. `"contextual anomaly detection" temporal dependency pointwise baseline benchmark`

### 검색 확장 사전

| 목적 | 함께 치환할 단어 |
|---|---|
| 축적 | accumulation, integration, cumulative exposure, memory, storage, backlog, residence time |
| 경로 의존성 | path dependence, hysteresis, state dependence, carryover, recovery, relaxation |
| 시간척도 | multi-rate, multiple horizons, fast and slow dynamics, heterogeneous decay, characteristic time |
| 문맥 선택 | conditioned retrieval, cue-dependent, exemplar-guided, selective aggregation, associative recall |
| 순서 | temporal ordering, event chronology, sequence permutation, block shuffle, inter-event interval |
| 공정한 분할 | subject-independent, leave-one-subject-out, cross-session, held-out machine, chronological split |
| 저비용 진단 | feature baseline, linear probe, ablation, statistical features, pooling, local context |

---

## 4e. 포함·제외 기준과 점수표

### 1단계 — 필수 조건 판정

각 후보를 다음 네 가지 중 하나로 분류합니다.

- **Eligible** — 필수 조건을 원문으로 확인.
- **Pending** — 흥미롭지만 split, license, baseline, 비용 중 일부 확인 못 함.
- **Diagnostic only** — 기전 진단에는 적합하지만 독립적인 main benchmark로는 부족.
- **Excluded** — 고정 제외 조건에 해당.

### 2단계 — 100점 평가

| 항목 | 배점 | 만점에 필요한 근거 |
|---|---:|---|
| A1. 현재 관측의 불충분성 | 10 | Local-only 대비 긴 문맥의 명확한 이득 |
| A2. 순서·경로 의존성 | 12 | 같은 총량이나 사건 집합에서도 이력의 순서가 정답에 영향을 줌 |
| A3. 위치·진행률 shortcut 통제 | 8 | Position-aware baseline과 위치를 맞춘 비교가 존재하거나 구성 가능 |
| B1. 복수 시간척도의 필요성 | 12 | 빠른·느린 영향에 대한 물리적 근거 또는 이력 길이별 실증 |
| B2. 단일 decay와의 구별 가능성 | 8 | 단일 EWMA 대비 다중 상태가 설명할 수 있는 차이 |
| C1. 문맥 조건부 정보 선택 | 12 | 과거 cue·상태에 따라 관련 신호나 사건이 달라짐 |
| C2. Query 개입 가능성 | 8 | 현재 관측·위치·K/V를 고정한 이력 변경이나 이에 대응하는 자연 표본 존재 |
| D1. 공개 baseline과 표준 split | 10 | 공식 자료와 논문·코드의 평가 단위까지 일치 |
| D2. 독립 표본 수와 통계 안정성 | 5 | 충분한 subject·profile·session 수와 불확실성 분석 가능 |
| D3. 서버 비용 | 5 | 입력 길이, 데이터량, 모델 규모, 공개 runtime 근거 또는 합리적인 사전 추정 |
| D4. 저비용 진단 가능성 | 5 | 원자료 전체 학습 전에 필요한 통계·ablation 가능 |
| D5. 학술적·응용적 가치 | 5 | 널리 인정받는 문제, 강한 비교 대상, 실제 응용 가치 |
| **합계** | **100** | |

각 항목에는 근거 수준을 같이 씁니다.

| 수준 | 점수 적용 |
|---|---|
| E3 | 동일 task·split의 공개 실험 또는 공식 정답 규칙. 배점 100%까지 |
| E2 | 유사 조건의 원논문, 물리적 근거, 일부 ablation. 75%까지 |
| E1 | 원자료 구조를 바탕으로 한 합리적 가설. 40%까지 |
| E0 | 확인 못 함. 0점 |

이 배점은 조사 agent 간 판단을 일관되게 하기 위한 제안입니다.

### 3단계 — 후보 선정

- **종합 주 후보** — 총점 75 이상, A ≥ 20/30, B ≥ 12/20, C ≥ 12/20, 필수 조건 전부 확인.
- **C-a 특화 후보** — A ≥ 23/30, 총점 60 이상.
- **C-b 특화 후보** — B ≥ 16/20, 총점 60 이상.
- **C-c 특화 후보** — C ≥ 16/20, 총점 60 이상.
- **보조 후보** — 총점 50–59 또는 필수 조건 확인 대기.
- **제외** — 고정 제외 조건 해당, 또는 충분히 조사한 뒤 총점 50 미만.

세 축을 독립적으로 보고해야 합니다. 예를 들어 thermal regression이 C-c 점수가 낮더라도 C-b 특화 후보로 유지할 수 있습니다.

### 조사 agent의 후보별 필수 출력

다음 양식을 그대로 사용할 수 있습니다.

```text
Dataset / version
Primary task and target
Official dataset URL
Original benchmark paper URL
Official baseline code URL
License and access status

Signal modality and sampling frequency
Number of subjects / profiles / sessions
Recording length distribution
Standard train / validation / test split
Independent statistical unit
Published metrics and baseline scores

C-a hypothesis and supporting evidence
C-b hypothesis and supporting evidence
C-c hypothesis and supporting evidence
Strongest likely shortcut
Strongest competing model
Evidence from context-length or shuffle ablations

Proposed patch length / stride / token count
Physical duration per token
Branch half-lives in physical units
Non-overlapping history lags
Required input and head changes
Estimated runtime / memory and basis

Training-free diagnostics
Low-cost screening models
Primary falsification condition
Failure statement

Eligibility status
A / B / C / D scores
Total score and evidence level
Unverified items
```

**각 수치와 선행 연구의 결론에는 URL 및 표·절 번호를 요구합니다.** 홍보 페이지나 GitHub README에 적힌 headline score만으로 평가 점수를 부여하지 않습니다.

---

## 4f. 기존 dataset과 감사 Z 후보의 처리

### A. 이미 시도한 주요 dataset

| Dataset | 판정 | 다시 볼 조건 |
|---|---|---|
| **CinC 2017** | **조건부 재검토, 기존 실증의 보조 근거** | 같은 epoch budget 또는 동일 validation selection, 현재 memd 구조, calibrated memoryless, PE 대조. 기존 fold 0 노출 명시. [공식 최종 논문 Eq. 1](https://archive.physionet.org/challenge/2017/Clifford_et-al-challenge_2017_CinC_paper.pdf#page=3)의 세 부류 F1 사용 |
| SHD·SSC | 제외 | Spiking Heidelberg Digits, Spiking Speech Commands처럼 이미 spike로 변환된 형태는 사용자 조건에 위배 |
| PPG-DaLiA | 보류 | 과거 실험은 memoryless 주 비교가 끝나지 않았습니다. 마지막 5 run이 약 11.4–15.3시간이어서 비용 해결이 먼저입니다. 운동 잡음, 인접 심박 평활과 주기성 대조 필요 |
| Speech Commands | 낮은 우선순위 | 연속 waveform 또는 acoustic feature라면 고정 제외 대상은 아닙니다. 기존 Transformer shuffle 재학습 gap +0.23%p를 넘는 순서 필요성 확인 시 재검토 |
| Sleep-EDF | 보조 후보 | N07의 5-fold 결과를 유지. 기존 raw front end에서 16 epoch 문맥과 4 epoch 문맥 차이가 +0.18%p입니다. 장기 의존은 transition subset, smoothing 대조와 함께 검증 |
| PTB | 보류 | 기존 10-point token의 GRU 순서 gap +5.33%p는 seed 편차가 크고 30-point에서는 +0.31%p입니다. 충분한 환자 수와 안정적인 환자 분할 필요 |
| MIT-BIH | **기전 분석용 기준 dataset 유지** | 기존 11-token 결과와 probe에 가치가 큽니다. 현재 저장 protocol의 환자 독립성에 제한이 있으므로 외부 일반화 주장에는 별도의 inter-patient 평가 필요 |
| ETT | **Forecasting과 비용 기준 유지** | N19·N59를 보존. qa18은 성능 recipe와 tokenization 질문으로 한정 |
| SMD·MSL·SMAP·PSM | 현재 주 contribution 후보에서 제외 | N16·N26에서 기억 경로 기여 미확립. Point adjustment 없이 contextual anomaly와 point anomaly가 명시적으로 구분될 때만 재검토 |

CinC의 기존 positive result는 의미가 있습니다. 그러나 [기존 5-fold 연구](https://arxiv.org/pdf/1710.06122#page=3)와의 점수 차이를 고려하면, 공개 baseline에 접근할 수 있는 recipe인지 먼저 확인해야 합니다. 분할이 다르므로 기존 발표 점수와 직접적인 우열을 주장하지 않습니다.

### B. 11-26 보고서의 비추천 목록

| Dataset | 이번 판정 및 수정 사항 |
|---|---|
| EigenWorms, SelfRegulationSCP1 | 소표본과 pooling 대조의 경쟁력 때문에 보류 |
| Heartbeat, MotorImagery, SelfRegulationSCP2 | 강한 baseline의 안정적인 재현과 floor effect 해소 전 보류 |
| EthanolConcentration | [공식 archive](https://www.timeseriesclassification.com/description.php?Dataset=EthanolConcentration)의 파장축 데이터이므로 제외 |
| PTB-XL rhythm, Chapman | 짧은 국소 파형만으로 높은 성능이 가능한 경우 제외. 장기 rhythm transition을 정의한 별도 표준 과제가 있다면 재검토 |
| CPSC 2018 | 기존 보고서의 일괄 10초 설명은 수정해야 합니다. [PhysioNet](https://physionet.org/content/challenge-2020/1.0.2/)에 따르면 6–60초입니다. 길이에 따른 rhythm history 필요성 재검토 |
| CHB-MIT | [SzCORE benchmark](https://epilepsybenchmarks.com/datasets/chbmit/)가 있어 독립적인 seizure detection protocol을 재검토할 가치가 있음 |
| UCI-HAR, SHAR, HHAR | 짧은 window의 국소 활동 분류는 보류. 장기 activity transition, composite activity, segmentation 형태로 재검토 |
| Icentia11k | 표준 소규모 supervised subset과 실행 비용을 확인할 때까지 보류 |
| SWaT, TSB-AD | [TSB-AD](https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf)의 단순 baseline 강세를 고려. 모든 개별 과제가 순서 불필요하다는 결론은 과함 |
| METR-LA, PEMS-BAY | [TS-LIF Table 3](https://arxiv.org/pdf/2503.05108#page=15)에는 12와 168 길이 설정이 있습니다. 공간 그래프·시간대·요일을 통제한 congestion state 과제로 재검토 |
| Exchange, ILI | 긴 과거의 추가 이득이 불안정하므로 보류. 금융은 volatility와 cumulative exposure로 탐색 확장 |
| C-MAPSS | 모의 산업 데이터의 보조 과제로 유지. [FD003 연구](https://arxiv.org/html/2604.27234v1)의 통계 feature에는 끝값, delta, slope가 있어 완전한 순서 불변 대조로 볼 수 없음 |
| PS-MNIST, sequential CIFAR, Long Range Arena | 실제 연속 센서 시계열 main result에서 제외. 필요하면 별도 SNN 기전 진단으로만 사용 |
| Online forecasting | 온라인 weight update가 포함되는 protocol과 fixed-weight state propagation을 분리해야 함 |
| WISDM, OpenBMI | [NSA Appendix](https://arxiv.org/pdf/2505.22035#page=12)의 분할 한계를 확인하고 subject-independent 설정에서 재검토 |
| Electricity, Traffic | 긴 문맥을 시험할 수 있는 forecasting 보조 후보. 주기성, channel identity, flat head 효과를 반드시 통제 |

### C. 감사 Z의 상위 후보 수정 평가

이번에는 **전체 순위 하나보다 contribution별 1순위**를 지정하겠습니다.

| 후보 | C-a | C-b | C-c | 우선 검토 목적 |
|---|---|---|---|---|
| Electric Motor Temperature | 높음 | **매우 높음** | 중하 | 물리적 상태의 다중 시간척도 |
| CAP Sleep | **높음** | 중 | 중상 | 연속 사건의 순서·간격 |
| DWC | 조건부 | 중 | **매우 높음** | Cue-dependent selection |
| CAMELS-US | 높음 | 높음 | 중 | 저장·회복·강수 이력 |
| Apnea-ECG | 중상 | 중 | 중 | 생리적 문맥의 외부 검증 |

이는 원문을 토대로 한 **조사 우선순위**입니다. 아직 앞의 100점 rubric을 모두 통과한 최종 선정 결과가 아닙니다.

#### 1. Electric Motor Temperature — C-b 우선 조사

[원논문](https://arxiv.org/pdf/2103.16323) · [공식 Thermal Neural Network 구현](https://github.com/wkirgsn/thermal-nn) · [공식 notebook](https://raw.githubusercontent.com/wkirgsn/thermal-nn/main/TNN_pytorch.ipynb)

- 전압, 전류, 회전속도, 냉각수, 외기 온도 등의 입력.
- 영구자석과 stator의 여러 온도 추정.
- 2 Hz 원자료에서 30초/token, 96 token이면 관측 시간 48분.
- 공식 구현의 test profile 60, 62, 74 확인.
- 원논문에서 잘못된 초기 온도로부터 오차가 회복되는 시간이 부품에 따라 달랐습니다. 이는 여러 시간척도를 조사할 근거입니다. 실제 물리적 τ의 직접 측정값은 아닙니다.

**감사에서 추가로 발견한 주의점**

공식 notebook은 첫 번째 실제 정답 온도로 상태를 초기화하며, 일부 입력의 최대 절댓값을 전체 데이터에서 계산합니다.

따라서 다음 두 설정을 구분해야 합니다.

- 공개 baseline과 동일한 초기조건을 맞춘 재현 비교.
- 이전 정답 온도를 제공하지 않고 training-only normalization을 사용한 별도 state-estimation 비교.

또한 test profile이 세 개이므로 window 수를 독립적인 test 사례 수로 간주하면 안 됩니다.

**필수 대조**

Current-only regression, cumulative power, single EWMA, multi-EWMA, 작은 GRU, position-aware Transformer, 공개 physics-inspired baseline.

이 과제는 C-b에 매우 유망하지만 단순 EWMA가 대부분을 설명할 가능성도 있습니다. 그 결과 자체를 보고해야 합니다.

#### 2. CAP Sleep — C-a 우선 조사

CAP는 Cyclic Alternating Pattern입니다.

[PhysioNet 공식 dataset](https://physionet.org/content/capslpdb/1.0.0/) · [공식 CAP.m](https://physionet.org/content/capslpdb/1.0.0/CAP.m) · [19명 평가 연구](https://www.mdpi.com/1099-4300/21/12/1203)

공식 코드상 60초 미만의 interval이 두 번 이상 연속하는지를 검사합니다.

다음과 같이 Z의 진단을 강화하는 것을 권합니다.

| 과거 B-phase 간격 | 마지막 간격 | 간격 총합 | 간격 집합 | 마지막 두 간격의 연속 조건 |
|---|---:|---:|---|---|
| 65, 15, 35초 | 35초 | 115초 | 동일 | 충족 |
| 15, 65, 35초 | 35초 | 115초 | 동일 | 미충족 |

현재에 가까운 마지막 간격과 전체 지연량을 고정하고, 이전 사건의 배열만 다르게 만든 예입니다.

실제 EEG에서 이러한 matched example이 충분한지 확인하는 것이 첫 번째 조사입니다.

- 공식 CAP detection은 원래 평가 의미를 유지합니다.
- 과거 간격만 사용하는 causal classification은 파생 진단으로 따로 분류합니다.
- A-phase annotation을 입력 feature로 공급하지 않습니다.
- 공개된 연구가 사용한 finite-state machine도 반드시 baseline에 넣습니다.

19명 연구의 정확한 subject ID와 완전한 split 재현성은 확인 못 했습니다. 확인 전에는 주 benchmark 채택을 보류합니다.

#### 3. DWC — C-c 우선 조사

DWC는 Diverse and Wearable Counting입니다.

[AAAI 2024 원논문](https://arxiv.org/pdf/2312.17330) · [공식 ExRAC GitHub](https://github.com/cvlab-stonybrook/ExRAC)

- 처음 세 번 수행한 동작을 exemplar로 이용합니다.
- 다른 동작과 휴지가 섞인 뒤 해당 동작의 총횟수를 추정합니다.
- 원논문에는 음성 단서와 합성 사전학습이 포함됩니다.

이 데이터의 매력은 같은 이후 관측을 보더라도 **앞에서 지정한 동작에 따라 어떤 반복을 세어야 할지 달라질 수 있다는 점**입니다.

다만 다음 조건이 필요합니다.

1. 모든 모델에 동일한 exemplar 정보를 공급.
2. 음성 인식 결과와 inertial signal processing의 기여 분리.
3. 합성 사전학습 여부 통일.
4. Exemplar similarity + 순서 없는 집계 대조.
5. 다른 exemplar로 바꿨을 때의 정답이 실제로 존재하는지 확인.

공식 GitHub의 데이터 배포 안내는 확인했습니다. 라이선스와 동일 기록에 대한 복수 동작 정답의 제공 여부는 확인 못 했습니다.

전체 횟수는 순서를 바꿔도 같을 수 있으므로 C-a의 순서 주장과 C-c의 선택적 접근을 구분해야 합니다.

#### 4. CAMELS-US — C-a·C-b의 물리적 일반화 후보

[Hydrological LSTM 연구](https://hess.copernicus.org/articles/23/5089/2019/) · [공식 코드](https://github.com/kratzert/ealstm_regional_modeling)

강수와 기온의 이력에서 토양 수분, 적설, 저류 등의 내부 상태를 간접적으로 추정하는 과제입니다.

원 연구의 대표 설정은 이전 269일과 당일 기상 데이터를 이용한 **당일 유량 추정**입니다. 미래 유량 예측으로 소개하면 안 됩니다.

계절성, 유역 ID, 정적 유역 특성, 누적 강수량, 단일 reservoir model을 대조해야 합니다. 270 token 이상의 직접 처리 비용과 원 논문에서 사용한 기상 입력 버전도 확인해야 합니다.

#### 5. Apnea-ECG — 외부 생리신호 검증 후보

[PhysioNet 공식 dataset](https://physionet.org/content/apnea-ecg/1.0.0/)

공식적으로 35개 learning record와 35개 test record를 제공합니다. 다만 기록 단위 분할의 의미와 training record c05/c06의 원 기록 중복 문제가 공식 페이지에 명시되어 있습니다.

현재 minute의 파형만으로 가능한 예측과 인접 문맥, 심박수 통계, 단순 smoothing의 기여를 먼저 분리해야 합니다.

---

## 4g. 구조를 살리기 위한 dataset 탐색으로 보이지 않게 하는 방법

E18의 등록 문장은 그대로 유지해야 합니다.

> *No dataset / length / bias search to rescue the structure.*

새로운 연구 질문을 탐색하는 것과 이미 실패한 확인 가설에 양성 결과를 보충하는 것은 구분해야 합니다.

### 권장 운영 규칙

1. **E18의 결론을 확정하고 보존합니다.**  
   기존 ETTh2 H96의 bounded-attention history utility는 실패입니다.

2. **이번 탐색의 질문을 별도로 명시합니다.**

   > Under which observable temporal structures does a history-conditioned neuronal query provide additional predictive value?

3. 검색 DB, 검색어, inclusion/exclusion 기준, 배점, 조사 마감일을 결과 확인 전에 고정합니다.

4. 조사 agent는 원문과 데이터 조건만으로 순위를 매깁니다. NSMT의 신규 결과는 선정 점수에 사용하지 않습니다.

5. 후보를 C-a·C-b·C-c별로 하나씩 선정하고, 필요한 경우 외부 검증 후보 하나를 별도로 지정합니다.

6. 개발 단계는 training/validation 자료로 한정하고 test는 최종 판정까지 열지 않습니다.

7. 통과하지 못한 후보를 계속 교체하지 않습니다. 추가 후보가 필요하면 별도 exploratory study로 기록합니다.

8. 실패한 학습, 비용 초과, 데이터 부족, baseline 재현 실패, negative result까지 전체 후보 흐름에 포함합니다.

9. 3 seed와 5 seed의 차이를 구분하고 주요 통계 분석은 subject·session·profile 등 독립 단위에 대해 수행합니다.

10. Primary comparison을 명시하고 여러 dataset과 endpoint를 함께 확인적으로 주장할 때는 다중 비교를 고려합니다.

### Contribution별 확인 가설

감사 Z의 V1–V3를 다음과 같이 수정하는 것을 권합니다.

| 가설 | 핵심 비교 | 지지 기준 제안 | 실패 시 허용되는 결론 |
|---|---|---|---|
| V1 — History utility | F vs calibrated M, P, Shuffle, D. 모두 bias on | 분류 +1%p 또는 회귀 오차 −3% 이상, 각 주요 대조에서 방향 일관성 및 독립 단위 불확실성 확인 | Representation과 reliance까지만 유지 |
| V2 — Timescale diversity | F vs 사전 정의한 homogeneous decay들과 validation-selected single decay | 단일 decay 대비 오차·표현 이점, 서로 다른 lag 범위에서 일관된 개선 | Multi-timescale architecture까지만 유지 |
| V3 — Query-conditioned access | F vs L, U, matched analog query | 상대 score 변화와 과제상 이득 모두 확인 | Direct interface와 computational pathway까지만 유지 |

Pre-reset 자체의 우월성은 V3의 일반 결론과 분리하여 spike 및 post-reset readout까지 비교해야 합니다.

### 실패 문장도 사전 고정

**V1 실패**

> The neuronal pathway retained historical information, but its incremental predictive value over position-aware controls was not established.

**V2 실패**

> Multiple decay functions were available to the model, but their predictive advantage over matched homogeneous alternatives was not established.

**V3 실패**

> The membrane state directly conditioned attention queries, while alternative fusion mechanisms remained competitive under the tested conditions.

**세 가설 모두 실패**

> The proposed architecture provides an explicit neuronal mechanism for constructing history-dependent attention queries. Its predictive advantage over the tested alternatives remains unestablished.

마지막 문장까지 수용할 수 있는 상태에서 탐색을 시작해야 합니다.

---

# 5. qa18과 contribution의 관계

## 5.1 SpikF temporal synchronization

사용자께서 성능 향상을 목적으로 시험하겠다는 판단에 동의합니다.

[SpikF 원논문](https://proceedings.mlr.press/v267/wu25m.html)과 [공식 학습 코드](https://raw.githubusercontent.com/WWJ-creator/SpikF/041e3980ac770c2f5465674b2975f05dddf3a2ca/exp/exp_ETT.py)에서 같은 target을 각 SNN step에 반복하고 L1 loss를 적용하며, 평가 시 step별 출력을 평균하는 것을 확인했습니다.

현재 방식과 변경 방식은 다음 차이가 있습니다.

\[
\mathcal L_{\rm old}
=
\left|\frac{1}{T_h}\sum_r \hat y_r-y\right|
\]

\[
\mathcal L_{\rm sync}
=
\frac{1}{T_h}\sum_r|\hat y_r-y|.
\]

L1에서 둘의 차이는 step별 과대·과소 예측의 상쇄와 관련됩니다. 일반적인 step 간 분산 규제로 설명하면 부정확합니다.

### 권장 실험

- ETTh2·ETTm2 × H96·H720 × 3 seed.
- 저장된 F와 새 F-sync 비교.
- **신규 12 run.**
- Hippocampus의 \(T_h=4\)에만 적용.
- Step 간 dropout mask 공유.
- 동일한 inverse normalization 후 loss.
- 기존 validation/test 평가 방식 유지.

### 결과에 따른 결정

| 결과 | Contribution에 미치는 영향 |
|---|---|
| F-sync의 개선이 불명확 | 기존 recipe 유지. C-a–C-c 변화 없음 |
| F-sync가 개선되고 D-sync도 비슷하게 개선 | 일반적인 forecasting training recipe 개선 |
| F-sync가 개선되고 D-sync보다 개선폭이 큼 | 구조와 supervision 사이의 interaction 후보 |
| F-sync만 개선되고 memoryless·late fusion에서도 같은 개선 | Neural history 고유 이득으로 귀속 불가 |
| F-sync가 주요 기억 대조 대비 일관된 추가 이득 | 새 recipe에서 C-a·C-c 관련 실증 문장의 강화 가능 |

첫 12 run에서 모든 대조를 동시에 재학습할 필요는 없습니다. 성능 개선 선별 뒤에는 D-sync 12 run을 추가하는 것이 우선입니다.

Main recipe를 바꾸려면 최소한 다음을 요구하겠습니다.

- 사전에 고정한 MSE·MAE 개선 기준을 통과.
- 특정 한 horizon의 효과로 평균이 만들어지지 않음.
- 발화율과 추정 비용의 비정상적인 증가가 없음.
- D와 중요한 구조 대조에 동일한 supervision을 제공.
- 최종 논문의 전체 ETT 표에 채택한다면 나머지 dataset·horizon도 동일 recipe로 평가.

**Temporal synchronization을 새로운 구조적 contribution으로 추가할 필요는 없습니다.**

---

## 5.2 Patch 32와 작은 stride

### 먼저 수치적으로 구분할 사항

현재 ETT 입력 길이 96과 오른쪽 한 stride replication padding을 적용하면,

\[
N=\left\lfloor\frac{96-P}{S}\right\rfloor+2.
\]

| Patch / stride | Token 수 | Overlap | 현재 patch와 직접 겹치지 않는 첫 lag | Branch 반감기 범위, 원 sample 단위 |
|---|---:|---:|---:|---:|
| 8 / 4 | 24 | 50% | 2 | 9.6–87.3 |
| 32 / 32 | 4 | 0% | 1 | 77.1–698.6 |
| 32 / 8 | 10 | 75% | 4 | 19.3–174.7 |
| 32 / 4 | 18 | 87.5% | 8 | 9.6–87.3 |
| 32 / 1 | 66 | 96.875% | 32 | 2.4–21.8 |

반감기는 다음 식으로 계산했습니다.

\[
d_{1/2}(\tau)
=
\frac{\log 0.5}{\log(1-1/\tau)}.
\]

원 sample 단위 반감기는 \(S\,d_{1/2}\)입니다.

### 이번 실험에서 가장 중요한 발견

**P32/S1은 token을 크게 늘리지만 같은 τ를 유지하면 raw-time 기준 기억 범위가 오히려 짧아집니다.**

이 설정에서는 32 token 전까지 현재 patch와 원자료가 직접 겹칩니다. 반면 가장 느린 τ=32 branch의 반감기는 21.83 token입니다.

따라서 P32/S1에서 lag 2–4 probe가 크게 개선되더라도 그것만으로 neuronal history가 좋아졌다고 해석할 수 없습니다.

[Tokenization and Architecture, Appendix B.10](https://arxiv.org/pdf/2611.31730#page=21)에서도 attention을 제거한 patch model에서 overlap에 의해 인접 patch 관련 정보가 선형적으로 복원되는 현상을 보고합니다.

추후 probe는 최소한

\[
d\ge \left\lceil \frac{P}{S}\right\rceil
\]

인 lag를 별도로 측정해야 합니다. 인위적인 padding 구간은 비교에서 분리해야 합니다.

### 꼭 넣을 대조

**순수 성능·효율 질문이라면 F와 D만으로 첫 비교가 가능합니다.**

다만 C-a·C-b와 연결하려면 다음이 필요합니다.

| 우선순위 | 대조 | 이유 |
|---|---|---|
| 필수 | 각 stride의 F, D | Tokenization 변화와 전체 구조 효과의 구분 |
| 필수 | P32/S1의 M | 긴 token sequence에서 state 전달 자체의 추가 가치 |
| 필수 | P32/S1의 homogeneous H | 여러 decay의 추가 가치 |
| 강력 권장 | P32/S4 | P8/S4와 stride를 일치시켜 물리적 decay 간격을 고정 |
| 강력 권장 | 저장된 P32/S32의 F·D | Patch 크기를 고정한 stride 변화의 기준 |
| 기전 해석 시 권장 | 물리적 decay를 맞춘 τ 대조 | Token 수와 실제 memory duration의 구분 |
| 추가 진단 | 동일 용량 head 또는 length-independent head | Flat head 크기 증가에 의한 이득 구분 |

qa18의 대상이 앞의 네 forecasting cell과 3 seed로 같다고 가정하면,

- P32/S8·S1의 F/D는 48 run입니다.
- S4까지 포함하면 72 run입니다.
- S1의 M과 H를 추가하면 24 run이 더 필요합니다.

모두 한 번에 수행할 필요는 없습니다. C-b의 가장 저렴한 첫 실험은 여전히 MIT-BIH의 저장 F를 재사용하는 방식입니다.

### 물리적 감쇠 시간 일치

기준 stride가 \(S_0\)일 때 변경한 stride \(S_1\)에서 동일한 물리 시간당 decay를 유지하려면

\[
\tau_{\rm new}
=
\frac{1}
{1-(1-1/\tau_{\rm old})^{S_1/S_0}}.
\]

기준 stride 4, τ 4/8/16/32를 사용하면 다음과 같습니다.

| Stride | 물리적 감쇠를 일치시킨 branch τ |
|---:|---|
| 8 | 2.29 / 4.27 / 8.26 / 16.25 |
| 4 | 4 / 8 / 16 / 32 |
| 1 | 14.41 / 30.46 / 62.48 / 126.49 |

이 변환은 branch의 homogeneous decay 부분을 일치시킵니다. 입력 patch의 중복, soma reset, 학습된 weighting까지 동일하게 만들지는 않습니다.

또한 ETTh2와 ETTm2는 원 sample 간 실제 시간 간격이 다르므로 dataset 간 물리적 시간 해석도 구분해야 합니다.

### 사전에 고정할 결과별 영어 문장

**결과 A — F와 D가 함께 개선**

> Denser sampling of wide patches improved forecasting in both architectures, indicating a benefit associated with tokenization. An additional contribution from neuronal state propagation was not established.

**결과 B — F의 상대 이득이 커지고 M까지 능가**

> Increasing the number of overlapping patch tokens strengthened the predictive contribution of recurrent neuronal state propagation under the tested tokenization settings.

이 경우에도 F−D와 F−M의 stride-dependent interaction을 확인해야 합니다. 한쪽에서만 판정 기준을 넘었다는 사실로 interaction을 주장하면 안 됩니다.

**결과 C — F가 동일 tokenization의 homogeneous decay까지 능가**

> At the same patch resolution and token spacing, heterogeneous neuronal decay improved forecasting over the tested homogeneous alternatives, supporting a contribution from multiple temporal integration horizons.

단일 τ 대조가 없다면 결과 C 문장은 사용할 수 없습니다.

MIT-BIH의 기존 P32/S8, P32/S4 결과는 각각 N55와 N54에서 확인했습니다. 전자는 validation +0.287%p와 energy 2.164배, 후자는 test +0.06%p와 4.207배입니다. 두 수치를 같은 평가 단계의 반복 결과처럼 합치지 않아야 합니다.

---

# 6. 확인하지 못한 것

| 항목 | 상태 |
|---|---|
| NSMT의 전체 연결과 정확히 같은 선행 연구가 전 세계에 존재하지 않는다는 주장 | **확인 못 함** |
| 시계열용 spiking Transformer 중 static simulation을 사용하는 모델의 비율 | **확인 못 함** |
| SEDformer에서 NSMT의 pre-reset soma와 완전히 동일한 readout 시점을 사용하는지 | **확인 못 함** |
| 학습된 모든 unit의 effective kernel이 단일 지수와 얼마나 다른지 | **확인 못 함** |
| 현재 설정의 matched homogeneous decay 실험 결과 | **Not run** |
| Norm-controlled history intervention에서 실제 key 순위가 달라지는지 | **Not run** |
| Analog EMA-query보다 resetting soma가 유리한지 | **Not run** |
| F와 P 또는 F와 L의 비열등성 | **Not run** |
| 구현된 streaming recurrence의 수치 동일성·latency·memory | **Not run** |
| 실제 neuromorphic hardware에서의 energy 절감 | **Not run** |
| CAP 기존 논문의 정확한 subject ID와 완전한 표준 split 재현성 | **확인 못 함** |
| DWC 동일 기록의 복수 exemplar 정답, 데이터의 상세 재사용 license | **확인 못 함** |
| 신규 후보들의 실제 서버 runtime과 peak GPU memory | **확인 못 함** |
| 각 후보가 위치·누적·내용 선택 대조를 실제로 통과하는지 | **Not run** |
| 학술 DB 전체 후보의 전수 조사 | 이번 AA 범위 밖. 후속 조사 대상 |
| qa18 결과 | **Not run** |

이번 감사에서는 지정된 Git 객체, 제공 사본, 기존 원고, 공개 논문과 공식 코드를 읽고, 데이터가 필요 없는 kernel 및 시간척도 계산만 수행했습니다. 파일 생성·수정, `ASSESMENT.md` append, 모델 학습, checkpoint 추론, 데이터 다운로드는 하지 않았습니다.

---

## 최종 감사 의견

사용자께서 결정한 Introduction의 흐름을 그대로 유지하는 데 동의합니다. 각 단계의 질문이 다음 단계의 설계로 자연스럽게 이어집니다.

제가 가장 강조할 논문의 중심 문장은 다음입니다.

> **The same patch can generate different attention queries depending on what came before it.**

그 문장을 학술적으로 완성하는 세 가지 contribution은 다음과 같습니다.

1. **Token-wise neuronal state update** — chronological patch를 따라 갱신되는 neuronal history.
2. **Multi-timescale population LIF** — 고정된 patch resolution에서 서로 다른 시간 범위의 이력을 통합하는 구조.
3. **Membrane-guided spiking attention** — 그 이력으로 형성된 pre-reset membrane이 attention query를 직접 결정하는 구조.

현재의 가장 큰 학술적 강점은 **기억의 형성부터 attention을 통한 사용까지 하나의 구체적인 계산 경로를 제시하고 그 영향이 실제 모델에서 관찰된다는 점**입니다.

가장 큰 약점은 multi-timescale의 필요성과 강한 position-aware·analog recurrent 대조 대비 이득입니다.

따라서 후속 검증의 우선순위는 다음과 같습니다.

| 순위 | 검증 | 기대하는 기여 |
|---:|---|---|
| 1 | 저장 checkpoint의 norm-controlled query intervention | C-c를 단순 구조에서 selective information access 주장으로 강화 |
| 2 | Matched homogeneous decay 5–15 run | C-b의 가장 직접적인 반론 검증 |
| 3 | Analog EMA-query 대조 | Mega와 일반 SSM 대비 spiking 고유성 검증 |
| 4 | Electric Motor Temperature·CAP·DWC 중심의 독립적인 문헌 조사 | 각각 C-b·C-a·C-c가 필요한 실제 과제 확인 |
| 5 | qa18 synchronization·patch stride | Forecasting 성능 및 tokenization 조건 개선 |

**현시점에서 세 가지 모두를 독립적인 강한 novelty로 선언하는 것은 어렵습니다.** 그러나 세 단계를 하나의 연구 주장으로 연결하고, 특히 multiple decay의 기능적 역할과 history-dependent attention weighting까지 확인한다면, 사용자가 정한 큰 줄기를 유지하면서도 상당히 매력적이고 방어 가능한 논문으로 발전시킬 수 있습니다.