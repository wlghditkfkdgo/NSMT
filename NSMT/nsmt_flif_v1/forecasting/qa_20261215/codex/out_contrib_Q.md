최종 권고는 **① direct pre-reset membrane-state querying, ② intrinsic within-window history representation, ③ competitive forecasting at low estimated synaptic cost의 세 contribution**이며, relative position bias 결과와 “memory by construction”은 ②의 finding으로 통합하는 것입니다.

세 개의 독립적인 발명을 주장하기보다, **하나의 새로운 interface를 구조·기전·성능과 비용으로 입증하는 구성**이 가장 방어력이 높습니다. 핵심 novelty는 ①에 있습니다. ③은 유망하지만 energy 집계 범위를 보강해야 합니다.

파일 생성·수정, 학습, checkpoint 추론은 하지 않았습니다. 현재 checkout은 `1ac4b8a4b`였으므로 지정하신 `6de61f99b`도 Git object로 확인했습니다. 두 commit의 수치 등록부는 같고, 후자에는 진행 중인 실험의 사전 등록이 추가되어 있습니다.

이하 Spikformer(DE)는 저장소의 **SpikeDE 기반 Leaky Integrate-and-Fire(LIF) 구현**, BN은 **Batch Normalization**입니다. MIT-BIH의 성능 차이는 모두 **macro-F1의 percentage points(%p)**입니다. 등록부의 “no clear difference”는 정해 둔 효과 크기·seed 방향 규칙의 결과이며, 통계적 동등성이나 비열등성 판정이 아닙니다.

---

**1. Membrane-state queries: a direct neuronal-state-to-attention interface — 핵심 contribution으로 확정합니다.**

**문장 (a): 강하게 쓰되 현재 방어 가능한 표현**

> **We turn accumulated neuronal state into attention control by using the pre-reset membrane potential of a token-stepped recurrent spiking pathway as the query itself, after BatchNorm alone, against spike keys and values.**

**문장 (b): 근거 범위를 명시한 표현**

> **Our model supplies the last recurrent spiking layer’s pre-reset membrane potential to attention through BatchNorm, without a separate query projection or query neuron; path-specific interventions demonstrate that earlier inputs can influence later queries and downstream predictions.**

**차이는 표현의 선택입니다.** 두 문장 모두 pre-reset readout의 정확도 우월성이나 “최초의 history-conditioned attention”을 주장하지 않습니다. 현재 문장을 쓰는 데 추가 실험은 필수적이지 않습니다. 다만 **“this interface improves prediction” 또는 “pre-reset states are superior queries”까지 올리려면 현재 근거가 부족합니다.**

구조적으로는 다음 식이 핵심입니다.

\[
q_i=\operatorname{BN}\!\left(u^{\mathrm{pre}}_i\right),
\qquad k_j,v_j\in\{0,1\}^{d}.
\]

여기서 “direct”는 **별도의 query projection과 query spiking stage가 없다는 뜻**입니다. Neocortex 내부의 학습된 변환이나 BN의 affine parameter까지 없다는 뜻은 아닙니다. 실제 구현도 query Linear와 LIF를 제거합니다. [구현](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/model.py:1073), [query 계산](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/layers.py:260)

**Novelty 문장**

> **TIM constructs history-conditioned queries through recurrent mixing of spike-query features, ST-SSA inserts representative temporal spike tokens into query–key interactions, and LRF-Dyn replaces explicit attention computation with neuronal dynamics. Our distinguishing interface retains spike-key/value attention and directly exposes the pre-reset membrane of a separate token-stepped recurrent pathway as its BatchNorm-only query.**

직접 확인한 결과, 조사 파일의 판정은 다음처럼 수정해야 합니다.

| 가까운 선행 연구 | 직접 확인한 내용 | novelty를 깎는 범위와 남는 차이 |
|---|---|---|
| **Temporal Interaction Module(TIM), IJCAI 2024** | Eq. 7의 \(Q^{TIM}_t=\alpha f(Q^{TIM}_{t-1})+(1-\alpha)Q_t\). \(f\)는 convolution | **“과거가 query를 조건화한다”는 주장은 이미 선행됩니다.** 더구나 이 혼합 query를 단순히 binary query라고 볼 수도 없습니다. 남는 차이는 외부 recurrent neuron의 실제 pre-reset state를 projection 없이 읽는 interface입니다. [원문](https://ijcai.org/proceedings/2024/0347.pdf) |
| **Neural Dynamics Self-Attention, arXiv:2603.19290** | Eq. 11에는 key–value accumulation의 membrane 비유가 있지만, 최종 **LRF-Dyn**은 Eq. 12–15의 token recurrence와 여러 dendritic timescale로 attention 계산을 대체합니다 | 조사 파일의 **“query stays a spike”를 최종 LRF-Dyn 전체의 차별점으로 쓰면 부정확합니다.** token 축 neuronal dynamics와 multi-timescale state에 대한 선행은 예상보다 강합니다. 우리 차이는 그 state로 별도의 spike-key/value attention을 **조건화한다**는 점입니다. [본문 §5.2–5.3](https://arxiv.org/html/2603.19290v1) |
| **Spatial-Temporal Spiking Self-Attention(ST-SSA), ICASSP 2025** | 원논문 초록의 검색 수록 내용에서는 representative temporal spike tokens를 query와 key 사이에 넣는다고 확인했습니다. 원문 전체는 접근하지 못했습니다 | temporal-memory attention 일반론은 선행됩니다. 다만 조사 파일의 membrane module 설명은 [TEFormer Appendix A.2](https://arxiv.org/html/2601.18274v1)의 **2차 서술**입니다. 이를 원논문에서 직접 확인한 사실처럼 인용하면 안 됩니다. [원논문 식별 정보·초록](https://xplorestaging.ieee.org/document/10890026/) |

따라서 조사 파일의 **“정확한 조합을 찾지 못했다”는 잠정 결론에는 동의**하지만, **“membrane과 attention을 연결한 최초 연구”로 확대하는 데는 반대**합니다. recurrent hidden state를 attention의 기준으로 쓰는 일반 원리도 **Dual-Stage Attention-Based Recurrent Neural Network(DA-RNN)** 등에 이미 있습니다. [DA-RNN](https://arxiv.org/abs/1704.02971)

**현재 근거**

| 근거 | 재확인한 수치 | 실제로 지지하는 범위 |
|---|---:|---|
| 전체 model − Neocortex layer 제거, query interface 유지 | **+0.6713 %p**, 3/3 seed 양수 | Neocortex 경로 전체의 기여. pre-reset readout만의 효과는 아님 |
| 과거 입력을 바꾸고 뒤 query만 전달 | 예측 변경 **77 / 70 / 57건**, seed별 분모 **28,672 평가쌍** | 과거 → 뒤 state → query → 예측이라는 계산 경로 |
| 같은 개입에서 state 전달 제거 | 뒤 표현 변화 **0** | 위 경로가 state 전달에 의존함 |
| 기준 checkpoint의 lag-2 recall | pre-reset **0.7969**, spike **0.7205** | pre-reset에서 과거 token을 선형적으로 더 잘 읽을 수 있음 |
| 9 checkpoint × 3 lag의 readout 비교 | pre-reset > spike **27/27**, post-reset > pre-reset **25/27** | 연속값 readout의 recall 이점. pre-reset의 독점적 우월성은 아님 |
| 동일 BN-only query interface에서 재학습 | spike − pre-reset **−0.0839 %p**; post-reset − pre-reset **−0.3389 %p** | 둘 다 등록된 뚜렷한 차이 기준 미충족 |
| token-mean class probe, 기준 checkpoint | spike **60.72%**, post-reset **59.58%**, pre-reset **55.37%** | 과거 복원력이 높은 표현이 class information도 항상 더 좋지는 않음 |

출처: [경로 제거 raw](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-nqu/raw.txt), [과거 개입 raw](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-causal), [readout 재학습 raw](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-rdo/raw.txt), [readout 진단](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/results/flif-v1-qa13-diag/readout-summary.md).

**수치 정정:** 제안문의 `0.721` 대신 raw 평균인 **0.7205**를 권합니다. 또한 **27/27은 독립된 27회 학습이 아니라 9 checkpoint × 3 lag**입니다.

**가장 강한 반론과 답**

> “연속값을 쓰니 과거 복원이 쉬운 것은 당연하다. 그런데 왜 그 값을 query로 써야 하며, 왜 pre-reset이어야 하는가?”

현재 답은 **“projection을 추가하지 않고 neuronal state를 attention에 노출하는 구체적인 interface를 제안했고, 이 경로가 실제 계산에 참여함을 확인했다”**입니다. **“pre-reset이 다른 readout보다 정확하다”는 답은 할 수 없습니다.** +0.6713 %p도 깊이·변환·동역학을 함께 제거한 비교이므로 interface의 독립적인 효과로 배분하면 안 됩니다.

**부풀리기 경계**

- **가능:** “the state itself becomes the query”, “projection-free query interface”, “direct neuronal-state conditioning”, “causal computational pathway”.
- **불가:** “sub-threshold query”, “lossless memory”, “pre-reset is the best readout”, “fully spike-driven communication”, “prediction changes prove useful use of the correct history”. 다른 sample의 변화량도 비슷한 logit 변화를 만들었다는 한계가 있습니다.

**가장 값싼 보강 실험**

**동일한 두 경로를 유지한 direct query coupling 대 late additive fusion**을 비교하십시오. 후자는 current-token query를 쓰고, 계산한 Neocortex state를 attention 출력에 합칩니다. width·normalization·학습 recipe를 맞추면 “state를 어디에 연결하는가”를 직접 시험할 수 있습니다.

저장된 기준 run을 활용하면 새 대조 3 seed 기준 **약 1–2 GPU-hours**, 구현·재현 확인을 포함하면 **반나절 안팎**의 어림입니다. 현재 실행 중인 실험과 겹치지 않습니다. 이 실험이 양수여야 제목의 interface가 **유용한 설계 선택**이라는 주장이 훨씬 강해집니다.

---

**2. A token-stepped spiking pathway as an intrinsic within-window history representation — 선택 5를 합쳐 확정합니다.**

여기서는 **새로운 시간 정렬 원리**보다 **제안한 interface에 공급되는 state가 어떤 표현인지**를 contribution으로 삼아야 합니다.

**문장 (a): 가장 강한 권고 표현**

> **A token-stepped, multi-timescale spiking pathway turns intrinsic neuronal dynamics into an order-sensitive history representation for parallel attention, improving MIT-BIH macro-F1 over the tested order-shuffled and token-wise repetition controls without explicit positional encoding.**

**문장 (b): 방어 범위를 더 선명하게 한 표현**

> **In the tested 11-token MIT-BIH setting, recurrent neuronal states contain linearly decodable past-token information before task training, and the trained model exceeds the order-shuffled and independent four-repeat controls by 0.673 and 0.629 macro-F1 percentage points, respectively.**

**차이는 표현의 선택입니다.** 단, (a)의 “multi-timescale”은 **구조의 속성**이지 “여러 timescale이 단일 timescale보다 우월하다”는 인과 주장으로 읽히면 안 됩니다. 현재 범위에서는 추가 근거 없이 사용할 수 있지만, **“task-useful memory beyond positional information”으로 확대하려면 bias를 제공한 대조에서도 이득이 남아야 합니다.** 그 부분은 진행 중인 실험에 달려 있습니다.

**Novelty 문장**

> **SpikeGPT already advances spiking computation along the token sequence, DH-SNN establishes multi-timescale dendritic dynamics, and R-Transformer combines recurrence with attention without positional embeddings. Our contribution is the integration and mechanistic characterization of a token-stepped population-neuron history pathway that supplies membrane-state queries to a separate parallel attention pathway.**

이 세 선행은 각각 직접 확인했습니다. [SpikeGPT](https://arxiv.org/html/2302.13939v4), [Temporal dendritic heterogeneity 연구](https://pmc.ncbi.nlm.nih.gov/articles/PMC10766638/), [R-Transformer](https://arxiv.org/abs/1907.05572). **SeqSNN도 데이터 시간과 neuron 시간을 정렬하고 Spike-RNN state를 데이터 step 사이에 유지하므로**, 조사 파일의 “원리는 선행됨” 판정에 동의합니다. [SeqSNN §3.2–3.3](https://arxiv.org/html/2402.01533v1)

따라서 **“neuron time = token index”와 “memory exists before task training”을 각각 별도 novelty로 세는 것은 권하지 않습니다.** 원래 NSMT의 token 정렬 구조도 이어받았으므로, 이번 논문에서는 interface와 그 기전 설명에 무게를 두는 편이 좋습니다.

**현재 근거**

| 근거 | 재확인한 수치 | 해석·제한 |
|---|---:|---|
| 전체 − 순서 섞기 재학습 | **+0.6733 %p**, 3/3 양수 | 올바른 순서로 진행하는 경로의 이득 |
| 전체 − token별 독립 4회 반복 | **+0.6295 %p**, energy **0.8031배** | 해당 반복 대조보다 좋은 성능·비용 조합 |
| 전체 − state 전달 없는 재학습 | **+0.3533 %p** | 가장 직접적인 memory 대조의 차이는 등록 문턱 미충족 |
| 학습 전 state의 lag 2/3/4 recall \(R^2\) | **0.7171 / 0.6996 / 0.6827** | task training 이전에도 history가 표현에 존재 |
| 같은 초기 weight에서 state 전달 제거 | **0.3953 / 0.2333 / 0.1498** | 위 recall의 상당 부분이 recurrence에서 발생 |
| 학습 후 state의 lag 2/3/4 recall | **0.7969 / 0.7765 / 0.7714** | 학습 후에도 history가 보존됨 |
| lag 10 recall | state **0.8973**, current token **0.0366** | 11-token window의 첫 token을 마지막 위치에서 복원한 결과 |
| branch τ 절반으로 변경 | MIT-BIH **−0.1323 %p**; ETT 상대 MSE **+0.179%** | 두 설정 사이 뚜렷한 차이를 확인하지 못함 |

출처: [순서·기억 대조](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-ctl/raw.txt), [반복 대조](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-kdabl/raw.txt), [recall raw](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-probec/p-shard0of1.jsonl), [τ 변경 raw](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-tauh/raw.txt), [등록부 N42·N49·N53](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md:363).

**가장 강한 반론과 답**

> “원래 recurrent neuron은 과거를 담는다. 높은 recall은 heartbeat 정렬·자기상관·padding 때문일 수 있고, 정확도 이득도 기억만의 효과가 아니다.”

맞는 지적입니다. 위치별 probe와 같은 weight의 state-off 대조는 단순 상관 설명을 상당히 줄이지만, **일반적인 memory capacity나 long-range reasoning을 증명하지는 않습니다.** 특히 lag 10은 대상 위치가 하나뿐이므로 lag 2–4의 평균과 직접 비교해 “더 오래된 과거를 더 잘 기억한다”고 해석하면 안 됩니다.

또한 “학습 전” 대조에서도 **BN 통계는 재측정했고 probe는 학습했습니다.** “학습 없는 기억 표현”은 가능하지만 “학습 없이 과거를 복원했다”는 표현은 부정확합니다. τ 절반 실험 역시 **그 두 설정의 결과**이며, τ 불변성이나 multi-timescale의 필요성을 입증하지 않습니다.

**부풀리기 경계**

- **가능:** “built-in history representation”, “memory by construction”, “order-sensitive neuronal pathway”, “within-window memory”, 명시된 대조 대비 **19.7% 낮은 estimated synaptic energy**.
- **불가:** “first token-aligned SNN”, “long-term memory capacity”, “memory necessarily improves accuracy”, “multi-timescale dynamics are essential”, “all spiking Transformers merely repeat inputs”.
- **현재 구현에 `linear-time` 사용 불가:** population LIF 적분은 매 step 과거 증분을 다시 합산합니다. 동등한 선형 recurrence를 만들 수 있다는 사실과 현재 실행 비용은 다릅니다. [적분 구현](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/neurons.py:524)

**가장 값싼 보강 실험**

**token당 4회 반복하되 token 사이 state를 유지하는 대조**를 추가하십시오. 지금의 독립 반복은 반복 횟수와 state 전달을 동시에 바꿉니다. 새 대조에서는 branch의 token당 누적 decay와 입력 구동 크기를 맞춰, **한 번 진행하는 방식의 이점인지 state를 전달하는 이점인지**를 분리해야 합니다.

새 대조 3 seed는 현재 기록을 기준으로 **약 2–3 GPU-hours**의 어림입니다. bias를 켠 gap이 유지되면 그 조건을 우선하고, 사라지면 결과를 positional information을 넘어서는 memory 효과로 설명하지 않아야 합니다.

---

제안하신 **3번은 ② 아래의 finding으로 두겠습니다.** 현재 상태에서 네 번째 contribution으로 올리면 방어해야 할 범위가 근거보다 크게 늘어납니다.

**강한 문장 (a), 현재 사용 비권고**

> **Neuronal dynamics provide an implicit positional code that makes explicit relative position bias redundant.**

이는 **표현의 선택이 아니라 근거 없는 확대**입니다.

**현재 권고 문장 (b)**

> **On 11-token MIT-BIH, adding the tested relative position bias changes the full model’s mean macro-F1 by −0.025 percentage points, while improving the memoryless, recurrent-layer-removed, and Spikformer controls; this interaction is consistent with partially overlapping task benefits.**

| model | Bias 없음 | Bias 있음 | 켬 − 끔, %p |
|---|---:|---:|---:|
| 기준 model | 91.7133 | 91.6879 | **−0.0254** |
| state 전달 없음 | 91.3600 | 91.8431 | **+0.4832** |
| Neocortex layer 제거 | 91.0420 | 91.6073 | **+0.5653** |
| Spikformer(DE) | 91.2004 | 92.0938 | **+0.8935** |

[Bias 경로별 raw](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-pe1/raw.txt), [Spikformer(DE) bias raw](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-pe1sf/raw.txt)

판정의 핵심은 네 가지입니다.

1. **강한 baseline이 실제로 더 높습니다.** bias 있는 Spikformer(DE)는 기준보다 **+0.3805 %p**, bias 있는 전체 model보다 **+0.4060 %p** 높습니다. 두 비교 모두 세 seed에서 같은 방향입니다. 이를 본문 비교표에서 빼면 PE 없는 대조만 선택했다는 반론을 피하기 어렵습니다.
2. **recurrence와 bias의 역할이 동일하다고 증명하지 않았습니다.** Neocortex 제거 gap은 bias 없음 **+0.6713**에서 있음 **+0.0806 %p**로 줄지만, 이 interaction은 seed 42의 영향이 큽니다.
3. **추가 학습 이득이 없다는 것과 학습된 bias를 사용하지 않는다는 것은 다릅니다.** bias를 켜서 학습한 전체 model에서 평가 시 bias를 제거하면 macro-F1이 평균 **10.16 %p** 하락합니다. “bias adds nothing”은 이 차이를 가립니다. [등록부 N51](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md:372)
4. **반례 문헌은 일반화를 막습니다.** Central Pattern Generator-based Positional Encoding(CPG-PE)은 Spike-RNN의 평균 \(R^2\)를 **0.768→0.773**으로 높였고, SpikeSCR의 Rotary Positional Embedding(RoPE)은 SHD accuracy를 **93.69→95.70%**로 높였습니다. 다만 이들은 지금 시험한 learned relative bias와 동일한 encoding은 아니므로, **좁은 MIT-BIH 관찰 자체의 반증은 아닙니다.** [CPG-PE Table 1](https://arxiv.org/html/2405.14362v1), [SpikeSCR Table 2](https://arxiv.org/html/2412.12858v1)

**Finding의 novelty 문장**

> **R-Transformer already demonstrates recurrence-based sequence modeling without positional embeddings, whereas CPG-PE and SpikeSCR show that explicit positional signals can still benefit spiking models. Our narrower observation is an architecture-by-bias interaction on MIT-BIH, rather than a general replacement principle.**

독립 contribution으로 승격하려면 최소한 **다른 고정 dataset에서 interaction을 재현하고, “실질적 추가 이득 없음”의 equivalence margin을 미리 정해 평가**해야 합니다. 그래도 보편적인 redundancy 문장까지 성립하지는 않습니다. 현재 진행 중인 seed 확장만으로는 이 일반화 문제를 해결하지 못합니다.

---

**3. Competitive long-horizon forecasting at low estimated synaptic cost — 범위를 명시하여 확정합니다.**

먼저 비교 대상 이름을 고쳐야 합니다. **SpikF는 Spiking Fourier Network이며 attention-free model입니다.** `2.22%`의 비교 대상을 “the spiking Transformer baseline”이라고 부르면 틀립니다. [SpikF 공식 논문](https://proceedings.mlr.press/v267/wu25m.html)

**문장 (a): 강한 권고 표현**

> **Across 16 ETT dataset–horizon settings, membrane-conditioned spiking attention achieves competitive forecasting accuracy at approximately 2.22% of SpikF’s estimated synaptic-operation energy under the archived accounting.**

**문장 (b): 출처와 지표를 명시한 표현**

> **Across 48 runs on 16 ETT settings, our model averages 0.36817 MSE and 0.38038 MAE, compared with SpikF’s published 0.37000 and 0.38188; separately archived synaptic-operation estimates average 20.13 and 907.99 μJ, respectively.**

여기서 ETT는 **Electricity Transformer Temperature**, MSE는 **Mean Squared Error**, MAE는 **Mean Absolute Error**입니다.

**차이는 조건을 유지하면 표현의 선택입니다.** `estimated`, `synaptic-operation`, `archived accounting`을 지우고 실제 시스템 energy 효율로 읽히게 만들면 근거 없는 확대가 됩니다.

**Novelty 문장**

> **SeqSNN establishes low-energy spiking forecasting, SpikF uses attention-free Fourier processing, and SpikySpace uses a spiking state-space scan. Our contribution is the reported accuracy–cost operating point of membrane-conditioned spiking attention on ETT.**

저에너지 forecasting 자체는 새 목표가 아닙니다. 따라서 “strongest published baseline”이나 최신 방법 전체에 대한 우월성은 현재 비교표로 주장할 수 없습니다. [SeqSNN](https://proceedings.mlr.press/v235/lv24d.html), [SpikF](https://proceedings.mlr.press/v267/wu25m.html), [SpikySpace](https://arxiv.org/html/2601.02411v1)

**현재 근거**

| 항목 | 재확인한 결과 | 해석 |
|---|---:|---|
| 기준 model 평가량 | **16 설정 × 3 seed = 48 run** | 4 dataset × 4 horizon |
| 평균 MSE | **0.368168625 vs 0.370000** | SpikF 공개 표 대비 약 **0.495%** 낮음 |
| 평균 MAE | **0.380384083 vs 0.381875** | 약 **0.390%** 낮음 |
| MSE가 낮은 설정 | **10/16** | 전 설정 우월성은 아님 |
| 평균 synaptic-operation estimate | **20.1336 vs 약 907.99 μJ** | 비율 **약 0.02217** |
| 같은 틀의 Spikformer(DE), ETT 입력 96·H720 | energy 비율 **약 0.999배** | 45배 차이를 membrane 경로만의 효과로 돌릴 수 없음 |

우리 수치는 [H96 raw](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/results/flif-v1-ett-hdrop0.1h96/raw.txt), [H192·336 raw](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/results/flif-v1-ett-hd01-mid/raw.txt), [H720 raw](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/results/flif-v1-ett-hdrop0.1/raw.txt)에서 재계산했습니다. baseline 표와 집계는 [16-setting summary](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/results/flif-v1-ett-hd01-summary.md)입니다.

**이번 감사에서 추가로 확인한 중요한 한계**

**SpikF의 정확도와 energy는 같은 종류의 출처가 아닙니다.**

- 정확도는 **논문 Table 12의 값**입니다.
- energy는 저장소에서 **SpikF 구현에 syops를 적용한 추정치**입니다.
- H720의 네 설정은 학습된 checkpoint를 사용했습니다.
- 나머지 **12/16 설정은 H720 checkpoint를 재사용하고 출력 Linear의 크기를 해당 horizon으로 바꿨습니다.** 그 출력층은 random weight이며 정확도는 보고하지 않았습니다.

다만 출력층의 dense 연산 수는 weight 값에 의존하지 않으므로 **이 추정이 무효라는 뜻은 아닙니다.** encoder 발화율은 H720 학습값을 사용했다는 조건을 밝혀야 합니다. 1차 답변의 “SpikF’s reported energy”도 **“archived operation-based estimate for the SpikF implementation”**로 고치는 것이 정확합니다. [계측 script의 설명](/home/yschoi/CLS_spiking_transformer/wt-flif-pop-v3/NSMT/cinc_mixer_v1/results/ett-full16-20261124/count_spikf16.py:1), [원시 energy CSV 예시](/home/yschoi/CLS_spiking_transformer/wt-flif-pop-v3/NSMT/cinc_mixer_v1/results/ett-full16-20261124/spikf16/spikf_syops_ETTh1.csv)

**가장 강한 반론과 답**

> “정확도는 문헌값, energy는 별도 구현 추정이며, 두 model의 크기·집계 범위도 다르다. 45배 차이가 제안 기법의 효과인가?”

현재 답은 **“모델 전체의 기록된 성능·비용 조합이며, membrane query만으로 얻은 45배 절감은 아니다”**입니다. 작은 정확도 차이에는 문헌값 비교와 test를 본 dropout 선택이라는 한계도 있습니다. 따라서 중심 표현은 **competitive accuracy**여야 합니다.

**부풀리기 경계**

- **가능:** `approximately 2.2%`, `about 45-fold lower estimated synaptic-operation energy`, `competitive long-horizon forecasting`—모두 비교 대상과 집계 조건을 붙인 경우.
- **불가:** 실제 전력 **98% 감소**, **45배 빠름**, 전체 시스템 energy **45배 절감**, 세 과제 모두 효율 우위, membrane query가 절감 전부를 만들었다는 설명.
- **불가:** 16개 독립 dataset이라고 서술하거나, 16개 학습된 SpikF checkpoint와 동일 조건으로 비교했다고 서술하는 것.

**가장 값싼 보강 실험**

**학습된 SpikF H720 checkpoint가 있는 ETT 설정 하나에서 두 model을 같은 연산 포함 범위로 재계측**하십시오. attention matrix operations, 실제 population-state 갱신, normalization과 출력층을 포함하고, ideal event-driven estimate와 현재 GPU latency·memory를 분리해 보고하는 것이 좋습니다.

재학습 없이 **1 GPU-hour 이내의 측정 + 계측 구현 반나절 정도**를 예상합니다. 이는 현재 진행 중인 실험과 겹치지 않습니다. 우선 한 설정에서 누락 항목과 주요 비용 원인을 확인한 뒤 16 설정으로 넓히면 됩니다. 이 검증 전에는 (a)의 집계 조건을 삭제하지 마십시오.

---

**제목은 interface를 앞세우겠습니다.**

1. **Membrane-State Queries for Spiking Attention in Time-Series Learning**
2. **From Neuronal State to Attention: A Spiking Memory Transformer for Time Series**

`Positional-Encoding-Free`, `Linear-Time`, `Long-Term Memory`를 제목의 중심에 놓는 것은 현재 근거보다 강합니다.

**Abstract contribution 단락 — 현재 결과만 반영한 6문장**

> We introduce a membrane-state query interface that uses the pre-reset potential of a recurrent spiking pathway, after batch normalization alone, to query spike keys and values without a separate query projection or query neuron. The pathway advances once per input token and provides an order-sensitive, multi-timescale representation of within-window history. Frozen-state probes reveal decodable past-token information before task training, while path-specific interventions establish a computational route from earlier inputs to later queries and predictions. On 11-token MIT-BIH without explicit positional bias, the model improves macro-F1 by 0.673 and 0.629 percentage points over order-shuffled and independent four-repeat controls, respectively, using 19.7% less estimated synaptic energy than the latter. Across 16 ETT settings and three seeds, it achieves mean MSE and MAE of 0.3682 and 0.3804, competitive with SpikF’s published 0.3700 and 0.3819. Under the archived synaptic-operation accounting, its mean estimated energy is 20.13 μJ, approximately 2.22% of the corresponding SpikF estimate.

본문에서는 바로 이어지는 efficiency 설명에 **SpikF의 horizon별 계측 방식**을 밝혀야 합니다. abstract에 bias finding을 억지로 넣지 않는 편이 세 축을 더 선명하게 만듭니다.

---

**요청 2와 연결하면, dual resolution의 성공은 ②를 가장 크게 강화하고 ①의 적용 원리를 넓힙니다.**

**11 token 자체는 contribution과 모순되지 않습니다.** 현재 약점은 token 개수보다 **넓은 patch가 이미 제공하는 국소 문맥을 넘어 state가 무엇을 더 제공하는지 불명확하다는 것**입니다.

hippocampus의 11 token을 유지하면서 Neocortex만 촘촘히 진행하고 coarse endpoint의 membrane을 읽는다면, 설계 문장은 다음처럼 바뀝니다.

> **We decouple neuronal integration resolution from attention-token granularity by reading a finely stepped recurrent membrane only at coarse token boundaries to form queries for spike-key/value attention.**

| 주장 | dual resolution 성공 시 강화되는 부분 | 성공을 인정하기 위한 조건 |
|---|---|---|
| **① Membrane-state interface** | query가 같은 해상도의 두 경로를 잇는 역할을 넘어, 서로 다른 시간 해상도를 연결하는 interface가 됨 | endpoint alignment가 정확하고, 성능 이득이 direct query coupling을 통해 전달됨 |
| **② Intrinsic history representation** | “attention token당 한 step”에서 **fine integration과 sparse readout**이라는 더 일반적인 설계로 발전 | 현재 coarse patch의 32-sample 문맥만 처리하는 대조보다도 이겨야 함 |
| **③ Efficiency** | attention token 수를 늘리지 않고 fine temporal processing을 추가하는 비용·정확도 조합 | 실제 총비용과 정확도를 다시 측정. 기존 ETT의 2.22%를 새 model에 그대로 붙일 수 없음 |
| **Bias finding** | bias를 제공한 상태에서도 fine-state history의 추가 이득을 보일 가능성 | bias 있는 memoryless·patch-local-history 대조 및 Spikformer(DE)와 비교 |

가장 중요한 대조는 **현재 coarse token의 32-sample 구간만 fine step으로 읽고 그 이전 state를 버리는 model**입니다. 단순 memoryless fine-token 대조만 이기면, 넓은 patch의 내용을 작은 조각에서 재구성한 효과일 수 있습니다.

**“neuron time과 attention token 수를 분리한다” 자체는 독립적인 최초성 주장이 되기 어렵습니다.** TIM 계열부터 neuron timestep과 spatial token 축은 구별되어 있고, SeqSNN은 데이터 step당 여러 neuron step을 둡니다. 서로 다른 temporal resolution의 경로도 SlowFast에 선례가 있습니다. [TIM](https://arxiv.org/html/2401.11687v2), [SeqSNN](https://arxiv.org/html/2402.01533v1), [SlowFast](https://arxiv.org/abs/1812.03982)

**성공 후 사용할 novelty 문장**

> **Prior spiking models distinguish neuronal time from token axes, and multirate architectures process inputs at different temporal resolutions. Our design specifically samples the pre-reset membrane of a fine-resolution recurrent spiking stream at coarse token endpoints and uses these samples directly as queries for coarse spike-key/value attention.**

이는 유망한 **구체적인 조합의 novelty**입니다. 이번 확인만으로 그 조합의 최초성을 확정할 수는 없습니다.

또한 fine stride를 줄이고 τ를 그대로 두면 **raw-sample 단위의 decay timescale도 바뀝니다.** 따라서 성공 원인을 “더 많은 step”으로만 설명하지 않도록 같은 물리적 decay를 유지하는 설정을 구분해야 합니다. 현재의 과거 재합산 구현에서는 Neocortex 비용도 단순 선형 증가로 보장되지 않습니다.

---

**지금 도는 실험 결과에 따라 바뀌는 부분은 다음과 같습니다.**

- **5 seed에서도 기존 gap이 유지되는 경우:** ① 경로 전체의 기여와 ② 명시된 대조 대비 이득을 강화할 수 있습니다. 사라지면 해당 성능 문장은 낮춰야 하지만, interface의 존재와 이미 확인한 계산 경로가 사라지는 것은 아닙니다. 새 두 seed의 결과는 따로 보여야 합니다.
- **bias를 켜도 순서·반복 gap이 유지되는 경우:** ②를 **“history/order benefits beyond the tested relative bias”**로 확장할 근거가 생깁니다. gap이 사라지면 **대체 가능한 order cue라는 해석**이 강해지고, 독자적인 task-useful memory 주장은 약해집니다.
- **24-token 실험에서 memoryless 대비 이득이 남는 경우:** 짧은 token 조건의 memory 가설이 강화됩니다. 다만 이번 단계는 **validation 기반 후보 선별**이므로, 고정된 후속 test 평가 전에는 논문의 확정 성능 근거로 승격하지 않습니다.
- **Neocortex 제거 대비만 이기고 memoryless 대비는 못 이기는 경우:** 추가 변환·깊이·query 경로의 기여는 가능하지만, token 사이 기억의 정확도 기여는 여전히 미확립입니다.
- **같은 token의 bias 있는 Spikformer(DE)가 계속 더 높은 경우:** 전체 model의 정확도 우월성은 주장하지 않습니다. 그 결과를 본문 표에 유지하면서 interface·기전·비용의 제한된 장점을 설명해야 합니다.
- **짧은 token에서 memory gap은 커지지만 절대 성능이 떨어지는 경우:** dual resolution을 시험할 이유가 강해집니다. 이것이 dual resolution의 성공 근거는 아닙니다.
- **ETT의 2.22% 주장:** 이번 MIT-BIH 실험으로 강화되지 않습니다. 새로 확인한 energy provenance와 집계 범위의 한계는 **3차 논의를 기다리지 않고 지금 문장에 반영해야 합니다.**