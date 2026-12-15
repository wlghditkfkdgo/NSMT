권고는 **① Direct pre-reset membrane-state querying, ② Intrinsic within-window history representation, ③ Decoupling sequence integration from repeated spike simulation**의 세 축이며, 기존의 낮은 forecasting energy는 ③의 보조 결과로 내리는 것입니다.

먼저 동의하지 않는 점과 나쁜 소식부터 적겠습니다.

- **“Fast spikes, slow trends”를 실제 기능 분담으로 주장하는 데는 동의하지 않습니다.** 지금 입증한 것은 두 경로가 **서로 다른 computational time axes**를 사용한다는 것입니다. Hippocampus의 transient-event specialization, Neocortex의 low-frequency trend specialization, 서로 다른 learning timescales는 입증하지 않았습니다.
- **Population neuron을 독립적인 세 번째 발명으로 올리는 것도 권하지 않습니다.** Heterogeneous time constants, dendrite–soma 구조, membrane shortcut에는 각각 선행이 있습니다. 높은 recall \(R^2\)는 이 설계가 history를 담는다는 근거이지, 네 time constants가 필요하거나 새로운 neuron 원리라는 근거가 아닙니다.
- **현재 자료에는 세 개의 독립적으로 강한 novelty가 없습니다.** 대신 하나의 구체적인 설계 원리를 **interface–representation–computational organization**의 세 면으로 설명할 수 있습니다. ①조차 다른 coupling 방식보다 유용하다는 핵심 비교는 아직 없습니다.
- **qa15의 불리한 결과는 이야기의 중심에 남아야 합니다.** Bias를 켠 11-token 설정에서는 다섯 gap 모두 `not shown`이고, bias를 끈 order-shuffled gap도 5 seed에서 **+0.434 %p**로 문턱을 넘지 못했습니다. 이름을 바꾸어 이 한계를 숨길 수는 없습니다.
- 세 과제에서 실행된다는 사실을 **task-general advantage**로 확대하면 안 됩니다. 특히 anomaly detection에서는 구조의 이점이 확인되지 않았습니다.

이하 LIF는 **Leaky Integrate-and-Fire**, SNN은 **Spiking Neural Network**, BN은 **Batch Normalization**, ETT는 **Electricity Transformer Temperature**, SpikF는 **Spiking Fourier Network**입니다. Spikformer(DE)는 저장소의 **SpikeDE LIF 기반 Spikformer-style baseline**입니다. `rd_pop_lif_memd`는 **population LIF + membrane shortcut + direct pre-reset membrane query**인 기준 model을 뜻합니다.

HEAD `9cea663ae`에서 코드·등록부·로그를 확인했고, qa15의 주요 비교와 ETT 48 run 평균은 raw에서 다시 계산했습니다. 파일 생성·수정, 학습, checkpoint 추론은 하지 않았습니다. 아래 `shown`은 등록된 효과 크기·seed 방향 기준이며, 통계적 유의성이나 동등성 판정이 아닙니다.

---

**1. 세 번째 축의 최종 선택**

**(i)와 (ii)를 합치되, 중심을 “두 timescale”에서 “sequence integration과 repeated spike simulation의 분리 및 state 재사용”으로 옮기겠습니다.**

핵심은 단순히 \(T=N\)이 아닙니다.

> **A token-stepped membrane trajectory is computed once and reused to condition repeated spiking attention.**

이 문장은 ①의 *어떻게 연결하는가*, ②의 *무엇이 담기는가*와 다른 질문인 **어디에 반복 계산을 배분하는가**에 답합니다.

| 후보 | 가까운 선행 2–3개와 남는 차이 | 재확인한 근거 | 가장 강한 리뷰어 반론 | 허용되는 강조와 판정 |
|---|---|---|---|---|
| **(i) Two uses of spiking time** | **SpikeGPT**의 token–neuron time 정렬, **TIM**의 history-conditioned query, **SpikeSTAG**의 recurrent/attention 결합이 가깝습니다. 남는 차이는 *token-stepped neuronal membrane을 별도 attention 경로의 반복 step 전체에 query로 공유*하는 구체적 구성입니다. | \(T_h=4\), Neocortex \(T=N\); query BN을 한 번 계산한 뒤 반복 step에 `expand`; N57의 반복 대조 | “이미 알려진 recurrence+attention을 생물학적 이름으로 포장했다.” | **“Distinct computational time axes”**까지. **“Fast-event/slow-trend specialization”**은 불가. **③의 골격으로 채택.** |
| **(ii) One step per token** | **SpikeGPT**, **SeqSNN**이 이미 sequence progression을 neuronal time과 연결합니다. 우리 차이는 이를 별도 membrane-query 경로에 배치한 것입니다. | 독립 4회 반복 대비 **+0.54944 %p**, synaptic energy **0.80053배**, bias off·5 seed | “반복 횟수와 token 간 state 전달을 동시에 바꿨다. 무엇의 이득인가?” | **“Lower estimated cost than the tested independent-repetition control.”** 가능. *One step is intrinsically superior*는 불가. **독립 축으로는 약함.** |
| **(iii) Multi-timescale population LIF** | **DH-SNN**의 dendritic timescales, **TS-LIF**의 compartmental temporal processing, **Spike-driven Transformer**의 membrane shortcut이 선행합니다. 고정 branch bank와 direct query 배치가 남습니다. | 학습 전 recall \(R^2\) **0.717/0.700/0.683**, state-off **0.395/0.233/0.150**; τ 절반의 정확도 차이 미확인 | “History는 recurrence의 당연한 성질이며 heterogeneous τ의 필요성은 검증하지 않았다.” | **“A fixed multi-timescale history substrate.”** 가능. *Novel neuron principle*, *essential timescale diversity*는 불가. **②의 구현 근거로 통합.** |
| **(iv) Task generality + efficiency** | **SeqSNN**, **SpikF**, **SpikeSTAG**도 효율적인 시계열 SNN을 제시합니다. 세 task에 같은 backbone을 적용한 범위는 있으나 고유 원리는 약합니다. | ETT **0.368169/0.380384** MSE/MAE; anomaly detection의 AUC-PR **21.05 vs 21.09** | “여러 task에서 돌았다는 것과 여러 task에서 유리하다는 것은 다르다.” | **“Applicable across task families.”**까지. **③으로 비권고.** |
| **(v) Mechanistic findings** | **R-Transformer**는 recurrence에 의한 순서 표현, **TIM**은 history-conditioned attention, **DH-SNN**은 neuronal temporal memory를 이미 다룹니다. 우리 차이는 해당 membrane interface에서 representation·prediction·accuracy가 어디까지 연결되는지입니다. | N42 recall, N48 과거→뒤 query 개입, N50 readout별 decodability, N57 bias interaction | “당연한 recurrence 특성을 상세히 측정했을 뿐이다. 유용성이 어디 있는가?” | **“History availability and predictive benefit are distinct.”**는 empirical finding으로 가능. **②를 풍부하게 하되 별도 세 번째 축으로 세지 않음.** |
| **(vi) 다음 실험으로 생길 축** | **TIM**, **SpikeSTAG**, **R-Transformer**와 비교할 실제 쟁점은 *pre-attention state conditioning의 이점*과 *position 이상의 content-dependent history*입니다. | Direct–late fusion, position-only 대조, 새 task: **not run** | “현재 결과가 아닌 기대를 contribution으로 썼다.” | 성공하면 ①·②를 크게 강화. **현재 contribution으로 선취 불가.** |
| **추가 후보: Shared membrane conditioning across simulation steps** | **TIM**은 step별 query history를 갱신하고, **SeqSNN**은 data step을 여러 spike step에 대응시키며, **SpikeGPT**는 token progression 자체로 계산합니다. 우리는 별도 neuronal trajectory를 반복 attention에 공유합니다. | 코드상 재사용 + 반복 대조 대비 energy 절감이 **bias off 19.95%, on 21.12%** 모두 유지 | “재사용은 구현 선택이며, 효율적인 recurrent 대조와 비교하지 않았다.” | **“Decoupled sequence integration and spike simulation.”**을 구조 contribution으로, 비용을 해당 대조의 결과로 제시. **최종 ③으로 채택.** |

선행의 확인 수준도 구분해야 합니다.

- **직접 본문 확인:** [SpikeGPT의 sequence–neuron time 정렬](https://arxiv.org/html/2302.13939v5), [TIM의 convolutional query recurrence](https://arxiv.org/html/2401.11687v2), [SeqSNN의 temporal alignment](https://arxiv.org/html/2402.01533v1), [DH-SNN의 dendritic dynamics](https://pmc.ncbi.nlm.nih.gov/articles/PMC10766638/), [SpikeSTAG v1의 recurrent/attention gated fusion](https://arxiv.org/html/2508.02069v1). 이들은 넓은 원리의 신규성을 제한하지만, 현재의 **BN-only pre-reset query와 반복 step 간 공유**를 그대로 제시한 선행으로 확인되지는 않았습니다.
- **직접 확인한 추가 제한:** [TS-LIF](https://arxiv.org/html/2503.05108v1)는 이미 compartment별 temporal/frequency processing을 주장하며, [Spike-driven Transformer](https://arxiv.org/html/2307.01694v1)는 membrane shortcut을 제시합니다. 따라서 이를 각각 새 발명처럼 세면 안 됩니다.
- **기존 조사에 없던 중요한 선행:** *A dual-time-scale cooperative memory mechanism for spiking neural networks*는 fast/slow reservoir, cross-modulation, temporal attention pooling을 제시합니다. **2026-10-05 online publication, 2027년 권호**로 확인되며, 이번에는 초록까지만 확인했습니다. 따라서 넓은 **“fast–slow cooperative memory”** 주장은 특히 피해야 합니다. 정확한 구조 중복 여부는 전문 확인이 남습니다. [PubMed 초록](https://pubmed.ncbi.nlm.nih.gov/42832900/)

①의 가장 가까운 반론은 여전히 TIM입니다. 차이는 *history-conditioned query를 처음 만들었다*가 아니라 다음처럼 좁혀야 합니다.

> **We expose a token-stepped neuron’s pre-reset membrane directly as the query, through normalization alone, instead of constructing temporal queries through an additional projection or convolutional recurrence.**

본인 미출판 preprint의 dual-path 골격은 최종 논문의 contribution에 포함할 수 있습니다. 다만 이번 개정 과정에서 새로 발명한 요소와 구분해서 설명해야 합니다.

**왜 기존 ③보다 나은가:** SpikF와의 큰 energy 차이보다, **같은 계열의 구조 대조에서 어떤 계산을 생략·공유하며 비용이 어떻게 달라지는지**가 설계 원리와 더 직접 연결됩니다. 그래도 이것은 새로운 asymptotic complexity 결과가 아니라 **architecture contribution + 제한된 accuracy–cost evidence**입니다.

---

**2. 세 축을 잇는 narrative arc**

**Problem.** 반복 simulation을 사용하는 spiking attention에서 **simulation time**과 **sequence time**은 다른 축입니다. 전자는 같은 입력으로 spike dynamics를 여러 번 진행시키고, 후자는 새 token이 들어오며 history가 바뀌는 축입니다. 기존 연구가 temporal information을 전혀 다루지 않았다고 주장할 수는 없습니다. 논문의 문제는 더 구체적으로 잡아야 합니다: **“How should intrinsic neuronal state condition attention when sequence progression and spike simulation are separate computational axes?”** TIM과 recurrent–attention 계열이 이미 다루는 문제 위에서, neuronal state의 구체적인 접근 방식과 계산 배분을 질문하는 것입니다. [TIM](https://arxiv.org/html/2401.11687v2), [R-Transformer](https://arxiv.org/abs/1907.05572)

**Insight.** Neuronal state를 마지막에 더할 feature로만 볼 필요는 없습니다. 누적된 membrane이 **어떤 spike content를 읽을지 결정하는 query**가 될 수 있습니다. 이때 history를 만드는 계산은 sequence progression에 맡기고, spike attention의 반복 simulation에는 이미 만들어진 trajectory를 공유할 수 있습니다. 논문의 중심 문장은 **“Intrinsic neuronal state can serve as attention control.”**입니다. *Memory exists*보다 구체적이고, *memory is always necessary*보다 방어 가능합니다.

**Mechanism.** ②의 population LIF 경로가 token별 state trajectory를 만들고, ①의 interface가 마지막 soma의 pre-reset membrane을 BN만 거쳐 query로 노출하며, ③의 계산 구성은 이 trajectory를 \(T_h=4\) attention step에 공유합니다. 즉 **representation → interface → computational reuse**가 하나로 이어집니다. Attention block \(\ell\)에서 \(q_n^{(\ell)}=\mathrm{BN}_{\ell}(m_n^{\mathrm{pre}})\)이고, 이 query는 simulation step마다 동일하며 spike keys/values는 step별로 달라질 수 있습니다. 이는 [query 계산·공유 코드](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/layers.py:260)와 [token별 반복 대조 구현](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/model.py:1475)에서 확인됩니다.

**Evidence.** ①은 **별도 query projection/neuron이 없는 실제 구현**, **과거 입력 변화가 뒤 query와 prediction에 전달되는 N48**, **continuous membrane의 높은 history decodability인 N50**으로 받칩니다. ②는 **학습 전에도 존재하는 recall**, **같은 weight의 state-off에서 사라지는 상당 부분**, **ETT의 test-time order/state perturbation 민감도**로 받칩니다. ③은 **독립 반복 대조 대비 bias-off +0.549 %p·19.95% 낮은 synaptic estimate**, **bias-on에서도 유지되는 21.12% 비용 차이**, **기준 3-seed model에서 약 10.8%인 Neocortex synaptic 몫**으로 받칩니다. ETT의 경쟁력 있는 forecasting 결과는 이 설계가 분석용 장난감에 그치지 않는다는 보조 근거입니다.

**Honest boundary.** 이 근거는 **within-window history representation과 computational influence**를 보여 주지만, **유용한 history의 보편적 필요성**을 보여 주지는 않습니다. Bias-on 11-token 결과에서는 정확도 우위가 확인되지 않았고, pre-reset이 최적 readout이라는 근거도 없습니다. Window 간 memory, 실제 fast/slow functional specialization, online causal streaming, hardware energy 우위도 주장하지 않습니다. 특히 현재 population 적분 구현은 과거 증분을 재합산하므로 **“single pass over token positions”와 “linear-time implementation”을 구분**해야 합니다. [실제 적분 코드](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/neurons.py:524)

---

**3. 각 축의 최종 문장과 표현의 상한**

**① Direct pre-reset membrane-state querying**

**(a) 흥미를 끄는 문장**

> **We turn neuronal state into attention control: the pre-reset membrane itself queries spike keys and values.**

**(b) 현재 방어 가능한 문장**

> **The last token-stepped spiking layer supplies its pre-reset membrane potential to attention through BatchNorm alone, without a separate query projection or query neuron; path-specific interventions demonstrate a computational route from earlier inputs to later queries and predictions.**

| 써도 되는 강조 | 쓰면 안 되는 것 |
|---|---|
| **“Direct neuronal-state conditioning”**, **“projection-free query interface”**, **“the membrane itself becomes the query”** | **“Pre-reset is the best readout”**, **“lossless memory”**, **“fully spike-driven communication”**, **“direct querying is superior to late fusion”** |
| `projection-free`는 **query interface**에 한정 | Neocortex 자체에 projection이 없다는 표현 |
| 경로 전체의 bias-off 이득 | 경로 제거 gap을 pre-reset readout만의 효과로 귀속 |

같은 BN-only interface에서 readout만 바꾸면 spike−pre-reset은 **−0.084 %p**, post-reset−pre-reset은 **−0.339 %p**이며 둘 다 `no clear difference`입니다. 이 사실은 ①을 *독특한 interface*로 남기되, *최적 interface*로 올리지 못하게 합니다. [등록부 N50](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md:386)

**② Intrinsic within-window history representation**

**(a) 흥미를 끄는 문장**

> **Intrinsic spiking dynamics furnish attention with a content-dependent history representation before task training.**

**(b) 현재 방어 가능한 문장**

> **Frozen-state probes reveal past-token information in a token-stepped population-LIF pathway before task training, and interventions show that this state can affect predictions; its incremental accuracy benefit depends on positional bias and token context.**

| 써도 되는 강조 | 쓰면 안 되는 것 |
|---|---|
| **“Built-in history representation”**, **“memory by construction”**, **“order-sensitive within-window dynamics”** | **“Memory necessarily improves accuracy”**, **“neuronal dynamics replace positional encoding”**, **“long-term memory across windows”** |
| **“Before task training”** | **“Without any learning”**: probe는 학습했고 BN 통계도 재측정 |
| **“Content-dependent state”** | **“Content-specific predictive advantage beyond position”**: 재학습 position-only 대조가 아직 없음 |
| Token-context 결과를 **exploratory finding**으로 보고 | Validation 방향 label을 확정된 성능 contribution으로 승격 |

**③ Decoupling sequence integration from repeated spike simulation**

**(a) 흥미를 끄는 문장**

> **A single token-stepped membrane trajectory conditions every repeated attention step, separating sequence integration from spike simulation.**

**(b) 현재 방어 가능한 문장**

> **The model shares a token-stepped membrane trajectory across four attention simulation steps. Against an independent four-repeat control on 11-token MIT-BIH, estimated synaptic energy is 19.95% lower without relative position bias and 21.12% lower with it; an accuracy advantage is established only in the bias-free setting.**

| 써도 되는 강조 | 쓰면 안 되는 것 |
|---|---|
| **“Shared membrane conditioning”**, **“separate computational time axes”**, **“one neuronal step per token in the history pathway”** | **“The entire model operates in one step”**, **“four-fold faster”**, **“linear-time implementation”** |
| **“Lower estimated synaptic cost than independent repetition”** | **“More efficient than strong spiking baselines”**라는 무조건적 표현 |
| **“A favorable accuracy–cost comparison without positional bias”** | Bias-on 결과를 **“same accuracy”**, **“non-inferior”**라고 표현 |

qa15를 반영한 표는 반드시 다음 값이어야 합니다. 모두 **전체 model−대조의 macro-F1 %p**, 5 seed입니다.

| 대조 | Bias off | 판정 | Bias on | 판정 |
|---|---:|---|---:|---|
| Order-shuffled | **+0.43438** | `not shown` | **−0.20746** | `not shown` |
| Memoryless | +0.28084 | `not shown` | −0.13548 | `not shown` |
| Independent four-repeat | **+0.54944** | `shown` | −0.10382 | `not shown` |
| Neocortex removed, query interface retained | **+0.53720** | `shown` | −0.00172 | `not shown` |
| Spikformer(DE) | **+0.55500** | `shown` | −0.39804 | `not shown` |

[qa15 판정 원자료](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/results/flif-v1-qa15/flif-v1-qa15-decision.json), [추가 seed raw](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-qa15t/raw.txt), [bias-on 추가 raw](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-qa15tb/raw.txt)

추가로, bias-on Spikformer(DE)는 bias-off 기준 model보다 **+0.45834 %p**, 두 model 모두 bias-on이면 **+0.39804 %p** 높고 두 비교 모두 **5/5 같은 방향**입니다. 등록된 0.5 %p 문턱에는 못 미치지만, 이를 숨기고 **“accuracy–efficiency superiority”**라고 쓰면 안 됩니다.

---

**4. 더 “짜낼 수 있는” 근거**

완전히 새로운 근거와 재배치를 구분하겠습니다. Probe·개입 상당수는 이전 논의에도 등장했습니다. **이번에 특히 새로 강조할 것은 bias-on 반복 대조의 비용 차이, 공유 계산의 코드상 실체, 과거 coupling 비교의 제한된 보조 가치**입니다.

수치 ID는 [수치 등록부 N01–N57](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md:332)를 가리킵니다.

| 근거 | 재확인한 수치·사실 | 받칠 문장·축 | 강도와 사용 범위 |
|---|---|---|---|
| **Bias-on에서도 반복 비용 차이 유지 — 강조 가치 높음** | 전체 **7.902**, 반복 대조 **10.018 μJ**; 비율 **0.78878**. 정확도 차이 **−0.10382 %p** | ③ **“The estimated cost reduction persists with positional bias.”** | **비용에 직접적.** 정확도 동등성은 미입증. N57/raw 재집계 |
| **State와 query의 반복 step 간 공유 — 구조적 핵심** | `q_bn(kv[0])`를 계산한 후 \(T_h\)에 `expand`; `q_linear`, `q_lif` 제거 | ①·③ **“The state-derived query is shared across simulation steps.”** | **코드 사실로 강함.** 공유 자체의 독립적 정확도 효과는 미측정 |
| **Neuron 산식까지 더한 저장 추정 — 이번 재집계** | Bias off 전체/반복 **10.21691/14.95358 μJ = 0.68324배**; on **10.26936/15.17477 = 0.67674배** | ③의 supplementary cost sensitivity | **주장 전면에는 비권고.** 이 산식은 population LIF를 Euler update로 계산하며 현재 코드의 과거 재합산 비용은 반영하지 않음 |
| **Neocortex energy 분해** | 기존 3 seed: embedding **약 0.661**, 두 layer **약 0.188**, 합 **0.849 μJ**; 전체 **7.860 μJ**의 **약 10.8%**. 별도 neuron 산식 포함 경로 몫은 **약 17.5%** | ③ **“The history pathway occupies a minority of the estimated computation budget.”** | **중간.** 제거 대조와의 차이가 경로 비용은 아님. Layer 값은 반올림. [로그 정정](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/docs/MODI_PROJECT_LOG.md:25118) |
| **Projection을 생략한 readout의 비용** | Memd **7.86**, spike+query projection/neuron **8.85**, membrane+query projection **15.31 μJ** | ①·③ **“A direct interface avoids the cost of the tested projected query paths.”** | **중간.** Readout과 query 경로가 함께 바뀐 비교. 정확도 우월성은 없음. N10 |
| **Readout별 정보의 차이** | 기준 model lag 2/3/4 recall: pre-reset **0.797/0.777/0.771**, spike **0.721/0.710/0.711**. 반대로 class probe는 spike **60.72%**, pre-reset **55.37%** | ①·② **“Readout choice changes which information is linearly accessible.”** | **좋은 finding.** *Membrane is universally more informative*는 틀림. Hippocampus/Neocortex의 기능 분담을 입증한 것도 아님. N50 |
| **과거 입력→뒤 query→prediction** | 뒤 state 변화/spread **0.0699/0.0709/0.0778**; state-off면 **0**. 뒤 query만 바꿨을 때 prediction 변경 **77/70/57**, 각 분모 **28,672** | ① **“Earlier inputs influence predictions through later membrane queries.”** | **경로 존재에는 강함.** 다른 sample의 변화량도 비슷한 효과. 유용하거나 정답에 맞는 history의 특별한 효과는 아님. N48 |
| **같은 위치에서 과거 내용 교환** | MIT-BIH macro-F1 **−26.95 %p**; ETT MSE **+2.59%**, **12/12 악화** | ② **“The trained interface is sensitive to the sample’s history.”** | **중간.** History–current continuity도 깨므로 순수한 content necessity는 아님. N45 |
| **ETT test-time order/state 의존** | Order perturbation MSE **+6.18%**, state-off **+7.66%**, 둘 다 **12/12 악화** | ② **“The fitted predictor uses the token-stepped pathway.”** | **의존에는 강함, 필수성에는 약함.** 재학습 memoryless와는 전체 평균 이득 미확인. N19/N21 |
| **더 먼 history의 decodability** | ETTm1 lag 20: state \(R^2\) **0.559**, current token **0.049**. MIT-BIH lag 10: **0.8973 vs 0.0366** | ② **“Decodable history extends beyond adjacent patches within the window.”** | **보조 근거.** Lag별 난도가 다르고 MIT-BIH lag 10은 위치 하나. ETT는 중간 lag가 실패하여 연속 통과 범위는 4 token. N22/N42 |
| **Sparse spikes와 큰 경로 영향의 공존** | MIT-BIH 사용되는 spike 출력의 발화율 **0.0239/0.0518**; query stream 분산 중 spike 몫 **0.6564**; spike 평균값 대체 시 **−14.53 %p** | ①·② **“Sparse spike activity can substantially shape the membrane query.”** | **중간.** 마지막 layer의 사용되지 않는 spike와 구분해야 함. Test perturbation에는 distribution shift 포함. N33 |
| **공유된 별도 경로를 바꾼 변형의 실패** | Hippocampus embedding에서 step별 query를 만드는 변형: ETT 상대 MSE **+1.410%**, `worse`; MIT-BIH **−0.22 %p**, 차이 미확인 | ③ **“The tested tighter coupling did not improve the architecture.”** | **약한 설계 보조.** Embedding·입력·공유 방식이 함께 바뀌어 time-axis separation만의 효과는 아님. N44 |
| **순서를 못 읽는 head에서의 큰 gap** | 구 ETT mean-head 설정에서 order-shuffled 대비 상대 MSE **−11.92%/−3.27%**, 각 **6/6** | ② **“The pathway can supply order information when the readout lacks another order-sensitive route.”** | **기전 보조.** 기준 head가 아니며 경쟁 통로를 제거한 조건. 현재 model의 자연스러운 이득으로 쓰면 안 됨. N09 |
| **ETT 성능의 폭** | **48 run**, 16 설정 평균 **MSE 0.368168625**, **MAE 0.380384083**; SpikF 공개값 **0.370000/0.381875**; MSE **10/16** 낮음 | ③의 외적 활용성: **“Competitive forecasting across dataset–horizon settings.”** | **중간.** 문헌 비교·test 기반 recipe 선택. Memory가 그 정확도를 만들었다는 증거는 아님. N01 |
| **Token-context와 bias의 interaction** | 24 endpoints에서 8-sample token의 bias-off memoryless gap **+1.955**, 32-sample **+0.590 %p**; bias-on **+0.326/+0.384** | ②의 **“Configuration-dependent task benefit.”** | **탐색적.** N55/N56은 validation 방향 결정용으로 등록됨. Abstract의 확정적인 이득 근거로 승격하지 않음 |

[ETT 의존 결과](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/results/flif-v1-ett-ordctl-order.md), [MIT-BIH recall 결과](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-probec-p.md), [neuron energy 산식](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/energy.py:139)

다음 결과는 버리기보다 **범위 설정 또는 설계 동기**로 사용하는 편이 낫습니다.

| 결과 | 재확인한 수치 | 사용할 위치와 한계 |
|---|---|---|
| **Sleep-EDF: 기준 계열의 약한 확장 근거** | Macro-F1 **74.70**; memoryless/order-shuffled/Spikformer 대비 **+0.71/+0.45/+0.67 %p**, 모두 clear-benefit 미충족. Test-time shuffle **−5.28**, state-off **−13.55 %p** | ②의 *representation reliance across classification tasks*. 정확도 일반화 주장에는 약함. N07 |
| **Sleep-EDF: 과거 query placement 비교** | 구 query form−key/value form: population LIF **+1.83 %p**, 4/5 fold | ①의 설계 동기. **현재 BN-only membrane query의 검증은 아님.** [원 로그](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/docs/MODI_PROJECT_LOG.md:12098) |
| **CinC 2017: query 형태의 긍정적 전례** | 구 population-LIF query model **67.73 vs 65.74**, **+1.99 %p**, 12/15쌍. Fold 0의 query−key/value **+3.10**, query−additive **+1.23 %p** | ①의 historical motivation. **Memd 이전 구조**, 학습 예산·설정도 다름. 이번 direct–late fusion 실험을 대신하지 못함. [원 로그](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/docs/MODI_PROJECT_LOG.md:4987) |
| **입력 336의 개선** | 4 dataset·12쌍에서 Spikformer 대비 상대 MSE **−2.441%**, 9/12. 그러나 선택 checkpoint의 validation MSE는 **+0.649%**, 마지막 epoch test는 **+0.902%** | **주요 contribution 근거에서 제외.** Checkpoint 선택 문제를 해결하기 전에는 *benefit grows with context*를 쓰지 않음. N24/N30/N40 |
| **Anomaly detection** | AUC-PR **21.05 vs 21.09**; point-adjusted F1 **82.23 vs 83.68**, 후자는 `worse`. 무작위 점수의 point-adjusted F1 **88.53** | *Task applicability* 이상의 긍정 근거로 사용하지 않음. Metric 자체의 낙관성도 분리. N26 |
| **PPG-DaLiA** | 구 B형 population LIF MSE **0.11854**, Neo-mixer **0.13098**. 주 memoryless/attention 대조가 완료되지 않아 핵심 판정 불가 | **현재 기준 model의 근거로 사용 불가.** “PPG에서도 memory가 도움”은 쓰지 않음. [보류 기록](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/docs/MODI_PROJECT_LOG.md:3917) |
| **τ 변경** | τ 절반: MIT-BIH **−0.132 %p**, ETT 상대 MSE **+0.179%**, 차이 미확인 | 고정 τ를 유지하는 실용적 이유. *Timescale diversity is necessary* 또는 *τ-invariant performance*의 근거는 아님. N49 |
| **Auxiliary loss와 firing 증가** | Anomaly detection에서 Neocortex 발화율 **4.129배** 증가해도 AUC-PR 이득 미확인 | ②의 경계: **“More activity does not imply more predictive utility.”** Protocol이 아니라 관찰된 finding. N27 |

ETT의 **20.13 μJ / SpikF 구현 추정 907.99 μJ ≈ 2.22%**는 남길 수 있습니다. 다만 정확도는 공개 표, energy는 별도 구현 추정이며 12/16 energy 설정은 H720 encoder checkpoint를 재사용했습니다. **③의 대표 숫자는 2.22%보다 동일 계열 반복 대조의 19.95%/21.12%가 적합합니다.** SpikF 자체도 attention-free framework이므로 spiking Transformer라고 부르면 안 됩니다. [SpikF 논문](https://proceedings.mlr.press/v267/wu25m.html)

---

**5. 제목, abstract, contribution bullets**

제목은 다음 둘을 권합니다.

1. **Neuronal State as Attention Control for Spiking Time-Series Learning**
2. **Decoupling Sequence Time and Spike Simulation with Membrane-State Queries**

첫 번째가 핵심 아이디어를 더 선명하게 전달합니다. 두 번째는 이번에 강화한 ③을 전면에 내세웁니다.

아래 abstract는 **8문장**입니다.

> For attention-based spiking time-series models, sequence progression and repeated spike simulation provide two distinct computational time axes. We introduce a dual-path architecture that advances population leaky integrate-and-fire dynamics once per token and shares the resulting membrane trajectory across four attention simulation steps. The pre-reset membrane potential, normalized by batch normalization alone, directly supplies queries to spike keys and values without a separate query projection or query neuron. Frozen-state probes reveal linearly decodable input history before task training, and path-specific interventions establish a route from earlier inputs to later queries and predictions. On 11-token MIT-BIH without relative position bias, the model exceeds an independent four-repeat control by 0.549 macro-F1 percentage points while reducing estimated synaptic-operation energy by 19.95% over five seeds. With the tested relative position bias enabled, none of five control comparisons establishes an accuracy advantage, although the estimated energy reduction relative to the repetition control remains 21.12%. Across 16 Electricity Transformer Temperature dataset–horizon settings and three seeds, the model achieves mean squared and absolute errors of 0.3682 and 0.3804, competitive with published Spiking Fourier Network results. These results establish a concrete interface between intrinsic neuronal state and spiking attention, with configuration-dependent predictive benefits and lower estimated synaptic cost than the tested independent-repetition design.

Introduction의 contribution bullets는 정확히 세 개로 쓰겠습니다.

- **Direct membrane-state queries.** We introduce a neuronal-state-to-attention interface that uses the pre-reset membrane of a token-stepped spiking pathway, after batch normalization alone, to query spike keys and values without a separate query projection or query neuron.

- **Intrinsic history representation with defined task boundaries.** We show that the pathway contains linearly decodable input history before task training and transmits earlier-input effects to later queries and predictions, while identifying that its incremental accuracy benefit depends on positional bias and token context.

- **Separated sequence integration and spike simulation.** We share one token-stepped membrane trajectory across repeated attention steps, obtaining 19.95% lower estimated synaptic energy and a 0.549-point macro-F1 gain over independent four-repeat processing on bias-free MIT-BIH; with positional bias, the estimated cost reduction persists while the accuracy advantage is not established.

여기서 두 번째 bullet의 contribution은 **finding**입니다. Probe·개입을 만들었다는 protocol 자체를 contribution으로 세지 않았습니다.

---

**6. 다음 실험 결과에 따른 이야기의 변화**

먼저 **direct–late fusion 차이**와 **memory benefit**은 따로 읽어야 합니다. Direct가 좋아도 state 전달을 끈 조건에서도 같은 차이가 나면, 그것은 history의 효용보다 query parametrization이나 coupling 위치의 효과일 수 있습니다.

| 결과 | 축의 변화 | 사용할 수 있는 영어 문장 |
|---|---|---|
| **Direct가 late fusion보다 뚜렷하게 좋음** | ①을 구조 제안에서 **유용한 coupling 선택**으로 강화. Bias-on에서도 유지되면 더 강함. State-on에서 특별히 이득이 커지는지 별도로 확인 | **“Direct membrane querying improves prediction over the tested late additive fusion interface.”** State-dependent interaction까지 있으면 **“Pre-attention conditioning makes recurrent history more useful than post-attention addition.”** |
| **Direct와 late fusion 차이가 확인되지 않음** | ①은 구체적인 interface로 유지하되 superiority 삭제. ②·③은 유지 가능 | **“Direct querying provides a membrane-state interface whose accuracy was not clearly different from the tested late-fusion alternative.”** |
| **Direct가 late fusion보다 나쁨** | 기준 model을 유지한다면 ①의 중심 주장 강도가 크게 하락. 문장만 바꾸어 성공으로 포장하지 않음 | **“The direct membrane-query interface is outperformed by late additive fusion under the tested conditions.”** Model 교체를 선택할 경우에만 별도 검증 후 contribution 전체를 다시 구성 |
| **Position-only query 대조가 기준 model과 같음** | 충분한 equivalence 근거가 있으면 ②의 *content-specific task benefit*을 포기. 단순 `not shown`이면 차이 미확인까지만. History의 존재 자체는 유지 | **“Content-dependent history is represented, but its predictive advantage over the tested position-only query is not established.”** |
| **Position-only 대조가 낮음** | ②를 positional progression 이상의 content contribution으로 강화. Current-token 입력·capacity·normalization 차이가 해석을 대신하지 않아야 함 | **“Content-dependent membrane history improves prediction over a matched content-independent positional query.”** |
| **새 task에서 memory gap이 bias-on에도 남음** | ②의 중심을 representation에서 **task-useful history**로 올릴 수 있음. ①이 direct 비교도 이기면 세 축의 연결이 훨씬 강해짐 | **“Recurrent membrane history improves prediction even when the tested relative position bias is available.”** |
| **새 task에서도 bias-on memory gap이 사라짐** | ②를 representation과 conditional utility로 유지. ③은 반복 대조의 비용 결과에 한정. *Beyond positional information*은 계속 제외 | **“The pathway provides history-sensitive representations, but an accuracy benefit beyond the tested positional-bias alternative is not established.”** |

“같다”는 경우에도 **작은 차이를 못 찾은 것**과 **실용적 equivalence를 확인한 것**을 구분해야 합니다. 새 task로 옮겨 성공하더라도 현재 11-token MIT-BIH의 음성 결과를 대체하지 않고 함께 보고해야 합니다.

결과 조합별로 논문의 중심은 다음처럼 바뀝니다.

| 결과 조합 | 논문의 중심 문장 |
|---|---|
| Direct 우위 + position-only보다 우위 + 새 task의 bias-on memory gap | **“Content-dependent neuronal history becomes useful attention control through a direct membrane interface.”** 현재 구상 중 가장 강한 이야기 |
| Direct 우위 + memory/position-only 이득 미확인 | **“A useful neuronal-state query parametrization.”** *Memory contribution*보다 interface 설계가 중심 |
| Direct 차이 미확인 + 새 task에서 history 이득 | **“Task-useful membrane history with multiple viable coupling interfaces.”** Direct만의 특별함은 낮춤 |
| Direct 열세 + position-only와 차이 없음 + 새 task gap 없음 | 기준 model로 **강한 세 축을 만들 근거가 부족**합니다. 이 경우 더 강한 문구를 고르는 것으로 top-tier 수준의 empirical contribution을 만들 수는 없습니다. |