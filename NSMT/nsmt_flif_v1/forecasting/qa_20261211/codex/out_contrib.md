## 0. 결론 먼저

- **“현재 token의 query를 만드는 membrane state에는 과거 token 정보가 누적된다”는 충분히 주장할 수 있습니다.**
- **“그 과거 정보 때문에 예측 정확도가 높아진다”는 아직 일반적으로 입증되지 않았습니다.**
- 학습 전 대조는 **이 구조의 시간적 inductive bias를 정량화한 evidence**입니다. LIF만의 고유한 성질을 분리한 실험은 아닙니다.
- 가장 명확한 contribution은 **token 순서로 누적한 membrane이 병렬 spiking attention의 query를 공급하는 비대칭 결합**입니다.
- “두 경로의 상보적 우월성”, “positional encoding의 효과적 대체”, “거의 공짜인 기억”은 추가 대조 또는 표현 축소가 필요합니다.

## 1. “현재 token은 과거 token의 영향을 크게 받아 연산됨”을 어디까지 쓸 수 있나

기록·ablation·문헌을 나눠 맡은 세 독립 검토와 대조했습니다. 파일 변경, 학습, GPU 사용은 하지 않았습니다.

먼저 **표현에 과거가 남는 것**, **학습된 model이 그 연산에 의존하는 것**, **그 연산을 넣어서 더 좋은 model이 되는 것**을 구분해야 합니다. 현재 증거는 앞의 두 가지를 지지하지만, 세 번째는 조건에 따라 다릅니다.

### 가장 강하게 쓸 수 있는 형태

> **In the evaluated 96-sample ETT setting, the Neocortex membrane state supplying attention queries is history-dependent: frozen linear probes recover normalized token content two to four positions earlier with mean R² of 0.429–0.549, compared with 0.112–0.351 from the current token alone. Resetting inter-token state reduces this recoverability to approximately the current-token baseline and increases the trained models’ test MSE by 7.66% on average.**

한국어 뜻: 평가한 입력 96의 ETT 설정에서 attention query를 공급하는 Neocortex membrane state는 과거에 의존한다. 얼린 state에 맞춘 linear probe는 2–4 token 전의 정규화된 token 내용을 현재 token만 사용했을 때보다 잘 복원한다. token 사이 state를 끊으면 복원 성능은 현재 token 대조 수준으로 내려가고, 학습된 model의 test MSE는 평균 7.66% 증가한다.

**이 문장은 probe와 test-time 개입을 함께 사용해야 합니다.** 여기서도 “probe가 읽은 바로 그 과거 내용이 정확도 이득의 원인”이라고 말하지는 않습니다.

### 가장 안전한 형태

> **Frozen-state probes show that the Neocortex membrane readout retains linearly decodable information about earlier normalized tokens beyond that decodable from the current token alone.**

한국어 뜻: 얼린 state를 대상으로 한 probe는 Neocortex membrane readout에 현재 token만으로 읽을 수 있는 수준을 넘는 과거의 정규화된 token 정보가 선형으로 남아 있음을 보여 준다.

**이 문장은 현재 probe와 대조만으로 충분합니다.** 예측에서의 사용, 정확도 향상, 장기 기억의 상한은 주장하지 않습니다.

### 직접 확인한 근거

ETTh1 / ETTm1 × horizon 96 / 720 × seed 3의 12 run 평균입니다.

| 과거 거리 | 현재 token만 | 기준 model(pop LIF (나)) | 같은 weight에서 token 사이 state 차단 |
|---|---:|---:|---:|
| 2 token | 0.3514 | 0.5493 | 0.3519 |
| 3 token | 0.1644 | 0.4970 | 0.1652 |
| 4 token | 0.1122 | 0.4288 | 0.1131 |

출처: `NSMT/nsmt_flif_v1/forecasting/results/flif-v1-ett-ordctl-probe.md:9`, `docs/MODI_PROJECT_LOG.md:22244`. 원본 shard 결과와도 일치합니다.

따라서 “크게 영향을 받는다”라는 수사보다 **현재 token 대조 대비 R² 증가가 각각 약 0.198 / 0.333 / 0.317**이라고 쓰는 편이 강하고 정확합니다. 이 차이는 **연산량 중 과거가 차지하는 비율이나 출력 기여율이 아닙니다.**

등급은 **A: 직접 확인된 구현·대조 사실, B: 평가 범위 안에서 지지되는 제한적 실험 결론, C: 간접·구 설정·사후 근거, D: 현재 지지되지 않는 주장**으로 사용하겠습니다. 통계적 유의성 등급은 아닙니다.

| 주장 | 판정 | 등급 |
|---|---|---|
| Neocortex는 token 축으로 state를 전달하고 membrane을 query 공급원으로 사용한다 | 구현에서 확인 | **A** |
| membrane readout에 현재 token만으로 설명되지 않는 과거 token 정보가 선형으로 남는다 | 같은 weight의 state 차단 대조까지 있어 지지됨 | **B** |
| 학습된 model은 정상적인 순서·state 연산에 의존한다 | test-time 교란에서 오차가 증가함 | **B** |
| model이 사용하는 정보가 바로 probe가 읽는 2–4 token 전 내용이다 | 과거 정보 방향 제거 실험이 사전 기준을 통과하지 못함 | **C — 미확립** |
| 그 기억 때문에 입력 96의 예측 정확도가 개선된다 | 다시 학습한 기억 없는 대조 대비 뚜렷한 이득 없음 | **D** |
| 두 경로의 결합이 각 단독 경로보다 우월하다 | 현재 설정의 양쪽 단독 경로 비교가 부족함 | **D** |

### 초안에서 반드시 고칠 네 가지

1. **“raw content”는 “normalized token content”로 바꾸십시오.**  
   target은 원 시계열 자체가 아니라 입력 window 전체로 정규화된 patch입니다. 입력 96 전체의 mean/std를 먼저 사용하므로, “원 시계열에 대한 strict causal summary”는 부정확합니다. **“정규화된 token stream을 순방향으로 누적한 state”**는 맞습니다. 이는 forecasting target 누설이라는 뜻은 아닙니다.  
   근거: `classification/probe_recall.py:6`, `classification/forecast_wrap.py:148` — 두 파일 모두 `NSMT/nsmt_flif_v1/` 아래입니다.

2. **probe 대상은 실제 query의 BatchNorm 이전 membrane입니다.**  
   `probe_recall.py:73`은 `neo_forward` 출력을 수집하고, 실제 query는 `layers.py:258`에서 BatchNorm을 거칩니다. 평가 시 고정 affine 변환이라는 점에서 연결은 합리적이지만, “query를 직접 probe했다”보다 **“query를 공급하는 membrane을 probe했다”**가 정확합니다.

3. **state 차단 후 과거 R²가 0이 되는 것이 아닙니다.**  
   현재 token 자체에 autocorrelation 등으로 읽히는 과거 정보가 남습니다. **“현재 token baseline 수준으로 돌아간다”**가 맞습니다. 현재 token 자신의 R²가 0.6163에서 0.9993으로 높아지는 것도, 과거가 연산의 몇 %를 지배한다는 측정은 아닙니다.

4. **+6.18%의 순서 개입은 구현 설명을 정확하게 해야 합니다.**  
   두 경로의 token을 함께 섞고 hippocampus 출력을 head 전에 원위치로 복원합니다. Neocortex 제거 model과 기억 없는 대조에서는 변화가 사실상 0임을 확인했습니다. 따라서 Neocortex의 순서 의존성 해석은 타당하지만, 구현 자체를 “Neocortex 입력만 섞었다”고 설명하면 틀립니다.  
   출처: `NSMT/nsmt_flif_v1/forecasting/results/flif-v1-ett-ordctl-order.md:3`.

특히 과거 정보 방향 제거에서는 **지정한 linear probe의 R²를 거의 0으로 만들었지만**, test MSE 증가는 probe 방향 +2.29%, 무작위 방향 +1.19%, 차이 +1.10%였고 양수는 7/12였습니다. 사전 기준은 8/12 이상입니다. **“사용하지 않는다”는 입증도 아니고, “바로 이 과거 정보를 사용한다”는 입증도 아닙니다.**  
출처: `NSMT/nsmt_flif_v1/forecasting/results/flif-v1-ett-probeamn.md:9`.

## 2. 학습 전 대조를 자연스러운 LIF 성질의 정량 evidence로 쓸 수 있나

**예. 다만 “이 Neocortex 구조가 학습 전부터 제공하는 시간적 inductive bias”라고 규정해야 합니다.** “LIF 자체의 독점적인 기억 능력을 새로 발견했다”거나 “학습된 행동이 아니다”라는 양자택일은 피해야 합니다.

| 과거 거리 | 학습 전, BatchNorm 통계 재추정 | 학습 전, state 차단 | 학습 후 증가분 | 현재 token 대비 초과 R² 중 학습 전 비율 |
|---|---:|---:|---:|---:|
| 2 token | 0.4801 | 0.3515 | +0.0693 | 약 65% |
| 3 token | 0.4463 | 0.1645 | +0.0507 | 약 85% |
| 4 token | 0.3883 | 0.1125 | +0.0405 | 약 87% |

출처: `NSMT/nsmt_flif_v1/forecasting/results/flif-v1-ett-probeinit.md:11`, `docs/MODI_PROJECT_LOG.md:22248`.

마지막 열은 **“학습 전 R²에서 현재 token R²를 뺀 값”을 “학습 후 R²에서 현재 token R²를 뺀 값”으로 나눈 비율**입니다. information 총량, 전체 기억 용량, 예측 기여율의 비율이 아닙니다.

권장 문장은 다음과 같습니다.

> **A substantial fraction of the measured excess linear recall is already present before weight training, indicating an architectural temporal inductive bias that training further strengthens.**

한국어 뜻: 측정한 초과 linear recall의 상당 부분은 weight 학습 이전부터 존재하며, 이는 학습이 추가로 강화하는 구조적 시간 inductive bias를 나타낸다.

동기 문장도 타당합니다.

> **We align neuronal updates with the token sequence to expose the pathway’s intrinsic temporal state to attention through a pre-reset membrane query.**

한국어 뜻: 경로 자체의 시간적 state를 reset 전 membrane query를 통해 attention에 전달하기 위해 neuron update를 token sequence에 맞춘다.

**“활용하도록 설계했다”는 설계 의도로 쓸 수 있습니다.** 반면 “이 성질을 활용하여 정확도를 높였다”는 결과 주장에는 별도의 근거가 필요합니다.

### 예상 reviewer 반론과 방어

| 반론 | 현재 가능한 방어 | 추가로 필요한 대조 |
|---|---|---|
| 무작위 recurrent network나 reservoir도 과거를 담는다 | 맞습니다. contribution은 기억이라는 현상의 발견보다 **특정 attention 인터페이스에 노출하고 그 크기·학습 효과·사용 범위를 검증한 것**입니다 | 같은 폭·time constant·query 인터페이스의 non-spiking leaky integrator |
| 대부분 학습 전에 있다면 Neocortex 학습이 왜 필요한가 | 학습 증가분은 세 lag 모두 12/12 양수이며 2·3 token에서는 사전 기준 통과입니다. 하지만 Neocortex 학습의 task 이득은 아직 별개입니다 | **Neocortex를 초기 weight로 고정하고 hippocampus와 head만 학습** |
| BatchNorm 통계를 맞춘 것이 이미 data adaptation 아닌가 | 맞습니다. “완전히 data-free한 초기 model”이 아닙니다. 다만 기본 BatchNorm 통계에서도 R²가 0.4606 / 0.4358 / 0.4113으로 비슷한 방향입니다 | 학습 전·후 모두 같은 train window로 BatchNorm 재추정, 기본 통계 대조 유지 |
| LIF 고유 효과인가, population branch·shortcut 효과인가 | 현재 실험은 전체 Neocortex 구조의 효과입니다. reset 없는 여러 branch, embedding, shortcut도 포함됩니다 | 단일 LIF, 여러 time constant의 leaky integrator, threshold/reset 유무를 나눈 대조 |
| 과거 signal이 현재 token과 상관되어 읽히는 것 아닌가 | 현재 token 대조와 같은 weight의 state 차단 대조가 이 반론을 상당 부분 통제합니다 | 현재 token을 고정한 과거 교체, 현재 token으로 설명되는 부분을 제거한 target probe |
| 과거 방향 제거가 단순히 큰 signal을 지운 것 아닌가 | 현재 제거 실험으로는 분리하지 못했습니다 | **실제 query 공간의 perturbation 크기와 현재 token decodability를 맞춘 무작위 대조** |

BatchNorm에 대해서는 한 가지 더 주의해야 합니다. 기본 통계와 재추정 통계에서 **state의 절대 크기는 크게 달라집니다**. feature를 표준화하는 ridge의 R²가 비슷하다고 해서 attention에 들어갔을 때의 task 효과까지 같다고 결론 내릴 수는 없습니다.  
근거: `docs/MODI_PROJECT_LOG.md:22257`, `classification/probe_ab.py:142`.

reservoir와의 중복은 정면으로 인정하는 편이 좋습니다. Jaeger et al.의 **_Optimization and applications of echo state networks with leaky-integrator neurons_ (2007), §1·§2.1·§2.2**는 무작위 recurrent reservoir와 leaky dynamics, readout 학습을 다룹니다. 다만 **echo state property는 단순히 “과거를 담는다”의 동의어가 아니라 초기조건 영향의 소실에 관한 안정성 성질**입니다. [저자 제공 원문](https://www.ai.rug.nl/minds/uploads/leakyESN.pdf)

hippocampus에도 같은 probe를 거는 것은 유용합니다. 단 **attention 이전 embedding state와 attention 이후 state를 분리**해야 합니다. attention 이후에는 다른 token을 이미 직접 보았으므로, 과거 token 복원 자체를 recurrent memory의 증거로 해석하면 안 됩니다.

## 3. 초안의 구조적 contribution 후보 1–4와 선행 연구 판정

### 후보별 판정

| 초안 | 판정 | 수정할 핵심 |
|---|---|---|
| **1. “Two clocks in one network”** | **부분 동의** | 반복 처리의 time step과 token 순서의 time step을 구분한 설계 설명은 정확합니다. 그러나 기존 spiking model 전체가 반복 축만 쓴다는 일반화, 순서가 positional encoding에서만 온다는 주장은 틀립니다 |
| **2. “History-conditioned retrieval”** | **부분 동의 — 가장 유망함** | **history-conditioned attention queries**가 가장 정확합니다. 별도 memory bank에서 과거 원 token을 꺼내는 작동 원리까지 입증한 것은 아닙니다 |
| **3. “Memory at near-zero cost”** | **총비용 주장으로는 반대** | 제한된 synaptic-operation 추정 비용의 순증가만 작습니다. neuron update·latency·memory traffic·실측 전력까지 거의 무료라는 뜻은 아닙니다 |
| **4. 분업의 증거** | **구조 설명에는 동의, 성능 상보성에는 부분 동의** | 서로 다른 정보 전달 연산은 확인됩니다. 그러나 **“hippocampus는 구조상 과거 정보를 담을 수 없다”는 틀립니다**. attention은 token 사이 내용을 섞습니다 |

구조적 사실은 명확합니다.

- 같은 token들을 hippocampus에서는 반복 time step에 배치하고, Neocortex에서는 token 축을 neuron time 축으로 사용합니다: `classification/model.py:1307`.
- Neocortex는 membrane shortcut을 통해 전류를 누적하고 마지막 soma의 reset 전 membrane을 반환합니다: `classification/model.py:501`, `:586`.
- query는 그 membrane에 BatchNorm만 적용하며, key/value는 hippocampus 경로의 spike입니다: `classification/layers.py:250`, `:258`.

따라서 차별성의 중심은 **“시간적 누적과 token 간 attention을 서로 다른 경로에 배치하고, 누적 state가 query를 결정하게 만든 연결 방식”**입니다.

반면 “positional encoding을 대신한다”는 표현은 둘로 나눠야 합니다.

- **명시적 positional encoding 없이 순서에 민감한 state를 제공한다:** 지지됨.
- **positional encoding을 사용한 대안만큼 또는 그보다 효과적으로 순서를 처리한다:** 현재 설정의 matched 비교가 필요함.

또한 forecasting head는 token 위치를 구별하는 flattened 입력을 사용합니다. 따라서 전체 model을 **“순서 정보가 Neocortex에서만 오는 model”**로 설명하면 안 됩니다.  
근거: `classification/forecast_wrap.py:169`.

### 확인한 선행 연구

| 연구 | 확인한 원문·공식 code | 겹치는 점과 현재 구조의 구별 |
|---|---|---|
| **Zhou et al., _Spikformer: When Spiking Neural Network Meets Transformer_, 2023** | [§3.1–3.3](https://arxiv.org/pdf/2209.15425), 공식 [`imagenet/model.py`](https://github.com/ZK-Zhou/spikformer/blob/main/imagenet/model.py) | static image 반복, 별도의 simulation time/token 축, spike query/key/value, convolution 기반 relative positional embedding이 있습니다. hippocampus의 기본 연산 틀은 선행연구와 같습니다 |
| **Yao et al., _Spike-driven Transformer_, 2023** | [§3.1–3.3](https://proceedings.neurips.cc/paper_files/paper/2023/file/ca0f5358dbadda74b3049711887e9ead-Paper-Conference.pdf), 공식 [`model/spikeformer.py`](https://github.com/BICLab/Spike-Driven-Transformer/blob/main/model/spikeformer.py), [`module/ms_conv.py`](https://github.com/BICLab/Spike-Driven-Transformer/blob/main/module/ms_conv.py) | static input 반복과 **membrane shortcut**이 이미 있습니다. membrane shortcut 자체를 새 contribution으로 삼을 수 없습니다 |
| **Lv et al., _Efficient and Effective Time-Series Forecasting with Spiking Neural Networks_, 2024** | [§3.2–3.3](https://arxiv.org/html/2402.01533v1#S3.SS2), 공식 [`ispikformer.py`](https://github.com/microsoft/SeqSNN/blob/main/SeqSNN/network/snn/ispikformer.py), [`spikernn.py`](https://github.com/microsoft/SeqSNN/blob/main/SeqSNN/network/snn/spikernn.py) | 실제 time-series step과 spiking substep을 연결하며, Spike-RNN은 data step 사이 membrane을 유지합니다. iSpikformer의 attention token은 시간 patch가 아니라 **variate**입니다. 넓은 동기는 겹치지만 현재의 patch 하나당 한 update와 동일한 구조는 아닙니다 |
| **Wu, Huo & Chen, _SpikF: Spiking Fourier Network for Efficient Long-term Prediction_, 2025** | [출판 기록·Abstract](https://proceedings.mlr.press/v267/wu25m.html), 공식 [`models/SpikF.py`](https://github.com/WWJ-creator/SpikF/blob/main/models/SpikF.py) | **Lv 2024와 다른 연구**입니다. 공식 code는 patch 표현을 simulation time에 반복하고 frequency selection을 사용합니다. 출판 원문 방법 절 전체는 미확인입니다 |
| **Zheng et al., _Temporal dendritic heterogeneity incorporated with spiking neural networks for learning multi-timescale dynamics_, 2024** | [Results의 “Spiking neural network with DH-LIF neurons”, Methods의 neuron 정의](https://www.nature.com/articles/s41467-023-44614-z), 공식 [`spike_neuron.py`](https://github.com/eva1801/DH-SNN/blob/main/delayed_xor/SNN_layers/spike_neuron.py), [`spike_rnn.py`](https://github.com/eva1801/DH-SNN/blob/main/delayed_xor/SNN_layers/spike_rnn.py) | soma와 dendritic current의 여러 timescale 및 recurrent 처리에 선행성이 있습니다. 현재의 Neocortex-to-attention query 연결과는 다릅니다 |
| **Pham, Liu & Hoi, _DualNet: Continual Learning, Fast and Slow_, 2021** | [§2.2–2.4](https://proceedings.neurips.cc/paper/2021/file/86a1fa88adb5c33bd7a68ac2f9f3f96b-Paper.pdf), 공식 [`model/dualnet.py`](https://github.com/phquang/DualNet/blob/main/model/dualnet.py), [`model/slownet.py`](https://github.com/phquang/DualNet/blob/main/model/slownet.py) | 빠른 학습과 느린 representation learning을 결합한 선행연구입니다. 현재의 **입력 처리 시간 축 분리**와 **학습 시간 척도 분리**를 구별해야 합니다 |
| **Sun et al., _Algorithm–hardware co-design of neuromorphic networks with dual memory pathways_, 2026** | [Results의 “Dual memory pathways for efficient temporal computation”](https://www.nature.com/articles/s42256-026-01255-3), 공식 [`shd/src/dual_pathway.py`](https://github.com/sunpengfei1122/Dual_memory_pathways/blob/main/shd/src/dual_pathway.py) | 요청 시점 이전의 직접 관련 연구입니다. 빠른 spike와 느린 continuous memory 경로를 결합하고 memory를 추가 current로 주입합니다. 따라서 **빠른 spike + 느린 memory 자체**보다 **memory를 attention query로 연결한다는 점**을 강조해야 합니다 |

두 가지 문헌상 정정이 특히 중요합니다.

- **SeqSNN은 Lv et al. 2024의 framework/repository 이름이고, SpikF는 2025의 별도 연구입니다.**
- **Complementary Learning Systems(CLS)**의 원래 핵심은 빠른 hippocampal 학습과 느린 neocortical 학습, 경험의 재활성화와 통합입니다. token을 순차 누적한다는 사실만으로 이를 구현했다고 할 수 없습니다. **“CLS-inspired architectural separation” 정도의 영감 표현**이 적절합니다.  
  출처: McClelland, McNaughton & O’Reilly, _Why There Are Complementary Learning Systems in the Hippocampus and Neocortex…_ (1995), Abstract 및 hippocampal memory 논의. [저자 제공 원문](https://stanford.edu/~jlmcc/papers/McCMcNaughtonOReilly95.pdf)

### 비용 주장에 대한 구체적 수정

MIT-BIH에서 저장된 결과를 다시 집계하면 다음과 같습니다.

| 비용 정의 | 기준 model / Neocortex 제거 model |
|---|---:|
| synaptic-operation 추정 비용 | 약 **1.042배** |
| 저장된 neuron-update 추정까지 포함 | 약 **1.115배** |
| synaptic-operation + 별도 attention addition 추정 | 약 **1.04배** |

근거:

- `classification/results/flif-v1-mitbih-rd/raw.txt:15`, `:33`, `:51`
- `classification/results/flif-v1-mitbih-r1/raw.txt:1`, `:3`, `:5`
- `classification/results/flif-v1-rd-summary/attn_ops_mitbih.md:7`, `:24`
- 비용 정의: `classification/energy.py:3`, `classification/attn_ops.py:3`

이들은 모두 `NSMT/nsmt_flif_v1/` 아래의 결과·code입니다.

따라서 권장 표현은 다음과 같습니다.

> **The additional pathway incurs a small net increase in estimated synaptic-operation energy under the evaluated configurations.**

한국어 뜻: 평가한 설정에서 추가 경로는 추정 synaptic-operation energy를 소폭 순증가시킨다.

여기서 **순증가**라고 한 이유는 Neocortex를 더하면서 query projection과 query LIF도 제거하기 때문입니다. Neocortex 자체의 비용을 독립적으로 측정한 값은 아닙니다. 전체 attention의 token 간 연산도 그대로 남으므로, Neocortex의 token당 한 update를 전체 model의 선형 복잡도나 짧은 latency로 확대하면 안 됩니다.

## 4. 두 경로 결합의 구조적 이득: 현재 수치와 빠진 실험

### 지금 수치로 말할 수 있는 범위

아래 forecasting 값은 **run별 MSE 비의 변화율 평균**이며 음수가 기준 model에 유리합니다. MIT-BIH는 **macro-F1의 %p 차이**입니다.

| 조건 | 비교 | 결과 | 가능한 결론 |
|---|---|---:|---|
| MIT-BIH | 기준 − Neocortex 제거 | **+0.51 %p**, 3/3 | 이 분류 설정에서 전체 구조가 제거 대조보다 나음 |
| MIT-BIH | 기준 − Neocortex 층만 뺀 model | **+0.67 %p**, 3/3 | query 입력 전류만 남기는 것보다 Neocortex 전체 연산이 도움 |
| MIT-BIH | 기준 − 기억 없는 대조 | **+0.35 %p** | token 사이 기억만의 이득은 사전 기준으로 뚜렷하지 않음 |
| ETT 입력 96, horizon 720, 4 dataset | 기준 − Neocortex 제거 | **−0.71%**, 10/12 | 작은 유리한 점추정과 채택 기준 통과; 뚜렷한 차이 기준은 미통과 |
| 같은 ETT 조건 | 기준 − Neocortex 층만 뺀 model | **−0.63%**, 8/12 | Neocortex 전체 연산의 이득은 뚜렷하지 않음 |
| ETT 입력 336, horizon 720, 4 dataset | 기준 − Neocortex 제거 | **−2.44%**, 9/12 | 선택된 checkpoint의 test 결과에서는 이득 |
| 같은 입력 336 조건 | 기준 − 기억 없는 대조 | **−1.72%**, 8/12 | 같은 조건에서 기억의 이득을 시사하나 보고 항목·checkpoint 한계가 있음 |
| 같은 입력 336 조건 | 기준 − Neocortex 층만 뺀 model | **−2.74%**, 7/12 | 평균은 유리하지만 사전 방향 일관성 기준 미통과 |

출처: `NSMT/nsmt_flif_v1/forecasting/results/flif-v1-nqu-summary.md:11`, `:19`, `:60`; `docs/MODI_PROJECT_LOG.md:22418`.

여기서 **“Neocortex 층만 뺀 model(query = Neocortex 입력 전류)”은 embedding LIF를 포함한 Neocortex neuron을 모두 우회**합니다. 따라서 이 비교는 기억뿐 아니라 neuron 비선형 변환, 여러 층, membrane readout을 함께 비교합니다.  
근거: `classification/model.py:1339`.

또한 다음 제한을 함께 써야 합니다.

- **“뚜렷한 차이”는 저장소의 효과 크기·방향 규칙입니다.** 통계적 유의성이나 동등성 검정을 뜻하지 않습니다.
- 입력 96의 기억 대조 **+0.08%**는 ETTh1/ETTm1 × 두 horizon 집계입니다. 위 표의 4 dataset × horizon 720 집계에서는 **−0.10%**입니다. 서로 다른 집계이며 둘 다 뚜렷한 차이는 없습니다.
- 입력 336에서 기준 model은 **10/12가 첫 epoch checkpoint**입니다. validation과 마지막 epoch에서 같은 우위가 유지되지 않았다는 분석도 있습니다. 따라서 “입력이 길어질수록 기억의 이득이 커진다”는 일반 contribution은 아직 약합니다.  
  근거: `docs/MODI_PROJECT_LOG.md:22441`, `:21190`.
- anomaly detection 결과도 존재합니다. 기준 model의 precision–recall 곡선 아래 면적은 **21.05 대 21.09**, point-adjusted F1은 **82.23 대 83.68**로, Neocortex 제거 model 대비 범용적 이득을 지지하지 않습니다.  
  출처: `NSMT/nsmt_flif_v1/anomaly_detection/results/flif-v1-ad-sfdecap-summary.md:11`, `:21`.

**따라서 현재 입증된 것은 “설계상 서로 다른 역할 + 일부 조건의 제거 이득”입니다. “두 경로가 서로 보완하여 각 단독 경로를 능가한다”는 결론까지는 아닙니다.**

### 저장소에 이미 있는 대조

| 대조 | 실제 확인한 결과 | 현재 주장에 사용하는 방법 |
|---|---|---|
| positional encoding을 켠 Neocortex 제거 model | 구 MIT-BIH 설정에서 켬 **91.94 ± 0.49**, 끔 **91.27 ± 0.16**; 끔−켬 **−0.67 %p** | **실험은 있습니다.** 현재 기준 model과 설정이 달라 현재의 91.71과 직접 비교하면 안 됩니다 |
| 같은 positional encoding 비교의 ETT | ETTh2/ETTm2 × 두 horizon에서 끔−켬 **−0.76%**, 9/12, 뚜렷한 차이 없음 | 현재 forecasting recipe의 matched 비교를 대신하지 못함 |
| 구 Neocortex 단독 forecasting model | 가장 나았던 구 설정도 hippocampus-only 대비 MSE **+2.13%**, 유리한 쌍 0/12 | 단독 경로 실험이 전혀 없다는 초안은 정정해야 함 |
| 구 구조의 attention 제거 | population LIF 조건에서 ETT **+0.29%**, MIT-BIH **+0.08 %p**, 둘 다 뚜렷한 차이 없음 | 당시 구조에서는 attention 제거의 영향도 작았음. 현재 query 결합의 필요성은 다시 검증해야 함 |
| membrane readout 대 spike readout | MIT-BIH **91.71 대 91.39**, 차이 **+0.33 %p**, 뚜렷한 차이 없음 | query projection/query LIF도 함께 달라져 membrane 대 spike만 분리한 대조가 아님 |

출처:

- `classification/results/flif-v1-nope-summary.md:9`, `:20`, `:37`
- `forecasting/results/flif-v1-s4/summary.md:500`
- `docs/MODI_PROJECT_LOG.md:10923`
- `classification/results/flif-v1-mitbih-rd/summary.md:20`, `:24`, `:52`

결과 경로는 모두 `NSMT/nsmt_flif_v1/` 아래입니다.

### 추가 실험의 우선순위와 run 수

아래는 **제안 예산이며 모두 not run**입니다. 새 조건 하나의 기본 패널을 **ETT 4 dataset × 입력 96 × horizon 720 × seed 3 = 12 run**, **MIT-BIH × seed 3 = 3 run**, 합계 **15 training run**으로 잡겠습니다. 기존 기준·제거·기억 없는 대조는 설정 일치가 확인되면 재사용합니다.

| 우선순위 | 실험 | 해결하는 질문 | 새 training run |
|---|---|---|---:|
| **최우선** | 현재 recipe의 Neocortex 제거 model + relative positional encoding | 순서 처리를 위한 경쟁 대안보다 이 구조가 좋은가 | **15** |
| **최우선** | 현재 Neocortex 단독 model + 동일 task head | hippocampus가 추가하는 이득이 있는가 | **15** |
| **높음** | 같은 query 공급원·폭·projection 조건에서 membrane query 대 binary query | graded membrane 인터페이스 자체의 이득인가 | **15** |
| **높음** | 같은 두 경로를 단순 addition/concatenation 또는 late fusion으로 결합 | query를 공급하는 비대칭 결합이 중요한가 | **15** |
| **상보성 주장에 필요** | parameter/연산 예산을 맞춘 단일 경로 대조 | 두 경로 효과가 단순 capacity 증가인가 | 조건 하나당 **15** |
| **LIF·학습 필요성을 주장할 때** | 초기 Neocortex 고정 + 나머지만 학습, matched non-spiking leaky integrator | 학습된 spiking memory가 꼭 필요한가 | **30** |
| **긴 입력 이득을 핵심으로 삼을 때** | 입력 336에서 기준·기억 없는 대조·층 제거·전체 제거의 checkpoint 민감도 확인 | 초기 checkpoint 선택에 얼마나 의존하는가 | 4 dataset × 3 seed × 4 model = **48** |

binary query 대조는 특히 주의해야 합니다. **추가 query projection이나 반복 time step의 query LIF를 다시 넣으면 이전의 혼합 대조가 반복됩니다.** 공통 인터페이스에서 query 직전의 thresholding 유무를 중심으로 설계해야 합니다.

학습 없이 먼저 할 수 있는 검증도 있습니다.

- 현재 token과 normalization을 고정하고 과거만 교체하여 membrane과 실제 query의 변화를 측정.
- 실제 query와 hippocampus의 attention 전·후 state에 동일 probe 적용.
- 현재 token 정보와 실제 query perturbation 크기를 맞춘 과거 정보 제거.
- 기존 checkpoint에서 synaptic 연산, neuron update, attention 연산, latency를 같은 범위로 재평가.

**실행 순서는 positional encoding 대조와 Neocortex 단독 대조의 30 run이 먼저입니다.** 그다음 논문의 중심이 membrane query라면 binary query 대조를, 비대칭 결합이라면 fusion 대조를 우선하면 됩니다. 양쪽 단독 경로보다 좋다는 결과만으로 엄밀한 synergy까지 입증되는 것은 아니므로 capacity 대조도 필요합니다.

## 5. 논문 contribution 목록 제안

### 지금 증거로 쓸 수 있는 판

- **We present an asymmetric dual-path spiking architecture in which token-aligned membrane dynamics supply history-conditioned queries to a parallel spiking-attention pathway, without explicit positional encoding.**  
  한국어 뜻: token 순서에 맞춘 membrane 동역학이 병렬 spiking attention 경로에 과거 의존적인 query를 공급하는, 명시적 positional encoding 없는 비대칭 두 경로 구조를 제안한다.

- **We quantify linearly decodable past-token content in the query-generating membrane state and separate the contributions of inter-token state propagation and weight training through matched controls.**  
  한국어 뜻: query를 생성하는 membrane state에서 선형으로 읽을 수 있는 과거 token 내용을 정량화하고, 대조 실험으로 token 사이 state 전달과 weight 학습의 기여를 구분한다.

- **Our diagnostic evaluation distinguishes memory retention, test-time reliance, and predictive benefit, showing that decodable history and sensitivity to state disruption do not by themselves establish an accuracy advantage.**  
  한국어 뜻: 진단 평가를 통해 기억의 보존, test-time 의존성, 예측 이득을 구별하고, 과거를 읽을 수 있고 state 교란에 민감하다는 사실만으로 정확도 이득이 확립되지는 않음을 보여 준다.

- **Controlled ablations show a macro-F1 benefit of the full pathway on the evaluated MIT-BIH configuration, while forecasting benefits remain dependent on dataset and input length.**  
  한국어 뜻: 통제된 ablation은 평가한 MIT-BIH 설정에서 전체 경로의 macro-F1 이득을 보여 주며, forecasting 이득은 dataset과 입력 길이에 따라 달라짐을 보여 준다.

이 판의 중심은 **구조 제안과 기전 분석**입니다. “LIF가 기억한다는 최초 발견”, “보편적 정확도 향상”, “CLS의 생물학적 구현”을 contribution에 넣지 않는 것이 좋습니다.

### 빠진 실험이 긍정적일 때 쓸 수 있는 판

아래 문장은 **해당 대조가 실제로 긍정적일 때만** 사용할 수 있습니다.

- **The proposed combination outperforms both capacity-matched single pathways, including a positionally encoded spiking Transformer, demonstrating complementary predictive value under matched training conditions.**  
  한국어 뜻: 제안한 결합은 positional encoding을 사용한 spiking Transformer를 포함한 capacity를 맞춘 양쪽 단독 경로보다 우수하여, 같은 학습 조건에서 두 경로의 상보적 예측 가치를 보여 준다.

- **Pre-reset membrane queries improve prediction over binary queries and simple feature fusion under matched interfaces, identifying the query-mediated interaction as a functional component of the architecture.**  
  한국어 뜻: reset 전 membrane query는 인터페이스를 맞춘 binary query와 단순 feature fusion보다 예측을 개선하여, query를 통한 상호작용이 구조의 기능적 요소임을 보여 준다.

- **Present-controlled and perturbation-matched interventions link retained past-token information to predictive gains, beyond what can be explained by current-token information or generic representation disruption.**  
  한국어 뜻: 현재 token과 perturbation을 통제한 개입은 현재 token 정보나 일반적인 표현 교란으로 설명되는 범위를 넘어, 보존된 과거 token 정보와 예측 이득을 연결한다.

- **Comprehensive operation accounting and hardware measurements establish the accuracy–cost trade-off of the dual-path design, including neuronal state updates and attention computation.**  
  한국어 뜻: neuron state update와 attention 연산을 포함한 비용 집계와 hardware 측정으로 두 경로 설계의 정확도·비용 관계를 확립한다.

## 확인하지 못한 것

- 현재 recipe와 맞춘 positional encoding 켠 Neocortex 제거 model 및 현재 Neocortex 단독 model의 결과.
- capacity를 맞춘 단독 경로, 동일 인터페이스의 binary query, 단순 fusion 대비 현재 결합의 우위.
- 초기 Neocortex를 고정하고 나머지만 학습한 결과와 matched non-spiking leaky integrator 결과.
- 실제 query의 선형 정보와 예측 기여를 현재 token·perturbation 크기까지 통제하여 연결한 결과.
- 실측 전력·latency 및 통계적 동등성·유의성 검정.
- 입력 336 및 MIT-BIH로 확대한 동일 recall probe의 완료 결과.
- SpikF 출판 원문의 방법 절 전체와 비교 논문의 출판 당시 release commit까지 맞춘 구현 대조.
- **현재의 정확한 membrane-query 조합이 모든 선행연구에 없다는 전면적인 novelty 판단.** 위 문헌 판정은 확인한 원문과 공식 code에 한정했습니다.