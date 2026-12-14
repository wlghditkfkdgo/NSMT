**한 줄 결론:** **① token-aligned intrinsic sequence representation, ② history-conditioned membrane-to-attention coupling, ③ competitive forecasting at low estimated synaptic cost**의 **세 contribution**으로 묶는 것이 가장 설득력 있습니다. 중심 novelty는 **“과거를 누적한 neuronal state가 병렬 spiking attention의 query를 직접 결정하는 연결”**입니다.

**나쁜 소식:** 현재 결과로 **“유용한 기억이 정확도를 높인다”, “positional encoding을 대체한다”, “새로운 다중 시간척도 neuron이 우월하다”, “세 과제에서 최고 성능이다”**를 주장하기는 어렵습니다. 세 개의 독립적인 획기적 발명보다는 **하나의 구조적 아이디어를 표현 방식·연결 방식·효율성으로 입증하는 논문**이 정직하면서도 강합니다. 특히 test를 보고 설정을 선택한 문제는 문장 수정만으로 해결되지 않습니다.

파일은 생성·수정하지 않았습니다. 아래 주요 수치는 저장된 결과 행에서 다시 계산했습니다. 문헌 baseline은 저장된 공개 표의 값을 재집계했으며, baseline을 재학습한 것은 아닙니다. 또한 **MIT-BIH의 91.71%는 accuracy가 아니라 macro-F1**입니다. 기준 model의 accuracy는 **98.4244%**입니다. 이하 Spikformer는 저장소의 SpikeDE 기반 LIF 구현을 뜻합니다.

---

**1. Token-aligned intrinsic sequence representation — 후보 1과 5를 합쳐 채택**

> **We formulate token-aligned population-neuron dynamics as an intrinsic, window-local sequence representation, updating each neuronal state once per token without explicit positional encoding or an auxiliary memory objective. On MIT-BIH, this design improves macro-F1 over the tested token-wise repetition control while reducing estimated synaptic-operation energy.**

한국어 요지: **spiking 시간 축을 입력 token의 진행에 사용하여, 별도의 기억 학습 목표 없이도 과거를 포함하는 순서 민감 표현을 만든다.**

**Novelty의 정확한 위치.** “LIF가 과거를 기억한다”는 새 발견이 아닙니다. temporal alignment도 [SeqSNN의 공식 ICML 자료](https://icml.cc/media/icml-2024/Slides/33994_BCkkSko.pdf)에 이미 있습니다. 그 자료는 입력 시간 축과 별도로 spike encoding 시간 축을 둡니다. 따라서 차별점은 **temporal alignment 일반론이 아니라, 별도 population-neuron 경로에서 token 축 자체를 state evolution에 쓰고 attention에 연결하는 구체적인 설계**입니다. SeqSNN 원논문 전체 본문은 접근 제한으로 **확인 못 함**입니다.

다중 시간척도와 compartment 자체도 선행이 강합니다. [dendritic heterogeneity 연구](https://pmc.ncbi.nlm.nih.gov/articles/PMC10766638/)는 여러 branch의 시간척도를 결합하고, [Parametric LIF](https://arxiv.org/abs/2007.05785)는 시간상수를 학습합니다. [Two-Compartment LIF](https://ira.lib.polyu.edu.hk/bitstream/10397/109062/1/29625-Article%20Text-33679-1-2-20240324.pdf)는 soma 발화가 dendritic compartment에도 부분 reset을 줍니다. 우리 설계의 **reset 없는 branch와 reset 있는 soma**는 설명할 만한 차이지만, dendritic heterogeneity와의 구별까지 포함하면 독립적인 neuron 발명으로 내세우기는 약합니다. [Structured State Space model](https://arxiv.org/abs/2111.00396)과 비교해도 누적 state와 fading memory 자체는 novelty가 아닙니다.

**직접 재계산한 근거**

| MIT-BIH 비교·측정 | 재계산 결과 | 해석 |
|---|---:|---|
| 기준 model − token별 입력 4회 반복 | **+0.6295%p** | 세 seed 모두 높음 |
| 위 비교의 synaptic energy 비율 | **0.8031배** | 약 19.7% 감소 |
| 기준 model − 순서를 섞어 재학습 | **+0.6733%p** | 세 seed 모두 높음 |
| 기준 model − state 전달 없이 재학습 | **+0.3533%p** | 등록된 뚜렷한 차이 기준 미충족 |
| 과거 2 / 3 / 4 token 복원, 학습 후 | **0.7969 / 0.7765 / 0.7714** | 위치별 linear probe의 \(R^2\) |
| 같은 복원, 학습 전 weight | **0.7171 / 0.6996 / 0.6827** | BatchNorm 통계 재측정 |
| 학습 전 weight에서 state 전달 제거 | **0.3953 / 0.2333 / 0.1498** | 과거 복원력이 크게 감소 |

10 token 전에서도 기준 model의 \(R^2\)는 **0.8973**, 현재 token만 사용하면 **0.0366**이었습니다. 다만 이것은 **11-token 입력창에서 측정한 normalized token 복원**이지, 일반적인 long-term memory 용량이 아닙니다. 학습 전 대조에서도 **probe는 학습**하므로 “학습 없이 과거를 복원한다”는 표현도 피해야 합니다.

(근거: [반복 대조 원자료](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-kdabl/raw.txt), [순서·state 전달 대조 원자료](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-ctl/raw.txt), [과거 복원 측정 원자료](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-probec/p-shard0of1.jsonl))

**근거의 세기: 중간.** 과거를 담는다는 근거는 강합니다. 그러나 반복 대조는 **반복 횟수와 token 사이 state 전달을 함께 바꾸므로**, +0.6295%p 전체를 기억의 효과로 돌릴 수 없습니다. ETT에서도 기준 model의 상대 MSE 변화는 순서 섞기 대비 **−0.4925%**, state 전달 제거 대비 **−0.1029%**, token별 반복 대비 **−0.3225%**로, 모두 등록된 뚜렷한 차이 기준에 미달합니다.

**강하게 쓸 수 있는 범위:** “intrinsic temporal inductive bias를 실제 sequence representation으로 활용했다”와 “MIT-BIH의 명시된 반복 대조보다 좋은 성능·비용 조합”입니다. **“모든 spiking Transformer는 입력을 단순 반복한다”, “기억 때문에 정확도가 향상됐다”, “최초의 neuron 기반 기억”**은 과장입니다.

또한 “token당 한 step”은 **각 branch와 soma의 시간 진행**을 뜻합니다. neuron 전체에 산술 연산 한 번이라는 뜻이 아닙니다. 현재 구현은 과거 증분을 매 step 재합산하므로 **실행 코드의 선형 시간 복잡도**도 주장하면 안 됩니다. 선형 recurrence로 구현 가능한 동역학과 현재 구현을 구별해야 합니다.

(근거: [현재 적분 구현](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/neurons.py:524))

**최소 추가 실험:** 기존 대조에 **token당 4회 반복하되 token 사이 state는 유지하는 조건**을 세 seed 추가하십시오. token당 누적 decay도 맞추면, 반복 횟수의 효과와 state 전달의 효과를 지금보다 분명하게 분리할 수 있습니다. 이것은 contribution 자체가 아니라 위 설계를 뒷받침하는 검증입니다.

---

**2. History-conditioned membrane-to-attention coupling — 가장 중요한 contribution**

> **We directly use the last neocortical soma’s pre-reset membrane potential as the query of a parallel spiking attention pathway, without a query projection or query neuron. Path-specific interventions establish a computational route through which earlier inputs influence later queries and downstream predictions.**

한국어 요지: **느린 경로의 누적 상태를 빠른 경로의 최종 출력에 단순히 더하는 대신, 무엇을 참조할지 결정하는 query에 직접 연결한다.**

**Novelty의 정확한 위치.** [Spikformer](https://arxiv.org/abs/2209.15425)는 spike-form query/key/value를 사용합니다. [Spike-driven Transformer](https://arxiv.org/abs/2307.01694)는 membrane shortcut과 spike-driven attention의 선례입니다. 따라서 membrane shortcut이나 spike attention 자체는 우리 기여가 아닙니다.

또한 [recurrent network와 attention의 결합](https://arxiv.org/html/1409.0473v7)은 이미 recurrent hidden state로 attention을 조건화합니다. **“history-conditioned attention 최초”도 성립하지 않습니다.** 방어 가능한 차별점은 다음 조합입니다.

- token 순서로 진행하는 population-neuron state;
- 마지막 soma의 **pre-reset analog membrane**;
- query projection과 query neuron 없이 직접 연결;
- 별도 시간 축에서 병렬 token 처리를 하는 spiking attention.

**이 정확한 조합의 선행은 이번 확인 범위에서 찾지 못했지만, 그것만으로 “first”를 입증한 것은 아닙니다.**

“fast spikes + slow memory”도 [dual memory pathway 연구](https://www.nature.com/articles/s42256-026-01255-3)에 선례가 있습니다. 해당 연구는 초록 수준으로 확인했으며 본문 전체는 **확인 못 함**입니다. 그리고 [complementary learning systems](https://pubmed.ncbi.nlm.nih.gov/7624455/)의 핵심은 서로 다른 **학습 속도와 기억 통합**입니다. 우리 결과는 이를 입증하지 않으므로 **“complementary-learning-systems-inspired architecture”**까지가 적절합니다.

**직접 재계산한 근거**

| 측정 | 결과 | 뒷받침하는 것 |
|---|---:|---|
| 기준 − Neocortex 층 제거·query interface 유지 | **+0.6713%p** | 경로 전체의 유용성 |
| 과거 원신호 개입 후 뒤 표현 변화 | **0.0699 / 0.0709 / 0.0778** | 위치별 spread로 정규화 |
| 같은 개입에서 state 전달을 끈 경우 | **세 seed 모두 0** | 전달 경로 확인 |
| 뒤 query만 바꿨을 때 예측 변경 | **77 / 70 / 57건** | seed별 28,672 평가쌍 |
| 동일 query interface: spike − pre-reset membrane | **−0.0839%p** | 뚜렷한 차이 없음 |
| 동일 interface: post-reset − pre-reset membrane | **−0.3389%p** | 뚜렷한 차이 없음 |

과거 개입은 **뒤 원신호와 hippocampus 입력을 고정한 상태**에서 수행되었습니다. 따라서 “과거 → 뒤 Neocortex 표현 → query → 예측”이라는 **모델 내부 계산 경로**의 근거로 좋습니다. 그러나 다른 sample의 변화량도 비슷한 logit 변화를 만들었으므로 **정답에 유용한 자기 과거의 특이적 이용**까지 증명하지는 않습니다.

(근거: [경로 제거 원자료](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-nqu/raw.txt), [과거 입력 개입 원자료](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-causal), [readout 비교 원자료](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-rdo/raw.txt))

**근거의 세기: 계산 경로는 강함, 독립적인 성능 contribution은 중간 이하.** reviewer는 “query 연결이 단순 fusion보다 좋은가”, “Neocortex 제거 효과가 깊이·비선형 변환 때문 아닌가”, “왜 pre-reset이어야 하는가”를 공격할 것입니다.

**강하게 쓸 수 있는 범위:** **“direct neuronal-state conditioning of spiking attention”**을 제목·그림·abstract에서 강조하십시오. 반면 다음 표현은 피해야 합니다.

- **“sub-threshold query”**: threshold 이상 membrane도 포함합니다.
- **“spike 없이 기억한다”**: 중간 Neocortex spike는 사용됩니다.
- **“pre-reset이 더 정확하고 더 효율적이다”**: 동일 interface 비교에서는 입증되지 않았습니다.
- **“거의 공짜인 기억”**: neuron update 비용이 빠진 표현입니다.

발화율도 바로잡아야 합니다. 기준 model의 저장된 Neocortex 집계 평균은 **0.0821**입니다. 실제 다음 층에 전달되는 embedding과 첫 Neocortex 층 spike의 평균 발화율은 각각 약 **0.0239, 0.0518**입니다. 단일한 “약 0.07”보다 집계 대상을 명시하십시오. 제시한 **“Neocortex의 비용 몫 약 5%”는 동일한 포함 범위·분모로 재확인하지 못했으므로 핵심 근거에서 제외**하는 것이 좋습니다.

**최소 추가 실험:** Neocortex와 hippocampus를 그대로 두고 **direct query coupling 대 additive fusion**만 바꾼 조건을 세 seed 비교하십시오. 이는 “두 경로를 만든 것”을 넘어 **왜 이 연결 위치가 중요한가**를 가장 직접적으로 보강합니다.

---

**3. Competitive forecasting at low estimated synaptic cost — 범위를 좁혀 채택**

> **Across 16 ETT dataset–horizon settings, our model achieves lower mean MSE and MAE than the reported SpikF results and five non-spiking baselines. Under the recorded synaptic-operation accounting, its mean estimated energy is 2.22% of SpikF’s reported value.**

한국어 요지: **ETT에서 경쟁력 있는 예측 오차를 매우 작은 synaptic-operation energy 추정치로 달성한다.**

**Novelty의 정확한 위치.** 저에너지 forecasting 자체는 [SeqSNN](https://proceedings.mlr.press/v235/lv24d.html)과 [SpikF](https://github.com/WWJ-creator/SpikF/blob/main/README.md)의 기존 목표입니다. SpikF는 Fourier 기반 attention-free 설계입니다. 우리 기여는 **앞의 neuronal-state/attention 구조가 제공하는 성능·비용 조합**이지, 새로운 에너지 계산법이 아닙니다.

또한 [SpikySpace](https://arxiv.org/abs/2601.02411) 같은 spiking state space model도 큰 에너지 절감을 보고합니다. 따라서 2026년 시점에 **“strongest published spiking forecaster”나 “state of the art”라고 SpikF를 대표시키는 표현은 삭제**해야 합니다.

**직접 재계산한 근거**

기준 model은 16개 설정 × 세 seed, 총 **48개 결과 행**을 평균했습니다.

| 모델 | 평균 MSE | 평균 MAE |
|---|---:|---:|
| **기준 model** | **0.368169** | **0.380384** |
| SpikF | 0.370000 | 0.381875 |
| iSpikformer | 0.387500 | 0.392750 |
| PatchTST | 0.380875 | 0.396875 |
| FEDformer | 0.407375 | 0.427563 |
| ETSformer | 0.425625 | 0.432000 |
| Autoformer | 0.465063 | 0.458625 |
| Informer | 1.960688 | 1.016875 |

- SpikF 대비 평균 MSE 감소: **0.4950%**.
- SpikF 대비 평균 MAE 감소: **0.3904%**.
- SpikF보다 MSE가 낮은 설정: **10/16**.
- 평균 synaptic-operation energy: **20.1336 대 907.9875 µJ**, 비율 **0.022174**.

(근거: [예측 길이 96 원자료](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/results/flif-v1-ett-hdrop0.1h96/raw.txt), [예측 길이 192·336 원자료](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/results/flif-v1-ett-hd01-mid/raw.txt), [예측 길이 720 원자료](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/results/flif-v1-ett-hdrop0.1/raw.txt), [문헌 baseline과 energy 표](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/results/flif-v1-ett-hd01-summary.md))

**근거의 세기: 중간.** 저장된 표의 산술은 강하지만, 작은 성능 차이·문헌값 비교·test 기반 dropout 선택 때문에 일반화된 우월성 근거는 약합니다. 16개 설정도 완전히 독립적인 16개 dataset이 아닙니다.

**강하게 쓸 수 있는 범위:** **“competitive forecasting with substantially lower estimated synaptic-operation energy”**입니다. 성능 차이보다 비용 차이를 강조하는 것이 낫습니다. 다만 **“실제 소비전력이 98% 감소했다”, “45배 빠르다”, “모든 설정에서 더 정확하다”**는 안 됩니다.

MIT-BIH는 별도 이야기입니다. positional bias 없는 Spikformer 대비 **+0.5129%p**, synaptic energy **1.0420배**지만, neuron update 추정치를 포함하면 비용 비율은 **1.1147배**입니다. positional bias를 켠 Spikformer 대비로는 기준 model이 **−0.3805%p**입니다. 따라서 MIT-BIH를 같은 efficiency 승리 문장에 묶지 마십시오.

**최소 추가 실험:** 대표 입력 크기 하나에서 기준 model과 SpikF를 **동일한 연산 포함 범위로 재계측**하십시오. attention 행렬곱, population state update, 메모리 접근 및 latency를 포함해야 합니다. 성능 주장을 올리는 최소 보완은 **아직 설정 선택에 쓰지 않은 dataset에서 고정 설정으로 비교**하는 것입니다.

---

**후보 2의 positional encoding 관찰은 어디에 넣을 것인가**

독립 contribution보다는 **첫 contribution의 중요한 empirical finding**으로 넣겠습니다.

> **On MIT-BIH, the observed interaction is consistent with partially overlapping task benefits of token-aligned neuronal dynamics and relative position bias.**

| MIT-BIH 경로 | Bias 끔 macro-F1 | Bias 켬 macro-F1 | 변화 |
|---|---:|---:|---:|
| 기준 model | 91.7133 | 91.6879 | **−0.0254%p** |
| state 전달 없이 재학습 | 91.3600 | 91.8431 | **+0.4832%p** |
| Neocortex 층 제거·interface 유지 | 91.0420 | 91.6073 | **+0.5653%p** |
| Spikformer | 91.2004 | 92.0938 | **+0.8935%p** |

Neocortex 층의 이득은 bias가 없을 때 **+0.6713%p**, 있을 때 **+0.0806%p**입니다. 차이는 **0.5907%p**지만, seed 하나를 제외하면 등록된 interaction 문턱을 넘지 못합니다.

(근거: [bias를 켠 경로별 원자료](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-pe1/raw.txt), [bias를 켠 Spikformer 원자료](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-pe1sf/raw.txt))

이것은 **흥미로운 interaction**입니다. 그러나 bias의 marginal gain이 없다는 사실만으로 redundancy나 동일 기전을 증명하지는 않습니다. neuron dynamics로 위치 정보를 만든다는 일반 아이디어도 [Central Pattern Generator 기반 positional encoding](https://arxiv.org/html/2405.14362v1)에 선례가 있습니다. 우리 쪽의 흥미는 **외부 위치 신호를 만드는 별도 장치 없이, 내용에 따라 달라지는 state 경로에서 이 현상이 관찰된다**는 점입니다.

이를 강화할 최소 실험은 **고정된 다른 classification dataset에서 같은 네 경로 × bias 유무 interaction을 재현**하는 것입니다. Spikformer의 bias를 켠 결과는 반드시 같은 표에 남겨야 합니다.

---

**사용자 후보 여섯 개의 판정**

| 후보 | 판정 | 이유 |
|---|---|---|
| Time-as-token | **수정 채택** | 설계 원리로 강함. 최초성·기억만의 정확도 이득은 제외 |
| Intrinsic dynamics make explicit PE redundant | **수정·흡수** | redundancy 대신 MIT-BIH의 부분적 이득 중복 |
| History-conditioned analog query | **핵심 채택** | 가장 구체적인 구조 차별성. readout 우월성은 제외 |
| Accuracy at a fraction of energy | **범위 제한 채택** | ETT와 추정 synaptic cost에 한정 |
| Memory by construction | **첫 후보에 통합** | 좋은 기전 근거지만 기존 recurrent dynamics의 성질 |
| 짧은 patch에서 상대 이득 증가 | **주요 contribution 기각** | 사후 관찰이고 token 수·patch 문맥이 혼재 |

마지막 후보의 **숫자 자체는 확인됩니다.**

| Token 수 / patch 길이 | 기준 model | Bias 없는 Spikformer | 차이 |
|---|---:|---:|---:|
| 11 / 32 | 91.7133 | 91.2004 | +0.5129%p |
| 23 / 16 | 90.2806 | 89.5146 | +0.7660%p |
| 46 / 8 | 89.6785 | 88.3097 | +1.3688%p |

여기서 커지는 것은 **상대 격차**이고, 두 모델의 절대 성능은 모두 내려갑니다. 현재 허용되는 표현은 **“smaller patches produce a larger relative margin against the position-bias-free baseline”**입니다. “긴 문맥에서 기억이 더 유용하다”는 해석은 안 됩니다.

또한 32-sample 문맥을 유지하며 46 token으로 늘린 결과는 기준 대비 **+0.0624%p**, energy 약 **4.21배**입니다. 이 조건의 Neocortex 층 제거 gap도 **+0.3269%p**로, 11 token의 **+0.6713%p**보다 작았습니다. 두 실험은 동일한 조작이 아니므로 하나가 다른 하나를 완전히 반증하지는 않지만, 일반적인 scaling 주장을 지지하지 않습니다.

(근거: [patch 길이별 원자료](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-nswap/raw.txt), [문맥 길이를 유지한 46-token 원자료](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-tok0/raw.txt))

---

**약점을 contribution을 훼손하지 않으면서 다루는 방법**

| 약점 | 논문에서의 처리 |
|---|---|
| Bias를 켠 Spikformer가 더 높음 | 주 비교표에 포함. positional encoding 없는 설계와 우월성을 구별 |
| State 전달만의 정확도 이득 불명확 | 기억의 존재·계산상 영향·재학습 성능 이득을 분리 |
| ETT ablation 효과가 작음 | forecasting 성공을 기억 효과의 증거로 사용하지 않음 |
| Anomaly detection 이점 없음 | 응용 범위와 실패 경계로 보고. 범용 우월성 삭제 |
| Test 기반 설정 선택 | exploratory 결과로 명시. 새 평가 없이는 확증적 claim 제한 |
| 시간상수·readout 변형 차이 불명확 | 기본 설계의 선택 근거로만 사용. 최적성·필수성 주장 삭제 |
| 46 token 비용 증가 | scalability 주장을 제외하고 기준 tokenization의 결과로 한정 |
| 긴 입력 checkpoint 선택 문제 | long-context contribution에서 제외 |

특히 세 가지를 명시하면 논리가 안정됩니다.

1. **“과거를 담는다”와 “과거를 없애고 재학습하면 성능이 낮아진다”는 별개입니다.** 전자는 입증되어도 후자는 입증되지 않을 수 있습니다.
2. **“No clear difference”는 equivalence나 효과 없음이 아닙니다.** 저장소의 판정은 효과 크기와 seed 방향에 대한 운영 규칙이며, 통계적 유의성 검정으로 바꾸어 표현하면 안 됩니다.
3. **window-local history와 장기 학습 기억을 구별해야 합니다.** window 간 기억, consolidation, 선택적 저주파 저장, 학습된 normality는 현재 contribution에서 제외하는 것이 맞습니다.

Anomaly detection의 성능 열세와 입력 336의 checkpoint 문제는 해당 로그에서 확인했지만, 이번 답변에서는 그 전체 원자료를 독립 재계산하지 않았습니다.

(근거: [log 2026-12-10 17:12](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/docs/MODI_PROJECT_LOG.md:19072), [log 2026-12-11 19:12](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/docs/MODI_PROJECT_LOG.md:22484))

---

**놓친 매력적인 후보: membrane과 spike의 서로 다른 linear decodability**

이 관찰은 “memory by construction”보다 **새로운 empirical finding 후보**로 흥미롭습니다.

> **Continuous membrane and spike readouts exhibit complementary linear decodability: membrane readouts better expose token history, whereas pooled spike readouts better expose class labels.**

직접 재계산하면 다음과 같습니다.

| 기준 checkpoint에서 읽는 값 | 과거 2-token \(R^2\) | 과거 4-token \(R^2\) | Class probe macro-F1 |
|---|---:|---:|---:|
| Pre-reset membrane | 0.7969 | 0.7714 | 55.37% |
| Post-reset membrane | 0.7956 | 0.7757 | 59.58% |
| Spike | 0.7205 | 0.7106 | 60.72% |

전체 아홉 checkpoint에서도 **27/27 checkpoint–lag 조합에서 pre-reset membrane의 recall이 spike보다 높고**, **9/9 checkpoint에서 class probe는 spike > post-reset > pre-reset**입니다.

(근거: [동일 입력 전류의 readout 진단 원자료](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/results/flif-v1-qa13-diag/readout-rows-all.json))

이는 **graded state를 query로 읽는 설계의 해석**을 풍부하게 만듭니다. 다만 recall은 위치별 probe이고 class probe는 token 평균을 사용하므로, 아직 **정보의 분리·상보적 task benefit·생물학적 분업**을 입증한 것은 아닙니다. 정확히 같은 선행 결과는 **확인 못 함**입니다.

최소 보완은 **동일한 pooling·정규화·probe 용량으로 비교하고 다른 dataset에서 재현**하는 것입니다. 현재는 두 번째 contribution의 mechanistic finding으로 넣고, 네 번째 독립 contribution으로 승격하는 것은 보류하겠습니다.

---

**전체를 묶는 한 문장과 논리 점검**

> **We couple token-aligned population-neuron states to parallel spiking attention through direct pre-reset membrane queries, yielding an order-sensitive, window-local representation without explicit positional encoding and competitive ETT forecasting at low estimated synaptic-operation energy.**

논리적 연결은 **“어떻게 과거를 표현하는가 → 그 표현을 attention에 어떻게 연결하는가 → 완성된 모델이 어떤 성능·비용을 보이는가”**입니다.

여기에 **“기억이 성능 향상의 원인이다”라는 미검증 화살표를 추가하지 않으면**, 약점들과 모순되지 않습니다. top-tier reviewer에게 가장 매력적으로 보여 줄 장면도 **큰 성능 차이 한 줄**보다는, **과거 입력의 변화가 neuronal state를 거쳐 뒤 query와 예측까지 전달되는 구조도·개입 결과**, 그리고 그 옆에 놓인 **범위를 명시한 forecasting 효율성 표**입니다.