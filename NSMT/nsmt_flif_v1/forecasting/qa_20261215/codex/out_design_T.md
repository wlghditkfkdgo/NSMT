**질문 1: P32/S32는 MIT-BIH와 ETT 모두 효율 실험으로 시도할 가치가 있지만, 기억 contribution을 살릴 주 실험으로는 권하지 않습니다. 질문 2의 1순위는 ETTh2/ETTm2에서 attention이 최근 96 sample만 보고 Neocortex만 긴 prefix를 읽는 통제 실험입니다.**

먼저 동의하지 않는 부분과 위험부터 적겠습니다.

| 생각·전제 | 감사 판단 |
|---|---|
| “qa15에서 끝점 수는 상관없고 sample 수가 중요했다” | **너무 강합니다.** 끝점 수의 효과를 발견하지 못했으며, sample 수와 함께 overlap·padding·embedding이 바뀌었습니다. |
| “P32/S32와 c8은 sample 수만 다르다” | **아닙니다.** 겹침률은 0%로 같지만 token 수가 6 대 24이고, 끝점·embedding 차원·state 갱신 횟수도 다릅니다. |
| “6 step이면 기억 주장에 불리하다” | 긴 지연을 시험하기에는 불리하지만, **6 step이라는 이유로 기억이 없거나 무용하다고 판단할 수는 없습니다.** 관측하는 beat 전체 길이는 그대로이고 중복 관측이 줄어듭니다. |
| “ETT 과거 격자에서 두 dataset 모두 P32/S32가 test 최상” | **기록에 오류가 있습니다.** raw 재계산에서 ETTh2의 MSE 상대 변화는 P16/S16 **−1.254%**, P32/S32 **−1.167%**입니다. 두 dataset 합산에서 유망했다는 설명은 가능합니다. |
| “global attention이 전체를 보면 state가 할 일이 없다” | 과거 원신호에 대한 **추가 접근권은 없지만**, 압축·inductive bias·학습 용이성·비용 측면의 이득은 가능합니다. “state의 이득은 원리적으로 불가능하다”는 뜻으로 쓰면 안 됩니다. |
| “dataset을 바꾸면 원래 contribution을 살릴 수 있다” | **보장되지 않습니다.** 긴 dataset도 unordered pooling이나 최근 구간으로 풀릴 수 있습니다. 먼저 정보 접근 경로와 강한 대조를 설계해야 합니다. |
| “새 task에서 성공하면 C1의 linear cost도 뒷받침된다” | **별개입니다.** 현재 population LIF 구현은 과거 증분을 매 step 재합산합니다. 실제 구현의 linear-time 주장은 지금도 성립하지 않습니다. |

근거는 [qa15 결과](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/docs/MODI_PROJECT_LOG.md:25348), [ETT 격자](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/docs/MODI_PROJECT_LOG.md:13511), [적분 구현](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/neurons.py:527)입니다. 이번 감사는 HEAD `9cea663ae`에서 파일 읽기·목록 확인·작은 계산만 했습니다. 파일 생성·수정, 학습, checkpoint 추론은 하지 않았습니다.

이하 P는 patch length, S는 stride, N은 token 수, T는 neuronal time step 수, H는 prediction horizon입니다. LIF는 **Leaky Integrate-and-Fire**, SNN은 **Spiking Neural Network**, DNN은 **Deep Neural Network**입니다. `Spikformer(DE)`는 저장소의 **SpikeDE 기반 neuron 구현을 쓰는 Spikformer 비교 model**을 가리킵니다. energy는 **syops(synaptic operations) 기반 추정 energy**이며 실측 전력이 아닙니다.

P32/S32에서 실제로 바뀌는 내용은 다음과 같습니다.

| 항목 | MIT-BIH | ETT, 입력 96 |
|---|---|---|
| 기준 → 후보 | P32/S16 → P32/S32 | P8/S4 → P32/S32 |
| token 수 | 11 → 6 | 24 → 4 |
| padding | 두 설정 모두 마지막 창에 복사 sample 5개 | 후보의 **네 번째 token 전체가 마지막 sample의 복사값 32개** |
| 고정되는 것 | patch 폭·embedding 입력 차원·원신호 범위 | 원신호 범위 |
| 함께 바뀌는 것 | overlap·끝점·갱신 횟수·물리적 decay 간격 | 왼쪽 항목 전부 + patch 폭·embedding·flatten head 크기 |
| 주된 질문 | 넓은 patch를 유지하면서 중복 처리를 줄여도 되는가? | 더 적은 token과 작은 head로 정확도·비용 균형을 개선하는가? |

ETT의 “4 token”은 실제 구간 세 개와 순수 padding token 하나입니다. 첫 재검증에서는 과거와 같은 padding을 유지하되, 이를 **네 개의 독립적인 관측 구간**으로 설명하면 안 됩니다. padding 제거는 별도의 후속 조건입니다.

또한 MIT-BIH에서 stride를 두 배로 하면 같은 τ의 물리적 decay 시간도 달라집니다. 단순 Euler branch에서 물리적 decay를 맞추려면  
\(\tau_{\rm new}=1/[1-(1-1/\tau_{\rm old})^2]\)이고, 기존 4/8/16/32는 약 **2.29/4.27/8.26/16.25**가 됩니다. 하지만 첫 효율 실험에는 이 조정을 섞지 않는 편이 좋습니다. 이것은 전체 model의 동등성을 보장하는 변환도 아닙니다.

| 목표 | MIT-BIH P32/S32가 더하는 것·한계 | ETT P32/S32가 더하는 것·한계 |
|---|---|---|
| **효율** | 가치가 큼. patch 폭을 보존하면서 token 처리를 줄임. 다만 Spikformer도 같은 이득을 얻을 수 있음 | 가치가 있음. 과거 syops는 약 1/5. 현재 recipe에서도 유지되는지 확인 필요 |
| **기억 / T=N** | 효율적인 짧은 sequence memory 사례는 가능. long-context 근거로는 약함 | 실제 관측 patch가 세 개라 기억 기전 시험으로는 매우 약함 |
| **qa15 원인 분리** | “높은 overlap 없이도 32-sample patch의 이점이 유지되는가”를 시험. overlap의 순수 인과 효과는 식별 못 함 | qa15는 MIT-BIH 결과이므로 직접적인 원인 분리가 아님 |
| **세 과제 목표** | 분류의 accuracy–energy 균형을 개선할 가능성. anomaly detection 근거는 늘지 않음 | forecasting의 효율을 강화할 가능성. 다른 두 과제나 memory 기전의 일반화는 보이지 않음 |

따라서 **효율 설정으로 성공하면서 memory gap은 작아질 수 있습니다.** 이는 모순이 아닙니다. 반대로 같은 P32/S32의 Spikformer가 더 싸고 정확하면, tokenization은 성공했지만 제안 경로의 우위는 실패한 것입니다.

최소 실험은 **(가)와 별도 suite로 단계적으로** 진행하겠습니다.

| 단계 | MIT-BIH 제안 | 판정·비용 |
|---|---|---|
| 작은 선별 | P32/S16·P32/S32 × 전체 model × bias 끔·켬 × seed 42/7/2026 | `VAL=1`, 12 run. 모두 새로 하면 약 **9–11R**의 계획 예산 |
| 효율 확인 | 각 tokenization에서 **전체/bias 끔, 전체/bias 켬, 기억 없음/bias 켬, Spikformer(DE)/bias 켬**, 각각 5 seed | 40 run 전체를 새로 하면 약 **30–36R**. 검증된 동일 protocol 기준 행은 재사용 가능 |
| 기전 후속 | bias 켠 전체가 기억 없음보다 좋아질 때만 Neocortex 제거·순서 섞기 재학습 추가 | 각 조건 5 run. Neocortex 제거는 query 인터페이스를 남기는 `_nqu` 사용 |
| 저장 protocol 확인 | validation으로 설정을 고정한 뒤 `VAL=0`, 고정 30 epoch | 새 P32/S32 네 조건이면 20 run, 약 **10–16R** 추가 |

여기서 **1R은 사용자가 정의한 11-token·30-epoch 전체 model 한 run**입니다. 6-token run을 0.5–0.8R로 잡은 계획용 외삽이며 측정값이 아닙니다. 기억 없음·Spikformer는 더 빠를 수 있습니다. 동시 실행 수가 달랐던 과거 `time_s`를 그대로 GPU-hour로 환산하지 않았습니다.

처음부터 모든 대조 × 두 bias를 넣지 않는 이유는 **이 실험의 우선 목적이 효율**이기 때문입니다. 기억 없음은 유지하되, 제거·shuffle·독립 반복까지 모두 확대하는 일은 (가)와 중복됩니다.

protocol에서 특히 주의할 점이 있습니다.

- `VAL=1`은 train file의 고정 80/20 분할입니다. **5 seed는 5개의 독립적인 data split이 아닙니다.**
- 현재 cosine 학습은 **마지막 epoch**를 `best+model.pt`라는 이름으로 저장합니다. validation-best checkpoint라고 부르면 안 됩니다.
- `VAL=0`에서는 test file이 epoch별 `val` 평가에도 쓰입니다. 고정 30 epoch로 비교하고 결과를 보고 선택을 바꾸지 않아야 하며, 새로운 untouched test 검증으로 표현해서도 안 됩니다.
- qa15와의 비교는 `VAL=1`끼리, 저장 결과와의 비교는 `VAL=0`끼리 해야 합니다.  
  [학습 code](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/train.py:231)

판정은 다음 세 가지를 분리하는 것이 좋습니다.

| 판정 | 제안하는 뼈대 |
|---|---|
| 기존 “뚜렷한 차이” | macro-F1 평균 **+0.5 %p 이상**, 5 seed 중 4개 이상 양수. 기존 운영 규칙의 연장이지 통계적 유의성 판정은 아님 |
| 효율 후보 | 예를 들어 평균 하락 **0.2 %p 이내**, 4/5 seed에서 허용 하락 이내, syops **30% 이상 감소**를 사전 고정. 이는 **새 효율 기준 제안**이며 기존 정확도 채택 기준을 통과했다는 뜻은 아님 |
| 원래 Spikformer 대비 목표 | **같은 tokenization의 bias 켠 Spikformer**보다 정확도와 energy가 모두 좋아야 함. 기존 11-token Spikformer만 이기면 부족 |

seed별 차이와 불확실성도 함께 보고해야 합니다. “뚜렷한 차이 없음”을 정확도 보존이나 non-inferiority 입증으로 바꾸어 쓰지 마십시오.

(가) pool에 합치는 것은 권하지 않습니다. token 수까지 factorial factor로 넣으면 결합 방식·state 전달·bias의 interaction 해석이 커지고, 현재 구현 중인 11-token 기준도 흔들립니다. **실험 등록·판정·산출물은 분리**하고, 계산 자원이 남으면 별도 queue로 실행할 수 있습니다. 시간 비교가 목적이면 동시 실행 부하도 맞춰야 합니다.

ETT는 **현재 최종 recipe 위에서 다시 측정해야 합니다.**

| 항목 | 제안 |
|---|---|
| 범위 | ETTh2/ETTm2 × H96/H720 유지 |
| recipe | 입력 96, head weight decay 10, head dropout 0.1 및 dataset별 나머지 설정 고정 |
| 주 비교 | P8/S4 대 P32/S32, 전체 model과 같은 설정의 Spikformer(DE), 우선 bias 끔 |
| 반복 | seed 42/7/2026으로 시작. 경계 결과일 때 두 seed를 추가하는 규칙을 사전 고정 |
| 최소 신규 run | P32/S32의 두 model × 네 칸 × 3 seed = **24 run**. 기준 행을 재사용 못 하면 최대 48 run |
| 기억 대조 | 첫 효율 단계에서는 생략 가능. memory 문장을 쓰려면 기억 없음과 bias 켠 대조를 별도 추가 |
| 비용 | 후보 24 run은 대략 **6–24R**의 넓은 계획 범위. 현재 recipe에서의 시간은 미측정 |
| 주요 실패 위험 | 작은 head에 강한 regularization이 과할 수 있음. 과거의 test 이득이 사라지거나 Spikformer에도 똑같이 나타날 수 있음 |

과거 결과는 **“이미 관찰한 exploratory evidence로부터 정한 후보”**라고 공개해야 합니다. 과거 validation이 고르지 않았다는 사실은 그대로 남깁니다. 같은 test에 새 seed를 추가해도 사후 선택 이력이 없어지지는 않습니다.

더구나 현재 dropout 0.1도 사용자 결정으로 test를 보고 고른 값입니다. 이 점은 [최종 recipe 결정 기록](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/docs/MODI_PROJECT_LOG.md:17846)에 명시돼 있습니다. 새 비교에서는 추가 patch 탐색 없이 두 설정을 고정하고, 가능하면 기존 train/validation 구간 안의 chronological validation에서 방향을 확인하십시오.

기존 정확도 채택 기준인 **MSE·MAE 각각 0.001 개선**은 그대로 보고하되, 비용 절감을 위해 정확도 손실을 허용하는 별도 기준을 사용할지는 실행 전에 정해야 합니다. 과거 P32/S32도 당시 기준 P32/S16 대비 MAE 개선이 약 0.0006이라 기존 채택 기준에는 못 미쳤습니다.

dataset/task 후보 순위는 **성공 확률 순위가 아니라, 현재 연구에서 먼저 검증할 가치의 순위**입니다. 어느 자연 dataset도 이름만으로 recurrent state의 필요성을 보장하지 않습니다.

| 순위·후보 | state가 담당하도록 만들 수 있는 정보 | 결정적인 대조 | 실패 위험·성공하면 가능한 문장 |
|---|---|---|---|
| **1. ETTh2/ETTm2의 bounded-attention forecasting** | attention과 head는 최근 96만 읽고, Neocortex만 이전 prefix를 읽음. bias는 보지 못한 prefix의 sample별 내용을 복원하지 못함 | prefix 경계 reset, 같은 길이의 내용 없는 prefix, prefix shuffle 재학습, local·global Spikformer, bias 켬 | **위험 중상:** 긴 과거가 불필요하거나 state가 보존하지 못할 수 있음. 성공: “A token-stepped membrane pathway improves forecasting by carrying information beyond a fixed attention context.” |
| **2. MIT-BIH record 단위 causal beat stream** | hippocampus는 현재 beat 또는 최근 소수 beat만 읽고, state는 이전 beat 형태·RR context를 전달 | 현재 beat만, 현재 beat+causal RR 요약, beat 경계 reset, 과거 beat shuffle, 같은 길이의 무관한 history, bias 켬 | **위험 높음:** inter-patient 성능 바닥·RR 요약으로 충분할 가능성. 성공: “State carried across beats improves subject-independent classification beyond current-beat morphology and causal interval summaries.” |
| **3. CinC 2017의 제한된 attention을 이용한 record 분류** | 최근 몇 beat 밖의 rhythm evidence를 state로 전달. 단, 전체 token pooling을 남기면 이 조건이 무너짐 | memoryless, order shuffle 재학습, unordered pooling·RR 통계, 위치만 준 query, local·global attention | **위험 중상:** 순서가 아니라 관측량·불규칙성 통계만 유효할 수 있음. 성공: “Membrane state aggregates rhythm evidence outside the local attention window.” 순서 대조도 이겨야 `order-sensitive`를 추가 |
| **4. UEA EigenWorms, 보조로 SelfRegulationSCP1** | 긴 prefix를 순차 처리하고 마지막 구간에서만 판독. global attention·전체 pooling과 별도 비교 | prefix crop, prefix shuffle 재학습, order-blind pooling, boundary reset, bias 켬 | **위험 높음:** 긴 sequence가 곧 긴 기억 요구는 아님. 성공: “Under bounded attention, neuronal state preserves useful context for long-sequence classification.” |
| **5. MSL/SMAP의 causal contextual anomaly detection** | 최근 구간만으로 정상·비정상을 가르기 어려운 regime 정보를 state에 유지 | local predictor/reconstructor, reset, 시간 정렬을 보존한 무관한 prefix, 단순 통계 baseline, 동일 false-alarm 조건 | **위험 매우 높음:** point anomaly나 센서별 분포만으로 충분할 수 있음. 성공: “Historical neuronal state improves detection of contextual anomalies under a fixed observation window.” |

2번의 RR은 **연속한 두 R-peak 사이 시간 간격**입니다. 이때 “과거만”은 다음 beat의 간격이나 record 전체 평균을 쓰지 않는다는 뜻입니다.

로컬 data는 직접 목록을 확인했습니다.

| 후보 | 확인한 data·준비 상태 | data/code 작업량·예비 비용 |
|---|---|---|
| ETT | `forecasting/dataset/ETT-small/`의 네 CSV. Electricity·Traffic·Weather 등도 있음 | data 작업 적음, 경로 분리 code는 중간. 첫 관문 18 run, 아래 상세 |
| MIT-BIH stream | `NSMT/nsmt_flif_v1/classification/dataset/mitdb/raw/` **144개 파일**, `mitdb_beats_mlii.npz` | **원본을 새로 받을 필요 없음.** record-aware batching·state 전달·split 수정은 큼. 18-run pilot을 잡으면 대략 **10–60R**, 미측정 |
| CinC | `dataset/cinc2017/training2017/`, `REFERENCE-v3.csv`, `cinc2017_v3_125hz.npz` | 기존 loader 재사용 가능. 판독·attention 제한 변경은 중간. 18-run pilot 약 **20–90R**, 미측정 |
| UEA | `classification/dataset_pt/`에 **30 dataset의 train/test 파일 쌍**, 원본 디렉터리도 있음 | preprocessing·중복·split 확인 필요. patch화 후 18-run pilot 약 **3–60R**로 불확실성이 큼 |
| anomaly detection | `anomaly_detection/dataset/`의 MSL·SMAP·SMD·PSM·SWaT 디렉터리 | causal scoring·경계·평가 설계 작업 큼. entity 일부의 18-run pilot 약 **20–100R**, 전체 suite 비용 아님 |

위 범위는 예산용 외삽입니다. dataset 크기, epoch 상한, embedding 폭, 현재의 이차적 history 계산 때문에 **token 수만으로 실행 시간을 예측할 수 없습니다.**

baseline과 사용자 제약에서는 다음이 중요합니다.

| 후보 | 비교할 baseline·문헌 수치 상태 | 사용자 제약과의 관계 |
|---|---|---|
| ETT | 기존 고정 DNN 문헌 행 유지. SNN은 동일 protocol의 Spikformer(DE), 문헌의 **SpikF(Spiking Fourier Network)**·SpikeRNN·iSpikformer. 새 bounded protocol의 직접 비교 수치는 별도로 필요 | ETTh2/ETTm2 범위 유지 가능. Electricity로 넓히면 범위 확대이며, 기존 ETT 결과를 대체한 것처럼 합산하면 안 됨 |
| MIT-BIH stream | causal RR 요약을 붙인 classifier, 같은 beat encoder의 recurrent baseline, Spikformer. inter-patient DNN·SNN 수치는 있으나 미래 beat·split·class가 달라 직접 비교가 어려움 | 분류 축은 유지. 기존 187-sample CSV 표와는 **다른 benchmark protocol** |
| CinC | CNN 및 CNN–LSTM 문헌, 저장된 Spikformer·query model. 공식 점수는 Normal/AF/Other의 평균 F1이며 네 class macro-F1과 다름 | **11-04 “보조 근거만” 결정과 충돌.** 현 결정을 유지하면 보조 실험까지만. 주 결과 승격은 사용자 결정 변경이 필요 |
| UEA | Log-NCDE, LRU(Linear Recurrent Unit), S5 등과 PMSN(Parallel Multi-compartment Spiking Neuron). 비교 가능한 문헌 표가 있음 | 분류 축 유지 가능하지만 MIT-BIH를 대체할 새 main benchmark 선택이 됨 |
| anomaly detection | 기존 고정 문헌 표, 동일 protocol의 Spikformer, 단순 통계·PCA(Principal Component Analysis) 진단 대조 | 세 과제 목표에 가장 직접적이나, 현재 근거로 memory 성공 가능성이 가장 낮음 |

문헌 존재는 [SpikF 원문](https://proceedings.mlr.press/v267/wu25m.html), [CinC CNN–LSTM 연구](https://arxiv.org/abs/1710.06122), [PMSN Table IV](https://arxiv.org/html/2408.14917v2), [Log-NCDE](https://arxiv.org/html/2402.18512v4)에서 확인했습니다. PMSN의 EigenWorms/SCP1 accuracy는 각각 **95.0/88.7%**입니다. 다만 Log-NCDE는 EigenWorms의 중복 sequence 23개를 제거했다고 명시하므로, 로컬 `.pt`가 동일한 전처리라는 확인 없이 숫자를 직접 비교하면 안 됩니다.

MIT-BIH stream에는 이미 실패한 출발점이 있습니다. 저장소의 **MIT-BIH inter-patient 진단(MBIP)**은 S-class F1이 약 **3–6%**여서 memory 필요성을 판정하지 못했습니다. 먼저 validation에서 현재 beat+causal RR baseline이 바닥을 벗어나는지 확인해야 합니다. [과거 설계·결과](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/docs/MODI_PROJECT_LOG.md:11838)

또 record 201과 202는 같은 환자입니다. 기존 실험처럼 한쪽을 validation, 다른 쪽을 test에 두어도 엄격한 subject-independent model selection은 아닙니다. 같은 partition으로 묶은 평가가 필요하며, 그 경우 기존 DS1/DS2 문헌과의 차이도 밝혀야 합니다. [PhysioNet 공식 설명](https://physionet.org/content/mitdb/1.0.0/)

PPG와 Sleep을 순위에서 뺀 이유도 분명합니다.

| 후보 | 이번에 앞세우지 않는 이유 |
|---|---|
| **PPG-DaLiA** | `dataset/ppg_dalia/processed/logncde_seed0.npz`가 있고 과거 local attention 실험도 있음. 그러나 **10-29 사용자 결정으로 보류**, 주 memoryless 대조가 미완이라 음성 결과로 확정할 수도 없음. 과거 일부 run은 41,017–55,179초였고, label은 8초 평균 심박이라 성공해도 우선 tracking·smoothing 주장 |
| **Sleep-EDF** | `dataset/sleep_edf20/`에 raw·spectrum cache가 있음. context 이득은 관찰했지만 현재 계열에서 order/memory의 뚜렷한 이득은 확인하지 못함. 재시도하려면 local 접근과 smoothing 대조가 달라져야 함 |
| **Exchange** | 지정 MODI 기록에서는 관련 문헌·다른 세션 실행 언급을 찾았지만, 이 계열의 직접적인 순서 실험 결과를 확인하지 못함. 따라서 “이미 memory 요구가 확인된 후보”로 올리지 않음 |
| **SHD** | 기존 제외 결정 유지 |

PPG의 상태는 [보류 기록](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/docs/MODI_PROJECT_LOG.md:3917), Sleep의 상태는 [기억·순서 대조 결과](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/docs/MODI_PROJECT_LOG.md:14126)에 근거합니다.

**처음 할 하나는 ETT의 “attention 밖 prefix” 실험으로 정하겠습니다.** 성공 가능성이 높아서가 아니라, data 준비가 끝났고 기존 ETT 범위를 유지하면서 실패 이유를 가장 명확하게 나눌 수 있기 때문입니다.

첫 입력은 336, attention에 보이는 최근 구간은 96, patch는 현재와 같은 P8/S4로 고정합니다. 처음부터 720까지 늘리지 않습니다.

| 요소 | 첫 설계 |
|---|---|
| data | ETTh2·ETTm2, 우선 H96. 통과 후 H720 |
| hippocampus | 최근 96 sample의 24 token만 embedding·attention에 입력 |
| Neocortex | 앞선 240 sample의 prefix와 최근 96을 순차 처리 |
| query | 최근 24 token에 대응하는 membrane만 hippocampus로 전달 |
| head | 최근 24개 출력만 flatten. 긴 prefix의 출력은 직접 읽지 않음 |
| bias | 주 기전 비교는 **켬**. 성공 후 끔 조건으로 `without positional encoding` 범위를 확인 |
| normalization | input normalization은 모든 조건에서 최근 96의 통계로 통일. prefix가 normalization 통계로 우회 전달되지 않게 함 |
| 경계 | prefix/suffix를 걸치는 patch 제거. prefix 내부 끝 padding도 하지 않음 |
| 실제 step 수 | prefix 59 + 최근 24 = **83**. 기존 입력 336의 84-token 설정과 다르다고 명시 |
| 학습 | head wd 10·dropout 0.1부터 시작하되, 새 normalization 등으로 **새 protocol**임을 명시 |

여기서 attention은 최근 96 안에서는 전체를 볼 수 있습니다. 외부 prefix에 대한 접근만 제한하므로, 처음부터 복잡한 sliding sparse attention을 구현할 필요가 없습니다.

조건은 다음처럼 두 단계로 나눕니다.

| 조건 | 목적 | 시점 |
|---|---|---|
| **긴 history 전달** | 제안 조건 | 첫 관문 |
| **prefix 경계에서 state reset** | 최근 96 안의 정상적인 기억은 유지하면서, 그 이전 history만 제거 | 첫 관문 |
| **global Spikformer** | prefix가 attention에 직접 보이면 도움이 되는지 확인. head는 동일하게 최근 24개 출력만 읽음 | 첫 관문 |
| **같은 길이의 내용 없는 prefix** | 추가 step·충전·위치 신호만으로 설명되는지 확인 | 통과 후 |
| **prefix만 섞어 재학습** | 최근 96은 그대로 두고 먼 history의 순서 기여 확인 | 통과 후 |
| **최근 96만 보는 Spikformer** | 실제 accuracy–energy 기준 | 통과 후 |
| token마다 memoryless | 모든 token 간 기억의 총효과. 위 boundary-reset 대조를 대신하지 못함 | 후속 |
| 동일 인터페이스의 일반 LIF·단순 exponential filter | population 동역학이 단순한 압축·평활보다 필요한지 확인 | 기전 성공 후 |

내용 없는 prefix는 train에서 정한 고정 입력을 같은 횟수만큼 넣어야 합니다. inference에서만 0으로 바꾸는 비교는 distribution shift가 섞입니다. 마찬가지로 shuffle은 재학습 대조가 주이고, inference perturbation은 보조 진단입니다.

판정은 다음 순서가 좋습니다.

1. **추가 과거의 기회가 있는가?** global Spikformer가 최근-only 조건보다 나아지는지 봅니다. 여기서도 이득이 없으면 ETT의 해당 조건을 memory 검증장으로 고집할 이유가 약합니다.
2. **그 정보를 state가 전달하는가?** 긴 history 조건이 boundary-reset과 내용 없는 prefix를 모두 이겨야 합니다.
3. **순서도 필요한가?** prefix shuffle 재학습보다 좋아야 합니다. 못 이기면 `history aggregation`까지만 주장합니다.
4. **그 방식이 경쟁력 있는가?** local Spikformer 대비 정확도와 energy를 함께 보고, global Spikformer 대비 accuracy–energy trade-off를 평가합니다.
5. **direct query의 역할인가?** (가)의 결과에 따라 같은 정보 접근 조건의 late additive fusion을 추가합니다. 이 비교가 없으면 이득을 direct query 연결 자체에 귀속하지 않습니다.

forecasting의 운영 문턱은 기존과 연결해 **평균 상대 MSE 개선 1% 이상과 seed 방향**, 채택 기준은 **MSE·MAE 각각 0.001 개선과 energy 상한**으로 시작할 수 있습니다. 두 dataset을 합친 평균뿐 아니라 dataset별 방향도 요구해야 합니다. ETTh1/ETTm1에서 좋았던 과거 결과로 ETTh2/ETTm2의 사전 기대를 높이지 않겠습니다.

제 사전 예상 순서는 다음입니다.

| 가능성이 높은 순서 | 예상 |
|---|---|
| 1 | 긴 history 전달과 boundary-reset 사이 차이가 기존 문턱에 못 미침 |
| 2 | 실제 prefix는 도움이 되지만 shuffle과 차이가 작음: 순서보다 aggregation |
| 3 | bias를 켜도 실제·정상 순서 prefix가 두 대조를 이김: 가장 강한 성공 |

첫 epoch가 best라는 사실 자체는 실패 판정이 아닙니다. 다만 과거 입력 336 문제를 반복하지 않도록 **checkpoint 선택 시점·validation 곡선·마지막 checkpoint 방향을 사전 보고 항목**으로 두고, test를 보고 학습 schedule을 바꾸지 않아야 합니다.

code상으로는 실현 가능합니다. 단순 env 변경만으로는 안 됩니다.

| 현재 code | 필요한 opt-in 변경 |
|---|---|
| `_tokens_mc()`가 두 경로에 같은 token 집합 제공 | prefix와 최근 구간을 분리하고 Neocortex step 수·hippocampus token 수를 따로 관리 |
| `Forecaster.step_features()`가 같은 길이의 query와 token 사용 | 긴 Neocortex 출력 중 최근 구간의 query만 선택 |
| `Forecaster.forward()`가 전체 입력으로 normalization하고 전체 출력을 flatten | 최근 96의 통계·최근 출력만 사용 |
| Neocortex의 BatchNorm이 token 축을 합쳐 통계 계산 | 새 경로에서는 token-local normalization 등으로 prefix의 batch-statistics 우회 경로 차단 |
| 기존 memoryless는 매 token reset | **prefix/suffix 경계에서만** branch·soma·history를 reset하는 대조 추가 |
| neuron kernel 길이가 기존 N에 묶임 | 83-step Neocortex 길이로 생성·검사 |

핵심 위치는 [Forecaster](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/forecast_wrap.py:98), [token 생성·Neocortex 경로](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/model.py:1424), [Neocortex normalization](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/model.py:501)입니다.

기본 경로의 bit 보존은 **새 wrapper/option의 기본값을 꺼짐으로 두고 기존 생성·forward 순서를 그대로 호출하는 방식**이 가장 안전합니다. 기본 경로에는 새 random 초기화나 dropout 호출을 추가하지 않습니다. 구현 후에는 기존 commit과 parameter·RNG(Random Number Generator) state·train/eval 출력·BatchNorm buffer·gradient·한 optimizer step을 비교해야 합니다. 이번 감사에서 이 검사는 **not run**입니다.

새 경로에서는 “prefix를 바꿔도 boundary-reset 대조의 최근 표현·출력이 변하지 않는다”를 반드시 검사해야 합니다. attention mask만 검사해서는 normalization·head 우회를 잡을 수 없습니다.

비용은 첫 관문 **3조건 × 2 dataset × 3 seed = 18 run**입니다. 기존 ETT 시간에서 넓게 외삽하면 약 **7–54R**입니다. 통과 후 여섯 핵심 조건을 5 seed로 완성하면 H96에서 총 60 run이며, H720·입력 720은 그 뒤입니다. 앞 단계가 실패하면 그 확장을 하지 않는 것이 중요합니다.

마지막으로, **task 교체의 필요성은 (가)의 결과에 따라 달라집니다.**

| (가)의 결과 | 해석 | task/protocol 전환 우선순위 |
|---|---|---|
| bias 켠 direct query가 memoryless·위치만 query·late fusion을 모두 이김 | 현재 MIT-BIH에도 history-conditioned query의 유용성 근거가 생김 | **중간.** 새 dataset은 일반화 확인용. 전면 교체는 필요 없음 |
| direct query와 late fusion 모두 state 전달로 좋아지고 둘은 비슷함 | recurrent history의 이득은 있으나 direct query 우월성은 불명확 | **중간.** 새 task에서 state 효용을 확인하되 interface 최상급 주장은 줄임 |
| direct query는 late fusion보다 좋지만 memoryless·위치만 query는 못 이김 | query parameterization·optimization 효과 가능성 | **높음.** 원래 memory 주장을 유지하려면 정보 접근을 통제한 task 필요 |
| bias를 끄면 이기고 켜면 이득이 없음 | 현재 정확도 이득이 bias 설정에 의존 | **높음.** token 수만 바꾸는 탐색보다 bounded-attention 실험 우선 |
| 모든 실용적 gap이 없음 | 현재 과제에서 추가 pathway의 필요성 미확립 | **좁은 새 관문 한 번.** 그것도 실패하면 (라)의 주장 재정리를 우선 |
| late fusion이 더 좋음 | 현재 direct-query 선택을 재검토해야 함 | 새 dataset을 골라 direct query를 구제하기보다 결합 방식을 먼저 결정 |

C1의 **“state가 within-window history를 담고 사용한다”**는 부분은 dataset 교체 없이도 기존 근거로 좁게 유지할 수 있습니다. 반면 **“그 기억이 강한 대조보다 정확도·비용상 유용하다”**를 논문의 중심에 두려면 (가)의 성공 또는 위와 같은 새 검증이 필요합니다. C3의 **“문맥이 길수록 기여가 커진다”**는 별도 길이 interaction 검증이 필요하며, 새로운 task 하나의 성공만으로 복구되지 않습니다.

제 실행 우선순위는 **(가) 완료 → 독립적인 P32/S32 효율 비교 → ETT bounded-context의 작은 관문 → 결과에 따른 (라)**입니다. 다만 현재 구현에 대한 `linear-time`과 실측처럼 읽히는 `power` 표현은 후속 성공을 기다려도 정당해지지 않는 사실 문제입니다.