# Dataset 탐색 감사 결과 — Z

## 0. 먼저, 동의하지 않는 전제와 권고

**새로운 dataset을 찾을 가치는 있습니다. 다만 Sleep-EDF나 CinC와 비슷한 생체신호 분류 dataset을 추가하는 것에는 우선순위를 낮게 두겠습니다.** 이번에 찾은 가장 유력한 후보는 다음 세 가지입니다.

| 순위 | Dataset | 가장 직접적으로 검증할 contribution | 추천 강도 |
|---|---|---|---|
| **1** | **CAP Sleep Database** | 사건의 발생 순서와 간격, 반복 이력에 따라 현재의 의미가 달라지는가 | 높음 |
| **2** | **Electric Motor Temperature** | 서로 다른 시간 척도의 입력 이력을 축적하여 현재의 물리적 상태를 추정하는가 | 높음 |
| **3** | **Diverse and Wearable Counting (DWC)** | 앞에서 지정한 동작을 기억하고 이후 관련된 동작만 선택적으로 집계하는가 | 조건부 높음 |
| 4 | Apnea-ECG | 인접한 생리적 문맥을 이용하는가 | 높음, 기존 연구와 연결하기 좋음 |
| 5 | CAMELS-US | 강수·기온의 이력으로 저류와 융설을 반영한 유량을 추정하는가 | 중상, 비용 고려 |

다만 세 가지 전제를 수정해야 합니다.

### ① CinC에서 우리 모델이 계속 졌다는 요약은 후속 실험까지 보면 맞지 않습니다

지정한 commit `1561e94f5`의 `docs/MODI_PROJECT_LOG.md`를 확인했습니다.

| 기록 행 | 실제 결과 |
|---|---|
| 1691, 1923 | 초기 NSMT 계열은 Spikformer식보다 −3.9~−5.3%p |
| 3340 | Spikformer식에서 마지막 4초만 사용하면 −6.1%p, 평가할 때 token을 섞으면 −1.5%p |
| 3590 | Spikformer식의 순서 섞기 재학습 차이 −0.06%p |
| **4663, 4987, 5023–5046** | **query 형태 population LIF는 5-fold에서 67.73%, Spikformer식은 65.74%로 +1.99%p** |
| **5477, 5511–5530** | **population LIF의 기억 몫 +2.40%p, Neocortex 순서 몫 +1.65%p, 순서 없는 축적 몫 +0.74%p** |
| 11533–11537 | 발표된 baseline과의 격차 때문에 사용자가 main result에서 제외 |

여기서 NSMT는 **Neuro-Inspired Spiking Memory Transformer**, LIF는 **Leaky Integrate-and-Fire**입니다. 당시 CinC의 점수는 Normal·Atrial Fibrillation·Other의 F1 평균입니다. [대회 최종 논문 §3](https://archive.physionet.org/challenge/2017/Clifford_et-al-challenge_2017_CinC_paper.pdf#page=3)과 일치합니다.

단, 후속 결과에도 중요한 제한이 있습니다.

- query 형태는 90 epoch, Spikformer식은 30 epoch였습니다.
- 형태를 선택하는 과정에서 fold 0의 test를 이미 확인했습니다.
- memoryless 대조의 Neocortex 발화율이 0.1%까지 떨어졌습니다.
- 당시 query 형태와 현재 논문의 pre-reset membrane query는 구별해야 합니다.

따라서 제가 내리는 판정은 **CinC에는 Neocortex가 활용할 수 있는 순서 정보의 긍정적 관측이 있다**입니다. 그 정보가 과제 해결에 필수적이거나 현재 구조만이 제공하는 이득이라고 입증되지는 않았습니다.

### ② τ 4 / 8 / 16 / 32는 한 patch 안의 네 가지 시간 해상도를 만들지 않습니다

논문 등록부 v0.3.30의 78–89행, 229–240행과 `pop LIF neuron 수학적 검증과 contribution.md`를 확인했습니다.

현재 reset 없는 branch의 단순화된 갱신식은 다음과 같습니다.

\[
v_t^{(k)}=\left(1-\frac1{\tau_k}\right)v_{t-1}^{(k)}
+\frac1{\tau_k}x_t
\]

따라서 branch의 시간 척도는 **token 사이의 history**에 적용됩니다.

| τ | 입력 영향이 절반으로 감소하는 token 수 | 2초/token | 30초/token |
|---:|---:|---:|---:|
| 4 | 2.41 | 4.82초 | 1.20분 |
| 8 | 5.19 | 10.38초 | 2.60분 |
| 16 | 10.74 | 21.48초 | 5.37분 |
| 32 | 21.83 | 43.66초 | 10.92분 |

위 값은 갱신식에서 계산한 branch 자체의 반감기입니다. reset soma와 여러 층을 통과한 최종 유효 기억 길이는 별도 측정이 필요합니다.

한 patch 안의 서로 다른 시간 해상도를 학습한다는 주장에는 patch encoder를 따로 검증해야 합니다. 현재 구조에는 다음 표현이 더 정확합니다.

> A population of non-resetting LIF branches maintains multiple exponentially decaying traces of the token history.

### ③ 축적이 필요한 과제라고 해서 순차적인 neuron state가 필요한 것은 아닙니다

예를 들어 전체 전류의 적분, 전체 동작 횟수, 특정 주파수의 출현량은 상당 부분 순서를 무시하는 pooling으로 계산할 수도 있습니다.

반대로 방향 구별이나 사건의 전후 관계는 learned position table을 가진 attention으로 해결할 수 있습니다.

이 둘을 함께 구별하는 것이 이번 dataset 선정의 핵심입니다.

---

## 1. 후보 dataset 12개

### 표를 읽는 기준

- **V1** — token-wise neuronal state update, 순서와 축적
- **V2** — multi-timescale population LIF
- **V3** — membrane-guided attention에 의한 문맥 조건부 선택
- **◎** 직접 겨냥할 수 있음, **○** 검증 가능성이 있음, **△** 간접적, **—** 적합성이 낮음

등급은 제 연구 설계 판단입니다. 실제 성능의 예측값이 아닙니다.

ANN은 Artificial Neural Network, SNN은 Spiking Neural Network입니다. 아래 baseline에서 LSTM은 Long Short-Term Memory, CNN은 Convolutional Neural Network, GRU는 Gated Recurrent Unit입니다. MAE는 Mean Absolute Error, MSE는 Mean Squared Error, RMSE는 Root Mean Squared Error입니다.

### 1.1. 데이터와 발표된 baseline

| # | Dataset · 과제 | 신호 · 길이 · 표본 수 | 분할 · 대표 baseline | 접근 조건 · 규모 |
|---|---|---|---|---|
| **1** | **[CAP Sleep Database](https://physionet.org/content/capslpdb/1.0.0/)** — Cyclic Alternating Pattern cycle 검출 | 전야 polysomnography 108건. 대표 연구는 19명, 단일 EEG, 100–512 Hz→100 Hz, 220–574분. A-phase와 cycle membership 이진 판정 | 19명 중 18명 학습, 1명 평가를 반복하는 leave-one-subject-out. LSTM + finite state machine의 cycle accuracy **76.3%, AUROC 0.778**. [논문 §2, Table 3](https://www.mdpi.com/1099-4300/21/12/1203) | 공개, Open Data Commons Attribution v1.0. 전체 40.1 GB. 부분집합은 중간 규모 |
| **2** | **[Electric Motor Temperature](https://www.kaggle.com/wkirgsn/electric-motor-temperature/activity)** — 모터 내부 온도 추정 | 전압·전류 크기, 속도, 외기·냉각수 온도→영구자석 및 고정자 3곳의 온도. 2 Hz, 185시간, 세션 1–6시간. [69개 profile, 약 133만 점](https://www.mdpi.com/1996-1073/19/15/3701) | profile별 분리. 최종 test ID 60·62·74, 8.9시간. Thermal Neural Network 1,525 parameters MSE **2.87 K²**, 64 parameters **3.18 K²**, CNN **4.43 K²**. [원논문 §3, Table 3](https://www.sciencedirect.com/science/article/pii/S0952197622005279) | Kaggle 공개, CC BY-SA 4.0. [저자 코드](https://github.com/wkirgsn/thermal-nn). 소규모 |
| **3** | **[DWC](https://github.com/cvlab-stonybrook/ExRAC)** — exemplar-based repetitive action counting | 스마트워치 3축 가속도·3축 각속도 100 Hz, 예시 위치를 정하는 음성 16 kHz. 37명, 50가지 동작, 1,502건, 평균 68.9초, 3–210회 반복 | 학습 25명×35종, 시험 다른 12명×15종, 나머지 validation. test count MAE RepNet **10.82**, TransRAC **12.97**, ExRAC **7.47**. [AAAI 논문 Tables 1–3](https://arxiv.org/pdf/2312.17330#page=5) | 공식 GitHub에서 Google Drive 공개. dataset license 확인 못 함. 약 29시간으로 표본 수는 작음 |
| **4** | **[Apnea-ECG](https://physionet.org/content/apnea-ecg/1.0.0/)** — 분 단위 apnea 검출 | 단일 ECG 100 Hz, 약 7–10시간 × 70기록. 분마다 apnea/normal | 공식 35/35. [대회 Event 2](https://physionet.org/content/challenge-2000/1.0.0/) 최고 accuracy **92.62%**. 별도 participant-grouped 5-fold CNN–BiLSTM + attention은 5분 입력 apnea F1 **80.77%**. [논문 Table 1](https://www.mdpi.com/2075-4418/16/18/2939) | 공개, Open Data Commons Attribution v1.0, 580.6 MB. 매우 적합 |
| **5** | **[CAMELS-US](https://ncar.github.io/hydrology/datasets/)** — rainfall–runoff regression | 671개 유역. 일별 강수, 기온, 복사량, 증기압 등. Maurer 1980–2008. 대표 연구는 531개 유역, 당일 포함 270일 입력→당일 유량 | 학습 1999-10-01~2008-09-30, 평가 1989-10-01~1999-09-30. static attributes 포함 단일 LSTM의 유역별 Nash–Sutcliffe efficiency 중앙값 **0.73±0.002**, 8개 ensemble **0.76**. [논문 Table 2](https://hess.copernicus.org/articles/23/5089/2019/) | [UCAR 등록부](https://data.ucar.edu/dataset/camels-catchment-attributes-and-meteorology-for-large-sample-studies) CC BY 4.0, 접근 제한 없음. [공식 코드](https://github.com/kratzert/ealstm_regional_modeling). 중대형 |
| **6** | **[RoNIN](https://ronin.cs.sfu.ca/)** — body heading estimation | 스마트폰 관성센서 6축 200 Hz. 전체 100명, 276 sequence, 42.7시간. 몸 방향의 sin/cos 회귀 | 85명 그룹에서 학습·검증·seen test, 별도 15명 unseen test. LSTM의 평균 각오차 seen **13.2°**, unseen **15.6°**. [논문 §4.4, Table 2](https://arxiv.org/pdf/1905.12853) | 연구용. [저자 설명](https://github.com/Sachini/ronin)에 따르면 약 50% 비공개. 공개 자료만으로 같은 결과 재현 여부 확인 못 함 |
| **7** | **[OPPORTUNITY](https://archive.ics.uci.edu/dataset/226/opportunity+activity+recognition)** — Task B gesture recognition | 4명×6회. 신체 센서 113채널, 30 Hz, gesture 17종+Null. 논문 입력 0.5초, 이동 0.25초 | S1 전체와 S2·3의 Drill 및 ADL1·2 학습, ADL3 검증, ADL4·5 시험. DeepConvLSTM weighted F1 **0.915**, Null 제외 **0.866**. [논문 Table 4](https://www.mdpi.com/1424-8220/16/1/115) | UCI 공개, CC BY 4.0, 292.4 MB. 작음 |
| **8** | **[HAPT](https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postural+transitions)** — 자세 전환 방향 분류 | Human Activities and Postural Transitions. 30명, 6축 50 Hz, 128점=2.56초, 10,929창. 기본 6종+전환 6종 | 사람 기준 70/30. 561개 사전 계산 feature를 사용한 CNN·LSTM 결합 accuracy **96.11%**. [논문 §4](https://www.mdpi.com/1424-8220/21/24/8227). raw 입력과 직접 비교 불가 | UCI 공개, CC BY 4.0, 75.9 MB. 매우 작음 |
| **9** | **[ISRUC-Sleep subgroup I](https://sleeptight.isr.uc.pt/)** — sleep staging | 100명, 전야 100건, EEG 200 Hz. W/N1/N2/N3/REM, 30초 epoch. [한 연구의 87,187개 epoch](https://pmc.ncbi.nlm.nih.gov/articles/PMC10557479/) | U-Time은 채널 누락 1명 제외, 99명 subject 10-fold. mean F1 **0.77**, CNN-LSTM **0.71**. [NeurIPS 논문 Tables 1–2](https://proceedings.neurips.cc/paper/2019/file/57bafb2c2dfeefba931bb03a835b1fa9-Paper.pdf) | 공식 공개, 인용 요청. 명시적 license 확인 못 함. 중간 규모 |
| **10** | **[PhysioNet/CinC 2018](https://physionet.org/content/challenge-2018/1.0.0/)** — non-apnea arousal detection | EEG·ECG·근전도·호흡 등 13개 신호, 200 Hz, 전야 평균 7.7시간. [공식 설명](https://moody-challenge.physionet.org/2018/data/) | 공개 학습 994, 대회 test 989. 공개 994를 596/149/249로 나눈 DeepSleep 2.0은 740,551 parameters, gross AUPRC **0.450434**. [논문 Tables 2–4](https://www.mdpi.com/2673-2688/3/1/10) · [코드](https://github.com/rfonod/deepsleep2) | 공개 자료 Open Data Commons Attribution v1.0, 266.6 GB. 대형 |
| **11** | **[Cascaded Tanks with Overflow](https://www.nonlinearbenchmark.org/benchmarks/cascaded-tanks)** — nonlinear system identification | 실측 펌프 전압→하부 수조 수위. 4초 간격, 0.25 Hz, estimation/test 각각 1,024점. [실험 원문](https://www.sciencedirect.com/science/article/abs/pii/S0888327018300165) | 공식 estimation/test trajectory 분리. sparse Bayesian neural network simulation RMSE **0.344**. [논문 Table 3](https://arxiv.org/pdf/1911.06847#page=6) | [공식 저장소](https://research.tue.nl/p/en/datasets/cascaded-tanks-benchmark-combining-soft-and-hard-nonlinearities), CC BY-SA 4.0. 극소규모 |
| **12** | **[LG 18650HG2 Li-ion Battery Data](https://data.mendeley.com/datasets/b5mj79w5w9/1)** — State of Charge 추정 | 신품 3 Ah 배터리 1셀. 전류·전압 등 10 Hz. 대표 연구는 1 Hz로 변환, 30초 입력. 전체 기록 길이·정확한 점 수 확인 못 함 | 연구별 분할. 6개 온도별 LA92·UDDS 학습, US06·Mixed1·Mixed2 평가. 약 67K LSTM, MAE **1.903%**, RMSE **2.541%**. [논문 §4, Table 3](https://www.mdpi.com/2313-0105/12/9/349) | 공개, CC BY 4.0. 소규모 |

EEG는 electroencephalogram, ECG는 electrocardiogram입니다. AUROC는 Area Under the Receiver Operating Characteristic Curve, AUPRC는 Area Under the Precision–Recall Curve입니다.

위 표의 수치는 각각의 논문에서 사용한 입력과 평가 protocol에 속합니다. 특히 DWC, CAP, Electric Motor Temperature, RoNIN에서는 아래에 제안하는 진단용 과제와 발표 점수를 직접 비교할 수 없는 경우가 있습니다.

### 1.2. Contribution 적합성 및 실패 위험

**공통적인 중요한 결과가 있습니다.** 위 12개에서 표본별로 token 순서를 무작위로 바꾸고 재학습하면서, 같은 정보량을 가진 position-aware attention과 neuronal state를 동시에 비교한 발표 근거는 확인 못 했습니다.

아래의 문헌 근거는 각각 해당하는 수준까지만 인정했습니다. Tokenization은 모두 제가 제안하는 실험 설정입니다.

| Dataset | V1 | V2 | V3 | 발표된 순서·축적 관련 근거 | Tokenization 예시 | 가장 큰 위험 |
|---|:---:|:---:|:---:|---|---|---|
| **CAP Sleep** | ◎ | ◎ | ◎ | [공식 CAP.m](https://physionet.org/content/capslpdb/1.0.0/CAP.m)에서 연속 두 번 이상의 B-phase 간격이 60초 미만이어야 sequence가 성립. 같은 token shuffle 재학습은 없음 | 100 Hz로 통일, 4초 400점 ×128=512초 | 국소 A-phase 검출 후 간단한 규칙으로 해결 가능. 일부 정답에 미래 문맥 필요 |
| **Electric Motor Temperature** | ◎ | ◎ | ○ | [물리 모델 및 초기 상태 교란 실험](https://www.sciencedirect.com/science/article/pii/S0952197622005279)에서 고정자와 회전자의 회복 시간이 다름. [네 가지 span의 EWMA 선행 연구](https://arxiv.org/pdf/2001.06246) 존재. 순서 재학습 없음 | 30초 60점 ×96=48분 | 고정된 지수평활과 작은 물리 모델이 강력함. 초기 온도 누출 위험 |
| **DWC** | ○ | ○ | ◎ | [Table 3](https://arxiv.org/pdf/2312.17330#page=7)에서 exemplar 1→3개로 증가 시 validation MAE 9.08→7.66. 선택 근거는 있지만 순서 근거 없음 | 1초 100점 × 가변 N, 평균 약 69개 | 횟수는 순열 불변일 수 있음. 예시와의 유사도 합산만으로 해결 가능 |
| **Apnea-ECG** | ○ | ◎ | ○ | [문맥 연구](https://www.mdpi.com/2075-4418/16/18/2939)에서 1→5분 apnea F1 +9.29%p. 동일 token 순서 재학습 없음 | 5초 500점 ×60=5분 | 주변의 유사한 생리 상태를 smoothing하는 효과 |
| **CAMELS-US** | ◎ | ◎ | ○ | [Interpreting LSTMs in Hydrology](https://arxiv.org/pdf/1903.07903)에서 LSTM cell과 적설량·토양수분 상태의 상관 관측. 순서 재학습 없음 | 3일 ×90=270일 | 계절성·유역 정보·강수 누적 통계로 대체될 수 있음 |
| **RoNIN** | ◎ | ○ | ◎ | [논문 §4.4](https://arxiv.org/pdf/1905.12853)에서 정지 중 현재 관성신호만으로 몸 방향이 모호하다고 명시. 정량적인 shuffle 근거 없음 | 0.25초 50점 ×64=16초 | 마지막 이동 방향 유지, 기기 자세 추정으로 해결 가능. 공개 자료 제한 |
| **OPPORTUNITY** | ○ | △ | △ | [논문 Fig. 7 및 §5](https://www.mdpi.com/1424-8220/16/1/115)에서 Door 2 열기·닫기 혼동 CNN 44건→DeepConvLSTM 14건. 다만 0.4–2.75초 입력 길이 변화로 대부분 유의한 향상 없음 | 3점 ×64=6.4초, 마지막 시점 판정 | 동작의 국소 방향만 필요할 수 있음. 표준 test에 학습 피험자 등장 |
| **HAPT** | ○ | △ | — | 전환 방향이 label에 포함됨. 직접적인 순서·축적 대조 없음 | 2점 ×64=2.56초 | 처음과 마지막 자세, 각속도 부호만으로 구분 가능 |
| **ISRUC-Sleep** | ○ | ○ | △ | [Li et al. Table 7](https://pmc.ncbi.nlm.nih.gov/articles/PMC10557479/)에서 3→15→20 epoch macro-F1 78.09→79.94→79.55%. 이 연구는 90/10 분할로 U-Time과 다름 | 5초 ×90=15 epoch | Sleep-EDF의 포화 및 smoothing 문제가 반복될 가능성 |
| **CinC 2018** | ○ | ◎ | ○ | [DeepSleep 원논문](https://www.nature.com/articles/s42003-020-01542-8)에서 약 20초~10분까지 입력 길이를 늘리며 향상 관측. 순서 재학습 없음 | 1초 ×128, sample-wise decoder | 전야 segmentation 비용, 짧은 입력 진단과 공식 점수 차이 |
| **Cascaded Tanks** | ◎ | ◎ | △ | [상·하부 수조의 질량보존식](https://www.sciencedirect.com/science/article/abs/pii/S0888327018300165)이 상태의 연속 갱신을 요구. shuffle 실험 없음 | 1점 ×64=256초 | 독립적인 test trajectory가 하나뿐이라 일반화 주장에 취약 |
| **LG 18650HG2** | △ | ○ | — | [논문 §3](https://www.mdpi.com/2313-0105/12/9/349)에서 완충 이후 전류 적분으로 reference label 생성 | 1 Hz에서 1점 ×120=120초 | 균일한 시간 간격의 전체 전류 합은 순열 불변. **축적과 순서를 구분하는 음성 대조**에 적합 |

---

## 2. 상위 3개 상세 감사 및 사전등록 제안

### 1위. CAP Sleep Database

**현재 Introduction의 흐름 전체를 가장 구체적으로 시험할 수 있는 생체신호 dataset입니다.**

CAP는 Cyclic Alternating Pattern입니다. 수면 중 EEG의 미세구조를 구성하는 반복 패턴입니다.

[Terzano의 규칙을 구현한 PhysioNet 공식 코드](https://physionet.org/content/capslpdb/1.0.0/CAP.m)에서는 A-phase 종료부터 다음 A-phase 시작까지의 B-phase 간격을 구하고, 60초 미만의 간격이 연속 두 번 이상 발생하는지 확인합니다. [Mendonça et al.](https://www.mdpi.com/1099-4300/21/12/1203)은 A·B phase의 지속 시간을 각각 2–60초로 설명합니다.

이 구조가 중요한 이유를 단순화하면 다음과 같습니다.

| 관측된 A-phase | 첫 번째 B 간격 | 두 번째 B 간격 | 공식 코드의 연속 조건 |
|---|---:|---:|---|
| A → A → A | 15초 | 35초 | 충족 |
| A → A → A | 65초 | 35초 | 미충족 |
| A → A → A | 15초 | 65초 | 미충족 |

같은 수의 A-phase를 관측하더라도 그 사이의 시간 간격에 따라 판정이 달라집니다.

#### 권장하는 두 과제

**과제 A — 원래 CAP cycle membership 검출**

- 연속 EEG만 입력합니다.
- 중앙 시점이 유효한 CAP cycle에 속하는지 이진 분류합니다.
- 공식 annotation과 `CAP.m`의 규칙을 정답 생성 및 검증에만 사용합니다.
- 전후 문맥을 사용하는 offline detection으로 명시합니다.

**과제 B — 과거의 두 간격을 이용하는 causal probe**

- 현재 A-phase가 시작될 때 직전 두 B-phase 간격이 모두 60초 미만이었는지 판정합니다.
- 입력은 현재까지의 EEG입니다.
- 직전 간격이 유사하고 그보다 앞선 간격이 다른 표본끼리 대응시킵니다.

과제 B는 제가 제안하는 파생 과제입니다. 기존 CAP cycle 검출과 구분해야 합니다. 공개 annotation에 고립된 A-phase와 임계점 부근 사례가 충분한지도 사전에 확인해야 합니다.

#### 저비용 진단

학습 전에 먼저 annotation만으로 다음 내용을 집계합니다.

- 유효한 cycle과 무효한 cycle 후보의 수
- B-phase 간격의 분포
- 현재 파형이 유사하면서 이력에 따라 정답이 다른 표본 수
- 각 피험자에서 양성·음성 표본이 모두 확보되는지

이 단계에서 조건을 만족하는 표본이 부족하면 중단합니다.

그 다음에는 SNN 학습 전에 소형 GRU와 Transformer를 사용합니다.

| 조건 | 시험하는 내용 |
|---|---|
| 중앙 16초 | 국소 파형만으로 충분한가 |
| 중앙 128초 | 짧은 이웃 문맥의 효과 |
| 전체 512초 | 긴 문맥의 효과 |
| 전체 512초, 중앙 16초 보존 후 주변 token 섞기 재학습 | 사건 배열의 가치 |
| 전체 512초, 순서 없는 pooling | 사건 수·전체 신호량의 가치 |

앞 네 조건은 GRU와 Transformer 각각, 마지막 조건은 Deep Sets 형태의 하나의 모델로 합니다.

**총 9조건 × 3 seeds = 27 runs**입니다. 초기 진단에서는 사전에 정한 하나의 피험자 분리 validation split만 사용합니다.

제안 통과 기준은 다음과 같습니다.

- 전체 문맥이 중앙 16초보다 AUROC **0.03 이상** 높음.
- 전체 문맥이 128초보다 **0.01 이상** 높음.
- 최고 원 순서 모델이 최고 shuffle/순서 없는 모델보다 **0.02 이상** 높음.
- 세 seed에서 방향 일치.
- 60초 경계 전후에 대한 별도 평가에서도 방향 유지.

#### SNN 결과 해석

| Contribution | 지지하는 결과 | 지지하지 않는 결과 |
|---|---|---|
| V1 | 전체 attention에서 NSMT가 relative position bias를 켠 Spikformer식과 position-only를 모두 이김. 특히 두 번째 이전 간격이 필요한 사례에서 이득 | 중앙 파형과 위치 정보만으로 동일 수준 도달 |
| V2 | 다중 τ가 최선의 단일 τ보다 우수하고, 짧은 간격과 긴 간격 집단에서 동시에 안정적 | τ 4 또는 32 하나로 충분하거나 τ를 모두 절반으로 바꿔도 동일 |
| V3 | 국소 파형이 비슷한 사례에서 pre-reset membrane query의 이득이 크고, 과거 상태를 교환하면 관련 사건 선택과 예측이 함께 변함 | 현재 token query나 late additive fusion으로 동일 수준 도달 |

**반드시 포함할 강한 대조**는 A-phase detector + 명시적인 finite state machine입니다. 이미 발표된 AUROC 0.778에는 해당 후처리가 포함되어 있습니다. 이것과 직접 EEG→cycle 모델을 같은 방식으로 평가해 보고해야 합니다.

---

### 2위. Electric Motor Temperature

**V2를 가장 설득력 있게 시험할 수 있는 후보입니다.**

Permanent Magnet Synchronous Motor(PMSM)는 전류와 부하에 따라 발열하고 냉각을 통해 열을 잃습니다. 현재의 전류와 회전속도가 같아도 직전 수십 분 동안 얼마나 발열했는지에 따라 내부 온도가 달라질 수 있습니다.

이 과제에서는 기억하고 싶은 대상이 실제 측정되는 온도라는 장점이 있습니다.

[Kirchgässner et al.의 Thermal Neural Networks 논문 §3.4](https://www.sciencedirect.com/science/article/pii/S0952197622005279)는 초기 온도를 의도적으로 잘못 설정했을 때 고정자와 회전자의 추정 오차가 서로 다른 시간에 회복되는 현상을 보고합니다. 해당 실험의 최악 조건에서 ±10°C 오차 범위로 복귀하는 데 고정자는 30분 미만, 회전자는 45분 미만이 걸렸습니다.

이 값은 물리적 시간상수의 직접 측정값은 아니지만, 서로 다른 history horizon을 시험할 근거로 충분합니다.

#### 권장 설정

- 입력은 전압 크기, 전류 크기, 회전속도, 외기 온도, 냉각수 온도로 제한합니다.
- 출력은 영구자석, stator yoke, stator tooth, stator winding의 네 온도입니다.
- 직전 정답 온도는 입력하지 않습니다.
- 2 Hz 원자료에서 30초씩 patch를 구성하고 96 token을 사용합니다.
- 명목 τ는 2 / 4 / 8 / 16분입니다.
- 공식 연구의 최종 test profile 60, 62, 74는 마지막까지 열지 않습니다.

[논문의 분할](https://www.sciencedirect.com/science/article/pii/S0952197622005279)에 맞춰 개발 단계에는 `{4,67,71,78}`과 `{10,48,63}` 두 profile 그룹을 사용합니다.

#### 저비용 진단

| 조건 | 내용 |
|---|---|
| 최근 4분 | 현재 부하와 국소 동역학 |
| 최근 16분 | 중간 축적 |
| 최근 48분 | 긴 축적 |
| 48분 중 최근 4분 고정, 이전 44분 순서 섞기 재학습 | 먼 이력의 순서 |
| 순서 없는 평균·분산·누적 전력량 | 단순한 집계 |
| 네 가지 EWMA + 선형 회귀 | 단순한 지수 기억 |

EWMA는 Exponentially Weighted Moving Average입니다. reset 없는 LIF branch와 밀접한 수학적 관계가 있어 이 대조가 특히 중요합니다.

처음 네 조건에 GRU와 Transformer를 적용하고 마지막 두 조건을 추가합니다.

**8조건 × 3 seeds + 결정적인 통계 모델 2개 = 26 fits**입니다.

제안 통과 기준은 다음과 같습니다.

- 48분 입력이 4분보다 MSE **10% 이상** 감소.
- 48분 입력이 16분보다 **3% 이상** 감소.
- 이전 44분을 섞어 재학습하면 최고 원 순서 대비 MSE **5% 이상** 증가.
- 네 온도 중 적어도 두 곳에서 방향 일치.
- 부하·속도·냉각수 온도를 비슷하게 맞춘 표본에서도 차이 유지.

EWMA만으로 전체 모델과 1% 이내의 MSE에 도달한다면, V2의 구조적 우월성을 검증하기 어려운 과제로 판정하겠습니다. 이 경우에도 고정 지수 기억의 해석을 검증하는 역할은 남습니다.

#### SNN 결과 해석

| Contribution | 지지하는 결과 | 지지하지 않는 결과 |
|---|---|---|
| V1 | bias를 켠 attention, memoryless, 위치 대조보다 좋고 과거 부하 순서를 섞으면 이득이 사라짐 | 현재 냉각수나 전류만으로 대부분 설명되거나 위치 attention이 따라잡음 |
| V2 | 빠른 온도 변화와 느린 온도 변화에서 최적 단일 τ가 다르며 다중 τ가 종합적으로 우수 | 네 가지 EWMA 또는 단일 τ 하나와 사실상 같은 관측 |
| V3 | 현재 부하가 유사하더라도 과거 발열 이력에 따라 query가 유용한 과거 구간을 다르게 선택함 | 동일한 상태를 late fusion으로 주어도 충분함 |

#### 이 과제의 가장 중요한 반증 가능성

발표된 Thermal Neural Network는 **64 parameters로 MSE 3.18 K²**를 달성했습니다.

따라서 수십만 parameter의 NSMT가 이 과제에서 좋은 점수를 얻어도 parameter efficiency를 바로 주장할 수 없습니다. 이 dataset의 가치는 **multi-timescale neuronal state가 실제로 물리적인 이력을 표현하고 사용하는지**에 있습니다.

또한 48분 창의 마지막 지점만 예측하는 실험과 전체 2 Hz trajectory를 연속적으로 추정하는 원논문은 평가 조건이 다릅니다. 두 결과를 별도로 기록해야 합니다.

---

### 3위. DWC — Diverse and Wearable Counting

**V3에 가장 가까운 실제 sensor dataset입니다.**

[Count What You Want, AAAI 2024](https://arxiv.org/pdf/2312.17330)는 사용자가 처음에 특정 동작을 하면서 음성으로 one, two, three를 알려주면 이후 전체 관측 구간에서 그 동작의 횟수만 세는 과제를 제안했습니다.

논문에는 표적 동작이 전체 시간의 10–20%만 차지하는 어려운 사례도 146건 포함됩니다.

예를 들어 다음과 같은 구성이 가능합니다.

> 앞에서 지정된 동작은 팔을 들어 올리는 동작이다. 이후에는 걷기, 다른 팔 동작, 휴식, 지정된 동작이 섞여 있다. 전체 기록에서 지정된 동작만 몇 번 일어났는지 알아낸다.

이때 과거의 exemplar를 기억한 query가 이후의 관련 token을 선택한다는 가설을 시험할 수 있습니다.

다만 **전체 횟수는 본질적으로 순서 불변일 수 있습니다.** 이 dataset을 V1의 성공 사례로 미리 분류해서는 안 됩니다.

#### 권장 설정

- 공식 train/validation/test를 유지합니다.
- 모든 모델에 동일하게 검출된 exemplar를 제공합니다.
- 음성인식 모듈에 따른 차이를 제거합니다.
- 비교 모델 모두 동일한 센서 입력과 count head를 사용합니다.
- 합성 사전학습을 사용하지 않은 비교와 사용한 비교를 구분합니다.

[원논문 Table 2](https://arxiv.org/pdf/2312.17330#page=6)에서 제안 알고리즘은 pretraining 추가 전 validation MAE 10.05에서 추가 후 7.66으로 개선됩니다. 이 효과를 neuronal memory의 몫으로 계산하면 안 됩니다.

#### 저비용 진단

| 조건 | 검증 내용 |
|---|---|
| 원래 exemplar + 전체 입력 | 기준 |
| exemplar 제거 | 표적 지정의 필요성 |
| exemplar를 고정하고 이후 token을 섞어 재학습 | 전체 순서의 필요성 |
| exemplar 유사도 + 순서 없는 집계 | attention 없는 선택적 합산의 충분성 |
| 전체 입력 유지, 8초마다 recurrent state reset | 전달된 상태의 필요성 |
| 길이·주파수·운동 에너지 통계 회귀 | 단순 지름길의 가능성 |

첫 세 조건에 GRU와 Transformer를 각각 사용하고, 유사도 집계 모델 및 GRU reset 대조를 추가합니다.

**8조건 × 3 seeds + 통계 회귀 1개 = 25 fits**입니다.

통과 기준을 두 종류로 구분합니다.

- **V3 후보 통과** — 올바른 exemplar가 없는 경우보다 MAE가 10% 이상 낮고, 단순 유사도 집계보다 5% 이상 낮음.
- **V1 후보 통과** — exemplar 이후의 순서를 섞어 재학습하면 MAE가 5% 이상 증가하고, 주기적인 state reset에도 5% 이상 증가.
- V3만 통과하면 선택적 문맥 활용을 검증하는 과제로 유지합니다. 순서 학습 근거에서는 제외합니다.

이 과제에서 전체 입력을 잘라 놓고 원래 총횟수를 예측하게 만드는 진단은 사용하지 않겠습니다. 정답을 결정하는 관측 자체가 사라지기 때문입니다.

#### SNN 결과 해석

| Contribution | 지지하는 결과 | 지지하지 않는 결과 |
|---|---|---|
| V1 | 표적 동작의 연속성·구간 경계가 중요하고, 위치 attention 대비 state 전달 이득이 있음 | token을 섞어도 같은 정도로 집계함 |
| V2 | 빠른 반복과 긴 휴지가 섞인 기록에서 다중 τ가 단일 τ보다 안정적 | 평균 동작 주기와 전체 길이만으로 해결 |
| V3 | 같은 exemplar를 모든 모델에 주었는데도 pre-reset membrane query가 현재 token query와 late fusion보다 우수 | exemplar와 각 token의 유사도를 합하는 방법으로 동일한 결과 |

실제 DWC에서는 하나의 기록에 서로 다른 exemplar를 적용했을 때 각각의 정답이 제공되는지 확인 못 했습니다. 이 부분은 아래의 반합성 과제로 보완하는 것이 좋습니다.

---

## 3. 세 후보에 공통으로 필요한 SNN 비교

논문 등록부의 다음 세 주장을 분리해서 검증해야 합니다.

- **C1** — token 시간 축의 spiking memory
- **C4** — Multi-timescale population neuron
- **C5** — Pre-reset membrane readout as the attention query

여기서 Spikformer(DE)는 실험 기록 9492행의 정의대로 모든 neuron에 spikeDE의 LIF 구현을 사용한 Spikformer식 대조입니다. \(T=N\)은 Neocortex의 neuronal step 수 \(T\)를 입력 token 수 \(N\)과 일치시키는 설정입니다.

### 3.1. 사전등록할 비교군

| 번호 | Model / ablation | 판별 대상 |
|---:|---|---|
| 1 | NSMT 전체, bias off | 현재 paper model |
| 2 | NSMT 전체, bias on | 위치 정보를 추가한 상태의 기준 |
| 3 | Spikformer(DE), bias off | 기존 비교 기준 |
| 4 | Spikformer(DE), bias on | 상대 위치 정보의 대체 가능성 |
| 5 | Memoryless Neocortex, bias on | token 간 state 전달 |
| 6 | Memoryless + learned absolute position table, bias on | 과거 내용과 진행 위치 구분 |
| 7 | Neocortex-only shuffle 재학습, bias on | 순차 경로의 순서 몫 |
| 8 | token별 반복 처리 대조, bias on | \(T=N\) 정렬의 추가 가치 |
| 9–12 | 단일 τ 4 / 8 / 16 / 32 | 여러 시간상수의 필요성 |
| 13 | token 시간 간격 두 배, 기존 τ 유지 | tokenization 변화 |
| 14 | token 시간 간격 두 배, τ 2 / 4 / 8 / 16 | 물리적 기억 시간 유지 |
| 15 | 동일 Neocortex state의 late additive fusion | query 위치의 필요성 |
| 16 | post-reset membrane query | reset 시점의 가치 |
| 17 | spike query | 연속값 membrane readout의 가치 |

각 후보에서 **17조건 × 3 seeds = 51 runs**입니다. 3개 모두 진단을 통과하면 153 runs가 됩니다.

처음부터 전부 수행할 필요는 없습니다. 평가 순서와 중단 규칙을 결과가 나오기 전에 결정하면 됩니다.

### 3.2. 반드시 통제할 교란 변수

**첫째, memoryless의 발화 붕괴입니다.**

CinC 11월 실험에서 실제 발생했습니다. 매 token state를 제거할 때 입력 gain까지 작아지면, 기억을 제거하면서 신호 전달도 함께 제거하게 됩니다.

기존 memoryless와 별도로 train 자료만 사용하여 초기 입력 분산과 발화율을 맞춘 대조를 추가하고, 두 결과를 모두 공개하는 것이 좋습니다.

**둘째, 단일 τ와 다중 τ의 공정한 비교입니다.**

단일 τ 대조도 네 branch의 수와 soma, reset 규칙, mixing weight 구조를 동일하게 유지하고 τ만 다음처럼 바꿉니다.

\[
[4,4,4,4],\quad[8,8,8,8],\quad
[16,16,16,16],\quad[32,32,32,32]
\]

이를 `[4,8,16,32]`와 비교합니다. 단일 일반 LIF 하나와 population LIF를 비교하면 branch 수, gain, reset이 동시에 바뀝니다.

**셋째, shuffle이 없애는 정보가 무엇인지 구별해야 합니다.**

| 개입 | 의미 |
|---|---|
| 모든 입력 경로의 표본별 shuffle 재학습 | dataset에서 순서가 필요한 정도 |
| Neocortex만 shuffle 재학습 | 순차 경로에서 순서가 기여하는 정도 |
| 학습 후 평가할 때만 shuffle | 학습된 모델이 순서에 의존하는 정도 |
| 과거 일부만 shuffle 재학습 | 먼 문맥 순서의 가치 |
| 일정 경계에서 state reset 후 재학습 | 경계를 넘어 전달된 state의 가치 |

가능하면 겹치지 않는 patch로 진단하고, 채널은 함께 이동시킵니다. 원래 위치 정보가 token 안에 남지 않도록 absolute position은 섞은 뒤 부여합니다.

**넷째, V3에는 query에 대한 직접적인 개입이 필요합니다.**

attention 전체를 제거하거나 Neocortex 전체를 제거한 결과만으로 membrane query의 역할을 주장하기 어렵습니다.

다음 시험이 더 직접적입니다.

1. 현재 token이 유사하고 과거 문맥이 다른 표본 A, B를 구성합니다.
2. A의 key와 value, 현재 입력, head를 그대로 유지합니다.
3. 해당 시점에서 query를 만드는 과거 neuronal state만 B에서 가져옵니다.
4. 관련 token의 attention score와 예측이 어떤 방향으로 변하는지 측정합니다.
5. 동일한 개입을 late fusion과 memoryless에 적용합니다.

이 시험은 attention 시각화보다 강한 기전 근거를 제공합니다. 단, 비정상적인 state 교환에 따른 영향도 있으므로 같은 문맥끼리의 교환을 대조로 둡니다.

### 3.3. 제안하는 최종 판정 규칙

아래 수치는 이번 감사에서 제안하는 사전등록 기준입니다. 기존 qa17에 등록된 기준을 변경하는 것이 아닙니다.

| 주장 | 제안하는 지지 기준 |
|---|---|
| **V1** | 전체 attention, bias on에서 NSMT가 Spikformer(DE), 보정된 memoryless, position-only, Neocortex-only shuffle 대조를 각각 능가. 분류 AUROC +0.01 또는 macro-F1 +1%p, 회귀 오차 상대 −3% 이상 |
| **V2** | 다중 τ가 validation으로 선택한 최고 단일 τ보다 같은 기준 이상 우수. 물리적인 history horizon 변화와 결과의 방향이 일치 |
| **V3** | 동일한 state를 갖는 late fusion 및 현재 token만 이용한 query보다 우수. 사전에 정한 문맥 의존 표본에서 query 개입의 방향도 일치 |
| **Pre-reset 자체의 우위** | post-reset 및 spike query까지 능가할 때만 별도로 인정 |

세 seed에서 방향이 일치하는 것을 최소 운영 조건으로 두고, 최종 추론에는 피험자·profile·행동 종류 단위의 paired uncertainty interval을 함께 제시해야 합니다.

Seed가 세 개 모두 같은 방향이라는 사실은 통계적 유의성이나 데이터 독립성을 보장하지 않습니다.

---

## 4. Sleep-EDF와 CinC의 경험을 어떻게 해석해야 하는가

### 4.1. 기존 기록이 보여주는 것

| 기존 시험 | 기록에서 확인한 결과 | 감사 판단 |
|---|---|---|
| Speech Commands | GRU 순서 몫 +2.06%p, Transformer +0.23%p. 행 11759–11793 | 모델이 순서를 활용한 정도와 과제가 요구하는 정도가 다름 |
| Sleep-EDF epoch 사이 | 원 파형 encoder에서 L16−L4 +0.18%p. 행 11779–11781 | 과거 3개 epoch 이후 추가 이득이 작음 |
| Sleep-EDF spectrum | GRU 순서 +1.60%p, Transformer −0.49%p, L16−L4 +2.37%p. 행 11931–11942 | 입력 표현에 따라 결과가 달라짐 |
| MIT-BIH inter-patient | 드문 부류의 검출 성능에 바닥 효과. 행 11931, 12212 | 순서가 불필요하다고 결론 내릴 수 없음 |
| PTB | token당 10점에서는 일부 순서 이득, 30점에서는 사라짐. 행 12304–12333 | patch 내부에 정보가 흡수될 가능성 |
| Sleep-EDF SNN | 같은 learning rate에서 query 이득 감소. 행 12257. 11월 30일 기억 +0.71%p·순서 +0.45%p, 뚜렷한 차이 없음. 행 14126 | contribution의 강한 근거로 부족 |
| ETT | body만 섞으면 population LIF MSE +0.30%, head까지 섞으면 약 +21%. 행 10134–10192 | flatten head의 위치 활용을 통제해야 함 |
| MIT-BIH | 11 token에서 bias를 켜면 다섯 gap 모두 미확인. 행 25348 | 위치 정보의 대체 가능성이 실제로 큼 |

여기서 ETT는 Electricity Transformer Temperature입니다.

특히 **Sleep-EDF에서 spectrum 입력이 통과한 사실과 해당 SNN 구조가 순서를 통해 성능을 개선했다는 사실은 별도로 평가**해야 합니다.

### 4.2. E18이 이번 추천에 미치는 영향

12월 16일 E18의 등록 결과는 다음과 같습니다. 값은 두 모델 사이의 seed별 상대 MSE 차이 평균입니다.

| 비교 | 결과 | 판정 |
|---|---:|---|
| Spikformer(DE), 83 token 대 24 token | −3.04% | 긴 입력이 도움 |
| Neocortex prefix state 전달 대 경계 reset | **+2.19%** | 악화 |
| Neocortex prefix state 전달 대 position-only | **+2.01%** | 악화 |
| 실제 prefix 대 내용 없는 prefix | +0.07% | 차이 없음 |
| direct membrane query 대 late fusion | +1.41% | 차이 없음 |

출처는 `MODI_PROJECT_LOG.md` 26592–26615행과 논문 등록부 N59입니다. 긴 입력의 이득도 마지막 epoch 평가에서는 +0.50%로 방향이 바뀌었습니다.

이 결과는 **과거에 유용한 정보가 존재하는 것과 그 정보를 Neocortex가 유용하게 운반하는 것이 서로 다른 문제**임을 보여 줍니다.

따라서 다음 연구 방향의 우선순위는 다음과 같습니다.

1. 정답이 특정한 시간 관계와 연결되는 새로운 실제 과제를 선택합니다.
2. 같은 실제 과제 안에서 순서, 정보량, 위치, 기억 전달을 분리합니다.
3. 전체 attention에서의 대조를 주 결과로 둡니다.
4. bounded attention은 기전 분석을 위한 추가 결과로 둡니다.

Sleep-EDF의 인원을 늘리거나 CinC보다 기록이 긴 ECG를 찾는 방법은 이 네 단계보다 직접성이 낮습니다.

---

## 5. 이전에 추천하지 않았던 dataset을 다시 볼 이유가 있는가

11월 11일과 11월 26일 보고서 및 관련 notes의 제외 사유를 검토했습니다. 전반적인 보류 판단을 유지하지만, 일부 사실관계는 수정해야 합니다.

| Dataset | 이번 판단 | 이유와 재검토 조건 |
|---|---|---|
| **PTB-XL** | 보류 유지 | [Mehari & Strodthoff](https://arxiv.org/pdf/2211.07579)의 PTB-XL 입력 길이 실험에서는 2–3초 부근에서 높은 성능을 얻었습니다. 국소 morphology로 대부분 해결될 가능성이 큼. 긴 rhythm 변화 검출로 과제를 바꿀 때만 재검토 |
| **CPSC 2018** | 기존 근거 일부 정정, 보류 | 고정 10초가 아닙니다. [PhysioNet 공식 설명](https://physionet.org/content/challenge-2020/1.0.2/)에 따르면 공개 CPSC 2018은 6,877건, 6–60초, 500 Hz입니다. 길이별 분석은 가능하나 긴 순서를 요구한다는 근거는 확인 못 함 |
| **Chapman** | 보류 유지 | [해당 연구 Table 2](https://arxiv.org/pdf/2211.07579#page=5)의 rhythm 분류 macro-AUROC가 0.98 이상. 높은 절대 성능과 짧은 입력의 충분성 문제 |
| **UCR archive** | archive 전체를 대상으로 한 탐색은 비추천 | [Zhang et al.](https://arxiv.org/pdf/2503.20264)에서 112개 중 MiniRocket 38개, Catch22 36개가 공통 고정 순열 이후에도 저자 기준으로 성능 유지. 고정 순열과 표본별 shuffle은 다르므로 개별 판정 필요 |
| **UEA EigenWorms** | 보조 결과만 | [공식 자료](https://www.timeseriesclassification.com/description.php?Dataset=EigenWorms) train 131/test 128, 길이 17,984, 6차원, 5 class. 길이에 비해 독립 표본이 작고 전체 운동 통계의 가능성이 큼 |
| **UEA EthanolConcentration** | 제외 | [공식 설명](https://www.timeseriesclassification.com/description.php?Dataset=EthanolConcentration)상 신호는 분광 데이터입니다. 물리적인 시간축 정렬 주장에 부적합 |
| **UEA Heartbeat·MotorImagery·SelfRegulationSCP 계열** | 보류 | [Ruiz et al.](https://arxiv.org/pdf/2007.13156)의 비교 결과를 참고할 수 있지만, 긴 이력과 순서의 독립적인 필요성이 입증되지 않음 |
| **UCI-HAR·SHAR·HHAR** | 일반 활동 분류는 보류 | [UCI-HAR](https://archive.ics.uci.edu/dataset/240/humanactivityrecognitionusingsmartphones)의 기본 창은 2.56초입니다. 국소 자세·운동량 판정으로 충분할 위험. HAPT와 OPPORTUNITY의 방향 전환만 별도 진단 가치가 있음 |
| **WISDM-HAR** | SNN용 대조 후보 | [Neuromorphic Sequential Arena](https://arxiv.org/pdf/2505.22035)의 정상 학습 accuracy 81.27%, 시간 전달 제거 67.75%. 그러나 전체 사람의 겹치는 창을 섞어 분할하고 attention 없는 모델을 사용했으므로 현재 주장을 직접 검증하지 못함 |
| **EEG motor imagery / OpenBMI** | main result 비추천 | [같은 논문 및 부록](https://arxiv.org/pdf/2505.22035#page=12)에서 65.20→52.48% 하락. 사람 전체에서 표본을 섞어 분할함. 주파수 대역·공간 패턴과 순서 효과의 구분이 어려움 |
| **CHB-MIT seizure detection** | 조건부 재검토 | 과거의 “공통 평가 방식이 없다”는 표현을 수정해야 합니다. [SzCORE](https://epilepsybenchmarks.com/framework/)에 subject-independent 및 시간순 평가 체계가 있고 [CHB-MIT 지원](https://epilepsybenchmarks.com/datasets/chbmit/)도 있습니다. 다만 발작 검출 자체가 긴 이력을 요구한다는 근거는 부족 |
| **SMD·MSL·SMAP·PSM 등 anomaly detection** | 순서 검증용으로 보류 | [TSB-AD](https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf)에서 단순 통계적 방법이 강력합니다. 재구성 오차와 temporal memory의 기전 분리가 어려움 |
| **METR-LA·PEMS-BAY** | 기존 근거 일부 정정, 보류 | [TS-LIF Table 3](https://arxiv.org/pdf/2503.05108#page=15)은 입력 12 외에 168도 사용했습니다. 긴 입력은 가능하지만 공간 상관·요일·주기적 패턴의 교란이 큼 |
| **Exchange·ILI** | 보류 유지 | [DLinear Table 5](https://arxiv.org/pdf/2205.13504#page=7), [PatchTST Table 9](https://arxiv.org/pdf/2211.14730#page=16)에서 순서 및 긴 입력의 이득이 모델과 설정에 민감함 |
| **C-MAPSS** | 기존 근거 정정, 보류 | [NASA 공식 자료](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data)는 시뮬레이션입니다. [FD003 연구](https://arxiv.org/html/2604.27234v1)에서 XGBoost RMSE 13.36, LSTM 14.20이지만 XGBoost 입력에 마지막 값·처음과 끝의 차이·기울기가 포함됨. 따라서 순서 없는 대조로 해석할 수 없음 |
| **PPG-DaLiA** | 보류 유지 | 심박수 추정은 주기와 평활의 영향이 큽니다. 기존 실험 기록 4199행에서도 보류 유지. 이번에 판단을 바꿀 직접 근거는 확인 못 함 |
| **SHD·SSC·DVS** | 제외 유지 | 처음부터 spike 또는 event 형태로 주어지는 자료는 사용자가 정한 시간 정렬 주장 범위에서 제외 |

### EEG와 HAR를 모두 배제할 필요는 없습니다

EEG라는 신호 종류보다 **label을 어떻게 정의하는지가 중요**합니다.

- EEG motor imagery는 특정 시점의 공간적·주파수적 양상으로 풀릴 수 있습니다.
- CAP cycle membership은 여러 사건의 시간 관계가 판정 규칙에 들어갑니다.
- 일반적인 Human Activity Recognition(HAR)은 반복 동작의 통계로 풀릴 수 있습니다.
- DWC는 과거에 지정된 표적과 일치하는 동작을 선택해야 합니다.

따라서 EEG 중 CAP를, wearable sensor 중 DWC를 우선 추천합니다.

### 추가로 확인된 SNN baseline

Apnea-ECG에는 비교할 만한 작은 SNN 연구도 있습니다. [SpiTranNet, Frontiers in Neuroscience 2025](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2025.1716204/full)는 189K parameters에서 segment accuracy 95.0%, F1 0.935를 보고합니다.

다만 논문에 공식 35/35 분할 설명과 five-fold cross-validation 평가 설명이 함께 나옵니다. 피험자 독립성과 두 평가의 관계는 명확하게 확인 못 했습니다. 따라서 앞서 소개한 participant-grouped F1 80.77%와 직접 비교하거나, NSMT의 목표값을 95%로 미리 정하는 것은 권하지 않습니다.

Apnea-ECG는 규모와 작은 SNN 선행 사례 면에서 유리합니다. V3를 직접 시험하는 정도가 DWC보다 낮아서 4위에 두었습니다.

---

## 6. 기존 qa17 사전등록을 훼손하지 않는 방법

이 부분은 논문의 신뢰도에 특히 중요합니다.

`MODI_PROJECT_LOG.md` 26614행에는 다음 문구가 명시되어 있습니다.

> no dataset / length / bias search to rescue the structure

이번 탐색은 12월 16일 사용자가 새로 요청한 연구 질문입니다. 따라서 탐색 자체는 가능하지만, E18의 판정은 그대로 유지해야 합니다.

제가 권하는 사전등록은 다음과 같습니다.

### A. 기존 결과를 먼저 종결

- E18의 history utility 실패를 유지합니다.
- ETTh2에서 bounded attention의 이득을 주장하지 않습니다.
- 현재 C1, C4, C5의 근거 수준을 먼저 확정합니다.
- 새 dataset의 성공 여부로 E18의 판정이나 원래 문장을 소급 변경하지 않습니다.

### B. 후보와 목적을 결과 확인 전에 고정

| Dataset | Primary hypothesis | Secondary hypothesis |
|---|---|---|
| CAP Sleep | V1 — 사건 간격 및 순서 | V3 |
| Electric Motor Temperature | V2 — multi-timescale | V1 |
| DWC | V3 — exemplar-conditioned selection | V1 |
| Apnea-ECG | 사전에 지정한 외부 생리신호 검증 | V2 |

네 번째 후보는 사전에 사용 여부를 결정합니다. 앞선 세 후보가 실패할 때 새로 추가하는 방식은 피해야 합니다.

### C. 데이터 진단과 모델 검증을 분리

- dataset 통과 여부는 validation 자료의 소형 ANN 결과로만 결정합니다.
- SNN의 성능을 보고 dataset을 선택하지 않습니다.
- 원 순서, 재학습 shuffle, 문맥 길이, position bias를 사전 고정합니다.
- 문헌상 split이 없는 경우 피험자 또는 profile별 split을 실험 전에 확정합니다.
- 모든 후보의 통과 여부와 중단 사유를 함께 보고합니다.

### D. 실패 문장을 사전에 작성

다음과 같은 영문 결과 문장을 미리 등록할 수 있습니다.

**과제의 순서·축적 조건을 충족하지 못한 경우**

> The dataset did not meet our preregistered criteria for joint sensitivity to temporal order and history length.

**과제는 통과했으나 NSMT가 강한 대조를 이기지 못한 경우**

> The task benefited from ordered temporal context, but token-aligned neuronal dynamics provided no clear additional predictive benefit over position-aware attention.

**Multi-timescale 이득이 없는 경우**

> Heterogeneous time constants did not provide a clear advantage over the best validation-selected homogeneous time constant.

**Membrane query의 직접적인 이득이 없는 경우**

> The pre-reset membrane readout conveyed historical information, while its direct use as an attention query showed no clear advantage over late fusion.

마지막 문장에서 historical information의 전달은 별도 probe 근거가 있을 때만 사용합니다.

### E. 서버 비용

이전 CinC의 순서 재학습은 실험 기록 5505–5508행에서 run당 13,314–23,128초가 걸렸습니다. 현재 논문 등록부 187행에는 population LIF 구현이 과거 증분을 반복 합산해 시간축 항 수가 \(T(T-1)/2\)이 된다는 제한도 기록되어 있습니다.

따라서 GPU 4개가 있다는 이유만으로 긴 token 실험을 저비용이라고 가정할 수 없습니다.

권장 순서는 다음과 같습니다.

1. annotation 및 통계만 조사합니다.
2. CAP 27, Motor 26, DWC 25로 최대 **78개의 저비용 ANN 진단**을 수행합니다.
3. 통과한 과제에서만 SNN의 핵심 대조를 수행합니다.
4. V1 또는 해당 primary hypothesis가 통과한 경우에만 나머지 ablation을 수행합니다.
5. 계산 비용, 실패한 학습, 중단 조건까지 모두 보고합니다.

각 run이 수십 분~수 시간 안에 끝나는지는 실제 profiling 전에는 확인 못 합니다.

---

## 7. 별도 제안 — 통제된 합성 과제

실제 데이터만으로 세 기전을 모두 분리하는 것이 어려우므로 보조 실험으로 권합니다.

| 과제 | 생성 방식 | 검증 대상 |
|---|---|---|
| **Ordered interval discrimination** | 같은 연속 파형 조각을 같은 개수로 구성하되 A→B→C와 A→C→B, 사건 간격을 바꾸어 label 결정 | V1 |
| **Multi-timescale latent-state estimation** | 연속 입력이 서로 다른 속도로 변하는 숨은 상태 여러 개를 구동하도록 생성. 각 상태와 그 조합을 예측 | V2 |
| **Context-dependent retrieval** | 초반에 연속값 cue를 제공하고 후반에는 두 종류의 유사한 패턴을 혼합. cue가 가리키는 패턴의 값이나 횟수를 예측 | V3 |

특히 세 번째 과제는 DWC의 취약점을 보완할 수 있습니다.

동일한 후반 입력을 그대로 두고 초반 cue만 변경했을 때 정답이 바뀌는 쌍을 만들 수 있기 때문입니다. 현재 token의 내용, 길이, 전체 에너지, 동작 빈도만으로 정답을 맞히는 지름길을 통제할 수 있습니다.

V2의 합성 과제는 생성에 사용하는 시간상수를 NSMT의 τ와 정확히 일치시키지 않을 것을 권합니다. 학습과 평가에서 시간상수 범위도 일부 다르게 설정해야 현재 구조에 유리하도록 생성했다는 비판을 줄일 수 있습니다.

---

## 8. 확인하지 못한 것

다음은 이번 조사에서 해결되지 않은 사항입니다.

1. **12개 후보의 직접적인 순서 필요성 입증** — 동일 token의 표본별 shuffle 재학습, 강한 position-aware attention, memoryless 대조를 모두 만족하는 발표 결과는 확인 못 함.
2. **CAP Sleep의 정확한 19명 연구 대상 ID**와 고립 A-phase annotation의 충분성.
3. **Electric Motor Temperature의 동일 조건 SNN baseline**과 제안한 48분 진단의 절대 도달 성능.
4. **DWC 데이터 자체의 license**, exemplar별 복수 정답 제공 여부, 소형 1.1M 이하 모델의 동일 protocol 성능.
5. **CAMELS-US의 최신 배포 파일이 원논문의 수정된 Maurer forcing과 완전히 동일한지** 여부. [저자 저장소](https://github.com/kratzert/ealstm_regional_modeling)는 수정된 forcing을 별도로 사용했다고 설명합니다.
6. **RoNIN 공개 데이터만 사용한 body heading 기준 성능**과 정지 상태별 충분한 표본 수.
7. **ISRUC-Sleep의 명시적인 데이터 license**와 Li et al.의 90/10 분할이 완전히 피험자 독립인지 여부.
8. **CinC 2018 전체 피험자 수의 불일치**. [공식 페이지](https://physionet.org/content/challenge-2018/1.0.0/)에는 1,985명이라고도 적혀 있으나 공개 994와 test 989의 합은 1,983입니다. 표에는 분할 숫자를 사용했습니다.
9. **LG 18650HG2의 전체 시간표본 수**와 정해진 단일 평가 표준.
10. 제안한 모든 실험의 실제 GPU 시간과 메모리 소비량.

---

## 최종 권고

제 판단으로는 **논문의 세 contribution을 하나의 dataset으로 동시에 증명하려는 목표를 완화하는 것이 좋습니다.**

| 논문의 질문 | 가장 적절한 실증 과제 |
|---|---|
| 왜 데이터 시간과 neuron 시간을 정렬하는가? | CAP Sleep의 시간 간격 및 연속성 판정 |
| 과거를 얼마나 오래 기억해야 하는가? | Electric Motor Temperature의 서로 다른 열 축적 |
| 그렇게 기억한 상태를 어떻게 활용하는가? | DWC의 exemplar-conditioned selection |
| 기존 생체신호 과제로도 일반화되는가? | Apnea-ECG |
| 모델이 기전 자체를 학습할 수 있는가? | 통제된 합성 과제 |

**하나만 먼저 조사한다면 CAP Sleep Database, 두 개까지라면 Electric Motor Temperature를 추가하겠습니다.** DWC는 V3의 직접 검증을 위한 세 번째 선택입니다.

그리고 세 과제가 모두 실패하더라도, 사전에 고정한 검증에서 어느 조건까지 성립하고 어느 조건에서 추가 이득이 사라지는지를 보여 주는 결과는 현재 논문 등록부의 C7인 *A falsification protocol for memory claims*를 강화할 수 있습니다.

이번 감사에서는 지정된 commit과 조사 사본을 읽고 공개 원문을 검색했습니다. 파일 생성·수정, `ASSESMENT.md` append, 데이터 다운로드 및 학습은 수행하지 않았습니다.