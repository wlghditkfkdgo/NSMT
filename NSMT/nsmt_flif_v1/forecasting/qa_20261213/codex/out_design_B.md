**판정은 질문 2는 ‘수정’, 질문 4의 개입 영향 행렬과 query 경로 실험은 ‘수정’, 자연 반사실 실험은 ‘다시 설계’입니다.**

먼저 고쳐야 할 해석은 다음입니다.

- **fill은 위치 신호나 초기 과도 구간을 제거하는 조작이 아닙니다.** branch 초기조건을 바꾸며, 첫 token의 sample별 정보를 추가하고 soma의 초기 과도 구간은 남깁니다.
- **Neocortex 입력 token 하나만 바꾸는 실험에서는 lag 1도 state를 통한 영향입니다.** patch overlap은 개입의 자연스러움에 관한 문제이지, 고정해 둔 이웃 token으로 새로운 직접 계산 경로를 만드는 것은 아닙니다.
- **같은 0 token에서 얻은 donor query도 다른 beat에 넣으면 activation splicing입니다.** 현재 입력이 같다는 조건만으로 donor query와 recipient의 hippocampus key/value가 자연스러운 조합이 되지는 않습니다.
- 기존 기록의 **“fill model은 자기 과거 내용에 전부 기댄다”, “충전 곡선이 없어도 같은 정확도”는 과도한 해석**입니다. 서로 다른 파괴 조작의 성능 하락이 비슷하다고 의존도의 전부를 설명할 수 없고, 뚜렷한 차이 없음은 동등성 입증이 아닙니다. [기존 해석](</home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/docs/MODI_PROJECT_LOG.md:23425>)

확인한 checkout은 요청한 branch와 HEAD에 일치합니다. 두 제안 script는 아직 없으므로 **구현 승인에 앞선 설계 감사**입니다. 파일 수정·학습·새 평가 실행은 모두 **not run**입니다.

---

**질문 2 — fill model에서 위치 구조가 줄어든 이유**

**(1) 판정: 수정. 층별 측정과 초기값 교환은 유지하고, 충전 곡선 분석은 다시 설계해야 합니다.**

**Code에서 확인한 사실**

- fill은 embedding neuron과 모든 Neocortex population neuron의 branch를 **각 neuron 자신의 첫 입력 전류**로 채웁니다. soma는 여전히 0에서 시작합니다.
- 마지막 출력은 soma reset 전 membrane입니다. 반면 neuron의 보조 기록에 있는 `voltage`는 soma reset 후 값이므로, 그대로 가져오면 측정 대상이 달라집니다. [neuron 초기화·readout](</home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/neurons.py:389>)
- 기존 위치 해독기는 **feature별 평균 제거와 표준편차 나눗셈을 수행한 ridge classifier**입니다. [위치 해독 구현](</home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/cvp_eval.py:274>)
- **ETTh2는 Neocortex 층이 하나**입니다. 모든 ETT run에 층 2를 요구하면 안 됩니다. [dataset별 설정](</home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/scripts/run_ett_dual.sh:210>)

**(2) 고칠 점**

| 우선순위 | 수정 사항 |
|---|---|
| **P1** | “출력 크기 증가”, “전체 분산 증가”, “위치 해독 감소”를 별개로 취급해야 합니다. 공통 배율만 커지면 위치 분산 몫은 그대로이고, 표준화한 ridge 정확도도 그대로입니다. 큰 평균 offset만 생겨도 L2는 커질 수 있지만 중심화한 전체 분산은 커지지 않을 수 있습니다. |
| **P1** | **첫 token 정보의 잔류**를 별도 가설로 추가하십시오. fill은 공통적인 충전 profile을 줄이는 동시에 sample마다 다른 첫 token 정보를 오래 유지하여 위치 간 차이를 가릴 수 있습니다. |
| **P1** | **입력 위치 구조와의 상호작용**을 추가하십시오. MIT-BIH의 R-peak에서 시작하는 파형과 뒤쪽 zero padding은 입력 자체의 위치 단서입니다. 이는 기록에서 확인되지만, 이번 감사에서 data를 재측정하지는 않았습니다. [전처리 기록](</home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/docs/MODI_PROJECT_LOG.md:11587>) |
| **P1** | 초기값 교환 시 상위 model의 설정 문자열만 바꾸지 말고, **실제 모든 대상 neuron의 초기화 flag**가 바뀌었는지 확인해야 합니다. 현재 설정은 생성 시 neuron에 전달됩니다. |
| **P2** | soma의 threshold/reset, 앞층 spike 변화, 학습된 branch 혼합 weight, 내부 BatchNorm의 영향을 포함하십시오. 최종 위치 구조는 branch의 선형 충전만으로 결정되지 않습니다. |
| **P2** | “학습이 위치를 덜 쓰게 했다”를 “학습된 표현에서 위치가 덜 선형적으로 읽힌다”로 좁히십시오. 해독 가능성과 task에서의 사용은 다릅니다. |
| **P3** | 모든 branch를 합쳐 차원을 늘린 probe보다 branch별 동일 차원 probe를 우선하십시오. 합친 결과는 보조로 두어 차원 증가의 이점을 구분합니다. |

**(3) 기대효과와 가설**

가설들은 서로 배타적이지 않습니다.

| 가설 | 구분에 도움이 되는 결과 | 그 결과만으로 알 수 없는 것 |
|---|---|---|
| 0 초기조건의 과도 구간이 위치 단서를 만든다 | 같은 weight에서 초기조건만 바꿔 위치 구조가 달라짐; 고정 전류 재생에서 초기조건 항이 그 변화를 설명함 | 학습된 model 사이 차이의 대부분이 그 원인이라는 결론 |
| fill이 sample별 첫 token 성분을 크게 남긴다 | 위치 내 분산 증가, 첫 token과 후속 state의 연관 증가, 초기조건 항의 sample별 변동 증가 | 그 정보가 task에 유용한지 |
| 입력 파형·padding이 위치 구조를 만든다 | 원 token·embedding 입력 전류·기억 없는 출력에서도 위치 해독 가능; padding 조건별 차이 | recurrent dynamics가 불필요하다는 결론 |
| 학습된 함수와 초기조건이 상호작용한다 | 초기값 교환 효과가 기준과 fill weight에서 다름 | 교환이 되돌아오지 않는다는 사실만으로 “학습 적응이 원인”이라는 결론 |
| 위치 분산 몫 감소가 주로 분모에서 나온다 | 위치 간 분산은 실질적으로 유지되고 위치 내 분산이 증가 | L2 증가만으로는 판별 불가 |

기억 없는 fill 출력의 위치 해독이 더 높은 결과는 모순이 아닙니다. **기억을 끄더라도 두 model은 weight와 token별 초기화 함수가 다릅니다.** fill에서는 매 token의 branch가 그 token 전류로 시작하므로, 현재 입력의 위치 단서가 더 잘 드러날 가능성이 있습니다. 이것은 현재로서는 해석이지 확인된 원인은 아닙니다.

**(4) 분석 방법·사전 판정 규칙**

**층별 측정은 다음처럼 보완하십시오.**

- 원 token → embedding 입력 전류 → embedding neuron → 실제 존재하는 각 Neocortex 층을 측정합니다.
- 각 neuron에서 branch의 갱신 후 state, soma reset 전 membrane, spike를 구분합니다.
- 최종 membrane 외에 **BatchNorm을 거친 실제 attention query**의 크기·분산도 보고합니다. 기존 수치와의 비교는 기존 membrane 지점에서 유지합니다.
- 위치 해독은 기존 recipe를 고정하고, 다음 분산 분해를 함께 기록합니다.

\[
V_{\mathrm{position}}
=\mathbb E_t\|\mathbb E_i[o_{i,t}]-\mathbb E_{i,t}[o]\|^2,
\qquad
V_{\mathrm{within}}
=\mathbb E_t\mathbb E_i\|o_{i,t}-\mathbb E_i[o_{i,t}]\|^2.
\]

\[
V_{\mathrm{total}}=V_{\mathrm{position}}+V_{\mathrm{within}}.
\]

이렇게 하면 위치 간 차이가 작아졌는지, sample별 차이가 커졌는지 구분할 수 있습니다. “분자가 그대로”는 단순한 비유의성으로 판정하지 말고, 사전에 정한 equivalence 범위로 평가해야 합니다.

**초기값 교환은 네 칸을 그대로 유지하되, primary에서는 checkpoint의 BatchNorm 통계를 고정하십시오.**

- 기준 weight: 0 초기값 ↔ fill 초기값.
- fill weight: 0 초기값 ↔ fill 초기값.

이는 **해당 고정 model에서 초기조건을 바꾼 인과적 효과**를 측정합니다. 다만 교환한 칸은 학습 때 보지 않은 activation 분포이므로, native model 간 차이의 원인을 완전히 분해하지는 못합니다.

BatchNorm 재추정은 필요하면 secondary로 수행하십시오. 학습 data만 사용하고, **초기조건과 normalization을 함께 바꾼 별도 조작**이라고 표시해야 합니다. 학습하지 않은 weight에서도 공통 BatchNorm 통계를 고정한 비교를 primary로, 조건별 재추정을 secondary로 두는 편이 해석이 명확합니다.

**충전 곡선은 늦은 위치 평균으로 나누지 않는 편이 낫습니다.**

이 구현의 reset 없는 branch에서, 입력 전류를 \(c_t\), \(a_k=1-1/\tau_k\), token 처리 전 초기값을 \(b_{\mathrm{init},k}\)라 두면:

\[
b_{t,k}
=a_k^{t+1}b_{\mathrm{init},k}
+\frac1{\tau_k}\sum_{j=0}^{t}a_k^{t-j}c_j.
\]

따라서 **동일한 입력 전류 sequence를 재생할 때**:

\[
b^{\mathrm{fill}}_{t,k}-b^{\mathrm{zero}}_{t,k}
=a_k^{t+1}c_0.
\]

이 식은 code의 branch dynamics에서 도출되는 관계입니다. \(1-a_k^{t+1}\) 곡선은 입력 전류가 일정할 때의 특수한 경우입니다. 실제 뒤쪽 입력은 padding 등으로 달라지고, 늦은 위치가 steady state라는 보장도 없습니다.

가장 간단하고 강한 보완은 **각 neuron의 실제 입력 전류를 저장해 고정한 뒤 branch만 두 초기조건으로 재생하는 분석**입니다. 첫 전류를 population 평균과 sample별 편차로 나누면, 공통 초기 profile과 sample별 첫 token 잔류도 구분할 수 있습니다. 단, 전체 network의 초기값을 교환하면 앞층 출력 때문에 뒤층 전류도 달라지므로 위 차이식을 그대로 적용해서는 안 됩니다.

**판정 후보는 다음처럼 좁히십시오.**

- 제안한 해독 정확도 차이 기준은 **“크고 일관된 양방향 초기조건 효과”**의 기준으로는 사용할 수 있습니다.
- 이를 **“초기값이 원인” 또는 “대부분의 원인”**의 필요충분조건으로 쓰는 것은 부적절합니다.
- 두 weight에서의 교환 효과와 그 차이, 위치 간·위치 내 분산 변화를 각각 판정하십시오.
- 한 방향만 반응하면 실패로 묶지 말고 **초기조건 × 학습된 함수의 상호작용**으로 기록하십시오.
- ETT의 native model 간 평균 차이가 작아도, 교환 효과까지 작다는 뜻은 아닙니다. 보고용 분석을 유지하는 것이 맞습니다.

**(5) 쓸 수 있는 주장 / 없는 주장**

- **가능:** “고정 weight에서 branch 초기조건을 바꾸면 위치 해독 가능성이 변하며, 그 변화는 초기조건의 감쇠 항 및 입력 위치 구조와 관련된다.”
- **조건부 가능:** “fill의 낮은 위치 분산 몫은 위치 간 분산 감소보다 위치 내 분산 증가로 주로 설명된다.”
- **불가:** “fill은 positional information을 제거했다”, “위치 신호 대부분이 충전 곡선이다”, “model이 위치를 덜 사용하도록 학습됐다”, “위치 정보가 정확도에 필요 없다.”

---

**질문 4 — 개입 영향 행렬**

**(1) 판정: 수정 후 승인 가능. ‘model-internal causal influence’를 측정하는 실험으로 타당합니다.**

**Code 사실:** 평가 모드에서 Neocortex는 token 축으로 순방향 계산하며, 기억 없는 실행은 모든 token을 독립적인 길이 1 sequence로 처리합니다. 따라서 다른 token으로 영향이 전달되는지 검사하는 대조로 적절합니다. [순방향·기억 없는 실행](</home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/model.py:1411>)

**(2) 고칠 점**

- **P1 — 인과 주장의 대상:** “과거 신호가 현실의 현재 신호를 일으킨다”가 아니라, **“과거 token에 대한 계산상 개입이 현재 representation을 바꾼다”**입니다.
- **P1 — overlap 해석:** Neocortex 입력 tensor의 \(s\)만 바꾸고 나머지를 고정하면 \(t>s\)의 변화는 lag 1부터 state 경로입니다. lag ≥ 2는 비중첩 raw 구간에 관한 설명을 쉽게 하지만, 개입으로 생긴 부자연스러운 입력 조합을 해소하지는 않습니다.
- **P1 — raw 개입의 전처리:** ETT는 전체 입력 window의 평균·표준편차로 정규화합니다. raw 구간 변경 후 이를 다시 계산하면 다른 모든 token도 변합니다. **국소 경로를 격리하려면 recipient의 정규화 통계를 고정**해야 합니다. [ETT 정규화](</home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/forecast_wrap.py:169>)
- **P2 — 크기:** 출력 norm으로 나눈 값만 보고하지 말고 입력 perturbation norm, 출력 변화의 절대 크기, 중심화한 출력 변동 대비 크기를 함께 보고하십시오.
- **P2 — 검출:** 작은 잡음 한 크기에서 영향이 없다고 기억이 없다고 결론내리지 마십시오. hard spike threshold 때문에 크기별 반응이 달라집니다.
- **P3 — 순서 섞은 대조:** 원래 token 번호가 아니라 **실제 scan 순서**로 영향 행렬을 정렬해야 합니다. 원래 시간 순서에서 삼각형을 요구하면 잘못된 검사가 됩니다.

**(3) 기대효과와 가설**

이 실험의 비자명한 결과는 영향의 존재 자체보다 **도달 범위, 크기, source 내용에 따른 차이, 학습 전후 변화**입니다.

- 학습하지 않은 network에도 영향이 있으면 recurrent dynamics 자체의 효과입니다.
- 학습 후 영향이 달라지면 학습이 전달 특성을 바꿨다는 근거입니다.
- 영향이 크거나 오래 지속된다고 유용한 기억이라는 뜻은 아닙니다.
- 기억 없는 실행에서 전달이 사라지면 token 간 state 경로라는 설명이 강화됩니다.

**(4) 분석 방법·사전 판정 규칙**

두 개입을 구분해 사용하십시오.

1. **token 단독 개입:** 경로 격리가 가장 명확합니다. 다른 sample token 교체는 큰 변화에 대한 stress test, 작은 perturbation은 local sensitivity로 구분합니다.
2. **raw 구간 개입 후 재-patching:** 같은 raw 지점이 모든 겹치는 patch에서 일관되게 바뀌도록 합니다. 경계에서 매끄럽게 줄어드는 perturbation 등을 사용할 수 있지만, 이것도 자연 data 분포 안에 있다는 보장은 없습니다.

raw 개입에서 영향을 직접 받은 token 집합을 \(S\), 마지막 token을 \(r=\max S\)라고 정의하십시오. 이때:

- 기억 없는 실행은 **\(S\) 밖에서** 변화가 없어야 합니다.
- state 전달은 **\(t>r\)**에서 측정합니다.
- 단순한 source token 기준 lag 대신 실제 변경된 raw 구간과의 거리를 함께 표시합니다.

검사·판정은 다음처럼 분리합니다.

- **구현 검사:** 자기 자신으로 교체, 무개입 반복, 평가 모드·고정 BatchNorm, dropout 비활성화, 상태 초기화, 실제 변경 token 집합 검증.
- **인과 영향 검출:** 무개입 수치 오차보다 큰 변화가 사전에 정한 source/lag 범위에서 반복되는지 평가.
- **영향 범위:** 단일 lag의 우연한 초과로 최대치를 정하지 말고, 연속 통과 범위와 전체 곡선을 함께 보고.
- **제안한 직접 효과 대비 5% 기준:** descriptive horizon으로는 가능하지만 기억 용량·최대 기억 길이로 부르지 않습니다. 직접 효과가 거의 없으면 비율은 정의하지 않습니다.
- 긴 lag일수록 남는 source 위치가 달라지므로, matrix와 source별 곡선을 먼저 보고하고 lag 평균의 대상 구성을 명시합니다.

**(5) 주장**

- **가능:** “고정된 전처리와 weight에서 과거 Neocortex 입력의 개입이 후속 membrane을 변화시켰고, token 간 state를 끊으면 해당 변화가 사라졌다.”
- **불가:** “과거의 생리적·물리적 인과관계를 발견했다”, “그 lag까지 task에 필요한 기억이 있다”, “학습된 장기기억 덕분에 정확도가 높다.”

---

**질문 4 — 이후 query를 통한 경로별 효과**

**(1) 판정: 수정. 대표 실험으로 가장 적합하지만, ‘전체 효과’의 범위를 제한해야 합니다.**

**Code 사실:** 해당 attention에서 query는 Neocortex 출력에서 오고, key/value는 hippocampus 입력에서 옵니다. query는 BatchNorm 후 hippocampus 반복 step에 복제됩니다. hippocampus는 window 전체 token을 볼 수 있습니다. [attention 경로](</home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/layers.py:238>)

**(2) 고칠 점**

- **P1:** 먼저 개입한 Neocortex를 끝까지 실행해 전체 출력 sequence를 얻고, **출력 interface에서 query를 교체**하십시오. source의 query를 복원하면서 내부 branch/soma state까지 복원하면 전달하려던 효과를 지우게 됩니다.
- **P1:** ‘direct’를 **source query 경로**, ‘carried’를 **이후 query 경로**, ‘total’을 **Neocortex query 경로 전체**로 명명하십시오. raw 과거 입력의 전체 효과에는 hippocampus 경로도 있으므로 현재 실험은 그 전체를 재지 않습니다.
- **P1:** query 크기를 맞춘 잡음보다 효과가 커야 한다는 조건은 **인과적 영향 존재의 필수조건이 아닙니다.** 그것은 일반적인 activation 교란보다 source에 대응하는 변화가 특별한지 묻는 추가 검사입니다.
- **P2:** 잡음 대조는 실제 attention query 공간에서 변경 위치, norm, covariance, 위치 사이 perturbation의 연속성을 가능한 범위에서 맞추십시오.
- **P2:** 학습하지 않은 network의 task 반응이 작아도 유용한 기억의 학습을 뜻하지 않습니다. 기존 기록에는 학습 전 출력이 query 변화에 반응하지 않는 사례가 있어, 단순한 출력 비활성화가 대조의 바닥 효과를 만들 수 있습니다.

**(3) 기대효과와 가설**

핵심 가설은 다음입니다.

> **같은 현재·이후 token과 같은 hippocampus 입력을 유지해도, 과거 개입으로 바뀐 이후 query만 전달하면 최종 예측이 달라진다.**

이를 확인하면 representation 변화보다 한 단계 강한 **prediction-level causal use**를 주장할 수 있습니다. 다만 예측 변화와 정확도 이득은 별개입니다.

**(4) 분석 방법·사전 판정 규칙**

원래 query를 \(q\), 개입 후 query를 \(q'\)라 하면 네 조건을 명시하십시오.

| 조건 | source 위치 | 이후 위치 | hippocampus 입력·key/value |
|---|---|---|---|
| 원래 실행 | 원래 query | 원래 query | 원래 값 |
| source query 경로만 | 개입 query | 원래 query | 원래 값 |
| 이후 query 경로만 | 원래 query | 개입 query | 원래 값 |
| Neocortex query 경로 전체 | 개입 query | 개입 query | 원래 값 |

raw 구간 개입에서는 source 한 위치를 **직접 변경된 token 집합**, 이후 위치를 **그 집합의 마지막 token 뒤**로 바꿉니다. query 변경은 모든 hippocampus 반복 step에 일관되게 적용해야 합니다.

**이 저장소에서는 추가적인 강한 검사가 가능합니다.** 단일 attention block에서 key/value가 고정되고, 후속 처리가 token별이며, 분류는 평균 pooling 뒤 선형 head, 예측은 선형 flatten head입니다. 따라서 정적 code로부터는 다음이 예상됩니다.

\[
z_{\mathrm{전체}}-z_{\mathrm{원래}}
=
(z_{\mathrm{source만}}-z_{\mathrm{원래}})
+
(z_{\mathrm{이후만}}-z_{\mathrm{원래}}).
\]

여기서 \(z\)는 **raw logit 또는 예측 벡터**입니다. 이는 실행으로 확인하지 않은 구조적 추론이므로 수치 검사로 검증하십시오. **KL·macro-F1·MSE는 이처럼 더해지지 않습니다.** 일반적인 natural direct/indirect effect와도 구분해야 합니다. [효과 정의의 구분](https://mlanthology.org/uai/2001/pearl2001uai-direct/)

지표는 다음 순서가 좋습니다.

- **분류:** logit 변화와 signed classification margin 변화 → KL·예측 변경률 → 전체 test macro-F1 및 class별 F1 변화.
- **예측:** 예측 벡터 변화 → MSE·MAE 변화.
- **검사:** 기억 없는 실행의 이후 query 효과는 수치 오차 범위 안이어야 하며, 원래 query 복원 후 원래 출력을 재현해야 합니다.

사전 판정은 세 개를 분리하십시오.

1. **경로의 존재:** 이후 query만 바꿔 예측 벡터가 무개입 오차보다 변하는가.
2. **task 관련 방향성:** 그 변화가 정답 margin·오차에 어떤 방향으로 작용하는가.
3. **일반적인 교란 이상의 특이성:** matched perturbation 대조와 차이가 있는가.

corruption 방법과 metric 선택에 따라 activation patching 결론이 달라질 수 있다는 점은 관련 방법론 연구에서도 확인됩니다. [Zhang & Nanda](https://arxiv.org/abs/2309.16042)

**(5) 주장**

- **가능:** “hippocampus 입력을 고정한 상태에서, 과거 개입이 state를 통해 바꾼 이후 query가 최종 예측에 인과적으로 영향을 주었다.”
- **조건부 가능:** “이 개입군에서 원래 history와 대응하는 query가 교란한 query보다 낮은 task loss를 보였다.”
- **불가:** “과거 정보는 Neocortex를 통해서만 전달된다”, “과거 정보의 전체 인과적 기여도를 분해했다”, “이 architecture의 정확도 이득이 증명됐다.”

---

**질문 4 — 같은 0 token을 이용한 자연 반사실**

**(1) 판정: 관찰 분석은 수정, donor query 교환의 ‘자연 반사실’ 해석은 다시 설계.**

**Code 사실:** MIT-BIH CSV 경로는 window별 정규화를 하지 않고, model의 추가 padding은 끝값 복제입니다. 따라서 **실제로 Neocortex에 들어가는 patch tensor가 동일한지** 검사하면 동일 현재 입력을 정의할 수 있습니다. zero-token 비율과 해당 표본 구성은 이번 감사에서 재산출하지 않았습니다. [CSV 입력 처리](</home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/dataloader.py:322>)

**(2) 고칠 점**

- **P1:** “뒤쪽 위치의 모든 sample이 0”과 “그 위치에서 현재 patch가 전부 0인 sample subset”을 구분하십시오. 후자가 실제 분석 집단입니다.
- **P1:** 같은 위치·같은 현재 patch에서의 출력 차이는 history dependence를 보여주지만, 그 차이는 **파형 내용뿐 아니라 padding 시작 시점·지속 시간**도 담을 수 있습니다.
- **P1:** donor query 교환은 현재 raw patch의 경계 불일치를 줄이지만, **query와 다른 query들, hippocampus key/value 사이의 불일치는 남습니다.**
- **P2:** donor는 같은 위치, 동일한 실제 현재 입력, 사전에 정한 동일 recent suffix 조건을 만족해야 합니다. 여러 위치를 함께 바꾼다면 가능한 한 같은 donor에서 일관된 suffix를 가져오십시오.
- **P2:** class probe에는 위치·padding 길이·연속 0 구간 길이만 사용하는 대조를 포함하십시오. 표본 선택 자체의 class 편향도 보고해야 합니다.
- **P3:** 단순 accuracy보다 macro-F1·balanced accuracy를 함께 보고, beat 단위로 fit/test를 분리하십시오.

**(3) 기대효과와 가설**

- 현재 patch가 정확히 같고 위치도 같은데 query가 다르면, **현재 입력만으로 설명되지 않는 history-conditioned representation**의 근거입니다.
- 최근 여러 token까지 동일하게 고정해도 차이가 남으면, 더 이전 history에서 온 차이라는 주장이 강해집니다.
- class가 읽히면 label 관련 정보가 있다는 뜻입니다. 실제 classifier가 그 정보를 이용한다는 결론은 교환 실험이 추가로 필요합니다.
- 기억 없는 실행에서 분산이 사라지는 것은 중요한 점검이지만, 학습된 유용성의 증명은 아닙니다.

**(4) 분석 방법·사전 판정 규칙**

분석 단위를 **고정 위치의 동일 입력 집단**으로 두십시오. 먼저 현재 patch만 같은 집단, 다음으로 최근 suffix까지 같은 집단을 분석합니다. 직전 patch가 일부 nonzero라는 사실은 첫 분석을 무효화하지 않습니다. 다만 **더 먼 과거**를 주장하려면 그 직전 patch도 통제해야 합니다.

- 출력 분산은 위치별 조건부 분산으로 계산합니다.
- probe는 train에서 적합하고 test에서 평가합니다.
- donor는 예측 결과를 보고 고르지 않습니다.
- 적격 beat 수, class 구성, 변경한 query 수를 함께 보고합니다.
- 성능 변화는 **전체 test set에서 적격 beat만 개입한 값**과 **적격 subset의 값**을 구분합니다.
- 제안한 macro-F1 하락 기준은 명시한 교환 조작에 대한 reliance 기준으로는 유지할 수 있습니다. 이것을 자연 반사실의 검증 기준으로 쓰면 안 됩니다.

ETT에는 같은 장치를 억지로 만들지 않는 편이 좋습니다. raw 값이 같은 patch라도 window 정규화가 다르면 실제 Neocortex 입력은 다릅니다. 정확히 같은 processed patch와 recent suffix가 충분히 존재하는지 먼저 확인하고, 없으면 **자연 대응쌍 없음**으로 기록하십시오. nearest-neighbor matching은 근사 분석이고, 인위적으로 같은 suffix를 넣는 것은 synthetic intervention입니다.

**(5) 주장**

- **가능:** “동일한 현재 입력에서도 query는 sample별 history에 따라 달랐다.”
- **조건부 가능:** “동일한 recent suffix를 통제한 뒤에도 이전 history의 정보가 남았다.”
- **교환 후 가능:** “해당 history-conditioned query의 교체가 예측에 영향을 주었다.”
- **불가:** “분포 이동 없는 자연 반사실이다”, “교체 하락은 과거 내용만의 정확도 기여다”, “padding과 무관한 파형 기억임이 입증됐다.”

---

**대표 실험 하나를 고른다면**

**국소 raw 구간 개입 후 재-patching하고, 직접 변경된 patch 뒤의 query만 원래 hippocampus에 전달하는 실험**을 고르겠습니다. 개입 영향 행렬을 이 실험의 경로 점검으로 포함합니다.

1. recipient의 정규화 통계와 hippocampus 입력을 고정합니다.
2. Neocortex용 raw 구간만 작게 변경하고 모든 겹치는 patch에 일관되게 반영합니다.
3. 직접 변경된 마지막 patch 이후에서 representation 변화가 남는지 확인합니다.
4. 그 이후 query만 바꿔 최종 예측 변화를 측정합니다.
5. 기억 없는 실행, 무개입·복원, 크기와 구조를 맞춘 perturbation을 대조합니다.

이것은 **patch 불일치 문제를 줄이면서 state 전달과 예측 사용을 한 실험 안에서 연결**합니다. 그래도 자연 data의 인과관계나 재학습 architecture의 정확도 우위까지 증명하지는 않습니다.

공통적으로 donor draw는 run 안에서 평균내고 독립 seed처럼 세지 않아야 합니다. MIT-BIH는 beat 단위 paired uncertainty, ETT는 겹치는 window와 channel 의존성을 고려한 시간 block 단위 uncertainty를 사용하십시오. seed 간 변동은 별도로 보고합니다. 성능 변화 판정에는 기존 기준을 유지하되, **모델 채택은 ‘해당 없음—분석 개입’**으로 함께 표시하는 것이 맞습니다.

**“과거 바꾸기” 결과가 주장에 역행하는가**

**약한 주장에는 역행하지 않습니다. 강한 주장에는 근거가 부족하다는 사실을 드러냅니다.**

| 주장 | 기존 결과에 대한 판단 |
|---|---|
| query가 sample의 history와 무관하다 | 과거 교체 민감도는 이 설명에 반대되는 증거 |
| prediction이 자기 history와 대응하는 query에 민감하다 | 지지하되, 내부 일관성 파괴가 포함됨 |
| model이 유용한 과거 내용을 활용한다 | 가능성과 양립하지만, 기존 교체 실험만으로 확정 불가 |
| 그 활용 덕분에 대조 model보다 정확도가 높다 | 기존 교체 실험으로는 판단 불가 |
| 자연스러운 history 변화에도 견고하다 | 기존 실험은 자연스러운 변화인지 보장하지 않아 판단 불가 |

현재 paper에서 방어하기 좋은 목표 문장은 **“과거 token 개입이 carried state를 통해 이후 Neocortex representation과 prediction에 영향을 준다”**입니다. **“그 기억이 정확도 이득을 만든다”**는 별도의 비교 근거가 필요한 주장으로 남겨야 합니다.