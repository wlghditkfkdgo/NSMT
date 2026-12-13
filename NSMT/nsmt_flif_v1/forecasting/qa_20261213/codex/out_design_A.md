**세 설계 모두 수정이 필요합니다.** 고정 시간 상수 `{2,4,8,16}` 비교와 MIT-BIH readout 비교는 수정 후 진행할 만합니다. Positional encoding 비교도 유효하지만, 현재 초안의 판정 규칙만으로 “같은 역할을 한다”거나 “대체한다”까지 결론낼 수는 없습니다.

먼저 바로잡아야 할 핵심은 다음입니다.

- 기존 learnable τ가 “거의 움직이지 않았다”는 설명은 **ETT의 일부 설정에 해당**합니다. MIT-BIH에서는 상당히 움직였다는 기록이 있습니다.
- 현재 코드에는 제안한 **reset 후 membrane → BatchNorm**, **spike → BatchNorm** 비교 경로가 아직 없습니다.
- **Data processing inequality는 재학습 정확도나 선형 probe 성능의 순위를 보장하지 않습니다.**
- 현재 attention에서는 **위치와 무관한 상수 bias도 출력을 바꿉니다.** Relative position bias의 이득을 전부 위치 정보의 이득으로 해석하면 안 됩니다.

검토한 checkout은 `exp/nsmt-flif-neo`, HEAD `3f5d6ffe499f1f37c23a23910c7eea9b1b6c3c27`입니다. 아래에서 **[코드 확인]**, **[기록 확인]**, **[논리·추론]**, **[제안]**을 구분합니다. 파일 수정·실험 실행·실행 검증은 하지 않았습니다. 신규 실험 결과는 모두 **not run**입니다.

---

**질문 1 — branch 시간 상수 `{2,4,8,16}`과 학습되는 ε**

**(1) 판정: 고정 절반 구성은 설계 승인, 학습되는 ε 구성은 수정 필요**

고정 구성은 “더 빠른 시간척도 집합이 현재 과제에 유리한가”를 묻는 적절한 비교입니다. 학습되는 ε는 유효하지만, **시간척도 집합의 미세 조정**과 **unit별 이질성 증가** 중 무엇을 시험하는지 먼저 고정해야 합니다.

**(2) 고쳐야 할 점**

- **P1 — ε의 공유 범위를 주 질문에 맞추십시오.**

  두 초안 중에서는 **population neuron 모듈마다 branch별 ε 네 개를 공유하는 방식**을 주 실험으로 권합니다. Embedding neuron과 각 Neocortex 층은 각각 자기 ε 네 개를 갖되, 같은 층의 unit들은 이를 공유합니다.

  이유는 사용자 질문이 우선 `{2+a,4+b,8+c,16+d}`라는 **네 시간척도의 조정**에 있기 때문입니다. `[D,4]` 방식은 여기에 unit별 시간척도 분화를 추가합니다. 그것도 타당한 실험이지만, “네 ε의 효과”보다 넓은 질문입니다.

  원문을 가장 엄격하게 해석하면 **Neocortex 전체가 공통 ε 네 개를 공유**하는 구성도 가능합니다. 따라서 사전 등록에는 “전체 공유 / 모듈별 공유 / unit별” 중 하나를 명시해야 합니다. 세 방식을 한 실험처럼 취급해서는 안 됩니다.

  **추천:** 모듈별 네 개를 주 실험으로 두고, unit별 학습은 이질성 자체를 조사할 때 별도 secondary experiment로 둡니다. 둘 다 필수는 아닙니다.

- **P1 — 기존 learnable τ 기능을 그대로 사용하면 soma까지 학습됩니다.**

  **[코드 확인]** 기존 구현은 branch를 unit × branch별로 학습하면서 soma 시간 상수도 unit별로 학습합니다. 새 실험은 **branch ε만 학습하고 soma τ는 고정**해야 하므로 별도 제어가 필요합니다. No-decay 분류도 현재 특정 parameter 이름을 검사하므로, 새 ε parameter가 실제로 weight decay 0 그룹에 들어가는지 확인해야 합니다.  
  근거: [neurons.py:262](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/neurons.py:262), [utils.py:275](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/utils.py:275).

- **P1 — “초기에는 bit 단위로 같다”는 보장사항이 아니라 검증사항입니다.**

  \(\theta=0\)이면 시간 상수는 수학적으로 동일합니다. 그러나 parameter shape, broadcasting, 구현 경로가 달라질 수 있습니다. 공통 parameter·BatchNorm buffer·난수 상태·초기 출력·spike·공통 parameter의 gradient를 비교해야 합니다. ε를 고정한 상태에서도 고정 시간 상수 구성과 동일하게 동작하는지 확인하는 것이 좋습니다.

- **P2 — 학습 이동 보고를 평균 ε보다 넓히십시오.**

  제안한 \(|\tanh\theta|\), 경계 근처 비율, branch별 평균에 더해 층별 분포, 실제 \(\tau\), 감쇠 계수 \(1-1/\tau\), gradient 크기와 실제 optimizer update 크기를 기록하십시오. 평균만으로는 서로 반대 방향의 unit별 이동을 놓칩니다.

  수학적으로 tanh의 범위는 열린 구간이지만, 부동소수점에서는 ±1로 포화될 수 있습니다. 경계 도달·유한값 검사를 포함해야 합니다.

- **P3 — unit별 구성과 학습률 탐색을 자동으로 추가하지 마십시오.**

  먼저 선택한 ε 구성 하나를 고정하십시오. 학습률이나 공유 범위를 test 결과에 따라 고르면 “ε 효과”와 탐색 효과가 섞입니다.

**(3) 기대효과와 근거**

**[코드 확인]** branch는 reset 없이 입력 전류를 적분하고, soma에서 발화와 subtractive reset이 일어납니다. 현재 population LIF의 branch 동역학은 수학적으로 다음 Euler recurrence에 해당합니다.

\[
b_t=\alpha b_{t-1}+(1-\alpha)I_t,\qquad
\alpha=1-\frac1\tau.
\]

실제 구현은 과거 증분을 재합산하므로, 이 recurrence와의 수치적 일치 여부는 별도 문제입니다.  
근거: [neurons.py:292](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/neurons.py:292), [neurons.py:510](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/neurons.py:510).

**[논리·추론] “절반”이 바꾸는 것**

- 과거 상태의 잔존 비율을 줄이고 현재 입력의 유입 비율을 높입니다.
- Zero initialization에서 더 빨리 충전되므로, 발화 시점과 시작 경계에서 생기는 위치 profile도 달라질 수 있습니다.
- 시간척도 **집합**으로 보면 `{4,8,16}`은 남고, 가장 느린 `32`가 빠지며 빠른 `2`가 들어옵니다.

**바꾸지 않는 것**

- Branch 수, token 수, patch/stride, soma τ, reset 방식, query 인터페이스는 같습니다.
- 일정한 입력에 대한 개별 branch의 정상상태 이득은 같습니다.
- 전체 network의 기억 길이가 정확히 절반이 되는 것은 아닙니다.

기억은 특정 token에서 잘리는 것이 아니라 lag에 따라 \((1-\alpha)\alpha^{\text{lag}}\)로 감쇠합니다. 정확한 discrete e-folding time은 \(-1/\log\alpha\)이므로, Euler parameter τ와 동일하지 않습니다.

**[기록 확인]** 일정 입력에서 τ 16 branch의 충전 비율은 11 token에서 50.8%, 24 token에서 78.8%로 기록되어 있습니다. τ 32는 각각 29.5%, 53.3%입니다. 따라서 `{2,4,8,16}`은 짧은 window의 충전을 빠르게 하면서도, 가장 느린 branch에는 window 전체에 걸친 transient를 남깁니다. 이 충전 비율은 **기억 능력의 측정값은 아닙니다.**  
근거: [시간 상수 계산 기록](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/docs/MODI_PROJECT_LOG.md:22524).

ε의 상대 범위는 \(1/\tau_0\)입니다. 따라서 빠른 branch에는 상대적으로 큰 변경이고, 느린 branch에는 작은 변경입니다. 첫 branch가 \(\tau\to1\)이면 그 **branch만** 현재 입력에 가까워집니다. Soma와 다른 branch까지 기억이 없어지는 것은 아닙니다.

학습 이동에 대해서는 초안의 설명을 약화해야 합니다.

\[
\frac{\partial(1/\tau)}{\partial\theta}
=-\frac{1-\tanh^2\theta}{\tau^2}.
\]

이 식만으로 “느린 branch는 거의 학습되지 않는다”고 결론낼 수 없습니다. Adam은 gradient의 1차·2차 모멘트로 update를 정규화하므로, 일정한 gradient 배율의 영향은 상당 부분 상쇄됩니다. 실제 이동은 optimizer의 수치 안정화 항, gradient의 일관성, 학습 step 수, saturation 등에 달려 있습니다. [Adam 원문](https://arxiv.org/abs/1412.6980).

**[기록 확인]** 과거 결과는 다음처럼 구분해야 합니다.

- ETT에서는 branch·soma τ 중앙값이 초기값의 1% 안에 머문 설정이 있었습니다.
- MIT-BIH population LIF에서는 중앙값이 −7∼+12% 이동했고, unit별 분포도 넓었습니다.
- τ 학습률을 높인 후에는 ETT에서도 이동이 커졌지만 정확도 이득은 확인되지 않았습니다.

따라서 “학습되는 τ는 움직이지 않았다”는 일반화는 틀립니다. 또한 기존 방식은 soma도 학습했고 초기 시간 상수와 recipe도 달랐으므로, 새 ε 실험의 직접 대조가 아닙니다.  
근거: [기존 τ 이동 기록](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/docs/MODI_PROJECT_LOG.md:14425), [학습률 변경 후 기록](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/docs/MODI_PROJECT_LOG.md:15008).

**사전 예상:** 정확도에서 뚜렷한 차이가 없다는 예상은 합리적인 약한 가설입니다. 지난 짧은 τ 실험도 채택되지 않았습니다. 다만 “MIT-BIH에서 ε가 더 움직인다”는 것은 명목 학습률만으로 보장되지 않으며, 실제 update를 측정할 secondary hypothesis로 두는 것이 적절합니다.

**(4) 결과 분석 방법**

비교의 역할을 다음처럼 고정하십시오.

| 비교 | 답하는 질문 | 위계 |
|---|---|---|
| 고정 `{2,4,8,16}` − 기존 시간 상수 | 빠른 시간척도 집합의 효과 | 주 비교 |
| 학습 ε − 고정 `{2,4,8,16}` | 같은 초기값에서 ε 학습을 허용한 효과 | 주 비교 |
| 학습 ε − 기존 시간 상수 | 최종 후보의 실용적 개선 여부 | 보고·채택 비교 |

ε가 고정 절반 구성보다 좋아도 기존 기준보다 나쁘면, 현재 model을 바꿀 근거는 없습니다. 반대로 전체 개선이 있어도 ε 대조에서 차이가 없으면 “ε 학습이 개선을 만들었다”고 쓰면 안 됩니다.

기존의 뚜렷한 차이·채택 규칙을 각각 적용하고, seed별 차이와 ETT dataset별 결과를 함께 보고하십시오. **30 run은 ε 구성 하나의 제한된 비교로는 적절합니다.** 공유 방식이나 최적 학습률까지 규명하는 규모는 아닙니다. Reproduction과 구현 검증은 이 30개와 별도입니다.

**(5) 논문 문장**

- **사용 가능:** “We compare a faster bank of dendritic time constants with the reference bank, and separately evaluate bounded adaptation initialized at the same values.”
- **결과에 따라 사용 가능:** “Under the evaluated recipe, bounded adaptation did not meet the predefined improvement criterion.”
- **사용 불가:** “Halving the time constants halves the model’s memory horizon.”
- **사용 불가:** “The fixed time constants are optimal,” 또는 “Learnable time constants do not learn.”

---

**질문 3 — reset 전 / reset 후 / spike readout**

**(1) 판정: 수정 필요. Reset 전 membrane 사용 자체는 설계상·논리상 정당합니다**

현재 선택에는 모순이 없습니다. 다만 **정당한 선택이라는 것과 유일하게 올바르거나 성능상 우월하다는 것은 다릅니다.** 초안의 정보론적 근거는 전자를 뒷받침하며, 후자는 실험으로 확인해야 합니다.

**(2) 고쳐야 할 점**

- **P1 — 세 경로를 실제로 구현하고 동일성을 검증해야 합니다.**

  **[코드 확인]** 현재 마지막 Neocortex membrane을 가져오는 adapter는 reset 전 값을 요청하도록 고정되어 있습니다. Model과 runner도 제안한 두 새 readout을 아직 지원하지 않습니다. 기존 spike 옵션은 query projection과 query LIF를 거치므로 그대로 대조에 사용할 수 없습니다.  
  근거: [layers.py:538](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/layers.py:538), [model.py:1028](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/model.py:1028).

  세 조건 모두 같은 Neocortex를 실행하고 마지막 readout만 선택하게 하십시오. Query projection·query LIF 제거 시점, BatchNorm 호출 횟수와 축, hippocampus 반복 간 query 공유 방식도 같아야 합니다.

- **P1 — “읽는 값만 변경”의 범위를 정확히 쓰십시오.**

  세 조건은 **동일 architecture에서 readout 선택만 변경한 학습 비교**가 될 수 있습니다. 하지만 spike 조건은 readout의 값뿐 아니라 backward mapping도 달라집니다.

  | Readout | Forward | 마지막 readout의 local backward |
  |---|---|---|
  | Reset 전 membrane | \(m_t\) | Identity |
  | Reset 후 membrane | \(m_t-\vartheta s_t\) | Reset spike를 detach하므로 identity |
  | Spike | \(H(m_t-\vartheta)\) | Arctan surrogate |

  Reset 후와 reset 전의 local derivative가 같은 것은 결함이 아닙니다. 현재 detach-reset 규칙을 일관되게 적용한 결과입니다. **그러나 전체 gradient는 같지 않습니다.** Forward 값이 달라지면 BatchNorm, attention, loss에서 돌아오는 gradient도 달라집니다.

  Spike 조건에 별도 identity backward를 붙이는 비교는 추가 기전 실험일 뿐, 이번 주 실험에 필수는 아닙니다.

- **P1 — BatchNorm은 동일하게 초기화하되 각 조건에서 학습하십시오.**

  최종 running statistics까지 같게 강제하면 각 readout에 맞춰 적응하는 효과를 막습니다. 통제해야 할 것은 초기 buffer·affine parameter, 설정, 입력 축, batch 구성, train/eval 전환입니다. 학습 후 통계가 달라지는 것은 실험 결과입니다.

- **P1 — 저장 기준 run 재사용에는 reproduction gate가 필요합니다.**

  신규 코드에서 기존 조건의 학습 경로와 checkpoint 평가가 재현되어야 합니다. 동일 seed만으로 충분하지 않습니다. 공통 초기 weight, 데이터 순서, optimizer/scheduler, 보조 loss 비활성화, 마지막 epoch 평가를 확인하십시오.

  신규 run은 하나의 고정 commit에서 실행하고, 저장 기준 run의 과거 commit과 checkpoint checksum은 명시적으로 고정해야 합니다. 허용된 기준 commit 차이와 예상 밖 코드 혼합을 구분해야 합니다.

- **P2 — Probe는 모든 학습 조건에 대칭적으로 적용하십시오.**

  Reset 전 readout으로 학습한 기준 model 하나에서만 비교하면 그 표현에 유리한 학습 목적의 영향을 받습니다. 최소한 **세 학습 조건 × 세 seed 각각에서 세 readout을 같은 forward에서 수집**하는 것이 좋습니다. 추가 backbone 학습은 필요 없습니다.

- **P2 — Energy에는 attention 보조 집계를 병기하십시오.**

  **[코드 확인]** 기존 syops는 attention의 두 행렬곱을 제외하며, 저장소에 이를 별도로 세는 코드가 있습니다. 채택 판정은 사용자 규칙대로 syops로 유지하되, attention additions와 합산 추정치를 함께 보고하십시오.  
  근거: [attn_ops.py:1](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/attn_ops.py:1).

- **P3 — ETT 확장은 이번 요청에 필수가 아닙니다.**

  MIT-BIH 3 seed 비교를 먼저 완료하면 됩니다. 결과를 classification에 한정해 쓰십시오. Readout 우위를 forecasting까지 일반화하려면 ETT에서도 별도 비교가 필요합니다.

**(3) 기대효과와 논리 검증**

Threshold를 \(\vartheta\), reset 전 값을 \(m_t\), reset 후 값을 \(r_t\)라 두겠습니다.

\[
s_t=H(m_t-\vartheta),\qquad
r_t=m_t-\vartheta s_t.
\]

**[코드 확인]** Subtractive reset은 spike를 detach해서 수행합니다. Reset 전 readout은 reset 후 값에 threshold × detached spike를 다시 더해 복원합니다.  
근거: [neurons.py:123](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/neurons.py:123), [neurons.py:425](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/neurons.py:425).

**정보 포함 관계는 다음 조건에서 맞습니다.**

고정된 model·threshold·동일 forward의 같은 시점에서 \(s_t\)와 \(r_t\)는 \(m_t\)의 결정적 함수입니다. 따라서 어떤 target \(Y\)에 대해서도

\[
I(Y;s_t)\le I(Y;m_t),\qquad
I(Y;r_t)\le I(Y;m_t)
\]

가 성립합니다. 이는 deterministic processing에 대한 data processing inequality입니다. [정보이론 정리](https://web.stanford.edu/class/ee377/lecture-notes.pdf).

여기에 네 가지 제한이 필요합니다.

1. **엄격한 정보 손실은 보장되지 않습니다.**  
   실제 분포가 겹치는 구간을 사용하지 않거나, 잃는 구분이 target에 무관하면 equality가 가능합니다.

2. **Subtractive reset은 발화한 unit의 크기를 전부 지우지 않습니다.**  
   발화 여부를 알고 있으면 \(m_t=r_t+\vartheta s_t\)로 복원됩니다. 문제는 reset 후 값 **하나만** 볼 때 발화 여부가 모호해질 수 있다는 것입니다. \(r_t\in[0,\vartheta)\)에서는 발화 전후 두 경우가 겹칠 수 있습니다. 또한 reset 후 값이 항상 이 구간에 갇히는 것은 아닙니다.

3. **Spike의 1 bit는 unit 하나·시점 하나 기준입니다.**  
   전체 population이나 spike sequence 전체가 1 bit라는 뜻은 아닙니다.

4. **선형 probe나 학습 정확도에 대한 부등식은 아닙니다.**  
   정보가 더 많아도 선형적으로 읽기 어려울 수 있습니다. 제한된 attention 구조와 optimizer가 유용한 정보를 더 잘 이용한다는 보장도 없습니다.

**다음 step 이후까지 포함하면 어떻게 되는가?**

- 같은 trajectory 전체를 비교하면 각 시점의 결정적 변환이므로 전체 readout sequence에도 같은 포함 관계를 적용할 수 있습니다.
- 그러나 현재의 soma membrane 하나가 **미래 state 전체를 결정하지는 않습니다.** 다음 step에는 branch state와 새 입력도 들어옵니다.
- 따라서 현재 reset 전 값과 미래 reset 후 state를 직접 비교하거나, 서로 다르게 재학습한 model의 정보량 순위를 주장하는 데 위 부등식을 사용할 수 없습니다.
- Target \(Y\) 자체는 과거 token, class, 미래 target 어느 것이어도 됩니다. 제한은 **비교하는 representation 사이의 결정적 관계**에 있습니다.

**설계 근거와 반론의 독립 판정**

| 주장 | 감사 판단 |
|---|---|
| Reset 전 값은 발화 결정에 사용되는 graded evidence다 | 타당 |
| 같은 step에서 읽을 수 있다 | 타당. 추가 미래 입력을 요구하지 않음 |
| Reset 후 값은 발화 크기 정보를 잃는다 | 제한적으로 수정. 발화 여부가 없을 때 모호성이 생김 |
| BatchNorm 뒤에서는 크기 정보가 사라진다 | 일반적으로 부정확 |
| Reset 전 값은 발화 직후 튀므로 분산이 크다 | 명칭과 인과가 부정확. Reset **직전** 값이며 분산 우위는 측정 필요 |
| 실수 query는 모든 전달 신호가 binary라는 주장을 막는다 | 타당 |
| 실수 query이면 attention은 반드시 dense multiply다 | 부정확. Binary key/value를 이용한 conditional accumulation은 가능 |
| Reset 전 readout에는 반드시 추가 state 저장이 필요하다 | 보장되지 않음. Reset 전에 소비하거나 재구성할 수 있으며 hardware 구현에 의존 |

Evaluation에서 BatchNorm은 running statistics가 고정된 affine transform입니다. Channel scale이 0이 아니면 수학적으로 가역적이므로, “BatchNorm이 크기 정보를 없앤다”는 일반 반론은 성립하지 않습니다. Training에서는 batch 통계가 다른 표본·token에 의존한다는 별도 문제가 있습니다. [BatchNorm 원문](https://proceedings.mlr.press/v37/ioffe15.pdf).

**인과성 문장은 좁혀야 합니다.** Neuron recurrence와 reset 전 readout 자체는 입력 전류 sequence에 대해 causal합니다. 하지만 현재 Neocortex의 training BatchNorm은 token들을 함께 정규화하고, 전체 attention도 window의 모든 token을 봅니다. 따라서 전체 model을 strict online causal model이라고 쓰면 안 됩니다. “Readout 선택이 추가적인 미래 접근을 요구하지 않는다”가 정확합니다.

**기대효과:** reset 전과 reset 후의 차이가 작을 것이라는 예상은 가능하지만 근거는 약합니다. Spike와의 비교는 정보 압축, surrogate gradient, BatchNorm 적응이 함께 작용하므로 방향을 확정할 수 없습니다. 과거의 +0.33 %p는 query projection·query LIF도 달랐던 비교라 이번 효과 크기의 예측치로 사용할 수 없습니다.

**(4) 결과 분석 방법**

주 결과는 제안대로 MIT-BIH macro-F1의 두 paired contrast로 둡니다. 뚜렷한 차이 판정과 채택 판정을 따로 표시하고, reset 전 기준을 유지하는 판단과 새 readout을 채택하는 판단의 방향을 명시하십시오.

보고 항목은 다음이 적절합니다.

- BatchNorm **전·후**의 channel별·token별 분포, 상수 channel 비율, 발화율, class별 F1.
- Spike query는 evaluation에서 channel별로 최대 두 값을 갖습니다. Channel마다 값이 다르므로 전체 tensor에 단 두 값만 있다는 뜻은 아닙니다.
- BatchNorm 뒤에서는 원래 spike 0이 일반적으로 실수 0이 아니므로, query의 0 비율을 발화율로 해석하지 않습니다.
- 같은 model에서 \(m_t,r_t,s_t\)를 동시에 수집하고, readout 관찰이 내부 state trajectory를 바꾸지 않는지 확인합니다.

Probe는 **“정보량 측정”보다 “linear decodability 측정”**으로 명명하십시오.

- Recall: 기존 방식대로 위치별 ridge, lag 2–4, 동일 train/test 표본과 train-only 표준화·regularization.
- Class: token pooling 방식을 사전 고정합니다. 주 분석은 token 평균으로 두면 위치별 parameter를 추가하는 효과를 피할 수 있습니다.
- 현재 token만 사용하는 대조를 유지합니다. 위치별 probe는 위치 평균에 의한 성공을 줄이지만, 현재 token과 과거 token의 상관까지 제거하지는 않습니다.
- 세 학습 조건 모두에서 세 readout을 비교하여, **같은 model 안의 차이**와 **학습 조건에 따른 차이**를 구분합니다.

기존 위치별 recall 구현은 이 목적에 적합한 출발점입니다. [probe_mb.py:15](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/probe_mb.py:15).

“학습 없음”은 **backbone 재학습 없음**으로 고쳐 쓰십시오. Ridge probe 자체는 supervised fitting입니다. Probe의 우위는 최종 model이 그 정보를 사용한다는 증거와도 구별해야 합니다.

**(5) 논문 문장**

- **사용 가능:** “We use the soma’s pre-reset membrane potential as a graded attention query while retaining subtractive reset in the recurrent state update.”
- **사용 가능:** “For a fixed trajectory and threshold, the same-step spike and post-reset membrane are deterministic functions of the pre-reset membrane.”
- **사용 불가:** “Pre-reset membrane necessarily yields higher accuracy because it contains more information.”
- **사용 불가:** “Post-reset membrane discards all suprathreshold amplitude.”
- **사용 불가:** “All queries are binary,” 또는 “The entire model is strictly causal.”

현재 논문 초안의 **“sub-threshold readout”도 수정하는 것이 맞습니다.** 읽는 값은 threshold 이상인 값도 포함하는 **pre-reset membrane readout**입니다. 또한 기존의 “matches … in accuracy”는 동등성을 입증한 표현이므로, 결과가 단지 기준 미달이라면 “no clear difference under the predefined criterion”으로 제한해야 합니다. [논문 초안 해당 문장](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md:209).

---

**질문 5 — Neocortex와 positional encoding의 역할이 겹치는가**

**(1) 판정: 2 × 2 구성은 타당하나, 요인 이름과 판정·주장 범위 수정 필요**

현재 근거로 **“Neocortex는 위치 정보를 포함하며, explicit positional encoding과 일부 기능이 겹칠 가능성이 있다”**는 말은 할 수 있습니다. **“기능적 중복을 입증했다” 또는 “positional encoding을 대체한다”는 말은 아직 할 수 없습니다.**

**(2) 고쳐야 할 점**

- **P1 — 첫 요인을 “동역학 있음/없음”으로 부르지 마십시오.**

  제안한 대조는 embedding neuron과 Neocortex 층들을 우회합니다. 따라서 기억뿐 아니라 깊이, 비선형 변환, 학습 가능한 경로가 함께 바뀝니다.

  **[코드 확인]** 해당 대조는 모듈을 생성한 뒤 실행하지 않습니다. 따라서 등록 parameter 수와 실제 사용·학습되는 parameter 수도 구분해야 합니다.  
  근거: [model.py:1103](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/model.py:1103), [model.py:1411](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/model.py:1411).

  요인은 **“전체 Neocortex 경로 / embedding 입력 전류를 BatchNorm만 거쳐 query로 사용하는 경로”**로 명명하십시오. 순수한 temporal memory와 positional bias의 관계를 주장하려면, 층을 유지하고 token 간 기억만 제거한 대조에도 bias를 켜는 비교가 필요합니다.

- **P1 — Positive interaction 하나만으로 중복을 판정하지 마십시오.**

  Neocortex가 있을 때 bias가 더 해롭기만 해도 제안한 interaction은 양수가 됩니다. 이것은 중복이 아니라 interference일 수 있습니다.

  최소한 **Neocortex 층을 뺀 model에서 bias가 실제로 도움이 되는지**, Neocortex와 bias 각각의 단독 효과가 있는지를 함께 확인해야 합니다.

- **P1 — 위치 의존 성분과 상수 bias 성분을 구분하십시오.**

  **[코드 확인]** Attention은 다음 구조이며 softmax가 없습니다.

  \[
  a_{ij}=\mathrm{scale}\,q_i^\top k_j+b_{j-i},
  \qquad
  z_i=\sum_j a_{ij}v_j.
  \]

  Query는 Neocortex token \(i\), key/value는 hippocampus token \(j\)입니다. Bias는 head별 상대 거리 \(j-i\)에 따라 더해집니다.  
  근거: [layers.py:207](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/layers.py:207), [layers.py:247](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/layers.py:247).

  **[논리·추론]** 모든 거리에 같은 상수 \(c\)를 더해도 \(c\sum_jv_j\)가 추가됩니다. 이는 query와 무관한 내용 집계 경로이며, 위치를 구별하지 않습니다.

  따라서 학습된 bias의 위치 의존 변화를 보고하고, 상수 성분만 남기기·위치 변화 성분만 남기기 평가를 보조 분석으로 권합니다. 이것도 test-time intervention이므로 순수한 인과 분해는 아닙니다. **위치 특이적 중복을 강하게 주장하려면 위치와 무관한 학습 bias 대조가 추가로 필요합니다.**

- **P1 — “나쁘지 않음”과 non-inferiority를 구별하십시오.**

  Neocortex만 있는 model과 bias만 있는 model 사이에 뚜렷한 차이가 없다는 사실은 non-inferiority 증거가 아닙니다. “대체” 판정에는 허용 열등폭과 uncertainty 기준을 별도로 정해야 합니다. 3 seed에서는 강한 결론이 어려울 수 있습니다.

- **P2 — Spikformer(DE)는 다른 질문의 대조입니다.**

  현재의 Neocortex 층을 뺀 model은 query 인터페이스를 유지하므로 주 factorial comparison에 더 적합합니다.

  반면 “Neocortex 없는 spiking Transformer의 positional encoding을 대신한다”는 architecture 수준의 주장을 하려면, **같은 최신 recipe의 bias를 켠 Spikformer(DE)**도 필요합니다. 구 설정의 저장 결과는 이를 대신하지 못합니다.

- **P2 — 기록 날짜를 정정하십시오.**

  Bias 제거에 따른 MIT-BIH −0.67 %p의 직접 결과는 제가 확인한 로그에서는 **2026-11-19 22:12** 항목입니다. 11월 28일 기록을 인용하려면 후속 재인용인지 구분해야 합니다.  
  근거: [기존 positional bias 결과](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/docs/MODI_PROJECT_LOG.md:9908).

- **P3 — 작은 효과를 보편적인 무용성으로 확대하지 마십시오.**

  특히 ETT의 flattened head는 token 위치마다 다른 weight를 가질 수 있습니다. Bias와 Neocortex의 이득이 작더라도 “위치 정보가 필요 없다”는 결론은 나오지 않습니다. [forecast_wrap.py:13](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/forecast_wrap.py:13).

**(3) 기대효과와 현재 근거**

현재 증거는 세 수준으로 나누는 것이 정확합니다.

| 주장 수준 | 현재 판단 |
|---|---|
| Neocortex 출력에서 token 위치를 선형적으로 읽을 수 있다 | 지지됨 |
| Neocortex와 relative position bias의 task benefit이 일부 중복된다 | 가설 단계 |
| Neocortex가 positional encoding을 대체한다 | 미입증 |

**[기록 확인]** 위치 해독 정확도는 MIT-BIH에서 기준 0.727, 기억을 끈 출력 0.323, 현재 token 0.283입니다. ETT는 각각 0.119, 0.044, 0.044입니다.

다만 해당 평가는 엄밀히 말해 **BatchNorm 전 Neocortex 출력, 즉 query의 원천**에서 수행됩니다. 또한 현재 token만으로도 위치가 읽히므로, aligned waveform·padding·내용 분포와 위치의 상관도 포함됩니다.  
근거: [cvp_eval.py:21](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/cvp_eval.py:21), [위치 해독 결과](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/docs/MODI_PROJECT_LOG.md:23374).

**12% 해석도 제한해야 합니다.** 위치 변화 profile이 기억 끄기 하락의 12%를 회복했다는 것은 특정 사후 intervention의 recovery ratio입니다. 이것이 “전체 Neocortex 역할 중 위치의 몫은 12%”라는 뜻은 아닙니다. 평균 수준과 위치 변화 부분의 효과 역시 nonlinear network에서 정확히 가산적인 기여분이라고 볼 수 없습니다.  
근거: [사후 profile 분해 기록](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/docs/MODI_PROJECT_LOG.md:23395).

따라서 지난 답의 “위치 신호의 몫은 작다”는 문장은 다음처럼 고치는 것이 맞습니다.

> “이 사후 복원 방식에서 위치별 평균의 변화 성분이 회복한 성능은 제한적이었다. 이는 Neocortex와 positional encoding의 기능적 중복 여부를 직접 판정하지 않는다.”

**사전 예상:** MIT-BIH에서 일부 diminishing returns가 나타난다는 예상은 가능하지만 약한 가설입니다. Neocortex의 경과 위치·과거 내용 표현과 relative bias의 query–key 거리 prior는 서로 다른 기능이므로, 오히려 보완적으로 작동할 가능성도 열어 두어야 합니다.

**(4) 결과 분석 방법과 결과별 해석**

주 분석은 제안한 interaction을 유지하되, 각 단독 효과를 함께 봅니다.

- MIT-BIH: 각 경로에서 bias를 켰을 때의 macro-F1 증가를 계산합니다.
- ETT: 각 경로에서 bias의 이득을  
  \[
  100\log\!\left(\frac{\mathrm{MSE}_{\text{bias 끔}}}
                           {\mathrm{MSE}_{\text{bias 켬}}}\right)
  \]
  으로 정의하면 양수가 개선입니다.
- Interaction은 **Neocortex 층을 뺀 경로의 bias 이득 − 전체 Neocortex 경로의 bias 이득**으로 계산합니다.

ETT의 log interaction은 기존 paired relative-MSE 규칙과 다른 통계량입니다. 별도로 사전 등록하고, 기존 pairwise 판정·채택 결과도 그대로 보고해야 합니다.

제안한 ±0.5 %p·seed 방향 수와 log 기준은 **실용적 판정 규칙**으로 사용할 수 있습니다. 통계적 유의성 검정이나 non-inferiority 검정을 대신하지는 않습니다. ETT도 12개의 독립 dataset이 아니라 네 dataset 각각의 세 seed이므로 dataset별 interaction을 반드시 제시하십시오.

| 결과 조합 | 가능한 해석 | 피해야 할 주장 |
|---|---|---|
| 두 요소가 단독으로 유익하고, 함께 사용할 때 추가 이득이 줄어듦 | Task benefit의 부분 중복과 일치 | 동일한 위치 정보를 계산한다고 단정 |
| Bias가 Neocortex 없는 경로를 돕고, Neocortex가 있으면 거의 추가 이득이 없음 | 해당 recipe에서 diminishing returns | 곧바로 완전 대체 선언 |
| Positive interaction이지만 bias가 한쪽 또는 양쪽에서 해로움 | Interference 또는 최적화 문제 가능 | 중복 입증 |
| 두 요소가 단독으로 유익하고 결합 이득도 유지됨 | 보완적·추가적인 기능과 일치 | 표현 수준의 겹침이 전혀 없다고 단정 |
| 결합할 때 이득이 더 커짐 | Synergy와 일치 | Positional encoding을 대체 |
| 두 요소 모두 효과가 작음 | 이 설정에서 task benefit을 식별하지 못함 | 둘이 같거나 둘 다 불필요 |
| Neocortex만 있는 model이 bias만 있는 model보다 사전 정의한 non-inferiority 기준을 충족 | 시험한 조건에서 실용적 대안 | 기전적 동등성·보편적 대체 |
| Bias를 켠 뒤에도 Neocortex 이득이 남음 | 시험한 bias가 Neocortex 효과 전부를 설명하지 못함 | 남은 이득이 모두 temporal memory 때문이라고 단정 |

새 학습 30 run은 **전체 Neocortex 경로와 relative bias 사이의 task-level interaction**을 조사하는 규모로 적절합니다. Pure memory, 위치 특이적 효과, architecture 수준의 대체까지 한꺼번에 입증하는 설계는 아닙니다.

**(5) 논문 문장**

- **지금 사용 가능:** “Token position is linearly decodable from the Neocortex representation, particularly on MIT-BIH.”
- **지금 가설로 사용 가능:** “This motivates testing whether the Neocortex and explicit relative position bias provide partially overlapping task benefits.”
- **조건부 사용 가능:** “Relative position bias provided a smaller benefit when the Neocortex pathway was present, consistent with partial functional redundancy under the evaluated recipe.”
- **사용 불가:** “Neocortex is positional encoding.”
- **사용 불가:** “Only 12% of the Neocortex contribution is positional.”
- **사용 불가:** “Neocortex replaces positional encoding” — 현재 자료만으로는, 또는 단순히 뚜렷한 차이가 없다는 결과만으로는 쓸 수 없습니다.