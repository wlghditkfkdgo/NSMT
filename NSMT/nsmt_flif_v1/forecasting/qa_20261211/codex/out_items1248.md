감사 기준은 `exp/nsmt-flif-neo`, commit `2c151cfa2`입니다. 검토 중 작업 트리에 추가 변경이 발생해, 코드 판정은 해당 commit으로 고정했습니다. 파일 수정·기록 추가·학습·추가 model 평가는 하지 않았으며, 저장된 결과의 수치만 재계산했습니다.

핵심적으로 **질문 1의 연결 설명은 맞지만, 질문 2의 τ 제한, 질문 4의 readout 대조 해석, 질문 8의 tuning과 인과적 해석은 수정해야 합니다.**

## 질문 1 — embedding neuron의 membrane도 shortcut에 연결되는가?

### (A) 틀린 곳 / 과장된 곳

큰 오류는 없습니다. 다만 **“embedding membrane이 연결되지 않는다”는 “직접 더해지지 않는다”로 한정**해야 합니다. embedding neuron의 state는 출력 spike를 바꾸고, 그 spike가 다음 층의 전류를 만들기 때문에 간접적으로 영향을 줍니다.

또한 “membrane shortcut”이라는 이름과 실제 코드의 neuron 내부 membrane을 구분해야 합니다. 여기서 shortcut을 따라 전달되는 `u`는 **층 방향으로 누적되는 연속값 입력 전류**입니다. neuron 내부의 branch state나 soma state를 꺼내서 더하는 코드가 아닙니다. [model.py:501](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/model.py:501)

### (B) 맞는 곳

초안의 계산 순서는 정확합니다. token 위치를 \(t\)로 쓰면 다음과 같습니다.

\[
\begin{aligned}
I^{emb}_t &= BN_{emb}(W_{emb}p_t),\\
s^{emb}_t &= PopulationLIF_{emb}(I^{emb}_{1:t}),\\
I^0_t &= I^{emb}_t+BN_0(W_0s^{emb}_t),\\
s^0_t &= PopulationLIF_0(I^0_{1:t}),\\
I^1_t &= I^0_t+BN_1(W_1s^0_t),\\
q_t &= q\_bn(v^{1,pre}_t).
\end{aligned}
\]

근거는 다음과 같습니다.

- `Embedding.forward(return_pre=True)`는 **neuron 실행 전 BN 출력**을 `pre`로 반환합니다. [model.py:197](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/model.py:197)
- `TemporalBlock.forward`는 그 값에서 시작하여 `u ← u + BN(W spike)`를 반복합니다. [model.py:586](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/model.py:586)
- 마지막 층은 `analog='pre'`로 soma의 reset 전 membrane을 반환하고, attention에서는 `q_bn`만 적용합니다. [layers.py:536](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/layers.py:536), [layers.py:258](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/layers.py:258)

### (C) 독립 판정과 제안

“embedding neuron의 membrane”은 다음 세 가지를 뜻할 수 있습니다.

| 의미 | shortcut에 직접 더해지는가? |
|---|---|
| 네 branch의 내부 state | 아니오 |
| soma의 reset 전 membrane | 아니오 |
| soma의 reset 후 membrane | 아니오 |

세 값 모두 embedding spike를 통해 **간접적으로** 영향을 줍니다. Mem.0도 같습니다. 마지막 Mem.1의 reset 전 soma membrane만 별도로 읽어 query에 제공합니다.

Spike-driven Transformer와의 비교도 **“spike neuron 앞의 연속값 stream에 residual을 더한다”는 구조적 공통점**으로 쓰면 맞습니다. 공식 구현도 neuron에 넣기 전 값을 `identity`로 보관하고 BN 출력을 더하며, 내부 neuron state를 추출하지 않습니다. [공식 `ms_conv.py`](https://github.com/BICLab/Spike-Driven-Transformer/blob/main/module/ms_conv.py)

---

## 질문 2 — token 11개에 긴 τ가 필요한가?

### (A) 틀린 곳 / 과장된 곳

**1. “코드가 τ > 1을 요구하므로 `{0.5,1,2,4}`는 그대로 못 쓴다”는 틀렸습니다.**

제약을 구분해야 합니다.

| 대상 | 코드의 제약 |
|---|---|
| 고정 branch τ | **τ > 0** |
| learnable branch τ의 초기값 | **τ > 1** |
| soma τ | **τ_s > 1** |

고정 branch의 `{0.5,1,2,4}`는 생성자 검사를 통과합니다. 문제는 실행 가능 여부가 아니라 **원하는 안정적인 저역통과 기억을 구현하는가**입니다. [neurons.py:241](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/neurons.py:241), [neurons.py:262](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/neurons.py:262), [neurons.py:100](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/neurons.py:100)

**2. τ = 1에서 기억이 없는 것은 해당 branch입니다.**

그 branch는 현재 입력을 그대로 전달하지만, soma와 다른 branch, 다른 층의 temporal state는 남습니다. 따라서 전체 Population LIF가 memoryless가 되는 것은 아닙니다.

**3. “느린 branch가 시계 역할을 한다”는 가능한 해석이지 확인된 결론은 아닙니다.**

충전식은 **일정한 입력을 가한 branch의 step response**입니다. 실제 입력 전류는 token마다 변하고, soma에는 learned mixing과 reset도 있습니다. 덜 충전된다는 사실만으로 위치 신호의 실제 사용을 입증할 수 없습니다. MIT-BIH의 위치별 probe는 오히려 위치만으로 설명되지 않는 sample별 정보도 있음을 보여 줍니다.

**4. “두 과제 모두 차이가 없을 것”이라는 예상은 현재 결과로 뒷받침되지 않습니다.**

memoryless 재학습 대조의 차이가 작다는 사실은 특정한 짧은 τ 집합의 결과를 예측하지 못합니다. “차이 없음”을 주장하려면 equivalence margin과 불확실성 평가가 필요합니다.

### (B) 맞는 곳

단위 step의 Euler branch는 다음과 같습니다.

\[
u_{t+1}=\left(1-\frac1\tau\right)u_t+\frac1\tau I_t.
\]

따라서:

- **τ = 0.5:** 이전 state의 계수가 −1입니다. 초기 오차가 감쇠하지 않고 부호만 뒤집히는 안정성 경계이며, 일정 입력에서는 진동할 수 있습니다.
- **τ = 1:** 이전 state의 계수가 0이므로 branch는 현재 입력만 남깁니다.

연속시간 τ를 의도했다면 다음 변환은 정확합니다.

\[
a=e^{-1/\tau_c},\qquad
u_{t+1}=a u_t+(1-a)I_t,\qquad
\tau_E=\frac1{1-e^{-1/\tau_c}}.
\]

| 연속시간 \(\tau_c\) | 같은 감쇠를 구현하는 Euler \(\tau_E\) | 이전 state 유지율 |
|---:|---:|---:|
| 0.5 | 1.156518 | 0.135335 |
| 1 | 1.581977 | 0.367879 |
| 2 | 2.541494 | 0.606531 |
| 4 | 4.520812 | 0.778801 |

상수 입력에서 11번 갱신한 충전 비율도 맞습니다. τ가 8/16/32일 때 각각 **76.98% / 50.83% / 29.48%**입니다. 이는 수식 재계산이며 측정 결과가 아닙니다.

저장된 MIT-BIH 성능 차이도 확인했습니다.

| 비교 | 기준 model의 macro-F1 이득 | 저장소의 사전 판정 |
|---|---:|---|
| 기억 없는 대조 대비 | +0.35 %p, 3/3 seed 양수 | 뚜렷한 차이 없음 |
| Neocortex 층만 뺀 model 대비 | +0.67 %p, 3/3 seed 양수 | 개선 기준 통과 |

여기서 “개선 기준 통과”는 **평균 차이와 seed 방향에 관한 저장소의 규칙**이며, 통계적 유의성 검정을 뜻하지 않습니다. [결과와 판정 기준: 56행 이후](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/results/flif-v1-nqu-summary.md:56)

### (C) 독립 판정과 제안

**긴 τ가 필요하다는 것은 아직 입증되지 않았습니다. 그렇다고 token 11개보다 τ가 크다는 이유만으로 불필요한 것도 아닙니다.** window 안에서 포화하지 않는 느린 trace도 입력의 가중 누적을 제공합니다.

사용자의 제안을 해석하는 방법은 다음처럼 구분하는 것이 좋습니다.

| 해석 | 장점과 한계 |
|---|---|
| 연속시간 `{0.5,1,2,4}`를 위 Euler 값으로 변환 | 요청한 짧은 시간 상수를 가장 명확하게 구현 |
| Euler `{1.5,2,3,5}` | 안정적인 짧은 기억 후보지만, 위 집합과 동등하지 않음 |
| 기존 τ를 절반으로 줄인 `{2,4,8,16}` | 현재 설계의 timescale 축소를 직접 시험 |
| exact-exponential branch update 추가 | 의미는 명확하나, 현재 조건에서는 위 Euler 변환과 같은 recurrence |

`{1.5,2,3,5}`는 `{0.5,1,2,4}`에 1을 더한 값입니다. **τ 자체를 같은 비율로 축소한 집합은 아니며**, τ−1의 비율을 유지하는 별도 parameterization입니다.

첫 실험은 **Euler 변환 집합 한 가지**만 비교하는 것을 권합니다. branch 수, soma τ, 초기 state, readout, 학습 설정을 고정하고 처음부터 다시 학습해야 합니다. 학습된 model의 τ만 test 때 바꾸면 adaptation 없이 가한 개입의 효과를 측정하게 됩니다.

- MIT-BIH 3 seed + 입력 96의 ETT 4 dataset × H720 × 3 seed = **새 학습 15 run**.
- 기존 기준 run은 설정과 재현성이 일치할 때 재사용합니다. 양쪽을 모두 새로 학습하면 **30 run**입니다.
- 성능과 함께 동일한 frozen-backbone recall probe를 비교합니다.
- 이 규모는 후보 선별에는 적절하지만, 작은 차이가 없다는 equivalence 결론에는 부족할 수 있습니다.

---

## 질문 4 — 두 문장의 핵심 근거와 필요한 대조

### (A) 틀린 곳 / 과장된 곳

**1. “학습 없는 선형 probe”는 정확하지 않습니다.**

backbone을 추가 학습하지 않는 것이고, **ridge probe 자체는 training split에서 fitting합니다.** 학습 안 한 model의 주 결과도 training data로 BatchNorm running statistics를 다시 추정한 것입니다. [probe fitting: probe_mb.py:223](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/probe_mb.py:223), [BatchNorm calibration: 302행](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/probe_mb.py:302)

**2. 기존 `spk / mem / memd`는 “spike / reset 후 membrane / reset 전 membrane” 비교가 아닙니다.**

| 기존 설정 | Neocortex 출력 | attention query가 되는 과정 |
|---|---|---|
| `spike` | 마지막 층 spike | Linear → BN → query LIF |
| `mem` | **reset 전 soma membrane** | Linear → BN → query LIF |
| `memd` | **reset 전 soma membrane** | BN만 적용 |

따라서 **reset 전 대 reset 후의 성능 대조는 해당 실험에 없습니다.** 기존 비교에서는 readout뿐 아니라 query projection과 query neuron도 달라집니다. [model.py:1026](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/model.py:1026)

**3. Neocortex 층만 뺀 model과의 차이는 temporal state만의 효과가 아닙니다.**

이 대조는 embedding neuron과 Neocortex의 Linear/BN/neuron 층을 함께 우회합니다. 따라서 **추가 변환, 깊이, temporal dynamics를 합친 효과**입니다. state 전달만 분리하려면 기억 없는 재학습 대조가 더 직접적입니다. [model.py:1101](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/model.py:1101)

**4. test 때 기억 끄기의 −41.34 %p는 과거 내용의 순수한 성능 기여도가 아닙니다.**

학습된 model이 정상 state 분포에 의존한다는 강한 증거입니다. 그러나 과거 내용뿐 아니라 위치 신호와 activation 분포도 바뀝니다. 재학습한 기억 없는 대조와의 +0.35 %p와는 다른 질문입니다.

**5. 빠진 중요한 기존 실험은 MIT-BIH의 amnesic intervention입니다.**

과거를 읽는 방향과 **제거 분산을 맞춘 무작위 방향**을 비교한 결과가 이미 있습니다. 단순 memory-off보다 “읽히는 과거 정보가 decision에 쓰이는가”에 더 가깝습니다. 다만 그 차이를 과거 내용만의 순수한 causal effect로 해석할 수는 없습니다.

**6. Spikformer(DE) probe는 유용하지만 첫 문장의 필수 대조는 아닙니다.**

현재 probe 위치는 Neocortex 출력, 즉 attention에 들어가기 전입니다. Spikformer(DE)의 attention 이후 표현과 비교하면 temporal receptive field가 달라집니다. 이 비교는 “다른 architecture도 recall을 보이는가”에는 유용하지만, 현재 Neocortex의 recall이 state 전달에서 오는지를 가장 직접적으로 가리는 대조는 **같은 초기 weight의 state-on/off**입니다.

### (B) 맞는 곳 — 결과 파일 대조

주요 recall 수치는 초안과 일치합니다.

| dataset·lag | 현재 token만 | 기준 model | 학습 안 한 model | 학습 안 한 model에서 기억 끔 | 학습 후 증가 |
|---|---:|---:|---:|---:|---:|
| MIT-BIH, 2 token 전 | 0.3949 | 0.7969 | 0.7171 | 0.3953 | +0.0798 |
| MIT-BIH, 3 token 전 | 0.2336 | 0.7765 | 0.6996 | 0.2333 | +0.0769 |
| MIT-BIH, 4 token 전 | 0.1502 | 0.7714 | 0.6827 | 0.1498 | +0.0887 |
| ETT, 2 token 전 | 0.3514 | 0.5493 | 0.4801 | 0.3515 | +0.0693 |
| ETT, 3 token 전 | 0.1644 | 0.4970 | 0.4463 | 0.1645 | +0.0507 |
| ETT, 4 token 전 | 0.1122 | 0.4288 | 0.3883 | 0.1125 | +0.0405 |

MIT-BIH는 위치별 probe의 3 seed 평균, ETT는 ETTh1/ETTm1 × H96/H720 × 3 seed의 12조건 평균입니다. ETT의 4-token 증가량은 양수지만 저장소의 **0.05 기준에는 미달**합니다. [MIT-BIH 결과: 13행 이후](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-probec-p.md:13), [ETT 결과: 11행 이후](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/results/flif-v1-ett-probeinit.md:11)

“초과 회상 중 학습 전에 존재하는 비율”은 다음처럼 명시해야 합니다.

\[
\frac{R^2_{\text{untrained}}-R^2_{\text{current token}}}
     {R^2_{\text{trained}}-R^2_{\text{current token}}}.
\]

MIT-BIH 원본 JSONL로 계산하면:

| lag | seed 42 | seed 7 | seed 2026 | seed별 비율의 평균 |
|---|---:|---:|---:|---:|
| 2 | 80.40% | 80.28% | 79.75% | **80.14%** |
| 3 | 86.27% | 86.00% | 85.26% | **85.84%** |
| 4 | 86.51% | 85.74% | 84.93% | **85.73%** |

따라서 “약 80%”보다는 **“2–4 token 전에서 약 80–86%”**가 정확합니다. 원본 근거: [probe 결과 JSONL: 1행부터](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-probec/p-shard0of1.jsonl:1).

ETT에서 기록된 약 65/85/87%는 **평균 초과 회상끼리 나눈 비율**입니다. 각 run의 비율을 먼저 계산해 평균하면 약 **65.60/85.68/81.43%**입니다. 집계 방법을 섞으면 안 됩니다. [계산에 사용한 결과 JSON](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/results/flif-v1-ett-probeinit.json)

또한 “10 token까지 읽힌다”는 맞지만, 시험한 lag 목록은 2/3/4/5/6/8/10입니다. **모든 정수 lag를 연속 검사한 것은 아니며**, 먼 lag에서는 평가하는 token 위치 조합도 달라집니다.

현재 증거의 상태는 다음과 같습니다.

| 실험 | 상태와 결과 | 뒷받침하는 범위 |
|---|---|---|
| 학습 전/후 recall + 학습 전 state-off | 있음. 위 표 | 초기 architecture의 temporal recall, 학습 후 증가 |
| MIT-BIH 위치별 probe | 있음 | 위치만 읽는 설명으로 recall 전체를 설명할 수 없음 |
| 순서를 섞은 Neocortex로 재학습 | 있음. MIT-BIH에서 기준 model +0.67 %p, 3/3 | 해당 설정에서 chronological order의 이득 |
| 기억 없는 대조로 재학습 | 있음. MIT-BIH +0.35 %p, 뚜렷하지 않음 | temporal state의 추가 성능 이득은 약함 |
| Neocortex 층만 뺀 model | 있음. MIT-BIH +0.67 %p, 3/3 | 현재 query interface에서 Neocortex 처리의 합산 효과 |
| Spikformer(DE) | 있음. MIT-BIH +0.51 %p, 3/3 | 전체 구조 비교 |
| 기존 readout 비교 | 있음. 기준 model은 기존 spike 경로보다 +0.33 %p, `mem` 경로보다 +0.37 %p; 모두 뚜렷하지 않음 | 기존 query pipeline 간 비교 |
| 같은 interface의 pre-reset/post-reset/spike-source 비교 | **없음** | readout source 자체의 효과는 미분리 |
| test 때 기억 끄기 | 있음. MIT-BIH −41.34 %p | 학습된 model의 state 의존성 |
| 과거 정보 방향 제거 | 있음. MIT-BIH에서 분산을 맞춘 무작위보다 추가 하락 +1.72 %p | 과거 recall과 decision을 잇는 제한적 증거 |
| 단일 LIF·reset 없는 integrator·branch 수별 학습 전 probe | 제시된 결과에는 없음 | architectural bias의 구성 성분은 미분리 |

성능 근거: [순서·기억 대조](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-cls-ctl/summary.md:9), [Neocortex 층 제거 대조](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/results/flif-v1-nqu-summary.md:58), [readout 비교](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-rd/summary.md:49).

Amnesic intervention의 +1.72 %p는 seed별 **+3.79/+0.06/+1.32**입니다. 방향 수를 늘린 비교에서는 판정이 유지되지 않았고, 설계 전에 본 seed가 가장 큰 차이를 냈습니다. 따라서 강한 일반화는 어렵습니다. [결과: 7행 이후](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-probec-b.md:7), [사전 확인과 한계 기록: 22851행](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/docs/MODI_PROJECT_LOG.md:22851)

### (C) 독립 판정과 제안

**첫 문장: architectural temporal inductive bias**

가장 중요한 실험의 우선순위는 다음과 같습니다.

1. **학습 전/후 × token 사이 state 유지/차단의 factorial recall probe.** 같은 representation 위치, 같은 probe fitting 절차, 같은 data를 사용합니다. 핵심 증거는 이미 있습니다.
2. **위치별·현재 token 대조를 포함한 recall 측정.** MIT-BIH에서는 이미 있으며, ETT에도 같은 위치 통제 분석을 적용하면 좋습니다.
3. **단일 LIF 또는 단순 leaky integrator와 population 구조의 학습 전 비교.** temporal bias의 존재를 넘어 “왜 이 population 구조인가”를 설명할 때 필요합니다.

Spikformer(DE) probe는 architecture 간 비교를 위한 후속 실험입니다. 첫 문장 자체를 위해 위 세 가지보다 우선할 필요는 없습니다.

**현재 근거로 첫 문장의 취지는 쓸 수 있습니다.** 다만 probe fitting과 BatchNorm calibration을 명시하고, 학습 효과가 모든 lag에서 같은 강도로 확인된 것처럼 쓰지 않는 편이 정확합니다.

> With fitted linear probes and BatchNorm statistics calibrated on training data, untrained Neocortex states already exhibit substantial excess recall over a current-token baseline, consistent with a temporal inductive bias of the initialized architecture. Task training further increases recall, with the strength of the increase varying across datasets and lags.

이것은 population LIF만의 독창적 성질이나 downstream 성능 이득을 주장하는 문장은 아닙니다.

최소 추가 작업은 **학습 0 run**, 기존 결과의 seed별 비율 보고입니다. “weight 변화 자체가 recall을 늘렸다”까지 분리하려면 학습된 model에도 초기 model과 같은 BatchNorm calibration을 적용하는 sensitivity check가 유용합니다. MIT-BIH 3개와 ETT 12개 checkpoint에서 state-on/off를 측정하면 **30 evaluation 조건**, backbone 재학습은 없습니다.

---

**둘째 문장: token-aligned state를 pre-reset query로 제공**

이 문장은 기본적으로 **설계 서술**입니다. 해당 코드가 직접 근거이므로, 성능 우월성이 없어도 현재 문장을 사용할 수 있습니다. 더 정확한 표현은 다음과 같습니다.

> We update Neocortex neurons once per input token, carry their state across tokens within each window, and use the final neocortical layer’s pre-reset soma membrane potential, after BatchNorm, as the hippocampal attention query.

설계 선택의 실험적 정당화까지 요구한다면 우선순위는 다음과 같습니다.

1. **같은 query interface에서 pre-reset membrane / post-reset membrane / spike-source를 비교하는 재학습 실험.** 현재 가장 명확하게 빠진 대조입니다.
2. **chronological order / shuffled order / memoryless 재학습 비교.** 순서 정렬과 state 전달의 효과를 분리합니다. MIT-BIH 결과는 이미 있으나, ETT 최종 설정에서는 평균 성능 이득이 확인되지 않았습니다.
3. **과거 정보 방향 제거 대 분산을 맞춘 무작위 제거.** 학습된 decision이 probe로 읽히는 내용에 의존하는지 확인합니다. 현재 MIT-BIH 근거는 제한적입니다.

최소 새 학습 설계는 MIT-BIH **3 readout source × 3 seed = 9 run**입니다. 기존 기준 model을 재사용할 수 있으면 **새 학습은 6 run**입니다.

- 모두 `q_bn`만 사용하는 interface로 고정합니다.
- neuron dynamics와 reset은 그대로 두고 **외부로 읽는 tensor만** 바꿉니다.
- 주 비교는 pre-reset 대 post-reset, 다음 비교는 pre-reset 대 spike-source로 사전 지정합니다.
- 기존 규칙을 사용한다면 평균 macro-F1 차이 ≥0.5 %p와 2/3 seed 이상 같은 방향을 성능 개선 기준으로 삼을 수 있습니다. 통계적 유의성과는 구분합니다.
- `q_bn(spike)`는 일반적으로 binary가 아닙니다. 이 조건은 **spike-source query**이며, “binary query”라고 부르면 안 됩니다.

문장을 설계 서술로만 쓴다면 이 새 학습은 필수는 아닙니다. **pre-reset readout의 우월성을 주장할 때 필요합니다.**

---

## 질문 8 — 입력 길이가 길수록 Neocortex가 더 기여함을 어떻게 검증할까?

### (A) 틀린 곳 / 과장된 곳

**1. 첫 epoch 선택만으로 checkpoint selection 실패를 확정할 수 없습니다.**

입력 336에서 기준 model의 12 run 중 10개가 `best_epoch=0`인 것은 맞습니다. 다만 epoch 번호가 0부터 시작하고 epoch 안에서도 validation을 하므로, 이는 **학습 전 checkpoint가 아니라 첫 epoch 중 선택된 checkpoint**입니다. [결과: 51행](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/results/flif-v1-nqu-summary.md:51), [선택 코드: train_forecast.py:261](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/train_forecast.py:261)

model·seed를 합친 validation 최저값과 test MSE의 상관은, **한 run 내부에서 validation이 checkpoint를 잘 선택하는지**를 직접 검정하지 않습니다. 상관이 유의하지 않다는 것도 선택 능력이 없다는 증거는 아닙니다.

기록의 “validation이 checkpoint를 가려내지 못한다”는 표현 역시 과합니다. **“이른 선택과 model 차이가 겹쳐 있어, 동일 학습량에서의 비교가 추가로 필요하다”**가 타당합니다. [상관 및 선택 시점 분석](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/qa_20261211/sel_time_vs_test.txt:1)

**2. “길이마다 같은 규칙으로 설정을 바꾸면 문제없다”에는 중요한 단서가 필요합니다.**

같은 길이 안의 ablation은 성립합니다. 그러나 길이별 설정이 \(h(L)\)이면 측정하는 것은

\[
\Delta(L,h(L))
\]

입니다. 길이에 따른 차이가 **길이 때문인지, 길이에 따라 달라진 설정과 architecture의 interaction 때문인지** 분리되지 않습니다.

또한 각 arm을 별도로 tuning하면 공정한 **equal-budget model selection 비교**는 되지만, 최종 model끼리 학습 설정까지 다른 만큼 엄격한 one-variable ablation은 아닙니다.

**3. 고정 학습량은 checkpoint 선택을 없애지만 모든 문제를 해결하지는 않습니다.**

측정 대상이 “공통 학습 예산에서의 성능”으로 바뀝니다. 마지막 checkpoint가 최선이거나 과적합 영향을 받지 않는다는 보장은 없습니다. 현재 scheduler도 validation에 반응하므로, **실제 learning-rate trajectory까지 같게 하려면 schedule을 별도로 고정**해야 합니다. [train_forecast.py:276](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/train_forecast.py:276)

**4. 오래된 입력 masking에는 normalization 통제가 필요합니다.**

현재 forecasting wrapper는 전체 입력 window의 평균·분산을 사용합니다. 전체 window로 normalize한 뒤 오래된 부분을 가리면, 오래된 정보가 통계에 남습니다. 반대로 먼저 가리고 normalize하면 최근 구간의 값까지 달라집니다. [forecast_wrap.py:148](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/forecast_wrap.py:148)

정보만 비교하려면 양쪽 모두 **공통 최근 구간에서 계산한 normalization 통계**를 쓰는 등의 통제가 필요합니다. test 때만 masking한 결과에는 distribution shift가 섞이므로, 필요하면 masking 조건도 재학습해야 합니다.

**5. positive slope만으로 “길수록 더 기여한다”를 입증할 수 없습니다.**

96→336에서 커졌다가 720에서 사라져도 전체 회귀 기울기가 양수일 수 있습니다. 주장에 맞게 **인접 길이의 interaction contrast**도 확인해야 합니다.

**6. mean head와 합성 과제의 의미도 한정해야 합니다.**

mean head는 token별 위치 가중치를 제거하지만 모든 token의 정보는 여전히 받습니다. Neocortex memory가 반드시 필요한 구조가 되는 것은 아닙니다. 합성 delayed recall도 attention이나 head가 목표 과거 token을 직접 읽을 수 있으면 recurrent memory만의 시험이 아닙니다.

### (B) 맞는 곳

핵심을 **interaction**으로 정의한 것은 맞습니다.

\[
\Delta(L)=
\operatorname{loss}_{\text{대조}}(L)
-\operatorname{loss}_{\text{기준}}(L).
\]

같은 길이 안에서 두 arm의 조건을 맞추고, 그 차이가 길이에 따라 어떻게 바뀌는지 비교해야 합니다.

flat head의 크기가 길이에 따라 커지는 것도 확인됩니다. 다만 이것은 architecture가 길이에 반응하는 전체 효과를 측정할 때는 설계의 일부이며, **과거 정보량만의 효과**를 주장할 때는 분리해야 할 요소입니다. [forecast_wrap.py:66](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/forecast_wrap.py:66)

현재 결과는 일반적인 증가 주장을 지지하지 않습니다.

- 입력 720의 **+0.089%**는 최종 recipe의 **ETTh1/ETTm1, H720, 6쌍**에 대한 평균 상대 MSE 변화입니다. 기준 model에 유리한 값이 아니며, 4 dataset 전체 결과도 아닙니다.
- 이때 평균 MSE 자체는 기준 model 0.48600, Spikformer(DE) 0.48795입니다. **pair별 상대 변화의 평균과 평균 MSE의 차이는 서로 다른 집계**이므로 부호가 다를 수 있습니다. [최종 recipe 결과: 52행 이후](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/results/flif-v1-ett-hd01-summary.md:52)
- query interface를 유지한 Neocortex 층 제거 대조에서는 96→336의 효과 증가가 저장소 판정상 확인되지 않았습니다. [길이 변화 결과: 22행 이후](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/results/flif-v1-nqu-summary.md:22)

### (C) 독립 판정과 제안 — 권장 최소 설계

첫 검증은 **길이별 tuning 없이, query interface를 유지한 2-arm factorial 실험**으로 하는 것이 가장 해석하기 쉽습니다.

| 항목 | 제안 |
|---|---|
| 비교 | 기준 model 대 Neocortex 층만 뺀 model |
| 입력 길이 | 96 / 336 / 720 |
| dataset | ETTh1 / ETTh2 / ETTm1 / ETTm2 |
| 예측 길이 | H720 고정 |
| 반복 | seed 3개 |
| 학습 수 | **2 × 3 × 4 × 3 = 72 run** |
| 공통 구조 | patch 8 / stride 4, 같은 flat-head 구성 규칙 |
| 공통 학습 | dataset 안에서는 모든 길이와 arm에 동일한 optimizer·lr·regularization |
| 학습 예산 | 예: 20 epoch 고정, early stopping 없음, 미리 정한 공통 lr schedule |
| 주 평가 | 사전 지정한 마지막 학습 시점 |
| 보조 평가 | 미리 정한 중간 시점과 best-validation 결과 전부 보고 |

여기서 중요한 통제는 세 가지입니다.

1. **모든 길이에서 같은 forecast origin과 target을 사용합니다.** 입력 720을 만들 수 있는 공통 구간으로 training/validation/test origin을 맞춥니다. 그러면 길이에 따라 학습 예제 수가 바뀌는 문제도 줄어듭니다.
2. 공유 parameter는 같은 초기값에서 시작하게 합니다. 같은 seed 문자열만으로 초기값 일치를 가정하지 않습니다.
3. test 결과로 epoch, recipe, dataset, 길이를 다시 선택하지 않습니다. 기존 test 결과를 본 후 설계하는 후속 실험임은 공개합니다.

이 최소 설계의 대상은 **“현재 query interface에서 Neocortex 층을 사용하는 효과”**입니다. Spikformer(DE) 대비 전체 구조 효과와 동일한 estimand는 아닙니다. temporal memory만의 효과까지 주장하려면 기억 없는 대조가 추가로 필요합니다.

판정은 다음처럼 사전 고정할 수 있습니다.

\[
g(L)=100\left(
1-\frac{\mathrm{MSE}_{\text{기준}}(L)}
        {\mathrm{MSE}_{\text{Neocortex 층만 뺀 model}}(L)}
\right).
\]

- 주 interaction은 \(g(336)-g(96)\), \(g(720)-g(336)\) 두 개입니다.
- 저장소의 효과크기 중심 규칙을 따른다면, **각 평균 증가 ≥1 %p, 각각 12쌍 중 ≥8쌍 양수**를 요구합니다.
- 가장 긴 입력에서도 \(g(720)>0\)이어야 합니다. 불리함이 줄어드는 것만으로 “기여한다”고 부르지 않습니다.
- dataset별 결과와 paired uncertainty interval을 함께 보고합니다. 평균만 통과하거나 일부 dataset에 집중되면 범위를 한정합니다.
- 중간 학습 시점에서 방향이 크게 바뀌면 “길이에 따라 본질적으로 증가한다” 대신 **해당 학습 예산에서 관찰된 interaction**으로 씁니다.

이것은 **72 run의 최소 검증 설계**이지 통계적 검출력이 보장된 설계는 아닙니다. 3 seed의 판정 통과를 통계적 증명이라고 부르면 안 됩니다. 또한 96/336/720에서의 증가가 확인되어도 모든 입력 길이에 대한 단조 증가를 보장하지 않습니다.

길이별 tuning은 이 실험 뒤의 별도 질문으로 두는 편이 좋습니다. tuning 후에는 **“동일한 tuning 예산 아래 선택된 model들의 성능 차이”**라고 보고하면 됩니다.

## 사용자에게 그대로 전해도 되는 핵심 문장

1. **Membrane shortcut에 직접 더해지는 것은 embedding neuron의 입력 전류이며, 내부 branch·soma membrane은 spike를 통해 간접적으로 영향을 준다.**
2. **고정 branch τ는 코드상 0보다 크면 허용되지만, Euler τ=0.5는 감쇠 없는 진동 경계이므로 안정적인 짧은 기억을 뜻하지 않는다.**
3. **MIT-BIH에서는 현재 token 대비 초과 linear recall의 약 80–86%가 task training 전에도 존재하지만, 이것이 같은 비율의 분류 성능 기여를 뜻하지는 않는다.**
4. **token마다 state를 갱신하고 pre-reset soma membrane을 query로 제공한다는 설계 서술은 정확하지만, 기존 readout 실험은 pre-reset 대 post-reset의 우월성을 검증하지 않았다.**
5. **길이별로 학습 설정을 바꾸는 비교는 가능하지만, 길이 자체의 효과를 분리하려면 공통 설정에서 architecture × input-length interaction을 먼저 검증해야 한다.**