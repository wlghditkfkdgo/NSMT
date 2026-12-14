**한 줄 결론:** 11 token 자체가 contribution을 무너뜨리지는 않습니다. 가장 먼저 추가로 검증할 수정은 **hippocampus의 11 token은 유지하고 Neocortex만 촘촘하게 읽는 이중 해상도 구조**이며, 핵심 대조는 “기억 없음”뿐 아니라 **현재 32-sample 문맥까지만 기억하는 model**입니다.

**나쁜 소식:** 현재 결과는 “positional encoding을 넘어서는 기억의 성능 이득”을 확립하지 못했습니다. 또한 **Neocortex 비용이 약 5%라는 해석은 부정확하고, 현재 Neocortex 구현도 실제로는 선형 시간 알고리즘이 아닙니다.** token 수나 보조 손실을 늘리는 것만으로 이 문제를 해결할 수는 없습니다.

아래에서 P1은 해당 주장에 치명적인 문제, P2는 설계·해석 수정이 필요한 문제, P3는 참고 사항입니다. 현재 checkout `1ac4b8a4b`의 code와 저장된 결과를 읽고 산술을 재계산했습니다. 파일 변경, 학습, checkpoint 추론 재실행은 하지 않았습니다.

**1. 수치 재계산**

기준 model의 test macro-F1은 seed 42 / 7 / 2026 순서로 **91.9580 / 91.6718 / 91.5101%**, 평균 **91.7133%**입니다. [기준 원시 결과](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-rd/raw.txt)

| 비교: 전체 model − 대조 | seed별 차이, %p | 평균, %p | 확인 |
|---|---:|---:|---|
| Neocortex 제거 | +0.9188 / +0.4550 / +0.6400 | **+0.6713** | 맞음 |
| 순서 섞기 | +0.8095 / +0.7085 / +0.5019 | **+0.6733** | 맞음 |
| 기억 없음 | +0.6733 / +0.1632 / +0.2235 | **+0.3533** | 맞음 |
| token별 네 번 반복 | +0.7667 / +0.2672 / +0.8545 | **+0.6295** | 맞음 |
| bias 켬: 기억 없음 | −0.3123 / +0.0231 / −0.1766 | **−0.1553** | 두 자리 반올림은 −0.16 |
| bias 켬: Neocortex 제거 | −0.1310 / +0.1754 / +0.1973 | **+0.0806** | 맞음 |

계산 자료: [Neocortex 제거](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-nqu/raw.txt), [기억 없음·순서 섞기](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-ctl/raw.txt), [token별 반복](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-kdabl/raw.txt), [bias 켠 비교](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-pe1/raw.txt).

bias를 켠 전체 model은 **91.6879%**, bias를 켠 Spikformer(DE)는 **92.0938%**입니다. 후자는 bias 없는 전체 model보다 평균 **0.3805 %p**, bias 있는 전체 model보다 **0.4060 %p** 높습니다. 방향도 두 비교 모두 3 seed에서 같습니다. 사용자 수치가 맞습니다. [Spikformer(DE) bias 결과](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-pe1sf/raw.txt)

**[P2] 저장된 “뚜렷한 차이 없음”은 통계적 동등성 판정이 아닙니다.** 판정 script는 평균 차이 0.5 %p와 seed별 방향을 사용하는 운영 규칙입니다. 따라서 “통계적으로 유의하지 않음”, “같음”, “효과 없음”으로 바꾸어 쓰면 안 됩니다. [판정 구현](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/summarize_qa13_judge.py:521)

validation과 test의 차이도 확인됩니다. validation은 원시 결과의 `val_f1`을 사용했으며, 같은 행의 `f1`은 test-file 점수이므로 구분했습니다.

| 비교 | validation, %p | 저장 protocol test, %p |
|---|---:|---:|
| 11 token: 전체 − Neocortex 제거 | **+0.1909** | **+0.6713** |
| 11 token: 전체 − 기억 없음 | +0.4772 | +0.3533 |
| 46 끝점·32-sample 문맥: 전체 − Neocortex 제거 | +0.7424 | +0.3269 |
| 46 끝점·32-sample 문맥: 전체 − 기억 없음 | +0.2123 | +0.5133 |

46 끝점·32-sample 문맥 model과 11 token model의 test 차이는 **+0.0624 %p**, syops energy 비율은 **4.2065배**입니다. Neocortex 제거 gap의 변화는 **−0.3444 %p**, 기억 없음 gap의 변화는 **+0.1599 %p**입니다. “Neocortex 기여 증가를 확인하지 못했다”는 해석이 맞습니다. 다만 **46 끝점에서 기억 없음 대비 +0.5133 %p라는 양의 결과까지 지우면 안 됩니다.** [validation 원시 결과](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-tok/raw.txt), [test 원시 결과](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-tok0/raw.txt)

짧은 patch 관찰도 산술적으로 맞습니다.

| patch / stride | token | 전체 model 평균 | Spikformer(DE) 평균 | seed별 차이, %p | 평균 차이 |
|---|---:|---:|---:|---:|---:|
| 32 / 16 | 11 | 91.7133 | 91.2004 | +0.5055 / +0.4114 / +0.6219 | **+0.5129** |
| 16 / 8 | 23 | 90.2806 | 89.5146 | +0.3022 / +1.3922 / +0.6036 | **+0.7660** |
| 8 / 4 | 46 | 89.6785 | 88.3097 | +2.3011 / +0.9873 / +0.8179 | **+1.3688** |

[짧은 patch 원시 결과](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-nswap/raw.txt), [11 token Spikformer(DE) 결과](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-r1/raw.txt)

여기에는 세 가지 제한이 있습니다.

- **[P2] 증가하는 것은 평균 gap입니다.** seed 7에서는 23 token의 gap이 46 token보다 큽니다.
- **[P2] 전체 model의 절대 성능은 하락합니다.** 11→46 token에서 전체 model은 **−2.0348 %p**, Spikformer(DE)는 **−2.8906 %p**입니다. “기억이 더 유용해졌다”와 “Spikformer(DE)가 더 크게 손상됐다”를 아직 구분하지 못합니다.
- **[P2] −2.4 %p는 validation 결과입니다.** 해당 validation 하락은 −2.3889 %p이고, 위 test 결과의 하락은 −2.0348 %p입니다. patch 8 / stride 8의 결과도 아닙니다.

τ에 관한 설명도 고쳐야 합니다. 초기값 0, 일정한 입력 전류, reset 없는 branch의 Euler recurrence라면 11번 갱신 후 정상상태 대비 비율은

\[
1-\left(1-\frac1\tau\right)^{11}
\]

입니다.

| τ | 11번 갱신 후 | 46번 갱신 후 |
|---:|---:|---:|
| 4 | 95.78% | 거의 100% |
| 8 | 76.98% | 99.79% |
| 16 | **50.83%** | 94.86% |
| 32 | **29.48%** | 76.79% |

**[P2] τ 16까지 “절반 이하”라는 것은 엄밀히 틀립니다.** 더 중요한 것은 이것이 실제 신호의 측정값이 아니라 일정 전류에 대한 계산이라는 점입니다. 정상상태에 도달하지 않아도 과거 입력은 이미 state에 들어 있습니다.

τ를 절반으로 한 test 차이는 **−0.1323 %p**입니다. “정확도가 같다”보다 “등록된 차이 기준을 충족하지 않았다”가 정확합니다. [τ 변경 결과](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-tauh/raw.txt)

**2. energy 해석과 실제 계산 복잡도**

**[P1] 전체 model과 Neocortex 제거 model의 energy 차이를 Neocortex 비용으로 간주하면 안 됩니다.**

실제 차이는 seed별 **0.32 / 0.48 / 0.29 µJ**, 평균 **0.3633 µJ**입니다. 하지만 제거 대조에서도 **Neocortex 입력 embedding과 query BatchNorm은 실행**됩니다. 두 model은 재학습되었으므로 hippocampus 발화율도 다릅니다. code상 제거 대조는 입력 embedding의 전류를 곧바로 query 경로로 반환합니다. [제거 대조 구현](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/model.py:1467)

기준 run들의 `model+info+per+layer.txt`와 `neuron_energy.csv`를 분해하면 다음과 같습니다. layer별 syops 출력은 반올림되어 있으므로 해당 값은 근삿값입니다.

| 기준 model의 구성 | 3 seed 평균 energy |
|---|---:|
| Neocortex 입력 embedding: Linear + BatchNorm | 약 **0.661 µJ** |
| Neocortex 두 layer: Linear + BatchNorm | 약 **0.188 µJ** |
| 위 둘의 합 | 약 **0.849 µJ** |
| 별도 산식으로 추정한 Neocortex branch·soma 동역학 | 약 **0.941 µJ** |
| 전체 model의 판정용 syops | **7.860 µJ** |
| syops + 별도 neuron 동역학 추정 | **10.228 µJ** |

따라서 Neocortex 전체 경로의 syops 몫은 약 **10.8%**이고, 별도 neuron 동역학 추정까지 포함하면 약 **17.5%**입니다. “약 5%”는 제거 대조와의 관측 차이에 가까울 뿐입니다. 이 별도 산식도 실측 전력이 아닙니다. [energy 산식](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/energy.py:120)

현재 비용과 발화율이 그대로 유지된다고 가정하여 **같은 patch 32의 Neocortex만 11→46 step**으로 늘리면 단순 외삽은 다음과 같습니다.

- 판정용 syops: 약 **1.34배**.
- 별도 neuron 동역학까지 합친 추정: 약 **1.56배**.

짧은 patch를 Neocortex에 사용하면 입력 embedding 비용은 줄 수 있습니다. 따라서 **1.5배 이내 가능성은 남지만, 지금 숫자로 보장되지는 않습니다.**

**[P1] 현재 population LIF 실행 경로는 과거 증분을 매번 재합산합니다.**

population LIF는 fractional order를 1로 설정하지만, `PopulationFLIF`가 상속한 `FLIFNeuron.integrate()`는 매 step마다 과거 증분을 `stack`하고 `einsum`으로 다시 합산합니다. 따라서 현재 구현의 해당 부분은 sequence 길이에 대해 **이차 비용**입니다. 수학적으로 Euler recurrence와 동등하다는 사실과 실제 구현의 계산 복잡도는 다릅니다. [population 생성](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/layers.py:639), [실제 적분 구현](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/neurons.py:527)

별도 energy 산식은 population LIF를 step당 branch·soma 갱신으로 셉니다. **현재 PyTorch 실행의 과거 재합산 비용까지 반영한 추정은 아닙니다.**

마지막으로, “attention 행렬곱 몫이 작다”는 관찰에는 근거가 있습니다. 저장된 추가 집계에서 기준 model의 attention 덧셈 energy는 약 **0.0283 µJ**입니다. 다만 이것은 **판정용 syops에 포함된 작은 항이 아니라, syops가 누락한 행렬곱을 별도로 계산한 값**이고, 각 run의 첫 2,048 test sample을 사용했습니다. [attention 추가 집계](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-rd-summary/attn_ops_mitbih.md)

**3. 수정 후보별 판정**

먼저 공통 기준이 있습니다. **타당한 구조, 새 구조, 필요한 구조는 서로 다릅니다.** recurrent state와 attention의 결합, 여러 시간척도, local attention 자체는 모두 선행 연구가 있습니다. 이번 논문의 차별성 후보는 이 요소들을 처음 제안했다는 데 있지 않고, **population LIF의 누적 membrane을 특정 시간에 읽어 spiking attention의 query로 공급하는 연결이 어떤 조건에서 성능·비용상 유리한가**에 있습니다.

**설정 변경: 짧고 겹치지 않는 token — [P2, 타당한 실험이지만 contribution 보강은 조건부]**

- **지지할 수 있는 문장:** “짧은 patch를 사용하는 조건에서 token 간 membrane 전달은 relative position bias를 제공한 대조보다 추가적인 분류 이득을 준다.” 기억 없음 대비 이득이 실제로 남아야 이 문장을 쓸 수 있습니다.
- **남는 허점:** patch를 줄이면 embedding의 입력 차원, 국소 형태 정보, token 수, padding, 연산량이 함께 바뀝니다. 전체 model과 Spikformer(DE)의 gap만 커지면 기억의 효과로 귀속할 수 없습니다. 64 ms라는 길이만으로 해당 분류에 긴 기억이 필수라고 결론낼 수도 없습니다.
- **선행 연구와 타당성:** temporal encoding의 해상도를 선택하는 것은 정상적인 설계입니다. 다만 SeqSNN은 이미 data 시간과 neuron 시간의 정렬을 다루며, iSpikformer는 channel을 token으로 삼습니다. 현재 patch-token model과 동일한 구조로 취급하면 안 됩니다. [SeqSNN 원문](
https://arxiv.org/html/2402.01533v1)
- **최소 실험:** 준비 중인 24 끝점의 전체·기억 없음·Neocortex 제거·순서 섞기 × bias 끔·켬 비교가 적절합니다. 여기에 **같은 tokenization의 bias 켠 Spikformer(DE)**가 성능 기준으로 필요합니다. Neocortex 제거 대조는 Spikformer(DE)와 query 인터페이스가 다릅니다.
- **실패 위험:** **높은 편입니다.** 저장된 짧은 patch 결과에서 전체 model도 크게 하락했고, 11 token에서는 bias를 켜면 기억 gap이 사라졌습니다. 다만 겹치지 않는 24 token은 아직 직접 시험하지 않았으므로 실패를 확정할 수는 없습니다.

**이중 해상도 구조 — [P2, 가장 먼저 추가 검증할 후보]**

- **지지할 수 있는 문장:** “attention의 token 수를 고정한 채, 더 촘촘한 membrane state 갱신으로 얻은 history-conditioned query가 정확도와 비용의 균형을 개선한다.”
- **남는 허점:** 촘촘한 경로가 이겨도 그 이유는 추가 국소 계산, 다른 embedding, 다른 물리적 시간척도일 수 있습니다. 특히 **8-sample 입력을 받는 기억 없는 query와 32-sample 문맥을 축적한 query만 비교하면 국소 문맥의 차이가 끼어듭니다.**
- **결정적인 대조:** 전체 history를 전달하는 model과, **각 coarse token의 32-sample 구간만 처리하고 그 이전 state는 버리는 model**을 비교하십시오. 이 대조는 동일한 fine 입력 처리로 현재 coarse patch 안의 정보를 복원할 수 있습니다. 이를 이겨야 “넓은 patch를 작은 조각으로 다시 조립한 효과”를 넘어섭니다.
- **선행 연구와 타당성:** 서로 다른 시간 해상도의 경로는 타당하지만, 다중 clock의 RNN과 recurrent attention에 선례가 있습니다. 또한 “느린 state”는 변화의 시간척도이지 갱신 빈도가 낮다는 뜻이 아닙니다. Neocortex를 더 자주 갱신해도 느린 state일 수 있습니다. [Clockwork RNN](https://arxiv.org/abs/1402.3511), [recurrent attention의 선례](https://arxiv.org/abs/1409.0473)
- **최소 실험:** hippocampus 11 token을 고정하고, 기존 전체 model·촘촘한 전체 model·현재 32-sample 문맥만 기억하는 model·기억 없는 model을 bias 켠 조건에서 비교합니다. 강한 외부 기준은 bias 켠 Spikformer(DE)입니다. 양의 결과가 나오면 동일 인터페이스의 단일 LIF와 단순 exponential filter 또는 작은 recurrent model을 추가해 population의 필요성을 검증합니다.
- **실패 위험:** **중간 이상입니다.** 큰 patch가 이미 분류에 필요한 문맥을 제공할 가능성이 있고, τ 변경의 성능 이득도 확인되지 않았습니다. 그래도 hippocampus의 유리한 patch 32 설정을 유지하므로, 모든 token을 짧게 바꾸는 것보다 절대 성능을 보존할 논리가 좋습니다.

여기서 **[P2] stride를 16에서 4로 줄이고 τ를 그대로 두면 물리적 기억 시간은 대략 4분의 1로 짧아집니다.** step이 늘어났다는 사실을 “더 긴 시간의 기억”으로 서술하면 안 됩니다. 같은 물리적 decay를 유지하는 대조는

\[
a_{\mathrm{new}}=a_{\mathrm{old}}^{\,4/16},
\qquad a=1-\frac1\tau
\]

로 정의할 수 있습니다. “τ 고정”과 “물리적 시간척도 고정” 중 무엇을 시험하는지 구분해야 합니다.

**local attention + Neocortex 전역 기억 — [P1, 제안된 강한 문장은 수정 필요; 구조 자체는 타당]**

- **지지할 수 있는 문장:** “제한된 attention 범위에서도 Neocortex state가 범위 밖의 정보를 활용하여 전역 attention 기준의 성능에 접근한다.” 사전에 정한 비열등 한계를 충족하면 더 강하게 쓸 수 있습니다.
- **남는 허점:** local attention의 연결 구조 자체가 순서·인접성 정보를 줍니다. 따라서 허점이 자동으로 사라지는 것은 아닙니다. 여러 attention layer를 쌓으면 유효 범위가 넓어지고, patch overlap도 원신호의 범위를 넓힙니다. token 평균 head는 모든 위치의 정보를 직접 합칩니다.
- **중요한 추가 문제:** 현재 bias 없는 attention은 softmax 없이 \((QK^\top)V\)를 계산합니다. 실수 산술에서는 **\(Q(K^\top V)\)로 재배치할 수 있어, 고정된 channel 차원에서 token 수에 선형인 전역 계산이 이미 가능합니다.** 따라서 “전역 attention은 반드시 이차이고, 기억만이 선형 대체를 제공한다”는 논리는 성립하지 않습니다. 부동소수점 결과와 spike 발화가 bit 단위로 같다는 뜻은 아닙니다. [attention 구현](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/layers.py:244)
- **선행 연구와 타당성:** local attention은 Longformer, recurrent state와 local attention의 결합은 Griffin에 직접적인 선례가 있습니다. Spike-driven Transformer도 선형 complexity의 attention을 제안했습니다. 이들과의 관계를 밝히고 **spiking membrane query의 추가 가치**를 입증해야 합니다. [Longformer](https://arxiv.org/abs/2004.05150), [Griffin](https://arxiv.org/abs/2402.19427), [Spike-driven Transformer](https://arxiv.org/abs/2307.01694)
- **최소 실험:** 제안한 다섯 model에 **전역 attention + 기억 없는 Neocortex**를 추가하면 attention 범위와 기억의 상호작용을 더 잘 분리합니다. 모두 동일한 positional encoding 조건을 제공하고, 적어도 두 window 폭을 사용하십시오. 범위 밖 내용의 역할을 주장하는 결정적 과제에서는 특정 시점의 출력이나 suffix만 읽어 token 평균 head의 우회를 막아야 합니다.
- **실패 위험:** **MIT-BIH 11 token에서는 높습니다.** local 정보만으로 충분하거나, local mask가 필요한 순서를 이미 제공할 수 있습니다. 현재 energy 산식에서는 attention 자체의 절약도 작습니다. 더 긴 sequence와 실제 sparse 구현이 있어야 비용 contribution이 설득력 있습니다.

**streaming 추론과 window 간 state 전달 — [P2, 논리는 강하지만 별도 연구에 가까움]**

- **지지할 수 있는 문장:** “최근 attention window보다 오래된 관측을 bounded state로 유지하여 streaming 예측을 개선한다.”
- **남는 허점:** 비교 model에 같은 과거 정보를 주지 않으면 단순히 입력 정보량이 다른 비교입니다. 긴 attention·recurrent model·state space model에도 동일한 과거를 제공하고 비용을 비교해야 합니다.
- **구현·학습 타당성:** stride-1 window 전체를 다시 넣으며 state를 넘기면 같은 관측을 반복해서 시간축에 적분하게 됩니다. **새로 도착한 sample만 처리하고, patch 생성에 필요한 짧은 입력 buffer만 유지**하는 방식이 자연스럽습니다. 현재 neuron은 `forward()` 안에서 state를 새로 만들므로 `reset_net()` 호출만 없애서는 구현되지 않습니다. [state 초기화](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/neurons.py:404)
- **최소 실험:** 동일한 연속 stream에서 state 전달·chunk마다 reset·동일 과거를 보는 작은 recurrent/state space model·더 긴 attention을 비교합니다. 순서 보존 학습, 잘린 BPTT, stream 경계 reset, 동일한 warm-up 구간이 필요합니다. ETT의 window별 normalization도 state가 매 window 다른 좌표계를 보게 하므로 함께 재설계해야 합니다. [현재 forecasting normalization 구조](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/forecast_wrap.py:1)
- **선행 연구·실패 위험:** streaming state는 recurrent model과 state space model의 기본 기능이며, spiking state space 선행 연구도 있습니다. 저장된 ETT 결과에서 기억의 추가 성능 이득이 약하므로 **성능 실패 위험과 구현 비용 모두 높습니다.** 기존에 철회한 주장을 복구하는 것이 아니라 새 구조와 새 근거로 주장해야 합니다. [Mamba](https://arxiv.org/abs/2312.00752), [SpikySpace](https://arxiv.org/abs/2601.02411)

**head·판독 변경 — [P2, 단독 해결책으로 약함]**

- **지지할 수 있는 문장:** “마지막 위치의 표현만 사용하는 조건에서 Neocortex가 sequence 정보를 전달한다.” 이 정도입니다.
- **남는 허점:** global attention이면 마지막 token도 전체 입력을 봅니다. 마지막 token 선택 자체도 특별한 위치를 지정합니다. 따라서 기억만 남기는 대조가 아닙니다.
- **타당성:** 시점별 예측이나 streaming에서는 마지막 위치의 판독이 자연스럽습니다. 전체 beat 분류에서 단지 기억 gap을 키우려고 mean head를 제거하면 인위적 제약으로 보일 수 있습니다.
- **최소 실험:** head 종류 × 전체·기억 없음·Neocortex 제거를 교차하고 bias를 제공합니다. 기억의 독점적 경로를 주장하려면 local/causal attention과 함께 특정 시점 출력을 평가해야 합니다.
- **실패 위험:** **높습니다.** 현재 global attention의 우회 경로가 그대로 있고, 유용한 pooling을 잃어 전체 정확도만 하락할 수 있습니다.

**학습 방법 변경 — [P2, 가능하지만 뒤에 둘 후보]**

- **지지할 수 있는 문장:** “지정한 학습 목적이 downstream 성능을 개선하며, 그 개선 중 일부가 token 간 state 전달에 의존한다.”
- **남는 허점:** 과거 복원 성능이나 기억 gap만 커져서는 부족합니다. 보조 손실 때문에 대조가 더 나빠진 경우, 필요한 기억을 학습했다고 결론낼 수 없습니다.
- **검토할 방법:** 실제 local 또는 streaming model을 선택한 뒤 **전역 teacher의 task 출력으로 distillation**하는 방법은 타당합니다. 다른 후보는 현재 patch·overlap으로 복원할 수 없는 구간을 대상으로 한 masked prediction입니다. 다만 후자는 masking을 두 경로와 겹치는 patch 모두에 일관되게 적용해야 합니다.
- **최소 실험:** 동일 구조에서 보조 학습 유무 × state 전달 유무를 교차하고, **대조 model에도 동일한 학습 기회와 tuning budget**을 줍니다. 채택 기준은 원래 downstream 성능이어야 하며 복원 점수는 보조 근거입니다.
- **실패 위험:** **높습니다.** 저장된 과거 복원 보조 학습은 기준 대비 약 −0.3413 %p, Neocortex spike로 hippocampus 출력을 복원한 학습은 약 −0.1898 %p였습니다. 다른 학습법의 실패를 증명하지는 않지만, 보조 목적 추가를 첫 선택으로 삼을 근거는 약합니다.

진짜 complementary learning systems의 학습 기여를 원한다면 fast adaptation·slow consolidation·replay를 시험해야 합니다. 현재의 두 시간축이나 보조 reconstruction만으로 **서로 다른 학습 속도를 가진 두 learning system**이 입증되지는 않습니다.

**model 유지·주장 축소 — [P2, 현재 즉시 적용할 수 있는 가장 방어적인 선택]**

- **지지할 수 있는 문장:** “token 순서대로 갱신되는 population LIF membrane을 attention query로 공급하여, explicit positional encoding 없이 순서에 민감한 경로를 구성한다.”
- **현재 추가 가능한 문장:** “저장된 MIT-BIH bias 없는 설정에서 token별 네 번 반복 대조보다 macro-F1이 평균 0.6295 %p 높고, 판정용 syops energy는 약 19.7% 낮았다.”
- **남는 허점:** 이 결과를 positional encoding을 제공한 강한 대조보다 우수하다거나, 모든 과제에서 기억이 필요하다거나, 실제 구현이 선형 비용이라고 확대할 수 없습니다.
- **최소 실험:** 준비 중인 bias 켠 순서 섞기·token별 반복 비교가 직접적입니다. 단일 LIF·동일 τ population·단순 filter 대조는 population과 다중 시간척도의 추가 주장을 위한 별도 조건입니다.
- **실패 위험:** 좁은 구조 설명 자체의 위험은 낮지만 **논문 contribution의 크기가 부족할 위험**이 있습니다. 저장된 결과에서 단일 LIF의 평균은 91.6497%, 공식 dendritic heterogeneity 기반 교체는 91.7907%여서, 현재 population 구성의 독자적 성능 우위도 확립되지 않았습니다.

reset 없는 여러 dendritic branch의 기억, membrane shortcut, fast–slow spiking 경로에는 각각 선례가 있습니다. 따라서 novelty를 이 요소들의 존재 자체에 두면 안 됩니다. [dendritic heterogeneity 연구](https://pmc.ncbi.nlm.nih.gov/articles/PMC10766638/), [membrane shortcut의 선례](https://arxiv.org/abs/2307.01694), [fast–slow dual memory pathways](https://arxiv.org/abs/2512.07602)

**4. 추가로 고려할 수정**

**[P2] 가장 중요한 추가 후보는 “step 수 증가”와 “보는 과거의 범위 증가”를 분리하는 구조입니다.** Neocortex는 긴 prefix를 읽고, hippocampus는 고정된 최근 구간만 읽게 할 수 있습니다. 이는 local attention과 streaming 사이의 중간 단계로, 먼저 window 내부에서 구현할 수 있습니다.

이때 지지할 문장은 “더 많은 step이 좋다”가 아니라 **“고정된 attention 범위 밖의 과거를 membrane state로 압축하여 query를 조건화한다”**입니다. 현재 187 sample을 더 잘게 쪼개는 것보다 기억의 역할을 명확히 시험할 수 있습니다. 동일 prefix를 보는 recurrent/state space 대조는 여전히 필요합니다.

**[P2] query 외에 memory 내용을 전달하는 작은 readout도 후보입니다.** 지금 구조에서 Neocortex는 주로 hippocampus의 value를 선택·조절합니다. local key/value가 관련 정보를 거의 포함하지 않으면 query만으로는 과거 내용을 충분히 표현하지 못할 수 있습니다. 작은 gated memory residual 또는 memory value를 추가하는 설계는 타당합니다. 다만 성공해도 **“query만으로 충분하다”는 기존 주장은 포기**해야 하며, memory 단독 head·query만 연결·residual만 연결·둘 다 연결을 비교해야 합니다.

**[P2] 실제 시간 간격을 사용하는 decay를 후보로 볼 수 있습니다.** stride가 달라도 같은 물리적 시간척도를 유지하도록

\[
a(\Delta t)=\exp(-\Delta t/\tau_{\mathrm{physical}})
\]

를 사용하는 방식입니다. resampling이나 불규칙 관측에 대한 일관성이 실제로 개선되면 의미가 있습니다. 연속시간 recurrence 자체는 새롭지 않으므로, 이것만으로 novelty를 주장해서는 안 됩니다.

**[P3] 평가는 기억이 필요한 자연 과제로 넓히는 것이 좋습니다.** 단일 beat 분류 외에 여러 beat의 관계, 앞선 episode에 조건화된 예측, 지연된 단서에 대한 판독이 후보입니다. 동일한 국소 pattern 집합을 가지면서 장거리 관계만 다른 합성 과제는 기전 확인에 유용합니다. 다만 합성 과제의 성공만으로 실제 dataset의 성능 이득을 대신할 수 없고, 평가 protocol 자체를 contribution으로 삼을 필요도 없습니다.

**5. 순위와 가장 먼저 할 하나**

현재 저장 근거와 구현 부담을 함께 고려한 **추가 개발 우선순위**입니다.

| 순위 | 후보 | 이유 |
|---:|---|---|
| 1 | 이중 해상도 | 좋은 coarse patch 성능을 유지하면서 기억 경로만 변경 가능 |
| 2 | 짧고 겹치지 않는 token | 준비 중인 실험으로 가장 적은 변경으로 가설 확인 가능 |
| 3 | local attention + 전역 state | 기전 검증은 선명해질 수 있으나 강한 선행 연구·구현 과제 존재 |
| 4 | streaming state 전달 | 실제 기억 범위를 넓히지만 학습·normalization·data 흐름 재설계 필요 |
| 5 | 학습 방법 변경 | 현재 부정적 근거가 있고 목적을 잘못 정하면 인위적인 gap 생성 |
| 6 | head만 변경 | 우회 경로를 충분히 제거하지 못함 |

**주장 축소는 이 순위와 별개로 지금 적용할 서술상의 조치**입니다.

가장 먼저 추가할 하나는 다음과 같습니다.

> **hippocampus는 patch 32 / stride 16의 11 token을 유지하고, Neocortex는 patch 8 / stride 4로 읽으며 coarse token 끝점의 membrane만 query로 전달한다.**

여기에는 중요한 끝점 보정이 필요합니다. 현재 길이 187에서 sample index를 0부터 세면:

- 기존 11 token 끝점: **31, 47, …, 191**
- 기존 46 token 끝점: **7, 11, …, 187**

따라서 기존 46개를 그대로 사용하면 마지막 coarse token과 맞지 않습니다. **끝점 191까지 명시적으로 생성한 47개 fine token**이 자연스러운 첫 구현입니다. 마지막 부분은 기존과 같은 replication padding 정책을 사용합니다.

첫 비교에는 최소한 다음이 있어야 합니다.

1. 기존 11 token 전체 model.
2. 이중 해상도 전체 model.
3. 같은 fine 입력을 사용하되 **각 coarse token의 32-sample 문맥 이전 state를 버리는 model**.
4. 같은 이중 해상도의 기억 없는 model.
5. bias 켠 Spikformer(DE).

mechanism 비교는 우선 bias 켠 조건에서 수행하는 편이 낫습니다. **전체 정확도가 유지·개선되는지와 문맥 밖 state의 이득이 남는지를 함께 판단**해야 합니다. 기억 gap만 커지고 강한 기준보다 성능이 떨어지면 채택 근거가 부족합니다.

**6. 준비 중인 실험에 대한 의견과 결정 규칙**

24 끝점의 문맥 8 / 16 / 32 비교는 유용합니다. code의 padding 산식에서도 셋 모두 끝점 **7, 15, …, 191**로 맞습니다.

다만 **[P2] 완전한 “문맥 길이만”의 개입은 아닙니다.** embedding parameter 수, 입력 중복, 초기 replication padding도 바뀝니다. 또한 기존 46 끝점은 187에서 끝나고 11 token은 31에서 시작하므로, 세 token 수 비교에는 끝점 범위 차이도 있습니다. “주된 원인을 식별했다”보다 “같은 끝점에서 문맥을 늘린 효과”로 해석해야 합니다.

결정 규칙은 다음처럼 분리하는 것이 좋습니다.

| 준비 중인 결과 | 허용되는 해석 | 다음 선택 |
|---|---|---|
| 짧은 문맥에서 bias를 켜도 기억 없음 대비 이득이 남고, 강한 기준 대비 정확도도 좋음 | positional bias 외의 state 전달 이득 후보 | 짧은 token 설정을 우선 검증 |
| 위 기억 이득은 남지만 절대 정확도가 낮음 | 기억은 도움 되지만 국소 문맥 손실을 상쇄하지 못함 | **이중 해상도 우선** |
| Neocortex 제거 대비만 이기고 기억 없음 대비는 못 이김 | 추가 변환·깊이·query 경로의 효과 가능성 | 기억 contribution을 확대하지 않음 |
| bias를 켜면 모든 관련 gap이 사라짐 | 현재 과제에서는 positional bias 이상의 이득을 확인하지 못함 | 주장 축소; token 수만 늘리는 탐색 중단 |
| bias 켠 11 token에서도 순서 섞기·반복 대조와의 gap은 남지만 기억 gap은 약함 | 정렬된 처리 방식의 이점 후보 | “기억의 필요성”과 구분하여 좁게 주장 |
| local + state가 강한 전역 기준의 사전 비열등 한계를 충족하고, local 대조들은 낮음 | 제한된 attention을 보완하는 state의 효용 | 긴 sequence와 실제 sparse 비용 검증 |
| validation에서만 gap이 커지고 재학습 test에서 유지되지 않음 | 일반화된 효과로 확정하기 어려움 | 새로운 독립 split·dataset에서 확인 |

여기서 “이득이 남는다”는 기준은 결과를 보기 전에 실용 차이, seed별 방향, 불확실성 기준으로 정해야 합니다. 기존 0.5 %p 운영 규칙을 계속 사용할 수는 있지만 통계 검정이라고 부르면 안 됩니다.

**[P2] 5 seed 확장은 유용하지만 새로운 test set은 아닙니다.** 초기화에 대한 안정성을 더 잘 보게 해 줄 뿐, 이미 여러 차례 읽은 test 결과의 사후 선택 문제를 없애지는 않습니다. 새 seed 두 개의 결과도 따로 보여 주는 것이 좋습니다.

**7. code 수준 실현 가능성과 기본 경로 보존**

이중 해상도는 현재 구조에 넣을 수 있습니다. SSA 내부에서 fine token 전체를 attention 대상으로 만들 필요는 없습니다.

| 변경 위치 | 필요한 변경 | 주요 위험 |
|---|---|---|
| `myModel.__init__` | hippocampus token 수와 Neocortex step 수를 별도 관리 | 기존 `self.T`, `num_patches`를 일괄 변경하면 다른 경로까지 바뀜 |
| `_tokens_mc()` | 두 patch stream과 원신호 끝점 mapping 생성 | padding·마지막 끝점·초기 문맥 불일치 |
| Neocortex embedding·`TemporalBlock` 생성 | fine patch 차원과 fine step 길이 전달 | neuron coefficient table의 최대 길이 초과 |
| `neo_forward()` 이후 | fine membrane에서 coarse 끝점만 선택 | query와 key/value 위치가 한 칸 어긋나는 오류 |
| `Block.forward()`·SSA | 기존과 같은 11개 query를 받도록 유지 | fine token 수를 그대로 전달하면 shape와 bias index가 깨짐 |
| 학습 반환값·decoder | coarse/fine 표현과 reconstruction target을 명시적으로 구분 | 보조 loss가 0이어도 현재 학습 경로는 decoder를 호출함 |

관련 위치: [token 생성·forward](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/model.py:1302), [Neocortex 처리](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/model.py:1467), [query 변환](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/layers.py:244).

끝점 선택은 **전체 fine state를 계산한 다음** 해야 합니다. 선택할 끝점만 Neocortex에 넣으면 중간 step 적분이 사라져 이중 해상도 설계가 아닙니다. query BatchNorm도 첫 구현에서는 선택된 11개 membrane에 기존 방식으로 적용하는 편이 변경 범위를 줄입니다.

local attention은 다음을 구분해야 합니다.

- **기능 검증용 구현:** 현재 dense score를 만든 뒤 허용하지 않는 항을 0으로 만듭니다. 기존 `_band()`는 causal window이며, 제안한 대칭 window와 다릅니다.
- **선형 비용 구현:** 처음부터 이웃 key/value만 모아 계산하여 \(N\times N\) 행렬을 만들지 않아야 합니다. 고정 window 폭·channel 수·깊이에서 attention은 sequence 길이에 선형이 됩니다.
- **[P1] 기존 `mask` 인자의 −∞ 방식은 사용하면 안 됩니다.** 현재 attention에는 softmax가 없으므로 −∞를 넣는 masking은 적절하지 않습니다. bias를 더한 뒤 금지된 항을 0으로 제거해야 합니다.
- window 폭을 줄이면 attention 합산 크기도 달라집니다. scale 처리 방침을 모든 local 대조에서 동일하게 정해야 합니다.
- 연산 집계도 실제 계산한 이웃 pair만 세도록 수정해야 합니다. 현재 추가 attention counter는 전역 query–key pair를 셉니다.
- “전체 선형 비용”을 주장하려면 앞서 확인한 population LIF의 과거 재합산 경로도 별도로 해결해야 합니다.

**기본 경로를 bit 단위로 보존하는 방법**은 다음과 같습니다.

1. 새 기능의 기본값을 꺼짐으로 두고, 꺼진 경우 기존 생성 순서와 forward 문장을 그대로 실행합니다.
2. 기본 경로에서 새 parameter·random 초기화·dropout 호출을 추가하지 않습니다. 현재 query layer를 생성한 뒤 제거하는 순서도 함부로 정리하지 않습니다.
3. 기존 checkpoint에 없는 설정은 기존 동작으로 해석하고, 기본 경로의 `state_dict` key와 buffer를 유지합니다.
4. 새 local/sparse 계산과 Euler 최적화는 선택적으로만 실행합니다. 특히 과거 재합산을 recurrence로 바꾸면 수학적으로 동등해도 합산 순서 때문에 bit 동일성을 보장할 수 없습니다.
5. 구현 후 꺼진 경로에서 초기 parameter·random state·train/eval 출력·BatchNorm 통계·gradient·한 번의 optimizer 갱신을 기존 commit과 비교합니다.

설정 전달에는 [config.py](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/config.py), [load_model.py](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/load_model.py), runner의 기록 항목도 포함되어야 합니다. 이 감사에서는 구현·동일성 검사를 실행하지 않았습니다.

**8. 사용자 분석에서 가장 크게 고쳐야 할 주장**

- **[P1] “11 token이면 contribution과 어긋난다.”** token 수만으로는 성립하지 않습니다. 11 step에도 state는 과거를 담을 수 있습니다. 문제는 해당 과제에서 그 state가 강한 대조보다 유용한지, 그리고 주장 범위가 근거보다 넓은지입니다.
- **[P2] “네 대조 모두 순서 경로가 없다.”** Neocortex 제거·기억 없음·독립 반복은 현재 조건에서 patch 간 임의 순열에 대해 순서 정보를 제공하지 않는다는 설명이 대체로 맞습니다. 그러나 순서 섞기 대조는 **state를 잘못된 순서로 전달**하며, 평가에는 고정 순열을 사용합니다. 정확한 permutation-invariant model은 아닙니다. patch 내부 순서, overlap, beat 정렬·padding의 단서도 남습니다. [순서 섞기 구현](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/token_order.py:1)
- **[P1] “local attention이면 창 밖 정보의 유일한 예측 경로는 state다.”** 전체 예측에 대해서는 mean head 때문에 틀립니다. 특정 위치의 출력, 전체 receptive field, normalization을 명시하면 제한적으로 성립시킬 수 있습니다.
- **[P2] “더 많은 step이면 느린 branch가 제대로 쓰인다.”** 정상상태 충전 비율과 유용한 기억은 다릅니다. 같은 raw 길이에서 stride만 줄이면 관측 기간은 늘지 않고 시간척도도 바뀝니다.
- **[P2] “fast attention과 slow membrane이면 complementary learning systems를 지지한다.”** 구조적 영감은 설명할 수 있지만, 서로 다른 학습·consolidation 기능까지 지지하지는 않습니다.
- **[P2] “positional encoding 없는 대조는 불공정하다.”** explicit positional encoding 없이 순서를 제공한다는 좁은 질문에는 적절한 대조입니다. **일반적인 정확도 우위나 기억의 독자적 필요성까지 주장할 때 부족한 대조**라고 표현하는 편이 정확합니다. spiking Transformer용 relative positional encoding 자체에도 이미 직접적인 선행 연구가 있습니다. [관련 NeurIPS 논문](https://papers.nips.cc/paper_files/paper/2025/hash/6fdbdaf19f4f3f8e2e08aa87987e459c-Abstract-Conference.html)