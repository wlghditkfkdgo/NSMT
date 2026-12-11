**가장 그럴듯한 설명은 작은 patch가 만든 local morphology의 분절과, token 수에 맞게 조정되지 않은 spiking attention·학습 설정의 결합입니다.** 현재 결과는 “Neocortex가 포화해서”, 또는 “head가 과적합해서” 성능이 떨어졌다는 설명을 지지하지 않습니다. 특히 **위치 정보가 없는 attention, inhibitory gating, token mean pooling**이라는 공통 구조가 작은 patch에 불리할 가능성이 큽니다.

파일 생성·수정, 재학습, checkpoint 재평가는 하지 않았습니다. 저장된 결과와 epoch CSV를 재집계하고, 원본 데이터 통계만 stdout으로 계산했습니다.

먼저 비교 조건과 결과는 다음과 같습니다.

- 데이터는 187개 신호값과 label 한 열입니다. Train **76,612개**, test **32,833개**이며, 두 파일의 MD5가 기록과 일치했습니다. 125 Hz는 dataloader가 설정하는 값이 아니라 **전처리된 데이터의 sampling rate**입니다. 저장소 기록과 원 논문의 125 Hz 재표본화를 확인했습니다. CSV loader는 추가 resampling이나 z-score normalization을 하지 않습니다. [데이터 기록](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/docs/MODI_PROJECT_LOG.md:695), [dataloader.py](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/dataloader.py:322), [데이터 원 논문 §II–III](https://arxiv.org/pdf/1805.00794)
- Batch 512, lr 설정값 0.01, AdamW, 30 epoch cosine, 6 epoch warmup, embedding 384, attention heads 8, hippocampus block 1, hippocampus 반복 4회가 맞습니다. `ssa_pe=0`, absolute position embedding도 꺼져 있습니다.
- **별도 validation은 없습니다.** 아래 실험의 `val=0`에서는 epoch CSV의 `val_*`가 test set 결과입니다. `best+model.pt`도 마지막 epoch 가중치입니다. 따라서 아래에서는 이를 **test 곡선**이라고 부릅니다. [train.py](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/train.py)

| Patch / stride | Token 수 | 기준 모델 macro-F1 | Spikformer(DE) macro-F1 | 기준 모델의 우위 |
|---|---:|---:|---:|---:|
| 32 / 16 | 11 | 91.713% | 91.200% | +0.513 %p |
| 16 / 8 | 23 | 90.281% | 89.515% | +0.766 %p |
| 8 / 4 | 46 | 89.679% | 88.310% | +1.369 %p |

계산은 seeds **42, 7, 2026의 산술평균**입니다. Patch 32→8의 하락은 기준 모델 **−2.035 %p**, Spikformer(DE) **−2.891 %p**이며, 두 모델 모두 세 seed에서 하락했습니다. 근거는 [기준 모델 raw.txt](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-rd/raw.txt:15), [Spikformer raw.txt](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-r1/raw.txt:1), [작은 patch raw.txt](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-nswap/raw.txt:13)입니다.

기준 모델 patch 8의 12월 10일 재실행은 12월 2일 결과와 `time_s`, `sha`, `dir`를 제외한 필드가 모두 같았습니다. **독립적인 추가 seed로 중복 집계하지 않았습니다.**

**가설 1: token 하나의 정보량 — local context 축소는 지지, QRS 폭이 직접 원인인지는 판단 불가입니다.**

125 Hz에서 patch의 시간 길이는 다음과 같습니다.

| Patch | `patch / 125` |
|---|---:|
| 32 | 256 ms |
| 16 | 128 ms |
| 8 | 64 ms |

Embedding은 `Linear(patch_size, 384) → BatchNorm → LIF`입니다. 따라서 patch 8에서는 처음부터 함께 처리하는 waveform context가 짧아집니다. 모든 원시 sample은 여전히 입력에 있으므로, 이는 **전체 정보량 감소보다 local receptive field와 inductive bias 변화**로 해석하는 것이 정확합니다. [model.py의 Embedding](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/model.py:156)

다만 “64 ms < QRS 폭이므로 반드시 실패한다”는 결론에는 두 문제가 있습니다.

- QRS 폭은 beat마다 다르며, 80–120 ms를 모든 class에 고정 적용할 수 없습니다. 정상 성인의 측정 범위도 다양합니다. [AHA/ACCF/HRS 권고](https://www.jacc.org/doi/full/10.1016/j.jacc.2008.12.013)
- 이 데이터는 **R-peak에서 시작하는 segment를 zero padding한 것**입니다. 실제 test beat의 **86.40%가 첫 sample ≥0.8**입니다. 따라서 QRS 전체가 window 중앙에 놓인 데이터라는 전제가 맞지 않습니다. [전처리 원문 §III-A](https://arxiv.org/pdf/1805.00794)

더 강한 코드 근거는 **작은 조각들을 결합하는 방식**입니다. 두 모델 모두 hippocampus에서 다음 연산을 사용합니다.

```text
x ← x * (1 − attention_output)
x ← x * (1 − mlp_output)
```

이 inhibitory AND 구조는 기존 embedding spike를 선택·억제합니다. 다른 token의 feature를 additive residual로 직접 주입하는 구조가 아니므로, 작은 patch로 나뉜 morphology를 결합하는 데 제약이 있습니다. 특히 Spikformer(DE)는 position encoding 없이 mean pooling하므로 **token 순서에 invariant**하고, patch 내부의 sample 순서만 직접 보존합니다. 기준 모델은 Neocortex가 순서를 제공하지만, 최종 분류 경로의 gating 제약은 공유합니다. [model.py의 Block](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/model.py:383)

**가설 2: head의 평균 희석 — 단순한 `1/N` 설명은 반증되며, background token에 의한 희석은 판단 불가입니다.**

Head는 실제로 token 평균 후 Linear, 그다음 hippocampus 반복축 평균입니다.

\[
z=\frac{1}{4}\sum_t W\left(\frac{1}{N}\sum_i h_{t,i}\right)
\]

한 token의 가중치는 **9.09% → 4.35% → 2.17%**로 줄어듭니다. 그러나 stride도 줄기 때문에 같은 판별 구간에 걸리는 token 수도 증가합니다. 판별 token 수를 \(k\)라 하면 중요한 것은 **\(1/N\)이 아니라 \(k/N\)**입니다. 모든 token을 동일하게 복제하면 mean pooling 결과는 변하지 않습니다. [model.py의 `_pool`, `_testing`](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/model.py)

다만 실제 데이터에서는 **완전히 0인 입력 patch의 비율이 증가**합니다. 아래 padding 분석은 평균 희석 가능성을 일부 뒷받침하지만, 이 token의 hidden feature가 0이라는 뜻은 아닙니다. BatchNorm의 offset과 Neocortex state 때문에 내용이 생길 수 있습니다. 판별 feature가 어느 token에 얼마나 남는지 측정하지 않았으므로 head 희석을 주원인으로 확정할 수 없습니다.

**가설 3: spiking attention 크기 — normalization 부재와 발화 변화는 지지, 전반적 포화는 지지되지 않습니다.**

실제 연산은 다음과 같습니다.

\[
A=(QK^\top)\,384^{-1/2},\qquad Z=AV
\]

- Scale은 **약 0.05103**으로, token 수와 무관합니다.
- Softmax와 key 수로 나누는 normalization이 없습니다.
- `attn_bn=False`이므로 합산 직후 BatchNorm도 없습니다.
- **\(Z\)가 들어가는 곳은 `v_lif`가 아니라 `attn_lif`입니다.** `v_lif`는 value를 만드는 앞단입니다. [layers.py](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/layers.py:238)

분포가 유지된다면 \(Z_i=\sum_j A_{ij}V_j\)의 크기는 key 수의 영향을 받습니다. 다만 기준 모델의 query는 **BatchNorm한 real-valued membrane**이므로 양·음 cancellation이 가능하고, 학습된 key/value 발화율도 달라집니다. 실제 출력이 정확히 \(46/11=4.18\)배 커졌다고 단정할 수는 없습니다.

각 run의 `dir=/.../log/neuron_energy.csv`에서 `rho`를 재집계하면 다음과 같습니다.

| 모델·뉴런 | Token 11 | Token 23 | Token 46 |
|---|---:|---:|---:|
| 기준 모델 `k_lif` | 9.96% | 8.78% | 7.85% |
| 기준 모델 `v_lif` | 7.21% | 5.60% | 4.53% |
| 기준 모델 `attn_lif` | 3.21% | 4.60% | 5.15% |
| Spikformer(DE) `attn_lif` | 1.95% | 6.02% | 7.75% |

원본 위치는 위의 `rd`, `r1`, `nswap/raw.txt`의 각 `dir` 필드입니다. **Attention 발화 분포는 변하지만, 평균 발화율은 전체 포화와 거리가 있습니다.** 특정 channel·class·step의 saturation이나 surrogate-gradient 감소는 입력 전류와 membrane 분포가 없어 판단 불가입니다.

**가설 4: 최적화 / 과적합 — 상대적인 학습 난이도 증가는 지지, 과적합이 주원인이라는 설명은 약합니다.**

각 run의 `dir=/.../log/best_log_0.csv` 30행을 읽어 세 seed 평균을 계산했습니다. Epoch는 읽기 편하게 1부터 표시했습니다.

| 기준 모델 | Train CE, epoch 10 | Train CE, epoch 20 | Train CE, epoch 30 | Test CE, epoch 30 | Test F1, epoch 20→30 |
|---|---:|---:|---:|---:|---:|
| Patch 32 | 0.12212 | 0.03300 | **0.00594** | 0.06848 | 89.73→91.71% |
| Patch 16 | 0.14487 | 0.05618 | **0.01292** | 0.07192 | 87.37→90.28% |
| Patch 8 | 0.16272 | 0.07711 | **0.02717** | 0.07620 | 87.23→89.68% |

Patch 8은 마지막 train CE가 patch 32의 **4.58배**입니다. Spikformer(DE)도 **0.01200 → 0.02281 → 0.04662**로 같은 경향입니다. 작은 patch에서 train loss부터 더 높고 후반에도 개선되므로, **동일 schedule에서 optimization 또는 representation bottleneck이 남는다**는 해석이 더 타당합니다.

두 가지 비교 주의점도 확인했습니다.

- Train CE는 **class-weighted CE**, test CE는 **unweighted CE**입니다. 둘의 차이를 그대로 generalization gap으로 계산하면 안 됩니다.
- Spikformer의 `RESULT aux=0.1`에도 실제 학습은 Neocortex가 없어 CE만 사용합니다. `val_loss`에는 0.9 배율이 적용되므로 모델 간 비교에는 **`val_ce`**를 사용했습니다. [train.py의 loss·criterion](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/train.py)

마지막 epoch 선택만으로 하락을 설명하기도 어렵습니다. 진단 목적으로 각 seed의 기록상 최고 test F1을 보더라도 기준 모델은 patch 32 **91.81%**, patch 8 **90.03%**로 차이가 남습니다. 이는 실제 모델 선택 결과가 아니라, **epoch 선택만으로 회복 가능한 범위의 참고치**입니다.

Head 실험은 normalization layer 추가가 아니라 **weight decay와 dropout을 이용한 regularization**입니다.

| 기준 모델 설정 | Macro-F1 | Patch 32 기본 대비 | Patch 8 기본 대비 |
|---|---:|---:|---:|
| Patch 32 기본 | 91.713% | — | — |
| Patch 8 기본 | 89.679% | −2.035 %p | — |
| Patch 8 + head wd 0.5 + dropout 0.1 | 89.345% | −2.369 %p | −0.334 %p |
| Patch 8 + head wd 1 + dropout 0.1 | 89.413% | −2.300 %p | −0.266 %p |
| Patch 8 + head wd 10 + dropout 0.1 | 88.873% | −2.840 %p | −0.806 %p |

따라서 **“head 과적합만 줄이면 회복된다”는 설명은 이 범위에서 반증**됩니다. 하지만 body의 과적합 전체나 다른 regularization 방법까지 반증하는 결과는 아닙니다. [head 실험 요약](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-mitwd-s2-summary.md)

**가설 5: 소수 class에서 주로 하락 — 지지됩니다. 가장 큰 부분은 상심실성 박동입니다.**

기준 모델의 class별 F1을 재집계했습니다.

| Class | Test 개수 | Patch 32 | Patch 16 | Patch 8 | 32→8 변화 |
|---|---:|---:|---:|---:|---:|
| 정상 계열 | 27,176 | 99.18% | 99.04% | 98.90% | −0.28 %p |
| 상심실성 ectopic beat | 833 | 84.25% | 80.71% | 77.81% | **−6.45 %p** |
| 심실성 ectopic beat | 2,171 | 95.92% | 95.40% | 95.00% | −0.92 %p |
| 정상·심실성 융합 beat | 241 | 80.54% | 77.77% | 78.38% | **−2.17 %p** |
| Paced·기타·분류불가 | 2,412 | 98.67% | 98.48% | 98.31% | −0.36 %p |

Macro-F1은 class별 F1의 단순평균이므로, 상심실성 class의 기여는

\[
-6.4464/5=-1.2893\ \text{%p}
\]

입니다. 전체 하락의 **63.4%**이며, 융합 class까지 합하면 **84.7%**입니다. 다만 융합 class는 patch 16→8에서 회복하므로 모든 class가 token 수에 따라 단조롭게 나빠지는 것은 아닙니다.

저장 stdout의 마지막 `[CONFUSION]`에서도 정상 계열과 상심실성 class의 양방향 혼동이 증가합니다. 세 seed 평균 오류 개수는 다음과 같습니다.

- 상심실성 → 정상 계열: **146.3 → 178.3 → 190.0개**
- 정상 계열 → 상심실성: **92.7 → 112.3 → 150.0개**

근거: `classification/log/flif-v1-mitbih-{rd,nswap}/mitbih_rd_pop_lif_memd_*.stdout`의 마지막 `[CONFUSION]`, 위 raw 파일의 `f1_0`부터 `f1_4`. 이 결과는 **어떤 구별이 어려워졌는지** 보여주지만, 특정 QRS 부분이 원인임을 직접 증명하지는 않습니다.

**가설 6: Neocortex보다 공통 부분의 문제 — 지지되지만, Neocortex의 기여를 완전히 배제할 수는 없습니다.**

기준 모델의 Spikformer 대비 우위는 실제로 **+0.513 → +0.766 → +1.369 %p**로 커집니다. Neocortex 없는 모델도 더 크게 하락하므로, Neocortex만으로 전체 하락을 설명할 수 없습니다.

추가 근거도 일관됩니다.

- Neocortex의 사용되는 첫 memory layer 발화율은 **5.18 → 8.35 → 10.85%**로 증가합니다.
- 해당 layer의 완전 침묵 channel은 **36.3 → 19.3 → 9.2%**로 감소합니다.
- 마지막 memory layer의 **spike 출력은 membrane query 경로에서 사용되지 않습니다.** 그 발화율만 보고 분류 기여를 판단하면 안 됩니다.
- Patch 32 재학습 대조에서 기억 없는 모델은 **91.360%**, 순서를 섞어 학습한 모델은 **91.040%**로 기준 91.713%보다 낮습니다. [Neocortex 발화·개입 결과](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-neofire.md), [재학습 대조 raw.txt](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-ctl/raw.txt)

Neuron을 바꿔도 patch 16→8에서 f-LIF α0.7은 **89.99→88.87%**, memory+f-LIF는 **89.88→87.23%**로 하락합니다. 이는 공통 tokenization·분류 경로 문제를 추가로 지지합니다.

다만 기준 모델과 Spikformer는 query 표현 등도 다르므로, 둘의 점수 차이를 순수한 “memory의 인과효과”로 해석해서는 안 됩니다.

**가설 7: energy 증가 — 지지되지만, 정확한 선형 비례나 전체 에너지 측정은 아닙니다.**

| 기준 모델 | Synaptic energy, 세 seed 평균 | 뉴런 update 비용을 더한 추정치 |
|---|---:|---:|
| Patch 32 | 7.86 μJ | 10.23 μJ |
| Patch 16 | 13.44 μJ | 18.38 μJ |
| Patch 8 | 24.56 μJ | 34.44 μJ |

질문의 **7.7→13.4→24.9 μJ**는 seed 42의 **7.71→13.35→24.93 μJ**에 해당합니다.

Synaptic energy는 기본적으로

\[
E=0.9\text{ pJ}\times AC+4.6\text{ pJ}\times MAC
\]

의 연산량 기반 추정입니다. Token은 4.18배, 평균 synaptic energy는 **3.125배**입니다. Patch projection의 입력 폭과 발화율도 함께 변하므로 정확히 비례하지 않습니다.

또한 **이 synaptic 집계는 attention의 \(QK^\top\), \(AV\)를 누락**합니다. 저장소에도 별도 집계 필요성이 명시되어 있습니다. Attention pair 수는 **121→529→2,116**, 즉 patch 32→8에서 **17.49배**입니다. 따라서 위 숫자를 전체 연산 또는 실제 GPU 에너지로 읽으면 안 됩니다. [energy.py](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/energy.py:1), [attn_ops.py](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/attn_ops.py:1)

추가로 확인한 원인 후보 중에서는 **기존 zero padding, 위치 정보 부재, 시간 단위 변화**가 중요합니다.

| 추가 요인 | 확인 결과와 해석 |
|---|---|
| 모델이 덧붙이는 끝 padding | 기본 경로는 stride만큼 replication padding합니다. 실제 patch에 소비되는 추가 sample은 **5 / 5 / 1개**이고, 전체 patch 원소 대비 **1.42 / 1.36 / 0.27%**입니다. 작은 patch에서 이 padding이 더 많아져 성능이 떨어진다는 설명은 반증됩니다. |
| 데이터에 이미 들어 있는 zero padding | Test의 trailing zero 평균은 **75.49 sample**, 마지막 nonzero 위치의 중앙값은 **108 sample**입니다. 완전한 zero token 비율은 **32.63 / 37.54 / 38.61%**, beat당 개수는 **3.59 / 8.63 / 17.76개**입니다. 추가 end padding보다 훨씬 큰 요인입니다. |
| BatchNorm | Token을 통계 축에 포함합니다. 작은 patch에서 zero token 비중과 local waveform 분포가 달라지므로 BN 통계도 영향을 받을 수 있습니다. 그러나 BN mismatch가 하락을 일으켰다는 직접 측정은 없습니다. |
| `T_h=4` | 같은 patch 배열을 4회 반복합니다. Token이 늘어도 hippocampus의 반복 횟수나 block 깊이는 늘지 않습니다. |
| Neocortex의 시간 단위 | Token을 순서대로 처리하며 branch time constant는 4, 8, 16, 32 step으로 고정입니다. Stride 16→4에서 한 step의 실제 시간은 **128→32 ms**가 됩니다. 같은 time constant의 물리적 기억 범위가 짧아지는 효과가 있습니다. 다만 Spikformer 하락은 설명하지 못합니다. |
| Batch당 연산과 update 수 | Batch 512와 데이터 수가 같아 **150 update/epoch, 총 4,500 update**는 동일합니다. 연산이 늘었다고 optimizer update가 줄지는 않습니다. 대신 더 긴 token 배열을 같은 schedule로 학습합니다. |
| Parameter 수 | 기준 모델은 **1,083,264→1,064,832→1,055,616개**로 오히려 감소합니다. Mean head의 크기는 그대로입니다. Token 증가에 따른 head parameter 폭증은 없습니다. |

Padding 통계는 [원본 CSV 디렉터리](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_base/classification/ECG/data)의 두 파일을 읽고, 코드와 같은 replication padding·sliding window를 적용한 뒤 `all(patch == 0)`을 평균한 값입니다. Token 수 계산은

\[
N=\left\lfloor\frac{187-P}{S}\right\rfloor+2
\]

입니다. [model.py의 tokenization](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/model.py:650)

Zero token을 무조건 제거하는 것도 성급합니다. 유효 beat 길이가 class와 관련될 수 있고, Neocortex는 zero 입력 구간에서도 이전 정보를 유지할 수 있기 때문입니다.

현재 우선순위를 매기면 다음 두 설명입니다.

1. **Local morphology를 짧게 나누는 변화가, 순서 정보와 feature 결합이 제한된 분류 구조에 불리하다.** 위치 정보 없는 Spikformer가 더 크게 하락하고, 순서를 제공하는 Neocortex의 상대 이득이 커지는 현상과 맞습니다.
2. **Token 증가에 따른 attention 합산·발화·gradient 조건 변화에 동일한 학습 설정이 충분히 대응하지 못한다.** Train CE 상승과 attention 발화 변화가 근거입니다. 전반적 saturation이나 단순 head overfitting까지 확인된 것은 아닙니다.

이를 구분할 최소 실험은 **기준 모델에서 4조건 × 3 seed = 12 training run**을 권합니다. 아래는 모두 **미실행 제안**입니다.

| 조건 | 변경 | 구분하려는 원인 |
|---|---|---|
| 기준 | Patch 32 / stride 16 | 동일 split의 기준점 |
| 작은 patch | Patch 8 / stride 4 | 동일 split에서 하락 재확인 |
| 작은 patch + attention 보정 | `attn_lif` 직전 합산값에 **11/46** 곱하기 | Token 수에 따른 attention gain |
| 넓은 context, token 수 유지 | 동일한 46개 anchor에서 **32-sample context**를 읽는 embedding | Token 수와 local receptive field 분리 |

마지막 조건은 단순 `PATCH=32 STRIDE=4`가 아닙니다. 그 설정은 40 token이므로, **46개 anchor와 경계 padding 규칙을 명시한 tokenization**이 필요합니다.

새 실험은 training CSV에서 고정 stratified validation을 만들고, 모든 조건에 동일하게 적용해야 합니다. 기존 test 곡선은 validation으로 재사용하지 않습니다. 사전 판정은 다음처럼 단순하게 둘 수 있습니다.

- 작은 patch 대비 validation macro-F1 **평균 +0.5 %p 이상**, **3 seed 모두 개선**이면 해당 개입을 지지.
- 넓은 context 조건만 회복하면 local representation 설명을 우선.
- Attention 보정만 회복하면 attention gain 설명을 우선.
- 동시에 `attn_lif` 입력의 분포·threshold 초과율·class별 F1을 기록해 개선 경로를 확인.
- 둘 다 회복하지 못하면 optimization을 분리해 **lr 0.0025·30 epoch**, **lr 0.01·90 epoch**를 각각 3 seed로 추가: **6 run**. 한 번에 lr과 epoch를 함께 바꾸지 않습니다.

이 기준은 실무적인 효과 판정이며, 3 seed만으로 통계적 인과 확정을 주장하는 기준은 아닙니다.

문헌에서는 다음 범위까지 확인했습니다.

- **PatchTST, “A Time Series is Worth 64 Words”**, Appendix A.4.1: look-back 336, prediction 96, stride=patch인 ablation에서 patch length를 바꿉니다. 저자들은 성능 변화가 비교적 작고, 큰 patch가 전반적으로 성능·계산량에 유리하며 적정 크기는 dataset에 의존한다고 설명합니다. **“작을수록 항상 좋다”는 근거가 아니며**, forecasting·softmax attention·flatten head이므로 현재 분류 구조에 그대로 적용할 수 없습니다. [원문](https://arxiv.org/pdf/2211.14730)
- **Wang et al., “A Task-Generic High-Performance Unsupervised Pre-Training Framework for ECG”**, IEEE Sensors Journal, 2024: IEEE 원문 검색 인덱스의 ablation 본문에서 arrhythmia classification accuracy가 **patch 2의 93.8%보다 patch 32의 95.6%가 높다**는 내용을 확인했습니다. 480-sample segment, masked pretraining, inter-patient 평가라 현재 실험과 조건이 다릅니다. PDF 직접 열기는 실패했으므로 본문에 명시된 수치까지만 인용합니다. [원문 Fig. 10 부근](https://ieeexplore.ieee.org/ielx7/7361/4427201/10541906.pdf#page=8)
- **동일한 187-sample·125 Hz·현재 split·macro-F1 조건에서 patch 8/16/32를 비교한 외부 논문은 확인 못 함**입니다. 현재 저장소의 하락 원인을 확정하는 근거는 위의 분리 실험에서 얻어야 합니다.