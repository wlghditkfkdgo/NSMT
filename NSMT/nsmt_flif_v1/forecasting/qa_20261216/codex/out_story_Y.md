# Contribution 논의 5차 — 감사 결과

## 1. 동의하지 않는 곳

**사용자가 정한 Introduction의 큰 흐름은 유지하는 것이 좋겠습니다.** 다만 논문의 중심 novelty는 그 흐름의 출발점보다 마지막 단계에서 만들어집니다.

제가 가장 강조할 질문은 다음입니다.

> **Can the same patch generate different attention queries depending on what came before it?**

이 질문은 사용자가 강조하는 *neuronal dynamics → temporal information → multi-timescale integration → attention*을 모두 관통하면서, 현재 실험으로도 상당 부분 답할 수 있습니다.

먼저 동의하지 않는 해석부터 정리합니다.

| 쟁점 | 감사 판정 |
|---|---|
| 데이터 시간과 뉴런 시간을 정렬하는 것이 주요 novelty다 | **동의하지 않습니다.** 정렬 원리뿐 아니라 시계열 spiking Transformer에서의 적용에도 선례가 있습니다. |
| Population LIF가 하나의 patch를 여러 해상도로 학습한다 | **표현을 수정해야 합니다.** 현재 구조는 동일한 patch 입력에 대해 서로 다른 속도로 감쇠하는 과거 정보를 형성합니다. Patch 자체의 시간 해상도는 같습니다. |
| Population LIF가 spikeDE의 fractional memory를 근사한다 | **현재 설정에서는 지지하기 어렵습니다.** 유한 지수합이라는 수학적 관계는 정확하지만, 실제 근사 오차가 큽니다. |
| SpikF synchronization을 적용하려면 기존 비교를 전부 다시 해야 한다 | **과도합니다.** Recipe 자체의 효과는 일부 arm으로 선별할 수 있습니다. 새 recipe로 주장하려는 비교에만 동일하게 적용하면 됩니다. |
| SpikF에서 0.5–0.9% 개선이므로 우리 판정 기준에도 미달할 가능성이 높다 | **근거가 부족합니다.** 서로 다른 decoder, dataset 및 지표 사이에 효과 크기를 직접 이전할 수 없습니다. |
| Synchronization은 추론 energy를 바꾸지 않는다 | **구조적 연산량에 한정하면 맞습니다.** 재학습 후 발화율 기반 추정 energy까지 같다는 보장은 없습니다. |
| Direct membrane query의 novelty를 막전위를 attention에 사용한 것으로 강조한다 | **범위가 너무 넓습니다.** 이번 검색에서 특히 중요한 반례인 SEDformer를 확인했습니다. |
| Accuracy 주장을 mechanism과 efficiency로 대체하면 novelty 문제가 해결된다 | **부분적으로만 동의합니다.** Mechanism의 구체성이 중요하고, efficiency는 비교 대상에 따라 귀속을 제한해야 합니다. |

이번 감사에서 가장 중요한 문헌 발견은 **SEDformer, SpikeLite, PMSN**입니다. 세 연구가 기존 novelty 후보의 범위를 상당히 좁힙니다.

반면, 세 연구를 고려해도 **별도의 token-stepped population dynamics가 형성한 pre-reset soma membrane을 반복 spiking attention의 query로 직접 사용하는 구조**는 여전히 구체적인 차별점으로 남습니다.

### 감사 범위

지정된 Git commit `1561e94f5491e22f832f78f68b98740f5efd9506`의 다음 자료를 기준으로 확인했습니다.

- `PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md` v0.3.30
- `docs/MODI_PROJECT_LOG.md`의 관련 실험 및 12월 16일 결과
- `NSMT/nsmt_flif_v1/classification/`의 실제 모델, 뉴런, attention, 학습 코드
- qa15–qa17 결과 요약 및 제공된 감사·수학 자료
- 공개 논문 원문과 공식 GitHub 구현

파일 생성·수정·append, 학습 및 checkpoint 추론은 하지 않았습니다. 아래에 추가한 수학적 계산은 모델 가중치를 사용하지 않은 해석적 계산입니다.

이하 **NSMT**는 *Neuro-Inspired Spiking Memory Transformer*, **SNN**은 *Spiking Neural Network*, **LIF**는 *Leaky Integrate-and-Fire*, **BN**은 *Batch Normalization*입니다. **ETT**는 *Electricity Transformer Temperature*이며, H96과 H720은 각각 예측 길이 96과 720을 뜻합니다.

---

# 2. 질문 1 — SpikF temporal synchronization만 가져오기

## 1a. 원문과 공식 코드 확인

### 결론

사용자의 이해는 대체로 정확합니다. 다만 **같은 target과 같은 decoder를 사용한다는 것과 각 step의 출력이 같다는 것은 구분해야 합니다.**

[SpikF — Wu et al., ICML 2025](https://proceedings.mlr.press/v267/wu25m.html)의 [§3.5 및 Eq. 13–14](https://openreview.net/pdf?id=5jlvLwoO1n#page=5)는 다음 방식입니다.

\[
\mathcal L_{\mathrm{sync}}
=
\frac{1}{T_s}
\sum_{k=1}^{T_s}
\left\|f_\theta(S_k)-Y\right\|_1
\]

\[
\hat Y
=
\frac{1}{T_s}
\sum_{k=1}^{T_s}f_\theta(S_k)
\]

여기서 \(T_s\)는 spiking simulation step 수이고, 모든 step에서 동일한 미래 시계열 \(Y\) 전체를 예측합니다.

공식 release `041e3980ac770c2f5465674b2975f05dddf3a2ca`의 구현도 확인했습니다.

- [공식 SpikF.py](https://raw.githubusercontent.com/WWJ-creator/SpikF/041e3980ac770c2f5465674b2975f05dddf3a2ca/models/SpikF.py)
- [공식 exp_ETT.py](https://raw.githubusercontent.com/WWJ-creator/SpikF/041e3980ac770c2f5465674b2975f05dddf3a2ca/exp/exp_ETT.py)
- [공식 실행 설정 run_long.py](https://raw.githubusercontent.com/WWJ-creator/SpikF/main/run_long.py)

| 부분 | 실제 구현 | 판정 |
|---|---|---|
| 입력 | Linear로 변환한 patch 배열 전체를 T회 반복 | 맞음 |
| Decoder | Flatten → Linear → BN → GELU → Linear | 맞음 |
| Decoder parameter | 모든 simulation step이 공유 | 맞음 |
| 학습 target | `true.repeat(self.args.T, 1, 1, 1)` | 맞음 |
| 학습 loss | 기본 MAE에 대응하는 `nn.L1Loss()` | 맞음 |
| Validation 및 test | `pred.mean(dim=0)` 이후 평가 | 맞음 |
| BN | `[T × B, D, hidden_dim]`에서 `BatchNorm1d(D)` | 맞음 |

ETT에서 \(D=7\), 기본 hidden dimension은 720입니다. 따라서 학습 시 decoder BN은 변수별로 \(T\times B\times720\)개 값에 걸쳐 통계를 계산합니다.

이는 각 step의 예측에 별도의 손실을 부여하면서도 학습 중에는 BN 통계를 통해 step들이 결합된다는 뜻입니다. 우리 모델에 loss만 가져오면 이 decoder 내부 결합은 생기지 않습니다.

추가로 공식 학습 코드 235–250행에서 100번째 iteration마다 출력하는 `if`와 `loss.backward()`가 들어 있는 `else`가 연결되어 있습니다. 공개 코드 그대로라면 해당 iteration에는 optimizer update가 생략됩니다. 이 부분까지 복제할 이유는 없습니다. 실제 논문 실험에도 동일하게 적용됐는지는 **확인 못 함**입니다.

### Ablation 수치

[본문의 ablation 설명](https://openreview.net/pdf?id=5jlvLwoO1n#page=8)과 [Appendix Table 8](https://openreview.net/pdf?id=5jlvLwoO1n#page=20)을 확인했습니다.

| Dataset | Original MSE | w/o synchronization MSE | 도입에 따른 상대 변화 |
|---|---:|---:|---:|
| ETTh1 | 0.440 | 0.444 | −0.90% |
| ETTm1 | 0.388 | 0.391 | −0.77% |
| Weather | 0.245 | 0.246 | −0.41% |

MSE는 *Mean Squared Error*, MAE는 *Mean Absolute Error*입니다.

논문 본문이 설명한 0.5%와 ETTh1 MSE의 0.90%는 구분해야 합니다. ETTh1 MAE는 0.430에서 0.428로 약 0.47% 개선됩니다.

개별 horizon에서는 차이가 더 큽니다.

- ETTh1 H336 MSE는 0.483 → 0.473으로 약 2.07% 개선됩니다.
- Weather H336 MSE는 0.265 → 0.266으로 오히려 악화됩니다.

따라서 synchronization이 소폭 개선을 보였다는 요약은 적절합니다. 그러나 이 표를 근거로 우리 모델의 예상 개선 폭을 0.5–0.9%로 설정하는 것은 권하지 않습니다.

특히 `w/o` 조건이 decoder의 다른 부분을 완전히 고정한 채 loss reduction만 바꿨는지는 **확인 못 함**입니다.

---

## 1b. 우리 모델에서의 동등성과 차이

### ① ETT forecasting

실제 경로를 확인했습니다.

- `classification/forecast_wrap.py:254–300`
- `classification/train_forecast.py:113`

기준 모델의 최종 hippocampus 출력은 다음과 같습니다.

\[
X\in\mathbb R^{T_h\times B'\times N\times D},
\qquad T_h=4
\]

기존 학습 방식은

\[
\hat y
=
W\,D_p\left(
\operatorname{Flatten}\left(
\frac14\sum_{k=1}^{4}X_k
\right)\right)+b
\]

입니다. \(D_p\)는 dropout이고 \(p=0.1\)입니다. 이후 모든 step에 공통인 입력 시계열의 평균과 표준편차를 사용해 역정규화합니다.

평가 시에는

\[
W\left(\frac14\sum_k x_k\right)+b
=
\frac14\sum_k(Wx_k+b)
\]

이므로 사용자의 동등성 분석이 맞습니다. Flatten과 역정규화까지 포함해 성립합니다.

**학습에서도 동일한 dropout mask를 공유하면 해당 동등성을 유지할 수 있습니다.**

권장하는 실험 구현은 다음과 같습니다.

```python
# X: [T_h, B*C, N, D]
f = X.flatten(-2, -1)

# One dropout mask shared across simulation steps
mask = dropout(torch.ones_like(f[0]))
pred_step = head(f * mask.unsqueeze(0))

# Apply the original inverse normalization to each step
loss = mean_step_l1(pred_step, target)
```

실제 구현에서는 기존 channel reshape와 역정규화를 그대로 보존해야 합니다.

각 step에 독립적인 dropout mask를 적용하면 stochastic regularization까지 함께 달라집니다. 순수한 synchronization ablation에서는 공유 mask가 적절합니다.

### ② L1 loss에서 정확히 무엇이 바뀌는가

사용자가 제시한 Jensen inequality는 맞습니다.

\[
\frac{1}{T_h}\sum_k|\hat y_k-y|
\ge
\left|\frac{1}{T_h}\sum_k\hat y_k-y\right|.
\]

다만 L1의 경우 이를 일반적인 *step disagreement penalty*로 설명하면 부정확합니다.

\(e_k=\hat y_k-y\)라고 하면,

\[
\Delta_{\mathrm{L1}}
=
\frac1{T_h}\sum_k|e_k|-|\bar e|
\]

입니다.

| Step별 오차 | 기존 loss | Synchronization loss |
|---|---:|---:|
| \(1,2,3,4\) | 2.5 | 2.5 |
| \(0,0,0,10\) | 2.5 | 2.5 |
| \(-2,-1,1,2\) | 0 | 1.5 |

오차가 같은 방향이면 step 간 분산이 커도 추가 벌점이 없습니다.

따라서 L1에서 더 정확한 해석은 다음입니다.

> **Stepwise supervision discourages cancellation between overestimation and underestimation across simulation steps.**

반면 MSE에서는 사용자의 분산 분해가 정확히 성립합니다.

\[
\frac1T\sum_k\|\hat y_k-y\|^2
=
\|\bar y-y\|^2+
\frac1T\sum_k\|\hat y_k-\bar y\|^2.
\]

우리 모델은 L1으로 학습하므로 MSE의 분산 정규화 해석을 그대로 사용하면 안 됩니다.

### ③ IAND residual에서 놓치기 쉬운 점

`classification/model.py:398–414`에서 실제 hippocampus residual은 다음 형태입니다.

\[
x\leftarrow x\odot(1-f(x)).
\]

이하 IAND는 이 *inverted-AND residual*을 뜻합니다.

동등성이 성립하는 위치는 **모든 attention, IAND, LIF 연산이 끝난 최종 출력과 선형 head 사이**입니다.

다음 두 계산은 일반적으로 다릅니다.

\[
\operatorname{mean}_k[x_k(1-f(x_k))]
\]

\[
\bar x(1-f(\bar x)).
\]

그러므로 head 앞에서 평균 위치를 이동하는 것은 가능하지만, hippocampus 내부로 평균을 옮기면 모델이 달라집니다.

또한 hippocampus의 첫 simulation step에서도 이미 전체 patch 집합을 입력받습니다. 첫 step의 불완전한 예측이 발생한다면 새로운 데이터가 아직 들어오지 않아서라기보다 내부 발화와 상태 형성이 충분히 진행되지 않았기 때문일 수 있습니다.

Synchronization은 이러한 초기 step의 표현에도 독립적인 예측 압력을 가합니다. 이것이 이득일지 손해인지는 현재 근거로 판단할 수 없습니다.

### ④ MIT-BIH classification

`classification/model.py:1334–1344,1708–1735`와 `classification/train.py:255–258`을 확인했습니다.

현재 모델은 이미 step별 head를 사용합니다.

\[
z_k=W\operatorname{Pool}(X_k)+b
\]

\[
\mathcal L_{\mathrm{old}}=
\operatorname{CE}(\bar z,y).
\]

여기서 CE는 *Cross-Entropy*입니다.

Synchronization을 적용하면

\[
\mathcal L_{\mathrm{step}}=
\frac14\sum_k\operatorname{CE}(z_k,y)
\]

가 됩니다.

분류에서는 추가적인 사실이 있습니다. \(p_k=\operatorname{softmax}(z_k)\), \(p_*=\operatorname{softmax}(\bar z)\)라 하면 표본별로

\[
\mathcal L_{\mathrm{step}}-\mathcal L_{\mathrm{old}}
=
\frac14\sum_k
D_{\mathrm{KL}}(p_*\Vert p_k)
\]

가 정확히 성립합니다. \(D_{\mathrm{KL}}\)은 *Kullback–Leibler divergence*입니다.

즉 분류에서 이 변경은 step별 예측분포의 불일치에 벌점을 부여하는 것으로 해석할 수 있습니다.

구현상 주의할 부분은 두 가지입니다.

- 기준 MIT-BIH는 head dropout이 없습니다.
- 기존 학습은 class-weighted CE입니다. Step별 손실에도 동일한 class weight와 reduction 분모를 유지해야 합니다.

그리고 이 방식은 [Deng et al., Temporal Efficient Training, ICLR 2022, Eq. 9](https://arxiv.org/pdf/2202.11946#page=4)의 핵심 CE 항과 같습니다. 해당 연구의 추가 MSE 정규화까지 적용해야 할 이유는 없습니다.

### ⑤ 비용

| 항목 | ETT | MIT-BIH |
|---|---|---|
| Parameter 수 | 동일 | 동일 |
| 학습 head 연산 | 약 4배 | 이미 step별 적용 |
| 학습 loss 계산 | 증가 | 증가 |
| 추론 계산 구조 | 기존 유지 가능 | 기존 유지 |
| 재학습 후 발화율 | 미확인 | 미확인 |
| 재학습 후 추정 synaptic energy | 재측정 필요 | 재측정 필요 |

특히 N28에서는 head regularization만 바꿔도 hippocampus 발화율과 추정 energy가 크게 달라졌습니다. Synchronization도 같은 방향으로 변한다는 의미는 아니지만, energy가 불변이라고 가정할 수 없다는 직접적인 선례입니다.

---

## 1c. Introduction 이야기와 연결할 가치가 있는가

사용자가 제시한 해석은 **설계 동기로는 타당하고, novelty로는 약합니다.**

시간축을 구분하면 다음과 같습니다.

| 시간축 | 의미 | 입력의 변화 |
|---|---|---|
| Neocortex token time \(t\) | 관측된 patch의 시간적 진행 | 새로운 patch 입력 |
| Hippocampus simulation time \(k\) | 같은 관측 창에 대한 반복적인 spike processing | 동일한 patch 집합 |
| Forecast horizon \(h\) | 앞으로 예측할 미래 시간 | Target의 시간축 |

NSMT의 큰 이야기는 첫 번째와 두 번째 시간축을 구분하는 것입니다.

Synchronization은 두 번째와 세 번째 시간축에 관한 학습 방법입니다. 따라서 두 설계가 양립할 수 있습니다.

본문에 쓴다면 이 정도가 적절합니다.

> Because each hippocampal simulation step processes the same observation window, we supervise all steps against the same prediction target.

그러나 다음 해석까지 확대하는 것은 권하지 않습니다.

> Temporal synchronization ensures that temporal information is learned exclusively by the Neocortex.

Hippocampus 내부의 LIF에도 시간적 동역학이 존재합니다. 동일한 target을 부여한다고 그 동역학이 시간 정보를 사용하지 못하게 되는 것은 아닙니다.

**기존 forward architecture만으로 이미 시간축의 역할 분리가 명확합니다.** Synchronization을 넣어야 Introduction의 논리가 완성되는 관계는 아닙니다.

---

## 1d. 최종 권고

**현재는 채택하지 않겠습니다.** 우선순위는 homogeneous-timescale 대조보다 낮습니다.

다만 실험한다면 사용자의 제안보다 조금 더 단계적으로 진행하겠습니다.

### 1단계 — Recipe 효과 선별

기존 full model을 F라고 하겠습니다.

| 조건 | 신규 학습 수 |
|---|---:|
| F, ETT 4칸 × 3 seed | 12 |
| F, MIT-BIH 11 token, bias off × 3 seed | 3 |
| 합계 | **15 run** |

ETT는 기존 N19와 맞춘 ETTh1 / ETTm1 × H96 / H720을 권합니다. 기존 baseline을 재사용할 수 있도록 나머지 설정을 완전히 고정합니다.

제안하는 선별 기준은 다음과 같습니다.

- ETT는 쌍별 MSE 상대 변화 평균 \(R\le-1\%\), 12쌍 중 8쌍 이상 개선.
- MIT-BIH는 macro-F1 평균 +0.5%p 이상, 3쌍 중 2쌍 이상 개선.
- 기존 채택 기준인 MSE·MAE 개선량 및 추정 energy 제한도 별도로 확인.
- Validation과 test 모두 기존의 step 평균 예측으로 평가.
- ETT는 공유 dropout mask 사용.
- Step별 loss와 평균 예측 loss의 차이도 함께 기록.

### 2단계 — 구조와 recipe의 상호작용

1단계가 통과하면 같은 15개 조건을 저장소의 spikeDE LIF 기반 Spikformer-style baseline인 **D = Spikformer(DE)** 에 적용합니다.

총 신규 학습은 30 run입니다.

확인할 핵심은

\[
(F_{\mathrm{sync}}-F_{\mathrm{base}})
-
(D_{\mathrm{sync}}-D_{\mathrm{base}})
\]

입니다. 지표의 방향은 과제별로 통일해야 합니다.

두 모델이 비슷하게 개선되면 일반적인 training recipe입니다. F에서 특별히 더 개선된다면 구조와 recipe의 상호작용을 추가로 검토할 가치가 있습니다.

기존 N01–N60은 기존 설정의 근거로 보존하면 됩니다. 새 recipe를 논문 최종 설정으로 채택하는 시점에 해당 설정으로 제시할 핵심 대조군을 다시 맞추면 됩니다.

---

# 3. 질문 2a — Introduction 단계별 선행 연구와 novelty

아래의 강도는 **관련 연구 대비 구조적 차별성**에 대한 평가입니다. 실험에서 성능 우위가 입증되었다는 등급은 아닙니다.

## 3.1. 단계별 novelty 지도

| 단계 | 가장 가까운 선행 연구 | 우리와의 차이 | Novelty 강도 | 근거 |
|---|---|---|---|---|
| Time-series temporal dependencies | [Temporal Fusion Transformer](https://arxiv.org/abs/1912.09363), [Pathformer](https://arxiv.org/abs/2402.05956) | 연구의 출발점 | 하 | — |
| Intrinsic neuronal dynamics | [Adaptive LIF, Bellec et al.](https://arxiv.org/pdf/1803.09574), [PLIF](https://arxiv.org/abs/2007.05785) | 내재적 상태를 patch representation에 활용 | 하 | N22, N34, N42 |
| Data-time / neuron-time alignment | [SeqSNN, ICML 2024 §3.2–3.4](https://arxiv.org/pdf/2402.01533), [TS-LIF, ICLR 2025](https://arxiv.org/html/2503.05108v1) | 별도 경로에서 patch별 1회 갱신 | 하 | N19–22, N53, N57 |
| One update per sequence element | [SpikeGPT](https://arxiv.org/pdf/2302.13939), [P-SpikeSSM](https://arxiv.org/pdf/2406.02923), [Neuromorphic Sequential Arena](https://arxiv.org/pdf/2505.22035#page=5) | 시계열 patch recurrence와 반복 spiking attention의 병존 | 하 | N53, N57 |
| Repeated spiking simulation | [Spikformer §3.2](https://arxiv.org/pdf/2209.15425#page=4), [SpikF](https://proceedings.mlr.press/v267/wu25m.html) | 반복은 hippocampus에 남겨 두고 Neocortex는 token을 따라 진행 | 하 | N53, N57 |
| Two uses of spiking time | [SpikeLite §3](https://arxiv.org/html/2609.35097v1), [SpikeSTAG v1](https://arxiv.org/html/2508.02069v1) | Token별 membrane trajectory를 유지하면서 병렬 attention의 query로 공급 | 중 | N44, N48, N57 |
| Multi-timescale neuronal integration | [DH-SNN](https://github.com/eva1801/DH-SNN), [TC-LIF](https://arxiv.org/abs/2308.13250), [PMSN](https://arxiv.org/html/2408.14917v1), [LT-Gate](https://arxiv.org/html/2510.12843v1) | 동일 전류, 고정된 4개 decay, non-resetting branches, resetting soma | 하 | N11, N12, N44, N49 |
| Multiple history horizons at a fixed patch size | [SpikeLite](https://arxiv.org/html/2609.35097v1), [Pathformer](https://arxiv.org/abs/2402.05956), [MTST](https://proceedings.mlr.press/v238/zhang24l.html) | Patch 크기를 고정하고 neuronal integration의 시간척도를 다르게 함 | 중 | N44, N49, N52, N55 |
| Fractional-memory motivation | [Ge et al., ICLR 2026](https://arxiv.org/html/2507.16937v3), [McLean](https://arxiv.org/abs/1606.00123) | 유한 개의 integer-order exponential traces | 하 | N11, N12, N49 및 수학 검토 |
| History-conditioned attention | [DA-RNN](https://arxiv.org/pdf/1704.02971#page=2), [TIM](https://arxiv.org/pdf/2401.11687#page=4), [LRF-Dyn](https://arxiv.org/html/2603.19290v1) | Token recurrence가 만든 막전위를 query에 직접 사용 | 중 | N45, N48, N50 |
| Membrane-based attention | [SEDformer §4.3.1](https://arxiv.org/pdf/2602.02230#page=5), [Spike-driven Transformer](https://arxiv.org/pdf/2307.01694#page=5), [Guo et al.](https://arxiv.org/pdf/2503.00226) | 별도 recurrent pathway의 pre-reset membrane → BN → Q, spike K/V | 중 | N10, N48, N50, N58, N59 |
| Explicit positional encoding의 대안 | [CPG-PE](https://arxiv.org/pdf/2405.14362#page=7), [Gray-PE / Log-PE](https://arxiv.org/pdf/2501.16745#page=6), [SpikeSCR](https://arxiv.org/pdf/2412.12858#page=7) | 외부 위치 신호 없이도 과거가 해독되는 경로와 bias 의존성 관측 | 중 — 관찰 한정 | N34, N42, N45–47, N57–58 |
| **NSMT의 전체 연결** | **SEDformer + SpikeLite + PMSN + 기존 NSMT** | **Patch-wise state → heterogeneous traces → pre-reset membrane → shared query for repeated spike attention** | **중 — 가장 강한 후보** | **N22, N34, N42, N48, N50, N57–59** |

현 단계에서는 독립적으로 **상**을 줄 요소가 없습니다. 다만 마지막 조합에 대해 시간척도의 기능적 역할까지 입증하면 논문의 전체 novelty 평가는 높아질 수 있습니다.

---

## 3.2. Token-wise neuronal state update는 어디까지 새로운가

### SeqSNN과 iSpikformer

[Lv et al., ICML 2024](https://arxiv.org/pdf/2402.01533)는 이미 *temporal alignment*를 명시적인 연구 문제로 다룹니다.

\[
\Delta T=T_s\Delta t
\]

하나의 데이터 시간 간격을 여러 SNN step으로 나누고, Spike-RNN에서는 membrane potential을 데이터 시간 사이에 유지합니다.

한편 해당 연구의 iSpikformer는 iTransformer를 기반으로 하며 변수별 시계열을 token으로 구성합니다. 주된 attention 관계는 channel 간 관계입니다.

따라서 NSMT와의 차이를 다음처럼 쓰는 것은 가능합니다.

> We advance the recurrent neuronal state once per chronological patch and preserve a separate simulation axis for spiking attention over patch tokens.

하지만 *aligning neuronal time with time-series data*를 최초로 제안했다고 쓰기에는 선례가 분명합니다.

### TS-LIF는 특히 조심해야 합니다

[Temporal Segment LIF, ICLR 2025](https://arxiv.org/html/2503.05108v1)는 multi-compartment neuron을 Transformer까지 적용합니다.

- Appendix A.3은 SNN timestep과 history length를 맞춘다고 설명합니다.
- Appendix A.12는 데이터 시간 간격을 \(T_s\)개의 세부 구간으로 나누는 temporal alignment를 설명합니다.
- [공식 Electricity 설정](https://github.com/kkking-kk/TS-LIF/blob/main/TS-LIF/exp/forecast/ispikformer/ispikformer_electricity.yml)은 `window=168`, `num_steps=4`입니다.
- [공식 iSpikformer 구현](https://github.com/kkking-kk/TS-LIF/blob/main/TS-LIF/SeqSNN/network/snn/ispikformer.py)은 별도의 spike encoder 및 변수 token embedding을 사용합니다.

따라서 TS-LIF가 NSMT와 정확히 같은 patch별 1:1 갱신을 구현했다는 결론은 내릴 수 없습니다.

그러나 time alignment와 multi-compartment spiking Transformer를 결합한다는 넓은 주장은 이미 선점되어 있습니다.

### Recurrent SNN과 SpikeGPT

[SpikeGPT](https://arxiv.org/pdf/2302.13939)는 언어 sequence의 진행을 SNN의 시간축으로 이용하고, recurrent RWKV 구조를 사용합니다.

[Neuromorphic Sequential Arena, NSA](https://arxiv.org/pdf/2505.22035#page=5)는 비교를 위해 Spike-Driven Transformer를 포함한 모델의 입력 반복 수를 1로 설정했습니다.

따라서 다음 표현은 피해야 합니다.

> We are the first to process each sequence token with a single neuronal time step.

### 이번에 중요하게 발견한 SpikeLite

[SpikeLite, arXiv 2026](https://arxiv.org/html/2609.35097v1)는 NSMT의 이야기와 상당히 가깝습니다.

원래 관측 시간축에서 동일 입력에 여러 learnable decay를 적용한 parallel LIF branches를 사용합니다. 이후 형성된 channel representation을 simulation step에 반복하여 spiking attention으로 처리합니다.

특히 **시간축을 따라 여러 속도로 신호를 적분하고, 그 결과를 반복 spiking processing과 연결한다**는 발상까지 유사합니다.

차이는 분명합니다.

| SpikeLite | NSMT |
|---|---|
| 원래 관측 sample 축 | Chronological patch 축 |
| Branch별 발화와 reset | Non-resetting branches |
| 학습되는 decay | 고정된 decay와 학습되는 mixing weights |
| Channel representation으로 압축 | Token별 membrane trajectory 유지 |
| Channel interaction attention | Patch-wise membrane query attention |

따라서 **두 시간축을 사용한다는 것만으로도 novelty가 충분하다는 판단은 수정해야 합니다.**

---

## 3.3. Multi-timescale Population LIF의 수학적 위치

### 먼저 실제 구현

`neurons.py:86–128, 305–322, 519–605` 및 `layers.py:665–681`을 확인했습니다.

현행 `pop_lif`는 fractional solver를 사용하되 \(\alpha=1\)로 설정합니다. 수학적으로는 다음 discrete Euler LIF recurrence입니다.

\[
u_{t,k}=
\left(1-\frac1{\tau_k}\right)u_{t-1,k}
+
\frac1{\tau_k}I_t
\]

\[
\tau_k\in\{4,8,16,32\}
\]

\[
a_t=\sum_{k=1}^{4}w_k u_{t,k}
\]

\[
v_t^-=
\left(1-\frac1{\tau_s}\right)v_{t-1}^+
+
\frac1{\tau_s}a_t
\]

\[
s_t=\mathbb 1[v_t^-\ge\theta],
\qquad
v_t^+=v_t^--\theta s_t.
\]

여기서 \(\tau_s=2\)입니다.

각 branch는 발화하지 않고 reset도 없습니다. 네 상태가 channel별 학습 가중치로 혼합된 후 하나의 soma가 발화합니다.

따라서 논문에서 *population*을 사용한다면 무엇이 population인지 명시해야 합니다. 네 개의 독립적인 spiking neurons로 설명하면 실제 구현과 맞지 않습니다.

### Fractional memory 근사에 대한 판정

영초기 상태에서 soma로 들어가는 전류는 다음과 같이 정확하게 표현됩니다.

\[
a_t=\sum_{d=0}^{t-1}h[d]I_{t-d}
\]

\[
\boxed{
h[d]=
\sum_{k=1}^{4}
\frac{w_k}{\tau_k}
\left(1-\frac1{\tau_k}\right)^d
}
\]

즉 **finite sum of exponentials**입니다.

여기까지는 수학적으로 명확합니다.

[Ge et al., Fractional-Order Spiking Neural Network, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/80b4df828ee59926a5f2422f1c072d88-Abstract-Conference.html)의 [원문 §3.2](https://arxiv.org/html/2507.16937v3)는 fractional LIF의 power-law relaxation을 설명하고, Theorem 2에서는 fractional integrate-and-fire의 동역학을 유한한 일반 LIF 집합으로 정확히 재현할 수 없음을 보입니다.

[McLean의 exponential sum approximation 연구](https://arxiv.org/abs/1606.00123)는 유한 구간에서 power-law kernel을 지수합으로 근사할 수 있는 수학적 근거를 제공합니다.

문제는 현재 네 개의 \(\tau\)가 얼마나 좋은 근사를 제공하느냐입니다.

제공된 `report_poplif_math.md`의 계산과 독립적인 수식 재계산 결과는 다음과 같습니다.

| 근사 대상 | 11 token | 24 token |
|---|---:|---:|
| Fractional predictor의 기억 계수 | 12.23% | 18.86% |
| Soma를 포함한 reset 없는 전체 impulse response | 71.20% | 82.06% |

조건은 fractional order 0.5, 기준 \(\tau=2\), 부호가 자유로운 최적 선형 결합의 상대 L2 오차입니다. 학습된 weight에서 측정한 값은 아닙니다.

이 수치는 오히려 **현재 고정 grid를 fractional LIF의 충실한 근사라고 설명하는 데 불리합니다.**

제가 허용하는 문장은 다음입니다.

> Inspired by the distributed temporal dependence of fractional-order spiking neurons, we construct a finite bank of leaky traces with heterogeneous decay rates.

쓰지 않을 문장은 다음입니다.

> Our population LIF accurately approximates the power-law memory of fractional-order neurons.

또한 spikeDE는 해당 연구의 구현 도구 이름으로 구분하고, 논문에서는 *Ge et al.'s fractional-order spiking neuron*으로 인용하는 편이 정확합니다.

### 이번 감사에서 추가로 계산한 결과

현재 초기 혼합 가중치 \(w_k=0.5\)에서 네 branch를 섞은 kernel을 단일 지수 \(cq^d\)로 근사해 보았습니다.

\[
\epsilon_N=
\min_{c,q}
\frac{
\|h[d]-cq^d\|_{2,d=0:N-1}
}{
\|h[d]\|_{2,d=0:N-1}
}.
\]

모델이나 데이터 없이 위 식만 계산했습니다.

| Token 수 | 최적 단일 지수의 \(\tau\) | 상대 근사 오차 | \(\tau=16,32\) branch 간 cosine similarity |
|---:|---:|---:|---:|
| 6 | 6.11 | 1.12% | 0.9985 |
| 11 | 6.63 | 3.29% | 0.9949 |
| 24 | 7.49 | 8.33% | 0.9801 |

이 결과가 이번 논의에서 상당히 중요합니다.

**11 token 기준 모델에서는 초기 네 branch의 혼합 응답을 하나의 적절한 지수함수로도 매우 가깝게 표현할 수 있습니다.**

이는 학습 후에도 기능적으로 동일하다는 증거는 아닙니다. 하지만 reviewer가 다음 질문을 던질 충분한 근거입니다.

> Does the model actually exploit multiple timescales, or does it learn an effectively single-decay filter?

N44와 N49의 \(\tau\) 변경 실험에서 큰 차이가 나타나지 않았던 이유를 설명할 수 있는 가설이기도 합니다.

6 token 설정을 주력으로 옮긴다면 이 문제가 더 커질 수 있습니다.

### 가장 가까운 neuron 선행 연구

| 연구 | 가까운 원리 | NSMT와 구별되는 부분 |
|---|---|---|
| [DH-SNN, Zheng et al.](https://github.com/eva1801/DH-SNN) · [공식 neuron 코드](https://raw.githubusercontent.com/eva1801/DH-SNN/main/SHD/SNN_layers/spike_dense.py) | Heterogeneous dendritic dynamics와 soma | DH-SNN은 분기별 sparse input과 학습되는 timing factor 사용 |
| [TC-LIF](https://arxiv.org/abs/2308.13250) | Two-compartment temporal dynamics | 결합된 dendrite–soma 구조 |
| [TS-LIF](https://arxiv.org/html/2503.05108v1) | 시간 정보 처리를 위한 두 compartment | Dendrite와 soma의 발화 및 결합 방식이 다름 |
| [PMSN](https://arxiv.org/html/2408.14917v1) | 여러 linear hidden states를 결합해 하나의 spiking compartment 구동 | 학습되는 일반화된 상태 전이와 병렬 계산 |
| [LT-Gate](https://arxiv.org/html/2510.12843v1) | 동일 전류를 받는 fast/slow membranes와 학습 gate | 두 compartment의 reset 및 gating 방식 |
| [PLIF](https://arxiv.org/abs/2007.05785) | Learnable membrane time constant | NSMT는 고정된 \(\tau\)의 혼합을 학습 |
| [Adaptive LIF](https://arxiv.org/pdf/1803.09574) | 과거 발화에 따른 추가 시간 상태 | Threshold adaptation을 사용 |
| [Spike Response Model](https://neuronaldynamics.epfl.ch/online/Ch6.S4.html) | Input history와 spike history의 kernel 표현 | 보다 일반적인 kernel 기반 neuron formulation |

특히 **PMSN — Parallel Multi-compartment Spiking Neuron**이 수학적으로 가깝습니다.

PMSN의 Eq. 9–15는 동일 입력 전류에서 여러 linear hidden modes를 갱신하고, 가중 결합을 거쳐 하나의 spiking output compartment로 연결합니다.

따라서 Population LIF 자체를 fundamentally new neuron으로 판매하는 것은 위험합니다.

### “다양한 해상도로 하나의 patch를 학습”을 어떻게 표현할 것인가

이 의도는 충분히 살릴 수 있습니다.

다만 실제 의미를 다음과 같이 분리해야 합니다.

| 표현 | 판정 |
|---|---|
| Multi-resolution patch representation | Patch 크기가 달라진다고 오해하기 쉬움 |
| Multi-scale patch encoding | Pathformer 및 MTST와 직접 충돌 |
| Multi-timescale integration of patch inputs | 정확함 |
| Multi-horizon history representation | 적절함 |
| Multiple temporal contexts for each patch | 직관적이고 적절함 |
| Learning distinct temporal scales for each patch | 현재는 근거 부족 |

[Pathformer](https://arxiv.org/abs/2402.05956)와 [Multi-resolution Time-Series Transformer, MTST](https://proceedings.mlr.press/v238/zhang24l.html)는 서로 다른 patch 크기로 시간 해상도를 구성합니다.

NSMT는 동일 patch에서 출발해 시간에 따른 상태 감쇠를 다르게 합니다.

논문에는 다음 문장을 가장 추천합니다.

> **At a fixed patch resolution, each patch updates multiple neuronal traces that weight its preceding history over different time horizons.**

한 문장을 더 붙인다면 다음과 같습니다.

> A learned mixture of these traces drives a spiking soma, allowing the representation of each patch to depend on multiple temporal contexts.

여기서 *allowing*이 중요합니다. 현재 구조가 제공하는 능력을 설명하며, 실제로 네 시간척도를 모두 유용하게 학습했다는 결론은 유보합니다.

---

## 3.4. Membrane-guided Spiking Attention의 novelty

### 가장 강한 반례 — SEDformer

[SEDformer: Event-Synchronous Spiking Transformers for Irregular Telemetry Time Series Forecasting](https://arxiv.org/abs/2602.02230)는 이번 감사에서 가장 중요하게 봐야 할 연구입니다.

[§4.1 및 §4.3.1, Eq. 17–20](https://arxiv.org/pdf/2602.02230#page=5)에서 다음을 결합합니다.

- 관측 사건에 neuronal update를 정렬
- 관측 간 시간 간격을 반영하는 Event-Aligned LIF
- Membrane-based linear attention
- Q/K/V별 projection 및 normalization
- Query와 key에 softplus 적용

즉 시계열의 시간축 정렬과 membrane-based attention의 조합에도 선례가 있습니다.

NSMT와 비교하면 다음과 같습니다.

| | SEDformer | NSMT |
|---|---|---|
| 시간 단위 | Irregular observation events | Chronological patch tokens |
| 시간 간격 | 실제 관측 간격 반영 | Token index별 고정 decay |
| Query source | Attention 내부 projected features | 별도 Neocortex의 마지막 soma |
| Query 변환 | Projection, BN, EA-LIF, softplus | BN only |
| K/V | Interval-conditioned feature maps | Hippocampus spikes |
| 반복 simulation | NSMT와 같은 구조 확인 못 함 | 동일 Q를 4개 step에 공유 |

따라서 *membrane-based attention for time series*만으로 최초성을 주장할 수 없습니다.

### 다른 주요 선례

- [TIM — Temporal Interaction Module, IJCAI 2024](https://arxiv.org/pdf/2401.11687#page=4)는 이전 simulation step의 query와 현재 query를 convolution을 통해 결합합니다.
- [Spike-driven Transformer, NeurIPS 2023](https://arxiv.org/pdf/2307.01694#page=5)는 membrane shortcut을 사용합니다.
- [Neural Dynamics Self-Attention, LRF-Dyn](https://arxiv.org/html/2603.19290v1)은 누적된 key–value 정보를 neuron-like state로 표현하고 spiking query로 읽습니다.
- [Guo et al., CVPR 2025](https://arxiv.org/pdf/2503.00226)는 binary query, ReLU key, ternary value를 결합합니다.
- [DA-RNN](https://arxiv.org/pdf/1704.02971#page=2)은 비스파이킹 시계열 모델에서 recurrent hidden state로 attention을 조건화합니다.

이 문헌들을 고려하면 남는 차별점은 다음과 같습니다.

\[
\boxed{
Q_t=\operatorname{BN}(v_t^-)
}
\]

\[
A^{(k)}
=
\gamma Q(K^{(k)})^\top+B_{\mathrm{rel}},
\qquad
Z^{(k)}=A^{(k)}V^{(k)}.
\]

- \(v_t^-\)는 마지막 Neocortex soma의 pre-reset membrane입니다.
- \(Q\)는 실수값이며 별도의 query projection과 query neuron을 거치지 않습니다.
- \(K^{(k)},V^{(k)}\)는 hippocampus에서 생성되는 spike입니다.
- 동일한 \(Q\)를 네 simulation step에서 사용합니다.
- \(B_{\mathrm{rel}}\)은 켜진 경우에만 적용되는 relative position bias입니다.

이 구조는 `layers.py:242–295,320–356`에서 확인했습니다.

기존 NSMT 원고의 Eq. 6–8에서는 hippocampus가 query를 만들고 Neocortex 출력과 결합한 신호가 key/value 역할을 했습니다.

현재 모델에서는 **누적된 neuron state가 attention query를 결정합니다.**

저는 이것이 기존 NSMT 개정판에서 가장 의미 있는 개념적 변화라고 판단합니다.

> **Neuronal history directly conditions how each patch interacts with the observation window through attention.**

단, 현재 실험으로는 이 연결이 최선의 연결 방식이라는 결론까지 내릴 수 없습니다.

---

# 4. 질문 2b–2f

## 2b. 가장 매력적이면서 방어 가능한 novelty 하나

### 제가 선택하는 중심 novelty

**Token-wise neuronal integration for history-conditioned spiking attention**

이를 논문 전체를 관통하는 문장으로 쓰면 다음과 같습니다.

> **We use the intrinsic dynamics of spiking neurons to construct a history-dependent attention query for each time-series patch.**

이 문장은 사용자의 큰 흐름을 그대로 유지합니다.

- Token-wise update가 기억을 만드는 과정입니다.
- Multi-timescale Population LIF가 과거를 가중하는 방법입니다.
- Pre-reset membrane query가 그 기억을 attention에 사용하는 방법입니다.

세 가지를 독립적인 발명으로 경쟁시키기보다 하나의 연구 질문에 답하는 세 설계 요소로 배열하는 것이 강합니다.

제가 추천하는 Introduction의 구체적인 흐름은 다음과 같습니다.

| 전개 단계 | Introduction에서 던질 질문 |
|---|---|
| Temporal dependencies | *How should a time-series model represent the influence of preceding observations?* |
| Intrinsic neuronal dynamics | *Can the state dynamics of spiking neurons provide such temporal context?* |
| Token-wise update | *What happens when each successive patch advances the neuronal state?* |
| Multi-timescale integration | *Over which temporal horizons should preceding patches influence the current representation?* |
| Membrane-guided attention | *Can this accumulated state directly condition how each patch attends to other patches?* |
| NSMT | *We connect token-wise neuronal integration to repeated spiking attention through a direct membrane query.* |

### Contribution 1 — Token-wise neuronal history representation

**현재 쓸 수 있는 문장**

> We align successive neuronal updates with chronological patch tokens, enabling spiking dynamics to accumulate within-window temporal information. Earlier patches are linearly decodable from the resulting membrane states even before task training.

**근거 — N22, N34, N42, N45, N48**

특히 N34와 N42가 중요합니다.

| 과거 lag | ETT 현재 token | ETT 학습 전 state | ETT 학습 후 state |
|---|---:|---:|---:|
| 2 | 0.351 | 0.480 | 0.549 |
| 3 | 0.164 | 0.446 | 0.497 |
| 4 | 0.112 | 0.388 | 0.429 |

표의 값은 linear recall probe의 \(R^2\)입니다.

학습 전부터 상당한 과거 정보가 형성되고, 학습 후 추가 개선이 나타납니다. MIT-BIH에서는 lag 2–4 모두 학습이 해독성을 높였습니다.

이 근거는 *intrinsic neuronal dynamics*를 강조하려는 사용자의 이야기와 잘 맞습니다.

**아래 실험 C가 성공하면 강화할 문장**

> With the current patch and the set of preceding patches held fixed, changing their temporal order alters subsequent membrane queries and model predictions.

**쓰면 안 되는 문장**

> Token-wise neuronal dynamics learn temporal order and consistently improve predictive accuracy without positional encoding.

N19, N57, N58, N59와 충돌합니다.

---

### Contribution 2 — Multi-timescale integration at a fixed patch resolution

**현재 쓸 수 있는 문장**

> We construct a population LIF module in which four non-resetting branches integrate the same patch-derived current at distinct decay rates. A learned channel-wise mixture drives a resetting soma, providing each patch with a representation conditioned on multiple temporal horizons.

**근거 — 구조 §2.1, N11, N12, N44, N49**

여기서 중요한 것은 contribution의 성격입니다. 현재는 **구조적 설계 기여**입니다. Multi-timescale의 성능상 필요성을 입증한 기여는 아닙니다.

**아래 실험 A와 B가 성공하면 강화할 문장**

> Heterogeneous branch dynamics improve the linear recoverability of preceding patches across multiple lags and increase classification performance over the tested homogeneous-decay controls.

이 문장은 실제 통과한 과제와 bias 범위를 명시해야 합니다.

**쓰면 안 되는 문장**

> Our population LIF learns the optimal memory duration for each patch and approximates fractional-order memory, yielding superior long-range temporal modeling.

현재 \(\tau\)는 고정되어 있고 mixing weights도 입력에 따라 동적으로 변하지 않습니다. 최적 기억 길이, fractional approximation, long-range superiority가 모두 입증되지 않았습니다.

---

### Contribution 3 — Direct membrane-guided spiking attention

**현재 쓸 수 있는 문장**

> We use the batch-normalized pre-reset soma potentials of the final recurrent layer directly as attention queries shared across four spiking simulation steps. Interventions in trained models demonstrate that earlier inputs can influence predictions through subsequent membrane queries.

**근거 — N45, N48, N50, N57, N58, N59**

현재 세 contribution 중 구조적 차별성과 기능적 근거의 연결이 가장 좋습니다.

N48에서 MIT-BIH의 과거 원신호 일부를 바꾸고 hippocampus 입력을 유지했을 때 다음 결과가 나왔습니다.

- 뒤 token의 membrane 변화가 3 seed에서 모두 관측되었습니다.
- Token 사이 state 전달을 끄면 해당 변화는 0이었습니다.
- 뒤 query만 교체했을 때 28,672개 개입 사례 중 각각 77, 70, 57개에서 예측 class가 바뀌었습니다.

따라서 실제 계산 경로의 존재는 주장할 수 있습니다. 변화의 크기가 작다는 사실도 함께 보고해야 합니다.

**아래 실험 C가 성공하면 강화할 문장**

> Changes in preceding observations alter the relative attention scores assigned to other patches, even after controlling for query magnitude, and these changes propagate to the model output.

이것이 개인적으로 가장 기대하는 강화 방향입니다. 단순한 membrane 변화에서 한 단계 더 나아가 attention이 실제로 어떻게 달라지는지 설명할 수 있기 때문입니다.

**쓰면 안 되는 문장**

> Direct pre-reset membrane querying is the most effective way to exploit neuronal memory and outperforms alternative fusion strategies.

N50, N58, N59로 지지되지 않습니다.

---

## 2c. Introduction의 약한 고리를 어떻게 처리할 것인가

### 약한 고리 ① 시간 정보를 학습하면 정확도도 좋아지는가

여기서는 세 단계를 엄격히 구분하는 것이 좋습니다.

| 주장 | 현재 판정 | 근거 |
|---|---|---|
| History is represented. | 강하게 지지 | N22, N34, N42 |
| History can influence predictions. | 지지 | N21, N45, N48 |
| Task training increases history decodability. | 조건부 지지 | N34, N42 |
| The model specifically benefits from temporal order. | 제한적 | N19, N20, N57 |
| History improves accuracy beyond learned position signals. | 미입증 | N57–59 |
| Additional prefix history improves forecasting. | 해당 설정에서 반대 결과 | N59 |

특히 MIT-BIH 11 token, 5 seed 결과를 보면 다음과 같습니다.

F는 전체 모델, M은 token마다 state를 초기화하는 memoryless 대조, U는 query interface를 남기고 Neocortex를 제거한 대조, P는 M에 학습 절대 위치 table을 추가한 대조, L은 late additive fusion입니다.

| 비교 — F 기준 macro-F1 차이 | Bias off | Bias on |
|---|---:|---:|
| Order-shuffled | +0.434%p | −0.207%p |
| M | +0.281%p | −0.135%p |
| 독립적인 token별 4회 반복 | **+0.549%p** | −0.104%p |
| U | **+0.537%p** | −0.002%p |
| D | **+0.555%p** | −0.398%p |
| P | −0.252%p | −0.270%p |
| L | +0.044%p | −0.107%p |

출처는 N57–N58이며 굵은 값은 사전 등록한 뚜렷한 차이 판정을 통과한 값입니다.

이 표에서 가장 흥미로운 것은 bias를 켰을 때 F가 거의 움직이지 않는다는 사실입니다.

- F의 변화는 +0.060%p
- D의 변화는 +1.013%p
- U의 변화는 +0.599%p
- 독립 반복 대조의 변화는 +0.714%p

따라서 다음 관찰은 본문에 넣을 가치가 있습니다.

> On 11-token MIT-BIH, the full model showed little average change when relative position bias was introduced, whereas several controls improved substantially.

그러나 여기서 neuronal dynamics가 positional encoding을 완전히 대체한다는 결론은 나오지 않습니다.

오히려 P가 bias off에서 M보다 +0.533%p 높았고, F보다도 관측 평균이 높았습니다. N58이 가장 강한 제약입니다.

또한 ETT의 flat head는 token 위치에 따라 서로 다른 선형 가중치를 사용할 수 있습니다. 명시적인 positional embedding이 없더라도 모델 전체가 위치를 이용하지 않는 것은 아닙니다.

권장 표현은 다음입니다.

> The recurrent pathway forms history-sensitive representations without an explicit positional embedding in the bias-free configuration.

### E18은 어떻게 받아들여야 하는가

N59의 결과를 약화해서는 안 됩니다.

ETTh2 H96, 입력 336, relative position bias on, 3 seed에서 확인된 결과입니다. FR은 prefix 계산을 생략하고 최근 구간부터 상태를 초기화하여 별도로 학습한 boundary-reset 대조입니다. FC는 내용이 0인 prefix를 둔 대조입니다.

| 비교 | MSE 상대 변화 | 판정 |
|---|---:|---|
| F − FR | +2.19% | Worse |
| F − P | +2.01% | Worse |
| F − FC | +0.07% | No clear difference |
| F − L | +1.41% | No clear difference |
| F − 최근 창만 보는 D | +2.55% | Worse |

이 결과는 다음 주장을 직접 제한합니다.

> Carrying neuronal state beyond the attention window improves forecasting.

창 내부의 누적 상태에 관한 N34, N42, N48까지 반박하는 결과는 아닙니다. 그 실험들은 각각 다른 질문을 검증했습니다.

따라서 Introduction에서 *long-range memory*와 *effective context extension*을 전면에 두지 않겠습니다. 사용자가 정한 *temporal information learning*의 범위 안에서 **within-window history formation and its use in attention**을 강조하겠습니다.

---

### 약한 고리 ② Multi-timescale이 실제로 필요한가

현재 C4에서 가장 중요한 누락은 적절한 homogeneous control입니다.

| 기존 실험 | 실제로 검증한 질문 | 검증하지 못한 질문 |
|---|---|---|
| N11 | DH-SNN보다 나은가 | 여러 decay가 필요한가 |
| N12 | \(\tau\) 학습이 유리한가 | 고정된 단일 \(\tau\)로 충분한가 |
| N44 | 더 짧은 네 \(\tau\)가 유리한가 | 네 시간이 필요한가 |
| N49 | 전체 범위를 줄이거나 offset을 학습하면 유리한가 | 이질적인 \(\tau\) 자체가 필요한가 |

특히 N44와 N49는 ETT 최종 recipe 및 MIT-BIH 11 token 후보 설정에서도 수행했습니다. C4의 근거를 전부 구 설정으로 묶으면 이 점을 놓칩니다.

또한 N44에서는 짧은 \(\tau\) 설정으로 변경했을 때 ETT Neocortex 발화율이 0.0387에서 0.1620까지 달라졌지만 정확도에는 뚜렷한 차이가 없었습니다.

이 결과는 neuron dynamics가 분명히 바뀌어도 task metric이 민감하게 반응하지 않을 수 있음을 보여줍니다.

Introduction에서는 다음 질문을 열어 두는 것이 매력적입니다.

> **How should the influence of earlier patches decay over time?**

이어지는 설계 논리는 다음 정도가 좋습니다.

> Because a single decay rate imposes a fixed temporal weighting on the incoming sequence, we provide each unit with multiple leaky traces and learn how to combine them.

이 동기는 수학적으로 성립합니다. 다중 시간척도가 실제 과제에 필수적이라는 실험 결론까지 전제하지 않습니다.

---

### 약한 고리 ③ Membrane-guided 방식이 late fusion보다 낫지 않다

이 문제는 다음 두 질문으로 나누어야 합니다.

1. Pre-reset membrane이 과거를 표현하는 데 어떤 특징이 있는가?
2. 그 membrane을 query에 직접 넣는 위치가 다른 위치보다 좋은가?

첫 번째에는 의미 있는 근거가 있습니다.

N50의 동일 query interface 대조에서 다음 결과가 나왔습니다.

| Readout | Lag 2 \(R^2\) | Lag 3 \(R^2\) | Lag 4 \(R^2\) |
|---|---:|---:|---:|
| Pre-reset membrane | 0.797 | 0.777 | 0.771 |
| Spike | 0.721 | 0.710 | 0.711 |

총 27개 비교에서 모두 연속값 membrane의 과거 복원력이 spike보다 높았습니다.

반대로 다음 결과도 있습니다.

- Post-reset membrane은 27개 중 25개에서 pre-reset보다 조금 더 높았습니다.
- Token-mean class probe는 9개 checkpoint 모두 spike가 더 높았습니다.
- 실제 macro-F1에서는 세 readout 사이 뚜렷한 차이가 없었습니다.

따라서 좋은 주장은 다음입니다.

> Graded membrane readouts retain more linearly accessible information about preceding patches than binary spike readouts in our matched readout analysis.

*Pre-reset*을 선택할 설계상의 이유도 있습니다.

고정된 threshold에서

\[
s_t=\mathbb 1[v_t^-\ge\theta],
\qquad
v_t^+=v_t^--\theta s_t
\]

이므로 pre-reset membrane으로부터 같은 step의 spike와 post-reset membrane을 계산할 수 있습니다.

이는 자연스러운 readout 선택의 근거입니다. 학습이나 과제 성능에서 최적이라는 보장은 없습니다.

두 번째 질문은 N58과 N59에서 뚜렷한 우위가 확인되지 않았습니다. 그 결과를 그대로 인정해야 합니다.

제가 권하는 방향은 **왜 direct query가 더 좋은지 입증했다고 주장하는 대신, direct query에서 history가 attention interaction을 실제로 어떻게 바꾸는지 보여 주는 것**입니다.

이 부분이 아래 실험 C입니다.

---

### Mechanism + efficiency 중심으로 옮기는 것의 장단

방향에는 동의합니다. 다만 efficiency를 독립적인 핵심 novelty로 올리지는 않겠습니다.

| 근거 | 쓸 수 있는 해석 |
|---|---|
| N01 | ETT 16칸에서 경쟁력 있는 평균 예측 오차와 낮은 추정 synaptic-operation energy |
| N19, N23 | 동일한 틀의 Spikformer(DE)와 추정 energy가 거의 같음 |
| N57 | 특정 독립 4회 반복 대조 대비 19.95% 절감과 bias off 분류 이득 |
| N60 | Non-overlapping tokenization의 효율 가능성 |

N01에서 ETT 평균 MSE는 0.3682 대 SpikF의 0.3700이고, 저장된 energy 추정치는 SpikF의 0.0222배입니다.

그러나 다음 한계를 반드시 동반해야 합니다.

- SpikF 정확도는 논문 표 값입니다.
- SpikF energy는 구현에 대한 저장 추정치입니다.
- 16칸 중 12칸은 H720 학습 encoder의 발화율을 이용해 출력층 크기를 바꾼 추정입니다.
- 현재 synaptic-operation 집계에는 attention 행렬곱과 일부 neuron 내부 계산이 빠져 있습니다.
- ETT head dropout은 과거 test 결과를 참고해 선택했습니다.

따라서 비용은 **설계의 실용성을 뒷받침하는 결과**로 배치하는 것이 좋습니다.

N60도 마찬가지입니다. Patch length 32 / stride 32에서 F는 기준 대비 0.208배, D는 0.201배 energy를 보였습니다. H96에서는 F의 6쌍 모두 MSE와 MAE가 악화되었습니다.

이는 tokenization과 head 크기 변화에서 오는 효율성을 포함합니다. Population memory 고유의 효율로 귀속하기 어렵습니다.

---

## 2d. 가장 싸게 약한 고리를 메울 실험

제가 권하는 우선순위는 다음과 같습니다.

| 우선순위 | 실험 | 신규 학습 | 가장 직접적으로 강화하는 주장 |
|---|---|---:|---|
| 1 | A. Homogeneous vs heterogeneous branch bank | **5 → 10 run** | Multi-timescale의 필요성 |
| 2 | B. Lag-dependent representation analysis | **0 run** | 서로 다른 시간척도의 기능적 역할 |
| 3 | C. Order-conditioned attention intervention | **0 run** | 순서 학습과 membrane-guided attention의 연결 |

B와 C는 후속 단계에서 저장 checkpoint 평가가 필요합니다. 이번 읽기 전용 감사에서는 실행하지 않았습니다.

### 실험 A — Matched homogeneous-decay population

**가장 먼저 권합니다.**

목적은 일반 LIF와 Population LIF 사이의 구조적 차이를 최소화하면서 branch decay의 다양성만 바꾸는 것입니다.

MIT-BIH 11 token, patch 32 / stride 16, bias off, 기존 5 seed를 사용합니다.

| Arm | Branch \(\tau\) | 신규 run |
|---|---|---:|
| F | 4 / 8 / 16 / 32 | 0 — 저장 행 |
| Homogeneous-H | 8.533 / 8.533 / 8.533 / 8.533 | 5 |
| Homogeneous-L | 32 / 32 / 32 / 32 | 5 |

첫 대조의 8.533은 임의로 선택한 값이 아닙니다.

\[
\tau_H=
\frac{4}{1/4+1/8+1/16+1/32}
=
\frac{128}{15}
\approx8.533.
\]

네 branch의 초기 mixing weight를 동일하게 유지하면 원래 모델과 초기 순간 입력 gain \(h[0]\) 및 전체 정상상태 gain이 일치합니다.

다만 유한 길이의 누적 질량과 모든 lag의 응답까지 일치하지는 않습니다.

두 번째 대조는 가장 느린 branch 하나만으로 충분한지를 봅니다.

고정할 항목은 다음과 같습니다.

- Branch 수 4
- Soma \(\tau_s=2\)
- Subtractive reset과 threshold
- Mixing weight 초기값 0.5 및 학습 여부
- Neocortex depth와 membrane shortcut
- BN-only query interface
- Head, optimizer, epoch, seed와 데이터 순서

현재 `--pop_taus` 설정으로 구현할 수 있습니다.

동일한 \(\tau\)를 사용한 네 branch는 같은 전류와 초기 상태에서 동일하게 움직입니다. 명목 parameter 수는 같지만 기능적으로는 하나의 branch decay입니다. Soma가 별도 시간 상수를 가지므로 *single-timescale network*라고 부르면 안 됩니다.

**제안 판정**

각 대조에 대해 F의 평균 macro-F1이 +0.5%p 이상이고 5 seed 중 4개 이상 양수일 때 뚜렷한 차이로 판정합니다.

| 결과 | 해석 |
|---|---|
| 두 대조 모두 통과 | 시험한 homogeneous controls 대비 heterogeneous dynamics의 성능 이점 |
| H만 통과 | 느린 decay의 기여 가능성. 다양성의 필요성은 미입증 |
| L만 통과 | 가장 느린 decay 하나로는 부족하지만 적절한 단일 decay 가능성 존재 |
| 둘 다 미통과 | Heterogeneity의 정확도상 필요성 미입증 |

실패 시 문장입니다.

> The heterogeneous branch bank provides multiple temporal weighting functions, although its accuracy advantage over homogeneous-decay controls was not established.

가장 저렴하게 시작하려면 H의 5 run부터 진행하면 됩니다.

---

### 실험 B — Lag-dependent representation analysis

**신규 task-model 학습 0회.** 실험 A의 checkpoint를 재사용합니다.

이 실험은 단순히 \(\tau\)가 다르다는 설계 설명을 넘어, 그 차이가 실제 표현에도 남는지 확인합니다.

#### B1. 학습된 effective kernel 분석

각 layer와 channel에서

\[
h_c[d]=
\sum_k
\frac{w_{c,k}}{\tau_k}
\left(1-\frac1{\tau_k}\right)^d
\]

를 계산하고, 최적 단일 지수에 대한 상대 잔차를 구합니다.

초기 weight와 학습된 weight를 비교합니다.

이때 \(|w_k|\)만 보고 branch의 기여도를 판단하면 안 됩니다. 실제 기여에는 입력 gain, 감쇠율, token 길이 및 다른 branch와의 상관이 모두 들어갑니다.

앞서 계산한 초기 잔차 3.29%가 11 token에서의 참고값입니다.

#### B2. 동일 차원의 history probe 비교

기존 N42의 위치별 probe를 확장합니다.

- F와 두 homogeneous control에서 동일 차원의 최종 pre-reset membrane 사용
- Short lags는 2–4
- Longer lags는 6–8
- 두 구간이 같은 token 위치 집합을 사용하도록 평가 표본 통제
- 현재 patch만 사용하는 대조 포함
- 학습 전과 학습 후를 구분

Branch 전체를 concatenate한 4D 표현과 단일 D 표현을 직접 비교하면 dimensionality가 달라지므로 주 판정에는 사용하지 않는 편이 좋습니다.

**제안 판정**

각 lag 구간에서 homogeneous control보다 평균 \(\Delta R^2\ge0.05\), 5 seed 중 4개 이상 양수를 기본 기준으로 제안합니다. 두 구간에서 모두 통과해야 *across multiple temporal horizons*라는 표현을 강화합니다.

정확도 이득 없이 probe만 개선되더라도 의미가 있습니다.

> Heterogeneous neuronal dynamics improve the linear accessibility of past inputs across multiple temporal lags, while the corresponding task-level benefit remains unresolved.

둘 다 개선되지 않으면 다음 정도만 남깁니다.

> The branch bank implements distinct decay rates, but their functional specialization was not established on the tested sequences.

---

### 실험 C — Does history change what the model attends to?

개인적으로 논문의 **가장 매력적인 그림**을 만들 수 있는 실험이라고 생각합니다.

N48은 과거 입력에서 뒤 query를 거쳐 예측으로 이어지는 경로를 확인했습니다. 다음 질문은 아직 남아 있습니다.

> Does neuronal history change the relative importance of other patches, or does it primarily rescale the attention signal?

현재 구조의 attention은 softmax가 없습니다.

고정된 \(K,V\)에 대해

\[
\Delta A=\gamma\Delta QK^\top
\]

\[
\Delta Z=\gamma\Delta QK^\top V
\]

입니다.

따라서 query 변화가 attention output에 영향을 미치는 것 자체는 구조적으로 가능합니다.

그런데 query가 단순히 \(Q'=cQ\)로 변한다면 bias off에서는 attention score의 크기만 달라지고 양의 \(c\)에 대해 key 순위는 유지됩니다.

이 차이를 확인하면 *membrane-guided attention*이라는 이름의 의미가 뚜렷해집니다.

#### 설계

기존 MIT-BIH F의 bias off/on 5 seed와 저장된 M을 우선 사용합니다.

1. 동일한 현재 patch와 위치를 유지합니다.
2. Neocortex에 들어가는 두 과거 patch의 순서만 교환합니다.
3. Hippocampus의 원래 입력, key, value는 고정합니다.
4. 교환된 과거 이후 특정 token의 query만 바꿉니다.
5. 다음 세 조건을 비교합니다.

\[
Q_{\mathrm{original}},\quad
Q_{\mathrm{changed}},\quad
\widetilde Q_{\mathrm{changed}}
=
\frac{\|Q_{\mathrm{original}}\|}
{\|Q_{\mathrm{changed}}\|}
Q_{\mathrm{changed}}.
\]

마지막 조건은 head별 query norm을 원래 값으로 맞춥니다.

#### 측정

- Query direction 변화
- 고정된 key 사이의 pairwise score 순위 역전
- Attention output 변화
- 최종 logit 변화
- Memoryless model에서 뒤 query 변화가 0인지 확인

Sparse spike 때문에 동점이 많을 수 있으므로 tie 처리 및 zero-norm query 처리 규칙을 미리 고정해야 합니다.

과거 patch 순서 교환이 실제 신호의 연속성을 깬다는 한계도 있습니다. 따라서 이를 과제 성능 이득의 근거로 해석하지 않습니다.

**제안 판정의 골자**

- Norm을 맞춘 뒤에도 유효한 key 순위 역전이 반복적으로 관측될 것.
- 해당 변화가 최종 logit까지 전파될 것.
- Memoryless 및 무변경 대조의 수치 오차를 명확히 넘을 것.
- 효과 크기 기준과 유효 표본 비율을 사전 고정하고, 각 설정에서 5 seed 중 4개 이상 재현될 것.
- Bias on에서도 성립하면 해당 범위까지 문장을 확대할 것.

기존 저장 checkpoint 10개의 F와 10개의 M을 사용하는 평가이며 신규 모델 학습은 없습니다. 정확한 evaluation forward 횟수는 선정한 source–target 위치 수에 따라 달라집니다.

**성공할 때**

> Earlier patch order changes the relative attention scores of subsequent patches even when query magnitude is controlled.

**실패할 때**

> Neuronal history influences the attention pathway, but history-dependent changes in relative key weighting were not established.

실험 A가 Population LIF에 관한 가장 중요한 검증이라면, 실험 C는 Introduction 전체의 연결을 가장 직접적으로 보여주는 검증입니다.

---

## 2e. Reviewer가 가장 먼저 물을 질문 5개

### Q1. How does this differ from existing temporally aligned spiking models?

**현재 답할 수 있습니다.**

> NSMT maintains a separate patch-wise recurrent state and uses its graded pre-reset membrane directly as the query of a repeatedly simulated spiking attention pathway.

SeqSNN, TS-LIF, SpikeGPT, SpikeLite 및 SEDformer와의 차이를 명확히 제시해야 합니다.

최초의 temporal alignment라는 주장은 포기하고, 구체적인 query 생성 구조에 집중합니다.

### Q2. Why are multiple time constants necessary?

**현재 충분한 답이 없습니다.**

N11, N12, N44, N49는 다양한 설정에서 성능이 유지된다는 제한적인 근거입니다. 적절한 homogeneous-decay population과의 직접 비교가 없습니다.

실험 A와 B가 최우선인 이유입니다.

### Q3. Is the model learning useful temporal content or merely encoding position?

**부분적으로 답할 수 있습니다.**

N42의 위치별 probe와 N48의 과거 구간 개입은 위치만으로 설명되지 않는 sample-dependent history를 지지합니다.

그러나 N57–N58에서 memoryless learned-position model보다 정확도가 우수하지 않았습니다.

> The neuronal state contains sample-dependent historical information, although its predictive advantage beyond learned positional signals remains unestablished.

### Q4. Why use the pre-reset membrane as the query instead of spikes or late fusion?

**구조적 근거는 있고 우월성 근거는 없습니다.**

N50에서 continuous membrane은 과거 복원에 유리했습니다. N48은 실제 query 경로의 사용을 보여줍니다.

하지만 N50의 matched spike readout과 N58–N59의 late fusion 대비 뚜렷한 정확도 우위는 없습니다.

실험 C가 성공하면 direct query가 수행하는 구체적인 계산 역할을 더 잘 설명할 수 있습니다.

### Q5. Does this mechanism actually improve prediction or reduce computational cost?

**비교 대상과 설정을 한정하면 답할 수 있습니다.**

N57에서 bias off, MIT-BIH 11 token 기준으로 독립 4회 반복 대조 대비 macro-F1 +0.549%p, 추정 synaptic energy −19.95%입니다.

반면 같은 틀의 Spikformer(DE)와 비교하면 energy 이점이 일반적으로 나타나지 않습니다. N59의 추가 prefix history는 경계 reset보다 MSE가 2.19% 악화됐습니다.

따라서 다음 표현이 적절합니다.

> The measured benefits depend on the comparison architecture and the availability of positional information.

---

## 2f. T0 v2 후보

### 추천안

> **NSMT aligns neuronal state updates with successive time-series patches while retaining a separate simulation axis for spiking attention. At a fixed patch resolution, multiple leaky traces integrate the input history and drive a spiking soma whose batch-normalized pre-reset membrane directly supplies the attention query. Earlier patches are linearly decodable from these states even before task training, and interventions in trained models demonstrate that earlier inputs can influence predictions through subsequent membrane queries.**

이 문장을 추천하는 이유는 다음과 같습니다.

- 사용자가 결정한 Introduction 흐름을 유지합니다.
- *Token-wise update*, *multi-timescale integration*, *membrane-guided attention*을 모두 포함합니다.
- N22, N34, N42, N48로 뒷받침됩니다.
- Positional bias에 대한 보편적 대체 주장이 없습니다.
- Accuracy superiority와 long-context benefit을 전제하지 않습니다.
- 현재 구현과 모순되는 linear cost가 없습니다.

구체적으로 `neurons.py:519–539`의 실제 predictor는 \(\alpha=1\)에서도 과거 증분을 다시 합산합니다.

\[
\sum_{t=1}^{N-1}t=\frac{N(N-1)}2
\]

24 step에서는 276항, 83 step에서는 3,403항입니다. 수학적인 recurrence를 선형 시간에 구현할 가능성과 현재 구현의 비용은 구분해야 합니다.

참고로 C1 v2는 다음처럼 별도로 정리하는 편이 좋습니다.

> **We use token-wise neuronal updates to construct an order-sensitive representation of the observed patch sequence. In the bias-free configuration, the recurrent pathway retains linearly decodable information about preceding patches without an explicit positional embedding.**

---

# 5. 확인하지 못한 것 목록

| 항목 | 확인 상태 |
|---|---|
| NSMT와 동일한 전체 구조가 기존 연구에 전혀 없다는 최초성 | **확인 못 함**. 확인한 가장 가까운 연구들과는 차이가 있음 |
| SpikF 논문의 0.5% 개선을 계산한 정확한 집계식 | **확인 못 함** |
| SpikF의 synchronization 제거 조건이 오직 loss reduction만 변경했는지 | **확인 못 함** |
| 공식 SpikF 코드의 100번째 iteration update 생략이 실제 논문 학습에도 적용되었는지 | **확인 못 함** |
| TS-LIF의 모든 실험에서 실제 데이터 시점과 neuronal step이 정확히 1:1 대응하는지 | **확인 못 함** |
| SEDformer attention에서 사용하는 membrane이 정확히 pre-reset인지 post-reset인지 | **확인 못 함** |
| ST-SSA의 독립적인 원문 수식 및 세부 구현 | **확인 못 함**. [TEFormer 부록](https://arxiv.org/pdf/2601.18274#page=14)의 관련 기술만 확인 |
| 학습된 NSMT가 네 시간척도를 실제로 서로 다른 기능으로 활용하는지 | **확인 못 함** |
| 현재 학습 weight의 effective kernel이 단일 지수와 얼마나 다른지 | **확인 못 함**. 초기 kernel만 수식으로 계산 |
| Norm을 통제한 후에도 history가 key 순위를 변화시키는지 | **확인 못 함** |
| Synchronization이 NSMT의 정확도 및 발화율에 미치는 영향 | **확인 못 함** |
| 시스템 전체 실측 energy와 실제 하드웨어 가속 | **확인 못 함** |
| 기존 NSMT 익명 투고본의 공개 원문 URL | **확인 못 함**. 제공된 로컬 원고와 Git 내 방법 정리 문서로 확인 |

---

## 최종 감사 의견

사용자가 선택한 Introduction의 방향에서 제가 가장 살리고 싶은 것은 **뉴런의 시간적 동역학으로 각 patch가 자신의 과거에 따라 다른 attention query를 형성한다는 생각**입니다.

이는 기존 세 축을 하나의 설계 원리로 연결합니다.

> **Token-wise updates determine when memory is formed.**  
> **Multiple decay rates determine how past inputs are weighted.**  
> **The membrane query determines how that history enters attention.**

이 세 문장에 해당하는 구조는 이미 있습니다.

현재 부족한 것은 두 번째 요소가 기능적으로 필요한 이유와 세 번째 요소가 실제 attention interaction을 어떻게 변화시키는지에 관한 근거입니다.

따라서 제 최종 우선순위는 다음과 같습니다.

1. **Homogeneous-decay population 대조 5–10 run**
2. **시간척도별 history decodability 및 effective kernel 분석**
3. **Query norm을 통제한 attention intervention**
4. SpikF synchronization recipe 선별
5. 추가 tokenization 효율 최적화

현 시점에서는 새로운 구조를 더 붙이는 것보다 **이미 만든 구조가 과거를 어떻게 형성하고, 그 과거를 어떤 방식으로 attention에 반영하는지 설명하는 것**이 top-tier journal 관점에서 가장 가치가 높다고 판단합니다.