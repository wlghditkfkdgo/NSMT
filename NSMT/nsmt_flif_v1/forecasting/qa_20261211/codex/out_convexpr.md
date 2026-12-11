## 0. 결론 먼저

- **“Neocortex와 같은 일을 하는 두 번째 시간 경로”는 수정해야 합니다.** 정확한 표현은 **“Neocortex와 문맥 제공 기능이 일부 겹치는, 추가적인 local token-mixing 연산”**입니다.
- 기준 model의 Neocortex는 **reset 없는 branch, reset 있는 soma, 연속값 membrane shortcut·query**를 함께 사용합니다. 단순한 “Conv 대 spike” 구분은 틀립니다.
- **Conv 추가 자체의 구조 contribution은 약합니다.** 반면 **재귀 기억과 유한한 local 문맥을 구분하는 대조 실험**은 분석 contribution으로 가치가 있습니다.
- 다만 Conv의 성능 추격이나 recall 성공만으로 기능적 동등성·기억의 필요성을 단정할 수 없습니다. 아래는 읽기 전용 감사이며 파일 변경·학습·GPU 실행은 하지 않았습니다.

## 1. 대괄호 문장의 구절별 검사

먼저 **원문과 후속 설명의 강도가 다릅니다.** 기록의 Codex 의견은 “Neocortex 말고 **또 하나의 시간 정보 경로**”입니다. “**같은 일을 하는 값싼 경쟁 경로**”는 Claude 검토에서 추가됐습니다. 따라서 “같은 일을 하는 두 번째”를 당시 Codex의 판정으로 전달하면 정확하지 않습니다.  
근거: [docs/MODI_PROJECT_LOG.md:21161](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/docs/MODI_PROJECT_LOG.md:21161), 같은 파일 `:21174`, Codex 원문 `:21537`.

| 구절 | 판정 | 정확한 의미·대체 표현 |
|---|---|---|
| **“의미 있는 변화”** | 조건부로 맞지만 모호함 | “기존 연산과 수학적으로 같지 않은 구조 변경”이라는 뜻이면 맞습니다. 성능 개선이나 논문 novelty를 뜻하지는 않습니다. **“token 간 연결 범위를 바꾸는 변경”**이 정확합니다. |
| **“이웃 token을 섞는 Conv”** | 축과 설정을 명시하면 맞음 | 이미 만든 token 배열의 **token 축**에 적용하는 kernel \(k>1\), dilation 1의 Conv를 뜻해야 합니다. causal이면 현재와 이전 \(k-1\)개 token을 사용합니다. **raw sample 축의 patch Conv**, kernel 1 channel projection과 구분해야 합니다. |
| **“Neocortex와 같은 일을 하는”** | 지나침 | 과거·이웃 문맥을 현재 표현에 넣는 기능은 겹칩니다. 하지만 유한 필터와 recurrent state의 연산·범위·인터페이스가 같지는 않습니다. **“문맥 제공 기능이 일부 겹치는”**으로 수정해야 합니다. |
| **“두 번째”** | 부정확 | 이미 attention이 token을 혼합하고, patch가 sample을 공유하며, ETT flat head가 token 위치별 weight를 사용합니다. 또한 Conv 추가가 별도 병렬 branch를 만드는 것도 아닙니다. **“추가적인” 또는 “또 하나의”**가 맞습니다. |
| **“시간 경로”** | 설명용으로는 가능하나 논문에는 모호함 | token이 시간순 patch라는 조건에서 temporal context를 제공한다는 뜻입니다. 별도 시간 축·재귀 상태·streaming 처리를 뜻하지 않습니다. 논문에서는 **“local temporal token mixing”** 또는 **“additional source of temporal context”**가 더 정확합니다. |

**Linear–Conv 등가성도 유지해야 합니다.** 같은 padding 뒤 patch에 공유 Linear를 적용하는 것은 raw sample에 patch 길이의 kernel과 patch stride를 가진 Conv1d를 적용하는 것과 같습니다. 따라서 “kernel이 1보다 크면 새로운 시간 처리가 생긴다”도 **token 축이라는 한정 없이는 틀립니다.**  
근거: `NSMT/nsmt_flif_v1/classification/model.py:172`, `:1215`, `:1296`; 기존 수치 확인 기록은 `docs/MODI_PROJECT_LOG.md:21153`입니다. 이번 감사에서 그 수치 실험을 재실행하지는 않았습니다.

**사용자 보고용 대체 문장**

> **한국어:** 이웃 token을 섞는 causal Conv를 추가하면, 현재 token에 가까운 과거 문맥을 넣는 수단이 하나 더 생깁니다. 이 기능은 Neocortex와 일부 겹치지만, 고정된 kernel 범위의 혼합과 token 사이에 state를 전달하는 기억은 같은 연산이 아닙니다.

> **English:** Adding a causal convolution over tokens provides another source of local temporal context. This partly overlaps with the contextual role of the Neocortex, but finite-window mixing and recurrent state propagation are different operations.

**논문용 대체 문장**

> **한국어:** 우리는 token 축의 causal convolution을 유한 수용 범위를 갖는 local-context 대조로 사용하여, 동일한 local 문맥이 주어졌을 때 Neocortex의 recurrent state가 추가로 제공하는 표현 정보와 예측 이득을 평가한다.

> **English:** We use a causal convolution over tokens as a finite-receptive-field local-context control, and evaluate the additional representational information and predictive benefit provided by neocortical recurrent state under matched local context.

두 번째 문장은 **실험 설계·목적**입니다. 현재 완료된 결과처럼 쓰면 안 됩니다.

## 2. 수식과 구현 수준의 비교

### 2.1 causal Conv와 population LIF를 나란히 놓으면

수식에서 \(n\)은 token 위치, \(P\)는 patch 길이, \(S\)는 stride, \(N\)은 token 수, \(h\)는 feature 차원입니다. \(\ell\)은 Neocortex 층, \(r\)은 population branch를 나타냅니다. `BN`은 Batch Normalization, `LIF`는 leaky integrate-and-fire neuron입니다.

**causal token Conv 한 층**

현재 patch token을 \(p_n\)이라 하면, bias 없는 일반 Conv는

\[
y_n=\sum_{j=0}^{k-1}A_jp_{n-j}.
\]

제안한 depthwise Conv에서는 각 patch 좌표 \(c\)를 독립적으로 처리하므로

\[
y_{n,c}=\sum_{j=0}^{k-1}a_{j,c}p_{n-j,c}.
\]

이는 **현재 token을 포함한 \(k\)개 token**의 선형 결합입니다. 과거 tap이 실제로 0이면 그 위치의 정보는 섞이지 않습니다. identity 초기화에서는 \(a_{0,c}=1\), 나머지는 0이므로 처음에는 새로운 과거 문맥이 들어오지 않습니다.

**기준 model의 Neocortex**

embedding과 membrane shortcut은 다음과 같습니다.

\[
I_n^{(0)}=\operatorname{BN}_0(W_0p_n),
\qquad
s_n^{(0)}=\operatorname{PopLIF}_0(I_{1:n}^{(0)}),
\]

\[
I_n^{(\ell)}
=
I_n^{(\ell-1)}
+
\operatorname{BN}_{\ell}(W_{\ell}s_n^{(\ell-1)}).
\]

각 population neuron 내부에는 다음 계산이 있습니다. 아래는 현재 population LIF의 full-history 설정을 수학적으로 Euler recurrence로 표현한 것입니다.

\[
b_{n,r}^{(\ell)}
=
\left(1-\frac1{\tau_r}\right)b_{n-1,r}^{(\ell)}
+
\frac1{\tau_r}I_n^{(\ell)},
\qquad
\tau_r\in\{4,8,16,32\}.
\]

\[
a_n^{(\ell)}=\sum_{r=1}^{4}g_r^{(\ell)}\odot b_{n,r}^{(\ell)},
\]

\[
\widehat v_n^{(\ell)}
=
\left(1-\frac1{\tau_s}\right)v_{n-1}^{(\ell)}
+
\frac1{\tau_s}a_n^{(\ell)},
\qquad \tau_s=2,
\]

\[
s_n^{(\ell)}
=
\mathbf1[\widehat v_n^{(\ell)}\ge\theta],
\qquad
v_n^{(\ell)}
=
\widehat v_n^{(\ell)}-\theta s_n^{(\ell)}.
\]

여기서 \(b\)는 **reset 없는 branch state**, \(g\)는 학습하는 branch 혼합 weight, \(\widehat v\)는 reset 전 soma membrane, \(v\)는 reset 후 soma membrane입니다. state는 각 입력 window에서 0으로 시작합니다.

기준 model의 마지막 출력은 spike가 아니라

\[
q_n=\operatorname{BN}_{q}(\widehat v_n^{(2)})
\]

라는 **연속값 attention query**입니다.

근거: [model.py:501](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/model.py:501), 같은 파일 `:586`; [neurons.py:123](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/neurons.py:123), 같은 파일 `:292`, `:405`, `:525`; `NSMT/nsmt_flif_v1/classification/layers.py:258`, `:644`。

이 식에서 중요한 차이는 세 가지입니다.

1. **branch 자체는 선형 지수 필터입니다.**  
   \[
   b_{n,r}=\frac1{\tau_r}
   \sum_{j=0}^{n}\left(1-\frac1{\tau_r}\right)^j I_{n-j}.
   \]
   따라서 Conv와 Neocortex는 실제로 temporal filtering이라는 공통점이 있습니다. Neocortex 전체의 비선형성은 soma 발화·reset과 층 사이 spike 변환에서 나옵니다.

2. **membrane shortcut은 층 방향 residual입니다.**  
   \(I_n^{(\ell-1)}\)를 다음 층에 더하는 것이지, 그 식 자체가 이전 token \(n-1\)을 누적하는 것은 아닙니다. token 간 기억은 branch와 soma state가 제공합니다.

3. **“다음 층은 spike만 받는다”도 그대로는 부정확합니다.**  
   학습된 `w_in`에는 spike가 들어가지만, 층 사이에는 별도로 **연속값 shortcut stream도 전달됩니다.** 최종 query도 연속값입니다. 논문 초안 `NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md:84`의 문장은 이 구분을 밝혀야 합니다.

### 2.2 다른 경로까지 포함한 기능 비교

| 구성 | 직접 접근 범위 | 선형성·신호 형태 | 순서 정보와 인과성 | 학습 전에도 과거 정보가 들어오는가 |
|---|---|---|---|---|
| **causal token Conv 한 층** | 현재와 이전 \(k-1\) token. dilation 1 기준 | Conv 자체는 선형. 제안 위치에서는 연속값 입력·출력 | lag마다 다른 weight를 가질 수 있음. token 축에서 causal. 절대 위치 번호를 직접 주지는 않음 | 과거 tap이 비영이면 가능. **제안한 identity 초기화에서는 없음** |
| **기준 model의 Neocortex** | window 시작부터 현재까지 구조적으로 연결. branch 영향은 지수 감쇠 | branch는 선형, soma 발화·reset 및 전체 stack은 비선형. spike와 연속값 shortcut·query가 공존 | state 갱신이 순서에 민감. 초기 state 때문에 window 시작 위치의 영향도 가능 | **확인됨.** 학습 전 model에서도 과거 정보가 읽히며 state를 끊으면 감소 |
| **겹치는 patch 생성** | 각 token은 원 sample \(P\)개. 이웃은 \(P-S\)개 공유 | sample 추출·복사 자체는 선형. 이후 patch Linear도 선형 | patch 내부 sample 위치는 구분됨. **token 간 recurrent state나 위치 번호를 제공하는 연산은 아님** | 인접 patch와 공유하는 과거 sample은 처음부터 포함 |
| **ETT flat head** | 입력 window의 모든 출력 token | 반복 step 평균 뒤 연속값 feature에 Linear | token 위치별 weight로 순서를 구분. window 전체를 읽음 | 과거 위치에 대한 직접 접근은 처음부터 있음. 유용한 readout은 학습 필요 |
| **현재 attention** | 기본 설정에서 관측 window의 모든 token | query·key·value에 의존하는 내용 혼합. 기준 model은 연속값 query와 binary key/value 사용 | **위치 정보 없는 attention 자체는 token permutation에 대해 equivariant**. 내용을 섞지만 스스로 시간 순서를 부여하지 않음. 기본 경로는 token-causal mask 없음 | 전역 내용 접근은 가능. spike가 모두 0인 경우 등에는 실제 정보 전달이 없을 수 있음 |

학습 전 결과: [docs/MODI_PROJECT_LOG.md:22240](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/docs/MODI_PROJECT_LOG.md:22240). patch·head·attention 구현: `NSMT/nsmt_flif_v1/classification/model.py:1292`, `forecast_wrap.py:67`, `:172`, `layers.py:250`, `:274`, `:311`.

**인과성에는 범위를 붙여야 합니다.** 위 Neocortex의 prefix 의존성은 **이미 전처리된 token을 입력으로 보고, 평가 시 BN 통계를 고정했을 때**의 설명입니다.

- 학습 시 BN은 여러 token을 함께 사용해 통계를 계산합니다.
- ETT는 평가 시에도 관측 window 전체의 평균·표준편차로 입력을 정규화합니다.
- attention과 flat head는 관측 window 전체에 접근합니다.

따라서 “Neocortex recurrence가 causal”과 “전체 model이 원 sample 기준 streaming-causal”은 다릅니다. 이것이 곧 예측 대상의 미래를 사용한다는 뜻은 아닙니다.  
근거: `model.py:200`, `:506`; `forecast_wrap.py:148`.

### 2.3 parameter와 연산 비용

아래는 bias를 제외한 식입니다. \(J\)는 예측 길이, \(T_{\mathrm{rep}}\)는 hippocampus 반복 step 수입니다. MAC는 multiply-accumulate, AC는 accumulate 연산입니다.

| 구성 | parameter | 주요 synaptic operation |
|---|---|---|
| **일반 token Conv** | \(k\,c_{\rm in}c_{\rm out}\). 두 \(c\)는 입력·출력 channel 수 | 연속값 입력이면 약 \(Nk\,c_{\rm in}c_{\rm out}\) MAC |
| **제안한 depthwise token Conv** | \(kP\): kernel 3에서 ETT **24**, MIT-BIH **96** | 약 \(NkP\) MAC. 두 경로 분기·반복 전에 한 번 계산 |
| **Neocortex embedding + 처리층 2개** | 고정 시간 상수일 때 \(Ph+2h^2+3(4h)+6h\). 마지막 두 항은 세 population의 혼합 weight와 세 BN의 affine parameter. query BN·보조 decoder 제외 | embedding은 \(NPh\) MAC. 두 `w_in`은 spike 입력이므로 발화율을 반영한 AC. branch·soma 갱신과 혼합 비용은 별도 |
| **patch 생성·겹침** | 추출 자체는 0. patch embedding은 \(Ph\) | 추출 자체에 synaptic MAC 없음. embedding은 경로·반복 횟수만큼 발생 |
| **ETT flat head** | \(NhJ\) | 현재처럼 반복 step 평균 뒤 계산하면 \(NhJ\) MAC |
| **attention** | token 혼합 행렬곱 자체에는 새 weight 없음. query/key/value·출력 projection은 별도 | 현재 `query @ keyᵀ`, `attention @ value` 구현의 dense 연산 규모는 \(O(T_{\rm rep}N^2h)\). binary 입력을 이용한 sparse AC 집계는 별도 |

**“값싼 Conv”는 depthwise 후보에 한정해야 합니다.** Neocortex의 \(h\times h\) Linear 두 개를 full kernel 3 Conv로 바꾸면 \(4h^2\)개 weight가 추가됩니다. MIT-BIH의 \(h=384\)에서는 **589,824개**입니다. 반대로 96개 weight의 작은 Conv도 뒤쪽 발화율을 높이면 전체 energy가 커질 수 있습니다.

저장소의 계산 관례는

\[
E_{\rm synaptic}
=
4.6\,N_{\rm MAC}+0.9\,N_{\rm AC}
\quad\text{pJ}
\]

입니다. 이는 **추정 연산 energy**이며 실측 전력이나 실행 시간을 뜻하지 않습니다.  
근거: `NSMT/nsmt_flif_v1/classification/energy.py:3`, `:33`, `:137`.

**비용 contribution에 영향을 주는 구현상 주의점 두 가지가 있습니다.**

- 현재 population LIF는 `PopulationFLIF(alpha=1)`로 생성됩니다. 수학적으로는 일정한 state만 갱신하는 recurrence로 줄일 수 있지만, 확인한 기본 `pred` 구현은 매 token에서 과거 증분을 다시 stack·합산합니다. 따라서 **“동역학은 token 수에 선형인 구현이 가능하다”와 “현재 실행 code가 선형 비용이다”는 구분해야 합니다.** full-history 합산 경로에는 token 수에 대해 이차적인 누적 연산이 있습니다. 그런데 population LIF energy 식은 선형 recurrence 비용으로 계산합니다.  
  근거: `layers.py:644`; [neurons.py:494](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/neurons.py:494); `energy.py:137`.

- 기존 syops 집계에는 attention의 두 행렬곱이 빠져 있으며, 저장소도 이를 별도 script로 보완합니다. **기존 채택 기준의 energy 열은 그대로 유지하되**, Conv 비교에서는 attention·neuron 비용을 포함한 보완 열도 같이 보고해야 합니다.  
  근거: [attn_ops.py:1](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/attn_ops.py:1), `train_forecast.py:158`.

## 3. 선행 연구 확인

아래는 이번에 논문 또는 공식 code를 확인한 내용입니다.

| 연구 | 위치·순서 정보를 넣는 방식 | 확인 출처와 해석 |
|---|---|---|
| **Spikformer, Zhou et al., ICLR 2023** | **Conv 기반 relative position embedding이 맞습니다.** patch feature에 `Conv2d(3×3) → BN → spiking neuron`으로 만든 feature를 더합니다. | 논문 **§3.1, 식 (5)–(6)**; 공식 `imagenet/model.py`, `SPS.rpe_conv`, `SPS.forward`. [논문](https://arxiv.org/pdf/2209.15425), [공식 code](https://github.com/ZK-Zhou/spikformer/blob/main/imagenet/model.py). **이미지 공간의 이웃 혼합**이며 causal 시간 Conv는 아닙니다. |
| **Spike-driven Transformer, Yao et al., NeurIPS 2023** | Conv 기반 relative position embedding을 사용하되, spike에서 `Conv2d → BN`을 계산하고 **membrane stream에 더합니다.** | 논문 **§3.1, 식 (4)–(8)**, membrane shortcut은 **§3.2**; 공식 `module/sps.py`, `MS_SPS`. [논문](https://proceedings.neurips.cc/paper_files/paper/2023/file/ca0f5358dbadda74b3049711887e9ead-Paper-Conference.pdf), [공식 code](https://github.com/BICLab/Spike-Driven-Transformer/blob/main/module/sps.py). |
| **iSpikformer, Lv et al., ICML 2024** | spike encoder 뒤 **변수 하나를 token으로 만드는 inverted embedding**을 사용합니다. 공식 `DataEmbedding_inverted`는 시간 길이 전체에 Linear를 적용하며, 별도 positional embedding을 더하지 않습니다. | 논문 **§3.2–3.3, 식 (8)**; 공식 `SeqSNN/network/snn/ispikformer.py`. [학회 출처](https://proceedings.mlr.press/v235/lv24d.html), [논문](https://arxiv.org/pdf/2402.01533), [공식 code](https://github.com/microsoft/SeqSNN/blob/main/SeqSNN/network/snn/ispikformer.py). 시간 위치는 Linear의 입력 좌표로 구분됩니다. 현재 저장소의 시간 patch token과 축이 다릅니다. |
| **SeqSNN의 time-series Spikformer 변형** | 현재 공식 code에는 `pe_type` 옵션이 있습니다. `conv`는 **시간 길이 축의 kernel 3 Conv1d + BN + LIF + residual**, 그 밖에 learned·static·neuron·random 방식도 있습니다. 기본값 `none`에서는 positional embedding을 적용하지 않습니다. | 공식 `SeqSNN/network/snn/spikformer.py`, `SeqSNN/module/positional_encoding.py`의 `ConvPE`, `PositionEmbedding`. [model code](https://github.com/microsoft/SeqSNN/blob/main/SeqSNN/network/snn/spikformer.py), [position code](https://github.com/microsoft/SeqSNN/blob/main/SeqSNN/module/positional_encoding.py). **kernel 3 temporal Conv 자체의 novelty가 약하다는 직접적인 근거**입니다. |
| **PatchTST, ICLR 2023** | patch별 공유 Linear 뒤 **학습 가능한 additive positional embedding**을 더합니다. forecasting에는 flatten head도 사용합니다. | 공식 `PatchTST_supervised/layers/PatchTST_backbone.py`, `TSTiEncoder`: `W_P`, `W_pos`, `u + W_pos`. 기본 `pe='zeros', learn_pe=True`이며, 이름과 달리 해당 위치 행렬은 작은 uniform 값으로 초기화합니다. [backbone](https://github.com/PatchTST/PatchTST/blob/main/PatchTST_supervised/layers/PatchTST_backbone.py), [position 생성 code](https://github.com/PatchTST/PatchTST/blob/main/PatchTST_supervised/layers/PatchTST_layers.py). |

추가로, iSpikformer의 공식 기본 convolutional spike encoder에는 원 sample 시간 축의 **kernel `(1,3)` Conv2d**가 있습니다. 이것은 spike encoding이며 inverted embedding의 positional embedding과는 다릅니다. [공식 `encoder.py`, `ConvEncoder`](https://github.com/microsoft/SeqSNN/blob/main/SeqSNN/module/encoding/spikingjelly/encoder.py).

**연도 귀속에는 주의해야 합니다.** 현재 SeqSNN 저장소는 ICML 2024뿐 아니라 NeurIPS 2024·2025 연구도 함께 연결합니다. 따라서 현재 `spikformer.py`의 모든 position 옵션을 **“ICML 2024 논문에서 사용한 설정”**이라고 소급해 말할 수는 없습니다. 이번에는 현재 공식 구현의 존재를 확인한 것입니다. [SeqSNN README](https://github.com/microsoft/SeqSNN).

따라서 Claude 초안의 Spikformer 기억은 **확인됐습니다.** 다만 제안한 작은 causal depthwise Conv를 “기존 spiking Transformer의 위치 모듈과 동일하다”고 부르면 안 됩니다. 축, 인과성, channel 혼합, neuron, residual 위치가 다릅니다.

이번 답변의 문헌 판정에는 **기억에만 의존한 내용을 근거로 사용하지 않았습니다.**

## 4. 논문 contribution으로 쓸 수 있는가

### 4.1 세 선택지 평가

| 선택 | 판정 | 논문에서 가능한 위치 |
|---|---|---|
| **① “Conv 추가”를 구조 contribution으로** | **현재 제안만으로는 권하지 않음** | 이미 temporal convolution과 convolutional position encoding 선례가 있습니다. 성능이 좋아지면 유용한 설계 선택으로 보고할 수 있지만, 그것만으로 독립적인 구조 novelty가 되지는 않습니다. |
| **② “동역학 기억 vs local Conv 문맥”을 분석 contribution으로** | **가장 권장. 다만 결과·설계에 조건부** | 재귀 state가 local 입력 혼합을 넘어 무엇을 제공하는지, 표현에 담긴 정보와 실제 예측 이득이 일치하는지를 분석할 수 있습니다. 별도 contribution보다는 기존 기억 검증 분석을 강화하는 실험으로도 적절합니다. |
| **③ 쓰지 않음** | **가능** | 논문을 확인된 Neocortex 동역학·probe 결과에 한정하면 됩니다. 다만 local-context 대조 없이 “유일한 시간 정보 경로”, “local mixing으로 대체 불가능”, “기억 때문에 성능이 오른다”는 주장은 피해야 합니다. |

이 비교는 **Neocortex가 이길 때만 가치 있는 실험이 아닙니다.** Conv가 따라잡으면 주장 범위를 제한하는 결과이고, 못 따라잡으면 **시험한 local 대안의 한계**를 보여 줍니다. 기록의 “나빠지면 얻는 것이 없다”는 판단에는 동의하지 않습니다.

또한 현재 결과를 출발점으로 삼아야 합니다.

- 기존 ETTh1·ETTm1 × 예측 길이 96·720 비교에서는 **기준 model과 기억 없는 대조의 성능 차이가 뚜렷하지 않았습니다.** `docs/MODI_PROJECT_LOG.md:18803`.
- 학습 전에도 과거를 담는 결과는 확인됐습니다. `docs/MODI_PROJECT_LOG.md:22248`.
- probe가 읽는 과거 방향을 지웠을 때의 성능 효과는 사전 기준을 통과하지 못했습니다. **“담음 → 그 내용을 사용함 → 성능 이득”의 연결은 아직 완성되지 않았습니다.** `docs/MODI_PROJECT_LOG.md:22365`.
- Neocortex 처리층을 없애고 continuous query 인터페이스를 유지한 대조는 이제 완료됐습니다. MIT-BIH에서는 기준 model보다 평균 0.67 %p 낮았지만, **기억 없는 대조와 기준 model의 차이 0.35 %p는 뚜렷하지 않았습니다.** `docs/MODI_PROJECT_LOG.md:22442`.

### 4.2 최소 실험 설계

**공통 변경**

patch 생성 직후, 두 경로로 나누기 전에 다음을 한 번 적용합니다.

```text
causal depthwise Conv1d
입출력 channel = patch 길이
kernel = 3, dilation = 1, stride = 1
groups = patch 길이, bias 없음
왼쪽 token zero padding = 2
```

현재 tap 1, 과거 tap 0으로 초기화합니다. 기존 parameter는 seed별로 정확히 대응시켜 **Conv module 생성 때문에 난수 순서가 달라지는 혼입도 막아야 합니다.**

이 위치는 기억 없는 대조의 token→batch 변환보다 앞이어야 합니다. 예측 경로는 `myModel.forward`만 수정해서는 안 되고, `_tokens_mc`를 직접 쓰는 `Forecaster.step_features`도 적용되는 공통 지점이어야 합니다.  
근거: `model.py:1292`, [model.py:1342](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/model.py:1342), `forecast_wrap.py:100`.

**필수 model 격자**

| model | Conv 없음 | 동일한 Conv 추가 | 답하는 질문 |
|---|---|---|---|
| **기준 model(pop LIF (나))** | 기존 기준 | 새 학습 | local 문맥이 있을 때도 recurrent state가 추가 이득을 주는가 |
| **기억 없는 대조** | 기존 대조 | 새 학습 | 같은 층·query 구조를 유지하면서 neuron state만 없애면 어떤가 |
| **Neocortex 제거 model(Spikformer(DE))** | 기존 대조 | 새 학습 | 간단한 local 처리가 전체 Neocortex 경로의 실용적 대안이 되는가 |

Conv가 들어간 기억 없는 대조는 **“token 간 neuron state는 없지만 Conv 문맥은 있는 model”**입니다. “시간 정보가 없는 model”이라고 부르면 안 됩니다.

**권장 추가 조건:** Neocortex neuron·처리층을 제거하고 continuous embedding query만 유지한 대조에도 Conv를 넣습니다. 이 조건은 새로운 분석의 필수 최소 격자에는 넣지 않되, **query 인터페이스를 맞춘 Conv 대안**까지 주장하려면 추가하는 편이 좋습니다. 구현은 `model.py:1339`, 기존 결과는 `docs/MODI_PROJECT_LOG.md:22413`입니다.

**과제와 run 수**

| 과제 | 고정 조건 | 새 Conv 학습 | 기존 기준 재현 |
|---|---|---:|---:|
| **MIT-BIH** | 입력 187, patch 32 / stride 16, 기존 split, 30 epoch, 기존 head 설정. seed 42·7·2026 | 3 model × 3 seed = **9** | model별 seed 42: **3** |
| **ETT** | ETTh1·ETTm1 × 예측 길이 96·720 × seed 42·7·2026. 입력 96, patch 8 / stride 4, 기존 최종 recipe·split·정규화·checkpoint 선택 유지 | 3 model × 12조건 = **36** | model별 대표 조건: **3** |
| **합계** | 저장 baseline 재사용이 성립할 때 | **45** | **6** |

즉 **최소 51 training run** 제안입니다. 저장 baseline의 재사용 조건이 맞지 않으면 Conv 유무를 모두 새로 학습하는 **90 run**으로 바뀝니다. 추가 continuous-query 대조를 넣으면 새 Conv 학습 **15 run**, 대표 재현 **2 run**이 추가됩니다.

ETT의 이 12쌍은 **두 dataset × 두 예측 길이 × 세 seed**입니다. 최근 기록의 **네 dataset × 예측 길이 720 × 세 seed**인 다른 12쌍과 섞어 집계하면 안 됩니다. 더 넓은 일반화를 주장하려면 나머지 ETT dataset을 별도 확인 격자로 추가해야 합니다.

MIT-BIH 결과로 ETT 실행 여부를 고르는 탐색은 가능하지만, **두 과제에 대한 확인 실험이라고 주장하려면 과제 선택 규칙을 결과 전에 고정**해야 합니다.

**주 비교**

이번 목적은 구조 채택보다 분석이므로 주 비교를 다음처럼 정하는 편이 맞습니다.

1. **Conv가 있는 기준 model 대 Conv가 있는 기억 없는 대조:** 같은 local 입력에서 recurrent state의 추가 효과.
2. **Conv가 있는 기억 없는 대조 대 Conv 없는 기준 model:** 재귀 state 없는 local 대안의 실용 성능.
3. 각 model의 **Conv 유무 차이**와, Conv 전후 **기준 model–기억 없는 대조 간 격차 변화**.
4. Neocortex 제거 model 비교는 전체 경로 대안 평가로 보고하되, 순수 기억 효과로 해석하지 않음.

“Conv의 이득이 반드시 이웃 정보 때문”까지 주장하려면, 과거 tap을 0으로 고정하고 현재 tap만 학습하는 대조도 필요합니다. 그렇지 않으면 parameterization·정규화 효과가 일부 남습니다.

### 4.3 사전 판정 규칙

MSE는 mean squared error, MAE는 mean absolute error입니다. MIT-BIH는 accuracy가 아니라 **class별 F1을 동일하게 평균한 macro-F1**을 사용합니다.

| 과제 | 뚜렷한 개선·악화 | 구조 채택 기준 |
|---|---|---|
| **ETT** | 쌍마다 \(100(\mathrm{MSE}_{비교}/\mathrm{MSE}_{대조}-1)\)를 계산. **평균 ≤ −1%이고 12쌍 중 8쌍 이상 낮으면 개선**. 평균 ≥ +1%이고 8쌍 이상 높으면 악화 | 평균 MSE와 MAE가 **각각 0.001 이상 감소**, energy **≤ 1.5배** |
| **MIT-BIH** | macro-F1 차이가 **평균 ≥ +0.5 %p이고 3 seed 중 2개 이상 양수면 개선**. 평균 ≤ −0.5 %p이고 2개 이상 음수면 악화 | 평균 macro-F1 **+0.1 %p 이상**, energy **≤ 1.5배** |

기존 규칙 근거: `docs/MODI_PROJECT_LOG.md:21749`.

- “뚜렷한 차이”와 “채택 기준”은 따로 보고합니다.
- 이 문턱은 **사전 결정 규칙이지 통계적 유의성 검정이 아닙니다.**
- 문턱 미통과는 동등성의 증거가 아닙니다. “같은 수준”을 논문에서 주장하려면 실용적 허용 차이와 동등성·비열등성 평가를 별도로 사전 정의해야 합니다.
- 같은 checkpoint의 validation·test 결과와 선택 epoch도 보고합니다. 결과를 본 뒤 선택 규칙을 바꾸지 않습니다.

### 4.4 recall probe는 도움이 되는가

**도움이 됩니다. 다만 기존 probe를 그대로 적용하면 핵심 혼입이 남습니다.**

우선 **attention 이전**의 Neocortex 출력 또는 대응하는 local feature를 읽어야 합니다. attention 이후에는 이미 모든 token을 섞으므로, “Conv kernel 밖 정보”가 나와도 Neocortex의 기억인지 구분하기 어렵습니다.

필수 비교는 다음과 같습니다.

- 기준 model의 정상 state.
- **같은 weight에서 neuron state만 끊은 출력. Conv 문맥은 유지.**
- 재학습한 기억 없는 대조 + Conv.
- 현재 patch만 사용하는 probe.
- **Conv가 직접 보는 전체 원 입력 범위**를 사용하는 local-context probe.
- 필요하면 Conv 직후 feature의 probe.

**kernel 3에서 \(d\ge3\)이면 충분하다는 초안은 틀립니다.**

patch 길이 8, stride 4에서는 Conv가 보는 세 patch의 원 sample 합집합이 **16 sample**입니다. 세 token 전 patch는 그 합집합과 여전히 **4 sample을 공유**합니다.

- \(d=3\): token index상 Conv tap 밖이지만 raw sample은 일부 겹침.
- **\(d\ge4\): 직접적인 raw sample 겹침 없음.**
- MIT-BIH의 patch 32 / stride 16도 같은 비율이므로 같은 경계입니다.

이는 기존 Codex 원문에도 이미 지적돼 있습니다. `docs/MODI_PROJECT_LOG.md:21673`.

더구나 \(d\ge4\)에서도 **자기상관·주기성·window 정규화** 때문에 local Conv가 과거를 예측할 수 있습니다. 따라서 “Conv에서는 과거가 전혀 복원되지 않아야 한다”는 판정은 부적절합니다. **전체 local 입력으로 설명되는 수준을 넘어서는지**, 그리고 **동일 weight의 state 차단으로 그 추가 정보가 사라지는지**를 봐야 합니다.

기존 probe의 “평균 결정계수 \(R^2\) 차이 ≥ 0.05, 12쌍 중 10쌍 이상 양수” 규칙을 새 비교에도 사전 지정할 수 있습니다. 다만 새로 만든 local-context 기준과 \(d=4\)부터의 판정은 **새 설계**로 명시해야 합니다. 여러 lag를 본 뒤 유리한 것만 고르지 말고, 같은 anchor 위치·동일한 probe fitting 규칙을 사용해야 합니다.  
근거: `NSMT/nsmt_flif_v1/classification/probe_recall.py:15`, `:23`.

추가로 학습 전 Conv를 비교한다면, identity 초기화는 과거 tap이 0이라는 사실을 반드시 밝혀야 합니다. 이것만으로 “학습 전 기억은 LIF만의 장점”이라고 하면 초기화 차이를 비교하는 셈입니다.

### 4.5 결과별로 허용되는 문장

| 결과 | 쓸 수 있는 문장 | 피해야 할 확대 해석 |
|---|---|---|
| Conv가 있는 기준 model이 Conv가 있는 기억 없는 대조보다 사전 기준만큼 우수 | “동일한 local 문맥을 제공한 조건에서도 token 간 neuron state가 추가 예측 이득을 보였다.” | 모든 Conv보다 우수하다 |
| 성능 차이는 불명확하지만, 직접 겹침 없는 lag에서 local-input probe와 state 차단 대조보다 recall이 좋음 | “Neocortex state에는 시험한 local 입력 범위만으로 설명되지 않는 추가적인 과거 정보가 선형적으로 읽혔다.” | 그 정보 때문에 정확도가 좋아졌다 |
| Conv를 추가한 기억 없는 대조·Neocortex 제거 model이 개선되고, 기준 model과의 남은 차이가 불명확 | “시험한 조건에서 local convolution이 성능 격차를 줄였으며, Neocortex의 추가 이득은 검출되지 않았다.” | Neocortex의 이득은 전부 local 문맥 때문이다 |
| Conv 추가 후에도 기준 model–기억 없는 대조의 격차가 유지됨 | “시험한 kernel 3 local convolution은 recurrent state의 관찰된 이득을 대체하지 못했다.” | local Conv는 기억을 대체할 수 없다 |
| 기준 model + Conv만 개선 | “추가 local filtering과 Neocortex를 결합한 model이 개선됐다.” | Conv가 Neocortex 기억을 강화했다 |
| Conv가 모든 model에서 개선 기준 미달 | “시험한 Conv 설정의 추가 이득은 확인되지 않았다.” | Conv와 Neocortex가 같은 일을 한다 |

“parameter 추가 없이 더 먼 과거를 담는다”는 문장도 다음처럼 좁히는 것이 맞습니다.

> **기억 없는 대조와 동일한 학습 parameter를 유지하면서 token 간 state 전달을 허용하면, 시험한 local 범위 밖의 정보가 추가로 읽힐 수 있다.**

이는 **Conv보다 parameter가 적다**, **계산·state 저장 비용이 없다**, **모든 과거를 보존한다**는 뜻이 아닙니다.

## 5. Claude 초안 1–4의 오류와 누락

| 초안 | 감사 판정과 수정 |
|---|---|
| **1. 같은 일을 한다는 표현은 과함** | **핵심 방향에 동의합니다.** 다만 branch에는 reset이 없고 soma에만 reset이 있습니다. branch 자체는 선형 지수 필터입니다. 또한 기준 model은 연속값 shortcut과 최종 membrane query를 사용하므로 “spike로 다음 층에 넘긴다”만으로 설명하면 부족합니다. “모든 token을 누적한다”는 구조적 의존성이지 모두 복원 가능하다는 보장이 아닙니다. |
| **2. 두 번째가 부정확함** | **동의합니다.** attention을 추가해야 합니다. 다만 patch 겹침은 sample 공유, flat head는 위치별 readout, attention은 내용 혼합입니다. 이들을 모두 같은 종류의 시간 기억 경로로 세면 또 다른 과장이 됩니다. |
| **3. Conv 자체보다 대조 가치가 있음** | **동의합니다.** Spikformer의 Conv position embedding도 확인됐고, SeqSNN에는 시간 축 Conv position encoding 구현도 있습니다. 하지만 “기준 model ≥ Conv”만으로는 recurrent memory의 추가 성능 이득을 입증하지 못합니다. 또한 **\(d\ge3\)의 경계, parameter 추가 없음의 기준, Conv 추격 시 local 문맥이 원인이라는 단정**은 수정해야 합니다. |
| **4. token을 접기 전에 Conv·identity 초기화** | **제안 위치에는 동의합니다.** 같은 Conv 결과가 두 경로에 전달되도록 하고, 예측 wrapper의 별도 실행 경로도 포함해야 합니다. 공통 초기 weight·난수 상태를 맞추고, probe target은 **Conv 적용 전 원 patch**로 보존해야 합니다. “state 끄기”가 Conv 문맥까지 지우지 않는지도 확인해야 합니다. |

추가로 빠진 핵심은 다음입니다.

- **Conv의 수용 범위는 한 층·dilation 1이라는 조건의 값입니다.** 여러 층이나 dilation을 사용하면 범위가 커집니다. 한 kernel 3 후보의 실패를 Conv 일반의 한계로 주장할 수 없습니다.
- **저렴함은 실제 전체 비용으로 판정해야 합니다.** parameter 수만으로 energy를 결론 내릴 수 없고, 현재 비용 집계와 구현 복잡도에도 위에서 설명한 차이가 있습니다.
- **기억을 담음, 교란에 민감함, 재학습 시 이득이 있음은 별개입니다.** 이미 완료된 학습 전 probe·과거 방향 제거·continuous-query 대조 결과까지 함께 설명해야 합니다.
- **분석의 novelty도 자동으로 확보되지는 않습니다.** “Conv와 비교했다”보다, local 입력·query 구조·state 전달을 구분하고 어떤 기억 주장이 성립하는지 보여 주는 것이 contribution의 내용이 돼야 합니다.

## 확인하지 못한 것

- 제안한 Conv model의 정확도·발화율·energy·recall 결과: **not run**.
- 저장 checkpoint의 독립 재평가와 기존 수치 결과 재현: **not run**. 이번에는 code와 기록을 확인했습니다.
- 현재 population LIF의 실행 시간·메모리 사용량 측정, 선형 recurrence 구현과의 수치 비교: **not run**. 복잡도 지적은 확인한 실행 code의 정적 분석입니다.
- Conv와 Neocortex의 성능 동등성·비열등성: 현재 기록으로는 입증되지 않았습니다.
- SeqSNN 현재 position 옵션 전체가 ICML 2024 당시 실험에 사용됐는지: 당시 commit·설정까지 대조하지 않았습니다.
- “이 분석이 최초다”라는 전 분야 novelty: 확인하지 않았습니다.
- 실측 hardware energy와 MIT-BIH split의 환자 단위 독립성: 이번 감사 범위에서 확인하지 않았습니다.