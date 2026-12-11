**현재 계획은 수정 후 실행하는 것이 적절합니다.** `fill`의 핵심 수식과 아이디어 A의 tensor 재배열은 타당합니다. 다만 **ETTh2의 Neocortex 깊이, 새 flag 전달 경로, auxiliary loss의 적용 범위, donor의 미래 구간 혼입, 위치 복원 비율의 정의**는 실행 전에 고쳐야 합니다.

감사 기준은 `exp/nsmt-flif-neo`, commit `2c151cfa2`입니다. 감사 도중 외부 작업으로 대상 파일 일부가 변경되어 이후 검토는 해당 commit에 고정했습니다. 아래 코드 행 번호도 그 commit 기준입니다. 파일 생성·수정·기록 추가는 하지 않았으며, 학습과 계획된 구현 점검은 **not run**입니다.

**먼저, 모든 데이터셋에 Neocortex neuron이 세 개 있다는 전제가 틀립니다.**

[ETT runner](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/scripts/run_ett_dual.sh:204)는 ETTh2에만 `--time_layers 1`을 지정합니다.

| 대상 | Neocortex embedding neuron | Neocortex 층 | 마지막 spike |
|---|---:|---:|---|
| MIT-BIH | 1개 | 2개 | `Mem[1]` |
| ETTh1 / ETTm1 / ETTm2 | 1개 | 2개 | `Mem[1]` |
| **ETTh2** | **1개** | **1개** | **`Mem[0]`** |

따라서 실험 1·2는 **embedding과 실제 존재하는 모든 Neocortex 층**, 실험 4는 **`Mem[-1]`의 spike**로 정의해야 합니다. ETTh2를 두 층으로 바꾸면 저장 기준과 다른 architecture가 되어 이번 비교의 공정성이 깨집니다.

**실험 1의 `pred + v0`는 조건을 명시하면 정확합니다.**

[neurons.py](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/neurons.py)의 405행은 초기 branch를 0으로 만들고, 494행의 predictor는 초기값 항 없이 과거 증분을 합산합니다. token \(t\) 처리 후 상태를 \(u_t\), 초기값을 \(v_{\mathrm{init}}=u_{-1}\)로 쓰면 필요한 식은 다음과 같습니다.

\[
u_t=v_{\mathrm{init}}+\sum_{j=0}^{t}b_{t-j}f_j,\qquad
f_j=\frac{I_j-u_{j-1}}{\tau}.
\]

`alpha=1`, `step=1`, **full history**이면 모든 \(b_d=1\)이므로

\[
u_t=u_{t-1}+\frac{I_t-u_{t-1}}{\tau}.
\]

따라서 \(u_{-1}=I_0\)이면 첫 drift는 0이고 \(u_0=I_0\)입니다. 일정한 neuron 입력 전류에서는 branch가 계속 그 전류를 유지합니다.

다음 조건을 허용 검사에 추가해야 합니다.

- 실제 neuron의 `alpha == 1`, `method == 'pred'`, `memory is None`, `step == 1`, `has_soma == True`.
- `encoding_neo`와 `time_block` 내부만 변경. 기준 runner는 hippocampus도 `LIFNeuron`으로 바꾸므로 **model 전체의 `LIFNeuron` 탐색으로 설정하면 안 됩니다.**
- 초기값은 forward별 지역 상태로 보관하고, 입력과의 gradient 연결을 유지합니다. `detach()`하거나 이전 batch의 초기값을 재사용하면 다른 실험입니다.
- 기본 경로에는 초기값 덧셈 자체를 추가하지 않아야 합니다. flag가 꺼졌을 때 기존 연산 순서를 유지해야 bitwise parity 요구와 맞습니다.

`fde_memory > 0`인 truncated predictor는 오래된 증분을 버리므로 `alpha=1`이어도 일반적인 Euler recurrence와 같지 않습니다.

`alpha < 1`이어도 **Caputo predictor의 비영 초기조건에는 동일하게 `+v_init`이 필요**합니다. 달라지는 것은

\[
b_d=\frac{h^\alpha}{\Gamma(\alpha+1)}
\left((d+1)^\alpha-d^\alpha\right)
\]

이며, Euler recurrence로 환원되지 않습니다. GL까지 지원하려면 단순 상수 덧셈이 아니라 **\(u-v_{\mathrm{init}}\)에 대한 convolution과 초기조건 보정**이 필요합니다. 이번 실험에서 GL을 거절하는 것은 적절합니다.

다만 “첫 token이 오래 이어져 온 정상 상태”는 **branch에 한정된 설명**입니다. soma는 0에서 시작하고 발화·reset이 남습니다. 또한 아래층 spike가 변하면 위층 입력 전류도 변합니다. 따라서 “일정한 입력 유지” 검사는 각 neuron에 일정한 전류를 직접 넣는 검사여야 하며, 전체 network에 일정한 raw input을 넣는 검사와 구별해야 합니다. `fill`이 위치 신호 전체를 제거한다고 표현해서도 안 됩니다.

**실험 2의 변환은 맞지만, Euler에 대한 설명은 고쳐야 합니다.**

\[
1-\frac1{\tau_{\mathrm{eff}}}=e^{-1/\tau}
\]

를 만족시키는 제안 값은 타당합니다. 다만 “Euler에서 \(\tau\le1\)은 불가”는 부정확합니다. 단위 step의 비발화 branch에서 \(\tau=1\)은 이전 상태를 즉시 잊는 경우이고, \(0.5<\tau<1\)은 감쇠 계수가 음수인 진동성 수렴입니다. 이번 선택의 정확한 이유는 **양의 exponential decay를 유지하면서 짧은 시간 상수를 구현하기 위해서**입니다.

이는 네 개의 별도 실험이 아니라 **네 time constant를 가진 하나의 population 설정**으로 읽힙니다. 그러므로 15 run 계산은 맞습니다. [build_neo_neuron과 생성 경로](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/layers.py:635)는 같은 `pop_taus`를 embedding과 Neocortex 층에 전달합니다. 다만 검사는 “세 개”가 아니라 앞 표의 실제 개수에 맞춰야 합니다. soma의 time constant는 이 변경 대상이 아닙니다.

**아이디어 A는 가능한 해석이지만, `u0`와 시간 축의 의미를 사전 등록에서 더 명확히 해야 합니다.**

제안한

`[T_h,B,N,D] → [N,T_h·B,1,D] → [N,B,T_h,D]`

재배열은 맞습니다. 기존 `Block.forward`도 마지막 tensor의 stream 축을 hippocampus step 축으로 돌려놓을 수 있습니다. 다만 의미는 다음과 같습니다.

- hippocampus block 하나에 대해 **한 번의 vectorized 호출로 네 개의 독립적인 token-state trajectory**를 계산합니다.
- `T_h` 사이에는 neuron state를 전달하지 않습니다.
- “Neo가 한 번 돈다”는 호출 횟수 표현일 뿐입니다. Neocortex 층의 처리량은 네 stream분입니다.
- hippocampus block 두 개의 요구는 이번 범위에서 검증되지 않습니다. `depths == 1`을 강제하면 범위를 정직하게 제한할 수 있습니다.

`u0=pre_h`는 기존 membrane shortcut을 유지하는 **shared embedding 해석**으로 자연스럽습니다. 그러나 key/value Linear의 입력은 spike `s_h`이고, `pre_h`는 그보다 앞선 연속값 전류입니다. 따라서 원문의 “같은 것이 Neo에 들어간다”만으로 `u0=pre_h`까지 유일하게 결정되지는 않습니다.

계획에는 다음처럼 적는 것이 정확합니다.

> Hippocampus embedding을 공유하여 그 spike를 Neocortex 첫 Linear에, pre-neuron current를 membrane shortcut의 초기 stream에 제공한다.

이는 “spike만 공급하는 변경”보다 넓은 정의입니다. `pre_h`가 기존 `encoding_neo`에서 학습하던 전류를 대체한다는 점도 보고해야 합니다.

BN과 query 구현에는 다음 주의가 필요합니다. 근거는 [model.py](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/model.py)의 501·586·1335행 및 `SSA.forward`입니다.

- Neo BN은 이제 `N·T_h·B`에 대해 통계를 공유합니다. **독립적인 recurrent state**라는 뜻이지, 학습 중 stream들이 통계적으로 완전히 독립이라는 뜻은 아닙니다.
- `q_per_step`에서는 `kv.flatten(0,1)`을 BN이 받는 `[T_h·B,D,N]`으로 바꾼 뒤 원래 축으로 복원해야 합니다. 4차원 `kv`를 그대로 `BatchNorm1d`에 넣으면 안 됩니다.
- 기존 `q_direct`의 `kv[0]` 경로는 flag가 꺼졌을 때 그대로 유지해야 합니다. 반복된 값을 전체 step으로 BN 처리하도록 공통화하면 running variance와 수치 경로가 달라질 수 있습니다.
- `q_once=False`만으로는 해결되지 않습니다. 현재 `q_direct` 분기는 `q_once`와 별개로 `kv[0]`만 사용합니다.
- “step별 query가 반드시 서로 다름”은 올바른 invariant가 아닙니다. spike가 같거나 모두 0이면 같을 수 있습니다. 대신 synthetic 입력으로 **step 대응, state 분리, step permutation 대응**을 검사하십시오.
- 일반 task loss에서 hippocampus embedding에 gradient가 있다는 검사만으로는 새 연결을 검증할 수 없습니다. 기존 hippocampus 경로에서도 gradient가 옵니다. **query만으로 만든 scalar loss**에서 연결을 확인해야 합니다.

생성 및 global initialization 뒤 `encoding_neo`를 삭제하는 순서는 공통 parameter의 초기값과 RNG 순서를 보존하는 데 적절합니다.

**아이디어 B는 마지막 spike를 이용한 feature regression으로 해석하면 원문에 충실합니다.**

`TemporalBlock.forward`는 마지막 `forward_ms(..., mem=True)`에서 `(u, spike, membrane)`을 이미 얻고 membrane만 반환합니다. 그 **동일 forward의 마지막 spike**를 보관하는 것이 맞습니다. 앞서 지적한 대로 대상은 `Mem[-1]`입니다.

“Neo spike는 쓰이지 않는다”는 표현은 좁혀야 합니다. embedding과 중간층 spike는 다음 Linear에 쓰이며, 마지막 spike도 soma reset을 통해 이후 membrane에 영향을 줍니다. 정확한 표현은 **“마지막 spike에 별도 downstream readout/loss가 없다”**입니다.

제안 decoder는 activation이 없으므로 dropout을 제외하면 **rank가 최대 `D/8`인 linear decoder**입니다. MSE를 사용하는 **feature regression / online self-distillation**이지 KL divergence가 아닙니다.

target을 마지막 hippocampus block 출력의 `T_h` 평균으로 만들고 detach하면, auxiliary loss의 직접 gradient는 Neo와 decoder로만 갑니다. 단, 다음 구분이 필요합니다.

- **auxiliary gradient만 Neo와 decoder에 제한**됩니다. 전체 task loss는 hippocampus와 head도 계속 학습시킵니다.
- target은 Neo query의 영향을 받은 현재 network의 출력입니다. 독립적인 frozen teacher가 아닙니다.
- gradient 검사는 기존 gradient를 비운 뒤 kd만 backward해야 합니다. silent spike 때문에 일부 Neo parameter의 gradient가 0인 것은 가능합니다.
- 실제 optimizer update까지 “Neo만 변함”을 검사한다면 `grad=0`과 `grad=None`을 구별해야 합니다. AdamW는 0 gradient에도 weight decay를 적용할 수 있습니다.

**공통 구현 계획에는 다음 연결부가 빠져 있습니다.**

| 지점 | 필요한 수정·검사 |
|---|---|
| **flag 전달** | [load_model.py의 `_neo_kwargs`](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/load_model.py:8)에 새 model flag 전달이 필요합니다. `config.py`와 constructor만 고치면 실제 runner 실행에 적용되지 않습니다. |
| **Forecaster** | `Forecaster`는 `myModel.forward`를 호출하지 않습니다. [step_features](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/forecast_wrap.py:98)에 아이디어 A 경로와 아이디어 B의 마지막 hippocampus feature 보관이 모두 필요합니다. |
| **weak decoder** | 아이디어 A의 `[N,B,T_h,D]`를 기존 weak decoder에 넣으면 target의 stream 수와 달라 assertion이 실패합니다. `alpha=0`이어도 호출됩니다. 계획의 skip은 필요하며 validation에서도 적용되어야 합니다. |
| **validation 모드** | [MIT-BIH validation](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/train.py:146)는 `eval()`만 호출하고 `train_mode='training'`을 유지합니다. kd 계산을 `_training`에 무조건 넣으면 validation에서도 실행됩니다. 실제 `self.training`과 활성 flag로 제한하십시오. |
| **checkpoint 선택** | MIT-BIH 기본 cosine 경로는 마지막 epoch를 저장합니다. ETT는 validation L1으로 checkpoint와 early stopping을 정합니다. **kd는 training total에만 추가하고 이 선택 규칙은 유지**해야 합니다. |
| **optimizer** | decoder parameter를 기존 group에서 제외한 뒤 weight decay 1.0 group에 정확히 한 번 넣어야 합니다. `Forecaster`에서는 이름 앞에 `inner.`가 붙습니다. head weight decay 10과 decoder decay를 혼동하면 안 됩니다. |
| **checkpoint 로드** | 아이디어 A는 같은 flag로 embedding이 삭제된 구조를 재생성해야 합니다. 아이디어 B는 inference에서도 decoder key를 일관되게 처리해야 합니다. broad `strict=False`로 누락을 숨기지 말아야 합니다. |
| **기록·경로** | 새 flag, λ, decoder 설정을 config와 RESULT에 저장하고 경로를 격리해야 합니다. λ가 달라도 같은 폴더를 사용하는 충돌을 막아야 합니다. |

아이디어 B의 decoder 생성은 **기존 초기화가 끝난 뒤 forked RNG 안에서** 해야 합니다. 특히 ETT는 inner model 생성 **이후** forecasting head를 초기화하므로, inner model 끝에 decoder를 추가했다는 사실만으로 공통 parameter의 초기값이 보존되지는 않습니다.

λ calibration은 제안한 deterministic rule로 사용할 수 있습니다. 다만 MIT-BIH는 실제 **class-weighted cross-entropy**, ETT는 실제 **L1 task loss**를 사용해야 합니다. calibration forward는 BN 통계와 RNG를 바꾸므로 본 학습에는 새 model·sampler 상태로 시작해야 합니다. 데이터셋별 λ 다섯 개를 확정하고, 0·NaN·Inf인 분모는 중단 조건으로 두십시오. 초기 loss 비율 10%는 **gradient 비율이나 학습 전체의 비율 10%를 보장하지 않습니다.**

**energy 설명에는 두 가지 정정이 필요합니다.**

아이디어 A의 Neo Linear는 실제 입력 tensor 원소 수에 따라 추가 stream을 자동 집계합니다. 하지만 제거되는 Neo embedding, 증가하는 `q_bn` 처리량, 달라지는 firing rate가 함께 있으므로 전체 energy 증가량을 단순히 “Neo ×4”로 확정할 수 없습니다.

아이디어 B는 **decoder의 추가 inference 비용이 없다**고 말할 수 있습니다. 재학습으로 firing rate가 바뀌므로 **syops energy 자체가 불변인 것은 아닙니다.** 새 model에서도 측정해야 합니다.

또한 기존 syops에는 attention의 두 행렬곱이 빠져 있고, population LIF의 실제 predictor 재합산 비용과 neuron-energy 추정에도 차이가 있습니다. 이번 채택 기준은 요청대로 기존 syops를 유지하되, 이를 전체 실행 energy로 부르면 안 됩니다. 기존 [attn_ops.py](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/attn_ops.py:1)가 보완 집계를 제공합니다.

**분석 5는 유용한 intervention이지만, 현재 정의만으로 “위치는 그대로, 내용만 바꿈”을 완전히 만족하지는 않습니다.**

`swap`은 donor의 token 위치와 경과 step 수를 유지합니다. 그 점은 맞습니다. 그러나 동시에 다음을 바꿉니다.

- 과거와 현재 사이의 연속성·상관관계
- query의 크기·분산·방향
- 같은 sample에서 나온 token들 사이의 일관성
- 겹치는 patch가 공유하던 원 sample의 일관성

MIT-BIH patch 32 / stride 16과 ETT patch 8 / stride 4 모두 인접 patch가 절반 겹칩니다. donor의 마지막 과거 patch와 자기 현재 patch를 붙이면 원래 같던 중첩 구간이 불일치합니다. 따라서 하락은 **sample-specific history와의 일치에 대한 민감도**이지, 곧바로 “과거 내용만의 인과적 기여”는 아닙니다.

특히 다음 사항은 수정해야 합니다.

1. **ETT donor가 자기 forecast target 구간을 포함할 수 있습니다.**  
   `|i-j| ≥ 96`은 입력끼리의 overlap만 막습니다. 이후 test window가 donor이면 자기 H720 미래값이 donor 입력에 들어갈 수 있습니다. 최소한 donor 입력과 recipient의 **입력 및 예측 target 구간**의 중첩을 금지해야 합니다. 대칭적으로 `|i-j| ≥ 96+720`을 쓰는 것은 가능한 보수적 규칙입니다. causal 해석까지 하려면 과거 donor만 쓰는 조건을 별도로 정해야 합니다.

2. **전처리한 token을 교체해야 합니다.**  
   ETT는 window 전체의 mean/std로 정규화합니다. 원 window와 donor window를 각각 기존 방식으로 정규화·patching한 뒤 Neo 입력을 교체하고, hippocampus 입력 및 출력 denormalization은 자기 sample 것을 유지해야 합니다. hybrid raw window를 다시 정규화하면 현재 token까지 바뀝니다.

3. **donor는 sample·channel·draw별로 고정하십시오.**  
   한 draw에서 token마다 donor를 새로 뽑지 말고, batch 크기·shard 순서와 무관한 global index mapping을 사용해야 합니다. seed와 기준/fill model 사이에도 같은 mapping을 공유하는 것이 비교에 유리합니다.

4. **BN은 모두 frozen evaluation mode여야 합니다.**  
   training BN으로 prefix마다 다시 계산하면 자기 current와 과거 전류가 prefix 구성에 따라 달라집니다. 이는 내용 교체 외의 개입입니다.

5. **`fill`과 test-time `memoff`의 조합을 별도로 정의해야 합니다.**  
   학습용 허용 조건은 이 조합을 거절하지만 분석에는 필요합니다. 분석 helper에서는 각 1-step sequence를 그 token 자신의 전류로 초기화하는지 명시해야 합니다. fill model에는 아직 “기존 memoff 값”이 없습니다.

`donor=self → swap=base`는 좋은 검사입니다. 다만 prefix 길이를 바꾸면 Linear kernel의 수치 경로가 달라질 수 있으므로 수학적 동일성이 bitwise 동일성을 자동 보장하지 않습니다. 필요하면 **동일한 전체 token 길이로 Neo를 실행하고 해당 위치 출력만 취하는 방식**으로 kernel shape를 유지하십시오. self-donor만 특별 처리해서 identity 검사를 통과시키면 검증 가치가 없습니다.

**`posrestore`는 공정한 train-only 보정이지만, “위치 신호의 몫”이라는 이름은 과합니다.**

train set에서 평균을 계산하고 test에서 고정 사용한다면 test leakage는 아닙니다. 다만 복원하는 것은 **평균적인 위치별 query trajectory**입니다. 여기에는 초기 charging 외에도 ECG의 평균 morphology, padding, 위치별 입력 분포가 섞입니다.

아래를 사전 등록에 추가해야 합니다.

- 개입 지점을 **`q_bn` 이전 membrane 또는 이후 실제 query 중 하나**로 고정합니다. 평균 계산과 덧셈도 같은 지점에서 수행합니다.
- dataset·checkpoint별 평균을 구하고, ETT의 channel별 평균 사용 여부를 고정합니다.
- “8192 표본”의 단위를 명시합니다. 현재 ETT hourly train loader에서 입력 96 / H720의 window 수는  
  \(8640-96-720+1=7825\)입니다. **8192개의 서로 다른 window는 뽑을 수 없습니다.** 전체 7825개 사용 또는 window-channel 표본 추출을 미리 정해야 합니다.
- 선형 위치 분류기는 sample 단위로 train/test를 분리하고 위치별 표본 수를 맞춥니다. chance level은 MIT-BIH `1/11`, ETT `1/24`입니다.
- 현재 token 자체에서도 위치를 해독할 수 있으므로, 위치 decoding accuracy는 clock의 순수한 증거가 아닙니다. `memoff` 대조는 필수이고 raw/current-token probe도 권장합니다.

위치 복원 비율은 공통 error 지표 \(E\)—분류에서는 \(1-\text{macro-F1}\), 예측에서는 MSE—로 쓰면 명료합니다.

\[
P=\frac{E_{\mathrm{memoff}}-E_{\mathrm{posrestore}}}
        {E_{\mathrm{memoff}}-E_{\mathrm{base}}}.
\]

**분모가 0·음수·매우 작을 때는 판정 불가**로 해야 합니다. 임의의 작은 epsilon을 더해 비율을 강제로 만들면 안 됩니다. 분모의 최소 효과 크기와 유효 run 수 규칙을 사전 등록하고, 절대 성능 회복량도 함께 보고하십시오. 이 값은 비선형 network에서의 **recovery ratio**이며, 인과적으로 분해된 “위치 기여율”은 아닙니다.

또한 fill 뒤 위치 해독도나 비율이 반드시 감소해야 하는 것은 아닙니다. soma 초기화·reset, 첫 token의 잔존 영향, 데이터의 위치별 특성, 재학습에 따른 보상이 남습니다. 감소 여부는 가설의 예측으로 둘 수 있지만 필수 정합성 검사로 삼으면 안 됩니다.

**저장 suite 사용은 가능하지만, 재현 두 개만으로 전체 bitwise equivalence를 보장할 수는 없습니다.**

확인한 참조 행은 다음과 같습니다.

| 참조 | 대상 행 수 | 학습 sha |
|---|---:|---|
| MIT-BIH 기준 model | 3 | `ebcf18399` |
| MIT-BIH Neocortex 제거 model | 3 | `546d16ba5` |
| ETT 기준 model, H720 | 12 | `1bc86ed99` |
| ETT Neocortex 제거 model, H720 | 12 | `024e4ef91` |

따라서 “sha 둘 이상이면 중단”은 **전체 비교 자료에 일괄 적용하면 반드시 실패**합니다. 새 실험의 실행 code sha는 하나로 제한하고, 저장 참조는 위와 같은 **suite별 예상 sha**를 검사해야 합니다. 분석 실행 sha와 checkpoint 학습 sha도 별도 field여야 합니다.

두 재현 run은 유용한 end-to-end gate입니다. 그러나 ETTh1 하나로 ETTh2의 한 층 구조나 다른 embedding width·head 수까지 검증하지는 못합니다. 새 기준 학습을 늘리지 않으려면 다음 보강이 필요합니다.

- 저장 학습 sha와 수정 code의 기본 경로를 실제 dataset별 configuration에서 대조.
- 초기 parameter, BN buffer, RNG 상태, train/eval 출력, backward, optimizer 1-step 상태의 differential parity 검사.
- 분석 대상 저장 checkpoint 전체에서 원래 test metric 재현.
- 데이터 파일·환경·실제 resolved config·checkpoint 종류를 manifest로 고정.

“학습 1단계”가 driver의 첫 단계라는 뜻이면 문제없습니다. **optimizer 한 step만 학습한다는 뜻이면 최종 저장 RESULT 행과 비교할 수 없습니다.** 저장 행을 재현하려면 원래 전체 학습·선택 protocol을 실행해야 합니다. 또한 소수점 여섯 자리 metric 일치는 tensor의 bitwise 일치 증거가 아닙니다.

Neocortex 제거 model인 `spkall_lif`는 단순한 경로 삭제만 수행하지 않습니다. self-attention의 learned binary query 경로를 사용하므로 direct membrane query와 interface도 달라집니다. 전체 architecture 비교로는 유효하지만, 순수한 Neocortex 제거 효과의 대조라고 해석하면 안 됩니다.

**판정 문턱은 운영 규칙으로 사용할 수 있으나 statistical significance로 표현하면 안 됩니다.**

- MIT-BIH의 `0.5 %p`, `0.1 %p`는 F1 원 단위에서 각각 `0.005`, `0.001`입니다.
- “뚜렷한 차이”와 “채택”의 문턱이 다르므로 **뚜렷하지 않지만 채택**되는 결과는 가능합니다. 두 판정을 함께 보고하는 현재 방침은 맞습니다.
- 3 seed 중 2개, 12쌍 중 8개는 강한 통계적 증거가 아닙니다. 서로 관련된 ETT 데이터셋과 동일 데이터의 seed 반복을 독립적인 12개 dataset처럼 취급해서도 안 됩니다.
- ETT는 **쌍별 상대 변화율 평균**과 **평균 MSE의 상대 변화율**을 혼용하지 않아야 합니다.
- energy 1.5배의 집계가 평균 energy의 비율인지, 쌍별 비율 평균인지, 모든 쌍의 상한인지 정해야 합니다.
- 개선·채택의 주 비교 대상이 기준 model인지 Neocortex 제거 model인지 명시하십시오. 이번 변경의 효과 판정은 기준 model을 주 비교로 두는 것이 자연스럽습니다.
- donor draw 세 번은 각 seed 안에서 지표를 평균하고 변동도 보고해야 합니다. 이를 독립적인 추가 학습 seed로 세면 안 됩니다.

사전 예상은 탐색적 예상으로 적절합니다. 다만 `swap` 하락이 `memoff`보다 작다는 보장도 없고, 아이디어 A가 spike만 받는다는 설명도 `u0=pre_h`와 맞지 않습니다. 기존 결과를 바탕으로 예상했다는 점과, 효과가 작다는 예상 자체가 equivalence의 증거는 아니라는 점을 밝히면 됩니다.

62회는 **본 학습 60회와 전체 재현 학습 2회**의 수로 타당합니다. λ calibration 다섯 건, frozen-model 평가, linear probe fitting은 별도 작업량으로 기록해야 합니다.

| 우선순위 | 수정 사항 |
|---|---|
| **반드시 고칠 것** | ETTh2의 실제 한 층 구조를 반영하고 마지막 spike를 `Mem[-1]`로 정의 |
| **반드시 고칠 것** | `load_model._neo_kwargs`, 두 forward 경로, config 저장·로드·경로 격리까지 새 flag 연결 |
| **반드시 고칠 것** | fill에 full history·unit step·population soma 조건 추가; hippocampus 변경 금지 |
| **반드시 고칠 것** | 아이디어 A의 shared pre-current, step별 query, pooled BN 의미를 명시하고 기존 `q_direct` 분기 보존 |
| **반드시 고칠 것** | kd의 train-only 적용, task-only validation·checkpoint 선택, decoder RNG 및 optimizer group 분리 |
| **반드시 고칠 것** | ETT donor와 recipient target 구간 중첩 방지, 정규화·donor mapping·fill의 memoff 정의 고정 |
| **반드시 고칠 것** | 위치 복원 비율의 작은·음수 분모 처리, 8192 표본 단위, suite별 sha 및 집계 규칙 명시 |
| **권장** | dataset별 configuration과 3 seed의 기본 경로 differential parity; 공통 forecasting head 초기값까지 검사 |
| **권장** | swap 전후 query 평균·분산·norm, class/channel별 성능, 절대 복원량과 donor 변동 보고 |
| **권장** | 위치 해독에 current-token 대조 추가; syops 외 attention·neuron 비용 보완 보고 |
| **선택** | 과거 donor만 쓰는 분석, 현재 token과 분포를 맞춘 donor 분석, 추가 donor draw로 민감도 확인 |