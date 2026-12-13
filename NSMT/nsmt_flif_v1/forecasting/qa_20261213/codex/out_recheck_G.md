(가) **fillpos / causal: 실행 결과 사용 가능.** 감사한 측정 코드에서 전체 재실행 사유는 발견하지 못했습니다. 다만 **검증기 수정 후 기존 행 재검증·재집계가 필요합니다.**
(나) **qa13_diag: 수정 후 승인.** Loss·BatchNorm 수정과 새 gradient/baseline 계산은 타당하지만, 결과 검증은 아직 불완전합니다.

HEAD `beee79650`의 코드와 관련 학습·model 구현을 직접 대조했습니다. 전달한 diff 세 개를 메모리에서 적용한 결과도 감사 대상 코드와 일치했습니다. 파일 생성·수정은 하지 않았습니다.

| 우선순위 | 파일:줄 | 무엇이 틀렸는가 | 어떻게 고치는가 |
|---|---|---|---|
| **P1** | [fillpos_eval.py:415](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/fillpos_eval.py:415), [435](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/fillpos_eval.py:435) | **내부 schema·범위 검증이 미완성입니다.** Branch 네 개를 모두 `{}`로 바꾸거나, variance·norm을 음수로 만들거나, 첫 token 해독 R²를 2, zero-token share를 7로 바꿔도 통과했습니다. `n_layers`도 행 자체의 값을 믿으며 fit/score 표본 수는 기록하지 않습니다. | Branch 내부 필수 key와 수치 범위를 검사하십시오. R²는 ≤1, share는 [0,1], variance·norm·gate error는 ≥0이어야 합니다. Layer 수는 선택된 config와 대조하고 표본 수·선택 정보를 기록하십시오. |
| **P1** | [causal_eval.py:504](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/causal_eval.py:504), [523](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/causal_eval.py:523) | **판정에 쓰는 값의 범위·상호 일관성을 검사하지 않습니다.** `n=4096, n_flip=5000, flip=0`, 음수 standard error, 빈 untrained `d_rel`이 통과했습니다. 모든 위치 변화량이 0인데 `carried=1`인 행도 통과합니다. 이런 모순된 행으로 세 주요 판정의 조건을 충족시킬 수 있습니다. | 정수 count, `0≤n_flip≤n`, `flip=n_flip/n`, nonnegative norm·standard error, 모든 위치 배열 길이를 검사하십시오. `d_rel=d/spread`, `carried=mean(d_rel[r+1:])` 등은 저장된 값에서 재계산하십시오. |
| **P1** | [qa13_diag.py:766](/home/yschoi/codex_audit_qa13_20261213/G/qa13_diag.py:766), [777](/home/yschoi/codex_audit_qa13_20261213/G/qa13_diag.py:777), [799](/home/yschoi/codex_audit_qa13_20261213/G/qa13_diag.py:799) | **공통 식별자는 강화됐지만 part 내부 검증은 여전히 불완전합니다.** Readout의 `pre.dist` 삭제, relative position bias의 `restore.metric_dev` 삭제, macro-F1=150%, 음수 task loss·gradient norm, 임의 loss/gradient ratio, 빈 class weight 배열이 통과했습니다. 일부는 요약 단계에서야 오류가 나고 일부는 잘못된 수치 그대로 보고됩니다. Replay tolerance도 행의 값을 그대로 신뢰합니다. | 각 nested object의 필수 key·type·범위·예상 module 집합을 검사하십시오. Loss/gradient ratio와 metric 변화량을 재계산하고, class weight 길이·값을 검증하십시오. 복원 오차와 replay tolerance도 등록된 계산 규칙에 대조해야 합니다. |
| **P2** | [qa13_diag.py:776](/home/yschoi/codex_audit_qa13_20261213/G/qa13_diag.py:776), [790](/home/yschoi/codex_audit_qa13_20261213/G/qa13_diag.py:790) | **정상적인 zero attention count를 거절합니다.** 실제 counter 경로는 module이 호출되고 key/value가 binary여도 addition count가 0일 수 있습니다. 이를 측정하는 진단에서 `adds_per_sample > 0`은 불필요한 성공 조건입니다. 메모리 내 반례도 거절됐습니다. | Count는 ≥0으로 검사하고, 실행 여부·counter 완전성은 호출 수와 별도 gate로 확인하십시오. |
| **P2** | [qa13_diag.py:150](/home/yschoi/codex_audit_qa13_20261213/G/qa13_diag.py:150) | **`source_clean()`이 code와 무관한 파일 때문에 실행을 거절할 수 있습니다.** Tracked 검사 범위에는 문서·결과도 포함됩니다. 이 환경에서 untracked 검사 명령은 제외하려던 `results/assessment/.../append_documents.py`도 반환했습니다. | 평가 source와 의존 source를 명시적으로 검사하십시오. Untracked 후보는 경로 구성요소로 runtime 결과 디렉터리를 제외하고, 진단 파일 자체가 tracked인지도 확인하십시오. 기존 artifact 삭제로 해결하면 안 됩니다. |
| **P2** | [qa13_diag.py:689](/home/yschoi/codex_audit_qa13_20261213/G/qa13_diag.py:689), [698](/home/yschoi/codex_audit_qa13_20261213/G/qa13_diag.py:698) | **Zero gradient의 undefined 값을 정상 수치처럼 기록합니다.** 한 gradient norm이 0이면 cosine은 정의되지 않는데 0으로 기록됩니다. Task gradient가 0이면 ratio도 `1e-30`으로 나눈 수치가 됩니다. 제공 smoke의 nonzero 값에는 해당하지 않습니다. | Zero-norm batch와 unused parameter 수를 기록하고, undefined cosine·ratio를 별도로 표시하십시오. Cosine 평균에는 유효 batch 수를 함께 남기십시오. |
| **P3** | [qa13_diag.py:921](/home/yschoi/codex_audit_qa13_20261213/G/qa13_diag.py:921), [928](/home/yschoi/codex_audit_qa13_20261213/G/qa13_diag.py:928) | Markdown 표 header의 `|constant|`, `|x|`가 열 구분자로 해석되어 열 수가 어긋납니다. | `absolute constant`, `mean absolute input`처럼 바꾸거나 pipe를 escape하십시오. |

위 **P1은 결과 검증·승인 경로의 결함**입니다. 현재 생성 코드가 그 잘못된 값을 계산한다는 증거는 아닙니다. 따라서 기존 원측정을 보존하고 검증·집계를 보완하는 것이 맞습니다. 누락되거나 실제 gate에 실패한 행이 발견되면 해당 행만 재측정하면 됩니다. 검증기 수정 commit을 기존 행의 `eval_sha`에 덮어쓰지 말고, 원 평가 commit과 검증 commit을 구분해야 합니다.

감사 E의 11개 항목은 다음과 같이 확인했습니다.

| E 항목 | 재감사 결과 |
|---|---|
| 1. 결과 schema·gate | **부분 해결.** 중복 JSON key, 잘못된 평가 SHA, 누락 family, 짧아진 위치 배열, 실패한 주요 gate는 거절합니다. 위 표의 내부 검증 결함은 남았습니다. |
| 2. Checkpoint 대응 | Config의 seed/dataset 대조와 causal의 전체 test-set baseline 재현 gate를 확인했습니다. 다만 checkpoint 파일 hash를 남기는 구현까지 추가된 것은 아닙니다. |
| 3. 초기조건 interaction 주장 | **수정 확인.** 관측 사실 label로 좁혔고 seed별 효과 차이를 별도로 계산합니다. |
| 4. 첫 token target | **수정 확인.** 주 비교에 공통 pre-embedding 첫 token을 사용합니다. Electricity Transformer Temperature에서는 window-normalized token입니다. 각 model 자신의 입력 전류 target은 별도 보고합니다. |
| 5. Prediction 영향·task 방향 | **수정 확인.** Flip count와 분모, source별 paired margin 차이의 standard error를 기록합니다. 최소 경로 존재와 관측된 평균 방향이라는 해석도 맞습니다. |
| 6. 다른 sample 대조 | **수정 확인.** Size-matched라는 주장을 제거했고 표현 및 query 공간의 perturbation norm을 기록합니다. |
| 7. 변경 token 검사 | **수정 확인.** 모든 batch를 검사하며, 예상 token 집합 밖 변화와 sample의 no-change 비율을 확인합니다. |
| 8. Forecasting 보고 범위 | **수정 확인.** Fill 분석은 수치만 생성합니다. Causal도 해당 과제의 판정 boolean을 생성하지 않으며 amplitude 설명과 실행이 일치합니다. |
| 9. 학습 전 대조 | **수정 확인.** 절대 변화량과 정규화 spread를 함께 저장합니다. |
| 10. 영향 행렬 방향 | **수정 확인.** 행=source, 열=target이며 과거 영역 `t<s`를 검사합니다. |
| 11. Backend 정책 | **주요 수정 확인.** cuDNN 정책을 process 시작에 고정하고 untrained model 생성 후 확인합니다. Shard 간 실제 수치 재현성은 **not run**입니다. |

감사 F에서는 **class-weighted task loss와 eval 전 BatchNorm 복원이 올바르게 수정됐습니다.** 전체 training file의 class count를 label과 대조하고 실제 학습의 `get_class_weights()`를 사용합니다. Eval pass 전에 BatchNorm을 복원·확인하며, `finally` 복원과 마지막 전체 `state_dict` 비교도 유지합니다.

Native permutation 정책 기록, relative position bias 복원 후 finite 검사·table equality·MIT-BIH 예측 label equality, model에서 찾은 Neocortex neuron 전체의 time-constant 검사, mean absolute error 열과 cell 식별자 추가도 확인했습니다. Attention count의 float32 rounding은 계산 자체를 고친 것은 아니지만, **정확한 정수 count가 아니라는 보고 제한은 적절합니다.** 결과 검증과 source 검사는 위 표처럼 부분 해결입니다.

새 gradient 측정은 **nonzero gradient 조건에서 계산 경로가 맞습니다.**

- 측정 parameter는 `encoding_neo`와 `time_block`의 `requires_grad=True` parameter입니다. 그 안의 linear weight, BatchNorm affine parameter, trainable neuron parameter를 포함하고, **self-distillation decoder·hippocampus·task head는 제외**합니다.
- Task loss와 λ×self-distillation loss를 **같은 forward graph**에서 미분합니다. 첫 `autograd.grad(..., retain_graph=True)`가 공유 graph를 보존하고 두 번째 호출이 이를 사용합니다. Hook의 `detach()`는 보고용 사본에 적용되므로 loss graph를 끊지 않습니다.
- `allow_unused=True`의 `None`을 norm·dot product에서 제외하는 것은 해당 parameter의 gradient를 0으로 취급하는 것과 같습니다. 다만 예상치 못한 graph 단절을 알아보려면 parameter 이름과 unused count가 필요합니다.
- `.grad` 축적이나 optimizer step은 없습니다. Spike 경로의 값은 실제 구현의 **surrogate gradient**이며, 불연속 spike 함수의 수학적 미분을 측정한 것은 아닙니다.
- 같은 forward를 쓰므로 두 gradient는 같은 batch statistics와 같은 permutation을 공유합니다. 이는 **BatchNorm train mode, Dropout-off, 고정 batch 구성에서의 objective 비교**입니다. 실제 학습 중 gradient 평균이나 checkpoint eval-mode gradient는 아닙니다.

보고되는 gradient ratio와 cosine은 정확히 다음입니다. \(g_b\)는 batch \(b\)의 Neocortex parameter gradient입니다.

\[
\text{gradient ratio}
=\frac{\sum_b\|\nabla_\theta(\lambda L_{\mathrm{distill},b})\|_2}
       {\sum_b\|\nabla_\theta L_{\mathrm{task},b}\|_2},
\qquad
\text{cosine}=\operatorname{mean}_b\cos(g_{\mathrm{task},b},g_{\mathrm{distill},b}).
\]

따라서 **평균 gradient vector의 norm 비율도, batch별 ratio의 평균도 아닙니다.** 평균 cosine이 0에 가깝다는 사실만으로 모든 batch에서 두 gradient가 직교한다고 말할 수도 없습니다.

Baseline 정의도 맞습니다. Detached hippocampus target을 \(T_{btd}\)라 하면:

| Baseline | 실제 계산 |
|---|---|
| Zero prediction | \(\operatorname{mean}(T^2)\) |
| Unit별 평균 prediction | \(\mu_d=\operatorname{mean}_{b,t}T_{btd}\)에 대한 mean squared error |
| 위치·unit별 평균 prediction | \(\mu_{td}=\operatorname{mean}_bT_{btd}\)에 대한 mean squared error |

각 평균은 **현재 batch의 target에서 추정**합니다. Forecasting의 batch 축에는 window와 channel이 함께 접혀 있습니다. 별도 training split에서 학습한 out-of-sample baseline은 아닙니다. Decoder output과 target으로 loss를 double precision에서 재계산하는 gate도 실제 loss와 대응합니다.

제공된 smoke 로그에서 확인한 값은 다음과 같습니다.

| 제공 smoke | λ×distillation / task loss | Gradient norm 비율 | 평균 cosine | Distillation MSE | 위치·unit 평균 baseline |
|---|---:|---:|---:|---:|---:|
| MIT-BIH | 12.3697 | 0.2283 | 0.00541 | 0.0184574 | 0.0445963 |
| Forecasting | 0.2292 | 0.8385 | 0.10821 | 0.0606144 | 0.0839784 |

이 수치로는 **“해당 checkpoint와 진단 조건에서 decoder가 in-batch 위치·unit 평균 prediction보다 낮은 reconstruction error를 보였다”**, **“두 objective의 Neocortex gradient norm 비율이 각각 약 0.228과 0.839였다”**고 쓸 수 있습니다. Baseline 대비 MSE 감소는 각각 약 58.6%, 27.8%입니다.

반면 **self-distillation이 학습을 지배했다**, **task optimization을 개선했다**, **장기기억이나 causal retention을 만들었다**, **ablation보다 reconstruction 능력이 우수하다**는 결론은 낼 수 없습니다. Optimizer state·parameter update·학습 trajectory를 측정하지 않았고, ablation마다 teacher target도 달라집니다. 순서 섞기 model의 train/eval 차이는 native permutation 정책까지 포함하므로 BatchNorm만의 효과로 읽을 수 없습니다.

수행한 검사는 source·diff 대조, 메모리 내 Python 구문 검사, 실제 검증 함수의 정상·반례 검사, 첨부 smoke 판독입니다. 기존 감사의 누락 family·짧은 위치 배열·누락 replay gate·잘못된 식별자 반례가 이제 거절되는 것도 확인했습니다. **GPU 재실행, 전체 checkpoint 평가, relative position bias·time-constant 새 smoke, 학습 중 변화 추적은 not run**입니다. 실행 중인 분리 worktree 경로는 이 환경에서 열리지 않아 **현재 산출물 전체의 완전성·실행 source 직접 확인도 not run**이며, 위 재실행 판정은 감사한 코드에 대한 판정입니다.