수정 후 승인.

HEAD `7e1d204d9`의 코드는 `8f92bc66b` 판과 일치합니다. G 수정은 상당 부분 반영됐지만, **RESULT 재현 gate와 일부 내부 일관성 검사가 아직 불완전**합니다. 아래 반례는 검증기에서 실제로 통과했습니다. 이는 현재 측정 함수가 그 잘못된 값을 생성했다는 증거와는 구분해야 합니다.

파일 생성·수정과 `NSMT/docs/ASSESMENT.md` 추가는 하지 않았습니다.

| 우선순위 | 파일:줄 | 무엇이 틀렸는가 | 어떻게 고치는가 |
|---|---|---|---|
| **P1** | [qa13_diag.py:844](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/qa13_diag.py:844) | **Relative position bias의 RESULT 재현 gate를 재계산하지 않습니다.** `gate_result`의 범위만 검사합니다. Learned MSE/MAE가 약 `0.462591/0.432300`인데 선택된 RESULT가 `0.9/0.8`인 행도 통과했습니다. MIT-BIH에서도 learned macro-F1 `91.9%`, RESULT `10%`, gate `0`이 통과합니다. | Learned metric과 선택된 RESULT에서 오차를 직접 재계산하고, 허용오차 및 저장된 `gate_result`와 모두 대조하십시오. [추가 test:186](/home/yschoi/codex_audit_qa13_20261213/I/test_qa13_diag_rows.py:186)도 실제 RESULT metric을 붙여 검사해야 합니다. 현재 positive fixture에는 그 metric이 없습니다. |
| **P2** | [qa13_diag.py:862](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/qa13_diag.py:862), [871](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/qa13_diag.py:871), [880](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/qa13_diag.py:880) | **예상 module 집합을 검증하지 않습니다.** Time-constant fixture의 마지막 neuron을 삭제하고 `n_neurons=2`로 바꾸거나 neuron 이름을 중복시켜도 통과합니다. Relative position bias와 token-count 진단도 module 복제와 count 변경을 통과시킵니다. | 선택된 config/model에서 예상 module 이름·개수·head 수를 얻어 대조하십시오. Module 이름을 결과에 기록하고 누락·중복을 거절해야 합니다. `bn_in`의 존재 여부도 실제 BatchNorm 구성과 연결하십시오. |
| **P2** | [qa13_diag.py:916](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/qa13_diag.py:916) | **Zero-gradient 기록끼리 모순돼도 통과합니다.** 32개 batch 모두 task gradient가 0이라고 기록하면서 양수 평균 norm과 32개 유효 cosine을 유지해도 통과합니다. 모든 parameter가 unused인데 norm이 양수인 행도 통과합니다. [test:143](/home/yschoi/codex_audit_qa13_20261213/I/test_qa13_diag_rows.py:143)은 두 zero count가 0인 상태에서 `n_cos_batches=0, grad_cos=None`인 불가능한 조합을 정상 사례로 인정합니다. | Zero count·유효 cosine 수·평균 norm·unused count 사이의 관계를 검사하십시오. 특히 양쪽 zero count가 0이면 모든 batch에서 cosine이 정의돼야 합니다. Parameter count는 정수 및 실제 parameter 집합과 대조하십시오. |
| **P2** | [qa13_diag.py:715](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/qa13_diag.py:715), [894](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/qa13_diag.py:894), [914](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/qa13_diag.py:914) | **Loss ratio의 zero-denominator 처리는 남았습니다.** 생성 시 `1e-30`으로 나누며, 검증 시 task loss가 0이면 ratio를 자기 자신과 비교합니다. `task_loss=0, ratio=-123`도 통과합니다. Class weight도 `[999,999,999,999,999]`가 통과하여 학습 criterion과의 대응을 보장하지 못합니다. | Task loss가 0이면 loss ratio도 `None`으로 기록하고 요약에서 처리하십시오. Class count에서 `get_class_weights` 공식을 재계산해 대조하십시오. 현재 gradient ratio의 `None` 처리는 올바릅니다. |
| **P2** | [qa13_diag.py:790](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/qa13_diag.py:790), [798](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/qa13_diag.py:798) | **분포 통계의 상호 일관성이 부족합니다.** Readout에서 양수 firing rate인데 never-firing channel share가 1인 행, 기록된 최대 절댓값보다 터무니없이 큰 standard deviation, token-current 원소 수 `n=1.5`가 통과합니다. | Spike rate와 never-firing share의 관계, moment와 최대 절댓값의 관계를 검사하십시오. 원소 수는 정수이며 실제 sample·token·channel·time-step 구성에서 기대되는 값이어야 합니다. |
| **P2** | [사전 등록 초안:12](/home/yschoi/codex_audit_qa13_20261213/I/entry_prereg_diag.md:12), [72](/home/yschoi/codex_audit_qa13_20261213/I/entry_prereg_diag.md:72), [78](/home/yschoi/codex_audit_qa13_20261213/I/entry_prereg_diag.md:78), [82](/home/yschoi/codex_audit_qa13_20261213/I/entry_prereg_diag.md:82) | **일부 해석이 측정 범위보다 넓습니다.** 작은 평균 cosine은 batch별 직교를, 작은 최종 offset은 허용 범위의 충분함을 보장하지 않습니다. “같은 trajectory”는 checkpoint 내부 비교에만 적용됩니다. 또한 forecasting은 마지막 epoch가 아니라 **best-validation `checkpoint.pth`**를 읽습니다. | 아래 대체 문장을 반영하십시오. `qa13_diag.py` docstring의 “only the final checkpoint exists”도 수정해야 합니다. |
| **P3** | [qa13diag_run.sh:9](/home/yschoi/codex_audit_qa13_20261213/I/qa13diag_run.sh:9), [18](/home/yschoi/codex_audit_qa13_20261213/I/qa13diag_run.sh:18), [32](/home/yschoi/codex_audit_qa13_20261213/I/qa13diag_run.sh:32) | `RES`/`CLS`의 상대경로가 호출 위치가 아닌 **`cd` 후 classification 디렉터리**에서 해석됩니다. 기존 stdout 디렉터리는 검사하지 않아 LOG·진단 결과 폴더가 없으면 덮어씁니다. 존재 검사와 파일 생성도 원자적이지 않아 driver 자체의 동시 중복 실행은 보호하지 못합니다. | Root를 절대경로로 요구하거나 `cd` 전에 정규화하십시오. 기존 stdout도 검사하고, 중복 driver 실행 방지 lock과 shard 파일의 exclusive creation을 사용하십시오. |

G 지적 중 **중첩 필수 key·기본 범위, replay tolerance 공식, attention 합계·energy, metric 변화량, effective time constant·포화 수, zero attention 허용, 생성 단계의 undefined gradient cosine/ratio, Markdown header** 수정은 확인했습니다. 제공 fixture에서는 새로운 정상 행 거절을 발견하지 못했습니다. 다만 위 반례처럼 “모든 gate와 파생값을 재검증한다”는 설명에는 아직 못 미칩니다.

`source_clean()`은 문서·결과 변경을 제외하고 지정된 두 source tree의 tracked `.py/.sh`를 검사하도록 고쳐졌습니다. 전체 checkout의 청결을 뜻하지는 않습니다. Untracked 검사는 Git ignore 대상이 아닌 `.py`에 한정됩니다. Driver는 별도로 `.sh`도 검사하고, tracked 디렉터리 전체를 검사하므로 Python helper보다 엄격합니다.

Driver와 결과 root는 다음과 같이 판단합니다.

- `wait` 직후 종료 코드를 저장하므로 **각 shard 실패를 놓치지 않습니다.** 실패가 있으면 요약하지 않으며, 요약 명령의 실패도 비정상 종료로 전파합니다.
- **한 driver의 20 process 사이에는 파일명 충돌이 없습니다.** Part와 shard 번호가 모두 들어가고, 요약은 모든 shard 성공 후 순차 실행합니다.
- `build(..., grid_only=True)`는 판정 계산 전에 반환하지만, **전체 grid·재현 gate·RESULT schema·config·weight 검사를 생략하지 않습니다.** 어느 part든 전체 선택 집합이 완성돼야 실행됩니다.
- `RES`/`CLS`에서는 저장 run과 pool run의 **모든 필요한 `raw.txt`**를 찾습니다. Checkpoint는 각 RESULT의 절대 `dir`에서 읽으므로 저장 run과 pool run의 실제 artifact root가 달라도 괜찮습니다. 과거 `raw.txt`가 root에 없거나 절대 `dir`이 접근 불가능하면 실패합니다. 자동 fallback이나 경로 재배치는 없습니다.
- 출력이 **평가 checkout의 `forecasting/results/flif-v1-qa13-diag`**에 생기는 것은 구현과 계획에 맞습니다. 입력 root override와 출력 위치는 분리돼 있습니다.

사전 등록 초안의 변형 이름은 이제 맞습니다. **‘상수만’은 위치 성분 제거, ‘위치만’은 상수 성분 제거**입니다. Fixture의 mean squared error 변화율도 다음과 같습니다.

| Model | 상수만 | 위치만 | 전체 bias 제거 |
|---|---:|---:|---:|
| Neocortex 제거 | +2.82% | −0.56% | −0.13% |
| Memoryless Neocortex | +0.63% | −0.41% | **−0.65%** |
| Spikformer(DE) | +6.51% | +0.52% | +10.27% |

초안의 memoryless `−0.66%`만 반올림을 고치면 됩니다. 전체 model과 MIT-BIH의 relative position bias 결과는 이 fixture에 없으므로, 해당 부분은 관측 사실이 아닌 예상으로 남겨야 합니다.

고칠 문장은 다음을 권합니다.

- **Checkpoint·학습 범위:**  
  “Backbone 재학습 없이 저장 checkpoint를 진단한다. Forecasting은 best-validation checkpoint, classification은 저장된 마지막 epoch weight를 사용한다. Linear probe는 training subset에 별도로 적합하며, backbone 학습 trajectory는 측정하지 않는다.”

- **Readout:**  
  “각 checkpoint와 입력을 고정하고 마지막 neuron의 동일 입력 전류를 재생했을 때, 연속값 readout의 사전 고정 linear probe가 spike보다 높은 recall R²를 보였다.”  
  서로 다른 readout으로 **따로 학습한 세 model 사이에는 같은 trajectory라는 표현을 적용하지 않습니다.** 더 많은 정보량이나 정확도 이득도 뜻하지 않습니다.

- **Relative position bias:**  
  “‘위치만’의 평균 metric 변화가 작고 ‘상수만’에서 악화됐다면, 해당 checkpoint의 test-time intervention에서 위치 성분 제거에 더 민감했다고 보고한다.”  
  “상수 성분은 거의 쓰이지 않는다”는 삭제하는 편이 맞습니다. 평균 변화가 작아도 cell별 상쇄가 가능합니다. 또한 상수 성분은 단순 multiplicative scale이 아니라, 구현상 각 query 위치에 `c × Σ value`를 더하는 항입니다.

- **Learnable time-constant offset:**  
  “선택된 checkpoint에서 offset의 최종 순변위가 작고, 사전 정의한 saturation 기준에 닿은 branch가 적었다.”  
  “±1 범위로 충분했다”는 삭제하십시오. Saturation 비율의 분모는 **offset을 학습한 model의 branch만**으로 명시해야 합니다.

- **Self-distillation gradient와 baseline:**  
  “고정 training subset, BatchNorm train mode, Dropout-off 조건에서 정의된 batch cosine의 평균이 0에 가까웠고, batch별 gradient norm 합의 비율이 1보다 작았다.”  
  이는 batch별 직교, 실제 optimizer update의 영향, 학습 전반의 신호 크기를 뜻하지 않습니다. Gradient는 구현의 surrogate gradient입니다.  
  “해당 subset에서 decoder의 reconstruction error가 동일 batch의 위치·unit별 평균 prediction baseline보다 낮았다.”  
  Baseline은 **in-batch**이며, held-out generalization이나 ablation 간 공통 teacher 비교가 아닙니다.

- **Token-count 예상:**  
  46/11-token 비율의 비교 대상을 동일 seed·동일 Neocortex 조건으로 고정하십시오. Smoke의 `450,556 / 32,415`는 memoryless validation-fold model과 저장된 full readout model의 비교이므로, 계획된 matched comparison의 관측값은 아닙니다.

검증은 source·diff·fixture 대조, Python 구문 검사, `bash -n`, **원본 `check_row`를 메모리에 추출한 격리 검사 105 PASS**와 추가 반례 검사까지 수행했습니다. 의존 상수와 fixture 경로만 메모리에서 연결했습니다. **원본 test의 전체 import 실행, GPU 재측정, 20-process driver 실행, pool worktree의 실제 완전성·접근성 및 전체 checkpoint audit는 not run**입니다.