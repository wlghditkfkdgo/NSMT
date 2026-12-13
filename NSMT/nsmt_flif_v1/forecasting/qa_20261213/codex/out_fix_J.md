수정 후 승인

**I의 P1과 P3는 닫혔습니다.** P2의 zero-gradient 관계식, zero-denominator/class weight, 분포 검사는 수정됐지만, **실제 module·parameter 집합 대조는 부분 해결**입니다. 사전 등록에도 분모 오류가 하나 남았습니다.

아래 반례는 수정본 검증기에서 실제로 통과했습니다. `part_*`가 잘못된 측정값을 생성했다는 증거는 아닙니다.

| 우선순위 | 파일:줄 | 무엇이 틀렸는가 | 어떻게 고치는가 |
|---|---|---|---|
| P2 | [qa13_diag.py:906](/home/yschoi/codex_audit_qa13_20261213/J/qa13_diag.py:906), [924](/home/yschoi/codex_audit_qa13_20261213/J/qa13_diag.py:924), [938](/home/yschoi/codex_audit_qa13_20261213/J/qa13_diag.py:938) | **실제 module 이름과 대조하지 않습니다.** `pe` U1 및 `tok` lpn fixture에서 이름을 `head.fake_attention`으로 바꿔도 통과합니다. `teps`도 `not_a_model.encoding_neo.emb_lif.neuron`이 suffix 검사에 통과합니다. 기존 삭제·중복 반례는 차단됐습니다. | 선택 config로 재구성한 model의 정확한 이름 집합과 대조하십시오. 이번 대상은 MIT-BIH의 `data_block.{i}.ssa`, ETT의 `inner.data_block.{i}.ssa`입니다. Neuron 이름도 wrapper prefix까지 확인하십시오. |
| P2 | [qa13_diag.py:963](/home/yschoi/codex_audit_qa13_20261213/J/qa13_diag.py:963), [1061](/home/yschoi/codex_audit_qa13_20261213/J/qa13_diag.py:1061) | **실제 trainable parameter 집합 검사가 없습니다.** MIT-BIH kd fixture에서 parameter 하나를 삭제하고 `n_params=12→11`로 바꾸면 통과합니다. 세 seed에 동일하게 적용하면 `load()`도 통과합니다. 존재하지 않는 `encoding_neo.nonexistent_parameter`로 교체해도 통과합니다. | 재구성한 model의 `neo_params()` 목록과 정확히 대조하십시오. Prefix·유일성·seed 간 일치는 보조 검사입니다. |
| P2 | [entry_prereg_diag.md:44](/home/yschoi/codex_audit_qa13_20261213/J/entry_prereg_diag.md:44), [120](/home/yschoi/codex_audit_qa13_20261213/J/entry_prereg_diag.md:120) | **`teps` saturation 분모 180이 틀립니다.** ETTh2는 [`--time_layers 1`](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/scripts/run_ett_dual.sh:221)이므로 neuron이 2개입니다. 전체는 `(3 run × 2 + 12 run × 3) × 4 = 168 branch`입니다. | “모든 run에 neuron 3개”를 수정하고, 분모를 `teps` 행의 실제 branch 수 합으로 정의하십시오. 현재 계획에서는 168입니다. |

정상 행 거절 위험에 대한 확인은 다음과 같습니다.

- **Config/model:** runner와 저장 code상 요청한 key는 모두 생성됩니다. ETT의 `run_ett_dual.sh`와 `spkall_lif`용 `run_ett_mixer.sh`도 `classification/train_forecast.py → load_model.py → classification/model.py`를 사용합니다. `forecasting/model.py`·`ours.py`는 이번 selection 경로가 아닙니다. 전체/nqu/nml/spkall_lif 모두 attention module 수는 `num_layers`와 일치합니다.
- **`tok` 원소 수:** 실제 반복 축은 `time_steps`가 아니라 `body.T_h`입니다. 현재 pool은 `hippo_T=4`, `time_steps=4`여서 계산값이 맞습니다. 일반화하려면 `T_h`를 기준으로 삼는 것이 정확합니다.
- **`teps`:** `neo_neurons()`의 embedding 1개와 `Mem` 층별 1개는 검사 suffix와 맞습니다. ETTh2처럼 `time_num_layers=1`인 정상 2-neuron 행도 통과했습니다.
- **`kd`:** zero count는 batch norm의 정확한 0 여부이고, cosine은 양쪽 norm이 양수인 batch에서만 정의됩니다. 새 관계식은 생성 code와 일치합니다. Loss ratio의 `None` 처리와 class weight 재계산도 맞습니다.
- **`dist`:** channel은 `[sample, token, D]`의 마지막 `D`축입니다. 앞의 두 축을 합쳐 population std를 계산하고, `std < 1e-8`을 constant channel로 정의합니다. 따라서 새 spike 관계식 세 가지와 `std ≤ abs_max`는 타당합니다.

사전 등록 **2절은 위 두 집합 검사의 부분 해결 상태를 반영해야 합니다. 5절은 168 분모 수정이 필요합니다. 6절은 I의 권고를 반영했으며, 이전의 과도한 해석은 제거됐습니다.**

검증: 수정본 함수를 메모리에 추출한 격리 검사 **173 PASS**, 추가 반례·정상 행 검사, Python 구문 검사, `bash -n` 완료. 전체 import test는 Matplotlib cache 쓰기가 필요해 **not run**입니다. 실제 pool의 전체 `config.pt`·checkpoint 대조, GPU 재측정, driver 실행도 **not run**입니다. 파일 생성·수정 및 `NSMT/docs/ASSESMENT.md` 추가는 하지 않았습니다.