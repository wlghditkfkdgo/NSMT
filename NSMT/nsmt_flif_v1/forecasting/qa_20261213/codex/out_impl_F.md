**수정 후 승인.**

핵심 측정 경로는 대체로 맞습니다. 다만 **MIT-BIH task loss, eval BatchNorm 측정, 결과 요약의 검증**은 실행 전에 수정해야 합니다. Backbone을 optimizer로 학습하거나 과학적 verdict를 내리는 코드는 없습니다. Ridge probe fitting과 진단용 forward만 수행합니다.

기준 HEAD는 `beee79650a20237cc5f13303fbbbc0a3dafb54aa`이며, 지정한 import 구현에 작업 사본 변경이 없음을 확인했습니다. 파일 생성·수정과 `NSMT/docs/ASSESMENT.md` 추가는 하지 않았습니다.

| 우선순위 | 파일:줄 | 무엇이 틀렸는가 | 어떻게 고치는가 |
|---|---|---|---|
| **P1** | [qa13_diag.py:564](/home/yschoi/codex_audit_qa13_20261213/F/qa13_diag.py:564), [train.py:255](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/train.py:255) | **MIT-BIH task loss가 실제 학습 criterion과 다릅니다.** 학습은 class-weighted cross-entropy인데 진단은 가중치가 없습니다. 따라서 smoke의 `λ × kd / task = 17.7635`는 학습 objective의 항 크기 비율이 아닙니다. | 전체 training split의 class count와 `get_class_weights()`로 학습과 같은 weight를 만들고, 동일한 weighted cross-entropy를 사용하십시오. 추출한 16,384개에서 weight를 다시 추정하면 안 됩니다. |
| **P1** | [qa13_diag.py:543](/home/yschoi/codex_audit_qa13_20261213/F/qa13_diag.py:543), [qa13_diag.py:590](/home/yschoi/codex_audit_qa13_20261213/F/qa13_diag.py:590) | **eval 발화율이 진단 도중 갱신된 BatchNorm running statistics를 사용합니다.** 복원은 train/eval 측정이 모두 끝난 뒤입니다. 마지막 state equality 검사가 통과해도 이미 측정한 eval 값은 checkpoint 기준값이 아닙니다. | eval loop에 들어가기 **전에** 저장한 BatchNorm state를 복원하고 확인하십시오. 마지막 `finally` 복원과 전체 `state_dict` 비교도 유지하십시오. |
| **P1** | [qa13_diag.py:640](/home/yschoi/codex_audit_qa13_20261213/F/qa13_diag.py:640) | **요약 검증이 내부 결과까지 fail-closed하지 않습니다.** 메모리 내 반례에서 replay gate를 삭제하고 `part`·`ckpt_sha`를 잘못 적어도 readout 요약이 생성됐습니다. 현재 RESULT와 행의 metric payload도 대조하지 않습니다. | Part별 필수 schema, sample 수, gate 존재·통과, readout/lag 집합, module 수, 수치 type·범위, `part`, 학습 SHA와 RESULT 대응을 검사하십시오. Judge가 계산한 weight SHA-256도 행에 남기고 요약에서 대조해야 합니다. |
| **P2** | [qa13_diag.py:525](/home/yschoi/codex_audit_qa13_20261213/F/qa13_diag.py:525), [token_order.py:19](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/token_order.py:19) | 순서 섞기 model의 train/eval 비교는 **BatchNorm 외에 permutation도 바뀝니다.** Train은 model seed+1의 전용 generator로 sample별 순열을 만들고, eval은 모든 sample에 고정 순열을 씁니다. `torch.manual_seed(0)`은 이 전용 generator를 고정하지 않습니다. | Native train/eval 정책 비교임을 명시하고 permutation 정책·seed를 기록하십시오. BatchNorm만의 효과를 비교하려면 같은 permutation을 두 조건에 재사용하는 별도 paired 측정이 필요합니다. 현재 구현도 새 model을 동일하게 생성하면 재현 가능한 정책입니다. |
| **P2** | [qa13_diag.py:426](/home/yschoi/codex_audit_qa13_20261213/F/qa13_diag.py:426) | Bias 복원 후 지표가 NaN이면 `abs(...) > tolerance`가 거짓이어서 복원 검사를 통과합니다. 이 재평가 값은 반환 행에 없어 마지막 finite 검사도 놓칩니다. 또한 같은 aggregate metric만으로 prediction 동일성을 보증하지는 못합니다. | 재평가 결과에 즉시 finite 검사를 적용하십시오. 복원된 table의 bitwise equality와 복원 오차를 저장하고, prediction 복원까지 주장하려면 prediction도 비교하십시오. |
| **P2** | [qa13_diag.py:493](/home/yschoi/codex_audit_qa13_20261213/F/qa13_diag.py:493) | 시간 상수 진단은 checkpoint에서 **발견된 neuron만** 검사합니다. Tau와 epsilon이 함께 빠진 module은 놓칠 수 있고, `numel == 4`만으로 정확한 layer-mode shape를 검사하지 못합니다. | Config/model에서 예상 Neocortex module 이름 전체를 구해 checkpoint key 집합과 대조하십시오. 각 tau·epsilon shape `(4,)` 및 유한값을 확인하거나, CPU에서 strict checkpoint load를 수행하십시오. |
| **P2** | [cvp_eval.py:71](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/cvp_eval.py:71), [qa13_diag.py:650](/home/yschoi/codex_audit_qa13_20261213/F/qa13_diag.py:650) | `eval_sha`는 HEAD 문자열입니다. **미커밋 diagnostic/import 변경을 검출하지 않으므로**, 같은 SHA가 실제 동일 source를 보증하지 않습니다. | 실행할 diagnostic과 의존 source가 commit에 포함되고 변경되지 않았는지 검사하십시오. 등록한 평가 commit 또는 source manifest를 결과에 남기는 편이 좋습니다. |
| **P2** | [qa13_diag.py:697](/home/yschoi/codex_audit_qa13_20261213/F/qa13_diag.py:697) | PE 표 설명은 MSE/MAE 변화라고 하지만 **표에는 MSE 변화만** 출력합니다. MAE는 JSON에만 있습니다. | 두 지표를 별도 열로 출력하고, 개별 값에 dataset·seed를 붙이십시오. |
| **P3** | [layers.py:317](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/layers.py:317) | Attention count의 마지막 합산이 float32입니다. 46-token batch에서는 정수 합이 \(2^{24}\)를 넘을 수 있어 소량의 rounding이 생깁니다. Python `float` 변환은 이미 잃은 정밀도를 복원하지 않습니다. | Count tensor의 합산에 `dtype=torch.float64`를 사용하십시오. 현재 결과를 정수 단위의 exact count로 표현하지 않는 것이 맞습니다. |

측정 대상에 대한 직접 대조 결과는 다음과 같습니다.

- **Readout:** 마지막 `time_block`의 population neuron을 찾고, adapter 안에서 실제 query를 만드는 neuron 입력을 pre-hook으로 기록합니다. `analog='pre'`는 subtractive reset을 역으로 더한 reset 전 soma membrane이고, `aux['voltage']`는 reset 후 membrane입니다. 자기 query gate는 reset 후 조건에는 post, spike 조건에는 spike를 정확히 비교합니다. Neuron state는 매 forward 내부에서 초기화되므로 replay 사이의 `reset_net()` 부재는 문제가 아닙니다. Hook은 출력을 교체하지 않습니다. 첫 attention module의 `q_bn` 반복 호출을 호출 순서별로 묶어 **모든 입력**을 bitwise 비교하고, 출력은 첫 호출을 사용합니다. 현재 고정 eval BatchNorm에서는 타당합니다. 다른 attention module의 BatchNorm까지 측정하는 구현은 아닙니다.
- **Relative position bias:** `table[rel_pos_idx]`는 실제 attention과 같은 색인입니다. 따라서 \(N\times N\) 격자 평균은 offset 출현 횟수로 가중된 평균이 맞습니다. Spikformer(DE)도 같은 attention class를 사용하며, neuron 교체가 bias module을 다른 class로 바꾸지 않습니다. Table 복사는 `finally`에서 수행됩니다.
- **Token 수:** Attention counter는 실제 tensor의 token 축을 사용하므로 11로 고정된 계산이 아닙니다. `attn_lif` 직전 전류와 출력 spike를 측정하고, `attn_bn`이 없으면 해당 통계만 `null`로 둡니다. 다만 token 검사는 batch 간 일정함만 확인하므로, 조건별 예상값 11/46도 assertion으로 두는 편이 좋습니다.
- **시간 상수:** `.tau`, `.tau_eps` 및 Neocortex 경로 필터는 현재 구조와 맞습니다. Layer mode는 unit마다 네 개가 아니라 **neuron module마다 공유하는 네 branch offset**입니다. ETT의 `inner.` prefix에도 대응하며, 실제 평가 checkpoint인 `model_state/checkpoint.pth`를 읽는 것이 맞습니다.
- **Self-distillation:** MIT-BIH의 `_kd_loss`와 ETT의 `aux_kd_loss()` 접근은 맞습니다. 순서 섞기의 inverse permutation, 기억 없는 경로의 reshape, 반복 입력 경로의 마지막 반복 선택이 `_last_spk`에 이미 적용됩니다. Eval에서 decoder를 호출하지 않고 이 spike를 읽는 것도 맞습니다. ETT의 문자열 `train_mode`는 실제로 `testing`으로 남지만, 현재 distillation 경로는 `self.training`을 검사하므로 loss 수집은 작동합니다. 학습 경로와 명시적으로 맞춰 두는 편이 안전합니다.

상수 bias는 softmax attention처럼 사라지지 않습니다. Head별로
\[
Y_i=\sum_j(\alpha q_i^\top k_j+b_{ij})v_j
\]
이므로 상수 성분만 남기면 **모든 query 위치에 같은 \(c\sum_jv_j\)**가 추가됩니다. 이는 sample의 value 활동에 의존하는 전류이며, 단순한 고정 출력 offset도 아닙니다.

선택 정의는 등록과 일치합니다. Spec 객체의 identity 역색인에 충돌이 없고, seed는 모두 42·7·2026입니다.

| Part | MIT-BIH | ETT | 합계 |
|---|---:|---:|---:|
| Readout | 9 | 0 | 9 |
| Relative position bias | 12 | 48 | 60 |
| Token 수 | 27 | 0 | 27 |
| 시간 상수 | 6 | 24 | 30 |
| Self-distillation | 12 | 48 | 60 |

ETT는 네 dataset의 H720 조건입니다. Judge는 선택된 저장·신규 행의 grid, 공유 폴더, config, artifact 존재, 학습 SHA를 검사합니다. Raw 파일의 중복 key도 먼저 거절합니다. Diagnostic JSON의 중복 key, 숫자 NaN·무한대, 다른 평가 SHA 거절은 메모리 내 검사로 확인했습니다. **이 검증과 요약 내부 schema 검증은 별개**이며, 후자가 위 표의 결함입니다. 실제 pool 전체 선택 감사는 **not run**입니다.

| Part | 이 수치로 쓸 수 있는 말 | 쓸 수 없는 말 |
|---|---|---|
| **Readout** | 동일 checkpoint trajectory의 세 readout에서, 고정 ridge recipe로 과거 token과 class가 얼마나 **linearly decodable**한지 비교할 수 있습니다. 위치별 recall은 위치별 평균 beat 모양만으로 얻는 설명력을 줄입니다. | Mutual information 순위, 실제 attention의 정보 사용, task 이득 또는 causal memory를 입증하지 못합니다. Token-mean class probe는 model head의 성능이 아닙니다. Raw-token 대조와 표현의 feature 차원도 다릅니다. Reset 전 값이 더 많은 정보를 보존하더라도 linear probe가 반드시 더 높지는 않습니다. |
| **Relative position bias** | 고정 checkpoint가 learned bias의 상수·위치 변화 성분을 제거했을 때 보이는 **test-time sensitivity**를 보고할 수 있습니다. | 성능 이득의 additive causal decomposition, 재학습한 bias-off model의 효과, Neocortex와 위치 정보의 동등성·대체성을 주장할 수 없습니다. downstream neuron 때문에 성분별 효과도 일반적으로 더해지지 않습니다. |
| **Token 수** | 고정된 4,096 test 입력에서 attention 전류, 발화율, 활성 연산에 따른 addition estimate를 비교할 수 있습니다. Label은 측정에 사용하지 않습니다. | Token 수 자체가 성능 저하의 원인이라는 결론은 낼 수 없습니다. `attn_uJ`는 정한 AC 비용 가정하의 추정치이며 전체 hardware energy·latency가 아닙니다. Full-test syops와 부분표본 attention 비용을 합치면 추정치임을 밝혀야 합니다. |
| **시간 상수** | Checkpoint에서 branch offset의 최종 위치, effective tau, 정한 saturation 기준의 충족 개수를 보고할 수 있습니다. | 작은 이동이 gradient 부재나 충분한 최적화를 뜻하지 않습니다. Saturation이 많다고 범위가 반드시 부족한 것도 아닙니다. 학습 중 경로·gradient·optimizer update는 복원하지 못합니다. 현재 double 계산값은 native float32 runtime 값과 마지막 자리에서 다를 수 있습니다. |
| **Self-distillation** | 위 수정 후, 고정 training subset·batch 구성·Dropout-off 조건에서 decoder 입력의 sparsity와 두 loss 항의 상대 크기를 보고할 수 있습니다. | Loss 비율은 **gradient norm 비율이나 최적화 영향력**이 아닙니다. 실제 학습 중 평균값도 아닙니다. Ablation마다 teacher target도 달라지므로 kd loss가 작다는 사실만으로 기억·재구성 능력이 더 좋다고 할 수 없습니다. |

이 script는 사전 등록한 checkpoint 진단의 주요 부분을 구현하지만, 이전 구현 감사에서 요구한 **gradient norm, target norm·variance, zero/mean prediction 대비 reconstruction, 학습 중 변화 추적**까지 충족하지는 않습니다. 보고 전용이라는 범위에는 맞지만, 이 결과만으로 mechanistic candidate를 확정할 근거가 완성되지는 않습니다.

제공된 smoke 로그에서 한 가지 수치를 정정해야 합니다. Readout의 자기 query replay 오차는 0이 아니라 **fit \(9.54\times10^{-7}\), score \(4.77\times10^{-7}\)**이고, post-reset identity 오차가 0입니다. 허용오차 안이므로 실패는 아닙니다. 나머지 제시된 probe·발화율 수치는 로그와 일치하지만, MIT-BIH loss 비율과 두 과제의 eval BatchNorm 발화율에는 위 결함이 적용됩니다.

수행한 검사는 source 대조, Python 구문 검사, 선택 정의·객체 identity 검사, 메모리 내 요약 반례 검사, 제공된 smoke 판독입니다. **GPU 재실행, 전체 checkpoint 평가, PE·시간 상수 smoke, 수정 후 loss/BatchNorm 재측정, shard 간 수치 재현성 및 CPU peak memory 측정은 not run**입니다.