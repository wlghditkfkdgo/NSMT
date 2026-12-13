**현재 사본은 실행 전에 수정이 필요합니다.** 확정적으로 점검을 중단시키는 오류와 결과를 잘못 해석하는 label 오류를 확인했습니다. 핵심 model 변경은 대체로 설계와 맞지만, 기본 경로 불변을 검증하는 범위와 fail-closed 구현은 부족합니다.

제공된 사본과 기준 commit을 읽고, Python 구문 검사·`bash -n`·파일을 쓰지 않는 함수 단위 반례 검사를 수행했습니다. 파일 생성·수정은 없었습니다. 전체 점검 스크립트, GPU 검사, 학습 및 reproduction gate는 **not run**이며, 보고된 PASS 수를 재인증하지 않았습니다.

**1. P1 — Forecasting의 보조 loss 점검이 `None`을 출력하다 중단됩니다.**

위치: [check_qa13.py:312](/home/yschoi/codex_audit_qa13_20261213/tree/NSMT/nsmt_flif_v1/classification/check_qa13.py:312), [check_qa13.py:584](/home/yschoi/codex_audit_qa13_20261213/tree/NSMT/nsmt_flif_v1/classification/check_qa13.py:584), [forecast_wrap.py:115](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/forecast_wrap.py:115).

- Decoder의 forward hook을 설치한 뒤, 배율을 적용하지 않은 측정에서는 `m(x)`만 호출합니다. Forecasting은 이때 spike와 target을 보관하며, **decoder 실행은 별도의 `aux_kd_loss()`에서** 합니다.
- 따라서 해당 발화율은 `None`으로 남습니다. 이후 `:.4f`로 출력하면서 `TypeError`가 발생합니다. 현재 사본의 ETT self-distillation 점검에서 드러나는 확정적 오류입니다.
- **수정:** 원래 training BatchNorm 상태의 forward 뒤에도 보조 loss를 호출하거나, 실제 decoder에 전달될 저장된 spike를 측정하십시오. Hook이 호출됐다는 assertion도 필요합니다. `None`을 0으로 대체하면 측정 누락을 숨깁니다.

**2. P1 — Relative position bias 해석표가 악화를 “synergy”로 판정합니다.**

위치: [summarize_qa13_judge.py:284](/home/yschoi/codex_audit_qa13_20261213/tree/NSMT/nsmt_flif_v1/forecasting/summarize_qa13_judge.py:284), [summarize_qa13_judge.py:343](/home/yschoi/codex_audit_qa13_20261213/tree/NSMT/nsmt_flif_v1/forecasting/summarize_qa13_judge.py:343).

- Interaction이 음수이면 단독 효과와 무관하게 “bias helps more … synergy”를 반환합니다. **Bias가 두 경로 모두를 악화시키되 전체 Neocortex 경로에서 덜 해로운 경우에도** 이 문구가 나옵니다. 함수 반례로 확인했습니다.
- 부분 중복 판정도 Neocortex 자체의 단독 이득을 확인하지 않습니다. 그 비교를 계산하지만 label 함수에 전달하지 않습니다. [설계 감사의 요구](/home/yschoi/codex_audit_qa13_20261213/design/out_A.md:291)와 다릅니다.
- **수정:** Neocortex 단독 효과, bias 단독 효과, 결합 효과를 함께 입력받도록 바꾸십시오. 음의 interaction만으로는 “전체 경로에서 상대적으로 유리함”까지 판정하고, 실제 이득이 없는 경우 synergy로 부르지 않아야 합니다. 부분 중복도 두 요소의 유익한 단독 효과를 확인해야 합니다.

**3. P2 — 90-epoch schedule은 명시한 peak learning rate에 도달하지 않으며, 점검도 이를 놓칩니다.**

위치: [utils.py:231](/home/yschoi/codex_audit_qa13_20261213/tree/NSMT/nsmt_flif_v1/classification/utils.py:231), [check_qa13.py:599](/home/yschoi/codex_audit_qa13_20261213/tree/NSMT/nsmt_flif_v1/classification/check_qa13.py:599).

- 설치된 `timm`의 기본값에서는 warmup이 cosine 시간축 안에 포함됩니다. Warmup 종료 시 cosine이 이미 진행되어 있어 실제 최대 learning rate는 명목값 `0.01`보다 작습니다.
- 점검은 optimizer 초기값, 최대값이 나타나는 epoch, 증가·감소 방향만 확인합니다. **실제 최대 learning rate가 `0.01`인지 검사하지 않습니다.** `max_lr` 인자는 읽기만 하고 scheduler 생성에 사용하지 않습니다.
- **수정:** 기존 30-epoch 경로는 유지하면서 새 조건의 warmup·cosine 경계를 명시적으로 구현하거나, 실제 schedule로 설계를 정정하십시오. 실제 update에 사용한 learning rate를 검사해야 합니다. 현재 logger는 scheduler를 먼저 진행한 뒤 기록하므로 epoch의 학습에 사용한 값과도 한 step 어긋납니다.

**4. P2 — Validation 선택 단계가 여전히 test를 평가하고, 판정기도 test 열을 읽습니다.**

위치: [run_mitbih4.sh:271](/home/yschoi/codex_audit_qa13_20261213/tree/NSMT/nsmt_flif_v1/classification/scripts/run_mitbih4.sh:271), [summarize_qa13_judge.py:201](/home/yschoi/codex_audit_qa13_20261213/tree/NSMT/nsmt_flif_v1/forecasting/summarize_qa13_judge.py:201).

- `VAL=1`에서도 항상 `--test`를 전달합니다.
- 판정기의 회복·선택 계산은 마지막 epoch의 `val_f1`을 사용하지만, loader는 test macro-F1·class accuracy 등을 필수로 읽고 검사합니다. 따라서 정상적인 validation 결과라도 test 열이 없거나 NaN이면 중단됩니다. 채택 조건의 energy도 현재 test 평가에서 나온 값입니다.
- 이는 “test columns … are not read”라는 docstring 및 [설계 감사의 validation protocol](/home/yschoi/codex_audit_qa13_20261213/design/out_C.md:52)과 다릅니다.
- **수정:** Validation 선택용 실행·결과 schema를 분리하고 자동 test 평가를 끄십시오. 이 단계의 비용 기준도 validation에서 측정하거나 별도 고정 입력으로 정의해야 합니다.

**5. P2 — Unit별 ε와 별도 시간 상수 learning rate를 함께 쓰면 ε에 weight decay가 적용됩니다.**

위치: [utils.py:258](/home/yschoi/codex_audit_qa13_20261213/tree/NSMT/nsmt_flif_v1/classification/utils.py:258), [utils.py:275](/home/yschoi/codex_audit_qa13_20261213/tree/NSMT/nsmt_flif_v1/classification/utils.py:275).

- 학습 가능한 시간 상수 존재 검사에는 ε가 포함되지만, 별도 optimizer group으로 분류하는 함수에는 빠져 있습니다.
- `--neo_tau_eps unit`, 양의 `--tau_lr`, `--wd_exclude_1d 1`을 직접 전달하면 2차원 ε가 일반 weight-decay group으로 들어갑니다. Parameter-group 구성 함수를 메모리에서 검사해 확인했습니다.
- **현재 189-run 주 조건에는 해당하지 않지만**, 노출된 option 조합의 “ε는 항상 weight decay 0” 보장은 깨집니다.
- **수정:** 해당 group 분류에 ε를 포함하거나, 이 조합을 model/config 수준에서도 명시적으로 거절하십시오.

**6. P2 — 기본 경로 비교의 기준이 이동하며, 실제 학습 loss와 저장된 일부 조건을 검사하지 않습니다.**

위치: [check_qa13.py:416](/home/yschoi/codex_audit_qa13_20261213/tree/NSMT/nsmt_flif_v1/classification/check_qa13.py:416), [check_qa13.py:348](/home/yschoi/codex_audit_qa13_20261213/tree/NSMT/nsmt_flif_v1/classification/check_qa13.py:348), [check_qa13_cmd.sh:20](/home/yschoi/codex_audit_qa13_20261213/tree/NSMT/nsmt_flif_v1/forecasting/scripts/check_qa13_cmd.sh:20).

- 이전 code를 고정 기준 commit 대신 `HEAD`에서 가져옵니다. 변경을 commit한 뒤에는 기준이 새 code로 이동하며, “모든 변경 파일이 HEAD와 달라야 한다”는 assertion도 실패합니다. 최종 clean commit 상태에서 재검증할 수 없습니다.
- MIT-BIH의 한 step 검사는 unweighted cross-entropy를 직접 만듭니다. 실제 학습은 class-weighted cross-entropy를 사용합니다.
- 기존 self-distillation model의 이전/이후 비교가 없고, 실제 **task loss + 보조 loss**를 합친 backward·optimizer step도 검사하지 않습니다.
- 현재 instance에 `state_dict`를 다시 넣는 검사는 새 instance를 `load_model`로 복원하는 checkpoint round-trip 검사가 아닙니다.
- **수정:** 기준 commit을 고정하고, 실제 criterion·보조 loss 조합을 사용하십시오. 기존 self-distillation 조건 및 저장 suite에서 사용한 관련 기존 분기를 추가하고, ε가 0이 아닌 checkpoint의 config 저장→새 model 생성→복원도 검사해야 합니다.

**7. P2 — 예상 밖 설정과 잘못된 artifact를 배제하는 검사가 충분하지 않습니다.**

위치: [summarize_qa13_judge.py:61](/home/yschoi/codex_audit_qa13_20261213/tree/NSMT/nsmt_flif_v1/forecasting/summarize_qa13_judge.py:61), [summarize_qa13_judge.py:131](/home/yschoi/codex_audit_qa13_20261213/tree/NSMT/nsmt_flif_v1/forecasting/summarize_qa13_judge.py:131), [summarize_nqu.py:172](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/summarize_nqu.py:172).

다음 입력을 배제하지 못합니다.

- 신규 ETT 행에 예상하지 않은 epoch·attention-scale override를 추가해도, 기존 blacklist에 없으면 조건 매칭을 통과합니다.
- 폴더 표지는 일부 문자열만 검사합니다. 예상 밖 readout·추가 positional encoding 표지가 남아도 통과하는 조합이 있습니다.
- 저장 MIT-BIH 기준 행은 auxiliary 설정이나 branch 시간 상수가 바뀌어도 선택됩니다. 이 경우도 함수 반례로 확인했습니다.
- 폴더의 존재·정규화·symlink·중복은 검사하지만, **실제 config와 checkpoint의 존재·내용·checksum은 확인하지 않습니다.** 이름만 맞는 빈 폴더도 이 부분을 통과합니다.

**수정:** 명시적인 허용 schema와 실행 manifest를 기준으로 검증하십시오. 신규 run과 저장 기준 run 각각의 실제 config, data/split 식별자, checkpoint checksum을 고정해야 합니다. 판정기 테스트의 가짜 행도 실제 runner schema와 artifact 구조를 반영해야 합니다.

**8. P2 — Parsing 단계에서 중복 key·NaN·오류 행을 숨길 수 있습니다.**

위치: [summarize_hwd.py:53](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/summarize_hwd.py:53), [summarize_nqu.py:145](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/summarize_nqu.py:145).

- 두 parser 모두 key-value를 곧바로 dictionary로 만들어 중복 key의 앞 값을 덮어씁니다. 같은 행에서 NaN 뒤에 정상 MSE가 오거나, 서로 다른 SHA가 반복되면 앞 값이 사라진 뒤 검증됩니다.
- ETT parser는 `RESULT`·`SKIP` 이외의 비어 있지 않은 행을 무시합니다.
- Finite 여부만으로 충분하지 않은 값도 있습니다. 음수 energy를 넣으면 energy 채택 조건을 통과할 수 있음을 확인했습니다.
- **수정:** Dictionary 생성 전에 중복 key를 거절하고, 예상 밖 행도 STOP하십시오. Metric별 type·범위와 epoch 범위를 검증해야 합니다.

**9. P2 — 반올림한 출력값으로 경계 판정을 수행합니다.**

위치: [run_mitbih4.sh:300](/home/yschoi/codex_audit_qa13_20261213/tree/NSMT/nsmt_flif_v1/classification/scripts/run_mitbih4.sh:300), [train_forecast.py:195](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/train_forecast.py:195).

- Validation macro-F1과 forecasting metric을 소수점 여섯 자리로 출력하고, 판정기는 이 값을 사용합니다. Energy에도 출력 정밀도 제한이 있습니다.
- 문턱 근처에서는 평균 차이, pair 방향 수, 채택 여부가 반올림에 의해 달라질 수 있습니다. 신규 결과의 full-precision metadata 보존 요구를 충족하지 못합니다.
- **수정:** 기존 stdout 형식은 reproduction 호환성을 위해 유지하되, 신규 run에는 full-precision 결과를 별도로 저장하고 판정기가 읽도록 하십시오. 저장 기준에 반올림 값만 있다면 경계가 뒤집힐 수 있는 경우 판정을 보류해야 합니다.

**10. P2 — Driver의 완료 검사는 job 성공·실행 code를 충분히 보증하지 않습니다.**

위치: [qa13_driver.sh:110](/home/yschoi/codex_audit_qa13_20261213/tree/NSMT/nsmt_flif_v1/forecasting/scripts/qa13_driver.sh:110), [qa13_driver.sh:119](/home/yschoi/codex_audit_qa13_20261213/tree/NSMT/nsmt_flif_v1/forecasting/scripts/qa13_driver.sh:119), [gpu_pool2.sh:27](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/scripts/gpu_pool2.sh:27).

- Pool은 개별 job의 nonzero return code를 출력만 하고 계속 진행합니다. Driver도 pool의 실패를 독립적으로 확인하지 않습니다.
- 2단계 종료는 `RESULT` 총수와 `SKIP` 수만 확인합니다. 한 cell의 중복과 다른 cell의 누락이 상쇄되면 `ALL DONE`까지 갈 수 있습니다. 전체 판정기는 별도 실행입니다.
- Dirty tracked code 검사는 있지만 untracked 실행 파일은 제외합니다. 새 driver·판정기·점검 파일이 commit에 없는 상태도 이 검사만으로는 거절하지 못합니다.
- **수정:** 고정 commit과 실행 파일 manifest를 확인하고, cell별 exit status·결과 대응을 기록하십시오. 최종 성공 표시는 전체 grid·SHA·config 검증 뒤에 내야 합니다. 일반적인 학습 실패가 runner의 `SKIP`으로 잡히는 것과 별개의 빈틈입니다.

**11. P2 — 긴 token 실행 전에 필요한 memory 확인 단계가 없습니다.**

위치: [qa13_driver.sh:35](/home/yschoi/codex_audit_qa13_20261213/tree/NSMT/nsmt_flif_v1/forecasting/scripts/qa13_driver.sh:35), [qa13_driver.sh:72](/home/yschoi/codex_audit_qa13_20261213/tree/NSMT/nsmt_flif_v1/forecasting/scripts/qa13_driver.sh:72).

- 기본값은 GPU마다 worker 두 개입니다. 두 reproduction run 뒤 바로 긴 token·90-epoch 조건을 시작합니다.
- 점검 code의 축소 batch는 실제 학습 batch의 peak memory를 검증하지 않습니다. 점검 자체도 GPU당 여러 process를 동시에 실행합니다.
- **수정:** 긴 token과 반복 입력 조건의 실제 batch에서 backward·optimizer step까지 peak memory를 측정한 뒤 slot 수를 정하십시오. OOM이 확정이라는 뜻은 아니며, 사용자가 정한 실행 전 조건이 구현되지 않았다는 지적입니다.
- 설계 감사의 단계별 실행 권고도 반영되지 않았습니다. 현재 driver는 설명한 전체 189 run을 일괄 실행하는 구현입니다.

**12. P2 — Mechanistic label에 필요한 추가 진단이 실행·판정 절차에 연결되지 않았습니다.**

위치: [summarize_qa13_judge.py:399](/home/yschoi/codex_audit_qa13_20261213/tree/NSMT/nsmt_flif_v1/forecasting/summarize_qa13_judge.py:399), [설계 감사:319](/home/yschoi/codex_audit_qa13_20261213/design/out_C.md:319).

현재는 순서 interaction만으로 mechanistic variant 보존 label을 냅니다. 설계 감사는 **interaction과 추가 진단의 일관성**을 요구했습니다. 특히 다음이 빠져 있습니다.

| 요구된 진단 | 현재 구현의 부족한 부분 |
|---|---|
| 층별 ε, 실제 τ·decay factor, saturation, gradient·optimizer update | 초기 한 step 검사 이후의 학습 추적이 없음 |
| Attention 합산 전류의 평균·RMS·분위수, 발화·gradient | Scale 값과 gradient 변화만 검사 |
| Self-distillation의 gradient norm 비율, target norm·variance, zero/평균 예측 대비 reconstruction | 현재 학습 출력은 주로 scalar loss 비율 |
| 실제 training BatchNorm에서 decoder 입력 퇴화 | Running statistics를 사용한 연결 검사로 대체할 수 없음 |
| Decoder prediction과 target의 정확한 shape 일치 | 두 loss 경로에 broadcasting 방지 assertion이 없음 |
| 세 readout의 대칭적 probe, relative bias의 상수/위치 변화 성분 분석 | 이번 실행 manifest에 연결된 절차가 없음 |
| Attention 연산·neuron update 비용, memory·latency, validation class별 F1 | 현재 주 판정 결과만으로 충족되지 않음 |

근거: [시간 상수 진단 요구](/home/yschoi/codex_audit_qa13_20261213/design/out_A.md:41), [attention 진단 요구](/home/yschoi/codex_audit_qa13_20261213/design/out_C.md:61), [보조 loss 진단 요구](/home/yschoi/codex_audit_qa13_20261213/design/out_C.md:246).

**수정:** 학습 중에만 확보할 수 있는 측정은 batch 실행 전에 추가하십시오. 이후 checkpoint로 가능한 분석은 실행 계획을 고정하고, 완료 전에는 “순서 의존 변화의 후보” 수준으로 label을 제한해야 합니다.

**13. P3 — stdout 파일 누락을 검사하는 조건이 항상 빗나갑니다.**

위치: [check_qa13_cmd.sh:187](/home/yschoi/codex_audit_qa13_20261213/tree/NSMT/nsmt_flif_v1/forecasting/scripts/check_qa13_cmd.sh:187).

- 비교 대상은 이미 `파일명|suite` 문자열인데, 이를 정확히 `NONE`과 비교합니다. 파일이 없어도 `NONE|suite`이므로 누락 검사가 작동하지 않습니다.
- **수정:** Suite를 붙이기 전 원래 stdout 값에서 검사하십시오. 명령 인자를 다른 출력에서 복구하는 fallback이 있으므로 독립적인 누락 검사가 필요합니다.

**점검 code 자체의 유효성은 다음처럼 판단했습니다.** 아래는 assertion 설계에 대한 판단이며 실제 실행 PASS를 뜻하지 않습니다.

| 점검 내용 | 판단 |
|---|---|
| Neuron 수준 ε 항등식·제약 | 의미 있음. 두 공유 방식과 금지 조합을 검사 |
| 기본 경로 이전/이후 비교 | 의미 있으나 기준 commit·실제 loss·조건 coverage 문제 존재 |
| 고정 branch τ 변경 | Neocortex와 hippocampus를 구분하고 다른 state도 비교하므로 의미 있음 |
| 층별 ε 초기값·optimizer·gradient | 주 조건에는 의미 있음. 별도 learning rate 조합과 checkpoint 복원은 미포함 |
| 세 readout 관계 | 공통 입력 배율, 실제 발화, reset 전후 차이를 요구하므로 공허한 PASS 방지 |
| Token별 반복 입력 | Token별 수동 계산과 비교하며 반복 1회 대조도 있음. Training gradient 동등성까지는 아님 |
| Decoder spike 정렬·gradient 경로 | 발화량과 잘못 이동한 reference를 함께 검사하므로 정렬 검사는 유효. 위 중단 오류와 BatchNorm 조건 한계 존재 |
| Attention scale | 실제 training gradient 변화를 검사하므로 초기 eval 출력의 무반응 문제를 피함 |
| Padding·anchor | 고정 합성 입력과 추가 문맥의 차이를 검사하므로 유효 |
| Schedule | 실제 schedule을 읽지만 요구한 peak 값은 검사하지 않음 |
| 폴더 표지 | 일부 표지와 구분은 검사. 모든 실제 artifact/config의 정확성 보장은 아님 |

**읽어서 문제없다고 본 부분도 있습니다.**

- **기본 model 계산:** 새 option의 기본값에서는 ε parameter가 생기지 않고 기존 τ를 사용합니다. Neocortex 분기 순서, 기본 reset 전 membrane readout, 기존 optimizer grouping에서 계산을 바꾸는 변경은 찾지 못했습니다. 다만 모든 기존 조건의 bitwise 재현을 완료했다는 뜻은 아닙니다.
- **기본 runner 이름:** 제공된 원본 runner는 기준 commit과 일치합니다. 기본 30-epoch 조건의 명령·경로 이름은 유지되는 구조입니다. `EPOCHS≠30`에 새 suffix를 붙이는 것은 의도된 기존 동작 변경이므로, “모든 기존 env 조합의 폴더까지 불변”이라고 쓰면 안 됩니다.
- **Branch ε:** 주 조건은 neuron module마다 네 parameter, 0 초기화, soma 고정입니다. 변경된 τ가 실제 neuron 계산에 들어갑니다. Config와 `load_model` 전달 경로도 추가되어 있습니다. 실제 저장·복원 round-trip은 not run입니다.
- **Readout:** Reset 후 membrane과 spike를 읽는 경로가 각각 맞습니다. 최종 readout 선택이 앞선 층의 spike 전달을 바꾸지는 않으며 query는 BatchNorm-only 경로를 유지합니다.
- **반복 입력과 정렬:** Token을 batch 축으로 분리하고 반복축 안에서만 neuron state를 누적합니다. 마지막 반복의 query·spike 복원, 기억 없는 대조의 reshape, 순서 섞기의 inverse permutation이 일치합니다. Training BatchNorm의 표본·token 통계 공유는 남습니다.
- **Padding과 scale:** 왼쪽 padding은 첫 sample의 replication입니다. 지정한 두 tokenization은 같은 46개 끝점을 갖습니다. Attention scale은 positional bias 이전의 score scale에 곱해지며, bias가 없는 주 조건에서는 합산 gain 조절에 해당합니다.
- **Validation:** Code상 validation은 training CSV의 fold 0이고 test CSV는 별도로 읽습니다. `val_f1`은 마지막 epoch인지 확인하고 추출합니다. CSV 내용이나 patient 단위의 중복까지 검증한 것은 아닙니다.
- **Queue와 reproduction gate:** 2단계는 ETT 126 run, MIT-BIH 63 run으로 설명한 189 run과 맞고, 지정된 suite·조건·seed 사이의 출력 충돌은 찾지 못했습니다. 1단계 gate의 종료 상태는 확인하므로 gate 실패 뒤 2단계로 넘어가는 결함은 없습니다.
- **판정 산술:** ETT의 paired relative MSE, MIT-BIH의 평균 차이·방향 수, 성능 차이와 채택 조건의 병기는 맞습니다. Relative bias interaction의 뺄셈 방향, validation 평균 차이의 비율과 부분 회복 조건, self-distillation interaction의 ETT/MIT-BIH 반대 부호도 맞습니다. 공통 Neocortex 제거 대조가 소거된다는 설명도 들어 있습니다. 문제는 위의 **입력 검증과 해석 label**입니다.

**실행 전에 반드시 고칠 것**

1. Forecasting 점검의 `None` 오류와 relative bias 해석표를 수정하십시오.
2. 비교 기준 commit을 고정하고, 실제 학습 loss·기존 self-distillation 경로·checkpoint 복원까지 최종 commit에서 검증하십시오.
3. 90-epoch schedule을 명시한 값과 맞추고, validation 선택 단계의 자동 test 평가·test 열 의존을 제거하십시오.
4. Parser 중복 key, 예상 밖 설정, artifact/config/checksum, metric 범위와 full-precision 판정을 보강하십시오.
5. Driver의 cell별 성공 검증과 실행 source 고정을 추가하고, 긴 token의 full-batch memory 측정 뒤 GPU slot을 결정하십시오.
6. 학습 중 필요한 진단을 추가하고 mechanistic label을 그 증거에 연결하십시오. 허용하지 않을 ε optimizer 조합은 명시적으로 거절하십시오.
7. 수정된 규칙·정확한 명령·진단·후속 평가 계획을 canonical experiment log에 사전 등록하고, 그 고정 commit으로 점검과 학습을 진행하십시오. 현재 docstring의 “사전 등록됨” 표기는 실제 기록 상태와 맞춰야 합니다.