**판정: 고쳐서 사용.** 주 결과와 등록 규칙에 따른 판정은 유지할 수 있습니다. 다만 **보고용 평균 두 곳의 반올림 오류**, **사전 예상의 판정 한 곳**, **해석의 과장**, **판정기·명령줄 점검기의 잔존 결함**을 고쳐야 합니다.

| 항목 | 판정 | 핵심 이유 |
|---|---|---|
| 결과 숫자와 판정 | **고쳐서 사용** | 2절 판정표·model 표는 일치. 4절 평균 두 곳 수정 필요 |
| 사전 예상 대조 | **고쳐서 사용** | 3절은 맞음. 7절의 32-sample 문맥 설정은 등록된 “부분 회복” 예상을 충족 |
| 해석과 요청 6의 답 | **고쳐서 사용** | 효과를 확인하지 못한 결과를 효과 부재로 표현한 문장이 있음 |
| M1 수정 | **고쳐서 사용** | 요청된 수정 대부분 확인. 공통 판정기의 독립 반올림 조합, boolean option 충돌 검사는 미완 |

HEAD `386767b0ff32d8458f80e3fcbe4c4e7c5606f7ce`에서 읽기만 했습니다. 파일을 생성·수정하지 않았습니다.

**확인된 결과**

- 초안 2절의 seed별 차이, 평균, energy 비율, 채택 여부, interaction, model별 macro-F1·발화율은 raw와 일치합니다. run 시간, 환경 기록, gate의 **39 field 일치**, 새 학습 **9/9**, `SKIP 0`, `ALL DONE`도 맞습니다.
- 4절의 validation–test 표, relative position bias를 켠 Spikformer 비교, patch-8 개별 점수, 참고값은 맞습니다. 예외는 아래 평균 두 곳입니다.
- 3절의 예상 대조는 맞습니다. 기억 없는 대조와의 차이를 `no clear difference`로 예상했으나 `better`가 된 것을 정확히 공개했습니다.
- 7절의 ε 관련 **42개 층 중 12개**, 두 dataset 각각 **6/9**, 층별 중앙값들의 중앙값 **0.062926… → 0.063**도 맞습니다. 명시한 네 가지 실패 예상은 유지됩니다.
- 등록판과 수정판 summary는 **byte 단위 동일**합니다. JSON 차이는 validation 판정 **7곳**이 문자열에서 `{verdict, rounding}`으로 바뀐 것뿐이며, 추가된 상태는 모두 `stable`입니다.
- 제공된 검사 출력은 실제로 **61 PASS / 82 PASS**, 명령줄 점검은 **55 PASS**입니다. 저장 명령 29개를 학습 parser 함수로 메모리에서 다시 읽었고, 원래 명령은 모두 통과했습니다.

이번 감사에서는 임시 파일을 만드는 전체 test suite와 shell 점검기 재실행은 **not run**입니다. raw가 가리키는 새 9개 및 validation 학습 artifact 경로가 이 환경에 없어, 전체 판정의 artifact 검사 재실행도 **not run**입니다. 접근 가능한 저장 weight 9개는 직접 hash를 계산하여 두 manifest와 **9/9 일치**를 확인했습니다.

**지적과 수정 문장**

1. **P1 — 보고용 평균 두 곳이 raw에서 계산한 반올림과 다릅니다.**  
   위치: [초안 4절:89](/home/yschoi/codex_audit_qa13_20261213/M2/entry_results_draft.md:89), 같은 절 95행.

   | 비교 | raw에서 계산한 평균 | 초안 | 수정 |
   |---|---:|---:|---:|
   | 46-anchor model − bias 없는 Spikformer | +0.575366… %p | +0.57 | **+0.58** |
   | 저장 11-token 기준 − 저장 patch-8 | +2.034800 %p | +2.04 | **+2.03** |

   표시된 seed별 값을 먼저 반올림한 뒤 평균내면 초안 값이 나옵니다. 평균은 원래 정밀도의 값에서 계산한 후 마지막에 반올림해야 합니다. 판정 결론에는 영향이 없습니다.

2. **P1 — 공통 판정기에 독립 반올림 조합 누락이 남아 있습니다.**  
   위치: [summarize_qa13_judge.py:507](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/summarize_qa13_judge.py:507).

   `OUTWARD`는 M1의 정확한 끝점 반례를 고쳤습니다. 그러나 공통 `vc()`는 여전히 F1과 energy를 **같은 방향으로만** 흔듭니다.

   메모리 내 반례: 세 seed 모두 F1 `0.901000 / 0.900000`, energy `13.51 / 9.00`이면 공통 판정기는 `below, stable`을 반환합니다. F1을 유리하게, energy를 독립적으로 유리하게 흔들면 평균 차이는 약 **+0.100100 %p**, energy 비율은 **1.499722배**가 되어 `pass`입니다. 따라서 채택 판정을 보류해야 합니다. 재학습 전용 판정기의 독립 네 모서리 검사는 이를 제대로 보류합니다.

   **수정:** 독립 네 모서리 검사를 공통 판정기에도 적용하고 test 및 validation macro-F1 양쪽에 regression test를 추가해야 합니다.

   **기록 문장:**  
   > “M1의 끝점 오차는 수정됐다. 별도로 공통 MIT-BIH 판정기에 F1·energy 독립 조합 누락이 남아 추가 수정이 필요하다.”

   제공된 실제 MIT-BIH 값은 독립 모서리를 다시 확인해도 경계를 넘지 않았습니다. **이번 저장 결과의 판정 변경은 확인되지 않았습니다.**

3. **P2 — 명령줄의 같은 destination 충돌 검사는 boolean option에서 실패합니다.**  
   위치: [check_qa13tok0_cmd.sh:81](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/scripts/check_qa13tok0_cmd.sh:81).

   현재 검사는 destination별 **뒤따르는 문자열 tuple**을 비교합니다. `--no-bias`와 `--bias`는 모두 tuple이 비어 있어 충돌을 놓칩니다. 이는 relative position bias가 아닌 **neuron bias option**입니다.

   실제 명령들과 비교 명령들에 `--bias`를 붙이면 학습 parser의 값은 `False → True`로 바뀌는데도, 9쌍 모두 설정 비교와 protocol 검사를 통과했습니다. 따라서 “같은 destination의 다른 값 반복을 거절한다”는 설명은 아직 완전히 맞지 않습니다.

   **수정:** 각 argparse action이 실제로 설정하는 typed value를 비교해야 합니다. `BooleanOptionalAction`의 양·음 option도 구분하되, 동일한 `--model myModel` 반복은 허용해야 합니다.

   **기록 문장:**  
   > “수치 alias 충돌은 거절하지만 boolean option 충돌 검사는 미완이다. 원래 실행된 29개 명령에서는 충돌이 확인되지 않았다.”

4. **P2 — 7절의 ‘부분 회복’ 예상에 사후적으로 상한을 붙였습니다.**  
   위치: [초안 7절:136](/home/yschoi/codex_audit_qa13_20261213/M2/entry_results_draft.md:136).

   [등록 규칙:23695](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/docs/MODI_PROJECT_LOG.md:23695)의 partial recovery는 회복률 **0.5 이상**, 평균 회복량 **+0.5 %p 이상**, 양수 seed **2개 이상**입니다. 회복률 1 미만이라는 상한은 없습니다.

   32-sample 문맥 설정의 회복률 **1.117489…**는 이 정의를 충족합니다. 등록 예상에는 더 구체적인 크기 예측이 없으므로 “방향은 맞음, 크기는 예상보다 큼” 대신 **“맞음”**이어야 합니다.

   **수정 문장:**  
   > “세 설정 모두 사전 예상과 일치했다. 32-sample 문맥 설정과 90-epoch 설정은 등록된 partial recovery 기준을 충족했고, attention-scale 보정은 충족하지 못했다. 문맥 설정의 pooled recovery ratio는 1.117이었다.”

5. **P2 — `no clear interaction`을 interaction 부재로 바꿔 쓴 문장이 있습니다.**  
   위치: 초안 제목, 4절 표의 “없음”, [5절:107](/home/yschoi/codex_audit_qa13_20261213/M2/entry_results_draft.md:107), 110·114행.

   “두 상호작용 모두 없다”, “11 token보다 크지 않다”, “근거가 강해지지 않음을 보였다”는 등록 판정보다 강합니다. 관측 평균은 감소했지만, 판정은 **뚜렷한 interaction을 확인하지 못했다**는 뜻입니다.

   **수정 문장:**  
   > “Neocortex-removal gap의 관측 평균은 46-anchor 설정에서 더 작았지만, 설정 간 interaction은 등록된 뚜렷한 차이 기준을 충족하지 않았다. 따라서 이 비교에서 Neocortex 기여 증가를 확인하지 못했다. 증가가 없음을 입증한 것은 아니다.”

   “두 상호작용 모두 없다”는 다음으로 바꾸십시오.

   > “두 interaction 모두 등록된 기준을 충족하지 않았다.”

   결과 항목 자체에도 **“세 seed의 운영 규칙이며 statistical significance test가 아니다”**를 명시해야 합니다. `no clear difference`가 equivalence나 non-inferiority가 아니라는 현재 문장은 적절합니다.

6. **P2 — validation 신호의 변화에 대한 설명과 비교 한계가 부족합니다.**  
   위치: 초안 0절, [4절:87](/home/yschoi/codex_audit_qa13_20261213/M2/entry_results_draft.md:87), 96행.

   “validation 신호가 재현되지 않았다”는 관측 결과 요약으로는 가능하지만, **동일 조건의 replication 실패**처럼 쓰면 안 됩니다. “seed 3개로 이 크기를 가르기 어렵다는 뜻”도 가능한 설명이지 이번 비교가 입증한 원인은 아닙니다.

   추가해야 할 사실은 다음과 같습니다.

   - 저장 11-token의 기준·기억 없는 대조·Neocortex 제거 대조는 각각 **다른 학습 batch와 commit**에서 왔습니다. 기준 seed 42의 정확한 재현은 유용하지만 모든 대조·seed의 batch 차이를 제거하지는 않습니다.
   - Neocortex-removal interaction 변화에는 46-anchor gap 감소뿐 아니라 **11-token 기준 gap이 validation의 +0.19에서 저장 protocol의 +0.67로 커진 것**도 들어갑니다.
   - validation 단계와 재학습 단계는 학습량·평가 집합이 다릅니다. 같은 30 epoch라도 학습 file 전체를 쓰면 optimizer update 수도 달라집니다.
   - validation에서 관측한 interaction **+0.55**도 seed 7을 제외하면 **+0.2972 %p**입니다. 재학습의 기억 없는 gap만 seed 민감성이 있는 것은 아닙니다.
   - 이번 사전 예상은 이전 validation 학습 model의 **test-file 점수를 본 뒤 작성**됐습니다. 설정 선택은 validation으로 했지만, 맹검 확증 시험은 아닙니다.

   **수정 문장:**  
   > “validation에서 관측한 Neocortex-removal gap 증가 label은 저장 protocol 재학습의 test 평가에서 확인되지 않았다. 학습량, 평가 집합, 저장 비교 run과 선택 과정이 달라 원인을 seed 변동 하나로 설명할 수 없다.”

   96행의 “patch 8의 하락이 사라진다”도 다음으로 제한해야 합니다.

   > “32-sample 문맥 설정이 patch-8보다 높았던 validation 결과와 방향이 같다. 이번 저장 protocol 비교만으로 하락의 해결이나 단일 원인을 확정하지 않는다.”

   반면 **기억 없는 gap이 seed 42에 기대는 점은 이미 정직하게 공개**했습니다. 정확한 평균은 +0.513267 %p, seed 42 제외 평균은 +0.218750 %p이며, 출력 반올림 경계는 아닙니다.

7. **P2 — 실용성 판단과 중간 token 설정의 energy 투영을 제한해야 합니다.**  
   위치: [초안 5절:106](/home/yschoi/codex_audit_qa13_20261213/M2/entry_results_draft.md:106), 114–117행.

   “실용적인 해결책이 아니다”는 **등록된 정확도·비용 채택 기준 안에서는** 타당합니다. 모든 응용에서의 실용성을 판정한 것은 아닙니다.

   11-token 설정에 ablation·과거 개입 근거가 있다는 설명도 가능하지만, Neocortex 제거는 memory뿐 아니라 **깊이와 비선형 변환도 제거**합니다. 이를 token 수와 무관한 일반적 근거로 확대하면 안 됩니다.

   **수정 문장:**  
   > “46-anchor 설정은 등록된 정확도·비용 기준에서 채택 가능한 해결책이 아니다. 기존 11-token 설정에는 해당 조건에서의 ablation 및 과거 입력 개입 근거가 있으나, 이는 많은 token에서의 기여나 token 수에 독립적인 일반 법칙을 입증하지 않는다.”

   선택지 (가)는 다음도 보완해야 합니다.

   - 두 설정의 비용 비율만으로 선형 scaling을 검증할 수 없습니다. synaptic-operation 추정에는 빠진 attention 행렬 연산도 별도로 있습니다.
   - 약 2배라는 투영 자체도 **1.5배 채택 기준을 초과**합니다.
   - patch 32 / stride 8만으로 token 수는 정해지지 않습니다. [현재 code:672](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/model.py:672)에서 오른쪽 padding을 켜고 왼쪽 padding 24를 유지하면 **24개**, 왼쪽 padding 16이면 **23개**입니다.

   **수정 문장:**  
   > “중간 token 수는 미검증 후속 후보다. padding을 포함한 설정을 먼저 고정해야 한다. 비용을 단순 선형으로 가정하면 약 2.1배지만 실측값이 아니며, 이 가정 아래에서도 현재 1.5배 채택 기준에는 미달한다.”

8. **P3 — ‘같은 값 반복 허용’은 현재 같은 문자열 표기에 한정됩니다.**  
   위치: 위 명령줄 점검기 90–92행.

   `-lr 0.01 --learning_rate 0.010`은 parser에서 같은 값인데 점검기는 충돌로 거절합니다. 현재 실행 결과에는 영향이 없지만, typed value 비교로 고치거나 설명을 “같은 문자열 값 반복 허용”으로 제한해야 합니다.

**M1 수정별 확인**

| M1 항목 | 확인 |
|---|---|
| P1 `OUTWARD` 끝점 보강 | **해당 반례 수정 확인.** 두 끝점은 보류되고 인접한 안쪽 값은 stable. 공통 판정기의 독립 조합 누락은 위 별도 지적 |
| P2-2 gate strict parsing | **수정 확인.** 중복 key, malformed token, `RESULTjunk` 모두 메모리 검사에서 STOP |
| P2-3 학습 parser·반복 option | **부분.** 원래 29개 명령과 수치 alias 처리는 맞지만 boolean 충돌 누락 |
| P2-4 test 독립성·새 weight 사례·등록 commit | **요청한 보강 확인.** 독립 protocol 상수, missing/empty/link 사례가 추가됐고 `code_same('1dc0255c7')` 직접 통과 |
| P2-5 validation 반올림 상태 전달 | **수정 확인.** 상태를 보존하고 보류 문구를 출력 |
| P3 환경 기록 실패 예외 | **문서화 확인.** driver 수정은 없으며, 실제 pool log에는 필요한 환경·data hash 기록이 존재 |

**요청 6에 답할 문장 제안**

> 이번 실험으로 채택 가능한 해결책을 확보하지는 못했습니다. validation에서는 46개 anchor를 유지하면서 문맥을 32 sample로 넓힌 설정이 등록된 회복 기준을 충족했고, 90-epoch 학습은 부분 회복, 시험한 attention-scale 보정은 회복 기준 미달이었습니다. 다만 문맥 길이와 padding·overlap·embedding 변화가 함께 있어 단일 원인은 확정하지 못했습니다.
>
> 선택한 문맥 설정을 저장 protocol로 재학습한 결과, 11-token 기준 대비 평균 차이는 +0.0624 %p로 `no clear difference`였고 synaptic-operation 기반 energy 추정치는 4.2065배여서 채택 기준에 미달했습니다. Neocortex-removal gap이 더 커진다는 증거도 확인하지 못했습니다. 따라서 11-token이라는 한계를 이번 실험으로 해소했다고 주장할 수 없으며, 현재 근거는 해당 11-token 설정에서 관측한 ablation·개입 결과의 범위로 제시해야 합니다.