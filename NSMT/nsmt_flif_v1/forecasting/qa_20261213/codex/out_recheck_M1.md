**판정: 추가 수정 필요.**

K의 주요 수정은 반영됐습니다. 다만 **반올림 끝점에서 `stable`을 잘못 반환하는 P1 반례가 남고**, 재현 gate의 raw parsing, 명령줄 alias 처리, test 독립성, validation 판정 전달에 검사 누락이 있습니다. 이번 감사에서 학습 code 변경이 필요한 결함은 발견하지 못했습니다. 보존된 artifact를 수정한 판정기로 다시 판정하고 변경 이유를 사후 기록하는 방식이 적절합니다.

파일은 생성·수정하지 않았습니다. 대상 code·manifest의 commit 일치, 문법, 등록 commit의 `code_same()`, 실제 학습 parser를 이용한 명령줄 29개 재해석, 메모리 내 반례, 저장 weight 9개의 hash를 확인했습니다. 임시 파일을 만드는 전체 test suite와 shell 점검기의 재실행은 **not run**입니다. 실제 validation run의 `config.pt` 경로가 이 환경에 없어 전체 `--precheck`와 실제 config 짝 대조도 **not run**입니다.

아래 줄 번호는 M1 복사본이며, 별도로 표시한 저장소 파일은 `1dc0255c7` 기준입니다.

| K 지적 | 수정이 맞는가 | 근거 |
|---|---|---|
| 1. P1 반올림 | **부분** | 독립 네 모서리는 추가됐고 K의 원래 반례도 보류됩니다. 정확한 산술에서는 F1 차이·부호 수·양수 energy 비율의 단조성 때문에 이 극값 검사로 충분합니다. 그러나 끝점의 float 오차로 누락되는 반례가 있습니다. [판정기:167](/home/yschoi/codex_audit_qa13_20261213/M1/summarize_qa13_tok0.py:167), [기존 judge:333](/home/yschoi/codex_audit_qa13_20261213/M1/summarize_qa13_judge.py:333), [기존 judge:508](/home/yschoi/codex_audit_qa13_20261213/M1/summarize_qa13_judge.py:508). |
| 2. P2 허용 목록 / precheck | **맞음** | 명령줄 점검 파일이 정확히 허용 목록에 추가됐습니다. 등록 commit `1dc0255c7`의 `code_same()`도 직접 통과했습니다. driver는 학습 전에 `--precheck`, 재현 run 뒤 `--gate-only`, 마지막에 전체 판정을 실행합니다. [판정기:45](/home/yschoi/codex_audit_qa13_20261213/M1/summarize_qa13_tok0.py:45), [판정기:291](/home/yschoi/codex_audit_qa13_20261213/M1/summarize_qa13_tok0.py:291), [driver:59](/home/yschoi/codex_audit_qa13_20261213/M1/qa13tok0_driver.sh:59). |
| 3. P2 config | **맞음** | 고정 protocol 검사와 기존 condition 검사에 더해, validation 짝의 **전체 key 합집합**에서 값 차이를 검사합니다. `CFG_FREE`는 validation switch·날짜·출력 경로뿐이며, validation switch는 별도로 False/True를 강제하므로 지나치게 넓지 않습니다. 다만 test fixture의 독립성은 미완입니다. [판정기:50](/home/yschoi/codex_audit_qa13_20261213/M1/summarize_qa13_tok0.py:50), [판정기:122](/home/yschoi/codex_audit_qa13_20261213/M1/summarize_qa13_tok0.py:122). |
| 4. P2 hash | **맞음** | 선택된 18 run의 weight hash를 JSON에 보존하고, 저장 9 run은 manifest와 대조합니다. 저장 파일도 직접 계산해 **9/9 일치**했습니다. **새 9 run에는 비교할 사전 weight hash가 없습니다.** 파일 검사와 digest 기록이며, 이전 weight와의 동일성 검증은 아닙니다. [판정기:151](/home/yschoi/codex_audit_qa13_20261213/M1/summarize_qa13_tok0.py:151), [판정기:204](/home/yschoi/codex_audit_qa13_20261213/M1/summarize_qa13_tok0.py:204). |
| 5. P2 명령줄 점검기 | **부분** | 현재 명령은 실제 학습 parser에서도 맞습니다. 변형 7개 중 left padding 변경은 `k2`에서, 나머지 6개는 `k2`와 `kp` 모두에서 실패했습니다. 그러나 short/long alias를 같은 인자로 정규화하지 않습니다. [점검기:49](/home/yschoi/codex_audit_qa13_20261213/M1/check_qa13tok0_cmd.sh:49), [점검기:69](/home/yschoi/codex_audit_qa13_20261213/M1/check_qa13tok0_cmd.sh:69), [점검기:95](/home/yschoi/codex_audit_qa13_20261213/M1/check_qa13tok0_cmd.sh:95). |
| 6. P2 test | **부분** | seed별 다른 값과 부호, validation 판정의 자리별 기대값, STOP 메시지 검사는 제대로 추가됐습니다. 제공된 STOP 출력도 해당 검사 경로와 맞습니다. 하지만 config fixture가 여전히 검사 대상 상수를 복사하며, 새 suite의 잘못된 weight 파일 사례는 추가되지 않았습니다. [test:25](/home/yschoi/codex_audit_qa13_20261213/M1/test_summarize_qa13_tok0.py:25), [test:73](/home/yschoi/codex_audit_qa13_20261213/M1/test_summarize_qa13_tok0.py:73), [test:108](/home/yschoi/codex_audit_qa13_20261213/M1/test_summarize_qa13_tok0.py:108), [test:143](/home/yschoi/codex_audit_qa13_20261213/M1/test_summarize_qa13_tok0.py:143). |
| 7. P2 driver | **맞음** | 본 학습과 재현 run 모두 이전 raw 결과·학습 폴더를 거절합니다. tracked/untracked code 검사와 HEAD–tag 검사가 있고, 결과 개수·SKIP 및 precheck/gate/최종 판정 실패는 STOP으로 이어집니다. 최종 판정 실패 뒤 `ALL DONE`으로 진행하지 않습니다. 환경 기록 실패 처리는 아래 P3 예외입니다. [driver:45](/home/yschoi/codex_audit_qa13_20261213/M1/qa13tok0_driver.sh:45), [driver:50](/home/yschoi/codex_audit_qa13_20261213/M1/qa13tok0_driver.sh:50), [driver:70](/home/yschoi/codex_audit_qa13_20261213/M1/qa13tok0_driver.sh:70). |
| 8. P2 label | **맞음** | Neocortex-removal gap의 두 설정 간 차이로 제한됐습니다. token 수의 일반 법칙이나 memory mechanism을 주장하지 않으며, 해당 interaction의 반올림 경계에서는 label도 보류합니다. [판정기:232](/home/yschoi/codex_audit_qa13_20261213/M1/summarize_qa13_tok0.py:232), [사전 등록:60](/home/yschoi/codex_audit_qa13_20261213/M1/entry_prereg_tok0_committed.md:60). |
| 6번 의견: 재현 gate | **부분** | 파싱된 결과의 39 field는 모두 비교합니다. 각 field의 변경·누락 39개씩도 직접 거절됨을 확인했습니다. 제외는 정확히 `time_s / sha / dir`이며, gate와 새 9 run의 commit 식별자는 각각 등록 commit과 같아야 합니다. 다만 파싱 전에 잘못된 원문을 거절하는 검사가 빠졌습니다. [판정기:89](/home/yschoi/codex_audit_qa13_20261213/M1/summarize_qa13_tok0.py:89), [판정기:183](/home/yschoi/codex_audit_qa13_20261213/M1/summarize_qa13_tok0.py:183), [판정기:201](/home/yschoi/codex_audit_qa13_20261213/M1/summarize_qa13_tok0.py:201). |

잔존·추가 지적은 다음과 같습니다.

1. **P1 — 반올림 구간의 정확한 끝점을 놓칩니다.**  
   위치: [판정기:173](/home/yschoi/codex_audit_qa13_20261213/M1/summarize_qa13_tok0.py:173), [기존 judge:340](/home/yschoi/codex_audit_qa13_20261213/M1/summarize_qa13_judge.py:340), [기존 judge:510](/home/yschoi/codex_audit_qa13_20261213/M1/summarize_qa13_judge.py:510).

   세 seed 모두 A/B의 F1이 `0.904999 / 0.900000`, energy가 각각 `9.00`이면, 등록된 ±마지막 자리 반 단위 구간의 최대 차이는 정확히 **+0.500000 percentage point**입니다. 그러나 code는 이를 `0.49999999999998934`로 계산하여 `no clear difference, stable`을 반환합니다.

   F1을 `0.500999 / 0.500000`으로 두면 같은 문제가 adoption bar에도 생깁니다. 정확한 최대 차이는 **+0.100000 percentage point**지만, code는 `0.09999999999999454`로 계산하여 `below, stable`을 반환합니다. 두 경우 모두 메모리 내 실행으로 확인했습니다.

   **수정:** 출력 문자열과 반올림 구간 끝점을 `Decimal` 등으로 정확하게 계산하거나, 보수적인 outward rounding을 적용하십시오. 등록 threshold를 바꾸지 말고, 위 두 끝점 반례를 regression test에 추가해야 합니다.

2. **P2 — 새 재현 gate가 중복 key와 malformed token을 허용합니다.**  
   위치: [판정기:92](/home/yschoi/codex_audit_qa13_20261213/M1/summarize_qa13_tok0.py:92), [판정기:194](/home/yschoi/codex_audit_qa13_20261213/M1/summarize_qa13_tok0.py:194). 호출되는 저장소 `summarize_nqu.py:145–156`은 정규식 결과를 `dict`로 바꿉니다.

   새 gate suite는 `strict_raw()` 대상에 들어가지 않습니다. 따라서 잘못된 `f1` 뒤에 정상 `f1`을 중복 기록하거나, 정상 행에 `GARBAGE`를 붙이거나, 시작을 `RESULTjunk`로 바꿔도 gate가 통과합니다. 실제 parser와 gate 함수에 메모리 입력을 공급하여 세 경우 모두 확인했습니다. `same_fields()`가 비교할 때는 잘못된 원문 정보가 이미 사라진 상태입니다.

   **수정:** 새 gate의 raw 파일에도 먼저 `strict_raw()`를 적용하십시오. 중복 key·형식 불량·정확하지 않은 `RESULT` 시작을 거절하는 test를 `--gate-only`와 전체 판정 경로에 추가해야 합니다.

3. **P2 — 명령줄 검사가 실제 argparse의 alias 의미를 반영하지 않습니다.**  
   위치: [점검기:49](/home/yschoi/codex_audit_qa13_20261213/M1/check_qa13tok0_cmd.sh:49), [점검기:70](/home/yschoi/codex_audit_qa13_20261213/M1/check_qa13tok0_cmd.sh:70). 실제 alias 정의는 저장소 `classification/config.py:66–69`입니다.

   올바른 `--epoch 30`도 `kp`는 거절합니다. 반대로 새 명령과 비교 명령 양쪽에 `--epoch 90`을 추가하면 **`k2=True, kp=True`**인데, 실제 학습 parser의 epoch는 90입니다. `--learning_rate 0.02`, `--batch_size 256`도 같습니다.

   **수정:** short/long alias를 동일 destination으로 정규화하고 실제 지정 순서 또는 중복 거절 정책을 적용하십시오. 현재 명령 29개 자체의 오류는 아니지만, 점검기의 검출 능력은 아직 설명보다 좁습니다.

4. **P2 — config test fixture가 검사 대상의 정답을 복사합니다.**  
   위치: [test:73](/home/yschoi/codex_audit_qa13_20261213/M1/test_summarize_qa13_tok0.py:73), [test:90](/home/yschoi/codex_audit_qa13_20261213/M1/test_summarize_qa13_tok0.py:90), [test:204](/home/yschoi/codex_audit_qa13_20261213/M1/test_summarize_qa13_tok0.py:204).

   `add_proto()`가 `K.PROTO`를 그대로 복사하여 새 config와 validation 짝을 만듭니다. 따라서 `max_lr`처럼 별도 기대값 assert가 없는 항목은 잘못된 production 상수가 fixture에도 그대로 들어갑니다. 또한 manifest 변형 test는 있지만 새 suite의 weight 파일 누락·빈 파일·symbolic link test는 없습니다. 기존 judge test를 import해도 그 `main()`은 실행되지 않습니다.

   **수정:** production `PROTO`와 독립적인 기대 config를 고정하십시오. 새 suite의 잘못된 weight 파일 사례와 실제 등록 commit의 `code_same()` 검사도 test에 포함해야 합니다.

5. **P2 — validation 단계 판정 전달에서 반올림 보류 정보가 사라집니다.**  
   위치: [판정기:210](/home/yschoi/codex_audit_qa13_20261213/M1/summarize_qa13_tok0.py:210), [판정기:219](/home/yschoi/codex_audit_qa13_20261213/M1/summarize_qa13_tok0.py:219), [판정기:269](/home/yschoi/codex_audit_qa13_20261213/M1/summarize_qa13_tok0.py:269).

   validation 단계에서 `verdict` 문자열만 복사하고 `rounding`은 버립니다. 기존 judge가 판정을 보류했더라도 새 보고서에는 `better` 등이 그대로 표시될 수 있습니다. `rounding_flags`도 기존 judge 실행 뒤부터 잘라 담으므로 이를 보완하지 못합니다.

   **수정:** 전달하는 각 판정에 `rounding` 상태를 함께 보존하고 출력에도 보류를 표시하십시오. **제공된 실제 manifest에서는 해당 판정이 모두 `stable`이므로, 현재 고정된 validation 결과의 오표시는 확인되지 않았습니다.**

6. **P3 — 환경 기록 실패는 STOP으로 처리되지 않습니다.**  
   위치: [driver:57](/home/yschoi/codex_audit_qa13_20261213/M1/qa13tok0_driver.sh:57), [사전 등록:125](/home/yschoi/codex_audit_qa13_20261213/M1/entry_prereg_tok0_committed.md:125).

   데이터 hash·환경 조회를 command substitution 안에서 실행하지만 종료 상태를 검사하지 않습니다. 기록 명령이 실패해도 다음 단계로 진행할 수 있으므로 “어느 단계든 실패하면 STOP”이라는 설명에는 예외가 있습니다.

   **수정:** 기록 명령의 성공과 필수 출력 존재를 명시적으로 검사하거나, 문서에서 이 기록이 best-effort임을 구분하십시오.

사전 등록 **0·2·4절의 해석 제한은 대체로 충분합니다.** 같은 protocol의 patch-8 대조 부재, test-file 점수를 본 뒤 작성한 예상, `no clear difference`가 equivalence·non-inferiority를 뜻하지 않는다는 점, 세 seed의 운영 규칙이 statistical significance test가 아니라는 점, token 수와 stride·padding·overlap의 동시 변화가 명시돼 있습니다. [0절](/home/yschoi/codex_audit_qa13_20261213/M1/entry_prereg_tok0_committed.md:3), [2절](/home/yschoi/codex_audit_qa13_20261213/M1/entry_prereg_tok0_committed.md:60), [4절](/home/yschoi/codex_audit_qa13_20261213/M1/entry_prereg_tok0_committed.md:95).

결과 보고에서도 이 제한을 유지하고, energy는 **synaptic-operation 기반 추정치**, 새 9 run의 hash는 **비교 기준 없는 최초 digest 기록**이라고 명시해야 합니다.