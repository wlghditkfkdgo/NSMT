**판정: 수정 후 승인.**

실험 구성은 등록된 다음 단계에 부합합니다. 다만 등록 commit에서 발생할 확정적인 중단, 불완전한 검사, 반올림 경계의 오판 가능성을 고쳐야 합니다.

파일은 수정하지 않았습니다. Python 문법 검사, shell 문법 검사, Git 내용 비교, 명령줄 원문 비교와 메모리 내 반례 계산을 수행했습니다. 임시 파일을 만드는 전체 test suite와 학습은 **not run**입니다.

**규칙과 구현에서 확인된 사항**

- [상위 규칙](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/docs/MODI_PROJECT_LOG.md:23698)은 부분 회복한 설정 중 평균 validation macro-F1이 최고인 설정과 두 대조의 재학습을 요구합니다. 실제 값은 긴 문맥의 46-anchor model(`lp`) 0.9168843, 90-epoch 설정 0.9048733입니다. 따라서 선택과 **model·기억 없는 대조·Neocortex 제거 대조 × 3 seeds = 9 run**은 맞습니다. 필수 대조가 빠지지 않았습니다.
- 복사된 judge 출력 두 파일은 commit `86a0934e1`의 파일과 byte 단위로 같습니다. judge와 기존 judge test도 현재 checkout·`86a0934e1`·`6ea4f79c1` 사이에 같습니다.
- 저장 11-token 행은 모두 전체 학습 파일을 사용하는 `VAL=0`, 30 epochs, learning rate 0.01, test 표본 32,833개입니다. 제공된 명령줄 27개를 짧은 옵션까지 직접 비교하면, Q/B 차이는 등록된 token 옵션과 이름이고 Q/V 차이는 validation 옵션과 이름입니다. **현재 제공된 명령줄 자체에서 조건 혼합은 발견하지 못했습니다.**
- 새 suite를 `Z.build()` **뒤에** 등록하고, 저장 행 선택 목록을 비운 뒤 9개를 다시 넣고, `finally`에서 suite를 제거하는 순서는 맞습니다. seed별 차이도 고정 seed 순서로 계산합니다. 새 행의 조건·seed 집합·중복·단일 commit 식별자·marker 검사도 작동하는 구조입니다.
- driver의 RESULT 9 / SKIP 0 검사는 pool의 반환 코드 문제를 보완합니다. 판정 pipeline 직후 `PIPESTATUS[0]`를 검사하므로 **판정 프로세스가 실패하면 `ALL DONE`은 출력되지 않습니다.**

**지적**

1. **P1 — 반올림 경계에서 채택 기준을 잘못 `stable`로 판정할 수 있습니다.**  
   위치: [summarize_qa13_judge.py:502](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/summarize_qa13_judge.py:502), 이를 호출하는 [summarize_qa13_tok0.py:90](/home/yschoi/codex_audit_qa13_20261213/K/summarize_qa13_tok0.py:90).

   `vc()`는 F1과 energy를 같은 방향으로 움직이는 두 경우만 검사합니다. 그러나 채택에는 **높은 F1과 낮은 energy**가 유리하므로 독립적인 조합을 확인해야 합니다.

   읽기 전용 계산으로 재현한 반례는 세 seed 모두 A/B의 F1이 `0.901000 / 0.900000`, energy가 `15.02 / 10.01`인 경우입니다. 현재 함수는 `bar=below, rounding=stable`을 반환합니다. 각 출력값을 마지막 자리의 반 단위 이내에서 F1에는 유리하게, energy에도 유리하게 움직이면 평균 차이 `+0.1001 percentage point`, energy 비율 `1.499251`로 **`bar=pass`**가 됩니다.

   **수정:** F1 차이와 energy 비율의 경계를 독립적으로 조합하십시오. 기존 judge를 보존하려면 새 wrapper에서 adoption bar 검사를 보강할 수 있습니다. 현재 제공된 실측값은 이 반례의 경계에 있지 않습니다.

2. **P2 — 초안대로 commit하면 `code_same`이 정상 등록 파일을 거절합니다.**  
   위치: [summarize_qa13_tok0.py:38](/home/yschoi/codex_audit_qa13_20261213/K/summarize_qa13_tok0.py:38), [entry_prereg_tok0.md:79](/home/yschoi/codex_audit_qa13_20261213/K/entry_prereg_tok0.md:79).

   commit 대상인 `forecasting/scripts/check_qa13tok0_cmd.sh`가 `NONTRAIN`에 없습니다. 이 파일은 제외되는 results·감사 기록 경로에도 속하지 않습니다. 따라서 현재 HEAD 검사가 통과하더라도 **등록 commit에서는 실패하며, driver는 이를 9 run 이후에 발견합니다.**

   **수정:** 해당 파일만 정확히 허용 목록에 추가하고, 등록 commit의 `code_same`과 기존 judge의 재학습 대상 확인을 학습 전에도 실행하십시오. 현재 확인한 평가·진단 9개 파일의 허용은 타당합니다.

3. **P2 — `config.pt` 감사가 “등록 조건 전체 확인”이라는 설명보다 좁습니다.**  
   위치: [summarize_qa13_tok0.py:85](/home/yschoi/codex_audit_qa13_20261213/K/summarize_qa13_tok0.py:85), [summarize_qa13_judge.py:253](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/summarize_qa13_judge.py:253).

   실제 기대값 목록에는 `lr`, `batch_size`, `token_pad`, scheduler, weight decay, head regularisation 등 일부 핵심 조건이 없습니다. 기대 config에 `lr=0.02`, `batch_size=256`, `token_pad=0`, `cls_head_dropout=0.3`을 각각 넣어도 `cfg_diff()`는 빈 결과를 반환했습니다. RESULT와 폴더 이름이 맞더라도 잘못 복사된 config를 놓칠 수 있습니다.

   **수정:** 새 wrapper에서 저장 protocol과 token 설정의 핵심 config 값을 추가 대조하십시오. test fixture도 검사 함수의 `expect_cfg()`만으로 만들지 말고, 독립적으로 고정한 기대 config를 포함해야 합니다.

4. **P2 — 계산한 checkpoint hash가 새 판정 산출물에서 사라집니다.**  
   위치: [summarize_qa13_tok0.py:117](/home/yschoi/codex_audit_qa13_20261213/K/summarize_qa13_tok0.py:117), [summarize_qa13_judge.py:292](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/summarize_qa13_judge.py:292).

   기존 감사는 weight 파일의 존재·비어 있지 않음·symbolic link 여부를 확인하고 SHA-256을 계산합니다. 하지만 새 wrapper는 `Z.MAN`을 반환하지 않아 새 결과 JSON에 hash가 남지 않습니다. 또한 digest 계산 자체는 기존 checkpoint와의 동일성 검증이 아닙니다.

   **수정:** 선택된 18개 행의 weight hash를 JSON에 보존하십시오. 저장 행은 기존 judge manifest와 비교하고, 문서에는 파일 검사·hash 기록·동일성 검증을 구분해 적으십시오.

5. **P2 — 명령줄 점검에 실제로 잘못된 명령도 통과하는 assert가 있습니다.**  
   위치: [check_qa13tok0_cmd.sh:39](/home/yschoi/codex_audit_qa13_20261213/K/check_qa13tok0_cmd.sh:39), [동일 파일:70](/home/yschoi/codex_audit_qa13_20261213/K/check_qa13tok0_cmd.sh:70).

   `opts()`는 `--` 옵션만 읽습니다. 실제 runner의 `-e`, `-lr`, `-bs`는 무시됩니다. 실제 Q1 명령에서 이를 각각 90 epochs, learning rate 0.02, batch 256으로 바꿔도 parser 결과는 동일했습니다. epoch 검사는 실제 옵션이 아닌 `--epochs`를 조회하며, 없으면 30을 넣어 통과합니다. dropout 검사도 실제 `--cls_head_dropout` 대신 `--head_dropout`을 확인합니다.

   **수정:** short/long option alias를 모두 처리하고 필수 옵션 누락은 실패시켜야 합니다. 위 변경 각각을 거절하는 negative test를 추가하십시오. 현재 원문 명령줄이 맞다는 사실과 점검기의 검출 능력은 별개입니다.

6. **P2 — 새 test의 T4 검사가 예상 판정을 검증하지 않으며, 중요한 경계 사례가 빠졌습니다.**  
   위치: [test_summarize_qa13_tok0.py:81](/home/yschoi/codex_audit_qa13_20261213/K/test_summarize_qa13_tok0.py:81), [동일 파일:95](/home/yschoi/codex_audit_qa13_20261213/K/test_summarize_qa13_tok0.py:95).

   T1–T3와 대조 간 비교의 수치 assert는 의미가 있습니다. 반면 validation-stage 전달 검사는 허용된 문자열 중 하나인지와 key 집합만 확인합니다. 잘못된 판정을 전달하거나 두 interaction을 바꿔도 통과할 수 있습니다. 모든 seed에 같은 offset을 심어 seed 대응 오류에 대한 검출력도 약합니다.

   **수정:** T4의 예상 판정을 값별로 고정하고, seed마다 다른 차이와 부호를 넣으십시오. 위 반올림 반례, 누락된 config 조건, hash 출력, 등록 예정 파일 집합의 `code_same`, 새 suite의 중복·잘못된 weight 사례도 추가해야 합니다. 기존 judge test를 import하는 것만으로 그 test의 `main()`까지 실행되지는 않습니다.

7. **P2 — raw 결과가 없는 기존 학습 폴더를 재사용할 수 있습니다.**  
   위치: [qa13tok0_driver.sh:41](/home/yschoi/codex_audit_qa13_20261213/K/qa13tok0_driver.sh:41).

   기존 `raw.txt`와 forecasting 판정 폴더는 거절하지만, `classification/log/flif-v1-mitbih-tok0/`는 검사하지 않습니다. 9개 작업이 queue에서 모두 꺼내진 뒤 RESULT 생성 전에 중단되면, 같은 날 재실행에서 같은 run 경로를 다시 사용할 수 있습니다. 학습 코드는 기존 CSV에 append하고 config·checkpoint는 덮어씁니다.

   **수정:** 시작 전에 해당 suite의 기존 학습 artifact도 확인하십시오. 재시도는 기존 artifact를 보존하면서 별도로 명시한 실행 경로를 사용해야 합니다. 현재의 결과 계수와 판정 종료 코드 검사는 유지하면 됩니다.

8. **P2 — Neocortex label이 등록된 관찰 문장보다 넓습니다.**  
   위치: [summarize_qa13_tok0.py:111](/home/yschoi/codex_audit_qa13_20261213/K/summarize_qa13_tok0.py:111), [entry_prereg_tok0.md:35](/home/yschoi/codex_audit_qa13_20261213/K/entry_prereg_tok0.md:35).

   초안은 “Neocortex 제거 gap이 46 anchors에서 더 크다”인데, code는 `more tokens, larger Neocortex contribution`을 덧붙입니다. 이 비교는 두 token 수와 함께 stride·padding·patch overlap이 달라지는 두 설정의 비교입니다. **token 수에 따른 일반적 증가 법칙, 필요성, 기억 기능의 기전 증명**까지 제공하지 않습니다.

   **수정:** “이 MIT-BIH protocol에서 46-anchor 설정의 Neocortex-removal gap이 저장 11-token 설정보다 크다”로 제한하십시오. 기억 기능에 관한 해석은 기억 없는 대조 결과를 별도로 요구해야 합니다.

**사전 예상과 사용자 질문에 대한 해석 범위**

[초안 6행과 47행](/home/yschoi/codex_audit_qa13_20261213/K/entry_prereg_tok0.md:6)은 test-file 점수를 본 뒤 예상했음을 명확히 밝힙니다. 참고표 수치도 commit의 raw 결과와 맞습니다. 설정 선택은 validation으로 이루어졌지만, 이번 test 해석을 **blind confirmatory test**라고 부를 수는 없습니다.

T1의 `no clear difference`는 **equivalence나 non-inferiority를 입증하지 않습니다.** 현재 label의 “equality is not shown”은 적절합니다. 이 결과만으로 “성능 하락을 해결했다”는 표현은 피해야 하며, 특히 synaptic-operation 기반 추정 energy가 약 4.3배이면 등록된 채택 기준을 충족하지 않습니다. 또한 이번 9 run에는 `VAL=0`의 patch-8 대조가 없으므로, 같은 protocol에서 patch-8 대비 회복량을 직접 측정한 결과도 아닙니다. 이는 상위 규칙의 대조 누락은 아니며 **주장 범위의 제한**입니다.

**6번 — 재현 gate 생략에 대한 의견**

**추가 seed-42 재현 run을 무조건 요구하지는 않습니다.** 학습 code의 동일성, 기존 재현 gate 통과, 동일한 데이터와 실행 환경이 확인되면 이번 단계에서 반복을 생략할 수 있습니다.

다만 현재 `code_same`은 Git의 code만 비교하고, [driver의 데이터 검사](/home/yschoi/codex_audit_qa13_20261213/K/qa13tok0_driver.sh:35)는 두 CSV가 비어 있지 않은지만 확인합니다. 과거 gate가 현재 CSV 내용이나 설치된 PyTorch·CUDA·관련 package의 동일성까지 보증하지는 않습니다.

따라서 승인 조건은 다음 둘 중 하나가 적절합니다.

- 과거 gate와 현재 실행의 **CSV hash 및 환경 기록이 동일함을 확인·기록**하고 gate 생략.
- 그 동일성을 입증할 기록이 없다면 **11-token 기준 model의 seed-42 재현 run 1개를 별도 suite에서 먼저 수행**하고, 기존 방식대로 `time_s / sha / dir` 외 결과 field를 비교한 뒤 9 run 시작.

두 번째 방법을 택하더라도 세 seed 전체나 다른 dataset의 재현을 다시 요구할 필요는 없습니다.