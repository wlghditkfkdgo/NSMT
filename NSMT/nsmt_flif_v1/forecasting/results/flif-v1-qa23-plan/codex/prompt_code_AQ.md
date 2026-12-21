# 감사 AQ — SWA 사후 실험(qa23 / E25)의 계획 v2와 구현 코드 감사

너는 독립 감사자다. 읽기 전용으로 일하고 파일을 쓰거나 고치지 않는다. **NSMT/docs/ASSESMENT.md에 append 금지.** 어떤 문서에도 append하지 않는다. 답은 한국어로, 학술 용어는 영어로 쓴다.

## 배경

- 사용자 요청 원문: "[SWA (Stochastic Weight Averaging, Izmailov et al., UAI 2018)]를 일부 task에 대해서 진행해보자."
- 이력
  - 계획 v1은 감사 AN을 받았다(`in/audit_AN_v1.md`).
  - v2(`in/plan_swa_v2.md`)는 AN 지적을 반영한 판이다. 대응표는 v2 §10에 있다.
  - 구현은 `in/new/`의 새 파일 다섯 개다. 기존 파일은 하나도 고치지 않았다.
    - `swa_posthoc.py`: 사후 SWA 본체
    - `check_qa23_unit.py`: 단위 점검(24 PASS)
    - `summarize_qa23.py`: 판정기
    - `test_summarize_qa23.py`: 판정기 test(41 PASS)
    - `qa23_driver.sh`: 실행 driver
  - 기존 코드 사본은 `in/code/`에 있다. 저장소 commit 4c72bdf0a와 같다. `data_provider/`는 forecasting 쪽 파일이다.
  - 문헌 노트: `in/lit/swa_literature.md`.
  - smoke 출력은 `in/smoke/`에 있다. 원본 3개를 K = 2로 줄여 돌렸다.
    - smoke 중 제 코드 버그 두 개가 드러나 고쳤다.
      - (1) `rel_dist`에서 GPU와 CPU tensor가 섞여 오류
      - (2) MIT-BIH 결과 CSV에 없는 `syn_energy_uJ` 열을 읽음
    - 고친 뒤 다시 돌린 출력이 들어 있다.

## 해 줄 일

1. **AN 대응 확인:** AN의 각 지적이 v2 본문과 코드에서 해결 / 부분 해결 / 미해결인지 판정하라. v2 §10 표를 믿지 말고 본문과 코드로 확인한다.
2. **SWA 구현이 계획과 논문(Algorithm 1)에 맞는지 코드로 검증하라.**
   - w_SWA ← ŵ에서 시작하는가. capture 단위(매 epoch 끝), n_models = K + 1, 누적 평균식, float64.
   - lr = 각 parameter group의 base lr × 0.1 상수인가. scheduler나 warmup이 끼어들지 않는가. 새 AdamW와 group 구성(`make_adamw` 인자)이 원본 run과 같은가.
   - seed 정책: MIT는 매 epoch, ETT는 한 번. BN pass 앞의 `set_random_seed`.
   - BN 재계산: momentum None, train mode, `reset_net`, batch 0개면 정지, momentum과 mode 복원. BN이 아닌 buffer의 불변 확인.
   - 다섯 arm(A0, A0BN, LAST, LASTBN, SWA)이 정말 정의대로 만들어지는가. 특히 무게 · BN 통계가 arm 사이에 새지 않는가.
3. **원본 재현 gate:** MIT-BIH는 `train_mode` 'training' 그대로의 `val_one_epoch`, ETT는 원소 단위 MAE. A0 test · energy 행 전체 비교. 원본 행 sha256 pin, config · weight · data sha256, link 정지. 이것들이 우회되거나 fail-open인 경로를 찾아라.
4. **test 비열람 구조:** test 지표가 `sealed/<arm>/` 밖(RESULT 행, `swa_result.json`, stdout)으로 새는 경로가 있는지 찾아라.
5. **판정기:**
   - qa22의 판정 함수를 그대로 쓰는가. 반올림 상자와 보류 규칙, 5단계 screen 순서, 분해 3항의 같은 분모를 본다.
   - fail-closed 조건이 빠진 곳은 없는가.
   - `--sha3`(S3 MIT-BIH 행은 pin commit에서 돌아 다른 sha를 가짐)의 처리가 맞는가.
6. **driver:**
   - queue 27 / 6의 구성.
   - job mode가 pin을 판정기의 등록값에서만 가져오는가.
   - raw.txt append의 lock.
   - PART B의 TAG3 검사(기존 코드 변경 금지, pin 파일 추가 확인)와 HEAD 검사.
   - 실패 시 STOP 줄.
7. **smoke 출력 확인:** gate, snap_check, BN batch 수, 시간, 보간 점이 기대와 맞는지 보라.
8. **버그를 적극적으로 찾아라.** 실행하면 틀린 숫자를 내거나 조용히 지나가는 경로를 구체적으로 적는다.

## 형식

- 맨 앞에 종합 판정을 한 줄로 쓴다: "승인" / "수정 후 승인" / "재설계 필요".
- 지적은 P1(결론이나 타당성을 바꿈) / P2(재현성 · 정확성) / P3(서술)로 나눈다. 각 지적에 위치(파일:줄), 문제, 근거, 수정안을 쓴다.
- 이어서 AN 대응 판정표를 쓴다.
- 마지막에 "실행 전에 반드시 고칠 것"을 짧게 정리한다.
- 확인하지 못한 것은 "확인 못 함"이라고 쓴다.
