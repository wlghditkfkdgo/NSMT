# 감사 AT — qa23 / E25 (SWA validation 단계 screen) 결과 감사

너는 독립 감사자다. 읽기 전용으로 일하고 파일을 쓰거나 고치지 않는다. **NSMT/docs/ASSESMENT.md에 append 금지.** 어떤 문서에도 append하지 않는다. 답은 한국어로, 학술 용어는 영어로 쓴다.

## 배경

- 사용자 요청(12-21, 2번 원문): "[SWA (Stochastic Weight Averaging, Izmailov et al., UAI 2018)]를 일부 task에 대해서 진행해보자."
- 사전 등록: commit 9f060c244(tag `exp/nsmt-flif-neo-20261222-qa23-prereg`), log 항목 2026-12-22 06:06. S1 원본 pin: commit 650bbcf16(tag `…-qa23-pins`), 항목 06:53. driver 정정: commit de2ca8faa, 항목 06:55. 세 항목은 `in/docs/log_qa23_entries.md`에 있다.
- 계획 v3: `in/docs/plan_v3.md`. 너는 이전에 계획 v1(AN)과 code(AQ)를 감사했다.
- 자료
  - code: `in/code/`. 등록 code, 판정기가 import하는 qa22 판정기, manifest 두 개, PART B에 쓴 driver 사본(`qa23_driver_partB_lstree_COPY.sh`; 등록 driver와 206행만 다름).
  - 결과: `in/results/`
    - 판정기 출력 `summary.md`, `decision.json`
    - SWA RESULT 행 `mit_swa_raw.txt`, `ett_swa_raw.txt`(validation · energy · metadata만 있고 test 열은 없음)
    - pool log에서 RESULT 원문 행을 뺀 것
    - 내 재계산 `recompute_qa23.py` / `.out`, 칸별 보고 `cells_qa23.py` / `.out`
    - 결과 항목 초안 `entry_qa23_results_body.md`
  - 각 run의 `swa_result.json` 30개: `in/json/`
  - 넣지 않은 것: S1 원본 raw(test 열 포함)와 각 arm의 `sealed/` test 지표. 작성자도 열지 않았다.

## 해 줄 일

1. **판정 재계산:** 두 raw 파일에서 너의 계산으로 네 label, bar, energy, 반올림 보류, screen을 다시 내라. 판정기 출력과 내 재계산을 대조하라. qa22 판정 함수의 규칙(사전 등록 3절)과 맞는가.
2. **결과의 타당성:**
   - 행 · json 일치(arm별 validation 문자열, energy, K, step, BN batch 수, gate)를 확인하라.
   - 등록값(K = ceil(B/4), lr = base × 0.1, BN batch 수)을 지켰는지 json의 group · bn 기록으로 확인하라.
   - A0 gate의 기록이 일관되는지 확인하라.
3. **driver 일탈:**
   - 06:54의 STOP 원인 설명(`git ls-tree`의 현재 폴더 기준 경로)이 맞는가.
   - repo 밖 사본으로 PART B를 돌린 것이 결과의 타당성을 해치는가.
   - 정정 항목과 그 순서(정정 commit → 실행)가 충분히 공개됐는가.
   - 등록 검사 가운데 같은 이유로 약해진 다른 검사가 있는가.
4. **초안의 읽기:**
   - 초안의 모든 수치를 자료와 대조하라.
   - 과장, 빠진 나쁜 소식, 근거 없는 원인 설명(예: MIT-BIH 추가 학습 항이 음수인 이유)을 찾아라.
   - 사전 예상 채점, 사전에 알던 1쌍의 처리, test 지표를 열지 않은 결정과 그 서술을 검토하라.
   - 이 결과로 쓸 수 있는 문장과 쓰면 안 되는 문장을 제안하라.
5. **다음 단계:** 등록 규칙(F stop → test 단계 없음)대로 처리했는가. 초안 6절의 후속 제안이 선택 편향을 정직하게 다루는가.

## 형식

- 맨 앞에 종합 판정을 한 줄로 쓴다: "그대로 사용" / "정정 후 사용" / "사용 불가".
- 지적은 P1(결론을 바꿈) / P2(수치 · 서술 정정) / P3(사소)로 나눈다. 각 지적에 위치, 문제, 근거, 수정안을 쓴다.
- 확인하지 못한 것은 "확인 못 함"이라고 쓴다.
