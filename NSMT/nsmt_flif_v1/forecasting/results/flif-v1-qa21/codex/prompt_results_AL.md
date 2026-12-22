# 감사 AL — qa21 / E23 결과 감사 (규칙 (b) main table: ETT 16칸 + AD 4 dataset)

너는 독립 감사자다. 읽기 전용으로 일하고 파일을 쓰거나 고치지 않는다. **NSMT/docs/ASSESMENT.md에 append 금지.** 어떤 문서에도 append하지 않는다. 답은 한국어로, 학술 용어는 영어로 쓴다.

## 배경

- 사용자 요청 원문(12-21): "2. ETT 남은 12칸과 AD를 (b)로 재학습해줘. (아직 (b)가 확정은 아님. 결과를 보고 다시 논의)"
- 사전 등록: `in/docs/log_20261221_1738_qa21_prereg.md` (commit d717b462c, tag `exp/nsmt-flif-neo-20261221-qa21-prereg`). 판정 규칙은 5절, 사전 예상은 7절이다.
- 판정기 v2 정정: `in/docs/log_20261221_1806_qa21_judge_v2_correction.md` (commit 4f5a644cb). 학습이 도는 동안, 판정 출력이 나오기 전에 commit했다고 기록돼 있다.
- 작성자가 판정 전에 qa21 AD test 행 2개를 봤다고 공개한 기록: `in/docs/log_20261222_0553_qa22_results_section0.md` 19행 부근.
- 결과 항목 초안(작성자): `in/docs/draft_results_entry.md`. 이 초안의 수치와 서술을 감사하는 것이 주 목적이다.

## 자료

- 코드(`in/code/`): 판정기 `summarize_qa21.py`(v2)와 test, 의존 모듈(`summarize_qa20.py`, `summarize_qa18.py`, `summarize_hd01.py`, `summarize_hwd.py`, `summarize_hdrop.py`), driver `qa21_driver.sh`, 명령 점검 `check_qa21_cmd.sh`, runner 3개, 재평가 `reeval_ad_qa21.py`, `train_ad.py`, `ad_metrics.py`.
- 원 결과(`in/results/`)
  - `ett/*.raw.txt`: qa21 새 72행, gate 2행, qa20 행, 규칙 (a) 원본 suite 3개.
  - `ad/*.raw.txt`: qa21 24행, 저장 suite 3개, 참고 json 2개.
  - 실제 저장소에서는 `<suite>/raw.txt` 경로다. 판정기를 그대로 돌릴 수 없으면 직접 parser를 써서 재계산하라.
- 공개 행과 SpikF energy(`in/refs/`): commit 2f82e2a2d의 `refs16.json`, `spikf_syops_<ds>.csv`.
- 판정 출력(`in/outputs/`): `v2/`(판정기 v2), `v1/`(driver가 돌린 등록 판정기 v1).
- 점검 자료(`in/checks/`)
  - RESULT 줄을 뺀 pool log와 driver console
  - 판정기 v2 stdout
  - 작성자의 독립 재계산 `recompute_qa21.py`와 출력
  - 재평가 출력(`reeval_*.out`)

## 해 줄 일

1. **독립 재계산.** 사전 등록 5절의 규칙만으로 다음을 다시 계산하라. 판정기 출력과 작성자 초안의 수치를 각각 대조하고, 불일치를 모두 적는다.
   - C1, C3 (등록 판정)
   - C2, C4 (보고)
   - T1: 16칸 평균, 행별 margin · line, 칸 수, 9행 순위, energy 규칙
   - T2: 4 dataset 평균, 무작위 PA-F1 비교
   - 정확한 유리수 또는 Decimal로 계산하라.
   - 4 모서리 반올림 보류와 붕괴 검사(최근 평균 예측의 0.1 % 안)가 어느 비교도 보류하지 않는지 확인하라.
2. **v1과 v2의 차이.** 판정이 같은지 확인하라. 표시가 다른 곳(넷째 자리 등)의 원인이 맞는지 보라.
3. **행 · artifact 점검의 범위.** 판정기 v2의 멈춤 조건(사전 등록 5절 "멈춤", 정정 항목 P1-1 · P2-4 · P2-5 · P2-6 · P2-9)이 실제 자료에서 빠짐없이 작동했는가. 제공 자료로 확인할 수 없는 것은 "확인 못 함"이라고 쓴다.
4. **재평가(P2-3).** 재평가 출력이 등록 요구(≥ 1 pop LIF (나) run과 ≥ 1 Spikformer(DE) run, 최저 ≠ 마지막, 새 process, 같은 argv, 모든 열 대조)를 충족하는가.
5. **사전 예상 채점(초안 5절)이 맞는가.** 특히 P1(ETTh1 방향), P2, P6(경계 −1.00475 %p)을 확인하라.
6. **판정 전 열람의 영향.** 작성자가 판정 전에 본 AD 행 2개가 판정 규칙 · 판정기 · 비교 대상의 선택에 영향을 줄 수 있었는가. 시각과 commit 순서로 판단하라.
7. **서술 감사.** 초안의 문장이 수치보다 강하게 말하는 곳을 찾아라. 특히 다음을 보라.
   - "SpikF보다 낫다고 말할 수 없다"
   - 규칙 (a) / (b) 결정 자료(7절)
   - AD PA-F1에 관한 문장
   - "Spikformer(DE) 대비 정확도 우위 확인 안 됨"
   - 한계 목록에서 빠진 것을 찾아라.
   - 쓰면 안 되는 문장과 쓸 수 있는 문장을 제안하라.

## 형식

- 맨 앞에 종합 판정을 한 줄로 쓴다: "그대로 사용" / "정정 후 사용" / "사용 불가".
- 지적은 P1 / P2 / P3로 나누고, 각 지적에 위치(초안 줄, 파일 줄), 문제, 근거(계산 포함), 수정안을 쓴다.
  - P1: 결론이나 판정을 바꿈.
  - P2: 수치 · 서술 정정.
  - P3: 사소함.
- 이어서 재계산 대조표(항목 · 판정기 · 초안 · 감사자 값 · 일치 여부)를 쓴다.
- 마지막에 결과 항목에 쓸 수 있는 문장과 쓰면 안 되는 문장을 정리한다.
- 확인하지 못한 것은 "확인 못 함"이라고 쓴다. 추측을 사실처럼 쓰지 않는다.
