# Codex 계획 감사 AC — qa18 사전 등록 (학습 시작 전)

당신은 이 저장소 실험의 독립 감사자입니다. **read-only**로 작업합니다. 어떤 file도 만들거나 고치지 마십시오. `NSMT/docs/ASSESMENT.md`에 append 금지. 모델 학습 · 추론 · data 다운로드 금지.

## 배경
- 저장소: 현재 폴더(git). 기준 commit `9565bfd18`(branch `exp/nsmt-flif-neo`). 실험 기록은 `docs/MODI_PROJECT_LOG.md`(append-only). 등록부는 `NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md`.
- 이번 변경은 아직 commit되지 않았습니다. 변경된 · 새 file과 점검 출력은 모두 `/home/yschoi/codex_audit_qa16_20261215/AC/files/`에 복사해 두었습니다(`/dev/shm`은 보이지 않습니다). 기준 code는 `git show 9565bfd18:<path>`로 읽으십시오.
- 사용자 요청(12-16 14:55) 1 · 3번 원문:
  > 1. novelty 때문이 아니라, 예측 task에서의 성능을 올리기 위해서 SpikF temporal synchoronization만 취해보려고 했던 거야.
  > 3. [patch 32 + slide 8] 혹은 [patch 32 + slide 1] 과 같이 patch size는 늘리되, patch overlap을 축소하고 token 개수를 늘리는 실험을 지시했어야 했는데, 내가 잘못 지시했어. 다시 실험을 해야 할 것 같아.
- 사전 등록 초안: `AC/prereg_draft_qa18.md`(4 · 5 · 7절은 아직 비어 있음; 4절은 `AC/predictions_qa18_1545.md` 그대로 붙임, 5절은 아래 점검 결과, 7절은 driver 명령). 사전 예상은 15:45에 고정했고 바꾸지 않습니다.
- 직전 감사 AA(contribution 정리)의 qa18 관련 의견: `/home/yschoi/codex_audit_qa16_20261215/AA/out_contrib_AA.md` 1383–1552행(§5).
- 직전 같은 종류 등록과 감사: log 2026-12-16 01:17 항목(qa17 사전 등록, Codex W 반영), 03:45 항목(qa17 결과, Codex X).

## AC/files 목록
- `train_changed.diff` — 학습 code 변경(`classification/forecast_wrap.py`, `classification/train_forecast.py`, `forecasting/scripts/run_ett_dual.sh`, `run_ett_mixer.sh`), 9565bfd18 대비.
- 새 file: `check_qa18_build.py`, `summarize_qa18.py`, `test_summarize_qa18.py`, `qa18_config_manifest.json`, `qa18_driver.sh`, `check_qa18_cmd.sh`.
- 점검 출력: `build_check2.txt`(57 PASS), `test_judge.txt`(205 PASS), `cmd_check3.txt`, `precheck.txt`, `smoke_table.txt`(1 epoch smoke 51행의 크기 · energy · 발화율 · 시간), smoke `raw_*.txt`(RESULT 행), `smoke_pool.log`, `smoke_mem.txt`.

## 감사해 주실 것 (각 지적에 P1 = 학습 전에 반드시 고칠 것 / P2 = 고치는 것이 좋음 / P3 = 기록만, 그리고 file:행 근거)
1. **질문과 설계의 일치:** 사용자 1 · 3번을 이 설계가 정확히 시험하는가? "overlap 축소"와 예시(S8, S1)의 충돌 처리(예시를 따르고 알림, 입력을 늘리는 해석은 사용자 결정)가 적절한가? stride 16 / 8 / 4 / 2 / 1 선택, P8 / S4 기준, ETTh2 · ETTm2 4칸, 3 seed가 적절한가?
2. **step loss 구현의 정확성:** `forward_steps`가 `forward()`의 step 평균과 같은 계산 경로인가(정규화, channel 처리, head, dropout mask 공유, 되돌림)? `train_epoch`의 step loss와 'task'가 맞는가? SpikF 공식 code(`exp/exp_ETT.py`)의 방식과 다른 점이 있는가? 기본 경로(`--step_loss 0`, SYNC 없음)가 바이트 수준으로 그대로인가?
3. **점검의 공허함:** build 점검 · 명령줄 점검 · 판정기 시험 중 실제로는 아무것도 증명하지 못하는 항목이 있는가(qa17에서 BN running 통계 때문에 eval 비교가 공허했던 것과 같은 종류)? 이번에 BN 보정 비교를 더했습니다 — 충분한가?
4. **판정 규칙 · label:** 3절 규칙이 판정기(`summarize_qa18.py`)와 글자 그대로 같은가? 채택 후보 이름 짓기(validation loss 비), 효율 기준, 보류(4 모서리), recipe 실패(MEAN0), 멈춤 조건에 빈틈이 있는가? energy가 token 수에 비례해 S2 · S1이 bar를 구조적으로 넘기 어려운 점을 label이 오해 없이 다루는가?
5. **판정기 시험의 독립성:** `test_summarize_qa18.py`의 표 · 심은 답이 판정기 내부 값을 그대로 가져와 같음을 확인하는 순환 시험이 아닌가?
6. **driver · 대기열 · gate:** 144 + 3 줄, 중복 없음, 폴더 · stdout 충돌 없음, gate 3개가 새 경로(`--token_step`, step loss 기본값)를 충분히 덮는가? GPU 16 slot(4 / GPU) 운용이 smoke memory(최대 15,456 MiB / GPU)로 정당한가?
7. **사전 예상 · 채점:** 예상 표의 채점 규칙이 하나로 정해지는가? 이미 본 smoke 값이 예상에 준 영향의 기록이 충분한가?
8. **한계와 후속:** AA §5.2가 권한 memoryless(M) · 동일 τ(H) · 물리 시간 맞춘 τ 대조를 이번 batch에 넣지 않고 조건부 후속으로 둔 결정이 타당한가? 그렇다면 결과 해석 문장에서 금지할 것은? flat head 용량, raw-time 기억 범위, 겹침, padding 등 교란의 기록이 충분한가?
9. **그 밖:** 숫자 오류(token 수, 겹침, 반감기, parameter, energy), 등록 문장의 과장, AGENTS.md 규칙(로그 · artifact 위치) 위반.

## 출력 형식
- 맨 앞: 종합 판정 하나("승인" / "고친 뒤 승인" / "반려")와 P1 · P2 · P3 개수.
- 지적마다: 번호, 등급, 근거(file:행 또는 계산), 고칠 방법.
- 확인했으나 문제가 없던 항목도 짧게 목록으로.
- 확인하지 못한 것은 "확인 못 함"으로 명시.
- 한국어, 영어 논문 용어는 그대로.
