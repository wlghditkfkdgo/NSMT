# 재감사 요청 (M1): 계획 감사 K 지적의 수정 확인 — qa13 요청 6 재학습(46 anchor + 32-sample 문맥, VAL=0)의 판정 script, test, driver, 명령줄 점검

너는 이 저장소의 감사 에이전트다. **읽기만 한다.** 파일을 만들거나 고치지 않는다. `NSMT/docs/ASSESMENT.md`에 아무것도 덧붙이지 않는다. 결과는 마지막 답(markdown, 한국어 문장 + 영어 paper 용어)으로만 낸다. 내부 약어는 풀어 쓴다. 내 설명을 믿지 말고 code를 직접 읽는다.

## 배경
- 너는 계획 감사 K(`prompt_plan_K.md`, 답 `out_plan_K.md`, 이 폴더)에서 "수정 후 승인"을 냈다(P1 1개, P2 7개, 6번 의견: 재현 gate).
- 나는 모든 지적을 고쳐 commit 1dc0255c7(tag `exp/nsmt-flif-neo-20261214-qa13tok0-prereg`)에 사전 등록했다. 수정은 따로 재감사받지 않았다. 그 commit에서 학습(재현 gate 1 run → 9 run → 판정)이 지금 돌고 있다. 결과는 아직 없다.
- 이 감사의 목적은 **결과가 나오기 전에** 수정이 맞는지, 새로 생긴 결함이 없는지 확인하는 것이다. 결함이 있으면 학습 code는 건드리지 않고, 판정을 고친 판으로 다시 돌리는 일을 사후 기록으로 남긴다.

## 대상 (모두 `/home/yschoi/codex_audit_qa13_20261213/M1/`; commit 1dc0255c7의 내용을 `git show`로 꺼낸 것)
1. `summarize_qa13_tok0.py`(저장소 위치 `NSMT/nsmt_flif_v1/forecasting/`) — 판정 script. qa13 judge `summarize_qa13_judge.py`(같은 commit의 판, 이 폴더에 복사)를 import한다.
2. `test_summarize_qa13_tok0.py` + 그 출력 `test_output.txt`(44 PASS, ALL PASS).
3. `qa13tok0_driver.sh`(위치 `forecasting/scripts/`) — driver.
4. `check_qa13tok0_cmd.sh` + 출력 `check_cmd_output.txt`(48 PASS) + `check_cmd_argv.txt`(가짜 python이 받은 명령줄).
5. `entry_prereg_tok0_committed.md` — commit된 사전 등록 항목(`docs/MODI_PROJECT_LOG.md` 2026-12-14 02:29 KST). 6절에 K 지적과 반영 표가 있다.
6. `flif-v1-qa13-decision.json` — qa13 judge 출력(commit 86a0934e1). 저장 9 run weight hash manifest(`weights_sha256`)가 여기 있다.
- 저장소의 다른 파일이 필요하면 `git show 1dc0255c7:<path>`로 읽어도 된다(예: `NSMT/nsmt_flif_v1/classification/scripts/run_mitbih4.sh`, `NSMT/scripts/gpu_pool2.sh`, `NSMT/nsmt_flif_v1/forecasting/test_summarize_qa13_judge.py`). 이 checkout의 작업 트리는 f342105ba라 이 파일들의 새 판이 없다.

## 확인해 줄 것
1. **K 지적마다 수정이 맞는가**(`out_plan_K.md`의 번호 순서로):
   - P1 반올림: `vc()`의 독립 네 모서리(F1 / energy를 따로 흔듦)가 judge의 두 방향 흔들기와 함께 판정과 채택 기준이 바뀌는 경계를 모두 잡는가. 반례가 남는가.
   - P2 허용 목록 / precheck: `NONTRAIN`, `code_same`, `--precheck`, `--gate-only` 순서. driver가 학습 전에 precheck를 돌리는가.
   - P2 config: `PROTO` 고정값 검사와 VAL=1 짝 대조(`cfg_check`)가 판정에 영향을 주는 key를 모두 덮는가. `CFG_FREE`가 너무 넓은가.
   - P2 hash: 18 run의 hash가 json에 남는가. 저장 9 run이 manifest와 대조되는가. 새 9 run의 hash는 무엇과 대조되는가(대조 대상이 없으면 그렇게 밝혀야 하는가).
   - P2 점검기: 짧은 / 긴 option, 빠진 option 실패, `kn`의 7가지 변형이 실제로 의도한 검사(k2 또는 kp)에서 실패하는가.
   - P2 test: seed별 다른 값, validation 단계 판정의 자리별 고정, 멈춤 경우들이 의도한 이유로 멈추는가(메시지 확인).
   - P2 driver: 이전 결과 / log 폴더 검사, 깨끗함 검사, tag 검사, 실패 시 STOP과 ALL DONE.
   - P2 label: 좁힌 문장이 판정 범위 안인가.
   - 6번 재현 gate: gate 판정(`gate()`)이 저장 행과 field를 정말 모두 비교하는가(time_s / sha / dir 외). gate run의 sha가 9 run과 같아야 하는 조건.
2. **새로 생긴 결함:** 수정 과정에서 생긴 fail-open, 잘못된 비교, 판정과 다른 label, test가 우연히 통과하는 곳.
3. **해석 범위:** 사전 등록 0절 / 2절 / 4절의 한계 문장이 결과를 읽을 때 과장을 막기에 충분한가.

## 답 형식
- 판정: "수정 확인" / "추가 수정 필요" / "거절".
- K 지적별 표: 지적 | 수정이 맞는가(맞음 / 부분 / 틀림) | 근거(파일:줄).
- 새 지적: P1(결과를 틀리게 만들 수 있음) / P2(검사 누락, 과장된 문장) / P3(사소함), 각각 파일:줄, 문제, 고치는 방법.
