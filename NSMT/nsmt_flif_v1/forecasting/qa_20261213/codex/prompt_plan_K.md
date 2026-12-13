# 계획 · 구현 감사 요청 (K): qa13 요청 6의 등록된 다음 단계 — 46 anchor model(lp) 재학습(VAL=0)의 판정 script, driver, 사전 등록 초안

너는 이 저장소의 감사 에이전트다. **읽기만 한다.** 파일을 만들거나 고치지 않는다. `NSMT/docs/ASSESMENT.md`에 아무것도 덧붙이지 않는다. 결과는 마지막 답(markdown, 한국어 문장 + 영어 paper 용어)으로만 낸다. 내부 약어는 풀어 쓴다. 내 설명을 믿지 말고 code를 직접 읽는다.

## 대상 (모두 `/home/yschoi/codex_audit_qa13_20261213/K/`; 아직 저장소에 없음)
1. **`summarize_qa13_tok0.py`** (실제 위치 `NSMT/nsmt_flif_v1/forecasting/`): 재학습 9 run의 판정 script. qa13 judge(`NSMT/nsmt_flif_v1/forecasting/summarize_qa13_judge.py`, 이 checkout HEAD f342105ba의 판과 개발 판이 byte 단위로 같음)를 import해서 그 `build`, `load_cls_new`, `load_cls_stored`, `audit`, `vc`, `inter_cls`, `flips`를 그대로 쓴다.
2. **`test_summarize_qa13_tok0.py`**: judge test(`forecasting/test_summarize_qa13_judge.py`, 이 checkout과 같음)의 `plant()` 위에 새 suite를 심고, 판정과 멈춤을 확인한다. ALL PASS.
3. **`qa13tok0_driver.sh`** (실제 위치 `forecasting/scripts/`): 9줄 queue, `scripts/gpu_pool2.sh`, RESULT / SKIP 계수, 판정 script 실행. 같은 꼴의 qa13 driver는 `forecasting/scripts/qa13_driver.sh`(이 checkout에 있음, 이미 끝까지 돌았음).
4. **`check_qa13tok0_cmd.sh`** + 그 출력 `check_cmd_argv.txt`: 가짜 python으로 runner(`NSMT/nsmt_flif_v1/classification/scripts/run_mitbih4.sh`, 이 checkout에 있음)가 만드는 명령줄을 비교한다. ALL PASS.
5. **`entry_prereg_tok0.md`**: 사전 등록 초안(판정 규칙, 사전 예상, 점검 결과). 상위 규칙은 `docs/MODI_PROJECT_LOG.md` 2026-12-13 16:04 KST 사전 등록 항목 4절 요청 6("해결 방안")이다. 발동 근거는 judge 출력 `flif-v1-qa13-summary.md` / `flif-v1-qa13-decision.json`(이 폴더에 복사; 저장소 commit 86a0934e1에 있음, 이 checkout에는 아직 없음)과 `docs/MODI_PROJECT_LOG.md`의 2026-12-14 02:03 KST 항목(이 checkout에는 아직 없음; 요약: "retrain at VAL=0 (later stage): lp")이다.

## 맥락
- qa13 학습 pool(commit 6ea4f79c1)과 학습 뒤 진단은 끝났다. 학습 code는 6ea4f79c1 뒤로 바뀌지 않았다(그 뒤 바뀐 code 파일은 평가 / 진단 9개: `classification/{causal_eval,fillpos_eval,qa13_diag,qa13eval_tables,qa13eval_validate,test_qa13_diag_rows,test_qa13eval_validate}.py`, `classification/scripts/{qa13diag_run,qa13eval_run}.sh`). 판정 script의 `code_same`이 이것을 git으로 확인한다.
- 재학습은 이 사전 등록 commit의 깨끗한 detached worktree에서 돈다. 저장 11 token 행(`classification/results/flif-v1-mitbih-{rd,ctl,nqu}/raw.txt`)과 그 run 폴더는 이미 있다. qa13 suite들의 raw.txt는 commit 86a0934e1에 있고, run 폴더(checkpoint, `config.pt`)는 local에 있다.
- 사용자 원래 요청(12-12의 6번): "MIT-BIH에서 patch 개수를 늘리면 성능이 떨어지는 이유에 대해 제안한 가설들의 원인을 가를 수 있는 실험을 수행하고 이 문제점을 해결할 수 있는 방안을 제시해줘. patch 개수 11개는 우리가 Neocortex의 역할을 주장하기에는 다소 주장을 약화시키는 약점이라고 생각해."

## 확인해 줄 것
1. **규칙 준수:** 이 단계가 16:04 항목의 "해결 방안" 규칙(부분 회복 중 val_f1 평균 최고 → 그 설정과 두 대조를 저장 protocol로 재학습)을 그대로 따르는가. 비교 대상(저장 11 token 행)이 같은 protocol인가(명령줄 점검 k2와 `check_cmd_argv.txt`의 Q / B 줄). 빠진 대조나 섞인 조건이 있는가.
2. **판정 script:** fail-closed가 빠진 곳. 예: judge가 lp를 고르지 않을 때, 새 suite의 행 수 / seed / sha / marker / `config.pt` / weight 검사, 저장 행 선택(`load_cls_stored`, `SEL['mit']` 초기화)이 qa13 judge의 build 상태와 섞이는 곳, `MIT_NEW`에 SPEC을 넣고 빼는 순서, `code_same`의 허용 목록(빠뜨리거나 너무 넓은 것), `tag_sha`와 runner의 sha 형식(`git rev-parse --short HEAD`)이 다를 수 있는가, 반올림 경계 처리, label 문장이 판정보다 넓은 말을 하는가.
3. **test:** 심은 값이 판정을 실제로 검사하는가(우연히 통과하는 assert). 빠진 멈춤 경우.
4. **driver:** 실패를 놓치는 경우(`gpu_pool2.sh`는 항상 rc 0을 낸다; SKIP 줄로 본다), tag 검사, 깨끗함 검사, queue 길이, 판정 실패 시 ALL DONE이 찍히는가, 결과 폴더가 이미 있을 때.
5. **사전 예상과 해석:** VAL=1 run의 test-file 점수를 보고 적은 예상이 맹검이 아님을 제대로 밝혔는가. 판정 T1–T4와 label이 사용자 질문("patch 수를 늘리면 떨어지는 문제의 해결", "Neocortex 역할을 더 많은 token에서")에 답하는 범위를 넘는 말을 할 여지가 있는가. 예: T1이 no clear difference일 때 "해결했다"고 쓸 수 있는가(energy 4.3배); T3가 larger일 때 "Neocortex가 token이 많을수록 필요하다"까지 쓸 수 있는가.
6. **재현 gate 생략:** 학습 code 같음(git) + 12-13의 qa13 재현 gate 통과로 충분한가, 아니면 seed 42 base 재현 run을 이 단계에도 넣어야 하는가.

## 답 형식
- 판정: "승인" / "수정 후 승인" / "거절".
- 지적: P1(결과를 틀리게 만들 수 있음) / P2(검사 누락, 과장된 문장) / P3(사소함), 각각 파일:줄, 무엇이 문제인지, 고치는 방법.
- 6번 질문에 대한 의견을 따로 적는다.
