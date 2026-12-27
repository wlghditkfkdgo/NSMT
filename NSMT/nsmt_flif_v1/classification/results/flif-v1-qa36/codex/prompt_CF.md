너는 NSMT 프로젝트의 감사 에이전트다. 파일을 수정하지 말고(read-only), NSMT/docs/ASSESMENT.md에 append 금지, docs/PROJECT_LOG.md · docs/DOCS_REVIEW_MEMORY.md도 쓰지 마라. 결과는 이 답변으로만 낸다.

# 감사 대상: qa36 / E38 감사 CE 수정분의 확인 감사 (CF)

- 앞 감사:
  - CD: /home/yschoi/codex_audit_qa16_20261215/CD/output.md ("수정 후 승인").
  - CE: /home/yschoi/codex_audit_qa16_20261215/CE/output.md ("수정 후 승인", P1 CE-01, P2 CE-02–07, P3 CE-08–12). 이번 감사의 기준이다. CE는 정정 1 commit bc4aa3939를 봤다.
- 등록: commit 29956f7e8 (tag exp/nsmt-flif-neo-20261227-qa36-prereg), docs/MODI_PROJECT_LOG.md "## 2026-12-27 20:35 KST — qa36 / E38 사전 등록".
- 정정 1: commit bc4aa3939 (SNAPSHOT tag exp/nsmt-flif-neo-20261227-qa36-prereg2), 같은 파일 "## 2026-12-27 23:09 KST — qa36 / E38 정정 등록".
- 정정 2 (이번 범위): commit 1022a9a8155afd2637bae9f509831fd7fc7d90e6 (부모 bc4aa3939, SNAPSHOT tag exp/nsmt-flif-neo-20261228-qa36-prereg3, push됨), 같은 파일 "## 2026-12-28 00:00 KST — qa36 / E38 정정 2 등록".
- 읽을 checkout (정정 2 commit, detached, 깨끗함): /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run3
  - `git -C /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run3 diff bc4aa3939 1022a9a81 -- NSMT/nsmt_flif_v1 docs/MODI_PROJECT_LOG.md`
  - 바뀐 파일: classification/scripts/{qa36_reeval.py, qa36_driver.py, summarize_qa36.py, check_qa36_cmd.py, test_qa36_checks.py, test_summarize_qa36.py}, classification/check_qa36_build.py, forecasting/data_provider/data_loader.py (모두 NSMT/nsmt_flif_v1/ 아래). 새로 추적한 파일: classification/scripts/recompute_qa36.py (내 독립 재계산; 판정기 · driver를 import하지 않게 썼다).
  - 바꾸지 않았다고 적은 파일: eval_qa36.py (sha256 8e7005a9…), retrieval.py, train_forecast.py, train.py, data_factory.py, qa36_jobs.py, runner, 등록 manifest (sha256 972b0ed9…). 사실인지 확인해라.
- 현재 상태(건드리지 마라):
  - MIT-BIH 69 job: 등록 code(29956f7e8, v1 driver)로 학습 중. state /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run/NSMT/scripts/queues/qa36/, tmux flif_qa36m. 2026-12-28 00:00 기준 DONE 43, FAILED 0.
  - ETT 24 job: 정정 1 commit(bc4aa3939, v2b driver)의 checkout /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run2 에서 학습 중. state NSMT/scripts/queues/qa36e/, tmux flif_qa36e. 같은 시각 DONE 2, FAILED 0. 이 driver는 다시 시작하지 않는다(정정 2의 driver 수정은 판정기의 원자료 점검과 앞으로 시작하는 process에만 쓰인다).
  - MIT-BIH 공식 재평가와 판정은 아직 돌리지 않았다. 계획(정정 2 문서 §7): MIT-BIH 69 job 학습이 끝나고 이 감사 결론이 나온 뒤, run3에서
    `cd /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run3/NSMT && python -I -B nsmt_flif_v1/classification/scripts/qa36_reeval.py --manifest /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run3/NSMT/scripts/queues/qa36v3/manifest.json --state /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run/NSMT/scripts/queues/qa36 --out /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run3/NSMT/scripts/queues/qa36r --slots 0:2,1:2,2:2,3:2`
    그 뒤 sources.json(정정 2 문서 §2 · §7의 꼴) → summarize_qa36.py v3 판정 → 내 독립 재계산 → Codex 결과 감사.
  - run3 사전 점검 출력: wt-nsmt-qa36run3/NSMT/scripts/queues/qa36v3/{checks_run3.sh, checks.out, manifest.json(qa36_jobs.py로 다시 만듦), manifest_gen.txt, check_cmd.txt, test_checks.txt, test_summarize.txt, recompute_selftest.txt, check_build.txt}.
  - 정정 2 문서 §4의 smoke 출력(/dev/shm/claude_scratch_29521dc8/qa36/ 아래 reeval2 / reeval3 / reeval4, build_c3b.out)은 sandbox에서 읽히지 않을 수 있다. 읽히지 않으면 문서의 서술과 code로 판단하고 그렇게 적어라. 이 폴더의 평가 값은 1 epoch smoke run의 것이다(등록 결과 아님).

# 지켜야 할 것

- 읽기만 한다. 학습 · 평가 · GPU code를 돌리지 마라.
- `python -I -B`로 돌려도 되는 것: `test_summarize_qa36.py`, `recompute_qa36.py --selftest`. `test_qa36_checks.py`는 임시 폴더를 만들고 bash · flock 자식 process를 띄우며 forecasting data_loader를 import한다(실제 data는 읽지 않음). `check_qa36_cmd.py`는 가짜 python으로 runner를 돌리며 임시 파일을 쓴다. sandbox에서 실패하면 code 읽기로 대신하고 그렇게 적어라.
- 시험 구간 미열람: ETT CSV 파일(…/forecasting/dataset/ETT-small/*.csv)을 열거나 출력하지 말고, MIT-BIH test 파일(*test*.csv)도 열지 마라. stat(크기 · 경로 · link 여부)은 된다.
- 등록 job의 validation 지표 값을 열거나 인용하지 마라: run1 / run2 state와 run 폴더의 best_log_0.csv 값, stdout의 epoch 줄, eval.json의 지표 · 에너지 · firing rate 값, check.json의 why / flags 값, FAILED 이유 문자열, final+result.csv, full_precision.json. 구조 · 존재 · 개수 · 시각 확인만 된다.
- 폐기 자료(이전 Codex 재검색 · 패치 · 과거순서 실험의 code · 결과 · checkpoint · 감사 사본, run1 state의 ETT a1 4개 run `qa36/jobs/ett-*/a1`)는 근거로 쓰지 마라.

# 확인할 것

1. CE 항목별 표: "CE 번호 | 요지 | 수정 위치(file:line) | 해결 / 부분 / 미해결 | 남은 문제". CE-07 제목의 "K"가 무엇을 뜻하는지와 그것이 다뤄졌는지도 적어라(ETT 실효 stride는 model.py의 patch // 2와 token_step 0에서 정해진다고 보았다).
2. CE-01 (qa36_reeval.py v3): bash wrapper(`exec 9>>run.lock; flock -n 9 …; (cd cwd && exec cmd) > eval.stdout 2>&1; echo $? > eval.rc.tmp; mv -f eval.rc.tmp eval.rc`), start_new_session, 재시작 때 이어받기(alive = process 또는 lock), dead.json 규칙(inspect_dead), 최종 실패 · PRECHECK_FAILED의 우선(final_problem, latest_ok), 매 시도 전 precheck. 창마다 따져라: 관리자만 죽음 / 평가 종료 뒤 mv 전 wrapper 죽음 / exit 3 · exit 4 뒤 rc 없이 죽음 / 평가 도중 group SIGKILL / 관리자 둘이 동시에 뜸. 최종이어야 할 실패가 interrupted가 되어 r2 성공으로 바뀌는 경로, 또는 정상 job이 최종 실패로 굳는 경로가 남았는가.
3. CE-06 ETT 재인증 규칙(summarize_qa36.py v3, 정정 2 문서 §2 (a)–(d)): bc4aa3939 driver의 에너지 점검 문구가 만들어지는 모든 조건이 "v3 점검 ∪ {firing rate ≤ 1}"에 들어 있어, (c) + (d)이면 v2b 실패 원인이 상한뿐이라는 추론이 맞는가. v2b check_attempt가 첫 실패에서 멈추므로 뒤쪽 점검이 가려진 경우를 (c)가 다 덮는가. 문구 일치(energy_only_failure), 마지막 attempt 조건, 재인증 job의 provenance. 이 규칙이 결과를 보기 전에 등록되었는가(문서 §1의 노출 서술).
4. CE-02: data_loader VAL_ONLY 거절이 file을 열기 전에 일어나는가(root 미설정, root realpath, link, 일반 파일 아님, 등록 폴더의 그 파일 아님). train_forecast.py · eval_qa36.py가 VAL_ONLY_ROOT를 realpath로 두는가. driver reads_problem(등록 경로 · split별 byte = rchar), check_qa36_build d1 / d2.
5. CE-03: 모든 job 복구, 모든 gate attempt의 epoch-0 점검, launch마다 STOP 재확인. 정정 2 문서 §5의 부작용 서술(폐기 a1 attempt에 check.json을 쓰는 경우)이 맞는가.
6. CE-04 / CE-05 (정상 평가 오탐 위험을 특히 봐라):
   - 사건 행 수 = hippo_T × 표본 × channel(ETT 7, MIT-BIH 1) × head(-nh: MIT-BIH 8, ETTh1 2, ETTm1 8) × token; A + B ≤ eligible ≤ 행 × token; 사건 ⇔ 사건 있는 행; draw 간 적용 수 동일; B 적용 수 = 사건 수(문서 §3의 증명이 eval_qa36.run_events와 맞는가); 사건 0 → 대조 질량 0; change 필드 집합.
   - 에너지: utils.get_energy_consumption과 같은 연산인지, 상대 허용 1e-12가 eval 쪽 계산 경로(float · numpy · torch)에서 정상 값을 거절할 수 있는지. neuron key 9개, D의 rho_neo 'None'.
   - JSON 형식: jint로 요구하는 값(개수, n_tokens, params, seed, n_samples, applied_n, total_n, rr_r, trained_depth 등)을 eval_qa36.py가 실제로 int로 쓰는가(float · numpy 형이면 정상 job이 FAILED가 된다). analyses 조합별(MIT-BIH / ETT, F / fb / nou / inj / S / M / D, r 0–5, dep 유무)로 확인해라.
   - 판정기와 재계산의 0 분모 처리.
7. CE-07: cfg_problem이 새로 요구하는 key(val_per_epoch, attn_scale_mult, hippo_T, num_heads, ETT token_step / token_pad / token_lpad, features)가 등록 학습 code(MIT-BIH 29956f7e8의 train.py, ETT bc4aa3939의 train_forecast.py)가 저장하는 config.pt에 항상 있는가(없으면 정상 job이 거절된다). k5a / k6.
8. CE-08 – CE-12: SIGTERM 143, clean_problem의 git 실패, precheck 강화, 판정기 manifest sha · eval sha, CE-10 provenance(저장 run 폴더 · 두 byte열 sha256), CE-11 정정 문장 3개.
9. summarize_qa36.py v3의 sources.json(과제별 출처: MIT-BIH eval_source = 재평가 checkout commit = 재평가 eval.json의 source, ETT eval_source = train_source = bc4aa3939, judge_source), 깨끗한 checkout 요구, recompute_qa36.py v3의 독립성(판정기 · driver import 없음)과 판정기 규칙과의 일치.
10. 회귀: (a) ETT가 시험 구간을 읽을 수 있는 경로(학습 · 평가 · build 점검 · 판정 · 재계산), (b) 정상 job을 FAILED / 보류로 만드는 오탐, (c) 재시작 · 동시 실행에서 중복 launch.
11. 정정 2 문서의 사실 서술(시각, 개수, 경로, sha, 점검 수 247 / 99 / 55, smoke 결과)이 code · 기록과 맞는가. 등록 §6의 규칙(판정 기준, 사건 기준, stride-8 label, 해석 규칙, 예상 E1–E12)이 바뀌지 않았는가.

# 출력

- 판정: "승인 / 수정 후 승인 / 중단 필요" 중 하나와 이유. 다음을 따로 적어라: (i) MIT-BIH · ETT 학습 계속 여부, (ii) 위 명령으로 MIT-BIH 공식 재평가를 시작해도 되는가, (iii) 판정기 v3를 결과 판정에 써도 되는가.
- P1 / P2 / P3 목록(각각 file:line 근거, 실패 시나리오, 고칠 방법, 학습 영향).
- 확인한 것(직접 돌린 시험 포함)과 확인하지 못한 것을 구분해라.
