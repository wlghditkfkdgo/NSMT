너는 NSMT 프로젝트의 감사 에이전트다. 파일을 수정하지 말고(read-only), NSMT/docs/ASSESMENT.md에 append 금지, docs/PROJECT_LOG.md · docs/DOCS_REVIEW_MEMORY.md도 쓰지 마라. 결과는 이 답변으로만 낸다.

# 감사 대상: qa36 / E38 감사 CD 수정분의 확인 감사 (CE)

- 앞 감사:
  - CC: /home/yschoi/codex_audit_qa16_20261215/CC/output.md ("중단 필요 (ETT 한정)", P1 CC-01–05, P2 CC-06–11, P3 CC-12–14)
  - CD: /home/yschoi/codex_audit_qa16_20261215/CD/output.md ("수정 후 승인", P1 CD-01–03, P2 CD-04–10, P3 CD-11–13). 이번 감사의 기준이다.
    CD는 21:41:30 KST snapshot(NSMT/nsmt_flif_v1/classification/results/assessment/20261227T124040Z-e7895001/dev/)을 봤다. 그 뒤 수정분이 이번 범위다.
- 등록 commit 29956f7e8 (tag exp/nsmt-flif-neo-20261227-qa36-prereg), 등록 문서 docs/MODI_PROJECT_LOG.md "## 2026-12-27 20:35 KST — qa36 / E38 사전 등록".
- 정정 commit bc4aa3939 (SNAPSHOT tag exp/nsmt-flif-neo-20261227-qa36-prereg2), 정정 문서 같은 파일의 "## 2026-12-27 23:09 KST — qa36 / E38 정정 등록".
- 읽을 checkout(정정 commit, detached, 깨끗함): /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run2
  - `git -C /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run2 diff 29956f7e8 bc4aa3939 -- NSMT/nsmt_flif_v1` (등록 대비 전체)
  - CD snapshot 대비: snapshot 폴더의 파일과 이 checkout의 같은 파일을 diff
  - 새 파일: NSMT/nsmt_flif_v1/classification/scripts/{qa36_reeval.py, test_qa36_checks.py}
- 현재 상태(건드리지 마라):
  - MIT-BIH 69 job: 등록 code(29956f7e8, v1 driver, `--only` MIT-BIH)로 학습 중. state /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run/NSMT/scripts/queues/qa36/, tmux flif_qa36m.
  - ETT 24 job: 이 정정 commit의 checkout에서 2026-12-27 23:15:51 KST에 처음부터 다시 학습 시작. state wt-nsmt-qa36run2/NSMT/scripts/queues/qa36e/, tmux flif_qa36e, run 폴더 NSMT/nsmt_flif_v1/forecasting/log/flif-v1-ett-qa36w/.
  - MIT-BIH 공식 재평가(qa36_reeval.py)와 판정(summarize_qa36.py v2)은 아직 돌리지 않았다.
  - run2 시작 전 점검 출력: wt-nsmt-qa36run2/NSMT/scripts/queues/qa36e/{manifest_gen.txt, check_build.txt, check_cmd.txt, test_summarize.txt, test_checks.txt}, manifest.json(등록본과 byte 동일), only_ett.txt, launch_ett.sh, driver.out, events.log. jobs/ 아래 학습 stdout · 기록의 지표 값은 열지 마라.
  - 재평가 smoke(복사한 smoke run, 결과는 정정 문서 §6): c16s8 F · fb는 통과. 나머지 7개(c16s8 nou · inj, c24s12 S · M · D, c24s8 F, c8s8 M) 확장 smoke는 /dev/shm에서 진행 중이라 너는 읽을 수 없다. 정정 문서의 서술과 code로 판단해라.

# 지켜야 할 것

- 읽기만 한다. 학습 · 평가 · GPU code를 돌리지 마라. `test_summarize_qa36.py`는 `python -I -B`로 돌려도 된다. `test_qa36_checks.py`는 임시 폴더를 만들고 bash · flock 자식 process를 띄우며 forecasting data_loader를 import한다(실제 data는 읽지 않음). sandbox에서 실패하면 code 읽기로 대신하고 그렇게 적어라.
- 시험 구간 미열람: ETT CSV 파일(…/forecasting/dataset/ETT-small/*.csv)을 열거나 출력하지 말고, MIT-BIH test 파일(*test*.csv)도 열지 마라. stat(크기 · 경로)은 된다.
- 학습 중인 run의 validation 지표 값(best_log_0.csv의 값, stdout의 epoch 줄, eval.json의 지표)을 열거나 인용하지 마라. 구조 · 존재 · 시각 확인만 된다.
- 폐기 자료(이전 Codex 재검색 · 패치 · 과거순서 실험의 code · 결과 · checkpoint · 감사 사본, ETT a1 4개 run)는 근거로 쓰지 마라.

# 확인할 것

1. CD 항목별 표: "CD 번호 | 요지 | 수정 위치(file:line) | 해결 / 부분 / 미해결 | 남은 문제".
2. CD-01: val_only에서 등록 쌍(Dataset_ETT_hour ↔ ETTh1.csv, Dataset_ETT_minute ↔ ETTm1.csv, train / val, 등록 data folder) 밖으로 file을 여는 경로가 남았는가(학습 train_forecast.py, 평가 eval_qa36.py, data_factory, 다른 dataset class, import 순서). 거부가 file을 열기 전에 일어나는가. driver의 등록 manifest sha256 확인.
3. CD-02: gate_guard · stop · decide · 최대 시도의 상태 전이. 재시작 창(기록 뒤 / STOP 전, DONE 뒤 / STOP 전, check.json 없음)마다 STOP이 복원되는가. smoke와 `--only`에서의 동작.
4. CD-03: eval `--reeval 1`(exit 3 / 4, 'differs'), qa36_reeval.py(precheck, PRECHECK_FAILED, final_problem, compare.json, latest_ok, 재시도), qa36_driver.V2_ONLY가 29956f7e8의 eval_qa36.py 출력 대비 v2 추가 항목을 빠짐없이 · 넘치지 않게 담는가(`git diff 29956f7e8 bc4aa3939 -- NSMT/nsmt_flif_v1/classification/eval_qa36.py`로 대조), v1_v2_problem, 판정기의 'identical'만 허용 · 첫 eval.rc 0 확인. 등록 MIT-BIH 69 job의 공식 재평가가 구조적 이유(필드 목록 오류 등)로 전부 '불일치 확정'이 될 위험이 있는가.
5. CD-04: crosscheck_eval · events_problems · cfg_problem · reg_perms · metric_problem 확장. 정상 평가를 잘못 거부할 위험(부동소수 비교, 1e-3 · 1e-6 · 1e-12 허용치, ctl_mass total_abs의 draw 간 동일성, 사건 0건 처리, flip은 MIT-BIH만)과 여전히 통과하는 잘못된 평가.
6. CD-05 / CD-06 / CD-09: byte 비교와 sha256 기록, mean_8_positive 보류, REG_OVERLAP, 단조 판정의 정확성(구간 판정으로 맞는가), 8/8 부호, 사건 run별 행.
7. CD-07: run.lock(fd 9, `flock -w 60`, exit 98), lock_held, live()와 done 판정, rename으로 쓰는 rc, exit code. 학습 process와 DataLoader worker가 fd 9를 물려받는가, 잠금 때문에 끝난 attempt가 영원히 '살아 있음'이 되는 경우가 있는가.
8. CD-08 / CD-11 / CD-12 / CD-13: b6 가중 CE · nou, ETT 기록 대조(best_epoch.txt, stdout 줄 전부, lr, 상한 · patience 상수), check_model의 neo_dh · NeoLayer 점검, k6, clean_problem(추적 안 된 .py), 새 파일이 commit에 들어 있는가.
9. 정정 항목이 CD §9의 사전 등록 정정 조건(출처, 변경 전 노출 범위, 지표 · seed · model · 종료 규칙 · 대조 seed 불변, v1 ⊆ v2 동일 조건, 완결성 점검, 시도별 폴더와 원래 평가 보존, 불일치 job 보고 · 보류)을 채우는가. 예상 채점 단위 58개 정의가 등록 문장(E1–E12)과 맞는가. 추가 한계(CD-10)가 빠짐없이 들어갔는가. 정정 문서의 사실 서술(시각, 개수, 경로)이 code · 기록과 맞는가.
10. 수정으로 새로 생긴 문제(회귀): 특히 (a) ETT가 다시 시험 구간을 읽을 수 있는 경로, (b) 정상 job을 FAILED / 보류로 만드는 오탐, (c) 재시작 · 동시 실행에서 중복 launch.

# 출력

- 판정: "승인 / 수정 후 승인 / 중단 필요" 중 하나와 이유. ETT 학습 계속 여부, MIT-BIH 재평가 착수 가능 여부를 따로 적어라.
- P1 / P2 / P3 목록(각각 file:line 근거, 실패 시나리오, 고칠 방법, 학습 영향).
- 확인한 것과 확인하지 못한 것을 구분해라.
