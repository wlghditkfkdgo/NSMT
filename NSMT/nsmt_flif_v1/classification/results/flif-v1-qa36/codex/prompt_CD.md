너는 NSMT 프로젝트의 감사 에이전트다. 파일을 수정하지 말고(read-only), NSMT/docs/ASSESMENT.md에 append 금지, docs/PROJECT_LOG.md · docs/DOCS_REVIEW_MEMORY.md도 쓰지 마라. 결과는 이 답변으로만 낸다.

# 감사 대상: qa36 / E38 감사 CC 수정분 (수정 감사 CD)

- 앞 감사: /home/yschoi/codex_audit_qa16_20261215/CC/output.md (판정 "중단 필요 (ETT 한정)", P1 CC-01–05, P2 CC-06–11, P3 CC-12–14). 이번 감사의 기준이다.
- 등록 commit: 29956f7e8 (tag exp/nsmt-flif-neo-20261227-qa36-prereg). 등록 문서: docs/MODI_PROJECT_LOG.md 의 "## 2026-12-27 20:35 KST — qa36 / E38 사전 등록".
- 수정분(아직 commit 전, 작업 checkout, 읽기만): /dev/shm/claude_scratch_29521dc8/wt-qa36 (HEAD 29956f7e8 + 작업 트리 변경)
  - `git -C /dev/shm/claude_scratch_29521dc8/wt-qa36 diff 29956f7e8` 와 새 파일 3개:
    NSMT/nsmt_flif_v1/classification/scripts/{qa36_reeval.py, test_qa36_checks.py} (recompute_qa36.py는 결과 단계용 초안이라 이번 대상 아님)
  - 고친 파일: forecasting/data_provider/data_loader.py, classification/{train_forecast.py, retrieval.py, eval_qa36.py, check_qa36_build.py},
    classification/scripts/{qa36_driver.py, summarize_qa36.py, test_summarize_qa36.py, check_qa36_cmd.py}
- 현재 상태:
  - ETT는 CC-01 때문에 20:55 KST에 멈췄다(시작했던 ETT a1 4개 run은 남겨 두고 쓰지 않는다: NSMT/nsmt_flif_v1/forecasting/log/flif-v1-ett-qa36v/ 아래, 등록 실행 checkout /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run).
  - MIT-BIH 69개 job은 등록 code(29956f7e8, v1 driver, `--only` MIT-BIH)로 계속 학습 중이다(tmux flif_qa36m, state wt-nsmt-qa36run/NSMT/scripts/queues/qa36/). MIT-BIH 학습 code는 바뀌지 않았다.
  - 계획: 이 수정분을 commit·tag한 뒤 (1) MIT-BIH는 학습이 끝나면 v2 eval로 재평가(qa36_reeval.py; 첫 평가 값이 재평가에 모두 같은 값으로 들어 있어야 사용), (2) ETT 24개 job은 새 checkout(수정 commit)에서 새 suite 폴더 flif-v1-ett-qa36w, 새 state qa36e로 처음부터 다시 학습, (3) 판정은 summarize_qa36.py v2.
- 내가 돌린 점검(작업 checkout): check_qa36_build.py v2 ALL PASS(MIT-BIH / ETTh1 / ETTm1; b1–b10, c1, v1, d1, d2, e1), check_qa36_cmd.py ALL PASS(k1–k6), test_summarize_qa36.py 57 PASS, test_qa36_checks.py 62 PASS. ETT 1-epoch smoke와 MIT-BIH 재평가 smoke는 진행 중이다(scratch: /dev/shm/claude_scratch_29521dc8/qa36/{smoke3, reeval_smoke}).

# 지켜야 할 것

- 읽기만 한다. 학습 · 평가 · GPU code를 돌리지 마라. 순수 python 단위 시험(test_summarize_qa36.py, test_qa36_checks.py)은 `python -I -B`로 돌려도 된다(쓰기 없음).
- 시험 구간 미열람 원칙: ETT CSV 파일(…/forecasting/dataset/ETT-small/*.csv)을 열거나 출력하지 말고, MIT-BIH test 파일(*test*.csv)도 열지 마라. 파일 크기 · 경로 확인(stat)은 된다.
- 폐기된 자료(이전 Codex 재검색 · 패치 · 과거순서 실험의 code · 결과 · checkpoint · 감사 사본)는 근거로 쓰지 마라.

# 확인할 것

1. CC 항목별로 "CC 번호 | 지적 요지 | 수정 위치(file:line) | 해결 / 부분 / 미해결 | 남은 문제" 표.
2. CC-01 (가장 중요): 수정 후 학습(train_forecast.py --val_only 1), 평가(eval_qa36.py), 판정(summarize_qa36.py), driver의 어느 경로에서도 ETT 시험 기간 행(ETTh1 11,520행 이후, ETTm1 46,080행 이후)을 읽거나 parse · 표준화하지 않는가. read_head가 정말 마지막 필요한 줄의 newline 뒤 byte를 읽지 않는가(unbuffered read 크기 논리, `seen == need` 조건). VAL_ONLY가 dataset 생성 전에 켜지는가(import 순서, data_factory의 다른 dataset class 경로). 행 · scaler · 창이 전체 파일 경로와 같다는 d1 시험이 그것을 보장하는가. /proc/self/io rchar 기록이 증거로 충분한가, 빠진 경우는.
3. CC-02 / CC-04: summarize_qa36.py v2의 분수 정확 계산, 두 모서리 반올림 판정(verdict_iv; 단조성 가정이 맞는가), stride-8 label의 3값 논리(labels_s8: 보수적인가, 'withheld'가 과하거나 모자란 경우), 겹침 33개 일치 전제 아래 withhold_all. 판정 규칙이 등록 §6과 같은가(규칙 자체를 바꾸지 않았는가).
4. CC-03 / CC-05 / CC-06: qa36_driver.py v2의 replay_stop · check_attempt(ETT 전체 정밀도 이력 재생, 50 epoch 상한, stdout · CSV · end 기록 대조), crosscheck_eval, 재개 창(launch 전후, check 뒤, wrapper만 죽은 경우), 'ALL DONE' / 'FINISHED WITH FAILURES'.
5. CC-07 / CC-08 / CC-09 / CC-14: 같은 가중치 비용비, 사건 보조 지표(score가 바뀐 사건 수, 복원 질량, 전류 상대 변화, 대조 적용률, 보조 표시)가 판정 규칙을 바꾸지 않고 '보조'로만 쓰이는가, run별 짝차이, provenance.
6. CC-12 / CC-13: check_qa36_build.py v2(b2 중간값 비교, b6 실제 손실, b10 F 원래 forward로의 독립 대조, beq bit 비교, deep copy)와 retrieval.check_model 거절 조건, check_qa36_cmd k6.
7. 재평가 설계: MIT-BIH는 등록 code로 학습 · 첫 평가(v1)하고, 수정 commit의 v2 eval로 다시 평가해 판정에 쓴다. 판정기는 v1 값이 v2에 모두 같은 값으로 들어 있어야(subset_diff) 그 job을 쓴다. 이것이 등록 protocol과 어긋나는 점이 있는가, 사전 등록 정정으로 기록하면 충분한가.
8. ETT 재학습 계획: 새 suite 폴더 · 새 state · 새 checkout, 같은 manifest(sha256 972b0ed9…)와 같은 학습 명령. 폐기 a1 run과 섞일 경로가 있는가. 겹침 6개 ETT F job이 QA21 저장 run과 같아야 한다는 등록 조건이 수정 code(VAL_ONLY 읽기)에서도 성립할 수 있는가(학습 RNG 흐름, 창 순서).
9. 수정이 새로 만든 결함이나 등록 내용과의 불일치.

# 출력 형식

- 첫 줄: 종합 판정(승인 / 수정 후 승인 / 중단 필요). ETT 재시작 가능 여부를 따로 한 줄로.
- P1 / P2 / P3 목록. 각 항목: 번호(CD-01 …), 근거 file:line, 무엇이 문제인지(가능하면 반례), 고칠 방법.
- 위 1번 표.
