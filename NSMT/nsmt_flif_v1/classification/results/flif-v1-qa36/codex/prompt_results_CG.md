너는 NSMT 프로젝트의 감사 에이전트다. 파일을 수정하지 말고(read-only), NSMT/docs/ASSESMENT.md에 append 금지, docs/PROJECT_LOG.md · docs/DOCS_REVIEW_MEMORY.md도 쓰지 마라. 결과는 이 답변으로만 낸다.

# 감사 대상: qa36 / E38 결과 감사 (CG) + 정정 3 code 확인

- 앞 감사: CF (/home/yschoi/codex_audit_qa16_20261215/CF/output.md, "수정 후 승인"). CF는 정정 2 commit 1022a9a81을 봤다. 그 지적은 정정 3 commit 5e58784d28c63507b45aee6cca1b459021b028a1에서 고쳤고, 실행 전 재감사는 하지 않기로 내가(사용자 아님) 정했다. 그래서 이번에 정정 3의 code와 결과를 함께 본다.
- 등록과 정정(모두 docs/MODI_PROJECT_LOG.md, branch exp/nsmt-flif-neo): 2026-12-27 20:35(등록), 23:09(정정 1), 2026-12-28 00:00(정정 2), 00:37(정정 3).
- 읽을 checkout(정정 3 commit, detached): /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run3
- 원자료:
  - MIT-BIH 학습 state /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run/NSMT/scripts/queues/qa36 , ETT 학습 state /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run2/NSMT/scripts/queues/qa36e , MIT-BIH 공식 재평가 /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run3/NSMT/scripts/queues/qa36r
  - 각 attempt의 run_dir.txt가 run 폴더를 가리킨다.
- 결과 파일: /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run3/NSMT/nsmt_flif_v1/classification/results/flif-v1-qa36 (decision.json, summary.txt = 판정기; recompute_qa36_out.txt = 내 독립 재계산; qa36_manifest.json = 등록 manifest), check_only 두 출력 /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run3/NSMT/scripts/queues/qa36v3/check_only_judge.txt · check_only_recompute.txt (실행 script run_judge.sh, 판정 출력 judge.out, 재계산 출력 recompute.out)
- 초안: 결과 항목 /home/yschoi/codex_audit_qa16_20261215/CG/in/entry_draft.md , baseline 표 /home/yschoi/codex_audit_qa16_20261215/CG/in/baseline_table_qa36.md

- 표와 생성기(모두 /home/yschoi/codex_audit_qa16_20261215/CG/in/): tables.md(T1–T8), explore.md(X1–X5, 탐색), scripts/(report_qa36.py, explore_qa36.py, baseline_qa36.py, entry_tables.py, copy_runs_qa36.py, copy_stored_hist.py)
- 저장 run의 검증 이력 사본: /home/yschoi/codex_audit_qa16_20261215/CG/in/stored/<job id>/(best_log_0.csv, ETT는 best_epoch.txt도), 출처와 sha는 stored/SOURCES.txt. 재현 점검 33개와 QA21 Spikformer(DE) 6개(QA21-D-*)다. 원본은 /dev/shm 아래라 sandbox에서 읽히지 않을 수 있다.
- 정정 3 diff: `git -C /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run3 diff 1022a9a81 5e58784d2`
- 결과 항목 초안의 `@@…@@`는 아직 채우지 않은 자리다(시각, 이 감사의 처리, 산출물 목록). 지적하지 않아도 된다.

# 지켜야 할 것

- 읽기만 한다. 학습 · 평가 · GPU code를 돌리지 마라. `python -I -B`로 값을 읽어 계산하는 것은 된다.
- 시험 구간 미열람은 그대로다. ETT CSV(…/forecasting/dataset/ETT-small/*.csv)와 MIT-BIH test 파일(*test*.csv)을 열지 마라. 저장 QA15 / QA21 run의 final+result.csv(시험 값)도 열지 마라. 저장 run은 log/best_log_0.csv와 log/best_epoch.txt(검증 이력)만 읽는다. qa36 run의 final+result.csv · full_precision.json은 검증 값이다(val_only 실행).
- 판정이 끝났으므로 qa36 등록 run의 검증 지표 · 에너지 · 발화율은 읽어도 된다.
- 폐기 자료(이전 Codex 재검색 · 패치 · 과거순서 실험의 code · 결과 · checkpoint · 감사 사본, Codex ETT T2, run1 state의 ETT a1 4개)는 근거로 쓰지 마라.

# 확인할 것

1. **정정 3 code:** CF 항목별로 해결 / 부분 / 미해결. 특히 recompute의 두 방향 비교(정상 MIT-BIH fb / nou가 빠지지 않는가), "최종 증거가 하나라도 있으면 실패" 규칙이 이번 실제 재평가 기록에 맞게 적용되었는가, `--check_only` 단계가 등록 순서대로 판정 전에 한 번씩 돌았고 값을 드러내지 않았는가. 정정 1–3이 판정 규칙(±0.5 %p와 2/3, ±1 %와 4/6, 채택 기준, 사건 규칙, stride 8 label, 해석 규칙, 예상)을 바꾸지 않았는가.
2. **원자료에서 다시 계산:** 네가 쓴 별도 계산으로(판정기 · 내 재계산을 import하지 말고) decision.json의 비교 값 · 판정 · 사건 · 의존도 · label · 채점을 원자료와 대조해라. 몇 개를 대조했고 몇 개가 다른지 적어라. 재현 점검 33개(MIT-BIH 27, ETT 6)가 저장 run의 검증 이력과 글자 그대로 같은가.
3. **실행 무결성:** 93 job의 상태, 제외 job과 이유, attempt 수, STOP, 실행 commit(MIT-BIH 29956f7e8, ETT bc4aa3939, 재평가 · 판정 5e58784d2), 시험 구간 미열람 증거(rchar, VAL_ONLY).
4. **표와 문장:** tables.md · 결과 항목 · baseline 표의 수치와 판정이 decision.json과 같은가. 반올림, 부호, 단위, 방향. "보이지 않음"을 "없음 / 같음"으로 읽은 곳, 보고만 비교를 판정처럼 쓴 곳, 등록 밖(탐색) 비교를 등록 결과처럼 쓴 곳.
5. **해석 (중요):**
   - 연구 질문 1: 재학습 이득(fb − F), 같은 가중치의 추가 검색 이득(fb@1 − fb@0), 입력 고정(fb − nou), 직접 주입 대비(fb − inj), 사건 유용성을 구별했는가. 등록 해석 규칙 (a)–(d)를 지켰는가.
   - 연구 질문 2: patch 길이, token 수, 순서 · 상태 효과를 어떤 비교로 분리했고 무엇은 분리되지 않는가. 등록 규칙 (e)를 지켰는가. 고정 가중치 의존도를 과제 이득으로 읽지 않았는가.
   - membrane query가 작동한다는 증거와 성능에 기여한다는 증거를 구별했는가.
   - 추정 비용(syops) 문장: 추가 검색의 attention 곱이 세어지지 않는 점, F가 D보다 비싼지 싼지, 절감이 우리 구조만의 것인가.
6. **contribution 함의:** 이 결과가 지금까지의 등록 결과(qa13–qa35, docs/MODI_PROJECT_LOG.md; 주장 정리는 NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md의 C1–C7, N01–N80)와 합쳐서 허용하는 가장 강한 문장, 쓰면 안 되는 문장, 반례. 이번 결과가 앞 결론을 바꾸는 곳.
7. 내가 놓친 불리한 결과나 대안 설명이 있으면 그것부터 적어라.

# 내가 특히 불확실한 곳 (먼저 반박해 봐라)

- 규칙 (e)의 조건은 숫자로는 충족한다(세 측정값 모두 8/8이 최대). 나는 "8-sample token에서 가장 크다, 16 / 24 / 32에서는 단조가 아니다"까지만 쓴다. 8/8과 32/8은 QA15와 같은 seed의 재실행이라 독립 증거가 아니라고 적었다. 이 범위가 맞는가, 더 좁혀야 하는가.
- 24/12에서 F는 앞 절반 순서를 섞으면 1.86 %p 떨어지지만, 다시 학습한 대조와는 뚜렷한 차이가 없다. 나는 이것을 "쓴다 ≠ 필요하다"의 반례로 읽는다. 다른 설명이 있는가.
- nou의 붕괴를 나는 fb의 장점으로 읽지 않고, "입력 내용이 사라짐"과 "구동이 약함"을 가를 수 없다고 적었다.
- 탐색 절(§6)의 32/16 비교, 마지막 5 epoch 평균, class별 차이, ETT의 Spikformer(DE) 비교는 등록 밖이다. 문장이 그렇게 읽히는가.
- "쓸 수 있는 문장" 네 개(§7)가 근거보다 강하지 않은가.

# 출력

- 판정: "사용 / 수정 후 사용 / 사용 불가"와 이유.
- P1 / P2 / P3 목록(근거 file:line 또는 job · field, 고칠 문장). 고칠 문장은 한국어 초안으로 제시해라.
- 직접 계산해 확인한 것과 확인하지 못한 것을 구분해라.
