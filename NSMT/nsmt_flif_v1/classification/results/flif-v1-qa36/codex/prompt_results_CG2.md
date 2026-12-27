너는 NSMT 프로젝트의 감사 에이전트다. 파일을 수정하지 말고(read-only), NSMT/docs/ASSESMENT.md에 append 금지, docs/PROJECT_LOG.md · docs/DOCS_REVIEW_MEMORY.md도 쓰지 마라. 결과는 이 답변으로만 낸다.

# 감사 대상: qa36 / E38 결과 항목의 확인 감사 (CG2, 범위 한정)

- 앞 감사 CG("수정 후 사용")의 원문: /home/yschoi/codex_audit_qa16_20261215/CG2/in/CG_output.md. CG는 등록 수치 · 판정 · 채점을 원자료에서 다시 계산해 불일치 0으로 확인했다. **그 재계산은 되풀이하지 마라.**
- 이번에 볼 것은 CG 뒤에 바뀐 것뿐이다:
  - 결과 항목 초안 entry_draft_v2.md (바뀌기 전은 entry_draft_v1.md)
  - 표 tables_qa36.md, explore_qa36.md(X6 · X7이 새로 생김), baseline_table_qa36.md, entry_tables.md
  - 생성기 scripts/(report_qa36.py, explore_qa36.py, baseline_qa36.py, entry_tables.py, copy_runs_qa36.py, check_cg.py)
  - 모두 /home/yschoi/codex_audit_qa16_20261215/CG2/in/ 아래에 있다.
- 판정기 출력: /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run3/NSMT/nsmt_flif_v1/classification/results/flif-v1-qa36/decision.json
- 원자료(값이 의심될 때만): MIT-BIH 학습 state /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run/NSMT/scripts/queues/qa36 , ETT 학습 state /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run2/NSMT/scripts/queues/qa36e , MIT-BIH 공식 재평가 /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run3/NSMT/scripts/queues/qa36r
- 등록과 정정: /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run3/docs/MODI_PROJECT_LOG.md 의 2026-12-27 20:35, 23:09, 2026-12-28 00:00, 00:37 항목.
- `@@NOW@@`, `@@FILES@@`, `@@CG2@@`는 아직 채우지 않은 자리다(시각, 산출물 목록, 이 감사의 처리). 지적하지 않아도 된다.

# 지켜야 할 것

- 읽기만 한다. 학습 · 평가 · GPU code를 돌리지 마라. `python -I -B`로 값을 읽어 계산하는 것은 된다.
- ETT CSV(…/forecasting/dataset/ETT-small/*.csv)와 MIT-BIH test 파일(*test*.csv)을 열지 마라. 저장 QA15 / QA21 run의 final+result.csv(시험 값)도 열지 마라. qa36 run의 값은 검증 값이라 읽어도 된다.
- 폐기 자료(이전 Codex 재검색 · 패치 · 과거순서 실험의 code · 결과 · checkpoint · 감사 사본, Codex ETT T2, run1 state의 ETT a1 4개)는 근거로 쓰지 마라.

# 확인할 것

1. CG의 지적(P1-01, P1-02, P2-01 – P2-07, P3 9건, §1.1 – 1.4)마다 닫힘 / 부분 / 안 닫힘. 처리표(초안 §10)의 설명이 실제 고친 내용과 같은가.
2. 새로 넣거나 바꾼 수치: 초안 §0 · §3 · §6의 새 숫자, X6 · X7, ETT energy 배율, seed별 14 / 15, 세 자리 평균, 십진 반올림. 표와 decision.json(필요하면 원자료)에 대조하고 대조한 개수와 다른 개수를 적어라.
3. 새 문장이 근거보다 강하거나 약한 곳. 특히 머리말, §0.1 – 0.12, §3, §7의 영어 문장 네 개, §8의 "바뀐 결론 셋". 영어 문장이 CG §9의 한국어 권고안과 뜻이 다른 곳.
4. 고치면서 새로 생긴 오류(표 단위, 열, 설명, 상호 참조 번호).

# 출력

- 판정: "사용 / 수정 후 사용 / 사용 불가"와 이유 한 문단.
- 1번의 닫힘 표, 2번의 대조 수, 새 지적 목록(P1 / P2 / P3, 근거 file:line, 고칠 문장은 한국어 또는 영어 초안).
- 짧게 써라. 새 지적이 없으면 없다고만 적어라.
