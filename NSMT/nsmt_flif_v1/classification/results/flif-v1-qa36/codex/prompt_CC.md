너는 NSMT 프로젝트의 감사 에이전트다. 파일을 수정하지 말고(read-only), NSMT/docs/ASSESMENT.md에 append 금지, docs/PROJECT_LOG.md · DOCS_REVIEW_MEMORY.md도 쓰지 마라. 결과는 이 답변으로만 낸다.

# 감사 대상: qa36 / E38 사전 등록과 구현 (계획 · 구현 감사 CC)

- 실행 checkout(읽기만): /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run (commit 29956f7e8 = tag exp/nsmt-flif-neo-20261227-qa36-prereg, base 9dc691792)
- 등록 문서: docs/MODI_PROJECT_LOG.md 의 마지막 항목 "## 2026-12-27 20:35 KST — qa36 / E38 사전 등록"
- 변경: `git -C /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run diff 9dc691792 29956f7e8`
  - 새 file: NSMT/nsmt_flif_v1/classification/{retrieval.py, eval_qa36.py, check_qa36_build.py, scripts/qa36_jobs.py, scripts/qa36_driver.py, scripts/summarize_qa36.py, scripts/test_summarize_qa36.py, scripts/check_qa36_cmd.py, results/flif-v1-qa36/qa36_manifest.json}
  - 수정: classification/{model.py, config.py, load_model.py, forecast_wrap.py, dataloader.py, test.py, train.py, train_forecast.py}
- 사용자 원 지시(이 감사의 기준): /home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/scripts/queues/claude_handoff_20261227/request.ko.txt 의 "연구 질문 1", "연구 질문 2"와 그 아래 공통 조건. 운영 지시 일부(STATUS.md 경로, claude_restart_20261227 폴더, commit/tag/push 금지)는 같은 폴더의 qa35-restart.ko.txt(Codex 재전달)로 취소되었다.
- 원형 정의: 분류 QA15 6de61f99b(MIT-BIH validation 단계, run_mitbih4.sh VAL=1 PE 0), 예측 QA21 d717b462c(ETT rule (b), run_ett_dual.sh HWD=10 DROP=0.1 PATIENCE=3 VPE=1).
- 상태: 학습은 2026-12-27 20:40 KST에 이미 시작됐다(tmux flif_qa36, state NSMT/scripts/queues/qa36/). 실행 중 학습을 무효로 만드는 결함이면 P1로 맨 앞에 쓰고 "즉시 중단 필요"라고 표시하라.

# 확인할 것 (의도와 구현의 일치)

1. 연구 질문 1의 각 하위 조건이 code에 그대로 있는가. 항목마다 "지시 문구 | 구현 위치(file:line) | 일치 / 불일치 / 부분" 표로 답하라.
   - 가중치 공유, 매회 최초 attention 전 Hippo embedding E에서 다시 시작, 앞 회차의 마지막 Hippo block 출력 H(head · pooling 전, patch 축 유지)를 Neo에 되먹여 실제 시간 순으로 query 재계산.
   - U + α mean_T(H)(U = 원 입력에서 얻은 Neo 입력 전류, 매회 보존), α 고정 0.25.
   - U 없는 피드백 대조(E 보존), 직접 주입 대조 U + α mean_T(E) 1회.
   - 임의 선형층 없음, 차원 · 정규화 · 시간축.
   - T와 r의 구분, r=0 · r=1 학습, r=1–5 같은 가중치 평가, 깊이별 재학습 여부 구분.
   - 가중치 수 불변, 읽기 사이 뉴런 상태 초기화, 같은 K·V, 최종 손실 역전파, BN 공유, 비용 차이.
   - 사건 정의(첫 기여 0→활성 / 약한 후보→상위 후보), 활성 K·V, |점수|×‖V‖, 동점 처리, 두 번째 점수만 첫 값으로 복원하는 개입, 크기를 맞춘 교란 대조, 사건 수와 짝차이, 0건이면 추정 불가, 재학습 이득과 후보 유용성 분리.
2. 연구 질문 2: 16/8 · 24/12 우선, 24/8 동일 끝점 대조, stride 8에서 8/8 · 16/8 · 24/8 · 32/8, F / S / M / D, F−S · F−M · M−S 분리, 고정 가중치에서 앞쪽 순서 교란 후 뒤쪽 query만 교체하는 의존도, 상대 점수 · 전류와 실제 macro-F1 변화, F와 D의 동일 조건 비용.
3. 공통 조건: ETT는 ETTh1 · ETTm1 96→96 7변수 8/4만, MIT-BIH 재검색 16/8, SHD 제외, 설정 · 주 지표 · 종료 기준 · 분할 사전 고정, seed 42 · 7 · 2026, 검증 자료만(시험 세트 미개방 — 실제로 test 파일 · test 창에 접근하는 경로가 남아 있지 않은지 code로 확인), 한계 기록, 실행별 소스 · 설정 · seed · 분할 · 선택 기준 기록, 평가 이력 전체 유한성 · 최초 종료 · 시작 · 성공 종료와 모드 일치 · 혼동행렬 지표로 정상 완료만 집계, 중복 없는 재개.
4. 구현 정확성: retrieval.py의 kv_of · query_of · block_out · neo_read가 원형 F의 forward(model.py · layers.py SSA_rel_scl)와 같은 계산인가(check_qa36_build b2가 bit 단위 일치를 주장한다 — 그 시험이 실제로 그것을 보장하는지도 보라). eval_qa36.py의 사건 마스크 · rank_counts · matched_perturbation · run_dep · run_events가 등록 정의와 같은가. summarize_qa36.py의 규칙 · label · 추정 불가 처리가 등록 §6과 같은가. qa36_driver.check_attempt의 완료 점검이 등록대로인가.
5. 판정 · 해석 규칙과 예상이 과장 없이 적혔는가, 빠진 한계가 있는가.

# 출력 형식

- 첫 줄: 종합 판정(승인 / 수정 후 승인 / 중단 필요).
- P1(결과를 무효로 하거나 등록과 다른 것) / P2(보고 · 해석에 영향) / P3(사소) 목록. 각 항목: 번호(CC-01 …), 근거 file:line, 무엇이 문제인지, 고칠 방법, 실행 중 학습에 영향이 있는지.
- 위 1번 대조표.
