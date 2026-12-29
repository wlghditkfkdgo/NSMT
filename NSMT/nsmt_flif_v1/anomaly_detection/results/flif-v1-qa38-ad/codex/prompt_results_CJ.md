너는 NSMT 프로젝트의 감사 에이전트다. 파일을 수정하지 말고(read-only), NSMT/docs/ASSESMENT.md에 append 금지, docs/PROJECT_LOG.md · docs/DOCS_REVIEW_MEMORY.md · docs/MODI_PROJECT_LOG.md도 쓰지 마라. 결과는 이 답변으로만 낸다.

# 감사 대상: qa38 / E40 2부 결과(CJ). 이상 탐지 36건 — SMD · MSL · SMAP · PSM × seed 42 / 7 / 2026 × 세 model(F = NSMT, R = 매 패치 상태 초기화로 다시 학습, D = Spikformer(DE)), 학습에 쓰지 않은 검증 구간, 시점마다 점수 하나

- 결과 초안(감사할 글): /home/yschoi/codex_audit_qa16_20261215/CJ/in/results_draft.md
- 사전 등록(고정된 규칙과 예상): in/prereg_entry.md (commit ebdd935c3, tag exp/nsmt-flif-neo-20261228-qa38-ad-prereg)
- 판정기 출력: in/results/tables_qa38_ad.md, decision_ad.json. 내 재계산 출력 recompute_ad_out.txt, 기록 점검 check_history_ad_out.txt, 사후 수치 explore_ad_out.txt, 저장된 상태 유지 대 초기화 대조를 모두 모은 사후 정리 explore_state_reset_pairs_out.txt. script는 in/scripts/.
- 원자료: /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa38adrun/NSMT/scripts/queues/qa38_ad/jobs/<자료>-<F|R|D>-s<seed>/a1/{cmd.json, run_dir.txt, res/}. run_dir.txt가 가리키는 학습 폴더의 log/{scores.npz, eval.json, threshold.json, selection.json, val_history.json, best_log_0.csv, final+result.csv}, logargs.txt. scores.npz에는 val_score, val_count, test_score, test_count, label이 있다. events.log = 실행 기록.
- 옛 규약의 저장 값(직접 비교하지 않는 참고): /dev/shm/claude_scratch_29521dc8/wt-qa36/NSMT/nsmt_flif_v1/anomaly_detection/results/flif-v1-ad-sfdecap-summary.md

- 8절의 사후 정리가 읽은 저장 결과(text만): /dev/shm/claude_scratch_29521dc8/wt-qa36/NSMT/nsmt_flif_v1/classification/results/*/raw.txt, forecasting/results/*/raw.txt(RESULT 줄; NSMT = cond rd_pop_lif_memd, 초기화 = rd_pop_lif_memd_nml), classification/results/flif-v1-qa36/decision.json, flif-v1-qa39/decision_qa39.json. 과거 기록: /dev/shm/claude_scratch_29521dc8/wt-qa36/docs/MODI_PROJECT_LOG.md(12-02 02:44, 12-09, 12-11 02:43, 12-15 07:14, 12-28 02:15, 12-29 07:12 항목).

# 지켜야 할 것

- 읽기만 한다. 학습 · 평가 · GPU code를 돌리지 마라. `python3 -I -B`(numpy가 없으면 /home/yschoi/.conda/envs/snn_recall/bin/python -I -B)로 값을 읽어 계산하는 것은 된다.
- dataset 폴더의 원본 파일(train, test, label)을 열지 마라. label은 scores.npz의 것을 쓴다.
- MIT-BIH test 파일과 ETT CSV의 시험 구간을 열지 마라.
- 폐기 자료(이전 Codex 재검색 · 패치 · 과거순서 실험의 code · 결과 · checkpoint · 감사 사본, Codex ETT T2)는 근거로 쓰지 마라.

# 확인할 것

1. **숫자**: 판정기와 내 재계산을 쓰지 말고 scores.npz에서 36건의 AP와 ROC-AUC를 직접 계산하고, 검증 점수의 백분위(SMD 99.5, 나머지 99)로 임계값을 다시 구해 보정 전 F1과 점 보정 F1을 계산하라. 초안의 모든 수치(평균, 차이, 부호 수, 판정, 이상 행 비율, 난수 기준, 에너지 비, 발화율, epoch, t 구간, 순위 상관)를 대조하라. 틀린 숫자는 값과 함께 적어라.
2. **규칙**: 등록한 규칙 · 등록 비교와 초안이 맞는가. 등록하지 않은 비교를 판정처럼 쓴 곳이 있는가. 예상 채점(8개)이 맞는가.
3. **실행**: 36건의 자료 · 조건 · seed · option이 manifest와 같은가. 실패 · 재시도 · 중복이 있는가. 학습 process가 train 파일만 열었는가. 임계값이 test를 열기 전에 저장되었는가.
4. **해석**: 결과보다 강한 문장, 빠진 반례, "뚜렷한 차이 없음"을 "같다"처럼 읽게 하는 문장을 찾아라. "세 과제에 적용한 공통 스파이킹 backbone"이라는 기여를 이 결과가 어디까지 받치는가. 이상 행 비율이나 난수 점수보다 낮은 값을 초안이 충분히 드러냈는가.
5. **논문 문장**: 초안의 논문 문장(KR, EN)이 이 결과로 허용되는가. 더 정확한 문장을 제안하라.
6. **빠진 것**: 결과를 논문에 쓰기 전에 꼭 필요한 싼 점검이나 대조가 있는가(새 학습이 아닌 것을 먼저).

7. **8절의 사후 정리(가장 꼼꼼히)**: (a) 25개 설정의 목록에 빠졌거나 잘못 넣은 대조가 있는가(세 과제 = MIT-BIH, ETT, 이상 탐지; 지금의 NSMT와 다시 학습한 초기화 model). 직접 raw.txt에서 다시 세어라. (b) "다른 길 있음 / 없음"의 분류가 code와 맞는가: forecast_wrap.py의 head(flat / mean), model.py의 분류 출력층(패치 평균), 위치 편향 option(pe). 겹치는 패치나 0으로 채운 끝부분처럼 초기화 model이 위치를 짐작할 다른 단서는 없는가. (c) 짝 표 여섯 줄이 정말 다른 길만 다른가(다른 option이나 code 판이 섞였는가). (d) 이 정리에서 쓸 수 있는 가장 강한 문장과 써서는 안 되는 문장. 결과를 본 뒤의 분류라는 점이 충분히 드러나는가. (e) 12절 1번의 확인 실험이 이 그림을 시험하기에 알맞은가. 더 싸거나 더 결정적인 실험이 있는가.
8. **내 실수 찾기**: 초안을 쓰는 동안 나는 "상태 유지가 뚜렷하게 높았던 것은 24패치 심박 분류뿐"이라는 틀린 문장을 쓸 뻔했다. 같은 종류의 지나친 일반화가 남아 있는지 보라.

# 출력

- 판정: "그대로 사용 / 수정 후 사용 / 불가"와 이유.
- P1 / P2 / P3 목록(근거와 고칠 문장의 한국어 초안).
- 직접 계산해 확인한 것과 확인하지 못한 것을 구분해라.
- 답은 한국어로 쓰고 paper 용어는 영어 그대로 둔다. 짧고 구체적으로 쓴다.
