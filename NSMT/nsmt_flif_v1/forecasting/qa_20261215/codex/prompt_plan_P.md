# 계획 감사 P — qa15 사전 등록 (MIT-BIH 짝 실험 + bias 켠 대조 + seed 5개)

당신은 이 연구의 감사 에이전트입니다. **읽기 전용**으로 일합니다. 파일을 만들거나 고치지 말고, `NSMT/docs/ASSESMENT.md`에 덧붙이지 마십시오. 학습이나 긴 실행은 하지 않습니다(짧은 읽기 전용 명령과 산술 재계산은 가능). 답은 한국어로, 논문 용어(attention, token, membrane potential 등)는 영어로 씁니다. 내부 약어를 쓰면 처음에 풀어 주십시오.

## 감사 대상
아직 commit하지 않은 사전 등록입니다. 실행 전에 결함을 찾는 것이 목적입니다.

- 사전 등록 기록 초안: `/home/yschoi/codex_audit_qa15_20261215/P/files/entry_prereg.md` (log `docs/MODI_PROJECT_LOG.md` 끝에 붙일 항목)
- 실행 스크립트: `.../P/files/qa15_driver.sh`
- 판정기: `.../P/files/summarize_qa15.py`
- 판정기 시험: `.../P/files/test_summarize_qa15.py` (82 PASS)
- 명령줄 점검기: `.../P/files/check_qa15_cmd.sh` (705 PASS)
- runner와 그 변경: `.../P/files/run_mitbih4.sh`, `.../P/files/run_mitbih4.diff`
- 실제 대기열: `.../P/files/queue_stage1.txt` (7줄), `.../P/files/queue_stage2.txt` (93줄)
- 같은 파일들이 개발 worktree `/dev/shm/claude_scratch_29521dc8/wt-dev13`(HEAD 1ac4b8a4b + 미commit 변경)에도 있습니다. 접근이 안 되면 위 사본을 쓰십시오.
- 저장 결과(다시 쓰는 행)와 학습 code는 저장소 `/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning`(HEAD 1ac4b8a4b)의 `NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-*/raw.txt`, `NSMT/nsmt_flif_v1/classification/{model.py,layers.py,neurons.py,config.py,train.py,token_order.py}`에 있습니다.
- 이전 설계 논의(당신의 답): `/home/yschoi/codex_audit_qa15_20261215/N/out_design_N.md`. 이번 등록이 그 지적을 어떻게 반영했는지는 기록 초안 9절에 있습니다.
- 직전 pool의 같은 종류 파일(비교용): 저장소의 `NSMT/nsmt_flif_v1/forecasting/{summarize_qa13_tok0.py,summarize_qa13_judge.py,scripts/qa13tok0_driver.sh,scripts/check_qa13tok0_cmd.sh}`.

## 확인해 주실 것 (각 항목에 P1 = 실행 전 반드시 고칠 것, P2 = 고치는 편이 좋은 것, P3 = 참고)
1. **설계가 질문에 답하는가.** 기록 1절의 질문 A 1–4, B에 대해 2절의 run과 3절의 비교가 충분한가. 빠진 대조, 불필요한 run, 잘못된 짝이 있는가. token 칸 표(끝점, token 수, 겹침, 왼쪽 padding)가 code(`model.py`의 token 생성, `token_step` / `token_pad` / `token_lpad`)와 맞는가. c8 / c16 / c32가 정말 같은 24 끝점인가.
2. **판정기의 논리 오류와 fail-open.** `summarize_qa15.py`를 읽고: (a) 비교의 방향과 짝(어느 행 − 어느 행)이 기록 3절과 같은가, (b) validation 행과 test 행, bias 켬과 끔, 칸이 서로 섞일 수 있는 경로가 있는가(`match`, `load_new`, `load_stored`, `folder_ok`, `markers_ok`), (c) 3 seed / 5 seed 규칙, 채택 기준, 반올림 보류(`cmp`, `inter`, `half`)가 맞는가, (d) `cause`, `dose`, `direction` label이 기록 3절의 표와 같은가, 빈틈(어느 갈래에도 안 맞거나 두 갈래에 맞는 입력)이 있는가, (e) part B에서 저장 3 seed와 새 2 seed를 합치는 부분(`M = {...}`)이 다른 조건의 행을 잘못 합칠 수 있는가, (f) 재현 gate가 실제로 저장 행과 비교하는가.
3. **몇 시간 뒤에 STOP할 결함.** driver와 판정기를 함께 읽고, 93 run이 끝난 뒤 판정 단계에서 멈출 수 있는 경로를 찾아 주십시오(예: code 같음 허용 목록 `NONTRAIN`에 빠진 파일, 폴더 표식 규칙이 실제 run 폴더와 다름, Spikformer(DE) 행의 field 차이(`rho_neo=None` 등), stage 2 줄 수, suite별 기대 수, `clean()` 검사, tag 확인). `run_mitbih4.sh`가 쓰는 RESULT field와 판정기의 `NUMF` / `EXTRA` / `match`가 맞는지도 봐 주십시오.
4. **시험과 점검기의 빈틈.** `test_summarize_qa15.py`가 판정기의 표를 그대로 복사해 쓰는 바람에 놓치는 오류가 있는가(예: `J.NEW`, `J.STORED`에서 tree를 만들므로 등록표 자체의 오류는 못 잡음). `check_qa15_cmd.sh`의 기대값이 판정기와 독립적인가. 추가해야 할 음성 시험이 있는가.
5. **방향 label의 타당성.** 3절의 방향 label 규칙이 당신의 설계 논의 N의 결정표와 일치하는가. validation 단계 3 seed의 "shown"(평균 ≥ 0.5 %p, 2 / 3 seed)을 다음 구조 단계를 정하는 데 쓰는 것이 과하거나 부족한가. 더 나은 사전 규칙이 있으면 구체적으로 적어 주십시오.
6. **기록의 문장.** 0절(약한 점)과 8절(한계)에 빠진 것, 4절 사전 예상이 3절 규칙으로 판정 가능한 형태인지, 과장이나 틀린 수치가 있는지. 특히 0절의 정정 세 가지(energy 몫 약 10.8 %, τ 16의 50.83 %, 현재 구현의 이차 비용)가 당신의 N 답과 맞는지.
7. **비용.** 100 run을 GPU당 4개(16 slot)로 돌리는 계획입니다. run당 최대 memory는 GPU당 2개일 때 약 4.9 GB로 쟀습니다(GPU 48 GB). 재현 gate는 저장 행과 글자 그대로 같아야 하는데, GPU를 나눠 쓰는 것이 결정성에 영향을 줄 근거가 code에 있는지 봐 주십시오.

## 답 형식
- 첫 줄에 판정: "승인" / "고친 뒤 승인" / "다시 설계".
- 그 다음 P1, P2, P3 순서로 번호를 붙여, 각 지적에 파일과 줄, 무엇이 왜 틀렸는지, 구체적인 수정안을 적어 주십시오.
- 확인했지만 문제가 없던 것도 짧게 나열해 주십시오.
