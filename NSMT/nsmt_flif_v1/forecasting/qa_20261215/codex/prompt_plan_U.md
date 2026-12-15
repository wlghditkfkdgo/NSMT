# 계획 감사 U — qa16 사전 등록 (MIT-BIH: direct membrane query 대 late additive fusion, position-only 대조, bias 끔 / 켬, seed 5개)

당신은 이 연구의 감사 에이전트입니다. **읽기 전용**으로 일합니다.
- 파일을 만들거나 고치지 마십시오. `NSMT/docs/ASSESMENT.md`에 덧붙이지 마십시오.
- 학습이나 긴 실행은 하지 않습니다. 짧은 읽기 전용 명령과 산술 재계산은 됩니다.
- 답은 한국어로 쓰고, 논문 용어(attention, token, membrane potential, query 등)는 영어로 씁니다. 내부 약어는 처음에 풀어 주십시오.

## 감사 대상
아직 commit하지 않은 사전 등록입니다. 실행 전에 결함을 찾는 것이 목적입니다. 모든 사본은 `/home/yschoi/codex_audit_qa16_20261215/U/files/`에 있습니다(개발 worktree `/dev/shm/...`는 당신 환경에서 읽히지 않습니다).

- 사전 등록 기록: `entry_prereg.md`. log `docs/MODI_PROJECT_LOG.md` 끝에 붙인 항목이며 0–13절입니다. 11절(이 감사)은 비어 있습니다.
- 학습 code 변경: `code.diff`(HEAD 9cea663ae 대비). 변경 뒤 전체 파일은 `layers.py`, `model.py`, `config.py`, `load_model.py`, `forecast_wrap.py`, `run_mitbih4.sh`입니다.
- 판정기와 시험: `summarize_qa16.py`, `test_summarize_qa16.py`(92 PASS, 출력은 `judge_test_output.txt`).
- 실행 스크립트: `qa16_driver.sh`. 실제 대기열은 `queue_stage1.txt`(4줄), `queue_stage2.txt`(30줄)입니다.
- 명령줄 점검기: `check_qa16_cmd.sh`(409 PASS, `cmd_check_output.txt`).
- build 점검: `check_qa16_build.py`(ALL PASS, `build_check_output.txt`). 실제 `train.train()`을 scheduler 직전까지 돌려 옛 tree와 비교합니다.
- smoke(1 epoch): `smoke_run.sh`, `smoke_results.txt`(6행), `smoke_gpu_peak.txt`.
- 저장소: `/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning`(HEAD 9cea663ae).
  - 다시 쓰는 저장 행: `NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-{rd,ctl,nqu,r1,pe1,pe1sf,qa15t,qa15tb}/raw.txt`.
  - 옛 학습 code: 같은 폴더의 `{model.py,layers.py,neurons.py,train.py}`. 이전 판정기 `NSMT/nsmt_flif_v1/forecasting/summarize_qa15.py`.
- 당신의 이전 답(같은 날): 이야기 S `/home/yschoi/codex_audit_qa16_20261215/S/out_story_S.md`, 설계 T `/home/yschoi/codex_audit_qa16_20261215/T/out_design_T.md`, 결과 감사 R `NSMT/nsmt_flif_v1/forecasting/qa_20261215/codex/out_results_R.md`(규칙 4: direct 우위는 F − M이 보이지 않으면 기억 주장이 아님).

## 배경 한 줄
사용자가 (가)를 골랐습니다: MIT-BIH token 11개, seed 5개, 한 pool에서 Neocortex state를 attention 앞(direct query)에 넣는 것과 attention 뒤에 더하는 것(late additive fusion)을 각각 state 전달 / 기억 없음으로 비교합니다. 위치만 주는 query 대조도 넣고, relative position bias를 끄고 켭니다. 새로 학습하는 것은 L, LM, P × bias 2 × seed 5 = 30 run이고, F, M, U, D는 저장 행을 다시 씁니다.

## 확인해 주실 것 (각 지적에 P1 = 실행 전 반드시 고칠 것, P2 = 고치는 편이 좋은 것, P3 = 참고)
1. **late fusion과 position-only 구현이 기록과 같은가.** `layers.py` `SSA_rel_scl.forward`의 `lf` 경로와 `model.py`의 `neo_forward`, `forward`, 생성자 검사를 읽어 주십시오.
   - (a) L의 query가 정말 U와 같은 q_bn(u0)인가. state가 4개 T_h step에 같은 값으로 output projection neuron 앞에 더해지는가.
   - (b) u0와 state가 cat에서 바뀌거나 in-place로 덮이지 않는가. decoder / `_training`에 state 절반만 가는가.
   - (c) 기본값 0에서 기존 경로가 바뀔 수 있는 곳이 있는가(b1이 F0 / F1 / M0 / U0에서 bit 단위 같음을 확인함).
   - (d) P의 table이 기억 없음 membrane에 더해지는 위치와 shape이 맞는가. weight decay 1e-4 group에 들어가는 것이 의도와 맞는가.
   - (e) 허용 설정 검사가 빠뜨린 조합이 있는가.
   - (f) late fusion이 `proj_linear`의 `linear` / `bn` / `lif`를 직접 부르는데, 원래 `proj_linear.forward`와 다른 처리(reshape 순서, contiguous, 다른 숨은 단계)가 있는가.
2. **설계가 질문에 답하는가.** 기록 1절의 Q1–Q4에 대해 2절의 model과 3절의 비교가 충분한가. 특히:
   - (a) late fusion의 형태(output projection neuron 전류에 BN 뒤 덧셈)가 "late additive fusion"의 공정한 대표인가. 더 공정한 위치가 있으면 그 이유와 함께 적어 주십시오.
   - (b) P(학습 절대 위치 table + 기억 없음 membrane)가 E17("history 대신 내용과 무관한 진행 위치")의 대조로 타당한가.
   - (c) 0절의 기억 없음 발화 단서(기억 없음 ≈ Neocortex 제거, 초기 gradient 0)가 G2 / G5 / P2의 해석을 어떻게 제한하는가. 등록에 더 적어야 할 것이 있는가.
3. **판정기의 논리 오류와 fail-open.** `summarize_qa16.py`를 읽어 주십시오.
   - (a) 비교의 방향과 짝이 기록 3절과 같은가.
   - (b) `STORED`의 두 부분(3 seed + 2 seed)을 합칠 때 다른 조건 · 다른 bias의 행이 섞일 수 있는가(`match`, `load_part`, `load_stored`).
   - (c) 새 suite의 행이 다른 조건으로 읽힐 수 있는가(`load_new`, `markers_ok`, `need_of`).
   - (d) gate가 실제로 저장 행(seed 42는 3 seed 부분)과 비교하는가.
   - (e) `coupling_label`, `memory_note`, `position_label`에 빈틈(어느 갈래에도 안 맞음, 두 갈래에 맞음, 보류가 전달되지 않음)이 있는가.
   - (f) `expect_cfg`의 등록 값이 실제 runner 명령과 같은가.
4. **몇 시간 뒤에 STOP할 결함.** driver와 판정기를 함께 읽고 30 run 뒤 판정에서 멈출 수 있는 경로를 찾아 주십시오. 예: `code_same` 허용 목록, Codex 기록 파일과 PAPER_DRAFT 경로, 폴더 표식 순서, suite별 행 수, `clean()`, tag 확인, `rho_neo` 규칙, config.pt key의 type(`neo_late_fuse` int, `neo_memoryless` bool 등). smoke 6행이 실제 판정기 규칙(field 집합, 고정값, 표식)을 통과하는지도 봐 주십시오. smoke는 sha가 9cea663ae이고 epochs 1이라 그 두 가지는 다른 것이 정상입니다.
5. **시험과 점검기의 빈틈.** `test_summarize_qa16.py`가 판정기 표를 그대로 써서 놓치는 오류가 있는가. 독립 manifest는 새 30줄만 대조합니다. 저장 부분과 gate의 등록표도 독립적으로 대조해야 하는가. 추가해야 할 음성 시험을 적어 주십시오.
6. **기록의 문장.** 0절과 8절에 빠진 것, 4절 사전 예상이 3절 규칙으로 판정 가능한 형태인지, 과장이나 틀린 수치. 0절의 발화율 범위, 2절의 저장 평균, 9 · 10절이 당신의 S / T 답을 바르게 옮겼는지 봐 주십시오.
7. **비용과 결정성.** GPU당 4개(16 slot)로 돌립니다. smoke는 GPU 1장에 4개, 최대 12,052 MiB였습니다. qa15에서 4개 동시 실행과 혼자 실행의 결과가 45 field 같았습니다. gate의 bit 일치에 위험이 있는지 봐 주십시오.

## 답 형식
- 첫 줄에 판정: "승인" / "고친 뒤 승인" / "다시 설계".
- 그 다음 P1, P2, P3 순서로 번호를 붙입니다. 각 지적에 파일과 줄, 무엇이 왜 틀렸는지, 구체적인 수정안을 적어 주십시오.
- 확인했지만 문제가 없던 것도 짧게 나열해 주십시오.
