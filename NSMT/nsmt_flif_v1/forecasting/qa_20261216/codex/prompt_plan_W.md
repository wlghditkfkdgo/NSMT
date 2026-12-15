# 계획 감사 W — qa17 사전 등록 (E18: ETTh2 bounded-attention task 교체 첫 관문, P32: 겹치지 않는 patch 32 / stride 32)

당신은 이 연구의 감사 에이전트입니다. **읽기 전용**으로 일합니다.
- 파일을 만들거나 고치지 마십시오. `NSMT/docs/ASSESMENT.md`에 덧붙이지 마십시오(append 금지).
- 학습이나 긴 실행은 하지 않습니다. 짧은 읽기 전용 명령과 산술 재계산은 됩니다.
- 답은 한국어로 쓰고, 논문 용어(attention, token, membrane potential, query, prefix 등)는 영어로 씁니다. 내부 약어는 처음에 풀어 주십시오.

## 감사 대상
아직 commit하지 않은 사전 등록입니다. 실행 전에 결함을 찾는 것이 목적입니다. 모든 사본은 `/home/yschoi/codex_audit_qa16_20261215/W/files/`에 있습니다(개발 worktree `/dev/shm/...`는 당신 환경에서 읽히지 않습니다).

- 사전 등록 기록 초안: `entry_prereg.md`(0–12절; 10절 = 이 감사, 비어 있음). log `docs/MODI_PROJECT_LOG.md` 끝에 붙일 항목입니다.
- 학습 code 변경: `code.diff`(HEAD f8edac271 대비, 추적 파일만). 변경 뒤 전체 파일: `model.py`, `forecast_wrap.py`, `train_forecast.py`, `load_model.py`, `run_ett_dual.sh`, `run_ett_mixer.sh`. 변경 없는 참고: `token_order.py`(TokenShuffle).
- 판정기와 시험: `summarize_qa17.py`, `test_summarize_qa17.py`(112 PASS, `judge_test_output.txt`), manifest `qa17_config_manifest.json`, precheck 출력 `precheck_output.txt`.
- 실행 스크립트: `qa17_driver.sh`. 실제 대기열 `queue_stage1.txt`(4줄), `queue_stage2.txt`(75줄).
- 명령줄 점검기: `check_qa17_cmd.sh`(1,251 PASS, `cmd_check_output.txt`).
- build 점검: `check_qa17_build.py`(109 PASS, `build_check_output.txt`). 실제 학습 entry를 optimizer 생성까지 돌려 옛 tree와 비교하고, eval 비교 전에 BatchNorm을 보정합니다(`calib`).
- smoke(1 epoch, 29 cell): `smoke_results.txt`.
- 저장소: `/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning`(HEAD f8edac271). 저장 비교 행:
  - `NSMT/nsmt_flif_v1/forecasting/results/flif-v1-ett-{hdrop0.1h96,hdrop0.1,hd01-wo96}/raw.txt`
  - `NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-tok/raw.txt`
  - 옛 학습 code는 같은 저장소의 `NSMT/nsmt_flif_v1/classification/*.py`입니다. 이전 판정기 `NSMT/nsmt_flif_v1/forecasting/summarize_qa16.py`.
- E18의 원래 제안은 당신의 이전 답(결과 감사 V)입니다: `NSMT/nsmt_flif_v1/forecasting/qa_20261215/codex/out_results_V.md`, 그리고 log `docs/MODI_PROJECT_LOG.md`의 2026-12-15 22:35 항목 4절 끝("다음 단계: task 교체"). P32는 설계 T(`/home/yschoi/codex_audit_qa16_20261215/T/out_design_T.md`).

## 배경 한 줄
사용자가 12-15 22:45에 "(ETTh2 첫 관문, 최대 30 run)이 task / dataset 교체가 필요한지 점검하는 실험이면 바로 실행"과 "patch 32 / stride 32 실험도 동시에 진행"을 요청했습니다. E18은 10조건 × 3 seed = 30 run, P32는 ETT 30 run + MIT-BIH validation 15 run, 재현 gate 4 run입니다. 사용자는 12-01에 "ETTm2/h2는 시간 순서 정보가 중요하지 않은 dataset이므로 m1/h1으로 검증"이라고 한 적이 있습니다(초안 0절에 충돌로 기록).

## 확인해 주실 것 (각 지적에 P1 = 실행 전 반드시 고칠 것, P2 = 고치는 편이 좋은 것, P3 = 참고)
1. **prefix 구현이 기록과 같은가.** `forecast_wrap.py`의 `forward`(prefix 분기), `_prefix_step_features`, `_prefix_tok`, `model.py`의 `TailStatBN`, `neo_prefix_forward`, 생성자 검사, `train_forecast.py`의 prefix 처리를 읽어 주십시오.
   - (a) F에서 prefix가 예측에 닿는 길이 정말 Neocortex state뿐인가(prefix 출력 버림, hippocampus · head는 최근 24 token). 다른 누출 경로(창 정규화, BN running 통계, syops hook, `org_seq`, decoder 등)가 있는가.
   - (b) FR · LR · M · P가 prefix를 전혀 쓰지 않는가. 83 step용으로 만든 neuron을 24 step만 쓰는 것이 입력 96용 model과 같은가(build e2).
   - (c) TailStatBN의 학습 / eval 동작, running 통계 갱신, prefix 정규화가 맞는가. Neocortex의 다른 BN(있다면)이 빠졌는가.
   - (d) D83(`prefix_attn`)에서 prefix token이 hippocampus encoding과 attention에 들어가는 방식(T_h step 반복, relative table 83), head가 마지막 24 token만 읽는 것이 맞는가. D83의 encoding BN이 prefix를 포함한 통계를 쓰는 것이 공정한가.
   - (e) FC(0 prefix)와 FS(섞기; 학습은 sample · 호출마다, eval은 고정 순서)가 설계 의도와 맞는가. FS의 Generator와 seed 처리가 결정적인가.
   - (f) 기본값(prefix 0)에서 기존 경로가 바뀔 수 있는 곳이 있는가. forecasting wrapper에서 late fusion을 허용한 변경이 다른 경로에 영향을 주는가.
2. **설계가 질문에 답하는가.**
   - (a) stage A(D83 − D24)가 "ETTh2에 attention 창 밖의 쓸 만한 과거가 있는가"를 재는 데 타당한가. relative table 크기와 초기 난수 차이가 문제인가.
   - (b) HU(F가 FR, P, FC를 각각 3 / 3 seed + R ≤ −1 %로 이김)가 "neuron state가 창 밖 과거를 쓸모 있게 들고 온다"를 뒷받침하기에 충분한가 / 지나치게 엄격한가. 빠진 대조(예: 관련 없는 prefix, F + 위치 table)가 결정적인가.
   - (c) 최근 창 정규화와 TailStatBN이 prefix 정보를 너무 많이 / 적게 지우는가.
   - (d) ETTh2를 쓰는 것과 사용자의 12-01 말의 충돌을 기록 외에 설계로 다뤄야 하는가.
   - (e) P32: ETT 4 token 중 1개가 padding인 것, head 용량 차이, MIT-BIH를 validation 단계로 하는 것이 판정을 오도할 수 있는가. 효율 기준(R ≤ +0.5 %, 8 / 12쌍 r ≤ +1 %, energy ≤ 0.70배; MIT 평균 ≥ −0.2 %p, 2 / 3, ≤ 0.70배)이 합리적인가.
3. **판정기의 논리 오류와 fail-open.** `summarize_qa17.py`를 읽어 주십시오.
   - (a) 비교의 방향과 짝이 기록 3절과 같은가(E18 A, HU, direct, 보고 9개; P32 C1–C4와 칸별; MIT E1–E5와 보고 3개).
   - (b) `e18_label`, `p32_label`, MIT label에 빈틈(어느 갈래에도 안 맞음, 두 갈래에 맞음, 보류 미전달)이 있는가. 예: A가 better가 아닌데 반올림 보류인 경우, HU 셋 중 하나만 보류인 경우.
   - (c) 저장 행과 새 행이 다른 cell로 읽힐 수 있는가(`match`, `load_stored`, `load_new`, `check_row`).
   - (d) `cfg_problems`, `folder_exact`, `artifacts`, `expect_cfg`가 fail-open인 곳이 있는가(type, 빠진 key, run별 key 대조).
   - (e) `ecmp`의 반올림 4 모서리 검사, `mcmp`의 검사가 맞는가.
4. **몇 시간 뒤에 STOP할 결함.** driver와 판정기를 함께 읽고 79 run 뒤 판정에서 멈출 수 있는 경로를 찾아 주십시오. 예: `code_same`의 허용 목록(TRAIN_CHANGED, NONTRAIN; 이 commit에 들어갈 log · PAPER_DRAFT · Codex 기록 경로), gate 행 수, `clean()`, tag 확인, ETT의 `best_epoch_val_epochs` · `best_val_loss` 대조, `root_path` 대조(pool worktree의 dataset이 symlink), 폴더 template, smoke 29행이 실제 판정기 행 규칙을 통과하는지(smoke는 sha · epoch가 다른 것이 정상).
5. **시험과 점검기의 빈틈.** `test_summarize_qa17.py`, `check_qa17_cmd.sh`, `check_qa17_build.py`가 놓치는 오류가 있는가. 특히 build 점검의 보정(`calib`)이 eval 비교를 실제로 의미 있게 만드는가(spike > 0 조건이 충분한가).
6. **기록의 문장.** 0절(qa16 build 점검 정정 포함)과 8절에 빠진 것, 4절 사전 예상이 3절 규칙으로 채점 가능한 형태인지, 과장이나 틀린 수치. 9절(요청 1 · 2에 한 답)이 사실과 맞는지, 특히 SpikF decoder 설명(필요하면 SpikF 원문 / code를 직접 확인; 네트워크가 안 되면 "확인 못 함"으로).
7. **비용과 결정성.** GPU 4장 × 4 slot. smoke 최대 9,672 MiB / 49,140 MiB. 4개 동시 실행이 gate의 문자열 일치를 깨뜨릴 위험이 있는가.

## 답 형식
- 첫 줄에 판정: "승인" / "고친 뒤 승인" / "다시 설계".
- 그 다음 P1, P2, P3 순서로 번호를 붙입니다. 각 지적에 파일과 줄, 무엇이 왜 틀렸는지, 구체적인 수정안을 적어 주십시오.
- 확인했지만 문제가 없던 것도 짧게 나열해 주십시오.
