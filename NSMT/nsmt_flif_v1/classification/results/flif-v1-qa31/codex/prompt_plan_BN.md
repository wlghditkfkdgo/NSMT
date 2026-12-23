# Codex 계획 감사 BN — qa31 / E33: dendrite 제안 1단계(query 읽기 Q0 / Q1 / Q2, MIT-BIH + SHD) 사전 등록 초안

너는 이 프로젝트의 독립 감사자다. **read-only**로 읽기만 하라. 파일을 만들거나 고치지 마라. `NSMT/docs/ASSESMENT.md`에 append 금지. GPU · 학습 · checkpoint 실행 금지. 다른 Codex thread나 lock file을 건드리지 마라.

## 배경
- F = pop LIF (나) memd query: Neocortex 세 자리(embedding, L0, L1)마다 비발화 · 비reset branch 4개(τ 4/8/16/32) + LIF soma(τ_s 2, subtractive reset). 마지막 층 soma의 reset 전 membrane → BN → attention query(graded, token마다 한 번, T_h 4 step에 복사). K / V는 hippocampus spike.
- 사용자 요청(원문, prereg_draft.md §0): "dendrite 제안의 1단계(Q0 / Q1 / Q2, MIT-BIH + SHD, 각 5 seed, 30 run)를 사전 등록 / (가) + query에 spike 넣지 않음 마지막 LIF layer의 4개의 dendrite membrane potential을 Linear+BN 통과시킨 것으로 함. (왜? : 시간 + 메모리 측면에서)".
- 1단계: soma는 그대로 두고 query 읽기만 바꾼다. Q0 = BN(Linear(D, D)(soma membrane)), Q1 = BN(Linear(4D, D)(마지막 층 branch 4개 state, branch-major)), Q2 = Q1 + query LIF(spike). 주 비교 G1 = Q1 − Q0. 2단계(soma 제거, (가) branch 발화)는 기록만 하고 학습하지 않는다.
- 같은 계열의 이전 감사: BM(contribution · dendrite 제안 검토, `../BM/out_BM.md`), BD(qa30 SHD 계획, `../BD/out_plan_BD.md`), BL(qa30 결과).

## 읽을 것 (모두 이 폴더 `/home/yschoi/codex_audit_qa16_20261215/BN/` 아래)
- `prereg_draft.md`: 등록 초안 v1 (설계, 판정, label, 예상, 점검, 한계, 2단계 기록).
- `code/`: 변경 후 학습 file 8개(`neurons.py`, `layers.py`, `model.py`, `config.py`, `load_model.py`, `train_shd_qa30.py`, `scripts/run_mitbih4.sh`, `scripts/run_shd_qa30.sh`)와 새 비학습 file 11개(judge 3개 + 시험 3개, `check_qa31_build.py`, `make_qa31_manifest.py`, `qa31_config_manifest.json`, `scripts/qa31_driver.sh`, `scripts/check_qa31_cmd.sh`).
- `base/`: 기준 commit `8a95ef8fe`의 같은 학습 file 8개와 참고용 `summarize_qa30_shd.py`, `summarize_qa29.py`, `scripts/qa30_shd_driver.sh`(새 judge · driver가 이것을 본떴다).
- `checks/`: `qa31_tracked.diff`(기준 대비), 명령 점검 · 빌드 점검 · judge 시험 · precheck 출력, smoke RESULT 행(`smoke/`).
- `docs/`: 12-23 18:42 논의 항목(BM 결정과 dendrite 단계 설계), qa30 사전 등록 · 결과 항목(SHD protocol과 저장 행).

## 감사 항목
1. **요청 해석.** (가)의 정의(branch 스스로 발화 · reset), Q2를 대조로 남긴 결정, 2단계 기록의 충분성, 1단계 Q1의 query 형태 = 2단계 query 형태라는 설명이 맞는가.
2. **설계.** G1이 사용자가 결정할 질문(2단계로 갈지)에 답하는가. 정보 · 용량 혼입(W1 vs W0), Q1 / Q2에서 마지막 soma가 loss 경로에 없는 점, G3 = G1 + G4, 공동 방향 label 규칙(withheld / not supported / supported / not shown)의 타당성, SHD Q2 활성 검사(0.001)와 MIT-BIH 무검사, 보고만 하는 비교, W1 block weight 비의 해석 한계. 빠진 대조가 있는가(예: 용량을 맞춘 대조), 그것이 이 등록에 꼭 필요한가.
3. **판정.** 5 seed 규칙, bar, MIT-BIH 4-corner 반올림 보류, SHD 정확 count와 bar 보류, energy 비가 구성상 1.5를 넘는 MIT-BIH 비교의 처리, 판독 문구.
4. **code 정확성.** `pre_members`의 branch-major 펴기와 시점(u(t+1, k) = token t를 받은 뒤), `q_form` 분기(kv 폭, q_bn 축, T_h 복사, Q2 LIF 적분, `deepcopy(k_lif)`의 state · buffer), RNG fork로 다른 parameter 초기값 불변, forward의 x_neo 자르기, `--neo_linrec 1`(SHD)과의 호환, 기본 경로(`none`) 불변, syops energy 계산이 q_linear를 MAC으로 세는지, 평가 · 저장 · 재적재 경로(`load_model.py`, checkpoint의 q_linear / q_lif)에서 빠진 것.
5. **judge · driver · checker의 fail-open.** 누락 · 중복 · 대체 · NaN · 잘못된 seed · sha 둘 · 저장 행 변조 · config manifest 불일치 · TRAIN_BLOBS · gate 조건 · Q2 활성 열 이름 · 공동 label이 등록 판독이 아닌 입력을 받는 경우. driver의 lock, HEAD = tag 확인, 깨끗한 tree 확인(dataset symlink), stage 순서, 종료 상태, 20 worker 동시 실행의 자원 위험.
6. **허용 / 금지 문장, 예상, 한계, 공개.** 넘치거나 빠진 것. smoke 값 공개 범위.

## 출력 형식
- 첫 줄: 판정 (승인 / 수정 후 승인 / 불승인).
- P1 / P2 / P3 목록. 각 항목: 근거 file:line, 실패 시나리오, 수정안.
- 내가 확인하지 못한 것(실행이 필요한 것)을 따로 적어라.
- 한국어, 짧은 문장.
