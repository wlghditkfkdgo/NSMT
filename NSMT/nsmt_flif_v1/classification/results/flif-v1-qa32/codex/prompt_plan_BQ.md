# Codex 계획 감사 BQ — qa32 / E34: key = membrane(K_m graded · K_ms spike), SHD 사전 등록 초안

너는 이 프로젝트의 독립 감사자다. **read-only**로 읽기만 하라. 파일을 만들거나 고치지 마라. `NSMT/docs/ASSESMENT.md`에 append 금지. GPU · 학습 · checkpoint 실행 금지. 다른 Codex thread나 lock file을 건드리지 마라.

## 배경
- F = pop LIF (나) memd query: Neocortex 세 자리(embedding, L0, L1)마다 비발화 · 비reset branch 4개(τ 4/8/16/32) + LIF soma. 마지막 층 soma의 reset 전 membrane m → BN → attention query(graded, token마다 한 번, T_h 4 step에 복사). K / V는 hippocampus spike. softmax 없는 SSA: attn = (q kᵀ) · scale, x = attn v → attn LIF → proj.
- 사용자 승인(원문): "3. 지난번에 제안한 key = membrane 실험: SpikeWeave처럼 Q와 K 둘 다 기억에서 만드는 graded 판이라, F가 그보다 싸고 정확도가 같으면 ①의 근거가 됩니다. => 진행". ①은 직접 graded membrane query라는 contribution이다. 사용자는 앞서 contribution 형태를 "뚜렷한 정확도 손해 없이 더 싸다"(동등성 문장 금지)로 정했다(`docs/log_20261224_0443_discussion.md`).
- 새 조건: K_m = k_bn(k_linear(m)) graded key, K_ms = 같은 전류를 기존 key LIF에 통과. value는 그대로. 기존 k 모듈 재사용, 새 parameter 없음.
- 주 비교 H1 F − K_m, 부 H2 K_m − K_ms, H3 F − K_ms. contribution ① 비용 label.
- 같은 계열 이전 감사: BN(qa31 계획, `../BN/out_plan_BN.md`), BO(qa31 결과), BD(qa30 계획, `../BD/out_plan_BD.md`). 새 judge · driver · checker는 qa31 것을 본떴다.

## 읽을 것 (모두 이 폴더 `/home/yschoi/codex_audit_qa16_20261215/BQ/` 아래)
- `prereg_draft.md`: §0 = 04:25:38 KST에 쓴 원 초안(규칙 · 예상, smoke 전), §1 = 설계 보충, §2 = smoke, §3 = 점검.
- `code/`: 변경 후 학습 file 6개(`layers.py`, `model.py`, `config.py`, `load_model.py`, `train_shd_qa30.py`, `scripts/run_shd_qa30.sh`), 참고 `neurons.py`(변경 없음), 새 비학습 file 7개(`summarize_qa32_shd.py`, `test_summarize_qa32_shd.py`, `check_qa32_build.py`, `make_qa32_manifest.py`, `qa32_shd_config_manifest.json`, `scripts/qa32_driver.sh`, `scripts/check_qa32_cmd.sh`).
- `base/`: 기준 commit `f8baf6425`(code = `34da309de`)의 같은 학습 file 6개와 본뜬 qa31 file(`summarize_qa31_shd.py`, `test_summarize_qa31_shd.py`, `check_qa31_build.py`, `scripts/qa31_driver.sh`, `scripts/check_qa31_cmd.sh`, `qa31_config_manifest.json`).
- `checks/`: `qa32_tracked.diff`(기준 대비), 명령 점검 · 빌드 점검 · judge 시험 · precheck 출력, smoke(`smoke/raw.txt`, `smoke/Km/`, `smoke/Kms/`의 attn_ops · diag · neuron_energy · 결과 csv · stdout, GPU 기록).
- `docs/`: qa30 사전 등록 · 결과, qa31 사전 등록 · 결과, 12-24 04:43 논의 항목(SpikeWeave Q / K 출처 답, key = membrane 제안의 원래 판단). `docs/stored/`: judge가 읽는 저장 행(qa30 raw · decision, qa31 SHD raw, gate 기준 qa30 smoke raw).

## 감사 항목
1. **요청 해석.** 사용자의 "F가 그보다 싸고 정확도가 같으면 ①의 근거"를 "뚜렷한 정확도 손해 없이 더 싸다" label로 옮긴 것이 맞는가. K_m이 "SpikeWeave처럼 Q와 K 둘 다 기억에서"에 해당하는가(우리 Q는 graded membrane, SpikeWeave Q / K는 ternary spike, V는 입력 event). K_ms를 둔 이유가 충분한가.
2. **설계.** H1에 출처 · 형태 혼입, H2 / H3로 나누는 방식, key가 T_h step 사이에 같다는 점, attention scale · HP를 F 그대로 둔 점, BN 통계(한 copy에서 계산)가 F의 k_bn과 다른 점, value를 hippocampus로 둔 점. 빠진 대조가 있는가, 이 등록에 꼭 필요한가.
3. **energy · 비용 label.** syops가 membrane 위 k_linear를 MAC으로 한 번 세는지(token마다), K_m에서 k_lif가 빠진 것, attention 곱을 syops에서 빼고 보고만 하는 것이 비용 label을 왜곡하지 않는가, K_m attention MAC의 "실행 그대로(× T_h)"와 "한 번" 보고, 비용 label의 corner 규칙(비와 두 corner 모두 < 1), F 저장 행과 새 행의 energy 비교 가능성.
4. **판정.** 5 seed 규칙, bar A / B와 반올림 보류, 판독, K_ms 활성 검사(0.001, diag 열)와 H2 / H3 label 보류, 보고만 하는 12행, 예상 P1–P8과 채점.
5. **code 정확성.** `layers.py` k_mem 분기(kv[0]가 정말 query가 읽는 membrane인가, k_bn 축, expand · contiguous, k_lif state · reset, T_h step), op counter, `model.py` 허용 조건(빠진 옵션), RNG · 초기값 불변, 기본 'none' 경로 불변, `train_shd_qa30.py` attention_ops의 K_m 분기(qk가 실행 그대로인지, qk_step0, av), check_model, 평가 · 저장 · 재적재 경로.
6. **judge · driver · checker의 fail-open.** 누락 · 중복 · 대체 · NaN · 잘못된 seed · sha 둘 · 저장 행 변조 · manifest 불일치 · TRAIN_BLOBS · BASE_SHA(`f8baf6425`) · gate 조건 · weight 목록 · 활성 열 이름 · label이 등록 판독이 아닌 입력을 받는 경우. driver의 lock, HEAD = tag 확인, 깨끗한 tree(dataset symlink), stage 순서, 종료 상태, 10 job 동시 실행의 자원 위험.
7. **허용 / 금지 문장, 예상, 한계, 공개.** 넘치거나 빠진 것.

## 출력 형식
- 첫 줄: 판정 (승인 / 수정 후 승인 / 불승인).
- P1 / P2 / P3 목록. 각 항목: 근거 file:line, 실패 시나리오, 수정안.
- 내가 확인하지 못한 것(실행이 필요한 것)을 따로 적어라.
- 한국어, 짧은 문장.
