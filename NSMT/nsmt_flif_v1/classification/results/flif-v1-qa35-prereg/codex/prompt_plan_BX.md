# Codex 감사 BX — qa35 / dendrite 제안 2단계 사전 등록 계획 감사 (read-only)

**규칙:**
- read-only다. 어떤 파일도 만들거나 고치지 마라.
- `NSMT/docs/ASSESMENT.md`에 append 금지. 이 폴더 밖 어떤 파일에도 쓰지 마라.
- GPU 작업, 학습, 평가를 실행하지 마라.
- 답은 한국어로 쓰고, paper 용어는 영어 그대로 둔다.
- 근거는 `in/` 안 파일의 파일명과 행 번호로 인용하라.
- 추측은 "추측", 확인하지 못한 것은 "미확인"이라고 표시하라.

## 배경

- **모델 F**(`rd_pop_lif_memd`, 저장): Neocortex 각 site(embedding, 2층)의 neuron은 population LIF다. τ 4 / 8 / 16 / 32의 비발화 · 비reset branch 4개와 subtract reset soma(τ_s 2)로 되어 있다.
  - 층 전류는 u_i = u_{i−1} + BN_i(W_i s_{i−1})다(`--neo_res ms`).
  - query = q_bn(마지막 soma의 reset 전 membrane)이고, T_h = 4로 복사한다.
  - key · value = hippocampus spike다.
  - SHD에서는 branch를 linear recurrence(`--neo_linrec 1`)로 계산한다.
- **Q1**(qa31, 저장): soma를 유지한다. query = q_bn(Linear(4D, D)(마지막 층 branch 상태 4개)).
- **사용자 지시**(원문): "(가) + query에 spike 넣지 않음 마지막 LIF layer의 4개의 dendrite membrane potential을 Linear+BN 통과시킨 것으로 함. (왜? : 시간 + 메모리 측면에서)".
  - (가) = Neocortex 모든 층(embedding부터)에서 soma가 없다.
- **S2**(새 조건): 모든 site가 `neurons.DendriteLIF`다. branch 4개가 각자 발화하고 subtract reset한다. query = q_bn(W_q · 마지막 site 4 branch의 reset 전 membrane)이고 graded다.
- **S2q**(새 조건): S2에 query LIF(k_lif 복사)를 더한 것이다.
- **새 run**: MIT-BIH와 SHD 각 5 seed로 20 run이다. 재현 gate 2개(F)를 더한다.
- **효율 측정**: 시간 + 메모리는 별도 script(`qa35_efficiency.py`)로 잰다.
- Codex BM의 설계 권고는 `in/out_BM.md` 606–640행이다. 내 설계와 다른 곳:
  - ② reset: BM은 spikeDE를 권했고, 나는 subtract를 택했다.
  - ⑪ 초기 발화 보정: BM은 권했고, 나는 두지 않았다.
- 등록 항목 초안은 `in/qa35_prereg_entry_draft.md`다. §9(이 감사)는 비어 있다.
- 사전 예상은 `in/predictions_qa35.md`다. P1–P9는 11:01, P10–P13은 11:43에 썼다. 일부는 informed이고 초안 §0과 §7에서 밝혔다.
- 아직 commit · tag 전이다. 본 학습은 돌리지 않았고 1-epoch smoke만 돌렸다.

## 감사 대상 파일(`in/`)

- 학습 code 변경:
  - `diff_training.patch`: base e6169f471 대비 8개 파일.
  - 현재 전체 파일: `neurons.py`(DendriteLIF 717행~), `layers.py`(SSA_rel_scl q_form 284–297행), `model.py`(neo_dend 생성 1544행~, `_neo_dend_forward` 1850행~), `config.py`, `load_model.py`, `train_shd_qa30.py`, `scripts/run_mitbih4.sh`, `scripts/run_shd_qa30.sh`.
- judge:
  - `summarize_qa35_mitbih.py`, `summarize_qa35_shd.py`, `summarize_qa35.py`(공동 label).
  - test: `test_summarize_qa35_mitbih.py`, `test_summarize_qa35_shd.py`, `test_summarize_qa35.py`.
- 효율: `qa35_efficiency.py`, `test_qa35_efficiency.py`.
- 점검: `check_qa35_build.py`, `scripts/check_qa35_cmd.sh`.
- driver: `scripts/qa35_driver.sh`.
- manifest: `make_qa35_manifest.py`, `qa35_config_manifest.json`, `qa35_shd_config_manifest.json`.
- 점검 출력: `checks/build.out`(build check), `checks/cmd.out`(command check 끝부분), `checks/tests.txt`.
- smoke 출력: `smoke/`(raw.txt, neuron_energy.csv, diag.csv).
- 참고(1단계, 같은 규칙의 선행 code): `ref/summarize_qa31_mitbih.py`, `ref/summarize_qa31_shd.py`, `ref/qa31_driver.sh`, `ref/qa32_driver.sh`.

## 질문

**Q1. 설계 타당성.**
- 초안 §4 C1–C9가 사용자 지시를 충실히 구현하는가?
  - query: reset 전 branch membrane, Linear(4D, D) + BN, graded, token당 1회 계산 후 T_h 복사.
  - 층간: 공유 W_i, branch별 BN(BatchNorm1d(4D)), branch별 membrane shortcut.
  - embedding: 같은 전류를 4 branch에 복제.
  - reset: subtract, θ 1, arctan 5.
- BM 권고와 다른 두 결정(② reset, ⑪ 초기 발화 보정 없음)이 정당한가, 아니면 등록 전에 바꿔야 하는가?
- G1 S2 − Q1을 주 비교로 둔 것이 맞는가? 해석 한계(L1)가 충분한가?
- S2q 대조, 활성 검사 기준 [0.001, 0.5](site 합산, test 발화)가 의미 있는가?
  - smoke 기준 site 합산 발화는 MIT-BIH 0.8–1.6 %, SHD 1.3–2.8 %다.
  - τ 32 branch 발화는 0.2–0.5 %다.
  - branch별 하한이 필요한가?
- 빠진 대조나 혼입을 지적하라.

**Q2. 구현 정확성.**
- `DendriteLIF`가 LIFNeuron과 같은 수식인가? build check u1 기준: forward bitwise, gradient 1e-6 / 1e-12. 이 기준을 완화한 이유는 초안 §0에 있다.
- `_neo_dend_forward`를 확인하라.
  - BN reshape `[N·B, K·D]`의 채널 index k·D + d가 branch별 통계가 되는가?
  - shortcut, 마지막 membrane의 branch-major 배치.
- `layers.py` q_form `dend_proj` / `dend_proj_lif`.
- attention 뒤 decoder 입력(branch 평균).
- energy recorder 기록(`_fr_record`, kind 'lif')과 syops 누락(neuron 갱신).
- `train_shd_qa30.py`의 check_model, diag frk 열, CONDS.
- 두 runner의 거부 규칙.
- W_q 초기값이 Q1과 같아지는 RNG fork를 확인하라.

**Q3. judge · 규칙.**
- `summarize_qa35_mitbih.py` / `summarize_qa35_shd.py`의 fail-closed 검사에 구멍이 있는가?
  - 행 검사, config manifest, KEYSIG, MAC fail-closed, 활성 검사, 반올림 withheld, code 검사(TRAIN_BLOBS는 등록 직전에 채운다), weight list.
- 5-seed rule, bar, reading, label이 qa31 / qa32와 같은 규칙인가?
- 공동 label 표(`summarize_qa35.py` 13–24행 docstring, `direction()`)가 합리적인가?
- 예상 P1–P13의 채점 가능성: 채점 기준이 모호한 예상이 있는가?

**Q4. 효율 측정(시간 + 메모리) protocol.**
- `qa35_efficiency.py`가 사용자 이유("시간 + 메모리")를 공정하게 재는가?
  - 같은 batch, trainer 자신의 step 함수, 추론 먼저.
  - 반복 3회, 순서 회전, warm-up 10 / 측정 50, idle 점검.
  - label 기준 0.95 / 1.05(모든 반복).
- SHD linrec 혼입(E2 / E3)을 어떻게 다뤄야 하는가? 예: F를 linrec 없이 순차로 잰 보조 측정을 추가해야 하는가?
- "registered = true인 첫 시도" 규칙에 구멍이 있는가?
- 다른 GPU에서 학습 job이 돌 때의 영향(host load는 기록만 한다)도 다뤄라.

**Q5. driver · 점검.**
- `qa35_driver.sh`의 fail-closed 경로를 확인하라.
  - lock, HEAD / clean, 자원 R20 > R16 > R8, gate, 두 weight list(44 / 22), judge 3개, sha256sum -c, EFF mode.
- `check_qa35_cmd.sh`(1089 PASS)와 `check_qa35_build.py`의 범위에 빈틈이 있는가?

**Q6. 문장 · 한계 · 공개.**
- 초안 §0, §10, §13에 과장이나 누락이 있는가?
- 예상을 쓰기 전에 본 숫자의 공개가 충분한가?

## 출력 형식

1. 결론 한 줄: "승인" / "수정 후 승인" / "거부".
2. 지적 사항 표: 번호, 등급(P1 = 등록 전 반드시 고침 / P2 = 고치는 게 좋음 / P3 = 사소), 파일:행, 문제, 구체적 수정안.
3. 사용자 결정 사항(초안 §13)에 대한 의견.
4. 설계를 바꾸는 P1이 있으면 따로 표시하라. 그 경우 재감사 BX2를 한다.
