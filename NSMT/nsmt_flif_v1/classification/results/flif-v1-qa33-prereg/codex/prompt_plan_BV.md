너는 이 연구의 계획 감사자다. 읽기만 하고 어떤 file도 만들거나 고치지 마라. `NSMT/docs/ASSESMENT.md`에 append 금지. 답은 한국어로, 근거는 `in/` 안 file의 `파일:행`으로 적어라. 확인하지 못한 것은 "미확인"이라고 적어라.

# 감사 대상: qa33 / E35 사전 등록 (아직 아무것도 학습하지 않음)
- 사용자 결정(원문은 `in/log_prereg_qa33_draft.md` §1): 대기 결정 여섯 항목 모두 진행. 이 batch는 재학습 네 부분이다.
  - (A) Hippocampus 반복 T_h 1 / 2: F(pop LIF (나) memd query) · D(Spikformer(DE)), MIT-BIH + SHD.
  - (B) SHD relative position bias on F / D.
  - (C) SHD causal attention mask F / D (Codex BP C-ii).
  - (K) MIT-BIH K_m / K_ms (= qa32를 MIT-BIH에서).
  - 74 run = gate 4 + 본 70.
- base commit e6169f471 (qa32 결과). 학습 code 변경은 `in/diff_train_vs_e6169f471.patch` 하나다. 전체 file은 `train_shd_qa30.py`, `run_shd_qa30.sh`, `run_mitbih4.sh`, `layers.py`(SSA_rel_scl._band, 230행 부근), `model_py_lines1440-1560.txt`.
- 판정 · 점검 file: `qa33_reg.py`, `summarize_qa33_shd.py`, `summarize_qa33_mitbih.py`, `summarize_qa33.py` (+ test 세 개와 그 출력), `make_qa33_manifest.py`, manifest 두 개, `qa33_driver.sh`, `check_qa33_cmd.sh` (+ 출력), `check_qa33_build.py` (+ 출력), smoke raw 두 개.
- 참고: qa32 사전 등록 · 결과 log (`log_qa32_prereg_0537.md`, `log_qa32_results_0712.md`), qa32 SHD judge (`summarize_qa32_shd.py`), 오늘의 contribution 감사 BU (`out_BU_contribution.md`, 특히 Q4 해석표), 사전 예상 (`predictions_qa33.md`, 10:55 작성, code 변경 전).

# 질문
Q1. 학습 code가 맞는가?
- causal mask: `_band(attn_window = -1)`가 대각 포함 j ≤ i인지, bias 뒤 곱인지, Fc · Dc의 training과 eval 모두에 적용되는지 확인하라.
- T_h 1 / 2: runner의 문자열 치환이 안전한지(`--hippo_T 4` 치환), T_h에 따라 달라지는 buffer · 연산이 의도대로인지 확인하라.
- `_nkm` / `_nkms` 해석을 확인하라.
- check_model · tag 규칙을 확인하라.
- 기본 경로가 그대로라는 근거(b1, k0b, k0c)가 충분한가?

Q2. 점검이 fail-open인 곳은 없는가?
- 명령 점검, build 점검, judge를 보라: 행 점검, 저장 행 hash, manifest, KEYSIG, weight 목록 232, 등록 판독 조건.
- driver를 보라: STOP 조건, R20 / R16 규칙, DATA 고정, gate, .pyc(qa32의 STOP 원인)를 막는지.
- 구체적인 실패 시나리오를 함께 적어라.

Q3. 등록 비교와 label이 질문에 맞고 과장이 없는가?
- rep_label, th1 / th2_cost_label(qa32 비용 규칙의 역할 교환이 맞는지), split_label(BU P2-6 경고를 반영함), bias_label, causal_label, MIT-BIH cost / key / reference_label, joint를 보라.
- BU Q4 해석표와 어긋나는 곳, 빠진 비교, 모순되는 문구가 있는가?
- 동등성 기준은 등록하지 않았다. 이를 지키는 문구인가?

Q4. 혼입 요인과 한계(초안 §10)에 빠진 것이 있는가? 특히 다음을 보라.
- T_h 감소의 BN · 발화 · gradient 효과.
- causal mask의 합산 항 수 · 위치 단서 · 연산 수.
- bias의 value 혼합 경로.
- MIT-BIH K의 MAC 구조.
- 저장 비교 행의 batch 차이.

Q5. 사전 예상과 채점 규칙이 등록 시점 · 내용 면에서 적절한가? 기록된 시각과 순서가 일관된가?

Q6. 문제 목록을 P1 / P2 / P3로 나눠라.
- P1 = 결론 · 판정을 바꾸거나 fail-open, P2 = 고쳐야 할 문구 · 점검, P3 = 기록 정합성.
- 각 항목에 고칠 방법을 구체적으로 적어라.

첫 줄에 판정을 하나만 적어라: "승인" / "수정 후 승인" / "거절".
