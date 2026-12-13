# 구현 감사 요청 (E): 학습 없는 분석 두 개 — 항목 2 `fillpos_eval.py`, 항목 4 `causal_eval.py`

너는 이 저장소의 감사 에이전트다. **읽기만 한다.** 파일을 만들거나 고치지 않는다. `NSMT/docs/ASSESMENT.md`에 아무것도 덧붙이지 않는다. 결과는 마지막 답(markdown, 한국어 문장 + 영어 paper 용어)으로만 낸다. 내부 약어(F/M/U/D, N-code 같은 것)는 쓰지 말고 풀어 쓴다. 내 설명을 그대로 믿지 말고 code를 직접 읽어 판단한다. 너는 이 두 분석의 설계 감사(B)를 했고, 직전 구현 감사(D)에서 P1 2개를 찾았다.

## 위치
- 기준 code: 이 checkout(`-C`로 준 원본 저장소), HEAD 6ea4f79c1 = 원격 `exp/nsmt-flif-neo`. 두 script가 import하는 `NSMT/nsmt_flif_v1/classification/cvp_eval.py`, `probe_mb.py`, `model.py`, `layers.py`, `neurons.py`, `load_model.py`, `NSMT/nsmt_flif_v1/classification/forecast_wrap.py`는 이 checkout에 있는 그대로다(바뀌지 않음).
- **감사 대상 (새 파일, 아직 저장소에 없음):** `/home/yschoi/codex_audit_qa13_20261213/E/`
  - `fillpos_eval.py` (항목 2), `causal_eval.py` (항목 4). 실제 위치는 `NSMT/nsmt_flif_v1/classification/`이다(import 경로는 그 위치 기준으로 읽을 것).
  - `smoke/`: smoke 출력 4개 (fillpos MIT-BIH seed 42 / ETT ETTh1 seed 42, causal MIT-BIH seed 42 512 beat / ETT ETTh1 seed 42 512 window). smoke의 causal은 sample 수만 줄였고 나머지(모든 family, source, 영향 행렬, 학습 전 network)는 그대로 돈다.
- 설계 감사 B의 결과와 prompt: `NSMT/nsmt_flif_v1/forecasting/qa_20261213/codex/out_design_B.md`, `prompt_design_B.md`; 공통 배경 `common.md`(같은 폴더).
- 기존 기록: `docs/MODI_PROJECT_LOG.md`의 2026-12-12 01:24 항목(fabk 결과: fill model의 위치 해독 0.727 → 0.505, 위치 분산 몫 0.076 → 0.015)과 2026-12-13 16:04 두 항목(qa13 사전 등록과 항목 3 기록; 7절이 이 학습 없는 평가를 "구현, 점검, Codex 감사 뒤 따로 사전 등록"한다고 적음).

## 내 설명 (code로 확인할 것)
### 항목 2 `fillpos_eval.py` — fill model에서 위치 구조가 줄어든 이유
- model: base = pop LIF (나) `rd_pop_lif_memd`, fill = 같은 것 + 첫 token으로 branch 채우기(`neo_init first`). 저장 checkpoint만 쓴다(MIT-BIH seed 42 / 7 / 2026, 판정; ETT 4 dataset × 3 seed, 보고만). sample은 `cvp_eval.py`와 같다(fit = training sample, score = test에서 고르게 뽑은 sample). BatchNorm은 checkpoint 통계로 eval mode.
- A 단계별 측정: raw token, Neocortex population neuron마다(embedding neuron, 각 층) 입력 전류, branch 4개(갱신 뒤), soma drive Σ w_k b_k, reset 전 soma membrane, spike; 마지막 출력 memd(q_bn 입력)와 query(q_bn 출력). 각 지점에서 V_pos, V_within, share, norm, 위치 해독(`cvp_eval.pos_accuracy`). raw token의 all-zero 비율(위치별).
- B 2 × 2 초기값 교환: weight {base, fill} × 초기화 {zero, first}; 모든 Neocortex population neuron의 `init_first` flag를 직접 바꾸고 확인.
- C 재생: (weight, zero) network 실행에서 기록한 각 neuron의 입력 전류를 그 neuron 하나에 zero / first로 다시 넣어 b_first − b_zero = a_k^(t+1) c_0 를 점검하고, 초기 항을 c_0의 population 평균(공통 감쇠 profile)과 sample별 편차로 나눠 V_pos / V_within을 잼.
- D 첫 token 잔류: embedding neuron의 token-0 입력 전류를 위치 t의 memd에서 ridge로 읽은 R² (t마다 probe 하나).
- 판정 F1 / F2 / F3과 gate는 docstring에 있다. gate: native base / fill memd의 share와 위치 해독이 저장된 cvp 행과 1e-6 안에서 같음, q_bn 입력 = memd(bitwise), 재생한 마지막 neuron membrane = memd, 재생 항등식, flag, 학습 sha, 모든 값 유한.
- smoke: 두 과제 모두 gate 통과(차이 0 또는 1.7e-18), 항등식 오차 1e-6 수준. MIT-BIH seed 42 memd: base/zero share 0.0732 위치 해독 0.7214; base/first 0.0565 / 0.4837; fill/zero 0.3945 / 0.7727; fill/first 0.0151 / 0.5118. (판정은 아직 하지 않았다.)

### 항목 4 `causal_eval.py` — Neocortex 출력에서 현재 token이 과거 token과 인과 관계에 있다고 말할 수 있는가 (너의 설계 B의 대표 실험)
- 국소 raw 구간 개입을 다시 patch로 만들어 **Neocortex에만** 넣는다(hippocampus 입력과 ETT의 window 정규화 통계는 recipient 자신의 것). 개입은 Neocortex 입력 공간에서의 더하기 변화 D로 표현한다(MIT-BIH: raw beat; ETT: 정규화된 window, GPU에서 Forecaster와 같은 연산으로 정규화한 뒤 D를 더함).
- MIT-BIH 구간 k = sample [16k, 16k+16) (patch 32 / stride 16 → 바뀌는 token S = {k−1, k}, r = k), k = 1..7. ETT 구간 k = step [4k, 4k+4) (patch 8 / stride 4), k = 4, 8, 12, 16, 20. family: bump(+ A σ sign_i sin² window; A ∈ {0.1, 0.3, 1.0}, MIT-BIH σ = fit beat의 표준편차, ETT σ = 1), donor(다른 beat의 같은 구간으로 crossfade, MIT-BIH만). 주 family = bump 0.3.
- R 표현: 위치마다 memd 변화 d_t / s_t(s_t = 위치 내 퍼짐), r 뒤 평균 = carried. 대조: no-op(bitwise 0), test-time memory off(r 뒤 변화 0이어야 하는 gate), 학습 전 network(같은 seed, BatchNorm 통계 재추정, MIT-BIH만), Neocortex token 하나 교체 영향 행렬(대각선 위 0, bitwise gate).
- P 예측(query 경로): 개입한 Neocortex를 끝까지 돌린 뒤 그 출력만 원래 hippocampus에 query로 준다. 조건: source 위치만 / r 뒤 위치만 / 모두 / 짝 대조(r 뒤 위치에 다른 sample이 같은 개입에서 만든 변화를 더함). 덧셈성(source + later = all) 보고.
- 판정 K1–K3(MIT-BIH, base, 3 seed, 주 family), K4 / K5 보고, ETT 보고만. 규칙은 docstring.
- gate: no-op 출력 = 원래 출력(bitwise), 자기 query를 준 출력 = 원래 출력(bitwise), 바뀐 token 집합 = S(앞 512 sample, bitwise), min(S) 앞 출력 불변, memory off에서 r 뒤 출력 불변, 영향 행렬 s 앞 출력 불변, 모든 값 유한.
- smoke MIT-BIH: σ 0.22514; gate 0; carried k = 1..7: 0.082 → 0.059; 학습 전 0.13 → 0.11; k = 1에서 later dz_rel 0.072, flip 0.0059, dmargin −0.025; 짝 대조 dz는 비슷(0.657 vs 0.654); 덧셈성 오차 ~1.4e-6. ETT: carried ~0.11–0.12, later dz_rel ~0.019, 덧셈성 ~1.5e-6.

### 실행 계획
- 감사 → 고침 → 사전 등록 log → commit / push → 분리된 worktree(그 commit)에서 실행. 결과 행의 `eval_sha`는 그 commit. MIT-BIH 3 key, ETT 12 key, shard로 나눠 GPU에서 학습 pool 옆에 돌림(최대 GPU memory 0.3–3.9 GB).

## 확인해 줄 것 (우선순위 순)
1. **측정이 설계 B와 맞는가, 측정 대상이 맞는가.** 특히: (a) fill의 의미(모든 Neocortex population neuron, hippocampus 제외)를 flag로 정확히 재현하는가; `init_first`의 실제 구현(`neurons.py`)과 재생 `replay()`의 `aux['state']`, `aux['analog']`(reset 전 membrane이 맞는가), spike; (b) capture의 hook이 측정 값을 바꾸지 않는가(q_bn forward hook이 None을 돌려줌), q_bn이 forward마다 여러 번 불릴 때의 처리; (c) ETT의 channel 접기 순서와 `given` query 색인(`O[s*per:(s+bs)*per]`), 짝 대조의 donor 색인(`seq_md`), ETT donor 규칙(원래 window 번호가 seq_len + pred_len 이상 떨어짐); (d) 개입이 정말 S 밖 token을 바꾸지 않는가, ETT 정규화 통계를 recipient 것으로 고정했는가.
2. **gate가 공허하지 않은가.** 각 gate가 실제로 틀린 경우를 잡는지(예: no-op gate가 같은 tensor를 자기와 비교하는 것은 아닌지, memory-off gate가 진짜 memory off 경로를 쓰는지, 저장 cvp 행 대조가 같은 sample을 쓰는지, `tok_set`이 앞 512 sample만 보는 한계).
3. **판정 규칙이 docstring대로이고 fail-closed인가.** F1 / F2 / F3(문턱, 부호 개수, label 표), K1–K3(특히 K2의 "flip > 0"이 너무 쉽게 통과하지 않는지, K3의 margin 방향 해석), 빠진 행 / 중복 / 다른 sha / NaN 처리, ETT가 판정 없이 보고만 되는가.
4. **해석의 한계:** 각 판정이 통과 / 실패할 때 쓸 수 있는 주장과 없는 주장. 특히 K1(학습 전 network도 carried가 큼 — smoke에서 학습 전이 더 큼), K2 / K3(activation splicing의 부자연스러움, 덧셈성), F2(분모 / 분자), F1(교환 칸은 학습 때 보지 않은 분포).
5. 그 밖의 결함(숫자 정밀도, 메모리, 재현성: 난수 seed 고정, 정렬 순서).

## 답의 형식
- 맨 앞에 판정 한 줄(항목 2 / 항목 4 각각: 승인 / 수정 후 승인 / 다시 설계).
- 결함 표: 우선순위(P1 = 실행 전 반드시 고침, P2 = 고치는 것이 좋음, P3 = 기록), 파일:줄, 무엇이 틀렸는가, 어떻게 고치는가.
- 각 판정(F1–F3, K1–K5)에 대해 "통과하면 쓸 수 있는 주장 / 쓸 수 없는 주장" 표.
- 실행하지 않은 것은 "not run"이라고 적는다.
