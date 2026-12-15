# 결과 감사 — X (qa17: E18 task 교체 첫 관문 ETTh2 bounded attention, P32 / S32 ETT · MIT-BIH)

당신은 이 연구의 감사 에이전트입니다. **읽기 전용**으로 일합니다. 파일을 만들거나 고치지 말고, `NSMT/docs/ASSESMENT.md`에 덧붙이지 마십시오. 학습과 checkpoint 추론은 하지 않습니다. 답은 한국어로 쓰고, 논문 용어와 주장 문장은 영어로 씁니다. 내부 약어는 처음 나올 때 풀어 주십시오.

**내 해석에 동의하지 않는 곳을 먼저 적어 주십시오.** 내 결론을 확인해 달라는 요청이 아닙니다.

## 0. 자료

모두 `/home/yschoi/codex_audit_qa16_20261215/X/files/`에 있습니다.

**기록**
- `entry_prereg.md`: 사전 등록 항목 사본(2026-12-16 01:17, commit 713b3c335, tag `exp/nsmt-flif-neo-20261216-qa17-prereg`).
  - 질문과 설계는 1–2절, 판정 규칙은 3절, 사전 예상은 4절, 한계는 8절입니다.
  - 당신의 계획 감사 W(`out_plan_W.md`)를 반영한 판본입니다.
- `entry_results_draft.md`: **감사 대상인 내 결과 기록 초안**입니다.
  - 0절 나쁜 소식, 3–5절 표와 label, 6절 예상 채점, 8절 해석, 9절 한계, 10절 다음 제안.

**판정기와 그 출력**
- `summarize_qa17.py`: 판정기.
- `flif-v1-qa17-summary.md`, `flif-v1-qa17-decision.json`: 판정기 출력입니다(경로는 local 경로).
- `qa17_config_manifest.json`: 29 cell의 등록 config.

**RESULT 줄 원본**
- `raw_ett-qa17-repro.txt`, `raw_mitbih-qa17-repro.txt`: 재현 gate.
- `raw_ett-qa17e18.txt`: E18, 30 run.
- `raw_ett-qa17p32.txt`: P32 ETT, 30 run.
- `raw_mitbih-qa17v.txt`: MIT-BIH, 6 token, bias 끔, 3 run.
- `raw_mitbih-qa17vb.txt`: MIT-BIH, bias 켬, 12 run.

**실행 기록과 재계산**
- `pool_log.txt`: pool log 전체(precheck, gate, 단계 시작과 끝, partial 점검, ALL DONE).
- `recompute_qa17.py`, `recompute_qa17.txt`: 판정기를 import하지 않는 내 parser와 행 선택으로 다시 계산하고 decision json과 대조한 것입니다.
  - 출력은 "비교 34개, 숫자 295개, 판독 79개 모두 같음"입니다.

**당신의 이전 답**
- `out_story_S.md`: contribution 세 축.
- `out_plan_W.md`: 이번 계획 감사.

**저장된 비교 행과 저장소**
- 저장소: `/dev/shm/claude_scratch_29521dc8/wt-dev13`. 713b3c335에서 만든 detached worktree이고, 결과 사본은 아직 commit 전입니다.
- ETT P8:
  - pop LIF (나): `NSMT/nsmt_flif_v1/forecasting/results/flif-v1-ett-hdrop0.1h96/raw.txt`(H96), `flif-v1-ett-hdrop0.1/raw.txt`(H720).
  - Spikformer(DE): `flif-v1-ett-hd01-wo96/raw.txt`.
- MIT-BIH 11 token, bias 끔, VAL=1: `NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-tok/raw.txt`.
- 이 행 선택이 등록(entry_prereg 2절의 "저장 비교 행")과 맞는지 직접 보십시오.

## 1. 실험 요약 (용어)

**E18 설정**
- ETTh2 H96(예측 길이 96). 입력 336 = prefix 240 + 최근 96.
- patch 8 / stride 4 → 최근 24 token, prefix 59 token.
- attention의 relative position bias 켬.
- 정규화:
  - 최근 구간 평균과 표준편차로 정규화합니다.
  - prefix는 ±√95로 자릅니다(W P1-1).
  - Neocortex BN 통계는 최근 token에서만 냅니다(TailStatBN).

**E18 조건**
- D24: Spikformer(DE), 최근 24 token만.
- D83: Spikformer(DE), attention이 83 token 전부를 보고 head는 마지막 24 token.
- F: pop LIF (나). Neocortex(population LIF)가 prefix 59 step을 먼저 돌고, 최근 24 step의 reset 전 membrane을 attention query로 씁니다. attention은 최근 24 token만 봅니다.
- FR: F와 같되, 경계에서 Neocortex state를 0으로 reset합니다(prefix를 읽지 않음).
- L / LR: late additive fusion(query는 현재 token 입력 전류, Neocortex state는 output projection 앞에서 더함). L은 prefix를 읽고 LR은 읽지 않습니다.
- M: 기억 없음(token마다 state 0).
- P: M + 학습 절대 위치 table [24, 1, 1, 64].
- FC: prefix 내용을 0으로 바꾼 F.
- FS: prefix token 순서를 섞은 F.

**E18 규칙**
- seed마다 r = MSE_A / MSE_B − 1, R = 그 평균입니다.
- better = R ≤ −1 %이고 3 / 3, worse = R ≥ +1 %이고 3 / 3입니다.
- 채택 기준 = MSE와 MAE가 각각 0.001 이상 개선되고, energy(syops 평균의 비)가 1.5배 이하입니다.
- history utility(HU)는 F − FR, F − P, F − FC 세 비교가 모두 better여야 통과입니다.

**P32 / S32 (겹치지 않는 patch 32 / stride 32)**
- ETT: ETTh2 / ETTm2 × H96 / H720 × 3 seed = 12쌍.
  - token 4개이고, 넷째 token은 마지막 sample을 복사한 padding입니다.
  - 기준 P8 / S4 = 24 token과 비교합니다.
  - 규칙: better = R ≤ −1 %이고 8 / 12 이상 낮음. 효율 기준 = R ≤ +0.5 %, 12쌍 중 8쌍 이상이 r ≤ +1 %, energy ≤ 0.70배.
- MIT-BIH validation 단계(VAL=1; 마지막 epoch validation macro-F1, 3 seed): 6 token 대 11 token.
  - energy는 test file 입력에서 잰 syops입니다(등록한 혼합 판정).
  - 규칙: better = 평균 ≥ +0.5 %p이고 2 / 3 이상 양수.

## 2. 핵심 결과 (판정기 출력; 내 재계산과 같음)

**E18**

| 비교 | R | seed | 판정 | 비고 |
|---|---|---|---|---|
| A: D83 − D24 | −3.04 % | 3 / 3 | better | energy 2.415배, 채택 below |
| HU: F − FR | +2.19 % | 0 / 3 | worse | |
| HU: F − P | +2.01 % | 0 / 3 | worse | |
| HU: F − FC | +0.07 % | 2 / 3 | no clear difference | |
| F − L | +1.41 % | | no clear difference | |
| FC − FR (보고) | +2.13 % | 0 / 3 | worse | |
| F − D24 | +2.55 % | | worse | |
| F − D83 | +5.77 % | | worse | |

- label: "stage A passed … but history utility failed … -> (라)"

**P32 ETT**
- C1 F32 − F8: R +0.12 %, energy 0.208배, 효율 met.
- C2 D32 − D8: R +0.33 %, r ≤ +1 %인 쌍 7 / 12, 효율 not met.
- C3 F32 − D32: R +0.08 %.

**MIT-BIH**
- E1 F 6 − 11 token, bias 끔: +0.62 %p(+0.87 / +0.26 / +0.72), better, energy 0.536배.
- E2 bias 켬: +0.46 %p, no clear difference, 효율 met.
- E3 F − D, 6 token, bias 켬: +0.07 %p.
- E4 D 6 − 11 token, bias 켬: +0.37 %p.

## 3. 요청

아래 항목마다 판정해 주십시오: 동의 / 고쳐야 함 / 틀림.
- 고쳐야 하면 고칠 문장을 주십시오.
- 우선순위를 붙여 주십시오: P1 = 결론이 바뀜, P2 = 표현이나 범위, P3 = 작은 것.

**1. 수치와 판정 검증**
- raw 줄에서 직접 다시 계산해 주십시오. 판정기와 내 재계산을 믿지 마십시오.
- 최소한 다음을 계산해 주십시오:
  - E18: A, HU 셋, F − L, FC − FR, F − D24.
  - P32: C1–C3, 각각의 효율 기준 세 조건.
  - MIT-BIH: E1–E4.
- 저장 비교 행 선택(suite, condition, seed, sha, 열)이 등록과 맞는지 보십시오.
- 재현 gate의 범위(time_s / sha / dir 말고 모든 field의 문자열 비교)를 내가 과하게 쓰지 않았는지 보십시오.
- "최근 평균 예측으로 무너진 run 없음"이 등록한 recipe 실패 규칙대로 확인되었는지 보십시오.

**2. 0절 나쁜 소식의 순서와 크기**
- 빠진 나쁜 소식이 있습니까?
- 너무 세게 또는 약하게 쓴 것이 있습니까?
- 특히 다음 둘이 3 seed 판정에서 정당합니까?
  - "Neocortex state로 prefix를 들고 오는 것은 읽지 않는 것보다 나빴다"
  - "F는 평범한 Spikformer(DE)보다도 뚜렷하게 나쁘다"

**3. 8절 해석과 탐색 읽기**
- **FC − FR 읽기:** worse(+2.13 %)와 F − FC(+0.07 %)를 함께 보고 "손해는 prefix 내용보다 Neocortex가 prefix 구간을 먼저 도는 것과 함께 간다"고 쓴 것이 정당합니까? 대안 설명 중 적어야 할 것이 있습니까? 예를 들면:
  - TailStatBN: 최근 token BN 통계와 prefix 구간의 입력 분포가 다릅니다.
  - neuron이 83 step용으로 만들어집니다.
  - 학습 시간이 깁니다.
  - 일찍 멈추는 선택 변동이 있습니다.
  - 0 prefix가 정규화 뒤에 실제로는 "최근 평균값 상수"가 되어 분포 밖 입력이 됩니다.
- **late fusion 읽기:** "late fusion에서는 prefix의 손해가 작아 보인다"(L − LR +0.49 % 대 F − FR +2.19 %, 차이의 차이는 시험하지 않음)를 써도 됩니까?
- **best epoch:** D83을 빼면 best epoch가 1–5번에 몰려 있습니다. 이것이 판정 해석에 어떤 단서를 붙여야 합니까?
- **'말하지 않는 것' 목록:** 빠진 것이 있습니까?
- **rho_neo 보고:** prefix 59 step이 포함되는데, 그 사실을 적은 방식이 충분합니까?

**4. contribution에 주는 뜻 (8절 끝과 10절)**
- 사용자는 12-15에 "제안한 contribution에서 분명한 novelty가 안 느껴진다"고 했습니다.
- E18은 그 novelty 후보("neuron state가 attention 창 밖의 과거를 들고 와 attention이 query로 직접 읽는다")를 지지하지 않았습니다.
- 등록 label이 가리키는 다음 단계는 (라)(주장 문장 다시 잡기)입니다. 다음을 주십시오:
  - (a) 지금까지의 결과(qa13–qa17, 당신의 S 답의 세 축)를 정직하게 다 넣고도 쓸 수 있는 가장 강한 contribution 문장들(영어, 2–4개).
  - (b) 이제 쓰면 안 되는 문장.
  - (c) (라)에서 PAPER_DRAFT의 C1(time-as-token spiking memory), C5(pre-reset membrane query), C6(효율) 문장을 어떻게 바꾸는 것이 맞는지.
- P32 ETT 효율 label과 MIT-BIH 6 token 결과(validation 단계)가 contribution ③(효율 축)에 무엇을 더하고 무엇을 더하지 않는지 적어 주십시오. 다음을 고려해 주십시오:
  - head 크기가 함께 줄었습니다.
  - 넷째 token이 padding입니다.
  - validation 단계입니다.
  - test F1 열을 본 뒤라 맹검이 아닙니다.

**5. 6절 예상 채점**
- 등록한 채점 단위(평균 구간, seed 방향, 판정, label)대로 채점했는지 보십시오.
- 내가 유리하게 채점한 칸이 있는지 보십시오. 예를 들면:
  - F − M seed 방향은 "예상 안 함"으로 셌습니다.
  - L3 / L4는 둘 중 하나라도 틀리면 ✗로 셌습니다.

**6. 9절 한계와 10절 다음 제안**
- 빠진 한계가 있습니까?
- "MIT-BIH VAL=0 5 seed 확인"과 "ETT P32를 효율 설정 후보로"가 등록과 지금까지의 사용자 결정(사용자 순서: "(가) → task 교체 → (라)")에 맞는 제안입니까?
- E18 실패 뒤에 task를 한 번 더 바꾸는 것을 내가 제안하지 않은 것이 등록 규칙과 맞습니까?

마지막에 전체 판정을 한 줄로 주십시오: "그대로 사용" / "고친 뒤 사용" / "다시 해야 함".
