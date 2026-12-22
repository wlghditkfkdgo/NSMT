# Codex 결과 감사 BG — qa26 (E26) 등록 실행 결과

너는 이 프로젝트의 결과 감사자다. 결과 숫자, 판정, 그리고 내(coordinator) 읽기 초안을 독립적으로 검증해 달라. **`NSMT/docs/ASSESMENT.md`에 append 금지.** 어떤 file도 고치지 말고 읽기만 한다. 답은 한국어로 쓰고, paper 용어는 영어로 둔다.

## 무엇이 돌았나
- 사전 등록: `prereg_entry_qa26.md`(log 2026-12-23 01:46 항목 전문). 등록 commit 31639178c = tag `exp/nsmt-flif-neo-20261223-qa26-prereg`. 판정 규칙 §3, 예상 §4(가 / 나), 허용 · 금지 §1, 한계 §9.
- 등록 실행: tag에 고정한 전용 worktree(추적 file 변경 0, 결과 folder와 dataset symlink만 untracked)에서 `GPU=1 NPROC=3 bash nsmt_flif_v1/classification/scripts/qa26_driver.sh`. 01:48:21 시작, 02:47:19 끝, driver rc 0, "pool done … failed 0". driver 출력 `driver.out`, process별 console `results/flif-v1-qa26-*.console`, pool log `results/flif-v1-qa26-pool.log`.
- 결과 사본 `results/`: A row 9개(`flif-v1-ett-qa26e18/A_shard0of1.jsonl`), B row 22개(`flif-v1-qa26br-shards/B_shard{0,1}of2.jsonl`), 판정 `flif-v1-qa26/flif-v1-qa26-decision.json`. FAILED 진단 file 없음.
- code 사본 `code/`: 등록 tag의 file과 같다(`git diff 31639178c -- classification` 빈 출력). manifest sha256 b962f4c2… = 등록 값.
- 저장 비교 `stored/flif-v1-qa17-decision.json`: qa17 E18의 F − FR, F − FC seed별 r(탐색 비교에만 씀).
- 내 독립 재계산: `recompute_qa26.py`(등록 §3 규칙만 보고 작성, 판정기 code를 읽지 않음)와 `recompute_qa26.out`. 956개 비교에서 판정기와 불일치 0개.
- 공개: 판정기 실행 전에는 조건 지표를 열지 않았다. 판정기가 끝난 뒤 decision json과 row를 열었다. smoke v1 file은 여전히 열지 않았다.

## 내 읽기 초안 (감사 대상)

**0. 먼저 나쁜 결과 / 틀린 예상**
- (가) 예상이 크게 틀렸다. 나는 "Rds · Rd는 오차를 키운다(worse, R +0.5 … +6 %)"고 예상했다. 실제로는 오차가 줄었다: Rd R −5.334 % (−6.44 / −5.62 / −3.94), Rds −4.815 % (−6.10 / −5.00 / −3.35), blank −3.887 %, 모두 3 / 3 seed에서 "better"다. shuffle도 −1.324 % "better"다(예상 ncd).
- (나) 예상 중 MIT B3(RMS 맞춤)는 "no clear difference"라고 했으나 두 bias 설정 모두 shown(반대 방향)이다. gain label 3개도 모두 틀렸다.
- 채점(§4 채점 단위 그대로, 보류 0):
  - (가) 판정 6 / 15 (A MSE 2 / 6: Rs · donor만 맞음; B2 MIT 0 / 2; B4 MIT 0 / 2; B2 ETT 1 / 1; B4 ETT 0 / 1; carryall 3 / 3). label 1 / 3(donor만). 단계 1 / 1(donor Q reached). 평균 구간 9 / 17(맞음: Rs, donor, donor Q, B2 MIT 끔 · 켬 < 0, B2 ETT, carryall 셋; 틀림: Rds, Rd, blank, shuffle, Rd − Rs, B4 MIT 둘, B4 ETT). seed 방향 3 / 7(맞음: donor Q, carryall MIT 끔 5 / 5 · 켬 5 / 5; 틀림: Rds 0 / 3 양수, Rd 0 / 3, Rd − Rs 0 / 3, carryall ETT 11 / 12 — ETTm1 H720 seed 2026이 −0.749 %).
  - (나) 판정 3 / 6(B1 MIT 둘, B3 ETT), label 0 / 3, 평균 구간 3 / 6, seed 방향 2 / 2.
  - Rd − Rs는 "(보고)" 행이지만 표에 구간과 방향이 있어서 평균 · 방향 채점에 넣었다.

**1. A (E18 고정 weight, F 주 판정)**
- Rd better / label "the forecast changed and the error fell: the learned prefix state / content may interfere"; Rs −0.509 ncd / label "access without a clear MSE effect"; Rds better / 같은 label, FR 표 줄 "in this F the boundary state may have increased the error"; blank better; donor −0.240 ncd (+0.02 / −0.93 / +0.19) / label access; shuffle better. 네 단계 Q · S · Z · P는 모든 조건에서 reached.
- donor의 query 변화(1.46–1.47)가 모든 조건 중 가장 크지만 MSE 차이는 뚜렷하지 않다.
- 보고: `Rd_naive` +0.436 % (Q 변화 0.10–0.11); Rd − Rs −5.97 / −5.11 / −3.40.
- 발화율 · query 크기(subset 아님, whole test의 최근 token 발화율, seed 평균): orig 6.03 % / 14.43 %(Neocortex neuron 2개). Rd 0.96 / 2.71, Rds 0.80 / 2.17, blank 0.83 / 4.65, donor0 5.67 / 14.10, shuf0 7.25 / 16.53, Rd_naive 6.59 / 15.39. query 크기 상대 변화 qnrel: Rd 0.349, Rds 0.357, blank 0.348, donor0 0.718, shuf0 0.335, Rs 0.046.
- 읽기: 이 고정 weight F에서 뒤 query는 prefix state를 읽고 예측도 바뀐다. 그러나 window 고유의 prefix 내용이 오차를 낮춘다는 신호는 없다. 다른 window의 prefix(donor)는 MSE 차이를 만들지 않았다. 경계 state 제거나 blank prefix는 3 / 3 seed에서 MSE를 3.9–5.3 % 낮췄다. 이 방향은 저장된 재학습 비교 F − FR +2.19 %(FR 우위)와 같다. 허용 문장: "In this fixed-weight E18 F, removing the boundary state lowered the test MSE (R −4.8 … −5.3 %, 3 / 3 seeds); the learned prefix state may have increased the error. A donor prefix changed the queries most but gave no clear MSE difference." 금지: prefix · 장기 기억이 일반적으로 해롭다; Neocortex memory가 해롭다; reset이 성능 개선 방법이다.
- "better"는 최근 발화율이 약 6배 떨어진 상태에서 나왔다(분포 이동). 기전은 식별하지 않았다.

**2. L · FC (보고만)**
- L의 Q · S · Z negligible은 구조적이다(L의 query는 u0에서만 나온다; Q 변화가 정확히 0.0). P만 reached다. MSE: Rd −1.30 ncd, Rs −0.25, Rds −1.12, blank −1.00 ncd, donor +2.00 worse(3 / 3), shuffle −1.50 better.
- FC(0 prefix로 학습): Rd +0.06, Rs +0.02, Rds +0.07, 모두 ncd. prefix 입력이 0이어도 Q는 reached(0.27–0.40)다.

**3. 탐색 비교 (등록 안 함; 저장된 qa17 seed별 r로 계산)**
- 고정 F + Rds vs 재학습 FR: −2.98 / −3.10 / −2.13 %(평균 −2.74). 고정 F + blank vs 재학습 FC: −3.30 / −5.23 / −2.96 %(평균 −3.83). 고정 F + Rd vs FR −3.27 %.
- 읽기: prefix와 함께 학습한 F weight에서 test 때 prefix state를 없애면, 관측 MSE가 prefix 없이 학습한 두 대조보다 낮았다. 등록하지 않은 비교이고, 검정이 없으며, test 시점 조작이라 방법 주장이 아니다. validation 선택은 prefix가 있는 상태로 했다. ETTh2 train–test 분포 이동(prefix state가 train에서 맞춰진 뒤 test에서 어긋남) 같은 설명을 배제하지 못한다.

**4. B (branch 분석)**
- MIT bias 끔: B1 −12.245(5 / 5) "fast branch"; B2 −4.936(5 / 5) "random single-branch removal > tau 32"; B3 +0.539(4 / 5, seed 42 −0.104) "slow branch (RMS-matched)"; B4 −6.607(5 / 5) "fast branch carry"; B5 +0.392 ncd(보고). gain label "direction reversed after RMS matching".
- MIT bias 켬: B1 −6.536, B2 −2.072, B3 +0.687(5 / 5), B4 −1.602, B5 +0.495 ncd. gain label "direction reversed after RMS matching".
- ETT: B1 −2.719(12 / 12) fast; B2 −0.904 ncd; B3 +0.080 ncd; B4 −1.467(12 / 12) fast carry; B5 +0.053. gain label "shown under full suppression, unclear after RMS matching (compatible with an effect of the removed signal size; cause not identified)".
- 구성상 주의: 66개 neuron 모두에서 τ32가 가장 약한 branch다(full · carry 비율 1.0). 그래서 mfull32 = full32이고, B3은 "τ32 전부 제거 vs τ4를 τ32 RMS만큼만 제거(비율 0.15–0.32)"다. τ4 / τ32 readout RMS 비는 MIT 3.3–4.8, ETT 3.1–6.5다.
- 조건별(보고): MIT 끔은 모든 조건 relies(full4 13.68 … full32 1.44; mfull4 0.90 … mfull32 1.44; carryall 38.23). MIT 켬은 mfull4 0.07, mfull8 0.40, mcarry4 0.08, mcarry8 0.30이 ncd, 나머지 relies, carryall 21.34. ETT는 full4 3.18, full8 1.55, carry4 1.89, carry8 1.19, rand 1.23–1.52, carryall 3.81(11 / 12)이 relies, 나머지 ncd.
- 읽기 허용 문장: "Under full readout suppression the fast branch (tau 4) mattered most (MIT-BIH −12.2 / −6.5 %p, ETT +2.7 % larger relative loss than tau 32). After matching the removed RMS, MIT-BIH showed the opposite order with a small margin (+0.54 / +0.69 %p), ETT no clear difference." 금지: 이질 τ 재학습의 필요성, 단일 τ의 열등성, 장기 기억의 필수성, "slow branch carries more information".
- 고정 weight 의존 vs 재학습: carryall 손해(MIT 38.2 / 21.3 %p, ETT +3.81 %)는 크다. 저장된 재학습 MIT F − M은 +0.281 / −0.135 %p다. 의존이지 필요가 아니다.

**5. weight 기술**
- soma weight 초기값은 모든 branch 0.5다. 학습 뒤 window gain 비중은 초기 비중에서 0.04 이내다(MIT 초기 0.378 / 0.304 / 0.201 / 0.116, 학습 neuron별 0.341–0.378 / 0.304–0.325 / 0.201–0.214 / 0.116–0.124; ETT 초기 0.305 / 0.293 / 0.240 / 0.163, 학습 0.306–0.327 / 0.293–0.295 / 0.227–0.239 / 0.150–0.162). weight 크기는 변했다(MIT 마지막 neuron w 평균 0.51–0.76). 음수 weight 비율은 ≤ 8.3 %다.
- 유효 kernel의 단일 지수 잔차 중앙값은 MIT 3.0–3.3 %, ETT 8.0–8.3 %, 적합 τ 6.6–7.5다. 초기 weight 값(3.29 % / 8.33 %)과 거의 같다.
- 읽기: fast branch가 window gain을 많이 차지하는 것은 고정 τ 구조와 같은 초기 weight에서 나온다. 학습이 branch 비중을 크게 바꾸지 않았다. branch → soma 선형 응답은 τ ≈ 7의 단일 지수에 가깝다. 이것은 neuron 전체의 기억 길이가 아니다(§1).

**6. contribution에 주는 함의 (결정은 사용자; 여기서는 근거만)**
- E18(긴 prefix + bounded attention)에서 prefix state의 오차 효용은 재학습(FR 우위)과 고정 weight(제거 시 개선) 양쪽에서 지지되지 않는다.
- multi-timescale branch에 대해 "학습이 시간척도를 골라 쓴다"는 문장은 근거가 약하다(비중 ≈ 초기, kernel ≈ 단일 지수).

## 확인해 달라
A. 숫자: row의 원 지표로부터 §3 판정 · label · 단계 · gain label · 조건별 의존을 직접 다시 계산해 decision json과 내 재계산과 대조하라. donor · shuffle은 draw 3개의 r 평균인지, 단계 값도 draw 평균인지(등록 text가 단계 값의 draw 처리를 정했는지) 보라. 판정기가 §3의 fail-closed 항목(manifest 재해시, eval sha, smoke · e2e, 중복 key, NaN, 출력 덮어쓰기 금지)을 실제로 검사했는지 `e18br_eval.py`로 확인하라. MIT df1_main의 부호(조건 − base)와 Δ(감소, 양수 = 나빠짐)의 변환, ETT Δ의 공통 base 정의도 보라.
B. 규칙 준수: 문턱 · 분모 · 보류 규칙이 등록 text와 같은가. 등록 뒤 바뀐 것이 있는가. 4 / 5 · 8 / 12 계산에서 0인 값 처리.
C. 내 읽기 0–6: 과잉 주장, 빠진 단서, 틀린 숫자, 틀린 예상 채점(특히 Rd − Rs를 채점에 넣은 것, carryall ETT 방향 11 / 12를 틀림으로 센 것, donor Q의 "≥ 1 %"를 평균 구간으로 센 것). 1의 허용 문장이 §1 금지("의존 ≠ 필요", 분포 이동)를 우회하는가. "better"를 "prefix state가 오차를 키웠을 수 있다"로 읽는 것이 발화율 붕괴(약 6배 감소)를 고려할 때 정당한가, 아니면 더 약하게 써야 하는가.
D. 3의 탐색 비교: 계산이 맞는가(F_c / FR = (1 + r_c)(1 + r_{F−FR})). 이 비교를 기록에 남겨도 되는가, 어떤 단서가 꼭 필요한가. validation에서 Rds를 재지 않은 것이 왜 중요한가.
E. 4의 B3 해석: τ32가 항상 가장 약해서 mfull32 = full32가 된 구성이 B3을 "같은 양 제거"의 공정한 비교로 만드는가. 실제 제거 RMS(조건별 `rec.removed_over_a`)가 학습 표본 기준 맞춤과 얼마나 다른지 row에서 확인하고, 보고에 꼭 적어야 할 숫자를 말해 달라. MIT 끔 B3 +0.539(문턱 0.5, seed 42 음수)의 취약성.
F. 5의 weight 기술 읽기가 숫자와 맞는가(`desc`, `desc_init`). "학습이 branch 비중을 크게 바꾸지 않았다"가 과잉인가.
G. paper에 쓸 수 있는 문장(한국어 + English 한 줄씩)과 쓰면 안 되는 문장. 현재 contribution(C1 / C5 / C7 등)의 evidence 등급을 바꿀 근거가 되는가.
H. 그 밖에 결과 기록 전에 고쳐야 할 것.

출력 형식: 판정("그대로 사용" / "수정 후 사용" / "사용 불가"), 그다음 P1 / P2 / P3 목록(각 항목에 근거 file:line 또는 숫자), 마지막에 A–H 요약.
