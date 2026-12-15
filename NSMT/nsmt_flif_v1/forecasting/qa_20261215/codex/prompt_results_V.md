# 결과 감사 — V (qa16, MIT-BIH: direct membrane query 대 late additive fusion, 기억 없음 대조, position-only 대조)

당신은 이 연구의 감사 에이전트입니다. **읽기 전용**으로 일합니다. 파일을 만들거나 고치지 말고, `NSMT/docs/ASSESMENT.md`에 덧붙이지 마십시오. 학습과 checkpoint 추론은 하지 않습니다. 답은 한국어로, 논문 용어와 주장 문장은 영어로 씁니다. 내부 약어는 처음에 풀어 주십시오. **내 해석에 동의하지 않는 곳을 먼저 적어 주십시오.** 내 결론을 확인해 달라는 요청이 아닙니다.

## 0. 자료 (모두 `/home/yschoi/codex_audit_qa16_20261215/V/files/`)
- `entry_prereg.md`: 사전 등록 항목 사본(2026-12-15 20:46, commit f96bcf639, tag `exp/nsmt-flif-neo-20261215-qa16-prereg`). 규칙은 3절, 사전 예상과 채점 방법은 4절, 한계는 8절. 이 등록은 당신의 계획 감사 U를 반영한 판본입니다.
- `entry_results_draft.md`: **감사 대상인 내 결과 기록 초안**(0절 나쁜 소식, 2절 표, 3절 label, 4절 읽기와 사후 관찰, 5절 예상 채점, 7절 한계).
- `flif-v1-qa16-summary.md`, `flif-v1-qa16-decision.json`: 등록된 판정기 `summarize_qa16.py`의 출력(decision json의 weight 경로는 local 경로).
- `raw_qa16-repro.txt`, `raw_qa16-repro1.txt`(재현 gate), `raw_qa16t.txt`(bias 끔 새 15 run), `raw_qa16tb.txt`(bias 켬 새 15 run): RESULT 줄 원본.
- `pool_log.txt`: pool log 전체(precheck, gate, 단계 시작 / 끝, ALL DONE).
- `recompute_qa16.py`, `recompute_qa16.txt`: 내가 판정기와 다른 parser와 행 선택으로 다시 계산하고 decision json과 대조한 것(230개 값, 18개 읽기 모두 같다고 출력).
- `summarize_qa16.py`: 판정기.
- `out_story_S.md`(contribution 세 축, 당신의 S 답), `out_design_T.md`(task 교체와 P32 / S32, 당신의 T 답).
- 저장된 비교 행(F, M, U, D; seed 42 / 7 / 2026은 여러 commit, 123 / 1024는 qa15)은 저장소의 `NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-{rd,ctl,nqu,r1,pe1,pe1sf,qa15t,qa15tb}/raw.txt`에 있습니다. 저장소: `/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning`(main checkout은 9cea663ae; f96bcf639는 Git object로 읽을 수 있음).

## 1. 실험 요약 (용어)
- F = 기준 model(pop LIF (나)): Neocortex population LIF가 token마다 한 step, 마지막 layer의 reset 전 membrane을 BatchNorm(q_bn)만 거쳐 attention query로 씀(direct membrane query). MIT-BIH token 11개.
- L = late additive fusion: query = q_bn(u0)(현재 token의 입력 전류), 같은 Neocortex state를 BatchNorm(lf_bn) 뒤 output projection neuron 앞에서 더함. LM = L의 기억 없음판.
- M = 기억 없음(token마다 state 0에서 한 step), U = Neocortex 제거(q = q_bn(u0)), D = Spikformer(DE).
- P = position-only: 기억 없음 membrane에 학습 절대 위치 table([11, 1, 1, 384], 0에서 시작)을 더해 q_bn에 넣음.
- bias = attention의 학습되는 relative position bias. 0 = 끔, 1 = 켬.
- 규칙(등록): 뚜렷한 차이 = |평균| ≥ 0.5 %p이고 5개 중 4개 seed가 같은 방향. 채택 기준 = 평균 ≥ +0.1 %p이고 syops energy ≤ 1.5배. 읽기: shown / bar only / not shown / reversed. 상호작용도 같은 규칙.

## 2. 핵심 결과 (판정기 출력; 내 재계산과 같음)
- G1 F − L: bias 끔 +0.044(3 / 5), 켬 −0.107(3 / 5). 둘 다 not shown. coupling label "no clear difference … (both settings)".
- P1 F − P: 끔 −0.252(F가 높은 seed 1 / 5), 켬 −0.270(1 / 5). 둘 다 not shown(reversed 아님).
- P2 P − M: 끔 +0.533(5 / 5) shown, 켬 +0.135(5 / 5) bar only.
- F − M: 끔 +0.281 bar only, 켬 −0.135 not shown(저장 행으로 이미 정해짐).
- F − U: 끔 +0.537 shown, 켬 −0.002 not shown. L − U 끔 +0.493 bar only.
- 기준: bias 끔 F − D +0.555, L − D +0.511, P − D +0.807 모두 shown. bias 켬 −0.398 / −0.291 / −0.128 모두 not shown.
- bias 효과(켬 − 끔): F +0.060, L +0.211, LM +0.344, P +0.078, M +0.477, U +0.599(U만 shown).
- 상호작용 4개 모두 no clear interaction.

## 3. 요청
아래를 각각 판정하고(동의 / 고쳐야 함 / 틀림), 고쳐야 하면 고칠 문장을 주십시오. 우선순위(P1 = 결론이 바뀜, P2 = 표현이나 범위, P3 = 작은 것)를 붙여 주십시오.

1. **수치 · 판정 검증.** raw 줄에서 직접(판정기와 내 재계산을 믿지 말고) 최소한 G1, P1, P2, F − U, 기준 P − D(두 bias), bias 효과 P와 M을 다시 계산해 주십시오. 저장 행 선택(seed 42 / 7 / 2026의 suite와 sha)이 등록과 맞는지도 보십시오. 재현 gate의 범위(39 field 문자열 비교)를 내가 과하게 쓰지 않았는지 보십시오.
2. **0절 나쁜 소식의 순서와 크기.** 빠진 나쁜 소식이 있습니까? 너무 세거나 약하게 쓴 것이 있습니까? 특히 "P가 F보다 평균이 높다"를 not shown인 비교에서 어떻게 써야 하는지.
3. **4절 읽기와 사후 관찰.**
   - "Neocortex 경로가 Neocortex 제거 대비 주는 이득은 학습 위치 vector를 더한 기억 없음 대조로 같은 만큼 이상 얻어진다"(P0 − U0 +0.790 대 F0 − U0 +0.537; 둘 다 사후 계산, P − U는 등록 비교가 아님)가 정당합니까?
   - bias 효과 차이(M − P +0.399, U − P +0.521, M − F +0.416, U − F +0.539; 사후)를 "carried state와 학습 위치 table이 bias와 일부 겹치는 정보를 준다는 해석과 맞는다"로 쓴 것이 과합니까? 다른 설명(예: P와 F가 bias 끔에서 이미 높아 천장에 가까움, BN 통계, 기억 없음 대조의 spike 소멸, P의 table이 현재 token 내용과 결합됨)을 적어야 합니까?
   - "이 과제에서 carried state의 정확도 이득은 학습 절대 위치 code로 대신할 수 있는 크기를 넘지 않는다"가 F − P not shown(평균은 음수)에서 정당한 문장입니까? 더 정확한 문장을 주십시오.
4. **contribution에 주는 뜻(4절 끝).** 당신의 S 답(세 축: ① direct pre-reset membrane-state querying, ② intrinsic within-window history representation, ③ decoupling sequence integration from repeated spike simulation)을 이 결과로 다시 보면 각 축의 방어 가능한 문장이 어떻게 바뀝니까? 축 ③(token별 4회 반복 대조 대비 bias 끔 +0.549 shown, syops −19.95 %)은 이 결과로 영향을 받습니까? 사용자는 "(3)이 약한 주장이니 모든 결과와 구조적 novelty를 짜내어 탄탄한 이야기를 달라"고 했습니다. 이번 결과를 정직하게 넣고도 쓸 수 있는 가장 강한 이야기와, 쓰면 안 되는 문장을 주십시오.
5. **다음 단계: task 교체.** 사용자가 정한 순서는 "(가) → 원래 contribution을 지지할 수 있는 dataset과 task로 교체 → (라) 주장 문장 재정의"입니다. 당신의 T 답의 후보 순위(1. ETTh2 / ETTm2 bounded-attention forecasting, 2. MIT-BIH record 단위 causal beat stream, 3. CinC 2017(사용자 11-04 결정 "보조 근거만"과 충돌), 4. UEA EigenWorms / SCP1, 5. MSL / SMAP contextual AD)가 이번 결과(학습 위치 table이 state 이상을 줌)로 바뀝니까? 새 task가 반드시 가져야 할 성질(예: 현재 token과 위치만으로 풀 수 없는 과제임을 보이는 사전 확인), 처음부터 넣어야 할 대조(position-only, late fusion, 기억 없음, 순서 섞기 등), 첫 관문의 판정 규칙과 run 수를 제안해 주십시오. 등록 후속 표의 갈래("새 task는 좁은 관문 한 번. 그것도 실패하면 (라)를 우선")와 맞춰 주십시오.
6. **5절 예상 채점.** 등록한 채점 방법대로 했는지, 채점 때 정한 해석("no clear difference"만 적은 칸은 5 seed 판정으로 채점)이 결과를 본 뒤 유리하게 바꾼 것인지 보십시오.
7. **7절 한계와 빠진 것.** 빠진 한계, 이 결과를 PAPER_DRAFT의 C1(time-as-token spiking memory), C5(pre-reset membrane query)에 넣을 때 써야 할 문장과 쓰면 안 되는 문장.

마지막에 전체 판정을 한 줄로: "그대로 사용" / "고친 뒤 사용" / "다시 해야 함".
