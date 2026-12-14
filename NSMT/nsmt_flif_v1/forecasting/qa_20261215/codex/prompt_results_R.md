# 결과 감사 + 설계 방향(요청 2) + contribution 논의 3차(요청 6) — R

당신은 이 연구의 감사 에이전트입니다. **읽기 전용**으로 일합니다. 파일을 만들거나 고치지 말고 `NSMT/docs/ASSESMENT.md`에 덧붙이지 마십시오. 학습과 checkpoint 추론은 하지 않습니다. 답은 한국어로, 논문 용어와 주장 문장은 영어로 씁니다. 내부 약어는 처음에 풀어 주십시오. 내 해석에 동의하지 않는 곳을 먼저 적어 주십시오(내 결론을 확인해 달라는 요청이 아닙니다).

## 0. 자료
- 저장소: `/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning` (checkout은 `1ac4b8a4b`; 사전 등록 commit `6de61f99b`는 Git object로 읽을 수 있음. 등록 항목은 `docs/MODI_PROJECT_LOG.md`의 `2026-12-15 01:41`, 아래 사본도 있음).
- 이번 실험(qa15, MIT-BIH, 재현 확인 7 run + 학습 93 run, 모두 종료, 실패 0)의 **글자 결과 사본** — 모두 `/home/yschoi/codex_audit_qa15_20261215/R/files/` 아래:
  - `flif-v1-qa15-summary.md` (등록된 판정 script의 출력), `flif-v1-qa15-decision.nohash.json` (판정 JSON; weight hash 목록만 뺀 사본)
  - `raw/flif-v1-mitbih-qa15{-repro,v,vb,t,tb}.raw.txt` (RESULT 줄 원본; v = validation 단계 bias 끔, vb = validation 단계 bias 켬, t = 저장 protocol bias 끔의 새 seed, tb = 저장 protocol bias 켬)
  - `summarize_qa15.py`, `test_summarize_qa15.py` (판정 code와 test), `flif-v1-qa15-pool.head.log` (pool log 앞부분: 재현 확인, 시작 / 종료 줄)
  - `recompute_qa15.py`, `recompute_qa15.out` (내가 판정 code와 별도 parser로 다시 계산한 것; 저장된 행의 선택만 판정 code의 hash 고정 선택을 씀)
  - `prereg_entry_20261215_0141.md` (사전 등록 항목 사본: 규칙 3절, 사전 예상 4절, 한계 8절)
- 저장된 비교 행(seed 42 / 7 / 2026)은 저장소의 `NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-{rd,ctl,nqu,kdabl,r1,pe1,pe1sf,tok}/raw.txt`.
- 이전 논의의 당신 답: `/home/yschoi/codex_audit_qa15_20261215/N/out_design_N.md`(설계), `O/out_contrib_O.md`, `Q/out_contrib_Q.md`(contribution 1 · 2차), `P/out_plan_P.md`(계획 감사).

## 1. 실험 요약 (용어)
- 기준 model = hippocampus spiking self-attention + token마다 한 step 도는 Neocortex population LIF, 마지막 layer의 reset 전 membrane을 BatchNorm만 거쳐 query로 사용. MIT-BIH 기준 설정은 patch 32 / stride 16 = token 11개, relative position bias 없음, token 평균 head.
- 대조: **기억 없음**(token마다 state 0에서 한 step), **순서 섞기**(Neocortex 입력 순서만 섞고 출력은 제자리로), **Neocortex 제거**(query = 입력 전류의 BatchNorm), **token별 4회 반복**(state 전달 없이 같은 token을 4 step), **Spikformer(DE)**.
- **bias** = attention의 학습되는 relative position bias(`--ssa_pe 1`).
- Part A(validation 단계: 학습 file의 80 %로 학습, 남긴 20 %의 macro-F1로 판정, seed 42 / 7 / 2026): token 끝점 24개(7, 15, …, 191)에서 token당 sample 수 8 / 16 / 32(이하 **c8 / c16 / c32**; c32는 왼쪽 24 sample replication padding, overlap 75 %), 저장된 11-token(**b11**), 46 끝점 8 sample(**p8**), 46 끝점 32 sample(**lp**)과 비교. c8 · c32에서는 bias 끔 / 켬 각각 전체 model · 기억 없음 · Neocortex 제거 · 순서 섞기 · Spikformer(DE).
- Part B(저장 protocol: 학습 file 전체로 30 epoch, test macro-F1, token 11개): seed 3개(저장) + 새 seed 123 / 1024 = 5 seed. bias 끔 / 켬 각각 전체 model과 다섯 대조.
- 판정 규칙(등록): "뚜렷한 차이" = |평균| ≥ 0.5 %p이고 같은 방향 seed가 3개 중 2개(5개 중 4개) 이상. "채택 기준" = 평균 ≥ +0.1 %p이고 syops energy ≤ 1.5배. 읽기: shown(뚜렷하게 better) / bar only(채택 기준만 통과) / not shown / reversed.

## 2. 결과 (내가 raw에서 다시 계산한 값; summary와 소수 둘째 자리까지 일치)

### Part B — token 11개, test macro-F1 %, 5 seed 평균 (괄호는 3 seed 평균)
| model | bias 끔 | bias 켬 | bias 효과(켬 − 끔) |
|---|---|---|---|
| 전체 model | 91.592 (91.713) | 91.652 (91.688) | +0.060, 양수 2 / 5, no clear difference |
| 기억 없음 | 91.311 | 91.788 | +0.477, 5 / 5, no clear difference(0.5 미만) |
| 순서 섞기 | 91.158 | 91.860 | +0.702, 5 / 5, better |
| Neocortex 제거 | 91.055 | 91.654 | +0.599, 5 / 5, better |
| token별 4회 반복 | 91.043 | 91.756 | +0.714, 5 / 5, better |
| Spikformer(DE) | 91.037 | 92.050 | +1.013, 5 / 5, better |

| gap (전체 model − 대조) | bias 끔 (5 seed) | 3 seed였을 때 | 새 seed 2개 평균 | bias 켬 (5 seed) | gap(켬) − gap(끔) |
|---|---|---|---|---|---|
| 순서 섞기 | +0.434, 4 / 5, **no clear difference** (bar only) | +0.673 better | +0.08 | −0.208, 1 / 5, not shown | −0.642 (5 / 5 음수), gap smaller |
| 기억 없음 | +0.281, 4 / 5, no clear difference (bar only) | +0.353 | +0.17 | −0.136, 2 / 5, not shown | −0.416, no clear interaction |
| token별 4회 반복 | +0.549, 5 / 5, better (energy 0.80배) | +0.630 better | +0.43 | −0.104, 2 / 5, not shown | −0.653 (5 / 5), gap smaller |
| Neocortex 제거 | +0.537, 4 / 5, better | +0.671 better | +0.34 | −0.002, 2 / 5, not shown | −0.539, gap smaller |
| Spikformer(DE) | +0.555, 5 / 5, better | +0.513 better | +0.62 | −0.398, 0 / 5, no clear difference | −0.953 (5 / 5), gap smaller |

- 보고만: 전체 model(bias 끔) − Spikformer(DE)(bias 켬) −0.458 (0 / 5 양수); 기억 없음(bias 켬) − 전체 model(bias 끔) +0.196 (4 / 5); 순서 섞기(bias 켬) − 전체 model(bias 끔) +0.268 (4 / 5).
- 즉 **bias를 켜면 token 11개에서 다섯 대조 모두가 전체 model 이상**이다(전체 model이 여섯 중 가장 낮거나 같다).

### Part A — validation macro-F1 %, 3 seed 평균
| cell | bias | 전체 | 기억 없음 | Neocortex 제거 | 순서 섞기 | Spikformer(DE) |
|---|---|---|---|---|---|---|
| c8 (24 끝점, 8 sample) | 끔 | 89.048 | 87.093 | 86.738 | 86.914 | 87.427 |
| c8 | 켬 | 90.489 | 90.163 | 90.183 | 89.280 | 90.007 |
| c32 (24 끝점, 32 sample) | 끔 | 91.695 | 91.105 | 91.296 | 91.046 | 91.085 |
| c32 | 켬 | 91.980 | 91.596 | 91.960 | 91.942 | 92.101 |
| b11 (저장, 11 token) | 끔 | 91.408 | 90.931 | 91.217 | — | — |

- token 수와 token 길이: c8 − b11 −2.360 (worse), c16 − b11 −1.051 (worse), c32 − b11 +0.287 (no clear difference, energy 2.16배); 같은 24 끝점에서 32 − 8 sample +2.647, 16 − 8 +1.309, 32 − 16 +1.338 (모두 better, 3 / 3; "monotone"); 같은 sample 수에서 끝점 수: p8 − c8 −0.029, lp − c32 −0.007, b11 − c32 −0.287 (모두 no clear difference); interaction +0.02. **등록된 label: "samples per token (with the overlap that follows from it)"**.
- c8 gap(전체 − 대조): bias 끔 = 기억 없음 +1.955 / Neocortex 제거 +2.310 / 순서 섞기 +2.134 / Spikformer(DE) +1.621 (모두 3 / 3, better). bias 켬 = +0.326 (3 / 3, bar only) / +0.306 (2 / 3, bar only) / +1.209 (3 / 3, better) / +0.483 (3 / 3, bar only, energy 0.864배).
- c32 gap: bias 끔 = +0.590 (better) / +0.399 / +0.649 (better) / +0.610 (better). bias 켬 = +0.384 (3 / 3, bar only) / +0.019 / +0.038 / −0.121.
- bias 효과: c8 = 전체 +1.442, 기억 없음 +3.070, Neocortex 제거 +3.445, 순서 섞기 +2.367, Spikformer(DE) +2.580 (모두 better). c32 = 전체 +0.285 (no clear difference), 기억 없음 +0.491 (no clear difference), Neocortex 제거 +0.665, 순서 섞기 +0.895, Spikformer(DE) +1.016 (셋 better).
- bias 켠 c8 − b11(bias 끔) −0.919 (worse); bias 켠 c32 − b11 +0.572 (better, 단 energy 2.16배).
- 같은 model들의 test file 점수(보고만): c8 bias 켬 gap = 기억 없음 +0.379 (2 / 3), Neocortex 제거 +0.199, 순서 섞기 +0.830 (better), Spikformer(DE) −0.226; c32 bias 켬 = −0.063 / −0.273 / −0.233 / −0.401.
- **등록된 방향 label: "weak"** — bias 켠 c8에서 기억 없음 대비 gap이 채택 기준만 통과(+0.33), Neocortex 제거 +0.31 bar only, Spikformer(DE)(bias 켬, 같은 token) 대비 +0.48 kept, b11 대비 −0.92 not kept.

### 사전 예상과의 비교 (내 채점)
맞음: c8 − b11 worse; c16 사이; c32 − b11 no clear difference; c32 − c8 better; monotone; p8 − c8; label; c8 bias 끔의 Neocortex 제거 · 순서 gap shown; c8 bias 켬의 Neocortex 제거 gap bar only; c8 bias 효과(대조 ≥ +0.5, model은 그보다 작음); A8 셋; B1 bias 끔의 반복 gap better, 기억 없음 · Neocortex 제거 gap ≥ +0.1, model − Spikformer(DE) +0.3…+0.6; B1 bias 켬 다섯 gap; B3 model |평균| < 0.2; B4 다섯 모두 음수.
틀림: (1) c8 bias 끔의 기억 없음 gap을 bar only(+0.1…+0.5)로 예상 → +1.955 better. (2) c8 bias 켬의 기억 없음 gap을 not shown(< +0.1)으로 예상 → +0.326 bar only. (3) c32의 모든 gap이 shown이 아니라고 예상 → bias 끔에서 기억 없음 +0.590, 순서 +0.649가 better. (4) bias 켬에서 gap(c8) − gap(c32)가 셋 다 no clear interaction이라고 예상 → 순서 gap은 +1.171 "gap larger at 8-sample tokens". (5) 방향 label 1순위 "no basis…" → 실제는 2순위로 적은 "weak". (6) B1 bias 끔의 순서 섞기 gap을 5 seed에서도 better(≥ +0.5)로 예상 → +0.434 no clear difference. (7) B3 Spikformer(DE)의 bias 효과를 +0.4…+0.9로 예상 → +1.013. (8) 3 seed 대 5 seed에서 판정이 바뀔 수 있다고 짚은 것은 Neocortex 제거 gap인데, 실제로 바뀐 것은 순서 섞기 gap.

## 3. 내 해석 (반박해 주십시오)
1. **짧은 patch의 정확도 하락의 원인은 token 수가 아니라 token 하나가 보는 sample 수다**(같은 끝점에서 8 < 16 < 32, 끝점 수를 바꿔도 차이 없음). 단일 원인 식별은 아니다(overlap, 왼쪽 padding, embedding 입력 차원이 함께 바뀜; validation 단계).
2. **bias가 없을 때** Neocortex 경로의 이득은 token이 짧을수록 크다(c8에서 +2 %p 안팎, 11-token에서 +0.3…+0.55). **bias를 켜면** 11-token과 c32에서는 모든 gap이 사라지고(11-token에서는 다섯 대조가 전체 model 이상), c8에서는 순서 섞기 gap(+1.21)만 뚜렷하고 기억 없음 / Neocortex 제거 gap은 +0.3(bar only)이다.
3. 따라서 MIT-BIH(beat 하나, 187 sample, global attention + token 평균 head)에서 Neocortex 경로가 정확도에 주는 것은 **대부분 relative position bias가 주는 것과 같은 종류(순서 · 위치 정보)**이고, "위치 정보를 넘어서는 기억 내용의 정확도 이득"은 이번에도 확립되지 않았다. 순서 섞기 gap이 bias를 켠 c8에서 남는 것은 "틀린 history가 history 없음보다 해롭다"(의존)는 뜻이지 "history가 이득"이라는 뜻은 아니다(순서 섞기 89.28 < 기억 없음 90.16).
4. bias를 켠 전체 model의 Neocortex 발화율이 낮다(11-token 0.059 대 0.085). 이전 진단에서 bias를 켜고 학습한 model은 test에서 bias를 빼면 10.16 %p 떨어졌다. bias가 있으면 학습이 bias 쪽에 기대는 것으로 보인다(해석; 직접 검증 안 함).
5. 3 seed 대 5 seed: 순서 섞기 gap의 "better"가 "no clear difference"로 바뀌었다(+0.67 → +0.43; 새 seed 123에서 순서 섞기 대조가 91.92로 전체 91.82보다 높음). 나머지 판정은 유지.

## 4. 답해 주실 것

### (가) 결과 감사
1. 위 수치를 `raw/`에서 다시 계산해 틀린 곳을 짚어 주십시오(특히 Part B 5 seed 표, c8 / c32 표, interaction).
2. 판정 script의 출력(`summary.md`)과 내 채점(맞음 / 틀림)에 잘못이 있습니까? 등록된 label 문구("samples per token …", "weak")가 결과에 맞게 나왔습니까?
3. 내 해석 1–5에서 과장이거나 근거가 부족한 곳, 빠뜨린 대안 설명(예: validation 20 %의 선택 효과, c32의 padding / overlap, Spikformer(DE)의 aux 0.1, 순서 섞기 대조의 성격, bias 켠 model의 parameter 수 차이)을 짚어 주십시오. 각 지적에 P1 / P2 / P3를 붙여 주십시오.
4. 결과 기록에 반드시 적어야 할 한계.

### (나) 요청 2 — 설계 방향
사용자 요청 원문: "11개의 token은 아무리 성능이 좋아도 채택하기에는 contribution과 어긋나는 선택으로 보여지는 것같아. 그렇다면 어떤 수정 방안을 통해서 이러한 contribution을 지지할 수 있는 구조와 학습 방법으로 변경할 수 있을까? 감사 에이전트와의 논리적인 검증을 통해서, 반드시 '타당한 설계'가 될 수 있으면서도 논리적으로 contribution을 뒷받침할 수 있는 수정이 있는지 탐색해줘." 그리고 "(짝 실험으로) 정확한 원인을 규명해서 2번 탐색에 도움이 되는 방향성을 찾자."

이번 결과를 당신의 설계 논의 N의 결정 규칙 표에 대입해, 아래 후보의 **순위를 다시** 매겨 주십시오. 후보마다 (i) 타당한 설계인가(인위적 제약이 아닌가), (ii) 성공하면 어떤 contribution 문장을 지지하는가, (iii) 이번 결과가 성공 가능성을 올렸는가 내렸는가(근거 숫자), (iv) 결정적 대조와 최소 실험, 어림 비용, (v) 실패 위험.
- (A) 구조는 그대로 두고 주장을 다시 잡는다: "Neocortex 경로 = positional encoding 없이 순서 정보를 주는 intrinsic order code + membrane-state query interface". token 11개를 유지.
- (B) 이중 해상도(hippocampus 11 token 유지, Neocortex만 patch 8 / stride 4로 47 step, coarse token 끝점의 membrane을 query로). 내 우려: c32 / 11-token에서 bias를 켜면 gap이 0이므로, 넓은 token이 이미 가진 정보를 fine Neocortex가 다시 줄 뿐일 수 있다.
- (C) attention 범위를 제한하고(최근 k token 또는 local band) Neocortex state가 범위 밖 과거를 전달하게 하는 구조(당신이 N 4절에서 "가장 중요한 추가 후보"로 든 "Neocortex는 긴 prefix, hippocampus는 고정된 최근 구간").
- (D) 연속 beat stream에서 Neocortex state를 beat 사이로 넘기는 구조(rhythm 문맥; 현재 dataset은 beat 단위로 잘려 있고 순서 정보가 없어 원본 record부터 다시 만들어야 함).
- (E) 짧은 token(c8) + bias를 논문 설정으로(기억 gap +0.33 bar only, 정확도는 11-token보다 0.92 %p 낮음).
- (F) 학습 방법: 예를 들어 학습 중 bias를 확률적으로 끄는 것(bias dropout)으로 두 경로를 모두 쓰게 하는 것, 또는 다른 제안.
- 당신이 더 낫다고 보는 후보가 있으면 추가해 주십시오.

그리고 다음에 답해 주십시오.
5. 이 결과 뒤에도 (B) 이중 해상도가 1순위입니까? 아니라면 무엇을 먼저 해야 합니까? "가장 먼저 할 실험 하나"를 대조 목록과 판정 규칙의 뼈대까지 적어 주십시오.
6. "token 11개는 contribution과 어긋난다"는 사용자의 판단을 이번 결과로 다시 평가해 주십시오(어긋나는 것은 token 수인가, 주장 문장인가).
7. 사용자가 원하는 "타당한 설계이면서 contribution을 논리적으로 뒷받침하는 수정"이 **현재 근거로는 없다**고 보아야 하는 경우, 그렇게 분명히 적어 주십시오.

### (다) 요청 6 — contribution 3차
2차(Q)에서 당신은 ① direct pre-reset membrane-state querying(핵심) ② intrinsic within-window history representation(bias 결과와 "memory by construction"은 finding) ③ competitive forecasting at low estimated synaptic cost를 권했습니다. 사용자는 3–5개의 "매력적인" 주장을 원하고, 근거가 조금 약하거나 표현을 조금 키우는 것은 허용하지만 실험 protocol을 contribution으로 삼는 것은 제외했습니다.
8. 이번 결과로 ① · ②의 근거 숫자와 문장 (a) / (b)를 갱신해 주십시오. 특히 ②의 (b) 문장에 있던 "0.673 and 0.629"는 5 seed에서 +0.434(no clear difference) / +0.549가 됐고, bias를 켜면 모든 gap이 사라집니다.
9. bias 결과가 5 seed로 유지됐고(전체 +0.06 대 대조 +0.48…+1.01, interaction 네 개가 "gap smaller"), c32에서도 같은 방향(전체 +0.28 대 +0.49…+1.02)이지만 c8에서는 전체 model도 +1.44를 얻습니다(대조는 +2.4…+3.5). 이것을 이제 **독립 contribution**("positional-encoding-free spiking attention: neuronal dynamics supply the order code", 또는 더 좁은 문장)으로 올릴 수 있습니까? 올린다면 방어 가능한 문장과 반드시 함께 밝혀야 할 결과(bias 켠 대조들이 전체 model 이상, Spikformer(DE) + bias가 +0.46 높음)를 적어 주십시오. 올릴 수 없다면 이유와 필요한 최소 추가 근거.
10. "token이 짧을수록 Neocortex 경로의 이득이 커진다"(bias 끔: c8 +2 %p, c32 +0.4…0.65, 11-token +0.3…0.55; interaction 셋 모두 "gap larger at 8-sample tokens")를 contribution이나 finding으로 쓸 수 있습니까? validation 단계라는 한계와 bias를 켜면 줄어든다는 점을 고려해 주십시오.
11. 최종 3–5개 구성과 각 문장 (a) 강한 표현 / (b) 방어 표현, 써도 되는 강조와 쓰면 안 되는 것(특히 이번 결과로 새로 생긴 금지: 예 "beyond positional information", "memory improves accuracy"), 주장마다 가장 값싼 보강 실험 하나(어림 비용)를 갱신해 주십시오. 제목과 abstract 단락도 필요하면 고쳐 주십시오.

## 답 형식
- 첫 줄: 한 문장 결론(결과 감사 판정: "그대로 사용 / 정정 후 사용 / 사용 불가" 포함).
- (가) 지적 목록(P1 / P2 / P3) → (나) 후보 순위 표와 "가장 먼저 할 하나" → (다) 최종 contribution 구성.
- 나쁜 소식과 내 오류를 먼저 적어 주십시오.
