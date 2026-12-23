# coordinator 초안 (Codex BM 검토 대상; 2026-12-23 18:30 KST, branch tip 025553044)

이 문서는 내가 사용자에게 보낼 답의 초안이다. 숫자와 code 사실은 docs/ 와 code/ 사본에서 다시 확인해 달라.

## 0. 사용자가 이번에 받은 이전 답(12-23 07:30)의 "재확립안 A" 원문

> - 중심 발견: "history가 attention을 측정 가능하게 바꾸지만, 그 접근만으로 예측 이득이 생기지는 않는다"(C7)를 논문의 중심 finding으로 올립니다.
> - C-a: SHD 결과를 근거로 둡니다. 다만 "순서를 섞어 재학습한 대조와 순서 불변 기준보다 높았다"까지만 씁니다.
> - C-c: "측정 가능한 접근 경로를 가진 구체적 설계"로 낮춥니다. 정확도 측면의 결합 우위는 주장하지 않고, SHD 역전도 결과로 보고합니다.
> - C-b: 구현 세부와 분석으로 내립니다.
> - late fusion을 새 기본값으로 바꾸는 안은 권하지 않습니다(SHD 하나를 본 뒤의 사후 선택, MIT-BIH는 차이 없음).

## 1. 사용자 질문 2 "재확립안 A는 정확도 이득이 없다는 서술을 예측에 한해서만 서술하고 있어. 맞아?"에 대한 내 답 초안

**짧은 답: 반만 맞다. 내 문장이 세 가지를 섞었고, 그중 하나는 과장이다.**

1. "예측 이득"은 forecasting만 뜻하지 않았다. 분류 정확도 · macro-F1과 예측 MSE를 함께 뜻했다. 그런데 이 프로젝트 문서에서 "예측 도달"(Q2, qa25)은 "model 출력이 바뀐다"는 뜻으로 쓰이므로 혼동될 수 있다. → "task 성능(정확도 · macro-F1 · MSE)"으로 바꿔 쓴다.
2. "생기지는 않는다"는 과장이다. 자료가 말하는 것은 "확립되지 않았다(not established)"이다. 없다는 증거(동등성 · 비열등성 검정)가 아니다. F − M_cal +0.216 %p는 5 / 5 seed 양수였다. 반대로 E18(ETTh2)에서는 state를 제거한 쪽이 MSE가 낮았다(qa26).
3. "이득이 없다"는 특정 비교에만 해당한다. model 전체가 baseline보다 나은 비교는 있다.

| 비교 종류 | 자료 | 결과 (등록 판정) |
|---|---|---|
| F − Spikformer(DE) | MIT-BIH bias 끔 | +0.555 %p, 5 / 5, better [N57] |
| F − Spikformer(DE) | MIT-BIH bias 켬 | −0.398, not shown [N57] |
| F − Spikformer(DE) | SHD | +7.412 %p, 5 / 0, better [N75] |
| F − Spikformer(DE) | ETT 12쌍 (ETTh1 / ETTm1) | R −0.50 %, 9 / 12, no clear difference [N19]; ETTh1만 6쌍 −1.23 % better (보고) [N20] |
| F − 순서 섞어 재학습 | SHD | +8.330, 5 / 0, better [N75] |
| F − 순서 섞어 재학습 | MIT-BIH bias 끔 / 켬 | +0.434 ncd / −0.207 not shown [N57] |
| F − 순서 섞어 재학습 | ETT 12쌍 | R −0.37 %, ncd [N19] (ETTh1 6쌍 −1.56 % better, 보고) |
| F − memoryless (M) | MIT-BIH 끔 / 켬 | +0.281 bar only / −0.135 not shown [N57] |
| F − M_cal | MIT-BIH 끔 | +0.216, 5 / 5, ncd bar only [N74] |
| F − M | SHD | +5.194, 3 / 2, ncd, M 활성 fail [N75] |
| F − M | ETT 12쌍 | R +0.08 %, ncd [N19] |
| F − late fusion (L) | MIT-BIH 끔 / 켬 | +0.044 / −0.107, not shown [N58] |
| F − L | ETTh2 E18 | +1.41 % MSE, ncd [N59] |
| F − L | SHD | −2.915, 1 / 4, worse [N75] |
| F − spike-projected Q (Qs) / spike Q·K (QKs) | MIT-BIH 끔 | +0.252 ncd / −0.042 not shown [N71] |
| F − Neocortex 제거 (U) | MIT-BIH 끔 / 켬 | +0.537 better / −0.002 not shown [N57] |

정리:
- model 전체(F)가 Spikformer(DE)나 순서 섞기 대조보다 높은 설정은 있다(SHD 둘, MIT-BIH bias 끔 Spikformer(DE)와 Neocortex 제거 · 반복).
- 그러나 "과거 기억을 들고 가는 것"(F − M, F − M_cal)과 "기억을 query로 넣는 결합 방식"(F − L, F − Qs, F − QKs)의 이득은 어느 실제 과제에서도 등록 기준으로 shown이 아니다. SHD F − L은 반대로 shown이다.
- 그러므로 재확립안 A의 "이득 없음"은 (i) 기억 효용, (ii) 결합 방식 우위에 한정해 써야 한다. 나아가 "없다"가 아니라 "확립되지 않았다"로 써야 한다.

## 2. 사용자 질문 1: dendrite-only Neocortex + 4D flatten 후 query layer (사용자 제안)

사용자 원문: "만약에 Neocortex의 마지막 단에서 soma로 4개의 pop을 묶는 것이 아니라, 모든 Neocortex 네트워크 임베딩 레이어 부터 시작해서 soma 없이 dendrite로 이루어져서 연산하는 것은 어때? 연산 하는 내내 tensor의 형태는 [N, B, 4, D]가 되겠지. 그리고 나서 마지막 query가 되는 memebrane potential tensor도 [N, B, 4, D]일텐데 이를 [N, B, 1, 4*D]로 flatten하고 query layer(Linear+BN+Spike)를 통과시켜서 query matrix를 만드는거야. 그리고 바로 key와 dot product연산을 하는 거지."

### 2.1 지금 구조 (code 사본에서 확인; 틀린 곳을 지적해 달라)
- Neocortex는 pop LIF site 3개(embedding neuron, 층 L0, L1)다. 각 site = branch 4개(τ 4 / 8 / 16 / 32, 같은 입력 전류, reset 없음, 발화 없음, α = 1 Euler LIF) + unit마다 LIF soma 1개(τ_s 2, 학습 mix weight w_k, 초기 1/K 또는 pop_soma_init, subtract reset). soma가 있는 것은 "마지막 단"만이 아니라 세 site 모두다. (neurons.py PopulationFLIF / Soma)
- 층 사이: soma spike s. 그리고 membrane shortcut stream u ← u + BN_i(W_i s)(실수값)가 층 사이로 이어진다(model.py TemporalBlock, NeoLayer.forward_ms).
- query: 마지막 층 soma의 reset 전 membrane → q_bn만 → query(q_linear · q_lif 없음, token마다 한 번 계산해 T_h 4 step에 복사; layers.py SSA_rel_scl q_direct). key · value는 Hippocampus spike.
- tensor 배치: Neocortex는 [N, B, 1, D](N = token = neuron 시간 축). 사용자의 [N, B, 4, D]는 셋째 축에 branch를 둔 것이다.

### 2.2 제안을 구현하려면 사용자가 정해야 할 것 (모호한 점)
- (a) soma가 없으면 층 사이에 무엇을 넘기나? 지금 branch는 발화하지 않는다.
  - (a-i) branch마다 자기 threshold · reset으로 발화(기존 `pop_soma='none'` = K개 독립 spiking neuron; 10월 popk stream과 같은 계열). 층 사이 = branch spike [N, B, 4, D].
  - (a-ii) branch membrane(실수값)을 그대로 넘김. 그러면 Neocortex 안에 spike가 없다. branch 동역학이 선형이고 Linear · BN이 affine이라 여러 층이 하나의 선형 시불변 filter로 합쳐진다(비선형은 query LIF 하나). SNN 경로라고 부르기 어렵다.
- (b) 층마다 Linear를 branch끼리 공유(D → D, stream 4개 병렬, parameter 같음, 연산 4배)할지, branch를 섞을지(4D → 4D, parameter 16배).
- (c) membrane shortcut stream u를 유지할지.
- (d) query에 Spike를 넣으면 query가 binary가 된다. 지금 C-c의 "graded pre-reset membrane, projection 없음"이 사라진다(qa29 Qs와 같은 query 꼴). Linear + BN만(graded) 쓸지.
- (e) "reset 전 membrane"은 soma가 없으면 (a-i)에서는 branch의 reset 전 membrane, (a-ii)에서는 reset 없는 branch state다.

### 2.3 관련된 과거 결과
- qa26 / N70: 학습된 branch → soma 유효 kernel이 단일 지수에 가깝다(상대 잔차 중앙값 MIT 2.97–3.29 %, ETT 7.47–8.36 %; 적합 τ 중앙값 MIT 6.58–7.13), branch 비중은 초기와 비슷하다(최대 변화 0.049 / 0.053). → soma 입력 단계에서 네 시간척도가 거의 한 kernel로 합쳐진다. 제안의 동기가 될 수 있다(query가 시간척도를 따로 본다). 단 이 kernel은 branch 입력 → soma 입력의 선형 응답이고 neuron 전체의 기억 길이가 아니다.
- qa22 / N66 MQ-m: 마지막 층 query를 reset 없는 branch state로 block마다 읽음(unit d → branch k(d), 학습 mixing 없음, soma는 층 사이에 그대로). validation: MIT-BIH +0.324 / +0.063, ETT R −0.10 % → ncd, stop.
- 10월(구 설계, CinC, Neocortex = key/value, Hippocampus = query): soma 없는 popg / popk가 거의 모든 비교에서 soma 있는 형태보다 나빴다(−1.2 ~ −8.8 %p; popg 선형 합 G5 −2.1 ~ −5.2). 예외: 스트림 정렬 LIF K1 +1.02(3 seed, 탐색). 구조가 달라 그대로 옮기지 않는다.
- qa29 / N71: soma spike → q_linear → BN → q_lif(Qs) 대 F: +0.252 ncd. Qs는 parameter +147,456, energy 1.12배.

### 2.4 비용 어림 (내 계산; 확인해 달라)
- query Linear(4D → D) parameter: MIT-BIH D 384 → 589,824(F 1,083,264의 +54 %); SHD D 128 → 65,536(F 390,144의 +17 %).
- 입력이 실수 membrane이므로 syops는 MAC(4.6 pJ)으로 센다(energy.py docstring). token마다 한 번이면:
  - MIT-BIH 11 token: 4·384·384·11 = 6.49 M MAC ≈ 29.8 µJ. F 7.85 µJ → 약 4.8배. 채택 기준 energy ≤ 1.5배를 크게 넘는다.
  - SHD 100 token: 4·128·128·100 = 6.55 M MAC ≈ 30.1 µJ. F 216.3 µJ → 약 1.14배.
- (a-i)이면 Neocortex 층 연산이 stream 4개만큼 늘어난다. (a-ii)이면 층 Linear 입력도 실수라 MAC이다.

### 2.5 contribution과의 관계 (내 초안)
- C-c가 "soma의 reset 전 membrane을 projection 없이 query로"에서 "다중 시간척도 dendrite state를 projection한 (spike) query로"로 바뀐다. pre-reset이라는 이름은 남지 않는다.
- C-b는 오히려 시험 가능해진다: query Linear가 시간척도별로 어떻게 weight를 두는지, branch별 제거가 query에 미치는 영향.
- C-a(token마다 neuron state 갱신)는 그대로다.
- 위험: (a-ii)는 SNN 이야기를 약하게 한다. MIT-BIH energy. MQ-m과 10월 결과는 긍정적이지 않다. SHD에서 L이 F보다 높았던 문제(query를 현재 token에서 만들고 state를 늦게 더한 쪽이 나음)는 이 제안이 직접 다루지 않는다.
- 내 추천(초안): 바로 채택이 아니라, 먼저 "query만 바꾸는" 작은 비교(soma를 둔 채 마지막 층 branch state 4D → Linear → BN (→ LIF) query)와 "soma 전체 제거"를 나눠 등록한다. MIT-BIH 11 token bias 끔 5 seed + SHD 5 seed, 비교 대상은 저장 F · L.

## 3. contribution 재확립 초안 (재확립안 A의 수정판)
- 중심 finding(C7): "history state가 attention score와 일부 예측을 측정 가능하게 바꾼다(접근). 그러나 그 접근이 task 성능 이득으로 이어지는지는 실제 과제의 재학습 대조에서 확립되지 않았다(MIT-BIH, ETT, SHD)."
- C-a(C1): token마다 neuron state를 갱신하는 구조가 순서를 담는다(N22, N42: 담음 B). 성능: SHD에서 F > 순서 섞어 재학습 S, > Spikformer(DE)(5 / 5). 기억 효용(F − M)은 확립되지 않음.
- C-c(C5): 설계 + 측정 가능한 접근 경로(N64, N72, N73). 결합 방식의 정확도 우위는 주장하지 않음; SHD F − L worse 보고.
- C-b(C4): 분석 · 구현 세부로 내림(N70: kernel ≈ 단일 지수, τ4 비중 최대).
- C6: 그대로(예측 A / 분류 C / AD D).
- 사용자 질문 1의 제안을 실험하면 C-b · C-c의 위치가 다시 바뀔 수 있다.

## 4. 사용자가 아직 결과를 보고받지 못한 것 (질문 5; 내 확인)
- qa29 / E30 결과: 사용자에게 보고하지 않았다(실행 · commit만 알림).
- qa26 / E26: 감사 BG 전 초안만 보고했다. BG 정정(P1 4건)을 보고하지 않았다.
- qa28 / E29: 판정과 틀린 예상 일부만 보고했다. BF 정정, F − L +3.096(보고용)을 따로 설명하지 않았다.
- 수정 사항: qa30에서 Neocortex population neuron을 정확한 선형 recurrence(`--neo_linrec 1`)로 학습했다(SHD만; 기본 0 = 이전과 같음). 시험에서 spike 1개 flip이 있었다(부동소수 순서 차이). MIT-BIH · ETT 저장 model은 이전 code다.
