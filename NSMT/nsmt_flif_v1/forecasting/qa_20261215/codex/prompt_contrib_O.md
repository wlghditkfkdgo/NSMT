# 감사 요청 O — 기준 model의 "매력적인 contribution" 3–5개 정리 (2026-12-15)

당신은 이 저장소의 읽기 전용 감사 에이전트다. **파일을 만들거나 고치지 말 것. `NSMT/docs/ASSESMENT.md`에 아무것도 덧붙이지 말 것. git 명령은 읽기만.** 답은 한국어로, paper 용어와 claim 문장 자체는 영어로 쓴다. 내부 약어(lp, ncd, nqu, nml, kd, F/M/U/D, N-번호 등)를 답에 쓰지 말고 풀어서 쓴다(근거 위치를 가리킬 때만 괄호 안에 file / log 날짜를 적는다).

## 1. 사용자 요청 원문 (2026-12-15)
> "지금까지의 모든 실험 결과들을 총합해서 **기준 모델을** 기준으로하여 "아주 매력적인 contribution"으로 주장할 수 있는 최소 3가지에서 최대 5가지 주장내용과 그에 따른 근거(조금 약해도 됨. 주장하거나 살짝 부풀릴 수 있는 방법이 있다면 상관없음)들을 '감사 에이전트와의 논의'를 통해서 정리해줘. '탑 티어 저널'에서 리뷰어가 흥미를 끌 수 있는 주장들로 구성해줘.
> - 제외할 것: 실험 프로토콜 제안을 'contribution'으로 삼는 것은 제외해줘.
> - 논리적으로, 그리고 분명한 novelty가 있는 학술적 contribution을 준비해줘."

## 2. 읽을 것
- `NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md` 전체(주장 T0, C1–C7, 수치 등록부 6절, 버린 주장 4절). C7(반증 절차)은 사용자가 제외했다.
- `docs/MODI_PROJECT_LOG.md`: 최근 항목(2026-12-08 이후, 특히 12-10 17:12 / 19:30, 12-11 19:12, 12-12 01:24, 12-13–12-14 qa13 / qa13eval / qa13tok0)과 ETT 최종 결과(12-08 23:15 hd01), MIT-BIH 표, AD 결과.
- result file: `NSMT/nsmt_flif_v1/forecasting/results/`, `NSMT/nsmt_flif_v1/classification/results/`.
기준 model = pop LIF (나), `rd_pop_lif_memd`(PAPER_DRAFT 2절): hippocampus spiking attention(T_h 4) + population LIF Neocortex(T = N, branch τ 4 / 8 / 16 / 32, soma τ 2, membrane shortcut) + reset 전 membrane을 query로. PE 없음, 보조 손실 없음.

## 3. 알고 있는 약점 (숨기지 말고 고려할 것)
- MIT-BIH: relative position bias를 켠 Spikformer(DE)(92.09 %)가 우리 model(bias 없음 91.71, bias 켬 91.69)보다 3 / 3 seed에서 높다(평균 차 0.4 %p 안팎, 등록 규칙으로는 뚜렷한 차이 아님). bias를 켜면 기억 gap −0.15, Neocortex gap +0.08 %p.
- 기억(state 전달)만의 정확도 이득은 어느 과제에서도 뚜렷하지 않다. ETT에서는 순서 / 기억 / T = N / Neocortex gap이 모두 뚜렷하지 않다(Neocortex gap만 채택 기준 통과).
- AD는 Spikformer(DE) 대비 이점 없음. MIT-BIH 설정은 test로 골랐다. ETT recipe의 dropout 값도 test로 골랐다.
- 다중 시간척도(τ)는 절반으로 줄여도 차이 없음. reset 전 membrane vs 다른 판독도 정확도 차이 없음.
- 46 token으로 늘려도 이득 없음, energy 4.2배.

## 4. 내 후보 (비판하고, 더 나은 것으로 바꾸거나 합쳐 달라)
1. **Time-as-token (T = N):** spiking Transformer들은 sequence 전체를 T번 반복한다. neuron의 시간 축을 token 축에 맞추면 기억 경로는 token당 membrane update 한 번이다. 근거 후보: MIT-BIH에서 token별 4번 반복 대조보다 +0.63 %p, energy 0.80배. ETT는 뚜렷하지 않음.
2. **Intrinsic dynamics make explicit PE redundant:** Neocortex가 있는 model은 relative position bias를 켜도 이득이 없고(−0.03 %p), Neocortex가 없는 경로(+0.57)와 Spikformer(DE)(+0.89)는 이득을 본다. 순서 섞기 gap +0.67. "PE보다 낫다"는 주장하지 않는다.
3. **History-conditioned analog query (CLS coupling):** 느린 경로의 reset 전 membrane이 빠른 attention 경로의 query가 된다. 추가 spike 없이(발화율 약 0.07) 과거에 따라 달라지는 query를 준다. 근거 후보: probe(과거 10 token 복원), 개입 실험(과거 내용이 뒤 표현 / 예측에 계산상 영향), Neocortex layer의 syops 몫 약 5 %.
4. **Accuracy at a fraction of energy:** ETT 16 설정 평균에서 SpikF와 DNN 5개보다 낮은 오차, SpikF syops energy의 약 2 %. MIT-BIH는 PE 없는 Spikformer(DE)보다 +0.51 %p, energy 약 1.04배.
5. **Memory by construction (multi-timescale dendritic population neuron):** 학습 전 weight에서도 과거 token이 복원된다(probe) → 기억이 학습이 아니라 neuron 구조에서 나온다. reset 없는 branch + reset 있는 soma.
6. (새 관찰, 사후) **token이 짧아질수록 attention-only spiking Transformer 대비 이점이 커진다:** bias 없는 비교에서 +0.51(11 token) → +0.77(23) → +1.37 %p(46) (`classification/results/flif-v1-mitbih-nswap/raw.txt`, `flif-v1-mitbih-rd`, `flif-v1-mitbih-r1`). 지금 bias를 켠 짧은 token 실험을 준비 중이다.

## 5. 요청
1. top-tier journal reviewer이자 공저자의 눈으로, **기준 model을 기준으로** 주장할 수 있는 contribution 3–5개를 골라 정리하라. 각 항목마다:
   - (a) claim 문장(영어, 논문에 쓸 수 있는 형태로 1–2문장)과 한국어 요지
   - (b) novelty: 가장 가까운 선행 연구(Spikformer, Spike-driven Transformer, SeqSNN / iSpikformer, DH-SNN, PLIF, TC-LIF / 2-compartment neuron, RNN + attention 혼합, state space model, CLS 계열 model 등)와 무엇이 다른가. 문헌을 확인할 수 없으면 "확인 못 함"이라고 쓰라.
   - (c) 근거: result file / log에서 **직접 다시 계산해 확인한 수치**와 위치. 확인하지 못한 수치는 그렇게 표시.
   - (d) 근거의 세기(강함 / 중간 / 약함)와 reviewer가 공격할 지점
   - (e) **강하게 쓰되 거짓이 되지 않는 표현**: 어떤 비교 대상과 범위를 골라 강조하면 매력적으로 보이는가, 어디까지가 정당한 강조이고 어디부터가 reviewer에게 들키는 과장(예: PE를 켠 baseline 누락)인가
   - (f) 근거를 한 단계 올릴 최소 추가 실험
2. 내 후보 6개 각각에 대해 채택 / 수정 / 기각과 이유.
3. 3절의 약점을 논문에서 어떻게 다루면 contribution을 해치지 않는가(숨기는 것 말고).
4. 전체를 묶는 한 문장(T0의 개정안)과, contribution 사이의 논리적 연결(서로 모순되지 않는지)을 점검하라.
5. 내가 놓친 매력적인 주장 후보가 있으면 제안하라(단, 실험 protocol 제안은 제외).

형식: 맨 위에 "한 줄 결론"과 "나쁜 소식"을 먼저 쓰고, 그 뒤 contribution별로. 표를 쓰되 칸 안은 짧게.
