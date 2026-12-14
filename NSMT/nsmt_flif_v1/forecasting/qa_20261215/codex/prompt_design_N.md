# 감사 요청 N — "11 token 문제"에 대한 구조 / 학습 수정안의 논리 검증 (설계 탐색, 2026-12-15)

당신은 이 저장소의 읽기 전용 감사 에이전트다. **파일을 만들거나 고치지 말 것. `NSMT/docs/ASSESMENT.md`에 아무것도 덧붙이지 말 것. git 명령은 읽기만.** 답은 한국어로, paper 용어(attention, token, patch, stride, membrane, query, positional encoding, Neocortex, hippocampus 등)는 영어로 쓴다. 내부 약어(lp, ncd, nqu, nml, kd, F/M/U/D, N-번호 등)를 답에 쓰지 말고 풀어서 쓴다.

## 1. 배경 (사용자 요청 원문, 2026-12-15)
> "너의 1-2 답변에 의하면 더더욱 11개의 token은 아무리 성능이 좋아도 채택하기에는 contribution과 어긋나는 선택으로 보여지는 것같아. 그렇다면 어떤 수정 방안을 통해서 이러한 contribution을 지지할 수 있는 구조와 학습 방법으로 변경할 수 있을까? 감사 에이전트와의 논리적인 검증을 통해서, 반드시 '타당한 설계'가 될 수 있으면서도 논리적으로 contribution을 뒷받침할 수 있는 수정이 있는지 탐색해줘."

기준 model: pop LIF (나) = `rd_pop_lif_memd` (code `NSMT/nsmt_flif_v1/classification/model.py`, runner `classification/scripts/run_mitbih4.sh`, 정의는 `NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md` 2절). hippocampus = spiking self-attention(T_h 4 반복), Neocortex = population LIF를 token 축으로 한 step씩(T = N), Neocortex 마지막 layer soma의 reset 전 membrane을 BatchNorm만 거쳐 hippocampus attention의 query로 쓴다. MIT-BIH 기준 설정은 patch 32 / stride 16(token 11개), `ssa_pe 0`(relative position bias 없음), `pos_emb False`, `head_pool mean`(token 평균 head).

논문의 전체 주장(T0)과 C1–C7은 PAPER_DRAFT 1절 / 3절에 있다. 핵심은 "neuron의 시간 축을 token 축에 맞추면(T = N) membrane 동역학이 PE 없는 sequence memory가 되고, 이것이 빠른 spike attention 경로를 이끈다"이다.

## 2. 내가 사용자에게 보고한 허점 (11 token 근거의 문제; 사후 계산, 감사 전)
수치의 출처: `NSMT/nsmt_flif_v1/classification/results/<suite>/raw.txt` (test macro-F1, seed 42 / 7 / 2026), `NSMT/nsmt_flif_v1/forecasting/results/flif-v1-qa13-judge/`, `flif-v1-qa13-tok0/`, log `docs/MODI_PROJECT_LOG.md`의 2026-12-14 02:03 / 02:44 / 04:22 항목. **아래 수치를 직접 다시 계산해 확인해 달라.**

1. 11 token의 대조 넷(Neocortex 제거 `flif-v1-mitbih-nqu`, 순서 섞기와 기억 없음 `flif-v1-mitbih-ctl`, token별 4번 반복 `flif-v1-mitbih-kdabl`의 `_ntrep`)은 모두 token 순서를 볼 경로가 없는 model이다(기준 model에서 순서 경로는 Neocortex뿐). 그래서 네 gap(+0.67 / +0.67 / +0.35 / +0.63 %p)은 "순서 정보가 있음 vs 없음"을 포함한다.
2. relative position bias를 켜면(`flif-v1-mitbih-pe1`, `pe1sf`): 전체 − 기억 없음 = −0.15 %p, 전체 − Neocortex 제거 = +0.08 %p. bias를 켠 Spikformer(DE)(92.09)는 bias 없는 우리 기준 model(91.71)과 bias 켠 우리 model(91.69)보다 높다(뚜렷한 차이 아님).
3. 11 token Neocortex gap은 validation 단계(+0.19)와 test(+0.67)에서 다르다.
4. 46개 끝점 + 32-sample 문맥(patch 32 / stride 4 / 왼쪽 padding 24) model은 test에서 11 token과 차이 없음(+0.06 %p, energy 4.21배), Neocortex gap의 증가는 보이지 않음.
5. τ 16 / 32 branch는 11 step 안에 절반 이하만 찬다. τ를 절반으로 해도 정확도 같음.

## 3. 이번에 새로 본 것 (사후 관찰, 등록 판정 아님)
저장된 test run(`flif-v1-mitbih-nswap`, sha e39f0d32d; 모두 bias 없음)에서 **patch가 짧아질수록 우리 model − Spikformer(DE)(`spkall_lif`) 차이가 커진다:**

| 설정 | token | 우리 model | Spikformer(DE) | 차이 (seed 42 / 7 / 2026) | 평균 |
|---|---|---|---|---|---|
| patch 32 / stride 16 | 11 | 91.96 / 91.67 / 91.51 | 91.45 / 91.26 / 90.89 (`flif-v1-mitbih-r1` 등) | +0.51 / +0.41 / +0.62 | +0.51 |
| patch 16 / stride 8 | 23 | 90.18 / 90.65 / 90.02 | 89.88 / 89.26 / 89.41 | +0.30 / +1.39 / +0.60 | +0.77 |
| patch 8 / stride 4 | 46 | 90.19 / 89.28 / 89.57 | 87.89 / 88.29 / 88.75 | +2.30 / +0.99 / +0.82 | +1.37 |

(단, 모두 bias 없는 비교라 허점 1이 그대로 적용된다. bias를 켠 짧은 patch run은 아직 없다.)

energy 관찰: 11 token에서 Neocortex 제거 model 7.39–7.65 µJ, 전체 model 7.71–7.94 µJ → Neocortex layer들의 syops 몫은 대략 0.3–0.5 µJ(전체의 약 5 %)다. 즉 **Neocortex만 더 많은 step으로 돌리는 것은 싸고, token당 비용의 대부분은 hippocampus 쪽이다**(46 token model의 4.2배 energy는 주로 hippocampus token 수 때문). 이 해석이 code의 energy 집계와 맞는지 확인해 달라.

## 4. 지금 준비 중인 실험 (사용자 승인: "(1-1) 짝 실험 진행", "(1-2) (b)와 (c) 진행")
MIT-BIH, 이 설계에 대한 의견도 달라(이 계획의 정식 설계 감사는 따로 요청한다).
- (A) validation 단계(학습 file fold 0을 validation으로): 끝점 24개에서 문맥 8 / 16 / 32 sample — patch 8 / stride 8(겹침 0 %), patch 16 / stride 8 / 왼쪽 padding 8(50 %), patch 32 / stride 8 / 왼쪽 padding 24(75 %). 기존 끝점 46개(patch 8 / stride 4; patch 32 / stride 4 / 왼쪽 padding 24)와 11 token run을 다시 써서 "문맥 길이 vs token 수"를 가른다.
- (A') 끝점 24개의 문맥 8칸과 32칸에서: {전체, 기억 없음, Neocortex 제거, 순서 섞기} × {bias 끔, bias 켬}. 질문: **짧고 겹치지 않는 token에서는 bias를 켜도 기억 / Neocortex gap이 남는가.**
- (B) test protocol, 11 token: bias 켠 순서 섞기 / token별 반복 대조(3 seed), 그리고 기준과 대조 넷(bias 끔 / 켬), Spikformer(DE)(bias 끔 / 켬)를 seed 123 / 1024로 늘려 5 seed.

## 5. 내가 생각한 수정 후보 (각각 논리와 타당성을 검증해 달라)
- **M0. 설정만 바꿈 — 짧고 겹치지 않는 token(예: patch 8 / stride 8) + PE 포함 비교.** 논리: token 하나에 정보가 적을수록(8 sample = 64 ms, QRS 폭보다 짧음) token을 순서대로 적분하는 경로의 값이 커진다. 3절의 추세가 근거 후보. 약점: patch 8 자체가 −2.4 %p 낮다(문맥 부족). 기억이 있는 전체 model도 그 하락을 못 막았다.
- **M1. 이중 해상도(dual-rate) 구조.** Neocortex는 촘촘한 token(예: stride 4, 46 step 또는 그보다 촘촘하게)으로 T = N을 돌리고, hippocampus는 성긴 token(patch 32 / stride 16, 11개)에서 attention을 한다. 성긴 token j의 query = 그 token의 끝 시점에 맞는 Neocortex step의 reset 전 membrane. 논리: (i) Neocortex의 syops 몫이 작아 energy가 1.5배 안에 들 가능성(3절), (ii) τ 4–32 step이 실제로 쓰이는 길이(46 step 이상)가 된다, (iii) "느리게 적분하는 경로가 빠른 검색 경로를 이끈다"는 CLS 서술과 맞는다, (iv) T = N이 "data의 시간 해상도에 맞춘 neuron 시간"이 된다. 약점: 기억 없는 대조가 정말 손해를 보는지는 경험 문제(성긴 token embedding이 이미 32 sample을 본다).
- **M2. 국소 attention + Neocortex 전역 기억 (전체 선형 비용).** hippocampus attention을 |i − j| ≤ w 창으로 제한한다. 창 밖의 정보가 예측에 닿는 유일한 경로는 Neocortex state다. 논리: PE는 창 밖 내용(content)을 줄 수 없으므로 허점 1이 구조적으로 사라진다. 비교: (국소 + Neocortex) vs (전역 + Neocortex) vs (국소 + 기억 없는 Neocortex) vs (국소 + bias, Neocortex 없음) vs (전역 + bias, Neocortex 없음). "국소 + Neocortex ≈ 전역"이면서 "국소 + 기억 없음"이 떨어지면 "T = N 기억이 전역 attention을 선형 비용으로 대신한다"가 지지된다. 약점: 일부러 attention을 약하게 한 허수아비로 보일 위험; 11 token MIT-BIH는 국소 정보로 충분할 수 있음; token 평균 head가 이미 전역 정보를 합친다; 지금 syops 집계에서 attention 행렬곱 몫이 작아 energy 이득이 작게 보인다.
- **M3. 흐름(streaming) 추론 + window를 넘는 state 전달.** 연속 window(ETT, AD)에서 Neocortex state를 다음 window로 넘긴다. PE나 attention은 window 밖을 볼 수 없으므로 기억만이 줄 수 있는 이득이다. 약점: ETT의 stride-1 window는 95 step이 겹쳐 state 전달이 자연스럽지 않다. 학습 절차를 바꿔야 한다(순서대로 학습, 잘린 BPTT). NSMT preprint의 "window를 넘는 기억" 주장은 이미 버렸다.
- **M4. head / 판독 바꾸기.** 마지막 token만 읽는 head(`head_pool last`) 등. 약점: attention이 여전히 전역 정보를 준다.
- **M5. 학습 방법.** 과거 복원 보조 손실(`aux_past`), 아이디어 B(Neocortex spike로 hippocampus 출력 복원) 등은 이미 시험했고 채택되지 않았다. 다른 타당한 학습 방법이 있는가?
- **M6. model은 그대로 두고 주장을 좁힘.** "PE 없이 순서 정보를 주는 T = N 경로, token별 T번 반복보다 싸고 정확" 정도로만 주장. 11 token은 이 좁은 주장과는 어긋나지 않는다.

## 6. 요청 (각 항목에 근거와 함께 답할 것)
1. 2절 / 3절 수치를 result file에서 다시 계산해 맞는지 확인하고, 틀린 것을 지적하라.
2. M0–M6 각각: (a) 결과가 좋게 나왔을 때 **어떤 문장**이 지지되는가, (b) 그 논리에 남는 허점(대조가 공정한가, 허수아비인가, 혼동 요인), (c) "타당한 설계"로 볼 수 있는가(선행 연구와의 관계 포함: 예컨대 RNN + attention 혼합, local attention, state space model, DH-SNN, Spike-driven Transformer, SeqSNN / iSpikformer), (d) 최소한의 결정적 실험과 필요한 대조, (e) 저장된 근거로 볼 때 실패할 가능성.
3. 내가 놓친 수정 후보가 있으면 제안하라(구조, 학습 방법, 평가 설정 모두). 단 "실험 protocol 자체"를 contribution으로 삼는 것은 제외한다.
4. 후보들의 순위와, **가장 먼저 해 볼 하나**를 고르고 이유를 써라. 4절의 준비 중 실험 결과가 어떻게 나오면 어느 후보로 가야 하는지(결정 규칙)도 제안하라.
5. code 수준 실현 가능성: M1, M2를 `classification/model.py` / SSA 구현에 넣을 때 바꿔야 할 곳과 위험(기본 경로를 bit 단위로 그대로 두는 방법 포함).
6. 내 분석에서 과장되었거나 틀린 곳을 지적하라.

형식: 맨 위에 "한 줄 결론"과 "나쁜 소식"을 먼저 쓰고, 그 뒤 항목별로. 심각도 표시(P1 = 논리가 무너짐, P2 = 고쳐야 함, P3 = 참고)를 붙여라.
