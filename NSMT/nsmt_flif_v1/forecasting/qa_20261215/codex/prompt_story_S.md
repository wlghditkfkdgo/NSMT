# contribution 논의 4차 (S) — 세 축의 이야기를 "짜내어" 탄탄하게: 3번째 축 교체 또는 강화

당신은 이 연구의 감사 에이전트입니다. **읽기 전용**으로 일합니다. 파일을 만들거나 고치지 말고 `NSMT/docs/ASSESMENT.md`에 덧붙이지 마십시오. 학습과 checkpoint 추론은 하지 않습니다. 답은 한국어로, 논문 용어와 주장 문장은 영어로 씁니다. 내부 약어는 처음에 풀어 주십시오. 내 제안에 동의하지 않는 곳을 먼저 적어 주십시오.

## 사용자 요청 (2026-12-15 20:1x, 원문)
"2. 우선 contribution은 세 축으로 하되, 현재 너가 제안해준 (3)은 비교적 약한 주장인 것 같아. 최대한 모든 실험 결과와 구조적 novelty를 '짜내어' 스토리 텔링이 탄탄한 contribution을 제안해줘."
- 이전 요청의 조건이 그대로 유효합니다: 기준 model 기준, 3–5개가 아니라 이번에는 **세 축**, 근거가 조금 약하거나 표현을 조금 키우는 것은 허용, **실험 protocol(반증 절차 등)을 contribution으로 삼는 것은 제외**, 분명한 novelty, top-tier journal 리뷰어의 흥미.
- 사용자가 말한 (3) = 당신이 3차(R)에서 권한 **③ Competitive forecasting at low estimated synaptic cost**(ETT 16 설정, SpikF 대비 약 2.22 %의 추정 synaptic energy). 사용자는 이것이 약하다고 봅니다. 내 생각도 같습니다: 정확도는 문헌값 대비 소폭, energy는 다른 출처의 추정이고, 같은 틀의 Spikformer(DE)와는 energy가 같아 우리 구조의 효과가 아닙니다.

## 자료 (모두 저장소 안; HEAD `9cea663ae`)
- 저장소: `/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning`
- 실험 기록 전체: `docs/MODI_PROJECT_LOG.md` (2026-09 ~ 12-15; 마지막 항목 `2026-12-15 07:14`에 qa15 결과와 contribution 3차 정리).
- 주장 등록부와 수치 등록부: `NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md` (주장 T0, C1–C7, X1–X5; 수치 N01–N57; 실험 E1–E17).
- 이전 논의: `NSMT/nsmt_flif_v1/forecasting/qa_20261215/codex/{out_design_N, out_contrib_O, out_contrib_Q, out_results_R}.md`, 선행 연구 조사 `NSMT/nsmt_flif_v1/forecasting/qa_20261215/lit_novelty_check.md`.
- 과거 조사 보고서(참고): `NSMT/reports/` 아래 `pop LIF neuron 수학적 검증과 contribution.md`, `NSMT query 구조 개선 제안.md`, `NSMT 결합부 spiking attention 후보.md`, `NSMT 결합부 비attention 융합 후보.md`, `SNN 장기 기억 과제 재검토.md`, `순서와 축적이 중요한 시계열 과제 후보.md`.
- 원 논문(사용자 본인의 미출판 preprint): "Fast Spikes, Slow Trends: Neuro-Inspired Spiking Memory Transformer for Time-Series Analysis" (PDF는 local, Git 밖; 등록부 1–4절에 그 주장과 우리가 가져오지 않는 주장이 정리되어 있음).
- code: `NSMT/nsmt_flif_v1/classification/{model.py, layers.py, neurons.py}` (기준 model `rd_pop_lif_memd`).

## 지금까지의 3차 권고 (요약)
① Direct pre-reset membrane-state querying(핵심). ② Intrinsic within-window history representation(과제 이득은 token 설정과 relative position bias에 따라 다름; finding 둘: bias 효과의 구조 · token 의존성, 짧은 token에서 경로의 상대 이득 증가). ③ ETT의 낮은 추정 synaptic 비용.

## 내가 떠올린 3번째 축 후보 (반박하고, 더 나은 것을 찾아 주십시오)
- (i) **두 가지 spiking 시간의 결합("Fast spikes, slow trends")**: hippocampus는 spiking 시간을 같은 입력의 반복 step(T_h = 4)으로, Neocortex는 spiking 시간을 token 축으로 쓰고, 둘을 membrane query로 잇는다. 구조적 novelty 후보. 근거 후보: token별 4회 반복 대조(같은 Neocortex를 token마다 4 step 따로 돌림) 대비 +0.549 %p · energy 0.80배(bias 없음, 5 seed); Neocortex energy 몫 약 10.8 %; 과제 셋(분류 / 예측 / 이상 탐지)에서 같은 구조.
- (ii) **T = N single-pass의 효율**: "반복 step 없이 token당 한 step"이 반복 대조보다 싸고 같거나 나음 — (i)과 겹침.
- (iii) **multi-timescale population LIF neuron(C4)**: branch τ 4 / 8 / 16 / 32 + soma τ 2, membrane shortcut; 학습 전에도 과거를 담음(R² 0.72 / 0.70 / 0.68 vs state 전달 끔 0.40 / 0.23 / 0.15); τ 절반은 뚜렷한 차이 없음.
- (iv) **과제 범용성 + 효율**(C6): 하나의 구조로 MIT-BIH 분류, ETT 예측, 이상 탐지(AD는 약함).
- (v) 기전 분석 결과(probe, 개입) — 단, protocol 자체가 아니라 "발견"으로.
- (vi) 이번에 사용자가 정한 다음 실험의 결과에 따라 생길 축: (가) direct membrane query 대 late additive fusion(현재 token query로 attention 뒤 Neocortex state를 더함) × state 전달 유무 × bias 끔 / 켬, 그리고 history 대신 내용과 무관한 위치만 query에 주는 대조. 그 뒤 원래 contribution(time-as-token spiking memory)을 뒷받침할 dataset / task로 옮기는 실험.

## 답해 주실 것
1. **3번째 축의 최종 선택.** 위 후보와 당신이 찾은 후보를 표로 비교: novelty(가장 가까운 선행 연구 2–3개와의 차이; lit 조사 파일과 당신이 직접 확인한 것), 근거 수치(등록부 / raw에서 다시 확인), 약점과 리뷰어의 가장 강한 반론, 부풀릴 수 있는 범위. 그리고 하나를 고르거나, ③을 버리지 않고 강화하는 길(예: ③을 (i)과 합쳐 "dual-time-axis efficiency"로)이 낫다면 그렇게 제안해 주십시오.
2. **세 축 전체의 이야기(narrative arc).** problem(왜 지금의 spiking Transformer는 시계열에서 이것이 부족한가) → insight(무엇을 깨달았나) → mechanism(① ② ③이 어떻게 하나로 이어지나) → evidence(각 축의 최강 근거 2–3개) → honest boundary(무엇을 주장하지 않는가)의 흐름으로 한 단락씩. 세 축이 서로 독립 발명이 아니라 하나의 설계 원리의 세 면으로 읽히게 해 주십시오.
3. **각 축의 최종 문장**: (a) 리뷰어의 흥미를 끄는 가장 강한 문장 / (b) 현재 근거로 방어 가능한 문장 / 써도 되는 강조 / 쓰면 안 되는 것. qa15 결과(bias를 켜면 token 11개에서 다섯 gap 모두 not shown, 5 seed 순서 섞기 gap +0.434)를 반드시 반영.
4. **"짜낼 수 있는" 근거 목록.** 지금까지 log에 있는 결과 중 이야기에 쓸 수 있는데 3차까지 쓰지 않은 것(예: ETT에서 test 때 순서를 섞으면 오차가 커짐 [N21], 입력 336 결과, 과거 입력 개입, readout probe, Neocortex 발화율, 이상 탐지 결과, Sleep / CinC / PPG 결과, energy 분해 등)을 찾아 어느 축의 어떤 문장을 받치는지, 얼마나 약한지 표로 적어 주십시오. 수치는 log / 등록부에서 다시 확인해 주십시오.
5. **제목 2개와 abstract 전체(영어, 6–8문장)**, 그리고 introduction의 contribution bullet 3개.
6. **다음 실험((가)와 task 교체)의 결과에 따라 이야기가 어떻게 바뀌는지**: (가)에서 direct가 late fusion보다 뚜렷하게 나을 때 / 같을 때 / 나쁠 때, 위치만 준 대조가 기준 model과 같을 때 / 낮을 때, 새 task에서 기억 gap이 bias를 켜도 남을 때 / 사라질 때 — 각 경우의 축 문장 변화.

## 답 형식
- 첫 줄: 권고 구성 한 문장.
- 나쁜 소식(이야기에서 피할 수 없는 약점)을 먼저.
- 그다음 1 → 6 순서. 표를 적극적으로 쓰십시오.
