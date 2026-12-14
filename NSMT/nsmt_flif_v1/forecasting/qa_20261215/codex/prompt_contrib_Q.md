# contribution 논의 2차 (Q) — 선행 연구 조사 결과를 놓고 주장 3–5개를 확정

당신은 이 연구의 감사 에이전트입니다. **읽기 전용**으로 일합니다. 파일을 만들거나 고치지 말고 `NSMT/docs/ASSESMENT.md`에 덧붙이지 마십시오. 학습은 하지 않습니다. 답은 한국어로, 논문 용어와 주장 문장은 영어로 씁니다. 내부 약어를 쓰면 처음에 풀어 주십시오.

## 배경
- 사용자 요청(2026-12-15, 6번) 원문: "지금까지의 모든 실험 결과들을 총합해서 **기준 모델을** 기준으로하여 '아주 매력적인 contribution'으로 주장할 수 있는 최소 3가지에서 최대 5가지 주장내용과 그에 따른 근거(조금 약해도 됨. 주장하거나 살짝 부풀릴 수 있는 방법이 있다면 상관없음)들을 '감사 에이전트와의 논의'를 통해서 정리해줘. '탑 티어 저널'에서 리뷰어가 흥미를 끌 수 있는 주장들로 구성해줘. — 제외할 것: 실험 프로토콜 제안을 'contribution'으로 삼는 것은 제외해줘. — 논리적으로, 그리고 분명한 novelty가 있는 학술적 contribution을 준비해줘."
- 기준 model: pop LIF (나) = `rd_pop_lif_memd`(hippocampus spiking self-attention + token마다 한 step 도는 Neocortex population LIF, 마지막 layer의 reset 전 membrane을 BatchNorm만 거쳐 attention query로 사용; MIT-BIH token 11개, relative position bias 없음).
- 1차 논의의 당신 답: `/home/yschoi/codex_audit_qa15_20261215/O/out_contrib_O.md` (세 contribution 권고: token-aligned intrinsic sequence representation / direct pre-reset membrane query coupling(핵심) / ETT의 낮은 추정 synaptic energy).
- 설계 논의의 당신 답: `/home/yschoi/codex_audit_qa15_20261215/N/out_design_N.md`.
- **새 자료 — 선행 연구 조사:** `/home/yschoi/codex_audit_qa15_20261215/Q/lit_novelty_check.md` (조사 에이전트가 web에서 약 45건 검색; V = 초록이나 본문 page를 열어 봄, NV = snippet이나 기억. 주 세션은 원문을 다시 열지 않았음). 요지: (A) "neuron time = token index"는 원리로는 이미 있음(SeqSNN, SpikeGPT, spiking state space model, R-Transformer / Temporal Fusion Transformer). (B) membrane → query 결합은 부분적으로 있음(recurrent state를 query로: Bahdanau, DA-RNN; spiking attention의 history-conditioned query: TIM, IJCAI 2024; ST-SSA). "token마다 한 step 도는 recurrent spiking layer의 reset 전 membrane을 projection과 query neuron 없이 query로, key / value는 spike" 조합은 찾지 못함. (C) "recurrent 경로가 있으면 relative position bias가 이득을 주지 않는다"는 비-spiking에서 원리가 알려져 있고, spiking에서 이 관찰 자체는 찾지 못함. 반례: CPG-PE가 Spike-RNN에서도 이득, SpikeSCR에서 RoPE가 이득.
- 저장소: `/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning` (HEAD 6de61f99b). 주장 등록부와 수치: `NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md`. 기록: `docs/MODI_PROJECT_LOG.md`.
- **지금 도는 실험(결과 아직 없음):** MIT-BIH에서 (i) relative position bias를 켠 순서 섞기 / token별 반복 대조, (ii) 모든 gap의 seed 3 → 5 확장, (iii) token 24개(8 / 16 / 32 sample)에서의 Neocortex 대조와 같은 token의 Spikformer(DE). 사전 등록은 log의 `2026-12-15 01:41` 항목. 결과가 나오면 3차 논의에서 근거 숫자를 갱신합니다. 이번에는 **그 결과에 따라 달라지는 부분을 표시**해 주십시오.

## 내가 제안하는 최종 구성 (반박해 주십시오)
조사 결과를 반영해 1차의 세 개를 다음 네 개로 다시 짰습니다.

1. **(핵심) Membrane-state queries: a direct neuronal-state-to-attention interface.** token마다 한 step 도는 recurrent spiking layer의 reset 전 membrane potential을 query projection과 query neuron 없이 attention query로 쓴다(key / value는 spike). 근거 후보: Neocortex 제거 대조 대비 +0.67 %p(bias 없음, 3 seed), 뒤 query만 바꾸는 개입에서 예측이 바뀜, reset 전 membrane이 spike보다 과거 token을 더 잘 드러냄(R² 0.797 대 0.721, 27 / 27), 같은 경로에서 reset 후 / spike readout과의 정확도 차이는 뚜렷하지 않음, query 경로의 Linear와 LIF를 없앰.
2. **A token-stepped multi-timescale spiking path as an intrinsic order and history code beside parallel spiking attention.** (1차의 "token-aligned …"를 조사 판정에 맞춰 좁힌 것.) 근거 후보: 순서 섞기 대비 +0.67 %p, token별 4회 반복 대비 +0.63 %p이면서 energy 0.80배, 학습 전 동역학만으로 과거 2–4 token R² 0.72 / 0.70 / 0.68(state 전달을 끄면 0.40 / 0.23 / 0.15), 10 token 전까지 R² 0.897.
3. **Neuronal dynamics as an implicit positional code: an explicit relative position bias adds nothing on top of the membrane path.** bias 효과: 기준 model −0.03 %p, 기억 없음 +0.48, Neocortex 제거 +0.57, Spikformer(DE) +0.89(MIT-BIH, 3 seed). 약점: bias를 켠 Spikformer(DE)가 기준 model보다 0.38 %p 높음; ETT에서는 식별되지 않음; 반례 문헌(CPG-PE가 Spike-RNN에도 이득).
4. **Competitive long-horizon forecasting at about 2 % of the estimated synaptic energy of the spiking Transformer baseline.** ETT 16 설정 × 3 seed: MSE 0.3682 대 SpikF 0.3700, MAE 0.3804 대 0.3819, energy 20.1 대 908.0 µJ.
- (선택 5) "memory by construction": 고정된 여러 시간척도 branch만으로 학습 전부터 과거를 담고, τ를 절반으로 해도 뚜렷한 차이가 없음 — 2번에 합칠지, 따로 세울지.

## 답해 주실 것
1. **최종 3–5개의 확정.** 위 네 개(+선택 5)를 그대로 둘지, 합치거나 뺄지. 3번을 "contribution"으로 올려도 되는지, 아니면 1 · 2번 아래의 finding으로 두어야 하는지 — 조사의 반례(CPG-PE, SpikeSCR)와 bias 켠 Spikformer(DE) 결과를 근거로 판단해 주십시오. "실험 protocol을 contribution으로 삼는 것"은 사용자가 제외했습니다.
2. **각 주장의 최종 영어 문장 두 가지:** (a) top-tier 리뷰어의 흥미를 끄는 가장 강한 문장, (b) 현재 근거로 방어 가능한 문장. (a)와 (b)의 차이가 "표현의 선택"인지 "근거 없는 확대"인지 표시하고, (a)를 쓰려면 필요한 최소 추가 근거를 적어 주십시오.
3. **novelty 문장.** 각 주장에 대해 "가장 가까운 선행 연구 2–3개와의 차이"를 한두 문장으로. 조사 파일의 선행 연구 중 당신이 직접 확인할 수 있는 것은 확인하고, 조사 판정에 동의하지 않는 곳을 짚어 주십시오. 특히 TIM(IJCAI 2024)과 "Neural Dynamics Self-Attention"(arXiv 2603.19290), ST-SSA가 1번의 novelty를 얼마나 깎는지.
4. **근거 표.** 각 주장마다 지금 쓸 수 있는 근거(수치, 출처 파일), 약점, 리뷰어의 가장 강한 반론과 그에 대한 답. PAPER_DRAFT 등록부나 raw 결과에서 수치를 다시 확인해 주십시오(틀린 숫자가 있으면 고쳐 주십시오).
5. **"살짝 부풀리기"의 경계.** 사용자는 약한 근거나 약간의 과장을 허용했습니다. 그래도 리뷰에서 역효과가 나는 지점이 있습니다. 각 주장에서 (i) 써도 되는 강조(비교 대상 · 범위 · 지표의 선택, 표현), (ii) 쓰면 안 되는 것(결과를 숨기거나 근거와 다른 사실 진술)을 나눠 주십시오. 예: bias를 켠 Spikformer(DE) 결과를 본문에서 빼는 것, "sub-threshold", "linear-time"(현재 구현은 과거 증분을 다시 더함), "strongest published baseline".
6. **제목과 한 단락 pitch.** 위 구성으로 논문 제목 후보 2개와 abstract의 contribution 단락(영어, 4–6문장)을 써 주십시오.
7. **가장 값싼 보강 실험.** 주장마다 하나씩, 리뷰어 신뢰를 가장 크게 올리는 실험(비용 어림 포함). 지금 도는 실험이 이미 덮는 것은 제외하고, 그 결과에 따라 달라지는 것은 조건을 붙여 주십시오.
8. **요청 2와의 연결.** 사용자는 "token 11개는 contribution과 어긋난다"고 봅니다. 당신이 1순위로 꼽은 dual resolution(hippocampus token 11개 유지 + Neocortex를 더 촘촘한 step으로 읽고 coarse token 끝점의 membrane만 query로)이 성공한다면, 위 주장들 중 무엇이 어떻게 더 강해지고 novelty 문장이 어떻게 바뀌는지 적어 주십시오("neuron time과 attention token 수를 분리한다"는 주장이 선행 연구와 구별되는지 포함).

## 답 형식
- 첫 줄: 권고하는 최종 구성 한 문장.
- 그 다음 주장별로 (문장 a / b, novelty, 근거, 약점과 반론, 부풀리기 경계, 보강 실험).
- 마지막에 제목 · pitch, 요청 2와의 연결, 지금 도는 실험 결과에 따라 바뀌는 부분의 목록.
