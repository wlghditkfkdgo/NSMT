# 설계 논의 (T) — (1) patch 32 + stride 32(겹치지 않는 token)를 MIT-BIH / ETT에서 시도할 가치, (2) 원래 contribution을 뒷받침할 dataset / task로 옮기는 실험

당신은 이 연구의 감사 에이전트입니다. **읽기 전용**으로 일합니다. 파일을 만들거나 고치지 말고 `NSMT/docs/ASSESMENT.md`에 덧붙이지 마십시오. 학습과 checkpoint 추론은 하지 않습니다(디렉터리 목록, 파일 읽기, 작은 계산은 됩니다). 답은 한국어로, 논문 용어는 영어로 씁니다. 내부 약어는 처음에 풀어 주십시오. 내 생각에 동의하지 않는 곳을 먼저 적어 주십시오.

## 사용자 요청 (2026-12-15 20:1x, 원문)
"1. 다음 실험으로는 우선 (가)를 해보자. 그리고 나서 우리가 처음에 주장했던 contribution을 뒷받침할 수 있는 데이터셋과 task로 바꿔보는 실험을 진행해보자. - 그리고 나서 (라) 시도"
"3. MIT-BIH 실험 혹은 ETT 실험에서 non-overlapped로 patch 32+stride 32를 시도해볼 가치가 있는지 감사 에이전트와 논의해줘."
- (가) = direct membrane query 대 late additive fusion(현재 token에서 만든 query로 attention을 한 뒤 Neocortex state를 attention 출력에 더함) × state 전달 유무 × relative position bias 끔 / 켬, 그리고 history 대신 내용과 무관한 위치만 query에 주는 대조. MIT-BIH token 11개, 5 seed. 내가 지금 구현 중이고 계획 감사는 따로 받습니다.
- (라) = 실험 없이 주장 문장을 다시 잡기.

## 자료 (저장소 HEAD `9cea663ae`)
- 저장소: `/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning`
- 기록: `docs/MODI_PROJECT_LOG.md`. 특히 `2026-12-15 07:14`(qa15 결과), `2026-11-29 14:48` / `21:37`(ETT 입력 96의 patch 길이 × stride 격자, suite `flif-v1-ett-pgrid`, P32 / S32 칸 포함), `2026-12-08 17:35`(ETT 최종 설정 결정), `2026-12-10`–`12-11`(입력 336, Sleep, MIT-BIH ablation), 10–11월의 CinC / PPG / Sleep-EDF / Exchange 순서 실험.
- 주장과 수치: `NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md`(2.2절 과제별 최종 설정, C1 / C3 주장, N01–N57).
- 이전 논의: `NSMT/nsmt_flif_v1/forecasting/qa_20261215/codex/{out_design_N, out_results_R}.md`.
- 과거 조사 보고서: `NSMT/reports/`의 `순서와 축적이 중요한 시계열 과제 후보.md`, `SNN 장기 기억 과제 재검토.md`, `MIT BIH 환자 단위 beat 문맥.md`, `ETT patch 길이 관행 조사.md`, `ETT에서 순서 정보 미사용 근거.md`.
- runner: `NSMT/nsmt_flif_v1/classification/scripts/run_mitbih4.sh`(env PATCH, STRIDE, LPAD, PE, VAL, COND), `NSMT/nsmt_flif_v1/forecasting/scripts/run_ett_dual.sh`(env PATCH, STRIDE 등). 두 runner 모두 PATCH=32 STRIDE=32를 이미 받습니다(STRIDE ≤ PATCH, STRIDE ≠ PATCH / 2 규칙; 내가 읽어서 확인).
- 로컬 data(내가 목록만 확인): UEA 다변량 분류 30개(`classification/dataset_pt/*.pt`, `classification/dataset/`; EigenWorms, SelfRegulationSCP1/2, MotorImagery, AtrialFibrillation, Heartbeat, SpokenArabicDigits, JapaneseVowels, InsectWingbeat 등), MIT-BIH 5-class beat csv(187 sample), CinC 2017(runner의 DATA=CINC2017), 예측(ETT, electricity, traffic, weather, exchange, illness), 이상 탐지(MSL, PSM, SMAP, SMD, SWaT). PPG와 Sleep-EDF는 과거 log에 실험이 있습니다(위치는 log에서 확인해 주십시오).

## 사용자가 이전에 정한 것 (제약)
- 논문 목표: 하나의 SNN model로 분류 / 예측 / 이상 탐지, T = N contribution, DNN보다 훨씬 낮은 전력, DNN에 가까운 정확도, 평균으로 수정된 Spikformer보다 낮은 전력에서 나은 성능(2026-11-18).
- SHD는 과제에서 뺌(10-21: native bin 때문에 T = N이 표준). **CinC는 11-04에 "기억 / T = N의 작은 보조 근거로만, 주 결과 아님"으로 정함** — 이번 요청이 "dataset / task를 바꾸자"이므로 CinC나 다른 과제를 주 결과로 올리는 안은 사용자에게 그 충돌을 분명히 적어 결정하게 해야 합니다.
- ETT 범위는 ETTh2 / ETTm2 × H96 / H720(10-14). 순서 실험에는 ETTh1 / ETTm1을 쓴 예외가 있음.
- energy는 syops 추정만. DNN 비교 행은 정해진 문헌 표.

## 질문 1 — patch 32 + stride 32 (겹치지 않는 token)
사실(내가 계산 / 확인):
- **MIT-BIH**: beat 187 sample. 끝 replication padding 한 stride를 붙이면 token 6개, 창 [0–31], [32–63], [64–95], [96–127], [128–159], [160–191](마지막 창의 5 sample은 복사값). 기준(patch 32 / stride 16)은 token 11개, 겹침 50 %.
- qa15(validation 단계): 같은 32 sample에서 끝점 수 11 / 24 / 46은 뚜렷한 평균 차이가 없었고(b11 − c32 −0.287, lp − c32 −0.007), 같은 끝점에서 token당 sample 수가 컸습니다(8 < 16 < 32). 겹침(0 / 50 / 75 %)은 sample 수와 함께 바뀌어 분리되지 않았습니다. P32 / S32는 "32 sample, 겹침 0 %"라서, 8-sample 0 % 겹침(c8)과는 sample 수만, 기준 11 token과는 겹침과 끝점 수가 다릅니다.
- **ETT**: 입력 96, P32 / S32 → token 4개(끝 padding 포함). 11-29 격자(그때 설정: head 정규화 없음, P8 / S4 기준)에서 P32 / S32 칸은 test가 ETTm2 −1.089 %, ETTh2 −1.167 %(P8 / S4 대비 MSE 상대 변화, 격자에서 test가 가장 좋은 축)였지만 validation은 −0.482 / −0.046으로 뽑히지 않았고, energy는 5.38 / 5.27 µJ(P8 / S4의 약 1/5)였습니다. 지금 ETT 최종 설정은 P8 / S4(token 24) + head weight decay 10 + head dropout 0.1입니다.
- 내 생각: (a) MIT-BIH에서는 energy가 줄고(token 11 → 6), qa15의 "끝점 수는 상관없고 sample 수가 중요"가 맞다면 정확도가 비슷할 수 있어 **효율 주장**에는 매력적이지만, Neocortex가 6 step만 돌아 **기억 주장**에는 불리합니다. (b) qa15의 "겹침 대 sample 수" 혼동을 일부 풀 수 있습니다. (c) ETT에서는 과거 격자에서 test가 좋았지만 validation이 고르지 않았고 recipe가 바뀌었습니다.

물어볼 것:
1. MIT-BIH와 ETT 각각에서 시도할 가치가 있습니까? (i) 효율 주장, (ii) 기억 / T = N 주장, (iii) qa15의 원인 분리, (iv) 사용자의 3-과제 목표 각각에 무엇을 더하고 무엇을 해칩니까?
2. 한다면 최소 설계: 조건(전체 model, 기억 없음, Neocortex 제거, 순서 섞기, Spikformer(DE), bias 끔 / 켬 중 무엇), protocol(validation 단계 VAL=1 vs 저장 protocol), seed 수, 판정 규칙의 뼈대, 비용 어림(token 11개 30 epoch 한 run = 1R), 실패 위험. (가) pool에 함께 넣는 것과 따로 하는 것 중 무엇이 낫습니까?
3. ETT에서 한다면 현재 최종 recipe(head wd 10 + dropout 0.1) 위에서 P32 / S32를 다시 재야 하는지, validation으로 고를 수 없었던 과거 사정을 어떻게 다룰지.

## 질문 2 — 원래 contribution을 뒷받침할 dataset / task
원래 주장(등록부 C1, v1): "the intrinsic dynamics of spiking neurons can act as the sequence memory of a spiking Transformer. By aligning the neuronal time axis with the token axis (T = N), a neocortical pathway integrates the patch sequence into its membrane potentials in a single pass, providing an order-aware context without positional encoding at a cost linear in the number of tokens." 그리고 C3(문맥이 길수록 Neocortex 기여가 커짐; 지금 철회 권고 상태).
지금까지: ETT(입력 96)와 Sleep에서 순서 / 기억의 정확도 이득 not shown, MIT-BIH(beat 하나)에서는 bias 없을 때만 이득이고 bias를 켜면 not shown, 입력 336의 이득은 첫 epoch checkpoint 문제로 잠정. 당신은 N / R에서 "global attention이 전체를 보면 고정 크기 state가 따로 나를 정보가 거의 없다", "bounded attention + 긴 prefix", "beat stream state 전달"을 말했습니다. 과거 보고서 `SNN 장기 기억 과제 재검토.md`의 제목도 "어텐션을 가려야 뉴런 상태의 기억이 보인다"입니다.

물어볼 것:
4. **후보 3–5개를 순위로.** 각 후보마다: (i) 왜 이 과제에서 token 사이 state가 구조적으로 필요한가(global attention + relative position bias가 쉽게 대신하지 못하는 이유), (ii) 그것을 보이는 결정적 대조(기억 없음, 순서 섞기 재학습, bias 켬, 위치만 준 query, attention 범위 제한, 같은 길이의 내용 없는 prefix 등), (iii) 로컬에 data가 있는가(직접 목록을 보고 확인), data 작업량, (iv) 비교할 DNN / SNN baseline(문헌 수치가 있는가), (v) 사용자 제약과의 충돌(3-과제 목표, CinC 결정, ETT 범위), (vi) 비용 어림과 실패 위험, (vii) 성공하면 어떤 문장이 생기는가.
   - 후보 예(당신이 더 나은 것을 찾아도 됩니다): ETT / 다른 예측 dataset에서 attention은 최근 구간만 보고 Neocortex만 긴 입력(336 / 720)을 읽는 구성; MIT-BIH를 record 단위 beat stream으로 다시 만들어 beat 사이 state를 전달(inter-patient, RR 문맥); CinC 2017 AF 분류(긴 record, rhythm 불규칙성 = 여러 beat의 축적이 필요); UEA의 긴 sequence(EigenWorms, SelfRegulationSCP, MotorImagery 등); 이상 탐지에서 긴 문맥.
5. **"처음 할 하나"의 설계 뼈대**: 조건 목록, 판정 규칙의 뼈대(뚜렷한 차이 / 채택 기준), 사전 예상을 어떻게 세울지, 필요한 code 변경(현재 code를 읽고 실현 가능성 표시), 기본 경로를 bit 단위로 보존하는 방법, 비용.
6. 사용자의 "원래 contribution"을 살리는 데 task 교체가 정말 필요한지, 아니면 (가) 결과에 따라 달라지는지 — (가)의 결과 경우별로 task 교체의 우선순위가 어떻게 바뀌는지.

## 답 형식
- 첫 줄: 질문 1의 결론 한 문장 + 질문 2의 1순위 한 문장.
- 나쁜 소식과 위험을 먼저.
- 표를 적극적으로 쓰십시오.
