# dataset 탐색 (Z) — 우리 contribution을 더 직접적으로 검증할 수 있는 dataset / task

당신은 이 연구의 감사 에이전트입니다. **읽기 전용**으로 일합니다. 파일을 만들거나 고치지 말고, `NSMT/docs/ASSESMENT.md`에 덧붙이지 마십시오(append 금지). 학습과 data 내려받기는 하지 않습니다.
- 답은 한국어로 쓰고, dataset 이름 · 논문 용어는 영어로 씁니다. 내부 약어는 처음 나올 때 풀어 주십시오.
- dataset의 사실(표본 수, 길이, sampling rate, class, 분할 protocol, license / 접근 조건, 대표 baseline 수치)은 **web search로 원문(논문, 공식 page, PhysioNet / UCR / UEA page, 공식 GitHub)을 확인하고 URL을 붙여** 주십시오. 확인하지 못한 값은 "확인 못 함"으로 두고 기억으로 채우지 마십시오.
- 내 제안이나 사용자의 전제에 동의하지 않는 곳을 먼저 적어 주십시오.

## 사용자 요청 (2026-12-16, 원문 그대로)
> 4. Sleep dataset과 CinC과 같이 우리 모델의 contribution을 더 직접적으로 검증할 수 있는 다른 데이터셋이 있을지 감사에이전트와 탐색해줘.

같은 메시지에서 사용자가 정한 논문의 큰 줄기(원문):
> Neuron의 시간 별 상태 업데이트에 맞추어 token 입력하여 시간처리능력 적극 활용 -> 시계열의 시간 정보 학습(순서, 축적 등등 다양한 측면에서) -> 이를 population LIF neuron(Spike-DE 영감) 을 활용해서 다양한 해상도로 하나의 patch를 학습할 수 있도록

Introduction 흐름: 시계열의 본질은 시간적 의존성 → SNN은 시간 동역학을 가짐 → 데이터 시간과 뉴런 시간을 정렬(token-wise neuronal state update) → 과거를 얼마나 오래 기억? (multi-timescale population LIF: reset 없는 branch τ 4 / 8 / 16 / 32 token + reset soma) → 그 기억을 어떻게 활용? (membrane-guided spiking attention: 마지막 Neocortex 층 soma의 reset 전 membrane을 BN만 거쳐 attention query로) → NSMT.

## 자료
- 저장소(읽기 전용): `/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning`, 이 branch 최신 commit `1561e94f5`. `git show 1561e94f5:<path>`로 읽으십시오.
  - 실험 기록 `docs/MODI_PROJECT_LOG.md`, 주장 · 수치 등록부 `NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md` v0.3.30.
- 사본: `/home/yschoi/codex_audit_qa16_20261215/Z/files/` — 이전 dataset · task 조사 보고서와 노트(`순서와 축적이 중요한 시계열 과제 후보.md`(11-26), `SNN 장기 기억 과제 재검토.md`(11-11), `MIT BIH 환자 단위 beat 문맥.md`, `ETT에서 순서 정보 미사용 근거.md`, `ETT patch 길이 관행 조사.md`, `pop LIF neuron 수학적 검증과 contribution.md`와 각 notes 폴더).

## 이미 시도한 dataset (내 요약; log 행 번호는 commit `1561e94f5`의 `docs/MODI_PROJECT_LOG.md` 기준 — 원문으로 확인해 주십시오)
- **CinC 2017 (ECG AF 리듬, 가변 길이)**: 10-19 ~ 10-30(행 1184–4355 부근). NSMT 계열이 Spikformer식 hippocampus 단독(T = 4)에 −3.9 ~ −5.3 %p로 짐; 원인 분석(행 3340): 긴 문맥은 필요(마지막 4 s만 주면 −6.1 %p)하나 token 순서는 거의 불필요(섞어도 −1.5 %p), 순서 섞어 재학습(행 3590)에서 Spikformer식은 점수가 같음 → CinC는 순서에 보상하지 않음. 11-25 사용자 결정: 발표 baseline이 너무 높아 main result로 어려움(행 11518).
- **SHD / SSC (spiking audio)**: 사용자가 10-21 제외(행 1749–1760): "SHD는 이미 spiking time step과 data의 time step을 일치할 수 있는 데이터 포맷 … T=N 효과를 주장할 수 있는 task가 아닌 것 같아." → **event / spike로 이미 주어진 dataset은 제외**(우리 주장은 연속값 시계열을 token으로 나눠 neuron 시간에 맞추는 설계).
- **PPG-DaLiA (심박 회귀, Log-NCDE 전처리)**: 10-28 ~ 10-30, 긍정 근거 없음 → 보류(행 3465–3917, 4199).
- **Speech Commands, Sleep-EDF-20(epoch 안 / 사이), MIT-BIH, PTB**: 11-26 ~ 11-27 진단용 GRU / Transformer로 순서 · 축적 확인 시험(행 11664–12304). Speech Commands: 순서 몫이 GRU에만 있고 섞은 token으로 학습한 Transformer가 원 순서와 0.23 %p 차이; Sleep-EDF epoch 사이: 축적이 앞 4 epoch에서 포화, spectrum front end(SLEEPPSD)에서는 통과(행 11931); MIT-BIH 환자 단위 + 과거 beat(MBIP)는 바닥 효과로 답 없음; PTB 약한 후보.
- **Sleep-EDF SNN 비교**: 11-26 ~ 11-28(행 11977–12848). query form이 key/value form보다 좋았으나 같은 lr에서는 차이 줄어듦; Neocortex 순서 · 기억 몫 "차이 없음"이 많음; 11-30 (가) 첫 단계(행 14126)에서 기억 / 순서 대조 대비 채택 기준 통과이나 뚜렷한 차이는 MIT-BIH 순서 하나.
- **ETT(ETTh1/h2/m1/m2), MIT-BIH(행 단위 stratified fold), AD(SMD / MSL / SMAP / PSM)**: 현재 논문 과제. ETT는 문헌상 · 우리 측정상 순서를 flat head가 읽고 body의 순서 의존이 약함(행 13737 등). **E18(12-16, 행 26496–)**: ETTh2 H96 bounded attention에서 Neocortex가 attention 창 밖 prefix를 state로 들고 오면 경계 reset보다 오히려 나빠짐(history utility 실패). MIT-BIH 11 token에서는 relative position bias를 켜면 Neocortex 관련 gap이 모두 보이지 않음.
- 11-26 조사(`순서와 축적이 중요한 시계열 과제 후보.md`)의 결론: 발표된 근거로 세 조건(순서 · 축적 입증, 신뢰할 baseline, 작은 model 도달 가능)을 모두 만족하는 benchmark는 찾지 못함. 추천하지 않음 목록(UEA 긴 dataset, PTB-XL · CPSC 2018 · Chapman, CHB-MIT, UCI-HAR류, AD benchmark, Metr-la · Pems-bay, Exchange · ILI, C-MAPSS)과 그 이유를 확인하고, 이번에 다시 볼 이유가 있는지 판단해 주십시오.
- 주의: qa17 등록 label에 "no dataset / length / bias search to rescue the structure"가 있습니다. 이번 탐색은 사용자의 새 요청입니다. 새 dataset을 쓴다면 "구조를 살리는 탐색"이 아니라 미리 등록한 검증으로 보이게 하는 조건(예: 시도한 모든 dataset 보고, 판정 규칙 사전 고정, 실패 문장 사전 작성)을 함께 제안해 주십시오.

## 찾는 것
"우리 contribution을 더 직접적으로 검증"을 다음 셋으로 나눠 봅니다. dataset마다 어느 것을 시험할 수 있는지 표시해 주십시오.
- **V1 시간 정렬 · 순서 · 축적:** token을 neuron step에 순서대로 넣는 것이 의미 있는 과제 — 표본 안 token 순서를 섞어 **재학습**하면 떨어지고, 기억 없는 대조(memoryless)·위치만 주는 대조(position-only, learned position table)·relative position bias를 켠 Spikformer식이 그 격차를 쉽게 메우지 못할 것으로 기대되는 과제. 단, attention이 모든 token을 보는 구조에서 neuron state가 무엇을 더 주는지가 핵심이므로, "attention + 위치 정보로 풀리는 순서"와 "누적 · 적분이 필요한 정보"(예: 사건의 횟수 · 간격 · 누적 양, 느리게 변하는 상태의 추정)를 구분해 주십시오.
- **V2 multi-timescale:** 한 token(patch) 안 · 여러 token에 걸쳐 서로 다른 시간 척도의 구조가 함께 있어 τ 4 / 8 / 16 / 32 branch(token 단위)의 다중 history horizon이 도움이 될 과제. 단일 τ / 다중 τ, τ 범위 대 token 길이 비교가 의미 있는 과제.
- **V3 membrane-guided attention:** attention이 "현재 token 내용"만으로는 알 수 없는 맥락(누적된 state)에 따라 다른 token을 골라야 하는 과제(예: 앞선 맥락에 따라 같은 패턴의 의미가 바뀌는 경우).

조건:
- 연속값 시계열(event / spike로 이미 주어진 data 제외 — 사용자 결정).
- 신뢰할 수 있는 공개 baseline(ANN과 가능하면 SNN; 표준 분할 protocol)이 있을 것. 우리 model은 작다(parameter 0.05–1.1M, MIT-BIH emb 384, ETT emb 32–64).
- 이 서버에서 다룰 수 있는 규모(GPU 4개 공유, run당 수십 분 ~ 수 시간). 접근 조건(PhysioNet credentialed 등)도 표시.
- 진단(학습 전에 dataset이 순서 · 축적을 요구하는지 싸게 확인하는 방법)이 가능할 것: 예를 들어 이미 쓴 방식(진단용 GRU / Transformer를 원 순서와 섞은 순서로 재학습, 문맥 길이 자르기).
- 통제된 합성 과제(예: 순서를 바꾸면 답이 바뀌는 과제, 여러 시간 척도의 누적이 필요한 과제)도 보조로 제안할 수 있으나, 사용자는 "dataset"을 물었으므로 실제 dataset을 주로 답하고 합성은 따로 표시하십시오.

## 질문
1. 후보 dataset 표(최소 8개, 최대 15개): 이름 | 과제 | 신호 · 길이 · sampling rate · 표본 수 | 표준 분할과 대표 baseline(URL) | V1 / V2 / V3 중 무엇을 시험할 수 있는가와 그 이유 | 순서 · 축적이 필요하다는 발표된 근거(있으면 URL, 없으면 "없음") | 우리 model에 맞는 tokenization 예(patch 길이, token 수) | 접근 조건 · 규모 | 위험(이미 attention + 위치로 풀릴 가능성, baseline 격차, 우리가 시도했던 것과의 관계).
2. 순위 상위 3개와 이유. 각 후보에 대해 학습 전 진단(어떤 대조, 몇 run, 통과 기준)과, SNN 비교(우리 model vs Spikformer(DE) bias 끔 / 켬, 기억 없음, position-only, 순서 섞어 재학습, 단일 τ 대 다중 τ)에서 contribution을 직접 지지한다고 읽을 결과 / 지지하지 않는다고 읽을 결과를 미리 적어 주십시오.
3. Sleep-EDF와 CinC에서 우리가 얻은 결과(위 요약과 log)를 보면, 같은 성격의 dataset을 더 찾는 것이 contribution 검증에 도움이 되는지, 아니면 V1–V3를 겨냥한 과제 구성(예: 같은 dataset에서 문맥 길이 · token 길이 · bias를 정해진 대로 바꾸는 설계)이 더 직접적인지에 대한 판단.
4. 추천하지 않는 dataset과 그 이유(특히 이번에 사용자가 기대할 법한 것: PTB-XL, UCR / UEA archive, HAR, EEG(BCI) 등).
5. 확인하지 못한 것 목록.
