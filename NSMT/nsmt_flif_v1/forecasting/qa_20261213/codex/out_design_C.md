**질문 6은 수정, 질문 7의 채택 규칙은 다시 설계, 150 run 일괄 실행은 단계별 실행으로 수정하는 것이 타당합니다.** 아이디어 B는 현재 결과대로 **채택하지 않는 판단을 유지**해야 합니다. Ablation에서 의존도가 커지는 것과 유용한 성능 기여가 커지는 것은 다릅니다.

먼저 확인된 문제는 다음과 같습니다.

- 현재 code는 아이디어 B와 순서 섞기·기억 없는 대조의 조합을 금지합니다. 제한을 풀어도 마지막 spike의 정렬 처리를 추가하지 않으면 보조 loss가 잘못 연결됩니다.
- Patch 32 / stride 4는 유용한 해결책 후보지만, token 수와 국소 문맥의 영향을 독립적으로 가르는 실험은 아닙니다.
- 90 epoch는 학습량뿐 아니라 cosine 경로와 기본 warmup까지 바꿉니다.
- “기준에서는 차이가 안 보이고 아이디어 B에서는 보임”은 **interaction이 있다는 증거가 아닙니다.**
- 같은 Neocortex 제거 model을 양쪽 대조로 쓰면, 기여의 interaction은 아이디어 B와 기준 model의 성능 차이로 환원됩니다.

확인한 checkout은 요청한 branch와 HEAD에 일치합니다. 파일 수정·학습·신규 평가·검사는 수행하지 않았습니다(**not run**). 아래에서 **code 확인**, **기록 확인**, **추론·제안**을 구분합니다.

---

**1. 질문 6 — MIT-BIH patch 원인 실험**

**(1) 판정: 수정**

세 개입은 유용하지만 각각의 질문을 좁혀야 합니다.

| 초안 조건 | 실제로 검사하는 질문 | 이 조건만으로 분리하지 못하는 것 |
|---|---|---|
| Patch 32 / stride 4 | 넓은 local context를 유지하면서 촘촘하게 처리하면 성능을 회복하는가? | Token 수, overlap, state의 실제 시간 간격, 경계 처리 |
| Patch 8 / stride 4 + attention scale 보정 | Attention gain을 낮추는 개입이 작은 patch 설정을 개선하는가? | 개선 원인이 key 개수 증가 때문인지, 일반적인 gain·gradient 조절 때문인지 |
| Patch 8 / stride 4 + 90 epoch | 더 긴 학습 schedule로 잔여 오차를 줄일 수 있는가? | Epoch 수만의 효과, 작은 patch에 특유한 최적화 문제인지 |

따라서 이를 **원인 후보를 좁히는 intervention study**로 등록할 수는 있지만, 세 원인을 완전히 분해하는 실험으로 등록하면 안 됩니다.

**(2) 고칠 점**

**P1 — 국소 문맥 비교에는 같은 token anchor를 사용하십시오.**

**Code 확인:** 현재 tokenization에서 끝에 한 stride를 replicate padding하면 patch 32 / stride 4는 40 token, patch 8 / stride 4는 46 token입니다. 같은 token 수가 아닙니다. [Tokenization 구현](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/model.py:658)

권고하는 주 비교는 다음입니다.

- 작은 patch의 **46개 anchor를 그대로 유지**합니다.
- 각 anchor에서 8 sample 또는 32 sample의 문맥을 읽습니다.
- 예를 들어 기존 8-sample patch의 끝점을 공통 anchor로 삼고, 넓은 조건은 그 끝점까지의 32 sample을 읽습니다.
- 왼쪽 경계 padding 규칙과 유효 sample mask를 고정하고 기록합니다.

이렇게 하면 token 수·순서·step 간격을 고정한 채 **추가 local context를 제공하는 효과**를 검사합니다. 첫 token들을 잘라 40개로 맞추는 방법은 피하십시오. 입력 앞부분의 실제 waveform까지 제거하는 별도 개입이 됩니다.

다만 넓은 context는 overlap과 입력 projection 크기도 바꿉니다. 따라서 결과는 “local context를 넓힌 embedding의 효과”입니다. 더 엄격한 비교가 필요하면 같은 32차원 입력 틀에서 바깥 sample을 가리는 대조를 둘 수 있지만, 이것도 관측되는 정보량과 유효 parameter 사용량은 달라집니다.

**Patch 32 / stride 4는 삭제할 조건이 아니라, 원인 분리 조건보다 실용적인 후보 설정으로 분류**하는 것이 맞습니다. 성공하면 “token이 많으면 반드시 나빠진다”는 설명을 반박할 수 있습니다. “많은 독립적인 시간 정보를 처리했다”는 주장은 할 수 없습니다.

**P1 — validation을 도입한다면 기준 run도 같은 split에서 다시 확보해야 합니다.**

**Code 확인:** `VAL=1`은 training CSV의 고정 stratified 5-fold 중 fold 0을 validation으로 사용합니다. 그러나 runner는 마지막에 test 평가도 실행합니다. Cosine 경로의 저장 checkpoint는 마지막 epoch입니다. 파일명 `best+model.pt`가 validation-best를 뜻하지 않습니다. [학습·split 처리](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/train.py:231), [runner](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/scripts/run_mitbih4.sh:244)

권고 protocol은 다음과 같습니다.

1. 고정 validation에서 원인 실험과 후보 선택을 수행합니다.
2. 이 단계에서는 자동 test 평가를 실행하지 않도록 합니다.
3. 최종 설정·epoch 규칙을 고정한 뒤 full training data로 재학습하여 test를 평가합니다.
4. 기존 full-training 결과와 validation을 떼어 학습한 결과를 paired comparison으로 섞지 않습니다.

이미 test를 여러 차례 본 이력은 새 validation으로 사라지지 않습니다. 이후 test 결과도 그 개발 이력을 밝히고, 완전히 독립적인 확인은 별도 holdout에서 해야 합니다. Patient ID가 확보된다면 group split을 우선 검토하고, 없다면 inter-patient generalization을 주장하지 않습니다.

**P1 — attention 보정은 “key 수를 맞춘다”보다 “합산 gain을 보정한다”로 정의하십시오.**

**Code 확인:** 현재 경로는 softmax 없이 \(QK^\top\)에 scale을 곱한 뒤 \(V\)와 곱합니다. Query는 BatchNorm을 거친 real-valued membrane입니다. [Attention 구현](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/layers.py:258)

따라서 \(11/46\)은 **각 key의 평균 기여가 비슷하다는 가정하의 합산 보정**입니다. Signed cancellation, key/value 발화 변화, overlap에 따른 상관 때문에 전류 크기가 정확히 기준 수준으로 돌아온다는 보장은 없습니다.

- `--attn_scale_mult=1`은 기존 연산 경로와 RNG를 그대로 유지하도록 구현·검증합니다.
- 위치 bias가 없는 현재 범위에서는 score 또는 `attn_lif` 직전 합산 전류에 곱하는 개입을 명확히 고정합니다.
- 학습용 고정 표본에서 합산 전류의 평균·RMS·분위수, threshold 부근 분포, attention 발화율, gradient norm을 함께 기록합니다.
- 이 조건이 성공한 뒤 **token 증가에 특유한 gain 문제**까지 주장하려면, 작은 token 설정에도 같은 축소 계수를 적용한 대조를 추가해 interaction을 봐야 합니다.

\(11/46\) 실패만으로 attention 크기 가설 전체를 기각하면 안 됩니다. 하나의 보정 방식이 실패한 것입니다.

**P1 — 90 epoch의 schedule을 명시하십시오.**

**Code 확인:** 기본 warmup은 전체 epoch의 비율로 정해져, 30에서 90 epoch로 바꾸면 warmup도 6에서 18 epoch로 바뀝니다. [Scheduler 구현](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/utils.py:220)

권고는 **peak lr 0.01 유지, warmup 6 epoch 명시, cosine 종료 90 epoch**입니다. 이를 “90-epoch schedule”로 부르고, 기존 30 epoch에 단순히 60 epoch를 덧붙인 실험으로 설명하지 않습니다. 실제 epoch별 lr도 보존해야 합니다.

처음부터 lr까지 낮추지는 마십시오. 낮은 lr은 별도 30-epoch 조건으로 분리합니다. 긴 schedule이 작은 patch에 특별히 필요한지 주장하려면 기준 patch의 긴 schedule 대조도 필요합니다.

**P2 — 빠진 요인은 먼저 측정하고, 필요한 것만 추가하십시오.**

- **시간 상수의 실제 시간 단위:** stride가 줄면 같은 token-step 시간 상수가 더 짧은 원신호 구간에 해당합니다. 이는 큰 patch·작은 stride 조건에서도 변합니다. Neocortex에 특유한 잔여 문제가 보이면 물리적 감쇠 시간 보존 대조를 추가할 가치가 있습니다. Branch만 보정하면 soma 동역학은 여전히 달라집니다.
- **Zero padding·pooling:** 완전히 zero인 patch 비율, 위치별 hidden norm과 분류 기여를 측정합니다. 작은 patch에서 train loss는 줄어도 validation이 회복되지 않는다면 우선순위가 올라갑니다.
- **Patch 16 / stride 16:** code상 12 token입니다. 기존 patch 16 / stride 8과 비교하면 patch 폭을 고정한 sampling-density 대조가 됩니다. 다만 11-token 기준과 정확히 맞춘 local-context 대조는 아니므로 첫 묶음의 필수 조건은 아닙니다.
- 소수 class F1·confusion은 필수 secondary outcome입니다. 개선이 어느 class에서 발생했는지 확인하되, 사후에 유리한 class만 주 결과로 바꾸지 않습니다.

**P2 — energy는 기존 판정과 추가 보고를 함께 유지하십시오.**

현재 syops에는 attention의 두 행렬곱이 포함되지 않습니다. Token이 늘어나는 실험에서 중요한 누락입니다. 기존 **syops 1.5배 채택 기준은 유지**하면서 attention 연산, neuron update 비용, peak memory와 latency를 별도로 보고해야 합니다. 이를 실제 하드웨어 energy 측정과 혼동하지 않습니다. [Energy 집계 범위](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/attn_ops.py:1)

**P3 — 첫 묶음에서 Spikformer(DE) 대조를 뒤로 미루십시오.**

Neocortex의 몫을 보려면 우선순위는 다음입니다.

1. 같은 tokenization의 기억 없는 대조.
2. 같은 tokenization의 Neocortex 층을 뺀 model—query는 embedding 입력 전류를 BatchNorm만 거친 값.
3. Spikformer(DE)는 구조적 비교 대상으로 추가.

Spikformer(DE)와의 차이를 순수한 state memory 효과로 읽을 수는 없습니다.

**(3) 기대효과와 가설별 해석**

| 관측될 결과 | 지지되는 설명 | 남는 한계 |
|---|---|---|
| 같은 46 anchor에서 넓은 context만 회복 | Local representation이 주요 병목일 가능성 | Overlap·projection 변화가 포함됨 |
| Attention 보정만 회복하고 전류·gradient도 안정화 | Attention gain 조절이 유효한 개입 | Token 수 증가가 유일한 원인이라는 증거는 아님 |
| 90 epoch에서 train CE와 validation F1 모두 개선 | 기존 schedule의 최적화 여유 부족 | Representation 병목도 함께 완화됐을 수 있음 |
| Train CE만 개선하고 validation은 유지·하락 | 학습 부족만으로 일반화 하락을 설명하기 어려움 | 과적합·class별 표현 문제 등을 추가 확인 |
| 넓은 context와 scale 보정이 각각 부분 회복 | 여러 요인이 함께 작용할 가능성 | 결합 조건을 보기 전 상가적 효과를 주장할 수 없음 |
| 많은 token에서 성능은 회복하지만 ablation gap은 작음 | 실용적 tokenization 개선 | Neocortex의 기여가 커졌다는 근거는 없음 |

**(4) 분석 방법·사전 판정 규칙**

주 결과는 seed별 **절대 macro-F1 차이**로 유지하십시오. 회복 비율은 보조 지표가 적절합니다.

\[
r_s=
\frac{\mathrm{F1}_{\text{개입},s}-\mathrm{F1}_{\text{작은 patch},s}}
{\mathrm{F1}_{\text{기준},s}-\mathrm{F1}_{\text{작은 patch},s}}
\]

Seed별 분모가 작거나 음수이면 평균 \(r_s\)는 불안정합니다. 그런 seed를 조용히 제외하지 말고 정의 문제를 표시하십시오. 주 회복 지표로는 **평균 차이의 비율**을 권합니다.

\[
r_{\mathrm{pooled}}=
\frac{\overline{\mathrm{F1}_{\text{개입}}-\mathrm{F1}_{\text{작은 patch}}}}
{\overline{\mathrm{F1}_{\text{기준}}-\mathrm{F1}_{\text{작은 patch}}}}
\]

제안하는 사전 규칙은 다음과 같습니다.

- 먼저 같은 split에서 작은 patch 하락이 기존 운영 기준을 충족하는지 확인합니다. 충족하지 않으면 “회복 원인” 판정은 보류합니다.
- **부분 회복:** \(r_{\mathrm{pooled}}\ge0.5\), 작은 patch 대비 평균 \(+0.5\) %p 이상, 적어도 2/3 seed 개선.
- **기준 대비 차이:** 기존 ±0.5 %p·방향 일치 규칙을 그대로 병기합니다.
- **성능 채택:** 기존 기준 대비 \(+0.1\) %p 및 syops 1.5배 이하를 유지합니다.
- “기준과 뚜렷한 차이가 없음”을 동등성 또는 non-inferiority로 부르지 않습니다. 정확도 유지 자체를 별도 목표로 삼으려면 허용 손실 margin과 불확실성 판정을 새로 사전 등록해야 합니다.

많은 token에서 Neocortex 기여가 커졌다는 주장은 다음 interaction이 필요합니다.

\[
(\text{많은 token의 기준−대조})
-
(\text{적은 token의 기준−대조})
\]

많은 token 쪽에서만 gap이 보였다는 사실로 대체할 수 없습니다. 이 비교에는 양쪽 모두 같은 split·학습 protocol의 대조가 필요합니다.

실행량은 다음처럼 단계화하는 것이 타당합니다.

- **첫 단계 12 run:** 기준, 작은 patch, 같은 46 anchor의 넓은 context, 작은 patch의 attention 보정 × 3 seed.
- **최적화 후속:** 진단 결과에 따라 긴 schedule 3 run. 필요하면 낮은 lr 또는 기준의 긴 schedule을 별도 추가.
- **후보 기여 확인:** 선택한 많은-token 설정의 기억 없는 대조·Neocortex 층 제거 대조 6 run.
- 적은-token과의 interaction까지 보려면 해당 대조도 같은 validation protocol로 확보해야 합니다. 기존 결과 재사용을 전제로 공짜로 계산하면 안 됩니다.
- 최종 full-training 재학습은 위 validation 실험 수와 별도로 셉니다.

**(5) 쓸 수 있는 주장 / 없는 주장**

- **가능:** “넓은 local context 또는 attention gain 보정이 많은-token 설정의 성능을 회복했다.”
- **가능:** “같은 tokenization에서 state 전달을 허용한 model이 대조보다 우수했다.”
- **불가:** “Token 40개이므로 40개의 독립적인 시간 단서를 처리했다.”
- **불가:** “A가 성공했으므로 patch 수 자체는 무관하다.”
- **불가:** “Neocortex가 있으므로 긴 시간 의존성이 필요하다는 것이 입증됐다.”

사용자 목표에 맞는 해결책은 **token 수 증가 자체가 아니라, 정확도·비용을 수용하면서 추가적인 시간 처리가 실제로 유용한 설정**입니다. 정확도만 회복되거나 ablation gap만 커지는 경우는 각각 별도로 보고해야 합니다.

---

**2. 질문 7 — 아이디어 B contribution ablation과 채택**

**(1) 판정: ablation 묶음은 수정, 채택 규칙은 다시 설계**

**기록 확인:** 아이디어 B는 MIT-BIH 평균 −0.19 %p, ETT \(R=+0.281\%\)로 기존 성능 채택 기준을 넘지 못했습니다. ETT 발화율 증가는 확인되지만, 세 dataset에서는 마지막 보조 MSE가 첫 epoch보다 커졌습니다. Target이 함께 변하므로 이것만으로 재구성 실패를 단정할 수는 없습니다. [결과 기록](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/docs/MODI_PROJECT_LOG.md:23270)

따라서 후속 질문은 **“아이디어 B가 어떤 의존 구조를 만들었는가?”**입니다. 아직 “성능에 유용한 contribution을 강화했는가?”와 같지 않습니다.

**(2) 고칠 점**

**P1 — 네 항목을 독립적인 네 contribution으로 세지 마십시오.**

| 대조 | 권고 해석 |
|---|---|
| 순서 섞기 | 같은 token과 state update 수에서 chronological order를 사용하는 효과 |
| 기억 없는 1-step 대조 | Token 사이 state 전달을 제거하고 충전 길이도 줄인 효과 |
| Token별 반복 입력 | 다른 token의 이력 없이 현재 token을 반복 처리하는 대체 동역학 |
| Neocortex 층 제거 | Neocortex의 층·neuron 변환을 추가한 전체 효과 |

`T=N`은 이 구현에서 state가 서로 다른 token을 순서대로 받게 만드는 구조입니다. 따라서 **순서·기억·T=N은 상당 부분 겹치는 가설**입니다. “네 개 중 두 개”를 독립적인 성과처럼 세면 증거를 중복 계산합니다.

**P1 — 반복 축 대조의 주 버전은 마지막 membrane query를 복사하는 방식으로 바꾸십시오.**

권고 정의는 다음입니다.

- Token마다 branch와 soma를 0에서 시작합니다.
- 같은 token을 Neocortex에 4번 입력하고 그 안에서만 state를 유지합니다.
- **마지막 반복의 reset 전 membrane**을 기존처럼 BatchNorm하고, hippocampus의 네 step에 복사합니다.
- Neocortex embedding과 membrane shortcut은 기준과 동일하게 유지합니다.

이 방식은 query 인터페이스를 고정하여 **inter-token accumulation과 intra-token settling**을 비교합니다.

초안의 per-step query는 별도 architectural variant로는 가능하지만 주 대조로는 부적절합니다. 동시에 다음을 바꾸기 때문입니다.

- Query가 hippocampus 반복 step마다 달라짐.
- Query BatchNorm이 모으는 통계 축.
- Neocortex의 초기 충전 단계와 hippocampus 반복 단계의 결합.

**Code 확인:** 현재 `q_direct`는 한 query를 반복 복사하고, `q_per_step`은 반복축 전체의 membrane을 BatchNorm합니다. [Query 경로](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/layers.py:258)

추가 원칙은 다음과 같습니다.

- 반복 수 1은 기존 기억 없는 대조와 일치해야 합니다. 우선 새로운 학습 조건보다 **구현 동등성 검사**로 사용합니다.
- 반복 수 4는 Neocortex의 처리량을 늘립니다. 전체 model의 계산량이 정확히 4배라는 뜻은 아닙니다.
- 반복 수를 token 수와 같게 하면 token마다 그만큼 반복하여 Neocortex update 수가 \(N^2\)가 됩니다. 주 대조로 권하지 않습니다.
- 같은 총 update 수로 token마다 한 번씩만 처리하는 대조는 이미 기억 없는 1-step 조건입니다. 계산량·충전량·이력 내용까지 모두 맞춘 완벽한 단일 대조는 없습니다.

**P1 — 거의 발화하지 않는 대조는 현재 model에서 다시 확인해야 합니다.**

2026-11-03의 거의 침묵하는 population 대조는 **CinC의 당시 query 구조**에서 나온 결과입니다. 이를 현재 reset 전 membrane query 구조에 그대로 적용하면 안 됩니다. [당시 기록](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/docs/MODI_PROJECT_LOG.md:5477)

현재 model에서는 다음을 구분해야 합니다.

- 중간층 spike가 작아 neuron 변환이 약해지는가?
- 마지막 spike가 작아 아이디어 B의 decoder 입력이 퇴화하는가?
- Membrane query 자체도 작아지는가?
- Query BatchNorm 후에도 분포 차이가 남는가?

최신 기록은 test 때 기억을 끄면 membrane 출력 크기도 줄어든다고 보고합니다. 하지만 이것도 **기억 없는 구조를 처음부터 학습한 대조의 결과와 구분**해야 합니다.

반복 수 4는 이 문제를 진단할 대조입니다. 발화가 반드시 충분히 회복된다고 가정하지 마십시오. 발화율에 맞추려고 threshold·시간 상수를 추가 조정하면 새로운 조건으로 등록해야 합니다.

**P1 — 아이디어 B의 spike 정렬을 반환 query와 함께 처리하십시오.**

**Code 확인:** 현재 보조 loss는 `time_block._last_spk`를 직접 읽습니다. 순서 섞기와 기억 없는 경로는 반환 query만 원래 배치로 복원합니다. 게다가 아이디어 B와 두 경로의 조합은 생성 시 거부됩니다. [조합 제한](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/model.py:1134), [각 대조의 배치 변환](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/model.py:1411)

필요한 정렬은 다음과 같습니다.

| 경로 | Decoder 입력 처리 |
|---|---|
| 순서 섞기 | 해당 forward의 동일한 inverse permutation으로 마지막 spike를 원래 token 위치에 복원 |
| 기억 없는 대조 | `[1, N·B, 1, D]`를 정확히 `[N, B, 1, D]`로 복원 |
| 반복 입력 대조 | 주 버전에서는 마지막 반복의 spike를 token별로 복원 |

반복축 spike 평균은 사용할 수 있지만, **binary spike를 rate representation으로 바꾸는 추가 개입**입니다. 주 버전에서 마지막 spike를 쓰면 기존 decoder 입력 정의를 더 잘 유지합니다. 평균을 택한다면 decoder 전·후 평균의 위치와 Dropout mask 규칙까지 명시해야 합니다.

Classification뿐 아니라 forecasting의 별도 loss 경로도 수정·검증해야 합니다. Shape assertion으로 broadcasting을 금지하고, marker tensor로 token/sample 대응을 검사하십시오. [Forecasting 보조 loss](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/forecast_wrap.py:115)

**P2 — 정렬이 맞아도 보조 학습 문제의 난도는 달라집니다.**

각 ablation의 hippocampus 출력을 target으로 쓰면 **online self-distillation이라는 알고리즘 정의는 유지**됩니다. 그러나 동일한 teacher를 비교하는 실험은 아닙니다.

특히 기억 없는 decoder는 현재 token의 표현만으로, attention이 결합한 전체 문맥의 target을 맞추려 합니다. 아이디어 B의 ablation이 나빠지는 이유가 **제한된 입력으로 어려운 target을 맞추라는 부담**일 수 있습니다.

따라서 다음을 보고하십시오.

- 원래의 dataset별 \(\lambda\)를 고정한 주 비교.
- Task loss와 보조 loss의 값뿐 아니라 Neocortex에 대한 gradient norm 비율.
- Target norm·variance 및 zero/평균 예측 대비 reconstruction 오차.
- 층별 spike·membrane 분포.

조건마다 \(\lambda\)를 다시 맞추면 “같은 아이디어 B의 ablation” 대신 “각 구조에 다시 튜닝한 방법”을 비교하게 됩니다.

**P1 — 같은 Neocortex 제거 model을 쓰는 interaction은 새 증거가 아닙니다.**

MIT-BIH에서 다음 항등식이 성립합니다.

\[
\begin{aligned}
&(\mathrm{F1}_{\text{아이디어 B}}-\mathrm{F1}_{\text{층 제거}})
-(\mathrm{F1}_{\text{기준}}-\mathrm{F1}_{\text{층 제거}})\\
&=\mathrm{F1}_{\text{아이디어 B}}-\mathrm{F1}_{\text{기준}}.
\end{aligned}
\]

ETT의 로그비에서도 공통 대조가 소거됩니다. 따라서 층 제거 결과를 재사용하는 것은 타당하지만, 이를 **아이디어 B의 contribution 강화에 대한 독립적인 한 표**로 세면 안 됩니다.

**(3) 기대효과와 해석**

| 관측될 결과 | 해석 |
|---|---|
| 아이디어 B의 순서 ablation gap이 더 크고 interaction도 일관됨 | 아이디어 B가 chronological order에 대한 의존을 강화했을 가능성 |
| 기억 없는 1-step에서만 gap이 커지고 4-step 반복에서는 사라짐 | 다른 token의 기억보다 충전·발화·표현 생성 조건이 설명할 가능성 |
| 두 기억 없는 대조에서 모두 gap 증가, 과거 내용 진단도 일관됨 | Inter-token state 사용 증가를 지지하는 추가 근거 |
| 원 model 성능은 그대로인데 아이디어 B의 ablation만 크게 악화 | 도움이 되는 contribution 증가와 ablation 취약성 증가를 구분할 수 없음 |
| 발화율만 증가하고 성능·interaction·과거 내용 사용은 불명확 | Spike 활성화 증가만 확인 |

**(4) 분석 방법·사전 판정 규칙**

각 ablation에 대해 다음 세 가지를 함께 제시해야 합니다.

1. 기준 model의 ablation gap.
2. 아이디어 B의 ablation gap.
3. 두 gap의 paired interaction.

“한쪽만 문턱을 넘음”은 interaction 판정으로 사용하지 않습니다.

ETT에서는 기존 **산술 상대 변화 \(R\)**를 각 성능 비교에 계속 사용하고, interaction에는 사전 정의한 로그비를 사용할 수 있습니다.

\[
g_{\text{model},c}
=100\log
\frac{\mathrm{MSE}_{\text{model}}}
{\mathrm{MSE}_{\text{model의 ablation }c}},
\qquad
I_c=g_{\text{아이디어 B},c}-g_{\text{기준},c}.
\]

이 정의에서는 \(I_c<0\)이 아이디어 B 쪽 gap 증가입니다. 이를 기존 \(R\)과 같은 통계량처럼 표기하지 마십시오.

통계적 해석은 다음으로 제한하는 것이 맞습니다.

- MIT-BIH 3 seed는 평균·개별 값·범위를 보여주는 exploratory evidence입니다.
- ETT는 dataset별 세 seed 결과와 전체 평균을 함께 보고합니다. 12쌍을 독립적인 12 dataset처럼 취급하지 않습니다.
- Dataset 하나를 제외했을 때 interaction 방향이 유지되는지 보고합니다.
- 기존 ±0.5 %p·±1% 문턱은 **운영 기준**으로 유지할 수 있지만 statistical significance나 non-inferiority로 부르지 않습니다.
- Primary interaction은 **순서 대조 하나**로 고정하고, 기억 없는 대조와 반복 입력은 해석을 보완하는 secondary analysis로 두는 것을 권합니다.
- 여러 primary hypothesis를 유지하고 formal testing까지 하려면 다중 비교 보정과 추가 반복 계획이 필요합니다.

**채택 규칙은 다음처럼 분리하십시오.**

- **성능 방법으로 채택:** 기존 정확도·MAE/MSE·energy 기준 유지. 현재 아이디어 B는 미달.
- **Mechanistic variant로 보존:** interaction과 추가 진단이 일관되면 보조 실험 대상으로 보존.
- **논문의 기본 model로 변경:** “ablation gap이 커졌다”만으로 변경하지 않음.

“어느 과제에서도 worse가 아니므로 안전하다”는 조건도 부족합니다. Worse 판정을 받지 않았다는 것은 허용 가능한 손실 이내임을 입증한 것이 아닙니다. 특히 기존 결과를 본 뒤 **정확도 개선에서 기여 가시성으로 채택 목표를 바꾸면 사후 목표 변경**입니다. 새 목표를 별도로 사전 등록할 수는 있지만 이전 미채택 결과를 뒤집는 방식으로 사용하면 안 됩니다.

**66 run은 처음부터 필요하지 않습니다.**

저장 protocol과 대조를 재사용할 수 있다는 전제에서 다음 순서를 권합니다.

- 먼저 아이디어 B의 **순서·기억 없는 대조만** 수행합니다.
- ETTh1 / ETTm1의 H720 × 3 seed에서 두 조건이면 **12 run**입니다.
- MIT-BIH 두 조건 × 3 seed를 더하면 **18 run**입니다.
- 전체 ETT로 확장하고 빠진 기준 순서 대조를 보충하면 이 핵심 묶음은 **36 run**입니다.
- 기준·아이디어 B의 반복축 대조에 해당하는 나머지 **30 run은 진단 결과에 따라 후속 실행**합니다.

위 숫자는 저장 protocol 재사용 시의 수입니다. MIT-BIH를 새 validation protocol로 옮기면 기준·아이디어 B 원 model·기존 대조도 같은 split에 맞춰야 하므로 추가 run이 필요합니다. 질문 6과 공통 조건은 한 번만 실행하고 manifest에서 공유하십시오.

**(5) 쓸 수 있는 주장 / 없는 주장**

- **가능:** “보조 feature regression이 model의 순서 또는 state 개입에 대한 민감도를 바꾸었다.”
- **조건부 가능:** “같은 query 인터페이스에서 token 간 누적은 token 내부 반복보다 유리했다.”
- **불가:** “T=N 자체가 시간 정보를 학습한다는 독립적인 네 번째 contribution이 입증됐다.”
- **불가:** “발화 증가가 유용한 memory 증가를 뜻한다.”
- **불가:** “Ablation이 더 크게 망가졌으므로 더 좋은 model이다.”

---

**3. 전체 실행 계획**

**(1) 판정: 하나의 사전 등록과 scheduler는 가능, 150 run 자동 일괄 실행은 수정**

질문 1·3·5의 상세 조건은 이번 요청에 없으므로 해당 run의 필요성까지 승인할 수는 없습니다. 이번 범위에서는 **66 run을 전부 먼저 배정할 근거가 부족**합니다.

**(2) 고칠 점**

**P1 — 최초 사전 등록에 단계별 실행 조건과 중단 규칙을 포함하십시오.**

권고 순서는 다음입니다.

1. Code·배치 정렬·gradient 검사와 신규 경로 smoke.
2. 기존 protocol의 재현 점검 2 run.
3. 저장 checkpoint의 학습 없는 평가와 energy 보완 집계.
4. 질문 6의 원인 분리 실험.
5. 질문 7의 작은 핵심 묶음.
6. 사전 조건을 충족한 후속 학습.
7. 최종 설정 고정·확인 평가·요약.

학습 없는 평가를 먼저 하는 것은 타당합니다. 다만 그 결과로 사전 등록에 없던 조건을 고르면 **후속 계획의 변경 사항을 추가 기록하고**, 최초 계획과 구분해야 합니다.

**P1 — 재현 2 run은 기본 경로의 gate입니다. 신규 경로 검사를 대신하지 않습니다.**

필수 검사는 다음과 같습니다.

- 모든 새 옵션이 기본값일 때 기존 출력·gradient·optimizer 동작 보존.
- 저장 아이디어 B 경로의 forward·보조 loss·gradient 재현.
- 순서 복원과 token/sample reshape 정확성.
- 반복 수 1과 기존 기억 없는 대조의 동등성.
- 보조 loss 단독 backward가 Neocortex·decoder에만 전달되는지.
- Training과 eval 간 보조 loss·임시 spike 상태가 섞이지 않는지.
- Classification과 forecasting 모두에서 동일한 정의인지.
- 새 설정을 저장하고 다시 읽었을 때 token 수·옵션·checkpoint 출력 재현.

모두 0인 출력이 일치하는 검사는 충분하지 않습니다. 실제로 입력·state 변화에 반응하는 표본을 포함해야 합니다.

**P1 — 현재 pool의 종료만으로 성공 판정하지 마십시오.**

**Code 확인:** `gpu_pool2.sh`는 job의 반환값을 출력하지만, 실패 후에도 다음 job을 처리합니다. 이전 driver는 주로 단계 끝의 결과 수와 summarizer로 이를 보완합니다. [Pool 구현](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/scripts/gpu_pool2.sh:27)

필요한 것은 다음입니다.

- Job별 성공·실패·중단 상태와 반환값 보존.
- 예상한 condition·dataset·split·seed 조합과 결과의 정확한 일대일 대응.
- 실패한 선행 단계에 의존하는 후속 학습을 시작하지 않는 gate.
- 남은 queue와 이미 실행한 job을 구분하는 immutable manifest.
- 실행 중 queue를 외부에서 덮어쓰지 않기.

**P1 — SHA 규칙의 범위를 명확히 하십시오.**

- 신규 실행은 승인한 동일 snapshot과 일치해야 합니다.
- 저장 결과는 suite별로 사전 등록된 과거 SHA를 허용합니다.
- 저장 checkpoint의 학습 SHA와 새 평가 code의 SHA를 별도로 기록합니다.

“전체 표에 SHA가 둘 이상이면 실패”로 구현하면 정상적인 저장 결과 재사용도 거부합니다. 이전 summarizer도 신규 실행과 저장 suite의 SHA를 구분합니다. [기존 검증 방식](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/summarize_fabk.py:13)

**P2 — 실패 조건에 설정·선택 protocol을 추가하십시오.**

기존 누락·중복·NaN·SKIP 검사 외에 다음도 포함해야 합니다.

- 데이터·split hash, token anchor·padding 규칙 불일치.
- 예상 밖 warmup·epoch·batch size·head 설정.
- 보조 loss shape 불일치 또는 의도하지 않은 broadcasting.
- 잘못된 checkpoint 선택, validation/test label 혼동.
- 설정이 다른 저장 대조의 혼입.
- 정밀도가 부족한 반올림 결과만으로 경계 판정.
- 결과나 checkpoint 경로 충돌.

원래 허용하지 않은 조건을 실행한 뒤 “비슷한 설정”으로 묶어 판정하면 안 됩니다.

**P2 — 긴 token 조건은 training peak memory로 slot 수를 결정하십시오.**

Backward·optimizer state를 포함한 peak memory를 측정하고, 같은 GPU의 두 run을 함께 고려해야 합니다. 4 GPU·8 slot을 모든 조건에 고정하지 마십시오. 실행 시간 비교는 동시 부하가 통제된 별도 측정에서 수행합니다.

**P3 — 실행 기록은 canonical log에 남기십시오.**

새 기록은 사용자 지침대로 root의 `docs/PROJECT_LOG.md`에 append-only로 남겨야 합니다. 이번에 읽은 `docs/MODI_PROJECT_LOG.md`는 과거 근거입니다. 기존 local 변경은 보존하고, 실행 시에는 선택한 base commit과 실행 snapshot을 명확히 고정해야 합니다.

**(3) 기대효과와 가설**

이 순서는 **실패하기 쉬운 조합을 먼저 검증하고, 기존 결과로 답할 수 있는 질문을 정리한 뒤, 해석 가능한 학습만 추가**하게 합니다. 특히 성능 개선 근거가 아직 없는 아이디어 B에 가장 큰 학습량을 먼저 투입하는 일을 줄입니다.

**(4) 분석 방법·사전 판정 규칙**

하나의 manifest에서 각 비교에 다음을 지정하십시오.

- Primary / secondary 여부.
- 재사용 가능한 저장 대조와 그 provenance.
- 같은 split에서 필요한 신규 대조.
- 다음 단계로 넘어가는 조건.
- 실패 시 보류되는 판정.
- 기존 성능 채택 판정과 별도의 mechanism 판정.

최종 표에는 **“뚜렷한 차이 / 채택 / mechanism 해석”을 별도 열**로 둡니다. 효과가 안 보이는 결과와 구현 실패로 판정할 수 없는 결과도 구분해야 합니다.

**(5) 쓸 수 있는 주장 / 없는 주장**

- **가능:** “사전 등록된 단계별 절차에서 특정 개입과 interaction을 관측했다.”
- **불가:** “150 run을 수행했으므로 원인을 충분히 분리했다.”
- **불가:** “기본 model 재현 두 건이 통과했으므로 모든 신규 ablation이 정확하다.”
- **불가:** “여러 후보 중 test가 좋은 설정을 골랐지만 마지막 epoch를 썼으므로 test selection은 없었다.”