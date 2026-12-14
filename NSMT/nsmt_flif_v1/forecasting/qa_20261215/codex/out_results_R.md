**결과 감사 판정은 “정정 후 사용”이며, 수치와 등록 판정은 신뢰할 수 있지만 “위치 정보와 같은 역할”, “모든 gap 소멸”, “이중 해상도 우선”이라는 해석은 낮춰야 합니다.**

## (가) 결과 감사

먼저 동의하지 않는 부분부터 적겠습니다. P1은 핵심 주장에 영향을 주는 문제, P2는 해석·설계를 수정해야 하는 문제, P3는 표기·기록 문제입니다. 이하 LIF는 **Leaky Integrate-and-Fire**, BN은 **Batch Normalization**, Spikformer(DE)는 이 저장소의 **SpikeDE 기반 LIF 구현**을 뜻합니다. 차이는 모두 macro-F1의 percentage points(%p)입니다.

### 지적 목록

**1. [P1] “대부분 같은 종류의 순서·위치 정보”라는 결론은 현재 개입으로 식별되지 않았습니다.**

확립된 관찰은 **relative position bias를 제공하면 여러 대조가 더 크게 개선되고, 전체 model의 상대적 이득이 줄어든다**는 것입니다. 다음 문장까지가 적절합니다.

> **The tested relative position bias and the recurrent pathway exhibit partially overlapping task benefits.**

여기에는 중요한 대안 설명이 있습니다. 현재 attention에는 softmax가 없으므로, attention 출력의 spiking nonlinearity 이전에는

\[
Y=(sQK^\top+B)V=sQK^\top V+BV
\]

가 성립합니다. 여기서 \(B\)는 learned relative position bias입니다. **\(BV\)는 membrane query를 거치지 않는 별도의 value 혼합 경로**입니다. 따라서 bias의 효과는 위치 단서 제공뿐 아니라 content-independent temporal mixing, 출력 크기·발화 조건·gradient 경로 변경에서도 나올 수 있습니다. [실제 attention 계산](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/layers.py:274)

그러므로 gap 감소를 곧바로 **동일한 정보의 대체**, 특히 “Neocortex가 제공한 것의 대부분이 위치 정보였다”라는 정량적 설명으로 바꾸면 안 됩니다. 반면 **“위치 정보를 넘어서는 기억 내용의 정확도 이득은 확립되지 않았다”**는 결론에는 동의합니다.

**2. [P1] “c32에서도 모든 gap이 사라진다”는 표현은 고쳐야 합니다.**

bias 켠 c32의 기억 없음 대비 gap은 **+0.3836 %p, 3/3 양수, bar only**입니다. c8의 대응 gap **+0.3264**보다 오히려 평균이 조금 큽니다. 둘의 interaction은 **−0.0572**입니다.

정확한 표현은 다음과 같습니다.

> **With the bias enabled, no c32 gap meets the preregistered clear-benefit criterion, although the memoryless comparison retains a positive mean difference of 0.384 percentage points.**

11-token에서는 **5-seed 평균으로** 다섯 대조가 모두 전체 model 이상이라는 말이 맞습니다. 모든 개별 seed에서 그렇다는 뜻은 아닙니다.

**3. [P1] “원인은 token 수가 아니라 sample 수”는 배타적인 원인 판정으로 쓰기에는 강합니다.**

같은 24 끝점에서 8→16→32 sample이 일관되게 좋아진 것은 강한 관찰입니다. 그러나 다음을 동시에 바꿨습니다.

- overlap: 0→50→75%.
- 왼쪽 replication padding: 0→8→24 sample.
- embedding 입력 차원과 parameter 수.
- 각 raw sample이 여러 token에서 반복적으로 제공되는 정도.

또한 끝점 수 비교의 `no clear difference`는 **token 수 효과가 없다는 equivalence 결과가 아닙니다.** 예를 들어 p8−c8은 seed별 **−0.82/−0.49/+1.22**여서 평균 −0.03 뒤에 상당한 변동이 있습니다. p8/lp와 c8/c32의 마지막 끝점도 187 대 191로 다릅니다.

권고 문장은 다음입니다.

> **At fixed token endpoints, increasing samples per token together with the induced overlap and padding improved validation performance; increasing endpoint count did not produce a clear mean benefit under the tested configurations.**

**4. [P2] c8의 순서 섞기 결과는 “잘못된 history의 해로움”과 양립하지만, 그 설명 자체도 확정된 기전은 아닙니다.**

bias 켠 c8에서 기억 없음−순서 섞기는 **+0.8826 %p**입니다. 따라서 전체−순서 섞기 **+1.2090**을 온전히 유용한 기억의 이득으로 읽으면 안 된다는 지적은 맞습니다.

다만 순서 섞기 대조는 학습 때 sample마다 무작위 순열을 사용하고, 평가 때 하나의 고정 순열을 사용합니다. 잘못된 history 외에 **학습 난도 증가, 순열 분포 차이, 경로 간 정렬 손상**도 포함됩니다. 이것은 정상 model의 history만 교체한 순수한 평가 개입이 아니라 **별도로 재학습한 model 비교**입니다. [순서 섞기 구현](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/token_order.py:1)

또한 “기억 없음”도 current patch 내부의 시간 순서와 overlap 단서를 갖습니다. 제거되는 것은 **Neocortex의 token 간 state 전달**입니다.

**5. [P2] 낮은 발화율은 “bias 쪽에 학습이 기대었다”는 직접적인 증거가 아닙니다.**

전체 model의 평균 Neocortex 발화율 **0.08516→0.05903**은 맞습니다. 그러나 query는 spike가 아니라 **연속값 pre-reset membrane**입니다. 낮은 발화율을 적은 정보량이나 작은 query 기여와 동일시할 수 없습니다.

이전의 평가 시 bias 제거에 따른 **−10.16 %p**는 학습된 model이 bias에 민감하다는 근거입니다. 하지만 재학습 없이 한 경로를 제거하면 calibration과 activation 분포도 변합니다. 따라서:

> **The observations are consistent with co-adaptation to the bias-enabled computation, but do not establish that training preferentially assigns useful information to the bias pathway.**

c8에서는 전체 model도 bias로 **+1.4415 %p**를 얻습니다. 이 반례를 포함하면 “neuronal dynamics make positional bias redundant”는 사용할 수 없습니다.

**6. [P2] “짧을수록 이득이 크다”는 현재로서는 조건부 finding입니다.**

같은 validation protocol의 **c8 대 c32, bias off** 비교는 이를 지지합니다. 그러나 c8/c32의 validation 값과 Part B의 11-token test 값을 한 줄에 놓아 하나의 정량적 경향으로 주장하면 안 됩니다. 학습 자료량과 평가 split이 다릅니다.

또한 c16에는 대조들이 없으므로 **Neocortex gap이 patch 길이에 따라 단조롭게 변한다**는 결과도 없습니다. 확인한 것은 c8과 c32 두 조건의 차이입니다.

**7. [P2] parameter 수와 학습 recipe 차이는 숨기면 안 되지만, 모든 현상을 “parameter가 늘어서”라고 설명할 근거도 없습니다.**

bias 추가 parameter는 다음과 같습니다.

| 설정 | 전체 model, bias off | bias on | 증가 |
|---|---:|---:|---:|
| 11 token | 1,083,264 | 1,083,432 | 168 |
| c8 | 1,055,616 | 1,055,992 | 376 |
| c32 | 1,083,264 | 1,083,640 | 376 |

증가량은 작지만 **구조화된 temporal mixing parameter**라는 기능은 작지 않을 수 있습니다. 단순 parameter 수 설명과 positional mechanism 설명 모두 따로 검증해야 합니다.

Spikformer(DE)는 auxiliary loss weight **0.1**, 다른 model은 **0**입니다. 유효한 저장 recipe 비교이지만 architecture만의 효과는 아닙니다. Neocortex 제거 대조도 입력 embedding과 BN query 경로를 유지하므로 “전체 Neocortex 비용 제거”로 읽으면 안 됩니다.

### 수치 재계산

등록 판정기의 저장 행 선택 함수를 사용하지 않고 별도 parser로 읽었습니다.

- 새 결과 **93행**, 저장 비교 **51행**, 총 **144행**.
- 저장 **17조건의 등록 hash 일치**.
- 재현 **7행**, 허용된 `time_s/sha/dir` 외 field 일치.
- **158개 짝 비교·interaction**의 수치와 판정 JSON 일치.
- 판정 code와 test 사본은 Git object `6de61f99b`와 byte 단위 일치.
- 사전 등록 사본도 해당 commit에 그대로 존재.
- pool 사본에서 **START 100개, DONE(rc=0) 100개, 실패 0개** 확인.

**[P3] 사용자 표의 실질적인 산술 오류는 발견하지 못했습니다.** 다만 반올림한 평균끼리 다시 빼면서 생긴 것으로 보이는 두 표기는 고치십시오.

- bias on, 전체−순서 섞기: **−0.207460 → −0.207**, 기존 −0.208.
- bias on, 전체−기억 없음: **−0.135480 → −0.135**, 기존 −0.136.

소수 둘째 자리와 판정에는 영향이 없습니다.

Part B의 정확한 집계는 다음과 같습니다.

| model | bias off | bias on | on−off |
|---|---:|---:|---:|
| 전체 | 91.59204 | 91.65234 | +0.06030 |
| 기억 없음 | 91.31120 | 91.78782 | +0.47662 |
| 순서 섞기 | 91.15766 | 91.85980 | +0.70214 |
| Neocortex 제거 | 91.05484 | 91.65406 | +0.59922 |
| token별 4회 반복 | 91.04260 | 91.75616 | +0.71356 |
| Spikformer(DE) | 91.03704 | 92.05038 | +1.01334 |

| 전체−대조 | bias off | bias on | interaction: gap(on)−gap(off) |
|---|---:|---:|---:|
| 순서 섞기 | +0.43438, bar only | −0.20746, not shown | −0.64184, gap smaller |
| 기억 없음 | +0.28084, bar only | −0.13548, not shown | −0.41632, no clear interaction |
| 4회 반복 | +0.54944, shown | −0.10382, not shown | −0.65326, gap smaller |
| Neocortex 제거 | +0.53720, shown | −0.00172, not shown | −0.53892, gap smaller |
| Spikformer(DE) | +0.55500, shown | −0.39804, not shown | −0.95304, gap smaller |

Neocortex 제거 interaction의 음수 방향은 **4/5**입니다. 순서·반복·Spikformer interaction은 **5/5**입니다.

Part A 평균도 모두 확인됩니다.

| 조건 | 전체 | 기억 없음 | Neocortex 제거 | 순서 섞기 | Spikformer(DE) |
|---|---:|---:|---:|---:|---:|
| c8, bias off | 89.04777 | 87.09290 | 86.73753 | 86.91353 | 87.42707 |
| c8, bias on | 90.48923 | 90.16280 | 90.18293 | 89.28020 | 90.00673 |
| c32, bias off | 91.69500 | 91.10477 | 91.29583 | 91.04633 | 91.08480 |
| c32, bias on | 91.97967 | 91.59607 | 91.96043 | 91.94173 | 92.10100 |

요청하신 interaction은 다음과 같습니다.

| gap(c8)−gap(c32) | 기억 없음 | Neocortex 제거 | 순서 섞기 |
|---|---:|---:|---:|
| bias off | +1.36463, larger | +1.91107, larger | +1.48557, larger |
| bias on | −0.05717, no clear | +0.28707, no clear | +1.17110, larger |

tokenization interaction \((lp-p8)-(c32-c8)\)은 **+0.02230**, seed별 **+0.8284/+1.0052/−1.7667**입니다. 판정은 맞지만, 이 역시 상호작용이 없다는 증명은 아닙니다.

### summary·등록 label·예상 채점

**판정 script의 이번 출력에서 수정해야 할 계산·조건 매핑 오류는 발견하지 못했습니다.** 등록된 renderer로 summary 본문도 일치했습니다. [등록 규칙](/home/yschoi/codex_audit_qa15_20261215/R/files/prereg_entry_20261215_0141.md:70), [판정 code](/home/yschoi/codex_audit_qa15_20261215/R/files/summarize_qa15.py:460)

- **“samples per token (with the overlap that follows from it)” — 맞습니다.** c32−c8이 better이고 p8−c8이 worse가 아니므로 등록된 분기 그대로입니다. label 자체는 단일 원인 식별을 뜻하지 않습니다.
- **“monotone” — 맞습니다.** 두 단계가 각각 평균 양수이고 3/3 양수입니다.
- **“weak” — 맞습니다.** 방향 판정의 첫 조건인 c8 bias-on 기억 gap이 **bar only**입니다. 여기서 `dual resolution` 분기로 승격하면 등록 규칙을 사후 변경하는 것입니다.
- **반올림 경계 — 없습니다.** 표시 정밀도에 따른 판정 보류 대상이 없다는 뜻이며, 표본 불확실성이 없다는 뜻은 아닙니다.

사용자의 맞음/틀림 목록도 전반적으로 맞습니다. 다만 두 항목은 채점 방식을 다듬어야 합니다.

1. **[P3] 방향 label:** “1순위 예상은 틀렸고, 2순위 예상이 실현됐다”가 정확합니다. `weak`를 전혀 예상하지 못한 실패로 세면 부정확합니다.
2. **[P3] 3→5 seed:** “Neocortex 제거 판정이 바뀔 수 있다”는 가능성 언급은 엄밀한 이진 예측이 아닙니다. **실제로 경계를 넘은 비교를 특정하지 못했다**고 적는 편이 정확합니다.

순서 섞기의 **+0.6733→+0.4344**, 새 두 seed 평균 **+0.0760**은 맞습니다. **Part B의 열 가지 model−대조 verdict 중 이것만 바뀌었다**는 해석 5도 맞습니다.

### 결과 기록에 반드시 남길 한계

다음은 본문 또는 결과표에 가까이 있어야 합니다.

1. **Part A는 고정된 한 validation fold의 후보 선별 결과**입니다. 여러 조건을 비교한 뒤 선택한 효과는 별도 확인이 필요합니다. 마지막 epoch 점수이므로 이를 “best validation checkpoint 선택 효과”라고 부를 필요는 없습니다.
2. **Part A와 B의 학습 자료량·평가 자료가 다릅니다.** Part A의 test-file 점수도 이미 관찰했으므로 후속 설계에 대해 완전히 손대지 않은 test라고 할 수 없습니다.
3. **행 단위 stratified split이며 patient-disjoint 일반화를 검증하지 않았습니다.**
4. **B의 설정은 과거 test 결과를 보고 선택했습니다.** 새 seed는 새 test set이 아니며, 초기화·학습 순서 등 학습 난수의 안정성을 추가로 봅니다.
5. **0.5 %p·방향 수와 adoption bar는 운영 규칙**입니다. significance, equivalence, non-inferiority 검정이 아닙니다.
6. **overlap·padding·embedding 차원·끝점 범위·stride에 따른 물리적 decay 시간 변화**를 함께 기록해야 합니다.
7. **Spikformer(DE)의 aux 0.1, 순서 섞기의 학습/평가 순열 정책, 제거 대조의 잔존 경로**를 명시해야 합니다.
8. **syops는 synaptic-operation 기반 추정치**입니다. attention 행렬 연산과 population LIF의 과거 재합산 비용을 포함하지 않으며 실측 전력도 아닙니다.
9. **저장 행은 여러 commit에서 생성됐고 재현 gate는 seed 42만 재실행했습니다.**

이번 감사에서는 checkpoint·config artifact를 직접 검사하지 않았습니다. “93개 artifact 검사 통과”는 제공된 실행 기록의 주장으로 확인했습니다. 파일을 만드는 전체 test suite 재실행은 **not run**이며, 학습·checkpoint 추론·파일 생성·수정도 하지 않았습니다.

## (나) 설계 방향

**B를 더 이상 무조건 1순위로 권하지 않습니다.** N의 결정표에서 이중 해상도를 먼저 권할 핵심 전제는 **bias를 제공해도 기억 없음 대비 뚜렷한 이득이 남으나 절대 정확도가 낮은 경우**였습니다. 이번 결과는 그 전제보다 약한 **bar only**입니다.

아래 순위는 **현재 논문을 가장 적은 추가 비용으로 타당하게 만드는 우선순위**입니다. 새로운 memory task를 개발하는 순위와는 구분합니다.

비용의 `R`은 기존 11-token 30-epoch 학습 한 번에 해당하는 대략적인 단위입니다. 기록상 run 시간은 병렬 실행 조건에 따라 수십 분 수준이고, c8/c32 전체 model은 약 69분입니다. 같은 GPU에서 여러 run을 겹쳤으므로 이 시간을 그대로 GPU-hours로 합산하면 안 됩니다. 아래는 계획용 어림입니다.

| 순위 | 후보·타당성 | 성공 시 지지할 문장 | qa15가 바꾼 전망 | 결정적 대조·최소 규모·위험 |
|---:|---|---|---|---|
| **1** | **A: 구조 유지·주장 재정의.** 현재 바로 타당함. `intrinsic order-sensitive representation`이 `order code`보다 안전함 | **“A token-stepped neuronal pathway supplies order-sensitive membrane-state queries without an explicit positional module.”** | **좁은 주장의 적합성은 상승.** bias on의 11-token gap 전부 not shown. 별도의 useful-memory 주장은 약화 | 현재 좁은 구조 문장에는 **추가 0 run**. 순수 positional 역할까지 설명하려면 position-only state/query 대조 3–5R. 위험은 contribution의 크기와 선행 대비 차별성 |
| **2** | **G: query coupling 위치를 검증하고 필요하면 수정.** direct query 대 late additive fusion. 추가 후보이며 자연스러운 설계 비교 | **“Direct membrane-state queries provide a useful coupling interface between recurrent dynamics and spiking attention.”** | **검증 우선도 상승, 성공 가능성 상승은 아님.** 경로 제거 gap이 bias on에서 −0.0017이므로 query 연결 방식의 독립적 장점이 미확인 | coupling 위치 × state 전달 유무. 저장 direct 조건을 재사용하면 **새 10R**, 구현 약 반나절–하루. late fusion이 같거나 더 좋을 위험 |
| **3** | **C: 긴 prefix + 고정된 최근 attention 구간.** 실제 streaming·latency·memory 예산이 있으면 타당함 | **“Recurrent membrane states condition predictions on history outside a bounded attention context.”** | **직접 성공 확률은 미확인.** 현재 global attention에서 bias on gap이 약하다는 결과 때문에 이 질문의 필요성이 커짐 | full-prefix state, prefix-reset, 내용 없는 같은 길이 prefix, 작은 recurrent 대조, full-context attention. 3 seed pilot 약 **15–18 run**, 구현·검증 수일. 인위적 attention 제한, 우회 경로, query-only 병목 위험 |
| **4** | **B: 이중 해상도.** 타당하지만 현재는 약한 후보 | **“Fine-resolution neuronal integration supplies membrane queries at coarse attention endpoints.”** | **하락.** c8 bias-on 기억 gap +0.326, c32 +0.384; 짧은 token이 bias 이후 더 큰 기억 이득을 보이지 않음 | dual full, **32-sample patch-local history**, fine memoryless, 기존 11-token, bias-on Spikformer. 3 seed 총 **15 run 규모**, fine 경로로 run당 비용 상승. 새 경로 9 run만 추가할 수 있는 경우도 있음. 중복 문맥·시간척도·비용 위험 |
| **5** | **D: beat stream state 전달.** rhythm 문맥을 목표로 하면 가장 자연스러운 확장 중 하나 | **“Beat-spanning neuronal state supplies rhythm context for causal beat classification.”** | **직접 근거는 그대로 없음.** 단일 beat의 포화된 비교를 넘어갈 이유는 커짐 | 원본 record·timestamp 재구축, state 전달/beat-reset, 같은 문맥 recurrent·long-context 대조, RR interval feature 대조. 최소 약 **20–25 run** 전 데이터 작업 수일–수주. 계산비는 stream 길이 없이는 신뢰성 있게 산정 불가 |
| **6** | **F: bias dropout 등 학습 변경.** robustness 목적이면 타당함. 두 경로 사용을 강제하는 것 자체가 contribution은 아님 | **“Bias-path regularization improves the task accuracy or robustness of membrane-conditioned attention.”** | **약한 동기만 추가.** 발화율 감소·bias 제거 민감도는 co-adaptation과 양립하지만 dropout 효과를 예측하지 않음 | dropout 유무 × 전체/기억 없음/Spikformer, 고정 확률 하나부터. 3 seed **18 run**, 기존 대조 재사용 시 새 9R. gap만 커지고 절대 정확도 하락할 위험 |
| **7** | **E: c8+bias를 주 설정으로 채택.** 구조는 타당하지만 이번 채택 근거는 부족 | **“The recurrent pathway remains order-sensitive under short-token processing.”** | **하락.** b11 대비 −0.919, 비용 1.581배. 같은 token의 Spikformer 대비 validation +0.483이 test-file에서는 −0.226 | 저장 protocol의 전체·기억 없음·Spikformer 5 seed면 **15 run**, token 비용도 상승. 현재는 우선 집행 비권고 |

### C와 B에 추가로 필요한 설계 조건

**C는 local band만 켜서는 충분하지 않습니다.**

- 여러 attention layer를 통과하면 receptive field가 넓어집니다.
- 모든 위치를 평균 내는 head는 과거 위치의 정보를 직접 받습니다.
- 시간축 전체 BN 또는 normalization도 문맥 범위를 혼합할 수 있습니다.

따라서 “범위 밖 과거의 전달”을 주장하려면 **최근 구간에 대한 출력만 평가하고**, 그 출력의 모든 attention 경로와 normalization 범위를 추적해야 합니다. prefix-reset 대조만으로도 부족합니다. reset은 내용뿐 아니라 elapsed-step 정보를 바꾸므로 **같은 길이의 content-independent prefix 대조**가 필요합니다.

현재 187-sample beat에서 기억 gap을 만들기 위해 attention만 줄이면 설계 동기가 약합니다. 실제 causal prediction 또는 명시적인 attention 예산에서 정확도와 총비용을 함께 비교해야 합니다. segment recurrence와 positional encoding의 결합 자체에도 선행이 있으므로 새 contribution은 구체적인 membrane interface와 그 효용에 두어야 합니다. [Transformer-XL](https://arxiv.org/abs/1901.02860)

**B에 대한 사용자의 중복 정보 우려는 타당합니다.** 다만 실패를 증명한 것은 아닙니다. fine integration이 같은 raw samples의 다른 표현을 만들 가능성은 남습니다. 그것을 확인하는 핵심이 **각 coarse patch의 32-sample 범위만 fine step으로 처리하는 대조**입니다.

B를 실행한다면 다음을 고정해야 합니다.

- fine 끝점은 coarse 마지막 끝점 191까지 맞춘 **47 step**.
- stride 변화에 맞춘 **raw-sample 단위 decay 시간**.
- patch-local 대조의 모든 state와 입력 patch 지원 범위.
- 겹치는 patch를 다시 처리하는 대조의 실제 계산량.
- query는 선택된 coarse endpoint에서 읽되 중간 fine step은 실제로 모두 계산.

현재 과거 재합산 구현 때문에 Neocortex 비용이 step 수에 선형으로만 늘어난다고 가정할 수 없습니다.

### 가장 먼저 할 실험 하나

**G: bias를 켠 11-token에서 direct query coupling 대 late additive fusion의 짝 비교**를 먼저 하겠습니다. 목적은 현재 논문의 중심인 **state를 query로 연결하는 선택의 유용성**을 판별하는 것입니다.

대조 목록은 다음 네 조건입니다.

| 조건 | state 전달 | state 연결 위치 |
|---|---|---|
| 기존 전체 model | 유지 | direct membrane query |
| 기존 기억 없음 | 제거 | 같은 query interface |
| 새 late-fusion model | 유지 | current-token query로 attention 계산 후 state를 출력에 결합 |
| 새 late-fusion memoryless | 제거 | 같은 late-fusion interface |

bias-on Spikformer(DE)는 별도의 강한 성능 기준으로 함께 보고합니다. 두 경로의 width, 학습 recipe, normalization 방침을 맞추고, fusion scaling은 결과를 보기 전에 하나로 고정합니다. 활성 parameter와 실제 연산 차이는 그대로 기록해야 합니다.

**판정 규칙의 뼈대**

1. **주 비교:** direct recurrent−late-fusion recurrent. 평균 ≥+0.5 %p, 4/5 양수일 때만 `shown`.
2. **실용 기준:** 평균 ≥+0.1 %p와 비용 ≤1.5배를 별도 보고. `bar only`를 독립적인 우월성 주장으로 올리지 않음.
3. **기전 비교:** 각 연결 방식의 recurrent−memoryless gap과 그 interaction을 보고.
4. **주장 분리:** direct가 late fusion보다 좋아도, direct의 memoryless gap이 없으면 “memory improves accuracy”는 주장하지 않음.
5. **실패 시:** late fusion과 차이가 없으면 direct interface는 구체적인 설계 특징으로 남기고, 우월한 연결 방식이라는 주장은 하지 않음. late fusion이 개선되면 수정 후보로 후속 검증.
6. **일반화:** 같은 저장 protocol 결과는 설계 판별용입니다. 확정 성능 주장은 별도 고정 split 또는 dataset에서 확인.

기존 direct 10행을 재사용하면 **새 학습 10회**, 대략 **수 process-hours에서 열 시간 안팎**의 계획 규모입니다. 실행 병렬도에 따른 wall time은 별도입니다. 이번 감사에서는 실행하지 않았습니다.

### “11 token은 contribution과 어긋난다”에 대한 재평가

**어긋나는 것은 token 수보다 주장 문장입니다.**

- **“Membrane-state queries”**에는 11 token이 모순되지 않습니다.
- **“Intrinsic within-window history representation”**에도 모순되지 않습니다.
- **“Long-term memory improves prediction beyond positional information”**에는 지금의 과제·대조 결과가 부족합니다. token을 24개나 47개로 늘리는 것만으로 해결되지 않습니다.

현재 자료로 **정확도와 비용을 유지하면서 positional information 이상의 유용한 기억 이득까지 입증한 구조 수정은 없습니다.** 타당한 미검증 후보는 있지만, 이미 contribution을 뒷받침하는 성공한 수정처럼 제시할 수는 없습니다.

## (다) contribution 3차

**최종 권고는 여전히 세 축입니다.** 다만 ②의 성능 표현을 낮추고, bias와 tokenization 결과를 그 아래의 주요 finding으로 넣겠습니다. 세 개의 독립적인 발명보다 **하나의 interface를 구조·표현·성능과 비용으로 설명하는 구성**입니다.

### ① Direct pre-reset membrane-state querying

**(a) 강한 표현**

> **We turn accumulated neuronal state into attention control by directly using the pre-reset membrane potential of a token-stepped spiking pathway as the query, after BatchNorm alone, against spike keys and values.**

**(b) 방어 표현**

> **Our interface exposes the last recurrent spiking layer’s pre-reset membrane to attention without a separate query projection or query neuron. Earlier path-specific interventions establish a computational route from past inputs to later queries and predictions, while qa15 shows that the pathway’s accuracy advantage depends on positional-bias configuration.**

갱신해야 할 정확도 근거는 다음입니다.

| 전체−Neocortex 제거 | 이전 3 seed | 이번 5 seed |
|---|---:|---:|
| bias off | +0.6713 | **+0.5372, shown** |
| bias on | +0.0806 | **−0.00172, not shown** |

이것은 **경로 전체**의 비교입니다. pre-reset readout 자체의 우월성은 아닙니다. 이전 Q의 동일 interface 재학습에서 spike−pre-reset **−0.0839**, post-reset−pre-reset **−0.3389**였다는 한계는 그대로입니다. 해당 probe·개입 결과는 qa15에서 새로 반복한 것이 아닙니다. [이전 Q의 근거와 범위](/home/yschoi/codex_audit_qa15_20261215/Q/out_contrib_Q.md:1)

- **허용:** `direct neuronal-state conditioning`, `projection-free query interface`, `the state itself becomes the query`.
- **금지:** `pre-reset is the best readout`, `lossless memory`, `fully spike-driven communication`, 정확도 이득 전부를 query readout에 귀속.
- **가장 값싼 보강:** 위 G 실험. 새 late-fusion 두 조건 ×5 seed, **10R**.

### ② Intrinsic within-window history representation with configuration-dependent task benefits

**(a) 강한 표현**

> **A token-stepped spiking pathway exposes an intrinsic, order-sensitive history representation to attention, with task benefits that depend on token context and explicit relative position bias.**

**(b) 방어 표현**

> **In 11-token MIT-BIH without relative position bias, the model exceeds the order-shuffled and independent four-repeat controls by 0.434 and 0.549 macro-F1 percentage points over five seeds; only the latter meets the preregistered clear-benefit criterion. With the bias enabled, these differences become −0.207 and −0.104 points, and none of the five control comparisons shows a positive benefit under that criterion.**

従来の `0.673 and 0.629` は置き換える必要があります。

更新後の補足数値は次のとおりです。

- 기억 없음 대비: **+0.28084**, bias on에서는 **−0.13548**.
- 독립 4회 반복 대비 estimated synaptic energy: **0.80053배**, 즉 **19.95% 낮음**.
- 학습 전 history probe 등은 **표현의 존재**를 지지합니다. downstream에서 correct history가 필요하다는 증명은 아닙니다.

**허용되는 강조**

> **“Built-in history representation”**, **“memory by construction”**, **“order-sensitive within-window dynamics”**.

**이번 결과 뒤에 특히 피해야 하는 표현**

> **“Memory improves accuracy beyond positional information.”**  
> **“Explicit positional bias is redundant.”**  
> **“Neuronal dynamics replace positional encoding.”**

`memory improves accuracy` 자체를 모든 문맥에서 금지할 필요는 없습니다. 예를 들어 **bias-off c8의 명시된 memoryless 대조 대비 validation 이득**을 정확히 한정하면 보고할 수 있습니다. 금지해야 하는 것은 이를 model 전체의 일반적인 causal claim으로 사용하는 것입니다.

**가장 값싼 보강**

동일한 current-token 입력을 유지하면서 history 대신 **content-independent elapsed-position state**를 query에 제공하는 대조를 3 seed 추가하십시오. 정상 recurrence와 position-only state를 비교하면 “과거 내용”과 “진행 위치” 설명을 지금보다 직접적으로 나눌 수 있습니다. 대략 **3–5R**이며, normalization과 parameter 차이를 명시해야 합니다.

### bias 결과를 독립 contribution으로 올릴 수 있는가?

**“Neuronal dynamics supply the order code”라는 독립적인 방법·기전 contribution으로는 아직 올리지 않겠습니다.**

이유는 네 가지입니다.

1. 다섯 seed는 한 dataset·한 split의 반복입니다.
2. c8에서는 전체 model도 bias로 **+1.442** 개선됩니다.
3. bias의 \(BV\) 경로 때문에 순수한 정보 대체가 식별되지 않았습니다.
4. recurrence와 attention을 결합하여 positional embedding 없이 sequence를 처리하는 일반 원리에는 이미 선행이 있습니다. [R-Transformer](https://arxiv.org/abs/1907.05572)

다만 다음 **독립적인 empirical finding**으로 눈에 띄게 보고하는 것은 가능합니다. 최종 contribution 수를 늘리기보다는 ②의 핵심 결과로 두는 편을 권합니다.

> **The effect of relative position bias is architecture- and tokenization-dependent: it improves the five 11-token controls more than the full model, while substantially benefiting the full model under short-token processing.**

반드시 함께 공개할 결과는 다음입니다.

- 11-token bias on에서 다섯 대조의 **평균이 모두 전체 model 이상**.
- bias-on Spikformer(DE)가 bias-off 전체 model보다 **+0.45834 %p**, **5/5 높음**.
- 둘 다 bias on이면 Spikformer(DE)가 **+0.39804 %p**, **5/5 높음**.
- 첫 비교의 syops 비율은 전체 model/Spikformer가 **1.001배**로, 이 비교에서 의미 있는 추정 비용 우위도 없음.
- 위 정확도 차이들은 등록된 0.5 %p 문턱에는 미달하므로 `clearly superior`라고 표현하지 않음.

더 넓은 empirical contribution으로 승격하려면 최소한 **새 고정 dataset에서 전체/기억 없음 × bias off/on**을 재현해야 합니다. 5 seed면 **20 run**입니다. “실질적으로 추가 이득이 없다”까지 주장하려면 equivalence margin과 불확실성 평가도 사전 고정해야 합니다. 이것만으로 보편적인 positional-encoding 대체 원리가 성립하지는 않습니다.

### “짧은 token에서 이득 증가”는 어떻게 쓸 것인가?

**finding으로 쓸 수 있습니다.** 현재 방어 가능한 두 문장은 다음입니다.

**(a) 강조 표현**

> **Short-token processing amplifies the relative benefit of the recurrent pathway when explicit relative position bias is absent.**

**(b) 범위 명시 표현**

> **At 24 fixed endpoints in the validation study, reducing samples per token from 32 to 8 increases the full-model gaps over the memoryless, Neocortex-removed, and order-shuffled controls by 1.365, 1.911, and 1.486 percentage points without relative position bias. With the bias enabled, only the order-shuffled interaction meets the preregistered clear-difference criterion.**

이 finding은 **짧은 token의 절대 성능이 더 좋다는 뜻이 아닙니다.** 넓은 patch가 제공하는 국소 문맥을 잃었을 때 recurrent 경로가 손실을 일부 보완하는 설명과 양립합니다. c16의 gap을 측정하지 않았으므로 `monotonic increase in memory benefit`도 쓰지 마십시오.

가장 작은 확인은 새로운 고정 split에서 **c8/c32 × 전체/기억 없음 × bias off/on ×3 seed**, 총 **24 run**입니다. 같은 validation fold의 seed만 늘리는 것보다 일반화 판단에 도움이 됩니다.

### ③ Competitive forecasting at low estimated synaptic cost

qa15는 이 축의 근거를 강화하거나 약화시키지 않습니다. Q에서 확인한 수치와 provenance 제한을 그대로 유지해야 합니다.

**(a) 강한 표현**

> **Across 16 ETT dataset–horizon settings, membrane-conditioned spiking attention achieves competitive forecasting accuracy at approximately 2.22% of the archived synaptic-operation energy estimate for SpikF.**

**(b) 방어 표현**

> **Across 48 runs on 16 Electricity Transformer Temperature settings, our model averages 0.36817 mean squared error and 0.38038 mean absolute error, compared with SpikF’s published 0.37000 and 0.38188. Separately archived operation-based estimates average 20.13 and 907.99 μJ, respectively.**

여기서 SpikF는 **Spiking Fourier Network**이며 spiking Transformer baseline이라고 부르면 안 됩니다.

필수 제한은 다음입니다.

- 정확도 baseline은 문헌값이고 energy는 별도 구현의 추정치.
- SpikF의 12/16 energy 설정은 H720 checkpoint와 변경된 출력층을 사용.
- 45배 차이를 membrane query만의 효과로 귀속할 수 없음.
- actual power, latency, total-system energy의 45배 개선이 아님.
- 현재 구현의 population dynamics에 `linear-time`을 붙일 수 없음.

**가장 값싼 보강:** 학습된 H720 checkpoint가 있는 한 ETT 설정에서 attention 행렬 연산·population state 갱신·normalization까지 포함 범위를 맞춰 재계측하십시오. 이전 Q의 어림대로 **재학습 없이 약 1 GPU-hour 이내의 측정과 반나절 정도의 계측 작업**이 출발점입니다. 이번에는 수행하지 않았습니다.

### 제목과 abstract 갱신안

제목은 그대로 interface를 중심에 두겠습니다.

> **Membrane-State Queries for Spiking Attention in Time-Series Learning**

`Positional-Encoding-Free`, `Long-Term Memory`, `Beyond Positional Information`을 제목의 중심으로 올리는 것은 권하지 않습니다.

Abstract의 contribution 단락은 다음처럼 바꾸겠습니다.

> **We introduce a membrane-state query interface that directly exposes the pre-reset potential of a token-stepped recurrent spiking pathway to spike-key/value attention through batch normalization alone. The pathway provides an order-sensitive representation of within-window history, supported by earlier frozen-state probes and path-specific interventions. In five-seed 11-token MIT-BIH experiments without relative position bias, the model exceeds an independent four-repeat control by 0.549 macro-F1 percentage points while using 19.95% less estimated synaptic energy; its 0.434-point advantage over an order-shuffled control does not meet the preregistered clear-benefit criterion. These advantages are not established when the tested relative position bias is enabled, and a validation study shows that pathway benefits depend on token context. Across 16 ETT dataset–horizon settings and three seeds, the model achieves mean MSE and MAE of 0.3682 and 0.3804, competitive with SpikF’s published results. Under separately archived synaptic-operation accounting, its estimated energy averages 20.13 μJ, approximately 2.22% of the corresponding SpikF implementation estimate.**