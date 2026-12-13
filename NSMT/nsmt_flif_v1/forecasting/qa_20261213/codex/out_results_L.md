**판정: 여섯 항목 모두 “고쳐서 사용”입니다.** 기본 시간상수 유지, reset 전 membrane 유지, 아이디어 B 미채택이라는 결정은 유지할 수 있습니다. 다만 수치 범위 오류와 equivalence·mechanism·원인에 대한 과장을 수정해야 합니다.

| 항목 | 판정 | 핵심 수정 |
|---|---|---|
| 요청 1 | 고쳐서 사용 | 실제 시간상수 offset과 그 학습 parameter를 구분하고, ETT에서도 나타난 이동을 반영 |
| 요청 3 | 고쳐서 사용 | linear decodability를 정보 보존·정확도 우월성으로 확대하지 않기 |
| 요청 5 | 고쳐서 사용 | “부분적 겹침과 일치”로 한정하고 seed 민감도 및 architecture 비교의 한계 명시 |
| 요청 6 — validation 단계 | 고쳐서 사용 | 회복 결과와 원인 식별을 구분하고, 남은 confound와 비용 명시 |
| 요청 7 | 고쳐서 사용 | gap 감소를 성능 변화로 분해하고 contribution의 적용 범위 제한 |
| 진단 | 고쳐서 사용 | 집계 단위·범위 수정. J 수정의 전체 checkpoint 재검증 완료 주장은 보류 |

파일은 만들거나 수정하지 않았습니다. 이하 “초안”은 [entry_interp_draft.md](/home/yschoi/codex_audit_qa13_20261213/L/entry_interp_draft.md)를 가리킵니다.

**확인된 수치와 검증 범위**

- 새 raw 191행과 저장 비교 대상에서 판정용 **273행—ETT 192행, MIT-BIH 81행—을 대조**했습니다. 원 RESULT로 판정 부분을 다시 계산한 모든 비교, 채택 기준, interaction, recovery, rounding-boundary 결과가 decision JSON과 일치했습니다. 재현용 두 RESULT도 해당 기준 조건과 일치합니다.
- 판정 Markdown은 decision JSON에서, 진단 Markdown 5개는 각각의 JSON에서 메모리 안에서 재생성했으며 모두 원문과 일치했습니다.
- 진단 **186행**의 RESULT payload와 weight hash 기록은 원 RESULT 및 decision manifest와 일치했습니다. 저장값만으로 가능한 schema·등식·범위 검사에서 모순을 찾지 못했습니다.
- 초안 3절의 MIT-BIH bias 개입 표 12개 값, ETT bias 전체 제거 평균, 요청 1·3·5·6·7의 주요 학습 차이와 판정은 맞습니다. 아래에 별도로 적은 반올림·범위 오류는 수정해야 합니다.

초안 4절의 **“맞음?” 판정 자체는 사전 등록 기준대로 유지할 수 있습니다.**

| 사전 예상 | 재계산 결과 | 초안 판정 |
|---|---|---|
| recall에서 연속값 readout이 spike보다 높고 차이 ≥0.05 | reset 전−spike는 27칸 중 24칸이 ≥0.05 | 일부 틀림 — 맞음 |
| class probe 순서가 일정하지 않음 | 9 checkpoint 모두 spike > reset 후 > reset 전 | 틀림 — 맞음 |
| ETT ‘위치만’ 평균 변화의 절댓값 <1% | 네 model 중 세 개 충족 | 3/4 — 맞음 |
| ETT ‘상수만’ 평균 변화 >0 | 네 model 모두 충족 | 맞음 |
| bias 전체 제거: Spikformer >3%, 전체 model <1% | +6.134%, +2.363% | 앞만 맞음 |
| attention 덧셈 비 ≥10인 짝이 10개 이상 | 12/12, 11.670–14.894배 | 맞음 |
| 포화 branch <10%; 모든 run의 최대 학습 parameter 절댓값 <1 | 1/168; MIT-BIH 세 run은 1 초과 | 각각 맞음 / 틀림 |
| model×dataset별 cosine 평균 절댓값 <0.2; MIT-BIH gradient norm 비 <1 | 최대 0.137896; 12 run 모두 0.118143–0.700305 | 둘 다 맞음 |

“예상 중 5개가 틀렸거나 일부 틀렸다”는 집계도 맞습니다. 다만 이 예상은 사전 등록 문서가 밝히듯 **일부 smoke 결과를 본 뒤 작성한 예상**입니다.

**P1 — 결과를 틀리게 말한 부분**

1. **초안 4절, 76행 — attention 덧셈 수 범위가 서로 다른 집계를 섞고 조건을 누락했습니다.**

   `32,415–33,586`은 이번 validation 진단의 11-token 조건 범위가 아닙니다. 46-token 상한 `441,831`에는 attention scale을 줄인 조건이 빠졌는데, 같은 문장의 energy 상한에는 그 조건이 들어갑니다.

   수정 문장:

   > “각 조건의 3-seed 평균 기준으로 attention 덧셈 수는 11 token에서 31,909–33,586회/beat, 46 token에서 384,915–570,050회/beat였다. 46-token attention energy 추정치는 0.346–0.513 µJ였다.”

   11-token **기준 model 하나만** 말하려면 `33,586회/beat`입니다. 개별 run 범위라면 각각 `30,082–35,311`, `359,652–623,769`입니다. [tok-summary.md](/home/yschoi/codex_audit_qa13_20261213/L/diag/tok-summary.md:7)

**P2 — 해석 과장, 빠진 검사와 불리한 결과**

2. **초안 0·2·3·6절 — “no clear difference”를 equivalence 또는 효과 부재로 바꾸면 안 됩니다.**

   특히 35행의 “정확도와 energy가 같다”, 38행의 “상호작용도 없다”, 57행의 “bias의 이득 자체가 없어”, 97행의 “성능 이득이 없고”가 해당합니다. 사전 규칙은 통계 검정도 equivalence test도 아닙니다.

   수정 문장:

   > “이번 설정에서는 사전 운영 기준을 충족하는 차이를 확인하지 못했다. 이는 equivalence나 효과 부재를 입증하지 않는다.”

   energy는 다음처럼 별도로 쓰십시오.

   > “synaptic-operation 기반 energy 추정 비율은 1에 가까웠다.”

3. **초안 1절, 20–26행 — 시간상수 이동의 과제·층별 차이와 parameter 표기가 필요합니다.**

   실제 추가량은 `tanh(ε)`이고, JSON의 `ε`는 unconstrained 학습 parameter입니다. 최대 `|ε|>1`은 사용자가 요청한 **실제 offset의 ±1 제한을 위반했다는 뜻이 아닙니다**.

   “MIT-BIH에서만 … 움직였다”도 너무 좁습니다. ETTm1 embedding의 τ=2 branch는 1.346–1.517까지 내려갔습니다. MIT-BIH에서는 실제 offset 절댓값이 0.5를 넘는 branch가 **16/36개**라서 작은 이동만 강조하면 분포를 가립니다.

   수정 문장:

   > “실제 offset은 tanh로 ±1 안에 제한했다. 선택된 checkpoint에서 MIT-BIH 마지막 층은 빠른 두 branch가 느려지고 가장 느린 branch가 빨라졌으며, ETTm1에서는 embedding의 빠른 branch가 더 빨라졌다. 이런 이동에도 사전 채택 기준을 충족하는 성능 이득은 확인되지 않아 기존 고정값을 유지한다.”

   ETT는 **best-validation checkpoint**, MIT-BIH는 **마지막 epoch checkpoint**라는 구분도 넣는 것이 정확합니다.

4. **초안 2절, 35행 — “연속값 readout을 쓰는 근거만 남는다”는 진단이 허용하는 결론보다 넓습니다.**

   recall probe는 연속값 readout을 지지하지만 class probe는 9개 모두 반대 순서입니다. reset 후 recall은 reset 전보다 **27칸 중 25칸에서 높았고**, 절댓값 차이는 최대 0.008201입니다. 따라서 이 결과는 reset 전 선택의 고유한 우월성을 뒷받침하지 않습니다.

   수정 문장:

   > “새 readout이 MIT-BIH 채택 기준을 넘지 않아 reset 전 membrane을 유지한다. 같은 checkpoint와 입력 전류에서 연속값 readout의 linear recall은 spike보다 높았지만, token-mean class probe는 spike가 높았다. 이는 probe별 linear decodability 차이이며 task 성능이나 정보량의 우월성을 입증하지 않는다.”

   설계 정당성은 별도로 설명할 수 있습니다.

   > “reset 전 soma membrane은 같은 step에서 읽을 수 있는 graded evidence이고, spike와 reset 후 값은 그 값의 결정적 함수다. 따라서 정당한 설계 선택이지만 유일하게 옳은 선택이나 더 높은 정확도를 보장하지 않는다.”

   이 설계 설명은 [neurons.py](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/neurons.py:123)의 subtractive reset 및 448행의 복원 구현과 부합합니다.

5. **초안 3절, 55–58행 및 0절 9행 — “겹친다”와 “겹치기 때문에 우위가 사라진다”는 단정이 과합니다.**

   등록 label은 **“consistent with partially overlapping task benefits”**입니다. 관측한 interaction과 기능적 중복의 확정은 다릅니다. 또한 Spikformer와의 차이는 architecture-level comparison이며 Neocortex만의 순수 효과가 아닙니다.

   수정 문장:

   > “MIT-BIH 결과는 Neocortex 경로와 relative position bias의 task benefit이 부분적으로 겹친다는 해석과 일치한다. bias가 없는 Spikformer 대비 관측했던 양의 평균 성능 차이는 bias를 켠 Spikformer와의 비교에서는 유지되지 않았다. 다만 그 원인을 기능적 중복으로 확정하거나 Neocortex 자체의 이득이 사라졌다고 일반화할 수 없다.”

   0절의 불리한 관측 자체는 유지해야 합니다. bias를 켠 Spikformer보다 두 전체 model이 **세 seed 모두 낮다는 사실은 맞습니다**.

6. **초안 3절 — positive interaction의 seed 민감도가 빠졌습니다.**

   Neocortex 제거 대조와의 interaction은 `+1.0498 / +0.2796 / +0.4427 %p`, 기억 없는 대조와의 interaction은 `+0.9856 / +0.1401 / +0.4001 %p`입니다. 모두 양수이지만 seed 42를 제외한 평균은 각각 **+0.36115, +0.27010 %p**로 등록 문턱 0.5 아래입니다.

   수정 문장:

   > “interaction 방향은 세 seed 모두 양수였지만, 문턱 충족은 seed 42에 민감했다. 다른 시작 성능, ceiling/error-floor effect, optimization 차이는 분리하지 않았다.”

   이 leave-one-seed-out 계산은 **사후 민감도 분석**이며 원래 판정을 바꾸는 새 규칙은 아닙니다. bias 제거 진단에서 전체 model의 손해가 작다는 결과도 checkpoint별 의존성 차이로 설명할 수 있어 mechanism overlap의 독립적 증명으로 쓰면 안 됩니다.

7. **초안 3·4절 — ETT bias 개입의 중요한 칸별 결과가 빠졌습니다.**

   Spikformer의 bias 전체 제거 평균 `+6.134%`에는 **ETTm1 seed 7의 +41.234%**가 크게 기여합니다. 이 한 칸을 제외하면 평균은 **+2.944%**입니다. 사전 예상의 원래 평균 판정은 유지되지만 강건한 일반 현상처럼 읽히면 안 됩니다.

   전체 model에서도 ‘위치만’의 전체 평균은 +0.693%지만 ETTh1 세 seed는 **+2.256–4.517%**입니다. 상수 성분 제거가 모든 dataset에서 작다는 뜻이 아닙니다. 사전 등록도 칸별 상쇄를 함께 보고하도록 했습니다.

   수정 문장:

   > “ETT의 bias 개입 민감도는 dataset와 seed에 따라 크게 달랐다. 특히 Spikformer의 전체 제거 평균은 ETTm1 seed 7의 큰 악화에 민감했고, 전체 model의 작은 ‘위치만’ 평균도 ETTh1의 악화를 가린다.”

   [pe-summary.md](/home/yschoi/codex_audit_qa13_20261213/L/diag/pe-summary.md:8)

8. **초안 5절, 82–84행 — 회복 실험으로 ‘주된 원인’을 식별하거나 attention 합산 가설을 배제할 수 없습니다.**

   32-sample 문맥 조건은 문맥 길이와 함께 왼쪽 replication padding 24개, 입력 중복·overlap, embedding 입력 차원, parameter 수와 연산량도 바꿉니다. parameter 수는 patch-8의 **1,055,616 → 1,083,264**, energy는 **1.336배**입니다.

   attention scale ×11/46이 회복하지 못했다는 결과는 **그 보정의 실패**입니다. 진단상 attention neuron 입력의 평균 절댓값은 0.5471→0.2744로 줄었지만, 학습된 발화 패턴도 함께 달라졌으므로 attention 합산 관련 설명 전체를 기각하지 못합니다.

   90 epoch 조건도 학습량뿐 아니라 learning-rate trajectory가 다릅니다.

   수정 문장:

   > “같은 46개 끝점에서 32-sample 문맥을 제공하는 구성은 하락을 회복해 짧은 token 문맥 가설을 지지한다. 다만 padding·입력 중복·embedding 변화와 분리하지 않아 주된 원인을 확정하지 못한다. attention scale ×11/46 보정은 회복을 보이지 않았고, 90-epoch recipe는 부분 회복을 보였다.”

9. **초안 5절 — ‘해결’과 ‘Neocortex의 역할’에 대한 답에 남겨야 할 제약이 있습니다.**

   - 긴 문맥 구성의 기준 대비 평균은 +0.28 %p지만 seed별로 **+0.91 / −0.03 / −0.04**입니다. 하락 회복과 기준보다 우월함은 구분해야 합니다.
   - 90 epoch 후에도 기준보다 **−0.92 %p, worse**입니다.
   - 46개 끝점의 Neocortex 제거 gap +0.74 %p는 맞지만, 제거 대조는 state 전달뿐 아니라 깊이와 비선형 변환도 제거합니다. 기억 없는 대조와의 gap은 +0.21 %p로 뚜렷하지 않습니다.
   - 46 대 11의 Neocortex 제거 gap interaction +0.55 %p도 seed 7을 제외하면 약 +0.30 %p입니다.

   수정할 사용자 답:

   > “validation 단계에서는 46개 끝점과 긴 겹침 문맥을 쓰는 구성이 회복 후보로 선택됐다. 이 구성의 energy 추정치는 기준의 4.254배여서 채택 기준을 넘지 못한다. 전체 Neocortex 경로의 이득은 관측했지만 recurrent memory만의 이득이나 token 수 자체의 효과는 분리하지 못했다. 저장 protocol 재학습 결과는 별도 판단한다.”

10. **초안 0절 12행 및 6절, 95–97행 — 아이디어 B의 gap 감소를 성능 변화로 분해해야 합니다.**

   MIT-BIH에서 아이디어 B의 전체 model 성능은 기준보다 **−0.1898 %p**입니다. token마다 입력을 네 번 반복하는 대조군의 성능은 아이디어 B를 넣었을 때 **+0.4261 %p** 높아졌습니다. 따라서 해당 gap의 변화는

   \[
   -0.1898-(+0.4261)=-0.6159\ \text{%p}
   \]

   입니다. 전체 model의 성능 하락과 대조군의 성능 상승이 함께 만든 결과입니다. Neocortex 제거 interaction은 양쪽에서 **같은 대조군을 재사용하므로 정확히 아이디어 B−기준 성능 차이**이며 독립적인 contribution 증거가 아닙니다.

   ETT의 순서 ablation gap은 수치상 −0.492%→−0.963%로 커졌지만 interaction 문턱을 넘지 못했습니다. 따라서 모든 과제에서 gap이 줄었다고 쓰면 안 됩니다.

   수정 문장:

   > “아이디어 B는 성능 채택 기준과 사전 지정한 순서 interaction의 기전 후보 기준을 충족하지 못했다. MIT-BIH의 token별 반복 대조 gap 감소는 전체 model 성능 하락과 대조군 성능 상승이 함께 만든 결과이며, 시간 정보나 기억 사용이 사라졌다는 뜻은 아니다.”

   “대표 contribution은 MIT-BIH에만 보인다”는 다음처럼 제한하십시오.

   > “이번 설정의 사전 운영 기준에서는 기준 model의 순서·token별 반복·Neocortex 전체 경로 대조에 대한 이득이 MIT-BIH에서만 판정됐다. recurrent-memory 대조의 이득과 ETT의 이득은 뚜렷하게 식별되지 않았다.”

11. **초안 4절 77행 및 6절 96행 — 보조 재구성 loss 진단의 집계 단위를 명시해야 합니다.**

   | 수치 | 조건별 평균들의 범위 | 개별 run 범위 |
   |---|---:|---:|
   | ETT의 λ×재구성 loss/task loss | 0.082–0.157 | **0.041–0.289** |
   | MIT-BIH의 같은 비율 | 6.182–13.320 | **5.281–13.997** |

   `cosine ≤0.14`도 **model×dataset별 3-seed 평균**으로 한정해야 합니다. 개별 run의 batch-cosine 평균 절댓값 최대는 **0.189688**입니다. MIT-BIH gradient norm 합의 비 `0.12–0.70`, 12/12개가 1 미만이라는 문장은 맞습니다. ETT에는 1을 넘는 run이 있으며 최대 1.793입니다.

   재구성 baseline 비교도 평균과 개별 결과를 구분해야 합니다. ablation을 포함하면 ETT 48 run 중 다음 두 run은 위치·unit별 평균 baseline보다 오차가 큽니다.

   - 기억 없는 대조, ETTh2 seed 7: **0.057139 > 0.049550**
   - 순서 섞기 대조, ETTh2 seed 42: **0.052898 > 0.050376**

   수정 문장:

   > “고정 training subset, BatchNorm train mode, Dropout을 끈 조건에서 집계했다. 조건 평균에서는 재구성 오차가 in-batch baseline보다 낮았지만 ETT 개별 run 두 개는 예외였다. loss 비율과 cosine의 조건 평균은 학습 전반의 영향이나 held-out 일반화를 뜻하지 않는다.”

12. **초안 4절 61행 및 감사 완료 문구 — J 수정의 독립적 전체 재검증 완료라고 쓰면 안 됩니다.**

   [qa13_diag.py](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/qa13_diag.py:621)의 수정은 code상 연결되어 있습니다.

   - `expected()`가 model을 다시 만들고, bias/attention module·population neuron·trainable parameter 이름을 얻습니다.
   - `check_row()`가 그 목록과 순서까지 비교합니다.
   - attention 전류 원소 수는 `T_h`를 사용합니다.
   - 포화 분모는 실제 offset branch 수의 합입니다.

   실제 JSON에서도 ETTh2는 neuron 2개이고, offset branch 합은 **168**, 포화는 **1개**입니다. token 진단의 전류 원소 수는 **69,206,016 또는 289,406,976**으로, 각각 `4096×11×384×4`, `4096×46×384×4`와 일치합니다. 다만 이번 설정에서는 `time_steps`와 `T_h`가 모두 4이므로 **행의 수치만으로 두 구현을 구별할 수는 없습니다**.

   현재 환경에서는 새 run의 `/dev/shm/claude_scratch_29521dc8/...` 경로가 없습니다. 접근 가능한 기존 **18 run의 weight hash**는 직접 확인했고, 그중 재구성 보조 loss 기준 model **15 run의 parameter 이름 목록**도 checkpoint의 알려진 buffer를 제외한 이름과 일치했습니다. 그러나 전체 186행에 대해 저장 config와 weight로 model을 재구성하는 원래 검사를 다시 완료하지는 못했습니다.

   수정 문장:

   > “J 수정의 검사 경로와 실제 행의 내부 정합성은 확인했다. 실행 log에는 20 shard 정상 종료와 5개 summary 완료가 기록되어 있다. 다만 이번 독립 감사 환경에서 새 checkpoint 경로에 접근할 수 없어 전체 model 재구성 검증은 재실행하지 못했다.”

**P3 — 반올림과 용어 수정**

| 위치 | 문제 | 수정 |
|---|---|---|
| 초안 0절, 5행 | Spikformer의 bias-on 평균 `92.10`은 반올림된 seed 값을 다시 평균한 값 | raw 기준 평균 **92.093833… → 92.09%** |
| 초안 1절, 22행 | ETT 최대 `|ε|`의 하한 `0.026` | **0.0254856… → 0.025**, 범위 `0.025–0.974` |
| 초안 2절, 31행 | spike-readout 학습 model, seed 42, lag 4의 차 `0.048` | **0.0474897… → 0.047** |
| 초안 2절, 35행 | “학습 정확도” | 비교한 값은 **test macro-F1** |
| 초안 전반 | `ncd`, `lp`, `asm`, `kd`를 답에서도 그대로 사용 | 각각 “no clear difference”, “46개 끝점·32-sample 문맥 구성”, “attention scale ×11/46 구성”, “Neocortex spike로 hippocampus 출력을 재구성하는 보조 loss”로 풀어 쓰기 |