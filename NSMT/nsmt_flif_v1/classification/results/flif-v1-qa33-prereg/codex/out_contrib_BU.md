수정 후 사용

## Q1. 「언제 / 무엇」 재정리안은 code와 저장 결과에 맞는가

**구조 설명으로는 유지할 가치가 있다.** 다만 두 경로가 시간을 다르게 사용하는 설계와, 그 분업이 정확도에 유리하다는 주장은 분리해야 한다. 특히 qa32 이후에는 **query-only coupling을 F의 설계 선택으로 유지하되, 일반적인 설계 원리로 승격하지 않는 것**을 권고한다.

### 감사 범위와 판독 기준

- `in/`에는 모델의 Python source와 checkpoint가 없다. 따라서 구현에 관한 판정은 PAPER_DRAFT의 code 확인 기록, BP의 검토 기록, 비교 보고서를 대조한 결과다. source 자체의 독립 검증은 **미확인**이다. 근거는 `log_discussion_0443.md:101,124`, `PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md:376–387`이다.
- SHD의 주요 차이는 `baseline_table_qa32.md:36–50`의 seed별 accuracy와 test 2,264개로 정답 수를 복원해 재계산했다. N75–N77의 주요 평균 차이, 승패 수, H2의 두 seed 집중률과 일치했다.
- 아래에서 `초안`은 **`PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md`**를 뜻한다. N 번호 뒤의 숫자는 이 파일의 실제 행 번호다. `spikeweave.txt`도 PDF 여백의 인쇄 번호가 아닌 **파일의 실제 행 번호**를 사용한다.
- `shown`, `reversed`, `bar only`, `not shown`은 각각의 등록 판독이다. `no clear difference`와 `not shown`은 동등성이나 비열등성을 입증하지 않는다. `SPIKEWEAVE_COMPARISON_REPORT_KO.md:12–24`.

### 1.1 구조 설명 감사

| 재정리안의 요소 | 판정 | 근거와 필요한 수정 |
|---|---|---|
| Neocortex는 token 순서 축을 neuron 시간 축으로 사용한다 | **유지** | Token마다 한 step씩 갱신한다. `T=N`은 Neocortex에만 적용된다. 초안 89, 380–384, 782행 |
| Neocortex는 「언제」를 담당한다 | **조건부 유지** | 현재 token의 내용, 누적된 과거 입력, 시작점에서 지난 step 수가 모두 state에 들어갈 수 있다. 순수한 시간 표현으로 해석하면 과장이다. N42·N47, 초안 739, 744행 |
| Hippocampus는 「무엇」을 담당한다 | **조건부 유지** | F의 K/V는 Hippocampus spike에서 온다. 하지만 query에도 내용 정보가 있고 Hippocampus에도 simulation-time dynamics가 있다. 배타적 기능 분리는 확인되지 않았다. 초안 89, 380–384행 |
| Neocortex는 causal state다 | **수정** | 고정된 BN running statistics를 사용하는 evaluation에서, 입력 token 기준으로 prefix-conditioned다. Training에서는 sequence-wide BN 때문에 엄밀한 prefix causality가 성립하지 않는다. `log_discussion_0443.md:23,83` |
| 두 경로는 query에서만 만난다 | **F에 한해 유지** | 정확하게는 Neocortex가 attention에 직접 들어가는 유일한 interface가 Q다. 두 경로의 신호가 실제로 상호작용하는 연산은 QKᵀ와 이후 value aggregation이다. 초안 384, 547행 |
| 위치 인코딩이나 mask 없이 순서를 사용한다 | **수정** | relative position bias를 끈 F가 token 순서에 민감한 표현을 구성할 수 있다는 구조 주장까지 유효하다. 모든 checkpoint가 그 정보를 task에 유리하게 이용한다는 결론은 부족하다. `log_discussion_0443.md:83–90`, N75, 초안 772행 |
| Hippocampus 반복이 내용 표현에 필요하다 | **미확인** | N57의 R은 Neocortex의 반복 대조다. Hippocampus의 \(T_h\)를 바꾼 비교는 없다. 초안 605, 754행, `log_discussion_0443.md:120` |
| 다중 시간척도가 긴 맥락을 효과적으로 활용한다 | **설계 의도만 유지** | 여러 decay를 갖는 구조는 사실이다. 그 구조가 단일 시간척도보다 좋은 task performance를 준다는 근거는 부족하다. N63·N66·N70·N76, 초안 760, 763, 767, 773행 |

#### 수식으로 보면 무엇이 성립하는가

Bias off, mask off에서 한 attention head, 한 simulation step의 출력은 다음과 같이 쓸 수 있다.

\[
q_i=\operatorname{BN}(m_i^{\mathrm{pre}})
\]

\[
Y_i^{(t)}
=s\,q_i\sum_{j=0}^{N-1}
(k_j^{(t)})^\top v_j^{(t)}
\]

근거는 `log_discussion_0443.md:75–77`이다.

이 식에서 확인할 수 있는 것은 다음 세 가지다.

1. K/V의 대응 관계를 유지하면서 token 쌍을 함께 재배열하면 뒤의 합은 변하지 않는다.
2. Neocortex는 누적 순서에 따라 \(q_i\)를 다르게 만들 수 있다.
3. \(j>i\)인 항도 합에 들어간다. 따라서 prefix-conditioned query가 미래 K/V 접근을 차단하지 않는다.

특히 과거 token과 미래 token의 key가 같다면, bias가 없는 F는 어느 query를 사용해도 두 token에 같은 score를 부여한다. **query가 자신의 이력을 담는 것과 각 key의 시간적 위치를 구별하는 것은 서로 다른 능력이다.** `log_discussion_0443.md:84–86`.

또한 이 설명은 token 수준의 설명이다. MIT-BIH의 patch 내부 sample 순서는 남아 있고, ETT의 flat head는 위치별로 다른 weight를 사용할 수 있다. ETT에서는 window 정규화 통계도 고려해야 한다. `log_discussion_0443.md:26`, N72, 초안 769행.

### 1.2 저장 결과와 맞지 않는 강한 해석

| 비교 | 저장 결과 | 등록 판독 | 재정리안에 미치는 영향 |
|---|---:|---|---|
| SHD F − S | +8.330 %p, 5/5 | shown | 정상 순서로 학습한 구성의 강한 조건부 근거 |
| SHD F − D | +7.412 %p, 5/5 | shown | frame 순서 불변 D 대비 개선 |
| SHD F − L | −2.915 %p, 1/5 | **reversed** | query로 결합하는 것이 가장 좋다는 주장을 철회해야 함 |
| SHD F − P | +4.947 %p, 4/5 | better 수치만, 활성 fail | 위치표보다 기억이 우수하다는 결론 불가 |
| SHD F − M | +5.194 %p, 3/5 | no clear difference, 활성 fail | carried state의 독립적인 효용 확립 불가 |
| MIT-BIH F − R | +0.549 %p, 5/5 | shown | Neocortex의 시간 사용 방식에 유리한 비교. state 전달과 반복 횟수가 함께 달라짐 |
| MIT-BIH F − U | +0.537 %p, 4/5 | shown | Neocortex 경로 전체의 조건부 이득 |
| MIT-BIH F − D | +0.555 %p, 5/5 | shown | bias off에서 D 대비 개선 |
| MIT-BIH F − S / M | +0.434 / +0.281 %p | 둘 다 bar only | 순서와 기억 전달 각각의 효과는 뚜렷하지 않음 |
| MIT-BIH F − M_cal | +0.216 %p, 5/5 | bar only | 초기 spike 수를 맞춰도 기억 이득이 확립되지 않음 |
| MIT-BIH F − P | −0.252 %p, 1/5 | not shown | 위치표보다 낫다는 근거 없음 |
| MIT-BIH F − L | +0.044 %p, 3/5 | not shown | direct coupling 우위 없음 |
| MIT-BIH bias on F − D | −0.398 %p, 0/5 | not shown | D가 관측 평균 최고. bias off의 우위를 일반화할 수 없음 |
| SHD Q1 − Q2 | −1.140 %p, 1/5 | **reversed** | graded query 일반 우위에 불리함 |
| ETT 입력 96 주요 비교 | F − S / M / D 모두 | not shown | 분류에서의 이득을 forecasting 전체로 확장할 수 없음 |

**근거:** `baseline_table_qa32.md:3–50`, 초안 N19·N57·N58·N74–N76, 716, 754–755, 771–773행.

여기서 특히 중요한 것은 MIT-BIH의 interaction이다.

- Bias를 켰을 때 F의 변화는 +0.060 %p, D의 변화는 +1.013 %p다.
- F − D gap의 변화는 −0.953 %p이며 등록 기준에서 gap 감소가 확인됐다.
- F − M의 interaction은 −0.416 %p로 `no clear interaction`이다.

따라서 **relative position bias와 recurrent pathway가 일부 겹치는 task benefit을 제공한다**는 해석은 가능하다. 두 구성 요소가 같은 정보를 사용한다거나 Neocortex가 제공하는 것이 위치 정보뿐이라는 결론은 성립하지 않는다. Bias는 query를 거치지 않는 value 혼합 경로도 만든다. 초안 464–468, 754행.

반대로 기억 전달이 어느 실제 과제에서도 이득을 준 적 없다는 표현도 틀리다. MIT-BIH 46 token, 24 끝점 validation, ETT 입력 336의 보고 행에는 제한적인 긍정 결과가 있다. `log_discussion_1223_1842.md:15–19`, 초안 N38·N54·N56, 735, 751, 753행.

### 1.3 qa32 이후의 핵심 판정

| 비교 | SHD accuracy 차이 | 등록 판독 | 정확한 해석 |
|---|---:|---|---|
| H1 F − K_m | −1.334 %p, 2/5 | no clear difference, reverse bar only | F의 syops 추정 비용이 낮다. K_m의 평균 accuracy가 높고 K_m이 bar B를 통과했다. |
| H2 K_m − K_ms | −1.440 %p, 1/5 | worse, **reversed** | membrane-derived key current에 key LIF를 적용한 구성이 높았다. |
| H3 F − K_ms | −2.774 %p, 2/5 | no clear difference, reverse bar only | spike key를 유지하면서 key 입력 경로를 바꾼 비교다. K_ms가 bar B를 통과했다. |

근거는 `log_qa32_results_0712.md:49–70`, 초안 N77, 774행이다.

세부적으로 다음 사항을 함께 반영해야 한다.

- F 80.76%, K_m 82.09%, K_ms 83.53%로 관측 평균은 F가 가장 낮다.
- F / K_m syops는 0.9755×다. F가 5/5 seed에서 낮고, K_m의 MAC 비용만 216.60756 µJ로 F의 전체 syops 216.25359 µJ보다 높다.
- H2의 정답 수 순차이 163개 중 156개, 즉 95.7%가 seed 123·1024에서 나왔다.
- H3는 seed별로 H1 + H2다. 세 비교를 독립적인 세 증거로 셀 수 없다.
- H2에는 integration, threshold, reset, surrogate gradient가 함께 포함된다. H3에는 입력의 step별 변화와 BN 분포 변화가 포함된다.

근거는 `log_qa32_results_0712.md:11–16,125–131`이다.

**최종 판정**

| 수준 | query-only coupling 유지 여부 |
|---|---|
| F의 구조 정의 | **유지** |
| Neocortex readout을 단순하게 만드는 설계 선택 | **유지** |
| 특정 대조보다 낮은 syops 비용을 갖는 선택 | **조건부 유지** |
| 기억을 key에 넣을 필요가 없다는 원리 | **철회** |
| query에만 기억을 넣으면 accuracy가 보전된다는 원리 | **철회** |
| 기억과 내용을 분리할수록 성능이 좋아진다는 원리 | **근거 없음** |

qa32를 반영하면 모델 계열 전체에 적용할 수 있는 상위 설명은 다음에 가깝다.

> Recurrent neuronal states condition attention through graded queries, while the source and representation of keys constitute separate architectural choices.

F는 그중 Hippocampus spike key를 사용하는 기준 모델이다. K_m과 K_ms는 key의 설계 공간을 확장한 변형이다. 이 설명은 향후 K_ms가 채택되더라도 연구 전체의 논리를 유지할 수 있다.

---

## Q2. SpikeWeave 대비 주장할 수 있는 차별점과 개선점

### 2.1 먼저 인정해야 하는 중복

SpikeWeave는 다음 내용을 이미 명시적으로 주장한다.

- sequence position당 한 번의 neuronal update와 direct encoding 반복의 대비.
- somatic reset을 견디는 multiscale dendritic trace.
- 누적된 temporal context에서 query와 key를 생성하는 구조.
- softmax 없는 SSA와 chunkwise causal attention.

원문 근거는 `spikeweave.txt:18–35,96–104,120–150,420–438`이다.

특히 Eq. 10에서 Q와 K는 동일한 binary soma event 행렬 \(S\)를 출발점으로 삼되 서로 다른 projection, LayerNorm, ternary LIF를 거친다. V는 입력 event \(E\)에서 만들어진다. \(S\)는 modulation과 candidate 생성에도 쓰인다. `spikeweave.txt:415–449`.

따라서 SpikeWeave와 겹치는 아이디어를 모두 포기할 필요는 없다. **공통 아이디어가 구체적으로 어디에서 달라지는지를 contribution의 단위로 삼아야 한다.**

### 2.2 후보별 판정표

아래 표에서 A는 해당 관측에 직접 근거가 있다는 뜻이고, B는 조건부 근거, C는 설계 기술만 가능하다는 뜻이다. 기존 초안의 공식 등급 체계와는 구별한다.

| 주장 | SpikeWeave 해당 원문 행 | 우리 근거와 등록 판독 | 강도 | 쓸 수 있는 문장 | 쓰면 안 되는 문장 |
|---|---|---|---|---|---|
| **① 경로별 neuronal time 배분** | `spikeweave.txt:96–104,143–150,1421–1423` | 초안 380–384행. N57, 754행. F − R +0.549 %p shown, energy 0.8005×. bias on에서는 not shown | C 구조 / B 부분 실증 | “We assign sequence-time updates and repeated simulation to separate spiking pathways within the same architecture.” | “Our temporal organization is more efficient than SpikeWeave.” |
| **② 별도 recurrent pathway에서 projection 없는 graded Q 제공** | `spikeweave.txt:392–398,420–428` | 초안 384, 547행. N50·N71·N76, 747, 768, 773행. projection 및 spike readout 대비 accuracy 우위 미확립 | **C 구조** | “The last neocortical soma supplies its pre-reset membrane potential directly to the attention query through BatchNorm alone.” | “We are the first to generate attention queries from neuronal memory.” |
| **③ Neocortex는 Q에만 연결하고 binary K/V 유지** | `spikeweave.txt:420–449` | N71, 768행. F − QKs −0.0423 %p not shown. N77, 774행. H1·H3 reverse bar only | C 구조 / B 비용 | “In our reference model, recurrent memory enters attention through graded queries, while keys and values are binary events generated by a separate pathway.” | “Restricting memory to the query is the optimal routing strategy.” |
| **④ 순서에 민감한 query와 mask 없는 full-window attention의 결합** | `spikeweave.txt:543–547,562–593,620–625` | N57·N75, 초안 754, 772행. SHD F − S, F − D shown. MIT-BIH F − S bar only | **B** | “With positional bias disabled, recurrent queries provide a source of token-order sensitivity for unmasked, full-window spiking attention.” | “Our membrane queries implement the effect of a causal mask.” |
| **⑤ 앞선 모든 위치의 K/V에 직접 접근할 수 있는 범위** | `spikeweave.txt:585–593,620–625,915–918` | 초안 89, 384행. `log_discussion_0443.md:75–85`. N59, 초안 756행에서 제한된 attention 밖의 history utility 실패 | C | “Within the observed window, each query can directly interact with keys at every token position.” | “Full-window attention provides superior long-range memory.” |
| **⑥ 고정된 네 branch의 population LIF** | `spikeweave.txt:485–513,1418–1423,1441–1447` | N11·N12·N44·N49·N63·N66·N70·N76, 초안 708–709, 741, 746, 760, 763, 767, 773행. 필요성 미확립 | C | “Our recurrent pathway uses four fixed decay coefficients per unit and learns their contributions to a resetting soma.” | “Four fixed branches retain the same information as SpikeWeave’s sixteen learned branches at one-quarter of the memory cost.” |
| **⑦ graded state의 변화가 attention에 직접 도달한다** | `spikeweave.txt:420–428,799–812` | N64·N72·N73, 초안 761, 769–770행. 상대 score 변화 shown. MIT-BIH에서 동일 soma spike channel의 graded 변화도 shown | **A, 진단 범위** | “On MIT-BIH, graded changes in channels with unchanged somatic spikes altered attention scores and some predictions.” | “SpikeWeave loses task-relevant information by converting membrane potentials into spikes.” |
| **⑧ projection과 query neuron을 생략한 구성의 비용** | `spikeweave.txt:394–398,424–428,873–899` | N71, 초안 768행. F / Qs 0.8906×, F / QKs 0.8848×, parameter −147,456. N76, 773행. MIT-BIH Q0 / F 1.949× | **A, 내부 비교** | “On MIT-BIH, the direct membrane-query model used 147,456 fewer parameters and 11.5% less estimated synaptic energy than our spike-projected Q/K control.” | “Our model consumes 11.5% less energy than SpikeWeave.” |
| **⑨ Hippocampus spike key의 비용 이점** | `spikeweave.txt:420–428,873–899` | N77, 초안 774행. F / K_m 0.9755×, 비용 supported. H1 −1.334 %p reverse bar only | **A, 비용 한정** | “On SHD, hippocampal spike keys reduced syops-estimated synaptic energy by 2.45% relative to graded membrane-derived keys, with lower observed mean accuracy.” | “The query-only design preserves accuracy while reducing energy.” |
| **⑩ membrane-derived key에 key LIF 추가** | `spikeweave.txt:415–428` | N77, 초안 774행. K_ms − K_m +1.440 %p, 4/5, reversed. 효과의 95.7%가 두 seed에 집중 | B, 후속 후보 | “In the SHD membrane-key comparison, applying a key LIF increased mean accuracy by 1.44 percentage points, with most of the difference concentrated in two seeds.” | “Spike keys are generally superior to graded keys.” |
| **⑪ forecasting·ECG로의 적용 범위** | `spikeweave.txt:159–162,634–637,1390–1398` | N01·N02·N19·N26·N68, 초안 698–699, 716, 723, 765행. ETT 규칙 (a) pass, (b) SpikF line fail, AD PA-F1 worse | B | “We evaluate this architecture on time-series forecasting and ECG classification, extending the application scope of sequence-aligned spiking attention.” | “Our method establishes state-of-the-art performance across time-series tasks.” |

### 2.3 실제로 의미 있는 개선점은 무엇인가

가장 설득력 있는 것은 **SpikeWeave와 다른 interface를 구현하고, 그 interface의 비용과 실제 동작을 내부 대조에서 확인했다는 점**이다.

#### 비용 근거의 순위

| 비교 | 장점 | 남는 한계 |
|---|---|---|
| F vs Q0 | 같은 soma membrane에 query projection을 추가한 비교여서 projection 비용 해석에 가장 직접적 | MIT-BIH에서는 1.949배, SHD에서는 1.035배로 과제별 차이가 큼 |
| F vs Qs | direct query 구성이 더 적은 parameter와 낮은 추정 비용을 가짐 | readout, projection, query LIF 동시 변경 |
| F vs QKs | SpikeWeave-inspired control보다 147,456 parameter가 적고 추정 비용이 11.52% 낮음 | Q와 K를 동시에 바꿔 query-only의 독립 효과가 아님 |
| F vs K_m | parameter 수와 query 설계를 유지하면서 key 설계의 비용을 비교함 | key 출처와 표현 형태가 함께 변하고 관측 accuracy는 F가 낮음 |
| F vs K_ms | spike key를 유지한 비교 | step별 전류와 BN 통계가 함께 바뀌고 H3는 독립 증거가 아님 |

근거는 초안 768, 773–774행, `log_qa31_results_and_contribution_discussion_0348.md:52–59,66–74,120`, `log_qa32_results_0712.md:125–131`이다.

여기서 중요한 반대 근거도 있다. F는 D보다 MIT-BIH bias off에서 syops가 약 4.7%, SHD에서 약 23.0% 높다. `baseline_table_qa32.md:7,20,40,50`, `SPIKEWEAVE_COMPARISON_REPORT_KO.md:277–286`.

따라서 **추가한 recurrent pathway가 공짜라는 주장보다, recurrent query를 구현하는 여러 방식 중 일부 비용을 줄였다는 주장이 정확하다.**

#### SpikeWeave와의 직접 비교 한계

SpikeWeave의 SHD 보고값은 96.43%이고 우리 F는 80.76%, 현재 저장 구성 중 최고 평균인 Q2는 83.83%다. 하지만 SpikeWeave의 정확한 binning, 절단 방식, validation 및 checkpoint 선택, 반복 횟수가 미확인이다. 동일 protocol의 직접 우열 판정은 불가능하다.

또한 SpikeWeave의 energy 계산에는 attention, dendritic integration, normalization, membrane update 등이 포함된다. 우리 등록 syops에는 attention 행렬곱이 빠져 있다.

근거는 `spikeweave.txt:648–652,873–899,1372–1375,1392`, `SPIKEWEAVE_COMPARISON_REPORT_KO.md:153–160,469–481`, `log_qa32_results_0712.md:143`이다.

SpikeWeave의 accept 여부는 사용자 전언이다. 제공된 원문에는 under review라고 적혀 있으며 독립적인 채택 확인은 **미확인**이다. `spikeweave.txt:1–13`, `SPIKEWEAVE_COMPARISON_REPORT_KO.md:26–29`.

---

## Q3. 최종 contribution 목록 권고

### 3.1 권고하는 논문 중심 문장

현재 T0는 accuracy, energy, task generality를 한꺼번에 주장한다. 이 범위를 줄이고 구조와 관측된 효과를 중심으로 다시 작성하는 것이 좋다.

**권고 T0**

> We investigate how a token-recurrent spiking pathway can condition full-window attention through graded membrane queries. The architecture separates sequence-time integration from repeated spike generation and supports order-sensitive attention without explicit positional encoding in its bias-free configuration.

이 문장은 SpikeWeave와의 공통점인 sequence-time integration을 인정하면서, F의 구조적 선택을 명시한다.

### 3.2 최종 목록

| 우선순위 | 최종 contribution | 권고 등급 | 기존 C와의 대응 |
|---|---|---|---|
| 1 | **Asymmetric membrane-guided spiking attention** | **C — 설계 기술** | C5 중심, C2 통합, C4는 구현 요소 |
| 2 | **Pathway-specific temporal processing and conditional order benefits** | **B — 조건부** | C1 중심, C2 일부 통합 |
| 3 | **Reduced estimated cost of the direct membrane-query interface** | **A — 특정 비용 비교 직접 근거** | C5 비용 근거와 C6 일부 통합 |
| 분석 결과 | **Graded history-dependent changes in attention access** | **A — 측정한 현상에 한정** | C1·C5의 N64, N72, N73. C7 재도입 안 함 |

여기서 A/B/C는 이번 요청의 분류다. 초안 44–51행의 기존 공식 등급은 최종 설정과 두 판정 통과 여부에 따라 별도로 관리해야 한다.

#### Contribution 1 — Asymmetric membrane-guided spiking attention

> We introduce an asymmetric spiking attention architecture in which a separate token-recurrent pathway supplies graded queries from pre-reset somatic membrane potentials through BatchNorm alone, while the attention backbone generates binary keys and values.

**유지할 이유**

- SpikeWeave의 soma event → Q/K projection과 직접 구별된다.
- 별도 query projection과 query neuron이 없다.
- K_m·K_ms 결과가 나와도 F의 구조적 정의는 유지된다.

**한계**

SHD에서 L > F, Q2 > Q1이며 K_m·K_ms의 평균도 F보다 높았다. 따라서 superior coupling이나 superior accuracy를 붙이지 않는다. 초안 408, 772–774행.

#### Contribution 2 — Pathway-specific temporal processing and conditional order benefits

> We combine one neuronal update per sequential token in the recurrent pathway with repeated simulation in the attention backbone. Under the tested bias-free protocols, the resulting model outperformed the order-shuffled recurrent control on SHD and the frame-order-invariant backbone on SHD and MIT-BIH.

**유지할 이유**

- N75의 SHD 두 비교가 모두 5/5 shown이다.
- N57의 MIT-BIH F − R 및 F − D도 5/5 shown이다.

**한계**

현재는 Hippocampus 반복의 이점이 확인되지 않았다. MIT-BIH에서는 bias를 켜면 F의 우위가 확인되지 않는다. 제목에서부터 conditional이라는 범위를 유지해야 한다. 초안 754–755, 772행.

#### Contribution 3 — Reduced estimated cost of the direct membrane-query interface

> Across the tested query and key configurations, the reference model reduced estimated synaptic energy relative to projected query variants on MIT-BIH and graded membrane-derived keys on SHD. The accuracy comparisons did not establish equivalence or non-inferiority.

**유지할 이유**

- N71, N76, N77에서 각각 실제 내부 비교가 있다.
- Parameter와 syops의 절감 폭을 구체적으로 제시할 수 있다.
- Accuracy 우위가 나오지 않은 비교도 비용 측면의 차별점은 남는다.

**한계**

비교 대상과 비용 산정 범위를 문장에 반드시 남긴다. N77의 2.45%는 상당 부분 MAC 분류에서 발생한 차이다. 초안 768, 773–774행.

#### 별도 분석 결과 — Graded history-dependent changes in attention access

> In trained models, perturbing earlier inputs changed later attention-score differences and key rankings under query-norm control. On MIT-BIH, graded changes in channels with unchanged somatic spikes also affected some predictions.

이 결과는 활용 가치가 높다.

| 근거 | 실제 확인된 내용 |
|---|---|
| N64, 초안 761행 | MIT-BIH에서 K/V와 현재 patch를 고정하고 query norm을 맞춰도 key 순위와 일부 예측이 바뀜 |
| N72, 초안 769행 | ETTh1·ETTm1 모두 상대 score 변화 shown. 예측 변화는 ETTm1 shown, ETTh1 mixed |
| N73, 초안 770행 | 동일 soma spike를 유지한 channel의 graded 변화만 넣어도 attention과 일부 예측이 바뀜 |

다만 N73의 norm-controlled prediction flip은 0.08–0.23% 수준이다. 작은 효과의 존재를 확인한 결과로 표현해야 한다.

이 분석은 **graded readout을 사용하는 구조가 실제로 어떤 신호에 반응하는지 보여주는 결과**로 배치한다. 평가 protocol 자체를 contribution으로 되살리지 않는다. 사용자 결정은 `log_qa31_results_and_contribution_discussion_0348.md:123–129`에 명시돼 있다.

### 3.3 PAPER_DRAFT 문장별 교체 권고

실제 문서 수정 없이 교체 문장을 제시한다.

| 위치 | 권고 조치 | 교체 문장 |
|---|---|---|
| T0, 초안 64행 | 위 권고 T0로 교체 | “We investigate how token-recurrent neuronal states condition full-window spiking attention through graded membrane queries.” |
| C1, 415행 | `linear cost` 제거. 표현 능력과 task benefit 구분 | “A token-recurrent neocortical pathway produces within-window membrane states containing decodable past-token information and provides order-sensitive queries in the bias-free configuration.” |
| C2, 492행 | 독립 contribution에서 ①·②의 구조 설명으로 통합 | “The recurrent pathway advances with token order, while the attention backbone processes the same observation window over repeated simulation steps.” |
| C3, 509행 | **withdrawn 권고** | “The observed context-length effects varied across datasets, input lengths and checkpoint-selection conditions.” |
| C4, 531행 | Method 절로 이동. `on par`, `without their extra parameters` 삭제 | “Each population LIF unit combines four non-resetting branches with fixed decay coefficients through learned mixing weights and a separately resetting soma.” |
| C5, 547행 첫 문장 | 주 contribution으로 유지 | “The attention query is the BatchNorm-normalized pre-reset membrane of the final neocortical soma, with no additional query projection or query neuron.” |
| C5, 547행 두 번째 문장 | 비용과 정확도 판독을 별도 문장으로 분리 | “The direct readout reduced estimated synaptic energy relative to the tested projected readouts on MIT-BIH. Its accuracy advantage was not established.” |
| C6, 582행 | 범용성과 저전력의 결합 주장 축소. ETT 결과는 별도 Results로 유지 | “Under the selected checkpoint rule, the model achieved competitive average forecasting errors on ETT with low estimated synaptic-operation energy relative to the archived SpikF implementation.” |
| C7, 410·614행 | 제외 유지 | 별도 contribution 문장 없음 |

C3 철회는 N05·N24·N38·N40·N59·N70을 종합한 권고다. 특히 E18에서는 prefix를 전달한 F가 boundary-reset 대조보다 MSE가 2.19% 높았고, N70의 고정 weight 개입에서는 branch reset으로 오히려 MSE가 5.334% 낮아졌다. 초안 702, 721, 735, 737, 756, 767행.

### 3.4 §1A의 이야기 순서

기존 §1A의 C-a → C-b → C-c는 유지할 수 있다. 다만 위상을 바꾸는 것이 좋다.

| 기존 | 권고 |
|---|---|
| C-a. Token-wise neuronal state update | SpikeWeave와 공유하는 동기와 원리. 경로별 시간 배분으로 연결 |
| C-b. Multi-timescale population LIF | Neocortex 구현의 설계 근거 |
| C-c. Membrane-guided spiking attention | **주된 구조 차별점** |
| 평가 protocol | 실험 방법으로 유지 |
| 현재 약한 부분 | 내부 비용 비교와 graded-state 접근 결과를 별도 실증 결과로 추가 |

초안 98–105행의 Introduction 표와 273–278행의 학계별 contribution 설명도 이 순서에 맞춰 정리할 필요가 있다.

---

## Q4. 후속 실험 사전 해석표

아래는 **등록 전 해석 권고**다. 새로운 실험 결과나 확정된 등록 규칙으로 간주하면 안 된다.

### 4.1 공통 판독 원칙

기존 설정을 유지한다면 다음 구분을 권고한다.

- `>`는 해당 실험에 등록한 차이 기준을 통과했을 때 사용한다.
- `≈`는 사전에 정한 동등성 기준을 통과할 때만 사용한다.
- `no clear difference`는 차이를 확립하지 못했다는 뜻으로 남긴다.
- Accuracy, syops, 실제 latency, peak memory는 각각 따로 판정한다.

기존 5-seed 분류 규칙은 평균 차이 0.5 %p 이상, 같은 방향 4/5 이상이다. 동등성 검정은 포함돼 있지 않다. 초안 686–688행.

동등성이 필요한 경우 paired difference의 90% CI가 사전에 정한 범위에 들어오는 규칙이 후보가 될 수 있다. 예시 범위는 ±0.5 %p다. 이는 BP의 제안이며 아직 등록된 조건이 아니다. `log_discussion_0443.md:114`.

### 4.2 (A) Hippocampus 반복 \(T_h\in\{1,2,4\}\)

**목적:** 반복 simulation이 실제로 F의 task performance에 기여하는지 확인한다.

다음 값을 과제별로 등록하는 것을 권고한다.

\[
G_t=F_t-D_t
\]

\[
I_{4,1}=(F_4-F_1)-(D_4-D_1)=G_4-G_1
\]

\(F_4-F_1\)만 보면 반복이 일반적인 backbone 성능에 주는 효과와 F에 특이적인 효과를 분리하기 어렵다.

| 결과 | contribution 문장 변화 | 판정 |
|---|---|---|
| **F₁ ≈ F₄**, 비용도 F₁이 낮음 | “A single simulation step was sufficient within the tested accuracy margin.” | 반복 필요성 철회. 단일 step 구현의 비용 이점 강화 |
| F₁ − F₄가 no clear difference | “We did not establish a performance benefit from repeated simulation.” | 반복 필요성 약화. 동일 accuracy 주장 금지 |
| **F₄ > F₁**, D₄와 D₁은 차이 미확립, interaction 양수 | “Repeated simulation provided an additional performance benefit in the recurrent-query architecture.” | C2의 경로별 시간 배분 근거 강화 |
| F₄ > F₁, D₄ > D₁이고 개선 폭이 유사 | “Both architectures benefited from additional simulation steps.” | 반복의 일반 효용 강화. F 특유의 분업 효과는 미확립 |
| F₄ > F₁인데 D가 더 크게 하락해 G₁ > G₄ | “The recurrent-query model retained a larger relative advantage at a reduced simulation budget.” | 저반복 조건에서 F의 상대적 강점 강화. 반복 필요성과는 별개 |
| F₁ > F₄ | “Reducing simulation steps improved performance under the tested protocol.” | \(T_h=4\) 선택 근거 철회. 기준 모델 재검토 |
| F₂ ≈ F₄이고 F₂ > F₁ | “Two simulation steps met the prespecified performance criterion at reduced estimated cost.” | \(T_h=2\) 후보 강화 |
| MIT-BIH와 SHD 방향이 다름 | 과제별 결과로 분리 | 보편적인 최적 \(T_h\) 주장 철회 |

**주의할 혼입 요인**

1. \(T_h=1\)에서는 Hippocampus LIF의 token당 발화 기회가 한 번이다. 반복 횟수, integration, threshold 통과 기회가 동시에 달라진다.
2. BN의 입력 분포, firing rate, gradient 경로, step aggregation도 달라질 수 있다.
3. F와 D가 같은 방향으로 좋아져도 「내용은 반복해야 한다」는 기능적 분업을 입증하지는 않는다.
4. 기존 SHD script가 \(T_h=4\)를 강제한다는 기록이 있다. 변경 후 저장 \(T_h=4\) 조건의 재현 점검이 필요하다.
5. \(T_h=1\)의 energy 0.33×, \(T_h=2\)의 0.55×는 기존 **추측**에 해당하는 어림값이다. 측정 결과로 사용하면 안 된다.

근거는 `log_discussion_0443.md:120`, 초안 605, 754행이다.

**중요한 수정 의견:** 기존 논의의 “\(T_h=1\)에서 F − D가 커지면 시간 분리의 가장 강한 근거”라는 해석은 지나치다. 그 결과는 F가 반복 축 축소에 더 잘 견딘다는 근거가 될 수 있다. 반복이 F의 내용 표현에 필요하다는 근거는 \(F_4-F_1\)에서 별도로 확보해야 한다.

### 4.3 (B) SHD relative position bias on

**목적:** 기존 F − D gap이 D에 명시적인 위치 정보를 제공한 뒤에도 유지되는지 확인한다.

\[
I_B=(F_{\mathrm{on}}-D_{\mathrm{on}})
-(F_{\mathrm{off}}-D_{\mathrm{off}})
\]

| 결과 | contribution 문장 변화 | 판정 |
|---|---|---|
| **D가 개선되고 F가 유지되며 gap 소실**, 음의 interaction 확인 | “The advantage over the order-invariant baseline diminished when relative position bias was introduced.” | bias 없는 조건의 개선으로 한정. 위치 정보 이상의 우위 주장 철회 |
| D와 F가 모두 개선되고 F 우위 유지 | “The recurrent-query model retained an advantage with the tested relative position bias enabled.” | 순서 정보를 가진 대조에 대한 근거 강화 |
| D가 개선해 F를 뚜렷하게 추월 | “Relative position bias provided a stronger alternative on SHD under this protocol.” | 위치표 대체 및 실용 우위 주장 철회 |
| F만 하락해 gap 소실 | “The recurrent-query configuration was sensitive to the added bias.” | D가 순서를 얻어 따라잡았다는 설명 금지 |
| 둘 다 변화 불명확, gap 유지 | “The observed advantage persisted under the tested bias configuration.” | 조건 확장. bias의 불필요성은 미확립 |
| F와 D의 차이만 not shown이고 interaction도 불명확 | “We did not establish a performance difference with bias enabled.” | gap 감소 자체도 확정하지 않음 |

**혼입 요인**

Relative position bias는 단순히 위치 정보를 알려주는 입력에 그치지 않는다.

\[
Y_i=sq_iK^\top V+\sum_j b(i-j)v_j
\]

두 번째 항은 query에 의존하지 않는 위치별 value 혼합 경로다. 따라서 bias를 켜서 D가 개선되어도, 정확히 어떤 기능이 개선에 기여했는지는 분리되지 않는다.

MIT-BIH의 기존 결과가 이 실험의 직접적인 선례다. `log_discussion_0443.md:75–77`, 초안 464–468, 754–755행.

### 4.4 (C-ii) SHD causal mask 재학습

**목적:** D에 causal connectivity를 제공하면 recurrent query와의 성능 차이가 얼마나 달라지는지 확인한다.

\[
I_C=(F_C-F)-(D_C-D)
\]

기존 F, D와 새 F+C, D+C를 사용하는 2×2 비교가 적절하다.

| 결과 | contribution 문장 변화 | 판정 |
|---|---|---|
| **D+C가 개선되고 F+C와 gap 소실**, 음의 interaction 확인 | “The advantage diminished when causal connectivity was supplied to the baseline.” | D의 순서 불변성이 기존 gap에 관여한다는 해석 강화 |
| D+C ≈ F | “Causal masking provided a comparably performing alternative under the prespecified margin.” | F가 mask 없이 해당 수준에 도달했다는 설명 가능 |
| D+C > F | “The masked baseline achieved higher accuracy than the unmasked recurrent-query model.” | F의 실용적 우위 주장 약화 |
| F+C > D+C이며 F+C > F | “Recurrent queries and causal connectivity provided complementary benefits under this protocol.” | interaction까지 확인된다면 보완성 주장 강화 |
| F+C ≈ F, D+C < F+C | “The recurrent-query model retained performance with causal attention.” | causal 변형의 가능성 강화 |
| F+C < F, D+C > D | “The effect of causal masking differed across architectures.” | F가 full-window 접근에서 이득을 얻는다는 가설 강화. 원인 분리는 추가 진단 필요 |
| 두 모델 모두 악화 | “Restricting attention reduced performance in both tested architectures.” | causal mask 채택 근거 약화 |

**혼입 요인**

- 대각을 포함한 lower-triangular mask에서는 SHD의 한 query당 평균 합산 항 수가 100에서 50.5로 줄어든다.
- softmax가 없으므로 합산 항 감소가 current scale과 firing을 직접 바꾼다.
- D는 비음수 spike score를 사용하지만 F는 signed graded query를 사용한다. 따라서 같은 mask가 두 모델의 current에 미치는 영향이 다르다.
- mask는 접근할 수 있는 앞선 token뿐 아니라 행별 연결 수를 통해 위치 단서도 제공한다.
- dense matmul 뒤에 mask만 적용하면 QK 계산 자체는 줄지 않는다. 기존 `_op_counter`의 해석에도 주의해야 한다.

근거는 `log_discussion_0443.md:103–112`다.

**철회해야 할 해석:** D+C ≈ F가 나오더라도 “F의 membrane query가 causal mask와 같은 연산을 수행한다”는 주장을 할 수 없다. F+C ≈ F도 streaming 구현이나 비용 없는 online inference를 입증하지 않는다.

### 4.5 (C-i) 저장 checkpoint 진단

**목적:** accuracy 대조와 별도로 query의 순서 민감성, 미래 K/V 의존성, mask에 따른 current 변화를 확인한다.

| 진단 결과 | 강화하거나 약화할 문장 | 해석 한계 |
|---|---|---|
| predecessor permutation에서 F의 \(R_q>0\), D·P의 고정 위치 query 변화는 수치 오차 수준 | “At a fixed token and position, the query changed with the ordering of preceding tokens.” | 순수한 위치표로 설명하기 어려운 query 변화의 직접 근거 |
| \(R_q>0\)이고 score 순위와 일부 예측도 변화 | “Predecessor order affected attention access and some predictions.” | task accuracy 개선이나 유용한 회상을 입증하지 않음 |
| \(R_q>0\)이나 score·출력은 거의 불변 | query의 표현 민감성만 유지 | 유효한 attention 변화 주장 약화 |
| \(R_q\)가 거의 0 | 해당 checkpoint에서 순서 민감성이 실현됐다는 주장 약화 | 다른 입력과 개입까지 불가능하다는 결론은 금지 |
| suffix replacement에서 prefix query 고정, prefix attention output 변화 | “Prefix-conditioned queries retrieved information from later positions in the window.” | F의 attention이 causal하지 않다는 직접 근거 |
| suffix replacement에서 prefix query 자체 변화 | prefix causality 문장을 일시 보류하고 구현 확인 | BN, 입력 정규화, patch 경계, state 초기화 점검 |
| causal mask가 연결 수를 맞춘 random mask보다 더 크게 악화 | 특정 연결 패턴에 대한 민감성 근거 | 미래 정보의 효용으로 바로 해석할 수 없음 |
| causal·random mask가 비슷하게 악화 | 연결 수와 current 변화의 설명력이 커짐 | 미래 의존성이 없다는 증거는 아님 |
| causal mask가 random mask보다 덜 악화 | 과거 연결의 상대적 중요성 가설 강화 | OOD 개입과 retraining 결과를 분리해야 함 |

#### C-i 설계에서 중요한 세부 조건

**① predecessor permutation**

\[
R_q(i)=
\frac{\|q_i(X)-q_i(X')\|_2}
{\|q_i(X)\|_2}
\]

현재 token과 절대 위치뿐 아니라 suffix도 고정한다. Prefix token의 집합을 보존하고 순서만 변경한다.

추가 권고 사항은 다음과 같다.

- 현재 token 이전에 서로 다른 token이 최소 두 개 있는 위치에서 평가한다.
- 동일한 zero frame이 많은 SHD에서는 실제로 순서가 바뀐 비율도 기록한다.
- 작은 query norm의 분모 처리 규칙과 절대 변화량을 사전 지정한다.
- 여러 permutation을 사용하고 seed별 요약을 남긴다.
- Q 변화뿐 아니라 \(\Delta QK^\top\), centered score, key ranking 변화도 기록한다.
- D·P의 음성 대조는 고정 위치의 query와 해당 위치의 출력을 중심으로 한다. P는 앞선 위치들의 token과 위치표 대응까지 바뀌므로 전체 pooled prediction이 항상 불변이라고 가정하면 안 된다.

**② random mask**

행마다 causal mask와 같은 연결 수를 유지하고 diagonal 처리도 맞춘다. 여러 random draw를 사용한다.

이 대조 자체도 행별 연결 수를 통해 위치 단서를 유지한다. 따라서 순서 정보가 완전히 없는 대조라는 명칭은 부적절하다.

**③ suffix replacement**

Prefix의 tokenized input과 정규화 통계가 실제로 유지되는지 확인해야 한다. MIT-BIH는 patch가 겹치므로 원신호 교체 경계를 잘못 잡으면 prefix token도 달라진다.

또한 한 block 안에서

\[
Y^{\mathrm{full}}-Y^{\mathrm{causal}}=Y^{\mathrm{future}}
\]

가 성립하더라도 그 분해가 LIF와 MLP를 통과한 최종 logit까지 선형적으로 유지되지는 않는다.

근거는 `log_discussion_0443.md:106–111`, 초안 N48·N64·N72·N73, 745, 761, 769–770행이다.

**우선순위 판단:** C-i의 predecessor permutation은 현재 핵심 문장의 “token 순서를 쓰게 한다”를 더 정확한 관측 문장으로 바꾸는 데 가장 직접적인 후속 진단이다.

### 4.6 (K) MIT-BIH에서 K_m / K_ms 재현

SHD와 동일하게 H1, H2, H3를 구분하는 것이 좋다.

| 결과 | contribution 문장 변화 | 판정 |
|---|---|---|
| F가 K_m보다 싸고 accuracy도 뚜렷하게 높음 | “The reference key configuration improved both measured task performance and estimated synaptic cost on MIT-BIH.” | query-only의 MIT-BIH 실용 근거 강화 |
| F가 K_m보다 싸고 accuracy 동등성 확인 | “Hippocampal spike keys reduced estimated cost within the prespecified accuracy margin.” | MIT-BIH에서 비용과 accuracy 보전 근거 강화 |
| F가 싸고 accuracy no clear difference, 평균 K_m 우세 | “The estimated cost advantage replicated, while mean accuracy favored membrane-derived keys.” | 비용 근거 강화. accuracy 보전 주장은 유지 불가 |
| K_m > F | F의 정확도 보전 주장 철회 | SHD와 함께 membrane key 후보 강화 |
| K_ms > F, K_ms > K_m | “A spike key derived from recurrent membrane current improved accuracy in the tested configuration.” | query-only 원리 약화. K_ms를 차기 기준 후보로 검토 |
| K_ms > K_m만 재현 | “The key-LIF benefit was observed on both tasks.” | H2의 과제 간 재현 강화. F 선택과 별도 |
| H2 방향 역전 또는 불명확 | SHD에 한정한 H2 결과 유지 | spike key 일반 우위 철회 |
| F의 비용 우위 미재현 | 비용 차이를 SHD에 한정 | 비용의 과제 일반화 철회 |

**혼입 요인과 판독 제한**

- F와 K_m은 key의 출처와 표현 형태가 함께 달라진다.
- K_ms와 K_m은 별도로 학습한다. 동일한 수치의 전류를 공유하는 checkpoint 개입이 아니다.
- K_ms의 활성 검사와 seed 집중도를 사전 지정한다.
- MIT-BIH에서 membrane projection MAC의 상대 비용이 SHD보다 클 가능성이 있다. 이는 **추측**이며 직접 측정해야 한다.
- SHD에서 사용한 비용 label의 MAC 조건을 MIT-BIH에 그대로 복사하지 말고 해당 tensor 크기에 맞춰 산출한다.
- K_m의 Q와 K는 simulation step 사이에 공유되므로 attention 곱을 실제 실행 기준과 재사용 가능한 연산 기준으로 각각 보고하는 것이 유용하다.

근거는 `log_qa32_results_0712.md:4–16,59–70,125–145`, 초안 688, 774행이다.

### 4.7 (S2) soma 없는 branch-spiking Neocortex

**판정:** 진행 가치가 있는 구조 탐색이다. 기존 F를 단순하게 확장한 확인 실험으로 해석하면 안 된다.

S2에서는 다음이 동시에 바뀐다.

| 요소 | F | Q1 | S2 제안 |
|---|---|---|---|
| branch | reset 없음 | reset 없음 | branch별 발화·reset |
| soma | 있음 | 있음 | 없음 |
| 층간 주요 spike 전달 | D | D | 4D |
| readout | soma pre-reset membrane | branch state | branch membrane |
| query | BN | Linear + BN | Linear + BN |
| query LIF | 없음 | 없음 | 없음 |

기존 `pop_soma='none'`은 member spike를 `amax`로 합쳐 D 차원으로 되돌린다는 기록이 있다. 사용자가 원하는 `[N,B,4,D]` 전달 구조를 구현한 경로가 아니다. `log_discussion_1223_1842.md:21,39–42`.

#### 사전 해석표

| 결과 | contribution 문장 변화 | 판정 |
|---|---|---|
| S2 > Q1, S2 > F | “A soma-free branch-spiking pathway improved performance over the tested soma-based configurations.” | 독립적인 architecture 후보로 승격 |
| S2 > Q1, F와 no clear difference | “Branch-level spiking improved the projected branch-readout configuration.” | S2의 국소 개선. F 교체 근거는 부족 |
| S2 ≈ F이고 latency·peak memory 모두 개선 | “The soma-free implementation reduced measured runtime and peak memory within the prespecified accuracy margin.” | 사용자의 시간·메모리 동기에 직접적인 근거 |
| S2 ≈ F이나 비용 증가 | 구조 대안이라는 설명만 유지 | 시간·메모리 개선 주장 철회 |
| S2 > F이나 비용 증가 | accuracy–cost trade-off로 보고 | 효율 개선 주장 금지 |
| S2 < Q1 또는 F | 현재 구현에서 soma 제거의 실용 근거 약화 | soma가 보편적으로 필요하다는 결론은 금지 |
| 일부 branch가 침묵하거나 과도하게 발화 | 구조 우열 판정 보류 | reset, threshold, initialization 문제를 먼저 구분 |
| SHD에서만 개선 | SHD 조건부 결과로 한정 | 긴 sequence에서 항상 유리하다는 주장 금지 |

기존 N76의 G1은 MIT-BIH +0.206 %p, SHD 정확히 0 %p로 두 과제 모두 `not shown`이다. SHD의 G2는 Q2 > Q1이었다. 이 결과는 soma가 있는 1단계에서 나온 것이므로 S2의 성공이나 실패를 예측할 직접 근거가 없다. 초안 687, 773행, `log_qa31_results_and_contribution_discussion_0348.md:109–120`.

#### S2에서 추가해야 할 통제

1. **S2 vs Q1을 주 대조로 권고한다.** 둘 다 4D → D projection과 graded query를 사용한다. 그래도 branch reset, 층간 전달, soma 제거 효과가 함께 남는다.
2. **S2 vs F를 실용 비교로 둔다.** 사용자가 실제로 교체할 가치가 있는지를 확인한다.
3. 동일 GPU, batch size, dtype, warm-up, synchronization 조건에서 training step time, inference latency, peak allocated memory를 측정한다.
4. branch별 firing rate, dead channel, reset 크기, query RMS를 기록한다.
5. Projection을 token마다 한 번 계산하는지 \(T_h\)번 계산하는지 명시한다.
6. query LIF를 생략한 것이 시간·메모리 절감의 원인이라고 주장하려면 동일 S2의 query LIF on 대조가 필요하다. 기존 Q2로는 그 효과를 분리할 수 없다.
7. multi-timescale의 필요성을 주장하려면 동일 S2 안에서 homogeneous τ 대조가 별도로 필요하다.

비용 위험은 이미 관측됐다. MIT-BIH의 Q1은 F 대비 syops 4.793×, SHD는 1.138×다. 그러나 이는 S2의 실측 시간이나 메모리 결과가 아니다. `log_qa31_results_and_contribution_discussion_0348.md:52–59,66–74,142–148`.

**추측:** soma 제거로 일부 state와 계산이 줄더라도, 4D 층간 전달 및 query projection의 추가 비용이 이를 상쇄할 수 있다. 기존 branch reset 구현이 \(\theta/\tau_k\)라면 느린 branch가 과다 발화할 위험도 있다. 해당 구현 기록은 `log_discussion_1223_1842.md:41–42`에 있다.

---

## Q5. 과장·오류 목록

P1은 연구 결론을 바꿀 수 있는 문제, P2는 문장 또는 근거 범위 수정이 필요한 문제, P3는 기록 정합성 문제다. 이미 한계 절에서 정정한 문장도 대표 주장에 남아 있다면 지적 대상에 포함했다.

### P1 — 결론을 바꾸는 문제

| ID | 대상 | 문제 | 권고 |
|---|---|---|---|
| P1-1 | 재정리안, `log_discussion_0443.md:93–94` | causal membrane query를 causal attention처럼 이해할 수 있다. Training의 BN과 미래 K/V 접근을 누락한다. | `prefix-conditioned queries at inference`와 `unmasked full-window attention`을 명시 |
| P1-2 | 재정리안, 같은 파일 93–96행 | 「언제 / 무엇」을 배타적인 정보 분리로 해석하거나 Q-only를 최적 원리로 읽을 위험이 있다. SHD L > F 및 N77과 충돌한다. | 경로별 시간 처리와 F의 interface 선택으로 한정 |
| P1-3 | 초안 T0, 64–70행 | `task-general`, `Transformer-level accuracy`, `a small fraction of the energy`의 결합이 과도하다. AD에서 PA-F1 worse이고 D보다 energy가 높은 과제도 있다. | T0 전면 교체. 초안 591–598, 723, 772행 |
| P1-4 | 초안 C1, 415행 | `at a cost linear in the number of tokens`는 기본 실행 구현과 모순된다. Full attention도 그대로는 quadratic이다. | 삭제. SHD의 `--neo_linrec 1`을 별도로 설명. 초안 486, 686, 772행 |
| P1-5 | 초안 C3, 509행 | context가 길수록 기여가 증가한다는 일반 명제와 attention window를 늘리지 않고 이득을 얻는다는 명제가 모두 부족하다. | C3 `withdrawn`. 초안 515–524, 756, 767행 |
| P1-6 | 초안 C4, 531행 | `on par`는 동등성처럼 읽히고, heterogeneous τ의 필요성이나 parameter 절감 효과도 입증되지 않았다. | 독립 성능 contribution에서 제외. 초안 534–542, 760, 767, 773행 |
| P1-7 | qa32 이후 비용 해석 | `supported`를 accuracy preservation으로 해석하면 결론이 바뀐다. F는 세 구성 중 평균 accuracy가 가장 낮고 K_m이 bar B를 통과했다. | 비용 label과 accuracy 판정을 분리. `log_qa32_results_0712.md:11–16,125–135` |
| P1-8 | 초안 §1A·C1의 memory utility 해석, 70, 137, 417행 | Decodability, fixed-weight sensitivity, retrained task benefit을 하나의 인과 사슬로 해석할 위험이 있다. | 세 결과 수준을 구분. N19·N34·N64·N73·N74, 초안 716, 731, 761, 770–771행 |

### P2 — 문장 수정 필요

| ID | 대상 | 문제와 수정 |
|---|---|---|
| P2-1 | BP 영문, `log_discussion_0443.md:90` | `directly supplies`에 BN을 명시한다. `without explicit positional encoding`은 bias off 조건으로 제한한다. |
| P2-2 | BP 영문, 같은 파일 90행 | `At inference`에 frozen BN statistics와 token-level prefix라는 범위를 붙인다. ETT의 window normalization도 고려한다. 초안 769행 |
| P2-3 | 재정리안, 같은 파일 94행 | “query 하나”는 window 전체에 query 하나를 쓰는 것처럼 읽힐 수 있다. `one graded query per token, shared across simulation steps`로 구체화한다. |
| P2-4 | 재정리안, 같은 파일 70행 | “spike는 reset으로 시간 흔적을 지운다”는 과장이다. Subtractive reset은 흔적을 부분적으로 줄일 수 있고 branch state는 유지된다. `spikeweave.txt:107–111,500–503` |
| P2-5 | 같은 파일 72행 | “뚜렷한 정확도 손해 없이 더 싸다”만 단독으로 쓰면 N77의 평균 열세와 reverse bar를 숨긴다. 비용, 평균, 등록 판독을 함께 제시한다. |
| P2-6 | 같은 파일 120행 | \(T_h=1\)에서 F − D 증가를 반복의 필요성 근거로 해석하면 안 된다. \(F_4-F_1\)과 interaction을 구분한다. |
| P2-7 | 초안 109, 114, 210, 215행 | Transformer와 spiking attention이 일반적으로 과거를 담지 못한다는 설명은 너무 넓다. 해당 direct-encoding backbone과 token 간 순서 정보로 제한한다. SpikeWeave 자체가 반례다. `spikeweave.txt:120–133` |
| P2-8 | 초안 135–137행 | 모든 위치의 state를 남기는 것 자체를 SpikeWeave 대비 독자적 delta로 쓰기 어렵다. SpikeWeave도 위치별 event sequence를 구성한다. `spikeweave.txt:401–428` |
| P2-9 | 초안 156, 188–196행 | \(\tau\times\mathrm{stride}/f_s\)를 정확한 지수 감쇠 시간으로 표현하면 부정확하다. N63의 decay가 \(1-1/\tau\)라면 유효 시간은 \(-\Delta t/\log(1-1/\tau)\)다. 초안 760행, `spikeweave.txt:505–513` |
| P2-10 | 초안 201, 250–251, 422, 554행 | “차이가 없다”, “같다”는 표현을 등록 기준에서 명확한 차이를 확인하지 못했다는 표현으로 변경한다. 특히 SHD F − L reversed를 §1A에도 반영한다. 초안 772행 |
| P2-11 | 초안 492–503행 | `fast`와 `slow`를 실제 latency나 학습 속도의 차이로 읽을 수 있다. `CLS-inspired` 및 계산 축의 차이로 제한한다. |
| P2-12 | 초안 547행 | `at lower energy`에 비교 대상, 과제, syops 범위를 명시한다. BN-only readout 비교 N50에서는 energy가 0.987–1.003×다. 초안 747행 |
| P2-13 | 초안 582–592행 | SpikF accuracy는 공개 표, energy는 별도 구현의 저장 추정치다. 16칸 중 12칸이 H720 checkpoint의 출력층 shape 변경 추정이라는 점을 대표 결과에도 표시한다. |
| P2-14 | 초안 582, 608–611행 | ETT 규칙 (a)의 사후 선택, 규칙 (b)의 SpikF line fail, rounding sensitivity를 함께 제시한다. N01의 내부 등록 통과는 그대로 보존한다. |
| P2-15 | 초안 594행 | AD의 AUC-PR이 D와 “같다”는 표현을 수정한다. 실제 평균은 21.05 대 21.09, no clear difference다. PA-F1은 −1.45 %p worse다. 초안 723행 |
| P2-16 | 초안 598행 | 1.042×와 1.115× 비교의 분모가 D인지 U인지 기록이 충돌한다. 해당 수치는 원자료 확인 전 보류한다. `SPIKEWEAVE_COMPARISON_REPORT_KO.md:280–283` |
| P2-17 | 초안 784행 | “layer 사이 신호는 spike로 남는다”가 382행과 549행의 기존 정정에 모순된다. Linear 입력은 spike이고 별도의 실수값 residual stream이 전달된다고 고친다. |
| P2-18 | 초안 105, 260–278행 | C7 제외 결정 뒤에도 Introduction 표와 시계열 학계 contribution에 평가 방법 자체가 남아 있다. Methods와 Results로 이동한다. |
| P2-19 | `log_discussion_0443.md:57` | “기억 길이는 설계대로 달성됐다”는 근거에 옛 population f-LIF 결과가 섞여 있다. 현 pop LIF의 heterogeneous τ 효과로 일반화하지 않는다. 같은 파일 37–55행 |

### P3 — 기록 정합성 및 용어

| ID | 대상 | 권고 |
|---|---|---|
| P3-1 | 초안 130, 182, 238, 346, 366–368행 | SpikeWeave 전문 미확보라는 과거 상태를 갱신한다. 현재는 제공된 원문으로 Eq. 10, 21, 22를 확인할 수 있다. |
| P3-2 | `SPIKEWEAVE_COMPARISON_REPORT_KO.md:60,228,335,381` | qa32가 진행 전이라는 기록은 역사적 상태다. 현재 논문 근거에는 N77을 사용한다. |
| P3-3 | 초안 560행 | E16이 제안 단계라고 남아 있다. N58 완료 상태와 맞춘다. |
| P3-4 | 초안 604, 610행 | checkpoint 규칙이 사용자 결정 대기라는 표현과 (a) 채택 기록을 시간 순서에 맞춰 정리한다. |
| P3-5 | 초안 611, 757행 | 규칙 (a) D8 행이 H720에만 있다는 설명과 N60의 H96 새 run 기록이 충돌한다. 기존 run의 정확한 재사용 가능성은 **미확인**이다. `log_discussion_1223_1842.md:43` |
| P3-6 | `log_discussion_0443.md:115` | SpikeWeave의 publication status와 제공된 manuscript의 상태를 구분한다. 채택은 사용자 전언이며 독립 검증은 **미확인**이다. |
| P3-7 | `log_discussion_1223_1842.md:37` | SHD에서 L이 최고라는 기록은 당시 결과다. 현재 관측 평균 최고는 Q2 83.83%다. Q2 − F는 보고 전용이다. `baseline_table_qa32.md:40–46` |

### 문헌 관련 감사 한계

이번 감사에서 원문을 직접 대조한 외부 논문은 제공된 `spikeweave.txt`다. 다음 항목은 현재 `in/`의 기록만으로 최초성을 판단할 수 없다.

- MASSANet 전문 — **미확인**.
- Sci. Sin. Inf. 2026의 membrane spatio-temporal attention 전문 — **미확인**.
- Decision SpikeFormer, BiSpikCLM 등 causal SSA 관련 문헌의 원문 — 이번 감사에서 **미확인**.
- 별도 recurrent pathway, BN-only pre-reset Q, binary K/V 조합의 세계 최초 여부 — **미확인**.

근거는 초안 354–368행, `log_discussion_0443.md:108,125`다.

---

## 사용자에게 물어야 할 결정

후속 실험의 진행 여부는 이미 결정됐으므로 다시 물을 필요가 없다. 논문 구성과 등록 기준에 관해 다음 결정이 남아 있다.

| 결정 | 감사 권고 |
|---|---|
| 1. 「언제 / 무엇」을 논문의 중심 설명으로 유지할 것인가 | **유지**. 설계 동기로 사용하고 배타적 정보 분리 주장은 제외 |
| 2. F를 기준 모델로 유지할 것인가 | **현재는 유지**. K와 S2 결과를 보고 교체 여부 결정 |
| 3. C3를 공식 철회하고 C4를 Method로 내릴 것인가 | **둘 다 권고** |
| 4. Contribution을 구조·조건부 순서 이득·내부 비용 비교의 세 항목으로 구성할 것인가 | **권고**. N64·N72·N73은 구조의 실증 근거로 배치 |
| 5. (A), (B), (C-ii), (K), (S2)에서 accuracy 보전을 주장할 필요가 있는가 | 필요하다면 동등성 또는 비열등성 기준과 허용 폭을 결과 전에 결정 |
| 6. S2의 「시간 + 메모리」를 채택 기준으로 사용할 것인가 | 사용한다면 latency와 peak memory를 실제 측정하고 accuracy와 별도 판정 |

현재 가장 방어력이 높은 논문 방향은 **별도 token-recurrent 경로의 graded membrane이 full-window spiking attention의 query를 직접 구성하는 구조**를 전면에 두고, 그 구조에서 관측한 순서 민감성, 조건부 성능 개선, 구체적인 비용 차이를 각각 제시하는 것이다. SpikeWeave와 공유하는 출발점은 명시적으로 인용하면 된다.

이번 감사에서는 어떤 파일도 생성하거나 수정하지 않았다.