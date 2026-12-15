동의하지 않는 부분부터 적겠습니다.

- **[P1 · 틀림]** “carried state의 정확도 이득은 학습 절대 위치 code로 대신할 수 있는 크기를 넘지 않는다.” 이번 결과는 **이득의 상한, equivalence, non-inferiority, 대체 가능성**을 입증하지 않습니다.
- **[P1 · 고쳐야 함]** “위치 vector로 같은 만큼 이상 얻어진다.” **관측 평균에 한정하면 맞지만**, 일반적인 성능 관계나 동일한 정보의 대체로 읽히면 과합니다.
- **[P2 · 고쳐야 함]** “정확도 차이는 없다.” 등록 판정은 **“차이가 확인되지 않았다”**입니다.
- **[P2 · 고쳐야 함]** 예상 채점의 `16/21`은 등록된 **label 전체 단위**와 맞지 않습니다. 아래에서 설명하듯 **비교 판정 14/18, label 1/2**, 합치면 **15/20**이 더 충실합니다.

수치 재계산에서 실험을 다시 해야 할 오류는 발견하지 않았습니다. 파일 생성·수정, 학습, checkpoint 추론은 하지 않았습니다.

이하 F는 **state-carrying direct membrane-query model**, L은 **late additive fusion**, LM은 **memoryless late fusion**, M은 **memoryless direct query**, U는 **Neocortex-removed control**, P는 **memoryless + learned absolute-position control**, D는 **SpikeDE neuron 구현을 사용하는 Spikformer 비교 model**입니다. LIF는 **Leaky Integrate-and-Fire**, BN은 **Batch Normalization**, syops는 **synaptic operations**입니다. 아래 우선순위 P1/P2/P3는 비교 이름 P1/P2와 구분합니다.

**1. 수치·판정 검증: 동의. 평균표 두 칸만 P3 수정**

판정기와 재계산 script를 실행하지 않고, 별도로 작성한 읽기 전용 계산으로 raw의 십진수를 직접 읽었습니다. 그 뒤 출력과 대조했습니다.

요청한 비교의 독립 재계산은 다음과 같습니다. seed 순서는 **42 / 7 / 2026 / 123 / 1024**, 단위는 macro-F1 **percentage points**입니다.

| 비교 | bias | seed별 차이 | 평균 | 양수 seed | 읽기 |
|---|---|---|---:|---:|---|
| G1 F−L | 끔 | +0.3771 / +0.4810 / +0.2595 / −0.1771 / −0.7193 | +0.04424 | 3/5 | not shown |
| G1 F−L | 켬 | −0.5070 / +0.0426 / +0.0311 / +0.0588 / −0.1585 | −0.10660 | 3/5 | not shown |
| P1 F−P | 끔 | −0.3995 / −0.1903 / −0.2041 / +0.2480 / −0.7162 | −0.25242 | 1/5 | not shown |
| P1 F−P | 켬 | −0.4843 / −0.1037 / −0.3134 / −0.5083 / +0.0593 | −0.27008 | 1/5 | not shown |
| P2 P−M | 끔 | +1.0728 / +0.3535 / +0.4276 / +0.3046 / +0.5078 | +0.53326 | 5/5 | shown |
| P2 P−M | 켬 | +0.1720 / +0.1268 / +0.1368 / +0.1051 / +0.1323 | +0.13460 | 5/5 | bar only |
| F−U | 끔 | +0.9188 / +0.4550 / +0.6400 / +1.0241 / −0.3519 | +0.53720 | 4/5 | shown |
| F−U | 켬 | −0.1310 / +0.1754 / +0.1973 / −0.1247 / −0.1256 | −0.00172 | 2/5 | not shown |
| P−D | 끔 | +0.9050 / +0.6017 / +0.8260 / +0.7399 / +0.9645 | +0.80742 | 5/5 | shown |
| P−D | 켬 | −0.0520 / −0.0347 / −0.2298 / +0.1234 / −0.4467 | −0.12796 | 1/5 | not shown |
| P의 bias 효과 | 켬−끔 | −0.2606 / +0.2095 / +0.0823 / +0.4803 / −0.1217 | +0.07796 | 3/5 | not shown |
| M의 bias 효과 | 켬−끔 | +0.6402 / +0.4362 / +0.3731 / +0.6798 / +0.2538 | +0.47662 | 5/5 | bar only |

나머지를 포함한 **등록된 일반 비교·bias 효과 30개와 상호작용 4개**에서도 평균, 방향 수, energy 배율, 판정이 일치했습니다. 일반 비교는 F1과 energy의 반올림 범위를 독립적으로 움직여도 판정이 유지됐고, 상호작용도 안정적입니다. [새 bias-off raw](/home/yschoi/codex_audit_qa16_20261215/V/files/raw_qa16t.txt), [새 bias-on raw](/home/yschoi/codex_audit_qa16_20261215/V/files/raw_qa16tb.txt)

저장 행 선택도 등록과 일치합니다.

| cell | seed 42 / 7 / 2026의 suite | sha |
|---|---|---|
| F0 | `flif-v1-mitbih-rd` | `ebcf18399` |
| M0 | `flif-v1-mitbih-ctl` | `c75bce3a9` |
| U0 | `flif-v1-mitbih-nqu` | `486de068d` |
| D0 | `flif-v1-mitbih-r1` | `546d16ba5` |
| F1 / M1 / U1 | `flif-v1-mitbih-pe1` | `6ea4f79c1` |
| D1 | `flif-v1-mitbih-pe1sf` | `6ea4f79c1` |

seed 123 / 1024는 각각 `qa15t` / `qa15tb`, sha `6de61f99b`였습니다. D의 raw 조건명은 `spkall_lif`입니다. 독립 선택한 **저장 16부분의 내용 hash도 등록 당시 값과 모두 일치**했습니다. 등록 사본은 `f96bcf639`의 기록에 실제 포함되며, 제공된 판정기 사본도 해당 commit의 파일과 같습니다.

재현 gate는 F0/M0/U0/F1 각각 **42개 field 중 `time_s`, `sha`, `dir`을 제외한 39개 문자열이 모두 일치**했습니다. pool의 RESULT 34개와 제공된 raw도 일치합니다.

**[P2 · 범위 명시]** 초안이 gate를 노골적으로 과장하지는 않았지만, 결과 기록에도 등록의 한계 문장을 복원하십시오.

> “The reproduction gate matched 39 serialized RESULT fields for four seed-42 conditions. It does not establish bitwise identity of checkpoints or training trajectories, or reproduction across all seeds and conditions.”

39개는 독립적인 정확도 검사 39개가 아니라 설정·요약 metric 등을 포함한 field 수입니다. 이번 감사에서 실제 config·weight artifact 전체를 다시 검사한 것은 아니므로, 그 부분은 판정기와 pool 기록에 근거한 확인으로 구분합니다.

**[P3 · 고쳐야 함]** 초안 평균표에는 이중 반올림으로 보이는 오류가 있습니다.

| cell | raw에서 얻은 평균 | 소수 셋째 자리 표기 | 초안 |
|---|---:|---:|---:|
| P0 | 91.844460% | **91.844%** | 91.845% |
| LM0 | 91.213480% | **91.213%** | 91.214% |

어떤 비교 판정도 바뀌지 않습니다.

**2. 0절 나쁜 소식: 순서는 대체로 동의, 크기와 연결은 P2 수정**

direct–late 비교를 맨 앞에 둔 순서는 등록 주 질문과 맞습니다. 다음은 P의 관측 우세, 그다음 bias-on에서 D 대비 불리한 관측 방향으로 두면 됩니다.

다만 두 가지를 보강해야 합니다.

첫째, **P의 관측 우세는 숨길 필요가 없습니다.** `not shown`이 평균과 seed 방향을 보고하지 말라는 뜻은 아닙니다. 다음처럼 쓰면 정확합니다.

> “The learned-position memoryless control had higher observed mean macro-F1 than F by 0.252 and 0.270 percentage points without and with relative position bias, respectively, and was higher in four of five seeds in each setting. Neither comparison met the preregistered criterion for a clear difference.”

둘째, **F−M뿐 아니라 L−LM도 어느 설정에서나 `shown`이 아니라는 점**을 앞부분에 명시하는 편이 좋습니다. 이것이 direct interface 문제와 recurrent-state utility 문제를 구분합니다.

> “Neither coupling established a clear accuracy advantage over its corresponding memoryless control under either bias setting.”

이때 기존 memoryless 조작이 spike activity와 유효한 layer 계산까지 바꾼다는 한계를 붙여야 합니다.

빠진 중요한 연결은 다음입니다.

- bias-off에서 **F, L, P 모두 D보다 `shown`**입니다. 따라서 D 대비 이득은 **direct coupling이나 carried state에 고유한 현상으로 귀속되지 않습니다.**
- **F−U `shown`과 L−U `bar only`의 차이를 direct 우위로 읽으면 안 됩니다.** 실제 F−L은 +0.04424입니다. 문턱 양쪽에 놓인 결과가 기전 차이를 입증하지 않습니다.
- “P0가 일곱 cell 중 가장 높다”는 **관측 순위**로만 유지하십시오. “best model” 선정이나 일반화된 우위는 아닙니다.

예상 채점의 적중률은 scientific bad news보다 중요도가 낮습니다. 위 세 가지 뒤에 두는 것이 적절합니다.

**3. 4절 읽기와 사후 관찰: 핵심 두 문장은 P1 수정**

**P0−U0 대 F0−U0: 수치는 동의, 해석은 고쳐야 합니다.**

정확한 값은 +0.78962와 +0.53720입니다. 여기서 요청문에 있는 “둘 다 사후 계산”도 정정해야 합니다. **F−U는 등록된 G4 비교**이고, **P−U가 미등록 비교**입니다. 두 값을 함께 해석하는 부분이 사후 해석입니다.

또한

\[
(P-U)-(F-U)=P-F
\]

이므로, 이 비교는 F−P와 별개의 추가 증거가 아닙니다. 같은 평균 차이를 다른 기준점에서 표현한 것입니다. [초안 해당 문장](/home/yschoi/codex_audit_qa16_20261215/V/files/entry_results_draft.md:105)

교체 문장:

> “Without relative position bias, P had a larger observed mean gain over U than F did: +0.790 versus +0.537 percentage points. The P−U comparison was exploratory; this numerical ordering does not establish that learned position replaces carried state or provides equivalent predictive information.”

**bias 효과 차이: `consistent with`는 가능하지만, 현재 설명은 P2 보강이 필요합니다.**

네 차이도 맞습니다.

| 사후 contrast | 평균 | 양수 seed |
|---|---:|---:|
| bias 효과 M−P | +0.39866 | 5/5 |
| bias 효과 U−P | +0.52126 | 5/5 |
| bias 효과 M−F | +0.41632 | 4/5 |
| bias 효과 U−F | +0.53892 | 4/5 |

U−P와 U−F는 같은 수치 문턱을 사후 적용하면 넘습니다. 그러나 **등록된 네 상호작용과 별개인 exploratory contrasts**입니다. “상호작용이 전혀 없다”는 문장도, 이를 등록된 양성 결과로 승격하는 문장도 피해야 합니다.

권장 문장:

> “Exploratory contrasts show smaller observed gains from relative position bias in F and P than in M and U. This pattern is consistent with partially overlapping predictive functions, but does not identify shared information or a common mechanism.”

**“overlapping information”보다 “overlapping predictive functions”가 안전**합니다. 성능 차이만으로 표현 내부의 정보 중복을 식별하지 않았기 때문입니다.

대안 설명은 적어야 합니다.

- F/P의 bias-off 성능이 이미 높아 **추가 개선 여지가 작은 현상**. 다만 실제 performance ceiling을 측정한 것은 아닙니다.
- BN 통계, optimization, activation scale의 변화.
- M의 낮은 spike activity와 유효 계산 감소.
- P가 위치만 독립적으로 읽는 것이 아니라 **현재 token 내용과 위치 vector를 결합한 query**를 만든다는 점.
- relative bias가 query와 별개로 value mixing에도 영향을 준다는 점.

특히 **P는 model 전체가 position-only인 대조가 아닙니다.** query에는 현재 token 내용이 들어가며, attention은 다른 token의 key/value 내용도 읽습니다. 따라서 “위치만으로 과제가 풀렸다”는 해석은 틀립니다.

**“carried state의 이득은 위치 code로 대신할 수 있는 크기를 넘지 않는다”: P1 · 틀림.**

다음으로 바꾸십시오.

> “On this protocol, we did not establish an accuracy advantage of the state-carrying model over the memoryless model with learned absolute position. The observed mean differences favored the latter, but neither equivalence nor an upper bound on the benefit of carried state was established.”

마지막 “late fusion의 정확도 차이는 없다”도 다음으로 수정합니다.

> “Late fusion produced higher mean Neocortex firing rates, while its accuracy difference from direct querying did not meet the preregistered criterion in either setting.”

**4. contribution 세 축: 구조·표현·비용 근거를 분리하면 유지 가능**

세 축을 서로 독립적인 강한 novelty 세 개로 만드는 데에는 여전히 동의하지 않습니다. **하나의 구조 원리를 interface, representation, computational reuse의 세 면으로 설명하는 구성**이 방어 가능합니다.

| 축 | 판정 | 현재 방어 가능한 주장 문장 |
|---|---|---|
| ① **Direct pre-reset membrane-state querying** | **동의**, superiority는 제거 | “The last population-LIF layer supplies its pre-reset membrane potential to attention through BatchNorm alone, without a separate query projection or query neuron. Its accuracy advantage over the tested late additive fusion was not established in either bias setting.” |
| ② **Intrinsic within-window history representation** | **표현 근거 유지**, 정확도 귀속은 P1 축소 | “Frozen-state probes reveal decodable past-token information before task training, and interventions show that the pathway can affect predictions. An incremental accuracy benefit over the memoryless and learned-position controls was not established on the tested MIT-BIH protocol.” |
| ③ **Decoupling sequence integration from repeated spike simulation** | **기존 비교 결과 유지**, 해석 범위는 P2 축소 | “A token-stepped membrane trajectory is shared across four attention simulation steps. Against the tested independent four-repeat control, estimated synaptic energy was 19.95% lower without relative position bias and 21.12% lower with it; a clear accuracy advantage was established only without the bias.” |

축 ③의 **+0.549 percentage points와 −19.95%라는 기존 결과는 qa16 때문에 바뀌지 않습니다.** 다만 이번 결과는 그 이득을 “유용한 recurrent history를 더 효율적으로 계산한 효과”로 단정하기 어렵게 합니다. P도 낮은 synaptic estimate와 높은 관측 평균을 보였기 때문입니다.

따라서 구분해야 합니다.

- **유지:** 별도의 token trajectory를 만들고 반복 attention step에 공유한다는 구조.
- **유지:** 특정 independent-repetition control보다 낮은 추정 비용.
- **미확립:** recurrent history가 그 accuracy–cost 이득을 만들었다는 인과 귀속.
- **미확립:** 효율적인 memoryless·position-aware 대조 전반에 대한 우위.

현재 쓸 수 있는 가장 강한 통합 이야기는 다음 정도입니다.

> “We introduce a dual-path spiking architecture that exposes token-stepped pre-reset membrane states as attention queries and reuses them across repeated attention simulation steps. Probes and interventions establish history-sensitive representations and a computational route from earlier inputs to predictions. Controlled comparisons delimit their predictive utility: on 11-token MIT-BIH, direct querying did not establish an advantage over late additive fusion or a learned-position memoryless control. The architecture nevertheless reduced estimated synaptic cost relative to the tested independent-repetition design, with an accuracy advantage confined to the bias-free setting.”

쓰면 안 되는 문장:

- “Direct membrane querying is superior to late fusion.”
- “Intrinsic neuronal memory replaces positional encoding.”
- “Content-dependent history improves accuracy beyond learned position.”
- “The learned-position control proves that the state contains only position.”
- “Decoupling yields the same accuracy at lower energy.”
- “The implementation has linear cost in sequence length.”

마지막 두 문장은 각각 non-inferiority 미입증과 실제 구현 비용 문제입니다. **이번 결과는 contribution 문장을 더 강하게 만드는 증거보다, 주장 경계를 더 정확히 만드는 증거**입니다. [기존 S의 세 축과 제한](/home/yschoi/codex_audit_qa16_20261215/V/files/out_story_S.md:65)

**5. 다음 task: 1순위 유지, 첫 관문 설계는 P1 강화**

qa16이 특정 다른 dataset의 성공 가능성을 입증하지는 않습니다. 따라서 **ETTh2/ETTm2 bounded-attention forecasting을 1순위로 유지**하되, 위치와 local content 대조를 후속으로 미루는 T의 설계는 고쳐야 합니다.

| 순위 | 후보 | 이번 결과를 반영한 판단 |
|---|---|---|
| 1 | **Electricity Transformer Temperature datasets**, ETTh2/ETTm2 bounded-attention forecasting | 접근 가능한 정보의 범위를 분리하기 좋아 유지. 주기·calendar 정보만으로 설명되는 이득을 통제해야 함 |
| 2 | MIT-BIH causal beat stream | 유지. 현재 beat와 **R-peak-to-R-peak interval**, 즉 RR 요약을 넘는 과거 내용의 이득이 필요 |
| 3 | **University of East Anglia** archive의 EigenWorms / **SelfRegulationSCP1** | CinC를 주 후보에서 빼면서 올라감. 긴 길이 자체가 history 필요성을 보장하지 않음 |
| 4 | **Mars Science Laboratory / Soil Moisture Active Passive**, MSL/SMAP contextual anomaly detection | 현재 근거로 상향할 이유 없음 |
| 별도 보조 | **Computing in Cardiology 2017**, CinC 2017 | 기존 “보조 근거만” 결정을 유지. main-task 대체 후보로 자동 승격하지 않음 |

ETT는 주기성과 local continuity가 있는 자료이므로 content와 clock의 구분이 중요합니다. [공식 ETT 설명](https://github.com/zhouhaoyi/ETDataset) MIT-BIH stream을 택한다면 동일 환자의 record 201/202를 같은 partition에 묶어야 합니다. [PhysioNet 설명](https://physionet.org/content/mitdb/1.0.0/) EigenWorms도 17,984 observations라는 길이만으로 recurrent memory 필요성이 입증되지는 않습니다. [공식 dataset 설명](https://www.timeseriesclassification.com/description.php?Dataset=EigenWorms)

새 task가 만족해야 할 기준은 **“현재 token만으로 못 푼다”보다 강해야 합니다.**

> “Earlier content must provide incremental predictive value beyond the entire permitted local context and the positional or calendar information available to the controls.”

자연 dataset에서 “현재 입력과 위치만으로는 원리적으로 풀 수 없다”를 유한한 baseline 실험으로 증명할 수는 없습니다. 대신 **허용된 최근 구간 전체와 위치 정보를 가진 강한 대조를 넘어서는 추가 predictive value**를 사전 확인해야 합니다.

첫 관문은 다음처럼 권합니다. **제안이며 모두 not run입니다.**

- dataset 하나: **ETTh2**, horizon 96.
- 총 입력 336 = prefix 240 + 최근 96.
- attention과 head는 최근 96만 읽음.
- Neocortex는 prefix와 최근 구간을 순차 처리.
- patch 8 / stride 4, relative position bias **켬**.
- 입력 normalization은 최근 구간 통계만 사용. 학습 중에도 prefix가 BN 통계나 head로 우회하지 않도록 token-local normalization 등으로 통제.
- split, checkpoint 선택, 학습 budget, seed를 실행 전에 고정.

ETTh2 선택은 작은 첫 관문의 실행 부담을 줄이기 위한 제안이며, 결과가 나쁘다고 ETTm2로 자동 교체하는 규칙은 두지 않습니다.

| 단계 | 조건 | run 수 |
|---|---|---:|
| A: 추가 과거의 기회 확인 | 같은 비교 backbone의 최근-only / prefix 접근 허용, seed 42·7·2026 | **6** |
| B: 기전 관문 | 아래 8조건 × 같은 3 seed | **24** |
| 첫 관문 최대 | dataset 1개 × horizon 1개 × bias 1개 | **30** |

B의 8조건은 처음부터 다음으로 고정합니다.

| 조건 | 식별하려는 것 |
|---|---|
| F: 정상 prefix, direct query | 제안 model |
| F의 prefix-boundary reset | 최근 구간 내 dynamics를 유지하며 이전 history만 제거 |
| L: 정상 prefix, late fusion | coupling 선택 |
| L의 prefix-boundary reset | late 경로의 history 효과와 coupling interaction |
| M: token마다 reset | 기존 memoryless 조작과 연결 |
| P: M + learned absolute-position table | qa16이 드러낸 위치 대안 |
| F + 같은 길이의 content-free prefix | 위치·step 수·충전 효과 |
| F + prefix-order shuffle 재학습 | ordered history 대 aggregation |

**boundary reset을 M으로 대신하면 안 됩니다.** 이번에 드러난 spike 소멸 문제를 피하면서 추가 prefix의 역할을 보는 핵심 대조입니다. shuffle과 content-free 조건은 학습부터 적용해야 하며, test-time perturbation만으로 대체하지 않습니다.

첫 관문의 운영 규칙 제안은 다음과 같습니다.

1. **A 통과:** prefix-access baseline이 최근-only보다 평균 상대 **Mean Squared Error, MSE**를 1% 이상 줄이고 3/3 seed에서 개선. 실용 기준으로 평균 MSE와 **Mean Absolute Error, MAE** 각각 0.001 이상 개선도 별도 보고합니다.
2. **history utility 통과:** F가 boundary-reset, P, content-free prefix를 **각각** 같은 문턱으로 넘어야 합니다. M 비교는 보고하되 단독 통과 근거로 쓰지 않습니다.
3. **direct superiority:** F−L을 별도로 판정합니다. history utility와 합쳐 하나의 성공으로 만들지 않습니다.
4. **order-sensitive utility:** shuffle 재학습 대조까지 넘어야 합니다. 아니면 `history aggregation` 범위에 머뭅니다.
5. **실용성:** 최근-only baseline 대비 정확도 채택 기준과 syops 상한 1.5배를 별도로 적용합니다. 실제 latency·memory와 누락 연산도 보고합니다.

이는 **3-seed screening rule**이며 qa16의 5-seed `shown`과 같은 판정이 아닙니다. 통과한 경우에만 미리 정한 seed 123/1024를 추가해 같은 10조건을 5 seed로 완성하면 **추가 20 run, 총 50 run**입니다. 경계 결과를 보고 임의로 seed를 보태지 않습니다.

**A 또는 history-utility 관문이 실패하면 dataset·길이·bias 탐색으로 구조를 구제하지 않고 (라)를 우선**합니다. history utility만 통과하고 direct 우위가 없으면, 그 결과에 맞춰 direct superiority를 빼는 (라)로 갑니다. 이것이 등록된 “좁은 관문 한 번”과 맞습니다.

T 끝부분의 **P32/S32 효율 실험을 task 교체 앞에 삽입한 순서**는 이번 사용자 순서에 맞춰 권고에서 제외합니다.

**6. 예상 채점: 행별 판단은 대체로 동의, 합계와 ‘그대로’ 표현은 P2 수정**

등록은 평균·seed 방향·판정을 따로 채점하고, **coupling과 position label은 문장 전체로 채점**한다고 명시합니다. [등록 채점 규칙](/home/yschoi/codex_audit_qa16_20261215/V/files/entry_prereg.md:151)

- 평균 **18/24**: 동의.
- seed 방향 **13/16**: 동의.
- 개별 비교 판정 **14/18**: 동의.
- label **1/2**: coupling은 맞고, position은 bias-off의 `adoption bar passed only` 예상이 틀렸으므로 전체가 틀림.
- 합산하려면 **15/20**입니다.

초안의 **16/21**은 position label을 두 bias로 분해해 한 건의 성공을 추가한 집계입니다. 세부 분석으로 남길 수는 있지만, **등록 그대로의 주 합계**로 쓰면 안 됩니다. label이 개별 비교와 중복되는 파생 결과라는 점에서도 별도 집계가 더 좋습니다.

`no clear difference`만 적은 칸을 three-way verdict로 채점한 해석은 **합리적이며, 결과를 유리하게 바꾼 것으로 단정할 근거는 없습니다.** 등록 표가 그렇게 적혀 있고, adoption reading을 예상하지 않은 칸에 나중에 그 의무를 부과할 수는 없습니다. 실제로 P2-off와 L−D-off의 실패도 그대로 반영했습니다.

다만 등록의 “읽기 정확 일치”와 예상 표의 혼합 수준 사이에 모호함이 있었으므로, 다음처럼 고치십시오.

> “Mean and seed-direction predictions scored 18/24 and 13/16. Individual comparison verdicts scored 14/18, and the two complete labels scored 1/2. Predictions specifying only ‘no clear difference’ were scored at the three-way verdict level; this was a post-result clarification consistent with the wording of those predictions.”

추가로 **[P3]** `recompute_qa16.py`는 `shown`에 `bar == pass`까지 요구하지만 판정기는 `better`이면 `shown`입니다. 이번에는 모든 해당 energy 조건이 통과하므로 결과에 영향이 없습니다. 이 script를 일반 검증기로 재사용할 때에는 두 정의를 맞춰야 합니다.

**7. 한계와 PAPER_DRAFT: 기존 한계에 다음을 명시적으로 추가**

기존 7절은 주요 한계를 상당 부분 담고 있습니다. 다음은 “등록 8절 모두”에 맡기기보다 결과 기록에 직접 남길 가치가 있습니다.

| 우선순위 | 추가·보강할 한계 |
|---|---|
| P1 | P는 **model 전체의 history/content 접근을 제거한 대조가 아님**. attention의 전체 token 접근은 남음 |
| P1 | `not shown`은 equivalence·non-inferiority·효과의 상한이 아님 |
| P2 | F−P에는 state carrying, 활성 계산, 위치 table, optimization 차이가 함께 있음. parameter 증가 0.39%가 표현력 차이를 무시해도 된다는 근거는 아님 |
| P2 | F+position 조건이 없어 state와 learned position의 보완성도 판단하지 못함 |
| P2 | F와 L은 따로 학습함. 동일한 readout 구조를 쓰지만 **동일한 학습된 state 값**을 다른 위치에 꽂은 실험이 아님 |
| P2 | late fusion은 projection neuron과 spike-suppressing residual을 통과하는 한 형태. 일반적인 analog residual fusion으로 확대 불가 |
| P2 | 5 seed는 고정 test set에 대한 학습 난수 변동이며, 환자·record·새 split의 불확실성이 아님. 운영 문턱은 통계적 유의성 검정이 아님 |
| P2 | syops에는 attention 행렬 연산, population dynamics의 과거 재합산, 새 덧셈 등이 빠짐. P의 0.97배를 실측 energy 우위로 표현하면 안 됨 |

test 기반 설정 선택, `VAL=0`, 마지막 epoch 보고, 다중 비교, gate 범위는 이미 적은 내용을 유지하십시오. 평가에 test를 반복 사용한 문제와 **test label로 gradient를 학습했다는 주장**은 구분해야 합니다.

[C1 현재 문장](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md:117)은 다음처럼 좁히는 것이 맞습니다.

> “Aligning neuronal updates with tokens produces within-window membrane states containing decodable past-token information. This representational property does not by itself establish predictive utility: on the preregistered 11-token MIT-BIH protocol, the state-carrying model did not establish an accuracy advantage over either its memoryless control or the memoryless learned-position control under either relative-position-bias setting.”

C1에서 쓰면 안 되는 문장:

> “Intrinsic neuronal dynamics replace positional encoding and provide superior sequence memory at linear cost.”

`linear cost`는 이번 정확도 결과와 별개로 현재 구현이 뒷받침하지 않습니다.

[C5 현재 문장](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md:232)에는 다음 결과를 추가하십시오.

> “The pre-reset soma membrane supplies the attention query through BatchNorm alone, without a separate query projection or query neuron. In the preregistered direct-versus-late comparison, mean macro-F1 differences were +0.044 and −0.107 percentage points without and with relative position bias; neither met the criterion for a clear difference. The bias-free gain over Neocortex removal therefore does not establish superiority of the direct coupling location.”

C5에서 쓰면 안 되는 문장:

> “The Neocortex-removal result demonstrates that direct pre-reset querying is the superior way to use memory.”

E16/E17은 이제 **미실행 항목이 아니라 완료된 비교**로 옮기고, superiority 부분을 `not shown`으로 기록해야 합니다. 표현·경로의 존재 근거까지 함께 철회할 필요는 없습니다.

**고친 뒤 사용**