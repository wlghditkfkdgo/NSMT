# 판정 — 수정 후 사용

**등록 판정은 유효하다. A와 B 모두 판정을 뒤집어야 할 계산 오류는 발견하지 못했다.** 예상 채점도 초안과 일치한다. 다만 weight 기술의 집계 단위, RMS matching의 의미, boundary reset의 해석은 결과 기록 전에 수정해야 한다.

독립 계산 결과는 다음과 같다.

| 감사 항목 | 결과 |
|---|---|
| 등록 tag와 code 사본 | 7/7 byte 단위 일치 |
| 등록 원문과 tag의 `MODI_PROJECT_LOG.md` | 일치 |
| A / B row | 9/9, 22/22 |
| 조건별 평가 기록 | 587개 확인 |
| gate | 550개 모두 통과 |
| 독립 계산과 decision JSON | 1,569개 값, 불일치 0개 |
| 최대 수치 차이 | 8.88 × 10⁻¹⁶ |
| coordinator 재계산 재실행 | 956개 비교, 불일치 0개, 저장 출력과 일치 |
| 판정 보류 | 0개 |

감사 범위의 한계가 있다. 현재 감사 환경에서는 원본 checkpoint 경로 31개 중 15개만 접근할 수 있었다. 이 15개는 weight와 config를 직접 재해시했고 45개 neuron의 `desc`도 실제 weight에서 재현했다. 나머지 16개는 등록 manifest, RESULT, 이전 실험의 해시 기록까지 대조했다. GPU forward 자체를 다시 실행한 것은 아니다.

파일은 수정하지 않았다. `NSMT/docs/ASSESMENT.md`에 append하지 않았으며 smoke v1도 열지 않았다.

아래에서 `등록`은 `prereg_entry_qa26.md`, `판정기`는 `code/e18br_eval.py`, `decision`은 `results/flif-v1-qa26/flif-v1-qa26-decision.json`을 가리킨다.

---

# P1 — 결과 기록 전에 반드시 수정

## P1-1. §5의 weight 범위는 개별 neuron 범위가 아니다. 최대 변화 0.04도 개별 checkpoint에서는 틀렸다

초안의 수치는 **그룹 안에서 checkpoint를 먼저 평균한 뒤 neuron별 평균의 범위를 취한 값**과 일치한다. 개별 checkpoint × neuron 전체의 범위와는 다르다.

`decision`의 `report.win_share`가 이미 checkpoint 평균이다. 판정기 1365–1372행에서 이 평균을 계산한다.

원 row의 `desc`, `desc_init`에서 직접 계산한 범위는 다음과 같다.

| 집합 | τ4 | τ8 | τ16 | τ32 |
|---|---:|---:|---:|---:|
| MIT-BIH 초기 | .3785 | .3042 | .2009 | .1165 |
| MIT-BIH 학습, 30개 neuron | .3294–.3841 | .3038–.3292 | .1980–.2196 | .1140–.1274 |
| ETT 초기 | .3046 | .2926 | .2402 | .1626 |
| ETT 학습, 36개 neuron | .2955–.3573 | .2855–.3084 | .2107–.2458 | .1342–.1676 |

최대 절대 변화는 다음 두 곳에서 나온다.

- MIT-BIH bias 끔, seed 7, 마지막 neuron, τ4에서 **0.049072**. `B_shard1of2.jsonl:1`.
- ETTm1 H720, seed 2026, embedding neuron, τ4에서 **0.052652**. `B_shard1of2.jsonl:11`.

kernel 기술도 같은 집계 문제가 있다.

| 항목 | MIT-BIH | ETT |
|---|---:|---:|
| 초기 residual median | 3.2903% | 8.3339% |
| 학습 후 개별 neuron의 residual median 범위 | 2.974–3.288% | 7.465–8.362% |
| 학습 후 residual p90 범위 | 3.285–3.339% | 8.145–8.691% |
| 학습 후 fitted τ median 범위 | 6.581–7.125 | 6.847–7.713 |

MIT 마지막 neuron의 `w_mean` 범위 0.509–0.758은 맞다. 음수 weight 비율의 정확한 최대값은 8.3333%다. 따라서 `≤ 8.3%`보다는 `최대 약 8.3%` 또는 `≤ 8.34%`가 정확하다.

또한 `win_share`는 signed gain 비중이 아니라 **unit에 대해 평균한 absolute window gain을 정규화한 값**이다. 판정기 788–813행.

**권고 문장**

> 모든 checkpoint의 모든 Neocortex population neuron에서 τ4의 absolute window gain share가 가장 컸다. 이 순서는 동일한 초기 soma weight에서도 나타났다. 학습 후 share의 초기값 대비 최대 절대 변화는 MIT-BIH 0.0491, ETT 0.0527이었다. 그룹별 평균에서는 각각 0.0376, 0.0226 이하였다.

“학습이 branch 비중을 크게 바꾸지 않았다”는 제한된 기술적 요약으로는 가능하다. 다만 `크게`의 사전 기준이 없으므로 위 수치를 직접 쓰는 편이 낫다. unit별 선택성이나 학습에 따른 시간척도 활용 자체가 없었다고 확장할 근거는 없다.

## P1-2. B3을 test에서 동일한 RMS를 제거한 실험으로 기술하면 안 된다

등록한 matching 자체는 정확히 구현됐다. 다만 **일치하도록 설계한 양과 실제 확인한 양을 구분해야 한다.**

66개 neuron 모두에서 full과 carry 각각 τ32가 최소 RMS였다. 22개 checkpoint에서 `mfull32`와 `full32`의 저장 조건 데이터 전체가 동일하며 `mcarry32`와 `carry32`도 동일하다.

| 집합 | τ4 full 제거 비율 | 학습 표본 τ4/τ32 RMS |
|---|---:|---:|
| MIT-BIH 끔 | .2102–.3023 | 3.308–4.758 |
| MIT-BIH 켬 | .2162–.2945 | 3.395–4.626 |
| ETT | .1541–.3194 | 3.131–6.488 |

따라서 B3은 τ32를 완전히 제거하고 τ4는 일부만 감쇠시키는 비교다. 이 비대칭은 등록에서 정한 matching 방식의 결과다.

### 실제 제거량 확인

아래 수치는 checkpoint × neuron에 같은 가중치를 부여한 평균이다. 단위는 soma 입력 RMS 대비 백분율이다.

| 집합 | Train 목표 | Test `mfull4` | Test `mfull32` | 개별 neuron 최대 절대 차이 |
|---|---:|---:|---:|---:|
| MIT-BIH 끔 | 10.523% | 10.495% | 10.549% | 0.141%p |
| MIT-BIH 켬 | 10.580% | 10.552% | 10.624% | 0.254%p |
| ETT | 10.390% | 10.399% | 10.376% | 0.999%p |

개별 checkpoint × neuron에서 `removed_over_a(mfull4) / removed_over_a(mfull32) − 1`의 범위도 기록하는 것이 좋다.

| 집합 | 상대 차이 범위 | mfull4 쪽 비율이 작은 개수 |
|---|---:|---:|
| MIT-BIH 끔 | −1.335% … +0.161% | 13/15 |
| MIT-BIH 켬 | −2.078% … −0.150% | 15/15 |
| ETT | −7.767% … +6.467% | 13/36 |

가장 큰 차이는 ETTh1 H96 seed 2026의 마지막 neuron이다. 학습 목표 12.277%, 실제 `mfull4` 11.861%, `mfull32` 12.860%다. `B_shard0of2.jsonl:7`.

**여기서 더 중요한 구현상 단서가 있다.**

`state_iv.py:196–203`에서 `a_ss`는 해당 조건의 `nxt`로부터 계산한다. 앞 neuron의 억제로 입력이 달라진 뒤 neuron에서는 개입 없는 원래 model의 soma 입력과 달라질 수 있다. 판정기 986–990행은 이 조건별 분모로 `removed_over_a`를 만든다.

따라서 저장된 값으로 확인 가능한 것은 조건별 정규화 제거 비율이다. 뒤 neuron에서 두 조건의 절대 제거 RMS가 얼마나 달랐는지는 현재 row만으로 복원할 수 없다. 등록 108행의 “원래 soma 입력 RMS”는 이 점에서 구현보다 강하게 읽힐 여지가 있다.

근거는 등록 95–98, 108, 295행, 판정기 817–835, 854–861, 986–991행이다.

**결론**

- 학습 표본의 개입 없는 forward에서 neuron별 제거 RMS를 맞춘 비교로는 타당하다.
- MIT-BIH의 실제 정규화 제거 비율도 상당히 근접했다.
- ETT에서는 개별 neuron의 차이가 더 크다.
- 시간별 신호 형태, unit별 분포, firing, 뒤 층 입력, 비선형 효과까지 통제한 비교는 아니다.

특히 MIT-BIH 켬에서 15/15 neuron의 비율 차이가 같은 방향이다. 이것이 B3의 reversal을 설명한다고 단정할 수 없지만, 완벽한 matching이라는 표현을 피해야 하는 직접적인 이유다.

## P1-3. §4의 paper 문장은 B1의 부호와 단위를 섞었고, 등록한 비교보다 강하다

초안의 다음 부분을 수정해야 한다.

> Under full readout suppression the fast branch (tau 4) mattered most (MIT-BIH −12.2 / −6.5 %p, ETT +2.7 % larger relative loss than tau 32).

등록 D는 일관되게 `slow − fast`다. 세 집합의 D는 모두 음수다. 반대로 fast 제거의 초과 손해를 기술하려면 모두 양수로 써야 한다.

| 비교 | MIT-BIH 끔 | MIT-BIH 켬 | ETT |
|---|---:|---:|---:|
| Δ full4 | +13.682%p | +7.290%p | +3.183% |
| Δ full32 | +1.437%p | +0.754%p | +0.464% |
| B1, slow − fast | −12.245%p | −6.536%p | −2.719%p |
| fast 제거의 초과 손해 | +12.245%p | +6.536%p | +2.719%p |

ETT의 마지막 값은 공통 base 대비 MSE 증가율의 **percentage-point difference**다. 두 조건의 MSE 직접 비율이나 `2.7% larger`라는 상대적 배수 표현과 구별해야 한다.

또한 `mattered most`는 등록 B1의 τ4 대 τ32 비교를 넘어선다. 그룹 평균에서는 full4의 손해가 네 branch 중 가장 크지만 개별 checkpoint에서는 예외가 있다.

- MIT-BIH 켬 seed 2026에서 full4 6.363%p, full8 7.033%p.
- ETTh1 H96 seed 2026에서 full4 1.219%, full8 1.883%.

등록 151–157행에서 명시한 `larger relative loss`를 유지하는 것이 안전하다.

## P1-4. §1의 firing·query 보고 의무를 A와 B 모두에 적용해야 한다

초안의 A firing 숫자는 제시한 조건 그대로 맞다. 다만 donor와 shuffle은 draw 0만 인용했고, B에는 firing과 query 크기 변화가 빠져 있다.

등록 33–35행은 모든 결과를 firing·query 크기 변화와 함께 보고하도록 한다.

A의 비교 단위에 맞춘 3-draw 평균은 다음과 같다.

| F 조건 | 최근 firing neuron 1 / 2 | `qnrel` |
|---|---:|---:|
| orig | 6.028 / 14.432% | — |
| Rd | 0.965 / 2.709% | .349 |
| Rs | 5.827 / 14.095% | .046 |
| Rds | 0.802 / 2.169% | .357 |
| blank | 0.829 / 4.648% | .348 |
| donor | 5.664 / 14.072% | .741 |
| shuffle | 7.324 / 16.543% | .327 |
| Rd_naive | 6.593 / 15.394% | .062 |

`qnrel`은 query norm의 절대 상대 변화이고 방향을 나타내지 않는다. firing은 whole test, `qnrel`은 고정 subset이다. `qint_eval.py:416–423`, 판정기 600–608, 778–779행.

B의 경우 최소한 다음 요약을 본문에 남기고 조건별 전체 수치를 별도 표에 두기를 권한다.

| 집합 | 마지막 neuron firing, base → full4 / full32 / carryall | `qnrel`, full4 / full32 / carryall |
|---|---|---|
| MIT-BIH 끔 | 18.37 → 12.92 / 17.27 / 3.47% | .232 / .089 / .309 |
| MIT-BIH 켬 | 11.79 → 7.27 / 10.71 / 1.45% | .233 / .090 / .304 |
| ETT | 9.31 → 4.01 / 7.65 / 0.137% | .340 / .139 / .481 |

ETT carryall에서는 첫째·둘째 neuron의 firing도 각각 약 0.005%, 0.011%까지 내려간다. 이 변화는 carryall 손해를 memory의 독립적인 가치로 귀속하기 어려운 중요한 단서다.

---

# P2 — 판정은 유지하고 해석과 검증 범위를 정정

## P2-1. Rds의 등록 해석은 허용된다. 다만 Rd와 같은 개입으로 묶지 않는 편이 정확하다

등록 136, 145행이 이미 `may interfere`와 `in this F the boundary state may have increased the error`를 허용한다. 이번 결과는 그 갈래에 정확히 해당한다.

따라서 **해당 F·해당 test set에서 boundary state가 오차를 키웠을 가능성**을 기술하는 것은 정당하다. firing 감소가 컸다는 이유로 등록 판정을 취소할 필요는 없다.

다만 다음 세 구분을 유지해야 한다.

1. **Rds**는 branch와 soma를 모두 reset한다. G2에서 prefix를 읽지 않은 원래 forward와 query·forecast가 각각 bitwise 일치했다. 검증 범위는 256-window subset이다.
2. **Rd**는 soma를 이어 간다. stack 전체에서 prefix를 제거한 계산과 같지 않다.
3. **blank**는 59개 zero token을 처리한다. fresh 시작과 같지 않다.

등록 8–11, 60–63, 288행과 판정기 722–750행에 해당한다.

또한 “better는 firing이 약 6배 떨어진 상태에서 나왔다”는 표현은 범위가 넓다.

- Rd의 두 neuron은 각각 6.25배, 5.33배 감소했다.
- Rds는 7.52배, 6.65배 감소했다.
- blank는 7.28배, 3.11배 감소했다.
- **shuffle은 firing이 오히려 증가했는데도 better다.**

따라서 firing 감소를 공통 개선 원인으로 읽으면 안 된다. 경계 상태, 발화 수준, query scale, downstream activation이 함께 달라지는 개입이다.

donor에 대해서도 “MSE 차이를 만들지 않았다”를 **“등록 기준에서 명확한 MSE 차이를 보이지 않았다”**로 고쳐야 한다. donor의 정규화 기준과 미래 window 가능성도 명시해야 한다. 등록 64–68, 290–294행.

## P2-2. FC의 Q 범위가 잘못됐고 Rs의 P negligible이 빠졌다

FC의 세 reset을 모두 포함한 값은 다음과 같다.

| FC 조건 | Q의 seed 범위 | P의 seed 범위 | MSE R |
|---|---:|---:|---:|
| Rd | .2702–.3464 | .0142–.0216 부근 | +.0603% |
| Rs | **.0461–.0590** | **.00215–.00407** | +.0242% |
| Rds | .3146–.4016 | .015–.023 부근 | +.0665% |

세 조건 모두 Q·S·Z reached다. Rs만 P negligible이다.

`decision:577–710`, 특히 `622–664`행에 명시되어 있다.

이 결과는 zero prefix에서도 boundary state가 형성될 수 있고, query 변화가 forecast 단계에서 약해질 수 있음을 보여 주는 유용한 보고 사례다.

L의 해석과 숫자는 맞다. L의 query가 `q_bn(u0)`에서만 나오고 state는 attention 뒤에 합쳐지는 구조도 등록 tag의 `model.py:1658–1662`, `layers.py:258–266,355–360`에서 확인했다.

L의 Rds −1.119%는 seed 7이 +0.921%라서 ncd다. blank도 반올림 전에는 −0.998357%이며 seed 7은 +1.316%다.

## P2-3. MIT-BIH B3 reversal은 등록상 shown이지만 강건성을 강조할 수 없다

MIT-BIH bias 끔의 정확한 값은 다음과 같다.

| seed | Δ mfull32 | Δ mfull4 | B3 |
|---|---:|---:|---:|
| 42 | .5224 | .6267 | −.1043 |
| 7 | 2.3122 | .8641 | +1.4480 |
| 2026 | 1.4712 | 1.3306 | +.1406 |
| 123 | 1.2541 | 1.0266 | +.2275 |
| 1024 | 1.6240 | .6398 | +.9841 |
| 평균 | 1.4368 | .8976 | **+.5392** |

근거는 `decision:822–874`.

- 문턱 초과 폭은 **0.03918%p**다.
- 방향은 정확히 최소 조건인 4/5다.
- median은 +0.2275%p다.
- 사후 leave-one-seed-out 평균은 seed 7 제외 시 +0.3120%p, seed 1024 제외 시 +0.4279%p다.

bias 켬도 +0.6871%p, 5/5라는 등록 판정은 맞지만 seed 7을 제외한 사후 평균은 +0.4853%p다.

이 사후 계산은 민감도 설명용이다. 4-seed 집합에 새 판정을 적용하거나 등록 판정을 변경할 근거로 쓰지 않는다.

추가로 bias 켬 seed 123에서는 mfull32 −0.0440%p, mfull4 −0.0968%p로 **둘 다 개선**됐는데 D가 +0.0528%p다. 이 사례 때문에 positive D를 곧바로 slow branch 의존으로 번역하면 안 된다.

`direction reversed after RMS matching`은 그대로 유지하되, 작은 margin과 seed별 값을 함께 제시하라.

## P2-4. §3의 탐색 비교는 계산이 맞다. 비교의 이름과 validation 단서를 수정해야 한다

qa17의 저장 r는 percent 단위이므로 계산은 seed별로 다음 식을 적용한다.

\[
r_{\mathrm{F_c}/X}
=100\left[
\left(1+\frac{r_c}{100}\right)
\left(1+\frac{r_{\mathrm{F}-X}}{100}\right)-1
\right].
\]

| 탐색 비교 | seed 42 | seed 7 | seed 2026 | 평균 |
|---|---:|---:|---:|---:|
| F + Rds 대 FR | −2.9800 | −3.0975 | −2.1334 | **−2.7369%** |
| F + blank 대 FC | −3.2963 | −5.2318 | −2.9559 | **−3.8280%** |
| F + Rd 대 FR | −3.3322 | −3.7332 | −2.7312 | **−3.2656%** |

`stored/flif-v1-qa17-decision.json:357–413,1273–1335,1465–1495`.

qa17의 6자리 저장 수치와 qa26 재평가 수치를 연결하면서 생기는 반올림 차이도 확인했다. 직접 MSE로 대조해도 위 보고 정밀도에서는 결론이 유지된다.

**기록에 남겨도 된다.** 다음 조건을 붙여야 한다.

- 결과를 본 뒤 추가한 exploratory comparison임을 명시한다.
- FR은 prefix를 건너뛰어 학습한 대조이고, FC는 zero prefix 59개를 처리하며 학습한 대조다. 둘을 모두 “prefix 없이 학습”이라고 쓰지 않는다.
- Rds–FR, blank–FC를 각각 대응시킨 비교로 적는다.
- 3개 training seed와 하나의 ETTh2 H96 test set이다. 검정 및 다중 비교 보정이 없다.
- F, FR, FC는 각자의 원래 조건에서 validation으로 선택됐다.
- F + Rds에 대한 validation 결과와 그 조건을 기준으로 한 checkpoint 선택은 없다.

마지막 항목은 특히 중요하다. 지금 관측은 **prefix를 사용해 선택한 checkpoint를 test에서 바꿨을 때**의 성능이다. validation에서도 같은 방향인지, Rds를 미리 선택할 근거가 있었는지, checkpoint 선택에 얼마나 민감한지 알 수 없다. 따라서 reset을 채택 가능한 forecasting 방법으로 제안하거나 일반화 성능 이득으로 표현하면 test 결과를 이용한 사후 선택 문제가 생긴다.

train–test distribution shift는 가능한 설명 중 하나로만 남길 수 있다. 이번 실험은 그 설명을 직접 측정하지 않았다.

## P2-5. fail-closed 구현은 핵심 경로를 검사하지만 §3의 모든 문구를 완전히 보장하지는 않는다

등록 171–180행과 실제 CLI 경로를 대조했다.

| 검사 | 확인 결과 | 근거 |
|---|---|---|
| 등록 tag와 eval SHA | 검사함 | 판정기 101–123, 1116–1117, 1493–1499 |
| 미commit code | 지정 두 디렉터리의 `.py`, `.sh`, manifest 검사 | 105–123 |
| 원본 checkpoint 재해시 | 평가 및 summarize에서 검사 | 195–229, 677, 892, 1175–1179, 1394–1395 |
| stored RESULT | 경로·조건·sha·행 수 및 해시 검사 | 135–206, 등록 tag `qint_eval.py:159–181` |
| gate 누락·형식·허용값 | 검사함 | 1013–1047, 1125–1129 |
| smoke·e2e | 거부함 | 1120–1124 |
| row key 누락·중복·대체 | 거부함 | 1377–1395 |
| JSON 중복 key | 거부함 | 1166–1172, 등록 tag `causal_eval.py:571–577` |
| NaN·무한 | row 순회 및 판정값 검사 | 1050–1064, 1076–1079, 1192–1209 |
| FAILED 진단 | CLI summarize에서 거부함 | 1493–1499 |
| shard·decision 덮어쓰기 | `open(...,'x')` | 1398–1400, 1410–1419 |

다만 다음 세 가지는 기록에서 구별해야 한다.

**① manifest 파일 자체의 등록 digest**

`Q.file_sha(MANIFEST)`를 계산해 decision에 기록하지만, Python 안에서 등록 문서의 `b962f4c2…` 상수와 직접 비교하지는 않는다. tag 일치와 clean-code 검사, manifest 내용 및 실제 파일 해시 대조가 이를 뒷받침한다. 이번 파일은 직접 계산한 전체 SHA-256이 등록 264행 및 `decision:2746`과 일치한다.

**② 모든 nested field의 정합성이 검사되는 것은 아니다**

판정기 1082–1163행의 `check_row`를 메모리에서 시험했다. B row의 `ckpt_sha` 변경, `result={}`, MIT 조건의 `P.f1` 누락, 실제 F1과 불일치하는 유한한 `df1_main`은 이 함수에서 통과한다.

반면 smoke, e2e, 잘못된 eval SHA, NaN, 실패 gate는 실제로 거부됐다.

이번 row에서는 auditor가 RESULT와 `ckpt_sha`를 독립 대조하고 모든 MIT 조건의 F1 차이를 다시 계산해 해당 불일치가 없음을 확인했다. 그러므로 이번 판정 무효 사유는 아니다.

**③ console 파일까지 전면 덮어쓰기 방지가 적용되지는 않는다**

`qa26_driver.sh:22–24`의 사전 검사에는 console 파일이 없다. 32–37행은 `>`를 사용한다. shard와 decision 보호는 정확하다. “모든 산출물이 절대로 덮어써지지 않는다”는 기술은 넓다.

또한 `test_e18br_judge.py:124–131`의 합성 시험은 `verify_files=False`다. 56 PASS와 실제 summarize의 파일 재해시 검증을 별도 근거로 적는 것이 정확하다.

## P2-6. donor·shuffle의 단계 평균은 code에 고정됐지만 등록 본문에는 명시가 부족하다

등록 122행은 donor·shuffle의 seed별 **r**을 draw 3개 평균으로 명시한다. 124행의 단계 규칙에는 draw 집계 순서가 따로 적혀 있지 않다.

판정기 1261–1278행은 다음 값을 각각 seed 안에서 draw 평균한다.

- r
- Q
- S
- Snc
- Z
- P

이 구현은 등록 tag에 이미 들어 있다. 등록 후 선택한 집계라는 증거는 없다.

더구나 F에서는 개별 draw × seed × Q/S/Z/P 전체의 최소값이 donor 0.19436, shuffle 0.06156이다. 어느 draw도 1% 문턱에 가깝지 않다. draw별 판정을 먼저 보더라도 F의 reached 결론은 같다.

결과 기록에는 “r의 draw 평균은 등록 본문에 명시됐고, 단계별 draw 평균은 등록 code에 고정됐다”고 적으면 충분하다.

---

# P3 — 보고 정밀도와 재현성 보완

## P3-1. 예상 채점은 초안이 맞다

등록 187–218행의 표와 채점 단위를 그대로 적용했다.

| 채점 항목 | (가) 독립 채점 | (나) 독립 채점 |
|---|---:|---:|
| 판정 | 6/15 | 3/6 |
| label | 1/3 | 0/3 |
| 단계 | 1/1 | — |
| 평균 구간 | 9/17 | 3/6 |
| seed 방향 | 3/7 | 2/2 |
| 보류 | 0 | 0 |

질문한 세 가지 모두 coordinator의 처리가 타당하다.

- **Rd − Rs 포함** — 등록 194행에 평균 `> 0`과 방향 `3/3`이 있다. 판정 15개에는 넣지 않고 평균·방향 채점에는 넣는다. 관측 평균은 −4.8243%p이다.
- **carryall ETT 방향 실패** — 등록 198행은 `전부 양수`다. 11/12는 실패다. ETTm1 H720 seed 2026에서 MSE 0.4592483 → 0.4558096, Δ −0.7488%다. `B_shard1of2.jsonl:11`.
- **donor Q 평균 포함** — 등록 193행의 평균 열에 `≥1%`가 명시되어 있다. 단측 구간으로 채점하는 것이 일관된다. 관측 평균은 1.46918이다.

다만 donor Q의 평균·방향·단계는 논리적으로 겹친다. 개별 채점 결과는 유지하되 이를 합산해 독립 예측 적중률 하나로 만들지 않는 것이 좋다.

(나)는 등록 16–22행의 v1 smoke 노출 뒤 예상이라는 공개를 유지하라.

## P3-2. 판정 문턱과 0 처리는 등록과 일치한다

판정기 1183–1214, 1282–1286, 1334–1363행을 확인했다.

- A는 평균 ±1%, 방향 3/3.
- MIT-BIH는 평균 ±0.5%p, 방향 4/5 이상.
- ETT는 평균 ±1%p, 방향 8/12 이상.
- 평균 경계는 ±5×10⁻⁷ 이내에서 withheld.
- 단계는 seed 하나라도 0.01 ±5×10⁻⁹ 이내라면 withheld.

정확히 0인 값은 어느 부호에도 세지 않으며 분모는 그대로 유지된다. 메모리에서 실제 `verdict` 함수를 시험한 결과도 같다.

| 입력 예 | 결과 |
|---|---|
| MIT 양수 4개, 0 하나, 평균 충분 | pos |
| MIT 양수 3개, 0 둘, 평균 충분 | ncd |
| ETT 음수 8개, 0 넷, 평균 충분 | neg |
| ETT 음수 7개, 0 다섯, 평균 충분 | ncd |

이번 실제 B 비교와 조건별 Δ에는 정확히 0인 값이 없다.

MIT-BIH 켬 B5는 +0.49504995%p, 5/5다. 반올림해 +0.50으로 적으면 문턱을 넘은 것으로 읽힐 수 있으므로 +0.495와 ncd를 함께 유지하라.

## P3-3. A의 단계별 분모와 보고 항목을 더 명시하라

A의 9개 checkpoint 모두에서 P의 유효 행은 19,261/19,495다. 제외된 234행은 MSE 계산에서는 제외되지 않는다.

F에서 Q의 제외 head와 S의 제외 행은 없었다. Z는 seed별로 전체 1,376,256개 중 88,920 / 106,608 / 80,424개가 제외됐다.

등록 77–85, 149, 299–300행과 판정기 463–500, 560–608행에 해당한다.

등록이 지정한 `qint_eval.score_block`은 S의 denominator에 실제로 `> 1e-9`를 사용한다. 등록 본문의 “0인 행 제외”를 수치적으로 구현한 기준이다. Z는 `> 1e-12`다. 이번 F에서 S의 유효 행 손실은 없다.

결과 기록에는 보고 전용인 Snc, 위치별 Q profile, 4분할 MSE, prefix/최근 firing, L의 `lf_rel`도 빠뜨리지 않는 것이 좋다. 예를 들어 F의 Rds는 다음과 같다.

- Snc 평균 0.7342.
- Q profile 첫 위치 0.9319, 마지막 위치 0.6403.
- 4분할 MSE 평균은 orig 0.17742 / 0.28659 / 0.33947 / 0.36846에서 Rds 0.17295 / 0.26933 / 0.31798 / 0.35510으로 감소했다.

이 값들은 보고용이다. 별도의 등록된 horizon별 판정은 없다.

## P3-4. checkpoint 출처에 대한 등록 문서 내부의 불일치를 정리하라

등록 3행은 ETT H720 여섯 개에 이전 qa13 weight 해시가 있다고 명시한다. 그러나 46, 302행은 ETT 12개 전체가 최초 해시인 것처럼 읽힌다.

직접 대조 결과는 다음과 같다.

| 집합 | 이전 기록과 대조 |
|---|---|
| E18 9개 | qa17 weight 9/9 일치 |
| MIT-BIH 10개 | qa19 weight·config·RESULT 10/10 일치 |
| ETT H720 6개 | qa13 weight 6/6 일치 |
| ETT H96 6개 | 이번 등록이 첫 weight 고정이라는 단서 유지 |

등록 tag에 저장된 원래 RESULT 31줄도 모두 manifest와 일치했다.

현재 환경에서 원본 경로가 보이지 않는 E18 9개와 MIT-BIH 7개는 재현성 기록상 주의사항이다. 이번 결과를 무효화하는 증거는 아니다.

---

# 독립 판정표

## A. E18 F

Q, S, Z, P는 각각 seed 평균이고 비율 단위다.

| 조건 | R (%) | MSE 판정 | Q | S | Z | P |
|---|---:|---|---:|---:|---:|---:|
| Rd | −5.334 | better | .764 | .633 | 1.150 | .162 |
| Rs | −.509 | ncd | .077 | .059 | .108 | .022 |
| Rds | −4.815 | better | .803 | .665 | 1.197 | .174 |
| blank | −3.887 | better | .877 | .721 | 1.317 | .182 |
| donor | −.240 | ncd | 1.469 | 1.228 | 2.598 | .220 |
| shuffle | −1.324 | better | .578 | .455 | .909 | .070 |
| Rd_naive | +.436 | 보고만 | .106 | .083 | .158 | .023 |

주 판정 여섯 조건의 네 단계는 모두 reached다.

- Rd, Rds, blank, shuffle의 label은 `the forecast changed and the error fell: the learned prefix state / content may interfere`.
- Rs, donor는 `the forecast changed without a clear error difference (access without a clear MSE effect)`.
- Rds의 FR 비교 문장은 `in this F the boundary state may have increased the error`.
- Rd_naive의 판정과 label은 없다.

`decision:3–310`. L과 FC의 label 및 `primary=False`까지 독립 계산과 일치했다.

## B. Branch 분석

MIT-BIH에서 `df1_main = 100(F1_c − F1_base)`이고, 판정에 쓰는 Δ는 그 음수다. 저장된 실제 F1으로 모든 조건을 재계산해 일치함을 확인했다. ETT는 같은 checkpoint의 base를 공통 분모로 사용한다.

\[
D_{\rm ETT}
=100\frac{\mathrm{MSE}_a-\mathrm{MSE}_b}
{\mathrm{MSE}_{base}}.
\]

판정기 999, 1294–1304, 1345–1357행.

| 비교 | MIT-BIH 끔 | MIT-BIH 켬 | ETT |
|---|---|---|---|
| B1 | −12.245, 5/5 fast | −6.536, 5/5 fast | −2.719, 12/12 fast |
| B2 | −4.936, 5/5 random | −2.072, 5/5 random | −.904, 11/12 음수, ncd |
| B3 | +.539, 4/5 slow | +.687, 5/5 slow | +.080, 7/12 양수, ncd |
| B4 | −6.607, 5/5 fast | −1.602, 5/5 fast | −1.467, 12/12 fast |
| B5 보고 | +.392, ncd | +.495, ncd | +.053, ncd |

세 gain label은 모두 초안과 일치한다.

조건별 의존 판정 66개도 전부 일치했다.

- MIT-BIH 끔은 22/22 relies.
- MIT-BIH 켬은 18/22 relies. 나머지 `mfull4`, `mfull8`, `mcarry4`, `mcarry8`이 ncd.
- ETT는 10/22 relies. `full4`, `full8`, `carry4`, `carry8`, `rand0..4`, `carryall`이다.
- `better when removed`로 판정된 B 조건은 없다.

저장된 MIT-BIH 재학습 F − M은 qa16 decision의 G2 direct에서 +0.28084 / −0.13548%p로 확인했다. 모두 no clear difference다. carryall은 soma carry가 남는 개입이고 재학습 M과 동일한 상태를 만드는 조작도 아니다. 등록 99, 296행과 판정기 844–849, 961–976행.

---

# G. Paper 문장과 contribution 등급

## 사용할 수 있는 문장

### 1. E18 boundary reset

**한국어**  
ETTh2 H96의 고정 weight F에서 boundary의 branch와 soma를 함께 reset하면 세 seed 모두 test MSE가 감소했고, 평균 감소율은 4.82%였다. 최근 token의 firing도 크게 감소하여 오차 감소의 기전은 식별하지 못했다.

**English**  
In the fixed-weight E18 model on ETTh2 H96, resetting both branch and soma states at the boundary reduced test MSE by 4.82% on average across three seeds, alongside a substantial reduction in recent-token firing.

### 2. Prefix 접근과 효용

**한국어**  
다른 window의 prefix로 교체했을 때 뒤 query의 상대 변화가 가장 컸지만, 등록 기준에서 test MSE의 명확한 차이는 나타나지 않았다.

**English**  
Replacing the prefix with one from another window produced the largest relative change in subsequent queries, with no clear test-MSE difference under the preregistered criterion.

### 3. Branch suppression과 RMS matching

**한국어**  
전체 readout 억제에서는 τ4 제거의 상대 손해가 τ32보다 컸다. 학습 표본에서 제거 RMS를 맞춘 뒤에는 MIT-BIH에서 작은 반대 방향 차이가 관측됐고, ETT에서는 명확한 차이가 없었다.

**English**  
Full readout suppression produced a larger relative loss for τ4 than for τ32. After calibrating removal fractions to match RMS on training samples, MIT-BIH showed a small reversal in ordering, while ETT showed no clear difference.

### 4. Weight 기술

**한국어**  
τ4의 absolute window gain share는 동일한 초기 soma weight에서도 가장 컸으며, 학습 후 모든 checkpoint와 neuron에서 그 순서가 유지됐다.

**English**  
The τ4 branch had the largest absolute window-gain share under equal initial soma weights and retained this ordering across all trained checkpoints and neurons.

## 쓰면 안 되는 문장

- “Prefix memory is harmful to forecasting.”
- “Boundary reset improves generalization.”
- “The donor experiment proves that prefix content is irrelevant.”
- “The slow branch carries more information after controlling for signal size.”
- “The model requires heterogeneous time constants.”
- “A single-exponential fit establishes a neuronal memory length of seven tokens.”
- “The model did not learn to select timescales.”
- “Late fusion is more robust to prefix interference.”

마지막 문장은 F와 L의 조건별 차이에 대해 interaction을 시험하지 않았다는 이유도 있다.

## Evidence 등급

등록 tag의 `PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md` v0.3.45, 48–51, 404–410행의 기준으로 판단했다.

| Claim | 현재 등급 | 감사 권고 |
|---|---|---|
| C1 — token-axis spiking memory | 담음·씀 B / 이득 C | 유지. boundary state 접근 근거 추가, E18 효용 한계 강화 |
| C4 — multi-timescale population neuron | C | 유지. 학습된 branch 활용에 대한 기술 추가, heterogeneous τ 필요성 주장 제한 |
| C5 — pre-reset membrane query | C | 유지. query 전달 경로 보강, direct coupling의 정확도 우위는 미확립 |
| C7 — falsification protocol | B | 유지. 접근·오차·재학습을 분리하는 추가 사례로 가치가 큼 |
| T0 — 전체 주장 | C | 유지 |

**등급 변경 근거는 부족하다.** 이번 실험이 가장 직접적으로 보강하는 것은 C7의 분석 절차와 C1의 접근 측정이다. C4와 C5의 성능상 우월성을 검증하는 재학습 대조는 추가되지 않았다. 등록 301행에 따라 energy도 측정하지 않았다.

---

# A–H 요약

| 항목 | 최종 감사 의견 |
|---|---|
| **A. 숫자** | 독립 계산 1,569개 값 전부 일치. coordinator의 956개 비교도 재현. MIT 부호와 ETT 공통 base 정확. 단계의 draw 평균은 등록 code에 고정. |
| **B. 규칙 준수** | 문턱·분모·보류·0 처리 일치. 등록 후 판정 변경 증거 없음. nested field 및 console 보호에는 구현상 한계가 있음. |
| **C. 초안 0–6** | 예상 채점 전부 맞음. FC Rs 범위, firing의 일반화, B1 부호·단위, weight 집계 범위를 정정해야 함. Rds의 제한된 `may have increased the error` 해석은 허용. |
| **D. 탐색 비교** | −2.737%, −3.828%, −3.266% 정확. exploratory로 기록 가능. validation 미측정과 checkpoint 선택 조건 명시 필수. |
| **E. B3** | 등록상 reversal 유효. 실제 정규화 제거 비율의 최대 차이는 MIT 0.141/0.254%p, ETT 0.999%p. 조건별 분모 및 MIT의 작은 판정 여유를 공개해야 함. |
| **F. Weight** | 초기값 및 kernel 계산 확인. 개별 neuron 최대 share 변화는 MIT .0491, ETT .0527. 기존 .04 주장은 그룹 평균으로 한정. |
| **G. Paper** | 접근과 효용의 분리, 고정 weight suppression의 상대 손해, 초기 gain 구조를 기술할 수 있음. C1/C4/C5/C7 등급 유지 권고. |
| **H. 기록 전 조치** | firing·query·실제 RMS 표 보완, draw 집계 명시, P 분모 제외 수와 보고 전용 지표 추가, H720 해시 출처 정정, 미등록 탐색 비교 분리. |

**최종적으로 등록 결과 자체를 폐기하거나 재판정할 필요는 없다. P1의 네 항목을 고친 뒤 결과 기록에 사용하는 것을 권고한다.**