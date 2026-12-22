# 판정 — 수정 후 사용

**결과 숫자, §5 판정, 예상 채점 15/19는 모두 맞다.** coordinator의 읽기 0–2도 핵심 결론을 유지해도 된다.

다만 등록문과 등록 code의 허용오차 차이가 실제 결과 한 곳에서 드러났다. 이 사실을 공개하고, 사후 선택된 checkpoint 규칙과 해석 범위를 보완한 뒤 결과를 기록하는 것이 적절하다. 판정값을 변경할 근거는 발견하지 못했다.

파일은 수정하지 않았다. `NSMT/docs/ASSESMENT.md`에도 append하지 않았다.

---

# P1

## P1-1. 등록문 §4.4의 상대 허용오차만 적용하면 MAE 파생 관계 1건이 기준을 넘는다

이번 감사에서 발견한 가장 중요한 사항이다.

등록문은 `dz_rel`, `dmse_pct`, `dmae_pct`의 파생 관계를 상대 허용오차 `1e−9`로 검사한다고 명시한다. 등록 code의 실제 검사식은 다음과 같다.

\[
|a-b|\le 10^{-12}+10^{-9}\max(|a|,|b|)
\]

두 shard의 24 checkpoint × 2 family × 5 source × 7 prediction condition, 총 1,680개 prediction block을 전수 검사했다.

| 파생 관계 | 최대 상대오차 | 상대 1e−9 초과 |
|---|---:|---:|
| `dz_rel` | 0 | 0 |
| `dmse_pct` | 1.7163e−10 | 0 |
| `dmae_pct` | **2.3482e−9** | **1** |

해당 block은 **F ETTh1 H720 seed 42, A=0.3, k=8, nc_rel**이다.

| 항목 | 값 |
|---|---:|
| base MAE | 0.4563277925433903 |
| `dmae` | 8.264593620577187e−9 |
| 저장 `dmae_pct` | 1.8111089739036856e−6 |
| `100 × dmae / base.mae` | 1.8111089781566048e−6 |
| 절대 차이 | 4.252919182120662e−15 |
| 등록문 상대오차만 적용한 허용량 | 1.811108978156605e−15 |

원인도 확인했다. `causal_eval.pred_metrics`는 `100 × (MAE′ / MAE − 1)`을 계산한다. 저장된 `dmae`와 base에서 이 순서로 계산하면 해당 값이 정확히 재현된다. 전체 1,680개 block의 MSE와 MAE 변화율도 이 식으로 모두 정확히 재현된다.

**판단**

- 등록 tag에 이미 `atol=1e−12`가 있었다. 등록 뒤 판정기를 완화한 흔적은 없다.
- 등록 code 기준으로는 PASS다.
- 등록문을 상대오차만으로 엄격히 읽으면 §4.5-17의 파생 관계 한 건이 미충족이다. §4.5의 STOP 문구 때문에 이를 숨기고 모든 문서상 gate를 통과했다고 기록하면 안 된다.
- 해당 값은 보고용 MAE 변화율이다. Q1–Q3p, Q4, near-threshold, E1–E12에는 영향이 없다.
- 반올림 차이의 원인이 확인됐으므로 결과를 폐기하거나 재실행할 필요까지는 없다고 판단한다. 등록문과 구현의 차이를 명시한 결과로 사용한다.

**결과 기록에 권하는 문장**

> 등록 code의 gate는 모두 통과했다. 등록문 §4.4는 파생 관계의 상대 허용오차를 1e−9로 적었으나, 등록 code는 절대 허용오차 1e−12도 더한다. 1,680개 prediction block 중 nc_rel의 MAE 변화율 한 건에서 상대오차가 2.35e−9였다(절대 차이 4.25e−15). 두 산술식의 반올림 차이이며, 저장 변화율은 원래 계산식으로 정확히 재현됐다. 모든 판정과 예상 채점은 동일하다.

근거 — `prereg_entry_qa25.md:179,194,211`, `code/qint_eval_ett.py:121,162–163,953–963`, `code/causal_eval.py:257–262`, `results/rows-shard1of2.jsonl:2`.

---

# P2

## P2-1. 규칙 (a)의 사후 선택을 결과 본문에 반드시 남겨야 한다

읽기 초안은 예상이 informed follow-up이라는 점은 잘 공개했다. 그러나 **F checkpoint의 규칙 (a)가 qa21 test 결과를 본 뒤 선택됐다는 점**이 빠져 있다.

서로 다른 두 종류의 사전 정보다.

- checkpoint 선택 — qa21 test 결과를 본 뒤 규칙 (a) 선택.
- 예상 작성 — 저장 raw causal 결과와 qa19 결과를 본 뒤 작성.

두 가지 모두 공개해야 한다. qa25 자체의 등록 시점과 checkpoint 선택 시점을 구분하는 데 필요하다.

근거 — `prereg_entry_qa25.md:34–50,107–111,368`.

## P2-2. ETTh1 Q2는 명확한 mixed다

초안의 결론이 맞다. **“거의 통과”, “사실상 shown”, “한 checkpoint의 경계값 때문에 실패”는 모두 피한다.**

실패한 H96 seed 42의 `nc dz_rel`은 0.008267881이다.

- 문턱 0.01보다 17.32% 낮다.
- near-threshold 하한 0.009에도 미달한다.
- robust direction flip 3,174개는 존재 조건을 충족한다.
- 이 checkpoint의 `raw dz_rel` 0.009539311은 near 구간에 있지만, Q2의 등록 대상은 nc다.

따라서 5/6이라는 통과 수와 실패 지표를 그대로 보고한다. ETTh1 H720의 3/3을 dataset 판정으로 승격해서도 안 된다.

다만 mixed를 예측 변화가 없었다는 결론으로 읽는 것도 틀리다.

근거 — `prereg_entry_qa25.md:225–244,297–302`, `results/readings.json:280,413–424,4621–4625`, `recompute_qa25.out:12`.

## P2-3. Q3p는 비교 대상과 크기를 같은 문단에 명시한다

ETTh1의 Q3p는 정확히 **6/6 음수**다. 등록문의 “at least five of six” 문장을 사용해도 맞지만 실제 6/6을 함께 적는 편이 좋다.

내가 원천의 `P.nc.dmse`와 `P.rand0–2.dmse`에서 직접 재계산한 값은 다음과 같다.

| ETTh1, 6 checkpoint 평균 | MSE |
|---|---:|
| Original queries | 0.42116603 |
| Norm-controlled perturbed-history queries | 0.42119620 |
| Matched-angle random rotations | 0.42135949 |
| nc − rand | **−0.00016329** |

여기서 특히 중요하다. ETTh1에서 nc가 rand보다 MSE가 낮으면서도, original 대비 nc의 checkpoint 평균 MSE는 오히려 조금 높다. Q3은 +4/−2로 mixed다.

따라서 Q3p를 accuracy improvement, useful history, harmful perturbation에 대한 resistance 또는 selective access의 이득으로 해석할 수 없다.

함께 명시할 단서도 있다.

- checkpoint마다 고정된 1,024 test windows
- source 5개 동일 가중
- 원래 query로부터 같은 head별 각도로 회전한 고정 random draw 3개
- 학습 구간으로 표준화한 데이터의 MSE 단위
- window overlap이 크므로 SE는 기술적 참고값
- original 대비 방향 판정 Q3은 mixed

근거 — `prereg_entry_qa25.md:133,159–165,191,305–315,359–364`, `results/readings.json:4426–4445`, `log/summary.out:53–72`.

## P2-4. Q5aux는 reversal rate의 작은 차이다

등록 label은 두 dataset에서 모두 맞다.

| 6 checkpoint 평균 | nc reversal rate | rand reversal rate | 차이 |
|---|---:|---:|---:|
| ETTh1 | 3.08191% | 2.98975% | **+0.09216 %p** |
| ETTm1 | 3.75072% | 3.61550% | **+0.13521 %p** |

즉 `D_rev ≈ 0.001`은 약 **0.1 percentage point**의 차이다. 0.001%p로 잘못 변환하면 안 된다.

ETTh1 H720 seed 42에서는 오히려 `D_rev = −0.000784798`이다. 나머지 5개가 양수이고 평균도 양수여서 등록 기준을 충족했다.

해석은 해당 회전 기준과 비교한 key-pair reversal 빈도 차이까지다. 더 관련 있는 key를 선택했다거나, 그 reversal이 Q3p 차이를 만들었다고 주장할 수 없다.

근거 — `prereg_entry_qa25.md:171,236,312–315`, `results/readings.json:1477`, `log/summary.out:60–66,100–106`.

## P2-5. coordinator 재계산의 대조 범위를 조금 좁혀 써야 한다

`recompute_qa25.py`를 읽고 다시 실행했다. 출력은 `recompute_qa25.out`과 byte 단위로 일치했다. 내 계산과도 불일치가 없다.

다만 “모든 per_ckpt 값과 M 변화 field를 독립 재계산했다”는 표현까지 넓히면 부정확하다.

- Q3p의 주 계산은 source별 `pair.mean`을 평균한다. 별도로 prediction 기록에서 계산한 값과 비교한다.
- 그 identity 비교의 절대 허용량은 작은 값에서 `1e−6`이다.
- Q4는 dz 비만 비교한다. MSE 변화 비는 비교하지 않는다.
- M은 일부 대표 변화 field를 검사한다. query, head attribution, pair SE, horizon quarter 등을 모두 검사하는 구조는 아니다.
- group 비교는 label 중심이다.

이번 감사에서는 추가로 Q4 MSE 비, 모든 group의 방향 수와 평균, lag 보고값, A=1.0 보고값, M의 전체 지정 변화 field를 확인했다. 불일치가 없다. F primary Q3p의 prediction 기록 재계산과 저장 family 평균 사이 최대 절대 차이는 `4.71e−17` 미만이다.

근거 — `recompute_qa25.py:55–87,89–104,150–155`, `recompute_qa25.out:33`, `code/qint_eval_ett.py:972–985`.

## P2-6. contribution의 “정확도 효용 · 기억 이익과 무관하다”는 표현을 수정한다

“무관하다”는 관계 자체가 없다는 결론처럼 읽힌다.

권장 표현은 다음과 같다.

> 이 진단은 query 경로를 통한 score 변화와 prediction change를 측정한다. Forecast accuracy improvement, memory benefit 및 selective access의 과제 효용은 이 결과에서 확립되지 않는다.

flat head는 위치마다 다른 고정 weight로 변화를 읽는다. 특히 ETTm1에서는 보고용 `nc_com dz_rel`도 6개 모두 0.01010–0.01768 범위였다. relative 부분만 분리 주입했을 때의 효과와 common 부분의 가능성을 함께 남겨야 한다.

근거 — `prereg_entry_qa25.md:187–190,214–221,315`, `code/qint_eval_ett.py:800–805,823–839`.

---

# P3

## P3-1. near-threshold 구현에는 끝점 주변 1e−12 여유가 있다

등록문은 `[0.009, 0.011]`이고, 재사용 함수는 양쪽에 `1e−12`를 더 허용한다.

이번 결과에서 가장 가까운 표시 경계와의 거리도 약 `2.06e−4`다. 등록문 그대로 계산한 표시와 code 표시가 모두 일치한다. 판정 영향은 없다.

근거 — `prereg_entry_qa25.md:240`, `code/qint_eval.py:885–887`.

## P3-2. §4.5 점검을 설명할 때 실제 검사 범위를 구분한다

세부 구현에서 다음을 유의한다.

- data CSV는 `check_files`에 config가 전달될 때 검사한다. key별 최초 model 적재 전 호출에서는 weight와 config를 검사하고, 적재 직후 data까지 검사한다. 전체 preflight에서도 data를 검사한다.
- token substitution counter는 D가 주어진 batch에서 1회를 센다. 모든 행의 변화 여부는 별도 `tok_mask`에서 검사한다.
- head 입력의 이전 위치 동일성은 모든 개입 조건에서 검사한다. 위치별 기여 합과 예측 변화의 대조는 nc에서 수행한다.
- `torch.equal`은 원소의 정확한 수치 동일성을 검사한다. raw byte 비교까지 했다는 표현은 피한다.
- 행 검사는 광범위하지만 모든 metadata의 JSON scalar type을 개별적으로 강제하는 방식은 아니다.

현재 저장 결과에서 이 세부 사항으로 인한 이상은 발견하지 못했다.

근거 — `code/qint_eval_ett.py:382–395,535–547,562–580,812–839,867–871,988–1016,1324–1330`.

## P3-3. lag 모양은 예상 적중률 밖에서 별도로 기술하는 것이 좋다

F primary의 checkpoint별 reversal rate를 dataset 안에서 단순 평균하면 다음과 같다.

| dataset | lag 1 | 최대 | lag 19 |
|---|---:|---:|---:|
| ETTh1 | 2.6935% | 3.3421% (lag 6) | 2.4782% |
| ETTm1 | 2.7707% | 4.1174% (lag 10) | 3.6333% |

두 dataset 모두 상승한 뒤 하락한다. “lag 1에서 증가한 뒤 평평하다”는 예상과 완전히 같다고 요약하기는 어렵다.

등록대로 채점하지 않는다. lag별 source 구성도 달라지므로 memory decay를 추정하지 않는다.

근거 — `prereg_entry_qa25.md:219,253,279`, `results/readings.json:4843–16324`.

## P3-4. 실행 provenance와 console log의 범위를 명확히 한다

등록 tag와 driver 시작 시각 사이에는 19초가 있다. 시간 순서는 정상이다.

- 등록 commit 및 tag — 02:25:33 KST
- driver 시작 — 02:25:52
- shard 시작 — 02:32:56
- ALL DONE — 03:22:06
- 전체 경과 — 56분 14초

제공된 `log/`에는 shard별 console log 두 개가 없다. 따라서 parity의 56 threads는 확인했지만 본 shard의 모든 key가 56 threads였다고 독립적으로 확인할 수는 없다.

`log/test_ett.out`의 중간 판정표도 시험용 synthetic rows의 출력이다. 실제 판정은 `log/summary.out`과 `results/readings.json`을 사용해야 한다.

근거 — `driver.out:1–8`, `code/qa25_qint_ett_run.sh:52–60`, `code/qint_eval_ett.py:1372`, `log/test_ett.out:17–140`.

---

# A–G 요약

## A. 독립 재계산 결과

### A-1. 판정 및 label

모두 일치한다. 방향 항목은 양수/음수 순서다.

| 항목 | ETTh1 | ETTm1 | 합산, 보고용 |
|---|---|---|---|
| Q1 | shown 6/6 | shown 6/6 | shown 12/12 |
| Q2 | **mixed 5/6** | shown 6/6 | mixed 11/12 |
| Q2r | **mixed 4/6** | shown 6/6 | mixed 10/12 |
| Q3 | mixed +4/−2 | mixed +3/−3 | mixed +7/−5 |
| Q5aux | more +5/−1 | more +6/−0 | more +11/−1 |
| Q3p | lower +0/−6 | mixed +2/−4 | lower +2/−10 |

Q1의 cen, rev, top1 개별 조건은 각각 12/12다.

| checkpoint 평균 | ETTh1 | ETTm1 | 합산 |
|---|---:|---:|---:|
| Q3 `dmse_pct` | +0.00723884% | −0.00932189% | −0.00104152% |
| Q5aux `D_rev` | +0.000921591 | +0.001352148 | +0.001136869 |
| Q3p | −0.000163291 | −0.000012902 | −0.000088096 |

칸별 판정도 일치한다.

| 칸 | Q1 | Q2 | Q2r | Q3 | Q5aux | Q3p |
|---|---|---|---|---|---|---|
| ETTh1 H96 | 3/3 | 2/3 | 2/3 | mixed | more | lower |
| ETTh1 H720 | 3/3 | 3/3 | 2/3 | mixed | mixed | lower |
| ETTm1 H96 | 3/3 | 3/3 | 3/3 | mixed | more | mixed |
| ETTm1 H720 | 3/3 | 3/3 | 3/3 | mixed | more | mixed |

근거 — `results/readings.json:4406–4842`, `log/summary.out:34–156`, 두 JSONL의 각 1–12행.

### A-2. 요청한 다섯 가지 집계 방식

**(i) Q1 cen — 맞다.** 원천 5개, 뒤 위치 55개에 걸쳐 `sum(cen_sum) / sum(cen_n)`이다. 위치별 또는 원천별 비율의 단순 평균을 쓰지 않는다.

**(ii) Q2 — 맞다.** 원천별 `dz_rel`의 동일 가중 평균이다. robust direction flip은 원천 합이다. 원천마다 저장된 `dz / base.spread`도 전부 정확히 일치했다.

**(iii) Q5aux — 맞다.**

\[
D_{\rm rev}
=\frac{\sum rev_{nc}}{\sum pairs_{nc}}
-\frac{\sum_{d=0}^{2}\sum rev_{rand_d}}
       {\sum_{d=0}^{2}\sum pairs_{rand_d}}
\]

`rev_robust`를 쓰지 않는다. rand의 유효 분모 역시 3개 draw를 합산한다.

**(iv) Q3p — 맞다.**

\[
Q3p=\frac15\sum_k
\left[\Delta MSE_{nc,k}-
\frac13\sum_{d=0}^{2}\Delta MSE_{rand_d,k}\right].
\]

원천 5개 동일 가중이다. 저장된 family `pair.mean`을 사용하지 않고도 결과가 재현된다.

**(v) E12 — 맞다.** `later = range(k+1,24)`이므로 k=4에서 `head_lag[0]`은 위치 5다. 위치 20–23은 Python index 15–18이다.

근거 — `code/qint_eval.py:837–867`, `code/qint_eval_ett.py:683–687,768,845–849,1194–1204,1234–1254`.

### A-3. checkpoint별 재계산

`*`는 등록 near-threshold 표시다. 마지막 열은 k=4 head attribution 최대 위치다.

| dataset | H | seed | cen | nc dz_rel | nc_rel dz_rel | robust nc / rel | 최대 위치 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ETTh1 | 96 | 42 | .12352 | **.008268** | **.006300** | 3,174 / 2,271 | 10 |
| ETTh1 | 96 | 7 | .11114 | .011959 | .010069* | 3,968 / 3,169 | 22 |
| ETTh1 | 96 | 2026 | .14550 | .011368 | .010707* | 3,642 / 3,299 | 22 |
| ETTh1 | 720 | 42 | .13729 | .014334 | .012594 | 50,213 / 41,801 | 17 |
| ETTh1 | 720 | 7 | .09502 | .012702 | .010794* | 39,448 / 31,285 | 17 |
| ETTh1 | 720 | 2026 | .11504 | .011708 | **.009728*** | 36,889 / 28,271 | 18 |
| ETTm1 | 96 | 42 | .14597 | .018203 | .016018 | 15,556 / 13,078 | 23 |
| ETTm1 | 96 | 7 | .13942 | .019989 | .017162 | 17,367 / 13,782 | 23 |
| ETTm1 | 96 | 2026 | .14528 | .021303 | .018219 | 17,835 / 14,405 | 23 |
| ETTm1 | 720 | 42 | .16957 | .016877 | .014796 | 83,199 / 68,017 | 11 |
| ETTm1 | 720 | 7 | .17860 | .016890 | .014755 | 74,263 / 61,647 | 20 |
| ETTm1 | 720 | 2026 | .15230 | .024955 | .020858 | 139,750 / 108,516 | 22 |

near 표시는 Q1 0개, Q2 0개, Q2r 4개다. Q2r의 표시 중 3개가 통과, 1개가 미통과다.

ETTh1 H96 seed 42의 nc robust flip은 3,174 / 3,440,640점, 약 0.09225%이고, robust flip이 있는 window-source는 1,435 / 5,120이다.

### A-4. Q4 비

§6에 맞춰 분자와 분모를 함께 적는다. ΔMSE 두 열의 원값에는 \(10^{-5}\)를 곱한다.

| dataset | H | seed | dz_rel nc / raw | 비 | ΔMSE nc / raw (×10⁻⁵) | 비 |
|---|---:|---:|---|---:|---|---:|
| ETTh1 | 96 | 42 | .008268 / .009539 | .8667 | +3.5856 / +3.3673 | 1.0648 |
| ETTh1 | 96 | 7 | .011959 / .014446 | .8279 | −5.0519 / −3.9613 | 1.2753 |
| ETTh1 | 96 | 2026 | .011368 / .013369 | .8503 | +10.5792 / +2.6142 | 4.0469 |
| ETTh1 | 720 | 42 | .014334 / .014941 | .9594 | +9.6147 / +6.9884 | 1.3758 |
| ETTh1 | 720 | 7 | .012702 / .012532 | **1.0136** | +4.3720 / +2.9774 | 1.4684 |
| ETTh1 | 720 | 2026 | .011708 / .012982 | .9019 | −4.9932 / −3.2537 | 1.5346 |
| ETTm1 | 96 | 42 | .018203 / .020909 | .8706 | +3.0063 / +11.3223 | .2655 |
| ETTm1 | 96 | 7 | .019989 / .022610 | .8841 | −11.6871 / −8.5726 | 1.3633 |
| ETTm1 | 96 | 2026 | .021303 / .023882 | .8920 | −14.0701 / −11.0842 | 1.2694 |
| ETTm1 | 720 | 42 | .016877 / .019536 | .8639 | −5.9231 / −3.2427 | 1.8266 |
| ETTm1 | 720 | 7 | .016890 / .019785 | .8537 | +1.7614 / −1.5130 | **−1.1642** |
| ETTm1 | 720 | 2026 | .024955 / .028224 | .8842 | +11.6001 / +13.6699 | .8486 |

분모 0은 없다. ETTh1 H720 seed 7의 dz 비가 1을 넘고, ETTm1 H720 seed 7의 MSE 변화 비는 음수다. 방향 몫으로 해석할 수 없다는 사실을 보여 주는 좋은 사례다.

판정기 Q4 두 종류와 내 계산 사이 최대 절대 차이는 `3.33e−16`이다.

---

## B. 등록 규칙 준수와 실행 검증

### B-1. §4.5의 18개 점검

아래 줄 번호는 별도 표시가 없으면 `code/qint_eval_ett.py` 기준이다.

| # | 점검 | 감사 결과 | 근거 |
|---:|---|---|---|
| 1 | manifest, 경로, hash | 구현 확인. data 검사 시점은 P3-2 참고 | 345–395, 866–869, 890, 1321–1331 |
| 2 | whole-test 및 표본 식별 | 구현과 저장값 확인 | 181–215, 871–886, 1011–1038 |
| 3 | 자기 query forward | 확인 | 733–735 |
| 4 | D=0, token 재구성 | 확인 | 544–547, 736–739 |
| 5 | 자기 Z forward | 확인 | 740–742 |
| 6 | batch별 호출·주입 횟수 | 확인 | 438–475, 528–543 |
| 7 | Z 재구성 | 확인 | 743–755 |
| 8 | 이전 Z 동일성, 뒤 Z 256행 | 확인 | 724, 816–821 |
| 9 | 상대·공통 분해 합 | 확인 | 800–805, 823–828, 854–855 |
| 10 | K/V 및 앞 query 고정 | 확인 | 770–777, 813–815 |
| 11 | 모든 행 token mask | 확인 | 562–580, 765–769 |
| 12 | nc·rand norm 및 각도 | 확인 | 788–799, 851–853 |
| 13 | 이전 head 입력 및 nc 귀속 | 확인 | 672–698, 822–839, 856–857 |
| 14 | finite, JSON | 확인 | 166–178, 548–556, 895, 1370 |
| 15 | model state | 확인 | 870, 887–889 및 `qint_eval.py:220–225` |
| 16 | M의 정확한 0 | 구현과 저장값 확인 | 776–777, 841–844, 972–985 |
| 17 | 행 구조와 파생 관계 | 구현 확인. **P1-1 예외 공개 필요** | 907–1094 |
| 18 | commit, shard, base 재계산 | code 경로 확인 | 230–278, 1097–1171, 1312–1315 |

저장된 24개 gate의 최대값도 확인했다.

| gate | 관측 최대 |
|---|---:|
| 자기 query·D=0·자기 Z·state 차이 | 0 |
| whole-test MSE 편차 | 4.589e−7 |
| whole-test MAE 편차 | 4.763e−7 |
| Z 재구성 | 3.815e−5 |
| 주입 query Z 재구성 | 8.762e−6 |
| 분해 재구성 | 1.470e−5 |
| nc norm 상대오차 | 5.653e−8 |
| rand norm 상대오차 | 5.672e−8 |
| rand 각도 오차 | 2.610e−6° |
| head attribution 오차 | 1.375e−6 |

각 checkpoint의 해당 분모를 사용한 허용량을 모두 충족한다.

M은 두 진폭에서 `other`를 제외한 score/query condition block 6,600개와 prediction block 840개, source별 head attribution 및 pair, family pair를 전부 검사했다. 지정 변화량이 정확히 0이다. `other`에서는 실제 reversal이 있으므로 예외를 명시해야 한다.

### B-2. §5 판정기

등록된 threshold, composite criterion, 6/6·5/6·10/12·3/3 규칙, 정확한 0의 처리, Q5aux의 평균 부호 조건, dataset별 독립 판정, 두 dataset 각각 shown 여부를 모두 구현한다.

근거 — `code/qint_eval_ett.py:1207–1302`, `code/qint_eval.py:878–895`.

### B-3. 등록 뒤 변경 여부

실제 Git tag를 조회했다.

- tag가 가리키는 commit은 `1d00b66650c2cd5ba0216c56f11699815ae23b0a`다.
- 제공된 `code/`의 7개 파일 전부가 tag의 해당 파일과 byte 단위로 동일하다.
- `prereg_entry_qa25.md`는 tag의 `docs/MODI_PROJECT_LOG.md:32001–32399`와 마지막 빈 줄 하나만 다르다.
- 24개 행의 `eval_sha`는 모두 `1d00b6665`다.
- manifest SHA와 연결 SHA를 직접 재계산해 일치함을 확인했다.
- 등록 tag의 기존 `raw.txt` 3개와 24개 RESULT 줄의 hash, key, 학습 commit, run 경로, 기록된 MSE·MAE gate 편차도 일치한다.
- 표본 위치, donor, 부호 배열 hash와 random draw seed도 독립 재생성해 일치함을 확인했다.

**등록 뒤 제공된 평가 code나 판정 규칙이 변경됐다는 증거는 없다.** P1-1의 차이도 등록 시점부터 존재했다.

### B-4. driver의 shard 실패 처리

driver는 각 background PID를 저장한다. 이후 모든 PID에 대해 `wait "$p" || fail=1`을 실행한다. 한 shard가 실패하더라도 나머지 shard의 종료를 기다린 뒤 `fail`을 검사한다.

실패가 하나라도 있으면 `exit 1`로 종료하며 `--summarize`에 진입하지 않는다. shard 결과는 배타적 `.part` 생성과 최종 hard link를 사용한다. summary도 shard 개수와 key 배정·순서를 재검사한다.

근거 — `code/qa25_qint_ett_run.sh:50–61`, `code/qint_eval_ett.py:1097–1149,1355–1379`.

### B-5. parity

**등록 실행의 exact 10/10을 확인했다.**

`log/parity.out:8–18`에서 두 진폭, 원천 5개가 모두 `MATCH (5 fields numerically identical)`다. torch threads 56, `all_match=true`다.

또한 이번 감사에서 추가로 등록 tag의 기존 causal JSONL과 이번 결과를 비교했다. 대상이 겹치는 F H720 6 checkpoint 전체에서 **60/60 block, 공통 field 300개가 정확히 일치**했다.

이 추가 대조는 결과 감사에서 한 검증이다. 등록 driver의 parity gate 자체는 10개 block이다. 두 검증 모두 raw later-only 경로의 `dz`, `dz_rel`, `dmse_pct`, `dmae_pct`, `n`에 한정된다.

근거 — `code/check_qa25_parity.py:25–32,64–85`, `log/parity.out:8–18`, `driver.out:4`.

---

## C. 읽기 초안 및 예상 채점

**15/19가 정확하다.**

| 예상 | 점수 | 확인 결과 |
|---|---:|---|
| E1 | 2/2 | 두 dataset Q1 shown |
| E2 | 1/2 | ETTh1 mixed |
| E3 | 0/1 | ETTh1 Q2 near 0개 |
| E4 | 2/2 | mixed / shown |
| E5 | 2/2 | mixed / mixed |
| E6 | 2/2 | more / more |
| E7 | 1/2 | lower / mixed |
| E8 | 2/2 | 5/6, 6/6 |
| E9 | 1/1 | 5/6 |
| E10 | 1/1 | 5/6 |
| E11 | 1/1 | 6/6 |
| E12 | 0/1 | 7/12 |
| **합계** | **15/19** | **오답 4개** |

세부 쟁점도 모두 확인했다.

- **E3**의 “ETTh1만 1개”는 ETTh1에 대한 채점 항목 하나를 뜻한다. Q2 near가 하나 이상이어야 한다. Q2r의 네 건은 적중에 포함되지 않는다.
- **E7**은 dataset마다 한 점이다. ETTm1의 mixed만 적중했다.
- **E8**의 유일한 범위 이탈은 ETTh1 H720 seed 7의 1.013561이다.
- **E9**의 유일한 역전은 H96 seed 2026이다. ETTm1 − ETTh1 cen은 −0.000222274다.
- **E10**의 유일한 역전은 H720 seed 42다. reversal rate 차이는 −0.000690561이다.
- **E12**는 ETTh1 2개, ETTm1 5개다. 12개 모두 최대 위치가 유일해 공동 최대 규칙을 적용해도 결과가 같다.

예상 결과에는 반드시 **informed follow-up predictions**라는 성격을 남긴다.

근거 — `prereg_entry_qa25.md:260–285`, `recompute_qa25.py:62–68,163–175`, `recompute_qa25.out:25–33`.

---

## D. Q3p와 Q5aux 해석

P2-3과 P2-4의 크기를 함께 기록하면 된다.

두 지표의 결합 해석에는 제한이 있다.

- Q5aux는 유효 key pair의 합산 비율이다.
- Q3p는 source별 window 평균에 동일 가중을 준다.
- 두 방향이 같은 checkpoint에서 나타나더라도 같은 window, 같은 source, 같은 key pair에서 함께 발생했다는 사실은 확인할 수 없다.
- matched-angle rotation은 per-head 크기와 회전 각도를 통제한다. K에 투영되는 크기, score 변화량 또는 최종 forecast 변화량의 일치까지 보장하지 않는다.

따라서 “more reversals led to lower error”는 허용되지 않는다.

---

## E. paper에 사용할 수 있는 문장

아래 문장은 P1-1의 방법상 차이를 별도 공개한다는 전제다.

### 1. Q1 — ETTh1과 ETTm1

**KR** — 평가한 ETTh1과 ETTm1 forecaster에서 K/V와 window-normalization statistics를 고정하고 과거의 정규화된 Neocortex 입력 구간을 교란했을 때, 뒤 patch의 query를 head별 원래 norm으로 맞춘 조건에서도 key 사이의 attention-score 차이와 순위가 바뀌었다.

**EN** — In the evaluated ETTh1 and ETTm1 forecasters, perturbing an earlier normalized Neocortex input segment changed pairwise attention-score differences and key rankings at later patches under per-head query-norm control, with keys, values and window-normalization statistics fixed.

### 2. Q2 — ETTm1만

**KR** — ETTm1에서는 뒤 위치에 norm-controlled queries를 주입했을 때 6개 checkpoint 모두에서 등록한 forecast-change 기준을 충족했다. 이 주입에는 score 변화의 relative 부분과 common 부분이 함께 들어 있다.

**EN** — In ETTm1, injecting the norm-controlled queries at later positions met the preregistered forecast-change criterion in all six checkpoints. This intervention includes both the relative and common components of the score change.

### 3. Q2r — ETTm1만

**KR** — ETTm1에서는 score 변화의 relative 부분만 원래 attention LIF 입력에 더했을 때도 예측이 바뀌었다. 이 분리 주입 결과로 전체 효과에서 차지하는 몫이나 mediation을 정할 수는 없다.

**EN** — In ETTm1, adding only the relative-score component of the change to the original attention-neuron input also changed the forecasts. This separated intervention does not establish a mediation effect or the relative component’s share of the full effect.

### 4. ETTh1의 미충족

**KR** — ETTh1에서는 Q2와 Q2r의 checkpoint 기준을 각각 6개 중 5개와 4개가 충족했으며, 두 경우 모두 등록한 dataset 수준의 일관성 기준을 충족하지 못했다.

**EN** — In ETTh1, five of six checkpoints met the Q2 criterion and four of six met the Q2r criterion. Neither met the preregistered dataset-level consistency requirement.

### 5. Q5aux

**KR** — norm-controlled queries는 matched-angle random rotations보다 key-pair reversal rate가 높았으며, checkpoint 평균 차이는 ETTh1에서 0.092 %p, ETTm1에서 0.135 %p였다.

**EN** — The norm-controlled queries produced more key-pair reversals than matched-angle random rotations, with mean reversal-rate differences of 0.092 and 0.135 percentage points in ETTh1 and ETTm1, respectively.

### 6. Q3p — ETTh1만

**KR** — 고정된 test subset에서 ETTh1의 6개 checkpoint 모두 norm-controlled perturbed-history queries의 평균 MSE가 같은 각도의 무작위 회전 3개 평균보다 낮았다. 평균 차이는 −1.63×10⁻⁴였으며, original queries 대비 오차 방향은 등록된 일관성 기준을 충족하지 못했다.

**EN** — On the fixed test subsets, the mean MSE with norm-controlled perturbed-history queries was lower than the mean over three matched-angle random rotations in all six ETTh1 checkpoints, with a mean difference of −1.63×10⁻⁴. The comparison with the original queries did not meet the preregistered directional-consistency criterion.

### 7. MIT-BIH와 합친 contribution 문장

**KR** — K/V 고정 및 query norm 통제 조건에서 과거 입력에 따른 상대 attention-score 변화는 MIT-BIH heartbeat classification과 ETTh1·ETTm1 forecasting에서 관찰됐다. 예측 변화의 등록 기준은 MIT-BIH와 ETTm1에서 충족됐다.

**EN** — With keys and values fixed and query norms controlled, earlier-input perturbations changed relative attention scores in MIT-BIH heartbeat classification and in ETTh1 and ETTm1 forecasting. The registered prediction-change criteria were met in MIT-BIH and ETTm1.

다음 제한 문장을 이어 붙이는 것이 좋다.

> These observations do not isolate the contribution of relative reweighting to forecast accuracy or establish a task-specific benefit of selective access.

### 쓰지 말아야 하는 문장

- “Norm-controlled queries reached the forecasts in both ETTh1 and ETTm1.”
- “ETTh1 nearly satisfied the registered forecast-reach criterion.”
- “The model selectively retrieves relevant historical patches.”
- “Relative reweighting mediated the forecast change.”
- “The relative component accounts for approximately 80–90% of the effect.”
- “More key reversals improved forecasting accuracy.”
- “Carried memory benefits forecasting.”
- “The membrane-query interface outperforms late fusion or analog recurrence.”
- “The lag profile establishes memory decay.”
- “The effect is specific to useful historical information.”

### N64 등급과 C1 / C4

등록 tag의 `NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md`도 확인했다.

| 항목 | 기존 상태 | 이번 권고 |
|---|---|---|
| N64 | E21, MIT-BIH, B | **B 유지** |
| C1 | partial, 담음·씀 B / 이득 C | 문장·등급 유지. 접근 근거에 E28 추가 |
| C4 | Multi-timescale population neuron, partial C | **변경 근거 없음** |
| C5 | pre-reset membrane query, partial C | 접근 근거 보강 가능 |
| C7 | 분석 기여, partial B | ETT 확장 근거 추가 가능 |

N64 자체는 qa19의 MIT-BIH 결과 기록으로 유지하고, E28을 별도 수치 기록으로 추가해 연결하는 것이 적절하다.

특히 C4는 heterogeneous time constants와 population neuron 설계에 관한 주장이다. qa25에는 시간상수 조작이나 해당 설계의 비교 대조가 없다. 등록된 E28의 연결 대상도 C7 주, C1·C5 보조다.

근거 — 등록 tag의 `PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md:404–410,412–417,528–538,568–577,626–628,680,755`.

---

## F. 감사 범위 한계

**직접 검증한 범위**

- 제공된 24개 JSONL 행과 readings
- 등록 tag 및 제공 code의 동일성
- manifest, 연결 hash, 저장 RESULT와의 일치
- 표본 위치·donor·부호·draw seed 식별값
- 판정 산술, label, near, Q4, 예상 채점
- 저장 causal 평가와 겹치는 raw 지표
- M의 지정 변화 field
- driver와 console log

**code 경로로 확인한 범위**

요청대로 checkpoint에서 base를 다시 계산하는 실행은 하지 않았다.

`--summarize → load(verify=True) → check_files → rebase → build → test_arrays → forward → base_of` 경로가 실제로 연결돼 있다. `spread`, subset `mse`, `mae`, 위치별 `q_norm` 24개를 상대 `1e−9`, 절대 0으로 검사한다.

근거 — `code/qint_eval_ett.py:1123–1171,1312–1315`.

따라서 이번 감사가 checkpoint tensor 또는 원본 데이터에서 모든 intervention 결과를 재생성했다는 주장은 할 수 없다. window별 squared-error 변화의 SE도 저장 원천 평균만으로는 독립 재구성이 불가능하다.

제공된 자료에서 실행 당시 worktree 전체의 무변경 상태를 사후에 완전히 증명하는 것 역시 불가능하다.

---

## G. 결과 기록 전 최종 수정 사항

1. **P1-1의 등록문·code 허용오차 차이와 실제 한 건을 공개한다.**
2. 규칙 (a)의 사후 선택과 informed follow-up predictions를 각각 명시한다.
3. ETTh1 Q2·Q2r mixed를 먼저 적고, 예측 도달의 dataset 주장을 ETTm1으로 한정한다.
4. Q3p에 6/6, −1.63e−4, 고정 subset, matched-angle draw 3개, Q3 mixed를 함께 적는다.
5. Q5aux에 +0.092 / +0.135 %p와 ETTh1의 음수 checkpoint 한 개를 적는다.
6. §6의 보고용 표를 유지한다. 특히 Q4 MSE 비의 부호, robust flip 분모, nc_com, lag별 유효 분모와 A=1.0 결과를 누락하지 않는다.
7. N64의 등급과 기존 C1·C4 주장 문장은 유지한다. E28의 추가 근거 범위를 분리해 기록한다.

**최종적으로 coordinator의 숫자와 15/19 채점은 승인한다.** ETTh1의 prediction reach 실패를 그대로 유지하고, 허용오차 차이 및 해석 단서를 공개한 뒤 사용하는 것이 이번 감사의 결론이다.