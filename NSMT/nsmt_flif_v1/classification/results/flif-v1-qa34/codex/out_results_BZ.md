**판정: 수정 후 사용 — P1 0개 / P2 6개 / P3 3개**

공식 판정과 예상 채점을 모두 재현했다. 실행 실패나 판정을 뒤집는 오류는 발견하지 못했다. 다만 초안에는 J2의 방향과 판정을 혼동한 문장, 반올림 오류, 재계산의 독립성과 검증 범위를 실제보다 넓게 서술한 부분이 있다. **재학습·재평가 없이 기록을 수정하면 된다.**

아래 파일 경로는 모두 `in/` 기준이다. 요청대로 파일을 생성하거나 수정하지 않았으며, GPU 작업과 학습·평가도 실행하지 않았다. 제공된 산출물을 표준 library로 읽어 별도 계산했다.

## Q1. 실행 정합

**통과.** 등록된 행 집합, schema, gate, 저장 RESULT 재현, 개입의 동일성, 실행 완료 조건을 확인했다.

| 검사 | MIT-BIH F | MIT-BIH D | SHD F | SHD D |
|---|---:|---:|---:|---:|
| 행 수 | 5 | 5 | 5 | 5 |
| 행별 gate 수 | 28 | 76 | 30 | 78 |
| True인 gate 합계 | 140 | 380 | 150 | 390 |
| n | 32,833 | 32,833 | 2,264 | 2,264 |
| smoke False | 5/5 | 5/5 | 5/5 | 5/5 |
| 저장 지표 재현 | 5/5 | 5/5 | 5/5 | 5/5 |

### 실행·파일 무결성

- 등록된 일반 파일 20개가 정확히 존재한다. 중복 JSON key, 비유한 수, 중첩 field·type·범위 오류를 발견하지 못했다. gate는 개수뿐 아니라 **이름 집합까지** 대조했고 1,060개 모두 `True`다.
- 전 행의 `eval_sha`가 `25d08bfb8965d617f2aa20ae47d5516732c14a44`와 일치한다. `backend`, checkpoint·config hash, `state_sha256_before/after`, `metrics.plain/full`도 통과했다.
- 각 행의 실제 SHA256을 다시 계산했다. 20개 모두 `rows.sha256` 및 job 직후 hash log와 일치한다. `rows.sha256` 자체의 SHA256도 pool log의 `6bb2d5cd8117c345c921c0c2c84105c63896fd33550a6bd41c5a27b18509eff3`와 일치한다.
- `START` 20회, `DONE(rc=0)` 20회, 등록 job별 정확히 1회다. `jobs.txt`와 `pool-jobs.log`도 일치한다. judge rc 0과 `ALL DONE`을 확인했다.

근거는 `prereg_entry_qa34_1159.md:171–229,413–424`, `code/summarize_qa34.py:99–111,211–365`, `results/rows/*.json`의 `gates`, `backend`, `metrics`, `eval_sha`, `state_sha256_*`, `results/rows.sha256:1–20`, `results/flif-v1-qa34-row-hashes.txt:1–20`, `results/flif-v1-qa34-jobs.txt:1–20`, `results/flif-v1-qa34-pool-jobs.log:1–40`, `results/flif-v1-qa34-pool.log:1–59`다.

### 저장 RESULT의 독립 대조

| 과제 | 검사 | 최대 절대 오차 | 등록 기준 |
|---|---|---:|---:|
| MIT-BIH | macro-F1 | 4.549332×10⁻⁷ | ≤ 10⁻⁶ |
| MIT-BIH | accuracy | 4.678829×10⁻⁷ | ≤ 10⁻⁶ |
| SHD | 정답 수 | 0 | 동일 |
| SHD | macro-F1 | 4.883795×10⁻⁷ | ≤ 5×10⁻⁷ |

MIT-BIH는 10개 CSV와 해당 `dir=`의 RESULT 행을 각각 대조했다. SHD는 `pe=0`, model, seed로 RESULT 행을 선택하고 저장 accuracy에서 정답 수를 복원했다. SHD의 가장 큰 macro-F1 오차는 D seed 1024이며, 등록 기준을 충족한다.

근거는 다음과 같다.

- `stored/mb_*_seed*_final+result.csv:1–2`, `stored/mitbih_stored_dirs.txt:1–10`
- `stored/mitbih_rd_raw.txt:15,33,51`, `stored/mitbih_r1_raw.txt:1,3,5`, `stored/mitbih_qa15t_raw.txt:3,6,10–11`
- `stored/shd_qa30_raw.txt:1,6–7,11,14,17,19,22,27–28`
- `results/rows/*.json`의 `metrics.full`, `stored_metric`, `stored_dir`, `stored_sha`, `repro`

SHD의 `P_max_abs=0`, `argmax_mismatch=0`은 10개 행 모두 확인했다. 원래 `test_probs.npz`와 checkpoint bytes는 제공되지 않아 직접 비교는 **미확인**이다.

### mask · permutation · donor

두 task 모두 등록 pin과 일치한다. task별 10개 행 사이에도 차이가 없다.

추가로 표준 library만 사용해 등록 seed에 해당하는 난수열과 추출 절차를 별도로 구현했다. random mask 6개, predecessor derangement 8개, swap 8개를 행의 배열과 대조했고, donor derangement 2개도 재생성하여 hash를 대조했다. 모두 일치했다.

다만 donor hash의 **직렬화 방식**은 초안과 등록문에 적힌 설명과 다르다. 지적 6에서 다룬다.

근거는 `prereg_entry_qa34_1159.md:125–138,222–229`, `code/causal_diag_qa34.py:104,313–344,543–547,758–760`, `results/rows/*.json`의 `masks`, `perm_index`, `donor_sha256`이다.

---

## Q2. 판정 재현

### 2.1 대조 결과

judge와 저자 재계산 script를 실행하거나 import하지 않았다. 등록 §6·§8과 행을 이용해 별도 parser와 판정 계산을 구성했다. SHD accuracy 차이는 `Fraction(correct, 2264)`에서 시작해 평균과 F − D까지 분수로 유지했다.

| `decision.json` 대조 범위 | 항목 수 |
|---|---:|
| J1 | 52 |
| J2 | 52 |
| 칸 label | 4 |
| J4 | 14 |
| J3 | 52 |
| draw별 양쪽 비교 | 312 |
| leave-one-draw-out | 156 |
| F − D | 10 |
| P1–P7 ID · 문구 · 단위 · 전체 | 56 |
| eval_sha · tag | 2 |
| **합계** | **710** |

집계 단위는 JSON의 말단 값이며, P4의 빈 `units={}`도 한 항목으로 셌다. key 집합과 배열 길이도 별도로 확인했다.

- **판정·채점 불일치 0개**
- **수치 허용 오차 10⁻¹² 초과 불일치 0개**
- SHD의 `exact` 분수 문자열 120개 모두 일치
- float 값의 완전 동일성까지 요구하면 아래 F − D 5개에서만 차이가 있다.

근거는 `results/decision.json`의 `readings`, `predictions`, `eval_sha`, `tag`와 `prereg_entry_qa34_1159.md:231–265,296–315`다.

### 2.2 J1 · J2 · J3

단위는 %p이며 괄호 안은 양수 / 음수 seed 수다.

| 칸 | J1 | J2 | J3 |
|---|---:|---:|---:|
| MIT-BIH F | −0.865273 (1/4) | +3.068897 (5/0) | −3.934170 (0/5) |
| MIT-BIH D | −2.305187 (0/5) | +11.434127 (5/0) | −13.739314 (0/5) |
| SHD F | −11.060071 (0/5) | −0.203180 (2/3) | −10.856890 (0/5) |
| SHD D | −13.286219 (0/5) | +3.050648 (4/1) | −16.336867 (0/5) |

네 칸 모두 J1 `drop shown`, J3 `random drop shown`이다. J2는 SHD F만 `not shown`이고 나머지 세 칸은 `causal higher shown`이다.

칸 label도 모두 일치한다.

- MIT-BIH F · D와 SHD D는 `causal less harmful than matched random masking`
- SHD F는 `causal drop shown, selectivity not shown`

SHD의 정확한 평균은 다음과 같다.

| 칸 | J1 | J2 | J3 |
|---|---:|---:|---:|
| SHD F | −3130/283 | −115/566 | −6145/566 |
| SHD D | −3760/283 | 2590/849 | −13870/849 |

근거는 `results/rows/*.json → metrics`, `results/decision.json → readings.{J1,J2,cell,report.J3}`, `results/summary.md:5–12,23–30`이다.

### 2.3 draw별 · leave-one-draw-out

각 열의 순서는 rand0 / rand1 / rand2다. 마지막 열은 각각 해당 draw를 제외한 값이다.

| 칸 | causal − rand_r | rand_r − full | leave-one-draw-out J2 |
|---|---|---|---|
| MIT-BIH F | +3.173 / +2.304 / +3.730 | −4.038 / −3.169 / −4.595 | +3.017 / +3.451 / +2.739 |
| MIT-BIH D | +12.474 / +12.022 / +9.806 | −14.779 / −14.327 / −12.111 | +10.914 / +11.140 / +12.248 |
| SHD F | −0.141 / +0.080 / −0.548 | −10.919 / −11.140 / −10.512 | −0.234 / −0.345 / −0.031 |
| SHD D | +2.553 / +4.002 / +2.597 | −15.839 / −17.288 / −15.883 | +3.299 / +2.575 / +3.277 |

`rand_r − full` 12개 모두 `random drop shown`이다. draw별 causal 비교 12개와 leave-one-draw-out 12개의 label은 각각 원래 J2 label과 같다.

**SHD F의 draw별 평균 부호는 같지 않다.** 이 점이 초안의 주요 수정 사항이다.

근거는 `results/decision.json → readings.report.{per_draw,lodo}`, `results/summary.md:23–30`이다.

### 2.4 J4 · F − D

| task | J4의 v_s 범위 | v_s ≥ 0.05 | J4 | J1의 평균 F − D |
|---|---:|---:|---|---:|
| MIT-BIH | 0.377064–0.478451 | 5/5 | shown | +1.439914 |
| SHD | 1.178999–1.455999 | 5/5 | shown | +2.226148 |

SHD F − D의 정확한 평균은 `630/283`이다.

**float 완전 동일성에서 발견한 차이 전부**는 `results/decision.json → readings.report.F_minus_D_J1.shd[0:5]`에 있다.

| seed | 독립 계산의 정확한 분수 | judge float와 절대 차이(%p) |
|---|---:|---:|
| 42 | 325/283 | 6.66×10⁻¹⁶ |
| 7 | 525/283 | 6.66×10⁻¹⁶ |
| 2026 | 950/283 | 8.88×10⁻¹⁶ |
| 123 | 4775/566 | 1.78×10⁻¹⁵ |
| 1024 | −2075/566 | 1.33×10⁻¹⁵ |

원인은 judge가 J1의 분수를 float로 바꾼 뒤 F − D를 계산하기 때문이다. 저자 재계산은 분수 상태에서 뺀다. 보고 정밀도와 판정에는 영향이 없다.

근거는 `code/summarize_qa34.py:406–408,447`, `recompute/recompute_qa34.py:309,359–360,393–394`, `results/summary.md:14–19,67–70`이다.

### 2.5 예상 채점

| 예상 | 독립 재계산 | 전체 | judge 대조 |
|---|---:|---|---|
| P1 | 4/4 | right | 일치 |
| P2 | 1/4 | wrong | 일치 |
| P3 | 2/2 | right | 일치 |
| P4 | 전제 조건 통과 | 미채점 | 일치 |
| P5 | 7/10 | wrong | 일치 |
| P6 | 3/4 | wrong | 일치 |
| P7 | 10/10 | right | 일치 |

채점 단위 34개, 채점한 예상 6개의 전체 결과, P4 전제 조건 모두 일치한다.

P5의 wrong은 MIT-BIH D seed 42, SHD D seed 7 및 2026이다. P6의 wrong은 MIT-BIH F이며, 정확한 평균 flip 비율은 `1197 / (5 × 32833) = 0.729144%`다.

근거는 `results/predictions_qa34.md:7–15`, `results/decision.json → predictions`, `results/summary.md:72–82`, `results/rows/*.json → future_score_share, pred_flip.causal, firing`이다.

### 2.6 경계 보류

**해당 없음.**

| 검사 | 경계와 가장 가까운 값 | 경계까지 거리 |
|---|---:|---:|
| MIT-BIH 5-seed 평균 | F J1 −0.865273 | 0.365273 %p |
| J4 | MIT-BIH seed 7, 0.377064 | 0.327064 |
| P5 | SHD D seed 2026, 차이 0.101538018 | 0.001538018 |

SHD F의 `causal − rand2`는 정확히 `−155/283 = −0.547703… %p`다. 크기 기준은 넘지만 음수 seed가 3개라 `not shown`이다. 경계 보류와 무관하다.

근거는 `prereg_entry_qa34_1159.md:232–235,250–254,307–313`, `results/decision.json → readings.report.per_draw.shd:F.causal-rand2`, `results/rows/shd_D_seed2026.json → future_score_share`다.

---

## Q3–Q5. 지적 및 수정안

### 1. [P2] J2의 평균 부호와 판정을 구분해야 한다

**근거** — `qa34_results_entry_draft.md:16,21–22,53–54,128,173`, `results/summary.md:11,29`, `prereg_entry_qa34_1159.md:237–249,280–294`, `context/out_BP.md:1057–1062`, `context/out_plan_BW.md:30–51`.

**문제**

다음 세 표현은 수정해야 한다.

- “J2 방향은 draw별 비교와 draw 하나를 뺀 비교에서 모두 같았다.”
- “결과는 반대 방향이다.”
- “causal이 더 나쁜 칸은 없다.”

SHD F의 원래 J2 평균은 음수이며 rand1과 비교한 평균은 양수다. `causal lower shown`이 없는 것은 맞지만, 관측 평균이 더 낮은 칸은 있다.

BP의 선택적 중요성 지지 조건이 어느 칸에서도 나오지 않았다는 결론은 타당하다. 등록 §7과 BW 문장표에 J2 higher의 독립 문장 예시는 없지만, 등록 §6의 명시적인 higher label이 해당 관측을 허용한다.

**수정안**

요약 16행을 다음으로 교체한다.

> J2의 5-seed 판정은 draw별 비교 12개와 leave-one-draw-out 비교 12개에서 각각 원래 판정과 같았다. SHD F의 draw별 평균은 −0.141 / +0.080 / −0.548 %p로 부호가 섞였다.

§0과 §9의 결론은 다음으로 통일한다.

> BP가 제시한 미래 연결의 선택적 중요성 지지 조건인 `causal lower shown`은 네 칸 중 어느 곳에서도 충족되지 않았다. MIT-BIH F · D와 SHD D에서는 causal masking의 지표 하락이 미리 정한 matched random mask 3개 평균보다 작았다. SHD F에서는 causal 지표가 평균 0.203 %p 낮았으나 5-seed 기준을 충족하지 못했다.

“어떤 key가 남는지에 따라 지표가 달랐다”는 다음 범위라면 허용한다.

> 세 칸에서는 row별 연결 수가 같은 두 masking 방식 사이에 지표 차이가 관측됐다. 남는 key의 위치, column별 사용 빈도와 score 분포가 함께 달라져 각 요인의 영향을 분리할 수 없다.

개별 key의 중요성을 식별한 것으로 확대하면 안 된다.

### 2. [P2] 초안의 수치 오류와 이중 반올림을 수정해야 한다

**근거** — `qa34_results_entry_draft.md:14,24,54,57–66,80,87,89`, `results/decision.json → readings.J4.mb.v[3], readings.report.lodo.shd:F["without rand1"].mean`, `results/rows/*.json → metrics, future_score_share, suffix, perm`, `results/summary.md:18,29,51,59,62–63`.

**문제 및 수정안**

행의 원래 정밀도에서 마지막 출력 단계에 한 번만 반올림하면 다음 값들이 나온다.

| 초안 행 | 항목 | 초안 | 원래 계산값 | 수정 |
|---|---|---:|---:|---:|
| 14 | MIT-BIH J4 최대 v_s | 0.479 | 0.47845136 | **0.478** |
| 24 | D의 기준 대비 최대 부족분 | −11.0 | −10.94765277 | **−10.9** |
| 54 | SHD F, without rand1 | −0.35 | −0.34452297 | **−0.34** |
| 66 | MIT-BIH full F − D | +0.55 | +0.55503011 | **+0.56** |
| 66 | MIT-BIH causal F − D | +2.00 | +1.99494362 | **+1.99** |
| 80 | SHD D, full suffix25 Z 상대 변화 | 0.589 | 0.58849105 | **0.588** |
| 87 | SHD F perm25 R_q 평균 | 0.397 | 0.39647832 | **0.396** |
| 87 | SHD F perm50 R_q 평균 | 0.813 | 0.81246734 | **0.812** |
| 89 | SHD F swap50 R_q 평균 | 0.033 | 0.03248558 | **0.032** |
| 89 | MIT-BIH swap3 동일 token 비율 | 0 | 1/32,833 | **0.0000305** |

마지막 항목은 소수 세 자리 반올림으로는 0.000이지만 실제로 0은 아니다. SHD swap25의 동일 비율은 정확히 0이다.

24행은 두 자리로 통일해 `−10.95 … −6.73 %p`로 쓰는 편이 더 명확하다.

**§2.2의 표 본문은 전부 맞다.** 저장 평균, full·causal 평균 및 표본 표준편차, random 0/1/2와 random 평균, 보조 지표를 확인했다. 66행의 조건별 F − D 두 값만 표시된 평균끼리 빼면 발생하는 차이가 있다.

66행 교체문은 다음과 같다.

> 반올림 전 5-seed 평균으로 계산한 F − D는 full에서 MIT-BIH +0.56 · SHD +7.41, causal에서 +1.99 · +9.64, random 평균에서 +10.36 · +12.89 %p였다. 독립 학습된 두 모델의 관측 지표를 서술한 비교다.

그 밖에 §2.1의 seed별 값과 정확한 분수, §2.3의 평균, §2.4의 거리·prediction flip, §3의 채점 수에서 추가 수치 오류를 발견하지 못했다.

### 3. [P2] SHD J4에서 최근성·무음의 기여량을 단정할 수 없다

**근거** — `qa34_results_entry_draft.md:14,27,79–91,129,136,148,174`, `prereg_entry_qa34_1159.md:135–138,161–169,250–254,381–385,438–443`, `context/out_BP.md:1064–1092`, `results/rows/shd_F_seed*.json → perm`, `results/summary.md:62–63`.

**문제**

“SHD 값의 상당 부분은 최근성 · 무음 재배치와 섞여 있다”에서 **상당 부분**은 기여량을 암시한다. 현재 개입으로는 그 비중을 추정할 수 없다.

독립 계산 결과는 다음과 같다.

| d | perm R_q | R_q_other | 거리 전 → 후 | swap R_q | swap 동일 비율 |
|---|---:|---:|---:|---:|---:|
| 75 | 1.6111 | 1.1259 | 7.48 → 1.03 | 0.01333 | 59.32% |
| 99 | 2.3319 | 0.6769 | 28.38 → 2.30 | 0.000499 | 98.45% |

두 위치 모두 개별 seed 5/5에서 평균 R_q가 평균 R_q_other보다 크다. 이 관측 자체는 확실하다.

그러나 swap99는 2,264개 중 2,229개 sample에서 입력 token 두 개가 동일하다. 작은 swap 효과를 최근성의 기여량 또는 장기 기억의 부재에 대한 증거로 사용할 수 없다.

**수정안**

> SHD에서는 predecessor permutation이 token 순서와 함께 마지막 nonzero predecessor의 거리 및 무음 위치를 바꿨다. d = 75 · 99에서 평균 R_q는 각각 1.611 · 2.332로 R_q_other보다 컸다. swap에서는 변화가 작았으나, 특히 d = 99에서 98.45%의 sample은 교환한 두 token이 동일했다. 최근성과 무음 재배치가 R_q 크기에 각각 얼마나 기여했는지는 확인하지 못했다.

J4의 `shown`과 §5의 query order sensitivity 문장은 유지할 수 있다.

### 4. [P2] 재계산의 독립성을 설명하는 두 문장이 근거보다 강하다

**근거** — `qa34_results_entry_draft.md:29–31,108–121`, `recompute/recompute_qa34.py:1–19,22–29,181–205,239–269,539–557`, `code/summarize_qa34.py:115–146,376–403`.

**문제**

`recompute_qa34.py`가 judge를 import하거나 호출하는 경로는 발견하지 못했다. 그러나 “복사하지 않았다”는 진술을 독립적으로 확인할 수는 없다.

직접 소스를 비교하니 다음 부분이 일치했다.

| 재계산 | judge | 확인 결과 |
|---|---|---|
| 248–253행 | 381–386행 | 5-seed 판정 분기 6행 동일 |
| 262–269행 | 396–403행 | 칸 label 함수 본문 8행 동일 |

등록 규칙과 label이 고정돼 있으므로 동일한 코드가 생길 수 있다. 실제 복사 행위는 **미확인**이다. 다만 공통 구현 오류를 놓칠 수 있다는 한계는 구체적으로 적어야 한다.

또한 “저장 기준값을 judge와 다른 출처에서 읽었다”는 문장은 부정확하다.

- MIT-BIH에서는 개별 CSV를 추가로 대조했다.
- SHD는 judge와 재계산 모두 동일한 qa30 `raw.txt`의 RESULT 행을 읽는다.
- MIT-BIH suite RESULT도 원래 저장 평가에서 나온 기록이다.

같은 저자와 사후 작성 시점을 공개한 §0·§4는 적절하지만 이것만으로 충분하지 않다.

**수정안**

109–110행을 다음으로 교체한다.

> 재계산 script는 judge를 import하거나 호출하지 않고 행에서 판독을 다시 계산했다. eval, judge, 재계산의 저자가 같으며 judge 출력을 본 뒤 작성했다. 5-seed 판정 분기와 칸 label 함수 본문에는 judge와 동일한 코드가 있어 공통 구현 오류를 놓칠 수 있다. MIT-BIH는 suite RESULT와 개별 run의 final+result.csv를 대조했고, SHD는 judge와 동일한 qa30 raw.txt를 별도로 parsing했다.

“내 독립 재계산”은 “별도 script 재계산”으로 바꾸는 것을 권한다.

### 5. [P2] 582개·660개를 모두 독립적인 수치 대조로 표현하면 안 된다

**근거** — `qa34_results_entry_draft.md:1,18,112`, `recompute/recompute_qa34.py:363–407,418–489`, `recompute/recompute_qa34_out.txt:1–5`, `results/decision.json → predictions[*].text`.

**문제**

485 pass, 582 match, 660 match라는 **script 출력 자체는 맞다.** 다만 집계 단위가 서로 다르다.

- 582회에는 key 집합 비교, 예상 단위 dictionary 전체를 한 번에 비교한 경우, SHD의 분수 배열을 한 번에 비교한 경우가 포함된다.
- 660회에는 실제 표 수치 544개와 위치 label 56개, 수치 개수 검사 60개가 포함된다.
- `decision.json`의 `predictions[*].text` 7개는 재계산에서 대조하지 않는다.
- 모든 상위·중첩 key 집합, 모든 배열 길이, prediction ID 중복·순서까지 검사하는 구조도 아니다.
- `summary.md`의 J1/J2, J4, J3·draw, F − D, 예상 표는 재계산의 `compare_summary()`가 직접 parsing하지 않는다.

이번 BZ 감사에서 누락된 실제 `decision.json` 내용까지 대조한 결과 오류는 없었다. `summary.md`의 해당 세 보고 표에 실린 수치 544개도 모두 출력 정밀도에서 일치했다.

**수정안**

> 별도 재계산 script의 행·저장값·pin 검사는 485회 통과했다. decision.json 비교 582회와 summary.md의 세 보고 표 비교 660회에서 불일치는 없었다. 비교 횟수에는 key 집합·배열·위치 label·개수 검사가 포함된다. 예상 문구와 JSON 전체 구조는 이 script의 대조 범위에 포함되지 않는다.

1행, 18행, 112행에서 “582개 값”, “660개 값”을 모두 “비교 582회”, “비교 660회”로 통일한다.

### 6. [P2] donor hash와 재계산의 gate 검사 범위를 정확히 적어야 한다

**근거** — `qa34_results_entry_draft.md:107–112`, `prereg_entry_qa34_1159.md:218–229`, `code/causal_diag_qa34.py:327–333,543,760`, `code/test_summarize_qa34.py:70–72`, `recompute/recompute_qa34.py:160–178,208–230`.

**문제**

mask와 permutation은 canonical JSON SHA256이다. donor는 `np.int64` 배열의 `.tobytes()`에 대한 SHA256이다. 등록 §5의 표 제목도 이 차이를 구분하지 않았다.

또한 저자 재계산은 donor 배열을 재생성하지 않는다. 행에 있는 `donor_sha256` 문자열과 등록 pin을 비교한다. gate 역시 이름 집합을 독립 구성하지 않고 개수와 모든 값이 True인지 검사한다.

이번 감사에서는 gate 이름 집합과 donor 배열 재생성까지 별도로 확인했으므로 실제 실행 문제는 없다.

**수정안**

> mask와 permutation index는 task 안의 모든 행에서 동일했고 구조 검사와 canonical JSON SHA256 pin 검사를 통과했다. donor의 pin은 int64 index 배열의 bytes에 대한 SHA256이다. 재계산에서는 행의 donor hash를 pin과 대조했다. gate는 재계산에서 개수와 True 여부를 확인했고, BZ가 등록 이름 집합과 donor 재생성 결과를 별도로 대조했다.

등록문 원본을 소급 수정할 필요는 없다. 결과 기록에서 hash 방식의 설명을 정정하면 된다.

### 7. [P3] 예상 P3 · P5 · P7의 해석을 채점과 분리해 적는 편이 정확하다

**근거** — `qa34_results_entry_draft.md:23–26,76–77,93–104`, `results/predictions_qa34.md:9–15`, `prereg_entry_qa34_1159.md:149–152,296–315,361–381`.

**문제**

- **P3의 무게가 작다**는 평가는 등록 §10과 일치한다. 다만 예상이 smoke 이전에 작성됐다는 사실과, smoke 후 보여 주기 판독으로 명시한 사실을 동시에 적어야 한다. 채점 결과는 그대로 right다.
- **P5의 가정 오류**에서 원래 예상은 ±10 %p 범위다. “|A|가 pair마다 비슷하다”는 가정은 예상 원문에 명시되지 않았다. 균일 pair 기준의 정의와 저자의 예상 근거를 구분해야 한다.
- **P7의 F 서술 예상 실패**는 정확하다. F 10개 checkpoint 모두에서 causal과 random 각각의 attention LIF firing rate가 full보다 낮았다. F의 40개 비교가 전부 감소했다. P7 공식 채점은 D만 대상으로 하므로 right가 맞다.

**수정안**

> P3는 smoke 전에 작성한 예상이며 두 과제에서 맞았다. recurrent state의 구조에서 예상 가능한 반응이고 등록 때부터 보여 주기 판독으로 한정했으므로, 독립적인 기전 증거로서의 무게는 제한적이다.

> P5에서는 D의 미래 score 비중이 균일 pair 기준에서 ±10 %p 안에 들 것으로 예상했다. 10개 중 3개가 이 범위를 벗어났다. pair별 |A|가 충분히 비슷할 것이라는 설명은 예상의 배경에 대한 사후 해석이며, 편차의 원인은 확인하지 못했다.

F의 P7 서술 예상에 관한 76행은 그대로 사용할 수 있다.

### 8. [P3] F − D의 비교 대상과 D의 불변성 범위를 영어 문장에서도 명시해야 한다

**근거** — `qa34_results_entry_draft.md:55–66,90,127–143,173–175`, `prereg_entry_qa34_1159.md:259,267–294,443–444`, `context/out_plan_BW.md:482–517`, `code/causal_diag_qa34.py:639–648,710–719`.

**문제**

J1의 관측 하락이 F에서 작았다는 서술은 허용된다. 조건별 F − D도 추가적인 서술 비교로 허용된다. 다만 §2.2의 조건별 차이는 등록 §6의 공식 비교 대상인 J1의 F − D와 구분해야 한다.

132행의 `change ... smaller`는 signed change를 뜻하면 방향이 모호하다. J1 자체는 F가 더 큰 값이다. 하락의 크기가 작았다는 뜻으로 써야 한다.

D의 경우 고정 위치 d의 query와 prediction이 불변이며, 전체 token 출력은 permutation equivariant다. D의 모든 위치가 원래 index에서 변하지 않는다는 뜻은 아니다. 실제 D의 Z 상대 변화 최대값은 약 `3.92×10⁻⁷`로 허용 오차 안에 있다.

**수정안**

132행을 다음으로 교체한다.

> “Across the five stored seeds, the mean metric drop under causal masking was 1.44 percentage points smaller in F than in D on MIT-BIH and 2.23 percentage points smaller on SHD.”

90행과 174행에 적용할 문장은 다음과 같다.

> D에서는 positional encoding을 끈 full attention에서 시험한 모든 perm · swap에 대해 고정 위치 d의 R_q와 prediction flip이 0이었다. 전체 token 출력에는 permutation equivariance가 적용된다. 이 성질을 causal mask나 raw ECG patch 내부 sample 순서로 확대하지 않는다.

§2.2의 표제도 다음처럼 명확하게 적는 것이 좋다.

> 5-seed 평균(%). full과 causal에는 seed 간 표본 표준편차를 병기했다. random 평균은 checkpoint별 세 고정 mask의 평균을 다시 다섯 seed에 걸쳐 평균한 값이다.

### 9. [P3] 결과 기록에 검증 한계와 보고용 측정값의 위치를 추가해야 한다

**근거** — `qa34_results_entry_draft.md:35–41,145–162,177–183`, `prereg_entry_qa34_1159.md:45,255–265,361–389,432–450`, `context/out_BP.md:1092–1158`, `code/causal_diag_qa34.py:550–551,571–573,603,631,730–756`.

**문제**

등록 §12의 한계 중 `torch.use_deterministic_algorithms=False`가 결과 초안에서 빠졌다. 등록 §6의 보고용 항목 중 일부는 행에만 남고 초안에서 그 위치를 설명하지 않았다.

또한 `pred_rule_vs_argmax`는 plain과 다섯 mask 조건에 대한 수치다. suffix와 perm · swap에서는 해당 차이 수를 별도로 집계하지 않는다.

C-ii와의 관계는 현재 설명이 타당하다. 다만 C1 · C5의 기존 정의와 등급표는 제공된 파일에서 **미확인**이다. J4를 “씀”의 근거로 읽을 위험이 있으므로 query 관측으로 한정하는 편이 안전하다.

**수정안**

§6에는 다음을 사용한다.

> C-i는 저장 가중치에 대한 평가 시점 개입이며 C-ii의 재학습 결과를 예측하거나 제한하지 않는다. J4는 같은 위치와 현재 token에서 앞 token 순서에 따라 F의 graded query가 달라진다는 관측을 추가한다. 이 결과만으로 기억의 task 기여나 정확도 이득에 관한 기존 등급을 변경하지 않는다.

§7에는 다음을 추가한다.

> cuDNN deterministic과 cuBLAS workspace를 고정했고 torch.use_deterministic_algorithms는 False였다. 등록 전 smoke에서 seed 42의 일부 test sample을 확인했으며, 그 뒤 추가된 보고용 분석과 gate의 범위는 등록 §10에 공개했다.

> prediction 규칙과 logit argmax의 차이 수는 plain 및 다섯 mask 조건에서 모두 0이었다. 대각 제외 미래 score 비중, block firing과 spike flip, suffix의 K/V 변화율, query norm 및 절대 변화 등 추가 보고값은 각 행의 future_offdiag_score_share, firing, suffix, perm에 보존했다.

참고로 대각 제외 미래 score 비중의 5-seed 평균은 MIT-BIH F 0.2544, D 0.4275, SHD F 0.2968, D 0.4152다.

---

## 추가 검증 범위와 미확인 사항

저자 재계산의 J1–J4, draw별 비교, leave-one-draw-out, F − D, P1–P7 계산에서 이번 결과를 바꾸는 규칙 구현 오류는 발견하지 못했다. P6의 분수 비교도 등록된 정수 비교와 수학적으로 동등하다.

작은 구현 차이 하나는 명시할 가치가 있다. SHD macro-F1 gate의 등록문은 `≤5e-7`이고 eval, judge, 저자 재계산은 `≤5e-7 + 1e-12`를 사용한다. 이번 10개 행은 모두 더 엄격한 등록문 기준을 만족한다.

근거는 `prereg_entry_qa34_1159.md:190`, `code/causal_diag_qa34.py:699`, `code/summarize_qa34.py:253–260`, `recompute/recompute_qa34.py:204–205`다.

다음 사항은 제공된 자료만으로 직접 확인할 수 없다.

- 실제 Git tag 객체 및 실행 당시 worktree 전체 상태, 외부 checkpoint·config·dataset·확률 파일의 bytes
- 각 job의 stdout에서 FutureWarning이 정확히 두 종류뿐이었다는 설명
- 저자의 첫 재계산 실패 및 수정 이력, 사후 열람·작성 시각표, coordinator 메시지 정정의 원문
- C1 · C5 기존 등급의 정의와 qa33의 실제 진행 상태

이들 항목은 저자 기록과 실행 로그에 근거한 사항으로 구분하면 된다. 미확인 사항이 이번 행 기반 판정을 무효로 만들지는 않는다.

## 기록 전에 반드시 고칠 것

1. **J2의 방향과 판정을 구분한다.** SHD F의 음수 평균과 draw별 부호 혼합을 명시하고, “causal이 더 나쁜 칸은 없다”를 삭제한다.
2. **지적 2의 수치 10곳을 수정한다.** 특히 사용자에게 보일 §2.2의 MIT-BIH F − D를 full +0.56, causal +1.99 %p로 고친다.
3. **SHD J4의 기여량 단정을 제거한다.** 최근성·무음 혼입과 swap의 동일 입력 비율을 함께 적는다.
4. **재계산의 독립성 설명을 수정한다.** judge와 동일한 코드 구간, SHD 저장 자료의 공통 출처, 동일 저자와 사후 작성 사실을 공개한다.
5. **582개·660개를 비교 횟수로 정정한다.** 예상 문구와 전체 JSON 구조가 저자 재계산의 직접 대조 범위에 포함되지 않았음을 밝힌다.
6. **donor hash 방식을 정정한다.** canonical JSON을 사용한 대상과 int64 bytes를 사용한 대상을 구분하고, 저자 재계산과 BZ의 검사 범위를 분리한다.

공식 `decision.json`과 `summary.md`의 판정은 유지해도 된다. BZ 감사 결과는 **수정 후 사용, P1 0 / P2 6 / P3 3**으로 기록하는 것이 적절하다.