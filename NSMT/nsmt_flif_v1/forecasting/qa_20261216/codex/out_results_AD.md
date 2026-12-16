# 종합 판정 — 고친 뒤 사용

**qa18의 등록 판정은 유효하다.** raw에서 독립적으로 재계산한 26개 전체 비교와 28개 칸별 판독이 판정기 출력과 일치했다. 반올림에 따른 판정 보류, recipe 실패, 예상 채점 오류는 발견하지 못했다. P8 / S4와 기존 loss를 유지하고 등록 후속 실험을 시작하지 않는다는 결론도 맞다.

반드시 고칠 부분은 last-epoch 결과의 인과 해석과 쌍 수 표기다. 판정기에도 실제 qa18 결과에는 영향을 주지 않은 경계 처리 결함이 있다.

이하 파일 경로는 감사 자료 `AD/` 기준이다. `등록`은 `prereg_final_qa18.md`, `요약`은 `judge/flif-v1-qa18-summary.md`, `JSON`은 `judge/flif-v1-qa18-decision.json`, `판정기`는 `code/summarize_qa18.py`를 가리킨다. 저장소 소스의 줄 번호는 commit `8633c526a` 기준이다.

## P1 — 반드시 고침

### P1-1. “조기 종료가 이 차이를 가린다” 삭제

**근거** — 초안 `prompt_results_AD.md:24`, 등록 45·99행, `lastmse_qa18_out.md:3–7`, `classification/train_forecast.py:353–355,375–381,399–425`.

두 결과 모두 동일한 early stopping 절차로 학습한 run에서 나온다. 차이는 어떤 checkpoint의 test MSE를 읽었느냐에 있다.

- 등록 판정은 epoch 중간 검증까지 포함한 validation-best checkpoint를 사용한다.
- last-epoch 분석은 각 run이 종료된 시점의 checkpoint를 사용한다.
- 실제 새 144개 run 중 117개에서 validation-best가 epoch 중간에 있었다.
- T1 S1과 S2는 각각 12쌍 중 11쌍에서 F8보다 일찍 종료됐다.

따라서 관찰된 차이만으로 early stopping의 인과 효과, overfitting의 원인, 충분히 학습했을 때의 성능을 판정할 수 없다.

**수정안**

> 사후 checkpoint 민감도 분석에서 P32의 다섯 구성은 token 수가 많아질수록 마지막 checkpoint의 상대 test MSE가 단조롭게 증가했다. S2와 S1의 차이는 validation-best checkpoint에서 더 작았다. 각 run의 종료 시점이 달라 이 차이의 원인은 분리할 수 없다.

### P1-2. S2의 `1 / 11`을 전체 쌍 기준으로 통일

**근거** — 초안 24행, `lastmse_qa18.py:8–18`, `lastmse_qa18_out.md:1,6–7,13–14`.

원본 표의 괄호는 **lower / higher**다. S2의 `1/11`은 11쌍 중 1쌍이라는 뜻이 아니다. 초안에서 다른 비교들은 lower / total로 표기하므로 혼동이 생긴다.

**수정안** — 전부 MSE가 낮은 쌍 수 / 전체 쌍 수로 통일한다.

| 비교 | last-epoch R | MSE가 낮은 쌍 |
|---|---:|---:|
| T1 S2 | +3.562% | 1/12 |
| T1 S1 | +5.963% | 0/12 |
| SY F | −1.080% | 12/12 |
| SY D | −0.729% | 10/12 |

### P1-3. SY F의 last-epoch 결과와 등록 판정을 명시적으로 분리

**근거** — 초안 26행, 등록 45·73–88·174–178행, 요약 76–82행, `lastmse_qa18_out.md:13–14`.

F의 last-epoch 결과는 수치상 등록된 MSE 문턱 두 개를 모두 넘는다. 이 사실을 생략하면 관찰된 유리한 결과를 축소하게 된다. 반대로 이를 등록된 `better` 판정이나 recipe 후보로 승격시키면 사후 평가 기준 변경이 된다.

**수정안** — 아래의 별도 민감도 보고 문단을 사용한다. interaction +0.0640%p도 validation-best 결과임을 명시한다.

---

## P2 — 고치는 것이 좋음

### P2-1. 효율 충족과 정확도 판정을 구분하고 worst cell을 병기

**근거** — 등록 75–76·165행, 요약 11–15·21–25·41행.

등록 문서는 efficiency를 보고할 때 worst cell과 그 R을 함께 적도록 했다.

| T1 | R | estimated synaptic energy | Worst cell | 해당 R |
|---|---:|---:|---|---:|
| S16 | −0.197% | 0.310× | ETTh2 H96 | +0.0008% |
| S8 | +0.006% | 0.513× | ETTh2 H96 | +0.6474% |

두 구성 모두 `r ≤ +1%`인 쌍은 11/12다. 등록 efficiency criterion을 충족한다. 통계적 equivalence나 정확도 개선이 입증됐다는 표현은 피한다.

energy는 syops 기반 추정치다. attention 행렬곱과 일부 state 연산 비용이 빠져 있으며, 기준 energy 평균에서 H720이 차지하는 비중도 F 79.15%, D 78.83%다. 실제 장치 전력이나 latency 절감으로 확대하지 않는다.

### P2-2. overlap과 token 수의 기준점을 명시

**근거** — 등록 4–14·49–61·164행, 요약 7–15행.

초안 1·2·6의 결론은 맞다. 다만 사용자가 처음 요청한 조합이 실제로 시험됐다는 인상을 주지 않도록 다음 표의 구분을 유지해야 한다.

| 구성 | Token | 명목 overlap | P8 / S4 대비 token |
|---|---:|---:|---:|
| P8 / S4 | 24 | 50% | 기준 |
| P32 / S16 | 6 | 50% | −18 |
| P32 / S8 | 10 | 75% | −14 |
| P32 / S4 | 18 | 87.5% | −6 |
| P32 / S2 | 34 | 93.75% | +10 |
| P32 / S1 | 66 | 96.875% | +42 |

효율을 충족한 두 구성은 기준보다 token이 적다. 기준보다 token이 많은 두 구성은 overlap도 커졌으며, **energy와 accuracy margin 양쪽에서 bar를 통과하지 못했다.**

입력 96과 현재 padding 규칙에서는 patch 확대, overlap 축소, token 증가를 동시에 달성할 수 없다. 입력을 늘리는 해석은 별도의 사용자 결정 사항으로 남긴 초안 6이 적절하다.

### P2-3. 칸별 예외를 함께 보고

**근거** — 등록 78행, 요약 51–70·90–97행.

전체 비교 결과만 기술하면 다음 세 가지 칸별 결과가 가려진다.

| 비교 | Cell | R | 낮은 쌍 | 칸별 판독 |
|---|---|---:|---:|---|
| T1 S4 | ETTh2 H96 | +2.304% | 0/3 | worse |
| SY F | ETTh2 H96 | −1.297% | 3/3 | better |
| SY D | ETTh2 H720 | −1.515% | 3/3 | better |

칸별 bar 통과는 T1 S16의 두 H720 칸과 SY F ETTh2 H96, SY D ETTh2 H720·ETTm2 H720에서 관찰된다.

**수정안** — 위 결과를 report-only로 병기한다. 특정 dataset이나 horizon에 맞춘 후속 탐색의 근거로 사용하지 않는다. 등록 9절의 후속 조건은 전체 비교에 적용된다.

### P2-4. SY의 우호적인 방향과 판정 미달 사유를 함께 제시

**근거** — 요약 76–82행, JSON 2234–2254·2277–2297행.

| SY | R | 낮은 쌍 | MSE margin | MAE margin | Energy |
|---|---:|---:|---:|---:|---:|
| F | −0.5571% | 11/12 | +0.001599 | +0.000625 | 1.005× |
| D | −0.6211% | 10/12 | +0.002367 | +0.000865 | 1.008× |

두 model 모두 낮은 쌍 수 조건과 MSE margin, energy 조건을 충족했다. `better`에 필요한 R의 크기와 bar에 필요한 MAE margin이 부족했다.

같은 12개 키에서 F와 D 양쪽 모두 MSE가 낮았던 경우도 9쌍이다.

**수정안** — “두 model에서 개선 방향이 다수의 쌍에 나타났으나 등록된 효과 크기 및 채택 기준을 충족하지 못했다”라고 적는다. `no basis`는 현재 recipe에 채택할 등록 근거가 없다는 뜻으로 한정한다.

### P2-5. 해석의 한계를 결과 기록에 명시

**근거** — 등록 12–17·35–36·62–69·163–172행.

다음 단서들은 결과 기록에 포함하는 것이 좋다.

- ETTh2·ETTm2, H96·H720과 입력 96에 한정한 결과다.
- 각 dataset에서 같은 test split을 재사용했다. 세 seed는 학습 변동성을 반영하며 독립 데이터에 대한 불확실성을 측정하지 않는다.
- 여러 stride와 비교를 선별했고 다중 비교 보정은 하지 않았다.
- head dropout 0.1은 과거 test 점수를 참고해 선택한 이력이 있다.
- 저장 기준 행은 서로 다른 실행 batch와 네 개의 training SHA에서 왔다. 이는 mini-batch size가 달랐다는 의미가 아니다.
- 재현 gate는 ETTh2 H96 seed 42의 세 경로에 한정된다.
- validation loader의 shuffle과 batch별 L1 단순 평균, test 기반 후보 자격 결정의 한계가 있다. 이번에는 후보가 없어 validation naming이 작동하지 않았다.
- T2의 F와 D는 query 경로도 다르다. Neocortex만의 효과를 분리할 수 없다.
- SY는 SpikF에서 step-wise L1 loss만 가져온 실험이다. decoder와 전체 training recipe의 검증 범위까지 확대할 수 없다.

특히 등록 172행의 neuronal history 이용, heterogeneous decay의 기여, 물리적 기억 범위의 효과, membrane query 우월성, SY에 의한 기억 강화, energy 선형성에 관한 주장은 이번 자료로 뒷받침되지 않는다.

### P2-6. 판정기 보류 문구의 잠재적 결함

**근거** — 등록 90–95행, 판정기 763–773·790–822·846–857·1044–1051행, `code/test_summarize_qa18.py:724–744`.

읽기 전용 메모리 내 합성 입력으로 다음 경우를 재현했다.

- 12쌍 모두 B의 MSE·MAE가 0.300000·0.300000
- A가 0.294000·0.299000
- energy 동일

이 경우 `better`는 안정적이지만 margin·bar·eligible은 반올림 보류 대상이다. 판정기의 내부 후보 상태는 정확히 보류된다. 그런데 최종 label에는 `candidacy withheld`와 `not an adoption candidate there`가 동시에 출력된다.

또한 표에는 뒤집힐 수 있는 두 값이 나타나지만 일부 최종 label에는 보류 사유만 나타난다.

**수정안** — 향후 판정기에서 `withheld` 상태와 `not eligible` 상태를 분기하고, 등록 94행에 맞춰 최종 label에도 가능한 두 값을 표시한다. 해당 합성 사례를 회귀시험에 추가한다.

**이번 qa18에는 영향이 없다.** 실제로 보류된 label은 하나도 없다.

### P2-7. fail-closed 검사에 남아 있는 두 공백

**근거** — 등록 97–101행, 판정기 481–528행.

메모리 내 가상 CSV를 이용한 검사에서 다음 입력이 `log_checks(full=True)`를 통과했다.

1. last CSV에서 `syn_energy_uJ` 열이 누락된 경우
2. 최선 위치 이외의 `val_inner.csv` validation loss에 `nan`이 들어간 경우

첫 번째는 505행이 CSV에 존재하는 열만 비교하기 때문이다. 두 번째는 524–527행의 최솟값 검사가 모든 validation 값의 유한성을 요구하지 않기 때문이다.

**수정안** — best·last CSV의 필수 열 집합을 검사하고 모든 validation loss에 유한성 검사를 추가한다.

실제 qa18에서 이런 결함이 발생했다는 증거는 없다. 다만 원본 run 폴더를 직접 열 수 없었으므로 이 두 경우의 실제 발생 여부까지 독립적으로 배제하지는 못했다.

### P2-8. 독립 재계산 스크립트의 자동 대조 범위를 정확히 기술

**근거** — `recompute_qa18.py:54–70,89–113`, 판정기 1011–1038행.

제공된 재계산 스크립트의 수치는 맞는다. 그러나 마지막 자동 검사는 JSON을 읽은 후 실제 비교에 사용하지 않고, 두 자리로 반올림된 R 문자열이 summary 어디에든 존재하는지만 확인한다.

또한 등록 판정기는 validation ratio를 T1에 대해서만 명시적으로 출력하고, 상세 per-cell 표는 T1과 SY F·D에 한정한다. 재계산표의 모든 비교에 표시된 efficiency와 validation ratio는 일부가 추가 계산이다.

**수정안** — 자동 검증 범위와 수동 대조 범위를 구분해 기록한다. 향후에는 comparison key별 JSON 필드 대조를 사용한다. 이번 감사에서는 별도로 해당 대조를 수행했다.

---

## P3 — 표현

### P3-1. Spearman은 다섯 구성의 기술통계로 한정

**근거** — 요약 11–15·36행, 등록 96·164행.

T1 Spearman +0.90은 맞다. 다만 validation-best에서 S4의 +0.526%가 S2의 +0.209%보다 높으므로 단조 증가하지 않는다.

> 다섯 P32 구성에서 token 수와 T1 R 사이에 양의 순위 상관이 관찰됐다(Spearman ρ = +0.90, n = 5 configurations).

flat head 크기, overlap, sequence 길이, 원 sample 기준 branch 반감기, padding 비율이 함께 바뀐다.

### P3-2. 반올림으로 문턱을 넘은 것처럼 보이는 숫자는 자릿수 확대

**근거** — 요약 25·93행, JSON 1262–1279·2432–2443행.

- T3 S1의 R은 표시상 +0.50%이나 실제 +0.501802%다.
- SY F ETTm2 H720의 margin은 표시상 `+0.0010 / +0.0010`이나 실제 `+0.000963 / +0.001031`이다.

두 경우 모두 판정기 계산은 정확하다. 경계로 오인할 수 있는 수치에 여섯 자리 이상을 표시한다.

### P3-3. 예상 15/15의 의미를 좁혀 쓴다

**근거** — 등록 15–16·103–114행, 요약 99–117행.

등록 채점 규칙으로 **15/15, excluded 0**이 맞다. 다만 기존 patch grid, qa17, SpikF Table 8, 일부 smoke 결과를 참고했고, 여러 예상 ID가 논리적으로 중복된다. 예컨대 P6은 P1–P5와, P8은 P7과, P14는 P12–P13과 관련된다.

> 등록한 15개 예상 항목이 모두 충족됐다. 기존 결과와 일부 smoke 점수를 참고해 작성한 비맹검 예상이며, 항목 간 중복이 있다.

독립적인 15회 예측 성공이나 연구 가설의 검증으로 해석하지 않는다.

---

## 독립 재계산 대조 결과

### 1. T1 · T2 · T3

각 칸은 `R % (MSE가 낮은 쌍 수/12)`다. raw 인쇄값에서 직접 계산했다.

| Stride | Token | T1 F32−F8 | T2 F32−D32 | T3 D32−D8 | T1 Energy | T3 Energy |
|---|---:|---:|---:|---:|---:|---:|
| S16 | 6 | −0.197 (8/12) | +0.110 (7/12) | −0.018 (6/12) | 0.310× | 0.300× |
| S8 | 10 | +0.006 (8/12) | +0.163 (7/12) | +0.130 (6/12) | 0.513× | 0.493× |
| S4 | 18 | +0.526 (8/12) | +0.586 (7/12) | +0.234 (6/12) | 0.917× | 0.880× |
| S2 | 34 | +0.209 (5/12) | −0.031 (6/12) | +0.521 (3/12) | 1.722× | 1.649× |
| S1 | 66 | +0.919 (6/12) | +0.702 (5/12) | +0.502 (5/12) | 3.340× | 3.181× |

15개 비교 모두 `no clear difference`, `bar below`다. T1과 T3에서 각각 S16·S8만 efficiency criterion을 충족한다. 요약 11–25행과 일치한다.

T1 validation ratio는 stride 순서대로 +0.185%, −0.113%, −0.080%, +0.064%, +0.419%다. T1·T2 Spearman은 각각 +0.90·+0.40이다. F의 `rho_neo` 평균은 0.006287, 0.019049, 0.040319, 0.078664, 0.126830이다. 요약 35–37행 및 JSON 1641–1647·2148–2188행과 일치한다.

### 2. 별도 보고 행

| 비교 | R | 낮은 쌍 | Energy |
|---|---:|---:|---:|
| F32/S32 − F8 | +0.121% | 4/12 | 0.208× |
| F32/S32 − D32/S32 | +0.078% | 6/12 | 1.031× |
| F8 − D8 | +0.291% | 5/12 | 0.997× |
| F32/S16 − F32/S32 | −0.314% | 10/12 | 1.491× |
| F32/S8 − F32/S32 | −0.111% | 7/12 | 2.464× |
| F32/S4 − F32/S32 | +0.405% | 6/12 | 4.407× |
| F32/S2 − F32/S32 | +0.092% | 5/12 | 8.274× |
| F32/S1 − F32/S32 | +0.795% | 6/12 | 16.050× |
| SY F8y − D8y | +0.349% | 5/12 | 0.993× |

모두 `no clear difference`, `bar below`다. 요약 26–33·78행과 일치한다.

### 3. 반올림·recipe 실패·결정 표

등록 73–101행에 따라 raw의 소수 여섯 자리 값에 ±0.0000005를 적용하고, metric과 energy 방향을 독립적으로 움직여 유리수 연산으로 다시 계산했다.

| 점검 | 결과 |
|---|---|
| 전체 비교 26개 | 일치 |
| 판정기가 공개한 칸별 비교 28개 | 일치 |
| 54개 비교 × 4모서리 | 216개 중 label flip 0 |
| 추가로 계산한 나머지 76개 칸 | 반올림 flip 0 |
| collapsed / possibly collapsed | 0 / 0 |
| T1 better / bar 통과 | 0 / 0 |
| 채택 후보 / 이름이 정해진 후보 | 0 / 0 |
| SY F / D | 모두 `no basis` |
| 등록 후속 조건 | 충족 없음 |
| 예상 채점 | 15/15, 제외 0 |

MEAN0에 가장 가까운 경우도 두 지표 중 더 큰 상대오차의 최소 가능값이 약 4.40175%다. 등록 기준 0.1%에서 충분히 떨어져 있다. 해당 run은 `raw/flif-v1-ett-qa18pstr.raw.txt:14`다.

판정기 675–704·716–731·743–824·852–866·992–1035행을 검토한 결과, 실제 데이터에서 양쪽 arm의 실패 전파, label별 보류, energy 초과 예외, 후보 자격, 공통 F8 분모를 고려한 validation 순위 경계, SY 우선순위 적용은 등록 규칙과 일치한다.

후보가 없으므로 validation 순위에 따른 실제 naming은 발생하지 않았다. 기본값 유지와 후속 없음은 JSON 2189–2215·2549–2554행에 정확히 기록돼 있다.

---

## Last-epoch 민감도 권장 기록문

등록 결과와 분리된 별도 소절에 다음과 같이 적는 것을 권한다.

> **Post-hoc checkpoint sensitivity analysis.** 등록 판정은 validation-best checkpoint의 test MSE에 근거한다. 각 run의 마지막 checkpoint로 동일한 12쌍을 다시 비교했을 때, F의 P32 구성은 S16·S8·S4·S2·S1 순으로 R이 −0.421%, +0.130%, +1.182%, +3.562%, +5.963%였다. S2와 S1에서 MSE가 낮은 쌍은 각각 1/12와 0/12였다.
>
> Step-wise L1 loss를 사용한 F는 마지막 checkpoint에서 12쌍 모두 기준보다 낮은 test MSE를 보였고 R은 −1.080%였다. 이는 등록된 MSE 효과 크기와 낮은 쌍 수의 수치 문턱을 모두 충족하는 관찰이다. D는 −0.729%, 10/12였다. 각 run은 동일한 early stopping 규칙을 사용했으나 종료 epoch가 서로 다른 쌍은 F에서 6/12, D에서 5/12였다. 따라서 이 분석은 checkpoint 선택에 대한 민감도로 한정하며, validation-best 결과에 근거한 등록 판정과 채택·후속 결정을 유지한다.

이렇게 기록하면 SY F의 유리한 관찰을 충분히 공개하면서 사후 분석의 지위를 분명히 할 수 있다.

추가로 validation-best interaction은 **+0.0640%p**, last-epoch interaction을 별도로 계산하면 **−0.3510%p**다. 둘 다 기술통계이며 model별 효과 차이를 확정할 근거로 사용하지 않는다.

---

## 사용자 항목별 영어 문장

### 항목 1 — SpikF temporal synchronization

**사용 가능**

> Step-wise L1 supervision yielded lower test MSE in 11 of 12 paired runs for pop LIF and 10 of 12 for Spikformer(DE), but neither model met the preregistered improvement or adoption criteria.

**사용 불가**

> Temporal synchronization consistently improves forecasting accuracy by strengthening Neocortical memory.

### 항목 3 — P32 stride sweep

**사용 가능**

> At a fixed input length of 96, none of the five P32 stride configurations met the adoption criteria, while S16 and S8 satisfied the prespecified efficiency criterion at 0.310× and 0.513× the estimated synaptic energy of P8/S4, respectively.

**사용 불가**

> Increasing token count while reducing patch overlap improves forecasting accuracy through more effective neuronal memory utilization.

---

## 확인한 것

- 등록 사본이 `8633c526a:docs/MODI_PROJECT_LOG.md` 27158행부터의 등록 내용과 일치한다. 등록 tag, 부모 commit `9565bfd18`, 판정기·시험 코드, 예상 원문의 SHA256도 확인했다.
- 로컬 ETTh2·ETTm2 CSV의 SHA256이 등록값과 일치한다.
- raw 전체 213행의 형식과 중복 key를 검사했다. 저장 suite의 비대상 ETTh1·ETTm1 18행을 제외한 195행이 감사 대상이다.
- PS 120행, SY 24행, gate 3행, 저장 48행의 선택과 seed 대응을 확인했다. 저장 4개 raw는 등록 commit과 byte 단위로 일치하고 16개 등록 hash도 모두 일치한다.
- S16은 `patch=32`, `stride` 부재인 24행이다. `classification/config.py:104,229–233`, `classification/model.py:692–715`, `forecasting/scripts/qa18_driver.sh:32`에서 기본 stride 16과 무관한 `stride 9`를 확인했다.
- D8 H96은 `raw/flif-v1-ett-qa17p32.raw.txt:4–5,7,15–16,24`의 patch 없는 6행이다.
- 새 147행의 manifest 대응, 폴더명, parameter 수, test 크기, 종료 epoch·step, JSON에 수록된 full-precision 값과 raw 반올림 일치를 확인했다.
- gate 세 행은 허용된 세 필드를 제외하고 저장 행과 각각 34·34·36개 필드가 일치한다. `pool_log_excerpt.txt:3–15`의 실행 기록과도 맞는다.
- 접근 가능한 기존 저장 18행의 best·last CSV와 `best_epoch.txt`를 직접 대조했다.
- 독립 계산 후 등록 판정기의 계산 함수를 메모리에서 다시 실행해 artifact 관련 필드를 제외한 결정 JSON 및 제공된 JSON으로부터 생성한 전체 Markdown의 일치를 확인했다.
- 파일 생성·수정, `ASSESMENT.md` append, 모델 학습은 수행하지 않았다.

## 확인하지 못한 것

- 현재 감사 환경에서 `/dev/shm/.../wt-qa18` 및 `wt-qa17` 원본 run 폴더에 접근할 수 없었다. 이에 따라 새 147행과 qa17 저장 30행의 실제 `config.pt`, checkpoint 내용·hash, 원본 CSV·`full_precision.json`·`val_inner.csv`·`logargs.txt` 전체를 독립 재검증하지 못했다. 당시 판정기 검사 통과 기록과 현재 보존된 JSON을 확인한 범위다.
- 파일 생성이 필요한 등록 시험 전체의 재실행은 하지 않았다.
- 예상 작성자가 15:45 이전에 실제로 확인한 smoke 점수의 범위는 독립 검증할 수 없다.
- 실제 hardware energy, 독립 test split 일반화, 5-seed 확인, memoryless·동일 τ·물리 시간 정렬 대조, 입력 길이 확대 실험은 확인되지 않았다. 등록 범위에서도 해당 후속 실험은 not run이다.

**최종 권고** — 초안 1·3·5·6의 핵심 결론은 유지한다. 초안 2의 인과 표현과 분모를 고치고, 초안 4의 last-epoch 결과를 별도 민감도 분석으로 충분히 공개한다. 등록 판정을 변경하거나 새로운 학습을 시작할 근거는 없다.