# 판정 — 수정 후 사용

**P1 0개 / P2 6개 / P3 4개**

등록 판정과 주요 수치는 유지한다. **H1 no clear difference, H2 worse, H3 no clear difference, contribution ① 비용 label supported, 사전 예상 7/8** 모두 독립 재계산과 일치한다. 재실행은 등록 실패 규칙을 충족했다. 본실험 재실행이나 등록 판정 변경이 필요한 오류는 발견하지 못했다.

수정할 핵심은 재계산의 독립성에 관한 공개, test 평가 절차의 정확한 설명, H2의 효과 크기가 일부 seed에 집중된 사실, H3의 해석 범위다.

감사는 읽기 전용으로 수행했다. `NSMT/docs/ASSESMENT.md`를 포함해 어떤 파일도 수정하지 않았다.

---

## 1. P1 — 결론을 바꾸는 오류

**없음.**

등록 §5의 정답 수 기반 판정, 양방향 adoption bar, energy rounding corner, MAC 검사, K_ms activity, 비용 label을 독립적으로 계산했다. 세 비교와 보고 전용 12행의 seed별 정답 수 차이가 모두 `decision.json`과 일치한다.

다만 원본 `/dev/shm/claude_scratch_29521dc8/`은 현재 감사 환경에서 보이지 않는다. 따라서 실제 `.pt`·`.pth` 파일의 재해시와 checkpoint 재추론은 독립적으로 수행하지 못했다. 아래 무결성 판단은 Git 기록, 실행 log, 복사된 산출물, 상호 일치하는 hash 기록까지의 확인에 근거한다.

## 2. P2 — 문장·공개 수정 필요

### P2-1. 독립 재계산과 사후 JSON 대조의 작성·열람 순서를 정확히 공개해야 한다

**근거**

- `recompute/compare_qa32.py:1–7,114–121`
- `recompute/recompute_qa32.py:20–34,138–158`
- `recompute/compare_qa32_out.txt:1–4`
- 프로젝트 transcript `29521dc8-0b33-46a4-a392-cfde9e653c36.jsonl`의 158752–158811, 158940–158991, 159074–159125행.

transcript에서 확인한 순서는 다음과 같다. 시각은 KST다.

| 시각 | 작업 |
|---|---|
| 05:46:02 | 등록 §4–5 열람 |
| 05:46:09 | 저장 raw 형식 열람 |
| 05:46:44 | 독립 recompute script 작성 |
| 05:47:03–11 | 저장 행을 재명명한 시험 자료로 검사, 정답 수 복원 허용 오차 수정 |
| 06:55:18 | 공식 judge 완료 |
| 06:55:36 | `summary.md` 열람 |
| 06:55:50 | 실제 raw로 recompute 첫 실행 |
| 06:56:09 | `diag.csv`·`neuron_energy.csv` 경로 두 줄 수정, 재실행 |
| 06:57:01 | `decision.json`의 H1, verdicts, cost, activity, 일부 보고 행·cell, attention 비의 **실제 값** 출력 |
| 06:57:28 | `compare_qa32.py` 작성 |
| 06:57:43 | 145개 대조 완료 |

따라서 독립 계산 **로직을 결과 전에 작성했다**는 설명은 맞다. 실제 결과에 대한 계산은 judge summary를 열람한 뒤 실행했다. 또한 compare script 상단의 `field names only`는 transcript와 맞지 않는다.

결과 전 허용 오차 수정도 확인했다. 초기 `1/2000` 정답 수 오차를 6자리 accuracy에 맞는 `2264/(2×10⁶)`으로 고쳤다. 타당한 수정이며 결과 후 변경은 공개한 경로 두 줄뿐이다.

145개 일치도 재현했다. 다만 다음 범위를 구분해야 한다.

- `compare_qa32.py:114–120`은 judge가 제공한 attention 평균으로 비의 산술을 확인한다.
- `compare_qa32_out.txt:3–4`의 NPZ 대조는 별도 명령의 출력을 추가한 것이다. compare script 자체에는 NPZ 계산이 없다.
- NPZ 재계산도 처음에는 key 추정 오류로 `IndexError`가 났고, 실제 `P`, `Y`를 확인한 뒤 성공했다.

**수정안**

> 독립 재계산 로직은 본실험 결과 전에 등록 §4–5와 저장 raw 형식을 보고 작성했다. 저장 행을 이용한 사전 시험에서 정답 수 복원 허용 오차를 수정했다. 공식 summary 열람 후 실제 raw로 실행했고, 첫 실행의 진단 파일 경로 오류 두 줄을 수정했다. 이후 decision.json의 구조와 일부 실제 값을 확인한 뒤 작성한 대조 script에서 145개 값이 일치했다. NPZ 정답 수는 별도 명령으로 확인했다.

독립 재계산의 가치는 유지된다. 공개 범위를 정확하게 적으면 된다.

### P2-2. 첫 실행의 지표 열람과 Python 실행 옵션을 구분해야 한다

**근거**

- `prereg_and_rerun_entries_qa32.md:14,236–238,278–297`
- `log/first_attempt_stopped/flif-v1-qa32-pool.log:6–10`
- `code/scripts_qa32_driver.sh:97–106,145–150,174–176,187–193`
- `code/scripts_run_shd_qa30.sh.full:72–81`
- transcript 158634–158635, 158688–158705행.

첫 실행은 gate 학습 rc 0 뒤 `.pyc` 때문에 STOP했다. 본실험은 시작되지 않았다. 다만 STOP 후 gate RESULT의 accuracy 0.339664와 syn energy 213.540386 µJ 등이 실제로 출력·열람됐다. 등록 후속 항목 297행에도 적혀 있다.

따라서 **“지표를 열지 않았다”는 표현은 본실험 K_m·K_ms 지표로 한정**해야 한다.

또한 등록 요약의 `실행은 python -I -B`는 실제 학습 호출에 해당하지 않는다.

| 실행 경로 | 실제 옵션 |
|---|---|
| 학습 | `$PY ./train_shd_qa30.py` |
| precheck·gate judge·최종 judge | `$PY -I -B ...` |
| runner의 CSV 파싱 | `$PY -I -` |
| 재실행 학습의 bytecode 억제 | `PYTHONDONTWRITEBYTECODE=1` |

환경 변수는 bytecode 쓰기를 억제한다. 확인한 학습 code에는 이를 읽어 계산을 바꾸는 분기가 없다. 첫 gate와 재실행 gate는 `dir`을 제외한 **37개 field 전부 동일**했다. 등록 smoke와는 지정한 35개 field가 동일했다.

따라서 계산 변경의 징후는 없다. 다만 `PYTHONDONTWRITEBYTECODE=1`이 `-I`의 환경·import 격리까지 제공하지는 않는다.

**수정안**

> 첫 시도에서는 gate 학습 완료 뒤 `.pyc` 검사로 STOP했다. STOP 후 gate RESULT를 확인했으며 본실험은 시작되지 않았다. 학습 runner는 두 시도 모두 `-I -B` 없이 실행했다. 재실행에는 bytecode 생성을 막는 환경 변수만 추가했다. 첫 gate 행은 공식 판정에서 제외했다.

### P2-3. 공식 test의 성능 평가 횟수와 실제 forward 순회를 구분하고, 사전 test 사용을 함께 공개해야 한다

**근거**

- 등록문 100, 212–217행.
- 등록 tag의 `train_shd_qa30.py:295–308,441–460`.
- 등록 tag의 `rhythm_eval.py:31–44,85–105`.
- 설치된 `syops/engine.py:42–69`.
- `../BQ/checks/check_qa32_build_postBQ.out:53–60`.

등록문 214행의 “본실험의 성능 · syops · attention 측정도 같은 test 순회를 쓴다”는 문구는 실제 code와 다르다.

선택된 checkpoint 하나에서 다음 세 순회가 실행된다.

1. `predict()`로 accuracy·macro-F1·발화·확률을 계산한다.
2. `get_model_complexity_info()`가 test dataloader를 다시 순회해 syops를 계산한다.
3. `attention_ops()`가 test dataloader를 다시 순회해 attention 곱을 계산한다.

공식 성능 산출은 한 번이라는 설명을 유지할 수 있다. 동일한 test set을 세 번 forward한 사실도 적어야 한다. 이 과정에서 test 성능을 이용해 checkpoint를 다시 선택했다는 증거는 없다.

추가로 등록 전 1-epoch smoke가 공식 test 전체를 평가했고, b10이 smoke checkpoint로 다시 추론했다. 등록 §10의 공개를 결과 항목에서도 인용하는 것이 적절하다.

**수정안**

> 선택한 checkpoint로 공식 test accuracy를 한 번 산출했다. 발화는 이때 기록하고 syops와 attention 곱은 같은 test set을 각각 별도로 순회해 계산했다. 등록 전 smoke와 구현 검증에서도 공식 test를 사용했다. 해당 weight는 본실험 학습에 사용하지 않았다.

### P2-4. `supported`의 근거 강도를 비용 방향과 정확도 해석으로 나누는 편이 정확하다

**근거**

- 등록문 50–53, 119–129, 138–146, 162–165행.
- `decision.json:34–64,138–167`.
- `summary.md:7,13,17,54–56,64–67`.

초안의 경계는 타당하다. 다만 “두 다리가 모두 얇다”는 평가는 비용 측정의 확실성과 contribution에 대한 해석 강도를 섞는다.

독립 계산 결과는 다음과 같다.

| 항목 | 값 |
|---|---:|
| F 평균 synaptic energy | 216.2535862 µJ |
| K_m 평균 synaptic energy | 221.6931892 µJ |
| 차이 | 5.4396030 µJ |
| F의 상대 절감률 | 2.4536627% |
| F가 저렴한 seed | 5/5 |
| K_m MAC-only | 216.60756 µJ |
| K_m MAC-only − F 전체 syn 평균 | +0.3539738 µJ |

등록된 syops 비용 모델 안에서 F가 저렴하다는 방향은 견고하다. MAC 분류만으로도 그 방향이 결정된다. 반면 절감률의 크기와 contribution ①의 정확도 보전 근거는 별도로 평가해야 한다.

특히 H1에서는 F가 평균 1.334 %p 낮고 K_m이 reverse adoption bar B를 통과했다. `supported`가 정확도 보전을 입증하지 못하는 이유가 여기에 있다.

**“관측 평균은 K_m이 높았다”를 넣는 것은 §7과 충돌하지 않는다.** 등록 목적과 BQ P2-2의 취지에도 맞는다. EN 초안에도 `verdict no clear difference`, `reading reverse bar only`를 명시하면 등록 문장 요구에 더 충실하다.

**권장 표현**

> 등록 비용 label은 supported다. 이 비용 모델에서 F의 낮은 synaptic energy는 일관되고 상당 부분 구조로 설명된다. 절감 폭은 2.45%이며, 관측 평균 accuracy는 K_m이 1.33 %p 높았다. 따라서 F의 key 배치를 정확도 보전이나 학습된 효율의 근거로 해석하기에는 제한이 있다.

### P2-5. H2의 평균 차이 역시 seed 123·1024에 집중됐다

**근거**

- `raw/shd_qa32_raw.txt:1–10`.
- `decision.json:65–95`.
- `recompute/recompute_qa32_out.txt:8`.
- `summary.md:8,14,45–46`.

초안에서 가장 중요한 추가 공개 사항이다.

| seed | K_m − K_ms 정답 수 | accuracy 차이 |
|---|---:|---:|
| 42 | −15 | −0.663 %p |
| 7 | +14 | +0.618 %p |
| 2026 | −6 | −0.265 %p |
| 123 | −62 | −2.739 %p |
| 1024 | −94 | −4.152 %p |
| 합계 | **−163** | 평균 **−1.440 %p** |

두 seed의 합계는 −156개로 전체 순차이의 **95.7%**다. 나머지 세 seed의 합은 −7개다.

등록 판정 `worse`와 H2 `reversed`는 유효하다. 그러나 “4/5에서 높았다”와 함께 효과 크기의 집중도 적어야 한다. 특히 H3에서 두 seed의 영향을 지적하면서 H2에서는 생략하면 해석이 비대칭적이다.

보고 전용 unseen speakers 4/5에서는 H2가 −1.261 %p, 2/3이다. 전체 test의 1/4과 승패가 다르다. 이 역시 함께 보고할 가치가 있다.

H2 문장의 LIF 해석은 등록 금지를 지킨다. 다만 다음 두 가지를 명확히 하자.

- “같은 전류”는 **동일한 방식으로 생성한 membrane key current**를 뜻한다. 따로 학습한 두 모델이 같은 수치의 전류를 갖는다고 주장할 수 없다.
- K_ms가 높다고 서술하면서 −1.44를 쓸 때는 `K_m − K_ms` 방향을 반드시 명시한다. 또는 K_ms의 우위를 +1.44로 쓴다.

### P2-6. H3의 seed 집중은 기술할 수 있지만 F의 조기 checkpoint 선택을 원인으로 확정할 수 없다

**근거**

- 등록문 64–70, 165, 243–249행.
- `raw/stored_flif-v1-shd-qa30_raw.txt:7,11,17,22,28`.
- `summary.md:9,15,54–56`.
- `decision.json:96–126,543`.

H3의 독립 분해는 다음과 같다.

| seed 묶음 | F − K_ms 정답 수 합 | 전체 5-seed 평균에 대한 기여 |
|---|---:|---:|
| 123·1024 | −446 | −3.940 %p |
| 42·7·2026 | +132 | +1.166 %p |
| 전체 | −314 | −2.774 %p |

따라서 두 seed에서 평균 차이 대부분이 나왔다는 설명은 허용된다. 더 정확하게는 나머지 세 seed의 양의 합이 두 seed의 음의 합을 일부 상쇄했다.

다만 seed 1024는 F가 74.91%로 낮은 동시에 K_ms가 87.41%로 가장 높은 seed다. 차이를 F의 낮은 성능만으로 설명하면 과도하다.

또한 speaker 9 한 명의 validation이라는 사실은 확인된다. “checkpoint 선택 잡음이 크다”는 크기를 직접 측정하지 않았다. **“선택 변동에 민감할 수 있다”**로 낮추는 것이 적절하다. F의 epoch 19·13과 낮은 test accuracy의 인과관계도 확인되지 않았다.

H3 독립 문장에는 §7에 따라 같은 parameter 수·초기값과 별도 학습을 추가해야 한다. judge의 `reference_label` 자체도 이 문구를 생략했다.

---

## 3. P3 — 사소한 오류·검증 범위

### P3-1. 첫 smoke 명령 시각 04:28:19는 실제 smoke 학습 명령이 아니다

**근거** `../BQ/prereg_draft.md:27–36`, 등록문 45, 176–198, 215행, 프로젝트의 `subagents/agent-aea4911eff6d56470.jsonl:47,67,119,134`.

| KST | 확인한 작업 |
|---|---|
| 04:25:54 | P1–P8 원문을 포함한 최초 Write |
| 04:28:19 | fake Python으로 runner argv 기록 |
| 04:30:55 | 첫 smoke 학습 시도, 실행 위치 오류 |
| 04:31:26 | 실제 smoke 재실행 |

예상 원문 8개가 등록문과 일치한다. smoke 전 작성이라는 결론은 유지된다.

### P3-2. 초안 요약의 보고 전용 두 행과 보조 지표가 빠졌다

**근거** `prompt_results_BT.md:25`, `summary.md:26–48`.

빠진 비교는 다음 두 개다.

- K_m − Q1 **−0.592 %p, 2/3**, energy 0.9005×.
- K_m − S **+9.664 %p, 5/0**, energy 1.0234×.

K_m − Q0와 K_m − Q1은 평균이 같지만 승패가 다르다. Q0와 Q1의 정답 수 합은 같고 seed별 분포는 다르기 때문이다.

K_ms와 Q2·L을 함의에 쓰는 것은 보고 전용임을 유지하면 적절하다. “비슷하다”보다 관측 차이를 직접 쓰는 편이 명확하다. 특히 K_ms − Q2의 seed별 범위가 −5.65~+4.02 %p여서 평균 근접성을 성능 동등성으로 읽을 수 없다.

### P3-3. 비용 label의 비실현 분기에 등록 문구와 차이가 있다

**근거** 등록문 123–129행, `code/summarize_qa32_shd.py:982–1051,1130–1145`, `recompute/recompute_qa32.py:124–136`.

현재 `supported` 출력에는 평균, 승패, verdict, reading, reverse bar B, 동등성·비열등성·유의성 부정 문구가 모두 있다. 다만 code에는 다음 차이가 있다.

- `not supported`와 `withheld` 분기에는 해당 부정 문구가 없다. §5의 “항상”과 일치하지 않는다.
- `supported` 문장은 `gap`을 본문과 대괄호 안에서 두 번 출력한다.
- H1 `worse`와 MAC 불일치가 동시에 발생하면 judge는 `not supported (accuracy)`를 우선하고 coordinator 재계산은 `withheld (MAC count)`를 우선한다. 등록문은 이 중첩 상황의 우선순위를 명시하지 않았다.
- `compare_qa32.py:44–45`는 bar 결과가 `pass`가 아니면 모두 `below`로 변환하므로 가상 `withheld` 사례를 정확히 대조하지 못한다.

이번 결과에는 해당되는 분기가 없다. 향후 judge와 독립 대조기를 정비할 때 반영하면 된다.

### P3-4. fail-closed 검사의 실제 범위를 명시해야 한다

**근거** `code/summarize_qa32_shd.py:165–173,454–506,567–581,724–848,851–889`, `code/check_qa32_build.py:338–348,396–407`.

| 검사 | 보증 범위와 남는 한계 |
|---|---|
| Gate artifact | config의 `date`, `best_val_acc` 값을 본실험처럼 대조하지 않는다. gate NPZ와 speaker 결과는 hash 대상이며 gate 함수에서 의미를 재계산하지 않는다. |
| 본실험 checkpoint | signature·dtype·유한성·고정 buffer·hash를 검사한다. judge가 checkpoint로 확률을 다시 생성하지는 않는다. |
| 조건 식별 | F/K_m/K_ms의 state signature가 같다. 조건 식별은 config와 폴더, 실행 code 기록에 의존한다. |
| 보조 산출물 | `confusion_matrix.csv`, `model+info+per+layer.txt`는 12개 run hash 목록 밖이다. |
| 보조 숫자 | `best_log_0.csv`의 모든 loss·macro-F1 열과 모든 speaker별 지표를 judge가 독립 검산하지 않는다. |
| 초기값 | b2의 직접 tensor 비교는 seed 42다. 나머지 seed에서는 동일한 생성 경로와 RNG 사용에 근거한다. |

이 감사에서 복사된 confusion matrix, 전체 speaker별 accuracy, class별 F1, 진단 파일, 관련 layer 표를 추가 확인했고 수치 모순은 없었다. 다섯 seed 모두 초기 `diag.csv`의 공통 열이 F/K_m/K_ms 사이에서 일치했다.

실제 결과를 무효화하는 누락은 발견하지 못했다.

---

## 4. 수치 독립 재현

### 4.1 원자료 선택과 정답 수

등록문 98–115행을 기준으로 별도 parser와 `Fraction` 계산을 사용했다. judge나 coordinator 함수를 사용하지 않고 정답 수와 비교를 먼저 산출했다.

모든 행에서 SHD, `pe=0`, `epochs=epochs_run=50`, `n=2264`, 지정 seed와 SHA를 확인했다.

| 조건 | raw 행 번호, 등록 seed 순서 | 정답 수 | 평균 accuracy |
|---|---|---|---:|
| F | qa30 7/11/17/22/28 | 1894/1893/1915/1744/1696 | 80.75972% |
| K_m | qa32 9/2/10/1/8 | 1844/1946/1773/1845/1885 | 82.09364% |
| K_ms | qa32 7/3/5/4/6 | 1859/1932/1779/1907/1979 | 83.53357% |
| Q0 | qa31 13/6/2/14/1 | 1810/1895/1889/1899/1867 | 82.68551% |
| Q1 | qa31 5/4/15/3/7 | 1872/1876/1897/1851/1864 | 82.68551% |
| Q2 | qa31 11/9/8/12/10 | 1864/1914/1907/1916/1888 | 83.82509% |
| L | qa30 8/13/21/24/30 | 1936/1898/1845/1896/1897 | 83.67491% |
| D | qa30 1/6/14/19/27 | 1558/1659/1753/1723/1610 | 73.34806% |
| S | qa30 9/10/20/25/29 | 1617/1600/1671/1620/1691 | 72.42933% |

qa30의 나머지 M·P 행까지 포함해 저장 45행과 신규 10행의 조건·seed 중복 및 누락이 없다.

| 원자료 | SHA | SHA256 앞 12자리 |
|---|---|---|
| qa30 | `72a795f44` | `2da96542e1ea` |
| qa31 | `a35181d8b` | `4b4f4b18ca94` |
| qa32 | `396486b8c` | `eae1d2c99bfe` |

저장 행 파일은 등록 tag의 Git 파일 및 BQ 보관본과 byte 단위로 일치한다.

### 4.2 등록 비교와 판정

**근거** `decision.json:34–136`, `recompute/recompute_qa32_out.txt:4–10`.

| 비교 | seed별 정답 수 차이 | 평균 %p | +/− | verdict | bar A/B | reading |
|---|---|---:|---:|---|---|---|
| H1 F − K_m | +50/−53/+142/−101/−189 | −1.333922 | 2/3 | no clear difference | below/pass | reverse bar only |
| H2 K_m − K_ms | −15/+14/−6/−62/−94 | −1.439929 | 1/4 | worse | below/pass | reversed |
| H3 F − K_ms | +35/−39/+136/−163/−283 | −2.773852 | 2/3 | no clear difference | below/pass | reverse bar only |

정확한 평균은 각각 `−755/566`, `−815/566`, `−785/283` %p다.

세 비교 모두 평균 크기는 0.5 %p를 넘는다. H1과 H3은 음수 seed가 3개라 `worse`가 되지 않는다. H2만 음수 seed 4개를 충족한다. 세 비교 모두 반대 방향의 평균 및 energy 조건을 충족한다.

seed별로 H3 = H1 + H2가 정확히 성립한다.

### 4.3 Energy 비와 rounding corner

각 평균 energy에 ±0.0000005 µJ를 적용하고 분자와 분모를 반대 방향으로 움직여 계산했다.

| 비교 | A/B 하한 | A/B 중앙 | A/B 상한 | B/A 중앙 |
|---|---:|---:|---:|---:|
| H1 | 0.9754633690 | 0.9754633734 | 0.9754633779 | 1.0251538164 |
| H2 | 1.0000197159 | 1.0000197204 | 1.0000197249 | 0.9999802800 |
| H3 | 0.9754826055 | 0.9754826100 | 0.9754826144 | 1.0251336003 |

모든 bar의 energy 판정은 두 corner에서 유지된다. H1의 세 값은 모두 1보다 작다. 신규 10행의 MAC 표시값은 전부 `47.0886`이다.

**비용 label `supported`를 재현했다.**

`code/summarize_qa32_shd.py:893–959,982–1022,1130–1145`의 실제 판정 경로도 §5와 일치한다.

MAC 증가분은 등록 설명과 일치한다. `../BL/runs/F_seed42/model+info+per+layer.txt:25–26`과 `runs/...Km_seed42/model+info+per+layer.txt:25–26`에서 k_linear의 AC→MAC 변경과 k_bn의 102.4 K→25.6 K 변화를 확인했다.

### 4.4 보고 전용 12행

**근거** `decision.json:169–434`, `summary.md:26–37`, `recompute/recompute_qa32_out.txt:21–32`.

아래에는 등록대로 verdict·bar·reading을 부여하지 않는다.

| 비교 | seed별 정답 수 차이 | 평균 %p | +/− | syn A/B |
|---|---|---:|---:|---:|
| K_m − Q0 | +34/+51/−116/−54/+18 | −0.592 | 3/2 | 0.990645 |
| K_m − Q1 | −28/+70/−124/−6/+21 | −0.592 | 2/3 | 0.900524 |
| K_m − Q2 | −20/+32/−134/−71/−3 | −1.731 | 1/4 | 0.899827 |
| K_m − L | −92/+48/−72/−51/−12 | −1.581 | 1/4 | 1.024032 |
| K_m − D | +286/+287/+20/+122/+275 | +8.746 | 5/0 | 1.260595 |
| K_m − S | +227/+346/+102/+225/+194 | +9.664 | 5/0 | 1.023434 |
| K_ms − Q0 | +49/+37/−110/+8/+112 | +0.848 | 4/1 | 0.990625 |
| K_ms − Q1 | −13/+56/−118/+56/+115 | +0.848 | 3/2 | 0.900506 |
| K_ms − Q2 | −5/+18/−128/−9/+91 | −0.292 | 2/3 | 0.899809 |
| K_ms − L | −77/+34/−66/+11/+82 | −0.141 | 3/2 | 1.024012 |
| K_ms − D | +301/+273/+26/+184/+369 | +10.186 | 5/0 | 1.260570 |
| K_ms − S | +242/+332/+108/+287/+288 | +11.104 | 5/0 | 1.023414 |

12행의 seed별 차이 60개와 평균·승패·energy 비 전부 일치한다.

추가 보고 지표도 확인했다. `summary.md:43–48`의 macro-F1은 전체 test 기준이다.

| 비교 | unseen speakers 4/5 accuracy %p | 전체 macro-F1 %p |
|---|---:|---:|
| H1 | −1.641 (2/3) | −1.207 (2/3) |
| H2 | −1.261 (2/3) | −1.546 (1/4) |
| H3 | −2.902 (2/3) | −2.754 (2/3) |

judge의 보조 비교와 cell accuracy는 6자리 raw 값을 이용한다. 정답 수에서 직접 계산한 값과 미세한 반올림 차이가 있지만 위 표시 자리와 판정에는 영향이 없다.

### 4.5 K_ms activity

**근거** 각 `runs/flif-v1-shd-qa32__Kms_seed*/diag.csv`의 아래 행 및 `neuron_energy.csv:4`, `decision.json:515–539`.

| seed | 선택 epoch | diag 행 | validation firing | test ρ |
|---|---:|---:|---:|---:|
| 42 | 29 | 32 | 11.3854% | 9.84609% |
| 7 | 29 | 32 | 9.87328% | 9.60773% |
| 2026 | 14 | 17 | 12.2859% | 10.49584% |
| 123 | 42 | 45 | 11.0295% | 10.07595% |
| 1024 | 37 | 40 | 10.7375% | 10.43661% |

최솟값 0.0987328은 threshold 0.001을 충분히 넘는다. **Activity pass**다.

judge 함수에 별도의 경계 입력을 주어 확인했다. 한 seed가 0.000999이면 H2/H3 label이 모두 withheld 되고, 0.001이면 pass가 된다. H1 판정에는 영향이 없다.

초기 `diag.csv` epoch −1에서는 다섯 seed 모두 key firing이 0이다. 이는 선택 epoch의 activity 검사 실패를 뜻하지 않는다. BQ 빌드 점검의 초기 발화 7.77%는 training-mode BN을 사용하는 별도 16-sample 검사다.

### 4.6 Attention 포함 energy

**근거** `runs/*/attn_ops.csv:2`, `../BL/runs/F_seed*/attn_ops.csv:2`, `code/shared_diff_train_shd_qa30.py.diff:52–68`, `decision.json:924–933`.

저장 F의 attention 값도 qa30의 실제 CSV 5개에서 다시 계산했다. 각 행의 qk·av 곱 수에서 energy를 복원하고 CSV의 6자리 표시와 대조했다.

| 조건 | syn µJ | attention µJ | (syn + attention) / F |
|---|---:|---:|---:|
| F | 216.2535862 | 0.7238832 | 1 |
| K_m 실행 그대로 | 221.6931892 | 23.8993734 | 1.131880482 |
| K_m token 쌍마다 한 번 | 221.6931892 | 6.2353734 | 1.050471108 |
| K_ms | 221.6888174 | 0.7421176 | 1.025133787 |

K_m의 qk MAC은 모든 seed에서 5,120,000 / 1,280,000이다. 두 계산 모두 AV는 네 step을 유지한다. K_ms의 `once`는 `null`이 맞다.

따라서 이번 관측에서 attention 추정치를 포함하면 K_m 대비 F의 비용 차이가 더 커진다는 기술은 허용된다. 실제 GPU 연산 수·총 energy·hardware 효율 해석은 계속 제외해야 한다.

---

## 5. Driver·실행 무결성

### 5.1 등록 tag와 code

프로젝트 Git 저장소에서 직접 확인했다.

- 등록 tag의 full SHA는 `396486b8cb5ea526408a7c19d7100b591e3cf06a`다.
- `code/run_worktree_HEAD.txt:1`과 일치한다.
- 첫 worktree와 재실행 worktree의 남아 있는 Git HEAD·index 기록이 모두 등록 commit과 일치한다.
- 등록문은 해당 Git commit의 `docs/MODI_PROJECT_LOG.md:35060`부터의 내용과 일치한다.
- `061a479f3`은 05:43:23 commit으로 `docs/MODI_PROJECT_LOG.md`만 변경했다. 재실행 전 remote 확인 기록도 있다.
- 기준 commit 대비 학습 관련 6개 파일의 Git blob이 `code/summarize_qa32_shd.py:195–202`의 고정값과 모두 일치한다.
- 제공된 공유 code diff 6개와 신규 비학습 파일 7개도 등록 tag와 일치한다.

실행 중 일시적인 변경까지 사후에 배제할 수는 없으나, 등록 code 변경을 의심할 증거는 없다.

### 5.2 첫 STOP과 재실행

**등록 실패 규칙 충족.**

`log/first_attempt_stopped/flif-v1-qa32-pool.log:5–10`에서 gate 1건만 확인된다. stage 2는 없다.

재실행은 새 dated log와 새 worktree를 사용했다. 같은 suite 이름이어도 물리적인 results·log 폴더가 새로 생성됐으므로 등록문 236행의 조건을 충족한다.

첫 gate는 GPU 2, 재실행 gate는 GPU 0이었다. 자동 pool의 배정 차이다. 선언적인 실행 조건에서 추가된 환경 변수는 확인한 명령대로 `PYTHONDONTWRITEBYTECODE=1`이다.

### 5.3 Job 완결성과 공식 판독

**근거** `log/flif-v1-qa32-pool.log:5–55,125–126`, `results/flif-v1-qa32-jobs-s1.txt:1`, `results/flif-v1-qa32-jobs-s2.txt:1–10`.

| 검사 | 결과 |
|---|---|
| START | 11 |
| DONE(rc=0) | 11 |
| 중복·누락 job | 0 |
| Gate RESULT | 1/1 |
| 본실험 RESULT | 10/10 |
| Raw의 기타 행 | 0 |
| Weight 목록 | 44 |
| Judge rc | 0 |
| Weight 재검사 | PASS |
| ALL DONE | 06:55:18 |

job 문자열 단위로 등록 queue, stage START, DONE, status 파일을 대조했다. raw 행과 stage log의 RESULT도 그대로 일치한다. `summary.md`는 pool log에 출력된 공식 summary와 동일하다.

참고로 stage 2에서 K_m은 GPU 0·2, K_ms는 GPU 1·3에 배정됐다(`pool.log:14–32`). 등록 위반은 없다. 같은 GPU 모델과 deterministic 설정을 사용했지만 물리 GPU 간 교차 배정 실험은 수행하지 않았다.

### 5.4 Gate의 35개 field

`code/summarize_qa32_shd.py:80–85,110–114,416–451`을 확인하고, `../BQ/docs/stored/qa30_smoke_raw_gate_ref.txt:1`과 `raw/shd_qa32_gate_raw.txt:1`을 직접 문자열 대조했다.

- 전체 38개 field.
- 제외한 것은 `time_s`, `sha`, `dir`.
- 나머지 **35/35 일치**.
- reference SHA256 `a938342727f3…` 일치.
- Gate NPZ 정답 수 769/2264.

gate 범위는 F seed 42의 1-epoch reproduction이다. F의 50-epoch 재학습 재현으로 확대하면 안 된다.

### 5.5 Hash와 NPZ

**근거** `manifest.json:1–243`, `decision.json:5–32`, `results/flif-v1-qa32-weights.sha256:1–44`, 각 `runs/*/{artifact_sha256.txt,run_hashes.sha256}`.

| 검증 항목 | 결과 |
|---|---|
| Weight 목록 자체 SHA256 | `a5bbcc17b0f5…` 일치 |
| 11 run × 4개 weight 목록 항목 | 44/44 일치 |
| 11 run × 4개 artifact hash 기록 | 44/44 일치 |
| 복사된 run별 hash 대상 파일 | 99/99 직접 재해시 일치 |
| `run_hashes.sha256` 자체 | 11/11 직접 재해시 일치 |
| Manifest의 본실험 run | 10/10 일치 |
| SHD dataset NPZ | `91b2b096f0da…` 직접 재해시 일치 |
| 저장 확률에서 복원한 정답 수·confusion matrix | 11/11 일치 |

실제 SHD NPZ에서 test label과 speaker를 읽어 `P`, `Y`, `units`, class별 F1, 전체·부분집합 accuracy와 macro-F1도 검산했다. training/validation 크기 7,329/827, test 2,264, speaker 4/5 합계 1,840도 맞는다.

`log/flif-v1-qa32-pool.log:3`의 syops 0.0.5 관련 7개 source 합성 hash `665909e4fdf0…`도 설치된 source와 등록 tag의 `energy.py`, `rhythm_eval.py`를 이용해 재현했다.

**검증 한계**는 원본 weight 33개의 bytes를 이 환경에서 직접 읽을 수 없었다는 점이다. 따라서 “44개 목록과 hash 기록 일치, driver의 재해시 성공 기록 확인”까지가 BT의 독립 확인 범위다.

---

## 6. 사전 예상 채점

등록문 176–198행의 채점표를 적용했다.

| 예상 | 실제 | 채점 |
|---|---|---|
| P1 | H1 no clear difference, K_m 평균 > F | 맞음 |
| P2 | K_m/F syn 1.025153816, attention 포함 실행 그대로 1.131880482 | 맞음 |
| P3 | H2 worse | **틀림** |
| P4 | 모든 seed의 test ρ 9.6077–10.4958% | 맞음 |
| P5 | H3 no clear difference | 맞음 |
| P6 | K_ms/F syn 1.025133600 | 맞음 |
| P7 | supported | 맞음 |
| P8 | activity pass | 맞음 |

**7/8, 미채점 0개.**

P2는 실행 그대로의 비로 채점한 것이 맞다. 참고로 once 비도 반올림 전 1.050471108로 1.05보다 크다. P4는 diag가 아닌 test ρ로 채점한 것이 맞다.

예상 간 의존성과 F의 낮은 두 seed를 이미 알고 있었다는 초안의 공개도 유지하는 것이 적절하다.

---

## 7. Coordinator 읽기 초안에 대한 종합 판단

| 감사 질문 | 판단 |
|---|---|
| (a) 비용 label은 약한 근거인가 | 정확도 보전과 contribution 해석에 대한 제한으로 쓰면 타당하다. 등록 비용 방향 자체의 신뢰성은 높다. |
| (b) H3가 낮은 두 seed에서 나왔는가 | 수치 분해로 확인된다. F의 낮은 성능이나 checkpoint 선택을 단독 원인으로 확정하지 않는다. |
| (c) K_ms − Q2/L을 함의에 써도 되는가 | 관측 평균 차이와 보고 전용임을 함께 쓰면 된다. 동등성이나 우열 판정은 제외한다. |
| (d) 관측 평균 K_m 우위를 추가해도 되는가 | 허용된다. 정확한 해석을 위해 유지하는 것을 권한다. |
| (e) H2가 양자화 정보 손실 금지를 지키는가 | 지킨다. LIF 추가에 따른 통합적인 설계 효과로 한정하고, 차이의 방향을 명시한다. |

그 밖의 초안 중 저장 F의 다른 batch, 고정 test에서의 seed 변동, Hippocampus firing 집계 차이, syops의 attention 제외, BQ 수정 후 재감사 부재는 사실과 일치한다.

특히 `runs/...Km_seed42/neuron_energy.csv:4`는 v_lif이고 `runs/...Kms_seed42/neuron_energy.csv:4`는 hippo로 분류된 k_lif다. Hippocampus firing 평균을 조건 간 같은 neuron 집합의 비교로 사용하지 않는 결정은 적절하다.

MIT-BIH에서 K_ms를 확인하자는 제안도 후속 연구 후보로 명시하는 범위에서 적절하다. contribution 등급 변경이나 PAPER_DRAFT의 주장 강화는 이 결과만으로 권하지 않는다.

---

## 8. 고친 KR / EN 문장 제안

### KR — contribution ① 비용

> SHD(100 tokens, relative position bias off, 5 seeds)에서 hippocampus spike로 attention key를 만드는 F의 syops 추정 synaptic energy는 query가 읽는 Neocortex membrane에서 graded key를 만드는 K_m보다 2.45% 낮았다(216.25 대 221.69 µJ, 0.9755×). 관측 평균 test accuracy는 F 80.76%, K_m 82.09%였다. H1에서 F − K_m은 −1.33 %p였으며 F가 높은 seed는 2개, 낮은 seed는 3개였다. 등록한 5-seed 규칙에서 뚜렷한 정확도 손해는 확인되지 않았다(verdict no clear difference, reading reverse bar only). K_m은 reverse adoption bar B를 통과했다. 등록 비용 label은 supported다. 비용 차이는 상당 부분 membrane key projection의 MAC 분류로 정해진다. 한 과제의 한 설계 비교와 고정된 test set에서 얻은 결과이며, 동등성·비열등성·통계적 유의성을 주장하지 않는다.

### KR — H2

> Neocortex membrane에서 같은 방식으로 생성한 key current에 key LIF를 적용한 K_ms의 test accuracy가 graded key를 사용하는 K_m보다 등록 규칙에서 뚜렷하게 높았다(K_ms − K_m +1.44 %p, 4/5 seeds). 두 조건은 같은 parameter 수와 seed별 초기값에서 따로 학습했다. K_ms의 test key firing은 9.61–10.50%였다. 평균 차이의 대부분은 seed 123·1024에서 발생했다. 이 비교에는 key LIF의 integration, threshold, reset 및 surrogate gradient가 함께 포함된다.

### KR — H3

> Spike key를 유지하면서 key 입력 경로를 hippocampus spike(F)에서 Neocortex membrane current(K_ms)로 변경했을 때, F − K_ms의 관측 평균 test accuracy 차이는 −2.77 %p였다(F가 높은 seed 2개, 낮은 seed 3개). 등록 판정은 no clear difference였으며 K_ms가 reverse adoption bar B를 통과했다. 두 조건은 같은 parameter 수와 seed별 초기값에서 따로 학습했다. 입력 경로 변경에는 step별 입력 변화와 BN 통계 차이도 포함된다. Seed별 H3 = H1 + H2이므로 독립된 추가 증거로 세지 않는다.

### EN — contribution ① cost

> On SHD (100 tokens, relative position bias off, five seeds), F, which derives attention keys from hippocampal spikes, had 2.45% lower syops-estimated synaptic energy than K_m, which derives graded keys from the same Neocortex membrane used for the query (216.25 vs. 221.69 µJ, 0.9755×). Mean test accuracy was 80.76% for F and 82.09% for K_m. The H1 difference (F − K_m) was −1.33 percentage points, with F scoring higher in two seeds and lower in three. The registered five-seed rule did not establish a clear accuracy loss (verdict: no clear difference, reading: reverse bar only). K_m passed the reverse adoption bar B. The registered cost label was supported. The cost difference was largely structural because the membrane key projection was counted as MACs. This comparison covers one design choice on one task with a single fixed test set. It establishes neither equivalence, non-inferiority, nor statistical significance.

### EN — H2

> K_ms, which applies a key LIF to the membrane-derived key current, achieved higher test accuracy than the graded-key variant K_m under the registered rule (K_ms − K_m: +1.44 percentage points, four of five seeds). The two variants were trained separately with identical parameter counts and matched initial values for each seed. Test-set key firing in K_ms ranged from 9.61% to 10.50%. Seeds 123 and 1024 accounted for most of the mean difference. The comparison includes the effects of integration, thresholding, reset, and surrogate gradients in the key LIF.

### EN — H3

> With spike keys retained, changing the key input path from hippocampal spikes (F) to Neocortex membrane current (K_ms) yielded an observed mean test accuracy difference of −2.77 percentage points (F − K_ms). F scored higher in two seeds and lower in three. The registered verdict was no clear difference, and K_ms passed the reverse adoption bar B. The models were trained separately with identical parameter counts and matched initial values. The change also affected step-wise inputs and batch normalization statistics. H3 equals H1 + H2 for each seed and provides no independent additional evidence.