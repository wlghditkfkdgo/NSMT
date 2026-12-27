# CF 확인 감사 — qa36 / E38 정정 2

## 종합 판정 — **수정 후 승인**

**현재 MIT-BIH와 ETT 학습은 계속해도 된다.** 학습을 무효화하거나 다시 시작해야 할 근거는 발견하지 못했다.

다만 공식 재평가에서 확정 불일치를 잃을 수 있는 경로가 남아 있다. 독립 재계산에는 정상적인 MIT-BIH 6개 job을 구조적으로 제외하는 오류도 있다.

| 대상 | 판정 | 조건 |
|---|---|---|
| (i) MIT-BIH 69개 학습 | **계속 진행 가능** | 등록 driver 유지 |
| (i) ETT 24개 학습 | **계속 진행 가능** | bc4aa3939 driver 유지 |
| (ii) 제시한 명령으로 MIT-BIH 공식 재평가 | **착수 보류** | CF-01·03 수정 후 착수 |
| (iii) 판정기 v3의 결과 판정 사용 | **최종 승인 보류** | 재평가 확정성 및 아래 결과 인증 문제 보완 |
| ETT 재인증 규칙 자체 | **승인 가능** | 동일한 원자료와 등록된 v2b 실행이라는 전제 |
| 독립 재계산 및 예상 채점 | **수정 필요** | 특히 CF-02·06·07 |
| 연구 설계와 등록 판정 기준 | **변경 없음 확인** | 실제 연구 결론은 결과 감사까지 보류 |

이번 감사의 신규·잔존 발견 사항은 **P1 2개, P2 6개, P3 5개**다.

---

## 1. 감사 대상 및 독립 확인

| 항목 | 확인 결과 |
|---|---|
| run3 HEAD | `1022a9a8155afd2637bae9f509831fd7fc7d90e6` |
| 부모 | `bc4aa3939bd9059bd216665a25864281b537575e` |
| 최초 등록 | `29956f7e8ed1656d6bea3824987c20a0bca099f4` |
| 세 SNAPSHOT tag | 모두 annotated tag이며 대상 commit 일치 |
| `origin/exp/nsmt-flif-neo` | 로컬 원격 추적 참조가 정정 2 commit과 일치 |
| run1 / run2 / run3 | 각 지정 commit과 일치 |
| 세 checkout의 추적 파일 변경 | 없음 |
| 세 checkout의 NSMT 아래 미추적 Python 파일 | 0개 |
| run3 미추적 폴더 | `NSMT/scripts/queues/qa36v3/` |
| 정정 2 변경 | Python 9개, 문서 1개 |
| 문서 변경 | 242행 추가, 기존 행 삭제 없음 |
| `git diff --check` | 통과 |
| 등록 manifest와 run1·run2·run3 manifest | SHA-256 및 byte 동일 |
| MIT-BIH / ETT `--only` | 69개 / 24개, 순서까지 일치 |
| 공식 재평가 폴더 `qa36r` | 확인 시점에 없음 |

등록 manifest SHA-256은 다음과 같다.

```text
972b0ed9b370702a7edb5e121debdaff7934e0febe75dd1b4b16e7741b3736ba
```

정정 1과 정정 2의 `eval_qa36.py` SHA-256도 동일하다.

```text
8e7005a96ac86cdc8ff20e0eaf1244692b437d3e8874d805464f2d52be71aad6
```

`eval_qa36.py`, `retrieval.py`, `train_forecast.py`, `train.py`, `model.py`, `data_factory.py`, `qa36_jobs.py`, 두 runner와 등록 manifest가 **정정 1 대비 변경되지 않았다는 서술은 사실**이다.

이하 `scripts/` 및 별도 표시 없는 Python 파일 경로는 `NSMT/nsmt_flif_v1/classification/` 기준이다. `data_loader.py`와 `data_factory.py`는 `../forecasting/data_provider/` 기준이며, 문서는 `docs/MODI_PROJECT_LOG.md`다.

---

## 2. CE 항목별 확인 감사표

| CE 번호 | 요지 | 수정 위치(file:line) | 판정 | 남은 문제 |
|---|---|---|---|---|
| CE-01 | 재평가 종료 기록과 확정 실패 보존 | `qa36_reeval.py:80–117,175–203,256–328,357–362` | **부분** | rc 137·1 등과 함께 남은 불일치, exit 4 기록 유실, 재시작 시 마지막 재시도 누락 |
| CE-02 | 등록 데이터 경로와 prefix byte 제한 | `data_loader.py:76–92`, `qa36_driver.py:95–97,233–237,721–738,955–957`, `check_qa36_build.py:609–660` | **부분** | 공식 manifest 경로는 보호됨. 직접 호출에서 허용 root 자체는 여전히 호출자 제공값 |
| CE-03 | 모든 gate 복구와 STOP 재확인 | `qa36_driver.py:244–249,393–422,459–535` | **부분** | `--only` 밖에서 시도 소진된 미결정 gate, GPU 확인 중 생긴 STOP |
| CE-04 | 사건·질량·에너지 정합성 | `qa36_driver.py:741–771,837–863,891–937` | **부분** | 사건이 있으나 적용 건수 0인 대조의 양수 질량 등이 여전히 통과 |
| CE-05 | JSON 수치형과 0 분모 | `qa36_driver.py:106–113,683–714,801–822,865–879,1071–1075`, `summarize_qa36.py:144–152,547–555,619–624` | **부분** | 판정기 직접 반례는 해결. 독립 재계산은 0 분모에서 중단 |
| CE-06 | firing rate 상한 오탐 | `qa36_driver.py:741–781,1081`, `summarize_qa36.py:208–221,258–310,330–335` | **해결** | 정상적인 등록 원자료에 대한 재인증 논리 성립. 손상 기록에 대한 추가 방어 권고 |
| CE-07 | ETT stride·padding·K·attention scale | `qa36_driver.py:940–964`, `check_qa36_cmd.py:167–198` | **해결** | 등록 설정 저장 경로와 일치. `retrieval.check_model()` 자체의 scale 제한은 추가되지 않음 |
| CE-08 | 잠금 획득 전 중복 launch | `qa36_driver.py:289–334`, `qa36_reeval.py:194–203,218–222,349–362`, 문서 `38342` | **미해결** | 한계로 명시. launch 전 job 단위 잠금 없음 |
| CE-09 | SIGTERM과 shell 종료 코드 | `qa36_driver.py:1115–1116`, 문서 `38343–38344` | **부분** | 새 driver는 143. 실행 중인 run2 shell은 여전히 마지막 echo의 rc 반환 |
| CE-10 | 재현 이력 SHA provenance | `qa36_driver.py:1092–1101`, `summarize_qa36.py:327–335` | **해결** | 실제 33개 일치 여부는 결과 단계 확인 |
| CE-11 | 문서 세 가지 표현 정정 | 문서 `38186–38189` | **해결** | 세 문장 모두 코드와 부합 |
| CE-12 | 사전 확인·manifest·평가 SHA·Git 오류 | `qa36_reeval.py:120–161,223–231,311–317`, `qa36_driver.py:120–132`, `summarize_qa36.py:224–253` | **부분** | 사전 확인의 내부 구조 검증과 출처 commit 고정에 잔여 한계 |

**집계 — 해결 4개, 부분 7개, 미해결 1개.**

CE-05는 판정기에 한정하면 해결됐다. 이번 감사에서는 요청 범위에 포함된 독립 재계산까지 함께 평가했다.

---

# 3. P1 — 공식 재평가 또는 결과 확정 전에 수정 필요

## CF-01. 완성된 불일치 기록이 있어도 일부 종료 경로에서는 r2 성공을 채택한다

**근거**

- `eval_qa36.py:496–498,513–516,551–554,594–603`
- `scripts/qa36_reeval.py:80–117,175–199,256–271,293–317`
- `scripts/summarize_qa36.py:282–295`
- 문서 `37958–37964,38002–38007,38241–38247`

CE-01의 원래 반례인 **관리자만 종료되는 경우는 실질적으로 수정됐다.**

그러나 `settle()`은 `eval.rc`가 없는 경우에만 `inspect_dead()`를 호출한다. rc가 존재하면서 0, 3, 4가 아닌 경우에는 완성된 평가 파일을 확인하지 않는다.

### 반례 A — 불일치 기록 뒤 평가 process만 SIGKILL

1. r1 평가가 저장 결과와의 불일치를 확인한다.
2. `eval.json`을 원자적으로 게시한다. `val_result_files='differs'`다.
3. `sys.exit(3)` 이전 또는 Python 종료 과정에서 평가 process가 SIGKILL을 받는다.
4. 살아 있는 wrapper가 `eval.rc = 137`을 기록한다.
5. 관리자는 해당 시도를 일반 실패로 처리한다.
6. r2 성공 시 `latest_ok()`가 r2를 반환한다.

`eval.json` 게시 후 `print(..., flush=True)`에서 예외가 발생하여 rc 1로 종료되는 경우도 같은 문제가 있다.

### 반례 B — exit 4 뒤 wrapper가 rename 전에 종료

exit 4는 평가 결과 파일 누락을 뜻한다. 이 경로에서는 `eval.json`을 만들지 않는다.

wrapper가 `eval.rc.tmp`에 4를 기록했지만 `mv` 전에 죽으면 `inspect_dead()`는 그 임시 기록을 확인하지 않는다.

누락 상태가 유지되면 다음 precheck가 이를 발견한다. 그러나 일시적인 파일 접근 장애가 해소되거나 원본이 복구되면 r2가 가능하다. 이미 확인한 exit 4를 최종으로 보존한다는 규칙과 맞지 않는다.

### 합성 상태 직접 확인

실제 조회 함수와 메모리상의 가상 파일을 사용했다.

| r1 상태 | `final_problem()` | r2 성공 선택 |
|---|---|---|
| rc 없음, `differs` 기록 | 최종 실패 | 차단 |
| rc 3 | 최종 실패 | 차단 |
| rc 137, `differs` 기록 | **없음** | **선택** |
| rc 1, `differs` 기록 | **없음** | **선택** |
| rc 없음, `eval.rc.tmp=4`, 평가 JSON 없음 | **없음** | **선택** |
| rc 0, compare 미작성, 이후 r2 성공 | **없음** | **선택** |

마지막 행은 정상 단일 관리자가 순차적으로 만드는 상태는 아니다. 미정리 시도와 후속 성공이 공존하는 복구 상태에 대한 반례다.

### 수정 방법

- 모든 종료 상태에서 완성된 `eval.json`의 확정 불일치를 먼저 검사한다.
- 일반 비정상 rc도 `differs` 또는 기존 평가와의 차이가 있으면 최종 실패로 보존한다.
- 정상적인 최종 rc 파일이 없을 때 완결된 `eval.rc.tmp`의 3·4를 실패 증거로 복구한다. 임시 rc 0만으로 성공을 인정하면 안 된다.
- exit 4처럼 JSON이 없는 실패에는 별도의 원자적 실패 기록을 두는 것이 가장 확실하다. 평가 SHA를 유지해야 한다면 기존 평가가 출력하는 두 가지 파일 누락 메시지와 wrapper 기록을 이용한 보수적 복구를 추가할 수 있다.
- 앞선 미정리 시도를 모두 검사한 뒤 성공을 선택한다.

**학습 영향:** 없음. MIT-BIH 공식 재평가 착수 전 수정할 사항이다.

---

## CF-02. 독립 재계산이 정상적인 MIT-BIH fb·nou 6개를 모두 제외한다

**근거**

- 등록 `29956f7e8`의 `eval_qa36.py:357,385–391`
- 현재 `eval_qa36.py:380,402,418–429`
- `scripts/qa36_driver.py:135–165`
- `scripts/recompute_qa36.py:271–276,320–337`
- `scripts/test_summarize_qa36.py:204–215`

이번 감사에서 발견한 가장 확실한 정상 결과 오탐이다.

판정기의 `v1_v2_problem()`은 새로 추가된 경로를 제외하고 비교한다. 반면 독립 재계산은 다음과 같이 최상위 key별로 전체 값을 비교한다.

```python
for k in ev1:
    if k != 'time_s' and ev2.get(k, '<absent>') != ev1[k]:
        raise ValueError(...)
```

사건 분석을 포함하는 v2의 `events`에는 v1에 없던 다음 세 경로가 들어 있다.

- `events.counts.A_nz`
- `events.counts.B_nz`
- `events.current`

기존 측정값이 전부 동일해도 `ev1['events'] != ev2['events']`가 반드시 성립한다.

판정기 시험에 이미 들어 있는 정상적인 v1·v2 합성 쌍으로 직접 확인했다.

| 검사 | 결과 |
|---|---|
| `drv.v1_v2_problem(v1, v2)` | `[]` |
| 독립 재계산의 최상위 값 비교 | `['events']` 불일치 |

해당 등록 job은 정확히 6개다.

| 조건 | 수 |
|---|---:|
| MIT-BIH c16s8 fb | 3 |
| MIT-BIH c16s8 nou | 3 |

다른 87개가 모두 정상이어도 독립 재계산은 최대 87개만 사용하게 된다. 이 6개는 재현 33개 집합에 속하지 않으므로 `stored_identity`가 모두 참인 상태에서도 문제가 발생할 수 있다.

MIT-BIH 연구 질문 1의 주요 비교, 사건 판정, 예상 채점 분모가 달라진다.

### 수정 방법

독립 재계산 내부에 별도의 재귀 비교를 구현한다. 등록된 v2 신규 경로 13개와 `time_s`만 제외하고 기존 경로와 값을 양방향으로 비교해야 한다.

`events` 전체를 비교에서 제거하면 기존 사건 결과의 불일치를 놓치므로 적절하지 않다.

현재 `test_summarize_qa36.py:204–215`에 있는 정상 합성 쌍과 실제 manifest의 사건 분석 6개를 독립 재계산 selftest에도 추가해야 한다.

**학습 영향:** 없음. 평가를 다시 할 필요도 없다. 결과 재계산과 예상 채점 전에 반드시 수정해야 한다.

---

# 4. P2 — 복구 및 결과 인증 보완

## CF-03. 재시작 시 마지막 interrupted job이 재시도되지 않고 종료될 수 있다

**근거** `qa36_reeval.py:273–328`.

재시작한 관리자가 이미 종료된 r1을 발견하면 `unsettled` 분기에서 `settle()`을 호출하고 해당 job의 처리를 `continue`한다.

이때 다음 조건이면 문제가 발생한다.

- 다른 job은 모두 완료됐다.
- 해당 r1은 rc 없이 종료됐고 `dead.json`도 없었다.
- `inspect_dead()` 결과가 `final=False`다.
- 다른 실행 중인 평가가 없다.

`todo`에는 해당 job이 아직 들어가지 않는다. `pending`에는 들어가지만 이미 학습 DONE이 있으므로 `waiting`에는 들어가지 않는다.

따라서 322행에서 종료 조건이 성립하고 exit 2가 된다. r2를 실행하려면 관리자를 한 번 더 시작해야 한다.

관리자가 실행 중인 상태에서 group SIGKILL을 받은 smoke 시나리오는 앞쪽 `running` 순회에서 처리되므로 이 반례를 검증하지 않는다.

**수정 방법:** 미정리 시도를 처리한 경우 종료 판단 전에 전체 상태를 다시 계산하거나, `settle()` 직후 해당 job의 재시도 가능 여부를 같은 회차에서 결정한다.

**학습 영향:** 없음. 정상적으로 재시도할 수 있는 평가가 누락되어 판정이 보류될 수 있다.

---

## CF-04. `--only` 밖의 gate 시도 소진과 launch 직전 STOP에 잔여 창이 있다

**근거** `qa36_driver.py:369–422,459–487,501–535`.

모든 job의 복구와 모든 gate attempt의 epoch-0 검사는 추가됐다. 기존 CE-03의 직접 반례 대부분은 해결됐다.

두 가지 추가 반례를 메모리 모의 시험에서 확인했다.

| 합성 상태 | 실제 결과 |
|---|---|
| `--only` 밖 gate의 a1·a2가 모두 재시도 가능한 실패, 최대 시도 2회, FAILED 미작성 | STOP 없이 다른 job launch 가능 |
| `gpu_free()`를 수행하는 동안 외부 STOP 생성 | 해당 job 하나가 추가 launch 가능 |

첫 번째 원인은 최대 시도 소진 처리가 `self.jobs`에만 적용되는 것이다. `self.all_jobs`로 복구한 제외 gate의 `retry=True` 기록은 `gate_guard()`가 실패로 인식하지 않는다.

두 번째 원인은 STOP 확인 뒤 GPU 조회를 수행하고, 조회 완료 후 STOP을 다시 확인하지 않는 것이다. GPU 조회에는 호출당 최대 30초 timeout이 있다.

**수정 방법**

- 모든 gate에 대해 최대 시도 소진 여부를 복구한다.
- GPU 확인을 마친 뒤 `launch()` 진입 직전 STOP을 다시 확인한다.
- `gate_early.json`이 JSON object가 아닌 경우에도 예외 중단 대신 STOP을 기록한다.

**학습 영향:** 지금 실행 중인 driver에는 정정 2가 적용되지 않는다. 현재 학습 중단 사유는 없으며 향후 driver 재시작에 관한 문제다.

---

## CF-05. 사건이 존재하는 경우 적용 건수와 적용 질량의 불일치가 통과한다

**근거** `eval_qa36.py:349–365`, `qa36_driver.py:895–934`.

CE-04가 제시했던 다음 반례는 완전히 해결되지 않았다.

```text
applied_n = 0
applied_abs > 0
```

사건 자체가 0건인 경우에는 새 검사에서 거절한다. 그러나 사건 A가 존재하고 대조 적용 건수만 0인 경우에는 여전히 통과할 수 있다.

다음 합성 ETT 기록을 실제 `crosscheck_eval()`에 넣었다.

- A 사건 2개
- 사건 있는 행 1개
- 모든 draw의 `applied_n=0`, `total_n=2`
- 모든 draw의 `applied_abs=0.5`, `total_abs=0.5`
- `restore_abs=0.5`

**검사 결과는 문제 목록 `[]`였다.**

`matched_perturbation()`에서 적용 건수가 0이면 `ok`가 모두 거짓이므로 적용 질량도 반드시 0이다.

추가로 B는 전부 적용되므로 적용 질량과 전체 질량도 적절한 부동소수 허용 범위 안에서 서로 같아야 한다. 현재 검사는 적용 질량의 상한만 확인한다.

**수정 방법:** 적용 건수 0이면 적용 질량 0을 요구하고, 두 질량의 비음수성을 각각 검사한다. B 등 전부 적용한 경우에는 양방향 질량 일치 검사도 추가한다.

**학습 영향:** 없음. 사건 보조 결과와 대조 품질의 인증 문제다.

---

## CF-06. 독립 재계산의 0 분모와 전체 보류 처리가 판정기와 다르다

**근거**

- `summarize_qa36.py:144–152,357–367,479–483,547–575`
- `recompute_qa36.py:97–103,305–308,336–352,448–449,479–502,637–699,805–823`

### 0 분모

직접 합성 확인 결과는 다음과 같다.

| 동일한 ETT 입력 | 결과 |
|---|---|
| 판정기 `ett_cmp()` | `withheld (zero denominator)` |
| 독립 재계산 `ett_rule()` | **`ZeroDivisionError`** |

독립 재계산의 305행도 `last['mse']`로 직접 나눈다. 정상적인 0 MSE를 허용하는 v3 완료 검사와 일치하지 않는다.

사건의 대조 MSE가 0인 경우, best MSE·MAE가 비교 분모에서 0인 경우도 같은 문제가 있다.

### 재현 33줄 전체 보류

판정기는 재현 이력이 하나라도 다르거나 확인되지 않으면 모든 verdict·bar·label을 보류한다.

독립 재계산은 `all_ident`를 계산하고 그 결과를 기록하지만 실제 비교 결과에 전체 보류를 적용하지 않는다. `score()`도 계속 실행한다.

또한 비교에서 차이가 발견되어도 예상 채점 결과를 출력하고 정상 종료할 수 있다.

**수정 방법**

- 모든 ETT 비율 계산에 동일한 0 분모 규칙을 적용한다.
- `last MSE=0`일 때 평가 일치 검사는 원래의 절대차 조건으로 계산한다.
- 재현 33줄이 인증되지 않으면 전체 보류를 적용하고 공식 예상 점수를 확정하지 않는다.
- 독립 결과와 판정기가 다르면 비정상 종료 코드 또는 명시적인 채점 보류를 사용한다.

**학습 영향:** 없음. 결과 확정과 채점에 직접 영향을 준다.

---

## CF-07. 독립 재계산과 판정기의 의존도 평균이 정상 입력에서도 1 ULP 다를 수 있다

**근거** `summarize_qa36.py:507–521`, `recompute_qa36.py:457–476,506–514,607–608`.

판정기는 순열 5개의 seed별 평균을 계산하고 이를 `float`로 바꾼 뒤 다시 3개 seed의 평균을 계산한다.

독립 재계산은 seed별 값을 정확한 분수로 유지하고 마지막에만 `float`로 변환한다.

두 계산은 수학적으로 같은 평균을 의도하지만 중간 반올림 위치가 다르다. `same_num()`은 결과 float의 정확한 동일성을 요구한다.

실제 합성 입력으로 확인했다.

| 구분 | 합성 `score_rel_mean` |
|---|---:|
| 판정기 | `0.41000000000000003` |
| 독립 재계산 | `0.41` |
| `same_num()` | **False** |

이는 실제 등록 결과와 무관한 인공 입력이다.

stride-8 label의 원래 계산 경로는 두 구현 모두 seed별 정확한 분수를 사용하므로 이 반례가 곧바로 label 오류를 뜻하지는 않는다. 다만 올바른 연구 결과에도 독립 비교가 `DIFF`를 출력할 수 있다.

**수정 방법:** 판정기에서도 의존도 집계가 끝날 때까지 분수를 유지하거나, 보고값의 반올림 순서를 두 구현에서 명시적으로 동일하게 정한다. 판정 문턱 자체의 허용오차를 확대할 이유는 없다.

**학습 영향:** 없음. 독립 검증의 정상 결과 오탐 문제다.

---

## CF-08. VAL_ONLY의 허용 root는 직접 호출에서 여전히 자기 참조적이다

**근거** `train_forecast.py:90–94,318–327`, `eval_qa36.py:99–112`, `data_loader.py:76–92`, `qa36_driver.py:233–237,721–738,955–957`.

새 loader는 다음 사항을 `read_head()` 호출 전에 거절한다.

- 허용 root 미설정
- 설정된 root와 다른 폴더
- 잘못된 클래스·파일 쌍
- symlink 파일
- 일반 파일이 아닌 대상
- 설정된 root 아래 해당 파일명으로 정규화되지 않는 경로
- test split

이 수정은 정상이다.

다만 학습에서는 여전히 다음과 같이 root를 설정한다.

```python
_ettdl.VAL_ONLY_ROOT = os.path.realpath(da.root_path)
```

평가도 `--data`가 없으면 저장 config의 경로를 허용 root로 삼는다.

따라서 다른 폴더의 일반 파일을 등록 파일명으로 제공하고 그 폴더를 root로 지정하면 독립적인 공식 폴더 대조 없이 읽기에 들어갈 수 있다. 다른 데이터가 해당 이름으로 놓인 경우 행 수 제한만으로 올바른 시험 경계를 보장할 수 없다.

`test_qa36_checks.py:417–426`도 임의의 임시 root에 있는 일반 파일은 열리는 동작을 확인한다.

공식 driver에서는 등록 manifest SHA와 경로 상수가 이 위험을 제한한다. v3 `reads_problem()`과 config 검사는 읽은 뒤의 경로와 byte 수도 확인한다.

**현재 등록된 24개 job이 시험 구간을 읽었다는 근거는 발견하지 못했다.**

**수정 방법:** 공식 VAL_ONLY 호출은 공통 등록 root 상수와 독립적으로 대조한 뒤 loader를 호출한다. 합성 build 시험에는 별도의 명시적 시험 root를 허용한다.

**학습 영향:** 현재 등록 실행의 재학습 사유는 없다. 잘못된 직접 호출과 향후 별도 평가에 대한 방어 문제다.

---

# 5. P3 — 운영 및 기록 정밀도

## CF-09. launch와 잠금 획득 사이의 경쟁 창이 남아 있다

**근거** `qa36_driver.py:289–334`, `qa36_reeval.py:194–203,218–222,349–362`, 문서 `38342`.

동일한 `--out`으로 관리자 두 개가 동시에 시작하면 `reeval.lock`으로 하나가 거절된다.

그러나 이전 관리자가 자식 생성 직후 종료되고, 해당 자식이 아직 식별 가능한 argv 또는 `run.lock`을 확보하지 못한 시점에는 새 관리자가 시도를 죽은 것으로 판단할 수 있다.

r1과 r2의 lock은 서로 다르다. `--out` 자체가 다르면 관리자 잠금도 별개다.

**수정 방법:** 관리자에서 launch 전에 job 단위 잠금을 확보하고 wrapper에 상속한다. 잠금이 장기 유지될 때는 상태 경고를 기록한다.

**학습 영향:** 현재 중복 실행 증거는 없다. 향후 재시작 위험이다.

## CF-10. SIGTERM과 실행 shell의 종료 코드 전달이 완전히 통일되지 않았다

**근거** `qa36_driver.py:1115–1116`, run2 `qa36e/launch_ett.sh:9–11`, 문서 `38343–38344`.

새 driver의 SIGTERM 143은 정상이다. 재평가 관리자는 기본 SIGTERM 종료이므로 shell에서 143으로 관찰되는 것도 자연스럽다.

run2 shell은 driver의 rc를 출력한 뒤 echo의 종료 코드로 끝난다. 기존 v2b process의 SIGTERM 처리도 그대로다.

**수정 방법:** 앞으로 실행하는 shell은 driver rc를 보관하고 같은 rc로 종료한다. 현재 실행 중인 shell을 변경할 필요는 없다.

**학습 영향:** 없음. 자동화의 성공·실패 해석에 한정된다.

## CF-11. 재평가 사전 확인과 손상 JSON 처리가 여전히 제한적이다

**근거** `qa36_reeval.py:63–90,120–161,175–190`, `test_qa36_checks.py:688–710`.

등록 분석 key와 base metric, run 경로, 결과 CSV·JSON의 최소 구조 검사가 추가됐다.

그러나 시험 코드 자체가 다음 수준의 기록을 정상 precheck 사례로 사용한다.

```python
rsweep={'0': mres()}
events={'counts': {}}
```

등록된 0–5 전체 sweep과 사건 내부 필드를 충족하지 않아도 사전 확인을 통과한다.

또한 읽을 수 있는 JSON이지만 object가 아닌 `[]`, `null` 등은 일부 경로에서 `.get()` 예외를 일으키거나 누락 파일처럼 처리된다. `inspect_dead()`는 빈 dict와 불완전한 dict까지 완성된 불일치로 분류할 수 있다.

**수정 방법:** v1 분석별 필수 내부 구조를 사전에 검사하고 `check.json`, `compare.json`, `dead.json`의 object 형식도 명시적으로 확인한다.

**학습 영향:** 없음. 불필요한 재평가와 복구 오탐 위험이다.

## CF-12. 출처와 재인증 기록의 일부 대응은 외부 입력을 신뢰한다

**근거** `summarize_qa36.py:208–221,224–253,266–280,307–335`, `recompute_qa36.py:183–222,286–337`.

판정기는 제공된 source와 실제 checkout HEAD, 평가 JSON의 source를 대조한다. 그러나 `train_source`가 최초 등록 commit과 정정 1 commit이어야 한다는 사실 자체를 코드 상수로 강제하지는 않는다.

재인증도 에너지 실패 항목과 실제 상한 초과 항목의 집합이 같은지 검사하지 않는다.

가령 합성 상태에서 FAILED 문구는 `energy_r0`만 가리키고 새 flag는 `energy`에만 있어도 재인증 후보가 통과한다.

정상적으로 보존된 v2b 원자료에서는 이 조합이 발생하지 않는다. 손상되거나 출처가 섞인 자료를 발견하는 능력의 한계다.

독립 재계산 역시 `ett_record()`에서 v3의 에너지 공식·설정·읽기 이력·출처 검사를 모두 재구성하지 않는다. 따라서 판정기와 재인증 집합이 다른 경우가 생길 수 있다.

**수정 방법:** 최초 학습 commit 두 개를 독립적으로 고정하고, v2b 실패 항목 집합과 상한 초과 항목 집합을 대조한다. 독립 재계산의 제외 job과 사용 job도 개별 ID로 비교한다.

**학습 영향:** 없음. 출처와 인증의 추적 가능성에 관한 문제다.

## CF-13. 문서와 출력의 세부 불일치

**근거** 문서 `38204–38207,38230–38231,38303–38305,38345`, `qa36_driver.py:256`, `summarize_qa36.py:584`, `test_qa36_checks.py:548–553`.

- MIT-BIH 43번째 DONE은 정확히 00:00:03.854 KST에 생성됐다. 00:00:00에는 42개였다. 등록 시각을 분 단위로 이해하면 43개가 맞는다.
- 모든 checkout의 `eval_qa36.py`가 `8e7005a9…`여야 한다는 표현은 MIT-BIH 최초 학습 checkout에는 적용할 수 없다. 그 checkout의 v1 평가 SHA는 `a69df3331e94…`다. 실제 판정기 코드는 최초 학습 checkout을 이 SHA 검사에서 제외하므로 올바르다.
- `energy_problem` 직접 시험은 548–552행의 5개다. 553행 `num / jint` 시험을 포함하면 6개다.
- 새 driver 시작 문구와 판정기 요약 제목은 여전히 `v2`로 출력된다.
- 폐기 attempt에 interrupted 기록을 쓴다는 서술은 해당 attempt가 미결정이고 살아 있지 않으며 기존 check와 완료 rc도 없을 때 성립한다. 무조건 새로 쓴다는 의미로 읽으면 부정확하다.

**수정 방법:** 후속 정정 기록에 위 사항을 명시하고 출력 버전 문자열을 v3로 맞춘다.

**학습 영향:** 없음.

---

# 6. CE-01 상세 — 재평가 장애 창별 판단

**근거** `qa36_reeval.py:194–203,218–222,256–328,357–362`.

새 wrapper의 설계는 CE 당시보다 분명히 개선됐다.

- `start_new_session=True`
- wrapper와 평가 자식의 fd 9 상속
- `flock -n 9`
- `eval.rc.tmp → eval.rc` 원자적 rename
- `/proc` argv 또는 실제 보유 lock을 통한 생존 확인
- 모든 확정 실패의 성공 대비 우선순위

장애 창별 결론은 다음과 같다.

| 장애 시점 | v3 동작 | 판단 |
|---|---|---|
| 관리자만 죽음, wrapper 실행 중 | wrapper가 계속 실행하고 rc 기록 | 정상 |
| 관리자 재시작, wrapper 또는 평가 자식 생존 | argv 또는 lock으로 인계 | 정상 |
| 관리자 종료 뒤 평가 완료, rc 0 존재, compare 없음 | 재시작 시 비교 생성 | 정상 |
| 평가 종료 후 rename 전 wrapper 종료, 동일한 완성 JSON | 성공 인정 안 함, interrupted | 등록 의도와 일치 |
| 동일 창에서 `differs` JSON 존재 | 최종 dead | 정상 |
| 동일 창에서 v1과 다른 완성 JSON 존재 | 최종 dead | 정상 |
| exit 3 뒤 rc 없음, `differs` JSON 유지 | 최종 dead | 정상 |
| exit 4 뒤 rc 없음, JSON 없음 | interrupted 가능 | **CF-01** |
| JSON 게시 뒤 평가 자식만 강제 종료, wrapper가 rc 137 기록 | JSON 불일치를 검사하지 않음 | **CF-01** |
| 평가 중 group SIGKILL, JSON 미완성 | interrupted, 재시도 대상 | 원칙 정상 |
| 관리자도 중단되어 마지막 미정리 r1만 남음 | r2 없이 exit 2 가능 | **CF-03** |
| 같은 출력 폴더에 관리자 둘 동시 시작 | 하나가 관리자 잠금에서 거절 | 정상 |
| pre-exec·잠금 획득 전 관리자 교체 | 서로 다른 시도 중복 가능 | **CF-09** |

`latest_ok()`가 `final_problem()`을 먼저 호출하는 변경은 정확하다. 기록된 rc 3·4, failed compare, final dead, PRECHECK_FAILED가 후속 성공보다 우선한다.

남은 핵심은 **확정 실패를 기록으로 변환하지 못하는 경로**다.

정상 재평가 자체가 새 검사 때문에 일괄 최종 실패로 고정될 구조적 원인은 발견하지 못했다. 다만 판독 장애를 불일치로 간주하는 보수적 처리와 CF-03의 재시도 누락은 구분해야 한다.

---

# 7. CE-06 상세 — ETT 재인증 규칙의 타당성

## 7.1 v2b 에너지 실패 조건의 포함 관계

`bc4aa3939`의 `qa36_driver.py:717–728`과 정정 2의 `qa36_driver.py:741–771,817–822`를 직접 비교했다.

| v2b 요구 조건 | v3 대응 |
|---|---|
| energy가 dict | 동일 |
| `n_samples`가 등록 표본 수 | 동일하며 JSON int 요구 |
| 여섯 수치가 유한 | 동일하며 문자열·bool 거절 |
| total_op·ac_op·params·energy 양수 | 동일 |
| MAC ≥ 0 | 동일 |
| firing rate ≥ 0 | 동일 |
| firing rate ≤ 1 | **제거 후 flag** |
| neuron이 dict | 정확한 9개 key와 값까지 강화 |
| 반올림한 params가 평가 params와 동일 | 동일하며 최상위 params의 양의 int 요구 |
| 에너지 공식 | v3에서 추가 |

실제 평가가 생성하는 수치형과 등록 모델의 parameter 범위에서 **v3가 통과하고 firing rate가 1 이하라면 v2b 에너지 검사도 통과한다.**

따라서 보존된 원자료에 v3 검사가 통과하고, 해당 등록 에너지 항목의 firing rate가 1을 넘으면 v2b가 거절한 원인은 상한뿐이라는 결론이 성립한다.

## 7.2 첫 실패에서 가려진 뒤쪽 점검

v2b의 `check_attempt()`는 평가 검사 문제가 있으면 940–941행에서 반환한다. 이후의 ETT 최종 MSE 대조와 저장 이력 검사는 실행되지 않을 수 있다.

v3는 해당 원자료에 처음부터 `check_attempt()`를 다시 수행한다.

- 결과 및 종료 파일 재검사
- config와 argv 재검사
- ETT 읽기 이력 재검사
- 전정밀도 이력과 종료 규칙 재생
- 평가 분석 전체 재검사
- 마지막 MSE 대조
- 겹침 job의 저장 이력 비교

`qa36_driver.py:967–1102`에서 확인했다.

저장 이력 불일치는 `check_attempt()`의 `ok=False` 자체를 의미하지 않는다. 별도의 `stored_identical=False`가 되고, `summarize_qa36.py:375–385,479–483`에서 전체 판정을 보류한다. 등록 규칙과 일치한다.

## 7.3 네 가지 재인증 조건

| 조건 | 구현 | 확인 |
|---|---|---|
| (a) 에너지 문구만 허용 | `summarize_qa36.py:208–217` | 두 문구, 항목별 최대 1회 |
| (b) 마지막 attempt | `266–268` | 숫자 순서상 마지막과 일치 |
| (c) v3 원자료 검사 | `296–306` | 검사 실패 시 제외 |
| (d) firing rate > 1 | `220–221,307–310` | 새 검사에서 생성된 flag 요구 |
| provenance | `327–335,372–374,589–593` | 재인증 이유, 목록, flag 보존 |

MIT-BIH에는 재인증 규칙이 적용되지 않는다.

**등록된 정상 실행에 대한 재인증 정책은 타당하다.**

## 7.4 결과 노출 전 등록 여부

문서 `38201–38214`는 등록 job의 지표·에너지·firing rate 값을 열지 않았다고 명시한다. 확인 가능한 시각은 다음과 같다.

- ETT 최초 launch는 23:15:51이다.
- 첫 번째와 두 번째 ETT DONE은 23:47:39, 23:56:40이다.
- 정정 2 commit은 00:01:59이다.
- 세 번째 ETT DONE은 00:03:01이다.

따라서 재인증 규칙은 **ETT 결과 파일이 이미 일부 생성된 뒤에 commit됐다.** 결과 수치를 열기 전에 등록했다는 서술과는 양립한다.

작성자의 과거 열람 여부를 독립적으로 완전히 증명할 수는 없다. 제공된 운영 기록에서 그 서술을 반박하는 근거는 발견하지 못했다.

---

# 8. CE-02 상세 — 시험 구간 접근 회귀

## 8.1 등록 실행 경로

| 경로 | 확인 결과 |
|---|---|
| ETT 학습 | `train_forecast.py:319–336`에서 VAL_ONLY를 켜고 realpath root를 설정한 뒤 train·val만 생성 |
| ETT 평가 | `eval_qa36.py:99–114`에서 등록 쌍과 root를 확인하고 val만 생성 |
| 데이터 factory | `data_factory.py:23–27`에서 미등록 데이터·파일·split 거절 |
| 시간별 ETT | `data_loader.py:125–143`에서 split 경계 결정 후 제한 읽기 |
| 분기별 ETT | `data_loader.py:219–235`에서 동일한 방식으로 제한 읽기 |
| build d1 | `check_qa36_build.py:600–641`의 합성 파일에만 전체 읽기 경로 사용 |
| build d2 | `check_qa36_build.py:642–658`에서 실제 파일은 VAL_ONLY만 사용 |
| 판정기 | 평가·학습 기록을 읽고 CSV 원본에는 경로·파일 상태 검사만 수행 |
| 독립 재계산 | 기록과 저장 이력만 사용하며 ETT 원본 CSV loader 호출 없음 |

`read_head()`의 `buffering=0`과 남은 newline 수 이하만 읽는 방식도 유지됐다.

## 8.2 등록 byte와 window

run3 `qa36v3/check_build.txt:92–95`에서 확인한 기존 점검 결과다.

| 데이터 | split | 행 | byte = rchar | window |
|---|---|---:|---:|---:|
| ETTh1 | train | 8,640 | 1,282,029 | 8,449 |
| ETTh1 | val | 11,520 | 1,711,301 | 2,785 |
| ETTm1 | train | 34,560 | 5,128,515 | 34,369 |
| ETTm1 | val | 46,080 | 6,846,442 | 11,425 |

`qa36_driver.py:91–97,721–738`의 기대값과 모두 일치한다.

실제 원본 파일은 stat·realpath만 확인했다.

| 파일 | 크기 | 상태 |
|---|---:|---|
| ETTh1.csv | 2,589,657 byte | 일반 파일, symlink 아님, nlink 1 |
| ETTm1.csv | 10,360,719 byte | 일반 파일, symlink 아님, nlink 1 |

**등록된 경로와 현재 파일 상태에서 시험 구간 접근 회귀는 발견하지 못했다.**

현재 실행은 정정 1 loader를 사용한다. 정정 2에서 추가된 파일 자체의 symlink 거절이 실행 중인 process에 소급 적용되는 것은 아니다.

또한 build d2 통과는 실제 24개 학습 process 각각의 읽기 기록이 모두 같다는 증명까지 제공하지 않는다. 그 부분은 최종 원자료 감사에서 확인해야 한다.

---

# 9. CE-03 상세 — 폐기 attempt 부작용

문서 `38345`를 코드로 확인했다. 폐기 attempt의 파일 내용은 확인하지 않았다.

`qa36_driver.py:459–482`에서 다음 조건이면 `interrupted()`가 호출된다.

- `self.all_jobs`에 포함
- DONE·FAILED 없음
- 살아 있는 process 또는 lock 없음
- attempt 존재
- 최신 attempt에 기존 check 없음
- `finished()`가 거짓

이 경우 `434–436`행에서 `check.json`을 쓴다.

따라서 문서의 부작용은 **조건부로 사실**이다. MIT-BIH만 `--only`로 지정했다면 해당 ETT job은 신규 launch 목록에 들어가지 않는다.

다만 정정 2 driver의 ETT suite는 `qa36w`이고 최초 등록 driver의 ETT suite는 `qa36v`다. 다른 checkout의 과거 state를 복구할 때 `self.log_root()`가 원래 실행 위치를 자동으로 복원하는 구조도 아니다.

**run1과 run2의 기존 state에 정정 2 학습 driver를 새로 시작할 이유가 없다.** 사용자가 제시한 현재 운영 계획이 적절하다.

---

# 10. CE-04·05 상세 — 정상 평가 오탐 검토

## 10.1 사건 행 수와 적용 수

근거는 `eval_qa36.py:126–140,311–365,380–429`, `retrieval.py:105–136`, `model.py:1855–1871`이다.

점수 행렬의 형태는 다음과 같다.

\[
[T_h,\ B',\ heads,\ N,\ N]
\]

MIT-BIH의 \(B'\)는 표본 수다. ETT는 `B × C`로 펼치므로 표본 수의 7배다.

따라서 사건 분석의 query 행 수는 다음과 같다.

| 과제 | 계산 | 기대 행 수 |
|---|---|---:|
| MIT-BIH | 4 × 15,323 × 1 × 8 × 24 | 11,768,064 |
| ETTh1 | 4 × 2,785 × 7 × 2 × 24 | 3,743,040 |
| ETTm1 | 4 × 11,425 × 7 × 8 × 24 | 61,420,800 |

manifest와 합성 기록에서도 동일한 값을 확인했다.

추가한 다음 조건은 실제 평가 구현에서 성립한다.

- A와 B는 `c1 == 0` 및 `c1 > 0`으로 서로 배타적이다.
- 두 사건 모두 eligible에 포함된다.
- `eligible ≤ rows × N`이다.
- 사건 양수와 해당 사건이 있는 행 수 양수는 동치다.
- draw마다 적용 건수는 행별 `min(사건 수, 비사건 eligible 수)`의 합으로 동일하다.
- 사건 0건이면 대조 질량 네 값이 모두 0이다.
- `change`의 정확한 key는 `mem_rel`, `score_rel`, `feedback_rms`, `U_rms`다.

### B 적용 수 증명

한 행의 eligible 수를 \(n\), B 사건 수를 \(b\)라 하면 `event_masks()`에 의해

\[
n\ge2,\qquad b\le\lceil n/4\rceil.
\]

\(n\ge2\)인 모든 정수에서

\[
2\lceil n/4\rceil\le n.
\]

따라서

\[
n-b\ge b,\qquad \min(b,n-b)=b.
\]

동점 처리 역시 `cnt_ge` 조건 때문에 상위 후보 수가 위 상한을 초과하지 않는다.

**문서 §3의 B 적용 수 증명은 정확하다.** 정상적인 B 사건 결과를 이 조건 때문에 거절할 이유는 없다.

## 10.2 에너지 계산과 상대 허용오차

`utils.py:398–412`와 `qa36_driver.py:758–761`은 동일한 순서로 다음 연산을 수행한다.

\[
E_{\mu J}=
\frac{(0.9\times10^{-12})AC+(4.6\times10^{-12})MAC}{10^{-6}}.
\]

설치된 syops의 `engine.py:106–113,207–227,337`에서 누적과 평균 연산은 NumPy의 기본 부동소수 배열을 사용한다.

`eval_qa36.py:291–294`는 같은 AC·MAC 값으로 에너지를 계산하고 각 값을 Python float로 기록한다.

현재 경로에서 별도의 torch float32 에너지 재계산이나 CSV 반올림을 거치지 않는다. 정상적인 유한한 값에 대해 상대 허용오차 `1e-12`가 불필요하게 엄격하다는 근거는 발견하지 못했다.

`energy.py:35–36,147–160`의 neuron 9개 key도 driver와 일치한다.

D에는 활성 Neocortex가 없으므로 `rho_neo`는 문자열 `'None'`이다. `eval_qa36.py:294,302–307`의 변환도 이 문자열을 보존한다.

## 10.3 실제 JSON 형식

| 필드 | 실제 생성 위치 | 형식 | 판정 |
|---|---|---|---|
| MIT-BIH `n` | `eval_qa36.py:195–203` | `int(conf.sum())` | 일치 |
| 혼동행렬 | `eval_qa36.py:196–203` | 정수 배열의 `.tolist()` | 일치 |
| ETT `n` | `eval_qa36.py:172–189` | `numel()` 정수 누적 | 일치 |
| `seed` | `eval_qa36.py:566` | int | 일치 |
| `n_tokens` | `eval_qa36.py:567` | int | 일치 |
| 최상위 `params` | `eval_qa36.py:567` | int | 일치 |
| energy의 `params` | `eval_qa36.py:292` | **float** | driver가 수치형으로 허용 |
| `n_samples` | `eval_qa36.py:275–293` | `x.shape[0]` 정수 누적 | 일치 |
| `rr_r` | `model.py:1619` | int | 일치 |
| `trained_depth` | `eval_qa36.py:565`, `retrieval.py:169–176` | int | 일치 |
| 사건 개수 8개 | `eval_qa36.py:380,393–402` | int | 일치 |
| `applied_n`, `total_n` | `eval_qa36.py:356,365,383,412,420` | int | 일치 |
| dep `n_tokens`, `n_pre` | `eval_qa36.py:452–453,483` | int | 일치 |
| ETT last·best `n` | `train_forecast.py:268` | int | 일치 |

특히 energy 내부의 `params`가 float라는 점은 문제가 되지 않는다. `energy_problem()`이 `jint()`를 요구하는 대상은 최상위 평가 params다.

## 10.4 등록 분석 조합

| 과제 | 조건 | 분석 | job 수 |
|---|---|---|---:|
| MIT-BIH | F 16/8 | base, energy, dep, zeroshot | 3 |
| MIT-BIH | 나머지 F, S, M | base, energy, dep | 42 |
| MIT-BIH | fb, nou | base, energy, rsweep, events | 6 |
| MIT-BIH | inj, D | base, energy | 18 |
| ETT | F | base, energy, zeroshot | 6 |
| ETT | fb, nou | base, energy, rsweep, events | 12 |
| ETT | inj | base, energy | 6 |
| **합계** | | | **93** |

`fb/nou`의 `energy_r0`, r=0–5 sweep, F의 zero-shot r=1–5, MIT-BIH dep의 5개 순열과 flip, D의 `self_check_equal=None`도 실제 작성 방식과 대응한다.

등록 manifest의 **93개 모두에 대해 시험 코드의 정상 합성 기록을 생성하여 `crosscheck_eval()`을 검사했고 거절은 0건**이었다.

다만 이 합성 시험은 실제 모델에서 출력된 JSON을 가져온 시험과 구분해야 한다. 실제 출력 형식은 위의 소스 대조를 통해 추가로 확인했다.

---

# 11. CE-07 상세 — K와 config.pt

## 11.1 K의 의미

**CE-07의 K는 `val_per_epoch`, 즉 epoch당 validation 횟수다.**

`train_forecast.py:408–417`에 K의 정의가 명시되어 있다. K가 1보다 크면 epoch 내부 validation도 best checkpoint와 early stopping에 참여한다.

등록 설정 K=1에서는 내부 hook이 없으며 epoch 끝에서만 validation한다.

ETT의 token stride와는 별개의 설정이다.

## 11.2 실효 stride와 padding

사용자가 제시한 해석이 맞다.

`model.py:698–699,702–723`에 따라

- `patch_size = 8`
- `token_step = 0`
- `token_pad = 0`
- `token_lpad = 0`
- 실효 stride = `8 // 2 = 4`
- 기본 경로에서 오른쪽에 한 stride만큼 replication padding 적용

따라서 token 수는

\[
(96-8)/4+1+1=24.
\]

`token_pad=0`이라고 해서 기본 경로에 오른쪽 padding이 없는 것은 아니다.

## 11.3 저장 config의 필수 key

`config.py:78,98,146,282–305,571–581,601–608`, `train.py:350,369–372`, `train_forecast.py:51–60,310–315,474`를 대조했다.

| key | MIT-BIH | ETT | 저장 근거 |
|---|---|---|---|
| `val_per_epoch` | 1 | 1 | 공통 parser 기본값 |
| `attn_scale_mult` | 1.0 | 1.0 | 공통 parser 기본값 |
| `hippo_T` | 4 | 4 | 등록 argv |
| `num_heads` | 8 | ETTh1 2, ETTm1 8 | `-nh` parser |
| `token_step` | cell별 stride | 0 | 공통 parser |
| `token_pad` | 1 | 0 | 등록 argv 또는 기본값 |
| `token_lpad` | cell별 지정값 | 0 | 등록 argv 또는 기본값 |
| `features` | 검사 대상 아님 | M | forecast parser 후 Config에 복사 |

`Config.set_args()`는 parser의 값을 객체에 복사하고 위 key를 삭제하지 않는다. `save_arg()`는 객체의 설정값을 dict로 저장한다.

ETT의 `features`도 `vars(fc)`에서 복사된 뒤 저장된다.

**추가한 key가 실제 등록 학습 코드에서 저장되지 않아 정상 job이 일괄 거절될 위험은 발견하지 못했다.**

run3 `check_cmd.txt:10–13`도 k5a 전체 parser 검사, k5b 33개 비교, k6 48/48의 통과를 기록한다.

---

# 12. 판정기 출처와 독립 재계산

## 12.1 `sources.json`

`summary_qa36.py`가 아니라 실제 대상인 `summarize_qa36.py:224–253,274–317` 기준으로 확인했다.

| 출처 | 요구값 |
|---|---|
| MIT-BIH 학습 | run1 `29956f7e8…` |
| MIT-BIH 첫 평가 | run1에 보존된 v1 평가 |
| MIT-BIH 공식 재평가 | 실제 재평가 checkout HEAD와 평가 JSON의 source 일치 |
| ETT 학습 | run2 `bc4aa3939…` |
| ETT 평가 | run2 학습 source와 동일 |
| 판정기 | 실제 판정기 checkout HEAD |
| manifest | 등록 SHA와 동일 |
| v2 평가 코드 | `8e7005a96ac8…` |

문서 §2·§7의 과제별 source 분리는 구현됐다.

실제 JSON에는 축약 commit이 아닌 **40자리 전체 commit hash**를 사용해야 한다. `git_head()`가 전체 HEAD를 반환하고 문자열 전체를 비교하기 때문이다. `nsmt`와 `reeval_nsmt`에는 각 checkout의 `NSMT/` 경로가 들어가야 한다.

CF-01·03을 후속 commit에서 고칠 경우 실제 재평가 checkout과 `judge_source`를 그 변경에 맞춰 기록해야 한다. 기존 ETT의 source는 그대로 유지할 수 있다.

## 12.2 깨끗한 checkout

`qa36_driver.py:120–132`는 `rev-parse`, `status`, `ls-files` 실패를 모두 거절한다. 추적 파일 변경과 NSMT 아래 미추적 Python 파일도 거절한다.

미추적 텍스트 결과·queue 폴더는 허용한다. 현재 세 checkout은 이 조건을 충족한다.

## 12.3 CE-10 provenance

`qa36_driver.py:1092–1101`은 다음을 계산한다.

- 저장 run 폴더
- 저장 이력 SHA-256
- 신규 이력 SHA-256
- byte 동일 여부
- ETT는 `best_epoch.txt`에 대해서도 같은 정보

`summarize_qa36.py:330–332`가 이를 최종 provenance에 보존한다.

최초 MIT-BIH driver의 check에 SHA가 없더라도 판정기가 원자료에서 재계산하므로 CE-10은 해결됐다.

## 12.4 독립 재계산의 독립성과 규칙 일치

`recompute_qa36.py:28–34`에는 표준 라이브러리만 있다. selftest에서 `tempfile`을 추가로 import한다.

**판정기·driver·재평가 관리자 import는 없다.**

| 항목 | 일치 여부 |
|---|---|
| MIT-BIH 3-seed 문턱 | 일치 |
| 채택 기준 | 일치 |
| 반올림 구간 판정 | 일치 |
| ETT 6쌍·4쌍 문턱 | 일치 |
| 사건 A/B의 방향 및 전 run 존재 조건 | 일치 |
| stride-8 최대·단조·양수 label | 일치 |
| ETT 저장 이력 독립 탐색 | 별도 구현 확인 |
| ETT 재인증 문구·마지막 시도·상한 초과 | 기본 규칙 일치 |
| MIT-BIH 사건 v1/v2 비교 | **불일치 — CF-02** |
| 0 분모 | **불일치 — CF-06** |
| 재현 이력 전체 보류 | **불일치 — CF-06** |
| 의존도 보고 평균 | **불일치 가능 — CF-07** |
| rc 0이고 compare 없음 | 재계산은 최종 제외, 관리자는 재시작 시 비교 가능 |
| 원자료 완료 인증의 범위 | 재계산 쪽이 더 좁음 |

독립적인 구현이라는 요건은 충족하지만, 현재 상태의 독립 재계산 결과를 공식 교차 검증 결과로 인정하기는 어렵다.

---

# 13. 정정 2 문서 사실 확인

## 13.1 시각과 개수

| 문서 기록 | 확인 결과 |
|---|---|
| CE 시작·종료 | `CE/run.txt`의 23:16:51–23:25:29 일치 |
| ETT 최초 launch | 23:15:51 일치 |
| ETT 24개 launch | 23:15:51–23:15:54, 24개 확인 |
| ETT early gate PASS | 23:19:15 일치 |
| 00:00 ETT DONE 2 | 일치 |
| 00:00 MIT-BIH DONE 43 | 43번째가 00:00:03.854, 분 단위 일치 |
| 두 과제 FAILED 0 | 정정 commit 시점 일치 |
| 정정 2 commit | 00:01:59 KST |
| 정정 2 annotated tag | 00:02:00 KST |
| run3 manifest 생성 | 파일 시각 00:03:28 |
| run3 점검 | 00:03:46–00:06:33, 모두 exit 0 |
| run2 build 종료 | 파일 시각 23:14:36 일치 |

launch 기록 구조를 확인한 시점에는 MIT-BIH 61개와 ETT 24개의 `a1/launch.json`이 존재했다. 확인한 해당 job에 중복 launch 기록은 없었다. 실행 중인 전체 69개의 최종 상태는 아직 판단 대상이 아니다.

## 13.2 파일 SHA

문서 `38393–38397`의 앞 12자리 SHA를 모두 대조했다.

| 파일 | SHA-256 앞 12자리 | 결과 |
|---|---|---|
| qa36_driver.py | `141c7fba6ebd` | 일치 |
| qa36_reeval.py | `43641b6cc234` | 일치 |
| summarize_qa36.py | `f1064ac69f4b` | 일치 |
| test_qa36_checks.py | `97130e0bce93` | 일치 |
| test_summarize_qa36.py | `ef806fbfcb23` | 일치 |
| check_qa36_cmd.py | `fba909666d30` | 일치 |
| data_loader.py | `c8e2188435c6` | 일치 |
| check_qa36_build.py | `41451d7cbdbа` | 일치 |
| recompute_qa36.py | `af8ebb066623` | 일치 |
| eval_qa36.py | `8e7005a96ac8` | 일치 |
| retrieval.py | `ef9d1b650e99` | 일치 |
| train_forecast.py | `6235b6e2f3b9` | 일치 |
| data_factory.py | `e5e84457b17e` | 일치 |

`check_qa36_build.py`의 실제 SHA 전체는 `41451d7cbdbaf387892a129a2685be3012ab0a57c8abc0a8b482c4c11844fa5d`다.

## 13.3 시험 기록

| 시험 | run3 기존 기록 | 이번 감사 직접 확인 |
|---|---|---|
| `test_qa36_checks.py` | **247 PASS** | 메모리 실행 가능한 225개 PASS |
| `test_summarize_qa36.py` | **99 PASS** | 메모리 임시 파일로 99개 PASS |
| `recompute_qa36.py --selftest` | **SELFTEST ALL PASS** | 메모리 임시 파일로 PASS |
| `check_qa36_cmd.py` | ALL PASS | 코드와 저장 출력 대조 |
| `check_qa36_build.py` | **55 PASS** | 저장 출력의 PASS 55개 확인 |
| run2 build | **55 PASS** | 저장 출력의 PASS 55개 확인 |

추가로 실시한 합성 검사는 다음과 같다.

- 등록 93개 분석 조합의 정상 기록에 대한 `crosscheck_eval()` 전수 검사
- 재평가 rc 137·1·3, rc 유실, tmp 4, 미작성 compare의 우선순위
- 사건 A의 적용 건수 0과 양수 질량 반례
- 제외 gate 시도 소진
- GPU 조회 중 STOP 생성
- v1/v2 사건 dict 비교 차이
- 판정기와 독립 재계산의 0 분모 차이
- 의존도 집계의 1 ULP 차이

모든 직접 시험은 등록된 실측 지표와 무관한 합성 입력으로 수행했다.

## 13.4 smoke

다음 원본 경로는 이 감사 환경에서 존재하지 않았다.

```text
/dev/shm/claude_scratch_29521dc8/qa36/reeval2
/dev/shm/claude_scratch_29521dc8/qa36/reeval3
/dev/shm/claude_scratch_29521dc8/qa36/reeval4
/dev/shm/claude_scratch_29521dc8/qa36/build_c3b.out
```

따라서 문서 §4의 다음 서술은 직접적으로 재확인하지 못했다.

- 기존 smoke 평가 14개의 v3 검사 통과
- reeval2의 2/2
- reeval3의 6/6 및 추가 1/1
- reeval4의 관리자 SIGTERM 후 인계
- D의 group SIGKILL 후 r2 완료
- 개발 checkout의 23:59:12 build 통과
- 최초 52 PASS 뒤 실패한 개발 build

서술된 동작은 코드 경로와 양립한다. 특히 reeval4에서 관리자가 살아 있는 동안 D의 group SIGKILL을 처리하는 경로는 정상적으로 설명된다.

다만 해당 smoke가 CF-01·03의 추가 장애 창까지 검증한 것은 아니다.

---

# 14. 사전 등록 규칙 유지 여부

등록 `37818–37861`, 정정 1 `38019–38052`, 정정 2 `38201–38234`와 실제 diff를 대조했다.

다음은 변경되지 않았다.

- MIT-BIH ±0.5 %p와 2/3 방향 조건
- MIT-BIH 채택 기준 +0.1 %p 및 에너지 1.5배 이하
- ETT ±1%와 4/6 방향 조건
- 사건 A·B 정의와 restore·대조 방향
- 사건 유용성에 필요한 MIT-BIH 3/3, ETT 6/6 조건
- 대조 draw seed 1000–1002
- 순열 seed 2000–2004
- stride-8 최대·엄격 단조 label
- 해석 규칙 (a)–(f)
- 연구 조건과 학습 깊이
- 예상 E1–E12의 내용

예상 채점의 단위 수도 유지된다.

| 예상 | 단위 수 |
|---|---:|
| E1 | 2 |
| E2 | 8 |
| E3 | 10 |
| E4 | 4 |
| E5 | 4 |
| E6 | 2 |
| E7 | 3 |
| E8 | 2 |
| E9 | 6 |
| E10 | 4 |
| E11 | 10 |
| E12 | 3 |
| **합계** | **58** |

정정 2의 ETT 재인증은 완료 인증 규칙의 보완으로 판단한다. 연구 질문이나 효과 크기의 판정 기준을 변경한 것은 아니다.

다만 독립 재계산의 CF-02·06이 실제 채점 대상과 분모를 바꿀 수 있으므로 구현 수정이 필요하다.

### CE-11 정정 세 문장

| 정정 | 확인 |
|---|---|
| 이웃 4쌍 → 3쌍 | `summarize_qa36.py:189`의 `range(3)`과 일치 |
| 재시도 최대 2회 → 최초 포함 총 2회 | `qa36_reeval.py:49,309`와 일치 |
| ETT 주 지표 shuffle 설명 | `data_factory.py:30–31`, `train_forecast.py:199–213,482–485`, `eval_qa36.py:112–114`와 일치 |

세 가지 모두 해결됐다.

---

# 15. 확인하지 못한 사항과 감사 범위

다음 사항은 최종 결과 감사에서 별도로 확인해야 한다.

- 실제 MIT-BIH 69개와 ETT 24개의 완료 여부 및 평가 값
- 실제 저장 `config.pt` 93개의 내용
- 실제 ETT 학습·평가별 읽기 기록 전체
- 실제 GPU의 모든 연산 재현성과 에너지 허용오차 통과 여부
- 최초 평가와 공식 재평가의 완전 일치
- QA15·QA21 재현 이력 33개의 실제 byte 일치
- 실제 재인증 대상의 존재 여부와 개별 출처
- 실제 호스트 wrapper와 worker의 fd 9 상속
- `/dev/shm` smoke 원본
- 정정 작성자의 과거 열람 범위 전체
- 최종 연구 판정 및 58개 예상 채점 결과

읽기 전용 조건을 지키기 위해 임시 디렉터리를 사용하는 허용 시험은 파일 작업을 메모리로 대체했다. `test_qa36_checks.py`의 실제 bash·flock 및 데이터 loader 시험은 직접 실행하지 않았다. `check_qa36_cmd.py`도 코드와 기존 출력으로 확인했다.

학습·평가·GPU 코드를 실행하지 않았다. ETT CSV와 MIT-BIH test CSV를 열지 않았다. 등록 job의 validation 지표, 평가 에너지, firing rate, FAILED 이유와 check의 상세 결과를 열람하지 않았다.

폐기된 실험 자료와 run1의 폐기 ETT a1 결과를 근거로 사용하지 않았다.

파일 수정, 문서 append, Git commit·tag·push, 실행 중인 process 조작을 수행하지 않았다.

---

# 16. 최종 권고

1. **MIT-BIH 69개와 ETT 24개 학습은 현재 상태로 계속한다.** 기존 driver를 교체하거나 재학습할 이유는 발견하지 못했다.
2. **MIT-BIH 공식 재평가 전에 CF-01과 CF-03을 수정한다.** 확정 불일치 보존과 마지막 interrupted 시도의 자동 재시도가 핵심이다.
3. 공식 재평가의 계산 코드는 현재 SHA를 유지할 수 있다. 관리 코드의 수정 출처는 별도로 기록한다.
4. 결과 판정 전에 CF-02를 반드시 수정한다. 현재 독립 재계산은 정상적인 MIT-BIH 사건 분석 6개를 제외한다.
5. CF-05·06·07을 보완하고, 재현 33개 전체 보류 및 독립 비교의 종료 조건을 명확히 한다.
6. ETT 재인증 규칙은 유지한다. 실제 재인증 시에는 실패 항목과 상한 초과 항목의 대응까지 확인한다.
7. 수정된 관리·판정·재계산 코드로 합성 시험을 다시 수행한 뒤 공식 평가 및 결과 감사로 진행한다.

**CF의 결론은 수정 후 승인이다.** 현재 학습의 유효성을 부정할 근거는 없다. 공식 재평가 착수와 최종 결과 인증에는 각각 별도의 수정 사항이 남아 있다.