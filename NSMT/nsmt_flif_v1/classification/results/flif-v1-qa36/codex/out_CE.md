# CE 확인 감사 — qa36 / E38

## 종합 판정 — **수정 후 승인**

**현재 학습을 중단하거나 다시 시작해야 할 근거는 발견하지 못했다.** 다만 MIT-BIH 공식 재평가에는 불일치 확정 기록을 잃을 수 있는 재시작 문제가 남아 있다. 공식 재평가 전에 수정해야 한다.

| 대상 | 판정 |
|---|---|
| ETT 24개 학습 | **계속 진행 가능** |
| MIT-BIH 69개 학습 | **계속 진행 가능** |
| MIT-BIH 공식 재평가 | **CE-01 수정 후 착수** |
| 반복 검색 모델 및 학습식 | 승인 가능 |
| v2 완료 검사·최종 판정 | 아래 P2 보완 후 승인 |
| 연구 결과 및 예상 채점 | 실제 결과와 33개 재현 이력 확인까지 보류 |

이번 감사의 발견 사항은 **P1 1개, P2 6개, P3 5개**다.

CD에서 제기된 핵심 반례 대부분은 수정됐다. 특히 등록된 ETT 데이터 접근 경계, v1과 v2의 출력 필드 대응, 단조 구간 판정, b6의 실제 가중 손실 적용은 확인됐다.

---

## 1. 감사 범위와 독립 확인 결과

| 확인 항목 | 결과 |
|---|---|
| 정정 checkout HEAD | `bc4aa3939bd9059bd216665a25864281b537575e` |
| 부모 commit | `29956f7e8ed1656d6bea3824987c20a0bca099f4` |
| 두 등록 tag | 각각 해당 commit과 일치, annotated tag |
| 정정 checkout | detached HEAD, 추적 파일 변경 없음 |
| MIT-BIH 실행 checkout | `29956f7e8`, 추적 파일 변경 없음 |
| 두 checkout의 NSMT 아래 미추적 `.py` | 발견되지 않음 |
| 등록 대비 변경 | Python 12개, 문서 1개 |
| CD snapshot | 대응하는 변경 파일 11개 모두 snapshot SHA 및 `stable=true` 확인 후 비교 |
| 정정 문서 §9의 파일 SHA | 12/12 일치 |
| 새 파일 2개 | 모두 정정 commit에 포함 |
| 등록·MIT 실행·ETT 실행 manifest | byte 동일 |
| MIT-BIH `--only` | 69/69, 순서까지 일치 |
| ETT `--only` | 24/24, 순서까지 일치 |
| ETT 신규 launch | 24개 모두 a1, manifest 순서 일치 |
| 등록 겹침 집합 | MIT-BIH 27 + ETT 6 = 33개 정확히 일치 |
| `test_summarize_qa36.py` 직접 실행 | **75 PASS** |
| `test_qa36_checks.py` 파일 생성 전 순수 검사 직접 실행 | **95 PASS** |
| 별도 합성 판정 시험 | 전체 성공 및 하나씩 누락한 94개 경우 모두 정상 |
| 독립 단조 구간 계산 | 6,561개 조합에서 불일치 0건 |
| v1과 v2 출력 필드의 독립 소스 분석 | 추가 경로 13개, 누락 0개, 초과 0개 |

등록 manifest SHA-256은 다음과 같다.

```text
972b0ed9b370702a7edb5e121debdaff7934e0febe75dd1b4b16e7741b3736ba
```

CD snapshot은 주 checkout의 `classification/results/assessment/20261227T124040Z-e7895001/dev/`에서 확인했다. `data_factory.py`는 그 snapshot에 없으므로 등록 commit과 직접 비교했다.

이하 코드 경로는 `NSMT/nsmt_flif_v1/classification/` 기준이다. `등록`과 `정정`은 모두 `docs/MODI_PROJECT_LOG.md`를 가리킨다.

---

## 2. CD 항목별 수정 감사표

| CD 번호 | 요지 | 수정 위치(file:line) | 판정 | 남은 문제 |
|---|---|---|---|---|
| CD-01 | VAL_ONLY의 클래스·파일·폴더 제한 | `train_forecast.py:319–327`, `eval_qa36.py:99–112`, `../forecasting/data_provider/data_factory.py:23–27`, `data_loader.py:76–87,916–927`, `scripts/qa36_driver.py:188–194` | **부분** | 등록 24개는 정상. 독립적인 등록 root 확인과 파일 자체의 실제 경로 검증이 부족함 |
| CD-02 | gate 실패 후 STOP 복원 | `qa36_driver.py:302–388,415–471` | **부분** | 기록된 실패는 복원됨. driver 중단 중 끝난 attempt의 미점검 epoch-0 행과 `--only` 제외 gate는 누락 가능 |
| CD-03 | 재평가 원본 완전성·불일치 처리 | `eval_qa36.py:486–523,548–554,593–603`, `qa36_reeval.py:57–110,157–214`, `qa36_driver.py:94–124`, `summarize_qa36.py:206–252` | **부분** | 출력 필드 대응은 정확함. rc 기록 전 중단 시 확정 불일치가 재시도될 수 있음 |
| CD-04 | 평가 분석 내부 정합성 | `qa36_driver.py:556–597,632–827,932–951` | **부분** | 사건 수·질량·비용·설정에 추가 반례가 있고 정상적인 syops 결과의 오탐 가능성도 있음 |
| CD-05 | 저장 이력 byte 동일성 및 전체 보류 | `qa36_driver.py:314–322,521–527,952–961`, `summarize_qa36.py:64–68,286–312,406–410` | **부분** | byte 비교와 전체 보류는 해결. MIT-BIH의 재계산 SHA가 최종 산출물에 보존되지 않음 |
| CD-06 | 단조 판정 과보류와 8/8 양수 판정 | `summarize_qa36.py:161–180` | **해결** | 독립 구간 계산과 일치 |
| CD-07 | 중복 launch·잠금·원자적 rc·종료 코드 | `qa36_driver.py:140–174,245–290,415–485,975–976` | **부분** | 실제 자식 실행 중 중복 위험은 크게 줄었음. 잠금 획득 전의 좁은 창과 종료 코드 전달 문제가 남음 |
| CD-08 | b6의 실제 가중 CE 및 nou 검사 | `check_qa36_build.py:226–248,346–382` | **해결** | 실제 fold 가중 방식과 일치. 합성 입력에 대한 검사라는 범위는 유지 |
| CD-09 | 불완전한 그룹의 사건별 run 보고 | `summarize_qa36.py:273–275,333,365,456–506,534–549` | **해결** | 정상 입력 및 개별 누락 시험 통과 |
| CD-10 | D 손실 및 연구 해석 한계 | 정정 `37928–37934,38054–38075` | **해결** | 요구 한계는 모두 포함. ETT 주 지표의 shuffle 설명은 별도 정정 필요 |
| CD-11 | ETT 종료 기록 대조 | `train_forecast.py:452–488`, `qa36_driver.py:867–868,895–936` | **부분** | 등록 epoch·patience 및 출력 수치 대조 해결. K=1의 독립 검사와 일부 기록 형식 검사 부족 |
| CD-12 | F 이외의 neuron 설정 거절 | `retrieval.py:65–99`, `check_qa36_build.py:453–466`, `scripts/check_qa36_cmd.py:165–170,189–193` | **부분** | DH-SNN 반례 해결. attention scale과 일부 실제 모듈 조건은 여전히 허용 |
| CD-13 | 출처·추적 파일·예상 채점 분모 | `qa36_driver.py:82–91,188–200`, `summarize_qa36.py:184–207`, 정정 `38030–38052,38072,38151–38155` | **해결** | 58개 정의와 출처 한계 명시. 실제 채점은 결과 단계에서 확인 필요 |

**집계 — 해결 5개, 부분 8개, 미해결 0개.**

부분 판정에는 CD의 원래 반례가 수정됐지만 그 주변의 추가 반례가 새로 발견된 경우도 포함했다.

---

## 3. P1 — 공식 재평가 전에 수정 필요

### CE-01. 재평가 관리 프로세스가 종료되면 이미 확인된 불일치를 재시도할 수 있다

**근거**

- `eval_qa36.py:510–518,593–603`
- `scripts/qa36_reeval.py:57–82,157–175,180–204,250`
- `scripts/summarize_qa36.py:225–252`
- 정정 `37958–37964,38005–38007`

정상 종료 경로는 의도대로 구현됐다.

- 저장 결과 파일 누락은 exit 4다.
- 값 불일치는 `val_result_files='differs'`를 기록하고 exit 3이다.
- rc 0 이후 v1과 v2의 필드 불일치는 `compare.json`으로 확정한다.
- 위 확정 기록이 남아 있으면 재시도하지 않는다.

문제는 `eval.rc`를 평가 자식이 직접 기록하지 않고, 관리 프로세스가 `p.poll()`을 확인한 뒤 기록한다는 점이다.

#### 실패 시나리오

1. r1의 평가 자식이 저장 결과와 불일치를 확인한다.
2. `eval.json`을 원자적으로 저장한다. 내용에는 `'differs'`가 있다.
3. 자식이 exit 3으로 종료한다.
4. 관리 프로세스가 `eval.rc`를 기록하기 전에 종료된다.
5. 재시작한 `qa36_reeval.py`는 rc 없는 r1을 `interrupted`로 기록한다.
6. r2가 실행될 수 있다.
7. r2가 성공하면 판정기는 r2를 사용할 수 있다.

관리 프로세스의 반복 간격이 10초이므로 실제 장애 시나리오로 성립한다.

v1과 다른 분석값을 가진 완성된 r1 `eval.json`이 있으나 rc가 없는 경우도 같은 문제가 있다.

#### 독립 확인

파일을 만들지 않고 메모리에서 상태를 구성하여 실제 조회 함수를 검사했다.

| 합성 상태 | `latest_ok()` | `final_problem()` |
|---|---|---|
| r1 `eval.json='differs'`, rc 없음 | 없음 | **없음** |
| r1 rc 3 | 없음 | 확정 불일치 |
| r1 rc 3, r2 rc 0 및 비교 성공 | **r2 선택** | r1 확정 불일치 |
| PRECHECK_FAILED와 성공한 r2가 함께 있음 | **r2 선택** | 사전 확인 실패 |

마지막 두 상태는 정상적인 단일 실행이 직접 만드는 상태는 아니다. 손상·복구·수동 재개가 섞인 상태에서 판정기가 실패보다 성공을 우선한다는 반례다.

#### 수정 방법

1. 평가 자식 또는 독립 wrapper가 종료 상태를 원자적으로 기록하게 한다.
2. 재시작 시 rc가 없더라도 완성된 `eval.json`이 있으면 먼저 검사한다.
   - `'differs'`이면 확정 실패로 복원한다.
   - v1과 다른 필드가 있으면 확정 실패로 보존한다.
   - 성공을 증명할 rc가 없으면 자동 성공 처리하지 않는다.
3. `latest_ok()` 및 최종 판정에서 모든 시도의 확정 실패와 PRECHECK_FAILED를 성공보다 우선한다.
4. 불일치 확인과 종료 기록 사이의 중단을 단위시험에 추가한다.

**학습 영향:** 없음. ETT 학습과 MIT-BIH 학습은 계속 가능하다. MIT-BIH 공식 재평가와 그 결과 인증에만 영향을 준다.

---

## 4. P2 — 완료 인증 및 판정 전 보완

### CE-02. VAL_ONLY의 등록 데이터 폴더 제한이 호출자가 제공한 값을 다시 신뢰한다

**근거** `train_forecast.py:90–94,319–327`, `eval_qa36.py:99–112`, `../forecasting/data_provider/data_loader.py:29–30,76–87`, `qa36_driver.py:188–194,668–681`, `qa36_jobs.py:22–24`.

CD-01에서 제시한 두 직접 반례는 차단됐다.

- `custom + ETTh1.csv`는 거절된다.
- minute 클래스와 `ETTh1.csv`의 조합도 열기 전에 거절된다.

그러나 학습의 `VAL_ONLY_ROOT`는 다음과 같이 만들어진다.

```python
_ettdl.VAL_ONLY_ROOT = os.path.realpath(da.root_path)
```

이 `da.root_path`는 CLI의 `--root_path`에서 온 값이다. 잘못된 root를 전달해도 그 root 자체가 허용 root가 된다.

평가에서도 `--data`를 생략하면 `a.root_path`를 자기 자신과 비교한다.

또한 `_ett_raw()`는 폴더의 realpath와 파일명만 검사한다. 파일 자체가 다른 CSV로 연결된 symlink라면 실제 대상은 사전에 제한되지 않는다. 예를 들어 `ETTm1.csv`가 hourly 파일을 가리킬 경우 minute 행 수를 읽으려다 시험 구간을 지나갈 수 있다.

`reads_problem()` 역시 경로의 마지막 이름과 `rchar == bytes`만 검사한다. 등록 root와 등록 바이트 수를 독립적으로 비교하지 않는다.

합성 검사에서 `/other/ETTh1.csv`, `bytes=1`, `rchar=1`을 주고 나머지 행·날짜 기록을 맞추면 통과했다.

**현재 실행에 관한 확인**

- 등록 manifest SHA가 정확히 고정되어 있다.
- 24개 명령의 root placeholder와 데이터 쌍이 정확하다.
- 등록 경로의 두 CSV는 stat 및 realpath 기준 일반 파일이며 symlink가 아니다.
- 두 파일의 link count도 각각 1이다.

따라서 **현재 등록된 24개에서 시험 구간을 다시 읽는 근거는 발견하지 못했다.**

**수정 방법:** 공통 등록 경로 상수를 사용하고 실제 파일의 canonical path까지 열기 전에 대조한다. 허용 root 미설정도 공식 VAL_ONLY 경로에서는 거절한다. `reads_problem()`에 등록 경로와 prefix 바이트 수를 추가한다.

**학습 영향:** 현재 실행의 재학습 사유는 없다. 향후 재시작·별도 평가·잘못된 직접 호출에 대한 보호 문제다.

### CE-03. driver 중단 중 끝난 gate attempt의 epoch-0 불일치가 누락될 수 있다

**근거** `qa36_driver.py:201–206,302–323,349–378,415–465,472–484`, 등록 `37812–37815`.

CD에서 지적한 기록 이후의 재시작 창은 해결됐다. 그러나 기록이 생성되기 전의 창이 남아 있다.

#### 실패 시나리오

1. gate job이 epoch-0 행을 기록한다.
2. driver는 이미 종료되어 `gate_early.json`이 없다.
3. 학습이 실패하거나 wrapper가 종료된다.
4. 재시작 시 살아 있는 process가 없다.
5. `run()`은 해당 attempt를 `settle()` 또는 `interrupted()`로 처리한다.
6. `gate_early()`는 `self.running`에 있는 attempt에만 호출되므로 이미 존재하는 epoch-0 불일치를 검사하지 않는다.
7. 시도 횟수가 남아 있으면 신규 launch가 가능하다.

메모리 모의 상태 전이 시험에서 다음 결과를 확인했다.

| 상태 | 검사 결과 |
|---|---|
| 살아 있는 gate, epoch-0 불일치 | STOP |
| 이미 기록된 early 실패 | STOP |
| DONE이 있으나 check 없음 | STOP |
| check에 최종 불일치, DONE 미작성 | STOP 후 DONE |
| 최대 시도 소진 | STOP 후 FAILED |
| 종료된 gate, epoch-0 불일치, rc 없음 | **신규 launch 가능** |
| 종료된 gate, epoch-0 불일치, train rc 1 | **신규 launch 가능** |
| 실패한 gate가 `--only`에서 제외됨 | **그 gate의 기록을 검사하지 않음** |

`--smoke`에서 재현 gate를 건너뛰는 동작은 등록 의도와 일치한다.

기존 `STOP` 파일 자체는 `--only`와 무관하게 신규 launch를 차단한다. 문제는 STOP 복원이 필요한 경우다.

**수정 방법:** 시작 시 gate의 모든 기존 attempt를 순회하여 완성된 epoch-0 행이 있으면 검사한다. 공식 state에서는 `--only`와 별도로 해당 state의 gate를 복구한다. 신규 launch 직전에도 STOP 존재 여부를 다시 확인한다.

**학습 영향:** 현재 run2의 새 epoch-0 gate는 `qa36e/events.log:26`에서 **23:19:15 PASS**로 확인됐다. 지금 실행의 중단 사유는 없다.

### CE-04. 사건·대조 질량·비용의 잘못된 기록 일부가 완료 검사를 통과한다

**근거** `qa36_driver.py:717–756,783–811`, `eval_qa36.py:328–365,385–429`, `summarize_qa36.py:451–489`, `test_qa36_checks.py:88–143`.

`crosscheck_eval()`은 CD 당시보다 크게 개선됐다. 다음은 이번에 실제 순수 검사 함수에 합성 값을 전달해 통과시킨 반례다.

| 합성 오류 | 현재 결과 |
|---|---|
| `rows=0`, `rows_with_B=0`인데 B 사건은 5개 | 통과 |
| `applied_n=0`인데 `applied_abs>0` | 통과 |
| A 사건 0건인데 모든 draw의 `total_abs=0.0009` | 통과 |
| 동일한 AC·MAC 값에 임의의 큰 양수 energy | 통과 |
| `energy.neuron={}` | 통과 |
| `events.change={}` | 통과 |

특히 `matched_perturbation()`에서 적용 건수는 행마다 `min(사건 수, 비사건 자격 수)`로 결정된다. draw에 따라 변하지 않는다. 적용 질량은 달라질 수 있다.

또한 B 사건은 자격 key의 상위 1/4에 들어가는 조건 때문에 한 행에서 대조 key가 부족해질 수 없다. 따라서 B에서는 `applied_n == total_n`까지 검사할 수 있다.

**수정 방법**

- `rows`를 표본 수·채널 수·T_h·head 수·token 수로 재계산한다.
- `A+B ≤ eligible ≤ rows × N`, 사건 양수와 해당 행 수 양수의 대응을 검사한다.
- 0건이면 모든 draw의 적용·전체 질량도 정확히 0이어야 한다.
- draw 간 적용 건수와 B의 전체 적용을 검사한다.
- energy는 `utils.py:398–412`의 계산식과 대조한다.
- 판정기가 참조하는 neuron 및 사건 보조 필드의 존재와 유형을 검사한다.

**학습 영향:** 없음. 분석 결과의 인증에 영향을 준다.

### CE-05. 완료 검사를 통과한 평가가 최종 판정기를 중단시킬 수 있다

**근거** `qa36_driver.py:632–661,783–811,932–951`, `summarize_qa36.py:128–134,342–356,464–489`.

두 가지 독립 반례를 재현했다.

| 합성 입력 | 완료 검사 | 판정기 |
|---|---|---|
| ETT B 대조 3개 draw의 MSE·MAE가 모두 0 | 통과 | `ZeroDivisionError` |
| `ctl_mass.B0.applied_n`이 숫자 문자열 `"5"` | 통과 | `TypeError` |

완료 검사에서는 `int()`와 `float()`로 변환하여 값의 범위를 확인하지만 판정기는 원본 JSON 값을 직접 계산에 사용한다.

또한 ETT의 best·last `full_precision.json`은 유한성만 검사하므로 잘못된 음수 MAE나 best MSE가 통과하는 경우가 있다. last MSE만 평가 base와 추가 대조한다.

**수정 방법:** 정수·실수 필드는 실제 JSON 수치형인지 검사하고 bool을 제외한다. 비율의 분모가 0이면 해당 비교를 명시적으로 보류한다. 0인 측정값 자체도 보고할 수 있어야 한다. best·last 지표의 비음수성과 가능한 교차 대조를 추가한다.

**학습 영향:** 없음. 한 job의 잘못된 기록으로 전체 결과 파일 생성이 중단될 수 있다.

### CE-06. `syops_firing_rate ≤ 1`은 반복 호출 모델에서 보장된 불변식이 아니다

**근거**

- `qa36_driver.py:717–728`
- `eval_qa36.py:260–299`
- `retrieval.py:196–215`
- 설치 환경 `syops/ops.py:18–28,72–94,109–122`
- 설치 환경 `syops/engine.py:100–103,136–145,295–306`

설치된 syops 구현은 각 module의 hook 호출마다 rate를 누적한다. 이후 module별 누적값을 전체 모델의 forward 횟수로 나눈다.

fb·nou에서는 같은 Neocortex와 일부 BN·projection·MLP가 한 forward에서 두 번 호출된다. 따라서 개별 module의 누적 rate가 1을 넘을 수 있다. 전체 평균 역시 항상 1 이하라는 수학적 보장은 없다.

이것은 실제 등록 job의 rate가 1을 넘었다는 뜻은 아니다. 현재 실행의 해당 값은 열지 않았다.

**수정 방법:** 현재 syops의 원래 측정값은 보존한다. 1 초과를 즉시 FAILED로 만드는 조건은 구현상 보장되는 범위로 바꾸거나 별도 이상 표시로 처리한다. 실제 호출당 발화 비율이 필요하면 독립 측정값을 추가한다.

**학습 영향:** 가중치에는 영향이 없다. 정상 fb·nou job을 완료 검사에서 잘못 탈락시킬 수 있다. 이번 수정으로 생긴 오탐 위험이다.

### CE-07. 저장 설정 검사에서 ETT stride·padding·K와 attention scale이 빠졌다

**근거** `qa36_driver.py:814–827,856–868,895–925`, `config.py:78,282–305`, `model.py:702–724,1263–1272`, `retrieval.py:74–99`, `check_qa36_cmd.py:165–170,181–193`.

MIT-BIH의 patch·stride·padding과 S/M/D flag 대조는 개선됐다.

ETT는 patch와 데이터 및 입출력 길이를 검사하지만 `token_step`, `token_pad`, `token_lpad`를 대조하지 않는다.

다음 설정은 `cfg_problem()`을 통과했다.

```text
patch_size = 8
token_step = 4
token_pad = 1
token_lpad = 1
```

이 경우 token 수는 여전히 24개이므로 이후 `n_tokens` 검사도 구분하지 못한다. 왼쪽 문맥과 token 위치가 달라진다.

`val_per_epoch=2` 역시 `cfg_problem()`을 통과했다. 등록 명령은 기본값 1이지만 완료 검사가 이를 독립적으로 인증하지 않는다.

`attn_scale_mult`도 기본값 1 이외의 값이 `model.py:1265–1272`에서 실제 attention scale을 변경한다. 현재 `check_model`과 k6 모두 이를 명시적으로 제한하지 않는다.

**수정 방법**

- ETT 등록 설정의 실제 기본값 `token_step=0`, `token_pad=0`, `token_lpad=0`과 실효 stride 4를 검사한다.
- `val_per_epoch=1`을 별도 확인한다.
- k6과 저장 설정 검사에 `attn_scale_mult=1.0`을 추가한다.
- false가 예상되는 필드도 누락을 허용하지 않는다.

**학습 영향:** 현재 manifest에서 이 잘못된 설정은 발견되지 않았다. 저장 설정의 인증 문제다.

---

## 5. P3 — 운영 및 기록 정밀도

### CE-08. 실행 잠금 획득 전의 좁은 경쟁 창과 장기 생존 자식 처리

**근거** `qa36_driver.py:140–174,245–289,415–446`, `test_qa36_checks.py:332–352`.

현재 lock 구조는 실제 wrapper·학습 자식·평가 자식이 살아 있는 동안의 중복 실행을 방지하는 데 적절하다.

다만 잠금은 attempt별이며 wrapper가 시작된 뒤 획득한다. 이전 wrapper가 아직 식별 가능한 argv나 잠금을 갖기 전 driver가 비정상 종료되는 극히 좁은 창까지 원자적으로 보호하지는 않는다. a1과 a2의 `run.lock`은 서로 다른 파일이다.

또한 같은 사용자의 임의 process가 attempt 아래 경로를 인자로 갖고 있어도 `procs_of()`가 살아 있다고 판단한다.

**수정 방법:** job 단위 잠금을 launch 이전에 획득하여 wrapper에 전달하고, 장시간 rc 완료와 잠금 보유가 공존하면 경고를 남긴다.

**학습 영향:** 정상 경로 영향 없음. 실제 중복 launch는 발견하지 못했다.

### CE-09. 종료 코드 0의 의미가 모든 경로에서 유지되지 않는다

**근거** `qa36_driver.py:467–471,975–976`, `NSMT/scripts/queues/qa36e/launch_ett.sh:9–11`.

driver의 정상 반복문 종료 코드는 정확하다. 그러나 SIGTERM handler는 `sys.exit(0)`이며 launch script는 driver 종료 코드를 출력한 뒤 `echo`의 종료 코드로 끝난다.

자동 실행기가 shell 종료 코드만 보면 STOPPED나 실패를 성공으로 오해할 수 있다.

**수정 방법:** SIGTERM은 별도 종료 코드를 사용하고 shell은 driver의 rc를 저장하여 마지막에 그대로 반환한다.

**학습 영향:** 없음. 현재 script에는 자동 판정이 연결되어 있지 않다.

### CE-10. MIT-BIH 이력 SHA가 최종 판정 산출물에 보존되지 않는다

**근거** `qa36_driver.py:952–961`, `summarize_qa36.py:239–264,303–312`, 등록 v1 `qa36_driver.py:404–412`.

v2 `check_attempt()`는 원본과 신규 이력의 SHA를 계산한다. ETT는 이를 `check.json`에 기록한다.

MIT-BIH의 첫 `check.json`은 v1이 작성하므로 해당 SHA가 없다. v2 판정기가 다시 계산하지만 `decision.json`의 provenance에는 포함하지 않는다.

**수정 방법:** 최종 provenance에 겹침 33개 각각의 기준 경로, 원본 SHA, 신규 SHA, 동일 여부를 저장한다.

**학습 영향:** 없음. byte 동일성 판정 자체는 정상이다.

### CE-11. 정정 문서의 세 가지 표현이 코드와 다르거나 모호하다

| 정정 위치 | 확인 내용 | 권장 정정 |
|---|---|---|
| `38023` | stride-8 cell 네 개를 비교하는 이웃은 3쌍이다. 코드도 `range(3)`이다. | 이웃 4쌍 → 이웃 3쌍 |
| `38007` | `qa36_reeval.py:36,202`는 `MAX_TRIES=2`다. | 최초 1회 포함 최대 2회, 재시도 최대 1회 |
| `38071` | 주 지표를 쓰는 `train_forecast.py:482–485`는 shuffle되는 `val_dl`을 그대로 사용한다. | 주 지표는 shuffle된 validation 전체 원소 평균. 별도 `eval_qa36.py` 분석 loader는 shuffle=False |

세 번째 항목은 특히 구분해야 한다. 전체 창의 원소별 MSE와 조기 종료용 배치 평균 L1은 집계 방식이 다르다.

**학습 영향:** 기존 학습식·종료 규칙 변경은 필요하지 않다.

### CE-12. 재평가 사전 확인과 판정 출처 검사를 더 엄격하게 할 수 있다

**근거** `qa36_reeval.py:85–102,185–196`, `summarize_qa36.py:190–207,225–252`, `qa36_driver.py:82–91`.

`precheck()`는 비어 있지 않은 v1 dict와 `base`, `energy` 키의 존재를 검사한다. 실제 필드 구조까지 확인하지 않는다.

메모리 시험에서 다음 v1 평가가 사전 확인을 통과했다.

```json
{"base": {}, "energy": {}}
```

이 경우 정상 v2 평가와의 최종 필드 대조에서 탈락하므로 CD 당시처럼 최종 성공으로 잘못 인정되는 직접 반례는 해소됐다. 다만 불필요한 GPU 재평가가 실행될 수 있다.

추가로 판정기는 주어진 manifest의 SHA를 계산하지만 `REG_MANIFEST_SHA`와 직접 비교하지 않는다. `clean_problem()`도 `git status`와 `git ls-files` 자체의 실행 실패를 명시적으로 거절하지 않는다.

**수정 방법:** 재평가 전 등록 분석별 필수 구조와 결과 파일의 해석 가능 여부를 확인한다. 재시도 전에도 원본 상태를 다시 확인한다. 판정기에서 등록 SHA를 독립 검사하고 Git 검사 명령 실패도 오류로 처리한다.

**학습 영향:** 없음.

---

## 6. CD-01 상세 확인 — ETT 시험 구간 미열람

### 6.1 호출 경로

| 경로 | 확인 결과 |
|---|---|
| 학습 `train_forecast.py:45,319–327` | factory를 먼저 import하지만 dataset 생성 전 동일한 `data_provider.data_loader` 모듈의 VAL_ONLY를 설정한다. |
| 평가 `eval_qa36.py:99–114` | VAL_ONLY 및 root를 설정한 뒤 factory를 사용하여 val만 생성한다. |
| factory `data_factory.py:23–27` | 등록 dataset 이름·파일명·train/val 이외 거절 |
| hour `data_loader.py:106–124` | split을 결정한 뒤 `_ett_raw()` 사용 |
| minute `data_loader.py:198–216` | 같은 구조, minute 경계 사용 |
| 공통 `_ett_raw():76–87` | 클래스·파일명·설정 root·test split 검사 후 제한 읽기 |
| 다른 dataset class `916–927` | Custom, M4, 이상 탐지 5종, UEA, Pred 총 9종의 생성자를 진입 전에 차단 |
| 학습 종료 `train_forecast.py:482–485` | last·best 모두 validation loader 사용 |
| driver `qa36_driver.py:188–194` | 공식 실행의 등록 manifest SHA와 데이터 폴더 존재 확인 |

등록 실행의 import 순서 때문에 VAL_ONLY가 무효화되는 경로는 발견되지 않았다.

### 6.2 실제 읽기 경계

`data_loader.py:49–73`의 `read_head()`는 CD에서 검증한 알고리즘을 유지한다.

남은 newline 개수를 `r`로 두면 마지막 필요한 newline까지 최소 `r`바이트가 필요하다. 매번 최대 `r`바이트만 요청하므로 마지막 필요한 newline을 넘어 읽지 않는다. 이후 pandas는 메모리 버퍼를 받는다.

| 데이터 | train 행 | val 생성 시 행 | train 창 | val 창 |
|---|---:|---:|---:|---:|
| ETTh1 | 8,640 | 11,520 | 8,449 | 2,785 |
| ETTm1 | 34,560 | 46,080 | 34,369 | 11,425 |

제공된 run2의 `check_build.txt:92–93`에서 합성 파일 대조와 실제 파일의 제한 읽기 점검 모두 PASS를 확인했다. 기록된 바이트 수도 정정 `37970`의 네 값과 일치한다.

직접 CSV를 열어 재검증하지 않았다.

### 6.3 결론

**등록된 현재 파일과 명령에서 시험 행 접근 문제는 해결됐다.**

CE-02의 제한은 잘못된 root나 실제 파일 대상 변경에 대한 추가 방어 문제다. 현재 등록 실행에서 시험 구간에 접근했다는 증거는 없다.

---

## 7. CD-02·07 상세 확인 — gate, 재시작, 잠금

### 7.1 상태 전이

| 중단 또는 상태 | v2b 동작 | 판정 |
|---|---|---|
| early 실패 기록 뒤 STOP 없음 | `gate_guard()`가 STOP 복원 | 정상 |
| check 성공·저장 이력 불일치, DONE 전 | 재시작 `decide()`가 STOP 후 DONE | 정상 |
| DONE 뒤 STOP 없음 | check를 다시 읽고 STOP 복원 | 정상 |
| DONE인데 check 없음 | STOP 복원 | 정상 |
| gate FAILED | STOP 복원 | 정상 |
| gate 최대 시도 소진 | STOP 후 FAILED | 정상 |
| STOP과 미결정 job만 남음 | 신규 launch 없이 exit 3 | 정상 |
| 모든 job DONE | exit 0 | 정상 |
| 실패 포함 종료 | exit 2 | 정상 |
| smoke | gate 및 저장 비교 생략 | 정상 |
| driver 부재 중 실패한 gate의 미점검 epoch-0 행 | 누락 가능 | CE-03 |
| 실패 gate가 `--only`에서 제외 | 복원 대상에서 제외 | CE-03 |

문법상 유효하지만 dict가 아닌 `gate_early.json`도 `.get()`에서 예외를 일으킬 수 있다. 이 경우 신규 launch가 진행되지는 않지만 정상적인 STOP 복구 및 종료가 이루어지지 않는다.

### 7.2 fd 9 상속

`qa36_driver.py:277–287`의 wrapper는 다음 순서로 동작한다.

```bash
exec 9>>run.lock
flock -w 60 9 || exit 98
```

이후 학습과 평가를 같은 wrapper의 자식으로 실행한다.

확인한 Python 3.10 Linux 환경에서는 다음이 성립한다.

- shell이 연 fd 9는 학습·평가 Python process로 상속된다.
- ETT 학습의 `num_workers` 기본값은 2다.
- 설치된 Python의 Linux 기본 multiprocessing 방식은 `fork`다.
- PyTorch DataLoader는 별도 context가 없으면 이 기본 방식을 사용한다.
- 따라서 학습 worker도 fd 9를 물려받는다.
- 평가 loader는 `num_workers=0`이다.

근거는 `train_forecast.py:60,90–94`, `data_factory.py:84–89`, `eval_qa36.py:89–92,111–114`, 설치 환경의 `multiprocessing/context.py:317–327`, `multiprocessing/popen_fork.py:64–79`, `torch/utils/data/dataloader.py:1015–1045`다.

**정상 종료한 attempt가 lock 파일의 존재만으로 영구 생존 처리되지는 않는다.** `lock_held()`는 실제 비차단 잠금 획득을 시도한다. 마지막 보유 process가 종료되면 잠금은 풀린다.

다만 멈춘 worker나 상속받은 장기 생존 process는 종료를 지연시킬 수 있다. 현재 구현에 별도 timeout은 없다.

`train.rc`, `eval.rc`, `run_dir.txt`는 임시 파일과 rename을 사용하도록 수정됐다.

현재 sandbox에서는 호스트의 해당 PID가 보이지 않아 실제 fd table은 직접 확인하지 못했다. 제공된 잠금 시험 출력과 설치 코드에 근거한 판단이다.

---

## 8. CD-03 상세 확인 — MIT-BIH 69개 전체 불일치 위험

### 8.1 `V2_ONLY` 목록의 정확성

등록 `29956f7e8`과 정정 `bc4aa3939`의 `eval_qa36.py`를 직접 diff하고, 별도로 Python AST에서 결과 dict에 추가되는 필드 경로를 추출했다.

| 추가 경로 | v2 실제 작성 위치 | `V2_ONLY` |
|---|---|---|
| `/eval_version` | `eval_qa36.py:562` | 포함 |
| `/job` | `562` | 포함 |
| `/source` | `562` | 포함 |
| `/manifest_sha` | `562` | 포함 |
| `/eval_sha` | `563` | 포함 |
| `/trained_depth` | `565` | 포함 |
| `/seed` | `566` | 포함 |
| `/data_read` | `566` | 포함 |
| `/val_result_files` | `594` | 포함 |
| `/reeval` | `595` | 포함 |
| `/events/counts/A_nz` | `380,402` | 포함 |
| `/events/counts/B_nz` | `380,402` | 포함 |
| `/events/current` | `426–429` | 포함 |

**독립 비교 결과**

```text
v2 신규 경로       13
V2_ONLY 경로       13
누락                0
초과                0
기존 경로 삭제       0
```

`/time_s`는 기존 필드이고 비교에서 별도로 제외한다. `/events/current` 아래의 세부 필드도 prefix 방식으로 제외된다.

`flat()`은 list를 하나의 값으로 비교하기 때문에 혼동행렬, 각 순열의 dict 목록, 순열 순서와 그 내부 값을 함께 비교한다.

### 8.2 등록 MIT-BIH 분석 조합

실제 manifest에서 확인한 그룹은 다음과 같다.

| 분석 조합 | job 수 |
|---|---:|
| base, energy, dep | 42 |
| base, energy | 18 |
| base, energy, rsweep, events | 6 |
| base, energy, dep, zeroshot | 3 |
| **합계** | **69** |

모든 job에 base와 energy가 있다. `--reeval 1`이 요구하는 분석 조건을 충족한다.

`eval_qa36.py:549–550`의 오류 문구는 base와 energy만 허용하는 것처럼 보이지만 실제 조건은 두 항목이 분석 집합에 포함되는지를 검사한다. dep·events·rsweep·zeroshot을 함께 사용해도 된다.

### 8.3 v1과 v2의 값 일치 가능성

다음 요소는 유지됐다.

- MIT-BIH validation fold와 평가 loader 구성
- 기존 모델 forward 및 지표 계산
- 대조 draw seed 1000–1002
- 의존도 순열 seed 2000부터 5개
- 기존 사건의 선택과 대조 생성 순서
- 모델 parameter와 buffer
- 기존 CSV 열 및 수치 출력 형식

새 사건 측정은 기존 대조 난수 생성에 추가 난수를 소비하지 않는다.

CSV는 newline을 유지하여 기존 출력과 비교한다. JSON은 전체 dict 값으로 비교한다. 재평가에서 두 저장 파일이 없으면 새로 쓰지 않는다.

**결론 — 필드 목록 오류 때문에 등록 69개가 일괄적으로 불일치 확정될 구조적 위험은 발견하지 못했다.**

다만 실제 CUDA 연산 재현성, 서로 다른 GPU에서의 부동소수 결과, 추가 smoke 7개의 일치는 직접 확인하지 못했다. 기존 허용오차를 확대할 이유도 없다.

### 8.4 재평가 착수 조건

다음 순서가 적절하다.

1. CE-01의 중단 복구를 수정한다.
2. 확장 smoke 7개의 비교 결과를 확인한다.
3. 수정된 관리 코드와 기존 평가 계산 코드의 출처를 구분하여 기록한다.
4. 등록 MIT-BIH 학습이 끝난 뒤 공식 재평가를 수행한다.

별도 수정 commit을 사용할 경우 `summarize_qa36.py:198–207`이 현재 하나의 `eval_source`를 두 과제에 공통 적용한다는 점에 주의해야 한다. 이미 실행 중인 ETT 평가의 출처 `bc4aa3939`를 유지한 상태에서 MIT-BIH 재평가 출처를 별도로 검증할 수 있어야 한다.

---

## 9. CD-04·11 상세 확인 — 정상 결과 오탐과 종료 재생

### 9.1 수치 비교

| 검사 | 코드 | 감사 결과 |
|---|---|---|
| 학습 마지막 혼동행렬 F1과 CSV | `qa36_driver.py:887–889` | `1e-6` 유지. 6자리 기록에 적절 |
| 평가 F1과 학습 CSV | `943–946` | 등록 `1e-3` 유지 |
| 평가 F1·class F1·accuracy 재계산 | `643–652` | `1e-12`가 정상적인 double 계산에 충분 |
| 동일 forward의 base | `569–572,735–736,755–756,772–773` | 공통 지표 전부 비교. self-check 표시만 제외 |
| ETT final MSE와 eval base | `948–951` | 기존 상대 `1e-4` 유지 |
| applied mass 상한 | `799–801` | 상대 `1e-6` 및 절대 `1e-9`. 합산 순서 차이의 작은 여유 |
| total mass와 restore mass | `804–805` | `1e-3 × max(1, restore_abs)`. 작은 질량의 잘못된 기록에는 느슨함 |
| draw별 total mass | `802–803` | 동일 delta 배열의 동일 reduction이므로 정상 구현에서는 정확 일치가 합리적 |
| 사건 0건 | `806–808` | restore·대조의 base 일치와 실제 전류 변화 0 검사 정상. 질량 자체는 CE-04 |
| `flip` | `768–769`, `eval_qa36.py:480–481` | MIT-BIH만 요구하여 평가 작성 방식과 일치 |
| 의존도 순열 | `575–586,766–767` | 실제 `n_pre=8,12`에서 독립 생성값 모두 일치 |

`total_abs`는 draw마다 무작위로 선택한 대조 위치의 질량이 아니다. 원래 사건 전체의 `delta.abs().sum()`이다. 따라서 동일성 검사가 정상 draw를 일괄 거절할 이유는 발견하지 못했다.

다만 GPU reduction 및 실제 학습값에서의 통과 여부는 미확인이다.

### 9.2 ETT 종료 규칙

`train_forecast.py:443–488`과 `qa36_driver.py:600–616,895–936`을 대조했다.

다음은 정상이다.

- 엄격한 validation L1 개선만 best 갱신
- 개선하면 wait 0
- 동일하거나 악화하면 wait 증가
- 최초 wait 3에서 종료
- 최대 50 epoch
- 전정밀도 이력의 epoch·best·wait·stop 대조
- CSV의 train loss, val loss, MSE, MAE 6자리 대조
- `best_epoch.txt`의 best L1 6자리 대조
- stdout의 lr `.3e`, train·val·best L1 `.5f`, epoch 및 best epoch 대조
- lr 유한성 확인
- 최종 last·best 결과의 split·weights·n 확인

남은 제한은 K=1의 독립 검사와 형식 검사다. stdout 정규식은 줄 끝까지 고정하지 않으며, 형식에 맞지 않는 추가 epoch 줄과 `best_epoch.txt`의 추가 토큰은 통과할 수 있다.

현재 manifest의 ETT 24개는 모두 `-e 50`, `--patience 3`이며 `--val_per_epoch`를 따로 지정하지 않아 기본값 1이다.

---

## 10. CD-05·06·09 상세 확인 — 판정 규칙

### 10.1 저장 이력 비교와 전체 보류

`qa36_driver.py:955–961`은 raw byte를 비교한다.

- LF와 CRLF가 다르면 불일치다.
- 마지막 newline이 다르면 불일치다.
- ETT는 `best_epoch.txt`도 포함한다.
- 기준 파일이 없거나 모호하면 동일하다고 판정하지 않는다.

`REG_OVERLAP`은 다음의 정확한 집합이다.

| 구분 | 수 |
|---|---:|
| MIT-BIH c16s8 F | 3 |
| MIT-BIH c8s8 F/S/M/D | 12 |
| MIT-BIH c32s8 F/S/M/D | 12 |
| ETTh1 F | 3 |
| ETTm1 F | 3 |
| **합계** | **33** |

`withhold_all()`은 `verdict`, `bar`, `largest_at_8`, `monotone`, `mean_8_positive`를 모두 보류한다.

정상 합성 93개 전체 및 각각 하나씩 누락한 94개 경우를 메모리에서 구성하여 판정과 텍스트 생성까지 검사했다. 겹침 job이 빠질 때만 전체 보류가 발생했고, 정상적인 나머지 사건 run의 행도 유지됐다.

### 10.2 엄격한 단조 감소의 구간 판정

**현재 구현은 등록한 독립 폐구간 모델에 대해 정확하다.**

각 cell의 seed 평균 가능 구간을

\[
[L_i,U_i]=[M_i-w,M_i+w]
\]

라고 하자.

모든 가능한 선택에서 엄격히 감소하려면 세 인접 쌍 모두에 대해

\[
L_i>U_{i+1}
\]

이어야 한다.

반대로 어떤 값의 선택으로도 엄격한 감소가 불가능한 필요충분조건은

\[
\exists i<j:\ U_i\le L_j
\]

이다.

모든 앞쪽 상한이 뒤쪽 하한보다 크다면 마지막 cell부터 가능한 작은 값을 선택해 앞쪽으로 충분히 작은 양의 간격을 두며 엄격한 감소열을 구성할 수 있다.

`labels_s8()`은 이 두 조건과 나머지 보류를 정확히 구현한다.

독립적으로 평균을 `−4w…4w`로 변화시킨 6,561개 조합을 구성하여 비교했다. 불일치는 0건이었다.

CD의 반례 `0,w,2w,3w`도 `no`가 된다.

8/8 양수 판정 역시 다음 조건과 일치한다.

- `M8 − w > 0`이면 yes
- `M8 + w ≤ 0`이면 no
- 나머지는 보류

### 10.3 사건별 보고

`events()`는 이제 이용 가능한 run을 먼저 모은 뒤 그룹 판정을 별도로 수행한다.

- 정상 run이 일부만 존재하면 개별 숫자는 남고 그룹은 보류한다.
- 모든 run이 있으나 해당 사건이 없는 run이 있으면 추정 불가다.
- MIT-BIH 3/3, ETT 6/6 모두 사건이 있을 때만 유용성을 판정한다.
- base·restore·대조, 사건 수, 맞춘 질량 비율, 짝차이가 텍스트에도 포함된다.

CD-09의 직접적인 반례는 해결됐다.

---

## 11. CD-08·12·13 및 사전 등록 정정 적합성

### 11.1 b6과 model 검사

`check_qa36_build.py:226–248`은 학습 fold class 수를 사용하여 실제 `utils.get_class_weights()`를 호출한다.

등록 학습의 `train.py:284–287`과 같은 가중 CE 방식이다.

fb와 nou 모두 detach 대조를 수행한다.

- fb는 feedback을 끊어도 U에서 추가 검색으로 가는 직접 경로가 남는다.
- nou는 feedback을 끊으면 U에서 최종 loss로 가는 경로도 사라진다.

제공된 run2의 `check_build.txt:19–25,40–41,56–57`은 세 데이터 설정에서 이 검사가 통과했음을 보여 준다.

`retrieval.py:75–80`은 `neo_dh`, `DHNeoLayer`, 실제 NeoLayer 및 PopulationFLIF 구성까지 검사한다. `check_qa36_cmd.py:165–170`의 k6은 20개 설정을 검사하고 run2 기록에서 48/48 통과했다.

남은 attention scale 문제는 CE-07에 포함했다.

### 11.2 CD §9의 정정 등록 조건

| 요구 조건 | 정정 위치 | 판정 |
|---|---|---|
| v1 학습·첫 평가와 v2 재평가 출처 | `37903,37957–37964,38072–38073,38141–38155` | 충족 |
| 변경 시점 및 이전 노출 범위 | `37936–37944` | 명시됨 |
| 지표·seed·모델·종료 규칙 불변 | `37945–37953` | 충족 |
| 대조 draw·순열 seed 불변 | `37948` | 충족 |
| `time_s` 외 v1 기존 측정값 일치 | `37958–37959` | 충족 |
| 첫 평가 완전성 및 불일치 처리 | `37960–37964,38001–38007` | 문서 충족, 구현은 CE-01·12 |
| 재평가 시도별 폴더와 원본 보존 | `37961–37962` | 충족 |
| 불일치 job 보고·해당 판정 보류 | `37963–37964,38028` | 문서 충족, 중단 복구 보완 필요 |

정정 등록의 연구 설계는 수용 가능하다. MIT-BIH를 재학습해야 할 이유는 없다.

### 11.3 58개 예상 채점 단위

등록 `37851–37861`과 정정 `38032–38052`를 직접 대조했다.

| 예상 | 단위 수 | 대조 결과 |
|---|---:|---|
| E1 | 2 | 일치 |
| E2 | 8 | 일치 |
| E3 | 10 | 일치. fb의 5개 깊이 비교 × 두 과제 |
| E4 | 4 | 일치. 사건 A의 전 run 0건과 추정 불가를 함께 요구 |
| E5 | 4 | 일치. 사건 B의 전 run 존재와 예상 verdict를 함께 요구 |
| E6 | 2 | 일치. 별도 학습 fb/F 비용비 |
| E7 | 3 | 일치 |
| E8 | 2 | 일치 |
| E9 | 6 | 일치 |
| E10 | 4 | 일치. F−M 및 고정 가중치 F1 하락 각각 두 label |
| E11 | 10 | 일치. F−D verdict 5개와 비용 범위 5개 |
| E12 | 3 | 일치 |
| **합계** | **58** | **일치** |

E4와 E5는 각각 두 조건을 묶은 채점 단위라는 해석이 필요하다. 예를 들어 A가 일부 run에만 존재하여 판정은 추정 불가가 된 경우, E4의 전 run 0건 예상은 맞지 않는다.

현재 `summarize_qa36.py` 자체가 58개 예상 점수를 계산하지는 않는다. 결과 단계에서 등록한 분모 제외 규칙과 함께 별도 검증해야 한다.

### 11.4 추가 한계

CD-10이 요구한 사항은 정정 `38054–38075`에 모두 들어 있다.

D에 대해서도 코드와 대조했다.

- `model.py:965–996`에서 D는 `time_block`과 해당 decoder를 만들지 않는다.
- `model.py:2053–2056`에서 D는 원본을 재구성값으로 다시 반환한다.
- `train.py:102–104`에서 실제 훈련 손실은 가중 CE다.
- `train.py:183–195,286–287,320`에서 validation은 비가중 CE와 0인 재구성 오차를 혼합한다. 등록 α 0.1에서는 사실상 `0.9 × 비가중 CE`다.

patch의 겹침률·복제 padding·parameter 수, token 수와 상태 갱신 횟수, 최대와 단조의 구분, 음수 최대 가능성, fb와 nou의 전류 분포 및 공유 BN, 집단 개입, 대조 전류 변화량의 차이, syops 누락 비용, ETT validation shuffle과 배치 평균 L1도 설명되어 있다.

ETT 주 지표의 실제 loader 설명만 CE-11과 같이 정정해야 한다.

---

## 12. 정정 문서의 사실 기록 대조

| 기록 | 독립 확인 |
|---|---|
| 최초 등록 commit | 20:38:16 KST, `29956f7e8` |
| CC 출력 시각 | 파일 수정 시각 20:50:02 KST 일치 |
| 기존 driver 종료 | `wt-nsmt-qa36run/.../driver.out:20`의 20:56:54, exit 137 일치 |
| MIT-BIH 전용 driver 재시작 | 같은 파일 `22–23`의 20:57:09 일치 |
| 기존 MIT-BIH 12개 인계 | 같은 파일 `24–35`의 adopt 12개 일치 |
| CD snapshot | 21:41:30 KST 일치 |
| 22:4x 기준 MIT-BIH DONE 21개 | DONE 파일 시각 기준 22:41 이후 21개로 일치 |
| 정정 commit | 23:10:48 KST, `bc4aa3939` |
| build | run2 `check_build.txt`의 PASS 55개, 23:14:36 exit 0 |
| command | `check_cmd.txt:1–14`, 66/66, 33개, 48/48 일치 |
| 두 단위시험 | 저장 출력 75 PASS 및 143 PASS |
| ETT v2 driver 시작 | `qa36e/events.log:1`, 23:15:50 |
| 최초 ETT launch | `qa36e/events.log:2`, 23:15:51 |
| ETT 24개 launch 완료 | `qa36e/events.log:25`, 23:15:54 |
| 새 ETT gate early | `qa36e/events.log:26`, 23:19:15 PASS |
| ETT 신규 suite | `flif-v1-ett-qa36w`, 신규 run 시작 기록 24개 존재 |

시간·개수·경로의 주요 서술은 확인 가능한 기록과 일치한다.

실행 중 생성된 log 및 queue 폴더는 미추적 상태다. 추적 소스의 변동이나 미추적 Python 파일은 발견되지 않았다.

---

## 13. 확인하지 못한 사항

다음은 직접 확인한 결과와 구분한다.

- `/dev/shm`의 smoke3·smoke4·reeval2 원본과 확장 재평가 smoke 7개.
- 실제 GPU별 v1·v2 수치의 완전 일치.
- 호스트 PID의 fd 9 및 실제 DataLoader worker 상속 상태.
- 등록 ETT와 MIT-BIH의 학습 중 validation 지표 및 결과 파일 내용.
- 최종 33개 저장 이력 byte 일치.
- MIT-BIH 공식 재평가 69개의 성공 여부.
- 최종 판정 및 58개 예상 채점 결과.
- 정정 작성자가 기술한 과거 노출 범위의 사실 여부 전체.

읽기 전용 sandbox에서 임시 파일 생성이 거절되는 것을 확인했다. `test_qa36_checks.py` 전체는 직접 실행하지 않았고, 파일 생성 전의 순수 검사 95개와 별도 메모리 합성 시험을 수행했다. 나머지는 코드와 run2의 기존 143 PASS 기록으로 확인했다.

학습·평가·GPU 코드는 실행하지 않았다. ETT CSV와 MIT-BIH test CSV를 열지 않았으며, 실행 중인 학습의 지표 파일과 stdout도 열지 않았다. 폐기된 실험 및 ETT 기존 a1의 결과는 근거로 사용하지 않았다.

파일 수정, 문서 append, 프로세스 조작도 수행하지 않았다.

---

## 14. 최종 권고

1. **ETT 24개와 MIT-BIH 69개 학습은 그대로 계속한다.** 현재 등록 실행의 데이터 접근 및 학습 수식을 이유로 중단할 필요는 없다.
2. **MIT-BIH 공식 재평가 전에 CE-01을 수정한다.** 이미 불일치가 확인된 시도가 장애 때문에 재시도되는 경로를 차단해야 한다.
3. CE-02·03의 데이터 경로와 gate 복구 방어를 다음 재시작 전에 보완한다.
4. CE-04–07의 완료 검사 문제를 최종 결과 인증 전에 보완한다. 특히 정상 syops 결과를 잘못 거절하는 조건은 실제 결과 노출 전에 처리하는 것이 적절하다.
5. 기존 정정 commit의 ETT 학습·평가 출처를 유지하고 새로운 관리·판정 코드의 출처를 분리하여 기록한다.
6. 등록 33개 이력의 원본 byte 일치, MIT-BIH 첫 평가와 공식 재평가의 완전 일치, 독립 재계산 및 결과 감사를 마친 뒤 연구 결론을 확정한다.

**CE의 결론은 수정 후 승인이다. 현재 학습의 유효성을 부정할 근거는 없으며, 가장 시급한 수정 대상은 공식 재평가의 장애 복구와 불일치 보존이다.**