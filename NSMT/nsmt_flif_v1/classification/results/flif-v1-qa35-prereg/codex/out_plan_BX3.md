## 1. 판정

**수정 후 승인.** BX2의 핵심 수정은 대부분 구현됐지만, 학습 종료 조건과 EFF 공식 attempt의 유일성을 보장하지 못하는 경로가 남아 있어 현재 상태의 commit·tag는 권하지 않는다.

## 2. 지적 표

P1 2건, P2 6건, P3 2건이다. 아래 실패 사례는 별도 표시가 없는 한 code의 조건문과 데이터 흐름으로 확인한 것이다. 실제 발생 여부는 미확인이다.

| ID | 등급 | 위치(파일:행) | 지적 | 권고 수정 |
|---|---|---|---|---|
| BX3-01 | P1 | `in/cur/scripts/qa35_driver.sh:107–112,201–221,235–244,375–378`<br>`in/cur/qa35_efficiency.py:162–201,515–532`<br>`in/qa35_prereg_entry_draft.md:74,265–267,281–283,525` | **학습 종료를 강제하지 않는다.** qa35 학습 mode는 qa33 process를 검사하지 않는다. EFF는 학습 process가 현재 없으면 qa35 학습을 시작하기 전에도 `OFFICIAL`을 만들 수 있다. 측정 전 대기 중 발견한 학습 process도 다음 조회에서 사라지면 기록에 남지 않는다. | qa33 종료를 별도 확인하고 qa35 학습 시작 조건에 넣는다. EFF 예약 전에 해당 등록 SHA의 qa35 학습 완료 증거를 확인한다. 학습 process 발견을 단순 GPU busy와 구분해 기록하고 처리 규칙을 고정한다. |
| BX3-02 | P1 | `in/cur/scripts/qa35_driver.sh:178–191`<br>`in/cur/summarize_qa35.py:219–245,268–289` | **이전 `OFFICIAL`의 존재를 확인할 수 없을 때 fail-open이다.** 예를 들어 a1 자체는 stat할 수 있지만 내부를 탐색할 권한이 없으면 shell의 `-e`·`-L`과 Python의 `lexists`가 모두 false가 될 수 있다. 기존 공식 marker를 놓치고 a2를 예약하며, 공동 judge도 a1을 중단된 attempt로 취급할 수 있다. | 모든 attempt의 접근 가능성을 먼저 확인한다. marker 조회는 `FileNotFoundError`만 부재로 인정하고 나머지 오류는 STOP한다. driver와 공동 judge 양쪽에 접근 불가 사례를 추가한다. |
| BX3-03 | P2 | `in/cur/qa35_efficiency.py:361–379,557–580,603–644`<br>`in/cur/test_qa35_efficiency.py:323–344` | JSONL 재구성은 개선됐지만 protocol의 독립 검증은 불완전하다. worker·JSONL에 실제 `steps`, `warmup`이 없다. `verify`는 등록 상수를 넣어 재계산한다. `gpu`도 summary에서 그대로 되가져와 99로 바꿔도 그 자체로 거부되지 않는다. 일반 Python 동등 비교에서는 `complete=1`과 `true`, `rc=false`와 `0`도 같다. | worker에 실제 측정 횟수와 warm-up을 기록하고 GPU index도 구조화해 대조한다. 등록 flag와 정수 field는 type까지 검사한다. |
| BX3-04 | P2 | `in/cur/scripts/qa35_driver.sh:189–199,219–221`<br>`in/cur/summarize_qa35.py:284–288` | marker 확정의 예외 경로가 남았다. `date` 실패는 `printf` 성공에 가려져 형식이 틀린 marker를 만들 수 있다. `ln`은 목적지가 기존 디렉터리면 그 안에 link를 만들고 성공할 수 있다. 두 경우 모두 driver는 성공하고 공동 judge는 거부할 수 있다. `eff_next`도 번호 계산 pipeline의 실패를 검사하지 않는다. | 시각을 별도로 구해 성공과 형식을 확인하고 `ln -T`를 사용한다. 임시 파일은 배타적으로 생성한다. 번호 계산의 rc와 결과 형식을 검사한다. |
| BX3-05 | P2 | `in/cur/scripts/qa35_driver.sh:73–79,107,146–161`<br>`in/cur/summarize_qa35.py:258–266,379–395`<br>`in/cur/summarize_qa35_mitbih.py:283–286` | RUNWT 고정은 driver의 물리 cwd에 적용된다. 공동 judge는 자신의 `HERE/results`만 확인하므로 다른 checkout의 해당 폴더도 root 검사 자체는 통과한다. 또 `pwd -P`로 검사한 뒤 `$PWD`로 경로를 만들어 symlink 별칭으로 진입하면 MIT-BIH의 실제 경로 검사에서 막힐 수 있다. detached 여부도 검사하지 않는다. | RUNWT를 공동 judge에도 적용하고 driver 내부 경로는 물리 경로로 통일한다. detached가 필수 조건이면 직접 확인한다. |
| BX3-06 | P2 | `in/cur/scripts/check_qa35_cmd.sh:29–33,90–110,120–145`<br>`in/cur/scripts/run_shd_qa30.sh:60–74`<br>`in/qa35_prereg_entry_draft.md:551–553` | BX2-07의 command check 경로가 남았다. `check_qa35_cmd.sh`는 BX2 때와 동일하고 외부 `HT`, `CAUSAL`, `SUITE` 등을 제거하지 않은 채 runner를 호출한다. 정상 code도 외부 환경에 따라 검사에 실패할 수 있다. | command check 시작 시 runner 환경을 초기화하고 각 case의 값만 지정한다. 외부 `CAUSAL=1`, `HT=2`가 있는 환경도 검사한다. |
| BX3-07 | P2 | `in/cur/summarize_qa35.py:219–255,297–315`<br>`in/qa35_prereg_entry_draft.md:287–289,489` | 이전 attempt 보고는 행 수와 파일 수, 일부 summary flag까지 개선됐다. 실제 측정값은 보고하지 않으며 `observed_ratios`도 존재 여부만 기록한다. 등록 측정 뒤 실패한 이유는 verify·host·log·marker 중 어느 것인지 구별하지 않는다. | 이전 attempt의 유효한 수치와 log 행 없는 worker도 별도 표로 보고한다. driver의 실패 단계와 rc를 attempt별로 보존하고 원인을 판별할 수 없으면 미확인으로 쓴다. |
| BX3-08 | P2 | `in/bx2_saw/qa35_predictions.md:33–38,69–74`<br>`in/cur/qa35_predictions.md:90–97,105–118,120–131`<br>`in/qa35_prereg_entry_draft.md:12,327–331` | **노출 시점 설명에 모순이 있다.** P12의 peak를 `higher`로 채점한다는 문구는 이미 11:43 원문에 있고 12:38 표도 이를 확인한다. 13:55에는 이를 12:07 노출 뒤 결정으로 적었다. 13:10에는 rehearsal 실제 수치가 없었다. 또한 활성 실패 N/A 대상에 P10–P13을 넣었으나 EFF는 해당 학습 run의 활성 판정을 입력으로 사용하지 않는다. | 기존 원문을 보존하고 새 정정 addendum을 붙인다. 예상 원문의 고정 사항과 노출 뒤 확정한 채점표를 구분한다. P7 및 EFF 예상의 활성 실패 의존성을 명시하고 새 SHA를 갱신한다. |
| BX3-09 | P3 | `in/cur/scripts/test_qa35_pool.sh:26–30,138–159`<br>`in/cur/test_summarize_qa35.py:282–320,334–376`<br>`in/qa35_prereg_entry_draft.md:18,362–374,480` | test 범위 표현이 일부 남았다. mock은 추출한 `eff_attempt`와 fake Python 등을 실행한다. 실제 lock 취득과 RUNWT 진입부는 검사하지 않는다. 공동 judge test는 등록값을 갖춘 fixture로 교체했지만 BX2의 잘못된 fixture 자체를 거부하는 별도 case는 없다. | §0·§8·§9b를 실제 검사 범위에 맞춘다. lock 경합과 잘못된 fixture의 공동 경로 거부 test를 추가하면 좋다. |
| BX3-10 | P3 | `in/qa35_prereg_entry_draft.md:11,476,527–534,588–590,594–603`<br>`in/cur/qa35_efficiency.py:408–415` | BX3 미실시 문구는 이번 감사로 낡았다. L14의 “이 등록에서 runner를 바꾸지 않았다”는 §14의 base 대비 변경과 혼동된다. 다른 software stack에서는 등록 불가능하다는 표현도 강하다. 실제 고정값은 GPU 이름, torch build 등 일부다. | BX3 판정을 반영하고 runner는 “BX2 이후 변경 없음”으로 쓴다. software stack의 강제 항목과 기록 전용 항목을 구분한다. |

## 3. BX2 ID별 확인 표

| ID | 판정 | 확인 내용 및 근거 |
|---|---|---|
| BX2-01 | **닫힘** | batch 512/32, 전체 shape, dtype, 등록 hash, parameter 수, LR, task/model/repeat를 공통 검사한다. 기존 fixture 거부도 확인했다. `in/cur/qa35_efficiency.py:88–98,383–433` · `in/cur/test_qa35_efficiency.py:192–221,341–343` |
| BX2-02 | **부분** | JSONL 24행, 순서, field 집합, worker 일치, derived field 재계산은 구현됐다. protocol의 독립 증거와 type 검사는 BX3-03이 남는다. `in/cur/qa35_efficiency.py:561–587,594–644` |
| BX2-03 | **부분** | 정상 경로의 마지막 원자적 기록, 1..N, 불완전 marker 거부는 구현됐다. BX3-02·04의 오류 경로가 남는다. `in/cur/scripts/qa35_driver.sh:178–221` · `in/cur/summarize_qa35.py:267–294` · `in/checks/pool.out:27–46` |
| BX2-04 | **닫힘** | MIT-BIH job 성공 직후 5파일 hash를 lock 안에서 기록한다. 실패는 rc 86이다. stage 2와 공동 judge에서 각각 55파일을 대조한다. `in/cur/scripts/qa35_driver.sh:135–139,162–177,319–344` · `in/cur/summarize_qa35.py:149–200,392–394` |
| BX2-05 | **부분** | RUNWT, host lock, 같은 UID의 process 검사, 측정별 전후 검사가 들어갔다. 종료 순서와 공식 root의 잔여 문제는 BX3-01·05다. `in/cur/scripts/qa35_driver.sh:107–112,201–221,238` · `in/cur/qa35_efficiency.py:181–201,212–234` |
| BX2-06 | **닫힘** | 3개 목록의 이름·digest·순서를 확인하고 driver 메모리와 재대조한다. 세 judge rc와 `ALL DONE` 조건도 명시했다. `in/cur/scripts/qa35_driver.sh:341–378` · `in/cur/summarize_qa35.py:203–210` · `in/qa35_prereg_entry_draft.md:225–230` |
| BX2-07 | **부분** | driver와 EFF의 제거 목록 58개가 일치하며 build check도 적용한다. command check는 BX3-06이 남는다. `in/cur/scripts/qa35_driver.sh:69–71` · `in/cur/qa35_efficiency.py:103–107,248–250,511–512` · `in/cur/check_qa35_build.py:330–335` |
| BX2-08 | **안 닫힘** | runner의 보호 구멍은 그대로다. L14 공개는 적절하다. `in/cur/scripts/run_mitbih4.sh:297–306,336–342` · `in/cur/scripts/run_shd_qa30.sh:97–111` · `in/qa35_prereg_entry_draft.md:527–530` |
| BX2-09 | **닫힘** | 전후 UUID 대조, `nvidia-smi`의 worker PID별 GPU UUID 조회, GPU 이름과 torch build 강제를 구현했다. `in/cur/qa35_efficiency.py:204–234,376,408–415,515–532` |
| BX2-10 | **부분** | 이전 실제 폴더와 partial 기록을 검사하고 별도 공동 보고 명령도 추가했다. 수치·실패 원인 보고는 BX3-07이 남는다. `in/cur/summarize_qa35.py:219–255,289–315` · `in/qa35_prereg_entry_draft.md:543–550` |
| BX2-11 | **닫힘** | Q1의 branch-only query, soma 유지, S2의 firing·reset 및 산술 차이를 바로잡았다. `in/cur/summarize_qa35_mitbih.py:857–865` · `in/cur/summarize_qa35_shd.py:1082–1090` · `in/qa35_prereg_entry_draft.md:181–185` |
| BX2-12 | **닫힘** | MIT-BIH rounding 예외를 명시하고 SHD 보류 목록을 `comparisons`에서 산출한다. 실제 `cmp()` 연결 test가 있다. `in/cur/summarize_qa35.py:328–351` · `in/cur/test_summarize_qa35.py:95–111` |
| BX2-13 | **닫힘** | 원문 byte 보존, P6 오답 규칙, P7 독립 energy 구간과 경계·전체 채점 규칙을 확인했다. 추가 공개 문구는 BX3-08에서 정리할 필요가 있다. `in/cur/qa35_predictions.md:120–131` · `in/cur/summarize_qa35_mitbih.py:805–821` · `in/cur/summarize_qa35_shd.py:1004–1026` |
| BX2-14 | **닫힘** | 누락 4조건과 MIT-BIH D4 gate를 추가하고 거부 6건을 보강했다. `in/cur/check_qa35_build.py:429–439,472–503,649–674` · `in/checks/build_final.out:24–54,121–138` |
| BX2-15 | **닫힘** | `epoch_s`와 정수 `time_s`를 구분하고 epoch −1, rehearsal 9행과 추가 worker 1개를 공개했다. 실제 smoke stdout 원본은 미확인이다. `in/cur/train_shd_qa30.py:472–488` · `in/cur/scripts/run_shd_qa30.sh:113,136–137` · `in/cur/qa35_predictions.md:99–118` |
| BX2-16 | **부분** | driver mock과 b6 이유 검사 보강, 기존 과장 정정은 확인했다. BX3-09가 남는다. `in/cur/check_qa35_build.py:649–674` · `in/checks/pool.out:33–46` · `in/qa35_prereg_entry_draft.md:362–374` |
| BX2-17 | **닫힘** | P8 채점 기준, bar B, 비교 field 수, `--extra` 표기를 고쳤다. `in/qa35_prereg_entry_draft.md:191,323–326,381–383` · `in/cur/summarize_qa35_mitbih.py:789–793` · `in/out_BX2.md:41` |
| BX2-18 | **닫힘** | R20 동시 slot 20, main 13–24 job-h, 예약 7.7–9.7 GPU-h 계산이 맞다. EFF 대기 제외도 명시했다. `in/qa35_prereg_entry_draft.md:568–577` · `in/cur/scripts/qa35_driver.sh:103–105` |

**합계는 닫힘 11개, 부분 6개, 안 닫힘 1개다.** 작성자의 “17개 수정”은 수정 작업을 했다는 의미로는 맞는다. 17개 지적이 모두 해소됐다는 의미로는 과하다.

## 4. 질문 1–5에 대한 답

### Q1. BX2-01–05가 실제 code에서 닫혔는가?

**01·04는 닫혔고 02·03·05는 부분이다.**

- EFF 등록값 강제는 충분히 개선됐다. 기존 batch 64 fixture는 이제 통과할 수 없다.
- `after=false`를 summary에서만 `true`로 바꾸는 기존 우회도 막혔다. 다만 `registered_protocol`은 실제 worker가 수행한 횟수까지 독립적으로 복원하지 못한다.
- `OFFICIAL` 뒤 실패할 필수 log는 없어졌다. 기존 attempt의 조회 오류와 marker 생성 예외 처리는 보강해야 한다.
- MIT-BIH는 gate 포함 11 × 5 = 55개에 대해 run-end → stage 2 → 공동 judge의 대조가 연결된다. **실제 55파일 목록은 아직 미확인**이며 제공된 mock은 5파일과 10파일 사례를 확인한다. `in/checks/pool.out:18–26`, `in/cur/test_summarize_qa35.py:241–278`

### Q2. BX2-06–18의 처리가 맞는가?

**대체로 맞다.** 특히 predictions 보존은 직접 byte 단위로 확인했다.

| 항목 | 직접 계산 결과 |
|---|---|
| BX2 파일 | 9,241 bytes, 86행 |
| 현재 파일 | 13,929 bytes, 131행 |
| 기존 9,241 bytes 일치 | **완전 일치** |
| 추가 분량 | 4,688 bytes |
| BX2 SHA-256 | `af4ca2cbc0fefe61a9a050ca2c9b63b695a5fa382fccf71c8798b1917e995aad` |
| 현재 SHA-256 | `ef0d808be866abd57d9dca74130aec0e2abbb930ecebdde43bd88c1fb6fa8872` |

`in/bx2_saw/qa35_predictions.md:1–86`, `in/cur/qa35_predictions.md:1–131`, `in/changes_since_BX2.diff:1115–1165`, `in/qa35_prereg_entry_draft.md:294`

P6은 유효한 활성 실패를 오답으로 처리하므로 기존 충돌이 해소됐다. P7은 accuracy·adoption bar와 독립적으로 채점할 수 있다. MIT-BIH는 구간을 오름차순으로, SHD는 상한·하한 순으로 출력하므로 채점할 때 `min`·`max`를 사용해야 한다. MIT-BIH의 1.5 경계 test도 맞다. `in/cur/test_summarize_qa35_mitbih.py:354–364`

**BX2-08은 L14로 수용 가능하다.** 공식 driver가 환경변수를 제거하고 SUITE를 고정하며 기존 suite 폴더를 거부하는 범위에서다. 전용 worktree의 output 경로가 실제 디렉터리인지도 확인하는 것을 권한다. runner 자체를 안전하다고 판정하지는 않는다. `in/cur/scripts/qa35_driver.sh:69–71,81–95,239–244,290–293`

### Q3. 새로 생긴 실행 위험이 있는가?

| 상황 | 판단 |
|---|---|
| 현재 qa33이 실행 중일 때 qa35 학습 시작 | **잘못 통과 가능.** qa33은 host lock에 참여하지 않고 qa35의 학습 mode에는 process 검사가 없다. |
| qa33 종료 뒤 정상적인 qa35 학습 | 기존 qa33 때문에 host lock이 남을 이유는 없다. 같은 lock 파일이 존재한다는 사실만으로 실행이 막히지도 않는다. |
| qa35 학습과 EFF 동시 호출 | 동일한 host lock을 사용하므로 정상 driver 호출끼리는 차단된다. |
| qa35 학습을 시작하기 전 EFF 호출 | **잘못 통과 가능.** 학습 완료 증거가 필요하지 않다. |
| 다른 UID의 학습, 이름이 다른 학습 script | host 검사에서 누락된다. 선택한 GPU의 idle 검사만 별도로 적용된다. |
| 학습과 무관한 Python command에 `train.py`가 인자로 포함됨 | **정상 실행 차단 가능.** 전체 command line에 정규식을 적용한다. |
| RUNWT 변경·누락, dataset 미연결 | STOP한다. 새 worktree에 commit 대상이 아닌 SHD dataset을 준비해야 한다. |
| worker PID의 GPU UUID 조회 실패 | 장치 일관성 검사에서 등록이 거부된다. 실제 환경에서의 성공은 미확인이다. |

근거는 `in/cur/scripts/qa35_driver.sh:107–112,201–238`, `in/cur/qa35_efficiency.py:99–102,162–234,376,410–413`, `in/qa35_prereg_entry_draft.md:525–534,607`이다.

현재 qa33의 실제 process 목록과 종료 시점, RUNWT의 실물 상태는 **미확인**이다. 제공된 test는 합성 process 표를 사용하며, 실제 host test도 반환값과 출력의 일관성을 검사한다. 특정 qa33 PID의 검출을 입증하는 출력은 없다. `in/cur/test_qa35_efficiency.py:92–108,363–366`

### Q4. 초안 §0·§6–§14가 code·점검 출력과 맞는가?

**수치와 주요 구현 설명은 대체로 일치한다.** 점검 출력의 수를 다시 확인했다.

| 점검 | 확인 결과 | 근거 |
|---|---:|---|
| build | 152 PASS, 0 FAIL | `in/checks/build_final.out:2–155` |
| command | 1251 PASS, 0 FAIL | `in/checks/cmd.out:1–3` |
| pool / driver mock | 45 PASS, 0 FAIL | `in/checks/pool.out:1–46` |
| MIT-BIH judge | 122 PASS | `in/checks/test_summarize_qa35_mitbih.out:1–2` |
| SHD judge | 205 PASS | `in/checks/test_summarize_qa35_shd.out:1–2` |
| 공동 judge | 130 PASS | `in/checks/test_summarize_qa35.out:1–2` |
| EFF | 157 PASS | `in/checks/test_qa35_efficiency.out:1–2` |
| rehearse4 | 두 precheck PASS, command 1251 PASS | `in/checks/rh4_pre_m.out:1`, `in/checks/rh4_pre_s.out:1`, `in/checks/rh4_cmd.out:1–3` |

추가 확인 사항은 다음과 같다.

- 제공된 12개 변경 파일의 실제 diff가 `in/changes_since_BX2.diff`와 일치한다. §14의 변경 파일 목록도 맞다. `in/qa35_prereg_entry_draft.md:594–603`
- 두 judge의 `TRAIN_BLOBS` 8개는 BX2 당시 값과 모두 일치한다. 직접 제공된 두 runner와 `train_shd_qa30.py`는 byte 및 Git blob ID까지 일치한다. 나머지 5개 학습 파일의 현재 원본은 **미확인**이다. 임시 clone의 code check 통과는 이를 뒷받침한다. `in/out_BX2.md:132–147`, `in/cur/summarize_qa35_mitbih.py:112–121`, `in/cur/summarize_qa35_shd.py:219–228`, `in/checks/rh4_pre_m.out:1`
- §11의 별도 `--efficiency` 공동 보고 명령은 현재 parser와 맞는다. `--sha`에는 runner가 기록한 short SHA를 사용해야 한다. `in/qa35_prereg_entry_draft.md:543–550`, `in/cur/summarize_qa35.py:356–395`, `in/cur/summarize_qa35_mitbih.py:717–721`
- smoke stdout, rehearsal의 원본 JSONL·worker, 실제 열람 순서, rehearse4의 RUNWT 밖 STOP 출력, 최종 등록 tag는 **미확인**이다. 작성자 진술과 제공된 점검 결과의 범위를 구분해서 기록하는 편이 정확하다.

가장 중요한 과장은 §0·L12의 학습 종료 강제, §9b의 모든 수정 완료, 13:55 addendum의 P12 채점 시점이다.

### Q5. 지금 commit·tag해도 되는가?

**아직은 권하지 않는다.** 다음 순서로 마무리하면 된다.

1. BX3-01·02를 먼저 수정한다. EFF 예약의 선행 조건과 기존 공식 attempt의 조회 실패 처리를 확정한다.
2. BX3-03–08을 보강하고 초안의 검증 범위와 노출 시점을 정정한다. predictions는 기존 내용을 그대로 두고 addendum으로 정정한 후 SHA-256을 갱신한다.
3. 수정된 NONTRAIN 파일에 대해 관련 CPU test와 driver mock, command check, 임시 clone의 code check를 다시 확인한다.
4. 등록 commit·snapshot tag를 만든 뒤 실제 RUNWT에서 두 precheck를 code check 생략 없이 확인한다.
5. qa33 종료 확인 → qa35 학습 → 공식 학습 reading 확인 → EFF → 별도 공동 보고 순으로 진행한다.

설계나 학습 code를 다시 변경할 필요는 발견하지 못했다. 이번 지적은 NONTRAIN code와 등록 문서에서 처리할 수 있다.

이번 감사에서는 파일을 생성·수정하지 않았고 GPU·학습·평가·test를 실행하지 않았다. 제공된 파일과 점검 출력을 읽고 CPU에서 byte 비교, hash 및 작은 수치 계산만 수행했다.