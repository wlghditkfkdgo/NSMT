## 1. 판정

**수정 후 승인.** rebase와 학습 code의 병합, 등록 해시는 정상이다. 다만 EFF의 공식 판정 경로와 MIT-BIH 판정 입력의 보존에 P1이 남아 있어, 현재 상태로 최종 commit·tag하는 것은 권하지 않는다.

이번 감사에서는 파일을 변경하지 않았다. GPU 작업, 학습, 평가, test 실행도 하지 않았다. 제공된 code와 점검 출력을 읽고, CPU에서 patch·파일 집합·해시·수치를 직접 대조했다.

이하 파일 경로는 모두 `in/` 기준이다.

## 2. 지적 표

### P1 — 등록 전 수정 필요

| ID | 등급 | 위치 | 지적 | 권고 수정 |
|---|---|---|---|---|
| BX2-01 | P1 | `cur/qa35_efficiency.py:244–256,297–317,433–448,451–490`<br>`cur/test_qa35_efficiency.py:110–125,146–148,184–186`<br>`cur/test_summarize_qa35.py:219–241,255–258`<br>`cur/qa35_shd_config_manifest.json:12` | EFF가 batch의 **반복 간 일치**만 검사한다. 등록 SHD batch는 32인데, test의 batch 64, `x_shape=[3,2]`, `y_shape=[3]`, 가짜 hash, 임의 parameter 수인 fixture가 `registered`와 공동 judge의 공식 attempt 검사를 모두 통과한다. 실제 worker가 64로 측정했다는 뜻은 아니다. | `summarize`와 `verify` 공통 검사에서 batch 512/32, shape와 batch의 관계, dtype, SHA-256 형식, 등록 parameter 수를 강제한다. worker 결과에 task·model·repeat를 넣어 파일명과 대조한다. 위 fixture를 거부하는 test를 추가한다. |
| BX2-02 | P1 | `cur/qa35_efficiency.py:396–417,433–448,456–490` | `verify`는 summary의 idle 검사 결과를 믿는다. 즉시 기록한 `measurements.jsonl`에서는 순서와 `result`만 비교한다. 예컨대 JSONL의 `after=false`와 summary의 `after=true`가 달라도 다른 값이 같으면 통과한다. `complete`, `idle_checks_passed`, `registered_protocol`, `batch` 등도 독립적으로 재계산해 대조하지 않는다. | JSONL에서 24개 measurement와 검사 기록 전체를 복원하고 worker 파일과 대조한 뒤, 등록 여부와 모든 derived field를 재계산한다. `before/after/rc/run` 불일치와 summary flag 변조를 test한다. |
| BX2-03 | P1 | `cur/scripts/qa35_driver.sh:37–47,94–97,158–177`<br>`cur/summarize_qa35.py:169–197` | `OFFICIAL`을 쓴 **뒤에** 마지막 `say`가 실패할 수 있다. 이때 driver는 nonzero로 끝나지만 marker가 남아 재측정을 막고 공동 judge는 승인할 수 있다. marker의 첫 줄만 기록된 불완전한 파일도 첫 줄이 맞으면 승인된다. 또 driver는 빈 번호를 채우고 공동 judge는 마지막 attempt만 허용하므로 기존 번호에 구멍이 있으면 공식 marker를 쓰고도 판정이 막힐 수 있다. | 기존 attempt 집합이 정상적인 `1..N`인지 예약 전에 확인한다. 필수 log·검증을 모두 마친 뒤 완성된 marker를 덮어쓰기 없이 원자적으로 확정한다. marker 확정 후에는 실패할 필수 작업을 남기지 않는다. marker 기록 실패·마지막 log 실패·번호 구멍을 driver 수준에서 test한다. |
| BX2-04 | P1 | `cur/scripts/run_mitbih4.sh:348–364,377–380`<br>`cur/scripts/qa35_driver.sh:236–251,259–268`<br>`cur/summarize_qa35_mitbih.py:598–644`<br>`out_BX.md:17` | BX-05가 요구한 MIT-BIH **run 종료 시점의 hash 보존**이 구현되지 않았다. 55개 파일의 첫 hash는 stage 2 전체가 끝난 뒤 만든다. 그전에는 CSV의 평균을 유지하면서 site별 수치가 바뀌어도 RESULT 검사로 구별하지 못한다. 예컨대 세 rho가 `(0.002, 0.002, 0.002)`에서 `(0.0005, 0.0035, 0.002)`로 바뀌면 평균은 같지만 활성 판정이 바뀐다. 실제 변경 발생은 미확인이다. | 각 MIT-BIH job 성공 직후 그 run의 config·tested weight·CSV 3개의 hash를 보존한다. stage 2의 55개 목록과 judge가 이를 다시 대조하게 한다. SHD의 run 자체 hash 방식이 참고가 된다. |
| BX2-05 | P1 | `cur/scripts/qa35_driver.sh:37–50,66–71,93–96,158–178`<br>`cur/qa35_efficiency.py:129–148,387–417`<br>`cur/test_qa35_efficiency.py:67–75`<br>`qa35_prereg_entry_draft.md:54,439,446,470` | qa33·qa35 학습과 공식 EFF를 겹치지 않게 한다는 운영 조건이 강제되지 않는다. lock은 **현재 worktree의 qa35 driver끼리만** 공유한다. 다른 worktree에서 qa33이 계속 돌아도 선택한 GPU에 빈 시간이 생기면 공식 EFF가 가능하다. 다른 qa35 worktree에서 별도 공식 attempt를 만드는 것도 막지 못한다. §11의 “어느 때든”과 §12의 비중첩 조건도 충돌한다. | 공식 worktree와 attempt root를 하나로 고정하고, 학습 종료 확인을 EFF 시작 조건으로 명시한다. 다른 worktree와 공유하는 실행 lock 또는 동등한 운영 확인을 둔다. 이미 실행 중인 qa33은 별도 종료 확인이 필요하다. 한 GPU의 idle 조건은 그대로 유지해도 된다. |

### P2 — 구현·보고·실행 안전 수정 권고

| ID | 등급 | 위치 | 지적 | 권고 수정 |
|---|---|---|---|---|
| BX2-06 | P2 | `cur/scripts/qa35_driver.sh:278–311`<br>`cur/summarize_qa35.py:250–294`<br>`cur/summarize_qa35_shd.py:1220–1227`<br>`qa35_prereg_entry_draft.md:191–203` | 두 weight list의 hash를 저장하는 파일 자체가 두 줄의 올바른 집합인지 재검사하지 않는다. `--strict -c`는 유효한 한 줄만 남은 경우에도 그 줄은 통과한다. 별도 공동 judge 호출은 이 상위 목록을 읽지 않는다. 초안에는 공식 학습 reading의 최종 `ALL DONE` 조건도 빠져 있다. | 최초 두 digest를 driver 메모리에도 보존하고 정확한 두 목록 이름·digest를 매번 대조한다. §6에 세 judge rc 0, 최종 clean·list 재검사, `ALL DONE`을 공식 조건으로 명시한다. |
| BX2-07 | P2 | `cur/scripts/qa35_driver.sh:59–60,78–80`<br>`cur/qa35_efficiency.py:162–165`<br>`cur/check_qa35_build.py:324–330`<br>`cur/scripts/run_shd_qa30.sh:60–74,108–118,137` | qa33에서 추가된 환경변수 `CAUSAL`을 qa35 driver와 EFF가 제거하지 않는다. 외부 `CAUSAL=1`이면 SHD F gate가 `_cz`로 바뀌고 S2 계열은 거부된다. build check도 외부 HT·CAUSAL을 상속할 수 있다. 잘못된 결과가 정상 승인되기보다는 gate 실패와 폴더 소모를 일으킨다. | driver·EFF·점검 script에서 등록하지 않은 runner 환경변수를 먼저 제거한다. qa33의 의도한 test case에서만 HT·CAUSAL을 다시 지정한다. |
| BX2-08 | P2 | `cur/scripts/run_mitbih4.sh:297–306,336–342,380`<br>`cur/scripts/run_shd_qa30.sh:97–111`<br>`base_f543/qa33_reg.py:48–51` | MIT-BIH 보호가 명시적으로 지정한 RES/LOG에만 `realpath`를 적용한다. `SUITE=./flif-v1-mitbih-qa33t`처럼 지정하고 RES/LOG를 생략하면 저장 폴더로 들어갈 수 있다. 저장 baseline인 `flif-v1-mitbih-r1`도 금지 패턴 밖이다. SHD도 기본 경로가 symlink이면 정규화 검사를 거치지 않는다. | MIT-BIH에도 SHD와 같은 SUITE 이름 문법을 적용하고, 두 runner 모두 기본값을 확정한 최종 RES/LOG를 `mkdir` 전에 정규화해 검사한다. 저장 baseline 목록을 보완한다. |
| BX2-09 | P2 | `cur/qa35_efficiency.py:114–148,275–280,378–408` | worker는 UUID로 고정하지만 매번의 idle 검사는 물리 index를 다시 조회하며 그 UUID가 최초 UUID인지 비교하지 않는다. 기록된 worker UUID도 `CUDA_VISIBLE_DEVICES` 환경변수다. 장치 이름과 메모리가 같은 GPU끼리는 이 두 속성만으로 독립 식별할 수 없다. | 최초 UUID를 모든 idle 검사에 전달해 대조하고 전후 UUID를 기록한다. 가능하면 worker의 실제 CUDA 장치 UUID도 확인한다. 등록 장치·software stack을 고정할 의도라면 해당 값도 검증한다. |
| BX2-10 | P2 | `cur/summarize_qa35.py:169–204,250–267,284–293`<br>`cur/scripts/qa35_driver.sh:301–306`<br>`qa35_prereg_entry_draft.md:245–250,442–453` | 공동 judge는 이전 attempt의 이름만 나열한다. 이전 번호가 실제 디렉터리인지, 실패·중단 이유와 남은 숫자가 무엇인지 확인하지 않는다. 학습 driver는 `--efficiency`를 전달하지 않고 `eff` mode도 공동 judge를 호출하지 않는다. 따라서 §11 명령 두 개만으로는 결합 보고서가 만들어지지 않는다. | 이전 attempt의 디렉터리·partial 기록을 검사하고 실패 이유와 가능한 숫자를 보고한다. 학습과 EFF 완료 후의 별도 `--efficiency` 호출 및 새 `--out` 경로를 §11에 명시한다. |
| BX2-11 | P2 | `cur/summarize_qa35_shd.py:1080–1086`<br>`cur/layers.py:284–297`<br>`cur/model.py:1766–1771`<br>`qa35_prereg_entry_draft.md:16–20,161–164,417–421` | BX-10의 오독이 SHD `soma_label` 출력에 남았다. S2와 Q1을 `same arithmetic up to float rounding`이라고 쓴다. 초안의 “같은 4 branch 상태를 soma와 함께 읽는”도 부정확하다. Q1 query는 soma 부분을 slice로 제외한다. Q1의 branch는 non-resetting이고 S2는 firing·resetting이다. | 두 구조에서 같은 것은 parameter 수와 query projection 형태라고 쓴다. Q1은 soma를 유지한 구조에서 마지막 branch 상태만 query로 읽는다고 고친다. 산술 동등성은 population history와 linrec 사이로 한정한다. |
| BX2-12 | P2 | `cur/summarize_qa35.py:10–13,59–73,231–245`<br>`cur/summarize_qa35_shd.py:992–1024,1041–1051`<br>`cur/test_summarize_qa35.py:72–83` | MIT-BIH rounding 예외의 실제 처리와 달리 공동 judge 설명은 여전히 `bars never enter`, `bars do not enter`라고 한다. SHD는 accuracy가 better/worse이면 bar가 withheld여도 reading이 shown/reversed여서 공동 출력의 `shd_bar_withheld`에 누락될 수 있다. 공동 test의 energy 경계 사례는 `withheld`를 직접 넣는다. | MIT-BIH G1의 간접 예외를 docstring과 결과에 명시한다. SHD의 보류 목록은 `comparisons`의 `bar/bar_rev`에서 구한다. MIT-BIH `cmp()`의 실제 경계 출력을 joint로 넘기는 연결 test를 추가한다. |
| BX2-13 | P2 | `cur/qa35_predictions.md:59–74`<br>`cur/summarize_qa35_mitbih.py:788–816`<br>`cur/summarize_qa35_shd.py:992–1024`<br>`qa35_prereg_entry_draft.md:284–287` | 채점표의 일반 규칙인 “활성 실패는 N/A”와 활성 통과 자체를 예상한 P6가 충돌한다. 또 P7은 energy 비의 1.0과 1.5 경계를 모두 봐야 하는데 기존 adoption bar는 accuracy 조건이 있고 1.5만 본다. | 유효하게 측정된 활성 실패는 P6의 오답으로 처리하고, N/A는 측정 불능 및 각 예상의 의존 조건에 따라 적용하도록 확정한다. P7은 accuracy와 독립적으로 energy rounding 구간을 계산한다. 기존 예상 원문은 보존한다. |
| BX2-14 | P2 | `cur/check_qa35_build.py:418–447,467–484`<br>`base_f543/qa33_reg.py:40–52`<br>`checks/build_7th.out:12–44` | b1은 qa33의 신규 조건 14개 중 10개만 직접 비교한다. SHD F2·D1, MIT-BIH F1·D2와 MIT-BIH D4 gate가 빠져 있다. old/new 모두 현재 runner에서 만든 argv를 사용한다. | 빠진 조건과 MIT-BIH D4를 추가한다. 새 거부 조건인 `neo_dend + attn_causal` 및 잘못된 `_ht/_cz` tag도 직접 test한다. 기존 결과는 대표 경로에 대한 regression 근거로 표시한다. |
| BX2-15 | P2 | `qa35_prereg_entry_draft.md:45,267,288`<br>`cur/qa35_predictions.md:25–29,50–53,76–86`<br>`cur/scripts/run_shd_qa30.sh:113,136–137`<br>`cur/train_shd_qa30.py:472–488` | SHD 36.2·33.4초를 `RESULT time_s`라고 한 것은 code와 맞지 않는다. runner의 `time_s`는 정수 초다. SHD 초기 diag는 epoch −1이다. 13:10 addendum은 rehearsal 9개 수치의 방향과 순서를 공개하지만 실제 수치 9개를 적지는 않았다. | MIT-BIH 32초와 SHD 시간의 출처를 분리한다. SHD 값은 `epoch_s`일 가능성이 있다(**추측**). 원출력은 **미확인**이다. 초기 diag와 rehearsal 공개 범위도 실제대로 적는다. |
| BX2-16 | P2 | `qa35_prereg_entry_draft.md:305,315,322–323,343`<br>`cur/scripts/test_qa35_pool.sh:16–20,27–72`<br>`checks/pool.out:1–17`<br>`cur/test_qa35_efficiency.py:223–236`<br>`cur/check_qa35_build.py:631–646` | 검증 범위를 과장했다. pool mock은 실패 job과 잘못된 queue 등의 test이며 `tee` 실패 주입은 없다. 95개 효율 test가 driver의 `OFFICIAL` 확정까지 검사하지 않는다. b6의 거부 이유도 일부는 예외 종류만 검사한다. | §8과 §9를 실제 test 범위에 맞춘다. 특히 EFF driver 전체의 성공·실패·중단·재호출을 CPU mock으로 검사한다. |

### P3 — 표현 및 수치 정리

| ID | 등급 | 위치 | 지적 | 권고 수정 |
|---|---|---|---|---|
| BX2-17 | P3 | `qa35_prereg_entry_draft.md:15,170,330–335`<br>`cur/make_qa35_manifest.py:45–54`<br>`cur/summarize_qa35_mitbih.py:788–792` | P8 “원문대로”는 12:38 채점표를 따른다는 사실을 흐린다. bar B의 “그 반대”도 모호하다. smoke field 수는 전체와 비교 대상을 구분해야 한다. `--extra`는 JSON 문자열이 아니라 JSON 파일 경로를 받는다. | P8은 원문 보존·addendum 기준 채점으로 쓴다. bar B는 평균 ≤ −0.1 %p 및 역방향 energy 비 ≤ 1.5로 명시한다. 전체 42/38개 중 비교 39/35개로 쓰고 manifest 명령을 고친다. |
| BX2-18 | P3 | `qa35_prereg_entry_draft.md:465–470`<br>`cur/scripts/qa35_driver.sh:32–35,89–91` | `R20(30 run 동시)`는 slot 수와 맞지 않는다. 제시한 시간 범위를 그대로 합하면 main job 합계는 13–24 job-h다. 4 GPU를 gate부터 전부 예약하면 25분과 1.5–2시간의 합은 약 7.7–9.7 GPU-h다. | 동시 실행 수와 총 run 수, job-h와 GPU 예약 시간을 구분한다. EFF 8–9분은 idle 대기가 없는 추정임을 표시한다. |

## 3. Q1–Q6 답

### Q1. rebase와 충돌 해결

**qa33의 등록된 호출에서 학습 동작이 달라진 부분은 발견하지 못했다.** 충돌 해결은 정상이다.

| 확인 대상 | 결과 | 근거 |
|---|---|---|
| config 기본값 | `attn_causal=0` 유지. parser의 `hippo_T` 기본값은 원래 0이고 등록 runner가 4를 전달한다. `neo_dend=none`만 새로 추가된다. | `base_f543/config.py:146,196–202,448–451` → `cur/config.py:146,196–207,454–459` |
| loader | 기존 key·causal 전달과 다른 model의 거부 유지 | `base_f543/load_model.py:34–35,288–292` → `cur/load_model.py:34–36,289–309` |
| causal mask | 기존 `attn_window=-1` 유지. `neo_dend` 활성 시에만 추가 거부한다. | `base_f543/model.py:1526–1542`, `cur/model.py:1526–1542,1562–1578` |
| SHD `T_h`, causal, tag | F/D 제한, PE·HT 조합 제한, `_ht1/_ht2/_cz` 규칙 유지. 새 오류 문구도 맞다. | `base_f543/train_shd_qa30.py:99–110,401–406`, `cur/train_shd_qa30.py:102–112,449–454` |
| MIT-BIH runner | `_nkm/_nkms`, HT 치환 전후 정확히 한 번 검사 유지 | `base_f543/scripts/run_mitbih4.sh:235,257,263–270`, `cur/scripts/run_mitbih4.sh:240–241,263–278` |
| SHD runner | HT의 whole-token 치환, causal, 기존 suite 보호 및 tag 유지 | `base_f543/scripts/run_shd_qa30.sh:54–74,91–94`, `cur/scripts/run_shd_qa30.sh:60–80,97–110` |

두 patch의 qa35 추가 부분도 대조했다. DendriteLIF, shared W_i, branch별 BN, query projection, S2q query LIF의 의미는 BX 때와 같다. 새 base에 맞춘 causal 거부와 tag 처리, BX-16·21 수정, E37 표기는 타당하다.

근거는 `bx_saw/diff_training_vs_e6169f471.patch:27–87,88–284,285–375,501–508`, `diff_training_vs_f543121da.patch:27–87,88–287,288–395,523–529`이다.

단, b1은 대표 경로 확인에는 충분하지만 전수 확인은 아니다. BX2-14에 해당한다. `neo_dend`가 새 config key이므로 저장된 config 자체까지 bytewise 동일하다는 주장도 피해야 한다.

### Q2. BX-01–09 수정 완료 여부

**전부 완료되지는 않았다.**

| 기존 ID | 확인 판정 | 남은 사항 |
|---|---|---|
| BX-01 | 해결 | isolated Python의 sibling import 경로 수정과 CLI test 확인 |
| BX-02 | 부분 해결 | 예약·즉시 기록·재측정 거부 구현. 공식 확정의 실패 처리 보완 필요 |
| BX-03 | 부분 해결 | 24개 measurement와 ratio 재계산 구현. JSONL 전체 결합 및 이전 attempt 확인 부족 |
| BX-04 | 부분 해결 | UUID 지정·idle 실패 시 미실행·OMP·batch hash 구현. 등록값 검증과 UUID 재확인 부족 |
| BX-05 | 부분 해결 | CSV 의미 및 RESULT 평균 검사 구현. MIT-BIH run 종료 시 hash 누락 |
| BX-06 | 핵심 해결 | 55/44 집합과 네 시점 재검사 구현. 상위 hash 목록과 공식 종료 조건 보완 권고 |
| BX-07 | 판정 로직 해결 | docstring·결과 문구·연결 test 보완 |
| BX-08 | 대부분 해결 | 예상 원문 보존과 노출 분류 확인. P6·P7 처리 및 일부 노출 표현 정리 |
| BX-09 | 정적 확인 완료 | 실제 등록 tag에서 skip 없는 precheck 통과는 미확인 |

#### EFF 공식 경로

현재 정상 경로의 순서는 적절하다.

1. worktree lock을 획득하고 기존 `OFFICIAL`을 검사한다.
2. `mkdir`로 attempt를 예약한다.
3. worker 결과를 저장하고, 전후 점검을 JSONL에 추가한다.
4. 측정 rc·tee·clean·HEAD를 확인한다.
5. `--verify`로 측정표와 ratio·label을 다시 확인한다.
6. clean·HEAD를 재확인하고 `OFFICIAL`을 쓴다.

근거는 `cur/scripts/qa35_driver.sh:94–97,158–177`, `cur/qa35_efficiency.py:367–429,451–490`이다.

공동 judge는 표준 양의 정수 번호, `1..N` 연속성, marker 하나, 마지막 attempt, SHA, 재검증을 확인한다. 이 부분은 BX 때보다 분명히 개선됐다. 다만 BX2-01–03과 BX2-10이 남는다.

`cur/summarize_qa35.py:169–204`, `cur/test_summarize_qa35.py:255–276`

#### 활성 CSV와 weight list

두 judge의 `kind`, `path`, `T`, `neurons_per_sample`, module 순서 및 `rho_neo/rho_hippo` 평균 대조는 맞다.

| 과제 | neo | hippo |
|---|---|---|
| MIT-BIH | 11 / 1536 | 4 / 4224 |
| SHD | 100 / 512 | 4 / 12800 |

두 과제 모두 pooled test firing을 사용하고, `[0.001, 0.5]` 양끝을 포함한다. S2q는 query LIF까지 검사한다.

`cur/summarize_qa35_mitbih.py:130–137,598–644`, `cur/summarize_qa35_shd.py:140–144,793–806,877–886,1054–1063`

weight list는 gate 포함 MIT-BIH 11×5=55개, SHD 11×4=44개다. driver가 run별 집합을 검사한 뒤 두 목록의 SHA-256을 만들고, judge 전·MIT-BIH 뒤·SHD 뒤·joint 뒤의 네 시점에 재확인한다. 공동 judge와 SHD judge의 정확한 집합 검사도 확인했다.

`cur/scripts/qa35_driver.sh:259–311`, `cur/summarize_qa35.py:129–163`, `cur/summarize_qa35_shd.py:943–981`

#### MIT-BIH rounding

실제 판정은 초안과 일치한다.

- 정확한 Fraction 계산으로 네 corner를 검사한다.
- `verdict`, `bar`, `bar_rev` 중 하나라도 다르면 `status=withheld`다.
- 공동 judge에는 G1의 `status`가 전달된다.
- 따라서 accuracy가 모든 corner에서 better인 경우에도 energy 비 1.5 경계 때문에 공동 label이 withheld가 될 수 있다.

MIT-BIH test가 실제로 `0.910000 − 0.900000`, `12.00 / 8.00` 사례를 검사한다. 공동 test는 그 결과에 해당하는 `withheld`를 입력으로 검사한다.

`cur/summarize_qa35_mitbih.py:779–816,949–960`, `cur/test_summarize_qa35_mitbih.py:344–361`, `cur/test_summarize_qa35.py:72–83`, `qa35_prereg_entry_draft.md:39–42,168–174,203–213`

### Q3. 등록 일치

**두 judge의 BASE_SHA, TRAIN_CHANGED, TRAIN_BLOBS, manifest, tag 문자열은 일치한다.** NONTRAIN은 질문에 적힌 구성과 차이가 있다.

#### TRAIN_BLOBS 직접 계산

각 파일의 실제 byte 길이를 사용해 `SHA1(b"blob " + decimal_size + b"\0" + contents)`를 계산하고 두 judge의 40자리 등록값과 비교했다.

| 학습 파일 | 직접 계산한 Git blob ID | 양쪽 judge |
|---|---|---|
| `config.py` | `683981e2ac9d8f249b5cc7969cfa0cb77abd75df` | 일치 |
| `layers.py` | `4bb33313dab8ea37e7f2b81b610a7ece13e14107` | 일치 |
| `load_model.py` | `ef7291503d38826a1c2144ad0c967d22d4a0877a` | 일치 |
| `model.py` | `d45f35cc2d003259d42302c9619667e0705c8df0` | 일치 |
| `neurons.py` | `f5890e5d4215dea17db8ef6e3a934aff651523df` | 일치 |
| `scripts/run_mitbih4.sh` | `a5b0345ae03e0ca6519471034b3433aeef6f33ed` | 일치 |
| `scripts/run_shd_qa30.sh` | `d2bb8f88b025384662935f130f01db545ef37fc2` | 일치 |
| `train_shd_qa30.py` | `5659d43bc5df66854cdd05229e22018a53d1506a` | 일치 |

등록값은 `cur/summarize_qa35_mitbih.py:87–101,111–120`, `cur/summarize_qa35_shd.py:199–225`에 있다. 기존 qa33의 6개 base 파일도 `base_f543/qa33_reg.py:81–88`의 등록 blob과 일치했다.

#### NONTRAIN

| 구분 | 실제 포함 수 | 판정 |
|---|---:|---|
| qa33 | 14 | 일치 |
| qa34 | **0 / 5** | base에 이미 있으므로 현재 변경에는 필요 없음 |
| qa35 | 16 | 일치 |
| 합계 | **30** | 두 judge 동일 |

qa33의 자체 등록은 base가 `e6169f471`이어서 qa34 5개를 별도로 허용해야 했다. qa35의 base는 `f543121da`이므로 qa34 파일이 그대로라면 해당 허용이 필요하지 않다. 현재 qa35 등록은 그 qa34 실행 파일을 변경하면 거부하는 쪽이다.

`base_f543/qa33_reg.py:18–31,94–97`, `cur/summarize_qa35_mitbih.py:79–102`, `cur/summarize_qa35_shd.py:192–214`, `qa35_prereg_entry_draft.md:66,80–83,485–492`

다만 “그 밖의 모든 변경을 거부한다”는 설명은 범위가 넓다.

- judge의 Git 비교 범위는 `NSMT/nsmt_flif_v1`과 `NSMT/scripts`다.
- `results/`, `qa_2026*` 아래에는 지정된 실행 파일 확장자를 제외한 예외가 있다.
- `k0a`는 기존 파일의 수정과 새 파일의 추가를 구분한다. 기존 qa33 NONTRAIN 파일을 수정하면 judge 허용과 달리 command check에서 실패할 수 있다.

`cur/summarize_qa35_mitbih.py:648–655,678–713`, `cur/summarize_qa35_shd.py:227–242,265–300`, `cur/scripts/check_qa35_cmd.sh:186–202`

#### manifest 직접 계산

| 과제 | base key 수 | 직접 계산한 SHA-256 | judge |
|---|---:|---|---|
| MIT-BIH | 156 | `6c07c22e3bfac061904e20c90eb12e4ea2e8eaff458fa5f47e26b57cc63a29bd` | 일치 |
| SHD | 157 | `350b8a335e80d2d8140c7df97de3cdca990ab4c79577fdf3e5dd4e2c1c130b3f` | 일치 |

BX 때의 manifest와 비교하면 base에 추가된 key는 두 과제 모두 정수형 `attn_causal=0` 하나다. 기존 공통 key의 값은 동일하다. 설명용 `note`도 갱신됐다.

`cur/qa35_config_manifest.json:6,12,126,168`, `cur/qa35_shd_config_manifest.json:6,12,136,179`, `cur/summarize_qa35_mitbih.py:121–122`, `cur/summarize_qa35_shd.py:189–194`

tag 문자열은 다음으로 일치한다.

`exp/nsmt-flif-neo-20261224-qa35-prereg`

`cur/scripts/qa35_driver.sh:61`, `cur/summarize_qa35_mitbih.py:79–81`, `cur/summarize_qa35_shd.py:192–194`, `qa35_prereg_entry_draft.md:83,499`

#### skip 없는 precheck

**정적 등록값에서 통과를 방해할 불일치는 발견하지 못했다. 실제 최종 tag의 통과는 미확인이다.**

driver는 두 precheck 모두 code check를 켠 상태로 호출한다. MIT-BIH는 DATA 문자열과 manifest root_path의 정확한 일치도 검사한다.

`cur/scripts/qa35_driver.sh:127–156,219–222`, `cur/summarize_qa35_mitbih.py:1055–1076`, `cur/summarize_qa35_shd.py:1320–1336`

실제 Git commit·tag·HEAD, clean 상태, 저장 결과 원본, DATA 및 NPZ 파일은 이번 감사 입력에 없다. 임시 clone에서의 통과는 초안의 보고로만 확인된다.

`qa35_prereg_entry_draft.md:324–343,498–499`

### Q4. 실행 안전

**정상적인 qa35 전용 worktree에서의 queue·결과 경로 분리는 적절하다. 실험 간 상호 배제는 불충분하다.**

| 항목 | 판정 |
|---|---|
| qa33과 결과·log 이름 | qa33과 qa35의 gate, main, joint, weight 경로가 구분된다. |
| queue | `qa35-s1-<date>.txt`, `qa35-s2-<date>.txt`이며 기존 queue를 덮어쓰지 않는다. |
| lock | 같은 worktree의 qa35 학습과 EFF는 상호 배제한다. 다른 worktree 또는 다른 실험의 driver는 배제하지 않는다. |
| 저장 suite | 정상 driver의 고정 경로는 안전하다. runner 직접 호출에는 BX2-08이 남는다. |
| 자원 | R20 → R16 → R8 우선순위, slot당 4,000 MiB, CPU 4개, host 64 GiB, disk 20 GiB, stage 2 재확인 구현이 맞다. |
| idle | 선택한 GPU의 전후 순간만 검사한다. 다른 GPU 부하와 host load는 기록만 한다. 측정 도중 발생하고 끝난 간섭도 검출을 보장하지 않는다. |

근거는 `base_f543/qa33_reg.py:33–39`, `cur/scripts/qa35_driver.sh:66–96,179–212,223–258`, `cur/qa35_efficiency.py:129–148,387–417`이다.

qa34 driver와 이전 실험 driver의 실제 lock 구현은 제공되지 않아 **미확인**이다. qa34 등록 파일명과 결과 경로는 `base_f543/qa33_reg.py:27–31`에서 확인했다.

한 GPU의 idle 검사는 고정 GPU microbenchmark 조건으로는 합리적이다. 다만 이것으로 qa33 전체 종료나 다른 driver 부재를 증명할 수 없다. BX2-05처럼 별도 조건을 두는 것이 필요하다.

### Q5. 초안의 정확성

#### §0–§14 대조 요약

| 절 | 확인 결과 |
|---|---|
| §0 | rounding 및 test/validation 정정은 맞다. 초기 diag와 EFF 비중첩 조건, 노출 표현은 수정 필요 |
| §1–§4 | 목적과 S2 구조, reset 공식, query 구성, 등록 base가 일치한다. 원래 사용자 지시의 독립 원문은 미확인 |
| §5 | 조건, 20+2 run, parameter 수, SHD MAC 등록값이 일치한다. |
| §6 | 판정 규칙과 interaction은 일치한다. G1 설명, 공식 종료 조건, EFF 검증 범위 보완 필요 |
| §7 | 원문 보존과 12:38 채점표 확인. P6·P7 처리, SHD 시간의 출처 및 노출 시점 보완 필요 |
| §8 | 제공된 PASS 수는 일치한다. 일부 test 범위 과장. smoke·rehearsal 원출력은 미확인 |
| §9 | BX 23개에 대한 대응은 존재한다. 전부 구현 완료로 표시하기에는 BX2-01–16의 잔여 사항이 있다. |
| §10 | 주요 한계가 잘 공개됐다. G1의 동일 상태 표현, EFF의 장치·간섭 검증 한계 추가 권고 |
| §11 | cwd와 DATA 조건은 맞다. 공식 EFF의 비중첩 조건과 결합 보고 명령 보완 필요 |
| §12 | run 수는 맞다. 시간 합계와 동시 slot 표현 수정 필요 |
| §13 | 1–6의 등록안은 유지 가능하다. 사용자 최종 결정 여부는 미확인. 7번은 BX2 수행 사실로 갱신 가능 |
| §14 | 학습 파일 8개와 신규 파일 16개 일치. 최종 commit·tag는 미확인 |

근거는 `qa35_prereg_entry_draft.md:1–83,85–156,158–289,291–413,415–499` 및 위 지적 표의 해당 code다.

#### “시간 + 메모리”의 해석

**E1을 주 비교로 두는 안을 유지한다.** 다만 결론의 적용 범위를 분명히 해야 한다.

| 비교 | 허용되는 해석 |
|---|---|
| E1 S2 / S2q | 같은 soma-free 구조에서 graded query와 query LIF 구현의 시간·peak 차이 |
| E2 S2 / F | 기존 reference 구현과의 전체 구현 비용 차이 |
| E3 S2 / Q1 | stage 1과 stage 2 전체 구현 비용 차이 |

E1도 query LIF 연산 외에 `contiguous()`와 이후 계산 경로의 차이를 포함한다. E2·E3에서는 MIT-BIH의 history 재합산, SHD의 linrec, S2의 firing·reset loop가 함께 달라진다.

`cur/layers.py:294–297`, `cur/neurons.py:551–563,665–683,753–769`, `qa35_prereg_entry_draft.md:16–20,221–244,424–435`

따라서 G1이 `not shown`이고 E1에서 두 지표가 모두 lower라면, **soma-free 구조 안에서 graded query 선택의 비용상 근거**를 얻는다. 그 결과만으로 stage 2 전체가 stage 1이나 F보다 싸다고 말할 수 없다. 후자의 주장은 각각 E3와 E2를 봐야 한다.

또한 한 과제·같은 실행 종류에서 시간과 peak가 모두 lower일 때만 “함께 줄였다”고 쓰는 규칙은 맞다. `similar`는 equivalence를 뜻하지 않는다.

`cur/qa35_efficiency.py:63–81,93–111`, `cur/summarize_qa35.py:207–221`

#### G1의 해석

G1은 여러 구조 변화의 결합 비교다. Q1은 마지막 soma를 task-loss 경로에 사용하지 않고, S2는 앞선 spike에 따른 reset이 마지막 branch membrane에도 영향을 준다. 동일한 parameter 수가 동일한 학습 경로를 보장하지 않는다.

공동 `supported`는 최소 한 과제가 `shown`이고 다른 과제가 `reversed`나 `withheld`가 아니라는 등록 규칙이다. 두 과제 모두 개선됐다는 주장과 다른 과제의 non-inferiority 주장은 허용되지 않는다.

`cur/summarize_qa35.py:59–91`, `cur/layers.py:284–297`, `qa35_prereg_entry_draft.md:203–213,417–421`

#### 예상과 노출 공개

BX 때의 `predictions_qa35.md` 원문은 현재 `qa35_predictions.md`의 앞부분에 byte 단위로 보존돼 있다. 현재 파일의 SHA-256도 초안의 `af4ca2cbc0fe…`와 일치한다.

`bx_saw/predictions_qa35.md:1–38`, `cur/qa35_predictions.md:1–40`, `qa35_prereg_entry_draft.md:255`

노출 분류는 다음과 같이 유지하는 것이 맞다.

- P1–P9는 작성자 진술 기준 qa35 출력에 대해 blind다. P5는 저장된 SHD 결과에 의존한다.
- P10은 일부 informed다.
- P11·P12는 공통 분자 S2를 본 partially informed 예상이다.
- P13은 informed다.
- **12:07 dry run에서 MIT-BIH F·Q1·S2q까지 본 뒤에 12:38 채점표를 확정했다.** 따라서 예상 작성 시점과 채점 기준 확정 시점의 blind 여부를 분리해 공개해야 한다.
- 12:40 smoke2와 12:50 rehearsal은 채점표 작성 뒤의 추가 노출이다.

`cur/qa35_predictions.md:40–57,59–86`, `qa35_prereg_entry_draft.md:5–15,266–289`

추가로 미등록 smoke2의 MIT-BIH E1 추론 비 `0.933 / 0.933 / 0.944`는 등록된 분류 함수를 적용하면 세 반복 모두 lower다. 따라서 P10에도 반대 방향의 사전 관찰이 있었다. P8·P11·P12만 언급한 §0에 이 사실을 함께 적는 편이 균형 있다. 공식 채점에는 사용하지 않는다.

`qa35_prereg_entry_draft.md:361–373`, `cur/qa35_efficiency.py:93–97`

실제 열람 순서와 시각을 입증할 독립 기록은 **미확인**이다.

### Q6. 지금 commit·tag하고 qa33 뒤에 실행해도 되는가?

**아직은 아니다.** 다음 순서로 마무리하는 것을 권한다.

1. BX2-01–05를 수정하고, EFF 공식 확정 경로의 CPU mock test를 추가한다.
2. 저장 suite 보호, 환경변수 초기화, 채점표 해석과 초안의 과장 표현을 정리한다.
3. 학습 파일을 수정했다면 `TRAIN_BLOBS`를 다시 계산한다. 두 judge·manifest·tag·파일 집합을 다시 대조한다.
4. 최종 등록 commit과 snapshot tag에서 두 precheck를 skip 없이 통과시키고 결과를 보존한다.
5. qa33 종료를 확인한 뒤 qa35를 실행한다. 공식 EFF는 학습과 겹치지 않는 시간에 지정된 한 worktree에서 시행한다.

설계 자체를 다시 열 필요는 없다. 이번에 남은 핵심은 등록 조건을 실제 code가 끝까지 강제하고, 그 근거를 보존하는 문제다.

## 4. 확인했지만 문제가 없는 항목

| 항목 | 확인 방법과 결과 | 근거 |
|---|---|---|
| rebase의 학습 변경 범위 | 두 patch의 추가 부분과 base/cur 파일을 대조했다. qa35 핵심 동역학의 의미는 유지됐다. | `bx_saw/diff_training_vs_e6169f471.patch:88–284`, `diff_training_vs_f543121da.patch:88–287` |
| qa33 기존 동작 | 기존 mask, HT, PE, key readout, tag를 대조했다. 제공된 b1 대표 경로의 state·RNG·step 결과도 일치한다. | `cur/check_qa35_build.py:467–484`, `checks/build_7th.out:12–44` |
| runner 호환성 | command check가 BASE runner를 별도로 추출하고 argv·stdout 이름·parser 결과를 비교한다. qa33의 MIT-BIH 32줄과 SHD 42줄이 포함된다. | `cur/scripts/check_qa35_cmd.sh:49–53,78–83,93–104,171–184,272–281`, `checks/cmd.out:1–3` |
| S2 초기값과 parameter | Q1과 공유하는 tensor 및 W_q 초기값, BN 교체와 parameter 수를 대조했다. | `cur/check_qa35_build.py:485–526`, `checks/build_7th.out:45–64` |
| reset과 첫 발화 계산 | CPU에서 `1−(31/32)^11 ≈ 0.2947731`, 역수 `≈ 3.3924`를 재계산했다. | `cur/neurons.py:757–769`, `qa35_prereg_entry_draft.md:95–102` |
| materialization 크기 | float32 tensor 원소 수로 MIT-BIH 132 MiB, SHD 25 MiB를 재계산했다. 실제 peak 증가량이라는 주장은 하지 않았다. | `cur/model.py:400–407`, `qa35_prereg_entry_draft.md:431–434` |
| build 표본과 추가 검사 | train 앞 16개 사용, b9의 초기 0 허용, b10의 nonzero fixture와 test probability 재현을 확인했다. | `cur/check_qa35_build.py:157–167,203–230`, `checks/build_7th.out:129–139` |
| EFF 측정 순서 | 세 반복의 등록·역순·반회전, inference 우선, warm-up 10과 측정 50, trainer criterion 사용을 확인했다. MIT-BIH trainer 내부의 실제 `model.train()` 호출은 입력에 없어 미확인이다. | `cur/qa35_efficiency.py:63–81,183–239,257–290`, `cur/train_shd_qa30.py:249–263` |
| interaction | 두 judge 모두 seed별 `(S2−S2q)−(Q1−Q2)`를 계산하고 report-only로 보존한다. | `cur/summarize_qa35_mitbih.py:912–927,949–961`, `cur/summarize_qa35_shd.py:1134–1146,1205–1230` |
| BX-09의 미완성 blob 차단 | 등록값 40-hex, 조회 성공, 실제 일치 여부를 각각 검사한다. 기존 `None=None` 문제는 해소됐다. | `cur/summarize_qa35_mitbih.py:658–695`, `cur/summarize_qa35_shd.py:245–281` |
| queue와 pool | 2개 gate와 20개 main job, 등록 외 dequeue 거부, status 대조 및 자원 조회 실패 구분을 확인했다. | `cur/scripts/qa35_driver.sh:73–82,98–125,185–212,223–258`, `checks/pool.out:1–17` |

제공된 점검 출력의 PASS 수는 모두 초안과 일치한다.

| 점검 | 확인한 결과 | 근거 |
|---|---:|---|
| build 7회차 | 136 PASS | `checks/build_7th.out:2–139` |
| command | 1251 PASS | `checks/cmd.out:1–3` |
| pool mock | 16 PASS | `checks/pool.out:1–17` |
| MIT-BIH judge | 121 PASS | `checks/t3_test_summarize_qa35_mitbih.py.out:1–2` |
| SHD judge | 204 PASS | `checks/t3_test_summarize_qa35_shd.py.out:1–2` |
| 공동 judge | 110 PASS | `checks/t3_test_summarize_qa35.py.out:1–2` |
| 효율 | 95 PASS | `checks/t3_test_qa35_efficiency.py.out:1–2` |

**최종 결론은 수정 후 승인이다.** qa33 병합과 현재 등록 해시는 승인할 수 있다. EFF 공식 판정의 무결성, MIT-BIH run별 증거 보존, 실험 간 비중첩 조건을 먼저 닫아야 한다.