수정 후 승인

**설계를 바꾸는 P1은 없다.** S2의 구조, subtract reset, 초기 발화 보정 없음, S2q 포함, G1 주 비교, 20 run + gate 2개를 그대로 지지한다. 다만 현재 상태로 등록하면 효율 측정의 실행·등록 경로와 일부 judge의 fail-closed 보장이 불완전하다.

감사는 `in/`의 정적 코드와 제공된 출력만 사용했다. 파일을 생성하거나 수정하지 않았고, GPU 작업·학습·평가·test를 실행하지 않았다. 아래 인용 경로는 모두 `in/` 기준이다.

## 1. 지적 사항

### P1 — 등록 전 반드시 수정

| 번호 | 등급 | 파일:행 | 문제 | 구체적 수정안 |
|---|---|---|---|---|
| BX-01 | P1 | `scripts/qa35_driver.sh:145–153`, `qa35_efficiency.py:39–48,136–145,256–265`, `test_qa35_efficiency.py:10–12` | EFF의 공식 호출은 `python -I -B`인데 parent process가 `HERE`를 `sys.path`에 추가하기 전에 sibling judge를 import한다. 일반적인 isolated Python 환경에서는 `ModuleNotFoundError`가 발생한다. worker만 경로를 추가하며 test는 외부에서 추가한다. 실제 환경 실행은 **미확인**이다. | parent에서도 `HERE` 정의 직후 경로를 추가하고 import한 모듈의 실제 위치를 검사한다. 공식 `-I -B` 호출로 code check와 worker 시작 직전까지 검증하는 CPU test를 추가한다. |
| BX-02 | P1 | `scripts/qa35_driver.sh:33–41,145–153`, `qa35_efficiency.py:282–332` | 첫 `registered=true` 규칙이 강제되지 않는다. 측정 종료 전에는 attempt 폴더가 없고, 중단하면 앞선 측정값이 임시 폴더와 함께 사라질 수 있다. 앞선 성공이 있어도 재측정할 수 있다. `registered=false`도 정상 종료하며 driver의 사후 clean 검사 전에 true JSON이 기록된다. | lock 안에서 attempt 번호와 폴더를 먼저 예약한다. worker별 결과를 즉시 보존하고, 중단·실패도 attempt로 남긴다. 이전 성공이 있으면 공식 재측정을 거부한다. 사후 clean·HEAD·tee까지 통과한 뒤에만 공식 성공을 확정하고 실패는 nonzero로 반환한다. |
| BX-03 | P1 | `summarize_qa35.py:153–158,200–225`, `test_summarize_qa35.py:99–102,196–206`, `scripts/qa35_driver.sh:249–254` | 공동 judge의 효율 JSON 검사는 sha, true, E1–E3 최상위 key만 확인한다. 실제로 test는 측정값 없이 문자열 세 개만 있는 JSON을 승인한다. driver의 공동 판정에는 효율 JSON이 전달되지 않는다. | 별도 효율 판정 경로를 명시한다. 24개 측정, 반복 번호, GPU, protocol, idle, 유한 양수 metric을 검증하고 ratio와 label을 재계산한다. 첫 성공 attempt와 그 이전 실패 기록을 확인한 결과만 공식 보고에 결합한다. 정확도 공동 label은 계속 독립시킨다. |
| BX-04 | P1 | `qa35_efficiency.py:81–100,194–203,219–231,273–301`, `scripts/run_mitbih4.sh:317–321`, `scripts/run_shd_qa30.sh:87–91` | 같은 batch와 같은 GPU라는 조건을 검증하지 않는다. 물리 GPU index와 CUDA index의 대응을 확인하지 않고, idle 대기가 만료돼도 worker를 실행한다. 실제 runner의 `OMP_NUM_THREADS=4`도 worker에 명시적으로 전달되지 않는다. | GPU UUID를 고정하고 worker의 실제 device와 대조한다. idle 실패 시 해당 worker 실행을 중지한다. 과제별 `x, y` hash·shape·dtype·batch size와 모델별 parameter 수를 모든 반복에서 비교한다. CPU thread 설정도 고정한다. |
| BX-05 | P1 | `summarize_qa35_mitbih.py:459–496,560–589`, `summarize_qa35_shd.py:804–843`, `test_summarize_qa35_mitbih.py:144–152` | 활성 검사에 직접 쓰이는 MIT-BIH `neuron_energy.csv`가 해당 run의 RESULT와 결합되지 않는다. 다른 seed의 같은 조건 CSV도 module 목록만 같으면 통과할 수 있다. 두 judge 모두 `kind`, `path`, `T`, `neurons_per_sample`의 의미를 충분히 검사하지 않는다. MIT-BIH test fixture 자체가 모든 module에 T=4를 넣는다. | MIT-BIH도 run 종료 시 판정 입력 파일의 hash를 보존한다. 두 과제에서 site의 `kind=lif`, `path=neo`, T=11/100, 4D=1536/512 및 query의 대응값을 검사한다. 세 site의 동일 가중 평균이 RESULT `rho_neo`와 인쇄 정밀도 내에서 일치하는지 확인한다. |
| BX-06 | P1 | `summarize_qa35.py:127–150`, `test_summarize_qa35.py:150–169`, `scripts/qa35_driver.sh:230–237,256–263` | MIT-BIH weight list는 driver 생성 시 22개를 요구하지만 공동 judge는 11개만 있어도 승인한다. test도 이를 PASS로 규정한다. 마지막 `sha256sum -c`는 그때 남아 있는 목록만 검사한다. | gate 포함 11개 run의 `config.pt`와 `best+model.pt` 정확히 22개를 요구한다. 두 weight list 자체의 SHA-256도 생성 시 고정하고 judge 전후에 확인한다. 최종 검사는 `--strict`와 정확한 파일 집합 검사를 함께 사용한다. |
| BX-07 | P1 | `qa35_prereg_entry_draft.md:84–86,101–111`, `summarize_qa35_mitbih.py:741–748,875`, `summarize_qa35.py:10–13,57–70,164–175`, `test_summarize_qa35_mitbih.py:328–343` | “bar가 공동 label을 바꾸지 않는다”는 설명에 예외가 있다. MIT-BIH의 4-corner 검사에서 bar만 흔들려도 accuracy verdict의 `status`가 `withheld`가 되어 공동 label까지 보류된다. | qa31 규칙을 유지하되 이 예외를 초안·docstring·출력에 명시한다. accuracy가 안정적이고 energy ratio만 1.5 경계인 경우를 공동 judge test에 추가한다. |
| BX-08 | P1 | `qa35_prereg_entry_draft.md:5–10,111,127–158,182–187`, `predictions_qa35.md:9–38` | 효율 주장의 주 비교와 종합 해석이 미결이다. P8의 `not supported`는 효율 script가 생산하는 label이 아니다. P11·P12는 S2 수치를 본 뒤 작성됐다. SHD smoke의 validation 발화율이 test 발화율과 구분되지 않는다. | §13 결정 4를 등록 전에 확정한다. 예상 원문은 보존하고 별도의 날짜가 있는 채점표를 추가한다. P10–P13의 정보 노출 범위와 validation/test 구분을 아래 §5대로 고친다. |
| BX-09 | P1 | `summarize_qa35_mitbih.py:86–104,603–626`, `summarize_qa35_shd.py:188–205,223–246`, `checks/tests.txt:1–9` | 양쪽 `TRAIN_BLOBS`가 미완성이고 judge test도 실제로 각각 한 건씩 실패했다. 현재 `blob_problems()`는 등록값과 Git 조회 결과가 모두 `None`이면 그 항목을 통과시킬 수 있다. 제공된 PRECHECK PASS만으로 최종 code check 통과를 입증할 수 없다. | 최종 base에서 8개 blob을 채우고 40자리 hex 및 Git 조회 성공을 각각 강제한다. 등록 commit·tag에서 skip 없이 두 precheck와 전체 점검을 다시 통과시킨 결과를 남긴다. |

### P2 — 수정 권고

| 번호 | 등급 | 파일:행 | 문제 | 구체적 수정안 |
|---|---|---|---|---|
| BX-10 | P2 | `neurons.py:457–487,551–563,652–688,750–767`, `summarize_qa35_shd.py:1000–1005`, `qa35_prereg_entry_draft.md:7,46,198` | SHD의 `linrec`도 시간축 순차 loop다. MIT-BIH F/Q1은 과거 increment를 다시 합산하는 구현이다. SHD label의 “same arithmetic up to float rounding”은 S2와 Q1 사이의 설명으로 읽으면 틀리다. | 두 과제 모두 E2/E3를 구현 비용 비교로 명시한다. 산술 동등성은 비발화 population의 history 방식과 해당 linrec 방식 사이에만 적용한다. |
| BX-11 | P2 | `qa35_efficiency.py:44–47,269–295`, `test_qa35_efficiency.py:21–23` | 회전 offset이 0, 2, 5여서 두 과제 모두 세 반복 전부 S2가 S2q보다 먼저 실행된다. `similar`는 `[0.5,1.5,1.0]`에도 부여된다. | 최소 한 반복에서 순서를 반전해 E1의 선후 관계를 교차시킨다. `similar`는 일관된 5% 차이가 관찰되지 않았다는 뜻으로 한정하고 개별 ratio를 모두 보고한다. |
| BX-12 | P2 | `qa35_efficiency.py:149–218,221–230`, `scripts/run_mitbih4.sh:121–123`, `train_shd_qa30.py:239–258,452–465` | 초기 모델에서 추론하며 scheduler 시작 전 optimizer로 반복 학습한다. MIT-BIH는 unweighted CE를 새로 만든다. 추론에서 바꾼 `train_mode`의 MIT-BIH 복원 여부와 실제 criterion의 정확한 일치는 **미확인**이다. | 초기화 직후의 고정 batch microbenchmark임을 명시한다. 실제 criterion과 scheduler 초기 상태를 재사용하거나 차이를 기록하고, 학습 진입 시 mode와 실제 optimizer LR을 확인한다. |
| BX-13 | P2 | `summarize_qa35_shd.py:456–508,780–803`, `test_summarize_qa35_shd.py:315–320,429–435` | SHD gate의 35 fields 비교는 충실하다. 다만 gate의 `test_probs.npz`와 `speaker_result.csv` 내용은 재계산하지 않는다. fixture의 전부 틀린 예측과 불완전한 speaker CSV도 gate를 통과한다. | main judge의 probability·speaker 검사를 gate에도 재사용한다. `date`, `best_val_acc`, `best_epoch.txt`도 대조한다. |
| BX-14 | P2 | `summarize_qa35_mitbih.py:459–496`, `scripts/run_mitbih4.sh:326–338`, `test_summarize_qa35_mitbih.py:84–87,136–143` | MIT-BIH CSV 파서는 `dict(zip(...))`에서 초과 열을 버린다. `MACop`도 출력에 존재하지만 독립 검증하지 않는다. SHD 수준의 MAC·energy fail-closed는 없다. | 정확한 header·폭을 파싱 전에 검사한다. MIT-BIH의 등록 MAC 값은 실제 근거를 확보한 뒤 고정하고, AC/MAC과 syn energy, neuron과 total energy의 일관성을 출력 정밀도에 맞춰 검사한다. |
| BX-15 | P2 | `qa35_prereg_entry_draft.md:113–116`, `summarize_qa35_mitbih.py:824–839,877–878`, `summarize_qa35_shd.py:588–602,844–848,1151–1160`, `test_summarize_qa35_shd.py:153–160` | W_q branch share는 MIT-BIH만 구현됐다. SHD는 W_q 전체가 0이어도 shape·finite 검사를 통과한다. | SHD도 실제 평가한 `checkpoint.pth`에서 128열씩 네 block의 squared Frobenius 비중을 계산한다. 전체 norm > 0을 확인하고, 미구현 상태를 유지한다면 초안 보고 범위를 MIT-BIH로 제한한다. |
| BX-16 | P2 | `scripts/run_mitbih4.sh:217–221,235–257,281–314`, `scripts/run_shd_qa30.sh:70–84`, `scripts/check_qa35_cmd.sh:109–125` | MIT-BIH의 `rd_*` 거부는 적절하지만 `mix_lif_dend` 같은 이름은 `mix_*`에서 처리될 수 있다. MIT-BIH에는 SHD와 같은 저장 suite 보호가 없다. SHD는 명시적 RES/LOG만 정규화한다. | 두 신규 MIT-BIH COND의 정확한 이름을 먼저 확인한다. 두 runner 모두 최종 RES/LOG를 정규화한 뒤 저장 suite 침범을 거부한다. 기본 경로의 symlink와 잘못된 suffix test도 추가한다. |
| BX-17 | P2 | `scripts/qa35_driver.sh:87–112,161–183,194–219`, `scripts/check_qa35_cmd.sh:81–98` | 자원 조회 실패가 자원 부족과 같은 반환값이다. 일시적인 조회 실패로 더 작은 pool이 허용될 수 있다. queue는 실행 전 구조 검증 없이 `eval`하며 등록 목록과의 대조는 실행 뒤에 한다. 1089 PASS에는 이 경로의 실행 검증이 없다. | 자원 부족과 조회 오류를 구분해 후자는 STOP한다. 같은 자원 snapshot에서 허용 pool을 계산한다. dequeue 직후 등록 job인지 검사한다. mock pool로 worker·tee·gate·list 실패를 주입해 검증한다. |
| BX-18 | P2 | `scripts/check_qa35_cmd.sh:4–7,32,52–57,161–180`, `qa35_prereg_entry_draft.md:21,135,202–210`, `scripts/qa35_driver.sh:155–160` | predictions를 `results`에 옮겨 tracked 추가하면 k0a가 `NONTRAIN`에 없다는 이유로 거부할 수 있다. 예약된 suite에 넣으면 driver 자체가 중단된다. 최종 경로는 **미확인**이다. k0a의 dataset·ignored executable 검사도 설명보다 좁다. | predictions의 최종 경로와 hash를 고정하고 예약 suite 밖에 둔다. k0a에 정확히 허용한다. qa33 이동 시 shell BASE와 두 judge BASE의 동일성도 검사한다. |
| BX-19 | P2 | `check_qa35_build.py:148–156,194–220,516–551,582–592`, `checks/build.out:68–73,104–110` | build check가 MIT-BIH test 16개와 SHD validation 16개로 loss·backward·optimizer step을 수행한다. b3는 `q_linear` 출력과 `q_bn` 입력의 직접 일치 및 V의 binary 여부를 검사하지 않는다. b6 `X_lin`은 예외 종류가 빈 문자열이다. b9의 세 결과는 모두 0이다. | 기존 test 노출을 공개하고 이후 점검은 train subset 또는 synthetic input으로 한다. 연결 tensor·V·decoder 평균을 직접 검사한다. 거부 사유를 고정하고 nonzero attention fixture를 추가한다. |
| BX-20 | P2 | `qa35_prereg_entry_draft.md:31–37,53,195–200`, `predictions_qa35.md:19–21`, `ref/summarize_qa31_shd.py:665–668` | reset과 느린 branch의 첫 발화를 혼동한 설명이 있다. Q1 마지막 soma의 task-loss 경로 부재, calibration이 반드시 초기 weight 동일성을 깨뜨리지는 않는다는 점도 생략됐다. | 아래 §2의 제한된 수식과 해석으로 수정한다. 기존 예상 원문의 오류는 별도 정정으로 남긴다. |

### P3 — 문구와 기록 정리

| 번호 | 등급 | 파일:행 | 문제 | 구체적 수정안 |
|---|---|---|---|---|
| BX-21 | P3 | `neurons.py:724–725`, `check_qa35_build.py:347–364`, `checks/build.out:2–9`, `qa35_prereg_entry_draft.md:8,163` | gradient까지 bitwise라는 docstring과 실제 검사가 다르다. 실제 허용치는 `ε × max(1, max abs(g))`다. float64 출력 최대값은 `3.33e-16`이다. | docstring·출력·초안에 같은 식과 숫자를 쓴다. |
| BX-22 | P3 | `checks/tests.txt:2`, `qa35_prereg_entry_draft.md:8,162–178,202–210`, `check_qa35_build.py:42–43` | build는 네 번째 실행에서 통과했다. b6 F와 b7 epoch 수정 이력이 §0에서 빠졌다. §11의 build 명령은 작업 디렉터리가 맞지 않는다. | 109 PASS와 네 번째 실행임을 기입한다. `classification/`으로 이동하는 명령과 manifest의 정확한 DATA 경로 요구를 적는다. |
| BX-23 | P3 | `qa35_config_manifest.json:84–97`, `qa35_shd_config_manifest.json:94–107`, `model.py:1560–1575` | 저장 config의 `neo_pop=soma`, `neo_reset=spikede`가 실제 S2 구조와 다르게 보인다. | 기존 생성 경로의 인자이며 `neo_dend`가 실제 module을 교체한다는 설명을 추가한다. |

## 2. Q1 — 설계 타당성

### C1–C9 판정

**사용자 지시에 충실하다.** 사용자가 직접 정한 것은 모든 Neocortex site의 soma 제거와 graded branch-membrane query다. 나머지 선택에는 설계 자유도가 있다.

| 항목 | 판정 | 근거 |
|---|---|---|
| C1 reset 전 membrane | 적절 | `neurons.py:750–767`, `model.py:1865–1867` |
| C2 subtract, θ 1, arctan 5 | 적절 | `neurons.py:58–83,139–147,732–743`, `train_shd_qa30.py:158–162` |
| C3 공유 W_i와 branch별 BN | 적절 | `model.py:1572–1575,1862–1865` |
| C4 branch별 shortcut | 적절 | `model.py:1863–1866` |
| C5 embedding 복제 | 적절 | `model.py:187–195,1854–1861` |
| C6 기존 linrec 제외 | 적절. 설명 보완 필요 | `neurons.py:652–669,757–764` |
| C7 Linear + BN, graded, T_h 복사 | 적절 | `layers.py:284–297` |
| C8 S2q | 유지 권고 | `model.py:1585–1590`, `layers.py:294–297` |
| C9 추가 대조 생략 | 이번 연구 범위에서 허용 | `qa35_prereg_entry_draft.md:47–53,78–80` |

BM의 전 층 soma 제거 시 권고와도 대부분 일치한다. `out_BM.md:610–621,971–979`

### ② subtract reset을 유지해도 되는가

**유지해도 된다.**

BM은 spikeDE를 권했지만, 두 reset은 실제로 다른 동역학을 만든다. `out_BM.md:623–639`, `neurons.py:324–353,757–764`

- subtract는 발화 시 θ만큼 감소한다.
- spikeDE는 발화 시 θ/τ만큼 감소한다.
- subtract는 F soma와 reset 크기를 맞추는 선택이다.

다만 초안 C2의 설명을 다음과 같이 제한해야 한다.

초기 상태 0, 일정한 입력 \(I\), 첫 발화 이전이라면,

\[
v_n=I\left[1-(1-1/\tau)^n\right].
\]

τ=32, n=11이면 도달 비율은 0.294773이고 첫 발화에 필요한 일정 입력은 약 3.3924다. **두 reset 모두 첫 발화 전에는 이 식이 같다.** 따라서 11 token에서 느린 branch가 발화하기 어려운 원인에는 짧은 sequence와 큰 τ 자체가 포함된다. subtract의 추가 효과는 첫 발화 이후에 나타난다.

또한 `predictions_qa35.md:20–21`의 \(I\ge\tau\theta\)는 초기 상태 0에서 매 step 발화하는 조건으로 한정해야 한다. 일반적인 반복 발화의 필요조건으로 쓰면 틀린다.

C1의 “정보를 덜 담는다”도 θ만큼 감소하면서 threshold 초과량의 표현이 달라진다는 수준으로 고치는 것이 정확하다.

### ⑪ 초기 발화 보정 없음

**보정 없이 등록하는 쪽에 동의한다.** 기존 Q1 초기화 규칙을 유지하고 추가적인 data-dependent initialization을 도입하지 않는다는 실험적 이유가 충분하다.

다만 smoke를 근거로 초기 발화 문제까지 해결됐다고 하면 안 된다.

- SHD 초기 validation에서 세 site의 발화율은 약 0.0047–0.0048%다.
- 초기 τ16·32 branch는 세 site 모두 0이다.
- 초기 silent unit 비율은 약 97.5–97.7%다.
- 1 epoch 뒤에는 상당히 회복된다.

근거는 `smoke/shd_S2_pe0_diag.csv:1–3`, `smoke/shd_S2q_pe0_diag.csv:1–3`이다. 초기 eval의 BN 상태도 포함된 숫자이므로 training mode에서 같은 수준으로 침묵한다고 단정할 수 없다.

보정을 넣어도 기존 weight는 그대로 둔 채 별도 gain이나 buffer를 사용할 수 있다. 따라서 C10의 “b2가 깨진다”는 필연적인 결과가 아니다. 보정이 새 동역학과 초기화 절차를 추가한다는 이유로 충분하다.

### G1과 해석 한계

**G1 S2 − Q1이 가장 적절한 주 비교다.** 같은 형태의 query projection과 같은 명목 parameter 수를 유지하기 때문이다.

L1은 방향은 맞지만 다음을 추가해야 한다.

- Q1 마지막 soma는 이미 task-loss 경로에서 빠져 있다. 제거 효과의 중요한 부분은 embedding과 중간 layer의 signal propagation 변화다. `ref/summarize_qa31_shd.py:665–668`, `neurons.py:473–477`, `layers.py:294`
- S2 마지막 site의 spike는 이후 membrane reset에 영향을 준다. 마지막 token에서 발생한 spike 자체는 현재 query에 직접 들어가지 않는다. `neurons.py:757–767`, `model.py:1865–1867`
- 같은 parameter 수에서도 soma mixing parameter가 BN affine parameter로 재배치된다. weight decay 적용 집합과 실제 학습 경로가 달라진다. `checks/build.out:24–43`, `scripts/run_shd_qa30.sh:89–90`, `scripts/run_mitbih4.sh:267–271`
- SHD `params_used`는 `weak_decoder`를 뺀 수치다. task-loss에 실질적으로 기여하는 모든 parameter를 추적한 수치가 아니다. `train_shd_qa30.py:447–451`
- G1과 G2는 같은 S2와 저장 baseline을 공유한다. 독립적인 재현 근거 두 개로 세면 안 된다.

추가 run 없이 가능한 유용한 보고용 비교는 다음 interaction이다.

\[
(S2-S2q)-(Q1-Q2).
\]

두 architecture에서 query LIF의 효과가 얼마나 달라졌는지 기술할 수 있다. 기존 Q1·Q2와 같은 seed를 사용하고 정식 label은 붙이지 않는 것을 권한다. `qa35_prereg_entry_draft.md:59–67,113–116`

### 활성 검사와 branch별 하한

**기존 pooled [0.001, 0.5] 유지, branch별 강제 하한은 추가하지 않는 것을 권한다.**

이 기준은 site 전체의 극단적인 침묵·과발화 검사로 의미가 있다. 그러나 한 branch만 발화해도 통과할 수 있고 한 branch의 포화도 가려질 수 있다.

느린 branch는 spike가 없어도 graded membrane과 shortcut을 통해 기여할 수 있다. branch마다 0.1% 같은 하한을 강제하면 그 경로의 유효성을 발화 여부만으로 부정하게 된다.

권고하는 보완은 다음과 같다.

- branch별 `rho`, 정확히 0인 경우, 과발화, silent 비율을 보고용으로 남긴다.
- 가능하면 branch별 pre-reset membrane RMS와 W_q block 비중을 함께 기록한다.
- MIT-BIH의 branch별 수치는 현재 **미확인**이다.
- 활성 실패 시에도 원래 accuracy verdict와 모든 seed의 숫자를 공개한다. 실패를 이유로 재학습하거나 threshold를 조정하지 않는다.

현재 코드의 S2 실패 시 G1–G3 보류, S2q 실패 시 G3만 보류하는 규칙은 타당하다. `summarize_qa35_mitbih.py:582–589,784–816`, `summarize_qa35_shd.py:973–982`

## 3. Q2 — 구현 정확성

### 확인 결과

| 검사 | 판정 | 근거 |
|---|---|---|
| `DendriteLIF` 수식 | Euler step 1의 `LIFNeuron`과 일치. spike 판정과 detached subtract reset도 일치 | `neurons.py:324–353,398–400,457–464,750–767` |
| u1 허용치 완화 | 정당함. forward 동일성을 유지하며 backward 계산 순서 차이를 허용 | `check_qa35_build.py:333–364`, `checks/build.out:2–9` |
| 세 site 교체 | embedding과 두 layer 모두 교체 | `model.py:1560–1575` |
| BN reshape | `[N,B,K,D] → [N·B,K·D]`에서 채널 `k·D+d`가 고정됨. 각 branch·feature별 통계와 affine | `model.py:1862–1866`, `check_qa35_build.py:504–514` |
| shortcut | 이전 층 전류와 BN 출력을 같은 branch에서 더함 | `model.py:1863–1866` |
| branch-major query | 마지막 pre-reset membrane을 `[N,B,1,4D]`로 전달 | `model.py:1865–1867`, `check_qa35_build.py:515–519` |
| graded / spike query | S2는 `kv[0]`에 Linear·BN을 한 번 적용. S2q만 복사 후 LIF | `layers.py:284–297` |
| key·value | hippocampus의 기존 LIF spike 유지 | `layers.py:242–248,267–278` |
| decoder 입력 | attention 뒤 branch 평균으로 D 복원 | `model.py:1747–1762` |
| SHD 검사 | CONDS, `neo_dend`, SSA `q_form`, 세 site, tau, reset, BN, W_i, query LIF, linrec 검사 적절 | `train_shd_qa30.py:84–94,124–180` |
| SHD `frk` | K축을 보존하고 나머지 축의 spike를 합산한다. 분모도 branch별 원소 수와 일치 | `train_shd_qa30.py:265–295` |
| W_q 초기값 | Q1과 동일한 CPU RNG fork 및 초기화 순서 | `model.py:1461–1475,1576–1590`, `checks/build.out:24–43` |

u1은 실제 출력 기준 float32 최대 차이 `3.58e-7`, float64 `3.33e-16`이다. 등록할 subtract만 보면 float32 최대 `2.38e-7`이다. 허용치 완화를 문제 삼을 이유는 없다. 다만 u1은 해당 입력과 길이에서의 수치 검증이며, 모든 가능한 입력에 대한 bitwise 보증으로 확대하면 안 된다.

W_q는 제공된 b2에서 양 과제 모두 68개 공유 tensor와 함께 동일하게 시작한다. 실제 build check는 seed 42를 쓴다. 나머지 네 seed의 실측 동일성은 **미확인**이다. `check_qa35_build.py:303,391–396`

### energy와 decoder 관련 주의

`DendriteLIF`의 `_fr_record=True`, `_fr_kind='lif'`, tuple의 첫 출력이 spike인 구현은 적절하다. 실제 smoke CSV에도 `lif,neo`로 MIT-BIH 1536개, SHD 512개가 기록됐다. `neurons.py:726–730,765–767`, `smoke/mitbih_memd_dend_lr_neuron_energy.csv:3,10–11`, `smoke/shd_S2_pe0_neuron_energy.csv:3,10–11`

`energy.py`와 syops hook 본체가 제공되지 않아 neuron 갱신의 정확한 계수와 중복·누락 여부를 독립적으로 확인하는 것은 **미확인**이다. 현재 L5와 같이 syops synaptic estimate, recorder neuron energy, attention 보조 추정량을 구분해야 한다. `train_shd_qa30.py:344–345,505–508`, `summarize_qa35_shd.py:1206–1212`

SHD는 학습 시에도 `train_mode='testing'`으로 decoder를 실행하지 않는다. 반면 `model._training()`은 `weak_decoder`를 호출한다. 따라서 MIT-BIH에서 `alpha=0`이라고 decoder 계산 비용도 0이라고 해석하면 안 된다. 실제 MIT-BIH trainer 호출 경로는 **미확인**이다. `train_shd_qa30.py:239–246`, `model.py:2005–2033`

## 4. Q3 — judge와 판정 규칙

### fail-closed 범위

전체적으로 SHD main judge의 검증 강도가 높다.

- MIT-BIH는 RESULT key 집합, 중복, 고정값, seed 완전성, sha, folder, config manifest, KEYSIG, τ, 유한성, 비영 W_q를 검사한다. `summarize_qa35_mitbih.py:160–183,205–229,326–352,425–448,531–557`
- SHD는 정확한 key 순서, correct count 복원, speaker subset 합계, energy 산술, 첫 validation maximum, test probability와 macro-F1 재계산, checkpoint 및 run hash를 확인한다. `summarize_qa35_shd.py:295–362,765–858`
- SHD MAC은 F 45.5270, Q1 52.0806, S2/S2q 52.2342를 모든 seed에서 문자열까지 대조한다. `summarize_qa35_shd.py:111–113,1098–1101`
- SHD weight list는 44개 정확한 집합과 hash를 확인한다. `summarize_qa35_shd.py:867–900`
- 공동 judge는 두 단독 judge를 재계산하고 decision JSON 전체를 대조한다. `summarize_qa35.py:204–225`

제공된 두 manifest의 SHA-256은 judge에 기록된 상수와 일치한다. 8개 학습 파일의 Git blob ID도 `diff_training.patch`의 변경 후 ID 앞자리와 모두 일치한다. `summarize_qa35_mitbih.py:103–104`, `summarize_qa35_shd.py:185`, `diff_training.patch:1–2,27–28,56–57,88–89,209–210,285–286,315–316,375–376`

### qa31·qa32 규칙과의 일치

| 규칙 | 판정 |
|---|---|
| 5-seed rule | 동일. 평균 ±0.5 %p inclusive, 해당 방향 4/5 이상, 0은 양쪽 모두 제외 |
| bar A | 동일. 평균 ≥ +0.1 %p 및 두 조건의 평균 syn energy 비 ≤ 1.5 |
| bar B | 동일. 평균 ≤ −0.1 %p 및 역방향 energy 비 ≤ 1.5 |
| MIT-BIH rounding | qa31과 동일한 4-corner 방식 |
| SHD rounding | 같은 규칙이며 qa35는 energy 계산을 `Fraction`으로 강화 |
| reading | 기존 우선순위 유지. SHD의 명확한 accuracy verdict는 bar rounding보다 우선 |
| activity | qa35가 범위와 대상을 확장한 신규 규칙 |

근거는 `ref/summarize_qa31_mitbih.py:622–678`, `summarize_qa35_mitbih.py:707–763`, `ref/summarize_qa31_shd.py:583–606,628–643`, `summarize_qa35_shd.py:904–943,960–982`이다.

qa32는 제공된 driver에서 gate, 44개 weight list, 최종 hash 재검사 절차의 계승을 확인했다. qa32 judge 본체가 없어 모든 통계 규칙의 완전 일치는 **미확인**이다. `ref/qa32_driver.sh:174–196`

### 공동 label

`direction()`의 우선순위는 합리적이다.

1. `withheld`가 하나라도 있으면 보류
2. `reversed`가 하나라도 있으면 `not supported`
3. 최소 한 과제가 `shown`이고 나머지가 `reversed`가 아니면 `supported`
4. 나머지는 `not shown`

구현과 조합 test가 일치한다. `summarize_qa35.py:57–89`, `test_summarize_qa35.py:72–98`

단, `supported`는 **최소 한 과제에서 개선되고 다른 과제에서 명확한 역전이 관찰되지 않았다는 사전 규칙상의 판정**이다. 두 과제 모두 개선됐다는 주장이나 다른 과제의 non-inferiority를 보증하지 않는다.

BX-07의 MIT-BIH rounding 예외만 반드시 정확하게 공개하면 된다.

## 5. Q3·Q6 — 사전 예상 채점과 공개

### P1–P13 채점표 권고

예상 파일의 원문과 작성 시각은 그대로 보존한다. 아래 기준을 별도 addendum으로 확정하는 것이 좋다.

| 예상 | 채점 기준 |
|---|---|
| P1–P3 | 해당 accuracy verdict가 `no clear difference`이고 평균 ≤ 0이면 적중. `bar only`와 `reverse bar only`의 처리도 명시한다. |
| P4 | G2 SHD accuracy verdict가 `no clear difference` |
| P5 | 두 과제 모두 G3 `no clear difference`이고 SHD 평균 < 0 |
| P6 | 20 run 모두 pooled 기준 통과. S2q query LIF 포함. MIT-BIH τ32 < 1%는 현재 측정 불가이므로 별도 `N/A` |
| P7 | 5-seed 평균 syn energy의 비로 계산. 1.0–1.5는 양끝 포함. 반올림 범위가 예상 경계를 넘나들면 해당 항목 보류 |
| P8 | E2의 두 과제 `train_step_s`, `train_peak_bytes` 네 항목 모두 `higher`. Q1 대비 “무겁다”의 지표는 모호하므로 별도 기술 |
| P9 | parameter 수 동일성. 구조 확인 항목으로 분리 |
| P10 | E1의 2과제 × 4 metric 모두 `similar` |
| P11 | MIT-BIH E2의 명시한 세 metric 모두 `higher` |
| P12 | MIT-BIH E3의 학습 시간과 학습 peak 모두 `higher`. 원문이 채점값을 확정함 |
| P13 | SHD E2/E3의 학습·추론 시간 네 항목 `lower`, 학습 peak는 E2 `higher`, E3 `similar` |

`predictions_qa35.md:9–17,33–38`

복합 예상은 세부 항목과 전체 AND 적중을 함께 보고하는 것을 권한다. 판정 불능·활성 실패·등록 실패는 `N/A`와 원래 관찰값을 함께 남기며 적중으로 계산하지 않는다.

### 예상 작성 전 노출

§0과 §7에서 먼저 공개한 방향은 좋다. 다만 다음 구분이 필요하다.

| 예상 | 권고 분류 |
|---|---|
| P1–P9 | 작성자 진술 기준 qa35 출력에 대해 blind. 저장 결과를 이용했으며 P5는 선행 SHD 결과에 의존 |
| P10 | 두 과제 모두 일부 informed. SHD는 양쪽 worker 수치를 확인했고 MIT-BIH도 S2 worker와 양쪽 smoke 시간을 확인 |
| P11·P12 | MIT-BIH F/Q1의 worker 수치는 보지 않았으나 공통 분자인 S2를 봤으므로 partially informed |
| P13 | informed |

근거는 `predictions_qa35.md:3–5,25–38`, `qa35_prereg_entry_draft.md:5–6,135–158`이다.

작성 시각과 실제 열람 순서를 입증하는 독립적인 당시 로그는 **미확인**이다. 디버그 worker 원본과 smoke peak도 제공되지 않아 숫자를 독립 대조하지 못했다.

추가로 §7의 MIT-BIH 32초는 제공된 출력상 `time_s`이며 runner의 시작부터 종료까지의 시간이다. 순수 epoch 시간과 구분해야 한다. `smoke/mitbih_raw.txt:1–2`, `scripts/run_mitbih4.sh:316–317,352–355`

### smoke 발화율 정정

초안의 SHD 수치는 `diag.csv`의 첫 256개 validation 표본 값과 일치한다. `train_shd_qa30.py:58,263–295,460,472`

활성 판정과 동일한 **test `neuron_energy.csv`의 rho**로 정리하면 다음과 같다.

| 과제 | 조건 | embedding | layer 1 | layer 2 | query LIF |
|---|---|---:|---:|---:|---:|
| MIT-BIH | S2 | 0.790% | 1.052% | 1.543% | — |
| MIT-BIH | S2q | 0.785% | 1.145% | 1.563% | 7.090% |
| SHD | S2 | 1.506% | 1.293% | 1.702% | — |
| SHD | S2q | 1.784% | 1.446% | 1.898% | 6.894% |

근거는 `smoke/mitbih_memd_dend_lr_neuron_energy.csv:3,10–11`, `smoke/mitbih_memd_dendq_lr_neuron_energy.csv:3–4,11–12`, `smoke/shd_S2_pe0_neuron_energy.csv:3,10–11`, `smoke/shd_S2q_pe0_neuron_energy.csv:3–4,11–12`이다.

SHD τ32의 0.2–0.5%는 1 epoch 뒤 validation 진단값으로 적절하다. `smoke/shd_S2_pe0_diag.csv:3`, `smoke/shd_S2q_pe0_diag.csv:3`

MIT-BIH의 τ32 발화와 τ4 위주의 spike stream이라는 설명은 **추측**이며 실제 branch별 수치는 **미확인**이다.

본 등록은 smoke와 일부 debug 결과를 본 뒤 확정하는 등록이다. KEYSIG와 MAC 상수도 smoke에 기반한다. 예상의 사전성과 전체 protocol 확정 시점을 구분해 공개해야 한다. `summarize_qa35_mitbih.py:94–98`, `summarize_qa35_shd.py:111–113`

## 6. Q4 — 시간·메모리 측정

### 전체 판정

현재 protocol은 동일 hardware와 software stack에서의 **구현 비용 microbenchmark**로 적절하다. BX-01–04를 해결하고 측정 범위를 명확하게 하면 사용자 이유를 조사할 수 있다.

장점은 다음과 같다.

- 모델마다 새 process를 사용한다.
- 실제 trainer에서 모델과 optimizer를 생성한다.
- 실제 training batch를 재사용한다.
- 추론을 optimizer state 생성 전에 측정한다.
- warm-up 뒤 peak를 초기화하고 측정 양끝에서 CUDA synchronize를 수행한다.
- 반복별 ratio와 0.95/1.05 경계를 고정한다.

`qa35_efficiency.py:136–233,268–308`

`max_memory_allocated()`는 모델과 batch를 포함한 process의 PyTorch peak allocated memory다. 전체 GPU 점유량이나 allocator reserved memory와 구분해야 한다.

### E1·E2·E3의 역할

| 비교 | 해석 | 권고 |
|---|---|---|
| E1 S2 / S2q | 같은 soma-free 모델에서 query LIF 유무에 따른 비용 | **사용자 이유의 주 비교** |
| E2 S2 / F | 현재 기준 모델 대비 전체 변경의 비용 | 실용적 보조 비교 |
| E3 S2 / Q1 | 같은 query 형태와 명목 parameter 수에서 Neocortex 변경의 비용 | G1에 대응하는 보조 비교 |

시간과 메모리를 함께 절감했다고 표현하려면 해당 과제의 같은 실행 종류에서 시간과 peak가 모두 `lower`여야 한다는 해석을 권한다. 학습과 추론은 분리하고 한쪽만 개선되면 개별 결과로 보고한다. 새 종합 label을 만들 필요는 없다.

### 메모리 해석에서 빠진 중요한 비용

현재 `model.py:400–407`에서 query projection에 들어가기 전에 이미 `expand(...).contiguous()`로 전체 branch source를 T_h회 materialize한다. 이후 `layers.py:294–297`에서 첫 copy만 읽어 Linear와 BN을 적용한다.

따라서 Linear와 BN을 한 번만 계산한다는 설명은 맞지만, projection 전의 큰 tensor 복사 비용은 남아 있다.

등록 batch와 float32 기준으로 해당 S2 tensor 하나의 크기를 계산하면 다음과 같다.

| 과제 | `[T_h,B,N,4D]` | 크기 |
|---|---|---:|
| MIT-BIH | `[4,512,11,1536]` | 132 MiB |
| SHD | `[4,32,100,512]` | 25 MiB |

`model.py:407`, `scripts/run_mitbih4.sh:317–321`, `scripts/run_shd_qa30.sh:87–91`, `qa35_prereg_entry_draft.md:64–65`

이 값은 tensor 크기 계산이며 실제 peak 증가량은 **미확인**이다. `DendriteLIF`가 모든 site의 spike와 pre-reset membrane을 stack하는 비용도 존재한다. `neurons.py:755–767`

현재 구현을 유지해 측정하고 이 비용을 한계에 공개하는 것을 권한다. projection 전 복사를 최적화하려면 후속 구현 비교로 분리하는 편이 해석하기 쉽다.

### SHD linrec 혼입

**F의 linrec를 단순히 끈 측정을 필수 보조 실험으로 추가할 필요는 없다.**

`neurons.py:652–668`의 설명대로 linrec를 끄면 기존 predictor가 history를 다시 stack하고 합산하는 O(T²) 경로를 사용한다. 현재 linrec도 O(T)의 순차 업데이트이며, S2도 O(T)의 순차 업데이트다.

또한 population 경로에는 매 step `.item()`과 통계용 tensor 생성이 존재한다. `neurons.py:674–688`

**추측:** 이 구현 차이가 SHD 디버그에서 관찰된 F/Q1의 긴 시간에 영향을 줬을 가능성이 있다. 실제 기여량과 병목은 **미확인**이다.

추가 진단이 필요하면 아래 순서를 권한다.

1. 등록 E2/E3는 현재 학습 구현 그대로 유지한다.
2. 별도 보조 측정에서 F와 Q1의 비발화 branch를 S2와 비슷한 O(T) Euler loop로 구현한다.
3. soma는 보존하고 기존 경로와 forward·gradient 일치 여부를 먼저 확인한다.
4. 보조 측정에는 정식 E label을 부여하지 않는다.

MIT-BIH에서도 F/Q1은 `neo_linrec=0`이다. 따라서 이 구현 혼입은 SHD에만 있는 한계가 아니다. `qa35_config_manifest.json:84`, `checks/build.out:74–81`

### 다른 GPU의 학습 job

host load를 기록하기만 하는 protocol은 실제 공유 환경 비용 측정으로는 허용 가능하다. 다만 5%처럼 작은 차이를 해석할 때는 약하다.

**추측:** 다른 GPU의 job이 CPU scheduling, memory bandwidth, CUDA launch 지연 등에 영향을 줄 수 있다. 현재 자료로 영향의 크기는 **미확인**이다.

가능하면 모든 학습이 끝난 시점에 EFF를 수행한다. 동시 실행이 불가피하면 CPU affinity, thread 수, 다른 GPU의 compute process, 측정 중 host load를 기록하고 사후에 유리한 반복만 다시 선택하지 않는다.

## 7. Q5 — driver와 점검 범위

### driver의 정상 경로

| 항목 | 판정 | 근거 |
|---|---|---|
| lock | 동일 worktree 내 train/EFF 상호 배제 적절 | `scripts/qa35_driver.sh:82–85` |
| HEAD·clean | tag commit 동일성 및 지정 경로의 tracked·untracked code 검사. detached 여부 자체는 검사하지 않음 | `scripts/qa35_driver.sh:114–143` |
| dataset | MIT-BIH 두 CSV와 SHD NPZ의 hash 고정 | `scripts/qa35_driver.sh:130–141` |
| 자원 | R20 > R16 > R8 우선순위 강제. 자동 선택은 수행하지 않음 | `scripts/qa35_driver.sh:161–183` |
| queue·pool | 2개 gate, 20개 main job, worker 반환값과 한 번씩 실행했는지 확인 | `scripts/qa35_driver.sh:62–71,87–112,194–220` |
| stage gate | 두 gate 모두 성공하고 자원 재확인 후 stage 2 진입 | `scripts/qa35_driver.sh:222–229` |
| weight 목록 | SHD 44개·MIT-BIH 22개 생성 및 개수 확인 | `scripts/qa35_driver.sh:230–237` |
| judge 3개 | 단독 둘이 성공해야 joint 실행 | `scripts/qa35_driver.sh:240–255` |
| 마지막 확인 | 두 목록 재검사 후 세 judge 모두 rc 0이어야 `ALL DONE` | `scripts/qa35_driver.sh:256–265` |
| EFF | BX-01–04 수정 필요 | `scripts/qa35_driver.sh:145–153` |

학습 driver의 기본 골격은 승인할 수 있다. 추가로 공식 reading은 `registered=true` JSON만으로 성립하지 않고 driver의 `ALL DONE`까지 필요하다는 점을 초안 §6에 써야 한다.

### 1089 PASS와 109 PASS의 의미

제공된 결과는 `checks/cmd.out:1–5`, `checks/build.out:1–111`, `checks/tests.txt:1–9`에서 확인된다.

command check의 legacy argv 및 parser 비교, 신규 조건과 잘못된 suffix 거부 검사는 유용하다. `scripts/check_qa35_cmd.sh:81–125,251–259,330–353`

다만 다음을 입증하지는 않는다.

- 실제 driver 전체 경로의 실패 처리
- EFF parent CLI의 isolated import
- worker가 실제로 동일한 batch를 받았는지
- gate 통과 후 artifact 변경과 목록 자체의 변경
- 모든 seed에서의 초기화 및 학습 경로 동일성
- 초기 0이 아닌 attention count의 정확성

qa33 위로 이동할 때는 manifest 생성기의 `--extra` 지원뿐 아니라 155/156개 key를 고정한 test와 비교 대상 key 집합도 검토해야 한다. `make_qa35_manifest.py:49–75`, `test_summarize_qa35_mitbih.py:448–452`, `test_summarize_qa35_shd.py:837–844`

## 8. 사용자 결정 사항 — 초안 §13

| 결정 | 내 권고 | 이유 |
|---|---|---|
| 1. reset | **subtract 유지** | F soma의 reset 형태와 일관되고 느린 branch의 발화 후 reset 크기를 통제한다. |
| 2. 층간 읽기 | **공유 W_i + branch별 BN 유지** | Q1과 projection 형태 및 parameter 수를 맞추면서 branch stream을 유지한다. |
| 3. S2q | **포함** | G3와 E1이 사용자의 query spike 제거 선택을 직접 비교한다. 10 run을 추가할 연구 가치가 있다. |
| 4. 시간 + 메모리 | **E1 주 비교, E2·E3 보조** | query LIF 제거, F 대비 실용 비용, Q1 대비 architecture 비용을 구분할 수 있다. |
| 5. 추가 대조 | **이번에는 생략** | G1의 복합 변경을 명시하면 된다. memoryless, reset 대조, matched implementation은 후속 연구로 적절하다. |
| 6. 초기 발화 보정 | **없음 유지** | 추가적인 data-dependent 초기화 없이 먼저 검증할 수 있다. 초기 침묵과 branch별 진단은 공개한다. |

근거는 `qa35_prereg_entry_draft.md:227–234`, `out_BM.md:610–621,957–979`이다.

## 9. BX2 필요 여부

**설계 변경 P1 없음. 현재 권고를 적용하는 경우 BX2 설계 재감사는 불필요하다.**

다만 등록 직전 수정본에 대해서는 아래 항목을 집중적으로 재확인해야 한다.

- EFF 공식 호출과 첫 성공 attempt 보존·검증
- 활성 CSV와 weight list의 완전성
- MIT-BIH rounding 예외와 예상 채점표
- 최종 base·TRAIN_BLOBS·manifest·tag 일치
- 기존 두 FAIL 해소 및 skip 없는 precheck

reset 변경, calibration 도입, branch별 강제 하한 추가, S2q 삭제, G1 변경, 새로운 종합 효율 판정 규칙 도입처럼 연구 설계나 판정 대상을 변경한다면 BX2를 권한다.

현재의 승인 범위는 **설계안 자체**다. P1 수정 전의 코드와 초안은 아직 등록 가능한 최종본으로 승인하지 않는다.