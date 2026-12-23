판정: **수정 후 승인**

30 run 설계와 Q0 / Q1 / Q2 구현은 타당하다. 용량을 맞춘 추가 대조는 이번 등록의 필수 조건이 아니다. 다만 공동 판독의 입력 검증, SHD의 보류 규칙, Q2 무발화 처리, 등록 전 열람 범위는 등록 전에 고쳐야 한다.

아래 파일 경로는 별도 표시가 없으면 `BN/code/` 기준이다.

## P1 — 등록 전 필수 수정

### P1-1. 공동 판독기가 미등록 판독을 받아들인다

- **근거** `summarize_qa31.py:32–45,71–74`, `summarize_qa31_mitbih.py:717–724,804–826`, `summarize_qa31_shd.py:576–610`, `test_summarize_qa31.py:34–43`
- **실패** MIT-BIH는 `weights_sha256`이 비어 있지 않으면 통과한다. 실제 시험에서도 `{'a':'b'}`가 통과한다. `--no-code-check`로 생성한 결과도 구별하지 못한다. SHD는 gate를 거치지 않아도 `registered_reading=True`를 생성한다. 두 판독의 G1 문자열만 바꿔도 공동 방향을 바꿀 수 있다.
- **수정** 두 judge에 공통으로 등록 여부, code 검사 여부, gate 통과 여부, 등록 commit, 대상 행 수, artifact 수를 기록한다. MIT-BIH 16개와 SHD 15개 run의 manifest를 확인한다. 공동 판독기가 비교 결과에서 reading을 다시 산출하고 입력 reading과 대조한다. 등록 tag와도 대조한다. 검사 생략 결과는 공동 판독에 사용할 수 없게 한다.

현재 driver의 정상 순서에서는 두 gate와 judge를 실행한다. 문제는 공동 판독기 자체가 그 사실을 보증하지 못한다는 점이다.

### P1-2. SHD의 energy 보류가 공동 정확도 방향을 바꾼다

- **근거** `prereg_draft.md:76–79,90–95`, `summarize_qa31_shd.py:491–499`, `summarize_qa31.py:48–61`, `test_summarize_qa31_shd.py:327–334`
- **실패** SHD에서 다섯 seed 모두 정답이 3개씩 늘면 평균은 +0.132509 %p다. 정확도 판정은 확정된 no clear difference다. Energy 비가 정확히 1.5이면 bar A만 보류해야 한다. 현재 코드는 reading도 `withheld`로 바꾼다. MIT-BIH G1이 shown이어도 공동 방향은 withheld가 된다. 이 동작을 시험도 정답으로 고정했다.
- **수정** SHD의 공동 방향 입력은 `accuracy_verdict`에서 만든다. 이 사례는 MIT-BIH shown과 결합하면 supported다. SHD의 bar 보류는 별도 표시한다. MIT-BIH의 전체 비교 보류는 등록한 대로 유지한다.

### P1-3. Q2가 실제로 무발화하면 SHD 전체 판독이 멈출 수 있다

- **근거** `prereg_draft.md:89–95`, `layers.py:302,339–345`, `train_shd_qa30.py:281–299`, `summarize_qa31_shd.py:401–403,502–505,529–535`
- **실패** Q2 query가 test 전체에서 0이면 bias를 껐으므로 QKᵀ와 AV도 0이다. `attn_ops.csv`의 세 비용 값이 0이 된다. judge는 이 값들이 모두 양수여야 통과시킨다. 따라서 G2 label 제한에 그칠 현상이 G1과 공동 방향까지 막는다.
- **수정** 보조 attention 연산량은 유한한 0 이상을 허용한다. `attn_uJ`와 두 연산 수의 산술 일치를 검사한다. 정상적으로 계산된 0은 기록한다. Q2 활동 실패 때는 G2의 해석만 제한한다. 완전 무발화 시험을 추가한다.

### P1-4. Q2 활성 열의 식별과 출력 제한이 불충분하다

- **근거** `prereg_draft.md:89`, `summarize_qa31_shd.py:332–334,404–428,599–611,643–648`, `summarize_qa31.py:79–83`
- **실패** `fr:other.ssa.q_lif.neuron`도 통과한다. 중복 CSV 열은 `DictReader`에서 하나로 합쳐질 수 있다. 발화율 1.2도 활성 통과다. 활성 실패 후에도 일반 표와 공동 표에 G2 shown이 그대로 표시된다.
- **수정** 등록한 전체 열 이름을 정확히 한 번 요구한다. Q0 / Q1에서는 금지한다. 모든 발화율과 silent 비에 `[0,1]`을 적용한다. CSV 원본 header의 중복도 거부한다. 활동 실패 때는 수치 판정과 해석 허용 여부를 분리한다. 공동 표에도 `G2 label withheld: low activity`에 해당하는 제한을 직접 표시한다.

### P1-5. 등록 전 점검에서 평가 자료를 사용한 범위를 더 공개해야 한다

- **근거** `prereg_draft.md:128–155`, `check_qa31_build.py:92–100,140–149,176–183,206–223`, `checks/smoke/mitbih_raw.txt:1–4`, `checks/smoke/shd_raw.txt:1–4`
- **실패** 초안은 학습 전 모델의 16 sample loss를 봤다고만 쓴다. 실제 점검은 MIT-BIH test 16개와 SHD validation 16개로 CE 역전파와 AdamW 1 step까지 한다. 두 과제의 1-epoch smoke는 전체 test 성능을 이미 계산했다. SHD의 0.001 문턱과 예상이 언제 결정됐는지도 불명확하다.
- **수정** 자료 출처, 표본 수, optimizer step, 점검용 weight의 정식 학습 미사용 여부를 명시한다. Smoke에서 계산한 지표와 실제 열람한 지표를 구분한다. 예상과 활성 문턱이 smoke 전후 언제 고정됐는지 적는다. 관측 후 예상은 별도 채점한다.

정식 학습에 점검용 weight가 재사용됐다는 증거는 없다. 이번 문제는 공개 범위다.

## P2 — 판독 신뢰성과 실행 계획 보강

### P2-1. 체크포인트 대체와 손상을 충분히 거부하지 않는다

- **근거** `summarize_qa31_mitbih.py:456–480,682–697`, `summarize_qa31_shd.py:359–361,429–442`, `test_summarize_qa31_mitbih.py:80–90`, `test_summarize_qa31_shd.py:112–121`
- **실패** MIT-BIH Q0와 gate는 비어 있지 않은 weight 파일이면 된다. Q1 / Q2는 W1 모양만 같아서 서로 바꿔도 통과할 수 있다. SHD 역시 Q2의 `q_lif.neuron.tau`, `b`를 요구하지 않는다. 시험의 정상 fixture에도 이 buffer가 없다. W1에 NaN이 있어도 비율이 NaN인 채 JSON이 생성될 수 있다.
- **수정** 조건별 전체 state dict key와 shape를 검사한다. Q2에만 query LIF buffer를 요구한다. 값과 유한성을 확인한다. W1 제곱합은 유한한 양수여야 한다. JSON에는 `allow_nan=False`를 적용한다. 완성 직후의 weight hash와 판독 시 hash를 대조한다.

### P2-2. SHD의 config와 CSV 검사가 부분적이다

- **근거** `summarize_qa31_shd.py:88–96,322–329,355–376,392–426`, `docs/log_20261223_0723_qa30_results.md:213–219`
- **실패** qa30 BL 지적 일부가 남았다. `pop_taus`, `neo_reset`, `num_layers`, `head_pool`, `best_val_acc` 등의 변조를 config 검사만으로 잡지 못한다. `final+result.csv`도 지정 17개 열을 요구하지 않고 RESULT와 겹치는 열이 17개 이상인지만 본다.
- **수정** SHD에도 전체 config manifest를 두거나 검사 대상과 제외 대상을 명시한다. 정확한 필수 CSV 열 집합과 중복 여부를 검사한다. `diag.csv`의 validation accuracy도 해당 epoch 로그와 대조한다. 판정에 사용한 `diag.csv` hash를 manifest에 추가한다.

### P2-3. MIT-BIH 사전 점검과 실제 실행의 경로 조건이 다르다

- **근거** `qa31_config_manifest.json:123`, `summarize_qa31_mitbih.py:365–375,382–405`, `scripts/qa31_driver.sh:90–97`, `scripts/run_mitbih4.sh:305–314`, `checks/precheck_mitbih.out:1`
- **실패** 동일한 CSV라도 `DATA` 경로 문자열이 manifest의 절대경로와 다르면 gate 학습 30 epoch 뒤에 거부된다. 현재 precheck는 manifest 구조만 확인한다. 제공된 PASS 출력은 `--no-code-check`를 사용했다.
- **수정** 실행 전에 `DATA`와 manifest의 `root_path`를 대조한다. 또는 경로를 runspec으로 분리하고 정규화한 경로와 자료 hash를 확인한다. 등록 commit에서 code 검사를 켠 precheck 결과를 따로 남긴다.

### P2-4. 등록 commit에서 명령 점검이 실패할 수 있다

- **근거** `scripts/check_qa31_cmd.sh:48–49,131–144`, `summarize_qa31_mitbih.py:483–511`, `prereg_draft.md:3,40,140–145`
- **실패** k0a는 NSMT 전체의 변경을 읽고 기존 파일 변경이 학습 파일 8개와 정확히 같아야 한다. 등록문을 `NSMT/docs/MODI_PROJECT_LOG.md`에 추가하면 그 변경도 잡힌다. 반대로 judge의 `outside_change()`는 `/results/`와 `/qa_2026` 아래 모든 변경을 허용한다. 이곳의 실행 파일도 제외된다.
- **수정** 등록문 경로만 명시적으로 허용한다. 두 검사의 비교 범위를 통일한다. 결과·분석 경로의 실행 코드도 검사한다. `TRAIN_BLOBS` 불일치와 허용 밖 파일 추가를 실제로 거부하는 시험을 넣는다.

제공된 학습 파일 8개의 Git blob ID는 모두 `TRAIN_BLOBS`와 일치했다. 기준 대비 변경도 `checks/qa31_tracked.diff`와 일치했다.

### P2-5. 보고 전용 비교에 정식 판정이 출력된다

- **근거** `prereg_draft.md:88`, `summarize_qa31_mitbih.py:720–724,771–773`, `summarize_qa31_shd.py:480–488,603–606,644–648`
- **실패** 초안은 판정 없음이라고 한다. 실제 출력은 Q1 − L, Q1 − D, Q2 − Qs 등에 better / worse, bar, shown까지 붙인다. SHD 부분 집합과 macro-F1에도 verdict가 붙는다.
- **수정** 보고 전용 표는 seed별 차이, 평균, 부호 수와 비용 비만 남긴다. 판정을 표시할 계획이라면 등록문을 고쳐 탐색적 판정임을 명확히 한다. 공동 방향과 contribution에는 사용하지 않는다.

### P2-6. MIT-BIH energy bar의 구성상 불가능 주장은 근거가 부족하다

- **근거** `prereg_draft.md:97–108,136`, `layers.py:277–280`, `summarize_qa31_mitbih.py:587–618`, `checks/smoke/mitbih_raw.txt:1–4`
- **실패** projection의 고정 MAC 비용은 계산할 수 있다. 전체 `syn_energy_uJ`에는 학습 후 달라지는 발화 비용도 들어간다. 특히 G1은 분모 Q0도 새로 학습한다. Smoke 비만으로 모든 정식 run의 1.5 초과를 증명할 수 없다.
- **수정** “G1·G3·G4의 bar A 실패를 예상한다”로 낮춘다. 불가능이라고 쓰려면 비교별 상·하한을 제시한다. 실제 판정은 등록한 평균 energy 비와 반올림 규칙을 적용한다.

| token당 1회 projection의 추가 MAC 비용 | MIT-BIH | SHD |
|---|---:|---:|
| W0 | 7.461 µJ | 7.537 µJ |
| W1 | 29.845 µJ | 30.147 µJ |

SHD smoke에서 F 대비 MAC 증가는 각각 1.6384 M과 6.5536 M이다. 계산과 정확히 맞는다. Q2의 LIF가 W1 비용을 줄이지 않는다는 설명도 맞다.

### P2-7. G1과 G2의 허용 문장을 좁혀야 한다

- **근거** `prereg_draft.md:23–25,83–95,113–125`, `summarize_qa31_mitbih.py:647–668`, `summarize_qa31_shd.py:519–539`
- **실패** G1은 입력 정보량, projection 용량, 마지막 soma의 적분·reset 경로 사용 여부가 함께 바뀐다. G2 reversed의 자동 문구는 아직 학습하지 않은 2단계의 정확도 비용까지 말한다. MIT-BIH에서는 Q2 활성도 확인하지 않는다.
- **수정** G1은 두 readout 구성의 재학습 비교로 한정한다. G2는 “soma를 유지한 1단계에서 query LIF를 추가한 Q2가 Q1보다 높았다”까지만 허용한다. MIT-BIH에는 활성 미확인을 병기한다. SHD의 0.001은 저활성 경고 기준으로 정의한다. 문턱 미달을 완전 무발화로 단정하지 않는다.

### P2-8. Driver의 배타성 및 실패 처리에 빈틈이 있다

- **근거** `scripts/qa31_driver.sh:54–74,116–139,164–167`, `docs/log_20261223_0723_qa30_results.md:95`
- **실패** `noclobber`는 `cp`의 기존 `.registered` 덮어쓰기를 막지 않는다. `flock 9`와 `sed -i` 실패도 즉시 처리하지 않는다. Queue 삭제가 실패하면 같은 job을 재실행할 수 있다. `wait "${pids[@]}"`는 마지막 PID의 상태만 반환한다. `say`의 tee 실패도 항상 종료로 이어지지 않는다.
- **수정** 등록 사본을 배타적 redirection으로 만든다. 잠금과 dequeue에 실패하면 job을 실행하지 않는다. 모든 worker의 종료 상태를 모은다. 로그 기록 실패도 전파한다. Driver 잠금의 범위가 해당 worktree임을 명시한다.

정상 경로의 stage 순서, 두 gate의 선행, HEAD와 tag 대조, job별 rc 저장, queue와 실행 목록 대조, 두 judge 성공 후 공동 판독은 적절하다.

### P2-9. 20 worker의 자원 여유가 확인되지 않았다

- **근거** `prereg_draft.md:149,159–162`, `scripts/qa31_driver.sh:52–53`, `scripts/run_shd_qa30.sh:54`, `train_shd_qa30.py:63–79`
- **실패** GPU당 4개 smoke에서 12,922 MiB였다. 단순 비례로 5개는 약 16,153 MiB다. GPU 여유 공간은 제시되지 않았다. SHD 15개가 동시에 시작하면 원본 입력 배열만 약 10.2 GiB다. CPU와 loader 경합도 있다.
- **수정** 등록 전에 GPU별 가용량, host RAM, `/dev/shm`, CPU 여유를 확인한다. 슬롯 수를 driver에서도 확인한다. 부족하면 GPU당 4개로 낮추는 조건과 실패 run 재개 규칙을 결과 열람 전에 고정한다.

### P2-10. 선택 weight와 재평가 방법을 등록문에 명시해야 한다

- **근거** `prereg_draft.md:51,88`, `load_model.py:99–146`, `train_shd_qa30.py:302–320,371–399`, `summarize_qa31_shd.py:429–439`
- **실패** SHD에서 일반 `load_mymodel(train=False)`는 마지막 epoch의 `best+model.pt`를 읽는다. 등록 평가에 사용한 최초 최고 validation weight는 `checkpoint.pth`다. “학습 끝 weight”라는 표현은 W1 분석 대상을 혼동시킨다. `load_selected()`도 반환 전에 eval mode를 설정하지 않는다.
- **수정** SHD의 평가와 W1 분석 모두 최초 최고 validation의 `checkpoint.pth`로 고정한다. 재평가 시 `load_selected()`와 `eval()`, `train_mode='testing'`을 명시한다. MIT-BIH는 마지막 epoch weight를 사용한다고 구분한다.

## P3 — 설명과 점검 정밀화

### P3-1. 2단계와 공유하는 범위를 정확히 적는다

- **근거** `prereg_draft.md:14–16,176–180`, `docs/log_20261223_1842_BM_discussion.md:21,38–42`, `neurons.py:631–640`, `layers.py:618–628`
- **실패** Q1과 2단계의 query 형태가 같다는 표현이 membrane의 동역학까지 같다는 뜻으로 읽힐 수 있다. 기존 soma 없는 경로는 branch spike를 OR로 합친다. 현재 linrec도 발화 branch를 거부한다.
- **수정** 공유 범위를 “4D → D Linear + BN, graded”로 한정한다. 2단계는 BM 기록의 B에 해당한다고 적는다. Reset 시점, shortcut 유지 여부, branch 전달 방식, linrec 적용 가능성은 별도 등록에서 정한다.

### P3-2. 계산 비용과 사용 parameter의 정의를 고친다

- **근거** `model.py:400–407,1633–1635,1867–1895`, `train_shd_qa30.py:345–349`, `check_qa31_build.py:400–410`
- **실패** Q1 / Q2는 5D 폭의 Neocortex 출력을 T_h번 실제 복사한 뒤 처음 한 장만 projection에 쓴다. MIT-BIH training forward에서는 `alpha=0`이어도 decoder를 계산한다. SHD의 `params_used`도 마지막 soma weight를 포함한다. Gradient 검사에서는 `None`과 0을 구별하지 않는다.
- **수정** decoder의 계산 여부와 loss 기여 여부를 구분한다. SHD의 used는 “weak decoder 제외”로 적는다. 마지막 soma의 task gradient와 AdamW 갱신 여부를 따로 확인한다. 시간·메모리 절감은 후속 실측 대상으로 둔다.

### P3-3. 빌드 점검을 독립 계산이라고 부르는 범위를 좁힌다

- **근거** `check_qa31_build.py:185–205,242–245,373–397`, `layers.py:270–280`
- **실패** branch 재계산은 같은 neuron의 `analog='members'`를 호출한다. Q2도 같은 `q_lif`를 다시 호출한다. 공통 적분 오류는 놓칠 수 있다. Q2의 T_h도 관측한 출력에서 가져온다. Branch 폭 검사 일부는 `w = in_features + C`를 다시 역산하는 항등식이다.
- **수정** 작은 합성 입력으로 τ별 수식과 Q2의 4-step spike를 직접 계산하는 시험을 추가한다. K=4와 T_h=4를 명시적으로 확인한다. RNG 검사는 NumPy state 전체를 비교한다.

### P3-4. 정식 실행과 smoke의 표현을 정리한다

- **근거** `prereg_draft.md:47–55,145–155,172`, `train_shd_qa30.py:377–399`, `scripts/run_shd_qa30.sh:53–77`, `docs/log_20261223_0723_qa30_results.md:220–222`
- **실패** `diag.csv`의 형식은 소수점 여섯 자리가 아니라 `.6g`다. Smoke의 `time_s`는 runner 전체 시간이다. SHD test 성능 평가는 한 번이지만 비용 측정 순회가 추가된다.
- **수정** 유효숫자 6자리, 전체 run 시간, 성능 평가 1회와 비용 측정용 추가 순회를 구분한다. Smoke의 SHA는 변경 전 HEAD를 가리킨다는 점도 적는다.

### P3-5. SHD runner의 기본 저장 위치를 보호한다

- **근거** `scripts/run_shd_qa30.sh:35–37,46–49,62–77`
- **실패** 새 조건을 `SUITE` 없이 직접 실행하면 기존 qa30 저장 결과에 RESULT 또는 SKIP을 append한다. 고정한 저장 파일 hash가 깨진다.
- **수정** Q0 / Q1 / Q2에는 별도 SUITE를 요구하거나 qa31 전용 기본값을 지정한다. 기존 조건의 기본값은 유지한다.

## 설계 및 구현에서 승인하는 부분

| 항목 | 감사 판단 |
|---|---|
| 사용자 요청 해석 | (가)를 branch 자체 발화·reset으로 기록하고 Q2를 대조로 유지한 결정은 타당하다. 정식 30 run과 gate 2 run을 구분하면 된다. |
| G1 | 2단계 후보를 검토할 근거로 적합하다. Soma 제거의 효용까지 판정할 수는 없다. |
| 용량 대조 | 이번 30 run에는 필수로 추가하지 않아도 된다. 정보 효과를 분리해 주장하려면 후속 등록에서 필요하다. |
| G3 / G4 | G3 = G1 + G4는 seed별로 성립한다. 독립 증거로 세지 않는 결정이 맞다. |
| 공동 방향 | P1-2 수정 후 기존 우선순위가 타당하다. 한 과제 shown과 다른 과제 reversed의 조합은 not supported다. |
| 5-seed 규칙 | 평균 ±0.5 %p, 같은 방향 4 / 5, 동점 제외가 올바르게 구현됐다. 통계적 유의성이나 동등성 근거로 사용할 수 없다. |
| 반올림 | MIT-BIH의 정확한 유리수 4-corner 검사는 적절하다. SHD 정답 수 복원과 정확한 분수 판정도 적절하다. |
| W1 block 비 | 제곱 Frobenius norm 비를 보고하는 것은 적절하다. BN, branch 간 상관, 입력 크기 때문에 시간척도별 효용으로 해석할 수 없다. |
| 허용·금지 문장 | §7의 금지 사항은 적절하다. G2의 2단계 외삽만 삭제해야 한다. |

**Forward 경로에서도 등록 조건에 영향을 주는 계산 오류는 발견하지 못했다.**

- `neurons.py:457–477,487`에서 현재 token을 받은 `nxt`를 읽는다. `permute(0,2,1)` 뒤의 인덱스는 `kD+d`다.
- `layers.py:244–280,295–302`에서 K / V는 hippocampus 입력을 유지한다. Query BN의 입력은 `[B,D,N]`이다. Q0 / Q1은 복사하고 Q2는 동일 전류를 4 step 적분한다.
- `model.py:1444–1477,1633–1635`의 RNG fork, `deepcopy(k_lif)`, attention 이후 soma 부분 자르기는 적절하다. 해당 LIF의 동적 상태는 forward 내부에서 초기화된다.
- `load_model.py:33,96,132,140–146`은 학습과 재적재 양쪽에 `neo_qform`을 전달한다. SHD linrec는 population branch에만 적용된다.
- `checks/check_qa31_build.out:3–13,43–53`의 저장 출력은 F 기준 공유 tensor, RNG, Q1 / Q2의 동일 초기 W1, Q2 buffer 추가를 뒷받침한다.

## 내가 확인하지 못한 것

다음은 실제 실행이나 제공되지 않은 원본이 필요하다.

- 등록 tag 생성 후의 전체 Git tree, 실제 dataset symlink, k0a 재통과 여부.
- 저장 F · L · Qs · D 원본과 등록 hash의 독립 재계산. 현재는 제공된 precheck 출력만 확인했다.
- MIT-BIH `train.py`, `test.py`, 실제 syops hook의 전체 동작. 감사 사본에 해당 구현이 없다.
- 실제 Q0 / Q1 / Q2 checkpoint의 strict 재적재와 재적재 전후 logits 일치.
- SHD smoke `diag.csv`의 0.151 원값과 정확한 열 이름. 제공된 RESULT에는 해당 열이 없다.
- 정식 gate 재현, 20 worker 동시 실행의 GPU·CPU·RAM 여유, 장애 후 재개 동작.

제공된 기록의 명령 점검 1,007 PASS, 빌드 99 PASS, judge 시험 77 / 82 / 47 PASS는 확인했다. 직접 재실행하지 않았다.

**최종 권고는 30 run을 유지하고 P1을 모두 수정한 뒤 등록하는 것이다.** P2 중 체크포인트 검증, 경로 점검, driver 실패 처리도 정식 실행 전에 반영하는 편이 좋다. 2단계는 이번 등록에서 학습하지 않는다.

감사는 BN 사본만 읽었다. 파일 생성·수정, ASSESMENT.md append, GPU·학습·checkpoint 실행, 다른 thread와 lock 접근은 하지 않았다.