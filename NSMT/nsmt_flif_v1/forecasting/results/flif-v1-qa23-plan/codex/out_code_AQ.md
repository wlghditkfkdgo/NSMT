수정 후 승인

SWA의 핵심 계산과 5개 arm의 설계는 타당하다. 다만 **원본 checkpoint의 출처 검증, 판정기의 fail-closed 검증, S1의 test 비열람 구조**에 결론의 타당성을 훼손할 수 있는 결함이 남아 있다. 현재 상태로 본 실험을 시작하는 것은 권하지 않는다. 실험 설계 자체를 다시 만들 필요는 없다.

읽기 전용으로 감사했다. 파일 생성·수정·append는 하지 않았다. 아래에서 새 파일은 `in/new/`, 기존 코드는 `in/code/` 기준으로 표기한다.

# 1. P1 — 결론·타당성을 바꾸는 문제

## P1-1. 원본 RESULT pin만으로는 실제 SWA에 사용되는 recipe와 checkpoint를 고정할 수 없다

**위치** `swa_posthoc.py:235–275,283–320,397–406,492–514`, `plan_swa_v2.md:98–102,191–194`

원본 RESULT 행은 SHA-256으로 고정하지만 `config.pt`와 weight는 실행을 시작하면서 계산한 hash를 끝날 때 다시 비교할 뿐이다. 실행 전에 이미 변경된 파일을 검출할 독립적인 기준이 없다.

특히 다음 경로는 A0 gate로도 검출하기 어렵다.

- ETTh1 원본의 `head_wd=10`을 `0`으로 변경한다.
- 기존 weight의 strict load는 성공한다.
- `head_wd`는 inference에 영향을 주지 않으므로 A0 validation과 test·energy 재현은 그대로 성공한다.
- 새 AdamW는 변경된 `head_wd`를 사용한다. SWA 구간의 학습 결과가 달라진다.
- RESULT에는 여전히 올바른 `src_line_sha`, `lr_frac=0.1`, `gate=PASS`가 기록된다.

`lr`, `weight_decay`, `wd_exclude_1d`, `head_dropout`에도 같은 문제가 있다.

ETT는 추가로 `args.data`와 `args.data_path`를 독립적으로 취급한다. `args.data=ETTh1`, `data_path=ETTm1.csv`인 경우에도 파일의 basename을 기준으로 ETTm1의 data pin과 대조한다. 잘못된 dataset 조합 자체를 거절하지 않는다. 이후 A0 gate에서 발견될 가능성은 있다.

**수정안**

- 30개 원본별로 RESULT, config, weight, 기준 로그의 SHA-256을 실행 전에 등록한 manifest에 고정한다.
- 원본의 model 조건과 학습 recipe를 명시적으로 대조한다. F와 SF의 차이는 허용 목록으로 관리한다.
- ETT에서는 `data_path == ds + '.csv'`, `patience=3`, `epoch=50`, `val_per_epoch=1`, `head_wd=10`, `head_dropout=0.1`, `wd_exclude_1d=1` 등을 확인한다.
- config와 weight의 실행 종료 시 hash 재검사는 유지한다.

## P1-2. A0 gate가 pin된 원본 RESULT와 원본 로그의 일관성을 충분히 확인하지 않는다

**위치** `swa_posthoc.py:203–207,375–392,454–463`, `summarize_qa22.py:413–429`

A0의 validation 재계산과 test·energy 전체 행 재계산은 구현돼 있다. 그러나 비교 대상인 로그가 실제로 pin된 원본과 일치하는지 확인하는 과정이 빠졌다.

| 검사 | 현재 동작 | 빠진 검사 |
|---|---|---|
| MIT validation | 30행, 마지막 epoch 29, F1 일치 | epoch 전체가 정확히 0–29인지 |
| ETT validation | b에 해당하는 행 하나, 전체 N행, MAE 일치 | epoch 연속성, b의 저장 L1, config의 `best_epoch`·`epochs_run` |
| test·energy | 현재 원본 CSV와 새 A0 CSV 비교 | 원본 CSV와 pin된 RESULT의 공통 field 일치 |
| CSV 구조 | 마지막 두 줄 사용 | 단일 결과 행, 중복 header, 정확한 열 수 |

예를 들어 ETT checkpoint와 `best_log_0.csv`, `final+result.csv`가 함께 다른 결과로 대체되면, 현재 gate는 대체된 파일끼리의 일치만 확인할 수 있다. pin된 RESULT의 `total_fft_uJ`와 새 A0의 `total_fft_uJ`가 달라도 이를 직접 거절하지 않는다.

특히 ETT의 주 판정 denominator인 A0 validation MAE는 원본 RESULT에 없는 값이므로 `best_log_0.csv`의 신뢰성이 중요하다.

**수정안**

기준 로그도 사전 pin하고, 전체 epoch 순서와 best epoch 관련 metadata를 검증한다. 원본 RESULT와 CSV가 공유하는 field는 자동 비교하되 test 성능값은 출력하지 않는다. `csv_last()`는 예상 schema와 단일 결과 행을 확인하는 함수로 교체한다.

## P1-3. 판정기가 다른 run의 JSON을 재사용해도 `pass`를 낼 수 있다

**위치** `summarize_qa23.py:121–202`, `test_summarize_qa23.py:51–69`

`art_check()`가 확인하는 항목은 b, N, B, K, n_models, steps, arm별 주 validation 값과 `total_fft_uJ`, 그리고 양수인 `test_row_fields_equal`이다.

다음은 확인하지 않는다.

- JSON의 `task`, `cond`, `seed`, `ds`, `pl`
- `source_dir`, `source_hash.raw_line`, config·weight hash
- `swa_frac`, `swa_lr_frac`, 실제 optimizer group
- `gate.val`의 두 값과 A0 validation의 일치
- task별 정확한 test·energy 비교 field 수
- 서로 다른 RESULT가 동일 run 폴더 또는 JSON을 재사용하는지
- `dir`이 해당 suite의 등록된 출력 경로에 속하는지

**메모리에서 실제 `judge()`로 재현했다.**

30개의 서로 다른 등록 key와 올바른 원본 행 pin을 가진 합성 RESULT를 만들고, MIT 6행이 JSON 하나를 공유하고 ETT 24행도 JSON 하나를 공유하게 했다. JSON에는 다음과 같은 잘못된 정보를 넣었다.

```text
seed = 99
cond = wrong
source_hash.raw_line = wrong
gate.val = ["0", "1"]
gate.test_row_fields_equal = 1
```

MIT의 validation F1을 `0.900000 → 0.910000`으로 설정했을 때 **F와 SF 모두 `pass`**가 나왔다.

기존 test의 정상 fixture도 `gate.val=['x','x']`와 `test_row_fields_equal=40`을 사용한다. 이 결함을 정상 입력으로 취급하는 시험이다.

**수정안**

qa22의 `run_dir_ok()`와 `load_new()`가 수행하는 경로 및 inode 고유성 검사(`summarize_qa22.py:228–238,363–386`)를 qa23에 맞게 도입한다. JSON과 RESULT의 모든 공통 식별자·hash·설정값을 대조하고, gate 증거도 검증한다. 현재 schema 기준으로 비교 열 수는 MIT 33개, ETT 20개다.

## P1-4. S1에서 test 성능이 공용 stdout과 pool log에 그대로 노출된다

**위치** `qa23_driver.sh:85,171`, `gpu_pool2.sh:33–35`, `run_mitbih4.sh:298–309,328`, `plan_swa_v2.md:16–18,160`

실제 출력 경로는 다음과 같다.

```text
run_mitbih4.sh
  → test accuracy, F1, precision, sensitivity, class별 성능을 포함한 RESULT
  → tee -a S1/raw.txt
  → gpu_pool2.sh stdout
  → flif-v1-qa23-partA.log
  → flif-v1-qa23-pool.log
  → driver stdout
```

v2 §6은 S1에 절차적 예외가 있음을 인정한다. 그러나 공용 pool log에 test 성능이 섞이므로 정상적인 진행 상황 확인만으로도 결과를 열람할 수 있다.

실제 사람이 열람했는지는 **확인 못 함**이다. 노출 경로의 존재는 코드로 확인했다.

**수정안**

기존 runner를 수정하지 않고 새 S1 wrapper에서 전체 stdout·raw·test CSV를 격리한다. 공용 로그에는 job 상태와 validation·허용된 energy field만 추출해 남긴다. 원본 행 pin 생성도 격리된 raw를 대상으로 자동화한다.

## P1-5. 비정상적인 metric이 정상적인 판정값으로 사용될 수 있다

**위치** `summarize_qa23.py:136–153,231–244`, `summarize_qa22.py:203–224`

qa22의 수치 판정 함수는 가져왔지만 입력값의 범위 검사까지 가져오지 않았다.

직접 확인한 결과는 다음과 같다.

| 입력 | 현재 결과 |
|---|---|
| MIT `vf1_SWA=1.100000` | 합성 전체 판정에서 `better`, `pass` |
| `vmae_A0=0.000000` | `check_row()` 통과 |
| `fft_A0=0.000000` | `check_row()` 통과 |
| `b=100, N=B=50, K=13` | `check_row()` 통과 |
| `steps=13, bn_batches=999` | `check_row()` 통과 |

0인 denominator는 본판정에서 `ZeroDivisionError`를 일으킬 수 있다. `--check-only` 단계에서는 정상으로 받아들일 수 있다. F1이 1을 초과하는 경우에는 잘못된 결론까지 나온다.

**수정안**

- F1의 유효 범위를 검사한다.
- MAE와 energy의 유효 범위를 검사하고 denominator는 rounding half-width보다 커야 한다.
- `0 ≤ b < N ≤ 50` 및 등록된 run별 b·N·K를 확인한다.
- 현재 recipe에서는 `steps == K × bn_batches`를 검사한다.
- 모든 잘못된 입력은 명시적인 `Fail`로 변환해 판정 없이 종료한다.

# 2. P2 — 재현성·정확성 문제

## P2-1. 실제 MIT-BIH SKIP 행을 원본 선택 함수가 무시한다

**위치** `swa_posthoc.py:84–109`, `run_mitbih4.sh:298,312,323`, `check_qa23_unit.py:192–195`

MIT에서는 SKIP을 세기 전에 `val=1`, `pe=0`을 요구한다. 실제 runner의 SKIP 세 형식에는 모두 `pe`가 없다. 그중 두 형식에는 `val`도 없다.

정상적인 pin RESULT 한 행에 아래 형식의 SKIP을 각각 추가해 `find_src()`를 메모리에서 실행했다.

- `SKIP(rc=1, no result) ... val=1 ...`
- `SKIP(result parse failed) ...`
- `SKIP(validation parse failed) ...`

**세 경우 모두 정상 반환했다.**

S1은 driver의 전체 SKIP 수 검사로 일부 보호된다. qa22 G1·qa22v 원본에는 같은 보호가 없다. 단위 시험은 ETT SKIP만 검사한다.

또한 `find_src()`는 최초 key 추출에 `dict(...)`를 사용하므로 filter 이전에 중복된 식별 field를 놓칠 수 있다.

**수정안** 동일 cond·seed의 SKIP은 명시적으로 다른 설정임이 확인되는 경우에만 제외한다. 식별 field가 누락된 SKIP은 보수적으로 거절하고, 실제 runner의 세 형식을 regression test에 추가한다.

## P2-2. link 정지와 data hash 기록이 계획보다 좁게 구현됐다

**위치** `swa_posthoc.py:112–117,232–275,370–371,375,457`, `summarize_qa23.py:109–118,156–163`, `qa23_driver.sh:147–148`

`no_link()`는 원본 run 폴더·config·weight에는 적용된다. 다음 경로에는 적용되지 않는다.

- 원본 `raw.txt`
- 원본 `log/best_log_0.csv`, `log/final+result.csv`
- 실제 data CSV
- S3 pin JSON
- 신규 run의 `log/`와 `swa_result.json` 자체

data는 `realpath()`를 따라간 뒤 hash를 비교하므로 내용이 맞는 symlink를 허용한다.

또한 `source_hash`에는 config, weight, raw line만 들어 있다. 실제 읽은 data 파일의 SHA-256은 run JSON에 남지 않는다. driver가 별도로 출력하는 현재 worktree의 data hash는 원본 config가 가리키는 경로와 다를 수 있다.

**수정안** 실제로 열거나 생성하는 경로의 모든 구성 요소를 검사하고, 정규화된 절대 경로·실경로·hash를 run별 manifest에 기록한다. 출력 폴더와 원본 폴더의 중첩도 거절한다.

## P2-3. BN 재계산은 정상 경로에서 맞지만 mode 복원과 수치 검사가 불완전하다

**위치** `swa_posthoc.py:145–190,437–446,479–499`, `model.py:894`, `neurons.py:58–68`

정상 경로에서는 momentum을 복원하고 `model.eval()`로 돌린다. 그러나 진입 시의 module별 training mode와 별도 속성인 `train_mode`를 저장하지 않는다.

CPU에서 실제 함수로 다음을 확인했다.

- `NaN` 입력을 받은 BN이 `num_batches_tracked=1`을 기록하고 정상 반환한다. `running_mean`은 비유한 값이다.
- 기존 `train_mode='testing'`은 함수 종료 후 `'training'`으로 남는다.
- forward 예외가 발생하면 momentum이 `None`, model이 training mode로 남는다.

현재 `val_metrics()`와 원본 test 함수가 mode를 다시 명시하므로 정상 실험에서 이 때문에 arm 간 성능이 섞였다는 증거는 없다.

다만 SNN의 `ArcTanSpike.forward()`는 `(x >= 0.)`을 사용한다. `NaN`이 0 spike로 바뀌어 내부 수치 이상이 최종 metric에서 드러나지 않을 가능성이 있다.

`same_buffers()`도 `state_dict()`의 두 endpoint만 비교한다. `model.py:894`의 `persistent=False` buffer인 `shift_sched`는 검사 대상에서 빠진다. `torch.equal()`은 `+0.0`과 `-0.0`을 같다고 판단하므로 엄밀한 bit-level 검사도 아니다.

**수정안**

- `try/finally`로 momentum과 mode를 복원한다.
- parameter, BN `running_mean`·`running_var`, 학습 loss의 유한성을 확인한다.
- 등록 model에서 각 BN의 실제 갱신 수가 loader batch 수와 같은지 검사한다.
- `named_buffers()`를 이용해 BN pass 전후 비BN buffer도 비교한다.
- JSON 저장에 `allow_nan=False`를 적용한다.

## P2-4. group별 실제 AdamW step과 누적 decay 보고가 일부 parameter에서 틀린다

**위치** `swa_posthoc.py:425,434–436`, `forecast_wrap.py:24,296–306`, `model.py:121–134,991–992`, `utils.py:328–339`

현재 모든 group에 `K × len(train_dl)`을 기록하고 동일한 step 수로 decay factor를 계산한다.

ETT F에는 `inner.weak_decoder.recon2.weight`가 존재한다. 해당 parameter는 decay group에 포함되지만 plain forecasting loss에서는 decoder를 호출하지 않는다. 따라서 gradient가 없다.

[PyTorch 1.12 AdamW 구현](https://raw.githubusercontent.com/pytorch/pytorch/v1.12.0/torch/optim/adamw.py)은 `grad is None`인 parameter를 건너뛴다. 실제 1.12 환경에서 266회 optimizer step을 수행하는 CPU 예제로도 사용되지 않는 parameter의 update가 0회이고 weight가 그대로임을 확인했다.

`smoke/ett_f/swa_result.json:104–112`의 `steps=266`, `decay_factor=0.9992023171`은 이 group에서 활성화된 parameter의 명목상 값이다. decoder에는 적용되지 않는다.

**수정안** 전체 optimizer 호출 수와 parameter별 실제 `optimizer.state[p]['step']`을 구분한다. group마다 step 수 분포와 미갱신 parameter 수를 보고하거나 현재 값을 명목상 decay factor라고 명시한다.

## P2-5. 판정 결과 파일에서 withheld 정보가 사라진다

**위치** `summarize_qa23.py:259–291`

`summary.md`에는 withheld를 표시한다. `decision.json`에는 `screen`, `mit_label`, `ett_label`만 저장한다.

직접 확인한 MIT 경계값은 다음과 같다.

```text
A0  = 0.900000
SWA = 0.905000
3 seeds 동일
```

qa22 함수의 반환값은 `label='better'`, `label_withheld=True`다. 최종 screen은 `withheld`가 맞다. 그런데 JSON의 `mit_label`에는 `better`만 남는다.

후속 분석이 JSON만 읽으면 보류된 label을 확정된 결과로 오인할 수 있다.

또한 `move_last=NaN`, `rho_hippo_SWA=inf`, `w_sha=x`도 `check_row()`를 통과함을 확인했다.

**수정안** label·bar·energy 각각의 상태와 withheld flag를 저장하고, 모든 수치 metadata 및 hash 형식을 검증한다. SF의 `rho_neo=None`은 명시적으로 허용한다.

## P2-6. PART B의 TAG3 검사가 실제 코드 불변을 보장하지 않는다

**위치** `qa23_driver.sh:117–145,169–172,189`

현재 구현에서 확인되는 문제는 다음과 같다.

1. `BASE → TAG` 검사는 변경 파일이 허용 목록에 포함되는지만 본다. 정확히 다섯 파일이 모두 추가됐는지 확인하지 않는다.
2. `TAG → TAG3`에서 기존 `.py`·`.sh`의 변경·삭제는 거절하지만 새 code file 추가는 허용한다.
3. 추가된 code가 import되지 않는다는 보장은 없다. 예를 들어 새 `classification/config/__init__.py`가 기존 `config.py`의 import 해석을 바꿀 수 있다.
4. pin 파일은 `git diff --name-only`에 이름이 존재하는지만 확인한다. 실제 `A` 상태의 regular file인지 확인하지 않는다.
5. `git rev-parse "$WANT^{commit}"`은 `refs/tags/`로 한정되지 않는다. detached HEAD 여부와 TAG3의 ancestry도 확인하지 않는다.

pool 전후 HEAD와 선택한 ref의 일치 검사는 존재한다. 실제 Git tag와 commit 관계는 제공 자료만으로 **확인 못 함**이다.

**수정안** `git diff --name-status --no-renames`로 정확한 변경 목록을 검사한다. TAG3에서는 등록된 pin JSON과 허용된 문서 변경만 허용한다. pin 파일의 Git mode, 실경로, `refs/tags/` ref, detached HEAD, ancestry를 검증한다.

## P2-7. lock 획득 실패와 일부 job 실패에서 STOP 처리가 불완전하다

**위치** `qa23_driver.sh:44–74,158–188`

정상적인 `flock` 사용 경로는 맞다. 문제는 `flock 9; echo ...`와 `flock 9; grep ...` 구조다. `set -u`만 설정되어 있으므로 lock 획득에 실패해도 뒤의 append가 실행될 수 있다.

또한 다음 실패는 `SWA STOP` 행을 남기지 않을 수 있다.

- 잘못되거나 부족한 job 인자
- `mkdir` 실패
- lock 파일 열기 실패
- 최종 RESULT append 실패

pool의 START·DONE 검사와 결과 개수 검사가 상당 부분을 별도로 검출한다. 따라서 모든 실패가 최종 판정을 통과한다는 뜻은 아니다.

S1도 기존 runner가 공통 raw에 직접 `tee -a`하며 별도의 lock을 사용하지 않는다.

**수정안** lock 성공을 append의 필수 조건으로 만들고, 공통 실패 처리 함수에서 raw와 stderr 모두에 STOP을 남긴다. S1은 seed별 출력을 따로 받은 뒤 검증 후 합치는 방식이 안전하다.

## P2-8. 등록한 보고 항목과 실제 판정기 출력이 다르다

**위치** `plan_swa_v2.md:119–142`, `swa_posthoc.py:434–446,479–499`, `summarize_qa23.py:273–291`

다음 정보는 일부 run JSON에만 존재하거나 아예 계산되지 않는다.

- 분해 세 항에 대한 참고 label
- group별 decay와 실제 step 분포
- 발화율 변화
- 보간점 결과
- SWA 학습, BN 재계산, 보간 진단의 개별 비용
- GPU peak memory

`time_s`는 run 전체 경과 시간이다. 추가 학습과 BN pass, test·energy 계산, 보간 비용을 분리할 수 없다.

**수정안** 등록 보고 항목을 summary에서 집계한다. 각 단계의 시간과 peak GPU memory를 별도로 기록한다. 주 판정과 진단 보고의 구분은 유지한다.

## P2-9. smoke 범위와 unit test의 합격 조건이 계획과 다르다

**위치** `plan_swa_v2.md:154–160`, `smoke/run2.sh:5–7`, `smoke/run3.sh:5`, `check_qa23_unit.py:201–215`, `test_summarize_qa23.py:101–151`

- v2에 등록된 F ETT smoke는 ETTm1 H96이다. 실제 출력은 ETTh1 H96이다.
- 실제 보간 3점은 ETTh1 F 한 건에서만 확인된다.
- CPU 단위 시험으로 기술했지만 GPU가 없으면 GPU case를 `FAIL`로 처리한다.
- `--snap`은 capture를 메모리에 보관하며 종료 후에는 최대 차이만 남긴다. 원본 capture의 사후 독립 검증은 불가능하다.
- 판정기 test에는 MIT 정확히 +0.1 %p, ETT 정확히 −1%의 독립적인 경계 assertion과 불완전한 gate·JSON 식별자에 대한 검사가 부족하다.

**수정안** smoke의 실제 범위와 변경 사유를 등록한다. ETTm1 H96의 K=1 경로 및 아직 smoke하지 않은 MIT SF 경로를 추가 확인한다. GPU 필수 시험과 CPU 시험의 합격 조건을 분리한다.

# 3. P3 — 서술·문헌 문제

## P3-1. 문헌 노트에는 AN의 정정이 반영되지 않았다

**위치** `lit/swa_literature.md:116–121,137,187,227,229`, `plan_swa_v2.md:23,200–205`

v2 본문은 고쳤지만 문헌 노트에는 다음 서술이 남아 있다.

- Spiking Transformer에 weight EMA를 적용한 사례를 찾지 못했다는 서술
- SNN의 전체 출력이 weight에 대해 piecewise constant라는 일반화
- MIT-BIH에 validation split이 없다는 설명
- SNN SWA 선행 결과가 존재하지 않는다는 단정

**수정안** 문헌 노트도 v2의 검색 범위 한정, 연속 경로의 존재, VAL=1 fold 0 정의와 일치시킨다.

## P3-2. MIT 원본 cosine schedule의 실제 peak와 base lr를 구분해야 한다

**위치** `plan_swa_v2.md:43`, `utils.py:231–236`, `train.py:267–284`, 설치된 `timm/scheduler/scheduler_factory.py:75,88–89`, `timm/scheduler/cosine_lr.py:81–107`

설치된 timm 1.0.19의 기본 `warmup_prefix=False`로 해당 schedule을 계산했다.

| 항목 | 값 |
|---|---:|
| base lr | 0.01 |
| epoch 0 | 0.000010 |
| epoch 5 | 0.008335 |
| epoch 6의 실제 peak | 0.009045085 |
| epoch 29의 실제 학습 lr | 0.000027391 |
| 마지막 scheduler step 이후 | 0 |

따라서 6 epoch warmup으로 0.01에 도달한 뒤 감소한다는 설명은 정확하지 않다. SWA의 `0.001` 선택에는 영향이 없다.

ETT에 대해서도 A0는 batch-mean validation L1으로 선택된 checkpoint라고 명시하는 것이 정확하다. element-wise validation MAE의 최저점이라는 보장은 없다.

# 4. SWA 구현 및 정상 동작 확인

## 4.1 Algorithm 1과 optimizer

[Izmailov et al., UAI 2018 원문 §3.2 및 Algorithm 1](https://auai.org/uai2018/proceedings/papers/313.pdf)과 구현을 대조했다.

| 검사 | 판정 | 근거 |
|---|---|---|
| `w_SWA ← ŵ` | 적합 | `swa_posthoc.py:125–128,408` |
| 초기 weight의 독립 복사 | 적합 | `detach().to(float64).clone()` |
| 매 epoch 한 번 capture | 적합 | `415–432` |
| 누적 평균식 | 적합 | `130–137` |
| `n_models=K+1` | 적합 | 초기 `n=1`, capture마다 1 증가 |
| float64 누적, 원 dtype 복원 | 적합 | `127,136,140–142` |
| BN affine parameter 포함 | 적합 | `named_parameters()` 사용 |
| BN running statistics 평균 제외 | 적합 | parameter만 평균 |
| 새 AdamW | 적합 | `397–400` |
| group별 base lr × 0.1 | 적합 | `402–407,426–427` |
| scheduler·warmup·early stopping 배제 | 적합 | `396–432` |
| 원본 optimizer grouping | 등록 조건에서 적합 | `train.py:261–265`, `train_forecast.py:340–344` |

구현의 누적 평균은 정확히 다음과 같다.

\[
\bar w_0=\hat w,\qquad
\bar w_k=\frac{k\bar w_{k-1}+w_k}{k+1}
\]

따라서

\[
\bar w_K=\frac{\hat w+\sum_{k=1}^{K}w_k}{K+1}.
\]

MIT-BIH는 K=8, 평균 model 수 9개가 맞다.

[저자 공개 train.py](https://github.com/timgaripov/swa/blob/master/train.py#L131-L146)는 첫 수집 model부터 평균한다. v2는 이 차이를 인식하고 논문의 Algorithm 1 초기화를 선택했다. 일정 lr에서 epoch별 capture를 하는 것도 논문 본문과 부합한다.

`make_adamw`의 `tau_lr`, `dh_lr`, `head_wd`, `kd_wd`, `wd_exclude_1d` 전달은 등록 조건에서 원본과 일치한다. ETT 원본의 `kd_w` 판별 위치에는 차이가 있지만 해당 조건은 `kd_w=0`이다.

## 4.2 seed와 BN 재계산

**위치** `swa_posthoc.py:166–190,278,413–424`

| 항목 | 판정 |
|---|---|
| MIT 매 epoch 재시드 | 적합 |
| ETT 학습 loop 전 한 번 재시드 | 적합 |
| BN pass마다 `set_random_seed(seed)` | 적합 |
| `torch.no_grad()` | 적합 |
| `_BatchNorm`과 `track_running_stats` filter | 적합 |
| `reset_running_stats()`, momentum None | 적합 |
| training mode에서 train split 한 pass | 적합 |
| 첫 batch 전 및 각 batch 후 `reset_net` | 적합 |
| 호출 0회 BN 정지 | 적합 |
| momentum 정상 복원 | 적합 |
| 진입 mode·예외 복원 | 부분 해결 |
| 통계 유한성·비BN buffer 불변 | 부분 해결 |

MIT는 `dataloader.py:371–389`의 fold 0 train subset을 사용한다. ETT는 `data_provider/data_factory.py:27–29,68–86`에서 train과 validation을 shuffle하고 `drop_last=False`를 사용한다.

ETT의 head dropout은 `forecast_wrap.py:296–305`에서 feature 계산 뒤에 적용된다. 현재 등록된 구조에서 dropout이 앞선 BN의 입력을 직접 변경하지 않는다.

또한 `model.py:1018–1024`, `neurons.py:446–453`을 확인했다. 등록된 spikeDE LIF는 forward마다 membrane과 history를 초기화한다. 실제 모델이 SpikingJelly의 stateful LIF와 동일하게 상태를 남긴다는 전제는 필요하지 않다.

[저자 공개 BN 구현](https://github.com/timgaripov/swa/blob/master/utils.py#L100-L127)의 표본 수 가중 방식과 이번 batch 균등 가중 방식의 차이도 v2에 적절히 기술돼 있다.

## 4.3 5개 arm의 독립성

**위치** `swa_posthoc.py:199–200,322–327,437–478`

| arm | 실제 weight 구성 | 실제 BN 구성 | 판정 |
|---|---|---|---|
| A0 | 독립 복제한 `sd_hat` | 저장 원본 | 적합 |
| A0BN | `load(sd_hat)` | R | 적합 |
| LAST | `load(sd_K)` | 추가 학습 종료 당시 | 적합 |
| LASTBN | `load(sd_K)` | R | 적합 |
| SWA | `load(sd_K)` 후 `avg.write()` | R | 적합 |

`sd_hat`과 `sd_K`는 CPU clone이다. `avg.write()`에 의한 model parameter 변경이 두 snapshot에 전파되지 않는다. SWA의 BN 재계산 뒤 A0BN을 평가할 때도 `sd_hat`을 다시 strict load한다.

설치된 `syops/engine.py:37–62,97–103,268–279`에서도 eval, batch별 reset, hook 제거 경로를 확인했다.

**등록된 정상 경로에서 weight 또는 BN 통계의 arm 간 누출은 발견하지 못했다.** 전체 `FiringRateRecorder`의 내부 동작은 `energy.py`가 제공되지 않아 확인 못 함이다.

## 4.4 A0 validation과 test 비열람

- **MIT-BIH** — `swa_posthoc.py:330–334`에서 `train_mode='training'`을 지정하고 원본 `val_one_epoch()`를 호출한다. `train.py:163–222`의 torcheval macro-F1 경로와 같다.
- **ETT** — `swa_posthoc.py:335–336`, `train_forecast.py:195–210`에서 모든 원소의 absolute error 합을 원소 수로 나눈다. batch-mean L1과 구분된다.
- **A0 test·energy** — `swa_posthoc.py:454–465`에서 header와 결과 행을 비교한다. 정상적인 단일 CSV를 전제로 전체 문자열 비교가 수행된다.
- **S2·S3 비열람** — `swa_posthoc.py:338–368,504–515`의 `sealed()`와 RESULT 생성 과정에서 test accuracy·F1·MSE·MAE가 공개 결과로 전달되는 정상 경로는 발견하지 못했다.

MIT stdout의 `[PERCLASS_F1]`, `[CONFUSION]`은 `train.py:208–213`의 validation 출력이다. ETT의 `test 2785`는 dataset 크기다. 둘 다 test 성능 누출에 해당하지 않는다.

다만 `redirect_stdout()`은 Python stdout만 대상으로 한다. stderr와 별도 file descriptor까지 격리되는 구조는 아니다. 실제 S1 노출은 P1-4에 해당한다.

# 5. 판정기 및 driver 확인

## 5.1 판정기 수치 규칙

**위치** `summarize_qa23.py:48,205–252`, `summarize_qa22.py:446–527`

| 항목 | 판정 |
|---|---|
| qa22 `mit_verdict()` 직접 사용 | 적합 |
| qa22 `ett_verdict()` 직접 사용 | 적합 |
| qa22 `energy()` 직접 사용 | 적합 |
| qa22 `bar_status()` 직접 사용 | 적합 |
| `Decimal → Fraction` 정확한 유리수 계산 | 적합 |
| ±5e-7 rounding box | 적합 |
| model별 자기 A0 기준 | 적합 |
| MIT 3쌍, ETT 12쌍 | 적합 |
| energy의 pairwise ratio 평균 | 적합 |
| 5단계 screen 순서 | 적합 |
| 세 분해 항의 동일 denominator | 적합 |
| interaction의 F − SF 방향 | 적합 |
| `--sha3` 분기 | 적합 |
| 입력·artifact fail-closed | 불충분 |

`screen2()`는 qa22의 기존 3개 설정을 MIT·ETT 두 설정으로 변경했다. label 보류 → worse → 확정 bar 충족 → 결합 조건 보류 → stop 순서가 정확하다.

메모리에서 label, label withheld, bar, energy 상태의 조합 **2,916개**를 별도 규칙과 대조해 모두 일치함을 확인했다. 확실한 energy 초과가 불확정 bar를 미달 처리하는 규칙도 유지된다.

ETT 분해식 역시 정확하다.

\[
\frac{SWA-LASTBN}{A0}
+\frac{LASTBN-A0BN}{A0}
+\frac{A0BN-A0}{A0}
=\frac{SWA-A0}{A0}.
\]

각 항에 서로 다른 denominator를 사용하는 오류는 없다.

`--sha3`는 `judge():231–232`, `--check-only:349–352` 양쪽에서 MIT에만 적용한다. ETT는 `--sha`를 유지한다. driver의 최종 호출(`qa23_driver.sh:190`)도 맞다.

S2의 24개 pin은 모두 고유하고 예상 key 집합과 일치한다. F 12개의 pin은 qa22의 `QA21_ROWS`와 **key별로 전부 일치**한다. 실제 원본 raw 24행과의 대조는 확인 못 함이다.

## 5.2 driver

| 검사 | 결과 | 근거 |
|---|---|---|
| PART A queue | 27개, 중복 없음 | `qa23_driver.sh:81–90` |
| S1 | SF MIT 3개 | `85` |
| S2 | 2 model × 4 cell × 3 seed | `86–88` |
| PART B queue | 6개, 중복 없음 | `89` |
| MIT F seed 42 | qa22 G1 | `54` |
| MIT F seed 7·2026 | qa22v | `54` |
| MIT SF | S1 | `54` |
| pin 취득 | 판정기의 `--pin`만 사용 | `63–64` |
| 보간 대상 | 등록한 seed 42의 네 run | `59–60` |
| raw append | 정상 lock 경로 있음, 실패 처리 미흡 | `62,73` |
| START·DONE 검사 | 구현됨 | `158–175` |
| HEAD 검사 | pool 전후 존재 | `131–132,169–172` |
| TAG3 불변 검사 | 부분 해결 | `140–145` |
| 실패 STOP | 부분 해결 | `44–74` |

`bash -n`은 성공했다. 파일 출력을 제거한 queue 생성 loop를 메모리에서 실행해 27개와 6개의 등록 key를 판정기의 예상 집합과 대조했다.

`--precheck s2`는 pin된 문자열의 등장 횟수를 검사한다. 같은 key의 다른 RESULT나 SKIP이 추가로 있는 경우는 해당 job의 `find_src()`까지 가야 발견된다. `--precheck s3`는 pin JSON의 형식만 검사한다. 원본 전체의 유효성을 pool 시작 전에 확인하려면 두 precheck를 강화해야 한다.

# 6. smoke 출력 감사

## 6.1 gate·capture·BN·시간

각 `swa_result.json`, `stdout.txt`, `best_log_0.csv`를 교차 검증했다.

| 항목 | ETT F | ETT SF | MIT F |
|---|---:|---:|---:|
| 실제 dataset | ETTh1 H96 | ETTh1 H96 | MIT-BIH VAL=1 |
| seed | 42 | 42 | 42 |
| b / N | 12 / 16 | 4 / 8 | 29 / 30 |
| 등록 K → 실제 K | 4 → 2 | 2 → 2 | 8 → 2 |
| n_models | 3 | 3 | 3 |
| A0 validation | 0.547272 | 0.551788 | 0.912215 |
| validation gate | PASS | PASS | PASS |
| test·energy 일치 field 수 | 20 | 20 | 33 |
| optimizer steps | 266 | 266 | 240 |
| BN modules | 10 | 7 | 10 |
| BN batches | 133 | 133 | 120 |
| `snap_check` 최대 절대차 | 2.22e-16 | 2.22e-16 | 4.44e-16 |
| 전체 시간 | 1,167.78초 | 270.44초 | 1,148.41초 |
| 보간점 수 | 3 | 0 | 0 |

**근거** `smoke/ett_f/swa_result.json:90–184`, `smoke/ett_sf/swa_result.json:90–158`, `smoke/mit_f/swa_result.json:90–146`.

BN batch 수는 실제 loader와 일치한다.

- ETTh1 H96은 `ceil(8449/64)=133`
- MIT-BIH는 `ceil(61289/512)=120`

세 run 모두 LASTBN·SWA·A0BN의 `min_seen=max_seen=batches`다. 마지막 iterate의 주 validation 값도 각 `best_log_0.csv` 마지막 행과 일치한다.

ETT의 재계산 batch-mean L1과 원본 저장 L1은 각각 다음과 같다.

| model | 재계산 L1 | 저장 L1 |
|---|---:|---:|
| F | 0.547583 | 0.547088 |
| SF | 0.551175 | 0.551228 |

element-wise MAE gate는 모두 일치했다. v2에서 validation 지표를 변경한 이유가 실제 출력으로 뒷받침된다.

## 6.2 보간 진단

`smoke/ett_f/swa_result.json:158–183`에서 확인한 값이다.

| t | validation MAE |
|---:|---:|
| 0.0 | 0.548538 |
| 0.5 | 0.548105 |
| 1.0 | 0.548410 |

`t=0`은 A0BN과, `t=1`은 SWA와 JSON의 원정밀도까지 일치한다. endpoint 구현은 적합하다.

SF와 MIT smoke에는 보간 실행이 없다. production driver의 `--interp 5`는 6점을 생성하는 올바른 설정이다.

## 6.3 smoke 분해 검산

출력된 6자리 문자열을 기준으로 세 항을 독립적으로 계산했다.

| run | averaging | restart + extra training | BN recomputation | 합계 |
|---|---:|---:|---:|---:|
| ETT F (%) | −0.176512 | +0.153123 | +0.231329 | +0.207940 |
| ETT SF (%) | +0.007793 | −0.147520 | −0.065786 | −0.205514 |
| MIT F (%p) | +1.1748 | −1.2980 | +0.3108 | +0.1876 |

세 run 모두 정확한 유리수 계산에서 분해 합계가 주 효과와 일치했다. 특히 MIT smoke에서 averaging 항과 추가 학습 항의 방향이 반대다. AN에서 요구한 5개 arm의 필요성을 보여주는 사례다. 이 결과만으로 본 실험의 성능을 판정할 수는 없다.

## 6.4 수정된 두 버그

- `rel_dist()`의 GPU·CPU 혼용 문제는 `swa_posthoc.py:193–196`에서 양쪽 tensor를 CPU float64로 이동하도록 수정됐다.
- MIT의 `syn_energy_uJ` 문제는 `362–367`에서 기존 CSV의 `energy`를 읽고 단위를 제거하도록 수정됐다.

수정 후 제공된 smoke 출력과 일치한다. GPU에서 직접 재실행한 결과는 확인 못 함이다.

# 7. AN 대응 판정표

v2 §10의 자기평가와 별도로 AN 원문 21개 항목을 판정했다. 계획 문구가 해결됐더라도 구현이나 제공된 문헌 노트에 실질적인 누락이 남으면 부분 해결로 분류했다.

| AN | 판정 | v2 본문 및 구현 대조 |
|---|---|---|
| P1-1 평균·BN 혼입 | **해결** | v2:68–85, `swa_posthoc.py:451–478`, `summarize_qa23.py:222–243`. 5개 arm과 동일 denominator 구현 |
| P1-2 ETT budget | **해결** | v2:40–66. N을 비용 대리값으로 정의하고 run별 K와 짧은 K 해석을 제한 |
| P1-3 validation 선택 편향 | **해결** | v2:7,204–205. SWA 구간의 snapshot 재선택 없음 |
| P1-4 ETT SF 실행 경로 | **해결** | v2:95–97, `swa_posthoc.py:299–321`. config 기반 재구성과 SF smoke 성공. 실제 12개 원본 전체는 확인 못 함 |
| P1-5 전용 결과 schema | **해결** | `swa_posthoc.py:370–371,439–478,504–515`. A0·LAST·SWA의 validation과 energy 분리 |
| P1-6 판정기 적용 | **부분 해결** | 수치 규칙·model별 기준·SF 처리는 적합. 입력 및 artifact 검증 누락 |
| P1-7 energy·interaction | **부분 해결** | v2:119–150, `summarize_qa23.py:237–251`. 수식과 진출 규칙 적합. 비용 분리 보고 미구현 |
| P2-1 Algorithm 1·capture | **해결** | v2:25–34. 논문과 변형의 차이 명시, 평균식과 capture 적합 |
| P2-2 lr 근거 | **해결** | v2:33,43. 단일 사전 선택과 group base lr 정의 적합. 원본 peak 설명은 P3 정정 필요 |
| P2-3 AdamW·decay | **부분 해결** | 재시작과 grouping 적합. 미갱신 parameter의 실제 step·decay 보고 문제 |
| P2-4 BN 절차 | **부분 해결** | 정상 재계산 경로 구현. mode 복원·유한성·비BN 상태 검사 미흡 |
| P2-5 A0 gate | **부분 해결** | 동일 함수와 MAE 재계산 적합. 원본 로그와 pin의 교차 검증 부족 |
| P2-6 seed 정책 | **해결** | `swa_posthoc.py:176,413–424`. 과제별 정책 및 BN 재시드 일치 |
| P2-7 config 일치 | **부분 해결** | seed·경로·일부 recipe 검사와 버전 호환 구현. 주요 학습 인자 검증 부족 |
| P2-8 hash·link | **부분 해결** | RESULT pin 및 config·weight 종료 재검사 구현. 사전 artifact pin, data 기록, link 검사 범위 부족 |
| P2-9 기본 경로·test 비열람 | **부분 해결** | 신규 SWA 경로 분리. S1 test 공개 문제 미해결. 실제 Git diff는 확인 못 함 |
| P2-10 평균·BN 시험 | **부분 해결** | K=1/2/8, 독립 복사, offline 비교, stateful toy 시험 구현. 실제 model reset 대조 및 capture 사후 보관 부족 |
| P2-11 보간·예상 해석 | **해결** | v2:103,162–171. endpoint 정의, 과도한 basin 해석 제한, 예상 정량화 |
| P3-1 선행연구 부재 | **부분 해결** | v2:200 정정. 문헌 노트:117,229 미반영 |
| P3-2 hard spike | **부분 해결** | v2:200 정정. 문헌 노트:187의 전체 출력 일반화 잔존 |
| P3-3 환자 분리·인용 | **부분 해결** | v2:23의 환자 분리 설명과 파일명 정정 적합. 문헌 노트:137,227의 validation 설명 잔존 |

**합계는 해결 10건, 부분 해결 11건, 미해결 0건이다.** 개별 AN 항목 전체가 미착수인 경우는 없으나, 부분 해결 항목 안에 P1 수준의 결함이 남아 있다.

# 8. 확인 범위와 한계

파일 입출력을 메모리로 대체해 수행한 검증 결과다.

| 점검 | 결과 |
|---|---|
| 새 Python 파일 4개의 syntax | PASS |
| driver `bash -n` | PASS |
| CPU unit check | 23 PASS |
| GPU unit check | CUDA 장치 없음으로 확인 못 함. 기존 script는 1 FAIL 집계 |
| 판정기 기존 test | 메모리 filesystem 대체 환경에서 41 PASS |
| screen 조합 독립 대조 | 2,916 PASS |
| S2 pin key·고유성 | 24개 일치 |
| qa22 F pin 대조 | 12개 일치 |
| smoke RESULT·JSON·마지막 로그 교차 검증 | 3개 일치 |

다음 사항은 확인 못 함이다.

- 실제 qa21·qa22 원본 raw, config, checkpoint, data의 SHA-256
- 원본 CSV와 sealed 결과 CSV의 실물 대조
- S1 3개 및 S3 6개 pin JSON의 실제 내용
- 실제 Git tag, HEAD, 변경 파일 목록 및 GPU pool 실행
- `energy.py` 내부 구현과 GPU peak memory
- ETTm1, H720, MIT SF의 end-to-end 재현

# 9. 실행 전에 반드시 고칠 것

1. **원본 manifest를 사전 고정한다.** config·weight·기준 로그·실제 data와 recipe까지 검증한다.
2. **판정기를 fail-closed로 강화한다.** run 고유성, JSON 식별자·hash·gate, metric 범위와 denominator를 확인한다.
3. **S1 test 출력을 격리한다.** 공용 stdout과 pool log에서 test 성능을 제거한다.
4. **실제 MIT SKIP 형식, link, TAG3 추가 파일, lock 실패 처리를 고친다.**
5. **BN 유한성과 상태 복원 검사를 추가하고, withheld 및 실제 step·decay 보고를 바로잡는다.**
6. 수정 후 위의 우회 사례를 regression test로 추가하고 ETTm1과 MIT SF smoke를 확인한다.

이 조건을 충족하면 기존 33개 run 구성과 validation screen을 유지해도 된다. 주 결론은 등록된 pretrained AdamW recipe에 추가 학습·BN 재계산·weight averaging을 적용한 전체 효과로 한정한다.