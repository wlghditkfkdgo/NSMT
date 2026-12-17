고친 뒤 승인

80 run과 재현 gate 2개의 실험 구성은 유지해도 된다. 원래 NSMT가 마지막 weight로 test한다는 핵심 판단도 맞다. 다만 **최종 판정기의 실행 실패, scheduler에 관한 잘못된 단정, 반올림 경계의 오판**은 본 실행 전에 고쳐야 한다.

## P1 — 본 실행 전에 수정

### P1-1. patience 2에서 학습률이 절대 줄지 않는다는 설명은 틀렸다

**위치** — `entry_prereg.md` 2절 44–51행, 8절 146·149행.

원본과 이번 코드 모두 ReduceLROnPlateau의 설정은 `mode='min', patience=2, factor=0.1, cooldown=1`이다.

- 원본 `orig_nsmt/utils_get_scheduler_excerpt.py:9,29`
- 이번 코드 `flif_utils_get_scheduler_excerpt.py:11,32`

그러나 [PyTorch 1.12.0 구현](https://github.com/pytorch/pytorch/blob/v1.12.0/torch/optim/lr_scheduler.py#L791-L872)에서 scheduler는 기본적으로 상대 개선폭 `threshold=1e-4`를 요구하고, `num_bad_epochs > patience`에서 학습률을 줄인다. EarlyStopping의 개선 기준과 다르다.

실제 지정 환경의 PyTorch 1.12.0 소스로 다음 반례를 확인했다.

| validation L1 | EarlyStopping wait | scheduler bad epoch | step 직후 LR |
|---:|---:|---:|---:|
| 1.00000 | 0 | 0 | 0.0005 |
| 0.99999 | 0 | 1 | 0.0005 |
| 0.99998 | 0 | 2 | 0.0005 |
| 0.99997 | 0 | 0 | 0.00005 |

매번 L1이 작아져도 scheduler 기준 개선폭에 못 미치면 LR이 감소한다. 원본은 scheduler 입력과 EarlyStopping 입력 자체도 다를 수 있다.

**수정 권고문**

> 두 개선 판정이 일치하면 patience 2의 early stopping이 scheduler의 첫 감률보다 먼저 작동한다. 다만 scheduler의 상대 개선 임계값과 원본의 보조 손실 때문에 감률은 가능하다. 이번 실행에서는 실제 감률 횟수와 감률 후 학습한 epoch 수를 보고한다.

8절의 감률 관련 문장도 예상으로 낮춘다. 과거 72 run에서 감률이 없었다는 관측은 일반적인 불가능성의 증명이 되지 않는다.

### P1-2. 실제 driver로 실행하면 80 run 뒤 최종 판정기가 중단된다

**위치** — `qa20_driver.sh:77–78,98–104`, `summarize_qa20.py:359–368,437–440,493–508`, `test_summarize_qa20.py:9`.

driver는 `python -I -B summarize_qa20.py`를 실행한다. 격리 모드에서는 스크립트 폴더가 모듈 검색 경로에 자동으로 들어가지 않는다.

지정된 `snn_recall` Python 3.10.18에서 `stored_a()`를 같은 격리 모드로 호출해 다음 오류를 재현했다.

```text
ModuleNotFoundError: No module named 'summarize_qa18'
```

precheck와 gate는 이 함수를 호출하지 않는다. 단위 test는 9행에서 검색 경로를 추가하므로 59 PASS가 이 결함을 가린다.

또한 `summarize_qa18.py:81–87,290–315`의 `Q.Stop`은 `SystemExit` 하위 클래스다. qa20의 `except Stop`으로 잡히지 않으며 `except Exception`만 추가해도 해결되지 않는다.

**수정 방향**

- `HERE` 기준으로 `summarize_qa18.py`를 명시적으로 불러온다. `importlib.util.spec_from_file_location`을 사용할 수 있다.
- `Q.load_stored()`의 `Q.Stop`을 qa20의 보고 전용 예외로 변환한다. 해당 구간의 파일·모듈 오류도 격리한다.
- gate 검증 실패는 계속 전체 중단으로 처리한다.
- 실제 `-I -B` CLI에서 정상적인 (a) 보고, 비-gate 저장 행 손상, 파일 누락 시 등록 판정 보존을 확인한다.

현재 상태에서는 6절 129행의 `not computed` 약속을 지키지 못한다.

### P1-3. 반올림 보류가 실제로 채택 후보를 잘못 만들 수 있다

**위치** — `entry_prereg.md` 5절 92–97행, `summarize_qa20.py:75,310–341`.

네 모서리를 사용하는 발상은 적절하다. 양의 분모에서 R, 승수, 두 margin, energy 비가 각각 해당 방향으로 단조이므로 현재 두 판정에는 충분하다.

문제는 다음 두 구현이 서로 상쇄된다는 점이다.

```python
H = 0.5e-6 * (1 + 1e-6)
acc = dm >= 0.001 - 1e-12 and da >= 0.001 - 1e-12
```

20쌍 모두 다음 값으로 `compare()`를 직접 호출했다.

| 항목 | A | B |
|---|---:|---:|
| MSE | 0.290000 | 0.300000 |
| MAE | 0.298999 | 0.300000 |
| energy | 10 | 10 |

불리한 모서리의 MAE margin은 `0.000999999999`다. 등록 규칙상 보류해야 하지만 실제 결과는 **better + pass**였다. MAE를 0.448999와 0.450000으로 바꾸면 같은 차이인데도 보류된다.

**수정 방향** — 출력 문자열에서 `Decimal` 또는 정수 단위로 계산하고, margin의 임의 허용오차를 없앤다. `h = 0.5×10⁻⁶×(1+10⁻⁶)`이라고 등록문에도 정확히 쓴다. 위 두 경우를 모두 회귀 test에 추가한다.

### P1-4. (a) 마지막 weight에 측정하지 않은 채택 판정이 붙는다

**위치** — `entry_prereg.md` 6절 122–129행, `summarize_qa20.py:403–408,466–470`.

마지막 MSE·MAE에 최저 weight의 energy를 결합해 `bar`까지 계산한다. 제공된 저장 행으로 실제 판정기를 호출하면 다음과 같다.

| (a) 마지막 weight | R | MSE margin | MAE margin | 빌려온 best energy 비 | 현재 bar |
|---|---:|---:|---:|---:|---|
| S1 | −1.080% | +0.003652 | +0.001741 | 1.005 | pass |
| S2 | −0.729% | +0.002746 | +0.001405 | 1.008 | pass |

두 `pass` 모두 마지막 weight의 energy로 확인된 결과가 아니다. 열 제목의 단서만으로는 부족하다.

**수정 방향** — (a) 마지막 weight에는 R, 승수, MSE·MAE margin과 정확도 판정만 출력하고 `energy_ratio`와 `bar`는 `N/A`로 둔다. 추가 학습은 필요 없다.

---

## P2 — 중요한 점검 및 해석 보완

### P2-1. 원래 NSMT의 마지막 weight 사용은 확인됐다. 다만 “그대로”의 범위를 좁혀야 한다

**위치** — `entry_prereg.md` 1절 28행, 2절 35–52행, `paper_draft_v0334.diff:100`.

원본에서 직접 확인한 결과는 다음과 같다.

| 항목 | 원본에서 확인한 동작 | 근거 `orig_nsmt/` |
|---|---|---|
| patience·상한 | ETTh2 2·100, ETTm2 2·50 | `run_ett.sh:18–25` |
| validation | epoch 끝 1회 | `train.py:237–239` |
| EarlyStopping | validation `ce`, 배치별 예측 L1의 평균 | `train.py:144,177–185,199–201,251` |
| 동점 | 최저와 같아도 저장하고 counter를 0으로 초기화 | `utils_EarlyStopping_excerpt.py:10–33` |
| scheduler | validation `loss`로 먼저 step | `train.py:235–251` |
| checkpoint | 개선 시 `checkpoint.pth` 저장 | `utils_EarlyStopping_excerpt.py:35–39` |
| 학습 종료 | 현재 `model.state_dict()`를 `best+model.pt`로 저장 | `train.py:253–261` |
| test | 현재 model을 직접 넘기거나 `best+model.pt`를 불러옴 | `train.py:268–279`, `test.py:184–185`, `model_load_excerpt.py:9–16` |

**결론은 마지막 weight다.** `checkpoint.pth`를 복원하는 경로는 없다. 다만 초안 46행의 “test가 그것을 불러온다”에는 현재 model을 직접 넘기는 분기도 적어야 한다.

이번 `train_forecast.py`에서도 다음은 맞다.

- `356–363,382–388`행에서 VPE=1이면 내부 validation이 없다.
- `391–412`행에서 epoch 끝마다 scheduler를 호출하고, 엄격한 개선이면 `wait=0`, 아니면 1 증가하며 2에서 멈춘다.
- `413–425`행에서 종료 state를 저장하고 그대로 `last`를 평가한 뒤 `checkpoint.pth`를 복원해 `best`를 평가한다.
- VPE=1에서 best epoch이 마지막이면 두 weight는 같다. smoke 8행에서도 여섯 공통 출력값이 모두 같았다.

남는 차이는 2절에 아래처럼 명시하는 것이 정확하다.

1. 원본은 `≤`, 이번 코드는 `<`로 개선을 판정한다. 정확한 동점이 없다고 보장할 수 없다.
2. 원본은 tuple 출력일 때 `(1−r)·ce + r·rec`를 scheduler에 준다. `r=alpha×pred_len/720`이다. distillation 항은 이 식에 들어가지 않는다. 근거는 `orig_nsmt/train.py:160–189,235–242`다.
3. 원본의 4차원 출력은 target을 반복해 L1을 계산한다. 이번 코드는 step-mean 예측에 대해 차이를 계산한 뒤 double로 집계한다. `orig_nsmt/train.py:177–185`, `train_forecast.py:77–80,195–210`.
4. 원본 validation의 `train_mode='testing'` 대입은 주석 처리돼 있다. 이번 코드는 명시적으로 설정한다. `orig_nsmt/train.py:134–136`, `train_forecast.py:198`. 두 model에서 이 차이의 영향은 제공 자료만으로 확정할 수 없다.

**수정 권고문**

> 이번 (b)는 원래 NSMT의 patience 2, epoch당 validation 1회, 종료 weight 평가를 최종 ETT recipe에 적용한다. 동점 처리와 validation·scheduler 입력 계산에는 아래 차이가 남는다.

동점까지 동일해야 한다면 (b) 전용으로 동점 시 wait 초기화와 checkpoint 갱신을 함께 구현해야 한다. 사용자 질문에 답하는 현재 범위에서는 차이를 명시하고 정확한 동점 발생 여부를 기록하는 것으로 충분하다.

### P2-2. 학습 epoch 검사가 불가능한 best epoch을 허용한다

**위치** — `summarize_qa20.py:172–181`, `entry_prereg.md` 5절 103–104행, 10절 162행.

`e == min(E, b+1+2)`는 맞지만 `b<e`가 빠졌다. 메모리상의 변형 행으로 ETTh2의 `100:0.313270:100`과 더 큰 best epoch도 통과함을 확인했다.

다음을 함께 검사한다.

```python
0 <= b < e <= E
e == min(E, b + 1 + PATIENCE)
```

또한 `best_epoch.txt`와 저장 config의 `best_epoch`, `epochs_run`을 RESULT와 대조한다. `train_forecast.py:399,413–417`에서 이미 기록하는 값이다.

best가 마지막일 때는 MSE·MAE·syn energy 외에 total FFT, total direct, firing rate도 비교해야 한다.

10절의 정확한 설명은 다음과 같다.

> 마지막 epoch과 best epoch의 차이는 `min(2, E−1−best_epoch)`이다. 상한에 걸리면 0 또는 1 epoch 차이도 가능하다.

### P2-3. 판정기의 산출물 검사가 등록문보다 약하다

**위치** — `summarize_qa20.py:64–75,169–229,245–251`, `entry_prereg.md` 5절 99–107행.

특히 다음 누락은 고쳐야 한다.

- 마지막 CSV의 `n`, `val_loss_best`를 검사하지 않는다. 등록 평가에 쓰이는 마지막 weight의 test 크기를 직접 확인해야 한다.
- 두 firing rate와 일부 연산량·energy·rho 필드는 유한성 및 범위를 검사하지 않는다.
- CSV 중복 열과 logargs 중복 key가 덮어쓰기된다.
- 경로의 `startswith`만 검사해 `..` 및 심볼릭 링크로 suite 밖을 가리키는 경우를 걸러내지 못한다.
- `params`는 같은 집단 내 일치만 검사한다. 모든 seed가 같은 잘못된 모델이면 통과한다.
- metric의 실제 소수 자릿수를 확인하지 않은 채 모두 6자리로 간주한다.

**수정 방향** — `summarize_qa18.py:235–260,277–280,352–362,394–452,464–505`의 기존 검사를 필요한 만큼 재사용한다. `train_forecast.py:243–266`이 이미 만드는 `full_precision.json`도 CSV와 대조한다. 등록 판정 자체는 약속한 6자리 기준으로 유지한다.

qa18의 최근 평균 예측 붕괴 검사도 빠졌다(`summarize_qa18.py:139–142,716–735`). 이번에는 마지막 weight에 적용할지 사전에 명시한다. 적용한다면 해당 비교를 보류하고 seed를 임의로 빼지 않는다.

### P2-4. D8의 모델 설정을 k3에만 맡기는 것은 부족하다

**위치** — `check_qa20_cmd.sh:166–172,207–242`, `summarize_qa20.py:225–229`.

`MODEL['D8']`가 비어 있다. k3는 같은 현행 runner에서 PATIENCE·VPE를 뺀 결과와 비교한다. 두 경로에 공통으로 들어간 오류는 놓친다. 무SYNC 조건은 qa18의 ETTh2 H96 seed 42 형태로 치환해 확인할 뿐이다.

실제 runner의 모델 옵션은 요청과 맞다. 다음 핵심값을 k1과 실행 후 config 검사에 독립적으로 고정한다.

| 대상 | 추가할 핵심 기대값 |
|---|---|
| D8·D8y | `model=myModel`, `hippo_ssa=True`, `hippo_T=4`, `neuron_all=lif`, cross-attention 비활성 |
| F8·F8y | `hippo_xattn=True`, `hippo_T=4`, `neo_where=both`, `pop_soma_init=0.5`, `neuron_all=lif` |
| 공통 | `scheduler=reduce`, LR 0.0005, batch 64, weight decay 0.06, 기본 stride 경로, flat head, prefix·aux·warmup 없음, data·epoch·PE·WDX |

근거는 `run_ett_mixer.sh:102,108–124,166–170`, `run_ett_dual.sh:218–240,333–337`이다. D8의 `hippo_ssa` 제거와 `neuron_all` 변경을 음성 test에 추가한다.

### P2-5. runner 변경 자체는 안전해 보이지만 점검 범위를 과장했다

**위치** — `entry_prereg.md` 3절 57–60행, 7절 136행, `check_qa20_cmd.sh:25–66,173–179,250–257`.

diff와 runner를 대조한 결과는 다음과 같다.

- PATIENCE 미설정 시 기존 `P=${PATIENCE:-10}` 동작과 RESULT 형식이 유지된다.
- 설정 시 `_pat2`, `patience=2`, 네 개의 마지막 energy·firing 필드가 올바르게 붙는다.
- VPE=1에서 두 runner 모두 `--val_per_epoch`를 생략한다. 실제 parser를 사용한 k1·k3 결과 및 smoke의 logargs 검사가 실효값 1을 뒷받침한다. `config.py` 원문은 입력에 없어 기본값 선언 자체까지 직접 확인하지는 못했다.
- `_vpe`가 없어져도 이번 suite는 분리돼 있고 기존 log도 차단한다. 등록 큐에서 다른 suite와 충돌할 근거는 없다. 같은 LOG를 수동으로 공유하면서 VPE만 달리하면 stdout과 최신 폴더 조회가 충돌할 수 있다.

근거는 `run_ett_dual.sh:252–262,319–354`, `run_ett_mixer.sh:116–124,157–187`, `qa20_driver.sh:18–19,27–49,57–61`이다.

다만 k0은 가짜 Python으로 정규화한 argv와 stdout 이름을 비교한다. kv는 가짜 CSV에 대한 추출 코드와 호출·echo 문구를 확인한다. 완성 RESULT 전체를 941개 조건에서 비교한 검사는 아니다.

**수정 권고** — 3절과 7절에서 k0·kv의 보장 범위를 분리해 기술한다. 기존 gate 두 행은 이 범위를 보완하는 적절한 실제 회귀 검사다. 저장 gate 두 행 및 qa18sync 전체 파일의 해시도 독립 검산과 일치했다.

### P2-6. test의 수치 답은 독립적이나 입력 생성은 판정기에 종속된다

**위치** — `test_summarize_qa20.py:39–83,115–165,184–198,261–282,307–318`.

S1 −2.2%, 13/20 실패, S4 worse 등의 손계산은 타당하다. 정답을 통째로 판정기에서 가져온 test는 아니다.

그러나 `J.COND`, `J.EPOCHS`, `J.NTEST`, `J.keyset`, `J.CSV_BEST/LAST`로 시험 자료를 만들므로 판정기와 test가 같은 누락을 공유한다. 특히 261–269행의 best=last 정상 사례도 total energy와 firing rate가 서로 다르다.

최소 추가 test는 다음으로 충분하다.

- 고정한 실제 형식의 RESULT·CSV와 독립적으로 작성한 80개 키 집합
- 분모가 서로 다른 데이터에서 비의 평균과 평균의 비 구분
- R 경계, 14번째 승패 반전, MAE 경계, energy 1.5 경계 및 동시 반전
- `best=E−2`, `E−1`, `E`, `E+1`
- 실제 격리 CLI 및 qa18의 `Q.Stop` 발생
- D8 모델 오류, last CSV의 잘못된 `n`

1 epoch smoke는 정상적인 저장·조회 경로를 확인한다. patience 소진과 best·last가 다른 경우는 검증하지 못한다. 이 부분은 합성 validation 수열로 검사할 수 있다.

### P2-7. 판정 문턱은 유지할 수 있으나 최종 label에 보류 우선순위가 없다

**위치** — `entry_prereg.md` 5절 85–112행, 9절 153–157행, `summarize_qa20.py:412–475`.

14/20은 qa18의 8/12와 같은 2/3 원칙이다. R, 절대 MSE·MAE margin, energy를 함께 요구하는 것도 실용적인 후보 기준으로 적절하다. qa18의 step loss 후보 조건인 `better 또는 bar pass`보다 이번 `better 그리고 pass`가 엄격하다(`summarize_qa18.py:26–27`).

다만 14/20 자체를 통계적 유의성으로 해석하면 안 된다. 독립적이고 동률 없는 동전 던지기를 가정하더라도 14회 이상 나올 단측 확률은 약 5.77%다. 실제 20쌍에는 같은 test 구간과 seed가 반복된다.

또한 현재 코드에는 5절의 최종 행동 label을 생성하는 함수가 없다. `withheld`가 `below`나 `no basis`에 묻힐 수 있다.

**권장 우선순위**

| S1 결과 | 최종 해석 |
|---|---|
| 필수 판정 보류 | 채택 판단 보류 |
| worse | 악화, 기존 loss 유지 |
| better + pass | (b)에서 채택 후보 |
| energy over | 정확도 margin 충족, energy 기준 미달 |
| below | 채택 margin 미달, 기존 loss 유지 |
| 나머지 | 채택 근거 부족 |

이 표를 코드와 `decision.json`에 함께 반영한다. `no clear difference`를 효과가 없다는 결론으로 확대하지 않는다.

### P2-8. (a) 대 (b)는 여러 변경의 결합 효과다

**위치** — `entry_prereg.md` 0절 9–12행, 6절 118–129행, 10절 161–166행.

저장 파일 48행과 등록 해시를 대조하고 독립적으로 계산했다.

| 비교 | 재계산 R | A가 낮은 쌍 |
|---|---:|---:|
| (a) best S1 | −0.55705% | 11/12 |
| (a) last S1 | −1.07998% | 12/12 |
| (a) best S2 | −0.62106% | 10/12 |
| (a) best S4 | +0.29083% | 5/12 |

초안의 수치는 맞다. 추가로 **저장 48행 중 41행의 best가 epoch 내부 validation**이었다. 따라서 (a)와 (b)의 best도 선택 기회가 다르다.

모든 저장 행에서 best가 속한 epoch 종료 뒤 10 epoch을 학습한 사실은 확인됐다. 그 사이 LR이 여러 번 감소했다는 146행의 주장은 제공된 raw만으로 확인할 수 없다.

10절에 다음 문장을 추가한다.

> (a)와 (b)의 비교에는 validation 빈도, patience, 종료 시점, 평가 weight 및 과거 실행 batch 차이가 함께 들어간다. 재현 gate는 두 지정 행의 일치만 보장한다. 개별 변경의 인과효과는 분리하지 않는다.

0절 2의 공개는 기본적으로 정직하다. 다만 다음 문장이 더 정확하다.

> qa18 결과와 사후 last 분석을 참고해 정한 후속 프로토콜을 qa20 본 실행 전에 등록한다. 동일 test 구간을 재사용하므로 탐색적 후속 비교로 해석한다.

기존 seed 12쌍이 모두 개선되면 새 seed 8쌍 중 2쌍만 개선돼도 14/20이다. 새 seed의 방향과 크기를 후보 label 바로 옆에 병기한다. 문턱 자체를 사후에 높일 필요는 없다.

### P2-9. 사전 예상의 채점 규칙이 불완전하다

**위치** — `entry_prereg.md` 8절 144–151행.

`no clear difference`만으로는 주장한 R 범위를 확인할 수 없다. P5는 채점 규칙에서 빠졌다.

다음처럼 고정할 것을 권한다.

- **P1** — 두 label과 `−1% < R < 0`, MAE margin `< 0.001`을 모두 요구한다. 12/20 방향은 별도 채점한다.
- **P2** — 두 label을 모두 요구한다.
- **P3** — 두 label과 `|R| < 1%`를 모두 요구한다.
- **P4** — 조건별 공통 seed 12쌍의 평균 상대비가 양수인지 0–4개로 센다.
- **P5** — 데이터셋별 40 run의 `epochs_run` 중앙값이 각각 10 이하이고, 전체 80 run 중 상한 도달이 0개일 때 적중이다.

반올림 보류 및 (a) 미계산은 해당 예상의 채점 보류로 정한다. 가능하면 판정기에서 자동 산출한다.

### P2-10. SpikeWeave의 일부 구조 설명은 인용보다 강하다

**위치** — `spikeweave_public_record.md:44–55,64–78`, `entry_prereg.md` 12절 185–195행, `paper_draft_v0334.diff:17,23,44,52,60,91`.

별도 검색에서도 [SpikeWeave 투고·심사 기록의 공개 색인](https://acceptodds.com/papers/iclr2027-41322)을 확인했다. 정적 입력의 반복 재부호화 문제, 위치당 neuronal step 하나, DEMA, soma reset 후 기억 유지, 단일 시간척도 대조는 뒷받침된다. 이번 감사에서는 OpenReview 원 API와 PDF를 직접 열지 못했다.

| 기여 | 감사 판단 | 권장 표현 |
|---|---|---|
| C-a | 정렬 중복 판단이 적절하다. | 위치당 한 갱신의 최초성은 주장하지 않는다. 별도 경로 간 query 전달을 우리 설계의 차이로 기술한다. |
| C-b | 구조적 중복을 인정한 것은 적절하다. | 고정 기하 τ·고정 gain·배치를 차이로 제시한다. `K=16`, 초기화 범위는 해당 실험 설정으로 한정한다. |
| C-c | 명시된 query 표현에는 차이가 있다. | 저자 설명상 Q/K는 사건이고 우리는 graded pre-reset membrane을 사용한다. 전체 구조의 중복 정도는 잠정 판단으로 남긴다. |

구체적으로 두 문구를 고친다.

- “경로는 하나다”는 전체 architecture를 확인한 것처럼 읽힌다. 인용은 chunk 내 attention과 chunk 간 dendritic 기억의 역할을 설명한다. 별도 경로가 전혀 없다는 결론까지 보장하지 않는다.
- note 54행은 soma spike가 Q·K·gate로 전달된다고 설명한다. 66행의 soma spike가 Q/K/V를 모두 만든다는 서술은 V 생성 경로까지 확장했다.

단일 τ 대조 요청은 별도 공개 색인의 심사 기록에서도 확인된다. 다만 τ=1024의 `−0.12 ± 0.91%p`는 PS-MNIST 3 seed 저자 보고다. 동등성 입증이나 일반적인 심사 필수조건으로 확대하지 않는다. 우리 H/L32/H-fit 대조를 유지할 근거로는 충분하다.

---

## P3 — 작은 문제와 문구 수정

1. **점검 줄 수 오기**  
   `entry_prereg.md:136`, `check_qa20_cmd.txt:945–948,1770–1771`. k0 고유 명령은 **941줄**이다. 942줄을 고친다. 전체 1,696 PASS는 맞다.

2. **smoke 노출 범위**  
   `entry_prereg.md:23`, `smoke.sh:8–12`, `smoke_raw.txt:1–8`, `smoke_rows_truncated.txt:1–8`. ETTh2 H96 외에 ETTm2 H720도 seed 42의 test metric이 출력됐다. 생성된 8행과 실제 열람한 범위를 구분해 기록한다. `check_smoke.py:18–31`도 중복 행을 명시적으로 거절하도록 보완한다.

3. **PATIENCE 이름 설명**  
   `entry_prereg.md:59`, `run_ett_dual.sh:320,332`, `run_ett_mixer.sh:158,165`. `_pat<P>`는 조건 tag의 마지막 조각이다. LR을 별도 지정하면 stdout에는 그 뒤에 `_lr`가 온다. 이번 등록 조건에는 영향이 없다.

4. **코드 변경 검사 범위**  
   `entry_prereg.md:65`, `qa20_driver.sh:70–74`. driver는 NSMT 하위 변경 `.py`·`.sh`가 허용 목록에 속하는지 검사한다. 정확히 여섯 파일만 변경됐다는 집합 동일성이나 다른 확장자까지 검증하지 않는다. 설명을 실제 검사 범위에 맞춘다.

5. **사용자 발언 기록**  
   `entry_prereg.md:13–21,204–206`, `paper_draft_v0334.diff:108`. 사용자의 “존재하지 않는다”는 발언을 논문 변경 이력에 직접 남길 필요는 없다. 다음 정도가 적절하다.

   > 존재 여부에 이견이 있어 공개 기록을 재확인했다. 12월 17일 검색에서 익명 투고 기록 1건과 저자 comment 11건을 확인했다. PDF는 미열람이다.

   arXiv도 “없다”보다 “해당 검색에서 0건”으로 쓴다. 사용자에게는 PDF 접근이 가능할 때 미확인 구조를 보완해 달라는 선택적 요청만 남긴다.

6. **MASSANet·Sci. Sin. Inf. 접근 상태**  
   `spikeweave_public_record.md:81–83`, `paper_draft_v0334.diff:78,85,90–92`. MASSANet은 서지 직접 확인·초록 간접 확인, Sci. Sin. Inf.는 서지 확인으로 구분한 diff가 적절하다. “전문을 구할 길이 없다”는 “2026-12-17 현재 전문 미확보”로 완화한다.

---

## 최종 범위 판단

**추가 학습 run은 필요 없다.** `entry_prereg.md` 4절과 10절의 범위는 최종 ETT recipe에 원래 NSMT의 주요 종료·평가 규칙을 적용하면 어떤 결과가 나오는지 답하기에 충분하다.

본 실행 전에 필요한 것은 P1 수정과 판정기 경계·실행 경로의 재검증이다. 원본 모델 재학습, patience와 VPE의 별도 요인 실험, (a)의 새 seed 추가 실행은 이번 질문에 필수적이지 않다.

이번 감사에서는 파일을 생성하거나 수정하지 않았다. 제공된 점검 출력은 코드와 대조했고, 저장 행 재계산·해시 확인·격리 모드 오류 및 판정 반례는 읽기 전용으로 직접 검증했다.