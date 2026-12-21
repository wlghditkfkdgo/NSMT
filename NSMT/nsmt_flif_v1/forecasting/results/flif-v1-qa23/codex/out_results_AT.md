정정 후 사용

**판정은 유효하다.** F와 Spikformer(DE) 모두 등록 규칙에 따라 `stop`이다. 독립 재계산에서도 네 label, bar, energy, 반올림 보류 여부가 모두 판정기와 일치했다. 재학습이나 재판정은 필요하지 않다. 다만 초안의 시작점 비중, MIT-BIH 분해 해석, 일부 수치 표기와 등록 보고 항목을 정정해야 한다.

이하 행번호는 제공된 `in/` 아래 파일을 기준으로 한다. ‘초안’은 `results/entry_qa23_results_body.md`, ‘등록’은 `docs/log_qa23_entries.md`다.

# 1. 지적 사항

## P1 — 결론을 바꾸는 문제

**없음.** 제공된 자료에서 `stop`을 바꾸거나 이번 validation screen 자체를 무효화할 오류를 발견하지 못했다.

## P2 — 수치·서술 정정

### P2-1. ETT 시작점 비중이 틀렸다

- **위치** — 초안 87–88행, 등록 159행.
- **문제** — K가 1–5이므로 시작점 비중이 25–50%라는 설명은 산술적으로 틀렸다.
- **근거** — 평균에는 ŵ를 포함해 K+1개가 들어간다. 실제 ETT 24개 run의 분포는 다음과 같다.

| K | run 수 | ŵ 비중 |
|---:|---:|---:|
| 1 | 2 | 50.0% |
| 2 | 8 | 33.3% |
| 3 | 10 | 25.0% |
| 4 | 2 | 20.0% |
| 5 | 2 | 16.7% |

`summary.md` 26–49행과 JSON 전수에서 확인했다. 계획 v3 66행은 K=1–3에 대해서만 50/33/25%라고 정확히 적었다.

- **수정안** — “ETT K는 1–5이며 시작점 비중은 16.7–50%다. K=ceil(B/4)를 적용했으므로 실제 추가 epoch 비율 K/B는 ETT 25–40%, MIT-BIH 26.7%다.”

등록 항목 자체에도 같은 설명 오류가 있으므로 결과 항목에서 명시적으로 정정하는 편이 좋다. 등록된 계산식과 실제 실행은 맞다.

### P2-2. MIT-BIH에서 평균 항이 손실을 거의 상쇄했다는 설명이 F에는 맞지 않는다

- **위치** — 초안 8–10행, 40–46행.
- **문제** — 두 model의 분해 양상이 다르다. 특히 F에서는 평균 항만으로 추가 학습 손실의 절반도 회복하지 못했다.
- **근거** — raw에서 독립 계산한 값이다. 단위는 %p다.

| model | averaging | restart + extra training | 두 항의 합 | BN recomputation | 전체 |
|---|---:|---:|---:|---:|---:|
| F | +0.1829 | −0.4251 | −0.2422 | +0.1807 | −0.0615 |
| Spikformer(DE) | +0.3738 | −0.3676 | +0.0062 | −0.1490 | −0.1428 |

F에서 averaging의 상쇄 비율은 약 43.0%다. Spikformer(DE)에서는 averaging과 추가 학습 항이 거의 상쇄되고 BN recomputation 항이 음수다.

- **수정안** — “두 model 모두 averaging 항은 3/3 seed에서 양수이고 추가 학습 항은 3/3에서 음수였다. F에서는 averaging과 BN recomputation이 함께 손실을 일부 회복했다. Spikformer(DE)에서는 averaging이 추가 학습 손실을 거의 상쇄했으나 BN recomputation 항이 음수였다.”

### P2-3. ETT A0의 선택 기준과 selection bias를 더 정확하게 써야 한다

- **위치** — 초안 88행, 계획 v3 22–24·42–45·206행, `swa_posthoc.py` 496–501·629–642행.
- **문제** — “같은 validation에서 고른 최저점”만 쓰면 판정 지표인 element-wise MAE의 최저점을 골랐다고 읽힐 수 있다. K 역시 같은 validation에 의존한다는 점이 빠졌다.
- **근거** — A0 선택 기준은 shuffled validation loader의 batch-mean L1이 처음 최저가 된 epoch다. 실제 JSON에서 재계산한 batch-mean L1과 저장 L1은 **24/24에서 달랐다.** 최대 절댓값 차이는 0.000495였다. F ETTh1 H96 seed 42에서는 0.547583 대 0.547088이다. 같은 run의 MAE gate는 0.547272로 일치한다.

이 차이는 등록한 report-only 진단이며 gate 실패가 아니다.

- **수정안** — “ETT A0는 같은 validation의 batch-mean L1로 선택한 checkpoint다. 판정에 쓰는 element-wise MAE의 최저점이라는 보장은 없다. K도 같은 validation의 early stopping에서 정해져 독립적인 generalization 추정으로 해석할 수 없다.”

### P2-4. 등록한 group별 AdamW step과 누적 decay 보고가 공개 결과에서 빠졌다

- **위치** — 등록 90–95·143행, 계획 v3 50·144행, 초안 60–64·102–107행, `summary.md` 19–59행.
- **문제** — JSON에는 기록되어 있지만 summary와 Git에 넣겠다고 명시한 결과 파일에는 run별 group의 실제 step 범위와 누적 decay factor가 없다. 등록한 보고 항목을 공개 결과만으로 확인하기 어렵다.
- **근거** — 84개 group을 대조했다. 특히 `weight_decay=10`인 ETT head의 누적 decay factor는 다음 범위다.

| dataset | 최소 | 최대 |
|---|---:|---:|
| ETTh1 | 0.735226 | 0.875436 |
| ETTm1 | 0.071267 | 0.583758 |

최솟값은 Spikformer(DE) ETTm1 H720 seed 42의 2,640 step이다. 해당 JSON 151–163행에서 확인된다. 이 값은 gradient 항을 제외한 \((1-\eta\lambda)^s\)이며 실제 weight norm의 변화율을 뜻하지 않는다.

- **수정안** — 결과에 run·group별 `base_lr`, `lr`, `weight_decay`, `steps`, `step_min/max`, 미갱신 tensor, `decay_factor_real_min/max`를 담은 표를 포함하거나 해당 JSON에서 추출한 자료를 함께 보존한다. ETT F의 미갱신 tensor도 계속 명시한다.

### P2-5. F MIT-BIH seed 7의 세 자리 표시에 반올림 문제가 있다

- **위치** — 초안 28행, `mit_swa_raw.txt` 3행, `summary.md` 4행, `summarize_qa23.py` 403–404행.
- **문제** — 판정기와 작성자 재계산 모두 −0.281로 출력하지만 정확한 값은 −0.2815 %p다.
- **근거** — \(100(0.914107-0.916922)=-0.2815\)이다. `float` 변환 후 세 자리 formatting을 하면서 −0.281이 됐다. 정확한 decimal rounding으로는 −0.282다.
- **수정안** — seed별 MIT-BIH 값을 네 자리로 보고한다.

| model | seed 42 | seed 7 | seed 2026 |
|---|---:|---:|---:|
| F | −0.2098 | −0.2815 | +0.3067 |
| Spikformer(DE) | −0.1902 | −0.3998 | +0.1616 |

판정은 정확한 유리수로 이루어졌으므로 이 표기 문제의 영향은 없다.

### P2-6. driver의 자동 검사 범위와 실제 보완 절차를 구분해야 한다

- **위치** — `qa23_driver.sh` 155–157·177·181·196행, 등록 265–268행, 초안 15–19·68–72행.
- **문제** — 177행의 BASE..PA 검사도 현재 폴더 기준 pathspec을 사용한다. 따라서 repo 전체의 code 불변을 자동 검사했다는 설명은 실제 범위보다 넓다.
- **근거** — `NSMT/`에서 실행한 `git diff ... -- '*.py' '*.sh' ':!*/results/*'`는 `NSMT/` 아래의 해당 파일만 검사한다. 정정 항목은 repo root에서 다시 검사해 차이가 없었다고 공개했다. 그 재검사 원문과 해당 Git object는 제공 자료에서 **확인 못 함**이다.
- **수정안** — 초안 점검 표에 “BASE..PA 자동 검사는 NSMT/ 내부로 제한되었고 repo root에서 수동으로 재검사했다고 정정 항목에 기록했다”를 추가한다. 후속 driver에서는 repo root를 명시해 검사한다.

## P3 — 사소한 문제

| 위치 | 문제와 근거 | 수정안 |
|---|---|---|
| 초안 45–46행 | 원본 epoch 29의 lr 2.7391e−5 대비 0.001은 약 36.51배다. 약 37배라는 수치는 맞다. 새 AdamW, 일정 lr, 추가 epoch의 효과를 분리할 대조군은 없다. | 단일 원인 추정을 삭제하거나 여러 가능한 설명 중 하나인 미검증 hypothesis로 명시한다. |
| 초안 32행 | 계획 v3 122행은 `total_fft_uJ`를 syops + neuron 추정으로 정의한다. | “test 입력 기반 syops + neuron inference energy 추정”으로 쓴다. |
| 초안 56–58행 | interpolation의 시작점은 BN을 다시 계산한 A0-BN이다. MIT-BIH Spikformer(DE) seed 42의 저장 A0는 0.913593이다. | `t=0은 A0-BN`을 명시한다. endpoint 증가를 원본 대비 개선으로 읽는 일을 막는다. |
| 초안 62–64행 | `firing_rate` 비의 범위는 맞다. `rho_neo`·`rho_hippo`와는 별도다. GPU 최대 allocated는 1,646.7495 MiB, reserved는 1,812 MiB다. | `firing_rate`와 `GPU peak allocated 1,647 MiB`로 명시한다. |
| 초안 74행 | 아래 4절은 사전 예상 채점이다. | 감사 결과의 실제 위치로 참조를 고친다. |
| 초안 106행, `cells_qa23.py` 4–5행 | 제공 출력은 `.out`인데 초안은 `.txt`로 적었다. 또한 script가 절대 scratch 경로의 parser를 우선 import한다. | 최종 파일명을 맞추고 포함한 parser를 상대 경로로 불러오게 한다. 실제 Git 배치는 **확인 못 함**이다. |
| 초안 109–110행 | PART A는 pool 시작 시각, PART B는 사전 검사 시작 시각을 사용했다. | pool 기준으로 A 06:07:33, B 06:56:23이라고 통일한다. |

# 2. 독립 판정 재계산

두 raw 파일을 별도 parser로 읽고, 출력된 여섯 자리 문자열을 정확한 유리수로 변환했다. 각 값의 ±5e−7 범위에서 평균, 부호 수, energy의 극단값을 계산했다. 이후 qa22 함수와 판정기 출력을 대조했다.

## 2.1 네 설정의 결과

MIT-BIH는 %p, ETT는 \(100R\)의 % 단위다. 괄호 안은 반올림 상자에서의 평균 범위이며 표시를 위해 소수 여섯 자리로 반올림했다.

| model | 과제 | 평균 | 반올림 범위 | 양수 / 음수 | E |
|---|---|---:|---:|---:|---:|
| F | MIT-BIH | −0.061533 | [−0.061633, −0.061433] | 1 / 2 | 1.00304182 |
| F | ETT | −0.368015 | [−0.368191, −0.367840] | 3 / 9 | 1.00090045 |
| Spikformer(DE) | MIT-BIH | −0.142800 | [−0.142900, −0.142700] | 1 / 2 | 1.00241885 |
| Spikformer(DE) | ETT | −0.170127 | [−0.170303, −0.169952] | 4 / 8 | 1.00118557 |

네 설정 모두 다음과 같다.

- `label = no clear difference`
- `bar = false`, `bar_status = not`
- `energy_status = ok`
- `label_withheld = false`, `bar_withheld = false`

반올림 상자 안에서 부호 수도 바뀌지 않는다. 네 energy 상한 중 가장 큰 값도 1.003042 미만이다.

| model | screen | 이유 |
|---|---|---|
| F | **stop** | 두 설정 모두 bar 미충족 |
| Spikformer(DE) | **stop** | 두 설정 모두 bar 미충족 |

ETT에서는 두 model 모두 bar의 부호 수 조건을 충족했다. 평균 조건인 −0.5%에 미달했다. MIT-BIH는 두 조건 모두 미달했다.

한편 네 E 모두 1보다 크다. 평균 inference energy 추정은 A0 대비 약 0.09–0.30% 증가했다. 등록 cap을 충족했다는 설명은 맞지만 energy 절감의 증거는 없다.

## 2.2 판정 규칙과 출력 대조

- `summarize_qa22.py` 446–508행의 `mit_verdict`, `ett_verdict`, `energy`, `bar_status`를 직접 대조했다.
- `summarize_qa23.py` 343–357·379–400행은 이번 두 설정에 등록된 screen 순서를 적용한다.
- ETT 입력은 등록대로 element-wise validation MAE다.
- 계획 v3 134행의 결합 `bar_status` 규칙도 구현과 일치한다.
- 독립 계산 결과와 `decision.json`의 모든 판정 flag가 일치했다.
- 제공 JSON을 연결해 판정기의 summary를 메모리에서 재구성한 결과 `summary.md`와 문자열 전체가 일치했다.
- 작성자의 `recompute_qa23.py`를 두 raw에 실행한 출력은 제공된 `.out`과 일치했다. `cells_qa23.py`도 제공된 parser를 사용해 동일한 출력을 재현했다.

**판정 불일치 없음.** P2-5의 표시 문제만 별도다.

# 3. 결과 artifact와 등록값 검증

## 3.1 전수 대조

| 검사 | 결과 |
|---|---|
| MIT-BIH raw | 기대한 6행 전부 존재, 중복·누락·SKIP 없음 |
| ETT raw | 기대한 24행 전부 존재, 중복·누락·SKIP 없음 |
| JSON | 30개 모두 대응하는 고유 key 및 run 경로 |
| validation | 150/150 arm에서 JSON의 `:.6f`와 raw 문자열 일치 |
| energy | 150/150 arm에서 `total_fft_uJ` 문자열 일치 |
| metadata | b, N, B, K, n_models, steps, lr_frac, swa_frac, rho, 이동량, 시간 일치 |
| source | manifest 30개와 JSON의 source hash, config core hash, 원본 경로 및 raw의 pin 일치 |
| data | JSON에 기록된 data hash가 등록값과 일치 |
| gate | 30/30 PASS, 내부 기록 일관 |
| interpolation | 등록 4개 run × 6점, 시작·끝 값 일치 |

두 manifest 및 계획 v3의 SHA-256도 등록 기록과 일치했다.

## 3.2 K, learning rate, BN, AdamW

| 설정 | K | group lr | 등록 BN batch |
|---|---:|---:|---:|
| MIT-BIH | 8 | 0.001 | 120 |
| ETTh1 H96 | run별 등록값 | 0.00005 | 133 |
| ETTh1 H720 | run별 등록값 | 0.00005 | 123 |
| ETTm1 H96 | run별 등록값 | 0.0001 | 538 |
| ETTm1 H720 | run별 등록값 | 0.0001 | 528 |

- 모든 run에서 `K = ceil(B/4)`, `n_models = K+1`, `steps = K × batch 수`가 맞았다.
- 84개 parameter group에서 `lr = base_lr × 0.1`과 등록 weight decay가 맞았다.
- 90개 BN 기록에서 `batches = min_seen = max_seen`이고 등록 batch 수와 같았다. F는 10개, Spikformer(DE)는 7개 module이다.
- 기록된 실제 AdamW step 범위와 누적 decay 계산도 맞았다.
- ETT F 12개 run 모두 `inner.weak_decoder.recon2.weight` 하나가 step 0이었다. 나머지 group의 실제 step 범위에는 이상이 없었다.

미갱신 tensor의 설명은 AdamW state 기록에 근거한다. 별도의 gradient trace는 **확인 못 함**이다.

## 3.3 A0 gate

`gate.val`에 기록된 두 문자열은 30개 모두 서로 같고 해당 A0 raw 값과도 같다.

| 검사 | MIT-BIH | ETT |
|---|---:|---:|
| A0 test·energy 전체 행 비교 field 수 | 33 | 20 |
| 원본 CSV와 원본 RESULT의 공통 field 수 | 25 | 19 |
| recipe 검사 key 수 | 37 | 45 |

서로 다른 검사이므로 field 수 차이는 정상이다. `swa_posthoc.py` 629–642·726–736행과도 일치한다.

**확인 못 함** — 원본 checkpoint, 원본 학습 log, 원본 `final+result.csv`, S1 raw 및 `sealed/`가 제공되지 않았다. 따라서 원본을 직접 다시 읽어 gate를 독립 실행하거나 원본 파일의 hash를 새로 계산하지는 못했다. 원래 worktree의 물리적 inode·link 상태 역시 확인 못 함이다.

# 4. driver 일탈 감사

## 4.1 06:54 STOP 원인

**설명이 맞다.**

`qa23_driver.sh` 174·195행에서 이미 `NSMT/`를 포함한 PF를 만든다. 실행 위치도 `NSMT/`다. `git ls-tree`는 기본적으로 현재 폴더를 기준으로 경로를 해석하므로 206행의 원래 명령은 `NSMT/NSMT/…`를 조회한다.

`--full-tree`를 더한 정정은 올바르다. 로컬 Git 설명서에서도 해당 동작을 확인했다.

제공된 pin 파일의 Git blob hash는 `9cf22b948d5d899d0dce1f4de3a0cbaf3c5d25cb`로 정정 항목과 일치한다.

## 4.2 외부 사본이 결과를 훼손했는가

**제공된 증거에서 결과 훼손은 발견되지 않았다.**

등록본과 사본을 직접 비교했다.

| 파일 | SHA-256 | 등록 기록 대조 |
|---|---|---|
| 등록 driver | `159750b3…ace154f` | 일치 |
| PART B 사본 | `3ea1b2c2…f4cfaa5` | 일치 |

diff는 206행의 `--full-tree` 추가 한 줄뿐이다. regular file mode 검사도 유지된다. queue가 실행하는 job은 등록 driver이고 학습, 원본 검증, 판정기 호출은 동일하다.

## 4.3 실행 순서와 공개 수준

`pool_log_status_only.txt` 101–147·207행에서 확인한 순서다.

| 시각 | 기록 |
|---|---|
| 06:53:13 | PART A 완료, S1 manifest 후보 생성 |
| 06:54:37 | PART B pin mode 검사 STOP |
| 06:55 | 정정 항목에 기재된 시각 |
| 06:56:22 | 재시도 TAG → TAG3 검사 통과 |
| 06:56:23 | precheck s3 PASS, S3 pool 시작 |
| 07:12:39 | S3 RESULT 6개, 판정 출력, ALL DONE |

첫 STOP은 S3 precheck, queue 생성, pool 실행, 판정보다 앞에 있다. 실패 시도에서 S3 START 기록은 없다. 성공한 실행의 PART A 27개와 PART B 6개 job은 기대한 명령 조합마다 START와 DONE(rc=0)이 정확히 한 번씩 있었다.

등록 254–280행과 초안 15–19행은 원인, 수정 내용, 사본 hash, 실행 명령, 일탈 사실 및 주장하는 순서를 충분히 공개했다.

다만 아래는 **확인 못 함**이다.

- `de2ca8faa`의 실제 commit 시각이 재실행보다 앞섰는지
- 실행 당시 외부 사본의 hash가 제공된 사본과 동일했는지
- TAG3 tree의 실제 file mode와 Git ancestry
- 177행에 대한 repo root 수동 재검사 결과

현재 감사 환경에서 세 commit object를 조회할 수 없었다. 따라서 “정정 commit → 실행”은 문서·pool log와 양립하지만 독립적인 Git history 검증까지 마친 사실로 쓰면 안 된다.

## 4.4 같은 원인으로 약해진 검사

177행은 P2-6에 적은 대로 약해졌다.

181·196행은 pathspec 없는 `git diff --name-status`라 같은 문제가 없다. 155·157행의 `clean`은 의도적으로 `NSMT/` 기준 경로를 사용한다. 그 범위에서는 경로 해석이 맞다.

**종합하면 driver 일탈은 공개된 절차상 예외로 수용할 수 있다.** 이번 수치의 폐기나 재실행 사유로 보지 않는다.

# 5. 초안의 수치와 해석

## 5.1 분해와 interaction

P2-2에서 제시한 MIT-BIH 결과 외에 ETT도 독립 계산했다.

| model | averaging | restart + extra training | BN recomputation | 전체 |
|---|---:|---:|---:|---:|
| F | −0.0879% | −0.3240% | +0.0439% | −0.3680% |
| Spikformer(DE) | −0.1068% | −0.1788% | +0.1155% | −0.1701% |

초안 40–43행의 분해 세 항과 부호 수는 모두 맞다. ETT는 모든 항에 같은 A0 분모를 사용했다.

interaction도 맞다.

- MIT-BIH \(d_F-d_{SF}\) = +0.081267 %p
- ETT \(100(r_F-r_{SF})\) 평균 = −0.197888%

ETT 12쌍 중 7쌍은 두 model의 K가 다르다. F에 고유한 SWA 이득을 주장하지 않은 것은 적절하다.

## 5.2 ETT cell별 결과

각 칸의 평균과 MAE가 낮아진 쌍 수다.

| model | ETTh1 H96 | ETTh1 H720 | ETTm1 H96 | ETTm1 H720 |
|---|---:|---:|---:|---:|
| F | +0.075% (1/3) | −0.038% (2/3) | −1.113% (3/3) | −0.395% (3/3) |
| Spikformer(DE) | −0.235% (3/3) | +0.012% (1/3) | −0.447% (3/3) | −0.011% (1/3) |

초안 52–53행의 수치, 부호 수, K 배열이 모두 일치한다.

F의 ETTm1 결과를 기술할 수 있다. 다만 ETTm1 H96의 −1.113%에 전체 ETT의 `better` 기준을 적용하거나 이를 별도의 성공한 screen으로 승격하면 안 된다.

## 5.3 나머지 수치

- 초안 57–58행의 interpolation endpoint 네 쌍은 모두 맞다.
- 상대 이동량의 실제 범위는 MIT-BIH 0.061194–0.070909, ETT 0.007266–0.057551이다. 초안의 반올림이 맞다.
- `firing_rate` ratio의 네 평균은 MIT-BIH F 1.000602, Spikformer(DE) 1.001371, ETT F 1.000875, Spikformer(DE) 1.001650이다. 초안의 범위가 맞다.
- `summary.md`의 단계별 시간 합계도 JSON으로 재현했다.
- 초안 70–73행의 job 수와 gate 기록은 제공된 자료와 일치한다. S1 원본의 실제 행 내용은 확인 못 함이다.

## 5.4 사전 예상 채점

| 예상 | 독립 판정 |
|---|---|
| P1 | 맞음. F MIT-BIH no clear difference, bar 미충족 |
| P2 | 맞음. F ETT no clear difference |
| P3 | 맞음. Spikformer(DE)의 두 label이 F와 같음 |
| P4 | MIT-BIH 두 model 모두 틀림. ETT 두 model 모두 맞음 |

초안 채점은 등록 145–150행과 일치한다. “절반 틀림”도 기술적으로 가능하다. 다만 사전 등록된 정식 점수 체계는 없으므로 과제별 결과를 직접 적는 편이 명확하다.

## 5.5 이미 알고 있던 1쌍

`test_summarize_qa23.py` 306행에 실제 smoke의 RESULT fixture가 있다. 등록 결과와 대조하면 `time_s`, `sha`, `dir` 이외의 field가 모두 일치한다. 알려진 1쌍이었다는 공개를 뒷받침한다.

| Spikformer(DE) ETT | R | MAE 감소 |
|---|---:|---:|
| 등록 12쌍 | −0.170127% | 8/12 |
| 알려진 1쌍 제외 | −0.166910% | 7/11 |

등록 판정에 포함하고 제외 결과를 sensitivity analysis로만 보고한 처리는 맞다. 11쌍에 새로운 판정 기준을 적용하지 않은 것도 적절하다.

다만 등록 12–20행에는 F의 축약 smoke 두 건, 첫 epoch loss 한 건, scratch seed 1의 test 열 노출 여부 불명도 공개돼 있다. 결과 항목에서도 이를 짧게 참조해야 전체가 완전히 blinded였다는 인상을 피할 수 있다.

# 6. test 처리와 다음 단계

**F stop → 추가 test 단계 없음은 등록 규칙에 맞는다.**

여기서는 다음 세 사실을 구분해야 한다.

1. `swa_posthoc.py` 593–623·726–750행은 각 arm의 test를 실제로 계산하고 프로그램이 CSV를 읽는다.
2. A0에서는 test·energy 전체 행을 원본과 자동 대조한다. screen에는 validation과 test 입력 기반 energy를 사용한다.
3. 작성자가 test 성능 값을 직접 열람하지 않았다는 진술과 현재 sealed 상태는 독립적으로 **확인 못 함**이다.

제공된 SWA raw와 JSON에는 test 성능 열이 없었다. 따라서 작성자의 비열람 진술과 모순되는 증거는 없다.

초안 22행은 다음처럼 쓰는 것이 정확하다.

> 각 arm의 test 성능은 실행 중 계산해 sealed/에 저장했다. A0의 재현성은 프로그램이 원본 전체 행과 자동 대조했다. 작성자는 해당 test 성능을 열람하지 않았으며, 판정에는 validation 지표와 등록된 inference energy만 사용했다. F가 stop이므로 추가 test 단계로 진행하지 않는다.

초안 6절에서 다른 K, lr, cyclical lr을 새 탐색으로 분류하고 validation 재사용에 따른 selection bias를 인정한 것은 적절하다. 다음 두 가지를 보강할 것을 권한다.

- ETT 12쌍은 같은 시계열과 3개 seed를 재사용한 technical screen이다. 독립 표본 12개의 significance test로 해석할 수 없다.
- 후속 탐색에서는 후보와 선택 규칙을 미리 고정하고 전체 후보를 보고한다. 기존 test set 역시 여러 번 사용했다는 한계를 유지한다. 독립적인 확인에는 미사용 평가 자료가 필요하다.

`memory score`와 `MQ-s`의 진행 상태 및 “남은 값싼 후보는 둘”이라는 비용·후보 목록의 완전성은 제공 자료에서 **확인 못 함**이다. 이번 SWA 판정과 분리해 프로젝트 현황으로 표시하는 편이 좋다.

# 7. 결과에 사용할 수 있는 문장

**권고 문장**

> 등록한 pretrained AdamW SWA recipe를 MIT-BIH VAL=1과 ETT 규칙 (b)에 적용한 validation screen에서 F와 Spikformer(DE) 모두 네 설정의 label이 no clear difference였고, 어느 설정도 improvement bar를 충족하지 못했다. 평균 inference energy ratio는 1.0009–1.0030으로 등록 상한 이내였다. 두 model 모두 stop으로 판정했으며 추가 test 단계로 진행하지 않는다.

> MIT-BIH에서는 두 model 모두 averaging 항이 세 seed에서 양수였지만 restart를 포함한 추가 학습 항이 세 seed에서 음수였다. 관측된 분해만으로 lr이나 optimizer 재시작의 개별 효과를 식별할 수 없다.

> F의 ETT validation MAE는 12쌍 중 9쌍에서 낮아졌고 평균 상대 변화는 −0.368%였다. ETTm1의 여섯 쌍에서 모두 낮아졌으나, 전체 ETT의 등록 bar에는 미달했다.

**사용하면 안 되는 문장**

- “SWA는 SNN에서 효과가 없다.”
- “SWA와 원본의 성능은 동등하다.”
- “MIT-BIH의 성능 저하는 마지막 lr보다 37배 큰 lr로 재시작했기 때문이다.”
- “SWA가 F의 ETT 성능을 유의하게 개선했다.”
- “F에 고유한 SWA 이득을 확인했다.”
- “SWA가 energy를 절감했다.”
- “test를 전혀 사용하지 않았다.”
- “test 성능에서도 이득이 없었다.”

**최종 감사 의견** — P2 사항을 정정하고 등록한 group별 보고를 보충하면 qa23/E25의 부정적 validation screen 결과로 사용할 수 있다. `stop` 판정을 유지하고 test 성능은 추가로 열람하지 않는 것이 등록 취지에 부합한다.

파일 수정 및 문서 append는 하지 않았다.