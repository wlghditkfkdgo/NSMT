# 결과 감사 X — qa17

## 먼저, 동의하지 않는 해석

**등록 판정은 맞습니다. 그러나 그 판정에서 끌어낸 기제 설명과 contribution의 범위는 줄여야 합니다.** 특히 다음 네 가지를 고치겠습니다.

| 우선순위 | 판정 | 감사 의견 |
|---|---|---|
| P1 | **틀림** | 기존 PAPER_DRAFT C1의 *linear cost in the number of tokens*는 현재 구현과 모순됩니다. (라)에서 철회해야 합니다. |
| P1 | **고쳐야 함** | “이 dataset에서 긴 과거는 쓸모가 있었지만 Neocortex 경로는 그것을 전달하지 못했다”는 두 가지 기제 결론을 포함합니다. 이번 비교는 등록된 두 학습 설정의 성능 차이까지만 확립합니다. |
| P2 | **고쳐야 함** | “손해는 prefix 내용보다 59 step을 먼저 도는 것과 함께 간다”는 탐색적 관찰로는 가치가 있지만, checkpoint 선택에 민감합니다. 아래에서 `last_mse`로 직접 확인했습니다. |
| P2 | **고쳐야 함** | contribution ③의 기존 4회 반복 대조도 마지막 membrane을 네 attention simulation step에 공유합니다. 기존 비용 차이를 **query 공유 자체의 절감 효과**로 귀속할 수 없습니다. |

반대로 **E18의 음성 결과를 약화할 이유도 없습니다.** 등록한 세 seed에서 실제 prefix를 들고 온 model은 경계에서 0으로 시작한 model과 최근 구간만 쓰는 Spikformer 대조보다 모두 나빴습니다. 마지막 epoch를 사용한 사후 점검에서도 이 두 방향은 유지됩니다.

등록 label이 가리키는 다음 단계 **(라), 주장 문장 다시 잡기**에 동의합니다. 재학습이 필요한 수치 오류나 판정 오류는 발견하지 못했습니다.

### 감사 범위

지정한 `/dev/shm/.../wt-dev13`은 현재 감사 환경에서 보이지 않았습니다. 대신 동일 저장소의 Git 객체에서 등록 tag가 가리키는 `713b3c3358ea7b74c988a23ddd0bd373f3f16600`을 직접 읽었습니다. 부모 commit은 `f8edac271`입니다. 사전 등록 항목, 판정기, config manifest 사본은 등록 commit과 byte 단위로 일치했습니다.

원시 `RESULT`를 별도 parser로 읽고 십진수를 유리수로 변환해 계산했습니다. 제공된 두 계산 script를 실행하거나 import하지 않았습니다. 파일 생성·수정, 학습, checkpoint 추론은 모두 하지 않았습니다.

이하 E18은 이번 **bounded-attention forecasting** 실험, HU는 **History Utility**, ETT는 **Electricity Transformer Temperature**, H96·H720은 각각 **forecast horizon** 96·720, P32/S32는 **patch length 32 / stride 32**입니다. LIF는 **Leaky Integrate-and-Fire**, BN은 **Batch Normalization**입니다.

F는 population LIF와 direct pre-reset membrane query를 쓰는 기준 model, D는 저장소의 spikeDE LIF 기반 Spikformer-style baseline입니다. MSE는 **Mean Squared Error**, MAE는 **Mean Absolute Error**, energy는 별도 표시가 없으면 `syn_energy_uJ`로 기록된 **estimated synaptic-operation energy**입니다.

---

## 1. 수치와 판정 검증

### 1.1 독립 재계산 — 동의

| 점검 | 감사 결과 |
|---|---:|
| 새 실험 행 | 75/75 |
| 재현 gate 행 | 4/4 |
| 등록된 저장 비교 행 | 21/21 |
| 저장 cell의 등록 내용 hash | 7/7 일치 |
| 새 실험과 gate의 manifest cell | 29/29 |
| 원시 행과 pool의 `RESULT` 문자열 | 79/79 일치 |
| 독립 재계산 비교 | 34/34 일치 |
| 숫자 | 295/295 일치 |
| 판정·채택·효율 판독 | 79/79 일치 |
| 반올림 경계 | 0 |
| 등록된 recipe failure | 0 |

숫자는 decision JSON과 절대차 \(10^{-11}\) 미만에서 모두 일치했습니다. 반올림은 비교마다 지표와 energy를 독립적으로 마지막 자리 절반씩 움직인 네 모서리, 총 136개 경우에서 직접 재판정했습니다.

### 1.2 E18 — 동의

FR은 **boundary-reset control**, P는 **memoryless control with learned absolute positions**, FC는 **content-free prefix control**, FS는 **shuffled-prefix control**, L과 LR은 각각 prefix를 읽는 **late additive fusion**과 그 경계 reset 대조입니다. M은 token마다 state를 0으로 시작하는 **memoryless control**입니다.

각 seed에서 \(r=100(\mathrm{MSE}_A/\mathrm{MSE}_B-1)\)을 계산하고 그 평균을 \(R\)로 사용했습니다.

| 비교 | seed별 r, 42 / 7 / 2026 (%) | R (%) | 낮은 seed | 판정 | energy |
|---|---|---:|---:|---|---:|
| A. D83 − D24 | −3.350 / −2.938 / −2.843 | −3.0437 | 3/3 | better | 2.4147× |
| HU. F − FR | +3.324 / +2.001 / +1.255 | +2.1934 | 0/3 | **worse** | 1.1811× |
| HU. F − P | +3.352 / +2.664 / +0.020 | +2.0119 | 0/3 | **worse** | 1.1835× |
| HU. F − FC | +1.739 / −0.933 / −0.597 | +0.0699 | 2/3 | no clear difference | 1.0322× |
| F − L | +3.821 / +0.790 / −0.373 | +1.4128 | 1/3 | no clear difference | 0.9897× |
| FC − FR | +1.558 / +2.962 / +1.862 | +2.1274 | 0/3 | **worse** | 1.1443× |
| F − D24 | +3.768 / +2.859 / +1.030 | +2.5521 | 0/3 | **worse** | 1.1786× |
| F − D83 | +7.364 / +5.972 / +3.986 | +5.7743 | 0/3 | **worse** | 0.4881× |
| L − LR | −0.966 / +1.675 / +0.752 | +0.4871 | 1/3 | no clear difference | 1.1826× |
| F − FS | +2.945 / +2.310 / −2.833 | +0.8076 | 1/3 | no clear difference | 1.0017× |

나머지 네 비교도 초안과 일치합니다.

- D83 − D24의 MSE 개선은 **0.0086957**, MAE 개선은 **0.0006227**입니다. MAE와 energy 두 조건에서 채택 기준에 미달합니다.
- F − FR은 MSE **0.0062933**, MAE **0.0049290** 악화입니다.
- F − D24는 MSE **0.0072920**, MAE **0.0054807** 악화입니다.
- E18의 14개 비교 모두 채택 기준 미달입니다.

따라서 **stage A passed / history utility failed / direct superiority not shown / order sensitivity not shown / practicality below**가 맞습니다.

등록 label의 전체 문자열도 일치합니다. 추가 seed를 실행할 조건은 성립하지 않았습니다.

### 1.3 P32 ETT — 동의, 표 한 칸 수정

효율 기준 세 조건을 각각 검사했습니다.

| 비교 | R ≤ +0.5% | r ≤ +1%인 쌍 ≥ 8 | energy ≤ 0.70× | 효율 |
|---|---:|---:|---:|---|
| C1 F32 − F8 | +0.1214% ✓ | 10/12 ✓ | 0.208084× ✓ | **met** |
| C2 D32 − D8 | +0.3306% ✓ | 7/12 ✗ | 0.201166× ✓ | **not met** |
| C3 F32 − D32 | +0.0783% ✓ | **11/12 ✓** | 1.031009× ✗ | **not met** |

세 비교의 앞쪽 model이 낮은 쌍은 각각 4/12, 6/12, 6/12입니다. 모두 `no clear difference`이고 모두 채택 기준 미달입니다.

**P3 · 고쳐야 함.** 초안 75행 C3의 `r ≤ +1 %인 쌍` 칸은 `—`가 아니라 **11/12**입니다. 등록 124행에서 C3도 효율 판정 대상입니다. JSON에도 해당 값이 있습니다.

**P2 · 고쳐야 함.** C2를 단순히 “쌍별 흩어짐 때문에 실패”라고 요약하면 중요한 구조가 빠집니다.

| 비교 | H96 평균 R | H720 평균 R | H96에서 r ≤ +1% | H720에서 r ≤ +1% |
|---|---:|---:|---:|---:|
| F32 − F8 | +0.467% | −0.224% | 5/6 | 5/6 |
| D32 − D8 | +1.361% | −0.700% | 1/6 | 6/6 |

- **F32는 H96에서 MSE와 MAE가 모두 6/6 악화**했습니다.
- F32의 가장 나쁜 개별 쌍은 ETTh2 H720 seed 2026의 **+2.7805%**입니다. 가장 나쁜 평균 cell과 다릅니다.
- D32의 허용 범위 초과 5쌍은 모두 H96입니다.
- C3도 전체 평균에서 상쇄됩니다. ETTh2에서는 F32가 6/6 높고 평균 +0.536%, ETTm2에서는 6/6 낮고 평균 −0.380%입니다. 이 dataset별 분해는 사후 관찰입니다.

고칠 문장입니다.

> “The population-LIF model met the aggregate efficiency criterion, although both MSE and MAE increased in all six horizon-96 pairs. For Spikformer(DE), all five violations of the per-pair tolerance occurred at horizon 96.”

등록 label 자체는 유지하십시오.

### 1.4 MIT-BIH — 동의

MIT-BIH는 Massachusetts Institute of Technology–Beth Israel Hospital Arrhythmia Database입니다. 여기서 VAL=1은 학습 파일에서 validation fold를 분리한 절차입니다.

`f1` 대신 마지막 epoch의 `val_f1`을 사용했습니다.

| 비교 | seed별 macro-F1 차이 (%p) | 평균 (%p) | 양수 | 판정 | energy | 채택 / 효율 |
|---|---|---:|---:|---|---:|---|
| E1 F 6−11, bias off | +0.8705 / +0.2577 / +0.7184 | +0.61553 | 3/3 | **better** | 0.53561× | pass / met |
| E2 F 6−11, bias on | +0.2179 / +0.1218 / +1.0386 | +0.45943 | 3/3 | no clear difference | 0.53504× | pass / met |
| E3 F−D, 6, bias on | −0.6653 / +0.0655 / +0.8143 | +0.07150 | 2/3 | no clear difference | 1.01110× | below / not met |
| E4 D 6−11, bias on | +0.7242 / +0.4182 / −0.0304 | +0.37067 | 2/3 | no clear difference | 0.52762× | pass / met |

초안의 조건별 평균 `val_f1` 여섯 개도 맞습니다.

E2와 E4는 채택 기준을 통과했지만 `better` 문턱에는 못 미쳤습니다. 이 구분이 정확합니다.

**P3.** E3의 십진수 정확 평균은 +0.0715 %p입니다. 예상 채점표의 +0.071은 부동소수점 표시 경계에서 생긴 차이입니다. +0.0715로 표기하면 됩니다. 판정에는 영향이 없습니다.

### 1.5 저장 비교 행 — 동의

등록 commit의 `raw.txt`에서 직접 선택했습니다. 행 번호는 해당 파일의 1부터 시작하는 번호입니다.

| 저장 suite | 선택 조건 | sha | 선택 행 |
|---|---|---|---|
| `flif-v1-ett-hdrop0.1h96` | F8, H96 | `8b386324b` | 3, 5, 8, 9, 10, 12 |
| `flif-v1-ett-hdrop0.1` | F8, H720 | `1bc86ed99` | 1, 4, 9, 10, 11, 12 |
| `flif-v1-ett-hd01-wo96` | D8, H720 | `024e4ef91` | 3, 5, 6, 10, 11, 12 |
| `flif-v1-mitbih-tok` | F 11 token, bias off, VAL=1 | `6ea4f79c1` | 21, 24, 27 |

- ETT의 F는 `rd_pop_lif_memd`, D는 `spkall_lif`입니다.
- ETTh2·ETTm2, seed 42·7·2026, bias off, 입력 96, head dropout 0.1, head weight decay 10이 일치합니다.
- 저장 ETT 행의 `patch`·`stride` 부재가 당시 runner와 model의 기본 P8/S4를 뜻하는 것도 각 학습 commit에서 확인했습니다.
- D8 H96 여섯 행은 등록대로 이번에 새로 실행한 행입니다.
- MIT-BIH 저장 행은 `rd_pop_lif_memd`, `val=1`, `pe=0`이며 별도 patch·stride·left-padding 옵션이 없습니다. 당시 기본 P32/S16입니다.
- MIT-BIH의 선택된 `val_f1`은 0.912215 / 0.916922 / 0.913096입니다.

등록된 일곱 cell의 내용 hash도 별도로 다시 계산해 모두 일치했습니다.

### 1.6 재현 gate와 실행 기록 — 대체로 동의

재현 gate에서 직접 확인한 문자열 일치 범위입니다.

| gate | 비교한 field 수 | 결과 |
|---|---:|---|
| F ETTh2 H96 | 34 | 일치 |
| F ETTh2 H720 | 34 | 일치 |
| D ETTh2 H720 | 34 | 일치 |
| MIT-BIH F 11 token | 41 | 일치 |

각 행의 field 집합이 같고, 실제로 다른 값은 `time_s`, `sha`, `dir`뿐입니다. `summarize_qa17.py:609–633`의 구현도 이 범위입니다.

초안 21행은 정확합니다. 다만 97행의 “글자 그대로 재현”은 다음처럼 한정하겠습니다.

> “For the four seed-42 reproduction runs, every recorded RESULT field matched its archived string value except for runtime, commit identifier and run directory. Checkpoint identity was not tested.”

ETTm2, 다른 seed, checkpoint tensor의 bitwise reproducibility로 확대하지 않습니다.

**P2 · 고쳐야 함 — 중간 점검 범위.**

`pool_log.txt`의 79개 `RESULT` 줄은 제공된 raw 여섯 파일과 문자열 및 중복 개수까지 일치합니다. 79개 job 모두 종료 코드 0입니다. 최종 summary도 pool 출력과 같습니다.

다만 제공된 pool log에는 수동 `--partial` 세 번의 `PARTIAL PASS` 출력이 없습니다. 완료 순서에서 다음 숫자는 재현했습니다.

| 누적 완료 행 | 완료된 cell | E18 cell |
|---:|---:|---:|
| 12 | 8 | 0 |
| 40 | 17 | 7 |
| 51 | 20 | 10 |
| 75 | 25 | 10 |

등록 219행은 조건마다 첫 run 완료 시 수동 점검을 하겠다고 적었습니다. 초안대로 세 번만 했다면 **마지막 다섯 cell은 중간 점검 없이 최종 점검으로 넘어갔습니다.** 모두 ETTh2의 P32 실험 관련 cell이며 첫 행은 각각 누적 60·62·63·64·70행에서 나옵니다.

결과를 무효화할 사유는 아니지만 실행 절차의 차이는 남기는 것이 맞습니다.

> “Three manual partial checks were reported, covering 20 of the 25 new cells by the last check. The remaining five cells were covered by the final artifact check. The supplied pool log does not contain the manual check outputs.”

또한 초안 24행의 artifact 검사는 task별로 구분하십시오. ETT에는 두 가중치와 best·last CSV 및 best epoch 대조가 있고, MIT-BIH에는 `best+model.pt`와 config 검사가 있습니다. 판정기의 `log_checks()`는 ETT에만 호출됩니다(`summarize_qa17.py:468–515`).

실제 run 폴더가 감사 환경에 없어 config와 checkpoint 파일 자체는 재검사하지 못했습니다. 최종 PASS 기록과 새 75개 run의 가중치 hash 항목 구성은 확인했습니다.

### 1.7 최근 평균 예측 붕괴 — 결과 동의, 독립 검증 설명 수정

데이터 파일의 SHA-256이 pool 기록과 일치하는 것을 확인했습니다. 추가로 ETT CSV에서 표준 분할, train-fitted standardization, 최근 96 sample의 channel별 평균을 써서 기준 예측을 직접 재계산했습니다. 학습이나 model 추론은 사용하지 않았습니다.

| dataset | horizon | 최근 평균 MSE | 최근 평균 MAE |
|---|---:|---:|---:|
| ETTh2 | 96 | 0.35298397 | 0.38721590 |
| ETTh2 | 720 | 0.45099056 | 0.46039524 |
| ETTm2 | 96 | 0.22941205 | 0.30708871 |
| ETTm2 | 720 | 0.43310350 | 0.41885187 |

등록한 여섯 자리 기준값과 일치합니다.

각 run에서 MSE와 MAE가 **각각** 기준값의 상대 오차 0.1% 이내인지 검사했습니다.

| 범위 | MSE / 기준 MSE | MAE / 기준 MAE | recipe failure |
|---|---|---|---:|
| E18 | 0.781894–0.841370 | 0.853482–0.878458 | 0/30 |
| P32 ETT, 저장 포함 | 0.761133–0.943460 | 0.818763–0.952858 | 0/48 |

**등록된 붕괴 조건에 해당하는 run은 없습니다.**

다만 **P2 · 고쳐야 함.** `recompute_qa17.py:146–151`에서 `col`은 `ER.values()`만 순회합니다. P32의 동시 문턱 검사는 이 재계산 script가 수행하지 않았습니다. `worst`는 계산 후 쓰이지 않으며 출력의 최댓값도 E18만 대상으로 합니다.

원 판정기는 P32 저장 행까지 검사합니다(`summarize_qa17.py:795,816–821`). 이번 감사에서도 48행을 별도로 확인했습니다.

초안 124행 수정안입니다.

> “The independent recomputation matched all 34 comparisons, 295 numerical entries and 79 decision readings. Its separate collapse check covered E18. Audit X independently checked all 30 E18 runs and all 48 ETT tokenization runs, including archived controls, and found no registered collapse.”

반올림도 사용자 재계산 script는 JSON의 `stable`을 확인하는 방식입니다. 이번 감사에서는 네 모서리를 독립적으로 다시 계산했습니다.

---

## 2. 0절 나쁜 소식의 순서와 크기

### 2.1 “Neocortex state로 prefix를 들고 오는 것은 읽지 않는 것보다 나빴다”

**동의. P2 범위 한정.**

F − FR은 이번 실험에서 가장 직접적인 비교입니다. 세 seed 모두 MSE와 MAE가 악화했고, 평균 상대 MSE는 +2.1934%입니다. 등록된 `worse` 판정에 충분합니다.

다만 FR은 prefix를 실제로 처리한 뒤 state만 지우는 구현이 아닙니다. 처음부터 prefix 계산을 건너뛰고 최근 24 step을 0 state에서 시작합니다. 두 조건은 따로 학습합니다.

권장 문장입니다.

> “On ETTh2 at horizon 96, the prefix-carrying model had higher test MSE than the separately trained boundary-reset control in all three seeds, with a mean paired increase of 2.19%.”

이 문장은 충분히 강합니다. 일반적인 neuronal memory의 유해성을 주장하거나 동일 checkpoint에서 state만 지우면 개선된다는 뜻으로 확장하지 않습니다.

### 2.2 “F는 평범한 Spikformer(DE)보다도 뚜렷하게 나쁘다”

**등록 판정에는 동의. P2 표현 수정.**

+2.5521%, 0/3은 명확하게 `worse`입니다. 다만 “평범한”은 제거하십시오. D24는 이번 E18용 전처리, 입력 창, relative position bias, 학습 recipe를 적용한 구체적인 baseline입니다. 이 비교는 등록된 보고 비교라는 점도 표시해야 합니다.

> “In the preregistered secondary comparison, F had higher test MSE than the recent-only Spikformer(DE) baseline in all three seeds, with a mean paired increase of 2.55%.”

여기에 FR − D24 +0.349%, `no clear difference`를 바로 이어 쓰는 것이 좋습니다. F의 악화가 Neocortex를 가진 모든 모델에서 동일하게 관찰된 것처럼 읽히는 것을 막아 줍니다.

### 2.3 빠진 나쁜 소식

**① P2 — F가 late fusion을 이기지 못한 사실을 0절에 올리십시오.**

직접 query 위치가 novelty 후보의 핵심이었습니다. F − L의 평균은 오히려 +1.413%이고 F가 낮은 seed는 하나입니다. 등록 문턱상 `worse`도 아니지만 명백히 direct superiority의 근거를 주지 못했습니다.

**② P2 — F − FC의 MAE도 적으십시오.**

F − FC는 MSE에서 +0.070%이지만 MAE는 F가 평균 **0.002058 높습니다.** 실제 prefix를 넣었을 때 두 오차 지표가 모두 사실상 같았다는 인상을 주면 안 됩니다.

**③ P2 — F의 비용 증가를 음성 결과와 같이 보고하십시오.**

F/FR은 synaptic-operation estimate 1.181배, 보조적인 `total_direct_uJ` 비율 1.390배, `time_s` 평균비 2.299배입니다. 아래에서 설명하듯 두 번째 추정치에도 현재 구현의 재합산 비용은 완전히 들어 있지 않습니다.

**④ P2 — ETT H96의 일관된 손해와 MIT-BIH의 비교 대상 한계를 앞부분에 넣으십시오.**

P32 F의 H96 6/6 악화와 MIT-BIH E3의 F − D +0.0715 %p, `no clear difference`가 중요합니다. 두 효율 결과의 novelty 해석을 바로 제한합니다.

**⑤ P2 — checkpoint 선택 민감도입니다.** 다음 절에서 별도로 설명합니다.

### 2.4 권장 순서

0절은 다음 순서가 더 적절합니다.

1. HU 실패와 F − FR, F − P의 반대 방향.
2. D83 − D24 통과와 그 채택 실패 및 checkpoint 민감도.
3. F − D24, F − D83 악화와 F − L 우위 미확인.
4. FC − FR 악화 및 해석의 불확실성.
5. P32의 H96 손해와 MIT-BIH의 validation 한계·test 열람 사실.
6. 예상 채점 실패.

예상 실패가 연구의 주요 음성 결과보다 앞설 필요는 없습니다.

---

## 3. 8절 해석과 탐색 읽기

### 3.1 Stage A의 의미 — P1 고쳐야 함

초안 9행의 다음 해석은 강합니다.

> “이 dataset · 설정에서 긴 과거는 쓸모가 있었지만 우리 Neocortex 경로는 그것을 전달하지 못했다.”

D83에서는 prefix에 접근할 수 있게 된 것 외에도 다음이 달라집니다.

- encoding과 attention 내부 BN이 보는 token 집합
- softmax가 없는 attention의 합산 길이
- relative position table의 parameter 944개 증가
- prefix 경계의 실제 sample 간격과 relative index 간격
- validation에서 선택된 학습 시점

A가 확립한 것은 **등록한 Spikformer 설정에서 83-token 조건의 선택된 checkpoint가 더 낮은 test MSE를 냈다**는 것입니다.

또한 HU 실패는 state가 prefix 정보를 운반하지 못했다는 직접 증거를 제공하지 않습니다. 정보를 운반하면서도 예측에 불리하게 사용할 가능성이 남습니다.

교체 문장입니다.

> “The registered 83-token Spikformer(DE) configuration achieved lower test MSE than its 24-token counterpart. Under bounded attention, carrying the prefix through the Neocortex state failed the history-utility criterion and increased error relative to the boundary-reset control. Whether useful prefix information was retained in the state remains unresolved.”

초안 129–130행은 9행보다 이미 이 범위에 가깝습니다.

### 3.2 Best epoch — P2 고쳐야 함, 중요한 추가 관찰

**여기가 이번 추가 감사에서 가장 중요한 발견입니다.**

등록된 주 지표를 그대로 유지하고, 원시 행에 이미 있는 `last_mse`를 사용해 사후 민감도만 계산했습니다.

| 비교 | 등록된 validation-best test R | 마지막 epoch test R | 마지막 epoch에서 앞쪽이 낮은 seed |
|---|---:|---:|---:|
| D83 − D24 | −3.044% | **+0.504%** | 1/3 |
| F − FR | +2.193% | **+3.677%** | 0/3 |
| F − P | +2.012% | **+3.225%** | 0/3 |
| F − FC | +0.070% | **+2.854%** | 0/3 |
| FC − FR | +2.127% | **+0.813%** | 1/3 |
| F − L | +1.413% | +1.778% | 0/3 |
| L − LR | +0.487% | +1.672% | 0/3 |
| F − D24 | +2.552% | **+4.855%** | 0/3 |
| F − D83 | +5.774% | +4.332% | 0/3 |

추가로 D83의 `val_loss_best` 평균은 **0.313312**, D24는 **0.310285**입니다. D83의 validation loss가 세 seed 모두 더 높고 상대 평균 +0.976%입니다.

`classification/train_forecast.py:168–183,297–368`에서 확인한 선택 절차는 다음과 같습니다.

- validation loss는 batch별 L1 loss의 평균입니다.
- epoch당 네 번 평가합니다.
- 30개 중 **19개는 epoch 중간 checkpoint**가 선택됐습니다.
- D83을 제외하면 최선의 epoch index는 1–5, 실제 종료는 12–16 epoch입니다.
- D83은 각각 5–7과 16–18입니다.

따라서 다음 세 가지를 분리해야 합니다.

1. **등록 판정은 유지합니다.** Stage A는 여전히 통과입니다.
2. **Stage A의 효과와 FC 해석은 checkpoint 선택에 민감합니다.**
3. **F − FR, F − P, F − D24의 불리한 방향은 마지막 epoch에서도 유지됩니다.**

마지막 epoch 역시 조건마다 학습량이 다릅니다. 이 사후 비교로 선택 편향이나 과적합의 원인이 확립되지는 않습니다.

권장 문장입니다.

> “The longer-input advantage was sensitive to checkpoint choice. Its mean paired test-MSE change was −3.04% at the validation-selected checkpoints and +0.50% at the final epochs. The adverse comparisons against boundary reset, learned positions and recent-only Spikformer persisted at the final epochs. This post hoc analysis uses different stopping times across conditions.”

### 3.3 FC − FR 해석 — 관찰에는 동의, 기제 귀속은 고쳐야 함

FC − FR +2.127%는 가치 있는 결과입니다. 실제 prefix 내용이 없어도 관찰된 악화라는 점에서 **실제 과거 내용의 존재가 해당 악화의 필요조건이라는 설명을 약화**합니다.

그러나 다음 단계까지는 갈 수 없습니다.

- 실제 prefix 내용의 기여가 0이다.
- 손해의 대부분이 59 step의 계산에서 비롯된다.
- 특정 membrane charging이나 spike mechanism이 원인이다.

특히 앞의 `last_mse` 비교에서 FC − FR과 F − FC의 상대적 크기가 달라집니다.

대안 설명별 판정은 다음과 같습니다.

| 대안 설명 | 판정 | 이유 |
|---|---|---|
| TailStatBN의 최근 구간 통계와 prefix 분포 차이 | **유효한 후보** | 학습 중 prefix에도 최근 구간 통계를 적용합니다. 깊은 층의 최근 state에는 prefix의 간접 영향이 남습니다. |
| neuron이 83 step용으로 생성됨 | **틀림** | F·FC·FR이 모두 83 step용으로 생성됩니다. 실제 실행 길이가 다릅니다. |
| 학습 시간이 더 김 | **표현 수정** | `time_s`는 실행 경과시간입니다. 같은 수의 update가 더 오래 걸리는 현상 자체는 정확도 악화의 기제가 아닙니다. |
| early stopping 및 선택 변동 | **유효한 후보** | 실제 `last_mse` 민감도가 확인됩니다. |
| 정규화 뒤 0이 최근 평균 상수가 됨 | **유효한 후보** | 실제 prefix와 입력 분포가 다릅니다. BN 이후 전류와 경계 state가 모두 0이라는 보장도 없습니다. |
| 경계의 branch·soma state와 역전파 경로 | **유효한 후보** | 59 step을 진행하면 state 및 gradient 경로가 달라집니다. |
| 관련 없는 실제 prefix와의 비교 부재 | **중요한 한계** | 실제 입력 분포를 유지하면서 시간적 관련성만 끊은 비교가 없습니다. |

코드 근거는 등록 commit의 `train_forecast.py:234–248`, `forecast_wrap.py:142–174`, `model.py:541–568,866–879,1643–1660`입니다.

FC는 학습부터 같은 상수 prefix를 사용합니다. 따라서 **실제 prefix에 비해 인위적인 분포**라는 표현은 가능하지만, FC model이 학습 때 보지 않은 입력을 시험 때 받았다는 의미의 distribution shift로 쓰면 부정확합니다.

초안 11·139행 교체안입니다.

> “At the validation-selected checkpoints, both real and zero-valued prefixes yielded higher test MSE than starting the recent window from zero state. The real-versus-zero comparison was inconclusive. This pattern is consistent with an adverse effect of prefix processing, although separate training, boundary-state dynamics, normalization and checkpoint selection prevent attribution to a specific mechanism.”

### 3.4 Late fusion — 동의, P2 범위 한정

F − FR +2.193%와 L − LR +0.487%를 나란히 보는 일은 사전 등록 110행에 명시되어 있습니다. 두 비교의 숫자를 나란히 보고하는 것 자체는 등록 밖 분석이 아닙니다. 그 차이를 기제로 해석하는 부분이 탐색입니다.

사후 기술량으로 두 상대 변화량의 차이를 계산하면 다음과 같습니다.

| seed | (F − FR) − (L − LR), %p |
|---|---:|
| 42 | +4.290 |
| 7 | +0.326 |
| 2026 | +0.502 |
| 평균 | +1.706 |

세 seed 모두 같은 방향이라는 점은 흥미롭습니다. 평균 크기는 seed 42의 영향을 크게 받습니다.

다만 하위 비교 하나가 `worse`이고 다른 하나가 `no clear difference`라는 사실만으로 interaction이 성립하지 않습니다. L의 MAE도 LR보다 세 seed 모두 높습니다.

> “The estimated prefix-associated increase in MSE was smaller with late additive fusion (+0.49%) than with direct membrane querying (+2.19%). No interaction test was preregistered or conducted.”

이 문장까지는 사용 가능합니다.

다음은 사용하면 안 됩니다.

> “Late fusion protects the model against harmful prefix memory.”

또한 L은 BN parameter가 128개 더 많고, 별도로 학습한 특정 output-projection 결합 방식입니다. 일반적인 late fusion 전체로 확대하지 않습니다.

### 3.5 `rho_neo` — 정의는 동의, 해석은 수정

초안 50행에서 F·L·FC·FS가 prefix 59 step을 포함한다고 밝힌 것은 좋습니다. 그러나 66·139행의 추론은 보강해야 합니다.

`classification/energy.py:97–106,129–157`에서 `rho_neo`는 해당 경로의 전체 layer와 step에 걸친 **출력 원소 수 가중 평균 발화율**입니다.

FC의 경우

\[
\rho_{\mathrm{FC}}
=\frac{59\rho_{\mathrm{prefix}}+24\rho_{\mathrm{recent}}}{83}.
\]

따라서 FC의 최근 발화율이 FR과 같다고 가정하지 않아도 비음수성으로부터

\[
0\leq \rho_{\mathrm{prefix}}
\leq\frac{83}{59}\times0.0061077
\approx0.00859.
\]

**FC의 prefix 평균 발화율은 약 0.86% 이하**라고 말할 수 있습니다. 낮은 발화율이라는 관찰에는 근거가 있습니다.

그러나 FR의 발화율에 24/83을 곱한 값과 가깝다는 사실에서 FC의 최근 발화율과 prefix 발화율을 각각 알아낼 수는 없습니다. 연속값 membrane과 branch state의 변화도 이 지표에 직접 나타나지 않습니다.

> “The reported Neocortex firing rate averages all recorded layers and executed steps. In the zero-prefix model, the aggregate rate implies an upper bound of approximately 0.86% on mean prefix firing. Prefix and recent-window activity were not measured separately.”

“발화량만으로는 설명되지 않는다”는 다음 정도가 적절합니다.

> “A high aggregate firing rate was not required for the observed degradation. The contribution of spike timing and membrane dynamics remains unresolved.”

### 3.6 ‘말하지 않는 것’에 추가할 항목

초안의 기존 목록은 유지하고 다음을 더하십시오.

- “The advantage of longer input establishes the causal value of prefix content.”
- “The prefix state was lost before reaching the query.”
- “The history-utility failure proves that the state encodes only position.”
- “Late fusion is more robust to prefix memory.”
- “Order sensitivity was absent.”
- “The model achieves useful history aggregation.”
- “Holding attention length fixed holds total computation fixed.”
- “Meeting the efficiency criterion establishes equivalent accuracy.”

특히 등록 label의 *history aggregation at most*는 주장 가능한 상한입니다. 이번에는 HU 자체가 실패했으므로 유용한 aggregation을 보여 주었다고 쓰면 안 됩니다.

---

## 4. Contribution에 주는 뜻

### 4.1 세 축에 대한 재판정

이전 S 답의 세 축은 하나의 구조를 설명하는 방식으로 유지할 수 있습니다. 독립적으로 강한 novelty 세 개가 생겼다고 보기는 더 어려워졌습니다.

| 축 | qa17 이후 판정 |
|---|---|
| ① Direct pre-reset membrane-state querying | **구조적 특징 유지.** 다른 readout이나 late fusion보다 우수하다는 근거 없음. |
| ② Intrinsic within-window history representation | **표현과 계산 경로의 근거 유지.** attention 창 밖의 과거를 유용하게 전달한다는 주장은 이번에 명시적으로 실패. |
| ③ Decoupling sequence integration from repeated spike simulation | **구조와 특정 반복 대조 대비 비용 결과 유지.** 공유 자체의 인과적 절감 효과, 일반적인 효율 우위는 미확립. |

이전 실험의 중요한 근거도 다시 확인했습니다.

- qa13의 동일 query 경로 readout 비교에서 spike·post-reset이 pre-reset보다 뚜렷하게 나쁘다는 근거가 없습니다.
- qa15의 11-token MIT-BIH 5-seed 실험에서 bias off인 F의 독립 4회 반복 대조 대비 차이는 **+0.54944 %p**, energy는 **19.947% 낮음**입니다.
- bias on에서는 **−0.10382 %p**, energy는 **21.122% 낮음**입니다. 정확도 우위는 확인되지 않았습니다.
- qa16의 F − L은 bias off/on 각각 **+0.04424 / −0.10660 %p**, F − P는 **−0.25242 / −0.27008 %p**입니다.
- qa17에서는 제한된 attention에 prefix state를 추가한 F가 FR보다 worse입니다.

qa15·qa16의 위 수치는 저장 raw에서도 다시 계산했습니다.

**중요한 추가 제한**이 있습니다. `classification/model.py:1198–1201,1582–1591`과 `layers.py:264–269`를 함께 보면 기존 독립 반복 대조는 token마다 0 state에서 네 번 진행한 뒤 마지막 membrane을 query로 꺼내고, 그 query를 동일하게 네 attention step에 공유합니다.

따라서 F와 반복 대조 사이에는 **token 간 state 전달 여부와 Neocortex의 반복 계산 횟수**가 함께 달라집니다. query 공유 자체는 양쪽에 존재합니다.

이 점은 contribution ③의 해석에 반드시 들어가야 합니다.

### 4.2 (a) 현재 가장 강하게 쓸 수 있는 contribution 문장

아래 네 문장을 권합니다.

> We introduce a dual-path spiking architecture that updates a population of leaky integrate-and-fire neurons once per token and directly uses the batch-normalized pre-reset soma potentials as queries shared across four attention simulation steps.
>
> Linear probes recover earlier tokens from frozen neuronal states before task training, and interventions in trained models demonstrate a computational route from earlier inputs to predictions through later membrane queries.
>
> On 11-token MIT-BIH, direct querying showed no clear accuracy advantage over late additive fusion or a memoryless learned-position control in either positional-bias setting, while carrying prefix state on ETTh2 at horizon 96 increased test MSE by an average of 2.19% relative to boundary reset across three paired seeds.
>
> Against the tested independent four-repeat control on 11-token MIT-BIH, estimated synaptic-operation energy was 19.95% lower without relative position bias and 21.12% lower with it, with a clear macro-F1 gain confined to the bias-free setting (+0.549 percentage points).

이 구성의 핵심은 **history representation, computational influence, incremental predictive utility를 실제 대조로 구분한 것**입니다.

12-15 사용자의 novelty 우려는 여전히 유효합니다. E18은 그 우려를 해소하지 못했습니다. 지금 가장 방어 가능한 논문은 구체적인 architecture와 그 작동 범위를 실험적으로 밝힌 논문입니다. 유용한 장기 기억 문제를 해결했다는 논문으로 쓰기는 어렵습니다.

### 4.3 (b) 이제 쓰면 안 되는 문장

다음은 제한을 붙이더라도 현재 중심 주장으로 사용하지 않겠습니다.

- “Neuronal state extends the effective attention context beyond the attention window and improves forecasting.”
- “Direct pre-reset membrane querying is superior to late additive fusion.”
- “Content-dependent history improves accuracy beyond learned positional information.”
- “Intrinsic neuronal dynamics replace positional encoding.”
- “The pre-reset membrane is the optimal readout for spiking attention.”
- “The model provides long-range memory at linear computational cost.”
- “Sharing the membrane query accounts for the observed energy savings.”
- “Our architecture preserves accuracy while reducing energy across tasks.”
- “Non-overlapping patches demonstrate the efficiency of neuronal memory.”

반대 방향의 과장도 피해야 합니다.

> “E18 proves that neuronal state cannot represent useful history.”

이 문장 역시 성립하지 않습니다.

### 4.4 (c) PAPER_DRAFT의 C1·C5·C6 교체안

등록 commit의 PAPER_DRAFT v0.3.29를 기준으로 보았습니다. 문서 자체의 규칙에 맞춰 본문 교체안에서는 구체적 실험 수치를 빼고 수치 등록부를 참조하도록 권합니다.

#### C1. Time-as-token spiking memory — P1 수정

현재 117행의 *at a cost linear in the number of tokens*는 삭제해야 합니다.

`layers.py:662–674`에서 `pop_lif`는 `PopulationFLIF`의 \(\alpha=1\) 경로입니다. `neurons.py:525–537`에서는 과거 증분을 다시 합산합니다. 수학적으로 Euler LIF와 대응하더라도 현재 구현의 과거 합산 항 수는 \(T(T-1)/2\)입니다.

24 step에서 276항, 83 step에서 3,403항입니다.

`without positional encoding`도 bias를 끈 설정에 한정해야 합니다. E18은 relative position bias를 켰습니다.

**제목 권고 — Token-stepped neuronal history representation**

> “A token-stepped population of spiking neurons maintains a within-window state from which earlier inputs are linearly decodable. Interventions establish that this state can influence later queries and predictions. The registered bounded-attention experiment did not establish predictive utility for history outside the attention window.”

근거는 기존 N22·N42·N48·N57·N58과 예정된 N59입니다.

상태는 `partial` 유지가 가능합니다. 다만 상태 설명에는 **within-window representation supported / incremental accuracy benefit not established / bounded-attention history utility failed**를 구분해서 적는 편이 맞습니다.

#### C5. Pre-reset membrane query — P2 수정

현재 241행의 구조 설명은 유지할 가치가 있습니다. 구 설정의 projected spike query 대비 비용 차이는 보조 근거로 내리고, 동일 경로 readout 비교와 late fusion 비교를 중심에 두겠습니다.

> “The final population-LIF layer supplies its pre-reset soma potential to spiking attention through batch normalization alone, without a separate query projection or query neuron. The tested readout alternatives and late additive fusion comparisons did not establish an accuracy advantage for the direct pre-reset interface.”

N50·N58과 E18의 F − L을 포함하십시오.

**초안 158행의 갱신 목록에 C5 근거 갱신이 빠져 있습니다.** E18이 C1과 C5 양쪽에 등록되어 있으므로 C5에도 N59를 연결해야 합니다.

#### C6. Efficiency with task generality — P2 수정

현재 263행의 SpikF 비교는 보조 결과로 유지할 수 있습니다. contribution의 중심은 더 구체적인 계산 구조와 동일 계열 대조 비교로 이동하는 것이 좋습니다.

**제목 권고 — Sequence integration and repeated spike simulation**

> “The architecture separates token-wise neuronal integration from repeated spiking attention and reuses the resulting membrane-derived queries across simulation steps. Relative to the tested independent-repetition design, it reduced estimated synaptic-operation energy in both positional-bias settings. The corresponding accuracy advantage was established only in the bias-free setting.”

별도의 한계 문장입니다.

> “The repetition control also shares its final query across attention steps, so the comparison does not isolate the effect of query reuse.”

P32 결과는 예정된 N60에 보조 근거로 연결하십시오. SpikF와의 약 2% 비용 비교는 원래의 출처·checkpoint 재사용·decoder 차이 등 한계를 유지해야 합니다. Anomaly detection에서 구조적 정확도 우위가 확인되지 않은 사실도 그대로 남겨야 합니다.

### 4.5 P32와 MIT-BIH가 효율 축에 더하는 것

**P2 · 효율 결과 자체에는 동의. 귀속 범위는 축소.**

| 항목 | ETT P32/S32 | MIT-BIH 6 token |
|---|---|---|
| 지지하는 것 | 네 dataset–horizon cell을 합친 F의 운영 효율 기준 충족 | 한 validation fold에서 token 수를 줄인 설정의 유망한 정확도·비용 조합 |
| 비용 | F32/F8 0.208× | F 6/11 bias off 0.536×, on 0.535× |
| 함께 달라진 것 | patch, stride, overlap, embedding, flat head, 실제 시간 기준의 neuron 진행 | stride, overlap, token 수, bias on에서 relative table 크기 |
| head | 작아짐 | 분류 head 용량 유지 |
| padding | 네 번째 token 전체가 마지막 sample 복제 | 두 설정 모두 마지막 창의 5 sample 복제 |
| 핵심 제한 | H96 6/6 악화, H720의 큰 energy 가중 | validation fold 하나, test 입력 energy, test F1 열람 |
| 구조 특이성 | D도 0.201× | D도 0.528× |

ETT의 flat head는 ETTh2 H96에서 147,456 → 24,576 parameter입니다. token 수와 같이 1/6로 줄어듭니다. 또한 F8의 전체 synaptic energy 합 중 H720 몫이 약 **79.15%**라서 0.208배는 horizon별 비용비의 산술평균과 다릅니다.

MIT-BIH의 결과는 head 용량 축소가 없이도 얻은 결과라는 점에서 ETT와 구분할 가치가 있습니다. 다만 같은 여섯 token에서 F의 D 대비 energy는 1.011배이고 정확도 우위도 확인되지 않았습니다.

**따라서 두 결과는 효율적인 tokenization의 근거를 추가합니다. Neocortex 고유의 비용 우위나 history의 효용을 추가하지 않습니다.**

권장 문장입니다.

> “Coarser tokenization substantially reduced estimated synaptic-operation energy under the tested forecasting and classification configurations. The reduction also occurred in the Spikformer baseline, and the forecasting comparison additionally changed the capacity of the flattened prediction head.”

---

## 5. 6절 사전 예상 채점

**동의. 유리하게 채점한 항목은 발견하지 못했습니다.**

사전 등록 147–173행의 구간과 채점 단위를 사용해 다시 계산했습니다.

| 채점 단위 | 독립 채점 | 틀린 항목 |
|---|---:|---|
| 평균 구간 | **7/14** | F−FR, F−P, F−L, F−M, E1, E2, E4 |
| seed 방향 | **10/13** | F−FR, E1, E2 |
| 비교 판정 | **10/14** | F−FR, F−P, C2, E1 |
| 전체 label | **2/4** | L3, L4 |
| 보류 | 0 | — |

개별 쟁점도 확인했습니다.

- **F − M 방향 제외 — 동의.** 등록 153·168행에서 명시적으로 예상하지 않았습니다. 실제 방향 1/3을 참고로 적어도 되지만 분모에 넣으면 안 됩니다.
- **L3 묶음 채점 — 동의.** F의 효율 예상은 맞고 D는 틀렸으므로 전체 ✗입니다.
- **L4 묶음 채점 — 동의.** bias off는 `better`가 우선되어 예상한 전체 label과 다릅니다. bias on만 맞으므로 전체 ✗입니다.
- **E1 판정 ✗ — 동의.** 효율은 맞아도 `no clear difference` 예상이 틀렸습니다.
- **E4 판정 ✓ — 동의.** 효율을 예상한 비교는 C1·C2·E1·E2뿐입니다.
- **F − P 방향 ✓ — 동의.** 예상 범위 0–2/3에 실제 0/3이 포함됩니다.

L1·L2의 전체 문자열도 등록 문구와 일치합니다.

**P3 권고.** 표에서 `ncd`를 처음 쓸 때 `no clear difference`로 풀어 주십시오. F − M의 실제 방향 칸도 `1/3, unscored`라고 쓰면 제외 이유가 더 투명합니다.

채점이 정확하다는 것과 예상 능력이 높다는 것은 구분해야 합니다. 평균 구간은 50% 적중했고, 0–2/3 같은 방향 예상은 상당히 넓습니다. 사전 예상이 맹검이 아니었다는 기록도 유지하십시오.

---

## 6. 9절 한계와 10절 다음 제안

### 6.1 추가할 한계

사전 등록 8절을 포괄 참조한 것은 적절합니다. 다만 아래 항목은 결과 해석에 직접 영향을 주므로 결과 기록에도 명시하기를 권합니다.

| 우선순위 | 추가할 한계 |
|---|---|
| P2 | Stage A와 FC 관련 비교의 checkpoint 선택 민감도. Validation L1과 test MSE의 방향 차이. |
| P2 | HU의 세 비교는 F를 공유하므로 독립적인 증거 세 개로 세지 않음. |
| P2 | 세 seed는 고정 split에서의 학습 난수 변동만 반영. 다중 비교 보정 없음. 운영 문턱은 통계적 유의성 검정이 아님. |
| P2 | P에는 현재 token 내용이 있고 attention은 최근 24 token 전체에 접근함. Position-only라는 이름이 model 전체의 content 제거를 뜻하지 않음. |
| P2 | M·P에서 Neocortex 발화율이 약 0.0001까지 낮아짐. History 전달과 활성 동역학의 차이가 함께 있음. |
| P2 | ETT의 사전 smoke test 점수와 과거 test 기반 head dropout 선택 이력. 비맹검 범위가 MIT-BIH에만 한정되지 않음. |
| P2 | MIT-BIH는 고정된 행 단위 stratified fold 하나. 환자·record 단위 일반화의 검증은 아님. |
| P2 | Syops에 attention 행렬 연산, population 경로의 과거 증분 재합산, late fusion의 추가 덧셈 등이 빠짐. |
| P2 | P32에서 H96의 손해와 H720의 비용 가중, 저장 비교 행 일부의 다른 commit 및 제한된 gate 범위. |
| P3 | 수동 partial 점검은 새 cell 25개 중 20개까지였다는 점. |

초안 146행의 “학습 시간이 FR의 1.7–2.3배”는 다음으로 교체하십시오.

> “Mean end-to-end run times for the prefix-processing conditions ranged from 1.71 to 2.30 times that of FR. These measurements include training and evaluation under varying GPU contention and do not establish inference latency.”

`run_ett_dual.sh:317–337`의 시간 측정 범위에 맞습니다.

또한 `total_direct_uJ`도 실제 전체 비용이라고 부르지 마십시오. `energy.py:137–140`에서 population LIF를 Euler branch 비용으로 계산하여 구현의 과거 증분 재합산을 반영하지 않습니다.

### 6.2 MIT-BIH test 열람 사실의 표현

**동의하되 P2 보강.**

초안이 test `f1` 열을 보았다고 공개한 것은 적절합니다.

다만 `summarize_qa17.py`의 행 유효성 검사는 `f1`의 범위도 검사하고 재현 gate 역시 해당 field를 비교합니다. 따라서 “test F1은 어디에도 쓰지 않았다”보다는 비교와 선택에 쓰이지 않았다는 범위를 정확히 적어야 합니다.

> “The comparative accuracy decisions used last-epoch validation macro-F1. Test-file classification scores were visible during result inspection and were excluded from the comparative decision rules. Test inputs were used for the registered synaptic-energy estimates. Any subsequent full-training evaluation is therefore non-blind.”

기존 VAL=0 절차 자체도 `train.py:239–241,278–279`에서 test file을 epoch별 평가에 사용합니다. 이후 다섯 seed의 결과를 **fresh held-out confirmation**이라고 부르면 안 됩니다.

### 6.3 다음 단계별 판정

| 제안 | 판정 | 감사 의견 |
|---|---|---|
| (라) 주장 문장 다시 잡기 | **동의** | 가장 먼저 할 일입니다. |
| MIT-BIH VAL=0 5 seed 확인 | **동의** | E1·E2 모두 등록 label이 가리키는 후속 절차입니다. 별도 등록, 사용자 결정, 비맹검 명시가 필요합니다. |
| ETT P32/S32를 효율 설정 후보로 유지 | **동의** | F에 한정한 후보입니다. 기준 설정 자동 교체나 정확도 개선 주장은 부적절합니다. |
| E18 seed 123·1024 추가 안 함 | **동의** | A와 HU의 동시 통과 조건이 성립하지 않았습니다. |
| E18 실패 뒤 task를 한 번 더 교체하지 않음 | **동의** | 등록 규칙과 사용자의 순서에 정확히 부합합니다. |
| ③의 4배 반복 대조를 사용자 결정 대기로 표시 | **고쳐야 함 P2** | 기존 token별 독립 4회 반복 대조는 이미 qa13·qa15에서 수행했습니다. 추가 대조가 별개라면 무엇을 분리할지 명시해야 합니다. |

특히 마지막 항목은 다음처럼 쓰겠습니다.

> “The independent four-repeat control has already been evaluated. A further experiment isolating query reuse from token-wise recurrence has not been registered or run.”

후속 MIT-BIH 확인은 E1의 성공만 선택적으로 강조하지 않고 bias off/on 두 비교 모두를 유지하는 편이 등록 취지에 맞습니다. 이번 결과만으로 이미 통과한 확증 실험처럼 기록해서는 안 됩니다.

ETT의 P32 설정은 **efficiency-oriented configuration candidate**로 남겨 두십시오. 기준 model의 교체는 PAPER_DRAFT의 기존 근거 등급과 비교 가능성까지 바꾸는 결정입니다.

### 6.4 Task 교체를 다시 시도해야 하는가

**아닙니다.**

사전 등록 44·118·122행과 qa16 후속 결정은 일관됩니다.

- (가)는 qa16에서 완료했습니다.
- task 교체의 좁은 첫 관문은 E18으로 수행했습니다.
- A는 통과했지만 HU는 실패했습니다.
- 다음은 (라)입니다.

이번 결과가 모든 dataset에서 memory contribution이 불가능하다고 증명하지는 않습니다. 그렇더라도 현재 주장을 살리기 위해 dataset·prefix 길이·bias를 바꾸어 계속 탐색할 근거는 등록 규칙 안에 없습니다.

---

## 7. 최종 권고

결과 기록에서 가장 중요한 한 문장을 다음으로 권합니다.

> **“The architecture provides a direct interface between token-stepped neuronal state and spiking attention, with demonstrable history representation and comparator-specific computational savings. The registered experiments did not establish a predictive advantage over learned-position or late-fusion controls, and carrying additional history beyond the attention window increased forecasting error relative to boundary reset in the tested setting.”**

이번 실험의 학술적 가치는 HU 실패를 분명하게 기록하는 데에도 있습니다. 과거가 state에 담기는 현상, 그 state가 prediction에 영향을 주는 현상, 그 영향이 재학습한 대조보다 정확도를 개선하는 현상을 기존 실험보다 명확하게 구분할 수 있게 됐습니다.

실험 결과와 등록 label은 유지하십시오. 기제 해석, checkpoint 민감도, 독립 검증 범위, contribution 문장을 고치면 됩니다. 실제 artifact의 재검사와 초안에 적힌 `--no-artifacts` 재실행 자체는 이번 감사에서 수행하지 않았습니다.

**전체 판정 — 고친 뒤 사용**