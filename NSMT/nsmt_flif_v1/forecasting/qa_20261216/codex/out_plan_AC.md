# 종합 판정 — **고친 뒤 승인**

**P1 5건 · P2 8건 · P3 4건**

실험 구성은 유지할 만합니다. **120 PS + 24 SY + 3 gate의 규모와 step loss 구현에는 학습을 막을 설계 결함이 없습니다.** 다만 판정기의 recipe 실패 처리, 반올림 보류, 후속 실험의 발동 조건, 예상 채점 규칙, 원정밀도 결과 보존은 학습 전에 고쳐야 합니다.

기준 commit `9565bfd18`과 AC 사본을 대조했습니다. 아래에서 `초안`은 `prereg_draft_qa18.md`, `예상`은 `predictions_qa18_1545.md`, `판정기`는 `summarize_qa18.py`, `시험`은 `test_summarize_qa18.py`를 뜻합니다. 기준 코드의 행 번호는 `git show 9565bfd18:<path>` 기준입니다.

---

# 1. P1 — 학습 전에 반드시 고칠 것

## 1. [P1] MEAN0 실패가 영향을 받는 비교에 정확히 전달되지 않는다

**근거** — 초안:75, 판정기:629–650, 668–682, 758–778, 시험:301–322.

현재 동작은 다음과 같습니다.

| 실패한 run | 실제 판정기 동작 | 필요한 동작 |
|---|---|---|
| F32/S1 한 seed | T1 전체 label 보류 | 해당 stride의 T1·T2 보류 |
| D32/S1 한 seed | 해당 T2의 neo label 유지 | 해당 stride의 T2·T3 보류 |
| F8 한 seed | T1 전체와 SY F 보류 | 해당 기준을 공유하는 비교 보류 |
| D8y 한 seed | SY D 보류 | 정상 |

특히 F32/S1이 최근 평균 예측으로 무너져도 `neo_label(T2)`는 해당 stride의 F가 D보다 worse라는 결론을 낼 수 있습니다. D32/S1이 무너지면 반대로 F의 better를 만들어낼 수 있습니다.

시험:310은 오히려 한 F32 실패로 T1 전체가 보류되는 동작을 정답으로 고정했습니다.

**수정** — 비교별로 양 arm의 실패 목록을 만들고, 해당 비교의 판정·채택·효율·후속 결정에 전달하십시오. 실패하지 않은 stride의 결과는 유지하십시오. 전체 PS를 보류하려는 의도라면 그 정책을 등록하고 T2에도 일관되게 적용해야 합니다.

seed 제외나 임의 재실행 금지는 유지하는 것이 맞습니다.

## 2. [P1] 4모서리 보류가 후보 이름과 recipe 실패 경계를 검사하지 않는다

**근거** — 초안:70, 74–75, 판정기:602–622, 629–655, 시험:517–525.

현재 `ecmp()`가 흔드는 값은 MSE, MAE, energy입니다. 이 세 값으로 계산하는 verdict·bar·efficiency의 경계 검사는 적절합니다.

그러나 다음 두 가지가 빠져 있습니다.

- **후보 이름 결정** — `vratio()`는 소수점 6자리 `val_loss_best`를 그대로 사용합니다. 후보 S8과 S4의 validation loss가 인쇄상 같으면 S8이 선택됩니다. 각 값이 마지막 자리의 절반만 달라도 S4가 이길 수 있습니다.
- **MEAN0** — ETTh2 H96의 MSE 상한은 `0.352984 × 1.001 = 0.353336984`입니다. 인쇄값 `0.353337`은 실제 값에 따라 경계 안팎이 달라질 수 있습니다. 현재 `degenerate()`는 이를 확정적으로 판독합니다.

또한 `wh()`는 efficiency만 경계여도 해당 stride의 안정적인 accuracy 판정과 후보 자격까지 함께 보류합니다. 반대로 표에서는 중앙값의 verdict와 bar를 계속 출력합니다.

**수정** — 다음을 별도로 등록하십시오.

1. validation 후보 순위는 공통 F8 분모를 고려한 후보 간 비 차이의 상하한으로 확인하고, 순위가 뒤집히면 이름을 보류합니다.
2. MEAN0도 반올림 구간을 반영하거나, 인쇄값 자체를 정의로 사용한다고 명시합니다.
3. verdict·bar·efficiency·후보 이름별 보류 여부를 구분합니다. 전체 비교 보류 정책을 유지한다면 그 범위를 명시합니다.
4. 보류된 항목은 표와 후속 결정에서도 확정 판정처럼 읽히지 않게 합니다.

## 3. [P1] 채택 후보·bar·확인 실험의 조건이 서로 다르다

**근거** — 초안:13, 70–72, 99–102, 판정기:643–698, 시험:513–524.

세 가지 문제가 있습니다.

**첫째, 후보 없음이 bar 미통과를 뜻하지 않습니다.**

`ps_label()`은 후보가 없으면 다음 문구를 출력합니다.

> no patch-32 stride passes the adoption bar against P8 / S4

그러나 bar 통과와 worse는 동시에 가능합니다. 예를 들어 12쌍 중 8쌍이 MSE `0.20 → 0.21`, 4쌍이 `0.45 → 0.426`이면 다음 결과입니다.

- R = +1.556%, 8패 → worse
- 평균 MSE 개선 = 0.001333
- 평균 MAE 개선이 0.002이고 energy가 1배라면 bar 통과

시험:514–515는 이 경우에도 위 문구를 정답으로 인정합니다. 보류 때문에 후보가 없는 경우도 같은 문제가 있습니다. `neo_label()`도 모든 stride가 보류됐을 때 전체에서 F의 우위가 없다는 문구를 낼 수 있습니다.

**둘째, 확인 실험의 발동 조건이 다릅니다.**

- 초안:13 — 한 stride의 better가 확인 조건
- 초안:70, 99 — bar 통과·worse 아님·보류 없음이 확인 조건
- 초안:100 — better 또는 bar 통과가 기전 대조 조건

S1이 better이고 energy 3배라면 첫 번째와 두 번째 규칙의 결론이 달라집니다.

**셋째, SY에서 worse와 bar 통과가 동시에 나오면** 판정기:693–697은 worse를 우선합니다. 등록 문장에는 이 우선순위가 없습니다.

**수정** — 다음처럼 고정하는 것을 권합니다.

| 결정 | 조건 |
|---|---|
| 성능 개선 | 유효한 비교에서 better |
| 채택 후보 | bar pass, worse 아님, 보류 없음 |
| 5-seed 확인 | validation으로 이름을 정한 채택 후보 1개 |
| 기전 대조 | 유효한 T1에서 better 또는 bar pass |
| SY | 실패·보류 → worse → better → bar only → no basis 순 |
| 후보 없음 | `no eligible adoption candidate → keep P8 / S4` |

또한 5-seed 확인의 두 통과 경로 중 정확도 경로가 energy 1.5배 초과를 허용하는지도 고정해야 합니다.

## 4. [P1] 사전 예상의 채점 규칙이 아직 하나로 정해지지 않는다

**근거** — 예상:5–23, 판정기:654–698, 818–832. 직전 사례 `docs/MODI_PROJECT_LOG.md:26371–26376`.

현재 예상 문구를 문자열 전체 일치로 읽으면 P6와 P14는 의도한 결과가 나와도 오답이 됩니다.

- P6의 효율 문구에 판정기는 `criterion`과 추가 설명을 붙입니다.
- P14에는 모델명과 괄호 설명이 붙습니다.
- P8은 예상 문구 뒤에 worse·bar·보류가 더 붙을 수 있습니다.
- P7·P9의 다섯 stride를 각각 채점할지 하나로 채점할지 불명확합니다.
- P3의 `energy > 0.70`과 예상 범위 `0.70–1.00`의 경계 처리도 필요합니다.

**수정** — 15:45 예상 원문은 그대로 보존하고, 학습 전 별도 채점 규칙만 덧붙이십시오.

| 대상 | 권장 채점 규칙 |
|---|---|
| 전체 | 15개 ID를 각 1점으로 계산. 한 ID의 명시된 조건을 모두 만족해야 정답 |
| P1–P5, P12–P13 | 명시된 verdict·bar·효율·energy 범위의 논리곱 |
| P3 | 추가 조건 `energy > 0.70`도 적용 |
| P5 | `no clear difference`와 `R > 0` 모두 필요 |
| P6 | 후보 없음 + 효율 충족 집합이 정확히 `{16,8}` |
| P7 | 5개 stride 모두 해당 verdict·bar·energy 조건 충족 |
| P8 | 예상한 neo label의 논리적 상태를 명시하고 추가 worse·bar 문구 처리 고정 |
| P9 | 5개 stride 모두 해당 verdict 충족 |
| P10·P11 | JSON의 표시용 반올림 전 수치로 엄격한 `>` 적용 |
| P14 | F와 D 모두 no basis |
| P15 | 반올림 전 interaction의 절댓값 `< 1` %p |
| 공통 | 범위 양끝 포함. 명시한 엄격 부등호 우선. 반올림·recipe 실패 보류는 분모에서 제외하고 개수 보고 |

P10은 양 끝점 비교입니다. Spearman의 부호까지 맞히는 예상으로 확대해서 채점하면 안 됩니다.

## 5. [P1] 새 run의 full-precision 결과 metadata가 보존되지 않는다

**근거** — `AGENTS.md:12`, 기준 `classification/train_forecast.py:168–183, 200–217, 356–368`, `classification/energy.py:147–160`, 판정기:444–457, 779–781.

현재 test MSE·MAE는 double로 누적하지만 `final+result.csv`에는 소수점 6자리로 기록합니다. `syn_energy_uJ`도 6자리, 연산량도 4자리입니다. `final_test()`가 반환하는 원래 test metric은 호출부에서 버립니다.

`config.pt`의 `best_val_loss`에는 원정밀도가 남지만 test 결과 전체는 그렇지 않습니다. 판정 JSON도 이미 반올림한 문자열을 재사용합니다.

**수정** — 기존 RESULT와 CSV 형식은 유지하면서, 새 run의 best/last 평가 직후 원정밀도 metric·energy·발화율 metadata를 별도 JSON 또는 CSV로 보존하십시오. 판정기에서 이 파일과 기존 표시값의 일치도 검사하는 것이 좋습니다.

저장 비교 행과의 공정성을 위해 이번 등록 판정은 기존 출력 정밀도와 보류 규칙을 유지해도 됩니다. 새 run의 원정밀도 보존은 지금 준비해야 합니다.

---

# 2. P2 — 고치는 것이 좋은 사항

## 6. [P2] overlap 설명의 기준과 수치 세 곳을 정정해야 한다

**근거** — 초안:6–11, 42–52, 기준 `classification/model.py:695–715, 1531–1546`.

입력 96에서의 정확한 식은 다음과 같습니다.

\[
N=\left\lfloor\frac{L-P}{S}\right\rfloor+2
\]

| P/S | token | 명목 overlap | P8/S4 대비 token | 원 sample 반감기 |
|---|---:|---:|---:|---:|
| 8/4 | 24 | 50% | 기준 | 9.6–87.3 |
| 32/32 | 4 | 0% | −20 | 77.1–698.6 |
| 32/16 | 6 | 50% | −18 | **38.6**–349.3 |
| 32/8 | 10 | 75% | −14 | 19.3–174.7 |
| 32/4 | 18 | 87.5% | −6 | 9.6–87.3 |
| 32/2 | 34 | 93.75% | +10 | 4.8–43.7 |
| 32/1 | 66 | 96.875% | +42 | 2.4–21.8 |

수정할 내용은 다음과 같습니다.

- S16 최솟값은 `16 × 2.40942084 = 38.550733`이므로 한 자리 반올림은 38.6입니다.
- 입력 512, P32/S32는 동일 runner에서 **17 token**입니다. padding 전에는 16개이고, 둘 다 P8/S4의 24개보다 적습니다. 세 조건을 모두 만족하는 예시는 입력 800, P32/S32의 26 token입니다.
- S1의 직접 겹침은 lag 1–31입니다. lag 32부터 겹치지 않습니다. P32/S32의 마지막 token은 마지막 sample의 32회 복제이므로 끝 token과 직전 token은 실제 원자료를 공유합니다. 표의 lag는 padding을 제외한 명목값이라고 표시하십시오.

**설계 판단** — 사용자 예시를 따르고 충돌을 알리는 방침은 적절합니다. 다만 모든 stride가 P8/S4보다 token을 늘린다는 인상을 피해야 합니다. 저장 P32/S32 대비로는 다섯 stride 모두 증가하고, P8/S4 대비로는 S2와 S1만 증가합니다.

## 7. [P2] 후속 τ 대조에 기존 runner를 사용할 수 있다

**근거** — 초안:100, 기준 `forecasting/scripts/run_ett_dual.sh:266–269, 276`, `classification/config.py:134, 371–372`, `docs/MODI_PROJECT_LOG.md:13810, 13822–13836, 23075, 23641`.

초안의 “ETT runner에 `--pop_taus` 통로가 없어 code 변경이 필요하다”는 문장은 틀렸습니다.

기존 runner가 `PT`를 `--pop_taus`로 전달합니다. 실제로 11월 30일에도 물리 시간 일치 실험에 사용했습니다.

- S1 물리 시간 일치 값 `14.41 / 30.46 / 62.48 / 126.49`는 계산이 맞습니다.
- S4 물리 시간 일치 값은 기본 τ와 같으므로 별도 run이 필요 없습니다.
- AA:466의 homogeneous 대조는 `PT=8.533,8.533,8.533,8.533` 형태로 구성할 수 있습니다.

**수정** — 기존 PT 경로를 활용하고 후속 queue·manifest·판정 규칙을 추가하는 것으로 정정하십시오. 동일 branch τ에서도 soma의 별도 시간상수는 남습니다.

## 8. [P2] BN 보정은 유효하지만 s5의 parameter 변화 검사는 여전히 약하다

**근거** — `check_qa18_build.py:48–88, 139–168, 241–274`, `build_check2.txt:10–11, 19–20, 28–29, 33–55`.

BN 보정 뒤 실제 embedding spike가 발생했습니다.

| 조건 | 보정 뒤 학습 전 spike | 보정 뒤 한 step 후 spike |
|---|---:|---:|
| F8 | 226,923 | 226,495 |
| D8 | 232,191 | 231,940 |
| F32/S1 | 333,080 | 333,223 |

따라서 qa17에서 발견한 초기 BN 무발화에 따른 공허한 비교는 상당 부분 해결됐습니다.

다만 s5에서는 SYNC worker만 train-mode forward를 두 번 더 수행합니다. 이후 `state_dict` 전체의 불일치로 parameter 변화 여부를 판단합니다. BN running buffer만 달라도 통과할 수 있습니다.

이번 출력:41, 53에는 실제 `emb_linear.weight` 등의 차이가 있어 관측한 변화 자체는 유효합니다.

**수정**

- s3의 비교는 별도 복사본에서 수행하거나 BN 상태를 복원합니다.
- s5는 `named_parameters()`의 차이를 직접 검사합니다.
- 같은 배치·같은 RNG에서 loss와 task를 재계산하는 s4 exact를 D8s에도 추가합니다.
- 보정에 사용한 것은 서로 다른 20 batch가 아니라 동일 학습 batch를 20회 반복한 것임을 적습니다.
- hook은 embedding의 마지막 24 token만 검사하므로 최종 head 활성과 66개 전체의 활성까지 보증한다고 쓰지 않습니다.

## 9. [P2] 판정기 시험은 일부 독립적이지만 8승 기준 시험 하나가 공허하다

**근거** — 시험:29–81, 103–148, 151–186, 209–244, 270–273, 436–505.

등록 표 `WANT`, `WSTORED`, `WGATES`, `WMEAN0`와 심은 배율은 별도로 작성했습니다. 따라서 205개 전체가 순환 시험이라는 평가는 맞지 않습니다.

그러나 시험:270–273의 7승 사례는

\[
(7\times-2+5\times0.5)/12=-0.95833\%
\]

입니다. 이미 R 기준을 충족하지 못하므로 8승 조건을 코드에서 삭제해도 이 시험은 통과합니다.

또한 일부 fixture는 `J.NEW`, `J.NTEST`, `J.load_stored`, 동일 manifest에서 값을 가져옵니다. 전체 `build()` 시험에서는 code·artifact 검사를 끄며 별도 artifact 시험의 가중치는 가짜 byte열입니다.

**수정** — 7승의 개선을 −3%로 바꿔 R 조건은 충분히 통과하게 하고, 7승과 8승을 나란히 시험하십시오. 추가로 다음 사례를 독립 정답으로 심는 것이 좋습니다.

- T2의 D32 실패와 관련 없는 stride의 정상 판독
- bar와 efficiency의 각 반올림 경계
- 후보 validation 순위 역전
- T3의 계산값과 효율 정답
- A와 B의 energy 분포가 다른 경우의 평균 비

## 10. [P2] 명령줄 점검과 build 점검 사이의 입력 생성 과정이 빠져 있다

**근거** — `check_qa18_cmd.sh:23, 33–46, 72–74, 92–139, 172–187`, `check_qa18_build.py:22, 206–211`.

명령줄 점검기는 다음 형태를 씁니다.

```text
G1|stdout|message|argv
Q1|stdout|message|argv
```

build 점검기는 다음 형태를 요구합니다.

```text
F8|./train_forecast.py ...
F8s|./train_forecast.py ...
```

두 파일 사이의 변환 명령이 제공 자료에 없습니다. 이번 queue에서는 `G1/G2/Q15/Q111/Q112`를 각각 `F8/D8/F32s1/F8s/D8s`로 대응시킬 수 있습니다(`cmd_check3.txt:949–959, 1034, 1514–1519`).

추가로 fake Python의 `$*` 출력과 재분할은 실제 argv 경계를 보존하지 않습니다. `patch_size` 중복도 모든 형태를 예외로 허용합니다.

**수정** — 점검기가 build 전용 argv 파일까지 만들게 하거나 변환 명령과 hash를 §5에 기록하십시오. `patch_size`는 의도한 기본 8 뒤의 32 override만 허용하십시오.

## 11. [P2] fail-closed 검사가 조기 종료와 일부 보고 지표를 충분히 대조하지 않는다

**근거** — 판정기:154–176, 327–333, 361–372, 401–411, 444–457, 526–540. 기준 `classification/train_forecast.py:316–365`.

현재 best epoch 검사는 `0 ≤ best < run ≤ E`입니다. patience 10인 정상 학습에는 더 강한 관계가 있습니다.

\[
\text{epochs\_run}=\min(E,\ \text{best\_epoch}+11)
\]

현재 조건만으로는 등록 epoch가 100이어도 `best=0, run=1`을 통과시킬 수 있습니다.

`rho_neo`는 범위 검사만 하고 해당 run의 best CSV와 대조하지 않습니다. P11의 채점에 들어가는 값입니다.

**수정**

- 정상 종료의 epoch 관계와 `val_inner.csv`의 평가 횟수·최솟값을 대조합니다.
- `rho_neo`, `rho_hippo`, `n`, 주요 연산량도 CSV와 대조합니다.
- 등록 문장은 실제 구현에 맞게 “비어 있지 않은 모든 줄”, “list와 tuple은 동일 취급”, “등록 대상 저장 행”, “비교 대상 코드 디렉터리”로 정밀화합니다.

`code_same()`은 등록 파일의 내용 자체가 감사 사본과 같다는 보증까지 제공하지 않습니다. 허용된 파일 목록 밖의 변경을 찾는 검사입니다.

## 12. [P2] gate 세 개로 보호되는 범위가 제한적이다

**근거** — 초안:58–59, 94, `qa18_driver.sh:67, 76–87, 106–109`, 판정기:94–105, 551–573.

세 gate는 다음 목적에 적절합니다.

- F8의 기본 step loss 경로
- D8의 기본 step loss 경로
- F32/S32의 명시적 `--token_step` 경로

하지만 전부 ETTh2 H96 seed 42입니다. ETTm2, H720, D의 명시적 stride 경로 및 SYNC 자체의 과거 run 재현은 확인하지 않습니다.

driver는 두 CSV의 SHA-256을 인쇄하지만 등록된 hash와 비교해 멈추지는 않습니다. 특히 ETTm2 CSV 내용이 같은 길이의 다른 데이터로 바뀌어도 지금 gate로는 탐지하기 어렵습니다.

**수정** — 두 CSV의 기준 hash를 고정하고 precheck에서 실제로 대조하십시오. 추가 gate를 허용한다면 D32/S32 ETTm2 H720이 현재 빈 범위를 효과적으로 채웁니다. 기존 세 gate를 유지하는 선택도 데이터 동일성 확인과 검증 범위 명시를 전제로 타당합니다.

## 13. [P2] efficiency와 채택 label에 국소 손해 및 energy 탈락 사유를 더 분명히 표시해야 한다

**근거** — 초안:9, 65–68, 판정기:592–598, 648–665, 748–778. 직전 등록 `docs/MODI_PROJECT_LOG.md:26328, 26482`.

독립적으로 smoke 네 칸 평균을 저장 기준 12행 평균으로 나눠 계산했습니다.

| stride | F energy 비 | D energy 비 |
|---|---:|---:|
| S16 | 0.304 | 0.292 |
| S8 | 0.507 | 0.486 |
| S4 | 0.912 | 0.873 |
| S2 | **1.720** | **1.643** |
| S1 | **3.340** | **3.180** |

근거는 `smoke_table.txt:6–45`와 저장 `hdrop0.1h96`, `hdrop0.1`, `hd01-wo96`, `qa17p32`의 F8·D8 행입니다. 분모는 각각 26.21430675, 26.300253 µJ입니다.

H720의 분모 기여율은 F 79.15%, D 78.83%로 초안의 약 79%가 맞습니다. smoke의 MAC 수를 고정하고 AC 항을 0으로 놓아도 S2가 F 1.660배, D 1.572배입니다. 따라서 S2·S1의 비용 제약은 매우 강합니다. 실제 학습 후에도 반드시 같은 배율이라는 수학적 보장은 없습니다.

현재 `energy over` 구분은 유용합니다. 다만 정확도 margin도 미달할 때는 `below`만 남습니다. 또한 T3에는 stride별 네 칸 판독이 없습니다.

**수정** — accuracy margin 통과와 energy 통과를 별도 열로 표시하고, T1·T3의 효율 충족 옆에 최악의 dataset/horizon과 그 R을 보고하십시오. S1이 better이면서 채택되지 않으면 성능 개선과 비용 초과를 함께 적어야 합니다.

---

# 3. P3 — 기록 및 해석에 반영할 사항

## 14. [P3] 15:45 예상에 사용된 smoke 값의 출처를 구분해야 한다

**근거** — 예상:1, 3, `raw_flif-v1-ett-qa18pstr.txt:1–2, 13`, `smoke_pool.log:11–96`.

| 사전 예상에 기록한 시험 | 기록값 | best MSE | last MSE |
|---|---:|---:|---:|
| D S1 ETTm2 H720 | 0.400203 | 0.402945 | 0.400203 |
| D S1 ETTm2 H96 | 0.180142 | 0.175239 | 0.180142 |
| D S2 ETTm2 H96 | 0.176900 | 0.176900 | 0.176900 |

앞의 두 값은 마지막 epoch 값입니다. 또한 RAW의 H720 `syn_energy_uJ=126.539316`은 한 자리 반올림 시 126.5입니다. 예상의 126.6이 별도 last 측정값인지는 확인 못 함입니다.

15:45:00 전에 완료된 smoke는 17행입니다. 그중 실제로 test 점수를 읽은 것이 세 행이라는 진술과 모순되지는 않습니다. 실제 열람 범위는 독립 확인 못 함입니다.

**수정** — 예상 원문을 유지하고, 위 출처와 비맹검 범위를 별도 주석으로 남기십시오. 현재 제공된 예상 파일의 SHA-256은 다음과 같습니다.

```text
3b3e6767c017c353a67a1d23f5dedd187317c4b14510840cfca254e7cc608368
```

## 15. [P3] 기본 경로의 바이트 동일성과 거절 범위를 좁혀 표현해야 한다

**근거** — `train_changed.diff:54, 78–80, 105–109, 142–146, 173–177`, 기준 `classification/train_forecast.py:116–151, 224–225, 233, 358`, `classification/config.py:524–543`.

기본 수치 계산 경로와 SYNC 미설정 runner의 학습 인자는 유지됩니다. 그러나 새 기본값 `step_loss=0`이 `config.pt`, `logargs.txt`, stdout에 추가됩니다. 모든 artifact의 바이트 동일성은 성립하지 않습니다.

또한 `train_epoch()`를 직접 호출할 때 `r>0` 또는 `kd_w>0`이면 기존 분기가 먼저 반환하므로 새 step loss 거절 검사는 도달하지 못합니다. 정상 `main()`의 거절은 동작합니다. mixer runner도 `AUXS`를 직접 검사하지 않습니다.

**수정** — 동일성 주장을 수치 경로와 정규화된 명령줄로 한정하고, 직접 호출용 guard를 함수 앞으로 옮기십시오. 초안:84의 AUXS 거절은 dual runner에 한정하거나 mixer에도 추가하십시오.

## 16. [P3] validation 후보 선택은 validation 순서와 기존 test 사용 이력에 민감하다

**근거** — 기준 `forecasting/data_provider/data_factory.py:27–29, 81–86`, `classification/train_forecast.py:169–183, 319–346`, 판정기:638–640, 초안:92–94.

기존 validation loader는 shuffle을 사용하고, validation loss는 batch별 L1의 단순 평균입니다. batch size 64에서 마지막 batch는 H96 33개, H720 49개입니다. 마지막 batch에 들어간 sample의 상대 가중치가 더 큽니다.

또한 후보 자격을 test MSE·MAE로 정한 뒤 validation으로 후보 이름을 정하므로 전체 선택 과정에 test 정보가 사용됩니다. 123·1024를 추가하더라도 같은 test 데이터와 기존 세 seed를 다시 포함합니다.

**수정** — 저장 recipe와의 비교를 위해 이번에는 유지하되, validation 미세 순위의 불안정성과 5-seed 확인이 학습 seed에 대한 재확인이라는 한계를 명시하십시오. 독립 데이터 일반화 확인으로 표현하면 안 됩니다.

## 17. [P3] AGENTS 기록 위치와 완료 식별자를 최종 등록에 명시해야 한다

**근거** — `AGENTS.md:3–12`, `docs/MODI_PROJECT_LOG.md:3–6, 25294, 25912`, `qa18_driver.sh:14–29, 69–92`.

`docs/MODI_PROJECT_LOG.md` 사용은 이번 사용자 지시와 기존 workstream의 명시적 예외에 부합합니다. 이 사안 때문에 별도 `docs/PROJECT_LOG.md` 기록을 요구하지 않습니다.

최종 등록 §5·§7에 다음을 채우면 됩니다.

- `exp/nsmt-flif-neo`, base `9565bfd18`
- 사전 등록 commit과 annotated snapshot tag `exp/nsmt-flif-neo-20261216-qa18-prereg`
- 실제 환경, 데이터 hash, 12/4/4개월 분할, train-fit StandardScaler
- 점검 및 driver의 정확한 명령, queue 생성 명령
- 결과·로그·checkpoint 경로와 Git 보존 범위
- 이번 단계에서는 본학습 `not run`
- 완료 후 별도의 결과 commit과 annotated 완료 tag

`checkpoint.pth`가 validation 최선이고 `best+model.pt`가 마지막 epoch라는 기존 명명 관례도 명시하십시오.

---

# 4. 질문과 설계의 일치

## 사용자 요청 1 — 적절함

P8/S4의 현재 recipe에서 F와 D 모두에 동일하게 `SYNC=1`을 적용하는 구성은 temporal synchronization의 forecasting 성능 선별에 적합합니다.

AA:1409–1427은 F 12 run부터 시작하고 개선되면 D 12 run을 추가하도록 권했습니다. 이번에 둘을 동시에 배치한 24 run은 일반적인 recipe 효과와 F에서의 추가 개선 가능성을 처음부터 비교할 수 있다는 장점이 있습니다.

다만 SY는 P8/S4에서만 측정합니다. PS와 SY가 각각 좋아지더라도 P32의 선택된 stride에 SY를 결합한 성능은 별도 실험이 필요합니다.

## 사용자 요청 3 — 예시를 따르는 조건으로 적절함

S16/8/4/2/1의 선택은 합리적입니다.

- S16은 half-overlap 기본 경로입니다.
- S8과 S1은 사용자 예시입니다.
- S4는 P8/S4와 원 sample 단위 갱신 간격을 맞춥니다.
- S2는 기준 24 token을 넘는 중간 지점입니다.
- 저장 S32는 같은 patch 크기의 비중첩 기준입니다.

ETTh2·ETTm2 × H96·H720도 기존 결과와 연결하기에 적합합니다. 세 seed는 선별 규모로 받아들일 수 있습니다.

단, T1은 서로 다른 patch 길이와 stride를 함께 비교합니다. P32 내부에서 stride를 줄이는 직접적인 효과를 더 명료하게 보여주려면 **저장 P32/S32 대비 각 stride의 paired R도 보고용으로 추가**하는 것이 좋습니다. 새 학습은 필요 없습니다.

---

# 5. Step loss 구현 감사 — 이상 없음

기준 `classification/forecast_wrap.py:184–210, 254–259, 277–300`과 `train_changed.diff:24–41, 78–97`을 대조했습니다.

| 검사 항목 | 판정 |
|---|---|
| 창별 평균 제거 및 detach | 일치 |
| 분산 `unbiased=False`, ε=1e−5 | 일치 |
| channel-independent `B×C` 변환 | 일치 |
| hippocampus step feature 계산 | 동일 함수 사용 |
| flat head와 flatten 순서 | 일치 |
| head dropout | 한 mask를 네 step이 공유 |
| `[T_h,B,H,C]` 복원 | 정확 |
| inverse normalization | 일치 |
| step별 L1 평균 | 정확 |
| 기록용 `task` | 동일 forward의 step 평균 예측 L1, 무기울기 |
| validation·early stopping·test | 기존 경로 유지 |

공유 mask를 \(M\), 선형 head를 \(W\), step feature를 \(z_r\)라 하면

\[
\frac1T\sum_r W(M\odot z_r)
=W\left(M\odot\frac1T\sum_r z_r\right).
\]

창 통계 복원도 affine 연산이므로 동치가 유지됩니다.

`build_check2.txt:36,48`의 F·D 최대 차이가 모두 `2.384×10⁻⁷`인 것도 이 설명과 일치합니다.

`build_check2.txt:54–55`의 F8s 독립 재계산도 맞습니다.

| 측정 | train_epoch | 재계산 |
|---|---:|---:|
| step loss | 0.37403208 | 0.37403208 |
| task | 0.37241122 | 0.37241122 |

### SpikF 공식 구현과의 차이

공식 저장소의 고정 commit `041e398`을 확인했습니다.

- `run_long.py:42` — 기본 loss는 MAE입니다.
- [`exp/exp_ETT.py:196–204, 242–246, 312–319, 353–354`](https://github.com/WWJ-creator/SpikF/blob/041e3980ac770c2f5465674b2975f05dddf3a2ca/exp/exp_ETT.py) — target 반복, L1, 평가 시 step 평균이 일치합니다. `repeat`와 이번 `expand_as`는 이 loss에서 같은 목적함수를 만듭니다.
- `models/SpikF.py:108–142` — 공식 decoder는 Linear–BN–GELU–Linear이며 BN이 T와 B에 걸쳐 통계를 계산합니다.
- 공식 학습 루프:192–193, 220–224, 249–265 — Adam·cosine을 사용하고, 코드의 `else` 위치 때문에 100번째 iteration마다 optimizer update가 빠집니다.

이번 실험이 현재 AdamW·reduce 및 매 batch update를 유지하는 것은 사용자의 목적에 맞습니다. 공식 구현의 해당 결함을 가져올 필요는 없습니다.

예상:3의 ablation 평균 수치도 [SpikF Table 8](https://openreview.net/pdf?id=5jlvLwoO1n#page=20)의 인쇄값과 일치합니다. 그 표의 대상은 ETTh1·ETTm1·Weather이므로 이번 두 dataset의 기대 개선폭을 보장하지 않습니다.

---

# 6. Driver·대기열·GPU 감사 — 구성 유지 가능

## 독립적으로 확인한 수량

| 항목 | 확인 결과 |
|---|---:|
| PS | 120 |
| SY | 24 |
| gate | 3 |
| 합계 | **147** |
| manifest cell | 51 |
| seed 전개 후 서로 다른 실행 폴더 | **147** |
| 폴더 중복 | 0 |
| 저장 비교 cell / 행 | 16 / 48 |
| 저장 hash 불일치 | 0 |
| smoke START / RESULT / 정상 종료 | 51 / 51 / 51 |
| smoke pool과 raw 행 불일치 | 0 |
| smoke MEAN0 실패 | 0 |

`qa18_driver.sh:33–63`, `qa18_config_manifest.json`, `cmd_check3.txt:944–946, 1745–1783`을 확인했습니다.

manifest를 독립적으로 전개했을 때 같은 model·dataset·horizon 안에서 `patch_size`, `token_step`, `token_pad`, `step_loss`를 제외한 설정 차이는 없었습니다.

기준 `NSMT/scripts/gpu_pool2.sh:17–35`는 `flock`으로 queue pop을 직렬화합니다. driver의 stage별 queue와 결과 폴더 분리도 적절합니다. `cmd_check3.txt`에는 792개 기존 명령 비교를 포함해 1,708 PASS가 기록되어 있습니다.

## GPU 16 slot

`run_smoke.sh:3–8`, `smoke_pool.log:1–23`, `smoke_mem.txt:51, 238, 248, 383`을 확인했습니다.

| GPU | 관측 최대 MiB |
|---|---:|
| 0 | 15,456 |
| 1 | 10,601 |
| 2 | 8,042 |
| 3 | 8,516 |

qa17과 같은 49,140 MiB GPU라면 최대 관측 사용률은 약 **31.5%**입니다. GPU 0에서 S1 네 작업을 함께 실행한 기록도 있습니다.

**4개/GPU 운용은 정당합니다.** 다만 3초 간격 표본 최대치이며, S1 F H720 네 개의 동시 장기 학습이나 누적 메모리 문제까지 시험한 결과는 아닙니다.

---

# 7. 기전 대조를 조건부 후속으로 미루는 결정

**타당합니다.** AA:1487–1509도 순수 성능·효율 선별에서는 F와 D의 첫 비교가 가능하다고 명시했습니다.

현재 batch가 답할 수 있는 질문은 등록한 tokenization과 두 architecture에서의 forecasting 결과입니다. M·H·물리 시간 일치 대조가 빠진 상태에서는 다음 표현을 금지해야 합니다.

| 금지할 주장 | 필요한 추가 근거 |
|---|---|
| token이 증가해서 neuronal history 활용이 향상됐다 | 동일 stride의 F–M와 stride-dependent interaction |
| heterogeneous decay가 개선을 만들었다 | 동일 tokenization의 homogeneous branch 대조 |
| 물리적 기억 범위 증가가 성능을 올렸다 | 물리 시간 일치 τ 대조 |
| membrane query가 일반적인 fusion보다 우수하다 | 동일 조건의 late fusion 등 query 대조 |
| token 수 자체가 성능 개선의 원인이다 | head 용량·overlap·padding 분리 |
| SY가 Neocortex 기억을 강화했다 | 주요 대조 arm의 동일 supervision과 interaction |
| 한 모델에서만 better이므로 모델별 효과가 다르다 | 직접적인 interaction 판독 |
| 실제 계산 에너지가 token 수에 선형 비례한다 | 누락 연산을 포함한 계산·hardware 측정 |

초안:30의 “Neocortex가 정확도를 더하는가”도 “동일 tokenization에서 F가 D보다 정확한가”로 좁히는 것이 좋습니다.

특히 `classification/neurons.py:525–537`의 과거 증분 재합산은 24 token에서 276항, 66 token에서 2,145항으로 약 7.77배가 됩니다. attention 행렬 크기도 약 7.56배입니다. 이 비용은 현재 synaptic energy 비에 전부 반영되지 않습니다.

사용 가능한 결과 문장의 예시는 다음과 같습니다.

> Under the registered forecasting recipe, the P32/S1 configuration improved MSE relative to P8/S4, while exceeding the prespecified synaptic-energy budget. The contribution of neuronal state propagation remains unestablished.

실제 관측이 해당 조건을 충족할 때만 사용하는 문장입니다.

---

# 8. 확인했으나 문제가 없던 항목

- 제공 diff 네 파일이 기준 commit에 정확히 적용되는지 메모리에서 대조했고, 변경 후 Git blob 식별자도 diff와 일치했습니다.
- PS·SY의 seed 짝짓기, 12쌍 R, 4칸 평균 margin, 평균 energy의 비 계산은 맞습니다.
- 채택 기준과 효율 기준의 수치 구현은 초안과 일치합니다.
- 등록된 네 test 원소 수 `1,871,520 / 10,891,440 / 7,677,600 / 54,437,040`은 정확합니다.
- 학습 batch 수 `133 / 123 / 538 / 528`은 정확합니다.
- S1의 F ETTh2 H720 parameter `3,069,504`와 그중 flat head `3,041,280`은 정확합니다.
- 기존 11월 29일 patch 격자 및 qa17 N60 인용 수치는 기록과 일치합니다.
- 두 checkpoint 존재 검사, 저장 행 hash, 중복 seed·미등록 조건·비정상 metric 검사에는 실질적인 검증 기능이 있습니다.
- 실험 branch 유지, task별 결과 위치, `scripts/queues/`, checkpoint·TensorBoard event의 로컬 보존 방침은 적절합니다.

# 9. 확인 못 함

- 제공된 57 PASS, 205 PASS, 1,708 PASS의 실제 재실행 결과
- 실제 `/dev/shm`의 smoke checkpoint·CSV·TensorBoard 원본
- 아직 생성되지 않은 등록 commit과 annotated tag의 일치
- 등록 commit에서의 실제 code precheck 통과. 제공 `precheck.txt:1`은 `--no-code-check`로 실행됐습니다.
- 본학습 재현 gate 세 개의 실제 통과 및 checkpoint tensor 동일성
- 장기 학습의 최대 GPU memory와 본학습 energy
- 15:45 이전 실제 열람한 smoke 행의 범위와 예상 파일의 과거 변경 이력

읽기 전용으로 감사했으며 파일 생성·수정, `ASSESMENT.md` append, 학습·추론·점검기 재실행, dataset 다운로드는 수행하지 않았습니다.

**최종 권고는 P1 다섯 건을 해소한 뒤 기존 147-run 구성을 시작하는 것입니다.** M·H·물리 시간 일치 대조를 이번 batch에 추가할 필요는 없습니다. 예상 원문 역시 변경할 필요가 없습니다.