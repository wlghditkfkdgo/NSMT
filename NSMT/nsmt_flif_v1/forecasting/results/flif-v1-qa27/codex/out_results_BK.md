# 판정 — 수정 후 사용

**P1 0건, P2 5건, P3 4건.** 등록 실행의 유효성을 뒤집을 문제는 발견하지 못했다. A1·A2·R의 숫자, 판정, bar, 반올림 안정성, 활성 `kept`, **label 7, caveats 없음**, 예상 채점 5/10에 동의한다.

수정할 부분은 독립 재계산의 검증 범위, `macro-F1`과 accuracy의 구분, 초기 gradient 진단의 해석, 학습 중 활성에 관한 주장, 등록한 궤적 보고의 완결성이다. C1의 주장과 등급은 유지하는 것이 타당하다.

감사는 읽기 전용으로 수행했다. `NSMT/docs/ASSESMENT.md`를 포함해 어떤 파일도 수정하지 않았다.

## P1 — 결과 사용을 막는 문제

없음.

등록 tag의 실제 Git 객체까지 대조했다. 등록문, 코드 15개, 저장 raw 3개, `TRAIN_BLOBS` 7개가 일치한다. qa29 등록 commit의 조상 관계도 확인했다. 독립 계산과 판정기 사이에 결과를 바꾸는 불일치는 없다.

## P2 — 결과 기록 전에 수정할 사항

### P2-1. coordinator의 활성 8모서리 재계산은 실제로 두 경우만 검사한다

`recompute/recompute_qa27.py:104–111`은 `KEPT`, `LOW`를 상수로 두고, 세 방향 변수 중 `b`만 사용한다. 반복 횟수는 8회지만 서로 다른 입력은 M_cal의 두 경우뿐이다.

등록 §5.2는 F·M_cal·M을 모두 움직이도록 정했고, 실제 판정기 `code/forecasting_summarize_qa27.py:709–714`는 그렇게 구현했다.

BK에서 세 값을 모두 독립적으로 움직여 다시 계산했다. 가장 불리한 경우에도

- M_cal 최솟값 0.0334731
- F/3 최댓값 0.028385967
- 3M 최댓값 0.0085347

이므로 **8/8 `kept`**다. qa16의 `OUTWARD = 1 + 10⁻⁶`까지 반영해도 같다.

결과 기록에는 coordinator 재계산의 이 차이와 BK에서 보완 검증했다는 사실을 적는 것이 정확하다.

### P2-2. 초안의 ‘정확도’를 `macro-F1`으로 명시하고 5/5의 의미를 바로잡아야 한다

주어진 +0.216, +0.065, +0.281 %p는 모두 마지막 epoch test `macro-F1` 차이다. `overall_acc`도 별도 필드로 존재한다.

| 비교 | macro-F1 차이 %p | overall accuracy 차이 %p |
|---|---:|---:|
| A1 | +0.21604 | +0.02802 |
| A2 | +0.06480 | +0.01584 |
| R | +0.28084 | +0.04386 |

특히 A2의 양수 seed 수는 macro-F1에서 2/5, overall accuracy에서 4/5다. 지표를 혼용하면 실제로 읽기가 달라진다.

또한 **5/5 양수는 등록 규칙에 포함된 방향 조건을 충족한 관찰**이다. 초안의 “규칙 밖”은 부정확하다. “학습 잡음 범위”도 관찰된 차이가 잡음으로 설명된다는 뜻으로 읽힐 수 있다.

권장 문구는 다음과 같다.

> A1의 macro-F1 차이는 5개 seed 모두 양수여서 등록한 방향 조건을 충족했으나, 평균 +0.216 %p로 크기 조건 0.5 %p에 미달했다. 5개 seed는 동일한 고정 test set에서의 학습 변동만 반영한다.

근거는 `prereg_entry_qa27.md:179,186–189,311`, `results/flif-v1-qa27-decision.json:22–101`과 raw 15행이다.

### P2-3. “초기 gradient 0 문제를 없앴다”는 진단 범위를 붙여야 한다

초기 보정은 매우 정확하게 성공했다. 5 seed × 3 site의 총 15개에서 excess spikes가 모두 0이다. 보정 전 M의 spike 수도 15개 모두 0이다.

초기 calibration batch 0의 기록을 직접 확인한 결과, 5개 seed 모두 F / M / M_cal의 zero-gradient tensor 수는 **0 / 4 / 0**이었다. M에서 0인 네 tensor의 이름도 qa16 기록과 같다.

다만 다음 차이가 남는다.

- seed 42의 초기 emb dead-channel 비율은 F 28.125%, M_cal 15.365%다.
- 초기 membrane norm은 F 10.466, M_cal 7.821이다.
- seed 42의 L1 soma weight gradient 절댓값 합은 F 2.28×10⁻³, M_cal 6.30×10⁻⁷이다.
- M_cal의 `Mem.1.bn.bias` 초기 gradient 절댓값 합도 3.08×10⁻¹⁰에 불과하다.

따라서 다음으로 좁히는 것이 적절하다.

> 초기 calibration batch의 진단에서 M의 네 Neocortex weight tensor에 관찰된 zero gradient가 M_cal에서는 관찰되지 않았다.

첫 실제 training step에 대해서는 seed 42의 별도 build 검사 근거가 있다. 5-seed 전체의 실제 첫 training step이나 학습 전 기간으로 확대하지 않는다.

근거는 `runs/rd_pop_lif_memd_nmlcal_seed42/mcal_calib.json:37–65,97–124,143–198`, `code/classification_mcal.py:274–295,376–388`, `code/classification_check_qa27_build.py:569–606`, `../parallel_20261223/mcal/int/check_qa27_build.out:26–31`이다.

### P2-4. `kept`의 의미와 학습 중 보정 유지 여부를 분리해야 한다

`kept`은 **학습 종료 후 test `rho_neo`의 5-seed 평균에 대한 등록된 기술적 분류**다.

- seed 42의 최종 `rho_neo`는 0.025800으로 전체 `kept` 문턱 0.0283858보다 낮다.
- emb의 5-seed 평균도 0.021285다.
- 반면 seed 7의 L1은 0.058698이다.
- 마지막 training epoch에서 emb dead-channel 비율은 seed별 45.57–49.48%다.

등록된 low-site 기준 0.0085332에 걸리는 site는 없다. 따라서 label 7에 추가할 **등록 caveat는 없다.** 그러나 site·seed·channel의 이질성은 해석에 필요하다.

초안 EN의 `remained active after training`은 허용 가능한 수준이지만, `met the preregistered end-of-training activity criterion`이 더욱 정확하다.

근거는 `prereg_entry_qa27.md:191–199,304–311`, `results/flif-v1-qa27-summary.md:13,21–27`, 각 `mcal_train.csv:31`이다.

### P2-5. §5.2에서 약속한 학습 궤적 보고가 판정기 summary만으로는 완결되지 않는다

등록문 `prereg_entry_qa27.md:198`은 epoch별 firing rate·dead 비율·parameter 이동량을 seed마다 표로 보고하도록 했다.

실제 출력 범위는 다음과 같다.

| 산출물 | 포함 내용 |
|---|---|
| summary.md | site별 최종 rho, training rate의 epoch 0 → 29 |
| decision.json | epoch별 training rate, `train_dw_last` |
| mcal_train.csv | 30 epoch 전체 rate·dead·parameter 이동량 |

`code/forecasting_summarize_qa27.py:777–784,808–818`에서 확인된다. JSON에는 epoch별 dead 비율과 전체 parameter 이동 궤적이 없다.

실행 중 기록 자체는 정상이다. 결과를 보존할 때 **5개 `mcal_train.csv`를 seed별 등록 산출물로 함께 남기고 결과 항목에서 연결**하면 된다. 결과 본문에는 D의 요약 정도를 넣으면 충분하다.

## P3 — 검증 범위와 기록의 정밀도

### P3-1. 판정기의 코드 범위에 등록문보다 넓은 예외가 하나 있다

`code/forecasting_summarize_qa27.py:644–645`의 `outside_change()`는 `/results/`와 함께 `/qa_2026`이 포함된 경로도 제외한다. 등록문 `prereg_entry_qa27.md:6,218–222,318–323`은 후자의 예외를 명시하지 않았다.

메모리에서 `classification/qa_2026_extra.py`에 해당하는 경로가 통과하는 것을 확인했다.

이번 실제 Git diff에는 해당 경로가 **0개**다. `/results/`만 제외한 더 엄격한 독립 검사에서도 등록한 49개 경로와 정확히 같다. 이번 판정에 영향은 없다. 후속 판정기에서 예외를 제거하거나 명시하면 된다.

### P3-2. `fail-closed`는 검사한 필드 범위로 표현해야 한다

등록한 주요 검사는 실제로 수행된다. 다만 다음은 완전한 검사가 아니다.

| 항목 | 실제 검사 범위 |
|---|---|
| `init_diag` | site별 spikes·elems 대조. 중복 기록된 rate·dead와 query 통계의 일관성은 미검사 |
| 초기 gradient | 기록된 `neo` 값에서 zero 목록 재계산. 전체 tensor 이름 집합이나 실제 backward 재실행은 미검사 |
| `run.commit` | 40자리 형식과 raw short SHA prefix 확인 |
| 초기 state hash | 64자리 형식 확인 |
| gate의 `mcal_*` 부재 | 등록한 세 파일명에 한정 |
| `neuron_energy.csv` | 집계 rho·에너지 대조. 각 `rho_syops`·`alpha`의 유한성 및 모든 module의 유일성까지 검사하지 않음 |

근거는 `code/forecasting_summarize_qa27.py:352–367,415–456,489–549`다.

메모리에서 31건의 잘못된 입력이 거부되는 것을 확인했다. 이 중 10건의 calibration 검사에는 실제 checkpoint 대신 검사 논리 시험용 scalar를 사용했다. 반대로 잘못된 `init_diag.rate`, 음수 `spikes_below`, short SHA만 같은 다른 40자리 commit 등은 해당 JSON 검사만으로 통과했다.

**이번 실제 파일에는 조사한 문제들이 없다.** 5개 JSON의 전체 commit, 14개 gradient 항목, 초기 진단과 목표·달성 기록의 일치, 6개 energy CSV의 module 수와 유일성까지 별도로 확인했다.

### P3-3. “불일치 0”의 자동 대조 범위를 명시한다

`recompute/recompute_qa27.py:181–203`의 자동 대조에는 비교 결과, 평균 rho, 활성 판정, label, gate 필드 수·차이, site별 rho, 각 cell의 F1이 포함된다.

다음은 해당 자동 대조에 포함되지 않는다.

- 활성 `corners` 및 `rounding` 필드 자체
- calibration gains·excess·zero-gradient 수
- epoch별 training rate 및 parameter 이동량
- checkpoint와 code 범위 검사
- 예상 채점의 판정기 JSON 비교

예상 채점은 coordinator가 직접 수행한다. 판정기 JSON에는 예상 채점 항목이 없다. `recompute_qa27.py:167–179`의 gains는 출력만 한다.

BK에서 경로만 메모리상으로 연결해 coordinator script를 다시 실행한 결과 `.out`과 byte 단위로 일치했다. **“자동 대조한 항목에서 불일치 0”**으로 쓰면 정확하다.

### P3-4. 등록 시각과 실행 종료 시각을 구분한다

- 등록 로그 항목 시각은 03:19 KST, Git commit `ed2189d07`의 실제 시각은 **03:20:35 KST**다.
- stage 1의 runner 종료는 03:27:40, gate 검사를 포함한 stage 종료는 03:27:41이다.
- stage 2의 마지막 runner 종료는 03:45:03, 기록을 포함한 stage 종료와 driver의 복사 안내는 03:45:04다.

등록 선후관계는 정상이다. `log/driver.out:1–4,17–24,46–56` 및 Git commit metadata에서 확인했다. 수동 judge의 03:45:30과 rc 0은 제공된 stdout 자체에 시각·rc가 없어 coordinator 실행 기록에 의존한다.

---

# A–G 요약

## A. 숫자와 판정 — 전부 일치

판정기 및 coordinator script와 별도로 raw 문자열을 decimal로 계산했다. seed 순서는 42 / 7 / 2026 / 123 / 1024다.

| seed | F macro-F1 % | M_cal % | M % | A1 %p | A2 %p | R %p |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 91.9580 | 91.7223 | 91.2847 | +0.2357 | +0.4376 | +0.6733 |
| 7 | 91.6718 | 91.4783 | 91.5086 | +0.1935 | −0.0303 | +0.1632 |
| 2026 | 91.5101 | 91.2406 | 91.2866 | +0.2695 | −0.0460 | +0.2235 |
| 123 | 91.8246 | 91.7294 | 91.2720 | +0.0952 | +0.4574 | +0.5526 |
| 1024 | 90.9957 | 90.7094 | 91.2041 | +0.2863 | −0.4947 | −0.2084 |
| **평균** | **91.59204** | **91.37600** | **91.31120** | **+0.21604** | **+0.06480** | **+0.28084** |

| 비교 | + / − | verdict | energy × | bar | reading |
|---|---:|---|---:|---|---|
| A1 | 5 / 0 | no clear difference | 1.05002675 | pass | bar only |
| A2 | 2 / 3 | no clear difference | 0.99046105 | below | not shown |
| R | 4 / 1 | no clear difference | 1.04001060 | pass | bar only |

각 seed에서 A1 + A2 − R = 0이다.

**반올림 4모서리**는 아래 두 구간의 양 끝을 독립적으로 조합했다.

| 비교 | 평균 차이 범위 %p | energy 비 범위 | 결과 |
|---|---|---|---|
| A1 | 0.21594–0.21614 | 1.048657–1.051399 | 4/4 stable |
| A2 | 0.06470–0.06490 | 0.989143–0.991780 | 4/4 stable |
| R | 0.28074–0.28094 | 1.038660–1.041363 | 4/4 stable |

판정기의 미세한 outward widening을 추가해도 모두 stable이다.

**활성과 site별 최종 rho**는 다음과 같다.

| seed | emb | L0 | L1 | rho_neo |
|---|---:|---:|---:|---:|
| 42 | 0.016740 | 0.026283 | 0.034377 | 0.025800 |
| 7 | 0.024242 | 0.038769 | 0.058698 | 0.040570 |
| 2026 | 0.020849 | 0.024710 | 0.045091 | 0.030217 |
| 123 | 0.020764 | 0.033637 | 0.053227 | 0.035876 |
| 1024 | 0.023830 | 0.037745 | 0.043139 | 0.034905 |
| **평균** | **0.021285** | **0.032229** | **0.046906** | **0.0334736** |

F 0.0851574, M 0.0028444, M_cal/F 0.393079, M_cal/M 11.76825. 활성 8/8 `kept`, low sites 없음, label 7, caveats `[]`.

**저장 행 선택**도 동일하다.

| 저장 조건 | raw 행 번호 | qa16 내용 SHA-256 앞 12자리 |
|---|---|---|
| F0 rd | 15, 33, 51 | `16f6e8701c82` |
| F0 qa15t | 6, 11 | `338937e9c6eb` |
| M0 ctl | 1, 2, 3 | `f0eeb4e1ba1e` |
| M0 qa15t | 2, 5 | `156c76e959fe` |

각 후보는 유일하다. qa16 등록 내용 해시 4개와 전체 64자리 모두 일치했다. 근거는 등록 tag의 `forecasting/summarize_qa16.py:91–93,121–131,278–322`다.

M_cal의 raw 행 번호는 seed 순서대로 `qa27t.raw.txt:3,5,4,1,2`다. 두 gate 모두 필드 순서까지 같고 42개 중 `time_s`, `sha`, `dir`만 달랐다.

**energy는 평균의 비**다. qa16 `summarize_qa16.py:523–545`가 `mean(ea) / mean(eb)`를 계산하고, qa27이 이를 호출한다. coordinator 계산도 같다. §5.1은 비의 집계 방식을 수식으로 명시하지 않았고 §7 P7은 각 조건의 출력 2자리 energy 평균을 명시했다. 코드와 모순은 없다. 결과 기록에서 평균의 비라고 명시하면 된다.

## B. 등록 준수와 driver — 이번 실행은 유효

| 검사 | 감사 결과 |
|---|---|
| raw·seed·고정 필드·등록 SHA | 통과. 판정기 `218–270`, qa16 `143–216` |
| 두 gate | 각각 39필드 일치. qa29는 등록대로 행만 사용 |
| config·weight·폴더·CSV·record 검사 | 공식 경로에서 수행. 판정기 `308–486,566–624` |
| calibration JSON·train CSV·run JSON | 주요 검사 수행. `465–563`, P3-2 범위 한계 |
| `TRAIN_BLOBS`·code 범위 | 7개 일치. 실제 등록 범위 밖 변경 0개 |
| `qa29_before` | 실제 Git ancestry 확인. `696–701,922–924,939–941` |
| 공식 출력 | `unofficial: []`. `decision.json:898` |

추가로 등록 시점 Git의 `docs/MODI_PROJECT_LOG.md`에 제공된 등록문 전문이 포함돼 있다. 제공된 학습 파일 6개의 diff도 실제 Git diff와 byte 단위로 일치한다.

등록된 train·test CSV SHA-256을 다시 계산했다. 원본 train CSV에서 고정 permutation으로 2,048개를 재선택해 index hash, float32 input hash, label 분포 `[1711,47,129,14,147]`까지 재현했다.

**qa29 복사 절차는 등록과 일치한다.** `prereg_entry_qa27.md:9,132–137,149–155`가 명시적으로 허용한다. qa29 결과 tag `873ecdeca`에 보존된 gate raw와 BK 복사본도 byte 단위로 같았다.

`fab7a4f3deeacd6dccb47449b71a5373f6f1550fd3b26f0ac62793b39882e776`

이 전체 SHA-256을 결과 항목에 남기면 된다.

**pool rc 결함에 대한 판단**은 이번 실행에 한해 충분히 방어됐다는 것이다.

- `gpu_pool2.sh:34–35`의 결함을 직접 재현했다.
- runner는 `classification_scripts_run_mitbih4.sh:303–325`에서 실제 학습 RC를 즉시 보존하고 실패·CSV 누락·파싱 실패를 SKIP 처리한다.
- driver는 `forecasting_scripts_qa27_driver.sh:106–144`에서 pipeline 상태, 작업별 START/DONE, 전체 수, 큐 소진, RESULT 수, SKIP 0, raw 줄 수, 산출물 hash를 추가 검사한다.
- 실제 stage 로그의 RESULT 문자열도 raw와 일치했다. stage 1은 1/1, stage 2는 5/5다.

따라서 “등록된 완료 조건과 산출물 검사를 통과했다”라고 기록할 수 있다. 개별 job의 실제 exit code를 pool이 검증했다는 표현은 피한다. driver의 exit 0 자체도 최종 판정 성공의 증거로 사용하지 않는다.

## C. 초안 0–2와 예상 채점

### 예상 채점

**5/10이 등록대로 맞다.**

| 항목 | 판정 | 관찰 |
|---|---|---|
| P1·P4 | 둘 다 적중 | A1 +0.21604, A2 +0.06480 |
| P2a | 적중 | no clear difference |
| P2b | 실패 | bar only |
| P3 | 실패 | 5개 양수 |
| P5 | 적중 | no clear difference |
| P6 | 실패 | kept |
| P7 | 실패 | M_cal < M < F |
| P8a | 적중 | label 7 |
| P8b | 실패 | caveats 없음 |

`prereg_entry_qa27.md:249–262`에서 P4를 채점하되 P1과 함께 적으라고 명시했다. 따라서 분모 10을 유지한다. P4를 제외한 단순 참고 집계는 4/9이지만 이를 독립 예측 9개에 대한 적중률이라고 부르기도 어렵다. P6와 P8b 등도 논리적으로 연결된다.

### energy 감소의 설명

관찰은 확실하다. M_cal의 `syn_energy_uJ` 평균은 M보다 0.072 µJ, 약 0.954% 작다.

| seed | M_cal − M energy µJ | M_cal − M rho_hippo |
|---|---:|---:|
| 42 | −0.18 | −0.009776 |
| 7 | −0.20 | −0.009687 |
| 2026 | −0.06 | +0.000480 |
| 123 | +0.03 | +0.000578 |
| 1024 | +0.05 | −0.001716 |
| **평균** | **−0.072** | **−0.0040242** |

5-seed 평균 `rho_hippo`는 M 0.0976200에서 M_cal 0.0935958로 낮아졌다.

seed 42에서는 더 구체적인 근거가 있다.

- Hippocampus의 7개 site 모두 rho가 낮아졌다.
- Hippocampus embedding rho는 0.171164 → 0.157614다.
- ACop은 3.58 → 3.38 M Ops, MACop은 출력값 기준 0.92 → 0.92 M Ops다.
- syops의 Linear hook은 입력 spike rate에 따라 AC를 가중한다. Hippocampus embedding은 K와 V 양쪽으로 들어가며 4 step에 걸쳐 연산된다.
- L1의 spike 출력은 `memd` query에 직접 사용되지 않는다.

근거는 두 seed 42 실행의 `neuron_energy.csv:2–11`, `final+result.csv:2`, `code/classification_layers.py:238–263,275–277`, `code/classification_model.py:619–630`, 등록 tag `classification/utils.py:398–412`와 실행 환경 `syops/ops.py:81–94`다.

**허용할 설명**은 다음 정도다.

> M_cal에서는 Neocortex firing rate가 증가했으나, 5-seed 평균 Hippocampus firing rate와 syops 추정 synaptic energy는 낮아졌다. seed 42에서는 Hippocampus 여러 site의 firing 감소와 ACop 감소가 함께 관찰됐다.

가중되는 연산이 달라 전체 평균 firing과 energy가 같은 방향일 필요는 없다. 다만 seed 2026과 1024는 `rho_hippo` 변화와 energy 변화의 방향이 서로 다르다. 5-seed 평균 감소를 특정 site의 인과적 기여로 확정하거나 실제 hardware energy 절감으로 일반화할 수 없다. gain 곱셈 12,672회/sample은 별도로 적는다. attention matmul도 기존 syops 계산 범위 밖이다.

## D. 학습 궤적 — 발화가 계속 관찰됐다는 문장은 가능

5개 `mcal_train.csv` 150행 모두 18열, epoch 0–29, 매 epoch 150 batch이며 유한값·범위 검사에 통과했다.

5-seed 평균 궤적은 다음과 같다. 단위는 %다.

| epoch | emb rate | L0 rate | L1 rate | emb dead | L0 dead | L1 dead |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1.473 | 2.433 | 3.397 | 12.50 | 0.05 | 0.00 |
| 1 | 1.541 | 1.860 | 2.283 | 5.73 | 0.00 | 0.00 |
| 7 | 1.864 | 2.956 | 4.014 | 42.14 | 30.52 | 15.99 |
| 14 | 2.102 | 3.257 | 4.552 | 47.19 | 38.80 | 16.72 |
| 29 | 2.129 | 3.250 | 4.684 | 47.40 | 39.90 | 16.93 |

5 seed × 30 epoch × 3 site의 **450개 epoch 집계값이 모두 양수**다. 그중 최솟값은 seed 2026의 epoch 0 emb 약 1.351%다. L0·L1은 5개 seed 모두 epoch 1에서 최솟값을 기록했다. 이후 발화율이 상승하는 동안 dead-channel 비율도 함께 높아진다.

`train_dw_last`도 직접 대조했다.

| 초기값 대비 L2 이동량 | 5-seed 평균 | seed 범위 |
|---|---:|---:|
| L0 `w_in.weight` | 52.2425 | 50.6954–54.1377 |
| L1 `w_in.weight` | 54.4546 | 52.5940–57.8573 |
| L1 soma weight | 4.8910 | 4.4186–5.4513 |
| L1 `bn.bias` | 0.02794 | 0.02124–0.03748 |
| `q_bn.bias` | 12.6056 | 11.8089–14.0017 |

`code/classification_mcal.py:424–457`에서 이 값은 calibration 직후 시작값 대비 L2 거리다. gradient 누적량, update의 누적 경로 길이, 기능적 기여도를 측정하지 않는다. F·M의 대응 궤적도 없다.

| 문장 | 판단 |
|---|---|
| “보정 gain은 학습 중 고정됐다.” | 허용 |
| “모든 seed와 모든 epoch에서 세 site의 평균 firing rate가 양수였다.” | 허용 |
| “학습 종료 후 test rho 기준으로 kept였다.” | 허용 |
| “학습 중에도 F와의 발화 보정이 유지됐다.” | 불허 |
| “parameter 이동이 기억 기능 또는 유효한 계산의 회복을 입증했다.” | 불허 |

training epoch 집계와 초기 고정 calibration batch, 최종 eval-mode test의 측정 조건이 다르다. `kept` 문턱을 training trajectory에 적용해서도 안 된다.

## E. qa16 / N58 및 paper 문장

기존 qa16의 원문 단서도 확인했다. 등록 tag의 `docs/MODI_PROJECT_LOG.md:25695–25703,26000`은 memoryless 조작이 spike와 유효한 layer 계산까지 바꾼다는 점을 명시한다. `PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md:404,466,477,750`의 C1과 N58도 초안의 기본 판단을 뒷받침한다.

### 권장 KR 한 줄

> MIT-BIH 고정 test set(11 tokens, relative position bias off, 5 seeds)에서 학습 데이터로 세 Neocortex site의 초기 spike 수를 동일한 초기 weight의 F에 맞춘 memoryless 대조군 M_cal은 학습 후 F의 39.3%에 해당하는 평균 Neocortex firing rate를 보였으며, macro-F1 차이 F − M_cal(+0.216 %p, 5/5 양수)과 M_cal − M(+0.065 %p, 2/5 양수)은 모두 사전 등록한 뚜렷한 차이 기준을 충족하지 못했다.

### 권장 EN 한 줄

> On the fixed MIT-BIH test set (11 tokens, relative position bias off, five seeds), a memoryless control calibrated on training data to match the state-carrying model’s initial spike counts at three Neocortex sites under identical initial weights reached 39.3% of its mean post-training Neocortex firing rate, and neither macro-F1 difference, F − M_cal (+0.216 percentage points, positive in 5/5 seeds) or M_cal − M (+0.065 percentage points, positive in 2/5 seeds), met the preregistered clear-difference criterion.

본문 또는 인접 표에서 기준을 `|mean difference| ≥ 0.5 percentage points`와 `≥ 4/5 seeds in the same direction`의 동시 충족으로 명시한다.

### 쓰면 안 되는 문장

- “State carry improves accuracy even after firing-rate matching.”
- “The original F − M gap was caused by insufficient firing.”
- “Calibration eliminated the optimization confound.”
- “M_cal maintained firing-rate matching throughout training.”
- “F and M_cal are equivalent.”
- “Memory provides an advantage beyond positional information.”
- “Calibration reduces inference energy.”

또한 A1과 A2를 독립 증거나 R의 원인별 기여율로 제시하지 않는다. bias on에서의 calibration 효과, P와의 우열, 환자 단위 독립 일반화도 이번 실험의 판정 범위를 벗어난다. 기존 test set이 앞선 설정 선택에도 사용된 사실을 한계에 남긴다.

**C1은 기존 `partial`, B(담음·씀) / C(이득)를 유지한다.** E31을 근거와 한계에 추가할 가치는 있다. 초기 spike 부족이라는 구체적인 대조군 문제를 완화한 조건에서도 memory advantage의 등록 기준은 충족되지 않았다는 점이 새 정보다.

## F. 감사 범위 한계

- driver의 총 51개 hash 기록 중 복사된 실제 산출물 **39개는 파일에서 직접 SHA-256을 재계산해 모두 일치**했다.
- 나머지 12개는 6개 run의 `config.pt`와 `best+model.pt`다. `model_state_sha256.txt`와 driver 기록을 대조했고, weight는 decision JSON 및 해당 `mcal_run.json` 기록과도 일치했다.
- 실제 checkpoint가 제공되지 않아 tensor 키·shape·dtype·유한성, gain buffer 값, `final_state_sha256`, 원래 run folder의 symlink 상태를 독립적으로 재검사할 수 없었다.
- 대신 6개 `logargs.txt`가 manifest와 run별 설정에 일치함을 확인했다. 6개 confusion matrix에서 재계산한 지표의 최대 절대 오차는 5.12×10⁻⁷로 판정기 허용범위 이내다. 60개 neuron site 행의 energy도 공식으로 별도 재계산했다.
- 등록 tag 판정기를 메모리에서 경로만 연결하여 `check_art=False`로 재실행했다. 산출물 의존 항목을 제외한 15개 최상위 결과가 일치했고, 제공된 decision JSON으로 재생성한 Markdown도 정확히 일치했다. 실제 CSV에 대한 판정기 검사 함수도 별도 실행했다.

따라서 공식 판정기가 checkpoint 검사를 수행하는 경로와 그 통과 기록은 확인했지만, BK가 checkpoint 자체를 재검증했다고 기록하면 안 된다.

## G. 결과 기록 권고

결과 숫자와 label은 그대로 보존한다. 기록 순서는 coordinator 초안의 0–2 구조가 적절하다.

1. label 7과 예상 실패 5건을 먼저 적는다. P1·P4의 종속성과 비맹검도 명시한다.
2. 비교 지표를 `macro-F1`으로 통일하고 5/5는 방향 조건 충족과 크기 조건 미달을 함께 적는다.
3. 활성 분류와 초기 calibration 성공을 별도로 보고하며, site·seed별 최종 rho와 전체 training CSV를 보존한다.
4. energy 감소는 사후 기술 분석으로 구분하고 syops의 계산 범위를 밝힌다.
5. qa29 복사 SHA-256, pool rc 결함, coordinator 재계산 범위, BK의 checkpoint 감사 한계를 남긴다.
6. C1의 주장과 등급은 유지하고 E31 근거를 추가한다.

**최종적으로 재학습이나 판정 변경을 요구할 근거는 없다. 위 기록 및 해석 수정 후 사용할 수 있다.**