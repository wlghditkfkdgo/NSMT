# 판정 — 수정 후 사용 | P1 0 / P2 8 / P3 4

**등록된 30 run의 수치와 G1–G4 판정은 재현된다. 공동 방향 label은 `not shown`이 맞다. SHD G2의 `reversed`도 맞다.** 재학습이나 판정 변경을 요구할 오류는 발견하지 못했다.

가장 중요한 새 발견은 **MIT-BIH에도 Q2 query의 module별 발화 기록이 있다는 점**이다. 등록 judge가 확인하지 않은 것은 맞지만, 기록 자체가 없다는 등록문과 자동 출력의 설명은 틀렸다. 또한 coordinator 재계산 출력에는 등록상 보고 전용인 비교의 판정이 남아 있다.

모든 작업은 읽기 전용으로 수행했다. `NSMT/docs/ASSESMENT.md`를 포함해 어떤 file도 수정하지 않았다.

아래에서 `M-judge`, `S-judge`, `J-judge`는 각각 `code/summarize_qa31_mitbih.py`, `code/summarize_qa31_shd.py`, `code/summarize_qa31.py`를 가리킨다. `M-summary`, `S-summary`는 각 과제의 판정기 Markdown 출력이다. 등록문은 `prereg_entry_qa31.md`다.

---

## P1 — 결론을 바꾸는 오류 0건

독립 계산에서 다음 사항을 모두 확인했다.

- MIT-BIH의 G1–G4는 모두 `no clear difference`다.
- SHD는 G2만 `worse`이며 나머지 세 비교는 `no clear difference`다.
- 두 과제의 G1 모두 `not shown`이다.
- 등록된 비교에 rounding boundary는 없다.
- SHD Q2 활성 경고는 없다.
- 두 gate와 32개 job의 실행 기록은 등록 조건과 일치한다.

단, 아래 P2-6과 P2-7에서 설명하는 checkpoint 및 joint judge 검증 범위는 결과 공개에 반영해야 한다.

## P2 — 문장 및 공개 수정 필요 8건

### P2-1. MIT-BIH에도 Q2 query 발화 기록이 있다

**근거**

- 등록문 143, 308행
- M-judge 23, 708–716행
- `results/flif-v1-qa31/direction.json` 40행
- `runs/flif-v1-mitbih-qa31t__rd_pop_lif_memd_q2_lr0.01_v0_wdx_seed*/neuron_energy.csv` 각 4행
- 등록 tag의 `classification/test.py` 140–144, 170–197, 240–242행, `energy.py` 83–106, 119–142행

등록문과 judge는 MIT-BIH에 module별 발화 기록이 없다고 설명한다. 실제로는 `FiringRateRecorder`가 test forward에서 각 neuron module의 출력을 수집하고 `neuron_energy.csv`에 저장한다.

`data_block.0.ssa.q_lif.neuron`의 `rho`를 직접 읽은 결과는 다음과 같다.

| seed | MIT-BIH Q2 test firing | SHD Q2 test firing | SHD 등록 validation firing |
|---|---:|---:|---:|
| 42 | 20.0817% | 11.5191% | 12.4399% |
| 7 | 19.5687% | 12.9829% | 13.8271% |
| 2026 | 22.7877% | 11.9446% | 15.0213% |
| 123 | 20.3608% | 13.4334% | 15.7859% |
| 1024 | 21.7191% | 14.0054% | 15.4226% |
| 평균 | **20.9036%** | **12.7771%** | **14.4994%** |

MIT-BIH에서 Q2에만 해당 module 행이 존재한다. Q0와 Q1에는 없다. 15개 run의 module별 발화율을 다시 가중 평균해 raw의 `rho_neo`, `rho_hippo`와도 대조했다. 모두 일치했다.

**수정 권고**

등록된 G2 label과 사후 관측을 구분한다.

> MIT-BIH Q2 query 활성은 등록 판정에서 확인하지 않았다. 결과 감사에서 test `neuron_energy.csv`의 module별 기록을 확인한 결과, Q2 query firing은 19.57–22.79%였다. 이는 사후 기술이며 등록 판정을 변경하지 않는다.

SHD의 0.001 경고 기준을 MIT-BIH에 소급 적용하지 않는다. SHD 문장에서도 12–16%가 validation 처음 256개의 값임을 밝혀야 한다.

### P2-2. MIT-BIH의 metric 이름과 SHD G2의 부호를 명확히 해야 한다

**근거**

- 등록문 81–85, 115, 203–212행
- `prompt_results_BO.md` 40–41, 48–52행
- M-summary 5–12행, S-summary 5–10행

MIT-BIH의 등록 metric은 test **macro-F1**이다. EN G1의 `accuracy difference`는 독자가 overall accuracy로 읽을 수 있다.

실제로 raw의 `overall_acc`로 Q1 − Q0를 별도 계산하면 **+0.03902 %p**다. 등록 macro-F1 차이인 **+0.2061 %p**와 다르다.

또한 KR / EN G2의 “Q2가 높았다(−1.14)”는 차감 순서를 생략해서 부호가 혼동된다.

- 등록 방향을 유지하면 `Q1 − Q2 = −1.140 %p`.
- Q2를 주어로 쓰면 `Q2 exceeded Q1 by 1.140 percentage points`.

같은 branch readout이라는 표현은 적절하다. 다만 `same parameters`는 같은 학습 weight를 썼다는 의미로 읽힐 수 있으므로 `same number of trainable parameters`가 정확하다. 두 모델은 각각 재학습했다.

### P2-3. 보고 전용 비교에 판정을 붙인 부분을 제거해야 한다

**근거**

- 등록문 133–136, 346행
- `prompt_results_BO.md` 43행
- `recompute/recompute_qa31.py` 92–96, 113–139, 161–165행
- `recompute/recompute_out.txt` 5–7, 12–18행
- `recompute/compare_qa31.py` 25–37, 46–47, 61–65행
- M-summary 16–22행, S-summary 12–18, 28–39행

“MIT-BIH에서 새 readout 셋 모두 평균이 F보다 낮다”는 정확한 기술이다. 이어지는 **“모두 no clear difference”는 Q2 − F까지 포함하므로 등록 규칙을 위반한다.**

더 중요한 문제는 coordinator 재계산 출력이다. 다음과 같은 판정이 실제로 남아 있다.

| 보고 전용 비교 | 재계산 출력에 남은 판독 |
|---|---|
| MIT-BIH Q2 − F | reverse bar only |
| MIT-BIH Q1 − L | not shown |
| MIT-BIH Q2 − Qs | not shown |
| SHD Q2 − F | bar only |
| SHD Q1 − L | reversed |
| SHD Q1 − D | shown |
| SHD macro-F1 G2 | reversed |

정식 judge는 이 비교들의 판정을 제거했다. coordinator의 `compare_qa31.py`는 보고 전용일 때 판정과 bar를 비교하지 않는다. 따라서 **381개 일치와 이 문제는 양립한다.**

**수정 권고**

> MIT-BIH에서 Q0, Q1, Q2의 평균 macro-F1은 모두 저장 F보다 낮았고, 각각 5 seed 중 4개에서 F가 높았다. 등록 비교인 G3와 G4는 모두 no clear difference이며 reverse bar only였다. Q2 − F는 −0.2573 %p로 보고 전용이다.

재계산 산출물을 공개할 경우에도 보고 전용 행의 verdict, bar, reading과 rounding flag는 제외해야 한다. 이번 감사에서는 해당 file을 수정하지 않았다.

### P2-4. SHD의 두 seed 기여와 C-c 함의는 관측 범위로 한정해야 한다

**근거**

- `prompt_results_BO.md` 43–44, 50, 56–57행
- 등록문 54–56, 128–131, 305–309행
- S-summary 9–10, 45–50행
- M-summary 9–14, 36–39행

“SHD G3 / G4 평균은 F의 두 seed에서 나온다”는 산술적으로 근거가 있다. 정확한 정답 수로 분해하면 다음과 같다.

| 비교 | seed 42 / 7 / 2026 평균 | seed 123 / 1024 평균 | 전체 평균 |
|---|---:|---:|---:|
| G3 Q1 − F | −0.8392 | +6.0733 | +1.9258 |
| G4 Q0 − F | −1.5901 | +7.1996 | +1.9258 |

G3의 정답 수 차이는 앞 세 seed 합계 −57개, 뒤 두 seed 합계 +275개다. G4는 각각 −108개, +326개다.

따라서 두 seed에서 관측된 큰 양의 차이가 전체 평균을 양수로 만든 것은 맞다. 다만 F의 학습 실패, checkpoint 선택 실패, 새 readout의 안정성 개선을 원인으로 확정할 수 없다.

seed 범위도 정확하다. Q0까지 함께 쓰는 편이 좋다.

| 조건 | SHD test accuracy 범위 | 폭 |
|---|---:|---:|
| F | 74.91–84.58 | 9.67 %p |
| Q0 | 79.95–83.88 | 3.93 %p |
| Q1 | 81.76–83.79 | 2.03 %p |
| Q2 | 82.33–84.63 | 2.30 %p |

이 분해는 결과를 본 뒤의 기술이다. seed를 사후 제외하거나 별도 판정을 내릴 근거로 사용하면 안 된다.

C-c에 대해서도 F의 관측 평균이 높고 추정 synaptic energy가 낮다는 설명은 가능하다. **projection 자체의 효과를 직접 비교하는 것은 G4뿐이다.** G3에는 query 입력과 마지막 soma 경로 변경도 포함된다.

권고 문장은 다음과 같다.

> MIT-BIH에서 F의 평균 macro-F1은 Q0와 Q1보다 높았고 추정 synaptic energy는 낮았다. 두 비교에서 F의 macro-F1 우위는 등록 기준으로 확인되지 않았다. 이 설정에서 projection을 추가한 Q0의 macro-F1 개선 근거도 얻지 못했다.

### P2-5. 평가 자료 사용 및 test 순회 횟수를 더 정확히 공개해야 한다

**근거**

- 등록문 81–93, 250–272행
- 등록 tag의 `classification/train.py` 231–241, 284–314, 324–333행
- 등록 tag의 `classification/train_shd_qa30.py` 280–299, 358–399행
- `code/rhythm_eval.py` 85–105행
- 설치된 `syops/engine.py` 42–69행

초안 3의 공개에는 다음 세 가지를 추가해야 한다.

1. **등록 전 평가 자료 사용**  
   MIT-BIH test 16개와 SHD validation 16개에서 CE backward 및 AdamW 1 step을 수행했다. 해당 weight는 폐기했다. 1-epoch smoke는 두 과제의 전체 test 성능을 계산했다.

2. **MIT-BIH의 VAL=0 의미**  
   30 epoch 동안 `best_log_0.csv`의 `val_*`는 test file에 대한 결과다. cosine schedule과 마지막 epoch weight를 사용하므로 이 값으로 checkpoint를 선택하지 않는다. test를 마지막에 처음 평가했다고 설명하면 안 된다.

3. **SHD의 test 순회 횟수**  
   등록문 93행의 “비용 측정용 순회는 따로 한 번 더”는 실제 code보다 한 번 적다. `rhythm_eval.final_test()`에서 성능 예측 후 syops가 dataloader를 다시 순회한다. 이후 `attention_ops()`가 별도로 전체 test를 순회한다.

즉 SHD는 **성능 평가 1회, syops 측정 1회, attention 연산 측정 1회**다. 성능 평가 한 번이라는 핵심 설명은 유지된다.

SHD gate 역시 공식 50-epoch F의 재현이 아니라 1-epoch F smoke의 재현임을 명시해야 한다.

### P2-6. 두 judge가 Q2 buffer의 실제 값을 확인한다는 설명은 틀렸다

**근거**

- 등록문 293–296, 342행
- M-judge 500–523행
- S-judge 354–371, 562–578행
- `code/check_qa31_build.py` 391–399, 439–455행
- 등록 tag의 `classification/neurons.py` 258–271행

두 judge는 실제로 다음을 확인한다.

- state dict의 key, shape, dtype signature
- Q2에만 `q_lif.neuron.tau`, `q_lif.neuron.b`가 존재하는지
- floating tensor의 유한성
- 평가 대상 projection의 모양과 양의 제곱합

하지만 **저장된 `tau`가 2이고 `b`의 원소가 1인지 확인하는 값 비교는 없다.** 동일 shape와 dtype을 유지한 유한한 다른 값은 이 검사를 통과할 수 있다.

빌드 점검의 초기 상태 비교와 수식 재현, SHD training 시작 시점의 LIF 설정 검사는 별도로 존재한다. 이것들은 실제로 학습된 checkpoint의 buffer 값 재검증과 범위가 다르다.

또한 judge는 저장 확률이 raw metric과 맞는지 확인하지만, 정식 15개 SHD checkpoint를 직접 재추론하여 저장 확률과 대조하지 않는다. b10의 재추론은 smoke에 한정된다.

**현재 결과에 잘못된 buffer가 있었다는 증거는 없다.** 공개 문구를 실제 검사 범위로 좁히는 사안이다.

### P2-7. joint judge의 독립적인 fail-closed 범위가 등록문보다 좁다

**근거**

- 등록문 145–152, 337행
- J-judge 84–108, 119–141, 169–205행
- M-judge 543–567행
- `code/scripts_qa31_driver.sh` 93–105, 170–174, 184–201행
- `results/flif-v1-qa31/direction.json` 55–58행

joint judge는 두 judge를 다시 실행하고 decision JSON의 전체 내용을 비교한다. 이 부분은 올바르다.

다만 다음 세 가지는 구분해야 한다.

| 등록문이 설명한 검사 | 실제 구현 |
|---|---|
| 현재 HEAD = 등록 tag | joint는 전달받은 `--sha`와 tag를 비교한다. 실제 HEAD 비교는 driver가 담당한다. |
| weight 목록 필수 | joint의 `--weights`는 optional이다. |
| 80개 전체 목록 강제 | driver가 80개를 확인한다. joint는 제출된 목록의 hash와 judge가 사용하는 46개 weight의 포함 여부를 확인한다. |

SHD의 `manifest.json` 전체를 다시 읽어 제출본과 비교하는 절차도 없다. 새로 생성한 manifest의 checkpoint hash 등을 weight 목록과 대조하는 구조다.

**이번 실행에서는 driver가 누락된 조건을 충족했다.** 실제로 80개가 전달됐고, 46개 평가 관련 weight가 포함됐으며 아래의 별도 hash 대조도 모두 통과했다.

따라서 “등록 driver와 joint judge를 합친 실행에서 확인했다”로 쓰는 것이 정확하다. 독립적으로 호출한 joint judge 자체가 모든 조건을 강제한다고 쓰면 안 된다.

### P2-8. 등록문의 Python 실행 환경 설명을 정정해야 한다

**근거**

- 등록문 7, 13, 238–246, 357행
- 등록 tag의 `classification/scripts/run_mitbih4.sh` 128, 308–314행
- 등록 tag의 `classification/scripts/run_shd_qa30.sh` 24, 58행
- `code/scripts_qa31_driver.sh` 136–140, 177–195행
- `log/flif-v1-qa31-pool.log` 2–4행

등록문은 실행을 `python -I -B`라고 설명한다. 실제 등록 runner의 학습 호출은 다음과 같다.

- MIT-BIH는 `$PY ./train.py`
- SHD는 `$PY ./train_shd_qa30.py`

`-I -B`는 driver의 judge 및 precheck 호출에 들어간다. 기본 학습 호출까지 동일한 Python isolation flag가 적용됐다고 확인할 근거는 없다.

또한 driver에서 `check_qa31_cmd.sh` 전체를 다시 실행하지 않는다. `--precheck`는 등록 code 범위와 blob 등을 검증하지만 k0a–kn 전체 재실행과는 다르다.

등록 tag의 실제 diff와 BO 사본이 일치하고 gate도 통과했으므로 학습 code가 달랐음을 의미하지는 않는다. 실행 재현성 설명을 정확하게 고치면 된다.

---

## P3 — 사소한 수정 4건

### P3-1. MIT-BIH Q1 / L energy 비가 이중 반올림됐다

**근거:** `prompt_results_BO.md` 22행, M-summary 21행, MIT-BIH decision JSON 168–169행.

\[
\frac{37.628}{7.814}
=\frac{18814}{3907}
=4.815459431789\ldots
\]

소수점 세 자리 기준 **4.815×**다. 초안의 4.816×는 4.8155×에서 다시 반올림한 값이다.

나머지 초안의 주요 수치에서 같은 종류의 오류는 발견하지 못했다.

### P3-2. SHD cell 평균과 speaker subset은 반올림된 raw 값을 사용한다

**근거:** S-judge 598–619, 766–775행, SHD `decision.json` 37, 223–325, 438, 476행.

G1–G4의 정식 accuracy 차이는 정확한 count로 계산한다. 반면 cell 평균과 `acc_unseen45` 보고용 차이는 6자리 raw accuracy에서 계산한다.

예를 들어 JSON의 Q0와 Q1 cell accuracy는 각각 82.68552%, 82.68554%다. 정확한 count로는 두 모델 모두 다음과 같다.

\[
100\times\frac{9360}{5\times2264}
=82.6855123675\ldots\%.
\]

따라서 G1 평균이 정확히 0이라는 설명이 맞다. JSON의 cell 평균을 다시 빼면 생기는 0.00002 %p는 출력 정밀도 때문이다.

speaker subset 역시 exact count와 현재 출력 수준에서 동일하게 반올림된다.

### P3-3. SHD bar withheld 및 보고 전용 flag의 경계 동작을 명시해야 한다

**근거:** 등록문 121–124, 346행, S-judge 590–638, 749–763행, `code/test_summarize_qa31_shd.py` 465–472행.

메모리 안에서 경계 사례를 추가 시험했다.

| 5 seed 각각의 정답 수 차이 | energy 비 | verdict | bar A | reading |
|---|---:|---|---|---|
| +3 | 1.5 | no clear difference | withheld | bar withheld |
| +12 | 1.5 | better | withheld | shown |

등록문 124행은 bar가 바뀌면 reading이 `bar withheld`라고 포괄적으로 적었다. 실제 구현은 확정된 better / worse를 먼저 적용한다. 공동 방향을 accuracy verdict에서 계산한다는 핵심 규칙은 정확하다.

또한 SHD `report_acc()`가 내부적으로 `cmp_acc()`를 호출해 보고 전용 비교에서도 경계에 걸리면 전역 `FLAGS`에 항목이 남는다. 가상 사례에서 이를 재현했다. MIT-BIH는 이런 flag를 삭제한다.

이번 실행의 SHD `flags`는 빈 목록이므로 현재 결과에 영향은 없다.

### P3-4. driver의 dequeue 실패 처리에 작은 예외가 남았다

**근거:** 등록문 286–291행, `code/scripts_qa31_driver.sh` 74–82, 157–167행.

`grep | head | cut` 뒤 `|| :`가 있어 queue의 첫 유효 행을 찾는 과정에서 발생한 일부 읽기 오류를 빈 queue와 구별하지 못한다. 이 경우 worker가 반드시 exit 3이 된다는 설명은 성립하지 않는다.

뒤의 job 수, 상태, 등록 목록 일치 검사가 누락된 job을 잡는 구조다. 실제 실행에서 누락이나 중복은 없었다.

---

## 1. 독립 수치 재현

판정기와 coordinator 재계산 함수를 호출하지 않고 raw parser, 조건 선택, 유리수 연산, bar 및 방향 label 계산을 별도로 구현했다. 이후 양쪽 JSON과 대조했다.

seed 순서는 모두 42 / 7 / 2026 / 123 / 1024다.

### 1.1 저장 행 선택

등록 tag에서 직접 읽은 저장 raw file 5개와 BO의 해당 사본은 byte 단위로 일치했다.

| 과제 | 조건 | raw file 구분 | 선택 행 | sha |
|---|---|---|---|---|
| MIT-BIH | F | rd | 15, 33, 51 | `ebcf18399` |
| MIT-BIH | F | qa15t | 6, 11 | `6de61f99b` |
| MIT-BIH | L | qa16t | 10, 8, 11, 14, 15 | `f96bcf639` |
| MIT-BIH | Qs | qa29t | 3, 5, 2, 7, 10 | `f3b081f37` |
| SHD | F | qa30 | 7, 11, 17, 22, 28 | `72a795f44` |
| SHD | L | qa30 | 8, 13, 21, 24, 30 | `72a795f44` |
| SHD | D | qa30 | 1, 6, 14, 19, 27 | `72a795f44` |

MIT-BIH 조건 이름은 각각 `rd_pop_lif_memd`, `rd_pop_lif_memd_lf`, `rd_pop_lif_spk`다. `pe=0`, `val=0`, epoch 30을 확인했다. SHD는 `pe=0`, epoch 50이다.

MIT-BIH 저장 행의 content hash도 재계산했다.

- rd F — `16f6e8701c82…`
- qa15t F — `338937e9c6eb…`
- qa16t L — `e7a7242f02ec…`
- qa29t Qs — `07365ad3645c…`

등록문 99–111행, M-judge 129–134, 262–303행의 값과 일치한다. SHD qa30의 file hash `2da96542e1ea…`도 일치한다.

### 1.2 MIT-BIH

**근거:** `raw/mitbih_qa31t_raw.txt` 1–15행과 위 저장 행, M-summary 9–22행.

| 비교 | seed별 macro-F1 차이 (%p) | 평균 | + / − | energy 비 | bar A/B | reading |
|---|---|---:|---:|---:|---|---|
| G1 | +0.0070 / −0.0717 / +0.2392 / +0.3213 / +0.5347 | +0.2061 | 4/1 | 2.45935 | below / below | not shown |
| G2 | +0.1459 / +0.0390 / −0.0197 / +0.1156 / +0.4062 | +0.1374 | 4/1 | 1.00149 | pass / below | bar only |
| G3 | −0.5555 / −0.3807 / −0.2020 / −0.2710 / +0.8097 | −0.1199 | 1/4 | 4.79338 | below / pass | reverse bar only |
| G4 | −0.5625 / −0.3090 / −0.4412 / −0.5923 / +0.2750 | −0.3260 | 1/4 | 1.94904 | below / pass | reverse bar only |

네 비교의 verdict는 모두 `no clear difference`다.

각 gap을 ±0.0001 %p, 각 조건의 energy를 반대 방향으로 ±0.005 µJ 이동해 4 corner를 정확한 유리수로 계산했다.

| 비교 | 평균 차이 범위 (%p) | energy 비 범위 | 결과 |
|---|---:|---:|---|
| G1 | +0.2060–+0.2062 | 2.458216–2.460477 | stable |
| G2 | +0.1373–+0.1375 | 1.001224–1.001757 | stable |
| G3 | −0.1200–−0.1198 | 4.789688–4.797068 | stable |
| G4 | −0.3261–−0.3259 | 1.947167–1.950924 | stable |

G3는 bar B의 −0.1에 비교적 가깝지만 반올림 때문에 판정이 바뀌지 않는다.

**보고 전용**

| 비교 | seed별 차이 (%p) | 평균 | + / − | energy 비 |
|---|---|---:|---:|---:|
| Q2 − F | −0.7014 / −0.4197 / −0.1823 / −0.3866 / +0.4035 | −0.25730 | 1/4 | 4.78624 |
| Q1 − L | −0.1784 / +0.1003 / +0.0575 / −0.4481 / +0.0904 | −0.07566 | 3/2 | 4.81546 |
| Q2 − Qs | −0.2280 / +0.3208 / −0.4120 / +0.2328 / +0.0599 | −0.00530 | 3/2 | 4.26276 |

### 1.3 SHD

**근거:** `raw/shd_qa31_raw.txt` 1–15행, `raw/stored_flif-v1-shd-qa30_raw.txt`의 위 선택 행, S-summary 7–18행.

6자리 accuracy에서 정답 수를 복원하고 2,264로 나눴을 때 반자리 이내인지 확인했다.

| 비교 | seed별 정답 수 차이 | 평균 (%p) | + / − | energy 비 | bar A/B | reading |
|---|---|---:|---:|---:|---|---|
| G1 | +62 / −19 / +8 / −48 / −3 | 0 정확히 | 2/3 | 1.100076 | below / below | not shown |
| G2 | +8 / −38 / −10 / −65 / −24 | −1.139576 | 1/4 | 0.999226 | below / pass | reversed |
| G3 | −22 / −17 / −18 / +107 / +168 | +1.925795 | 2/3 | 1.138397 | pass / below | bar only |
| G4 | −84 / +2 / −26 / +155 / +171 | +1.925795 | 3/2 | 1.034835 | pass / below | bar only |

G2는 정답 수 차이 합계 −129개다.

\[
\overline d_{G2}=\frac{-129\times100}{5\times2264}
=-\frac{645}{566}\ \%p.
\]

평균 −0.5 이하, 음수 4개를 만족한다. SHD G2의 `worse`와 `reversed`는 확정된다.

energy ±0.0000005 µJ를 적용한 네 비교의 bar는 모두 stable이다. G1의 energy 비 상한도 1.100076359에 불과하다. **G1 bar A 실패는 accuracy 평균이 0인 데서 발생한다.**

**보고 전용**

| 비교 | seed별 차이 (%p) | 평균 | + / − | energy 비 |
|---|---|---:|---:|---:|
| Q2 − F | −1.3251 / +0.9276 / −0.3534 / +7.5972 / +8.4806 | +3.065371 | 3/2 | 1.139279 |
| Q1 − L | −2.8269 / −0.9717 / +2.2968 / −1.9876 / −1.4576 | −0.989399 | 1/4 | 1.137152 |
| Q1 − D | +13.8693 / +9.5848 / +6.3604 / +5.6537 / +11.2191 | +9.337456 | 5/0 | 1.399847 |

**speaker 4 / 5 및 macro-F1**

| 비교 | speaker 4 / 5 accuracy 평균 (%p), exact count | + / − | macro-F1 평균 (%p) | + / − |
|---|---:|---:|---:|---:|
| G1 | +0.152174 | 2/3 | −0.08778 | 2/3 |
| G2 | −1.108696 | 1/4 | −1.26980 | 1/4 |
| G3 | +2.402174 | 2/3 | +1.80326 | 2/3 |
| G4 | +2.250000 | 3/2 | +1.89104 | 3/2 |

S-summary 32–39행과 표시 정밀도에서 일치한다. 보고 전용이다.

### 1.4 Cell 평균

| 조건 | MIT-BIH macro-F1 (%) | MIT-BIH syn µJ | SHD accuracy (%) | SHD syn µJ |
|---|---:|---:|---:|---:|
| F | 91.59204 | 7.850 | 80.75972 | 216.25359 |
| Q0 | 91.26604 | 15.300 | 82.68551 | 223.78673 |
| Q1 | 91.47214 | 37.628 | 82.68551 | 246.18249 |
| Q2 | 91.33474 | 37.572 | 83.82509 | 246.37313 |
| L | 91.54780 | 7.814 | 83.67491 | 216.49048 |
| Qs | 91.34004 | 8.814 | — | — |
| D | — | — | 73.34806 | 175.86391 |

MIT-BIH `rho_neo`도 F 0.0851574, Q0 0.0527452, Q1 0.0480128, Q2 0.0506036으로 초안과 일치했다.

### 1.5 SHD Q2 활성과 checkpoint 선택

`runs/flif-v1-shd-qa31__Q2_pe0_seed*/diag.csv`에서 `epoch=-1`을 구분하고, `best_log_0.csv`에서 처음으로 validation accuracy가 최고가 된 epoch를 직접 선택했다.

| seed | 선택 epoch | diag.csv 행 | q_lif firing |
|---|---:|---:|---:|
| 42 | 22 | 25 | 0.124399 |
| 7 | 21 | 24 | 0.138271 |
| 2026 | 19 | 22 | 0.150213 |
| 123 | 42 | 45 | 0.157859 |
| 1024 | 22 | 25 | 0.154226 |

최솟값도 등록 문턱 0.001의 124배 이상이다. 경고 없음이 맞다.

SHD 15개 run 모두 50 epoch가 존재하고, diag와 epoch log의 validation accuracy가 출력 정밀도에서 일치했다. Q2만 지정 열을 정확히 한 번 갖고 있으며 모든 `fr:`와 `silent:` 값이 범위 안에 있다.

실제 tie 사례도 확인했다. Q1 seed 1024의 `best_log_0.csv` 24, 26행은 epoch 22와 24에서 모두 0.735187이다. `best_epoch.txt`는 등록대로 22를 선택했다.

### 1.6 confusion matrix 및 원본 접근 한계

32개 run의 confusion matrix에서 전체 정답 수와 macro-F1을 복원했다. 모두 raw와 6자리 출력 정밀도에서 일치했다.

요청한 네 SHD 사례는 다음과 같다.

| 조건 | seed | 정답 수 / 2,264 | accuracy |
|---|---:|---:|---:|
| Q1 | 7 | 1,876 | 82.8622% |
| Q2 | 7 | 1,914 | 84.5406% |
| Q1 | 123 | 1,851 | 81.7580% |
| Q2 | 123 | 1,916 | 84.6290% |

근거는 각 run의 `confusion_matrix.csv` 2–21행과 `final+result.csv` 2행이다. SHD 원 dataset의 test label별 표본 수도 confusion matrix의 행 합계와 일치했다. 15개 run의 화자별 accuracy에서 복원한 정답 수도 전체와 speaker 4 / 5 집계에 일치했다.

**접근 한계:** 감사 sandbox에서 원본 `/dev/shm/claude_scratch_29521dc8/wt-qa31run`이 보이지 않았다. sandbox 밖 원본 경로의 읽기 전용 조회 승인 요청도 `approval request failed`로 거부됐고 추가 사유는 제공되지 않았다. 접근 가능한 다른 위치에서도 qa31 `test_probs.npz` 사본을 찾지 못했다.

따라서 나는 원본 확률의 argmax 재계산, 실제 checkpoint의 tensor 값 검사, W1 share의 원본 재계산은 하지 못했다. S-judge 499–512행에서 확률과 label 및 정답 수, macro-F1을 검증하는 실제 code는 확인했다.

### 1.7 coordinator 재계산과 대조

`recompute/compare_qa31.py`를 읽기 전용으로 재실행했다.

> 381 values match, 0 differ

결과가 그대로 재현된다. 나의 별도 계산도 두 JSON의 공통 수치, 등록 판정, bar, reading, 활동 및 방향 label과 일치했다.

다만 381개는 비교 함수의 성공 횟수다. 독립적인 381개 실험 결과를 의미하지 않는다. `compare_qa31.py` 40–78행을 보면 다음 항목은 비교 범위 밖이다.

- SHD speaker 4 / 5의 gap
- W1 share의 원본 계산
- artifact 및 manifest의 전체 hash
- 보고 전용 행에 잘못 붙은 판정
- label 문장 전체의 의미

따라서 “381개 비교 항목이 일치했다”가 적절하다.

---

## 2. 판정기와 공동 label 검사

| 검사 | 근거 | 감사 결과 |
|---|---|---|
| MIT-BIH 정확한 4-corner | M-judge 615–678행 | 등록과 일치 |
| SHD exact count 및 양방향 bar | S-judge 160–173, 583–613행 | 현재 수치에서 일치 |
| G2 reversed 문장 | M-judge 708–716, S-judge 671–681행 | soma 유지 1단계로 한정 |
| SHD 저활성 경고 | S-judge 529–561, 641–647, 675–677행 | 문턱과 label 제한 일치 |
| G1 정보·용량·soma 경로 | M-judge 695–705, S-judge 660–668행 | 세 가지 동시 변경을 명시 |
| G3 = G1 + G4 | M-judge 777–780, S-judge 764–765행 | 두 과제 모든 seed에서 성립 |
| 공동 방향 | J-judge 54–81, 144–155행 | G1 accuracy verdict만 사용 |
| JSON 재계산 | J-judge 100–108, 185–198행 | 두 judge 재실행 후 전체 JSON 대조 |

공동 방향은 MIT-BIH의 가능한 G1 verdict 4개와 SHD의 가능한 verdict 3개를 조합한 **12가지 경우를 메모리에서 추가 시험**했다. SHD의 reading을 `bar withheld`, Q2 activity를 `low activity`로 바꿔도 등록된 방향 규칙은 모두 유지됐다.

SHD 저활성 분기도 0, 0.00099, 0.001, 0.25로 시험했다. 앞 두 값은 저활성, 뒤 두 값은 pass였다.

다만 저활성 시에도 기계적인 G2 reading은 유지되고 spike label에 제한이 붙는 구조다. §5의 구분과 맞지만, 실제 저활성 사례를 paper에 옮길 때는 §7에 따라 방향성 해석을 생략해야 한다.

이번 공동 결과는 다음과 같이 확정된다.

| 과제 | G1 verdict | 방향 입력 |
|---|---|---|
| MIT-BIH | no clear difference | not shown |
| SHD | no clear difference | not shown |

**공동 방향은 `not shown`이다.** SHD G2의 reversed는 이 label을 바꾸지 않는다.

## 3. Driver 및 실행 무결성

### 3.1 등록 tag와 학습 code

Git 저장소에서 등록 tag를 직접 확인했다.

| 항목 | 감사 결과 |
|---|---|
| 등록 commit | `a35181d8b700a927f46d497463c0c054c5e6c536` |
| 부모 commit | `8a95ef8fe3bf62bcb2c511082a2cd72951165f8b` |
| commit 시각 | 2026-12-24 01:09:18 KST |
| 첫 job 시작 | 01:09:50 KST |
| worktree 기록 | 등록 commit의 detached HEAD |
| `code/run_worktree_status.txt` | 0 byte |
| 학습 변경 8개 | 등록 `TRAIN_BLOBS`와 모두 일치 |
| 공유 code diff 8개 | Git에서 직접 추출한 diff와 모두 일치 |
| 새 비학습 file 12개 | 등록 tag와 BO 사본 모두 byte 일치 |
| 나머지 변경 | 등록문 관련 문서 2개만 존재 |

등록문 사본도 해당 commit의 `docs/MODI_PROJECT_LOG.md`에 포함된 본문과 일치했다.

MIT-BIH train/test CSV와 SHD dataset NPZ의 실제 SHA256도 접근 가능한 원 dataset에서 다시 계산해 등록 pin과 대조했다. 세 개 모두 일치했다.

30개 정식 run의 `logargs.txt`에서 읽을 수 있는 manifest base 값과 seed 및 `neo_qform`도 대조했다. 불일치가 없었다.

`code/scripts_qa31_driver.sh` 93–105, 124, 152, 156, 181, 186, 190, 198행에서 HEAD와 tracked 상태를 반복 검사하는 것을 확인했다. 다만 이는 특정 시점의 검사다. 실행 도중 일시적으로 변경했다가 복구된 모든 가능성까지 배제하는 기록은 아니다.

### 3.2 Job과 slot

`log/flif-v1-qa31-pool.log` 1–17, 138–139, 277–279행과 두 stage log 전체, `results/flif-v1-qa31-jobs-s1.txt` 1–2행 및 `s2.txt` 1–30행을 대조했다.

| 검사 | stage 1 | stage 2 |
|---|---:|---:|
| 등록 job | 2 | 30 |
| START | 2 | 30 |
| DONE(rc=0) | 2 | 30 |
| RESULT | 2 | 30 |
| 누락 / 중복 | 0 / 0 | 0 / 0 |
| 시작 | 01:09:50 | 01:20:17 |
| 종료 | 01:20:14 | 03:25:22 |

각 job의 START와 DONE에서 GPU 번호도 일치한다. 두 stage log는 각각 pool log에 정확히 한 번 포함돼 있다. RESULT 문자열은 raw 사본과 일치했다.

stage 2에서 GPU 0 / 1 / 2 / 3의 실제 job 수는 7 / 7 / 7 / 9였고, 최대 동시 job 수는 각각 **5 / 5 / 5 / 5**였다. 처음 15개 START는 모두 SHD다. 등록 R20과 일치한다.

`libtinfo.so.6: no version information available` 경고가 job마다 한 번씩 있다. 32개 모두 정상 종료됐고 이 경고가 학습 결과를 바꿨다는 증거는 없다.

### 3.3 Gate

| gate | 직접 비교한 기준 | 비교 결과 |
|---|---|---|
| MIT-BIH F 42 | `raw/stored_flif-v1-mitbih-rd_raw.txt` 15행 | 39 field 일치 |
| SHD F 42 | 등록 tag의 `results/flif-v1-shd-qa30-smoke/raw.txt` 1행 | 35 field 일치 |

두 행 모두 전체 key 집합이 같고, 실제로 값이 달랐던 field는 정확히 `time_s`, `sha`, `dir` 세 가지였다.

M-judge 570–600행, S-judge 285–316행에서 문자열 단위의 직접 비교를 수행한다. SHD smoke 기준 file hash도 `a938342727f39365…`로 확인했다.

### 3.4 Weight 목록과 manifest

| 대조 항목 | 결과 |
|---|---:|
| weight 목록과 32개 run의 상대경로·SHA256 | 80 / 80 일치 |
| MIT-BIH decision의 `best+model.pt` hash | 16 / 16 일치 |
| SHD manifest의 `checkpoint.pth` hash | 15 / 15 일치 |
| SHD manifest의 `best+model.pt` hash | 15 / 15 일치 |
| SHD manifest의 `config.pt` hash | 15 / 15 일치 |
| SHD manifest의 `test_probs.npz` hash | 15 / 15 일치 |
| SHD `diag.csv` 실제 사본의 재계산 hash | 15 / 15 일치 |
| SHD 신규·저장 raw의 실제 hash | 2 / 2 일치 |

근거는 `results/flif-v1-qa31-weights.sha256` 1–80행, `runs/*/artifact_sha256.txt`, SHD `manifest.json` 1–126행, MIT-BIH decision JSON 16–41행이다.

원본 binary의 hash를 새로 계산한 결과로 오해해서는 안 된다. binary에 대해서는 제공된 서로 다른 hash 기록의 일치 여부를 검증했다.

## 4. 예상 채점

**7 / 12가 맞다.** 등록문 224–236행의 표에서 bar를 과제별 한 항목으로 묶고, 공동 label을 한 항목으로 세는 방식이다.

| 예상 | MIT-BIH | SHD |
|---|---|---|
| G1 | 적중 | 실패 |
| G2 | 적중 | 실패 |
| G3 | 적중 | 실패 |
| G4 | 적중 | 적중 |
| bar | 적중 | 실패 |
| Q2 활성 | 해당 없음 | 적중 |
| 과제별 소계 | 5 / 5 | 2 / 6 |
| 공동 supported 예상 | colspan | 실패 |

공동 label까지 합치면 7 / 12다.

MIT-BIH의 G1, G3, G4 bar A를 각각 한 항목으로 분리하면 9 / 14가 된다. 이 방식도 계산상 맞지만, energy 조건이 크게 겹치는 MIT-BIH 예측의 비중이 커진다.

가장 정직한 표기는 다음과 같다.

> smoke 관측 후 예상의 적중은 등록표의 항목 단위로 7/12였다. Accuracy verdict는 5/8, 과제별 bar 예상은 1/2, Q2 활성은 1/1, 공동 방향은 0/1이었다.

§8에는 채점 가중치 자체까지 명시돼 있지 않으므로 “등록표의 항목 단위로 집계”라고 밝히면 충분하다. G3, G1, G4와 공동 방향 사이의 의존성도 있으므로 이 비율에 통계적 의미를 부여하지 않는다.

## 5. 읽기 초안의 해석 감사

| 초안 항목 | 감사 의견 |
|---|---|
| 공동 `not shown` | 유지. 두 과제의 G1으로 2단계 정확도 동기를 확보하지 못했다. |
| SHD G2 reversed | 유지. 차감 순서, soma 유지, validation firing의 측정 범위를 명시한다. |
| 사용자 2단계 선택과 반대 방향 | “1단계에서 관측된 방향”까지는 허용 가능하다. 2단계 선택을 반박했다는 의미를 피하기 위해 결과 문장에서는 생략을 권한다. |
| 느린 branch 예상 실패 | “예상한 G1 성능 개선이 나타나지 않았다”가 정확하다. 정보의 존재 여부 자체는 이 결과로 결정할 수 없다. |
| MIT-BIH 세 readout 평균이 F보다 낮음 | 유지. Q2 − F를 보고 전용으로 구분한다. |
| SHD F 두 seed의 기여 | P2-4의 산술 분해와 함께 유지한다. |
| seed 범위가 좁음 | 기술 가능. Q0를 포함하고 안정성 개선 주장은 하지 않는다. |
| C-c 함의 | 관측 평균과 추정 energy의 차이까지 허용한다. F의 우위나 projection의 일반적 무용성은 확인되지 않았다. |
| 2단계 spike query 대조 | 별도 후속 설계 제안으로 적절하다. 2단계에서의 효과 크기나 방향을 예측하는 근거로 승격하지 않는다. |
| W1 τ32 share | SHD JSON에서 Q1 0.3810–0.4087, Q2 0.3844–0.4076을 확인했다. 기능적 시간척도 선택 주장은 금지한다. |
| contribution 등급 유지 | 등록문 222행에 부합한다. |
| C7 별도 제거 결정 | 이번 BO 자료로는 별도 사용자 원문을 독립 확인할 수 없다. 등록 tag의 PAPER_DRAFT 410행에는 여전히 C7이 있다. 별도 결정의 기록 위치를 인용하고 qa31 결론과 분리한다. |

### 추가로 공개할 만한 불리한 관측

첫째, **MIT-BIH Q2 − Qs는 −0.0053 %p인데 synaptic energy 비는 4.263×**다. 새 branch spike readout이 저장 spike-projected query보다 얻은 관측 평균 차이는 거의 0이다. 보고 전용 범위에서 명시할 가치가 있다.

둘째, **SHD G2는 unseen speakers 4 / 5에서도 −1.109 %p, 1 / 4**다. 전체 accuracy와 macro-F1의 관측 방향이 이 부분집합에서도 같다. 추가적인 독립 근거로 세지 않는다.

셋째, SHD에서 Q2의 요청된 spike 효과를 비용 측면에서 설명하려면 별도의 attention 추정치도 함께 공개하는 것이 좋다. SHD `decision.json` 466, 504, 574행의 `attn_uJ_aux`와 각 `attn_ops.csv`를 재계산했다.

| 조건 | syops synaptic µJ | 별도 attention µJ |
|---|---:|---:|
| Q0 | 223.7867 | 0.7408 |
| Q1 | 246.1825 | 0.7454 |
| Q2 | 246.3731 | 0.1872 |

Q2는 W1 projection 비용을 유지하면서 별도 attention 연산 추정치는 작았다. 이 결과만으로 전체 추론 energy나 실제 시간·메모리의 우위를 판정할 수 없다.

마지막으로, 사후 탐색으로 MIT-BIH의 `f1_3`도 확인했다. F 대비 평균 차이가 Q0 −1.3810, Q1 −0.7680, Q2 −0.8220 %p였으며 세 경우 모두 4개 seed에서 F가 높았다. 해당 class는 confusion matrix 기준 241개다. 이 값은 등록 비교에 포함되지 않은 관측이므로 본문에 추가한다면 사후 분석으로 표시한다.

---

## 6. 고친 KR / EN 문장 제안

### KR — G1과 공동 방향

> MIT-BIH(11 tokens)와 SHD(10 ms bins 100개)에서 relative position bias를 끄고 각 구성을 5 seed로 재학습했다. 마지막 Neocortex 층의 네 branch state를 learned projection과 BN으로 읽는 Q1과 soma membrane을 같은 방식으로 읽는 Q0 사이에서 등록 기준에 따른 성능 차이는 확인되지 않았다. Q1 − Q0의 평균 차이는 MIT-BIH test macro-F1에서 +0.206 %p, SHD test accuracy에서 정확히 0 %p였다. 두 구성은 입력 정보, projection 용량, 마지막 soma의 integration 및 reset 경로 사용 여부가 함께 다르다. 이 결과로 동등성을 주장할 수 없다.
>
> 등록된 2단계 방향 label은 **not shown**이다. 1단계 결과에서 branch readout의 성능 개선 근거를 확보하지 못했다. 사용자가 2단계를 선택하면 soma 제거와 branch 발화 구조를 별도로 사전 등록해 탐색한다.

### KR — G2

> Soma를 유지한 1단계의 SHD에서 동일한 branch readout에 query LIF를 추가한 Q2가 graded query를 사용하는 Q1보다 test accuracy가 높았다. Q1 − Q2는 평균 −1.140 %p였고 5 seed 중 4개에서 Q2가 높아 등록 판정은 reversed였다. 선택된 checkpoint에서 validation 처음 256개의 Q2 query firing은 12.44–15.79%였다. 이 결과를 soma를 제거한 2단계의 spike 효과로 외삽하지 않는다.
>
> MIT-BIH의 Q1 − Q2 test macro-F1은 평균 +0.137 %p였으며 등록 기준에 따른 차이는 확인되지 않았다. Bar A만 통과했다. Q2 query 활성은 등록 판정에서 확인하지 않았다. 결과 감사에서 별도로 확인한 test firing은 19.57–22.79%였다.

### KR — G3 / G4 및 C-c

> 저장 기준 F에 대한 Q1과 Q0의 평균 차이는 각각 MIT-BIH macro-F1에서 −0.120, −0.326 %p였고 SHD accuracy에서 +1.926, +1.926 %p였다. 네 비교 모두 등록 기준에 따른 성능 차이는 확인되지 않았다. MIT-BIH에서는 F 방향의 bar B만, SHD에서는 Q1 또는 Q0 방향의 bar A만 통과했다. SHD에서 두 비교의 양의 평균은 seed 123과 1024의 큰 양의 차이에 의존했다. G3는 seed별로 G1과 G4의 합이므로 독립적인 근거로 세지 않는다.
>
> MIT-BIH에서 Q0와 Q1의 추정 synaptic energy는 F의 각각 1.95배와 4.79배였다. 이 설정에서는 두 projection readout의 macro-F1 개선을 확인하지 못했다.

### EN — G1

> With relative position bias disabled, we retrained each configuration over five seeds on MIT-BIH (11 tokens) and SHD (100 bins of 10 ms). Under the preregistered decision rule, we found no clear performance difference between Q1, which reads the four branch states of the last Neocortex layer through a learned projection and BN, and Q0, which reads the soma membrane through a learned projection and BN. The mean Q1 − Q0 difference was +0.206 percentage points in test macro-F1 on MIT-BIH and exactly zero in test accuracy on SHD. The configurations differ jointly in input information, projection capacity, and whether the final soma's integration and reset path contributes to the task loss. These results do not establish equivalence.

### EN — G2

> In stage 1, with the soma retained, Q2 added a query LIF to the branch readout used by Q1. On SHD, Q2 exceeded Q1 by 1.140 percentage points in mean test accuracy and scored higher in four of five seeds, yielding the preregistered reading of reversed for Q1 − Q2. Query firing in Q2 ranged from 12.44% to 15.79% on the first 256 validation samples at the selected checkpoints. The effect of query spiking in the proposed soma-free architecture remains untested.
>
> On MIT-BIH, the mean Q1 − Q2 difference in test macro-F1 was +0.137 percentage points, with no clear difference under the preregistered rule. Only adoption bar A was met. The preregistered analysis did not assess Q2 query activity on MIT-BIH. A post hoc inspection of the per-module test records found query firing rates of 19.57–22.79%.

### EN — G3 / G4

> Relative to the stored reference F, the mean differences for Q1 and Q0 were −0.120 and −0.326 percentage points in MIT-BIH macro-F1 and +1.926 and +1.926 percentage points in SHD accuracy, respectively. None of the four comparisons met the preregistered criterion for a clear performance difference. On SHD, the positive means depended on the large positive differences at seeds 123 and 1024. G3 equals G1 plus G4 within each seed and therefore provides no independent evidence.