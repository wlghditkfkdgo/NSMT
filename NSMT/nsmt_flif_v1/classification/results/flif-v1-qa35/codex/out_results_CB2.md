## 1. 판정

**수정 후 사용.**

CB의 P1 네 건은 모두 닫혔다. 이번 감사에서 지정된 주요 수치 **55/55개가 일치**했고, 등록된 수치·판정의 불일치는 발견하지 못했다.

- CB 19건 중 **닫힘 14건, 부분 5건, 안 닫힘 0건**이다.
- 새 지적은 **P1 0건 / P2 6건 / P3 4건**이다.
- 공동 label `not supported`, 예상 적중 5/13, 기준 모델 F 유지, 기존 paper 주장 문장·등급 유지가 타당하다.
- 재학습이나 효율 재측정이 필요한 오류는 발견하지 못했다. 수정 대상은 결과 기록과 독립 재계산의 검사 범위다.

CPU에서 Python 표준 library로 원 행·CSV·JSON을 독립 재계산했다. v1·v2와 baseline 생성 코드의 재현에는 입력 경로를 메모리에서 연결하고 파일 출력 부분을 제외했다. 음성 검사도 메모리에서만 수행했다. 파일 생성·수정, GPU 작업, 학습, 평가는 하지 않았다.

### 근거 약칭

수정본은 `in/mine/`, 원자료는 `in/cb_in/` 기준이다.

| 약칭 | 파일 |
|---|---|
| E | `qa35_results_entry.md` 수정본 |
| N | `n80_row.txt` |
| ES | `e37_status.txt` |
| B | `baseline_table_qa35.md` 수정본 |
| R | `recompute_qa35.py` v2 |
| RE | `recompute_qa35_eff.py` v2 |
| 등록 | `prereg_entry_qa35_1450.md` |
| 예상 | `predictions_qa35.md` |
| M | `out/flif-v1-qa35-mitbih/flif-v1-qa35-mitbih-summary.md` |
| S | `out/flif-v1-shd-qa35/summary.md` |
| SJ | `out/flif-v1-shd-qa35/decision.json` |
| J | `out/flif-v1-qa35-eff-joint/joint_summary.md` |
| A | `eff/flif-v1-qa35-eff-a1/` |
| M42 | `runs/flif-v1-mitbih-qa35t__rd_pop_lif_memd_dend_lr0.01_v0_wdx_seed42/` |
| S42 | `runs/flif-v1-shd-qa35__S2_pe0_seed42/` |
| CB | `in/out_CB.md` |

## 2. CB 지적 닫힘 표

판정 기준은 CB:43–61의 권고가 이번 **결과 기록**에 반영되었는지다. 향후 code 수정 권고는 이번 기록에서 한계를 정확히 인정했는지도 구분했다.

| ID | 등급 | 판정 | 대조 결과와 근거 |
|---|---|---|---|
| CB-01 | P1 | 닫힘 | seed 42 제외 평균 −0.9496466 → −0.950, 1/3 정확. E:22,31, SJ:36–53 |
| CB-02 | P1 | 닫힘 | G3 paired sample SD 4.815966 → 4.82 정확. E:32,187, SJ:98–115 |
| CB-03 | P1 | 닫힘 | 전체 MAC 구성과 F 대비 증가분 구분. SHD 지배 설명 삭제. E:27,84,164, N:1, S42/model+info+per+layer.txt:4,11,18 |
| CB-04 | P1 | 닫힘 | N80에 `Relative to F`, `pooled per-neuron` 명시. Q1 대비 비율도 정확. N:1, E:27, M:36,42–46, S:52–54 |
| CB-05 | P2 | 닫힘 | syops 추정 synaptic energy로 한정하고 total_fft 및 제외 항목 설명. E:27,164,190, 등록:583 |
| CB-06 | P2 | **부분** | 학습 peak 감소율과 lower 기준은 정확. 추론 peak가 같았다는 문장이 남음. E:26,116, CB2-04 |
| CB-07 | P2 | 닫힘 | G3 민감도와 S2q의 낮은 결과 추가. 원인 미확인 명시. E:23,25, S:27–35 |
| CB-08 | P2 | **부분** | best epoch 및 화자별 결과 정확. 저장 행과의 설정 차이를 manifest가 막는다는 설명은 과대. E:187–188, CB2-06 |
| CB-09 | P2 | 닫힘 | SHD S2 validation 256 표본 명시. silent 비율과 W_q 효용 구분. E:82–83,192, N:1, S:62–70. 집계 단위는 CB2-07 참고 |
| CB-10 | P2 | 닫힘 | 반복별 절대시간, warm-up, 측정 step, tensor 크기 및 원인 미확인 반영. E:89,117–119, `judge/qa35_efficiency.py:368–390` |
| CB-11 | P2 | 닫힘 | F 유지 이유, G1·G2 비독립성, C4의 Q1 대비 명시. E:179–180, 등록:194–201,253–254 |
| CB-12 | P2 | 닫힘 | 보고만 12행의 verdict·bar·reading 출력 제거. `recompute_qa35_out.txt:7–11,42–48` |
| CB-13 | P2 | **부분** | SHA, params_used, query LIF metadata, rho 검사는 강화. 정답 수 허용오차와 비유한 값 처리가 남음. E:150, R:114–160,281–286 |
| CB-14 | P2 | **부분** | worker 전체 JSON, 전체 hash, 순서 검사와 STOP 구현. 정수 type 및 UUID 검사 범위 과장. E:152, RE:22–55 |
| CB-15 | P2 | 닫힘 | 이번 기록의 한계로 정확히 명시. 실제 24개 type 일치. 등록 code 자체의 수정은 향후 작업이며 미실행. E:194, `judge/qa35_efficiency.py:666–667,696–698` |
| CB-16 | P2 | 닫힘 | 예상 원문과 노출 뒤 채점 규칙 분리. P12 정정도 정확. E:140–144, 예상:50–52,139–159 |
| CB-17 | P2 | 닫힘 | 누락 네 행과 동률 추가. F 평균 표현 수정. B:67,99,102,108,113 |
| CB-18 | P3 | **부분** | §0.8의 로그·진술 분리와 v2 머리말 정정은 적합. 별도 worktree byte 비교 등은 여전히 독립 증빙 미확인. E:29,37–38,154,243–245 |
| CB-19 | P3 | 닫힘 | N79 → N80 변경 이유 기록. E:238, 등록:679. qa33의 실제 N79 선점은 미확인 |

## 3. 새 지적 표

| ID | 등급 | 근거 | 지적 | 권고 수정 |
|---|---|---|---|---|
| CB2-01 | **P2** | E:150,213, R:7–8,281–286, `judge/summarize_qa35_shd.py:97,315–321` | `0.0012 = 0.5e-6 × 2264`는 산술적으로 틀린다. 정확한 값은 **0.001132**다. v2는 등록 judge보다 느슨하다. | 허용오차를 `0.001132 × (1 + 1e-6)`로 맞추고 정답 수 범위도 확인한다. 현재 code를 유지하면 0.0012는 별도의 완화된 허용오차라고 적는다. |
| CB2-02 | **P2** | E:150, R:130–160,244, `judge/summarize_qa35_mitbih.py:600–618` | v2의 rho 평균 검사가 NaN을 거부하지 않는다. hippo 행 하나의 rho를 NaN으로 바꾼 메모리 사본에서도 `pass`와 평균 일치 문장이 출력됐다. | CSV 각 rho와 RESULT rho에 `math.isfinite()` 및 범위 검사를 적용한 뒤 평균을 비교한다. |
| CB2-03 | **P2** | E:152,214, RE:28–55, 등록:291–293, `judge/qa35_efficiency.py:427–439,596–605` | worker와 result의 type 포함 전체 비교는 맞다. 그러나 정수 field와 UUID 전체를 검사하고 어긋나면 STOP한다는 표현은 넓다. `rc=false`, `gpu_index=false`, `device_uuids` 누락에 해당하는 빈 배열, 행간 UUID 변경 등이 통과했다. | 검사하는 정수 field를 열거하고 UUID가 행 내부 일치 검사임을 명시한다. 가능하면 고정 UUID, 실제 worker 장치, GPU index, rc type, 유한 양수 metric도 확인한다. |
| CB2-04 | **P2** | E:26,107–108,116, A/qa35-efficiency.json:1847–1851,1869–1873, A/measurements.jsonl:3–4,7–10,13–14,19–20,23–24 | E1 추론 peak가 “같았지만”은 정확하지 않다. 두 과제 모두 세 반복에서 S2가 S2q보다 **1,024 bytes 작다**. 1.0000은 반올림값이다. | “추론 peak는 두 과제 모두 1,024 bytes 작아 표시 정밀도에서 거의 같았다(1.0000, similar)”로 수정한다. |
| CB2-05 | **P2** | E:178, 등록:246–254,294–299,657, J:14–24 | “그 경로였더라도 조건을 충족하지 못했다”는 E1의 동시 lower가 채택의 필수조건으로 등록되었다고 읽힌다. 등록은 동시 감소를 주장할 조건과 E1의 주 비교 지위를 정한다. `not shown` 이후 채택의 필요충분조건까지는 명시하지 않았다. | “E1에서도 시간과 peak가 함께 lower인 경우는 없었다”까지만 남긴다. |
| CB2-06 | **P2** | E:188, `judge/summarize_qa35_shd.py:121–125,433–440,757–766,1190–1202`, S42/logargs.txt:17 | “training minibatch 크기 등 설정 차이는 manifest가 막지만”은 저장 행까지 포괄하면 과장이다. qa35 manifest 검사는 신규 run에 적용된다. 저장 qa30·qa31은 원 행 hash와 field 검사로 읽는다. | “qa35 신규 run의 batch_size=32는 확인했다. 저장 run과의 실제 설정 차이는 미확인이다”로 수정한다. |
| CB2-07 | P3 | N:1, E:82,192, S:62–68, `runs/flif-v1-shd-qa35__S2_pe0_seed1024/diag.csv:1,31` | N80의 τ 32 `0.2–0.5 %`, silent `6–15 %`는 **site별 5-seed 평균의 범위**다. 개별 seed 범위로 읽히면 틀린다. seed 1024에서 encoding τ 32는 0.6671%, Mem.0 silent는 16.9922%다. | N80와 L7에 “tested epoch, site별 5-seed 평균”을 추가한다. |
| CB2-08 | P3 | E:27,33,84, M:46, M42/model+info+per+layer.txt:18, `raw/mitbih_qa35t_raw.txt:8` | §2의 “S2 seed 42 … 기준”이 synaptic 비중의 분모에도 걸리는 것으로 읽힌다. MIT-BIH 78.9%는 5-seed 평균 37.814 µJ를 분모로 쓴 값이다. seed 42의 37.80 µJ로는 78.955%로 약 79.0%다. “추정치를 정한다”도 다소 강하다. | “MAC 구성은 seed 42의 layer 기록, synaptic 비중의 분모는 5-seed 평균”이라고 명시하고 “MIT-BIH에서는 주요 항목”으로 표현한다. |
| CB2-09 | P3 | E:42,195, 등록:605, `judge/qa35_driver.sh:117–126,279–295`, `out/qa35_pool_log.txt:1–6,271–272` | “등록 한계 L9–L16은 그대로다”는 L16의 등록 당시 미실행 경로까지 현재도 미실행인 것으로 읽힌다. 실제 학습 mode host 검사 STOP과 공식 tag 진입 기록이 생겼다. | L16은 등록 당시 점검 범위였다고 구분한다. 실제 lock 경합은 미확인으로 유지한다. |
| CB2-10 | P3 | E:2,29,37–38,154,197,238,243–245, ES:1, `out/qa35_eff_log.txt:1–2,60–61`, CB:60–61 | “모두 반영”은 현재 남은 부분 지적까지 감안하면 과하다. 17:28:31 dry run, 별도 worktree byte 비교, qa33의 N79 선점 시각, 별도 세션 PID 상태는 제공 사본으로 독립 확인되지 않는다. | “CB 지적 19건의 처리 내역은 §9”로 바꾸고 독립 증빙이 없는 운영 이력은 작성자 진술로 묶는다. |

### 3.1 CB2-01과 CB2-03의 실제 영향

두 지적 모두 현재 입력의 공식 판정을 바꾸지 않는다.

SHD에서 v2가 채택한 40개 원 행의 정답 수 반올림 오차 최댓값은 **0.001120**이다. 등록 기준도 통과한다. 해당 행은 Q1 seed 123이다. `raw/stored/flif-v1-shd-qa31/raw.txt:3`.

반면 6자리 가상 입력 `acc=0.752209`는 다음과 같다.

\[
0.752209\times2264=1703.001176
\]

정수와의 차이 0.001176은 v2가 허용하지만 등록 judge는 거부한다. 메모리 사본으로 v2의 실제 통과도 확인했다.

효율 v2의 음성 검사 결과는 다음과 같다.

| 메모리에서 변경한 항목 | v2 결과 |
|---|---|
| worker의 steps만 50 → 50.0 | STOP |
| worker와 result의 batch hash 마지막 자리 변경 | STOP |
| 등록 측정 순서 변경 | STOP |
| jsonl의 rc를 0 → false | 통과 |
| worker와 result의 shape 원소 512 → 512.0 | 통과 |
| worker와 result의 gpu_index를 0 → false | 통과 |
| worker와 result의 device_uuids를 빈 배열로 변경 | 통과 |
| 한 측정의 before·after·cuda_visible·device_uuids를 함께 다른 UUID로 변경 | 통과 |
| worker와 result의 threads를 4 → 4.0 | 통과 |

따라서 E:152의 `50 → 50.0` 음성 검사 설명은 정확하다. 그 검사로 전체 protocol의 type 검증까지 보장되지는 않는다. RE:26–55.

실제 자료에서는 24개 worker의 전체 JSON과 type, 24개 장치 UUID, 24개 GPU index 및 rc type이 모두 일치했다. A/measurements.jsonl:1–24, A/workers/*.json:1.

## 4. 대조 요약

### 4.1 지정된 새 수치

| 대조 항목 | 일치 / 대조 | 독립 재계산 |
|---|---:|---|
| §0.1 G1 per-seed %p | 5/5 | −7.553 / −0.795 / −2.429 / +2.032 / −2.606 |
| §0.1 G1 정답 수 차이 | 5/5 | −171 / −18 / −55 / +46 / −59 |
| §0.1 seed 42 제외 평균·부호 | 2/2 | −0.9496466 → −0.950, 1/3 |
| §0.4 G3 민감도 | 6/6 | 한 seed 제외 양끝 2개, 두 seed의 정답 수 차이 2개, 동시 제외 평균·부호 |
| §0.6 energy·발화율 구성 | 13/13 | 아래 표 참조 |
| §3 SHD 반복별 학습 시간 | 9/9 | 세 모델 × 세 반복 |
| §8 best epoch 쌍 | 5/5 | 다섯 쌍 모두 일치 |
| §8 validation accuracy | 2/2 | 0.735187 / 0.732769 |
| §8 speaker별 G3 | 2/2 | −2.333 / +6.617 %p |
| §8 G1·G3 paired sample SD | 2/2 | 3.490322 / 4.815966 %p |
| baseline 새 행 | 4/4 | S2q−F 두 과제, interaction 두 과제 |
| **합계** | **55/55** | **지정 수치 불일치 0건** |

best epoch 한 쌍과 baseline 한 행은 각각 한 항목으로 계산했다. 이 합계는 위에서 별도로 지적한 검사 허용오차와 반올림값의 해석을 포함하지 않는다.

#### G1과 G3 민감도

seed 순서는 42 / 7 / 2026 / 123 / 1024다.

| seed | S2 정답 수 | Q1 정답 수 | S2q 정답 수 | G1 차이 | G3 차이 | 해당 seed 제외 G3 평균 %p |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 1,701 | 1,872 | 1,829 | −171 | −128 | +3.975265 |
| 7 | 1,858 | 1,876 | 1,825 | −18 | +33 | +2.197438 |
| 2026 | 1,842 | 1,897 | 1,682 | −55 | +160 | +0.795053 |
| 123 | 1,897 | 1,851 | 1,839 | +46 | +58 | +1.921378 |
| 1024 | 1,805 | 1,864 | 1,696 | −59 | +109 | +1.358216 |

G3에서 2026과 1024를 함께 제외하면 다음과 같다.

\[
\frac{-128+33+58}{3\times2264}\times100
=-0.54475854\ \%p
\]

따라서 −0.545(2/1)가 정확하다. 한 seed 제외 시 모두 양수라는 설명과 두 낮은 seed의 영향이 크다는 설명도 양립한다.

근거는 `out/flif-v1-shd-qa35/raw.txt:1–10`, `raw/stored/flif-v1-shd-qa31/raw.txt:3–5,7,15`, SJ:34–54,96–116이다.

#### Energy 구성

| 항목 | MIT-BIH 재계산 | SHD 재계산 | 판정 |
|---|---:|---:|---|
| S2−F synaptic µJ | +29.964 | +30.489464 | 일치 |
| query Linear MAC M | 6.488064 | 6.553600 | 일치 |
| 전체 MAC 중 query | 86.985% | 12.547% | 일치 |
| query 추정 µJ | 29.845094 | 30.146560 | 일치 |
| 평균 synaptic 중 query | 78.926% | 12.218% | 일치 |
| 두 embedding Linear의 MAC 비중 | — | 85.767% | 일치 |
| S2 total_fft_uJ | 39.798997 | 252.869846 | 일치 |
| Q1 total_fft_uJ | 39.985402 | 253.477532 | 일치 |
| Q1 / S2 rho_neo | 5.996653 | 7.811341 | 일치 |
| F / S2 rho_neo | 10.635900 | 9.966714 | 약 10배 적합 |

query Linear MAC은 \(4D^2N\), 추정 energy는 MAC당 4.6 pJ로 계산했다.

E:27의 전체 구성 설명은 정확하다. 특히 F 대비 추가 synaptic 비용과 SHD 전체 synaptic 비용을 구분한 수정이 적절하다.

근거는 등록:151–155,583, M:36,42–47, S:52–55,85, SJ:519–523,550–554,580–584, M42/model+info+per+layer.txt:18, S42/model+info+per+layer.txt:4,11,18, `raw/mitbih_qa35t_raw.txt:1,5–8`, `raw/stored/flif-v1-mitbih-qa31t/raw.txt:2–3,7,10,13`이다.

#### 반복별 절대시간과 학습 step

| SHD 모델 | repeat 0 ms | repeat 1 ms | repeat 2 ms |
|---|---:|---:|---:|
| S2 | 71.129 | 71.251 | 71.282 |
| S2q | 73.041 | 72.974 | 88.890 |
| F | 133.217 | 132.334 | 159.166 |

9개 모두 정확하다. E1 repeat 2의 0.8019가 주로 S2q의 시간 증가에서 생겼다는 설명도 맞다. 공통 실행 환경의 영향은 **추측**, 구체적인 원인은 **미확인**이다.

E:89의 학습 step 정의도 등록 측정 방식에 부합한다.

- 추론을 optimizer 상태 생성 전에 먼저 측정한다.
- 학습은 동일 batch를 반복해 trainer의 `train_one_epoch` 또는 `train_epoch`를 호출한다.
- 학습 warm-up 10 step을 마친 뒤 측정 구간을 시작하고 50 step 경과시간을 50으로 나눈다.
- warm-up 자체는 보고 시간에 포함되지 않는다.
- trainer 함수 내부의 forward·backward·optimizer update 각각의 구현은 해당 trainer 본문이 제공되지 않아 직접 검증은 **미확인**이다.

근거는 A/measurements.jsonl:5,7–10,12,17,19–20, `out/qa35_eff_log.txt:7–14,19–22`, `judge/qa35_efficiency.py:9–19,368–390`, 등록:263–276이다.

#### Best epoch와 화자별 결과

| seed | S2 best epoch | S2q best epoch | G3 %p | 늦은 쪽의 test accuracy가 높음 |
|---|---:|---:|---:|---|
| 42 | 25 | 37 | −5.654 | 예 |
| 7 | 26 | 23 | +1.458 | 예 |
| 2026 | 24 | 19 | +7.067 | 예 |
| 123 | 42 | 25 | +2.562 | 예 |
| 1024 | 28 | 12 | +4.814 | 예 |

S2q seed 2026·1024는 실제로 validation accuracy 상위 두 개이고 test accuracy 하위 두 개다. 각 run의 `best_log_0.csv`에서도 첫 최대 validation epoch를 다시 선택해 확인했다.

| speaker | S2 평균 % | S2q 평균 % | G3 %p |
|---|---:|---:|---:|
| 4 | 70.600 | 72.933 | −2.333 |
| 5 | 84.957 | 78.340 | +6.617 |

화자별 차이 역시 정확하다. checkpoint 선택이 결과에 기여했을 가능성을 **추측**으로 남긴 E:187의 서술이 적절하다.

근거는 S:3,54–55, SJ:586–598,744–756, `out/flif-v1-shd-qa35/raw.txt:1–10`, `runs/flif-v1-shd-qa35__S2q_pe0_seed2026/best_log_0.csv:21`, `runs/flif-v1-shd-qa35__S2q_pe0_seed1024/best_log_0.csv:14`, 각 SHD 신규 run의 `speaker_result.csv:1–2`다.

### 4.2 N80과 E37 상태 칸

**N80 영어 문장은 사용 가능하다.** N:1.

| 문장 요소 | 판정 |
|---|---|
| matched parameter counts and query projection form | 정확 |
| SHD 2.27 points below Q1, four of five seeds | 정확 |
| MIT-BIH no clear difference | 정확 |
| Relative to F | 정확 |
| pooled per-neuron Neocortex firing rate | 정확 |
| about ten times lower on both tasks | 근삿값으로 적합 |
| Q1 대비 synaptic energy 1.005× / 1.002× | 정확 |

`2.27 points`를 `2.27 percentage points`로 쓰고 두 energy 비 뒤에 `respectively`를 넣으면 더 명확하다.

“쓰지 않음” 목록도 전반적으로 타당하다. soma 단독 효과, 동등성, 일반적인 graded 우월성, interaction 인과 해석, SHD query MAC 지배, 구조 자체의 속도 우월성, E1 동시 절감, F의 정확도 우월성 모두 배제되어 있다. E:169와 일치시키려면 N80에도 일반적인 spike query 우월성까지 함께 명시하는 편이 좋다.

ES:1의 G1–G3 여섯 reading, interaction, 활성 pass, 공동 label, 두 energy 비, E1 방향과 예상 적중 수는 모두 정확하다. 다만 다음 두 표현은 보완을 권한다.

- `발화는 F의 약 1 / 10` → `pooled per-neuron Neocortex test 발화율은 F의 약 1 / 10`
- `모두 반영` → `처리 내역은 결과 entry §9`

근거는 M:7–13,27–36,42–47, S:7–21,27–35,52–68, `out/qa31_shd_summary.md:8,23`, J:3–24, 등록:194–205,256–260이다.

실제 PAPER_DRAFT 전체와 v0.3.66 반영 후 diff는 **미확인**이다.

### 4.3 Baseline 표

| 과제 | 비교 | 독립 평균 %p | 양수 / 음수 / 동률 | energy 비 | 표 |
|---|---|---:|---|---:|---|
| MIT-BIH | S2q−F | +0.004860 | 3/2/0 | 4.810955 | 일치 |
| MIT-BIH | interaction | −0.059440 | 3/2/0 | — | 일치 |
| SHD | S2q−F | −2.393993 | 1/3/1 | 1.1412 | 일치 |
| SHD | interaction | +3.189046 | 4/1/0 | — | 일치 |

SHD S2q−F의 동률은 seed 1024이며 양쪽 모두 **1,696/2,264**다. B:108의 `1 / 5 (동률 1)`은 열 제목이 “A가 높은 seed”이므로 정확하다.

B:68의 반대 방향 F−S2q `3 / 5`도 맞다. 두 표에서 같은 동률임을 쉽게 알 수 있도록 이 행에도 `(동률 1)`을 붙이는 것은 선택 사항이다.

수정된 baseline 생성 코드의 파일 쓰기 부분을 제외하고 메모리에서 재생성한 Markdown은 제공된 160행과 byte 단위로 일치했다.

근거는 B:67–68,90–113, `baseline_table_qa35.py:248–291,353–363`, M:21,25, S:29,35, `out/flif-v1-shd-qa35/raw.txt:6`, `raw/stored/flif-v1-shd-qa30/raw.txt:28`이다.

### 4.4 재계산 v2와 entry §5의 일치 범위

| 검사 | 판정 | 근거 |
|---|---|---|
| RESULT 중복 key 및 field 집합 | 적합. variant key 제외 후 비교 | R:39–62 |
| 새 행과 저장 suite field 집합 | 적합. MIT-BIH는 qa31t, SHD는 qa30·qa31 기준 | R:188–189,264–265 |
| SHA 9자리 정확 일치·seed 선택 | 적합 | R:65–78,173–187,254–270 |
| parameter 수 및 params_used | 적합 | R:190–192,271–277 |
| SHD MAC | 새 행 검사라는 기재와 일치. 저장 F·Q1 MAC은 v2 검사 밖 | R:271–273 |
| SHD 정답 수 정밀도 | 부분. CB2-01 | R:281–286 |
| MIT-BIH 16조합 | 기재와 일치. float 기반이며 등록 exact Fraction 구현과는 차이 있음 | R:193–223 |
| query LIF metadata, neo 세 site, rho 평균 | 정상 입력에서는 일치. CB2-02 | R:114–160 |
| 보고만 비교 출력 | 적합 | R:224–230,312–318 |
| label·공동 label | 일치 | R:245–250,333–348 |
| worker 전체 JSON·type | 적합 | RE:26–29 |
| 등록 batch 전체 hash·순서 | 적합 | RE:16–17,40–55 |
| 정수 field·고정 UUID 전반 | 부분. CB2-03 | RE:30–44 |
| 효율 비·label 계산 | 적합 | RE:63–79 |

추가로 §5에서 다음 두 범위를 더 명확히 해두면 좋다.

- **P7 구간**은 v2 내부 계산값이 judge와 일치한다. 출력 파일은 소수 넷째 자리까지여서 SHD의 매우 좁은 구간 양끝이 같은 숫자로 표시된다. E:131의 9자리 구간은 judge JSON과 독립 재계산으로 확인했다. `recompute_qa35_out.txt:75–78`, SJ:57–60,88–91.
- **judge와의 일치**는 재계산 결과를 별도 대조한 결론이다. 두 v2 script 자체에는 judge decision JSON 또는 공식 효율 summary를 읽어 자동 대조하는 단계가 없다. E:151–152, R:169–352, RE:18–86.

#### v1과 v2 재현 결과

| 항목 | 결과 |
|---|---|
| 정확도 v1 재현 출력과 제공본 | 77/77행, byte 일치 |
| 정확도 v2 재현 출력과 제공본 | 78/78행, byte 일치 |
| 효율 v1 재현 출력과 제공본 | 49/49행, byte 일치 |
| 효율 v2 재현 출력과 제공본 | 49/49행, byte 일치 |
| 정확도 v1·v2 공통 계산 수치 | 일치 |
| 효율 v1·v2 출력 전체 | byte 일치 |

정확도 v1과 v2의 출력 차이는 보고만 판정 제거, SHD 동률 추가, rho 일치 확인 문장 추가다. 내부 비교 결과, 선택 원 행, 활성 값, label도 동일했다.

근거는 `in/cb_in/mine/recompute_qa35_out.txt:1–77`, `in/mine/recompute_qa35_out.txt:1–78`, 양 버전의 `recompute_qa35_eff_out.txt:1–49`다.

### 4.5 전체 교차검사

아래 검사는 앞의 55개 항목과 일부 중복되므로 합산하지 않았다.

| 검사 | 일치 / 대조 |
|---|---:|
| 사용한 7개 원 suite와 baseline_suites 사본 | 7/7 |
| G1–G3·보고만·interaction의 per-seed 수치 | 100/100 |
| 위 비교의 평균·부호 조합 | 20/20 |
| SHD unseen45·macro-F1 비교 | 6/6 |
| energy 비 | 18/18 |
| 등록 verdict·양방향 bar·reading 조합 | 6/6 |
| MIT-BIH 4-corner | 12/12 |
| SHD energy corner | 6/6 |
| 신규 run 활성 | 20/20 |
| test firing rate | 70/70 |
| neuron CSV metadata | 210/210 |
| CSV와 RESULT의 rho 평균 | 40/40 |
| MIT-BIH 마지막 epoch·SHD best epoch | 20/20 |
| baseline qa35 비교 | 20/20 |
| EFF worker 전체 JSON | 24/24 |
| EFF 전후 idle 기록 | 48/48 |
| EFF 비 | 72/72 |
| EFF label | 24/24 |
| 시간·peak 동시 lower 여부 | 12/12 |
| EFF 절대값 평균 | 32/32 |
| 예상 채점 | 13/13 |

예상 적중은 **P4, P6, P7, P9, P13**이다. 예상 파일의 SHA-256도 등록:325와 일치한다. 예상:59–74,139–165, E:123–144.

주요 근거는 M:7–63, S:3–87, J:3–26, A/measurements.jsonl:1–24, A/qa35-efficiency.md:7–32, B:90–137이다.

---

**최종 권고:** CB2-01~06을 우선 수정하고 CB2-07~10의 집계 범위·출처·운영 기록을 정리한 뒤 사용한다. 등록된 실험 결과와 공동 label은 그대로 유지해도 된다. 이번 수정 과정에서 새로 생긴 오류 중 공식 결과를 뒤집는 것은 발견하지 못했다.