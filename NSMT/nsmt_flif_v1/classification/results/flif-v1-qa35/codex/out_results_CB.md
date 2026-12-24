# CB — qa35 / E37 결과 감사

## 1. 판정

**수정 후 사용.**

등록된 judge의 정확도 판정, 활성 검사, 효율 판정, 공동 label은 독립 재계산과 일치한다. 공식 결과를 무효화하거나 재학습·재측정을 요구할 사유는 발견하지 못했다.

- **공동 label `not supported`는 정확하다.** SHD G1이 `reversed`이므로 시간 + 메모리로 채택 여부를 판단하는 경로는 적용되지 않는다.
- **예상 적중 5/13도 정확하다.**
- 결과 초안에는 수정해야 할 수치 오류 2개가 있다. 가장 중요한 서술 오류는 SHD에서도 query projection이 전체 synaptic energy를 지배한다는 설명이다.
- PAPER_DRAFT의 주장 문장·등급을 유지하는 계획은 타당하다. N80의 영어 문장은 수정해야 한다.

CPU에서 Python 표준 library로 원 행과 CSV, JSON을 읽어 독립 재계산했다. judge 및 작성자의 재계산 module은 import하지 않았다. 파일 생성·수정, GPU 작업, 학습, 평가는 하지 않았다.

### 근거 표기

이하 경로는 모두 `in/` 기준이다. 반복 인용하는 파일은 다음과 같이 줄여 쓴다.

| 약칭 | 파일 |
|---|---|
| 등록 | `prereg_entry_qa35_1450.md` |
| 예상 | `predictions_qa35.md` |
| 초안 | `mine/qa35_results_entry.md` |
| 계획 | `mine/paper_draft_v066_changes.md` |
| 표 | `mine/baseline_table_qa35.md` |
| M | `out/flif-v1-qa35-mitbih/flif-v1-qa35-mitbih-summary.md` |
| S | `out/flif-v1-shd-qa35/summary.md` |
| SJ | `out/flif-v1-shd-qa35/decision.json` |
| J | `out/flif-v1-qa35-eff-joint/joint_summary.md` |
| A | `eff/flif-v1-qa35-eff-a1/` |
| M42 | `runs/flif-v1-mitbih-qa35t__rd_pop_lif_memd_dend_lr0.01_v0_wdx_seed42/` |
| S42 | `runs/flif-v1-shd-qa35__S2_pe0_seed42/` |

---

## 2. 지적 목록

P1은 수치 오류 또는 논문 해석에 영향을 주는 오류다. 아래 P1은 모두 결과를 다시 산출할 필요 없이 기록을 수정할 수 있다.

| ID | 등급 | 근거 | 지적 | 권고 수정 |
|---|---|---|---|---|
| CB-01 | **P1** | 초안:22, SJ:34–54, `out/flif-v1-shd-qa35/raw.txt:2–3,7–9`, `raw/stored/flif-v1-shd-qa31/raw.txt:3–5,7,15` | SHD G1에서 seed 42 제외 평균 −0.953은 계산 오류다. 정확한 값은 **−0.9496466 %p**다. | **−0.950 %p (1/3)**로 수정. 탐색적 분해라는 현재 표기는 유지한다. |
| CB-02 | **P1** | 초안:166, SJ:36–51,98–115 | SHD G3 paired sample SD는 4.815966 %p다. 4.81로 적혀 있다. G1의 3.49는 맞다. | **4.82 %p**로 수정한다. |
| CB-03 | **P1** | 초안:26,145,151, 계획:7, `M42/model+info+per+layer.txt:18`, `S42/model+info+per+layer.txt:4,11,18` | query projection의 MAC이 전체 synaptic energy를 지배한다는 설명은 SHD에서 틀린다. q_linear는 MIT-BIH MAC의 86.985%지만 SHD에서는 **12.547%**다. SHD의 두 embedding Linear가 85.767%다. | 두 과제에서 전체 energy 구성과 F 대비 증가분을 구분한다. N80의 `which is dominated by the graded query projection`을 삭제하거나 MIT-BIH로 한정한다. |
| CB-04 | **P1** | 계획:7, M:36,42–47, S:52–55,85 | N80 영어 문장의 `it cut Neocortex firing by about ten times`는 앞 문맥상 Q1 대비로 읽힌다. 실제 10배는 F 대비다. Q1 대비는 MIT-BIH 6.00배, SHD 7.81배다. 기록 대상 unit 수도 다르다. | `relative to F`와 `pooled per-neuron firing rate`를 명시한다. 총 spike 수가 10분의 1이라는 의미를 피한다. |
| CB-05 | P2 | 초안:26,145,151,161, 등록:583,590, M:36,42–47, S:52–55,82–85 | `energy는 줄지 않는다`, `syops 동일`은 범위가 넓다. S2/Q1 synaptic estimate는 1.004943, 1.002277로 약간 높다. neuron 항을 포함한 `total_fft_uJ`는 오히려 Q1보다 작다. | `syops 추정 synaptic energy는 Q1 대비 감소하지 않았다`로 한정한다. attention matmul과 neuron update 제외를 함께 밝힌다. |
| CB-06 | P2 | 초안:24–25,106,146,182, 등록:294–299, `out/qa35_eff_log.txt:33–40` | `memory 차이는 관찰되지 않았다`, `SHD는 차이 없음`은 `similar`의 의미를 과장한다. E1 학습 peak는 실제로 MIT-BIH 3.75%, SHD 2.63% 작다. | `모든 반복에서 일관된 5% 감소 기준을 충족하지 못했다`로 수정한다. |
| CB-07 | P2 | 초안:24,71,144,166, SJ:96–116, S:27–35,54–55 | SHD G3 방향 전환과 `shown`은 맞다. 다만 큰 평균 차이가 S2q의 두 낮은 seed에 얼마나 기대는지, 반대로 한 seed만으로 설명되지 않는다는 점이 빠져 있다. `붕괴`의 원인은 미확인이다. | 아래의 탐색적 민감도 분해를 덧붙인다. S2q−Q2 −5.459 (0/5), S2q−Q1 −4.320 (0/5)도 나쁜 결과 요약에 올린다. |
| CB-08 | P2 | 초안:66–67,166–167, S:3,52–55, SJ:589–599,747–757 | SHD G3의 모든 seed에서 더 늦은 best epoch를 가진 쪽의 test accuracy가 높다. 화자별 G3 방향도 다르다. checkpoint 선택과 test 성능의 관계는 대안 설명으로 남는다. | best epoch와 화자별 관찰을 탐색적 결과로 적는다. `batch 간`은 실험 실행 묶음의 차이로 명확히 한다. 기존 행과의 실제 training minibatch 크기 차이는 미확인이다. |
| CB-09 | P2 | 초안:73–74,165–171, 계획:7, 등록:224–225,571–577, S:62–68 | N80의 `τ 32 branch 0.2–0.5%`는 SHD S2 validation 256개에서 얻은 값이다. test 활성 또는 MIT-BIH에도 적용되는 것으로 읽힐 수 있다. pooled pass는 개별 branch의 활성 보장이 아니다. | 측정 과제·split·표본 수·모델을 명시한다. silent 비율과 W_q 비중은 별도 기술하고 효용으로 해석하지 않는다. |
| CB-10 | P2 | 초안:106–108, 등록:578–589, `out/qa35_eff_log.txt:7–14,19–22`, `judge/qa35_efficiency.py:359–390` | E2/E3 구현 경로 해석은 타당하다. E1 SHD 반복 2의 0.8019는 주로 분모 S2q 측정 시간 증가에서 생겼다. peak 증가의 원인 분해는 미확인이다. | 반복별 절대시간을 병기한다. 132/25 MiB는 tensor 크기라고 유지한다. 학습 시간은 초기화 후 warm-up·optimizer update를 포함하는 측정임을 명시한다. |
| CB-11 | P2 | 초안:157–161, 등록:194–201,253–254,571–575, S:13–15 | F 유지 결정은 합리적이다. 다만 G1 실패가 F의 우월성을 직접 지지하지는 않는다. C4의 `한 대안이 SHD에서 낮았다`도 비교 대상을 생략했다. | `Q1 대비 낮았다`를 명시한다. F 유지 이유는 G2 우월성 미입증과 추가 synaptic 비용으로 한정한다. G1·G2를 독립 증거로 세지 않는다. |
| CB-12 | P2 | 초안:133, `mine/recompute_qa35.py:189–203,275–288`, `mine/recompute_qa35_out.txt:7–11,41–47`, 등록:256–259 | 작성자 재계산은 보고만 비교에도 verdict·bar·reading을 출력한다. 예를 들어 SHD S2−D에 `shown`이 생긴다. judge는 이 판정을 만들지 않는다. | 보고만 행에서는 판정 열을 비운다. `judge와 같다`는 공통 수치와 등록 판정에 한정한다. |
| CB-13 | P2 | 초안:133, `mine/recompute_qa35.py:33–68,104–135,155–166,220–225,241–261`, 등록:215–222, `judge/summarize_qa35_shd.py:315–321` | 작성자 재계산의 행·활성 검사는 등록 judge보다 약하다. SHA prefix, 첫 행 기반 field 집합, S2q query LIF의 metadata 미검사, SHD 정답 수 허용오차 과대 등이 있다. 실제 입력 행에서 오류는 없었다. | §5에서 독립 검사의 범위를 정확히 적는다. 향후에는 전체 schema·SHA·dir·rho 집계·정수 정밀도를 검사한다. |
| CB-14 | P2 | 초안:134, `mine/recompute_qa35_eff.py:13–43,48–63`, 등록:313 | 작성자 효율 script는 worker와 JSONL의 네 metric만 비교하고 batch hash 앞 8자리만 검사한다. 순서는 출력만 하며 일부 문제는 기록 후 계속 진행한다. | `worker = jsonl` 등의 표현을 실제 검사 범위에 맞춘다. 이번 감사에서는 24개 전체 JSON과 전체 hash를 별도로 확인했다. |
| CB-15 | P2 | 등록:313, `judge/qa35_efficiency.py:657–669,691–698` | 등록은 JSON type까지 동일하도록 한다. `verify`의 summary 비교는 엄격하지만 worker와 result 비교는 Python의 일반 `!=`다. `0`과 `false`, `50`과 `50.0` 같은 차이를 놓칠 수 있다. | 이후 코드에서 worker에도 `same()`을 사용한다. 이번 24개에는 실제 type 불일치가 없으므로 공식 판정을 바꿀 사유는 없다. |
| CB-16 | P2 | 초안:110–128, 예상:59–74,139–159 | 채점 자체는 모두 맞다. `P1–P9 blind`가 원문과 채점 규칙 전체에 적용되는 것으로 오해될 수 있다. 일부 조작화는 12:07 노출 뒤에 결정됐다. | `예상 원문은 작성자 진술 기준 blind`로 한정하고, 12:38에 처음 정한 규칙을 별도 주석으로 적는다. |
| CB-17 | P2 | 표:90–109, `mine/baseline_table_qa35.py:248–259`, M:21,25, S:29,35 | `qa35 등록 비교` 표에 두 과제의 S2q−F와 interaction 두 개가 빠져 있다. 수록한 16개 비교 수치는 맞다. | 전체표라면 네 행을 추가한다. 선별표라면 제목에 `주요 비교`를 명시한다. |
| CB-18 | P3 | 초안:28–29,135–136, `out/qa35_eff_log.txt:1–2,60–61`, `mine/recompute_qa35.py:1–2` | 첫 STOP의 `nothing reserved`는 확인된다. 정확한 heredoc 원인, 17:37:08 재호출 시각, script 작성 순서와 별도 worktree byte 비교는 사본만으로 독립 확인되지 않는다. | 로그로 확인된 사실과 작성자 진술을 분리한다. script 작성 시각의 `17:2x`와 `17:3x` 표기도 통일한다. |
| CB-19 | P3 | 등록:679, 계획:1–10 | 등록에는 결과 근거 번호가 N79로 적혀 있고 현재 계획은 N80이다. v0.3.65의 실제 N79 사용 상태는 미확인이다. | N79가 이미 사용됐다면 번호 변경 사유를 이력 또는 결과 entry에 한 줄 남긴다. 등록 판독에는 영향이 없다. |

---

## 3. Q1 재계산 대조 요약

### 3.1 대조 건수

독립 parser로 원 행을 선택하고 MIT-BIH에는 인쇄된 소수의 정확한 유리수, SHD에는 2,264개 test 표본의 정답 수를 사용했다. judge의 decision JSON과 Markdown을 대조했다.

아래 항목들은 서로 포함되는 검사가 있으므로 합산하지 않았다.

| 검사 | 일치 / 대조 | 결과 |
|---|---:|---|
| 등록 비교에 쓰인 저장 행 | 50 / 50 | 일치 |
| 신규 S2·S2q 행 | 20 / 20 | 일치 |
| gate 행 | 2 / 2 | 일치 |
| G1/G2/G3 | 6 / 6 | 일치 |
| 보고만 비교 | 12 / 12 | 일치 |
| interaction | 2 / 2 | 일치 |
| SHD unseen45·macro-F1 비교 | 6 / 6 | 일치 |
| 위 26개 비교의 per-seed 값 | 130 / 130 | 일치 |
| 평균 | 26 / 26 | 일치 |
| 양수·음수 개수 | 52 / 52 | 일치 |
| energy 비 | 18 / 18 | 일치 |
| 등록 accuracy verdict | 6 / 6 | 일치 |
| bar A/B | 12 / 12 | 일치 |
| 등록 reading | 6 / 6 | 일치 |
| MIT-BIH 4-corner | 12 / 12 | 모두 stable |
| SHD energy corner | 6 / 6 | 모두 stable |
| 개별 label | 6 / 6 | 일치 |
| 공동 label | 1 / 1 | 일치 |
| 신규 run 활성 | 20 / 20 | pass |
| 등록 test firing rate | 70 / 70 | 범위 안 |
| neuron CSV metadata | 210 / 210 | 일치 |
| CSV와 RESULT의 경로별 rho 평균 | 40 / 40 | 일치 |
| 신규 run의 평가 epoch 선택 | 20 / 20 | 일치 |
| EFF worker 전체 JSON | 24 / 24 | 일치 |
| EFF 측정 전후 idle | 48 / 48 | 통과 |
| EFF 비 | 72 / 72 | 일치 |
| EFF label | 24 / 24 | 일치 |
| 시간·peak 동시 lower 여부 | 12 / 12 | 일치 |
| 효율 절대값 평균 | 32 / 32 | 일치 |
| 예상 채점 | 13 / 13 | 일치 |

근거는 M:7–36,42–63, S:3–46,52–87, J:3–26, `A/measurements.jsonl:1–24`, `A/workers/*.json:1`, `A/qa35-efficiency.md:7–32`다.

**등록 수치·판정에서 발견한 불일치는 0건이다.** CB-01과 CB-02는 작성자가 별도로 넣은 탐색적 수치의 오류다.

### 3.2 행 선택

seed 순서는 전부 42 / 7 / 2026 / 123 / 1024로 대조했다.

| 과제·조건 | suite | SHA | 확인한 원 행 |
|---|---|---|---|
| MIT-BIH F, 앞 3개 | `flif-v1-mitbih-rd` | `ebcf18399` | `raw/stored/flif-v1-mitbih-rd/raw.txt:15,33,51` |
| MIT-BIH F, 뒤 2개 | `flif-v1-mitbih-qa15t` | `6de61f99b` | `raw/stored/flif-v1-mitbih-qa15t/raw.txt:6,11` |
| MIT-BIH Q0–Q2 | `flif-v1-mitbih-qa31t` | `a35181d8b` | `raw/stored/flif-v1-mitbih-qa31t/raw.txt:1–15` |
| SHD F·D·L | `flif-v1-shd-qa30` | `72a795f44` | `raw/stored/flif-v1-shd-qa30/raw.txt:1,6–8,11,13–14,17,19,21–22,24,27–28,30` |
| SHD Q0–Q2 | `flif-v1-shd-qa31` | `a35181d8b` | `raw/stored/flif-v1-shd-qa31/raw.txt:1–15` |
| MIT-BIH S2·S2q | `flif-v1-mitbih-qa35t` | `81f03ddc9` | `raw/mitbih_qa35t_raw.txt:1–10` |
| SHD S2·S2q | `flif-v1-shd-qa35` | `81f03ddc9` | `out/flif-v1-shd-qa35/raw.txt:1–10` |

조건별 seed 중복·누락은 없다. `raw/baseline_suites/`에서 사용하는 해당 7개 suite의 원 파일도 위 파일들과 byte 단위로 동일하다.

gate 두 행은 `raw/mitbih_qa35_repro_raw.txt:1`, `raw/shd_qa35_gate_raw.txt:1`에서 확인했다. 본실험 및 gate 종료와 공식 judge 종료는 `out/qa35_pool_log.txt:5–18,61–103,270–272`와 일치한다.

### 3.3 정확도 주 비교

단위는 %p, energy는 A/B의 5-seed 산술평균 비다.

| 과제 | 비교 | 평균 | + / − | energy | verdict | bar A / B | reading | label |
|---|---|---:|---:|---:|---|---|---|---|
| MIT-BIH | G1 S2−Q1 | +0.20272 | 3/2 | 1.004943 | no clear difference | pass / below | bar only | not shown |
| MIT-BIH | G2 S2−F | +0.08282 | 3/2 | 4.817070 | no clear difference | below / below | not shown | not shown |
| MIT-BIH | G3 S2−S2q | +0.07796 | 3/2 | 1.001271 | no clear difference | below / below | not shown | not shown |
| SHD | G1 S2−Q1 | −2.270318 | 1/4 | 1.002277 | worse | below / pass | reversed | reversed |
| SHD | G2 S2−F | −0.344523 | 2/3 | 1.140989 | no clear difference | below / pass | reverse bar only | not shown |
| SHD | G3 S2−S2q | +2.049470 | 4/1 | 0.999789 | better | pass / below | shown | shown |

근거는 M:11–13, S:7–15, J:5–12다.

### 3.4 보고만 비교와 interaction

각 칸은 `평균 %p (양수/음수), energy 비`다.

| 비교 | MIT-BIH | SHD |
|---|---|---|
| S2−Q0 | +0.4088 (4/1), 2.4715× | −2.270 (0/5), 1.1026× |
| S2q−Q2 | +0.2622 (4/1), 1.0052× | −5.459 (0/5), 1.0017× |
| S2q−F | +0.0049 (3/2), 4.8110× | −2.394 (1/3), 1.1412× |
| S2q−Q1 | +0.1248 (4/1), 1.0037× | −4.320 (0/5), 1.0025× |
| Q1−F | −0.1199 (1/4), 4.7934× | +1.926 (2/3), 1.1384× |
| S2−D | — | +7.067 (5/0), 1.4030× |
| S2−L | — | −3.260 (1/4), 1.1397× |
| interaction | −0.05944 (3/2) | +3.189046 (4/1) |

SHD S2q−F의 seed 1024는 정확히 동률이다. 따라서 1/3은 맞지만, 독자를 위해 `1/3/동률 1`로 쓰는 편이 명확하다.

SHD의 추가 보고값도 일치한다.

| 비교 | unseen45 | macro-F1 |
|---|---:|---:|
| G1 | −2.587 | −1.964 |
| G2 | −0.185 | −0.161 |
| G3 | +2.239 | +2.483 |

근거는 M:15–25, S:23–46이다. 이 비교들에는 등록 verdict를 붙이지 않는다.

### 3.5 활성

20개 신규 run에서 세 site 60개와 S2q query LIF 10개를 확인했다. 전체 최솟값은 0.003504093, 최댓값은 0.211644629다. 모두 등록 범위 `[0.001, 0.5]` 안이다.

| 과제 | 경로 | kind | T | neurons_per_sample |
|---|---|---|---:|---:|
| MIT-BIH | neo | lif | 11 | 1,536 |
| MIT-BIH | hippo | lif | 4 | 4,224 |
| SHD | neo | lif | 100 | 512 |
| SHD | hippo | lif | 4 | 12,800 |

S2q의 `data_block.0.ssa.q_lif.neuron`은 hippo 경로에 있다. S2에는 해당 행이 없다. 세 neo site와 hippo 전체 행의 평균을 각각 RESULT와 인쇄 정밀도 안에서 확인했다.

근거는 등록:214–225, M:33–36, S:19–21, `M42/neuron_energy.csv:2–11`, `S42/neuron_energy.csv:2–11`, `runs/flif-v1-shd-qa35__S2q_pe0_seed42/neuron_energy.csv:2–12` 등이다.

**활성 pass의 한계**도 초안에 남겨야 한다. SHD S2의 validation silent unit 비율은 encoding 14.8%, Mem.0 12.5%, Mem.1 6.09%다. S2q도 각각 14.6%, 11.4%, 6.56%다. 이 결과는 pooled test 활성 pass와 양립한다. S:62–68, 등록:224–225.

### 3.6 효율

| 비교 | 과제 | train time | train peak | inference time | inference peak | 둘 다 lower |
|---|---|---|---|---|---|---|
| E1 S2/S2q | MIT-BIH | lower | similar | lower | similar | 없음 |
| E1 S2/S2q | SHD | similar | similar | similar | similar | 없음 |
| E2 S2/F | MIT-BIH | lower | similar | lower | higher | 없음 |
| E2 S2/F | SHD | lower | higher | lower | higher | 없음 |
| E3 S2/Q1 | MIT-BIH | lower | lower | lower | similar | **학습** |
| E3 S2/Q1 | SHD | lower | similar | lower | similar | 없음 |

`A/measurements.jsonl:1–24`, `A/workers/*.json:1`, `A/qa35-efficiency.md:7–32`, J:14–24, 초안:84–104, 표:115–133과 일치한다.

**E3 MIT-BIH inference peak**는 세 반복 모두 다음 비다.

\[
\frac{662821376}{697407488}
=0.9504075987208213>0.95
\]

따라서 `similar`가 정확하다. 소수점 둘째 자리의 0.95로 판정하면 안 된다. `A/qa35-efficiency.json:1939–1943`, `A/workers/mitbih_S2_0.json:1`, `A/workers/mitbih_Q1_0.json:1`.

**SHD E1 반복 2**도 제외할 근거가 없다.

| repeat | S2 train ms | S2q train ms | 비 |
|---|---:|---:|---:|
| 0 | 71.129 | 73.041 | 0.9738 |
| 1 | 71.251 | 72.974 | 0.9764 |
| 2 | 71.282 | 88.890 | 0.8019 |

S2의 시간은 거의 일정하다. 세 번째 측정에서 S2q의 시간이 증가했다. 같은 반복의 F도 약 133 ms에서 159 ms로 증가했다. 공통 실행 환경의 영향은 **추측**이며 구체적인 원인은 **미확인**이다. `out/qa35_eff_log.txt:7–14,19–22`.

---

## 4. Q2 등록 준수

### 4.1 판정 규칙과 공동 label

핵심 판정 규칙은 등록 §6과 일치한다.

| 규칙 | 감사 결과 |
|---|---|
| 5-seed rule | 평균 절댓값 ≥ 0.5 %p 및 같은 부호 ≥ 4/5 적용 |
| bar A | 평균 ≥ +0.1 %p 및 E ≤ 1.5 적용 |
| bar B | 평균 ≤ −0.1 %p 및 1/E ≤ 1.5 적용 |
| MIT-BIH rounding | verdict 또는 두 bar 중 하나라도 변하면 withheld 처리 |
| SHD rounding | 불안정한 energy bar만 withheld 처리 |
| S2 활성 실패 | G1/G2/G3 withheld |
| S2q 활성 실패 | G3 withheld |
| 공동 label | G1 입력만 사용하며 withheld 우선, 다음 reversed |
| 보고만 비교 | judge에서는 verdict 없음 |
| efficiency | 정확도 공동 label과 별도 |

근거는 등록:203–225,241–259, `judge/summarize_qa35_mitbih.py:780–897,918–920,957–971`, `judge/summarize_qa35_shd.py:987–1122,1138–1150,1210–1234`, `judge/summarize_qa35.py:78–111,428–439,479–498`이다.

공동 label의 실제 입력은 MIT-BIH `not shown`, SHD `reversed`다. 등록:246–253의 표에 따라 **`not supported`**가 된다.

따라서 초안:157의 해석은 정확하다. E1에서 시간과 메모리가 모두 감소했더라도 이번 결과의 공동 label을 변경할 수 없다. 실제 E1에서는 그 동시 감소 조건도 충족하지 못했다.

### 4.2 EFF 공식성

**제공된 사본과 로그의 범위에서 공식 attempt 1로 인정할 수 있다.**

| 확인 사항 | 결과 | 근거 |
|---|---|---|
| 공식 학습 종료 | judge rc 0/0/0, `ALL DONE` 확인 | `out/qa35_pool_log.txt:270–272` |
| 첫 STOP | 17:36:44, PID 1838011 bash, `nothing reserved` | `out/qa35_eff_log.txt:1` |
| 공식 예약 | 17:37:11, attempt 1 | `out/qa35_eff_log.txt:2` |
| verify | `registered True` | `out/qa35_eff_log.txt:60–61` |
| OFFICIAL | SHA·attempt·verified 시각·end 네 줄 일치 | `A/OFFICIAL:1–4` |
| 실패 파일 | 사본에 `events.jsonl`, `DRIVER_STATUS` 없음 | 등록:312–313, `judge/qa35_efficiency.py:631–698` |
| 이전 attempt | 사본에 없음, 공동 보고도 none | J:14, `out/flif-v1-qa35-eff-joint/joint.json:57–59,244–245` |

driver에서도 host 검사와 학습 완료 확인 후에 attempt를 예약한다. 따라서 첫 STOP이 attempt 번호를 소비하지 않았다는 설명은 로그 및 코드와 일치한다. 등록:305–310, `judge/qa35_driver.sh:242–258,268–277`.

다만 첫 STOP을 발생시킨 정확한 shell 전체 명령줄과 heredoc 구성은 **미확인**이다. 로그에는 잘린 bash 명령줄이 남아 있다. 이 부분은 작성자 진술로 구별하면 충분하다.

### 4.3 작성자 재계산 script의 검증 범위

CB-12~15 외에 다음 차이가 있다.

- MIT-BIH의 작성자 script는 네 입력 각각의 양끝을 조합하여 16개 조합을 계산한다. 등록 4-corner의 극단값을 포함하므로 이번 결과에 문제는 없다. 다만 정확한 유리수 구현과 동일하다고 쓰기는 어렵다. `mine/recompute_qa35.py:166,189–195`.
- SHD의 `abs(c-round(c)) < 0.02`는 등록의 6자리 인쇄 정밀도에서 유도되는 정답 수 허용오차 0.001132보다 느슨하다. `mine/recompute_qa35.py:256–261`, `judge/summarize_qa35_shd.py:315–321`.
- 작성자 script는 SHD 신규 S2/S2q의 params·MAC을 검사하지만 저장 F/Q1과 `params_used`까지 같은 범위에서 대조하지 않는다. `mine/recompute_qa35.py:241–252`.
- 작성자 script의 query LIF는 존재 여부와 rho를 검사한다. kind/path/T/N 검사는 세 neo site에 한정된다. `mine/recompute_qa35.py:104–135`.

이번 원 행은 위의 더 엄격한 독립 검사에서도 모두 통과했다.

---

## 5. Q3 판독 과장과 누락

### 5.1 seed 42 제외 분해와 G3 민감도

SHD G1의 정답 수 차이는 다음과 같다.

| seed | 42 | 7 | 2026 | 123 | 1024 |
|---|---:|---:|---:|---:|---:|
| S2−Q1 정답 수 | −171 | −18 | −55 | +46 | −59 |
| S2−S2q 정답 수 | −128 | +33 | +160 | +58 | +109 |

G1에서 seed 42를 제외하면 다음과 같다.

\[
\frac{-18-55+46-59}{4\times2264}\times100
=-0.9496466\ \%p
\]

따라서 탐색적 분해를 넣는 방식 자체는 적절하다. 음의 방향이 남는다는 점도 유용하다. 4-seed 결과에 별도 등록 verdict를 부여하지 않아야 한다. SJ:34–54, 등록:204.

G3에서는 좀 더 균형 잡힌 기술이 필요하다.

- 전체 정답 수 차이 합은 +232다.
- S2q가 특히 낮은 seed 2026과 1024의 차이 합은 +269다.
- 두 seed를 함께 제외하면 평균은 **−0.545 %p (2/1)**다.
- 한 seed씩만 제외한 다섯 경우의 평균은 모두 양수이고 범위는 **+0.795~+3.975 %p**다.

따라서 단일 seed 하나가 G3의 방향을 만든다는 설명은 맞지 않는다. 두 낮은 S2q seed의 영향은 크다. 이 분해 역시 사후 탐색이며 등록된 `shown`은 유지한다. SJ:96–116.

### 5.2 query LIF와 interaction

| 과제 | qa31 Q1−Q2 | qa35 S2−S2q | interaction |
|---|---:|---:|---:|
| MIT-BIH | +0.1374 | +0.0780 | −0.0594 |
| SHD | −1.1396 | +2.0495 | +3.1890 |

근거는 `out/qa31_mitbih_summary.md:10`, `out/qa31_shd_summary.md:8,23`, M:13,25, S:9,35다.

SHD에서는 두 단계의 query 비교 방향이 각 seed에서도 반대다. 따라서 초안:24의 **관찰된 방향 전환**은 충분히 기술할 수 있다.

다만 interaction에는 등록 verdict가 없다. 구조가 query 효과의 방향을 인과적으로 뒤집었다거나 일반적인 effect modification이 입증됐다는 문장은 허용되지 않는다. 등록:259.

### 5.3 checkpoint 선택과 화자별 결과

SHD의 관찰에서 추가할 가치가 가장 큰 한계다.

| seed | S2 best epoch | S2q best epoch | S2−S2q %p |
|---|---:|---:|---:|
| 42 | 25 | 37 | −5.654 |
| 7 | 26 | 23 | +1.458 |
| 2026 | 24 | 19 | +7.067 |
| 123 | 42 | 25 | +2.562 |
| 1024 | 28 | 12 | +4.814 |

다섯 쌍 모두 더 늦은 best epoch가 선택된 조건의 test accuracy가 높다. S2q seed 2026과 1024는 각각 validation accuracy가 약 0.7352, 0.7328로 S2q 다섯 seed 중 높은 두 값이지만 test accuracy는 가장 낮은 두 값이다.

또한 G3의 화자별 평균은 다음과 같다.

| 화자 | S2 | S2q | 차이 |
|---|---:|---:|---:|
| speaker 4 | 70.600 | 72.933 | −2.333 |
| speaker 5 | 84.957 | 78.340 | +6.617 |

근거는 `out/flif-v1-shd-qa35/raw.txt:1–10`, S:3,45,54–55, SJ:589–599,747–757이다.

checkpoint 선택과 validation 화자에서 test 화자로의 일반화 차이가 결과에 기여했을 가능성은 **추측**이다. 주어진 자료로 그 효과의 크기와 원인은 **미확인**이다. 이 관찰은 `seed 붕괴`라는 단정적 표현을 피할 이유가 된다.

### 5.4 energy 설명

CB-03의 근거를 수치로 정리하면 다음과 같다.

| 항목 | MIT-BIH S2 | SHD S2 |
|---|---:|---:|
| 전체 synaptic estimate | 37.814 µJ | 246.743 µJ |
| query Linear MAC | 약 6.49 M | 약 6.55 M |
| 전체 MAC 중 query Linear | 86.985% | 12.547% |
| query Linear 추정 energy | 약 29.845 µJ | 약 30.147 µJ |
| 전체 synaptic estimate 중 비중 | 약 78.9% | 약 12.2% |
| S2−F synaptic estimate | 약 +29.964 µJ | 약 +30.489 µJ |

등록:151–155, M:42–47, S:52–55,85, `M42/model+info+per+layer.txt:18`, `S42/model+info+per+layer.txt:4,11,18`에 근거한 계산이다.

이 표에서 가장 설명력이 좋은 관찰은 **두 과제 모두 F 대비 추가 synaptic 비용의 대부분이 query projection의 MAC 규모와 대응한다**는 것이다.

Q1도 같은 projection을 사용하므로 이것으로 S2−Q1의 작은 차이까지 설명할 수는 없다.

또한 `total_fft_uJ`를 5개 seed에서 평균하면 다음과 같다.

| 과제 | Q1 | S2 |
|---|---:|---:|
| MIT-BIH | 39.985 | 39.799 |
| SHD | 253.478 | 252.870 |

근거는 `raw/mitbih_qa35t_raw.txt:1,5–8`, `raw/stored/flif-v1-mitbih-qa31t/raw.txt:2–3,7,10,13`, S:53–54다.

따라서 `발화율이 낮아도 syops 추정 synaptic energy가 낮아진다고 보장할 수 없다`는 결론은 쓸 수 있다. 모든 energy 정의와 실제 hardware 에너지로 확대하면 안 된다.

### 5.5 이미 들어 있는 중요한 한계

다음은 누락으로 판정하지 않는다. 초안에 이미 들어 있으며 유지할 가치가 있다.

- branch reset, 네 spike stream, branch별 BN, soma mixing 제거가 함께 바뀐다. 동일 parameter 수는 동일한 parameter 배치와 weight decay를 뜻하지 않는다.
- Q1의 마지막 soma는 이미 task-loss 경로 밖이다.
- MIT-BIH는 VAL=0이고 마지막 epoch를 사용한다.
- SHD의 과거 비교군은 저장 행이다. qa35 gate는 1-epoch smoke만 재현했다.
- MIT-BIH의 branch별 발화는 미기록이다.
- S2q는 `k_lif`를 복사한 특정 query LIF다.
- W_q의 squared Frobenius 비중은 기여도 검사가 아니다.

초안:73–74,165–171, 등록:571–590.

추가로 SHD `params_used`는 weak decoder 제외 수치라는 한계를 명시하면 좋다. 실제 task-loss에 관여하는 parameter 전체를 정밀하게 센 수치로 해석하면 안 된다. 등록:575.

---

## 6. Q4 예상 채점

**초안 §4의 13개 채점은 모두 맞다.**

| 예상 | 독립 채점 | 확인 내용 |
|---|---|---|
| P1 | 오답 | no clear 충족, 평균 ≤ 0 실패 |
| P2 | 오답 | 평균 음수, verdict `worse` |
| P3 | 오답 | no clear 충족, 평균 ≤ 0 실패 |
| P4 | **적중** | SHD G2 `no clear difference`, reverse bar only 허용 |
| P5 | 오답 | MIT-BIH 충족, SHD 평균과 verdict 모두 실패. AND 실패 |
| P6 | **적중** | 20/20 pooled pass. MIT-BIH τ 32는 N/A |
| P7 | **적중** | 4/4 구간 충족 |
| P8 | 오답 | E2 학습 네 항목 중 higher 1/4 |
| P9 | **적중** | S2=Q1 parameter 수. 구조 확인 항목 |
| P10 | 오답 | E1 similar 6/8 |
| P11 | 오답 | MIT-BIH E2 higher 0/3 |
| P12 | 오답 | MIT-BIH E3 higher 0/2 |
| P13 | **적중** | SHD E2/E3 6/6, informed |

합계는 **5/13**, 정확도 예상 P1–P5는 **1/5**다. 예상:59–74,139–159, 초안:110–128.

### P7 구간

| 비교 | 반올림 구간 재계산 | 판정 |
|---|---|---|
| MIT-BIH S2/Q1 | [1.004677, 1.005210] | 적중 |
| SHD S2/Q1 | [1.002277023, 1.002277031] | 적중 |
| MIT-BIH S2/F | [4.813367, 4.820778] | 적중 |
| SHD S2/F | [1.140989396, 1.140989406] | 적중 |

SHD의 `energy_x_corners`는 상한이 먼저지만 min/max로 정렬하면 초안의 표와 일치한다. 경계에 걸치는 항목은 없다.

근거는 예상:164–165, `out/flif-v1-qa35-mitbih/flif-v1-qa35-mitbih-decision.json:61–68,92–99`, SJ:57–60,88–91이다.

### blind 정도

현재 채점 결과는 유지한다. 다음 구분을 더 명확히 하는 것을 권고한다.

- **P1–P9**는 작성자 진술 기준으로 11:01 예상 문장 작성 당시 blind다. 저장 결과에 기반한 예상도 포함한다.
- P8 조작화, P5 AND, P6 τ 32 N/A, P7 구간 보류, P1–P3의 bar 처리, P9 구조 확인 분류는 12:07 노출 뒤 12:38에 처음 고정됐다.
- **P10**은 일부 informed, **P11–P12**는 partially informed, **P13**은 informed다.
- P12의 `higher` 채점은 이미 11:43 원문에서 고정됐다. 14:32 정정이 맞다.
- P7과 효율 예상은 학습 run의 활성 pass에 의존하지 않는다.

예상:35–38,50–52,93–97,120–131,139–159. 예상 파일의 SHA는 등록:325의 값과 일치한다. 작성 순서의 독립 시각 증빙은 **미확인**이다.

---

## 7. Q5 PAPER_DRAFT 계획과 baseline 표

### PAPER_DRAFT v0.3.66

계획:4–10의 E37 상태, N80의 주요 정확도·energy·효율 수치, 세 label 및 공동 label은 결과와 맞는다.

수정이 필요한 부분은 CB-03, CB-04, CB-09에 해당하는 영어 해석과 측정 범위다.

계획상 변경 대상은 사용자가 지정한 다섯 범위에 한정된다.

| 변경 대상 | 판정 |
|---|---|
| 버전 줄 | 적합 |
| §5 E37 상태·날짜 | 적합 |
| §6 N80 | 해석 수정 후 적합 |
| §3 C4·C5·C6 근거 목록 | 적합 |
| §8 이력 | 적합 |

주장 문장·등급·상태를 고치겠다는 계획은 없다. 실제 PAPER_DRAFT 본문과 수정 후 diff는 제공되지 않아 **미확인**이다.

### baseline 표

- S2/S2q 신규 4개 행의 평균, sample SD, per-seed, energy, parameter 수, F와의 차이 및 부호 수는 **4/4 일치**한다. 표:27–28,67–68.
- 수록한 qa35 비교는 **16/16 일치**한다. 표:90–109.
- 등록 reading을 인용한 G1–G3 여섯 행은 **6/6 일치**한다.
- EFF 절대값과 판정은 모두 일치한다. 표:111–133.

특히 SHD S2 행의 `reverse bar only` 설명은 맞다.

\[
F-S2=+0.344523\ \%p,\qquad E_F/E_{S2}=0.876432\leq1.5
\]

F가 높은 seed는 3/5다. 다만 `F가 높고`를 **`F의 평균이 높고`**로 고치면 accuracy verdict `no clear difference`와 혼동할 여지가 줄어든다. 표:67, S:8,14, 등록:204–206.

빠진 보고만 행을 추가한다면 다음 값이다.

| 과제 | 비교 | 차이 %p | 양수 / 음수 | energy 비 |
|---|---|---:|---|---:|
| MIT-BIH | S2q−F | +0.00486 | 3/2 | 4.8110× |
| SHD | S2q−F | −2.39399 | 1/3, 동률 1 | 1.1412× |
| MIT-BIH | interaction | −0.05944 | 3/2 | — |
| SHD | interaction | +3.18905 | 4/1 | — |

모두 등록 판정은 없다. M:21,25, S:29,35.

---

## 8. 초안에 넣을 수정 문장 제안

### §0.1 — seed 42 제외 분해

> SHD G1의 5-seed 평균은 −2.270 %p(1/4, reversed)다. seed 42의 −7.553 %p가 평균 차이를 크게 만든다. 이 seed를 제외한 탐색적 평균은 −0.950 %p(1/3)다. 등록 판정은 전체 5개 seed의 결과를 유지한다.

### §0.3 — query와 seed 민감도

> SHD에서 graded−spike query 차이는 qa31의 −1.140 %p에서 qa35의 +2.049 %p로 방향이 바뀌었다. interaction은 +3.189 %p(4/1, 보고만)다. G3에서 한 seed씩 제외한 평균은 모두 양수(+0.795~+3.975 %p)였지만 S2q의 test accuracy가 낮은 seed 2026과 1024를 함께 제외하면 −0.545 %p가 된다. 이 분해는 탐색적이며 등록 판정은 shown이다. 낮은 test accuracy의 원인은 미확인이다.

### §0.5 및 §6 — energy

> S2의 pooled Neocortex test firing rate는 F의 약 1/10이었다. syops 추정 synaptic energy는 Q1 대비 MIT-BIH 1.0049배, SHD 1.0023배였고, F 대비 각각 4.8171배와 1.1410배였다. 두 과제에서 F 대비 추가 비용의 대부분은 real-valued branch membrane을 읽는 query projection의 MAC 규모와 대응한다. 이 projection은 MIT-BIH에서는 전체 MAC의 87.0%, SHD에서는 12.5%를 차지했다. 낮은 firing rate가 낮은 syops 추정 synaptic energy를 보장하지 않는 사례다.

### §3 및 §10 — efficiency

> E1에서 MIT-BIH 학습·추론 시간은 약 6% 감소했다. 학습 peak는 MIT-BIH 3.75%, SHD 2.63% 감소했고 추론 peak는 두 과제에서 거의 같았다. 네 peak 비교 모두 등록된 lower 기준을 충족하지 못했다. SHD의 E1 네 지표는 모두 similar였다. 시간과 peak가 함께 lower인 경우는 보조 비교 E3의 MIT-BIH 학습뿐이었다.

### §7 — F 유지와 C4

> S2는 두 과제의 G2에서 F 대비 accuracy 우월성을 보이지 않았으며 syops 추정 synaptic energy는 더 높았다. 현재 기준 모델 F를 유지하는 판단과 부합한다. C4 관련 근거로는 branch reset·spike stream·BN·soma mixing을 함께 변경한 대안을 검토했으며, 이 대안은 SHD에서 Q1보다 낮았다고 기술한다. G1과 G2의 근거는 서로 독립적이지 않다.

### §8 — 한계 추가

> SHD G1과 G3의 paired sample SD는 각각 3.49, 4.82 %p다. G3의 다섯 seed 모두 speaker-9 validation에서 더 늦은 best epoch가 선택된 조건의 test accuracy가 높았다. G3의 speaker 4와 5에 대한 평균 차이는 각각 −2.333, +6.617 %p였다. 이 관찰은 탐색적이며 checkpoint 선택과 화자별 일반화가 전체 차이에 미친 영향은 미확인이다.

### N80 영어 문장 교체안

> With matched parameter counts and query projection forms, the soma-free variant with self-firing, resetting dendritic branches scored 2.27 percentage points below Q1 on SHD in the five-seed comparison, with lower accuracy in four seeds. MIT-BIH showed no clear difference. Relative to F, its pooled per-neuron Neocortex firing rate was about tenfold lower on both tasks. Its estimated synaptic energy was 1.005× and 1.002× that of Q1 on MIT-BIH and SHD, respectively.

이 문장은 기존 contribution 문장과 등급을 변경하지 않고 N80의 실험 근거 범위에서 사용할 수 있다.

---

## 9. Q6 논문 contribution 관점

| 주제 | 쓸 수 있음 | 쓰지 않음 |
|---|---|---|
| Soma-free ablation | 같은 parameter 수와 query projection 형태를 가진 구조 대안 S2가 SHD에서 Q1보다 낮았다. MIT-BIH에서는 no clear difference였다. | soma가 필수다. soma 단독으로 성능 향상을 설명한다. MIT-BIH에서 두 구조가 동등하다. |
| Graded vs spike query | SHD에서 qa31과 qa35의 관찰 방향이 반대였다. F의 graded pre-reset membrane readout은 설계 선택으로 설명한다. | graded query의 보편적 우월성, spike query의 보편적 우월성, interaction의 인과적 입증. |
| Firing rate와 energy | pooled firing rate가 낮아도 real-valued projection 등의 비용으로 syops 추정 synaptic energy가 감소하지 않을 수 있다. | firing rate만으로 energy 절감을 주장한다. SHD 전체 energy가 query projection에 지배된다고 쓴다. |
| Wall-clock | 해당 RTX A6000 microbenchmark에서 S2는 F·Q1보다 학습·추론 시간이 짧았다. 구현 경로 차이를 함께 명시한다. | soma 제거 자체가 본질적으로 빠르다. end-to-end 학습 비용 또는 hardware energy가 절감됐다. |
| 시간 + 메모리 | E3 MIT-BIH 학습에서 두 지표가 함께 lower였다. E1 MIT-BIH에서는 시간만 lower였다. | query LIF 제거가 시간과 메모리를 함께 줄인다. SHD에서 비용이 동일하다. |
| F 유지 | S2의 F 대비 accuracy 우월성이 입증되지 않았고 추가 synaptic 비용이 있었다는 의사결정 근거. | F의 accuracy 우월성을 qa35가 입증했다. G1과 G2가 독립적으로 F를 지지한다. |

근거는 등록:194–205,253–260,571–590, M:11–13, S:7–15, J:3–24다.

### 감사 범위의 최종 한계

제공된 text artifact와 등록 코드의 범위에서 재계산을 완료했다. 원 worktree의 Git 상태, 이진 checkpoint 자체의 SHA 재검증, checkpoint에서의 W_q 직접 추출, qa30 F의 원 attention 파일 재집계는 **미확인**이다. W_q는 decision에 기록된 비중과 합계, 새 SHD attention은 복사된 CSV, F attention은 기록된 기존 평균을 대조했다. 초안:136, M:49–59, S:70–85, `judge/summarize_qa35_shd.py:443–450`.

**최종 권고는 공동 label `not supported`, 예상 적중 5/13, 기준 모델 F 유지, 기존 주장 문장·등급 유지다. CB-01~04를 우선 바로잡고 나머지 범위와 한계 표현을 보완한 뒤 E37 결과로 기록할 수 있다.**