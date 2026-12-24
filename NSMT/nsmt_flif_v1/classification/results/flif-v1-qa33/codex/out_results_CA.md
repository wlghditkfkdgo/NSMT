# 1. 판정 — 수정 후 사용

**qa33 / E35의 공식 judge 결과는 사용 가능하다.** 원 RESULT 행에서 독립적으로 다시 계산한 33개 비교의 465개 핵심 항목이 모두 일치했다. 등록 label 13개와 예상 채점 39개도 모두 일치했다. 이번 결과의 공식 verdict나 label을 뒤집을 오류는 발견하지 못했다.

수정이 필요한 부분은 다음 세 가지다.

- 제공된 독립 재계산 코드와 출력에는 `causal_label` 오류가 아직 남아 있다.
- 초안 §5의 “같은 크기의 이득”과 “membrane key는 두 과제 모두 채택 근거가 없다”는 결론이 과하다.
- 저장 baseline, checkpoint 선택, 모델 사이의 비용 차이에 관한 한계를 보강해야 한다.

모든 검사는 CPU에서 Python 표준 라이브러리만 사용해 수행했다. 파일 생성·수정, 학습, 평가, GPU 작업은 하지 않았다.

이하 파일 경로는 모두 `in/` 기준이다.

---

# 2. 지적 목록

## P1 — 판정 오류 또는 결론을 바꾸는 과장

| ID | 등급 | 근거(파일:행) | 지적 | 권고 수정 |
|---|---|---|---|---|
| CA-01 | P1 | `mine/recompute_qa33.py:155–164`, `mine/recompute_qa33_out.txt:46`, `mine/qa33_results_draft.md:20–22,27–32`, `out/shd_decision.json:713–717` | 제공된 재계산은 여전히 `causal='bar only'`다. 현재 파일 기준으로는 label **12/13** 일치다. 수정본은 미확인이다. | `bias_label`과 `causal_label`의 result를 accuracy verdict에서 만들고 reading 및 bar를 분리한다. 수정본을 제시하기 전에는 “고친 뒤 13개 모두 일치”를 수기 정정이라고 명시한다. |
| CA-02 | P1 | `mine/qa33_results_draft.md:105–108`, `out/shd_summary.md:15–24`, `mine/baseline_table_qa33.md:73–79`, `prereg_entry_qa33_1251.md:70,89` | “같은 크기의 이득을 D에 bias 또는 mask를 주는 것으로도 평균상 얻는다”는 수치가 뒷받침하지 않는다. 저장 F4 − D4는 +7.412, Db − D4는 +6.970, Dc − D4는 +3.746 %p다. 특히 mask 효과는 크기가 상당히 다르다. B2·C1의 no clear difference도 동등성을 뜻하지 않는다. | “D에서도 bias와 mask를 통해 개선이 관찰됐다”로 한정한다. F와 같은 크기의 효과를 얻었다는 문장은 삭제한다. |
| CA-03 | P1 | `mine/qa33_results_draft.md:82,110`, `mine/baseline_table_qa33.md:46,50–51`, `raw/baseline_suites/flif-v1-shd-qa32/raw.txt:1–10`, `prereg_entry_qa33_1251.md:174` | “membrane key는 두 과제 모두 채택 근거가 없다”는 SHD의 반대 근거를 지운다. 저장 SHD에서 K_m과 K_ms 모두 F보다 평균이 높고 각각 reverse bar only다. 82행도 `K_m − F +1.334`에 반대 방향인 `F − K_m`의 판독을 붙였다. | SHD는 `F − K_m −1.334`, `F − K_ms −2.774`, 두 비교 모두 reverse bar only라고 쓴다. 뚜렷한 정확도 우위 미확인과 adoption bar 통과를 구분한다. |

CA-03에서 qa32의 수치와 bar 방향은 저장 행으로 재현했다. qa32의 공식 judge 원문은 제공되지 않아 해당 판독의 원문 대조는 **미확인**이다.

## P2 — 표현, 검증 범위, 누락

| ID | 등급 | 근거(파일:행) | 지적 | 권고 수정 |
|---|---|---|---|---|
| CA-04 | P2 | `mine/recompute_qa33.py:75–103,175–195`, `judge/summarize_qa33_shd.py:305–348,409–449`, `judge/summarize_qa33_mitbih.py:230–245,374–408,414–438` | 재계산은 SHD 저장·신규 sha와 MIT-BIH 신규 sha를 검사하지 않는다. SHD의 `ht`, MIT-BIH의 `hippo_T`·`causal` 등 예상 밖 key도 통과 가능하다. MIT-BIH는 `pe`가 없어도 0으로 받아들이며, 저장 행의 `update()`가 suite 간 중복 seed를 덮어쓸 수 있다. 이번 입력에는 혼입이 없다. | 등록된 전체 field 집합과 sha를 확인한다. 저장 suite마다 허용 seed를 따로 검사하고 합치기 전 교집합이 비었는지 확인한다. |
| CA-05 | P2 | `mine/recompute_qa33.py:99–103,123–143,153–163,221–238,248–270`, `mine/qa33_results_draft.md:27–32` | 재계산은 SHD energy corner를 실제 계산하지 않고 1.5 근처인지만 표시한다. MIT-BIH interaction corner, withheld 전파, MAC scope, 두 출처의 K_ms 활동 gate도 구현하지 않았다. | 현재 입력에서 중심값과 판독을 재현한 범위와 등록 규칙 전체의 검증 범위를 구분한다. 이번 감사에서 빠진 검사를 독립 수행했으며 결과는 모두 통과했다. |
| CA-06 | P2 | `mine/recompute_qa33.py:155–164,252–271`, `judge/summarize_qa33_shd.py:1034–1040,1078–1092`, `judge/summarize_qa33_mitbih.py:1004–1047,1062–1114` | `rep`의 bar reading, `split`의 supported/against 변환, 비용 실패 사유도 일반적으로 재현되지 않는다. 활동 검사 역시 module 누락 시 빈 목록의 `all()`이 참이 될 수 있고 label에 연결되지 않는다. | 5개 seed 각각 정확히 한 module을 요구하고, 등록 label의 모든 분기와 우선순위를 구현한다. |
| CA-07 | P2 | `mine/qa33_results_draft.md:7–10,17–19,50,54,109`, `prereg_entry_qa33_1251.md:56–57,80,185`, `out/mitbih_summary.md:9–12,26–27` | MIT-BIH의 판정 지표는 test macro-F1이다. “T_h 1 / 2를 MIT-BIH에 쓸 근거가 없다”는 비용과 성능의 다른 교환 조건까지 배제한다. energy 절감 자체는 두 과제에서 모두 확인된다. | 지표를 macro-F1로 명시한다. “뚜렷한 성능 손실 없이 비용을 줄인다는 등록 조건은 충족하지 못했다”로 한정한다. |
| CA-08 | P2 | `mine/qa33_results_draft.md:38–54`, `out/shd_summary.md:25–26`, `out/mitbih_summary.md:20–21`, `prereg_entry_qa33_1251.md:61,79` | A9·A10 직접 비교가 본문에서 빠졌다. 또한 T_h 2의 gap 변화까지 설명하려면 A8도 인용해야 한다. | SHD에서 A9는 not shown, A10은 shown이다. MIT-BIH에서는 둘 다 shown이다. A7·A8을 함께 적는다. |
| CA-09 | P2 | `mine/qa33_results_draft.md:23–25,98`, `prereg_entry_qa33_1251.md:34,94,191–192` | 다른 batch라는 공개는 적절하다. 다만 “code 경로는 build b1에서 bit 단위로 같다고 확인했다”는 범위가 넓다. b1은 base 대비 seed 42, 16 sample, 일반 cross-entropy 한 step 검사다. | 전체 학습 경로의 재현 여부는 미확인이라고 명시한다. 같은 batch 안의 비교와 저장 행을 포함하는 비교를 구분한다. |
| CA-10 | P2 | `mine/qa33_results_draft.md:49,59–60,67–69,97–100`, `out/shd_summary.md:7–8,17–24`, `out/shd_decision.json:847–853,953–959,1036–1042,1285–1291,1451–1457` | seed 분산과 checkpoint 선택의 영향을 더 구체적으로 공개할 필요가 있다. 실제로 seed 42의 F4/F1/F2/Fb/Fc 선택 epoch는 42/18/25/25/13이다. B4의 개선도 일부 seed에 집중된다. | paired 차이의 분산과 조건별 선택 epoch 차이를 적는다. checkpoint 선택이 원인이라는 설명은 추측으로 둔다. |
| CA-11 | P2 | `mine/qa33_results_draft.md:58–73`, `prereg_entry_qa33_1251.md:175,178,188–189` | bias는 query와 무관한 value 혼합 경로와 1,592개 parameter를 추가한다. mask는 허용 항 수와 위치 단서, current scale을 함께 바꾼다. 정규화 가능성은 이미 잘 언급했다. | 위치 정보, 정규화, 발화 변화의 효과를 분리하지 못했다고 명시한다. frozen BN의 prefix-conditioned query 설명에 training BN의 한계를 추가한다. |
| CA-12 | P2 | `mine/qa33_results_draft.md:99,105–109`, `mine/baseline_table_qa33.md:46,56–64,73–77`, `prereg_entry_qa33_1251.md:177,187,195` | 같은 설정의 F > D는 수치상 맞지만 F의 parameter와 energy가 더 크다는 반대 근거가 빠졌다. 특히 SHD F1 / D1 energy는 1.9555배로 bar A가 below다. | 다섯 설정의 성능 우위 옆에 energy 1.224–1.956배를 병기한다. MIT-BIH F/D의 aux loss 0/0.1 차이도 한계에 넣는다. |
| CA-13 | P2 | `mine/qa33_results_draft.md:75–82`, `prereg_entry_qa33_1251.md:84–85,190`, `out/mitbih_summary.md:17–19,29–31,46` | MIT-BIH의 비용 방향은 graded key projection의 MAC 증가로 상당 부분 정해진다. H1은 key 출처와 표현 형태를 함께 바꾸며 H2도 LIF의 여러 효과를 묶는다. | learned efficiency나 key 출처 단독 효과로 확대하지 않는다. H1 seed 1024의 −1.2130 %p와 H3 집중도의 작은 분모를 함께 제시한다. |
| CA-14 | P2 | `mine/qa33_results_draft.md:84–93`, `predictions_qa33.md:1–4`, `prereg_entry_qa33_1251.md:135–137,196` | 예상 채점은 정확하지만 저장 결과를 알고 작성했다는 공개가 초안 §3에 없다. | blind 예상이 아니었다는 점과 작성 순서에 대한 독립적인 시각 증빙은 미확인이라는 점을 적는다. |
| CA-15 | P2 | `mine/qa33_results_draft.md:112–119`, `out/qa33_pool_log.txt:578–579` | qa31의 `sleep 86400`이 검사에 걸려 “멈췄다”는 표현은 검사 주체와 process 종료 주체가 모호하다. “첫 시도” 이전에 또 다른 STOP이 있었는지도 불명확하다. | 사전 process 정리, 첫 driver STOP, 재시작을 시간순으로 분리한다. qa31 process를 직접 종료했다면 그 사실을 능동형으로 기록한다. |

## P3 — 사소한 수정

| ID | 등급 | 근거(파일:행) | 지적 | 권고 수정 |
|---|---|---|---|---|
| CA-16 | P3 | `mine/baseline_table_qa33.md:66–79`, `mine/baseline_table_qa33.py:191–201,209` | “같은 설정끼리”라는 제목 아래 B2·C1의 비대칭 설정 두 행이 함께 있다. | 마지막 두 행을 “추가 비교 — D에만 bias / mask 적용”으로 분리한다. |
| CA-17 | P3 | `mine/baseline_table_qa33.py:17–37,46,139–140`, `judge/summarize_qa33_mitbih.py:123,230–245` | `ABSENT`는 지정된 세 key에 대해서는 정확하다. 다른 option key, 중복 token, sha 접두사까지 엄격히 방어하지는 않는다. | 재사용할 때 정확한 sha와 허용 field 집합을 검사한다. |
| CA-18 | P3 | `out/mitbih_decision.json:1026–1034`, `out/mitbih_summary.md:57`, `mine/baseline_table_qa33.md:26`, `raw/mitbih_qa33t_raw.txt:1,5,9–11` | K_ms 평균은 정확히 91.5495%다. 두 표는 binary float 변환 결과 91.549%로 표시한다. 일반적인 십진 반올림은 91.550%다. 판정에는 영향이 없다. | 보고값을 91.5495%로 쓰거나 십진 반올림 방식을 통일한다. |
| CA-19 | P3 | `mine/qa33_results_draft.md:79,99`, `out/shd_summary.md:63`, `judge/summarize_qa33_shd.py:733–737` | “해마다 H3”는 오기다. attention 곱을 세지 않는다는 설명과 full product로 센다는 설명도 구분이 필요하다. | “seed마다 H3”로 고친다. syops와 별도 `attn_ops.csv` 추정을 명시적으로 나눈다. |

---

# 3. Q1 재계산 대조 요약

## 3.1 비교 항목별 일치 수

judge와 사용자 재계산을 import하거나 실행하지 않았다. 원 행을 별도로 파싱하고 `Fraction`으로 등록 비교를 계산했다.

| 대조 항목 | SHD | MIT-BIH | 합계 |
|---|---:|---:|---:|
| 비교 수 | 20/20 | 13/13 | **33/33** |
| per-seed 차이 | 100/100 | 65/65 | 165/165 |
| 평균 차이 | 20/20 | 13/13 | 33/33 |
| 양수·음수 seed 수 | 40/40 | 26/26 | 66/66 |
| verdict | 20/20 | 13/13 | 33/33 |
| reading | 20/20 | 13/13 | 33/33 |
| pair energy 비 | 16/16 | 11/11 | 27/27 |
| pair energy corner | 32/32 | 22/22 | 54/54 |
| bar A·B | 32/32 | 22/22 | 54/54 |
| **핵심 항목 합계** | **280/280** | **185/185** | **465/465** |

비교 수 자체는 합계에 중복 산입하지 않았다. interaction에는 energy와 bar를 적용하지 않았다.

근거는 `out/shd_decision.json:31–684`, `out/mitbih_decision.json:54–585`, `out/shd_summary.md:7–26`, `out/mitbih_summary.md:9–21`이다.

추가 확인 결과도 모두 일치했다.

| 추가 항목 | 결과 |
|---|---:|
| SHD energy corner 판정 안정성 | 32/32 |
| MIT-BIH pair 4-corner 판정 안정성 | 44/44 |
| MIT-BIH interaction 2-corner 판정 안정성 | 4/4 |
| 조건별 평균 성능 및 평균 syn energy | 36/36 |
| twin energy 비 및 두 corner | 42/42 |
| 조건별 per-seed `rho_hippo` | 90/90 |
| MAC 등록값 및 관측값 | 82/82 |
| K_ms 활동값, 5 seed × 2개 출처 | 10/10 |
| H2·H3 seed 집중도 | 2/2 |
| 등록 task label | 13/13 |
| joint label | 2/2 |
| 예상 채점 | 39/39 |

MAC 82개는 SHD 저장·신규 50개와 MIT-BIH 신규·gate 32개다.

근거는 `out/shd_decision.json:721–805,806–1584`, `out/mitbih_decision.json:622–813,814–1057`, `out/joint_summary.md:3–22`다.

**작은 정밀도 차이**도 확인했다. SHD `cells.acc`와 `acc_per_seed`는 출력된 소수 6자리 `acc`에서 계산한다. 정답 수로 다시 계산한 조건 평균과의 최대 차이는 약 0.0000188 %p다. 모든 비교의 `d_exact`, `mean_exact`는 정답 수 기반 계산과 정확히 일치했다. 표의 표시값이나 verdict에는 영향이 없다.

근거는 `judge/summarize_qa33_shd.py:960–985,1208–1217`이다.

## 3.2 행 선택과 출처

### SHD

| 조건 | `cond` | `pe` | `hippo_T` | `causal` | 원 행 |
|---|---|---:|---|---|---|
| F4 | F | 0 | 없음 | 없음 | `raw/shd_qa30_stored_raw.txt:7,11,17,22,28` |
| D4 | D | 0 | 없음 | 없음 | `raw/shd_qa30_stored_raw.txt:1,6,14,19,27` |
| F1 | F | 0 | 1 | 없음 | `raw/shd_qa33_raw.txt:36–40` |
| F2 | F | 0 | 2 | 없음 | `raw/shd_qa33_raw.txt:31–35` |
| D1 | D | 0 | 1 | 없음 | `raw/shd_qa33_raw.txt:26–30` |
| D2 | D | 0 | 2 | 없음 | `raw/shd_qa33_raw.txt:21–25` |
| Fb | F | 1 | 없음 | 없음 | `raw/shd_qa33_raw.txt:13,15,17,19–20` |
| Db | D | 1 | 없음 | 없음 | `raw/shd_qa33_raw.txt:2–4,7,9` |
| Fc | F | 0 | 없음 | 1 | `raw/shd_qa33_raw.txt:11–12,14,16,18` |
| Dc | D | 0 | 없음 | 1 | `raw/shd_qa33_raw.txt:1,5–6,8,10` |

각 조건에 등록 seed가 정확히 한 번씩 존재한다. 저장 sha `72a795f44`, 신규 sha `f543121da`, 저장 raw 전체 SHA-256도 등록값과 일치한다.

### MIT-BIH

| 조건 | suite 또는 조건 | 원 행 |
|---|---|---|
| F4, seed 42/7/2026 | rd, `ebcf18399` | `raw/mitbih_rd_stored_raw.txt:15,33,51` |
| F4, seed 123/1024 | qa15t, `6de61f99b` | `raw/mitbih_qa15t_stored_raw.txt:6,11` |
| D4, seed 42/7/2026 | r1, `546d16ba5` | `raw/mitbih_r1_stored_raw.txt:1,3,5` |
| D4, seed 123/1024 | qa15t, `6de61f99b` | `raw/mitbih_qa15t_stored_raw.txt:3,10` |
| F1 | `rd_pop_lif_memd`, ht=1 | `raw/mitbih_qa33t_raw.txt:25,27–30` |
| F2 | `rd_pop_lif_memd`, ht=2 | `raw/mitbih_qa33t_raw.txt:13,16,19,21,26` |
| D1 | `spkall_lif`, ht=1 | `raw/mitbih_qa33t_raw.txt:14,20,22–24` |
| D2 | `spkall_lif`, ht=2 | `raw/mitbih_qa33t_raw.txt:6–8,12,17` |
| K_m | `_nkm`, ht 없음 | `raw/mitbih_qa33t_raw.txt:2–4,15,18` |
| K_ms | `_nkms`, ht 없음 | `raw/mitbih_qa33t_raw.txt:1,5,9–11` |

저장 행 네 묶음의 등록 content hash도 모두 일치했다. 신규 30행은 모두 `f543121da`이고 `pe=0`, `val=0`, `wdx=1`, F 계열 `aux=0`, D 계열 `aux=0.1`이다.

등록 기준은 `judge/qa33_reg.py:40–52`, `judge/summarize_qa33_mitbih.py:181–188,367–409`이다.

### 실행 및 artifact 교차검증

- pool log의 RESULT 74행과 raw 74행이 일치한다. `DONE(rc=0)`도 74개다.
- 74개 run의 `run_dir.txt`를 raw의 `dir`과 일대일 대응시켰다.
- `logargs.txt`의 seed, `hippo_T`, `ssa_pe`, `attn_causal`, `neo_key_mem`이 모두 일치한다.
- 74개 confusion matrix로 성능을 다시 계산했고, SHD checkpoint 선택 및 MIT-BIH 마지막 epoch 기록도 일치했다.
- 제공된 hash 기록과 대조 가능한 text artifact 432개가 일치했다.
- MIT-BIH gate 두 행은 저장 seed 42 행과 각각 39 field가 일치한다.

근거는 `out/qa33_pool_log.txt:16–26,28–309,382–384,578–579`, `out/mitbih_decision.json:38–52`다. artifact의 예는 `runs/flif-v1-shd-qa33__F_pe0_cz_seed42/logargs.txt:64–65,81–82`, 같은 폴더의 `best_epoch.txt:1`, `final+result.csv:1–2`다.

**미확인 범위:** SHD gate의 기준 qa30 smoke 원본 자체, 실제 weight 329개 전체, 원 dataset snapshot, Git worktree는 제공되지 않았다. 해당 검사는 driver와 judge의 통과 기록으로 확인했다. 실제 weight 재평가는 수행하지 않았다.

## 3.3 K_ms 활동과 seed 집중도

| seed | `neuron_energy.csv` rho | 재평가 rho | gate |
|---|---:|---:|---|
| 42 | 0.1089022524 | 0.1089022524 | pass |
| 7 | 0.1092495517 | 0.1092495517 | pass |
| 2026 | 0.1168586957 | 0.1168586957 | pass |
| 123 | 0.0816293402 | 0.0816293402 | pass |
| 1024 | 0.1064895228 | 0.1064895228 | pass |

다섯 run 모두 `data_block.0.ssa.k_lif.neuron`이 정확히 한 행씩 존재한다. 두 출처의 차이는 0이며 최솟값도 0.001보다 충분히 높다.

근거는 `runs/flif-v1-mitbih-qa33t__rd_pop_lif_memd_nkms_lr0.01_v0_wdx_seed42/neuron_energy.csv:4` 및 나머지 네 seed의 동일 파일 4행, `raw/flif-v1-qa33-mitbih-reeval.json:2452,2540,2628,2716,2804`, `out/mitbih_decision.json:622–640`이다.

집중도도 정확하다.

- H2는 `0.7339 / 1.0347 = 70.9288%`.
- H3은 `−0.4161 / 0.2127 = −195.6276%`.

H3은 분모가 작고 부호가 상쇄되어 음의 큰 비율이 나온다. 일반적인 기여율로 해석하면 안 된다.

근거는 `out/mitbih_summary.md:17–19,46`, `out/mitbih_decision.json:789–811`이다.

---

# 4. Q2 등록 준수

**검토한 공식 비교와 label 규칙은 등록 §6 및 judge docstring과 일치한다.**

| 검사 | 판정 | 근거 |
|---|---|---|
| SHD 정답 수 기반 verdict | 적합 | `judge/summarize_qa33_shd.py:288–294,943–948,960–994` |
| SHD energy 경계에서 해당 bar만 withheld | 적합 | `judge/summarize_qa33_shd.py:951–957,975–1009` |
| MIT-BIH pair 4-corner, interaction 2-corner | 적합 | `judge/summarize_qa33_mitbih.py:912–952` |
| MIT-BIH 경계에서 비교 전체 withheld | 적합 | `judge/summarize_qa33_mitbih.py:966–989` |
| bias / causal result와 reading·bar 분리 | 적합 | `judge/summarize_qa33_shd.py:1088–1123` |
| SHD cost MAC 범위 | 적합 | `judge/summarize_qa33_shd.py:1012–1014,1043–1075,1126–1129` |
| MIT-BIH cost MAC 범위 및 우선순위 | 적합 | `judge/summarize_qa33_mitbih.py:1013–1059,1136–1151` |
| K_ms 양쪽 출처 활동 gate | 적합 | `judge/summarize_qa33_mitbih.py:847–878,1073–1114,1165–1201` |
| joint supported·withheld 별도 집계 | 적합 | `judge/summarize_qa33.py:142–152` |
| 예상 verdict·range 분리 | 적합 | `judge/summarize_qa33.py:202–248` |

### label 최종 대조

| label | SHD | MIT-BIH |
|---|---|---|
| rep_label | not shown | shown |
| th1_cost_label | supported | not supported (accuracy) |
| th2_cost_label | supported | not supported (accuracy) |
| split_label | not shown | not shown |
| bias_label | shown | — |
| causal_label | not shown | — |
| cost_label | — | supported |
| key_label | — | bar only |
| reference_label | — | not shown |

- `th1_joint`는 one task (SHD), supported 1/2, withheld 0/2.
- `split_joint`는 neither, supported 0/2, withheld 0/2.

근거는 `out/shd_summary.md:30–35`, `out/mitbih_summary.md:25–33`, `out/joint_summary.md:3–16`이다.

### causal_label 첫 판 오류에 대한 답

**사용자의 결론이 맞다.**

C1의 올바른 분해는 다음과 같다.

| field | 값 |
|---|---|
| mean | +3.666078 %p |
| seed 부호 | 3 / 2 |
| accuracy verdict | no clear difference |
| bar A | pass |
| bar B | below |
| reading | bar only |
| causal_label.result | **not shown** |

`bias_label`과 `causal_label`의 result는 accuracy verdict 기반이다. `bar only`를 result로 사용하는 것은 등록 정의에 어긋난다.

반면 H2의 `key_label = bar only`는 올바르다. 이 label은 활동 gate 통과 뒤 H2의 reading을 사용한다.

근거는 `prereg_entry_qa33_1251.md:82–85`, `out/shd_decision.json:713–717`, `judge/summarize_qa33_mitbih.py:1090–1104`다.

한 가지 문서상 주의점이 있다. MIT-BIH judge docstring의 55행은 두 rho 출처의 불일치도 label 보류처럼 읽힐 수 있다. 실제 구현은 허용 오차를 넘는 불일치에서 STOP하고, 유효한 두 측정값 중 하나라도 저활성이면 label을 보류한다. 이번에는 차이가 0이라 영향이 없다. `judge/summarize_qa33_mitbih.py:51–55,77–81,868–878` 참조.

---

# 5. Q3 판독의 허용 범위

## A. Hippocampus 반복

### SHD T_h 1

“비용 0.40배, 뚜렷한 손실 없음”은 **범위를 명시하면 사용 가능**하다.

| 항목 | 독립 계산 |
|---|---:|
| F4 − F1 | +0.415194 %p |
| 부호 | 3 / 2 |
| paired 차이의 sample SD | 6.490 %p |
| per-seed 범위 | −6.493 ~ +8.790 %p |
| E(F1) / E(F4) | 0.395292 |
| energy 절감률 | 60.47% |
| bar A / B | below / below |
| th1_cost_label | supported |

비용은 SHD F의 bias off, mask 없음, 고정 test set, syops synaptic energy에 한정된다. 성능 보전, 동등성, 비열등성, hardware 효율을 의미하지 않는다.

근거는 `out/shd_summary.md:7,31,41,52–54`, `prereg_entry_qa33_1251.md:80,89,194–195`다.

### MIT-BIH T_h 1 / 2

F와 D 모두 T_h 4가 T_h 1·2보다 등록 규칙에서 뚜렷하게 높다는 판독은 맞다.

다만 직접 비교를 추가해야 한다.

| 비교 | SHD | MIT-BIH |
|---|---|---|
| A9 F2 − F1 | +1.219, 3/2, not shown | +1.1529, 5/0, shown |
| A10 D2 − D1 | +1.846, 5/0, shown | +1.1456, 5/0, shown |

MIT-BIH에서는 T_h 2가 T_h 1보다 성능이 뚜렷하게 높다. 동시에 F2의 energy는 F4의 0.5177배다. 따라서 T_h 2가 모든 활용 조건에서 부적절하다고 결론 내릴 수 없다.

근거는 `out/mitbih_summary.md:9–12,20–21,39–44`, `out/shd_summary.md:25–26`이다.

### F − D 우위 변화

초안에서 shown → bar only를 우위 감소의 근거로 사용하지 않은 것은 **정확하다**.

MIT-BIH의 경우,

- 저장 T_h 4는 +0.555 %p, shown.
- T_h 1은 +0.4370 %p, bar only.
- T_h 2는 +0.4443 %p, bar only.
- A7은 −0.1180 %p, 2/3, not shown.
- A8은 −0.1107 %p, 1/4, not shown.

A8은 음수 seed가 4개지만 평균 크기가 기준에 미달한다. 두 interaction 모두 언급하는 것이 정확하다.

근거는 `out/mitbih_summary.md:13–16`, `mine/baseline_table_qa33.md:70–72`다.

## B. relative position bias

다음 판독은 사용 가능하다.

- B1에서 Fb > Db, 5/5 shown.
- B3에서 Db > D4, 5/5 shown.
- B4에서 Fb > F4, 4/5 shown.
- 관측 평균 gap은 +7.412에서 +4.426 %p로 작아졌다.
- B5는 −2.986 %p, 2/3, not shown이므로 gap 감소가 등록 규칙에서 확인됐다는 주장은 하지 않는다.

`out/shd_summary.md:15–19`, `prereg_entry_qa33_1251.md:70`이 근거다.

**추가 공개할 나쁜 소식:** B4의 per-seed 차이는 +0.49, −1.72, +1.02, +11.17, +8.97 %p다. 마지막 두 seed가 전체 평균 개선을 사실상 주도한다. 앞 세 seed만의 평균은 −0.074 %p다. 이는 탐색적 분해이며 등록 verdict를 변경하지 않는다.

Fb가 baseline 표의 SHD 내부 모델 가운데 가장 높은 평균이라는 설명도 맞다. 추가적인 우월성 판정은 허용되지 않는다. `mine/baseline_table_qa33.md:46–64` 참조.

## C. causal attention mask

C2에서 D가 오른다는 설명은 적합하다. 다만 C1과 C4를 반드시 구분해야 한다.

- C1 F4 − Dc는 +3.666, 3/2, bar only.
- C2 Dc − D4는 +3.746, 4/1, shown.
- C3 Fc − F4는 +0.671, 2/3, bar only.
- C4 Fc − Dc는 +4.337, 5/0, shown.
- C5는 −3.074, 3/2, not shown.

C1의 paired 차이 sample SD는 7.390 %p다. C2에서도 seed 2026은 −5.919 %p다. 평균 개선만 제시하면 이 불안정성이 잘 드러나지 않는다.

근거는 `out/shd_summary.md:20–24`다.

**추측:** 허용 연결 수 감소가 정규화로 작용했을 가능성, 행별 연결 수가 위치 단서를 제공했을 가능성, current scale 변화가 발화에 영향을 미쳤을 가능성이 있다. 이들의 상대적 기여는 미확인이다.

허용 항 수 10,000 → 5,050과 dense product 뒤 mask를 적용한다는 사실은 등록 문서에서 확인된다. `prereg_entry_qa33_1251.md:189` 참조.

## K. membrane key

MIT-BIH H1·H2·H3의 수치와 초안의 개별 판독은 적합하다.

다만 H1에서 K_m의 성능 평균은 F4보다 높다. seed 1024의 F4 − K_m은 −1.2130 %p이고 나머지 네 seed의 차이와 비교해 크다. H2의 bar only도 공개해야 한다.

SHD까지 포함하면 다음 표가 안전하다.

| 과제 | 비교 | 평균 %p | F가 높은 seed | reading |
|---|---|---:|---:|---|
| MIT-BIH qa33 | F4 − K_m | −0.1644 | 3/5 | not shown |
| MIT-BIH qa33 | F4 − K_ms | +0.0425 | 4/5 | not shown |
| SHD qa32 | F − K_m | −1.3339 | 2/5 | reverse bar only |
| SHD qa32 | F − K_ms | −2.7739 | 2/5 | reverse bar only |

근거는 `out/mitbih_summary.md:17–19`, `mine/baseline_table_qa33.md:46,50–51`, `raw/baseline_suites/flif-v1-shd-qa32/raw.txt:1–10`이다.

추가로 SHD의 K_m / F energy는 약 1.0252배이며, MIT-BIH의 1.8153배와 상당히 다르다. 비용 불리함도 과제별로 분리해 읽어야 한다.

## §5 contribution

| 초안 표현 | 감사 판단 |
|---|---|
| 같은 설정끼리 SHD F > D, 다섯 설정 모두 5/5 shown | 사용 가능. 저장 qa30 한 설정과 qa33 네 설정임을 명시 |
| D에 bias / mask를 주어 같은 크기의 이득을 얻음 | 삭제 |
| “F만이 주는 이득”이라는 문장을 쓸 수 없음 | 독점적인 효과를 입증하지 못했다는 뜻으로 사용 가능 |
| T_h 1의 비용 절감이 과제 의존적 | 비용 절감과 성능 손실 여부를 분리해 수정 |
| membrane key는 두 과제 모두 채택 근거가 없음 | 삭제 |

추가로 저장 SHD의 late additive fusion L이 F보다 +2.915 %p 높고, F − L은 reversed라는 반대 근거도 contribution 논의에 남겨야 한다. F > D만으로 query-only coupling의 필요성을 입증할 수 없다.

근거는 `mine/baseline_table_qa33.md:46,52,56,73–79`, `prereg_entry_qa33_1251.md:174–178`이다.

---

# 6. Q4 baseline 표

**수치는 사용 가능하다.** 표 생성 코드를 실행하지 않고 `raw/baseline_suites/`에서 별도로 행을 선택해 다시 계산했다.

| 검사 | 일치 |
|---|---:|
| MIT-BIH bias off 모델 행 | 20/20 |
| MIT-BIH bias on 모델 행 | 9/9 |
| SHD 모델 행 | 19/19 |
| 위 행 중 qa33 신규 행 | 14/14 |
| 설정별 F − D 표 | 10/10 |
| qa33 등록 판독 인용 | 18/18 |

표의 평균, sample SD, 보조 성능 지표, energy, parameter, gap, seed 수가 해당 계산 방식으로 재현됐다. CA-18의 십진 반올림 차이는 별도다.

### ABSENT 필터

`mine/baseline_table_qa33.py:26–37`에서 `ht`, `hippo_T`, `causal` 중 요청하지 않은 key가 있으면 제외하는 처리는 정확하다.

특히 다음이 확인됐다.

- SHD Fb/Db는 `pe=1`이며 `hippo_T`·`causal`이 없다.
- SHD Fc/Dc는 `pe=0`, `causal=1`이며 `hippo_T`가 없다.
- MIT-BIH K_m/K_ms에는 `ht`가 없다.
- 저장 F4/D4에 신규 변형 key가 섞이지 않았다.

근거는 `mine/baseline_table_qa33.py:66–71,139–162`, `judge/qa33_reg.py:40–51`이다.

### 판독 방향

| 행 | 표의 수치 방향 | 등록 비교 | 판단 |
|---|---|---|---|
| Fb | F4 − Fb = −3.984 | B4 Fb − F4, shown | 반대 방향 표기 정확 |
| Fc | F4 − Fc = −0.671 | C3 Fc − F4, bar only | 반대 방향 표기 정확 |
| Db | F4 − Db = +0.442 | B2, bar only | 정확 |
| Dc | F4 − Dc = +3.666 | C1, bar only, causal_label not shown | 정확 |
| D1/D2 | F4 − D1/D2 | 등록 비교 없음 | 보고만 정확 |

F1 − D1과 F2 − D2는 각각 A5와 A6로 등록된 비교이므로 설정별 표에 판독을 붙인 것도 정확하다.

근거는 `mine/baseline_table_qa33.md:21–26,57–64,70–79`, `out/shd_summary.md:11–12,15–23`, `out/mitbih_summary.md:13–14`다.

이전 batch의 공식 판독 원문 및 외부 논문 발표 수치의 출처 대조는 **미확인**이다. 이번 감사에서는 제공된 저장 RESULT와 qa33 등록 판독을 검증했다.

---

# 7. Q5 예상 채점과 공개

`predictions_qa33.md`의 예상 표는 등록 §8의 예상 표와 일치한다. SHA-256도 등록값과 일치했다.

예상값을 원문에서 읽어 별도로 채점한 결과는 다음과 같다.

| 범주 | 적중 | 오답 | 미채점 |
|---|---:|---:|---:|
| verdict | 10/14 | 4 | 0 |
| range | 14/18 | 4 | 0 |
| label | 1/1 | 0 | 0 |
| run | 1/1 | 0 | 0 |
| activity | 5/5 | 0 | 0 |

**judge의 채점 39개가 모두 일치한다. 초안 §3의 오답 목록도 완전하다.**

| ID | 대상 | verdict | range |
|---|---|---|---|
| PA1 | MIT-BIH A1 | 오답 | 오답 |
| PA4 | SHD A3 | 오답 | 적중 |
| PB3 | SHD B4 | 오답 | 오답 |
| PC1 | SHD C1 | 오답 | 적중 |
| PA6 | MIT-BIH F1 / F4 energy | 해당 없음 | 오답 |
| PA6 | MIT-BIH D1 / D4 energy | 해당 없음 | 오답 |

PA5의 과제별 분리, PA6의 조건 평균 energy 비, PA7의 네 활동 비교와 run 집계, PK1의 cost_label 별도 채점, PK2의 수치 verdict, PK3의 활동 gate가 모두 적절하다.

근거는 `predictions_qa33.md:8–25`, `prereg_entry_qa33_1251.md:135–169`, `out/joint_summary.md:20–64`, `mine/qa33_results_draft.md:84–93`이다.

---

# 8. Q6 운영 기록

**qa33 종료 기록은 정확하다. qa35와 qa31 관련 사실관계는 미확인이다.**

`out/qa33_pool_log.txt:578–579`에서 16:26:59, judge rc 0/0/0, ALL DONE을 확인했다.

`mine/qa33_results_draft.md:114–119`의 나머지 내용은 문장 수준에서 다음과 같이 판단한다.

- 첫 STOP 시각, 검사에 걸린 문자열, 학습 시작 전 중단, 재시작 시각을 공개한 구성은 적절하다.
- `sleep 86400`을 누가 종료했는지 명시해야 한다.
- qa31 process가 걸린 시점이 정식 driver 첫 실행 전 사전 점검인지, 별도 driver STOP인지 구분해야 한다.
- “아무 job도 시작하지 않았다”는 “해당 qa35 시도에서 학습 job을 시작하지 않았다”로 범위를 명확히 한다.
- false positive, qa31의 종료 상태, qa35 재시작 및 precheck 통과는 제공된 자료로 독립 확인할 수 없다.

---

# 9. 초안에 넣을 수정 문장 제안

## §0 및 §1 — 독립 재계산

> 독립 재계산 첫 판의 33개 비교 수치와 reading은 judge와 일치했다. 다만 SHD causal_label의 result에 C1의 reading인 bar only를 잘못 사용했다. 등록 정의에 따른 result는 not shown이다. 제공된 첫 판의 label은 12/13개가 일치하며, Codex CA의 별도 재계산에서는 등록 label 13개가 모두 judge와 일치했다.

## §2 A — 반복과 비용

> SHD에서 F의 T_h 1은 T_h 4 대비 추정 synaptic energy가 0.3953배였다. F4 − F1은 +0.415 %p(3/2), paired 차이의 SD는 6.49 %p였으며, 두 adoption bar 모두 below였다. 등록 th1_cost_label은 supported다. 동등성이나 비열등성은 검증하지 않았다.
>
> MIT-BIH에서는 F와 D 모두 T_h 1과 2에서 T_h 4보다 test macro-F1이 뚜렷하게 낮았다. F의 추정 synaptic energy는 각각 0.2910배와 0.5177배였지만, 뚜렷한 성능 손실 없이 비용을 줄인다는 등록 조건을 충족하지 못했다. 직접 비교 A9와 A10에서는 T_h 2가 T_h 1보다 두 모델 모두 높았다.
>
> F의 D 대비 gap 변화는 두 과제의 A7과 A8 모두에서 확인되지 않았다. 각 설정의 shown과 bar only 차이만으로 우위 감소를 주장하지 않는다.

## §2 B / C — bias와 mask

> SHD에서 D의 상대 위치 bias 적용 시 평균 개선은 +6.970 %p(5/5), causal mask 적용 시 평균 개선은 +3.746 %p(4/5)였다. F도 bias 적용 시 +3.984 %p(4/5) 개선됐다. bias를 두 모델 모두 사용한 경우 관측 평균 gap은 +7.412에서 +4.426 %p로 작아졌지만, B5와 C5 모두 등록 interaction 기준을 충족하지 못했다.
>
> bias는 query와 무관한 value 혼합 경로와 parameter를 추가한다. causal mask는 허용 연결 수를 10,000개에서 5,050개로 줄이고 위치 단서도 제공한다. 정규화 효과, 위치 정보, current scale과 발화 변화가 각각 얼마나 기여했는지는 미확인이다.

## §2 K — membrane key

> MIT-BIH에서 F4 − K_m은 −0.1644 %p(3/2), F4 − K_ms는 +0.0425 %p(4/1)로 모두 not shown이었다. K_m − K_ms는 +0.2069 %p(4/1), bar only였다. K_m의 추정 synaptic energy는 F4의 1.8153배였고 MAC 증가가 비용 방향의 상당 부분을 설명한다. H3은 seed마다 H1 + H2이므로 독립 결과가 아니다.
>
> 별도 SHD qa32에서는 F − K_m과 F − K_ms가 각각 −1.334, −2.774 %p였고 두 비교 모두 reverse bar only였다. 두 과제에서 membrane key의 뚜렷한 성능 우위는 확인되지 않았다. SHD에서는 두 membrane key 조건 모두 adoption bar를 통과했다.

## §4 — 한계 추가

> 저장 F4/D4와 신규 조건은 batch와 commit이 다르다. SHD gate는 seed 42의 1 epoch smoke만 재현했고 MIT-BIH gate는 seed 42의 30 epoch 결과를 재현했다. build b1은 검사한 기본 경로와 한 step에 한정된다. SHD에서는 화자 9 validation으로 선택한 checkpoint의 epoch도 조건마다 달랐다. 따라서 저장 행과의 차이에는 학습 변동과 checkpoint 선택의 영향이 포함될 수 있다.
>
> syops synaptic energy는 attention 행렬곱을 제외한다. 별도 attention 연산 추정에서는 causal mask 적용 전의 전체 q kᵀ 위치를 대상으로 0이 아닌 곱을 세고, A v는 mask 적용 뒤 계산한다.

## §5 — contribution

> SHD에서 T_h 4·2·1, 두 모델 모두 bias 적용, 두 모델 모두 causal mask 적용의 다섯 설정에서 F가 D보다 모든 seed에서 높았고 각각 shown이었다. F의 추정 synaptic energy는 같은 설정의 D보다 1.224–1.956배였다.
>
> D 자체에서도 bias와 causal mask를 통한 개선이 관찰됐다. 이 결과만으로 F의 개선이 membrane query에 고유한 효과임을 입증할 수 없다. F와 D의 parameter 수와 표현 경로도 다르다.
>
> Hippocampus 반복 감소로 추정 synaptic energy가 두 과제에서 모두 줄었다. 뚜렷한 성능 손실 없이 비용을 줄인다는 등록 조건은 SHD의 F에서만 충족했다.

---

**최종 권고:** 공식 judge 결과와 예상 채점은 유지한다. CA-01~03을 우선 수정하고, A9·A10, 저장 baseline의 검증 범위, SHD의 seed·checkpoint 변동, F/D 비용 차이를 추가한 뒤 결과 기록으로 사용한다.