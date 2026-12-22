# 판정 — 수정 후 사용

**등록 실행의 결과 숫자와 판정은 모두 맞다. 재실행할 근거는 없다.** coordinator의 예측 채점도 전부 일치한다. 다만 결과 기록과 paper 문장에는 비교의 범위, energy 집계 방식, 중간 결과 열람, 기존 결과와의 관계를 더 정확히 적어야 한다.

원본 Git 저장소의 등록 tag까지 직접 대조했다. run folder 11개는 요청대로 판정기 code 경로와 출력으로만 확인했다. 어떤 파일도 변경하지 않았다.

## P1 — 판정 변경 또는 재실행이 필요한 문제

**없음.**

- 독립 재계산한 6개 비교의 seed별 차이, 평균, 부호 수, energy ratio, verdict, bar A/B, reading이 모두 일치한다. 24개 rounding corner에서 판정 변경은 0개다.
- 등록 tag의 판정기를 메모리에서 다시 실행한 결과, 직접 확인할 수 없는 `weights_sha256`을 제외한 decision JSON 전체가 일치했다. 원래 JSON에서 생성한 Markdown도 제공된 summary와 byte 단위로 일치했다.
- 등록 tag와 `code/` 7개 파일, `stored/` 4개 raw 전체가 각각 일치한다. 등록된 학습 파일 5개 blob 및 통합 허용 목록도 일치한다.
- 중간 RESULT 열람은 공개해야 하지만, 사전 고정된 판정과 예측 채점을 무효화할 사유는 확인되지 않았다.

근거는 `prereg_entry_qa29.md:187–230`, `code/summarize_qa29.py:585–738`, `driver.out:72–117`, `recompute_qa29.out:1–12`이다.

## P2 — 결과 기록 전에 수정할 사항

### P2-1. C2의 관측 방향과 정확도 주장을 명확히 구분한다

초안의 “QKs 평균이 Qs보다 높다”는 사실이며, 그 자체로 §1 금지를 우회하지 않는다. 다만 단독 결론이나 contribution의 근거로 쓰면 문제가 된다.

권장 표현은 다음과 같다.

> 핵심 비교 C2에서 관측된 5-seed 평균 test macro-F1은 QKs가 Qs보다 0.2943 %p 높았고, 5개 중 4개 seed에서 같은 방향이었다. 평균 차이가 등록 기준 0.5 %p에 미달하여 verdict는 no clear difference이며, QKs 방향의 adoption bar만 통과했다(reverse bar only).

C2에서 QKs가 정확도 우위를 보였다거나 더 나은 routing이라는 결론은 허용되지 않는다. 가설의 예상 방향이 관측 평균과 반대였다는 기술은 가능하다. Hippocampus 내용을 제거해서 성능이 올랐다는 인과 해석도 금지해야 한다.

근거는 `prereg_entry_qa29.md:49,52–66,191–197`, `flif-v1-qa29-decision.json:51–72`이다.

### P2-2. C1의 세 가지 동시 변경과 C2의 네 가지 비분리 효과를 실제 문장에 넣는다

초안의 C1 허용 문장은 등록 표와 맞지만, contribution 설명까지 고려하면 다음 단서가 필요하다.

- C1에서는 readout 값, `q_linear` 유무, `q_lif` 유무가 동시에 변한다. Qs의 parameter도 147,456개 더 많다.
- C2에서는 ① K에 Neocortex 기억을 넣는 효과와 Hippocampus 내용을 제거하는 효과, ② K 입력의 step별 spike와 동일 spike의 T_h-step 반복 차이, ③ `k_bn` 입력 분포, ④ Neocortex로 돌아가는 gradient 경로가 분리되지 않는다.
- C3에서는 위 변경들이 함께 일어나며, 각 seed에서 C1 + C2가 정확히 C3이다.

Q-only의 진입점 하나는 **F와 Qs가 공유하는 구조적 특징**이다. F에만 있는 장점처럼 쓰면 안 된다. 분석 용이성은 구조에 따른 설계 근거로 설명할 수 있지만, 이번 실험에서 정량적으로 측정한 효과는 아니다.

실제 구현에서도 QKs는 기존 `k_linear`의 입력을 교체하고 V는 Hippocampus에 유지한다.

근거는 `prereg_entry_qa29.md:33–40,52–56,285–290`, `code/model.py:400–413,1117–1123,1387–1393`, `code/layers.py:244–283`이다.

### P2-3. 5 seed의 독립성과 test set 한계를 명시한다

“5 seed로 다시 확인했다”는 표현은 가능하다. 다음 사항을 함께 기록해야 한다.

- F는 두 과거 학습 commit의 저장 행을 사용했다. 재현 gate는 seed 42 한 개다.
- Qs는 5개 모두 새로 학습했지만 기존 3개 seed 결과가 Qs*와 완전히 일치한다. 따라서 N10과 독립적인 5개 seed의 추가 증거로 세면 안 된다. C1에서 새로 추가된 seed는 123과 1024다.
- 동일한 고정 test set 32,833개 표본에서 학습 seed에 따른 변동을 관측했다. patient-independent split이 아니다.
- `VAL=0`이고 최종 epoch를 사용했다. 매 epoch 동일 test set을 평가하며 기존 실험에서도 반복 사용했다.

등록 tag의 `classification/train.py:231–241,274–317`을 확인했다. cosine schedule에서 test 성능으로 epoch를 선택하는 경로는 없다.

근거는 `prereg_entry_qa29.md:25–26,78–84,291–295`, `flif-v1-qa29-summary.md:27,35–39`이다.

### P2-4. Energy를 paper에서 더 엄밀하게 한정한다

초안의 0.891×와 0.885×는 맞다. 다음 단서를 붙여야 한다.

- `syn_energy_uJ`의 5-seed 산술평균끼리 나눈 비율이다.
- `syops` 기반의 연산 에너지 추정치이며, 두 attention matmul \(QK^\top\), \(AV\)를 제외한다.
- 실제 hardware energy, power, latency 또는 end-to-end efficiency로 일반화할 수 없다.
- 별도로 계산한 neuron-intrinsic energy를 합산한 `total_fft_uJ` 또는 `total_direct_uJ`의 비율과 구별한다.
- `rho_neo`는 Neocortex 경로 전체의 neuron-step 가중 평균이다. 마지막 soma spike rate가 아니다. `q_lif`가 있는 경우와 `k_lif`는 `rho_hippo`에 집계된다.

**추가로 발견한 단서가 있다.** 등록 code의 `test.py:212–219`는 `LIF_syops_counter_hook`을 등록한다. 현재 `snn_recall` 환경의 `syops/ops.py:72–79`에서는 LIF 입력 원소 수를 AC 항에 더한다. 따라서 “Linear와 BN만 세고 neuron 관련 연산은 전혀 세지 않는다”는 설명은 피해야 한다. 별도의 전체 neuron dynamics 비용이 포함되지 않았다는 표현이 정확하다. 실행 당시 외부 package 자체의 hash까지는 고정 여부를 확인하지 못했다.

근거는 `prereg_entry_qa29.md:104–115`, 등록 tag의 `classification/test.py:210–241,265–272`, `utils.py:398–412`, `energy.py:37,87–94,147–158`, `code/layers.py:291,328–332`이다.

### P2-5. 02:54 공개의 절 번호와 시각을 정정한다

`disclosures.md:1`에는 등록 예상이 **§7**이라고 되어 있다. 정확한 절은 **§6**이다.

또한 Git에서 확인한 등록 시각은 다음과 같다.

| 사건 | KST |
|---|---|
| 사전 등록 log 항목 표기 | 02:13 |
| `f3b081f37` 실제 commit 시각 | 02:14:38 |
| driver 첫 기록 | 02:15:19 |
| stage 2 시작 | 02:26:22 |
| 열람한 여섯 번째 RESULT의 DONE | 02:54:03 |
| 마지막 stage 2 job DONE | 03:20:45 |
| ALL DONE | 03:20:47 |

사전 등록이 실행보다 앞선 사실은 유지된다.

권장 공개 문구는 다음과 같다.

> 2026-12-23 02:54 KST에 coordinator가 진행 확인용 grep에 RESULT를 포함하여, 최종 판정기 실행 전에 Qs와 QKs의 seed 2026, 42, 7에 해당하는 6개 RESULT 행의 전체 field를 열람했다. 예측과 판정 규칙은 02:13 등록 항목에 작성되어 02:14:38 commit f3b081f37에 고정되었다. 열람 뒤 등록 규칙, 예측, seed, 실행 조건 및 결과 포함 기준을 변경하지 않았으며 예정된 10개 stage 2 run을 모두 포함했다. 등록 전에도 저장 F와 N10 결과를 알고 있었으므로 예측은 non-blind였다.

근거는 `disclosures.md:1`, `prereg_entry_qa29.md:26,213–230`, `driver.out:1–4,16,37–72,117`이다.

## P3 — 정확성 및 재현성 개선 사항

### P3-1. `DONE(rc=0)`과 실제 job 성공을 구분한다

사용자가 지적한 Bash 동작을 직접 재현했다. 등록 tag의 `NSMT/scripts/gpu_pool2.sh:33–35`와 같은 방식에서는 실패한 명령도 `DONE(rc=0)`으로 출력될 수 있다. 마지막 `wait`의 결과 역시 뒤의 `echo`로 가려진다(`:43–45`).

다행히 이번 driver에는 별도 검사가 있다.

- runner가 학습 직후 `RC=$?`를 보존하고, 실패·CSV 누락·파싱 실패 시 SKIP을 기록한다. `code/run_mitbih4.sh:296–318,334`
- driver는 등록 job별 START 및 DONE 횟수, 전체 DONE 수, raw의 RESULT 수와 SKIP 수를 검사한다. `code/qa29_driver.sh:66,95–104,109–127`
- 이번 로그는 stage 1에서 1/1, stage 2에서 10/10이며 SKIP은 모두 0이다. 등록 명령과 실제 START/DONE 명령의 집합도 정확히 일치한다. `driver.out:14–16,72`

따라서 “모든 job의 실제 exit code가 pool에서 검증됐다”는 문장은 피하고, **등록된 완료 조건과 판정기 검사를 모두 통과했다**고 기록하면 된다.

### P3-2. Fail-closed 검사의 범위를 과장하지 않는다

등록 §5의 핵심 검사항목은 구현되어 있다. 다만 다음 경계가 있다.

- `csv_rows()`가 `dict(zip(...))`을 사용하므로 header보다 긴 행의 마지막 초과 열은 무시된다. 메모리에서 만든 합성 CSV로 이 동작을 확인했다. `code/summarize_qa29.py:419–454`
- `best_log_0.csv`의 마지막 행은 RESULT와 공유하는 네 지표를 비교한다. `final+result.csv`는 RESULT에 대응하는 metric·energy·capacity 등을 비교한다. 모든 CSV 열의 정합성을 검사하지는 않는다.
- weight는 existence, non-empty, symlink 여부와 SHA256을 확인한다. 실제 30-epoch weight를 reload하여 예측을 재현하는 검사는 없다. `code/summarize_qa29.py:459–483`
- `code_same()`은 지정된 두 code 경로를 대상으로 하며 `/results/`, `/qa_2026` 경로를 제외한다. 전체 repository의 모든 변경을 금지하는 검사는 아니다. `code/summarize_qa29.py:486–515`

이번 결과에 이러한 결함이 발생했다는 증거는 없다. 앞으로 검사기를 보강할 때 반영할 사항이다.

### P3-3. coordinator 재계산 script의 검증 범위를 정확히 적는다

`recompute_qa29.py`를 사본 경로에 맞춰 메모리에서 실행했고 `recompute_qa29.out`과 byte 단위로 일치했다.

다만 `recompute_qa29.py:117–119`는 decision JSON의 key만 출력한다. JSON 수치의 자동 일치 검사, label 생성, cells 전체 계산은 수행하지 않는다. 따라서 “재계산 script가 판정기 출력 전체를 자동 검증했다”는 표현은 피해야 한다. 이번 감사에서는 그 부분까지 별도로 대조했다.

### P3-4. N50의 비교 방향과 energy 반올림을 구별한다

- 이번 F − B는 **+0.0839 %p**, energy 1.0103×다. N50 원문은 반대 방향인 **B − F −0.08 %p**, 0.990×다. 같은 비교를 역방향으로 표시했다고 적으면 정확하다. 등록 tag의 `flif-v1-qa13-summary.md:23–29`, `PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md:740`.
- F / QKs의 정확한 비율은 0.88480613이다. 세 자리로 0.885×, 두 자리로 직접 반올림하면 0.88×다. F / Qs의 0.89×와 구별하기 위해 두 값 모두 세 자리로 적는 것을 권한다.
- C2 label의 0.993×와 표의 0.9935×도 정확한 값 0.99346258에서 각각 반올림한 결과다. 불일치가 아니다.

---

# A–G 감사 요약

## A. 독립 재계산

`Fraction`으로 raw의 소수 문자열을 직접 계산했다. seed 순서는 42 / 7 / 2026 / 123 / 1024이고 보고 비교는 앞의 세 seed다.

| 비교 | seed별 d (%p) | 평균 d (%p) | 양/음 | E (A/B) | bar A/B | reading |
|---|---|---:|---:|---:|---|---|
| C1 F − Qs | +0.4734 / +0.7405 / −0.2297 / +0.6194 / −0.3436 | +0.25200 | 3/2 | 0.8906 | pass / below | bar only |
| C2 Qs − QKs | −0.1012 / −0.5763 / +0.1590 / −0.4299 / −0.5232 | −0.29432 | 1/4 | 0.9935 | below / pass | reverse bar only |
| C3 F − QKs | +0.3722 / +0.1642 / −0.0707 / +0.1895 / −0.8668 | −0.04232 | 3/2 | 0.8848 | below / below | not shown |
| F − B | +0.4414 / −0.2167 / +0.0269 | +0.08387 | 2/1 | 1.0103 | below / below | not shown |
| B − Qs | +0.0320 / +0.9572 / −0.2566 | +0.24420 | 2/1 | 0.8788 | pass / below | bar only |
| F − Qs (3) | +0.4734 / +0.7405 / −0.2297 | +0.32807 | 2/1 | 0.8878 | pass / below | bar only |

**6개 모두 verdict는 no clear difference이다.** 아래 세 비교는 report only다.

| 모델 | 평균 macro-F1 (%) | Energy (µJ) | rho_neo | rho_hippo | Params |
|---|---:|---:|---:|---:|---:|
| F | 91.59204 | 7.850 | 0.0852 | 0.1039 | 1,083,264 |
| Qs | 91.34004 | 8.814 | 0.0752 | 0.1257 | 1,230,720 |
| QKs | 91.63436 | 8.872 | 0.0892 | 0.1287 | 1,230,720 |
| B (3) | 91.62943 | 7.780 | 0.0940 | 0.1002 | 1,083,264 |
| Qs* (3) | 91.38523 | 8.853 | 0.0785 | 0.1271 | 1,230,720 |

원자료 위치는 다음과 같다.

- F — `stored/flif-v1-mitbih-rd/raw.txt:15,33,51`, `stored/flif-v1-mitbih-qa15t/raw.txt:6,11`
- Qs — `results/flif-v1-mitbih-qa29t/raw.txt:3,5,2,7,10`
- QKs — 같은 파일 `:4,6,1,8,9`
- B — `stored/flif-v1-mitbih-rdo/raw.txt:2,4,6`
- Qs* — `stored/flif-v1-mitbih-r1/raw.txt:4,6,9`

### Rounding

등록문과 code가 일치한다.

\[
d'_s=d_s\pm0.0001\ \%p,\qquad
E'=\frac{\bar E_A\pm0.005}{\bar E_B\mp0.005}
\]

두 부호 선택을 독립적으로 조합한 네 모서리를 평가한다. 모든 seed의 d를 같은 방향으로 이동시킨다.

`code/summarize_qa29.py:585–636`의 구현은 정확하며, 독립 계산 결과 **withheld 0/6**이다. 별도로 verdict 및 양방향 bar 경계의 합성 사례 6개에서도 모두 withheld 처리를 확인했다.

### Gate와 Qs repro

| 검사 | field 집합 | 결과 |
|---|---|---|
| F seed 42 gate | 전체 42개에서 `time_s`, `sha`, `dir` 제외 | 39/39 일치 |
| Qs repro | 위 세 개와 `cond` 추가 제외 | 38/38 × 3 seed 일치 |

제외한 field만 실제로 달랐다. Qs repro는 등록문 `:207`과 정확히 일치한다. Gate는 등록문 `:219`에 39개라는 수가 명시되어 있고, 구체적인 제외 집합은 등록 tag의 판정기 `:525–552`에 고정되어 있다.

## B. 등록 및 실행 규칙 준수

| 검사항목 | 감사 결과 | 근거 |
|---|---|---|
| 등록 commit | 일치 | `f3b081f37e3fe8cc8b1f16fc45b6673f41c0ec39` |
| 통합 변경 | 일치 | `OTHER_NONTRAIN` 19개 전부 A, qa29 비학습 8개 A, 학습 5개 M |
| TRAIN_BLOBS | 5/5 일치 | `summarize_qa29.py:69–96` |
| Manifest | base 150, delta 2, runspec 5 일치 | `qa29_config_manifest.json:2–169` |
| 저장 행 hash | 4/4 일치 | `summarize_qa29.py:249–289` |
| MIT-BIH CSV hash | train/test 모두 직접 확인 | `qa29_driver.sh:59–65` |
| raw fail-closed | 핵심 검사 구현 확인 | `summarize_qa29.py:143–212,265–332` |
| run folder | 검사 경로 및 11개 hash 기록 확인 | `summarize_qa29.py:385–483,709–725` |
| driver 완료 조건 | 통과 | `driver.out:14–16,72,117` |

추가로 메모리에서 28개 잘못된 입력 사례를 구성했고 모두 STOP을 확인했다. seed, 조건, SHA, params, 자릿수, NaN, 고정값, 저장 행 변조, gate 불일치 등이 포함된다.

등록 이후 별도 개발 계열에 `ed2189d07`(qa27, 03:20:35) 학습 code 변경이 존재한다. 그러나 qa29의 등록 tag, 제공 사본, RESULT SHA, detached worktree의 Git 등록 정보는 모두 `f3b081f37`이다. qa29에 해당 변경이 유입됐다는 증거는 없다.

실행 worktree 자체는 현재 접근할 수 없으므로 실행 당시 tracked 변경 0이라는 사실은 driver의 검사 경로와 로그에 의존한다.

## C. 읽기와 예측 채점

**초안의 채점 전부 맞음.**

| 항목 | 채점 | 독립 확인 |
|---|---:|---|
| Gate | 1/1 | PASS |
| Qs repro | 1/1 | 3/3 seed |
| Verdict | 3/3 | 전부 no clear difference |
| Reading | 1/3 | C1만 bar only |
| 평균 범위 | 2/3 | C1, C2 적중 |
| Seed 방향 | 1/2 | C1만 적중 |
| Energy | 2/2 | 1.122803, 1.006580 |
| Label | 1/3 | readout만 적중 |

세 가지 해석상 주의점이 있다.

- **C2 방향**은 비교식 Qs − QKs가 양수인 seed 수로 해석하는 것이 자연스럽다. 실제 1/5이다. 반대 방향으로 해석해도 4/5이므로 어느 쪽이든 등록 범위 2–3/5에 들지 않는다.
- **C3 seed 방향**은 등록 예측이 없으므로 채점 분모에서 제외한다. shown 확률 약 1/3 역시 별도 확률 채점 규칙이 없다.
- **Label**은 등록문의 생략 부호가 있는 예측 문구에 따라 verdict와 adoption-bar 방향을 포함한 의미적 일치로 채점한다. C2는 bar B, C3는 bar 문구가 없어 각각 오답이다. verdict만 비교하여 3/3으로 세면 중복 채점이다.

C2의 평균 점예측 +0.15는 방향이 틀렸지만 범위 예측은 맞았다. 실제 −0.29432는 하한 −0.3보다 0.00568 %p 높다.

근거는 `prereg_entry_qa29.md:217–230`, `flif-v1-qa29-summary.md:21–25`이다.

## D. 02:54 공개

**판정 유효성과 사전 예측 채점은 유지한다.**

등록문에는 판정기 실행 전 RESULT 열람 자체를 무효화 조건으로 둔 규칙이 없다. 열람 이전에 예측과 판정 규칙이 commit되었으며, 이후 예정된 모든 결과가 포함됐다.

다만 결과를 끝까지 가린 상태에서 수행한 실험으로 표현해서는 안 된다. P2-5의 공개 문구를 남기고, 결과 열람 후 설명이나 해석은 사후 해석으로 구분하면 된다.

`disclosures.md:2`의 qa30 공개는 qa29 판정과 별개의 사항이다.

## E. Energy 문장

다음 표현을 권한다.

> 동일한 MIT-BIH 설정에서 F의 5-seed 평균 syops-based estimated energy는 Qs의 0.891×, QKs의 0.885×였다. 이 추정치는 attention의 두 matrix multiplication과 별도로 모델링한 neuron-intrinsic energy를 포함하지 않으며, 실제 장치 전력이나 실행시간을 측정한 값이 아니다.

Parameter 차이는 \(384\times384=147{,}456\)개이며, bias 없는 `q_linear` 차이와 일치한다. `rho_neo`와 `rho_hippo`를 함께 보고하는 표에는 P2-4의 집계 정의를 각주로 붙인다.

## F. Paper 문장과 contribution 등급

### 사용 가능

**한국어**

> MIT-BIH 11-token, relative position bias off 설정에서 graded direct pre-reset membrane query는 spike-projected query 및 SpikeWeave-inspired spike Q/K routing과의 5-seed 비교에서 등록 기준상 test macro-F1의 분명한 차이를 보이지 않았으며, 두 모델보다 parameter 수와 attention matmul을 제외한 syops 기반 추정 에너지가 작았다.

**English**

> On MIT-BIH with 11 tokens and relative position bias disabled, the graded direct pre-reset membrane query showed no clear difference in test macro-F1 under the preregistered five-seed criterion against either the spike-projected query or the SpikeWeave-inspired spike Q/K routing, with fewer parameters and lower syops-based estimated energy excluding attention matrix multiplications.

핵심 비교 C2에는 별도 문장과 네 가지 비분리 효과를 붙인다.

> With spike-projected queries and Hippocampus values, replacing Hippocampus keys with keys derived from Neocortex spikes yielded no clear difference in test macro-F1 under the preregistered criterion.

### 사용 금지

- “The graded membrane query matches spike-based routing in accuracy.”
- “Neocortex-derived keys improve classification accuracy.”
- “Q-only routing is superior to SpikeWeave.”
- “The graded membrane is necessary for effective memory.”
- “Our model reduces hardware energy by 11% without sacrificing accuracy.”

각각 equivalence, 정확도 우위, 외부 모델 우열, 필요성, 실측 및 무손실 주장을 포함한다.

### 등급

**paper의 C1과 C5 모두 현 등급 유지가 타당하다.**

| Claim register | 현재 등급 | 권고 |
|---|---|---|
| C1 — Time-as-token spiking memory | B (담음·씀) / C (정확도 이득) | 유지 |
| C5 — Pre-reset membrane query | C, partial | 유지 |

E30의 비교 ID C1과 paper의 claim ID C1을 구별해야 한다. 이번 실험은 C5의 readout 설계 근거에 더 직접적으로 연결된다. memoryless 대조가 없어 paper C1의 history utility를 새로 확립하지 않는다.

또한 grade B는 최종 설정에서 사전 등록한 판정 하나의 통과를 요구한다. MIT-BIH 분류 최종 설정을 확정하는 E4가 아직 준비 중이므로 E30의 bar only만으로 C5를 B로 올릴 근거는 부족하다.

근거는 등록 tag의 `NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md:44–51,404,408,544–553,656,681`이다.

## G. 기록 전 최종 권고

1. §6 예측 채점은 초안 그대로 유지한다.
2. C2는 관측 방향과 no clear difference를 함께 적고, 네 가지 비분리 효과를 명시한다.
3. N10의 확장이라는 점과 N50의 역방향 표기를 기록한다.
4. Energy의 범위와 `rho` 집계 정의를 보충한다.
5. 02:54 공개의 절 번호와 commit 시각을 정정한다.
6. Paper의 수치 등록부에 E30 근거를 추가하고 C1/C5 등급은 유지한다. 기존 문서 규칙에 따라 본문에는 수치 등록부 ID를 참조한다.

**최종 결론은 수정 후 사용이다.** 결과 자체의 수치 정정, 등록 판정 변경, 예측 재채점 또는 학습 재실행은 필요하지 않다.