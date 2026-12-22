# 판정 — 수정 후 사용

**qa28의 등록 성공 판정은 유효하다.** 독립 재계산에서 학습 15행과 analytic 5개의 signed, abs, v1, v2 label이 전부 일치했다. learned와 `judge.json`의 17개 항목도 모두 재현했다.

수정이 필요한 핵심은 **§7 예상 채점 한 곳, head별 해석, R2의 해석, fail-closed 검사의 실제 범위**다. 등록 판정을 뒤집거나 재학습할 이유는 발견하지 못했다.

## P1 — 판정 무효 또는 결과 사용을 막는 결함

**없음.**

- F learned 5/5, learned ∧ detected 5/5, learned ∧ detected_abs 5/5.
- M과 L 각각 `no change` 5/5.
- analytic 5개 모두 기대 판정, `protocol_valid=True`.
- 등록 tag의 commit은 `0545eeaa8523d5535cca671e6c025d961f7c03b0`이다. 제공된 code 10개가 해당 Git blob과 byte 단위로 일치한다. 등록문도 해당 commit의 `docs/MODI_PROJECT_LOG.md:30300–30646`과 일치한다.

근거는 `results/judge.json:34–94`, `results/analytic.json:9–1069`, `driver.out:1–99` 및 독립 재계산이다.

## P2 — 결과 기록 전에 반드시 수정할 사항

### P2-1. L의 pair acc 예상 충족은 4/5가 아니라 3/5다

| Seed | L pair acc | ≥ 0.90 |
|---|---:|:---:|
| 42 | 0.892236 | 실패 |
| 7 | 0.898929 | 실패 |
| 2026 | 0.904953 | 통과 |
| 123 | 0.942436 | 통과 |
| 1024 | 0.963186 | 통과 |

seed 7도 문턱 미만이다. L learned 5/5와 `no change` 5/5 예상은 맞았다. learned의 등록 문턱은 pair acc 0.50이다.

근거는 `prereg_entry_qa28.md:222,255`, `results/judge.json:58–72`, `results/rows/row7.json:48`이다.

### P2-2. “일부 head는 반대쪽으로 움직임”을 수정해야 한다

`fG_head < 0.5`는 해당 head에서 **G가 양수인 사건이 절반 미만**이라는 뜻이다. 나머지에는 음수와 정확한 0이 모두 포함된다. 현재 저장된 head별 배열에는 양자를 분리할 zero count가 없다.

| F seed | head별 fG 최소–최대 | fG < 0.5인 head |
|---|---:|---:|
| 42 | 0.442–0.992 | 2/8 |
| 7 | 0.227–0.929 | 3/8 |
| 2026 | 0.387–0.959 | 1/8 |
| 123 | 0.536–0.873 | 0/8 |
| 1024 | 0.412–0.944 | 1/8 |

총 40개 seed–head 조합 중 7개다.

권장 문장은 다음과 같다.

> head별 fG에는 이질성이 있었으며, 5개 seed 중 4개에서 G > 0인 사건의 비율이 0.5 미만인 head가 있었다. 등록 판정은 head와 step을 합산한 score에 적용했다.

head 대부분의 음의 이동, 반대 방향 검색, 억제 역할까지 추론할 수 없다.

근거는 `code/xplus_eval.py:186–194`, `results/rows/row3.json:78–100`, `prereg_entry_qa28.md:171,189,315`이다.

### P2-3. R2가 구성상 거의 자동이라는 설명을 결과에서 명시적으로 정정해야 한다

seed 123은 이 정정의 가장 좋은 사례다.

| 지표 | F seed 123 |
|---|---:|
| 원래 pair acc | 1493/1494 |
| raw conv | 1.000000 |
| nc conv | 1967/2986 = 0.658741 |
| rand conv | 0.246930 |
| nc − rand | +0.411811 |
| nc conv_both | 674/1493 = 0.451440 |
| nc fG | 0.992432 |
| nc joint_conv | 0.654052 |

전환 집합 1,493쌍 중 양방향 모두 전환된 쌍은 674개, 한 방향만 전환된 쌍은 619개, 어느 방향도 전환되지 않은 쌍은 200개다.

원래 두 member를 맞혔다는 조건은 **짝의 원래 query를 그대로 넣었을 때**의 전환을 보장한다. nc는 각 head의 norm을 원래 member의 norm으로 바꾼다. 짝의 query와 다른 벡터이며 head 사이 상대 크기도 달라질 수 있다. 학습 F에는 이후 `attn_lif`와 projection 등 비선형 연산도 있다.

따라서 높은 pair acc와 낮은 nc conv는 양립한다. 어느 연산이 전환 실패를 얼마나 설명하는지는 이번 자료로 분해할 수 없다.

등록 R2는 여전히 충분한 차이로 통과한다. 다만 §7의 예상과 §10의 “구성상 1에 가깝다”는 설명은 학습 F에서 성립하지 않았다.

근거는 `results/rows/row11.json:53–79,125–127,141–154,366–367`, `code/xplus_eval.py:95–99,439–445,469–480`, `code/layers.py:320,349–361`이다.

### P2-4. 판정기를 완전한 fail-closed 검증으로 기술하면 과하다

등록된 핵심 검사 대부분은 구현되어 있다. 다만 저장 지표 사이의 산술적 일관성과 일부 필수 보고값에 대한 검사가 부족하다.

사본을 메모리에서만 변형해 판정기에 넣었다. 원본 파일 검증을 제외한 `judge()`에서 다음 경우가 실제로 통과했다.

| 입력 변형 | 결과 |
|---|---|
| F42의 `n_conv_pairs`를 1494에서 747로 변경하고 pair acc 1.0 유지 | 통과 |
| M42의 `nG_zero=4096`을 유지하고 `fG=0.5` 입력 | 통과 |
| F42의 `f_new_up` 삭제 또는 1.1 입력 | 통과 |
| F42의 `boot`를 `None`으로 변경 | 통과 |
| F42의 `proto.H`와 head 배열을 함께 7개로 변경하고 row heads 8 유지 | 통과 |
| L42의 `l_late_path_changes` 삭제 | 통과, 보고 결과 변경 |
| 정상 RESULT 줄에 해석되지 않는 문자열 추가 | 통과 |

특히 `pair_acc = n_conv_pairs / (n_diff / 2)`를 검사하지 않는 점과 zero count에 모순되는 fraction을 허용하는 점이 중요하다. 원본 checkpoint와 config의 hash 검사만으로 이 모순이 해소되지는 않는다.

**실제 등록 결과에는 위 불일치가 없었다.** 독립 검사에서 20개 대상의 분모, 정수 사건 수 복원, fraction과 zero count의 양립성, head 수, pooled rand 등을 확인했다. 이번 결과의 사용을 막는 결함은 아니다.

근거는 `code/xplus_eval.py:80–81,552–581,602–622,634–664,689–716`이다.

### P2-5. §0 변경의 영향을 구분해서 기록해야 한다

초안 2의 50쌍 → 0.50 변경에 관한 결론은 맞다. 그러나 지표 설계 변경 전체를 두고 판정에 영향이 없었다고 쓰면 틀린다.

| 비교 | 실제 결과 |
|---|---|
| 전환 쌍 ≥ 50 대 ≥ 747 | 모든 signed·abs label 동일 |
| v1 → v2 | F 5/5 `not detected` → 5/5 `detected` |
| v2 → v3 | F 5/5 `detected` 유지 |
| analytic POS의 v1 → v2 | `not detected` → `detected` |

F에서 v1의 `fS_nc − fS_rand`는 0.0051–0.0672로 전부 0.20 미만이다. G를 도입한 변경은 실질적으로 판정을 바꿨다.

또한 NEG_ROT와 NEG_ROTP는 R2 coverage뿐 아니라 signed R1에서도 실패한다. 이번 data에서 두 음성 대조의 전체 label은 coverage를 완전히 제거해도 그대로다.

pilot 관찰 뒤 이루어진 설계 변경이라는 공개를 유지해야 한다. 등록 실행 결과를 본 뒤 규칙을 바꾼 증거는 발견하지 못했다.

근거는 `prereg_entry_qa28.md:7–23,55–69,322–324`, `code/xplus_eval.py:233–275`, `results/analytic.json:523–577,772–826,1021–1079`이다.

## P3 — 보고 정확도와 재현성 보완

### P3-1. `f_new_up` 상한의 반올림 오류

실제 범위는 0.88720703125–0.990478515625이다. 소수 셋째 자리로 직접 반올림하면 **0.887–0.990**이다. 초안의 0.991은 이중 반올림으로 보인다.

`joint3`, 평균 Δs_new, Δs_old, Δmean_other 범위는 제시한 정밀도에서 맞는다.

근거는 `results/rows/row3.json:125–132`, `results/rows/row11.json:125–132`이다.

### P3-2. coordinator 재계산이 검증한 범위를 정확히 밝혀야 한다

`recompute_qa28.py`를 다시 실행한 stdout이 제공된 `.out`과 byte 단위로 일치했다. 두 분모 정정도 정당하다.

다만 이 script는 다음 항목을 자체적으로 완전히 재계산하지 않는다.

- v1·v2는 저장 label을 읽는다.
- analytic `protocol_valid`는 저장값을 출력하고 기대 label을 비교한다. POS acc·pair acc gate를 포함한 전체 판정을 별도로 재구성하지 않는다.
- raw 대조는 acc·pair acc 중심이다.
- §7 예상의 충족 seed 수를 자동으로 채점하지 않는다.

이번 감사에서 이 항목들을 추가로 검증했다.

근거는 `recompute_qa28.py:51–79,133–149`이다.

### P3-3. 등록 commit의 시험 결과는 53/55로 구분해 기록

`test_xplus_judge.py:257–271`의 두 시험은 등록 commit 밖에서 실행한다는 전제를 명시한다. 등록 commit에서 `--require_registered`가 성공하는 것은 올바른 동작이다. `--summarize` 시험도 STOP의 구체적인 이유가 달라진다.

등록 전 55/55와 등록 tag에서의 53/55를 구분해 기록하면 된다. driver는 이 시험을 호출하지 않는다. 향후 시험에서 등록 여부에 따라 기대 결과를 분기하는 것이 적절하다.

근거는 `code/xplus_eval.py:738–743,757–770`, `code/qa28_xplus_driver.sh:20–25,49–51`이다.

### P3-4. 보고 항목과 불확실성의 범위를 보완

§5의 보고 목록에 따라 `conv_both`, `joint_conv`, `agreement`, `fM`, tolerance fraction, r, raw, 개별 rand draw와 head 배열도 결과 자료에 유지하는 것이 좋다. 현재 JSON에는 들어 있다.

bootstrap은 2,000회 pair resampling이다. `dfG`는 전체 2,048쌍, `dconv`는 각 seed의 전환 집합에서 재표집한다. 같은 test data와 고정된 3개 rotation draw에 조건부인 구간이다. training seed, data seed, 새로운 rotation draw에 걸친 불확실성을 나타내지 않는다.

근거는 `prereg_entry_qa28.md:184–192`, `code/xplus_eval.py:211–229`이다.

---

# A–G 요약

## A. 숫자와 판정기 검증

### A-1. 독립 재계산 결과

저장된 pooled rand를 그대로 판정에 쓰지 않고 개별 draw 3개에서 다시 계산했다. fraction은 가능한 경우 정수 사건 수로 복원한 뒤 분수 연산으로 문턱을 비교했다.

| F seed | fG_nc | fG_rand | fS_nc | conv_nc | conv_rand | conv_both | signed / abs |
|---|---:|---:|---:|---:|---:|---:|---|
| 42 | .9910 | .3034 | 1.0000 | .9434 | .2730 | .8949 | 통과 / 통과 |
| 7 | .9126 | .4218 | .9990 | .7851 | .2502 | .6506 | 통과 / 통과 |
| 2026 | .9829 | .4089 | 1.0000 | .9039 | .2652 | .8233 | 통과 / 통과 |
| 123 | .9924 | .3875 | 1.0000 | .6587 | .2469 | .4514 | 통과 / 통과 |
| 1024 | .9270 | .3444 | 1.0000 | .8192 | .2543 | .7040 | 통과 / 통과 |

| Analytic | acc | pair acc | 전환 쌍 | signed | abs |
|---|---:|---:|---:|---|---|
| POS | .993896 | .990629 | 1480 | detected | detected |
| NEG_ROT | .247559 | .029451 | 44 | not detected | not detected |
| NEG_ROTP | .173340 | .030120 | 45 | not detected | not detected |
| NEG_ANTI | 0 | 0 | 0 | directed away | not detected |
| NEG_BLIND | .546387 | 0 | 0 | no change | no change |

등록 generator와 analytic procedure를 메모리에서 재실행해 `analytic.json` 전체를 정확히 재현했다. 별도 산술 구현으로도 analytic score·prediction 관련 325개 비교가 일치했다.

### A-2. 분모와 zero count

| 대상 | 올바른 정의 |
|---|---|
| E | 4096 사건 |
| `n_diff` | 2988 이질 사건 |
| 이질 쌍 | 1494쌍 |
| R2 coverage 문턱 | 747쌍 |
| fG, fS | 전체 4096 사건 |
| conv | 전환 쌍 수 × 2 사건 |
| conv_both | 전환 쌍 수 |
| agreement, fM, dm_zero | 이질 사건 2988개 |
| pooled rand | 동일한 사건 집합에 대한 3개 draw fraction의 산술평균 |

M·L 10행 모두 nc의 `n_zero`, `nG_zero`, `n_zero_abs`, `nG_zero_abs`가 각각 4096이고 `dm_zero`는 2988이다. M은 전환 집합이 비어 conv가 `None`, L은 전환 집합이 존재하며 conv가 0이다.

abs판은 각 score에 절댓값을 적용한 후 변화량을 계산하고 별도 zero count를 사용한다. R2는 signed와 공유한다.

근거는 `code/xplus_eval.py:163–179,186–213,233–256`이다.

### A-3. raw와 provenance

- `raw.txt` 15줄과 15행의 조건, seed, folder, acc, pair acc, data seed·sha, 폭, epoch, commit, dirty가 전부 일치했다.
- 모든 training·evaluation commit은 `0545eeaa8`, dirty는 False다.
- 모든 필수 gate가 True이며 replay 값도 일치했다.
- run folder, model hash, config hash가 각각 15개로 서로 다르다.
- 전체 split의 x·y로 다시 만든 `data_sha`는 `54379cc00f2b9844`다. analytic test x만의 `data_x_sha`는 `886a9a42e2dbc0d7`이다. 두 값 모두 재현했고 hash 대상의 차이도 확인했다.
- 별도 보관된 `20261222T171024Z-cd46b7d1` snapshot의 raw, dirs, judge, 15개 row도 사본과 byte 단위로 일치했다.

원본 `/dev/shm` worktree는 기본 sandbox에서 보이지 않았다. 원본 checkpoint·config hash와 CSV를 직접 읽으려는 추가 접근은 자동 승인 검토에서 `approval request failed`로 거절됐으며 구체적인 사유는 반환되지 않았다. 따라서 **원본 checkpoint의 독립 재해싱과 학습 model forward 재실행은 이번 감사 범위에서 미확인**이다.

등록 판정기 자체는 `verify_files=True`로 두 파일의 hash와 config를 검사하도록 구현되어 있다.

### A-4. §6 fail-closed 구현 대조

| 검사 | 확인 결과 | `code/xplus_eval.py` |
|---|---|---|
| analytic 집합·규격·label·protocol_valid | 구현 | 584–599, 691–693 |
| 정확한 15개 조건·seed | 구현 | 694–701 |
| JSON 중복 key·비유한값 | 구현 | 522–549 |
| pooled rand 재계산 | 구현 | 575–579 |
| 설정·mask·commit·dirty·필수 gate | 구현 | 625–654 |
| 저장 label·learned 재계산 | 구현 | 655–664 |
| raw 필드 대조 | 구현, 문법 검사는 부분적 | 602–622, 665–677 |
| checkpoint·config hash와 설정 | 구현 | 678–686 |
| data·folder·checkpoint 중복 | 구현 | 702–705 |
| 필수 지표·범위·내부 산술 일관성 | 부분 구현 | 552–581 |

driver의 lock, 등록 확인, 기존 결과 folder 거절, analytic 선행 검사, PID별 종료 상태, 평가 실패, `pipefail`을 통한 판정 실패 전파도 확인했다(`code/qa28_xplus_driver.sh:10–50`).

## B. 등록 규칙 준수

**문턱과 분모는 등록 §6과 일치한다.** coordinator의 두 정정은 등록 규칙의 올바른 해석이다.

특히 같은 value 쌍에서는 정의상 margin 차이가 항상 0이다. 이 사건을 제외하고 `dm_zero`를 이질 사건 수와 비교하는 것은 모든 dm이 0이라는 조건과 논리적으로 양립한다.

등록 tag와 제공 사본 사이의 변경은 발견되지 않았다. 지표 사후 정정의 영향은 P2-5에 적은 대로 구분해야 한다. 학습 지표의 최초 열람 시점은 파일만으로 독립 입증할 수 없으므로 coordinator의 실행 기록에 근거한 공개로 남기는 것이 정확하다.

## C. 초안 1–7의 판정

| 초안 | 감사 판단 |
|---|---|
| 1 | 그대로 사용 |
| 2 | 그대로 사용. v1 POS도 실패했다는 점 추가 권장 |
| 3 | L pair acc 예상 충족을 3/5로 정정 |
| 4 | 사용 가능. eval mode에서 L의 cue가 query 경로 밖을 거친다는 범위로 한정 |
| 5 | 참고 통계로 사용 가능. paper의 우열 주장에는 사용 금지 |
| 6 | 기술통계로 사용 가능. head 해석과 `f_new_up` 상한 수정 |
| 7 | 방향 적절. F의 eval mode, 단일 data seed, X+ v3의 범위를 명시 |

§7 예상의 최종 채점은 다음과 같다.

| 예상 | 실제 충족 |
|---|---:|
| analytic label와 수치 예상 | 전부 충족 |
| F learned 및 pair acc ≥ .95 | 5/5 |
| F detected, abs detected | 각각 5/5 |
| F fG_nc ≥ .95 | 3/5 |
| F conv_nc ≥ .95 | 0/5 |
| F fG_rand .45–.70 | 0/5 |
| F conv_rand .25–.60 | 4/5 |
| M 표본 상한 ± .01, pair acc 0, no change | 5/5 |
| L learned, no change | 각각 5/5 |
| L pair acc ≥ .90 | **3/5** |
| \|F − L pair acc\| ≤ .05 | 1/5 |
| v1 not detected ≥ 3/5 | 5/5 |

F − L acc는 정확히 **+3.095703125 %p**, 5/5 양수다. §6이 명시적으로 요구하는 참고 통계이므로 `reference_5seed_rule = better`를 결과표에 기록해도 §1 위반이 아니다. 본문의 결합 방식 우열이나 효용 결론으로 사용하면 위반이다.

마찬가지로 joint3와 Δs_new 등의 수치를 기술통계로 공개하는 것은 허용된다. 이를 근거로 금지된 score 상승 결론을 다시 도출해서는 안 된다.

## D. conv_nc가 낮은 의미

**등록 판정의 신뢰도를 훼손하는 불일치는 없다.** R2가 학습 F에서 실질적인 조건부 조작 점검이었음을 보여준다.

- 가장 낮은 conv_nc는 0.658741로 문턱보다 0.158741 높다.
- 가장 낮은 nc − rand 차이도 0.411811로 문턱보다 0.211811 높다.
- seed 123의 해당 차이에 대한 저장된 pair bootstrap 구간은 [0.3938, 0.4296]이다.
- F 전부에서 raw conv는 1이다.

따라서 norm 통제 뒤에도 상당한 전환이 유지되지만, 짝의 예측이 항상 재현되지는 않는다. 높은 상대 score 방향성과 실제 전환율을 별도로 보고해야 한다. seed 123에서 fG가 가장 높은데 conv는 가장 낮다는 사실도 중요하다.

## E. head별 이질성

등록된 sum 지표의 판정은 유지한다. 사건별로 score 변화를 합산한 뒤 부호를 세는 연산은 head별 양수 비율을 평균하는 연산과 다르다.

반드시 남길 사항은 다음 세 가지다.

1. 판정 단위는 head·step 합산 score다.
2. head별 fG 범위와 0.5 미만인 head 수를 공개한다.
3. 모든 head가 같은 방향으로 검색한다거나 특정 head가 예측 전환을 매개한다는 주장을 유보한다.

참고로 F의 `fG_tol`과 `fS_tol`은 각각 원래 fG·fS와 5개 seed 모두 정확히 같았다. 극소 양수 사건을 세어서 signed 판정이 만들어졌다는 우려는 이번 자료에서 지지되지 않는다.

## F. Paper 문장과 evidence 등급

### 사용 가능

**한국어**

> 정답 주소를 아는 합성 검색 과제에서 등록한 F 5개 seed 모두의 norm-controlled cue-swap query가 비후보 대비 새 정답 후보의 상대 attention-score 이득과, 원래 두 member를 모두 맞힌 이질 value 쌍에서의 v_old → v_new 예측 전환에 대한 사전 기준을 충족했으며, analytic 양성·음성 대조도 예상 판정을 충족했다.

**English**

> On a synthetic retrieval task with known target addresses, the norm-controlled cue-swap query met the preregistered criteria in all five registered F seeds for relative attention-score gain of the newly correct candidate over non-candidate keys and for v_old → v_new prediction conversion on hetero-value pairs originally answered correctly in both directions. The analytic positive and negative controls behaved as expected.

### 사용 금지

- “The newly correct candidate’s attention score increased.”
- “Reweighting the correct candidate caused the prediction change.”
- “Direct membrane queries outperform late fusion.”
- “Direct queries are necessary for retrieval on this task.”
- “The intervention establishes task-relevant retrieval on MIT-BIH.”
- “All heads consistently retrieve the correct candidate.”

### Evidence 등급

**C1과 C5 모두 유지한다.**

| Claim | 등록 시 등급 | 권고 |
|---|---|---|
| C1 | partial, B(담음·씀) / C(이득) | 유지 |
| C5 | partial, C | 유지 |
| C7 | partial, B | 진단 검증의 보조 근거 추가, 등급 유지 |

등록 commit의 `NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md:404,408,410,568–575,678`에서도 E29는 C7의 진단 검증과 C1·C5의 보조 근거로 배치되어 있다.

이번 결과는 C5의 membrane readout과 spike readout 사이의 효과나 energy 비교를 새로 검증하지 않았다. C1의 실제 과제 정확도 이득도 확립하지 않았다.

## G. 결과 기록 전 최종 권고

1. L의 예상 채점과 `f_new_up` 반올림을 수정한다.
2. head별 해석을 양수 사건 비율로 한정한다.
3. raw conv 1.0과 nc conv 0.659–0.943을 함께 기록하고, R2 자동 통과 예상을 명시적으로 철회한다.
4. v1 실패, v2·v3 성공, coverage 문턱 변경의 무영향을 각각 기록한다.
5. 등록 tag의 시험 53/55와 판정기의 부분적인 검증 공백을 공개한다.
6. pilot 이후 설계 변경, 동일 test 쌍, 작은 고정 어휘, rotation draw 3개, eval mode의 경로 제한을 유지한다.
7. N64의 기존 MIT-BIH 결론과 evidence 등급을 유지한다.

**초안 7의 최종 권장 문구**

> X+는 정답 주소가 알려져 있고 평가 시 F의 cue 경로를 query로 제한한 합성 검색 과제에서, N64식 개입에 적용한 v3 진단이 등록된 학습 F 5개 모두에서 상대 score 방향성과 조건부 예측 전환의 사전 기준을 충족했음을 보였다. analytic 대조 5개와 M·L의 구조적 영 변화도 예상과 일치했다. 이 결과는 해당 과제에서 진단의 제한된 방향 민감도를 지지한다. MIT-BIH의 task-relevant retrieval, 정확도 이득, 과거 내용에 특이적인 이득은 여전히 미확립이다.

모든 작업은 읽기 전용으로 수행했다. `NSMT/docs/ASSESMENT.md`를 포함해 어떤 파일도 수정하지 않았다.