수정 후 승인

실험 방향과 주 비교는 타당하다. 등록 조건에서 K_m·K_ms의 forward 구현도 맞다. 다만 **K_ms의 시간축 설명, 비용 증가 원인, 등록 판독의 자격 검사**는 본실험 전에 수정해야 한다. 추가 학습 조건은 필수로 요구하지 않는다.

이하 `J`는 `code/summarize_qa32_shd.py`, `T`는 `code/test_summarize_qa32_shd.py`, `D`는 `code/scripts/qa32_driver.sh`다.

## P1 — 본실험 전 필수 수정

### P1-1. K_ms의 key가 네 step에서 같다는 설명이 틀렸다

- **근거** `prereg_draft.md:55–59`, `code/layers.py:263–274`, `checks/check_qa32_build.out:20–24`, `J:565–570,970–973,1003–1008`.
- **실패 시나리오** K_ms는 같은 전류를 네 번 받는다. LIF가 적분하고 reset하므로 출력 spike는 달라진다. 실제 점검의 step별 발화율도 3.16 / 8.42 / 10.09 / 9.39%다. 그런데 judge는 K_ms에도 `once per token pair` 비용을 표시한다.
- **수정안** K_m만 Q와 K가 모두 시간축에서 동일하다고 적는다. K_ms는 입력 전류만 동일하다고 고친다. K_ms의 `once` 비용은 삭제하거나 해당 없음으로 표시한다. A·v는 두 조건 모두 네 step을 센다.

### P1-2. MAC 증가분의 설명을 수정하고 비용 결과의 구조적 성격을 공개해야 한다

- **근거** `prereg_draft.md:62–64`, `checks/smoke/Km/model+info+per+layer.txt:23–31`, `checks/smoke/raw.txt:1–2`, `docs/stored/qa30_decision.json:416–435`.
- **실패 시나리오** 초안은 MAC 증가분이 예상보다 작은 원인을 membrane의 0 성분으로 추정한다. 실제 수치는 BN 계산량 차이로 정확히 설명된다.

| 항목 | MAC 변화 |
|---|---:|
| k_linear를 membrane에 한 번 적용 | +1,638,400 |
| k_bn을 네 copy에서 한 copy로 축소 | −76,800 |
| 합계 | **+1,561,600** |

K_m의 k_lif는 모듈과 buffer가 남지만 연산은 0이다. K_ms에서는 다시 실행된다.

더 중요한 점도 있다. smoke의 MAC 분류가 본실험에서도 유지된다면 K_m은 **MAC만으로 216.60756 µJ**다. 저장 F의 평균 synaptic energy는 216.2535862 µJ다. AC를 더하기 전부터 F가 싸다.

- **수정안** 0 성분 추정을 삭제한다. 이 조건부 비용 하한을 등록문에 공개한다. 본실험에서 seed별 MAC 분류와 layer별 계산량을 확인한다. 비용 판정식은 유지한다. 비용 우위가 상당 부분 구조적으로 정해져 있다는 점을 결과 해석에 반영한다.

### P1-3. 미등록 판독에서도 contribution label이 생성된다

- **근거** `J:203–220,937–948,976–986,1035–1043`, `T:319–341,523–525`, `D:87–112,161–170`.
- **실패 시나리오** `--rows-only`와 `--no-code-check`는 `registered_reading=false`를 기록하지만 `supported`와 `registered labels`도 출력한다. 기존 결과 폴더에 시험 판독을 덮어쓸 수도 있다. judge 단독 실행은 `--sha`와 등록 tag의 일치를 확인하지 않는다. 학습 blob이 같은 후속 commit도 코드 검사를 통과할 수 있다.
- **수정안** 등록 자격을 먼저 결정한다. 미등록 판독에서는 공식 label을 생성하지 않는다. 시험 출력 경로를 분리한다. 정식 judge는 지정 SHA, 등록 tag, 실제 실행 코드의 일치를 확인한다. driver의 최종 hash 검사와 종료 상태까지 성공한 출력만 공식 판독으로 인정한다.

정식 driver의 HEAD 검사와 clean 검사는 이 위험을 상당 부분 줄인다. judge 자체에는 여전히 빈틈이 있다.

### P1-4. Gate와 weight 목록이 실제 평가 가중치의 출처를 충분히 보증하지 않는다

- **근거** `J:151–155,372–403,445–457,679–728,926–930`, `T:247–251,319–324,495–496`, `D:150–158`.
- **실패 시나리오** gate의 35필드 비교는 정확하다. 그러나 gate 폴더의 모델 파일은 최종 목록에서 위치와 개수만 확인한다. 시험 코드의 `gparent/gbase`와 임의 tensor 세 파일도 이 검사를 통과한다. 본실험에서는 F·Km·Kms의 state signature가 같다. 목록 작성 전에 다른 seed의 checkpoint나 마지막 epoch 파일로 교체하면 현재 검사가 놓칠 수 있다.
- **수정안** stage 2 전에 gate의 F 전용 경로, config, 결과, 필수 파일과 state를 확인한다. 각 job의 평가 시점에 선택 checkpoint hash를 기록한다. 종료 직후 config·weight·예측·diag·attention·neuron 결과의 hash를 함께 남긴다. 최종 목록과 대조한다. K-LIF의 고정 τ와 b 값도 검사한다.

현재 33파일 검사는 **목록 작성 이후의 변경**을 찾는 데는 적절하다.

## P2 — 설계·판독·검증 보강

### P2-1. H2와 H3의 인과 해석을 좁혀야 한다

- **근거** `prereg_draft.md:54–59`, `code/layers.py:257–278,300–316`, `docs/log_20261224_0348_qa31_results.md:126,138`.
- **실패 시나리오** H2를 순수 양자화 효과로 해석하거나 H3를 순수 출처 효과로 해석할 수 있다. H2에는 적분·threshold·reset·surrogate gradient가 들어간다. H3에는 시간별 입력 변화와 BN 통계 차이도 들어간다.
- **수정안** 다음처럼 등록한다.

| 비교 | 허용할 해석 |
|---|---|
| H1 | 두 key 설계 전체의 정확도와 비용 비교 |
| H2 | 같은 membrane 전류에 key LIF를 추가한 효과 |
| H3 | spike key를 유지하면서 입력 경로를 바꾼 효과 |

학습 중 k_bn은 F에서 채널당 12,800개, Km·Kms에서 3,200개 값을 사용한다. B=32 기준이다. 네 copy를 독립 표본으로 보지 않는다. H3의 seed별 정확도 차이는 H1+H2이므로 독립된 세 증거로 세지 않는다.

hippocampus graded key를 추가하면 2×2 설계가 완성된다. 현재 사용자 질문에는 필수가 아니다. V 유지와 F의 scale·HP 고정도 타당하다. 다만 softmax가 없어 score 크기 변화와 후단 LIF 발화 변화가 직접 영향을 준다.

### P2-2. `supported`가 상당한 평균 정확도 손해와 양립한다

- **근거** `prereg_draft.md:20–22,67–70,87`, `J:810–837`, `docs/log_20261224_0348_qa31_results.md:66–71`.
- **실패 시나리오** F가 평균 −1.926%p이고 2승 3패여도 `worse`가 아니다. 비용 조건을 통과하면 `supported`다. 실제 qa31 G4를 반대 방향으로 읽으면 이와 같은 사례가 된다.
- **수정안** 사용자와 합의한 규칙은 유지한다. 허용 문장에 평균 차이, 승패, reverse bar 여부를 함께 표시한다. 특히 reverse bar가 통과했다면 생략하지 않는다. 동등성·비열등성·통계적 유의성 주장을 금지한다.

### P2-3. Attention 비용의 의미와 검증 범위를 명확히 해야 한다

- **근거** `code/layers.py:316,353–367`, `code/train_shd_qa30.py:287–315`, `J:551–570,639–646`, `T:555–558`.
- **실패 시나리오** 실제 연산은 dense `@`다. counter는 두 피연산자가 모두 0이 아닌 곱을 센다. 따라서 `as run`을 GPU의 실제 MAC 수로 읽으면 틀린다. 또 시험에는 K_ms 발화 0, QK 0, AV 200,000이라는 불가능한 조합이 통과한다.
- **수정안** 네 step을 반영한 비영 연산 추정치라고 정의한다. PE가 꺼진 등록 조건에서 QK가 0이면 AV도 0이어야 한다. AV 상한과 K·V 발화율에 따른 상한도 확인한다. 실제 무발화 시험은 QK와 AV를 모두 0으로 둔다.

smoke의 K_m 수치 5.12M / 1.28M MAC과 23.764739 / 6.100739 µJ는 맞다. syops만 판정에 쓰는 것도 기존 비교의 일관성 측면에서 타당하다. 다만 `보수적`이라는 표현은 관측된 attention 포함 비용비도 확인한 뒤 사용한다. 총에너지·실행시간·하드웨어 효율 주장으로 확대하지 않는다.

### P2-4. syops 산식 일치만으로 측정 경로의 동일성을 보증할 수 없다

- **근거** `J:278–289`, `T:533–540`, `D:124`, `prereg_draft.md:82–83`.
- **실패 시나리오** AC·MAC과 에너지 숫자를 함께 바꾸면 산식 검사는 통과한다. 시험 코드도 Km에 F의 비용을 그대로 넣거나 MAC을 20M으로 지정할 수 있다. 한 epoch F gate는 새 membrane 경로의 연산 분류를 검증하지 않는다.
- **수정안** syops 구현 버전과 관련 소스 hash를 기록한다. Km·Kms의 layer별 연산과 총연산량을 대조한다. smoke 기준 총연산량은 각각 76.8870M, 76.9382M이다. 차이가 나면 원인을 확인한 뒤 비용 판독을 확정한다.

### P2-5. 모델 허용 조건이 등록문보다 넓다

- **근거** `code/model.py:622–641,1457–1459,1490–1512`, `code/train_shd_qa30.py:97–168`, `prereg_draft.md:47`.
- **실패 시나리오** `neo_key_mem` 생성자에는 qa31의 마지막 population soma 실체 검사가 없다. `time_layers=0`이면 마지막 soma를 읽는 경로가 성립하지 않는다. 빈 data block도 반복 검사를 빠져나간다. PE와 일부 초기값은 인수와의 일치만 확인한다.
- **수정안** 마지막 population neuron, subtractive soma, 비어 있지 않은 block, 실제 key 모듈과 BN을 검사한다. 등록용 `check_model`에서는 PE=0, 초기 mixing=0.5 등 고정값을 직접 확인한다. 범용 생성자의 허용 범위와 등록 조건을 구별한다.

정식 명령의 현재 값에서는 이 문제가 발현된 증거가 없다.

### P2-6. Manifest와 명령 checker에 누락 검사가 필요하다

- **근거** `J:488–506,509–524,1021–1031`, `code/make_qa32_manifest.py:21,38–60`, `base/qa31_config_manifest.json:20–21,165`, `code/scripts/check_qa32_cmd.sh:24,45–49,250–252,302–305`.
- **실패 시나리오** precheck는 manifest의 구조를 검사하지만 155개 값 전체를 독립적으로 고정하지 않는다. manifest와 config가 함께 달라지면 일부 항목이 통과할 수 있다. 제공된 qa31 manifest는 MIT-BIH용이다. 명령 checker는 일부 필드 누락과 `git ls-files` 실패를 놓칠 수 있다. 거절 시험도 종료 코드를 확인하지 않는다.
- **수정안** 검토한 qa32 manifest의 digest를 고정한다. qa31 SHD manifest도 감사 자료에 포함한다. 명령 checker는 기대 key 전체의 존재, Git 명령 성공, 거절 시 비정상 종료와 예상 오류를 확인한다.

### P2-7. Driver의 자원 규칙과 저장 경로 보호를 맞춰야 한다

- **근거** `prereg_draft.md:75`, `D:19–26,54–75,93–124,136–153`, `code/scripts/run_shd_qa30.sh:55–65,90`.
- **실패 시나리오** 초안은 R10만 설명한다. driver는 R8도 허용하며 R10 실패를 요구하지 않는다. 자원 검사는 gate 전 한 번이다. 단독 실행 시 보호 폴더의 `/.` 표기나 symlink, 일부 qa30 suite 이름이 문자열 검사에서 빠진다. dequeue의 `|| :`는 읽기 오류를 빈 큐로 취급할 수 있다.
- **수정안** R10 우선과 R8 전환 조건을 사전 등록한다. stage 2 직전에 자원을 재확인한다. 경로를 정규화한 뒤 보호 suite 전체를 검사한다. dequeue 오류와 정상적인 빈 큐를 구별한다. 실행 가능한 미추적 파일 검사 범위도 checker와 통일한다.

R10의 배치는 GPU당 3/3/2/2개다. smoke 최고 관측치 3,063 MiB와 slot당 4,000 MiB는 출발점으로 합리적이다. 동시 peak와 다른 작업의 자원 사용까지 보장하지는 않는다. lock 범위도 해당 worktree에 한정된다.

### P2-8. 예상 P1–P8의 채점 조건을 명문화해야 한다

- **근거** `prereg_draft.md:27–36,70–72`, `J:790–797,931–973`.
- **실패 시나리오** P1의 괄호 안 방향 예상을 채점할지, P2의 두 조건 중 하나만 맞으면 어떻게 할지, 활성 경고 때 P3·P5를 채점할지 사후 해석이 갈릴 수 있다.
- **수정안** 아래 기준을 결과 열람 전에 고정한다.

| 예상 | 권장 채점 기준 |
|---|---|
| P1 | H1 no clear difference이고 Km 평균 ≥ F |
| P2 | syops 비 1.02–1.06이며 attention 포함 as-run 비 ≥ 1.05 |
| P3·P5 | H2·H3 정확도 verdict로 채점. 활성 경고 시 label 보류와 구분 |
| P4 | 모든 seed의 test rho가 5–30% |
| P6 | Kms/F 평균 syops 비 1.02–1.06 |
| P7 | `supported`. 비용 반올림 보류는 미채점 |
| P8 | 활성 검사 pass. 실제 저활성은 오답 |

범위 양끝은 포함한다. 표시용 반올림 전 수치를 쓴다. 여덟 항목을 독립적인 예측 성공 여덟 건으로 해석하지 않는다.

### P2-9. 평가 자료의 사전 사용을 공개해야 한다

- **근거** `code/check_qa32_build.py:143–152,218–227,240–259`, `checks/check_qa32_build.out:3–12,53–56`, `checks/smoke/raw.txt:1–2`, `docs/log_20261224_0348_qa31_results.md:103`.
- **실패 시나리오** 등록문만 읽으면 빌드 점검에서 MIT-BIH test 16개와 SHD validation 16개로 CE backward·AdamW 한 step을 수행했다는 점을 알기 어렵다. smoke는 두 조건 모두 공식 test 전체를 평가했다. b10에서 다시 추론했다.
- **수정안** 점검용 weight의 처리와 정식 학습 미사용을 명시한다. smoke의 전체 test 결과 열람, 재추론, 본실험의 성능·syops·attention 측정 순회를 공개한다. §0 작성 시각과 smoke 이후 보충 내용을 구분한다. smoke 행의 SHA `34da309de`는 변경된 코드 전체를 고정하는 식별자가 아님을 밝힌다.

## P3 — 정밀도와 시험 개선

1. **반올림 경계** — `J:91,242–246,739–760`. 반 자리 폭에 `1+10⁻⁶`을 곱한다. 정확히 1 또는 1.5에 닿는 경계에서 불필요한 보류가 생길 수 있다. 여섯 자리 energy를 고정하고 `Fraction` 또는 `Decimal`로 비교한다.

2. **보고 전용 12행** — `J:739–744,771–774,935`. 최종 행에서는 verdict와 bar를 제거한다. 다만 내부 `cmp_acc`가 전역 `FLAGS`에 bar 경고를 추가할 수 있다. 보고 전용 계산을 분리한다.

3. **시험의 seed 대응** — `T:30–36,51,346–347`, `docs/stored/qa31_shd_raw.txt:3–5,7,15`. Q1 정답 수 배열은 선언된 seed 순서와 다르다. 합계 시험은 이 오류를 잡지 못한다. 등록 순서의 정답 수는 `1872, 1876, 1897, 1851, 1864`다. seed별 차이와 부호도 시험한다.

4. **저활성 표현과 부수 열 검사** — `J:601–646,840–846`. 일부 부수 CSV 열의 NaN은 검사하지 않는다. 발화율의 소수 둘째 자리 표시는 0.001 부근의 차이를 숨길 수 있다. 필수 수치 열에 유한성 검사를 확대한다. H2의 `same parameters`는 동일 parameter 수와 동일 초기화, 별도 학습이라고 명시한다.

## 확인 결과와 요청 해석

- **사용자 요청** — `docs/log_20261224_0443_discussion.md:69–72,121`에 따라 비용 중심 label로 옮긴 것은 맞다. K_m은 Q와 K가 같은 기억 표현에서 나온다는 착안에 부합한다. SpikeWeave의 ternary Q/K, 별도 projection, 입력 event V, chunk causal attention과는 차이가 있다. 재현이나 우열 비교로 쓰면 안 된다.
- **Contribution ①** — 모든 조건에서 직접 graded query가 유지된다. 따라서 이번 결과는 그 query를 사용하는 **F의 key 배치 선택에 관한 비용 근거**다. 직접 graded query 자체의 정확도 이득을 분리해 입증하지 않는다.
- **Forward** — `code/model.py:627–634,1817–1821`, `code/neurons.py:465–468`, `code/layers.py:263–278,300–309`를 대조했다. 등록 조건에서 `kv[0]`는 query와 같은 reset 전 soma membrane이다. BN 축, expand, contiguous, V 경로와 네 step 처리가 맞다.
- **초기값과 기본 경로** — `checks/check_qa32_build.out:3–28`의 기존 출력은 84개 tensor, parameter group, RNG, F 기본 경로, gradient와 수동 attention 재계산의 일치를 뒷받침한다.
- **판정** — `J:732–837`의 정답 수 기반 규칙, 4/5 부호, bar A/B, 판독 순서, 비용비와 양 corner의 엄격한 `<1` 검사는 초안과 일치한다. 정확도 기준은 다섯 seed의 정답 수 차이 합계로 각각 57개, 12개부터 충족한다.
- **활성 검사** — `J:125–130,647–678,790–797`의 열 이름과 선택 epoch가 맞다. validation 첫 256개에서 모든 seed가 `≥0.001`이어야 한다. 미달 시 H2·H3 label만 보류하고 H1을 유지하는 설계도 맞다.
- **저장·재적재** — `code/train_shd_qa30.py:318–336,387–406`에서 최초 validation 최고 epoch를 선택한다. 공식 평가 파일은 `checkpoint.pth`다. `best+model.pt`는 마지막 epoch다. 재평가는 `load_selected`와 `eval()`, testing mode를 사용해야 한다.
- **입력 무결성** — 학습 파일 6개의 Git blob과 저장 자료 4개의 SHA-256을 직접 대조했다. 모두 일치했다. 저장 45행의 조건·seed 조합, 정답 수 분해, 에너지 산식도 독립적으로 확인했다. 저장 F 평균은 정확도 80.759717%, synaptic energy 216.2535862 µJ다. 필수 RESULT 필드의 누락·중복·NaN·잘못된 seed·혼합 SHA 검사는 적절하다.

## 실행이 필요해 확인하지 못한 것

- 실제 등록 commit과 tag, `f8baf6425`의 전체 Git 이력 및 등록 worktree 상태.
- 원본 SHD NPZ, dataset symlink 대상, syops와 `rhythm_eval` 구현 및 실행 환경의 동일성.
- qa31 SHD manifest 원본과 저장 F `config.pt`의 직접 대조.
- 제공된 955개 명령 검사, 145개 judge 시험, 56개 빌드 검사의 재실행.
- 실제 gate 통과, 10개 job 동시 실행의 자원 안정성, 50 epoch 결과와 선택 checkpoint 재추론.
- 본실험의 비용 label, K_ms 활성, P1–P8 적중 여부.
- §0 원문의 smoke 전 작성 시각과 SpikeWeave 원문 자체의 독립 검증. 제공된 기록을 근거로 판단했다.

파일 생성·수정, GPU 사용, 학습, checkpoint 실행은 하지 않았다. 다른 thread와 lock file도 건드리지 않았다.

**최종 권고는 P1 네 항목을 수정하고 P2의 판독·공개 규칙을 확정한 뒤 등록하는 것이다.** H1–H3 구성, 5-seed 규칙, 기존 F 저장 행 사용과 syops 중심 비용 판정은 유지해도 된다.