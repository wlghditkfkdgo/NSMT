수정 후 승인

**74 run의 구성과 학습 코드의 핵심 변경은 타당하다. 다만 현재 상태로는 사전 등록 tag를 확정하고 본실험을 시작해서는 안 된다.** MIT-BIH 판정 자료의 무결성, DATA 고정, 일부 label의 구현과 등록 정의 사이에 판정을 바꿀 수 있는 문제가 있다. 실험 조건이나 run 수를 늘리지 않고 수정할 수 있다.

모든 근거 경로는 `in/` 기준이다. 파일은 읽기만 했으며 생성·수정·append하지 않았다. 제공된 코드와 출력, 메모리 내 판정 함수 검사를 감사했다. 실제 등록 tag, 저장 checkpoint 원본, GPU 재실행 결과는 **미확인**이다.

## Q1. 학습 코드

### 1. Causal mask — 적합

- `_band(-1)`에서 `d[i,j] = i-j`이고 허용 조건은 `0 ≤ d < N`이다. 따라서 정확히 **대각을 포함한 `j ≤ i`**다.
- 계산 순서는 다음과 같다.

\[
Y=\left[\left((QK^\top)s+B\right)\odot\operatorname{tril}(\mathbf1)\right]V
\]

  bias를 더한 뒤 mask를 곱한다. `mask * -inf`를 사용하는 별도 인자와 혼동하지 않았다. Fc·Dc에서는 bias 자체가 꺼져 있다.  
  근거 `layers.py:230-236,315-331,353`

- 모델 생성 시 모든 해당 block에 `attn_window=-1`을 설정한다. block 부재, 기존 band, `kv_cat`, 비표준 score를 거절한다. forward의 band 적용에는 training/eval 분기가 없다. 학습과 평가에 같은 모델을 사용하고 checkpoint는 기존 모델에 다시 읽으므로 설정이 유지된다.  
  근거 `model_py_lines1440-1560.txt:87-103`, `train_shd_qa30.py:101-115,209-215,426-439,453-459`

- b3에서 F·D·Fc·Dc의 attention 출력과 수기 계산 오차가 모두 0이다. D의 순열 차이 0, Dc의 차이 `2.85e-3`도 방향과 맞는다. 다만 이 순열 검사는 **check step 후 training-mode BN**에서 수행했다. frozen-BN eval 및 checkpoint 재적재 후의 독립적인 수치 검증은 **미확인**이다.  
  근거 `check_qa33_build.py:161-176,209-219,383-393`, `check_qa33_build_output.txt:27-33`

### 2. T_h 1 / 2 — 현재 등록 명령에서는 적합

| 항목 | 감사 결과 |
|---|---|
| SHD runner | F·D의 현재 문자열에 `--hippo_T 4`가 한 번씩 있으므로 치환 결과가 맞다. 존재 검사와 오른쪽 토큰 경계 검사는 없다. |
| MIT-BIH runner | `--hippo_T 4 ` 존재를 확인하고 치환하므로 SHD보다 안전하다. 두 runner 모두 중복 옵션이 생겼을 때의 방어는 부족하다. |
| 초기 상태 | 8개 단축 조건에서 T_h 길이의 상수 `.neuron.b`를 제외한 초기 tensor, parameter 수, optimizer group, RNG 일치가 보고됐다. |
| 실제 반복 | value spike의 첫 차원이 각각 1·2로 바뀐다. Neocortex의 token 길이 buffer는 그대로 비교한다. |

근거 `run_shd_qa30.sh:35-42,53-58`, `run_mitbih4.sh:213,260-269`, `check_qa33_build.py:357-376`, `check_qa33_build_output.txt:11-26`

Hippocampus의 LIF 생성과 Q/K/V 연산에서 T_h가 반영된다. F의 direct query는 한 번 계산해 복제하며 D의 query는 step별 LIF를 거친다. 전체 모델의 마지막 step 집계 방식과 neuron 내부 구현 전체는 제공 범위에서 **미확인**이다.  
근거 `layers.py:242-248,272-278,300-309,714-721,891-910`

### 3. `_nkm` / `_nkms` — 적합

- `_nkm`은 `neo_key_mem=graded`, `_nkms`는 `lif`다. 두 suffix는 서로 잘못 매칭되지 않는다.
- 등록된 `rd_pop_lif_memd` 조합만 허용한다. `_acc`가 섞이면 거절한다.
- 두 조건 모두 direct query가 읽는 `kv[0]`에 별도의 `k_linear`, `k_bn`을 한 번 적용한다. Q와 K의 BN은 별개다.
- Km은 graded key를 네 번 복제하며 `k_lif`를 실행하지 않는다. Kms는 복제한 전류에 `k_lif`를 실행한다. V의 입력 경로는 유지된다.

실제 build 출력도 `[16,11,384]` 한 번, Kms 이진 spike와 발화율 0.0459, 기본 F는 `[64,11,384]`라는 설명과 일치한다.  
근거 `run_mitbih4.sh:235-245,257,260`, `model_py_lines1440-1560.txt:45-84`, `layers.py:253-278,300-302`, `check_qa33_build_output.txt:34-42`

### 4. `check_model`·tag — 등록 범위에서 적합

SHD는 T_h 허용 집합, causal의 F·D 한정 및 PE=0·T_h=4, 모든 block의 band, 모델 차원, query/key 설정을 확인한다. `<cond>_pe<p>[_ht<T>][_cz]` 생성과 첫 tag 검증도 일치한다. 잘못된 조합 다섯 건의 거절 결과가 있다.

다만 학습 코드 자체는 첫 tag만 검사한다. `seed` tag까지의 정확한 검사는 명령 점검과 사후 폴더 검사에 의존한다. HT와 PE=1을 함께 쓰는 비등록 조합도 runner 자체에서 모두 금지하는 구조는 아니다. 현재 등록 queue에는 없다.  
근거 `train_shd_qa30.py:94-146,401-408`, `run_shd_qa30.sh:50-71,88-100`, `check_qa33_build_output.txt:75-79`, `qa33_reg.py:35-41`

### 5. 기본 경로 불변성 — 제한된 회귀검사로는 충분

b1의 네 기본 조건, k0b의 기존 436개 명령, k0c의 parser 비교는 이번 변경의 회귀 위험을 상당히 줄인다. 제공된 두 runner와 SHD trainer의 Git blob도 등록 상수와 일치했다.

다만 b1은 seed 42의 소규모 입력과 일반 cross-entropy 한 step이다. 실제 MIT-BIH D의 auxiliary loss를 포함한 전체 학습, scheduler 전 과정, 전체 seed의 불변성까지 입증하지 않는다. k0b는 가짜 Python의 `$*` 출력에 의존하므로 argv 경계까지 완전하게 비교하지 못한다.

**“검사한 기본 경로에서 동일”로 한정하는 것이 적절하다.**

근거 `check_qa33_build.py:126-141,198-207,350-356`, `check_qa33_build_output.txt:3-10`, `check_qa33_cmd.sh:44,181-198,251-259`, `check_qa33_cmd_output.txt:1-4`, `qa33_reg.py:73-82`

## Q2. 점검과 fail-open

### 정상적으로 막는 부분

| 점검 | 확인 결과 |
|---|---|
| 등록 run 구성 | gate 4, SHD 본 40, MIT-BIH 본 30. A 40 + B 10 + C 10 + K 10. 다섯 seed 일치. `qa33_driver.sh:46-58`, `qa33_reg.py:17,35-46` |
| SHD 행·저장 행 | 필드 순서, 고정값, seed, 정답 수, energy 산술, 저장 raw 전체 SHA를 확인한다. `summarize_qa33_shd.py:319-379,393-433` |
| MIT-BIH 저장 행 | 네 저장 부분의 해당 조건·seed·필드 내용 hash를 확인한다. 전체 raw 파일 hash와는 범위가 다르다. `summarize_qa33_mitbih.py:302-345` |
| Manifest | 두 manifest의 SHA가 등록값과 일치했다. 18개 조건·gate 설정의 수기 지정 부분도 일치했다. 실제 run에서는 config 전체와 별도 수기 부분을 비교한다. `qa33_reg.py:85-87`, `summarize_qa33_shd.py:591-659`, `summarize_qa33_mitbih.py:400-463` |
| SHD artifact | 최초 validation 최고 epoch, test 확률·정답·화자별 수·macro-F1, run별 hash를 대조한다. `summarize_qa33_shd.py:682-698,751-790` |
| Weight 목록 | 232개라는 개수 외에 디스크의 대상 집합·SHA·각 judge가 읽은 파일 집합을 비교한다. SHD 168개, MIT-BIH 64개다. `summarize_qa33_shd.py:862-897`, `summarize_qa33_mitbih.py:654-695` |
| 등록 판독 | tag commit·HEAD·지정 SHA, 등록 학습 blob, 추적 코드 상태, gate와 artifact 검사를 요구한다. 검사 생략 모드에는 등록 label이 없다. `summarize_qa33_shd.py:223-258,1101-1137`, `summarize_qa33_mitbih.py:587-621,927-960` |
| Joint | 두 judge를 다시 실행하고 저장된 decision 전체를 대조한다. `summarize_qa33.py:66-109,155-162` |

제공된 smoke 18행은 1-epoch 조건으로 행 검사에 통과했다. judge 테스트의 기록도 SHD 187, MIT-BIH 236, joint 53개 통과다. 다만 등록 성공 경로 일부는 stub을 써서 검사하므로 실제 74-run 통합 검증은 **미확인**이다.  
근거 `smoke_shd_raw.txt:1-10`, `smoke_mitbih_raw.txt:1-8`, `out_test_summarize_qa33_shd.py.txt:1`, `out_test_summarize_qa33_mitbih.py.txt:1`, `out_test_summarize_qa33.py.txt:1`, `test_summarize_qa33_shd.py:251-275`, `test_summarize_qa33_mitbih.py:353-377`, `test_summarize_qa33.py:168-178`

### P1-1. MIT-BIH에서 평가한 weight와 판정 자료의 연결이 없다

가장 중요한 문제다.

F4·Km·Kms의 KEYSIG가 동일하다. KEYSIG는 tensor 이름·모양·dtype과 일부 고정 buffer를 검사한다. 어떤 학습으로 얻은 weight인지 증명하지 않는다.

MIT-BIH의 232개 목록 기여분은 run마다 `config.pt`, `best+model.pt` 두 개다. H2/H3 label을 결정하는 `neuron_energy.csv`와 MAC을 결정하는 `final+result.csv`는 목록에 없다.

**실패 시나리오**

1. Km과 Kms의 정상 weight를 stage 2 목록 작성 전에 뒤바꾼다. KEYSIG와 유한성 검사를 통과할 수 있다.
2. Kms 한 seed의 key `rho`가 `0.0005`에서 `0.005`로 잘못 복사된다. module 순서와 범위가 정상이므로 활동 경고가 사라지고 H2/H3 label이 달라질 수 있다.
3. joint도 같은 CSV를 다시 읽으므로 이 오류를 독립적으로 검출하지 못한다.

실제로 테스트는 낮은 `rho`로 바꾼 CSV가 artifact 검사를 통과하도록 작성돼 있다.

**수정** — SHD처럼 실제 test에 사용한 checkpoint bytes의 SHA를 평가 시점에 기록한다. config, 평가 weight, epoch log, final CSV, neuron CSV, 예측 또는 confusion matrix를 run별 hash로 묶는다. MIT-BIH 32개의 hash 기록을 기존 목록에 추가한다면 총 264개로 상수·driver·test를 함께 갱신한다. weight 교환과 CSV 변경을 거절하는 테스트도 추가한다.

근거 `summarize_qa33_mitbih.py:95-106,488-565,681-695,870-896`, `test_summarize_qa33_mitbih.py:591-603`, `qa33_driver.sh:198-201`, `train_shd_qa30.py:453-472`

### P1-2. MIT-BIH의 지표·energy 산술 검사가 부족하다

메모리에서 `smoke_mitbih_raw.txt:7`의 Km 행을 이용해 재현했다.

| 값 | 정상 행 | 변경한 값 |
|---|---:|---:|
| macro-F1 | 0.605460 | 0.990000 |
| synaptic energy | 13.60 | 1.00 |

다른 클래스별 F1과 total·neuron energy를 그대로 둬도 `check_row`가 통과한다. 원래 클래스별 F1 평균은 0.6054596이고 total에서 neuron을 빼면 13.603042 µJ다.

raw만 바꾸면 사후 CSV 비교가 막는다. 그러나 공통 산출 코드의 오류로 raw·final CSV·마지막 epoch 로그에 같은 잘못된 값이 기록되면 현재 비교로 검출하기 어렵다. 이 오류는 정확도와 비용 판정을 모두 바꾼다.

**수정** — 클래스별 F1 평균과 macro-F1의 차이, 두 total energy 산식, AC·MAC 기반 energy 산식을 표시 자릿수에 따른 반올림 허용 범위로 검증한다. 가능하면 confusion matrix에서 독립 재계산한다. epoch 로그의 수치 유한성도 확인한다.

근거 `summarize_qa33_mitbih.py:227-264,466-469,511-538`, `run_mitbih4.sh:331-344`, `smoke_mitbih_raw.txt:7`, 비교용 `summarize_qa33_shd.py:343-351,767-780`

### P1-3. DATA는 경로가 고정돼도 실행 중 내용이 바뀔 수 있다

driver 시작 시 MIT-BIH CSV 두 개의 경로와 SHA를 확인하는 것은 맞다. 하지만 main checkout의 외부 경로를 지속해서 읽으며 gate 뒤와 최종 판독에서 CSV SHA를 다시 확인하지 않는다. MIT-BIH judge의 `--data` 검사는 경로 문자열 비교다.

**실패 시나리오** — gate가 끝난 뒤 main checkout에서 CSV가 교체되면 본 30개 run이 다른 데이터로 학습된다. `root_path`와 config는 그대로 일치할 수 있다.

**수정** — 실행 기간 동안 같은 내용의 읽기 전용 데이터 snapshot을 사용한다. 각 worker가 실제 읽은 입력의 SHA를 남기고 stage 경계와 공식 완료 직전에도 다시 검증한다. SHD npz에도 동일 원칙을 적용한다.

근거 `qa33_driver.sh:110-124,158-161,189-203`, `qa33_mitbih_config_manifest.json:123,281`, `summarize_qa33_mitbih.py:927-946,1041-1057`, `summarize_qa33_shd.py:571-584`

### P1-4. 명령 점검에 실제 누락 경로가 있다

- k0a는 `dataset`을 첫 목록에서 제외한 뒤 두 번째 실행 파일 검사 목록에도 포함하지 않는다. `git ls-files --exclude-standard` 때문에 ignored 파일도 빠진다. 예컨대 untracked `dataset/foo.py`가 k0a를 통과할 수 있다.
- k1은 manifest와 parser가 공유하는 key만 비교하고 100개 이상이면 통과시킨다. 공통 `SKIP_K`에 MIT-BIH에서 명시적으로 전달하는 `seq_len`, `num_channels`도 들어 있다.
- k2는 전체 queue의 조건 집합을 비교한다. stage별 정확한 membership과 MIT-BIH tag의 정확한 문자열 검사는 불충분하다.
- 가짜 Python의 `$*`와 이후 공백 분리는 인자의 경계를 잃는다.

사후 manifest와 driver가 일부 오류를 다시 막지만, 명령 점검 자체의 PASS가 주장하는 범위는 실제보다 크다.

**수정** — 과제별 parser key의 정확한 집합과 허용 제외 목록을 등록한다. stage별 기대 집합, MIT-BIH tag, 환경변수 이름을 직접 검사한다. argv는 인자 경계를 유지하는 형식으로 수집한다. `dataset`과 ignored 실행 파일 누락도 막는다.

근거 `check_qa33_cmd.sh:44,50-54,165-179,260-266,290-333,337-351`, `run_mitbih4.sh:324-328`, `qa33_mitbih_config_manifest.json:108,132`

### P1-5. 실행 환경 및 최종 무결성 확인이 완전히 닫혀 있지 않다

driver의 syops 기록은 `-I -B`로 실행하지만 실제 trainer는 일반 `$PY`로 실행한다. `PYTHONPATH`, 사용자 site, `PY` override가 남아 있다. 환경 기록 명령의 실패도 `say "$(…)"` 내부에서 가려질 수 있다.

**실패 시나리오** — 외부 경로의 다른 syops를 trainer가 불러오고 driver는 격리 환경의 syops hash를 기록한다. energy 계산 코드가 기록과 달라도 실행이 진행될 수 있다.

또한 joint 이후 마지막 `sha256sum -c`는 그 시점의 목록 내용에 의존한다. 목록 자체가 바뀌거나 일부 항목이 제거됐는지 다시 검증하지 않는다.

**수정** — interpreter와 import 환경을 고정하고 실제 worker에서 로드한 모듈 경로·내용 hash를 확인한다. 환경 확인 명령의 rc를 직접 검사한다. 목록 생성 직후 목록 자체의 SHA를 고정하고 최종 단계에서 원래 SHA, 정확한 파일 집합과 개수, 개별 SHA를 모두 다시 검사한다.

근거 `qa33_driver.sh:35-40,95-109,153-161,198-218`, `run_shd_qa30.sh:96-100`, `run_mitbih4.sh:324-328`, `check_qa33_build.py:225-228`

### Driver의 STOP·R20/R16·gate·pyc

**정상인 부분**

- lock, 기존 suite 거절, queue 중복, job별 rc, 실행 명령 집합, RESULT 개수, 기타 줄, tee 실패를 확인한다.
- 두 과제의 gate가 모두 통과해야 stage 2로 진입한다.
- R20이 첫 선택이다. R20 실패 시 자동 전환하지 않고 종료한다. R16을 별도 지정해 실행할 때 R20이 실패해야 하며 R16 자원 검사도 통과해야 한다.
- `PYTHONDONTWRITEBYTECODE=1`과 untracked `.pyc` 검사를 넣었다. qa32 첫 STOP의 직접 원인에 대한 대응은 타당하다.
- 공식 판독은 세 judge의 rc가 모두 0이고 마지막 weight 재검사가 끝난 `ALL DONE`에 한정된다.

근거 `qa33_driver.sh:62-109,125-151,162-219`, `log_qa32_results_0712.md:37-42`

**P2로 보완할 부분**

1. `nvidia-smi` 조회 실패도 R20 자원 부족과 같은 rc다. 조회 오류는 STOP으로 분리하고, 정상 측정에서 부족이 확인된 경우에만 R16을 허용한다.
2. 개별 학습 실패 뒤에도 pool은 다른 job을 계속 꺼낸다. 현재는 stage 종료 시 STOP이다. 즉시 중단을 원한다면 공유 중단 표시를 넣고, 현행 유지 시 stage 단위 STOP이라고 명시한다.
3. 기존 joint 출력 폴더는 최초 검사 목록에서 빠졌다. 74 run 뒤에 기존 `joint.json` 때문에 실패할 수 있다. pool log의 기존 내용도 구분해야 한다.
4. 단독 judge의 `registered_reading`과 공식 `ALL DONE`을 초안에서 구분한다. 단독 judge의 Git 청결 검사는 추적 파일 중심이다.

근거 `qa33_driver.sh:68-93,125-150,175-187,204-219`, `summarize_qa33.py:153-165`, `summarize_qa33_shd.py:243-258`

## Q3. 등록 비교와 label

### 비교 방향 및 비용 역할 교환

**주요 부호와 비용 규칙의 역할 교환은 맞다.**

| Label | 감사 결과 |
|---|---|
| `rep_label` | A1=F4−F1로 반복 4 대 1의 효과를 판정하고 A2·A3·A4를 병기한다. 적합. |
| `th1_cost_label`, `th2_cost_label` | 저비용 후보가 B이므로 A1/A2가 `better`가 아니어야 한다. 에너지 비도 역수로 바꿔 `E(Fshort)/E(F4)<1`을 두 corner까지 요구한다. 적합. |
| `split_label` | A7=G1−G4=A3−A1이다. BU의 \(I_{4,1}\)과 부호가 반대라는 기록이 맞다. |
| `bias_label` | B1=Fb−Db가 주 비교이고 B2=F4−Db가 별도 비교다. 질문에 맞다. |
| `causal_label` | C1=F4−Dc가 주 비교다. 양쪽 모두 mask를 적용한 비교는 C4다. 두 질문을 구분해야 한다. |
| MIT-BIH `cost_label` | H1=F4−Km에서 저비용 후보가 A이므로 `worse`가 아니어야 한다. 방향이 맞다. |
| `key_label`·`reference_label` | Kms의 다섯 seed 모두 `rho≥0.001`일 때만 H2·H3 label을 허용한다. 저활성은 H1과 수치 자체에 영향을 주지 않는다. |
| joint | 두 과제의 `supported` 개수만 센다. 새로운 통계 판정은 없다. |

근거 `qa33_reg.py:48-71`, `summarize_qa33_shd.py:992-1065`, `summarize_qa33_mitbih.py:803-919`, `summarize_qa33.py:112-140`, `out_BU_contribution.md:326-355`

다음 세 문제는 등록 전 수정해야 한다.

### P1-6. bias·causal label의 반환값이 등록 정의와 다르다

초안과 judge docstring은 B1/C1에 `shown / reversed / not shown` 세 상태를 등록했다. 구현은 `reading()` 전체를 label의 `result`로 반환한다.

메모리에서 SHD 다섯 seed 모두 Fb 1,005개 정답, Db 1,000개 정답, 같은 energy를 넣으면 평균 차이는 약 +0.221%p다. 정확도 판정은 `no clear difference`인데 `bias_label.result`는 `bar only`가 된다. joint에도 이 값이 전달된다.

**수정** — 두 label의 `result`는 세 상태로 제한하고 `reading`과 두 bar를 별도 필드로 유지한다. `bar only`, `reverse bar only`, `bar withheld` 사례를 각각 테스트한다.

근거 `log_prereg_qa33_draft.md:77-78`, `summarize_qa33_shd.py:40-41,955-967,1045-1059`, `summarize_qa33.py:130,138-139`

### P1-7. MIT-BIH 반올림 보류와 설명문의 bar가 모순된다

MIT-BIH pair의 네 corner 검사와 interaction의 두 corner 검사는 수학적으로 타당하다. 다만 출력 경로가 다르다.

다섯 seed 모두 F4=0.901000, F1=0.900000, energy=7.00/6.00을 넣어 확인했다. 평균이 정확히 +0.1%p라 반올림에 따라 bar A가 달라진다.

- 비교표는 두 bar와 판독을 `withheld`로 표시한다.
- 비용 label 설명은 `verdict withheld, reading withheld`와 함께 `bar A pass`를 표시한다.

**수정** — 명목값과 최종 유효 판정을 분리한다. 표·JSON·label 설명·예상 채점이 동일한 유효 판정 함수를 사용하게 한다. SHD는 energy 경계에서 해당 bar만 보류하고 정확도 판정은 유지한다는 차이도 초안에 명시한다.

근거 `summarize_qa33_mitbih.py:728-766,779-788,817-821,987-995`, `summarize_qa33_shd.py:909-943`, `log_prereg_qa33_draft.md:64-68`

### P1-8. 비용 MAC 조건의 적용 범위가 서로 다르다

- SHD의 단축 비용 label은 F1 또는 F2와 F4의 모든 행을 검사한다.
- MIT-BIH는 F1 또는 F2의 다섯 행만 검사한다. 저장 F4의 RESULT에는 MAC 필드가 없다.
- qa32의 비용 label은 Km·Kms 열 run 모두의 MAC을 검사했다. qa33 MIT-BIH 구현은 Km 다섯 run만 검사한다. Kms MAC이 2.53 M이어도 H1 비용 label의 MAC 조건에는 영향이 없다.

마지막 차이는 qa33 docstring에는 명시돼 있다. 따라서 구현 오류로 단정할 수는 없지만 “qa32 규칙”이라는 설명은 부정확하다.

**수정** — 권고안은 MIT-BIH에서도 저장 F4의 MAC 근거를 확보해 단축 비교의 양쪽을 확인하고, K 비용 조건도 Km·Kms 전체를 확인하는 것이다. 현행 범위를 선택한다면 “모든 행”, “qa32 규칙” 문구를 실제 검사 범위로 고치고 제외 사유를 사전 등록한다. 정확도 열세와 MAC 오류가 동시에 발생할 때의 우선순위도 명시한다.

근거 `log_qa32_prereg_0537.md:123-129`, `log_prereg_qa33_draft.md:75-80`, `summarize_qa33_shd.py:1062-1065`, `summarize_qa33_mitbih.py:29-41,157-159,811-845,911-919`, `test_summarize_qa33_mitbih.py:590-593`

### P2. BU Q4와 해석 정합성

**A. 반복**

A7의 양수는 반복을 줄였을 때 F−D의 상대적 차이가 커졌다는 뜻이다. A1이 양수이면서 D가 더 많이 하락해도 가능하다. `split_label`의 BU 경고는 잘 반영됐다. 다만 문장 끝의 `that is A1`은 A1이 반복의 필요성을 증명한다는 오해를 줄 수 있다. A1이 확인하는 범위를 이 protocol에서 F4와 F1의 성능 차이로 제한해야 한다.

BU의 T_h=2 후보 해석에 필요한 **F2−F1 직접 비교**가 빠졌다. 기존 행으로 계산 가능하다. 보조 비교로 등록하고 필요하면 D2−D1도 함께 둔다. A1·A2 판정 두 개를 비교해 F2 우위를 추론해서는 안 된다.

근거 `out_BU_contribution.md:336-354`, `summarize_qa33_shd.py:1035-1042`, `summarize_qa33_mitbih.py:859-867`

**B·C. 위치 bias와 causal**

B5와 C5가 모두 등록돼 있는 것은 좋다. 다만 실제 label 설명에 필요한 비교를 함께 보여 주는 편이 안전하다.

- B1 옆에 B2·B3·B4·B5를 모두 둔다.
- C1 옆에 C2·C3·C4·C5를 모두 둔다.
- gap 감소는 음의 interaction이 등록 기준을 통과해야 주장한다. 단순히 새 비교가 `not shown`인 것만으로는 부족하다.
- D가 개선됐는지, F가 하락했는지 구분한다.

근거 `out_BU_contribution.md:361-387,391-418`, `qa33_reg.py:51-54`, `summarize_qa33_shd.py:1045-1059`

**K·joint. 해석 제한**

H2의 `same key current`는 “같은 방식으로 생성한 key current”로 바꾼다. 별도 학습된 두 모델의 수치 전류가 동일하다는 보장은 없다. joint의 `neither`에는 보류 상태도 포함될 수 있으므로 `supported 0개`와 `withheld 개수`를 병기한다.

근거 `summarize_qa33_mitbih.py:878-900`, `summarize_qa33.py:112-126`, `out_BU_contribution.md:497-504`

**동등성 제한은 대체로 준수한다.** 다만 `supported`가 정확도 보전처럼 읽히지 않도록 관측 평균·seed 부호·반대 bar를 반드시 유지해야 한다. qa32에서 실제로 F가 평균 1.33%p 낮고 3/5 seed에서 졌어도 비용 label은 supported였다. BU 표의 `≈`가 들어간 결론은 이번 등록으로 사용할 수 없다.

근거 `log_qa32_results_0712.md:6-15`, `out_BU_contribution.md:309-320,488-495`, `log_prereg_qa33_draft.md:84,168`

## Q4. 혼입 요인과 한계

초안 §10은 주요 위험 대부분을 이미 기록했다. 다음 내용을 P2로 보완한다.

| 항목 | 추가할 한계 및 수정 |
|---|---|
| T_h | LIF의 integration·threshold·reset 기회와 역전파 경로가 함께 달라진다. 일부 BN은 T와 B를 합친 입력을 받는다. F의 direct Q는 공유되지만 D의 Q는 step별 spike다. 같은 parameter 수와 초기값만으로 학습 동역학을 통제했다고 할 수 없다. `layers.py:242-248,263-278,300-309`, `out_BU_contribution.md:349-355` |
| F·D 비교 | 두 모델의 parameter 수와 표현 경로가 다르다. MIT-BIH에서는 추가로 F의 aux=0, D의 aux=0.1이다. 실제 loss 내부 적용은 `train.py`가 없어 **미확인**이다. `qa33_reg.py:63-67`, `qa33_mitbih_config_manifest.json:4,162`, `run_mitbih4.sh:324-328` |
| Bias | \(\sum_j b_{j-i}v_j\)라는 query 독립 혼합 경로가 추가된다. 실제 table offset은 `j−i`다. parameter 증가량 199×8=1,592가 맞다. 위치 정보의 순수 효과로 해석하지 않는다. `layers.py:193-210,321-331,353`, `qa33_reg.py:63` |
| Causal | 허용 연결은 10,000개에서 5,050개, 행 평균 50.5개가 된다. 이는 허용 항 수다. 실제 비영 곱 개수 및 발화 변화는 입력에 의존한다. current와 발화가 반드시 특정 방향으로 바뀐다는 표현을 피한다. `layers.py:230-236,315-331,353-359` |
| 연산 수 | dense QK와 AV의 tensor 크기는 유지되고 mask 곱이 추가된다. `_op_counter`는 QK를 mask 전, AV를 mask 후의 비영 곱으로 추정한다. syops MAC, 비영 연산 추정, 실제 GPU 시간은 구분한다. `layers.py:353-365`, `train_shd_qa30.py:306-334` |
| K 비교 | H1은 key 출처와 표현 형태가 함께 바뀐다. H2는 LIF integration·threshold·reset·surrogate gradient 효과가 묶인다. H3은 step별 입력 변화와 BN 차이도 포함한다. H3=H1+H2다. `log_qa32_results_0712.md:125-129`, `out_BU_contribution.md:497-504` |
| 저장 비교 행 | SHD gate는 seed 42의 1 epoch, MIT-BIH gate는 seed 42의 30 epoch만 확인한다. MIT-BIH의 다른 두 seed는 별도 qa15t batch다. 과거 commit·batch와 새 조건의 혼입이 남는다. A5·A6·B1·C4·H2처럼 같은 batch 안의 비교와 구분한다. `log_prereg_qa33_draft.md:40-50,167`, `qa33_reg.py:37-46` |

### MIT-BIH K의 MAC 구조

qa32와 같은 MAC 분류를 적용하면 다음 계산이 가능하다.

| 변화 | MAC |
|---|---:|
| membrane key projection \(11\times384^2\) | +1,622,016 |
| k_bn 네 copy에서 한 copy로 감소 \(3\times2\times11\times384\) | −25,344 |
| 순변화 추정 | **+1,596,672** |

이는 등록값 0.92 M → 2.52 M과 일관된다. MIT-BIH의 실제 layer별 syops 표는 **미확인**이다. 구조에 따른 계산과 smoke 실측을 구분해 기재해야 한다.

Km의 dense QK 역시 sample당 실제 네 step 기준 185,856개, 공유 가능한 한 step 기준 46,464개다. Kms는 step별 spike가 달라질 수 있으므로 같은 재사용 가정을 적용할 수 없다. MIT-BIH에서 이 두 attention 추정치를 실제로 산출하는 경로는 **미확인**이다.

근거 `check_qa33_build_output.txt:34-42`, `qa33_reg.py:66-67`, `log_qa32_prereg_0537.md:137-151`, `layers.py:253-265,300-302,353-365`, `out_BU_contribution.md:499-504`

### Seed 집중도

초안은 “두 seed의 몫”이라고만 적었다. 어느 두 seed인지, 어떤 비교의 signed difference를 쓰는지 고정되지 않았다.

qa32에서 관찰한 123·1024를 그대로 확인하려면 H2·H3 각각에 대해 다음을 사전 지정한다.

\[
\frac{d_{123}+d_{1024}}{\sum_s d_s}
\]

분모가 0이면 NA로 하고, 부호 상쇄에 따라 100%를 넘을 수 있음을 명시한다. 결과를 보고 가장 큰 두 seed를 선택한 통계는 별도 탐색 보고로 구분한다.

근거 `log_prereg_qa33_draft.md:158`, `log_qa32_results_0712.md:15`, `out_BU_contribution.md:501`

## Q5. 사전 예상과 시각

### 등록 순서

| 기록 | 판정 |
|---|---|
| 사용자 결정 약 10:4x | 초안에 기록됨 |
| BU 10:52–11:00 | 초안에 기록됨 |
| 사전 예상 10:55:24 | BU 수행 중이라는 순서는 가능하며 서로 모순되지 않음 |
| 코드 변경·build·smoke 이전 작성 | 두 문서의 자기기록은 일치한다. 독립적인 시각 증빙은 **미확인** |
| 예상 파일의 현재 SHA | 초안의 `6768d24e…d8ef`와 일치 |
| 예상 표·채점 문장 | 원문과 초안의 해당 부분이 일치 |

근거 `log_prereg_qa33_draft.md:5-7,125-150,181-185`, `predictions_qa33.md:1-25`

기준선 줄을 고친 뒤의 SHA라는 설명은 공개돼 있다. 수정 전 원문과 실제 변경 시각은 **미확인**이다. 현재 SHA는 현재 내용을 고정하는 근거다.

### P2. “아직 아무것도 학습하지 않음”은 수정해야 한다

초안에는 이미 18개의 1-epoch smoke 결과가 있다. 더 중요한 것은 build 점검에서 MIT-BIH `train=False` loader와 SHD validation의 첫 16개 샘플을 사용해 실제 backward와 optimizer step을 수행했다는 점이다.

정식 학습에 그 weight를 재사용했다는 근거는 없다. 폐기 및 정식 실행과의 완전한 격리는 **미확인**이다.

다음 문구를 권한다.

> 등록 대상 gate 4개와 본실험 70개는 아직 시작하지 않았다. 구현 검증을 위한 1-epoch smoke와 일시적인 optimizer step을 수행했으며 그 결과를 공개한다. 사전 예상은 기존 저장 결과를 알고 작성했다.

향후 build 회귀검사는 train 측 고정 입력으로 진행하고, test label을 이용한 optimizer step은 제외한다. SHD의 “test 한 번”도 성능 판정 횟수로 한정한다. 별도 attention 진단에서 test를 다시 순회한다.

근거 `log_prereg_qa33_draft.md:2,89-119`, `check_qa33_build.py:78-85,126-135,169-176,198-207`, `train_shd_qa30.py:453-472`

### P2. 예상 채점 규칙은 결과 전에 더 고정해야 한다

현재 문장만으로는 복합 예상의 분모와 withheld 처리 방식이 결정되지 않는다. qa32는 이 문제를 별도 채점표로 해결했다.

| 예상 | 권고 채점 규칙 |
|---|---|
| PA1–4, PB1–3, PC1–3 | 등록 `verdict` 일치와 평균 범위 적중을 별도로 센다. 범위는 양 끝 포함. |
| PA5 | MIT-BIH·SHD A7을 각각 채점한다. |
| PA6 | 두 과제 × F·D의 네 비율을 각각 채점한다. seed별 비의 평균 대신 조건별 평균 energy의 비를 사용한다. |
| PA7 | 40/40 유효 RESULT와 두 과제 × F·D의 평균 `rho_hippo(T1)<rho_hippo(T4)`를 분리한다. |
| PK1 | H1 정확도 verdict와 비용 supported를 별도로 채점한다. |
| PK2 | H2 수치 판정으로 채점한다. 활동 경고 때문에 label만 보류되면 그 사실을 병기한다. |
| PK3 | 다섯 seed 모두 `rho≥0.001`이면 적중, 실제 저활성이면 오답이다. |

반올림으로 보류된 항목은 미채점으로 두고, 실행 STOP 시 불완전한 batch로 전체 적중률을 발표하지 않는다. 판정·범위·실행·활성의 분모를 각각 공개한다. 예상값 자체는 변경하지 않는다.

근거 `predictions_qa33.md:8-25`, `log_prereg_qa33_draft.md:127-147`, `log_qa32_prereg_0537.md:185-196`

## Q6. 수정 우선순위

### P1 — 등록 전에 해결

| 번호 | 문제 | 필요한 조치 |
|---|---|---|
| 1 | MIT-BIH 평가 weight와 CSV의 연결 부재 | 평가 시점 hash와 run별 artifact hash 도입 |
| 2 | MIT-BIH 지표·energy 산술 오류 통과 | 클래스별 지표와 energy 독립 재계산 |
| 3 | gate 이후 DATA 교체 가능 | 읽기 전용 입력 고정 및 worker·stage별 SHA 검증 |
| 4 | 명령 점검의 dataset·key·stage 누락 | 정확한 집합 검사와 argv 경계 보존 |
| 5 | 실제 import 환경과 기록 불일치, 최종 목록 변경 가능 | worker 환경 확인 및 목록 SHA 고정 |
| 6 | bias·causal label 상태 불일치 | 세 상태 label과 bar 판독 분리 |
| 7 | MIT-BIH withheld와 bar 표시 충돌 | 유효 판정 출력 경로 통일 |
| 8 | 비용 MAC 적용 범위 불일치 | 검사 범위와 등록 정의를 일치시킴 |

각 항목의 실패 사례와 근거는 Q2·Q3에 적었다.

### P2 — 점검·해석·채점 보완

- 두 runner의 `--hippo_T`를 정확히 한 번 구성하거나 토큰 단위로 검사한다. `run_shd_qa30.sh:53-58`, `run_mitbih4.sh:263-269`
- b2에서 buffer 이름과 개수를 정확히 확인하고 gradient 유한성을 검사한다. b3에 frozen-BN eval·reload·bias 조건을 추가한다. b4에서 실제 query BN 입력과 key 입력도 직접 비교한다. `check_qa33_build.py:357-412`
- b8은 현재 부분 실행에서 관찰한 로컬 module 이름 검사다. 전체 최종 등록 snapshot에서 다시 수행하고 실제 로드한 파일을 검증한다. 제공된 build 출력의 신규 Python 파일은 세 개뿐이다. `check_qa33_build.py:225-228,271-288`, `check_qa33_build_output.txt:1-2`, `qa33_reg.py:23-26`
- R20 조회 오류, stage 단위 STOP, 공식 판독 범위, 기존 joint 폴더 검사를 정리한다. `qa33_driver.sh:125-151,175-219`
- F2−F1 보조 비교, B·C interaction 병기, K의 혼입 요인과 seed 집중도, 동등성 제한을 반영한다. `out_BU_contribution.md:336-355,361-387,391-418,497-504`
- smoke 및 build의 학습 내역을 공개하고 예상 채점표를 확정한다. `log_prereg_qa33_draft.md:89-147`

### P3 — 기록 정합성

| 문제 | 수정 |
|---|---|
| build 26 case 표기 | 코드상 최종 job은 기본 4 + 신규 12 + old 4 + 거절 5 = **25개**다. `X_dtag`는 같은 key에 두 번 대입한다. case 수와 assertion 수를 분리한다. `check_qa33_build.py:303-309,328-347`, `log_prereg_qa33_draft.md:89` |
| b3 머리말의 eval 표기 | 실제 training-mode BN으로 정정한다. `check_qa33_build.py:12-15,209-219` |
| SHD runner의 PE=1 미등록 주석 | qa33 B에서 등록됐음을 반영한다. `run_shd_qa30.sh:22-23`, `qa33_reg.py:35-36` |
| smoke 시간 | raw의 `time_s` 범위는 63–130초다. 초안의 59–126초가 trainer 내부 시간이라면 두 측정 기준을 구분한다. 내부 시간 및 최대 memory 원본은 **미확인**이다. `smoke_shd_raw.txt:1-10`, `log_prereg_qa33_draft.md:119`, `train_shd_qa30.py:473-475` |
| Kms 발화율 | build의 0.0459와 초안 smoke의 0.0455는 측정 입력이 다를 수 있다. 후자의 원본 neuron CSV는 **미확인**이다. `check_qa33_build_output.txt:40`, `log_prereg_qa33_draft.md:117` |
| 예상 시각 증빙 | 원문 생성·기준선 수정·첫 코드 변경·첫 smoke의 시각과 근거를 분리한다. 참고로 qa32도 예상 작성 시각이 04:25:38과 04:25:54로 다르다. `log_qa32_prereg_0537.md:45`, `log_qa32_results_0712.md:35` |

**최종 의견** — A·B·C·K의 학습 설계와 74-run 배분은 유지해도 된다. P1을 해결하고 P2의 판정·채점 문구를 결과 전에 확정한 뒤, 최종 등록 코드로 명령·build·judge 검사를 다시 통과시키는 것을 승인 조건으로 둔다. 현재 제공된 PASS 결과만으로는 그 조건의 충족 여부가 **미확인**이다.