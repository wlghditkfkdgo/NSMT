고친 뒤 승인

100 run의 구성은 질문 A·B를 대체로 충족합니다. 다만 **방향 label의 비교 대상, RESULT 검증의 fail-open, 반올림 보류의 누락**은 실행 전에 고쳐야 합니다. 현재 사본에서 정상적인 93 run이 반드시 마지막 판정에서 STOP할 결함은 발견하지 못했습니다.

개발 worktree는 접근되지 않아 제공된 사본과 저장소 HEAD `1ac4b8a4b`를 사용했습니다. 파일 수정·생성, 학습, `ASSESMENT.md` 추가는 하지 않았습니다.

1. **[P1] 방향 label이 서로 다른 후보의 성능을 섞습니다.**

   [entry_prereg.md:81](/home/yschoi/codex_audit_qa15_20261215/P/files/entry_prereg.md:81), [summarize_qa15.py:461](/home/yschoi/codex_audit_qa15_20261215/P/files/summarize_qa15.py:461)

   기억 이득과 Spikformer(DE) 대비 점수는 **bias 켠 c8**인데, b11 대비 점수는 **bias 끈 c8**입니다. code는 등록표와 일치하지만, 등록표 자체가 N의 “기억 이득이 남는 그 후보의 정확도도 평가한다”는 취지와 다릅니다.

   메모리 안에서 다음 반례를 재현했습니다. b11=91.4%, c8 bias 끔=89.5%, c8 bias 켬=92.0%, bias 켠 기억 없음=91.0%, bias 켠 Spikformer(DE)=89.92%이면, 실제 후보는 모든 기준보다 높지만 판정기는 bias 끈 c8의 −1.9 %p를 사용해 `dual resolution`을 냅니다.

   **수정:** A1의 token 비교는 유지하고, 방향 결정용 정확도 비교를 별도로 `c8 bias 켬 − b11 기준`으로 정의하십시오. 기존 b11 bias 끔을 고정 기준으로 쓰면 추가 run은 필요 없습니다. b11도 bias를 켠 강한 기준을 요구한다면 같은 validation protocol의 3 run을 추가해야 하며, B의 test 행을 대신 쓰면 안 됩니다.

   또한 `worse가 아님`은 정확도 유지의 충분조건이 아닙니다. seed 차이가 `−3.10 / +0.01 / +0.01 %p`여도 현재 규칙에서는 `no clear difference`입니다. 다음처럼 별도 운영 기준을 권합니다.

   - `short tokens`: 기억 gap이 shown이고, 두 정확도 비교 모두 사전 허용 손실을 충족.
   - `dual resolution`: 기억 gap은 shown이지만 실제 후보가 기준보다 명확히 낮음.
   - 나머지: 방향 보류.

   허용 손실은 예컨대 **평균 ≥ −0.1 %p이며 2/3 seed도 ≥ −0.1 %p**로 고정할 수 있습니다. 이것도 통계적 비열등성 증명은 아닙니다.

2. **[P1] “등록 밖 option과 범위 밖 값을 거절한다”는 검증이 구현되어 있지 않습니다.**

   [summarize_qa15.py:152](/home/yschoi/codex_audit_qa15_20261215/P/files/summarize_qa15.py:152), [172](/home/yschoi/codex_audit_qa15_20261215/P/files/summarize_qa15.py:172), [220](/home/yschoi/codex_audit_qa15_20261215/P/files/summarize_qa15.py:220), [entry_prereg.md:98](/home/yschoi/codex_audit_qa15_20261215/P/files/entry_prereg.md:98)

   `match()`는 고정 field와 `EXTRA`에 열거된 option만 확인합니다. 전체 key 집합을 검증하지 않으므로 `unknown_option=1`, 잘못된 `exp`, `aux`, `alpha`, `lr_final`이 통과합니다. `check_row()`도 대부분의 숫자는 유한성만 검사합니다.

   입력 변형에서 `overall_acc=99`, `rho_neo=NaN`까지 보고서 생성에 통과했습니다. 특히 **선택된 저장 행의 `aux`를 바꾸어도 `load_stored()`가 받습니다.** 새 run의 config 검사와 달리 저장 행에는 이를 막는 artifact 검사가 없습니다.

   **수정:**
   - 선택된 행의 필수·허용 key 집합을 명시하고, 미등록 field를 거절하십시오.
   - `aux`는 Spikformer(DE)에서 `0.1`, 나머지에서 `0`인지 검사하십시오. runner의 `alpha`와 config의 `alpha`는 의미가 다르므로 구분해야 합니다.
   - accuracy·F1·precision·sensitivity·`rho_*`의 범위, count·parameter 수의 정수 조건을 검사하십시오. `firing_rate`는 출력 단위가 `%`라는 점을 반영해야 합니다.
   - `rho_neo=None`은 Neocortex 제거와 Spikformer(DE)에 허용하는 식으로 조건별 nullable field를 정의하십시오.
   - 저장 결과는 등록 시점의 내용 hash도 고정하면 좋습니다.

   B의 `M = {...}` 자체에는 조건 매핑 오류가 없습니다. 문제는 **그 앞의 검증을 통과한 잘못된 저장 행도 그대로 합쳐진다는 것**입니다.

3. **[P1] 반올림 보류가 `dose`와 3 seed–5 seed 안정성 판정에 전파되지 않습니다.**

   [summarize_qa15.py:492](/home/yschoi/codex_audit_qa15_20261215/P/files/summarize_qa15.py:492), [577](/home/yschoi/codex_audit_qa15_20261215/P/files/summarize_qa15.py:577), [604](/home/yschoi/codex_audit_qa15_20261215/P/files/summarize_qa15.py:604)

   두 가지 반례를 재현했습니다.

   - 각 seed에서 c8/c16/c32의 F1이 `0.900000 / 0.900001 / 0.900002`이면 `monotone`입니다. 그러나 마지막 자리의 절반을 움직이면 증가가 사라집니다. 기존 `cmp.rounding`도 0.1·0.5 %p 경계만 보므로 이 **0 경계**를 검출하지 못합니다.
   - 원래 3 seed gap이 모두 +0.50 %p, 새 두 seed가 모두 +0.60 %p이면 3 seed 판정은 보류이고 5 seed 판정은 안정적입니다. 그런데 `stability.same=True`가 나오며, 표에도 3 seed가 보류 없이 `better (+0.50)`로 표시됩니다.

   **수정:** `dose()`는 평균과 seed 부호의 **0 경계에 대한 전용 반올림 검사**를 해야 합니다. `stability`는 어느 쪽 verdict라도 보류이면 `same`을 미정으로 두고, `crow3()`는 3 seed와 5 seed의 보류 상태를 각각 표시하십시오. JSON에서도 확정 verdict와 보류 상태를 분리하는 편이 안전합니다.

4. **[P2] 폴더 검사는 실제 위치와 표식의 정확한 집합을 보장하지 못합니다.**

   [summarize_qa15.py:206](/home/yschoi/codex_audit_qa15_20261215/P/files/summarize_qa15.py:206), [214](/home/yschoi/codex_audit_qa15_20261215/P/files/summarize_qa15.py:214), [303](/home/yschoi/codex_audit_qa15_20261215/P/files/summarize_qa15.py:303)

   다음 통과 경로를 확인했습니다.

   - `/suite/MITBIH/../../elsewhere/...`처럼 문자열상 suite만 포함한 경로.
   - `_ts8_ts4_`처럼 올바른 stride 표식과 잘못된 표식이 함께 있는 이름.
   - 저장 행의 `dir`를 `/wrong/suite/seed42`로 바꾼 경우. `load_stored()`는 폴더 검사를 호출하지 않습니다.

   `artifacts()`의 파일 자체 symlink 검사는 상위 디렉터리 symlink까지 검사하지 않습니다.

   **수정:** 새 run은 `realpath`와 `commonpath`로 허용된 suite root 아래인지 확인하고, 중복도 정규화한 경로로 검사하십시오. 숫자가 붙는 표식은 family 존재 여부가 아니라 추출된 값과 개수를 검사해야 합니다. 저장 행에도 최소한 suite·tag·표식 일관성 검사를 적용하십시오.

5. **[P2] 82 PASS와 705 PASS에는 공통 기대값 때문에 생기는 사각지대가 있습니다.**

   [test_summarize_qa15.py:33](/home/yschoi/codex_audit_qa15_20261215/P/files/test_summarize_qa15.py:33), [57](/home/yschoi/codex_audit_qa15_20261215/P/files/test_summarize_qa15.py:57), [293](/home/yschoi/codex_audit_qa15_20261215/P/files/test_summarize_qa15.py:293), [check_qa15_cmd.sh:125](/home/yschoi/codex_audit_qa15_20261215/P/files/check_qa15_cmd.sh:125)

   지적하신 대로 tree·폴더·config가 판정기의 `NEW`, `STORED`, `need_of`, `expect_cfg`에서 만들어집니다. 따라서 등록표 자체의 오류는 놓칠 수 있습니다. 추가로:

   - 모든 A test 값이 `validation − 0.004`여서 **짝 차이가 완전히 같습니다.** validation 대신 test를 잘못 읽는 오류에 약합니다.
   - 가짜 Spikformer(DE) 행도 `aux=0`, 숫자 `rho_neo`를 씁니다. 실제 출력은 `aux=0.1`, `rho_neo=None`입니다.
   - 명령줄 점검기의 k1·k2는 판정기와 기대값을 공유합니다. k0의 이전 runner 비교와 k3의 조건 간 비교는 독립적인 가치가 있습니다.
   - `cfg_ok()`는 기대 key가 parser 결과에 없으면 일부 key를 제외하고 그냥 건너뜁니다.

   **추가할 시험:** validation/test가 반대 결론을 내는 fixture, 실제 Spikformer(DE) RESULT fixture, 미등록 key·잘못된 aux·범위 밖 metric, 복수 stride 표식, 0 경계의 `dose`, 한쪽만 보류인 3/5 seed 비교, bias 켠 c8만 성능이 회복되는 방향 결정 반례입니다. 등록표의 조건·seed manifest도 판정기 상수와 독립적으로 고정하십시오.

6. **[P2] 3 seed의 shown은 다음 확인 실험을 고르는 데는 쓸 수 있지만, 탐색 중단에는 강합니다.**

   [entry_prereg.md:65](/home/yschoi/codex_audit_qa15_20261215/P/files/entry_prereg.md:65), [85](/home/yschoi/codex_audit_qa15_20261215/P/files/entry_prereg.md:85), [out_design_N.md:244](/home/yschoi/codex_audit_qa15_20261215/N/out_design_N.md:244)

   평균 ≥0.5 %p와 2/3 양수는 N이 허용한 **운영 규칙**입니다. 따라서 validation 후보 선별용으로 과도하다고 보지는 않습니다. 다만 작은 양수 두 개와 큰 양수 하나도 shown이므로 안정적인 효과라는 뜻은 아닙니다.

   또한 방향 label은 c8의 기억 없음·제거 gap만 봅니다. c32의 기억 이득이나 순서 섞기 gap이 남아 있어도 `narrow the claim → token 수만 늘리는 탐색 중단`으로 갑니다. N의 “모든 관련 gap이 사라짐”과 완전히 같은 조건은 아닙니다.

   **수정:** 이 label을 **“c8에서 기억 주장을 확장할 근거 부족”**으로 한정하십시오. c32 또는 순서 섞기 결과가 다른 경우에는 그 후보를 별도로 보존하십시오. 더 엄격한 선별을 원하면 평균 기준에 더해 **2/3 seed에서 최소 +0.1 %p**를 요구하는 규칙을 미리 고정할 수 있습니다. 구조 채택은 후속 확인 단계로 남기는 현재 원칙이 맞습니다.

7. **[P2] 설명 문구와 사전 예상에서 verdict와 수치 조건을 분리해야 합니다.**

   [summarize_qa15.py:443](/home/yschoi/codex_audit_qa15_20261215/P/files/summarize_qa15.py:443), [entry_prereg.md:100](/home/yschoi/codex_audit_qa15_20261215/P/files/entry_prereg.md:100)

   `cause()`의 갈래 자체는 등록표와 일치하고 중복·누락도 없습니다. 하지만 마지막 갈래의 **“neither comparison is clear”는 틀립니다.** c32−c8이 worse이고 p8−c8이 better처럼 둘 다 반대 방향으로 명확해도 이 문구가 나옵니다. “등록한 두 설명 방향이 지지되지 않음”으로 바꾸십시오.

   4절도 수치 예상은 계산 가능하지만 일부 괄호가 동치처럼 읽힙니다. 예를 들어 평균 +0.5 이상만으로 5 seed의 better가 되지는 않고, `no clear difference`가 항상 `|평균|<0.5`인 것도 아닙니다.

   **수정:** “평균 범위 예상”, “seed 방향 수 예상”, “최종 verdict 예상”을 구분하십시오. c16의 “그 사이”도 정확히 어느 평균 사이인지 적으면 반증 가능한 예상이 됩니다.

8. **[P2] 한계와 재현 기록에 split·학습 recipe의 차이를 조금 더 명시해야 합니다.**

   [entry_prereg.md:7](/home/yschoi/codex_audit_qa15_20261215/P/files/entry_prereg.md:7), [137](/home/yschoi/codex_audit_qa15_20261215/P/files/entry_prereg.md:137), [145](/home/yschoi/codex_audit_qa15_20261215/P/files/entry_prereg.md:145), [dataloader.py:371](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/dataloader.py:371)

   - validation은 label로 stratify한 **행 단위 고정 fold**입니다. patient 단위 분리를 보장하는 code는 없습니다. “patient-disjoint 일반화는 이 실험에서 검증하지 않는다”를 추가하십시오.
   - seed는 초기화뿐 아니라 학습 sample 순서와 순서 섞기 난수도 바꿉니다. “초기화만 다섯 번”을 “학습 난수 seed 다섯 개”로 고치는 것이 정확합니다.
   - Spikformer(DE)는 auxiliary loss 가중치 0.1, 나머지는 0입니다. 유효한 저장 recipe 기준이지만, 그 gap을 architecture만의 효과로 해석할 수는 없습니다.
   - stride 변경은 같은 τ의 물리적 시간 범위도 바꿉니다. 9절에 후속 대조로 적어 둔 점은 좋고, A3의 한계에도 연결해 두면 명확합니다.
   - CSV preprocessing, AdamW의 weight decay 제외 규칙, cosine의 실제 warm-up을 기록하십시오. `warm_up_epoch=0`과 별개로 현재 scheduler는 기본값에서 **30 epoch의 20%, 즉 6 epoch warm-up**을 사용합니다.

9. **[P3] GPU당 4개는 memory상 가능성이 높지만, 현재 gate와 시간 추정이 그 조건을 검증하지는 않습니다.**

   [qa15_driver.sh:29](/home/yschoi/codex_audit_qa15_20261215/P/files/qa15_driver.sh:29), [entry_prereg.md:124](/home/yschoi/codex_audit_qa15_20261215/P/files/entry_prereg.md:124), [142](/home/yschoi/codex_audit_qa15_20261215/P/files/entry_prereg.md:142), [config.py:19](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/config.py:19)

   사용자 제시치 4.9 GB/run을 그대로 적용하면 약 **19.6 GB/GPU**입니다. 다만 초안의 GPU 전체 peak를 2로 나눈 값이라면 그것은 process별 최대치 측정과 다릅니다.

   code는 process별 seed, deterministic algorithm, `cudnn.benchmark=False`, cuBLAS workspace 설정을 사용하고, 순서 섞기도 전용 generator를 씁니다. **동시 실행 자체가 결과를 바꾼다고 판단할 code 근거는 찾지 못했습니다.** 실제 bit 수준 재현을 이번 감사에서 시험한 것은 아닙니다.

   7개 gate는 4개 GPU에서 최대 2개씩만 겹칩니다. 따라서 4개 동시 실행의 처리량·memory·재현성을 검증하지 못합니다. 기존 gate를 더 적은 GPU에 배치하거나 별도의 짧은 4개 동시 smoke로 확인하는 편이 좋습니다. 16 run이면 DataLoader worker도 기본값 기준 최대 128개가 생겨 CPU·I/O 병목이 가능합니다.

   **3–5시간은 미측정 추정으로 유지**하십시오. driver의 인자 생략 기본값은 12 slot이고, 기록의 명시 명령은 16 slot이라는 차이도 정리하면 좋습니다.

10. **[P3] 기록 위치와 parameter 수 표기를 명확히 하십시오.**

    [entry_prereg.md:126](/home/yschoi/codex_audit_qa15_20261215/P/files/entry_prereg.md:126), [AGENTS.md:7](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/AGENTS.md:7)

    `docs/MODI_PROJECT_LOG.md`와 `docs/PROJECT_LOG.md`는 별도 파일입니다. 제공된 workflow의 정본은 후자이므로 최종 등록의 정본 위치와 참조 관계를 정리해야 합니다.

    c32의 **1,083,264는 bias 끔 기준**이고, 24 token의 bias parameter 376개를 더하면 **1,083,640**입니다. 현재 “1,083,264(bias +376)”은 총수인지 별도 가산인지 애매하므로 두 값을 구분해 적으십시오.

확인했지만 문제가 없던 부분은 다음과 같습니다.

- **run 구성:** 등록문에서 독립적으로 만든 조건 집합과 실제 queue 100줄이 일치합니다. stage 1은 7개, stage 2는 suite별 **33/30/12/18**입니다. c16의 model-only 중간점과 같은 tokenization의 Spikformer(DE) 대조는 목적에 맞습니다.
- **token 표:** code 산식으로 b11=11, p8/lp=46, c8/c16/c32=24를 재계산했습니다. c8/c16/c32 끝점은 모두 **7,15,…,191**이고 overlap·왼쪽 padding도 맞습니다. 191은 원본의 마지막 index 186 이후 replication 영역입니다.
- **비교와 짝:** A1–A8, B1·B3–B5의 뺄셈 방향은 등록과 같습니다. validation/test, bias, token 칸의 명시적 매핑 오류는 없습니다. B의 저장 3 seed와 새 2 seed는 서로 겹치지 않으며 정확히 결합됩니다.
- **기본 판정:** 3 seed의 2/3, 5 seed의 4/5, 평균 차이·energy 채택 기준은 맞습니다. `cmp`의 네 모서리 검사와 `inter`의 반올림 폭 합산도 해당 비교에서는 타당합니다.
- **재현 gate:** 실제 저장 행을 읽어 `time_s/sha/dir` 외 모든 field를 문자열로 비교합니다.
- **늦은 STOP 점검:** 현재 HEAD의 `NONTRAIN`—학습 외 파일 허용 목록—에 누락을 발견하지 못했습니다. 100개 runner 인자와 실제 `config.py`의 폴더 생성 부분을 쓰기 없이 평가해 등록값·표식 일치를 확인했습니다. 실제 저장 17조건도 읽혔고, `rho_neo=None`은 보고서 생성까지 통과했습니다. 최종 등록 commit/tag와 새 checkpoint 검사는 아직 **not run**입니다.
- **0절 정정:** `(0.661+0.188)/7.860=10.8015%`, τ16의 11 step 응답 **50.8318%**, τ32 **29.4773%**로 N과 맞습니다. population LIF의 과거 증분 재합산이 현재 구현에서 이차 비용이라는 정정도 맞습니다.
- **검증 범위:** 82/705 전체 시험은 파일을 생성하므로 재실행하지 않았습니다. 대신 shell 문법 검사, 실제 저장 행 읽기, 독립 queue 대조, 쓰기 없는 인자·폴더 검사와 메모리 안의 반례 재계산을 수행했습니다.