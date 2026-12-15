고친 뒤 승인

30-run 설계는 유지해도 됩니다. 구현의 주요 tensor 경로는 등록과 맞지만, **position 판정의 과장과 config 검사의 fail-open은 실행 전에 고쳐야 합니다.**

아래 F는 direct membrane query, M은 그 memoryless 대조, U는 Neocortex 제거, L은 late additive fusion, LM은 L의 memoryless 대조, P는 memoryless membrane에 학습 절대 위치를 더한 대조입니다. BN은 Batch Normalization, LIF는 Leaky Integrate-and-Fire, syops는 synaptic operations입니다. 줄 번호는 제공된 사본 기준입니다.

1. **P1 — `position_label`이 현재 설계로 식별하지 못하는 history 효과를 선언합니다.**  
   [등록 37·101행](/home/yschoi/codex_audit_qa16_20261215/U/files/entry_prereg.md:37), [판정기 532–543행](/home/yschoi/codex_audit_qa16_20261215/U/files/summarize_qa16.py:532).

   F−P가 `shown`이면 곧바로 `history adds beyond a learned absolute position code`를 출력합니다. 그러나 F−P는 **state 전달, Neocortex의 활성 계산·학습 가능성, 위치 table 유무**가 함께 달라지는 비교입니다. 등록 0절의 memoryless 단서를 이 label에도 적용해야 합니다.

   실제 저장 F/M을 유지하고 가상의 P를 모든 seed에서 90%로 두면, 판정기는 두 bias 모두 위 history 문구를 출력하면서 동시에 `memory improves accuracy`는 주장하지 말라는 memory note를 출력했습니다. P가 M을 악화시킨 경우에도 발생합니다.

   **수정:** Q3와 label을 “state 전달 model이 memoryless＋학습 절대 위치 대조보다 우수한가”라는 관찰 문장으로 바꾸십시오. F−M, P−M을 함께 제시하고, F−P 단독으로 과거 내용의 고유 기여를 선언하지 마십시오. G2·G3도 순수한 state 전달 효과가 아니라 **이 memoryless 조작에 대한 효과와 interaction**으로 명시하면 현재 30 run을 유지할 수 있습니다.

2. **P1 — 등록 밖 설정이 config와 폴더 검사를 함께 통과할 수 있습니다.**  
   [판정기 221–236행](/home/yschoi/codex_audit_qa16_20261215/U/files/summarize_qa16.py:221), [322–368행](/home/yschoi/codex_audit_qa16_20261215/U/files/summarize_qa16.py:322), [등록 104–108행](/home/yschoi/codex_audit_qa16_20261215/U/files/entry_prereg.md:104).

   `expect_cfg`에는 핵심 고정값인 `neo_grad=1.0`, `neo_reset='spikede'`, `pop_soma_init=0.5`, `neo_tau=2.0` 등이 없습니다. 메모리 안에서 검사식을 호출했을 때 다음 변경이 모두 받아들여졌습니다.

   - config의 `neo_grad=0`, `neo_reset='zero'`, `pop_soma_init=1`, `neo_tau=99`.
   - 해당 폴더의 `_ng0`, `_rstzero`, `_psi1`, `_tau99`.

   따라서 “이 pool이 쓰지 않는 표식은 거절한다”는 등록보다 검사가 약합니다. 또 `same(1.0, 1)`은 참이므로 “값과 type 모두” 검사한다는 설명도 정확하지 않습니다. bool과 숫자의 구분은 정상입니다.

   **수정:** 실제 runner/parser에서 얻은 고정 설정을 독립 manifest로 고정하고 누락된 model·학습 설정을 검사하십시오. 폴더는 등록된 전체 variant 구성과 대조하거나, 허용하는 구성요소를 명시적으로 파싱해야 합니다. type까지 고정할 계획이면 int/float도 구분하십시오. 현재 queue가 잘못됐다는 뜻은 아니지만, **판정기의 fail-closed 보장은 현재 성립하지 않습니다.**

3. **P2 — 낮은 spike 발화율을 작은 analog state로 읽으면 안 됩니다.**  
   [등록 8–11·113행](/home/yschoi/codex_audit_qa16_20261215/U/files/entry_prereg.md:8), [layers.py 355–360행](/home/yschoi/codex_audit_qa16_20261215/U/files/layers.py:355).

   LM의 query는 정확히 `q_bn(u0)`입니다. 그러나 추가되는 것은 spike가 아니라 **membrane potential을 BN으로 정규화한 값**입니다. spike가 거의 없어도 `lf_bn(state)`는 상당한 크기와 gradient를 가질 수 있습니다. 따라서 LM을 “거의 조용한 state가 붙은 U”로 해석할 근거는 부족합니다.

   **수정:** “조용함”을 spike 출력에 한정하십시오. G5의 M−LM은 memoryless 상태에서의 interface·병렬 current 경로 차이이고, P−M은 약하게 발화하는 동일 backbone에서 위치 table을 추가한 효과라고 적으십시오. 가능하면 최종 평가에서 state의 BN 전후 크기도 함께 보고하면 해석에 도움이 됩니다.

4. **P2 — build 점검의 ‘첫 학습 step’ 설명이 실제 검사보다 강합니다.**  
   [점검기 90–92·129–138행](/home/yschoi/codex_audit_qa16_20261215/U/files/check_qa16_build.py:90), [등록 8–9·148·153행](/home/yschoi/codex_audit_qa16_20261215/U/files/entry_prereg.md:148).

   model과 optimizer는 실제 `train.train()`으로 만들지만, 그 뒤 update는 **test loader 앞 16개 sample에 비가중 cross entropy**를 적용합니다. 실제 학습은 batch 512와 class-weighted cross entropy입니다. 이 검사는 유용하지만 실제 첫 training batch의 update는 아닙니다.

   **수정:** “고정 test mini-batch를 사용한 진단 optimizer step”으로 기록하십시오. gradient 0도 해당 seed·초기화·mini-batch에서 관찰된 네 tensor에 한정해야 합니다. 이를 모든 batch·학습 기간의 영구적인 gradient 차단으로 확대하면 안 됩니다. b1의 기본 경로 보존 근거 자체는 유효합니다.

5. **P2 — `memory_note`가 반올림 보류를 상위 결론으로 전달하지 않습니다.**  
   [판정기 521–529행](/home/yschoi/codex_audit_qa16_20261215/U/files/summarize_qa16.py:521).

   `reading()`이 `withheld …: shown`을 반환하면 문자열이 정확히 `shown`이 아니므로, 두 설정 모두 보류인 경우에도 첫 문장은 `not shown in either setting`이 됩니다. 세부 괄호에 보류가 남아 있지만 상위 문장이 미확정 상태를 확정 판정으로 바꿉니다.

   **수정:** bias별로 `shown / not shown / withheld`를 유지하고, 미확정 비교를 `not shown`으로 합치지 마십시오. 이번 저장 F−M은 둘 다 반올림에 안정적이므로 실제 이번 수치에는 영향이 없습니다. `coupling_label`의 우선순위와 전체 보류 전파, `position_label`의 설정별 보류 전파에서는 분기 누락을 찾지 못했습니다.

6. **P2 — 시험 fixture가 등록표의 오류를 함께 복제합니다.**  
   [시험 48–94·236–244·345–351행](/home/yschoi/codex_audit_qa16_20261215/U/files/test_summarize_qa16.py:48), [명령 점검기 121–155행](/home/yschoi/codex_audit_qa16_20261215/U/files/check_qa16_cmd.sh:121).

   저장 fixture와 gate는 `J.STORED`, `J.GATES`로 만들고 hash도 다시 계산합니다. config fixture도 `J.expect_cfg` 자체를 저장합니다. 따라서 **잘못된 등록표·누락된 config key가 fixture와 검사에 동시에 반영되면 PASS**할 수 있습니다. 새 30행 독립 manifest만으로는 부족합니다.

   **추가할 시험:** 저장 16부분의 suite·조건·bias·sha·seed와 gate 4개를 독립적으로 고정하십시오. 위 2번의 설정 변조, 저장 부분의 bias/조건 교환, 잘못된 gate 참조, memory note 보류, position label의 reversed/bar-only/보류를 추가하십시오. 현재 “3/5 방향” 시험은 평균도 0.5 미만이므로 방향 조건을 독립 검증하지 못합니다. 예를 들어 `%p` 차이 `[1.2, 1.2, 1.2, −0.1, −0.1]`은 평균 0.68이지만 반드시 `no clear difference`여야 합니다. `code_same`도 현재 시험에서는 꺼져 있으므로 허용·금지 경로 시험이 필요합니다.

7. **P2 — 사전 예상과 후속 행동표의 판정 단위를 명확히 해야 합니다.**  
   [등록 113–144행](/home/yschoi/codex_audit_qa16_20261215/U/files/entry_prereg.md:113).

   “seed 방향을 따로 적는다”고 했지만 실제 표에는 없습니다. `bar only` 예상에는 energy 조건도 필요하며, 평균 구간의 끝점 +0.1/+0.5는 반올림 보류와 만날 수 있습니다. 다만 평균 구간과 판정 예상을 독립적으로 건 것 자체는 논리 오류가 아닙니다.

   더 중요한 점은 F−M이 이미 고정돼 있다는 것입니다. bias-on F−M은 −0.13548이고 `not shown`이므로, 139행의 “bias를 켠 direct가 memoryless까지 모두 이김”은 **이번 pool에서 도달할 수 없는 갈래**입니다.

   **수정:** 평균 구간 적중, seed 방향, 정확한 reading, 반올림 보류를 각각 어떻게 채점할지 적으십시오. 후속 표의 “이김/좋아짐/비슷함”을 등록 reading에 대응시키고, 이번 pool에서 불가능한 갈래는 일반적인 향후 시나리오로 분리하십시오.

8. **P2 — 설계 T의 ‘336 prefix’ 전사가 잘못됐습니다.**  
   [등록 230행](/home/yschoi/codex_audit_qa16_20261215/U/files/entry_prereg.md:230), [T 원문 149–161행](/home/yschoi/codex_audit_qa16_20261215/T/out_design_T.md:149).

   T는 **전체 입력 336 = 이전 prefix 240＋최근 96**입니다. Neocortex는 둘을 순차 처리하고 attention은 최근 96만 봅니다. “336 prefix”는 최근 구간 외에 336을 더 읽는 설계로 오해됩니다.

   **수정:** 위 분해를 그대로 적으십시오. 경계를 걸치는 patch와 prefix 끝 padding을 제외하므로 Neocortex step 수도 `59＋24=83`입니다. 나머지 후보 순위, P32/S32의 효율 실험 지위, ETT 격자 수치 정정은 T의 취지와 맞습니다.

9. **P2 — late fusion은 타당한 한 후보이지만, 실제 출력 역할과 비용 한계를 더 명시해야 합니다.**  
   [model.py 400–413행](/home/yschoi/codex_audit_qa16_20261215/U/files/model.py:400), [등록 13·198–203행](/home/yschoi/codex_audit_qa16_20261215/U/files/entry_prereg.md:198).

   현재 결합 위치는 방어 가능합니다. projection BN 뒤에서 state를 별도로 정규화해 더하므로, spike 출력 형식을 유지하면서 query 결합과 비교할 수 있습니다. 다만 최종 block은 **IAND(Inverted AND), `x × (1 − SSA(x))`**입니다. state는 projection neuron을 거쳐 기존 spike를 억제하는 mask에 영향을 줍니다. 최종 representation에 독립적인 analog feature를 더하는 late residual fusion과는 역할이 다릅니다.

   **수정:** 이 역할과, F/L이 같은 readout 구조를 쓰지만 학습 후 동일한 수치의 state를 공유하는 실험은 아니라는 점을 적으십시오. 최종 residual stream 덧셈은 보완 후보지만 표현 형식과 경로가 추가로 달라져 자동으로 더 공정하지는 않습니다. 현재 구현을 바꿀 필요는 없습니다.

   syops에는 새 `z + state`와 위치 table 덧셈도 직접 계수되지 않습니다. 각각 sample당 16,896회와 4,224회 덧셈입니다. 기존 attention·neuron 비용 누락과 함께 밝히십시오. 또한 8절에는 patient-disjoint 일반화를 검증하지 않았다는 점과 `VAL=0`에서 test file을 epoch별 평가에도 사용한다는 점을 직접 적는 편이 좋습니다.

10. **P3 — 기록의 작은 수치·범위·재현 절차를 정리하십시오.**  
    [등록 7·15·149·192·216·249행](/home/yschoi/codex_audit_qa16_20261215/U/files/entry_prereg.md:149).

    - 7행의 7.63–9.47%, 5.59–6.35%는 **F의 Neocortex 발화율**입니다. `전체 model의 firing_rate`와 혼동되지 않게 명명하십시오.
    - `lf_bn`의 state_dict 추가 tensor는 `num_batches_tracked`까지 **5개**입니다. 학습 parameter 추가량 768개는 맞습니다.
    - 비교 수는 bias별 일반 비교 12개, bias 효과 6개, interaction 4개로 **총 34개**입니다. 13개에 G3를 포함했다면 interaction을 다시 더하지 않아야 합니다.
    - S의 Neocortex syops 약 10.8%는 **기존 3-seed 분해**라는 범위를 유지하십시오. 나머지 9절 핵심 요약과 19.95%/21.12% 수치는 S와 맞습니다.
    - 192행 명령은 queue용입니다. 단독 실행에는 GPU 인자가 더 필요합니다.
    - [AGENTS.md 6행](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/AGENTS.md:6)의 canonical 기록은 `docs/PROJECT_LOG.md`입니다. MODI 기록을 보존하면서 canonical에도 날짜·등록/tag 연결을 남기십시오.

11. **P3 — GPU당 4개 실행은 합리적이지만, gate는 tensor의 bit 일치 검사가 아닙니다.**  
    [driver 23·64–90행](/home/yschoi/codex_audit_qa16_20261215/U/files/qa16_driver.sh:23), [판정기 413–419행](/home/yschoi/codex_audit_qa16_20261215/U/files/summarize_qa16.py:413).

    smoke 최대 사용량은 전체 49,140 MiB의 **24.53%**입니다. qa15의 동시/단독 실행 일치와 deterministic 설정도 긍정적 근거입니다. 동시 실행 자체에서 새 결정성 결함은 찾지 못했습니다.

    다만 gate는 반올림된 RESULT의 **39개 field 문자열 일치**입니다. checkpoint·전체 trajectory의 bit 일치를 증명하지 않습니다. seed 42 네 조건의 재현 범위로 표현하고, 실패하면 원인을 조사하되 결과를 본 뒤 gate 허용 오차를 완화하지 마십시오. 시간 추정에는 CPU·DataLoader 경합도 있으므로 smoke 시간을 단순히 30배 해 확정하면 안 됩니다.

확인했으며 문제가 없었던 부분은 다음과 같습니다.

- **late fusion 구현:** L의 query는 U와 같은 `q_bn(u0)`입니다. `[u0; state]` 순서가 유지되고, state는 BN을 한 번 거쳐 네 attention step의 projection neuron 앞에 동일하게 broadcast됩니다. `u0`의 in-place 덮어쓰기는 없으며 `_training`과 decoder에는 뒤쪽 state 절반만 갑니다. `proj_linear`의 `linear → BN → reshape/contiguous → lif` 순서도 원래 forward와 맞고 숨은 계산 단계가 빠지지 않았습니다.
- **P와 기본 경로:** table 위치와 `[11,1,1,384]` shape, 0 초기화, 4,224 parameter, weight decay `1e-4`가 기록과 맞습니다. 기본값 0의 추가 분기에서 기존 수치 경로 변경을 찾지 못했습니다. 주요 배타 설정은 검사됩니다. 다만 생성자가 모든 hyperparameter 변형을 거절하는 것은 아니므로 그 보장은 2번의 실험 manifest에서 완성해야 합니다.
- **저장 행·짝·gate:** 저장 40행과 hash 16개를 직접 통과시켰습니다. 3＋2 seed 결합, bias/조건 매칭, gate의 seed 42가 3-seed 부분을 참조하는 동작, G1–G5/P1/P2 및 interaction 방향은 등록과 같습니다. F−M은 **+0.28084 / −0.13548 %p**, 각각 `bar only / not shown`이며 반올림에 안정적입니다. 2절의 저장 평균 8개도 모두 맞습니다.
- **queue·STOP 경로:** queue는 독립 대조에서 정확히 4＋30행입니다. suite별 3/1/15/15행, 표식 순서, `rho_neo`, parser의 int/bool type은 맞습니다. 예상 Codex 기록 경로는 `code_same`에서 허용되고 PAPER_DRAFT와 문서 경로는 검사 pathspec 밖입니다. **제공된 정상 명령만으로 30 run 뒤 필연적으로 STOP할 결함은 찾지 못했습니다.** 다만 실제 artifact 검사는 끝에 몰려 있으므로 첫 새 run 완료 시 config/path 검사를 앞당기는 것이 좋습니다.
- **smoke:** 6행 모두 42개 field·고정값·수치 범위·표식 검사를 통과했습니다. 전체 loader 검증에는 sha/epoch 외에도 smoke log 경로와 `_e1` tag 차이를 반영해야 합니다. 이는 정상적인 smoke 격리 차이입니다.

파일 생성·수정과 학습은 하지 않았습니다. 실제 gate 재실행, 파일을 만드는 92-test suite 재실행, 접근 불가능한 smoke `config.pt`·checkpoint 검사는 **not run**입니다. 제공된 PASS 기록 검토와 읽기 전용 산술·메모리 내 판정 호출을 구분해 판단했습니다.