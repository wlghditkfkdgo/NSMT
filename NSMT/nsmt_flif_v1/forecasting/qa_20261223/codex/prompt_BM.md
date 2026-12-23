# Codex 감사 BM — contribution 방향 재검토 + 사용자 구조 제안(dendrite-only Neocortex) 검토 (read-only)

너는 이 연구의 **비판적 감사 에이전트**다(논문 작성 에이전트와 다른 역할). 아래 자료만 읽고 판단한다. 아무 file도 고치지 않는다. **ASSESMENT.md에 append 금지.** 다른 Codex thread나 lock file을 건드리지 않는다.

## 자료 (모두 이 폴더 아래; 원본 commit = SOURCE_COMMIT.txt, branch exp/nsmt-flif-neo tip 025553044)
- `my_draft_BM.md`: coordinator(Claude)의 답 초안. **검토 대상.**
- `docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md` (v0.3.56): §1 T0, §1A Introduction 흐름(C-a/C-b/C-c), §3 claim register C1–C7(문장 · 근거 · 등급), §6 수치 등록부 N01–N75.
- `docs/MODI_PROJECT_LOG.md`(append-only 실험 기록). 이번 묶음 결과 항목: qa28 31620행, qa26 32401행, qa29 33465행, qa25 33594행, qa24 33751행, qa27 33899행, qa30 34007행(SHD), qa30 사전 등록 33109행. 관련 과거: qa16 / E16·E17 결과(검색어 "2026-12-15 22:35"), qa22 MQ-m 결과 29448행, 10월 soma 없는 population(1749행, 2099–2250행, 2283행 · 2444행 부근).
- `docs/qa30_summary.md`: SHD 판정기 출력.
- `code/`: neurons.py(PopulationFLIF, Soma, linrec), layers.py(SSA_rel_scl 의 q_direct / late_fuse, build_neo_neuron 의 pop_soma), model.py(NeoLayer, TemporalBlock, myModel), energy.py(syops AC/MAC 규칙), config.py, train_shd_qa30.py, check_qa30_linrec.py.

## 사용자의 이번 요청 (원문)
1. 만약에 Neocortex의 마지막 단에서 soma로 4개의 pop을 묶는 것이 아니라, 모든 Neocortex 네트워크 임베딩 레이어 부터 시작해서 soma 없이 dendrite로 이루어져서 연산하는 것은 어때? 연산 하는 내내 tensor의 형태는 [N, B, 4, D]가 되겠지. 그리고 나서 마지막 query가 되는 memebrane potential tensor도 [N, B, 4, D]일텐데 이를 [N, B, 1, 4*D]로 flatten하고 query layer(Linear+BN+Spike)를 통과시켜서 query matrix를 만드는거야. 그리고 바로 key와 dot product연산을 하는 거지.
2. 재확립안 A는 정확도 이득이 없다는 서술을 예측에 한해서만 서술하고 있어. 맞아?
3. 다시 contribution 방향을 codex 감사 에이전트와 논의 후 검토하고 결과를 나에게 정리해줘. 그리고 나서 내가 paper 초안 수정을 지시할게.
4. SHD 실험에 대해서 `L`과 `F`가 무엇을 의미하는 것인지 이해할 수 없어. (coordinator가 따로 설명한다; 너는 아래 D에서 설명의 사실만 확인한다.)
5. 이 밖에 내가 아직 검토하지 않은 완료된 실험이나 수정사안이 있을까?

## 해 줄 일 (한국어로, 각 지적에 근거 file:행 또는 N 번호를 붙여서)

**A. 질문 2에 대한 coordinator 답(my_draft_BM.md §1) 검증.**
- 표의 모든 수치 · 판정을 PAPER_DRAFT §6과 log에서 대조한다. 틀린 값, 빠진 중요한 비교(예: ETT 16칸 main table, C6의 SpikF 대비, AD), 잘못된 판정 이름을 찾는다.
- "반만 맞다"라는 결론과 세 가지 구분(용어 / 과장 / 범위)이 타당한지 판단한다. 더 정확한 한 문장 답을 제시한다.

**B. contribution 방향 (가장 중요).**
- 재확립안 A 원문(§0)과 coordinator 수정판(§3)을 비판한다. 과장, 근거 없는 승격, 반대로 불필요하게 버린 근거를 찾는다.
- 대안 방향을 최소 2개 제시하고(예: 분석 · 진단 중심 논문 / 구조 중심 논문 + 효율 / 외부 과제 중심), 각 방향의 근거 등급, 가장 큰 위험, 필요한 최소 추가 실험을 표로 비교한다.
- 추천 하나를 고르고, C-a(C1) · C-b(C4) · C-c(C5, C2) · C6 · C7 · T0 각각에 대해: 유지 / 수정 / 격하 / 철회, 제안 등급, 쓸 수 있는 영어 문장 1개, 쓰면 안 되는 문장 1–2개.
- SHD F − L worse(N75)와 MIT-BIH · ETTh2 F − L not shown(N58, N59), 합성 qa28 F − L +3.096(보고용, 결론 금지 N69)을 함께 고려하라. "late fusion을 기본값으로 바꾸지 않는다"는 coordinator 판단도 평가하라.
- SpikeWeave(spike Q/K routing, vision 중심; qa29 QKs는 SpikeWeave-inspired일 뿐 재현 아님)와의 차별점이 이 방향에서 어떻게 서는지 평가하라.

**C. 사용자 제안(질문 1) 검토.**
- my_draft §2.1의 지금 구조 설명이 code와 맞는지 확인한다(특히: soma가 세 site 모두에 있는지, 층 사이 신호, membrane shortcut stream, query 경로, tensor 배치 [N, B, 1, D]).
- §2.2의 모호한 점 (a)–(e)가 빠짐없고 맞는지. 특히 (a-ii)에서 "여러 층이 하나의 선형 시불변 filter로 합쳐진다"는 주장이 code상 맞는지(BN train / eval, membrane shortcut 포함) 판단한다.
- §2.4 비용 어림(parameter, syops MAC 규칙, MIT-BIH 약 4.8배, SHD 약 1.14배)을 code(energy.py, syops hook 규칙, q_once / T_h 복사)로 확인한다.
- 관련 선행 연구 위치: DH-SNN(Zheng et al. 2024; dendrite branch → soma), 층 안 τ 이질성(Perez-Nieves et al. 2021), multi-compartment / two-compartment LIF, 실수값 선형 recurrence 계열(S4D / LRU 등), SpikeWeave. 문헌 사실은 PAPER_DRAFT §1A.7 목록에 있는 것만 확정으로 쓰고, 그 밖은 "미확인"으로 표시한다.
- 이 제안이 C-b · C-c · C-a와 SNN 이야기, energy 주장에 주는 득실.
- 최소 사전 등록 실험 설계: 조건(어느 요인을 하나씩 바꾸는지: query만 바꿈 / soma 제거 / branch 발화 여부), 대조(저장 F, L, M), 과제(MIT-BIH 11 token bias 끔 5 seed, SHD 5 seed 등), 판정 규칙(기존 규칙 재사용), 예상 위험(발화 보정, 과다 발화, MAC energy).
- 사용자가 먼저 정해야 할 결정 목록과 각 선택지에 대한 너의 추천.

**D. 질문 4 사실 확인.** SHD qa30에서 F와 L의 정의를 code(layers.py late_fuse 분기, model.py neo_late_fuse, train_shd_qa30.py)와 등록문으로 확인해 아래를 짧게 적어 달라: token 1개가 무엇인지, Neocortex가 무엇을 받는지, F의 query가 무엇인지, L의 query와 state가 어디로 들어가는지(정확한 위치), F와 L이 함께 다른 요소(BN 개수, parameter 수, gradient 경로)는 무엇인지.

**E. 질문 5 확인.** log 2026-12-22 ~ 12-23 항목에서 "완료되었지만 coordinator 초안 §4 목록에 없는" 결과 · 정정 · code 수정 · 공개 사항을 찾는다(예: gpu_pool2 rc 결함, hash 오기 정정, qa24 fix1, 판정기 fail-closed 한계, linrec의 동치성 범위). linrec(`--neo_linrec 1`)가 이전 code와 수학적으로 · 수치적으로 얼마나 같은지(check_qa30_linrec.py, 등록문의 "+1 flip")도 확인한다.

**F. coordinator 초안의 오류 목록**: P1(결론을 바꾸는 오류) / P2(수정 필요) / P3(사소), 각 항목에 고칠 문장 제안.

마지막 줄에 전체 판정을 하나로: "그대로 사용" / "수정 후 사용" / "다시 작성".
