# Codex 감사 AE — 기여별 데이터셋 재조사 보고서(수정판) 재검수 (읽기 전용)

너는 독립 감사자다. 읽기 전용으로 일한다. 파일을 만들거나 고치지 말고, `NSMT/docs/ASSESMENT.md`에 append 금지, 모델 학습 금지. 웹 원문은 열어도 되지만 HTTP 403 · bot check · login을 우회하지 마라(user-agent 위장 금지). 열지 못한 원문은 "확인 못 함"으로 적어라.

## 배경
- 사용자 요청(12-16 14:55) 2번: 사용자가 정한 Introduction 흐름(token-wise neuronal state update → 순서 · 축적 → multi-timescale population LIF → membrane-guided spiking attention)에 맞춰 contribution을 감사 에이전트와 정리하라. contribution은 분명한 novelty가 있어야 하고, 에디터 · 리뷰어가 논리적 허점 없이 납득할 수 있는 매력적인 주장이어야 한다. SNN과 시계열 학계에 어떤 새 기여를 할 수 있는지부터 정리하라. 그 contribution을 가장 필요로 하는 dataset과 task를 학술 DB에서 탐색하고 감사 에이전트의 검수를 받아라.
- 사용자 추가 지침(12-17): **contribution이 항상 first일 필요는 없다.** 선행 연구가 있어도 그보다 발전 · 개선된 요소가 미세하게라도 있으면, 그 부분을 강조하고 스토리텔링하고 논리적으로 엮어 contribution으로 삼을 수 있다.
- 1차 보고서 `NSMT/reports/기여별 필요 데이터셋 전수 탐색.md`는 감사 AB(`/home/yschoi/codex_audit_qa16_20261215/AB/out_review_AB.md`)에서 "다시 조사 필요"(P1 12 · P2 5 · P3 2)를 받았다. contribution 논의 원본은 감사 AA(`/home/yschoi/codex_audit_qa16_20261215/AA/out_contrib_AA.md`)다.
- 재조사 노트 3개(`NSMT/research_notes/기여별 데이터셋 감사 반영 재조사/`: `prior_art_novelty_controls.md`, `cue_conditioned_selection_tasks.md`, `accumulation_timescale_rescoring.md`, 그리고 `scripts_accumulation_timescale/`)를 바탕으로 수정판 `NSMT/reports/기여별 데이터셋 감사 반영 재조사.md`를 썼다.
- 내가(조정자) 원문으로 직접 확인한 것: Kirchgässner 2024 학위논문 Table 6.2(118.33 / 26.38 / 23.45)와 Fig. 6.12(span 1–10, OLS 2 · Ridge 3); SeqSNN Fig. 4(c,d) β sweep(METR-LA · Solar); Adv. Sci. 2026 PMC13502350(homogeneous / heterogeneous adaptation, EPHNOGRAM 무작위 분할, SHD); TS-Haystack v6(공개 code, Sleep · LTAF 실제 신호); SEDformer §4.3.1(Q/K/V = 입력 projection → EA-LIF, 별도 경로의 membrane이 아님); CAP 진단 수치 재현; memory survey · EBES · SpikeLite 인용문. 내가 확인하지 못한 것: SpikeWeave 본문(OpenReview PDF 403), LNCS "Membrane-Augmented Self-attention SNNs for ECG Classification", Sci. Sin. Inf. "Spiking transformer with membrane spatio-temporal attention".
- 우리 실험의 경계(맥락): MIT-BIH에서 direct membrane query − late additive fusion F − L +0.044 / −0.107 %p(not shown), memoryless + 학습 위치 P가 F보다 평균이 높음(F − P −0.252 / −0.270), ETTh2 bounded-attention history utility 실패, analog EMA-query 대조와 matched homogeneous-τ 대조는 아직 없음(`docs/MODI_PROJECT_LOG.md` 2026-12-15 22:35, 2026-12-16 03:45 항목).

## 해 달라는 것
1. AB의 P1 12건이 수정판에서 각각 해결됐는지, 아니면 미해결로 명시됐는지 표로 판정하라(해결 / 부분 / 미해결 / 새 오류).
2. contribution 문장(C-a, C-b, C-c, 전체 연결, 평가 protocol)을 사용자 지침(작은 개선도 기여, 스토리텔링, 논리적 연결)에 비추어 검토하라.
   - 각 기여의 "가장 가까운 선행 연구 → 우리가 더하거나 개선한 것 → 그 차이가 왜 중요한가 → 지금 근거 → 필요한 근거"가 원문과 맞는지.
   - 리뷰어가 공격할 논리적 허점(과대 주장, 정의 모호, 실험 근거와 문장의 불일치, 선행 연구 누락)이 있는지.
   - 더 매력적이면서 방어 가능한 대안 문장이 있으면 영어로 제안하라.
3. 선행 연구 위협(SpikeWeave, 두 2026 membrane-attention 논문, Mega, SEDformer, TIM, DH-SNN, PMSN, SpikeLite, SpikeGPT 등)을 가능한 범위에서 원문으로 다시 확인하라. 특히 SpikeWeave가 C-c(별도 경로의 pre-reset membrane을 projection 없이 query로)나 C-b(고정 multi-decay → 하나의 resetting soma)와 겹치는지.
4. 점수표가 AA rubric의 근거 상한(E3 100 % · E2 75 % · E1 40 %)과 M1–M10 상태 규칙을 지켰는지 표본 점검하라(기여별 상위 후보 최소 2개씩). 기여별 1순위 dataset 권고와 가장 값싼 반증 진단이 타당한지 판정하라.
5. 탐색 범위 서술(scoping review, 실패한 DB, 한 번의 user-agent 위장 요청 공개)이 정직한지 확인하라.
6. 사용자 요청 2번에 대한 최종 답으로 이 보고서를 써도 되는지 판정하라.

## 출력 형식
- 맨 위에 종합 판정: "그대로 사용" / "고친 뒤 사용" / "다시 조사 필요".
- P1(반드시 고침) / P2(고치는 것이 좋음) / P3(표현) 목록. 각 항목에 근거(파일과 줄, 원문 URL과 절 · 표), 고칠 방법.
- 확인한 것과 확인하지 못한 것을 따로 적어라.
- 한국어로 쓰되 paper 용어는 영어로 둔다.
