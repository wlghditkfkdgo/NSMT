# Codex 감사 BU — contribution 재정리안 감사 (read-only)

**규칙:** read-only. 어떤 파일도 만들거나 고치지 마라. `NSMT/docs/ASSESMENT.md`에 append 금지(이 폴더 밖 어떤 파일에도 쓰지 마라). 답은 한국어로, paper 용어는 영어 그대로. 근거는 `in/` 안 파일의 파일명 + 행 번호로 인용하라. 추측은 "추측"이라고 표시하라. 확인하지 못한 문헌은 "미확인"으로 표시하라.

## 배경

연구: spiking Transformer 계열 모델 F(코드 이름 `rd_pop_lif_memd`).
- Neocortex: token 순서 축 = LIF 시간 축(token당 1 step), population LIF (나)(branch τ 4 / 8 / 16 / 32 reset 없음 + soma τ 2 subtractive reset), 2층.
- Hippocampus: Spikformer(DE)식 spiking self-attention backbone, 같은 token을 T_h = 4번 반복(direct encoding).
- 결합: 마지막 Neocortex 층 soma의 reset 전 membrane → BN → attention **query**(graded); key · value = hippocampus spike. softmax 없음.
- 2026-12 accept된 SpikeWeave(`in/spikeweave.txt`)가 "sequence position당 neuron update 1회", multi-timescale dendritic memory, Q · K를 기억(soma event)에서 만드는 spike routing을 이미 발표. 우리 비교 보고서 `in/SPIKEWEAVE_COMPARISON_REPORT_KO.md`.
- 사용자 결정(2026-12-24): C7(평가 protocol)은 contribution에서 제외. "SpikeWeave와 겹쳐도 차별점이나 개선점이 조금이라도 있으면 주장할 수 있다"(`in/log_qa31_results_and_contribution_discussion_0348.md` §7.2).

## 감사 대상

1. **내 재정리안** `in/log_discussion_0443.md` §3.6 "다섯 질문을 하나로 묶은 접근": 구조를 "언제"(Neocortex: 순서 · 맥락, token당 1 step, causal state)와 "무엇"(Hippocampus: 반복 spike로 window 전체 key · value)으로 나누고 둘이 query에서만 만난다는 설명, 핵심 문장 후보 "위치 인코딩이나 mask 없이, causal membrane state query 하나로 softmax 없는 spiking attention이 token 순서를 쓰게 한다", 그리고 같은 파일 §3.5의 Codex BP 권장 영문 문장.
2. 그 뒤에 나온 결과(qa32 / E34, `in/log_qa32_results_0712.md`): SHD에서 key를 membrane에서 만든 K_m(graded) · K_ms(key LIF)가 F보다 평균이 높음(F 80.76 < K_m 82.09 < K_ms 83.53 %), 등록 cost label "supported"(F / K_m syops 0.9755×, 대부분 구조적), H2 reversed(K_ms > K_m, 두 seed 집중).
3. 현재 PAPER_DRAFT(`in/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md`) §1, §1A, §3 C1–C6, §6 수치 등록부.
4. 사용자가 방금 진행을 결정한 후속 실험(아직 등록 전; 설계는 바뀔 수 있음):
   - (A) Hippocampus 반복 T_h ∈ {1, 2}: F와 Spikformer(DE) D, MIT-BIH(11 token) + SHD, bias 끔, 5 seed (T_h = 4는 저장 행). `in/log_discussion_0443.md` §5 2번.
   - (B) SHD relative position bias 켬: D와 F, 5 seed.
   - (C-ii) SHD causal mask: D + C, F + C, 5 seed (BP 제안).
   - (C-i) 재학습 없는 진단: 저장 checkpoint에 full / lower-triangular / 연결 수를 맞춘 random mask / suffix replacement, 그리고 predecessor permutation(현재 token과 위치를 고정하고 그 앞 token 순서만 섞어 query 변화 R_q 측정).
   - (K) MIT-BIH에서 K_m / K_ms, 5 seed (qa32의 MIT-BIH 재현).
   - (S2) dendrite 2단계: soma 없이 branch가 스스로 발화 · reset하고, 층 사이로 branch spike [N, B, 4, D]가 가며, query = 마지막 층 branch 4개 membrane [N, B, 1, 4D] → Linear + BN(spike 없음). 사용자 이유 "시간 + 메모리".

## 질문

Q1. 재정리안("언제 / 무엇", query에서만 만남)이 **code와 저장 결과에 맞는가**? 맞지 않는 부분(예: SHD L > F, MIT-BIH P ≥ F, bias 켬에서 gap 소실, K_m · K_ms > F, Hippocampus 반복의 필요가 시험되지 않음)을 행 번호와 함께 들어라. "query에서만 만난다"가 K_m · K_ms 결과 뒤에도 설계 원리로 유지될 수 있는지 판정하라.

Q2. SpikeWeave와 비교해 **우리가 주장할 수 있는 차별점 · 개선점**을 다시 세워라. 각 후보마다 표로: (주장 | SpikeWeave의 해당 원문 행 | 우리 근거(N 번호 · 등록 판독) | 근거 강도 | 쓸 수 있는 문장(영문 1문장) | 쓰면 안 되는 문장). "조금이라도 차별점 · 개선점이 있으면 주장 가능"이라는 사용자 기준을 따르되, 근거가 없는 우위 주장은 막아라.

Q3. 최종 contribution 목록 권고(최대 3개 + 필요하면 분석 결과 1개). 각 항목의 등급(A 직접 근거 / B 조건부 / C 설계 기술만)과 PAPER_DRAFT의 어느 C 행을 어떻게 바꿀지(문장 단위). PAPER_DRAFT를 실제로 고치지는 마라(사용자 지시 대기).

Q4. 위 후속 실험 (A)(B)(C-ii)(C-i)(K)(S2) 각각에 대해: 어떤 결과가 나오면 어떤 contribution 문장이 강해지거나 약해지거나 철회되는지 **사전 해석표**를 써라(결과 → 문장 변화). 특히 (A)에서 F(T_h 1) ≈ F(T_h 4)인 경우와 F(T_h 4) > F(T_h 1)인 경우, (B)(C-ii)에서 D가 순서 정보를 얻어 F와의 gap이 사라지는 경우를 다뤄라. 각 실험 설계에서 해석을 흐리는 혼입 요인이 있으면 지적하라(예: T_h 1에서 hippocampus neuron 발화 기회 1회, softmax 없는 mask의 합산 항 수 변화).

Q5. 내 재정리안 · BP 문장 · PAPER_DRAFT의 현재 주장에서 **과장 · 오류**를 P1(결론을 바꿈) / P2(문장 수정 필요) / P3(사소)로 나열하라.

## 출력 형식
- 첫 줄: 판정("그대로 사용" / "수정 후 사용" / "다시 세울 것").
- 그다음 Q1–Q5 순서. 표를 써라. 마지막에 "사용자에게 물어야 할 결정" 목록(있으면).
