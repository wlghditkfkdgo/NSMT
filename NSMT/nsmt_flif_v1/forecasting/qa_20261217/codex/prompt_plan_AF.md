# Codex 계획 감사 AF — qa19 사전 등록 (학습 없음): 저장 MIT-BIH checkpoint 20개의 K/V 고정 · query 크기 통제 개입 진단

너는 이 저장소의 독립 감사자다. 읽기 전용으로 일한다. 어떤 파일도 고치지 않는다. 특히 `NSMT/docs/ASSESMENT.md`에 append 금지, 다른 docs도 수정 금지.

## 읽을 것
1. 사전 등록 초안: `/dev/shm/claude_scratch_29521dc8/qa19/entry_prereg.md` (아직 log에 붙이지 않음)
2. 진단 code: `NSMT/nsmt_flif_v1/classification/qint_eval.py` (이 worktree), 시험 `test_qint_eval.py`, driver `scripts/qa19_qint_run.sh`
3. 재사용하는 code: `causal_eval.py`(intervene, tokens, tok_check, pred_metrics, walk_finite, loads_strict), `cvp_eval.py`(test_arrays, evaluate, train_sample, donors), `order_eval_rand.py`(build), model 경로 `model.py`(forward, hippo_blocks, block forward의 use_xattn 분기, neo_forward 기억 없음 분기), `layers.py` `SSA_rel_scl.forward`(q_direct 경로, relative bias, attn_lif)
4. 배경: `docs/MODI_PROJECT_LOG.md`의 2026-12-13 17:00 / 17:55 항목(causal_eval, N48 K1–K3), 2026-12-15 20:46 / 22:35 항목(qa16 저장 행, 기억 없음 단서), 2026-12-17 01:24 항목. 감사 AA `/home/yschoi/codex_audit_qa16_20261215/AA/out_contrib_AA.md` §3 ②(빈 고리 1–3, 기전 실험 C 보완)와 AE `/home/yschoi/codex_audit_qa16_20261215/AE/out_review_AE.md` P1-4.

## 확인해 줄 것 (우선순위 순)
A. **측정이 질문에 답하는가.** Q1(크기 통제한 뒤 상대 가중 변화), Q2(예측 도달), Q3(정답 margin 방향)가 AA의 빈 고리 1–2와 AE P1-4의 요구(head별 query norm 복원, K/V · BN · 현재 patch 고정, 동점 · zero-norm 규칙, reversal 없음이 상대 가중 변화를 부정하지 않음)를 충족하는가. norm control을 q_bn 뒤 head별 query에 거는 것이 맞는가. bias가 있을 때 크기만으로 순위가 뒤집히는 문제를 nc가 제대로 제거하는가.
B. **code 정확성.** score 재구성(γ, head 분할 순서, bias 방향 B[h, i, j] = table[j − i + N − 1, h], T_h step), Z 재구성 gate, hook(q_bn 출력 교체가 bit 단위로 같은 forward를 만드는지; k_lif / v_lif / attn_lif hook), NeoTok이 M의 neo_memoryless를 건드리지 않는지, K/V 고정 확인, causality 확인, 뒤집힘 · 새 동점 · 1위 변화 계산, rand 회전, other 기준, pred_metrics 사용, check_row와 load의 fail-closed 여부(빠진 key, 중복 JSON key, eval sha, M의 정확한 0).
C. **판정 규칙과 문턱.** 0.01 문턱이 의미 있는가(존재 확인 최소 기준으로 적었는지), 5 / 5 규칙, Q3 4 / 5, near-threshold 표시. 판정이 사실상 자동 통과라면 지적하고 더 정보가 있는 보조 판정(예: rand 대비, other 대비)을 등록할지 권고.
D. **해석 범위.** 8절의 허용 / 금지 문장, 9절 한계가 충분한가. Q3가 "교란에서 멀어지면 margin이 줄어드는" 일반 현상과 구별되는가. M을 점검으로만 쓰는 판단이 맞는가. "lag 22 / 44 / 69" 오류의 정정이 맞는가.
E. **시험.** test_qint_eval.py가 판정기 상수를 복사하지 않고 독립 기대값을 쓰는가, 빠진 경우(fail-closed 경로)가 있는가.
F. 그 밖에 사전 등록 전에 고쳐야 할 것.

## 출력 형식 (한국어)
- 첫 줄: 판정 "승인" / "고친 뒤 승인" / "다시 설계 필요".
- 지적은 P1(등록 전 반드시), P2(등록 전 권고), P3(사소)로 나누고, 각 지적에 근거(파일:행), 실패 시나리오, 구체적 수정안을 쓴다.
- 마지막에 "등록 문서에 바로 넣을 수 있는 수정 문장" 목록.
