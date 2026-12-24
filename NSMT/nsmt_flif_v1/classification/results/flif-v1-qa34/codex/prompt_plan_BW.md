# Codex 감사 BW — qa34 / C-i 사전 등록 계획 감사 (read-only)

**규칙:** read-only. 어떤 파일도 만들거나 고치지 마라. `NSMT/docs/ASSESMENT.md`에 append 금지(이 폴더 밖 어떤 파일에도 쓰지 마라). GPU 작업이나 학습 · 평가를 실행하지 마라. 답은 한국어로, paper 용어는 영어 그대로. 근거는 `in/` 안 파일의 파일명 + 행 번호로 인용하라. 추측은 "추측"이라고 표시하라. 확인하지 못한 것은 "미확인"이라고 표시하라.

## 배경

- 모델 F(`rd_pop_lif_memd`):
  - Neocortex(population LIF, token당 1 step)의 마지막 층 soma reset 전 membrane → `q_bn` → attention query(graded).
  - key · value = hippocampus spike(같은 token을 T_h = 4번 반복).
  - attention block 하나, softmax 없음.
- 모델 D(`spkall_lif`, Spikformer(DE)): query도 spike(`q_lif`).
- 둘 다 relative position bias 끔(`ssa_pe 0`), hippocampus position embedding 없음.
- 사용자가 Codex BP(`in/out_BP.md` 520–575행 A3-b, 1012–1094행 우선순위 1)의 **C-i**(재학습 0, 저장 checkpoint에 대한 평가 시점 개입)를 승인했다. 설계 기록은 `in/log_discussion_0443.md` §4.
- 이번 감사 대상은 그 사전 등록 package다. 아직 등록(commit · tag) 전이고, 본 평가는 돌리지 않았다. smoke(seed 42, 2 batch)만 돌렸다(`in/smoke/*.json`).

## 감사 대상 파일

- `in/causal_diag_qa34.py`: 평가.
  - instance hook / override로 `ssa._band`를 조건 mask로, `body._tokens_mc`를 token 교체 · 재배열로 바꾼다.
  - gate가 하나라도 실패하면 행을 쓰지 않는다.
- `in/summarize_qa34.py`: 판정(fail-closed, 표준 library만).
- `in/test_summarize_qa34.py`: 합성 행 test(현재 57 PASS / 0 FAIL).
- `in/qa34_driver.sh`: driver. 가짜 python dry check로 통과 · STOP 경로를 확인했다.
- `in/predictions_qa34.md`: 사전 예상(10:58:24, code 작성 전).
- `in/ckpt_sha_precheck.json`: checkpoint sha256과 출처.
- `in/qa34_prereg_entry_draft.md`: 등록 항목 초안. 설계 · 규칙 · gate · 한계 · 공개.
- 참고 code:
  - `in/layers.py`: `SSA_rel_scl` 137행~, `_band` 230행, forward 238–390행.
  - `in/model.py`: `_tokens_mc` 1736행, MIT-BIH patch · stride 695–725행.
  - `in/order_eval_rand.py`(`build`), `in/cvp_eval.py`(`test_arrays`), `in/causal_eval.py`(backend).
  - `in/train_shd_qa30.py`(`load_selected`), `in/rhythm_data.py`, `in/rhythm_eval.py`.
  - `in/summarize_qa16.py`(`load_stored`, STORED).

## 질문

Q1. **설계 타당성.** 각 조건과 측정값이 초안 §1 · §4가 말하는 것을 실제로 재는가?
- full / causal / matched random mask(row i = 자기 + 임의 i개, 3번 뽑아 task 안에서 공유).
- suffix replacement(cut c 이후 donor token, full · causal).
- predecessor permutation(0 … d−1 derangement, full) + 보고용 adjacent swap.
- R_q · R_q_other 정의(F: `q_bn` 출력, D: query spike T_h × C).
- 미래 score 비중(|A| 합의 비), 미래 current 비중(Z_full − Z_causal 분해).

빠진 대조, 혼입, 잘못된 기준값을 지적하라. 다음 문제도 다뤄라.
- SHD 끝 무음 bin과 MIT-BIH beat 끝 zero padding이 suffix · permutation 해석에 주는 영향.
- overlapping patch(MIT-BIH patch 32 / stride 16)에서 token 단위 개입이 갖는 의미.
- mean pooling head 때문에 D의 perm prediction이 불변이라는 점.
- random mask 3개로 충분한가.
- BP가 권한 "prefix까지의 중간 출력 또는 prefix logit" 비교를 내가 prefix attention current · spike로 대신한 것이 충분한가.

Q2. **구현 정확성.** `causal_diag_qa34.py`가 의도대로 동작하는가? 특히 다음을 확인하라.
- hook이 잡는 tensor의 shape와 의미: F `q_bn` 출력의 transpose, D `q_lif`, k_lif / v_lif, `attn_lif` pre / post, `data_block[0]` 출력.
- F에서 `q_bn`이 forward당 한 번만 불리는가.
- `_band` override가 bias 없는 경로에서 정확히 score에 곱해지는가.
- `_tokens_mc` override가 MIT-BIH(`OR.build`)와 SHD(`load_selected`) 모델 양쪽의 forward에서 실제로 쓰이는가.
- donor x의 차원 처리.
- token 축 index(hippocampus dim 2, Neocortex dim 0).
- perm에서 k / v 재배열 gate의 index 방향.
- R_q의 위치 index(F `[:, dd]`, D `[:, :, dd]`).
- 미래 current 분해가 `attn_lif` 입력에서 정확한가.
- 지표 계산이 저장 run과 같은 방식인가(MIT-BIH torcheval macro-F1, SHD `rhythm_eval.metrics`).
- SHD 재현 gate(`test_probs.npz`).
- state hash.
- 등록 확인(`require_registered`): classification 폴더의 .py / .sh만 본다. driver의 clean()이 nsmt_flif_v1 · scripts 전체를 본다.

Q3. **gate · judge · 규칙.**
- gate 집합이 충분한가(빠진 것, 너무 느슨한 허용 오차: TOL_PREFIX 1e-5 · (1 + max|Z|), TOL_DINV 1e-5, SHD 확률 1e-6).
- `summarize_qa34.py`의 fail-closed 검사에 구멍이 있는가(예: 행 안의 field가 몰래 바뀌는 경우, 다른 task의 mask, gate가 빠진 행).
- 5-seed 규칙(|평균| ≥ 0.5 %p, 4 / 5), J1 / J2 / 칸 label 표, J4(5 / 5에서 v_s ≥ 0.05)가 BP 해석표와 맞는가.
- J4 임계 0.05가 의미 있는가. 구조상 거의 확실하고 smoke에서도 0.14–2.8이라 위험이 낮은 예상이다(초안 §10). R_q_other 대비 상대 기준이 필요한가.
- P1–P7 채점 code가 예상 원문과 맞는가.

Q4. **해석 · 문장.**
- 초안 §7의 허용 / 금지 문장과 §12 한계에 과장 · 누락이 있는가.
- J1 drop(분포 이동과 미래 정보 사용의 구분 불가), J2 not shown(연결 수 효과), J4 shown(task 기여 아님)을 각각 어떻게 써야 하는가.
- F − D 비교를 어디까지 말할 수 있는가.

Q5. **driver · 재현성.**
- `qa34_driver.sh`의 fail-closed 경로에 구멍이 있는가.
- 자원 점검, lock, 큐 검증, rc 집계, 행 파일 집합, rows.sha256 재확인, HEAD · clean 재확인.
- 같은 checkpoint를 두 worker가 동시에 돌 가능성.
- 등록 commit의 부모가 e6169f471이 아닐 때(qa33 등록이 먼저 들어가 model code가 바뀐 경우) 필요한 추가 점검.

## 출력 형식
- 첫 줄: 판정("승인" / "수정 후 승인" / "다시 설계").
- 그다음 지적 목록. 각 항목마다 다음을 적어라.
  - 등급 P1(설계 · 결론을 바꿈) / P2(등록 전에 고쳐야 함) / P3(사소).
  - 파일:행.
  - 문제.
  - 구체적 수정안(code 수준이면 바꿀 행과 내용).
- 마지막에 "등록 전에 반드시 고칠 것" 목록을 짧게.
