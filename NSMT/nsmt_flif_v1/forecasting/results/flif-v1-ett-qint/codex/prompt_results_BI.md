# Codex 결과 감사 BI — qa25 (X0 / E28) 등록 실행 결과

너는 이 프로젝트의 결과 감사자다. 결과 숫자, 판정, 그리고 내(coordinator) 읽기 초안을 독립적으로 검증해 달라. **`NSMT/docs/ASSESMENT.md`에 append 금지.** 어떤 file도 고치지 말고 읽기만 한다. 답은 한국어로 쓰고, paper 용어는 영어로 둔다. (너는 계획 감사 BC를 한 같은 역할이다. 이번에는 결과 감사다.)

## 무엇이 돌았나
- 사전 등록: `prereg_entry_qa25.md`(log 2026-12-23 02:24 항목 전문). 등록 commit 1d00b6665 = tag `exp/nsmt-flif-neo-20261223-qa25-prereg`. 판정 §5, 보고 §6, 예상 §7(정보가 주어진 후속 예상, 19 항목), 허용 문장 §8, 한계 §11.
- 실행: tag에 고정한 전용 worktree(추적 file 변경 0, dataset symlink 2개와 결과 폴더만 untracked)에서 `GPUS="3 1" bash nsmt_flif_v1/classification/scripts/qa25_qint_ett_run.sh`. 02:25:52 시작, 03:22:06 "ALL DONE", rc 0. driver 출력 `driver.out`, console log `log/`(driver.log, parity, preflight, pregate, summary, 시험 2개).
- 결과 `results/`: `rows-shard0of2.jsonl`, `rows-shard1of2.jsonl`(각 12행; F 12 + M 12), `readings.json`(판정기 `--summarize` 출력).
- code `code/`: `qint_eval_ett.py`(진단 + 판정기), `test_qint_eval_ett.py`, `check_qa25_parity.py`, driver, manifest, 재사용 module `qint_eval.py`, `causal_eval.py`(등록 tag의 file).
- 내 독립 재계산: `recompute_qa25.py` + `recompute_qa25.out`. 등록 §4–§7 text만 보고 썼다. 위치별 score 합(`fam.bump0.3.<k>.pos.<t>.s.<cond>`)과 원천별 예측 기록(`fam.bump0.3.<k>.P.<cond>`)에서 직접 합산했고, 행 수준 요약(P, pair, nc 등)은 비교에만 썼다. 판정기 per_ckpt 값 · 판정 · near-threshold 표시 · 칸 / dataset / 합산 label과 **불일치 0**. M 12개 뒤 변화 정확히 0.

## 판정기 출력 요약 (F, A = 0.3)
| | ETTh1 (6) | ETTm1 (6) | 합산 (12, 보고) |
|---|---|---|---|
| Q1 | shown (6 / 6; cen 6, rev 6, top1 6) | shown (6 / 6) | 각 dataset shown |
| Q2 | **mixed (5 / 6)** | shown (6 / 6) | 11 / 12 |
| Q2r | **mixed (4 / 6)** | shown (6 / 6) | 10 / 12 |
| Q3 | mixed (+4 / −2) | mixed (3 / 3) | mixed |
| Q5aux | more reversals (5 / 6, 평균 +0.00092) | more reversals (6 / 6, +0.00135) | more (11 / 12) |
| Q3p | nc MSE lower than rand mean (0 / 6 양수) | mixed (2 / 4) | lower (10 / 12 음수) |
- ETTh1 Q2 실패 checkpoint: H96 seed 42 (nc dz_rel 0.00827 < 0.01; robust flip 3,174). Q2r 실패: H96 seed 42 (0.00630), H720 seed 2026 (0.00973, near).
- near-threshold: Q2r dz_rel 4개(ETTh1 H96 s7 0.01007, s2026 0.01071, H720 s7 0.01079, s2026 0.00973). Q2 dz_rel 표시 0개.

## 내 읽기 초안 (감사 대상)
**0. 먼저 나쁜 결과 / 틀린 예상**
- ETTh1에서는 예측 도달(Q2)이 등록 기준(6 / 6)을 채우지 못했다(5 / 6, mixed). 그래서 §8.1에 따라 ETTh1은 attention score 수준(Q1) 문장만 쓴다. "in forecasting (ETTh1, ETTm1)"으로 예측 도달 문장을 넓히는 조건(두 dataset 모두 Q1 · Q2 shown)은 실패했다. 예측 도달 문장은 ETTm1로 한정한다.
- Q2r(상대 score 부분만 주입)도 ETTh1에서 4 / 6 mixed다.
- Q3(오차 방향)은 두 dataset 모두 mixed다. 오차 방향 문장은 쓰지 않는다.
- 예상 채점(§7 규칙): E1 2 / 2, E2 1 / 2(ETTh1 shown 예상 틀림), E3 0 / 1(Q2 dz_rel near 표시 0개; 표시는 Q2r에서 4개), E4 2 / 2, E5 2 / 2, E6 2 / 2, E7 1 / 2(ETTh1 mixed 예상, 실제 lower), E8 2 / 2(ETTh1 5 / 6, ETTm1 6 / 6), E9 1 / 1(5 / 6), E10 1 / 1(5 / 6), E11 1 / 1(6 / 6), E12 0 / 1(7 / 12, 기준 8). **합계 15 / 19.** 예상은 저장 raw 값과 qa19를 본 뒤의 후속 예상이다(§0.4).

**1. 쓸 수 있는 문장(§8 표에서 해당 칸)**
- 두 dataset Q1: "In the trained ETTh1 and ETTm1 forecasters meeting the preregistered criteria, perturbing an earlier normalized input segment in the Neocortex input changed pairwise attention-score differences and key rankings at later patches while preserving each query's per-head norm, with keys, values and the window-normalization statistics fixed."
- ETTm1만: Q2 문장 + Q2r 문장(분리 주입 효과; 몫 · 매개 아님).
- ETTh1: 예측 도달은 통과 수만(Q2 5 / 6, Q2r 4 / 6).
- MIT-BIH(N64)와 합친 문장: score 수준은 "in heartbeat classification and in forecasting (ETTh1, ETTm1)"; 예측 도달은 "in heartbeat classification and ETTm1 forecasting".
- Q5aux: 두 dataset "more reversals than matched-angle random rotations".
- Q3p: ETTh1 "In at least five of six ETTh1 checkpoints, the mean MSE with the norm-controlled queries was lower than the mean over three matched-angle random rotations." ETTm1는 쓰지 않음.
- Q5aux와 Q3p를 "같은 window에서 함께"로 쓰지 않는다(§8.2). 쓰지 않는 문장 §8.3 전부.

**2. contribution에 주는 함의(결정은 사용자; 근거만)**
- N64(접근 경로) 근거가 MIT-BIH 하나에서 ETT 두 dataset의 score 수준으로 넓어진다. 예측 도달은 MIT-BIH + ETTm1.
- flat head 구조(§4.6) 때문에 예측 도달은 선택을 뜻하지 않는다. 정확도 효용 · 기억 이익과 무관하다.

## 확인해 달라
A. 숫자: rows에서 Q1–Q3p 값과 label, near-threshold, Q4 비, E8–E12를 직접 다시 계산해 판정기와 내 재계산과 대조하라. 특히 (i) Q1 cen이 위치 · 원천 합산 cen_sum / cen_n인지, (ii) Q2 dz_rel이 원천 5개 평균인지, (iii) D_rev의 뒤집힘률이 rev(robust 아님) / pairs이고 rand가 draw 3개 합산인지, (iv) Q3p가 원천 5개 같은 무게 평균인지, (v) E12의 위치 번호 매김(head_lag k = 4 목록의 첫 항목 = 위치 5)이 맞는지.
B. 규칙 준수: 판정기가 §4.5 18개 점검과 §5 규칙을 code에서 실제로 하는가. 등록 뒤 바뀐 것이 있는가. driver가 shard 실패를 어떻게 잡는가. parity가 exact 10 / 10였다는 log를 확인하라.
C. 내 읽기 0–2: 과잉 주장, 빠진 단서, 틀린 숫자, 틀린 예측 채점(E3의 뜻: "Q2 dz_rel 표시가 1개 checkpoint 이상, ETTh1만 1개"; E7 채점; E12 공동 최대 규칙). ETTh1 Q2 5 / 6를 "거의 통과"처럼 쓰면 안 되는지.
D. Q3p ETTh1 "lower" 문장에 붙일 단서(크기 −1.6e−4, 고정 subset, rand가 같은 각도 무작위 회전이라는 점, 효용 아님). Q5aux "more reversals"의 크기(뒤집힘률 차 약 0.001)와 뜻.
E. paper에 쓸 수 있는 문장(한국어 + English 한 줄씩)과 쓰면 안 되는 문장. N64 등급이나 C1 / C4 문장을 바꿀 근거가 되는가.
F. 감사 범위 한계: checkpoint와 data는 네 환경에서 못 볼 수 있다(main checkout · /data · wt-nsmt-ordctl). 판정기의 base 재계산 대조(§4.5-18)는 code 경로로만 확인해 달라.
G. 그 밖에 결과 기록 전에 고쳐야 할 것.

출력 형식: 판정("그대로 사용" / "수정 후 사용" / "사용 불가"), 그다음 P1 / P2 / P3 목록(각 항목에 근거 file:line 또는 숫자), 마지막에 A–G 요약.
