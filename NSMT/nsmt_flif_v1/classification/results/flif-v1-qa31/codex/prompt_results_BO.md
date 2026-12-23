# Codex 결과 감사 BO — qa31 (E33, dendrite 제안 1단계: query readout Q0 / Q1 / Q2) 등록 실행 결과

너는 이 프로젝트의 결과 감사자다. 결과 숫자, 판정, 그리고 내(coordinator) 읽기 초안을 독립적으로 검증해 달라. **`NSMT/docs/ASSESMENT.md`에 append 금지.** 어떤 file도 고치지 말고 읽기만 한다. 답은 한국어로 쓰고, paper 용어는 영어로 둔다. (너는 계획 감사 BN과 같은 역할이다. BN 출력은 `/home/yschoi/codex_audit_qa16_20261215/BN/out_plan_BN.md`. 이번에는 결과 감사다.)

## 무엇이 돌았나
- 사전 등록: `prereg_entry_qa31.md`(log 2026-12-24 01:05 항목 전문; 목적 §1, 조건 §4, 판정 §5, energy §6, 허용 · 금지 §7, 예상 §8, 점검 §9, 공개 §10, 한계 §12, BN 처리 §14). 등록 tag `exp/nsmt-flif-neo-20261224-qa31-prereg` = a35181d8b(기준 8a95ef8fe).
- 실행: tag에 고정한 worktree `wt-qa31run`(HEAD `code/run_worktree_HEAD.txt`, 추적 file 상태 `code/run_worktree_status.txt` = 빈 file)에서 `qa31_driver.sh` slot 20개(GPU 0–3 × 5). stage 1 gate(MIT-BIH F seed 42 30 epoch 재현, SHD F seed 42 1 epoch) 01:09:50–01:20:14 PASS → stage 2 등록 30 run 01:20:17–03:25:22, RESULT 15 / 15 + 15 / 15 → weight 목록 80 file → judge 3개 rc 0 03:25:31. pool log `log/flif-v1-qa31-pool.log`(START 32, DONE(rc=0) 32), stage log `log/flif-v1-qa31-stage{1,2}.log`, job 목록 `results/flif-v1-qa31-jobs-s*.txt`.
- 원자료 `raw/`: 새 행(MIT-BIH qa31t 15, MIT-BIH repro 1, SHD qa31 15, SHD gate 1)과 판정에 쓰인 저장 행(MIT-BIH `flif-v1-mitbih-rd`(F seed 42 / 7 / 2026, sha ebcf18399), `qa15t`(F seed 123 / 1024, sha 6de61f99b), `qa16t`(L, sha f96bcf639), `qa29t`(Qs, sha f3b081f37); SHD `flif-v1-shd-qa30`(F / L / D, sha 72a795f44)).
- 판정기 출력 `results/`: MIT-BIH `flif-v1-qa31-mitbih/{summary.md, decision.json}`, SHD `flif-v1-shd-qa31/{summary.md, decision.json, manifest.json}`, 공동 `flif-v1-qa31/{summary.md, direction.json}`, weight 목록 `flif-v1-qa31-weights.sha256`.
- 실행 폴더 text 산출물 `runs/<suite>__<cond>_seed<s>/`: logargs, best_log_0.csv, final+result.csv, confusion_matrix, neuron_energy, model+info; SHD는 diag.csv, attn_ops.csv, speaker_result.csv, best_epoch.txt도. `artifact_sha256.txt`(config.pt · best+model.pt · SHD checkpoint.pth · test_probs.npz). 원본 폴더는 `run_dir.txt`(읽기만; checkpoint와 npz는 복사하지 않았다).
- code `code/`: 새 qa31 file(경로 `/` → `_`), 공유 training file의 `git diff 8a95ef8fe a35181d8b`(`shared_diff_*.diff`, `diffstat_*.txt`).
- 내 독립 재계산 `recompute/recompute_qa31.py` + `recompute_out.{json,txt}`: 등록 text(§5)를 보고 썼다. **공개: 쓰는 동안 판정기의 규칙 · 반올림 함수를 field 배치 확인용으로 읽었다(script 머리말에 적음).** 자체 parser와 행 선택으로 raw 행에서 G1–G4, 보고 전용 비교, MIT-BIH 4-corner 반올림, SHD 정확 count와 energy 반자리 bar 보류, SHD Q2 활성(diag.csv), 공동 label을 계산했다. 판정기 json 비교 `recompute/compare_qa31.py` + `compare_out.txt`는 json 구조를 본 뒤에 썼다. **381개 값 불일치 0.**

## 판정기 출력 요약
**MIT-BIH** (11 token, bias 끔, macro-F1 %p, seed 42 / 7 / 2026 / 123 / 1024):
| 비교 | seed별 | 평균 | + / − | 판정 | energy A / B | bar A | bar B | 판독 |
|---|---|---|---|---|---|---|---|---|
| G1 Q1 − Q0 | +0.0070 / −0.0717 / +0.2392 / +0.3213 / +0.5347 | +0.2061 | 4 / 1 | no clear difference | 2.459× | below | below | not shown |
| G2 Q1 − Q2 | +0.1459 / +0.0390 / −0.0197 / +0.1156 / +0.4062 | +0.1374 | 4 / 1 | no clear difference | 1.0015× | pass | below | bar only |
| G3 Q1 − F | −0.5555 / −0.3807 / −0.2020 / −0.2710 / +0.8097 | −0.1199 | 1 / 4 | no clear difference | 4.793× | below | pass | reverse bar only |
| G4 Q0 − F | −0.5625 / −0.3090 / −0.4412 / −0.5923 / +0.2750 | −0.3260 | 1 / 4 | no clear difference | 1.949× | below | pass | reverse bar only |
- 보고만: Q2 − F −0.2573(1 / 4, 4.786×), Q1 − L −0.0757(3 / 2, 4.816×), Q2 − Qs −0.0053(3 / 2, 4.263×). 반올림 경계 없음.
- cell 평균: F 91.592(7.850 µJ), Q0 91.266(15.300), Q1 91.472(37.628), Q2 91.335(37.572), Qs 91.340(8.814), L 91.548(7.814). rho_neo F 0.0852, Q0 0.0527, Q1 0.0480, Q2 0.0506.

**SHD** (100 bin, bias 끔, 공식 test accuracy %p, 화자 9 validation으로 checkpoint 선택):
| 비교 | seed별 | 평균 | + / − | 판정 | energy A / B | bar A | bar B | 판독 |
|---|---|---|---|---|---|---|---|---|
| G1 Q1 − Q0 | +2.74 / −0.84 / +0.35 / −2.12 / −0.13 | +0.000 (정확히 0) | 2 / 3 | no clear difference | 1.100× | below | below | not shown |
| G2 Q1 − Q2 | +0.35 / −1.68 / −0.44 / −2.87 / −1.06 | −1.140 | 1 / 4 | worse | 0.999× | below | pass | reversed |
| G3 Q1 − F | −0.97 / −0.75 / −0.80 / +4.73 / +7.42 | +1.926 | 2 / 3 | no clear difference | 1.138× | pass | below | bar only |
| G4 Q0 − F | −3.71 / +0.09 / −1.15 / +6.85 / +7.55 | +1.926 | 3 / 2 | no clear difference | 1.035× | pass | below | bar only |
- Q2 query 발화(평가 epoch, validation 256개): 12.44 / 13.83 / 15.02 / 15.79 / 15.42 % → 경고 없음.
- 보고만: Q2 − F +3.065(3 / 2), Q1 − L −0.989(1 / 4), Q1 − D +9.337(5 / 0); macro-F1 G2 −1.270(1 / 4) 등.
- cell 평균 acc: F 80.76(seed별 83.66 / 83.61 / 84.58 / 77.03 / 74.91; 선택 epoch 42 / 32 / 38 / 19 / 13), L 83.67, D 73.35, Q0 82.69, Q1 82.69, Q2 83.83. syn energy F 216.3, Q0 223.8, Q1 246.2, Q2 246.4 µJ.

**공동 2단계 방향 label:** not shown(두 과제 G1 모두 not shown).

## 내 읽기 초안 (감사 대상)
**0. 먼저 나쁜 결과 / 틀린 예상**
- **2단계 방향 label은 not shown이다.** query를 마지막 층 branch 4개 state에서 읽어도(Q1) soma membrane에서 같은 방식으로 읽은 것(Q0)과 정확도 차이가 확인되지 않았다: MIT-BIH +0.21 %p(4 / 1), SHD +0.00 %p(정확히 0, 2 / 3). 사용자 사양 2단계((가) + spike 없는 query)는 1단계 정확도 근거가 없는 구조 탐색이 된다. 실행은 사용자가 정한다.
- **SHD에서 G2는 reversed다.** soma를 둔 1단계에서 같은 branch readout에 query LIF를 더한 Q2가 graded Q1보다 뚜렷하게 높았다(Q1 − Q2 −1.14 %p, 4 / 5 seed에서 Q2가 높음; macro-F1 −1.27, 보고만). 사용자의 2단계 선택 "query에 spike 넣지 않음"과 반대 방향의 1단계 관측이다. 등록에 따라 2단계(soma 없음)의 spike 비용 · 이득으로 외삽하지 않는다. MIT-BIH G2는 +0.14(4 / 1) no clear difference, bar A만 통과, Q2 활성 미확인.
- **예상(smoke 관측 후, blind 아님): 7 / 12.** MIT-BIH 5 / 5(G1–G4 no clear difference, bar A 실패) 맞음. SHD는 G4 no clear difference와 Q2 활성 경고 없음만 맞았다. 틀린 것: SHD G1 better 예상 → no clear difference(평균 0), G2 no clear 예상 → worse, G3 better 예상 → no clear difference, G1 bar A 통과 예상 → below, 방향 label supported 예상 → not shown. "100 bin에서 느린 branch가 다른 정보를 담는다"는 내 근거는 정확도로 나타나지 않았다.
- **MIT-BIH에서 새 readout 셋 모두 평균이 F보다 낮다**(Q0 −0.33, Q1 −0.12, Q2 −0.26; 4 / 5 seed에서 F가 높음). 모두 no clear difference이고, G3 / G4는 F 쪽 bar B만 통과한다. 학습 projection을 더한 query는 MIT-BIH에서 정확도를 올리지 못했고 energy 추정은 Q0 1.95×, Q1 4.79×다(실수 membrane을 읽는 MAC).
- **SHD G3 / G4의 bar only(+1.93)는 F의 낮은 두 seed(123: 77.03, 1024: 74.91)에서 나온다.** seed 42 / 7 / 2026에서는 Q1이 F보다 낮다(−0.97 / −0.75 / −0.80). G1 평균이 정확히 0이라 G3와 G4 평균이 같다. 새 readout의 seed 간 폭(Q1 81.76–83.79, Q2 82.33–84.63)이 F(74.91–84.58)보다 좁다(기술만; 원인은 판정하지 않음).
- 보고 전용: SHD Q1 − L −0.99(1 / 4), Q2 − F +3.07(3 / 2), Q1 − D +9.34(5 / 0). 판정을 붙이지 않는다.

**1. 쓸 수 있는 문장 (§7 허용)**
- KR G1: "MIT-BIH(11 token)와 SHD(10 ms bin 100개)에서(상대 위치 bias 끔, 5 seed, 각 구성 재학습), query를 마지막 층 branch 4개 state에서 학습 projection + BN으로 읽은 모델과 soma membrane에서 같은 방식으로 읽은 모델의 정확도 차이는 확인되지 않았다(MIT-BIH +0.21 %p, SHD +0.00 %p; 동등성이 아님). 두 구성은 입력 정보, projection 용량, 마지막 soma 경로의 사용이 함께 다르다."
- KR G2: "soma를 둔 1단계 구성의 SHD에서, 같은 branch readout에 query LIF를 더한 모델이 graded query 모델보다 뚜렷하게 높았다(−1.14 %p, 4 / 5 seed; query 발화 12–16 %). MIT-BIH에서는 차이가 확인되지 않았다(+0.14 %p; Q2 query 활성 미확인)."
- KR G3 / G4: "두 과제 모두 Q1, Q0와 기준 F의 정확도 차이는 확인되지 않았다(MIT-BIH −0.12 / −0.33 %p, SHD +1.93 / +1.93 %p). SHD 평균 차이는 F의 두 seed가 낮은 데서 나온다."
- EN G1: "On MIT-BIH (11 tokens) and SHD (100 bins of 10 ms), with the relative position bias off and each configuration retrained over five seeds, reading the query from the four branch states of the last Neocortex layer through a learned projection and BN did not show an accuracy difference from reading the soma membrane in the same way (+0.21 and +0.00 percentage points; not an equivalence). The two configurations differ together in input information, projection capacity and the use of the last soma's path."
- EN G2: "With the soma kept (stage 1), adding a query LIF on the same branch readout scored clearly higher than the graded query on SHD (−1.14 points; four of five seeds; query firing 12–16 %). On MIT-BIH no difference was shown (+0.14; query activity not checked)."
- 금지(§7): "soma 없는 Neocortex가 작동 / 낫다", "query가 네 시간척도를 따로 쓴다"(W1 branch block 비 SHD τ32 0.38–0.41은 weight 크기 서술), G1을 정보만의 효과로, syops 비로 효율 우위, 5 seed 규칙을 유의성 · 동등성으로, "2단계가 시간 · 메모리 면에서 낫다", G2를 2단계 spike 비용 · 이득으로, contribution 문장 · 등급 수정.

**2. 함의 (결정은 사용자; 근거만)**
- 2단계: 1단계는 soma를 두므로 2단계를 지지하지도 기각하지도 않는다. 2단계를 돌린다면 "시간 + 메모리" 동기의 구조 탐색이고, 1단계 SHD에서 spike query가 높았으므로 graded query 옆에 spike query 대조를 두는 것이 정보가 된다(제안).
- C-c(reset 전 membrane을 BN만 거쳐 query로): MIT-BIH에서 BN만 쓰는 F가 projection을 더한 Q0 / Q1보다 평균이 높고 energy가 낮다(reverse bar only). 새 정확도 근거는 아니고, "더 비싼 projection readout이 이 설정에서 정확도를 올리지 못했다"까지다.
- 이 결과는 contribution 등급을 바꾸지 않는다(사용자 지시 전 PAPER_DRAFT 주장 수정 없음). 사용자는 12-24에 C7(진단 · 평가 protocol)을 contribution에서 빼라고 결정했다(별도 기록).

**3. 공개와 한계 (초안)**
- 예상은 smoke 값을 본 뒤에 적었다(blind 아님). 재계산 script는 판정기 함수를 읽은 뒤 썼다.
- BN 수정 뒤 재감사 없음(등록 한계 12). 이 감사 BO가 첫 독립 확인이다.
- 저장 비교 행은 다른 batch(MIT-BIH F 두 batch, L qa16, Qs qa29; SHD qa30)다. 재현 gate는 F seed 42만 확인한다.
- MIT-BIH Q2 query 활성 미확인. SHD validation은 화자 1명(선택 잡음). 5 seed는 고정 test의 학습 잡음. energy는 syops 추정(QKᵀ · AV 제외).
- G1은 정보, 용량, soma 경로가 함께 바뀌는 비교다. G3 = G1 + G4라 독립 근거가 아니다.

## 감사해 줄 것
1. **수치 독립 재현**: raw 행에서 G1–G4와 보고 전용 비교, 판정, energy 비, bar(MIT-BIH 4-corner, SHD 반자리), SHD Q2 활성, 공동 label을 다시 계산해 판정기와 내 재계산 둘 다와 대조. 저장 행 선택(sha, seed, 조건 이름)이 등록 §4와 같은가. 가능하면 SHD test_probs.npz 몇 개(Q1 / Q2 seed 7, 123)에서 accuracy를 다시 계산.
2. **판정기 code 검사**: `summarize_qa31_mitbih.py`, `summarize_qa31_shd.py`, `summarize_qa31.py`의 label 논리가 §5 문구와 같은가(G2 reversed 문장, SHD 저활성 분기, 공동 label이 G1 정확도 판정만 쓰는가), fail-closed 중 실제로 확인하지 않는 항목이 있는가, weight 목록 · manifest의 sha256이 `runs/*/artifact_sha256.txt`와 맞는가, gate가 실제로 field를 비교했는가.
3. **driver · 실행 무결성**: pool log와 stage log에서 job이 정확히 한 번씩 rc 0으로 끝났는가, HEAD · tracked file 검사가 stage 전후로 있었는가, slot 사용이 등록과 같은가, 학습 code가 등록 tag에서 바뀌지 않았는가.
4. **예상 채점**: §8 표를 보고 내 채점(7 / 12; bar를 과제당 1항목, label 1항목으로 셈)이 맞는가. 다른 세는 방식이 더 정직한가.
5. **읽기 초안의 과잉 해석**: 0–3의 모든 문장. 특히 (a) SHD G2 reversed 문장이 2단계 외삽 금지를 지키는가, (b) "SHD G3 / G4 평균은 F의 두 seed에서 나온다"와 seed 폭 문장이 기술 범위를 넘는가, (c) C-c 함의 문장, (d) "2단계에서 spike query 대조를 두자"는 제안이 결과를 앞서 가는가, (e) MIT-BIH "새 readout 셋 모두 F보다 평균이 낮다"에서 Q2 − F는 보고 전용인데 같이 써도 되는가.
6. 내가 빠뜨린 나쁜 결과, 틀린 숫자, 공개해야 할 것.

출력 형식: 맨 위에 판정("그대로 사용" / "수정 후 사용" / "사용 불가")과 P1 / P2 / P3 개수. 그 다음 항목별(P1 = 결론을 바꾸는 오류, P2 = 문장 · 공개 수정 필요, P3 = 사소). 각 항목에 근거 file · 행 · 값을 적는다. 마지막에 고친 KR / EN 문장 제안.
