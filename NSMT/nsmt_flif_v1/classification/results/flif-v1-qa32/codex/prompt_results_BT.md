# Codex 결과 감사 BT — qa32 (E34, SHD: attention key를 Neocortex membrane에서 만든 K_m / K_ms vs F) 등록 실행 결과

너는 이 프로젝트의 결과 감사자다. 결과 숫자, 판정, 그리고 내(coordinator) 읽기 초안을 독립적으로 검증해 달라. **`NSMT/docs/ASSESMENT.md`에 append 금지.** 어떤 file도 고치지 말고 읽기만 한다. 답은 한국어로 쓰고, paper 용어는 영어로 둔다. (계획 감사 BQ와 같은 역할이다. BQ 출력은 `/home/yschoi/codex_audit_qa16_20261215/BQ/`. 이번에는 결과 감사다.)

## 무엇이 돌았나
- 사전 등록: `prereg_and_rerun_entries_qa32.md` = log 2026-12-24 05:37 항목 전문(목적 §1, code 변경 §2, protocol §3, 조건 §4, 판정 §5, energy §6, 허용 · 금지 §7, 예상 §8, 점검 §9, 공개 §10, 실행 §11, 한계 §12, BQ 처리 §13)과 05:42 항목(첫 실행 STOP과 재실행 사유). 등록 tag `exp/nsmt-flif-neo-20261224-qa32-prereg` = 396486b8c(기준 f8baf6425).
- **첫 실행 STOP (공개):** 05:40 `wt-qa32run`에서 시작, gate run(F seed 42 1 epoch)이 rc 0으로 끝난 뒤 05:41:58 driver가 "STOP: untracked code files: …/__pycache__/*.pyc"로 멈췄다. runner `run_shd_qa30.sh`가 python을 `-B` 없이 부르기 때문이다(driver의 `clean()`은 BQ P2-7 수정으로 추가된 검사). 첫 실행의 log는 `log/first_attempt_stopped/`. 본실험 run은 시작되지 않았고 지표는 열지 않았다. 등록 실패 규칙(§11)에 따라 05:42 항목을 쓰고 commit 061a479f3로 push한 뒤, 같은 tag의 새 worktree `wt-qa32run2`에서 `PYTHONDONTWRITEBYTECODE=1`만 더해 05:43:37에 재실행했다.
- 재실행: `qa32_driver.sh 0,1,2,3,0,1,2,3,0,1`, stage 1 gate 05:43:42–05:44:58 PASS(35 field), stage 2 10 run 05:45:00–06:55:16, RESULT 10 / 10, weight 목록 44 file, judge rc 0, "ALL DONE (official reading …)" 06:55:18. pool log `log/flif-v1-qa32-pool.log`(START 11, DONE(rc=0) 11), stage log `log/flif-v1-qa32-stage{1,2}.log`, job 목록 `results/flif-v1-qa32-jobs-s*.txt`. 실행 worktree HEAD `code/run_worktree_HEAD.txt`, 추적 file 상태 `code/run_worktree_status.txt`(빈 file; 추적 안 된 것은 dataset symlink와 queue `.registered` 사본뿐).
- 원자료 `raw/`: 새 행 `shd_qa32_raw.txt`(K_m · K_ms × 5 seed), gate `shd_qa32_gate_raw.txt`, 저장 행 `stored_flif-v1-shd-qa30_raw.txt`(F / L / D / S / M / P, sha 72a795f44), `stored_flif-v1-shd-qa31_raw.txt`(Q0 / Q1 / Q2, sha a35181d8b).
- 판정기 출력 `results/flif-v1-shd-qa32/{summary.md, decision.json, manifest.json}`, weight 목록 `results/flif-v1-qa32-weights.sha256`.
- 실행 폴더 text 산출물 `runs/<suite>__<cond>_seed<s>/`: logargs, best_log_0.csv, final+result.csv, confusion_matrix, neuron_energy, model+info+per+layer, diag.csv, attn_ops.csv, speaker_result.csv, best_epoch.txt, run_hashes.sha256, **test_probs.npz(복사본)**, `artifact_sha256.txt`(config.pt · best+model.pt · checkpoint.pth · test_probs.npz), 원본 폴더 `run_dir.txt`(읽기만).
- code `code/`: 새 qa32 file(경로 `/` → `_`), 공유 file의 `git diff f8baf6425 396486b8c`(`shared_diff_*.diff`), runner 전문 `scripts_run_shd_qa30.sh.full`.
- 내 독립 재계산 `recompute/recompute_qa32.py` + `recompute_qa32_out.txt`: 등록 text §5만 보고 결과 전에 썼다(판정기를 import하지 않음; 자체 parser · 행 선택 · Fraction). **공개: 첫 실행에서 K_ms diag.csv 경로를 `<run>/diag.csv`로 잘못 잡아 다섯 seed 모두 "missing"을 찍었다. 실제 위치 `<run>/log/diag.csv`로 경로 두 줄만 고쳐 다시 돌렸다(논리 변경 없음).** 판정기 json 대조 `recompute/compare_qa32.py` + `compare_qa32_out.txt`는 decision.json의 field 이름을 본 뒤에 썼다: **145개 값 불일치 0**, 그리고 test_probs.npz argmax로 다시 센 정답 수가 10 run 모두 raw 행과 같다.

## 판정기 출력 요약 (SHD, 100 bin, 상대 위치 bias 끔, 공식 test accuracy %p, seed 42 / 7 / 2026 / 123 / 1024)
| 비교 | seed별 | 평균 | + / − | 판정 | energy A / B | bar A | bar B | 판독 |
|---|---|---|---|---|---|---|---|---|
| H1 F − K_m | +2.21 / −2.34 / +6.27 / −4.46 / −8.35 | −1.334 | 2 / 3 | no clear difference | 0.9755× | below | pass | reverse bar only |
| H2 K_m − K_ms | −0.66 / +0.62 / −0.27 / −2.74 / −4.15 | −1.440 | 1 / 4 | worse | 1.0000× | below | pass | reversed |
| H3 F − K_ms | +1.55 / −1.72 / +6.01 / −7.20 / −12.50 | −2.774 | 2 / 3 | no clear difference | 0.9755× | below | pass | reverse bar only |
- contribution ① 비용 label: **supported**(MAC 10 run 모두 47.0886 M; F / K_m 0.975463, 두 corner 같음). K_m MAC만 216.6076 µJ > 저장 F 평균 synaptic 216.2536 µJ(구조).
- K_ms 활성: pass(diag 11.39 / 9.873 / 12.29 / 11.03 / 10.74 %; test ρ 9.846 / 9.608 / 10.50 / 10.08 / 10.44 %).
- cell 평균 acc: F 80.76(83.66 / 83.61 / 84.58 / 77.03 / 74.91; 선택 epoch 42 / 32 / 38 / 19 / 13), K_m 82.09(81.45 / 85.95 / 78.31 / 81.49 / 83.26; 25 / 30 / 15 / 12 / 25), K_ms 83.53(82.11 / 85.34 / 78.58 / 84.23 / 87.41; 29 / 29 / 14 / 42 / 37). 저장: Q0 82.69, Q1 82.69, Q2 83.83, L 83.67, D 73.35, S 72.43.
- syn energy µJ: F 216.25, K_m 221.69, K_ms 221.69. attention(보고만, 비영 곱 추정): F 0.7239, K_m 23.90 실행 그대로 / 6.235 token 쌍마다 한 번, K_ms 0.7421. (syops + attention) / F: K_m 1.132 / 1.050, K_ms 1.025.
- 보고만: K_m − Q0 −0.592(3 / 2), − Q2 −1.731(1 / 4), − L −1.581(1 / 4), − D +8.746(5 / 0); K_ms − Q0 +0.848(4 / 1), − Q1 +0.848(3 / 2), − Q2 −0.292(2 / 3), − L −0.141(3 / 2), − D +10.19(5 / 0), − S +11.10(5 / 0).

## 내 읽기 초안 (감사 대상)
**0. 먼저 나쁜 결과 / 틀린 예상**
- **F는 세 조건 중 평균이 가장 낮다**(F 80.76 < K_m 82.09 < K_ms 83.53). H1 F − K_m −1.33 %p에서 F가 낮은 seed가 3 / 5이고, K_m이 반대 채택 기준 B(평균 ≥ 0.1 %p 높고 energy ≤ 1.5×)를 통과했다. 판정이 no clear difference인 것은 등록 규칙의 4 / 5 seed 조건이 채워지지 않았기 때문이다(평균 크기는 0.5 %p 문턱을 넘는다).
- **그래서 비용 label "supported"는 약한 근거다.** label은 등록 규칙대로 나왔지만, 두 다리가 모두 얇다. (a) 정확도: "뚜렷한 손해가 확인되지 않음"이지, 관측 평균은 K_m 쪽이 높다. (b) 비용: F가 싼 폭은 syops synaptic energy 2.45 %이고, 등록 때 공개했듯 대부분 구조로 정해진다(K_m은 MAC만으로 216.61 µJ로 F 전체 216.25 µJ보다 크다). 학습된 효율로 읽지 않는다.
- **H2 reversed: 같은 membrane key 전류에 key LIF를 더한 K_ms가 graded key K_m보다 뚜렷하게 높았다**(K_m − K_ms −1.44 %p, K_ms가 높은 seed 4 / 5; parameter 수와 초기값 같음, energy 비 1.00002). 예상 P3(no clear difference)는 틀렸다.
- **H3 F − K_ms −2.77 %p(2 / 3) no clear difference, reverse bar only.** 평균 차이 대부분은 F의 낮은 두 seed(123: −7.20, 1024: −12.50)에서 나온다. seed 42 / 2026에서는 F가 높다(+1.55 / +6.01). H3 = H1 + H2라 독립 근거가 아니다.
- 예상: 7 / 8 맞음(P3 틀림). P7은 P1 · P2와, P5는 P1 · P3와 겹치므로 여덟 개의 독립 성공으로 읽지 않는다. 예상은 smoke 전에 적었지만(transcript로 확인: 첫 file 쓰기 04:25:54, 첫 smoke 명령 04:28:19 KST), qa30 / qa31에서 F의 seed 123 / 1024가 낮다는 것을 이미 알고 쓴 것이다(P1 근거 문장에 적혀 있음).

**1. 쓸 수 있는 문장 (§7 허용; judge label 문장 기준)**
- KR(비용 label): "SHD(상대 위치 bias 끔, 5 seed)에서 F(hippocampus spike key)는 같은 Neocortex membrane에서 graded key를 만든 K_m보다 syops 추정 synaptic energy가 2.5 % 낮았고(0.9755×), 등록한 5-seed 규칙에서 뚜렷한 정확도 손해는 확인되지 않았다(H1 F − K_m −1.33 %p, F가 높은 seed 2 / 낮은 seed 3; 판정 no clear difference, 판독 reverse bar only; K_m이 반대 채택 기준 B를 통과). 동등성 · 비열등성 · 통계적 유의성 주장이 아니다. 한 과제의 한 설계 비교이고, 고정된 test set 하나다. 비용 차이는 상당 부분 구조(K_m의 membrane key projection이 MAC)로 정해지며, 관측 평균 정확도는 K_m이 높았다."
- KR(H2): "같은 membrane key 전류에 key LIF를 더한 구성(K_ms)이 graded key(K_m)보다 뚜렷하게 높았다(−1.44 %p, 4 / 5 seed; key 발화 9.6–10.5 %; 같은 parameter 수와 초기값에서 따로 학습)."
- KR(H3): "spike key를 유지하며 key 입력을 hippocampus spike(F)에서 Neocortex membrane 전류(K_ms)로 바꾼 차이는 확인되지 않았다(−2.77 %p, 2 / 3; reverse bar only). H3 = H1 + H2."
- EN(cost): "On SHD (relative position bias off, five seeds), F, whose attention keys come from hippocampus spikes, had a 2.5 % lower syops-estimated synaptic energy (0.9755×) than K_m, which builds graded keys from the same Neocortex membrane the query reads, and no clear accuracy loss was shown under the registered five-seed rule (F − K_m −1.33 points; F higher in two and lower in three seeds; K_m passed the reverse adoption bar). This is not an equivalence, non-inferiority or significance claim; it is one design comparison on one task with one fixed test set, the cost gap is largely structural (the membrane key projection is a MAC), and K_m had the higher observed mean accuracy."
- EN(H2): "Passing the same membrane key current through a key LIF (K_ms) scored clearly higher than the graded key (K_m) (−1.44 points; four of five seeds; key firing 9.6–10.5 %; same parameter count and initial values, trained separately)."
- 금지(§7) 그대로: F와 K_m 정확도 같음 / 동등 / 비열등 / 유의; SpikeWeave 재현 · 비교 우열; H2를 spike 양자화 정보 손실로, H3를 key 출처만의 효과로; H1–H3를 독립 세 증거로; 총 energy · 실행 시간 · hardware 효율; SHD 밖 확장; 미등록 판독 인용.

**2. 함의 (결정은 사용자; 근거만)**
- contribution ①(F의 key 배치): 등록 label은 supported지만, 논문 문장에서는 "약 2.5 % 싸고, 5 seed 규칙에서 정확도 차이가 확인되지 않았으며, 관측 평균은 membrane key 쪽이 높았다"까지 함께 써야 정직하다. F의 key 배치를 정확도 면의 근거로 쓸 수 없다.
- K_ms: query와 key를 같은 Neocortex membrane에서 만들고 key만 spike로 낸 구성이 graded key보다 뚜렷하게 높았다. K_ms 평균 83.53은 저장 Q2 83.83, L 83.67과 비슷하다(보고만, 판정 없음). 다음 후보로 K_ms를 MIT-BIH에서 확인하는 것은 제안일 뿐 등록 · 실행하지 않았다.
- contribution 등급과 PAPER_DRAFT 주장은 사용자 지시 전 바꾸지 않는다(E34 완료 행과 결과 N 행만 추가할 예정).

**3. 공개와 한계 (초안)**
- 첫 실행 STOP(.pyc)과 재실행. 첫 실행의 gate 행은 어떤 판정에도 쓰지 않았다.
- 내 재계산의 diag 경로 실수(위). compare script는 decision.json field 이름을 본 뒤 썼다.
- 저장 F 행은 다른 batch(qa30, sha 72a795f44)다. 재현 gate는 F seed 42 1 epoch만 확인한다.
- SHD validation은 화자 1명(speaker 9)이라 checkpoint 선택 잡음이 크다. F의 seed 123 / 1024는 이른 epoch(19, 13)을 골랐다. 5 seed는 고정 test에서의 학습 잡음이다.
- "Hippocampus firing" 열은 조건마다 neuron 집합이 다르다: K_m에는 k_lif가 없고, K_ms의 k_lif는 membrane 전류를 받지만 neuron_energy.csv에서 hippo 묶음으로 잡힌다. 조건 간 비교에 쓰지 않는다.
- energy는 syops 추정(QKᵀ · AV 제외). attention 수는 비영 곱 추정이고 GPU 실제 연산 수가 아니다.
- BQ 수정 뒤 재감사는 없었다. 이 BT가 결과에 대한 첫 독립 확인이다.

## 감사해 줄 것
1. **수치 독립 재현**: raw 행에서 H1–H3, 보고 전용 12행, 판정, energy 비와 반자리 corner, bar A / B, 판독, 비용 label, MAC 검사, K_ms 활성(diag.csv 시험 epoch 행)과 test ρ를 다시 계산해 판정기와 내 재계산 둘 다와 대조. 저장 행 선택(sha, seed, 조건 이름, epochs=50)이 등록 §4와 같은가. test_probs.npz 몇 개로 accuracy를 다시 계산. attention 포함 비(실행 그대로 / 한 번)를 attn_ops.csv에서 다시 계산.
2. **판정기 code 검사**: `summarize_qa32_shd.py`의 label 논리가 §5 문구와 같은가(비용 label의 세 값 < 1, MAC 등록값, K_m bar B 문장 포함, "not an equivalence …" 꼬리, H2 / H3 활성 분기), fail-closed 중 실제로 확인하지 않는 항목이 있는가, weight 목록 · manifest sha256이 `runs/*/artifact_sha256.txt`와 맞는가, gate가 실제로 35 field를 비교했는가.
3. **driver · 실행 무결성**: 재실행 job이 정확히 한 번씩 rc 0으로 끝났는가, 첫 실행 STOP의 원인과 재실행 조건(PYTHONDONTWRITEBYTECODE만 추가)이 등록 실패 규칙과 맞는가, 학습 code가 등록 tag에서 바뀌지 않았는가, env 변수 추가가 계산 결과에 영향이 없는가.
4. **예상 채점**: §8 표 기준으로 내 채점(7 / 8, P3 틀림)이 맞는가. 특히 P2(attention 포함 비 "실행 그대로" 1.132 ≥ 1.05)와 P4(test ρ 기준).
5. **읽기 초안의 과잉 · 과소 해석**: 0–3의 모든 문장. 특히 (a) "비용 label은 약한 근거" 문장이 등록 label을 부당하게 깎거나 반대로 감싸는가, (b) H3를 "F의 낮은 두 seed에서 나온다"고 쓴 것이 기술 범위를 넘는가, (c) K_ms − Q2 / L 비교(보고 전용)를 함의에 쓴 것이 적절한가, (d) 허용 문장에 "관측 평균은 K_m이 높았다"를 넣은 것이 §7 허용 문장과 충돌하는가, (e) H2 문장이 "spike 양자화 정보 손실" 금지를 지키는가.
6. 내가 빠뜨린 나쁜 결과, 틀린 숫자, 공개해야 할 것.

출력 형식: 맨 위에 판정("그대로 사용" / "수정 후 사용" / "사용 불가")과 P1 / P2 / P3 개수. 그 다음 항목별(P1 = 결론을 바꾸는 오류, P2 = 문장 · 공개 수정 필요, P3 = 사소). 각 항목에 근거 file · 행 · 값을 적는다. 마지막에 고친 KR / EN 문장 제안.
