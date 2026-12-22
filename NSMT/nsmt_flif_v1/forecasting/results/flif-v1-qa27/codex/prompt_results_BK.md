# Codex 결과 감사 BK — qa27 (E31, M_cal) 등록 실행 결과

너는 이 프로젝트의 결과 감사자다. 결과 숫자, 판정, 그리고 내(coordinator) 읽기 초안을 독립적으로 검증해 달라. **`NSMT/docs/ASSESMENT.md`에 append 금지.** 어떤 file도 고치지 말고 읽기만 한다. 답은 한국어로 쓰고, paper 용어는 영어로 둔다. (너는 계획 감사 BE와 같은 역할이다. 이번에는 결과 감사다.)

## 무엇이 돌았나
- 사전 등록: `prereg_entry_qa27.md`(log 2026-12-23 03:19 항목 전문; 판정 §5, 허용 · 금지 §6, 예상 §7, 한계 §10). 등록 tag `exp/nsmt-flif-neo-20261223-qa27-prereg` = ed2189d07.
- 실행: tag에 고정한 worktree `wt-qa27run`(HEAD `code/run_worktree_HEAD.txt`, 추적 file 상태 `code/run_worktree_status.txt`)에서 `qa27_driver.sh 1,1,1,2,2`. precheck PASS 03:21:02 → stage 1 gate(M seed 42) 03:21:03–03:27:40 → stage 2 M_cal 5개 03:27:42–03:45:03 → driver는 qa29 F gate 행이 없어 판정 없이 exit 0(등록 설계). coordinator가 03:45에 qa29 run worktree의 `flif-v1-mitbih-qa29-repro/raw.txt`(sha256 `fab7a4f3deeacd6dccb47449b71a5373f6f1550fd3b26f0ac62793b39882e776`, `log/qa29_gate_copy_sha256.txt`)를 복사하고 03:45:30에 `summarize_qa27.py`를 돌렸다(rc 0). 판정기 출력 `results/`, stdout `log/judge_stdout.txt`.
- 원자료: `raw/`(M_cal 5행, gate 2행, 저장 F0 · M0가 있는 suite raw 3개). 실행 폴더 산출물: `runs/<cond>_seed<s>/`(logargs, final+result.csv, confusion_matrix.csv, best_log_0.csv, neuron_energy.csv, mcal_calib.json, mcal_run.json, mcal_train.csv, checkpoint sha256). checkpoint 자체는 복사하지 않았다.
- code `code/`: §13의 15개 file(경로의 `/`를 `_`로 바꿈)과 학습 file 6개의 `git diff 6dd0070fc ed2189d07`.
- 내 독립 재계산: `recompute/recompute_qa27.py` + `.out`. 등록 text(§3 저장 f1 값, §5 규칙, §7 예상)만 보고 썼다. raw 행을 직접 읽고 저장 행을 조건 · seed · pe · 등록 f1로 골랐다. A1 / A2 / R, 판정, bar, 4 모서리 반올림, 활성 분류(8 모서리), 사이트별 최종 rho(neuron_energy.csv), label, gate 필드 비교, 예상 채점을 계산하고 판정기 json과 자동 대조했다: **불일치 0**.

## 판정기 출력 요약
| 비교 | 평균 %p | seed + / − | 판정 | energy × | bar | 반올림 | 읽기 |
|---|---|---|---|---|---|---|---|
| A1 F − M_cal (주) | +0.216 | 5 / 0 | no clear difference | 1.0500 | pass | stable | bar only |
| A2 M_cal − M (부) | +0.065 | 2 / 3 | no clear difference | 0.9905 | below | stable | not shown |
| R F − M (저장, 보고) | +0.281 | 4 / 1 | no clear difference | 1.0400 | pass | stable | bar only |
- seed별 A1 +0.2357 / +0.1935 / +0.2695 / +0.0952 / +0.2863; A2 +0.4376 / −0.0303 / −0.0460 / +0.4574 / −0.4947 (42 / 7 / 2026 / 123 / 1024).
- 활성: rho_neo F 0.0851574, M_cal 0.0334736, M 0.0028444 → kept(하한 0.0283858), stable. M_cal / F 0.393. 사이트별 최종 rho 5-seed 평균 emb 0.0213, L0 0.0322, L1 0.0469; 저활성 사이트 없음.
- gate: M seed 42 = 저장 ctl 행(39 필드), qa29 F seed 42 = 저장 rd 행(39 필드). label 7, 단서 없음.
- energy(syn_energy_uJ 5-seed 평균): F 7.850, M_cal 7.476, M 7.548. gain 곱셈 12,672 / sample은 syops 밖.

## 내 읽기 초안 (감사 대상)
**0. 먼저 나쁜 결과 / 틀린 예상**
- 등록 label 7: "두 비교 모두 뚜렷한 차이 기준을 충족하지 못했다." 초기 발화를 맞춘 M_cal 대비 F의 차이(A1 +0.216 %p)는 5개 seed 모두 양수지만 0.5 %p 규칙에 못 미친다. 상태를 이어 가는 것의 정확도 이득은 이 대조에서도 확립되지 않는다.
- 발화를 보정해도 M의 정확도는 뚜렷하게 바뀌지 않았다(A2 +0.065, 2 / 3, not shown). 저장 F − M +0.281 %p 중 얼마가 "발화 부족" 때문인지는 이 실험이 말하지 않는다(A1 + A2 = R은 항등식이지 분해가 아니다).
- 예상 채점 5 / 10 (P4는 P1에서 따라 나온 비독립 항목): 틀린 것 P2b(A1 읽기 not shown 예상 → bar only), P3(양수 seed 2–3 예상 → 5), P6(활성 partial 예상 → kept), P7(energy M < M_cal < F 예상 → M_cal 7.476 < M 7.548), P8b(partial 단서 예상 → 없음). 맞은 것 P1, P2a, P4, P5, P8a.
- 예상은 블라인드가 아니다(§7).

**1. 쓸 수 있는 문장(§6 label 7)**
- KR: "MIT-BIH(11 token, 상대 위치 bias 끔, 5 seed)에서 학습 data로 Neocortex 세 사이트의 초기 spike 수를 같은 seed · 같은 초기 weight의 F에 맞춘 memoryless 대조군 M_cal을 학습했다. F − M_cal(+0.216 %p, 5 / 5 seed 양수)과 M_cal − M(+0.065 %p, 2 / 5) 모두 등록한 뚜렷한 차이 기준(|평균| ≥ 0.5 %p, 4 / 5 seed)을 충족하지 못했다. M_cal의 학습 후 Neocortex 발화율은 F의 39 %였다(활성 kept)."
- EN: "In MIT-BIH (11 tokens, relative position bias off, five seeds), a memoryless control whose initial Neocortex spike counts were calibrated on training data to the state-carrying model with the same seed and initial weights (M_cal) remained active after training (39 % of the state-carrying model's Neocortex firing rate). Neither the state-carrying model minus M_cal (+0.216 percentage points; positive in five of five seeds) nor M_cal minus the uncalibrated memoryless control (+0.065 percentage points) met the preregistered clear-difference criterion."
- 금지: "상태를 이어 가는 것이 정확도를 올린다", "기존 F − M 차이는 발화 부족 때문", A1 · A2를 독립 증거 / R 분해로, "효과 없음", "F = M_cal", hidden state 분포 · 최적화가 같아졌다, 위치 정보를 넘는 기억, P와의 우열, MIT-BIH 11 token · bias 끔 · 고정 test 밖 일반화.

**2. contribution에 주는 함의(결정은 사용자; 근거만)**
- qa16에서 기록한 단서("memoryless 대조군은 Neocortex가 거의 발화하지 않고 초기 gradient 0인 텐서 4개가 있어, F − M은 상태 이어 가기만의 차이가 아니다")에 대해: 초기 발화와 초기 gradient 0 문제를 없앤 M_cal에서도 F의 관찰 평균 우위는 작다(+0.216 %p, bar only). C1의 "기억 이득 not shown"(등급 C) 서술을 바꿀 근거는 없다. 단 5 / 5 같은 부호는 기록한다(규칙 밖, 학습 잡음 범위).

## 확인해 달라
A. 숫자: raw 행에서 A1 / A2 / R, 판정, bar, 반올림 4 모서리, 활성 분류(8 모서리), 사이트별 rho, label, gate 39 필드를 직접 다시 계산해 판정기 · 내 재계산과 대조하라. 저장 행 선택(조건 · seed · pe · 등록 f1)이 판정기 선택(qa16과 같은 행 · 내용 해시)과 같은지. energy 비가 "평균의 비"인지 등록 text와 code가 같은지.
B. 규칙 준수: 판정기가 §5.4 fail-closed 검사(행, gate, 실행 폴더 산출물, mcal_calib.json 항목, mcal_train.csv, code 범위 · `TRAIN_BLOBS` · `qa29_before`)를 실제로 하는가. 내가 qa29 raw.txt를 판정 직전에 복사한 절차가 등록(coordinator 결정 1, §4)과 같은가. driver가 pool rc = 0 결함 아래에서 성공을 RESULT 수와 SKIP 0으로만 판정한 것이 안전했는가.
C. 내 읽기 0–2: 과잉 주장, 빠진 단서, 틀린 숫자, 틀린 예상 채점(P4를 채점 항목에 넣는 방식 포함). "5 / 5 양수"를 적는 방식. 활성 kept이지만 사이트별 · seed별 차이(예: seed 42 emb 0.0167)가 해석에 주는 제약. M_cal energy < M의 설명(발화가 늘었는데 syops가 줄어든 이유가 다른 site의 발화 변화인지)과 그것을 쓸 수 있는 범위.
D. mcal_train.csv의 학습 중 발화 궤적과 파라미터 이동(`train_dw_last`)이 "보정이 학습 중에도 유지됐다"는 문장을 허용하는가, 아니면 "학습 종료 test rho 기준 kept"만 써야 하는가.
E. qa16 / N58의 memoryless 단서와 함께 읽을 때 paper에 쓸 수 있는 문장(한국어 + English 한 줄씩)과 쓰면 안 되는 문장. C1 문장이나 등급을 바꿀 근거가 되는가.
F. 감사 범위 한계(checkpoint는 복사하지 않음; sha256만).
G. 그 밖에 결과 기록 전에 고쳐야 할 것.

출력 형식: 판정("그대로 사용" / "수정 후 사용" / "사용 불가"), 그다음 P1 / P2 / P3 목록(각 항목에 근거 file:line 또는 숫자), 마지막에 A–G 요약.
