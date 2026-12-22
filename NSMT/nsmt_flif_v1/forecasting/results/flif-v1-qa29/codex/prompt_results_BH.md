# Codex 결과 감사 BH — qa29 (X1 / E30) 등록 실행 결과

너는 이 프로젝트의 결과 감사자다. 결과 숫자, 판정, 그리고 내(coordinator) 읽기 초안을 독립적으로 검증해 달라. **`NSMT/docs/ASSESMENT.md`에 append 금지.** 어떤 file도 고치지 말고 읽기만 한다. 답은 한국어로 쓰고, paper 용어는 영어로 둔다.

## 무엇이 돌았나
- 사전 등록: `prereg_entry_qa29.md`(log 2026-12-23 02:13 항목 전문). 등록 commit f3b081f37 = tag `exp/nsmt-flif-neo-20261223-qa29-prereg`. 허용 · 금지 §1, 판정 규칙 §5, 예측 §6, 한계 §9.
- 등록 실행: tag에 고정한 전용 worktree(추적 file 변경 0)에서 `DATA=<MIT-BIH> bash nsmt_flif_v1/forecasting/scripts/qa29_driver.sh 0,0,2,2,3,3`. 02:15 시작, 03:20:47 "ALL DONE", rc 0. driver 출력 `driver.out`(RESULT 줄 포함), stage log `results/flif-v1-qa29-stage{1,2}.log`, pool log.
- 결과 사본 `results/`: gate raw(`flif-v1-mitbih-qa29-repro/raw.txt`, 1줄), 새 행 raw(`flif-v1-mitbih-qa29t/raw.txt`, 10줄), 판정(`flif-v1-qa29/flif-v1-qa29-{decision.json, summary.md}`).
- 저장 행 사본 `stored/`: F0(`flif-v1-mitbih-rd` seed 42 / 7 / 2026, `flif-v1-mitbih-qa15t` 123 / 1024), Qs*(`flif-v1-mitbih-r1`), B(`flif-v1-mitbih-rdo`)의 raw.txt 전체.
- code 사본 `code/`: 판정기 `summarize_qa29.py`, 시험 `test_summarize_qa29.py`, driver, manifest, runner, model.py / layers.py(등록 tag의 file).
- 내 독립 재계산: `recompute_qa29.py`(등록 §5 규칙만 보고 작성; 판정기 logic 미열람)와 `recompute_qa29.out`. 판정기 summary의 모든 숫자 · 판정 · 읽기와 일치, 반올림 보류 0.
- 감사 범위의 한계: run folder(config.pt, weight, best_log, final+result)는 `/dev/shm` 아래라 네 환경에서 못 볼 수 있다. 판정기가 11개 run folder를 검사했다고 출력했다(summary 첫 단락). 이 부분은 판정기 code 경로로만 확인해 달라.
- **공개(`disclosures.md`)**: 02:54 내가 driver 진행 확인 grep에 "RESULT"를 넣어, 판정기 실행 전에 stage-2 RESULT 6줄(Qs · QKs × seed 2026 / 42 / 7)의 전체 field를 봤다. 예측은 02:13 commit에 이미 고정되어 있었다.

## 판정기 출력 요약
- Gate PASS(39 field). Qs repro note 3 / 3.
- C1 F − Qs: +0.4734 / +0.7405 / −0.2297 / +0.6194 / −0.3436, 평균 +0.2520, 3 / 2, no clear difference, energy 0.8906×, bar A pass → **bar only**.
- C2 Qs − QKs: −0.1012 / −0.5763 / +0.1590 / −0.4299 / −0.5232, 평균 −0.2943, 1 / 4, no clear difference, energy 0.9935×, bar B pass → **reverse bar only**.
- C3 F − QKs: 평균 −0.0423, 3 / 2, no clear difference, 0.8848×, **not shown**.
- 보고(3 seed): F − B +0.0839 not shown; B − Qs +0.2442 bar only; F − Qs(3 seed) +0.3281 bar only(N10 +0.33과 같음).
- cells: F 91.96 / 91.67 / 91.51 / 91.82 / 91.00(7.850 µJ, rho_neo 0.0852, 1,083,264 params); Qs 91.48 / 90.93 / 91.74 / 91.21 / 91.34(8.814 µJ, 0.0752, 1,230,720); QKs 91.59 / 91.51 / 91.58 / 91.64 / 91.86(8.872 µJ, 0.0892, 1,230,720).

## 내 읽기 초안 (감사 대상)
**0. 먼저 나쁜 결과 / 틀린 예상**
- QKs(spike Q + Neocortex spike K, SpikeWeave-inspired routing)의 평균이 Qs보다 높고(Qs − QKs −0.294 %p) 5개 중 4개 seed에서 높다. 등록 규칙에서는 no clear difference(reverse bar only)라 정확도 주장은 없다. 내 가설("K에서 Hippocampus 내용을 빼면 약간 손해", 평균 +0.15, 방향 2–3 / 5)은 방향이 틀렸다.
- 우리 F(graded direct Q-only)는 SpikeWeave-inspired spike Q/K routing보다 평균이 높지 않았다(F − QKs −0.042 %p, not shown). 예측 +0.45(0.0–0.9)는 틀렸다.
- F − Qs +0.252 %p(bar only)로, graded direct query의 정확도 우위는 5 seed에서도 보이지 않는다(N10 3 seed와 같은 결론).
- F의 장점으로 남는 것은 추정 synaptic energy(Qs 대비 0.891×, QKs 대비 0.885×)와 parameter 147,456개 적음이다. 에너지는 attention matmul을 뺀 syops 추정이다.
- 예측 채점(§6 규칙): gate 1 / 1, Qs repro 1 / 1; verdict 3 / 3; reading 1 / 3(C1만); 평균 2 / 3(C1 +0.252 ∈ [0, 0.6], C2 −0.2943 ∈ [−0.3, +0.5], C3 −0.042 ∉ [0, 0.9]); seed 방향 1 / 2(C1 F 높은 seed 3 ∈ 3–4; C2 Qs 높은 seed 1 ∉ 2–3); energy 2 / 2(Qs / F 1.123 ∈ 1.10–1.16, QKs / Qs 1.007 ∈ 0.93–1.03); label 1 / 3(readout만).

**1. 허용 문장(§1 표에서 해당 칸)**
- C1: "MIT-BIH 11 token, relative position bias off 설정에서 graded 직접 query와 spike-projected query 사이에 분명한 차이가 없다. 직접 query는 설계 특징으로 남는다. 동등성은 아니다."
- C2: "spike-projected Q 설정에서 Hippocampus K를 유지한 모델과 Neocortex spike로 K를 대체한 모델을 비교했다. 분명한 차이가 없다." + 분리되지 않는 효과 넷. Q-only는 분석하기 쉬운 설계 선택(진입점 하나)으로 남는다.
- C3: "분명한 차이가 없다."(독립 증거 아님)
- 금지: graded membrane 필요성, spike 일반 우위, K source 일반, SpikeWeave 재현 · 우열, 위치를 넘는 기억, bias 상호작용, 다른 dataset · token 수, ncd를 동등성으로, bar only / reverse bar only를 정확도 우위로, QKs의 Q-only 개입 행동.

**2. contribution에 주는 함의(결정은 사용자; 근거만)**
- C5(pre-reset membrane query)의 "정확도 우위 미확립"을 5 seed로 다시 확인했다. SpikeWeave식 spike Q/K routing 대비 정확도 차이도 보이지 않는다.
- 차별점으로 쓸 수 있는 것은 구조(진입점 하나, analysis 용이성)와 추정 에너지 · parameter 수이고, 정확도는 아니다.

## 확인해 달라
A. 숫자: raw 행과 저장 행에서 C1–C3, 보고 비교 3개, energy, bar, 읽기, label을 직접 다시 계산해 판정기 · 내 재계산과 대조하라. 4 모서리 반올림 규칙(모든 d ±1e−4 %p 함께, 두 energy 반대 ±0.005)이 등록 text와 판정기 code에서 같은지 보라. gate 39 field 비교와 Qs repro note(38 field)의 field 집합이 등록과 같은지 보라.
B. 규칙 준수: 판정기 fail-closed 항목(§5)을 code가 실제로 검사하는지. 등록 뒤 바뀐 것이 있는지. driver가 성공을 무엇으로 판정했는지(`gpu_pool2.sh`의 `DONE(rc=$?)`는 `$(date)` 때문에 늘 0이다; RESULT 수 · SKIP 검사가 driver에 있는가).
C. 내 읽기 0–2: 과잉 주장, 빠진 단서, 틀린 숫자, 틀린 예측 채점(특히 C2 "방향 2–3 / 5"의 뜻, C3 seed 방향 미채점, label 일치 판정 기준). reverse bar only를 "QKs 평균이 높다"로 쓰는 것이 §1 금지를 우회하는가.
D. 02:54 공개: 내가 판정기 전에 RESULT 줄을 본 것이 판정 · 예측 채점의 유효성에 영향을 주는가. 기록에 무엇을 적어야 하는가.
E. energy 0.89× 문장을 paper에 쓸 때 꼭 붙일 단서(attention matmul 제외, syops 추정, q_lif · k_lif가 rho_hippo에 들어감 등).
F. paper에 쓸 수 있는 문장(한국어 + English 한 줄씩)과 쓰면 안 되는 문장. C1 / C5 등급을 바꿀 근거가 되는가.
G. 그 밖에 결과 기록 전에 고쳐야 할 것.

출력 형식: 판정("그대로 사용" / "수정 후 사용" / "사용 불가"), 그다음 P1 / P2 / P3 목록(각 항목에 근거 file:line 또는 숫자), 마지막에 A–G 요약.
