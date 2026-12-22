# Codex 결과 감사 BJ — qa24 (X0-M / E27, fix1) 등록 실행 결과

너는 이 프로젝트의 결과 감사자다. 결과 숫자, 판정, 그리고 내(coordinator) 읽기 초안을 독립적으로 검증해 달라. **`NSMT/docs/ASSESMENT.md`에 append 금지.** 어떤 file도 고치지 말고 읽기만 한다. 답은 한국어로 쓰고, paper 용어는 영어로 둔다. (너는 계획 감사 BA와 같은 역할이다. 이번에는 결과 감사다.)

## 무엇이 돌았나
- 사전 등록: `prereg_entry_qa24.md`(log 2026-12-23 01:46 항목 전문; 판정 §6, 보고 §7, 예상 §8, 허용 문장 §9, 한계 §10). 등록 tag `exp/nsmt-flif-neo-20261223-qa24-prereg` = 31639178c.
- 정정(fix1): `fix1_entry_qa24.md`(02:22 항목). 첫 등록 실행이 두 shard 모두 segfault로 결과 0행. bug fix만 하고(판정 규칙 · 지표 · 문턱 · 표본 그대로) tag `exp/nsmt-flif-neo-20261223-qa24-fix1` = 3e3631c06에서 새로 실행.
- 실행: tag에 고정한 전용 worktree(추적 file 변경 0)에서 `GPUS="0 2" bash nsmt_flif_v1/classification/scripts/qa24_x0m_run.sh`. 02:23:41 시작, 03:27:55 "ALL DONE", rc 0. `driver.out`, `log/`(driver.log, preflight, summary, 시험 2개; shard console은 빼고 복사).
- 결과 `results/`: `rows-shard0of2.jsonl`, `rows-shard1of2.jsonl`(각 10행; F 10 + M 10), `readings.json`(판정기 출력). beat · source 결합 npz 10개 `log/joint/`(local 사본; 행에 sha256).
- code `code/`: `qint_eval_x0m.py`(진단 + 판정기), 시험, `qint_eval.py`(qa19 재사용), driver, driver 점검(등록 fix1 tag의 file).
- 내 독립 재계산: `recompute_qa24.py` + `recompute_qa24.out`. 등록 text만 보고 썼다. 위치별 score 합 · mask 수와 원천별 예측 기록에서 직접 합산했다. 판정기 per_seed 값 · verdict · near-threshold · venn 수와 **불일치 0**. M 10개의 뒤 변화(모든 예측 조건, 두 진폭) 정확히 0.

## 판정기 출력 요약 (F, A = 0.3, seed 5개)
| | bias 끔 | bias 켬 |
|---|---|---|
| R G1 / G2 | shown / shown | shown / shown |
| N G1 / G2 | shown / shown | shown / shown |
| 주 판정 | shown | shown |
| N G2r | shown | shown |
| R G3 / N G3 | more / more (5 / 5) | more / more (5 / 5) |
| R G4 / N G4 | higher (4 / 5) / higher (4 / 5) | **mixed (3 / 5)** / **mixed (3 / 5)** |
| natural 행 비율 | 0.283–0.330 | 0.335–0.407 |
| Hn G1 / G2 | shown / shown | shown / shown |
- 크기: N cen 0.078–0.094(끔) / 0.027–0.039(켬); N dz_rel 0.041–0.045 / 0.042–0.048; N flips 44–66 / 23–50; Hn dz_rel 0.015–0.019 / 0.022–0.024. near-threshold 표시 0.
- J(spike 변경) channel 비율 2.8–3.3 % / 2.3–2.9 %. dz N / R 0.854–0.912 / 0.937–0.966; dz C < 0.5 dz R 10 / 10.
- margin 가산성 잔차 비(N) 0.70–0.80 / 0.83–0.88.

## 내 읽기 초안 (감사 대상)
**0. 먼저 나쁜 결과 / 틀린 예상**
- bias 켬에서 G4(I 안 같은 각도 회전 대비 정답 margin)는 R · N 모두 mixed(3 / 5)다. G4 문장은 bias 끔에서만 쓴다. bias 끔의 G4 "higher"도 seed 42에서는 반대(N −0.0058, R −0.0066)다.
- margin 가산성 잔차 비가 0.70–0.88로 크다(예상 < 0.5, 두 설정 모두 틀림). relative · common 두 성분을 따로 넣은 효과의 합이 전체 효과와 크게 다르다. 후속 attention LIF와 그 뒤 계산이 강하게 비가산적이라는 뜻이고, 성분 분해 숫자(venn, Spearman)를 성분별 몫으로 읽을 수 없다는 한계를 더 강하게 만든다.
- natural 행 비율 예상(30–90 %, 모든 seed)은 bias 끔에서 틀렸다(seed 123 29.6 %, 1024 28.3 %). Hn 판정 조건(≥ 1 %)은 충족.
- 이 실험은 qa19 / N64와 같은 checkpoint · beat · 원천 · draw를 쓴 사후 후속 분석이다. 독립 재현이 아니다.
- 예상 채점(§8; 한 칸 = 한 항목, 비 두 개는 두 설정 합친 한 항목): **22 / 26.** 틀린 것: natural 행 비율(끔), 가산성(끔, 켬), G4 higher(켬).

**1. 쓸 수 있는 문장(§9; bias 설정마다, 두 설정 모두 같은 칸)**
- "Changing the graded readout of units with unchanged somatic spikes altered attention scores and some predictions." + "The effect of graded readout changes remained observable after controlling the query norm within each head." + "The relative-score component of these changes was sufficient to alter some predictions." + Hn: "We also observed score changes at positions where all somatic spikes within the examined head remained unchanged." (Hn도 인공 query).
- 한정: "corresponding = the same beat, patch position and channel of the last Neocortex layer"; 같은 표본에서의 사후 후속 분석.
- G3: 두 설정 "more reversals than matched-angle random rotations within I". G4: bias 끔만 "mean correct-class margin higher than the reference (matched-angle random rotation within I)"; 켬 mixed.
- 쓰지 않는 문장 §9 끝 목록 전부. 특히 pre-reset 고유성(m_post = m_pre − θs라 s′ = s이면 Δm_pre = Δm_post), graded > spike, 필요성.

**2. contribution에 주는 함의(결정은 사용자; 근거만)**
- "spike가 그대로인 channel의 graded 값 변화가 attention score와 일부 예측을 바꾼다"는 MIT-BIH 두 bias 설정에서 등록 기준을 통과했다. SpikeWeave처럼 somatic event로 Q/K를 만들면 잃는 정보 경로가 우리 모델에서는 실제로 쓰인다는 관찰 근거다(접근 경로의 존재).
- 그러나 qa29(E30)에서 같은 MIT-BIH 11 token 설정의 정확도 비교는 F − Qs +0.25 %p(no clear difference), F − QKs −0.04 %p였다. 그래서 "graded 경로가 쓰인다"와 "정확도를 높인다"를 분리해 써야 한다.

## 확인해 달라
A. 숫자: rows에서 G1–G4, G2r, Hn, natural 행 비율, J 비율, 비 두 개, 가산성 · Spearman · venn을 직접 다시 계산해 판정기 · 내 재계산과 대조하라. 특히 (i) G2의 뒤집힘이 `n_flip`(동점 허용)인지 `n_flip_notie`인지 등록 text와 code가 같은지, (ii) G4 seed 값이 원천 7개 같은 무게 평균인지, (iii) natural 행 비율의 분모가 "주 진폭, 뒤 위치 head 행"인지.
B. 규칙 준수: 판정기가 §5 점검(fail-closed)과 §6 규칙을 code에서 하는가. fix1이 등록 범위(bug fix만)를 지켰는가(fix1 항목 §2 · §6과 code 비교). driver가 shard 실패를 잡는가.
C. 내 읽기 0–2: 과잉 주장, 빠진 단서, 틀린 숫자, 틀린 예상 채점(한 칸 = 한 항목 해석; "R G1 / G2"가 한 항목인지 두 항목인지). bias 끔 G4 seed 42 반대 방향을 적는 방식.
D. 가산성 잔차 0.70–0.88의 해석: 내가 쓴 "강하게 비가산적"이 맞는지, 다른 설명(경쟁 class 변화, float32 주입 오차, margin 정의)이 있는지. 이것이 N_rel G2r 문장("sufficient to alter some predictions")의 해석에 주는 제약.
E. qa29(E30)와 함께 읽을 때 paper에 쓸 수 있는 문장(한국어 + English 한 줄씩)과 쓰면 안 되는 문장. C1 / C5 문장이나 등급을 바꿀 근거가 되는가.
F. 감사 범위 한계: checkpoint는 네 환경에서 못 볼 수 있다. npz 10개는 `log/joint/`에 있다.
G. 그 밖에 결과 기록 전에 고쳐야 할 것.

출력 형식: 판정("그대로 사용" / "수정 후 사용" / "사용 불가"), 그다음 P1 / P2 / P3 목록(각 항목에 근거 file:line 또는 숫자), 마지막에 A–G 요약.
