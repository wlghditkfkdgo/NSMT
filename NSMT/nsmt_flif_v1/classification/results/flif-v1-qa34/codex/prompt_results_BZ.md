# Codex 감사 BZ — qa34 / E36 (C-i) 결과 감사 (read-only)

**규칙:** read-only. 어떤 파일도 만들거나 고치지 마라. `NSMT/docs/ASSESMENT.md`에 append 금지(이 폴더 밖 어떤 파일에도 쓰지 마라). GPU 작업이나 학습 · 평가를 실행하지 마라. 계산이 필요하면 `/home/yschoi/.conda/envs/snn_recall/bin/python -I -B`(표준 library)로 `in/` 파일을 읽기만 하라(`LD_LIBRARY_PATH=/home/yschoi/.conda/envs/snn_recall/lib`). 답은 한국어로, paper 용어는 영어 그대로. 근거는 `in/` 안 파일의 파일명 + 행 번호(또는 JSON key 경로)로 인용하라. 추측은 "추측"이라고 표시하라. 확인하지 못한 것은 "미확인"이라고 표시하라.

## 배경

- 모델 F(`rd_pop_lif_memd`): Neocortex(population LIF, token당 1 step) 마지막 층 soma reset 전 membrane → `q_bn` → attention query(graded). key · value = hippocampus spike(같은 token을 T_h = 4번 반복). attention block 하나, softmax 없음.
- 모델 D(`spkall_lif`, Spikformer(DE)): query도 spike. head pooling은 mean.
- 둘 다 relative position bias 끔, position embedding 없음.
- C-i = Codex BP(`in/context/out_BP.md` 520–575행 A3-b, 1012–1094행 우선순위 1)의 학습 없는 평가 시점 개입. 계획 감사는 너의 이전 감사 BW(`in/context/out_plan_BW.md`, "수정 후 승인")였고 모두 반영해 등록했다.
- 사전 등록 항목: `in/prereg_entry_qa34_1159.md`(docs/MODI_PROJECT_LOG.md 2026-12-24 11:59 항목 발췌; §5 gate, §6 판정 규칙, §7 문장, §8 예상, §10 공개, §12 한계). 등록 commit = tag `exp/nsmt-flif-neo-20261224-qa34-prereg` = 25d08bfb8965d617f2aa20ae47d5516732c14a44.
- 실행: 12-24 12:00:33–12:06:05, driver "ALL DONE", judge rc 0. 산출물은 `in/results/`(행 20개 `rows/*.json`, `decision.json`, `summary.md`, `rows.sha256`, hash log, jobs, pool log). code는 `in/code/`(등록 commit 그대로).
- 저장 기준값(판정과 독립 확인용): `in/stored/`(SHD `shd_qa30_raw.txt`; MIT-BIH 각 저장 run의 `final+result.csv` 사본과 `mitbih_stored_dirs.txt`의 원래 경로, suite `raw.txt` 3개).
- 내 독립 재계산: `in/recompute/recompute_qa34.py`와 출력 `recompute_qa34_out.txt`. **한계:** eval script, judge, 재계산 script를 모두 같은 저자(나)가 썼고, 재계산은 judge 출력을 읽은 뒤 썼다.
- 내 결과 기록 초안: `in/qa34_results_entry_draft.md`(아직 기록 안 함; 사용자에게 보일 기준 표 §2.2 포함).

## 감사 질문

### Q1. 실행 정합
- 20개 행이 등록 schema · gate 집합(MIT-BIH F 28, D 76, SHD F 30, D 78)을 갖고 모두 True인가. smoke False, eval_sha = 등록 commit, n, 행 hash = `rows.sha256` = hash log, pool log의 job 20 / 20 rc 0 · 각 1번.
- full 조건이 저장 RESULT를 재현하는가(`in/stored/`와 대조; MIT-BIH ≤ 1e-6, SHD 정답 수 같음 · macro-F1 ≤ 5e-7).
- mask · permutation · donor가 task 안에서 같고 등록 pin과 같은가.

### Q2. 판정 재현 (네 parser로 직접)
- `rows/*.json`만으로 J1, J2, 칸 label, J4, 보고용 J3 · draw별 · leave-one-draw-out · F − D, 예상 P1–P7 채점을 등록 규칙 문장(§6, §8)대로 다시 계산하고 `decision.json`과 대조하라. SHD는 정확한 분수로. 불일치는 모두 적어라.
- 경계 보류(withheld)에 걸릴 만한 값이 있는가.

### Q3. 내 재계산의 정확성과 독립성
- `recompute_qa34.py`가 judge를 import · 복사하지 않았는가, 규칙 문장과 다르게 구현한 곳이 있는가, 대조가 빠뜨린 decision.json 항목이 있는가.
- 독립성 한계 서술(초안 §0, §4)이 충분한가.

### Q4. 해석 (초안 `in/qa34_results_entry_draft.md`)
- 요약 · §0 · §2 · §5 · §6 · §9의 문장이 등록 §6 · §7과 BW의 문장표 범위를 넘는가. 특히:
  1. J2 "causal higher shown"(causal이 matched random보다 덜 해로움)의 해석. "같은 row별 연결 수에서도 어떤 key가 남는지에 따라 지표가 달랐다"까지가 맞는가, 더 줄여야 하는가.
  2. BP 판정 문장("causal이 matched random보다 일관되게 나쁘면 선택적 중요성 지지")과의 연결, "어느 칸에서도 지지 조건이 나오지 않았다"는 서술.
  3. F − D 비교(J1 하락이 F에서 작음; §2.2의 조건별 F − D 차이)의 허용 범위.
  4. J4와 SHD의 최근성 · 무음 혼입(R_q > R_q_other at d = 75 · 99, 거리 변화, swap R_q)의 서술.
  5. 기준 표 §2.2(저장 · full · causal · random)의 정확성과 표기.
  6. 함의 §6(C-ii와의 관계, C1 · C5 등급 불변)의 범위.
- 예상 채점 서술(§3), "P3의 무게가 작다", F 발화에 대한 서술 예상, P5 가정 오류 서술이 정확한가.
- 초안의 수치를 `rows/*.json`, `summary.md`, `decision.json`과 대조해 틀린 수가 있으면 모두 적어라.

### Q5. 누락
- 결과 기록에 반드시 있어야 하는데 빠진 사실 · 한계 · 공개가 있는가.

## 출력 형식
1. 첫 줄: 판정("그대로 사용" / "수정 후 사용" / "사용 불가")과 P1 / P2 / P3 개수.
2. 지적마다: 번호, 등급(P1 = 판정 · 핵심 수치 · 주장을 바꿈, P2 = 기록 전에 고쳐야 함, P3 = 문서 정밀도), 근거(파일 + 행 / key), 문제, 수정안(바꿀 문장은 바꾼 문장으로).
3. Q2의 재계산 결과 요약(대조한 항목 수, 불일치 수).
4. 마지막: "기록 전에 반드시 고칠 것" 목록.
