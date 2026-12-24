# Codex 감사 CB — qa35 / E37 결과 감사 (read-only)

**규칙**
- read-only다. 어떤 파일도 만들거나 고치지 마라.
- `NSMT/docs/ASSESMENT.md`에 append 금지. 이 폴더 밖 어떤 파일에도 쓰지 마라.
- GPU 작업, 학습, 평가를 실행하지 마라. CPU에서 python으로 `in/` 파일을 읽고 다시 계산하는 것은 허용한다. 표준 library만 쓰고, 결과는 화면에만 출력한다.
- 답은 한국어로 쓰고 paper 용어는 영어 그대로 둔다.
- 근거는 `in/` 안의 파일명과 행 번호로 인용한다. 추측은 "추측", 확인하지 못한 것은 "미확인"이라고 표시한다.

## 배경

- **qa35 / E37**은 사전 등록된 재학습이다(dendrite 제안 2단계). 등록 문서는 `in/prereg_entry_qa35_1450.md`(§6 등록 규칙, §7 예상, §10 한계)이고, 예상 파일은 `in/predictions_qa35.md`(원문 11:01 / 11:43 + addendum 12:38 · 13:10 · 13:55 · 14:32; 채점 기준은 12:38 표, 해석은 13:55 · 14:32)다.
- **model**
  - F = `rd_pop_lif_memd`(MIT-BIH) / `F`(SHD): pop LIF (나) Neocortex, query = q_bn(soma의 reset 전 membrane), key · value = Hippocampus spike.
  - Q0 / Q1 / Q2 = qa31 1단계(soma 유지; Q1 = BN(W1 · branch 4개 state), Q2 = Q1 + query LIF). 저장 행.
  - S2 = soma 없는 Neocortex(모든 site에서 τ 4 / 8 / 16 / 32 branch가 각자 발화 · subtract reset; 공유 W_i + branch별 BN; query = q_bn(Linear(4D, D)(마지막 site 4 branch의 reset 전 membrane)), graded). S2q = S2 + query LIF. MIT-BIH cond `rd_pop_lif_memd_dend` / `_dendq`, SHD cond `S2` / `S2q`.
- **run 결과:** gate 2 PASS, 본실험 20 run, RESULT 20 / 20, judge rc 0 / 0 / 0(`in/out/qa35_pool_log.txt`). EFF(시간 + 메모리) 공식 attempt 1(`in/eff/flif-v1-qa35-eff-a1/`, log `in/out/qa35_eff_log.txt`; 17:36:44의 첫 STOP은 내 tool shell을 학습 process로 잡은 거짓 STOP이고 예약 없음), 효율 공동 보고서 `in/out/flif-v1-qa35-eff-joint/`.
- **비교 기준 행:** `in/raw/stored/<suite>/raw.txt`. MIT-BIH F = `flif-v1-mitbih-rd`(seed 42 / 7 / 2026, sha ebcf18399) + `flif-v1-mitbih-qa15t`(123 / 1024, 6de61f99b); Q0 / Q1 / Q2 = `flif-v1-mitbih-qa31t`(a35181d8b). SHD F / D / L = `flif-v1-shd-qa30`(72a795f44), Q0 / Q1 / Q2 = `flif-v1-shd-qa31`(a35181d8b). 새 행: `in/raw/mitbih_qa35t_raw.txt`, `in/out/flif-v1-shd-qa35/raw.txt`(sha 81f03ddc9).
- **내가 한 것**
  - 독립 재계산(정확도): `in/mine/recompute_qa35.py`, 출력 `in/mine/recompute_qa35_out.txt`. 효율: `in/mine/recompute_qa35_eff.py`, 출력 `in/mine/recompute_qa35_eff_out.txt`. judge를 import하지 않는다. 정확도 script는 run 폴더의 `log/neuron_energy.csv`를 원 경로(/dev/shm/…)에서 읽는다. 같은 파일의 사본이 `in/runs/<suite>__<tag>_seed<s>/neuron_energy.csv`에 있다(22 run, `run_dir.txt` = 원 경로).
  - 결과 entry 초안: `in/mine/qa35_results_entry.md`(시각 HH:MM은 최종 기록 때 채움; §9는 이 감사 뒤 채움).
  - PAPER_DRAFT 변경 계획: `in/mine/paper_draft_v066_changes.md`(주장 문장 · 등급은 바꾸지 않는다는 사용자 지시가 있다; §5 E37 행, §6 N80 행, 근거 목록, 버전 줄, §8 이력만).
  - baseline 비교 표: `in/mine/baseline_table_qa35.py` / `.md`(저장 행만; 등록 판독만 인용). 표가 읽는 suite는 `in/raw/baseline_suites/<suite>/raw.txt`.
- judge code: `in/judge/`(summarize_qa35_mitbih.py, summarize_qa35_shd.py, summarize_qa35.py, qa35_efficiency.py, qa35_driver.sh). 1단계 qa31 판독: `in/out/qa31_shd_summary.md`, `in/out/qa31_mitbih_summary.md`.

## 질문

**Q1. 수치.** judge 출력의 모든 비교를 원 행에서 독립적으로 다시 계산해 일치하는지 확인하라.
- 정확도: G1 / G2 / G3, 보고만 비교(MIT-BIH 5개, SHD 7개), interaction 2개, per-seed 값, 평균, 부호 수, verdict, energy 비, bar A / B, 판독, MIT-BIH 4-corner, SHD energy corner, label 6개, 공동 label.
- 활성: 세 site + S2q query LIF의 test 발화(neuron_energy.csv), 범위 [0.001, 0.5], kind / path / T / neurons_per_sample.
- 효율: `in/eff/flif-v1-qa35-eff-a1/measurements.jsonl`과 `workers/*.json`에서 비 72개와 label 24개, "둘 다 lower" 판정.
- 행 선택이 맞는지(저장 행이 등록 suite · sha · seed에서 왔는지, 새 행이 조건별 5 seed인지) 확인하라. 내 재계산의 행 선택 · 규칙 구현에 구멍이 있으면 지적하라.

**Q2. 등록 준수.** judge의 규칙 · label 정의 · 공동 label 표가 등록 §6과 같은지 확인하라. 특히 다음을 보라.
- not supported 판정(한 과제 reversed)과 "not shown이면 시간 + 메모리로 판단" 규칙의 관계.
- 효율 label(≤ 0.95 / ≥ 1.05 모든 반복)과 E3 MIT-BIH 추론 peak 0.9504 → similar.
- EFF 공식성: OFFICIAL marker, verify, events.jsonl · DRIVER_STATUS 없음. 첫 거짓 STOP이 attempt 번호를 쓰지 않았는지(log에서 확인 가능한 범위).

**Q3. 판독 과장 · 누락.** `in/mine/qa35_results_entry.md`의 각 문장이 수치와 등록 규칙이 허락하는 범위 안에 있는지 보라. 특히 다음을 보라.
- §0.1 seed 42 제외 분해(−0.953)를 넣은 방식.
- §0.3 "query LIF 방향이 1단계와 반대" · interaction 해석, G3 shown이 seed 붕괴에 기대는 정도.
- §0.5 "energy는 soma를 없애도 줄지 않는다", "발화가 적다 = energy가 적다가 성립하지 않는다".
- §3 효율 읽기(E2 / E3 시간 감소의 구현 경로 해석, peak memory 원인 서술, SHD E1 반복 2 0.8019).
- §6 쓸 수 있는 문장, §7 함의(F 유지 근거, C4 "검토한 대안", query 형태 서술)가 과장인지.
- 빠진 나쁜 소식, 혼입, 대안 설명(예: SHD 저장 행 batch 차이, checkpoint 선택 epoch 차이, S2의 무발화 unit 비율, branch별 BN이 parameter를 재배치한 것, MIT-BIH의 VAL=0)이 있으면 지적하라.

**Q4. 예상 채점.** `in/mine/qa35_results_entry.md` §4의 채점이 `in/predictions_qa35.md`의 채점 기준(12:38 표, 13:55 · 14:32 해석)대로인지 확인하라. 특히 P5(AND), P6(τ 32 N/A), P7(구간 4개), P8(조작화), P10–P13, blind 정도 표기.

**Q5. PAPER_DRAFT 계획과 baseline 표.** `in/mine/paper_draft_v066_changes.md`의 N80 행 수치 · 문장이 결과와 맞는지, 주장 문장 · 등급을 바꾸지 않는지 보라. `in/mine/baseline_table_qa35.md`의 새 행(S2 / S2q, qa35 등록 비교 표, 시간 + 메모리 표)이 원 행 · judge 출력과 맞는지, 등록 판독 인용(특히 SHD S2 행 "reverse bar only … F가 높고 F의 energy가 S2의 1.5배 이하")이 맞는지 확인하라.

**Q6. 논문 작성 관점.** 이 결과가 논문의 contribution 서술에 주는 시사점을 짧게 정리하라(예: soma 없는 대안을 ablation으로 쓸 수 있는 범위, graded vs spike query 서술, 발화율 vs syops energy 서술, wall-clock 결과를 쓸 수 있는 범위). 주장 문장 · 등급은 바꾸지 말고, "쓸 수 있음 / 쓰지 않음" 수준으로 답하라.

## 출력 형식

1. 판정: "그대로 사용" / "수정 후 사용" / "사용 불가".
2. 지적 목록 표: ID(CB-01…), 등급 P1 / P2 / P3, 근거(파일:행), 지적, 권고 수정.
   - P1: 수치 · 판정 오류, 등록 위반, 결론을 바꾸는 과장.
   - P2: 표현 · 한계 · 누락.
   - P3: 사소함.
3. Q1 재계산 대조 요약: 몇 항목을 비교했고 몇 개가 일치했는지.
4. 초안에 넣을 수정 문장 제안(있으면).
5. Q6 답.
