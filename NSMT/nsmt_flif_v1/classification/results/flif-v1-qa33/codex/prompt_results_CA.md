# Codex 감사 CA — qa33 / E35 결과 감사 (read-only)

**규칙**
- read-only다. 어떤 파일도 만들거나 고치지 마라.
- `NSMT/docs/ASSESMENT.md`에 append 금지. 이 폴더 밖 어떤 파일에도 쓰지 마라.
- GPU 작업, 학습, 평가를 실행하지 마라. CPU에서 python으로 `in/` 파일을 읽고 다시 계산하는 것은 허용한다. 표준 library만 쓰고, 결과는 화면에만 출력한다.
- 답은 한국어로 쓰고 paper 용어는 영어 그대로 둔다.
- 근거는 `in/` 안의 파일명과 행 번호로 인용한다. 추측은 "추측", 확인하지 못한 것은 "미확인"이라고 표시한다.

## 배경

- **qa33 / E35**는 사전 등록된 재학습이다. 등록 문서는 `in/prereg_entry_qa33_1251.md`이고, §6의 "judge docstring이 정본"이다. 네 부분이다.
  - (A) Hippocampus 반복 T_h 1 / 2: F · D, MIT-BIH + SHD.
  - (B) SHD relative position bias: F / D.
  - (C) SHD causal attention mask: F / D.
  - (K) MIT-BIH K_m / K_ms: key = Neocortex membrane, graded / key LIF spike.
- **model**
  - F = `rd_pop_lif_memd`. pop LIF Neocortex의 reset 전 membrane → q_bn → query이고, key · value는 Hippocampus spike다.
  - D = `spkall_lif`, Spikformer(DE).
- **run 결과:** gate 4개 PASS, 본실험 70 run, RESULT 70 / 70, judge rc 0 / 0 / 0(`in/out/qa33_pool_log.txt`).
- **비교 기준 행:** SHD F4 / D4 = 저장 qa30 행(`in/raw/shd_qa30_stored_raw.txt`). MIT-BIH F4 / D4 = 저장 행 `rd` / `r1` / `qa15t`.
- **내가 한 것**
  - 독립 재계산: `in/mine/recompute_qa33.py`, 출력 `in/mine/recompute_qa33_out.txt`. judge를 import하지 않는다.
  - 판독 초안: `in/mine/qa33_results_draft.md`.
  - baseline 비교 표: `in/mine/baseline_table_qa33.py` / `.md`. 저장 행만 쓰고, 등록 판독만 인용한다.
- **파일 위치**
  - judge code: `in/judge/`
  - judge 출력: `in/out/`
  - 원 RESULT 행: `in/raw/`. baseline 표가 읽는 suite는 `in/raw/baseline_suites/<suite>/raw.txt`다.
  - 74 run의 text artifact 사본: `in/runs/`(neuron_energy.csv, final+result.csv, best_log_0.csv, logargs.txt 등).
  - 사전 예상: `in/predictions_qa33.md`.

## 질문

**Q1. 수치.** judge 출력의 모든 비교를 원 행에서 독립적으로 다시 계산해 일치하는지 확인하라.
- 대상 항목: per-seed 값, 평균, 부호 수, verdict, energy 비, bar A / B, 판독, interaction, MIT-BIH 4-corner, energy corner, K_ms 발화, rho_hippo, MAC.
- 행 선택이 맞는지 확인하라.
  - SHD 조건 key: `cond` / `pe` / `causal` / `hippo_T`.
  - MIT-BIH 조건 key: `cond` / `ht` / `sha`.
  - 저장 행이 등록 suite · sha · seed에서 왔는지.
- 내 재계산의 행 선택 · 규칙 구현에 구멍이 있으면 지적하라. 예: 다른 key가 붙은 행이 섞일 가능성.

**Q2. 등록 준수.** judge의 규칙 · label 정의가 등록 §6과 같은지 확인하라. 특히 다음을 보라.
- SHD 정답 수 기반 판정과 energy 경계에서 bar만 보류하는 처리.
- bias_label / causal_label의 result 값 집합과 판독 · bar 분리.
- key_label의 활동 gate.
- cost label의 MAC 범위 조건.
- 예상 채점 규칙(verdict와 range를 따로 센다).

내 재계산 첫 판의 causal_label 축약(판독 'bar only'를 label로 씀)이 틀렸다는 내 결론이 맞는지도 확인하라.

**Q3. 판독 과장 · 누락.** `in/mine/qa33_results_draft.md`의 각 문장이 수치와 등록 규칙이 허락하는 범위 안에 있는지 보라. 특히 다음을 보라.
- A: SHD T_h 1 "비용 0.40배, 뚜렷한 손실 없음"의 범위.
- A: MIT-BIH "T_h 1 / 2 근거 없음".
- A: T_h 4 shown → T_h 1 / 2 bar only를 "우위 감소"로 읽지 않은 처리.
- B / C: "D가 bias / mask로 오른다", "평균 7.41 → 4.43".
- §5 contribution 문장: "F만이 주는 이득은 쓸 수 없다", "같은 설정끼리 F > D(5 설정)".
- K: "두 과제 모두 membrane key 이득 없음". SHD는 qa32의 다른 batch다.

빠진 나쁜 소식, 혼입, 대안 설명이 있으면 지적하라. 예:
- 저장 F4 / D4가 다른 batch에서 왔다는 점(SHD gate는 1 epoch).
- causal mask가 허용 연결 수를 줄이는 정규화일 가능성.
- seed 분산.
- SHD checkpoint 선택(화자 9 validation)이 T_h · bias · mask 조건마다 다른 epoch를 고를 가능성.

**Q4. baseline 표.** `in/mine/baseline_table_qa33.md`를 확인하라.
- 새 행(F1 / F2 / D1 / D2 / K_m / K_ms / Fb / Db / Fc / Dc)과 "설정별 F − D" 표의 수치가 원 행과 맞는지.
- 행 선택 필터(ABSENT key)가 정확한지.
- 등록 판독 인용이 qa33 judge 출력과 맞는지. 특히 Fb / Fc 행의 "반대 방향" 표기와 F − D1 / D2의 '보고만'.

**Q5. 예상 채점과 공개.** 예상 채점(judge의 predictions 표)이 `in/predictions_qa33.md`와 등록 채점 규칙대로인지 확인하라. 초안 §3의 틀린 예상 목록이 완전한지도 확인하라.

**Q6. 운영 기록.** 초안 §6(qa35 첫 시작 STOP과 qa31 sleep process 종료)의 기록이 충분하고 정확한지 보라. `in/`에는 qa35 log가 없으므로 문장 수준에서만 본다.

## 출력 형식

1. 판정: "그대로 사용" / "수정 후 사용" / "사용 불가".
2. 지적 목록 표: ID(CA-01…), 등급 P1 / P2 / P3, 근거(파일:행), 지적, 권고 수정.
   - P1: 수치 · 판정 오류, 등록 위반, 결론을 바꾸는 과장.
   - P2: 표현 · 한계 · 누락.
   - P3: 사소함.
3. Q1 재계산 대조 요약: 몇 항목을 비교했고 몇 개가 일치했는지.
4. 초안에 넣을 수정 문장 제안(있으면).
