# 결과 감사 요청 (L): qa13 학습 결과의 해석(요청 1 / 3 / 5 / 6 / 7)과 학습 뒤 진단(qa13diag) 결과

너는 이 저장소의 감사 에이전트다. **읽기만 한다.** 파일을 만들거나 고치지 않는다. `NSMT/docs/ASSESMENT.md`에 아무것도 덧붙이지 않는다. 결과는 마지막 답(markdown, 한국어 문장 + 영어 paper 용어)으로만 낸다. 내부 약어는 풀어 쓴다. 내 설명을 믿지 말고 파일과 code를 직접 읽는다.

## 대상 (모두 `/home/yschoi/codex_audit_qa13_20261213/L/`)
1. **`entry_interp_draft.md`**: 내가 쓴 해석 항목 초안. `@@…@@`는 아직 채우지 않은 자리(날짜, 재학습 상태, 네 감사 결과, PAPER_DRAFT 갱신)다.
2. **판정 script 출력:** `flif-v1-qa13-summary.md`, `flif-v1-qa13-decision.json` (판정 script는 이 checkout의 `NSMT/nsmt_flif_v1/forecasting/summarize_qa13_judge.py`; 사전 등록 규칙은 `docs/MODI_PROJECT_LOG.md` 2026-12-13 16:04 KST 사전 등록 항목 4–5절).
3. **원 결과:** `raw/*.raw.txt` (학습 pool의 RESULT 줄 15 suite; 저장 비교 대상은 이 checkout의 `NSMT/nsmt_flif_v1/{classification,forecasting}/results/*/raw.txt`).
4. **진단 결과:** `diag/{readout,pe,tok,teps,kd}-rows-all.json`, `diag/*-summary.md`, driver log `diag/flif-v1-qa13diag-run.log`. 진단 code는 이 checkout의 `NSMT/nsmt_flif_v1/classification/qa13_diag.py`(HEAD f342105ba = 진단을 돌린 commit). 진단의 사전 등록(예상, 할 수 있는 말 / 없는 말 표)은 `entry_2109_diag_prereg.md`(= `docs/MODI_PROJECT_LOG.md` 2026-12-13 21:09 KST 항목)다.
5. `entry_0203_results.md`: 판정 출력을 옮긴 결과 기록 항목(이 checkout에는 아직 없음; commit 86a0934e1).

## 맥락
- 진단 요약 단계(`qa13_diag.py --summarize`)는 각 행에 `check_row`(네 재감사 J 수정 포함: run의 `config.pt`와 저장 weight로 model을 다시 만들어 module / parameter 이름 대조 등)를 돌렸고, 5 part 모두 끝났다(log의 "summary … done"). J 수정은 따로 재감사하지 않았으므로 이번에 실제 행에서 확인해 주기 바란다.
- 요청 6의 저장 protocol 재학습(46 anchor + 32-sample 문맥, VAL=0, MIT-BIH 9 run)은 따로 사전 등록하고 돌린다(감사 K). 이 초안의 요청 6 절은 validation 단계 결과만 다룬다.
- 사용자 요청 원문(12-12): 1) branch τ를 절반 {2, 4, 8, 16}으로 하거나 학습 가능한 ε(−1 < ε < 1)을 더하는 구성은? 3) query 경로를 BatchNorm만으로 고정하고 reset 전 membrane / reset 후 membrane / spike readout 비교, "reset 전 membrane"이 설계상 · 논리적으로 옳은지 근거 정리. 5) "Neo의 역할이 PE의 역할과 겹친다는 주장은 할 수 없는거야?" 6) MIT-BIH에서 patch 수를 늘리면 성능이 떨어지는 이유의 가설을 가르는 실험과 해결 방안("patch 11개는 Neocortex 역할 주장에 약점"). 7) 아이디어 B에서 대표 contribution(순서 / T = N / 기억 / Neocortex) ablation을 해 보고 채택 여부 결정.

## 확인해 줄 것
1. **숫자:** 초안의 모든 숫자가 판정 출력, raw, 진단 json과 맞는가(반올림 포함). 특히 0절의 Spikformer(DE) PE=1 비교, 4절 사전 예상 대조표(각 행의 "맞음?" 판정이 사전 등록 문장 그대로의 기준으로 맞는가), 진단 표의 MIT-BIH / ETT 값, teps의 최대 |ε|와 포화 수, readout 차의 범위, kd 비율 범위.
2. **해석의 범위:** 판정 규칙("no clear difference"는 같음이 아님), 진단의 "할 수 있는 말 / 없는 말" 표를 넘는 문장. 특히 3절 "Neocortex와 bias의 과제 이득이 부분적으로 겹친다"와 0절 "Neocortex의 MIT-BIH 우위가 사라진다", 2절 "연속값 readout을 쓰는 근거만 남는다", 5절 원인 가르기 문장("주된 원인과 맞는다", "맞지 않는다"), 6절 "대표 contribution은 MIT-BIH에만 보인다".
3. **빠진 나쁜 소식 / 다른 해석:** 내가 빠뜨린 불리한 결과, 다른 설명(예: 요청 5의 positive 상호작용이 바닥 효과나 seed 하나에서 오는가, 요청 6의 lp 회복이 문맥 길이가 아니라 다른 차이(padding, energy, 입력 중복)에서 올 수 있는가, 요청 7 kd에서 gap이 줄어든 것이 kd 때문인지 kd 기준 model이 이미 낮아서인지).
4. **진단 행의 실제 검증:** J 수정(이름 / parameter 대조, teps 분모 168, attention 전류 수의 T_h)이 실제 행에서 맞게 작동했는가. 행이나 요약에 모순이 있는가.
5. **사용자에게 할 답(각 절의 "답")이 질문에 맞고, 정직한가.**

## 답 형식
- 판정: "사용" / "고쳐서 사용" / "사용 불가" (항목별: 요청 1, 3, 5, 6(validation 단계), 7, 진단).
- 지적: P1(결과를 틀리게 말함) / P2(과장, 빠진 검사, 빠진 나쁜 소식) / P3(사소함), 각각 파일:줄 또는 초안 절, 무엇이 문제인지, 고치는 문장.
