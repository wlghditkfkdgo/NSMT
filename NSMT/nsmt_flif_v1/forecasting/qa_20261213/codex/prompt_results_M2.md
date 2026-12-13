# 결과 감사 요청 (M2): 요청 6의 저장 protocol 재학습(qa13tok0) 결과와 해석, 그리고 재감사 M1 수정분 확인

너는 이 저장소의 감사 에이전트다. **읽기만 한다.** 파일을 만들거나 고치지 않는다. `NSMT/docs/ASSESMENT.md`에 아무것도 덧붙이지 않는다. 결과는 마지막 답(markdown, 한국어 문장 + 영어 paper 용어)으로만 낸다. 내부 약어는 풀어 쓴다. 내 설명을 믿지 말고 파일과 code를 직접 읽는다.

## 대상 (자료는 모두 `/home/yschoi/codex_audit_qa13_20261213/M2/`; 저장소는 이 checkout, HEAD 386767b0f)
1. **`entry_results_draft.md`**: 내가 쓴 결과 항목 초안. `@@M2@@`(네 감사 결과)와 `@@PAPER@@`(논문 초안 갱신)는 아직 채우지 않은 자리다.
2. **판정 출력:**
   - `out_registered/`: pool이 등록판 판정기(사전 등록 commit 1dc0255c7)로 낸 출력.
   - `out_fixed/`: M1 수정 판정기(386767b0f; 이 checkout의 `NSMT/nsmt_flif_v1/forecasting/summarize_qa13_tok0.py`, `summarize_qa13_judge.py`)로 같은 행을 다시 판정한 출력.
3. **원 결과:** `raw/flif-v1-mitbih-tok0.raw.txt`(9행), `raw/flif-v1-mitbih-tok0-repro.raw.txt`(재현 gate 1행). 저장 11 token 비교 대상은 이 checkout의 `NSMT/nsmt_flif_v1/classification/results/{flif-v1-mitbih-rd,flif-v1-mitbih-ctl,flif-v1-mitbih-nqu}/raw.txt`. validation 단계(qa13) 행은 `NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-tok/raw.txt`, 그 판정은 `NSMT/nsmt_flif_v1/forecasting/results/flif-v1-qa13-judge/flif-v1-qa13-decision.json`. 다른 code 시점의 patch 8 저장 run은 `NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-p8/raw.txt`. Spikformer(DE) 행은 qa13 decision JSON의 `mit.cells.D`(bias 없음) / `mit.cells.D1`(relative position bias).
4. **pool log:** `pool.log`(시작 검사, data hash, 환경, gate, 9 run, 판정, ALL DONE).
5. **사전 등록:** `docs/MODI_PROJECT_LOG.md`의 "2026-12-14 02:29 KST — 사전 등록 (qa13tok0 …)" 항목(판정 2절, 사전 예상 4절, 해석 제한 0절). qa13 학습 pool의 사전 등록은 "2026-12-13 16:04 KST — 사전 등록 (qa13 …)" 항목 10절(사전 예상).
6. **M1 수정분:** `m1_fix.diff`(1dc0255c7 → 386767b0f, 판정기 / test / 명령줄 점검기), 수정 기록은 `docs/MODI_PROJECT_LOG.md` "2026-12-14 03:03 KST — 절차 보강" 항목, 네 M1 답은 `NSMT/nsmt_flif_v1/forecasting/qa_20261213/codex/out_recheck_M1.md`. 점검 출력: `test_tok0_output.txt`(61 PASS), `test_judge_output.txt`(82 PASS), `check_cmd_output_m1.txt` + `check_cmd_argv_m1.txt`(명령줄 점검기, 학습 parser로 읽음), `qa13_rejudge_identity.txt`(고친 판정기로 qa13을 다시 판정한 출력과 저장 출력의 sha256).

## 맥락
- 사용자 요청 6(12-12): "MIT-BIH에서 patch 개수를 늘리면 성능이 떨어지는 이유에 제안한 가설들의 원인을 가를 수 있는 실험을 수행하고 이 문제점을 해결할 수 있는 방안을 제시해줘. patch 개수 11개는 우리가 Neocortex의 역할을 주장하기에는 다소 주장을 약화시키는 약점이라고 생각해."
- validation 단계(qa13)는 원인 가르기와 재학습 설정 선택을 validation macro-F1로 했고, lp(patch 32 / stride 4 / 왼쪽 padding 24 = 46 anchor)를 골랐다. 이번 단계는 그 설정과 두 대조(기억 없는, Neocortex 뺀)를 저장 protocol(학습 file 전체, 30 epoch, 마지막 epoch test macro-F1)로 다시 학습한 것이다.
- energy는 syops(synaptic operation 수) 기반 추정치다.

## 확인해 줄 것
1. **숫자:** 초안의 모든 숫자(판정표, model 표, 4절 보고만 비교: validation 대 test 표, Spikformer(DE) 두 판, patch 8 저장 run, 참고값, 발화율, run 시간)가 raw / 판정 출력 / qa13 decision과 맞는가(반올림 포함).
2. **사전 예상 대조:** 3절(02:29 항목 4절 예상)과 7절(16:04 항목 10절 예상)의 "맞음?" 판정이 사전 등록 문장 그대로의 기준으로 맞는가.
3. **해석의 범위:** 0절과 5절의 문장이 등록 규칙("no clear difference"는 같음이 아님, 3 seed 운영 규칙은 유의성 검정이 아님)과 사전 등록 0 · 2절의 해석 제한을 넘는가. 특히 "token을 늘리면 Neocortex 기여가 커진다는 보이지 않음", "validation 단계 신호가 재현되지 않았다", "실용적인 해결책이 아니다", "11 token 설정이 근거를 가진 설정이다", 5절 선택지 (가)의 energy 투영.
4. **빠진 나쁜 소식 / 다른 해석:** 예: 46 anchor의 기억 없는 gap "better"가 seed 하나에 기대는 점, 11 token 저장 비교 대상이 다른 batch(다른 날, 다른 code 시점)에서 학습된 점, validation 대 test의 엇갈림에 대한 다른 설명.
5. **M1 수정 확인:** P1(OUTWARD 바깥 반올림), P2-2(gate strict parse), P2-3(명령줄 점검기가 학습 parser로 읽고 같은 dest의 다른 값 반복을 거절, 같은 값 반복은 허용 — runner가 `--model myModel`을 두 번 넘김), P2-4(test 독립성, 새 suite weight 사례, code_same 1dc0255c7), P2-5(validation 판정의 반올림 상태 전달), P3(환경 기록 예외의 문서화)가 맞게 고쳐졌는가. 새 결함이 있는가. 고친 판정기의 판정이 등록판과 같다는 내 주장(summary byte 동일, JSON은 val_stage 구조만 다름)이 맞는가.
6. **사용자에게 할 답(5절 "요청 6의 판단")이 질문에 맞고, 정직한가.**

## 답 형식
- 판정: "사용" / "고쳐서 사용" / "사용 불가" (항목별: 결과 숫자와 판정, 사전 예상 대조, 해석, M1 수정).
- 지적: P1(결과를 틀리게 말함) / P2(과장, 빠진 검사, 빠진 나쁜 소식) / P3(사소함), 각각 파일:줄 또는 초안 절, 무엇이 문제인지, 고치는 문장.
