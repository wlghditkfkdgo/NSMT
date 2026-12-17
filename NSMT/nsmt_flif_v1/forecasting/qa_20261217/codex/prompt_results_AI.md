당신은 이 연구의 독립 결과 감사자다. 파일을 만들거나 고치지 말고 읽기만 하라. NSMT/docs/ASSESMENT.md에 append 금지. 모든 입력은 현재 폴더 `in/` 아래에 있다.

## 배경

- 실험 qa20 / E22: 원래 NSMT의 종료 · 평가 규칙 (b)(early stopping patience 2, epoch당 validation 1회, 학습이 멈춘 epoch의 마지막 weight로 test)를 최종 ETT recipe에 적용했다. 조건은 F8(pop LIF (나)) / F8y(+SpikF step loss) / D8(Spikformer(DE)) / D8y, ETTh2 / ETTm2 × H96 / H720 × seed 42 / 7 / 2026 / 123 / 1024 = 80 run과 재현 gate 2개다.
- 사전 등록 항목: `in/prereg_entry.md`. 판정 규칙(5절), 보고(6절), 예상과 채점(8절), 한계(10절)가 여기 있다. 당신은 이 등록의 계획 감사 AH도 했다(그 지적은 이 항목 14절에 반영됨).
- 결과: `in/qa20orig_raw.txt`(80행), `in/qa20repro_raw.txt`(gate 2행), 판정기 출력 `in/qa20_summary.md`, `in/qa20_decision.json`, 판정기 `in/summarize_qa20.py`, pool log `in/qa20_pool_log.txt`.
- 규칙 (a) 행(보고용 비교): F8 / D8은 `summarize_qa18.load_stored`가 고르는 저장 행이다. 그 함수와 선택 규칙(`STORED`, `match`, 학습 sha, seed 42 / 7 / 2026, content hash)은 `in/summarize_qa18.py`에 있고, 원본 raw는 `in/stored_a/`(파일 이름의 `__`는 `/`)에 있다. F8y / D8y는 `in/qa18sync_raw.txt`(파일 sha256 9befd69f…).
- 내 독립 재계산: `in/recompute_qa20.py` + 출력 `.txt`(decision.json과 259개 값 비교, 불일치 0). 결과 뒤 탐색: `in/extra_qa20.py` / `.txt`, `in/spread_qa20.py` / `.txt`.
- 학습률 출력 순서 확인용: `in/train_forecast_360_420.py.txt`(train_forecast.py 360–420행), `in/stdout_D8_ETTm2_H96_seed7.txt`.
- 결과 항목 초안: `in/draft_results_entry.md`. 이것이 감사 대상의 중심이다.

## 할 일

1. **숫자 독립 재계산.** raw 행에서 직접(판정기와 내 재계산 code를 쓰지 말고) 등록 S1 / S2 / S4의 R, 낮은 쌍 수, MSE · MAE margin, energy 비와 두 판정, 4 모서리 반올림 보류 여부를 다시 계산하라. 보고 보기(3-seed, 새 seed, 최저 weight, S5, S3), 칸별 평균 r, 학습 epoch, 규칙 (a) 대 (b) 표와 (a)의 S1 / S2 / S4 / S5를 가능한 만큼 다시 계산하라. 초안의 모든 숫자와 대조하라.
2. **gate와 실행 점검.** gate 2행이 저장 qa18sync 행과 time_s · sha · dir 말고 같은지, 80행의 sha · 고정값 · field 집합이 등록과 맞는지 확인하라.
3. **판정과 label.** 등록 5절의 S1 label 우선순위와 예상 채점(8절) 규칙대로 결과가 나왔는지 확인하라. 특히 S1(R −0.984 %, 17 / 20, bar pass)의 label과 P1 · P4 채점.
4. **학습률 감소 1건.** stdout과 code 순서로 "줄어든 학습률로 학습한 epoch 0"이 맞는지 확인하라.
5. **초안의 해석 감사.** 0–9절의 문장이 숫자와 등록 규칙을 넘어서 말하는지 보라. 특히:
   - 문턱 근처 S1을 다루는 방식(과소 · 과대 모두)
   - 6절 탐색적 관찰(마지막 / 최저 weight 분해, seed 퍼짐, 네 보기의 방향 일관성)의 표현과 단서
   - 7절 "말할 수 있는 것 / 없는 것"
   - 8절 checkpoint 규칙 추천과 step loss 추천이 근거에 비해 공정한지, 빠진 반대 근거가 있는지
   - 나쁜 소식과 틀린 예상이 먼저, 충분히 드러나는지
6. 빠진 점검이나 보고가 있으면 적어라. 추가 학습 run이 필요한지도 판단하라(필요 없으면 그렇게 적어라).

## 출력 형식 (한국어)

- 첫 줄: "그대로 사용" / "고친 뒤 사용" / "사용 불가" 중 하나.
- 재계산 결과 요약(무엇을 몇 개 맞췄는지, 불일치).
- P1(결론을 바꾸거나 틀린 것) / P2(중요한 보완) / P3(문구)로 나눠, 각 항목에 위치(파일과 절 · 줄), 근거, 고칠 문장을 적어라.
