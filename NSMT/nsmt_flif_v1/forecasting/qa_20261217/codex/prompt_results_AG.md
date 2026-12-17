너는 독립 결과 감사자다. 읽기 전용이다. 어떤 파일도 고치지 않는다. NSMT/docs/ASSESMENT.md에 append 금지(어떤 감사 파일에도 쓰지 않는다). 답은 한국어로, 표준 출력으로만 낸다.

## 대상

학습 없는 평가 run qa19의 결과 해석 초안을 감사한다. 저장된 MIT-BIH checkpoint 20개(F = pop LIF (나) 기억 query model, M = memoryless 대조; relative position bias 끔 pe0 / 켬 pe1; seed 42, 7, 2026, 123, 1024)에서 과거 입력 구간에 0.3σ 개입을 넣고, K/V를 고정한 채 뒤 patch의 query를 바꿔 attention score와 예측의 변화를 쟀다.

입력 파일 (모두 이 폴더의 `in/` 아래):
- `entry_prereg.md`: 사전 등록 항목(판정 규칙 5절, 보고만 6절, 사전 예상 7절, 쓸 수 있는 문장 8절, 한계 9절, 이전 감사 AF 11절). 이 항목은 tag로 이미 commit되었다.
- `entry_results.md`: 내가 쓴 결과 항목 초안. **감사 대상이다.** 첫 줄의 HEADER_TIME은 나중에 채운다.
- `qint_eval.py`, `test_qint_eval.py`, `qa19_qint_run.sh`: 등록된 평가 code(등록 tag commit fea271849와 같음).
- `rows-shard{0..3}of4.jsonl`: key 20개의 원 결과 행.
- `readings.json`: 판정기(`qint_eval.py --summarize`)의 출력.
- `recompute_qa19.py` / `recompute_qa19.out`: 판정기를 import하지 않는 내 독립 재계산(149개 값, 불일치 0).
- `driver_console.out`: driver 끝 줄.

## 요청

1. **수치 대조:** 결과 초안의 모든 수치(표, 범위, 비, 개수, 평균, SE 배수, lag 표, A = 1.0 값)를 `rows-*.jsonl` 또는 `readings.json`에서 직접 다시 계산해 맞는지 확인한다. 가능하면 `readings.json`이 아니라 원 행에서 독립적으로 다시 계산한다(python 사용 가능하면 사용). 틀린 값은 위치와 바른 값을 적는다.
2. **판정 대조:** 등록 5절 규칙을 원 행에 그대로 적용해 Q1 · Q2 · Q2r · Q3 · Q5aux · Q3p를 bias 설정마다 다시 판정하고, 초안 · readings.json과 같은지 본다. near threshold 표시도 확인한다.
3. **사전 예상 채점:** 7절 표를 결과와 대조해 초안의 채점(18개 중 13개, 틀린 5개)이 맞는지 본다.
4. **해석 감사 (가장 중요):**
   - 초안의 "쓸 수 있는 문장"이 등록 8절을 지키는가. 특히 Q3p가 "lowers the margin less"로 나왔는데 등록 8절은 이 경우의 문장을 정하지 않았다. 초안이 새로 쓴 문장과 그 근거가 적절한가, 과장 또는 과소가 있는가.
   - Q3 "real history larger margin"과 Q3p "less"를 함께 어떻게 읽어야 하는가. 초안의 0절 1번, 7절 해석, 다른 설명 (가) · (나)가 맞는가, 빠진 설명이 있는가.
   - Q5aux "more"와 Q3p "less"가 함께 나온 것의 뜻(rand가 score를 덜 바꾸는데 margin은 더 낮춤)에 대한 초안 서술이 맞는가.
   - C-c(기억 상태가 query로 들어가 key 사이 상대 가중을 바꾸는 접근 경로)와 C7(접근 대 효용을 나누는 protocol)에 대해 초안이 더한 것 · 더하지 않은 것이 결과로 정당화되는가. "bias가 있어도 접근 경로는 작동한다"는 문장이 정당한가.
   - nc_content(bias 켬에서 bias를 뺀 score)의 해석, bias 끔에서 raw = nc 뒤집힘이 같은 이유 서술, lag 서술, A = 1.0 부호 반전 서술이 맞는가.
   - 한계(8절)에 빠진 것이 있는가. 예: 쌍 margin SE의 성격, 원천 사이 상관, beat 표본, seed 수, rand draw 수, 결과 뒤에 정한 문장.
5. **쓰면 안 되는 문장:** 초안의 어디에든 등록 8절의 금지 문장이나 그에 준하는 과장(선택적 접근, 정확도 효용, 매개 / 인과)이 들어 있는지 본다.

## 출력 형식

- 첫 줄: 판정 "그대로 사용" / "고친 뒤 사용" / "사용 불가" 중 하나.
- 이어서 P1(틀린 수치 · 판정 · 과장 주장) / P2(중요한 서술 문제 · 빠진 한계) / P3(작은 문제)로 나눈 목록. 항목마다 초안의 위치(절과 줄 내용), 문제, 고칠 문장(가능하면 그대로 쓸 수 있게)을 적는다.
- 재계산한 값 수와 불일치 수를 따로 적는다.
- 마지막에 "초안에 그대로 써도 되는 Q3p 문장" 하나를 영어로 제안한다.
