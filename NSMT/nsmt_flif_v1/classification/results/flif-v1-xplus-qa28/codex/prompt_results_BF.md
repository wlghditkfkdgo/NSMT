# Codex 결과 감사 BF — qa28 (X+ / E29) 등록 실행 결과

너는 이 프로젝트의 결과 감사자다. 결과 숫자, 판정, 그리고 내(coordinator) 읽기 초안을 독립적으로 검증해 달라. **`NSMT/docs/ASSESMENT.md`에 append 금지.** 어떤 file도 고치지 말고 읽기만 한다. 답은 한국어로 쓰고, paper 용어는 영어로 둔다.

## 무엇이 돌았나

- 사전 등록: `prereg_entry_qa28.md`(log 2026-12-23 01:36 항목 전문). 등록 commit 0545eeaa8 = tag `exp/nsmt-flif-neo-20261223-qa28-prereg`. 판정 규칙은 §6, 예상은 §7, 허용 · 금지 문장은 §1에 있다.
- 등록 실행: tag에 고정한 전용 worktree에서 `GPU=3 J=4 bash scripts/qa28_xplus_driver.sh`. driver rc 0. driver 출력은 `driver.out`이다.
- 결과 folder 사본: `results/`(raw.txt, analytic.json, dirs.txt, rows/row1–15.json + stdout, judge.json). code 사본: `code/`(등록 tag의 file과 같은 것).
- 내 독립 재계산: `recompute_qa28.py`와 `recompute_qa28.out`. 첫 판은 단위를 잘못 읽어 판정기와 어긋났다. `n_diff`는 쌍이 아니라 사건 수이고(2,988 = 이질 쌍 1,494 × 2방향), `dm_zero`는 이질 사건에서만 센다. 이 두 곳을 고친 뒤 15행 label · learned · verdict와 해석적 5개가 판정기와 모두 일치했다. 이 고침이 등록 규칙의 정당한 해석인지도 봐 달라.
- 알려 둘 것:
  - 등록 tag에서 `test_xplus_judge.py`는 53/55다. 두 시험(268–271행)은 등록 commit 밖에서 돈다고 가정한다. 등록 commit에서는 `--require_registered`가 0을 돌려준다. driver는 이 시험을 돌리지 않는다.
  - 학습 model의 개입 지표는 판정기를 돌리기 전까지 열지 않았다. 판정기를 돌린 뒤 judge.json과 rows를 열었다.

## 판정기 출력 (judge.json)

"detected in 5/5 registered F seeds (learned and detected); abs 5/5". F learned 5/5. M · L "no change" 5/5. L learned 5/5, `L_outside_query_seeds` 5/5. F − L acc는 +3.096 %p(5/5 같은 방향)이고 참고 규칙상 "better"다.

## 내 읽기 초안 (감사 대상)

1. 등록 판정은 성공 문장(§1)에 k = 5를 넣은 것이다. 해석적 대조 5개(data seed 1)는 모두 기대 판정이고, protocol_valid이다.
2. 판정은 전환 쌍 문턱 변경(50쌍 → 이질 쌍의 0.50, §0.1)에 영향을 받지 않는다. F의 전환 쌍은 1,493–1,494이고, 둘 중 어느 문턱이든 넘는다. NEG_ROT 44, NEG_ROTP 45는 50 밑이자 747 밑이다. v1 판정은 F 5/5 "not detected", v2 판정은 F 5/5 "detected"다.
3. §7 예상을 이렇게 채점했다.
   - 맞음: 해석적, F learned와 pair acc, F 판정 label, abs, M, v1.
   - 틀림: F의 fG_nc ≥ 0.95(3/5), conv_nc ≥ 0.95(0/5, 0.659–0.943), fG_rand 0.45–0.70(0/5, 0.303–0.422), conv_rand 0.25–0.60(4/5, seed 123 0.2469), L pair acc ≥ 0.90(4/5, seed 42 0.892), |F − L pair acc| ≤ 0.05(1/5).
   - 특히 "F의 conv_nc는 구성상 1에 가깝고 R2는 거의 자동 통과"라는 내 예상은 틀렸다. 해석적 readout이 선형이라 생긴 성질이었고, 학습 F에는 옮겨 가지 않았다.
4. M · L의 구조적 0이 성립했다. L은 query 밖의 경로로 과제를 푼다(pair acc 0.892–0.963). 이 과제에서 직접 query는 필요조건이 아니다.
5. F − L acc "better"(참고)는 합성 과제의 보고 항목이다. 결합 방식의 우열 주장으로 쓰지 않는다(§1 금지).
6. 보고만 하는 것: joint3 nc 0.883–0.990 대 rand 0.278–0.387; f_new_up 0.887–0.991; 평균 Δs_new +6.0 … +10.5, Δs_old −9.4 … −17.4, Δmean_other −0.05 … −0.20; head별 fG 최소 0.227–0.536, 최대 0.873–0.992(일부 head는 반대쪽으로 움직임); 재표집 구간 fG_nc − fG_rand와 conv_nc − conv_rand. "새 정답 후보의 score가 올랐다"는 주장 문장으로 쓰지 않는다(§1 금지).
7. 이 결과가 더하는 것은 하나다. query가 cue의 유일한 경로인 합성 검색 과제에서, N64 개입 진단의 v3 지표가 학습 F 5개 모두에서 사전 기준을 충족했고, 해석적 음성 · 구조적 0과 구별되었다는 것이다. MIT-BIH의 정답 관련 검색, 정확도 이득, 과거 내용 특이성은 여전히 미확립이다.

## 확인해 달라

A. 숫자: rows와 analytic.json의 원 지표로부터 label · learned · verdict를 직접 다시 계산해 judge.json과 내 재계산과 대조하라. raw.txt RESULT 15줄과 rows의 acc · pair acc · commit · dirty · data sha도 대조하라. 판정기가 §6의 fail-closed 항목을 실제로 검사했는지 code(`xplus_eval.py`의 판정기 부분)로 확인하라. 특히 rand의 pooled 정의, "no change"의 dm 분모, 전환 쌍 분모, abs판의 0 변화 수를 보라.
B. 규칙 준수: 판정에 쓰인 문턱과 분모가 등록 text와 같은가. 등록 뒤에 바뀐 것이 있는가. 사후 정정(§0)이 판정에 영향을 주는가.
C. 내 읽기 1–7: 과잉 주장, 빠진 단서, 틀린 숫자, 틀린 예상 채점. 특히 5와 6이 §1 금지 문장을 우회하는지, 7이 너무 강하거나 약한지 보라.
D. conv_nc가 1에서 먼 것(seed 123 0.659)의 의미: 판정 신뢰도나 해석에 영향이 있는가. 전환 집합이 "두 member 모두 맞힌 쌍"인데 conv가 낮다는 것을 어떻게 읽어야 하는가.
E. head별 fG의 이질성(일부 head는 0.5 밑)이 sum 지표 판정을 약하게 만드는가. 보고에 꼭 적어야 할 것은 무엇인가.
F. paper에 쓸 수 있는 문장(한국어 + English 한 줄씩)과 쓰면 안 되는 문장. C1 / C5 evidence 등급을 바꿀 근거가 되는가.
G. 그 밖에 결과 기록 전에 고쳐야 할 것.

출력 형식: 판정("그대로 사용" / "수정 후 사용" / "사용 불가"), 그다음 P1 / P2 / P3 목록(각 항목에 근거 file:line 또는 숫자), 마지막에 A–G 요약.
