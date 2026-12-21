# Codex 결과 감사 AR — qa22 / E24 (multi-timescale query의 validation 단계 screen)

**읽기 전용 감사다. 어떤 파일도 만들거나 고치거나 append하지 마라. NSMT/docs/ASSESMENT.md에 append 금지.** 답은 한국어로, 표를 쓰고, 출력 파일 하나(-o)로만 낸다.

**test 열 값을 출력에 적지 마라.** raw.txt의 RESULT 행에는 test 열(MIT-BIH: f1, overall_acc, average_acc, precision, sensitivity, f1_0…f1_4 등; ETT: mse, mae, last_* 등)이 있다. 판정은 validation 열(MIT-BIH val_f1, ETT val_loss_best)과 energy(total_fft_uJ)만 쓴다. test 단계 확인을 아직 등록하지 않았으므로, 너의 출력에는 test 열의 **이름만** 쓰고 값은 쓰지 마라(gate 점검에서 문자열이 같은지 여부만 보고).

## 입력 (`in/`)

- `prereg_qa22_entry.md`: 사전 등록 항목(2026-12-22 00:17 KST, tag `exp/nsmt-flif-neo-20261222-qa22-prereg` = 4c72bdf0a)과 그 뒤의 항목들. 5절 판정 규칙, 7절 사전 예상, 감사 AK 대응표.
- `code/summarize_qa22.py`(등록 판정기), `code/test_summarize_qa22.py`, `code/qa22_driver.sh`.
- `raw/`: 새 run의 raw.txt 5개(mitbih-qa22-repro · qa22v · qa22vb, ett-qa22 · qa22-repro), 저장 행 `ett-qa21orig.raw.txt`(qa21 rule (b); F 12행이 판정기에 줄 단위 sha256으로 고정됨, 파일은 qa21의 다른 칸 행도 포함), `mitbih-qa15-repro.raw.txt`(G1 gate 기준 행).
- `out/summary.md`, `out/decision.json`: driver가 끝에 돌린 판정기 출력(sha 4c72bdf0a).
- `out/flif-v1-qa22-stage1.log`, `stage2.log`: pool log(rc, START/DONE). **이 log에는 RESULT 행이 그대로 들어 있다. 값을 인용하지 마라.**
- `out/recompute_qa22.py`, `.out`: 내가 따로 쓴 parser로 다시 계산한 것.

판정기가 읽는 run 폴더(best_log_0.csv, logargs.txt 등)와 data 파일은 제공하지 않았다. 그 점검은 "확인 못 함"으로 표시해라.

## 감사할 것

1. **판정 재현:** raw 행에서 등록 규칙(5절)대로 MQ-m · MQ-s 각각의 MIT-BIH bias 끔 / 켬(d, 평균, seed 부호, label, bar), ETT(12쌍 r, R, 낮은 쌍 수, label, bar), energy E(쌍별 비의 평균, 반올림 상자 ±5e-7), 보류 여부, screen을 직접 다시 계산해라. summary.md · decision.json · 내 recompute 출력과 대조하고 하나라도 다르면 P1이다.
2. **행 선택:** MIT-BIH의 F 기준 행(seed 42 = qa22-repro G1 행, seed 7 / 2026 = qa22v의 F 행, bias 켬 F 3개 = qa22vb), ETT F = qa21orig의 ETTh1 / ETTm1 × H96 / H720 × seed 42 / 7 / 2026 F 행 12개가 등록대로 쓰였는지, 중복 · SKIP · 빠진 행이 없는지. 내 recompute는 qa21 F 행 dict를 만들 때 중복 검사를 하지 않았다 — 실제로 중복이 없는지 확인해라.
3. **gate:** G1(MIT-BIH F VAL=1 seed 42가 qa15-repro 행과 time_s / sha / dir 말고 같은지), G2(ETTh1 H96 F seed 42 rule (b)가 qa21 F 행과 같은지)를 raw에서 직접 확인(필드 수 41 / 39가 맞는지).
4. **내 결과 읽기 초안 (아래)이 판정기 출력과 등록 규칙이 허용하는 범위 안인지.** 과장, 빠진 나쁜 소식, 잘못된 예상 채점을 찾아라.
5. **내 절차 위반 (아래 기록)이 결론이나 다음 단계 등록에 어떤 영향을 주는지, 무엇을 공개하고 어떻게 설계해야 하는지.**
6. 판정기 code가 이번 실제 입력에서 fail-open으로 통과시킨 것이 있는지(가능하면 메모리에서 재현).

## 내 결과 읽기 초안 (감사 대상)

- 나쁜 소식 먼저: 두 변형 모두 어느 설정에서도 label "no clear difference"다. MQ-m은 stop(어느 bar도 못 넘음). MQ-s는 MIT-BIH bias 끔에서 bar만 넘어 **pass**다(평균 +0.382 %p, seed +0.845 / +0.545 / −0.242, 2 / 3 양수, energy 0.999x ok). MQ-s bias 켬은 −0.050 %p, ETT는 R −0.06 %, 12쌍 중 6쌍 낮음.
- pass는 등록대로 "별도로 등록하는 test 단계 확인으로 넘어갈 자격"일 뿐이고, 채택이나 개선 · 우월성의 근거가 아니다. 등록 때 적었듯 bar가 낮고(+0.1 %p), 변형 2개 × 읽기 3개 중 하나만 넘으면 pass라서 seed 잡음만으로 pass가 나올 수 있다. MQ-s bias 끔 d의 seed 간 폭(약 1.1 %p)은 평균(+0.38)보다 크다.
- MQ-m bias 끔 평균 +0.324는 seed 42 한 개(+1.099)에 기댄 것이다(나머지 두 seed는 음수).
- energy는 모든 읽기에서 0.99–1.003x이다(같은 parameter 수, 같은 연산, firing rate 차이만).
- 사전 예상 채점: P1(MQ-m MIT-BIH 두 설정 no clear difference, bar 미충족) 맞음; P2(MQ-s 두 설정 no clear difference이고 평균 d < 0) label은 맞고 bias 끔 평균 부호는 틀림(+0.382) → 부분적으로 틀림; P3(ETT 두 변형 label no clear difference) 맞음; P4(두 변형 모두 stop) 틀림(MQ-s pass); P5(E가 0.95–1.05 안) 맞음.
- 다음(제안): MQ-s만 test 단계 확인으로 넘긴다(등록 규칙). 그 확인의 설계는 따로 등록한다.

## 내 절차 위반 (공개할 것)

등록 절차는 "screen 판정이 나오기 전에는 새 행의 test 열을 열람하지 않는다. 진행 확인은 행 수와 rc만 센다"였다. 그런데 나는:

1. 2026-12-22 05:3x, 판정기 출력(05:27)이 나온 **직후**이지만 test 단계 확인을 등록하기 **전에**, `flif-v1-qa22-stage2.log`의 끝 30줄을 화면에 띄웠다. 거기 있던 RESULT 행 9개의 앞부분(test 열 일부 포함)을 봤다: ETT MQ-m ETTh1 H96 seed 7 · 2026, ETTm1 H96 seed 7; MQ-s ETTh1 H96 seed 42 · 7 · 2026, ETTm1 H96 seed 7 · 2026; MIT-BIH MQ-s bias 켬 seed 2026. (판정은 이미 출력된 뒤였고, 판정기는 test 열을 쓰지 않는다.)
2. 같은 시각 qa21(별도 실험, AD 결과 판정 전)의 pool log 끝을 띄워 AD test 행 2개(MSL F seed 42, PSM F seed 7)의 aucpr 등을 봤다.

이 두 가지가 (a) qa22 결론에 영향을 주는지, (b) MQ-s test 단계 확인 설계(예: 이미 있는 qa22 ETT run의 test 열을 쓸지, 새 seed / 새 run만 쓸지, MIT-BIH VAL=0 full train 5 seed로 할지)에 무엇을 요구하는지 판단해라.

## 출력 형식

맨 앞 한 줄: "결과 그대로 사용 / 정정 후 사용 / 사용 불가" 중 하나. 그 다음 P1(결론을 바꾸는 것) / P2 / P3 순으로 위치 · 근거 · 수정안. 마지막에 재계산 대조표(읽기마다 판정기 / 내 recompute / 너의 계산), 예상 채점표, 확인 못 한 것 목록.
