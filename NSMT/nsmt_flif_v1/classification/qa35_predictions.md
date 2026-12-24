# qa35 (dendrite stage 2) — 사전 예상 (written 2026-12-24 11:01 KST)

작성 시각: 2026-12-24 11:01:08 KST (`date` 출력). 이 시점까지 qa35 code는 한 줄도 쓰지 않았고 smoke · build check · 어떤 qa35 출력도 보지 않았다.
근거로 쓴 것: 저장 결과(qa31 Q0 / Q1 / Q2, qa30 F / D, qa16 / qa15 F), Codex BM C.4–C.7, 설계 계산(아래 '설계 계산'). SHD 1단계 Q2 > Q1(reversed)은
설계 정보(S2q 대조를 둔 이유)이며, P5의 방향은 그 결과에 기대어 적은 것임을 밝힌다(독립 근거 아님).

| # | 대상 | 예상 |
|---|---|---|
| P1 | G1 MIT-BIH S2 − Q1 | no clear difference (not shown), 평균 ≤ 0 |
| P2 | G1 SHD S2 − Q1 | no clear difference (not shown), 평균 ≤ 0 |
| P3 | G2 MIT-BIH S2 − F | no clear difference, 평균 ≤ 0 |
| P4 | G2 SHD S2 − F | no clear difference |
| P5 | G3 S2 − S2q (graded − spike) | MIT-BIH no clear difference; SHD 평균 < 0 (S2q 높음), verdict는 no clear difference |
| P6 | 활성 검사 | S2 · S2q 20 run 모두 pass(세 site pooled 발화 0.1–50 %); MIT-BIH embedding site τ 32 branch 발화 < 1 %(보고) |
| P7 | syops energy | S2 / Q1: 두 과제 모두 1.0–1.5배; S2 / F: MIT-BIH > 1.5배(query MAC), SHD < 1.5배 |
| P8 | 시간 + 메모리 | S2가 F보다 빠르지도 가볍지도 않다(학습 step 시간 · peak memory 비 ≥ 1.05, 두 과제) → "시간 + 메모리" label not supported; Q1 대비도 무겁다 |
| P9 | parameter | S2 = Q1 (MIT-BIH 1,673,088; soma mixing 3 × 4D 제거 = 층별 BN 4D 증가 2 × 6D) |

설계 계산(예상 근거): (i) 층 Linear W_i(D × D)를 branch 4개 spike stream에 각각 적용하므로 Neocortex 층 synapse 연산이 F의 약 4배(같은 발화율일 때);
(ii) 층 BN이 4D 채널; (iii) query Linear(4D, D)는 Q1과 같음; (iv) subtract reset의 지속 발화 조건 I ≥ τθ → 느린 branch는 짧은 sequence(11 token)에서
거의 발화하지 않음(τ 32, 11 step 뒤 도달 비율 1 − (31/32)^11 = 0.295 → I ≥ 3.39 필요).

## 추가 예상 (addendum, written 2026-12-24 11:43 KST) — 시간 + 메모리 E1 / E2 / E3, 일부는 informed

작성 시각: 2026-12-24 11:43:16 KST. **먼저 밝힌다(이 addendum은 완전한 blind 예상이 아니다)**: 이 시점까지 내가 본 시간 · 메모리 숫자는
(a) 1-epoch smoke의 epoch 시간: SHD S2 36.2 s / S2q 33.4 s(다른 GPU에서 동시 실행, 비교 불가), MIT-BIH S2 · S2q 각 32 s;
(b) qa35_efficiency.py 디버그 worker(5 step, warm-up 2, GPU 0 idle, 각 1회): MIT-BIH S2 학습 step 0.0656 s · peak 1.78 GB · 추론 0.0280 s
(MIT-BIH F · Q1 · S2q는 보지 않음); SHD S2 / F / Q1 / S2q 학습 step 0.080 / 0.152 / 0.159 / 0.086 s, 추론 0.028 / 0.064 / 0.066 / 0.029 s,
학습 peak 450 / 394 / 441 / 462 MB, 추론 peak 239 / 204 / 247 / 239 MB. 따라서 SHD 예상은 이 디버그 숫자를 본 뒤의 informed 예상이고,
MIT-BIH E2 / E3는 F · Q1 숫자를 보지 않은 예상이다. 원래 P8(11:01, blind)은 그대로 둔다: SHD 디버그에서 S2가 F보다 학습 step이 짧았으므로
P8의 "F보다 빠르지 않다"는 SHD에서 틀릴 가능성이 높다(채점 때 그대로 채점).

| # | 대상 | 예상 |
|---|---|---|
| P10 | E1 S2 / S2q | 두 과제 모두 네 metric 'similar' (query LIF는 T_h = 4 step의 원소별 연산뿐; SHD 디버그 0.94–0.97) |
| P11 | E2 S2 / F, MIT-BIH (blind) | 학습 step 시간 'higher', 학습 peak memory 'higher', 추론 시간 'higher' (W_i를 4 stream에 적용, BN 4D, query Linear 4D) |
| P12 | E3 S2 / Q1, MIT-BIH (blind) | 학습 step 시간 'higher', 학습 peak memory 'similar' 또는 'higher' (둘 중 하나로 고정하지 못함 → 'higher'로 채점) |
| P13 | E2 / E3 SHD (informed) | 학습 · 추론 시간 'lower'(F · Q1의 linear recurrence 경로가 이 GPU에서 순차 loop보다 느림, 디버그 0.50–0.53 / 0.43–0.44); 학습 peak memory E2 'higher'(1.14), E3 'similar'(1.02) |

## 채점 기준 · 노출 정정 addendum (written 2026-12-24 12:38 KST; 위 원문과 작성 시각은 고치지 않는다; Codex BX-08 / BX-20)

**먼저 밝힌다.** (1) 12:07 KST 무렵, P1–P13을 모두 쓴 뒤에 qa35_efficiency.py의 미등록 dry run(5 step, warm-up 2, `--no-code-check`,
GPU 2를 다른 사용자 process가 쓰던 상태: 약 2.8 GB · utilization 90 %, host load 50–147, 24개 idle check 중 19개 실패)의 숫자를 보았다.
여기에는 MIT-BIH F / Q1 / S2q 숫자가 포함된다(예: MIT-BIH 학습 step F 0.088–0.156 s, Q1 0.092–0.109 s, S2 0.066–0.093 s, S2q 0.070–0.102 s;
peak memory 비 E2 학습 1.034 / 추론 1.385, E3 0.887 / 0.950). 이 숫자는 등록 측정이 아니며 예상 수정에 쓰지 않았다. (2) 원문 P8의
"not supported"는 효율 script가 내는 label이 아니다(아래 채점 기준으로 바꾸어 채점한다). (3) 원문 '설계 계산' (iv)의 "I ≥ τθ"는 초기
상태 0에서 매 step 발화하는 조건일 뿐이다. 첫 발화 전에는 두 reset 모두 v_n = I[1 − (1 − 1/τ)^n]이므로(τ 32, n 11 → 0.294773, 첫 발화
I ≈ 3.3924) 느린 branch의 늦은 발화는 짧은 sequence와 큰 τ 자체에서 온다. subtract의 추가 효과는 첫 발화 뒤에만 나타난다.

정보 노출 재분류: P1–P9 = 작성자 진술 기준 qa35 출력에 대해 blind(저장 결과 사용; P5는 SHD 1단계 Q2 > Q1에 기댐); P10 = 일부 informed
(SHD는 양쪽 worker 수치, MIT-BIH는 S2 worker와 smoke 시간을 봄); P11 · P12 = partially informed(MIT-BIH F / Q1 worker는 보지 않았으나 공통
분자 S2를 봄); P13 = informed. 당시 열람 순서를 입증하는 독립 로그는 없다(작성자 진술). 원문 addendum의 "MIT-BIH S2 · S2q 각 32 s"는
runner의 시작–종료 시간(RESULT time_s)이며 순수 epoch 시간이 아니다.

smoke 발화율 정정: 원문 이후 초안에 적은 SHD 수치는 diag.csv(첫 256개 validation 표본)의 값이다. 등록 활성 검사와 같은 test
neuron_energy.csv rho(1-epoch smoke): MIT-BIH S2 0.790 / 1.052 / 1.543 %, S2q 0.785 / 1.145 / 1.563 %, query LIF 7.090 %; SHD S2 1.506 /
1.293 / 1.702 %, S2q 1.784 / 1.446 / 1.898 %, query LIF 6.894 % (세 site = encoding_neo.emb_lif / Mem.0 / Mem.1).

채점 기준(결과 전에 고정; 복합 예상은 세부 항목과 전체 AND를 함께 보고; 판정 불능 · 활성 실패 · 등록 실패는 N/A와 관찰값을 남기고 적중으로
세지 않는다):

| 예상 | 채점 기준 |
|---|---|
| P1–P3 | 해당 accuracy verdict가 'no clear difference'이고 5-seed 평균 ≤ 0이면 적중(bar only / reverse bar only도 verdict가 no clear difference이면 이 기준으로 채점; MIT-BIH 'withheld'는 N/A) |
| P4 | G2 SHD accuracy verdict가 'no clear difference' |
| P5 | 두 과제 모두 G3 'no clear difference'이고 SHD 평균 < 0 |
| P6 | 20 run 모두 pooled 활성 검사 통과(S2q는 query LIF 포함). "MIT-BIH τ 32 branch < 1 %"는 test 기준 branch별 측정이 없어 N/A |
| P7 | 5-seed 평균 syn energy의 비; 1.0–1.5는 양끝 포함; 반올림 범위가 예상 경계를 넘나들면 그 항목 보류 |
| P8 | E2의 두 과제 train_step_s · train_peak_bytes 네 항목이 모두 'higher'이면 적중; "Q1 대비도 무겁다"는 지표가 모호하여 채점하지 않고 E3 결과만 기술 |
| P9 | parameter 수 S2 = Q1 (구조 확인 항목; build check b2와 judge가 이미 확인) |
| P10 | E1의 2 과제 × 4 metric 모두 'similar' |
| P11 | MIT-BIH E2의 학습 step 시간 · 학습 peak · 추론 시간 세 항목 모두 'higher' |
| P12 | MIT-BIH E3의 학습 step 시간 · 학습 peak 둘 다 'higher' (원문이 'higher'로 채점한다고 고정) |
| P13 | SHD E2 / E3의 학습 · 추론 시간 네 항목 'lower', 학습 peak E2 'higher', E3 'similar' |

## 두 번째 노출 addendum (written 2026-12-24 13:10 KST; 위 원문 · 시각 · 채점 기준은 고치지 않는다)

**먼저 밝힌다.** P1–P13과 12:38 채점 기준을 쓴 뒤에 효율 숫자를 두 번 더 보았다. 둘 다 미등록이고, 예상과 채점 기준은 고치지 않았다.
(1) 12:40–12:46 KST smoke2: qa35_efficiency.py, 3 step, warm-up 1, `--no-code-check`, GPU 3 idle, 24 측정 모두(code e6169f471 + 변경).
S2 / B 비(반복 3개): E1 MIT-BIH 학습 0.940–0.958 · 학습 peak 0.962 · 추론 0.933–0.944 · 추론 peak 1.000, E1 SHD 학습 0.937–1.115 ·
0.974 · 0.952–0.975 · 1.000; E2 MIT-BIH 학습 0.745–0.759 · 학습 peak 1.033 · 추론 0.635–0.643 · 추론 peak 1.386, E2 SHD 0.525–0.565 ·
1.140 · 0.443–0.447 · 1.171; E3 MIT-BIH 0.718–0.729 · 0.886 · 0.615–0.624 · 0.950, E3 SHD 0.504–0.550 · 1.015 · 0.424–0.428 · 0.973.
이 숫자로 보면 P8 · P11 · P12는 틀릴 가능성이 높다(원문대로 채점한다). (2) 12:50–12:54 KST rehearsal: 임시 clone(cbaf3f207 + 변경,
임시 commit, 저장소 밖)에서 driver `eff 3`을 등록 protocol(50 step, warm-up 10)로 시작, 9 / 24 측정(MIT-BIH 4 모델 반복 0, SHD 4 모델
반복 0, SHD S2q 반복 1) 뒤 qa33 학습 시작으로 중단했다. 그 숫자도 보았다(smoke2와 같은 방향). 공식 측정은 등록 tag에서 처음부터
새로 한다.

## 채점 규칙 확정 · 출처 정정 addendum (written 2026-12-24 13:55 KST; 위 원문 · 시각 · 이전 세 addendum은 고치지 않는다; Codex BX2-13 / BX2-15 / BX2-17)

작성 시각: 2026-12-24 13:55:48 KST (`date` 출력). 이 시점까지 등록 학습 · 등록 EFF 측정은 하나도 시작하지 않았다. 새로 본 qa35 숫자는 없다(아래 (4)의 1개 worker
파일은 13:10 이후 처음 확인했다).

**먼저 밝힌다.** (1) Codex BX2: 12:38 채점 기준은 12:07 dry run에서 MIT-BIH F / Q1 / S2q 숫자를 본 **뒤에** 고정되었다. 따라서 그 채점 기준
(특히 P8 · P11 · P12 · P13이 어느 metric을 보는지, P12를 'higher'로 고정한 것)도 blind가 아니다. 예상 문장은 그 전에 썼지만, 채점 규칙은
노출 뒤의 결정이다. (2) 13:10 addendum의 smoke2에서 MIT-BIH E1 추론 비는 0.9325 / 0.9327 / 0.9444로 세 반복 모두 ≤ 0.95, 즉 효율 script
기준 'lower'였다(미등록). P10('similar')과 반대 방향이며, 13:10 addendum은 이 점을 적지 않았다. (3) 13:10 addendum의 "원문대로 채점한다"는
"예상 원문은 보존하고 12:38 채점 기준으로 채점한다"는 뜻이다(BX2-17). P8은 원문 문장("not supported")이 아니라 12:38 표의 기준으로 채점한다.

(4) 출처 정정(BX2-15):
- 11:43 addendum (a)의 SHD "S2 36.2 s / S2q 33.4 s"는 smoke stdout 줄 `epoch 0 val acc … epoch_s 36.2 total 40s` /
  `… epoch_s 33.4 total 38s`의 **epoch_s**이다(log/flif-v1-shd-qa35-smoke/SHD_S2{,q}_pe0_seed42_e1_20261224_e6169f471.stdout 181행).
  RESULT time_s가 아니다. runner의 RESULT time_s는 정수 초이며 SHD S2 60 / S2q 63, MIT-BIH S2 32 / S2q 32이다. 12:38 addendum의
  "MIT-BIH 32 s = RESULT time_s"는 맞다.
- SHD diag.csv의 첫 행은 **epoch −1**(학습 전 평가)이다. 초안에 적은 "초기(epoch 0 eval) 발화율 약 0.0048 %"는 epoch −1의 값이다.
- 13:10 addendum은 rehearsal 9개 측정의 방향만 적었다. 실제로 본 값(등록 protocol 50 step, warm-up 10, 임시 clone, 미등록):

| 과제 | 모델 | 반복 | train_step_s | train_peak_bytes | infer_s | infer_peak_bytes |
|---|---|---:|---:|---:|---:|---:|
| MIT-BIH | F | 0 | 0.0876556 | 1716623360 | 0.0432301 | 478517248 |
| MIT-BIH | Q1 | 0 | 0.0912373 | 2001836032 | 0.0447523 | 697407488 |
| MIT-BIH | S2 | 0 | 0.0654754 | 1776689664 | 0.0276864 | 662821376 |
| MIT-BIH | S2q | 0 | 0.0696630 | 1845896704 | 0.0296767 | 662822400 |
| SHD | F | 0 | 0.1581593 | 396748800 | 0.0623450 | 203842048 |
| SHD | Q1 | 0 | 0.1651893 | 442595328 | 0.0646234 | 246393344 |
| SHD | S2 | 0 | 0.0931669 | 449647104 | 0.0271124 | 238750720 |
| SHD | S2q | 0 | 0.1003331 | 461772288 | 0.0277628 | 238751744 |
| SHD | S2q | 1 | 0.0989204 | 461772288 | 0.0278462 | 238751744 |
| SHD | S2 | 1 (worker 파일만; log 행 없음, 중단 시점) | 0.0711228 | 449647104 | 0.0271693 | 238750720 |

**채점 규칙 확정(BX2-13; 12:38 표를 대체하지 않고 P6 · P7의 해석만 고정한다).**
- 일반 규칙의 "활성 실패는 N/A"는 **활성 통과에 기대는 예상**(P1–P5, P7, P10–P13 중 해당 run이 활성 검사에 실패해 비교가 등록 판정을 못 내는 경우)에만
  적용한다. N/A는 (a) 측정 불능(파일 없음 · 등록 실패 · judge 중단) 또는 (b) 그 예상이 의존하는 조건이 깨진 경우다.
- **P6**: 활성 자체를 예상한 항목이다. 유효하게 측정된 활성 실패(S2 · S2q 20 run 중 하나라도 세 site pooled 발화가 0.1–50 % 밖, S2q는 query LIF 포함)는
  **P6 오답**이다. 20 run 모두 통과면 적중. 측정 불능인 run이 있고 나머지가 모두 통과면 N/A. "MIT-BIH τ 32 branch < 1 %"는 test 기준 branch별
  측정이 없으므로 N/A를 유지한다.
- **P7**: accuracy verdict · adoption bar와 **독립**이다. 네 항목 = S2 / Q1 MIT-BIH · SHD, S2 / F MIT-BIH · SHD. 각 항목은 5-seed 평균 syn energy 비의
  반올림 구간을 쓴다: MIT-BIH는 judge의 G1 / G2 `energy_x_interval`(모든 A energy ± 마지막 자리 절반, B는 반대 부호; 두 극단), SHD는 G1 / G2의
  `energy_x_corners`(같은 정의). 예상 범위: S2 / Q1 두 과제 [1.0, 1.5](양끝 포함), S2 / F MIT-BIH > 1.5, S2 / F SHD < 1.5. 구간 전체가 예상 범위 안 =
  그 항목 적중, 구간 전체가 밖 = 그 항목 오답, 구간이 경계에 걸침 = 그 항목 N/A(보류). P7 전체: 네 항목 모두 적중이면 적중, 하나라도 오답이면 오답,
  그 밖(오답 없이 N/A 포함)은 N/A이며 항목별 결과를 함께 적는다.
- P8 · P10–P13은 12:38 표 그대로다(EFF 등록 측정이 없으면 N/A).

## 노출 시점 · 의존 조건 정정 addendum (written 2026-12-24 14:32 KST; 위 원문 · 시각 · 이전 네 addendum은 byte 단위로 고치지 않는다; Codex BX3-08)

작성 시각: 2026-12-24 14:32:42 KST (`date` 출력). 이 시점까지 등록 학습 · 등록 EFF 측정은 시작하지 않았고, 13:55 이후 새로 본 qa35 숫자는 없다.

**먼저 밝힌다. 13:55 addendum에 틀린 기술이 둘 있다.**

(1) 13:55 (1)은 "P12를 'higher'로 고정한 것"도 12:07 노출 뒤의 결정이라고 적었다. 틀렸다. P12의 "둘 중 하나로 고정하지 못함 →
'higher'로 채점"은 11:43 addendum 원문에 이미 있고, 12:38 표의 P12 행은 그것을 옮겨 적었을 뿐이다. 예상 원문에서 고정된 것과 노출
뒤에 정한 채점 규칙을 나누면 다음과 같다.
- 12:07 전(예상 원문)에 고정: P1–P9 문장(11:01); P10 "두 과제 모두 네 metric 'similar'"; P11 "학습 step 시간 · 학습 peak · 추론 시간
  'higher'"; P12 "학습 step 시간 'higher', 학습 peak는 'higher'로 채점"; P13 "학습 · 추론 시간 네 항목 'lower', 학습 peak E2 'higher',
  E3 'similar'"(11:43). 'lower' / 'similar' / 'higher'의 판정 규칙(모든 반복 ≤ 0.95 / ≥ 1.05)은 qa35_efficiency.py에 이미 있었다.
- 12:38 표에서 처음 정한 것(12:07 노출 뒤): P8을 "E2 두 과제의 train_step_s · train_peak_bytes 네 항목 모두 'higher'"로 조작화하고
  "Q1 대비"를 채점하지 않기로 한 것; P1–P3에서 bar only / reverse bar only를 verdict 기준으로 채점하고 MIT-BIH 'withheld'를 N/A로 둔 것;
  P5를 두 조건의 AND로 둔 것; P6의 τ 32 항목을 N/A로 둔 것; P7의 "반올림 범위가 경계를 넘나들면 보류"; P9를 구조 확인 항목으로 둔 것;
  일반 규칙(판정 불능 · 활성 실패 · 등록 실패 = N/A).

(2) 13:55 addendum의 채점 규칙 첫 항목은 "활성 통과에 기대는 예상"에 P7과 P10–P13을 넣었다. 틀렸다. 의존 조건을 다음과 같이 고친다.
- P1–P4: S2의 활성 검사(20 run 중 S2 10 run)에 기댄다. S2가 실패하면 N/A이고, verdict와 수치는 관찰값으로 남긴다.
- P5: S2와 S2q의 활성 검사에 기댄다. 둘 중 하나라도 실패하면 N/A.
- P6: 활성 자체를 예상한 항목이다(13:55 규칙: 유효하게 측정된 실패 = 오답).
- P7: 활성 검사에 기대지 않는다. energy 비는 등록 run의 syn_energy_uJ로 계산하며 활성 결과와 무관하다. N/A는 run이나 judge 출력
  (MIT-BIH `energy_x_interval`, SHD `energy_x_corners`)이 없을 때(등록 실패 · judge 중단)와, 13:55 규칙대로 구간이 경계에 걸친
  항목뿐이다.
- P8, P10–P13: 효율 예상이다. 학습 run의 활성 검사를 입력으로 쓰지 않는다. N/A는 공식(OFFICIAL) EFF attempt가 없을 때(측정 불능 · 등록
  실패)뿐이다.
- P9: 구조 확인. 의존 조건이 없다.

(3) 13:10 addendum은 12:50 rehearsal의 숫자 자체가 아니라 방향("smoke2와 같은 방향")만 적었다. rehearsal의 실제 값은 13:55 addendum에
처음 적었다. 등록 초안의 "13:10에 rehearsal 숫자를 적었다"는 기술은 틀렸고, 초안에서 고쳤다.

(4) P7 채점 세부(Codex BX3): MIT-BIH `energy_x_interval`은 [하한, 상한] 순서이고, SHD `energy_x_corners`는 [상한, 하한] 순서다(A를 올리고
비교 대상을 내린 구석이 먼저). 두 값의 min과 max를 구간 양끝으로 쓴다.
