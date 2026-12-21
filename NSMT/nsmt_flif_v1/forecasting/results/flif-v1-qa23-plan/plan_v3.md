# qa23 / E25 계획 v3 — 규칙 (b) · VAL=1 저장 checkpoint에 SWA를 더하는 validation 단계 screen

사용자 요청 2026-12-21 item 2: "[SWA (Stochastic Weight Averaging, Izmailov et al., UAI 2018)]를 일부 task에 대해서 진행해보자."

v1(`swa/plan_draft.md`)은 Codex 감사 AN에서 "수정 후 승인"(P1 7 / P2 11 / P3 3)을 받았다. 이 v2는 그 지적을 모두 반영했다. 대응은 §10에 있다.

**v3 (2026-12-22, Codex 코드 감사 AQ "수정 후 승인" 뒤).** 구현 쪽 대응(P1-1–5, P2-1–9)은 사전 등록 항목의 대응표에 적는다. 이 문서에서는 문구만 고쳤다: P3-2(MIT 원본 lr 경로, ETT A0의 선택 기준), smoke 행(실제로 돌린 5개), data link 규칙. 문헌 노트는 `swa/lit/swa_literature.md` 사본에서 고쳤다(P3-1).

**이름.** "원 알고리즘 그대로"가 아니다. 원 논문 Algorithm 1에서 착안한 **pretrained AdamW SWA 변형**이다. 판정은 **"규칙 (b) / VAL=1 recipe + SWA"의 validation screen**이다.

## 0. 내가 정한 것 (사용자 결정 아님)

1. **과제**
   - MIT-BIH: VAL=1, relative position bias 끔(pe 0), token 11개
   - ETT 규칙 (b): ETTh1 / ETTm1 × H96 / H720
   - AD는 넣지 않는다. validation에 정답 label이 없어서 screen 기준을 세울 수 없다.
2. **model:** pop LIF (나) = F(`rd_pop_lif_memd`)와 Spikformer(DE)(`spkall_lif`). 각 model을 **자기 A0**와 비교한다.
3. **validation 단계**
   - 판정은 validation 지표와 등록된 energy만 읽는다.
   - test 지표는 각 arm마다 계산해 `sealed/`에 쓰지만, 판정 전에는 출력하지도 읽지도 않는다(§8).
4. **ETT 판정 지표를 v1에서 바꿨다(감사 AN P2-5).**
   - v1: 저장 `val_loss_best`. 섞인 validation loader의 batch 평균 L1이라 batch 순서에 따라 값이 달라진다.
   - v2: **원소 단위 validation MAE**(`evaluate()['mae']`, 모든 window · step · channel의 |오차| 평균). batch 순서와 무관하다.
   - A0와 모든 arm을 같은 함수로 다시 계산한다. A0 gate는 이 값을 저장 `best_log_0.csv`의 best epoch `val_mae` 문자열과 비교한다.
5. **MIT-BIH 정정 (v1에 적음, 유지):** `--mitbih_val`(VAL=1)은 학습 파일 beat를 `StratifiedKFold(5, shuffle, random_state 42)`로 나눈 fold 0이다(`dataloader.py:371-386`). 코드는 환자 분리를 하지 않는다. 같은 환자의 beat가 실제로 양쪽에 있는지는 환자 식별 자료 없이 확정할 수 없다(감사 AN P3-3).

## 1. 원 논문에서 가져온 것

| 항목 | 내용 | 이번 선택 |
|---|---|---|
| 시작점 | Algorithm 1 "we start with a pretrained model ŵ"(§3.2). full-budget 시작도 §3.2가 허용 | 저장 run의 평가 weight |
| ŵ 포함 | Algorithm 1 초기화 w_SWA ← ŵ 다음 첫 갱신. K번 capture 뒤 K + 1개 균등 평균 | 따름. 저자 공개 코드(`train.py` 131–146행)는 첫 수집 model부터 평균해 ŵ를 넣지 않는다. 우리는 Algorithm 1을 따른다 |
| capture 단위 | 의사코드의 iteration은 batch(§3.1)이고, 본문은 "일정 lr이면 매 epoch capture"(§3.2) | 매 epoch 끝(본문) |
| 길이 | 0.25 / 0.5 / 0.75 budget(§4). budget = 통상 학습이 수렴하는 epoch 수 | 0.25 budget. 올림은 내 선택 |
| lr | "최대와 최소 lr 사이의 중간값"(§4.3). App. A.1 일정 lr 실험값은 초기 lr의 0.1–0.5배(CIFAR SGD) | 각 group base lr × 0.1. 탐색하지 않는 보수적 단일 사전 선택이고, 논문에서 도출된 권장값은 아니다 |
| BN | 끝에 "one additional pass over the data"로 BN 통계를 다시 계산(§3.2) | 따름. 통계 가중 방식은 별도 선택(§2) |

## 2. 등록값

| 항목 | MIT-BIH | ETT |
|---|---|---|
| ŵ | `best+model.pt` = 30 epoch cosine run의 마지막 epoch | `checkpoint.pth` = 섞인 validation loader의 batch 평균 L1(`val_loss_best`)이 처음으로 최저가 된 epoch b의 weight. 원소 단위 validation MAE의 최저점이라는 보장은 없다(감사 AQ P3-2) |
| budget B | 저장 epoch 수 30 | N = epochs_run = min(b + 4, 50). b는 0부터 센 최저 epoch이고, N은 저장 recipe가 실제로 쓴 학습 비용의 대리값이다 |
| K = ceil(0.25 B) | 8 → 평균 model 9개, 총 38 epoch(1.27 B) | run마다 1–5(아래 표) |
| lr (각 group, 일정) | base 0.01 → 0.001. 원본 lr 경로(설치된 timm 1.0.19, `warmup_prefix=False`로 내가 다시 계산; 감사 AQ P3-2와 같음): epoch 0 1e-5, epoch 5 0.008335, epoch 6이 실제 최대 0.009045085, epoch 29의 학습 lr 2.7391e-5, 마지막 scheduler step 뒤 0. base 0.01에는 닿지 않는다. `--max_lr 0.005`는 쓰이지 않는다. 0.001은 원본이 쓴 최대와 최소 사이에 있다 | ETTh1 5e-4 → 5e-5, ETTm1 1e-3 → 1e-4. Plateau가 lr을 줄이기 전에 멈춘 run에서는 원본이 쓴 범위보다 아래다(감사 AN P2-2) |
| optimizer | 새 AdamW(`make_adamw`, 원본과 같은 group과 weight decay). 각 group lr만 한 번 바꾼다. scheduler · warmup · Plateau · early stopping 없음 | 같음 |
| 재시드 | 원본처럼 매 epoch `set_random_seed(seed)` | 원본처럼 loop 앞에서 한 번 |
| BN 재계산 R | 아래 공통 규칙 | 같음 |

- **AdamW 재시작:** 1차 · 2차 moment, step counter, bias correction이 새로 시작한다. step마다 decay 인자는 1 − ηλ다. 예: ETTm1 head(η 1e-4, λ 10)는 0.999이고, 1,000 step 뒤 gradient 항을 빼면 0.368이다. "lr이 작아 거의 안 움직인다"는 예상은 약하다(감사 AN P2-3). group별 lr, λ, step 수, 누적 decay 인자, weight 이동량을 남긴다.
- **BN 재계산 R:** 대상은 `_BatchNorm` 중 running 통계가 있는 것 전부다.
  - `reset_running_stats()` 후 momentum None(batch마다 같은 가중의 누적 평균)으로 둔다. 저자 코드는 momentum = b/(n + b)라서, 마지막 batch 크기가 다르면 결과가 조금 다르다.
  - `no_grad`, `model.train()`, `train_mode='training'`으로 학습 loader를 한 번 돈다(MIT-BIH: fold 0을 뺀 80 %, ETT: train split).
  - batch 앞뒤로 `functional.reset_net`을 부르고, pass 전에 `set_random_seed(seed)`를 부른다. 그래서 모든 arm이 같은 표본 순서와 batch 경계를 쓴다.
  - momentum을 복원하고 eval로 돌린다. batch를 하나도 받지 않은 BN이 있으면 멈춘다.

**ETT run별 b, N, K** (qa21 원본 24개; F와 Spikformer(DE)의 K가 다를 수 있다)

| 칸 | F (seed 42 / 7 / 2026) | Spikformer(DE) (42 / 7 / 2026) |
|---|---|---|
| ETTh1 H96 | b 12 / 4 / 7, K 4 / 2 / 3 | b 4 / 7 / 9, K 2 / 3 / 4 |
| ETTh1 H720 | b 6 / 7 / 5, K 3 / 3 / 3 | b 6 / 13 / 5, K 3 / 5 / 3 |
| ETTm1 H96 | b 0 / 1 / 2, K 1 / 2 / 2 | b 0 / 4 / 5, K 1 / 2 / 3 |
| ETTm1 H720 | b 5 / 4 / 4, K 3 / 2 / 2 | b 13 / 8 / 3, K 5 / 3 / 2 |

- K가 1–3이면 시작점의 비중이 각각 50 / 33 / 25 %다. 원 논문이 말하는 "많은 탐색 지점의 평균"과는 증거의 강도가 다르다.
- 짧은 K를 결과를 본 뒤에 빼지 않는다.
- 결론은 "run마다 길이가 다른, 이 추가 학습 + 평균 정책"의 효과로 한정한다(감사 AN P1-2).

## 3. arm (seed마다 짝, 추가 학습은 한 번)

| arm | weight | BN | 쓰임 |
|---|---|---|---|
| A0 | ŵ | 저장 원본 | 기준. gate: 다시 계산한 validation 문자열 = 저장값, test · energy 행 전체 문자열 = 원본 run의 `final+result.csv` |
| A0-BN | ŵ | R | BN 재계산의 효과 |
| SWA-last | w_K | 학습 중 누적된 것 | 보고 |
| SWA-last-BN | w_K | R | 추가 학습의 효과 |
| SWA | (ŵ + w_1 + … + w_K)/(K + 1) | R | 주 판정 |

- **주 판정:** SWA − A0. 전체 recipe의 효과다.
- **분해(보고만)**
  - 평균 = SWA − SWA-last-BN
  - 재시작을 포함한 추가 학습 = SWA-last-BN − A0-BN
  - BN 재계산 = A0-BN − A0
  - 세 항은 합하면 SWA − A0가 된다. ETT에서는 모두 A0 validation MAE로 나눠 같은 분모를 쓴다.
- 재시작, 추가 학습, 일정 lr은 묶인 효과로만 본다. lr schedule 자체의 효과를 주장하려면 다른 schedule 대조가 필요하다(이번에는 없음).
- 평균은 parameter만 한다. 그 밖의 buffer(BN 통계 제외)는 ŵ와 w_K에서 bit 단위로 같아야 하고, 다르면 멈춘다.

## 4. run

| 묶음 | 내용 | 수 | 조건 |
|---|---|---|---|
| S1 | Spikformer(DE) MIT-BIH VAL=1 pe 0, 30 epoch, seed 42 / 7 / 2026. 기존 runner `run_mitbih4.sh` 그대로(`COND=spkall_lif VAL=1`), 새 학습 | 3 | 바로 |
| S2 | ETT SWA: {F, Spikformer(DE)} × ETTh1 / ETTm1 × H96 / H720 × 3 seed. ŵ = qa21 run 24개 | 24 | qa21 원본 24행 고정 뒤 |
| S3 | MIT-BIH SWA: {F, Spikformer(DE)} × 3 seed. F의 ŵ = qa22 F(seed 42 = gate G1 `flif-v1-mitbih-qa22-repro`, 7 / 2026 = `flif-v1-mitbih-qa22v`), Spikformer(DE)의 ŵ = S1 | 6 | S1 완료 + qa22 F 두 run 완료 뒤, 그 행들을 고정한 다음 |

- **원본 경로**
  - qa21 ETT Spikformer(DE)는 `run_ett_mixer.sh`로 돌았다(qa21_driver.sh `RX`). 이번 SWA는 runner를 거치지 않는다.
  - `swa_posthoc.py`가 원본 run의 `config.pt`로 같은 model과 loader를 다시 만든다. 그래서 F와 Spikformer(DE) 모두 원래 인자 그대로다(감사 AN P1-4).
- **원본 고정 (감사 AN P2-8)**
  - 원본 RESULT 행(S2 24개, qa22 F 3개, S1 3개)마다 sha256을 날짜 단 항목으로 고정한다.
  - 각 run이 원본 `config.pt`, weight, data 파일(MIT-BIH train / test csv, ETTh1 / ETTm1 csv)의 sha256을 기록하고 data는 pin과 비교한다.
  - 원본 raw · run 폴더 · log · csv · 출력 폴더의 상위 경로 중 어느 구성 요소에라도 link가 있으면 멈춘다(이번 원본은 모두 `/dev/shm` worktree이고 link가 없다). data 파일은 worktree의 dataset link를 거치므로 link를 허용한다. 대신 실제 파일의 sha256을 pin과 비교하고 경로 · 실제 경로 · hash를 기록한다(감사 AQ P2-2).
  - 출력 폴더가 이미 있으면 멈춘다. run이 끝날 때 원본 weight와 config hash가 그대로인지 다시 확인한다.
- **보간 진단(보고만):** seed 42의 MIT-BIH F · Spikformer(DE)와 ETTh1 H96 F · Spikformer(DE)에서 w(t) = (1 − t)ŵ + t w_SWA, t = 0, 0.2, …, 1. 점마다 BN 재계산 R 뒤 validation만 잰다. t = 0은 A0-BN이고 A0가 아니다. 한 선분의 6점은 basin이나 평탄도의 증명이 아니다(감사 AN P2-11).

## 5. 판정 (qa22와 같은 수치 규칙, 정확한 유리수; 판정기가 qa22 함수를 그대로 import)

**값의 정의**
- MIT-BIH: d = 100 × (val_f1_SWA − val_f1_A0) %p, seed 3쌍.
- ETT: r = val_mae_SWA / val_mae_A0 − 1, 12쌍(4칸 × 3 seed), R = r의 평균.
- 값은 출력된 6자리 문자열이다.

**label과 bar** (qa22와 같은 수)

| 과제 | better | worse | bar |
|---|---|---|---|
| MIT-BIH | 평균 ≥ +0.5 %p, 양수 ≥ 2/3 | 평균 ≤ −0.5 %p, 음수 ≥ 2/3 | 평균 ≥ +0.1 %p, 양수 ≥ 2/3 |
| ETT | R ≤ −1 %, 음수 ≥ 8/12 | R ≥ +1 %, 양수 ≥ 8/12 | R ≤ −0.5 %, 음수 ≥ 7/12 |

**energy와 반올림**
- energy: E = 쌍별 total_fft_uJ_SWA / total_fft_uJ_A0의 평균이다. 둘 다 같은 script가 test 입력에서 잰 syops + neuron 추정이고, A0 값은 gate로 원본과 같음을 확인한다.
  - 반올림 상자 전체에서 E ≤ 1.5면 ok, E > 1.5면 over, 그 밖은 보류다.
  - 이것은 추론 비용 추정이다. 추가 K epoch, BN pass, 보간 진단의 학습 비용은 따로 보고한다.
- 반올림 상자: 출력값 v는 [v − 5e-7, v + 5e-7]을 뜻한다. 상자 안에서 label이나 bar가 바뀔 수 있으면 보류한다.

**screen** (model마다, 설정 'mit'와 'ett'에 대해)
1. 어느 label이든 보류면 → withheld
2. 어느 label이든 worse면 → stop
3. 한 설정 이상에서 bar와 energy가 상자 전체에서 충족되면 → pass
4. 충족한 설정이 없고 보류된 bar(또는 energy)가 있으면 → withheld
5. 나머지 → stop

- energy가 확실히 over면 그 설정은 bar 보류와 무관하게 미달이다. 정확도 bar가 확실히 미달이면 energy와 무관하게 미달이다(qa22 `bar_status` 그대로).

**오류 (판정 없이 exit 1)**
- 판정기: 빠짐, 중복, SKIP, 원본 pin 불일치, 비유한 값, 6자리가 아닌 값, 예상 밖 field 목록, gate가 PASS가 아닌 행, 결과 파일(`swa_result.json`)과 RESULT 행의 불일치
- run 안: A0 gate 실패
- 이 오류들은 통계적 보류(withheld)와 다르다(감사 AN P1-6).

**보고(판정 아님)**
- 분해 세 항: 평균, 부호 수, 같은 label 규칙을 적용한 참고 표시
- 상호작용: MIT-BIH d_F − d_SF(양수가 F에 유리), ETT r_F − r_SF(음수가 F에 유리). 두 model의 K가 다르면 추가 학습량 차이도 섞인다.
- 기타: run별 b · N · K · step · 누적 decay 인자 · 상대 이동량(‖w_K − ŵ‖/‖ŵ‖, ‖w_SWA − ŵ‖/‖ŵ‖), BN batch 수, 발화율(rho) 변화, 보간 진단, 학습 비용

**12쌍의 성격:** 같은 시계열과 3 seed를 다시 쓰는 기술적 screen 기준이다. 독립 표본 12개의 유의성 검정이 아니다.

**결과의 처리**
- F가 pass면 test 단계 확인으로 넘긴다. 이것은 별도로 등록하고, 그때 비교하는 모든 model에 SWA를 똑같이 적용한다. Spikformer(DE)가 stop, worse 또는 withheld여도 마찬가지다.
- F가 withheld면 넘기지 않고 보류로 보고한다. 다시 계산하지 않는다.
- F가 stop이면 Spikformer(DE)만 pass여도 보고만 한다.
- F pass + Spikformer(DE) stop이라는 사실만으로 "F에 고유한 SWA 이득"이 입증되지는 않는다.

## 6. 실행 전 점검

| 점검 | 내용 | 상태 (12-22) |
|---|---|---|
| 단위 (`check_qa23_unit.py`, CPU) | 평균 K = 1 / 2 / 8 = offline float64 평균(서로 다른 capture), 반으로 나누는 잘못된 누적은 K = 2에서 실패함을 확인, 첫 capture의 독립 복사, dtype · 저장 · 재로딩; BN 재계산(momentum None = batch 균등 평균, momentum · mode 복원, batch 0개 BN 정지, 상태 있는 LIF + reset = batch마다 새 상태, reset 없으면 달라짐); buffer 불변 검사; 원본 행 선택(pe 0 filter, SKIP · 두 번째 RESULT · sha 불일치 정지) | CPU 55 PASS, GPU 경우 PASS (감사 AQ 뒤; 사전 등록 항목) |
| smoke (감사 AQ 수정 뒤 5개, scratch 출력) | A: ETT F ETTh1 H96 seed 42(K 2로 줄임, 보간 3점), B: ETT F ETTm1 H720 seed 7(K 1로 줄임; 등록 K는 2), C: ETT Spikformer(DE) ETTh1 H96 seed 42(등록 K = 2 그대로), D: MIT-BIH F qa22 G1 seed 42(K 2), E: MIT-BIH Spikformer(DE) seed 1(새로 학습한 scratch 원본, VAL=1; K 2, 보간 2점): 판정기의 행 점검과 artifact 점검, A0 validation gate와 test · energy gate, offline 평균 대 누적 평균, BN batch 수, parameter group별 실제 AdamW step, 비BN buffer 불변, GPU memory, 단계별 시간. v2의 'F ETTm1 H96'은 틀린 기록이었다(실제로 돌린 것은 ETTh1 H96) | 결과는 사전 등록 항목 |
| 판정기 test (`test_summarize_qa23.py`) | 경계(정확히 +0.5 / +0.1 %p, R −1 % / −0.5 %), 동점 seed, energy 정확히 1.5, screen 5단계 조합, 오류(빠짐 · 중복 · SKIP · pin 불일치 · gate 아님 · json 불일치) | 68 PASS (감사 AQ 뒤 실제 형식 fixture로 다시 씀; 사전 등록 항목) |
| 기본 경로 불변 | 기존 파일을 고치지 않는다(새 파일만: `swa_posthoc.py`, `check_qa23_unit.py`, `summarize_qa23.py`, `test_summarize_qa23.py`, `qa23_driver.sh`). `git diff --stat`으로 기존 파일 변경 0을 확인한다. 새 argparse key는 기존 config나 log에 나타나지 않는다(감사 AN P2-9) | 사전 등록 commit에서 확인(driver가 실행 때 다시 검사) |
| test 비열람 | test 지표는 `sealed/<arm>/`(stdout 포함)에만 쓴다. RESULT 행과 `swa_result.json`에는 validation, energy, metadata만 있다. 판정기는 이 둘만 읽는다. S1 runner의 RESULT 행에는 test 열이 있으므로, 판정기와 나는 그 행에서 `val_f1`과 energy 열만 읽는다 | 구조로 보장(S1은 절차) |

## 7. 사전 예상 (탐색적; 근거가 약함을 명시 — 감사 AN P2-11)

- **P1** F MIT-BIH: no clear difference, bar 미충족.
  - 근거가 약하다. Kaddour 외(2022)의 SWA 실험은 대부분 기존 궤적의 직접 평균이고, ViT는 SGD다. 별도 AdamW 실험은 ResNet-34 한 seed에서 +0.57 %p였다.
- **P2** F ETT: no clear difference. R의 부호는 예상하지 않는다(ReNF의 EMA · MLP · Adam 결과로는 이 설정의 부호를 예측할 근거가 약함).
- **P3** Spikformer(DE)도 F와 같은 label.
- **P4** 평균 항 SWA − SWA-last-BN
  - MIT-BIH는 3 seed 평균의 절댓값이 0.1 %p 미만이다.
  - ETT는 A0 대비 평균의 절댓값이 0.5 % 미만이다.
  - 확신이 낮다.

## 8. 구현 (worktree `wt-swa`; v2는 qa22 사전 등록 4c72bdf0a 위, v3의 사전 등록 commit은 qa22 결과 commit d285f91fe 위; 기존 파일 변경 없음)

- **`classification/swa_posthoc.py`** (새 파일)
  - 입력: `--task mit|ett --raw <원본 raw.txt> --cond --seed [--ds --pl] --line_sha <원본 RESULT 행 sha256> --out <새 폴더>`
  - 흐름
    1. 원본 행을 하나만 골라 sha256을 확인한다(SKIP이나 두 번째 행이 있으면 멈춤).
    2. 원본 `config.pt`의 seed와 경로를 확인하고, data sha256을 확인한다.
    3. 원본 script의 순서대로 loader와 model을 만들고 strict load한다.
    4. A0 validation gate.
    5. K epoch SWA(원본의 `train_one_epoch` / `train_epoch`, epoch마다 iterate의 validation을 진단용으로만 기록) → 5개 arm.
    6. A0 test · energy gate. 학습 뒤에 돌린다. test pass의 syops와 발화율 hook이 학습 step보다 먼저 붙지 않게 하기 위해서다.
    7. 결과 파일을 쓴다.
  - 출력
    - `log/best_log_0.csv`, `train_0` / `val_0` event, `logargs.txt`
    - `log/swa_result.json`
    - `sealed/<arm>/{final+result.csv, stdout.txt, …}`
    - `model_state/{config.pt, best+model.pt(= SWA), swa_last.pt}`
    - RESULT 한 줄(validation · energy · metadata)
  - 원본 config 대신 원본 행으로 묶는다
    - 저장 config는 key 구성이 버전마다 다르다(`epoch` / `date` / `device` / `model_params`, qa21에는 `neo_mtq` 없음; 감사 AN P2-7).
    - 그래서 v1의 "config 전체 일치" 대신 고정된 원본 RESULT 행 → 그 행의 `dir` → 그 폴더의 `config.pt`(seed, 경로) → strict load로 묶는다.
    - recipe key는 확인한다: MIT-BIH VAL=1, 30 epoch, cosine; ETT 규칙 (b)(validation 1회 / epoch, Plateau, N = min(b + 4, 50)), prefix · aux · step loss 없음.
- **`classification/check_qa23_unit.py`**, **`forecasting/summarize_qa23.py`** + **`test_summarize_qa23.py`**, **`forecasting/scripts/qa23_driver.sh`**: 단계 S0(pin precheck), S1, S2, S3, 판정.
- **GPU:** qa21 AD와 qa22가 GPU를 함께 쓴다. smoke에서 잰 memory로 GPU당 slot 수를 정한다. 끝나는 시각은 어림하지 않는다.

## 9. 한계

- **이론 가정:** SNN에 SWA를 직접 쓴 결과는 이번 검색 범위에서 찾지 못했다. Spiking Transformer 학습에 model EMA를 쓴 사례는 있다(Hybrid Attention Spike Transformer 2025, decay 0.99996; 감사 AN의 인용이고 나는 원문을 열지 않았다). 균등 평균 SWA의 검증 사례는 아니다(감사 AN P3-1). hard threshold 때문에 원 논문 §3.5의 매끄러움 가정을 일반적으로 보장할 수 없다(membrane query와 선형 head 같은 연속 경로도 있다). 평균 model의 성능과 발화 변화는 경험적으로 확인한다(P3-2).
- **원 논문과의 차이:** 원 논문은 SGD, 영상 분류, BN network, 3 run이다. AdamW 결과는 엇갈린다.
- **optimizer:** optimizer와 RNG state가 저장되지 않아 원래 궤적을 이어 가지 못한다. 새로 시작한 AdamW다.
- **K와 lr:** 한 값만 본다. ETT K는 run마다 1–5다.
- **선택 편향:** ETT A0는 같은 validation에서 여러 번 본 값 중 최저다(선택 기준은 batch 평균 L1이고, 판정 지표는 원소 단위 MAE다). SWA는 그 최저점에서 출발하고, K도 같은 validation의 early stopping 결과다. 그래서 독립적인 일반화 추정이 아니다(감사 AN P1-3). SWA 구간 안에서 validation 최저 snapshot을 다시 고르지 않는다.
- **test 확인의 범위:** 이후 test 단계 확인도 이미 여러 번 본 test set이므로 완전히 독립적인 확인이 아니다.
- **MIT-BIH seed:** 매 epoch 같은 seed로 다시 시작하므로(원본 recipe) sampler 순서가 epoch마다 반복된다. SWA 탐색의 다양성이 줄 수 있다. 원본 `worker_init_fn=np.random.seed(42)`는 함수가 아니라 None을 넘긴다(감사 AN P2-6).
- **원본 출처:** ETT 원본은 qa21, MIT-BIH F는 qa22, Spikformer(DE)는 S1에서 온다. 결론은 규칙 (b) · VAL=1 조건에 한정한다.

## 10. 감사 AN 대응표

| AN | 지적 | v2 |
|---|---|---|
| P1-1 | 평균과 BN 효과 혼입 | arm 5개(A0-BN, SWA-last-BN 추가), 분해 3항, 같은 분모 |
| P1-2 | ETT B와 ŵ의 시점 불일치 | B = N을 비용 대리값으로 정의, run별 b · N · K 표, step · 이동량 보고, 결론 한정, 짧은 K 제외 금지 |
| P1-3 | 선택 편향 | 이름 "recipe + SWA validation screen", SWA 구간 재선택 금지, 한계 |
| P1-4 | Spikformer(DE) ETT runner | runner 없이 원본 `config.pt`로 재구성(F · SF 공통), 원본 24행 고정 |
| P1-5 | 결과 schema | 전용 RESULT · `swa_result.json`, b · N · K · n_models · arm별 validation · energy, A0 gate |
| P1-6 | 판정기 적용 | 설정 'mit' · 'ett', 각 model의 자기 A0, SF aux는 원본 config 그대로, `rho_neo`는 보고만(판정 field 아님), 오류와 withheld 분리 |
| P1-7 | energy · 상호작용 | E 정의(total_fft_uJ 비율 평균, 상자), 학습 비용 별도, 과제별 상호작용 부호, F 중심 처리 규칙 |
| P2-1 | capture 단위, "그대로" 표현 | §1 표, 이름 변경 |
| P2-2 | lr 0.1배 근거 | base lr 정의, 원본 lr 경로, 사전 선택으로 기록 |
| P2-3 | AdamW 재시작 · decay | §2, group별 기록 |
| P2-4 | BN 절차 | §2 R 규칙, batch 0개 정지, 단위 시험 |
| P2-5 | A0 gate 경로 | 같은 함수, MIT `train_mode` 유지, ETT 지표를 원소 MAE로 바꿈, test · energy 행 전체 gate, 실패 시 정지(허용 오차 확대 금지) |
| P2-6 | seed 정책 | 과제별 원본 정책 유지, BN pass 앞 고정 seed |
| P2-7 | config 일치 규칙 | 원본 행 → dir → config(seed · 경로) → strict load, recipe key 확인 |
| P2-8 | 원본 hash · link | 행 sha256 pin, config · weight · data sha256, link 정지, 끝날 때 재확인 |
| P2-9 | 기본 경로 · test 비열람 | 기존 파일 변경 없음, sealed 출력, RESULT에 test 없음 |
| P2-10 | 평균 · BN 시험 | K 1 / 2 / 8, 독립 복사, 잘못된 누적이 실패하는지 확인, buffer 불변, smoke capture 보관 |
| P2-11 | 진단 · 예상 해석 | 보간 6점은 보고만, t = 0 = A0-BN, 예상의 근거 약함, P4 정량화 |
| P3-1 | 선행 부재 표현 | §9 |
| P3-2 | hard spike | §9 |
| P3-3 | 환자 중복, 파일명 | §0-5, 노트 이름 `lit/swa_literature.md` |
