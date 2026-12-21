# qa23 / E25 계획 초안 — SWA (Stochastic Weight Averaging; Izmailov et al., UAI 2018)의 validation 단계 screen

사용자 요청 2026-12-21 item 2: "[SWA (Stochastic Weight Averaging, Izmailov et al., UAI 2018)]를 일부 task에 대해서 진행해보자."

## 0. 내가 정한 것 (사용자 결정 아님)
1. 과제: MIT-BIH(VAL=1, relative position bias 끔, token 11개)와 ETT 규칙 (b)(ETTh1 / ETTm1 × H96 / H720). AD는 넣지 않는다(validation에 정답 없는 지표만 있어 screen 기준이 없음).
2. model: pop LIF (나) = F(`rd_pop_lif_memd`)와 Spikformer(DE)(`spkall_lif`). SWA는 모든 model에 같이 쓰는 학습 recipe이므로, 기준 model에도 똑같이 적용해 recipe 이득을 따로 본다.
3. validation 단계: 정확도 판정은 validation 지표만 쓴다(qa22와 같은 이유: test는 이미 여러 번 읽혔음). test 열은 계산 · 저장하되 screen 판정 전에는 열람하지 않는다.
4. 시작점 ŵ = 현재 recipe의 학습 결과(A0) 그대로. Algorithm 1은 "we start with a pretrained model ŵ"이고, ImageNet에서는 학습이 끝난 torchvision model에서 10 epoch SWA를 돌렸다(§4). 그래서 early stopping 과제(ETT)에도 원 알고리즘을 그대로 쓸 수 있다.
5. **정정 (문헌 노트의 오류)**
   - `lit/swa.md` 137행과 227행은 "MIT-BIH에는 validation split이 없다"고 적었다. 이것은 틀렸다.
   - `--mitbih_val`(runner `VAL=1`)은 학습 파일 beat를 `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`로 나눈 fold 0을 validation으로 뺀다(80 / 20, `dataloader.py:371-386`, `train.py:231-237`).
   - beat 단위 층화이고 환자 분리가 아니다. 같은 환자의 beat가 학습과 validation 양쪽에 있다.
   - validation 결과는 마지막 epoch의 macro-F1(`val_f1`)이다. test 파일은 그대로 마지막 epoch weight로 한 번 평가한다.
   - 이 계획의 MIT-BIH 판정은 이 VAL=1 validation만 읽는다. SWA 설정(시작, 길이, lr)은 이 validation으로도 조정하지 않고 미리 고정한다(아래 §2).

## 1. 원 논문에서 가져온 것 (lit/swa.md에서 원문 확인)
- Algorithm 1 (§3.2): w ← ŵ, w_SWA ← w; 매 iteration SGD step; mod(i, c) = 0이면 n_models ← i / c, w_SWA ← (w_SWA · n_models + w) / (n_models + 1); 끝나면 BN 통계를 w_SWA로 다시 계산("one additional pass over the data ... forward pass over the data in training mode").
  - 따라서 평균에는 ŵ 자신이 첫 model로 들어간다(K번 capture 후 K + 1개의 균등 평균).
- 일정 learning rate이면 c = 1 epoch, 매 epoch 끝에 capture(§3.2 "For constant learning rates we capture models at each epoch").
- 길이: 0.25 / 0.5 / 0.75 budget(§4). budget = "the number of epochs required to train the model until convergence with conventional SGD training, such that we do not see improvement with SGD beyond this budget".
- learning rate: "some intermediate value between the largest and the smallest learning rate used in the annealing scheme"(§4.3). 실험값은 초기 lr의 0.1–0.5배(App. A.1, 내 계산).

## 2. 이번 등록값
| 항목 | 값 | 근거 |
|---|---|---|
| ŵ | MIT-BIH: 30 epoch 마지막 weight(현재 평가 weight). ETT: 최저 validation checkpoint(`checkpoint.pth`) | 현재 recipe가 평가하는 weight = A0 |
| budget B | MIT-BIH 30. ETT: 그 run의 epochs_run(early stopping이 멈춘 epoch 수 = "더 개선이 없을 때까지") | §4 budget 정의 |
| SWA 길이 K | ceil(0.25 B): MIT-BIH 8, ETT run마다 ceil(epochs_run / 4) | §4 가장 짧은 길이 0.25 B |
| lr | 일정, 각 parameter group의 초기 lr × 0.1 | §4.3 "intermediate value", App. A.1의 아래쪽 끝. AdamW에서 큰 lr은 발산 보고(Sanyal 외 2023) |
| optimizer | 새 AdamW(`make_adamw`, 같은 group · weight decay). scheduler · warmup 없음 | 저장 checkpoint에 optimizer state가 없음. AdamW의 weight decay는 lr에 비례하므로 SWA 구간에서는 decay 세기도 0.1배(기록) |
| capture | 매 SWA epoch 끝, K번; 평균 = (ŵ + w_1 + ... + w_K) / (K + 1), float64 누적 | Algorithm 1 |
| BN | `_BatchNorm` 전부 running 통계 초기화, momentum None(누적 평균), training mode로 학습 loader 1회 forward, batch마다 `functional.reset_net` 앞뒤, seed 고정 | §3.2; torch `update_bn`은 neuron state를 reset하지 않아 쓰지 않음(lit/swa.md §4.2) |
| 학습 epoch 안의 처리 | 기존 함수 그대로(MIT-BIH `train_one_epoch` + 가중 CE, 매 epoch `set_random_seed(seed)`; ETT `train_epoch`, head dropout 0.1, L1) | recipe 동일 |

## 3. arm (seed마다 짝)
- A0: ŵ. 다시 불러 validation을 재계산하고 저장 행의 값과 6자리 문자열이 같아야 한다(내장 재현 gate).
- SWA: w_SWA + BN 재계산.
- SWA-last: SWA 구간의 마지막 iterate w_K(자기 running BN 통계). "일정 lr로 K epoch 더 학습"의 효과와 "평균"의 효과를 가르기 위한 대조(lit/swa.md 권고 8).
- 없는 것: 같은 궤적의 순수 평균(A1). 기존 run이 epoch별 weight를 남기지 않았다. 한계로 적는다.

## 4. run
| 묶음 | 내용 | run |
|---|---|---|
| S1 | Spikformer(DE) MIT-BIH VAL=1 bias 끔 30 epoch, seed 42 / 7 / 2026 (A0가 없어서 새로 학습) | 3 |
| S2 | ETT SWA: {F, Spikformer(DE)} × ETTh1 / ETTm1 × H96 / H720 × seed 3개, ŵ = qa21 run | 24 |
| S3 | MIT-BIH SWA: {F, Spikformer(DE)} × seed 3개, F의 ŵ = qa22 F VAL=1 bias 끔 run(seed 42 = G1, 7 / 2026 = qa22v), Spikformer(DE)의 ŵ = S1 | 6 |
- S2는 qa21 checkpoint만 있으면 되므로 qa22와 동시에 돌 수 있다. S3은 qa22의 F run이 끝난 뒤 시작한다. 그때 qa22 F 행 3개의 줄 hash를 날짜 단 항목으로 고정한다.

## 5. 판정 (qa22와 같은 틀, 정확한 유리수)
- 각 model, 각 과제에서 d = SWA − A0(MIT-BIH: 100 × Δval_f1 %p, seed 3쌍), r = val_loss_SWA / val_loss_A0 − 1(ETT 12쌍).
- label: MIT-BIH ±0.5 %p와 2 / 3 seed, ETT R ±1 %와 8 / 12. bar: MIT-BIH +0.1 %p와 2 / 3, ETT R ≤ −0.5 %와 7 / 12. 반올림 상자, 보류 규칙, energy ≤ 1.5(test 입력 syops, SWA model 대 A0) 모두 qa22와 같다.
- screen(model마다): qa22의 5단계 순서. F와 Spikformer(DE)를 따로 판정한다.
- 보고(판정 없음): 상호작용 d_F − d_SF(seed 짝), SWA − SWA-last, SWA-last − A0, dataset × horizon별 평균 r, BN 재계산 전 · 후(진단).
- 결과의 처리: F가 pass면 SWA를 test 단계 확인으로 넘긴다(별도 등록; 그때 모든 비교 model에 같이 적용). F가 stop이고 Spikformer(DE)만 pass여도 보고만 한다.

## 6. 점검 (실행 전)
1. torch 1.12.0, swa_utils는 쓰지 않음(직접 구현). spikingjelly reset 확인.
2. 평균 정확성: SWA 구간 snapshot을 따로 저장한 smoke에서 offline 평균과 w_SWA의 최대 차이 ≤ 1e-6, n_models = K + 1.
3. BN: 재계산 뒤 `num_batches_tracked` = 학습 batch 수, momentum 복원, module mode 복원; reset 없이 돌린 결과와 다름을 확인.
4. lr trace: SWA 구간 모든 step에서 group lr = 0.1 × 초기 lr, scheduler 호출 없음.
5. A0 gate: 다시 불러 계산한 validation 값 = 저장 값(6자리 문자열). config.pt가 SWA run의 인자와 경로 · SWA 인자 말고 같음.
6. 기본 경로: SWA 인자가 없으면 train.py / train_forecast.py가 이전 code와 같은 명령 · 같은 출력(가짜 python 명령 점검 + 1 epoch 행 비교).
7. 같은 basin 진단(보고만): seed 42의 MIT-BIH F · Spikformer(DE), ETTh1 H96 F · Spikformer(DE)에서 w(t) = (1 − t) ŵ + t w_SWA, t = 0, 0.1, …, 1, 점마다 BN 재계산, validation 지표.
8. 판정기 test(심은 값), 명령 점검, smoke(과제 × model 1개씩, K를 1로 줄인 형태).

## 7. 사전 예상
- P1 F MIT-BIH: no clear difference, bar 미충족(Kaddour 외 2022: "SWA does not work well with Transformers"; AdamW).
- P2 F ETT: no clear difference. 평균 r은 음수(ReNF의 EMA가 ETT에서 MSE를 낮춤; 단 EMA이고 MLP, seed 1개).
- P3 Spikformer(DE)도 F와 같은 label.
- P4 SWA − SWA-last의 평균은 0 근처(일정 lr 0.1배는 작아서 iterate가 거의 움직이지 않음). 확신 낮음.

## 8. 구현 (qa22 tag에서 새 worktree, 기본 경로 불변)
- 새 인자(`train.py`, `train_forecast.py` 공통; 기본값 = 지금과 같은 경로):
  - `--swa_init <run dir>`: ŵ의 run 폴더. 그 안의 `model_state/config.pt`와 ŵ weight(MIT-BIH `best+model.pt` = 마지막 epoch, ETT `checkpoint.pth` = 최저 validation)를 읽는다.
  - `--swa_frac 0.25`: K = ceil(swa_frac × B). B = MIT-BIH는 저장 config의 epochs, ETT는 저장 행의 epochs_run이다.
  - `--swa_lr_frac 0.1`: 각 group lr = 초기 lr × 0.1, 일정.
- config 일치: 저장 config.pt의 인자가 이번 run 인자와 같아야 한다. 경로 · 폴더 · SWA 인자만 다를 수 있다. 다르면 학습 전에 멈춘다.
- 학습 loop: 기존 함수(`train_one_epoch` / `train_epoch`)를 K번 부른다. 매 epoch 끝에 float64로 누적 평균을 갱신한다. MIT-BIH는 원래처럼 epoch마다 `set_random_seed(seed)`를 부른다.
- 출력: 평소 log 구조(`log/best_log_0.csv`, `log/final+result.csv`, `model_state/{config.pt, best+model.pt}`)이고, 여기서 `best+model.pt` = BN을 다시 계산한 w_SWA다. 추가로 `swa_extra.csv`를 남긴다:
  - A0 gate 값(다시 계산한 validation과 저장 값)
  - SWA-last의 validation / test
  - K, 각 group lr, n_models, BN 재계산 batch 수
- runner: `SWA_INIT=<dir>` env가 있을 때만 위 인자를 넘기고, 폴더와 stdout 접미사 `_swa`를 붙인다. 없으면 지금과 같은 명령이다(명령 점검).

## 9. 한계
- SNN에 SWA를 쓴 선행 연구를 찾지 못했다(검색 결과 없음 ≠ 없음). 원 논문의 앙상블 근거(§3.5)는 출력이 weight에 대해 두 번 미분 가능하다고 가정하는데, hard spike는 그렇지 않다.
- 원 논문은 SGD · 영상 분류 · BN network · seed 3개다. AdamW에서의 결과는 엇갈린다.
- ŵ에서 다시 시작하므로 optimizer moment가 새로 시작된다(원 run의 AdamW state 없음).
- 순수 평균 arm 없음(3절). K · lr은 한 값만 본다(조정하지 않음).
- ETT의 ŵ와 비교 행은 qa21에서, MIT-BIH F는 qa22에서 온다. 결론은 규칙 (b) · VAL=1 조건에 한정한다.
