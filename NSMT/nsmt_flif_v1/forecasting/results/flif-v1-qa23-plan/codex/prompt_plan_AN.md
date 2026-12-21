너는 독립 계획 감사자다. 읽기 전용이다. 어떤 파일도 고치지 않는다. NSMT/docs/ASSESMENT.md에 append 금지(어떤 감사 파일에도 쓰지 않는다). 답은 한국어로, 표준 출력으로만 낸다.

## 대상

SWA(Stochastic Weight Averaging; Izmailov et al., UAI 2018)를 일부 과제에 적용하는 validation 단계 screen 계획(qa23 / E25)을 감사한다. 아직 코드도 쓰지 않았고 아무것도 돌리지 않았다. 이 감사를 반영해 구현 · 점검 · 사전 등록을 한다.

사용자 요청(12-21 원문): "[SWA (Stochastic Weight Averaging, Izmailov et al., UAI 2018)]를 일부 task에 대해서 진행해보자."

배경:
- 주 model F = pop LIF (나) = `rd_pop_lif_memd`(spiking dual-path; Neocortex LIF branch 4개 + resetting soma, hippocampus spiking attention). 비교 기준 Spikformer(DE) = `spkall_lif`.
- MIT-BIH(5-class beat 분류): 30 epoch, timm cosine(warmup 6, min_lr 0), AdamW, 마지막 epoch weight를 평가. `VAL=1`(`--mitbih_val`)이면 학습 파일의 stratified 5-fold 중 fold 0이 validation이다(beat 단위, 환자 분리 아님).
- ETT 예측: 규칙 (b) = early stopping patience 3, ReduceLROnPlateau, 최저 validation checkpoint(`checkpoint.pth`)로 test.
- screen 규칙(qa22와 같은 틀)은 `code/summarize_qa22.py`에 구현돼 있다. 계획은 같은 label / bar / 5단계 순서를 쓴다고 적는다.

입력(이 폴더의 `in/`):
- `plan_swa.md`: **주 감사 대상**.
- `lit/swa_literature.md`: 문헌 조사 노트. 이 노트의 137행 / 227행("MIT-BIH에는 validation split이 없다")은 틀렸고 계획 §0 item 5에서 정정했다. 노트의 다른 오류도 지적해도 된다.
- `probe/`: torch 1.12의 `torch.optim.swa_utils` 동작 탐침과 출력.
- `code/`: `train.py`(MIT-BIH), `train_forecast.py`(ETT), `utils.py`(`make_adamw`), `dataloader.py`(MIT-BIH loader, val split), `config.py`, `run_mitbih4.sh`, `run_ett_dual.sh`, `summarize_qa22.py`.

## 반드시 확인할 것 (최소 목록)

1. Izmailov Algorithm 1과 §3–4의 재현 정확성: ŵ를 평균에 넣는 것, capture 주기, budget 정의, K = ceil(0.25 B), 일정 lr = 초기 lr × 0.1의 근거, BN 재계산. 원 논문과 다르거나 근거가 약한 선택을 모두 찾는다.
2. ETT에서 B = epochs_run(early stopping이 멈춘 epoch 수)과 ŵ = 최저 validation checkpoint의 조합이 budget 정의와 맞는가. K가 1–3이 되는 run에서 SWA가 의미가 있는가.
3. 새 AdamW(moment 0)로 다시 시작하는 영향, AdamW weight decay가 lr에 비례해 함께 0.1배가 되는 점, 기존 scheduler를 쓰지 않는 점.
4. BN 재계산 절차: spiking neuron state reset(`functional.reset_net`), momentum None, 학습 loader의 sampler · augmentation · head dropout(training mode에서 dropout도 켜짐!), TailStatBN 같은 BatchNorm 하위 class, 재계산에 쓰는 data(train vs train+val).
5. arm(A0 / SWA / SWA-last)과 비교가 "평균의 효과"와 "일정 lr로 더 학습한 효과"를 실제로 가르는가. 빠진 대조.
6. A0 gate(다시 불러 계산한 validation이 저장 값과 6자리 문자열 일치)가 MIT-BIH와 ETT 각각에서 실제로 가능한가. 저장 행에 그 값이 있는가, 계산 경로가 같은가.
7. 판정: d = SWA − A0의 seed 짝, 12쌍 / 3쌍 규칙, energy 조건, 5단계 screen을 SWA에 그대로 쓸 때 문제가 없는가. F와 Spikformer(DE)를 따로 판정하는 것과 상호작용 보고.
8. 실행 순서와 의존: S1(Spikformer(DE) MIT-BIH VAL=1 새 학습), S2(qa21 ETT checkpoint), S3(qa22 F run 이후). checkpoint가 `/data`로 옮겨진 symlink인 점.
9. 구현 계획(§8): config 일치 점검, 기본 경로 불변, 출력 구조, seed 사용.
10. 사전 예상과 한계의 정확성.

## 출력 형식

1. 판정 한 줄: "승인" / "수정 후 승인" / "재설계 필요"와 이유.
2. 지적 목록: P1(결론 · 타당성을 바꿈) / P2(정확성 · 재현성) / P3(서술). 항목마다 위치(계획 §, 코드 파일:행), 무엇이 틀렸는가, 근거, 고칠 방법.
3. 계획이 맞게 한 것(짧게).
