# 감사 요청 (read-only): MIT-BIH에서 patch 개수(token 수)를 늘리면 성능이 떨어지는 이유 분석

너는 이 저장소의 감사 에이전트다. **읽기만 한다.** 파일을 만들거나 고치지 않는다(분석용 python은 stdout으로만, 파일 쓰기 금지). `NSMT/docs/ASSESMENT.md`에 아무것도 덧붙이지 않는다. 결과는 마지막 답(markdown, 한국어 문장 + 영어 paper 용어)으로만 낸다. 기록 속 약어(F/M/U/D, N-code)를 쓰지 말고 풀어 쓴다.

## 사용자 질문
"MIT-BIH에서 patch 개수를 늘리면 성능이 하락하는 이유를 분석해줘."

## 사실 (확인해 달라)
- code: `NSMT/nsmt_flif_v1/classification/` (model.py, layers.py, neurons.py, train.py, dataloader.py, energy.py). runner `classification/scripts/run_mitbih4.sh`.
- data: `5class_mitbih_train_7_187.csv` 등, window 187 sample (Kaggle MIT-BIH heartbeat, 125 Hz로 알고 있음 — dataloader / 기록으로 확인). 5 class (N, S, V, F, Q), 지표 macro-F1. 
- 기준 model `rd_pop_lif_memd`(pop LIF Neocortex, membrane query), 비교 `spkall_lif`(Spikformer(DE), Neocortex 없음). lr 0.01, 30 epoch cosine, emb 384, heads 8, hippo block 1, T_h = 4. head = token 평균 후 Linear(`_pool`, `_testing`).
- patch / stride → token 수: 32 / 16 → 11, 16 / 8 → 23, 8 / 4 → 46.
- 결과 위치(raw.txt의 RESULT 줄, 각 run 폴더의 `log/best_log_0.csv` 등 epoch별 기록, `dir=` 필드):
  - patch 32: `classification/results/flif-v1-mitbih-rd` (기준 model), `flif-v1-mitbih-r1` (spkall_lif), `flif-v1-mitbih-ctl` (기억 없는 대조 `_nml`, 순서 섞기 `_nshuf`).
  - patch 16, 8: `flif-v1-mitbih-nswap` (기준 model, spkall_lif, f-LIF α0.7 `rd_flif7_memd`, memory+f-LIF `rd_selflif_memd`), `flif-v1-mitbih-p8`.
  - patch 8 + head 정규화: `flif-v1-mitbih-p8hd01`, `-p8w05d01`, `-p8w1d01`, 요약 `flif-v1-mitbih-mitwd-s2-summary.md`, `flif-v1-mitbih-mitreg-*-summary.md`.
  - Neocortex 발화: `flif-v1-mitbih-neofire.{md,json}` (token 11 / 23 / 46).
  - 기록: `docs/MODI_PROJECT_LOG.md`의 12-02 ~ 12-11 nswap, neofire, mitreg, mitwd 항목.

## 내 가설 목록 (각각 자료로 검증 / 반증해 달라)
1. **token 하나의 정보량**: patch 8 = 8 sample(125 Hz면 64 ms). QRS 폭(80–120 ms)보다 짧아 한 token이 파형 형태 하나를 담지 못한다. 형태를 attention / Neocortex로 다시 조립해야 한다.
2. **head의 평균 희석**: head가 token 평균이라 token이 많을수록 판별 token(QRS 주변)의 몫이 희석된다.
3. **spiking attention의 크기**: softmax 없는 q·k^T · scale 이라 key 수 N에 비례해 attention 출력 크기가 커진다(scale이 N과 무관하게 고정인지 확인). N이 4배면 v_lif 앞 입력 분포가 달라져 발화가 포화하거나 변한다.
4. **최적화 / 과적합**: 같은 lr·epoch에서 train 손실·validation 곡선이 patch별로 어떻게 다른가(과소적합인지 과적합인지). patch 8 + head 정규화가 회복시키지 못한 사실(−2.3 %p)이 무엇을 말하나.
5. **class별**: 어느 class(S, F 등 소수 class)에서 주로 떨어지는가(per-class F1이 기록에 있으면).
6. **Neocortex 몫**: patch 8에서 기준 model − Spikformer(DE)가 patch 32보다 커지는데(기록: +0.51 → +1.37 %p?) 두 model 모두 절대 성능이 떨어진다 → 하락의 주원인은 Neocortex가 아니라 공통 부분(embedding / attention / head)에 있다.
7. **energy**: token 수에 비례해 synaptic operation이 늘어난다(7.7 → 13.4 → 24.9 μJ 근처).

## 요청
- 각 가설에 대해: 지지 / 반증 / 판단 불가, 근거 수치(파일 경로와 함께), 계산 방법.
- 내가 놓친 원인(예: padding 비율 — 187 sample에 stride 4의 token_pad, 마지막 token, BN 통계, T_h 반복 구조, relative position bias가 꺼진 것 `ssa_pe 0`, lr이 token 수와 상호작용, batch당 연산 등).
- 가장 그럴듯한 설명 1–2개와 그것을 확정할 최소 실험(이번에는 실행하지 않음; run 수와 판정 규칙 포함).
- 문헌: patch 크기와 성능의 관계(PatchTST의 patch length ablation, ECG heartbeat 분류에서 patch / token 크기) 중 네가 확인할 수 있는 것만, 확인 못 하면 "확인 못 함"이라고 적어라.
