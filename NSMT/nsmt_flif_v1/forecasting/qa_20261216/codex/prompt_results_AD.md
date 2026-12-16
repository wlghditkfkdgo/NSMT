# Codex 감사 AD — qa18 결과 감사 (읽기 전용)

너는 독립 결과 감사자다. 읽기 전용으로 일한다. 파일을 만들거나 고치지 말고, `NSMT/docs/ASSESMENT.md`에 append 금지, 모델 학습 금지.

## 배경
- qa18은 사전 등록(commit 8633c526a, 등록 문서 사본: `/home/yschoi/codex_audit_qa16_20261215/AD/prereg_final_qa18.md`)대로 돌린 ETT 예측 실험이다.
  - (PS, 사용자 항목 3) patch 32를 유지하고 stride 16 / 8 / 4 / 2 / 1(token 6 / 10 / 18 / 34 / 66)로 줄인 pop LIF (나)(F)와 Spikformer(DE)(D), 저장 P8 / S4(24 token)와 비교.
  - (SY, 사용자 항목 1) SpikF의 temporal synchronization(step마다 같은 target으로 L1, `--step_loss 1`)만 지금 recipe에 넣은 F8y · D8y.
  - ETTh2 / ETTm2 × H96 / H720 × seed 42 / 7 / 2026 = 12쌍. 판정 규칙, 보류 규칙, 결정 표, 후속 조건, 금지 문장은 등록 문서 3 · 8 · 9절에 있다.
- 사용자의 항목 3 원문: "[patch 32 + slide 8] 혹은 [patch 32 + slide 1] 과 같이 patch size는 늘리되, patch overlap을 축소하고 token 개수를 늘리는 실험". 입력 96 고정에서는 stride를 줄이면 overlap이 커진다. 나는 예시(S8, S1)를 따랐고 이 충돌을 사용자에게 알렸다(등록 문서 0절).

## 자료 (모두 `/home/yschoi/codex_audit_qa16_20261215/AD/` 아래)
- `raw/*.raw.txt`: 새 suite 3개(qa18pstr 120행, qa18sync 24행, qa18-repro gate 3행)와 판정기가 쓰는 저장 suite 4개.
  - 주의: S16 행은 RESULT 줄에 `stride=` 칸이 없다. patch 32에서 기본 patch stride(`token_step` 0 = patch / 2 = 16)를 썼기 때문이다. `logargs.txt`의 `stride 9`는 예전의 무관한 option(`--patch_stride`, dest stride)이다. S8 run의 logargs는 `token_step 8`이다.
  - 저장 행: F8 H96 = `flif-v1-ett-hdrop0.1h96`, F8 H720 = `flif-v1-ett-hdrop0.1`, D8 H96 = `flif-v1-ett-qa17p32`의 patch 칸 없는 spkall_lif 행, D8 H720 = `flif-v1-ett-hd01-wo96`, F32s32 · D32s32 = `flif-v1-ett-qa17p32`의 patch=32 stride=32 행. 모두 seq_len 96, drop 0.1, hwd 10, pe 0.
- `judge/flif-v1-qa18-summary.md`, `judge/flif-v1-qa18-decision.json`: driver가 끝에 자동으로 돌린 등록 판정기 출력.
- `code/summarize_qa18.py`, `code/test_summarize_qa18.py`: 등록 판정기와 그 시험.
- `recompute_qa18.py`, `recompute_qa18_out.md`: 내가 판정기 code를 쓰지 않고 따로 짠 재계산(행 선택도 따로). 모든 비교의 R · 낮은 쌍 수 · 판정 · margin · energy · bar · 효율 · validation 비, Spearman, interaction, rho_neo가 판정기와 같았다.
- `lastmse_qa18.py`, `lastmse_qa18_out.md`: 보고용 민감도. validation으로 고른 epoch 대신 마지막 epoch의 test MSE(`last_mse`)로 R을 다시 계산했다(등록 판정이 아니다).
- `pool_log_excerpt.txt`: precheck · gate · stage · RESULT 개수 줄.

## 내가 결과 기록에 쓰려는 판독 (초안; 과대 해석과 오류를 찾아 달라)
1. 항목 3: 채택 후보 없음 → P8 / S4 유지("no eligible adoption candidate -> keep P8 / S4"). 효율 기준은 S16(R −0.20 %, 0.310배)과 S8(R +0.01 %, 0.513배)에서 충족: 비슷한 정확도에 적은 synaptic energy 추정치이며 정확도 주장이 아니다.
2. token을 늘린 S2(34 token) R +0.21 %, S1(66 token) +0.92 %는 둘 다 no clear difference이고 energy 1.72배 / 3.34배라 채택 불가. token 수와 R의 Spearman +0.90(보고). last-epoch 민감도에서는 S1 +5.96 %(0 / 12), S2 +3.56 %(1 / 11)로 token이 많을수록 나빠지며, 조기 종료가 이 차이를 가린다. 원인은 flat head 크기 · overlap · sequence 길이가 함께 바뀌는 묶음이라 token 수 하나로 돌리지 않는다.
3. 같은 token에서 F와 D: 다섯 stride 모두 F가 뚜렷이 낫지 않다(T2 R −0.03 … +0.70 %).
4. 항목 1: step loss는 F R −0.56 %(11 / 12 낮음), D R −0.62 %(10 / 12)로 둘 다 no clear difference, bar 미달(MAE margin +0.0006 / +0.0009 < 0.001) → 두 model 모두 "no basis to use the step loss". 방향은 쌍 대부분에서 같지만 크기가 등록 문턱 아래다. last-epoch에서는 F −1.08 %(12 / 12), D −0.73 %(10 / 12)(보고만, 등록 판정 아님). interaction +0.06 %p.
5. 예상 15 / 15 맞음(맹검 아님; smoke 일부를 본 뒤 적음).
6. 등록 후속 조건(T1 better, T1 bar, SY 후보)은 하나도 충족되지 않았다. 등록 9절대로 dataset · 입력 길이 · bias를 바꿔 다시 찾지 않는다. 사용자가 원한 "overlap 축소 + token 증가"를 함께 이루려면 입력을 늘려야 하고, 이것은 사용자 결정이다.

## 해 달라는 것
1. raw에서 직접 다시 계산해서 판정기 출력의 주요 수치(T1 · T2 · T3 · SY, 보고 행, 칸별 판독, 예상 채점)를 대조하라. 행 선택(특히 S16, 저장 행)과 fail-closed 조건이 맞는지 확인하라.
2. 판정기가 등록 문서 3절 결정 표 · 보류 규칙 · recipe 실패 규칙 · 이름 짓기 규칙을 그대로 적용했는지 확인하라. 반올림 경계 보류가 정말 없는지도 확인하라.
3. 위 판독 1–6을 검토하라. 등록 문서 8절 금지 문장, 과대 해석, 빠진 단서(같은 test 집합 하나, 3 seed, syops 추정, head dropout 선택 이력, 저장 행 batch 차이 등)를 지적하라.
4. last-epoch 민감도를 어떻게 적어야 하는지(등록 판정과 섞이지 않게) 제안하라. 특히 SY F의 last-epoch −1.08 %(12 / 12)를 어떤 말로 보고해야 공정한지.
5. 사용자 항목 1 · 3에 대한 답으로 쓸 수 있는 문장과 쓸 수 없는 문장을 영어 한 줄씩 제안하라.

## 출력 형식
- 맨 위에 종합 판정: "그대로 사용" / "고친 뒤 사용" / "사용 불가".
- 그다음 P1(반드시 고침) / P2(고치는 것이 좋음) / P3(표현) 목록. 각 항목에 근거 파일과 줄, 고칠 방법.
- 확인한 것과 확인하지 못한 것을 따로 적어라.
- 한국어로 쓰되 paper 용어는 영어로 둔다.
