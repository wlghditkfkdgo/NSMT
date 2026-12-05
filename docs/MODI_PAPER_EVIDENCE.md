# MODI 논문 근거 기록 ("[NSMT] f-LIF neuron neocortex", branch `exp/nsmt-flif-neo`)

논문을 쓸 때 바로 쓸 수 있도록 핵심 결과를 정리한다. 각 결과마다 다음을 적는다.
- 주장할 수 있는 문장
- 조건
- 설정
- 표
- 출처(commit / tag / 파일 / 명령)

**규칙**
- 실험의 전체 경과와 사전 등록은 `docs/MODI_PROJECT_LOG.md`에 있다. 이 문서는 그중 논문에 쓸 결과만 모은다.
- 항목은 날짜와 함께 추가한다. 이미 쓴 항목을 고칠 때는 지우지 않고, 그 항목 끝에 "정정 (날짜)"을 덧붙인다.
- 표의 숫자는 손으로 옮기지 않는다. 항목마다 적힌 script가 commit된 JSON에서 만든 값만 쓴다.

---

## E1. Neocortex 제거 ablation: 입력 길이(token 수)에 따른 Neocortex 효과 — 2026-12-05 기록

**중요도:** 사용자 지정 "매우 중요" (12-05: "해당 실험 결과는 매우 중요해. 반드시 문서에 기록해두고 추후에 논문 작성 시에 활용할 수 있도록 해줘").

### E1.1 한 문단 요약
- **input 96(24 token):** Neocortex를 빼도 H720 예측 정확도가 같다. ETT 4개 dataset 모두에서 그렇다.
- **input 336 / 720(84 / 180 token):** Neocortex가 있는 model의 H720 MSE가 뺀 model보다 낮다. 쌍별 비율 평균으로 1.1 % / 4.6 %다(ETTh1 / ETTm1).
  - seed 평균끼리 "빼면 나빠지는 정도"로 보면 ETTh1 +1.1 % / +9.1 %, ETTm1 +1.1 % / +1.1 %다(표 1의 Δ).
- **추세:** 그 차이는 token 수가 많을수록 커진다.
- **energy:** 두 model의 차이는 1 % 안이다.
- **해석:** token 축(T = N)의 memory인 Neocortex의 기여는 token 열이 길 때 나타난다.

### E1.2 주장할 수 있는 것 / 조건 / 쓸 수 없는 것
결과를 보기 전에 log(12-05 16:03)에 고정해 둔 주장 지도를 적용했다.

**쓸 수 있다**
- (C1) Neocortex를 제거하면, token 24개에서는 H720 정확도가 변하지 않는다. token 84 / 180개에서는 Neocortex가 있는 model의 MSE가 1.1 % / 4.6 % 낮다(쌍별 비율 평균). Neocortex의 기여는 token 수와 함께 커진다.
  - 사전 판정:
    - input 336: better, 채택 기준 통과(경계값).
    - input 720: better, 통과.
    - 효과 변화 G는 336, 720 모두 grows.
    - 주장 판정은 supported.
- (C2) Neocortex는 긴 token 열에서 model이 덜 나빠지게 한다(robustness).
  - ETTh1에서는 긴 입력이 두 model 모두를 나쁘게 한다. 나빠지는 폭은 input 720 − 96 기준으로 Neocortex가 있으면 +8.9 %, 없으면 +19.0 %다.
- (C3) 긴 입력이 도움이 되는 ETTm1에서는, Neocortex가 input 336 / 720에서 약 1.1 %를 더한다. input 96에서는 이 몫이 0이다(+0.15 %).

**조건을 꼭 붙인다**
- H720(긴 예측 길이)에서만 성립한다.
  - H96에서는 input 336에서 오히려 Neocortex가 있는 쪽이 나쁘다(R +1.03 %, 6쌍 중 5쌍). H96만으로 판정하면 "opposite"다.
- ETTh1 / ETTm1에서만 확인했다. ETTh2 / ETTm2의 긴 입력은 학습 run이 없다(not run).
- seed 3개다. 주 판정은 입력 길이마다 6쌍이다.
- input 336의 better는 경계값이다. R −1.085 %이고, 낮은 쌍이 정확히 4 / 6이다.
- input 720의 크기는 ETTh1 seed 42 한 쌍(−16.7 %)이 키운다.
  - 이 run은 w/o 쪽 head refit이 학습 head보다 test를 나쁘게 만들었다(0.5698 → 0.6050).
  - 나머지 5쌍도 모두 full이 낮다. 평균은 −2.1 %다.
  - 학습 head끼리 비교해도 −5.8 %(5 / 1)로 better다.
- 이 ablation은 Neocortex만 빼는 것이 아니다. attention의 query 출처도 Neocortex에서 hippocampus 자신으로 바뀐다. 구조상 피할 수 없다(E1.3).

**쓸 수 없다**
- "Neocortex 덕분에 입력이 길수록 정확도가 오른다."
  - full model도 H720에서 입력이 길다고 평균으로 좋아지지 않는다(input 720 − 96: +1.0 %, no clear difference).
  - "token이 길수록 성능이 오른다"는 12-05 06:55 입력 길이 시험에서도 지지되지 않았다.
- "본표 설정(input 96)의 성능에 Neocortex가 기여한다." 표 2에서 차이가 없다.
- "모든 예측 길이에서 기여한다."
- "attention(SSA) 기반 model보다 낫다"를 일반화하는 것. w/o Neocortex model은 Spikformer식 SSA model과 같은 구조다(E1.3). 비교 범위는 이 ablation뿐이다.

### E1.3 설정 (재현에 필요한 것)

**model**
- **Full = pop LIF (나)** (condition `rd_pop_lif_memd`, runner `nsmt_flif_v1/forecasting/scripts/run_ett_dual.sh`).
  - flags: `--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif --neo_readout memd`
  - **Neocortex:** population LIF(branch time constant 4 / 8 / 16 / 32, soma)가 token 축을 따라 token 1번부터 N번까지 순서대로 돈다(T = N). membrane shortcut이 있다. 출력은 soma membrane(memd)이다.
  - **Hippocampus:** 각 patch를 T_h = 4번 반복한다. spiking attention의 query는 Neocortex membrane에서, key / value는 hippocampus 자신에서 온다. 모든 neuron은 LIF다. relative position bias는 없다(pe 0).
- **w/o Neocortex** (condition `spkall_lif`, runner `run_ett_mixer.sh`).
  - flags: `--model myModel --hippo_ssa --hippo_T 4 --neuron_all lif`
  - Neocortex를 빼면 query를 줄 곳이 hippocampus 자신뿐이다. 그것이 같은 attention module(`SSA_rel_scl`, `q_from_kv False`)이다.
  - 같은 것: dataset별 HP 표(두 runner가 글자 그대로 같다), T_h, neuron, position bias 없음, head, 학습 loss.
  - `--no_neo`는 쓸 수 없다. `hippo_xattn`과 같이 쓸 수 없게 막혀 있고, 쓰면 attention까지 없어진다(`model.py` 421 / 760행).
  - 실제로 학습한 것은 module을 뺀 model을 처음부터 다시 학습한 run이다(일반적인 ablation 방식). 학습 후 module을 끄는 lesion 방식이 아니다.

**data와 평가**
- **data:** ETT(ETTh1, ETTm1; 표 2는 ETTh2 / ETTm2 포함), multivariate(7 channel), channel 독립.
  - 표준 분할: 12 / 4 / 4개월(ETTm은 ×4).
  - train 구간으로 맞춘 StandardScaler를 쓴다.
  - test 구간의 예측 대상은 입력 길이와 관계없이 같다. test 시작 경계가 `16개월 − seq_len`이라서다. 예: ETTh1 test 2161 window.
- **입력:** window마다 channel별로 mean / std 정규화를 한다(학습하지 않음). patch 8, stride 4이고 끝에 patch 하나를 덧붙인다.
  - input 96 / 336 / 720 → 24 / 84 / 180 token.
  - 표 2의 P32 / S16 → 6 token.
- **학습 (runner 기본값, `classification/train_forecast.py`):**
  - L1 loss, AdamW, batch 64.
  - ReduceLROnPlateau(validation L1; patience 2, factor 0.1, cooldown 1).
  - validation L1 기준 early stopping(patience 10). 가장 좋은 validation weight로 test한다.
  - aux loss 없음.
  - dataset별 HP:

| dataset | emb | heads | MLP ratio | Neocortex 층 | lr | epoch 상한 |
|---|---|---|---|---|---|---|
| ETTh1 | 32 | 2 | 1 | 2 | 5e-4 | 50 |
| ETTm1 | 64 | 8 | 1 | 2 | 1e-3 | 50 |
| ETTh2 | 64 | 8 | 0.5 | 1 | 5e-4 | 100 |
| ETTm2 | 64 | 16 | 1 | 2 | 5e-4 | 50 |

- **head (wd3) — 두 model에 똑같이 준다:**
  - 학습된 body를 고정한다.
  - flat head 입력(token별 hippocampus spike의 T_h 평균, N × D 차원)에 bias 없는 linear head를 다시 맞춘다.
  - train split에서 data scale L1, AdamW lr 1e-3, batch 4096행, 0 초기화, decoupled weight decay 3, 최대 30 epoch로 학습한다.
  - epoch은 validation L1로 고른다(patience 3). test는 한 번만 잰다.
  - 사용자 결정(12-02 wd3 채택, 12-05 "wd3 우리 모델에만"). ablation에서는 뺀 module 하나만 달라야 하므로 w/o 행에도 같은 refit을 준다(log 12-05 15:51 근거).
- **지표:** test MSE / MAE(정규화된 data, 모든 window × step × channel).
- **energy:** syops로 센 synaptic energy(`syn_energy_uJ`).
- **seed:** 42, 7, 2026.
- **판정 규칙 (사전 고정):**
  - R = 쌍별 (MSE_full / MSE_w/o − 1)의 평균이다.
  - "better"는 R ≤ −1 %이고 쌍의 2 / 3 이상이 낮을 때다(6쌍이면 4쌍, 12쌍이면 8쌍).
  - 채택 기준: 평균 MSE와 MAE가 모두 0.001 이상 낮고 energy가 1.5배 이하다.
  - 효과 변화: G = r(L) − r(96)(%p). 평균 ≤ −1이고 2 / 3 이상이 음수면 "grows"다.

### E1.4 표 (`nsmt_flif_v1/forecasting/paper_ablation_neocortex.py`가 생성; 손으로 고치지 않음)
- **값의 형식:** 평균 ± 표본 표준편차(seed 3개)다.
- **Δ:** Neocortex를 뺐을 때의 MSE 변화(w/o / Full − 1, seed 평균끼리)다. + 이면 빼면 나빠진다는 뜻이다.
  - 사전 판정의 R은 쌍별 Full / w/o − 1의 평균이라 부호와 크기가 조금 다르다.
- **energy:** 표 칸들의 평균이다.
- **같은 표의 다른 형식:**
  - Markdown 원본: `NSMT/nsmt_flif_v1/forecasting/results/paper-ablation-neocortex-20261205.md`
  - LaTeX 표 1 / 2: 같은 이름의 `.tex`

**표 1 (주). ETTh1 / ETTm1, horizon 720, patch 8 / stride 4, 두 model 모두 wd3 head**

| input (tokens) | model | ETTh1 MSE (Δ) / MAE | ETTm1 MSE (Δ) / MAE | energy (µJ) |
|---|---|---|---|---|
| 96 (24) | Full (pop LIF (나)) | 0.4687 ± 0.0016 / 0.4583 ± 0.0006 | 0.4541 ± 0.0006 / 0.4288 ± 0.0005 | 31.2 |
| 96 (24) | w/o Neocortex | 0.4680 ± 0.0041 (-0.2 %) / 0.4578 ± 0.0023 | 0.4535 ± 0.0021 (-0.1 %) / 0.4280 ± 0.0007 | 31.1 |
| 336 (84) | Full (pop LIF (나)) | 0.4774 ± 0.0056 / 0.4732 ± 0.0030 | 0.4168 ± 0.0054 / 0.4143 ± 0.0012 | 109.0 |
| 336 (84) | w/o Neocortex | 0.4828 ± 0.0103 (+1.1 %) / 0.4754 ± 0.0032 | 0.4215 ± 0.0032 (+1.1 %) / 0.4154 ± 0.0022 | 108.4 |
| 720 (180) | Full (pop LIF (나)) | 0.5103 ± 0.0059 / 0.4833 ± 0.0019 | 0.4230 ± 0.0054 / 0.4182 ± 0.0041 | 233.9 |
| 720 (180) | w/o Neocortex | 0.5569 ± 0.0424 (+9.1 %) / 0.4942 ± 0.0162 | 0.4278 ± 0.0019 (+1.1 %) / 0.4193 ± 0.0030 | 232.1 |

- **사전 판정 (H720, 6쌍, Full vs w/o):**

| input | R | 낮음 / 높음 | 판정 | 채택 기준 |
|---|---|---|---|---|
| 96 | +0.15 % | 2 / 4 | no clear difference | 미달 |
| 336 | −1.09 % | 4 / 2 | better | 통과 |
| 720 | −4.55 % | 6 / 0 | better | 통과 |

- **효과 변화:** 336 −1.24 %p(4 / 2) grows, 720 −4.71 %p(6 / 0) grows. **주장 판정: supported.**
- ETTh1 input 720 w/o의 표준편차(0.0424)가 큰 것은 seed 42(0.6050) 때문이다(E1.2).

**표 2. ETT 4개, horizon 720, input 96, 두 model 모두 wd3 head**

| setting | model | ETTh1 MSE (Δ) / MAE | ETTh2 MSE (Δ) / MAE | ETTm1 MSE (Δ) / MAE | ETTm2 MSE (Δ) / MAE | energy (µJ) |
|---|---|---|---|---|---|---|
| P8/S4 (24 tokens) | Full (pop LIF (나)) | 0.4687 ± 0.0016 / 0.4583 ± 0.0006 | 0.4178 ± 0.0019 / 0.4347 ± 0.0008 | 0.4541 ± 0.0006 / 0.4288 ± 0.0005 | 0.4024 ± 0.0003 / 0.3946 ± 0.0001 | 36.2 |
| P8/S4 (24 tokens) | w/o Neocortex | 0.4680 ± 0.0041 (-0.2 %) / 0.4578 ± 0.0023 | 0.4182 ± 0.0006 (+0.1 %) / 0.4344 ± 0.0004 | 0.4535 ± 0.0021 (-0.1 %) / 0.4280 ± 0.0007 | 0.4031 ± 0.0005 (+0.2 %) / 0.3945 ± 0.0002 | 36.1 |
| P32/S16 (6 tokens) | Full (pop LIF (나)) | 0.4838 ± 0.0043 / 0.4674 ± 0.0019 | 0.4165 ± 0.0007 / 0.4325 ± 0.0003 | 0.4636 ± 0.0025 / 0.4300 ± 0.0010 | 0.3994 ± 0.0010 / 0.3925 ± 0.0004 | 10.4 |
| P32/S16 (6 tokens) | w/o Neocortex | 0.4738 ± 0.0019 (-2.1 %) / 0.4633 ± 0.0009 | 0.4143 ± 0.0021 (-0.5 %) / 0.4315 ± 0.0011 | 0.4643 ± 0.0022 (+0.1 %) / 0.4297 ± 0.0008 | 0.3993 ± 0.0006 (-0.0 %) / 0.3927 ± 0.0006 | 10.1 |

- **사전 판정 (H720, 12쌍):**
  - P8 / S4: R +0.01 %(6 / 6), no clear difference, 차이 −0.00007 / −0.00041, 미달.
  - P32 / S16: R +0.62 %(4 / 8), no clear difference, 차이 −0.00287 / −0.00132, 미달. **w/o가 0.001 넘게 낮다.**
- 표 2의 P8 / S4 ETTh1 / ETTm1 행은 표 1의 input 96 행과 같은 run이다.

**보충 표 (보고만):** `paper-ablation-neocortex-20261205.md`의 Table S1(H96)과 S2(학습 head).
- **H96:** input 336에서 Neocortex가 있는 쪽이 낮지 않다(ETTh1 −1.3 %, ETTm1 −0.7 %; 빼는 쪽이 낮음).
- **학습 head:** input 720에서 ETTh1 +10.9 %, ETTm1 +2.0 %로 같은 방향이다. 다만 input 336 ETTm1은 −3.1 %로 반대다.

### E1.5 논문 문장 초안 (영어; 위 조건 안에서만)
> **Ablation: the Neocortex and the number of tokens.** We remove the Neocortex and retrain the model from scratch with the same recipe; without the Neocortex, the hippocampal attention takes its queries from its own tokens, which yields a Spikformer-style self-attention model with identical hyperparameters, head and energy budget (within 1 %). With the standard input length (96 steps, 24 tokens), removing the Neocortex leaves the 720-step forecasting accuracy unchanged on all four ETT datasets. With longer inputs on ETTh1 and ETTm1 (336 and 720 steps, i.e. 84 and 180 tokens), the full model's MSE is 1.1 % and 4.6 % lower than without the Neocortex (mean ratio over seed-dataset pairs; lower in all 6 pairs at 180 tokens), and the gap grows with the number of tokens. The Neocortex, which integrates the token sequence over time (T = N), therefore matters when the token sequence is long: it keeps the model from degrading on long inputs (ETTh1) and adds to the gain from longer context where such a gain exists (ETTm1).

- 초안을 쓸 때 함께 적을 한계:
  - H720에 한정된다.
  - ETTh1 / ETTm1, seed 3개다.
  - 본표 설정(input 96)에서는 Neocortex의 정확도 기여가 없다.
  - query 출처도 함께 바뀐다.

### E1.6 예상되는 리뷰 질문과 답
- **"w/o Neocortex model은 그냥 Spikformer 아닌가?"**
  - 그렇다. 구조상 Neocortex를 빼면 Spikformer식 SSA가 남는다.
  - HP, head, energy가 같으므로 "같은 조건의 SSA 대비 Neocortex의 몫"으로 해석할 수 있다.
- **"본표는 input 96인데 Neocortex 효과는 긴 입력에서만 보인다."**
  - 사실이다. 본표의 정확도는 Neocortex 없이도 같다.
  - 긴 입력 설정의 결과를 본표로 쓸지는 사용자가 결정할 일이다. 다만 ETTh1에서는 긴 입력이 모든 model의 절대 정확도를 낮춘다.
- **"head refit을 두 model에 같이 줬나?"**
  - 그렇다(주 판정).
  - 우리 model에만 준 비교는 input 96에서도 −2.6 %가 나오는데, 이것은 refit의 몫이다(log 12-05 15:54). ablation 근거로 쓰지 않는다.
- **"한 seed가 결과를 만든 것 아닌가?"**
  - input 720의 6쌍이 모두 같은 방향이다. 가장 큰 쌍을 빼도 평균 −2.1 %다.
  - 학습 head로도 −5.8 %다.

### E1.7 강화하려면 (아직 안 한 것)
- ETTh2 / ETTm2의 input 336 / 720 학습(두 model, 48 run)과 refit. 4개 dataset으로 넓힌다.
- seed 추가. 6쌍 판정을 12쌍 이상으로 늘린다.
- H96에서 효과가 없는 이유 분석.

### E1.8 출처

| 내용 | commit / tag | 파일 |
|---|---|---|
| input 96, ETT 4개, H720 ablation (표 2) | 사전 등록 `dcea605cf`, 결과 `a58e19073`, tag `exp/nsmt-flif-neo-20261205-ablneo` | `classification/head_refit_abl.py`, `forecasting/summarize_ablneo.py`, `results/flif-v1-ett-ablneo-{refit/,summary.md,decision.json}` |
| 긴 입력 ablation (표 1) | 사전 등록 `0967e960f`, 결과 `ea2e7f87f`, tag `exp/nsmt-flif-neo-20261205-abllen` | `classification/head_refit_abllen.py`, `forecasting/summarize_abllen.py`, `results/flif-v1-ett-abllen-{refit/,summary.md,decision.json}` |
| 긴 입력 학습 run (두 model) | tag `exp/nsmt-flif-neo-20261205-lenp8` (`871f8b22a`) | `results/flif-v1-ett-lenp8-{336,720}/raw.txt`, full refit `results/flif-v1-ett-lenp8-refit/` |
| 논문 표 | 이 문서가 들어간 commit | `forecasting/paper_ablation_neocortex.py` → `results/paper-ablation-neocortex-20261205.{md,tex}` |
| 경과와 판정 전문 | — | `docs/MODI_PROJECT_LOG.md` 12-05 15:51, 15:54, 16:03, 16:08 항목 |

- 경로는 `NSMT/nsmt_flif_v1/` 아래다.
- 표 다시 만들기: `cd NSMT/nsmt_flif_v1/forecasting && python paper_ablation_neocortex.py`(env `snn_recall`). commit된 JSON만 읽고, summarize의 점검을 모두 다시 돈다.
- checkpoint, stdout, refit log는 local에만 있다.
