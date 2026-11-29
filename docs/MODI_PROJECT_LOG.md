# MODI_PROJECT_LOG — NSMT 수정 연구(신피질 경로 f-LIF 교체) 기록

이 파일은 실제 Git 저장소 루트의 `docs/MODI_PROJECT_LOG.md`이다. `NSMT/docs/MODI_PROJECT_LOG.md`는 이 파일을 가리키는 링크로, 별도의 기록을 만들지 않는다.
2026-10-14 이후 **NSMT 수정 연구**(아래 §1의 아이디어)에 관한 모든 로그·실행·결과 분석은 이 파일 끝에 날짜별로 append한다. 기록 규칙은 `docs/PROJECT_LOG.md`의 운영 규칙(2026-09-10 도입, 1–8항)을 그대로 따른다: `main`에 직접 커밋하지 않고 `exp/<실험명>` 브랜치에서 작업하며, 실험마다 목적·브랜치·기준 commit·코드/설정 변경·데이터와 분할·환경·명령·seed·하이퍼파라미터·지표·산출물 위치·검증·한계·결론·commit/tag 를 적고, 하지 않은 것은 "not run"으로 적는다. 정정은 새 항목으로 append하며 과거 항목은 고치지 않는다. 항목 머리의 시각은 작성 시점의 `date` 출력이다.

이전 연구 계열(neorecall, f_lif_pop_v1–v3)과 NSMT 논문 재현(`nsmt_base`)의 기록은 `docs/PROJECT_LOG.md`에 있다. 이 파일은 그 뒤를 잇는 새 계열의 기록이다.

---

## 2026-10-14 21:45 KST — 아이디어 정리: 신피질 경로의 뉴런을 f-LIF로 교체 (실행 전, 설계·검토 기록)

**사용자 요청 (10-14):** (1) `NSMT/papers/NSMT_method_summary.md`로 연구 목적·방법·원하는 결과 방향 파악, (2) `nsmt_base`의 NSMT 구현 확인, (3) 아래 아이디어 검토, (4) 추가로 정해야 할 것 정리, (5) 이 문서 작성. 이후 모든 로그와 결과 분석을 이 문서에 기록한다.

**브랜치·기준:** `exp/nsmt-flif-neo`, 기준 commit `dd2d4c9ea` (= `exp/nsmt-base` HEAD = `origin/exp/nsmt-base`; `nsmt_base` 코드가 `main`에 없으므로 `origin/main`이 아니라 여기서 분기). 기존 로컬 변경(미추적 로그·보정 파일)은 보존했다. 이 항목은 **실행 전 설계 기록**이며 학습·평가는 not run.

### 1. 원 연구(NSMT 논문)의 목적·방법·원하는 결과 — 요약 (`papers/NSMT_method_summary.md`)

- **문제.** 시계열 모델은 고정 길이 look-back 윈도우를 섞어서 학습하므로 윈도우 밖의 장기 의존성을 못 본다. 실제 시계열의 에너지는 저주파(느린 추세)에 몰려 있으므로, 과거 전체 대신 **현재 윈도우의 저주파 성분**을 기억하면 된다. 스파이킹 뉴런은 저역 통과 필터처럼 동작하고 에너지가 싸다.
- **구조(CLS 이론).** 두 경로가 공통의 패치열 입력을 받는다. **신피질 경로**: 스파이킹 시간 축 T를 평균으로 접고 **패치 순서 축 N을 스파이킹 시간 축으로 쓴다(T = N)**. Spiking Embedding(Linear–BN–LIF) 뒤에 Spiking MLP M개. 학습 시 약한 디코더(선형 1층)가 DCT 저주파 목표(비율 k)를 재구성하도록 보조 손실 L_aux를 건다. **해마 경로**: 같은 Spiking Embedding 뒤에, 신피질 출력과 원소곱(AND)한 것을 key/value로, 해마 임베딩을 query로 하는 spiking cross-attention(Memory Replay) + Spiking MLP 2층 FFN. 잔차는 IAND `x ⊙ (1 − f(x))`. 마지막 head만 비스파이킹 선형층.
- **손실.** L = (1−α)·L_task + α·L_aux. 예측은 L1 학습, MSE/MAE 평가.
- **원하는 결과 방향.** (i) 보조 감독으로 신피질이 추세 기억을 학습하고, (ii) 그 기억을 cross-attention으로 돌려주면 장기 예측이 좋아지고, (iii) T = N이면 위치 부호화·중복 계산 없이 효율이 오르며, (iv) IAND로 에너지가 크게 준다. 예측·이상 탐지·분류에 하나의 설계로 대응.

### 2. `nsmt_base`의 NSMT 구현 확인 (`NSMT/nsmt_base/forecasting/`, = 공개 저장소 `origin/main:forecasting/`)

ETT 재현 점검은 16/16 칸이 논문 Table 13과 일치했다(PROJECT_LOG 2026-10-14 21:19). 이번 아이디어와 직접 관련된 구현 사실만 적는다(전체 대응은 `papers/NSMT_code_mapping.md`).

| 요소 | 코드 | 이번 아이디어와의 관계 |
|---|---|---|
| 신피질 경로 입력 | `ours.py: myModel.forward`: `patched_x.transpose(0, 2).mean(2, keepdim=True)` → `[N, B·C, 1, P]`. 해마 입력은 같은 패치를 T번 반복한 것(direct coding)이라 T 평균은 패치 그 자체 | T = N 정렬. N = num_patches = (96−8)/4 + 1 + 1 = **24** (seq 96, patch 8, stride 4, 끝 패딩 1) |
| 신피질 뉴런 **1** | `ours.py: Embedding`(`encoding_neo`) = `Linear(P→D)` → `BatchNorm1d(D)` → `MultiStepLIFNode(tau=2, hard reset, Sigmoid surrogate α=4, cupy)` | 교체 대상 후보 ① |
| 신피질 뉴런 **2** | `ours.py: TemporalBlock` = `SpikLinearLayer(D, D)` × M (`--time_layers`; ETT는 1 또는 2), 각각 Linear–BN–`MultiStepLIFNode` | 교체 대상 후보 ② |
| 신피질 출력 | `x_neo` `[N, B·C, 1, D]`, 각 배치마다 `functional.reset_net` → 막전위는 **윈도우 안 24 스텝**에서만 이어진다 | f-LIF의 기억 커널도 이 24 스텝 안에서만 작동한다 |
| 상호작용 | `Block.forward`: `mx = 0.05·mx + 0.95·mx.detach()`; `mx = x ⊙ mxᵀ`; `x = x ⊙ (1 − MCA(q=x, kv=mx))`; `x = x ⊙ (1 − MLP(x))` | **과제 손실에서 신피질으로 가는 기울기를 5%로 제한**한다(논문 본문에 없음). 신피질은 사실상 L_aux로 학습된다 |
| 보조 손실 | `train.py`: `loss = ce·(1−ratio) + rec·ratio`, `ratio = --alpha × pred_len/720`, `rec = MSE(Decoder(x_neo), 저주파 패치 목표)` | 사용자가 말한 "arbitrary loss"는 이 L_aux로 이해했다. H96에서는 실제 가중치가 α의 2/15(ETTh1: 0.8 → 0.107), H720에서는 α 그대로 |
| 해마만 있는 모델 | `--gating ablation`은 `_init_ablation`으로 신피질·디코더를 지우지만 `forward`가 `self.encoding_neo`를 무조건 호출하므로 **실행되지 않는다**(AttributeError). 루트 `forecasting/ours_ablation2.py`(`mymodel_ab2`)가 신피질을 빼고 `mx = 1`(cross-attention의 key/value = 해마 자신)로 둔 모델, 루트 `forecasting/Spikformer.py`는 ADD 잔차 self-attention 기준선 | Hippo-only 비교군의 정의가 필요하다(§4-7) |
| 에너지 집계 | `test.py` → `syops.get_model_complexity_info`: `nn.Linear`·`BatchNorm1d` 등 모듈 훅만 센다. 입력이 0/1이면 AC(0.9 pJ), 아니면 MAC(4.6 pJ); 뉴런 내부 연산(LIF의 누설·리셋, f-LIF의 과거 재합산)은 **세지 않는다** | f-LIF의 추가 연산을 어떻게 셀지 결정 필요(§4-15) |
| 평가 | head를 스파이킹 단계마다 적용해 `[T, B, H, C]`, 평가는 **T 평균 예측**의 MSE/MAE; 마지막 epoch(또는 조기 종료 시점) 가중치로 test | 유지 |

### 3. 사용자의 아이디어 (10-14 원문 요지)

**기존 연구의 설명.** 초기에는 신피질망의 역할을 (1) 스파이킹 뉴런의 시간 처리 능력으로 temporal 정보 구축, (2) look-back 윈도우들 사이의 공통 흐름(계절·추세) 포착, (3) 잡음이 제거된 일종의 장기 기억, 세 가지로 두었다. 계속된 증거 부족으로 이 주장들을 철회해야 하는 상황이므로, 주장을 유지하기 위해 실험을 수정한다.

**개선 방향.**
- CLS 이론에서 온 **이중 경로 구조와 상호작용은 유지**하되, 상호작용 방법과 신피질망의 구체 구조는 바꾼다.
- 해마는 transformer로 제한하지 않고 일반 SNN(CNN, Transformer, ResNet 등)으로 확장할 예정.
- 현재의 보조 손실(L_aux)은 (a) 제거, (b) 다른 손실로 변경, (c) 유지 중 선택.
- **[필수]** 신피질망의 스파이킹 뉴런을 **f-LIF**(Ge et al., ICLR 2026, spikeDE)로 교체. 선행 연구 원문의 f-LIF를 그대로 쓴다(구현: `NSMT/f_lif_pop_v3/forecasting/neurons.py: FLIFNeuron`, spikeDE `pred` solver와 144/144 일치 확인됨 — PROJECT_LOG 2026-10-14 19:31).
- **T = N은 반드시 유지**(스파이킹 축과 시계열 시간 축의 정렬이 이 연구의 가장 중요한 기여).

**검증.** forecasting ETT만, horizon 720·96, 3 seed. 통과 기준: (1) 장기 기억의 증거, (2) Hippo-only 모델 대비 "향상된 성능 + 적당한 에너지" 또는 "적당한 성능 + 크게 개선된 에너지".

### 4. 검토 — 추가로 정하거나 제시해야 할 것

아래 번호는 이후 기록에서 "결정 N"으로 참조한다. "제안"은 내 제안이며 사용자 확정 전까지 효력이 없다.

**A. 교체 범위와 뉴런 설정**

1. **교체 위치.** 신피질 경로의 뉴런은 두 곳이다: 임베딩 `encoding_neo`의 LIF ①, Spiking MLP `TemporalBlock` M층의 LIF ②. 둘 다 바꿀지 ②만 바꿀지. *제안: 둘 다*(경로 전체가 f-LIF, "신피질 = f-LIF 망"으로 설명이 단순).
2. **대조군의 뉴런.** 논문 코드의 LIF(spikingjelly `MultiStepLIFNode`)와 spikeDE의 LIF/f-LIF는 분수 차수 α 외에도 (i) 발화 판단 시점(spikeDE: 갱신 **전** 상태의 한 스텝 예측으로 발화 / spikingjelly: 갱신 후), (ii) 리셋(spikeDE: 우변 안의 −θ·s/τ, 과거까지 분수 커널로 전파 / spikingjelly: 0으로 hard reset), (iii) surrogate(arctan κ=5 / sigmoid α=4), (iv) 구현(파이썬 루프 / cupy 커널)이 다르다. 따라서 "f-LIF 덕분"을 말하려면 대조군은 **`neurons.py: LIFNeuron`(= `FLIFNeuron(alpha=1)`, 그 외 전부 동일)** 이어야 하고, 논문 코드 그대로(`nsmt_base`)는 **별도의 기준선**으로 둔다. *제안: 조건 = {nsmt_base(논문 LIF), neo-LIF(spikeDE LIF, α=1), neo-fLIF(α<1), Hippo-only} 4개.*
3. **f-LIF 하이퍼파라미터.** α(분수 차수: v3는 0.7, 논문은 과제마다 다름), τ(신피질 τ: 논문 코드 2.0; spikeDE 기본 0.5, 비전 모델 2.0), 적분 간격 h(v3 1.0, 논문 스크립트 0.1), solver(`pred`), 기억 길이(전체 N=24). "원문 그대로"가 무엇인지 — 특히 α와 h — 를 정해야 한다. *제안: τ = 2.0 유지(다른 요소를 논문 코드와 같게), h = 1, `pred`, 전체 이력, α는 {0.5, 0.7} 중 하나를 1차에 고정(둘 다 돌리면 run 수가 1.5배).*
4. **입력 전류 척도.** 논문 코드는 Linear→BN→뉴런이고 BN 출력(≈N(0,1))에 θ = 1이다. f-LIF로 바꿔도 BN을 유지하고 별도 보정(v3의 `input_scale`·`calibrate.py`)을 하지 않을지. *제안: BN 유지, 보정 없음(논문 코드 최소 변경). 단 smoke에서 발화율이 0 또는 포화면 재검토.*
5. **T = N의 함의 확인.** N = 24이고 배치마다 상태를 초기화하므로 f-LIF의 멱법칙(power-law) 기억은 **한 윈도우(96 스텝) 안**에서만 작동한다. 윈도우 밖(과거 윈도우)의 기억은 지금 구조에서는 가중치에만 있다. 이 전제를 받아들이는지, 아니면 윈도우 사이에 신피질 상태를 이어 주는 변형(큰 변경, 섞인 배치와 충돌)까지 고려하는지. *제안: 1차는 윈도우 안으로 한정.*

**B. 상호작용과 손실**

6. **보조 손실 (a)/(b)/(c).** 결정에 앞서 알아야 할 결합: `Block.forward`가 과제 기울기를 신피질에 **5%만** 전달하므로, L_aux를 제거(a)하면 신피질은 과제 손실의 5%로만 학습되어 사실상 학습되지 않는다. (a)를 고르면 0.05 상수(1.0으로 열지, 유지할지)도 함께 정해야 한다. 또한 실제 가중치는 `--alpha × pred_len/720`이라 H96과 H720에서 L_aux의 비중이 7.5배 다르다. (b)의 후보: 예측 구간(미래)의 저주파 재구성, 다음 윈도우의 저주파 예측, 윈도우 간 대비 손실. *제안: 1차 검증은 (c) 유지 + 0.05 유지 — 뉴런 교체 효과만 분리. (a)/(b)는 2차.*
7. **Hippo-only 모델의 정의.** `--gating ablation`은 실행되지 않는다(§2). 후보: (i) 루트 `ours_ablation2.py` 방식 — 신피질·디코더 제거, cross-attention의 key/value를 해마 자신으로(`mx = 1`), IAND·FFN·head 동일; (ii) `Spikformer.py`(ADD 잔차, 다른 attention). *제안: (i)를 `nsmt_base` 기준으로 다시 구현(루트 파일은 공개본과 계보가 다름).* 파라미터·에너지는 신피질 경로(Linear·BN M+1개 + 디코더)만큼 줄어든다.
8. **해마의 일반화(CNN/ResNet 등)는 1차 범위 밖**으로 두는지 확인. *제안: 1차는 transformer 해마 고정.*
9. **상호작용 방법 변경**은 "변경 예정"이라고만 되어 있다. 1차 검증에서는 논문의 Memory Replay(AND 융합 + cross-attention + IAND)를 그대로 두는지. *제안: 그대로 둔다.*

**C. 검증 설계**

10. **평가 분할.** 논문 프로토콜의 표준 ETT test(12/4/4개월)를 쓰는지. f_lif_pop_v3 계열은 ETT test를 "소진"으로 보고 미래 구간(행 14400–17419)을 사전등록해 썼다. `nsmt_base`와 논문 수치에 맞대려면 표준 test가 필요하다. *제안: 표준 test, 다만 설정(α 등)은 test를 보기 전에 고정하고 이 문서에 먼저 적는다(사전 고정). 튜닝 없음.*
11. **seed 3개.** 논문은 42. *제안: 42, 7, 2026.*
12. **데이터셋 범위.** ETT 4개(ETTh1/h2/m1/m2) × H{96, 720} × 3 seed × 조건 4 = 96 run. 재현 점검의 소요 시간(ETTh 1–4분, ETTm 6–15분)으로 보면 GPU 4장에서 반나절 이내. *제안: 4개 모두.* ETTh만이면 48 run.
13. **하이퍼파라미터.** 논문 Table 13 설정(`run_ett.sh`)을 모든 조건에 고정. *제안: 고정(튜닝 없음). f-LIF 조건에만 유리한 조정은 하지 않는다.*
14. **통과 기준 (2)의 수치화.** "향상된 성능", "적당한 에너지", "적당한 성능", "매우 개선된 에너지"에 숫자가 필요하다. 예: (가) 3-seed 평균 test MSE가 Hippo-only보다 낮고 8칸(4 데이터셋 × 2 horizon) 중 몇 칸 이상에서 같은 방향이며, 에너지(uJ, syops)가 Hippo-only의 X배 이하; (나) MSE 차이가 ±Y% 안이고 에너지가 Z% 이상 절감. X, Y, Z와 "몇 칸"을 정해야 한다. 참고: v3의 사전등록 기준은 "97.5% paired 상한 < 0 이고 평균 ≤ −0.005". *제안: 3 seed는 검정에 부족하므로 1차는 "8칸 중 ≥6칸 같은 방향 + 평균 차이"로 방향만 판정하고, 통과 시 seed를 늘려 확증.*
15. **에너지 집계 규칙.** syops는 모듈 훅만 세므로 f-LIF의 과거 재합산(스텝 t마다 뉴런당 t개의 곱셈-덧셈, N=24에서 뉴런당 최대 276 MAC)은 집계에 들어가지 않고, 기존 LIF 내부 연산도 마찬가지로 빠져 있다. (a) 기존 관례대로 제외, (b) 뉴런 내부 연산을 별도 열로 보고. *제안: (b) — 교체 조건이 유리해지는 방향의 누락은 보고해야 한다.* 뉴로모픽 구현에서 분수 커널이 어떤 비용인지(상태 저장 N개, 곱셈 N개)는 한계로 적는다.
16. **장기 기억 증거의 정의 (통과 기준 1).** 후보: (i) **윈도우 안 의존 길이** — 패치 j(또는 입력 구간)를 지우거나 섞었을 때 신피질 출력·예측의 변화량을 j까지의 거리별로 측정; f-LIF는 멱법칙으로 느리게, LIF는 지수로 빠르게 감쇠해야 한다(직접 측정 가능, 뉴런 교체 가설과 1:1 대응). (ii) **저주파 재구성** — 디코더 재구성 오차를 주파수 대역별로; (iii) **look-back 외삽** — T = N이라 head가 N에 묶여 있어 L을 바꿀 수 없다(불가). (iv) **윈도우 밖 기억** — 지금 구조에 없다(결정 5). *제안: (i)를 주 증거, (ii)를 보조로. "장기"의 기준 거리(예: 12패치 = 48스텝 이상)도 정한다.*
17. **속도.** `neurons.py`는 파이썬 루프(24스텝 × 층 2–3개)라 cupy LIF보다 느리다. 신피질 경로에만 쓰이므로 영향은 작을 것으로 보지만 smoke에서 측정한다.

**D. 운영**

18. **코드 위치.** `nsmt_base`는 논문 재현 상태로 두고, 복사본 `NSMT/nsmt_flif_v1/forecasting/`에 `--neo_neuron {sj_lif, lif, flif}`·`--hippo_only` 옵션을 넣는 방식. *제안: 복사본.* 기본값은 논문 코드와 비트 동일해야 하고, 그것을 재현 점검 한 칸(ETTh1 H96 seed 42 = 0.378303)으로 확인한다.
19. **실험명·브랜치.** `exp/nsmt-flif-neo`(이번에 생성). 다른 이름을 원하면 지금 바꾼다.

### 5. 1차 검증 설계 초안 (결정 1–19가 제안대로 확정될 때; 실행 전)

- **조건.** `base`(nsmt_base 그대로) / `neo-lif`(신피질 ①②를 `LIFNeuron`, α=1) / `neo-flif`(①②를 `FLIFNeuron`, α 고정) / `hippo-only`(결정 7의 (i)). 나머지 구조·손실·설정은 `run_ett.sh`의 논문 설정.
- **격자.** ETTh1·ETTh2·ETTm1·ETTm2 × H{96, 720} × seed{42, 7, 2026} = 조건당 24 run, 총 96 run. `scripts/gpu_pool2.sh`, GPU당 1개.
- **사전 점검(학습 전).** (p1) 복사본 기본값 = `nsmt_base` 비트 동일(ETTh1 H96 seed 42 test MSE 0.378303); (p2) `neo-lif`·`neo-flif`가 보는 입력 전류와 발화율이 smoke 1 epoch에서 0도 포화도 아님; (p3) `hippo-only` 파라미터 수 = base − 신피질 경로; (p4) 에너지 집계에 뉴런 내부 연산 열 추가 후 base의 기존 열이 바뀌지 않음.
- **지표.** test MSE/MAE(T 평균 예측), 파라미터 수, syops AC/MAC/에너지(uJ) + 뉴런 내부 연산 열, 발화율, 학습 시간. 장기 기억 증거: 결정 16의 (i) 거리별 민감도 곡선(조건별, 데이터셋별), (ii) 대역별 재구성 오차.
- **산출물.** `NSMT/nsmt_flif_v1/forecasting/{log,results}/<suite>/`, 실행별 `log/{best_log_0.csv, final+result.csv, logargs.txt}`는 Git, checkpoint·TensorBoard event·stdout은 로컬. 요약 표와 이 문서의 결과 항목.

### 6. 한계·not run

- 이 항목은 설계·검토 기록이다. 코드 작성, smoke, 학습, 평가 모두 not run.
- f-LIF 논문 PDF는 열지 않았다(사용자 지시: 필요할 때만). 뉴런의 수식·기본값은 `neurons.py`의 머리 주석과 PROJECT_LOG 2026-10-14 19:31의 spikeDE 대조 결과에 근거한다.
- `ours_ablation2.py`가 논문의 어느 ablation 표에 해당하는지는 확인하지 않았다(Hippo-only 정의는 결정 7에서 새로 고정한다).

### 7. commit

이 항목을 담은 commit을 `exp/nsmt-flif-neo`에 push한다. 해시는 다음 항목에 적는다. 실험이 아니므로 태그는 만들지 않는다.

---

## 2026-10-15 00:30 KST — 결정 1–19 확정, 조사 결과(보조 손실·에너지·선행 연구·기억 증거), 1차 실험 설계 고정 (실행 전)

**사용자 결정 (10-14, 이전 항목의 번호):** 1 교체 위치는 **둘 다**와 **MLP층만** 두 케이스 비교. 2 대조군 = `neurons.py: LIFNeuron`(α=1). 3 spikeDE **논문 공개 스크립트 값**(τ 2.0, `pred`, 전체 이력)에 **h = 1.0**, α 1차 0.5; α는 이후 튜닝 대상. 4 v3식 보정 없음(아래 설명). 5 기억은 윈도우 안으로 한정. 6 아래 제안대로 **1차 (c) 유지**. 7 Hippo-only = 신피질·디코더 제거, cross-attention key/value = 해마 자신(향후 해마를 임의의 SNN 백본으로 바꿀 것이므로 신피질은 plug-and-play 모듈). 8 해마 확장은 나중. 9 상호작용은 1차 그대로, 선행 연구 조사 뒤 개선. 10 **표준 ETT test(1차 판정) + v3 미래 구간(2차 확인, 재사용 허용)**. 11 seed 42, 7, 2026. 12 **ETTh2 + ETTm2**. 13 논문 설정 고정. 14 통과 기준은 내가 정함(아래). 15 f-LIF 논문의 에너지 계산 검토 후 결정(아래). 16 기억 증거 설계·검토(아래). 17–19 승인(복사본 `NSMT/nsmt_flif_v1/`, 브랜치 `exp/nsmt-flif-neo`).

**spikeDE "기본값" 확인** (로컬 clone `fcd743b`, 읽기 전용): 라이브러리 클래스 기본값은 τ 0.5·θ 1·κ 5·`method='gl'`; 논문 공개 스크립트(`examples/ICLR_Release/Neuromorphic/train_hardvs_cnn.py`)는 τ 2.0·`pred`·`time_interval 0.1`·`memory -1`(전체), α는 스크립트마다 0.3/0.8/0.9, 라이브러리 예제(`cde_mnist.py`) 기본 α 0.5, 논문 Table 6 ablation 최적 α 0.5. → 사용자 선택: τ 2.0, pred, 전체 이력, **h 1.0**(α=1 대조군이 NSMT LIF와 같은 스텝당 감쇠 0.5를 갖도록), α 0.5.

**결정 4의 질문 "v3식 보정":** `f_lif_pop_v3/forecasting/calibrate.py`(사전등록 D11) — v3 뉴런은 BN 없이 `Linear → ×input_scale → 뉴런`이라 학습 전에 train 분할만으로 격자 {1..30}에서 `input_scale` 하나를 골라 초기 발화율이 [0.1, 0.3](0.2에 가장 가까운 값, 죽거나 포화한 구성원 없음)에 들도록 한 절차. nsmt_base는 뉴런 앞에 BatchNorm이 있어 입력 전류가 ≈N(0,1)로 맞춰지므로 생략한다. smoke에서 신피질 발화율이 0 또는 포화면 재검토.

**결정 6 근거 — 보조 손실 목표는 기억을 요구하지 않는다 (읽기 전용 측정).** ETTh1 train 분할, 윈도우 3,000개 × 7채널, `ours.py`와 같은 전처리(윈도우 표준화, 끝 패딩 4, 길이 100 DCT, k = 0.25 → 25계수, 평균 제거·복원, 패치 8/stride 4, N = 24). 패치 n의 저주파 목표를 최근 ctx 패치로 선형 최소제곱 적합한 R²(n ≥ 6 합산):

| 목표 | ctx 1 (패치 n만) | ctx 2 | ctx 4 | ctx 7 |
|---|---|---|---|---|
| 저주파(패치 n) = 현재 L_aux | **0.9635** | 0.9779 | 0.9818 | 0.9833 |
| 저주파(패치 n+1) | 0.7399 | – | 0.7613 | 0.7867 |
| 저주파(패치 n+3) | 0.0656 | – | 0.1686 | 0.2692 |

패치별 평균만으로 현재 목표 분산의 69.6%가 설명된다. 즉 현재 L_aux는 현재 패치를 저역 통과시켜 되돌리면 거의 다 줄어들어 f-LIF의 긴 기억이 보상받을 자리가 없다. 또 `Block.forward`가 과제 기울기를 신피질에 5%만 전달하므로 (a) 제거는 신피질을 학습시키지 않는다(0.05도 함께 열어야 하며 그러면 "느린 추세 기억" 역할 설명이 사라짐). **결론: 1차는 (c) 유지로 뉴런 교체 효과만 분리; 2차에 (b) 목표를 `저주파(패치 n+ℓ)`(ℓ ∈ {2, 4}, 창 안, 마지막 ℓ 스텝 제외)로 바꾸는 실험을 권장**(기억을 써야 줄어드는 손실; 사용자 원래 주장 (2)·(3)과 일치). 측정 코드는 일회성 인라인 스크립트였으므로 구현 단계에서 `nsmt_flif_v1/forecasting/analysis_aux_target.py`로 남긴다.

**결정 15 — f-LIF 논문(Ge et al. ICLR 2026) 부록 D.3의 에너지 계산 (PDF 38–41쪽 확인):** "뉴런 내부 에너지에 널리 쓰이는 방법이 없다"고 밝히고, 시냅스는 Yao et al. 관례(SOP = ρ·T·FLOPs, E_AC 0.9 pJ, E_MAC 4.6 pJ, 45 nm 32-bit), 뉴런 내부는 따로 더한다(κ = E_MAC/E_AC). LIF(하드 리셋) 뉴런 1개 T 스텝: `T·[(2+2ρ)κ + (2+ρ)]·E_AC`(식 60); f-LIF: `T·[(κ+1)·log₂T + 1 + ρ(2κ+1)]·E_AC`(식 64, FFT 합성곱 가정); 총합 = 시냅스 + Σ뉴런(식 67). 논문 Spikformer 예: 뉴런 몫 LIF 8.0%, f-LIF 14.5%, 총합은 비슷(2.93 vs 2.91 mJ). **채택 규칙:** `final+result.csv`의 기존 13열은 그대로 두고 뒤에 `neuron_lif_uJ`(모든 스파이킹 층을 식 60으로), `neuron_model_fft_uJ`(f-LIF 층은 식 64), `neuron_model_direct_uJ`(우리 구현은 FFT가 아니라 직접 합: 스텝 t에 t번 MAC, T = 24에서 276 MAC/뉴런 + 식 60 항), `total_fft_uJ`, `total_direct_uJ`, `rho_neo`, `rho_hippo`, `n_spiking_layers`, `kappa`를 추가하고 층별 상세는 `log/neuron_energy.csv`. 판정은 `total_fft_uJ`(논문 방식), direct는 병기. 해마의 spikingjelly LIF도 식 60으로 센다(지금까지 0으로 세던 것). 예상 크기(ETTh1 H96, ρ ≈ 0.15): 해마 뉴런 내부 ≈ 13 µJ(시냅스 18.76 µJ와 같은 자릿수), 신피질 경로 LIF ≈ 0.2 / f-LIF FFT ≈ 0.44 / direct ≈ 1.2 µJ → 뉴런 교체로 인한 에너지 차이는 전체의 수 % 이하이고, Hippo-only 대비 차이는 주로 AND 융합이 해마 K/V 스파이크율을 낮추는 효과에서 온다.

**결정 14 — 통과 기준 (1차 = 방향 판정; 셀 = ETTh2/ETTm2 × H96/H720 = 4칸, 칸마다 3 seed, 같은 seed끼리 짝):**
- (2) Hippo-only 대비 — 경로 A(성능): 4칸 모두 f-LIF 조건의 평균 test MSE < Hippo-only, 상대 개선 평균 ≥ 2%, 12쌍 중 ≥ 10쌍 같은 방향, `total_fft_uJ` ≤ Hippo-only의 1.3배. 경로 B(에너지): 4칸 평균 상대 MSE 차이 ≤ +1%이고 `total_fft_uJ` ≤ Hippo-only의 0.7배. **추가 필수:** f-LIF 조건이 같은 위치의 LIF 대조군보다 4칸 중 ≥ 3칸에서 낮은 MSE(아니면 이득은 신피질 경로 자체의 것). base(논문 LIF)와의 차이는 보고만.
- (1) 장기 기억 — M1 의존 길이: 신피질 입력의 d패치 전 교란에 대한 신피질 스파이크 민감도 S(d)에서 S(12)/S(1) ≥ 0.10 이고 LIF 대조군 비율의 ≥ 3배; 멱법칙/지수 적합 R² 병기. M2 사용 증거: 신피질에 마지막 k패치만 보여줄 때 ΔMSE(k=12) ≥ 1%(f-LIF)이고 LIF 대조군보다 큼. **M2가 핵심**; M1만 통과면 "기억은 있으나 쓰이지 않음"으로 기록.
- 2차 확인(미래 구간): 같은 식을 미래 구간 MSE로 재계산하되 방향 일치 여부만. 3 seed로 검정은 하지 않으며 1차 통과 시 seed 8개 확증 실험을 따로 사전 고정.

**결정 16 — 기억 증거 실험 설계와 타당성:** 학습된 모델, test 윈도우 ≥ 500개, `encoding_neo` 입력(`[N, B·C, 1, P]`)만 치환하고 해마 입력은 원본 유지. M1: 마지막 스텝 n = 23(보조 n = 16)에서 d = 1..n의 패치 n−d를 (i) 0, (ii) **윈도우 평균 패치(주)**, (iii) 다른 윈도우의 같은 패치로 바꾸고 `x_neo[n]` 스파이크 변화율과 예측 변화를 기록, 멱법칙 `d^(α−1)`과 지수 `ρ^d` 적합 비교. M2: 마지막 k ∈ {1, 2, 4, 8, 12, 24}패치만 원본, 앞은 (ii)로 치환해 test MSE(k). **검토:** M1은 뉴런 설계상 당연한 결과(멱법칙 감쇠)라 학습된 기억의 증거가 아니며 M2(예측에 쓰이는가)가 있어야 "장기 기억"이라 말할 수 있다. 한계: 해마도 attention으로 24패치 전체를 보므로 "해마가 못 보는 과거"라는 주장은 윈도우 안에서는 불가(결정 5) — 말할 수 있는 것은 "신피질이 먼 과거를 느린 추세 요약으로 유지하고 그것이 예측에 쓰인다"까지. 비교는 반드시 같은 위치의 LIF 대조군과, 발화율을 함께 보고. 스파이크 이산성 때문에 윈도우 ≥ 500·채널 7 평균과 부트스트랩 구간. 제외한 대안: look-back 외삽(T = N이라 head 폭이 N에 묶임), 윈도우 간 상태 전달(구조 변경, 보류).

**결정 9 — 선행 연구 조사 (웹, 26편; 에이전트 조사, 미확인 항목은 표시):** CLS 영감 SNN은 연속 학습(CH-HNN, Nat. Commun. 2025, DOI 10.1038/s41467-025-56405-9; SESLR arXiv:2507.02901)·신경과학 시뮬레이션(D'Alba et al., Neurocomputing 2025)이며 **시계열 예측 + spiking cross-attention 검색을 결합한 선행 연구는 찾지 못함**. 가장 가까운 구조: **DMP**(Sun et al., Nat. Mach. Intell. 2026, arXiv:2512.07602) — 층마다 저차원 느린 상태(LMU)를 빠른 LIF의 추가 입력 전류로 주입; 기억 증거는 S/PS-MNIST 784스텝·상태 길이 sweep·경로 제거·스텝별 기울기. 상호작용 방식: 전류 주입(DMP), 수지상/정단부 곱셈 변조(Ferrand et al. ICANN 2023; TC-LIF AAAI 2024 arXiv:2308.13250; TS-LIF ICLR 2025 arXiv:2503.05108; DH-SNN Nat. Commun. 2024), spiking cross-attention은 멀티모달 융합에서만(S-CMRL arXiv:2502.12488, `x + α·CA`; SMM Transformer ICML 2026), 시계열 이중 경로 융합은 SpikeSTAG(arXiv:2508.02069)의 실수 sigmoid 게이트(단일 0.823/0.854 < concat 0.858 < gate 0.868 R²). 장기 기억 표준 증거: 지연 XOR/store-recall(DH-SNN, TS-LIF 10–50스텝, LSNN NeurIPS 2018), 784스텝 S/PS-MNIST·LRA(PSN NeurIPS 2023, SpikingSSMs AAAI 2025, P-SpikeSSM ICLR 2025, LMUFormer ICLR 2024), 스텝별 기울기(TC-LIF, DMP), 경로·기억 제거와 길이 sweep(DMP, TS-LIF), 학습된 시간상수 분석(DH-SNN), 절단·결측 강건성(f-SNN, TS-LIF). **f-SNN 자체는 이론 + 강건성만 제시하고 의존 길이 곡선이 없다.** 후속 LongSpike(arXiv:2606.12895)는 멱법칙 커널을 지수 2개 합으로 근사. 시계열 SNN 에너지 관례: SeqSNN(ICML 2024 arXiv:2402.01533)·TS-LIF 등은 SOP·0.9/4.6 pJ, 뉴런 내부는 무시; 예외 f-SNN(뉴런 항), SpikeLite(arXiv:2609.35097, 막전위 갱신을 AC로 환산), SpikySpace(arXiv:2601.02411)·DMP(22 nm 실측); 비판 Yan et al. TCAD(arXiv:2409.08290), STEP(NeurIPS 2025 arXiv:2505.11151). 미확인: SpikF(ICML 2025)·SpikF-GO의 에너지 방법, CH-HNN 상호작용 세부, PSN·SE-adLIF 기억 프로토콜, SESLR 저자·출처. **2차 상호작용 후보(우선순위):** ① DMP식 전류 주입(`u ← u + W_m·x_neo`; plug-and-play에 가장 맞음) ② 정단부식 곱셈 이득 `(1 + g(x_neo))` ③ 잔차형 cross-attention(IAND 이점 상실) ④ 실수 게이트(스파이크 순수성 상실). 해마 백본 후보: Spike-TCN/Spike-RNN/iSpikformer(SeqSNN), TS-former, SpikF.

**1차 실험 설계 (고정):** 조건 6개 — `base`(nsmt_base와 비트 동일), `neo_lif_both`, `neo_lif_mlp`, `neo_flif_both`(α 0.5), `neo_flif_mlp`(α 0.5), `hippo_only` — × ETTh2/ETTm2 × H96/H720 × seed 42/7/2026 = **72 run**. 하이퍼파라미터는 `run_ett.sh`의 논문 Table 13 값. 사전 점검: p1 기본값 = nsmt_base(ETTh1 H96 seed 42 → 0.378303), p2 smoke에서 신피질 발화율 ∉ {0, 포화}, p3 hippo_only 파라미터 = base − 신피질 경로, p4 새 에너지 열 추가 후 기존 13열 불변. 구현 순서·점검(c1–c5)·평가기(`ett_future.py`, 등록부가 같은 checkpoint의 두 번째 평가 거부)·기억 증거(`neo_memory_probe.py`)는 승인된 계획(세션 plan 파일)대로이며 다음 항목에 구현 결과를 적는다.

**commit:** 이전 항목의 commit `5f79df6dd`(exp/nsmt-flif-neo). 이 항목은 구현 commit과 함께 push한다.

---

## 2026-10-15 00:52 KST — `nsmt_flif_v1` 구현, 점검 23/23, smoke 6/6, 기본값 재현(p1) 0.378303, 평가기 시험 — 72 run 큐 시작 (tmux)

**구분:** 구현·점검 기록. 본 학습은 이 항목 끝에서 **시작**하며 결과는 다음 항목에 적는다. 브랜치 `exp/nsmt-flif-neo`, 이전 commit `5f79df6dd`.

**코드 (`NSMT/nsmt_flif_v1/forecasting/`, nsmt_base 복사본; 변경 목록은 `nsmt_flif_v1/README.md`):** `neurons.py`(v3 파일 그대로, import 한 줄만 인라인), `layers.py`(`SpikLinearLayer(neuron=)`, `NeoNeuron` 어댑터, `build_neo_neuron`), `ours.py`(임베딩·MLP층 뉴런 교체, `Block.forward(x, mx=None)` → mx 없으면 key/value = 해마 자신, `hippo_only`), `config.py`(`--neo_neuron --neo_where --neo_tau --neo_alpha --fde_method --fde_step --fde_memory --hippo_only`; 기본값이 아닐 때만 디렉터리 접미사), `model.py`, `energy.py`+`test.py`(뉴런 내부 에너지 9열을 기존 13열 뒤에 추가, 층별 `log/neuron_energy.csv`; syops에 새 뉴런 클래스를 LIF 훅으로 등록), `check_flif.py`, `ett_future.py`, `neo_memory_probe.py`, `analysis_aux_target.py`, `scripts/{run_ett.sh,smoke.sh}`, `scripts/queues/flif-v1-main.txt`(72줄). 환경 `snn_recall`(torch 1.12.0+cu113), RTX A6000.

**점검 (`results/checks/check_flif.txt`, 23/23 통과, GPU 0):** c1 기본 모델 = nsmt_base — 초기 가중치·학습/평가 모드 출력·한 번의 역전파 기울기·저장된 ETTh1 H96 checkpoint의 출력이 모두 **비트 동일**(nsmt_base 코드를 별도 프로세스로 돌려 대조), 파라미터 84,416. c2 `lif` = `flif(α=1)`: 가중치·출력 비트 동일(평가 모드 BN과 학습 모드 BN 모두), 기울기 최대 차이 2.8e-9(Euler 누적과 분수 solver의 합산 순서 차이), 배치 위치 both 3개/mlp 2개. c3 `hippo_only`: `encoding_neo/time_block/weak_decoder` 없음, 파라미터 81,664 = 84,416 − 2,752, 두 모드 모두 4차원 예측만 반환. c4 recorder의 발화율 = syops가 다음 Linear 입력에서 읽는 발화율(최대 차이 3.1e-6; syops의 LIF 노드 자체 수치는 첫 스텝만 읽으므로 비교 대상이 아님). c5 nsmt_base checkpoint로 `test()` 재실행 → 앞 13열이 원본과 동일(0.378303, 0.386383, 18.76 uJ, …), 새 열: neuron_lif 13.1408 µJ, total_fft 31.8992 µJ, rho_neo 0.2317, rho_hippo 0.1507, 스파이킹 층 11개.
- 부수 관찰: 초기화 직후 평가 모드(BN 이동 통계)에서는 신피질이 전혀 발화하지 않는다(전류 ≈ 0). 학습 모드 BN에서는 발화하며, spikeDE LIF와 논문 LIF는 신피질 스파이크의 2.4%(both)/1.3%(mlp)가 다르다(발화율 0.028 vs 0.034) — 리셋·surrogate 차이. 결정 2(대조군 = spikeDE LIF)의 근거.
- **해마 뉴런 내부 에너지(식 60)가 ≈ 13 µJ로 시냅스 에너지(18.8 µJ)와 같은 자릿수**. 신피질 뉴런 교체로 바뀌는 몫은 전체의 1–3%.

**smoke (`results/smoke-flif-20261015/raw.txt`, ETTh1 H96 seed 42, 1 epoch, GPU 1; 실험 아님):**

| cond | rc | test MSE(1 epoch) | rho_neo | total_fft / total_direct (µJ) | 시간(s) |
|---|---|---|---|---|---|
| base | 0 | 0.393413 | 0.0636 | 28.45 / 28.45 | 21 |
| neo_lif_both | 0 | 0.391952 | 0.0791 | 28.48 / 28.48 | 24 |
| neo_lif_mlp | 0 | 0.392576 | 0.0717 | 28.47 / 28.47 | 24 |
| neo_flif_both (α 0.5) | 0 | 0.391284 | 0.0807 | 28.74 / 29.51 | 32 |
| neo_flif_mlp (α 0.5) | 0 | 0.393043 | 0.0739 | 28.67 / 29.19 | 28 |
| hippo_only | 0 | 0.392141 | – | 28.50 / 28.50 | 21 |

여섯 조건이 학습·저장·평가·에너지 열까지 지난다(p2: 신피질 발화율 0.06–0.08, 죽지도 포화하지도 않음). f-LIF는 base보다 1.3–1.5배 느리다(파이썬 루프). 1 epoch의 MSE는 성능 근거가 아니다.

**p1 기본값 재현 (`results/p1-base-20261015/raw.txt`, GPU 2, 전체 학습):** `COND=base ETTh1 96 42` → **mse 0.378303, mae 0.386383**, 27 epoch(조기 종료), syn 18.76 µJ, rho_neo 0.231671 — nsmt_base·논문과 동일. 통과.

**평가기 시험 (p1 checkpoint, `results/checks/future_dryrun/`):** `ett_future.py --split test` → 0.378303/0.386383(2,785창; `final+result.csv` 재현). `--split future`(ETTh1 목표 행 [14400, 17420), 평가 행 [14304, 17420), 척도 행 [0, 8640), 2,925창) → **MSE 0.525327, MAE 0.484230**(base, seed 42; 72 run 밖의 참고값 — 이 구간은 v3 2O가 2026-09-27에 연 구간을 결정 10에 따라 재사용한 것). 같은 checkpoint의 두 번째 호출은 등록부가 거부(REFUSED). 기록 JSON에 `target_rows`와 `evaluated_rows`가 다른 필드로 남는다. 시험용 등록부는 `results/checks/future_dryrun/registry/`(`--registry_dir`)이며 본 등록부 `results/split_openings/`는 아직 비어 있다.

**기억 증거 측정기 시험 (`results/checks/probe_smoke/`, smoke 1-epoch checkpoint 2개, 64창, 윈도우 평균 치환, GPU 1, 10 s):** 동작 확인만. neo_flif_both: S(1) 0.0917, S(12) 0.0030, keep-last-12의 ΔMSE −0.0116; base: S(1) 0.0413, S(12) 7e-5. 1 epoch 모델이라 수치는 의미 없고(앞 패치를 지우면 오히려 MSE가 줄어듦), 곡선·부트스트랩 구간·CSV 형식이 나오는 것만 확인했다.

**보조 손실 측정 재현 (`analysis_aux_target.py`, `results/checks/aux_target_ETT{h1,h2}.txt`):** ETTh1은 이전 항목의 인라인 수치와 동일(현재 목표 ctx 1에서 R² 0.9635; n+3 목표 0.0656 → ctx 7에서 0.2692). ETTh2도 같은 모양(0.9576; n+3: 0.0614 → 0.2932; 패치 평균만으로 72.4%).

**실수 기록:** README를 쓰는 중 작업 디렉터리가 바뀌어 저장소 루트의 논문 README.md를 덮어썼다. `git checkout -- README.md`로 즉시 복구했고(diff 없음) 손실은 없다. 같은 이유로 `analysis_aux_target.py`가 한 번 잘못된 위치에 생성되어 옮겼다.

**본 학습 시작:** 큐 `nsmt_flif_v1/forecasting/scripts/queues/flif-v1-main.txt` 72줄(6 조건 × ETTh2/ETTm2 × H96/H720 × seed 42/7/2026, `SUITE=flif-v1-main`), `scripts/gpu_pool2.sh … 0,1,2,3`(GPU당 1개)을 **tmux 세션 `flif_main`** 에서 실행해 세션이 끊겨도 이어지게 한다. 결과 `results/flif-v1-main/raw.txt`, pool 로그 `log/flif-v1-main.pool.log`. 소요 예상 2–3시간. 결과·판정(§C 기준)은 다음 항목.

**commit:** 이 항목과 구현을 담은 commit을 `exp/nsmt-flif-neo`에 push한다(해시는 다음 항목에). 큐의 `sha=`는 그 commit을 가리킨다.

---

## 2026-10-15 02:40 KST — 1차 실험 결과 (72 run, ETTh2·ETTm2 × H96/H720 × 3 seed): **기준 (2) 불통과, 기준 (1) 불통과** — 신피질 뉴런을 f-LIF로 바꿔도 성능·에너지·기억 증거에 차이가 없음 — 태그 `exp/nsmt-flif-neo-20261015`

**구분:** 사전 고정한 1차 검증(방향 판정, 3 seed)의 **완료 기록**. 브랜치 `exp/nsmt-flif-neo`, 코드 commit `cd82f0550`(큐의 `sha=cd82f0550`). 이 항목이 속한 commit은 태그 `exp/nsmt-flif-neo-20261015`로 식별한다.

**실행:** tmux 세션 `flif_main`에서 `bash scripts/gpu_pool2.sh nsmt_flif_v1/forecasting/scripts/queues/flif-v1-main.txt 0,1,2,3`(GPU당 1개, RTX A6000 4장, 환경 `snn_recall`), 2026-10-15 00:52–02:26 KST, 72/72 완료·실패 0. 하이퍼파라미터는 `run_ett.sh`의 논문 Table 13 값(ETTh2: patch 8, k 0.3, D 64, heads 8, α 0.8, mlp 0.5, M 1, lr 5e-4, bs 64, 100 epoch, patience 2; ETTm2: k 0.25, heads 16, α 0.5, mlp 1, M 2, patience 2, 50 epoch), seq 96, seed 42/7/2026. f-LIF: α 0.5, τ 2.0, pred, h 1.0, 전체 이력. 후처리: 미래 구간 평가 72건(`ett_future.py`, 등록부 `results/split_openings/{ETTh2,ETTm2}-future-H{96,720}.json`에 모델마다 1회 기록)과 기억 측정 60건(`neo_memory_probe.py`, 512창, 윈도우 평균 치환; hippo_only 제외)을 tmux 세션 `flif_post`에서 02:27–02:38. 집계 `summarize_flif.py` → `results/flif-v1-main/summary.md`.

**산출물:** `nsmt_flif_v1/forecasting/results/flif-v1-main/{raw.txt,summary.md,future/{future.csv,*.json},memory_probe/*_probe.csv}`, 실행별 `log/flif-v1-main/<DS>/261015/<run>/log/{best_log_0.csv,final+result.csv,logargs.txt,neuron_energy.csv,h*_curve.csv,model+info+per+layer.txt}`(Git), checkpoint·TensorBoard·stdout·pool 로그(로컬).

### 표준 ETT test — MSE (3 seed 평균 ± 표준편차)

| cond | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 |
|---|---|---|---|---|
| base (논문 LIF) | 0.283453 ±0.0030 | 0.409741 ±0.0007 | 0.175030 ±0.0003 | 0.400208 ±0.0009 |
| neo_lif_both | 0.285758 ±0.0029 | 0.411570 ±0.0030 | 0.175394 ±0.0003 | 0.400197 ±0.0004 |
| neo_lif_mlp | 0.282974 ±0.0008 | 0.412465 ±0.0025 | 0.175349 ±0.0004 | 0.400342 ±0.0009 |
| neo_flif_both | 0.282259 ±0.0009 | 0.409369 ±0.0020 | 0.176410 ±0.0008 | 0.400929 ±0.0002 |
| neo_flif_mlp | 0.285547 ±0.0026 | 0.411662 ±0.0022 | 0.175365 ±0.0003 | 0.400378 ±0.0012 |
| hippo_only | 0.283697 ±0.0027 | 0.414134 ±0.0033 | 0.175181 ±0.0004 | 0.400131 ±0.0007 |

(MAE·발화율·학습 시간은 `summary.md`. base seed 42는 논문 재현값과 같다: ETTh2 0.287624/0.408831, ETTm2 0.175206/0.398896.)

### 에너지 (µJ/창; 시냅스 syops + 뉴런 내부, 논문 방식 식 60/64 = `total_fft`; 괄호는 직접 합산 방식)

| cond | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 |
|---|---|---|---|---|
| base | 56.00 | 66.89 | 63.79 | 71.62 |
| neo_lif_both | 56.74 | 66.34 | 63.75 | 71.66 |
| neo_flif_both | 56.74 (57.77) | 67.17 (68.20) | 63.78 (65.34) | 72.16 (73.71) |
| neo_flif_mlp | 57.12 (57.63) | 66.06 (66.58) | 63.88 (64.91) | 71.99 (73.03) |
| hippo_only | 58.53 | 68.12 | 65.53 | 72.66 |

시냅스만: base 33.2/44.1/38.2/46.8, hippo_only 35.8/45.7/40.5/48.3. 이중 경로 조건이 hippo_only보다 2–3% 적은 것은 AND 융합이 해마 key/value의 스파이크를 줄이기 때문이고, 신피질 뉴런 교체에 따른 차이는 1% 미만이다(직접 합산 방식으로도 f-LIF 추가분은 1–2%).

### 기준 (2) 판정 — 표준 test, Hippo-only 대비 (같은 seed끼리 짝)

| 비교 | 칸별 상대 MSE 차이 (ETTh2 H96 / H720 / ETTm2 H96 / H720) | 평균 | 12쌍 중 낮음 | 에너지 비 | 경로 A | 경로 B |
|---|---|---|---|---|---|---|
| neo_flif_both vs hippo_only | −0.51% / −1.15% / +0.70% / +0.20% | −0.19% | 6 | 0.980 | 불통과 | 불통과 |
| neo_flif_mlp vs hippo_only | +0.65% / −0.60% / +0.10% / +0.06% | +0.06% | 7 | 0.978 | 불통과 | 불통과 |
| neo_flif_both vs neo_lif_both (추가 필수) | −1.22% / −0.53% / +0.58% / +0.18% → 4칸 중 2칸 | | | | 불통과(≥3 필요) | |
| neo_flif_mlp vs neo_lif_mlp | +0.91% / −0.19% / +0.01% / +0.01% → 1칸 | | | | 불통과 | |

보고만: base 대비 neo_lif_both +0.37%, neo_lif_mlp +0.18%, neo_flif_both +0.11%, neo_flif_mlp +0.36%, **hippo_only +0.31%**(12쌍 중 5쌍 낮음). **→ (2) 불통과.** 여섯 조건이 네 칸 모두에서 ±1.2% 안에 있고, seed 간 표준편차(0.0002–0.003)와 같은 크기다.

### 2차 확인 — 미래 구간 (ETTh2 행 [14400, 17420), ETTm2 행 [57600, 69680), 문맥 96, 창 2,925/2,301/11,985/11,361; 방향만)

| cond | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 |
|---|---|---|---|---|
| base | 0.172566 | 0.268724 | 0.125270 | 0.225897 |
| neo_lif_both | 0.171966 | 0.268958 | 0.125203 | 0.226077 |
| neo_lif_mlp | 0.172042 | 0.266354 | 0.125036 | 0.225819 |
| neo_flif_both | 0.172792 | 0.263927 | 0.125836 | 0.226238 |
| neo_flif_mlp | 0.172233 | 0.268027 | 0.124559 | 0.226196 |
| hippo_only | 0.172501 | 0.268647 | 0.124545 | 0.225375 |

neo_flif_both vs hippo_only: +0.17% / −1.76% / +1.04% / +0.38%(평균 −0.04%, 12쌍 중 4쌍 낮음); vs neo_lif_both 4칸 중 1칸. neo_flif_mlp vs hippo_only 평균 −0.00%, 4쌍. hippo_only vs base −0.22%(8/12 낮음). **방향도 표준 test와 같다: 차이 없음.** 미래 구간의 MSE 수준이 표준 test보다 낮은 것(ETTh2 H96 0.17 vs 0.28)은 구간의 성질이며 모델 비교와 무관하다.

### 기준 (1) 판정 — 기억 측정 (`neo_memory_probe.py`, 데이터셋별 3 seed × 2 horizon = 6 run 평균, 윈도우 512개)

| data | cond | S(1) | S(12)/S(1) | ΔMSE(마지막 12패치만)/MSE |
|---|---|---|---|---|
| ETTh2 | base | 0.0733 | 0.020 | +1.98% |
| ETTh2 | neo_lif_both / mlp | 0.0832 / 0.0707 | 0.016 / 0.014 | +1.85% / +2.45% |
| ETTh2 | neo_flif_both / mlp | 0.0844 / 0.0762 | **0.048** / 0.024 | **+3.05%** / +2.35% |
| ETTm2 | base | 0.1133 | 0.110 | +6.65% |
| ETTm2 | neo_lif_both / mlp | 0.1226 / 0.1120 | 0.091 / 0.089 | +4.80% / +5.59% |
| ETTm2 | neo_flif_both / mlp | 0.1352 / 0.1284 | 0.134 / 0.095 | +3.24% / +4.87% |

S(d) = 신피질 입력의 d패치 전 패치를 윈도우 평균으로 바꿨을 때 마지막 스텝 신피질 스파이크의 변화 비율. 판정: M1(S(12)/S(1) ≥ 0.10 이고 대조군의 ≥ 3배) — ETTh2 f-LIF 0.048(대조군의 3.0배이지만 0.10 미만), ETTm2 0.134(≥ 0.10이지만 대조군 0.091의 1.5배) → **네 칸 모두 불통과**. M2(ΔMSE(12) ≥ 1% 이고 대조군보다 큼) — ETTh2 neo_flif_both만 통과(+3.05% vs +1.85%), 나머지 세 칸은 LIF 대조군이 오히려 크거나 같음 → **불통과**. **→ (1) 불통과.**

### 해석 (말할 수 있는 것 / 없는 것)
1. **신피질 경로 자체가 이 설정에서 거의 기여하지 않는다.** hippo_only가 base와 ±0.3%, 어느 뉴런으로 바꿔도 같다. 결정 6의 측정(현재 보조 손실 목표는 현재 패치만으로 96% 맞춰짐)과 일관된다: 신피질이 기억을 쓸 이유가 없는 손실로 학습된다.
2. **f-LIF의 느린 기억은 신피질 출력에는 남는다**(ETTh2에서 S(12)/S(1)이 LIF의 3배) — 그러나 그것이 예측에 쓰이는 증거(M2)는 ETTh2 both 한 칸뿐이고, ETTm2에서는 LIF 대조군이 오래된 패치에 더 의존한다. ETTm2의 base·LIF도 S(12)/S(1) ≈ 0.09–0.11로 큰데, τ = 2 LIF의 막전위 기억(스텝당 0.5 감쇠)으로는 설명되지 않는다. 스파이크 타이밍이 한 번 바뀌면 리셋을 통해 이후가 계속 달라지는 **발산 민감도**로 보이며, 따라서 S(d)는 "기억"과 "민감도"를 구분하지 못한다(§F 한계에 추가). M2(마지막 k패치만 유지했을 때의 오차 증가)가 더 믿을 만한 측정이고, 그 측정에서 모든 모델이 +2–7% 악화되는 것은 신피질이 오래된 패치의 정보를 어느 정도 쓰고 있음을 뜻하지만 뉴런 종류와는 무관하다.
3. 에너지: 뉴런 교체는 전체의 1–2%를 바꿀 뿐이다. 이중 경로의 2–3% 절감은 AND 융합의 부수 효과다.
4. 말할 수 없는 것: "f-LIF가 쓸모없다" — 1차는 논문 설정 그대로(α 0.5 고정, 기억을 요구하지 않는 보조 손실, 5% 기울기 제한)에서의 결과다. 3 seed·2 데이터셋의 방향 판정이며 검정이 아니다.

### 한계 · not run
- α는 0.5 하나(결정 3; 튜닝은 2차). h 0.1, GL solver, 짧은 기억 창은 not run. 해마 백본 확장·상호작용 변경 not run.
- 기억 측정의 치환은 윈도우 평균 하나(0 치환·다른 창 치환·해마 입력 대조는 not run). 확증(seed 8)은 1차 불통과이므로 하지 않는다.
- 미래 구간은 v3가 2026-09-27에 연 구간을 재사용했다(결정 10). 등록부에 모델별 1회로 기록되어 있다.
- 확인된 것: p1(기본값 재현 0.378303)과 base seed 42의 ETTh2/ETTm2 값이 논문 재현 점검과 같아 코드 경로는 nsmt_base와 동일하다.

### 결론과 다음
1차 가설("신피질 뉴런을 f-LIF로 바꾸면 장기 기억 증거와 Hippo-only 대비 이점이 생긴다")은 **이 설정에서 기각**. 원인 후보는 뉴런이 아니라 **신피질이 학습되는 목표**다. 다음 단계 제안(사용자 결정 필요): (A) 결정 6의 (b) — 보조 손실 목표를 `저주파(패치 n+ℓ)`(ℓ ∈ {2, 4})로 바꿔 신피질이 추세를 앞으로 외삽하도록 하고 같은 6조건을 다시 돌린다(코드 변경은 `ours.py`의 목표 정렬과 `train.py`의 마스크뿐); (B) 5% 기울기 제한을 열어(1.0) 과제 손실이 신피질에 직접 닿게 한 조건 추가; (C) α sweep {0.3, 0.7, 0.9}은 (A)/(B)에서 신피질이 기여하기 시작한 뒤에. 상호작용 변경(§E 후보 ① 전류 주입)은 그 뒤.

**commit·태그:** 이 항목·결과·스크립트(`summarize_flif.py`, `make_post_queues.py`)를 담은 commit을 `exp/nsmt-flif-neo`에 push하고 annotated tag `exp/nsmt-flif-neo-20261015`(완료된 1차 검증)를 붙인다.

---

## 2026-10-15 10:21 KST — 2차 탐색 사전 고정: (A) 앞을 보는 보조 목표 × (B) 신피질 기울기 개방, 120 run (실행 전 기록 → 이 항목의 commit 뒤 tmux에서 시작)

**사용자 결정 (10-15):** "(A)와 (B) 동시 탐색 시작". 브랜치 `exp/nsmt-flif-neo`(계속), 이전 commit `7b7180939`(태그 `exp/nsmt-flif-neo-20261015`).

**목적.** 1차에서 신피질 경로가 기여하지 않은 원인 후보 두 가지를 동시에 바꿔, (i) 신피질이 기여하기 시작하는지, (ii) 그때 f-LIF가 LIF보다 나은지 본다. **탐색**이다(조건 묶음 5개를 한 번에 보므로 어느 하나의 통과도 확증이 아니다).

**바꾼 것 (코드, `nsmt_flif_v1/forecasting/`):**
- (A) `--aux_lead ℓ`: 신피질의 스텝 n 출력이 디코더를 거쳐 **패치 n+ℓ의 저주파 목표**를 재구성한다(`ours.py: myModel._training`에서 `rec_x[:-ℓ]`와 `org_x[ℓ:]`를 짝지음; 마지막 ℓ 스텝은 윈도우 안에 목표가 없어 손실에서 빠짐). 목표 계산(DCT, k, 패치)과 디코더(선형 1층)는 그대로. ℓ = 0이 논문.
- (B) `--neo_grad g`: `Block.forward`의 `mx = g·mx + (1−g)·mx.detach()` — memory replay를 통해 신피질로 가는 과제 기울기의 비율. 논문 코드 0.05, (B)는 1.0. 순전파 값은 g와 무관하다.
- 실행기: `LEAD`, `NG` 환경변수 → `--aux_lead --neo_grad`; 조건 묶음 이름 `L<ℓ>g<g>`를 실행 폴더 이름과 RESULT 줄(`regime=`)에 넣어 같은 조건·seed의 다른 묶음 폴더를 잘못 집지 않게 함. `ett_future.cond_name`·기억 측정 파일 이름에 `@L<ℓ>g<g>` 접미사(기본값이면 없음). `summarize_flif.py`가 여러 suite를 합치고 아래 판정을 계산(`--stage2`). 실행기 `scripts/stage2_driver.sh`(학습 → 기억 측정 → 집계).

**점검 (`results/checks/check_flif.txt`, 29/29):** 기존 c1–c5 그대로 통과(기본값 = nsmt_base 비트 동일). **c6** ℓ = 2: 초기 가중치 동일, 예측·신피질 출력 비트 동일, 목표 = ℓ=0 목표의 [2:], 재구성 = ℓ=0 재구성의 [:−2](모양 [64, 7, 1, 22, 8] vs [.., 24, ..]), sj_lif·flif 모두. **c7** g = 1.0 vs 0.05(과제 손실만 역전파): 예측 비트 동일, 해마 파라미터 22개의 기울기 비트 동일, 신피질 파라미터 9개의 기울기가 정확히 20배(최대 상대 오차 3.8e-5), sj_lif·flif 모두.

**smoke (`results/smoke-s2-20261015/raw.txt`, ETTh1 H96 seed 42, 1 epoch, GPU당 2개):** 7/7 정상 종료, 실행 폴더·`logargs.txt`의 `aux_lead/neo_grad`가 조건과 일치, 신피질 발화율 0.056–0.079. ℓ=4의 1 epoch 학습 재구성 오차 0.796(현재 목표보다 어려움). 1 epoch MSE는 근거 아님.

**Hippo-only 재사용 확인 (`results/s2-hippo-reuse-check/raw.txt`):** 새 코드로 `hippo_only ETTh2 96 42` 전체 학습 → mse 0.287275, mae 0.334102 = 1차 값과 **동일**. hippo_only는 (A)(B)와 무관한 경로이므로 1차의 12개를 재사용한다. 1차의 L0g0.05 lif/flif(both) 24개도 그대로 L0g0.05 묶음으로 쓴다.

**설계 (사전 고정):**
- 조건 묶음 5개(1차 L0g0.05에 더해): **L0g1.0**(B만), **L2g0.05**, **L4g0.05**(A만), **L2g1.0**, **L4g1.0**(A+B). 각 묶음 × {`neo_lif_both`, `neo_flif_both`} × ETTh2/ETTm2 × H96/H720 × seed 42/7/2026 = **120 run**. f-LIF는 1차와 같음(α 0.5, τ 2, pred, h 1, 전체 이력). 그 외 하이퍼파라미터는 논문 Table 13 값 그대로.
- **배치는 "둘 다"만** 쓴다(판단): 1차에서 둘 다/MLP만의 차이가 없었고(결정 1의 비교 결과), "신피질 전체가 f-LIF"인 쪽이 설명이 단순하며 1차의 유일한 M2 통과도 이쪽이었다. MLP만 배치는 필요하면 추가.
- base(논문 LIF)는 새 묶음에서 돌리지 않는다(질문에 필요한 대조군은 같은 묶음의 spikeDE LIF와 hippo_only).
- **미래 구간은 2차 탐색에 쓰지 않는다**(판단): 후보 선택에 영향을 주지 않도록 확증 단계까지 남겨 둔다. 기억 측정(512창, 윈도우 평균 치환)은 120개 모두.
- 실행: tmux 세션 `flif_s2`, `nsmt_flif_v1/forecasting/scripts/stage2_driver.sh`(내부: `scripts/gpu_pool2.sh …/flif-v1-s2.txt 0,1,2,3,0,1,2,3` → GPU당 2개; 긴 칸(ETTm2) 먼저). 환경 `snn_recall`, RTX A6000 × 4. GPU 공유 시 run당 시간이 늘 수 있으며 `time_s`로 기록된다(결과는 결정적이라 공유와 무관).

**판정 (사전 고정; 묶음 R마다, 같은 seed끼리 짝, 셀 = 데이터 × H 4칸):**
- **Q-A 신피질이 기여하는가:** `neo_lif_both@R`, `neo_flif_both@R` 각각 vs hippo_only — 평균 상대 MSE ≤ −1% 이고 12쌍 중 ≥ 8쌍 낮음.
- **Q-B f-LIF가 나은가:** `neo_flif_both@R` vs `neo_lif_both@R` — 4칸 중 ≥ 3칸 낮고 평균 ≤ −0.5%.
- 1차 기준 (2)(경로 A/B + LIF 대조군 조건)와 (1)(M1, M2)을 `neo_flif_both@R`에 그대로 적용(대조군 = 같은 묶음의 LIF).
- **확증 후보:** (2)와 M2를 모두 통과한 묶음; 여럿이면 평가된 가중치(마지막 epoch)의 평균 검증 MSE가 가장 낮은 것. 후보가 있으면 seed 8개 + 미래 구간으로 확증 실험을 따로 사전 고정한다. 후보가 없으면 그 사실을 기록하고 다음 방향(α, 상호작용 변경)을 제안한다.
- 요인 해석(보고): (A) 효과 = L2/L4 vs L0 (g 0.05에서), (B) 효과 = g 1.0 vs 0.05 (ℓ 0에서), 상호작용 = A+B 묶음.

**commit:** 이 항목과 코드 변경을 담은 commit을 push한 뒤 큐를 시작한다(큐의 `sha=`는 그 commit). 결과는 다음 항목.

---

## 2026-10-15 10:50 KST — 2차 탐색(patience 2) 중단 → 조기 종료 patience 10 + 최고 검증 가중치 test로 재설계, 168 run 사전 고정 / 정정 2건

**사용자 결정 (10-15, 학습 방식 설명 뒤):** (1) 조기 종료의 patience를 늘린다. (2) 학습률 조절은 나중에 고민한다. (3) 질문: "최고 검증 가중치로 test하려면 별도의 validation set이 필요하지 않은가?"

**학습 방식 확인 (1차 72 run의 stdout·`best_log_0.csv`; 사용자에게 보고한 내용):** AdamW(lr 5e-4, weight decay 0.06), batch 64, 기울기 자르기 없음, warmup 없음. 학습률 스케줄은 `ReduceLROnPlateau`(검증 전체 손실 기준, 개선 없는 epoch 2번까지 참고 3번째에 ×0.1, 감소 뒤 1 epoch 쉼). 조기 종료는 검증 예측 오차(T단계 L1) 기준 patience 2(ETTh2/ETTm2). **72 run 모두 조기 종료(실제 epoch: ETTh2 H96 4/6/15, H720 3/5/7, ETTm2 H96 5/7/10, H720 4/4/6 — 최소/중앙값/최대), 최대 epoch(100/50)에 닿은 run 0, 학습률이 줄어든 run 0/72**(조기 종료가 항상 먼저 걸림). test는 마지막 epoch 가중치(`best+model.pt`라는 이름이지만 마지막 상태)로 하며, 그 검증 오차는 최고 검증 epoch보다 평균 0.2–0.9% 나쁘다. ETTm2 H720은 최고 검증 epoch 중앙값이 1. 즉 논문 설정은 사실상 고정 학습률로 3–15 epoch만 학습한다. 해석상 함의: 해마는 몇 epoch 만에 배우지만 천천히 배우는 신피질(보조 손실 + 5% 기울기)에는 불리할 수 있고, 2차의 (A)는 더 어려운 목표(ℓ=4 smoke 재구성 오차 0.80)인데 조기 종료는 예측 오차만 보므로 효과가 가려질 수 있다.

**질문 (3)에 대한 답:** 새 validation set은 필요 없다. 표준 ETT 분할(`data_provider/data_loader.py`)은 이미 학습 12개월 / 검증 4개월 / test 4개월이다. ETTh 목표 행 기준 학습 [0, 8640), 검증 [8640, 11520), test [11520, 14400)이고, ETTm은 각 4배다. 검증 창의 입력 문맥(앞 96행)만 학습 구간 끝에 걸치고 목표 행은 겹치지 않는다. 조기 종료가 이미 이 검증 구간으로 "언제 멈출지"를 고르고 있으므로, 같은 구간으로 "어느 epoch의 가중치를 쓸지" 고르는 것도 test를 보지 않는다(Informer·Autoformer·PatchTST 계열의 표준 절차; `EarlyStopping`이 최고 검증 가중치를 `model_state/checkpoint.pth`에 이미 저장하고 있었다). 검증 구간을 조기 종료·가중치 선택·ℓ 후보 선택에 함께 쓰면 검증 수치 자체는 낙관적으로 치우치지만 test·미래 구간은 손대지 않는다.

**2차(patience 2) 중단:** 10:22에 시작한 `flif-v1-s2`(120 run)를 10:32에 중단했다(사용자 결정 (1)로 학습 규칙이 바뀌어 결과가 바로 대체되므로). 진행 중이던 ETTm2 H96 8개는 결과 없이 멈췄다(RESULT·SKIP 0). 중간 산출물 `log/flif-v1-s2/`는 로컬에 남기고 Git에는 넣지 않는다. 사전 고정 항목(`952c5c98b`)의 설계·판정은 아래 patience 10 설계로 이어진다.
- 실수 기록: 중단 중 `pkill -f` 패턴이 제 셸의 명령 줄에도 걸려 셸이 함께 종료됐다(메모리에 적어 둔 같은 함정). 남은 프로세스를 PID 목록으로 확인했고(없음), GPU 4장이 비었다.

**정정 2건 (과거 항목은 고치지 않고 여기 적는다):**
1. queue 파일(`**/scripts/queues/*.txt`)은 저장소 `.gitignore` 규칙으로 **Git에 들어가지 않는다.** 앞선 항목들에 "큐 72줄/120줄"이라 적은 파일은 commit에 없다. 1차 queue는 항목에 적은 반복(6 조건 × ETTh2/ETTm2 × 96/720 × 42/7/2026, `SUITE=flif-v1-main`)으로, 2차는 `952c5c98b` 항목의 반복으로 재현된다. 이번부터 queue 생성 스크립트(`scripts/make_queue_s2p10.sh`)를 commit한다.
2. 1차 RESULT 줄의 `epochs_run`은 실제 epoch 수보다 **1 많다**(`grep -c '^epoch'`가 인자 출력 줄 `epoch----…`도 셌음). 위 표의 epoch 수는 stdout의 `epoch N (lr=…)` 줄에서 다시 센 값이다. `run_ett.sh`를 고쳤다(`EP` = 학습률 출력 줄 수).

**코드 변경 (`nsmt_flif_v1/forecasting/`, 기본값은 그대로):** `config.py --test_best`; `train.py` — 조기 종료가 최고 검증 가중치를 저장한 epoch를 기록하고, `--test_best`면 평소 test(마지막 가중치, `log/final+result.csv`) 뒤에 `checkpoint.pth`로 같은 test를 한 번 더 해 `log/best/`(`final+result.csv`, `neuron_energy.csv`, `best_epoch.txt` 등)에 쓴다; `model.py load_mymodel(..., ckpt=)`; `ett_future.py`·`neo_memory_probe.py --weights {last,best}`; `run_ett.sh` — `PATIENCE`(argparse가 마지막 `--patience`를 쓰므로 뒤에 덧붙임), `TEST_BEST=1`, RESULT에 `patience lr_final lr_drops mse_best mae_best syn_energy_best total_fft_uJ_best total_direct_uJ_best rho_neo_best rho_hippo_best best_epoch`; `summarize_flif.py --weights {last,best} --summary_name`(best면 검증 MSE도 최고 epoch 값), epoch·최고 epoch·학습률 감소 횟수 표; `make_post_queues.py --weights`; `scripts/{make_queue_s2p10.sh,stage2p10_driver.sh}`.

**점검:** `check_flif.py` 29/29(기본값 = nsmt_base 비트 동일 유지). smoke(`results/smoke-p10-20261015/raw.txt`): ETTh1 H96 seed 42, 8 epoch, patience 10 — base/hippo_only/neo_flif_both@L2g1.0 모두 정상, 세 run 모두 마지막 epoch가 최고 epoch(7)라 `mse_best = mse`. **두 가중치가 갈리는 경우 확인:** ETTm2 H720 neo_flif_both seed 42, 6 epoch, patience 10 → 검증 예측 오차 최저 epoch 2(0.362329), 마지막 epoch 5; 마지막 가중치 test mse 0.403025, 최고 검증 가중치 0.402127, `best_epoch=2`. 독립 평가기 `ett_future.py --split test --weights last|best`가 0.403025 / 0.402127을 재현(MAE는 0.393109 vs 0.393110, 누적 순서에 따른 마지막 자리 차이) — `results/checks/bestval_crosscheck/`. 이 smoke에서 학습률 감소는 0회(6–8 epoch로는 조건에 닿지 않음). run당 시간: ETTm2 H720 f-LIF 6 epoch에 635 s(GPU 단독).

**설계 (사전 고정, suite `flif-v1-s2p10`, 168 run):** 1차와 2차의 모든 조건을 **patience 10**으로 다시 돌린다 — base, hippo_only, 그리고 조건 묶음 6개(L0g0.05, L0g1.0, L2g0.05, L2g1.0, L4g0.05, L4g1.0) × {`neo_lif_both`, `neo_flif_both`} = 14 조건 × ETTh2/ETTm2 × H96/H720 × seed 42/7/2026. 최대 epoch는 논문 값(ETTh2 100, ETTm2 50) 그대로. 그 외 하이퍼파라미터·f-LIF 설정은 이전과 같다. 비교는 모두 이 suite 안에서만 한다(1차·중단된 2차의 patience 2 결과와 섞지 않는다).
- **판정에 쓰는 test 가중치 = 최고 검증 가중치**(판단): patience 10이면 마지막 가중치는 최고점보다 10 epoch 뒤라 과적합된 가중치가 된다. 마지막 가중치 결과는 `summary_lastweights.md`로 함께 보고한다. 기억 측정도 최고 검증 가중치로 한다(`memory_probe_bestval/`).
- **학습률:** 스케줄 코드는 바꾸지 않는다(사용자 결정 (2)). 다만 patience가 10이 되면 기존 `ReduceLROnPlateau`(3번째 무개선 epoch에 ×0.1)가 조기 종료보다 먼저 걸릴 수 있어 **실제로 학습률이 줄어들기 시작한다.** 이것은 논문 코드의 원래 동작이 처음으로 드러나는 것이며, run마다 `lr_drops`·`lr_final`로 기록해 해석에 반영한다(patience 효과와 학습률 감소 효과는 이 설계로 분리되지 않는다).
- 판정 규칙은 `952c5c98b` 항목의 Q-A·Q-B·기준 (2)·(1)·확증 후보 규칙 그대로(대조군은 같은 suite의 hippo_only와 같은 묶음 LIF). 추가 보고: base vs hippo_only(긴 학습에서 신피질 경로가 기여하는지, 논문 LIF 기준).
- 실행: tmux 세션 `flif_s2p10`, `scripts/stage2p10_driver.sh`(GPU당 2개, 학습 → 최고 검증 가중치 기억 측정 → 요약 2개). 예상 7–10시간(ETTm2가 run당 20–40분).
- 미래 구간은 이번에도 쓰지 않는다(확증 단계용).

**commit:** 이 항목과 코드를 담은 commit을 push한 뒤 시작한다. 결과는 다음 항목.

---

## 2026-10-15 21:12 KST — 2차(patience 10) 학습 168개 중 166개 완료, 2개 실패(폴더 이름 길이) → 이름 규칙 수정 후 2개 재실행

- `flif-v1-s2p10` 학습 10:50–20:56, 기억 측정 154개 20:56–21:09, 요약 `results/flif-v1-s2p10/summary.md`(최고 검증 가중치)·`summary_lastweights.md`. 결과·판정은 2개 재실행 뒤 다음 항목에 적는다.
- **실패 2개:** `neo_flif_both` ETTm2 H720 seed 2026의 `L2g0.05`, `L4g0.05`. 원인은 실행 폴더 이름이 256바이트로 파일 시스템 한도(255)를 넘어 `os.makedirs`가 `OSError: [Errno 36] File name too long`으로 학습 시작 전에 실패한 것(0 epoch). 같은 칸의 다른 폴더 이름은 최대 255바이트로 한도에 걸려 있었다(4자리 seed + `flif` + `g0.05` + ETTm2 H720의 heads 16 조합만 넘침).
- **수정 (`nsmt_flif_v1/forecasting/`):** `config.py` — 폴더 이름의 `+neo+…` 접미사에서 solver 옵션(`-h…-pred-m…`)은 기본값이 아닐 때만 붙인다(기본 경로 이름은 그대로, nsmt_base 동일성 무관). `scripts/run_ett.sh` — 학습 실패(rc≠0)를 최고 검증 test 확인보다 먼저 검사한다. 이번 두 SKIP 줄은 실제 원인(학습 실패)이 아니라 "best-checkpoint test missing"으로 잘못 표시됐다.
- **재실행:** 같은 두 run을 tmux 세션 `flif_s2p10_fix`에서 GPU 0·1로 다시 돌리고(`PATIENCE=10 TEST_BEST=1 SUITE=flif-v1-s2p10`), 끝나면 두 run의 기억 측정과 요약 재작성까지 이어서 한다. 재실행 run의 폴더 이름만 짧고 설정은 같다.

---

## 2026-10-15 21:48 KST — 2차 결과 (patience 10, 168 run, 최고 검증 가중치): **확증 후보 없음** — 모든 신피질 조건이 Hippo-only보다 나쁨, (B) 기울기 개방은 해로움, (A) 앞 2패치 목표에서만 f-LIF > LIF(3/4칸, 단서) — 태그 `exp/nsmt-flif-neo-20261015-2`

**구분:** 사전 고정한 2차 **탐색**(조건 묶음 6개)의 완료 기록. 코드 commit `2d41bfc7c`(166 run), `4d8d8223f`(재실행 2 run; 폴더 이름만 짧음). 이 항목이 속한 commit은 태그 `exp/nsmt-flif-neo-20261015-2`로 식별한다.

**실행:** tmux `flif_s2p10`(10:50–21:09: 학습 168 → 166 완료·2 실패, 기억 측정 154, 요약), tmux `flif_s2p10_fix`(21:12–21:45: 실패 2개 재실행 + 기억 측정 2 + 요약 재작성). GPU당 2개, RTX A6000 × 4, `snn_recall`. 재실행 둘(ETTm2 H720 seed 2026 f-LIF): L2g0.05 → 최고 검증 가중치 mse 0.403105(최고 epoch 9, 20 epoch; 마지막 가중치 0.405083), L4g0.05 → 0.399760(최고 epoch 1, 12 epoch; 마지막 0.408415). 둘 다 아래 표의 칸 평균에 포함됐다. 산출물: `nsmt_flif_v1/forecasting/results/flif-v1-s2p10/{raw.txt,summary.md,summary_lastweights.md,memory_probe_bestval/}`, 실행별 `log/flif-v1-s2p10/<DS>/261015/<run>/log/{best_log_0.csv,final+result.csv,neuron_energy.csv,best/…}`(Git), checkpoint·stdout·TensorBoard(로컬). raw.txt에는 실패 2개의 SKIP 줄이 그대로 남아 있다(집계는 RESULT만 읽음).

### 표준 test MSE (최고 검증 가중치, seed 3개 평균; 전체 표는 `summary.md`)

| 조건 | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 |
|---|---|---|---|---|
| **hippo_only** | **0.285518** | **0.411191** | 0.173930 | 0.401147 |
| base(논문 LIF) | 0.289553 | 0.415306 | 0.174388 | 0.401433 |
| neo_lif_both (L0g0.05) | 0.291403 | 0.419786 | 0.174274 | **0.400285** |
| neo_flif_both (L0g0.05) | 0.287388 | 0.413676 | 0.174612 | 0.401368 |
| neo_flif_both@L2g0.05 | 0.286142 | 0.415108 | **0.173847** | 0.401173 |
| neo_lif_both@L2g0.05 | 0.293565 | 0.420931 | 0.174392 | 0.400855 |
| neo_flif_both@L0g1.0 | 0.290010 | 0.417937 | 0.174764 | 0.403515 |
| neo_flif_both@L4g0.05 | 0.291795 | 0.417598 | 0.174706 | 0.400736 |

### 사전 고정 판정 (`summary.md` "stage 2" 표 그대로)

| 묶음 | Q-A LIF vs hippo (평균, 12쌍 중 낮음) | Q-A f-LIF vs hippo | Q-B f-LIF vs LIF (칸, 평균) | 기준 (2) f-LIF | M2 f-LIF (ETTh2 / ETTm2) | 검증 MSE f-LIF / LIF |
|---|---|---|---|---|---|---|
| L0g0.05 | +1.03%, 2 | +0.43%, 3 | 2/4, −0.59% | 불통과 | 통과 / 불통과 | 0.31421 / 0.31338 |
| L0g1.0 | +1.12%, 3 | +1.07%, 1 | 3/4, −0.04% | 불통과 | 통과 / 불통과 | 0.31463 / 0.31433 |
| L2g0.05 | +1.34%, 2 | +0.28%, 3 | **3/4, −1.04% (통과)** | 불통과 | 불통과 / 통과 | 0.31573 / 0.31409 |
| L2g1.0 | +1.39%, 2 | +1.19%, 2 | 2/4, −0.20% | 불통과 | 통과 / 통과 | 0.31535 / 0.31540 |
| L4g0.05 | +1.09%, 2 | +1.02%, 2 | 2/4, −0.06% | 불통과 | 통과 / 불통과 | 0.31405 / 0.31392 |
| L4g1.0 | +0.71%, 3 | +0.82%, 3 | 2/4, +0.11% | 불통과 | 통과 / 불통과 | 0.31568 / 0.31531 |

**확증 후보: 없음**(기준 (2)를 통과한 묶음이 없다). 보고만: hippo_only vs base −0.68%(12쌍 중 10쌍 낮음); f-LIF@L2g0.05 vs base −0.40%(12쌍 중 9쌍 낮음) — 칸별 값은 `summary.md`.

### 에너지 (µJ/창, 논문 방식 total; 최고 검증 가중치)
hippo_only 58.68 / 67.24 / 65.97 / 72.81, base 56.78 / 68.57 / 64.93 / 71.40, f-LIF 56.94 / 68.75 / 64.27 / 71.59, f-LIF@L2g0.05 56.30 / 67.83 / 64.54 / 71.07 (칸 순서는 위 표와 같음). 신피질 조건이 hippo_only보다 1–4% 적고, ETTh2 H720만 1–2% 많다(1차와 같은 모양).

### 기억 측정 (최고 검증 가중치, 512창, 윈도우 평균 치환)
- M1(S(12)/S(1) ≥ 0.10 이고 LIF 대조군의 3배): **모든 묶음·데이터 불통과**. f-LIF의 비율은 같은 묶음의 LIF보다 일관되게 2–3배 크다(예: ETTh2 L0g0.05 0.052 vs 0.016, ETTm2 L2g0.05 0.230 vs 0.109) — 오래된 패치에 대한 신피질 출력의 민감도가 더 오래 남는다. 단 ETTm2는 LIF도 0.07–0.11로 높아 발산 민감도가 섞인다(1차 항목의 해석과 같음).
- M2(마지막 12패치만 볼 때 오차 증가가 1% 이상이고 LIF보다 큼): ETTh2 6묶음 중 5개, ETTm2 6묶음 중 2개 통과 — 일관된 패턴이 아니다.

### 해석
1. **신피질 경로는 이 결합 방식에서 예측을 돕지 못한다.** 12개 신피질 조건이 모두 Hippo-only보다 평균 0.3–1.4% 나쁘고, 길게 학습하자 Hippo-only가 논문 원본보다 나아졌다(1차의 짧은 학습에서는 +0.31%로 비슷했던 것이 −0.68%로 뒤집힘). 즉 1차의 "신피질이 기여하지 않음"은 짧은 학습 때문이 아니었다.
2. **(B) 기울기 개방은 해롭다**: f-LIF·LIF 모두 Hippo-only 대비 +0.7–1.4%, 최고 검증 epoch가 일찍 온다(학습률 감소도 적음).
3. **(A) 앞 2패치 목표에서만 f-LIF가 LIF보다 낫다(3/4칸, 평균 −1.04%; 재실행 전 4/4).** 단서로만 기록한다 — 묶음 6개를 시험하면 차이가 없어도 하나가 이 정도로 나올 수 있고, 검증 MSE는 반대 방향이며(0.31573 vs 0.31409), 그 f-LIF도 Hippo-only보다 +0.28% 나쁘다. 차이는 주로 LIF 쪽이 이 목표에서 나빠진 데서 온다(LIF@L2g0.05 vs hippo +1.34%).
4. **긴 학습이 항상 낫지는 않다**: 논문 원본은 ETTh2에서 1차(짧은 학습, 마지막 가중치)보다 나빠졌다(H96 0.283453 → 0.289553, H720 0.409741 → 0.415306). 검증 구간 기준 선택이 ETTh2 test로 옮겨지지 않는 경우다(ETTh2의 알려진 분포 이동과 일관). 이 비교는 학습 규칙이 다른 suite 사이라 보고만 한다.
5. 학습률: patience 10에서 `ReduceLROnPlateau`가 처음으로 작동했다(ETTm2 H96 평균 3–4.3회, ETTh2 H96 1.7회, H720 0–1회). 최고 검증 epoch는 ETTm2 H720에서 1.3–2.3로 여전히 매우 이르다. 긴 학습과 학습률 감소의 효과는 분리되지 않는다.

### 한계 · not run
- 3 seed·2 데이터셋의 방향 판정(검정 없음), 탐색 6묶음. 미래 구간은 쓰지 않았다(확증 단계용으로 남김).
- α 0.5 하나, MLP층만 배치 not run, 논문 LIF(sj_lif)의 (A)(B) not run.
- 1차·patience 2 결과와의 비교는 학습 규칙이 달라 보고용.

### 결론과 다음
2차 탐색에서도 **확증 후보 없음.** 현재의 결합 방식(AND 융합 + cross-attention, IAND)으로는 목표를 바꾸거나(A), 기울기를 열거나(B), 길게 학습해도 신피질 경로가 Hippo-only보다 나아지지 않았다. 다음 단계 제안(사용자 결정 필요): **상호작용 방식 교체** — 선행 연구 조사(10-15 00:30 항목 §결정 9) 1순위인 DMP식 전류 주입(신피질 출력을 해마 뉴런 막전위 식의 추가 전류로)부터 시험하고, "(A)에서 f-LIF > LIF" 단서는 그 뒤 필요하면 seed를 늘려 확인한다. α 탐색은 신피질이 기여하기 시작한 뒤로 미룬다.

### 같은 commit의 다른 변경
- 감사 78·79 수용(`docs/PROJECT_LOG.md` 같은 시각 항목): A35 — "α=1 f-LIF = LIF"는 **전체 이력에서만** 성립(직접 확인: memory 8에서 상태 차이 최대 3.19, 스파이크 다름). 이 실험 계열의 모든 run과 점검 c2는 전체 이력이므로 영향 없음. 이전 MODI 항목의 "LIF = f-LIF(α=1)" 표현도 "전체 이력일 때"로 읽는다. 두 `neurons.py` 설명 보충, `spikede_parity.py`의 원본 commit 기록 수정.
- `nsmt_flif_v1/forecasting/results/checks/c5_test_log/`의 그림 4개(PNG/PDF)를 Git 추적에서 뺐다(사전 고정 commit `952c5c98b`에 의도치 않게 들어갔고, 점검을 다시 돌릴 때마다 바뀜; 로컬 파일은 유지). 점검 `check_flif.py` 29/29 재확인.

---

## 2026-10-17 20:45 KST — 3단계 설계: 신피질 경로의 역할 분석(Phase A) → 직렬 구조 "정렬 스파이킹 임베딩"(Phase B) — 의도와 구현의 간극, 사용자 결정 (실행 전)

**사용자 요청 (10-16):** 상호작용 방식을 바꾸기 전에 신피질 망의 역할과 과제에 대한 영향을 먼저 분석한다. 원 의도: (1) 스파이킹 시간 축과 시계열 토큰 축을 정렬해 뉴런의 시간 처리 능력을 시계열 시간 정보 처리에 직접 쓴다 → 에너지 절약 + 시간 표현 개선; (2) CLS 관점에서 뉴런의 기억으로 look-back 창 너머의 장기 의존성(원 시계열 전체의 추세·경향·계절성의 평균)을 갖게 한다 — LIF는 1차 ODE라 단기 기억이므로 f-LIF로 보강. 사용자 아이디어: **병렬 대신 직렬** — 해마(백본)의 spiking embedding 모듈을 지금의 신피질 망(T=N 정렬, f-LIF)으로 바꿔 시간 패턴을 담은 스파이크 임베딩을 백본에 넣는다. 브랜치 `exp/nsmt-flif-neo`, 이전 commit `1b3fe7acf`(태그 `exp/nsmt-flif-neo-20261015-2`).

**의도와 구현의 간극 (코드·저장 산출물에서 확인):**
1. **정렬은 신피질에만 있다.** 해마는 같은 패치열을 T=24번 반복해 넣는다(`ours.py`: `x.unsqueeze(0).repeat(self.T, …)`) — 해마의 스파이킹 시간 축은 시계열 시간이 아니라 같은 값을 24번 보는 반복 축이다. 에너지 측정(ETTh2 H96 neo_flif_both seed 42, 최고 검증 가중치, 창 1개, syops 층별 + 뉴런 식 60/64): 시냅스 31.8 µJ = 해마 임베딩 11.85(첫 Linear가 반복 입력에 MAC 2.06M) + 해마 백본 17.49 + head 1.76 + **신피질 0.66**; 뉴런 내부는 해마 층 8개가 각 ≈3 µJ(≈23 µJ), 신피질 2층 ≈0.6 µJ. **에너지의 97% 이상이 반복 축을 쓰는 해마에서 나온다** → 정렬의 에너지 이점이 주 경로에서 실현되지 않았다.
2. **신피질은 우회 가능한 곁가지다.** 출력은 해마 key/value에 AND 마스크(`x ⊙ x_neoᵀ`)로만 들어가고 과제 기울기는 5%. 해마는 신피질 없이도 예측할 수 있다(2차: Hippo-only가 모든 신피질 조건보다 나음).
3. **창 너머 기억은 구조적으로 불가능하다.** 배치마다 상태 초기화(`functional.reset_net`; f-LIF 상태도 forward 안), 신피질 시간 축은 창 안 24스텝. f-LIF는 24스텝 안의 감쇠를 멱법칙으로 바꿀 뿐이며 그 차이는 긴 시퀀스에서 커진다.

**직렬 아이디어 검토:** 강점 — 백본을 T_b = 1(스파이킹 스텝 1개, 토큰 N개)로 돌려 반복 축을 없앨 수 있다(위 측정의 단순 환산으로 창당 ≈56 µJ → ≈3–4 µJ, 측정으로 확인 예정); 신피질이 우회 불가능해져 과제 기울기 전부를 받는다; 어떤 SNN 백본에도 붙는 plug-and-play 앞단이 된다. 선행 연구상 SeqSNN·iSpikformer는 시계열 한 스텝을 스파이킹 하위 스텝으로 쪼개는 반복 축을 쓰며, "토큰 시간 = 스파이킹 시간으로 정렬된 f-LIF 임베딩이 반복 축을 대체"는 이와 구별된다. 위험 — T_b = 1이면 토큰마다 특징당 1비트(정밀도 손실 가능); 에너지 이득 일부는 T_b 축소 자체에서 오므로 같은 T_b = 1의 평범한 임베딩(Hippo-only T_b = 1)과 비교해야 한다; 직렬이면 신피질은 "상보적 기억"이 아니라 "시간 부호화 앞단"이 되어 CLS 서술이 바뀐다.

**사용자 결정 (10-16):** (1) 직렬 백본 스텝 **T_b = 1과 T_b = 24 둘 다**; (2) 의도 2(창 너머 장기 기억)는 **직렬 검증 뒤 별도 단계**(후보: 긴 저해상도 이력을 신피질 시간 축에 정렬, DMP식 느린 상태를 백본 뉴런에 추가 전류로 주입, 느리게 학습되는 가중치 기억); (3) 직렬의 보조 손실 **없음**; (4) 진행: Phase A 실행·보고, 그동안 Phase B 구현·점검·smoke까지; **B 본 학습(60 run)은 A 결과와 smoke를 보고하고 확인받은 뒤**.

**Phase A 설계 (학습 없음):** 2차 suite `flif-v1-s2p10`의 최고 검증 가중치 72개(base, hippo_only, neo_lif_both, neo_flif_both, neo_flif_both@L2g0.05, neo_lif_both@L2g0.05 × ETTh2/ETTm2 × H96/H720 × seed 3). 표준 test로 ΔMSE, 탐침 적합은 train·점수는 val(test로 아무것도 고르지 않음), 미래 구간 미사용. 스크립트 `nsmt_flif_v1/forecasting/neo_role_analysis.py`:
- A1 대체 시험: 신피질 출력을 (i) 다른 창의 것, (ii) 전부 1(K/V = 해마 자신), (iii) 전부 0, (iv) 토큰 순서 뒤섞기, (v) 입력 시간 역순으로 만든 것으로 바꿔 ΔMSE.
- A2 마스크 통계: 토큰별 신피질 발화율, AND 뒤 살아남는 해마 스파이크 비율, 창 사이 마스크 일치율(우연 수준 대비).
- A3 선형 탐침(ridge, 특징 표준화, α 10 고정): 특징 {신피질 전체 스텝, 신피질 마지막 스텝, 해마 임베딩(반복 축 평균) 전체, 해마 마지막 토큰, 원 패치} → 목표 {예측 구간 평균·기울기(창 정규화 공간), d패치 전 패치 평균 d = 0, 1, 4, 12, 23}.
- A4 해마 반복 축의 역할: 백본은 반복 축 방향으로 인과적이고 head는 스텝마다 같으므로 "앞 k스텝 평균 예측 = 반복을 k로 줄인 모델". k = 1, 2, 4, 8, 12, 24의 MSE와 스텝 단독 MSE.
- A5 기능적 민감도: 순전파는 같게 두고 신피질 기울기 비율을 1로 바꿔 예측 오차의 신피질 입력 기울기 노름 vs 해마 입력 기울기 노름(반복 축 합산).
- A6 에너지 분해(경로별 시냅스·뉴런)와 직렬 T_b ∈ {1, 2, 4, 24} 환산(발화율 고정 가정).

**Phase B 설계 요지:** `--arch {parallel, serial}`, `--backbone_T`. serial: 해마 `encoding` 대신 신피질(`encoding_neo` + `time_block`) 출력 [N, B·C, 1, D] → [T_b, B·C, N, D](T_b > 1이면 반복) → 백본(key/value = 백본 자신), 디코더·보조 손실 없음. 조건 5개(hippo_only T_b=1, serial LIF/f-LIF × T_b ∈ {1, 24}) × ETTh2/ETTm2 × H96/H720 × seed 3 = 60 run, 학습 규칙은 2차와 같음(patience 10, 최고 검증 가중치). 판정 수치는 본 학습 전 사전 고정 항목에서 확정.

---

## 2026-10-17 21:16 KST — Phase A 결과: 신피질 경로는 "창마다 거의 같은, 위치별 희소 마스크"로만 쓰이고 창별 내용은 쓰이지 않는다; 해마의 24스텝 반복 축은 2–4스텝이면 충분 (학습 없음, 72 checkpoint)

**실행:** `nsmt_flif_v1/forecasting/neo_role_analysis.py`, queue 생성 `scripts/make_queue_neo_role.sh`, 실행기 `scripts/neo_role_driver.sh`(tmux `neo_role`, GPU당 2개, 20:54–21:14). 대상 = `flif-v1-s2p10`의 최고 검증 가중치 72개(base, hippo_only, neo_lif_both, neo_flif_both, neo_lif_both@L2g0.05, neo_flif_both@L2g0.05 × ETTh2/ETTm2 × H96/H720 × seed 42/7/2026). **72/72 모두 깨끗한 순전파가 `log/best/final+result.csv`의 test MSE를 재현**(허용 2e-6)했고, 반복 축 24스텝 평균도 원래 MSE와 같았다. 산출물 `results/neo-role-20261017/{runs/*.json, runs.csv, summary.md, a6_energy.csv}`. 시험 중 고친 것: 예측 추출 도우미가 `@torch.no_grad()`라 A5 기울기를 직접 계산; ridge를 CPU LAPACK으로 풀면 DataLoader worker를 띄운 뒤 같은 프로세스에서 세그먼테이션 오류가 나서 run의 GPU에서 풀도록 함; 탐침 규제 강도는 train의 뒤 20%로 고른다(val·test는 선택에 쓰지 않음).

**A1 신피질 출력 대체 (test MSE 변화, seed 3개 평균, 칸 순서 ETTh2 H720 / H96 / ETTm2 H720 / H96):**

| 대체 | base | neo_lif_both | neo_flif_both | neo_flif_both@L2g0.05 |
|---|---|---|---|---|
| 다른 창의 것 | +0.25 / +0.05 / −0.03 / +0.13% | +0.10 / −0.22 / +0.03 / +0.07% | +0.18 / +0.16 / +0.04 / +0.09% | −0.22 / +0.07 / +0.01 / +0.28% |
| 시간 역순 입력 | +0.50 / −0.05 / −0.11 / −0.24% | +0.20 / +0.46 / +0.15 / +0.26% | +0.72 / −0.08 / −0.16 / +0.27% | +0.59 / +0.10 / +0.10 / +0.82% |
| 토큰 순서 섞기 | +2.21 / +0.45 / +0.18 / +2.21% | +1.76 / −1.32 / +0.54 / +2.14% | +4.31 / +1.34 / +0.36 / +2.67% | +0.51 / +0.11 / +0.25 / +2.32% |
| 전부 1(마스크 없음) | +0.74 / −1.05 / +1.11 / +4.43% | +1.23 / −2.24 / +2.85 / +6.61% | +2.80 / −1.26 / +2.65 / +4.71% | +1.04 / +4.19 / +1.21 / +7.36% |
| 전부 0 | +2.09 / −0.17 / +0.49 / +16.85% | +0.77 / −0.75 / +0.66 / +12.04% | +5.74 / +0.11 / +0.40 / +11.06% | +0.15 / +0.66 / +0.69 / +16.50% |

**A2 마스크:** AND 뒤 살아남는 해마 스파이크 13–30%. 같은 토큰 위치에서 두 창의 신피질 출력 일치율 0.86–0.92(우연 수준 0.67–0.83보다 높음).

**A4 해마 반복 축 줄이기 (재학습 없이, 24스텝 대비 MSE 변화):** k = 1: +0.7 – +4.6%; k = 2: −0.4 – +1.4%; k = 4: −0.7 – +0.5% (전 조건·칸). Hippo-only도 같다(k = 1: +0.66 – +3.93%, k = 4: +0.06 – +0.42%).

**A5 기능적 민감도:** 예측 오차의 입력 기울기 노름 중 신피질 몫 0.21–0.67(base 0.21–0.36, 앞 2패치 목표 조건 0.46–0.67).

**A3 마지막 스텝 기억 (ridge R², val):** 4패치 전 패치 — 신피질 마지막 스텝: LIF 0.14 / 0.15 / 0.52 / 0.50, **f-LIF 0.03 / 0.02 / 0.27 / 0.32**(LIF보다 낮음); 해마 마지막 토큰(기준) 0.01 / 0.01 / 0.15 / 0.16. 12패치 전 — LIF 0.12–0.25, f-LIF 0.07–0.22, 해마 0.03–0.20. 23패치 전 — LIF 0.06–0.20, f-LIF 0.05–0.16, 단 앞 2패치 목표의 ETTm2에서만 f-LIF 0.21–0.23 > LIF 0.11–0.14. 예측 구간 평균·기울기 목표는 **원 패치로도 val R²가 음수**(train과 val 구간의 분포 차이)라 판단에 쓰지 않는다.

**A6 에너지 (창당 µJ, 최고 검증 가중치, 경로별):** 총 55–71 = 해마 임베딩 ≈15(반복 입력의 첫 Linear + BN + LIF) + 해마 백본 37–47 + head 1.8(H96) / 12–14(H720) + 신피질 0.9–1.8. 직렬 환산(발화율 고정 가정): T_b = 1 → 2.5–3.9, T_b = 4 → 7.4–10.5; Hippo-only T_b = 1 → 2.3–3.0.

**해석:**
1. **신피질의 창별 내용은 쓰이지 않는다.** 다른 창의 신피질 출력으로 바꿔도 ±0.3%. 쓰이는 것은 위치별 마스크 패턴(토큰 순서를 섞으면 최대 +4.3%)과 마스크 밀도(전부 0이면 ETTm2 H96에서 +11–24%)다. 마스크는 창이 바뀌어도 거의 같다. 즉 신피질은 "느린 추세 기억"이 아니라 **학습된 위치별 희소 key/value 게이트**로 동작한다. 1·2차에서 뉴런 종류·목표·기울기를 바꿔도 결과가 같았던 이유와 맞는다.
2. **f-LIF가 오래된 패치를 더 잘 담지 않는다.** 마지막 스텝 상태에서 4·12패치 전 내용을 선형으로 읽는 정도는 오히려 LIF가 높다(1·2차의 "f-LIF는 오래된 패치 민감도가 2–3배"와 함께 보면, f-LIF의 출력은 오래된 입력에 더 오래 반응하지만 그 반응이 특정 과거 패치를 선형으로 복원할 수 있는 형태는 아니다). 이 계열에서 "f-LIF = 더 긴 기억"을 실험 근거로 쓸 수 없다.
3. **해마의 24스텝 반복 축은 거의 중복이다.** 재학습 없이 4스텝으로 줄여도 +0.5% 이내, 1스텝이어도 +4.6% 이내. 에너지의 ≈95%가 이 축에서 나온다. **직렬 구조(T_b = 1)의 근거로 쓸 수 있다**(단 T_b = 1에서 학습했을 때의 성능은 Phase B가 잰다).
4. 위 2·3은 학습된 병렬 모델에 대한 관찰이며, 직렬로 학습하면 신피질이 받는 기울기와 역할이 달라진다.

**한계·not run:** 미래 구간 미사용. 탐침은 선형(ridge)이며 비선형 판독은 not run. A5는 국소 민감도라 A1(실제 대체 효과)과 다를 수 있다(신피질 몫 0.2–0.7이지만 내용 대체 효과는 ±0.3%). A6의 직렬 환산은 발화율 고정 가정 — 실제 값은 Phase B의 측정으로 대체한다.

**commit:** 이 항목·분석 스크립트·결과, 감사 80·81 수용(`docs/PROJECT_LOG.md` 같은 시각 항목)과 두 `neurons.py` 설명 재수정을 담은 commit을 push한다(분석이므로 태그 없음). Phase B 구현·smoke는 다음 항목.

---

## 2026-10-17 21:19 KST — Phase B 구현: 직렬 "정렬 스파이킹 임베딩"(`--arch serial`, `--backbone_T`), 점검 38/38, smoke 5/5 — 본 학습(60 run)은 사용자 확인 대기

**코드 (`nsmt_flif_v1/forecasting/`; 수정 스크립트를 작업용 사본에서 먼저 시험한 뒤 Phase A가 끝나고 반영):**
- `config.py`: `--arch {parallel(기본), serial}`, `--backbone_T`(0 = 패치 수 N = 논문의 반복 횟수); serial은 hippo_only·`--aux_lead`·`--neo_grad`와 함께 쓰면 거부; 폴더 이름에 `+serial`, `+Tb<k>`(기본값이면 없음).
- `ours.py myModel`: serial이면 해마 `encoding`·디코더를 만들지 않고, 신피질(`encoding_neo` + `time_block`, 뉴런은 `--neo_neuron`) 출력 [N, B·C, 1, D]를 [1, B·C, N, D]로 바꿔 `backbone_T`번 반복해 백본(key/value = 백본 자신)에 넣는다. 보조 손실 없음(결정 3). hippo_only·parallel에서도 `backbone_T`가 해마 입력의 반복 횟수를 정한다. head 출력 정리와 `train.py`의 손실 계산은 `model.T` 대신 출력의 스텝 수를 쓴다(기본값에서는 같은 값).
- `model.py`(옵션 전달), `ett_future.cond_name`(`serial_<neuron>`, `@Tb<k>` 접미사), `scripts/run_ett.sh`(`COND=serial_lif|serial_flif`, `TB=`), `scripts/make_queue_s3.sh`(본 학습 queue 생성, 60줄), `scripts/smoke_s3.sh`.

**점검 (`results/checks/check_flif.txt`, 38/38):** 기존 c1–c7 그대로(기본값 = nsmt_base 비트 동일). **c8** serial 구조(LIF·f-LIF × T_b 1·24: 해마 임베딩·디코더 없음, 출력 스텝 = T_b); **정렬 임베딩의 인과성** — 학습된 f-LIF 신피질(2차 ETTh2 H96 seed 42, 발화율 0.126)에서 패치 j 이후를 바꾸면 토큰 j 이전 출력은 변하지 않고 토큰 j의 스파이크 28–29%가 바뀐다(j = 5, 12, 20; 지연 없음). 처음 버전은 초기화 모델로 시험해 신피질이 거의 발화하지 않아(발화율 0.0000) 사실상 빈 통과였으므로, 학습된 checkpoint를 쓰고 발화율 0.05 미만이면 실패로 고쳤다; 과제 기울기가 임베딩까지 닿음. **c9** hippo_only T_b=1 출력 = T_b=24 모델의 첫 스텝(같은 초기 가중치, 백본은 반복 축 방향으로 인과적), 명시한 T_b=N = 기본값(hippo_only·parallel).

**smoke (`results/smoke-s3-20261017/raw.txt`, ETTh1 H96 seed 42, 1 epoch, patience 10·최고 검증 test 경로 포함; 실험 아님):**

| 조건 | test MSE(1 epoch) | 시냅스 µJ | 총 에너지(논문식) µJ | 신피질 / 백본 발화율 | 파라미터 |
|---|---|---|---|---|---|
| hippo_only T_b=1 | 0.435475 | 0.64 | 1.131 | – / 0.047 | 81,664 |
| serial_lif T_b=1 | 0.424773 | 0.80 | 1.417 | 0.059 / 0.043 | 83,840 |
| serial_flif T_b=1 | 0.422256 | 0.80 | 1.663 | 0.065 / 0.039 | 83,840 |
| serial_lif T_b=24 | 0.426328 | 10.68 | 21.316 | 0.060 / 0.056 | 83,840 |
| serial_flif T_b=24 | 0.425360 | 10.85 | 21.821 | 0.065 / 0.066 | 83,840 |

다섯 조건 모두 학습·저장·최고 검증 test·에너지 열까지 지난다. **측정 에너지:** T_b=1은 1.1–1.7 µJ로, 같은 칸의 학습된 논문 모델(c5, 31.90 µJ)보다 약 95% 적다(Phase A의 환산과 일치하는 크기). 직렬 T_b=24도 21.3–21.8 µJ로 논문 모델보다 적다(반복 입력에 대한 해마 임베딩 Linear가 없어서). 1 epoch의 MSE는 판단 근거가 아니다.

**본 학습 (실행 전 — 사용자 확인 후 시작):** `scripts/make_queue_s3.sh` → 조건 5개(hippo_only T_b=1, serial_lif/serial_flif × T_b ∈ {1, 24}) × ETTh2/ETTm2 × H96/H720 × seed 42/7/2026 = 60 run, patience 10·최고 검증 가중치, suite `flif-v1-s3`. 참조는 같은 학습 규칙의 2차 suite `flif-v1-s2p10`(hippo_only T_b=24, base, 병렬 LIF/f-LIF) — c1·c9로 기본 경로가 변하지 않았음을 확인했으므로 재사용한다. 판정 수치는 확인을 받을 때 사전 고정 항목으로 확정한다.

**commit:** 이 항목과 Phase B 코드·점검·smoke 결과를 담은 commit을 push한다.

---

## 2026-10-17 21:24 KST — Phase B 본 학습 사전 고정 (사용자 승인 "시작"): 직렬 정렬 임베딩 60 run, 판정 Q1–Q4

**사용자 결정 (10-17):** 직전 항목의 설계와 판정 기준으로 시작. 브랜치 `exp/nsmt-flif-neo`, 이전 commit `045a7b5aa`.

**설계 (고정):** suite `flif-v1-s3`, `scripts/make_queue_s3.sh`(60줄, 긴 칸 먼저) — hippo_only@Tb1, serial_lif@Tb1, serial_flif@Tb1, serial_lif(백본 T=24), serial_flif(T=24) × ETTh2/ETTm2 × H96/H720 × seed 42/7/2026. 신피질 = spikeDE LIF / f-LIF(α 0.5, τ 2, pred, h 1, 전체 이력), 직렬은 보조 손실·디코더 없음, 백본 key/value = 백본 자신. 학습 규칙은 2차와 같음(patience 10, 최대 epoch 논문 값, ReduceLROnPlateau 그대로, **판정은 최고 검증 가중치**, 마지막 가중치는 `summary_lastweights.md`로 보고). 참조 = 2차 suite `flif-v1-s2p10`(hippo_only T=24, base, 병렬 LIF/f-LIF; 같은 학습 규칙, c1·c9로 기본 경로 불변 확인). 미래 구간 미사용. 실행: tmux `flif_s3`, `scripts/stage3_driver.sh`(GPU당 2개; 학습 → 직렬 run의 기억 측정(최고 검증 가중치, 512창) → `summarize_flif.py --stage3`).

**판정 (고정; 셀 = 데이터 × H 4칸, seed 3개 평균, 같은 seed끼리 짝; 에너지 = 논문 방식 총합 `total_fft_uJ`):**
- **Q1 정렬 임베딩의 기여:** serial_flif@Tb1 vs hippo_only@Tb1 — 평균 상대 MSE ≤ −1% 이고 12쌍 중 ≥ 8쌍 낮음.
- **Q2 사용자 통과 기준 2의 경로 B("적당한 성능 + 크게 개선된 에너지"):** serial_flif@Tb1 vs hippo_only(T=24, 2차) — 평균 상대 MSE ≤ +1% 이고 에너지 ≤ 0.7배.
- **Q3 f-LIF vs LIF:** 같은 직렬·같은 백본 T(1과 24 각각)에서 4칸 중 ≥ 3칸 낮고 평균 ≤ −0.5%.
- **Q4 기억(M2):** 직렬 f-LIF에서 마지막 12패치만 남길 때 오차 증가 ≥ 1% 이고 같은 백본 T의 직렬 LIF보다 큼(ETTh2·ETTm2 각각).
- 보고만: 백본 T=24 vs T=1(반복 축 제거의 정확도 비용), 직렬 vs 병렬(base, neo_flif_both), serial_lif@Tb1 vs hippo_only@Tb1.
- 탐색 단계이므로 통과는 확증이 아니다. Q1 또는 Q2를 통과하면 seed 8개 + 미래 구간 확증을 따로 사전 고정한다.

**commit:** 이 항목·실행기·집계 코드(`summarize_flif.py --stage3`)를 담은 commit을 push한 뒤 시작한다. 결과는 다음 항목.

---

## 2026-10-17 23:08 KST — Phase B 결과 (직렬 정렬 임베딩, 60 run, 최고 검증 가중치): **Q1 불통과(정렬 임베딩 = 평범한 1스텝 임베딩), Q2 불통과(에너지 0.05배이지만 MSE +2.97%), Q3 통과(f-LIF < LIF, 단 마지막 가중치로는 사라짐), Q4 4칸 중 3칸** — 태그 `exp/nsmt-flif-neo-20261017`

**구분:** 사전 고정한 3단계 Phase B **탐색**의 완료 기록. 코드 commit `045a7b5aa`, 사전 고정 `8a4e90c9e`. 이 항목이 속한 commit은 태그 `exp/nsmt-flif-neo-20261017`로 식별한다.

**실행:** tmux `flif_s3`, `scripts/stage3_driver.sh`(GPU당 2개): 학습 21:24–23:01 **60/60 완료·실패 0**, 기억 측정 48개(직렬 run, 최고 검증 가중치, 512창) 23:01–23:05, 요약 `results/flif-v1-s3/{summary.md, summary_lastweights.md}`(2차 suite `flif-v1-s2p10`과 합쳐 계산). 산출물: `results/flif-v1-s3/{raw.txt, memory_probe_bestval/}`, 실행별 `log/flif-v1-s3/<DS>/261017/<run>/log/{best_log_0.csv, final+result.csv, neuron_energy.csv, best/…}`(Git), checkpoint·stdout(로컬).

### test MSE (최고 검증 가중치, seed 3개 평균; 칸 순서 ETTh2 H96 / H720 / ETTm2 H96 / H720)

| 조건 | MSE | 총 에너지(µJ/창) |
|---|---|---|
| hippo_only (T=24, 2차) | **0.285518 / 0.411191 / 0.173930 / 0.401147** | 58.68 / 67.24 / 65.97 / 72.81 |
| base 병렬 (2차) | 0.289553 / 0.415306 / 0.174388 / 0.401433 | 56.78 / 68.57 / 64.93 / 71.40 |
| neo_flif_both 병렬 (2차) | 0.287388 / 0.413676 / 0.174612 / 0.401368 | 56.94 / 68.75 / 64.27 / 71.59 |
| serial_flif (백본 T=24) | 0.293679 / 0.421751 / 0.178317 / 0.406633 | 40.42 / 47.20 / 45.61 / 51.02 |
| serial_lif (백본 T=24) | 0.302441 / 0.426814 / 0.178948 / 0.405765 | 40.22 / 47.69 / 45.86 / 51.11 |
| **serial_flif@Tb1** | 0.296254 / 0.421816 / 0.180477 / 0.408187 | **2.84 / 3.15 / 3.45 / 3.70** |
| serial_lif@Tb1 | 0.301025 / 0.427609 / 0.180608 / 0.407056 | 2.53 / 2.82 / 2.99 / 3.23 |
| hippo_only@Tb1 | 0.296977 / 0.426399 / 0.179289 / 0.405366 | 2.23 / 2.41 / 2.48 / 2.66 |

### 사전 고정 판정 (`summary.md` "stage 3")
- **Q1 정렬 임베딩의 기여 — 불통과.** serial_flif@Tb1 vs hippo_only@Tb1: −0.24 / −1.07 / +0.66 / +0.70%, 평균 +0.01%, 12쌍 중 4쌍 낮음.
- **Q2 경로 B — 불통과.** serial_flif@Tb1 vs hippo_only(T=24): +3.76 / +2.58 / +3.76 / +1.75%, 평균 **+2.97%**, 12쌍 중 0쌍, **에너지 0.050배**(≈95% 절감). 에너지 조건은 크게 넘지만 MSE 허용(+1%)을 넘는다.
- **Q3 f-LIF vs LIF — 통과(두 백본 T 모두).** T=1: −1.58 / −1.35 / −0.07 / +0.28%, 3/4칸, 평균 −0.68%; T=24: −2.90 / −1.19 / −0.35 / +0.21%, 3/4칸, 평균 −1.06%.
- **Q4 기억 M2 — 4칸 중 3칸.** T=1: ETTh2 통과(+8.0% vs +6.7%), ETTm2 불통과(+18.3% vs +18.9%); T=24: 둘 다 통과(+8.6% vs +7.5%, +22.6% vs +22.3%).
- 보고만: 백본 T=24 vs T=1 — serial_flif −0.62%(10/12, 에너지 14배), serial_lif −0.24%(7/12), hippo_only −2.86%(12/12, 27배); serial_lif@Tb1 vs hippo_only@Tb1 +0.70%(1/12); serial_flif(T=24) vs hippo_only(T=24) +2.33%(0/12, 에너지 0.70배); serial_flif@Tb1 vs 병렬 base +2.26%, vs 병렬 neo_flif_both +2.53%.

### 마지막 가중치 기준 (`summary_lastweights.md`, 보고용)
Q1 평균 +1.30%(0/12), Q2 +4.75%(0/12, 에너지 0.049배), **Q3 T=1 평균 +0.04%(1/4칸), T=24 −0.12%(2/4칸) — 둘 다 불통과**. 즉 Q3의 f-LIF 이점은 가중치 선택(최고 검증 epoch)에 의존한다.

### 학습 양상
직렬 모델은 **매우 일찍 과적합**한다: 최고 검증 epoch가 serial_flif@Tb1 12개 중 9개가 0–2, serial_lif@Tb1 대부분 0–1. 학습 손실은 계속 내려가는데 검증 오차는 1 epoch 전후에서 최저가 된다(예: ETTh2 H96 seed 42). 같은 백본 T=1의 평범한 임베딩(hippo_only@Tb1)은 최고 epoch 1–20(중앙값 약 4). 학습률 감소는 직렬 대부분 2회(조기 종료 전 학습률이 줄어들 여유가 거의 없음).

### 해석
1. **정렬 임베딩이 시간 표현을 개선한다는 근거는 없다.** 같은 백본 1스텝에서 f-LIF 정렬 임베딩은 패치마다 독립인 평범한 임베딩과 같고(Q1 +0.01%), LIF 정렬 임베딩은 오히려 나쁘다(+0.70%). 백본 24스텝에서도 직렬은 Hippo-only보다 +2.3% 나쁘다. 즉 "토큰 시간 = 스파이킹 시간" 정렬로 과거 패치를 섞어 넣는 것이, 각 패치를 그대로 넣는 것보다 백본에 유리하지 않았다(Phase A의 "신피질 내용이 쓰이지 않음"과 같은 방향).
2. **에너지는 반복 축 제거에서 크게 줄고, 대가는 약 3%다.** 백본 1스텝은 창당 2.2–3.7 µJ(2차 Hippo-only 58.7–72.8 µJ의 약 5%)이고 MSE는 +2.9–3.0%(직렬 f-LIF와 평범한 임베딩 모두). 이 절감은 정렬 임베딩이 아니라 반복 축 제거에서 나온다(hippo_only@Tb1이 가장 적은 에너지).
3. **f-LIF는 직렬에서 LIF보다 낫다(Q3)** — 2차의 "앞 2패치 목표에서 f-LIF > LIF" 단서와 같은 방향이지만, 마지막 가중치로는 사라지고 f-LIF 정렬 임베딩도 평범한 임베딩을 넘지 못한다. 직렬 LIF가 정렬로 잃는 것을 f-LIF가 되찾는 정도로 읽는 것이 보수적이다.
4. **직렬 모델의 조기 과적합**은 정렬 임베딩(과거 패치를 누적한 입력)이 학습 구간에 빨리 맞춰진다는 뜻일 수 있다. 학습률·정규화를 조정하면 달라질 수 있으나 이번 사전 고정 범위 밖이다.

### 한계·not run
3 seed·2 데이터셋의 방향 판정(검정 없음). 백본 T ∈ {2, 4} not run(Phase A에서 재학습 없이 4스텝이면 +0.5% 이내였다). 직렬 학습률·정규화 조정 not run. 미래 구간 미사용. 의도 2(창 너머 기억)는 이번 범위 밖.

### 결론과 다음
**확증 후보 없음**(Q1·Q2 불통과). 다음 선택지(사용자 결정 필요): (a) **백본 T = 2–4의 평범한 임베딩/직렬** — Phase A·B를 합치면 반복 축을 1이 아니라 2–4로 줄일 때 정확도 손실 없이 에너지를 크게 줄일 가능성이 가장 높다(정렬 임베딩과 무관한 기여); (b) 직렬 정렬 임베딩의 조기 과적합 대응(학습률 낮춤·warmup·dropout) 뒤 Q1 재시험; (c) 의도 2(창 너머 장기 기억) 모듈 설계로 이동 — 이번 결과는 "창 안 정렬"만으로는 이점이 없음을 보였다.

**commit·태그:** 이 항목·결과를 담은 commit을 push하고 annotated tag `exp/nsmt-flif-neo-20261017`(3단계 Phase B 탐색 완료)을 붙인다.

---

## 2026-10-18 17:24 KST — 4단계 설계: 신피질 경로 단독 예측기 — 원 시계열 한 스텝 = 스파이킹 한 스텝 정렬의 효과 (실행 전)

**사용자 요청 (10-18):** 우선 신피질 경로만 떼어 추가 검증·실험을 한다. (1) 지금은 패치 단위로 연산하지만 **원 시계열의 진짜 한 스텝을 스파이킹 뉴런의 한 스텝에 대응**시킨다. (2) 신피질 경로에서 T = T′ 정렬의 효과를 순수하게 보기 위해 **보조 손실을 과제 손실로 바꾸고 해마 없이 신피질 경로 단독으로 예측**해, 정렬이 예측 과제에 어떤 효과를 내는지 확인한다. 브랜치 `exp/nsmt-flif-neo`, 이전 commit `519ddff04`(3단계 태그 `exp/nsmt-flif-neo-20261017`).

**사용자 결정 (10-18):** (1) 비정렬 대조군 = **토큰 독립·반복** — 각 스텝(또는 패치)을 독립 표본으로 보고 같은 입력을 T_s = 4번 반복(해마 방식), 뉴런 상태가 시계열 시간을 따라 이어지지 않음; (2) 예측 읽기 = **펼친 head와 마지막 스텝 막전위 둘 다**(마지막 스텝 읽기는 정렬 켜짐에서만); (3) 단위 = **step(T = 96)과 patch(T = 24) 둘 다**; (4) 기준선 = **선형 기준선(창 정규화 + Linear(96 → H)) 추가**, Hippo-only·논문 원본은 2차 결과 재사용.

**모델 `NeoForecaster`(새 파일 `nsmt_flif_v1/forecasting/neo_only.py`):** 창 정규화된 입력 [B, L, C] → 채널 독립 [B·C, L] → 토큰(step: 한 스텝, P = 1, 96개; patch: P = 8·stride 4·끝 패딩, 24개) → 기존 신피질 부품(`ours.Embedding` Linear–BN–뉴런, `ours.TemporalBlock` Spiking MLP × M; 뉴런 spikeDE LIF / f-LIF). **정렬 켜짐:** 토큰 축 = 스파이킹 시간 축(상태가 시계열 시간을 따라 이어짐). **정렬 꺼짐:** 토큰을 배치로 접고 T_s = 4번 반복, 반복 축 평균. **head:** `flat` = 토큰별 스파이크 [토큰 수 × D]를 펼쳐 Linear → H(NSMT head와 같은 방식); `last` = 마지막 층 뉴런의 마지막 스텝 막전위 [D]를 Linear → H(뉴런이 과거를 기억해야만 예측 가능; 막전위는 `neo_only.py`의 얇은 하위 클래스가 `integrate`의 상태를 기울기와 함께 보관, 공유 `neurons.py`는 불변). 창 정규화 되돌림 → [B, H, C]. 손실은 L1 과제 손실만(보조 손실·디코더·해마 없음). 선형 기준선 `LinearForecaster`(같은 파일).

**실험 설계:** 단위 {step, patch} × 뉴런 {LIF, f-LIF(α 0.5, τ 2, pred, h 1, 전체 이력)} × 구성 {정렬 켜짐 + flat, 정렬 꺼짐 + flat, 정렬 켜짐 + last} = 12 조건 × ETTh2/ETTm2 × H96/H720 × seed 42/7/2026 = 144 run + 선형 12 run = **156 run**. 이름 `neo_<unit>_<on|off>_<flat|last>_<lif|flif>`, `linear`. 하이퍼파라미터는 논문 Table 13의 D·M·lr·bs, 학습 규칙은 2차와 같음(patience 10, 최고 검증 가중치로 판정, 마지막 가중치는 보고). suite `flif-v1-s4`. 기억 측정은 정렬 켜짐 조건만(토큰 단위). 미래 구간 미사용.

**판정 (본 학습 전 사전 고정 항목에서 확정; 같은 seed끼리 짝, 셀 = 데이터 × H 4칸):** R1 정렬 효과 — 같은 단위·뉴런·flat에서 켜짐 vs 꺼짐, 4칸 중 ≥ 3칸 낮고 평균 ≤ −1%; R2 단위 효과 — 정렬 켜짐에서 step vs patch, 같은 기준; R3 뉴런 효과 — 정렬 켜짐에서 f-LIF vs LIF, ≥ 3칸·평균 ≤ −0.5%; R4(보고) — 신피질 단독 조건 vs hippo_only(T = 24)·병렬 base·선형 기준선, last vs flat, 에너지.

**점검 계획:** 기존 c1–c9 유지 + c10(출력 모양·모듈 구성, 정렬 켜짐의 인과성과 정렬 꺼짐의 토큰 독립성을 smoke로 학습된 모델에서 — 발화율이 낮으면 실패, LIF = f-LIF(α=1) 비트 동일). smoke 13개(12 조건 + 선형)로 run당 시간을 재서 본 학습 예상 시간을 사전 고정 항목에 적는다.

---

## 2026-10-18 17:33 KST — 4단계 구현·점검 52/52·smoke 13/13, 본 학습 사전 고정 (156 run) — tmux에서 시작

**코드 (`nsmt_flif_v1/forecasting/`):** `neo_only.py`(`NeoForecaster`, `LinearForecaster`; 마지막 막전위는 `LIFKeep`/`FLIFKeep` 하위 클래스가 `integrate`의 상태를 기울기와 함께 보관, `neurons.py` 불변), `model.py`(`LOAD_MODEL['neoOnly']`, `['linear']`, 체크포인트 이름 선택 지원), `config.py`(`--neo_unit {step,patch}`, `--align {on,off}`, `--align_Ts`(기본 4), `--neo_readout {flat,last}`; 부적절한 조합 거부; 실행 폴더 이름에 짧은 접미사 `+no+<s|p><1|0><f|l>[T_s]+<neuron>-a<α>` — 최악 231바이트), `scripts/run_ett.sh`(`COND=neo_<unit>_<on|off>_<flat|last>_<lif|flif>`, `COND=linear`), `ett_future.py`·`neo_memory_probe.py`(실행 설정의 모델로 로드; 이전에는 `myModel` 고정), `make_post_queues.py --only`(정렬 켜짐 run만 기억 측정), `summarize_flif.py --stage4`(R1–R4), `scripts/{make_queue_s4.sh, stage4_driver.sh}`.

**점검 (`results/checks/check_flif.txt`, 52/52):** c1–c9 그대로. **c10** — 12가지 구성의 출력 [B, H, C]와 모듈 구성(신피질·head, patch는 끝 패딩 포함); LIF = f-LIF(α=1): flat은 예측 비트 동일, last는 스파이크 비트 동일·예측 차이 1.2e-7(막전위의 float32 합산 순서 차이; 처음에는 비트 동일을 요구해 실패했고, 측정으로 원인을 확인한 뒤 기준을 고침); smoke로 1 epoch 학습한 모델에서 **정렬 켜짐 인과성**(step: 스텝 j 이후를 바꾸면 j 이전 출력 불변, 토큰 j 스파이크 16% 변화, 발화율 0.049; patch: 22%, 0.097)과 **정렬 꺼짐 토큰 독립성**(토큰 j를 바꾸면 그 토큰만 바뀌고 나머지 95/23개 토큰은 불변). 계획의 발화율 하한 0.05는 0.02로 낮췄다 — step 모델의 1 epoch 발화율이 0.049였고, "토큰 j에서 스파이크가 실제로 바뀜"이 빈 통과를 막는 조건이기 때문이다(판단).

**smoke (`results/smoke-s4-20261018/raw.txt`, ETTh1 H96 seed 42, 1 epoch, GPU당 2개; 실험 아님):**

| 조건 | test MSE | 총 에너지 µJ | 신피질 발화율 | 파라미터 | 시간 s |
|---|---|---|---|---|---|
| neo_step_on_flat_flif / lif | 0.443225 / 0.421125 | 3.28 / 1.62 | 0.052 / 0.062 | 297,184 | 99 / 59 |
| neo_step_on_last_flif / lif | 0.674608 / 0.656838 | 3.30 / 1.64 | 0.065 / 0.079 | 5,344 | 92 / 58 |
| neo_step_off_flat_flif / lif | 0.433719 / 0.448674 | 15.70 / 15.59 | 0.052 / 0.068 | 297,184 | 27 / 21 |
| neo_patch_on_flat_flif / lif | 0.423056 / 0.422615 | 0.84 / 0.59 | 0.068 / 0.062 | 76,224 | 34 / 29 |
| neo_patch_on_last_flif / lif | 0.651695 / 0.654477 | 0.89 / 0.65 | 0.054 / 0.053 | 5,568 | 34 / 31 |
| neo_patch_off_flat_flif / lif | 0.405105 / 0.405095 | 4.67 / 4.63 | 0.078 / 0.091 | 76,224 | 22 / 20 |
| linear | 0.429054 | 0.30 | – | 9,312 | 11 |

13개 모두 학습·최고 검증 test·에너지 열까지 지난다. 처음 smoke에서 선형 기준선이 `train.py`가 읽는 `pred_len` 속성이 없어 실패했고(SKIP 줄이 `raw.txt`에 남아 있음), 속성을 추가해 다시 돌렸다. 1 epoch MSE는 판단 근거가 아니다.

**본 학습 (사전 고정):** suite `flif-v1-s4`, `scripts/make_queue_s4.sh`(156줄, 느린 조건 먼저) — 12 조건 + linear × ETTh2/ETTm2 × H96/H720 × seed 42/7/2026. 학습 규칙은 2차와 같음(patience 10, 최대 epoch 논문 값, 판정은 최고 검증 가중치, 마지막 가중치는 `summary_lastweights.md`). 참조는 2차 `flif-v1-s2p10`(hippo_only T = 24, 병렬 base). 실행: tmux `flif_s4`, `scripts/stage4_driver.sh 0,1,2,3,0,1,2,3,0,1,2,3`(**GPU당 3개** — 가장 느린 step·정렬 켜짐·f-LIF가 파이썬 루프 위주라 동시 실행으로 처리량을 늘림; 결과는 결정적이라 동시 실행과 무관), 학습 → 정렬 켜짐 run의 기억 측정(최고 검증 가중치, 512창) → 요약. **예상 10–14시간**(smoke 기준 ETTm2에서 step·f-LIF는 epoch당 약 5분).

**판정 (고정; 같은 seed끼리 짝, 셀 = 데이터 × H 4칸):**
- **R1 정렬 효과:** 같은 단위·뉴런·flat에서 정렬 켜짐 vs 꺼짐 — 4칸 중 ≥ 3칸 낮고 평균 ≤ −1% (단위·뉴런 4가지 각각).
- **R2 단위 효과:** 정렬 켜짐에서 step(T = 96) vs patch(T = 24) — 같은 기준(뉴런·head 4가지 각각).
- **R3 뉴런 효과:** 정렬 켜짐에서 f-LIF vs LIF — 4칸 중 ≥ 3칸 낮고 평균 ≤ −0.5% (단위·head 4가지 각각).
- **R4 (보고만):** 각 신피질 단독 조건 vs hippo_only(T = 24)·병렬 base·linear; last vs flat; 에너지; 기억 측정(마지막 12토큰만 남길 때 오차 증가).
- 탐색 단계이므로 통과는 확증이 아니다.

**commit:** 이 항목·코드·점검·smoke 결과를 담은 commit을 push한 뒤 시작한다. 결과는 다음 항목.

---

## 2026-10-18 23:16 KST — 4단계 결과 (신피질 단독 예측, 156 run, 최고 검증 가중치): **R1 정렬 효과 4/4 불통과(정렬이 오히려 평균 +0.5–2.0% 나쁨), R2 단위 효과 4/4 불통과, R3 f-LIF > LIF 2/4 통과(마지막 가중치로는 0/4)**; 마지막 막전위 읽기의 기억 측정에서 처음으로 f-LIF의 긴 기억이 뚜렷이 보임 — 태그 `exp/nsmt-flif-neo-20261018`

**구분:** 사전 고정한 4단계 **탐색**의 완료 기록. 코드·사전 고정 commit `51d019695`. 이 항목이 속한 commit은 태그 `exp/nsmt-flif-neo-20261018`로 식별한다.

**실행:** tmux `flif_s4`, `scripts/stage4_driver.sh 0,1,2,3,0,1,2,3,0,1,2,3`(GPU당 3개): 학습 17:33–22:50 **156/156 완료·실패 0**(가장 느린 step·정렬 켜짐·f-LIF는 ETTm2 H96에서 run당 135–150분), 기억 측정 96개(정렬 켜짐 run, 최고 검증 가중치, 512창) 22:50–23:09, 요약 `results/flif-v1-s4/{summary.md, summary_lastweights.md}`(2차 suite와 합쳐 계산). 산출물: `results/flif-v1-s4/{raw.txt, memory_probe_bestval/}`, 실행별 `log/flif-v1-s4/<DS>/261018/<run>/log/…`(Git), checkpoint·stdout(로컬).

### test MSE (최고 검증 가중치, seed 3개 평균; ETTh2 H96 / H720 / ETTm2 H96 / H720)

| 조건 | f-LIF | LIF |
|---|---|---|
| step·정렬 켜짐·flat | 0.301492 / 0.442... ※ / 0.179136 / 0.402691 | 0.300828 / 0.440226 / 0.178907 / 0.402521 |
| step·정렬 꺼짐·flat | 0.301396 / 0.433858 / 0.179241 / 0.402243 | 0.301024 / 0.430462 / 0.179874 / 0.400390 |
| patch·정렬 켜짐·flat | 0.299605 / 0.422832 / 0.179561 / 0.406597 | 0.305840 / 0.430607 / 0.180011 / 0.406065 |
| patch·정렬 꺼짐·flat | 0.297340 / 0.417887 / 0.178640 / 0.407099 | **0.294910 / 0.417563 / 0.177503** / 0.407751 |
| step·정렬 켜짐·last | 0.320300 / 0.443... ※ / 0.199075 / 0.416518 | 0.319469 / 0.443844 / 0.203816 / 0.421695 |
| patch·정렬 켜짐·last | 0.318274 / 0.443448 / 0.197733 / 0.416711 | 0.314976 / 0.437... ※ / 0.192977 / 0.415652 |
| 선형 기준선 | **0.291515** / 0.422... ※ / 0.182854 / 0.407828 | |
| (참조) hippo_only T = 24, 2차 | 0.285518 / 0.411191 / 0.173930 / 0.401147 | |

※ 22:45 브리핑 시점에 seed 2개 이하였던 칸; 최종 3-seed 값은 `summary.md`의 표가 기준이다(판정은 최종 값으로 계산됨).

### 사전 고정 판정 (`summary.md` "stage 4")
- **R1 정렬 효과 — 4/4 불통과.** 정렬 켜짐 vs 꺼짐(flat): step·LIF +0.55%(2/4칸 낮음), step·f-LIF +0.49%(1/4), patch·LIF +1.96%(1/4), patch·f-LIF +0.58%(1/4). **정렬을 켠 쪽이 평균적으로 나쁘고**, 특히 ETTh2 H720(step +1.9–2.3%, patch +1.2–3.1%)과 patch·ETTh2 H96(+3.7% LIF)에서 그렇다. 에너지는 정렬 켜짐이 0.06–0.11배(꺼짐은 토큰마다 4번 반복).
- **R2 단위 효과 — 4/4 불통과.** step(T = 96) vs patch(T = 24): LIF·flat −0.22%(3/4칸, 평균 기준 미달), f-LIF·flat +0.99%, LIF·last +2.48%, f-LIF·last +0.32%. step은 에너지 2.1–3.5배.
- **R3 f-LIF vs LIF — 2/4 통과(최고 검증 가중치).** step·last −0.84%(3/4칸; ETTm2 H96 −2.33%, H720 −1.23%), patch·flat −0.99%(3/4칸; ETTh2 −2.0/−1.8%) **통과**; step·flat +0.20%(0/4), patch·last +1.27%(0/4) 불통과. **마지막 가중치로는 4가지 모두 불통과**(step·last −0.57%이지만 2/4칸, patch·flat +0.04%).
- **R4 (보고):** 신피질 단독 최선(patch·정렬 꺼짐·LIF)이 hippo_only보다 +2.13%(0/12), 논문 base보다 +1.44%, 선형보다 −0.64%(8/12). 정렬 켜짐 flat은 hippo_only보다 +3.1–4.1%, last는 +7.8–10.5%. last vs flat +3.6–6.4%. 선형 기준선 자체는 hippo_only보다 +2.81%.

### 기억 측정 — 마지막 12토큰만 남길 때 오차 증가 (최고 검증 가중치)

| 조건 | ETTh2 | ETTm2 |
|---|---|---|
| step·정렬 켜짐·last f-LIF / LIF | **+0.3% / +0.0%** | **+11.1% / +0.0%** |
| patch·정렬 켜짐·last f-LIF / LIF | +0.3% / −0.0% | +3.6% / +0.0% |
| step·정렬 켜짐·flat f-LIF / LIF | +15.5% / +17.8% | +38.5% / +42.8% |
| patch·정렬 켜짐·flat f-LIF / LIF | +7.6% / +6.6% | +19.8% / +18.0% |

**마지막 막전위 읽기에서 LIF는 12토큰보다 오래된 입력을 지워도 예측이 전혀 바뀌지 않는다(0.0%)** — τ = 2 LIF의 막전위는 12스텝이면 0.5¹² ≈ 2×10⁻⁴로 줄어 사실상 잊는다. **f-LIF는 ETTm2에서 +11.1%(step)·+3.6%(patch) 바뀐다** — 마지막 막전위가 12토큰보다 오래된 입력을 실제로 담고 예측에 쓴다. 1–4단계를 통틀어 **f-LIF의 긴 기억이 뉴런 수준에서 예측에 쓰인다는 첫 뚜렷한 증거**다(step·last의 R3 통과와 같은 방향). 단 ETTh2에서는 둘 다 거의 0이고, flat head는 토큰을 직접 읽으므로 두 뉴런 모두 크게 바뀐다(이 경우 측정은 기억이 아니라 "입력을 지운 효과").

### 해석
1. **신피질 단독 예측에서 "스파이킹 시간 = 시계열 시간" 정렬은 예측을 개선하지 않는다.** 토큰을 독립으로 처리하고(정렬 꺼짐) 위치별 head가 시간을 다루게 하는 쪽이 같거나 낫다. 원 시계열 한 스텝 단위(T = 96)로 더 촘촘히 정렬해도 마찬가지다(R2). 1–3단계 결과(해마와 결합 시 신피질 내용 미사용, 직렬 정렬 임베딩 = 평범한 임베딩)와 일관된다.
2. **f-LIF의 장점은 "뉴런이 과거를 운반해야만 하는" 설정에서만 나타난다.** 마지막 막전위만 읽을 때 f-LIF는 LIF가 완전히 잊는 12토큰 이전 정보를 쓰고(ETTm2), 예측도 LIF보다 낫다(step·last −0.84%). 그러나 그 설정 자체가 flat head보다 3–14% 나빠, 실용적 이득으로는 이어지지 않는다.
3. 정렬은 에너지 면에서는 반복(꺼짐)보다 10배 이상 싸다(0.06–0.11배) — 성능이 같다면 에너지 이점은 있다. 정렬 켜짐 flat은 창당 0.9–6.9 µJ로 hippo_only(58–73 µJ)의 2–10%이지만 MSE는 +3–4%.
4. R3의 두 통과는 마지막 가중치로는 사라진다(3단계 Q3와 같은 양상) — 가중치 선택에 민감한 약한 차이다.

### 한계·not run
3 seed·2 데이터셋의 방향 판정(검정 없음). 정렬 꺼짐의 반복 횟수는 T_s = 4 하나. last 읽기는 마지막 층 막전위 하나(여러 층·여러 스텝 읽기 not run). α 0.5 하나. 미래 구간 미사용. 창 너머 기억(의도 2)은 이번 범위 밖 — 이번 결과는 창 안 96스텝에서도 f-LIF가 LIF보다 오래 기억함을 보였으므로, 창 너머 기억 모듈(긴 저해상도 이력을 신피질 시간 축에 정렬)의 근거가 된다.

### 결론과 다음
**정렬 자체의 예측 이득은 없음(R1·R2 불통과).** f-LIF의 긴 기억은 마지막 막전위 읽기에서 처음으로 뚜렷하게 측정됐다. 다음 선택지(사용자 결정 필요): (a) **의도 2 — 창 너머 장기 기억**: 신피질 시간 축에 긴 저해상도 이력(앞선 여러 창)을 정렬해 넣고 마지막 막전위(또는 소수 스텝)로 읽어, f-LIF의 긴 기억이 창 너머 정보를 운반하는지 시험(이번 측정이 직접 근거); (b) f-LIF α 탐색(0.3–0.9)을 마지막 막전위 읽기에서 — 기억 길이와 성능의 관계; (c) 정렬 켜짐의 에너지 이점(창당 수 µJ)을 살리면서 성능 손실(+3–4%)을 줄이는 head·학습 조정.

**같은 commit:** 감사 85(10-17 23:11, 기존 판정 확인 기록)·86(10-18 17:41, 이 계열의 HEAD 변경 확인) — 둘 다 새 판단 근거 없음, 조치 없음(감사 문서 반영).

---

## 2026-10-18 23:17 KST — 정정: 4단계 결과 항목의 표에 남은 임시 값 4칸 (태그 `exp/nsmt-flif-neo-20261018`가 가리키는 commit `b01f9bdf6`)

직전 항목의 "test MSE" 표에 22:45 브리핑 시점의 임시 값(seed 2개 이하, "※" 표시) 4칸이 남은 채로 commit·태그·push됐다. 임시 값을 최종 값으로 바꾸는 스크립트가 표가 아니라 마지막 소제목 이후 부분만 처리했기 때문이다(내 실수; 스크립트는 그 부분에 남은 표시가 없다는 것만 확인했다). **판정(R1–R4)과 `results/flif-v1-s4/summary.md`는 처음부터 최종 3-seed 값으로 계산됐으므로 결론은 바뀌지 않는다.** 공개한 태그는 옮기지 않고 이 정정으로 바로잡는다. 최종 값(ETTh2 H720 칸, seed 3개 평균 ± 표준편차):

| 조건 | 직전 항목의 표시 | 최종 값 |
|---|---|---|
| step·정렬 켜짐·flat·f-LIF | 0.442... ※ | **0.442058** ±0.0057 |
| step·정렬 켜짐·last·f-LIF | 0.443... ※ | **0.443530** ±0.0001 |
| patch·정렬 켜짐·last·LIF | 0.437... ※ | **0.437656** ±0.0005 |
| 선형 기준선 | 0.422... ※ | **0.420805** ±0.0015 |

나머지 칸은 모두 최종 값이었다. 재발 방지: 기록 항목을 commit하기 전에 파일 전체에서 임시 표시(※, "...", "?")를 검사한다.

---

## 2026-10-19 02:05 KST — 5단계 설계·구현·사전 고정: MIT-BIH 분류에서 신피질 경로 LIF → f-LIF (원저자 ECG 실험 코드 기준), 점검 10/10, smoke 7/7 — 21 run tmux에서 시작

**요청 (2026-10-19, 사용자):** "분류 과제에 대해서는 정렬+f-LIF 네트워크가 어떤 정보를 학습하는 지 궁금해. MIT-BIH 데이터셋에 대하여 `nsmt_base/classification/model.py`의 구조와 학습 프레임워크에서 Neocortex path의 LIF 뉴런만 f-LIF 뉴런으로 교체하고 분류 성능 변화를 관찰해줘." 작업 중 추가 요청: "`nsmt_base/classification/ECG` 경로를 참고하여 너가 수정한 분류 코드를 검토해." (사용자가 01:46에 원저자의 MIT-BIH 실험 코드 `nsmt_base/classification/ECG/`를 추가함.)

**브랜치·기준:** `exp/nsmt-flif-neo`(계속), 기준 commit `f28772380`.

**코드 검토 결과 → 기준 변경.** 처음 수정본은 `nsmt_base/classification/`(UEA용) 모델·학습 코드를 복사해 만들었다. ECG 코드와 비교하니 MIT-BIH 실험과 다른 점이 많아 **폐기하고 ECG 코드 기준으로 다시 만들었다**(폐기본은 학습에 쓰지 않았고 Git에도 넣지 않았다).

| 항목 | UEA 분류 코드 (처음 수정본) | ECG 코드 (채택) |
|---|---|---|
| 패치 임베딩 | 원 신호에 Conv1d(kernel 16, stride 8), 토큰 22개 | 끝을 복제 패딩한 패치(32, stride 16)에 Linear, 토큰 11개 |
| 신피질 임베딩 뉴런의 시간 축 | 같은 입력을 T번 반복한 축 — **정렬 아님** | 토큰 축 — **정렬** (예측 모델과 같음) |
| 신피질 층 | `SpikLinearLayer`(다중 스텝 LIF) | `NeoLayer`(Linear → 전체 시퀀스 BN → 한 스텝씩 도는 LIF; 수동형) |
| 보조 손실의 목표 | 저역 신호의 BN 임베딩 | 원 패치의 저역 성분 (예측 모델과 같음) |
| 입력 모양 | [B, 187, 1] | [B, 1, 187] (ECG 로더) |
| 과제 손실 | CE + label smoothing 0.1 | 클래스 가중 CE(CAL, 논문 App. B.4) |
| 학습 | 내가 임의로 정한 검증 분할·조기 종료·lr 1e-3 | 30 epoch cosine, 마지막 가중치로 test |
| 신피질 제거 대조군 | 없음 | `--no_neo` (교차 주의도 함께 제거) |

**데이터:** Kachuee 5-class 심박(N/S/V/F/Q, 187 샘플, 125 Hz). 논문 App. B.1의 70:30 무작위 분할 파일을 쓴다.
- `5class_mitbih_train_7_187.csv`: 76,612개, 클래스별 [63412, 1946, 5065, 562, 5627], md5 `c2009b3556e23974e5294d6e36513289`.
- `5class_mitbih_test_3_187.csv`: 32,833개, [27176, 833, 2171, 241, 2412], md5 `ccc7248980e020ea127ca8b3d923c309`.
- 위치: `nsmt_base/classification/ECG/data/`(로컬, 3.8 GB, 이번에 `.gitignore`로 제외). 같은 md5의 사본이 `/home/yschoi/CLS_spiking_transformer/data/`에도 있다.
- 전처리 없음(원값 [0, 1]), header 없음, 결측 없음. train과 test에 똑같은 심박은 0개(확인). 무작위 심박 분할이라 같은 환자의 심박이 양쪽에 섞인다(논문과 같음; 환자 간 일반화는 재지 않는다).

**학습 (ECG 프레임워크 그대로; `ECG/scripts/_run_mitbih_3seed.sh`의 설정):**
- 30 epoch, cosine 일정(timm, 6 epoch warmup), bs 512, lr 0.01, AdamW wd 1e-4.
- emb 384, head 8, mlp_ratio 1, 층 1, 신피질 층 2, patch 32(stride 16, 토큰 11개 = T), keep_ratio 0.15, 보조 손실 비중 0.1, 신피질로 가는 과제 기울기 몫 0.5.
- 클래스 가중 CE: 가중치 [1.0, 3.4839, 2.5273, 4.7259, 2.4221] (= max(1, log(n_max / n_c))).
- 매 epoch의 "val" 열은 test 파일로 계산된다(원 코드). cosine 일정이라 조기 종료·가중치 선택이 없어서 test로 고르는 것은 없다. **마지막 epoch 가중치로 test** 하므로 별도 검증 분할은 필요 없다.

**코드 (`nsmt_flif_v1/classification/`; `ECG/`의 model·train·test·config·load_model·dataloader·utils·layers·positional을 복사해 수정):**
- `layers.py`: `SpikLinearLayer(neuron=)`, `NeoNeuron`, `build_neo_neuron` (예측 코드와 같은 어댑터).
- `model.py`: `Embedding(neuron=)`로 encoding_neo의 LIF 교체(토큰 축), `NeoLayer(neuron=)`(수동형만, 같은 BN 입력을 spikeDE 뉴런이 토큰 축으로 적분), `TemporalBlock(neuron_fn=)`, `Block(self_kv=)`(hippo_only), myModel 옵션 `neo_neuron/neo_where/neo_alpha/fde_*/hippo_only`(맞지 않는 조합은 거부).
- `load_model.py`: ECG 코드의 `from ab4 import myModelAB4` 제거(ab4 절제 모델은 복사하지 않음), 옵션 전달.
- `config.py`: `--neo_neuron --neo_where --neo_alpha --fde_method --fde_step --fde_memory --hippo_only`. 실행 폴더의 seed+조건 단계 이름에 접미사(기본 이름 불변).
- `train.py`: 디버그 스위치(anomaly detection, `CUDA_LAUNCH_BLOCKING`)를 기본으로 끔(`NSMT_DEBUG=1`이면 켬). 결과가 비트 동일함을 c2로 확인했고, 속도 때문이다.
- `test.py`: 클래스별 F1, confusion matrix, 뉴런 고유 에너지 열, syops에 spikeDE 뉴런 hook. 원래 열 뒤에 덧붙인다.
- `energy.py`: 예측 코드 복사 + 한 스텝씩 도는 LIF(ECG `NeoLayer`) 기록. 이것이 없으면 base의 신피질 뉴런 에너지가 빠진다.
- `neurons.py`: 예측 코드와 바이트 동일(c8).
- 새 파일: `check_cls.py`, `cls_analysis.py`, `summarize_cls.py`, `scripts/{run_mitbih.sh, make_queue_cls.sh, run_analysis.sh, cls_driver.sh}`.
- 참조 코드 `nsmt_base/classification/ECG/`(사용자가 추가한 원저자 코드 27개 파일)를 이 commit에 함께 기록한다. 데이터 폴더는 제외.

**점검 10/10 (`nsmt_flif_v1/classification/results/checks/check_cls.txt`):**
- c1 기본값 = ECG 코드: 초기 파라미터 62개, AdamW 3스텝 뒤 파라미터, 학습·test 출력이 모두 비트 동일.
- c2 디버그 스위치를 꺼도 base·f-LIF 모두 파라미터와 test 출력이 비트 동일.
- c3 spikeDE LIF = f-LIF(α = 1): 신피질 스파이크 비트 동일(발화율 0.30 / 0.28), 출력 차이 0.
- c4 해마 뉴런은 모든 조건에서 spikingjelly LIF. 신피질 뉴런은 조건대로 바뀐다.
- c5 신피질의 토큰 축 인과성(세 뉴런 모두): 토큰 j를 바꾸면 j 이전 출력은 그대로이고 j 이후는 바뀐다. 초기 가중치에서는 신피질이 발화하지 않아 검사가 성립하지 않으므로, 고정 난수로 입력 가중치를 키워 발화율 0.13–0.24에서 검사했다.
- c6 no_neo·hippo_only: 신피질 모듈에 기울기 없음. hippo_only만 교차 주의를 쓴다.
- c7 ECG 로더: 배치 [512, 1, 187], 클래스 수와 CAL 가중치가 파일과 일치.
- c8 `neurons.py` 바이트 동일. c9 에너지 기록기: 모든 뉴런이 T = 11로 기록됨(신피질 3층, 해마 8층). c10 7개 조건의 실행 폴더가 서로 다르고, base 이름은 ECG 규칙과 같음.
- 처음 실행에서 c3·c5는 신피질이 발화하지 않아 검사가 성립하지 않았고, c6은 비교 조건(출력이 달라야 함)이 초기 가중치에서 성립하지 않아 실패했다. 발화하도록 가중치를 다시 뽑고, c6은 "교차 주의 파라미터가 기울기를 받는가"로 바꿨다.

**smoke (`results/smoke-cls-20261019/raw.txt`, seed 42, 1 epoch, GPU당 2개; 실험 아님, 1 epoch 값은 판단 근거가 아님):**

| 조건 | 정확도 | macro-F1 | 시냅스 µJ | 총 µJ (FFT / 직접 합) | 신피질 발화율 | 시간 s |
|---|---|---|---|---|---|---|
| base (ECG 모델) | 0.879176 | 0.448076 | 16.08 | 20.53 / 20.53 | 0.0862 | 61 |
| neo_lif_both | 0.932842 | 0.600014 | 16.14 | 20.61 / 20.61 | 0.0839 | 63 |
| neo_flif_both | 0.923918 | 0.614389 | 15.99 | 20.56 / 20.80 | 0.0756 | 70 |
| neo_lif_mlp | 0.911857 | 0.543118 | 16.16 | 20.65 / 20.65 | 0.0731 | 41 |
| neo_flif_mlp | 0.940974 | 0.662233 | 15.95 | 20.50 / 20.65 | 0.0879 | 54 |
| no_neo | 0.918801 | 0.566698 | 10.87 | 12.52 / 12.52 | – | 33 |
| hippo_only | 0.871075 | 0.430451 | 18.18 | 22.52 / 22.52 | – | 53 |

7개 모두 학습·test·에너지 열까지 지난다. 분석 스크립트도 smoke 체크포인트 3개(base, neo_flif_both, no_neo)로 시험했다(`results/smoke-cls-20261019/analysis/`). 분석용 forward가 모델의 출력과 같은지 매번 확인하고, 다르면 멈춘다.

**본 학습 (사전 고정):** suite `flif-v1-cls`, 21 run = 7 조건 × seed 42 / 7 / 2026 (`scripts/make_queue_cls.sh`).

| 조건 | 신피질 뉴런 |
|---|---|
| base | ECG 모델 그대로: 임베딩은 spikingjelly 다중 스텝 LIF, `NeoLayer` 2개는 한 스텝 LIF |
| neo_lif_both / neo_flif_both | spikeDE LIF / f-LIF(α 0.5, τ 2, pred, h 1, 전체 이력)를 임베딩과 `NeoLayer` 2개 모두에 |
| neo_lif_mlp / neo_flif_mlp | `NeoLayer` 2개만 교체 (임베딩은 spikingjelly LIF) — 결정 1의 두 위치 비교 |
| no_neo | ECG 프레임워크의 신피질 제거 (교차 주의 없음) |
| hippo_only | 결정 7: 신피질 제거, 교차 주의의 key/value = 해마 |

실행: tmux `flif_cls`, `scripts/cls_driver.sh 0,1,2,3,0,1,2,3`(GPU당 2개). 순서는 학습 → 21개 run 분석(`cls_analysis.py`) → 요약(`summarize_cls.py`). 예상 1–1.5시간.

**판정 (고정; test macro-F1, 마지막 가중치, 같은 seed끼리 짝):** A가 B보다 "좋음"은 평균 차이 ≥ +0.5%p이고 3 seed 중 2개 이상에서 A > B인 경우다. "나쁨"은 평균 ≤ −0.5%p이고 2개 이상에서 A < B인 경우다. 그 밖은 "뚜렷한 차이 없음", seed가 빠지면 "미완"이다.
- **Q1 (주 질문):** f-LIF vs spikeDE LIF — both, mlp 각각.
- **Q2:** f-LIF vs ECG 모델(base) — both, mlp 각각.
- **Q3 신피질 기여:** base vs no_neo, base vs hippo_only.
- 정확도는 같은 규칙으로 보고만 한다. 에너지(시냅스 + 뉴런 식 60/64, 직접 합)도 보고만 한다.
- **분석 (보고만, 미리 정의):**
  - A1 replay: 해마가 읽는 신피질 출력을 다른 심박 / 같은 클래스 심박 / 다른 클래스 심박 / 전부 0 / 전부 1로 바꿨을 때 macro-F1 변화.
  - A2 선형 probe: 원 심박, 신피질 임베딩 스파이크, 신피질 출력 스파이크, 토큰별 발화율, 해마 head 입력에서 클래스를 얼마나 읽을 수 있나.
  - A3 토큰 축 기억: 신피질 입력 토큰 하나를 다른 심박의 것으로 바꿨을 때, d 토큰 뒤 신피질 스파이크가 바뀌는 비율과 예측이 바뀌는 비율.
  - A4 클래스별·토큰별 신피질 발화율.
- **참고값:** 원저자 스크립트 주석의 수동형 신피질 macro-F1 0.9143(3 seed; 다른 서버의 결과라 로그는 확인하지 못함). 논문 Table 5는 정확도 98.45, F1 91.91, 19.05 µJ.
- 탐색 단계(3 seed)이므로 통과는 확증이 아니다.

**환경:** `snn_recall`(Python 3.10, torch 1.12.0+cu113, spikingjelly cupy), RTX A6000 4장.

**commit:** 이 항목·코드·점검·smoke 결과·ECG 참조 코드를 담은 commit을 push한 뒤 시작한다. 결과는 다음 항목.

---

## 2026-10-19 03:00 KST — 5단계 결과 (MIT-BIH, 21 run, 마지막 가중치): **Q1 f-LIF vs spikeDE LIF 뚜렷한 차이 없음(both −0.02%p, MLP만 −0.03%p), Q2 f-LIF vs ECG 모델 뚜렷한 차이 없음, Q3 신피질 기여: no_neo보다 +1.18%p 좋음(3/3), 그러나 hippo_only와는 차이 없음(−0.25%p)**; 학습된 모델은 심박마다 다른 신피질 출력을 실제로 쓴다 — 태그 `exp/nsmt-flif-neo-20261019`

**구분:** 사전 고정한 5단계 **탐색**(3 seed)의 완료 기록. 코드·사전 고정 commit `da14fc7a8`. 이 항목이 속한 commit은 태그 `exp/nsmt-flif-neo-20261019`로 식별한다.

**실행:** tmux `flif_cls`, `scripts/cls_driver.sh 0,1,2,3,0,1,2,3`(GPU당 2개). 학습 02:06–02:56 **21/21 완료·실패 0**, 모두 30 epoch(마지막 학습률 0). run당 시간은 no_neo 387–443 s, hippo_only 664–986 s, base 924–990 s, spikeDE LIF 1091–1227 s, f-LIF 1208–1498 s. 분석 21개 02:56–02:58(실패 0), 요약 `nsmt_flif_v1/classification/results/flif-v1-cls/summary.md`. 산출물은 `results/flif-v1-cls/{raw.txt, runs.csv, conditions.csv, analysis/}`와 실행별 `log/flif-v1-cls/MITBIH/261019/<run>/<seed+조건>/log/…`(Git). checkpoint·TensorBoard·stdout은 로컬이다.

### 성능과 에너지 (test 32,833개, 3 seed 평균 ± 표준편차, %)

| 조건 | 정확도 | macro-F1 | F1 S | F1 V | F1 F | 총 에너지 µJ (FFT / 직접 합) | 신피질 발화율 |
|---|---|---|---|---|---|---|---|
| ECG 모델 (base) | 98.41 ± 0.03 | 91.58 ± 0.06 | 84.31 | 95.65 | 79.89 | 23.86 / 23.86 | 0.093 |
| spikeDE LIF, both | 98.39 ± 0.03 | 91.42 ± 0.29 | 83.77 | 95.73 | 79.72 | 23.08 / 23.08 | 0.114 |
| f-LIF, both | 98.35 ± 0.07 | 91.39 ± 0.42 | 83.11 | 95.72 | 80.18 | 23.43 / 23.67 | 0.106 |
| spikeDE LIF, MLP만 | 98.38 ± 0.02 | 91.45 ± 0.23 | 83.69 | 95.72 | 79.90 | 23.73 / 23.73 | 0.114 |
| f-LIF, MLP만 | 98.39 ± 0.04 | 91.42 ± 0.20 | 84.08 | 95.60 | 79.43 | 23.50 / 23.66 | 0.107 |
| no_neo | 98.13 ± 0.07 | 90.40 ± 0.34 | 79.95 | 95.40 | 78.88 | 13.03 / 13.03 | – |
| hippo_only | 98.43 ± 0.04 | **91.83 ± 0.23** | 84.01 | 95.90 | 81.23 | 26.02 / 26.02 | – |

- **재현 확인:** base는 논문 Table 5(정확도 98.45, F1 91.91, 19.05 µJ)와 원저자 스크립트 주석(macro-F1 0.9143)에 가깝다. base의 시냅스 에너지는 19.06 ± 0.18 µJ로 논문 값과 같다(위 표의 "총 에너지"는 여기에 뉴런 고유 에너지를 더한 값).
- 클래스별 F1 Q는 모든 조건에서 98.7–98.9%다(`summary.md`).

### 사전 고정 판정 (macro-F1, 같은 seed끼리 짝, %p)

| 질문 | A − B (seed 42 / 7 / 2026) | 평균 | 판정 |
|---|---|---|---|
| Q1 f-LIF − spikeDE LIF, both | +0.19 / −0.04 / −0.22 | −0.02 | 뚜렷한 차이 없음 |
| Q1 f-LIF − spikeDE LIF, MLP만 | −0.08 / +0.25 / −0.26 | −0.03 | 뚜렷한 차이 없음 |
| Q2 f-LIF − ECG 모델, both | +0.22 / −0.51 / −0.29 | −0.19 | 뚜렷한 차이 없음 |
| Q2 f-LIF − ECG 모델, MLP만 | −0.05 / −0.10 / −0.33 | −0.16 | 뚜렷한 차이 없음 |
| Q3 ECG 모델 − no_neo | +0.86 / +1.29 / +1.40 | +1.18 | **좋음** |
| Q3 ECG 모델 − hippo_only | −0.42 / −0.25 / −0.07 | −0.25 | 뚜렷한 차이 없음 |

- 정확도로는 6개 비교 모두 "뚜렷한 차이 없음"이다(base − no_neo +0.28%p로 기준 0.5%p 미달).
- **해석:** no_neo는 신피질과 함께 교차 주의 층을 통째로 없앤다. 신피질 없이 교차 주의를 해마 자신에게 거는 hippo_only는 base만큼 좋다(수치상 +0.25%p). 따라서 no_neo 대비 이득은 **교차 주의 층에서 오고, 신피질이 주는 key/value는 해마가 스스로 대신할 수 있다**.
- **(참고, 사전 고정 아님) 원래 통과 기준 (2) — hippo-only 대비:** f-LIF both는 macro-F1 −0.44%p(−0.19 / −0.75 / −0.36), 총 에너지 0.90배다. f-LIF MLP만은 −0.41%p, 0.90배다. "성능이 더 좋음"도 "성능은 비슷하고 에너지가 훨씬 좋음"도 아니어서 기준 (2)를 만족하지 않는다.

### 정렬 + f-LIF 신피질이 학습한 것 (분석, 사전 정의, 보고만; `summary.md` A1–A4)

**A1 — 해마는 심박마다 다른 신피질 출력을 실제로 쓴다.** 학습된 모델에서 해마가 읽는 신피질 출력을 바꾸면 macro-F1이 크게 떨어진다 (%p, 3 seed 평균).

| 조건 | 다른 심박의 것 | 같은 클래스 심박 | 다른 클래스 심박 | 전부 0 | 전부 1 |
|---|---|---|---|---|---|
| ECG 모델 | −32.95 | −13.50 | −38.16 | −66.62 | −64.05 |
| spikeDE LIF, both | −18.55 | −10.51 | −20.33 | −52.17 | −60.99 |
| f-LIF, both | −20.05 | −11.80 | −21.39 | −42.75 | −51.68 |
| spikeDE LIF, MLP만 | −23.69 | −12.13 | −29.42 | −73.21 | −43.39 |
| f-LIF, MLP만 | −23.15 | −12.55 | −26.86 | −54.60 | −45.39 |

- 예측 과제(Phase A)에서는 다른 창의 신피질 출력으로 바꿔도 ±0.3%였다. 분류에서는 반대로 심박마다 다른 내용이 쓰인다.
- 같은 클래스 심박의 것으로 바꾸면 덜 떨어진다(−10.5 ~ −13.5). 다른 클래스 심박의 것이면 더 떨어진다(−20 ~ −38). 신피질 출력에는 클래스 정보와 심박 고유의 정보가 함께 담겨 있다.
- 다만 hippo_only가 같은 성능을 내므로, 이 의존은 "신피질이 없으면 안 된다"가 아니라 "신피질과 함께 학습한 모델이 신피질에 의존하게 되었다"는 뜻이다.

**A2 — 신피질 스파이크에서 클래스를 선형으로 읽는 정도** (클래스 균형 로지스틱 회귀, 학습은 클래스당 최대 1,000개, test macro-F1 %).

| 조건 | 원 심박 | 신피질 임베딩 스파이크 | 신피질 출력 스파이크 | 토큰별 발화율(11개 수) | 해마 head 입력 |
|---|---|---|---|---|---|
| ECG 모델 | 47.04 | 61.08 | 65.53 | 35.48 | 87.89 |
| spikeDE LIF, both | 47.04 | 60.08 | 60.16 | 27.84 | 87.31 |
| f-LIF, both | 47.04 | 60.80 | 62.33 | 28.42 | 87.11 |
| f-LIF, MLP만 | 47.04 | 61.41 | 64.26 | 32.15 | 88.04 |
| no_neo / hippo_only | 47.04 | – | – | – | 83.49 / 88.25 |

- 신피질 출력은 원 심박보다 클래스가 선형으로 잘 갈리는 스파이크 부호다(+13 ~ +18%p). 그러나 해마 특징(87–88%)에는 크게 못 미친다.
- 토큰별 발화율만으로는 28–35%다. 클래스 정보는 "얼마나 많이" 발화하는지보다 "어느 뉴런이" 발화하는지에 있다.
- f-LIF와 spikeDE LIF의 차이는 +2.2%p(both)로 작다. ECG 모델의 spikingjelly LIF가 가장 높다(65.5%).
- 이 probe는 클래스 균형으로 학습해 불균형 test에서 N 클래스 오분류가 늘기 때문에 절대값이 낮다. 조건 사이 비교에만 쓴다.

**A3 — 토큰 축 기억: 한 토큰의 정보가 몇 토큰 뒤까지 남나.** 신피질 입력 토큰 하나를 다른 심박의 것으로 바꿨을 때, d 토큰 뒤 신피질 출력 스파이크가 바뀌는 비율(%, 4,096개 심박, 3 seed 평균)이다.

| 조건 | d=0 | d=1 | d=2 | d=5 | d=8 | d=10 | 토큰 0을 바꿀 때 바뀐 예측 |
|---|---|---|---|---|---|---|---|
| ECG 모델 (spikingjelly LIF) | 15.29 | 12.06 | 9.11 | 4.51 | 2.46 | 1.79 | 5.62 |
| spikeDE LIF, both | 9.28 | 9.87 | 6.52 | 1.96 | 0.92 | 0.69 | 2.34 |
| f-LIF, both | 10.88 | 12.96 | 4.13 | 2.05 | 1.26 | 1.11 | 2.47 |
| spikeDE LIF, MLP만 | 10.86 | 9.76 | 6.17 | 1.79 | 0.83 | 0.59 | 3.84 |
| f-LIF, MLP만 | 12.24 | 11.68 | 4.76 | 1.93 | 0.81 | 0.54 | 3.04 |

- 바꾼 토큰보다 앞 토큰의 스파이크는 한 번도 바뀌지 않았다(인과성; 신피질이 있는 15개 run 모두 0).
- both 배치에서 f-LIF는 d ≥ 5에서 spikeDE LIF보다 정보를 더 오래 남긴다(d = 10에서 1.11% vs 0.69%, 1.6배). 발화율(0.106 vs 0.114)로 나눠도 순서는 같다. 그러나 이 차이는 분류 성능으로 이어지지 않았다(Q1).
- MLP만 바꾼 배치에서는 f-LIF의 긴 꼬리가 없다(d = 10에서 0.54% vs 0.59%).
- ECG 모델의 spikingjelly LIF가 가장 멀리 남긴다(d = 10에서 1.79%). 발화율로 나누면 0.19로, f-LIF(0.11)·spikeDE LIF(0.06)보다 크다. 두 LIF는 리셋 방식이 다르다. spikingjelly는 0으로 되돌리고, spikeDE는 θ·s/τ만큼 뺀다.

**A4 — 클래스별·토큰별 신피질 출력 발화율** (%, f-LIF both, 3 seed 평균; 토큰 = 32샘플 패치, stride 16).

| 클래스 | t0 | t1 | t2 | t3 | t4 | t5 | t6 | t7 | t8 | t9 | t10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N | 14.5 | 23.1 | 22.7 | 24.0 | 21.9 | 18.9 | 13.6 | 9.9 | 6.9 | 5.1 | 4.1 |
| S | 15.4 | 24.8 | 26.0 | 23.3 | 23.9 | 21.0 | 16.0 | 12.7 | 9.4 | 7.7 | 7.1 |
| V | 15.3 | 26.2 | 25.2 | 29.5 | 26.9 | 25.5 | 20.4 | 15.3 | 11.9 | 9.5 | 6.8 |
| F | 13.4 | 21.6 | 22.0 | 23.4 | 12.5 | 7.3 | 4.1 | 3.8 | 3.6 | 3.6 | 3.5 |
| Q | 15.3 | 26.4 | 29.9 | 30.0 | 30.0 | 32.2 | 23.4 | 13.2 | 4.5 | 4.1 | 3.4 |

- 신피질은 심박 신호가 있는 앞·중간 토큰에서 많이 발화하고, 0으로 채운 꼬리 쪽에서 줄어든다. 발화가 줄어드는 위치가 클래스마다 다르다. F는 t4 뒤에 거의 멈추고, Q는 t6까지 높고, V·S는 뒤쪽까지 발화가 남는다.
- 세 뉴런(spikingjelly LIF, spikeDE LIF, f-LIF)의 모양은 비슷하다. 첫 토큰 t0의 발화만 spikeDE 뉴런이 낮다(12–15% vs 22%). 원인은 확인하지 않았다.

### 결론
- **MIT-BIH 분류에서 신피질 경로의 LIF를 f-LIF로 바꿔도 분류 성능은 변하지 않는다.** spikeDE LIF 대조군 대비 −0.02 / −0.03%p, ECG 모델 대비 −0.19 / −0.16%p, 에너지도 거의 같다.
- 정렬된 신피질은 심박을 원 신호보다 클래스가 잘 갈리는 스파이크 부호로 바꾼다. 해마는 그 부호를 심박마다 읽어 쓴다(예측 과제와 다름). f-LIF는 토큰 축에서 정보를 조금 더 멀리 나르지만(both 배치), 분류에는 쓰이지 않았다.
- 신피질과 교차 주의를 함께 빼면 macro-F1이 1.18%p 떨어진다. 그러나 교차 주의를 해마 자신에게 걸면 신피질 없이도 같은 성능이다. 이 데이터에서는 신피질이 대체 불가능한 정보를 준다는 증거가 없다.
- 1–4단계 결론(f-LIF는 성능 이득이 없고 기억은 측정 가능)과 같은 방향이다.

### 한계
- 3 seed 탐색이다. seed 간 표준편차가 0.06–0.42%p라 0.5%p 기준보다 작은 차이는 가릴 수 없다.
- 무작위 심박 분할이라 같은 환자의 심박이 train·test에 섞인다. 환자 간 일반화는 재지 않았다.
- 학습 설정은 ECG 프레임워크 값을 그대로 썼다. f-LIF용 조정(α, τ, 학습률)은 하지 않았다.
- 분석 A1–A4는 마지막 가중치 한 시점의 측정이다. A2 probe는 선형이고 클래스 균형 학습이다.
- 원저자 스크립트 주석의 0.9143은 로그를 확인하지 못한 참고값이다.

### 점검
- 사전 점검 10/10(`results/checks/check_cls.txt`, commit `da14fc7a8`). 분석은 매 run에서 분석용 forward와 모델 forward가 같은지 확인했다(21/21 비트 동일, `meta.json`의 `parity`). 인과성 측정값은 신피질이 있는 15개 run 모두 0이다.
- 감사 88(`docs/PROJECT_LOG.md`, 02:11)은 f_lif_pop_v3 추적 감사로 새 판단 근거가 없다. 이 단계와 관련된 지적도 없다.

**commit/tag:** 이 항목·결과·분석·요약을 담은 commit에 태그 `exp/nsmt-flif-neo-20261019`를 붙이고 브랜치와 태그만 push한다.

---

## 2026-10-19 11:12 KST — 6단계 설계·구현·사전 고정: MIT-BIH에서 population f-LIF와 양방향 신피질 (사용자 제안 2가지), 점검 12/12, smoke 4/4 — 12 run tmux에서 시작

**요청 (2026-10-19, 사용자):** "왜 정렬이 효과적이지 못 할까?" 분석 뒤 — "우리가 설계했던 population f-LIF가 도움을 줄 수 있을까? 그리고 양 방향 설계를 더 하는 거야. 지금은 시계열 토큰 원래 순서대로 입력했지만 반대 순서로도 입력하고 두 정보를 합치는 거야." → "두 제안에 대한 실험을 MIT BIH 데이터셋에 대해 시도해주고 결과를 분석해줘."

**브랜치·기준:** `exp/nsmt-flif-neo`(계속), 기준 commit `b842e414a`(5단계 결과).

**배경 (5단계 결과 뒤 사용자 질문에 답한 분석):** 정렬이 효과를 내지 못한 원인을 네 가지로 정리했다. ① 뉴런 기억이 2–3토큰(A3: d=5에서 4.5%, d=10에서 1.8%), ② head·교차 주의가 이미 모든 토큰을 양방향으로 봄(4단계 R1: 정렬 끔이 더 좋음; hippo_only = base), ③ 인과 제약(앞 토큰이 뒤 문맥을 못 씀), ④ 손실이 기억을 요구하지 않음(보조 목표가 같은 토큰). Population f-LIF는 ①을, 양방향은 ③을 건드린다. ②④는 두 제안 모두 그대로 둔다. **예상(사전 기록):** 두 제안 모두 macro-F1 ±0.3%p 안, 즉 판정 기준 미달. 둘 다 기준 미달이면 ①③은 원인이 아니고 ②④가 남는다.

**설계:**
- **Population f-LIF** (`neurons.py`의 `PopulationFLIF`, f_lif_pop_v3의 v3 배치): 한 유닛에 시간상수 4/8/16/32의 가지 4개(리셋 없음, α 0.5·pred·전체 이력), 학습 가중치(초기 1/4)로 섞어 LIF soma(τ 2, θ 1) 하나가 발화. 신피질 임베딩과 `NeoLayer` 2개 모두에 둔다(both). 파라미터 +4,608(soma 혼합 가중치). 주의: f_lif_pop_v3에서 쓴 입력 크기·임계값 보정은 하지 않는다. 앞단 BN의 affine이 크기를 학습할 수 있다고 보고 ECG 설정 그대로 둔다.
- **양방향 신피질** (`--neo_bidir`): 역순 토큰 열을 **별도 파라미터**의 임베딩 + `NeoLayer` 2개(`encoding_neo_rev`, `time_block_rev`)에 통과시키고, 다시 뒤집어 정순 출력과 **OR(원소별 최대)** 로 합친다. OR을 고른 이유: 출력이 0/1로 남아 해마의 key/value 선형층이 AC 연산으로 유지되고(합이면 2가 생겨 MAC로 집계됨), 발화율 ~0.1에서 두 방향이 동시에 발화하는 경우는 ~1%라 잃는 정보가 작다. 신피질 파라미터 2배(1,226,112 → 1,535,616). 보조 손실은 합친 출력으로 계산한다(토큰별 목표는 그대로).
- 둘을 합친 조건과, 양방향의 뉴런 효과를 분리할 spikeDE LIF 양방향 대조군을 둔다.

**조건 (새 suite `flif-v1-cls2`, 4 조건 × seed 42/7/2026 = 12 run; 참조는 5단계 `flif-v1-cls`의 같은 코드 경로·같은 학습 규칙 run):**

| 조건 | 신피질 |
|---|---|
| neo_pop_both | population f-LIF, 정순 |
| bidir_lif_both | spikeDE LIF, 양방향 |
| bidir_flif_both | f-LIF, 양방향 |
| bidir_pop_both | population f-LIF, 양방향 |
| (참조) neo_lif_both, neo_flif_both, base, hippo_only, no_neo | 5단계 run 재사용 (c1: 기본 경로 비트 동일 확인) |

학습은 5단계와 같다(30 epoch cosine, bs 512, lr 0.01, CAL 가중 CE, 마지막 가중치로 test).

**코드 (`nsmt_flif_v1/classification/`):** `layers.build_neo_neuron`에 `pop_flif`(`pop_taus`); `model.py`에 `neo_bidir`, 역방향 모듈, 공통 `neo_forward(neo_in)`(분석 스크립트도 이것을 씀); `config.py`에 `--pop_taus --neo_bidir`와 폴더 접미사 `_neopop_flif-…`, `_bidir`; `load_model.py`; `energy.py`에 population 에너지(우리 규약: 가지 K개의 이력 항(식 64 FFT 또는 직접 합) + 리셋 없는 스텝 항 + soma 혼합 K MAC/스텝 + soma LIF 식 60; 논문에 없는 식이므로 보고용)와 역방향 모듈 접두사; `scripts/run_mitbih.sh`(4 조건), `make_queue_cls.sh`(`CONDS=`), `cls_driver.sh`(`SUITE= CONDS= REF_SUITE=`), `summarize_cls.py --ref_suite`(Q4–Q7); `check_cls.py` c11–c12.

**점검 12/12 (`results/checks/check_cls_stage6.txt`):** c1–c10 그대로 통과(기본 경로·f-LIF 경로 비트 동일 유지). **c11** population: 가지 4개·시간상수 4/8/16/32·soma τ 2, 출력 0/1·[11, 32, 1, 384], 토큰 축 인과성 3/3, 에너지 기록기가 pop_flif로 집계. 초기 가중치를 c5 방식으로 키워도(3배·7배) soma가 발화하지 않아(0.000) smoke 체크포인트(1 epoch 학습)와 실제 심박으로 검사했다 — 발화율 임베딩 0.0045, 출력 0.019. **c12** 양방향: 역방향 모듈이 별도 파라미터, 합친 출력 = max(정순, 뒤집은 역순) 비트 동일, 두 방향이 동시에 발화하는 원소 존재, 토큰 j를 바꾸면 정순 가지는 j 이후만·역순 가지는 j 이전만 바뀜(3/3), 폴더 이름 구분. 처음 c12는 "별도 파라미터" 검사가 BN의 초기값(1, 0)까지 비교해 실패했고, Linear 가중치와 뉴런 객체로 바꿨다.

**smoke (`results/smoke-cls2-20261019/raw.txt`, seed 42, 1 epoch; 실험 아님):**

| 조건 | 정확도 | macro-F1 | 총 µJ (FFT / 직접 합) | 신피질 발화율 | 파라미터 | 시간 s |
|---|---|---|---|---|---|---|
| neo_pop_both | 0.942406 | 0.722443 | 21.70 / 22.09 | 0.0098 | 1,230,720 | 50 |
| bidir_lif_both | 0.926507 | 0.601142 | 21.47 / 21.47 | 0.0541 | 1,535,616 | 76 |
| bidir_flif_both | 0.885176 | 0.464674 | 21.56 / 22.03 | 0.0593 | 1,535,616 | 54 |
| bidir_pop_both | 0.912283 | 0.548903 | 24.31 / 25.08 | 0.0081 | 1,544,832 | 88 |

**관찰(사전 기록):** population 조건의 신피질 발화율이 1 epoch 뒤 약 1%로, f-LIF(5단계 1 epoch 7.6%)의 1/8이다. 느린 가지(τ 4–32)와 1/4 혼합이 입력을 크게 줄이기 때문이다. 30 epoch 뒤에도 낮게 남으면 population 조건의 결과는 "보정 없는 설정"의 결과로 읽어야 한다. 분석 스크립트는 bidir_pop_both smoke 체크포인트로 시험했다(forward 일치 비트 동일; 양방향이므로 A3에서 바꾼 토큰 앞쪽 변화 3.3%가 나타남 — 설계대로).

**판정 (고정; 5단계와 같은 규칙 — test macro-F1, 같은 seed끼리 짝, 평균 ≥ +0.5%p이고 3 seed 중 2개 이상):**
- **Q4 population:** neo_pop_both vs neo_flif_both.
- **Q5 양방향:** bidir_flif_both vs neo_flif_both; bidir_lif_both vs neo_lif_both(뉴런과 무관한 양방향 효과).
- **Q6 둘 다:** bidir_pop_both vs neo_flif_both, vs bidir_flif_both.
- **Q7 (원래 기준 (2), 보고):** 세 조건 각각 vs hippo_only, 에너지 비율과 함께.
- 분석 A1–A4는 5단계와 같이 보고만 한다. 양방향에서 A3의 "바꾼 토큰 앞쪽 변화"는 역방향 가지의 정상 동작이다.
- 탐색 단계(3 seed)이므로 통과는 확증이 아니다.

**실행:** tmux `flif_cls2`, `SUITE=flif-v1-cls2 CONDS="bidir_pop_both bidir_flif_both neo_pop_both bidir_lif_both" REF_SUITE=flif-v1-cls scripts/cls_driver.sh 0,1,2,3,0,1,2,3`. 예상 1시간(smoke에서 양방향 population은 epoch당 약 90 s).

**commit:** 이 항목·코드·점검·smoke를 담은 commit을 push한 뒤 시작한다. 결과는 다음 항목.

---

## 2026-10-19 12:00 KST — 6단계 결과 (MIT-BIH, population f-LIF·양방향 신피질, 12 run + 5단계 참조, 마지막 가중치): **Q4 population 차이 없음(−0.07%p), Q5 양방향 차이 없음(f-LIF −0.16%p, LIF +0.24%p), Q6 둘 다 차이 없음(+0.31%p / +0.48%p), Q7 hippo_only 대비 양방향 population만 동급(−0.12%p, 에너지 1.04배)** — 사전 예상대로 기준 미달; population 뉴런은 토큰 축 기억을 평탄하게 늘리지만 클래스 정보는 덜 담는다 — 태그 `exp/nsmt-flif-neo-20261019-2`

**구분:** 사전 고정한 6단계 **탐색**(3 seed)의 완료 기록. 코드·사전 고정 commit `8714c5f80`. 이 항목이 속한 commit은 태그 `exp/nsmt-flif-neo-20261019-2`로 식별한다.

**실행:** tmux `flif_cls2`, `cls_driver.sh 0,1,2,3,0,1,2,3`(GPU당 2개). 학습 11:12–11:55 **12/12 완료·실패 0**, 모두 30 epoch. run당 시간: neo_pop_both 1045–1393 s, bidir_lif_both 700–1008 s, bidir_flif_both 1848–1986 s, bidir_pop_both 1874–2086 s. 분석 12개 11:55–11:57(실패 0, 분석용 forward와 모델 forward 12/12 비트 동일). 요약 `nsmt_flif_v1/classification/results/flif-v1-cls2/summary.md`(5단계 `flif-v1-cls`의 참조 run을 합쳐 계산). 산출물은 `results/flif-v1-cls2/{raw.txt, runs.csv, conditions.csv, analysis/}`와 실행별 `log/flif-v1-cls2/MITBIH/261019/<run>/<seed+조건>/log/…`(Git). checkpoint·TensorBoard·stdout은 로컬.

### 성능과 에너지 (test 32,833개, 3 seed 평균 ± 표준편차, %; 위 5줄은 5단계 참조)

| 조건 | 정확도 | macro-F1 | F1 S | F1 V | F1 F | 총 에너지 µJ (FFT / 직접 합) | 신피질 발화율 | 파라미터 |
|---|---|---|---|---|---|---|---|---|
| ECG 모델 (base) | 98.41 ± 0.03 | 91.58 ± 0.06 | 84.31 | 95.65 | 79.89 | 23.86 / 23.86 | 0.093 | 1,226,112 |
| spikeDE LIF, both | 98.39 ± 0.03 | 91.42 ± 0.29 | 83.77 | 95.73 | 79.72 | 23.08 / 23.08 | 0.114 | 1,226,112 |
| f-LIF, both | 98.35 ± 0.07 | 91.39 ± 0.42 | 83.11 | 95.72 | 80.18 | 23.43 / 23.67 | 0.106 | 1,226,112 |
| hippo_only | 98.43 ± 0.04 | **91.83 ± 0.23** | 84.01 | 95.90 | 81.23 | 26.02 / 26.02 | – | 1,226,112 |
| no_neo | 98.13 ± 0.07 | 90.40 ± 0.34 | 79.95 | 95.40 | 78.88 | 13.03 / 13.03 | – | 1,226,112 |
| **population f-LIF, both** | 98.39 ± 0.04 | 91.32 ± 0.04 | 83.46 | 95.88 | 79.17 | 24.83 / 25.21 | 0.079 | 1,230,720 |
| **양방향 spikeDE LIF** | 98.44 ± 0.03 | 91.65 ± 0.20 | 84.28 | 95.95 | 80.06 | 24.41 / 24.41 | 0.085 | 1,535,616 |
| **양방향 f-LIF** | 98.36 ± 0.06 | 91.23 ± 0.31 | 83.49 | 95.73 | 78.96 | 24.41 / 24.88 | 0.071 | 1,535,616 |
| **양방향 population f-LIF** | **98.45 ± 0.04** | 91.70 ± 0.35 | **84.80** | 95.93 | 79.81 | 27.09 / 27.86 | 0.037 | 1,544,832 |

### 사전 고정 판정 (macro-F1, 같은 seed끼리 짝, %p; 기준 평균 ≥ +0.5이고 3 seed 중 2개 이상)

| 질문 | A − B (seed 42 / 7 / 2026) | 평균 | 판정 |
|---|---|---|---|
| Q4 population − f-LIF | −0.50 / +0.24 / +0.05 | −0.07 | 뚜렷한 차이 없음 |
| Q5 양방향 f-LIF − f-LIF | −0.40 / +0.27 / −0.37 | −0.16 | 뚜렷한 차이 없음 |
| Q5 양방향 LIF − spikeDE LIF | −0.25 / +0.72 / +0.23 | +0.24 | 뚜렷한 차이 없음 |
| Q6 양방향 population − f-LIF | +0.14 / +0.74 / +0.06 | +0.31 | 뚜렷한 차이 없음 |
| Q6 양방향 population − 양방향 f-LIF | +0.53 / +0.47 / +0.43 | +0.48 | 뚜렷한 차이 없음 (3/3 같은 방향이지만 평균 0.48 < 0.5) |
| Q7 양방향 population − hippo_only | −0.06 / −0.01 / −0.30 | −0.12 | 뚜렷한 차이 없음 (에너지 1.04배) |
| Q7 양방향 f-LIF − hippo_only | −0.59 / −0.48 / −0.73 | −0.60 | **나쁨** (에너지 0.94배) |
| Q7 population − hippo_only | −0.69 / −0.51 / −0.31 | −0.50 | **나쁨** (에너지 0.95배) |

- 정확도로는 8개 비교 모두 "뚜렷한 차이 없음"(최대 +0.10%p).
- **사전 예상("두 제안 모두 ±0.3%p 안, 기준 미달")과 일치한다.** 가장 좋은 조합(양방향 population)도 f-LIF 대비 +0.31%p, hippo_only와 동급이고 에너지는 4% 더 든다. 원래 통과 기준 (2)(hippo_only보다 성능이 좋거나, 비슷하면서 에너지가 훨씬 적음)는 어느 조건도 만족하지 않는다.
- 양방향 population이 양방향 f-LIF보다 3 seed 모두 +0.43–0.53%p 높은 것은 유일하게 방향이 일관된 결과다. 그러나 평균이 기준에 못 미치고, 정순 population − 정순 f-LIF는 −0.07%p라 "population이 양방향에서만 돕는다"는 사후 해석이 된다. 확증 없이는 주장하지 않는다.

### 분석 (보고만; `summary.md` A1–A4)

**A3 — population 뉴런은 토큰 축 기억을 실제로 평탄하게 늘린다.** 토큰 하나를 바꿨을 때 d토큰 뒤 신피질 출력 스파이크가 바뀌는 비율(%):

| 조건 | d=0 | d=1 | d=2 | d=5 | d=8 | d=10 |
|---|---|---|---|---|---|---|
| f-LIF, both (5단계) | 10.88 | 12.96 | 4.13 | 2.05 | 1.26 | 1.11 |
| spikeDE LIF, both (5단계) | 9.28 | 9.87 | 6.52 | 1.96 | 0.92 | 0.69 |
| **population f-LIF, both** | 5.46 | 6.65 | 7.78 | 8.04 | 7.06 | 7.07 |
| 양방향 f-LIF | 11.99 | 7.44 | 2.54 | 1.25 | 0.75 | 0.63 |
| 양방향 population | 4.94 | 2.12 | 2.59 | 2.88 | 2.64 | 2.78 |

- f-LIF는 d=10에서 1.1%인데 population은 **7.1%로 감쇠가 거의 없다**(가지 τ 16·32는 11토큰 안에서 잊지 않는다). 6단계의 원인 ①(기억 2–3토큰)은 population으로 확실히 제거되었다. **그런데도 성능은 그대로다** — 기억 길이가 병목이 아니었다는 뜻이다(원인 ②④가 남는다).
- 양방향에서는 바꾼 토큰 **앞쪽**도 바뀐다(최대 6.5–13.6%; 역방향 가지의 정상 동작). 정순 population은 앞쪽 변화 0(인과성 유지).

**A2 — population의 스파이크는 클래스 정보를 덜 담는다** (클래스 균형 선형 probe, test macro-F1 %):

| 조건 | 신피질 임베딩 스파이크 | 신피질 출력 스파이크 | 해마 head 입력 |
|---|---|---|---|
| f-LIF, both (5단계) | 60.80 | 62.33 | 87.11 |
| population f-LIF, both | 51.73 | 53.57 | 86.97 |
| 양방향 f-LIF | 59.32 | 63.61 | 87.93 |
| 양방향 population | 46.14 | 47.08 | 86.74 |

- population 출력에서 읽히는 클래스는 f-LIF보다 9–15%p 낮다(원 심박 47%에 가깝다). 느린 가지가 토큰을 평균내어 토큰별 구별이 흐려지고, 발화율도 낮다(0.037–0.079). 해마 특징(87%)은 모든 조건에서 같다 — 최종 표현은 신피질 종류와 무관하다.

**A1 — 해마의 의존도.** 신피질 출력을 다른 심박의 것으로 바꿨을 때 macro-F1 변화: f-LIF −20.1, population −13.2, 양방향 LIF −22.4, 양방향 f-LIF −22.0, 양방향 population −15.1%p. population 조건은 해마가 덜 의존한다 — 정보가 적으니 덜 쓴다는 해석과 맞는다.

**A4 — 클래스별 발화 윤곽.** population은 심박 신호가 끝난 뒤쪽 토큰(t8–t10)에서도 15–22% 발화가 남아(f-LIF 3–7%) 긴 기억이 윤곽에 그대로 보인다. F 클래스에서 일찍 줄어드는 모양은 모든 뉴런에서 같다.

### 결론
- **두 제안 모두 MIT-BIH 분류 성능을 바꾸지 못했다.** 모든 사전 고정 비교가 "뚜렷한 차이 없음"이고, hippo_only를 넘는 조건은 없다. 사전 예상과 같다.
- population f-LIF는 설계대로 토큰 축 기억을 10토큰까지 평탄하게 유지한다(d=10에서 7.1% vs f-LIF 1.1%). 그 기억이 성능으로 이어지지 않았으므로, **기억 길이(원인 ①)는 정렬이 효과 없는 이유가 아니다.** 양방향도 인과 제약(원인 ③)을 없앴지만 성능이 그대로여서 **③도 이유가 아니다.** 남는 설명은 ②(head·교차 주의가 이미 모든 토큰을 봄; hippo_only = base)와 ④(손실이 토큰 사이 기억을 요구하지 않음)다.
- 다음에 정렬의 가치를 시험하려면 ② 또는 ④를 깨야 한다: head·attention이 볼 수 없는 긴 과거를 신피질 축에만 넣기(의도 2), 또는 보조 손실의 목표를 미래 토큰으로 옮기기. 이는 사용자의 결정 사항이다.

### 한계
- 3 seed 탐색. 표준편차 0.04–0.42%p.
- population 뉴런에 입력 크기·임계값 보정을 하지 않았다. 발화율이 f-LIF의 0.35–0.75배이고 양방향에서는 0.037로 낮다. 보정하면 A2의 클래스 정보 부족이 줄어들 수 있으나, A3의 기억 측정이 이미 "기억은 길지만 쓰이지 않음"을 보이므로 결론 방향은 바뀌지 않을 것으로 본다(미확인).
- 양방향 결합은 OR 하나만 시험했다. 이어 붙임이나 두 방향을 각각 key/value로 주는 방식은 시험하지 않았다.
- population 에너지 식은 우리 규약(논문에 없음)이라 절대값 비교는 참고용이다.

### 점검
- 사전 점검 12/12(`results/checks/check_cls_stage6.txt`, commit `8714c5f80`). 분석 forward 일치 12/12 비트 동일. 정순 population의 인과성 3 run 모두 0.
- 감사 90(`docs/PROJECT_LOG.md`, 11:21)은 f_lif_pop_v3 추적 감사로 새 판단 근거가 없고 이 단계와 무관하다.

**commit/tag:** 이 항목·결과·분석·요약을 담은 commit에 태그 `exp/nsmt-flif-neo-20261019-2`를 붙이고 브랜치와 태그만 push한다.

---

## 2026-10-19 12:45 KST — 7단계 설계·구현·사전 고정: 교차 주의 모듈을 신피질망(양방향 population f-LIF)으로 교체, 패치 기반 T = N 정렬, 보조 손실 없음 — 점검 13/13, smoke 6/6, 18 run tmux에서 시작

**요청 (2026-10-19, 사용자):** "self attention 모듈을 현재 neo network로 교체하는 실험에 대해서는 어떻게 생각해? 양방향 population f-LIF 뉴런이 사용되고 당연히 보조 손실은 제거되겠지" → (내 설계 제안 뒤) "해당 설정에서는 패치 기반 연산이고 T=N 정렬이 적용되어야해."

**브랜치·기준:** `exp/nsmt-flif-neo`(계속), 기준 commit `3399fb585`(6단계 결과).

**이 실험이 묻는 것:** 6단계까지 남은 원인은 ②(교차 주의·head가 이미 모든 토큰을 봄)와 ④(손실이 토큰 사이 기억을 요구하지 않음)였다. 교차 주의를 없애고 보조 손실을 빼면, 정렬된 뉴런 상태가 **토큰 사이 정보를 나르는 유일한 통로**가 되고 과제 손실이 그 뉴런에 100% 닿는다. 5단계 수치로 쓰면: 교차 주의는 no_neo(90.40) 대비 **+1.4%p(hippo_only 91.83)와 약 13 µJ**를 차지한다. 신피질망이 그 +1.4%p를 얼마나 되찾고 에너지는 얼마나 쓰는지가 질문이다. 이는 원래 통과 기준 (2)의 형태다. 주의할 점: 이 모델은 더 이상 "f-LIF 신피질을 단 NSMT"가 아니라 **주의 없는 정렬 스파이킹 재귀망**이다(두 경로 서사 없음).

**모델 (`nsmt_flif_v1/classification/neo_mixer.py`, `--model neoMixer`):**
- 패치: 187샘플 → 길이 32·보폭 16·끝 복제 패딩 → 토큰 N = 11 (ECG 모델과 같음). **T = N = 11**: 모든 스파이킹 뉴런이 토큰 축을 시간 축으로 쓴다. 해마의 반복 축(같은 입력 11번)은 없다.
- 임베딩: Linear(32→384) → BN → spikingjelly LIF(토큰 축). 조건 간 고정.
- 블록 × L: `x = x·(1 − mixer(x))`, `x = x·(1 − MLP(x))` (논문의 IAND 결합). **mixer = 신피질망** = `NeoLayer`(Linear → BN → 뉴런) 2층, 양방향이면 역순 토큰 열에 별도 2층을 두고 뒤집어 OR로 합침(6단계와 같음). MLP는 SpikLinearLayer 2개(spikingjelly LIF, 토큰 축), 조건 간 고정.
- head: 토큰 평균 → Linear(384→5). 손실은 CAL 가중 CE만 (`train.py`가 `time_block` 속성이 없는 모델에 CE만 적용; 디코더·보조 손실 없음).
- 설계상 주의: T = N에서는 임베딩·MLP의 LIF도 토큰 축 상태를 가지므로, mixer가 없는 조건(`none`)도 "토큰 독립"이 아니라 "**정렬만 있고 섞기 모듈이 없음**"이다(τ = 2 LIF의 2–3토큰 기억). 이것이 하한 대조군이다. 토큰 독립 하한은 5단계 no_neo(90.40)를 참조한다.
- 파라미터: none 311,424 / 양방향 mixer 904,320(pop 910,464) / 정순 pop 610,944 / 2블록 양방향 pop 1,805,952. 비교: hippo_only 1,226,112(교차 주의 D×D 선형 4개 포함).

**조건 (suite `flif-v1-cls3`, 6 조건 × seed 42/7/2026 = 18 run; 학습 규칙은 5단계와 같음 — 30 epoch cosine, bs 512, lr 0.01, CAL CE, 마지막 가중치로 test):**

| 조건 | mixer | 방향 | 블록 |
|---|---|---|---|
| mix_none_fwd | 없음 (하한: 정렬만) | – | 1 |
| mix_lif_bidir | spikeDE LIF | 양방향 | 1 |
| mix_flif_bidir | f-LIF | 양방향 | 1 |
| **mix_pop_bidir** (제안) | population f-LIF (가지 4/8/16/32 + LIF soma) | 양방향 | 1 |
| mix_pop_fwd | population f-LIF | 정순 | 1 |
| mix_pop_bidir_L2 | population f-LIF | 양방향 | 2 |
| (참조) hippo_only, no_neo, base, f-LIF both | 5단계 run 재사용 | | |

**코드:** `neo_mixer.py`(NeoMixer, `forward_parts`로 분석 훅), `load_model.py`(`LOAD_MODEL['neoMixer']`), `config.py`(`--mixer {none,lif,flif,pop_flif} --mixer_bidir`; `--layers` = 블록 수, `--time_layers` = mixer 층 수; 폴더 접미사 `_mix-<kind>[-bidir]-L<블록>-a<α>`), `energy.py`(mixer 스택을 신피질 경로로 집계), `scripts/run_mitbih.sh`(`COND=mix_<none|lif|flif|pop>_<fwd|bidir>[_L2]`), `cls_analysis.py`(NeoMixer 지원: "신피질 출력" = 첫 블록 mixer 출력, replay 교체도 그 자리), `summarize_cls.py`(Q8–Q10), `check_cls.py` c13.

**점검 13/13 (`results/checks/check_cls_stage7.txt`):** c1–c12 그대로 통과(기존 경로 비트 동일 유지). **c13**: 주의 모듈 없음, N = T = 11이고 스파이킹 층 7개(임베딩 + mixer 2×2 + MLP 2) 모두 T = 11로 집계, 학습 forward는 로짓만(CE만 적용되는 경로), test forward는 (로짓, 토큰 스파이크); `none`에서 토큰 j를 바꾸면 j 이후만 바뀜(앞은 불변; 3/3); 양방향 f-LIF mixer에 임베딩 토큰 j를 바꿔 넣으면 정순 스택은 j 이후만, 역순 스택은 j 이전만 바뀌고 합은 max와 비트 동일(3/3); 폴더 이름 6개 구분. 처음 c13은 `none`을 "토큰 독립"으로 기대해 실패했고(T = N에서는 임베딩 LIF도 상태를 가짐), 기대를 "정렬만, 인과"로 고쳤다. 역순 스택 검사도 토큰 대신 임베딩을 바꾸는 방식으로 고쳤다(임베딩 LIF의 인과 상태가 j 이후 임베딩을 바꿔 역순 검사를 오염시켰음).

**smoke (`results/smoke-cls3-20261019/raw.txt`, seed 42, 1 epoch; 실험 아님):**

| 조건 | 정확도 | macro-F1 | 시냅스 µJ | 총 µJ (FFT / 직접 합) | mixer 발화율 | 시간 s |
|---|---|---|---|---|---|---|
| mix_none_fwd | 0.936345 | 0.690148 | 0.99 | 1.14 / 1.14 | – | 18 |
| mix_lif_bidir | 0.946030 | 0.724317 | 1.64 | 1.99 / 1.99 | 0.057 | 37 |
| mix_flif_bidir | 0.946670 | 0.711909 | 1.60 | 2.10 / 2.41 | 0.050 | 34 |
| mix_pop_bidir | 0.913563 | 0.665180 | 1.48 | 4.21 / 4.73 | 0.008 | 42 |
| mix_pop_fwd | 0.924832 | 0.569331 | 1.25 | 2.69 / 2.95 | 0.027 | 36 |
| mix_pop_bidir_L2 | 0.922152 | 0.562941 | 2.24 | 7.67 / 8.69 | 0.012 | 55 |

**smoke에서 이미 보이는 것 (사전 기록):** 반복 축을 없앤 결과 **에너지가 한 자릿수 µJ**다(hippo_only 26.0, ECG 모델 23.9 대비 1/3–1/20). 시냅스 연산이 11배 줄기 때문이다. 따라서 기준 (2)의 "에너지가 훨씬 적음"은 거의 확실히 성립하고, 질문은 성능 쪽으로 좁혀진다. population mixer의 발화율은 6단계처럼 낮다(0.8–2.7%; 보정 없음). 분석 스크립트는 mix_pop_bidir·mix_none_fwd smoke 체크포인트로 시험했다(forward 일치 비트 동일).

**판정 (고정; test macro-F1, 같은 seed끼리 짝, 평균 ≥ +0.5%p이고 3 seed 중 2개 이상 = "좋음"; 반대면 "나쁨"):**
- **Q8 mixer 효과:** 각 mixer 조건 vs mix_none_fwd. mixer가 no_neo 수준의 하한보다 나아야 "정렬된 재귀 상태가 토큰을 섞는 장치로 쓸모 있다".
- **Q9 주의 대체 (주 질문):** mix_pop_bidir, mix_flif_bidir, mix_lif_bidir, mix_pop_bidir_L2 각각 vs hippo_only. 해석 틀: hippo_only보다 "나쁨"이 아니면(−0.5%p 이내) 에너지와 함께 기준 (2) 충족으로 본다; "나쁨"이지만 mix_none_fwd보다 "좋음"이면 "일부 대체"; mix_none_fwd와도 차이 없으면 재귀 섞기는 효과 없음.
- **Q10 (보고):** population vs f-LIF(mixer), 양방향 vs 정순, 2블록 vs 1블록, mix_none_fwd vs no_neo(정렬만의 효과).
- 에너지: 시냅스 + 뉴런 고유(population은 우리 규약), hippo_only 대비 비율.
- 분석 A1–A4는 같은 스크립트로 보고만 한다(A1은 첫 블록 mixer 출력 교체).
- **예상(사전 기록):** 양방향 mixer들은 mix_none_fwd보다 좋고(Q8 통과), hippo_only에는 못 미치되(−0.3 ~ −1.0%p) 에너지 0.1배 수준. population이 f-LIF보다 나을 근거는 없다(6단계 A2).
- 탐색 단계(3 seed)이므로 통과는 확증이 아니다.

**실행:** tmux `flif_cls3`, `SUITE=flif-v1-cls3 CONDS="mix_pop_bidir_L2 mix_pop_bidir mix_flif_bidir mix_lif_bidir mix_pop_fwd mix_none_fwd" REF_SUITE=flif-v1-cls scripts/cls_driver.sh 0,1,2,3,0,1,2,3`. 예상 40분(epoch당 18–55 s).

**감사:** 91(`docs/PROJECT_LOG.md` 12:11)은 f_lif_pop_v3 추적 감사로 새 판단 근거가 없다.

**commit:** 이 항목·코드·점검·smoke를 담은 commit을 push한 뒤 시작한다. 결과는 다음 항목.

---

## 2026-10-19 13:15 KST — 7단계 결과 (교차 주의 → 신피질망, 18 run + 5단계 참조, 마지막 가중치): **Q8 양방향 f-LIF·LIF mixer는 "정렬만" 하한보다 좋음(+0.53 / +0.54%p), population mixer는 차이 없음; Q9 네 조건 모두 hippo_only보다 나쁨(−0.68 ~ −1.21%p)이지만 에너지는 0.08–0.30배** — 정렬된 재귀 상태는 교차 주의가 주는 이득의 절반을 1/12의 에너지로 되찾는다; population은 여기서도 돕지 않는다 — 태그 `exp/nsmt-flif-neo-20261019-3`

**구분:** 사전 고정한 7단계 **탐색**(3 seed)의 완료 기록. 코드·사전 고정 commit `e05fc1b48`. 이 항목이 속한 commit은 태그 `exp/nsmt-flif-neo-20261019-3`로 식별한다.

**실행:** tmux `flif_cls3`, `cls_driver.sh 0,1,2,3,0,1,2,3`. 학습 12:45–13:11 **18/18 완료·실패 0**, 모두 30 epoch. run당 시간: none 163–172 s, 양방향 LIF 415–504, 양방향 f-LIF 547–688, 양방향 pop 691–818, 정순 pop 382–524, 2블록 1223–1381(반복 축이 없어 주의 모델의 1/2–1/6). 분석 18개 13:11–13:13(실패 0, forward 일치 18/18 비트 동일). 요약 `nsmt_flif_v1/classification/results/flif-v1-cls3/summary.md`(5단계 참조 run 포함). 산출물 `results/flif-v1-cls3/{raw.txt, runs.csv, conditions.csv, analysis/}`, 실행별 `log/flif-v1-cls3/MITBIH/261019/<run>/<seed+조건>/log/…`(Git). checkpoint·stdout은 로컬.

### 성능과 에너지 (test 32,833개, 3 seed 평균 ± 표준편차, %; 위 3줄은 5단계 참조)

| 조건 | 정확도 | macro-F1 | F1 S | F1 F | 시냅스 µJ | 총 µJ (FFT / 직접 합) | 총 에너지 / hippo_only | mixer 발화율 | 파라미터 |
|---|---|---|---|---|---|---|---|---|---|
| hippo_only (교차 주의, 상한) | 98.43 ± 0.04 | **91.83 ± 0.23** | 84.01 | 81.23 | 21.41 | 26.02 / 26.02 | 1.00 | – | 1,226,112 |
| ECG 모델 | 98.41 ± 0.03 | 91.58 ± 0.06 | 84.31 | 79.89 | 19.06 | 23.86 / 23.86 | 0.92 | – | 1,226,112 |
| no_neo (토큰 독립 하한) | 98.13 ± 0.07 | 90.40 ± 0.34 | 79.95 | 78.88 | 11.32 | 13.03 / 13.03 | 0.50 | – | 1,226,112 |
| **mix_none_fwd** (정렬만, 섞기 없음) | 98.17 ± 0.04 | 90.60 ± 0.06 | 81.36 | 78.65 | 1.02 | **1.17 / 1.17** | **0.045** | – | 311,424 |
| **mix_lif_bidir** | 98.32 ± 0.04 | 91.14 ± 0.08 | 83.64 | 78.75 | 1.79 | 2.15 / 2.15 | 0.082 | 0.075 | 904,320 |
| **mix_flif_bidir** | 98.30 ± 0.04 | 91.13 ± 0.21 | 82.81 | 79.36 | 1.75 | 2.25 / 2.56 | 0.086 | 0.057 | 904,320 |
| **mix_pop_bidir** (제안) | 98.21 ± 0.04 | 90.62 ± 0.08 | 81.70 | 78.17 | 1.57 | 4.32 / 4.83 | 0.166 | 0.033 | 910,464 |
| **mix_pop_fwd** | 98.16 ± 0.05 | 90.54 ± 0.27 | 81.78 | 78.01 | 1.27 | 2.72 / 2.98 | 0.105 | 0.067 | 610,944 |
| **mix_pop_bidir_L2** (2블록) | 98.31 ± 0.01 | 91.07 ± 0.26 | 83.21 | 78.57 | 2.47 | 7.90 / 8.93 | 0.304 | 0.031 | 1,805,952 |

### 사전 고정 판정 (macro-F1, 같은 seed끼리 짝, %p; 기준 평균 ≥ 0.5이고 3 seed 중 2개 이상)

| 질문 | A − B (seed 42 / 7 / 2026) | 평균 | 판정 |
|---|---|---|---|
| Q8 양방향 f-LIF mixer − 정렬만 | +0.79 / +0.26 / +0.54 | +0.53 | **좋음** |
| Q8 양방향 LIF mixer − 정렬만 | +0.54 / +0.59 / +0.50 | +0.54 | **좋음** |
| Q8 양방향 population mixer − 정렬만 | +0.17 / −0.05 / −0.08 | +0.02 | 차이 없음 |
| Q8 정순 population mixer − 정렬만 | +0.03 / +0.16 / −0.36 | −0.06 | 차이 없음 |
| Q9 양방향 population − hippo_only | −1.36 / −1.21 / −1.05 | −1.21 | **나쁨** (에너지 0.17배) |
| Q9 양방향 f-LIF − hippo_only | −0.74 / −0.91 / −0.44 | −0.70 | **나쁨** (0.09배) |
| Q9 양방향 LIF − hippo_only | −0.99 / −0.58 / −0.48 | −0.68 | **나쁨** (0.08배) |
| Q9 2블록 양방향 population − hippo_only | −1.04 / −0.98 / −0.26 | −0.76 | **나쁨** (0.30배) |
| (참고) 정렬만 − no_neo | −0.25 / +0.36 / +0.50 | +0.21 | 차이 없음 (에너지 0.09배) |

- 정확도로는 모든 비교가 "뚜렷한 차이 없음"(hippo_only 대비 −0.10 ~ −0.22%p).
- **사전 예상과 일치:** 양방향 mixer는 하한보다 좋고 hippo_only에는 못 미친다(예상 −0.3 ~ −1.0, 실제 −0.68 ~ −0.76). population이 f-LIF보다 나을 근거는 없다고 적었고, 실제로 population은 하한과 구별되지 않는다.
- **no_neo 기준으로 다시 쓰면:** 교차 주의가 주는 +1.43%p 중 양방향 f-LIF·LIF mixer는 **+0.73 / +0.75%p(약 절반)** 를 되찾고, 총 에너지는 hippo_only의 **1/12**(2.2 µJ)다. 사전 해석 틀로는 "일부 대체"다. 기준 (2)("성능 비슷, 에너지 훨씬 적음")는 성능 쪽(−0.5%p 이내)에서 0.2%p 차이로 미달이다.
- 반복 축을 없앤 것만으로 에너지는 1/20(정렬만 1.17 µJ)이 되고 성능은 no_neo와 같다. 이 모델의 에너지 대부분은 "같은 입력을 11번 반복"하는 해마 구조에서 나온 것이었다.

### 분석 (보고만; `summary.md` A1–A4)

**A1 — mixer 출력은 분류에 결정적으로 쓰인다.** 첫 블록 mixer 출력을 다른 심박의 것으로 바꾸면 macro-F1 −42 ~ −53%p(5단계 신피질 −20). 같은 클래스 심박이면 −9 ~ −14, 다른 클래스면 −55 ~ −65. 주의가 없으니 mixer가 유일한 토큰 섞기 통로이고, 모델이 그것에 전적으로 의존한다. 2블록 모델만 첫 블록 교체에 −5%p로 둔감하다(두 번째 블록이 다시 섞음).

**A2 — mixer 스파이크는 지금까지 중 클래스 정보를 가장 많이 담는다** (선형 probe, test macro-F1 %): 양방향 LIF 74.2, f-LIF 73.5, population 70.2(5단계 신피질 60–66). 과제 손실이 100% 닿고 보조 손실이 없어서다. 그러나 최종 head 입력은 86.5–87.0으로 hippo_only(88.3)보다 낮다. 이 1.3%p 차이가 Q9의 성능 차이와 맞물린다.

**A3 — 토큰 축 기억.** 양방향 LIF mixer는 d=10에서 1.11%, f-LIF 0.59%, population 4.6–5.4%(평탄). 6단계와 같은 그림이다: **population의 긴 기억은 여기서도 성능으로 이어지지 않는다**. 오히려 population의 발화율(0.031–0.033)이 가장 낮고 F1도 가장 낮다. 토큰 0을 바꿨을 때 예측이 바뀌는 비율은 25–27%(5단계 2–6%)로, mixer 모델은 첫 토큰에 훨씬 민감하다.

### 결론
- **정렬된 스파이킹 재귀 상태는 교차 주의를 "절반" 대체한다.** 양방향 f-LIF 또는 LIF mixer는 토큰 섞기가 없는 하한보다 분명히 좋고(+0.53/+0.54%p, 3/3), 교차 주의가 주는 이득의 약 절반을 되찾으며, 총 에너지는 1/12이다. 6단계까지 남았던 원인 ②(주의가 이미 다 본다)가 실제 병목이었음을 뜻한다. 주의를 빼자 처음으로 정렬된 뉴런 상태가 쓰였다.
- **그러나 교차 주의를 완전히 대체하지는 못한다**(−0.7%p, 3/3). 원래 통과 기준 (2)에는 0.2%p 모자란다.
- **f-LIF는 LIF와 같다**(91.13 vs 91.14). 분수 기억은 이 과제에서 끝까지 이득을 주지 않았다. **population f-LIF는 하한과 구별되지 않는다**(보정 없는 설정; 발화율 3%). 사용자가 제안한 "양방향 population f-LIF" 조합은 양방향 LIF보다 −0.5%p 나쁘다.
- 2블록으로 늘려도 1블록 LIF·f-LIF 수준(91.07)이고 에너지는 3.7배다.

### 한계
- 3 seed 탐색. population에 입력 크기 보정 없음(발화율 3%; 6단계와 같은 단서). 양방향 결합은 OR만. 하이퍼파라미터(lr, epoch, D)는 ECG 설정 그대로이며 주의 없는 모델에 맞춰 조정하지 않았다. 환자 간 일반화는 재지 않았다. population 에너지는 우리 규약.

### 점검
- 사전 점검 13/13(`results/checks/check_cls_stage7.txt`, commit `e05fc1b48`). 분석 forward 일치 18/18 비트 동일. 정순 population mixer의 인과성 3 run 모두 0.
- 감사 92(`docs/PROJECT_LOG.md` 12:51)는 f_lif_pop_v3 추적 감사로 새 판단 근거가 없다.

**다음 (사용자 결정):** 성능 쪽 0.2–0.7%p를 메우는 시도(mixer의 학습률·깊이·D 조정, OR 대신 두 방향을 이어 붙이기, 양방향 LIF로 ETT 예측 확장) 또는 여기서 닫기.

**commit/tag:** 이 항목·결과·분석·요약을 담은 commit에 태그 `exp/nsmt-flif-neo-20261019-3`를 붙이고 브랜치와 태그만 push한다.

---

## 2026-10-19 17:09 KST — 질문 기록: ETT 분석에 H720이 포함되었는가, "look-back 96 → horizon 720"은 기억을 쓰는가 (학습 없음, 4단계 기억 측정 재집계)

**질문 (사용자, 10-19):** "지금까지 나의 아이디어 검증 과정에서 일반적인 time-series forecasting 벤치마크 데이터셋에 대하여 (ETT 예측) prediction length=720으로 설정하고 수행한 결과를 바탕으로 분석을 한 것인지, 그리고 짧은 look-back window(예를 들어, 96)에 대하여 긴 prediction length(예를 들어, 720)을 예측하는 과제는 'memory'를 사용하지 않는지."

**답 1 — H720은 처음부터 포함되어 있었다.** 1–4단계의 셀은 ETTh2/ETTm2 × **H96/H720** × seed 42/7/2026이다(결정 11·12; 1차 설계 "72 run = 6 조건 × ETTh2/ETTm2 × H96/H720 × 3 seed", 2차 `flif-v1-s2p10`, 3단계 60 run, 4단계 156 run 모두 같은 4칸). 판정(기준 (1)(2), Q1–Q4, R1–R4)은 4칸 모두에서 했고, 어느 단계에서도 H720 칸만 따로 통과한 질문은 없었다. 5–7단계는 분류라 horizon이 없다.

**답 2 — look-back 96 → horizon 720은 "창 밖 기억"을 요구하지 않는다.** 입력은 horizon과 무관하게 96스텝뿐이고, 그 96스텝 전체가 head(flat)나 해마 attention에 그대로 보인다. 긴 horizon은 출력 쪽 외삽을 어렵게 할 뿐, 모델이 더 먼 과거를 기억해야 하는 요구를 만들지 않는다. 창 **안**에서 뉴런 기억이 쓰였는지는 4단계 기억 측정을 horizon별로 나눠 볼 수 있다. `nsmt_flif_v1/forecasting/probe_by_horizon.py`(새 스크립트, `results/flif-v1-s4/memory_probe_bestval/*.csv` 재집계, `results/flif-v1-s4/probe_by_horizon_keep12.csv`):

| 마지막 12토큰만 남길 때 MSE 증가 (%, 3 seed 평균, 최고 검증 가중치) | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 |
|---|---|---|---|---|
| step·정렬·last·f-LIF | +0.52 | +0.04 | +10.51 | **+11.66** |
| step·정렬·last·LIF | +0.01 | 0.00 | +0.05 | +0.02 |
| patch·정렬·last·f-LIF | +0.44 | +0.08 | +2.91 | +4.25 |
| patch·정렬·last·LIF | −0.01 | 0.00 | +0.04 | +0.01 |
| step·정렬·flat·f-LIF / LIF | +25.33 / +28.60 | +5.60 / +7.07 | +49.31 / +57.81 | +27.78 / +27.84 |
| patch·정렬·flat·f-LIF / LIF | +10.00 / +8.72 | +5.25 / +4.40 | +26.44 / +23.19 | +13.07 / +12.88 |

- 마지막 막전위 읽기에서 **f-LIF는 H720에서도 12토큰보다 오래된 입력을 쓴다**(ETTm2 +11.7%; LIF 0.0%). 즉 기억은 horizon과 무관하게 측정된다. 그러나 4단계 R3에서 H720 칸을 포함해도 f-LIF가 LIF보다 나은 조건은 step·last(최고 검증 가중치)뿐이었다. 결론 "창 안 기억은 만들어지지만 96스텝 창에서는 이득이 없다"는 H96·H720 모두에서 같다.
- flat head 조건에서 H720의 증가분이 H96보다 작은 것(예: step·f-LIF 25.3 → 5.6)은 기억이 아니라 "먼 과거 입력을 지운 효과"가 긴 horizon 예측에서 덜 중요하다는 뜻이다. 긴 horizon일수록 예측이 창 평균·주기에 가까워지기 때문이다(선형 기준선이 H720에서 상대적으로 강한 것과 같은 현상).
- 기억이 **필요해지는** 예측 설정은 (i) 창을 길게 주되 head·attention이 그것을 직접 못 보게 하는 설계(사용자의 의도 2: 긴 저해상 이력을 신피질 축에만), 또는 (ii) 창 밖에 주기가 있는 데이터(Electricity·Traffic의 주 단위 주기 168 h vs 창 96 h; `nsmt_base/forecasting/scripts/upstream_electricity_96.sh`가 그 설정)다. ETT는 하루 주기(24 h / 96 × 15분)가 창 안에 들어 기억 요구가 약하다.

**commit:** 이 항목과 `probe_by_horizon.py`, 재집계 CSV를 commit·push한다(8단계 조사 commit과 함께).

---

## 2026-10-19 20:19 KST — 8단계 조사 결과: ECG 리듬 분류(CinC 2017·AFDB)와 SHD/SSC의 2023–2026 top-tier 선행 연구 프로토콜 조사 (학습 없음) — 공통 프로토콜과 채택안, 승인 대기

**요청 (사용자, 10-19):** 두 과제의 최근 약 3년 선행 연구를 학술 DB에서 전수 조사해 공통 실험 프로토콜을 확인하고 채택하라. 조사는 내가 직접(사용자의 첫 답 "CSV 제공"을 번복), **신뢰도 높은 국제 학회를 놓치지 말 것, top-tier 저널·학회만, MDPI 제외.** 경계 저널(B군: Scientific Reports, Computers in Biology and Medicine, Biomedical Signal Processing and Control, Physiological Measurement, Expert Systems with Applications, IEEE Access)은 **포함하되 분리 집계**(사용자 결정). ECG 범위는 CinC 2017 중심 + AFDB. 순서는 조사 → 프로토콜 확정 보고 → 승인 후 실험.

**방법 (`docs/surveys/`, 모두 Git; API 원본·PDF·전문은 `docs/surveys/raw/` 로컬):**
- 수집 `collect.py`: (1) 데이터셋 원 논문의 **인용 추적** — Semantic Scholar(`paper/{id}/citations`)와 OpenAlex(`filter=cites:`) 두 색인; 씨앗은 Clifford 2017(CinC 2017 대회 논문, 인용 887)과 Cramer 2020/2022(Heidelberg 데이터셋, 인용 363); (2) **키워드 검색** — OpenAlex 전문 검색, arXiv API, Crossref, PubMed. DBLP와 OpenReview는 이 서버에서 봇 차단(HTTP 202/403)으로 쓰지 못했고, ICLR·NeurIPS는 인용 추적과 arXiv로 잡았다. Semantic Scholar 검색은 키 없이 429라 쓰지 못했다(인용 endpoint는 됨). OpenAlex는 cursor 페이지가 키를 요구해 page 번호 방식으로 바꿨다.
- 장소 분류: A군 화이트리스트(계획 1.3) + B군 + 제외군(MDPI·Frontiers·Hindawi·CinC 프로시딩·워크숍) + 프리프린트 + 출처 불명. 빈 장소·LNCS 묶음은 Crossref DOI로 풀어 재분류. **내가 임의로 더한 장소(사용자 확인 필요):** A군에 Heart Rhythm·Europace·JAHA·TMLR·TCAD·DATE, B군에 ICASSP·Interspeech·TCAS-II. ASP-DAC가 DAC 규칙에 잘못 걸린 것을 발견해 제외했다(1편).
- 선별 `screen.py`: A/B군·주제 일치 후보의 공개 전문(arXiv → S2/OpenAlex 공개 PDF → PMC → Europe PMC XML)을 받아 데이터셋 언급을 세고(≥ 2 = 사용 후보), 문장 발췌와 규칙 힌트를 만들었다.
- 추출: 병렬 작업자(SHD 3, ECG 2)가 발췌·전문에서 항목(계획 1.4)을 채우고 근거 인용문을 적었다. `verify_quotes.py`로 인용문의 원문 존재를 기계 대조했고(SHD 290개 중 227개, ECG 202개 중 169개; 나머지는 PDF 열 배치로 끊긴 문자열이며 표본으로 실존 확인), 표본 2편은 내가 직접 원문과 대조했다. 집계 `report.py`(A군만 / A+B군 두 열), 수동 제외 `ecg_overrides.json`(4편, 이유 기록).

**건수 (PRISMA 식):**

| | SHD/SSC | ECG 리듬 |
|---|---|---|
| 수집(중복 제거, 2023–2026) | 2,416 | 5,578 |
| 주제 일치 A군 / B군 | 165 / 38 | 280 / 207 |
| 공개 전문 확보 A / B | 86 / 16 | 181 / 108 |
| 전문에서 데이터셋 실제 사용 A / B | 51 / 8 | 9 / 17 (+ 1회 언급 15편 추가 검토) |
| **추출 후 포함** A / B | **46 / 3** | **7 / 15** |
| 제외군(MDPI 등) 주제 일치 | 82 | 305 |
| 초록에 데이터셋이 보이나 전문 없음 | 11 | 16 |

**결과 1 — SHD/SSC (`docs/surveys/shd_ssc_protocols_2023_2026.md`, 포함 49편):** 시간 구간 폭은 명시한 논문 중 10 ms(6)·4 ms(5)·1 ms(5)가 축이고 절반(23/46)은 적지 않음; 스텝 수 100(10)·250(8); 채널 700 그대로(21)·140(6); **모델 선택 방식은 65%가 미기재**이고 적은 논문은 "test를 검증으로 씀"(6)·"학습 일부 분리"(5)·"화자 단위 교차검증"(2)으로 갈림; 증강 미기재 31, 사용 12(채널 이동·같은 클래스 섞기·사건 드롭); 모델은 재귀 SNN 19·순방향 14·지연 7; 뉴런은 LIF 18·**다중 구획/가지 12**·ALIF 8·이질 τ 5; seed 5개(10)·3개(6)·10개(4)·미기재 21; 보고는 평균±표준편차 24·단일 17. 출처: Nature Communications 9, Neuromorphic Computing and Engineering 7, ICLR 5, Neural Networks 4, NeurIPS 4, AAAI 3, TMLR 3.
**채택안(승인 전):** 700채널, **10 ms → 100스텝 기본 + 4 ms → 250스텝**, SHD는 **학습 10%를 떼어 검증(test는 마지막 1회)**, 증강 없음 기본 + 증강 조건 별도 행, **seed 5**, 지표 시험 정확도, 7단계 주의 없는 정렬 모델. 상세는 보고서 5절.

**결과 2 — ECG 리듬 (`docs/surveys/ecg_rhythm_protocols_2023_2026.md`, 포함 22편):** **가장 중요한 발견은 top-tier에 이 데이터셋을 쓰는 논문이 거의 없다는 것**이다. A군 전문 181편 중 CinC 2017·AFDB로 자기 모델을 평가한 논문은 7편이고, 나머지는 PTB-XL(19)·MIT-BIH 부정맥(8)·병원 자체 코호트다. CinC 2017 연구의 대부분은 B군(Scientific Reports 12편)과 제외군(305편)에 있다. A+B 22편 기준: 분할은 고정 홀드아웃(9)과 k-fold(8, k=5가 4편)가 반반, 공식 숨은 test 1; 분할 단위는 명시된 쪽에서 환자/기록 단위(11)가 다수(무작위 3은 모두 B군); 표본화율 300(7)·250(4); 입력 길이 10 s(4)·30 s/기록 전체(7+); 불균형은 보통 CE(13), 가중치·focal 0; 주 지표 F1 클래스 평균(12)·정확도(5)·AUROC(3), 잡음 포함 여부 명시 5편뿐; **seed 미기재 19/22**, 단일 값 16.
**채택안(승인 전):** CinC 2017 4클래스 v3, **기록 단위 층화 5-fold**(탐색은 fold 1 × seed 3, 확증은 5-fold), 125 Hz 재표본·0.5–40 Hz·z-score, **30 s(토큰 233) 기본 + 10 s(토큰 77) 길이 ablation**, CE+CAL 기본 + 보통 CE 조건, 주 지표 **F1(N·AF·Other 평균, 대회 점수)** 과 보조 지표, 기록 단위 평가; AFDB는 기록 단위 분할·10 s 조각으로 흐름 처리 확장 과제. 상세는 보고서 5절.

**판단에 영향을 주는 점:**
- ECG 쪽은 "관행 채택"의 근거가 약하다(A군 7편). 사용자가 top-tier만을 원한 취지로 보면, **CinC 2017은 top-tier가 쓰는 벤치마크가 아니다.** 대안은 (i) 그래도 CinC 2017을 쓰되 B군 관행을 따르고 그 사실을 명시, (ii) top-tier가 실제로 쓰는 PTB-XL(10 s, 12리드, 리듬 라벨 포함)로 바꾸기 — 단 리듬 라벨의 기억 요구는 CinC 2017보다 약하다(10 s 안 판정), (iii) AFDB 중심의 흐름 처리 과제. 결정은 사용자 몫이다.
- SHD/SSC 쪽은 표본이 충분하고 관행이 분명하다. 단 "모델 선택에 test를 쓰는" 논문이 있어, 우리가 검증 분할을 쓰면 상위 보고치와 0.5–1%p 정도 불리한 비교가 된다는 점을 표에 표시해야 한다.

**한계:** 유료 전문 미접근(SHD A군 79편, ECG A군 99편 초록만), DBLP·OpenReview 미사용, 자동 추출(인용문 대조 78–84%, 표본 수작업 확인), 장소 분류 일부 내 판단. 모두 보고서 5.4절에 적었다.

**commit:** 이 항목과 `docs/surveys/` 산출물(후보 목록·선별 표·추출 표·보고서·스크립트)을 commit·push한다. 실험은 승인 뒤 별도 사전 고정 항목으로 시작한다.

---

## 2026-10-19 21:50 KST — 9단계 설계·구현·사전 고정: 기억이 필요한 두 과제(CinC 2017 ECG 리듬, SHD)에서 NSMT · Hippo-only(Spikformer) · Neo-mixer 비교 — 점검 18/18, smoke 18/18, tmux에서 시작

**요청 (사용자, 10-19):** "1. 우선 CinC 혹은 MIT-BIH를 사용해서 보고하는 것으로 하자. PTB-XL은 10s 데이터이므로 memory 기능을 요구하지 않아. 2. 두 채택안의 승인. 하지만, 모델은 여러 구성으로 비교했으면 좋겠어. (1) 기본 NSMT (LIF/f-LIF/Population f-LIF) with T=N (2) Hippo-only (Spikformer와 유사한 Self-attention module 포함 트랜스포머 구조) (3) self-attention 대신 Neo network를 사용하는 NSMT 모델 (f-LIF/Population f-LIF) with T=N + bidirectional. 3. 확인" (3 = 8단계 보고서의 장소 분류 확인.)
**질문 답(AskUserQuestion):** Hippo-only = Spikformer식 SSA, T = 4; 추가 대조군 = 양방향 LIF mixer, 섞기 없음 하한; ECG 토큰 = 패치 64·보폭 32(N ≈ 117); population f-LIF = 보정 추가. 사용자 질문 "토큰 섞기 모듈이 뭐야?"에는 보고에서 답한다(토큰 사이에서 정보를 주고받게 하는 부분 — 트랜스포머의 자기주의, 7단계의 양방향 신피질망; 하한은 그것을 빼고 토큰을 따로 처리해 평균만 내는 모델).
**계획 승인:** 첫 승인 화면에는 계획 파일 쓰기 실패로 예전(8단계) 계획이 표시되었다. 이를 알리고 9단계 계획을 다시 써서 승인받았다(`/home/yschoi/.claude/plans/1-snuggly-galaxy.md`).

**브랜치·기준:** `exp/nsmt-flif-neo`, 기준 commit `6cb8cdc27`.

**데이터 (로컬, Git 제외):**
- CinC 2017: `training2017.zip`(99,226,822 B, md5 `7a220c80e10881bad86045e8ce97b49d`, sha256 `25fdbab3…cd1255`) + `REFERENCE-v3.csv`(md5 `238a81b4dc5572428a247bd485c00c12`). physionet.org 직접 받기가 초당 약 5 KB로 느려 PhysioNet 공식 AWS 공개 미러(`physionet-open.s3.amazonaws.com/challenge-2017/1.0.0/`)에서 받았다(크기가 원본과 같음; 미러에는 SHA256SUMS가 없음). 8,528기록, v3 라벨 N 5,076 / AF 758 / Other 2,415 / 잡음 279. 전처리 캐시 `cinc2017_v3_125hz.npz`(md5 `e6d4c804…`): 125 Hz(polyphase 5/12), 0.5–40 Hz 4차 Butterworth 양방향, 기록 z-score; 길이 9.0–61.0 s(중앙값 30 s).
- SHD: `shd_train.h5.gz`(md5 `d47c9825…`), `shd_test.h5.gz`(md5 `3062a80e…`), Zenke lab. snn_recall에 h5py가 없어 시스템 `/usr/bin/python3`(h5py 2.10)로 `shd_convert.py`를 한 번 실행 → `shd_bin10ms_1s.npz`(md5 `c5c09f6b…`): 10 ms·처음 1 s·100 × 700 스파이크 수(구간 최대 6), 학습 8,156 / 시험 2,264, 20클래스.
- 분할: CinC 기록 단위 층화 5-fold(random_state 0) → fold 0 = 학습 6,139 / 검증 683 / 시험 1,706기록(시험 라벨 1,016 / 151 / 483 / 56); SHD 학습의 10%(816)를 seed마다 층화로 검증에 뗌.

**코드 (`nsmt_flif_v1/classification/`; MIT-BIH 경로 불변 — c1·c2 비트 동일):**
- `model.py`: 다채널 토큰(`in_channels`, 토큰 = P 스텝 × C 채널, 채널 우선 펼침; C = 1·hippo_ssa 아님이면 기존 경로), `hippo_ssa`·`hippo_T`(해마 반복 수를 N과 분리, Block이 `layers.SSA_rel_scl`을 쓰고 교차 주의·신피질·디코더를 만들지 않음).
- `neo_mixer.py`: `tokens()` 다채널, `in_channels`·`pop_soma_init`. `layers.py`: `build_neo_neuron(..., pop_soma_init)` — 생성 직후 soma 혼합 가중치를 지정 값으로(9단계 1.0, 기본은 1/K로 6–7단계 재현 유지). `neurons.py` 불변(c8).
- 새 파일: `rhythm_data.py`(전처리·fold·학습 무작위 30 s 자르기·평가 30 s/15 s 창·SHD 로더·사전 검사용 k토큰 자르기), `rhythm_eval.py`(기록 단위 softmax 평균, CinC 점수 = F1_N·F1_AF·F1_Other 평균, SHD 정확도, 에너지·syops), `train_rhythm.py`, `shd_convert.py`, `summarize_rhythm.py`(관문·학습률 결정과 판정), `rhythm_analysis.py`(토큰 축 기억 측정, 보고만), `scripts/{run_rhythm.sh, make_queue_rhythm.sh, rhythm_driver.sh}`, `check_cls.py` c14–c18.
- **계획과 다른 점:** 학습 진입점을 `train.py` 분기가 아니라 새 파일 `train_rhythm.py`로 만들었다(MIT-BIH 경로를 확실히 그대로 두기 위해). 같은 손실 형태(신피질이 있으면 CE·0.9 + 보조 MSE·0.1, 없으면 CE)와 AdamW·timm cosine을 쓰고, 다른 점은 (i) 검증·시험 분리와 최고 검증 epoch의 test 1회(마지막 epoch는 `log/last/`에 보고용), (ii) RNG를 한 번만 고정하고 epoch마다 셔플·자르기가 달라짐(`train.py`는 매 epoch 다시 고정해 같은 순서를 반복). ECG 설정 파일의 `--weight_decay`가 정수형이라 `1e-4`를 받지 못해 첫 smoke가 모두 실패했고(`log/smoke-rhythm-20261019/failed_argparse/`), 실수형으로 고쳤다(기본값 그대로).

**점검 18/18 (`results/checks/check_cls_stage9.txt`):** c1–c13 그대로 통과. c14 다채널 토큰(C = 1에서 원래 경로와 입력 동일·출력 차이 0, C = 7에서 모든 토큰이 수동 조각과 일치, NSMT·mixer). c15 Hippo-only SSA(신피질·교차 주의·디코더 없음, SSA 입력 [4, B, 117, 384], 상대 위치 표 [233, 8]). c16 population 보정(soma 가중치 1.0 / 기본 0.25; **학습 모드 정규화에서 실제 심박 첫 발화율: 보정 없음 0.0% / 보정 3.7–3.8% / LIF 4.5–8.0%** — 처음에는 평가 모드로 재서 모든 뉴런이 0이라 검사가 성립하지 않았고, 학습과 같은 배치 통계 정규화로 고쳤다; 6–7단계 population의 낮은 발화율이 이 초기 침묵 때문이었음을 보여 준다). c17 CinC(8,528기록, v3 개수 일치, fold 서로소·전체 덮음, 창 평균 집계 = 수동 계산). c18 SHD(표본 수·20클래스, 구간 합 = 변환기가 남긴 스파이크 수, 검증 서로소·모든 클래스 포함).

**smoke (`results/smoke-rhythm-20261019/raw.txt`, 1 epoch, seed 42, lr 1e-3; 실험 아님 — 1 epoch에서는 어느 모델도 AF를 맞히지 못함):**

| 조건 | CinC 점수 | CinC 총 µJ (FFT) | CinC 시간 s | SHD 정확도 | SHD 총 µJ (FFT) | SHD 시간 s | 파라미터 (CinC / SHD) |
|---|---|---|---|---|---|---|---|
| nsmt_lif | 0.325715 | 2,900.9 | 259 | 0.447438 | 26,032.2 | 228 | 1,262,592 / 2,807,808 |
| nsmt_flif | 0.328383 | 2,907.5 | 305 | 0.454947 | 26,034.2 | 281 | 〃 |
| nsmt_pop | 0.312098 | 2,857.9 | 318 | 0.447438 | 26,095.8 | 288 | 1,267,200 / 2,812,416 |
| nsmt_lif_ce | 0.350622 | 2,858.1 | 258 | – | – | – | 1,262,592 |
| spk_ssa | 0.378778 | 107.6 | 34 | 0.459806 | 1,048.3 | 40 | 918,088 / 1,436,984 |
| mix_flif_bidir | 0.289900 | 29.5 | 151 | 0.441696 | 263.0 | 150 | 916,224 / 1,435,392 |
| mix_pop_bidir | 0.325180 | 63.1 | 171 | 0.529152 | 292.3 | 168 | 922,368 / 1,441,536 |
| mix_lif_bidir | 0.283584 | 24.4 | 87 | 0.453622 | 259.2 | 81 | 916,224 / 1,435,392 |
| mix_lif_bidir_ce | 0.315720 | 24.7 | 88 | – | – | – | 916,224 |
| mix_none | 0.281345 | 17.6 | 22 | 0.453622 | 251.6 | 27 | 323,328 / 842,496 |

- **에너지 규모(사전 기록):** T = N인 NSMT 해마가 에너지를 지배한다(CinC 2.9 mJ, SHD 26 mJ — SHD는 토큰 차원 1,400의 실수 입력이 반복 축 100번 곱해짐). Spikformer(T = 4)는 그 1/25, Neo-mixer는 1/100 수준이다.
- **비용:** NSMT는 배치 32에서 GPU 메모리 34–35 GB(CinC)·26–27 GB(SHD), epoch당 약 140 s / 130 s. 그래서 NSMT는 GPU당 1개, 가벼운 조건은 두 번째 pool로 같은 GPU에 함께 돌린다.

**실행 (사전 고정):** tmux `flif_rhythm`, `scripts/rhythm_driver.sh 0,1,2,3`.
- A. 병렬로 (i) **학습률 선택**: `nsmt_lif`, seed 42, lr ∈ {1e-3, 3e-3}, 두 데이터(suite `flif-v1-rhythm-lr`), (ii) **기억 필요 사전 검사(정지 관문)**: `mix_lif_bidir`·`mix_none`을 입력 8토큰·32토큰·전체로 학습(lr 1e-3, seed 42, suite `flif-v1-rhythm-crop`; CinC는 학습 무작위 자르기·평가 기록당 가운데 창 1개, SHD는 스파이크 무게중심을 가운데로 한 k구간).
- B. `summarize_rhythm.py --decide`: 학습률 = 최고 검증 점수가 높은 쪽(동률·누락이면 1e-3). **관문 = `mix_lif_bidir`의 최고 검증 점수가 전체 입력에서 8토큰보다 1%p 이상 높아야 통과; 실패하거나 run이 없으면 그 데이터의 본 학습을 하지 않고 보고한다.**
- C. 관문 통과 데이터만 본 학습: CinC 10조건 × seed 42/7/2026(fold 0, suite `flif-v1-rhythm-cinc`) = 30 run, SHD 8조건 × seed 42/7/2026/123/1024(suite `flif-v1-rhythm-shd`) = 40 run.
- D. 요약 `results/<suite>/summary.md`. 분석 `rhythm_analysis.py`(토큰 축 기억)는 본 학습 뒤 별도로 돌린다.
- **예상 시간(smoke로 갱신):** A 약 2시간, C 약 12시간(NSMT 27 run × 1.6–1.8 h를 GPU 4장에서 하나씩, 가벼운 43 run을 함께). 계획의 추정(2.5 h + 4 h)보다 2–3배 길다 — T = N = 100–117 해마의 비용.

**판정 (계획 7절 그대로; 같은 seed끼리 짝):** "좋음" = 평균 ≥ +0.5%p이고 A > B인 seed가 CinC 3개 중 2개 이상, SHD 5개 중 4개 이상.
- R1 기억 요구: 각 모델 vs `mix_none`.
- R2 NSMT 안의 뉴런: `nsmt_flif`·`nsmt_pop` vs `nsmt_lif`.
- R3 Neo-mixer 안의 뉴런: `mix_flif_bidir`·`mix_pop_bidir` vs `mix_lif_bidir`.
- R4 원래 기준 (2): Neo-mixer·NSMT vs `spk_ssa` — "좋음" 또는 "−0.5%p 이내이고 총 에너지 ≤ 0.5배"면 충족.
- R5(보고만): CAL vs 보통 CE, 토큰 축 기억, 발화율, 에너지.
- **예상:** 두 데이터 모두 하한이 무너진다. Neo-mixer는 Spikformer(T = 4)보다 에너지가 1/4–1/2이고, 성능은 불확실하다. NSMT는 에너지가 Spikformer의 25배라 R4 에너지 조건을 만족하지 못한다.

**8단계 장소 분류 확인(사용자 3번):** 사용자가 "확인"했다 — A군에 Heart Rhythm·Europace·JAHA·TMLR·TCAD·DATE, B군에 ICASSP·Interspeech·TCAS-II를 넣은 분류를 그대로 쓴다.

**감사:** 96(`docs/PROJECT_LOG.md` 20:31)은 f_lif_pop_v3 추적 감사로 새 판단 근거가 없다.

**commit:** 이 항목·코드·점검·smoke를 commit·push한 뒤 시작한다. 결과는 다음 항목.

---

## 2026-10-19 23:50 KST — 9단계 중간 기록: 학습률 선택과 기억 필요 관문 (A단계 16 run) — 두 데이터 모두 관문 통과(+22.5%p / +20.3%p), 학습률 1e-3; 본 학습 70 run 23:47 시작

**실행:** tmux `flif_rhythm`, 21:49–23:47, 16/16 완료·실패 0. 결정 `results/flif-v1-rhythm-crop/decision.json`(`summarize_rhythm.py --decide`), 원자료 `results/flif-v1-rhythm-{lr,crop}/raw.txt`. **결정은 검증 점수만으로 했다.** 이 run들도 파이프라인대로 끝에 test를 1회 계산했으므로 아래에 함께 적되, 결정에는 쓰지 않았다.

| 데이터 | run | 검증 최고(epoch) | test(최고 검증 가중치) | 시냅스 µJ | 시간 s |
|---|---|---|---|---|---|
| CinC | nsmt_lif lr 1e-3 | **0.665489** (23) | 0.619527 | 2,959.5 | 4,948 |
| CinC | nsmt_lif lr 3e-3 | 0.662513 (24) | 0.633112 | 3,173.7 | 4,524 |
| SHD | nsmt_lif lr 1e-3 | 0.982843 (34) | 0.818021 | 26,102.8 | 7,112 |
| SHD | nsmt_lif lr 3e-3 | 0.982843 (23) | 0.840106 | 26,155.9 | 6,876 |

- **학습률:** CinC는 1e-3이 검증에서 높아(0.6655 vs 0.6625) 1e-3. SHD는 검증 점수가 같아(0.982843 = 802/816) **사전 규칙대로 동률 → 1e-3.** test로는 두 데이터 모두 3e-3이 높았지만(+1.4%p, +2.2%p) 규칙상 쓰지 않는다.

| 데이터 | 모델 | 입력 8토큰 | 32토큰 | 전체(117 / 100) |
|---|---|---|---|---|
| CinC (검증) | mix_lif_bidir | 0.434027 | 0.546082 | **0.659214** |
| CinC (검증) | mix_none(하한) | 0.423530 | 0.533167 | 0.600610 |
| CinC (test) | mix_lif_bidir / mix_none | 0.449833 / 0.419357 | 0.553558 / 0.539232 | 0.602091 / 0.588476 |
| SHD (검증) | mix_lif_bidir | 0.770833 | 0.950980 | **0.974265** |
| SHD (검증) | mix_none(하한) | 0.729167 | 0.924020 | 0.954657 |
| SHD (test) | mix_lif_bidir / mix_none | 0.520318 / 0.515901 | 0.720406 / 0.690371 | 0.810071 / 0.763693 |

- **관문:** `mix_lif_bidir`의 검증 점수가 전체 입력에서 8토큰보다 CinC +22.5%p, SHD +20.3%p 높다(기준 1%p) → **두 데이터 모두 통과.** 입력이 길수록 점수가 꾸준히 오르므로, 두 과제는 긴 문맥을 실제로 요구한다(5–7단계 MIT-BIH 심박과 다름).
- 같은 길이에서 양방향 LIF mixer가 하한보다 높다(전체 입력 검증 CinC +5.9%p, SHD +2.0%p; seed 1개, 본 판정 아님).
- **주의할 점(보고):** (i) SHD는 검증(학습 화자 중 10%)과 test(학습에 없는 화자 2명 포함)의 차이가 크다(0.97 vs 0.81). 8단계 조사에서 본 "test로 모델을 고르는" 관행과 우리 규칙의 차이가 여기서 드러난다. (ii) CinC test 점수 0.60–0.63은 8단계 조사의 B군 보고치(F1 0.79–0.84, 대부분 CNN·RNN, 분할이 다름)보다 크게 낮다. 우리 모델이 작은 SNN이고 학습 설정을 조정하지 않은 영향으로 보이며(미확인), 비교의 기준은 같은 분할의 대조군들이다.

**본 학습:** 23:47 시작, 무거운 27 run(NSMT, GPU당 1개) + 가벼운 43 run(두 번째 pool). A단계의 run당 시간(CinC NSMT 약 1.3 h, SHD NSMT 약 2 h)으로 보면 끝나는 시각은 10-20 오전 11시–오후 1시 무렵이다.

**commit:** 이 항목과 A단계 결과를 commit·push한다.

---

## 2026-10-20 16:18 KST — 9단계 결과 (CinC 2017 30 run, SHD 40 run, 최고 검증 가중치): **두 과제 모두 Spikformer식 해마 단독(T = 4)이 가장 좋고, 기준 (2)는 12개 비교 모두 미충족 — 가장 가까운 SHD 양방향 population mixer는 −0.54%p·에너지 0.27배로 −0.5%p 경계에서 미달; population f-LIF는 SHD에서 NSMT·mixer 모두 LIF보다 좋음(+5.95 / +5.82%p, 5/5), CinC에서는 차이 없음** — 태그 `exp/nsmt-flif-neo-20261020`

**구분:** 사전 고정한 9단계 **탐색**의 완료 기록(CinC fold 0 × 3 seed, SHD 5 seed). 코드·사전 고정 commit `fe9686c8c`, 중간 기록 `239746ca1`·`9094bfaf9`. 이 항목이 속한 commit은 태그 `exp/nsmt-flif-neo-20261020`로 식별한다.

**사용자 질문 (10-20, 학습 중):** "'Mixer'의 뜻이 뭐야?" → 토큰 섞기 모듈(조각 사이에서 정보를 주고받게 하는 부분; MLP-Mixer 논문의 token-mixing에서 온 말), Neo-mixer = 신피질망을 토큰 섞기 모듈로 쓴 7단계 모델이라고 답했다. 이 이름을 여러 단계에서 설명 없이 썼다는 점을 인정하고, 앞으로 모델 이름에 한 줄 설명을 붙이기로 했다. "Neo-mixer를 갖는 모델의 입력에서부터 출력까지의 흐름" → 코드(`neo_mixer.py`, `neurons.py`, `rhythm_data.py`)를 다시 읽고 조각 자르기 → 임베딩(LIF) → 양방향 신피질망(OR) → `x·(1−m)` → MLP → 조각 평균 → 분류를 단계별로 설명했다. 그 설명의 요점 중 결과 해석에 쓰는 것: 섞기 없음 하한에도 임베딩·MLP의 LIF 막전위(τ 2)와 마지막 평균이라는 두 길이 남아 있으므로, 하한과의 차이는 "섞기 모듈 막전위로 더 전달된 정보"만 잰다.

**실행:** tmux `flif_rhythm`, `scripts/rhythm_driver.sh 0,1,2,3`(큐 `scripts/queues/rhythm-main-{heavy,light}.txt`). 본 학습 10-19 23:47 – 10-20 15:52, **70/70 완료·실패(SKIP) 0**. 명령 형식 `DATA=<CINC2017|SHD> COND=<조건> SUITE=flif-v1-rhythm-<cinc|shd> LR=0.001 bash nsmt_flif_v1/classification/scripts/run_rhythm.sh <seed> <gpu>`. 모든 run의 코드는 같다(`fe9686c8c`와 `9094bfaf9` 사이 `.py`·`.sh` 변화 없음; RESULT 줄의 sha는 8 run `fe9686c8c`, 62 run `9094bfaf9`).
- 환경: conda `snn_recall`(Python 3.10.18, torch 1.12.0+cu113, timm 1.0.19, numpy 1.26.4, scipy 1.15.3, scikit-learn 1.7.1), RTX A6000 × 4.
- 하이퍼파라미터(사전 고정 그대로): D 384, head 8, mlp 1, 블록 1, 신피질 층 2, keep_ratio 0.15, 보조 비중 0.1(NSMT만), τ 2, AdamW lr 1e-3·wd 1e-4, timm cosine, 배치 32; CinC 패치 64(117토큰)·30 epoch·CAL 가중 CE, SHD 패치 2(100토큰)·50 epoch·CE; f-LIF α 0.5·pred·전체 이력; population 가지 τ 4/8/16/32·soma τ 2·soma 가중치 시작값 1.0; Spikformer식 T_h 4.
- seed: CinC 42/7/2026(fold 0), SHD 42/7/2026/123/1024.
- 산출물(Git): `nsmt_flif_v1/classification/results/flif-v1-rhythm-{cinc,shd}/{raw.txt, summary.md, reach_summary.md, reach/}`, 실행별 `log/flif-v1-rhythm-{cinc,shd}/<DATA>/<날짜>/<run>/<seed+조건>/{logargs.txt, log/{final+result.csv, best_log_0.csv, best_epoch.txt, confusion_matrix.csv, neuron_energy.csv, model+info+per+layer.txt, last/…}}`, 결정 사본 `log/rhythm-decision.txt`. 로컬만: checkpoint(`model_state/*.pt, *.pth`), `test_probs.npz`, TensorBoard 이벤트, stdout, 드라이버·pool·분석 기록(`log/flif-v1-rhythm*.log`).

### CinC 2017 (fold 0 시험 1,706기록, 3 seed 평균 ± 표준편차, %)

CinC 점수 = F1(정상)·F1(AF)·F1(Other)의 평균. 시험은 기록마다 30 s 창을 15 s 간격으로 넣어 확률을 평균한 기록 단위 예측.

| 조건 | CinC 점수 | F1 정상 / AF / Other / 잡음 | AF 민감도 / 특이도 | 정확도 | 총 µJ (FFT / 직접 합) | 섞기·신피질 발화율 | 파라미터 | 시간 s |
|---|---|---|---|---|---|---|---|---|
| **Spikformer식 해마 단독 (T=4)** | **65.60 ± 1.48** | 82.31 / 59.78 / 54.70 / 50.97 | 55.63 / 97.06 | 72.51 ± 0.72 | 127.36 / 127.36 | – | 918,088 | 391–413 |
| NSMT, LIF | 61.76 ± 1.40 | 81.29 / 54.51 / 49.49 / 50.73 | 47.46 / 97.41 | 70.01 ± 0.24 | 3,419.30 / 3,419.30 | 0.0792 | 1,262,592 | 4,966–5,414 |
| NSMT, f-LIF | 61.50 ± 1.20 | 82.04 / 53.74 / 48.73 / 49.83 | 48.57 / 96.89 | 70.44 ± 0.28 | 3,480.00 / 3,519.27 | 0.0881 | 1,262,592 | 7,277–7,289 |
| NSMT, population f-LIF (보정) | 60.94 ± 2.24 | 79.37 / 55.78 / 47.67 / 37.40 | 49.89 / 97.19 | 68.29 ± 1.27 | 3,247.40 / 3,398.52 | 0.0398 | 1,267,200 | 6,814–7,305 |
| Neo-mixer 양방향, population f-LIF | 60.73 ± 1.67 | 79.61 / 55.38 / 47.20 / 40.78 | 50.55 / 96.91 | 68.29 ± 1.47 | 65.20 / 266.71 | 0.0873 | 922,368 | 7,278–7,289 |
| Neo-mixer 양방향, LIF | 60.54 ± 0.56 | 80.97 / 52.64 / 48.02 / 42.65 | 50.55 / 95.97 | 69.42 ± 1.26 | 27.99 / 27.99 | 0.0669 | 916,224 | 3,201–4,436 |
| Neo-mixer 양방향, f-LIF | 59.75 ± 0.39 | 81.52 / 51.49 / 46.25 / 42.49 | 47.90 / 96.29 | 69.64 ± 0.26 | 32.84 / 85.19 | 0.0576 | 916,224 | 7,089–7,227 |
| NSMT, LIF, 보통 CE | 59.22 ± 0.29 | 80.89 / 46.79 / 49.99 / 21.13 | 35.98 / 98.29 | 69.05 ± 1.07 | 3,403.07 / 3,403.07 | 0.0823 | 1,262,592 | 5,042–5,505 |
| Neo-mixer 양방향 LIF, 보통 CE | 58.68 ± 0.76 | 81.03 / 45.22 / 49.78 / 13.31 | 35.98 / 97.77 | 69.25 ± 1.09 | 28.27 / 28.27 | 0.0695 | 916,224 | 4,179–4,516 |
| 섞기 없음 하한 | 58.20 ± 1.94 | 80.56 / 50.73 / 43.30 / 42.53 | 47.24 / 96.21 | 68.60 ± 0.85 | 18.66 / 18.66 | – | 323,328 | 206–218 |

**사전 고정 판정 (CinC 점수, 같은 seed끼리 짝, seed 42 / 7 / 2026, %p; "좋음" = 평균 ≥ +0.5이고 3개 중 2개 이상):**

| 질문 | A − B | 평균 | 판정 | 에너지 A/B | 기준 (2) |
|---|---|---|---|---|---|
| R1 NSMT LIF − 하한 | +3.11 / +4.26 / +3.33 | +3.57 | 좋음 | 183.21 | |
| R1 NSMT f-LIF − 하한 | +1.28 / +6.03 / +2.61 | +3.31 | 좋음 | 186.46 | |
| R1 NSMT population − 하한 | +4.16 / +5.25 / −1.18 | +2.74 | 좋음 | 173.99 | |
| R1 Spikformer식 − 하한 | +8.41 / +8.40 / +5.39 | +7.40 | 좋음 | 6.82 | |
| R1 mixer f-LIF − 하한 | +1.31 / +3.37 / −0.02 | +1.56 | 좋음 | 1.76 | |
| R1 mixer population − 하한 | +0.09 / +5.00 / +2.52 | +2.53 | 좋음 | 3.49 | |
| R1 mixer LIF − 하한 | +1.36 / +4.21 / +1.47 | +2.35 | 좋음 | 1.50 | |
| R2 NSMT f-LIF − NSMT LIF | −1.82 / +1.78 / −0.73 | −0.26 | 차이 없음 | 1.02 | |
| R2 NSMT population − NSMT LIF | +1.05 / +0.99 / −4.51 | −0.83 | 차이 없음 | 0.95 | |
| R3 mixer f-LIF − mixer LIF | −0.05 / −0.84 / −1.48 | −0.79 | **나쁨** | 1.17 | |
| R3 mixer population − mixer LIF | −1.27 / +0.79 / +1.05 | +0.19 | 차이 없음 | 2.33 | |
| R4 mixer f-LIF − Spikformer식 | −7.10 / −5.03 / −5.41 | −5.84 | **나쁨** | 0.26 | 미충족 |
| R4 mixer population − Spikformer식 | −8.32 / −3.40 / −2.88 | −4.87 | **나쁨** | 0.51 | 미충족 |
| R4 mixer LIF − Spikformer식 | −7.05 / −4.19 / −3.93 | −5.05 | **나쁨** | 0.22 | 미충족 |
| R4 NSMT LIF − Spikformer식 | −5.30 / −4.14 / −2.06 | −3.83 | **나쁨** | 26.85 | 미충족 |
| R4 NSMT f-LIF − Spikformer식 | −7.13 / −2.37 / −2.79 | −4.09 | **나쁨** | 27.32 | 미충족 |
| R4 NSMT population − Spikformer식 | −4.25 / −3.15 / −6.57 | −4.66 | **나쁨** | 25.50 | 미충족 |
| R5 (보고) NSMT LIF: CAL − 보통 CE | +3.07 / +0.86 / +3.70 | +2.54 | 좋음 | 1.00 | |
| R5 (보고) mixer LIF: CAL − 보통 CE | +0.95 / +1.27 / +3.38 | +1.87 | 좋음 | 0.99 | |

- R2–R4에서 통과 후보가 없으므로 **사전 규칙대로 fold 1–4 확증은 하지 않는다.**
- CAL 가중의 이득은 주로 잡음(F1 13–21 → 43–51)과 AF(F1 45–47 → 53–55)에서 온다.
- 가장 좋은 점수 65.60도 8단계 조사의 보고치(0.79–0.84, 분할이 다름)보다 크게 낮다. 가장 약한 곳은 AF(F1 51–60, 민감도 47–56%)다.

### SHD (시험 2,264개, 5 seed 평균 ± 표준편차, %)

| 조건 | 시험 정확도 | macro-F1 | 검증 정확도(최고 epoch) | 총 µJ (FFT / 직접 합) | 섞기·신피질 발화율 | 파라미터 | 시간 s |
|---|---|---|---|---|---|---|---|
| **Spikformer식 해마 단독 (T=4)** | **86.75 ± 1.32** | 86.41 ± 1.35 | 97.82 | 1,071.24 / 1,071.24 | – | 1,436,984 | 775–1,079 |
| NSMT, population f-LIF (보정) | 86.32 ± 0.92 | 85.46 ± 1.04 | 98.87 | 26,508.12 / 26,616.32 | 0.1197 | 2,812,416 | 10,723–11,161 |
| Neo-mixer 양방향, population f-LIF | 86.21 ± 0.68 | 85.75 ± 0.66 | 98.63 | 294.58 / 438.85 | 0.1243 | 1,441,536 | 11,055–12,080 |
| NSMT, f-LIF | 81.34 ± 0.61 | 81.16 ± 0.62 | 98.21 | 26,484.08 / 26,512.40 | 0.0761 | 2,807,808 | 10,952–11,148 |
| Neo-mixer 양방향, LIF | 80.39 ± 0.85 | 80.29 ± 0.86 | 97.50 | 263.59 / 263.59 | 0.0740 | 1,435,392 | 5,012–7,056 |
| NSMT, LIF | 80.37 ± 1.05 | 80.13 ± 1.10 | 98.24 | 26,484.59 / 26,484.59 | 0.0825 | 2,807,808 | 7,105–8,444 |
| Neo-mixer 양방향, f-LIF | 78.71 ± 1.47 | 78.55 ± 1.45 | 97.35 | 267.65 / 305.41 | 0.0695 | 1,435,392 | 10,486–11,039 |
| 섞기 없음 하한 | 76.79 ± 1.07 | 76.72 ± 1.14 | 95.78 | 253.01 / 253.01 | – | 842,496 | 470–738 |

**사전 고정 판정 (시험 정확도, seed 42 / 7 / 2026 / 123 / 1024, %p; "좋음" = 평균 ≥ +0.5이고 5개 중 4개 이상):**

| 질문 | A − B | 평균 | 판정 | 에너지 A/B | 기준 (2) |
|---|---|---|---|---|---|
| R1 NSMT LIF − 하한 | +5.43 / +2.87 / +2.21 / +3.40 / +3.98 | +3.58 | 좋음 | 104.68 | |
| R1 NSMT f-LIF − 하한 | +5.70 / +4.37 / +2.74 / +3.53 / +6.40 | +4.55 | 좋음 | 104.68 | |
| R1 NSMT population − 하한 | +8.92 / +8.44 / +9.67 / +8.57 / +12.01 | +9.52 | 좋음 | 104.77 | |
| R1 Spikformer식 − 하한 | +11.44 / +9.45 / +7.60 / +10.73 / +10.56 | +9.96 | 좋음 | 4.23 | |
| R1 mixer f-LIF − 하한 | +0.04 / +2.65 / +1.19 / +2.52 / +3.18 | +1.92 | 좋음 | 1.06 | |
| R1 mixer population − 하한 | +10.73 / +8.48 / +8.66 / +7.82 / +11.40 | +9.42 | 좋음 | 1.16 | |
| R1 mixer LIF − 하한 | +4.64 / +3.71 / +2.16 / +1.55 / +5.92 | +3.60 | 좋음 | 1.04 | |
| R2 NSMT f-LIF − NSMT LIF | +0.27 / +1.50 / +0.53 / +0.13 / +2.43 | +0.97 | **좋음** | 1.00 | |
| R2 NSMT population − NSMT LIF | +3.49 / +5.57 / +7.46 / +5.17 / +8.04 | +5.95 | **좋음** | 1.00 | |
| R3 mixer f-LIF − mixer LIF | −4.59 / −1.06 / −0.97 / +0.97 / −2.74 | −1.68 | **나쁨** | 1.02 | |
| R3 mixer population − mixer LIF | +6.10 / +4.77 / +6.49 / +6.27 / +5.48 | +5.82 | **좋음** | 1.12 | |
| R4 mixer f-LIF − Spikformer식 | −11.40 / −6.80 / −6.40 / −8.22 / −7.38 | −8.04 | **나쁨** | 0.25 | 미충족 |
| R4 mixer population − Spikformer식 | −0.71 / −0.97 / +1.06 / −2.92 / +0.84 | **−0.54** | 차이 없음 | 0.27 | **미충족(경계)** |
| R4 mixer LIF − Spikformer식 | −6.80 / −5.74 / −5.43 / −9.19 / −4.64 | −6.36 | **나쁨** | 0.25 | 미충족 |
| R4 NSMT LIF − Spikformer식 | −6.01 / −6.58 / −5.39 / −7.33 / −6.58 | −6.38 | **나쁨** | 24.72 | 미충족 |
| R4 NSMT f-LIF − Spikformer식 | −5.74 / −5.08 / −4.86 / −7.20 / −4.15 | −5.41 | **나쁨** | 24.72 | 미충족 |
| R4 NSMT population − Spikformer식 | −2.52 / −1.02 / +2.08 / −2.16 / +1.46 | −0.43 | 차이 없음 | 24.75 | 미충족 |

- **경계 사례:** SHD 양방향 population mixer − Spikformer식의 평균은 전체 정밀도로 **−0.538840%p**다. 기준 (2)의 성능 조건(−0.5%p 이내)을 0.04%p 차이로 넘지 못한다. 에너지 조건(0.27배 ≤ 0.5배)은 만족한다. 사전 규칙대로 "미충족"으로 둔다. seed별 차이의 표준편차(1.61%p)가 이 0.04%p보다 훨씬 커서, 이 판정은 seed 구성에 민감하다.
- NSMT population − Spikformer식도 −0.43%p(차이 없음)이지만 에너지가 24.75배라 기준 (2)와 무관하다.
- 검증(학습 화자의 10%)과 시험(학습에 없는 화자 포함)의 차이가 모든 조건에서 10–20%p다.

### 토큰 축 기억 (보고만; `rhythm_analysis.py`, `results/flif-v1-rhythm-{cinc,shd}/reach_summary.md`)

입력 토큰 하나를 다른 표본의 같은 위치 토큰으로 바꿨을 때, d토큰 뒤(음수는 앞) 토큰 섞기 망의 출력 스파이크가 바뀌는 비율(%)이다. NSMT는 신피질망, Neo-mixer는 첫 블록의 두 방향을 합친 출력을 잰다. 최고 검증 가중치, 시험 앞쪽 512단위, seed 평균(표준편차는 `reach_summary.md`). 실행 `bash nsmt_flif_v1/classification/scripts/run_rhythm_analysis.sh 0,1,2,3 2`(tmux `flif_reach`, 15:57–16:17, **48/48 완료·실패 0**). 토큰 간격은 CinC 0.256 s(d=10 → 2.6 s, d=50 → 12.8 s), SHD 10 ms(d=10 → 0.1 s, d=50 → 0.5 s).

| 조건 | CinC d=0 | d=5 | d=10 | d=50 | d=−10 | SHD d=0 | d=5 | d=10 | d=50 | d=−10 |
|---|---|---|---|---|---|---|---|---|---|---|
| NSMT, LIF | 15.40 | 4.49 | 1.65 | 0.01 | 0 | 6.57 | 2.10 | 0.96 | 0.01 | 0 |
| NSMT, f-LIF | 14.53 | 4.24 | 2.84 | 0.81 | 0 | 7.58 | 2.32 | 1.68 | 0.31 | 0 |
| NSMT, population | 5.32 | 6.32 | 6.05 | **4.92** | 0 | 3.27 | 5.43 | 5.99 | **7.15** | 0 |
| mixer, LIF | 19.15 | 4.33 | 1.16 | 0.01 | 0.25 | 10.13 | 1.41 | 0.40 | 0.00 | 0.11 |
| mixer, f-LIF | 16.74 | 4.28 | 1.34 | 0.16 | 0.55 | 11.28 | 1.61 | 0.56 | 0.02 | 0.35 |
| mixer, population | 15.99 | 8.03 | 5.20 | **3.42** | 5.17 | 8.59 | 5.83 | 5.40 | **5.13** | 2.85 |

- LIF의 영향은 10토큰 안에서 대부분 사라지고 50토큰 뒤에는 0이다. f-LIF는 꼬리가 조금 더 길다(NSMT d=50에서 0.81 / 0.31%).
- **population은 두 과제 모두에서 평탄하게 오래 간다**(d=50에서 3.4–7.2%). SHD의 NSMT population은 거리가 멀수록 오히려 커진다(d=0 3.27 → d=50 7.15%). 리셋하지 않는 느린 가지에 바뀐 입력이 쌓이기 때문으로 본다(추정).
- **같은 긴 기억이 CinC에서도 측정되지만 성능 이득은 SHD에서만 나타났다.** 긴 기억이 있다는 것만으로 이득이 생기지는 않는다(6–7단계 MIT-BIH와 같음). 이 측정만으로 SHD 이득의 원인이 긴 기억이라고 단정할 수는 없다. population 구성은 발화율도 더 높다(mixer 0.25–0.30 vs 0.12–0.15). 바뀌는 비율은 기본 발화율에 따라 달라지므로 조건 간 절대값 비교에는 이 차이가 섞여 있다.
- NSMT 신피질망은 바꾼 토큰 앞쪽의 변화가 24 run 모두 정확히 0이다(정방향 인과성 확인). 양방향 mixer의 앞쪽 변화는 역방향 가지의 정상 동작이다.

### 결론
- **기준 (2)는 두 과제 12개 비교에서 모두 충족되지 않았다.** 긴 문맥이 필요한 두 과제에서 Spikformer식 스파이킹 자기주의(T = 4)가 정렬된 뉴런 상태로 토큰을 섞는 모든 구성(NSMT, Neo-mixer)보다 좋거나 같다. CinC에서는 차이가 3.8–5.8%p로 크고, SHD에서는 population 구성만 0.4–0.5%p 안으로 따라붙는다.
- **population f-LIF가 처음으로 성능 이득을 냈다 — SHD에서만.** SHD에서 NSMT·mixer 모두 LIF보다 +5.8–6.0%p(5/5 seed)이고 f-LIF보다도 5/5 seed에서 높다(사전 등록 비교는 아님). CinC에서는 NSMT −0.83, mixer +0.19로 차이가 없다. 5–7단계(MIT-BIH)와 CinC에서는 이득이 없었다. 토큰 축 기억 측정에서 population의 긴 기억(d=50에서 3.4–7.2%)은 두 과제 모두에 있으므로, 차이는 과제가 그 기억을 쓸 수 있는가에 있다(원인은 미확인).
- **f-LIF는 LIF와 비슷하거나 나쁘다.** NSMT 안에서는 SHD +0.97(좋음), CinC −0.26(차이 없음); mixer 안에서는 두 과제 모두 나쁨(−0.79, −1.68).
- **두 과제 모두 토큰 섞기가 필요하다(R1 14/14 좋음).** 다만 LIF·f-LIF 섞기는 하한보다 +1.6–4.6%p로 작고, Spikformer식과 population 구성은 +7.4–10.0%p(SHD)다.
- **NSMT 구조는 같은 뉴런의 Neo-mixer와 성능이 비슷한데 에너지는 50–122배다**(CinC LIF 61.76 vs 60.54, SHD 80.37 vs 80.39; 사전 등록 비교 아님). 에너지는 T = N 해마의 반복 계산이 대부분이다.
- **사전 예상과 비교:** "두 데이터 모두 하한이 무너진다"는 맞았다(크기는 구성마다 다름). "Neo-mixer 에너지는 Spikformer의 1/4–1/2"는 맞았다(0.22–0.51배). "NSMT 에너지는 Spikformer의 약 25배"도 맞았다(24.7–27.3배). "f-LIF·population 이득은 불확실"은 SHD population에서 크게 나타났다.

### 한계
- 탐색 결과다. CinC는 fold 0 하나와 seed 3개, SHD는 seed 5개다.
- 학습률은 NSMT LIF 하나로 고른 값(1e-3)을 모든 조건에 썼고, Spikformer식을 포함해 어느 모델도 따로 조정하지 않았다.
- Spikformer식은 T = 4, 나머지는 T = N(100–117)이라 스파이크 스텝 수가 다르다. 기준 (2)는 이 차이를 포함한 총 에너지로 판정했다.
- population 뉴런의 에너지는 우리 규약(FFT / 직접 합 두 방식)이다.
- CinC 점수가 문헌보다 크게 낮다(AF 인식이 약함). 절대 수준이 아니라 같은 분할의 대조군끼리만 비교한다.
- SHD는 처음 1 s만 쓰고 10 ms 구간으로 나눴다(8단계 채택안).

### 점검
- 사전 점검 18/18(`results/checks/check_cls_stage9.txt`, commit `fe9686c8c`). 70 run 모두 학습·검증·시험·에너지 열까지 끝났다(SKIP 0). 요약 스크립트는 seed 누락·비유한 값을 "미완"으로 처리한다(이번에는 해당 없음).
- 토큰 축 기억 분석 48/48(실패 0). NSMT 신피질망의 앞쪽 변화가 모두 0인 것으로 정방향 인과성을 확인했다.

### 기록 규칙 위반 공개
- 이미 commit한 중간 기록(`239746ca1`)의 제목 시각을 같은 줄에서 "23:55"에서 "23:50"으로 직접 고쳤다(commit `9094bfaf9`, 실제 작성 시각 기준). 기존 항목은 고치지 않고 정정은 새 항목으로 쓴다는 규칙을 어겼다. 원래 값은 `239746ca1`에 남아 있다. 이후 정정은 이처럼 새 항목에 적는다.

### 감사
- 감사 97(`docs/PROJECT_LOG.md` 10-19 21:53)과 98(10-20 00:01)은 f_lif_pop_v3 추적 감사로 새 판단 근거가 없다. 감사 98은 9단계 코드를 감사 범위 밖으로 기록했고, 학습·데이터·시험 검증은 하지 않았다고 적었다.

**다음 (사용자 결정):** 선택지 — (a) SHD population mixer의 경계 결과를 새 사전 고정(추가 seed 또는 다른 검증 분할)으로 확인, (b) MIT-BIH AFDB(긴 연속 기록)로 확장, (c) SSC로 확장, (d) 여기서 9단계를 닫고 정리.

**commit/tag:** 이 항목·결과·분석·요약을 담은 commit에 태그 `exp/nsmt-flif-neo-20261020`를 붙이고 브랜치와 태그만 push한다.

---

## 2026-10-20 16:57 KST — 9단계 추가 실험 설계·구현·사전 고정: NSMT 보조 손실 옵션(끄기 / DCT 없이 원 신호 재구성 / 비중 α 0.5·0.9) × 세 뉴런 × 두 과제 — 점검 19/19, smoke 8/8, tmux에서 시작

**질문과 답 (사용자, 10-20):** "현재 비교군에 있는 'NSMT' 모델 설정은 'auxiliary loss(reconstruction loss)'가 포함된 상태야?" → 예. 코드(`train_rhythm.py`)와 학습 기록(`best_log_0.csv`의 train_mse)으로 확인했다.
- NSMT 네 조건(LIF, f-LIF, population, 보통 CE)의 손실은 0.9 × CE + 0.1 × MSE다(CinC NSMT LIF seed 42 마지막 epoch: 0.9 × 0.3324 + 0.1 × 0.2482 = 0.3240 = 기록된 손실).
- 재구성 목표는 입력의 DCT 저역 15%(평균 복원, CinC 약 0–9.4 Hz, SHD 채널별 약 0–8 Hz)를 같은 방식으로 조각낸 것이다. 디코더는 신피질 출력만 읽는 선형층 하나다.
- Spikformer식·Neo-mixer·하한은 CE만 쓴다. 그래서 9단계 R4의 "NSMT 대 Spikformer식"은 구조와 손실이 함께 다른 비교였다. 이 점을 답에서 밝혔다.

**요청 (사용자, 10-20):** "1. 보조 손실 완전 OFF 2. full time-series (w/o DCT) 를 reconstruction 3. alpha를 {0.5, 0.9} 로 변경 위 세 개의 option을 추가적으로 두 가지 task에 대해서 전부 실험해줘."
**질문 답 (AskUserQuestion):** 적용 뉴런 = LIF·f-LIF·population 모두(96 run, 약 57시간). LIF → population → f-LIF 순서로 돌리고, 뉴런 묶음이 끝날 때마다 중간 보고한다.

**브랜치·기준:** `exp/nsmt-flif-neo`, 기준 commit `ad1da15a4`(9단계 결과, 태그 `exp/nsmt-flif-neo-20261020`).

**설정 (9단계 NSMT에서 바뀌는 것만):**

| 이름 | α (보조 손실 비중) | 재구성 목표 | 손실 |
|---|---|---|---|
| 기준선 (9단계 본 run 재사용) | 0.1 | DCT 저역 15% (`--keep_ratio 0.15`) | 0.9 CE + 0.1 MSE |
| `auxoff` | 0 | 계산하지만 학습에 쓰지 않음 | CE만 |
| `full` | 0.1 | 원 신호 조각 그대로 (`--keep_ratio 0`) | 0.9 CE + 0.1 MSE |
| `a05` | 0.5 | DCT 저역 15% | 0.5 CE + 0.5 MSE |
| `a09` | 0.9 | DCT 저역 15% | 0.1 CE + 0.9 MSE |

- 기준선은 9단계 본 run(같은 분할·seed·lr·epoch)을 다시 쓴다. 9단계 학습 코드와 이번 코드의 차이는 α = 0일 때만 갈리는 분기 하나다. α > 0이면 손실 식은 그대로다(아래 c19).
- "full" 목표는 CinC에서 z-score된 125 Hz 신호 64샘플, SHD에서 2구간 × 700채널 스파이크 수(0–6)다.
- **설계상 사실(예상의 근거):** 보조 손실의 기울기는 신피질 경로(신피질 임베딩과 2층)로만 간다. 분류 손실의 기울기는 교차 주의를 거쳐 신피질에도 가지만 절반으로 줄어 있다(`model.py:263`). AdamW는 기울기 크기를 파라미터마다 정규화한다. 그래서 CE만 받는 해마·head에서는 (1 − α) 배율이 거의 영향을 주지 않는다. α가 실제로 바꾸는 것은 주로 신피질 파라미터 안에서 두 손실의 균형이다.

**코드 (`nsmt_flif_v1/classification/`):**
- `train_rhythm.py`: `--alpha 0`이면 손실 = CE(디코더에 기울기 없음; MSE는 기록만).
- `scripts/run_rhythm.sh`: `nsmt_*` 조건에 접미사 `_auxoff`(α 0) · `_full`(keep 0) · `_a05` · `_a09`를 붙인다. 접미사가 없으면 α 0.1·keep 0.15로 이전과 같다.
- `scripts/make_queue_rhythm.sh`: kind `aux`(96줄 생성기), `auxsmoke`.
- 새 `scripts/rhythm_aux_driver.sh`: 한 pool, GPU당 1개.
- `summarize_rhythm.py --aux`: 9단계 suite에서 기준선과 spk_ssa를 읽고 X1–X4를 판정한다.
- `check_cls.py` c19.

**점검 19/19 (`results/checks/check_cls_aux.txt`):** c1–c18 그대로 통과. c19 내용:
- keep 0이면 재구성 목표 = 원 신호 조각이다(C = 1 경로 최대 차이 7.2e-07, C = 7 경로 비트 동일). keep 0.15이면 다르다(최대 차이 4.3, 빈 통과 아님).
- `train_epoch`를 α 0으로 돌리면 손실 = CE(같은 값)이고 디코더 기울기는 없으며 신피질 기울기는 있다.
- α 0.5·0.9이면 손실 = (1 − α) CE + α MSE이고 디코더 기울기가 생긴다.

**smoke (`results/smoke-rhythm-aux-20261020/raw.txt`, NSMT LIF, 1 epoch, seed 42; 16:48–16:57, 8/8, SKIP 0; 실험 아님):** 아직 commit하지 않은 작업 트리(기준 `ad1da15a4` + 위 코드)에서 돌렸다. 각 run의 `logargs.txt`에서 α·keep_ratio가 의도한 값임을 확인했다. 기록된 마지막 epoch 학습 손실은 사전 식(α = 0이면 CE, 아니면 (1 − α) CE + α MSE)과 최대 6e-07 차이로 일치한다.

| 데이터 | 옵션 | α / keep | 1 epoch 점수 | 학습 손실 / CE / MSE | 총 µJ (FFT) | 시간 s |
|---|---|---|---|---|---|---|
| SHD | auxoff | 0 / 0.15 | 0.440813 | 2.47139 / 2.47139 / 0.11216 | 26,027.9 | 236 |
| SHD | full | 0.1 / 0 | 0.450972 | 2.22893 / 2.46773 / 0.07975 | 26,031.8 | 238 |
| SHD | a05 | 0.5 / 0.15 | 0.458039 | 1.24356 / 2.46702 / 0.02009 | 26,029.1 | 230 |
| SHD | a09 | 0.9 / 0.15 | 0.458922 | 0.26407 / 2.46902 / 0.01908 | 26,024.4 | 233 |
| CinC | auxoff | 0 / 0.15 | 0.323558 | 1.12644 / 1.12644 / 0.73054 | 2,894.9 | 256 |
| CinC | full | 0.1 / 0 | 0.327960 | 1.05886 / 1.12624 / 0.45248 | 2,912.1 | 252 |
| CinC | a05 | 0.5 / 0.15 | 0.324345 | 0.71469 / 1.12707 / 0.30230 | 2,874.9 | 258 |
| CinC | a09 | 0.9 / 0.15 | 0.325207 | 0.38455 / 1.12714 / 0.30204 | 2,876.7 | 251 |

- 끄기에서는 디코더가 학습되지 않아 MSE가 높게 남는다(설계대로). 9단계 smoke의 같은 seed 기준선(α 0.1)은 CinC 0.325715, SHD 0.447438이다. 1 epoch 값이라 비교에 쓰지 않는다.

**실행 (사전 고정):** tmux `flif_aux`, `bash nsmt_flif_v1/classification/scripts/rhythm_aux_driver.sh 0,1,2,3`.
- 96 run = 3 뉴런(LIF, population, f-LIF) × 4 옵션 × (CinC 3 seed 42/7/2026, fold 0 + SHD 5 seed 42/7/2026/123/1024).
- lr 1e-3, 나머지는 9단계 그대로. suite는 `flif-v1-rhythm-aux-cinc`, `flif-v1-rhythm-aux-shd`.
- 큐 순서는 LIF 묶음 → population 묶음 → f-LIF 묶음이고, 묶음 안에서는 SHD 먼저, CinC 다음이다.
- **예상 시간:** 9단계 run당 시간(CinC LIF 약 1.4 h, f-LIF·population 약 2.0 h; SHD LIF 약 2.1 h, f-LIF·population 약 3.0 h)으로 약 229 GPU시간, GPU 4장에서 약 57시간(10-23 새벽 무렵).

**판정 (9단계와 같은 규칙; 같은 seed끼리 짝):** "좋음" = 평균 ≥ +0.5%p이고 A > B인 seed가 CinC 3개 중 2개 이상, SHD 5개 중 4개 이상. 반대면 "나쁨", 그 밖은 "차이 없음", seed 누락·비유한 값은 "미완".
- X1 보조 손실 끄기: `auxoff` − 기준선(뉴런별·과제별 6개).
- X2 재구성 목표: `full` − 기준선(6개).
- X3 비중: `a05` − 기준선, `a09` − 기준선(12개).
- X4 Spikformer식과: 각 옵션 − `spk_ssa`(24개)에 기준 (2)를 적용한다. NSMT 에너지가 Spikformer식의 약 25배이므로 기준 (2)는 "좋음"일 때만 충족될 수 있다.
- 보고만: 마지막 epoch 학습 CE·MSE, 신피질 발화율, 에너지, 마지막 epoch 점수, 토큰 축 기억(끝난 뒤 별도로 돌리면 보고).
- **해석 틀(사전):** X1에서 끄기가 기준선과 차이 없으면, 보조 손실은 NSMT의 성능을 설명하지 않는다. 끄기가 좋으면 보조 손실이 분류를 방해한 것이고, 나쁘면 도운 것이다. X4에서 어느 옵션도 Spikformer식을 넘지 못하면, 9단계 R4의 NSMT 패배는 보조 손실 때문이 아니다.
- **예상(사전 기록):** 끄기와 full은 기준선과 차이가 없을 것이다(±0.5%p 안; 비중 0.1이 작고, 해마·head는 Adam 때문에 거의 영향을 받지 않음). α 0.9는 신피질이 분류보다 재구성에 맞춰져 약간 나쁠 수 있다. population 조건의 SHD 이득이 신피질 상태에서 나왔다면 특히 그렇다. CinC에서 Spikformer식을 넘는 옵션은 없을 것이다(차이 3.8–4.7%p).

**운영:** 데이터·checkpoint·TensorBoard·stdout은 로컬에 둔다. 뉴런 묶음이 끝날 때마다 중간 기록을 덧붙이고 commit·push한다. 감사는 98 이후 새 항목이 없다.

**commit:** 이 항목·코드·점검·smoke를 commit·push한 뒤 시작한다.

---

## 2026-10-21 06:19 KST — 9단계 추가 실험 중간 기록 1/3: NSMT LIF 묶음(32 run) — **보조 손실을 끄거나 목표·비중을 바꿔 좋아지는 설정은 없음(8개 비교 중 "좋음" 0)**; Spikformer식과의 차이는 그대로(−4.12 ~ −6.97%p); 원 신호 재구성은 두 과제 모두 경계에서 "나쁨"

**구분:** 10-20 16:57 항목(commit `80a79940d`)에서 사전 고정한 96 run 중 LIF 묶음의 중간 기록이다(탐색). population 묶음은 06:10에 시작했고 f-LIF 묶음이 뒤따른다. 이 항목이 속한 commit은 메시지 "stage 9 follow-up interim 1/3"으로 식별한다.

**실행:** tmux `flif_aux`, 10-20 16:57 – 10-21 06:10, **LIF 32/32 완료·SKIP 0**. run당 평균 시간(GPU당 1개): SHD 6,402–7,759 s, CinC 4,151–5,449 s. 산출물(Git): `results/flif-v1-rhythm-aux-{cinc,shd}/{raw.txt, summary.md}`(summary는 중간본 — population·f-LIF 행은 미완), 실행별 `log/flif-v1-rhythm-aux-{cinc,shd}/<DATA>/<날짜>/<run>/…`(LIF run만). checkpoint·stdout은 로컬.

### 결과 (최고 검증 가중치, 시험; CinC 3 seed / SHD 5 seed 평균 ± 표준편차, %)

| 과제 | NSMT LIF 설정 | 점수 | 마지막 epoch 점수 | 마지막 epoch 학습 CE / MSE | 신피질 발화율 | 총 µJ (FFT) |
|---|---|---|---|---|---|---|
| CinC | 끄기 (α 0) | 61.47 ± 1.37 | 60.96 ± 1.30 | 0.3865 / 0.7376 | 0.0575 | 3,482.5 |
| CinC | **기준선 (α 0.1, 저역 목표; 9단계)** | 61.76 ± 1.40 | 61.61 ± 0.72 | 0.3323 / 0.2464 | 0.0792 | 3,419.3 |
| CinC | α 0.5 | 61.03 ± 0.44 | 60.72 ± 0.85 | 0.3196 / 0.1271 | 0.1053 | 3,414.7 |
| CinC | α 0.9 | 61.02 ± 1.23 | 60.58 ± 0.99 | 0.3701 / 0.0813 | 0.1284 | 3,379.9 |
| CinC | 원 신호 재구성 (α 0.1) | 61.20 ± 1.13 | 61.41 ± 0.73 | 0.3267 / 0.3500 | 0.0810 | 3,463.7 |
| CinC | Spikformer식 (참고) | 65.60 ± 1.48 | 65.36 ± 1.17 | – | – | 127.4 |
| SHD | 끄기 (α 0) | 80.50 ± 1.25 | 80.74 ± 0.87 | 0.0030 / 0.1154 | 0.0795 | 26,471.3 |
| SHD | **기준선 (α 0.1, 저역 목표; 9단계)** | 80.37 ± 1.05 | 80.76 ± 0.57 | 0.0029 / 0.0146 | 0.0825 | 26,484.6 |
| SHD | α 0.5 | 80.08 ± 1.40 | 80.53 ± 0.41 | 0.0030 / 0.0125 | 0.0874 | 26,483.2 |
| SHD | α 0.9 | 80.24 ± 1.05 | 80.13 ± 0.36 | 0.0034 / 0.0112 | 0.0960 | 26,470.9 |
| SHD | 원 신호 재구성 (α 0.1) | 79.78 ± 0.98 | 80.89 ± 0.35 | 0.0029 / 0.0691 | 0.0810 | 26,484.1 |
| SHD | Spikformer식 (참고) | 86.75 ± 1.32 | 86.77 ± 0.97 | – | – | 1,071.2 |

(끄기의 MSE는 디코더가 학습되지 않은 값이다. 원 신호 재구성의 MSE는 목표가 달라 다른 행과 직접 비교할 수 없다.)

### 사전 고정 판정 (같은 seed끼리 짝, %p; CinC seed 42 / 7 / 2026, SHD 42 / 7 / 2026 / 123 / 1024)

| 질문 | 과제 | A − B | 평균 | 판정 |
|---|---|---|---|---|
| X1 끄기 − 기준선 | CinC | +1.04 / +0.07 / −1.98 | −0.29 | 차이 없음 |
| X1 끄기 − 기준선 | SHD | +0.09 / −1.19 / −0.22 / −0.35 / +2.34 | +0.13 | 차이 없음 |
| X2 원 신호 − 기준선 | CinC | −1.48 / +2.23 / −2.44 | −0.56 | **나쁨** |
| X2 원 신호 − 기준선 | SHD | −1.10 / −0.22 / −1.77 / −0.66 / +0.80 | −0.59 | **나쁨** |
| X3 α 0.5 − 기준선 | CinC | −1.10 / +0.44 / −1.53 | −0.73 | **나쁨** |
| X3 α 0.5 − 기준선 | SHD | −3.75 / −0.13 / +1.59 / +0.31 / +0.53 | −0.29 | 차이 없음 |
| X3 α 0.9 − 기준선 | CinC | +0.01 / +1.18 / −3.43 | −0.75 | 차이 없음 (나쁜 seed 1개) |
| X3 α 0.9 − 기준선 | SHD | −1.90 / −0.97 / +0.00 / +0.88 / +1.33 | −0.13 | 차이 없음 |
| X4 각 설정 − Spikformer식 | CinC | 4개 설정 모두 | −4.12 ~ −4.58 | **나쁨** 4/4, 기준 (2) 미충족 |
| X4 각 설정 − Spikformer식 | SHD | 4개 설정 모두 | −6.25 ~ −6.97 | **나쁨** 4/4, 기준 (2) 미충족 |

- **좋아지는 설정이 없다.** 기준선 대비 8개 비교 중 "좋음" 0, "나쁨" 3, "차이 없음" 5. "나쁨" 3개는 모두 경계(−0.56 ~ −0.73%p)이고 seed별 흩어짐(1–2%p)보다 작다.
- **LIF NSMT가 Spikformer식에 지는 것은 보조 손실 때문이 아니다.** 보조 손실을 완전히 꺼도 차이는 CinC −4.12, SHD −6.25%p로 9단계(−3.83, −6.38)와 같은 수준이다.
- **보조 손실은 신피질 발화를 늘리지만 분류에는 반영되지 않는다.** 신피질 발화율이 α와 함께 단조 증가한다(CinC 0.0575 → 0.0792 → 0.1053 → 0.1284, SHD 0.0795 → 0.0825 → 0.0874 → 0.0960). 점수는 거의 그대로다.
- **사전 예상과 비교:** "끄기는 차이 없음" — 맞음(두 과제). "원 신호 재구성은 차이 없음" — 틀림(두 과제 모두 경계에서 나쁨). "α 0.9는 약간 나쁠 수 있음" — 두 과제 모두 차이 없음(CinC 평균 −0.75이지만 나쁜 seed가 1개). "CinC에서 Spikformer식을 넘는 설정은 없음" — 맞음.

### 한계
- LIF 묶음만의 중간 결과다. population(SHD에서 9단계 최고 NSMT)·f-LIF 묶음이 남았다.
- 탐색(CinC fold 0 × 3 seed, SHD 5 seed)이다. "나쁨" 판정 3개는 기준선 −0.5%p에 가깝다.

### 점검·감사
- 32 run 모두 학습·검증·시험·에너지까지 끝났다(SKIP 0). 사전 점검 19/19(`results/checks/check_cls_aux.txt`).
- 감사 99(10-20 16:21)·100(17:01)은 f_lif_pop_v3 추적 감사로 새 판단 근거가 없다. 두 감사는 9단계 commit들을 감사 범위 밖으로 기록했다.

**다음:** population 묶음(32 run, 06:10 시작) → f-LIF 묶음. 묶음마다 중간 기록. 전체가 끝나면 결과 항목·태그.

**commit:** 이 항목·LIF 결과·중간 요약을 commit·push한다.

---

## 2026-10-21 20:12 KST — 9단계 원인 분리 실험 설계·구현·사전 고정: 1-B 위치 정보 · 1-A 도달 거리 · 1-C 해마 T = 4 · 3 population soma 가중치 (76 run) — 점검 24/24, smoke 16/20 통과(4건 공유 GPU 메모리 부족; 본 학습 전 정식 배치 smoke 재실행), 드라이버 대기 시작

**배경 (사용자 질문 "문제점과 그 원인을 분석해줘", 10-21):** 9단계 결과(태그 `exp/nsmt-flif-neo-20261020`)와 보조 손실 LIF 묶음(commit `7e1b1e98a`)을 바탕으로 문제 6개와 원인을 정리해 보고했다. 요지: (1) 조각 사이 정보 통로의 성격 차이 — 자기주의는 모든 조각을 한 번에 보고, 신피질 막전위는 2–3토큰에서 잊는다(토큰 축 기억 측정); (2) **제가 만든 비대칭** — `SSA_rel_scl`에만 상대 위치 편향이 있고 NSMT 교차 주의·Neo-mixer에는 위치 정보가 없다; (3) NSMT는 학습 데이터에 더 맞고 새 데이터에 덜 맞는다(SHD 검증 98.24 > Spikformer식 97.82인데 시험 80.37 < 86.75; 검증−시험 17.9 vs 11.1); (4) 보조 손실은 원인이 아니다(LIF 묶음); (5) T = N 해마 반복이 에너지 대부분; (6) f-LIF ≈ LIF, population은 SHD에서만 이득. 사용자가 1-B·1-A·1-C·3을 진행하기로 했고, 별도 아이디어(순방향·역방향 스트림 사이의 교차 주의)는 검토 보고 뒤 "1-A/1-C 결과를 본 뒤 결정"으로 두었다.

**아이디어 검토 요지(기록):** 채널별 T×T' 주의 지도는 스파이크 입력에서 점수가 F[t,d]·R[t',d](두 비트의 AND)뿐이라 출력[t,d] = F[t,d]·Σ_t' R[t',d]V[t',d]로 **모든 토큰이 같은 합을 받는다**(토큰별 상호작용 소멸). 채널을 헤드로 묶어 내적을 취하면 "질의 = 순방향 스트림, 키/값 = 역방향 스트림인 Spikformer식 주의"가 되고, 이것이 작동하는 형태다. 위험: 주의가 들어오면 뉴런 기억의 몫이 다시 작아질 수 있다(5단계 "자기 키/값 = 신피질 키/값"). 문헌: TIM(IJCAI 2024)·STAtten(CVPR 2025)은 반복 축 위의 시간 주의, QKFormer(NeurIPS 2024)는 토큰/채널 1차원 주의, SHD 상위 결과(SE-adLIF 95.1%, DCLS 지연 학습, STSC-SNN 92.4%)는 재귀·지연 기반, f-SNN(ICLR 2026)이 우리 f-LIF. "재귀 뉴런 상태를 질의·키로 쓰는 신호 시간 축 스파이킹 주의"는 찾지 못했다.

**브랜치·기준:** `exp/nsmt-flif-neo`, 기준 commit `7e1b1e98a`. 모든 run은 9단계 프로토콜 그대로(fold 0 × seed 42/7/2026, SHD seed 42/7/2026/123/1024, lr 1e-3, 30/50 epoch, 배치 32). 기준선은 9단계 본 run 재사용. suite `flif-v1-rhythm-fix-{cinc,shd}`.

**계획 중 측정(population 초기 발화율, 학습 모드 BN, 실제 16표본, 초기 가중치; soma 가중치별):**

| 데이터 / 모델 | LIF | psi 1.0 | 1.25 | 1.5 | 2.0 | 4.0 | 8.0 |
|---|---|---|---|---|---|---|---|
| CinC NSMT 신피질 | 0.0448 | 0.0381 | 0.0638 | 0.1057 | 0.2004 | 0.3628 | 0.4305 |
| CinC mixer | 0.0798 | 0.0373 | 0.0748 | 0.1287 | 0.2589 | 0.5483 | 0.6636 |
| SHD NSMT 신피질 | 0.0579 | 0.0690 | – | – | 0.2497 | 0.3795 | 0.4422 |
| SHD mixer | 0.0977 | 0.0817 | – | – | 0.3077 | 0.5728 | 0.6796 |

**초기 발화는 9단계 보정(1.0)에서 이미 LIF와 맞았다.** CinC에서 학습 뒤 population 신피질 발화율이 LIF의 절반(0.040 vs 0.079)인 것은 학습 중에 생긴 차이다. 가설 3("초기 보정 부족")은 초기값으로는 지지되지 않는다. 사용자 결정대로 "초기 구동을 더 세게 주면 CinC 결과가 바뀌는가"를 psi 1.5(LIF의 1.3–1.6배)·2.0(4–5배)으로 시험한다.

### 조건 (새 조건 10개 + soma 가중치 2값; 76 run)

| 가설 | 조건 | 설정 | run | pool |
|---|---|---|---|---|
| 1-B | `spk_ssa_nope` | Spikformer식(T_h 4), 상대 위치 편향 없음 (`--ssa_pe 0`) | 3 + 5 | 가벼움 |
| 1-B | `nsmt_lif_pe` | NSMT LIF(T = N) + 해마 임베딩에 학습형 절대 위치 [1, N, D] (`--pos_emb`; 선형층 출력에 더한 뒤 BN·LIF) | 3 + 5 | 무거움 |
| 1-B | `mix_lif_bidir_pe` | 양방향 spikeDE-LIF Neo-mixer + 같은 위치 임베딩 | 3 + 5 | 가벼움 |
| 1-A | `mix_lif_rec_bidir` | 양방향 Neo-mixer, 층 = spikingjelly 단일 스텝 LIF 루프 + 게이트 재귀 `tanh(g)·W_rec·s_{t−1}`(g 초기 0, `NeoLayer(recurrent=True)`) | 3 + 5 | 가벼움 |
| 1-A 대조 | `mix_sjlif_bidir` | 위와 같은 spikingjelly LIF 루프, 재귀 없음 (**계획에 없던 추가**: `lif_rec`는 뉴런 구현이 9단계 `mix_lif_bidir`의 spikeDE LIF와 달라 재귀 효과를 따로 보려면 같은 뉴런의 대조군이 필요) | 3 + 5 | 가벼움 |
| 1-A | `mix_pop_bidir_pt16` | 양방향 population mixer, 가지 τ 16/32/64/128, soma 가중치 **2.0**(c24 규칙) | 3 + 5 | 가벼움 |
| 1-C | `nsmt_lif_t4` | 해마 T_h = 4(정확한 반복) + 토큰 교차 주의(질의 = 해마 토큰, 키/값 = 신피질 토큰을 T_h로 복제, 상대 위치 편향 포함, 기울기 절반 공유 유지), 신피질 LIF T = N, 보조 손실 α 0.1·DCT 유지 (`--hippo_T 4 --hippo_xattn`) | 3 + 5 | 가벼움 |
| 1-C | `nsmt_pop_t4` | 위와 같고 신피질 population(psi 1.0) | 3 + 5 | 가벼움 |
| 3 | `nsmt_pop_psi1.5`, `nsmt_pop_psi2` | NSMT population, soma 가중치 1.5 / 2.0 (CinC만) | 3 + 3 | 무거움 |
| 3 | `mix_pop_bidir_psi1.5`, `mix_pop_bidir_psi2` | 양방향 population mixer, 1.5 / 2.0 (CinC만) | 3 + 3 | 가벼움 |

- **c24 규칙과 결과:** τ 16–128의 soma 가중치는 {1, 2, 4} 중 초기 발화율이 "τ 4–32·psi 1.0 mixer"(CinC 0.0373, SHD 0.0817)에 가장 가까운 값. 측정: CinC 1 → 0.0000, 2 → 0.0116, 4 → 0.1337; SHD 1 → 0.0038, 2 → 0.0405, 4 → 0.2020 → **두 데이터 모두 2.0**. 선택값의 초기 발화는 기준의 1/3–1/2이다(규칙상 그대로 쓰되 기록).
- **계획과 다른 점(실행 순서):** 계획은 가벼움 pool 62 run을 지금 돌고 있는 보조 손실 pool 옆에 바로 시작하는 것이었다. 그러나 보조 손실 population·f-LIF NSMT run은 GPU당 약 40 GB(LIF 묶음은 30 GB)를 써서 두 번째 작업이 들어갈 자리가 없다 — 첫 smoke(배치 32)에서 SHD `mix_lif_bidir_pe`가 메모리 부족으로 실패했다(`results/smoke-rhythm-fix-20261021/raw.txt`의 SKIP 1건, 통과 1건; 그 뒤 중단). 그래서 **두 pool 모두 보조 손실 드라이버의 "ALL DONE" 뒤에 시작**한다: 무거움 pool(GPU당 1개) + 가벼움 pool A(GPU당 1개) 동시, 무거움이 끝나면 같은 큐를 읽는 가벼움 pool B를 추가(GPU당 2개).

### 코드 (`nsmt_flif_v1/classification/`; 기존 조건 출력 비트 동일 — c1·c2·c20·c21)
- `layers.py`: `SSA_rel_scl.forward(x, mask=None, kv=None)` — kv가 있으면 키·값을 kv에서.
- `model.py`: `Embedding(pos_emb=False)`(파라미터 `pos` [1, N, D], trunc_normal 0.02, BN 앞에 더함); `Block(xattn, ssa_pe)` — xattn 경로 `kv = mx.transpose(0,2).expand(T_h)`, `x·(1 − ssa(x, kv))`, MLP; `myModel(hippo_xattn, pos_emb, ssa_pe)` — `hippo_T ≠ N`을 `hippo_xattn`에도 허용, 입력은 `_tokens_mc` 경로(정확한 T_h 반복), 신피질·디코더·보조 목표는 NSMT와 같음.
- `neo_mixer.py`: `MIXERS += lif_rec, sj_lif`(`MixerStack(recurrent=True/False)` → `NeoLayer` spikingjelly 루프; `_init_weights`가 `W_rec`의 작은 초기값을 보존); `pos_emb`.
- `config.py`: `--ssa_pe {0,1}`, `--pos_emb`, `--hippo_xattn`, `--mixer lif_rec|sj_lif`; 디렉터리 접미사 `_xaT{T}`, `_pe`, `_nope`, population mixer의 `_pt…`.
- `load_model.py`: 새 인자 전달. `scripts/run_rhythm.sh`: 새 조건, `_psi<v>` 접미사, `PT16_PSI_<DATA>`(2.0), `BS` 환경변수(smoke용). `scripts/make_queue_rhythm.sh`: kind `fixlight`/`fixheavy`/`fixsmoke`. 새 `scripts/rhythm_fix_driver.sh`. `summarize_rhythm.py --fix`. `scripts/run_rhythm_analysis.sh`: `SUITES`/`CONDS` 환경변수. `check_cls.py` c20–c24.

### 점검 24/24 (`results/checks/check_cls_fix.txt`)
- c1–c19 그대로 통과(기본 경로 비트 동일).
- c20 `--ssa_pe 0`: 상대 위치 표 없음; 초기 출력이 `pe=1`(표 0 초기화)과 비트 동일; `pe=1`에서 표가 기울기를 받음(합 1.05e-01).
- c21 `--pos_emb`: 추가 파라미터는 `encoding.pos` [1, N, 384] 하나(NSMT·mixer); 임베딩 출력 모양 불변; 가중치를 옮기고 pos를 0으로 두면 출력 비트 동일; 토큰 j에만 오프셋을 주면 두 배치 모두 토큰 j의 스파이크만 바뀜; 무작위 pos면 로짓이 달라짐(아래 smoke가 잡은 오류 뒤 보강).
- c22 `--hippo_xattn`: T_h 4, 주의 q [4, B, 117, 384]·kv [4, B, 117, 384], 신피질 인과(토큰 j 교체 → j 이전 변화 0), 신피질 토큰 교체로 블록 출력 변화, 디코더 존재, 학습 손실 = 0.9 CE + 0.1 MSE. (처음 두 번은 검사 방법 문제로 실패: 평가 모드 BN은 초기 뉴런을 모두 침묵시키고, 학습 모드 BN은 배치 통계를 다시 합산해 j 이전 토큰의 문턱 근처 스파이크를 뒤집었다. BN 통계를 한 번 고정(momentum 1)한 뒤 평가 모드로 검사하도록 고쳤다.)
- c23 `lif_rec`/`sj_lif`: 재귀 층 4개(양방향 2 × 2), g 초기 0, W_rec을 0으로 둔 모델과 출력 비트 동일, g = 1이면 달라짐, g가 기울기를 받음; `sj_lif`는 W_rec 없음; 에너지 기록기가 `blocks.0.mixer` 아래 LIFNode 4개를 신피질 경로로 잡음.
- c24: 위 표.

### smoke (배치 8, 1 epoch, seed 42; 실험 아님 — 파이프라인·설정 확인용)
GPU마다 보조 손실 NSMT(약 40 GB)가 돌고 있어 정식 배치(32)로는 자리가 없었다. 배치 8로 20개를 돌렸고(`results/smoke-rhythm-fix-20261021-bs8/raw.txt`), **16개 통과, 4개는 CinC에서 메모리 부족으로 실패**(`mix_lif_bidir_pe`, `nsmt_lif_pe`, `nsmt_pop_psi1.5`, `nsmt_pop_psi2`; 모두 공유 GPU의 빈 메모리 부족, 코드 오류 아님). 실패한 네 조건 중 `nsmt_lif_pe`·`mix_lif_bidir_pe`는 SHD에서 통과했고, `nsmt_pop_psi*`는 9단계 `nsmt_pop`과 soma 값만 다르다(c16·c24). 각 run의 `logargs.txt`에서 hippo_T·hippo_xattn·pos_emb·ssa_pe·mixer·pop_taus·pop_soma_init 값이 의도와 같음을 확인했다. **본 학습 직전에 드라이버가 정식 배치로 smoke 20개를 다시 돌리고, 실패가 있으면 본 학습을 시작하지 않는다.**

**smoke가 잡은 구현 오류(수정 완료):** 첫 구현의 위치 임베딩은 표 [1, N, D]를 선형층 출력에 그대로 더했다. 해마 배치([T·B, N, D])에서는 맞지만, Neo-mixer처럼 토큰이 0번 축에 있는 배치([N·B, 1, D])에서는 브로드캐스트로 텐서가 N배로 커지고 위치도 틀리게 붙는다. SHD `mix_lif_bidir_pe` smoke의 에너지가 대조군의 6배(1,538.9 vs 260.0 µJ, 뉴런 수 100배)로 나와 발견했다. c21이 이것을 놓친 이유는 출력 모양을 검사하지 않았기 때문이다(0 위치에서 로짓이 같다는 검사만 통과). `Embedding.forward`가 두 배치를 구분해 토큰 축에 더하도록 고치고, c21에 "임베딩 출력 모양 불변"과 "토큰 j에만 큰 오프셋을 주면 토큰 j의 스파이크만 바뀜(두 배치 모두)"을 추가했다. 고친 뒤 SHD·CinC `mix_lif_bidir_pe`를 다시 smoke했다: 두 run 모두 통과(`results/smoke-rhythm-fix-20261021-bs8b/raw.txt`), 1 epoch 점수 CinC 0.3019 / SHD 0.6210, 총 에너지 **24.2 / 260.8 µJ**(대조군 24.1 / 260.0과 같은 규모), 파라미터 961,152 / 1,473,792(= 대조군 + N × 384).

| 데이터 | 조건 | 1 epoch 점수 | 총 µJ (FFT) | 시간 s |
|---|---|---|---|---|
| SHD | spk_ssa_nope | 0.5861 | 1,049.7 | 97 |
| SHD | mix_sjlif_bidir | 0.5137 | 260.0 | 829 |
| SHD | mix_lif_rec_bidir | 0.3750 | 270.3 | 1,404 |
| SHD | mix_pop_bidir_pt16 (psi 2) | 0.7372 | 292.8 | 1,677 |
| SHD | nsmt_lif_t4 | 0.6343 | 1,297.6 | 627 |
| SHD | nsmt_pop_t4 | 0.7200 | 1,328.3 | 1,225 |
| SHD | nsmt_lif_pe | 0.5702 | 26,103.8 | 840 |
| CinC | spk_ssa_nope | 0.3548 | 105.5 | 78 |
| CinC | mix_sjlif_bidir | 0.2970 | 24.1 | 979 |
| CinC | mix_lif_rec_bidir | 0.3085 | 26.9 | 1,642 |
| CinC | mix_pop_bidir_pt16 (psi 2) | 0.3354 | 62.4 | 1,715 |
| CinC | nsmt_lif_t4 | 0.3483 | 134.3 | 632 |
| CinC | nsmt_pop_t4 | 0.3435 | 144.4 | 1,423 |
| CinC | mix_pop_bidir_psi1.5 | 0.3816 | 64.5 | 1,679 |
| CinC | mix_pop_bidir_psi2 | 0.3777 | 65.6 | 1,690 |

- 에너지 규모(사전 기록): 해마 T = 4 + 신피질 T = N인 `nsmt_*_t4`는 SHD 약 1,300 µJ(Spikformer식 1,050 + 신피질 약 260), CinC 약 135–145 µJ — 9단계 NSMT(26,500 / 3,400)의 1/20–1/25. 시간은 배치 8·공유 GPU 값이라 본 학습 추정에 쓰지 않는다.

### 판정 (사전 고정; 9단계 규칙 — 평균 ≥ +0.5%p이고 CinC 3개 중 2개·SHD 5개 중 4개; 누락·비유한 값은 미완)
- **Y (1-B)**: Y1 `spk_ssa_nope` − `spk_ssa`; Y2 `nsmt_lif_pe` − `nsmt_lif`; Y3 `mix_lif_bidir_pe` − `mix_lif_bidir`; Y4 `nsmt_lif_pe`·`mix_lif_bidir_pe` − `spk_ssa_nope`(위치 정보를 양쪽 다 뺀/다 준 비교) 및 − `spk_ssa`(기준 (2)).
- **Z (1-A)**: Z1 `mix_lif_rec_bidir` − `mix_sjlif_bidir`(같은 뉴런); 보고 `mix_sjlif_bidir` − `mix_lif_bidir`(뉴런 구현 차이); Z2 `mix_pop_bidir_pt16` − `mix_pop_bidir`; Z3 둘 − `spk_ssa`(기준 (2)); 보고: 토큰 축 기억, 학습 후 g.
- **W (1-C)**: W1 `nsmt_lif_t4` − `nsmt_lif`, `nsmt_pop_t4` − `nsmt_pop`; W2 둘 − `spk_ssa`(기준 (2)); 보고: 검증−시험 차이, 에너지.
- **V (3, CinC만)**: V1 psi 1.5 / 2 − psi 1.0(NSMT·mixer); 보고: 학습 후 신피질 발화율.
- **예상(사전 기록):** Y1 상대 위치 편향 제거는 Spikformer식을 0.5–2%p 낮추지만 NSMT·mixer보다는 여전히 높다. Y2·Y3 위치 임베딩은 CinC에서 약간 돕고 SHD에서는 차이 없음. Z1 재귀는 SHD에서 좋음(문헌상 SHD는 재귀가 중요), CinC 불확실; `sj_lif` − `lif`는 차이 없음; Z2 느린 가지는 CinC 차이 없음, SHD 불확실(초기 발화가 기준의 1/3이라 침묵 위험). W1 T = 4 해마는 T = N과 차이 없거나 좋음, 에너지 1/20; W2는 5단계("자기 키/값 = 신피질 키/값")가 맞다면 기준 (2) 충족 가능(가장 불확실). V1 차이 없음.


**실행 중 스크립트 수정 사고(공개):** 이 구현을 위해 `scripts/run_rhythm.sh`를 고치는 동안 보조 손실 pool이 같은 파일로 돌고 있었다. bash는 스크립트를 바이트 위치로 읽으므로, 학습이 끝난 뒤 다음 줄을 읽은 인스턴스 4개(CinC `nsmt_pop_auxoff` seed 42/7/2026, `nsmt_pop_full` seed 42)가 바뀐 파일의 엉뚱한 위치에서 `line 53: syntax error`로 끝나 RESULT 줄을 쓰지 못했다(pool 로그에 4건). 학습·시험 산출물은 온전하다. `collect_missing_results.py`로 같은 형식의 RESULT 줄 4개를 `results/flif-v1-rhythm-aux-cinc/raw.txt`에 덧붙였고 `collected=1`로 표시했다(`time_s`는 stdout의 "done in" 값). 18:29 이후 시작한 run은 정상이다. 재발 방지: 돌고 있는 셸 스크립트는 고치지 않고 복사본을 쓴다(메모리에 기록).

**실행:** tmux `flif_fix`, `bash nsmt_flif_v1/classification/scripts/rhythm_fix_driver.sh 0,1,2,3`(보조 손실 완료를 기다렸다가 시작). 예상: 보조 손실 완료 10-23 새벽 → 무거움 14 run 약 7시간, 가벼움 62 run 약 1일 → **10-24 새벽–낮** 종료.

**감사:** 100(10-20 17:01) 이후 새 항목 없음.

**commit:** 이 항목·코드·점검·smoke를 commit·push한 뒤 시작한다.

---

## 2026-10-21 23:26 KST — 9단계 추가 실험 중간 기록 2/3: NSMT population f-LIF 묶음(32 run) — **SHD에서는 보조 손실 비중이 클수록 좋음(α 0.9 +2.37%p, Spikformer식보다 +1.93%p로 기준 (2) 충족), CinC에서는 판정이 모두 "차이 없음" 또는 경계 "나쁨"이고 Spikformer식과의 차이는 −3.9 ~ −5.3%p 그대로** — SHD의 이득은 CinC로 옮겨가지 않았다

**구분:** 10-20 16:57 사전 고정(commit `80a79940d`)의 population 묶음 중간 기록(탐색). 이 항목이 속한 commit은 메시지 "stage 9 follow-up interim 2/3"으로 식별한다.

**실행:** tmux `flif_aux`, 10-21 06:10 – 23:2x, **population 32/32 완료·SKIP 0**. CinC `nsmt_pop_auxoff` seed 42/7/2026과 `nsmt_pop_full` seed 42의 RESULT 줄은 실행 중 스크립트 수정 사고로 산출물에서 다시 만든 것이다(`collected=1`, 10-21 20:12 항목에 공개). f-LIF 묶음(32 run)이 이어서 돈다.

### 결과 (최고 검증 가중치, 시험; CinC 3 seed / SHD 5 seed 평균 ± 표준편차, %)

| 과제 | population NSMT 설정 | 점수 | 검증(최고) | 검증 − 시험 | 신피질 발화율 | 마지막 epoch 학습 CE / MSE |
|---|---|---|---|---|---|---|
| CinC | 끄기 (α 0) | 60.77 ± 0.94 | 65.74 | 4.97 | 0.0667 | 0.4524 / 0.7449 |
| CinC | **기준선 (α 0.1; 9단계)** | 60.94 ± 2.24 | 65.88 | 4.94 | 0.0398 | 0.3730 / 0.5601 |
| CinC | α 0.5 | 61.40 ± 0.60 | 67.27 | 5.87 | 0.0595 | 0.3391 / 0.3634 |
| CinC | α 0.9 | 61.67 ± 0.62 | 66.12 | 4.45 | 0.1148 | 0.4617 / 0.2655 |
| CinC | 원 신호 재구성 | 60.31 ± 0.17 | 64.59 | 4.28 | 0.0366 | 0.3641 / 0.7044 |
| CinC | Spikformer식 (참고) | 65.60 ± 1.48 | 68.79 | 3.19 | – | – |
| SHD | 끄기 (α 0) | 85.08 ± 1.03 | 98.82 | 13.74 | 0.1297 | 0.0020 / 0.1259 |
| SHD | **기준선 (α 0.1; 9단계)** | 86.32 ± 0.92 | 98.87 | 12.56 | 0.1197 | 0.0021 / 0.0229 |
| SHD | α 0.5 | 87.46 ± 0.70 | 99.12 | 11.66 | 0.1217 | 0.0023 / 0.0169 |
| SHD | **α 0.9** | **88.68 ± 0.38** | 99.07 | **10.38** | 0.0996 | 0.0024 / 0.0133 |
| SHD | 원 신호 재구성 | 86.77 ± 0.48 | 99.09 | 12.33 | 0.1156 | 0.0020 / 0.0802 |
| SHD | Spikformer식 (참고) | 86.75 ± 1.32 | 97.82 | 11.07 | – | – |

### 사전 고정 판정 (같은 seed끼리 짝, %p; CinC seed 42 / 7 / 2026, SHD 42 / 7 / 2026 / 123 / 1024)

| 질문 | 과제 | A − B | 평균 | 판정 |
|---|---|---|---|---|
| X1 끄기 − 기준선 | CinC | −2.33 / −1.39 / +3.21 | −0.17 | 차이 없음 |
| X1 끄기 − 기준선 | SHD | +1.15 / −0.80 / −1.90 / −2.56 / −2.08 | −1.24 | **나쁨** |
| X2 원 신호 − 기준선 | CinC | −2.85 / −0.96 / +1.94 | −0.62 | **나쁨** (경계) |
| X2 원 신호 − 기준선 | SHD | +1.50 / +1.33 / −1.15 / +1.28 / −0.71 | +0.45 | 차이 없음 |
| X3 α 0.5 − 기준선 | CinC | −2.29 / +0.60 / +3.06 | +0.46 | 차이 없음 |
| X3 α 0.5 − 기준선 | SHD | +1.02 / +1.81 / +0.71 / +1.81 / +0.35 | +1.14 | **좋음** |
| X3 α 0.9 − 기준선 | CinC | −0.68 / −0.18 / +3.05 | +0.73 | 차이 없음 (좋은 seed 1개) |
| X3 α 0.9 − 기준선 | SHD | +3.80 / +3.40 / +1.28 / +1.99 / +1.37 | +2.37 | **좋음** |
| X4 각 설정 − Spikformer식 | CinC | 4개 설정 | −3.93 ~ −5.28 | 나쁨 4/4, 기준 (2) 미충족 |
| X4 α 0.9 − Spikformer식 | SHD | +1.28 / +2.39 / +3.36 / −0.18 / +2.83 | +1.93 | **좋음, 기준 (2) 충족** |
| X4 α 0.5 / 원 신호 / 끄기 − Spikformer식 | SHD | | +0.71 / +0.02 / −1.67 | 차이 없음 / 차이 없음 / 나쁨 |

- **SHD:** population에서는 보조 손실이 실제로 쓰인다. 끄면 나빠지고(−1.24), 비중을 올릴수록 좋아진다(+1.14, +2.37). 이득은 모두 새 화자 일반화에서 온다(검증은 98.8–99.1%로 같고, 검증 − 시험 차이가 13.7 → 10.4%p로 준다). LIF 묶음(어떤 설정도 차이 없음)과 정반대다.
- **CinC:** 평균은 α와 함께 오르지만(60.77 → 60.94 → 61.40 → 61.67) seed 사이 방향이 갈려 판정은 모두 "차이 없음"이다. 원 신호 재구성은 경계에서 나쁨(−0.62). Spikformer식과의 차이는 −3.9 ~ −5.3%p로 그대로다.
- **발화율의 방향이 과제마다 반대다.** CinC에서는 α가 커질수록 신피질 발화율이 오르고(0.040 → 0.060 → 0.115; 10-21 BN 점검에서 찾은 "CinC population 첫 신피질 뉴런 침묵"을 보조 손실이 일부 되살린다), SHD에서는 내려간다(0.12 → 0.10). CinC에서는 발화가 되살아나도 점수로 이어지지 않았다.
- **사전 예상과 비교:** "끄기와 원 신호는 차이 없음" — CinC 끄기만 맞음(SHD 끄기는 나쁨, CinC 원 신호는 경계 나쁨). "α 0.9는 약간 나쁠 수 있음" — 두 과제 모두 틀림(SHD 좋음, CinC 차이 없음). "CinC에서 Spikformer식을 넘는 설정은 없음" — 맞음.
- **범위(사용자 지적 10-21 반영):** SHD 결과는 원래 시간 칸 처리 안에서의 비교이므로 T = N 효과로 해석하지 않는다.

### 한계
- 탐색 결과다(CinC fold 0 × 3 seed). CinC α 0.9의 평균 +0.73은 seed 1개(+3.05)가 만든 값이다.
- 에너지는 Spikformer식의 약 25배 그대로다. SHD에서 기준 (2)는 "더 좋음" 조건으로 충족했다.

### 점검·감사
- 32 run 모두 학습·검증·시험·에너지까지 끝났다(SKIP 0). 감사 102(10-21 20:21)는 새 판단 근거가 없다.

**다음:** f-LIF 묶음(32 run, 진행 중) → 중간 기록 3/3·결과 항목. 아이디어 묶음(사용자 지시 10-21; 사전 고정은 별도 항목)은 smoke가 돌고 있다.

**commit:** 이 항목과 population 결과를 commit·push한다.

---

## 2026-10-21 01:00 KST — SHD 제외 결정과 아이디어 묶음 설계·구현·사전 고정: BiX(순방향·역방향 스트림 사이 토큰 축 교차 주의)와 사용자 원안 BiX-ch × 뉴런 8종, soma 없는 population 두 형태, Spikformer 주의 BN 대조 (**CinC만 54 run**) + 원인 분리 population 보충 — 점검 31/31, smoke 20/22(실패 2 = GPU 메모리 부족); soma 없는 두 형태(24 run)는 과다 발화가 드러나 보정을 다시 정한 뒤 별도 항목으로 시작, 나머지 30 run 시작

**SHD 제외 (사용자, 10-21 23:3x):** "혹시 현재 SHD 실험이 돌고 있는 것이 있어? SHD는 더 이상 우리의 고려되는 task가 아니게 돼. T=N 주장을 유지해야 하기 때문에."
- 그 시점 돌던 run 8개가 모두 SHD였다: 보조 손실 f-LIF 묶음 `nsmt_flif_auxoff` SHD seed 42/7/2026/123(시작 7–23분 뒤) 4개, 아이디어 묶음 smoke(SHD popk, 1 epoch) 4개.
- **조치:** (i) 대기 중인 SHD run 120개를 큐에서 뺐다(각 큐의 잠금을 잡고 편집; 보조 손실 16, 아이디어 smoke 14, 아이디어 본 학습 90; 뺀 줄은 `scripts/queues/removed-shd-20261021/`에 보관). (ii) 보조 손실 SHD run 4개는 PID로 정확히 중단했다(`results/flif-v1-rhythm-aux-shd/raw.txt`에 SKIP rc=143 네 줄). pool은 곧바로 CinC run으로 넘어갔다. (iii) SHD smoke 4개는 끝나게 두었다 — 중단하면 드라이버가 "smoke 실패"로 멈추고, popk 코드 경로 확인용으로는 쓸모가 있다(결과는 판정·주장에 쓰지 않음). (iv) 원인 분리 드라이버를 CinC만 돌도록 고쳤다(실행 전이라 안전; 원인 분리 100 → **45 run**: 가벼움 33, 무거움 12).
- **기록상 의미:** 지금까지의 SHD 결과(9단계, 보조 손실 LIF·population 묶음 — 특히 "population + α 0.9가 Spikformer식보다 +1.93%p")는 기록으로 남기되 연구 주장에서 뺀다. 보조 손실 실험의 f-LIF 묶음은 CinC 12 run만 남는다(사전 고정의 SHD 20 run은 사용자 결정으로 취소). T = N 주장은 CinC(연속 ECG)에서만 다룬다.
- 같은 GPU에서 다른 작업 계열의 ETT 학습(`etthard-2u-20261021`, GPU당 약 1.5 GB)이 돌고 있다. 건드리지 않았다.

**사용자 지시 (10-21, 5개 항목)와 답:**
1. "SHD는 이미 spiking time step과 data의 time step을 일치할 수 있는 데이터 포맷 … T=N 효과를 주장할 수 있는 task가 아닌 것 같아." → 동의. 8단계 조사에서도 SHD 논문 대부분이 10 ms 칸 하나를 한 스텝으로 넣는다(T = 칸 수). 이어서 사용자가 SHD를 과제에서 뺐다(위). T = N 주장은 CinC 같은 연속 신호에서만 가능한데, 지금 그 과제에서는 T = N NSMT가 T = 4 Spikformer식에 지고 있어 받쳐 줄 결과가 없다.
2. "아까 내가 제안했던 아이디어(bidirectional + cross-attention)는 왜 실험 안 해?" → 직전 질문에서 제가 "1-A/1-C 결과를 본 뒤 결정"을 추천했고 그 선택지가 골라졌다(비용과 "주의가 들어오면 뉴런 기억의 몫이 다시 작아질" 위험 때문). 이번에 돌린다 — 머리 묶음 형태와 **사용자 원안(채널별 T×T′ 지도)** 둘 다.
3. "Population LIF 실험 옵션도 비교에 항상 넣어줘. (구조 비교 실험 시)" + 계획 의견 "Population f-LIF와 population LIF 둘 다 비교에 넣으라는 것" → 메모리에 상시 규칙으로 기록. AskUserQuestion 범위: **"아이디어 묶음만 넓힘"** — 원인 분리 묶음에는 population f-LIF 보충 3조건만 넣고 population LIF 보충은 넣지 않는다.
4. "Population LIF/f-LIF neuron에서 soma가 꼭 필요할까? … Population 축도 두면 되지 않아? 그리고 나서 head에서 정보를 합치는 것" → 문헌 정리: 지금 구조는 가지 → soma(DH-SNN, Nat. Commun. 2024)와 같고, soma 없는 형태는 층 안 τ 이질성(Perez-Nieves 등 Nat. Commun. 2021 — SHD에서 이득 보고)이 표준이며, "줄기를 head까지 분리"는 그것과 출력 집단 투표를 합친 형태로 흔하지 않다. 사용자 질문 "보통 Population coding은 어떻게 수행돼?"에 ① 값 부호화(가우시안 수용장·집단 벡터), ② 출력 집단 투표, ③ 층 안 시간 척도 이질성, ③′ 가지 → soma로 답했다. AskUserQuestion: **두 형태 모두**(층 안 τ 그룹 / 줄기 분리).
5. "Batch Normalization을 점검해줘 … BN 이후에 Spiking Neuron의 발화량이 급격하게 줄어드는 현상이 있는지도" → 아래 점검 결과. 순서: AskUserQuestion **"아이디어 묶음 먼저"**(원인 분리 76 run보다 앞).

### BN 점검 (seed 42, 13개 모델, 시험 앞쪽 48단위; 학습 뒤 = 최고 검증 가중치·평가 모드 BN, 초기 = 같은 설정 새 가중치·학습 모드 BN; 스크립트는 scratchpad의 읽기 전용 측정, 수치는 이 항목에 기록)
- **구조:** 모든 스파이킹 뉴런 앞에 Linear + BN이 있다. 예외는 **주의 출력 뉴런(attn_lif)** 하나 — NSMT 교차 주의(MCA)와 Spikformer식 SSA 모두, 주의 점수 × 값의 결과가 BN 없이 뉴런에 들어간다(저자 코드·Spikformer 설계). BN·뉴런 없는 선형층은 분류층과 재구성 디코더(출력용)뿐이다.
- **발화가 크게 줄어드는 곳:**

| 위치 | 초기 발화율 | 학습 뒤 | 비교 |
|---|---|---|---|
| Spikformer식 SSA 주의 출력 뉴런 | SHD 0.0041, CinC **0.0007** | 0.2159 / 0.1199 | 다른 층 초기 0.04–0.06 |
| NSMT 교차 주의 출력 뉴런 | 0.0148–0.0181 | 0.049–0.149 | |
| **CinC population NSMT 첫 신피질 뉴런** | 0.0056 | **0.0073 / 0.0078 / 0.0090 (seed 3개 전부)** | LIF 0.060–0.061, SHD population 0.088–0.109 |

- 원인: (a) 주의 출력 — BN이 없고 점수 배율 384^−0.5 = 0.051·문턱 1.0이라 학습 초기 거의 침묵. (b) CinC population 첫 층 — BN 출력은 정상(평균 −0.03, 표준편차 0.97, 1을 넘는 비율 0.11)인데, BN이 평균을 0으로 맞춘 입력을 느린 리셋 없는 가지(τ 32 정상 상태 표준편차 ≈ 0.13)가 평균 내 지워 soma 합이 문턱을 거의 못 넘는다(SHD는 말소리 구간에 입력이 몰려 괜찮음). 그 밖의 층은 학습 뒤 0.05–0.26으로 붕괴 없음.
- 대응: 두 BiX 형태 모두 주의 출력 앞에 BN을 둔다("연산 + BN + 뉴런 한 세트"), 공정 비교를 위해 Spikformer식에도 같은 BN을 넣은 `spk_ssa_abn`을 추가한다. (b)는 대기 중인 원인 분리 V1(soma 가중치 1.5·2.0)이 직접 건드린다.

**브랜치·기준:** `exp/nsmt-flif-neo`, 기준 commit `9efdbc87d`. 프로토콜은 9단계 CinC 그대로(fold 0 × seed 42/7/2026, lr 1e-3, 30 epoch, 배치 32, CAL 가중 CE). 기준선은 9단계 run 재사용(`mix_lif_bidir`, `mix_flif_bidir`, `mix_pop_bidir`, `mix_none`, `spk_ssa`). suite `flif-v1-rhythm-bix-cinc`.

### 모델
- **공통 골격 = Neo-mixer:** 조각 임베딩 → 블록 1개(`x ← x·(1 − 섞기)`, `x ← x·(1 − MLP(x))`) → 조각 평균 → head. 모든 뉴런은 토큰 축을 시간으로 쓴다(T = N).
- **BiX** (`--mixer_comb xattn`): 순방향 신피질 2층 F, 역방향 2층 R(기존 `MixerStack`) → 토큰 축 교차 주의(`bix.TokenXAttn`): q = 뉴런(BN(Linear(F))), k·v = 뉴런(BN(Linear(R))), 점수_h[t, t′] = q_h[t]·k_h[t′] × 384^−0.5 + 상대 위치 편향(헤드 8, 0 초기화) → @v → **BN** → 주의 뉴런 → proj(Linear + BN + 뉴런). Neo-mixer의 OR 결합만 교차 주의로 바뀐다.
- **BiX-ch** (`--mixer_comb xattn_ch`, 사용자 원안): 점수_d[t, t′] = q[t,d]·k[t′,d](채널마다 T×T′ 지도, 헤드 합·위치 편향 없음) → 출력[t,d] = Σ_t′ 점수_d[t,t′] v[t′,d] → BN → 주의 뉴런 → proj. 0/1 스파이크에서는 출력 = q[t,d]·Σ_t′ k[t′,d] v[t′,d]·배율로 줄어든다(c26이 실제 텐서에서 차이 0으로 확인 — 토큰별 상호작용이 없음). 실험으로도 확인한다.
- **뉴런 축 (8종):**
  - LIF(대조, spikeDE), f-LIF(α 0.5): 신피질(mixer) 층만, 나머지 층은 spikingjelly LIF τ 2(9단계와 같음).
  - **population LIF** = `PopulationFLIF`에서 α = 1(pred·전체 이력 → 가지가 정확한 Euler LIF, c31: 수동 반복과 차이 0). **soma 가중치 0.5** — {0.25, 0.5, 1.0} 중 초기 mixer 발화율이 LIF mixer에 가장 가까운 값(측정: CinC 0.0019 / **0.0476** / 0.3032 vs LIF 0.0798; SHD 0.0183 / **0.1004** / 0.3424 vs LIF 0.0977). population f-LIF는 9단계대로 1.0(초기 0.0373 / 0.0817).
  - **popg_lif / popg_flif** (soma 없음, 층 안 τ 그룹): 모든 뉴런 층(임베딩·신피질·주의·MLP)의 유닛을 96 × 4 그룹(τ 4/8/16/32)으로 나눔, 각 유닛이 스스로 발화·리셋. 신피질 층 = spikeDE LIF(τ_k) 또는 f-LIF(τ_k, α 0.5), 나머지 층 = spikingjelly LIF(τ_k). 다음 선형층이 모든 그룹을 함께 읽음. 비용은 기존과 같음.
  - **popk_lif / popk_flif** (soma 없음, 줄기 분리 — 사용자 원안; `stream_mixer.StreamMixer`): 임베딩 선형층 출력을 4줄기로 복제, 줄기마다 τ_k인 같은 신경망(선형층 가중치 공유, BN만 줄기별), head에서 줄기별 조각 평균을 이어 붙여 Linear(4·384 → 클래스). 계산·에너지 약 4배. K = 1·τ 2에서 Neo-mixer(f-LIF)와 로짓이 비트 동일(c28).
  - **τ 보정(사전 규칙):** τ_k 뉴런 앞 BN의 가중치 초기값 = √((2τ_k − 1)/3) × 2(τ > 2). √ 부분은 계획대로(백색 입력에서 τ 2 LIF와 막전위 분산을 맞춤)였으나 **계획의 식만으로는 τ 32 그룹이 초기 0.2–0.7%로 c27·c28(≥ 1%)에 실패**했다(리셋 뒤 느린 회복을 반영하지 못함). 그래서 τ > 2에 곱하는 공통 배율을 {1, 1.5, 2, 3} 중 "두 데이터·네 모델의 모든 층·모든 그룹이 ≥ 1%"를 만족하는 최솟값으로 정했다. 측정(그룹 τ 4/8/16/32의 층별 최소 발화율):

| 배율 | CinC (popg_lif / popk_flif) | SHD (popg_lif / popk_flif) |
|---|---|---|
| ×1 | 0.018/0.010/0.006/0.003 · 0.017/0.010/0.006/0.003 | 0.021/0.015/0.009/0.006 · 0.024/0.014/0.008/0.003 |
| ×1.5 | 0.047/0.026/0.015/**0.008** · 0.045/0.026/0.015/**0.008** | 0.048/0.033/0.023/0.014 · 0.053/0.032/0.019/0.011 |
| **×2** | 0.073/0.041/0.024/0.014 · 0.072/0.042/0.024/0.013 | 0.080/0.056/0.037/0.023 · 0.087/0.054/0.032/0.018 |
| ×3 | 0.114/0.069/0.041/0.024 · 0.113/0.069/0.041/0.024 | 0.133/0.094/0.066/0.041 · 0.140/0.095/0.059/0.036 |

- **원인 분리 보충(population f-LIF):** `nsmt_pop_pe`(무거움), `mix_pop_bidir_pe`, `mix_pop_rec_bidir`(population soma에 게이트 재귀 전류 tanh(g)·W_rec·s_{t−1}, g 초기 0 — `layers.RecurrentPopulationFLIF`; `neurons.py` 불변, c8).

### 조건 (아이디어 묶음, CinC 3 seed — SHD 제외로 144 → 54 run)
| 묶음 | 조건 | run |
|---|---|---|
| BiX | `bix_{lif, flif, pop_lif, pop_flif, popg_lif, popg_flif, popk_lif, popk_flif}` | 8 × 3 = 24 |
| BiX-ch | `bixch_{lif, flif, pop_lif, pop_flif}` (원안 형태 확인용; soma 없는 두 형태는 BiX·mixer에서 비교하므로 제외) | 4 × 3 = 12 |
| soma 비교 (Neo-mixer, OR) | `mix_pop_lif_bidir`(새 기준선), `mix_popg_{lif,flif}_bidir`, `mix_popk_{lif,flif}_bidir` | 5 × 3 = 15 |
| 주의 BN 대조 | `spk_ssa_abn` | 3 |

원인 분리 묶음: CinC만 45 run(보충 `nsmt_pop_pe`·`mix_pop_bidir_pe`·`mix_pop_rec_bidir` 9 run 포함; 아이디어 묶음 뒤 자동 시작).

### 코드 (`nsmt_flif_v1/classification/`; 기존 조건 출력 비트 동일 — c1·c2·c13–c24)
- 새 `bix.py`(`TokenXAttn`, `StreamSpikeLinear`), 새 `stream_mixer.py`(`StreamMixer`, `StreamNeurons`).
- `neo_mixer.py`: `Block(comb='or'|'xattn'|'xattn_ch')`, 뉴런 `pop_lif`·`pop_rec`·`popg_lif`·`popg_flif`(그룹 τ 전 층 + BN 보정).
- `layers.py`: `GroupNeuron`, `tau_gain`(TAU_GAIN_SLOW = 2), `group_gamma`, `sj_lif`, `RecurrentPopulationFLIF`, `build_neo_neuron('pop_lif'|'pop_rec')`, `SSA_rel_scl(attn_bn)`.
- `model.py`: `attn_bn` 전달. `config.py`: `--mixer_comb`, `--attn_bn`, mixer 선택지, 디렉터리 접미사(`_xa`, `_xach`, `_abn`, `_smix-…`). `load_model.py`: `streamMixer`. `energy.py`: population LIF는 이력 항 없는 에너지(α = 1은 Euler). `train_rhythm.py`: 끝에 최대 GPU 메모리 출력.
- `scripts/run_rhythm2.sh`: **돌고 있는 `run_rhythm.sh`의 복사본**(10-21 사고 뒤 규칙) + 새 조건; 원인 분리 큐도 이것을 쓴다(상위 집합). `scripts/make_queue_rhythm.sh`: kind `bixlight`/`bixheavy`/`bixsmoke`, fix kind에 보충 3조건. 새 `scripts/rhythm_bix_driver.sh`. `summarize_rhythm.py --bix`, `--fix`에 Y2p·Y3p·Z1p. `rhythm_analysis.py`: 줄기 축을 펼쳐 측정.

### 점검 31/31 (`results/checks/check_cls_bix.txt`)
- c1–c24 그대로 통과.
- c25 BiX: 모든 뉴런 T = N, 주의 지도 [B, 1, 8, N, N], q는 F·k/v는 R에서만, 토큰 j 교체가 j 앞 토큰 출력도 바꿈.
- c26 BiX-ch: 주의 BN 직전 출력 = q·Σk v·배율과 **차이 0**(머리 묶음 형태는 1.28로 다름).
- c27 popg: 그룹 τ·BN 보정 확인, 모든 층·그룹 초기 발화율 ≥ 1%(최소 CinC 0.0137, SHD 0.0228).
- c28 popk: K = 1·τ 2·가중치 복사 → Neo-mixer(f-LIF)와 **로짓 비트 동일**(state dict 51/51 정렬); τ가 같으면 4줄기 출력 동일; head 입력 1,536; 모든 층·줄기 ≥ 1%(최소 CinC 0.0134).
- c29 pop_rec: g = 0이면 population f-LIF mixer와 비트 동일, g가 기울기를 받음, 재귀 경로를 키우면(g = 1, W_rec × 100) 출력이 달라짐(처음엔 초기 W_rec ± 0.005가 스파이크를 하나도 바꾸지 못해 검사가 너무 약했다 — 고침).
- c30 `--attn_bn`: 추가 파라미터는 attn_bn뿐, 끄면 기본 모델과 비트 동일, 초기 주의 발화율 0.0000 → 0.0463.
- c31 population LIF: 가지 상태 = 수동 Euler 반복(차이 0), soma 출력 0/1, 초기 mixer 발화율(psi 0.5) CinC 0.0476 / SHD 0.1004.

### smoke (정식 배치 32, 1 epoch, seed 42; 10-21 23:25 – 10-22 00:57; 실험 아님)
- `results/smoke-rhythm-bix-20261021/raw.txt`: **RESULT 20, SKIP 2.** SHD 4개는 SHD 제외 전에 시작한 것이라 끝까지 두었다(판정에 쓰지 않음). CinC 18개 중 16개 통과.
- **실패 2건 — CinC `bix_popk_flif`, `mix_popk_flif_bidir`: GPU 메모리 부족**(이 job이 5.34 GB를 잡았을 때 남은 공간 11 MB). 보조 손실 CinC f-LIF NSMT(GPU당 약 40–45 GB)와 다른 작업 계열의 ETT 학습(GPU당 약 1.5 GB) 옆에서 돌렸기 때문이다. 코드 오류는 아니다(같은 모델이 SHD와 CinC LIF판에서 완주). 남는 메모리를 GPU당 약 7 GB로 본 제 추정이 GPU 0·1에서 틀렸다(45.5 / 47.3 GB 사용 중). 드라이버는 사전 규칙대로 smoke 뒤 멈췄다(00:57).
- 최대 GPU 메모리(train_rhythm 출력): BiX·BiX-ch 1.9–3.6 GB, SHD 줄기 분리 4.5–5.1 GB.
- 에너지 규모 확인: CinC 줄기 분리(LIF) BiX 168.9 µJ vs τ 그룹(LIF) BiX 52.1 µJ → 약 3.2배(4줄기 설계와 맞는 규모). Spikformer식 + 주의 BN 108.0 µJ(9단계 Spikformer식 127.4).

| CinC smoke | 1 epoch 점수 | 총 µJ (FFT) | 시간 s |
|---|---|---|---|
| bix_lif / bix_flif | 0.3107 / 0.3474 | 32.8 / 37.4 | 297 / 475 |
| bix_pop_lif / bix_pop_flif | 0.2740 / 0.3003 | 44.5 / 72.3 | 582 / 631 |
| bixch_lif / bixch_flif | 0.2772 / 0.2914 | 31.6 / 36.7 | 345 / 602 |
| bixch_pop_lif / bixch_pop_flif | 0.2800 / 0.2919 | 43.6 / 71.2 | 616 / 518 |
| mix_pop_lif_bidir | 0.3525 | 35.2 | 493 |
| spk_ssa_abn | 0.3397 | 108.0 | 50 |
| bix_popg_lif / bix_popg_flif | **0.2488 / 0.2488** | 52.1 / 49.0 | 1,136 / 1,956 |
| mix_popg_lif / mix_popg_flif | **0.2488 / 0.2488** | 30.2 / 32.3 | 667 / 1,572 |
| bix_popk_lif / mix_popk_lif | **0.2503 / 0.2487** | 168.9 / 80.4 | 1,160 / 1,125 |

- **soma 없는 두 형태의 과다 발화 (smoke가 잡은 보정 문제):** popg·popk 6개는 1 epoch 뒤 시험에서 거의 모두 "정상"으로만 예측했다(0.2488 = 정상만 맞힐 때의 CinC 점수). 학습 손실(1.13–1.18)은 BiX LIF(1.15)와 같은 수준이라 학습 실패라고 보지는 않는다. 그러나 층별 발화율이 기준 모델보다 훨씬 높다. 초기(학습 전, 실제 CinC 16표본, 학습 모드 BN)에 다시 재었다:

| 층 | LIF mixer (기준) | popg_lif τ 4/8/16/32 | popk_lif τ 4/8/16/32 |
|---|---|---|---|
| 임베딩 | 0.029 | 0.072 / 0.041 / 0.025 / 0.013 | 0.071 / 0.042 / 0.024 / 0.013 |
| 신피질 1층 | 0.037 | 0.140 / 0.144 / 0.146 / 0.146 | 0.146 / 0.142 / 0.137 / 0.130 |
| 신피질 2층 | 0.041 | **0.265 / 0.288 / 0.310 / 0.330** | **0.223 / 0.275 / 0.322 / 0.347** |
| 주의 q (BiX) | 0.038 | 0.164 / 0.124 / 0.087 / 0.061 | – |
| MLP 1층 | 0.035 | 0.075 / 0.047 / 0.029 / 0.018 | 0.078 / 0.047 / 0.027 / 0.015 |

  원인: τ 보정 배율 ×2는 "모든 층·그룹 ≥ 1%"라는 하한만 맞췄고 상한이 없었다. 하한을 묶은 것은 spikingjelly LIF 층(임베딩·MLP)의 느린 그룹이었는데, 같은 배율을 받은 spikeDE 신피질 뉴런은 리셋이 θ/τ만 빼는 방식이라(τ 32면 문턱의 1/32) 느린 그룹일수록 문턱 근처에 머물며 계속 발화한다. 그래서 신피질이 기준의 3–9배로 발화한다. 이대로 돌리면 "soma 제거" 효과와 "과다 발화" 효과가 섞인다.
  **결정:** popg·popk 8조건(24 run)은 보류하고, 뉴런 종류별로 초기 발화율을 기준(τ 2 같은 층)에 맞추는 보정 규칙을 다시 정해 점검·smoke한 뒤 **별도 사전 고정 항목**으로 시작한다(판정 정의 P1·B1·B3 해당 행은 그대로 둔다). 나머지 10조건(30 run)은 보정과 무관하므로 지금 시작한다.

### 실행
- smoke 드라이버 `rhythm_bix_driver.sh`(10-21 23:25 – 10-22 00:57, smoke 실패 규칙으로 정지) 다음은 새 드라이버 `scripts/rhythm_bix_driver2.sh`(tmux `flif_bix`)가 맡는다:
  - 큐 A = 보정이 정해진 10조건 30 run(`bix`·`bixch` × LIF·f-LIF·population LIF·population f-LIF, `mix_pop_lif_bidir`, `spk_ssa_abn`). 이 항목 commit 뒤 `scripts/queues/bix.go`를 만들면 지금 메모리 여유가 있는 GPU 2·3에서 1개씩 시작, 보조 손실 "ALL DONE" 뒤 GPU 0–3에 2개씩으로 늘림.
  - 큐 B = popg·popk 24 run. 보정 재설정 항목 commit 뒤 `scripts/queues/bix_b.go`를 만들면 정식 배치 smoke(8조건, 실패 시 정지) → 본 학습.
  - 두 큐가 끝나면 `summarize_rhythm.py --bix` → `rhythm_fix_driver.sh`(원인 분리 CinC 45 run).
- **계획과 다른 점:** (a) 계획은 아이디어 묶음을 보조 손실 종료 뒤에 시작하는 것이었으나, mixer 수준 run의 메모리가 작아(smoke 최대 1.9–3.6 GB) 메모리 여유가 있는 GPU에서 **사전 고정 직후 바로 시작**한다(사용자 결정 "아이디어 묶음 먼저"를 더 일찍 실현). (b) popg·popk `_lif`의 비신피질 층은 계획의 spikeDE LIF 대신 spikingjelly LIF(τ_k) — 다른 모든 모델과 같은 뉴런이고, K = 1 비트 동일 검사(c28)가 가능하다. (c) population LIF soma 0.5는 위 측정 규칙으로 정했다. τ 보정 배율 ×2는 smoke에서 과다 발화가 드러나 popg·popk와 함께 보류하고 다시 정한다. (d) 대기 중이던 원인 분리 드라이버(`tmux flif_fix`, 시작한 job 없음, 20:12부터 대기)는 종료하고 이 드라이버가 이어받는다.
- **예상 시간(SHD 제외 뒤):** 보조 손실은 CinC f-LIF 12 run만 남아 10-22 낮 무렵 끝난다(추정). 아이디어 묶음 54 run은 10-23 무렵, 원인 분리 45 run은 10-24 무렵 끝난다(추정).

### 판정 (사전 고정; 9단계 규칙 — 평균 ≥ +0.5%p이고 seed 3개 중 2개 이상; 누락·비유한 값은 미완)
- **B1 결합 방식:** `bix_n` − Neo-mixer(OR) 같은 뉴런 (8개 전부; 9단계 `mix_lif/flif/pop_bidir` 재사용, 나머지는 이 묶음).
- **B2 Spikformer식과:** `bix_n` − `spk_ssa`, − `spk_ssa_abn` (기준 (2)).
- **B3 BiX 안의 뉴런:** 각 뉴런 − `bix_lif`; 분수 차수 효과 = f-LIF − LIF 짝 4쌍(`flif/lif`, `pop_flif/pop_lif`, `popg_flif/popg_lif`, `popk_flif/popk_lif`).
- **B4 원안 형태:** `bixch_n` − `bix_n`, `bixch_n` − Neo-mixer(OR) (n = lif, flif, pop_lif, pop_flif).
- **P1 soma:** 차수(LIF·f-LIF)마다 그룹 − soma, 줄기 − soma, 줄기 − 그룹(분리 효과); Neo-mixer와 BiX 각각.
- **F1:** Neo-mixer population f-LIF − population LIF.
- **A1:** `spk_ssa_abn` − `spk_ssa`.
- 원인 분리 보충(원인 분리 요약에 포함): Y2p `nsmt_pop_pe` − `nsmt_pop`, Y3p `mix_pop_bidir_pe` − `mix_pop_bidir`, Z1p `mix_pop_rec_bidir` − `mix_pop_bidir`.
- 보고: 토큰 축 기억, 그룹·줄기별 발화율, 에너지, 주의 초기·학습 뒤 발화율, CinC population 첫 층 발화율, 학습 뒤 g.
- **예상(사전 기록):** B1 교차 주의는 OR보다 좋음(전역 접근) — +1%p 이상. B2 CinC는 여전히 Spikformer식보다 낮을 가능성이 큼. B3 분수 차수 효과는 대부분 차이 없음. B4 원안 형태는 머리 묶음보다 나쁘고 Neo-mixer(OR)와 비슷. P1 그룹 ≈ soma, 줄기는 차이 없거나 약간 좋음(에너지 4배). F1 차이 없음. A1 CinC에서 약간 좋음.

**감사:** 102(10-21 20:21)까지 새 판단 근거 없음.

**commit:** 이 항목·코드·점검·smoke를 commit·push한 뒤 `bix.go`를 만들어 본 학습을 시작한다.

---

## 2026-10-22 01:24 KST — 아이디어 묶음 보충 사전 고정: soma 없는 population(popg·popk) 24 run의 보정 규칙을 "층별 발화율 맞춤"으로 다시 정함 — 모든 층·그룹의 초기 발화율이 기준 모델 같은 층의 0.98–1.02배, 점검 31/31

**구분:** 01:00 항목(commit `12caf85e1`)에서 보류한 popg·popk 8조건(24 run, CinC)의 사전 고정 보충. 조건·판정 정의(B1·B3·P1 해당 행)는 01:00 항목 그대로이고, 바뀌는 것은 BN 가중치 초기값(τ 보정)뿐이다.

**왜 다시 정했나:** 10-21의 규칙(√((2τ − 1)/3) × 2)은 "모든 층·그룹 ≥ 1%"라는 하한만 맞춰, spikeDE 신피질 뉴런을 기준의 3–9배로 과다 발화시켰다(01:00 항목 표). 첫 대안으로 뉴런 종류별 표(spikingjelly LIF / spikeDE LIF / spikeDE f-LIF마다, τ 2 뉴런과 같은 초기 발화율을 내는 이득을 대표 입력에서 이분 탐색)를 만들었으나, 신피질 **2층**의 느린 그룹이 여전히 기준의 3.5배(popg_lif)·4.6배(popk_lif)·1.8–2.4배(f-LIF판)였다 — 2층 입력은 1층 스파이크라 분포가 달라 한 표로 맞지 않았다.

**규칙 (사전 고정):** `calibrate_groups.py` — 모델마다(popg_lif / popg_flif / popk_lif / popk_flif × 결합 OR / 교차 주의 = 8개), 그룹 뉴런 층을 순전파 순서대로 하나씩: 그 층이 실제로 받는 입력(위층 보정 뒤)을 잡아, τ 그룹마다 BN 가중치를 이분 탐색(25단계)해 그룹의 초기 발화율이 **기준 모델(같은 결합의 spikeDE LIF / f-LIF Neo-mixer) 같은 층의 발화율**과 같아지게 한다. 데이터: CinC fold 0, seed 42의 학습 창 0–31, 모델 seed 0, 학습 모드 BN. 결과는 고정 표 `calib/tau_gains_<model>_<mixer>_<comb>.json`으로 저장하고, 모델 생성자가 τ 4/8/16/32일 때 불러 쓴다(`layers.apply_tau_calibration`; 표가 없거나 그룹 층이 빠지면 오류로 멈춤). 모든 run이 같은 초기값에서 시작한다. 실행 기록 `log/calibrate_groups-20261022.log`.

**보정 결과 (BN 가중치, τ 4/8/16/32; 일부 층):**

| 모델 / 결합 | 임베딩 | 신피질 1층 | 신피질 2층 | 주의 q | MLP 1층 |
|---|---|---|---|---|---|
| popg_lif / OR | 1.88 / 3.73 / 7.54 / 17.38 | 1.59 / 2.39 / 3.44 / 4.82 | 1.08 / 1.37 / 1.72 / 2.41 | – | 1.95 / 3.78 / 7.78 / 17.36 |
| popg_lif / 교차 주의 | 1.86 / 3.75 / 7.80 / 17.03 | 1.62 / 2.39 / 3.35 / 4.82 | 1.12 / 1.38 / 1.74 / 2.28 | 1.37 / 2.40 / 4.36 / 8.32 | 1.94 / 3.71 / 7.71 / 17.30 |
| popg_flif / OR | 1.88 / 3.73 / 7.54 / 17.38 | 1.73 / 3.11 / 5.57 / 10.23 | 1.49 / 2.48 / 4.12 / 7.70 | – | 1.94 / 3.75 / 7.75 / 17.18 |
| popk_lif / OR | 1.91 / 3.70 / 7.69 / 17.18 | 1.64 / 2.45 / 3.44 / 4.64 | 1.37 / 1.55 / 1.64 / 1.73 | – | 1.95 / 3.81 / 7.83 / 16.78 |
| popk_flif / 교차 주의 | 1.91 / 3.72 / 7.75 / 17.36 | 1.76 / 3.11 / 5.55 / 9.89 | 1.63 / 2.56 / 3.99 / 6.24 | 1.80 / 3.06 / 5.02 / 8.56 | 1.94 / 3.78 / 7.69 / 16.45 |

(전체 8개 표와 모든 층은 `calib/*.json`.) 리셋이 θ/τ만 빼는 spikeDE LIF는 같은 τ에서도 spikingjelly LIF보다 훨씬 작은 이득(τ 32: 4.6–4.8 vs 17)만 필요하다는 것이 이전 과다 발화의 원인을 다시 확인해 준다.

**점검 31/31 (`results/checks/check_cls_bix2.txt`):** c1–c24·c25·c26·c29–c31 그대로. c27·c28을 "모든 층·그룹의 초기 발화율이 기준 모델 같은 층의 0.5–2배이고 ≥ 1%"로 강화(CinC만):

| 모델 | OR: 기준 대비 비율 범위 | 교차 주의: 비율 범위 | 최소 발화율 |
|---|---|---|---|
| popg_lif | 1.00 – 1.00 | 0.98 – 1.00 | 0.0273 / 0.0279 |
| popg_flif | 1.00 – 1.00 | 0.99 – 1.02 | 0.0273 / 0.0279 |
| popk_lif | 1.00 – 1.00 | 0.99 – 1.01 | 0.0274 / 0.0279 |
| popk_flif | 1.00 – 1.00 | 0.99 – 1.00 | 0.0274 / 0.0279 |

c28의 K = 1·τ 2 비트 동일 검사는 그대로 통과(보정은 τ 4/8/16/32에서만 적용).

**실행:** `tmux flif_bix`의 `rhythm_bix_driver2.sh`가 `scripts/queues/bix_b.go`(이 항목 commit 뒤 생성)를 보고, **보조 손실 pool이 끝나 메모리가 비면**(popk f-LIF는 공유 GPU에서 메모리 부족이 났다) 8조건 정식 배치 smoke(실패 시 정지) → 본 학습 24 run을 GPU당 2개로 돌린다. 큐 A(30 run)는 그 사이 계속 돈다.
- **운영 기록:** 큐 A는 01:02부터 드라이버의 GPU 2·3 pool에 더해, 메모리 여유가 생긴 GPU 0·1에 같은 큐를 읽는 pool을 하나 더 띄웠다(`tmux flif_bix_a01`, 큐 잠금 공유). 01:00 항목의 "GPU 2·3에서 1개씩"과 다르다. 결과에는 영향이 없다(run마다 같은 명령).

**판정·예상:** 01:00 항목 그대로. 다만 P1(soma 대 soma 없음)의 비교는 이제 **초기 발화율이 맞춰진 상태**의 비교다(soma population은 9단계·이번 묶음의 보정값 그대로).

**commit:** 이 항목·보정 스크립트·표·점검을 commit·push한 뒤 `bix_b.go`를 만든다.

---

## 2026-10-22 06:38 KST — 9단계 추가 실험(NSMT 보조 손실 옵션) 결과: **CinC에서는 세 뉴런 모두 어떤 보조 손실 설정도 기준선보다 좋지 않음(12개 비교 중 "좋음" 0, "나쁨" 5) — NSMT가 Spikformer식에 지는 것(−3.9 ~ −5.3%p)은 보조 손실 때문이 아니다**; SHD 결과(population + α 0.9가 Spikformer식보다 +1.93%p)는 SHD 제외 결정으로 연구 주장에서 뺀다 — 태그 `exp/nsmt-flif-neo-20261022`

**구분:** 10-20 16:57 사전 고정(commit `80a79940d`)의 완료 기록(탐색). 중간 기록 1/3(LIF, `7e1b1e98a`), 2/3(population, `9efdbc87d`) 다음의 f-LIF 묶음과 종합이다. 이 항목이 속한 commit에 태그 `exp/nsmt-flif-neo-20261022`를 붙인다.

**실행:** tmux `flif_aux`, 10-20 16:57 – 10-22 06:30, 드라이버 "ALL DONE". CinC 36 run(뉴런 3 × 옵션 4 × seed 3) 완료·SKIP 0(RESULT 4줄은 실행 중 스크립트 수정 사고로 산출물에서 다시 만든 것, `collected=1`). SHD는 LIF·population 40 run 완료, f-LIF 20 run은 10-21 23:3x 사용자 결정(SHD 제외)으로 취소 — 실행 중이던 4개는 중단(SKIP rc=143), 대기 16개는 큐에서 뺐다. (정정: 01:2x 항목의 보정 실행 기록 `log/calibrate_groups-20261022.log`는 Git 제외 규칙에 걸려 로컬에만 있다; 이득 값은 `calib/*.json`과 그 항목의 표에 있다.)

### CinC 결과 (fold 0 시험, 최고 검증 가중치, seed 42/7/2026 평균 ± 표준편차, CinC 점수 %)

| NSMT 뉴런 | 끄기 (α 0) | **기준선 (α 0.1, 저역)** | α 0.5 | α 0.9 | 원 신호 (α 0.1) | 신피질 발화율 (끄기 → 0.1 → 0.5 → 0.9) |
|---|---|---|---|---|---|---|
| LIF | 61.47 ± 1.37 | 61.76 ± 1.40 | 61.03 ± 0.44 | 61.02 ± 1.23 | 61.20 ± 1.13 | 0.058 → 0.079 → 0.105 → 0.128 |
| f-LIF | 61.36 ± 1.06 | 61.50 ± 1.20 | 60.86 ± 0.21 | 60.66 ± 0.53 | 61.38 ± 1.15 | 0.054 → 0.088 → 0.111 → 0.129 |
| population f-LIF | 60.77 ± 0.94 | 60.94 ± 2.24 | 61.40 ± 0.60 | 61.67 ± 0.62 | 60.31 ± 0.17 | 0.067 → 0.040 → 0.060 → 0.115 |
| Spikformer식 (참고) | | 65.60 ± 1.48 | | | | |

**사전 고정 판정 (CinC, 기준선 대비 %p; seed 42 / 7 / 2026):**

| 질문 | LIF | f-LIF | population f-LIF |
|---|---|---|---|
| X1 끄기 | −0.29, 차이 없음 | +2.25 / −0.60 / −2.07 = −0.14, 차이 없음 | −0.17, 차이 없음 |
| X2 원 신호 | −0.56, **나쁨** | +1.38 / −1.87 / +0.14 = −0.12, 차이 없음 | −0.62, **나쁨** |
| X3 α 0.5 | −0.73, **나쁨** | +0.80 / −1.42 / −1.30 = −0.64, **나쁨** | +0.46, 차이 없음 |
| X3 α 0.9 | −0.75, 차이 없음 | +1.15 / −1.67 / −2.00 = −0.84, **나쁨** | +0.73, 차이 없음 |
| X4 각 옵션 − Spikformer식 | −4.12 ~ −4.58, 나쁨 4/4 | −4.21 ~ −4.93, 나쁨 4/4 | −3.93 ~ −5.28, 나쁨 4/4 |

- **보조 손실은 CinC에서 NSMT의 성능을 설명하지 않는다.** 끄기(X1)는 세 뉴런 모두 차이 없음이고, Spikformer식과의 차이는 어떤 설정에서도 −3.9 ~ −5.3%p로 9단계(−3.83 ~ −4.66)와 같은 수준이다(기준 (2) 12/12 미충족).
- 비중을 올리면 LIF·f-LIF는 약간 나빠지는 쪽(4개 중 3개 "나쁨"), population은 평균이 오르지만 seed가 갈려 판정은 차이 없음이다. 모든 "나쁨"은 −0.56 ~ −0.84%p로 seed 흩어짐(1–2%p) 안쪽이다.
- 신피질 발화율은 세 뉴런 모두 α와 함께 오른다(보조 손실이 신피질을 더 발화시킴). 성능에는 반영되지 않는다.
- **SHD(기록만, 주장에서 제외):** LIF는 어떤 설정도 차이 없음, population은 α 0.5·0.9에서 좋음(+1.14 / +2.37%p)이고 α 0.9가 Spikformer식보다 +1.93%p였다(중간 기록 1/3·2/3). SHD는 원래 시간 칸 데이터라 T = N 주장에 쓸 수 없어 10-21에 과제에서 뺐다. 이 SHD 이득이 CinC로 옮겨가지 않았다는 점(CinC population α 0.9: 차이 없음, Spikformer식보다 −3.93%p)만 기록해 둔다.
- **사전 예상과 비교:** "끄기와 원 신호는 차이 없음" — 끄기는 3/3 맞음, 원 신호는 LIF·population에서 경계 "나쁨"이라 틀림. "α 0.9는 약간 나쁠 수 있음" — f-LIF만 맞음(LIF·population 차이 없음). "CinC에서 Spikformer식을 넘는 설정은 없음" — 맞음.

### 한계
- 탐색 결과다(CinC fold 0 × seed 3). "나쁨" 판정은 모두 기준선 −0.5%p 경계 근처다.
- 보조 손실 비중은 0–0.9만 보았고, 재구성 목표는 저역 15%와 원 신호 두 가지뿐이다.

### 점검·감사
- CinC 36 run 모두 학습·검증·시험·에너지까지 끝났다(SKIP 0). 감사 103–105는 새 판단 근거가 없다.

**다음:** 아이디어 묶음(큐 A 30 run 진행 중, 큐 B 24 run의 smoke가 06:34 시작)과 원인 분리 묶음(CinC 45 run, 아이디어 묶음 뒤 자동)이 이어진다.

**commit/tag:** 이 항목·f-LIF 결과·요약을 commit하고 태그 `exp/nsmt-flif-neo-20261022`를 붙여 브랜치와 태그만 push한다.

---

## 2026-10-22 11:01 KST — 선형 합 Neo-mixer 사전 고정(CinC 12 run)과 원인 분리 묶음 일정 변경(가벼운 33 run 지금 시작), 사용자 질문 답(층 수·잔차 연결) — 점검 32/32, smoke 4/4

**사용자 질문·제안 (10-22):**
1. "Neo mixer에서 역방향 순방향 각 나온 값을 linear 통과 하여 가중치합을 하는 것은 어때? 그리고 역방향 순방향 각각 몇개의 레이어로 쌓여있어?" → **각 방향 2층**(NeoLayer = Linear 384→384 + BN + 뉴런; 두 방향 가중치 따로; 블록 1개; 9단계 `mix_lif_bidir` run의 `logargs.txt`·모듈 목록으로 확인). 제안 분석: OR는 학습하는 것이 없고 어느 방향이 발화했는지 구분하지 못한다. 선형 합은 두 방향을 채널마다 학습해 섞고(문턱으로 AND 같은 조합도 가능), **같은 조각 위치끼리만** 합치므로 조각 사이 정보는 여전히 정렬된 막전위로만 오간다(T = N 주장과 가장 잘 맞는 구조). 그리고 BiX의 OR 대비 이득(LIF +0.96, f-LIF +1.36)이 (a) 학습되는 합치기 층 때문인지 (b) 주의의 전역 접근 때문인지를 가르는 대조군이 된다. AskUserQuestion: **지금 큐 B 옆에서 바로**, **선형층 형태**(m = 뉴런(BN(W[F; R])); 스칼라 형태는 넣지 않음).
2. "각 Spikformer 식 모델도 residual connection이 XOR인 상태야?" → 아니다. **모든 모델(NSMT, Spikformer식, Neo-mixer, BiX, 선형 합)이 IAND** `x ← x·(1 − f(x))`(저자 ECG 코드의 방식; x가 1이고 f가 0일 때만 1)를 쓴다. XOR(x + f − 2xf)도, 원 Spikformer의 덧셈 잔차(x + f, 값이 2까지)도 아니다. 그래서 하위 모듈(주의·섞기·MLP)은 스파이크를 끄기만 하고 새로 만들 수 없다. 내부 비교는 같은 조건이라 공정하지만, **우리 "Spikformer식"은 원 Spikformer와 잔차 방식이 다르다** — 문헌 비교에 쓸 때 밝혀야 한다. 잔차 방식을 원인 후보로 시험할지는 AskUserQuestion에서 **"나중에 결정"**.
3. "Spikformer식 모델과의 성능차이에 대한 원인 분석 실험은 언제 시작해?" → 원래 일정은 아이디어 묶음 큐 B 뒤(오늘 저녁 시작, 10-23 저녁 종료 추정). AskUserQuestion: **가벼운 33 run을 지금 바로**.

### A. 선형 합 Neo-mixer (사전 고정)
- **조건:** `mixlin_{lif, flif, pop_lif, pop_flif}` × CinC fold 0 × seed 42/7/2026 = 12 run(뉴런 축 규칙: LIF·f-LIF·population LIF·population f-LIF; population soma 가중치는 아이디어 묶음과 같은 0.5 / 1.0). suite `flif-v1-rhythm-lin-cinc`, 러너 `scripts/run_rhythm3.sh`(큐 B가 `run_rhythm2.sh`를 실행 중이라 복사본; 10-21 사고 뒤 규칙).
- **구현:** `neo_mixer.Block(comb='lin')`: `bix.StreamSpikeLinear(768 → 384, K = 1)` = Linear(이어 붙인 [F; R]) → BN → spikingjelly LIF(τ 2, 토큰 축 T = N). 나머지(임베딩·두 방향 2층·IAND·MLP·head)는 Neo-mixer와 같다. `config.py`: `--mixer_comb lin`, 디렉터리 접미사 `_lin`. `summarize_rhythm.py --lin`.
- **점검 32/32** (`results/checks/check_cls_lin.txt`): c1–c31 그대로, c32 = Linear (384, 768)·주의 모듈 없음, 합친 출력 0/1, `mix()` = `fuse([F; R])`, 모든 뉴런 T = N, 순방향만 바꿔도·역방향만 바꿔도 합친 출력이 바뀜(초기 발화율 0.034).
- **smoke** (`results/smoke-rhythm-lin-20261022/raw.txt`, 1 epoch, seed 42; 4/4 통과): mixlin_lif 0.2788 / 26.6 µJ / 224 s, mixlin_flif 0.2903 / 31.6 µJ / 438 s, mixlin_pop_lif 0.3161 / 38.6 µJ / 519 s, mixlin_pop_flif 0.3043 / 66.0 µJ / 478 s. 파라미터 1,211,904(population 1,218,048) = Neo-mixer 916,224 + 294,912 + 768로 설계와 일치. 최대 GPU 메모리 0.26–1.74 GB.
- **판정(같은 규칙: 평균 ≥ +0.5%p이고 seed 3개 중 2개 이상):** L1 `mixlin_n` − Neo-mixer OR(같은 뉴런; LIF·f-LIF·population f-LIF는 9단계, population LIF는 아이디어 묶음 `mix_pop_lif_bidir`), L2 `mixlin_n` − `bix_n`, L3 `mixlin_n` − Spikformer식(기준 (2)).
- **해석 틀(사전):** L1 좋음 + L2 차이 없음 → BiX의 이득은 주의가 아니라 학습되는 합치기에서 온다. L1 차이 없음 + (BiX > OR) → 주의(전역 접근)가 핵심이다.
- **예상(사전 기록):** L1은 LIF·f-LIF에서 좋음(+0.5–1%p), population은 차이 없음. L2는 차이 없거나 BiX가 약간 좋음. L3는 미충족.

### B. 원인 분리 묶음 일정 변경 (10-21 20:12 사전 고정의 조건·판정은 그대로, CinC만)
- **가벼운 33 run**(위치: `spk_ssa_nope`·`mix_lif_bidir_pe`·`mix_pop_bidir_pe`; 도달 거리: `mix_lif_rec_bidir`·`mix_sjlif_bidir`·`mix_pop_rec_bidir`·`mix_pop_bidir_pt16`; 해마 T = 4: `nsmt_lif_t4`·`nsmt_pop_t4`; mixer soma 가중치: `mix_pop_bidir_psi1.5`·`_psi2`)은 **지금** 새 드라이버 `scripts/rhythm_fix_light_driver.sh`(tmux `flif_fix_light`, 11:00 시작): 11조건 정식 배치 smoke(실패 시 정지) → `scripts/queues/fix_light.go`(이 항목 commit 뒤 생성) → GPU 4장에 1개씩 → `--fix` 요약(무거운 부분이 끝나기 전엔 중간본).
- **무거운 12 run**(`nsmt_lif_pe`·`nsmt_pop_pe`·`nsmt_pop_psi1.5`·`_psi2`, GPU당 35–45 GB)은 큐 B와 같은 GPU에 들어가지 않아 그대로 큐 B 뒤: `rhythm_fix_driver.sh`를 **무거운 부분만** 돌도록 고쳤다(실행 전이라 안전; `rhythm_bix_driver2.sh`가 큐 B 뒤에 호출; 무거운 4조건 정식 배치 smoke 뒤 시작).
- 이 때문에 지금 GPU당 최대 4개 run(큐 B 2, 선형 합 1, 원인 분리 1)이 함께 돈다. 각 run은 느려지지만 결과에는 영향이 없다(run마다 같은 명령·seed).

**commit:** 이 항목·코드·점검·smoke를 commit·push한 뒤 선형 합 12 run을 시작하고 `fix_light.go`를 만든다.

---

## 2026-10-23 17:26 KST — 진단(학습 없음, 보고만): Neo-mixer 합치기 지점에서 막전위가 스파이크보다 리듬 정보를 더 갖는가 (CinC fold 0, 8 조건 × seed 3 = 24 모델, validation) — **일관된 차이 없음**; f-LIF만 |H_f − H_r|(막전위판 XOR)를 더하면 3/3 seed에서 좋음(+3.2점)

**직전 commit:** `cd4024d50` (선형 합 Neo-mixer 사전 고정).

**목적:** 사용자 질문(10-23) "Neo-mixer에서 순방향·역방향 정보를 spike가 아닌 각 시점의 membrane potential로 {Attention, Linear combination, XOR} 등을 연산하는 것은 어때?" (`NSMT/docs/About_idea.md` 4.4). 학습 전에 먼저, 지금 학습된 모델들의 합치기 지점에 막전위 쪽에만 있는 정보가 있는지 잰다. 작업 범위는 사용자가 고른 "(나)"이고, (가)는 `exp/f-lif-pop-v3`의 사전등록 2Y(`docs/PROJECT_LOG.md`, worktree)다.

**대상:** OR로 합치는 양방향 Neo-mixer 8 조건(뉴런 축 규칙: LIF·f-LIF·population LIF·population f-LIF + soma 없는 popg·popk 두 형태) — `mix_lif_bidir`, `mix_flif_bidir`, `mix_pop_lif_bidir`, `mix_pop_bidir`(population f-LIF), `mix_popg_lif_bidir`, `mix_popg_flif_bidir`, `mix_popk_lif_bidir`, `mix_popk_flif_bidir`. seed 42·7·2026, 9단계와 아이디어 묶음 run. 가중치는 `model_state/checkpoint.pth`(train_rhythm.py가 val 점수가 오를 때마다 저장하고 'best' 시험에 다시 읽는 파일; `best+model.pt`는 마지막 epoch). 모델 자신의 val 점수가 config의 best_val_score와 24개 모두 정확히 같다.

**방법 (`nsmt_flif_v1/classification/fusion_probe.py`, sha256 b002091c…):**
- 각 방향 마지막 mixer 층의 출력 스파이크 F, R과 문턱 전 충전값 H(LIF·f-LIF: v + (I − v)/τ, soma가 있는 population: soma 충전값)를 잡는다. R과 H_r은 토큰 축으로 다시 뒤집는다.
- 특징(토큰 평균, 스트림 축은 펼침): or = max(F, R)(모델이 쓰는 것), spk = [F; R], mem = [H_f; H_r], memxor = [H_f; H_r; |H_f − H_r|], spkmem = [F; R; H_f; H_r], input = 블록 입력, head = 모델 head 입력.
- probe: 표준화 + 다항 logistic 회귀(class_weight balanced), C ∈ {0.001, 0.01, 0.1, 1}은 train 기록의 10% 내부 hold-out에서 CinC 점수로 고르고 train 전체로 다시 맞춘 뒤, validation 창 확률을 기록별로 평균해 `rhythm_eval.metrics`로 잰다(점수 = N·AF·Other F1 평균). probe train은 train 기록마다 가운데 창 하나(6139), validation은 683 기록 / 896 창. test는 만들지 않았다.
- 점검(모든 batch, 실패 시 중단): H에서 만든 스파이크 = 출력 스파이크(정확히), max(F, R) = 모델의 m0(정확히), 계측한 forward의 로짓 = 보통 forward(차이 0.0). 24 모델 모두 통과, 192개 회귀 모두 수렴.
- 명령: `nsmt_flif_v1/classification`에서 `OMP_NUM_THREADS=16 … python fusion_probe.py --models <cond:seed …> --skip_done`(GPU 0–3에 나눠서), 끝에 `--summarize`. 실행 로그와 특징 캐시(24 npz, 3.4 GB)는 로컬 `log/fusion-probe-20261023/`.

**결과 (val 점수 ×100, seed 3개 평균; `results/fusion-probe-20261023/summary.txt`·`summary.csv`):**

| 조건 | 모델 자신 | or | spk | mem | memxor | spkmem | input | head |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LIF | 64.02 | 59.91 | 61.41 | 58.10 | 60.39 | 60.22 | 52.15 | 61.66 |
| f-LIF | 63.66 | 58.04 | 57.12 | 58.08 | 60.33 | 58.32 | 52.80 | 61.21 |
| population f-LIF | 64.90 | 61.14 | 61.44 | 60.62 | 61.70 | 61.11 | 55.08 | 61.86 |
| population LIF | 65.45 | 62.45 | 61.88 | 62.08 | 61.72 | 61.26 | 53.22 | 62.87 |
| popg LIF | 61.30 | 61.37 | 60.19 | 59.98 | 57.59 | 61.22 | 52.97 | 62.04 |
| popg f-LIF | 60.22 | 58.07 | 56.92 | 58.28 | 58.21 | 57.26 | 52.73 | 60.23 |
| popk LIF | 59.10 | 57.49 | 57.33 | 56.93 | 58.12 | 57.91 | 52.76 | 58.37 |
| popk f-LIF | 62.12 | 55.97 | 56.98 | 56.45 | 57.84 | 58.21 | 53.93 | 59.06 |

| 조건 | mem − spk | memxor − spk | spk − or |
|---|---|---|---|
| LIF | **−3.32** (−3.71 / −3.34 / −2.90) | −1.03 (+0.92 / −0.15 / −3.85) | **+1.51** (+0.92 / +1.04 / +2.56) |
| f-LIF | +0.96 (−1.44 / +0.40 / +3.91) | **+3.20** (+1.60 / +3.90 / +4.10) | −0.92 (−1.52 / +1.16 / −2.41) |
| population f-LIF | −0.82 (+0.11 / +0.07 / −2.64) | +0.26 (+1.79 / +0.58 / −1.60) | +0.30 |
| population LIF | +0.21 (−0.27 / +0.22 / +0.67) | −0.16 | −0.57 |
| popg LIF | −0.21 | **−2.60** (−1.94 / −1.34 / −4.52) | −1.19 |
| popg f-LIF | **+1.36** (+2.50 / +0.61 / +0.97) | +1.29 (+5.08 / +1.25 / −2.46) | −1.15 |
| popk LIF | −0.40 | +0.79 (−0.99 / +1.61 / +1.75) | −0.15 |
| popk f-LIF | −0.52 | +0.87 (−0.85 / +1.54 / +1.91) | +1.00 |

(괄호 = seed 42 / 7 / 2026. 굵게 = 세 seed 부호가 같음.)

- 발화율(F / R): LIF 0.079, f-LIF 0.066, population 0.14–0.19, popg·popk 0.10–0.13. 문턱 바로 아래(−0.5 < H − θ < 0)에 머무는 몫은 12–22%다.

**읽는 법 (탐색, 학습 없는 선형 probe):**
- **막전위(mem)가 스파이크(spk)보다 리듬 정보를 더 갖는다는 일관된 근거는 없다.** 8 조건 중 세 seed 부호가 같은 것은 LIF(막전위가 −3.3점 나쁨)와 popg f-LIF(+1.4점)뿐이다. 나머지는 ±1점 안에서 seed마다 갈린다.
- **막전위판 XOR(|H_f − H_r|)는 f-LIF에서만 3/3 seed로 좋다(+3.2점)**. popg LIF에서는 3/3 나쁘다(−2.6점). 뉴런 종류에 따라 반대라서 일반 규칙은 아니다.
- **OR로 합치며 잃는 것(spk − or)도 일관되지 않다.** LIF만 3/3에서 [F; R]이 OR보다 낫다(+1.5점). 어제 사전 고정한 선형 합(`mixlin_*`)이 겨냥한 것과 같은 지점이다.
- ETT(v3, 같은 날)에서는 스파이크가 막전위보다 7–35% 더 나빴지만, CinC Neo-mixer 합치기 지점에서는 그런 차이가 보이지 않는다. v3 모델은 출력층이 스파이크를 직접 읽고 회귀하는 구조, 여기는 토큰 평균 뒤 분류라서 같은 질문이 다른 답을 낸다.

**한계:**
- 토큰 평균 선형 probe다. 시점별 정보(IAND가 토큰마다 쓰는 것)는 보지 않는다. 모델 자신보다 head probe가 2–3점 낮다.
- probe train 기록이 모델의 학습 기록이라 내부 hold-out 점수가 부풀려져 있다(val보다 중앙값 0.19 높음). C 선택이 그만큼 흔들린다.
- 잡음 수준: 추출 batch 크기만 32 → 128로 바꿔도 probe 점수가 최대 ±0.25점 움직였다(C가 거의 동점에서 바뀐 경우 포함). seed 간 차이는 흔히 몇 점이다.
- `results/fusion-probe-20261023/bs32_partial_run/`은 이전 스크립트 버전(batch 32)으로 만든 4 모델 결과다. 최종 값과 0.003 안에서 같으며, 요약에 쓰지 않았다(보존).

**판단:** 학습 없이 본 합치기 지점에서는 "막전위로 합치면 낫다"를 지지하는 근거가 약하다. 학습해서 확인할 가치가 있는 것은 (i) 선형 합 입력을 막전위로 바꾼 것(`lin-mem`)과 (ii) f-LIF의 |H_f − H_r| 항 정도다. 진행 여부는 사용자 결정.

**commit:** 이 항목·스크립트·결과를 commit 하고 `exp/nsmt-flif-neo`만 push (특징 캐시와 실행 로그는 로컬).

---

## 2026-10-23 21:30 KST — 기록 보충: 아이디어 묶음(54 run)·원인 분리 묶음(45 run)·선형 합 Neo-mixer(12 run) 결과 — 끝났지만 이 기록에 결과 항목이 없던 세 묶음

**경위:** 세 묶음은 10-22–10-23에 모두 끝났고(`results/flif-v1-rhythm-{bix,fix,lin}-cinc/raw.txt`: 54 / 45 / 12 RESULT, SKIP 0), `summarize_rhythm.py`가 각 `summary.md`를 만들어 두었다. 그런데 결과 항목과 commit이 없었다. 이번에 막전위 합치기·해마 T = 4 정렬 실험(다음 항목)의 비교 기준이 되므로 여기에 정리하고 결과 파일을 commit 한다. 선형 합 summary는 10-22 15:32(12 중 일부만 끝났을 때) 판이라, 12 run 전부로 다시 만들었다(`summarize_rhythm.py --lin --suite flif-v1-rhythm-lin-cinc`). 나머지 두 summary는 모든 run이 끝난 뒤 만든 판 그대로다. 판정 규칙은 모두 "평균 ≥ +0.5%p이고 seed 3개 중 2개 이상"(CinC test, 최고 검증 가중치).

**선형 합 (L, 10-22 사전 고정):**
- L1 OR → 선형 합: LIF **+0.83 좋음**, f-LIF **+0.82 좋음**, population LIF **−0.71 나쁨**, population f-LIF **+1.40 좋음**.
- L2 선형 합 vs BiX: LIF −0.13 차이 없음, f-LIF −0.53 나쁨, population LIF +0.43 차이 없음, population f-LIF **+2.51 좋음**.
- L3 vs Spikformer식(기준 (2)): 네 뉴런 모두 나쁨(−3.24 ~ −5.02), 미충족.
- 사전 예상(L1 LIF·f-LIF 좋음, population 차이 없음; L2 차이 없거나 BiX 약간 좋음; L3 미충족)과 비교: L1 LIF·f-LIF 맞음, population 두 개 틀림(f-LIF 좋음, LIF 나쁨). L3 맞음.

**아이디어 묶음 (B·P·F·A, 10-21 사전 고정; `results/flif-v1-rhythm-bix-cinc/summary.md`):**
- B1 OR → 교차 주의(BiX): LIF +0.96, f-LIF +1.36 좋음; population LIF −1.14, population f-LIF −1.11 나쁨; soma 없는 popg·popk 네 개 모두 크게 나쁨(−3.6 ~ −6.1).
- B2 vs Spikformer식(기준 (2)): 8개 모두 나쁨(−3.7 ~ −12.5), 미충족. 주의 BN을 넣은 Spikformer식과 비교해도 같다.
- B4 채널별(BiX-ch) vs 머리 묶음: f-LIF 차이 없음, 나머지 나쁨.
- **P1 soma → soma 없는 population:** Neo-mixer에서 그룹(popg) −3.79 / −1.22, 스트림(popk) −3.81 / −2.43(LIF / f-LIF) 모두 나쁨. BiX 안에서는 −4.9 ~ −8.8로 더 나쁨.
- F1 Neo-mixer population에서 f-LIF(α 0.5) − LIF(α 1): −2.33 나쁨. A1 SSA 주의 BN: 차이 없음.

**원인 분리 묶음 (Y·Z·W·V, 10-21 사전 고정; `results/flif-v1-rhythm-fix-cinc/summary.md`):**
- 위치(1-B): Y1 SSA의 상대 위치 bias를 빼면 −1.11 나쁨. Y2·Y3 NSMT·Neo-mixer에 절대 위치를 넣으면 LIF −1.34 / −1.97 나쁨, population은 +0.74 차이 없음 / −1.95 나쁨. 위치를 맞춰도(Y4) Spikformer식보다 −4.1 ~ −5.9.
- 도달 거리(1-A): Z1 Neo-mixer에 recurrent LIF를 넣으면 크게 나쁨(−13.3 LIF, −10.5 population). Z2 느린 가지(τ 16–128) −0.63 나쁨. spikingjelly LIF − spikeDE LIF −1.26.
- **해마 T = 4 + 토큰 교차 주의(1-C):** W1 NSMT LIF **+1.66 좋음**(0.6342 vs 0.6176), NSMT population f-LIF **−2.28 나쁨**(0.5866 vs 0.6094). W2 vs Spikformer식: −2.18 / −6.93, 미충족. LIF t4는 점수가 오르지만 macro-F1은 내려간다(Noisy F1 약 0.50 → 0.28–0.38).
- soma 가중치(V1): 1.5·2.0 모두 차이 없음(NSMT·Neo-mixer).

**종합:** 지금까지 어떤 신피질 변형도 Spikformer식(65.6)을 넘지 못했다. 가장 가까운 것은 NSMT LIF T_h 4(63.4, −2.2)와 population LIF Neo-mixer(63.1)다. soma 없는 population은 모든 형태에서 soma가 있는 population보다 나빴다.

**commit:** 이 항목과 세 묶음의 `raw.txt`·`summary.md`(선형 합은 다시 만든 판)를 다음 항목과 함께 commit 한다.

---

## 2026-10-23 21:35 KST — 사전 고정: (A) Neo-mixer 막전위 합치기 ②·③ → ④ (CinC 36 run)와 (B) NSMT 해마 T = 4에 신피질 4개 스트림을 정렬 (CinC 12 run) — 점검 37/37, smoke 7/7

**직전 commit:** `8acab9fa0` (합치기 지점 probe).

**사용자 지시 (10-23):**
1. "Neo-mixer에서 막전위로 합치기 항목의 ②, ③ → ④ 을 수행해보자." (앞선 답의 단계표: ① probe(완료), ② 선형 합 입력을 막전위로, ③ ②에 |H_f − H_r|, ④ 막전위 주의.)
2. (다른 작업 계열 `exp/f-lif-pop-v3` 사전등록 2Z — 그쪽 기록.)
3. "[NSMT 해마만 T=4] 모델에서 해마는 non-population neuron, Neocortex path는 population neuron으로 동작한 다음, population k=4로 설정하여 해마의 spiking 시간축(T=4)으로 일치시키는 것은 어때? 그리고 나서 cross-attention으로 두 정보를 합치는 거야. neo에서는 population을 구성하는 각 뉴런이 time-series를 받는데 그 4개의 뉴런들 각각이 4개의 상태를 갖고 있는 것이고, 해마는 일반적인 Spikformer와 유사하게 동작…하나의 시계열에 대해서 4번 반복해서 입력을 형성하는 것."

### A. 막전위 합치기 (②·③·④)

- **공통:** 각 방향 마지막 mixer 층의 문턱 전 충전값 H(LIF·f-LIF: u + (I − u)/τ, soma 있는 population: soma 충전값)에서 θ를 뺀 값을 그래프에 붙인 채로 꺼낸다. `layers.spikes_and_charge`는 뉴런의 forward와 똑같은 rhs / integrate / emit 호출을 따라가며 H를 같이 기록한다. 스파이크는 forward와 비트 단위로 같다(점검 c33). 마지막 층의 출력 스파이크는 쓰지 않고 H만 쓴다.
- **② `mixlinmem_<n>`:** m = LIF(BN(W [H_f − θ; H_r − θ])), Linear 768 → 384. 선형 합(`mixlin_<n>`)과 모양·순서가 같아 같은 seed에서 초기값이 같다(c34).
- **③ `mixlinmx_<n>`:** m = LIF(BN(W [H_f − θ; H_r − θ; |H_f − H_r|])), Linear 1152 → 384.
- **④ `bixmem_<n>`:** BiX(머리 묶음, q = 순방향, k / v = 역방향)에서 q = BN(W_q (H_f − θ)), k = BN(W_k (H_r − θ))를 뉴런 없이 실수로 두고, v = LIF(BN(W_v R))은 스파이크 그대로다. 주의 BN·주의 뉴런·proj는 같다. 같은 seed에서 BiX와 초기값이 같다(c35).
- 나머지(임베딩, 두 방향 2층, IAND, MLP, head, 학습 설정)는 Neo-mixer와 같다. 합친 출력은 0/1이다.
- **뉴런:** `<n>` ∈ {lif, flif, pop_lif(soma 0.5), pop_flif(soma 1.0)}, seed 42 / 7 / 2026 → ② 12 + ③ 12 + ④ 12 = 36 run. suite `flif-v1-rhythm-mem-cinc`, 러너 `scripts/run_rhythm4.sh`(run_rhythm3.sh 복사본 + 새 조건). 학습 순서는 사용자 순서대로 ②·③ 먼저, ④ 뒤.
- **soma 없는 population(popg / popk):** 이번 묶음에 넣지 않았다. 선형 합 자체가 soma 없는 형태로 정의되어 있지 않고(10-22 구현이 거부), 층별 BN 보정 표를 새 합치기마다 다시 만들어야 하며, run당 3–8시간이다. 아이디어 묶음에서 soma 없는 형태가 모든 비교에서 soma 있는 형태보다 나빴다(P1). ②·③·④ 결과를 본 뒤 필요하면 보충한다(뉴런 축 규칙의 예외로 기록).
- **에너지:** syops는 입력이 0/1이 아니면 MAC으로 센다. 그래서 실수 입력의 합치기 Linear는 MAC이다. smoke에서 1 window 시냅스 에너지가 크게 늘었다: `mixlinmx_lif` 263 µJ, `mixlinmem_pop_flif` 222 µJ, `bixmem_pop_lif` 198 µJ(선형 합 smoke 26.6–66.0 µJ). 이유는 768 × 384 × 117 토큰 = 34.5 M MAC ≈ 159 µJ다. 주의 곱(q k^T, s v)은 이전처럼 세지 않는다.
- **판정(같은 규칙):** M1 `mixlinmem` − `mixlin`(막전위 vs 스파이크, 같은 합치기; ②의 주 비교), M2 `mixlinmx` − `mixlinmem`(③: |H_f − H_r|의 몫), M3 `mixlinmx` − `mixlin`, M4 `bixmem` − `bix`(④), M5 각각 − OR, M6 각각 − Spikformer식(기준 (2)). `summarize_rhythm.py --mem --suite flif-v1-rhythm-mem-cinc`.
- **예상(사전 기록; 근거 = 같은 날 학습 없는 probe):** M1은 대부분 차이 없음, LIF는 나쁠 수 있음(probe −3.3점). M2는 f-LIF에서 좋음(probe +3.2), 나머지 차이 없음. M4 차이 없음. M6 모두 미충족.

### B. NSMT 해마 T = 4 + 신피질 4개 스트림 정렬

- **구조:** 해마는 지금의 `nsmt_*_t4`와 같다. 각 패치를 4번 반복해 입력하고, spikingjelly LIF, 교차 주의(SSA_rel_scl, q = 해마)를 쓴다. 신피질은 soma 없는 population 4개 스트림(τ 4 / 8 / 16 / 32, 구성원이 직접 발화·리셋; stream_mixer의 `_Embed` + `_Stack` + `StreamNeurons`)이 토큰 축(T = N = 117)으로 돈다. 출력은 [N, B, 4, D]다.
  - **정렬:** 해마 스텝 t의 key / value = 신피질 스트림 t(τ 순서). 지금의 t4 모델은 한 줄짜리 신피질 출력을 4 스텝에 복사한다.
  - 보조 재구성 손실(α 0.1, DCT 저역 목표)은 스트림마다 같은 목표를 재구성한다.
- **보정:** 층별 발화율 맞춤(10-22 규칙). 신피질 세 층(임베딩, 2층) 각각에서 스트림마다 BN 이득을 이분 탐색으로 정해, 같은 층의 기준 모델(같은 계열 단일 spikeDE 뉴런의 NSMT T_h 4 모델) 발화율과 같게 했다.
  - 스크립트 `calibrate_nsmt_streams.py` → `calib/tau_gains_myModel_popk_{lif,flif}_xaT4.json`. CinC train 창 0..31, seed 0, 학습 모드 BN.
  - popk_lif 이득: 임베딩 1.68 / 2.59 / 3.88 / 5.83, 1층 1.38 / 1.54 / 1.64 / 1.76, 2층 1.23 / 1.29 / 1.36 / 1.59. 목표 0.0309 / 0.0405 / 0.0445.
  - popk_flif 이득: 임베딩 1.80 / 3.26 / 6.02 / 11.34, 1층 1.66 / 2.64 / 4.19 / 6.93, 2층 1.58 / 2.33 / 3.36 / 5.22. 목표 0.0360 / 0.0406 / 0.0434.
  - 모든 층·스트림이 목표의 1.000배로 발화한다(c36).
- **조건 (뉴런 축 규칙):**
  - 새 모델: `nsmt_popk_lif_t4`(LIF 스트림), `nsmt_popk_flif_t4`(f-LIF α 0.5 스트림).
  - 새 기준선: `nsmt_poplif_t4`(population LIF, soma 0.5, 복사), `nsmt_flif_t4`(f-LIF 하나, 복사).
  - 기존 기준선: `nsmt_lif_t4`, `nsmt_pop_t4`(원인 분리 묶음), `spk_ssa`, `nsmt_*`(9단계).
  - 4 조건 × seed 3 = 12 run. suite `flif-v1-rhythm-t4k-cinc`, 러너 `run_rhythm4.sh`.
- **판정:** K1 스트림 정렬 − soma population 복사(popk_lif − poplif_t4, popk_flif − pop_t4), K2 스트림 정렬 − 단일 뉴런 복사(popk_lif − lif_t4, popk_flif − flif_t4), K3 − Spikformer식(기준 (2)). 보고만: flif_t4 − nsmt_flif, poplif_t4 − lif_t4. `summarize_rhythm.py --t4k --suite flif-v1-rhythm-t4k-cinc`.
- **예상(사전 기록):** soma 없는 population이 이전 모든 비교에서 soma 있는 형태보다 2–4%p 나빴으므로 K1은 나쁨이거나 차이 없음, K2는 나쁨, K3 미충족. 스트림이 τ 순서로 해마 스텝에 들어가므로 해마 LIF가 스텝 사이에 상태를 이어 가는 것(τ 4 → 32)이 이득을 줄 가능성은 있다. 이것이 사용자 원안의 새로운 점이다.

### 점검·smoke

- **점검 37/37** (`results/checks/check_cls_mem.txt`): c1–c32 그대로 통과(기본 경로 비트 동일).
  - c33: 네 뉴런 모두 충전값 경로의 스파이크 = forward(비트 단위), 스파이크 = (H − θ ≥ 0), H에 gradient, 에너지 기록기가 호출을 본다.
  - c34: ②·③ Linear 모양, 출력 0/1, mix() = fuse(충전값), 실제 CinC 창에서 두 방향 마지막 층 모두 gradient, 순방향만·역방향만 바꿔도 출력이 바뀜, ②의 초기값 = 선형 합.
  - c35: ④ q는 실수·v는 0/1·출력 0/1, 주의 지도 [8, 1, 8, 117, 117], 초기값 = BiX, 두 방향 gradient. 임의 입력에서는 population LIF의 역방향이 침묵해 순방향 gradient가 0이었으나, 실제 CinC 창에서는 0이 아니다.
  - c36: 스트림 신피질 [117, B, 4, 384], 스트림 τ 4/8/16/32, kv[t] = 스트림 t(스트림 0 ≠ 3), 보정 표 적용과 발화율 1.000배, 스트림별 토큰 인과성, 보조 손실 목표가 스트림마다 같음, hippo_T 3·hippo_xattn 없음 거부.
  - c37: population LIF·f-LIF 기준선이 돌고 에너지 기록기가 pop_lif / flif로 본다.
- **smoke** (`results/smoke-rhythm-mem-20261023/raw.txt`, 1 epoch, seed 42, 7/7 끝까지):

| 조건 | params | 시냅스 에너지 µJ | 시간 s |
|---|---:|---:|---:|
| mixlinmem_pop_flif | 1,218,048 | 222.5 | 300 |
| mixlinmx_lif | 1,359,360 | 263.3 | 131 |
| bixmem_pop_lif | 1,517,896 | 198.1 | 313 |
| nsmt_popk_lif_t4 | 1,271,368 | 135.8 | 326 |
| nsmt_popk_flif_t4 | 1,271,368 | 150.9 | 634 |
| nsmt_poplif_t4 | 1,269,064 | 126.1 | 204 |
| nsmt_flif_t4 | 1,264,456 | 137.8 | 281 |

**코드:** `layers.py`(`spikes_and_charge`, `NeoNeuron.forward_charge`, `GroupNeuron.forward_charge`), `model.py`(`NeoLayer.forward_charge`; myModel의 `pop_lif`·`popk_lif`·`popk_flif`, 스트림 신피질, xattn의 K = T_h 확인, 스트림별 보조 목표), `neo_mixer.py`(`MixerStack.forward_charge`, `linmem` / `linmx` / `xattnmem`), `bix.py`(`TokenXAttn(qk_from='charge')`), `config.py`(선택지·디렉터리 접미사 `_linmem` / `_linmx` / `_xamem`), `load_model.py`(tau_calib), `calibrate_nsmt_streams.py`, `check_cls.py`(c33–c37), `summarize_rhythm.py`(`--mem`, `--t4k`), `scripts/run_rhythm4.sh`.

**학습:** 이 commit 뒤 두 pool을 띄운다. A 36 run은 GPU당 2개(②·③ 먼저, ④ 뒤), B 12 run은 GPU당 1개. 대기열은 `scripts/queues/rhythm-mem-20261023.txt`, `rhythm-t4k-20261023.txt`.

**commit:** 이 항목·코드·점검·보정 표·smoke와 앞 항목의 세 결과 묶음을 commit 하고 `exp/nsmt-flif-neo`만 push.

---

## 2026-10-23 21:22 KST — 정정: 앞 두 항목의 시각

앞 두 항목의 머리말 시각("21:30", "21:35")은 확인하지 않고 적은 값이다. 실제로는 **21:17–21:21**에 썼다(commit `2205768fa` 21:21:43). 두 pool은 21:22에 시작했다(GPU 0–3에 A 8개, B 4개 worker).

---

## 2026-10-24 03:42 KST — 막전위 합치기 결과 (CinC 36 run, test, 최고 검증 가중치): **막전위만으로는 나아지지 않고(M1 차이 없음 / 나쁨), |H_f − H_r|를 더하면 LIF·f-LIF가 크게 좋아짐(M2 +4.58 / +3.05)** — LIF는 65.61로 Spikformer식(65.60)과 같은 점수(차이 없음) 첫 도달, 단 에너지 2.1배로 기준 (2) 미충족; 막전위 주의(④)는 네 뉴런 모두 나쁨

**직전 commit:** `046103a27` (시각 정정). 사전 고정은 `2205768fa`.

**학습:** 36 run이 2026-10-23 21:22 – 10-24 03:3x에 모두 끝났다(SKIP 0; run당 1,863–5,727 s, GPU당 3개가 함께 돎). 명령은 `results/flif-v1-rhythm-mem-cinc/run_commands.txt`, GPU·시각은 `pool_runs.txt`(pool 로그 복사).

**요약:** `summarize_rhythm.py --mem --suite flif-v1-rhythm-mem-cinc` → `results/flif-v1-rhythm-mem-cinc/summary.md`.

| 뉴런 | OR | 스파이크 선형 합 | ② 막전위 선형 합 | ③ 막전위 + \|H_f − H_r\| | BiX (스파이크 q·k) | ④ 막전위 q·k |
|---|---:|---:|---:|---:|---:|---:|
| LIF | 60.54 | 61.37 | 61.03 | **65.61 ± 1.11** | 61.50 | 60.08 |
| f-LIF | 59.75 | 60.58 | 59.13 | **62.18 ± 0.42** | 61.11 | 59.87 |
| population LIF | 63.06 | 62.35 | 61.92 | 60.71 | 61.93 | 56.01 |
| population f-LIF | 60.73 | 62.13 | 60.85 | 61.14 | 59.62 | 55.03 |

(CinC 점수 = N·AF·Other F1 평균, %, seed 42·7·2026 평균. Spikformer식 65.60 ± 1.48.)

| 판정 | LIF | f-LIF | population LIF | population f-LIF |
|---|---|---|---|---|
| M1 ② − 스파이크 선형 합 | −0.34 차이 없음 | **−1.45 나쁨** | −0.44 차이 없음 | **−1.28 나쁨** |
| M2 ③ − ② | **+4.58 좋음** (+4.96 / +6.64 / +2.14) | **+3.05 좋음** (+3.05 / +1.16 / +4.94) | −1.21 나쁨 | +0.29 차이 없음 |
| M3 ③ − 스파이크 선형 합 | **+4.24 좋음** (3/3) | **+1.61 좋음** (3/3) | −1.65 나쁨 | −0.99 나쁨 |
| M4 ④ − BiX | −1.43 나쁨 | −1.24 나쁨 | −5.92 나쁨 | −4.59 나쁨 |
| M5 ③ − OR | **+5.07 좋음** | **+2.43 좋음** | −2.36 나쁨 | +0.41 차이 없음 |
| M6 ③ − Spikformer식 | **+0.02 차이 없음** (−1.84 / +2.40 / −0.50), 에너지 2.10배 → 미충족 | −3.41 나쁨 | −4.89 나쁨 | −4.46 나쁨 |

- ②·④의 M5·M6은 `summary.md`. ②는 OR과 차이 없음 또는 나쁨이고, ④는 OR보다 나쁘거나 차이 없음. 모두 Spikformer식보다 나쁘다.
- **에너지(시냅스 + 뉴런, FFT):** 실수 입력의 합치기·q·k Linear가 MAC으로 잡혀 크게 늘었다. ② 187–224 µJ, ③ 267–304 µJ, ④ 191–228 µJ. 스파이크 선형 합은 31–69, Spikformer식은 127.4 µJ다. ③ LIF는 Spikformer식의 2.10배다.
- **③ LIF의 클래스별 F1(seed 42 / 7 / 2026):** AF 0.610 / 0.664 / 0.618(Spikformer식 0.632 / 0.572 / 0.589)로 높다. Other 0.525 / 0.513 / 0.499(0.558 / 0.546 / 0.537)와 Noisy 0.450 / 0.431 / 0.362(0.456 / 0.531 / 0.542)는 낮다. 그래서 macro-F1은 59.57로 Spikformer식 61.94보다 낮다.
- ③ LIF의 val − test 차이는 2.92 ± 1.00으로, 다른 Neo-mixer(3.2–5.6)보다 작다.

**사전 예상과 비교:**
- M1 "대부분 차이 없음, LIF는 나쁠 수 있음": f-LIF·population f-LIF가 나쁨이라 절반만 맞았다. LIF는 차이 없음.
- M2 "f-LIF에서 좋음, 나머지 차이 없음": f-LIF는 맞았지만 **LIF +4.58은 예상하지 못했다**(probe에서 LIF memxor − spk는 −1.03이었다). population LIF는 나쁨.
- M4 "차이 없음": 틀렸다. 네 뉴런 모두 나쁘다.
- M6 "모두 미충족": 판정은 맞다. 다만 ③ LIF는 점수가 같아 에너지 때문에만 미충족이다.

**읽는 법 (탐색, seed 3개):**
- 이득은 "막전위를 쓴 것"에서 오지 않는다. ②(막전위만)는 스파이크와 같거나 나쁘다. 두 방향 막전위의 **차이 |H_f − H_r|**를 따로 준 것이 단일 뉴런(LIF·f-LIF)에서 크게 효과가 있다. 두 방향이 같은 토큰을 다르게 볼 때 그 크기가 정보가 되는 것으로 읽힌다(가설).
- population(soma 있음)에서는 같은 항이 돕지 않거나 해친다. soma 충전값은 범위가 넓어(표준편차 1.2–1.5, ±30, probe 기록) 차이 항이 BN 뒤에도 다르게 작동할 수 있다(가설, 검정 안 함).
- 막전위 q·k 주의(④)는 일관되게 나쁘다. 실수 q·k와 스파이크 v의 곱은 학습이 불안정하다(seed 간 표준편차 1.7–3.7).
- **아직 가려지지 않은 것:** ③의 이득이 "실수 값"에서 오는지, "차이 정보"에서 오는지. 스파이크만으로 같은 정보를 주는 대조가 필요하다. 예: [F; R; F XOR R] → AC 비용. 이 대조가 이득을 재현하면 에너지 문제 없이 같은 효과를 얻는다.

**한계:** CinC fold 0, seed 3개. 판정 규칙의 +0.5%p 문턱에 비해 seed 간 표준편차가 1–2%p다. 에너지 추정에는 주의 곱이 빠져 있다(이전과 같음).

**commit:** 이 항목·결과(`raw.txt`, `summary.md`, `pool_runs.txt`)를 commit 하고 `exp/nsmt-flif-neo`만 push. 해마 T = 4 스트림 정렬 묶음(12 run 중 9개 끝)은 끝나면 따로 기록한다.

---

## 2026-10-24 03:54 KST — 해마 T = 4 + 신피질 4개 스트림 정렬 결과 (CinC 12 run, test, 최고 검증 가중치): **LIF 스트림은 soma population 복사보다 좋음(K1 +1.02), 단일 LIF 복사와는 점수가 같고(K2 +0.10) macro-F1이 높음(58.99 vs 55.80)**; f-LIF 스트림은 단일 f-LIF 복사보다 나쁨(−3.52); Spikformer식에는 둘 다 못 미침

**직전 commit:** `3be758a38` (막전위 합치기 결과).

**정정 (앞 항목):** "36 run이 … 10-24 03:3x에 모두 끝났다"의 끝 시각은 **03:39:46**이다(`raw.txt` 수정 시각).

**학습:** 12 run이 2026-10-23 21:22 – 10-24 03:52:11에 모두 끝났다(SKIP 0, GPU당 1개 + 막전위 묶음 2개가 함께 돎). run당 시간은 f-LIF t4 2,301–2,905 s, population LIF t4 3,636–5,275 s, LIF 스트림 6,635–7,737 s, f-LIF 스트림 14,129–17,426 s다. 명령은 `results/flif-v1-rhythm-t4k-cinc/run_commands.txt`, GPU·시각은 `pool_runs.txt`.

**요약:** `summarize_rhythm.py --t4k --suite flif-v1-rhythm-t4k-cinc` → `results/flif-v1-rhythm-t4k-cinc/summary.md`.

| 모델 | CinC 점수 | macro-F1 | Noisy F1 (seed 42 / 7 / 2026) | 에너지 µJ |
|---|---:|---:|---|---:|
| Spikformer식 (해마만, T = 4) | 65.60 ± 1.48 | 61.94 | 0.456 / 0.531 / 0.542 | 127.4 |
| T_h 4, LIF 하나 복사 (원인 분리) | 63.42 ± 0.85 | 55.80 | 0.385 / 0.277 / 0.327 | 148.1 |
| T_h 4, f-LIF 하나 복사 (새) | 61.84 ± 2.42 | 55.24 | 0.375 / 0.373 / 0.315 | 148.2 |
| T_h 4, population LIF soma 복사 (새) | 62.50 ± 0.84 | 57.82 | 0.417 / 0.441 / 0.457 | 142.7 |
| T_h 4, population f-LIF soma 복사 (원인 분리) | 58.66 ± 2.25 | 52.12 | | 160.0 |
| **T_h 4, LIF 4 스트림 = 4 스텝 (새)** | **63.52 ± 0.38** | **58.99** | 0.429 / 0.477 / 0.456 | 149.1 |
| T_h 4, f-LIF 4 스트림 = 4 스텝 (새) | 58.33 ± 0.96 | 53.00 | 0.306 / 0.365 / 0.439 | 162.3 |

| 판정 | 결과 |
|---|---|
| K1 LIF 스트림 − population LIF soma 복사 | **+1.02 좋음** (+1.39 / +1.38 / +0.31) |
| K1 f-LIF 스트림 − population f-LIF soma 복사 | −0.33 차이 없음 (+2.26 / −0.24 / −3.03) |
| K2 LIF 스트림 − LIF 하나 복사 | +0.10 차이 없음 (+0.16 / −0.61 / +0.75) |
| K2 f-LIF 스트림 − f-LIF 하나 복사 | **−3.52 나쁨** (−2.04 / −2.26 / −6.24) |
| K3 vs Spikformer식 (기준 (2)) | LIF 스트림 −2.08 나쁨, f-LIF 스트림 −7.27 나쁨; 미충족 |
| K4 (보고) f-LIF t4 − f-LIF T = N | +0.34 차이 없음 (에너지 0.04배) |
| K4 (보고) population LIF soma 복사 − LIF 하나 복사 | −0.92 나쁨 |

**사전 예상과 비교:**
- K1 "나쁨이거나 차이 없음": LIF에서 틀렸다(좋음). f-LIF는 맞았다.
- K2 "나쁨": f-LIF는 맞았고, LIF는 차이 없음이다.
- K3 "미충족": 맞았다.
- 이전 묶음들에서 soma 없는 population은 soma 있는 형태에 늘 졌다. 그런데 이 정렬에서는 처음으로 LIF 스트림이 soma population 복사를 이겼다.

**읽는 법 (탐색, seed 3개):**
- LIF 스트림 정렬은 점수로는 단일 LIF 복사와 같다. 하지만 macro-F1이 3.2점 높고(Noisy F1 0.43–0.48 vs 0.28–0.38), seed 간 표준편차가 가장 작다(0.38). 원인 분리 묶음에서 "T_h 4는 점수를 올리지만 Noisy를 잃는다"고 적었는데, 그 손실이 스트림 정렬에서 거의 사라졌다.
- f-LIF 스트림은 나쁘고 느리다(run당 4–5시간). soma 없는 f-LIF 스트림의 느린 구성원(τ 16·32)은 같은 날 ETT probe에서 스파이크로 가장 많은 정보를 잃었다(구성원 probe). 같은 현상일 수 있다(가설).
- 어느 형태도 Spikformer식(65.60)에는 못 미친다(−2.1 ~ −7.3).

**한계:** CinC fold 0, seed 3개. 스트림 순서(τ 오름차순)를 바꾼 대조가 없다.

**태그:** 이 기록을 담은 commit 에 `exp/nsmt-flif-neo-20261024`(annotated, 완료: 막전위 합치기 36 + 스트림 정렬 12).

**commit:** 이 항목·결과를 commit 하고 `exp/nsmt-flif-neo`와 태그만 push.

---

## 2026-10-24 23:26 KST — 사전 고정: 네 가지 후속 (CinC 84 run) — (1) 스파이크 XOR 대조, (2) ③ LIF의 fold 1–4 확인, (3) 스트림 정렬의 순서 대조와 양방향 합치기, (4) soma 없는 popg의 선형 합 4종 — 점검 41/41, smoke 9/9, 보정 표 10개

**직전 commit:** `7afd3d2fc` (스트림 정렬 결과, 태그 `exp/nsmt-flif-neo-20261024`).

**사용자 지시 (10-24):** "4개 전부 진행". 앞 보고의 다음 결정 1–4다.

### (1) 스파이크 XOR 대조 `mixlinxor_<n>` (12 run)
- m = LIF(BN(W [F; R; |F − R|])). 0/1 스파이크에서 |F − R|은 F XOR R과 같다(c38). Linear 1152 → 384로 ③(`mixlinmx`)과 모양·순서가 같아, 같은 seed에서 초기값이 같다(c38). 막전위는 쓰지 않는다.
- 입력이 0/1이라 합치기 Linear는 AC로 잡힌다. smoke 1 window: `mixlinxor_lif` 27.7 µJ(③ LIF 263 µJ).
- 뉴런 4종(LIF, f-LIF, population LIF soma 0.5, population f-LIF soma 1.0) × seed 3. suite `flif-v1-rhythm-xor-cinc`.
- 판정: X1 xor − 스파이크 선형 합(차이 항이 스파이크로도 돕는가), X2 xor − ③(실수 차이 vs 스파이크 차이), X3 − OR, X4 − Spikformer식(기준 (2)). `summarize_rhythm.py --xor --suite flif-v1-rhythm-xor-cinc`.
- **예상(사전 기록):** X1은 LIF에서 좋음(+1 ~ +3), X2는 나쁨(−1 ~ −2, 크기 정보가 빠짐), X4는 LIF도 나쁨.

### (2) ③ LIF fold 1–4 (36 run)
- `mixlinmx_lif`, `mixlin_lif`, `spk_ssa` × fold 1–4 × seed 3. fold 0은 기존 suite에서 쓴다. CinC 분할 규칙(`rhythm_data.cinc_split`: 기록 단위 층화 5-fold, 검증 10%)은 그대로다. suite `flif-v1-rhythm-folds-cinc`.
- 판정(`summarize_rhythm.py --folds --suite flif-v1-rhythm-folds-cinc`): F1 ③ − Spikformer식, F2 ③ − 스파이크 선형 합, F3 스파이크 선형 합 − Spikformer식.
  - fold마다 기존 규칙(평균 ≥ +0.5%p, seed 2/3)으로 판정한다.
  - fold 0–4의 15쌍(fold × seed)을 합친 평균, 95% t 구간(자유도 14), A > B 쌍 수도 낸다.
- **예상:** F1 15쌍 평균 −1 ~ 0으로 차이 없음, F2 +3 ~ +4 좋음.

### (3) 스트림 정렬 대조 (12 run)
- **순서 대조** `nsmt_popk_{lif,flif}_t4_srev`: 해마 스텝 t에 스트림 3 − t(τ 32 → 4)를 넣는다. 신피질과 초기값은 원래 스트림 모델과 같다(c40).
- **양방향 합치기** `nsmt_popk_{lif,flif}_t4_bimx`(사용자의 "③과 결합"을 이렇게 정의했다): 신피질 스트림을 순방향과 역방향(자기 파라미터)으로 두 번 돌린다. 스트림마다 m_k = LIF(BN(W [H_f,k; H_r,k; |H_f,k − H_r,k|]))로 합쳐(Linear 공유, BN은 스트림별) 해마 스텝 k에 넣는다.
  - 역방향 스택도 같은 자리의 기준 층 발화율에 맞춰 보정했다(`calibrate_nsmt_streams.py --bimx` → `calib/tau_gains_myModel_popk_{lif,flif}_xaT4_bimx.json`, 6 층 모두 1.000배, c41).
  - 순방향은 인과, 역방향은 반인과다(c41).
  - **비용:** params 2.05 M(스트림 모델 1.27 M). 실수 입력 합치기가 4 스트림이라 smoke 1 window 에너지가 1,157 µJ다(f-LIF; 스트림 모델 151 µJ, Spikformer식 127 µJ). 성능이 좋아도 에너지 기준은 맞추지 못한다.
- seed 3, suite `flif-v1-rhythm-t4k2-cinc`. 판정: S1 순서 뒤집기 − 원래, S2 양방향 합치기 − 원래, S3 − 단일 뉴런 복사, S4 − Spikformer식. `summarize_rhythm.py --t4k2`.
- **예상:** S1 차이 없음, S2 LIF 좋음(+1 ~ +2)·f-LIF 차이 없음, S4 미충족.

### (4) soma 없는 popg 선형 합 (24 run)
- `mixlin` / `mixlinmem` / `mixlinmx` / `mixlinxor` × `popg_lif` / `popg_flif` × seed 3. 10-23에 뉴런 축 규칙의 예외로 뺀 부분을 보충한다.
  - 합치기 뉴런은 τ 그룹 spikingjelly LIF(`GroupNeuron('sj')`, fc1·fc2와 같은 방식)다.
  - 층별 BN 이득은 같은 합치기의 단일 spikeDE 뉴런 모델에 맞춘 표 8개(`calibrate_groups.py --combs lin linmem linmx linxor` → `calib/tau_gains_neoMixer_popg_{lif,flif}_{lin,linmem,linmx,linxor}.json`)다. 모든 층이 0.99–1.01배로 시작한다(c39).
  - suite `flif-v1-rhythm-popg-cinc`.
- 판정: G0 OR → 선형 합, G1 막전위 − 스파이크, G2 + 차이 항, G3 ③ − 스파이크, G4 + XOR, G5 soma 없음 − soma 있음(같은 합치기), G6 − Spikformer식. `summarize_rhythm.py --popg`.
- **예상:** G5 모두 나쁨(이전 P1과 같음), G2·G4 차이 없음, G6 미충족.

### 코드 (기본 경로 비트 동일, c1–c32 통과)
- `neo_mixer.py`: `linxor`, popg 선형 합 4종(합치기 τ 그룹 LIF).
- `layers.py` / `stream_mixer.py`: 충전값 경로가 모듈 호출을 거치도록 바꿨다. 계산은 같고 hook이 정상적으로 불린다. 보정 스크립트가 층을 찾으려면 필요하다. `StreamNeurons`·`_Stack` 충전값 경로를 추가했다.
- `model.py`: `stream_rev`, `neo_stream_fuse mx`(양방향 스트림 + 스트림별 합치기).
- `config.py` / `load_model.py`: 선택지와 디렉터리 접미사(`_linxor`, `_srev`, `_sfmx`).
- `calibrate_groups.py`: `--combs`, `fuse` 층, 기존 표를 덮어쓰지 않음. `calibrate_nsmt_streams.py --bimx`.
- `check_cls.py`: c38–c41. `summarize_rhythm.py`: `--xor`, `--popg`, `--t4k2`, `--folds`. 러너 `scripts/run_rhythm5.sh`(run_rhythm4.sh 복사본 + 새 조건, FOLD 사용).

### 점검·smoke
- **점검 41/41** (`results/checks/check_cls_b3.txt`). c33–c37은 충전값 경로를 바꾼 뒤에도 그대로 통과했다.
- **smoke** (`results/smoke-rhythm-b3-20261024/raw.txt`, 1 epoch, seed 42, 9/9 끝까지):

| 조건 | params | 에너지 µJ | 시간 s |
|---|---:|---:|---:|
| mixlinxor_lif | 1,359,360 | 27.7 | 124 |
| mixlinxor_pop_flif | 1,365,504 | 67.3 | 175 |
| mixlin_popg_lif | 1,211,904 | 30.6 | 373 |
| mixlinmx_popg_flif | 1,359,360 | 269.4 | 525 |
| mixlinxor_popg_lif | 1,359,360 | 33.8 | 247 |
| nsmt_popk_lif_t4_srev | 1,271,368 | 136.7 | 209 |
| nsmt_popk_flif_t4_bimx | 2,045,512 | 1,156.8 | 867 |
| spk_ssa (fold 1) | 918,088 | 108.3 | 33 |
| mixlinmx_lif (fold 1) | 1,359,360 | 263.3 | 98 |

### 학습
- 대기열 셋, 모두 `run_rhythm5.sh`:
  - (1)+(2) 48 run: `scripts/queues/rhythm-b3-xorfolds-20261024.txt`, GPU당 2개.
  - (3) 12 run: `rhythm-b3-streams-20261024.txt`, GPU당 1개, 느린 f-LIF 양방향을 먼저.
  - (4) 24 run: `rhythm-b3-popg-20261024.txt`, GPU당 1개. (1)+(2)가 끝나면 같은 대기열에 worker를 더 붙인다.
- 명령은 각 suite의 `run_commands.txt`.

**commit:** 이 항목·코드·점검·보정 표·smoke를 commit 하고 `exp/nsmt-flif-neo`만 push.

---

## 2026-10-25 04:22 KST — 후속 (1)·(2) 결과: **③ LIF는 fold 0–4 전체에서 Spikformer식과 차이 없음(15쌍 평균 −0.21%p, 95% 구간 −1.11 ~ +0.70)**, 스파이크 선형 합보다는 15/15쌍 좋음(+3.33); 스파이크 XOR는 ③의 이득을 LIF에서 1/4만 재현 — 이득은 대부분 막전위 차이의 크기에서 옴; 러너의 fold 디렉터리 탐색 버그(결과 줄 11개 누락)와 복구

**직전 commit:** `3deef0677` (네 후속 사전 고정).

**학습:** (1)+(2) 대기열 48 run이 2026-10-24 23:27 – 10-25 04:18에 끝났다(xor 마지막 03:05:39, folds 마지막 04:18:30). 명령은 각 suite의 `run_commands.txt`, GPU·시각은 `pool_runs.txt`.

### 러너 버그: fold 실행에서 결과 줄 11개 누락 (내 실수, 복구함)
- **증상:** folds suite `raw.txt`에 SKIP(rc=0, no result) 11줄이 찍혔다. 종료 코드 0인데 결과가 없다는 뜻이다.
- **원인:** `run_rhythm5.sh`는 결과 디렉터리를 `ls -td …/*+<cond>+lr<lr>+seed<s>+*/seed<s>_* | head -1`, 즉 같은 조건·seed에서 가장 최근에 바뀐 디렉터리로 찾는다. 이 패턴에 fold가 없다. 같은 조건·seed의 다른 fold가 동시에 돌면, 아직 결과가 없는 다른 fold의 디렉터리를 집어 SKIP을 썼다. fold 0만 쓰던 이전 실험에서는 드러나지 않았다.
- **확인:**
  - 11개 run의 자기 디렉터리(안쪽 이름 `…_f<fold>`)에는 모두 `final+result.csv`가 있다. 학습은 정상 종료했다.
  - RESULT로 찍힌 25줄은 모두 `dir=`의 fold 접미사가 줄의 fold와 같다. 다른 fold의 값을 잘못 적은 줄은 없다.
- **복구:** `recover_fold_results.py --suite flif-v1-rhythm-folds-cinc`.
  - SKIP 줄마다 자기 fold 디렉터리를 정확히 하나 찾는다. 저장된 config의 fold·seed·data를 대조하고, 러너와 같은 형식의 RESULT 줄을 `raw_recovered.txt`에 쓴다(새 파일, `recovered=1`, time_s는 복구할 수 없어 na).
  - 원래 `raw.txt`는 바꾸지 않았다. `summarize_rhythm.py --folds`는 두 파일을 함께 읽고 (cond, fold, seed) 중복을 거부한다.
- **영향 범위:** 지금 도는 (3)·(4) pool은 fold 0만 쓰고, 같은 조건·seed가 동시에 돌지 않는다. `run_rhythm5.sh`는 실행 중이라 고치지 않았다(실행 중 스크립트 편집 금지). 다음에 fold를 섞어 돌릴 때는 fold를 패턴에 넣은 새 러너를 쓴다.

### (2) ③ LIF, CinC fold 0–4 (`results/flif-v1-rhythm-folds-cinc/summary.md`)

| 모델 | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | 15쌍 평균 | macro-F1 | µJ |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| Spikformer식 | 65.60 | 66.30 | 65.89 | 64.44 | 66.46 | 65.74 ± 1.10 | 61.39 | 126.8 |
| 스파이크 선형 합, LIF | 61.37 | 63.61 | 62.26 | 61.50 | 62.28 | 62.20 ± 1.21 | 57.41 | 31.6 |
| **③ 막전위 + \|H_f − H_r\|, LIF** | 65.61 | 67.32 | 64.54 | 64.61 | 65.59 | 65.53 ± 1.57 | 60.03 | 267.4 |

| 비교 | fold별 (seed 3 평균, 판정) | 15쌍 평균 [95% 구간] | A > B |
|---|---|---|---|
| F1 ③ − Spikformer식 | f0 +0.02 차이 없음; f1 +1.02 좋음; f2 −1.36 나쁨; f3 +0.17 차이 없음; f4 −0.87 나쁨 | **−0.21 [−1.11, +0.70]** | 6/15 |
| F2 ③ − 스파이크 선형 합 | 다섯 fold 모두 좋음(+2.28 ~ +4.24) | **+3.33 [+2.63, +4.03]** | 15/15 |
| F3 스파이크 선형 합 − Spikformer식 | 다섯 fold 모두 나쁨 | −3.54 [−4.29, −2.78] | 0/15 |

- 사전 예상("F1 −1 ~ 0 차이 없음, F2 +3 ~ +4 좋음")은 둘 다 맞았다.
- ③ LIF는 다섯 fold를 합쳐도 Spikformer식과 점수 차이가 없다. 다만 macro-F1은 1.4점 낮고(Noisy·Other가 낮음), 에너지는 2.1배라 기준 (2)는 미충족이다.

### (1) 스파이크 XOR 대조 (`results/flif-v1-rhythm-xor-cinc/summary.md`)

| 뉴런 | 스파이크 선형 합 | **스파이크 + F XOR R** | ③ 막전위 + 차이 | X1 (XOR − 선형 합) | X2 (XOR − ③) | µJ (XOR / ③) |
|---|---:|---:|---:|---|---|---|
| LIF | 61.37 | **62.43** | 65.61 | **+1.06 좋음** | **−3.18 나쁨** | 33 / 267 |
| f-LIF | 60.58 | 60.20 | 62.18 | −0.38 차이 없음 | **−1.98 나쁨** | 38 / 272 |
| population LIF | 62.35 | 61.44 | 60.71 | −0.91 나쁨 | +0.73 좋음 | 42 / 275 |
| population f-LIF | 62.13 | 61.15 | 61.14 | −0.98 나쁨 | +0.01 차이 없음 | 71 / 304 |

- X3(XOR − OR)은 LIF +1.89 좋음, f-LIF·population f-LIF 차이 없음, population LIF −1.63 나쁨이다.
- X4(vs Spikformer식): 넷 모두 나쁨(−3.2 ~ −5.4), 미충족이다.
- **사전 예상과 비교:** X1 LIF 좋음(+1 ~ +3)은 맞았다. X2 나쁨(−1 ~ −2)은 LIF에서 예상보다 더 나쁘다(−3.18). X4 맞았다.
- **읽는 법:** 두 방향이 "다르다/같다"는 0/1 정보만으로는 ③의 이득(LIF +4.24) 중 약 1/4(+1.06)만 나온다. 나머지는 막전위 차이의 **크기**(얼마나 다르게 충전됐는가)에서 온다. 그래서 ③의 정확도를 AC 비용으로 얻는 길은 이 대조로는 열리지 않았다.

**commit:** 이 항목·두 suite 결과(`raw.txt`, `raw_recovered.txt`, `summary.md`, `pool_runs.txt`)·복구 스크립트·요약 스크립트 수정을 commit 하고 `exp/nsmt-flif-neo`만 push. (3)·(4)는 계속 돈다(04:21에 popg 대기열에 worker 4개를 더 붙임).

---

## 2026-10-25 11:55 KST — 후속 (3) 결과: 스트림 정렬 대조 (CinC 12 run) — **τ 순서를 뒤집으면 LIF가 나빠짐(S1 −0.97)**, 양방향 합치기는 LIF에서 나빠짐(S2 −0.72, 에너지 7.6배); f-LIF는 둘 다 차이 없음; 모두 Spikformer식에 못 미침

**직전 commit:** `1e8451931` (후속 1·2 결과).

**학습:** 12 run이 2026-10-24 23:27 – 10-25 11:53:24에 끝났다(SKIP 0). run당 시간은 LIF 순서 대조 4,301–5,720 s, LIF 양방향 9,914–13,402 s, f-LIF 순서 대조 13,199–13,709 s, f-LIF 양방향 26,771–27,344 s다. 명령은 `results/flif-v1-rhythm-t4k2-cinc/run_commands.txt`, GPU·시각은 `pool_runs.txt`. fold 0만 써서 러너 fold 버그와는 무관하다(같은 조건·seed가 동시에 돌지 않았다).

**요약:** `summarize_rhythm.py --t4k2 --suite flif-v1-rhythm-t4k2-cinc` → `results/flif-v1-rhythm-t4k2-cinc/summary.md`.

| 모델 (해마 T_h 4) | CinC 점수 | macro-F1 | 에너지 µJ |
|---|---:|---:|---:|
| Spikformer식 | 65.60 ± 1.48 | 61.94 | 127.4 |
| LIF 하나 복사 | 63.42 ± 0.85 | 55.80 | 148.1 |
| LIF 스트림, τ 4 → 32 (10-24) | **63.52 ± 0.38** | **58.99** | 149.1 |
| LIF 스트림, τ 32 → 4 (순서 대조) | 62.55 ± 1.60 | 56.48 | 150.0 |
| LIF 스트림, 양방향 합치기 | 62.80 ± 0.70 | 57.78 | 1,136.7 |
| f-LIF 하나 복사 | 61.84 ± 2.42 | 55.24 | 148.2 |
| f-LIF 스트림, τ 4 → 32 (10-24) | 58.33 ± 0.96 | 53.00 | 162.3 |
| f-LIF 스트림, τ 32 → 4 | 58.85 ± 2.28 | 53.89 | 160.8 |
| f-LIF 스트림, 양방향 합치기 | 58.22 ± 1.52 | 52.26 | 1,162.3 |

| 판정 | LIF | f-LIF |
|---|---|---|
| S1 순서 뒤집기 − 원래 | **−0.97 나쁨** (+0.97 / −2.93 / −0.95) | +0.52 차이 없음 (−1.39 / −0.27 / +3.23) |
| S2 양방향 합치기 − 원래 | **−0.72 나쁨** (−0.02 / −0.46 / −1.69), 에너지 7.62배 | −0.11 차이 없음, 7.16배 |
| S3 − 하나 복사 | 순서 −0.87 나쁨, 양방향 −0.62 나쁨 | 순서 −2.99 나쁨, 양방향 −3.63 나쁨 |
| S4 − Spikformer식 (기준 (2)) | −3.05 / −2.80 나쁨, 미충족 | −6.75 / −7.38 나쁨, 미충족 |

**사전 예상과 비교:**
- S1 "차이 없음": LIF에서 틀렸다(나쁨). f-LIF는 맞았다.
- S2 "LIF 좋음(+1 ~ +2), f-LIF 차이 없음": LIF에서 틀렸다(나쁨). f-LIF는 맞았다.
- S4 "미충족": 맞았다.

**읽는 법 (탐색, seed 3개):**
- LIF에서는 τ가 짧은 스트림부터 해마 스텝에 넣는 원래 순서(빠른 기억 → 느린 기억)가 반대 순서보다 낫다. macro-F1도 58.99 vs 56.48이다. 해마 LIF는 스텝 사이에 상태를 이어 가므로 순서가 결과를 바꾼다. 다만 seed 하나(+0.97)는 반대 방향이라 차이는 작다.
- Neo-mixer에서 크게 도왔던 막전위 차이 합치기(③)가 이 구조에서는 돕지 않는다. NSMT에서는 해마의 교차 주의가 이미 117 토큰 전체를 본다. 그래서 두 방향을 합친 신피질이 더할 정보가 적은 것으로 읽힌다(가설). Neo-mixer에는 이런 전역 접근이 없다.
- f-LIF 스트림은 어떤 배치에서도 단일 f-LIF 복사보다 3%p가량 나쁘다.

**commit:** 이 항목·결과를 commit 하고 `exp/nsmt-flif-neo`만 push. (4) popg는 24 중 20 끝, 계속 돈다.

---

## 2026-10-25 13:25 KST — 후속 (4) 결과: soma 없는 τ 그룹(popg) Neo-mixer의 선형 합 4종 (CinC 24 run) — **모든 선형 합이 OR보다 나쁨(G0 −2.08 / −2.11)**, soma 있는 population보다 2–5%p 나쁨(G5 8개 모두); 그룹 안에서는 차이 항이 LIF에서 조금 도움(G2 +1.01, G3 +1.43, G4 +0.86); 네 후속 완료

**직전 commit:** `a89298d63` (후속 3 결과).

**학습:** 24 run이 2026-10-24 23:27 – 10-25 13:23:40에 끝났다(SKIP 0, run당 시간은 아래 범위). 처음엔 GPU당 1개였고, 10-25 04:21에 같은 대기열에 worker 4개를 더 붙였다(`pool_runs.txt`, `pool_runs_2.txt`). fold 0만 써서 러너 fold 버그와는 무관하다.

**요약:** `summarize_rhythm.py --popg --suite flif-v1-rhythm-popg-cinc` → `results/flif-v1-rhythm-popg-cinc/summary.md`.

| 합치기 | popg LIF | popg f-LIF | soma 있는 population LIF | soma 있는 population f-LIF |
|---|---:|---:|---:|---:|
| OR | 59.27 | 59.51 | 63.06 | 60.73 |
| 스파이크 선형 합 | 57.19 | 57.41 | 62.35 | 62.13 |
| ② 막전위 | 57.61 | 56.67 | 61.92 | 60.85 |
| ③ 막전위 + 차이 | **58.62** | 57.31 | 60.71 | 61.14 |
| 스파이크 + XOR | 58.06 | **57.73** | 61.44 | 61.15 |

(CinC 점수 %, seed 3 평균. Spikformer식 65.60.)

| 판정 | popg LIF | popg f-LIF |
|---|---|---|
| G0 스파이크 선형 합 − OR | **−2.08 나쁨** | **−2.11 나쁨** |
| G1 ② − 스파이크 선형 합 | +0.41 차이 없음 | −0.74 나쁨 |
| G2 ③ − ② | **+1.01 좋음** | +0.64 차이 없음 |
| G3 ③ − 스파이크 선형 합 | **+1.43 좋음** | −0.10 차이 없음 |
| G4 XOR − 스파이크 선형 합 | **+0.86 좋음** (3/3) | +0.33 차이 없음 |
| G5 soma 없음 − soma 있음 (같은 합치기) | −5.16 / −4.31 / −2.08 / −3.38 나쁨 | −4.72 / −4.18 / −3.83 / −3.41 나쁨 |
| G6 − Spikformer식 | −7.0 ~ −8.4 나쁨, 미충족 | −7.9 ~ −8.9 나쁨, 미충족 |

- G5의 에너지 비율 칸이 nan인 것은 요약 스크립트가 표에 없는 soma 조건의 에너지를 모으지 않았기 때문이다. 판정과는 무관하다. 에너지는 각 suite의 `summary.md`에 있다.
- **사전 예상과 비교:** G5 "모두 나쁨"과 G6 "미충족"은 맞았다. "G2·G4 차이 없음"은 popg LIF에서 틀렸다(둘 다 좋음, 다만 작음).

**읽는 법 (탐색):** soma 없는 τ 그룹은 합치기 방식과 무관하게 soma 있는 population보다 나쁘다. 이전 P1(OR·BiX)과 같은 결론이 선형 합 4종에서도 나온다. 차이 항(막전위든 XOR든)은 이 형태에서도 LIF에서만 작게 돕는다.

### 네 후속 종합
1. **스파이크 XOR:** ③의 이득을 LIF에서 약 1/4만 재현했다. 이득의 대부분은 막전위 차이의 크기에서 온다.
2. **fold 0–4:** ③ LIF는 Spikformer식과 점수 차이가 없다(15쌍 −0.21, [−1.11, +0.70]). 스파이크 선형 합보다는 15/15 좋다. macro-F1은 1.4점 낮고 에너지는 2.1배다.
3. **스트림 정렬:** τ 4 → 32 순서가 반대 순서보다 낫다(LIF). 양방향 합치기는 돕지 않는다.
4. **popg:** 모든 선형 합이 soma 형태보다 나쁘다.

**태그:** 이 기록을 담은 commit 에 `exp/nsmt-flif-neo-20261025`(annotated, 완료: 후속 84 run).

**commit:** 이 항목·결과를 commit 하고 `exp/nsmt-flif-neo`와 태그만 push.

---

## 2026-10-25 13:25 KST — 정정: 앞 항목의 run 시간

앞 항목 "학습" 줄의 "run당 시간은 아래 범위"는 범위를 적지 않은 채 남았다. 실제 범위는 **6,396 – 18,201 s**(24 run의 `time_s`)다.

---

## 2026-10-26 17:44 KST — 분석(학습·새 평가 없음, 보고만): ③ LIF의 macro-F1 열세는 어디서 오는가 — **Noisy(−4.6)는 대부분 결정 문턱 문제(순위 AUC는 같음, 짧은 기록에 몰림), Other(−2.3)는 순위 자체가 약간 나쁨(AUC −0.012, Other → N 혼동 증가, 긴 기록에서 이득이 없음)**; AF는 오히려 나음(+2.2)

**직전 commit:** `097a0357a` (popg 기록 정정). 사용자 질문(10-26): "2번을 분석하면서, 1번에 대해서 설명해줘." 2번 = ③ LIF macro-F1 열세의 원인 분석.

**방법:** `analyze_class_gap.py` → `results/class-gap-20261026/`(`class_gap.json`, `class_gap.txt`).
- 대상: Spikformer식(`spk_ssa`), ③ LIF(`mixlinmx_lif`), 스파이크 선형 합 LIF(`mixlin_lif`) × CinC fold 0–4 × seed 3 = 각 15 run.
- 각 run이 이미 저장한 test 출력만 읽는다: 최고 검증 가중치의 `confusion_matrix.csv`와 기록별 확률 `test_probs.npz`. 새 학습·새 평가는 없다.
- 점검: (cond, fold, seed)마다 run이 정확히 하나. 저장된 혼동 행렬 = 저장된 확률의 argmax. 저장된 정답 = 데이터 캐시의 정답. 두 모델의 test 기록이 fold마다 같다. 모두 통과.
- 클래스별 recall·precision·F1, 예측 비율, 한 클래스 대 나머지 AUC(순위만 보는 값, 결정 문턱과 무관)를 낸다. 클래스 문턱을 test에서 최적으로 옮겼을 때의 F1(상한, 사용하지 않음), 기록 길이별 recall, 두 모델이 갈리는 기록 수도 낸다.

| 클래스 (15 run 합산) | Spikformer식 F1 | ③ LIF F1 | 차이 | AUC (Spikformer / ③) | 문턱 최적 F1 (Spikformer / ③) | recall / precision (Spikformer → ③) |
|---|---:|---:|---:|---|---|---|
| N | 82.9 | 82.6 | −0.3 | 0.854 / 0.847 | 83.7 / 83.5 | 87.0 / 79.2 → 87.6 / 78.2 |
| AF | 58.4 | **60.6** | **+2.2** | 0.908 / **0.925** | 60.5 / 63.5 | 57.7 / 59.1 → 54.4 / **68.4** |
| Other | 55.8 | 53.5 | **−2.3** | 0.783 / **0.771** | 59.5 / 57.8 | 50.0 / 63.2 → 48.3 / 60.0 |
| Noisy | 48.4 | 43.8 | **−4.6** | 0.946 / 0.948 | 51.1 / 49.6 | 49.9 / 46.9 → 44.9 / 42.7 |

- **Noisy (−4.6):** 순위 AUC는 같다(0.948 vs 0.946). 문턱만 최적으로 옮기면 차이가 −1.5로 준다. 즉 대부분 "어디서 Noisy라고 판정하느냐"의 문제다.
  - 짧은 기록(< 30 s, 데이터 로더가 반복해 30 s를 채우는 기록)에서 recall 42.4 vs 49.0(−6.6)으로 가장 크게 진다. 30–45 s 기록에서는 −2.7이다.
  - Noisy를 AF로 잘못 보는 비율이 6.1% vs 3.8%로 늘었다.
- **Other (−2.3):** 순위 AUC도 낮다(0.771 vs 0.783). 문턱 최적 F1도 −1.7이라, 표현 자체가 약간 약하다.
  - Other를 N으로 잘못 보는 비율이 43.6% vs 39.0%다.
  - Spikformer식은 긴 기록(> 45 s, 평가에서 창 여러 개를 평균)에서 Other recall이 46.0 → 53.3으로 오른다. ③은 48.4 → 48.8로 거의 그대로다.
- **AF (+2.2):** ③이 낫다. AUC가 높고(0.925 vs 0.908), precision이 크게 높다(68.4 vs 59.1). AF를 적게 예측하는 쪽이다(예측 비율 7.1% vs 실제 8.9%). AF를 Other로 잘못 보는 비율은 29.9% vs 23.1%로 높다.
- 두 모델이 갈리는 기록(15 run 합산): Other는 Spikformer만 맞힘 1,028 vs ③만 맞힘 899, Noisy는 142 vs 100, AF는 269 vs 194, N은 985 vs 1,083이다.
- 클래스별 차이의 평균(−0.3 + 2.2 − 2.3 − 4.6) / 4 = −1.25는 macro-F1 차이(−1.36)와 맞는다.

**읽는 법:** macro-F1 열세의 2/3가 Noisy에서 온다. 그 대부분은 순위가 아니라 판정 문턱 쪽이다. validation에서 클래스별 판정 편향을 정하면 줄일 수 있는 부분일 수 있다(가설; 문턱 최적값은 test에서 잰 상한이라 그대로 쓸 수 없다). Other는 순위 자체가 약하다. 긴 기록에서 창을 더 봐도 나아지지 않는 점은, ③의 표현이 창마다 비슷한 답을 내 평균으로 얻는 것이 적다는 뜻으로 읽힌다(가설).

**한계:** test 출력을 다시 읽은 진단이다. 문턱 최적 F1은 test에서 고른 상한이다. 길이 구간별 Noisy는 기록 수가 작다(긴 기록 10개).

**commit:** 이 항목·분석 스크립트·결과를 commit 하고 `exp/nsmt-flif-neo`만 push.

---

## 2026-10-26 20:21 KST — 사전 고정: (A) 학습 예산 90 epoch (CinC 15 run)과 (B) Spikformer식 + T = N 신피질 덧붙임 (CinC 15 run) — 동기 분석: 마지막 epoch 학습 손실과 test 점수의 순위 상관 −0.72 (59 조건)

**직전 commit:** `9cb3d3e95`.

**사용자 지시 (10-26):**
1. "다른 세션에서 진행하고 있는 실험 말고 현재 세션에서 진행하고 있던 실험들을 바탕으로 다음 실험을 제안해줘. 이전 실험들을 분석하여 현재 원인의 가설 파악 → 가장 유망한 세팅 및 모델 구조 제안, 다음 실험 제안."
2. (제안: 가설 1–4, 실험 A 학습 예산 · B Spikformer식 + 신피질 덧붙임 · C population 설계) → "A와 B를 함께 사전 등록하고, A부터(B는 구현과 점검이 끝나는 대로) 시작."

**범위:** 근거는 이 작업 계열의 9단계 결과(9단계 본 실험, 보조 손실 옵션, 아이디어 묶음, 원인 분리, 선형 합)로만 삼는다. 10-23–10-26의 막전위 합치기·스트림 정렬·fold 확인·class gap 항목은 다른 세션(nsmt-4f)이 쓴 것이라 사용자 지시대로 근거에서 뺐다. 그 세션은 10-26에 이 브랜치와 이 기록을 더 쓰지 않겠다고 알려 왔다(그쪽 기록은 `exp/f-lif-pop-v3`의 `docs/PROJECT_LOG.md`로 옮김). A·B가 그쪽 후속(스파이크 XOR, fold 1–4, 스트림 순서 대조, popg 선형 합)과 겹치지 않음을 확인했다.

### 동기 분석 (보고만, 학습 없음; `fit_vs_score.py` → `results/fit-vs-score-20261026/fit_vs_score.{txt,csv}`)

- 대상: suite `flif-v1-rhythm-{cinc, fix, bix, lin, aux}-cinc`의 CinC fold 0, crop 0, 30 epoch run 전부 = 59 조건 × seed 3 = 177 run. 조건마다 seed 42·7·2026 run이 정확히 하나이고 학습 기록이 30줄인지 확인한다(아니면 중단; 모두 통과).
- 각 run의 마지막 epoch(29) 학습 CE(`log/best_log_0.csv`), 최고 검증 점수와 그 epoch, test 점수(최고 검증 가중치)를 seed 평균해 순위 상관을 잰다.

| 결과 | 값 |
|---|---|
| 순위 상관(마지막 학습 CE, test 점수) | **−0.724** (p = 9.2e-11) |
| 순위 상관(마지막 학습 CE, 최고 검증 점수) | −0.747 (p = 1.1e-11) |
| 최고 검증 epoch이 마지막 6 epoch(24–29) 안인 run | 60.5 % (마지막 5 epoch 25–29: 52.0 %) |

| 조건 | test 점수 | 마지막 학습 CE | 최고 검증 | 에너지 µJ |
|---|---:|---:|---:|---:|
| Spikformer식 (`spk_ssa`) | 65.60 | 0.245 | 68.79 | 127.4 |
| NSMT LIF 해마 T_h 4 (`nsmt_lif_t4`) | 63.42 | **0.183** | 68.37 | 148.1 |
| Neo-mixer population LIF (`mix_pop_lif_bidir`) | 63.06 | 0.290 | 65.45 | 36.5 |
| NSMT LIF T = N (`nsmt_lif`) | 61.76 | 0.332 | 66.00 | 3,419.3 |
| Neo-mixer population f-LIF (`mix_pop_bidir`) | 60.73 | 0.336 | 64.90 | 65.2 |
| Neo-mixer LIF (`mix_lif_bidir`) | 60.54 | 0.413 | 64.02 | 28.0 |
| Neo-mixer f-LIF (`mix_flif_bidir`) | 59.75 | 0.408 | 63.66 | 32.8 |
| 토큰 섞기 없음 (`mix_none`) | 58.20 | 0.587 | 59.74 | 18.7 |
| BiX soma 없는 스트림 LIF (`bix_popk_lif`) | 53.13 | 0.618 | 55.25 | 103.2 |
| 재귀 LIF Neo-mixer (`mix_lif_rec_bidir`) | 45.99 | 0.965 | 44.18 | 30.2 |

- 읽는 법: 같은 30 epoch 안에 학습 데이터를 더 많이 배운 조건일수록 test도 높다. 조건 사이의 상관이라 인과는 아니다. 예외는 `nsmt_lif_t4`로, 학습 CE가 가장 낮은데 Spikformer식보다 2.2점 낮다(검증 − test 4.95, macro-F1 55.80: 너무 외운 경우).
- **정정(대화 내용):** 10-26 제안에서 "run의 52 %가 마지막 6 epoch(25–30)에서 최고 검증 점수"라고 말했다. 52.0 %는 epoch 25–29(0부터 셈, 마지막 5 epoch)의 값이다. 마지막 6 epoch(24–29)는 60.5 %다.

### 원인 가설 (사전 기록; 근거는 위와 9단계 계열 결과)

- **원인이 아닌 것:** 보조 손실(12개 비교 중 "좋음" 0), 위치 정보(Spikformer식에서 빼면 −1.11, Neo-mixer·NSMT에 넣으면 −1.3 ~ −2.0), 주의 앞 BN(−0.19), soma 초기값(1.5·2.0 차이 없음), 기억 길이(population은 50토큰 뒤에도 영향이 남지만 이득 없음; τ 16–128 −0.63).
- **H1 덜 배움:** T = N 토큰 섞기 모델은 30 epoch 안에 학습 데이터를 Spikformer식보다 덜 배운다(위 표). 학습률(1e-3)은 NSMT LIF 하나로 골랐다.
- **H2 토큰 비교:** 위치를 뺀 Spikformer식도 하한보다 +6.3점, 뉴런 상태로 섞는 모델은 +0.6 ~ +4.9점. 주의는 토큰 i와 j를 직접 비교하고, 뉴런 상태는 지나간 토큰의 새는 합이다.
- **H3 해마 T = N 반복:** T_h 4로 줄이면 LIF +1.66, 에너지 1/23. population f-LIF는 −2.28이고 T_h 4는 너무 외운다.
- **H4 뉴런:** population LIF가 Neo-mixer에서 가장 좋고 학습도 빠르다(CE 0.290 vs LIF 0.413). 분수 차수는 population 안에서 나쁘다(−2.33, −2.31). soma 없는 형태는 모두 나쁘다.

### A. 학습 예산 (H1 검정) — suite `flif-v1-rhythm-budget-cinc`

- **조건(뉴런 축 규칙):** `spk_ssa`, Neo-mixer 양방향 OR × {`mix_lif_bidir`(spikeDE LIF), `mix_flif_bidir`(f-LIF α 0.5), `mix_pop_lif_bidir`(population LIF, soma 0.5), `mix_pop_bidir`(population f-LIF, soma 1.0)}. 모델 설정은 30 epoch run과 같다(같은 러너 case 줄).
- **바뀌는 것은 epoch 수 하나:** `EPOCHS=90`. 학습률 일정은 epoch 수에 비례해 늘어난다(timm cosine: 1e-5에서 0.2E epoch 동안 올라 정점, 그 뒤 E에서 0 근처로).
  - 30 epoch: 정점 9.05e-4 (epoch 6), 마지막 2.7e-6, epoch별 학습률 합 0.0122
  - 90 epoch: 정점 9.45e-4 (epoch 17), 마지막 3.1e-7, 합 0.0366 (3.0배)
- 나머지: lr 1e-3, AdamW wd 1e-4, batch 32, CinC 클래스 가중 CE, fold 0, seed 42 / 7 / 2026 → 5 × 3 = 15 run. 최고 검증 가중치로 test.
- 러너 `scripts/run_rhythm6.sh` = `run_rhythm5.sh` 복사본. 바뀐 것은 실행 폴더 찾기 하나다: 이제 폴더 이름의 epoch 수(`+epoch+90+`)와 CinC fold(`_f0`)까지 맞춰 찾는다. 같은 조건·seed의 30 / 90 epoch run이나 다른 fold가 서로의 폴더를 읽지 않게 하려는 것이다(10-25 다른 세션의 fold 반복에서 이 문제로 RESULT 11줄을 잃었다).
- 30 epoch 기준: `spk_ssa`, `mix_lif_bidir`, `mix_flif_bidir`, `mix_pop_bidir`은 9단계 suite, `mix_pop_lif_bidir`은 아이디어 묶음 suite의 같은 seed run.
- **판정** (`summarize_rhythm.py --budget --suite flif-v1-rhythm-budget-cinc`; 규칙은 이전과 같음, 평균 ≥ +0.5 %p이고 seed 3개 중 2개 이상):
  - E1: 각 모델 90 − 30 epoch.
  - **E2 (주 판정): Spikformer식과의 차이 변화** g = (Neo-mixer@90 − Spikformer식@90) − (Neo-mixer@30 − Spikformer식@30), seed별. 평균 g ≥ +1.0이고 g > 0인 seed가 2개 이상이면 "차이가 줄어듦", 거울이면 "벌어짐", 아니면 "뚜렷한 변화 없음". 주 판정은 population LIF, 나머지 세 뉴런은 같은 방식으로 보고.
  - E3: 90 epoch에서 각 Neo-mixer − Spikformer식(기준 (2)).
  - 보고: 마지막 epoch 학습 CE, 최고 검증 epoch, 검증 − test.
- **해석 규칙(사전):** population LIF에서 E2가 "줄어듦"이면 H1을 격차 원인의 하나로 받아들이고, 다음 실험들의 epoch 수를 A 결과로 정한다. "뚜렷한 변화 없음"이면 두 모델 모두 더 배워도 격차가 그대로라는 뜻이므로 H1을 격차의 주원인에서 뺀다.
- **예상(사전 기록):** E1 Spikformer식 0 ~ +1(차이 없음; 이미 CE 0.245라 더 외울 위험), Neo-mixer LIF·population LIF +1 ~ +2(좋음), f-LIF 계열 불확실. E2 population LIF는 차이가 줄어듦(−2.5 → 약 −1). E3 미충족(평균 −0.5보다 낮음).
- **실행:** GPU 0–3에 2개씩(8 worker), tmux `flif_budget`, 대기열 `scripts/queues/rhythm-budget-20261026.txt`. 예상 시간: Spikformer식 run당 약 20분, Neo-mixer LIF 약 3시간, population·f-LIF 계열 약 6–7시간 → 약 반나절–하루.

### B. Spikformer식 + T = N 신피질 덧붙임 (기여 시험) — suite `flif-v1-rhythm-addneo-cinc`

- **동기:** `nsmt_*_t4`는 Spikformer식 해마의 키·값을 신피질 토큰으로 **바꿔 넣은** 구조이고 LIF에서 Spikformer식보다 2.18점 낮았다. B는 Spikformer식의 자기 주의를 그대로 두고 신피질을 **덧붙여**, T = N 신피질이 Spikformer식에 더할 정보가 있는지를 직접 잰다(연구 주장 "T = N이 효과가 있다"의 가장 직접적인 시험).
- **구조:**
  - 해마: Spikformer식과 같다(각 패치 4번 반복, T_h = 4, spikingjelly LIF, SSA_rel_scl, IAND, MLP, head).
  - 주의의 키·값 = [자기 토큰 117개; 신피질 토큰 117개]. 신피질 쪽은 자기 Linear + BN + LIF(k_n, v_n)를 따로 둔다(입력 분포가 다르므로). 스파이킹 자기 주의에는 softmax가 없어서 이것은 두 주의 항의 합과 같다: y = (q k_sᵀ · s + b) v_s + (q k_nᵀ · s + b) v_n, b = 토큰 위치 차이의 상대 bias(두 항이 같은 표를 씀; 신피질 토큰 j는 위치 j). 그 뒤 주의 LIF, proj는 같다.
  - 신피질: T = N(117 스텝), 단방향, 뉴런 {LIF, f-LIF α 0.5, population LIF soma 0.5, population f-LIF soma 1.0}(`nsmt_*_t4`와 같은 구성).
  - **보조 손실 끔(α 0), 신피질로 가는 과제 기울기 100 %**(`--neo_grad 1.0`, 새 옵션; 기본 0.5는 지금까지의 모든 run과 같음). 사용자 방향(10-22: "보조 손실 OFF → 신피질 기울기 제한도 없애야")을 따른다.
- **조건:** `spkneo_lif`, `spkneo_flif`, `spkneo_pop_lif`, `spkneo_pop_flif`, 대조 `spkneo_lif_nomem`(기억 없는 신피질: 같은 LIF 신피질이 토큰마다 막전위를 처음부터 시작 — 토큰을 1스텝 열로 따로 처리, 파라미터 수 같음). 30 epoch, lr 1e-3, fold 0, seed 3개 → 15 run. 러너 `scripts/run_rhythm_addneo.sh`(새 복사본; 이름 `run_rhythm7.sh`는 다른 세션이 쓰기로 해서 피함).
- **코드(예정):** `model.py`(`hippo_xattn_mode` {replace(기본), cat}, `neo_grad`, `neo_memoryless`), `layers.py`(SSA_rel_scl의 두 번째 키·값 쌍), `config.py`(옵션, 폴더 접미사), `load_model.py`. 기본값에서 기존 경로는 비트 단위로 그대로여야 한다.
- **점검(예정, 시작 전 모두 통과):** c38 `neo_grad`: 기본 0.5에서 기존과 비트 동일, 1.0에서 출력 동일·신피질 기울기 정확히 2배·해마 기울기 동일. c39 cat: 신피질 출력을 0으로 두고 Spikformer식 가중치를 복사하면 로짓이 Spikformer식과 비트 동일, 실제 신피질 출력에서는 달라지고 신피질에 기울기가 감. c40 기억 없는 신피질: 입력 토큰 j를 바꾸면 신피질 출력은 토큰 j에서만 바뀜(실제 CinC 창), 보통 신피질은 j 뒤로도 바뀜(양성 대조), 에너지 기록이 T = N 경우와 같은 식으로 셈. c41 옵션 조합 거부(cat인데 hippo_xattn 없음, 기억 없음 + 양방향/스트림)와 폴더 접미사 구분. 정식 배치 smoke 5/5.
- **판정** (`summarize_rhythm.py --addneo --suite flif-v1-rhythm-addneo-cinc`):
  - C1: 각 모델 − Spikformer식(9단계 30 epoch run; 기준 (2)). 에너지가 Spikformer식보다 크므로(예상 1.2–1.3배) 기준 (2)는 "좋음"일 때만 충족.
  - C2: 각 모델 − 기억 없는 대조. 주 판정은 LIF(같은 뉴런). 다른 뉴런은 뉴런 차이가 섞여 있음을 함께 적는다.
  - C3(보고만): 덧붙임 − 바꿔 넣기(`nsmt_*_t4`; 그 run들은 보조 손실 0.1, 기울기 0.5라 조건이 다름).
- **해석 규칙(사전):** C1 "좋음"이고 C2 "좋음"이면 T = N 신피질의 시간 상태가 Spikformer식에 정보를 더한다는 첫 근거. C1 "좋음"이지만 C2 "차이 없음"이면 이득은 파라미터·토큰 인코딩이 늘어난 몫이지 T = N 기억이 아니다. C1 "차이 없음"이면 이 형태로는 기여가 보이지 않는다.
- **예상(사전 기록):** C1 LIF·population LIF 차이 없음(0 ~ +1), f-LIF 계열 차이 없음 또는 나쁨; C2 차이 없음; 기준 (2) 미충족. 바꿔 넣었을 때 2.2점을 잃었으므로 신피질 정보는 자기 토큰보다 약해 보인다.
- **시작:** 구현·점검·smoke 결과를 다음 항목에 적고 commit 한 뒤 시작(A와 함께 돎).

### C (예정, 이번 사전 고정 아님)
A의 epoch 수로 Neo-mixer population LIF의 가지 수 K ∈ {2, 4, 8}와 학습 가능한 가지 τ(PLIF, DH-SNN 계열)를 시험. 문헌은 사전 고정 전에 원문으로 확인.

### smoke (A)
`results/smoke-rhythm-ep90-20261026/raw.txt`: 1 epoch(`EPOCHS=1`), seed 42, GPU 0–3, **5/5 끝까지, SKIP 0**. 새 러너가 `+epoch+1+`·`_f0` 폴더를 찾아 RESULT를 썼다. 파라미터 수는 30 epoch run과 같다(918,088 / 916,224 / 916,224 / 922,368 / 922,368).

| 조건 | 1 epoch 점수 | 에너지 µJ | 시간 s |
|---|---:|---:|---:|
| spk_ssa | 0.3788 | 107.6 | 41 |
| mix_lif_bidir | 0.2836 | 24.4 | 85 |
| mix_flif_bidir | 0.2899 | 29.5 | 158 |
| mix_pop_lif_bidir | 0.3525 | 35.2 | 181 |
| mix_pop_bidir | 0.3252 | 63.1 | 184 |

`summarize_rhythm.py --budget --suite smoke-rhythm-ep90-20261026`는 표를 만들고, seed가 하나뿐이라 모든 판정을 incomplete로 남겼다(의도한 fail-closed).

**코드:** `fit_vs_score.py`(새), `summarize_rhythm.py`(`--budget`, `--addneo`), `scripts/run_rhythm6.sh`(새 복사본).

**commit:** 이 항목·분석 스크립트와 결과·요약 함수·러너·smoke 결과를 commit 하고 `exp/nsmt-flif-neo`만 push. 그 뒤 A pool 시작.

---

## 2026-10-26 20:34 KST — B 구현·점검·smoke (Spikformer식 + T = N 신피질 덧붙임, CinC 15 run): 점검 45/45, smoke 5/5 — 이 commit 뒤 B 시작; A는 20:22에 시작

**직전 commit:** `e7bd92306` (A·B 사전 고정). 설계·판정·예상은 그 항목 그대로이고, 여기서는 구현과 점검만 적는다.

**A 실행 상태:** `e7bd92306` commit 직후 20:22에 tmux `flif_budget`에서 시작했다(GPU 0–3에 2개씩, 대기열 `scripts/queues/rhythm-budget-20261026.txt` 15줄; 긴 run부터: population f-LIF, population LIF, f-LIF, LIF, Spikformer식). 처음 8개 run은 `e7bd92306` 코드로 돈다. 나머지 7개(LIF 일부, Spikformer식)는 시작할 때의 HEAD(이 commit)를 import 한다. 아래 코드 변경은 기본값에서 기존 경로를 비트 단위로 바꾸지 않는다(점검 c1–c41 통과, c42의 기본값 = 0.5 비교).

**코드:**
- `layers.py` `SSA_rel_scl(kv_cat=False)`: kv_cat이면 자기 토큰의 k·v는 그대로 두고, kv(신피질) 토큰에 두 번째 k·v 쌍(`k2_linear`/`k2_bn`/`k2_lif`, `v2_*`)을 만든다. 주의 출력 = (q k_sᵀ · s + b) v_s + (q k_nᵀ · s + b) v_n(같은 상대 bias 표). kv_cat이 꺼져 있으면 모듈도 계산도 없다.
- `model.py`:
  - `Block(xattn_mode)` → `SSA_rel_scl(kv_cat = xattn and mode == 'cat')`.
  - 신피질 기울기 비율 `g = blk.neo_grad`: 교차 주의 경로와 T = N memory replay 경로 두 곳의 `0.5·mx + 0.5·mx.detach()`를 `g·mx + (1 − g)·mx.detach()`로 바꿨다(기본 0.5).
  - `myModel(hippo_xattn_mode='replace'|'cat', neo_grad=0.5, neo_memoryless=False)`. 거부하는 조합: cat인데 hippo_xattn 없음, cat + popk 스트림, 기억 없음 + 양방향/스트림/신피질 없음, neo_grad가 [0, 1] 밖.
  - `neo_forward`의 기억 없음 분기: 신피질 입력 [N, B, 1, P]를 [1, N·B, 1, P]로 바꿔 임베딩·2층을 돌리고 [N, B, 1, D]로 되돌린다. 모든 뉴런이 토큰마다 1스텝만 돌아서 상태가 토큰을 건너가지 않는다. BN 통계는 같은 원소 집합이라 같다.
- `config.py`: `--hippo_xattn_mode {replace, cat}`, `--neo_grad`, `--neo_memoryless`. 폴더 접미사 `_xacat`, `_ng<g>`, `_nomem`(기본값이면 없음).
- `load_model.py`: 세 옵션 전달.
- `scripts/run_rhythm_addneo.sh`: `run_rhythm6.sh` 복사본 + 다섯 조건(`spkneo_*`는 ALPHA=0, `--hippo_T 4 --hippo_xattn --hippo_xattn_mode cat --neo_grad 1.0`; population LIF soma 0.5, population f-LIF soma 1.0; 대조는 `--neo_memoryless`).
- `check_cls.py`: c42–c45.

**점검 45/45** (`results/checks/check_cls_addneo.txt`; GPU 3, A pool과 함께):
- c1–c41 그대로 통과. 기본 경로는 비트 동일이다.
- **c42** `neo_grad`(실제 CinC 창 8개, CE만): T_h 4 교차 주의 경로와 T = N memory replay 경로 모두에서, 기본값·0.5·1.0의 로짓이 비트 동일하다. 기본값과 0.5의 기울기가 같다. 1.0에서 신피질 파라미터 9개의 기울기가 정확히 2배(최대 상대 오차 0.0)이고, 해마 파라미터 23 / 22개의 기울기는 비트 동일이다.
- **c43** cat: Spikformer식(hippo_ssa, T 4) 가중치를 cat 모델에 복사하고(빠진 텐서 0) 신피질 출력을 0으로 두면 로짓이 Spikformer식과 **비트 동일**하다. 실제 신피질 출력에서는 달라진다. CE 기울기가 신피질(합 3.78e1)과 k2·v2(1.07e1)에 간다. 파라미터는 Spikformer식 918,088, 바꿔 넣기 1,264,456, cat 1,560,904(= 바꿔 넣기 + 2·384² + 4·384)다. cat에만 있는 모듈은 `ssa.k2_*`, `ssa.v2_*`, `encoding_neo`, `time_block`, `weak_decoder`(보조 손실 0이라 쓰이지 않음, 대조군에도 같이 있음)다. 에너지 기록기는 k2_lif·v2_lif를 해마 경로 T = 4로 본다.
- **c44** 기억 없음: 파라미터가 T = N 모델과 같다. 입력 토큰 60을 다른 표본의 토큰으로 바꾸면 기억 없는 신피질 출력은 토큰 60에서만 바뀐다(앞 0개, 뒤 0개). T = N 신피질은 뒤로 16개 토큰이 더 바뀐다(양성 대조). 기록기는 기억 없는 쪽을 T = 1로 본다. 창당 뉴런 × 스텝 수는 두 모델이 같다(134,784).
- **c45** 위 거부 조합 6개를 모두 거부한다. 폴더 이름 6개가 모두 다르다. 바꿔 넣기(기본) 이름에는 새 접미사가 없다.

**smoke** (`results/smoke-rhythm-addneo-20261026/raw.txt`, 1 epoch, seed 42, GPU 0–2에서 A와 함께; **5/5 끝까지, SKIP 0**). `logargs.txt`의 alpha 0.0, neo_grad 1.0, hippo_xattn_mode cat, hippo_T 4, neo_memoryless, pop_soma_init이 의도와 같다. smoke는 commit 전 작업 트리로 돌아서 RESULT의 sha는 `e7bd92306`이다.

| 조건 | 1 epoch 점수 | 에너지 µJ | params | 신피질 / 해마 발화율 | 시간 s | 최대 메모리 GB |
|---|---:|---:|---:|---|---:|---:|
| spkneo_lif | 0.3783 | 142.2 | 1,560,904 | 0.040 / 0.063 | 237 | 2.80 |
| spkneo_flif | 0.3625 | 144.6 | 1,560,904 | 0.036 / 0.059 | 287 | 1.68 |
| spkneo_pop_lif | 0.3315 | 150.4 | 1,565,512 | 0.041 / 0.055 | 370 | 1.68 |
| spkneo_pop_flif | 0.3296 | 176.1 | 1,565,512 | 0.036 / 0.065 | 352 | 2.80 |
| spkneo_lif_nomem | 0.3334 | 145.3 | 1,560,904 | 0.031 / 0.067 | 68 | 2.65 |

- 같은 날 Spikformer식 1 epoch smoke는 107.6 µJ였다. 덧붙임 모델은 1 epoch 기준 1.3–1.6배다.
- `summarize_rhythm.py --addneo --suite smoke-rhythm-addneo-20261026`은 표를 만들고, seed가 하나라 모든 판정을 incomplete로 남겼다.

**학습:** 이 commit 뒤 tmux `flif_addneo`에서 GPU 0–3에 1개씩(A 2개 + B 1개 = GPU당 3개), 대기열 `scripts/queues/rhythm-addneo-20261026.txt` 15줄. suite `flif-v1-rhythm-addneo-cinc`.

**commit:** 이 항목·코드·점검·smoke·러너를 commit 하고 `exp/nsmt-flif-neo`만 push.

---

## 2026-10-27 15:34 KST — A·B 결과 (CinC 30 run): **(A) 90 epoch에서 Neo-mixer는 네 뉴런 모두 좋아지고 Spikformer식은 나빠짐 → population LIF와의 차이 −2.53 → −1.01 (E2 "줄어듦"), 그래도 기준 (2) 미충족; (B) 덧붙인 T = N 신피질은 Spikformer식보다 좋지 않고(C1 "좋음" 0), LIF는 기억 없는 대조보다 나쁨(C2 −2.50) — 이 형태에서는 T = N 기억의 기여가 보이지 않음**

**직전 commit:** `78b8fc51c` (B 구현). 사전 고정은 `e7bd92306`.

**학습:**
- B 15 run: 10-26 20:34 – 10-27 00:19(SKIP 0, GPU당 1개; A 2개와 함께). run당 시간: 기억 없는 대조 461–477 s, LIF 2,094–2,326 s, f-LIF 4,260–4,707 s, population LIF 4,554–4,681 s, population f-LIF 4,876–5,060 s. 모든 run의 sha는 `78b8fc51c`.
- A 15 run: 10-26 20:22 – 10-27 03:23(SKIP 0, GPU당 2개). run당 시간: Spikformer식 1,335–1,508 s, LIF 4,173–4,919 s, f-LIF 9,221–16,079 s, population LIF 16,923–17,136 s, population f-LIF 16,440–17,015 s.
  - 처음 8개 run(population f-LIF 3, population LIF 3, f-LIF seed 42·7)의 sha는 `e7bd92306`, 나머지 7개는 `78b8fc51c`다. 두 코드의 기본 경로는 비트 동일하다(점검 c1–c42).
- GPU·시각은 `results/flif-v1-rhythm-{budget,addneo}-cinc/pool_runs.txt`(pool 로그 복사). 대기열은 `scripts/make_queue_budget_addneo.sh`가 그대로 다시 만든다(대기열 파일은 git 제외).
- 요약: `summarize_rhythm.py --budget --suite flif-v1-rhythm-budget-cinc`, `--addneo --suite flif-v1-rhythm-addneo-cinc` → 각 `summary.md`.

점수는 CinC 점수(N·AF·Other F1 평균, %)이고, test는 최고 검증 가중치로 잰다. seed 42 / 7 / 2026의 평균 ± 표준편차다. 판정 규칙은 사전 고정 그대로다(평균 ≥ +0.5 %p이고 seed 3개 중 2개 이상).

### A. 학습 예산 (30 → 90 epoch)

| 모델 | epoch | 점수 | macro-F1 | 최고 검증 (epoch) | 검증 − test | 마지막 학습 CE | 에너지 µJ |
|---|---:|---:|---:|---|---:|---:|---:|
| Spikformer식 | 30 | 65.60 ± 1.48 | 61.94 | 68.79 (28.0) | 3.19 | 0.245 | 127.4 |
| Spikformer식 | 90 | **64.89 ± 0.80** | 60.26 | 71.58 (57.7) | **6.68** | 0.070 | 130.9 |
| Neo-mixer LIF | 30 | 60.54 ± 0.56 | 56.07 | 64.02 (23.0) | 3.48 | 0.413 | 28.0 |
| Neo-mixer LIF | 90 | 62.37 ± 0.88 | 56.31 | 67.10 (61.7) | 4.73 | 0.089 | 29.2 |
| Neo-mixer f-LIF | 30 | 59.75 ± 0.39 | 55.44 | 63.66 (25.0) | 3.91 | 0.408 | 32.8 |
| Neo-mixer f-LIF | 90 | 61.06 ± 2.05 | 55.52 | 67.35 (62.7) | 6.30 | 0.082 | 34.4 |
| Neo-mixer population LIF | 30 | 63.06 ± 0.83 | 57.22 | 65.45 (26.0) | 2.39 | 0.290 | 36.5 |
| Neo-mixer population LIF | 90 | **63.88 ± 1.08** | **59.85** | 65.80 (73.0) | **1.92** | 0.084 | 36.4 |
| Neo-mixer population f-LIF | 30 | 60.73 ± 1.67 | 55.74 | 64.90 (25.7) | 4.17 | 0.336 | 65.2 |
| Neo-mixer population f-LIF | 90 | 61.32 ± 0.55 | 56.70 | 67.02 (80.3) | 5.70 | 0.091 | 65.3 |

| 판정 | 결과 |
|---|---|
| E1 90 − 30: Spikformer식 | **−0.70 나쁨** (−1.60 / +0.56 / −1.06) |
| E1 90 − 30: Neo-mixer LIF / f-LIF / population LIF / population f-LIF | **+1.83 / +1.31 / +0.82 / +0.59, 모두 좋음** |
| **E2 (주) 차이 변화, population LIF** | **+1.52 "줄어듦"** (+2.82 / +0.80 / +0.93): 차이 −2.53(−5.11 / −0.66 / −1.83) → −1.01(−2.28 / +0.15 / −0.90) |
| E2 LIF / f-LIF / population f-LIF | +2.53 / +2.01 / +1.29, 모두 "줄어듦" |
| E3 90 epoch에서 Spikformer식 대비 (기준 (2)) | LIF −2.52, f-LIF −3.84, **population LIF −1.01**(에너지 0.28배), population f-LIF −3.58(0.50배): 모두 나쁨, 미충족 |

- **사전 예상과 비교:** E1 Spikformer식 "0 ~ +1, 차이 없음"은 **틀렸다**(−0.70 나쁨). Neo-mixer LIF·population LIF "+1 ~ +2 좋음"은 LIF +1.83으로 맞았고, population LIF는 +0.82로 작았다. E2 population LIF "−2.5 → 약 −1"은 맞았다(−1.01). E3 미충족도 맞았다.
- **사전 해석 규칙에 따른 결론:** population LIF의 E2가 "줄어듦"이므로 **H1(덜 배움)을 격차 원인의 하나로 받아들인다.** 다만 범위를 정확히 적는다.
  1. 줄어든 1.52점 중 0.70점은 Spikformer식이 **나빠진 몫**이다. 90 epoch Spikformer식은 학습 CE 0.070까지 외우고 검증 − test가 6.68로 벌어졌다. 최고 검증은 71.58로 오르지만 test는 내린다.
  2. 90 epoch에서는 모든 모델의 마지막 학습 CE가 0.070–0.091로 비슷하다. 그런데도 Neo-mixer는 Spikformer식보다 1.0–3.8점 낮다. **덜 배운 것은 격차의 일부일 뿐이고, 같은 만큼 배운 뒤에도 격차가 남는다.**
  3. (보고만, 사전 고정 아님) 각 모델이 더 나은 쪽 epoch끼리 비교하면 Neo-mixer population LIF@90 63.88과 Spikformer식@30 65.60의 차이는 −1.72다.
- **population LIF Neo-mixer@90의 특징:** macro-F1이 59.85로 2.63 올랐고, 검증 − test는 1.92로 가장 작다(가장 덜 외움). 클래스별 F1(seed 42 / 7 / 2026)은 다음과 같다.
  - Noisy 0.491 / 0.470 / 0.472로 Spikformer식@30(0.456 / 0.531 / 0.542)과 비슷하다.
  - AF 0.633 / 0.648 / 0.614로 높다.
  - Other 0.484 / 0.511 / 0.492로 낮다(Spikformer식@30 0.558 / 0.546 / 0.537).

### B. Spikformer식 + T = N 신피질 덧붙임 (30 epoch)

| 모델 | 점수 | macro-F1 | 최고 검증 | 검증 − test | 마지막 학습 CE | 에너지 µJ (Spikformer식 대비) |
|---|---:|---:|---:|---:|---:|---:|
| Spikformer식 (9단계) | 65.60 ± 1.48 | 61.94 | 68.79 | 3.19 | 0.245 | 127.4 |
| + 기억 없는 신피질 (LIF, 토큰마다 리셋) | 65.84 ± 1.92 | 59.43 | 69.21 | 3.38 | 0.194–0.199 | 161.6 (1.27) |
| + T = N 신피질, LIF | 63.34 ± 1.55 | 57.32 | 67.38 | 4.04 | 0.197–0.214 | 165.4 (1.30) |
| + T = N 신피질, f-LIF | 64.35 ± 0.43 | 59.89 | 68.24 | 3.89 | 0.192–0.194 | 170.1 (1.34) |
| + T = N 신피질, population LIF | **66.06 ± 0.71** | 59.62 | 70.21 | 4.14 | 0.208–0.234 | 172.8 (1.36) |
| + T = N 신피질, population f-LIF | 64.72 ± 0.40 | 59.15 | 69.89 | 5.17 | 0.220–0.227 | 191.5 (1.50) |

| 판정 | 결과 |
|---|---|
| C1 − Spikformer식 (기준 (2)) | LIF **−2.26 나쁨**, f-LIF −1.24 나쁨, population LIF +0.47 차이 없음(−0.44 / +1.55 / +0.29), population f-LIF −0.87 나쁨, 기억 없음 +0.24 차이 없음; **모두 미충족**(에너지 1.27–1.50배라 "좋음"이어야 충족) |
| **C2 (주: LIF) T = N 기억 − 기억 없음** | **LIF −2.50 나쁨 (−4.35 / −0.82 / −2.34, 3/3)**; f-LIF −1.48 나쁨, population LIF +0.23 차이 없음, population f-LIF −1.11 나쁨(뉴런 차이가 섞인 비교) |
| C3 (보고) 덧붙임 − 바꿔 넣기 | LIF −0.08 차이 없음, f-LIF +2.51, population LIF +3.57, population f-LIF +6.06(보조 손실·기울기 비율이 다른 비교) |

- **사전 예상과 비교:** C1 "LIF·population LIF 차이 없음(0 ~ +1)"은 population LIF만 맞았고, **LIF는 틀렸다(−2.26 나쁨).** f-LIF 계열 "차이 없음 또는 나쁨"은 맞았다. C2 "차이 없음"은 population LIF만 맞았고, **LIF는 틀렸다(−2.50 나쁨).** 기준 (2) 미충족은 맞았다.
- **사전 해석 규칙에 따른 결론:** C1에 "좋음"이 없으므로 **이 형태로는 T = N 신피질의 기여가 보이지 않는다.** 같은 뉴런(LIF)에서는 토큰 사이에 상태를 이어 가는 T = N 신피질이 기억 없는 신피질보다 오히려 나쁘다.
  - 기억 없는 신피질을 덧붙인 모델은 Spikformer식과 같다(+0.24). 파라미터를 늘린 것만으로는 얻는 것도 잃는 것도 없다.
  - C2의 LIF 열세는 덜 배운 탓으로 보이지 않는다. 마지막 학습 CE가 두 쪽 모두 0.19–0.21로 비슷하다.
- population LIF 덧붙임(66.06)은 평균 점수로 이 작업 계열에서 가장 높다. 그러나 Spikformer식과 "차이 없음"이고, 기억 없는 대조와도 "차이 없음"(+0.23)이다. 그래서 이 점수를 T = N 기억의 효과로 말할 수 없다.

### 종합 (탐색, CinC fold 0, seed 3개)
- 9단계 계열 가설에 대한 갱신:
  - **H1(덜 배움):** 일부만 맞다. 학습을 늘리면 T = N Neo-mixer는 좋아지고 Spikformer식은 외워서 나빠진다. 같은 학습 손실에서도 격차가 남는다.
  - **H2(토큰 비교):** 지지가 늘었다. Spikformer식 주의에 T = N 신피질의 시간 상태를 더해도 정보가 늘지 않는다(C1·C2).
- 현재 가장 가까운 후보는 Neo-mixer population LIF@90이다. Spikformer식@90 대비 −1.01, Spikformer식@30 대비 −1.72이고 에너지는 0.28배다. 기준 (2)의 문턱 −0.5까지 0.5–1.2점이 남았다.

### 한계
- CinC fold 0, seed 3개. seed 간 표준편차 0.4–2.1점이 판정 문턱 0.5보다 크다.
- 학습률(1e-3)은 이번에도 조정하지 않았다. 90 epoch 일정은 30 epoch 일정을 늘인 것이고, epoch 수 외의 정규화는 바꾸지 않았다.
- B는 30 epoch 하나만 돌렸다. A에서 Spikformer식은 90 epoch에서 나빠졌으므로, B를 90 epoch으로 돌리면 결과가 달라질 수 있다. 확인하지 않았다.
- 에너지 추정에는 주의 곱셈(q k^T, s v)이 빠져 있다(이전과 같음). B의 두 번째 주의 항도 같은 방식으로 빠져 있다.

**태그:** 이 기록을 담은 commit 에 `exp/nsmt-flif-neo-20261027`(annotated, 완료: A 15 + B 15).

**commit:** 이 항목, 두 suite의 `raw.txt`·`summary.md`·`pool_runs.txt`, `scripts/make_queue_budget_addneo.sh`를 commit 하고 `exp/nsmt-flif-neo`와 태그만 push.

---

## 2026-10-27 17:06 KST — 사전 고정: B를 90 epoch으로 다시 (Spikformer식 + T = N 신피질 덧붙임, CinC 15 run) — ETT·MIT-BIH 일반화 묶음은 구현 뒤 별도 항목

**직전 commit:** `119344691` (태그 `exp/nsmt-flif-neo-20261027`).

**사용자 지시 (10-27):** "2번을 실험하면서 3번에 대해서 검토해보자. 우선, 지금까지 가장 contribution에 가까우면서도 좋은 성능을 보였던 모델 구조와 세팅을 선택하고 이것을 ETT 예측과 MIT-BIH 분류 과제로 수행해보자. 그리고 나서 3번의 과제 재검토를 수행하자." (2번 = B를 90 epoch으로 다시 재기, 3번 = CinC 말고 시간 순서·기억이 더 중요한 과제 찾기 — 10-27 브리핑의 선택지.)

**이 항목의 범위:** 2번만. 코드 변경 없이 돌릴 수 있어 GPU 0·1에서 먼저 시작한다. ETT 예측·MIT-BIH 분류 묶음(선택한 모델, 구현·점검 필요)은 GPU 2·3에서, 구현이 끝나면 별도 사전 고정 항목으로 시작한다. 3번(과제 재검토, 학습 없음)은 그 뒤에 한다.

**동기:** A에서 T = N 모델은 30 epoch에 덜 배운다는 것이 확인됐다(Neo-mixer 네 뉴런 모두 90 epoch에서 좋아짐). B(덧붙인 T = N 신피질)는 30 epoch로만 쟀으므로, 더 배우면 기억 없는 대조나 Spikformer식과의 관계가 바뀌는지 본다. 반대로 A에서 Spikformer식은 90 epoch에 너무 외워 나빠졌고(−0.70, 검증 − test 6.68), B는 Spikformer식에 파라미터를 더한 모델(1,560,904–1,565,512 vs 918,088)이라 같은 일이 생길 수 있다.

**설정:** B와 같다(러너 `scripts/run_rhythm_addneo.sh`의 같은 case 줄; 보조 손실 끔, `--neo_grad 1.0`, cat 모드). 바뀌는 것은 `EPOCHS=90` 하나다(학습률 일정은 A와 같은 방식으로 늘어남: 정점 9.45e-4 epoch 17). 러너의 폴더 찾기는 epoch 수와 fold까지 맞추므로 30 epoch run과 섞이지 않는다.
- 조건: `spkneo_lif`, `spkneo_flif`, `spkneo_pop_lif`(soma 0.5), `spkneo_pop_flif`(soma 1.0), `spkneo_lif_nomem`. soma 없는 population(popg)은 넣지 않는다: B에 그 형태가 구현되어 있지 않고, 사용자가 10-22에 "줄기 분리 아이디어는 폐기, soma 디자인에 더 신경쓰기"로 정했으며, CinC에서 soma 없는 형태는 모든 비교에서 soma보다 나빴다(아이디어 묶음·후속 (4)).
- CinC 2017 fold 0, lr 1e-3, AdamW wd 1e-4, batch 32, 클래스 가중 CE, seed 42 / 7 / 2026 → 5 × 3 = **15 run**. 최고 검증 가중치로 test(마지막 epoch는 보고용).
- suite `flif-v1-rhythm-addneo90-cinc`, 대기열 `scripts/queues/rhythm-addneo90-20261027.txt`(git 제외; 재생성 `scripts/make_queue_addneo90.sh`).

**판정** (`summarize_rhythm.py --addneo90 --suite flif-v1-rhythm-addneo90-cinc`, 새 함수; 규칙은 이전과 같음 — 평균 ≥ +0.5 %p이고 seed 3개 중 2개 이상이면 "좋음", 거울이면 "나쁨"; seed가 빠지거나 값이 유한하지 않으면 incomplete):
- **D1 (주 판정):** 각 조건@90 − Spikformer식@90(A의 run, 64.89; 기준 (2)).
- **D2:** 각 T = N 조건@90 − 기억 없는 대조@90. 주 판정은 LIF(같은 뉴런).
- D3: 각 조건@90 − 같은 조건@30(B의 run).
- D4(보고만): 각 조건@90 − Spikformer식@30(65.60; 각자 더 나은 예산끼리).
- 보고: 마지막 epoch 학습 CE, 최고 검증 epoch, 검증 − test, 에너지.
- 요약 함수는 빈 suite에서 모든 판정을 incomplete로 남기는 것을 확인했다(30 epoch suite로 표 형식만 시험; 그 값은 결과가 아님).

**해석 규칙(사전):** D1 "좋음"이고 D2 "좋음"이면 T = N 신피질의 시간 상태가 충분히 배운 Spikformer식에 정보를 더한다는 근거. D1 "좋음"이지만 D2 "차이 없음"이면 이득은 덧붙인 파라미터·인코딩 몫이다. D1 "차이 없음/나쁨"이면 B 형태는 90 epoch에서도 기여가 보이지 않는다(B는 닫는다).

**예상(사전 기록):** D3: 덧붙인 모델도 Spikformer식처럼 더 외워 나빠지거나 차이 없음(0 ~ −1). D1: Spikformer식@90이 낮아졌으므로(64.89) population LIF는 "좋음"일 수 있음(+0.5 ~ +1.5), 나머지는 차이 없음. D2: LIF 차이 없음 또는 나쁨. 즉 D1이 좋아져도 D2가 따라오지 않아 "T = N 기억의 기여"는 여전히 보이지 않을 것으로 본다.

**실행:** tmux `flif_addneo90`, `bash scripts/gpu_pool2.sh <대기열> 0,1,0,1`(GPU 0·1에 2개씩). B 30 epoch run 시간(A와 GPU 공유)으로 어림하면 population·f-LIF run당 약 3–4시간, LIF 약 2시간, 기억 없음 약 25분 → 약 10시간.

**코드:** `summarize_rhythm.py`(`--addneo90`), `scripts/make_queue_addneo90.sh`(새). 모델 코드 변경 없음.

**commit:** 이 항목과 위 두 파일을 commit 하고 `exp/nsmt-flif-neo`만 push. 그 뒤 pool 시작.

---

## 2026-10-27 17:32 KST — 사전 고정: 일반화 묶음 — CinC에서 고른 모델(막전위 차이 Neo-mixer LIF)과 비교 모델을 MIT-BIH 분류(27 run)와 ETT 예측(432 run)으로 — 점검 47/47, smoke 20/20

**직전 commit:** `637f67345` (B 90 epoch 사전 고정; 그 pool은 17:07부터 GPU 0·1에서 돌고 있음).

**사용자 지시 (10-27):** 앞 항목과 같다 — "지금까지 가장 contribution에 가까우면서도 좋은 성능을 보였던 모델 구조와 세팅을 선택하고 이것을 ETT 예측과 MIT-BIH 분류 과제로 수행해보자. 그리고 나서 3번의 과제 재검토를 수행하자."

### 모델 선택 (내 판단; 사용자가 고르라고 맡김)

- **선택: 막전위 차이 Neo-mixer, LIF** (`mixlinmx_lif`). 주의(attention) 없이 순방향·역방향 신피질 스택(T = N, 토큰 축이 곧 스파이킹 시간 축)으로 토큰을 섞는다. 두 방향을 합치는 법: 각 스택 마지막 층의 막전위 여유 H(막전위 − 문턱)를 [H_f; H_r; |H_f − H_r|]로 이어 Linear → BN → LIF로 스파이크를 만든다.
- **근거:** CinC에서 Spikformer식과 차이가 보이지 않은 유일한 구조다. fold 0 65.61 대 65.60이고, fold 0–4 × seed 3(15쌍) 평균 차이 −0.21 %p(95 % 구간 −1.11 ~ +0.70)이다. 스파이크 선형 합보다는 15/15쌍 좋다(+3.33).
- **약점:** 에너지가 Spikformer식의 2.1배다(267 대 127 µJ). H가 실수값이라 합치는 Linear가 곱셈-누적(MAC) 연산이 된다.
- **출처를 밝힘:** 이 결과는 다른 세션(nsmt-4f)이 이 기록에 쓴 10-23–10-25 항목에서 나왔다. 10-26 사전 고정에서 그 항목들을 근거에서 뺀 것은 그때 사용자 지시("다른 세션 실험 말고") 때문이었다. 이번 지시는 "지금까지" 가장 좋은 구조이므로 포함했다. 사용자가 다르게 보면 바꾼다.
- **고려했지만 고르지 않은 것:**
  - Spikformer식 + T = N population LIF 신피질 덧붙임: 66.06으로 평균은 가장 높다. 하지만 기억 없는 대조(65.84)와 차이가 없어 T = N 기여의 근거가 아니다.
  - Neo-mixer OR population LIF @90: Spikformer식@90 대비 −1.01, 에너지 0.28배로 에너지 대비 가장 낫다. 비교 G4(에너지 후보)로 넣었다.
- **조건 (9개, 뉴런 축 규칙):**
  - `spk_ssa`: Spikformer식, 비교 기준.
  - `mixlinmx_{lif, flif, pop_lif, pop_flif}`: 막전위 차이 합치기.
  - `mix_{lif, flif, pop_lif, pop_flif}_bidir`: OR 합치기. 같은 뉴런끼리 합치기 방식을 비교하기 위해 넣었다.
  - 뉴런 설정은 CinC와 같다: f-LIF α 0.5; population LIF는 α 1에 soma 0.5; population f-LIF는 soma 1.0.
  - soma 없는 population(popg)은 넣지 않았다. 사용자 10-22 결정("줄기 분리 폐기, soma에 집중")에 따랐고, CinC에서 soma 없는 형태는 모든 비교에서 soma보다 나빴다(선형 합 4종 포함).

### 과제와 프로토콜

**MIT-BIH 분류 — suite `flif-v1-gen-mitbih`, 러너 `scripts/run_mitbih2.sh`**
- 러너는 `run_mitbih.sh` 복사본에 새 조건 case만 더한 것이다. 5–7단계 ECG 프레임워크를 그대로 쓴다.
- 데이터: 5클래스, 심박 187 샘플. 학습 76,612 / 시험 32,833(70:30 파일).
- 모델: 패치 32, 간격 16 → 11토큰. 임베딩 384, 헤드 8, MLP 1, mixer 층 2, 블록 1.
- 학습: batch 512, lr 0.01, cosine 30 epoch, CAL 클래스 가중 CE. 검증 분할이 없어 마지막 epoch 가중치로 시험한다(5–7단계와 같음).
- Spikformer식도 같은 설정이다(T_h 4). 신피질이 없어 보조 손실이 없다(`time_block` 없음 → CE만).

**ETT 예측 — suite `flif-v1-gen-ett`, 러너 `nsmt_flif_v1/forecasting/scripts/run_ett_mixer.sh`, 학습 `classification/train_forecast.py`**
- 데이터: ETTh1·ETTh2·ETTm1·ETTm2, 7채널 전부 입력·예측(features M).
- 창: 과거 96 스텝 → 미래 H ∈ {96, 192, 336, 720}.
- 분할과 스케일: 예측 프레임워크의 data_provider를 그대로 쓴다. 분할은 표준 12 / 4 / 4개월(m은 15분 단위)이고, 학습 구간 통계로 표준화한다. 분할 크기는 이전 ETT run과 같음을 c46에서 확인했다.
- **모델 몸통은 분류 코드 그대로**(`classification/forecast_wrap.py`). 입력 끝과 출력 끝만 NSMT 예측 모델식으로 바꿨다:
  1. 창마다 채널별 평균·표준편차로 정규화한다(학습 파라미터 없음).
  2. 채널을 따로 [B·C, 1, 96]로 넣는다.
  3. 패치 8, 간격 4 → 24토큰.
  4. head는 Linear(24·D → H)이고 토큰별 스파이크를 펼쳐 입력한다.
  5. 정규화를 되돌린다.
  - Spikformer식은 T_h 4 스텝의 토큰 스파이크를 평균해 head에 넣는다(분류의 읽기와 같음).
  - 분류용 head는 제거했다(nn.Identity).
- 데이터셋별 설정(논문 Table 13, `run_ett.sh`와 같음):

  | | 패치 | D | 헤드 | MLP | mixer 층 | lr | batch | 최대 epoch |
  |---|---|---|---|---|---|---|---|---|
  | ETTh1 | 8 | 32 | 2 | 1 | 2 | 5e-4 | 64 | 50 |
  | ETTh2 | 8 | 64 | 8 | 0.5 | 1 | 5e-4 | 64 | 100 |
  | ETTm1 | 8 | 64 | 8 | 1 | 2 | 1e-3 | 64 | 50 |
  | ETTm2 | 8 | 64 | 16 | 1 | 2 | 5e-4 | 64 | 50 |

- 학습: L1 손실(보조 손실 없음), AdamW wd 0.06, ReduceLROnPlateau(검증 L1, patience 2, 0.1배).
- 조기 종료는 검증 L1에 patience 10으로 한다. 최고 검증 가중치로 시험하고, 마지막 epoch는 보고용이다. 2단계 이후 ETT 프로토콜과 같다.
- 지표: 표준화된 값에서 시험 창 전체의 MSE / MAE.
- **이전 ETT run과 다른 점(참고값으로만 씀):** 1–4단계 NSMT run은 보조 디코더가 있고 해마가 각 패치를 T = N번 반복한다. 2단계의 `base`·`hippo_only`(ETTh2·ETTm2 × H96·H720)는 결과 항목에 참고로만 적는다.
- 공통: seed 42 / 7 / 2026. MIT-BIH 9 × 3 = **27 run**, ETT 9 × 16칸 × 3 = **432 run**.

### 코드 (기존 모델 코드 변경 없음)
- 새 파일:
  - `classification/forecast_wrap.py`(Forecaster), `classification/train_forecast.py`(ETT 학습·시험·에너지).
  - `forecasting/scripts/run_ett_mixer.sh`, `forecasting/scripts/make_queue_gen.sh`(대기열 재생성; MIT-BIH 27을 먼저, 그 뒤 무거운 ETT부터), `classification/scripts/run_mitbih2.sh`.
  - `classification/summarize_gen.py`(`--mitbih`, `--ett`).
- 수정: `check_cls.py`에 c46·c47 추가.
- 예측 프레임워크의 `train.py`는 쓰지 않는다. 모듈 이름(config, layers, model 등)이 분류 폴더와 겹치기 때문이다. 대신 그 학습 규칙(L1, AdamW, ReduceLROnPlateau, 검증 L1 조기 종료)을 `train_forecast.py`에 옮겼다.

### 점검 — `results/checks/check_cls_gen.txt` **47/47** (c1–c45 그대로 통과 + 새 2개)
- **c46:**
  - 분할 크기가 이전 run의 stdout과 같다(ETTh2 H96 8449 / 2785 / 2785, ETTm2 H720 33745 / 10801 / 10801).
  - 9개 조건 모두 출력이 [B, H, 7]이고 토큰은 24개다. `inner.head` 파라미터가 없다.
  - 에너지 기록기 기준으로 Neo-mixer는 모든 뉴런이 T = 24 스텝, Spikformer식은 T_h = 4 스텝으로 돈다.
  - 몸통 출력이 분류 모델 자신의 forward와 비트 단위로 같다(Neo-mixer `forward_parts`, Spikformer식은 testing forward를 T_h 평균한 것).
  - 몸통 발화율이 1 % 초과다.
- **c47:**
  - a·x + b(채널마다 임의의 a > 0, b)에서 몸통 입력이 창·채널별 float64 기준값과 float32 반올림 한계 안에서 같다(최대 오차 / 한계 0.10). 몸통 출력을 고정했을 때 최종 출력도 head × 표준편차 + 평균과 같다(상대 오차 1.9e-7).
  - 채널 0만 바꾸면 출력 채널 0만 바뀐다(나머지는 비트 단위로 같음).
  - L1 손실에서 새 head가 기울기를 받는다.
  - `evaluate`의 MSE / MAE가 수동 계산과 같다.
- **작성 중 실패 2건(기록):**
  1. c46 첫 판은 초기화 직후 eval 모드 BN 때문에 모든 뉴런이 침묵(발화율 0)해 비교가 공허했다. 발화율 > 1 % 조건이 걸러냈고, BN 통계를 배치로 한 번 고정한 뒤 시험하도록 고쳤다(c16·c43과 같은 방식).
  2. c47의 "a·x + b의 출력 = a·f(x) + b" 시험은 정규화의 eps(1e-5) 때문에 정확히 성립하지 않았다. 창 하나 안에서 표준편차가 작은 채널은 상대 영향이 0.1 % 수준이고, 문턱 근처 스파이크가 2e-5–1.2e-4 비율로 뒤집혔다. 그래서 float64 기준값 비교로 다시 설계했다.

### smoke (1 epoch, seed 42, GPU 3; 실험 아님 — 1 epoch 값은 판단 근거가 아님)
`forecasting/results/smoke-gen-ett-20261027/raw.txt`, `classification/results/smoke-gen-mitbih-20261027/raw.txt`: **20/20 끝까지, SKIP 0.**

| ETT 조건 | 칸 | MSE | 총 µJ | 파라미터 | 시간 s |
|---|---|---:|---:|---:|---:|
| spk_ssa | ETTh1 H96 | 0.4019 | 6.97 | 80,670 | 28 |
| mix_lif_bidir | ETTh1 H96 | 0.4216 | 1.08 | 80,576 | 38 |
| mix_flif_bidir | ETTh1 H96 | 0.4210 | 1.40 | 80,576 | 47 |
| mix_pop_lif_bidir | ETTh1 H96 | 0.4188 | 2.38 | 81,088 | 56 |
| mix_pop_flif_bidir | ETTh1 H96 | 0.4203 | 4.63 | 81,088 | 51 |
| mixlinmx_lif | ETTh1 H96 | 0.4210 | 3.56 | 83,712 | 42 |
| mixlinmx_flif | ETTh1 H96 | 0.4199 | 3.89 | 83,712 | 50 |
| mixlinmx_pop_lif | ETTh1 H96 | 0.4154 | 4.87 | 84,224 | 53 |
| mixlinmx_pop_flif | ETTh1 H96 | 0.4193 | 7.12 | 84,224 | 54 |
| spk_ssa | ETTm1 H720 | 0.4650 | 45.56 | 1,132,280 | 63 |
| mixlinmx_pop_flif | ETTm1 H720 | 0.4712 | 19.52 | 1,145,344 | 145 |

| MIT-BIH 조건 | macro-F1 | 정확도 | 총 µJ | 파라미터 | 시간 s |
|---|---:|---:|---:|---:|---:|
| spk_ssa | 63.81 | 94.02 | 8.10 | 904,488 | 25 |
| mix_lif_bidir | 72.43 | 94.60 | 1.99 | 904,320 | 34 |
| mix_flif_bidir | 71.19 | 94.67 | 2.10 | 904,320 | 42 |
| mix_pop_lif_bidir | 73.71 | 93.72 | 3.00 | 910,464 | 48 |
| mix_pop_flif_bidir | 64.46 | 87.38 | 4.35 | 910,464 | 44 |
| mixlinmx_lif | 67.34 | 94.27 | 24.51 | 1,347,456 | 30 |
| mixlinmx_flif | 70.61 | 94.12 | 24.60 | 1,347,456 | 48 |
| mixlinmx_pop_lif | 66.33 | 91.88 | 25.48 | 1,353,600 | 51 |
| mixlinmx_pop_flif | 65.83 | 85.33 | 26.82 | 1,353,600 | 50 |

- 읽는 법:
  - ETT 파라미터는 대부분 head다(24·D·H).
  - 막전위 차이 합치기의 에너지는 MIT-BIH에서 Spikformer식의 약 3배다(합치는 Linear가 MAC). ETT에서는 0.5배 안팎이다(1 epoch 값; 원인은 따로 보지 않았다).
- **smoke 뒤 수정 1건:**
  - 문제: ETT 결과의 신피질 발화율 열이 비었다(None). 래퍼 안에서는 모듈 이름 앞에 `inner.`가 붙어 기록기가 신피질 층 이름(`blocks.0.mixer` 등)을 못 찾았다.
  - 수정: 기록기에 몸통(`model.inner`)을 넘긴다. 모든 뉴런이 몸통 안에 있다.
  - 확인: `smoke-gen-ett-20261027-recfix`(mixlinmx_lif ETTh1 H96 1 epoch)에서 MSE 0.420951과 총 µJ 3.564630이 수정 전과 같고, 신피질 발화율 0.0419가 기록된다.

### 판정 (사전 고정; `summarize_gen.py`, 같은 seed끼리 짝; seed·칸이 빠지거나 값이 유한하지 않으면 incomplete)

**비교 목록:**
- **G1 (주 판정):** `mixlinmx_lif` − `spk_ssa`, 기준 (2).
- G2: 다른 세 뉴런의 `mixlinmx_*` − `spk_ssa`, 기준 (2).
- G3: 같은 뉴런끼리 `mixlinmx_*` − `mix_*_bidir` (합치기 방식).
- G4: `mix_pop_lif_bidir` − `spk_ssa`, 기준 (2) (에너지 후보).
- G5(보고): 나머지 OR 세 뉴런 − `spk_ssa`.

**MIT-BIH:**
- 지표: 시험 macro-F1(마지막 가중치).
- "좋음" = 평균 ≥ +0.5 %p이고 seed 3개 중 2개 이상, "나쁨"은 그 거울.
- 기준 (2) = "좋음", 또는 평균 ≥ −0.5 %p이면서 에너지 ≤ 0.5배.

**ETT:**
- 지표: 시험 MSE(최고 검증 가중치).
- seed별 r = 100·(MSE_A − MSE_B) / MSE_B (%).
- 칸(데이터셋 × H) 판정: 평균 r ≤ −1 %이고 seed 2/3 이상에서 r < 0이면 "좋음", 거울이면 "나쁨".
- 전체 판정: R = 16칸 평균 r의 평균. R ≤ −1 %이고 48쌍 중 32쌍 이상에서 r < 0이면 "좋음", 거울이면 "나쁨", 아니면 "차이 없음".
- 기준 (2) = "좋음", 또는 R ≤ +1 %이면서 에너지 ≤ 0.5배. 에너지는 칸별 평균 `total_fft_uJ` 비의 16칸 평균이다.
- MAE와 칸별 표는 보고만 한다.

**해석 규칙(사전):**
- G1이 두 과제 모두 "차이 없음" 이상이면, CinC의 "주의 없이 Spikformer식과 동급"이 다른 과제로도 이어진다는 탐색 근거다. 에너지 약점은 그대로 남는다.
- G1이 "나쁨"이면 CinC 결과는 그 과제(긴 연속 신호 분류)에 한정된다.
- G4가 기준 (2)를 충족하는 과제가 있으면, "에너지 효율" 주장(10-27 선택지 1)의 후보가 된다.

**예상(사전 기록):**
- **MIT-BIH:** 심박은 11토큰으로 짧고 7단계에서 OR Neo-mixer는 NSMT 교차 주의보다 −0.68 ~ −1.21이었다.
  - G1: 차이 없음 또는 나쁨(−0.3 ~ −1.0).
  - G3: 차이 없음.
  - G4: 나쁨(−0.5 ~ −1.2)이고 기준 (2) 미충족.
- **ETT:** 정규화된 창에 대한 선형 head가 성능 대부분을 정한다(4단계에서 선형 기준선이 신피질 단독보다 좋았음). 그래서 몸통 차이는 작을 것이다.
  - G1: 차이 없음(|R| < 1 %). smoke 에너지 비가 0.5 근처라 기준 (2)는 경계다.
  - G4: 차이 없음이고 에너지 약 0.3배라 기준 (2) 충족.
  - G3: 차이 없음.

### 실행
- tmux `flif_gen`, `bash scripts/gpu_pool2.sh nsmt_flif_v1/forecasting/scripts/queues/gen-20261027.txt 2,3,2,3,2,3,2,3,2,3`(GPU 2·3에 5개씩).
- 다른 세션(nsmt-4f)도 GPU 0–3에 1개씩 CinC pool을 돌릴 예정이라고 알려 왔다(공유 합의).
- 예상 시간: MIT-BIH run당 10–20분, ETT는 ETTh 3–10분·ETTm 10–50분 → ETT 약 100 GPU-시간, 10개 동시로 약 12–15시간.
- 이 묶음이 도는 동안 3번(과제 재검토, 학습 없음)을 진행한다.

**commit:** 이 항목, 새 코드·러너·요약·점검 파일, smoke 결과(raw.txt·실행 폴더의 텍스트 기록)를 commit 하고 `exp/nsmt-flif-neo`만 push. 그 뒤 pool 시작.

---

## 2026-10-27 18:13 KST — 과제 재검토(3번, 학습 없음, 문헌 조사): CinC보다 시간 순서·장기 기억이 중요한 연속 신호 과제와 사전 등록 시험 설계 — 결론: 데이터셋 교체보다 "어텐션을 가리는" 설계 교체가 필요

**직전 commit:** `583e842f3` (일반화 묶음 사전 고정; 그 pool과 B 90 epoch pool은 계속 돌고 있음 — 18:13 기준 MIT-BIH 10/27 끝, 실패 0).

**요청:** 10-27 사용자 지시의 3번("과제 재검토"). 일반화 묶음이 도는 동안 진행했다(앞 항목에 예고).

**방법:**
- 조사 하위 작업 4개를 병렬로 돌리고, 그 노트로 보고서 작성 하위 작업 1개를 돌렸다.
- 조사 범위:
  1. SNN 논문의 연속 입력 기억 벤치마크
  2. SSM 등 긴 순차 모델의 연속 시계열 벤치마크
  3. 긴 생체 신호 과제
  4. 과제의 기억·순서 요구와 "주의가 아니라 뉴런 상태가 나른다"를 보이는 시험 방법
- 범위 조건: 2023–2026 top-tier 문헌이고 연속 신호만 본다. SHD·SSC·DVS처럼 원래 시간 칸이 있는 데이터는 제외했다.
- 숫자는 연 자료에서만 가져왔고 모두 출처 URL이 있다. 초록만 본 자료는 표시했다.
- 산출물:
  - 보고서 `NSMT/reports/SNN 장기 기억 과제 재검토.md`
  - 노트 4개 `NSMT/research_notes/SNN 장기 기억 과제 재검토/{snn_memory_benchmarks, long_sequence_benchmarks, physiological_long_context_tasks, memory_diagnostics}.md`
  - 내려받은 PDF는 로컬 임시 폴더에만 있다.

**내가 확인·수정한 것:**
- 보고서가 우리 기록을 인용한 수치를 이 기록과 대조했다.
  - 맞음:
    - 9단계 관문의 검증 점수: `mix_lif_bidir` 0.434027 → 0.659214, `mix_none` 0.423530 → 0.600610
    - 9단계 도달 거리: NSMT LIF d = 5 / 10 / 50에서 4.49 / 1.65 / 0.01 %
    - B 실험의 run 시간
  - 틀림: 보고서는 "도달 거리가 긴 population LIF"를 주 뉴런으로 삼았다. 그러나 d = 50에서 3.4–4.9 %가 남은 것은 9단계의 **population f-LIF**다(NSMT 4.92, Neo-mixer 3.42). population LIF는 도달 거리를 잰 적이 없다. 보고서 세 곳을 고쳤다: 주 뉴런은 population 계열, population LIF는 실행 전 같은 측정으로 확인.

**핵심 내용 (보고서 요약; 숫자는 보고서와 노트의 출처 그대로):**
1. **문헌의 일관된 결론:** 주의가 입력 전체를 볼 수 있으면 고정 크기 순환 상태가 따로 나를 정보가 거의 없다. 기억 길이 1,500 T-미로에서 Transformer는 성공하고 LSTM은 250에서 실패했다(Ni 외, NeurIPS 2023). 순환 상태가 이기는 경우는 세 가지다.
   - 정보가 주의 창 밖에 있을 때(Griffin: 국소 주의 창을 넘으면 회상이 무너짐)
   - 학습 길이 밖으로 외삽할 때
   - 매 입력 누적 갱신(상태 추적)이 핵심일 때(Merrill 외: 군 단어 문제)
   CinC의 무효 결과(B: 덧붙인 T = N 신피질이 기억 없는 대조보다 좋지 않음)는 이 예측과 맞다.
2. **우리 기록의 재해석(보고서의 판단; 내 검토 동의):**
   - CinC 관문 +22.5점 중 +17.7점은 토큰 섞기 모듈이 없는 하한도 얻었다. 이 하한도 임베딩·MLP의 LIF 상태와 토큰 평균으로 토큰이 이어지긴 한다. 따라서 CinC 관문은 "긴 입력이 필요"는 보였지만 "순서·기억이 필요"는 보이지 못했다. 이득의 상당 부분은 박동을 더 많이 보는 증거 누적으로 설명된다.
   - LIF 상태의 영향은 약 10토큰(2.6초) 안에 대부분 사라진다.
3. **후보 순위(판단):**
   1. **지연 단서 ECG(우리가 만들 반합성 과제).** CinC ECG 위에 1비트 단서 두 개를 지연 Δ로 심고 XOR를 맞힌다. 인과 창 주의를 Δ보다 좁혀 뉴런 상태를 유일한 통로로 만든다. 기억 요구가 정의로 보장된다.
   2. **PPG-DaLiA 심박 회귀(Log-NCDE 프로토콜).** 2초 토큰마다 라벨이 있어 T = N에 맞는다.
      - 스파이킹 기준값: PMSN 5.17, SHaRe-SSM 9.1(MSE×10⁻²). 비스파이킹: LinOSS-IM 6.4, D-LinOSS 6.16.
      - 라벨이 8초 국소라 주장은 "추적"까지만 할 수 있다. 평활 대조가 필수다.
   3. **EigenWorms.** 표준이고 스파이킹 기준값이 있다. 하지만 259건이고 seed 편차가 최대 ±16이며, 시간축을 600배 압축해도 최고 수준이 나온다.
   4. Sleep-EDF(평활 함정 검사용)
   5. psMNIST·순차 CIFAR(신피질 단독 기억 길이 보정용)
   6. Apnea-ECG / CPSC 2021
   - 제외와 이유:
     - 원시 Speech Commands: 프레임 68 %만으로 정확도의 99 %가 나온다.
     - LRA: 작은 합성곱으로 거의 풀린다.
     - 발작 검출: 긴 클립이 대개 더 나쁘다.
     - Icentia11k 전체: 1.1 TB.
     - CAPTURE-24: HMM 평활만으로 κ 0.704 → 0.814.
     - UEA의 EthanolConcentration·Heartbeat·SCP2: 시간 축이 아니거나 정보가 거의 없다.
4. **기준값 함정:**
   - Log-NCDE 기준값에는 판본이 두 개다(2024-10-28 최적화기 버그로 v2 → v3). v3만 인용해야 한다.
   - SHaRe-SSM 표는 LinOSS IM / IMEX 값을 뒤바꿔 적었다.
   - EigenWorms 중복 23개가 2024-06에 제거됐다.
5. **사전 등록용 설계(판단; 문헌 방법의 조합이고 그대로 있는 프로토콜은 아님):**
   - **0단계 진단(모든 과제에 모델 비교보다 먼저):**
     - D1 잘라내기 곡선
     - D2 평가 시 섞기
     - D3 섞기 재학습(표본마다 새 순서)
     - D4 평활 대조
     - D5 도달 거리 대비
     - CinC에도 소급 적용하기를 권한다: D1·D2는 저장된 가중치로 평가만 하면 되고, D3는 seed 3개다.
   - **설계 1(지연 단서 ECG):**
     - 조건: A 전체 주의 / B 창 W = 8(주 조건) / C 외삽 / D 조밀 감독
     - 모델: M0 창 주의만, M1 + T = N 신피질 × 뉴런, M2 + 기억 없는 신피질 × 뉴런, M3 GRU, M4 전체 주의
     - 타당성 관문: M0와 M2가 Δ > 수용 영역에서 55 % 이하여야 한다(누수 없음).
     - 주 판정: B, Δ > 수용 영역에서 M1 − M2 ≥ +10점, 5/5 seed.
     - 인과 개입: 추론 시 리셋, 상태 바꿔 끼우기, 선형 해독.
     - 규모: 약 220 run(A·B만 110 run).
   - **설계 2(PPG-DaLiA 스트리밍):**
     - 조건: 창 W = 1 / 4 / 16 / 전체 인과 / 양방향
     - 주 판정: M1이 기억 없는 대조보다 상대 10 % 이상 낮고, HMM 평활 대조도 5/5 run에서 이겨야 한다.
     - 잘라내기 포화가 4토큰(8초) 이하이면 긴 맥락 주장은 하지 않는다.
   - 판정 문턱(10점, 10 %, 55 %)과 seed 수는 우리가 정한 값이다. 문헌 근거는 찾지 못했다.
6. **ETT·MIT-BIH 결과와의 관계(판단):** 두 과제는 24 / 11토큰이고 주의가 전부를 본다. 그래서 어떤 결과도 "어텐션이 못 보는 정보를 상태가 나른다"를 가르지 못한다. 결과가 바꾸는 것은 위 설계의 실행 순서와 대조군 구성뿐이다(보고서의 조건부 표).

**한계:**
- 문헌 조사이고 학습은 없다. "찾지 못함"은 "없음"의 증명이 아니다.
- 일부 학회명과 일부 자료(PicoSleepNet, 무작위 Transformer 평활 논문 등)는 초록·검색 요약으로만 확인했다.
- 설계 1·2의 실행 시간은 CinC B 실험의 run 시간으로 어림한 값이다.
- 보고서의 권고(설계 교체)는 아직 사용자 결정 전이다. 사전 등록하지 않았다.

**다음:** 일반화 묶음과 B 90 epoch 결과가 나오면 결과 항목에 쓴다. 그 뒤 사용자에게 다음 실험(0단계 진단의 CinC 소급, 설계 1, 설계 2 중 무엇을 사전 등록할지)을 묻는다.

**commit:** 이 항목, 보고서, 조사 노트 4개를 commit 하고 `exp/nsmt-flif-neo`만 push.

---

## 2026-10-27 19:00 KST — 일반화 묶음 중간 결과 1/2: MIT-BIH 27 run — **G1 막전위 차이 Neo-mixer LIF는 Spikformer식보다 나쁨(−0.78 %p, 3/3 seed, 에너지 2.58배)**, 모든 Neo-mixer가 나쁨(−0.67 ~ −1.09), 막전위 차이 합치기는 OR보다 좋지 않음(+0.06 ~ +0.31, 에너지 6–11배); CinC의 동률은 MIT-BIH로 이어지지 않음

**직전 commit:** `26915f45b`. 사전 고정 `583e842f3`의 MIT-BIH 부분이다. ETT 432 run은 아직 돌고 있다(이 시각 끝난 run 0).

**실행:** 공통 대기열(`forecasting/scripts/queues/gen-20261027.txt`)의 앞 27줄, GPU 2·3에 5개씩. 시작 17:34, 마지막 MIT-BIH run 18:40 끝. **27/27 완료, SKIP 0**, 모두 30 epoch. run당 430–2,222 s. 같은 시간대에 B 90 epoch pool과 다른 세션의 pool이 GPU를 함께 썼다. run이 기록한 commit은 `583e842f3`이다.

**산출물:**
- 요약: `nsmt_flif_v1/classification/results/flif-v1-gen-mitbih/{raw.txt, summary.md}` (`summarize_gen.py --mitbih --suite flif-v1-gen-mitbih`)
- 실행 폴더: `log/flif-v1-gen-mitbih/MITBIH/…`(로컬)

### 결과 (시험 macro-F1 = 다섯 클래스 F1의 평균, 마지막 epoch 가중치, seed 42 / 7 / 2026 평균 ± 표준편차, %)

| 조건 | macro-F1 | 정확도 | F1 S | F1 F | 총 µJ | 신피질 발화율 | 파라미터 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Spikformer식 (T_h 4) | **92.22 ± 0.21** | 98.55 | 85.28 | 81.38 | 9.55 | – | 904,488 |
| 막전위 차이, LIF (`mixlinmx_lif`, 선택 모델) | 91.44 ± 0.21 | 98.40 | 83.88 | 79.35 | 24.65 | 0.069 | 1,347,456 |
| 막전위 차이, f-LIF | 91.44 ± 0.31 | 98.38 | 83.84 | 79.44 | 24.78 | 0.055 | 1,347,456 |
| 막전위 차이, population LIF | 91.55 ± 0.21 | 98.37 | 84.50 | 79.84 | 25.40 | 0.038 | 1,353,600 |
| 막전위 차이, population f-LIF | 91.25 ± 0.24 | 98.37 | 84.23 | 78.41 | 26.82 | 0.038 | 1,353,600 |
| OR, LIF | 91.14 ± 0.08 | 98.32 | 83.64 | 78.75 | 2.15 | 0.075 | 904,320 |
| OR, f-LIF | 91.13 ± 0.21 | 98.30 | 82.81 | 79.36 | 2.25 | 0.057 | 904,320 |
| OR, population LIF | 91.27 ± 0.26 | 98.30 | 83.56 | 79.50 | 3.00 | 0.090 | 910,464 |
| OR, population f-LIF | 91.19 ± 0.45 | 98.30 | 83.03 | 79.46 | 4.39 | 0.079 | 910,464 |

### 사전 고정 판정

| 비교 | seed별 A − B (%p) | 평균 | 판정 | 에너지 A/B | 기준 (2) |
|---|---|---:|---|---:|---|
| **G1** 막전위 차이 LIF − Spikformer식 | −0.84 / −1.05 / −0.47 | −0.78 | **나쁨** | 2.58 | 미충족 |
| G2 막전위 차이 f-LIF − Spikformer식 | −0.67 / −0.82 / −0.87 | −0.78 | 나쁨 | 2.59 | 미충족 |
| G2 막전위 차이 population LIF − Spikformer식 | −1.10 / −0.53 / −0.39 | −0.67 | 나쁨 | 2.66 | 미충족 |
| G2 막전위 차이 population f-LIF − Spikformer식 | −1.10 / −0.80 / −1.02 | −0.98 | 나쁨 | 2.81 | 미충족 |
| G3 막전위 차이 − OR, LIF | +0.51 / −0.04 / +0.41 | +0.29 | 차이 없음 | 11.49 | |
| G3 막전위 차이 − OR, f-LIF | +0.43 / +0.53 / −0.03 | +0.31 | 차이 없음 | 11.03 | |
| G3 막전위 차이 − OR, population LIF | −0.10 / +0.29 / +0.64 | +0.28 | 차이 없음 | 8.47 | |
| G3 막전위 차이 − OR, population f-LIF | −0.26 / +0.74 / −0.31 | +0.06 | 차이 없음 | 6.10 | |
| G4 OR population LIF − Spikformer식 | −1.00 / −0.82 / −1.03 | −0.95 | 나쁨 | 0.31 | 미충족 |
| G5(보고) OR LIF − Spikformer식 | −1.35 / −1.01 / −0.87 | −1.08 | 나쁨 | 0.22 | 미충족 |
| G5(보고) OR f-LIF − Spikformer식 | −1.10 / −1.34 / −0.84 | −1.09 | 나쁨 | 0.24 | 미충족 |
| G5(보고) OR population f-LIF − Spikformer식 | −0.84 / −1.55 / −0.71 | −1.03 | 나쁨 | 0.46 | 미충족 |

### 점검과 참고값
- **재현:** OR LIF·OR f-LIF의 seed별 macro-F1과 총 에너지가 7단계(`flif-v1-cls3`, 10-19) run과 소수점 여섯째 자리까지 같다(예: LIF seed 7 0.912311 / 2.133258 µJ). 8일간의 코드 추가가 MIT-BIH의 기존 경로를 바꾸지 않았다는 확인이다.
- 참고(다른 suite, 판정 아님): 5단계 NSMT 교차 주의 `hippo_only` 91.83, ECG 모델 91.58. 이번 Spikformer식(92.22)은 이 작업 계열의 MIT-BIH 최고값이다.
- 사전 예상과 비교:
  - G1 "차이 없음 또는 나쁨(−0.3 ~ −1.0)" → 나쁨 −0.78로 범위 안.
  - G3 "차이 없음" → 맞음.
  - G4 "나쁨(−0.5 ~ −1.2), 기준 (2) 미충족" → 맞음.

### 해석 (탐색, seed 3)
- **CinC에서 Spikformer식과 동률이던 막전위 차이 Neo-mixer LIF는 MIT-BIH에서 0.78점 낮다.**
  - 네 뉴런 모두 막전위 차이 합치기는 OR보다 좋지 않다(+0.06 ~ +0.31, 차이 없음).
  - 에너지는 OR의 6–11배, Spikformer식의 2.6–2.8배다.
  - CinC에서 이 합치기가 준 이득(LIF +4.24)은 11토큰 심박에서는 거의 나타나지 않는다.
- 주의가 없는 Neo-mixer는 OR·막전위 차이 모두 Spikformer식보다 0.7–1.1점 낮다. 7단계에서 NSMT 교차 주의(`hippo_only`)보다 0.7–1.2점 낮았던 것과 같은 크기다.
- 이 과제(11토큰)는 기억을 요구하지 않는다(5–7단계, 과제 재검토 보고서). 그래서 이 결과는 "짧은 입력에서 주의 없는 T = N 섞기의 비용"을 잰 것이다. T = N 기억에 대한 증거는 아니다.
- 에너지 쪽: OR Neo-mixer는 Spikformer식의 0.22–0.46배 에너지에 0.95–1.09점 낮다. 기준 (2)(평균 ≥ −0.5)는 미충족이다.

**아직:** ETT 432 run(이 시각 ETTm1 H720의 무거운 조건들이 학습 중이다; 공유 GPU에서 epoch당 150–210 s라 사전 고정 때의 12–15시간보다 길어질 수 있다). ETT가 끝나면 묶음 결과 항목과 태그를 쓴다.

**commit:** 이 항목, MIT-BIH `raw.txt`·`summary.md`를 commit 하고 `exp/nsmt-flif-neo`만 push.

---

## 2026-10-28 12:27 KST — B를 90 epoch으로 다시 결과 (CinC fold 0, 15 run): **덧붙인 T = N 신피질 네 개 모두 기억 없는 대조보다 나쁨(D2 −0.54 ~ −1.79)** — Spikformer식@90보다 좋은 것은 LIF(+0.60)와 기억 없는 대조(+1.14)뿐이고, 이득은 덧붙인 파라미터 몫; B 형태를 닫는다

**직전 commit:** `f0950c9a1`. 사전 고정은 10-27 17:06 항목(`637f67345`)이다.

**기록이 늦었다:** pool은 10-28 03:40에 끝났는데 이 항목은 12:27에 쓴다(약 9시간 늦음). "pool이 끝나면 바로 기록" 원칙을 어겼다. 그 사이 사용자 브리핑(01:17)에서는 3/3 seed가 끝난 두 조건(population LIF, population f-LIF)의 D1만 중간값으로 보고했다.

**실행:** tmux `flif_addneo90`, `scripts/gpu_pool2.sh`, GPU 0·1에 2개씩. 시작 10-27 17:07, 끝 10-28 03:40. **15/15 완료, rc ≠ 0 없음, SKIP 0**, 모두 90 epoch.
- run 시간: 기억 없음 1,307–1,511 s, LIF 6,004–6,433 s, f-LIF 11,910–11,981 s, population f-LIF 13,892–14,204 s, population LIF 14,115–14,753 s. 같은 시간대에 일반화 묶음 pool과 다른 세션의 pool이 GPU를 함께 썼다.
- run이 기록한 commit: 처음 4개 `637f67345`, 나머지 11개 `f0950c9a1`. 그 사이 바뀐 파일은 CinC 학습이 import 하지 않는 새 파일뿐이다(`check_cls.py`, `forecast_wrap.py`, `summarize_gen.py`, `train_forecast.py`). 모델 경로는 같다.

**산출물:**
- 요약: `nsmt_flif_v1/classification/results/flif-v1-rhythm-addneo90-cinc/{raw.txt, summary.md, pool_runs.txt}` (`summarize_rhythm.py --addneo90 --suite flif-v1-rhythm-addneo90-cinc`)
- 실행 폴더: `log/flif-v1-rhythm-addneo90-cinc/CINC2017/…`(로컬)

### 결과 (최고 검증 가중치로 test, CinC 점수 = 리듬 세 클래스 F1 평균, seed 42 / 7 / 2026 평균 ± 표준편차, %)

| 조건 | epoch | CinC 점수 | macro-F1 | 최고 검증 | 최고 epoch | 검증 − test | 마지막 학습 CE | 총 µJ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Spikformer식 (T_h 4) | 30 | 65.60 ± 1.48 | 61.94 | 68.79 | 28.0 | 3.19 | 0.245 | 127.4 |
| Spikformer식 (T_h 4) | 90 | 64.89 ± 0.80 | 60.26 | 71.58 | 57.7 | 6.68 | 0.070 | 130.9 |
| + 기억 없는 LIF 신피질 (토큰마다 초기화) | 30 | 65.84 ± 1.92 | 59.43 | 69.21 | 25.3 | 3.38 | 0.196 | 161.6 |
| + 기억 없는 LIF 신피질 | 90 | **66.04 ± 0.27** | 61.48 | 71.06 | 60.7 | 5.02 | 0.059 | 168.0 |
| + T = N LIF 신피질 | 30 | 63.34 ± 1.55 | 57.32 | 67.38 | 20.3 | 4.04 | 0.205 | 165.4 |
| + T = N LIF 신피질 | 90 | 65.49 ± 0.44 | 60.90 | 70.03 | 49.3 | 4.54 | 0.058 | 170.9 |
| + T = N f-LIF 신피질 | 30 | 64.35 ± 0.43 | 59.89 | 68.24 | 22.3 | 3.89 | 0.193 | 170.1 |
| + T = N f-LIF 신피질 | 90 | 64.25 ± 1.48 | 59.42 | 70.58 | 53.3 | 6.33 | 0.056 | 174.1 |
| + T = N population LIF 신피질 (soma 0.5) | 30 | 66.06 ± 0.71 | 59.62 | 70.21 | 23.0 | 4.14 | 0.224 | 172.8 |
| + T = N population LIF 신피질 | 90 | 65.38 ± 1.24 | 60.23 | 71.98 | 48.0 | 6.60 | 0.060 | 179.6 |
| + T = N population f-LIF 신피질 (soma 1.0) | 30 | 64.72 ± 0.40 | 59.15 | 69.89 | 24.7 | 5.17 | 0.224 | 191.5 |
| + T = N population f-LIF 신피질 | 90 | 65.28 ± 1.65 | 60.47 | 71.95 | 59.7 | 6.67 | 0.056 | 196.9 |

30 epoch 줄은 B(`flif-v1-rhythm-addneo-cinc`)와 9단계(`flif-v1-rhythm-cinc`, Spikformer식)의 run이다. Spikformer식@90은 A(`flif-v1-rhythm-budget-cinc`)의 run이다.

### 사전 고정 판정 (seed별 짝, %p; "좋음" = 평균 ≥ +0.5이고 seed 3개 중 2개 이상, "나쁨"은 거울)

| 비교 | A | B | seed별 A − B | 평균 | 판정 | 에너지 A/B | 기준 (2) |
|---|---|---|---|---:|---|---:|---|
| **D1** | 기억 없음@90 | Spikformer식@90 | +0.09 / +1.28 / +2.06 | +1.14 | 좋음 | 1.28 | 충족 |
| **D1** | T = N LIF@90 | Spikformer식@90 | +0.24 / +0.60 / +0.96 | +0.60 | 좋음 | 1.31 | 충족 |
| **D1** | T = N f-LIF@90 | Spikformer식@90 | +0.01 / −2.27 / +0.32 | −0.64 | 차이 없음 | 1.33 | 미충족 |
| **D1** | T = N population LIF@90 | Spikformer식@90 | +0.36 / +1.19 / −0.11 | +0.48 | 차이 없음 | 1.37 | 미충족 |
| **D1** | T = N population f-LIF@90 | Spikformer식@90 | −1.83 / −0.03 / +3.02 | +0.39 | 차이 없음 | 1.50 | 미충족 |
| **D2** (주: LIF) | T = N LIF@90 | 기억 없음@90 | +0.15 / −0.68 / −1.10 | −0.54 | **나쁨** | 1.02 | |
| D2 | T = N f-LIF@90 | 기억 없음@90 | −0.07 / −3.55 / −1.73 | −1.79 | 나쁨 | 1.04 | |
| D2 | T = N population LIF@90 | 기억 없음@90 | +0.28 / −0.09 / −2.17 | −0.66 | 나쁨 | 1.07 | |
| D2 | T = N population f-LIF@90 | 기억 없음@90 | −1.91 / −1.31 / +0.96 | −0.75 | 나쁨 | 1.17 | |
| D3 | 기억 없음@90 | 기억 없음@30 | −2.12 / +0.64 / +2.07 | +0.20 | 차이 없음 | 1.04 | |
| D3 | T = N LIF@90 | @30 | +2.38 / +0.78 / +3.31 | +2.16 | 좋음 | 1.03 | |
| D3 | T = N f-LIF@90 | @30 | +0.99 / −1.16 / −0.14 | −0.10 | 차이 없음 | 1.02 | |
| D3 | T = N population LIF@90 | @30 | −0.80 / +0.20 / −1.46 | −0.69 | 나쁨 | 1.04 | |
| D3 | T = N population f-LIF@90 | @30 | −1.03 / −0.09 / +2.80 | +0.56 | 차이 없음 | 1.03 | |
| D4(보고) | 기억 없음@90 | Spikformer식@30 | −1.52 / +1.84 / +1.00 | +0.44 | 차이 없음 | 1.32 | |
| D4(보고) | T = N LIF@90 | Spikformer식@30 | −1.37 / +1.16 / −0.11 | −0.10 | 차이 없음 | 1.34 | |
| D4(보고) | T = N f-LIF@90 | Spikformer식@30 | −1.59 / −1.71 / −0.74 | −1.35 | 나쁨 | 1.37 | |
| D4(보고) | T = N population LIF@90 | Spikformer식@30 | −1.24 / +1.75 / −1.17 | −0.22 | 차이 없음 | 1.41 | |
| D4(보고) | T = N population f-LIF@90 | Spikformer식@30 | −3.43 / +0.53 / +1.96 | −0.31 | 차이 없음 | 1.55 | |

- population LIF의 D1은 원값으로 +0.4815라 "좋음" 기준(+0.5)에 0.02 모자란다. 규칙대로 "차이 없음"이다. "좋음"이었더라도 D2(−0.66 나쁨)가 그대로라 해석은 바뀌지 않는다.
- 사전 예상과 비교:
  - D1 "population LIF는 좋음일 수 있음(+0.5 ~ +1.5), 나머지는 차이 없음" → population LIF +0.48 차이 없음, 대신 LIF와 기억 없음이 좋음. **틀림.**
  - D2 "LIF 차이 없음 또는 나쁨" → 나쁨(−0.54). 맞음.
  - D3 "덧붙인 모델도 더 외워 나빠지거나 차이 없음(0 ~ −1)" → LIF는 +2.16 좋음, population LIF −0.69 나쁨, 나머지 차이 없음. 부분적으로 틀림.
  - "D1이 좋아져도 D2가 따라오지 않아 T = N 기억의 기여는 보이지 않을 것" → 맞음.

### 해석 (탐색, CinC fold 0, seed 3)
- **사전 해석 규칙 적용:** D1 "좋음"(LIF)이지만 D2가 "좋음"이 아니므로 이득은 덧붙인 파라미터·인코딩 몫이다. 게다가 D2는 네 뉴런 모두 "나쁨"이다. 상태를 토큰 사이에 이어 가는 T = N 신피질은 같은 자리에 둔 기억 없는 신피질보다 0.5–1.8점 낮다. 30 epoch의 C2(LIF −2.50)와 같은 방향이고, 90 epoch에서 차이가 줄었을 뿐 뒤집히지 않았다.
- **B 형태(어텐션 옆에 덧붙인 T = N 신피질)는 닫는다.** 30·90 epoch 어디에서도 T = N 기억의 기여가 보이지 않는다.
- D1 "좋음"은 조심해서 읽는다. Spikformer식은 90 epoch에서 외워서 나빠졌다(64.89 < 30 epoch 65.60, 검증 − test 6.68). 각자 더 나은 예산끼리 비교한 D4에서는 "좋음"이 없다.
- 덧붙인 모델도 90 epoch에서 학습 CE가 0.056–0.060으로 내려가 Spikformer식(0.070)처럼 외운다. 검증 − test는 기억 없음(5.02)과 LIF(4.54)가 가장 작다.
- 이 결과는 과제 재검토(10-27 18:13)의 결론과 맞는다. 어텐션이 모든 토큰을 보는 구조에서는 신경 상태가 더할 정보가 적다.

**아직:** 다음 사전 등록 대상(CinC 사후 진단 / 지연 단서 ECG / PPG-DaLiA 스트리밍)은 사용자 결정을 기다린다.

**commit:** 아래 ETT 결과 항목과 함께 commit 하고 `exp/nsmt-flif-neo`만 push.

---

## 2026-10-28 12:29 KST — 일반화 묶음 결과 2/2: ETT 432 run — **G1 막전위 차이 Neo-mixer LIF는 Spikformer식과 MSE 차이 없음(R +0.34 %)**; 에너지 기준 (2)는 **제 에너지 계산 결함을 바로잡으면 미충족(0.49 → 1.03배)**; OR population LIF(G4)만 기준 (2) 충족(R +0.90 %, 바로잡은 0.43배); 묶음 종합: CinC의 동률은 MIT-BIH(나쁨)·ETT(차이 없음)로 이어지지 않음

**직전 commit:** `f0950c9a1`. 사전 고정은 10-27 17:32 항목(`583e842f3`)이다. MIT-BIH 부분은 10-27 19:00 항목에 있다.

**기록이 늦었다:** ETT pool은 10-28 10:25에 끝났는데 이 항목은 12:29에 쓴다(약 2시간 늦음).

### 실행
- tmux `flif_gen`, 공통 대기열 `forecasting/scripts/queues/gen-20261027.txt`(MIT-BIH 27줄 다음 ETT 432줄), GPU 2·3에 5개씩.
- ETT 첫 run 시작 10-27 18:31, 마지막 run 끝 10-28 10:25. **432/432 완료, SKIP 0.** pool 기록에서 459개 job(MIT-BIH 포함) 모두 rc = 0이다.
- run 시간 234–6,364 s. 같은 시간대에 B 90 epoch pool과 다른 세션의 pool이 GPU를 함께 썼다.
- run이 기록한 commit: `26915f45b` 10개, `f0950c9a1` 422개. `583e842f3`부터 `f0950c9a1`까지 `nsmt_flif_v1/` 안에서 바뀐 것은 MIT-BIH 결과 파일뿐이다. 코드 경로는 사전 고정 때와 같다.

**산출물:**
- `nsmt_flif_v1/forecasting/results/flif-v1-gen-ett/`
  - `raw.txt`, `pool_runs.txt`(MIT-BIH 포함 전체 pool 기록)
  - `summary.md`: 사전 고정 그대로 (`summarize_gen.py --ett --suite flif-v1-gen-ett`)
  - `summary_energyfix.md`: 바로잡은 에너지 (`--energy_fix`)
  - `energy_recount.csv`: run별 재계산 값
- 실행 폴더·가중치: `forecasting/log/flif-v1-gen-ett/{ETTh1,ETTh2,ETTm1,ETTm2}/p{96,192,336,720}/…`(로컬)

### 에너지 계산 결함과 사후 정정 (제 실수)
- **결함:** `forecast_wrap.Forecaster`는 Spikformer식 몸통의 스파이크를 T_h = 4 반복에 걸쳐 평균 낸 뒤 평평한 head `Linear(N·D → H)`에 넣는다.
  - 그래서 head 입력이 0/1이 아니라 0, 0.25, 0.5 같은 값이다. syops는 head를 모든 입력에 대한 곱셈-누적(MAC, 4.6 pJ)으로 센다.
  - Neo-mixer head는 0/1 스파이크를 받으므로, 실제 발화율만큼의 덧셈(AC, 0.9 pJ)으로 센다.
  - 분류 과제에서는 Spikformer식 head가 `Linear(D → 클래스 수)`로 작아서 드러나지 않았다. ETT의 평평한 head는 N·D·H(예: 1,536 × 720)라, Spikformer식 에너지의 대부분이 head에서 나왔다(seed 42 ETTm1: head MAC이 전체 MAC의 79 %(H336)·89 %(H720)).
- **발견 경위:**
  - 사전 고정 항목에 "ETT에서는 0.5배 안팎이다(1 epoch 값; 원인은 따로 보지 않았다)"라고 적었다. 이상한 비를 이미 봤는데 원인을 확인하지 않았다.
  - 10-27 23:17 사용자 브리핑에서 per-layer 기록으로 원인을 찾아 보고했다. 재계산은 pool이 끝난 뒤 오늘 했다.
- **정정 방법:** head는 선형이고 bias가 없다(`--no-bias`). 그래서 head(평균_t s_t) = (1/T_h) Σ_t head(s_t)이다. 같은 모델을 "각 반복의 0/1 스파이크에 head를 적용(1/T_h는 가중치에 흡수)하고 T_h개 출력을 더함"으로 구현할 수 있다. 출력과 MSE는 그대로다.
  - 바로잡은 head 연산 = T_h × 평균 발화율 × (N·D) × H × C 덧셈 + (T_h − 1) × H × C 덧셈(출력 합). 여기서 C = 7 채널(창 하나 = 7행)이다.
  - 바로잡은 총 에너지 = 기록된 총 µJ − head MAC × 4.6 pJ + 바로잡은 head AC × 0.9 pJ.
  - 평균 발화율은 최고 검증 가중치(`checkpoint.pth`, `final+result.csv`와 같은 가중치)로 test 집합에서 잰다.
- **스크립트:** `nsmt_flif_v1/classification/energy_recount_ett.py`(새). 점검은 실패하면 멈추는 방식이고, 모두 통과했다.
  - 다시 계산한 test MSE가 Spikformer식 48 run 모두 기록값과 소수 여섯째 자리까지 같다(차이 0.0).
  - 반복 단계마다 head 입력이 정확히 0/1이다(48/48).
  - head MAC = N·D·H·C가 syops per-layer 줄과 맞는다.
  - Neo-mixer 384 run의 head 줄은 모두 MAC 0이다. 그래서 Neo-mixer 에너지는 기록값 그대로 둔다.
- **크기:**
  - Spikformer식 head 입력의 발화율은 0.050–0.096이다.
  - Spikformer식 총 에너지(16칸·seed 평균)는 22.99 → **9.20 µJ**이다.
  - H별로는 96: 12.64 → 8.72, 192: 16.81 → 8.95, 336: 22.95 → 9.17, 720: 39.55 → 9.97 µJ이다. 정정 뒤에는 H에 거의 무관하다.
- **분류 과제 영향:** 무시할 만하다. Spikformer식 head MAC은 MIT-BIH 7.68 K(0.035 µJ / 총 9.49 µJ), CinC 6.14 K(0.028 µJ / 129.4 µJ)이다. 10-27 19:00 MIT-BIH 판정과 이전 CinC 에너지 비는 그대로다.
- **지위:** 사전 고정에 없던 사후 변경이다. 두 값을 모두 적는다. **ETT 기준 (2)는 바로잡은 값으로 판정한다.** 이 변경은 Neo-mixer에 불리한 방향(Spikformer식 에너지를 낮춤)이다.

### 결과: 사전 고정 판정 (test MSE; r = 100 (A − B) / B per seed; 칸 = 데이터 4 × 예측 길이 4)
칸 "좋음"은 평균 r ≤ −1 %이고 seed 3개 중 2개 이상, "나쁨"은 거울이다. 전체 "좋음"은 R(16칸 평균) ≤ −1 %이고 48 seed 쌍 중 32개 이상, "나쁨"은 거울이다. 기준 (2)는 "좋음", 또는 R ≤ +1 %이면서 에너지 ≤ 0.5배다(칸별 에너지 비의 16칸 평균).

| 비교 | A | B | 칸 좋음 / 없음 / 나쁨 | R | A < B seed 쌍 | 판정 | 에너지 A/B (사전 고정 계산) | 기준 (2) (사전 고정 계산) | **에너지 A/B (정정)** | **기준 (2) (정정)** |
|---|---|---|---|---:|---:|---|---:|---|---:|---|
| **G1** | 막전위 차이 LIF | Spikformer식 | 2 / 9 / 5 | **+0.34** | 16/48 | **차이 없음** | 0.49 | 충족 | **1.03** | **미충족** |
| G2 | 막전위 차이 f-LIF | Spikformer식 | 2 / 9 / 5 | +0.51 | 16/48 | 차이 없음 | 0.52 | 미충족 | 1.09 | 미충족 |
| G2 | 막전위 차이 population LIF | Spikformer식 | 1 / 3 / 12 | +1.59 | 8/48 | **나쁨** | 0.59 | 미충족 | 1.25 | 미충족 |
| G2 | 막전위 차이 population f-LIF | Spikformer식 | 1 / 10 / 5 | +0.74 | 16/48 | 차이 없음 | 0.77 | 미충족 | 1.62 | 미충족 |
| G3 | 막전위 차이 LIF | OR LIF | 2 / 11 / 3 | +0.10 | 23/48 | 차이 없음 | 4.84 | | 4.84 | |
| G3 | 막전위 차이 f-LIF | OR f-LIF | 0 / 14 / 2 | +0.26 | 18/48 | 차이 없음 | 4.11 | | 4.11 | |
| G3 | 막전위 차이 population LIF | OR population LIF | 1 / 11 / 4 | +0.71 | 16/48 | 차이 없음 | 2.98 | | 2.98 | |
| G3 | 막전위 차이 population f-LIF | OR population f-LIF | 1 / 12 / 3 | +0.40 | 15/48 | 차이 없음 | 2.09 | | 2.09 | |
| **G4** | OR population LIF | Spikformer식 | 1 / 5 / 10 | +0.90 | 9/48 | 차이 없음 | 0.21 | 충족 | **0.43** | **충족** |
| G5(보고) | OR LIF | Spikformer식 | 1 / 13 / 2 | +0.24 | 13/48 | 차이 없음 | 0.10 | 충족 | 0.22 | 충족 |
| G5(보고) | OR f-LIF | Spikformer식 | 2 / 11 / 3 | +0.25 | 17/48 | 차이 없음 | 0.13 | 충족 | 0.27 | 충족 |
| G5(보고) | OR population f-LIF | Spikformer식 | 2 / 10 / 4 | +0.35 | 16/48 | 차이 없음 | 0.38 | 충족 | 0.81 | **미충족** |

**G1 칸별 평균 r (%)**:

| | H96 | H192 | H336 | H720 |
|---|---|---|---|---|
| ETTh1 | +3.1 나쁨 | −0.8 | +0.9 | −3.7 좋음 |
| ETTh2 | +1.4 나쁨 | +1.2 나쁨 | +1.5 나쁨 | −0.3 |
| ETTm1 | +0.5 | −1.4 좋음 | +1.4 나쁨 | −0.9 |
| ETTm2 | +0.9 | +0.3 | +0.8 | +0.3 |

모든 조건의 칸별 값과 MSE·MAE 표는 `summary.md`에 있다.

**에너지 (16칸·seed 평균, 창 하나당 총 µJ, 정정 값):**

| 조건 | 총 µJ | 신피질 발화율 |
|---|---:|---:|
| Spikformer식 | 9.20 (사전 고정 계산 22.99) | – |
| 막전위 차이 LIF / f-LIF / population LIF / population f-LIF | 9.93 / 10.41 / 11.86 / 15.23 | 0.055 / 0.050 / 0.017 / 0.021 |
| OR LIF / f-LIF / population LIF / population f-LIF | 2.01 / 2.50 / 3.97 / 7.35 | 0.060 / 0.054 / 0.053 / 0.047 |

### 점검과 참고값
- 학습은 일찍 멈췄다. 최고 검증 epoch 뒤 10 epoch 기다림으로, 평균 학습 epoch는 14.8–17.5다(최대 50, ETTh2는 100). ETT에서는 몇 epoch 안에 검증 손실이 바닥이다.
- 실제 학습 시간은 Neo-mixer가 Spikformer식보다 길다. ETTm1 H720 기준 Spikformer식 457–523 s, Neo-mixer 1,205–4,396 s다. 토큰 24개를 차례로 처리하는 T = N 몸통 때문이다. 에너지 추정과는 별개다.
- 칸 사이 편차가 크다. ETTh1 H720에서는 Neo-mixer 8개 모두 "좋음"(−1.6 ~ −4.0 %)이고, ETTh1 H96에서는 8개 모두 "나쁨"(+2.0 ~ +3.6 %)이다. 칸 하나로는 판정하지 않는다는 사전 규칙이 필요했던 이유다.
- 사전 예상과 비교:
  - G1 "차이 없음(|R| < 1 %), 기준 (2)는 경계" → 차이 없음 +0.34 %. 맞음. 기준 (2)는 "경계"가 아니라, 결함을 바로잡으면 1.03배로 분명히 미충족이다.
  - G4 "차이 없음, 약 0.3배라 충족" → 차이 없음, 0.43배(정정)로 충족. 맞음(에너지 비는 예상보다 큼).
  - G3 "차이 없음" → 네 뉴런 모두 차이 없음. 맞음.

### 해석 (탐색, seed 3)
- **사전 해석 규칙 적용:**
  - "G1이 두 과제 모두 차이 없음 이상" → 아니다(MIT-BIH 나쁨 −0.78, ETT 차이 없음). "G1이 나쁨이면 CinC 결과는 그 과제에 한정" 쪽이다.
  - "G4가 기준 (2)를 충족하는 과제가 있으면 에너지 효율 주장의 후보" → ETT에서 충족(R +0.90 %, 0.43배)이므로 후보다.
  - 다만 R가 상한(+1 %)에 가깝고, 칸 10개가 "나쁨", Neo-mixer가 나은 seed 쌍은 9/48이다. 정확도에서는 Spikformer식이 조금 낫고, 에너지를 절반 아래로 쓰는 대신 MSE가 약 1 % 나쁜 교환이다.
- **막전위 차이 합치기의 에너지 약점은 ETT에서도 남는다.** 정정 뒤 Spikformer식과 거의 같은 에너지(1.03배)에 MSE는 차이 없음이다. OR보다 낫지도 않다(G3 모두 차이 없음, 에너지 2.1–4.8배).
- **묶음 종합 (선택 모델 G1과 에너지 후보 G4):**

  | 과제 | G1 막전위 차이 LIF − Spikformer식 | G1 에너지 | G4 OR population LIF − Spikformer식 | G4 에너지 |
  |---|---|---:|---|---:|
  | CinC (선택 근거, fold 0–4, 30 epoch) | −0.21, 차이 없음 | 2.1배 | (fold 0, 90 epoch) −1.01 | 0.28배 |
  | MIT-BIH | −0.78, 나쁨 | 2.58배 | −0.95, 나쁨 | 0.31배 |
  | ETT (MSE 변화 %, 양수 = 나쁨) | +0.34 %, 차이 없음 | 1.03배(정정) | +0.90 %, 차이 없음 | 0.43배(정정) |

  - 어텐션 없는 Neo-mixer는 세 과제 어디에서도 Spikformer식보다 낫지 않았다. 정확도를 맞추면 에너지 장점이 없고(막전위 차이), 에너지 장점을 지키면 정확도가 조금 낮다(OR). 기준 (2)를 충족한 경우는 ETT의 OR 계열(LIF, f-LIF, population LIF)뿐이다.
  - 이 묶음은 T = N 기억을 재는 실험이 아니다. MIT-BIH는 11토큰이고, ETT는 96 스텝을 24토큰으로 본다. 그래서 "어텐션 없이 뉴런 상태로 섞을 때의 비용"을 잰 것이다.

**코드:**
- `nsmt_flif_v1/classification/energy_recount_ett.py`(새): Spikformer식 head를 스파이크 덧셈으로 다시 셈. 점검 포함.
- `nsmt_flif_v1/classification/summarize_gen.py`: `--energy_fix` 추가(`energy_recount.csv`의 정정 값으로 같은 판정을 다시 내려 `summary_energyfix.md`에 씀; 빠진 run은 incomplete). 옵션 없이 돌리면 `summary.md`가 이전과 바이트 단위로 같음을 확인했다.
- 돌고 있던 pool은 없었고, `train_forecast.py`·`forecast_wrap.py`는 바꾸지 않았다. 앞으로 Spikformer식 예측을 다시 돌린다면, 래퍼가 head를 반복마다 적용하도록 고치는 것이 맞다.

**아직:**
- 다음 사전 등록 대상은 사용자 결정을 기다린다: CinC 사후 진단(순서 섞어 재학습 등), 지연 단서 ECG, PPG-DaLiA 스트리밍(과제 재검토 보고서).
- 에너지 후보(G4, ETT)를 주장으로 삼을지도 사용자와 정해야 한다.

**commit / 태그:** 이 항목과 위 B 결과 항목, 결과 파일, 두 스크립트를 commit 한다. 태그 `exp/nsmt-flif-neo-20261028`(B 90 epoch와 일반화 묶음 완료)을 만든다. `exp/nsmt-flif-neo`와 이 태그만 push 한다. 태그된 commit은 이 태그로 가리킨다.

---

## 2026-10-28 16:32 KST — 사전 고정: 원인 분석(학습 없음, 기존 90 epoch 가중치 30개) — (가) B에서 T = N 신피질이 기억 없는 신피질보다 나쁜 이유(H1–H4), (나) Neo-mixer가 Spikformer식을 넘지 못하는 이유(H5); 점검 5/5 run 통과; 사용자 제안(해마 스텝별 신피질 교차 주의) 검토 후 사용자가 폐기

**직전 commit:** `259286b6f` (B 90 epoch·ETT 결과). 태그 `exp/nsmt-flif-neo-20261028` 이후 첫 항목이다.

**배경 (사용자 10-28 "먼저 원인을 분석하자"):** 다음 실험을 고르기 전에 원인을 분석하기로 했다. 저는 "원인"을 둘로 읽었다. (가) B에서 Spikformer식 어텐션에 덧붙인 T = N 신피질이 같은 자리의 기억 없는 신피질(토큰마다 1스텝)보다 나쁜 이유다(D2 네 뉴런 −0.54 ~ −1.79). (나) 그 바탕으로, 어텐션이 없는 Neo-mixer가 CinC·MIT-BIH·ETT 어디서도 Spikformer식을 넘지 못하는 이유다. 10-21 원인 분석(6개 문제)은 재학습으로 원인을 떼어 내는 실험이었다(위치·도달 거리·T_h 4·soma). 이번에는 **재학습 없이 이미 있는 가중치로 기제를 직접 잰다.** 사용자가 가설 다섯 개와 범위를 그대로 승인했다(10-28).

**사용자 제안 2 (기록만, 구현·학습 없음):** "[NSMT 해마만 T=4] 모델(1-C `nsmt_lif_t4`)에서 지금은 해마의 N 축과 신피질의 N 축(= 신피질 시간) 사이 교차 주의를 T번 반복한다. 대신 해마의 t번째 임베딩 [B, N, D]와 신피질의 [N(t), B, D] 사이 교차 주의를 T번 하자." 제 검토(코드 `Block.forward` xattn 경로와 `SSA_rel_scl` 대조)는 다음과 같다. 이 주의에는 softmax가 없다. 그래서 키가 하나면 토큰 n의 출력은 (q_n·k)·v다. 모든 토큰이 같은 벡터를 받고 크기만 다르다. 해마 토큰끼리 비교하는 길이 사라진다. 이것은 과제 재검토가 권한 "어텐션을 가리는 설계"와 같다. 위험은 통로가 좁다는 점(스냅샷 하나 = 0/1 384개)과 LIF 신피질이 2–3토큰만 기억한다는 점이다. 해마 4스텝과 신피질 117스텝의 대응 N(t)를 두 번 물었다. 사용자는 "잘못 생각했다. 이 아이디어는 폐기하자"고 답했다. 코드·run은 없다.

**가설과 측정** (모두 CinC fold 0 test 창, 최고 검증 가중치 `checkpoint.pth`; H3의 기울기만 학습 crop):

| | 가설 | 측정 | 대상 |
|---|---|---|---|
| H1 | **토큰이 뭉개진다.** T = N 출력에는 앞 토큰이 새어 들어와 토큰 고유 정보가 흐려진다. 어텐션은 날카로운 키가 필요하다. | 고정 test 창 768개(rng 0)에서 신피질 출력 [N, W, D]. ridge 되읽기(λ 10, 창 단위로 2:1 분할, R²): 그 토큰의 입력 조각(지연 0–8), 토큰 안 R-peak 유무, 그 토큰까지의 마지막 RR 간격(≈1 s 기억 필요; 기억 탐침). 이웃 토큰 출력 cosine. 신피질 키의 유효 개수 (Σ\|s\|)²/Σs²(주의 점수 s2, 첫 256창). | B 5조건 × 3 seed |
| H2 | **위치에 따라 표현이 흘러간다.** 앞 토큰은 이력이 없고 뒤 토큰은 가득하다. | 토큰 위치별 출력 발화율과 자기 조각 되읽기 R²: 처음 5토큰 / 정상 구간(토큰 ≥ 20) 비, 정상 구간 기울기. | B |
| H3 | **신피질이 덜 배운다.** 117토큰을 거스르는 기울기가 약해 신피질이 초기값 근처에 머문다. | 층 묶음별 초기값에서 움직인 상대 거리 ‖W − W0‖/‖W0‖. W0은 seed로 다시 만들고, alpha 0이라 한 번도 갱신되지 않은 decoder로 확인한다. 학습 crop 16 × 32개에서 CE 기울기 크기(평가 모드 BN): 신피질 / 자기 주의. | B |
| H4 | **해마가 신피질을 안 쓴다.** 덧붙인 키는 중복이고, 차이는 파라미터·학습 잡음 몫이다. | test 점수: 신피질 출력을 배치의 다음 창 것으로 / 0으로 / **이력 섞기**(신피질이 토큰을 고정된 무작위 순서로 읽고, 출력은 제 토큰 자리로 되돌림 — 각 토큰 출력은 자기 입력을 보되 앞 이력만 뒤섞임). 주의 출력에서 신피질 항 비중 ‖s2 v2‖ / (‖s v‖ + ‖s2 v2‖). | B |
| H5 | **과제가 긴 기억을 요구하지 않는다.** | test 점수: 각 창의 마지막 k토큰(k = 4, 8, 16, 32, 64; 16토큰 ≈ 4.1 s)만 남겨 창 길이로 이어 붙임(학습에서 짧은 기록을 늘이는 방식과 같음); 토큰 순서를 b토큰 묶음으로 섞음(b = 1, 4, 16; 순열 rng 0). | Spikformer식 + Neo-mixer LIF / f-LIF / population LIF / population f-LIF, 각 3 seed |

**판정 규칙 (사전 고정; `summarize_cause.py` docstring과 같음):** B는 T = N 뉴런 n마다 기억 없는 LIF와 seed로 짝짓는다(D2와 같은 짝, 주 비교는 LIF). "성립" = 평균 차이가 정한 방향으로 문턱 이상이고 3 seed 중 2개 이상에서 부호가 같음.
- **H1 지지:** 자기 조각 R²(지연 0)가 0.02 이상 낮고, 그리고 신피질 키 유효 개수가 10 % 이상 많음. 둘 중 하나면 "부분 지지". 기억 탐침(보고): 마지막 RR 되읽기 R²가 0.02 이상 높으면 "T = N 출력에 박동 간격 기억이 있음".
- **H2 지지:** T = N에서 |처음 5토큰 / 정상 − 1| ≥ 0.2가 2/3 seed 이상이고, 기억 없는 쪽은 < 0.1이 2/3 이상. 발화율 또는 되읽기 중 하나.
- **H3 지지:** 신피질의 초기값 거리가 10 % 이상 작고, 그리고 기울기 비(신피질 / 자기 주의)가 10 % 이상 작음. 하나면 "부분 지지".
- **H4 지지:** 다음 창 신피질로 바꿨을 때 점수 하락이 T = N LIF와 기억 없는 LIF 모두 평균 0.5 %p 미만. **기억 내용 미사용:** T = N 이력 섞기 하락이 평균 0.5 %p 미만.
- **H5 지지:** Spikformer식@90(3 seed 평균)의 마지막 16토큰 점수 ≥ 전체 − 2 %p, 그리고 b = 1 섞기 점수 ≥ 전체 − 2 %p. **Neo-mixer가 순서에 더 기댐:** b = 1 하락이 Spikformer식의 2배 이상이고 1 %p 이상.
- run이 빠지거나 점검에 실패하면 그 판정은 "미완"이다.

**사전 예상:** H5가 가장 유력하다(지지). Neo-mixer는 Spikformer식보다 순서에 더 기댈 것이다. H1은 LIF에서 지지 또는 부분 지지, H2는 지지(T = N의 앞 토큰 발화율 차이)로 예상한다. H3은 반반이다. H4는 "지지 안 됨"으로 예상한다: 다음 창 바꾸기 하락이 두 모델 모두 0.5–2 %p로, 신피질 항을 토큰별 특징으로는 쓴다. 다만 T = N 이력 섞기 하락은 0.5 %p 미만으로 "기억 내용 미사용"일 것이다. 기억 탐침은 T = N이 0.02 이상 높을 것이다. 기억은 있는데 쓰이지 않는다는 예상이다.

**대상 (30 run, 새 학습 없음):** `flif-v1-rhythm-addneo90-cinc`의 `spkneo_lif`, `spkneo_lif_nomem`, `spkneo_flif`, `spkneo_pop_lif`, `spkneo_pop_flif`(--kind b, 15). `flif-v1-rhythm-budget-cinc`의 `spk_ssa`, `mix_lif_bidir`, `mix_flif_bidir`, `mix_pop_lif_bidir`, `mix_pop_bidir`(--kind h5, 15). 사용자에게는 Neo-mixer를 "OR LIF·population LIF"로 말했다. 구조 비교에 population LIF와 population f-LIF를 늘 넣는다는 상시 규칙에 따라 네 뉴런으로 넓혔다(평가만이라 비용이 작다).

**코드 (기존 모듈은 바꾸지 않음):**
- `nsmt_flif_v1/classification/rhythm_cause.py`: 위 측정. 모델 메서드(`neo_forward`, `_tokens_mc`, `tokens`)는 인스턴스 속성으로 잠시 바꾸고 되돌린다. SSA는 `SSA_rel_scl.forward`를 두 항으로 나눈 재구현으로 잰다.
- `summarize_cause.py`: 위 판정 규칙 → `results/flif-v1-cause-cinc/summary.md`.
- `scripts/run_cause.sh`: 두 묶음의 `raw.txt` RESULT 줄(dir=)에서 30 run을 모아 GPU 4개에 하나씩 돌린 뒤 요약한다. 콘솔은 `log/flif-v1-cause-cinc/<name>.log`(로컬), run마다 한 줄씩 `results/flif-v1-cause-cinc/pool_runs.txt`에 남긴다.

**점검 (fail-closed, 하나라도 실패하면 exit 1, 그 run의 판정은 미완):** (1) 손대지 않은 평가가 기록된 test 점수(1e-6)와 `test_probs.npz`(최대 차이 ≤ 1e-6)를 재현. (2) 항등 변경(k = N 이어 붙이기, b = N 섞기, 항등 이력 섞기)에서 로짓이 비트 단위로 같음. (3) SSA 두 항 재구현의 출력이 모듈 출력과 비트 단위로 같음. (4) 기억 없는 신피질은 이력 섞기에서 로짓이 비트 단위로 같고, T = N 신피질은 달라짐(양성 대조). (5) 다시 만든 초기값이 갱신되지 않은 decoder와 정확히 같음. (6) 모든 값이 유한. `--check_only`(가설 수치는 쓰지도 출력하지도 않음)로 5개 run에서 확인했다: `spkneo_lif` seed 42(44 s), `spkneo_lif_nomem` seed 42(22 s), `spkneo_pop_flif` seed 42(74 s), `spk_ssa` seed 42(17 s), `mix_pop_bidir` seed 42(49 s). **5/5 통과.** 본 실행에서 30 run 모두 같은 점검을 다시 거친다.

**명령:** `bash nsmt_flif_v1/classification/scripts/run_cause.sh` (tmux `flif_cause`, GPU 0–3, 환경 `snn_recall`).

**범위 밖:** 재학습이 필요한 진단(토큰 순서를 섞어 다시 학습 등)은 결과를 본 뒤 필요하면 따로 사전 등록한다. 도달 거리 탐침은 10-20에 이미 쟀다.

**한계:** T = N과 기억 없는 모델은 따로 학습된 모델이다. seed 짝은 같은 seed라는 것 말고는 의미가 없다. 기억 없는 대조는 LIF뿐이라 다른 세 뉴런은 뉴런 종류도 다르다(D2와 같은 한계). H3 기울기는 평가 모드 BN에서 잰다(학습 때는 배치 통계). R-peak 검출은 단순한 문턱 방식이다. 이어 붙이기는 k토큰 주기의 반복을 만든다.

**commit:** 이 항목과 세 스크립트를 commit 하고 `exp/nsmt-flif-neo`만 push 한 뒤 실행한다.

---

## 2026-10-28 16:49 KST — 원인 분석 결과 (학습 없음, 30 run, 점검 30/30 통과): **(가) 미리 세운 원인 후보 넷 중 H1(토큰 뭉개짐)만 부분 지지. 오히려 T = N 쪽 해마가 신피질과 그 기억(이력)에 훨씬 더 기댄다(신피질을 0으로: −17.4 %p vs 기억 없음 −2.6 %p; 이력만 섞어도 −6.1 %p). 기억은 쓰이는데 점수를 올리지 못한다. (나) H5 지지 안 됨: CinC는 긴 맥락이 필요하고(마지막 4 s만 주면 Spikformer식 −6.1 %p) 토큰 순서는 거의 필요 없다(완전히 섞어도 −1.5 %p). Neo-mixer는 순서에 크게 기댄다(섞으면 −9.3 ~ −17.5 %p)**

**직전 commit:** `e3d4bf5ea` (이 분석의 사전 고정).

**실행:** `scripts/run_cause.sh`(tmux `flif_cause`, GPU 0–3). 30 run이 16:33:51–16:47:47에 끝났다(run당 36–173 s). 기록은 `results/flif-v1-cause-cinc/pool_runs.txt`. **점검 30/30 통과:** 기록된 test 점수·`test_probs.npz` 재현, 항등 변경 비트 일치, SSA 재구현 비트 일치, 기억 없는 신피질의 이력 섞기 비트 일치(T = N은 달라짐), 다시 만든 초기값 = decoder. 요약은 `summarize_cause.py` → `results/flif-v1-cause-cinc/summary.md`, run별 값은 `<name>/cause.json`과 `by_position.json`.

**B 측정** (90 epoch, test; 평균, seed 42 / 7 / 2026은 summary.md):

| 측정 | 기억 없는 LIF | T = N LIF | T = N f-LIF | T = N pop LIF | T = N pop f-LIF |
|---|---:|---:|---:|---:|---:|
| test 점수 (%) | 66.04 | 65.49 | 64.25 | 65.38 | 65.28 |
| 하락: 신피질을 다음 창 것으로 (%p) | 4.30 | **11.16** | 10.43 | 7.15 | 5.16 |
| 하락: 신피질을 0으로 (%p) | 2.55 | **17.42** | 15.11 | 7.26 | 9.50 |
| 하락: 이력 섞기 (%p) | 0.00 | **6.13** | 6.73 | 4.34 | 2.28 |
| 주의 출력에서 신피질 항 비중 | 0.288 | 0.419 | 0.424 | 0.454 | 0.348 |
| H1 자기 조각 되읽기 R² | 0.318 | 0.242 | 0.343 | −0.005 | 0.007 |
| H1 마지막 RR 간격 되읽기 R² (기억 탐침) | −0.013 | 0.033 | 0.045 | −0.041 | −0.026 |
| H1 이웃 토큰 출력 cosine | 0.213 | 0.408 | 0.269 | 0.450 | 0.309 |
| H1 신피질 키 유효 개수 (117 중) | 71.2 | 70.9 | 73.6 | 70.0 | 69.8 |
| H2 발화율 처음 5토큰 / 정상 | 3.05 | 2.04 | 1.82 | 0.04 | 0.55 |
| H3 신피질의 초기값 거리 | 3.06 | 3.16 | 3.17 | 1.12 | 0.57 |
| H3 기울기 비 신피질 / 자기 주의 | 1.03 | 1.77 | 1.86 | 7.89 | 5.06 |

**판정 (사전 고정 규칙):**

| 가설 | T = N LIF (주) | f-LIF | pop LIF | pop f-LIF |
|---|---|---|---|---|
| H1 토큰 뭉개짐 | **부분 지지** (자기 조각 R² −0.079 / −0.079 / −0.070 성립; 키 유효 개수 +5.9 / −1.3 / −5.0 % 불성립) | 지지 안 됨 | 부분 지지 | 부분 지지 |
| 기억 탐침 (RR 되읽기 +0.02) | 성립 (+0.044 / +0.047 / +0.045) | 성립 | 불성립 | 불성립 |
| H2 위치 흐름 | 지지 안 됨 (전제 실패, 아래) | 지지 안 됨 | 지지 안 됨 | 지지 안 됨 |
| H3 덜 배움 | 지지 안 됨 (거리 −4.9 / +8.0 / +7.1 %; 기울기 비는 오히려 +92 / +70 / +53 %) | 지지 안 됨 | 부분 지지 (거리 −63 %; 기울기 비 +486 ~ +791 %) | 부분 지지 (거리 −79 ~ −84 %) |
| H4 해마가 신피질을 안 씀 | **지지 안 됨** (다음 창 하락 T = N 11.16, 기억 없음 4.30 %p) | | | |
| H4 기억 내용 | **쓰임** (이력 섞기 −6.13 %p) | 쓰임 (−6.73) | 쓰임 (−4.34) | 쓰임 (−2.28; seed 7은 +0.10) |

**H5** (90 epoch 가중치, test 점수 %, 3 seed 평균):

| 모델 | 전체 117 | 마지막 4 | 8 | 16 (≈4.1 s) | 32 (≈8.2 s) | 64 (≈16.4 s) | 섞기 b = 1 | b = 4 | b = 16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Spikformer식 | 64.89 | 46.81 | 53.70 | 58.83 | 62.77 | 64.09 | 63.40 | 63.78 | 64.98 |
| Neo-mixer LIF | 62.37 | 45.98 | 53.93 | 59.36 | 62.94 | 61.90 | 53.12 | 58.92 | 61.89 |
| Neo-mixer f-LIF | 61.06 | 44.81 | 53.10 | 58.94 | 61.72 | 60.59 | 47.19 | 59.50 | 61.63 |
| Neo-mixer pop LIF | 63.88 | 40.99 | 49.59 | 57.06 | 59.89 | 62.67 | 46.38 | 51.56 | 61.16 |
| Neo-mixer pop f-LIF | 61.32 | 43.50 | 51.02 | 56.28 | 60.63 | 62.25 | 49.72 | 55.27 | 60.86 |

- **H5 지지 안 됨:** Spikformer식은 마지막 16토큰에서 −6.06 %p다(문턱 −2). 섞기 b = 1은 −1.49 %p로 문턱 안이다. 그러나 두 조건을 모두 요구하므로 지지 안 됨이다.
- **Neo-mixer가 순서에 더 기댐: 4/4 성립.** b = 1 하락이 LIF 9.25, f-LIF 13.87, pop LIF 17.50, pop f-LIF 11.60 %p다. Spikformer식은 1.49 %p다.

**H2 전제 실패 (판정 뒤 확인, 수치 판정에는 쓰지 않음):** H2 규칙은 "기억 없는 신피질은 위치에 따라 발화율이 일정하다"를 전제로 했다. 그런데 기억 없는 쪽도 처음 5토큰 발화율이 정상의 3.05배였다. 원인을 보려고 같은 768창의 입력 크기를 위치별로 쟀다. test 창의 76.6 %가 기록 시작점에서 시작한다. 입력 RMS는 토큰 0–7에서 1.74 / 1.43 / 1.37 / 1.30 / 1.23 / 1.16 / 1.13 / 1.13이고, 정상 구간은 0.944다. 기록 앞부분이 더 큰 것은 아마 필터의 가장자리 효과로 보인다(검증하지 않음). 즉 이 규칙으로는 H2를 가를 수 없었다. 서술로만 남긴다: T = N LIF의 앞 토큰 증폭(2.04배)은 기억 없는 쪽(3.05배)보다 작다. population LIF는 토큰 0–7에서 정상의 0.00 / 0.01 / 0.03 / 0.07 / 0.10 / 0.14 / 0.19 / 0.23배로 거의 발화하지 않는다. population f-LIF도 처음 5토큰이 0.55배이고, 두 population 모두 창 안에서 발화율이 계속 오른다(100토큰당 +24 %, +43 %). 사전 규칙으로는 "지지 안 됨"이지만, population에는 뚜렷한 데우기(warm-up) 구간이 있다.

**사전 예상과 비교:**
- H5 "지지": **틀렸다.** CinC는 4 s 맥락으로는 부족하다. 8 s(−2.1 %p), 16 s(−0.8 %p)로 갈수록 회복한다. 틀린 것은 "긴 맥락이 필요 없다"는 부분이다. "순서가 거의 필요 없다"는 부분은 맞았다(Spikformer식 b = 1 −1.49, b = 16 +0.09).
- Neo-mixer가 순서에 더 기댐: 맞았다(4/4).
- H1 LIF "지지 또는 부분 지지": 부분 지지로 맞았다. f-LIF는 지지 안 됨이다(자기 조각 R²가 기억 없는 쪽보다 높음).
- H2 "지지": 틀렸다(전제 실패로 가를 수 없음).
- H3 "반반": LIF·f-LIF는 지지 안 됨, population은 부분 지지다.
- H4 "지지 안 됨": 맞았다. "기억 내용 미사용": **틀렸다.** 이력을 섞으면 2.3–6.7 %p 떨어진다.
- 기억 탐침 "+0.02 이상": LIF·f-LIF는 맞았고 population은 틀렸다.

**읽는 법 (탐색, CinC fold 0, seed 3):**
- **(가) "기억이 안 쓰여서"가 아니다. 쓰이는데 도움이 안 된다.** T = N 쪽 해마는 신피질 항 비중이 더 크다(0.42 vs 0.29). 신피질을 빼거나 바꾸면 훨씬 크게 무너진다(0으로 −17.4 vs −2.6 %p). 신피질이 토큰을 읽은 순서(이력)까지 쓴다(−6.1 %p). 신피질은 덜 배우지도 않았다(LIF: 초기값 거리 같음, 기울기 비 1.8배). 출력에는 약 1 s의 박동 간격 정보가 조금 있다(RR R² +0.045; 자기 조각 되읽기의 지연별 R²는 기억 없음이 지연 3에서 0.02, 4에서 0인 데 비해 T = N은 지연 4에서 0.024, 5에서 0.007). 그런데 점수는 기억 없는 쪽보다 낮다(65.49 vs 66.04, 검증 점수도 70.03 vs 71.06). 지금 측정으로는 "왜 기대는데 손해인가"까지 설명하지 못한다. 토큰 고유 정보가 줄어든 것(자기 조각 R² 0.24 vs 0.32, 이웃 cosine 0.41 vs 0.21)은 LIF에서 보이지만, f-LIF는 고유 정보가 줄지 않았는데도 가장 나쁘다(64.25). 그래서 뭉개짐만으로는 설명이 안 된다.
- **population 신피질은 성격이 다르다.** 출력에서 자기 조각도 RR도 선형으로 읽히지 않는다(R² ≈ 0). 창 앞부분에서는 거의 침묵한다. 초기값에서 덜 움직였다(LIF의 0.2–0.4배). 그래도 해마는 이 출력을 쓴다(0으로 −7.3 / −9.5 %p).
- **(나) CinC는 "긴 맥락의 순서 없는 통계"를 요구하는 과제로 보인다.** Spikformer식은 순서를 거의 쓰지 않으면서 맥락이 길수록 좋아진다(32 → 117토큰 +2.1 %p). Neo-mixer는 순서에 크게 기댄다. LIF·f-LIF Neo-mixer는 32토큰(8 s)보다 117토큰에서 오히려 같거나 낮다(LIF 62.94 → 62.37, f-LIF 61.72 → 61.06). population LIF는 117토큰까지 좋아진다(59.89 → 63.88). 즉 LIF·f-LIF Neo-mixer는 8 s를 넘는 맥락을 점수로 바꾸지 못한다.
- **주의:** 평가 때 섞기는 순서에 기대는 모델에게는 본 적 없는 입력이다. 그래서 "Neo-mixer가 순서에 기댄다"는 말할 수 있지만, "과제가 순서에 보상하지 않는다"는 말할 수 없다. 그것은 순서를 섞어 다시 학습하는 진단(과제 재검토의 0단계)이 필요하다. 이어 붙이기는 k토큰 주기의 반복을 만들어 규칙적인 리듬처럼 보이게 할 수 있다. 그래서 작은 k의 하락에는 이 인공물 몫이 섞여 있을 수 있다(모든 모델에 같은 조건).

**한계:** 위 사전 고정 항목의 한계와 같다(따로 학습된 모델 비교, 기억 없는 대조는 LIF뿐, 평가 모드 BN 기울기, 단순 R-peak 검출, 이어 붙이기 반복). 여기에 H2 규칙의 전제 실패가 더해진다. 신피질 키 유효 개수는 모든 모델이 117 중 약 70으로 넓다. 이 측정으로는 "날카로운 키"의 차이를 볼 수 없었다.

**다음 후보 (사용자 결정):**
1. 순서 섞어 재학습(Spikformer식·Neo-mixer, CinC fold 0): 과제가 순서에 보상하는지 직접 본다. (나)의 마지막 고리다.
2. 순서가 정답에 필요한 과제로 옮기기(과제 재검토의 지연 단서 ECG / PPG-DaLiA): CinC가 "순서 없는 통계" 과제라면 T = N 기억의 값은 CinC에서는 드러나기 어렵다.
3. (가)를 더 파려면 "의존하는데 손해"의 기제를 따로 사전 등록한다(예: 학습 중 신피질 항을 무작위로 끄는 대조). 근거가 아직 약해 추천 순위는 1·2보다 낮다.

**commit / 태그:** 이 항목과 결과(`summary.md`, `pool_runs.txt`, run별 `cause.json`·`by_position.json`)를 commit 한다. 태그 `exp/nsmt-flif-neo-20261028-cause`(annotated, 학습 없는 분석 완료)를 만든다. `exp/nsmt-flif-neo`와 이 태그만 push 한다.

---

## 2026-10-28 17:42 KST — 사전 고정: 순서 섞어 재학습 (CinC fold 0, 90 epoch, 15 run) — CinC가 토큰 순서에 보상하는가; 점검 c48 통과, 기본 경로 재현 3/3, smoke 2/2. PPG-DaLiA는 데이터 준비 시작(설계는 사용자 확인 뒤 별도 사전 고정)

**직전 commit:** `22dec22e9` (원인 분석 결과). 태그 `exp/nsmt-flif-neo-20261028-cause` 이후 첫 항목이다.

**배경 (사용자 10-28 "1과 2를 동시에 수행하자"):** 원인 분석 뒤 다음 후보 1(순서 섞어 재학습)과 2(순서·상태가 정답에 필요한 과제)를 함께 진행한다. 2번 과제는 사용자가 **PPG-DaLiA만** 골랐다. 지연 단서 ECG와 EigenWorms는 하지 않는다. 사용자가 "PPG-DaLiA가 시계열 연구에서 자주 쓰이는 과제인가"를 물었다. 답은 다음과 같다(10-27 조사 노트 + TSER 확인). 손목 웨어러블 심박 추정에서는 표준 데이터셋이다(Reiss 외 2019; BeliefPPG UAI 2023, LoSo·MAE BPM). 긴 시계열 모델 분야(2024–)에서는 Log-NCDE(ICML 2024)의 "UEA 6종 + PPG-DaLiA" 표준 묶음에 들어 있다(LinOSS ICLR 2025, D-LinOSS, LrcSSM NeurIPS 2025, 2026 논문; 스파이킹 PMSN·SHaRe-SSM). Monash/UEA/UCR TSER archive(19종)에도 있다. 일반 시계열 분석의 주류 벤치마크(예측 ETT·Weather, 분류 UCR/UEA, 이상 탐지)에는 들지 않는다.

**목적:** 원인 분석의 H5 결과(Spikformer식은 평가 때 순서를 섞어도 −1.49 %p, Neo-mixer는 −9.3 ~ −17.5 %p)는 평가 때만 섞은 것이다. 순서에 기대는 모델에게는 처음 보는 입력이다. 그래서 "과제가 순서에 보상하는가"는 섞은 순서로 처음부터 학습해야 답할 수 있다. 이것이 (나) "Neo-mixer가 Spikformer식을 넘지 못하는 이유"의 마지막 고리다.

**조건 (15 run):** Spikformer식(`spk_ssa`)과 양방향 OR Neo-mixer 네 뉴런(`mix_lif_bidir`, `mix_flif_bidir`, `mix_pop_lif_bidir`, `mix_pop_bidir` = population f-LIF)에 `_shuf`를 붙인다. 각 3 seed(42 / 7 / 2026), CinC fold 0, 90 epoch이다. 나머지 설정은 `flif-v1-rhythm-budget-cinc`(A@90)와 같다(`run_rhythm6.sh`의 사본 `run_rhythm_shuf.sh`; population f-LIF soma 1.0, population LIF soma 0.5). 기준은 A@90의 정상 순서 run 15개(새 학습 없음)다.

**섞는 방법 (`token_order.py`):** 학습 때는 표본마다 117토큰의 무작위 순열을 쓴다. 순열은 모델 전용 생성기(seed + 1)에서 뽑는다. 그래서 초기화·dropout·데이터 순서·crop 같은 다른 난수는 정상 순서 run과 같다. 검증·시험 때는 모든 창에 같은 고정 순열 `default_rng(0).permutation(117)`을 쓴다. 이것은 원인 분석의 b = 1 섞기와 같은 순서다. 토큰(64샘플 조각, 반씩 겹침) 내용은 그대로이고 위치만 바뀐다. 따라서 0.5 s 안의 파형은 남고, 그보다 긴 순서만 사라진다. Spikformer식은 해마·신피질 입력에 같은 순열을 쓴다. NSMT(신피질 경로가 있는 모델)에서는 보조 손실 목표와 어긋나므로 이 옵션을 거부한다.

**판정 규칙 (사전 고정, `summarize_shuf.py` docstring과 같음):**
- **S1 모델마다:** d = 정상 순서 점수 − 섞어 학습한 점수(각자 자기 시험 순서), seed로 짝짓는다. "순서가 도움" = 평균 ≥ +0.5 %p이고 2/3 seed 이상 양수다. "섞어 학습이 더 좋음" = 평균 ≤ −0.5 %p이고 2/3 이상 음수다. 그 밖은 "차이 없음"이다.
- **S2 CinC가 순서에 보상하는가:** Spikformer식의 S1이 "순서가 도움"일 때만 "예"다.
- **보고:** 섞어 학습한 Neo-mixer − 섞어 학습한 Spikformer식; 회복 = 섞어 학습한 점수 − 정상 모델을 같은 고정 순서로 평가한 점수(원인 분석 `score_shuf1`).
- run이 빠지거나 값이 유한하지 않으면 "미완"이다.

**사전 예상:** Spikformer식 S1은 "차이 없음"이다(평가 때 섞어도 −1.49 %p였고, 다시 학습하면 위치 편향 없이도 회복할 것). 따라서 S2는 "아니오"다. Neo-mixer 네 뉴런은 모두 "순서가 도움"이다(1–5 %p). T = N 뉴런은 이웃 토큰을 이어 받아 특징을 만드는데, 이웃이 무작위면 상태에 잡음이 쌓인다. 회복은 Neo-mixer에서 크다(섞어 학습한 점수 ≫ 평가 때만 섞은 점수). 섞어 학습한 Neo-mixer는 섞어 학습한 Spikformer식보다 낮을 것이다.

**읽는 법 (미리 적음):**

| Spikformer식 S1 | Neo-mixer S1 | 해석 |
|---|---|---|
| 차이 없음 | 순서가 도움 | CinC는 0.5 s보다 긴 순서에 보상하지 않는다. Neo-mixer가 순서를 쓰는 것은 구조의 성질이고, CinC에서는 순서 없는 해법보다 나을 것이 없다 |
| 차이 없음 | 차이 없음 | Neo-mixer의 T = N 상태가 CinC에서 순서 정보를 보태지 않는다 |
| 순서가 도움 | — | CinC가 순서에 보상한다. 원인 분석의 "순서 없는 통계" 해석은 틀렸다 |

**코드 (기본값에서 기존 경로는 비트 단위로 그대로):** `token_order.py`(새), `model.py`(`_tokens_mc` 끝에서 섞기, `hippo_ssa`가 아니면 거부), `neo_mixer.py`(`tokens` 끝에서 섞기), `load_model.py`(`token_shuffle`, `shuffle_seed` = 학습 seed 전달), `config.py`(`--token_shuffle`, 폴더 접미사 `_tshuf`), `check_cls.py`(c48), `scripts/run_rhythm_shuf.sh`(`run_rhythm6.sh` 사본, `_shuf` 접미사 처리만 추가), `scripts/make_queue_shuf.sh`(대기열 생성), `summarize_shuf.py`.

**점검:**
- **c48 통과:** Spikformer식·Neo-mixer LIF·Neo-mixer population LIF 각각에서 확인했다. 옵션을 켜도 초기 가중치가 같고, 섞기 모듈은 켤 때만 생긴다. 평가 때 로짓은 같은 가중치의 정상 모델에 고정 순서로 섞은 토큰을 넣은 결과와 비트 단위로 같고, 섞지 않은 로짓과는 다르다. 학습 때는 표본마다 다른 순열을 쓰고(8/8), 각 행이 순열이며, 토큰 묶음이 보존되고, 두 번 부르면 달라지고, 전역 torch 난수를 쓰지 않는다. NSMT에서는 옵션을 거부하고, 폴더 접미사 `_tshuf`는 켤 때만 붙는다.
  - 처음 한 번은 Spikformer식에서 "섞으면 출력이 달라져야 한다"가 실패했다. 원인은 초기 상대 위치 편향 표가 0이라 초기 Spikformer식이 순서와 무관한 것이었다(코드 결함 아님). 점검에서 편향 표를 무작위 값으로 채우게 고친 뒤 통과했다. 결과는 `results/checks/check_cls_c48.txt`에 있다.
- **기본 경로 재현:** 코드 변경 뒤 `rhythm_cause.py --check_only`로 `spk_ssa` seed 42, `mix_pop_lif_bidir` seed 7, `spkneo_lif` seed 42가 기록된 test 점수와 `test_probs.npz`를 그대로 재현함을 확인했다(3/3).
- **smoke 2/2:** `spk_ssa_shuf`, `mix_lif_bidir_shuf`, 1 epoch, seed 42가 시험·에너지까지 끝났다. `logargs.txt`에 `token_shuffle True`가 찍혔고, 폴더는 `…_ssaT4_tshuf_f0` / `…_mix-lif-bidir-L1-a0.5_tshuf_f0`이다. 결과는 `results/smoke-rhythm-shuf-20261028/raw.txt`에 있다. 요약 스크립트는 seed가 하나뿐이라 모두 "미완"으로 처리했다(fail-closed 확인).

**실행:** `bash nsmt_flif_v1/classification/scripts/make_queue_shuf.sh` 다음 `bash scripts/gpu_pool2.sh nsmt_flif_v1/classification/scripts/queues/rhythm-shuf-20261028.txt 0,1,2,3,0,1,2,3`(tmux `flif_shuf`, GPU당 2개, 긴 run부터)을 실행한다. 예상 시간은 A@90과 같은 반나절–하루다(Neo-mixer population 계열 run당 약 4.5–7시간).

**한계:** 토큰이 반씩 겹쳐 0.5 s 안의 순서는 남는다. 시험 순서가 하나의 고정 순열이다. 정상 순서 run과 섞어 학습한 run은 따로 학습된 모델이다(같은 seed, 같은 다른 난수).

**PPG-DaLiA 준비 상황 (학습 없음):**
- UCI(`archive.ics.uci.edu/dataset/495`)에서 내려받는 중이다. 저장 위치는 `nsmt_flif_v1/classification/dataset/ppg_dalia/`(git 제외)다.
- Log-NCDE 전처리 코드 `data_dir/process_ppg.py`를 읽었다(실행하지 않음). 이 코드는 사람마다 6가지 구간 배치 중 하나를 `random.randint(0, 5)`로 고르는데 **seed를 고정하지 않는다.** LinOSS 저장소의 같은 파일도 똑같다(diff 없음). 따라서 문헌의 "같은 분할"은 코드로 재현되지 않는다. 우리 모델끼리는 seed를 고정한 한 분할로 비교하고, 문헌 수치(MSE×10⁻²)는 분할이 달라 참고로만 쓴다.
- 코드에서 확인한 사실은 다음과 같다. 입력은 ACC 3축(32 → 64 Hz 반복), BVP(64 Hz), EDA·TEMP(4 → 64 Hz 반복) 6채널이고, 사람마다 전체 기록의 최소·최대로 [−1, 1]에 맞춘다(ACC는 세 축을 함께). 라벨은 앞에 첫 값을 3개 덧붙여 토큰 k(128샘플 = 2 s)의 라벨이 "토큰 k 끝에서 끝나는 8 s 창의 평균 심박"이 되게 맞춘다. 창은 49,920샘플(780 s), 간격 4,992이고 라벨은 390개, 간격 39다.
- 모델·대조·run 수가 큰 설계라 사용자 확인 뒤 별도 항목으로 사전 고정한다.

**commit:** 이 항목과 코드·smoke 결과를 commit 하고 `exp/nsmt-flif-neo`만 push 한 뒤 섞어 학습을 시작한다.

---

## 2026-10-28 17:47 KST — PPG-DaLiA 데이터 준비 (학습 없음): Log-NCDE 전처리 재구현, seed 0 분할 창 1,020 / 106 / 106; 원 코드의 재현성 결함 두 가지(분할 seed 없음, 피험자 13 배치 4에서 입력·라벨 창 수 불일치)

**직전 commit:** `5f4e4c632` (순서 섞어 재학습 사전 고정). 섞어 학습 15 run은 17:43에 tmux `flif_shuf`에서 시작했다(GPU당 2개, 8개 동시).

**데이터:** UCI dataset 495(`ppg+dalia.zip`, 2,865,111,320 bytes, 17:44 완료)를 받았다. 안의 `data.zip`에 `PPG_FieldStudy/S1–S15/S*.pkl`(각 0.8–1.7 GB, 가슴 장치 신호 포함)이 있다. 모두 `nsmt_flif_v1/classification/dataset/ppg_dalia/`(git 제외)에 둔다.

**코드:** `nsmt_flif_v1/classification/ppg_data.py`(새)에서 Log-NCDE `data_dir/process_ppg.py`를 다시 구현했다. 원 코드는 읽기만 하고 실행하지 않았다.
- 입력은 손목 ACC ×2 반복, BVP, EDA·TEMP ×16 반복으로 64 Hz 6채널을 만든다. 피험자마다 전체 기록의 최소·최대로 [−1, 1]에 맞춘다(ACC는 세 축을 함께). 라벨은 첫 값 3개를 앞에 붙이고 [−1, 1]에 맞춘다.
- 구간 배치 6가지와 창(49,920 / 4,992, 라벨 390 / 39)은 원 코드와 같다.
- 다른 점은 하나다. 구간 배치를 `random.Random(0).randint(0, 5)`로 피험자 순서대로 뽑는다.
- pickle은 numpy 배열과 기본 자료형만 다시 만드는 제한 unpickler로 읽는다(받은 파일이 임의 코드를 실행하지 못하게).
- 결과는 `dataset/ppg_dalia/processed/logncde_seed0.npz`다. `PPGWindows`가 창을 잘라 준다.

**결과 (seed 0 분할):**
- 피험자별 배치: S1 3, S2 3, S3 0, S4 2, S5 4, S6 3, S7 3, S8 2, S9 3, S10 2, S11 4, S12 1, S13 4, S14 1, S15 2.
- 창 수: 학습 1,020, 검증 106, 시험 106. 피험자당 시험 창은 1–11개이고, S6은 기록이 짧아(336,000샘플) 검증·시험이 각 1창이다.
- 10-27 보고서의 추정치(학습 약 1,070)와 자릿수가 맞다. 입력 길이 / 128과 라벨 수는 피험자마다 같거나 0.5 차이다.

**원 코드에서 찾은 결함 (사실, 문헌 수치 해석에 영향):**
1. **분할 seed 없음** (17:42 항목): 따라서 문헌의 PPG-DaLiA 수치는 서로 다른 미지의 분할에서 나왔을 수 있다.
2. **입력·라벨 창 수 불일치:** S13이 배치 4(학습 = 뒤쪽 70 %)를 받으면 학습 입력 창은 72개, 라벨 창은 73개다. 원 코드는 입력과 라벨을 피험자별로 따로 이어 붙인다. 그래서 이런 분할에서는 뒤 피험자(S14, S15)의 학습 쌍이 창 하나(78 s)씩 어긋나고, 전체 개수도 하나 다르다. `PPGWindows`는 피험자마다 짧은 쪽에 맞춰 이를 피한다.
3. **입력·라벨 위치 차이 (프로토콜의 일부, 그대로 둠):** 구간이 기록 중간에서 시작하면 입력 시작(int(lo·샘플 수))과 라벨 시작(int(lo·라벨 수))의 반올림이 달라진다. 그래서 라벨이 입력보다 0–144샘플(0–2.25 s) 앞선 구간을 가리킨다. 이번 분할에서 관측한 최대값이 144샘플(S2 검증)이다. 기록 처음에서 시작하는 구간은 0이다.

**다음:** PPG-DaLiA 실험 설계(모델·대조·seed·run 수)를 사용자에게 확인받은 뒤 사전 고정한다.

**commit:** 이 항목과 `ppg_data.py`를 commit 하고 `exp/nsmt-flif-neo`만 push 한다.

---

## 2026-10-28 18:15 KST — 사전 고정 + 구현: PPG-DaLiA 심박 회귀 (Log-NCDE 방식, seed 0 분할, 과거만 보는 모델, 42 run) — 8초 어텐션 창 밖의 과거를 T = N 신피질 상태가 나르는가; 점검 c49 통과, 기본 경로 재현 2/2, c48 재통과, smoke 14/14

**직전 commit:** `6dac12b32` (PPG-DaLiA 데이터 준비).

**사용자 결정 (10-28):** 2번 과제는 PPG-DaLiA만 쓴다. 제가 제안한 설계(14조건 × seed 3 = 42 run)를 그대로 승인했다(다른 선택지: seed 5개 70 run, 축소 21 run).

**질문:** 실제 표준 과제에서 T = N 뉴런 상태가 세 가지보다 나은 정보를 주는가. (1) 토큰 하나만 보는 모델, (2) 최근 8초만 보는 어텐션, (3) 단순 평활. CinC에서는 어텐션이 117토큰 전체를 보았으므로 상태가 더할 정보가 없었다(B 결과, 원인 분석). 여기서는 어텐션을 8초로 제한해, 그보다 먼 과거는 신피질 상태로만 전달되게 한다. 정답이 8초 평균 심박이라, 이겨도 "긴 기억"이 아니라 "추적"까지만 주장한다(10-27 보고서의 제한을 그대로 적는다).

**입력·토큰 (`ppg_model.py`):** 창 [49,920 × 6] → 기존 모델의 다채널 조각 방식(조각 256샘플 = 4 s, 간격 128 = 2 s, 끝 패딩) → 390토큰. 토큰 t는 샘플 [128 t, 128 t + 256)이고 128 (t + 2)에서 끝난다. 라벨 k(샘플 128 (k + 1)에서 끝나는 8 s 평균 심박)는 그 시점에 끝나는 마지막 토큰 k − 1에서 읽는다. 라벨 0만 토큰 0에서 읽어 2 s를 미리 본다(390개 중 1개). 처음에는 조각 128·간격 64(780토큰)를 생각했다. 그러나 f-LIF 계열은 매 스텝 과거 이력 전체를 쌓으므로 비용이 길이의 제곱으로 는다. 780토큰에서는 population f-LIF 한 층에 약 15 GB가 들어 390토큰으로 정했다(실측: B형 population f-LIF batch 8 최대 18.8 GB, step당 3.2 s; GPU를 섞어 학습과 나눠 쓴 상태).

**모델 (모두 과거만 봄; D 384, 헤드 8, mlp 1, 블록 1, 신피질 2층, τ 2):**

| 조건 | 구성 | 역할 |
|---|---|---|
| P0 `ppg_tok` | Spikformer식(T_h 4), 어텐션 창 1토큰(자기 자신, 4 s) | 맥락 없는 바탕 |
| P1 `ppg_ssa_w8` | 창 3토큰(8 s = 라벨 창) | 주 어텐션 기준 |
| P2 `ppg_ssa_w32` / P3 `ppg_ssa_full` | 창 15토큰(32 s) / 과거 전체 | 맥락 길이, 어텐션 상한 |
| P4 `ppg_mix_<n>` | Neo-mixer, 과거 방향 T = N 스택만(양방향 없음) | 상태만으로 |
| P5 `ppg_spkneo_<n>` | P1 + T = N 신피질 키·값(B형, 같은 창), alpha 0, neo_grad 1.0 | **주 비교** |
| P6 `ppg_spkneo_lif_nomem` | P1 + 기억 없는 LIF 신피질 | P5의 대조 |
| 평활 (`ppg_smooth.py`, 학습 없음) | 각 run의 예측을 창 안에서 과거 방향으로 평활: 과거 k개 중앙값(k = 1, 3, 5, 9, 15, 25) 또는 지수 평활(a = 1, 0.5, 0.3, 0.2, 0.1, 0.05), 검증 MSE로 고름 | 평활 대조 |
| GRU `ppg_gru` | 비스파이킹 GRU 1층(은닉 384), 같은 토큰 | 순환 상태로 풀리는 과제인가 |

n = LIF, f-LIF(α 0.5), population LIF(soma 0.5), population f-LIF(soma 1.0)이다(구조 비교에 population 두 종류를 늘 넣는 규칙).

**어텐션 창 (`layers.SSA_rel_scl`):** 이 주의에는 softmax가 없다. 그래서 −∞를 더하는 기존 마스크는 쓸 수 없고, 허용 범위 밖 점수에 0을 곱한다(상대 위치 편향을 더한 뒤). 토큰 i는 j ∈ [i − W + 1, i]만 본다(W = −1이면 과거 전체). B형에서는 자기 키와 신피질 키에 같은 창을 쓴다. 옵션이 없으면 기존 경로 그대로다.

**출력:** 반복 스텝마다 0/1 토큰 스파이크에 Linear(384 → 1, bias 없음)를 적용하고 T_h 스텝에 걸쳐 평균한다. 평균한 스파이크에 Linear를 적용한 것과 값은 같지만, 입력이 0/1로 남으므로 에너지 계산기가 AC로 센다. 10-27 ETT 에너지 결함을 되풀이하지 않기 위해서다.

**학습·평가 (`train_ppg.py`):** 정규화한 라벨에 MSE 손실(창마다 390개 모두), AdamW(lr 1e-3, wd 1e-4), timm cosine(CinC와 같음), batch 8, 100 epoch, 검증 MSE가 가장 낮은 가중치로 시험한다(마지막 epoch도 보고). 지표는 시험 창 106개 × 390라벨의 MSE(문헌 단위, 표는 × 10⁻²)와 MAE, 그리고 피험자별 범위로 되돌린 BPM 오차다. 최고 가중치의 검증·시험 예측은 로컬에 저장해(`preds_*.npz`) 평활 대조에 쓴다. 로그 형식은 `train_rhythm.py`와 같다.

**판정 규칙 (사전 고정, `summarize_ppg.py` docstring과 같음):** seed로 짝지은 상대 MSE 차이 r = (A − B) / B. "좋음"은 평균 r ≤ −10 %이고 3/3 seed 모두 음수일 때, "나쁨"은 평균 ≥ +10 %이고 3/3 양수일 때, 그 밖은 "차이 없음"이다. run이 빠지거나 값이 유한하지 않으면 "미완"이다. 문턱 10 %는 10-27 보고서의 값(문헌 편차의 1–2.5배)이다.
- **V1 (주):** P5 n vs P6, 네 뉴런 각각. "좋음"이면 "상태가 8 s 창 밖 정보를 나른다"다.
- **V2:** V1이 "좋음"이고, P5 n의 MSE가 "P1 + 검증으로 고른 평활"보다 3/3 seed에서 낮아야 "평활 이상"이다.
- **V3 (보고):** P4 n vs P1, P4 n vs P3.
- **V4 (보고):** P2 vs P1, P3 vs P1, P1 vs P0(어텐션에게 맥락이 얼마나 쓸모 있나).
- **V5 (보고):** GRU vs P1.
- **뉴런 (보고):** P5·P4 안에서 f-LIF / population LIF / population f-LIF − LIF.

**사전 예상:**
- V4: P3·P2가 P1보다 좋음, P1이 P0보다 좋음. BeliefPPG에서 8 s 창 하나 → 20 s + 시간 방향 전달로 MAE가 26 % 줄었다.
- V5: GRU가 P1보다 좋음.
- V1: LIF와 f-LIF는 차이 없음, population LIF와 population f-LIF는 좋음.
- V2: population도 "아니오"(평활이 강할 것).
- V3: Neo-mixer는 P3보다 나쁨.

**점검:**
- **c49 통과.** 데이터는 창 1,020 / 106 / 106이고, 각 창이 원 배열의 해당 구간과 같다. S13 학습 창은 72개(짧은 쪽), 값은 [−1, 1] 안이다. 라벨 k → 토큰 k − 1에서 토큰 끝과 라벨 끝이 같다. 실제 창 2개(BN 고정)에서 입력 샘플 [128 j, 128 j + 128)(토큰 j − 1, j)을 바꿨을 때는 다음과 같았다.
  - 모든 모델에서 토큰 j − 1 이전의 스파이크가 바뀌지 않고, 그쪽 기울기가 정확히 0이다.
  - 창 1·3 어텐션과 기억 없는 B형은 창 밖 기울기가 정확히 0이다. 과거 전체 어텐션, 과거 방향 Neo-mixer LIF, T = N B형 LIF는 창 밖에도 기울기가 있다.
  - 출력 Linear의 입력은 0/1이고, 평균 스파이크에 적용한 값과 같으며, syops가 MAC 0으로 센다.
  - GRU는 과거만 보고 먼 토큰까지 닿는다.
  - 어텐션 모듈 단독 시험: 토큰 j를 바꾸면 주의 출력(발화 전 값)이 정확히 j … j + W − 1에서만 바뀐다(W = 1, 3, 15, 전체, 자기 키·신피질 키).
- **c49 개발 중 실패 두 번 (기록):** 처음에는 "창 안쪽까지 스파이크가 바뀐다"를 요구했다. 그러나 초기 가중치에서는 발화가 드물어 스파이크가 뒤집히지 않았고, 기울기로 바꿔도 창 안쪽 값이 10⁻⁹ 수준이라 0으로 떨어졌다. 그래서 창 안쪽 확인은 활동이 충분한 입력으로 하는 어텐션 모듈 단독 시험으로 옮겼다. 전체 모델에서는 정확한 0(인과성, 창 밖)과 기억 모델의 0이 아님만 요구한다.
- **기본 경로:** 어텐션 변경 뒤 `rhythm_cause.py --check_only`로 `spk_ssa` seed 7, `spkneo_pop_lif` seed 2026이 기록된 test 점수와 확률을 그대로 재현했다(2/2). c48도 다시 통과했다.
- **smoke 14/14:** 14조건 모두 1 epoch, 창 16개로 학습·시험·에너지·예측 저장까지 끝났다(`results/smoke-ppg-20261028/raw.txt`). 평활 스크립트는 저장된 예측의 MSE가 기록값과 같음을 확인하고 돌았다. 요약 스크립트는 seed 1개라 모두 "미완"으로 처리했다.

**실행:** `bash nsmt_flif_v1/classification/scripts/make_queue_ppg.sh`(42줄) 다음 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True bash scripts/gpu_pool2.sh nsmt_flif_v1/classification/scripts/queues/ppg-20261028.txt 0,1,2,3,0,1,2,3`(tmux `flif_ppg`)을 실행한다. 처음 8개는 GPU마다 B형 population run 하나와 Neo-mixer population run 하나가 되게 배치했다. 섞어 학습(GPU당 2개)과 함께 돈다. 예상 시간은 무거운 run이 run당 9–13시간, 전체 약 1.5일이다. 같은 GPU에 B형 population run 두 개가 겹치면 메모리가 44 GB 안팎이 된다. 메모리 부족으로 실패하면 SKIP으로 남고 판정은 "미완"이 되며, 다시 돌린다.

**한계:** 분할이 문헌과 다르다(원 코드에 seed 없음). 그래서 문헌 수치(Log-NCDE 9.56, LinOSS-IM 6.4, SHaRe-SSM 9.1, PMSN 5.17; MSE × 10⁻², 대부분 과거·미래를 모두 봄)는 참고로만 쓴다. 라벨은 입력보다 0–2.25 s 앞선 구간을 가리킨다(프로토콜 그대로). 라벨 0은 2 s를 미리 본다. GRU는 에너지를 세지 않는다. 학습 중 BN은 배치 통계를 쓰므로 학습 때만 미래 토큰의 통계가 섞인다(평가는 고정 통계, 과거만). 5회 반복이 아니라 seed 3개다.

**commit:** 이 항목, 코드(`layers.py`, `ppg_model.py`, `train_ppg.py`, `ppg_smooth.py`, `summarize_ppg.py`, `ppg_data.py`, `check_cls.py`, `scripts/run_ppg.sh`, `scripts/make_queue_ppg.sh`), c49 결과, smoke 결과를 commit 하고 `exp/nsmt-flif-neo`만 push 한 뒤 시작한다.

---

## 2026-10-28 18:20 KST — 정정: PPG-DaLiA 첫 실행 실패 (학습 시작 전) — 대기열 명령의 메모리 옵션을 이 서버 PyTorch가 지원하지 않음

**직전 commit:** `80884fdce` (PPG 사전 고정).

18:16에 시작한 첫 실행(tmux `flif_ppg`)에서 42 run이 모두 몇 초 만에 SKIP으로 끝났다. 원인은 앞 항목의 실행 명령에 넣은 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`다. 이 환경의 PyTorch는 이 옵션을 모르고, 모델을 GPU로 옮길 때 `RuntimeError: Unrecognized CachingAllocator option: expandable_segments`를 낸다. 학습은 한 번도 시작되지 않았다. smoke는 이 옵션 없이 돌렸기 때문에 이 문제를 잡지 못했다.

**조치:** 실패 기록은 지우지 않고 이름을 바꿨다: `results/flif-v1-ppg/raw_failed_launch_1816.txt`(SKIP 42줄), `log/flif-v1-ppg-pool-failed-1816.log`. 옵션 없이 같은 대기열(`make_queue_ppg.sh`로 다시 만듦, 주석의 명령도 고침)로 다시 시작한다: `bash scripts/gpu_pool2.sh nsmt_flif_v1/classification/scripts/queues/ppg-20261028.txt 0,1,2,3,0,1,2,3`(tmux `flif_ppg`). 설계·판정 규칙·코드는 바뀌지 않는다. 메모리 단편화를 줄이는 장치가 없으므로, 같은 GPU에 B형 population run 두 개가 겹치면 메모리 부족 위험이 앞 항목보다 조금 크다. 실패하면 SKIP으로 남고 다시 돌린다.

**교훈:** 실행 명령은 smoke 때와 글자 그대로 같아야 한다. 본 실행에만 붙인 환경 변수가 smoke를 우회했다.

---

## 2026-10-28 18:22 KST — 정정 2: PPG-DaLiA 두 번째 실행도 중단 — B형이 쓰지 않는 보조 목표(창 전체 DCT, 9.3 GB) 때문에 메모리 부족; `--keep_ratio 0`으로 고침(학습 결과는 소수 8자리까지 같음), 그리고 앞 항목 제목의 시각 정정

**시각 정정:** 바로 앞 항목("정정: PPG-DaLiA 첫 실행 실패")의 실제 작성 시각은 **18:18**이다. 제목에 18:20을 미리 적었다(`date`를 같은 명령에서 먼저 돌렸지만, 출력을 보기 전에 제목을 써 넣었다).

**무엇이 일어났나:** 18:18에 다시 시작한 실행에서 몇 분 안에 4개가 SKIP이 됐다(B형 population LIF seed 42·2026, B형 population f-LIF seed 7·2026). 원인은 둘이다.
1. **작업자 배치:** gpu_pool2의 작업자가 GPU에 붙는 순서가 대기열 순서와 같지 않다. 그래서 GPU 0에 B형 population run 두 개가 겹쳤다. 그 뒤 GPU 0의 작업자가 다음 무거운 run을 연달아 받았다가 함께 실패했다. 앞 항목의 "처음 8개를 GPU마다 하나씩 배치"는 실제로 지켜지지 않았다.
2. **필요 없는 큰 계산:** `myModel._tokens_mc`는 학습 모드에서 `keep_ratio > 0`이면 보조 손실 목표(저주파 성분)를 만든다. 이때 신호 전체(PPG는 50,048샘플)에 DCT 행렬을 만들어 9.33 GiB를 한 번에 잡는다(실패 메시지 `CUDA out of memory. Tried to allocate 9.33 GiB` at `model.dct_matrix`). 사전 고정 항목의 실측 18.8 GB도 대부분 이것이었다. CinC에서는 신호가 3,782샘플이라 57 MB여서 드러나지 않았다. PPG 모델(`TokenRegressor`)은 이 목표를 어디에도 쓰지 않는다(alpha 0, decoder 미사용).

**조치:**
- pool을 PID로 멈췄다(섞어 학습 8개는 그대로 돎).
- `scripts/run_ppg.sh`의 공통 옵션을 `--keep_ratio 0.15` → `--keep_ratio 0`으로 바꿨다. `keep_ratio`는 모델 코드에서 이 보조 목표에만 쓰인다(grep으로 확인).
- **확인 smoke** (`results/smoke-ppg-20261028b/raw.txt`, B형 다섯 조건, 1 epoch, 창 16개, seed 42): 시험 MSE가 바꾸기 전 smoke와 소수 8자리까지 같다(기억 없는 LIF 0.56422885, LIF 0.56469164, f-LIF 0.56452994, population LIF 0.56419125, population f-LIF 0.56452492). 최대 메모리는 1.72–4.56 GB로 줄었다(이전 실측 18.8 GB). 그래서 한 GPU에 PPG run 두 개와 섞어 학습 두 개가 겹쳐도 약 15 GB이고, 배치 순서 문제도 메모리 면에서는 사라진다.
- 실패 기록은 이름을 바꿔 남겼다: `results/flif-v1-ppg/raw_failed_launch_1818.txt`(SKIP 5줄; 같은 run이 두 번 실패한 줄 포함), `log/flif-v1-ppg-pool-failed-1818.log`.
- 설계·판정 규칙은 바뀌지 않는다. 사전 고정 항목의 "공통 옵션"에 이 한 가지만 다르다. 폴더 이름의 `keep_ratio+0.15`는 `keep_ratio+0.0`이 된다.

**다시 시작:** `bash nsmt_flif_v1/classification/scripts/make_queue_ppg.sh` 다음 `bash scripts/gpu_pool2.sh nsmt_flif_v1/classification/scripts/queues/ppg-20261028.txt 0,1,2,3,0,1,2,3`(tmux `flif_ppg`)을 실행한다. 메모리가 줄어 run당 시간도 줄 수 있다.

---

## 2026-10-29 06:19 KST — 결과: 순서 섞어 재학습 (CinC fold 0, 90 epoch, 15/15 run) — **Spikformer식은 섞은 순서로 학습해도 점수가 같다(S1 −0.06 %p, 차이 없음) → S2 "CinC가 순서에 보상하는가" 아니오. Neo-mixer 네 뉴런은 모두 "순서가 도움"(+0.71 ~ +3.74 %p; f-LIF는 문턱 근처). 섞어 학습한 Neo-mixer는 섞어 학습한 Spikformer식보다 4.60–6.17 %p 낮다(12/12 seed). 원인 분석에서 평가 때만 섞어 본 하락(9.25–17.50 %p)은 대부분 처음 보는 입력 때문이었다**

**직전 commit:** `07be57b37` (PPG 정정 2). 사전 고정은 2026-10-28 17:42 항목(commit `5f4e4c632`)이다.

**실행:**
- `tmux flif_shuf`, `scripts/gpu_pool2.sh`(GPU 0–3, GPU당 2개). 첫 8개는 10-28 17:43:29에 시작했다. 나머지 7개는 10-29 00:16:40부터 시작했다. 마지막 run이 06:15:47에 끝났다. 15/15 `DONE(rc=0)`, SKIP 0이다.
- run 시간(s): Spikformer식 1,343–1,435, Neo-mixer LIF 10,891–11,589, f-LIF 21,547–23,895, population LIF 25,112–25,144, population f-LIF 24,281–25,169. PPG 묶음과 GPU를 나눠 썼다.
- **코드 버전이 둘이다.** 첫 8개(f-LIF seed 42 / 7, population LIF 3개, population f-LIF 3개)는 `5f4e4c632`에서 시작했다. 나중 7개(f-LIF seed 2026, LIF 3개, Spikformer식 3개)는 `07be57b37`에서 시작했다. 그 사이 변경은 PPG 코드와 SSA의 과거만 보는 띠(`attn_window`, 기본 0 = 꺼짐)다. 이 변경 뒤에도 기본 경로가 기록된 run(`spk_ssa` seed 7 포함)을 그대로 재현함을 18:15 항목에서 확인했다. 섞기 코드(`token_order.py`와 호출부)는 두 버전에서 같다.
- 기록: `results/flif-v1-rhythm-shuf-cinc/{raw.txt, summary.md, pool_runs.txt}`. run 폴더(`log/flif-v1-rhythm-shuf-cinc/…`, 체크포인트와 TensorBoard)는 로컬에 둔다.
- 요약: `python summarize_shuf.py` (기본 `--suite flif-v1-rhythm-shuf-cinc`).

**점검:**
- 15개 `logargs.txt` 모두 `token_shuffle True`, `epoch 90`이다. population soma 초기값은 의도와 같다(population LIF 0.5 ×3, population f-LIF 1.0 ×3, 나머지 None ×9). 폴더 이름에 모두 `_tshuf`가 붙었다.
- 요약은 정상 순서 기준(`flif-v1-rhythm-budget-cinc`)과 평가 때 섞기(`flif-v1-cause-cinc`의 `score_shuf1`)를 seed로 짝지었다. 빠진 값은 없다(미완 0).

**결과** (test 점수 %, 검증 최고 가중치; 평균 (seed 42 / 7 / 2026); 섞어 학습한 모델은 고정 순열 `default_rng(0).permutation(117)` 하나로 검증·시험):

| 모델 | 정상 순서 | 섞어 학습 | 정상 모델을 섞어 평가 | S1 정상 − 섞어 학습 (%p) | 판정 | 회복 (%p) |
|---|---|---|---|---|---|---|
| Spikformer식 | 64.89 (65.65 / 64.98 / 64.06) | 64.96 (64.25 / 64.91 / 65.72) | 63.40 (64.25 / 64.08 / 61.88) | −0.06 (+1.40 / +0.07 / −1.66) | 차이 없음 | 1.55 (−0.01 / 0.83 / 3.83) |
| Neo-mixer LIF | 62.37 (61.36 / 62.80 / 62.96) | 59.79 (58.79 / 59.85 / 60.72) | 53.12 (53.87 / 52.96 / 52.55) | +2.59 (+2.57 / +2.95 / +2.24) | 순서가 도움 | 6.67 (4.93 / 6.89 / 8.18) |
| Neo-mixer f-LIF | 61.06 (62.56 / 61.89 / 58.72) | 60.35 (59.66 / 61.55 / 59.85) | 47.19 (49.00 / 48.38 / 44.19) | +0.71 (+2.90 / +0.35 / −1.13) | 순서가 도움 (문턱 근처) | 13.16 (10.66 / 13.17 / 15.66) |
| Neo-mixer population LIF | 63.88 (63.37 / 65.12 / 63.16) | 60.15 (59.88 / 59.53 / 61.04) | 46.38 (46.92 / 47.41 / 44.81) | +3.74 (+3.49 / +5.60 / +2.12) | 순서가 도움 | 13.77 (12.95 / 12.12 / 16.23) |
| Neo-mixer population f-LIF | 61.32 (60.89 / 61.94 / 61.13) | 58.78 (60.02 / 58.65 / 57.67) | 49.72 (50.69 / 49.57 / 48.90) | +2.53 (+0.86 / +3.29 / +3.45) | 순서가 도움 | 9.06 (9.33 / 9.08 / 8.77) |

- **S2 CinC가 순서에 보상하는가: 아니오** (Spikformer식 S1 = 차이 없음).
- Neo-mixer와 Spikformer식의 격차(%p; 정상 순서는 위 표 평균의 차, 섞어 학습은 seed별 차의 평균):

| Neo-mixer | 정상 순서: − Spikformer식 | 섞어 학습: − 섞어 학습 Spikformer식 (seed 42 / 7 / 2026) |
|---|---|---|
| LIF | −2.52 | −5.17 (−5.45 / −5.06 / −4.99) |
| f-LIF | −3.83 | −4.60 (−4.59 / −3.36 / −5.87) |
| population LIF | −1.01 | −4.81 (−4.37 / −5.38 / −4.68) |
| population f-LIF | −3.57 | −6.17 (−4.22 / −6.26 / −8.04) |

**사전 예상과 비교:**
- Spikformer식 S1 "차이 없음": 맞았다(−0.06 %p).
- S2 "아니오": 맞았다.
- Neo-mixer 네 뉴런 "순서가 도움(1–5 %p)": 판정은 4/4 맞았다. 크기는 LIF 2.59, population LIF 3.74, population f-LIF 2.53 %p로 범위 안이다. f-LIF는 0.71 %p로 범위보다 작다(seed 2026은 −1.13).
- 회복은 Neo-mixer에서 크다: 맞았다(6.67–13.77 vs Spikformer식 1.55 %p).
- 섞어 학습한 Neo-mixer가 섞어 학습한 Spikformer식보다 낮다: 맞았다(12/12 seed 음수).

**읽는 법 (탐색, CinC fold 0, seed 3):**
- 미리 적은 읽는 법 표의 첫 줄(Spikformer식 차이 없음 + Neo-mixer 순서가 도움)에 해당한다. CinC에서 0.5 s보다 긴 토큰 순서는 Spikformer식 점수에 보탬이 되지 않는다. Neo-mixer는 순서를 쓰지만, 순서를 쓰고도 순서 없는 Spikformer식보다 낮다.
- **Neo-mixer가 Spikformer식보다 낮은 이유는 순서가 아니다.** 순서를 없애면 격차가 1.01–3.83 %p에서 4.60–6.17 %p로 커진다. 순서는 Neo-mixer의 부족분 일부를 메운다. 남은 격차의 원인은 이 실험으로 알 수 없다.
- 원인 분석에서 평가 때만 섞었을 때 Neo-mixer 하락은 9.25–17.50 %p였다. 섞어 학습하면 6.67–13.77 %p가 돌아온다. 그 하락의 대부분은 처음 보는 입력 효과였고, 순서 자체의 몫은 0.71–3.74 %p다.
- 원인 분석 (나)와 합치면 다음과 같다. CinC는 긴 맥락(마지막 약 4 s만 주면 Spikformer식 −6.06 %p)의 순서 없는 통계로 대부분 풀린다. T = N 기억이 순서를 나르는 성질은 CinC에서 Spikformer식을 넘는 형태로 드러나기 어렵다. 순서·상태가 정답에 필요한 PPG-DaLiA(진행 중)로 옮긴 이유가 이것이다.

**한계와 다른 해석:**
- S2는 사전 고정대로 Spikformer식 하나로 정한다. Spikformer식이 순서를 아는 통로는 상대 위치 편향뿐이다. 그래서 "CinC에 쓸모 있는 긴 순서 정보가 없다"와 "Spikformer식이 그 정보를 쓰지 못한다"를 이 실험만으로 가를 수 없다.
- Neo-mixer의 "순서가 도움"도 두 가지로 읽힌다. 순서에 정답 정보가 있을 수 있다. 또는 T = N 뉴런이 이웃 토큰을 이어 받는 구조라서, 이웃이 무작위면 상태에 잡음이 쌓여 손해를 볼 수 있다(사전 예상의 근거). 이 실험으로는 둘을 가를 수 없다.
- seed 간 흔들림이 크다. Spikformer식 d는 seed별 +1.40 / +0.07 / −1.66 %p다. seed 3개로는 약 1.5 %p보다 작은 차이를 가를 수 없다. f-LIF의 "순서가 도움"은 문턱 근처(평균 0.71, seed 2026 −1.13)라 약하다.
- 토큰(64샘플)이 반씩 겹쳐 0.5 s 안의 순서는 남는다. 시험 순서는 고정 순열 하나다. 정상 순서 run과 섞어 학습한 run은 따로 학습된 모델이다(같은 seed, 같은 다른 난수).
- 에너지는 사전 고정 비교에 없어 보지 않았다.

**PPG-DaLiA 진행 상황 (판정 없음)과 브리핑 정정:**
- 10-29 06:17 현재 4/42 run이 끝났다(Neo-mixer population LIF·f-LIF, seed 42 / 7). 8개가 돌고 30개가 대기 중이며 SKIP은 0이다.
- **정정 (사용자 브리핑):** 10-28 20:22 브리핑에서 "PPG 8개 run 모두 검증 MSE가 epoch 3–14에서 가장 낮고 그 뒤 오른다 — 과적합 징후"라고 말했다. 틀린 해석이었다. 이 프레임워크의 cosine 스케줄(`utils.get_scheduler` → timm `create_scheduler_v2`)은 처음 20 %(PPG에서는 20 epoch) 동안 학습률을 0.00001에서 0.001까지 올리고, 학습률에 무작위 흔들림(`noise_pct` 0.67)을 섞는다. 검증 MSE가 오른 시기는 이 예열과 겹친다. 22:40 브리핑에서 바로잡았다. 그 뒤 Neo-mixer run은 예열 이후 최저값을 새로 찍었다. B형 population seed 42 / 7은 epoch 50–62에서 최저(검증 MSE 0.0959–0.1041; 진행 중 값, 판정에 쓰지 않음)다.
- 검증 MSE가 epoch마다 크게 흔들린다(예: 0.10 ↔ 0.20; 검증 창 106개). 검증 최저 시점을 고르는 데 운이 섞일 수 있다. PPG 결과 항목의 한계로 적는다.

**commit / tag:** 이 항목, `results/flif-v1-rhythm-shuf-cinc/`, smoke 요약 두 개(`results/smoke-rhythm-shuf-20261028/summary.md`, `results/smoke-ppg-20261028/summary.md`; seed가 하나뿐이라 모두 "미완"으로 처리된 것 — fail-closed 확인 기록)를 commit 한다. annotated tag `exp/nsmt-flif-neo-20261029-shuf`(완료된 학습 묶음)를 붙인다. 이 항목의 commit은 이 tag로 가리킨다. `exp/nsmt-flif-neo`와 이 tag만 push 한다. `results/flif-v1-ppg/raw.txt`는 진행 중이라 이번 commit에 넣지 않는다.

---

## 2026-10-29 11:03 KST — 사전 고정 + 구현: 모델 전체 뉴런 교체 (Neo-mixer `--neuron_scope all`) 빠른 시험 — ETTh2 horizon 96, OR 결합, 네 뉴런 × seed 3 = 12 run; 기본 경로 비트 동일, smoke 4/4

**직전 commit:** `00da151e1` (순서 섞어 재학습 결과). 구현 commit은 `397beb1fc`이고, 12 run은 이 commit에서 시작했다(10-29 11:01:21). 이 항목은 결과가 나오기 전(11:03)에 쓴다.

**배경 (사용자 10-29):** 사용자가 "뉴런을 바꾸는 설정이 모델 전체를 바꾸는가, 모듈 안에서만 바꾸는가"를 물었다. 코드를 확인해 답했다. **지금까지 모든 뉴런 비교는 신피질 모듈 안의 뉴런만 바꾼 것이다.**
- Neo-mixer는 신피질 층(CinC 양방향 4층, ETT 양방향 M = 1이면 2층)만 바뀐다. 임베딩 1층과 MLP 2층은 spikingjelly LIF(τ = 2)로 고정이다.
- B형(`--neo_neuron`)은 신피질 임베딩과 신피질 층 3층만 바뀐다. 해마 쪽 10층(임베딩, 자기 주의 q·k·v·주의 출력·출력 투영, 신피질 키·값, MLP)은 고정이다.
- 예외는 10-21–24의 soma 없는 population(`popg`, `popk`)뿐이다. 그때도 f-LIF 계열은 신피질 층에만 넣었다.

사용자 지시: "당연히 신피질 모듈뿐만 아니라 전체 아키텍처 뉴런을 바꿔야지. 그것이 SNN의 정의니까. 실험 경과 보고(`NSMT/reports/스파이킹 신경망 기억 모델 실험 경과 보고.md`)의 실험 중 빠르게 해 볼 수 있는 것을 먼저, 10분 안에 결과가 나오게."

**무엇을 먼저 하는가와 이유:**
- 보고서의 실험 가운데 run당 시간이 가장 짧은 것은 ETT다. 기존 `flif-v1-gen-ett` ETTh2 horizon 96 run이 287–817 s였다(12–33 epoch에서 조기 종료). MIT-BIH는 430–2,111 s, CinC 30 epoch는 Neo-mixer 기준 수십 분이다.
- 모델은 Neo-mixer OR 결합이다. 보고서 표 3에서 ETT 에너지 기준을 충족한 가장 낮은 에너지 형태다. 이 모델은 모든 뉴런이 토큰 축(T = N)을 시간으로 쓴다. 그래서 전체 교체가 곧바로 "모든 층이 같은 뉴런·같은 시간 축"이 된다.
- B형과 Spikformer식의 전체 교체(해마 쪽 뉴런, 반복 4스텝 축)는 SSA 모듈을 바꿔야 해서 이번 빠른 시험에서 뺀다. 나중 단계로 남긴다.

**코드 (`397beb1fc`; 기본값에서 기존 경로 비트 동일):**
- `classification/neo_mixer.py`: `NeoMixer(neuron_scope='mixer'|'all')`. `'all'`이면 신피질 층과 같은 spikeDE 뉴런(`build_neo_neuron(mixer, …)`, 같은 τ·α·해법·population τ·soma 초기값)을 임베딩(layout `DN`)과 MLP fc1·fc2(layout `ND`)에도 넣는다. OR 결합의 spikeDE 뉴런 4종만 허용하고, 나머지 결합(`lin*`, `xattn*`)과 `popg`·`pop_rec` 등은 `NotImplementedError`로 거부한다.
- `classification/load_model.py`: `neuron_scope` 전달. `classification/config.py`: `--neuron_scope {mixer, all}`, 폴더 접미사 `_nall`.
- `forecasting/scripts/run_ett_mixer.sh`: 조건 `mixall_<lif|flif|pop_lif|pop_flif>_bidir`를 추가했다(돌고 있는 pool이 쓰지 않는 스크립트임을 확인한 뒤 수정). 나머지 인자는 기존 `mix_<n>_bidir`와 같다.
- `forecasting/summarize_nall.py`(새): 아래 규칙.

**점검:**
- **기본 경로 비트 동일:** 수정 전과 후에 Neo-mixer 네 뉴런(기본 `neuron_scope`, ETTh2 크기 seq 96 / patch 8 / emb 64 / mlp 0.5 / M = 1, seed 0, 같은 입력)을 만들었다. 출력과 state_dict가 4/4 같았다. 돌고 있는 PPG pool의 다음 job도 이 파일을 import하므로 필수 점검이다.
- **`all` 구성:** 네 뉴런 모두 spikingjelly LIF가 0개 남고, spikeDE 뉴런 층이 5개(임베딩 1, 순방향·역방향 신피질 각 1, fc1, fc2)다. 종류는 각각 `LIFNeuron`, `FLIFNeuron`, `PopulationFLIF`(α = 1), `PopulationFLIF`(α = 0.5)다. 출력 스파이크는 0/1이고 임베딩까지 기울기가 흐른다. `linmx` + `all`은 거부된다.
- **초기 임베딩 발화율(무작위 입력, 참고):** LIF 0.032, f-LIF 0.034, population LIF 0.001, population f-LIF 0.003. population 계열은 첫 층이 학습 초기에 거의 침묵한다(10-21 BN 점검에서 본 현상과 같은 방향).
- **smoke 4/4** (`results/smoke-ett-nall-20261029/raw.txt`, 1 epoch, seed 42): 네 조건 모두 시험·에너지까지 끝났다. 1 epoch 시험 MSE는 LIF 0.2937, f-LIF 0.2933, population LIF 0.3269, population f-LIF 0.3150이다.
- 요약 스크립트는 smoke 묶음(seed 하나)에서 모두 "미완"으로 처리했다(fail-closed 확인).

**실행:** `cd nsmt_flif_v1/forecasting`; seed s ∈ {42, 7, 2026}와 조건 i마다 `COND=mixall_<n>_bidir SUITE=flif-v1-ett-nall bash scripts/run_ett_mixer.sh ETTh2 96 <s> <(i + s) mod 4>`(12개 동시, GPU당 3개, PPG 8개와 함께). 설정은 기존 ETTh2와 같다: patch 8, emb 64, heads 8, mlp 0.5, M = 1, lr 0.0005, 배치 64, 100 epoch, 조기 종료 patience 10, 검증 최고 가중치로 시험, seq 96, L1 손실.

**비교 대상 (새 학습 없음):** `flif-v1-gen-ett`의 같은 칸·같은 seed `mix_<n>_bidir`(신피질만 교체, commit `f0950c9a1`)와 `spk_ssa`.

**판정 규칙 (사전 고정, `summarize_nall.py` docstring과 같음):** 뉴런 n마다 seed로 짝지어 R = (MSE 전체 교체 − MSE 신피질만) / MSE 신피질만. "좋아짐" = 평균 R ≤ −1 %이고 3/3 seed 음수. "나빠짐" = 평균 R ≥ +1 %이고 3/3 양수. 그 밖은 "차이 없음". 보고만: 전체 교체 − Spikformer식(R), 에너지 비(total_fft_uJ). 빠진 값이나 유한하지 않은 값은 "미완"이다.

**사전 예상:**
- LIF: 차이 없음. 구현만 spikingjelly LIF에서 spikeDE LIF로 바뀐다(τ·문턱 같음, 기울기 근사 설정 다름).
- f-LIF: 차이 없음. 기존 ETT에서 f-LIF와 LIF가 거의 같았다(표 3, +0.25 vs +0.24 %).
- population LIF·f-LIF: 나빠짐. 첫 층이 초기에 거의 침묵하고, smoke 1 epoch MSE도 높다(0.327 / 0.315 vs 0.294).
- 에너지: LIF·f-LIF는 비슷하다. population은 뉴런 계산 몫이 늘어 커진다.

**한계:** 한 칸(ETTh2-96), seed 3개의 탐색이다. ETT 시험 세트는 여러 번 열람했다. 비교 대상은 다른 commit과 다른 GPU 부하에서 학습됐다(기본 경로 비트 동일은 확인). 같은 GPU에 PPG가 돌고 있다. 학습률·soma 초기값은 신피질만 교체한 설정을 그대로 썼다.

**다음 (결과 뒤 사용자 결정):** 다른 ETT 칸과 MIT-BIH로 넓히기; B형·Spikformer식 해마 쪽까지 전체 교체(SSA 모듈 수정); CinC.

---

## 2026-10-29 11:20 KST — 결과: 모델 전체 뉴런 교체 빠른 시험 (ETTh2 horizon 96, Neo-mixer OR, 12/12 run) — **어느 뉴런도 신피질만 바꾼 것보다 좋아지지 않았다. LIF +1.73 % 나빠짐, f-LIF +0.17 % 차이 없음, population LIF +3.94 % 나빠짐, population f-LIF +1.27 % 나빠짐(MSE, 3/3 seed). LIF가 나빠진 것은 임베딩·MLP의 LIF 구현만 바꾼 효과라서, 다른 세 뉴런의 차이에도 이 몫이 섞여 있다. 결과는 사용자가 요청한 10분 안에 나오지 못했다(요청 뒤 약 23분)**

**직전 commit:** `9049fdb7f` (이 시험의 사전 고정, 11:03, 결과 전). run은 `397beb1fc`에서 시작했다.

**실행:** 12 run을 11:01:21에 동시에 시작했다(GPU당 3개, PPG 8개와 함께). 마지막 run이 11:18:34에 끝났다. 12/12 RESULT, SKIP 0이다. run 시간은 LIF 456–500 s, f-LIF 748–782 s, population f-LIF 823–943 s, population LIF 855–1,021 s다. 같은 칸의 기존 run(287–817 s)보다 느렸다. 12개를 한꺼번에 돌렸고 PPG와 GPU를 나눠 썼기 때문이다. 조기 종료는 12–18 epoch에서 일어났다(기존 12–33).
- 기록: `forecasting/results/flif-v1-ett-nall/{raw.txt, summary.md}`. run 폴더(`forecasting/log/flif-v1-ett-nall/…`)는 로컬에 둔다.
- 요약: `python summarize_nall.py` (기본 `--suite flif-v1-ett-nall --base flif-v1-gen-ett --cells ETTh2:96`).

**점검:** 12개 모두 sha `397beb1fc`이고 폴더 이름에 `_nall`이 붙었다. 요약은 기준 run(신피질만 교체, `f0950c9a1`)과 seed로 짝지었고 빠진 값이 없다.

**결과** (test MSE, 검증 최고 가중치; 평균 (seed 42 / 7 / 2026)):

| 뉴런 | 신피질만 교체 | 모든 층 교체 | R 모든 층 − 신피질만 | 판정 | R 모든 층 − Spikformer식 | 에너지: 모든 층 / 신피질만 | 에너지: 모든 층 / Spikformer식 |
|---|---|---|---|---|---|---|---|
| LIF | 0.2913 (0.2916 / 0.2931 / 0.2891) | 0.2963 (0.2987 / 0.2949 / 0.2953) | +1.73 % (+2.41 / +0.64 / +2.13) | 나빠짐 | +2.05 % | 1.01 | 0.12 |
| f-LIF | 0.2921 (0.2900 / 0.2909 / 0.2954) | 0.2926 (0.2941 / 0.2928 / 0.2908) | +0.17 % (+1.43 / +0.65 / −1.58) | 차이 없음 | +0.77 % | 1.21 | 0.17 |
| population LIF | 0.2932 (0.2948 / 0.2922 / 0.2927) | 0.3048 (0.3069 / 0.3021 / 0.3053) | +3.94 % (+4.11 / +3.40 / +4.31) | 나빠짐 | +4.98 % | 1.55 | 0.33 |
| population f-LIF | 0.2912 (0.2898 / 0.2914 / 0.2924) | 0.2949 (0.2910 / 0.2975 / 0.2961) | +1.27 % (+0.43 / +2.11 / +1.28) | 나빠짐 | +1.57 % | 1.85 | 0.70 |

Spikformer식: MSE 0.2903 (0.2916 / 0.2903 / 0.2891), 에너지 13.78 µJ. 에너지는 total_fft_uJ다. 모든 층 교체의 뉴런 계산 몫(neuron_model_fft_uJ)은 LIF 0.56, f-LIF 1.29, population LIF 3.57, population f-LIF 8.63 µJ다.

**보고만 (사전 고정 판정 아님, 결과를 본 뒤 계산):** 모든 층 교체끼리 LIF와 비교하면(seed별 R), f-LIF −1.26 %(−1.52 / −0.74 / −1.53, 3/3 음수), population f-LIF −0.47 %(−2.57 / +0.88 / +0.29), population LIF +2.87 %(+2.77 / +2.44 / +3.41)다(전체 정밀도 값으로 계산). 모든 층이 같은 뉴런일 때, 이 한 칸에서는 f-LIF가 LIF보다 3/3 seed에서 낮았다. 결과를 보고 고른 비교라서 확증이 아니다.

**사전 예상과 비교:**
- LIF "차이 없음": **틀렸다.** +1.73 %로 나빠졌다. 바뀐 것은 임베딩·MLP 3층의 LIF 구현뿐이다(τ 2, 문턱 1은 같다). spikingjelly `MultiStepLIFNode`는 발화 뒤 막전위를 0으로 되돌린다. spikeDE `LIFNeuron`은 θ/τ만큼만 뺀다. 학습 때 쓰는 기울기 근사 함수도 다르다. 이 구현 차이만으로 MSE가 1.7 % 달라진다.
- f-LIF "차이 없음": 맞았다.
- population LIF·f-LIF "나빠짐": 맞았다(3/3).
- 에너지 "LIF·f-LIF 비슷, population 커짐": LIF 1.01배는 맞았다. f-LIF는 1.21배로 예상보다 컸다. population 1.55·1.85배는 맞았다.

**읽는 법 (탐색, 한 칸, seed 3):**
- 이 칸에서는 모든 층을 같은 뉴런으로 바꿔도 신피질만 바꾼 것보다 좋아지지 않았다. 네 뉴런 중 셋이 나빠졌고, f-LIF만 차이가 없었다.
- 모든 층 교체 결과에는 "LIF 구현 교체" 몫이 섞여 있다. LIF 결과가 보여 주듯 이 몫만 약 +1.7 %다. 그래서 "모든 층 교체가 나쁘다"와 "spikeDE 뉴런 구현이 이 층들에서 불리하다"를 아직 가를 수 없다.
- 모든 층 교체 안에서 보면 f-LIF가 LIF보다 낮다(보고만, 3/3). 분수 차수 기억이 모든 층에 있을 때 이득이 있다는 해석과 맞는다. 다만 결과를 본 뒤 고른 비교라 다음 시험에서 사전 고정으로 확인해야 한다.
- Spikformer식보다는 모두 MSE가 높다(+0.77 ~ +4.98 %). 에너지는 0.12–0.70배다. f-LIF 모든 층 교체는 이 칸에서 +0.77 %, 0.17배다. 일반화 묶음의 ETT 에너지 기준(MSE +1 % 이내, 에너지 0.5배 이하)은 16칸 평균으로 정한 것이라, 한 칸 값으로 판정하지 않는다.
- population 계열은 첫 층(임베딩)이 학습 초기에 거의 침묵한다(초기 발화율 0.001–0.003). 이것이 나빠진 원인 후보다(검증 안 함).

**시간 (사용자 요청 "10분 안에"):** 요청은 10:55, 결과는 11:18:34였다. 구현·점검·smoke·사전 고정에 약 6분, 학습에 약 17분이 걸렸다. 학습 시간을 기존 run 시간(5–7분)으로 어림했는데, 12개 동시 실행과 PPG 공유 때문에 2배 이상 늘었다. 목표를 지키지 못했다.

**한계:** 사전 고정 항목의 한계와 같다(한 칸, seed 3, 여러 번 연 시험 세트, 다른 commit의 기준 run, PPG와 GPU 공유, 학습률·soma 초기값 재조정 없음). 여기에 LIF 구현 차이가 모든 비교에 섞인다는 점이 더해진다.

**다음 후보 (사용자 결정):**
1. 구현 몫을 떼어 내는 대조: 모든 층을 spikeDE LIF로 두고 신피질만 f-LIF·population으로 바꾼 조건. 또는 spikingjelly식 0 리셋을 spikeDE 뉴런에 넣는 조건.
2. ETT 나머지 칸(ETTh1·ETTm1·ETTm2, 다른 horizon)과 MIT-BIH로 넓히기. 모든 층 f-LIF 대 모든 층 LIF는 사전 고정 비교로 넣는다.
3. B형·Spikformer식의 해마 쪽까지 전체 교체(SSA 모듈 수정, 반복 4스텝 축).

**commit / tag:** 이 항목과 `forecasting/results/flif-v1-ett-nall/{raw.txt, summary.md}`를 commit 하고 annotated tag `exp/nsmt-flif-neo-20261029-nall`(완료된 학습 묶음)을 붙인다. 이 항목의 commit은 이 tag로 가리킨다. `exp/nsmt-flif-neo`와 이 tag만 push 한다.

---

## 2026-10-29 12:08 KST — 사전 고정 + 구현: 모델 전체 뉴런 교체 묶음 (사용자 "1~3 진행") — (1) 구현 몫 대조, (2) ETT 16칸·MIT-BIH로 확장, (3) Spikformer식·B형의 해마 쪽까지 교체; 450 run; 기본 경로 비트 동일, smoke 30/30

**직전 commit:** `913b413d5` (빠른 시험 결과, tag `exp/nsmt-flif-neo-20261029-nall`).

**사용자 지시 (10-29):** 빠른 시험 보고의 다음 후보 1–3을 모두 진행한다("1~3 진행").
1. 구현 몫을 떼어 내는 대조.
2. ETT 나머지 칸과 MIT-BIH로 넓히기("모든 층 f-LIF 대 모든 층 LIF"를 사전 고정 비교로).
3. B형·Spikformer식의 해마 쪽까지 전체 교체.

사용자의 원칙(10-29): "당연히 신피질 모듈뿐만 아니라 전체 아키텍처 뉴런을 바꿔야지. 그것이 SNN의 정의니까."

**코드 (기본값에서 기존 경로 비트 동일):**
- `neo_mixer.py`: `neuron_scope`에 `'lifbase'`를 더했다. 신피질 층은 `--mixer` 뉴런, 임베딩·MLP는 spikeDE LIF다(대조: 구현 교체만). `'all'`의 동작은 그대로다.
- `layers.py`: `swap_sj_neurons(root, kind, T, …)`(새). root 아래의 spikingjelly `MultiStepLIFNode`를 모두 spikeDE 뉴런(`build_neo_neuron`, 같은 τ·α·해법·population 옵션)으로 바꾼다. 크기와 배치는 주인 모듈에서 정한다: 임베딩 `emb_lif`(embed_dim, `DN`), `SpikLinearLayer.lif`(out_dim, `ND`), `SSA_rel_scl`의 q·k·v·attn·k2·v2(dim, `ND`). 그 밖의 주인 모듈은 `NotImplementedError`다.
- `model.py`: `--neuron_all {sj_lif, lif, flif, pop_lif, pop_flif}`(기본 sj_lif). 켜면 해마 쪽(임베딩, SSA, MLP; 시간 축 = 반복 T_h = 4)을 그 뉴런으로 바꾼다. 바꾼 뒤 spikingjelly LIF가 하나라도 남으면 오류를 낸다. Spikformer식(`hippo_ssa`)과 spikeDE 신피질을 가진 B형에서만 허용한다.
- `config.py`: 두 옵션과 폴더 접미사 `_nlb`, `_na<뉴런>`. `load_model.py`: `neuron_all` 전달.
- 러너에 조건을 추가했다. 지금 도는 pool은 PPG뿐이고 `run_ppg.sh`는 건드리지 않았다.
  - `forecasting/scripts/run_ett_mixer.sh`: `mixlb_<flif|pop_lif|pop_flif>_bidir`, `spkall_<n>`.
  - `scripts/run_mitbih2.sh`: `mixall_<n>_bidir`, `mixlb_…`, `spkall_<n>`. 기준 조건과 같은 옵션에 범위 옵션만 더했다.
  - `scripts/run_rhythm_addneo.sh`: `spkneoall_<n>`, `spkneoall_<n>_nomem`, `spkall_<n>`. B형은 `spkneo_<n>` 옵션에 `--neuron_all <n>`을 더했다. 대조는 거기에 `--neo_memoryless`를 더했다. 조건 분기 출력은 따로 시험해 의도와 같음을 확인했다.
- `scripts/make_queue_nall.sh`: 대기열 생성(smoke 30, quick 21, main 429). `scripts/nall_driver.sh`: quick pool(GPU당 3개) 다음 main pool(GPU당 2개).
- `summarize_nall2.py`(새): 아래 규칙. 비교 대상이 빠지면 "미완"으로 남는 것을 확인했고, 11:20 항목의 C1 LIF(+1.73 %, 나빠짐)를 그대로 재현했다.

**점검:**
- **기본 경로 비트 동일:** 수정 전후로 같은 seed·입력에서 출력과 state_dict가 같았다. Neo-mixer 네 뉴런은 기본 범위로 4/4다. myModel은 Spikformer식, B형 LIF, B형 population f-LIF, B형 기억 없는 LIF로 4/4다(ETTh2 크기).
- **전체 교체 구성:**
  - Spikformer식: spikeDE 층 8개(임베딩, q, k, v, attn, 출력 투영, fc1, fc2), 모두 시간 길이 4.
  - B형: 해마 10개(+ k2, v2) + 신피질 2개 = 12개. 해마는 길이 4, 신피질은 길이 N.
  - 네 뉴런 × (Spikformer식, B형, B형 기억 없음) 모두 spikingjelly LIF가 0개 남았다. 모든 층이 실제로 실행되고 출력이 0/1이며 임베딩까지 기울기가 흐른다. spikingjelly 신피질 B형에 `--neuron_all`을 주면 거부된다.
- **lifbase:** 층 구성이 [LIF, 신피질, 신피질, LIF, LIF]이다(f-LIF·population LIF·population f-LIF).
- **초기 발화율(무작위 입력, Spikformer식 전체 교체):** LIF는 임베딩 0.083, q·k·v 약 0.06, 주의 출력 0.0이다. population f-LIF는 임베딩 0.026, q·k·v 약 0.01, 주의 출력 0.0이다. 주의 출력 뉴런의 초기 침묵은 spikingjelly Spikformer식에서도 본 현상이다(10-21 BN 점검, CinC 0.07 %).
- **smoke:** 30/30 RESULT, SKIP 0이다(11:51:56–12:07:15, 1 epoch, seed 42; `forecasting/results/smoke-nall-ett-20261029`, `results/smoke-nall-mitbih-20261029`, `results/smoke-nall-cinc-20261029`). 1 epoch 값은 판단 근거가 아니다.
  - **경고 하나:** CinC에서 population을 모든 층에 넣은 조건(`spkall_pop_*`, `spkneoall_pop_*`)은 1 epoch 뒤 점수가 0.250–0.273이었다. 거의 모두 Normal로 답했다(AF F1 0, Other F1 0.004–0.067). 해마 발화율(rho_hippo)은 0.006–0.018로, LIF·f-LIF 전체 교체(0.051–0.077)보다 훨씬 낮다. 신피질만 교체한 B형 smoke(10-26)는 population까지 모두 0.33–0.38이었다.
  - 원인 후보: population 가지(τ 4–32)가 해마의 반복 4스텝 안에서 충분히 충전되지 못한다. 사전 고정대로 설정을 바꾸지 않고 위험으로 적는다. 90 epoch 뒤에도 같은 상태라면, 결과는 "기억의 효과"가 아니라 "이 초기화로는 population 전체 교체가 학습되지 않음"으로 읽는다.
  - 에너지 재계산(`energy_recount_ett.py`를 `spkall_*`까지 넓힘)을 ETT smoke에 적용했다. 4개를 다시 셌고 점검을 모두 통과했다(다시 계산한 MSE = 기록, 스텝별 머리 입력 0/1, MAC = syops).

**실행 범위 (seed 42 / 7 / 2026):**

| 묶음 | 과제 | 조건 | run |
|---|---|---|---|
| quick | ETTh2 H96 | `mixlb_<flif, pop_lif, pop_flif>_bidir`, `spkall_<lif, flif, pop_lif, pop_flif>` | 21 |
| main | CinC fold 0, 90 epoch | `spkneoall_<n>`, `spkneoall_<n>_nomem`, `spkall_<n>` | 36 |
| main | MIT-BIH (30 epoch, 마지막 가중치) | `mixall_<n>_bidir`, `mixlb_<3종>`, `spkall_<n>` | 33 |
| main | ETT 16칸(ETTh1·h2·m1·m2 × H 96·192·336·720) | `mixall_<n>_bidir`(15칸), `spkall_<n>`(15칸) | 360 |

- ETTh2 H96의 `mixall`은 11:01 시험 run을 그대로 쓴다. 같은 칸의 `spkall`은 quick에 있다.
- 비교 대상(새 학습 없음): `flif-v1-gen-ett`·`flif-v1-gen-mitbih`의 `mix_<n>_bidir`·`spk_ssa`, `flif-v1-rhythm-addneo90-cinc`의 `spkneo_<n>`·`spkneo_lif_nomem`, `flif-v1-rhythm-budget-cinc`의 `spk_ssa`(90 epoch).
- 하이퍼파라미터는 각 기준 묶음과 같다. population soma 초기값도 같다(LIF 0.5, f-LIF 1.0). 해마 쪽 f-LIF의 α도 0.5다.
- 순서: quick(GPU당 3개) → main(GPU당 2개; B형 CinC 12개 → MIT-BIH → CinC 대조·Spikformer식 → ETT H96 → 192 → 336 → 720). PPG pool과 GPU를 함께 쓴다.
- 예상 GPU 시간(기존 run 시간 기준): ETT 약 115–120, CinC 약 60, MIT-BIH 약 13 GPU시간이다. 벽시계로 약 2일(PPG와 공유)이다. quick은 약 30분이다.

**판정 규칙 (사전 고정, `summarize_nall2.py` docstring과 같음; 일반화 묶음의 규칙을 그대로 씀):**
- **ETT** (시험 MSE): seed별 r = 100 (A − B) / B.
  - 칸 판정: 평균 r ≤ −1 %이고 2/3 seed 이상 r < 0이면 "좋음", 거울이면 "나쁨".
  - 전체: R = 16칸 평균 r의 평균. R ≤ −1 %이고 seed 쌍의 2/3 이상(32/48; 15칸이면 30/45)에서 r < 0이면 "좋음", 거울이면 "나쁨".
  - 기준 (2) = "좋음", 또는 R ≤ +1 %이면서 에너지 ≤ 0.5배.
  - Spikformer식 계열 에너지는 머리 에너지를 바로잡은 값(`energy_recount_ett.py`를 `spkall_*`까지 넓혀 적용)을 쓴다.
- **ETTh2 H96 quick 칸:** 11:03 규칙. 평균 r ≤ −1 %이고 3/3 seed이면 "좋음", 거울이면 "나쁨".
- **MIT-BIH**(시험 macro-F1)·**CinC**(시험 점수): 평균 A − B ≥ +0.5 %p이고 2/3 seed 이상이면 "좋음", 거울이면 "나쁨". 기준 (2) = "좋음", 또는 평균 ≥ −0.5 %p이면서 에너지 ≤ 0.5배.
- **비교:**
  - **W1** 모든 층 − 신피질만(`mixall_n` − `mix_n_bidir`).
  - **W2** Neo-mixer − Spikformer식, 둘 다 모든 층·같은 뉴런(`mixall_n` − `spkall_n`, 기준 (2)). 새 원칙에서 공정한 짝이다.
  - **W3**(보고) `spkall_n` − `spk_ssa`.
  - **W4** 분수 차수: `mixall_flif` − `mixall_lif`, `spkall_flif` − `spkall_lif`. ETT는 11:20에 결과를 보고 고른 칸(ETTh2 H96)을 뺀 15칸으로 판정한다.
  - **W5**(보고, 기준 (2)) `mixall_n` − `spk_ssa`.
  - **C1** 구현 몫: `mixlb_n` − `mix_n_bidir`. LIF는 `mixall_lif` − `mix_lif_bidir`.
  - **C2** 신피질 밖 뉴런 종류 몫: `mixall_n` − `mixlb_n`.
  - **Q3** ETTh2 H96 `spkall_n` − `spk_ssa`.
  - **CinC D1w (주):** `spkneoall_n` − `spkneoall_n_nomem`. 모든 층이 n일 때 T = N 신피질이 기억 없는 신피질보다 나은가.
  - **D2w** `spkneoall_n` − `spkall_n`.
  - **D3w**(보고) `spkneoall_n` − `spkneo_n`, `spkall_n` − `spk_ssa`, `spkneoall_n_nomem` − `spkneo_lif_nomem`.
- 빠진 값이나 유한하지 않은 값은 "미완"이다.

**사전 예상:**
- C1 (ETTh2·MIT-BIH): 세 뉴런 모두 "나쁨" 또는 "차이 없음"이다. 크기는 LIF의 +1.7 %와 비슷하다.
- C2: f-LIF "좋음"이다(11:20 보고만 값 −1.26 %). population LIF "나쁨", population f-LIF "차이 없음".
- W1 ETT: LIF "차이 없음"(R +0.5 ~ +1.5 %, 16칸에서는 구현 몫이 1 % 문턱 근처), f-LIF "차이 없음", population 둘 "나쁨". MIT-BIH: 넷 모두 "차이 없음".
- W2 ETT: 넷 모두 "차이 없음"이다. LIF·f-LIF는 에너지 ≤ 0.5배라 기준 (2)를 충족한다. MIT-BIH: "나쁨"(11토큰이라 Neo-mixer가 불리, 일반화 묶음 G5와 같은 방향).
- W3: LIF "나쁨"(구현 몫). f-LIF·population은 LIF와 비슷하다. 해마는 4스텝뿐이라 분수 차수 기억이 작용할 길이가 짧다.
- W4: Neo-mixer "차이 없음"(R −0.3 ~ −1 %), Spikformer식 "차이 없음".
- D1w (CinC): LIF·f-LIF "나쁨"(신피질만 교체한 B형에서 −0.54 ~ −1.79였음), population "차이 없음".
- D2w: "차이 없음".

**한계:**
- CinC fold 하나, seed 3개의 탐색이다. ETT 시험 세트는 여러 번 열었다.
- 비교 대상 run은 다른 commit과 다른 GPU 부하에서 학습됐다(기본 경로 비트 동일은 확인).
- 학습률·soma 초기값·BN 이득을 새 구성에 맞춰 다시 조정하지 않았다. population 첫 층의 초기 침묵 같은 초기화 문제가 결과에 섞일 수 있다.
- MIT-BIH·CinC의 Spikformer식 머리 에너지는 ETT처럼 바로잡지 않은 기존 방식 그대로다.
- **진행 중인 PPG-DaLiA(42 run)는 신피질만 교체한 설계다(P4 Neo-mixer, P5 B형).** 사용자의 새 원칙과 다르다. 이번 묶음에서는 그대로 두고 따로 보고한다.
- 막전위 차이(`linmx`)·차이 검출 뉴런(`linxor`) 결합의 전체 교체는 아직 구현하지 않았다(OR 결합만).

**commit:** 이 항목, 코드, 러너, 대기열 생성기, 드라이버, 요약 스크립트, smoke 결과를 commit·push 한 뒤 `tmux flif_nall`에서 `bash nsmt_flif_v1/classification/scripts/nall_driver.sh`를 시작한다.

---

## 2026-10-29 12:33 KST — 모델 전체 뉴런 교체 묶음 중간 결과 1/4: ETTh2 H96 빠른 묶음 (21/21 run) — **구현 교체(spikingjelly LIF → spikeDE LIF)만으로 Neo-mixer MSE가 1.0–2.3 % 나빠진다(4개 중 3개 "나쁨"). 그 위에 신피질 밖 층을 f-LIF·population f-LIF로 바꾸면 1.9 %·1.0 % 좋아진다("좋음", 3/3). population LIF는 2.9 % 나빠진다. Spikformer식 모든 층 교체는 LIF 차이 없음, f-LIF 나쁨(+1.29 %), population LIF 좋음(−1.40 %, 에너지 3배)**

**직전 commit:** `1aeffcc9a` (이 묶음의 사전 고정, 12:08).

**실행:** `nall_driver.sh`의 quick pool(GPU당 3개, PPG와 함께)에서 21 run이 12:08:39–12:30:13에 돌았다. 21/21 RESULT, SKIP 0, sha `1aeffcc9a`다. run 시간은 230–941 s, 조기 종료는 11–21 epoch다. 이어서 main pool(429 run)이 12:30:13에 시작했다.
- 에너지: `python energy_recount_ett.py --suite flif-v1-ett-nall`로 33개 중 Spikformer식 12개를 다시 셌다. 점검을 모두 통과했다(다시 계산한 MSE = 기록, 머리 입력 0/1, MAC = syops). 결과는 `forecasting/results/flif-v1-ett-nall/energy_recount.csv`다.
- 요약: `python summarize_nall2.py --energy_fix` → `results/flif-v1-nall-summary-energyfix.md`(바로잡지 않은 에너지판은 `results/flif-v1-nall-summary.md`). ETT 16칸·MIT-BIH·CinC 비교는 아직 "미완"이다.

**결과** (시험 MSE; seed별 r = 100 (A − B) / B, %; 이 칸의 사전 고정 규칙은 평균 ≤ −1 %이고 3/3이면 "좋음", 거울이면 "나쁨"):

| 비교 | A | B | r (seed 42 / 7 / 2026) | 평균 | 판정 | 에너지 A/B |
|---|---|---|---|---|---|---|
| C1 구현 몫, LIF | `mixall_lif` | `mix_lif` | +2.41 / +0.64 / +2.13 | +1.73 | 나쁨 | 1.01 |
| C1 구현 몫, f-LIF | `mixlb_flif` | `mix_flif` | +3.24 / +2.58 / +0.54 | +2.12 | 나쁨 | 1.01 |
| C1 구현 몫, population LIF | `mixlb_pop_lif` | `mix_pop_lif` | −0.60 / +1.26 / +2.47 | +1.04 | 차이 없음 | 1.00 |
| C1 구현 몫, population f-LIF | `mixlb_pop_flif` | `mix_pop_flif` | +1.59 / +2.17 / +3.15 | +2.30 | 나쁨 | 1.00 |
| C2 신피질 밖 뉴런 종류, f-LIF | `mixall_flif` | `mixlb_flif` | −1.75 / −1.87 / −2.10 | −1.91 | **좋음** | 1.21 |
| C2 신피질 밖 뉴런 종류, population LIF | `mixall_pop_lif` | `mixlb_pop_lif` | +4.74 / +2.12 / +1.80 | +2.89 | 나쁨 | 1.54 |
| C2 신피질 밖 뉴런 종류, population f-LIF | `mixall_pop_flif` | `mixlb_pop_flif` | −1.15 / −0.06 / −1.81 | −1.01 | **좋음** (문턱 근처) | 1.85 |
| Q3 Spikformer식 모든 층, LIF | `spkall_lif` | `spk_ssa` | −1.16 / +1.91 / +1.08 | +0.61 | 차이 없음 | 1.01 |
| Q3 Spikformer식 모든 층, f-LIF | `spkall_flif` | `spk_ssa` | +0.28 / +1.66 / +1.91 | +1.29 | 나쁨 | 1.02 |
| Q3 Spikformer식 모든 층, population LIF | `spkall_pop_lif` | `spk_ssa` | −2.42 / −1.24 / −0.56 | −1.40 | **좋음** | 3.05 |
| Q3 Spikformer식 모든 층, population f-LIF | `spkall_pop_flif` | `spk_ssa` | −1.10 / −0.10 / −0.13 | −0.44 | 차이 없음 | 4.73 |

(`mix*`는 모두 `_bidir`이다. 에너지는 Spikformer식 머리를 다시 센 값(total_fft_uJ)이다. ETTh2 H96 평균 에너지(µJ): Neo-mixer 신피질만 LIF 1.62 / f-LIF 1.95 / population LIF 2.93 / population f-LIF 5.19, lifbase 1.96 / 2.94 / 5.20, 모든 층 1.64 / 2.36 / 4.53 / 9.60; Spikformer식 9.30, 모든 층 9.37 / 9.51 / 28.34 / 43.96.)

**보고만 (이 칸의 W2, 판정은 16칸에서):** Neo-mixer 모든 층 − Spikformer식 모든 층(같은 뉴런)은 LIF +1.46 %, f-LIF −0.51 %(+0.59 / −0.80 / −1.31), population LIF +6.48 %, population f-LIF +2.02 %다. 에너지는 LIF 0.18배, f-LIF 0.25배, population LIF 0.16배, population f-LIF 0.22배다.

**사전 예상과 비교:**
- C1 "나쁨 또는 차이 없음, 크기 +1.7 % 근처": 맞았다. 셋은 "나쁨", population LIF는 "차이 없음"이고, 크기는 +1.04 ~ +2.30 %다.
- C2 f-LIF "좋음": 맞았다. population LIF "나쁨": 맞았다. population f-LIF "차이 없음": **틀렸다.** −1.01 %, 3/3으로 문턱을 겨우 넘어 "좋음"이다.
- W3(Q3) LIF "나쁨(구현 몫)": **틀렸다.** Spikformer식에서는 +0.61 %로 차이 없음이다. f-LIF는 "LIF와 비슷"을 예상했는데 +1.29 %로 "나쁨"이다. population LIF는 −1.40 %로 "좋음"이라 예상과 반대다.

**읽는 법 (탐색, 한 칸, seed 3):**
- 11:20 결과에서 "모든 층 교체가 신피질만 바꾼 것보다 나쁘다"로 보였던 것은 두 몫의 합이다. 하나는 구현 교체 몫(+1.0 ~ +2.3 %)이고, 다른 하나는 뉴런 종류 몫이다. 뉴런 종류 몫은 f-LIF −1.9 %, population f-LIF −1.0 %, population LIF +2.9 %다. 대략 더하면 11:20의 차이(f-LIF +0.17, population f-LIF +1.27, population LIF +3.94 %)가 나온다.
- **구현을 같게(모두 spikeDE) 놓고 보면, 신피질 밖까지 f-LIF로 바꾸는 것은 이 칸에서 이득이다.** population f-LIF도 이득이다. population LIF는 손해다.
- spikingjelly LIF와 spikeDE LIF의 차이는 발화 뒤 막전위 처리(0으로 되돌림 vs θ/τ만큼 빼기)와 기울기 근사 함수다. Neo-mixer에서는 이 차이만으로 1–2 %가 움직인다. 같은 교체가 Spikformer식에서는 +0.61 %로 차이가 없었다. 무엇이 원인인지는 이 묶음으로 가를 수 없다.
- Spikformer식은 population LIF를 모든 층에 넣으면 MSE가 낮아지지만(−1.40 %), 에너지가 3배다. 이 칸에서 Neo-mixer 모든 층 f-LIF는 Spikformer식 모든 층 f-LIF와 MSE가 비슷하고(−0.51 %) 에너지는 0.25배다(보고만).

**한계:** ETTh2 H96 한 칸, seed 3개의 탐색이다. 비교 대상 run(`mix_*`, `spk_ssa`)은 다른 commit(`f0950c9a1`)과 다른 GPU 부하에서 학습됐다(기본 경로 비트 동일은 확인). ETT 시험 세트는 여러 번 열었다. 대략 더하는 분해는 근사다.

**진행:** main pool이 12:30:13에 시작했다(CinC B형 모든 층 12개부터). 중간 결과 2(MIT-BIH), 3(CinC), 4(ETT 16칸)는 끝나는 대로 기록한다. PPG-DaLiA pool은 그대로 돌고 있다.

---

## 2026-10-29 13:35 KST — 정정: ETT 범위를 사용자 결정대로 되돌림 (ETTh2·ETTm2 × H96·H720, 4칸) — 12:08 사전 고정은 16칸으로 잘못 잡았고, 10-27 일반화 묶음도 같은 위반이었다

**사용자 지적 (10-29):** "ETT를 H96과 H720만 남기고, ETTh 둘 중 하나, ETTm 둘 중 하나 이렇게 두 개 데이터셋만 테스트하라고 내가 저번에 지시했을 텐데? 왜 자꾸 내 지시를 까먹는거지?"

**확인:** 맞다. 10-14 사용자 결정 12번이 "**ETTh2 + ETTm2**"이고, 격자는 H96·H720이다(이 문서 10-14 항목의 "사용자 결정" 줄과 "결정 14 — 통과 기준" 줄). 1차·2차·3차 실험은 이 4칸으로 했다. 그런데 나는 두 번 이 결정을 어겼다.
- 10-27 일반화 묶음(`flif-v1-gen-ett`, 432 run): ETTh1·h2·m1·m2 × H 96·192·336·720, 16칸.
- 10-29 12:08 모든 층 교체 묶음의 사전 고정: 같은 16칸(ETT 360 run).

원인: 새 묶음을 설계할 때 직전 묶음(일반화)의 격자를 그대로 복사했고, 그 과제의 사용자 결정을 다시 확인하지 않았다. 이 결정은 로그에만 있었고 내 기억 파일에는 없었다. 이제 기억 파일 `ett-scope-etth2-ettm2`에 적었다.

**조치 (지금 도는 main pool은 멈추지 않음):**
- 대기열 `scripts/queues/nall-20261029.txt`를 pool과 같은 잠금(`flock <queue>.lock`)을 잡은 채 줄였다. ETT 줄 360개 중 ETTh2·ETTm2 × H96·H720이 아닌 288개를 뺐다. 남은 ETT는 72개(ETTh2 H720, ETTm2 H96, ETTm2 H720 × 8조건 × seed 3)이고, ETTh2 H96은 이미 끝났다. 대기열은 421줄에서 133줄이 됐다. 그때 pool은 CinC B형 8개를 돌리고 있었고, ETT 줄은 아직 하나도 시작하지 않았다. 뺀 줄은 기록하지 않는다(생성기로 다시 만들 수 있음).
- `make_queue_nall.sh`의 ETT 반복을 같은 4칸으로 고쳤다. `nall_driver.sh`는 돌고 있어서 건드리지 않았다(고칠 필요도 없음).
- `summarize_nall2.py`: ETT 칸을 (ETTh2, ETTm2) × (96, 720)으로 바꿨다. 판정 문턱은 같은 규칙을 칸 수에 맞춰 적용한다.

**바뀐 판정 규칙 (12:08 항목의 ETT 부분을 대신함, 다른 부분은 그대로):**
- R = 4칸 평균 r의 평균이다. "좋음" = R ≤ −1 %이고 12쌍 중 8쌍 이상에서 r < 0, "나쁨"은 그 거울이다. 기준 (2) = "좋음", 또는 R ≤ +1 %이면서 에너지 ≤ 0.5배(4칸 평균).
- W4(분수 차수)의 확인 판정은 결과를 보고 고른 ETTh2 H96을 뺀 3칸(9쌍 중 6쌍)으로 한다.
- 칸 판정과 ETTh2 H96 quick 규칙은 그대로다. 비교 대상(`flif-v1-gen-ett`의 `mix_<n>_bidir`, `spk_ssa`)은 4칸 run이 모두 있다.
- 사전 예상은 그대로 둔다(칸 수만 줄었다).

**영향:**
- main pool은 429 run에서 141 run(이미 시작한 8개 + 대기 133개)이 됐다. 남은 예상 시간은 약 4일에서 약 1일로 줄었다. CinC B형 run이 run당 약 9시간이라, 끝나는 시점은 10-30 낮 무렵이다.
- 10-27 일반화 묶음과 `NSMT/reports/스파이킹 신경망 기억 모델 실험 경과 보고.md`의 ETT 표는 16칸 평균이다. 사용자 결정의 4칸으로 다시 계산할 수 있다(기존 run 재사용, 학습 없음). 사용자가 원하면 별도 항목으로 한다.

---

## 2026-10-29 17:16 KST — 사용자 결정 두 가지 반영 (학습 없음) — (1) **PPG-DaLiA 보류**: 지금까지 결과에 긍정적 근거가 없음(주 비교는 대조 run이 없어 판정 불가, 판정 가능한 뉴런 비교는 차이 없음); (2) **뉴런 교체 범위 정정**: 해마·신피질 두 경로 모델은 신피질만, 해마가 없는 Neo-mixer는 모든 층 → 모든 층 교체 묶음에서 B형 모든 층 교체(돌던 8개 멈춤, 16줄 보류)와 Spikformer식 모든 층 교체(60줄 보류)를 뺌

**직전 commit:** `52fb5899a` (ETT 범위 정정, 13:35).

### (1) PPG-DaLiA 보류

**사용자 결정 (10-29, 16:14 브리핑에 대한 답):** "현재까지의 PPG 결과가 긍정적이라면 원칙대로 모든 층 교체를 하고, 그렇지 않다면 PPG 실험 자체를 보류하는 것으로 하자."

**판단할 때의 상태 (17:04):** 42 run 중 13개가 끝났고(RESULT 13, SKIP 0), 8개가 돌고 있었고, 21개가 대기 중이었다. 끝난 것은 population 조건 12개(B형 P5와 Neo-mixer P4, 각 seed 3개)와 Neo-mixer f-LIF seed 42 하나다. 사전 고정 주 비교 V1(P5 대 기억 없는 대조 P6)의 대조 P6과 어텐션 기준 P0–P3, GRU는 아직 돌지 않았다.

**지금 계산할 수 있는 비교** (시험 MSE, seed로 짝지은 r = 100 (A − B) / B; 사전 고정 PPG 규칙은 평균 ≤ −10 %이고 3/3이면 "좋음"):

| 비교 | r (seed 42 / 7 / 2026) | 평균 | 규칙 적용 | 지위 |
|---|---|---|---|---|
| B형 안 population f-LIF − population LIF | −1.62 / +4.48 / −8.06 | −1.73 | 차이 없음 | 사전 고정 "뉴런 (보고)" |
| Neo-mixer 안 population f-LIF − population LIF | +7.05 / −7.56 / +24.63 | +8.04 | 차이 없음 | 사전 고정 "뉴런 (보고)" |
| B형 − Neo-mixer, population LIF | −7.40 / −19.58 / +0.59 | −8.80 | 차이 없음 | 사후, 사전 고정 아님 |
| B형 − Neo-mixer, population f-LIF | −14.89 / −9.11 / −25.80 | −16.60 | "좋음"에 해당 | 사후, 사전 고정 아님 |

- 평균 MSE: Neo-mixer population LIF 0.13098, population f-LIF 0.14008; B형 population LIF 0.11854, population f-LIF 0.11643; Neo-mixer f-LIF(seed 42) 0.12133. BPM 오차는 12.75–14.17이다.
- 창 하나당 에너지는 B형 5,697–5,808 µJ, Neo-mixer 1,112–1,180 µJ이다.
- 참고(분할이 달라 비교 불가): 문헌 MSE는 5.17–9.56 × 10⁻²(대부분 과거·미래를 모두 봄)이고, 여기 값은 11.0–14.8 × 10⁻²다.

**판단: 긍정적이지 않다 → 보류.**
- 이 과제의 질문(8초 창 밖 과거를 신피질 상태가 나르는가, V1)은 대조 P6이 없어 판정할 수 없다.
- 판정할 수 있는 뉴런 비교 두 개는 모두 차이 없음이다. 분수 차수는 이득이 없다.
- 유일하게 문턱을 넘은 "B형 − Neo-mixer, population f-LIF"(−16.60 %)는 사후 비교다. 내용도 "8초 어텐션이 있는 모델이 어텐션 없는 모델보다 낫다"이고 기억에 대해서는 말하지 않는다. 에너지도 약 5배다.
- "아직 모름"을 "긍정적"으로 읽지 않았다. 이것은 제 해석이며 사용자에게 보고한다.

**조치:**
- 17:07 대기열 21줄(`ppg_spkneo_lif_nomem`, `ppg_mix_lif`, `ppg_ssa_full`·`_w32`·`_w8`, `ppg_tok`, `ppg_gru` × seed 3)을 pool 잠금을 잡은 채 `classification/scripts/queues/ppg-20261028-held-20261029.txt`(git 제외, 로컬)로 옮기고 대기열을 비웠다.
- 17:08 막 시작한 `ppg_spkneo_lif` 3개(22–40분, epoch 4–8)를 PID로 멈췄다. `results/flif-v1-ppg/raw.txt`에 `SKIP(rc=143)` 3줄이 남았는데, 의도한 중단이다.
- 절반을 넘은 5개는 끝까지 둔다. `ppg_spkneo_flif` × 3은 epoch 74–81/100, `ppg_mix_flif` seed 7·2026은 52/100이다. 3–5시간 뒤 끝나며, 재개할 때 이 조건이 seed 3개를 갖추게 된다. 끝나면 pool 기록을 복사하고 결과를 짧게 기록한다.
- PPG의 모든 층 교체는 구현하지 않았다.

**재개하려면:** 보류한 줄을 대기열로 되돌린다. V1 판정에 필요한 최소 묶음은 P6 × 3과 P5 LIF × 3이다(이번에 멈춘 run, run당 약 13시간). V2에는 P1 × 3과 평활 대조를 더한다. 아래 (2)의 정정에 따르면 B형(P5·P6)은 지금 설계(신피질만 교체)가 맞고, Neo-mixer(P4)는 모든 층 교체로 다시 돌려야 한다.

### (2) 뉴런 교체 범위 정정

**사용자 정정 (10-29 17:1x):** "내가 잘못 지시했어. 만약 hippo와 neo가 분리된 이중 병렬 모델이면, neo만 뉴런 모델을 바꾸는 것이 원래 목적이었어. 하지만 hippo가 없어지고 neo-mixer가 있는 모델이면, 전체 뉴런을 교체하는 것이 맞아."
- 10:55 지시("전체 아키텍처 뉴런을 바꿔야지")를 저는 B형에도 적용했다(12:08 사전 고정의 (3), `--neuron_all`).
- 정정된 규칙은 다음과 같다. 두 경로 모델(B형, NSMT)은 신피질 뉴런만 바꾼다. 이것은 기존 `spkneo_<n>` run(`flif-v1-rhythm-addneo90-cinc`)과 같다. Neo-mixer는 모든 층을 바꾼다(`--neuron_scope all`).

**사용자 결정 (17:14, 질문 두 개):**
1. 돌고 있던 B형 모든 층 교체 8개는 "지금 멈춤".
2. Spikformer식 모든 층 교체는 "빼기, 기존 LIF 기준선만". 비교 모델은 원래 뉴런(spikingjelly LIF)을 쓴다.

**조치 (모두 pool 잠금을 잡은 채, 돌고 있는 스크립트는 수정하지 않음):**
- 17:13 아직 시작하지 않은 B형 줄 16개(`spkneoall_flif` seed 2026, `spkneoall_lif` × 3, `spkneoall_<n>_nomem` × 12)를 `scripts/queues/nall-20261029-held-bform-20261029.txt`로 옮겼다.
- 17:14 Spikformer식 줄 60개(`spkall_<n>`: MIT-BIH 12, CinC 12, ETT 36)를 `scripts/queues/nall-20261029-held-spkall-20261029.txt`로 옮겼다.
- 17:15 돌던 B형 8개를 PID로 멈췄다. `spkneoall_pop_flif` × 3, `spkneoall_pop_lif` × 3, `spkneoall_flif` seed 42·7이고, 4시간 44분 학습해 epoch 34–44/90이었다. `results/flif-v1-rhythm-nall-cinc/raw.txt`에 `SKIP(rc=143)` 8줄이 남았는데, 의도한 중단이다.
  - 멈추기 전 최고 검증 점수는 f-LIF 0.678 / 0.680, population f-LIF 0.680 / 0.709 / 0.711, population LIF 0.679 / 0.699 / 0.703이었다.
  - population 계열은 처음 6–9 epoch 동안 0.249(모두 '정상'으로 찍는 값)에 머물다 7–10 epoch에 빠져나왔다.
  - 이 값들은 판정에 쓰지 않는다.
- 비워진 8칸은 17:14:58부터 MIT-BIH run을 받았다. 남은 본 묶음은 57 run이다. MIT-BIH 21개(`mixall_<n>_bidir` × 4, `mixlb_<flif|pop_lif|pop_flif>_bidir` × 3; 8개 진행 중)와 ETT 36개(`mixall_<n>_bidir`, ETTh2 H720·ETTm2 H96·ETTm2 H720)다.
- `scripts/make_queue_nall.sh`: 본 대기열에서 `spkneoall_*`와 `spkall_*`를 뺐다(smoke·quick은 실행된 그대로 둠). 출력 위치만 바꾼 복사본으로 돌려, 생성된 57줄이 진행 중 8개 + 대기 49개와 같음을 확인했다.
- `summarize_nall2.py`: W2, W3, Spikformer식 W4 줄, CinC D1w–D3w를 뺐다. CinC 절에는 뺀 이유를 적는다.
  - W2(Neo-mixer 모든 층 대 Spikformer식 모든 층)가 없어졌으므로, W5(Neo-mixer 모든 층 대 spikingjelly LIF Spikformer식, 기준 (2))가 기준선 비교가 된다. 규칙은 같고, W2가 있을 때는 "보고"였다.
  - 끝난 ETTh2 H96 값(C1, C2, Q3)은 다시 돌려도 같다. Q3는 보고로 남긴다.
- 기억 파일을 정정된 규칙으로 고쳤다.

**남은 묶음의 판정 항목:** W1(모든 층 대 신피질만), W4(Neo-mixer 모든 층 f-LIF 대 LIF, ETT는 ETTh2 H96을 뺀 3칸), W5(대 Spikformer식, 기준 (2)), C1·C2(MIT-BIH; ETTh2 H96은 끝남). ETT는 4칸(ETTh2·ETTm2 × H96·H720)이다.

**끝나는 시점 (어림):** MIT-BIH 21개와 ETT 36개를 8칸에서 돌리면 오늘 22시–자정 무렵이다. PPG 5개와 다른 세션의 smoke가 같은 GPU를 쓴다.

**한계:** 멈춘 run 11개(PPG 3, CinC 8)의 계산은 버려졌다. PPG 판단은 사후 비교와 뉴런 비교에 기댄 것이고, 주 질문은 판정되지 않은 채 보류됐다.

**commit:** 이 항목, `make_queue_nall.sh`, `summarize_nall2.py`, 다시 만든 `results/flif-v1-nall-summary[-energyfix].md`를 아래 ETT 재계산 항목과 함께 commit 하고 `exp/nsmt-flif-neo`만 push 한다.

---

## 2026-10-29 17:17 KST — 다시 계산 (학습 없음): 일반화 묶음 ETT를 사용자 지정 4칸(ETTh2·ETTm2 × H96·H720)으로, 실험 경과 보고서의 ETT 표 고침 — **결론은 16칸과 같다: 막전위 차이 Neo-mixer LIF는 Spikformer식과 차이 없음(R +0.58 %, 에너지 1.14배, 기준 (2) 미충족); OR LIF·f-LIF·population LIF는 기준 (2) 충족(R +0.22 / +0.28 / +0.47 %, 0.20 / 0.25 / 0.39배)**

**직전 commit:** `52fb5899a`. 같은 시각의 PPG 보류·뉴런 교체 범위 항목과 함께 commit 한다.

**사용자 지시 (10-29):** "ETT 표와 보고서 표를 다시 작성해." 13:35 정정 항목에서, 10-27 일반화 묶음의 ETT 표(10-28 12:29 항목)와 보고서 표가 사용자 결정 12(10-14: ETTh2 + ETTm2, H96·H720) 밖의 16칸 평균이라고 적었다. 그 표들을 지시 범위로 다시 계산한다.

**방법:** 같은 run(`forecasting/results/flif-v1-gen-ett/raw.txt`, 432개 중 4칸 108개)에 사전 고정 규칙을 그대로 쓰고 칸만 4개로 줄였다. 전체 "좋음/나쁨"은 R(4칸 평균) ≤ −1 % / ≥ +1 %이면서 seed 쌍 12개 중 8개 이상(2/3)이다. 기준 (2)는 "좋음", 또는 R ≤ +1 %이면서 에너지 ≤ 0.5배다. 에너지는 10-28에 바로잡은 값이다(Spikformer식 head를 스파이크 덧셈으로 다시 셈). 사전 고정에 없던 사후 재계산이며, 16칸 결과는 10-28 항목과 `summary.md`·`summary_energyfix.md`에 그대로 남는다.

**코드:** `classification/summarize_gen.py --cells4`를 추가했다. 출력은 `summary4.md`·`summary4_energyfix.md`이고, 필요한 seed 쌍 수는 칸 수에서 계산한다(16칸 32/48, 4칸 8/12). 옵션 없이 돌린 `summary.md`·`summary_energyfix.md`는 수정 전과 바이트 단위로 같다(`cmp`).

**결과** (시험 MSE; 에너지는 바로잡은 값; 괄호는 10-28 16칸 값):

| 비교 | 칸 좋음 / 없음 / 나쁨 | R | A < B seed 쌍 | 판정 | 에너지 A/B | 기준 (2) |
|---|---|---:|---:|---|---:|---|
| **G1** 막전위 차이 LIF − Spikformer식 | 0 / 3 / 1 | **+0.58** (+0.34) | 3/12 | 차이 없음 | **1.14** (1.03) | 미충족 (미충족) |
| G2 막전위 차이 f-LIF − Spikformer식 | 0 / 4 / 0 | +0.32 (+0.51) | 4/12 | 차이 없음 | 1.19 (1.09) | 미충족 |
| G2 막전위 차이 population LIF − Spikformer식 | 0 / 1 / 3 | +1.40 (+1.59) | 2/12 | **나쁨** (나쁨) | 1.32 (1.25) | 미충족 |
| G2 막전위 차이 population f-LIF − Spikformer식 | 0 / 4 / 0 | +0.41 (+0.74) | 5/12 | 차이 없음 | 1.64 (1.62) | 미충족 |
| G3 막전위 차이 − OR, LIF / f-LIF / population LIF / population f-LIF | 0 / 3 / 1, 0 / 4 / 0, 0 / 3 / 1, 0 / 4 / 0 | +0.36 / +0.05 / +0.93 / +0.45 | 4, 4, 2, 3 /12 | 모두 차이 없음 | 5.72 / 4.88 / 3.53 / 2.42 | |
| **G4** OR population LIF − Spikformer식 | 0 / 3 / 1 | **+0.47** (+0.90) | 4/12 | 차이 없음 | **0.39** (0.43) | **충족** (충족) |
| G5(보고) OR LIF − Spikformer식 | 0 / 4 / 0 | +0.22 (+0.24) | 4/12 | 차이 없음 | 0.20 (0.22) | 충족 |
| G5(보고) OR f-LIF − Spikformer식 | 0 / 4 / 0 | +0.28 (+0.25) | 5/12 | 차이 없음 | 0.25 (0.27) | 충족 |
| G5(보고) OR population f-LIF − Spikformer식 | 0 / 4 / 0 | −0.04 (+0.35) | 6/12 | 차이 없음 | 0.71 (0.81) | 미충족 |

- 사전 고정 에너지 계산(바로잡기 전)으로는 G1 0.54배(미충족), G4 0.19배(충족)이다(`summary4.md`).
- 4칸 평균 시험 MSE: Spikformer식 0.3234. 막전위 차이 LIF / f-LIF / population LIF / population f-LIF는 0.3248 / 0.3241 / 0.3279 / 0.3245, OR은 0.3237 / 0.3240 / 0.3247 / 0.3230이다.
- 4칸 평균 에너지(µJ, 창 하나): Spikformer식 10.46. 막전위 차이 11.87 / 12.35 / 13.82 / 17.19, OR 2.13 / 2.62 / 4.11 / 7.48이다.

**읽는 법 (탐색, seed 3):**
- 판정과 기준 (2)의 충족 여부는 16칸과 모두 같다.
- 크기는 조금 달라졌다. G1이 +0.34 → +0.58 %, 에너지 1.03 → 1.14배로 약간 불리해졌다. G4는 R +0.90 → +0.47 %, "나쁨" 칸이 16칸 중 10개에서 4칸 중 1개로 줄었다.
- 칸이 4개라 칸 하나가 평균을 크게 움직인다. ETTh2 H96에서 막전위 차이 LIF·population LIF와 OR population LIF가 "나쁨"이다(막전위 차이 population LIF는 ETTh2 H720·ETTm2 H96에서도 "나쁨").

**보고서 고침 (`NSMT/reports/스파이킹 신경망 기억 모델 실험 경과 보고.md`):** 이 파일은 git에 없다(사용자 파일, 10-29 11:00 작성). 원본은 `/tmp/claude-1001/-home-yschoi-CLS-spiking-transformer-Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning-NSMT/29521dc8-0b33-46a4-a392-cfde9e653c36/scratchpad/report_before_ett4_20261029.md`에 복사해 두었다.
- 머리말: "ETT는 지정 범위(ETTh2·ETTm2 × horizon 96·720)만 씁니다(10월 29일 다시 계산)"를 더했다.
- 표 3: 4칸 MSE(칸별 열), 평균, R, 에너지, 기준으로 바꿨다. 막전위 차이와 OR의 네 뉴런을 모두 넣었다(population 두 종류를 늘 넣는 규칙). 표 아래에 계산 방법과 출처를 적었다.
- 1절 Energy 줄은 "0.22–0.43배, MSE +1 % 이내" → "OR(LIF·f-LIF·population LIF) 0.20–0.39배, MSE +0.22 ~ +0.47 %"로, 4.1절 기준 (2) 줄은 "0.22–0.43배" → "0.20–0.39배"로, 4.2절 Task 줄은 "ETT 4 × 4" → "ETT 2 × 2 (ETTh2·ETTm2 × horizon 96·720)"로 고쳤다.
- 표 4(다른 작업 f_lif_pop_v3의 look-back 336 → H96 계열, `exp/f-lif-pop-v3` PROJECT_LOG 10-23 21:19 "2Z 결과")는 ETTh2 열만 남기고 ETTh1 열을 뺐다. 이 계열에는 ETTm2와 H720이 없다.
  - 같은 구조의 "state 유지" 행(0.4097 / 0.3106)을 더했다.
  - 원래 표는 기존 구조(2T)와 개편 구조(reset)만 보여 주었는데, 2.2절의 −2.53 %·−12.88 %는 개편 구조 안의 state 유지 대 reset 비교(Z1)라서 표에서 확인할 수 없었다.
- 2.2절 예측 줄: "ETT, 4개 setting −2.53 ~ −12.88 %" → "ETTh2 H96, window norm. on −2.53 %, off −12.88 %, 둘 다 8/8". 1절 Memory 줄의 "2.5–12.9 %"는 ETTh2 두 값과 같아 그대로 둔다.
- 4.1절 f-LIF 줄: "forecasting validation에서만 −2.6 ~ −3.7 %" → "forecasting validation(ETTh2 horizon 96)에서만 −3.7 %". 출처는 같은 PROJECT_LOG 2P 재평가로, ETTh1 −2.62 %, ETTh2 −3.71 %이다.
- PPG 절(1절 진행 중, 2.4, 4.3)은 이번 지시 범위가 아니라 고치지 않았다. 위 항목의 보류 결정 때문에 지금은 낡은 내용이다.

**한계:** 사후 재계산이다. ETT 시험 세트는 여러 번 열었다. seed 3개, 칸 4개다.

**commit:** 이 항목, `summarize_gen.py`, `forecasting/results/flif-v1-gen-ett/summary4.md`·`summary4_energyfix.md`를 commit 하고 `exp/nsmt-flif-neo`만 push 한다. 보고서 파일은 git에 없으므로 commit 하지 않는다(사용자에게 물음).

---

## 2026-10-29 18:58 KST — 모델 전체 뉴런 교체 묶음 중간 결과 2/3: MIT-BIH 21/21 run (CinC가 빠져 4단계 → 3단계) — **Neo-mixer는 모든 층을 바꿔도 Spikformer식보다 나쁘다(네 뉴런 모두 −1.10 ~ −3.39 %p, 기준 (2) 미충족). population 두 종류는 모든 층 교체가 신피질만 바꾼 것보다 나쁘다(−2.44 / −1.49 %p). LIF·f-LIF는 차이 없음. 구현 교체 몫은 −0.44 ~ −0.74 %p, 신피질 밖을 f-LIF로 바꾸는 몫은 +0.73 %p("좋음")로 ETTh2 H96과 같은 방향**

**직전 commit:** `91160fe42` (PPG 보류·뉴런 교체 범위 정정·ETT 4칸 재계산, 17:16–17:17).

**실행:** 본 pool에서 MIT-BIH 21 run(`mixall_<n>_bidir` × 4, `mixlb_<flif|pop_lif|pop_flif>_bidir` × 3, seed 42 / 7 / 2026)이 17:14:58–18:56:14에 돌았다. 21/21 RESULT, SKIP 0, pool 기록 21개 모두 rc = 0이다. run 시간은 1,155–2,952 s다. GPU는 PPG 5개, 다른 대화(f_lif_pop_v3)의 CinC 8개와 함께 썼다.
- sha: 8개는 `52fb5899a`, 13개는 `91160fe42`이다. 두 commit 사이에 `nsmt_flif_v1/`에서 바뀐 것은 대기열 생성기, 요약 스크립트 두 개, 요약 결과 파일뿐이다. 학습 코드는 같다.
- 산출물: `classification/results/flif-v1-mitbih-nall/{raw.txt, pool_runs.txt}`. 실행 폴더는 로컬에 둔다.
- 요약: `python summarize_nall2.py --energy_fix` → `results/flif-v1-nall-summary-energyfix.md`(바로잡지 않은 판은 `flif-v1-nall-summary.md`). MIT-BIH Spikformer식 head 에너지는 사전 고정대로 기존 방식이다(10-28 확인: 9.49 µJ 중 0.035 µJ).
- 비교 대상: `flif-v1-gen-mitbih`의 `mix_<n>_bidir`(신피질만 교체)와 `spk_ssa`(10-27, `583e842f3`–`f0950c9a1`).

**결과** (시험 macro-F1 %, 마지막 epoch 가중치; seed별 A − B %p; 규칙은 평균 ≥ +0.5 %p이고 2/3 seed 이상이면 "좋음", 거울이면 "나쁨"):

| 비교 | A − B (seed 42 / 7 / 2026) | 평균 | 판정 | 에너지 A/B | 기준 (2) |
|---|---|---:|---|---:|---|
| **W5** 모든 층 LIF − Spikformer식 | −1.71 / −1.60 / −1.26 | −1.52 | **나쁨** | 0.23 | 미충족 |
| **W5** 모든 층 f-LIF − Spikformer식 | −1.21 / −1.26 / −0.84 | −1.10 | **나쁨** | 0.25 | 미충족 |
| **W5** 모든 층 population LIF − Spikformer식 | −3.48 / −3.33 / −3.34 | −3.39 | **나쁨** | 0.39 | 미충족 |
| **W5** 모든 층 population f-LIF − Spikformer식 | −2.47 / −2.99 / −2.11 | −2.52 | **나쁨** | 0.64 | 미충족 |
| W1 모든 층 − 신피질만, LIF | −0.36 / −0.58 / −0.39 | −0.44 | 차이 없음 | 1.03 | |
| W1 모든 층 − 신피질만, f-LIF | −0.11 / +0.08 / −0.00 | −0.01 | 차이 없음 | 1.06 | |
| W1 모든 층 − 신피질만, population LIF | −2.47 / −2.52 / −2.31 | −2.44 | **나쁨** | 1.24 | |
| W1 모든 층 − 신피질만, population f-LIF | −1.63 / −1.44 / −1.40 | −1.49 | **나쁨** | 1.39 | |
| W4 모든 층 f-LIF − 모든 층 LIF | +0.50 / +0.34 / +0.42 | +0.42 | 차이 없음 | 1.07 | |
| C1 구현 몫, LIF (= W1 LIF) | −0.36 / −0.58 / −0.39 | −0.44 | 차이 없음 | 1.03 | |
| C1 구현 몫, f-LIF | −1.26 / −0.14 / −0.83 | −0.74 | 나쁨 | 1.03 | |
| C1 구현 몫, population LIF | −0.73 / −0.40 / −0.20 | −0.44 | 차이 없음 | 0.99 | |
| C1 구현 몫, population f-LIF | −1.03 / +0.08 / −0.67 | −0.54 | 나쁨 | 1.00 | |
| C2 신피질 밖 뉴런 종류, f-LIF | +1.15 / +0.22 / +0.83 | +0.73 | **좋음** | 1.02 | |
| C2 신피질 밖 뉴런 종류, population LIF | −1.75 / −2.12 / −2.12 | −1.99 | 나쁨 | 1.25 | |
| C2 신피질 밖 뉴런 종류, population f-LIF | −0.59 / −1.52 / −0.73 | −0.95 | 나쁨 | 1.39 | |

평균 macro-F1(%)과 에너지(µJ, 샘플 하나):

| 뉴런 | 신피질만 (10-27) | spikeDE LIF 바탕 (`mixlb`) | 모든 층 (`mixall`) | 에너지: 모든 층 |
|---|---:|---:|---:|---:|
| LIF | 91.14 | (= 모든 층) | 90.70 | 2.21 |
| f-LIF | 91.13 | 90.39 | 91.12 | 2.37 |
| population LIF | 91.27 | 90.83 | 88.84 | 3.71 |
| population f-LIF | 91.19 | 90.64 | 89.70 | 6.10 |

Spikformer식은 92.22 %, 9.55 µJ다.

**사전 예상과 비교 (12:08):**
- C1 "나쁨 또는 차이 없음": 맞았다(나쁨 2, 차이 없음 2). 크기는 −0.44 ~ −0.74 %p다.
- C2 f-LIF "좋음"과 population LIF "나쁨"은 맞았다. population f-LIF "차이 없음"은 **틀렸다**(−0.95, 나쁨). ETTh2 H96에서는 population f-LIF가 "좋음"이었다.
- W1 MIT-BIH "넷 모두 차이 없음": LIF·f-LIF는 맞았다. population 둘은 **틀렸다**(나쁨).
- W4 "차이 없음": 맞았다. 다만 3/3 seed가 f-LIF 쪽이고 +0.42 %p로 문턱 아래다.
- W2는 빠졌다. W2에 적었던 "MIT-BIH는 나쁨(11토큰이라 Neo-mixer가 불리)"과 같은 방향으로 W5가 넷 모두 "나쁨"이다.

**읽는 법 (탐색, seed 3):**
- **MIT-BIH에서 Neo-mixer는 어떤 뉴런 구성으로도 Spikformer식에 못 미친다.** 가장 가까운 것은 모든 층 f-LIF(−1.10 %p, 0.25배 에너지)이고, 신피질만 바꾼 LIF(−1.08 %p, 일반화 묶음 G5)와 비슷하다.
- **population을 모든 층에 넣으면 분명히 나빠진다**(신피질만 대비 −2.44 / −1.49 %p, 3/3). ETTh2 H96에서도 population LIF는 나빴다(+2.89 % MSE). 원인 후보는 임베딩 층의 초기 침묵이다(11:03 점검에서 초기 발화율 0.001–0.003). 확인은 하지 않았다.
- **두 몫의 분해는 ETTh2 H96과 대체로 같다.**
  - 구현 교체(spikingjelly → spikeDE LIF)는 손해이고, 그 위에 신피질 밖까지 f-LIF로 바꾸면 손해를 되찾는다. 그래서 f-LIF 모든 층은 신피질만과 같다(−0.01 %p).
  - LIF는 구현 손해만 남는다(−0.44 %p).
  - 다른 점: population f-LIF는 ETTh2 H96에서 신피질 밖 교체가 이득(−1.01 % MSE)이었지만, MIT-BIH에서는 손해(−0.95 %p)다.
- 모든 층이 같은 뉴런일 때 f-LIF가 LIF보다 높은 방향(+0.42 %p, 3/3)은 ETTh2 H96(MSE −1.26 %, 3/3, 사후)과 같다. 두 과제 모두 문턱 아래이거나 사후라 확증이 아니다. ETT 3칸 판정(W4)이 남았다.

**한계:** seed 3, MIT-BIH는 11토큰이다. 비교 대상은 다른 날·다른 GPU 부하에서 학습됐다. 학습률·soma 초기값은 신피질만 교체한 설정을 그대로 썼다. population 모든 층의 침묵 원인은 확인하지 않았다.

**진행:** 남은 본 묶음은 ETT 36 run(`mixall_<n>_bidir`; ETTh2 H720, ETTm2 H96, ETTm2 H720)이고, 18:56부터 돌고 있다. 끝나면 결과 3/3(마지막)을 기록하고 tag를 붙인다. PPG 5개는 자정 무렵 끝날 것으로 어림한다.

**commit:** 이 항목, `results/flif-v1-mitbih-nall/{raw.txt, pool_runs.txt}`, 다시 만든 `results/flif-v1-nall-summary[-energyfix].md`를 commit 하고 `exp/nsmt-flif-neo`만 push 한다.

---

## 2026-10-29 20:34 KST — 사전 고정 + 구현: 두 경로 묶음 — [NSMT 해마만 T=4]를 다시 비교에 넣음(B형과 나란히, CinC·MIT-BIH·ETT 4칸, B형 설정, 165 run); 기존 경로 비트 동일, 점검 c46·c50 통과, smoke 25/25

**직전 commit:** `651077a19` (모든 층 교체 묶음 중간 결과 2/3, MIT-BIH).

**경위 (사용자 10-29):**
- 사용자가 "[NSMT 해마만 T=4] 모델에 대한 실험은 언제부터 소멸된 거야?"라고 물었다. 기록을 확인해 답했다.
  - 이 모델(`nsmt_lif_t4`, `nsmt_pop_t4`; 해마는 각 패치를 4번 반복하고, 주의의 키·값을 T = N 신피질 토큰으로 **바꿔 넣음**)은 10-21에 설계해 10-22–23에 돌렸다.
  - 10-23–25에는 다른 세션(nsmt-4f)이 스트림 변형을 돌렸고, 마지막 학습은 10-25 11:53에 끝났다.
  - 10-26에 제가 B형(Spikformer식 + 신피질 **덧붙임**)을 제안해 승인받은 뒤로, 이 모델은 결정 없이 빠졌다. 그만 돌린다는 결정을 묻지도 기록하지도 않은 것은 제 잘못이다.
- 사용자 지시: "이 모델을 다시 비교에 넣자."
- 질문 두 개에 대한 사용자 답:
  - 과제는 **CinC + MIT-BIH + ETT 4칸**이다.
  - 설정은 **B형과 같게**(보조 손실 없음, 신피질 과제 기울기 100 %)이고, CinC는 90 epoch이다.
- 뉴런 규칙(사용자 10-29 17:1x): 두 경로 모델은 신피질 뉴런만 바꾼다. 그래서 두 모델 모두 `--neo_neuron`만 바꾸고 해마는 spikingjelly LIF로 둔다.

**질문:** 키·값을 신피질로 바꿔 넣는 형태가, 덧붙이는 형태(B형)나 Spikformer식과 같은 조건에서 비교했을 때 어떤가? 바꿔 넣은 형태에서 T = N 신피질의 기억이 기억 없는 신피질보다 나은가? B형의 결과(CinC)가 MIT-BIH·ETT에서도 같은가?

**조건 (seed 42 / 7 / 2026):**

| 이름 | 구성 | CinC (fold 0, 90 epoch) | MIT-BIH (30 epoch, 마지막 가중치) | ETT 4칸 (조기 종료) |
|---|---|---|---|---|
| `nsmt4_<n>` | [NSMT 해마만 T=4]: 키·값 = 신피질 토큰(`--hippo_xattn`, mode replace), `--neo_grad 1.0`, 보조 손실 0 | 새로 12 | 새로 12 | 새로 48 |
| `nsmt4_lif_nomem` | 위 모델 + 기억 없는 LIF 신피질(`--neo_memoryless`) | 새로 3 | 새로 3 | 새로 12 |
| `spkneo_<n>` | B형: 키·값 = [자기 토큰; 신피질 토큰](mode cat), 같은 설정 | 기존 `flif-v1-rhythm-addneo90-cinc` | 새로 12 | 새로 48 |
| `spkneo_lif_nomem` | B형 + 기억 없는 LIF 신피질 | 기존 | 새로 3 | 새로 12 |
| `spk_ssa` | Spikformer식(기준선) | 기존 `flif-v1-rhythm-budget-cinc` @90 | 기존 `flif-v1-gen-mitbih` | 기존 `flif-v1-gen-ett` |
| `mixall_<n>_bidir` | Neo-mixer 모든 층(보고만) | – | 기존 `flif-v1-mitbih-nall` | `flif-v1-ett-nall`(오늘 밤 끝남) |

- n은 LIF, f-LIF(α 0.5), population LIF(soma 0.5), population f-LIF(soma 1.0)이다.
- 새 run은 CinC 15, MIT-BIH 30, ETT 120으로 모두 **165**개다.
- ETT는 사용자 결정 12의 4칸(ETTh2·ETTm2 × H96·H720)만 쓴다. ETT 하이퍼파라미터·조기 종료·L1 손실은 일반화 묶음과 같다.

**코드 (`nsmt_flif_v1/`; 기존 경로 비트 동일):**
- `classification/forecast_wrap.py`: `Forecaster` kind `'dual'`(myModel + `--hippo_xattn`, 신피질 있음)을 추가했다.
  - 몸통은 `step_features()`(해마 [T_h, B', N, D], 신피질 출력을 키·값으로 넣음) → T_h 평균이다. `'ssa'`도 같은 함수를 쓴다(신피질 없음).
  - 보조 디코더는 부르지 않는다.
- `classification/energy_recount_ett.py`: 평균한 head를 스파이크 덧셈으로 다시 세는 대상을 `spkneo_*`·`nsmt4_*`까지 넓혔다(`recount()`). 단계별 head 입력은 `step_features`에서 읽는다.
- `classification/scripts/run_rhythm_addneo.sh`: `nsmt4_*` 5조건을 추가했다. 돌고 있지 않음을 확인한 뒤 수정했다.
- `classification/scripts/run_mitbih3.sh`(새, `run_mitbih2.sh` 복사): `spkneo_*`·`nsmt4_*` 10조건, 보조 손실 가중치 `AUX` 0(다른 조건은 0.1 그대로), RESULT에 `aux=`를 적는다.
- `forecasting/scripts/run_ett_dual.sh`(새, `run_ett_mixer.sh` 복사; 원본은 돌고 있는 pool이 쓰므로 그대로 둠): 두 경로 10조건.
- `classification/check_cls.py`: c50(아래)과 `DUAL_CONDS`를 추가했다.
- `classification/summarize_dual.py`(새): 아래 규칙.
- `classification/scripts/make_queue_dual.sh`, `classification/scripts/dual_driver.sh`(새): 모든 층 교체 pool의 "ALL DONE"을 기다렸다가 8칸(GPU당 2개)으로 시작한다.

**점검:**
- **기존 경로 비트 동일 (`forecast_wrap.py`):** 수정 전에 `flif-v1-gen-ett` ETTh2 H96 seed 42의 네 모델(`spk_ssa`, `mix_lif_bidir`, `mix_pop_flif_bidir`, `mixlinmx_lif`; 실제 가중치)을 GPU에서 두 번 돌려 같은 값이 나옴을 확인했다. 수정 뒤 다시 돌린 결과, 다음 네 가지가 모두 비트 단위로 같았다(4/4). 돌고 있는 ETT pool의 다음 job이 이 파일을 불러 쓰므로 필수 점검이다.
  - 평가 모드 출력과 학습 모드 출력
  - 초기 가중치(state_dict)
  - 모든 파라미터의 기울기
- **에너지 재계산:** 수정한 `energy_recount_ett.py`를 `flif-v1-ett-nall`에서 다시 돌렸다. Spikformer식 12개의 재계산 MSE·발화율·바로잡은 에너지가 기존 `energy_recount.csv`와 모두 같다(차이 0). 점검도 모두 통과했다. 파일은 원래대로 되돌렸다.
- **c46 재통과:** 기존 9종의 예측 몸통이 각 모델의 자기 forward와 비트 단위로 같다.
- **c50 (새, 통과):** 두 경로 10종(ETTh2 크기, 실제 시험 배치로 BN 고정)에 대해 아래를 모두 확인했다.
  - 출력은 [B, 96, 7]이고, mode와 `neo_grad`는 의도한 값이다.
  - 몸통이 myModel 자기 forward의 T_h 평균과 비트 단위로 같다.
  - 단계별 head 입력이 정확히 0/1이고, 그 평균이 `features()`다.
  - 에너지 기록기가 해마 T_h 4와 신피질 T 24를 본다(기억 없는 대조는 1스텝).
  - 예측 손실의 기울기가 신피질과 해마에 닿고, 쓰지 않는 보조 디코더에는 기울기가 없다.
  - 신피질 입력 토큰 10을 바꾸면, 기억 있는 신피질은 출력이 토큰 10 이후에서만 바뀌고, 기억 없는 신피질은 토큰 10에서만 바뀐다.
- **실행 스크립트:** `run_rhythm_addneo.sh`의 조건 해석을 직접 실행해 확인했다. 새 5조건은 ALPHA 0과 의도한 인자로 해석되고, 기존 조건(`spkneo_*`, `nsmt_lif_t4`, `spk_ssa`, `spkneoall_*_nomem`)의 인자는 그대로다.
- **요약 스크립트:** 새 run이 없는 상태에서 돌리면 새 비교는 모두 "미완"으로 나온다. CinC의 B형 비교는 10-28의 D1·D2 값을 그대로 재현한다(LIF +0.60 %p 좋음, 기억 없는 대조 대비 −0.54 %p 나쁨 등).
- **smoke:** 25/25(20:13–20:31, 1 epoch, seed 42; `results/smoke-dual-{cinc,mitbih}-20261029/raw.txt`, `forecasting/results/smoke-dual-ett-20261029/raw.txt`). 모든 조건이 학습·시험·에너지까지 끝났다.
  - `logargs.txt` 확인: 두 경로 run 모두 `neo_grad` 1.0, mode(`replace` / `cat`)·`neo_neuron`·`pop_soma_init`·`neo_memoryless`가 의도한 값이다.
  - CinC·MIT-BIH는 보조 손실 `alpha` 0.0이다.
  - ETT 기록에는 `alpha` 0.1(설정 기본값)이 남는다. 하지만 `train_forecast.py`와 모델 어디에서도 이 값을 쓰지 않는다(L1 손실만 씀; `spk_ssa` ETT 기준 run도 같음).
  - ETT smoke 10개에 `energy_recount_ett.py`를 돌렸다. 10개 모두 재계산 MSE가 기록과 같고, head 입력이 0/1이며, head MAC이 syops 값과 같다.
  - 1 epoch 시간(초): CinC LIF 449, f-LIF 521, population LIF 610, population f-LIF 881, 기억 없는 대조 81. MIT-BIH 49–111, ETT 50–137이다.

**판정 규칙 (사전 고정, `summarize_dual.py` docstring과 같음):** 일반화 묶음과 같다. seed로 짝짓고, 빠지거나 중복되거나 유한하지 않은 값은 "미완"이다.
- CinC·MIT-BIH: 평균 A − B ≥ +0.5 %p이고 seed 3개 중 2개 이상이면 "좋음", 거울이면 "나쁨"이다. 기준 (2)는 "좋음", 또는 평균 ≥ −0.5 %p이면서 에너지 ≤ 0.5배다.
- ETT: seed별 r = 100 (A − B) / B이다. 칸은 평균 ≤ −1 %이고 2/3 seed면 "좋음"이다. 전체 R(4칸 평균) ≤ −1 %이고 12쌍 중 8쌍 이상이면 "좋음", 거울이면 "나쁨"이다. 기준 (2)는 "좋음", 또는 R ≤ +1 %이면서 에너지 ≤ 0.5배이고, 평균한 head는 다시 센 에너지로 본다.

**비교:**
- **R1 (주) 바꿔 넣기 − 덧붙이기:** `nsmt4_<n>` − `spkneo_<n>`(네 뉴런). 보고만으로 기억 없는 대조끼리도 비교한다.
- **R2 Spikformer식과 (기준 (2)):** `nsmt4_<n>` − `spk_ssa`, `spkneo_<n>` − `spk_ssa`. CinC의 B형은 10-28 D1과 같다.
- **R3 T = N 기억:** `nsmt4_lif` − `nsmt4_lif_nomem`, `spkneo_lif` − `spkneo_lif_nomem`(같은 뉴런, 주 판정). CinC의 B형은 10-28 D2와 같다. 보고만: 다른 뉴런 − 기억 없는 LIF.
- **R4 (보고) 뉴런:** 각 모델 안에서 f-LIF·population LIF·population f-LIF − LIF.
- **R5 (보고, MIT-BIH·ETT):** 두 모델 − Neo-mixer 모든 층(같은 뉴런).
- **R6 (보고, CinC):** `nsmt4` @90 새 설정 − 예전 `nsmt_*_t4` @30(보조 손실 0.1, 기울기 0.5). 설정과 학습 예산이 함께 다르다.

**사전 예상:**
- R1: LIF는 차이 없음, 나머지 세 뉴런은 "나쁨"이다. 10-27 30 epoch 비교(보고만, 설정 다름)에서 덧붙이기 − 바꿔 넣기가 LIF −0.08, f-LIF +2.51, population LIF +3.57, population f-LIF +6.06이었다. MIT-BIH는 11토큰이라 자기 주의를 잃는 바꿔 넣기가 넷 모두 나쁠 것으로 본다. ETT는 차이 없음 또는 나쁨이다.
- R2: `nsmt4`는 CinC·MIT-BIH에서 "나쁨"(예전 LIF −2.18 @30), ETT에서 차이 없음이다. 에너지가 Spikformer식과 비슷하거나 커서 기준 (2)는 미충족이다. B형은 MIT-BIH·ETT에서 차이 없음, 기준 (2) 미충족(에너지 1배 이상)이다.
- R3: 둘 다 차이 없음 또는 나쁨이다(B형 CinC D2 −0.54 %p, 나쁨).
- R4: f-LIF ≤ LIF이다.

**실행:** NSMT/에서 tmux `flif_dual`로 `bash nsmt_flif_v1/classification/scripts/dual_driver.sh`를 띄운다. 모든 층 교체 pool이 끝나면(10-30 새벽 1시 무렵 어림) 드라이버가 `bash scripts/gpu_pool2.sh nsmt_flif_v1/classification/scripts/queues/dual-20261029.txt 0,1,2,3,0,1,2,3`을 시작한다. 순서는 CinC 15 → MIT-BIH 30 → ETT H96 → H720이다. 대기열 줄은 smoke 명령에서 `SUITE`·`EPOCHS`와 seed만 다르다. 예상 시간은 GPU 공유 상태에 따라 크게 달라진다. 지금 부하에서 B형 90 epoch run 시간의 약 2배로 어림하면 CinC 약 80, MIT-BIH 약 20, ETT 약 60 GPU시간이다. 8칸 기준으로 시작 뒤 약 20시간, 즉 10-30 밤–10-31 새벽이다.

**한계:** CinC fold 하나, seed 3개다. 학습률·soma 초기값을 다시 고르지 않았다. ETT 시험 세트는 여러 번 열었다. CinC의 B형 run은 다른 날·다른 GPU 부하에서 학습됐다. 예전 [NSMT 해마만 T=4] run과는 설정과 학습 예산이 함께 다르다. MIT-BIH·CinC 해마 head는 바로잡지 않은 에너지 계산이다(10-28 확인: 무시할 만함).

**commit:** 이 항목, 위 코드·스크립트, c46·c50 결과, smoke 결과를 commit 하고 `exp/nsmt-flif-neo`만 push 한 뒤 드라이버를 시작한다.

**정정 (18:58 항목):** "남은 본 묶음은 ETT 36 run이고, 18:56부터 돌고 있다"는 틀렸다. pool 기록에서 첫 ETT run은 18:23:25에 시작했다(MIT-BIH 마지막 run과 겹쳐 돌았다).

---

## 2026-10-30 19:30 KST — 모델 전체 뉴런 교체 묶음 결과 3/3 (마지막): ETT 3칸 36 run (+ ETTh2 H96 기존 칸) — **Neo-mixer 모든 layer는 Neocortex만 바꾼 것과 네 neuron 모두 차이 없음. Spikformer식 대비 LIF(+1.02 %)·population LIF(+1.95 %)는 나쁨, f-LIF(+0.44 %, energy 0.29배)는 energy 기준 (2) 충족, population f-LIF(+0.40 %, 1.17배)는 미충족. 모든 layer f-LIF − LIF는 −0.34 %로 차이 없음(3칸)**; PPG-DaLiA 마무리 5 run 기록(보류 유지)

**직전 commit:** `26555ae5b` (dual-path 묶음 사전 고정, 10-29 20:34).

**기록이 늦었다 (제 잘못):**
- 이 묶음은 10-29 23:21:07에 끝났는데 이 항목은 10-30 19:30에 쓴다. 약 20시간이 늦었다.
- 지난 세션이 끝나면서 완료 감시(background watcher)가 멈췄고, 다음 세션에서 상태를 확인하기 전까지 끝난 줄 몰랐다.
- 앞으로는 세션이 바뀌면 pool 기록부터 직접 확인한다.
- 끝나는 시점 어림도 틀렸다. 10-29 20:43에는 "10-30 오전–낮"이라고 했지만 실제로는 23:21에 끝났다.

### 실행
- ETT 36 run(`mixall_<lif|flif|pop_lif|pop_flif>_bidir` × ETTm2 H96·H720, ETTh2 H720 × seed 42 / 7 / 2026)이 10-29 18:23:25–23:21:07에 본 pool(8칸)에서 돌았다.
- 36/36 RESULT, `flif-v1-ett-nall/raw.txt`에 SKIP 0이다. ETTh2 H96 칸은 10-29 11:01 빠른 시험 run을 쓴다.
- run 시간은 298–15,620 s다. 다른 대화의 CinC 8개, PPG 5개와 GPU를 같이 썼다.
- sha: `91160fe42` 8개, `651077a19` 2개, `26555ae5b` 26개.
  - 이 사이에 바뀐 학습 경로 코드는 `forecast_wrap.py`(kind `'dual'` 추가)뿐이다. Neo-mixer·Spikformer식 forecaster의 출력·기울기·초기값이 비트 단위로 같음을 확인했다(10-29 20:34 항목).
- **pool 기록 결함 발견:** `scripts/gpu_pool2.sh`의 `echo "[pool gpu$g $(date +%H:%M:%S)] DONE(rc=$?)"`에서 `$(date)`가 `$?`보다 먼저 실행돼 rc가 **항상 0**으로 찍힌다.
  - 10-29 17:07의 일부러 멈춘 PPG run(rc 143)도 `DONE(rc=0)`으로 남았다.
  - 따라서 실패 여부는 결과 파일의 `SKIP` 줄로만 판단한다(지금까지의 판단도 그렇게 했다).
  - 다른 대화의 pool이 이 스크립트를 쓰고 있어 고치지 않았다.
- **energy:** `energy_recount_ett.py --suite flif-v1-ett-nall`(69 run, Spikformer식 head 12개 다시 셈, 점검 모두 통과).
- **요약:** `summarize_nall2.py [--energy_fix]` → `results/flif-v1-nall-summary[-energyfix].md`.
- pool 기록은 `forecasting/results/flif-v1-ett-nall/pool_runs.txt`(본 pool 전체, 멈춘 CinC 8개와 MIT-BIH 포함)다.

### 결과 (ETT 4칸 = ETTh2·ETTm2 × H96·H720; test MSE; seed별 r = 100 (A − B) / B; R = 4칸 평균; energy는 Spikformer식 head를 다시 센 값)

| 비교 | 칸 좋음 / 없음 / 나쁨 | R | A < B 쌍 | 판정 | energy A/B | 기준 (2) |
|---|---|---:|---:|---|---:|---|
| W1 모든 layer − Neocortex만, LIF | 0 / 2 / 2 | +0.80 | 4/12 | 차이 없음 | 1.01 | |
| W1 모든 layer − Neocortex만, f-LIF | 0 / 4 / 0 | +0.17 | 3/12 | 차이 없음 | 1.18 | |
| W1 모든 layer − Neocortex만, population LIF | 0 / 2 / 2 | +1.48 | 5/12 | 차이 없음 | 1.43 | |
| W1 모든 layer − Neocortex만, population f-LIF | 0 / 3 / 1 | +0.44 | 6/12 | 차이 없음 | 1.68 | |
| W4 모든 layer f-LIF − 모든 layer LIF (3칸, ETTh2 H96 제외) | 1 / 2 / 0 | −0.34 | 5/9 | 차이 없음 | 1.42 | |
| **W5** 모든 layer LIF − Spikformer식 | 0 / 2 / 2 | +1.02 | 3/12 | **나쁨** | 0.21 | 미충족 |
| **W5** 모든 layer f-LIF − Spikformer식 | 0 / 4 / 0 | +0.44 | 3/12 | 차이 없음 | 0.29 | **충족** |
| **W5** 모든 layer population LIF − Spikformer식 | 0 / 2 / 2 | +1.95 | 2/12 | **나쁨** | 0.55 | 미충족 |
| **W5** 모든 layer population f-LIF − Spikformer식 | 0 / 3 / 1 | +0.40 | 6/12 | 차이 없음 | 1.17 | 미충족 |

4칸 평균 test MSE는 Spikformer식 0.3234이고, Neo-mixer 모든 layer는 LIF 0.3267, f-LIF 0.3247, population LIF 0.3301, population f-LIF 0.3247이다(Neocortex만은 0.3237 / 0.3240 / 0.3247 / 0.3230).

**사전 예상과 비교 (12:08):**
- W1 ETT "LIF 차이 없음, f-LIF 차이 없음, population 둘 나쁨": LIF·f-LIF는 맞았다. population 둘은 **틀렸다**. population LIF는 R +1.48 %지만 Neocortex만보다 높은 쌍이 7/12로 8/12에 못 미쳐 "차이 없음"이다.
- W4 "Neo-mixer 차이 없음(R −0.3 ~ −1 %)": 맞았다(−0.34 %).
- W2(Spikformer식 모든 layer와 비교)는 10-29 17:14 사용자 결정으로 빠졌다. W5를 기준선 비교로 쓴다.

### 묶음 종합 (탐색, seed 3; 세 과제)

| 비교 | ETTh2 H96 빠른 칸 (MSE) | MIT-BIH (macro-F1) | ETT 4칸 (MSE) |
|---|---|---|---|
| 모든 layer − Neocortex만 | LIF +1.73 % 나쁨(구현 몫), f-LIF·population은 C2 참고 | LIF −0.44, f-LIF −0.01 차이 없음; population LIF −2.44, population f-LIF −1.49 나쁨 | 넷 다 차이 없음 |
| 구현 교체 몫 (spikingjelly → spikeDE LIF, C1) | +1.04 ~ +2.30 % (3/4 나쁨) | −0.44 ~ −0.74 %p (2/4 나쁨) | (재지 않음) |
| Neocortex 밖 neuron 종류 몫 (C2) | f-LIF −1.91 % 좋음, population LIF +2.89 % 나쁨, population f-LIF −1.01 % 좋음 | f-LIF +0.73 좋음, population LIF −1.99, population f-LIF −0.95 나쁨 | (재지 않음) |
| 모든 layer − Spikformer식 (W5) | (보고만) | 넷 다 나쁨(−1.10 ~ −3.39) | LIF·population LIF 나쁨, f-LIF 충족(0.29배) |

- **이득이 없다.** Hippocampus 없는 Neo-mixer에서 neuron을 모든 layer에 넣어도 Neocortex만 바꾼 것보다 좋아진 경우는 없다. population을 모든 layer에 넣으면 MIT-BIH에서 분명히 나빠진다.
- **두 몫이 서로 상쇄된다.** spikeDE LIF 구현으로 바꾸는 것 자체가 손해이고, Neocortex 밖까지 f-LIF로 바꾸면 그만큼 되찾는다. 그래서 모든 layer f-LIF ≈ Neocortex만 f-LIF이다.
- **energy 기준 (2)는 ETT에서만 남는다.** 모든 layer f-LIF(R +0.44 %, 0.29배)가 충족한다. Neocortex만 바꾼 OR LIF(+0.22 %, 0.20배)가 더 싸고 비슷하다.
- **한계:** seed 3이고, 비교 대상(Neocortex만, Spikformer식)은 다른 날·다른 commit에서 학습됐다. learning rate·layer 수를 바꾸지 않았다(10-30 사용자 결정으로 튜닝 예정). CinC 부분은 10-29 사용자 결정으로 빠졌다.

### PPG-DaLiA 마무리 (보류 유지, 판정 없음)
- 10-29 17:07 보류 때 남겨 둔 5 run이 21:28–23:19에 끝났다. `ppg_spkneo_flif` × 3과 `ppg_mix_flif` seed 7·2026이다(run 시간 41,017–55,179 s).
- 모두 합쳐 RESULT 18, 일부러 멈춘 SKIP 3이다. pool 기록은 `classification/results/flif-v1-ppg/pool_runs.txt`, 보류한 대기열은 `scripts/queues/ppg-20261028-held-20261029.txt`(로컬)다.
- 끝난 조건(seed 3개 평균; test MSE / 심박 오차 bpm / energy µJ):

| 조건 | MSE | bpm | µJ |
|---|---:|---:|---:|
| B형 population LIF / population f-LIF / f-LIF | 0.1185 / 0.1164 / 0.1202 | 12.90 / 13.11 / 13.34 | 5,707 / 5,783 / 5,575 |
| Neo-mixer population LIF / population f-LIF / f-LIF | 0.1310 / 0.1401 / 0.1226 | 13.51 / 13.82 / 13.31 | 1,119 / 1,180 / 1,109 |

- 주 비교(V1: B형 − memoryless control)와 attention 기준(P0–P3), GRU를 돌리지 않아 판정은 없다.
- 10-29 17:1x 정정에 따르면 B형(신피질만 교체)은 지금 설계가 맞고, Neo-mixer는 모든 layer로 다시 돌려야 한다.

**commit / tag:** 이 항목, `forecasting/results/flif-v1-ett-nall/{raw.txt, energy_recount.csv, pool_runs.txt}`, `results/flif-v1-nall-summary[-energyfix].md`, `results/flif-v1-rhythm-nall-cinc/raw.txt`(10-29 17:15에 멈춘 B형 8개의 SKIP 기록), `results/flif-v1-ppg/{raw.txt, pool_runs.txt}`를 commit 한다. annotated tag `exp/nsmt-flif-neo-20261030-nall2`(모든 층 교체 묶음 완료)를 붙이고, `exp/nsmt-flif-neo`와 이 tag만 push 한다. 이 항목의 commit은 이 tag로 가리킨다.

---

## 2026-10-30 19:31 KST — dual-path 묶음 결과 (165 run): [NSMT 해마만 T=4] vs B형 — **CinC에서 key·value 바꿔 넣기는 덧붙이기보다 neuron 4종 모두 나쁨(−1.87 ~ −4.65 %p); MIT-BIH는 population 둘만 나쁨, ETT는 차이 없음. [NSMT T=4] 안에서는 T = N memory가 memoryless control보다 CinC +3.85 %p 좋음(B형은 −0.54 나쁨). B형은 세 과제 모두 Spikformer식과 대등하지만 energy 1.24–1.71배**

**직전 commit:** `6b90bd1b1` (모든 층 교체 묶음 결과 3/3, tag `exp/nsmt-flif-neo-20261030-nall2`). 사전 고정은 10-29 20:34 항목(`26555ae5b`)이다.

**기록이 늦었다 (제 잘못):** pool은 10-30 11:11:36에 끝났는데 이 항목은 19:31에 쓴다(약 8시간). 위 항목과 같은 원인으로, 감시 작업이 세션과 함께 멈췄다.

### 실행
- `dual_driver.sh`가 모든 층 교체 pool의 "ALL DONE"(10-29 23:21:07)을 보고 23:21:30에 본 pool(8칸)을 시작했다. 165 job이 10-30 11:11:36에 끝났다.
- CinC 15/15, MIT-BIH 30/30, ETT 119/120 RESULT이고, 모두 sha `26555ae5b`다.
- run 시간: CinC 1,368–18,609 s(memoryless 약 0.4 h, LIF 2.2–2.9 h, f-LIF·population 4.7–5.2 h), MIT-BIH 393–1,329 s, ETT 201–4,455 s.
- **ETT 실패 1개와 재실행:** `nsmt4_flif` ETTh2 H96 seed 2026이다.
  - 학습·시험은 끝났다(stdout 마지막: `[best] test mse=0.283919 … done in 464s`).
  - 그런데 프로세스 종료 순간 `corrupted size vs. prev_size while consolidating`(glibc heap 오류, rc 134)으로 죽어 runner가 SKIP을 썼다.
  - 10-30 15:09–15:17에 같은 명령으로 다시 돌렸다(`log/dual-rerun-nsmt4_flif-ETTh2-96-2026.log`, `forecasting/results/flif-v1-ett-dual/rerun_nsmt4_flif_ETTh2_96_2026.txt`).
  - 재실행의 test MSE 0.283919, validation 경로(최고 0.31225 @ epoch 2, epoch 12에서 조기 종료)는 원래 run과 같다.
  - 재실행이 원래 run과 같은 이름의 stdout을 덮어써서, 원래 오류 메시지는 이 기록과 위 인용으로만 남는다.
  - `raw.txt`에는 SKIP 1줄과 RESULT 1줄이 함께 있다. 요약은 RESULT만 읽는다.
- **energy:** `energy_recount_ett.py --suite flif-v1-ett-dual`(119 run)을 돌린 뒤, 재실행 1개는 새 옵션 `--missing_only`(이미 있는 행은 두고 빠진 RESULT만 계산)로 더했다. 120 run 모두 점검을 통과했다(재계산 MSE = 기록, head 입력 0/1, head MAC = syops).
- **요약:** `summarize_dual.py [--energy_fix]` → `results/flif-v1-dual-summary[-energyfix].md`. pool 기록은 세 suite 폴더의 `pool_runs.txt`(같은 파일)다. pool 기록의 rc는 `gpu_pool2.sh` 결함으로 항상 0이다(위 항목).

### 결과 (A − B, seed 42 / 7 / 2026; CinC·MIT-BIH는 %p, ETT는 R %; ✓ 좋음, ✗ 나쁨)

**평균값 (괄호: Spikformer식 대비):**

| 모델 | CinC score (Spikformer식 @90 64.89) | MIT-BIH macro-F1 (92.22) | ETT 4칸 MSE (0.3234) |
|---|---|---|---|
| B형 LIF / f-LIF / pop LIF / pop f-LIF | 65.49 / 64.25 / 65.38 / 65.28 | 91.98 / 91.95 / 92.20 / 92.06 | 0.3226 / 0.3221 / 0.3231 / 0.3229 |
| B형 memoryless LIF | 66.04 | 92.15 | 0.3229 |
| [NSMT T=4] LIF / f-LIF / pop LIF / pop f-LIF | 62.97 / 60.26 / 63.51 / 60.63 | 91.97 / 91.57 / 91.56 / 91.47 | 0.3229 / 0.3223 / 0.3194 / 0.3220 |
| [NSMT T=4] memoryless LIF | 59.12 | 92.04 | 0.3214 |

**사전 고정 비교:**

| 비교 | CinC | MIT-BIH | ETT 4칸 |
|---|---|---|---|
| **R1 바꿔 넣기 − 덧붙이기**, LIF | −2.52 ✗ (−3.12 / −2.39 / −2.07) | −0.00 | −0.00 |
| R1, f-LIF | −3.99 ✗ | −0.39 | +0.15 |
| R1, population LIF | −1.87 ✗ | −0.64 ✗ | −0.99 (9/12) |
| R1, population f-LIF | −4.65 ✗ | −0.58 ✗ | −0.17 |
| R1 (보고) memoryless끼리 | −6.92 ✗ | −0.12 | −0.52 |
| **R2 [NSMT T=4] − Spikformer식** (LIF / f-LIF / pop LIF / pop f-LIF) | −1.93 / −4.64 / −1.39 / −4.26, 넷 다 ✗ | −0.25 / −0.66 ✗ / −0.66 ✗ / −0.75 ✗ | −0.09 / −0.23 / **−1.06 ✓** / −0.34 |
| R2 [NSMT T=4] energy / 기준 (2) | 1.10–1.28배, 미충족 | 1.01–1.15배, 미충족 | 1.08–1.48배; pop LIF는 "좋음"이라 충족 |
| **R2 B형 − Spikformer식** | +0.60 ✓ / −0.64 / +0.48 / +0.39 (10-28 D1과 같음) | −0.25 / −0.27 / −0.02 / −0.16, 넷 다 차이 없음 | −0.08 / −0.37 / −0.06 / −0.18, 넷 다 차이 없음 |
| R2 B형 energy / 기준 (2) | 1.31–1.50배; LIF만 "좋음"이라 충족 | 1.28–1.41배, 미충족 | 1.30–1.71배, 미충족 |
| **R3 T = N memory − memoryless, [NSMT T=4] LIF** | **+3.85 ✓** (+3.99 / +3.29 / +4.28) | −0.07 | +0.56 |
| R3, B형 LIF | −0.54 ✗ (10-28 D2와 같음) | −0.18 | +0.04 |
| R3 (보고) 다른 neuron − memoryless LIF | [NSMT T=4] +1.14 / +4.39 / +1.51 모두 ✓; B형 −1.79 / −0.66 / −0.75 모두 ✗ | 차이 없음 | 차이 없음 |
| R4 (보고) f-LIF − LIF | B형 −1.24 ✗, [NSMT T=4] −2.71 ✗ | −0.02, −0.41 | −0.28, −0.13 |
| R5 (보고) − Neo-mixer 모든 layer | – | B형 넷 다 ✓(+0.83 ~ +3.37), [NSMT T=4] LIF·pop 둘 ✓ | B형 pop LIF ✓, [NSMT T=4] LIF·pop LIF ✓ |
| R6 (보고) [NSMT T=4] 새 설정 @90 − 예전 @30 | LIF −0.45, pop f-LIF +1.97 ✓ | – | – |

CinC macro-F1은 Spikformer식 60.26에 대해 B형 LIF 60.90, [NSMT T=4] LIF 55.24다. [NSMT T=4] 쪽은 score보다 macro-F1에서 차이가 더 크다.

**사전 예상과 비교 (10-29 20:34):**
- R1: "LIF 차이 없음, 나머지 나쁨"은 CinC LIF에서 **틀렸다**(LIF도 −2.52 나쁨). "MIT-BIH 넷 다 나쁨"은 **틀렸다**(population 둘만 나쁨). "ETT 차이 없음 또는 나쁨"은 맞았다(차이 없음).
- R2: [NSMT T=4] "CinC·MIT-BIH 나쁨"은 CinC 맞음, MIT-BIH는 LIF만 차이 없음. "ETT 차이 없음"은 population LIF에서 **틀렸다**(좋음). B형 "MIT-BIH·ETT 차이 없음, 기준 (2) 미충족"은 맞았다.
- R3: "둘 다 차이 없음 또는 나쁨"은 [NSMT T=4] CinC에서 **틀렸다**(+3.85 좋음).
- R4: "f-LIF ≤ LIF"는 맞았다.

### 읽는 법 (탐색, seed 3, CinC fold 0)
- **덧붙이기가 바꿔 넣기보다 같거나 낫다.** 손해는 token이 많을수록 크다. CinC(117 token) −1.9 ~ −4.7, MIT-BIH(11 token) 0 ~ −0.6, ETT(24 token) 차이 없음이다. 가설: Hippocampus token끼리 비교하는 길을 잃는 것이 긴 sequence에서 크게 작용한다(검증 안 함).
- **T = N memory는 key·value를 Neocortex에 맡길 때만 CinC에서 쓸모가 있다.** [NSMT T=4]에서는 neuron 4종 모두 memory가 있는 쪽이 높고, B형에서는 모두 낮다.
  - memory가 있으면 Neocortex 발화율이 [NSMT T=4] 0.030 → 0.038, B형 0.026 → 0.036으로 비슷하게 늘지만 결과 방향은 반대다. 그래서 발화량만으로는 설명되지 않는다.
  - memory가 도움 된 모델 자체가 B형·Spikformer식보다 낮으므로, 장기 기억이 성능의 원인이라는 근거는 아니다. 10-29 순서 섞기 결과(CinC는 token 순서에 보상하지 않음)와 함께 보면, memory가 나르는 것이 "순서"보다 "여러 token의 요약"일 가능성이 있다(시험 안 함).
- **B형은 세 과제 모두 Spikformer식과 대등하지만 energy가 1.24–1.71배다.** CinC LIF의 "좋음"(+0.60)은 90 epoch Spikformer식과 비교했을 때이고, 30 epoch Spikformer식(65.60)과 비교하면 −0.11로 차이가 없다.
- **f-LIF는 CinC에서 두 모델 모두 LIF보다 나쁘고, 나머지는 차이 없다.**

**한계:**
- CinC fold 하나, seed 3이다.
- CinC B형 run은 10-27 학습분이다(다른 날, 다른 부하).
- learning rate·layer 수·α를 바꾸지 않았다(10-30 사용자 결정으로 튜닝 예정).
- ETT test set은 여러 번 열었다.
- MIT-BIH·CinC의 Hippocampus head energy는 기존 방식이다(무시할 만함, 10-28 확인).

**다음 (사용자 10-30 결정, 계획 승인됨):** (1) Neocortex를 attention query로 쓰는 세 번째 형태(CinC + ETTh2 H96·H720), (2) ETTh2 두 칸에서 learning rate → Neo-mixer 방향당 layer 수 → spikeDE reset 방식 → f-LIF α 순서로 튜닝하고, 긍정이면 CinC로 확장한다.

**commit / tag:** 이 항목, 세 suite의 `raw.txt`·`pool_runs.txt`, `forecasting/results/flif-v1-ett-dual/{energy_recount.csv, rerun_nsmt4_flif_ETTh2_96_2026.txt}`, `results/flif-v1-dual-summary[-energyfix].md`, `classification/energy_recount_ett.py`(`--missing_only`)를 commit 한다. annotated tag `exp/nsmt-flif-neo-20261030-dual`(완료된 학습 묶음)을 붙이고, `exp/nsmt-flif-neo`와 이 tag만 push 한다.

---

## 2026-10-30 20:02 KST — 사전 고정 + 구현: (1) Neocortex를 attention **query**로 쓰는 dual-path 세 번째 형태(CinC 15 + ETTh2 30 run), (2) ETT-first 튜닝 1단계 **learning rate**(17 설정 × lr 4값, 새 run 306) — 기존 경로 비트 동일 11/11, 점검 c46·c50·c51 통과, smoke 14/14

**직전 commit:** `3be4e8b77` (dual-path 묶음 결과, tag `exp/nsmt-flif-neo-20261030-dual`).

**사용자 결정 (10-30, 계획 승인):**
1. "query를 Neocortex로 바꿔 보는 실험 진행 → CinC와 ETT 일부 데이터셋에서 빠르게 검증."
2. 튜닝은 "ETT에서 먼저 확인하고 긍정적인 결과가 보이면 CinC까지 확장"한다. 순서는 learning rate → Neo-mixer 방향당 layer 수 → spikeDE reset 방식 → f-LIF α이다. learning rate는 "지금 비교는 불공정함. 같은 세팅에서 learning rate가 달라졌을 때의 결과값 변화를 병기"한다.
- 질문 답: ETT 빠른 검증 범위는 **ETTh2 × H96·H720**, learning rate 범위는 **비교 모델 전부 × neuron 4종**이다.
- 이 항목은 1단계 query와 튜닝의 첫 단계(learning rate)를 고정한다. layer 수·reset·α는 앞 단계 결과로 값을 고른 뒤 각각 따로 사전 고정한다.

### (1) Neocortex를 query로 (`nsmt4q_<n>`)
**구조:**
- query = T = N Neocortex 출력이다. [N, B, 1, D]를 transpose해 Hippocampus 4 step에 복사하는데, 지금의 kv와 같은 배치다.
- key·value = Hippocampus 자기 token이다.
- softmax가 없으므로 출력ᵢ = q_i^Neo·(K_Hipᵀ V_Hip) + Σⱼ b(i−j) v_j^Hip이다. 바꿔 넣기([NSMT 해마만 T=4])가 잃던 Hippocampus value와 위치별 섞기가 남고, Neocortex 상태가 "무엇을 읽을지"를 정한다.
- 설정은 dual-path 묶음과 같다. 보조 손실 0, `--neo_grad 1.0`, Neocortex neuron만 교체.
- 조건은 neuron 4종(LIF, f-LIF α 0.5, population LIF soma 0.5, population f-LIF soma 1.0)과 `nsmt4q_lif_nomem`(memoryless control)이다.

**코드 (기본값에서 기존 경로 비트 동일):**
- `classification/layers.py` `SSA_rel_scl(q_from_kv=False)`: 켜면 q는 kv에서, k·v는 자기 token에서 계산한다. 새 parameter는 없다. `kv_cat`과 함께 쓰면 거부한다.
- `classification/model.py`: `Block(xattn_mode='query')` → `q_from_kv`. `myModel`의 `hippo_xattn_mode`는 {replace, cat, query}이고, query는 `hippo_xattn`이 필요하며 stream과 함께 쓸 수 없다.
- `classification/config.py`: choices에 query를 추가했다. 폴더 접미사는 기존 규칙대로 `_xaquery`가 붙는다.
- `forecast_wrap.py`는 바꾸지 않았다(kind `'dual'`이 그대로 받음).
- `energy_recount_ett.recount()`와 `summarize_dual.recounted()`에 `nsmt4q_`를 추가했다.
- `scripts/run_rhythm_addneo.sh`와 `forecasting/scripts/run_ett_dual.sh`에 `nsmt4q_*` 5조건을 넣었다(실행 중인 프로세스가 없음을 확인).
- `summarize_query.py`(새, `summarize_dual.py`의 함수 재사용).
- `scripts/make_queue_query.sh`(새).

**판정 (사전 고정, `summarize_query.py` docstring):**
- CinC fold 0, 90 epoch: ≥ +0.5 %p이고 2/3 seed면 "좋음", 거울이면 "나쁨". 기준 (2)는 "좋음", 또는 ≥ −0.5 %p이면서 energy ≤ 0.5배.
- ETT ETTh2 2칸: seed별 r, R = 2칸 평균. R ≤ −1 %이고 seed 쌍 6개 중 4개 이상이면 "좋음". energy는 T_h 평균 head를 다시 센 값이다.
- 비교:
  - Q1(주) query − 바꿔 넣기(`nsmt4_<n>`)
  - Q2 query − B형(`spkneo_<n>`)
  - Q3 query − Spikformer식(기준 (2))
  - Q4 T = N memory: `nsmt4q_lif` − `nsmt4q_lif_nomem`(주), 다른 neuron − memoryless(보고)
  - Q5(보고) neuron 간 비교
  - 비교 상대 run은 dual-path 묶음(CinC @90, ETT의 ETTh2 두 칸)과 `flif-v1-rhythm-budget-cinc`·`flif-v1-gen-ett`의 Spikformer식이다.

**사전 예상:**
- Q1은 CinC에서 "좋음"(Hippocampus value가 남으므로; 바꿔 넣기의 손해 2–5점 중 상당 부분 회복), ETT는 차이 없음.
- Q2는 CinC에서 차이 없음 또는 나쁨(B형은 Hippocampus의 q·k·v를 모두 가짐), ETT는 차이 없음.
- Q3는 CinC 차이 없음 또는 나쁨, ETT 차이 없음. energy가 Spikformer식 이상이라 기준 (2)는 미충족.
- Q4는 CinC에서 "좋음"(바꿔 넣기 때처럼 Neocortex가 필수 경로), ETT는 차이 없음.

### (2) 튜닝 1단계: learning rate (ETTh2 H96·H720)
**목적:** 모든 비교가 데이터셋마다 하나의 lr(ETTh2 5e-4)로만 이루어졌다. 모델마다 맞는 lr이 다르면 비교가 불공정하다. 같은 설정에서 lr만 바꾼 결과를 모두 나란히 적는다.

**설정:**
- 17개 = Spikformer식, Neo-mixer 모든 layer(`mixall_<n>_bidir`), B형(`spkneo_<n>`), [NSMT 해마만 T=4](`nsmt4_<n>`), query(`nsmt4q_<n>`) × neuron 4종(Spikformer식은 1개).
- lr ∈ {2.5e-4, 5e-4(기본), 1e-3, 2e-3}이고, 나머지는 기존 ETT 설정과 같다(layer 수 기본, reset spikede, α 0.5).
- 5e-4는 기존 run을 다시 쓴다. query는 위 (1)의 ETT run이다.
- 새 run은 3 × 17 × 2칸 × seed 3 = **306**개, suite `flif-v1-ett-tune`이다.

**코드:**
- `forecasting/scripts/run_ett_tune.sh`(새, `run_ett_dual.sh` 복사): 17 설정과 env `LR`·`LAYERS`(`--time_layers`)·`RESET`·`ALPHA`를 받는다.
  - 값을 주지 않으면 데이터셋 기본값이다. 범위는 ETTh2·ETTm2만 받는다.
  - 설정마다 tag = `${COND}_lr<LR>_L<LAYERS>_r<RESET>_a<ALPHA>`(α는 f-LIF 계열만, 나머지는 `-`)로 run 폴더와 RESULT를 나눈다.
  - RESULT에는 `tag=`·`lr=`·`layers=`·`reset=`·`alpha=`를 적는다.
  - `RESET`이 spikede가 아니면 `--neo_reset`을 붙이는데, 이 인자는 reset 단계에서 구현한다.
- `classification/summarize_tune.py --stage lr`(새):
  - 표: 설정 × lr에 validation L1과 test MSE(칸별, seed 평균)를 모두 적는다.
  - 선택: 모델마다 validation L1의 "칸별 기본값 대비 비율" 평균이 가장 낮은 lr을 고른다. 모든 값에 3 seed × 2칸이 있어야 하고, 없으면 미완이다.
  - 판정 1: 고른 lr − 기본 lr(test, 2칸 규칙).
  - 판정 2: 각 설정 − Spikformer식(기준 (2)), R1(바꿔 넣기 − 덧붙이기), Q1, Q2를 **기본 lr끼리**와 **각자 고른 lr끼리** 적고, 판정이 바뀌면 표시한다.
  - 결과는 `forecasting/results/flif-v1-ett-tune/selected_lr[_energyfix].json`이다.
  - 빈 suite에서 돌렸을 때 기본 lr 열이 기존 ETTh2 값(예: Spikformer식 0.2903 / 0.4223, B형 LIF 0.2903 / 0.4167)을 그대로 재현하고, 나머지는 미완임을 확인했다.
- `energy_recount_ett.py`: tuning suite처럼 한 조건이 여러 설정을 가지면 `tag`를 행 구분에 쓴다(`--missing_only` 포함).
- `scripts/make_queue_tune.sh smoke|lr`(새).

**"긍정" 규칙 (CinC 확장 조건, 사전 고정):** 아래 중 하나면 이 단계를 CinC로 넓힌다. 그때는 긍정인 설정만 기본 lr 대 고른 lr로 돌린다(fold 0, 90 epoch, seed 3, 선택은 validation). 비용은 그때 사전 고정한다.
- 어느 설정이든 판정 1이 "좋음"이다.
- 판정 2가 하나라도 바뀐다.

**사전 예상:**
- 5e-4는 논문 설정이라 Spikformer식에는 거의 최적일 것이다.
- spikeDE neuron을 쓰는 모델(Neo-mixer 모든 layer, Neocortex) 일부는 다른 lr을 고를 것이다.
- ETT 효과가 작아(지금까지 ±2 % 안) 판정 1 "좋음"은 17개 중 0–2개일 것이다.
- 판정 2는 대부분 그대로일 것이다. 긍정 여부는 불확실하다.

### 점검
- **기존 경로 비트 동일:** 수정 전에 실제 checkpoint 11개로 저장했다. ETT forecaster 8개(Spikformer식, Neo-mixer 4종, B형 2종, [NSMT T=4])와 CinC 분류 모델 3개(Spikformer식, B형, [NSMT T=4])다. 저장 전에 GPU에서 두 번 돌려 같은 값이 나옴을 확인했다. 수정 뒤 다시 돌린 결과, 다음이 모두 비트 단위로 같았다(11/11).
  - 평가 출력, 학습 모드 출력
  - 모든 parameter 기울기
  - seed 고정 초기값
- **c46·c50 재통과.** c50은 검사 묶음을 함수(`_dual_battery`)로 떼어 냈는데, 출력 값이 이전과 같다.
- **c51 (새, 통과):**
  - query 형태 5종이 c50 검사를 모두 통과한다. 출력 모양, 몸통 == 자기 forward, head 입력 0/1, 기록기 T_h 4·Neocortex T 24(memoryless 1), 기울기가 Neocortex·Hippocampus 양쪽에 닿음, 보조 decoder 기울기 없음, memoryless token 국소성.
  - CinC 크기(117 token, D 384)에서 hook으로 확인했다. q_linear 입력 == Neocortex 출력을 transpose해 4 step에 복사한 것이고, k_linear·v_linear 입력 == Hippocampus token이다.
  - parameter 이름·모양은 바꿔 넣기 모델과 같고, k2·v2는 없다.
  - kv_cat + query와 stream + query는 거부된다. 폴더는 `…_xaT4_xaquery_ng1_f0`이다.
- **실행 스크립트 조건 해석:** 새 5조건은 ALPHA 0과 의도한 인자로 해석되고, 기존 조건의 인자는 그대로다.
- **smoke:** 14/14(19:39–19:59, 1 epoch, seed 42; `classification/results/smoke-query-cinc-20261030/raw.txt`, `forecasting/results/smoke-{query,tune}-ett-20261030/raw.txt`). 모두 학습·시험·energy까지 끝났다.
  - `logargs.txt` 확인: CinC query 5개는 `alpha=0.0`, `hippo_xattn_mode=query`, `neo_grad=1.0`, neuron·soma 값이 의도대로이고, memoryless만 `neo_memoryless=True`다. ETT query 5개도 mode·neo_grad가 같다(ETT의 `alpha` 0.1은 쓰이지 않는 기본값).
  - 튜닝 smoke 4개는 lr 0.001(Spikformer식)·0.002(B형 f-LIF, H720)·기본(query population LIF)·0.00025(Neo-mixer 모든 layer population f-LIF)가 의도대로 들어갔고, tag가 붙었다.
  - **튜닝 스크립트의 기본값 재현:** 기본값으로 돌린 `nsmt4q_pop_lif` ETTh2 H96 seed 42의 1 epoch test MSE(0.286513)가 `run_ett_dual.sh` smoke와 같다.
  - ETT smoke 두 묶음에 `energy_recount_ett.py`를 돌려 점검을 모두 통과했다(tuning suite는 `tag` 열 포함).
  - 1 epoch 시간(초): CinC query LIF 499, f-LIF 952, population LIF 947, population f-LIF 841, memoryless 86. ETT 54–223.

### 실행
- NSMT/에서 tmux `flif_qtune`으로 `bash nsmt_flif_v1/classification/scripts/query_tune_driver.sh`를 띄운다.
  - pool A(GPU 0–3, 4칸): CinC query 15 run.
  - pool B(4칸): ETT query 30 run → learning rate 306 run.
  - 다른 대화의 작업과 GPU를 나눠 쓴다.
- 대기열 줄은 smoke 명령에서 `SUITE`·`EPOCHS`·seed·`LR`만 다르다.
- 끝나는 시각은 어림하지 않는다(10-29에 두 번 틀림). run 수와 smoke의 1 epoch 시간만 적는다.

**한계:** CinC fold 하나, seed 3이다. ETT 빠른 검증은 ETTh2 두 칸뿐이다. ETT test set은 여러 번 열었다(그래서 선택은 validation만 쓴다). learning rate 단계는 다른 설정(layer 수·reset·α)을 기본값으로 둔 채 고르므로, 서로의 영향은 다음 단계에서 앞 단계 선택값 위에서만 본다.

**commit:** 이 항목과 위 코드·스크립트·점검 결과·smoke 결과를 commit 하고 `exp/nsmt-flif-neo`만 push 한 뒤 드라이버를 시작한다.

---

## 2026-10-30 21:26 KST — query 묶음 중간 결과: ETT ETTh2 H96·H720 30/30 run — **ETT에서는 query 형태가 바꿔 넣기([NSMT 해마만 T=4])와 neuron 4종 모두 차이 없음(Q1 −0.83 ~ +0.45 %). T = N memory도 차이 없음(Q4 +0.63 %). 문턱 근처 "좋음" 두 개: B형 대비 population LIF −1.13 %, Spikformer식 대비 population f-LIF −1.26 %(energy 1.43배, "좋음"이라 기준 (2) 충족)**. 주 질문인 CinC는 진행 중

**직전 commit:** `899651dc0` (query 묶음·learning rate 단계 사전 고정, 20:02).

**실행:**
- pool B(4칸)에서 ETT 30 run(`nsmt4q_<lif|flif|pop_lif|pop_flif>`, `nsmt4q_lif_nomem` × ETTh2 H96·H720 × seed 42 / 7 / 2026)이 20:02:58–21:17:03에 돌았다.
- 30/30 RESULT, SKIP 0, sha `899651dc0`, run 시간 159–874 s다. pool 기록은 `forecasting/results/flif-v1-ett-query/pool_runs.txt`다(rc는 `gpu_pool2.sh` 결함으로 항상 0).
- energy: `energy_recount_ett.py --suite flif-v1-ett-query`로 30개 모두 다시 셌고, 점검을 모두 통과했다.
- 요약: `summarize_query.py [--energy_fix]` → `results/flif-v1-query-summary[-energyfix].md`. CinC 칸은 아직 "미완"이다.
- 이어서 같은 pool이 21:17부터 learning rate 단계(306 run)를 돌린다. CinC query 15 run은 pool A에서 20:02부터 돌고 있다.

**결과** (ETTh2 2칸; test MSE; seed별 r = 100 (A − B) / B; R = 2칸 평균; "좋음"은 R ≤ −1 %이고 seed 쌍 4/6 이상; energy는 T_h 평균 head를 다시 센 값):

| 비교 | LIF | f-LIF | population LIF | population f-LIF |
|---|---|---|---|---|
| **Q1 query − 바꿔 넣기 (주)** | −0.13 (4/6), 차이 없음 | +0.33 (2/6), 차이 없음 | +0.45 (1/6), 차이 없음 | −0.83 (4/6), 차이 없음 |
| Q2 query − B형(덧붙이기) | +0.53, 차이 없음 | +0.98, 차이 없음 | **−1.13 (4/6), 좋음** | −0.79, 차이 없음 |
| Q3 query − Spikformer식 | −0.17, 차이 없음 | −0.22, 차이 없음 | −0.89, 차이 없음 | **−1.26 (4/6), 좋음** |
| Q3 energy / 기준 (2) | 1.08배, 미충족 | 1.11배, 미충족 | 1.20배, 미충족 | 1.43배, **충족**("좋음"이라) |
| Q5 (보고) − query LIF | – | −0.05, 차이 없음 | −0.71, 차이 없음 | −1.08 (5/6), 좋음 |

- Q4 T = N memory − memoryless(LIF): +0.63 %(3/6), 차이 없음. 보고만으로, 다른 neuron − memoryless는 −0.47 ~ +0.58 %로 모두 차이 없음이다.
- Q1 보고만: memoryless끼리는 +0.13 %, 차이 없음이다.
- 칸별 평균 test MSE(H96 / H720): query LIF 0.2925 / 0.4177, f-LIF 0.2930 / 0.4165, population LIF 0.2912 / 0.4135, population f-LIF 0.2890 / 0.4135, memoryless LIF 0.2901 / 0.4160. Spikformer식은 0.2903 / 0.4223이다.
- energy는 바꿔 넣기와 거의 같고(1.01배), B형의 0.83–0.87배다.

**사전 예상과 비교 (20:02):**
- Q1 "ETT 차이 없음": 맞았다.
- Q2 "ETT 차이 없음": population LIF에서 **틀렸다**(좋음, 문턱 근처).
- Q3 "ETT 차이 없음, 기준 (2) 미충족": population f-LIF에서 **틀렸다**(좋음 → 충족).
- Q4 "ETT 차이 없음": 맞았다.

**읽는 법 (탐색, ETTh2 두 칸, seed 3):**
- ETT에서는 query 형태가 key·value 바꿔 넣기와 구별되지 않는다. 10-30 dual-path 결과에서 ETT는 바꿔 넣기와 덧붙이기도 구별하지 못했다(R1 차이 없음). ETT(24 token)는 attention 배치의 차이를 드러내지 못하는 과제로 보인다.
- "좋음" 두 개는 seed 쌍 4/6을 겨우 넘은 문턱 근처 값이고, population 계열에서만 나왔다.
- 이 실험의 주 질문은 CinC다. 바꿔 넣기가 CinC에서 B형보다 2–5점 졌으므로, query 형태가 그 손해를 되찾는지는 CinC 결과로만 판단한다.

**한계:** ETTh2 두 칸, seed 3이다. 비교 상대 run(바꿔 넣기·B형·Spikformer식)은 다른 날·다른 GPU 부하에서 학습됐다. ETT test set은 여러 번 열었다.

**commit:** 이 항목, `forecasting/results/flif-v1-ett-query/{raw.txt, energy_recount.csv, pool_runs.txt}`, `results/flif-v1-query-summary[-energyfix].md`(CinC 미완)를 commit 하고 `exp/nsmt-flif-neo`만 push 한다. tag는 CinC까지 끝난 뒤 붙인다.

---

## 2026-10-31 07:55 KST — 튜닝 1단계 결과: learning rate (ETTh2 H96·H720, 17 설정 × lr 4값, 새 run 306) — **17개 중 15개가 validation으로 기본 lr 5e-4를 골랐다. Neo-mixer 모든 layer f-LIF만 2.5e-4, population LIF만 2e-3을 골랐는데, 둘 다 기본 lr과 test 차이 없음(−0.28 %, +0.11 %). 각자 고른 lr로 비교해도 판정이 바뀐 비교는 0개 → "긍정" 아님, CinC로 넓히지 않음**

**직전 commit:** `dcfdc4811` (query 묶음 ETT 중간 결과).

**실행:**
- query 묶음 ETT에 이어 pool B(4칸)에서 306 run이 10-30 21:17–10-31 07:48:57에 돌았다. 306/306 RESULT, SKIP 0, run 시간 134–2,482 s다.
- sha: `899651dc0` 7개, `dcfdc4811` 299개. 두 commit 사이에는 기록·결과 파일만 바뀌었다.
- pool 기록은 `forecasting/results/flif-v1-ett-tune/pool_runs_lr.txt`다. CinC query pool은 따로 진행 중이다(15개 중 8개 끝).

**요약 스크립트 결함과 수정 (제 실수):**
- 처음 `summarize_tune.py --stage lr`을 돌리자 모든 선택이 "미완"으로 나왔다.
- 원인: RESULT를 읽는 `parse()`가 `layers=1`을 실수 1.0으로 바꾸는데, 스크립트는 기본값과 **문자열**로 비교했다(`'1.0' != '1'`). 그래서 새 run을 전부 버렸다. 사전 고정 때 빈 suite로만 시험해서 이 경로를 확인하지 못했다.
- 숫자로 비교하도록 고쳤다(`same()`). 선택·판정 규칙은 바꾸지 않았다.
- 이어서 다음 단계가 앞 단계의 모델별 선택값 위에서 돌도록 일반화했다(`base_settings`, `STAGE_CONDS`). 일반화 뒤 lr 단계 출력(`results/flif-v1-tune-lr-summary.md`, `selected_lr.json`)이 바이트 단위로 같음을 `cmp`로 확인했다.

**결과 1: lr 값별 test MSE** (ETTh2 H96·H720 칸 평균의 평균, seed 3; **굵게** = validation으로 고른 값; 칸별 값과 validation L1은 `results/flif-v1-tune-lr-summary.md`):

| 설정 | 2.5e-4 | 5e-4 (기본) | 1e-3 | 2e-3 |
|---|---:|---:|---:|---:|
| Spikformer식 | 0.3518 | **0.3563** | 0.3532 | 0.3587 |
| Neo-mixer 모든 layer LIF | 0.3610 | **0.3628** | 0.3632 | 0.3619 |
| Neo-mixer 모든 layer f-LIF | **0.3569** | 0.3582 | 0.3584 | 0.3587 |
| Neo-mixer 모든 layer population LIF | 0.3675 | 0.3695 | 0.3666 | **0.3699** |
| Neo-mixer 모든 layer population f-LIF | 0.3615 | **0.3594** | 0.3637 | 0.3641 |
| B형 LIF / f-LIF | 0.3586 / 0.3536 | **0.3535 / 0.3521** | 0.3529 / 0.3544 | 0.3569 / 0.3547 |
| B형 population LIF / population f-LIF | 0.3526 / 0.3529 | **0.3567 / 0.3545** | 0.3556 / 0.3527 | 0.3549 / 0.3567 |
| [NSMT T=4] LIF / f-LIF | 0.3546 / 0.3545 | **0.3560 / 0.3539** | 0.3552 / 0.3547 | 0.3595 / 0.3538 |
| [NSMT T=4] population LIF / population f-LIF | 0.3511 / 0.3527 | **0.3506 / 0.3542** | 0.3543 / 0.3539 | 0.3573 / 0.3616 |
| query LIF / f-LIF | 0.3522 / 0.3528 | **0.3551 / 0.3548** | 0.3543 / 0.3551 | 0.3583 / 0.3609 |
| query population LIF / population f-LIF | 0.3521 / 0.3499 | **0.3523 / 0.3512** | 0.3552 / 0.3525 | 0.3604 / 0.3548 |

- **validation 차이는 아주 작다.** 고른 값의 validation L1 비율이 기본 lr 대비 0.9917–1.0000이고, lr 4값 사이 차이가 모델마다 1.2 % 이하다(가장 큰 것은 Neo-mixer population LIF 0.9917–1.0039).
- **test MSE의 lr별 차이도 작다.** 한 설정 안에서 최대 2–3 % 정도다. 2.5e-4에서 test MSE가 기본보다 조금 낮은 설정이 여럿이지만(예: Spikformer식 0.3518 대 0.3563), validation은 그 값을 고르지 않았다. 사전 고정대로 선택에는 validation만 쓴다.

**결과 2: 판정** (2칸 규칙: R ≤ −1 %이고 seed 쌍 4/6 이상이면 "좋음")
- **판정 1 (고른 lr − 기본 lr):** Neo-mixer 모든 layer f-LIF(2.5e-4) R −0.28 %(3/6), population LIF(2e-3) R +0.11 %(4/6)로 둘 다 차이 없음이다. 나머지 15개는 기본 lr을 골랐다.
- **판정 2 (기본 lr끼리 대 각자 고른 lr끼리):** 28개 비교 중 판정이 바뀐 것은 0개다.
  - 고른 lr이 기본과 다른 두 설정의 Spikformer식 대비 R은 f-LIF +0.55 → +0.27 %, population LIF +3.89 → +3.98 %다. 판정은 각각 차이 없음, 나쁨으로 그대로다.
- 2칸 기준의 기존 판정(참고, 기본 lr):
  - Spikformer식 대비: B형 f-LIF −1.17 %(좋음), [NSMT T=4] population LIF −1.33 %(좋음), query population f-LIF −1.26 %(좋음). Neo-mixer 모든 layer LIF +1.85 %, population LIF +3.89 %는 나쁨이다.
  - R1(바꿔 넣기 − 덧붙이기) population LIF −1.58 %(좋음)이고, 나머지는 차이 없음이다.
- **"긍정" 규칙(사전 고정): 아니다.** 판정 1 "좋음"도, 판정 2 변화도 없다. 따라서 learning rate 단계는 CinC로 넓히지 않는다.
- **energy:** 위 판정 2의 기준 (2) 값은 아직 바로잡지 않은 energy로 계산했다. `energy_recount_ett.py --suite flif-v1-ett-tune`(234개)이 진행 중이다. 긍정 여부는 energy와 무관하다. 고른 lr이 기본과 다른 두 설정은 test 판정이 "차이 없음"과 "나쁨"이라, 기준 (2)가 바뀌려면 energy 비가 0.5배를 넘나들어야 하는데 두 lr에서 energy 비가 같다(0.12, 0.22). 재계산이 끝나면 `results/flif-v1-tune-lr-summary-energyfix.md`를 덧붙인다.

**사전 예상과 비교 (10-30 20:02):** "5e-4는 Spikformer식에 거의 최적": 맞았다. "spikeDE neuron을 쓰는 일부는 다른 lr을 고름": Neo-mixer 두 개만 맞았다(dual-path Neocortex는 모두 기본). "판정 1 좋음 0–2개, 판정 2 대부분 그대로": 맞았다(0개, 0개).

**읽는 법 (탐색, ETTh2 두 칸, seed 3):**
- 지금까지의 ETT 비교는 lr 선택 때문에 불공정하지 않았다. 모델마다 validation으로 고른 lr을 써도 결론이 같다.
- lr에 따른 test 변화(최대 2–3 %)는 모델 간 차이(대부분 ±1–2 %)와 비슷한 크기다. 그래서 seed 3개로 "어느 lr이 더 좋다"를 말할 수는 없다.
- CinC의 lr은 이 결과로 판단하지 않는다(규칙상 넓히지 않음). CinC 비교의 lr 공정성은 별도 질문으로 남는다.

**commit / tag:** 이 항목, `forecasting/results/flif-v1-ett-tune/{raw.txt, pool_runs_lr.txt, selected_lr.json}`, `results/flif-v1-tune-lr-summary.md`, 고친 `summarize_tune.py`를 commit 한다. annotated tag `exp/nsmt-flif-neo-20261031-lr`(learning rate 단계 완료)를 붙이고, `exp/nsmt-flif-neo`와 이 tag만 push 한다.

---

## 2026-10-31 07:55 KST — 사전 고정: 튜닝 2단계 Neo-mixer 방향당 layer 수 (ETTh2 H96·H720, Neo-mixer 모든 layer 4종 × layer {2, 3, 4}, 새 run 72) — 각자 1단계에서 고른 lr 위에서; smoke 1/1

**직전 commit:** 위 항목(learning rate 결과, tag `exp/nsmt-flif-neo-20261031-lr`).

**설정:**
- `mixall_<lif|flif|pop_lif|pop_flif>_bidir`(neuron이 모든 layer에 있는 Neo-mixer)의 방향당 Neocortex layer 수(`--time_layers`)를 {1(ETTh2 기본), 2, 3, 4}로 바꾼다.
- lr은 1단계 선택값이다(`selected_lr.json`): LIF 5e-4, f-LIF 2.5e-4, population LIF 2e-3, population f-LIF 5e-4. 나머지는 기본(reset spikede, α 0.5)이다.
- layer 1은 기존 run을 다시 쓴다(LIF·population f-LIF는 10-29 `flif-v1-ett-nall`, f-LIF·population LIF는 1단계의 해당 lr run).
- 새 run은 4 × 3 × 2칸 × seed 3 = **72**개, suite `flif-v1-ett-tune`이다.
- 다른 모델(Spikformer식, dual-path)의 layer 수는 바꾸지 않는다. 사용자가 고른 항목이 Neo-mixer뿐이다.

**코드:**
- `summarize_tune.py --stage layers`: 표는 Neo-mixer 4종 × layer 값(validation L1·test MSE)이다. 선택·판정 1·판정 2 규칙은 1단계와 같다. 판정 2는 각 Neo-mixer − Spikformer식(기준 (2))과 W4(모든 layer f-LIF − 모든 layer LIF)다.
- `scripts/make_queue_tune.sh smoke_layers|layers`: `selected_lr.json`에서 lr을 읽는다.
- 빈 단계로 돌렸을 때 layer 1 열이 각자의 lr run으로 채워짐을 확인했다(f-LIF 0.2931 / 0.4206, population LIF 0.3049 / 0.4348).

**"긍정" 규칙:** 1단계와 같다. 어느 설정이든 고른 layer 수가 기본보다 test에서 "좋음"이거나, 판정 2가 하나라도 바뀌면 CinC로 넓힌다. 그때는 긍정인 설정만, 기본 대 고른 layer 수로, fold 0, 90 epoch, seed 3이며, 사전 고정 기록을 따로 쓴다.

**사전 예상:**
- ETTm2 기본이 2층이므로 ETTh2에서도 2층을 고르는 설정이 있을 것이다.
- Neo-mixer는 attention 없이 T = N neuron으로만 token을 섞으므로, 깊이가 늘면 먼 token 정보 전달이 나아질 수 있다. 다만 ETT 24 token에서는 효과가 작아 판정 1 "좋음"은 0–1개일 것이다.
- Spikformer식 대비 판정(LIF·population LIF 나쁨)이 바뀔 가능성은 낮다.

**smoke:** 1/1(07:52:49–07:54:57, `LR=0.0005 LAYERS=4 COND=mixall_pop_flif_bidir`, ETTh2 H96, 1 epoch, seed 42; `forecasting/results/smoke-tune-ett-20261031/raw.txt`). `logargs.txt`는 `time_num_layers=4`, `lr=0.0005`, `neuron_scope=all`이고, parameter 수가 같은 설정 1층 run(0.161984 M)에서 0.188864 M로 늘었다(방향마다 3층 추가와 맞음). tag `mixall_pop_flif_bidir_lr0.0005_L4_rspikede_a0.5`, RESULT `layers=4`다.

**실행:** NSMT/에서 tmux `flif_layers`로 `bash scripts/gpu_pool2.sh nsmt_flif_v1/classification/scripts/queues/tune-layers-20261031.txt 0,1,2,3`(4칸)을 돌린다. CinC query pool(4칸)과 함께 돈다. 끝나는 시각은 어림하지 않는다.

**한계:** ETTh2 두 칸, seed 3이다. layer 수는 1단계에서 고른 lr 위에서만 고른다(lr과 layer 수를 함께 찾지 않음). ETT test set은 여러 번 열었다.

**commit:** 이 항목과 `make_queue_tune.sh`, smoke 결과를 commit 하고 `exp/nsmt-flif-neo`만 push 한 뒤 pool을 시작한다.

---

## 2026-10-31 08:00 KST — 보충: 튜닝 1단계(learning rate) 판정 2의 energy를 바로잡은 값으로 다시 계산 — **고른 lr·판정·"긍정 아님"은 그대로. Neo-mixer 모든 layer population f-LIF의 Spikformer식 대비 energy가 0.46 → 0.97배가 되어 기준 (2)가 "충족" → "미충족"(기본 lr·고른 lr 모두 같아 '판정 변화'는 아님)**

**직전 commit:** `847c2f6f2` (learning rate 결과와 layer 수 단계 사전 고정, tag `exp/nsmt-flif-neo-20261031-lr`).

- `energy_recount_ett.py --suite flif-v1-ett-tune`이 07:59에 끝났다. 306 run 중 T_h 평균 head를 쓰는 234개를 다시 셌고, 점검을 모두 통과했다(재계산 MSE = 기록, head 입력 0/1, head MAC = syops). 결과는 `forecasting/results/flif-v1-ett-tune/energy_recount.csv`이며 tag 열을 포함한다.
- `summarize_tune.py --stage lr --energy_fix` → `results/flif-v1-tune-lr-summary-energyfix.md`, `selected_lr_energyfix.json`. 선택은 validation만 쓰므로 `selected_lr.json`과 같다(확인).
- **기준 (2) (Spikformer식 대비, 바로잡은 energy, 기본 lr = 고른 lr에서 같음):**
  - 충족: Neo-mixer 모든 layer f-LIF(R +0.55 %, 0.25배), B형 f-LIF("좋음", 1.33배), [NSMT T=4] population LIF("좋음", 1.19배), query population f-LIF("좋음", 1.43배).
  - 나머지는 미충족이다. Neo-mixer 모든 layer는 LIF 0.18배(나쁨), population LIF 0.46배(나쁨), population f-LIF 0.97배다. dual-path 세 형태는 1.07–1.64배다.
  - 앞 항목의 바로잡지 않은 값 가운데 Neo-mixer 모든 layer population f-LIF "충족"(0.46배)은 Spikformer식 head를 과다하게 센 결과였다. 이 보충의 값으로 대신한다.
- 판정 1, 판정 2의 판정 변화(0개), "긍정 아님"은 바뀌지 않는다.

**commit:** 이 항목, `energy_recount.csv`, energyfix 요약·선택 파일을 commit 하고 `exp/nsmt-flif-neo`만 push 한다.

---

## 2026-10-31 08:10 KST — 구현·점검 (학습 없음): 튜닝 3단계 spikeDE neuron reset 방식(`--neo_reset spikede|subtract|zero`) — 기존 경로 비트 동일 11/11, 점검 c46·c50·c51·c52 통과, smoke 3/3; 사전 고정은 layer 수 단계 결과(선택값) 뒤에 따로 쓴다. 구현 중 30초 동안 새 run이 죽을 수 있는 결함을 만들었다가 고쳤다(그 사이 시작한 run 없음)

**직전 commit:** `2afc97854` (learning rate 단계 energy 보충).

**왜:** 사용자 10-30 결정의 세 번째 튜닝 항목이다("spikeDE neuron의 reset 방식 중 적합한 것을 선택"). 10-29 결과에서 spikingjelly → spikeDE LIF 구현 교체만으로 0.4–2.3 % 손해가 났고, 차이 후보 중 하나가 reset이다. spikingjelly는 발화 뒤 막전위를 0으로 되돌리고, spikeDE는 F에 −θ·s/τ를 넣는다. Euler h = 1, τ = 2이면 문턱의 절반만 뺀다.

**정의 (발화한 step에서 막전위를 얼마나 떨어뜨리는가로 통일):**
- `spikede`(기본, 지금과 같음): F_t = drift_t − θ·s_t/τ.
- `subtract`: 갱신 뒤 막전위에서 정확히 θ를 뺀다. v_{t+1} = v_pre − θ·s_t.
- `zero`: 갱신 뒤 막전위를 정확히 0으로 만든다. v_{t+1} = v_pre·(1 − s_t). spikingjelly hard reset과 같고, 발화 판정은 spike를 detach해 기울기를 끊는다(detach_reset).
- 공통: 발화 판정은 세 방식 모두 spikeDE의 look-ahead H(v + drift − θ)다.
- f-LIF(pred)는 v_{t+1} = Σ_j b_{t−j} F_j이므로, 떨어뜨린 양을 b_0로 나눠 저장된 F_t에서도 빼서 이후 step의 이력 합이 맞게 한다.
- population(soma 있음)은 가지가 reset하지 않고 soma가 원래 θ를 빼므로, `subtract`는 기본과 같은 모델이다. `zero`만 soma를 0으로 되돌린다.
- gl 해법과 Selective 계열은 기본값 외를 거부한다.

**코드 (기본값에서 기존 경로 비트 동일):**
- `classification/neurons.py`(v3 사본; 머리말에 변경 사실을 적음):
  - `LIFNeuron(reset=…)`, `reset_gain()`(Euler h, pred b_0), `_apply_reset()`(forward 루프에서 integrate 뒤 호출, 'spikede'면 아무것도 안 함).
  - `rhs`: 'spikede'가 아니면 reset 항을 넣지 않는다.
  - `Soma(reset='subtract'|'zero')`, `PopulationFLIF`가 soma에 전달한다.
- `classification/layers.py` `build_neo_neuron(reset=)`, `neo_mixer.py` `NeoMixer(neo_reset=)`, `model.py`(Neocortex neuron), `load_model.py`, `config.py` `--neo_reset`(폴더 접미사 `_rst<mode>`).
- `forecasting/scripts/run_ett_tune.sh`는 `RESET`이 spikede가 아니면 `--neo_reset`을 붙인다(10-30에 미리 넣어 둠).
- `classification/summarize_tune.py --stage reset`(16 설정, population은 spikede/zero만; 방식별 전체 평균 validation을 보고), `scripts/make_queue_tune.sh smoke_reset|reset`(앞 두 단계의 선택값을 읽음, 144 run).
- 일반화 뒤에도 lr 단계 출력이 바이트 단위로 같다(`cmp`).

**사고 (제 실수):**
- 처음에는 neuron에 문자열 속성 `self.reset`을 붙였다. 그런데 spikingjelly `functional.reset_net`은 모든 모듈의 `m.reset()`을 호출하므로, spikeDE neuron이 있는 모델은 `reset_net`에서 `TypeError: 'str' object is not callable`로 죽는다.
- 비트 동일 점검이 첫 실행에서 이 오류를 냈다. 08:02:36 수정 후 08:03:07에 속성 이름을 `reset_mode`로 바꿔 고쳤다.
- 그 31초 동안 두 pool(layer 수 단계, CinC query)에서 시작한 run은 없었다. 직전 시작은 07:55:37·07:42:17이고, 다음 시작은 고친 뒤다. 두 suite에 새 SKIP도 없다. 영향받은 run은 없다.
- 교훈: 돌고 있는 pool이 불러 쓰는 모듈을 고칠 때는 모듈 속성 이름이 프레임워크 규약(spikingjelly의 `reset`, `step_mode` 등)과 겹치지 않는지 먼저 본다.

**점검:**
- **기존 경로 비트 동일:** 10-30에 저장한 실제 checkpoint 11개(ETT forecaster 8개, CinC 분류 모델 3개)로 다시 확인했다. 평가 출력, 학습 모드 출력, 기울기, 초기값이 11/11 같다.
- **c52 (새, 통과):**
  - (a) LIF(Euler)와 f-LIF(pred, α 0.5)를 직접 쓴 기준 루프와 비교했다. 세 방식 모두 spike가 같고 막전위 차이가 0이며, `zero`는 모든 spike 뒤 막전위가 정확히 0이다.
  - (b) α = 1 f-LIF == LIF가 세 방식 모두에서 성립한다.
  - (c) population soma는 `zero`가 spike 뒤 정확히 0이고, `subtract`는 기본과 비트 동일하다.
  - (d) Neo-mixer 모든 layer(f-LIF 5개, population f-LIF 5개 neuron)와 dual-path Neocortex(B형·바꿔 넣기·query) 모두에서 옵션이 모든 spikeDE neuron(과 soma)에 들어가고 출력이 유한하다.
  - Selective·gl은 거부되고, 폴더 접미사는 `_rstzero`다.
- **c46·c50·c51 재통과.**
- **smoke:** 3/3(08:06:55–08:09:39, ETTh2 H96, 1 epoch, seed 42, `forecasting/results/smoke-tune-ett-20261031/raw.txt`): `RESET=zero mixall_lif_bidir`, `RESET=subtract nsmt4q_flif`, `RESET=zero spkneo_pop_flif`. `logargs.txt`에 `neo_reset`이 의도대로 들어갔고, 폴더 접미사 `_rstzero`·`_rstsubtract`, RESULT `reset=` 값이 맞다.

**다음:** layer 수 단계(72 run)가 끝나면 선택값을 기록한다. 그 위에서 reset 단계(144 run)를 사전 고정한다. 규칙은 1·2단계와 같은 선택·판정·"긍정" 규칙이고, 방식별 전체 평균 validation을 함께 본다.

**commit:** 이 항목과 위 코드, `results/checks/check_cls_c46_c52_20261031.txt`, smoke 결과를 commit 하고 `exp/nsmt-flif-neo`만 push 한다.

---

## 2026-10-31 09:24 KST — query 묶음 결과 (CinC 15 + ETT 30 run): Neocortex를 attention **query**로 — **CinC에서 key·value 바꿔 넣기보다 neuron 4종 모두 좋음(+2.33 ~ +5.84 %p, 3/3 seed). B형(덧붙이기)보다 f-LIF·population LIF·population f-LIF가 좋음(+1.00 ~ +1.23 %p), LIF는 차이 없음. Spikformer식 대비 population LIF +1.71 %p, population f-LIF +1.57 %p 좋음(3/3, energy 1.21·1.38배). population LIF 66.60 %는 이 작업의 CinC fold 0 최고 점수. 다만 T = N memory 효과(LIF memory − memoryless)는 +0.36 %p로 차이 없음. ETT는 모든 주 비교 차이 없음**

**직전 commit:** `40776c7fe` (reset 방식 구현·점검). 사전 고정은 10-30 20:02 항목(`899651dc0`)이고, ETT 부분은 10-30 21:26 중간 항목(`dcfdc4811`)에 있다.

**실행:**
- CinC 15 run(`nsmt4q_<lif|flif|pop_lif|pop_flif>`, `nsmt4q_lif_nomem` × fold 0 × seed 42 / 7 / 2026, 90 epoch)이 pool A(4칸)에서 10-30 20:02:58–10-31 09:21:45에 돌았다.
- 15/15 RESULT, SKIP 0이다. run 시간은 1,180–32,374 s(memoryless 약 0.3 h, LIF 1.2 h, f-LIF 2.4 h, population 2.9–9.0 h)다. 다른 대화의 CinC 약 10개와 GPU를 같이 썼다.
- sha: `899651dc0` 4개, `dcfdc4811` 8개, `40776c7fe` 3개(memoryless, reset 옵션 commit 뒤 시작). 그 사이 바뀐 학습 코드는 reset 옵션뿐이고, 기본값에서 비트 동일함을 실제 checkpoint 11개로 확인했다(10-31 08:1x 항목). 31초 결함 구간에 시작한 run은 없다.
- 결과: `classification/results/flif-v1-rhythm-query-cinc/{raw.txt, pool_runs.txt}`.
- 요약: `summarize_query.py [--energy_fix]` → `results/flif-v1-query-summary[-energyfix].md`. ETT 부분은 21:26 항목과 같다.

### 결과 (A − B, seed 42 / 7 / 2026; CinC는 %p, ETT는 R %; ✓ 좋음, ✗ 나쁨)

**CinC 평균** (fold 0, 90 epoch, test; 괄호는 macro-F1 = 네 부류 F1 평균):

| 모델 | LIF | f-LIF | population LIF | population f-LIF | memoryless LIF |
|---|---|---|---|---|---|
| **query** (Neocortex q, Hippocampus k·v) | 65.30 (60.22) | 65.25 (60.30) | **66.60 (61.52)** | 66.47 (61.05) | 64.94 (60.43) |
| 바꿔 넣기 [NSMT 해마만 T=4] | 62.97 (55.24) | 60.26 (54.99) | 63.51 (55.71) | 60.63 (55.44) | 59.12 (51.58) |
| 덧붙이기 B형 | 65.49 (60.90) | 64.25 (59.42) | 65.38 (60.23) | 65.28 (60.47) | 66.04 (61.48) |
| Spikformer식 | 90 epoch 64.89 (60.26), 30 epoch 65.60 (61.94) | | | | |

query energy는 143.5–180.1 µJ다. Spikformer식 @90 대비 1.13–1.38배, B형 대비 0.86–0.91배, 바꿔 넣기 대비 1.02–1.07배다.

**사전 고정 비교:**

| 비교 | CinC | ETT ETTh2 2칸 |
|---|---|---|
| **Q1 query − 바꿔 넣기 (주)** | LIF +2.33 ✓(+2.70 / +1.82 / +2.48), f-LIF +4.99 ✓, population LIF +3.10 ✓, population f-LIF +5.84 ✓ — 넷 다 3/3 | 넷 다 차이 없음(−0.83 ~ +0.45) |
| Q1 (보고) memoryless끼리 | +5.82 ✓ | +0.13 |
| **Q2 query − B형** | LIF −0.19, f-LIF **+1.00 ✓**, population LIF **+1.23 ✓**, population f-LIF **+1.19 ✓** (각 2/3 seed) | population LIF −1.13 ✓, 나머지 차이 없음 |
| **Q3 query − Spikformer식** | LIF +0.41, f-LIF +0.35, population LIF **+1.71 ✓**(+0.22 / +1.53 / +3.38), population f-LIF **+1.57 ✓**(+1.25 / +1.27 / +2.20) | population f-LIF −1.26 ✓, 나머지 차이 없음 |
| Q3 energy / 기준 (2) | 1.13 / 1.15 / 1.21 / 1.38배; population 둘만 "좋음"이라 충족 | 1.08–1.43배; population f-LIF만 충족 |
| **Q4 T = N memory − memoryless (LIF, 주)** | +0.36 (+1.22 / −0.46 / +0.32), 차이 없음 | +0.63, 차이 없음 |
| Q4 (보고) 다른 neuron − memoryless LIF | f-LIF +0.31; population LIF +1.66 ✓, population f-LIF +1.53 ✓ | 모두 차이 없음 |
| Q5 (보고) − query LIF | f-LIF −0.05; population LIF +1.30 ✓, population f-LIF +1.17 ✓ | population f-LIF −1.08 ✓, 나머지 차이 없음 |

**사전 예상과 비교 (10-30 20:02):**
- Q1 "CinC 좋음": 맞았다(넷 다, 예상보다 크게).
- Q2 "CinC 차이 없음 또는 나쁨": **틀렸다**(세 neuron에서 B형보다 좋음).
- Q3 "CinC 차이 없음 또는 나쁨, 기준 (2) 미충족": population 둘에서 **틀렸다**(좋음 → 충족).
- Q4 "CinC 좋음(바꿔 넣기처럼 Neocortex가 필수 경로)": **틀렸다**(LIF 차이 없음).
- ETT 예상은 Q1·Q4 맞음, Q2·Q3는 population 하나씩 틀림(21:26 항목).

### 읽는 법 (탐색, CinC fold 0, seed 3)
- **key·value를 Hippocampus에 남기고 Neocortex가 query만 맡으면, 바꿔 넣기의 손해가 사라지고 그 이상이 된다.** 10-30 결과의 가설("바꿔 넣기의 손해는 Hippocampus token 내용을 잃어서")과 맞는다. query 형태는 B형의 Hippocampus 자기 q 대신 Neocortex 상태로 "무엇을 읽을지"를 정한다. 그런데 B형보다 같거나 좋고, energy는 B형의 0.86–0.91배다.
- **population neuron에서 가장 좋다.** query 안에서 population LIF·f-LIF는 LIF보다 +1.30·+1.17 %p 높다(3/3). 바꿔 넣기·B형에서는 population의 이점이 없거나 작았다. f-LIF는 LIF와 같다(−0.05). 분수 차수의 이득은 여기서도 보이지 않는다.
- **memory 자체의 몫은 아직 가르지 못했다.** LIF의 memory − memoryless는 +0.36 %p로 차이 없다. population − memoryless LIF(+1.66 / +1.53)에는 neuron 종류 차이(τ 4·8·16·32 가지)와 memory가 섞여 있다. population memoryless control이 없어서 둘을 나눌 수 없다.
- **Spikformer식보다 좋다는 판정은 baseline 선택에 민감하다.** 사전 고정 baseline은 90 epoch Spikformer식(64.89)이다. 30 epoch Spikformer식(65.60, 그 모델의 더 나은 학습 예산)과 비교하면 population LIF는 +1.00 %p, population f-LIF +0.87 %p다(보고만; seed 짝 판정은 하지 않음). macro-F1은 61.52 / 61.05로 30 epoch Spikformer식 61.94보다 낮다.
- **ETT에서는 형태 차이가 드러나지 않는다.** dual-path 묶음과 같다.

**한계:** CinC fold 하나, seed 3이다(test 기록 구성만으로 ±2 %p 안팎 흔들림). Q2·Q3의 "좋음"은 2/3–3/3 seed다. B형·바꿔 넣기·Spikformer식 run은 다른 날·다른 GPU 부하에서 학습됐다. population memoryless control이 없다. energy는 연산 수 기반 추정이다.

**다음 후보 (사용자 결정 필요):**
1. query 형태 population의 CinC fold 1–4 확인. 보고서가 말한 "fold 하나는 ±2 %p" 문제를 피하는 방법이다.
2. population memoryless control(`nsmt4q_pop_lif_nomem`, `nsmt4q_pop_flif_nomem`)로 memory 몫 가르기.
3. 진행 중인 튜닝(layer 수 → reset → α)의 dual-path 단계에 query 형태가 이미 들어 있다.

**commit / tag:** 이 항목, CinC `raw.txt`·`pool_runs.txt`, 갱신한 `results/flif-v1-query-summary[-energyfix].md`를 commit 한다. annotated tag `exp/nsmt-flif-neo-20261031-query`(query 묶음 완료)를 붙이고, `exp/nsmt-flif-neo`와 이 tag만 push 한다.

---

## 2026-10-31 10:03 KST — 튜닝 2단계 결과: Neo-mixer 방향당 layer 수 (ETTh2 H96·H720, 4종 × layer {1, 2, 3, 4}, 새 run 72) — **네 neuron 모두 validation으로 기본 1층을 골랐다(층을 늘린 validation 차이 0.09–0.44 %). 판정 변화 0개 → "긍정" 아님, CinC로 넓히지 않음.** 보고만: 고른 lr 위에서 Neo-mixer 모든 layer f-LIF − LIF −1.54 %(좋음, 5/6)

**직전 commit:** `8f3531ba7` (query 묶음 결과, tag `exp/nsmt-flif-neo-20261031-query`). 사전 고정은 10-31 08:0x 항목(`847c2f6f2`)이다.

**실행:**
- 72 run이 07:55:37–10:01에 돌았다. 처음에는 pool 하나(4칸)였고, CinC query가 끝난 09:22부터 같은 대기열에 두 번째 pool(4칸)을 붙였다. pool은 대기열에서 작업을 꺼낼 때 잠금을 걸어 두 pool이 같은 줄을 꺼내지 않는다.
- 72/72 RESULT, SKIP 0, run 시간 213–1,338 s다.
- pool 기록은 `forecasting/results/flif-v1-ett-tune/pool_runs_layers.txt`(두 pool 기록을 이어 붙임)다.
- energy: `energy_recount_ett.py --suite flif-v1-ett-tune --missing_only`로 Neo-mixer run의 행을 더했다. Neo-mixer head는 0/1을 받으므로 다시 세지 않고 기록값을 쓴다. 점검을 통과했다.
- 요약: `summarize_tune.py --stage layers [--energy_fix]` → `results/flif-v1-tune-layers-summary[-energyfix].md`, `selected_layers.json`.

**결과** (test MSE, H96 / H720 칸 평균; lr은 1단계 선택값: LIF·population f-LIF 5e-4, f-LIF 2.5e-4, population LIF 2e-3; **굵게** = 고른 값):

| Neo-mixer 모든 layer | 1층 (기본) | 2층 | 3층 | 4층 | validation 비율 (2 / 3 / 4층, 1층 = 1) |
|---|---|---|---|---|---|
| LIF | **0.2963 / 0.4293** | 0.3000 / 0.4273 | 0.2967 / 0.4260 | 0.2971 / 0.4265 | 1.0016 / 1.0026 / 1.0010 |
| f-LIF | **0.2931 / 0.4206** | 0.2943 / 0.4200 | 0.2921 / 0.4218 | 0.2896 / 0.4191 | 1.0021 / 1.0020 / 1.0036 |
| population LIF | **0.3049 / 0.4348** | 0.3048 / 0.4349 | 0.3042 / 0.4367 | 0.3048 / 0.4403 | 1.0036 / 1.0017 / 1.0044 |
| population f-LIF | **0.2949 / 0.4239** | 0.2950 / 0.4229 | 0.2972 / 0.4267 | 0.3019 / 0.4305 | 1.0009 / 1.0022 / 1.0039 |

- **판정 1:** 네 설정 모두 기본(1층)을 골랐다.
- **판정 2 (변화 0개):**
  - Spikformer식 대비: LIF +1.85 %(나쁨, 0.18배), f-LIF +0.27 %(차이 없음, 0.25배, 기준 (2) 충족), population LIF +3.98 %(나쁨, 0.46배), population f-LIF +0.97 %(차이 없음, 0.97배, 미충족).
  - W4 모든 layer f-LIF − LIF: −1.54 %(seed 쌍 5/6, 좋음, energy 1.42배).
- **"긍정": 아니다.** CinC로 넓히지 않는다.
- **보고만 (test를 본 뒤의 관찰, 선택에는 쓰지 않음):** f-LIF는 4층에서 test가 가장 낮다(0.2896 / 0.4191). 그러나 validation은 1층이 가장 낮았다.
- **W4 "좋음"의 출처:** W4는 2칸·고른 lr 기준이다. f-LIF가 2.5e-4를 고른 효과가 포함돼 있다. 10-30 4칸·기본 lr 기준 W4(3칸)는 −0.34 %로 차이 없음이었다.

**사전 예상과 비교:** "ETTh2에서도 2층을 고르는 설정이 있음": **틀렸다**(모두 1층). "판정 1 좋음 0–1개, Spikformer식 대비 판정 변화 가능성 낮음": 맞았다.

**읽는 법 (탐색):** ETTh2(24 token)에서는 Neo-mixer를 깊게 해도 validation이 나아지지 않는다. Spikformer식과의 차이(LIF·population LIF 나쁨)는 층 수 때문이 아니다.

**commit / tag:** 이 항목, `forecasting/results/flif-v1-ett-tune/{raw.txt, energy_recount.csv, pool_runs_layers.txt, selected_layers[_energyfix].json}`, `results/flif-v1-tune-layers-summary[-energyfix].md`를 commit 한다. annotated tag `exp/nsmt-flif-neo-20261031-layers`를 붙이고, `exp/nsmt-flif-neo`와 이 tag만 push 한다.

---

## 2026-10-31 10:04 KST — 사전 고정: 튜닝 3단계 spikeDE neuron reset 방식 (ETTh2 H96·H720, spikeDE neuron을 쓰는 16 설정, 새 run 144) — 1·2단계 선택값 위에서; 구현·점검·smoke는 08:1x 항목(`40776c7fe`)

**직전 commit:** 위 항목(layer 수 결과, tag `exp/nsmt-flif-neo-20261031-layers`).

**설정:**
- spikeDE neuron을 쓰는 16 설정이다. Neo-mixer 모든 layer 4종, B형 4종, [NSMT 해마만 T=4] 4종, query 4종(dual-path는 Neocortex neuron).
- 방식은 `--neo_reset` ∈ {spikede(기본), subtract, zero}다.
  - population은 soma가 원래 θ를 빼므로 `subtract`가 기본과 같은 모델이다. 그래서 spikede와 zero만 비교한다.
- base는 1단계 lr 선택(Neo-mixer f-LIF 2.5e-4, population LIF 2e-3, 나머지 5e-4)과 2단계 layer 선택(모두 1층), α 0.5다.
- 기본(spikede)은 기존 run을 다시 쓴다.
- 새 run은 (LIF·f-LIF 8 설정 × 2 + population 8 설정 × 1) × 2칸 × seed 3 = **144**개, 대기열 `scripts/queues/tune-reset-20261031.txt`(`make_queue_tune.sh reset`)다.

**판정 (사전 고정, `summarize_tune.py --stage reset` docstring):**
- 선택: 모델마다 validation L1의 칸별 기본 대비 비율 평균이 가장 낮은 방식이다.
- 판정 1: 고른 방식 − 기본(test, 2칸 규칙: R ≤ −1 %이고 seed 쌍 4/6).
- 판정 2: 각 설정 − Spikformer식(기준 (2), energy는 다시 센 값), R1 바꿔 넣기 − 덧붙이기, Q1 query − 바꿔 넣기, Q2 query − 덧붙이기, W4 Neo-mixer f-LIF − LIF를 기본끼리와 각자 고른 방식끼리 적는다.
- "긍정" 규칙(CinC 확장 조건)은 1·2단계와 같다.
- 보고: 모든 spikeDE neuron에 하나의 방식을 쓰는 것이 목적이므로, 방식별 전체 평균 validation 비율(LIF·f-LIF 설정 묶음, population 설정 묶음)을 함께 적는다.

**사전 예상:**
- Neo-mixer 모든 layer LIF·f-LIF는 `zero`를 고를 것이다. 10-29 구현 몫(spikingjelly hard reset → spikeDE θ/τ)이 +1.0 ~ +2.3 %였다. 그 경우 Neo-mixer LIF의 Spikformer식 대비 "나쁨"(+1.85 %)이 차이 없음으로 바뀔 수 있어 "긍정"일 가능성이 있다.
- dual-path Neocortex는 방식 차이가 작아 대부분 기본을 고를 것이다.
- population soma `zero`는 차이 없음일 것이다.

**실행:** NSMT/에서 tmux 두 개(`flif_reset`, `flif_reset2`)로 같은 대기열에 `bash scripts/gpu_pool2.sh nsmt_flif_v1/classification/scripts/queues/tune-reset-20261031.txt 0,1,2,3`을 각각 띄운다(합 8칸). 다른 대화의 작업과 GPU를 나눠 쓴다. 끝나는 시각은 어림하지 않는다.

**한계:** ETTh2 두 칸, seed 3이다. 방식은 앞 단계 선택값 위에서만 고른다. ETT test set은 여러 번 열었다.

**commit:** 위 항목과 함께 commit 하고 push 한 뒤 pool을 시작한다.

---

## 2026-10-31 11:50 KST — 튜닝 3단계 결과: spikeDE neuron reset 방식 (ETTh2 H96·H720, 16 설정, 새 run 144) — **"긍정"(튜닝에서 처음). Neo-mixer 모든 layer LIF가 `zero`(0으로 되돌리기)를 골랐고 기본보다 test −2.10 %(6/6 쌍, 좋음). 그 결과 Spikformer식 대비 "나쁨"(+1.85 %)이 "차이 없음"(−0.30 %, energy 0.18배, 기준 (2) 충족)으로 바뀜. 방식별 전체 평균 validation도 `zero`가 가장 낮음. 판정 2가 바뀐 8개 중 다수는 문턱 근처**

**직전 commit:** `59a2ef1b1` (layer 수 결과·reset 사전 고정, tag `exp/nsmt-flif-neo-20261031-layers`).

**실행:**
- 144 run이 같은 대기열을 나눈 두 pool(합 8칸)에서 10:03:23–11:45에 돌았다. 144/144 RESULT, SKIP 0, run 시간 192–615 s다.
- pool 기록은 `forecasting/results/flif-v1-ett-tune/pool_runs_reset.txt`다.
- energy: `energy_recount_ett.py --suite flif-v1-ett-tune --missing_only`로 dual-path run을 다시 셌다(누적 342개, 점검 모두 통과).
- 요약: `summarize_tune.py --stage reset [--energy_fix]` → `results/flif-v1-tune-reset-summary[-energyfix].md`, `selected_reset[_energyfix].json`. 선택은 두 판에서 같다.

**결과 1: 선택** (validation L1의 기본(spikede) 대비 비율, 칸 평균; 굵게 = 고른 값):

| 설정 | spikede | subtract | zero | 고른 값 | 판정 1 (고른 값 − 기본, test) |
|---|---:|---:|---:|---|---|
| Neo-mixer 모든 layer LIF | 1.0000 | 0.9974 | **0.9951** | zero | **−2.10 % (6/6), 좋음** |
| Neo-mixer 모든 layer f-LIF | 1.0000 | 0.9996 | **0.9983** | zero | −0.85 % (6/6), 차이 없음 |
| Neo-mixer 모든 layer population LIF | **1.0000** | – | 1.0008 | spikede | (기본) |
| Neo-mixer 모든 layer population f-LIF | 1.0000 | – | **0.9970** | zero | +0.06 %, 차이 없음 |
| B형 LIF / f-LIF | 1.0000 / 1.0000 | 1.0000 / **0.9981** | **0.9983** / 0.9989 | zero / subtract | −0.01 % / +0.47 %, 차이 없음 |
| B형 population LIF / population f-LIF | 1.0000 / **1.0000** | – | **0.9995** / 1.0013 | zero / spikede | −0.12 %, 차이 없음 / (기본) |
| [NSMT T=4] LIF / f-LIF | 1.0000 / 1.0000 | 1.0000 / 1.0004 | **0.9975 / 0.9987** | zero / zero | −0.08 % / −0.92 %, 차이 없음 |
| [NSMT T=4] population LIF / population f-LIF | 1.0000 / **1.0000** | – | **0.9992** / 1.0007 | zero / spikede | −0.09 %, 차이 없음 / (기본) |
| query LIF / f-LIF | 1.0000 / 1.0000 | **0.9975** / 1.0004 | 0.9976 / **0.9989** | subtract / zero | −0.22 % / −0.48 %, 차이 없음 |
| query population LIF / population f-LIF | 1.0000 / 1.0000 | – | **0.9993 / 0.9997** | zero / zero | +0.61 % / +0.40 %, 차이 없음 |
| (보고) 전체 평균, LIF·f-LIF 8 설정 | 1.0000 | 0.9992 | **0.9979** | | |
| (보고) 전체 평균, population 8 설정 | 1.0000 | – | **0.9997** | | |

- 모든 spikeDE neuron에 하나의 방식을 쓴다면, validation 기준으로는 `zero`다. 차이는 LIF·f-LIF 평균 0.21 %, population 0.03 %로 작다.

**결과 2: 판정 2 (바로잡은 energy; 기본끼리 → 각자 고른 방식끼리), 바뀐 8개:**

| 비교 | 기본 | 고른 방식 |
|---|---|---|
| **Neo-mixer 모든 layer LIF − Spikformer식** | +1.85 %(1/6) 나쁨, 0.18배, 미충족 | **−0.30 %(4/6) 차이 없음, 0.18배, 충족** |
| Neo-mixer 모든 layer population f-LIF − Spikformer식 | +0.97 % 차이 없음 | +1.02 %(1/6) 나쁨 |
| B형 f-LIF − Spikformer식 | −1.17 %(5/6) 좋음 | −0.72 % 차이 없음 |
| [NSMT T=4] f-LIF − Spikformer식 | −0.54 % 차이 없음 | −1.49 %(5/6) 좋음 |
| query population f-LIF − Spikformer식 | −1.26 %(4/6) 좋음 | −0.87 % 차이 없음 |
| Q1 query − 바꿔 넣기, population LIF | +0.45 % 차이 없음 | +1.16 %(2/6) 나쁨 |
| Q2 query − 덧붙이기, population LIF | −1.13 %(4/6) 좋음 | −0.41 % 차이 없음 |
| W4 Neo-mixer 모든 layer f-LIF − LIF | −1.54 %(5/6) 좋음 | −0.29 % 차이 없음 |

- 나머지 21개 비교는 그대로다.
- **"긍정": 그렇다.** 판정 1 "좋음"이 하나(Neo-mixer 모든 layer LIF) 있고, 판정 2 변화가 8개다.

**사전 예상과 비교 (10:04):**
- "Neo-mixer 모든 layer LIF·f-LIF는 zero, Neo-mixer LIF의 Spikformer식 대비 나쁨이 차이 없음으로 바뀌어 긍정일 가능성": 맞았다.
- "dual-path Neocortex는 대부분 기본": **틀렸다**(대부분 zero 또는 subtract를 골랐다. 다만 test 차이는 모두 "차이 없음").
- "population soma zero 차이 없음": 맞았다.

**읽는 법 (탐색, ETTh2 두 칸, seed 3):**
- **10-29의 "구현 교체 몫"은 상당 부분 reset 방식으로 설명된다.** spikeDE LIF를 모든 layer에 쓴 Neo-mixer는 spikingjelly처럼 발화 뒤 0으로 되돌리면 test가 2.1 % 낮아지고, Spikformer식과 차이가 없어진다(energy 0.18배).
- dual-path Neocortex에서는 방식 차이가 test에 거의 나타나지 않는다. Neocortex 출력은 attention의 일부만 거치기 때문으로 보인다(가설).
- 바뀐 판정 8개 가운데 Neo-mixer LIF 외 7개는 R이 문턱(±1 %)을 오가는 정도다. 그래서 "판정이 바뀌었다"를 강한 근거로 읽지 않는다.

**CinC 확장 (사전 고정 규칙상 해당):** 범위를 사용자에게 묻는다. 계산량 차이가 크다.
- 최소안: Neo-mixer 모든 layer LIF, spikede 대 zero(CinC에서 처음 돌리는 설정), 6 run.
- 넓은 안: `zero`(또는 설정별 선택)를 dual-path, 특히 query 형태에도 적용한다. population run은 하나에 최대 9시간이다.

**commit / tag:** 이 항목, `forecasting/results/flif-v1-ett-tune/{raw.txt, energy_recount.csv, pool_runs_reset.txt, selected_reset[_energyfix].json}`, `results/flif-v1-tune-reset-summary[-energyfix].md`, `summarize_tune.py`(α 단계 추가, 앞 세 단계 출력 바이트 동일 확인)를 commit 한다. annotated tag `exp/nsmt-flif-neo-20261031-reset`을 붙이고 push 한다.

---

## 2026-10-31 11:51 KST — 사전 고정: 튜닝 4단계 f-LIF α (ETTh2 H96·H720, f-LIF·population f-LIF 8 설정 × α {0.3, 0.7, 0.9}, 새 run 144) — 1–3단계 선택값 위에서

**직전 commit:** 위 항목(reset 결과, tag `exp/nsmt-flif-neo-20261031-reset`).

**설정:**
- f-LIF·population f-LIF를 쓰는 8 설정(Neo-mixer 모든 layer, B형, [NSMT T=4], query × 2)의 분수 차수 `--neo_alpha`를 {0.3, 0.5(기본), 0.7, 0.9}로 바꾼다. α = 1은 LIF와 같다.
- base는 설정별 lr·layer·reset 선택값이다. reset은 Neo-mixer f-LIF·population f-LIF zero, B형 f-LIF subtract, B형 population f-LIF spikede, [NSMT T=4] f-LIF zero, [NSMT T=4] population f-LIF spikede, query f-LIF·population f-LIF zero다. lr은 Neo-mixer f-LIF 2.5e-4, 나머지 5e-4이고, 모두 1층이다.
- α 0.5는 기존 run을 다시 쓴다.
- 새 run은 8 × 3 × 2칸 × seed 3 = **144**개, 대기열 `scripts/queues/tune-alpha-20261031.txt`(`make_queue_tune.sh alpha`)다.

**판정 (`summarize_tune.py --stage alpha`):**
- 선택·판정 1·"긍정" 규칙은 앞 단계와 같다.
- 판정 2는 각 설정 − Spikformer식(기준 (2))과 **각 f-LIF 설정 − 같은 구조의 LIF 설정**(각자 선택값)이다. 계획에 적은 "고른 α의 f-LIF가 LIF보다 나은가"를 보기 위한 것이다.

**사전 예상:**
- 10-30 다른 작업(f_lif_pop_v3)의 ETT validation에서는 α 0.7이 α 1보다 좋았다. 여기서도 0.7–0.9를 고르는 설정이 있을 것이다.
- 그러나 test 차이는 작아 판정 1 "좋음"은 0–1개, f-LIF − LIF는 대부분 차이 없음으로 남을 것이다.

**실행:** 같은 대기열에 pool 두 개(tmux `flif_alpha`, `flif_alpha2`, 합 8칸)를 띄운다. 끝나는 시각은 어림하지 않는다.

**한계:** 앞 단계들과 같다.

**commit:** 위 항목과 함께 commit·push 한 뒤 시작한다.

---

## 2026-10-31 20:22 KST — 튜닝 4단계 결과: f-LIF α (ETTh2 H96·H720, 8 설정 × α {0.3, 0.5, 0.7, 0.9}, 새 run 144) — **8개 중 5개가 기본(0.5)이 아닌 α를 골랐지만(validation 차이 ≤ 0.62 %), 고른 α − 기본은 모두 test 차이 없음. 판정 2 변화 4개(모두 문턱 근처) → 규칙상 "긍정". 고른 α에서도 f-LIF − LIF는 대부분 차이 없음 — 분수 차수의 이득은 α를 골라도 보이지 않음**

**직전 commit:** `ff2a4d5a5` (reset 결과·α 사전 고정, tag `exp/nsmt-flif-neo-20261031-reset`).

**기록이 늦었다:** α pool은 13:39에 끝났는데 이 항목은 2026-10-31 20:22 KST에 쓴다. 결과 알림이 사용자 질문(CinC 확장 범위)의 응답과 함께 20:15에 도착해 약 6.5시간 늦었다.

**실행:**
- 144 run이 두 pool(합 8칸)에서 11:50:53–13:39에 돌았다. 144/144 RESULT, SKIP 0, run 시간 230–609 s다.
- pool 기록은 `forecasting/results/flif-v1-ett-tune/pool_runs_alpha.txt`다.
- energy: `--missing_only`로 다시 셌다. 누적 450개를 다시 셌고, 점검을 모두 통과했다.
- 요약: `summarize_tune.py --stage alpha [--energy_fix]` → `results/flif-v1-tune-alpha-summary[-energyfix].md`, `selected_alpha[_energyfix].json`.

**결과 1: 선택과 판정 1** (validation L1의 α 0.5 대비 비율; 굵게 = 고른 값):

| 설정 (base reset) | α 0.3 | α 0.5 | α 0.7 | α 0.9 | 고른 α | 판정 1 (고른 − 0.5, test) |
|---|---:|---:|---:|---:|---|---|
| Neo-mixer 모든 layer f-LIF (zero, lr 2.5e-4) | 1.0009 | 1.0000 | 1.0003 | **0.9989** | 0.9 | +0.25 %, 차이 없음 |
| Neo-mixer 모든 layer population f-LIF (zero) | **0.9987** | 1.0000 | 1.0025 | 1.0062 | 0.3 | −0.39 %, 차이 없음 |
| B형 f-LIF (subtract) | 1.0013 | 1.0000 | **0.9999** | 1.0017 | 0.7 | +0.67 %, 차이 없음 |
| B형 population f-LIF (spikede) | 1.0022 | **1.0000** | 1.0013 | 1.0008 | 0.5 | (기본) |
| [NSMT T=4] f-LIF (zero) | 1.0003 | 1.0000 | **0.9992** | 1.0006 | 0.7 | +0.84 %, 차이 없음 |
| [NSMT T=4] population f-LIF (spikede) | 1.0010 | **1.0000** | 1.0002 | 1.0003 | 0.5 | (기본) |
| query f-LIF (zero) | 1.0002 | **1.0000** | 1.0011 | 1.0004 | 0.5 | (기본) |
| query population f-LIF (zero) | **0.9986** | 1.0000 | 1.0014 | 1.0018 | 0.3 | −0.24 %, 차이 없음 |

**결과 2: 판정 2** (바로잡은 energy; 기본 α끼리 → 각자 고른 α끼리):

| 비교 | 기본 α | 고른 α |
|---|---|---|
| Neo-mixer 모든 layer population f-LIF − Spikformer식 | +1.02 %(1/6) 나쁨, 0.97배 | +0.62 % 차이 없음, 0.96배(기준 (2) 미충족 그대로) |
| [NSMT T=4] f-LIF − Spikformer식 | −1.49 %(5/6) 좋음, 1.10배 | −0.68 % 차이 없음 |
| query population f-LIF − Spikformer식 | −0.87 % 차이 없음 | −1.11 %(6/6) 좋음, 1.42배(기준 (2) 충족) |
| [NSMT T=4] f-LIF − [NSMT T=4] LIF | −1.36 %(5/6) 좋음 | −0.55 % 차이 없음 |

나머지 12개 비교는 그대로다.

**f-LIF − 같은 구조의 LIF (각자 선택값, 2칸; 계획의 핵심 질문):**
- Neo-mixer 모든 layer: −0.03 %(차이 없음).
- B형: +0.65 %(차이 없음).
- [NSMT T=4]: −0.55 %(차이 없음; 기본 α에서는 −1.36 % 좋음이었다).
- query: −0.28 %(차이 없음).
- population f-LIF − population LIF: Neo-mixer −3.22 %(좋음; population LIF 자체가 크게 나쁨), B형 −0.60 %, [NSMT T=4] +1.02 %(나쁨), query −0.80 %(차이 없음).

**"긍정":** 규칙상 그렇다(판정 2 변화). 다만 판정 1 "좋음"은 없고, 바뀐 판정은 모두 R가 문턱(±1 %)을 오가는 정도다. CinC 확장 여부는 사용자에게 묻는다(제 권고: 확장하지 않음).

**사전 예상과 비교 (11:51):** "0.7–0.9를 고르는 설정이 있을 것": 맞았다(0.7 둘, 0.9 하나). 다만 0.3을 고른 설정도 둘 있다. "판정 1 좋음 0–1개, f-LIF − LIF 대부분 차이 없음": 맞았다.

**읽는 법 (탐색):**
- α를 validation으로 골라도 ETT test는 거의 움직이지 않는다(±0.9 % 안).
- 분수 차수가 같은 구조의 LIF보다 낫다는 근거는 이번에도 없다. 보고서의 "f-LIF는 ablation으로" 권고가 유지된다.

**튜닝 4단계 종합 (ETT ETTh2 두 칸):**

| 단계 | 바꾼 것 | 결과 | 긍정 |
|---|---|---|---|
| 1. learning rate | 17 설정 × 4값 | 15개 기본 선택; 판정 변화 0 | 아님 |
| 2. Neo-mixer 방향당 layer 수 | 4 설정 × 4값 | 모두 1층(기본) | 아님 |
| 3. spikeDE reset | 16 설정 × 2–3값 | Neo-mixer LIF zero로 −2.10 %(좋음), Spikformer식 대비 나쁨 → 차이 없음 | **그렇다** → CinC 최소 확장(사용자 결정) |
| 4. f-LIF α | 8 설정 × 4값 | 5개가 다른 α를 골랐지만 test 차이 없음 | 규칙상 그렇다(문턱 근처 변화만) |

**commit / tag:** 이 항목, α 결과 파일, 요약을 commit 한다. annotated tag `exp/nsmt-flif-neo-20261031-alpha`(튜닝 4단계 완료)를 붙이고 push 한다.

---

## 2026-10-31 20:22 KST — 사전 고정: CinC 후속 묶음 (사용자 결정 10-31) — (A) query 형태 population의 CinC fold 1–4 (24 run), (B) population memoryless control (6 run), (C) Neo-mixer 모든 layer LIF의 reset 기본 대 zero (6 run); smoke 5/5

**직전 commit:** 위 항목(α 결과, tag `exp/nsmt-flif-neo-20261031-alpha`).

**사용자 결정 (10-31, 질문 두 개):**
1. reset 단계 "긍정"의 CinC 확장은 **최소안**이다. 규칙에서 "좋음"이 나온 설정, 즉 Neo-mixer 모든 layer LIF만 기본 대 zero로 돌린다.
2. query 형태 추가 확인은 **population memoryless control**과 **CinC fold 1–4** 둘 다다.

**조건 (CinC, 90 epoch, lr 1e-3, seed 42 / 7 / 2026):**
- (A) `nsmt4q_pop_lif`, `nsmt4q_pop_flif` × fold 1–4 = **24 run**, suite `flif-v1-rhythm-query-cv-cinc`. fold 0은 10-30 query 묶음 run이다.
- (B) `nsmt4q_pop_lif_nomem`, `nsmt4q_pop_flif_nomem` × fold 0 = **6 run**. population neuron이 token마다 막전위를 처음부터 시작하고, parameter 수는 같다.
- (C) `mixall_lif_bidir`(Neo-mixer, LIF 모든 layer, reset 기본), `mixall_lif_bidir_rzero`(`--neo_reset zero`) × fold 0 = **6 run**. CinC에서 처음 돌리는 설정이다. 나머지 설정은 CinC Neo-mixer 기본(방향당 2층)이다. ETT 튜닝의 lr·layer 선택은 ETT 값이라 쓰지 않는다.
- (B)(C) suite는 `flif-v1-rhythm-followup-cinc`다. 합계 **36 run**이다.

**코드:**
- `scripts/run_rhythm_addneo.sh`에 위 네 조건을 추가했다(실행 중이 아님을 확인, 조건 해석 직접 확인).
- `summarize_followup.py`(새), `scripts/make_queue_followup.sh`(새).
- 빈 묶음으로 돌렸을 때 Spikformer식 30 epoch 5-fold 평균 65.74(10-25 보고와 같음)와 query fold 0 값(66.60 / 66.47)이 재현된다.

**판정 (사전 고정, `summarize_followup.py` docstring):**
- **A (주):** query population − Spikformer식 30 epoch. Spikformer식은 fold 0에서 30 epoch(65.60)가 90 epoch(64.89)보다 나은 학습 예산이고, fold 1–4는 30 epoch run만 있다(10-25 `flif-v1-rhythm-folds-cinc`).
  - 5 fold × 3 seed = 15쌍을 합쳐, 평균 ≥ +0.5 %p이고 15쌍 중 10쌍 이상이면 "좋음", 거울이면 "나쁨"이다.
  - 95 % t 구간(자유도 14)과 fold별 판정(평균 ≥ +0.5 %p, 2/3 seed)을 함께 적는다. 10-25 fold 확인과 같은 형식이다.
- **B (주):** query population n − 그 memoryless control(fold 0). 보고만으로 memoryless population − memoryless LIF(neuron 종류 몫)를 적는다.
- **C (주):** zero − 기본 reset(fold 0). 보고만으로 각각 − Spikformer식 @90·@30, − Neocortex만 바꾼 Neo-mixer LIF @90을 적는다.

**사전 예상:**
- A: fold 0의 +1.0 %p(@30 대비)보다 작아져 15쌍 평균 0 ~ +1 %p, "차이 없음" 또는 문턱 근처. fold마다 ±2 %p 흔들리기 때문이다.
- B: population의 이점 일부가 memory 몫이면 "좋음". LIF에서 memory 몫이 없었으므로(+0.36) "차이 없음"일 가능성도 크다.
- C: ETT처럼 zero가 좋음(+0.5 %p 이상). 다만 Neo-mixer 모든 layer는 CinC에서 Spikformer식보다 나쁠 것이다(Neocortex만 바꾼 LIF @90이 −2.52 %p).

**smoke:** 5/5(20:17:58–20:21, 1 epoch, seed 42, `results/smoke-followup-cinc-20261031/raw.txt`): `nsmt4q_pop_lif_nomem`·`nsmt4q_pop_flif_nomem`(`neo_memoryless=True`, mode query, alpha 0.0), `mixall_lif_bidir`(`neuron_scope=all`, reset spikede), `mixall_lif_bidir_rzero`(`neo_reset=zero`), `nsmt4q_pop_lif` fold 1(`fold=1`). 모두 학습·시험·energy까지 끝났다.

**실행:** NSMT/에서 같은 대기열에 pool 두 개(tmux `flif_fu`, `flif_fu2`, 합 8칸; 짧은 B·C 먼저, 이어서 A)를 띄운다. population run은 하나에 3–9시간이다. 끝나는 시각은 어림하지 않는다.

**한계:** CinC test 기록은 fold마다 다르다(5-fold 평균이 이 문제를 줄인다). Spikformer식 fold 1–4는 다른 날(10-25)·다른 commit에서 학습됐다. α 단계의 CinC 확장은 이 묶음에 넣지 않았다(사용자 결정 대기).

**commit:** 위 항목과 함께 commit·push 한 뒤 시작한다.

---

## 2026-11-01 16:45 KST — CinC 후속 묶음 결과 (36 run) — **(A) query 형태 population이 fold 0–4 전체에서 Spikformer식 30 epoch보다 좋음: population LIF +1.99 %p(15쌍 중 12쌍, 95 % 구간 [+0.97, +3.00]), population f-LIF +1.84 %p(13/15, [+0.93, +2.75]), energy 1.25·1.42배. 이득은 주로 AF 부류. (B) population neuron에서는 T = N memory의 몫이 있음: memoryless control 대비 +1.38·+1.19 %p(좋음, 각 2/3 seed). (C) Neo-mixer 모든 layer LIF의 zero reset은 CinC에서 기본보다 나쁨(−0.73 %p, 3/3). ETT에서 본 이득이 CinC로 옮겨지지 않음**

**직전 commit:** `278299f98` (α 결과·후속 사전 고정, tag `exp/nsmt-flif-neo-20261031-alpha`).

**기록이 늦었다:** 36 run 중 마지막 run은 2026-11-01 08:24:30에 끝났고, 감시 알림은 08:28:36에 났다. 이 항목은 16:45에 쓴다. 알림이 사용자 답변(α CinC 확장)과 함께 16:39에 도착해 약 8시간 늦었다. α 단계(6.5시간 늦음)와 같은 경위다.

**사용자 결정 (10-31, α 질문):**
- α 단계는 규칙상 "긍정"이었지만 CinC로 **넓히지 않는다**("넓히지 않음 (Recommended)").
- 사전 고정 규칙("긍정이면 CinC 확장")에서 사용자 결정으로 벗어난 것이다.
- 근거는 10-31 20:22 항목이다. 판정 1 "좋음"이 없었고, 바뀐 판정 4개는 모두 R이 문턱(±1 %)을 오가는 정도였다.
- 그래서 튜닝 네 단계 가운데 CinC로 넓힌 것은 reset 단계(이 묶음의 C)뿐이다.

**실행:**
- 시간과 장소: pool 두 개(tmux `flif_fu`, `flif_fu2`, 합 8칸), 2026-10-31 20:22:10 – 11-01 08:24:30. 다른 대화의 작업과 GPU를 나눠 썼다.
- 상태: 36/36 RESULT, SKIP 0. sha는 모두 `278299f98`(사전 고정 commit)다.
- run 시간:

  | run | 시간 |
  |---|---|
  | memoryless population | 1,979–2,037 s |
  | Neo-mixer 모든 layer LIF | 7,507–8,825 s |
  | query population fold 1–4 | 9,829–11,323 s |

- 결과 파일:
  - `classification/results/flif-v1-rhythm-query-cv-cinc/raw.txt` (A, 24 run)
  - `classification/results/flif-v1-rhythm-followup-cinc/raw.txt` (B·C, 12 run)
- pool 기록: 두 pool 기록을 이어 붙여 두 폴더에 같은 `pool_runs.txt`로 두었다.
- 점검 (10-25 fold 러너 결함을 다시 보지 않기 위해):
  - 36 RESULT 줄의 `dir` fold 접미사는 모두 줄의 fold와 같다. (cond, fold, seed) 중복도 없다.
  - Spikformer식 fold 1–4의 12개는 10-25 `flif-v1-rhythm-folds-cinc/raw.txt`에 모두 있고, 각자 자기 fold 디렉터리를 가리킨다.
  - 그때 복구 파일 `raw_recovered.txt`로 되살린 11개는 `mixlin_lif`·`mixlinmx_lif`뿐이다. 이번 요약에는 쓰지 않는다.
- 요약: `summarize_followup.py` → `results/flif-v1-followup-summary.md`.
  - 결과를 본 뒤 **보고용 블록**을 스크립트에 더했다. 내용은 fold 1–4만의 비교, macro-F1, 부류별 F1, energy 비다.
  - 사전 고정 판정에는 쓰지 않는다.
  - 사전 고정 부분의 출력은 그대로다(diff로 확인; 블록만 추가됨).

### A. query 형태 population − Spikformer식 30 epoch, fold 0–4 (CinC score %, test, best-validation 가중치)

CinC score는 대회 공식 점수로, 정상·AF·기타 세 부류 F1의 평균이다.

| 모델 | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | 5-fold 평균 | 15쌍 평균 차 | 95 % t 구간 | 이긴 쌍 | 판정 (주) |
|---|---|---|---|---|---|---|---|---|---|---|
| Spikformer식 @30 | 65.60 | 66.30 | 65.89 | 64.44 | 66.46 | 65.74 | | | | |
| query population LIF | 66.60 | 67.81 | 66.84 | 68.30 | 69.09 | **67.73** | **+1.99** | [+0.97, +3.00] | 12/15 | **좋음** |
| query population f-LIF | 66.47 | 68.91 | 65.78 | 67.95 | 68.77 | **67.58** | **+1.84** | [+0.93, +2.75] | 13/15 | **좋음** |

**fold별 판정** (평균 ≥ +0.5 %p이고 2/3 seed):

| 모델 | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---|---|---|---|---|
| population LIF | +1.00 좋음 | +1.51 좋음 | +0.95 좋음 | +3.86 좋음 | +2.62 좋음 |
| population f-LIF | +0.87 좋음 | +2.61 좋음 | −0.11 차이 없음 | +3.51 좋음 | +2.31 좋음 |

**보고만 (결과를 본 뒤 계산):**
- **fold 1–4만** (query 형태를 고를 때 test를 본 fold 0을 뺀 12쌍):
  - population LIF: +2.23 %p, [+1.10, +3.36], 10/12.
  - population f-LIF: +2.08 %p, [+1.00, +3.16], 11/12.
- **macro-F1** (noise 부류까지 네 부류 F1 평균), 5-fold:
  - 62.36 / 62.27이고, Spikformer식은 61.39다.
  - 차는 +0.98 %p(8/15) / +0.88 %p(10/15)로, CinC score보다 작고 덜 일정하다.
- **부류별 F1 차** (15쌍 평균, 이긴 쌍):

  | 모델 | 정상 | AF | 기타 | noise |
  |---|---|---|---|---|
  | population LIF | −0.62 (4/15) | **+5.55 (14/15)** | +1.03 (11/15) | −2.06 (7/15) |
  | population f-LIF | −0.54 (2/15) | **+4.71 (14/15)** | +1.35 (12/15) | −1.99 (6/15) |

- **energy** (5-fold 평균): 158.0 / 179.7 µJ이고, Spikformer식은 126.8 µJ다. 비는 **1.25 / 1.42배**다. "좋음"이므로 기준 (2)는 충족한다.

### B. query 형태 population의 T = N memory (fold 0)

| 비교 | A 평균 | B 평균 | seed 42 / 7 / 2026 차 (%p) | 평균 | 판정 | energy A/B |
|---|---|---|---|---|---|---|
| **query population LIF − 그 memoryless control (주)** | 66.60 | 65.22 | −0.59 / +1.81 / +2.93 | **+1.38** | **좋음** | 1.07 |
| **query population f-LIF − 그 memoryless control (주)** | 66.47 | 65.28 | +0.02 / +2.13 / +1.42 | **+1.19** | **좋음** | 1.19 |
| (보고) memoryless population LIF − memoryless LIF | 65.22 | 64.94 | +2.21 / −0.77 / −0.60 | +0.28 | 차이 없음 | 1.03 |
| (보고) memoryless population f-LIF − memoryless LIF | 65.28 | 64.94 | +2.64 / −1.35 / −0.26 | +0.34 | 차이 없음 | 1.05 |

- 10-31 query 묶음의 "population − memoryless LIF"(+1.66 / +1.53)는 두 부분으로 나뉜다.
  - memory 몫: +1.38 / +1.19
  - neuron 종류 몫: +0.28 / +0.34
- 즉 대부분이 memory 몫이다.
- 같은 형태에서 LIF의 memory 몫은 +0.36 %p로 차이 없었다(10-31).
- memoryless population의 macro-F1은 62.35(LIF) / 60.29(f-LIF)다.

### C. Neo-mixer 모든 layer LIF: spikeDE reset zero 대 기본 (fold 0, CinC 기본 설정 방향당 2층)

| 비교 | A 평균 | B 평균 | seed 42 / 7 / 2026 차 (%p) | 평균 | 판정 | energy A/B |
|---|---|---|---|---|---|---|
| **zero − 기본 reset (주)** | 61.19 | 61.92 | −0.90 / −1.16 / −0.12 | **−0.73** | **나쁨** | 0.92 |
| (보고) 기본 − Spikformer식 @90 | 61.92 | 64.89 | −2.53 / −3.57 / −2.84 | −2.98 | 나쁨 | 0.23 |
| (보고) zero − Spikformer식 @90 | 61.19 | 64.89 | −3.43 / −4.73 / −2.95 | −3.71 | 나쁨 | 0.22 |
| (보고) 기본 − Spikformer식 @30 | 61.92 | 65.60 | −4.14 / −3.01 / −3.90 | −3.68 | 나쁨 | 0.24 |
| (보고) zero − Spikformer식 @30 | 61.19 | 65.60 | −5.04 / −4.17 / −4.01 | −4.41 | 나쁨 | 0.22 |
| (보고) zero − Neocortex만 바꾼 Neo-mixer LIF @90 | 61.19 | 62.37 | +0.86 / −2.56 / −1.85 | −1.19 | 나쁨 | 0.97 |

- 모든 layer에 기본 reset을 쓴 경우(61.92)는 Neocortex만 바꾼 Neo-mixer LIF(62.37)보다 평균 0.45 %p 낮다. 평균 차만 본 것이고, seed 짝 판정은 하지 않았다.
- macro-F1은 55.68(기본) / 55.86(zero)이다.

**사전 예상과 비교 (10-31 20:22):**
- A "15쌍 평균 0 ~ +1 %p, 차이 없음 또는 문턱 근처": **틀렸다.** +1.99 / +1.84였고, 구간 하한도 +0.9 이상이다. fold 1–4의 차이가 fold 0(+1.00 / +0.87)보다 컸다.
- B "좋음, 또는 차이 없음일 가능성도 큼": "좋음"이었다.
- C "zero가 좋음": **틀렸다**(나쁨). "Spikformer식보다 나쁨": 맞았다.

### 읽는 법 (탐색)
- **query 형태 population은 5 fold 확인을 통과했다.**
  - 10-25 fold 확인에서 같은 형식으로 본 것은 Neo-mixer ③ LIF다. 그 결과는 Spikformer식과 차이 없음(−0.21 %p, 구간 −1.11 ~ +0.70)이었다.
  - 이번에는 같은 형식에서 구간이 0을 넘지 않는다.
  - query 형태를 고르는 데 쓴 fold 0을 빼도(fold 1–4: +2.23 / +2.08) 차이가 남는다. 따라서 "fold 0에서 test가 좋은 형태를 골랐다"는 선택 효과만으로는 설명되지 않는다.
- **이득은 AF 부류에 몰려 있다.**
  - AF F1이 +5.6 / +4.7 %p(14/15쌍), 기타 부류가 +1.0 / +1.4 %p다.
  - 정상 부류는 −0.6 %p, noise 부류는 −2.0 %p다.
  - 그래서 noise까지 넣은 macro-F1 차는 절반 정도다. AF는 리듬이 불규칙한 부류다. Neocortex 상태가 무엇을 읽을지(query) 정할 때 이 부류가 가장 덕을 본다는 관찰이다. 기전은 확인하지 않았다.
- **population neuron에서는 T = N memory가 쓸모가 있다(fold 0).**
  - query 형태에서 memory를 끄면 population LIF·f-LIF가 1.2–1.4 %p 내려간다.
  - LIF에서는 차이가 없었다.
  - 이 memory 몫이 시간 순서에서 오는지는 가르지 않았다. 10-29 섞어 다시 학습한 결과에서는 CinC가 순서를 보상하지 않았다.
- **reset `zero`의 ETT 이득은 CinC로 옮겨지지 않는다.**
  - ETT에서는 Neo-mixer 모든 layer LIF가 zero로 −2.10 %(좋음)였다.
  - CinC에서는 −0.73 %p(나쁨)다.
  - 따라서 튜닝 종합(10-31)이 암시한 "모든 spikeDE neuron의 기본을 zero로" 바꿀 근거는 없다. 기본 spikede를 유지한다.
  - CinC의 Neo-mixer 모든 layer LIF는 Spikformer식보다 3–4 %p 낮다(energy 0.22–0.24배). 기준 (2)의 "가까움"(−0.5 %p 이내)과도 거리가 멀다.

**한계:**
- A:
  - query는 90 epoch, Spikformer식은 30 epoch다.
  - fold 0에서는 Spikformer식 30 epoch가 90 epoch보다 높아(65.60 대 64.89) 더 강한 baseline이다. 그러나 fold 1–4에서 90 epoch Spikformer식은 돌리지 않았다.
  - Spikformer식 fold 1–4 run은 10-25, 다른 commit·다른 GPU 부하에서 학습됐다.
- B·C: fold 0만, seed 3이다. B의 "좋음"은 각각 2/3 seed다(seed 42에서 −0.59 / +0.02).
- query 형태 LIF·f-LIF는 fold 0만 있다. MIT-BIH에서는 query 형태를 돌리지 않았고, ETT에서는 형태 차이가 없었다(10-31).
- energy는 연산 수 기반 추정이다.

**다음 후보 (사용자 결정 필요):**
1. B(memory 몫)를 fold 1–4로 확인한다. memoryless population 2종 × 4 fold × seed 3 = 24 run이다. 이번 실측으로 run 하나는 약 2,000 s다.
2. Spikformer식 90 epoch를 fold 1–4에서 돌린다(12 run). 학습 예산이 같은 비교를 채운다.
3. query 형태 LIF·f-LIF를 fold 1–4에서 돌린다(24 run). neuron 4종 비교를 5 fold로 맞춘다.
4. query 형태 population의 일반화를 MIT-BIH에서 확인한다.

**commit / tag:** 아래를 commit 한다.
- 이 항목
- `classification/results/flif-v1-rhythm-query-cv-cinc/{raw.txt, pool_runs.txt}`, `classification/results/flif-v1-rhythm-followup-cinc/{raw.txt, pool_runs.txt}`
- `results/flif-v1-followup-summary.md`
- `summarize_followup.py`(보고용 블록 추가)

annotated tag `exp/nsmt-flif-neo-20261101-followup`(CinC 후속 묶음 완료)을 붙이고, `exp/nsmt-flif-neo`와 이 tag만 push 한다.

---

## 2026-11-01 18:45 KST — 사전 고정 + 구현: MIT-BIH에서 query 형태 population (사용자 결정 11-01) — 1단계 6 run(기본 설정). 성능이 좋지 않으면 2단계 learning rate 튜닝(36 run, 학습 파일을 80 / 20으로 나눈 validation으로 선택). MIT-BIH loss가 CAL 가중 CE임을 코드로 확인. 기존 경로 비트 동일, smoke 5/5

**직전 commit:** `0b8b6ff41` (CinC 후속 묶음 결과, tag `exp/nsmt-flif-neo-20261101-followup`).

**사용자 지시 (11-01):**
1. "[query+ population LIF/f-LIF] 조합을 [NSMT 해마만 T=4] 모델에 실험을 진행하자. 만약 성능이 좋지 않으면 간단하게 하이퍼파라미터(학습률 등)를 튜닝하고 보고해줘."
   - 바로 앞 답변(MIT-BIH 모델 비교)에서 "query 형태는 MIT-BIH 결과가 없다"고 보고했다. 그래서 이 지시를 MIT-BIH 실험으로 읽었다.
2. "현재 MIT-BIH 분류 과제의 task loss는 CAL loss(클래스 불균형 맞춤 손실함수)를 사용하고 있는거지?"

**질문 2에 대한 답 (코드 확인):**
- `train.py`는 학습 손실로 `nn.CrossEntropyLoss(weight=get_class_weights(class_num_samples))`를 쓴다.
- `utils.get_class_weights`는 부류 c의 가중치를 w_c = max(1, ln(n_max / n_c))로 정한다. 가장 많은 부류의 표본 수를 n_max라 할 때, 수가 적은 부류일수록 가중치가 커지고 1 밑으로는 내려가지 않는다.
- 전체 학습 파일에서 N / S / V / F / Q의 가중치는 1.000 / 3.484 / 2.527 / 4.726 / 2.422다. 학습 stdout과 아래 분할 점검에서 확인했다.
- dual-path(B형·[NSMT T=4]·query) run은 보조 손실 가중치가 0이다. 그래서 손실은 CAL 가중 CE뿐이다.
  - 식은 `ce·(1 − α) + mse·α`이고 α = 0이다.
- Spikformer식은 Neocortex(`time_block`)가 없어서 CE만 쓴다.
- epoch마다 찍는 "val" 손실은 가중치 없는 CE다. 기록용일 뿐이고 선택에는 쓰지 않는다.

**질문 (1단계):** CinC 5 fold에서 Spikformer식보다 좋았던 조합이 MIT-BIH에서도 그런가? 그 조합은 query 형태(Neocortex = attention query, Hippocampus 자기 token = key·value)와 population neuron이다.

**조건 (1단계):**
- `nsmt4q_pop_lif`, `nsmt4q_pop_flif` × seed 42 / 7 / 2026 = **6 run**, suite `flif-v1-mitbih-query`.
- 학습은 ECG 학습 틀 그대로다.
  - 30 epoch, batch 512, AdamW
  - 최고 learning rate 0.01: 처음 6 epoch 동안 올린 뒤 cosine으로 내린다.
  - CAL 가중 CE, 마지막 epoch 가중치로 시험한다.
- 설정은 CinC query와 같다.
  - 보조 손실 0, `--neo_grad 1.0`
  - Neocortex neuron만 바꾸고 Hippocampus는 spikingjelly LIF로 둔다.
  - population LIF는 soma 0.5, population f-LIF는 α 0.5에 soma 1.0이다.
- 비교 run은 기존 것을 쓴다.
  - `spk_ssa`: `flif-v1-gen-mitbih`
  - `nsmt4_pop_*`, `spkneo_pop_*`: `flif-v1-mitbih-dual`

**판정 (사전 고정, `summarize_mitbih_query.py` docstring):** 평균 ≥ +0.5 %p이고 seed 3개 중 2개 이상이면 "좋음", 거울이면 "나쁨"이다. 값이 빠지거나 중복되거나 유한하지 않으면 "미완"이다.
- **M1 (주):** query population n − Spikformer식. 기준 (2)는 "좋음", 또는 평균 ≥ −0.5 %p이면서 energy ≤ 0.5배다.
- **M2:** query − 바꿔 넣기([NSMT T=4], `nsmt4_pop_n`).
- **M3:** query − 덧붙이기(B형, `spkneo_pop_n`).
- **보고만:** query population f-LIF − population LIF, 부류별 F1.

**2단계 조건 ("성능이 좋지 않으면"):** M1에서 query population 둘 다 "좋음"이 아니면 2단계를 돈다. 요약 스크립트가 이 조건을 출력한다.

**2단계 설계 (사전 고정):**
- **바꾸는 것:** 최고 learning rate ∈ {0.0025, 0.005, 0.01(기본), 0.02}.
  - "간단하게"라는 지시에 따라 learning rate 하나만 바꾼다.
  - learning rate는 MIT-BIH에서 한 번도 바꾼 적이 없는 값이다.
  - ETT 튜닝(10-31)에서도 layer 수·reset·α는 test를 거의 바꾸지 않았다.
- **모델:** query population LIF, query population f-LIF, **Spikformer식**.
  - Spikformer식도 같은 값으로 튜닝한다. 사용자의 10-30 지시("지금 비교는 불공정함. 같은 세팅에서 learning rate가 달라졌을 때의 결과값 변화를 병기")에 따른 것이다.
  - 4 × 3 × seed 3 = **36 run**, suite `flif-v1-mitbih-query-tune`.
- **validation:** MIT-BIH 파일에는 validation이 없다. test로 고르지 않기 위해 새 옵션 `--mitbih_val`을 쓴다.
  - 학습 파일을 부류별 5 묶음으로 나눈 것 중 첫 묶음(`StratifiedKFold`, random_state 42)을 validation으로 뗀다.
  - 학습 61,289 / validation 15,323이고, 모든 run이 같은 분할을 쓴다.
  - 2단계 run은 모두(기본 lr 포함) 학습 파일의 80 %로 학습한다. 그래서 1단계 숫자와 직접 비교하지 않고, 2단계 안에서만 비교한다.
- **선택:** 모델마다 마지막 epoch validation macro-F1의 seed 평균이 가장 높은 learning rate다.
- **판정:**
  - T1: 고른 lr − 기본 lr(test, 같은 분할).
  - T2 (주): query population n @고른 lr − Spikformer식 @고른 lr(기준 (2)).
  - 보고: T2를 기본 lr끼리도 적고, 모든 lr의 validation·test를 나란히 적는다.

**사전 예상:**
- M1: 두 neuron 모두 "차이 없음"일 것이다. MIT-BIH에서는 모든 dual-path가 Spikformer식과 ±0.5 %p 안에 있다(10-30). energy는 약 1.05–1.2배라 기준 (2)는 미충족일 것이다. 그러면 2단계가 돈다.
- M2: +0.3 ~ +0.7 %p로, 하나는 "좋음"일 수 있다. 바꿔 넣기 population은 S 부류를 잃었고, query는 Hippocampus 자기 key·value를 지키기 때문이다.
- M3: 차이 없음.
- 2단계: 대부분 0.005 또는 0.01을 고를 것이고, T2는 차이 없음일 것이다.

**코드 (`nsmt_flif_v1/classification/`; 기존 경로 비트 동일):**
- `train.py`: `--mitbih_val`이면 `create_loader(train_val_ratio=[4, 1])`를 쓴다. 기존 함수의 분할 경로를 그대로 쓰고, 끄면 기존 그대로 None이다.
- `config.py`: `--mitbih_val`(기본 꺼짐, 폴더 접미사 `_mbval`)을 추가했다.
- `scripts/run_mitbih4.sh` (새 파일, `run_mitbih3.sh` 복사):
  - `nsmt4q_pop_{lif,flif}` 조건을 추가했다.
  - env `LR`(기본 0.01)과 `VAL`(1이면 `--mitbih_val`)을 받는다.
  - 실행 폴더 tag가 `<조건>_lr<LR>_v<VAL>`이라 동시에 도는 run이 폴더를 같이 쓰지 않는다. 10-25 fold 결함의 재발을 막기 위해서다.
  - RESULT에 `lr`·`val`을 적고, VAL=1이면 마지막 epoch `val_f1`도 적는다. 마지막 기록 epoch가 EPOCHS − 1이 아니면 실패로 처리한다.
- `summarize_mitbih_query.py` (새 파일): 1단계와 `--tune` 2단계.
- `scripts/make_queue_mitbih_query.sh` (새 파일): `stage1` / `tune` 대기열을 만든다.

**점검:**
- **기존 경로 비트 동일:**
  - 수정 전에 `run_mitbih3.sh`로 `spk_ssa`·`nsmt4_pop_lif`를 1 epoch(seed 42) 두 번 돌렸다. GPU 1·2에서 두 번 모두 같은 값이 나왔다(`spk_ssa` macro-F1 0.638122 / energy 8.104430, `nsmt4_pop_lif` 0.651971 / 9.030454).
  - 수정 뒤 다시 돌렸다: 두 조건 모두 수정 전과 같은 값이다(`spk_ssa` 0.638122 / 8.104430, `nsmt4_pop_lif` 0.651971 / 9.030454; `results/smoke-mbq-{pre-20261101-a,pre-20261101-b,post-20261101}/raw.txt`).
  - `run_mitbih4.sh` 기본값(LR 0.01, VAL 0)의 `spk_ssa`도 같은 값이다(0.638122 / 8.104430).
- **validation 분할** (`check_mbval.py`, classification 폴더에서 실행; 학습 파일 76,612개):
  - 학습 61,289 = [50,729, 1,557, 4,052, 449, 4,502], validation 15,323 = [12,683, 389, 1,013, 113, 1,125]. 부류마다 정확히 80 / 20이다.
  - 두 부분은 겹치지 않고, 합치면 76,612다.
  - 두 번 만들어도 같은 분할이다.
  - 80 % 부분의 CAL 가중치는 1.000 / 3.484 / 2.527 / 4.727 / 2.422로 전체와 거의 같다.
- **smoke** (`results/smoke-mbq-20261101/raw.txt`): 5/5(18:3x–18:44, seed 42). 모두 학습·시험·energy까지 끝났다.
  - `nsmt4q_pop_lif` (1 epoch, LR 0.01, VAL 0): macro-F1 0.5878, 9.74 µJ.
  - `nsmt4q_pop_flif` (1 epoch, LR 0.01, VAL 0): 0.6963, 10.77 µJ.
  - `nsmt4q_pop_lif` (2 epoch, LR 0.005, VAL 1): val_f1 0.7777, test 0.7630.
  - `spk_ssa` (2 epoch, LR 0.02, VAL 1): val_f1 0.8057, test 0.8035.
  - `spk_ssa` (1 epoch, 기본): 위 비트 동일 값.
  - `logargs.txt`: query run은 `hippo_xattn_mode` query, `alpha`(보조 손실) 0.0, `neo_grad` 1.0, `pop_soma_init` 0.5 / 1.0, `mitbih_val`이 VAL과 같다. `lr`이 LR과 같다. 폴더 접미사 `_xaquery`·`_mbval`도 맞다.
  - query population의 parameter 수는 1,230,888개로, 바꿔 넣기(`nsmt4_pop_*`)와 같다.
  - `spk_ssa`의 `logargs`에는 `alpha` 0.1이 남지만, Neocortex가 없어 쓰지 않는다(일반화 묶음과 같음).

**실행:**
- NSMT/에서 tmux `flif_mbq`로 `bash scripts/gpu_pool2.sh nsmt_flif_v1/classification/scripts/queues/mitbih-query-20261101.txt 0,1,2,3`을 띄운다.
- 다른 대화의 ETT 작업 약 20개와 GPU를 나눠 쓴다.
- 끝나는 시각은 어림하지 않는다.
- 2단계 여부는 1단계 결과 항목에서 규칙대로 정한다.

**한계:**
- MIT-BIH는 심박 하나 = token 11개라서 T = N memory 주장을 시험하지 못한다.
- 심박 단위 무작위 분할이라 같은 환자의 심박이 학습·시험에 섞인다.
- 비교 run은 다른 날(10-27·10-30)에 학습됐다.

**commit:** 이 항목과 코드를 commit 하고 `exp/nsmt-flif-neo`만 push 한 뒤 pool을 시작한다.

---

## 2026-11-01 19:38 KST — MIT-BIH query 1단계 결과 (6 run) — **query population LIF·f-LIF는 Spikformer식과 차이 없음(−0.05 / −0.20 %p; energy 1.16·1.28배, 기준 (2) 미충족). 그래서 사전 고정 규칙대로 2단계(learning rate 튜닝, 36 run)를 시작한다. 바꿔 넣기([NSMT T=4])보다는 좋음(+0.61 / +0.54 %p, 3/3 seed), 덧붙이기(B형)와는 차이 없음**

**직전 commit:** `1bc51a2d2` (사전 고정·구현).

**실행:**
- 6 run이 pool 4칸에서 18:46:00–19:37:18에 돌았다. 다른 대화의 ETT 작업 약 20개와 GPU를 나눠 썼다.
- 6/6 RESULT, SKIP 0, 모두 30/30 epoch, sha `1bc51a2d2`다. run 시간은 1,352–1,748 s다.
- 결과: `classification/results/flif-v1-mitbih-query/{raw.txt, pool_runs.txt}`
- 요약: `summarize_mitbih_query.py` → `results/flif-v1-mitbih-query-summary.md`

### 결과 (test, 마지막 epoch 가중치, seed 42 / 7 / 2026 평균)

| 모델 | macro-F1 (평균 ± 표준편차) | 정확도 | F1 N / S / V / F / Q | energy µJ |
|---|---|---|---|---|
| Spikformer식 | 92.22 ± 0.21 | 98.55 | 99.24 / 85.28 / 96.04 / 81.38 / 99.17 | 9.55 |
| **query population LIF** | **92.17 ± 0.16** | 98.57 | 99.26 / **86.18** / 96.08 / 80.36 / 98.98 | 11.10 |
| **query population f-LIF** | **92.02 ± 0.17** | 98.54 | 99.23 / 85.70 / 96.14 / 79.97 / 99.04 | 12.26 |
| 바꿔 넣기 population LIF / f-LIF (10-30) | 91.56 / 91.47 | 98.41 / 98.36 | S 83.37 / 82.81 | 10.01 / 11.02 |
| 덧붙이기 B형 population LIF / f-LIF (10-30) | 92.20 / 92.06 | 98.57 / 98.56 | S 85.96 / 85.41 | 12.37 / 13.49 |

| 비교 | seed 42 / 7 / 2026 차 (%p) | 평균 | 판정 | energy A/B |
|---|---|---|---|---|
| **M1 (주) query population LIF − Spikformer식** | −0.23 / −0.24 / +0.32 | −0.05 | 차이 없음 | 1.16 (기준 (2) 미충족) |
| **M1 (주) query population f-LIF − Spikformer식** | −0.38 / −0.41 / +0.17 | −0.20 | 차이 없음 | 1.28 (미충족) |
| M2 query − 바꿔 넣기, population LIF | +0.72 / +0.38 / +0.73 | **+0.61** | **좋음** | 1.11 |
| M2 query − 바꿔 넣기, population f-LIF | +0.49 / +0.01 / +1.12 | **+0.54** | **좋음** | 1.11 |
| M3 query − B형, population LIF | −0.18 / +0.02 / +0.06 | −0.03 | 차이 없음 | 0.90 |
| M3 query − B형, population f-LIF | +0.12 / −0.34 / +0.10 | −0.04 | 차이 없음 | 0.91 |
| (보고) query population f-LIF − population LIF | −0.15 / −0.16 / −0.15 | −0.16 | 차이 없음 | 1.10 |

**사전 예상과 비교:**
- M1 "차이 없음, 기준 (2) 미충족": 맞았다.
- M2 "+0.3 ~ +0.7, 하나는 좋음일 수 있음": 크기는 맞았고, 둘 다 "좋음"이었다.
- M3 "차이 없음": 맞았다.

**읽는 법 (탐색, seed 3):**
- **바꿔 넣기의 손해는 MIT-BIH에서도 query로 사라진다.** 바꿔 넣기 population은 S 부류(심실상성 이소성) F1이 83.4 / 82.8로 낮았다. query는 86.2 / 85.7로 Spikformer식(85.3)보다 오히려 높다.
  - CinC Q1(query − 바꿔 넣기 +3.1 / +5.8 %p)과 방향이 같다. 크기는 MIT-BIH가 훨씬 작다.
- **F 부류(융합, 시험 241개)는 Spikformer식보다 1 %p가량 낮다.** 그래서 macro-F1 합계는 Spikformer식과 같아진다.
- B형과는 같은 점수이고, energy는 0.90배다. MIT-BIH에서는 연결 방식이 query든 덧붙이기든 Spikformer식과 구분되지 않는다. 심박 하나가 token 11개라 attention이 이미 전부를 보기 때문으로 보인다(10-30 해석과 같음).

**2단계 조건:** query population 둘 다 M1 "좋음"이 아니다. 그래서 사전 고정한 2단계를 시작한다.
- 대기열: `scripts/queues/mitbih-query-tune-20261101.txt` (`make_queue_mitbih_query.sh tune`)
- 36 run = 최고 learning rate {0.0025, 0.005, 0.01, 0.02} × {query population LIF, query population f-LIF, Spikformer식} × seed 3, 모두 `VAL=1`(학습 파일 80 / 20 분할)
- suite `flif-v1-mitbih-query-tune`
- 이 commit 뒤 NSMT/에서 tmux `flif_mbq2`로 `bash scripts/gpu_pool2.sh nsmt_flif_v1/classification/scripts/queues/mitbih-query-tune-20261101.txt 0,1,2,3,0,1,2,3`(8칸)을 띄운다. 끝나는 시각은 어림하지 않는다.

**commit:** 이 항목, `results/flif-v1-mitbih-query/{raw.txt, pool_runs.txt}`, `results/flif-v1-mitbih-query-summary.md`를 commit 하고 `exp/nsmt-flif-neo`만 push 한다.

---

## 2026-11-02 13:16 KST — MIT-BIH query 2단계 결과: learning rate 튜닝 (36 run, 학습 파일 80 / 20 분할) — **validation으로 고른 lr은 query population LIF 0.02, query population f-LIF 0.01(기본), Spikformer식 0.005. 고른 lr − 기본은 모두 차이 없음. 각자 고른 lr에서도 query population − Spikformer식은 +0.35 / +0.22 %p로 차이 없음(energy 1.16·1.30배, 기준 (2) 미충족). lr을 바꿔도 MIT-BIH 결론은 그대로다: query population은 Spikformer식과 같다**

**직전 commit:** `af6e553de` (1단계 결과).

**기록이 늦었다:** 36 run은 2026-11-01 19:39:01–21:08:11에 끝났다. 이 항목은 11-02 13:16에 쓴다(약 16시간 늦음). 세션이 끝나 완료 알림이 사용자의 "세션 이어서 진행" 요청과 함께 도착했다.

**실행:**
- pool 8칸(GPU당 2개)에서 돌았다. 다른 대화의 ETT 작업과 GPU를 나눠 썼다.
- 36/36 RESULT, SKIP 0, 모두 30/30 epoch, sha `af6e553de`다. run 시간은 338–1,560 s다.
- **점검:** 36줄 모두 `dir`이 자기 `<조건>_lr<LR>_v1` 폴더와 `_mbval` 접미사를 가리킨다. (조건, lr, seed) 중복은 없다.
- 결과: `classification/results/flif-v1-mitbih-query-tune/{raw.txt, pool_runs.txt}`
- 요약: `summarize_mitbih_query.py --tune` → `results/flif-v1-mitbih-query-tune-summary.md`

### 모든 learning rate (seed 3 평균 ± 표준편차; validation = 학습 파일의 20 %, test = 30 % 시험 파일, 모두 마지막 epoch 가중치; * 기본, 굵게 = 고른 값)

| 모델 | lr 0.0025 | 0.005 | 0.01* | 0.02 |
|---|---|---|---|---|
| query population LIF, validation | 91.77 ± 0.32 | 92.16 ± 0.23 | 92.01 ± 0.29 | **92.28 ± 0.40** |
| 〃 test | 91.09 ± 0.59 | 91.22 ± 0.15 | 91.50 ± 0.45 | **91.66 ± 0.44** |
| query population f-LIF, validation | 91.85 ± 0.10 | 92.07 ± 0.14 | **92.49 ± 0.28** | 92.41 ± 0.16 |
| 〃 test | 91.15 ± 0.21 | 91.56 ± 0.47 | **91.52 ± 0.29** | 91.41 ± 0.34 |
| Spikformer식, validation | 91.93 ± 0.19 | **92.60 ± 0.46** | 92.43 ± 0.19 | 92.29 ± 0.20 |
| 〃 test | 91.17 ± 0.46 | **91.31 ± 0.13** | 91.76 ± 0.40 | 91.57 ± 0.47 |

energy(µJ)는 lr에 따라 거의 변하지 않는다. query population LIF는 10.7–11.1, f-LIF는 11.8–12.3, Spikformer식은 9.3–9.5다.

### 사전 고정 판정 (test, seed별 짝)

| 비교 | seed 42 / 7 / 2026 차 (%p) | 평균 | 판정 | energy A/B |
|---|---|---|---|---|
| T1 query population LIF @0.02 − @0.01 | +0.32 / −0.64 / +0.78 | +0.15 | 차이 없음 | 0.99 |
| T1 query population f-LIF | 기본(0.01)을 골랐다 | | | |
| T1 Spikformer식 @0.005 − @0.01 | −0.13 / −0.98 / −0.23 | −0.45 | 차이 없음 | 1.00 |
| **T2 (주) query population LIF @0.02 − Spikformer식 @0.005** | +0.76 / −0.03 / +0.32 | **+0.35** | **차이 없음** | 1.16 (기준 (2) 미충족) |
| **T2 (주) query population f-LIF @0.01 − Spikformer식 @0.005** | +0.48 / −0.00 / +0.18 | **+0.22** | **차이 없음** | 1.30 (미충족) |
| (보고) query population LIF − Spikformer식, 둘 다 @0.01 | +0.31 / −0.37 / −0.70 | −0.25 | 차이 없음 | 1.17 |
| (보고) query population f-LIF − Spikformer식, 둘 다 @0.01 | +0.35 / −0.98 / −0.06 | −0.23 | 차이 없음 | 1.29 |

**사전 예상과 비교:**
- "대부분 0.005 또는 0.01을 고름": 셋 중 둘이 맞았다. query population LIF는 0.02를 골랐다.
- "T2 차이 없음": 맞았다.

**읽는 법 (탐색, seed 3):**
- **lr은 test를 크게 바꾸지 않는다.**
  - 네 값 사이의 test 차이는 모델마다 최대 0.4–0.6 %p다. seed 간 표준편차(0.13–0.59)와 비슷한 크기다.
  - 일관된 경향은 하나뿐이다. 가장 작은 lr 0.0025가 세 모델 모두에서 가장 낮다(기본 대비 −0.4 ~ −0.6 %p).
- **validation 선택은 test와 잘 맞지 않는다.**
  - Spikformer식은 validation이 가장 높은 0.005(92.60)를 골랐다. 그런데 그 test(91.31)는 네 값 중 두 번째로 낮다.
  - validation 차이(0.1–0.7 %p)가 seed 흔들림 수준이라, 이 범위에서 lr을 고르는 일 자체가 잡음에 가깝다.
- **결론:** lr을 고르든 기본으로 두든, MIT-BIH에서 query population은 Spikformer식과 같다(−0.25 ~ +0.35 %p). energy는 1.16–1.30배라 기준 (2)를 채우지 못한다.
  - 1단계와 합치면, query 형태는 바꿔 넣기의 손해(S 부류)를 없애지만 Spikformer식이나 B형보다 낫지는 않다.
  - 그 이유로 두 가지를 본다. 심박 하나가 token 11개라 attention이 이미 전부를 본다. 또 심박 단위 무작위 분할이라 과제가 쉽고 천장에 가깝다(macro-F1 약 92).
- 80 % 학습의 영향: 같은 기본 lr에서 Spikformer식 test는 92.22(전체 학습, 1단계) → 91.76(80 %)이다. 그래서 2단계 숫자는 2단계 안에서만 비교했다.

**한계:**
- seed 3, lr만 바꿨다.
- validation이 하나의 20 % 분할이다.
- 마지막 epoch 가중치를 쓴다(ECG 학습 틀).
- MIT-BIH는 T = N memory 주장을 시험하지 못한다.

**다음 후보 (사용자 결정):** MIT-BIH에서는 더 할 것이 적다고 본다. query 형태의 남은 확인은 CinC 쪽이다.
- population memoryless fold 1–4
- Spikformer식 90 epoch fold 1–4

**commit / tag:** 이 항목, `results/flif-v1-mitbih-query-tune/{raw.txt, pool_runs.txt}`, `results/flif-v1-mitbih-query-tune-summary.md`를 commit 한다. annotated tag `exp/nsmt-flif-neo-20261102-mbquery`(MIT-BIH query 묶음 완료: 1단계 6 + 2단계 36 run)를 붙이고, `exp/nsmt-flif-neo`와 이 tag만 push 한다.

---

## 2026-11-02 13:54 KST — 사전 고정 + 구현: query 형태 population의 T = N memory를 CinC fold 0–4로 확인하고, 그 몫을 "순서"와 "순서 없는 누적"으로 나눈다 (사용자 결정 11-02) — population memoryless fold 1–4 (24 run) + Neocortex만 순서를 섞은 대조 fold 0–4 (30 run); 새 옵션 `--neo_shuffle`, 기존 경로 비트 동일, 점검 c50·c51·c53 통과, smoke 3/3 (첫 시도에서 결함 1건을 잡아 고침)

**직전 commit:** `b60900592` (MIT-BIH query 묶음 결과, tag `exp/nsmt-flif-neo-20261102-mbquery`).

**사용자 결정 (11-02):** "population memoryless" 설명을 들은 뒤 "오케이 진행하자. 1. 나머지 fold와 2. 순서의 영향"이라고 했다.
- 1번은 10-31 B(population memory 몫, fold 0만)를 fold 1–4로 넓히는 것으로 읽었다.
- 2번은 그 memory 몫이 시간 순서에서 오는지 가르는 것으로 읽었다. 설명에서 "순서와 누적을 함께 없앤다 — 순서인지는 모른다"고 한 부분이다.
- 2번은 1번과 같은 5 fold로 한다. fold 하나는 ±2 %p 흔들려서, fold 0만으로는 1번과 같은 약점이 남기 때문이다.

**질문:** query 형태 population neuron의 T = N memory 몫(fold 0: +1.38 / +1.19 %p)이 다섯 fold에서도 유지되는가? 유지된다면 그것은 "앞 token들의 시간 순서"에서 오는가, 아니면 "여러 token을 쌓은 요약"에서 오는가?

**세 모델 (모두 query 형태: Neocortex 출력 = attention query, Hippocampus 자기 token = key·value; 보조 손실 0, `--neo_grad 1.0`, 90 epoch, lr 1e-3):**

| 이름 | Neocortex가 token을 처리하는 방식 | token i의 Neocortex 상태에 담기는 것 |
|---|---|---|
| 순서대로 (`nsmt4q_pop_n`, 기존) | 시간 순서대로 117 step, 막전위가 이어짐 | token 1 … i (과거, 시간 순서) |
| **Neocortex만 섞기** (`nsmt4q_pop_n_nshuf`, 새) | 섞은 순서대로 117 step, 막전위가 이어짐. 출력은 원래 token 자리로 되돌림 | 섞은 순서에서 i보다 앞선 token들 (시간 순서가 아닌 무작위 묶음) |
| memoryless (`nsmt4q_pop_n_nomem`) | token마다 정지 상태에서 1 step | token i 하나 |

- **섞는 방법:** 10-28 순서 섞기와 같다(`token_order.TokenShuffle`).
  - 학습 때는 표본마다 117 token의 무작위 순열을 쓴다. 순열은 모델 전용 생성기(seed + 1)에서 뽑으므로, 초기값·데이터 순서·crop 등 다른 난수는 그대로다.
  - 검증·시험 때는 모든 창에 고정 순열 `default_rng(0).permutation(117)`을 쓴다.
- **10-28 `--token_shuffle`과 다른 점:** 그때는 Hippocampus와 Neocortex의 순서를 함께 섞었다. 이번에는 **Neocortex만** 섞고 출력을 원래 자리로 되돌린다.
  - 그래서 token i의 Neocortex 출력은 여전히 Hippocampus token i의 query다.
  - Hippocampus의 key·value와 상대 위치 보정은 진짜 순서를 그대로 본다.
  - 바뀌는 것은 Neocortex 상태가 담는 이력의 "순서"뿐이다.
- **누적량은 같다.** 두 모델 모두 출력 자리마다 담긴 token 수가 1, 2, …, 117로 같은 묶음이다. 어떤 token이 담기는지만 다르다.

**조건 (seed 42 / 7 / 2026, suite `flif-v1-rhythm-order-cinc`):**
- `nsmt4q_pop_lif_nshuf`, `nsmt4q_pop_flif_nshuf` × fold 0–4 = **30 run**
- `nsmt4q_pop_lif_nomem`, `nsmt4q_pop_flif_nomem` × fold 1–4 = **24 run**. fold 0은 10-31 후속 묶음 run이다.
- 합계 54 run. 순서대로 run(fold 0–4)은 기존 run을 쓴다.

**판정 (사전 고정, `summarize_order.py` docstring):** neuron마다 5 fold × 3 seed = 15쌍(같은 fold·seed끼리 짝)이다. 평균 ≥ +0.5 %p이고 15쌍 중 10쌍 이상이면 "좋음", 거울이면 "나쁨"이다. 95 % t 구간(자유도 14)과 fold별 판정(평균 ≥ +0.5 %p, 2/3 seed)을 함께 적는다. 값이 빠지거나 중복되거나 유한하지 않으면 "미완"이다.
- **A (주) memory 몫** = 순서대로 − memoryless
- **B (주) 순서 몫** = 순서대로 − Neocortex만 섞기. "좋음"은 "순서가 도움", "나쁨"은 "섞은 쪽이 더 좋음"이다.
- **C 순서 없는 누적 몫** = Neocortex만 섞기 − memoryless
- **보고:** 섞기·memoryless − Spikformer식 30 epoch(15쌍), energy 비

**읽는 법 (미리 적음):**

| A | B | C | 해석 |
|---|---|---|---|
| 좋음 | 좋음 | 차이 없음 | memory 몫은 시간 순서(과거의 흐름) 덕분이다 |
| 좋음 | 차이 없음 | 좋음 | memory 몫은 순서와 무관한 누적, 즉 여러 token의 요약 덕분이다 |
| 좋음 | 좋음 | 좋음 | 둘 다 기여한다 |
| 좋음 | 나쁨 | 좋음 | 누적은 도움이 되지만, 시간 순서는 오히려 방해다 |
| 차이 없음 | — | — | fold 0의 memory 몫은 다섯 fold에서 유지되지 않는다. B·C는 보고만 한다 |

**사전 예상:**
- A: 두 neuron 모두 "좋음"이고 15쌍 평균은 +0.8 ~ +1.5 %p일 것이다.
- B: "차이 없음"(−0.5 ~ +0.7 %p)일 것이다. Spikformer식은 순서를 섞어 학습해도 같은 점수였고(10-29), query 형태에서는 Hippocampus attention이 이미 순서를 본다.
- C: A와 비슷한 크기로 "좋음"일 것이다.
- 따라서 예상하는 해석은 표의 둘째 줄("요약" 덕분)이다.

**코드 (`nsmt_flif_v1/classification/`; 기존 경로 비트 동일):**
- `model.py`: `neo_shuffle` 옵션을 추가했다.
  - `neo_forward`에서 Neocortex 입력을 순열대로 섞어 임베딩과 2개 층을 돌린 뒤, 출력(임베딩 스파이크 포함)을 역순열로 되돌린다.
  - Hippocampus 쪽은 그대로다.
  - memoryless, `hippo_xattn` 없음, 양방향, popk stream, `token_shuffle`과는 함께 쓰지 못하게 막았다.
  - `TemporalBlock`은 `org_seq`를 쓰지 않음을 확인했다(보조 손실 0이기도 하다).
- `token_order.py`: `permute_tokens_det`(새 함수)를 추가했다. 기존 `permute_tokens`(10-28 `--token_shuffle`이 씀)는 그대로다. 아래 smoke 결함 참고.
- `load_model.py`: `neo_shuffle`을 전달한다.
- `config.py`: `--neo_shuffle`(폴더 접미사 `_nshuf`)을 추가했다.
- `scripts/run_rhythm_addneo.sh`: `nsmt4q_pop_{lif,flif}_nshuf` 두 조건을 추가했다. 돌고 있지 않음을 확인한 뒤 수정했다.
- `summarize_order.py`, `scripts/make_queue_order.sh` (새 파일)
- `check_cls.py`: c53을 추가했다.

**점검:**
- **기존 경로 비트 동일:** 수정 전 기준을 GPU에서 두 번 만들어 같음을 먼저 확인했다. 수정 뒤 13개 항목이 모두 비트 단위로 같다(`fw_identity_nshuf.py save` → 수정 → `compare`). 항목은 다음과 같다.
  - CinC 크기의 새 모델 4종(query population LIF, 바꿔 넣기 LIF, 덧붙이기 LIF, query memoryless LIF)의 초기 state_dict, 학습 모드 출력, 모든 parameter의 기울기
  - 실제 학습된 query population LIF(seed 42, fold 0) checkpoint의 평가 로짓
- **c53 (새, 통과; `results/checks/check_cls_c50_c51_c53_20261102.txt`):** 실제 `nsmt4q_pop_lif` seed 42 fold 0 설정과 학습된 가중치로 확인했다.
  - (a) 옵션을 켜도 parameter가 늘지 않고 초기 가중치가 같다.
  - (b) 평가 때 Neocortex 출력이 "고정 순열로 섞기 → 정상 모델의 임베딩·2개 층 → 역순열" 손 계산과 비트 단위로 같고, 섞지 않은 출력과는 다르다. 모델 전체 로짓도 같은 손 계산 Neocortex를 끼운 정상 모델과 같다. 스파이크 11,054개로, 검사가 비어 있지 않다.
  - (c) 학습 때 순열은 표본마다 다르고(8/8), 각 행이 순열이다. 두 번 부르면 달라지고, 전역 torch 난수를 건드리지 않는다.
  - (d) Neocortex 입력 token 40을 바꾸면, 섞은 모델은 섞은 순서에서 40 이후인 token 32개만 바뀐다. 그 가운데에는 시간상 40보다 앞선 token도 있다. 정상 모델은 40 이후 token 77개만 바뀐다.
  - (e) memoryless, `hippo_ssa`, 양방향과 함께 쓰면 거부된다.
  - 폴더 접미사는 `…_xaquery_ng1_nshuf_psi0.5_f0`이다.
  - 처음 실행에서는 폴더 이름 검사만 실패했다. 제가 쓴 기대값(`_nshuf`가 `_f0` 바로 앞)이 실제 위치(`_ng1` 뒤)와 달랐다. 기대값을 실제 위치로 고친 뒤 통과했다. 기능 검사는 처음부터 모두 통과했다.
- **smoke가 잡은 결함 (고침):**
  - 처음 구현은 출력을 원래 자리로 되돌릴 때 `torch.gather`(`permute_tokens`)를 썼다.
  - 학습(`train_rhythm.py`)은 `torch.use_deterministic_algorithms(True)`를 켠다. 그런데 기울기가 흐르는 텐서에 쓴 `gather`의 역전파(`scatter_add`)는 CUDA에서 결정적 구현이 없다. 그래서 첫 smoke의 섞기 두 run이 첫 학습 step에서 `RuntimeError`로 끝났다(`results/smoke-order-cinc-20261102/raw.txt`의 SKIP 2줄; memoryless smoke는 통과).
  - 10-28 `--token_shuffle`은 기울기가 없는 입력 token만 섞어서 이 문제가 없었다.
  - c53 첫 판은 결정적 모드에서 역전파를 해 보지 않아 이것을 놓쳤다.
  - **고친 방법:** 새 함수 `permute_tokens_det`(`index_select`, CUDA 역전파가 결정적)로 바꿨다. 순방향 값은 `gather` 판과 비트 단위로 같고, 기울기는 역순열한 값과 같으며 반복해도 같음을 결정적 모드 GPU에서 확인했다.
  - c53에 (f)를 더했다: 결정적 모드에서 학습 step 역전파가 돌고, Neocortex에 기울기가 닿고(|grad| 4.1e4), 같은 순열로 두 번 돌리면 기울기가 같다. 고친 뒤 기존 경로 13개 항목 비트 동일, c50·c51·c53 통과를 다시 확인했다.
- **c50·c51 재통과:** dual-path·query forecaster 점검이다.
- **요약 스크립트:** 새 run이 없는 상태에서 돌리면 기존 값이 재현된다(Spikformer식 @30 5-fold 65.74, query population 67.73 / 67.58, memoryless fold 0 65.22 / 65.28). 새 비교는 모두 "미완"이다.
- **smoke** (1 epoch, seed 42): 3/3이 학습·시험·energy까지 끝났다.
  - 첫 시도(`results/smoke-order-cinc-20261102/raw.txt`): `nsmt4q_pop_lif_nomem` fold 1은 통과했다(score 0.3198, 80 s). 섞기 두 run은 위 결함으로 SKIP이었다.
  - 고친 뒤(`results/smoke-order-cinc-20261102b/raw.txt`): `nsmt4q_pop_lif_nshuf` fold 0은 0.3411, 128.0 µJ, 787 s다. `nsmt4q_pop_flif_nshuf` fold 2는 0.3482, 150.8 µJ, 861 s다.
  - `logargs.txt`: `neo_shuffle` True / `neo_memoryless` False(섞기), 반대(memoryless). `hippo_xattn_mode` query, `alpha`(보조 손실) 0.0, `neo_grad` 1.0, soma 0.5 / 1.0, fold가 의도와 같다. 폴더 접미사는 `_nshuf_psi…_f0`, `_nomem_psi…_f1`이다.
  - parameter 수는 세 모델 모두 1,269,064개로, 기존 query population과 같다.

**실행:**
- NSMT/에서 tmux `flif_order`로 `bash scripts/gpu_pool2.sh nsmt_flif_v1/classification/scripts/queues/order-20261102.txt 0,1,2,3,0,1,2,3`(8칸)을 띄운다.
- 섞기 30 run(fold 0부터)을 먼저, memoryless 24 run을 나중에 돌린다.
- 지금 GPU 4개 모두 다른 대화의 작업으로 사용률 100 %다.
- 실측 run 시간은 순서대로 population이 9,829–11,323 s(10-31, 8칸), memoryless가 1,979–2,037 s였다. 끝나는 시각은 어림하지 않는다.

**한계:**
- 섞은 모델에서는 token i의 상태에 시간상 뒤의 token도 섞여 들어간다. Hippocampus attention은 원래 모든 token을 보므로 모델 전체로는 새 정보가 아니다. 그러나 Neocortex 상태로서는 순서대로 모델이 볼 수 없는 정보다.
- 시험 순서가 고정 순열 하나다.
- token이 반씩 겹쳐서 0.5 s 안의 순서는 남는다.
- 순서대로 run과 memoryless fold 0은 다른 날(10-30·10-31)에 학습됐다.

**commit:** 이 항목, 코드, 점검·smoke 결과를 commit 하고 `exp/nsmt-flif-neo`만 push 한 뒤 pool을 시작한다.

---

## 2026-11-03 08:57 KST — memory·순서 묶음 결과 (54 run) — **query 형태 population의 T = N memory 몫은 다섯 fold에서 유지된다(population LIF +2.40 %p, f-LIF +1.37 %p, 둘 다 좋음). 그 대부분은 Neocortex가 token을 시간 순서대로 처리한 몫이다(순서 몫 +1.65 / +1.25 %p, 둘 다 좋음, 계산량 같음). 순서 없는 누적 몫은 작다(+0.74 좋음·경계 / +0.12 차이 없음). 사전 예상("순서 몫 차이 없음, 요약 덕분")은 틀렸다. 보고 전용: 순서 몫은 주로 AF F1에서 나오고 Noisy F1은 떨어진다. memoryless 대조는 population Neocortex가 거의 발화하지 않아(0.1 % / 0.7 %) memory만 없앤 대조가 아니다**

**직전 commit:** `b3461104a` (사전 고정 + 구현, 2026-11-02 13:54 항목).

**목적:** 사전 고정 항목의 질문 그대로다. query 형태 population neuron의 T = N memory 몫이 다섯 fold에서도 유지되는가? 유지된다면 "앞 token들의 시간 순서"에서 오는가, "여러 token을 쌓은 요약"에서 오는가?

**branch / 기준:** `exp/nsmt-flif-neo`, 코드 기준 commit `b3461104a`(54 run 모두 이 sha). 순서대로 run(fold 0: 10-30–10-31, fold 1–4: 10-31–11-01)과 memoryless fold 0(10-31)은 기존 run이다(run 폴더 날짜). 기존 경로가 비트 단위로 같음은 사전 고정 때 확인했다(13개 항목).

**코드 변경 (결과를 본 뒤):** `summarize_order.py` 끝에 **보고 전용** 블록(부류별 F1, 발화율)을 덧붙였다. 사전 고정 출력은 바뀌지 않았다. 덧붙이기 전 출력과 diff 하면 추가된 줄만 나온다. 모델·학습 코드는 바꾸지 않았다.

**데이터:** PhysioNet/CinC 2017 단일 유도 ECG 4부류(N, AF, Other, Noisy). 기존 5-fold 분할 fold 0–4, crop 없음. 선택은 validation score(best-validation 가중치), 판정은 test CinC score다. CinC score는 N·AF·Other F1의 평균이고 Noisy는 뺀다.

**환경:** `snn_recall` conda env, GPU 4개 8칸. 다른 대화(wt-flif-pop-v3)의 작업과 GPU를 나눠 썼다.

**명령:**
- NSMT/에서 tmux `flif_order`: `bash scripts/gpu_pool2.sh nsmt_flif_v1/classification/scripts/queues/order-20261102.txt 0,1,2,3,0,1,2,3`
- 대기열 한 줄: `COND=<조건> FOLD=<f> DATA=CINC2017 SUITE=flif-v1-rhythm-order-cinc LR=0.001 EPOCHS=90 bash nsmt_flif_v1/classification/scripts/run_rhythm_addneo.sh <seed>`
- 요약: `nsmt_flif_v1/classification/`에서 `LD_LIBRARY_PATH=/home/yschoi/.conda/envs/snn_recall/lib /home/yschoi/.conda/envs/snn_recall/bin/python summarize_order.py`

**seed / hyperparameter:** seed 42 / 7 / 2026. 90 epoch, lr 1e-3, D 384, 8 head, patch 64, keep_ratio 0.15, Neocortex 2 layer, MLP ratio 1.0, T_h 4, 보조 손실 0, `--neo_grad 1.0`, soma 가중치 초기값 0.5(LIF) / 1(f-LIF), f-LIF α 0.5.

**실행 점검:**
- pool은 11-02 13:54:11에 처음 START했고 11-03 08:51:55에 마지막으로 DONE했다. DONE 54개, SKIP 0개다. `gpu_pool2.sh`는 늘 rc=0을 쓰므로 SKIP 줄로 확인했다.
- `raw.txt`에 RESULT가 54줄 있고, 모두 sha `b3461104a`다. (조건, fold, seed) 중복이 없고, 조건·fold마다 seed가 3개다.
- 54개 폴더 모두 `log/final+result.csv`, `log/best_log_0.csv`, `logargs.txt`, `model_state/{best+model.pt,config.pt}`가 있다.
- `logargs.txt` 값:
  - 섞기 30 run: `neo_shuffle` True, `neo_memoryless` False
  - memoryless 24 run: `neo_shuffle` False, `neo_memoryless` True
- 실측 run 시간은 섞기가 13,314–23,128 s, memoryless가 1,437–2,358 s다.
  - GPU를 나눠 쓴 정도가 run마다 달랐다. 순서대로 run도 fold 0은 10,379–32,374 s, fold 1–4는 9,829–11,323 s였다.
  - 그래서 섞기가 본래 느리다는 뜻으로 읽지 않는다.
- 감시 작업은 08:52:38에 끝을 알렸고, 이 항목은 08:57에 쓴다. 늦게 기록한 것은 없다.
- pool 기록은 `log/order-pool.log`를 `results/flif-v1-rhythm-order-cinc/pool_runs.txt`로 복사했다.

**결과 (사전 고정 판정; `results/flif-v1-order-summary.md`; test CinC score %, seed 3개 평균):**

| 모델 | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | 5-fold 평균 | energy µJ |
|---|---|---|---|---|---|---|---|
| Spikformer식 @30 | 65.60 | 66.30 | 65.89 | 64.44 | 66.46 | 65.74 | 126.8 |
| query pop LIF 순서대로 | 66.60 | 67.81 | 66.84 | 68.30 | 69.09 | 67.73 | 158.0 |
| query pop LIF memoryless | 65.22 | 65.42 | 64.63 | 65.29 | 66.08 | 65.33 | 148.8 |
| query pop LIF Neocortex만 섞기 | 66.18 | 66.55 | 65.37 | 65.72 | 66.53 | 66.07 | 158.7 |
| query pop f-LIF 순서대로 | 66.47 | 68.91 | 65.78 | 67.95 | 68.77 | 67.58 | 179.7 |
| query pop f-LIF memoryless | 65.28 | 65.99 | 64.96 | 66.63 | 68.16 | 66.20 | 150.2 |
| query pop f-LIF Neocortex만 섞기 | 65.97 | 66.83 | 65.43 | 66.76 | 66.62 | 66.32 | 178.1 |

| 비교 (15쌍) | 평균 (%p) | 95 % t 구간 | 앞선 쌍 | 판정 | fold별 (평균, 판정) | energy 비 |
|---|---|---|---|---|---|---|
| **A** memory 몫 pop LIF (순서대로 − memoryless) | **+2.40** | [+1.48, +3.32] | 14/15 | **좋음** | f0 +1.38 좋음; f1 +2.39 좋음; f2 +2.21 좋음; f3 +3.01 좋음; f4 +3.00 좋음 | 1.06 |
| **A** memory 몫 pop f-LIF | **+1.37** | [+0.59, +2.16] | 12/15 | **좋음** | f0 +1.19 좋음; f1 +2.93 좋음; f2 +0.82 차이 없음; f3 +1.32 좋음; f4 +0.61 좋음 | 1.20 |
| **B** 순서 몫 pop LIF (순서대로 − 섞기) | **+1.65** | [+0.64, +2.67] | 11/15 | **좋음** | f0 +0.42 차이 없음; f1 +1.26 좋음; f2 +1.47 좋음; f3 +2.58 좋음; f4 +2.55 좋음 | 1.00 |
| **B** 순서 몫 pop f-LIF | **+1.25** | [+0.58, +1.93] | 12/15 | **좋음** | f0 +0.50 차이 없음; f1 +2.08 좋음; f2 +0.35 차이 없음; f3 +1.19 좋음; f4 +2.15 좋음 | 1.01 |
| C 순서 없는 누적 몫 pop LIF (섞기 − memoryless) | +0.74 | [−0.07, +1.56] | 10/15 | 좋음 | f0 +0.96 좋음; f1 +1.13 좋음; f2 +0.74 좋음; f3 +0.43 차이 없음; f4 +0.45 차이 없음 | 1.07 |
| C 순서 없는 누적 몫 pop f-LIF | +0.12 | [−0.76, +1.01] | 8/15 | 차이 없음 | f0 +0.69 좋음; f1 +0.85 좋음; f2 +0.47 차이 없음; f3 +0.14 차이 없음; f4 −1.54 나쁨 | 1.19 |

- 같은 쌍끼리의 차이이므로 A = B + C가 성립한다: 2.40 ≈ 1.65 + 0.74, 1.37 = 1.25 + 0.12(반올림).
- population LIF의 C "좋음"은 경계에 있다.
  - 평균 +0.74 %p로, 정확히 10/15쌍이다.
  - 95 % 구간 [−0.07, +1.56]이 0을 포함한다.
  - fold별로 좋음은 3/5다.

**읽는 법 표에 대기 (사전 고정):**
- population LIF: A 좋음 · B 좋음 · C 좋음(경계) → 셋째 줄 "둘 다 기여한다". 다만 크기는 순서 몫이 누적 몫의 두 배 남짓이다.
- population f-LIF: A 좋음 · B 좋음 · C 차이 없음 → 첫째 줄 "memory 몫은 시간 순서(과거의 흐름) 덕분이다".

**사전 예상과 비교:**

| | 예상 | 결과 |
|---|---|---|
| A | 둘 다 좋음, +0.8 ~ +1.5 %p | 둘 다 좋음. LIF +2.40은 범위보다 크고, f-LIF +1.37은 범위 안 |
| B | 차이 없음 (−0.5 ~ +0.7 %p) | **둘 다 좋음 (+1.65 / +1.25) — 틀림** |
| C | A와 비슷한 크기로 좋음 | LIF +0.74 좋음(경계), f-LIF +0.12 차이 없음 — 틀림 |
| 해석 | 둘째 줄("요약" 덕분) | LIF 셋째 줄, f-LIF 첫째 줄 — 틀림 |

- 예상의 근거 둘 가운데 첫째는 "Spikformer식은 순서를 섞어 학습해도 같은 점수(10-29, −0.06 %p)"였다.
  - 이 사실은 Hippocampus attention이 순서를 쓰지 않는다는 뜻이었다. Neocortex도 쓰지 못한다는 뜻은 아니었다.
- 둘째 근거는 "query 형태에서는 Hippocampus attention이 이미 순서를 본다"였다.
  - Hippocampus는 상대 위치 보정으로 거리를 보기는 한다. 하지만 Neocortex가 나르는 순서 정보를 대신하지 못했다.
- fold 0만 보면 B는 두 neuron 모두 "차이 없음"이었다(+0.42 / +0.50).
  - 11-02 중간 확인(fold 0, 15쌍 가운데 3쌍)이 예상과 같은 방향으로 보인 이유다.
  - B가 커진 것은 fold 1–4에서였다. 다섯 fold로 하기로 한 사전 결정이 결론을 바꿨다.

**보고 (사전 고정 보고 항목): 섞기·memoryless − Spikformer식 @30 (15쌍)**

| 비교 | 평균 (%p) | 95 % t 구간 | 앞선 쌍 | 판정 | energy 비 |
|---|---|---|---|---|---|
| 섞기 pop LIF − Spikformer식 | +0.33 | [−0.51, +1.17] | 10/15 | 차이 없음 | 1.25 |
| memoryless pop LIF − Spikformer식 | −0.41 | [−0.90, +0.08] | 4/15 | 차이 없음 | 1.17 |
| 섞기 pop f-LIF − Spikformer식 | +0.58 | [−0.29, +1.46] | 10/15 | 좋음 (구간이 0 포함) | 1.40 |
| memoryless pop f-LIF − Spikformer식 | +0.46 | [−0.42, +1.35] | 8/15 | 차이 없음 | 1.18 |

- 10-31·11-01에는 query population이 Spikformer식보다 좋았다(+1.99 / +1.84 %p). Neocortex의 순서를 없애면 이 이득은 대부분 사라진다(+0.33 / +0.58).

**보고 전용 (결과를 본 뒤 추가, 사전 고정 아님; 같은 파일 끝 블록):**

| 차이 (%p, 15쌍 평균) | macro-F1 | F1 N | F1 AF | F1 Other | F1 Noisy |
|---|---|---|---|---|---|
| A pop LIF | +0.12 | −0.22 | +5.68 | +1.73 | −6.70 |
| B pop LIF | +0.67 | −0.24 | +4.63 | +0.58 | −2.29 |
| C pop LIF | −0.54 | +0.01 | +1.06 | +1.16 | −4.41 |
| A pop f-LIF | +0.60 | −0.38 | +3.00 | +1.50 | −1.73 |
| B pop f-LIF | +0.55 | −0.16 | +3.23 | +0.69 | −1.57 |
| C pop f-LIF | +0.05 | −0.22 | −0.23 | +0.81 | −0.16 |

- **순서 몫은 주로 AF F1이다**(+4.63 / +3.23 %p). Other F1은 +0.58 / +0.69 %p, N은 −0.24 / −0.16 %p다.
- **Noisy F1은 순서대로 쪽이 낮다**(B −2.29 / −1.57, A −6.70 / −1.73).
  - Noisy를 포함한 macro-F1로 보면 B는 +0.67 / +0.55, A는 +0.12 / +0.60이다.
  - population LIF의 memory 몫은 CinC score로는 +2.40 %p인데, macro-F1로는 거의 없다. memoryless population LIF의 Noisy F1(52.97)이 일곱 모델 가운데 가장 높아서다.
- **Neocortex 발화율** (평균, `rho_neo`):

  | 대조 | pop LIF | pop f-LIF |
  |---|---|---|
  | 순서대로 | 0.0629 | 0.0644 |
  | 섞기 | 0.0767 | 0.0607 |
  | memoryless | 0.0011 | 0.0074 |

  - **memoryless population Neocortex는 거의 발화하지 않는다.**
    - 비교하면 LIF memoryless(fold 0, 10-31 학습)는 0.0373이다.
    - population neuron은 정지 상태에서 한 step만 받으면, member(τ 4–32)와 soma(τ 2)를 거치며 입력이 줄어 문턱에 거의 닿지 않는 것으로 보인다(판단, 미확인).
    - 그래서 population의 memoryless 대조는 "memory만 없앤 Neocortex"가 아니라 "query가 거의 0인 Neocortex"에 가깝다.
    - 10-31·11-01의 "population memory 몫 +1.38 / +1.19"와 이번 A·C에도 같은 문제가 있다.
  - **B는 이 문제가 없다.** 두 모델은 발화율이 비슷하고(0.063 대 0.077, 0.064 대 0.061) 계산량이 같다(energy 비 1.00 / 1.01). 담긴 token 수도 같다. 그래서 이번 묶음에서 가장 깨끗한 결론은 순서 몫이다.

**정정 — 11-02 조사 보고서와 그 요약에서 내가 한 말:** `NSMT/reports/NSMT query 구조 개선 제안.md`(commit하지 않음)와 사용자에게 보낸 요약에서 이 결과로 틀린 것은 다음과 같다.
1. "우리 이득(+1.99 / +1.84 %p)은 population neuron의 순서 없는 누적에서 온다." → 틀렸다. 대부분 순서 몫이다(B +1.65 / +1.25, C +0.74 / +0.12).
2. "지금 구조에서는 Neocortex를 어떻게 바꿔도 순서를 쓸 자리가 거의 없다. 실험 이전에 계산식이 정한다." → 틀렸다.
   - Neocortex 출력 q_i는 residual에서 token i의 gate로 들어간다. 이 통로로 순서가 쓰인다.
   - 보고서도 이 통로를 적어 두었지만, 쓰이지 않을 것이라고 판단했다.
3. "+2 %p를 memory·순서의 증거로 쓰면 안 된다. '다중 시간상수 neuron이 만든 더 좋은 token별 gate'로 설명해야 한다." → 순서의 증거로는 쓸 수 있다(B).
   - 다만 memory 몫(A)은 위의 memoryless 발화 문제를 안는다.
   - 이것이 "gate 형태의 순서 사용"이라는 점은 여전히 맞다.
4. 보고서의 판단 "AF 단서는 기록 전체의 분포, 순서가 label을 바꾸는 곳은 Other 안쪽" → 결과와 반대다. 순서 몫은 주로 AF F1에서 나왔다.
- 보고서의 추천 순서표 단계 0 행에는 이 결과에 맞는 갈래가 미리 적혀 있었다: "순서 몫 좋음 → 순서가 이미 쓰인다. 단계 4로 그 몫을 키운다."
- 보고서 파일 맨 앞에 2026-11-03 정정 상자를 덧붙였다. 본문은 그대로 둔다.

**한계:**
- **B의 다른 설명:** 섞기 모델은 학습 때 표본마다 다른 순서를 본다.
  - "순서 정보가 없음"과 "매번 다른 순서로 학습하는 어려움"을 이 설계로는 가를 수 없다.
  - 순서대로 학습한 모델을 시험 때만 섞는 probe(보고서 P2, 학습 없음)가 이 둘을 가른다.
- 시험 순서가 고정 순열 하나다.
- memoryless 대조의 발화 문제(위)가 있다. A와 C는 "memory만 없앤 효과"로 읽을 수 없다.
- 이득은 Noisy F1과 맞바꾼 몫을 포함한다. CinC score는 Noisy를 빼기 때문에 이 손해가 점수에 드러나지 않는다.
- fold 0에서는 B가 차이 없음이었다. fold별 B는 +0.35 ~ +2.58 %p로 흔들린다.
- token이 반씩 겹쳐서, 섞기 모델에도 token 안쪽의 짧은 순서는 남는다.
- 순서대로 run과 memoryless fold 0은 다른 날, 다른 commit에서 학습됐다. 기본 경로가 비트 단위로 같음은 확인했다.
- 과제는 CinC 하나다. MIT-BIH(무작위 분할)에서는 query population이 Spikformer식과 같았다(11-02).

**결론:**
- CinC의 query 형태에서 population neuron Neocortex는 token의 시간 순서를 쓴다.
  - 계산량과 발화율이 같은 상태에서 순서를 섞으면 CinC score가 1.65 / 1.25 %p 떨어진다(15쌍 중 11·12쌍).
  - 그 몫은 주로 AF 부류에서 나온다.
- 10-31·11-01에 본 Spikformer식 대비 +2 %p 이득은 대부분 이 순서 몫이다.
- "memory 몫"이라는 이름의 A는 population에서는 memoryless 대조가 거의 발화하지 않아, 순서 몫보다 약한 근거다.

**다음 (사용자 결정 필요):** 학습 없이 할 수 있는 순서 probe(P2)와 energy 재계산(P1)이 B의 다른 설명을 가장 싸게 가른다. 이후 보고서 제안 가운데 무엇을 할지는 사용자 결정을 기다린다.

**산출물:**
- `nsmt_flif_v1/classification/results/flif-v1-rhythm-order-cinc/{raw.txt,pool_runs.txt}`
- `nsmt_flif_v1/classification/results/flif-v1-order-summary.md`
- run 폴더는 `nsmt_flif_v1/classification/log/flif-v1-rhythm-order-cinc/CINC2017/{261102,261103}/…`에 있다. checkpoint와 TensorBoard event는 로컬에만 둔다.

**commit / tag:** 이 항목, 결과 파일, `summarize_order.py` 보고 블록을 commit한다. annotated tag `exp/nsmt-flif-neo-20261103-order`(완료된 학습 run 묶음)를 붙이고, `exp/nsmt-flif-neo`와 이 tag만 push 한다. 이 항목은 자기 commit을 tag로 가리킨다.

---

## 2026-11-03 15:36 KST — 사전 고정: head 읽기 진단 (사용자 결정 11-03 — 진단 먼저, ETT 네 칸, Spikformer식에는 새 head를 붙이지 않음) — 학습된 query population 몸통을 고정하고, head가 읽는 지점만 바꾼 선형 probe로 "head 직전에 정보가 버려지는가"를 본다. ETTm2에는 query checkpoint가 없어 12 run을 먼저 학습한다. probe 구현·점검은 다음 항목에 적는다

**직전 commit:** `1bbece33e` (memory·순서 묶음 결과, tag `exp/nsmt-flif-neo-20261103-order`).

**사용자 요청 (11-03):** "ETT과제나 MIT-BIH 분류 과제의 경우에 모델의 가장 마지막 레이어 (`head`)가 우리가 학습한 정보를 잃게 하는 것 같아. 어떻게 하면 학습 내용을 효과적으로 downstream task로 이어질 수 있도록 할 수 있을지 `head` 레이어 수정방안을 고민해줘."
- 나는 head 수정안(H1–H6)보다 먼저 학습 없는 진단을 제안했다. "head가 정보를 잃는다"와 "몸통에 애초에 정보가 없다"를 지금 기록으로는 가를 수 없기 때문이다.

**사용자 결정 (11-03):**
1. "진단부터 해보자."
2. ETT는 ETTh2·ETTm2 × H96·H720 네 칸이다(결정 12의 범위 전부).
3. "새 head를 Spikformer식에도 똑같이 붙인다"는 원칙에 **비동의**했다.
   - 그래서 새 head는 우리 모델에만 붙이고, Spikformer식 baseline은 원래 head로 비교한다.
   - 진단도 우리 모델만 대상으로 한다.
   - 이후 head를 바꾼 모델과 Spikformer식을 비교하면, 그 차이에는 몸통 차이와 head 차이가 함께 들어간다. 그 결과 항목에 한계로 적는다.

**질문:** query 형태 population 모델에서 head 바로 앞의 읽기 방식(token 평균, T_h 평균, 0/1 spike만 읽기, Neocortex를 직접 읽지 않음)이, 몸통이 이미 가진 과제 정보를 버리는가?

**지금 head가 받는 것 (코드로 확인, 11-03):**

| 과제 | head | head 입력 | head parameter 비중 |
|---|---|---|---|
| MIT-BIH | `Linear(384 → 5)` | Hippocampus block(1개) 출력 spike를 token 축(11개)과 T_h 축(4 step)으로 평균한 값 (`model.py` `_testing`: `head(x.mean(2)).mean(0)`, 선형이라 두 평균의 순서는 상관없음) | 1.9 k, 전체의 0.16 % |
| ETT | `Linear(24·64 → H)` (bias 없음) | 같은 출력 spike를 T_h 평균한 뒤 token 24개를 위치 순서대로 이어 붙임 (`forecast_wrap.py`) | ETTh2 H96 84 %, H720 97.5 % |

- Hippocampus block은 `x ← x·(1 − SSA(x, q = Neocortex))`, `x ← x·(1 − MLP(x))`이다. 세 값이 모두 0/1이라 head 입력은 항상 embedding spike의 부분집합이다. 즉 block은 spike를 끄기만 한다.
- Neocortex 출력은 attention query로만 쓰인다. head는 Neocortex를 직접 읽지 않는다.
- **보고용 사실 (ETT, 기존 run):** validation 최고점이 나온 epoch(0부터 셈)는 다음과 같다. 대부분의 칸에서 head가 처음 몇 epoch 안에 최고점에 닿고, 그 뒤로는 나빠진다.
  - query population ETTh2: H96 1–3, H720 2–4 (`flif-v1-ett-query`)
  - ETTm2의 바꿔 넣기·B형 population: H720 0–2, H96 6–21 (`flif-v1-ett-dual`)

**진단 대상 (학습된 몸통, 고정):** `nsmt4q_pop_lif`, `nsmt4q_pop_flif` × seed 42 / 7 / 2026

| 과제 | checkpoint | 쓰는 weight | 비교 기준(학습된 head) |
|---|---|---|---|
| MIT-BIH | `flif-v1-mitbih-query-tune`의 lr 0.01(기본), `--mitbih_val` run 6개 (11-01) | `best+model.pt` = 마지막 epoch, 시험에 쓴 weight | 그 run의 test macro-F1 |
| ETTh2 H96·H720 | `flif-v1-ett-query` 12개 (10-30) | `checkpoint.pth` = validation 최고 weight, 보고 수치를 낸 weight | 그 run의 test MSE |
| ETTm2 H96·H720 | **새로 학습** `flif-v1-ett-query-m2` 12개 (아래) | 같음 | 같음 |

- MIT-BIH는 학습 파일을 80 / 20으로 나눈 run을 쓴다(11-01 `--mitbih_val`과 같은 분할). 몸통이 보지 않은 20 %로 probe의 정규화 강도를 고를 수 있기 때문이다.
- Spikformer식은 결정 3에 따라 넣지 않는다.

**읽기 지점** (모두 학습된 몸통의 같은 forward에서 뽑음; 괄호는 feature 수):

| 이름 | 내용 | MIT-BIH | ETT | 확인하는 손실 |
|---|---|---|---|---|
| R0 지금 방식 | head 입력 그대로 | token 평균·T_h 평균 spike (384) | token별 T_h 평균 spike를 이어 붙임 (1,536) | 기준 |
| R1 token별 | token 평균을 하지 않음 | token별 T_h 평균 spike (11 × 384 = 4,224) | R0과 같음 (ETT head는 이미 token별) | token 위치 |
| R2 step별 | T_h 평균을 하지 않음 | step별 token 평균 spike (4 × 384 = 1,536) | step별·token별 (4 × 1,536 = 6,144) | T_h step 정보 |
| R3 + embedding | R0 + embedding spike(같은 방식으로 평균) | 768 | 3,072 | block이 끈 spike의 정보 |
| R4 + Neocortex | R0 + Neocortex 출력 spike(MIT-BIH token 평균, ETT token별) | 768 | 3,072 | Neocortex를 직접 읽지 않는 것 |
| R5 + 막전위 | R0 + spike를 끄는 두 neuron(attention 출력 neuron, MLP 출력 neuron)의 막전위, T_h 평균 | 1,152 | 4,608 | 0/1로 바꾸며 버리는 값 |
| R6 원 입력 (보고) | 몸통 없이 입력에 선형층만 | 박동 187 sample | 창 정규화한 입력 96 step (= 10-18 선형 기준선과 같은 입력) | 바닥선 |
| R7 전부 (보고) | 다섯 출처(최종 spike, embedding, Neocortex, 막전위 2개)를 token별로, T_h 평균 | 11 × 1,920 = 21,120 | 5 × 1,536 = 7,680 | 선형 읽기의 상한 |

- **막전위:** 두 neuron은 spikingjelly LIF(τ 2, 문턱 1, 발화 뒤 0으로)다. neuron 입력 I_t로 H_t = v_{t−1} + (I_t − v_{t−1}) / τ를 다시 계산한다. H_t는 문턱과 비교하기 직전 값이다. 이 H로 만든 spike가 neuron 자신의 출력 spike와 정확히 같은지 batch마다 확인한다(다르면 그 checkpoint는 미완).
- 각 R_k는 R0에 출처 하나만 더하거나(R3–R5) 평균 하나만 풀어서(R1·R2), 손실 지점 하나씩을 따로 본다.

**probe 방법 (몸통 고정, 새 선형층만):**
- **MIT-BIH:** 다항 로지스틱 회귀.
  - feature는 학습 부분(80 %)의 평균·표준편차로 표준화한다. 표준편차가 0인 feature는 나누지 않는다.
  - 손실은 학습과 같은 CAL 가중 CE다(`utils.get_class_weights`, 학습 부분의 부류 수). 여기에 L2 λ‖W‖²를 더한다. bias에는 벌점을 주지 않는다.
  - λ ∈ {1e-6, 1e-5, 1e-4, 1e-3, 1e-2}이고, 0에서 시작한 L-BFGS(최대 1,000회)로 푼다.
  - validation(20 %) macro-F1이 가장 높은 λ를 고른다. 같으면 큰 λ를 고른다.
  - test는 고른 λ에서만 계산한다(macro-F1, 부류별 F1, accuracy).
- **ETT:** 가중 ridge 회귀를 닫힌 식으로 푼다.
  - 행은 (창, 채널)이다. 목표는 창 정규화한 미래값이다.
  - 가중치는 그 창의 표준편차²다. 그래서 목적함수가 보고하는 test MSE(정규화를 되돌린 scaled data의 MSE)와 정확히 같은 양이 된다.
  - feature는 학습 split 기준으로 표준화한다. 절편에는 벌점을 주지 않는다.
  - λ ∈ {1e-6, 1e-5, …, 1} × (가중치 합)이다.
  - validation MSE(같은 가중치)가 가장 낮은 λ를 고른다. test MSE·MAE는 고른 λ에서만 계산한다.
  - train·val·test는 기존 ETT run과 같은 split이다. train 창은 하나도 빼지 않는다.
- probe는 난수가 없다. 같은 checkpoint에서는 늘 같은 결과가 나와야 한다(점검에서 확인).

**판정 (사전 고정; 값이 빠지거나 중복되거나 유한하지 않으면, 또는 점검을 통과하지 못한 checkpoint가 있으면 "미완"):**
- 비교는 언제나 **같은 checkpoint의 R_k probe − R0 probe**다(같은 방법으로 학습한 선형층끼리).
- **MIT-BIH** (모델마다 seed 3쌍): Δ = test macro-F1 차이(%p)
  - 좋음: 평균 ≥ +0.5 %p이고 3쌍 중 2쌍 이상이 양수
  - 나쁨: 그 거울
  - 나머지는 차이 없음
- **ETT** (모델마다 4칸 × seed 3 = 12쌍): r = test MSE 비 − 1
  - 좋음: 평균 r ≤ −1 %이고 12쌍 중 8쌍 이상이 음수
  - 나쁨: 그 거울
  - 칸별 판정(평균 ≤ −1 %, 2/3 seed)을 함께 적는다.
- **결론 규칙:** 한 과제에서 R_k가 두 모델 모두 "좋음"이면 "그 지점에서 읽기가 병목"이다. 한 모델만 좋으면 "neuron에 따라 다름(약함)"이다. 어느 R_k도 좋지 않으면 "선형으로 읽을 수 있는 정보를 head 앞에서 버린다는 근거 없음"이다.
- **보고 전용:**
  - R0 probe − 학습된 head (probe가 얼마나 충실한가)
  - R6 − R0 probe, R6 − 학습된 head (몸통이 원 입력의 선형 읽기보다 나은가)
  - R7 − R0 probe
  - MIT-BIH 부류별 F1 (S·F)
  - ETTm2 query 학습 결과와 기존 ETTm2 모델(Spikformer식, B형·바꿔 넣기 population, 선형 기준선)의 비교

**읽는 법 (미리 적음):**

| 결과 | 뜻 | 다음 후보 (11-03 제안) |
|---|---|---|
| R1 좋음 (MIT-BIH) | token 평균이 위치 정보를 버린다 | H1 펼친 head, H2 attention pooling |
| R2 좋음 | T_h 평균이 step 정보를 버린다 | step별 head, H4 발화하지 않는 누적 neuron 읽기 |
| R3 좋음 | block이 끈 spike에 쓸 정보가 있다 | H5 여러 층 읽기 |
| R4 좋음 | head가 Neocortex를 직접 읽어야 한다 | H3 Neocortex가 고르는 pooling, Neocortex 늦은 결합 |
| R5 좋음 | 0/1로 바꾸며 버리는 값에 정보가 있다 | 막전위 읽기 |
| 모두 차이 없음 | 선형 읽기로는 손실이 없다. 손실이 있다면 몸통 안(앞단) 또는 과제의 천장이다 | head 수정은 우선순위가 낮다. 앞단(embedding의 0/1 변환, 끄기만 하는 block)을 본다 |

**사전 예상:**
- MIT-BIH:
  - R1은 두 모델 모두 "좋음"(+0.5 ~ +1.5 %p)이고, 주로 S·F 부류에서 나올 것이다. 박동이 정렬되어 있어 위치가 단서이기 때문이다.
  - R2–R5는 차이 없음일 것이다.
  - R0 probe는 학습된 head와 ±0.5 %p 안일 것이다.
  - R6(원 박동)은 R0 probe보다 3 %p 이상 낮을 것이다.
- ETT:
  - R2–R5는 모두 차이 없음(|r| < 1 %)일 것이다. 1,536개 feature의 ridge가 이미 충분하고, 과제가 선형 모델에 유리하기 때문이다.
  - R0 probe는 학습된 head보다 MSE가 0–2 % 낮을 것이다. ridge는 MSE를 직접 줄이고, 학습된 head는 L1으로 학습되고 일찍 멈췄기 때문이다.
  - R6은 R0 probe와 2 % 안일 것이다.

**ETTm2 query 학습 (진단용 checkpoint, 12 run):**
- 조건: `nsmt4q_pop_lif`, `nsmt4q_pop_flif` × ETTm2 × H96·H720 × seed 42 / 7 / 2026, suite `flif-v1-ett-query-m2`
- 설정: `forecasting/scripts/run_ett_dual.sh` 그대로다. 10-29 ETTm2 dual run과 같다(patch 8, D 64, head 16, mlp 1, Neocortex 2층, lr 5e-4, batch 64, 50 epoch, patience 10, L1 손실, validation 최고 weight로 시험).
- 대기열: `classification/scripts/make_queue_headprobe.sh` (새 파일) → `scripts/queues/headprobe-ettm2-20261103.txt`
- NSMT/에서 tmux `flif_hprobe`로 `bash scripts/gpu_pool2.sh nsmt_flif_v1/classification/scripts/queues/headprobe-ettm2-20261103.txt 0,1,2,3`을 띄운다.
- **따로 smoke를 돌리지 않는다.**
  - 같은 실행 스크립트와 같은 조건이 ETTh2에서 30 run(10-30) 끝났다.
  - 같은 ETTm2 설정도 dual 30 run(10-29)이 끝났다.
  - 대신 첫 4 run의 첫 epoch 출력과 SKIP 줄을 확인한다.
- 다른 대화(wt-flif-pop-v3)의 smoke 작업이 GPU 0·2·3을 쓰고 있다. 실측 run 시간만 적고, 끝나는 시각은 어림하지 않는다.

**한계 (미리 적음):**
- 선형 probe는 하한이다. 선형으로 읽히지 않는 정보는 보지 못한다. 반대로 새 head를 몸통과 함께 학습하면 몸통이 바뀌어 결과가 달라질 수 있다.
- ETT의 R0 probe는 MSE를 직접 줄인다. 학습된 head는 L1으로 학습됐다. 그래서 "R0 probe − 학습된 head"에는 정보 차이가 아니라 손실 함수 차이도 들어간다. 판정은 probe끼리의 비교만 쓴다.
- ETT validation은 몸통의 early stopping에도 쓰였다. 모든 R_k에 똑같이 해당한다.
- 막전위는 spike를 끄는 두 neuron만 본다(Hippocampus block 1개).
- seed 3개, query population 두 모델만 본다. B형·바꿔 넣기·Neo-mixer는 보지 않는다.
- ETTm2 checkpoint는 다른 날(11-03), ETTh2는 10-30, MIT-BIH는 11-01에 학습됐다.

**다음:**
- `classification/head_probe.py`(새 파일)를 구현한다. 점검 항목:
  - 뜯어 놓은 forward가 모델 출력과 같은가
  - R0에 학습된 head를 끼우면 보고된 test 수치가 재현되는가
  - 막전위로 다시 만든 spike가 neuron 출력과 정확히 같은가
  - MIT-BIH 분할이 학습 때와 같은가
  - ETT의 통계로 낸 MSE가 직접 계산한 MSE와 같은가
  - 두 번 돌리면 같은가
- 구현과 점검 결과는 probe를 돌리기 전에 다음 항목으로 적는다. MIT-BIH·ETTh2 probe는 ETTm2 학습과 함께 돌린다.

**commit:** 이 항목과 대기열 스크립트를 commit 하고 `exp/nsmt-flif-neo`만 push 한 뒤 pool을 시작한다.

---

## 2026-11-03 16:01 KST — 구현 + 점검: head 읽기 진단 (`head_probe.py`) — 점검 c54a–e가 MIT-BIH 6개·ETTh2 12개 checkpoint 전부에서 통과(R0만 써서, 다른 읽기는 아직 맞추지 않음). λ 격자를 "가장 큰 값이 뽑히면 10배씩 넓힘"으로 바꿈(R0 점검에서 격자 끝이 뽑혀서, 다른 읽기를 보기 전에 정함)

**직전 commit:** `b703c407b` (사전 고정, 15:36 항목).

**코드 (`nsmt_flif_v1/classification/`, 새 파일; 기존 코드는 바꾸지 않음):**
- `head_probe.py`: checkpoint 하나에 대해 몸통을 고정하고, 사전 고정한 읽기 R0–R7마다 새 선형층을 맞춘다.
  - 특징은 모델 forward를 그대로 옮겨 적은 사본(`Body`)에서 뽑는다. 순서는 `_tokens_mc` → embedding → Neocortex → Hippocampus block이다.
  - 막전위는 두 neuron(`ssa.proj_linear.lif`, `mlp.fc2.lif`)에 단 forward hook이 neuron 입력으로 다시 계산한다.
    - 식은 설치된 spikingjelly cupy 커널과 같다: H = v + (1/τ)(I − v + v_reset), 발화하면 v = v_reset.
    - τ = 2라 1/τ = 0.5여서 곱셈 오차가 없다.
  - MIT-BIH는 CAL 가중 로지스틱 회귀(L-BFGS), ETT는 가중 ridge(float64 통계, 닫힌 식)다.
  - `--check_only`: R0만 맞추고 점검만 한다.
- `scripts/run_head_probe.sh`: 묶음(mitbih / etth2 / ettm2)의 RESULT 줄에서 checkpoint를 찾아 차례로 돈다. 이미 JSON이 있으면 건너뛴다. 점검에 실패하면 JSON 없이 FAIL 줄을 남긴다.
- `summarize_head_probe.py`: 사전 고정 규칙으로 판정표와 보고표를 만든다(`results/flif-v1-head-probe-summary.md`).
  - JSON이 없는 상태에서 돌리면 모든 비교가 "미완"이다.
  - 학습된 모델 보고표는 기존 수치를 재현한다: Spikformer식 0.2903 / 0.4223 / 0.1775 / 0.4034, query pop f-LIF ETTh2 0.2890 / 0.4135.
  - 선형 기준선은 10-18 `flif-v1-s4/summary.md`의 validation 최고 weight 값(0.291515 / 0.420805 / 0.182854 / 0.407828)을 쓴다. 그 묶음 `raw.txt`의 `mse`는 마지막 epoch weight라서 값이 조금 다르다(0.4190 / 0.1825 등).

**사전 고정에서 바꾼 것 1건 — λ 격자 (다른 읽기를 맞추기 전에 정함):**
- 첫 점검(R0만)에서 MIT-BIH는 격자의 가장 큰 λ(1e-2)가 뽑혔다. ETTh2 H96·H720도 가장 큰 λ(1)가 뽑혔고, validation MSE는 λ를 키울수록 계속 줄었다(H96 0.2522 → 0.2238, H720 0.6661 → 0.6157).
- 격자 끝에서 고르면 그 읽기만 덜 정규화된 채 비교된다. 그래서 규칙을 바꿨다: **가장 큰 λ가 뽑히는 동안 10배씩 위로 넓힌다**(상한 MIT-BIH 1e2, ETT 1e6). 상한에서 뽑히면 표에 표시한다.
- 아래쪽 끝(1e-6)은 사실상 정규화가 없는 값이라 넓히지 않는다.
- 이 변경은 모든 읽기에 똑같이 적용되고, R1–R7 결과를 보기 전에 정했다.

**점검 (fail-closed, 실패하면 그 checkpoint의 JSON을 쓰지 않음; `results/checks/head-probe-20261103/*_check.json`):**
- **c54a (뜯어 놓은 forward = 모델 출력):** 18개 checkpoint의 모든 batch에서 최대 차이가 0.0이다(비트 단위로 같음). MIT-BIH는 로짓, ETT는 예측값을 비교했다.
- **c54b (학습된 head 재현):** 보고된 test 수치가 소수 6자리까지 같다.
  - MIT-BIH macro-F1 6/6 (예: 0.917150 대 0.91715), 시험 박동 수 32,833
  - ETT MSE·MAE 12/12 (예: 0.286700 / 0.332554), 원소 수가 RESULT의 `n`과 같음
- **c54c (막전위 → spike):** 다시 계산한 막전위가 만드는 spike가 두 neuron의 출력과 18개 모두, 모든 batch에서 정확히 같다.
  - 검사가 비어 있지 않다. neuron당 발화 수는 MIT-BIH 2.4–3.9억, ETTh2 890만–3,300만이다.
- **c54d (분할):**
  - MIT-BIH: 학습 61,289 / validation 15,323(학습 파일 76,612)이다. 서로 겹치지 않고 파일 전체를 덮는다. 학습 부분의 부류 수 [50,729, 1,557, 4,052, 449, 4,502]가 학습 때 sampler의 수와 같다.
  - ETTh2: 행 수 = 창 × 7채널이다. H96은 창 8,449 / 2,785 / 2,785, H720은 7,825 / 2,161 / 2,161이다.
- **c54e (ETT 통계 MSE = 직접 계산 MSE):** R0와 학습된 head에서 상대 차이가 최대 1.5e-9다.
- **결정성:** 두 checkpoint를 다른 GPU(GPU 3, 일괄 점검은 GPU 1)에서 다시 돌렸다. JSON이 시간·GPU 이름을 빼면 완전히 같다. MIT-BIH는 query pop f-LIF seed 42, ETTh2는 H720 query pop f-LIF seed 42다.
- **새 λ 규칙에서 R0가 고른 λ:**
  - ETTh2는 12개 모두 10이다. 다음 값 100이 더 나빠서 격자 안쪽 값이다.
  - MIT-BIH는 1e-4 – 0.1이다. 상한에 걸린 것은 없다.
- 결과 파일: `results/checks/head-probe-20261103/*_check.json` 18개. 실행 출력은 로컬 `log/flif-v1-head-probe/`에 있다.

**판정·예상·한계:** 15:36 항목 그대로다(λ 격자만 위와 같이 바뀜).

**실행:**
- MIT-BIH 6개와 ETTh2 12개의 전체 probe를 지금 돌린다(`scripts/run_head_probe.sh mitbih|etth2 <gpu>`).
- ETTm2 12개는 학습(`flif-v1-ett-query-m2`, pool `flif_hprobe`)이 끝난 뒤 돌린다.
- 실측 시간: 점검 모드(R0만)는 checkpoint당 MIT-BIH 50–61초, ETTh2 25–36초였다(GPU를 학습과 나눠 씀).

**commit:** 이 항목과 코드, 점검 결과를 commit 하고 `exp/nsmt-flif-neo`만 push 한 뒤 전체 probe를 시작한다.

---

## 2026-11-03 18:47 KST — 결과: head 읽기 진단 (30 checkpoint, 사전 고정 15:36·구현 16:01) — **MIT-BIH·ETT 모두 어느 읽기(R1–R5)도 "좋음"이 아니다. 사전 고정한 결론 규칙으로 "선형으로 읽을 수 있는 정보를 head 앞에서 버린다는 근거 없음"이다. 학습된 head는 자기 입력에서 얻을 수 있는 최선의 선형 읽기와 거의 같다(MIT-BIH −0.08 / −0.05 %p). 칸별로는 ETTm2 H96의 R2(T_h step별 읽기)만 −1.02 / −1.12 %로 기준을 넘었고, 다른 세 칸에서는 반복되지 않았다. 사전 예상 "MIT-BIH R1 좋음"은 틀렸다. 사전 고정 뒤 ETT ridge 계산을 한 번 고쳤다(수치 실패, 추정식은 그대로, 다른 11개 값은 8.9e-15 안에서 같음)**

**직전 commit:** `f3d96da36` (구현 + 점검, 16:01 항목).

**실행:**
- probe: `classification/scripts/run_head_probe.sh mitbih|etth2|ettm2 <gpu>` (`head_probe.py`, 전체 읽기 R0–R7).
  - MIT-BIH 6개, ETTh2 12개, ETTm2 12개, 모두 `ok`(FAIL 0)다. JSON: `classification/results/flif-v1-head-probe/*.json` 30개.
  - 실측 시간(GPU를 다른 대화의 학습과 나눠 씀): MIT-BIH 248–299초, ETTh2 113–151초, ETTm2 317–703초 / checkpoint.
- 요약: `python summarize_head_probe.py` → `classification/results/flif-v1-head-probe-summary.md`.
- ETTm2 query 학습(진단용, 12 run): tmux `flif_hprobe`, `bash scripts/gpu_pool2.sh nsmt_flif_v1/classification/scripts/queues/headprobe-ettm2-20261103.txt 0,1,2,3`.
  - pool 15:38:16 – 17:02:18, 12/12 DONE, SKIP 0. run당 651–2,788초.
  - RESULT: `forecasting/results/flif-v1-ett-query-m2/raw.txt`(12줄), pool 기록 사본 `pool_runs.txt`.
- 환경: `snn_recall` (torch·GPU 이름은 JSON의 `torch`·`gpu`; 모두 RTX A6000), `script_sha256`은 JSON마다 기록.

**사전 고정 뒤에 바꾼 것 — ETT ridge의 수치 실패 (결과를 보기 전, 계산이 멈춰서 고침):**
- 첫 전체 ETTh2 실행에서 `nsmt4q_pop_lif_ETTh2_p720_seed42`가 `RuntimeError: ridge system not positive definite (lam 1e-06)`로 멈췄다(JSON 없음, 점검 규칙대로 미완).
- 원인(진단 스크립트로 확인): R5·R7의 막전위 feature 26개가 거의 상수(분산 / 평균² ≈ 1.7e-9)다. float64 통계 G − sw·μμᵀ에서 그 분산이 상쇄로 사라져, 표준화한 연립식의 최소 고윳값이 −3.4e-6·sw가 됐다. 그래서 Cholesky가 실패했다.
- 고침(`head_probe.py` `Stats`): 모든 feature에서 고정된 기준값(첫 학습 batch의 평균, train·val·test 공통)을 뺀 뒤 통계를 누적한다.
  - 절편에 벌점이 없고 feature를 표준화하므로, ridge 해와 예측은 이 이동에 대해 수학적으로 같다. 추정식·λ 규칙·판정은 바꾸지 않았다.
  - 학습된 head 재현(c54b·c54e)도 같은 이동을 반영했다(x·W = (x − shift)·W + shift·W).
- 확인:
  - 고치기 전에 끝난 ETTh2 11개를 고친 판으로 다시 돌렸다. 모든 읽기의 test MSE·MAE 상대 차이는 최대 8.9e-15이고, 고른 λ는 모두 같다.
  - 실패했던 checkpoint는 고친 판에서 점검을 모두 통과했다(c54b head 0.414568 / 0.432975, R7 λ 100).
  - 고친 판을 GPU 0과 3에서 돌린 결과가 시간·GPU 이름을 빼면 같다.
- 고치기 전 결과는 지우지 않았다: JSON 11개 `results/flif-v1-head-probe/prefix-ett-20261103/`, 실행 출력 12개 `log/flif-v1-head-probe/prefix-ett-20261103/`(로컬).

**점검 (fail-closed; 30개 모두 통과):**
- c54a 뜯어 놓은 forward = 모델 출력: 최대 차이 0.0.
- c54b 학습된 head 재현: MIT-BIH macro-F1 6/6, ETT MSE·MAE 24/24가 소수 6자리까지 같다(ETTm2 최대 차이 5.0e-7). 원소 수 = RESULT의 `n`.
- c54c 막전위 → spike: 30개 모두 모든 batch에서 정확히 같다. ETTm2의 neuron당 발화 수 2,880만–2.18억.
- c54d 분할: ETTm2 창 수 H96 34,369 / 11,425 / 11,425, H720 33,745 / 10,801 / 10,801, 행 = 창 × 7.
- c54e 통계 MSE = 직접 MSE: 상대 차이 최대 1.5e-9.
- λ가 상한(MIT-BIH 1e2, ETT 1e6)에서 뽑힌 경우: 0. MIT-BIH 선택된 L-BFGS 풀이 중 1,000회 제한에 걸린 것: 0.

**MIT-BIH 결과 (test macro-F1 %, seed 42 / 7 / 2026의 평균; 판정 = R_k probe − R0 probe, 좋음은 평균 ≥ +0.5 %p이고 2/3 seed 양수):**

| 읽기 | pop LIF 평균 | Δ (seed별) | 판정 | pop f-LIF 평균 | Δ (seed별) | 판정 |
|---|---|---|---|---|---|---|
| 학습된 head | 91.50 | | | 91.52 | | |
| R0 지금 입력 | 91.42 | | 기준 | 91.47 | | 기준 |
| R1 token별 | 91.57 | +0.15 (−0.20 / +0.62 / +0.01) | 차이 없음 | 91.58 | +0.11 (+0.08 / +0.36 / −0.11) | 차이 없음 |
| R2 T_h step별 | 91.41 | −0.01 (+0.02 / +0.04 / −0.09) | 차이 없음 | 91.52 | +0.05 (−0.01 / +0.27 / −0.11) | 차이 없음 |
| R3 + embedding | 91.58 | +0.16 (−0.06 / +0.50 / +0.04) | 차이 없음 | 91.50 | +0.03 (+0.03 / +0.21 / −0.15) | 차이 없음 |
| R4 + Neocortex | 91.55 | +0.12 (−0.01 / +0.24 / +0.14) | 차이 없음 | 91.54 | +0.07 (+0.09 / +0.10 / +0.03) | 차이 없음 |
| R5 + 막전위 | 91.04 | −0.39 (−0.54 / +0.09 / −0.72) | 차이 없음 | 91.21 | −0.26 (−0.26 / −0.29 / −0.23) | 차이 없음 |
| R6 원 박동 (보고) | 68.77 | −22.65 | | 68.77 | −22.70 | |
| R7 전부 (보고) | 91.29 | −0.13 | | 91.56 | +0.08 | |

- 보고: R0 probe − 학습된 head −0.08 / −0.05 %p. 학습된 head는 같은 입력의 최선 선형 읽기와 같다.
- 보고: 부류별 F1(R0 → R1)은 S 84.39 → 84.67 / 83.91 → 84.34, F 79.28 → 79.64 / 79.55 → 79.38이다. 어떤 읽기도 S(약 84)·F(약 79)를 1 %p 넘게 움직이지 않는다. R5는 F를 1.4 / 1.0 %p 낮춘다.
- 고른 λ: 1e-6 – 0.1(요약 파일에 seed별로 있음).

**ETT 결과 (test MSE, scaled data; r = R_k probe / R0 probe − 1, 음수가 좋음; 좋음은 12쌍 평균 ≤ −1 %이고 8/12 음수):**

모델마다 12쌍을 모은 판정:

| 읽기 | pop LIF 평균 r | 음수 쌍 | 판정 | pop f-LIF 평균 r | 음수 쌍 | 판정 |
|---|---|---|---|---|---|---|
| R2 T_h step별 | −0.18 % | 6/12 | 차이 없음 | −0.14 % | 5/12 | 차이 없음 |
| R3 + embedding | −0.25 % | 12/12 | 차이 없음 | −0.33 % | 12/12 | 차이 없음 |
| R4 + Neocortex | +0.12 % | 6/12 | 차이 없음 | −0.04 % | 7/12 | 차이 없음 |
| R5 + 막전위 | +0.09 % | 5/12 | 차이 없음 | +0.09 % | 5/12 | 차이 없음 |

칸별 평균 r (pop LIF / pop f-LIF; 칸별 판정은 평균 ≤ −1 %이고 2/3 seed):

| 읽기 | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 |
|---|---|---|---|---|
| R2 | +0.17 / +0.34 | −0.04 / +0.11 | **−1.02 / −1.12 (둘 다 좋음, 3/3 seed 음수)** | +0.16 / +0.09 |
| R3 | −0.26 / −0.17 | −0.19 / −0.30 | −0.42 / −0.71 | −0.15 / −0.12 |
| R4 | −0.04 / +0.19 | +0.73 / +0.42 | −0.05 / −0.46 | −0.17 / −0.29 |
| R5 | +0.46 / +0.35 | −0.31 / +0.30 | −0.20 / −0.47 | +0.39 / +0.16 |

칸별 평균 test MSE (seed 3개):

| 칸 | 모델 | 학습된 head | R0 | R2 | R3 | R4 | R5 | R6 원 입력 | R7 전부 |
|---|---|---|---|---|---|---|---|---|---|
| ETTh2 H96 | pop LIF | 0.291209 | 0.290264 | 0.290769 | 0.289508 | 0.290154 | 0.291598 | 0.287599 | 0.290811 |
| ETTh2 H96 | pop f-LIF | 0.289049 | 0.287799 | 0.288785 | 0.287309 | 0.288345 | 0.288818 | 0.287599 | 0.287900 |
| ETTh2 H720 | pop LIF | 0.413544 | 0.414817 | 0.414643 | 0.414040 | 0.417858 | 0.413548 | 0.419389 | 0.419912 |
| ETTh2 H720 | pop f-LIF | 0.413543 | 0.414110 | 0.414566 | 0.412861 | 0.415852 | 0.415340 | 0.419389 | 0.418110 |
| ETTm2 H96 | pop LIF | 0.176042 | 0.174901 | 0.173123 | 0.174173 | 0.174811 | 0.174558 | 0.181802 | 0.174140 |
| ETTm2 H96 | pop f-LIF | 0.176527 | 0.176080 | 0.174109 | 0.174830 | 0.175265 | 0.175253 | 0.181802 | 0.174688 |
| ETTm2 H720 | pop LIF | 0.402798 | 0.399230 | 0.399859 | 0.398631 | 0.398536 | 0.400797 | 0.407078 | 0.400545 |
| ETTm2 H720 | pop f-LIF | 0.401944 | 0.397915 | 0.398260 | 0.397439 | 0.396770 | 0.398548 | 0.407078 | 0.398397 |

보고 전용 (칸별 평균, %):

| 모델 | 칸 | R0 probe / 학습된 head − 1 | R6 / R0 probe − 1 | R6 / 학습된 head − 1 | R7 / R0 probe − 1 |
|---|---|---|---|---|---|
| pop LIF | ETTh2 H96 | −0.31 | −0.92 | −1.22 | +0.19 |
| pop LIF | ETTh2 H720 | +0.31 | +1.10 | +1.41 | +1.23 |
| pop LIF | ETTm2 H96 | −0.65 | +3.95 | +3.27 | −0.43 |
| pop LIF | ETTm2 H720 | −0.88 | +1.97 | +1.06 | +0.33 |
| pop f-LIF | ETTh2 H96 | −0.42 | −0.07 | −0.48 | +0.04 |
| pop f-LIF | ETTh2 H720 | +0.14 | +1.27 | +1.42 | +0.97 |
| pop f-LIF | ETTm2 H96 | −0.25 | +3.25 | +2.99 | −0.79 |
| pop f-LIF | ETTm2 H720 | −1.00 | +2.30 | +1.28 | +0.12 |

- 고른 λ: R0–R5는 거의 모두 10(ETTm2 H96의 R0·R4 일부는 1), R7은 ETTh2 H720에서 100, R6은 0.1이다. 상한에 걸린 것은 없다.

**결론 (사전 고정 규칙):**

| 과제 | R1 | R2 | R3 | R4 | R5 |
|---|---|---|---|---|---|
| MIT-BIH | 근거 없음 | 근거 없음 | 근거 없음 | 근거 없음 | 근거 없음 |
| ETT | (R0와 같음) | 근거 없음 | 근거 없음 | 근거 없음 | 근거 없음 |

- 사전에 적은 "읽는 법"으로는 "모두 차이 없음"에 해당한다. **선형 읽기로는 head 앞에서 버려지는 정보가 보이지 않는다.** 손실이 있다면 몸통 안(앞단)에 있거나 과제의 천장이다. head 수정은 우선순위가 낮다.
- 사용자의 가설("head가 학습한 정보를 잃게 한다")은 이 진단에서 지지되지 않았다. 다만 선형 probe는 하한이라 "손실이 없다"는 증명은 아니다.

**보고 전용 관찰 (결과를 본 뒤 적음; 판정이 아님):**
1. R3(+ embedding spike)는 두 모델 모두 12쌍 전부에서 R0보다 낮다(−0.25 / −0.33 %). block이 끈 spike에 선형으로 읽히는 정보가 조금, 일관되게 남아 있다. 크기는 기준(1 %)의 1/3 이하다. MIT-BIH에서는 +0.16 / +0.03 %p로 보이지 않는다.
2. ETTm2 H96의 R2(−1.02 / −1.12 %)는 다른 세 칸에서 반복되지 않는다(−0.04 ~ +0.34 %). T_h 평균이 일반적으로 정보를 버린다는 근거로 보기 어렵다.
3. 학습된 head와 같은 입력에 닫힌 식 ridge를 다시 맞추면 ETTm2 H720에서 −0.88 / −1.00 % 낮다. 이 칸은 validation 최고 epoch가 0–1이라 head가 거의 학습되지 않은 채 멈췄다. 다만 학습은 L1, ridge는 MSE를 줄이므로 손실 함수 차이도 섞여 있다(15:36 한계). ETTh2 H720에서는 반대로 +0.31 / +0.14 %다.
4. 원 입력의 선형 읽기(R6)는 ETTh2 H96에서 몸통 읽기와 같거나 낫다(−0.92 / −0.07 %). 이 칸에서는 spiking 몸통이 입력 96 step의 선형 회귀보다 나은 점이 없다. ETTm2에서는 몸통이 낫다(+3.95 / +3.25 %, +1.97 / +2.30 %). MIT-BIH에서는 원 박동의 선형 읽기가 22.7 %p 낮다.
5. 출처를 모두 넣은 R7은 R0보다 낫지 않다. ETTh2 H720에서는 +1.23 / +0.97 % 나쁘다(feature 7,680개, λ 100).

**사전 예상과 비교:**

| 예상 | 결과 | 맞음? |
|---|---|---|
| MIT-BIH R1 두 모델 좋음(+0.5 ~ +1.5 %p), S·F에서 | +0.15 / +0.11 %p, 차이 없음 | **틀림** |
| MIT-BIH R2–R5 차이 없음 | 모두 차이 없음 | 맞음 |
| MIT-BIH R0 probe가 학습된 head와 ±0.5 %p 안 | −0.08 / −0.05 | 맞음 |
| MIT-BIH R6이 R0 probe보다 3 %p 이상 낮음 | −22.65 / −22.70 | 맞음 |
| ETT R2–R5 모두 r의 절댓값 < 1 % | 12쌍 평균은 모두 0.33 % 안. 칸별로는 ETTm2 H96 R2가 −1.02 / −1.12 | 대체로 맞음(칸 하나 예외) |
| ETT R0 probe가 학습된 head보다 MSE 0–2 % 낮음 | 8칸 중 6칸 맞음(−0.25 ~ −1.00 %), ETTh2 H720은 +0.31 / +0.14 | 부분적으로 맞음 |
| ETT R6이 R0 probe와 2 % 안 | 8칸 중 5칸 맞음. ETTm2 H96 +3.95 / +3.25, ETTm2 H720 pop f-LIF +2.30 | 부분적으로 틀림 |

**보고: ETTm2 query 학습 결과 (seed 3 평균, validation 최고 weight, test MSE):**

| 모델 | ETTm2 H96 | ETTm2 H720 | 출처 |
|---|---|---|---|
| Spikformer식 | 0.1775 | 0.4034 | flif-v1-gen-ett |
| B형 pop LIF / pop f-LIF | 0.1765 / 0.1770 | 0.4025 / 0.4055 | flif-v1-ett-dual |
| 바꿔 넣기 pop LIF / pop f-LIF | 0.1760 / 0.1770 | 0.4003 / 0.4023 | flif-v1-ett-dual |
| **query pop LIF / pop f-LIF (새)** | **0.1760 / 0.1765** | **0.4028 / 0.4019** | flif-v1-ett-query-m2 |
| 선형 기준선 (10-18) | 0.1829 | 0.4078 | flif-v1-s4/summary.md |

- seed별: H96 pop LIF 0.176038 / 0.176194 / 0.175893, pop f-LIF 0.176426 / 0.175629 / 0.177526; H720 pop LIF 0.400544 / 0.402993 / 0.404856, pop f-LIF 0.400702 / 0.401670 / 0.403459 (seed 42 / 7 / 2026).
- validation 최고 epoch: H96 pop LIF 5–6, pop f-LIF 5–11; H720 두 모델 모두 0–1.
- 사전 고정한 판정 규칙이 없는 보고다. query 형태는 ETTm2에서도 다른 dual-path population 모델과 비슷하다.
- energy: `energy_recount_ett.py --suite flif-v1-ett-query-m2`를 돌렸다(12 run, 점검 모두 통과: 다시 계산한 test MSE = 기록값, step별 head 입력이 정확히 0/1). T_h 평균 head를 spike 덧셈으로 다시 센 전체 energy(µJ, seed 평균)는 query pop LIF H96 13.23 / H720 14.36, pop f-LIF 16.53 / 17.74다. 같은 방식으로 센 ETTm2 값: Spikformer식 10.28 / 11.48, 바꿔 넣기 pop LIF 12.88 / 14.20, pop f-LIF 16.21 / 17.52, B형 pop LIF 15.37 / 16.53, pop f-LIF 18.65 / 19.84. 결과 파일 `forecasting/results/flif-v1-ett-query-m2/energy_recount.csv`.

**한계:**
- 15:36 항목의 한계가 그대로다: 선형 probe는 하한이다. 새 head를 몸통과 함께 학습하면 결과가 달라질 수 있다. ETT validation은 몸통의 early stopping에도 쓰였다. 막전위는 spike를 끄는 두 neuron만 봤다. seed 3개, query population 두 모델만 봤다(B형·바꿔 넣기·Neo-mixer·Spikformer식은 보지 않음).
- MIT-BIH는 박동 단위 무작위 분할(같은 환자가 학습·시험에 섞임)이다.
- ETT ridge 계산은 사전 고정 뒤 한 번 고쳤다(위). 값이 바뀌지 않았음을 확인했지만 변경 사실은 남긴다.
- "R0 probe − 학습된 head"에는 손실 함수 차이(L1 대 MSE)가 섞여 있다.
- 결과를 본 뒤 적은 관찰 1–5는 탐색이다.

**다음 (사용자 결정 필요):**
- 사전에 적은 읽는 법대로라면 head 수정보다 앞단을 본다. 후보는 embedding의 0/1 변환과, spike를 끄기만 하는 block이다.
- head 쪽에서 남은 것은 두 가지다. 선형 probe가 보지 못하는 비선형 head를 몸통과 함께 학습하는 것과, ETT에서 학습 뒤 head를 닫힌 식으로 다시 맞추는 것(관찰 3, 칸에 따라 −1.0 ~ +0.3 %)이다. 둘 다 이 진단에서 기대 이득이 작다.
- 결정 3에 따라 어느 쪽이든 새 head는 우리 모델에만 붙인다.

**commit / tag:** 이 항목, `head_probe.py`(shift 수정), `summarize_head_probe.py`(L-BFGS 수렴 줄 추가), `results/flif-v1-head-probe/`(JSON 30개 + `prefix-ett-20261103/` 11개), `results/flif-v1-head-probe-summary.md`, `forecasting/results/flif-v1-ett-query-m2/{raw.txt, pool_runs.txt, energy_recount.csv}`를 commit 한다. annotated tag `exp/nsmt-flif-neo-20261103-headprobe`를 붙이고, `exp/nsmt-flif-neo`와 이 tag만 push 한다.

---

## 2026-11-04 17:54 KST — 사전 고정 + 구현: head 시험 H2·H6 (사용자 결정 11-04 "H2와 H6을 간단하게 검증해보자") — H2 attention pooling은 MIT-BIH 6 run, H6 선형 지름길 + 작은 head는 ETT 네 칸 24 run이다. 둘 다 query population LIF / f-LIF에만 붙인다. 기존 경로는 비트 단위로 같고, 점검 c55a–c를 통과했고, smoke 4/4가 끝났다. **11-03 제안의 "H6은 head energy도 줄인다"는 틀렸다: spike 덧셈 기준(10-28 이후의 표준)으로 세면 H6 head는 원래 head보다 energy가 약 3.7배 크다. parameter만 81 % 줄어든다**

**직전 commit:** `90d9371e6` (head 읽기 진단 결과, tag `exp/nsmt-flif-neo-20261103-headprobe`).

**사용자 요청 (11-04):**
- 진단 뒤 "시험할 head가 각각 무엇이었는지 간단하게 설명해줘"에 나는 H1–H6과 진단의 대응을 답했다. H2·H3는 "입력에 따라 바뀌는 가중치"만 진단이 보지 못했고, H6은 목적이 달라 진단으로 배제되지 않는다고 했다.
- 사용자: "H2와 H6을 **간단하게 검증**해보자."

**범위 ("간단하게"에 맞춰 내가 정함):**
- 모델: `nsmt4q_pop_lif`, `nsmt4q_pop_flif`만이다. 11-03 결정 3(새 head는 우리 모델에만)과 population 항상 포함 원칙에 따른다. Spikformer식은 원래 head로 보고만 한다.
- H2는 MIT-BIH만 본다.
  - H2는 token을 하나로 모으므로 위치별로 미래를 읽는 ETT head에는 맞지 않는다.
  - CinC는 넣지 않는다. H2가 좋으면 그때 넓힌다.
- H6은 ETT 네 칸(ETTh2·ETTm2 × H96·H720)이다. 결정 12와 11-03 답 2에 따른다.
- seed는 42 / 7 / 2026이다. 하이퍼파라미터 탐색은 없다(H2는 새 설정값이 없고, H6의 d = 8은 미리 고정). 그래서 validation 선택도 없다.
- 학습 방식은 기준선과 같다.
  - MIT-BIH: 학습 파일 전체, 30 epoch, lr 0.01, 마지막 epoch를 시험한다(`run_mitbih4.sh` 기본값).
  - ETT: `run_ett_dual.sh` 설정 그대로, validation 최고 weight를 시험한다.

**정의:**
- **H2 attention pooling** (`--head_pool attn`):
  - 지금 head는 `head(x.mean(2)).mean(0)`이다. x는 Hippocampus 출력 spike [T_h, B, N, D]이다.
  - H2는 token 평균 자리에 가중 평균 Σₙ aₙxₙ을 넣는다.
    - aₙ = softmax_N(q·xₙ / √D)이다. q ∈ ℝ^D는 학습되는 query이고, 점수층은 `Linear(D → 1)`(bias 없음)이다.
    - T_h step마다 따로 계산하고, logit은 지금처럼 T_h로 평균한다.
  - q는 0에서 시작한다. 그래서 처음에는 aₙ = 1/N이고, 지금 head와 똑같다.
  - 점수층은 다른 모든 module을 만든 뒤에 만든다. 그때 CPU 난수 상태를 따로 떼어 두므로(`torch.random.fork_rng`), 같은 seed에서 나머지 model의 초기값이 기준선과 같다.
  - 늘어나는 parameter는 384개다(1,230,888 → 1,231,272).
- **H6 선형 지름길 + 작은 head** (`--fc_head h6 --fc_head_dim 8`):
  - 출력은 ŷ = Linear(L → H)(x̃) + Linear(N·d → H)(펼침(proj(s)))다.
    - x̃는 창 정규화한 입력 96 step이다.
    - proj = token마다 `Linear(D → d)`, d = 8이다. 각 T_h step의 0/1 spike에 적용한 뒤 T_h로 평균한다. bias가 없어 T_h 평균에 적용한 것과 수학적으로 같다. 대신 syops가 이 층을 spike 덧셈으로 센다.
    - 정규화는 출력 뒤에 되돌린다(지금과 같음). bias는 모두 없다(`--no-bias`). 초기값은 지금 head와 같은 trunc_normal(std 0.02)이다.
  - 같은 weight에서 몸통 항을 빼고 지름길만 남긴 test MSE·MAE도 잰다(`mse_lin`·`mae_lin`, `final+result.csv`·RESULT에 추가).
  - head parameter (D 64, N 24, L 96):

| 칸 | 지금 head N·D·H | H6 (D·d + N·d·H + L·H) | 변화 |
|---|---|---|---|
| H96 | 147,456 | 512 + 18,432 + 9,216 = 28,160 | −80.9 % |
| H720 | 1,105,920 | 512 + 138,240 + 69,120 = 207,872 | −81.2 % |

**11-03 제안의 정정 — H6의 energy:**
- 11-03에 나는 H6이 "head parameter와 energy도 줄인다"고 적었다. parameter는 맞지만, energy는 세는 방식에 따라 다르다.
- 지금 head의 입력은 T_h 평균 spike다. 그래서 기록된 energy(syops)는 이 head를 곱셈(MAC, 4.6 pJ)으로 센다. 10-28 이후 우리는 이 head를 step별 spike 덧셈(AC, 0.9 pJ)으로 다시 센 값을 표준으로 쓴다(`energy_recount_ett.py`).
- H6의 두 번째 층과 지름길은 실수를 읽으므로 MAC이다. 추정은 아래와 같다(창 하나 = 7채널, head 입력 발화율 0.063–0.075, 단위 µJ).

| 칸 | 지금 head, spike 덧셈 재계산 | 지금 head, 기록값(MAC) | H6 head |
|---|---|---|---|
| H96 | 0.24–0.28 | 4.75 | 0.91 |
| H720 | 1.77–2.10 | 35.61 | 6.70 |

- 정리하면, H6은 기록값 기준으로는 energy가 줄지만 표준인 재계산 기준으로는 약 3.7배 늘어난다. 지름길 하나(L·H MAC)만으로도 지금 head의 재계산 energy보다 크다.
- 전체 energy로 보면 재계산한 기준선보다 H96에서 약 +0.7 µJ, H720에서 약 +4.9 µJ 늘어날 것이다.

**코드 (기본값이면 기존과 같음):**
- `classification/model.py`: `head_pool` 인자, `head_score`, `_pool()`을 추가했다. head를 부르는 네 곳이 `_pool()`을 거친다. 기본값 `mean`은 `x.mean(2)` 그대로다.
- `classification/forecast_wrap.py`: `Forecaster(..., head_kind, head_dim, seq_len)`, `proj`·`head`·`shortcut`, `body_off`를 추가했다. 기본값 `flat`은 기존 코드 그대로다.
- `classification/train_forecast.py`: 새 인자를 전달하고, H6이면 `mse_lin`·`mae_lin` 열을 추가한다.
- `classification/config.py`: `--head_pool {mean, attn}`, `--fc_head {flat, h6}`, `--fc_head_dim`(기본 8)을 추가했다. 폴더 접미사는 `_hpattn`, `_fhh6d8`이다.
- `classification/load_model.py`: `head_pool`을 전달한다.
- 실행 스크립트:
  - `classification/scripts/run_mitbih4.sh`: 조건 `nsmt4q_pop_<lif|flif>_hattn` 추가
  - `forecasting/scripts/run_ett_dual.sh`: 조건 `nsmt4q_pop_<lif|flif>_h6` 추가
  - 나머지 조건과 설정은 그대로다. 수정 전에 두 스크립트를 쓰는 작업이 없음을 확인했다.
- 새 파일:
  - `classification/fw_identity_head.py` (c55a)
  - `classification/check_head_h2h6.py` (c55b·c)
  - `classification/scripts/make_queue_h2h6.sh` (대기열 → `scripts/queues/head-h2h6-20261104.txt`, git 제외)
  - `classification/summarize_head_h2h6.py` (판정표)

**점검 (fail-closed):**
- **c55a 기존 경로 비트 동일:** 고치기 전에 아래 15개 항목을 저장했다. 같은 코드로 두 번 돌려 결정적임을 먼저 확인했다. 고친 뒤 다시 돌려 15개 모두 같았다.
  - 저장 대상: MIT-BIH 크기 query pop LIF / f-LIF 새 model의 state_dict·학습 모드 logit·모든 기울기
  - 실제 MIT-BIH query checkpoint의 시험 logit
  - ETTh2 H96·H720 query forecaster의 state_dict·학습 출력·모든 기울기와 실제 checkpoint의 시험 출력
- **c55b H2** (두 neuron 모두 통과):
  - state_dict가 기준선과 같고 `head_score.weight`만 더해진다.
  - q = 0에서 학습 logit이 mean head와 같다(최대 차이 0.0).
  - q에 기울기가 간다(최대 2.7e-4).
  - 무작위 q에서 pooling이 손으로 계산한 softmax 가중합과 같다(최대 1.2e-7). 가중치 합은 1이고 균일하지 않다.
- **c55c H6** (H96·H720 통과):
  - parameter 모양이 (8, 64), (H, 192), (H, 96)이고 N·D × H 층이 없다.
  - step별 proj 뒤 평균 = 평균의 proj(상대 9e-8).
  - `body_off` 출력 = 지름길만(정확히 같음).
  - 전체 출력 = 지름길 + head(proj)를 손으로 계산한 값(상대 7e-8).
  - 기울기가 proj·head·shortcut·Neocortex(`time_block`, `encoding_neo`)·Hippocampus(`data_block`, `encoding`)에 모두 닿는다.
  - **점검에서 잡은 것:** 첫 시도는 새로 만든 몸통으로 했는데, 그 Hippocampus가 spike를 하나도 내지 않아 비교가 비었다(0/0 = NaN). fail-closed 규칙대로 실패했다. 몸통을 학습된 ETTh2 seed 42 checkpoint로 바꾸고(발화율 0.066 / 0.075), "spike가 있다"는 조건을 점검에 더했다.
- **smoke** (1 epoch, seed 42; MIT-BIH는 GPU 1, ETTh2 H96은 GPU 3에서 4/4 RESULT, SKIP 0):
  - `logargs.txt`의 설정이 의도와 같다.
    - H2: `head_pool=attn`, `fc_head=flat`, query, `neo_grad=1.0`, lr 0.01
    - H6: `head_pool=mean`, `fc_head=h6`, `fc_head_dim=8`, lr 0.0005
  - syops가 층별로 의도대로 센다.
    - `head_score`와 `proj`는 0/1 입력이라 덧셈(AC)이다. 발화율은 6.9 % / 8.0 %다.
    - H6의 `head`(129.02 K = 192·96·7)와 `shortcut`(64.51 K = 96·96·7)은 곱셈(MAC)이다.
  - parameter: H2 1,231,272, H6 ETTh2 H96 56,248(기준선 175,544).
  - RESULT에 `mse_lin`이 들어간다(1 epoch 0.3007 / 0.3006).
  - q는 1 epoch 뒤 ‖q‖ = 7.7 / 7.9로, 0에서 벗어난다.
  - run당 33–40초가 걸렸다.
  - `summarize_head_h2h6.py`가 기준선 수치를 재현한다: MIT-BIH query pop LIF / f-LIF 92.17 / 92.02, ETT 기준선 MSE(예: ETTh2 H96 0.291209 / 0.289049), Spikformer식 MIT-BIH 92.22.

**기준선 (이미 있는 run, 같은 실행 스크립트·설정; c55a로 기존 경로가 같음을 확인):**
- H2: `flif-v1-mitbih-query` 6 run (11-01, `nsmt4q_pop_<n>`, lr 0.01, `val=0`)
- H6: `forecasting/results/flif-v1-ett-query` ETTh2 12 run (10-30), `flif-v1-ett-query-m2` ETTm2 12 run (11-03)

**판정 (사전 고정; 값이 빠지거나 중복되거나 유한하지 않으면 "미완"):**
- **H2** (모델마다 seed 3쌍): Δ = H2 − mean head의 test macro-F1(%p)
  - 좋음: 평균 ≥ +0.5 %p이고 2/3 seed 양수
  - 나쁨: 그 거울
  - 나머지는 차이 없음
- **H6** (모델마다 4칸 × seed 3 = 12쌍): r = H6 / 지금 head의 test MSE − 1
  - 좋음: 평균 r ≤ −1 %이고 8/12 음수
  - 나쁨: 평균 r ≥ +1 %이고 8/12 양수
  - 칸별 판정(평균 ±1 %, 2/3 seed)을 함께 적는다.
- **결론:** 두 모델 모두 좋으면 "좋음", 한 모델만이면 "neuron에 따라 다름(약함)", 둘 다 나쁘면 "나쁨", 나머지는 "차이 없음"이다.
- **보고 전용:**
  - 부류별 F1, H2의 학습된 ‖q‖
  - energy: MIT-BIH는 기록값. ETT는 H6 기록값을 기준선의 spike 덧셈 재계산 및 기준선 기록값과 나란히 적는다. H6 기록값은 이미 spike를 읽는 층을 덧셈으로 센다. 다만 T_h 평균에 드는 덧셈 (T_h − 1)·N·d·C는 빠졌다(창당 약 4,000번, 0.004 µJ).
  - parameter
  - H6 / 10-18 선형 기준선 − 1: 몸통이 선형 예측에 더하는 몫이다. 선형 기준선 = 창 정규화 + Linear(96 → H), 다른 학습 스크립트.
  - H6 / 자기 지름길만 − 1: 학습된 H6이 몸통 항에 얼마나 기대는가를 본다. 두 항의 나눔은 유일하지 않으므로 몸통의 가치가 아니다.
  - Spikformer식(원래 head)과의 차이: 몸통과 head가 함께 다르다(결정 3).

**읽는 법 (미리 적음):**

| 결과 | 뜻 | 다음 후보 |
|---|---|---|
| H2 좋음 | 입력에 따라 token 가중치를 바꾸면 MIT-BIH에서 이득이 있다(진단 R1이 못 본 부분) | CinC로 넓히기, H3(Neocortex가 고르는 pooling) |
| H2 차이 없음 | 입력에 따른 가중치로도 MIT-BIH head 읽기는 병목이 아니다 | MIT-BIH에서 H2·H3 정리 |
| H6 좋음 | 지름길 + 작은 head가 정확도를 올린다 | 다른 구조(B형·바꿔 넣기)에도 적용 검토 |
| H6 차이 없음 | 정확도는 같고 head parameter는 81 % 적다. 대신 energy(재계산 기준)는 늘어난다 | parameter와 energy 중 무엇을 우선할지 사용자 결정 |
| H6 나쁨 | 이 형태로는 쓰지 않는다. 지름길과 작은 head 중 어느 쪽 탓인지는 이 시험으로 가를 수 없다 | 원하면 둘을 나눈 대조 |

**사전 예상:**
- H2: 두 모델 모두 차이 없음(|Δ| < 0.5 %p). S·F F1 변화는 1 %p 안이다.
  - 이유: 진단에서 R1(위치별 고정 가중치를 포함)이 +0.15 / +0.11 %p였고, S·F가 어떤 읽기에서도 움직이지 않았다.
  - q는 0에서 벗어나 가중치가 균일하지 않게 되겠지만(smoke ‖q‖ 7.7), F1은 그대로일 것이다.
- H6 정확도: 두 모델 모두 12쌍 판정 차이 없음(|평균 r| < 1 %).
- H6 / 선형 기준선: ETTh2 H96은 ±1 % 안, ETTm2 두 칸은 2 % 이상 낮다.
  - 이유: 진단의 R6(원 입력 선형)이 ETTh2 H96에서 몸통과 같았고, ETTm2에서는 3–4 % / 2 % 나빴다.
- energy: 위 추정대로 재계산 기준선보다 H96 약 +0.7 µJ, H720 약 +4.9 µJ.

**실행:**
- NSMT/에서 tmux `flif_h2h6`로 `bash scripts/gpu_pool2.sh nsmt_flif_v1/classification/scripts/queues/head-h2h6-20261104.txt 0,1,2,3`을 띄운다.
- 순서: ETTm2 12 → MIT-BIH 6 → ETTh2 12.
- 결과 줄: `classification/results/flif-v1-mitbih-h2/raw.txt`, `forecasting/results/flif-v1-ett-h6/raw.txt`
- GPU는 다른 대화(wt-flif-pop-v3)의 학습과 나눠 쓴다. run 시간만 적고 끝나는 시각은 어림하지 않는다.

**한계:**
- 기준선은 다른 날(10-30·11-01·11-03)에 학습됐다. GPU 연산이 비트 단위로 재현되지 않으므로, 같은 seed라도 같은 학습 궤적은 아니다. 짝은 seed로만 맞춘다.
- H6은 지름길과 작은 head를 함께 바꾼다. 두 효과를 가를 수 없다.
- d = 8은 근거 없이 고정했다(탐색 안 함).
- H2는 MIT-BIH 한 과제, 단일 query, key 변환 없음의 가장 단순한 형태다.
- seed 3개, query population 두 모델만 본다. 탐색 수준의 결과다.
- 선형 기준선은 다른 학습 스크립트로 학습됐다(10-18).

**commit:** 이 항목과 위 코드·스크립트·점검 스크립트를 commit 하고 `exp/nsmt-flif-neo`만 push 한 뒤 pool을 시작한다.

---

## 2026-11-04 19:12 KST — 결과: head 시험 H2·H6 (30 run, query population LIF / f-LIF) — 사전 고정 규칙으로 H2(MIT-BIH)와 H6(ETT 네 칸) 모두 두 모델에서 "차이 없음"이다. H2 − mean head는 −0.09 / −0.03 %p다. H6 / 지금 head − 1은 12쌍 평균 −0.25 / −0.05 %다(음수 7/12, 5/12). 칸별로는 ETTh2 H96만 좋음(−1.75 / −1.25 %)이고, ETTh2 H720은 반대 방향이다(+0.88 / +0.42 %). H6은 head parameter를 81 % 줄이지만, 전체 energy(spike 덧셈 기준)는 H96에서 +0.5–0.7 µJ, H720에서 +4.8 µJ 늘었다. 사전 추정과 같다. 보고 전용: H2를 붙인 model은 Hippocampus 발화율이 28 % / 19 % 낮았다(기록 energy −11 % / −9 %, 6/6 seed). 원인은 이 시험으로 알 수 없다

**직전 commit:** `973448596` (사전 고정 + 구현, 바로 위 항목).

**실행:**
- tmux `flif_h2h6`, NSMT/에서 `bash scripts/gpu_pool2.sh nsmt_flif_v1/classification/scripts/queues/head-h2h6-20261104.txt 0,1,2,3`
- 17:55:57에 시작해 마지막 run이 19:08:34에 끝났다.
- RESULT 30개(MIT-BIH 6, ETT 24), SKIP 0. `gpu_pool2.sh`는 항상 rc=0을 찍으므로 SKIP 줄로 확인했다.
- run당 시간(`time_s`, 단위 초; GPU를 다른 대화의 학습과 나눠 씀):
  - MIT-BIH H2 481–605
  - ETTh2 H96 170–239, H720 196–238
  - ETTm2 H96 861–1077, H720 715–1115
- 코드는 `973448596`, 환경은 `snn_recall`이다. 설정은 사전 고정 항목대로이고(`logargs.txt`는 smoke에서 확인), 결과 줄의 `sha=973448596`이다.
- 요약: classification 폴더에서 `python summarize_head_h2h6.py` → `classification/results/flif-v1-head-h2h6-summary.md`

**H2 — attention pooling (MIT-BIH test macro-F1 %, 마지막 epoch weight):**

| model | head | seed 42 | seed 7 | seed 2026 | 평균 |
|---|---|---|---|---|---|
| query pop LIF | mean (기준선) | 92.19 | 92.00 | 92.33 | 92.17 |
| query pop LIF | H2 | 92.16 | 91.75 | 92.33 | 92.08 |
| query pop f-LIF | mean (기준선) | 92.04 | 91.84 | 92.18 | 92.02 |
| query pop f-LIF | H2 | 92.11 | 91.94 | 91.92 | 91.99 |

| model | Δ = H2 − mean (42 / 7 / 2026) | 평균 | 양수 | 판정 |
|---|---|---|---|---|
| query pop LIF | −0.03 / −0.26 / +0.00 | −0.09 | 1/3 | 차이 없음 |
| query pop f-LIF | +0.07 / +0.10 / −0.25 | −0.03 | 2/3 | 차이 없음 |

**H6 — 선형 지름길 + 작은 head (ETT test MSE, validation 최고 weight):**

| model | 칸 | 지금 head (평균) | H6 (평균) | r = H6 / 지금 − 1 (42 / 7 / 2026, %) | 칸 평균 | 칸 판정 |
|---|---|---|---|---|---|---|
| query pop LIF | ETTh2 H96 | 0.291209 | 0.286079 | −0.01 / −2.13 / −3.12 | −1.75 | 좋음 |
| query pop LIF | ETTh2 H720 | 0.413544 | 0.417177 | +0.28 / +1.42 / +0.94 | +0.88 | 차이 없음 |
| query pop LIF | ETTm2 H96 | 0.176042 | 0.176102 | −0.06 / −0.21 / +0.37 | +0.03 | 차이 없음 |
| query pop LIF | ETTm2 H720 | 0.402798 | 0.402178 | +0.42 / −0.19 / −0.69 | −0.15 | 차이 없음 |
| query pop f-LIF | ETTh2 H96 | 0.289049 | 0.285390 | +0.09 / −1.96 / −1.90 | −1.25 | 좋음 |
| query pop f-LIF | ETTh2 H720 | 0.413543 | 0.415294 | +0.19 / −0.14 / +1.23 | +0.42 | 차이 없음 |
| query pop f-LIF | ETTm2 H96 | 0.176527 | 0.177931 | +1.32 / +0.45 / +0.61 | +0.80 | 차이 없음 |
| query pop f-LIF | ETTm2 H720 | 0.401944 | 0.401347 | +0.20 / −0.06 / −0.59 | −0.15 | 차이 없음 |

| model | 12쌍 평균 r | 음수 | 판정 |
|---|---|---|---|
| query pop LIF | −0.25 % | 7/12 | 차이 없음 |
| query pop f-LIF | −0.05 % | 5/12 | 차이 없음 |

**결론 (사전 고정 규칙):**

| head | pop LIF | pop f-LIF | 결론 |
|---|---|---|---|
| H2 (MIT-BIH) | 차이 없음 | 차이 없음 | 차이 없음 |
| H6 (ETT) | 차이 없음 | 차이 없음 | 차이 없음 |

**ETTh2 H96의 칸별 "좋음"을 어떻게 읽나:**
- 사전 고정 결론은 12쌍 판정이다. 칸별 판정은 함께 적기로 한 보조 정보다.
- 이 칸에서도 seed 42는 차이가 없다(−0.01 / +0.09 %). 차이는 seed 7·2026에서 나왔고, 그 두 seed는 기준선 값이 높았다(LIF 0.2956 / 0.2913, f-LIF 0.2936 / 0.2897).
- 같은 데이터의 H720은 반대 방향이다(+0.88 / +0.42 %).
- 그래서 이 한 칸으로 결론을 바꾸지 않는다.

**사전 예상과 비교:**

| 예상 | 결과 | 맞음? |
|---|---|---|
| H2 두 모델 모두 차이 없음(\|Δ\| < 0.5 %p) | −0.09 / −0.03 %p | 맞음 |
| H2에서 S·F F1 변화 1 %p 안 | S −0.62 / +0.01, F +0.35 / −0.03 %p | 맞음 |
| q는 0에서 벗어남 | ‖q‖ 19.7–21.7 (smoke 1 epoch 7.7) | 맞음 |
| H6 12쌍 판정 차이 없음 | −0.25 / −0.05 % | 맞음 |
| H6 / 선형 기준선: ETTh2 H96 ±1 % 안 | −1.86 / −2.10 % | 틀림 (H6이 이 칸에서 지금 head보다 낮아서; 지금 head는 −0.10 / −0.85 %로 예상 범위였다) |
| H6 / 선형 기준선: ETTm2 두 칸 2 % 이상 낮음 | H96 −3.69 / −2.69 %, H720 −1.39 / −1.59 % | H96 맞음, H720 틀림 |
| 전체 energy가 재계산 기준선보다 H96 약 +0.7, H720 약 +4.9 µJ | H96 +0.50–0.70, H720 +4.75–4.78 µJ | 맞음 |

**보고 전용 1 — H2 model의 발화율과 energy (MIT-BIH, seed 3개 평균):**

| model | head | Hippocampus 발화율 | Neocortex 발화율 | 기록 energy µJ |
|---|---|---|---|---|
| query pop LIF | mean | 0.1476 | 0.0424 | 11.10 |
| query pop LIF | H2 | 0.1064 (−27.9 %) | 0.0379 | 9.86 (−11.2 %) |
| query pop f-LIF | mean | 0.1398 | 0.0623 | 12.26 |
| query pop f-LIF | H2 | 0.1132 (−19.0 %) | 0.0479 | 11.17 (−8.9 %) |

- Hippocampus 발화율은 6개 seed 모두 기준선보다 낮다(LIF 0.102–0.110 vs 0.144–0.151, f-LIF 0.107–0.117 vs 0.137–0.144).
- energy 감소는 몸통 synapse 몫에서 나온다(LIF 8.38–8.57 → 7.21–7.44 µJ). head 쪽 셈은 두 head가 같다. pooling 결과가 실수라 head는 둘 다 곱셈으로 세고, `head_score`는 0/1 입력이라 덧셈이다.
- 원인은 알 수 없다. attention 가중치를 저장하지 않았고, 기준선은 다른 날(11-01) 학습됐다. 사전 고정한 판정 대상이 아니다.

**보고 전용 2 — H6이 몸통 항에 얼마나 기대나, 선형 기준선과의 차이 (seed 3개 평균, %):**

| model | 칸 | H6 / 지름길만 − 1 | H6 / 선형 기준선 − 1 | (참고) 지금 head / 선형 기준선 − 1 |
|---|---|---|---|---|
| query pop LIF | ETTh2 H96 | −3.60 | −1.86 | −0.10 |
| query pop LIF | ETTh2 H720 | −1.08 | −0.86 | −1.73 |
| query pop LIF | ETTm2 H96 | −8.21 | −3.69 | −3.73 |
| query pop LIF | ETTm2 H720 | −1.95 | −1.39 | −1.23 |
| query pop f-LIF | ETTh2 H96 | −3.87 | −2.10 | −0.85 |
| query pop f-LIF | ETTh2 H720 | −1.45 | −1.31 | −1.73 |
| query pop f-LIF | ETTm2 H96 | −6.60 | −2.69 | −3.46 |
| query pop f-LIF | ETTm2 H720 | −1.90 | −1.59 | −1.44 |

- 선형 기준선은 10-18에 다른 학습 스크립트로 학습한 창 정규화 + Linear(96 → H)다(0.2915 / 0.4208 / 0.1829 / 0.4078).
- H720 두 칸에서 몸통 항을 빼도 MSE가 1–2 %만 나빠진다. 학습된 H6은 긴 예측에서 대부분 지름길로 예측한다.
- 두 항의 나눔은 유일하지 않다. 그래서 첫 열은 몸통의 가치가 아니라 학습된 H6이 몸통 항을 얼마나 쓰는가다.

**보고 전용 3 — energy와 parameter (ETT, seed 3개 평균, µJ):**

| model | 칸 | 지금 head, spike 덧셈 재계산 | 지금 head, 기록값 | H6, 기록값 | H6 − 재계산 | parameter 지금 → H6 |
|---|---|---|---|---|---|---|
| query pop LIF | ETTh2 H96 | 11.27 | 15.73 | 11.97 | +0.70 | 175,544 → 56,248 |
| query pop LIF | ETTh2 H720 | 12.92 | 46.61 | 17.69 | +4.77 | 1,134,008 → 235,960 |
| query pop LIF | ETTm2 H96 | 13.23 | 17.72 | 13.73 | +0.50 | 184,560 → 65,264 |
| query pop LIF | ETTm2 H720 | 14.36 | 48.18 | 19.11 | +4.75 | 1,143,024 → 244,976 |
| query pop f-LIF | ETTh2 H96 | 13.54 | 18.02 | 14.19 | +0.65 | 175,544 → 56,248 |
| query pop f-LIF | ETTh2 H720 | 15.16 | 48.85 | 19.93 | +4.77 | 1,134,008 → 235,960 |
| query pop f-LIF | ETTm2 H96 | 16.53 | 21.02 | 17.07 | +0.54 | 184,560 → 65,264 |
| query pop f-LIF | ETTm2 H720 | 17.74 | 51.58 | 22.52 | +4.78 | 1,143,024 → 244,976 |

- H6 기록값은 spike를 읽는 층(`proj`)을 이미 덧셈으로 센다. 그래서 표준(spike 덧셈 재계산)과 같은 기준으로 비교할 수 있다. T_h 평균에 드는 덧셈(창당 약 0.004 µJ)은 빠져 있다.
- H6 − 재계산 값에는 몸통 발화율 차이도 섞여 있다. H6 model의 Hippocampus 발화율은 8칸 중 6칸에서 조금 낮고, Neocortex 발화율은 8칸 중 6칸에서 조금 높다(예: ETTm2 H96 LIF 0.0732 → 0.0687, 0.0269 → 0.0323).

**보고 전용 4 — Spikformer식(원래 head)과의 차이 (결정 3에 따라 Spikformer식에는 새 head를 붙이지 않음; 몸통과 head가 함께 다름):**
- MIT-BIH: Spikformer식 92.22. H2 − Spikformer식은 −0.14 / −0.23 %p다.
- ETT: Spikformer식 0.2903 / 0.4223 / 0.1775 / 0.4034(ETTh2 H96 / H720 / ETTm2 H96 / H720).
  - H6 / Spikformer식 − 1: LIF −1.45 / −1.21 / −0.79 / −0.30 %, f-LIF −1.69 / −1.66 / +0.24 / −0.51 %
  - (참고) 지금 head / Spikformer식 − 1: LIF +0.31 / −2.07 / −0.82 / −0.15 %, f-LIF −0.43 / −2.07 / −0.55 / −0.36 %

**보고 전용 5 — 부류별 F1 (MIT-BIH %, seed 3개 평균; N / S / V / F / Q):**
- query pop LIF: mean 99.26 / 86.18 / 96.08 / 80.36 / 98.98, H2 99.24 / 85.56 / 95.81 / 80.71 / 99.08
- query pop f-LIF: mean 99.23 / 85.70 / 96.14 / 79.97 / 99.04, H2 99.23 / 85.71 / 96.12 / 79.94 / 98.95

**읽는 법 적용 (사전 고정 표):**
- **H2 차이 없음:** 입력에 따라 token 가중치를 바꿔도 MIT-BIH의 head 읽기는 병목이 아니다. 11-03 진단(고정 가중치 읽기 R1 +0.15 / +0.11 %p)과 같은 방향이다. 표의 다음 후보는 "MIT-BIH에서 H2·H3 정리"다. H3(Neocortex가 고르는 pooling)는 시험하지 않았다.
- **H6 차이 없음:** 정확도는 같고 head parameter는 81 % 적다. 대신 표준 energy는 H96에서 +0.5–0.7 µJ(+3–6 %), H720에서 +4.8 µJ(+27–37 %) 늘어난다. 표의 다음 후보는 "parameter와 energy 중 무엇을 우선할지 사용자 결정"이다.

**한계:**
- 기준선은 다른 날(10-30·11-01·11-03) 학습됐다. 같은 seed라도 같은 학습 궤적이 아니다(GPU 연산이 비트 단위로 재현되지 않음).
- H6은 지름길과 작은 head를 함께 바꾼다. 두 효과를 가를 수 없다. d = 8은 탐색하지 않았다.
- ETTh2 두 칸과 ETTm2 H720에서는 validation 최고 epoch가 0–4다(두 head 모두). 짧은 학습 안에서 비교한 것이다.
- H2는 MIT-BIH 한 과제, 단일 query, key 변환 없음의 가장 단순한 형태다. attention 가중치를 저장하지 않았다.
- seed 3개, query population 두 모델만 봤다. 탐색 수준의 결과다.

**파일 (git):**
- `classification/results/flif-v1-mitbih-h2/{raw.txt, pool_runs.txt}`
- `forecasting/results/flif-v1-ett-h6/{raw.txt, pool_runs.txt}`
- `classification/results/flif-v1-head-h2h6-summary.md`
- smoke 결과 `classification/results/smoke-h2-mitbih-20261104/raw.txt`, `forecasting/results/smoke-h6-ett-20261104/raw.txt`
- 로컬에만 둔다: `classification/log/flif-v1-mitbih-h2/`, `forecasting/log/flif-v1-ett-h6/`, smoke log 폴더(checkpoint·TensorBoard·`logargs.txt`), pool 기록 원본 `classification/log/head-h2h6-pool-20261104.log`

**점검:** 결과 줄 수(6 / 24), SKIP 0, 요약 스크립트의 기준선 재현(사전 고정 항목)을 확인했다. 새 점검은 없다.

**commit / tag:** 이 항목과 위 결과 파일을 commit 하고, annotated tag `exp/nsmt-flif-neo-20261104-h2h6`를 붙인다. `exp/nsmt-flif-neo`와 이 tag만 push 한다.

**다음 (사용자 결정 대기):** H6의 parameter와 energy 중 무엇을 우선할지, head 쪽 시험을 여기서 정리할지. 이전부터 남은 결정(P1 / P2 run, 제안 P7–P9, MIT-BIH 환자 간 분할 과제, 보고서 두 개 commit 여부)도 그대로다.

---

## 2026-11-05 10:36 KST — 분석(학습 없음): [query pop LIF NSMT T=4] 결과표와 NSMT 논문·Spikformer식 비교 — ETT에서 원 NSMT와 같은 학습 방식으로 비교하면 MSE 차이 없음(R +0.36 %, 4/12), energy 0.20배. 논문 인쇄값보다는 네 칸 모두 높다(3 seed 평균 +0.60 ~ +1.11 %). MIT-BIH는 재현한 NSMT보다 좋음(+0.59 %p, 3/3), energy 0.47배. Spikformer식과는 두 과제 모두 차이 없음(ETT R −0.68 %, 9/12; MIT-BIH −0.05 %p)이고 energy는 1.24배·1.16배다

**직전 commit:** `412f8ed0e` (head 시험 H2·H6 결과, tag `exp/nsmt-flif-neo-20261104-h2h6`).

**사용자 요청 (11-05):** "query population LIF neuron으로 NSMT T=4 모델을 실험한 결과 중 가장 효과적이었던 버전으로 결과표를 정리해줘. 그리고 NSMT 원문의 모델 결과랑 Spikformer와 비교해줘."

**방법:** 새 학습·새 평가 없이 기존 RESULT 줄에서 다시 계산했다. 명령은 classification 폴더에서 `python compare_query_pop_lif_paper.py`이고, 결과는 `results/flif-v1-query-pop-lif-vs-paper.md`다. 환경은 `snn_recall`이다.

**점검 (fail-closed, 어긋나면 스크립트가 멈춘다):**
- NSMT 재현 seed 42가 논문 Table 13 네 칸(MSE·MAE)과 Table 6 두 칸(H720 energy)을 반올림 범위에서 재현한다.
- 앞선 판정을 재현한다: query − Spikformer식 R −0.68 %(9/12), H6 − 기본 R −0.25 %(7/12), MIT-BIH 평균 92.17·92.22.
- 값이 빠지거나 중복되거나 유한하지 않으면 멈춘다.
- 논문 수치는 `papers/NSMT.pdf`의 Table 5·6·13·14에서 옮겼다.

**버전 선택 (내 판단):** 보고 버전은 **기본 버전**(ETT flat head, lr 5e-4, soma reset subtract; MIT-BIH mean head, lr 0.01)이다.

| 버전 | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | validation L1 (기본 대비) | 판단 |
|---|---|---|---|---|---|---|
| 기본 | 0.2912 | 0.4135 | 0.1760 | 0.4028 | 1.0000 | 보고 버전 |
| H6 head | 0.2861 | 0.4172 | 0.1761 | 0.4022 | 1.0000 | 12쌍 차이 없음, energy 1.20배, 전체 parameter −68 ~ −79 % |
| lr 2.5e-4 | 0.2883 | 0.4160 | not run | not run | 1.0006 | validation이 고르지 않음 |
| lr 1e-3 | 0.2925 | 0.4179 | not run | not run | 1.0014 | 〃 |
| lr 2e-3 | 0.2987 | 0.4221 | not run | not run | 1.0049 | 〃 |
| reset zero | 0.2931 | 0.4159 | not run | not run | 0.9993 | validation이 골랐지만 test +0.61 %, 차이 없음 |

- MIT-BIH: 기본 92.17, H2 92.08(차이 없음, energy 9.86 대 11.10 µJ). lr 0.02는 80 / 20 분할에서 validation이 골랐다(test 91.66 대 같은 분할의 lr 0.01 91.50, 차이 없음). 학습 파일 전체로는 돌리지 않았다.
- 고른 이유:
  - 어떤 변경도 사전 고정 판정을 통과하지 못했다.
  - 네 칸 모두 돌린 대안은 H6뿐인데, H6과 기본의 validation 평균이 같다.
  - energy를 함께 보면 기본이 낮다.
  - 칸마다 validation으로 고르는 방법은 쓰지 않았다. ETTh2 H720에서 가장 낮은 validation(lr 2e-3, 차이 0.06 %)의 test가 가장 나빠(0.4221), 이 크기의 validation 차이는 잡음이다.

**ETT test MSE / MAE (seed 42, 7, 2026 평균; 논문 행은 seed 42 인쇄값):**

| 행 | 학습 방식 | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 |
|---|---|---|---|---|---|
| query pop LIF 기본 | patience 10, 최고 validation weight | 0.2912 / 0.3347 | 0.4135 / 0.4322 | 0.1760 / 0.2529 | 0.4028 / 0.3956 |
| NSMT 재현, 같은 방식 | patience 10, 최고 validation weight | 0.2896 / 0.3345 | 0.4153 / 0.4358 | 0.1744 / 0.2503 | 0.4014 / 0.3931 |
| NSMT 재현, 논문 방식 | patience 2, 마지막 weight | 0.2835 / 0.3312 | 0.4097 / 0.4299 | 0.1750 / 0.2514 | 0.4002 / 0.3932 |
| NSMT 논문 Table 13 | seed 42, 인쇄값 | 0.288 / 0.334 | 0.409 / 0.429 | 0.175 / 0.251 | 0.399 / 0.393 |
| Spikformer식 (우리) | patience 10, 최고 validation weight | 0.2903 / 0.3350 | 0.4223 / 0.4366 | 0.1775 / 0.2536 | 0.4034 / 0.3959 |
| iSpikformer, 논문 Table 14 | seed 42, 인쇄값 | 0.308 / 0.349 | 0.438 / 0.439 | 0.178 / 0.256 | 0.406 / 0.398 |

**판정 (ETT 12쌍, r = query / 상대 − 1, %):**

| 상대 | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | R | 낮은 쌍 | 판정 | energy 배 |
|---|---|---|---|---|---|---|---|---|
| NSMT 재현, 같은 방식 | +0.58 | −0.42 | +0.95 | +0.34 | +0.36 | 4/12 | 차이 없음 | 0.20 |
| NSMT 재현, 논문 방식 (방식이 다름) | +2.76 | +0.93 | +0.58 | +0.65 | +1.23 | 1/12 | 나쁨 | 0.20 |
| Spikformer식 | +0.30 | −2.07 (좋음) | −0.80 | −0.16 | −0.68 | 9/12 | 차이 없음 | 1.24 |
| (보고) H6 − Spikformer식 | −1.47 | −1.21 | −0.77 | −0.31 | −0.94 | 11/12 | 차이 없음 | 1.48 |

- 논문 인쇄값 대비: 3 seed 평균 +1.11 / +1.11 / +0.60 / +0.95 %, seed 42끼리 −0.45 / +1.36 / +0.59 / +0.39 %.

**energy (µJ, 시냅스 + neuron; flat head는 spike 덧셈으로 재계산, 10-28 이후 표준):**

| 행 | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 |
|---|---|---|---|---|
| query pop LIF 기본 | 11.27 | 12.92 | 13.23 | 14.36 |
| NSMT 재현, 같은 방식 | 56.78 | 68.57 | 64.93 | 71.40 |
| Spikformer식 | 9.30 | 10.79 | 10.28 | 11.48 |

- 시냅스만(논문 Table 6과 같은 양): query 5.99 / 7.63 / 6.81 / 8.03, NSMT 재현 33.77 / 45.59 / 38.94 / 46.63, 논문 Table 6 H720 44.90 / 46.72.
- 차이의 큰 부분은 Hippocampus 반복 수다. 원 NSMT는 T = token 수(ETT 24, `ours.py`의 `self.T = self.num_patches`), 이 모델은 T_h = 4다. 몫을 나눠 재지는 않았다.

**MIT-BIH test (30 epoch, lr 0.01, 마지막 epoch weight, seed 3개):**

| 행 | accuracy % | macro-F1 % | 시냅스 µJ | 시냅스 + neuron µJ | parameter |
|---|---|---|---|---|---|
| query pop LIF 기본 | 98.57 ± 0.04 | 92.17 ± 0.16 | 8.47 | 11.10 | 1,230,888 |
| NSMT 재현 | 98.41 ± 0.03 | 91.58 ± 0.06 | 19.06 | 23.86 | 1,226,112 |
| NSMT 논문 Table 5 | 98.45 | 91.91 | 19.05 | 인쇄 안 됨 | 인쇄 안 됨 |
| Spikformer식 | 98.55 ± 0.02 | 92.22 ± 0.21 | 7.87 | 9.55 | 904,488 |

- query − NSMT 재현: +0.55 / +0.43 / +0.79 %p, 평균 +0.59, 좋음, energy 0.47배.
- query − 논문 인쇄값: +0.26 %p(인쇄값 하나라 판정하지 않음). 재현 F1은 논문보다 0.33 %p 낮다.
- query − Spikformer식: −0.23 / −0.24 / +0.32 %p, 평균 −0.05, 차이 없음, energy 1.16배.

**읽을 때 주의:**
- **논문에는 Spikformer 행이 없다.** Table 14의 SpikF는 Spiking Fourier Network [43]이고, Spikformer 계열은 iSpikformer [24]다. Table 6의 1,050 µJ도 SpikF 값이므로 Spikformer의 energy로 인용하면 안 된다. "Spikformer식"은 우리 코드의 모델(T_h 4, Neocortex 없음)이다.
- 논문 수치의 조기 종료는 patience 2 + 마지막 weight이고, query는 patience 10 + 최고 validation weight다. 같은 NSMT도 방식에 따라 ETTh2 H96이 0.2835 ↔ 0.2896으로 달라진다. query를 논문 방식으로 돌린 run은 없다(not run).
- query와 비교 상대는 다른 날 학습됐고, 짝은 seed로만 맞췄다.
- ETT test를 여러 번 열었다. 버전 표는 탐색 기록이다.
- not run: ETTh1, ETTm1, 다른 예측 데이터셋, 이상 탐지, UEA 분류. CinC는 논문에 없고, 사용자 결정(11-04)으로 main result가 아니다.

**파일 (git):** `classification/compare_query_pop_lif_paper.py`, `classification/results/flif-v1-query-pop-lif-vs-paper.md`, 이 항목. 학습이 없으므로 tag는 붙이지 않는다. `exp/nsmt-flif-neo`만 push 한다.

---

## 2026-11-05 11:12 KST — 분석(학습 없음): 원문 NSMT를 그대로 택하면 어디까지 주장할 수 있는가 — ETT 수치 재현과 "Neocortex를 붙여도 손해가 없다"까지는 말할 수 있다. "Neocortex가 장기 기억을 준다"는 우리 측정이 지지하지 않고(hippo-only 대비 ETT 차이 없음·MIT-BIH 차이 없음, 다른 창의 Neocortex 출력으로 바꿔도 ±0.3 %), AD 수치는 재현할 수 없으며, Table 7의 본문·"Improvement" 열은 표의 energy와 맞지 않는다(실제 감소 30–35 %)

**직전 commit:** `d33567956` (결과표).

**사용자 질문 (11-05):** "만약 그냥 기존 NSMT 원문 논문을 선택하면 어디까지 주장할 수 있어?"

**방법:** 새 학습 없이 `papers/NSMT.pdf`의 주장과 기존 측정을 대조했다. 새로 계산한 값은 classification 폴더의 `python check_nsmt_claims.py` → `results/flif-v1-nsmt-claims-check.md`다. 나머지는 이 기록의 앞 항목을 인용한다. 환경은 `snn_recall`이다.

**새로 계산한 값 (seed 42 / 7 / 2026):**

| A − B | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | R % | A가 낮은 쌍 | 판정 | energy A/B |
|---|---|---|---|---|---|---|---|---|
| NSMT − Spikformer식 (같은 방식) | −0.27 | −1.66 | −1.73 | −0.50 | −1.04 | 10/12 | 좋음 | 6.25 |
| NSMT − hippo-only T = 24 (같은 방식) | +1.42 | +1.00 | +0.26 | +0.07 | +0.69 | 2/12 | 차이 없음 | 0.99 |
| hippo-only T = 24 − Spikformer식 (같은 방식) | −1.66 | −2.63 | −1.99 | −0.57 | −1.71 | 11/12 | 좋음 | 6.33 |
| NSMT − hippo-only T = 24 (논문 방식) | −0.09 | −1.05 | −0.09 | +0.02 | −0.30 | 7/12 | 차이 없음 | 0.97 |

- NSMT / 선형 기준선 − 1 (ETTh2 H96·H720, ETTm2 H96·H720): 같은 방식 −0.67 / −1.31 / −4.63 / −1.57 %, 논문 방식 −2.77 / −2.63 / −4.28 / −1.87 %. 선형 기준선은 다른 학습 스크립트다(10-18).
- MIT-BIH NSMT 재현 − Spikformer식 −0.64 %p(나쁨, energy 2.50배), − hippo-only −0.25 %p(차이 없음, 0.92배), − no_neo +1.18 %p(좋음, 1.83배).
- 논문 Table 7(w/ 정렬 / w/o 정렬 energy): ETTh2 0.701, ETTm1 0.655, ETTm2 0.662. 실제 감소는 29.9 / 34.5 / 33.8 %다. 본문은 "40–55 % 수준으로 준다"고 적었고, "Improvement" 열 42.74 / 52.79 / 51.10 %는 (w/o − w/) / w/, 즉 작은 값을 분모로 쓴 값과 같다.

**주장별 판단 (내 판단):**

| 논문의 주장 | 판단 | 근거 |
|---|---|---|
| ETT 수치 (Table 13) | 말할 수 있음 | 재현 16/16(10-14), seed 42 energy도 같음 |
| MIT-BIH energy·accuracy (Table 5) | 말할 수 있음 | 19.06 대 19.05 µJ, 98.41 대 98.45 |
| MIT-BIH F1 91.91 | 고쳐야 함 | 재현 91.58 ± 0.06, seed 42 91.64 |
| 같은 코드의 Spikformer식보다 ETT MSE가 낮음 | 조건부 | −1.04 %, 그러나 energy 6.25배이고 이 이득은 Neocortex 없는 hippo-only에도 있음(−1.71 %) |
| DNN에 필적 | 조건부 | NSMT 쪽만 재현. DNN은 돌리지 않음. 선형 기준선과 차이가 0.7–4.6 % |
| SpikF보다 유의하게 낫고 energy 23배 적음 | 조건부 | 논문 자체 검정(ETTm1·ETTm2), SpikF는 돌리지 않음 |
| T = N 정렬이 energy를 줄임 (Table 7) | 숫자 고친 뒤 조건부 | 실제 감소 30–35 %. 예측 이득 없음(4단계 R1 4/4 불통과). 해마 24 step 반복이 energy의 약 95 %이고 재학습 없이 4 step으로 줄여도 +0.5 % 이내(Phase A) |
| IAND가 energy를 줄임 (Table 1) | 확인 안 함 | ADD 대조를 돌리지 않음 |
| MIT-BIH에서 기존 SNN 대비 F1 +2.82 %p | 인용으로만 | 다른 논문 값과의 비교. 같은 코드의 Spikformer식이 NSMT보다 +0.64 %p, energy 0.40배 |
| Neocortex가 장기 기억·전역 문맥을 줌 | 지지 안 됨 | hippo-only 대비 차이 없음(두 학습 방식, MIT-BIH). 다른 창의 출력으로 바꿔도 ±0.3 %(Phase A). 상태는 batch마다 초기화. 보조 목표는 현재 patch만으로 R² 0.96 |
| Table 8: Neocortex 제거·보조 손실 제거 시 성능 하락 | 지지 안 됨 | ETTm1·SMD·Handwriting을 재현하지 않음. 공개 코드 `--gating ablation`은 실행되지 않음. 재구현 hippo-only는 ETTh2·ETTm2에서 차이 없음. 보조 손실은 CinC에서 차이 없음(12개 비교 중 좋음 0), ETT는 not run |
| 과제 일반성: AD (Table 9) | 말할 수 없음 | 저장 run 122개 중 일치 없음(10-14). 이 저장소 계산의 무작위 점수가 point-adjusted F1에서 원문보다 높음(MSL 84.60 대 76.51, SMAP 93.75 대 75.75, PSM 95.89 대 95.46; `exp/f-lif-pop-v3` 기록, 문턱 규칙이 같은지는 미확인) |
| 과제 일반성: UEA (Table 10) | 조건부 | 정확도가 맞는 run이 있지만 5개 중 3개는 공개 스크립트 설정과 같은 run이 없음 |

**한계:**
- Neocortex 판단의 근거는 ETTh2·ETTm2·MIT-BIH, seed 3개다. 논문 Table 8의 ETTm1·SMD·Handwriting에서 도움이 된다는 가능성은 재지 않았다.
- hippo-only는 우리 재구현이다(`ours_ablation2.py` 방식).
- Table 13 설정을 저장 run 1,096개에서 어떤 기준으로 골랐는지는 기록에 없다.
- SpikF, SpikeRNN, iSpikformer와 DNN 기준선은 돌리지 않았다.

**파일 (git):** `classification/check_nsmt_claims.py`, `classification/results/flif-v1-nsmt-claims-check.md`, 이 항목. 학습이 없으므로 tag는 붙이지 않는다. `exp/nsmt-flif-neo`만 push 한다.

---

## 2026-11-08 00:17 KST — 측정(학습 없음, checkpoint 15개): [query pop LIF NSMT T=4]의 Neocortex path — ETT에서는 Neocortex 마지막 층 발화율이 2–4 %이고, 앞쪽 token 5–7개는 거의 발화하지 않으며, 그 뒤에도 token당 row의 70–83 %(ETTm2 H96은 Q3·Q4에서 약 40 %)에서 그 token 전체가 침묵해 query가 0이 된다. attention 출력에서 Neocortex가 바꾸는 항의 크기 비중은 ETTh2 55–61 %, ETTm2 9–16 %, MIT-BIH 18 %다. MIT-BIH에서는 Neocortex가 침묵해도 q가 고정 벡터로 발화한다(q spike의 45 %). soma 가중치는 ETT에서 초기값 근처에 머문다. 설명용 측정이며 model 선택이나 판정을 바꾸지 않는다

**목적:** 사용자 요청(11-08) "[query pop LIF NSMT T=4] 모델의 Neocortex path를 자세히 설명해줘". 코드 설명이 실제 동작과 맞는지 확인하고, 학습된 model에서 이 path가 실제로 어떻게 움직이는지 잰다.

**branch·기준:** `exp/nsmt-flif-neo`, 기준 commit `07986f989`. 모델·학습 코드는 바꾸지 않았다.

**코드:** 새 `classification/neo_path_probe.py`(forward hook만 사용, 학습 없음). 산출물은 `classification/results/flif-v1-neo-path-probe.md`, `.json`.

**데이터·checkpoint:** `nsmt4q_pop_lif`, seed 42 / 7 / 2026, test split.
- ETTh2·ETTm2 × H96·H720: suite `flif-v1-ett-query`, `flif-v1-ett-query-m2`, `model_state/checkpoint.pth`(보고한 best-validation 가중치). 입력 96 step.
- MIT-BIH: suite `flif-v1-mitbih-query`(11-05 표의 기본 버전), `model_state/best+model.pt`.

**환경·명령:** `snn_recall`, GPU 0. classification 폴더에서 `CUDA_VISIBLE_DEVICES=0 python neo_path_probe.py`.

**구조(코드 확인, 식은 점검 c56b로 재현):**
- 입력: Hippocampus와 같은 token을 쓰지만 embedding 가중치는 따로 있다. Neocortex는 token을 축 0에 놓고 window당 한 번, 순서대로 읽는다(T = N, 한 방향, 상태는 window마다 0에서 시작).
- 층: embedding `Linear(P → D) + BN + population LIF` 뒤에 time layer `Linear(D → D) + BN + population LIF`를 M개 잇는다(ETTh2 M = 1, ETTm2·MIT-BIH M = 2). 층 사이 입력은 앞 층의 0/1 spike다.
- population LIF(단위마다): v_k ← v_k + (I − v_k)/τ_k (τ 4, 8, 16, 32, 가지는 reset 없음), a = Σ w_k v_k (w 학습, 초기값 0.5), H = V + (a − V)/2, s = [H ≥ 1], V = H − s. 역전파는 arctan surrogate, reset은 detach.
- query: 출력 [N, B, 1, D]를 T_h 4 step에 그대로 복사(`--neo_grad 1.0`이라 값과 기울기 모두 그대로) → `q_linear`(bias 없음) → `q_bn` → `q_lif`(spikingjelly LIF, 4 step, token 사이 상태 없음). key·value는 Hippocampus 자기 token이다.
- attention: softmax 없이 (q·kᵀ·D^−0.5 + b) @ v. b(relative bias)는 Neocortex와 무관하다. 그 뒤 x ← x·(1 − SSA 출력).
- 학습: 보조 손실 없음(ETT L1, MIT-BIH CE의 기울기만 q를 거쳐 들어온다). `weak_decoder`는 있지만 ETT에서는 호출되지 않고 MIT-BIH에서는 손실 가중치가 0이다.

**parameter:**

| 칸 | N | P | D | head 수 | M | 전체 | Neocortex (embedding + time) | 비중 | query projection |
|---|---|---|---|---|---|---|---|---|---|
| ETTh2 H96 | 24 | 8 | 64 | 8 | 1 | 175,544 | 5,376 | 3.1 % | 4,224 |
| ETTh2 H720 | 24 | 8 | 64 | 8 | 1 | 1,134,008 | 5,376 | 0.47 % | 4,224 |
| ETTm2 H96 | 24 | 8 | 64 | 16 | 2 | 184,560 | 9,856 | 5.3 % | 4,224 |
| ETTm2 H720 | 24 | 8 | 64 | 16 | 2 | 1,143,024 | 9,856 | 0.86 % | 4,224 |
| MIT-BIH | 11 | 32 | 384 | 8 | 2 | 1,230,888 | 314,112 | 25.5 % | 148,224 |

**결과 1 — 층별 발화율 (seed 3개 평균 ± sd):**

| 칸 | embedding | time 1 | time 2 | q | Neocortex 평균 (= 기록 rho_neo) | 기록 rho_hippo |
|---|---|---|---|---|---|---|
| ETTh2 H96 | 0.0081 ± 0.0006 | 0.0208 ± 0.0009 | 없음 | 0.0433 ± 0.0035 | 0.0145 ± 0.0007 | 0.0445 ± 0.0011 |
| ETTh2 H720 | 0.0065 ± 0.0003 | 0.0221 ± 0.0007 | 없음 | 0.0452 ± 0.0054 | 0.0143 ± 0.0002 | 0.0464 ± 0.0036 |
| ETTm2 H96 | 0.0196 ± 0.0044 | 0.0185 ± 0.0028 | 0.0427 ± 0.0063 | 0.0690 ± 0.0083 | 0.0269 ± 0.0041 | 0.0732 ± 0.0030 |
| ETTm2 H720 | 0.0142 ± 0.0030 | 0.0170 ± 0.0046 | 0.0292 ± 0.0068 | 0.0423 ± 0.0073 | 0.0201 ± 0.0047 | 0.0484 ± 0.0031 |
| MIT-BIH | 0.0198 ± 0.0011 | 0.0446 ± 0.0054 | 0.0628 ± 0.0021 | 0.2722 ± 0.0036 | 0.0424 ± 0.0026 | 0.1476 ± 0.0030 |

**결과 2 — 마지막 층의 token 위치별 값 (token 축을 넷으로 나눈 구간 Q1–Q4):**

| 칸 | 발화율 Q1 / Q2 / Q3 / Q4 | 그 token에서 spike가 하나도 없는 row 비율 Q1 / Q2 / Q3 / Q4 | row의 90 % 이상이 침묵하는 token 수 | 한 번도 발화하지 않는 단위 |
|---|---|---|---|---|
| ETTh2 H96 | 0.0068 / 0.0306 / 0.0285 / 0.0172 | 0.952 / 0.810 / 0.782 / 0.803 | 4.7 / 24 | 2.6 % |
| ETTh2 H720 | 0.0054 / 0.0268 / 0.0299 / 0.0262 | 0.961 / 0.818 / 0.751 / 0.732 | 5.3 / 24 | 5.2 % |
| ETTm2 H96 | 0.0008 / 0.0365 / 0.0729 / 0.0604 | 0.988 / 0.704 / 0.430 / 0.370 | 6.0 / 24 | 8.9 % |
| ETTm2 H720 | 0.0008 / 0.0299 / 0.0501 / 0.0359 | 0.989 / 0.817 / 0.715 / 0.757 | 6.7 / 24 | 12.5 % |
| MIT-BIH | 0.0188 / 0.0562 / 0.0866 / 0.1032 | 0.332 / 0.000 / 0.000 / 0.000 | 1.0 / 11 | 23.2 % |

첫 token의 발화율은 15개 run 중 13개에서 정확히 0이고 나머지 2개(MIT-BIH)도 0.00005 이하다. 첫 token에서 발화하려면 입력 전류가 단위 중앙값으로 8.6–10.0이어야 하는데(결과 4), 전류는 BN 뒤 평균 약 0, 표준편차 약 1이다.

**결과 3 — query와 attention 출력:**

Neocortex가 침묵한 token의 query는 고정 벡터 q0 = q_lif(q_bn(0))다(`q_linear`에 bias가 없으므로 모든 row·token에서 같다).

| 칸 | q0 발화율 | q0가 발화하는 단위 | q spike 중 q0에 이미 있는 비율 | 고정 q 항 | Neocortex가 바꾸는 항 | bias 항 | 바꾸는 항의 크기 비중 Q1 / Q2 / Q3 / Q4 (전체) |
|---|---|---|---|---|---|---|---|
| ETTh2 H96 | 0 | 0 % | 0 | 0 | 0.0267 ± 0.0029 | 0.0168 ± 0.0010 | 0.291 / 0.682 / 0.688 / 0.626 (0.612) |
| ETTh2 H720 | 0 | 0 % | 0 | 0 | 0.0275 ± 0.0056 | 0.0224 ± 0.0040 | 0.220 / 0.612 / 0.616 / 0.591 (0.550) |
| ETTm2 H96 | 0 | 0 % | 0 | 0 | 0.0293 ± 0.0044 | 0.2993 ± 0.0080 | 0.002 / 0.076 / 0.137 / 0.126 (0.089) |
| ETTm2 H720 | 0 | 0 % | 0 | 0 | 0.0161 ± 0.0038 | 0.0972 ± 0.0306 | 0.007 / 0.164 / 0.242 / 0.195 (0.159) |
| MIT-BIH | 0.2491 ± 0.0162 | 28.9 % | 0.450 ± 0.048 | 0.1776 ± 0.0147 | 0.1259 ± 0.0187 | 0.3950 ± 0.0366 | 0.112 / 0.212 / 0.204 / 0.184 (0.181) |

세 항은 원소별 절댓값의 평균이다(절댓값 평균은 더해지지 않으므로 비중은 세 평균 사이의 비다). attn_lif 앞의 값이며 최종 출력에 대한 몫이 아니다.

**결과 4 — soma (τ 4 / 8 / 16 / 32, 초기 w = 0.5):**

| 칸 | 마지막 층 평균 w | 평균 abs(w − 0.5), 모든 층 범위 | w 1–99 백분위, 모든 층 범위 | 가지의 soma 입력 몫 %, 마지막 층 | 첫 token 발화에 필요한 전류(중앙값), 모든 층 범위 | 일정 전류로 발화에 필요한 값(중앙값), 모든 층 범위 |
|---|---|---|---|---|---|---|
| ETTh2 H96 | 0.498 / 0.498 / 0.497 / 0.496 | 0.010 | 0.477 .. 0.529 | 37.6 / 29.6 / 20.4 / 12.4 | 8.60–8.63 | 0.50 |
| ETTh2 H720 | 0.498 / 0.495 / 0.492 / 0.491 | 0.015 | 0.459 .. 0.538 | 38.3 / 29.5 / 20.1 / 12.1 | 8.65–8.72 | 0.51 |
| ETTm2 H96 | 0.495 / 0.480 / 0.476 / 0.475 | 0.041–0.050 | 0.385 .. 0.650 | 39.5 / 29.5 / 19.5 / 11.5 | 8.69–9.14 | 0.52–0.54 |
| ETTm2 H720 | 0.493 / 0.488 / 0.486 / 0.485 | 0.021–0.027 | 0.435 .. 0.571 | 38.0 / 29.7 / 20.2 / 12.1 | 8.58–8.82 | 0.50–0.52 |
| MIT-BIH | 0.503 / 0.516 / 0.523 / 0.526 | 0.158–0.183 | 0.050 .. 1.186 | 44.0 / 29.3 / 17.3 / 9.4 | 8.89–10.02 | 0.51–0.59 |

(백분위 범위는 각 층의 seed 평균 백분위 가운데 가장 낮은 값과 가장 높은 값이다.)

가지에 남는 비율 (1 − 1/τ)^d: d = 10이면 0.056 / 0.263 / 0.524 / 0.728, d = 23이면 0.001 / 0.046 / 0.227 / 0.482다.

**경위 — 지표 수정 (commit 전):** 첫 측정은 (q·kᵀ·scale) @ v 전체를 "Neocortex에 의존하는 항"이라고 불렀고, MIT-BIH에서 0.326의 비중을 보였다. 결과를 읽다가 MIT-BIH에서 Neocortex가 침묵한 곳에도 q가 있다는 것을 보고, 이 항에 Neocortex와 무관한 고정 q 몫이 섞여 있다는 것을 알았다. 고정 q 항과 바꾸는 항으로 나누니 MIT-BIH의 바꾸는 항 비중은 0.181이다. ETT는 q0가 0이어서 값이 같다. 점검 c56f를 더했다. 또 평균 w만으로 "soma 가중치가 움직이지 않았다"고 쓰려던 것을 단위별 값으로 확인했더니 MIT-BIH에서는 틀린 말이었다(평균은 0.5 근처지만 단위별로 0.05–1.19). 두 번의 재실행 모두 같은 checkpoint를 읽었고 학습은 없다.

**점검 (실패하면 쓰지 않음):**
- c56a 보고한 test 지표 재현: 15/15 (ETT MSE·MAE ≤ 2e-6, MIT-BIH macro-F1 ≤ 1e-6, n).
- c56b 위 식으로 다시 계산한 spike와 neuron 출력의 불일치: 최대 8.65e-08(한도 1e-4).
- c56c `q_linear` 입력 == Neocortex 마지막 층 출력: 모든 batch에서 정확히 같다.
- c56d attention 분해의 재합성: 최대 차이 0(한도 1e-5).
- c56e 측정 평균 발화율과 기록 `rho_neo`: 최대 차이 4.94e-07(한도 2e-6).
- c56f Neocortex가 침묵한 곳의 q == 손으로 계산한 q0: 1,020만 쌍에서 정확히 같다(한 run에서 가장 적을 때 32,329쌍).

**한계:**
- test split 한 번의 기술 통계다. Neocortex를 빼거나 q를 0으로 바꿨을 때의 결과 변화는 재지 않았다. "크기 비중"은 몫이 아니다.
- population LIF만 쟀다. population f-LIF(α 0.5, soma 초기값 1.0)와 CinC는 재지 않았다(CinC는 사용자 결정 11-04로 주 과제가 아니다).
- 발화 조건의 "필요 전류"는 단위별 식의 값이고, 층 입력이 실제로 그 값에 도달하는 확률을 뜻하지 않는다.

**결론:**
- 코드 설명의 식은 실제 spike를 재현한다.
- ETT에서 Neocortex는 드물게 발화하고, 많은 token에서 query 자체가 0이다. 이때 그 token의 attention 출력은 bias 항만 남는다.
- ETTm2에서는 attention 출력의 크기를 bias 항이 지배한다. 이것이 11-05 표의 "Spikformer식과 차이 없음"의 원인이라고 말할 수는 없다(몫을 재지 않았다).
- 첫 token이 발화할 수 없는 것은 구조에서 나온다(가지가 τ로 천천히 차고, soma가 다시 절반만 받는다). 11-03 memoryless population LIF 대조가 거의 발화하지 않은 것도 같은 식으로 설명된다(1 step뿐이므로 첫 token과 같은 조건이다).

**파일 (git):** `classification/neo_path_probe.py`, `classification/results/flif-v1-neo-path-probe.{md,json}`, 이 항목. 학습이 없으므로 tag는 붙이지 않는다. `exp/nsmt-flif-neo`만 push 한다.

---

## 2026-11-08 22:25 KST — 사전 고정 + 구현: Membrane Shortcut 시험 ([query pop LIF NSMT T=4], 사용자 요청 11-08) — **요청 1(bias 제거)은 이미 적용돼 있었다.** 실행 스크립트가 `--no-bias`를 넘기므로, checkpoint로 확인한 Linear 11–12개가 모두 bias 없음이다. 그래서 바꾼 것이 없다. 요청 2·3은 새 neuron이나 parameter 없이 넣었다. 기존 neuron이 읽는 입력 전류에 앞 단계의 실수 값 흐름(막전위 쪽)을 더하는 형태다. 변형은 3개다: Hippocampus MS, Neocortex MS, 둘 다. 이것을 query pop LIF / f-LIF × (ETT 네 칸 + MIT-BIH) × seed 3으로 돌려 모두 90 run이다. 기존 경로는 비트 단위로 같고, 점검 c57a–f를 통과했고(c57b–f 187개), smoke 18/18이 끝났다

**직전 commit:** `ebac2538e` (Neocortex path 측정, tag 없음).

**사용자 요청 (11-08, 원문):**
1. "SNN은 기본적으로 bias-free 구조를 갖고 있어. 만약 bias=True인 레이어가 있다면 전부 False로 변경해줘. (만약 bias=Ture의 성능이 좋다는 것이 확인되면 그때 다시 복원할 예정)"
2. "현재 전체 모델에 대해서 적용되고 있는 Residual Connection으로 `Membrane Shortcut`으로 변경하여 실험해줘."
3. "Neocortex의 각 레이어들끼리 residual connected되도록 해줘. 즉 자세하게 말하자면 현재는 2개의 MLP layer로 되어있는데 각 레이어의 입력과 출력이 연결되도록(membrane shortcut) 구성하고 실험해줘."

**요청 1 — bias 점검 (학습 없음):**
- query pop LIF seed 42 checkpoint 세 개(ETTh2 H96, ETTm2 H720, MIT-BIH)를 열어 nn.Linear와 Conv를 모두 셌다.
  - Conv는 없다.
  - Linear는 ETTh2 11개, ETTm2·MIT-BIH 12개이고 모두 bias=False다. 대상: 두 embedding, q·k·v, proj, MLP 두 층, Neocortex 층, `weak_decoder`, head.
- 이유: 두 실행 스크립트(`run_ett_dual.sh`, `run_mitbih4.sh`)가 `--no-bias`를 넘긴다. 이 값이 모든 Linear의 `lif_bias`와 forecast head의 `bias`로 들어간다. `--bias`를 주지 않아도 기본값이 None이라 bias가 생기지 않는다.
- 남은 덧셈 항은 아래 둘이다. 둘 다 Linear의 bias가 아니므로 바꾸지 않았다.
  - BN의 shift β: 모든 Linear 뒤에 있다(Spikformer 계열의 표준 구성).
  - attention의 relative position bias 표: (2N − 1) × heads.
- 그래서 bias=True와 비교하는 run은 없다.

**정의 — Membrane Shortcut (MS):**
- MS-ResNet(Hu et al.)과 Spike-driven Transformer(Yao et al., NeurIPS 2023)의 구성이다.
  - 블록 사이로 실수 값 흐름 u를 넘긴다. 블록 출력(BN 뒤, spike 함수 앞)을 u에 더한다. neuron은 u를 읽어 발화한다.
  - 그래서 모든 Linear는 계속 0/1 spike를 읽는다.
- **지금 Hippocampus 블록 (IAND):**
  - U0 = BN(W_emb x), s0 = LIF_emb(U0)
  - x1 = s0 · (1 − LIF_proj(BN(W_proj a))). a는 attention 출력이다(q는 Neocortex, k·v는 s0에서 나온다).
  - x2 = x1 · (1 − LIF_fc2(BN(W_fc2 h))), h = LIF_fc1(BN(W_fc1 x1))
  - head는 x2를 읽는다. IAND 출력은 언제나 s0의 부분집합이다.
- **msh = Hippocampus MS** (`--res_mode ms`):
  - u0 = U0, s0 = LIF_emb(u0)
  - u1 = u0 + BN(W_proj a), s1 = LIF_proj(u1)
  - u2 = u1 + BN(W_fc2 h), h = LIF_fc1(BN(W_fc1 s1)), s2 = LIF_fc2(u2)
  - head는 s2를 읽는다.
  - Spike-driven Transformer의 "블록 앞 neuron"과 같은 계산이다. 블록 시작 neuron이 앞 블록 끝 neuron이고, 마지막 neuron이 head 앞 neuron이다.
- **msn = Neocortex MS** (`--neo_res ms`):
  - 지금: s0 = n0(U0), s_i = n_i(BN_i(W_i s_{i−1})), i = 1..L. L은 ETTh2 1개, ETTm2·MIT-BIH 2개다.
  - MS: u0 = U0, s0 = n0(u0); u_i = u_{i−1} + BN_i(W_i s_{i−1}), s_i = n_i(u_i).
  - 각 층 neuron의 입력 전류에 앞 층 neuron의 입력 전류를 더한다. 요청 3의 "각 레이어의 입력과 출력이 연결"을 막전위 쪽에서 구현한 것이다.
  - 지름길 수는 ETTh2 1개(embedding → 층 1), ETTm2·MIT-BIH 2개다. embedding 자신은 입력 크기(P)가 D와 달라 지름길이 없다.
  - population LIF에서는 흐름이 가지 4개가 받는 입력 전류 I에 들어간다(v_k ← v_k + (I − v_k)/τ_k). MS-ResNet과 SDT도 같은 자리, 즉 spike 함수 앞의 실수 값에 더한다.
- **mshn:** msh와 msn을 함께 켠다.
- 지름길 덧셈은 실수 덧셈이고, syops는 이것을 세지 않는다. 기존 IAND의 곱도 세지 않았다. 요약에서 0.9 pJ로 따로 적는다.
  - 행마다 Hippocampus 2·T_h·N·D, Neocortex L·N·D번이다.
  - ETT 창 하나(7행): msh 86,016번 = 0.077 µJ. msn은 ETTh2 0.010 µJ, ETTm2 0.019 µJ다.
  - MIT-BIH beat 하나: msh 0.030 µJ, msn 0.008 µJ.

**범위 (내가 정함):**
- 모델은 query pop LIF(요청 대상)와 query pop f-LIF다.
  - population LIF·f-LIF를 항상 함께 넣는 원칙(10-21)에 따른다.
  - 결론은 두 neuron을 함께 본다(H2·H6과 같은 규칙). 대기열은 pop LIF를 먼저 돌린다.
- 변형은 msh, msn, mshn 3개다. 요청 2와 3을 따로 또 함께 보려고 2×2로 짰다. 기준선은 기존 run이다.
- 과제는 ETT 네 칸(ETTh2·ETTm2 × H96·H720, 결정 12)과 MIT-BIH다. CinC는 넣지 않는다(11-04 결정: 주 결과가 아님).
- seed는 42 / 7 / 2026이다. 하이퍼파라미터는 기준선과 같다(탐색 없음). 그래서 validation 선택도 없다.
  - ETT: `run_ett_dual.sh` 설정, patience 10, validation 최고 weight를 시험한다.
  - MIT-BIH: `run_mitbih4.sh` 기본값(학습 파일 전체, 30 epoch, lr 0.01, 마지막 epoch를 시험).
- run 수: 3 변형 × 2 neuron × (ETT 12 + MIT-BIH 3) = 90.

**코드 (기본값이면 기존과 같음):**
- `classification/layers.py`: `SpikLinearLayer.forward_ms(x, u)`, `MLP.forward(x, ms_u=None)`, `SSA_rel_scl.forward(..., ms_u=None)`.
- `classification/model.py`:
  - `Embedding.forward(..., return_pre=False)`: neuron 입력 전류(BN 출력)도 돌려준다.
  - `Block.forward(..., u=None)`: hippo_ssa·hippo_xattn 분기에서만 쓸 수 있다.
  - `NeoLayer.forward_ms`, `TemporalBlock.forward(..., u0=None)`.
  - `myModel`: `res_mode`·`neo_res` 인자와 검증을 넣었다. 지원하지 않는 조합에서는 멈춘다(roll, neuron_all, 양방향·stream·memoryless·shuffle Neocortex, spikingjelly Neocortex).
  - `myModel.hippo_blocks()`: forward와 forecaster가 함께 쓴다. `neo_forward`에 MS 경로를 넣었다.
- `classification/forecast_wrap.py`: `step_features`가 `hippo_blocks()`를 쓴다. energy 재계산(`energy_recount_ett.py`)도 이 함수를 쓴다.
- `classification/config.py`: `--res_mode {iand, ms}`, `--neo_res {none, ms}`를 넣었다. 폴더 접미사는 `_resms`, `_nresms`다. `classification/load_model.py`는 두 인자를 전달한다.
- 실행 스크립트: `run_ett_dual.sh`, `run_mitbih4.sh`에 조건 `nsmt4q_pop_<lif|flif>_<msh|msn|mshn>`을 넣었다. 수정 전에 돌고 있는 작업이 없음을 확인했다.
- 새 파일:
  - `classification/fw_identity_ms.py` (c57a)
  - `classification/check_ms.py` (c57b–f)
  - `classification/scripts/make_queue_ms.sh` (대기열 → `scripts/queues/ms-20261108.txt`, git 제외)
  - `classification/summarize_ms.py` (판정표)

**점검 (fail-closed):**
- **c57a 기존 경로 비트 동일:** 고치기 전에 28개 항목을 저장했다. 같은 코드로 다시 돌려 결정적임을 확인했고, 고친 뒤 28개 모두 같았다.
  - MIT-BIH 크기 query pop LIF / f-LIF 새 model: state_dict, 학습 모드 logit, 모든 기울기
  - MIT-BIH query checkpoint의 시험 logit
  - ETTh2 H96·H720, ETTm2 H96 query forecaster: state_dict, 학습 출력, 기울기, checkpoint 시험 출력, `step_features`
  - ETTh2 H96 Spikformer식과 Neo-mixer(`mixall_pop_lif_bidir`) forecaster: 같은 Embedding·SpikLinearLayer·MLP를 쓰므로 넣었다.
- **c57b 새 parameter 없음:** 세 변형 × 두 neuron × 세 크기(MIT-BIH, ETTm2 H96, ETTh2 H96)에서 state_dict 항목(73 / 73 / 64개), 모양, 같은 seed의 초기값이 기준선과 같다.
- **c57c Hippocampus 연결:** 새 model 학습 모드와, 기준선 checkpoint를 넣은 시험 모드에서 본다(세 크기).
  - proj neuron 입력 = U0 + BN_proj 출력, fc2 neuron 입력 = 그것 + BN_fc2 출력이다. 최대 차이 0이다.
  - forecaster의 `step_features` = fc2 spike다.
  - Hippocampus Linear 6개의 입력이 모두 0/1이다.
  - IAND 경로에서는 각 neuron 입력이 자기 BN 출력이다.
- **c57d Neocortex 연결:**
  - 층 i neuron 입력 = U0 + Σ_{j≤i} BN_j 출력이다. 최대 차이 0이다.
  - spike는 0/1이다.
  - query Linear의 입력 = 마지막 Neocortex 층 spike다(T_h step마다 복사).
- **c57e:** 흐름이 0이면 `forward_ms`가 기존 forward와 같은 spike를 낸다(SpikLinearLayer, pop LIF NeoLayer).
- **c57f:**
  - 기울기가 기준선과 같은 35개 parameter에 가고, 모두 유한하다.
  - 변형이 실제로 작동한다: 기준선의 학습 weight를 넣으면 출력이 기준선과 다르다.
  - 마지막 Neocortex 층 spike 수(msn·mshn, 같은 weight): ETTh2 H96 281 → 563, ETTm2 H96 679 → 2,581, MIT-BIH 7,719 → 12,430. msh에서는 Neocortex가 그대로다.
  - **점검에서 잡은 것:** 첫 c57f는 새로 만든 model로 "출력이 다르다"를 봤고, msn에서 실패했다. 새 Neocortex는 spike를 하나도 내지 않아 query가 같아지기 때문이다(11-04 c55c와 같은 이유). 그래서 학습된 기준선 weight를 넣는 비교로 바꿨다. 점검을 느슨하게 한 것이 아니라, spike가 나는 model로 비교 대상을 바꾼 것이다.
- **smoke** (1 epoch, seed 42; ETTh2 H96·ETTm2 H96·MIT-BIH × 6조건 = 18 run; RESULT 18, SKIP 0):
  - `logargs.txt`를 기준선 run과 비교했다. 다른 것은 `res_mode`·`neo_res`·epoch 수뿐이다. 그 밖의 새 줄은 기준선 뒤에 생긴 인자들의 기본값이다.
  - parameter는 기준선과 같다(175,544 / 184,560 / 1,230,888). `n_spiking_layers`도 기준선과 같다(ETTh2 10, ETTm2 11).
  - syops는 Hippocampus·Neocortex의 Linear를 모두 덧셈(AC)으로 센다. 곱셈(MAC)은 기준선처럼 입력 embedding과 head뿐이다.
  - `energy_recount_ett.py`가 smoke 12 run에서 MSE를 정확히 재현했고, 점검을 모두 통과했다.
    - head 입력 발화율: msh·mshn 0.110–0.122, msn 0.067–0.070.
  - run당 시간(1 epoch): ETTh2 31–39초, ETTm2 93–104초, MIT-BIH 33–35초.
- `summarize_ms.py`가 기준선 수치를 재현한다: MIT-BIH 92.17 / 92.02, ETTh2 H96 MSE 0.291209 / 0.289049, parameter 175,544 / 1,230,888.

**기준선 (이미 있는 run, 같은 실행 스크립트·설정, c57a로 기존 경로가 같음을 확인):**
- ETT: `forecasting/results/flif-v1-ett-query`(ETTh2, 10-30), `flif-v1-ett-query-m2`(ETTm2, 11-03). energy는 각자의 `energy_recount.csv`를 쓴다.
- MIT-BIH: `classification/results/flif-v1-mitbih-query`(11-01, lr 0.01, `val=0`).
- 보고 전용 Spikformer식: `flif-v1-gen-ett`, `flif-v1-gen-mitbih`.

**판정 (사전 고정; 값이 빠지거나 중복되거나 유한하지 않으면 멈춤):**
- 비교 (neuron마다):
  - **M1** msh − 기준선 (요청 2)
  - **M2** msn − 기준선 (요청 3 단독)
  - **M3** mshn − msh (요청 2 위에 요청 3)
  - 보고 전용: mshn − 기준선
- **ETT:** r = A / B − 1 (test MSE). 4칸 × 3 seed = 12쌍이다.
  - 좋음: 평균 ≤ −1 %이고 8/12 낮음
  - 나쁨: 그 거울
  - 칸별 판정(±1 %, 2/3 seed)을 함께 적는다.
- **MIT-BIH:** Δ = A − B의 test macro-F1(%p).
  - 좋음: 평균 ≥ +0.5 %p이고 2/3 seed 양수
  - 나쁨: 그 거울
- **결론**(비교·과제마다): 두 neuron 모두 좋으면 "좋음", 한 neuron만이면 "neuron에 따라 다름(약함)", 둘 다 나쁘면 "나쁨", 나머지는 "차이 없음"이다.
- **보고 전용:** MAE, validation L1, 발화율 rho_neo·rho_hippo, energy(ETT는 head 재계산 기준, MIT-BIH는 기록값)와 지름길 덧셈, parameter, 각 model과 Spikformer식의 비교.

**읽는 법 (미리 적음):**

| 결과 | 뜻 | 다음 후보 |
|---|---|---|
| M1 좋음 | Hippocampus를 MS로 바꾸면 이득이 있다 | MS를 새 기본값으로 둘지 사용자 결정, Spikformer식과 다시 비교 |
| M1 차이 없음 | 블록 1개인 Hippocampus에서는 IAND와 MS가 같은 수준이다 | 블록을 늘릴 때 다시 본다 |
| M1 나쁨 | 이 형태의 MS는 쓰지 않는다 | — |
| M2 좋음 | Neocortex 층 사이 지름길이 query를 개선한다 | M3로 M1 위에서도 유지되는지 본다 |
| M2 차이 없음 | 지름길로 발화는 늘지만 정확도는 그대로다 | — |
| M3 | M1 위에서 Neocortex 지름길이 더하는 몫 | — |

**사전 예상:**
- 정확도: M1·M2·M3 모두 두 과제에서 차이 없음(ETT |R| < 1 %, MIT-BIH |Δ| < 0.5 %p).
  - Hippocampus는 블록이 1개라, 깊은 망에서 기울기를 전하는 MS의 이점이 거의 없다.
  - Neocortex 지름길은 발화를 늘린다. 그러나 11-08 측정에서 ETT의 앞쪽 token은 구조상 발화하지 못했다(첫 token에 전류 8.6 이상 필요). 흐름의 크기가 √2–√3배가 되어도 이 조건은 남는다.
- 발화율:
  - msn·mshn의 rho_neo는 기준선보다 높다(ETT 네 칸 평균 모두, MIT-BIH 3/3 seed). 같은 weight에서 Neocortex spike가 2–4배였다(c57f).
  - msh의 rho_hippo는 기준선보다 높다(ETT 네 칸 평균, MIT-BIH 3/3 seed). proj·fc2 neuron이 embedding 전류까지 더한 흐름을 읽기 때문이다. 이 예상은 근거가 약하다.
- energy(head 재계산 기준): msh·mshn은 기준선보다 높다. smoke에서 head 입력 발화율이 0.11–0.12로 기준선(0.06–0.08)보다 높았다.

**실행:**
- NSMT/에서 tmux `flif_ms`로 `bash scripts/gpu_pool2.sh nsmt_flif_v1/classification/scripts/queues/ms-20261108.txt 0,1,2,3`을 띄운다.
- 순서: pop LIF(ETTm2 H720 → ETTm2 H96 → MIT-BIH → ETTh2), 이어서 pop f-LIF를 같은 순서로 돌린다.
- 결과 줄: `forecasting/results/flif-v1-ett-ms/raw.txt`, `classification/results/flif-v1-mitbih-ms/raw.txt`.
- 끝나면 `energy_recount_ett.py --suite flif-v1-ett-ms`와 `summarize_ms.py`를 돌린다.
- GPU는 다른 대화와 나눠 쓴다. run 시간만 적고 끝나는 시각은 어림하지 않는다.

**한계:**
- 기준선은 다른 날 학습됐다. GPU 연산은 비트 단위로 재현되지 않으므로 짝은 seed로만 맞춘다.
- Hippocampus 블록 1개, Neocortex 층 1–2개로 얕다. 깊은 망에서 MS가 주는 일반적 이점은 시험하지 못한다.
- MS 형태는 하나만 본다(기존 neuron 그대로, 입력 전류에 더함).
- lr 등은 기준선 값 그대로다. MS가 다른 값을 원할 수도 있다.
- seed 3개, query population 두 모델만 본다. 탐색 수준의 결과다.

**commit:** 이 항목과 위 코드·스크립트·점검 스크립트를 commit 하고 `exp/nsmt-flif-neo`만 push 한 뒤 pool을 시작한다.

---

## 2026-11-09 01:37 KST — 결과: Membrane Shortcut 시험 (90 run) — 세 비교 어디에서도 개선이 없다. ETT는 M1·M2·M3 모두 "차이 없음"이고, neuron별 평균 R이 +0.17 ~ +0.77 %로 모두 기준선보다 조금 나쁜 쪽이다. MIT-BIH에서 M1(Hippocampus MS)은 pop LIF가 "나쁨"(−0.56 %p, seed 0/3 양수)이고 pop f-LIF는 차이 없음(−0.10 %p)이라, 결론은 "neuron에 따라 다름(약함)"이다. M2·M3는 MIT-BIH에서도 차이 없음이다. Neocortex MS는 Neocortex 발화를 늘리지만(ETTm2에서 약 2배) 정확도는 그대로다. validation L1도 MS 변형을 고르지 않는다. 기본 경로(IAND, Neocortex 지름길 없음)를 유지한다

**사전 고정:** 2026-11-08 22:25 항목, commit `16052238e`. 규칙·예상·읽는 법은 그 항목을 그대로 적용했다(바꾼 것 없음).

**목적:** 사용자 요청 11-08의 2(Hippocampus residual을 Membrane Shortcut으로)와 3(Neocortex 층 사이 membrane shortcut)을 [query pop LIF NSMT T=4]와 pop f-LIF 짝에서 시험한다. 요청 1(bias 제거)은 이미 적용돼 있어 run이 없다(앞 항목).

**branch / base:** `exp/nsmt-flif-neo`, 학습 코드 = `16052238e`(90 run 모두 RESULT의 `sha=16052238e`). 이 항목 이후 코드 변경 없음.

**환경:** `/home/yschoi/.conda/envs/snn_recall/bin/python`, `LD_LIBRARY_PATH=/home/yschoi/.conda/envs/snn_recall/lib`, GPU 0–3(A6000), GPU 하나에 run 하나.

**실행:**
- NSMT/에서 tmux `flif_ms`: `bash scripts/gpu_pool2.sh nsmt_flif_v1/classification/scripts/queues/ms-20261108.txt 0,1,2,3 2>&1 | tee -a nsmt_flif_v1/forecasting/results/flif-v1-ett-ms-pool.log`
  - 대기열은 `classification/scripts/make_queue_ms.sh`가 만든다(git 제외).
  - 11-08 22:27:28 시작, 11-09 01:29:30 마지막 run 끝.
- 90/90 DONE, SKIP 0. RESULT는 ETT 72, MIT-BIH 18이다.
- run당 시간:

  | 과제 | 시간 (초) |
  |---|---|
  | ETTh2 H96 | 163–208 |
  | ETTh2 H720 | 167–254 |
  | ETTm2 H96 | 619–1,179 |
  | ETTm2 H720 | 620–718 |
  | MIT-BIH | 479–553 |

- pool 기록:
  - 원본은 `forecasting/results/flif-v1-ett-ms-pool.log`이다(`*.log`라 git 제외, 로컬에 둔다).
  - 같은 내용을 두 suite의 `pool_runs.txt`로 복사했다.
- energy: `cd nsmt_flif_v1/classification && python energy_recount_ett.py --suite flif-v1-ett-ms`
  - 72 run, "all checks passed".
  - 다시 계산한 test MSE가 72/72 기록값과 같다.
  - step별 head 입력이 0/1이다.
- 요약: `python summarize_ms.py` → `classification/results/flif-v1-ms-summary.md`
- 중간 확인: pool 도중(11-08 23:41) 사용자 브리핑을 위해 끝난 25 run을 임시 스크립트(scratchpad, commit 안 함)로 읽어 보고했다. 규칙·코드·대기열은 바꾸지 않았다. 판정은 `summarize_ms.py`의 출력만 쓴다.

**판정 전 점검 (fail-closed, 모두 통과):**
- 키:
  - ETT 72개 = 2 neuron × 3 변형 × 4칸 × 3 seed
  - MIT-BIH 18개 = 2 × 3 × 3
  - 빠짐과 중복이 없다.
- 값:
  - mse·mae·val_loss_best·f1·rho·energy가 모두 유한하다.
  - sha는 90/90 `16052238e`이다.
  - MIT-BIH는 18/18 `epochs_run=30`, `lr=0.01`, `aux=0`이다.
- `logargs.txt` 90개가 모두 조건과 같다:
  - msh: `res_mode ms`, `neo_res none`
  - msn: `iand`, `ms`
  - mshn: `ms`, `ms`
- parameter는 칸마다 기준선과 같다. MS는 parameter를 더하지 않는다.

  | 칸 | parameter |
  |---|---|
  | ETTh2 H96 | 175,544 |
  | ETTh2 H720 | 1,134,008 |
  | ETTm2 H96 | 184,560 |
  | ETTm2 H720 | 1,143,024 |
  | MIT-BIH | 1,230,888 |

- `n_spiking_layers`는 ETTh2 10, ETTm2 11로 기준선과 같다.

**결과 — ETT (test MSE, best-validation weight; r = A / B − 1, %; 칸 판정은 ±1 %·2/3 seed)**

| 비교 | neuron | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | R | A가 낮은 쌍 | 판정 | energy A/B |
|---|---|---|---|---|---|---|---|---|---|
| M1 msh − 기준선 | pop LIF | +0.26 | +0.92 | −0.08 | −0.42 | +0.17 | 8/12 | 차이 없음 | 1.04 |
| M1 msh − 기준선 | pop f-LIF | +1.92 (칸: 나쁨) | +1.34 (칸: 나쁨) | −0.38 | +0.18 | +0.77 | 4/12 | 차이 없음 | 1.03 |
| M2 msn − 기준선 | pop LIF | +0.66 | +0.52 | +0.89 | +0.20 | +0.57 | 2/12 | 차이 없음 | 1.01 |
| M2 msn − 기준선 | pop f-LIF | +0.48 | +0.74 | +0.96 | +0.41 | +0.65 | 2/12 | 차이 없음 | 1.01 |
| M3 mshn − msh | pop LIF | −0.08 | +1.11 | +0.91 | +0.51 | +0.61 | 4/12 | 차이 없음 | 1.01 |
| M3 mshn − msh | pop f-LIF | +0.50 | −0.21 | +1.35 (칸: 나쁨) | +0.23 | +0.47 | 4/12 | 차이 없음 | 1.01 |
| 보고 전용 mshn − 기준선 | pop LIF | +0.16 | +2.02 (칸: 나쁨) | +0.83 | +0.09 | +0.78 | 4/12 | 차이 없음 | 1.04 |
| 보고 전용 mshn − 기준선 | pop f-LIF | +2.43 (칸: 나쁨) | +1.12 (칸: 나쁨) | +0.97 | +0.41 | +1.23 | 2/12 | 나쁨 (보고 전용) | 1.04 |

- test MSE 평균 ± sd(seed 3개)는 요약 파일에 있다. 예: ETTh2 H96 pop LIF 기준선 0.2912 ± 0.0045, msh 0.2919 ± 0.0027, msn 0.2931 ± 0.0045, mshn 0.2916 ± 0.0023.
- MAE도 같은 방향이다(요약 파일).
- 네 칸 평균 validation L1(선택 기준)은 MS 변형이 모두 기준선 이상이다. validation으로 골라도 기준선이 남는다.

  | neuron | 기준선 | msh | msn | mshn |
  |---|---|---|---|---|
  | pop LIF | 0.3618 | 0.3632 | 0.3624 | 0.3631 |
  | pop f-LIF | 0.3616 | 0.3628 | 0.3618 | 0.3629 |

**결과 — MIT-BIH (test macro-F1 %, 마지막 epoch weight, lr 0.01; Δ = A − B, %p)**

| 비교 | neuron | seed 42 / 7 / 2026 | 평균 Δ | 양수 seed | 판정 | energy A/B |
|---|---|---|---|---|---|---|
| M1 msh − 기준선 | pop LIF | −0.40 / −0.46 / −0.83 | −0.56 | 0/3 | 나쁨 | 0.80 |
| M1 msh − 기준선 | pop f-LIF | −0.33 / +0.05 / −0.01 | −0.10 | 1/3 | 차이 없음 | 0.82 |
| M2 msn − 기준선 | pop LIF | −0.09 / +0.20 / −0.16 | −0.02 | 1/3 | 차이 없음 | 1.02 |
| M2 msn − 기준선 | pop f-LIF | −0.00 / +0.17 / +0.58 | +0.25 | 2/3 | 차이 없음 | 1.03 |
| M3 mshn − msh | pop LIF | +0.40 / +0.53 / +0.15 | +0.36 | 3/3 | 차이 없음 | 1.05 |
| M3 mshn − msh | pop f-LIF | +0.41 / −0.42 / −0.17 | −0.06 | 1/3 | 차이 없음 | 1.04 |
| 보고 전용 mshn − 기준선 | pop LIF | −0.00 / +0.07 / −0.68 | −0.20 | 1/3 | 차이 없음 | 0.84 |
| 보고 전용 mshn − 기준선 | pop f-LIF | +0.07 / −0.37 / −0.18 | −0.16 | 1/3 | 차이 없음 | 0.86 |

평균 F1(%)과 정확도:

| 변형 | pop LIF F1 | pop f-LIF F1 | 정확도 (pop LIF / pop f-LIF) |
|---|---|---|---|
| 기준선 | 92.17 | 92.02 | 98.57 / 98.54 |
| msh | 91.61 | 91.92 | 98.43 / 98.50 |
| msn | 92.16 | 92.27 | 98.56 / 98.57 |
| mshn | 91.97 | 91.86 | 98.45 / 98.47 |

pop LIF msh에서 가장 많이 떨어진 class는 S(86.2 → 84.7)다.

**결론 (사전 고정 규칙):**

| 비교 | 과제 | pop LIF | pop f-LIF | 결론 |
|---|---|---|---|---|
| M1 msh − 기준선 (요청 2) | ETT | 차이 없음 | 차이 없음 | 차이 없음 |
| M1 msh − 기준선 (요청 2) | MIT-BIH | 나쁨 | 차이 없음 | neuron에 따라 다름 (약함) |
| M2 msn − 기준선 (요청 3 단독) | ETT | 차이 없음 | 차이 없음 | 차이 없음 |
| M2 msn − 기준선 (요청 3 단독) | MIT-BIH | 차이 없음 | 차이 없음 | 차이 없음 |
| M3 mshn − msh (요청 2 위에 요청 3) | ETT | 차이 없음 | 차이 없음 | 차이 없음 |
| M3 mshn − msh (요청 2 위에 요청 3) | MIT-BIH | 차이 없음 | 차이 없음 | 차이 없음 |

"좋음"은 어디에도 없다.

**보고 전용 — 발화율(spike를 내는 비율)과 energy:**

ETT 네 칸 평균 발화율과 energy(µJ, head를 step별 spike 덧셈으로 다시 센 값):

| neuron | 변형 | rho_neo | rho_hippo | energy | MS 덧셈 (별도) |
|---|---|---|---|---|---|
| pop LIF | 기준선 | 0.0190 | 0.0531 | 12.94 | – |
| pop LIF | msh | 0.0219 | 0.0635 | 13.41 | 0.077 |
| pop LIF | msn | 0.0328 | 0.0574 | 13.04 | 0.015 |
| pop LIF | mshn | 0.0363 | 0.0652 | 13.54 | 0.092 |
| pop f-LIF | 기준선 | 0.0196 | 0.0541 | 15.74 | – |
| pop f-LIF | msh | 0.0202 | 0.0619 | 16.15 | 0.077 |
| pop f-LIF | msn | 0.0371 | 0.0581 | 15.86 | 0.015 |
| pop f-LIF | mshn | 0.0402 | 0.0663 | 16.35 | 0.092 |

- Neocortex 발화 증가는 ETTm2에서 크다(약 2배).
  - pop LIF: H96 0.027 → 0.054, H720 0.020 → 0.042
  - pop f-LIF: 0.023 → 0.058, 0.025 → 0.050
  - ETTh2(Neocortex 층 1개)는 0.014–0.016 → 0.017–0.022로 작다.
- head 입력 발화율(energy 재계산의 `rate`, 12 run 평균):
  - 기준선 0.069 / 0.068, msh 0.107 / 0.104, mshn 0.109 / 0.106, msn 0.069 / 0.069
  - msh·mshn의 energy가 높은 것은 이 차이 때문이다.
  - ETTm2 H96은 예외다. msh·mshn에서 rho_hippo가 기준선보다 낮거나 같고(pop LIF 0.067 / 0.069 vs 0.073, pop f-LIF 0.063 / 0.071 vs 0.071), energy도 같거나 낮다(13.23 → 12.96 / 13.15, 16.53 → 16.22 / 16.50).

MIT-BIH 발화율과 energy(seed 평균, µJ, 기록값):

| neuron | 변형 | rho_neo | rho_hippo | energy | 그중 synapse | MS 덧셈 (별도) |
|---|---|---|---|---|---|---|
| pop LIF | 기준선 | 0.0424 | 0.1476 | 11.10 | 8.47 | – |
| pop LIF | msh | 0.0462 | 0.0990 | 8.83 | 6.27 | 0.030 |
| pop LIF | msn | 0.0587 | 0.1506 | 11.37 | 8.74 | 0.008 |
| pop LIF | mshn | 0.0700 | 0.1057 | 9.28 | 6.71 | 0.038 |
| pop f-LIF | 기준선 | 0.0623 | 0.1398 | 12.26 | 8.64 | – |
| pop f-LIF | msh | 0.0628 | 0.0992 | 10.09 | 6.52 | 0.030 |
| pop f-LIF | msn | 0.0757 | 0.1476 | 12.57 | 8.94 | 0.008 |
| pop f-LIF | mshn | 0.0828 | 0.1036 | 10.51 | 6.93 | 0.038 |

- MIT-BIH에서 Hippocampus MS는 Hippocampus 발화를 약 1/3 줄인다(seed 6/6 모두 감소). 그래서 energy가 18–20 % 내려간다.
  - 같은 변화에서 pop LIF는 F1을 0.56 %p 잃고, pop f-LIF는 0.10 %p 잃는다.
  - 어느 neuron의 발화가 줄었는지(per-layer 기록 `model+info+per+layer.txt`)는 아직 보지 않았다.
- MS 덧셈(0.9 pJ로 따로 센 값)은 위 energy에 들어 있지 않다. 크기가 0.008–0.092 µJ라 비율을 바꾸지 않는다.

**보고 전용 — Spikformer식(`flif-v1-gen-ett`, `flif-v1-gen-mitbih`) 대비:**

| model | ETT R | A가 낮은 쌍 | ETT 판정 | ETT energy 비 | MIT-BIH Δ | MIT-BIH 판정 |
|---|---|---|---|---|---|---|
| pop LIF 기준선 | −0.68 % | 9/12 | 차이 없음 | 1.24 | −0.05 %p | 차이 없음 |
| pop LIF msh | −0.53 % | 10/12 | 차이 없음 | 1.28 | −0.61 %p | 나쁨 |
| pop LIF msn | −0.12 % | 6/12 | 차이 없음 | 1.25 | −0.07 %p | 차이 없음 |
| pop LIF mshn | +0.08 % | 7/12 | 차이 없음 | 1.29 | −0.25 %p | 차이 없음 |
| pop f-LIF 기준선 | −0.85 % | 9/12 | 차이 없음 | 1.50 | −0.20 %p | 차이 없음 |
| pop f-LIF msh | −0.11 % | 9/12 | 차이 없음 | 1.54 | −0.30 %p | 차이 없음 |
| pop f-LIF msn | −0.21 % | 6/12 | 차이 없음 | 1.51 | +0.04 %p | 차이 없음 |
| pop f-LIF mshn | +0.36 % | 6/12 | 차이 없음 | 1.56 | −0.36 %p | 차이 없음 |

Spikformer식보다 "좋음"이 된 model은 없다.

**사전 예상 대조:**

| 예상 | 결과 | 맞음 / 틀림 |
|---|---|---|
| 정확도: M1·M2·M3 모두 두 과제에서 차이 없음(ETT \|R\| < 1 %, MIT-BIH \|Δ\| < 0.5 %p) | ETT: neuron별 R 6개가 모두 \|R\| < 1 %이고 결론도 모두 차이 없음. MIT-BIH: M1 pop LIF가 −0.56 %p로 범위를 벗어났다. 나머지 5개는 \|Δ\| < 0.5 %p | 비교 × 과제 6칸 중 5칸 맞음. **M1 MIT-BIH 틀림** |
| msn·mshn의 rho_neo가 기준선보다 높다(ETT 네 칸 모두, MIT-BIH 3/3 seed) | ETT 16/16(2 neuron × 2 변형 × 4칸), MIT-BIH 12/12 seed | 맞음 |
| msh의 rho_hippo가 기준선보다 높다(ETT 네 칸 평균, MIT-BIH 3/3 seed; 근거 약함) | ETT 네 칸 평균은 두 neuron 모두 높다(ETTm2 H96만 낮음). MIT-BIH는 0/3 · 0/3으로 반대 방향, 약 −33 % / −29 % | ETT 맞음. **MIT-BIH 틀림** |
| msh·mshn의 energy가 높다(head 재계산 기준) | ETT 네 칸 평균 1.03–1.04배(ETTm2 H96은 같거나 낮음) | 맞음 |

- energy 예상은 ETT의 head 재계산만 말했다. MIT-BIH 기록값(0.80–0.86배)은 예상 범위 밖이지만, 예상의 근거와는 반대 방향이다.
- head 입력 발화율은 smoke(0.11–0.12 vs 0.06–0.08)와 본 실행(0.104–0.109 vs 0.068–0.069)이 같은 쪽이다.

**읽는 법 적용 (미리 적은 표):**
- **M1:**
  - ETT "차이 없음"이다. 블록 1개인 Hippocampus에서는 IAND와 MS가 같은 수준이다. 미리 적은 다음 후보는 "블록을 늘릴 때 다시 본다"이다.
  - MIT-BIH는 "neuron에 따라 다름(약함)"이다. 미리 적은 표에 이 칸은 없었다.
  - 이 model에서 MS는 이득이 없고 한 neuron에서는 손해다. 그래서 기본값으로 두지 않는다.
- **M2 "차이 없음":** "지름길로 발화는 늘지만 정확도는 그대로다." 측정(rho_neo 증가, MSE·F1 그대로)과 맞다.
- **M3 "차이 없음":** MS Hippocampus 위에서 Neocortex 지름길이 더하는 몫이 없다.
- **결정:** 기본 경로(IAND Hippocampus, Neocortex 지름길 없음)를 유지한다. `--res_mode ms`·`--neo_res ms`는 선택지로 남긴다. 기본값이면 기존과 비트 단위로 같다(c57a).
- **bias:** 바꾼 것이 없다. 요청 1의 "bias=True가 좋으면 복원"은 비교할 bias가 없어 run이 없다.

**한계:**
- 기준선은 다른 날 학습했다. GPU 연산은 비트 단위로 재현되지 않으므로 짝은 seed로만 맞춘다.
- Hippocampus 블록 1개, Neocortex 층 1–2개로 얕다. 깊은 망에서 MS가 주는 일반적 이점은 시험하지 못했다.
- MS 형태는 하나다(기존 neuron이 실수 흐름을 읽는 SDT식). spike끼리 더하는 SEW식 등은 보지 않았다.
- lr 등 하이퍼파라미터는 기준선 값 그대로다. MS가 다른 값을 원할 수 있다.
- MIT-BIH msh의 발화 감소가 어느 neuron에서 생겼는지, 왜 pop LIF만 F1을 잃는지는 재지 않았다.
- seed 3개, query population 두 model만 봤다. 탐색 수준이다.

**not run:**
- bias=True 비교
- MS 전용 lr 탐색
- Hippocampus 블록 2개 이상
- CinC (11-04 결정: 주 결과가 아님)
- 원 논문 학습 방식(patience 2, 마지막 weight)

**결과 파일 (Git):**
- `nsmt_flif_v1/forecasting/results/flif-v1-ett-ms/{raw.txt, pool_runs.txt, energy_recount.csv}`
- `nsmt_flif_v1/classification/results/flif-v1-mitbih-ms/{raw.txt, pool_runs.txt}`
- `nsmt_flif_v1/classification/results/flif-v1-ms-summary.md`

**로컬에만 둔 것:**
- `nsmt_flif_v1/forecasting/log/flif-v1-ett-ms/`, `nsmt_flif_v1/classification/log/flif-v1-mitbih-ms/`: checkpoint, TensorBoard, `logargs.txt`, `best_log_0.csv`, `final+result.csv`, `model+info+per+layer.txt`, `neuron_energy.csv`. 이전 묶음과 같은 처리다.
- pool 원본 `forecasting/results/flif-v1-ett-ms-pool.log`

**다음 (사용자 결정):**
- 미리 적은 다음 후보는 "Hippocampus 블록을 늘린 model에서 MS를 다시 본다"이다. 다만 시작하지 않는다.
- 이전부터 열린 결정도 그대로 남아 있다: 원 논문 학습 방식 재실행, H6을 ETT 대표로 쓸지, head 실험 종료, Table 8 재확인.

**commit / tag:** 이 항목과 결과 파일을 commit 하고 annotated tag `exp/nsmt-flif-neo-20261109-ms`(학습이 끝난 묶음, snapshot 아님)를 붙인다. `exp/nsmt-flif-neo`와 이 tag만 push 한다.

---

## 2026-11-13 18:29 KST — 사전 고정 + 구현: 주파수 4구간을 population Neocortex의 가지 4개에 따로 넣는 시험 (사용자 요청 11-13, A 묶음) — 기준 model을 **Neocortex MS**(`--neo_res ms`)로 바꿨다(사용자 결정 11-13). 입력을 DCT로 주파수 4구간으로 나누고, Neocortex embedding의 population neuron 가지 4개(τ 4 / 8 / 16 / 32)가 각자 자기 구간을 자기 Linear로 받는다(가장 낮은 구간 → 가장 느린 가지). 통제는 2개다: 같은 신호를 4번 넣기(same), 짝을 뒤집기(rev). query pop LIF / f-LIF × (ETT 네 칸 + MIT-BIH) × seed 3 = 90 run. 기존 경로와 기준선 경로는 비트 단위로 같고(28 + 38 항목), 점검 c58b–h 371개 통과, smoke 18/18

**직전 commit:** `11d3b21c4` (Membrane Shortcut 결과, tag `exp/nsmt-flif-neo-20261109-ms`).

**사용자 결정·요청 (11-13, 원문):**
- "우선 MS는 Neocortex에만 추가하는 것으로 하자."
- "1. 주파수 분석을 해서 4개의 요소를 갖도록 한 다음 이것을 population(k=4) LIF neocortex에 추가하는 것은 어때?(단방향이고, 각 요소 별로 다른 neuron에 들어가는 것임.)"
- "2. auxiliary loss(원 시계열 입력 데이터 복원 손실함수)를 복원하는 것에 대해서는 어떻게 생각해?"
- 내 제안(A = 주파수 4구간 + 통제 2개 90 run, B = auxiliary loss 30 run, C = 둘의 결합은 보류)에 대한 답: "A부터 하자."

**기준 model 변경 (사용자 결정):**
- 앞으로 기준은 [query pop LIF NSMT T=4] + Neocortex MS, 곧 `nsmt4q_pop_lif_msn`과 pop f-LIF 짝 `nsmt4q_pop_flif_msn`이다.
- 이 조합은 11-08/09 묶음에서 seed 3개씩 학습돼 있다(`flif-v1-ett-ms`, `flif-v1-mitbih-ms`). 그 run을 기준선으로 쓴다.
- 11-09 판정에서 Neocortex MS는 IAND만 쓰는 기준선과 "차이 없음"이었다(ETT R +0.57 / +0.65 %, MIT-BIH −0.02 / +0.25 %p). 이득이 확인된 선택은 아니고, 사용자가 정한 기준이다.
- Hippocampus는 IAND 그대로다(`--res_mode iand`).

**정의:**
- **지금(msn):** Neocortex embedding은 Linear(P → D) → BN → population neuron이다. 각 unit의 가지 4개(τ = 4, 8, 16, 32)는 **같은 전류 I**를 받는다: v_k ← v_k + (I − v_k) / τ_k. soma가 가지를 가중 합해 발화한다.
- **주파수 분해 (`model.band_split`):**
  - 끝을 stride만큼 늘린 입력(ETT 100 sample, MIT-BIH 203 sample)을 DCT로 바꾼다.
  - 계수를 주파수를 절반씩 나눈 4구간으로 자른다: [0, n/8), [n/8, n/4), [n/4, n/2), [n/2, n). 경계는 올림이다(ETT 0 / 13 / 25 / 50 / 100, MIT-BIH 0 / 26 / 51 / 102 / 203).
  - 구간마다 역변환한다. 구간 0이 가장 낮은 주파수이고 평균을 포함한다. 네 구간을 더하면 원 신호다.
  - 각 구간 신호를 원 신호와 같은 방식으로 patch로 자른다.
- **가지별 embedding (`model.BandEmbedding`):**
  - 가지 k는 자기 신호 x_k를 자기 Linear_k(P → D, bias 없음)로 받는다. Linear 4개는 weight를 나누지 않는다.
  - BN은 (unit, 가지)마다 따로 정규화한다(D × 4 채널).
  - 가지 k의 전류는 I_k = BN(Linear_k(x_k))이고, v_k ← v_k + (I_k − v_k) / τ_k다. soma는 그대로다.
- **뒤 층 (Neocortex MS와의 결합):**
  - 기준 model의 지름길 흐름은 embedding neuron의 입력 전류에서 시작한다. 이제 그 전류가 가지마다 다르므로 흐름도 가지마다 하나씩 둔다.
  - 층 i의 가지 k가 읽는 전류: u_i[k] = u_{i−1}[k] + BN_i(W_i s_{i−1}). 층의 전류 BN_i(W_i s)는 네 가지에 똑같이 더한다.
  - 그래서 구간 k의 embedding 전류가 지름길을 타고 모든 Neocortex 층의 가지 k에 들어간다. 뒤 층의 Linear·BN은 바꾸지 않았다.
- **변형 (`--neo_band`):**

  | 이름 | 가지가 받는 신호 | 뜻 |
  |---|---|---|
  | `freq` | 구간 0(가장 낮음) → τ 32, 구간 1 → τ 16, 구간 2 → τ 8, 구간 3 → τ 4 | 요청한 형태 |
  | `same` | 네 가지 모두 나누지 않은 원 신호 | 통제: embedding 4개(parameter·구조)만 있고 주파수 분해는 없음 |
  | `rev` | 구간 0 → τ 4, …, 구간 3 → τ 32 | 통제: 짝을 뒤집음 |

- 세 변형은 구조·parameter 수·같은 seed의 초기값이 같다. 다른 것은 가지가 받는 신호뿐이다.
- parameter는 기준선보다 늘어난다(Linear 3개 + BN 채널 3배분): ETT +1,920, MIT-BIH +39,168.

**범위 (내가 정함):**
- 분해는 window 전체 DCT다(11-13에 추천했고 사용자가 A를 승인했다). "단방향"은 Neocortex가 token을 앞에서 뒤로만 도는 것으로 이해했다. 분해 자체는 window 안의 뒤쪽 sample도 쓴다(한계 참조).
- 가지별 입력은 Neocortex embedding neuron에만 따로 만든다. 뒤 층은 지름길로 받는다.
- 모델은 query pop LIF와 pop f-LIF(population 둘을 항상 함께 넣는 원칙), 과제는 ETT 네 칸(ETTh2·ETTm2 × H96·H720)과 MIT-BIH, seed 42 / 7 / 2026이다. CinC는 넣지 않는다.
- 하이퍼파라미터는 기준선과 같다(탐색 없음, 그래서 validation 선택도 없음).
  - ETT: `run_ett_dual.sh` 설정, patience 10, validation 최고 weight를 시험한다.
  - MIT-BIH: `run_mitbih4.sh` 기본값(30 epoch, lr 0.01, 마지막 epoch를 시험, auxiliary loss 0).
- run 수: 3 변형 × 2 neuron × (ETT 12 + MIT-BIH 3) = 90.

**코드 (기본값 `--neo_band none`이면 기존과 같음):**
- `classification/neurons.py`: `rhs`가 [B, D, K] 전류(가지별)를 받으면 그대로 쓰고, [B, D]면 전처럼 모든 가지에 같은 값을 준다. `forward`가 [T, B, D, K] 입력을 받는다(soma가 있는 PopulationFLIF만).
- `classification/layers.py`: `NeoNeuron.forward`가 5차원 입력 [T, B, N', D, K]를 `forward_branches`로 넘긴다(hook이 그대로 작동).
- `classification/model.py`:
  - `band_split(x, n_bands, time_dim)`: DCT 표를 float64로 만든 뒤 float32로 쓴다. 기존 float32 표는 왕복 오차가 3e-5 ~ 9e-5라 새 함수에서만 바꿨다(기존 `dct_matrix`·`lowpass_memory`는 그대로).
  - `BandEmbedding`: 위 정의.
  - `NeoLayer.forward_ms`: 흐름이 [T, B, N, D, K]면 층 전류를 네 가지에 더하고 가지별로 neuron에 넣는다.
  - `myModel`: `neo_band` 인자와 검증(query·cross-attention model, 4-가지 population + soma, `neo_where both`, `--neo_res ms`만 허용), `_tokens_mc`가 Neocortex 입력을 [N, B, 1, P, K]로 만든다(가지 순서는 neuron의 τ buffer에서 읽는다).
- `classification/config.py`: `--neo_band {none, freq, same, rev}`, 폴더 접미사 `_band<mode>`. `classification/load_model.py`가 인자를 전달한다.
- 실행 스크립트: `run_ett_dual.sh`, `run_mitbih4.sh`에 조건 `nsmt4q_pop_<lif|flif>_msn_<freq|same|rev>`를 넣었다. 수정 전에 돌고 있는 작업이 없음을 확인했다.
- 새 파일:
  - `classification/fw_identity_band.py` (c58a, 기준선 경로)
  - `classification/check_band.py` (c58b–h)
  - `classification/band_energy.py` (구간별 에너지 비중, 설명용)
  - `classification/scripts/make_queue_band.sh` (대기열 → `scripts/queues/band-20261113.txt`, git 제외)
  - `classification/summarize_band.py` (판정표)

**점검 (fail-closed):**
- **c58a 기존 경로 비트 동일:**
  - `fw_identity_ms.py`의 28개 항목(Neocortex MS가 없는 경로)이 고친 뒤에도 같다.
  - `fw_identity_band.py`: 기준선(msn) 경로 38개 항목을 **고치기 전에** 저장했다. 같은 코드로 다시 돌려 결정적임을 확인했고, 고친 뒤 38개 모두 같다.
    - 대상: pop LIF / pop f-LIF × (MIT-BIH, ETTh2 H96, ETTm2 H96·H720)
    - 내용: 새 model의 state_dict·학습 출력·모든 기울기, 학습된 msn checkpoint의 시험 출력과 `step_features`
- **c58b 주파수 분해:** n = 100, 203에서 네 구간의 합 = 원 신호(차이 7e-07 이하), 구간 밖 DCT 계수 3e-07 이하, 평균은 구간 0에 있다.
- **c58c neuron:**
  - 가지 4개에 같은 전류를 주면 기존(공유 전류)과 spike가 완전히 같다(pop LIF, pop f-LIF).
  - 가지마다 다른 전류를 주면 pop LIF의 spike가 손으로 쓴 식과 같다(1,920개 중 불일치 0): v_k ← v_k + (I_k − v_k) / τ_k, a = Σ_k w_k v_k, V ← V + (a − V) / τ_s, 문턱 넘으면 발화 뒤 θ를 뺌.
- **c58d 연결** (hook; 새 model 학습 모드, msn 학습 weight를 옮겨 넣은 시험 모드; 2 neuron × 3 크기 × 3 변형):
  - 가지의 τ가 (4, 8, 16, 32)다.
  - embedding Linear k의 입력이 의도한 신호다(freq: 구간 3 − k, rev: 구간 k, same: 원 token). 독립적으로 다시 계산한 값과 차이 0.
  - embedding neuron이 받는 가지 전류 = BN(Linear_k(신호 k))다(시험 모드에서 running 통계로 다시 계산, 차이 1e-05 이하).
  - 층 i neuron의 가지 전류 = embedding 가지 전류 + Σ_{j ≤ i} BN_j 출력이다(차이 0).
  - Neocortex spike는 0/1이고, query Linear는 마지막 Neocortex 층 spike를 읽는다.
- **c58e:** same 변형에 msn checkpoint를 옮겨 넣으면(Linear 4개 = msn의 embedding Linear, BN은 가지마다 복사) msn checkpoint와 출력이 완전히 같다(차이 0, 6개 조합). same은 "embedding 4개가 같아지면 기준선"인 구조다.
- **c58f:** 세 변형의 state_dict 항목·모양·초기값이 같다. 기준선과는 Neocortex embedding 항목만 다르다. parameter: MIT-BIH 1,230,888 → 1,270,056, ETTm2 H96 184,560 → 186,480, ETTh2 H96 175,544 → 177,464.
- **c58g:** 기울기가 모두 유한하고, embedding Linear 4개 모두에 0이 아닌 기울기가 간다.
- **c58h 변형이 실제로 다른 결과를 낸다** (같은 weight, embedding BN은 배치 통계):
  - Neocortex spike와 query spike가 세 변형 사이에서 모두 다르다. freq·rev의 출력은 same과 다르다.
  - **점검에서 잡은 것 1:** 첫 실행은 msn의 running 통계로 출력을 비교했고 ETTh2에서 실패했다. 그 통계는 나누지 않은 신호에 맞춰져 있어 구간 전류가 너무 작다. Neocortex가 spike를 내지 않아(0개) freq와 rev가 같아졌다. embedding BN을 배치 통계로 돌리는 비교로 바꿨다.
  - **점검에서 잡은 것 2:** 두 번째 실행에서도 ETTh2 pop LIF의 freq와 rev **출력**이 같았다. Neocortex spike(23곳)와 query spike(374곳)는 달랐다. 그런데 옮겨 넣은 weight에서는 attention neuron이 두 경우 모두 한 번도 발화하지 않아 출력까지 전달되지 않았다. 그래서 변형끼리의 기준을 "Neocortex와 query spike가 다르다"로 옮기고, freq-rev 출력 차이는 출력만 한다. 이것은 기준을 바꾼 것이다. 연결 자체는 c58d가 값으로 확인한다.
- c58b–h 합계 371개 통과.
- **smoke** (1 epoch, seed 42; ETTh2 H96·ETTm2 H96·MIT-BIH × 6조건 = 18 run; RESULT 18, SKIP 0):
  - `logargs.txt`를 msn smoke run과 비교했다. 다른 것은 `neo_band`와 날짜·경로뿐이다(ETT 122개, MIT-BIH 115개 인자).
  - `n_spiking_layers`는 기준선과 같다(ETTh2 10, ETTm2 11).
  - syops가 새 embedding Linear 4개를 실수 곱셈(MAC)으로 센다(ETT 각 86.02 K).
  - `energy_recount_ett.py`가 12 run에서 MSE를 정확히 재현했고 점검을 통과했다.
  - energy(1 epoch, 참고): ETT head 재계산 기준 msn smoke보다 +7.3 ~ +12.3 %, MIT-BIH 기록값 9.91 → 11.99–12.09(pop LIF), 10.89 → 12.79–13.63(pop f-LIF).
  - run당 시간(1 epoch): ETTh2 31–39초, ETTm2 94–111초, MIT-BIH 34–35초.
- `summarize_band.py --base_only`가 msn 수치를 재현한다: ETT MSE 0.2931 / 0.4157 / 0.1776 / 0.4036(pop LIF), MIT-BIH F1 92.16 / 92.27, energy 13.04 / 11.37.

**설명용 측정 — 구간별 에너지 비중** (`band_energy.py`, `classification/results/band-energy-20261113.md`; 학습 구간, model이 받는 입력 그대로):

| 데이터 | 구간 0 (가장 낮음) | 구간 1 | 구간 2 | 구간 3 (가장 높음) |
|---|---|---|---|---|
| ETTh2 (window 정규화, 28,000행) | 65.11 % | 10.35 % | 10.30 % | 14.24 % |
| ETTm2 (window 정규화, 28,000행) | 75.18 % | 9.22 % | 8.08 % | 7.51 % |
| MIT-BIH (76,612 beat) | 91.64 % | 5.39 % | 2.49 % | 0.47 % |

- 높은 구간은 크기가 작다. BN이 가지마다 따로 정규화하므로 model 안에서는 네 구간이 같은 크기의 전류가 된다. MIT-BIH 구간 3은 에너지 0.47 %짜리 신호가 다른 구간과 같은 크기로 커진다.

**기준선 (이미 있는 run, c58a로 경로가 같음을 확인):**
- ETT: `forecasting/results/flif-v1-ett-ms`의 `nsmt4q_pop_<lif|flif>_msn`. energy는 그 suite의 `energy_recount.csv`.
- MIT-BIH: `classification/results/flif-v1-mitbih-ms`의 같은 조건(lr 0.01, `val=0`).
- 보고 전용 Spikformer식: `flif-v1-gen-ett`, `flif-v1-gen-mitbih`.

**판정 (사전 고정; 값이 빠지거나 중복되거나 유한하지 않으면 멈춤):**
- 비교 (neuron마다):
  - **F1** freq − msn: 제안이 기준 model보다 나은가
  - **F2** freq − same: 이득이 주파수 분해에서 오는가(embedding 4개 때문이 아닌가)
  - **F3** freq − rev: 낮은 주파수를 느린 가지에 맞춘 것이 중요한가
  - 보고 전용: same − msn, rev − msn
- 규칙은 11-08과 같다.
  - **ETT:** r = A / B − 1 (test MSE), 4칸 × 3 seed = 12쌍. 좋음: 평균 ≤ −1 %이고 8/12 낮음. 나쁨: 그 거울. 칸별 판정(±1 %, 2/3 seed)을 함께 적는다.
  - **MIT-BIH:** Δ = A − B의 test macro-F1(%p). 좋음: 평균 ≥ +0.5 %p이고 2/3 seed 양수. 나쁨: 그 거울.
  - **결론**(비교·과제마다): 두 neuron 모두 좋으면 "좋음", 한 neuron만이면 "neuron에 따라 다름(약함)", 둘 다 나쁘면 "나쁨", 나머지는 "차이 없음".
- **보고 전용:** MAE, validation L1, 발화율, energy(ETT는 head 재계산, MIT-BIH는 기록값), parameter, Spikformer식 대비, syops가 세지 않는 두 비용(지름길 덧셈, DCT 분해).

**읽는 법 (미리 적음):**

| 결과 | 뜻 | 다음 후보 |
|---|---|---|
| F1 좋음 + F2 좋음 | 주파수 분해가 이득을 준다 | F3로 짝이 중요한지 본다. 과거만 쓰는 필터로도 유지되는지 확인 |
| F1 좋음 + F2 차이 없음 | 이득은 embedding 4개(parameter)에서 왔다. 주파수 분해의 이득이 아니다 | same을 따로 볼지 사용자 결정 |
| F1 차이 없음 | 이 형태의 주파수 입력은 이득이 없다 | energy가 더 드므로 쓰지 않는다 |
| F1 나쁨 | 쓰지 않는다 | — |
| F3 좋음 | 낮은 주파수 ↔ 느린 가지 짝이 중요하다 | — |
| F3 차이 없음 | 어느 가지에 어느 구간을 넣든 같다(가지의 τ가 역할을 가르지 않는다) | — |

**사전 예상:**
- 정확도: F1·F2·F3 모두 두 과제에서 차이 없음(ETT |R| < 1 %, MIT-BIH |Δ| < 0.5 %p).
  - ETT: 지금까지 Neocortex 쪽 변경(T = N memory, Neocortex MS)이 ETT를 움직인 적이 없다. 구간 1–3은 각각 에너지의 7–14 %다.
  - MIT-BIH: 구간 3은 에너지 0.47 %라 BN으로 키우면 잡음일 가능성이 크다. 기준선 F1이 92.2 근처에서 여러 변경에 움직이지 않았다.
- energy: 세 변형 모두 기준선보다 높다. ETT(head 재계산) 네 칸 평균 +7 % 이상, MIT-BIH(기록값) +15 % 이상. 근거는 smoke와 embedding 곱셈 3개분이다.
- 발화율: ETT 네 칸 평균 rho_neo는 same ≥ freq ≥ rev다. 근거가 약하다(smoke 1 epoch에서 본 순서일 뿐이다).

**실행:**
- NSMT/에서 tmux `flif_band`로 `bash scripts/gpu_pool2.sh nsmt_flif_v1/classification/scripts/queues/band-20261113.txt 0,1,2,3`을 띄운다. 출력은 `nsmt_flif_v1/forecasting/results/flif-v1-ett-band-pool.log`에 덧붙인다.
- 순서: pop LIF(ETTm2 H720 → ETTm2 H96 → MIT-BIH → ETTh2), 이어서 pop f-LIF를 같은 순서로 돌린다.
- 결과 줄: `forecasting/results/flif-v1-ett-band/raw.txt`, `classification/results/flif-v1-mitbih-band/raw.txt`.
- 끝나면 pool 기록을 두 suite의 `pool_runs.txt`로 복사하고, `energy_recount_ett.py --suite flif-v1-ett-band`와 `summarize_band.py`를 돌린다.
- 끝나는 시각은 어림하지 않는다.

**한계:**
- 주파수 분해는 window 전체를 쓴다. 앞쪽 token의 Neocortex 입력에 window 안 뒤쪽 sample의 정보가 섞인다. 예측 정답(window 밖)이 새는 것은 아니다. 다만 "Neocortex는 과거만 본다"는 주장은 이 형태로는 할 수 없다.
- DCT 분해 비용은 syops가 세지 않는다. 요약에서 따로 적는다(행렬 곱으로 한 상한 어림: ETT window당 0.64 µJ, MIT-BIH beat당 0.38 µJ).
- BN이 가지마다 정규화하므로 작은 구간이 크게 증폭된다. 구간 크기를 살리는 형태(BN 공유)는 보지 않았다.
- 구간 경계는 한 가지(주파수 절반씩)다. 같은 에너지로 나누는 경계 등은 보지 않았다.
- 기준선(msn)은 11-08/09에 학습했다. GPU 연산은 비트 단위로 재현되지 않으므로 짝은 seed로만 맞춘다.
- parameter와 energy가 기준선보다 많다. F1의 이득은 same(F2)과 함께 읽어야 한다.
- lr 등은 기준선 값 그대로다. seed 3개, 탐색 수준이다.

**not run (보류):** B 묶음(auxiliary loss), C 묶음(둘의 결합), 과거만 쓰는 필터.

**commit:** 이 항목과 위 코드·스크립트·점검 스크립트·smoke 결과를 commit 하고 `exp/nsmt-flif-neo`만 push 한 뒤 pool을 시작한다.

---

## 2026-11-13 21:55 KST — 결과: 주파수 4구간(window 전체 DCT)을 population Neocortex의 가지에 넣는 시험 (90 run, A 묶음) — **MIT-BIH에서 나쁘다**: freq − 기준선이 pop LIF −0.86 %p(seed 0/3 양수), pop f-LIF −0.68 %p(0/3)로 두 neuron 모두 "나쁨"이다. ETT는 F1·F2·F3 모두 "차이 없음"이고(R +0.02 / +0.18 %) 칸마다 방향이 엇갈린다(ETTh2 H720은 두 neuron 모두 +2 % 이상 나쁨). 원 신호를 4번 넣은 통제(same)는 기준선과 차이가 없으므로 MIT-BIH의 손해는 embedding 4개가 아니라 주파수 분해 쪽에서 왔다(pop LIF에서 freq − same −0.73 %p "나쁨", pop f-LIF −0.43 %p). 짝을 뒤집어도 같다(F3 차이 없음). energy는 ETT +8 ~ +11 %, MIT-BIH +16 ~ +19 %다. 이 형태는 쓰지 않고 기준 model(Neocortex MS)을 유지한다

**사전 고정:** 2026-11-13 18:29 항목, commit `3912f7ba9`. 규칙·예상·읽는 법은 그 항목을 그대로 적용했다(바꾼 것 없음).

**목적:** 사용자 요청 11-13의 1(주파수 4개 요소를 population(k=4) Neocortex의 가지마다 넣기)을 Neocortex-MS query population(pop LIF / pop f-LIF)에서 시험한다.

**branch / base:** `exp/nsmt-flif-neo`, 학습 코드 = `3912f7ba9`(90 run 모두 RESULT의 `sha=3912f7ba9`). 학습 중 저장소의 기존 파일은 고치지 않았다(다음 시험의 수정은 scratchpad 사본에서 했다).

**환경:** `/home/yschoi/.conda/envs/snn_recall/bin/python`, `LD_LIBRARY_PATH=/home/yschoi/.conda/envs/snn_recall/lib`, GPU 0–3(A6000), GPU 하나에 run 하나.

**실행:**
- NSMT/에서 tmux `flif_band`: `bash scripts/gpu_pool2.sh nsmt_flif_v1/classification/scripts/queues/band-20261113.txt 0,1,2,3 2>&1 | tee -a nsmt_flif_v1/forecasting/results/flif-v1-ett-band-pool.log`
  - 대기열은 `classification/scripts/make_queue_band.sh`가 만든다(git 제외).
  - 11-13 18:31:34 시작, 21:48:22 마지막 run 끝.
- 90/90 DONE, SKIP 0. RESULT는 ETT 72, MIT-BIH 18이다.
- run당 시간:

  | 과제 | 시간 (초) |
  |---|---|
  | ETTh2 H96 | 173–214 |
  | ETTh2 H720 | 216–276 |
  | ETTm2 H96 | 742–1,479 |
  | ETTm2 H720 | 621–719 |
  | MIT-BIH | 513–563 |

  - 20:59–21:05에 다음 시험(STFT)의 점검을 같은 GPU에서 잠깐 돌렸다(각 1–2분). 그 시간대 run의 시간이 조금 늘었을 수 있다. 결과에는 영향이 없다(run마다 프로세스가 따로다).
- pool 기록: 원본 `forecasting/results/flif-v1-ett-band-pool.log`(`*.log`라 git 제외, 로컬)를 두 suite의 `pool_runs.txt`로 복사했다.
- energy: `cd nsmt_flif_v1/classification && python energy_recount_ett.py --suite flif-v1-ett-band` → 72 run, "all checks passed"(다시 계산한 test MSE = 기록값, head 입력 0/1).
- 요약: `python summarize_band.py` → `classification/results/flif-v1-band-summary.md`
- 중간 확인: pool 도중(18:59, 19:32, 19:50, 20:28, 21:40) 사용자 브리핑을 위해 끝난 run을 임시 스크립트로 읽어 보고했다. 규칙·코드·대기열은 바꾸지 않았다. 판정은 `summarize_band.py`의 출력만 쓴다.

**판정 전 점검 (fail-closed, 모두 통과):**
- 키: ETT 72개(2 neuron × 3 변형 × 4칸 × 3 seed), MIT-BIH 18개. 빠짐과 중복이 없다.
- 값: 모든 지표가 유한하다. sha는 90/90 `3912f7ba9`다. MIT-BIH는 18/18 `epochs_run=30`, `lr=0.01`, `aux=0`이다.
- `logargs.txt` 90개가 모두 조건과 같다(`neo_band` = freq / same / rev, `neo_res ms`, `res_mode iand`).
- parameter는 세 변형이 같다: ETTh2 H96 177,464, H720 1,135,928, ETTm2 H96 186,480, H720 1,144,944, MIT-BIH 1,270,056. `n_spiking_layers`는 ETTh2 10, ETTm2 11이다.

**결과 — ETT (test MSE, best-validation weight; r = A / B − 1, %; 칸 판정은 ±1 %·2/3 seed)**

| 비교 | neuron | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | R | A가 낮은 쌍 | 판정 | energy A/B |
|---|---|---|---|---|---|---|---|---|---|
| F1 freq − 기준선 | pop LIF | −1.47 (칸: 좋음) | +2.76 (칸: 나쁨) | −0.86 | −0.34 | +0.02 | 9/12 | 차이 없음 | 1.11 |
| F1 freq − 기준선 | pop f-LIF | +0.28 | +2.05 (칸: 나쁨) | −1.33 (칸: 좋음) | −0.26 | +0.18 | 8/12 | 차이 없음 | 1.10 |
| F2 freq − same | pop LIF | −1.78 (칸: 좋음) | +2.17 (칸: 나쁨) | −0.84 | −0.10 | −0.14 | 9/12 | 차이 없음 | 1.00 |
| F2 freq − same | pop f-LIF | +1.34 (칸: 나쁨) | +1.38 (칸: 나쁨) | −1.24 (칸: 좋음) | −0.13 | +0.34 | 7/12 | 차이 없음 | 1.00 |
| F3 freq − rev | pop LIF | −0.52 | +2.36 (칸: 나쁨) | −0.46 | −0.29 | +0.27 | 8/12 | 차이 없음 | 1.01 |
| F3 freq − rev | pop f-LIF | +0.59 | +2.40 (칸: 나쁨) | −0.28 | −0.00 | +0.68 | 6/12 | 차이 없음 | 1.01 |
| 보고 전용 same − 기준선 | pop LIF | +0.32 | +0.58 | −0.02 | −0.24 | +0.16 | 4/12 | 차이 없음 | 1.11 |
| 보고 전용 same − 기준선 | pop f-LIF | −1.03 (칸: 좋음) | +0.64 | −0.09 | −0.13 | −0.15 | 8/12 | 차이 없음 | 1.09 |
| 보고 전용 rev − 기준선 | pop LIF | −0.94 | +0.38 | −0.40 | −0.05 | −0.25 | 7/12 | 차이 없음 | 1.11 |
| 보고 전용 rev − 기준선 | pop f-LIF | −0.31 | −0.36 | −1.06 (칸: 좋음) | −0.26 | −0.50 | 8/12 | 차이 없음 | 1.08 |

- freq는 ETTh2 H720에서 두 neuron 모두 나쁘고 seed 사이 편차가 크다(MSE 0.4272 ± 0.0154, 0.4251 ± 0.0144; 기준선 0.4157 ± 0.0011, 0.4166 ± 0.0055).
- 칸별 "좋음"은 neuron이 바뀌면 재현되지 않는다(pop LIF는 ETTh2 H96, pop f-LIF는 ETTm2 H96).
- 네 칸 평균 validation L1은 freq·rev가 기준선보다 낮다(pop LIF 0.3602 / 0.3601 대 0.3624, pop f-LIF 0.3603 / 0.3605 대 0.3618). test 평균은 그렇지 않다. validation으로 골랐다면 freq나 rev를 골랐겠지만 test에서 이득이 없다.

**결과 — MIT-BIH (test macro-F1 %, 마지막 epoch weight, lr 0.01; Δ = A − B, %p)**

| 비교 | neuron | seed 42 / 7 / 2026 | 평균 Δ | 양수 seed | 판정 | energy A/B |
|---|---|---|---|---|---|---|
| F1 freq − 기준선 | pop LIF | −0.98 / −0.67 / −0.93 | −0.86 | 0/3 | 나쁨 | 1.19 |
| F1 freq − 기준선 | pop f-LIF | −0.68 / −0.15 / −1.23 | −0.68 | 0/3 | 나쁨 | 1.18 |
| F2 freq − same | pop LIF | −1.01 / −0.39 / −0.78 | −0.73 | 0/3 | 나쁨 | 1.02 |
| F2 freq − same | pop f-LIF | −0.58 / −0.38 / −0.33 | −0.43 | 0/3 | 차이 없음 | 1.02 |
| F3 freq − rev | pop LIF | −0.39 / −0.42 / −0.05 | −0.29 | 0/3 | 차이 없음 | 1.00 |
| F3 freq − rev | pop f-LIF | −0.41 / −0.16 / −0.16 | −0.24 | 0/3 | 차이 없음 | 1.02 |
| 보고 전용 same − 기준선 | pop LIF | +0.03 / −0.28 / −0.15 | −0.13 | 1/3 | 차이 없음 | 1.16 |
| 보고 전용 same − 기준선 | pop f-LIF | −0.10 / +0.23 / −0.90 | −0.26 | 1/3 | 차이 없음 | 1.16 |
| 보고 전용 rev − 기준선 | pop LIF | −0.60 / −0.25 / −0.88 | −0.57 | 0/3 | 나쁨 | 1.19 |
| 보고 전용 rev − 기준선 | pop f-LIF | −0.27 / +0.01 / −1.07 | −0.44 | 1/3 | 차이 없음 | 1.16 |

평균 F1(%)과 class별 F1(N / S / V / F / Q):

| 변형 | pop LIF | pop f-LIF | pop LIF class별 |
|---|---|---|---|
| 기준선 (msn) | 92.16 | 92.27 | 99.2 / 85.8 / 96.0 / 80.7 / 99.0 |
| freq | 91.29 | 91.58 | 99.1 / 83.3 / 95.6 / 79.6 / 98.8 |
| same | 92.02 | 92.01 | 99.2 / 85.0 / 96.1 / 80.8 / 99.0 |
| rev | 91.58 | 91.82 | 99.2 / 84.0 / 96.0 / 79.9 / 98.8 |

가장 많이 떨어진 class는 S다(pop LIF 85.8 → 83.3).

**결론 (사전 고정 규칙):**

| 비교 | 과제 | pop LIF | pop f-LIF | 결론 |
|---|---|---|---|---|
| F1 freq − 기준선 | ETT | 차이 없음 | 차이 없음 | 차이 없음 |
| F1 freq − 기준선 | MIT-BIH | 나쁨 | 나쁨 | **나쁨** |
| F2 freq − same | ETT | 차이 없음 | 차이 없음 | 차이 없음 |
| F2 freq − same | MIT-BIH | 나쁨 | 차이 없음 | neuron에 따라 다름 (약함) |
| F3 freq − rev | ETT | 차이 없음 | 차이 없음 | 차이 없음 |
| F3 freq − rev | MIT-BIH | 차이 없음 | 차이 없음 | 차이 없음 |

"좋음"은 어디에도 없다.

**보고 전용 — 발화율(spike를 내는 비율)과 energy:**

| neuron | 변형 | ETT rho_neo | ETT rho_hippo | ETT energy µJ (head 재계산) | MIT-BIH rho_neo | MIT-BIH rho_hippo | MIT-BIH energy µJ (기록값) |
|---|---|---|---|---|---|---|---|
| pop LIF | 기준선 | 0.0328 | 0.0574 | 13.04 | 0.0587 | 0.1506 | 11.37 |
| pop LIF | freq | 0.0186 | 0.0612 | 14.50 | 0.0594 | 0.1560 | 13.53 |
| pop LIF | same | 0.0250 | 0.0556 | 14.49 | 0.0531 | 0.1461 | 13.24 |
| pop LIF | rev | 0.0133 | 0.0562 | 14.44 | 0.0541 | 0.1517 | 13.49 |
| pop f-LIF | 기준선 | 0.0371 | 0.0581 | 15.86 | 0.0757 | 0.1476 | 12.57 |
| pop f-LIF | freq | 0.0233 | 0.0637 | 17.34 | 0.0886 | 0.1601 | 14.86 |
| pop f-LIF | same | 0.0283 | 0.0558 | 17.33 | 0.0803 | 0.1463 | 14.53 |
| pop f-LIF | rev | 0.0020 | 0.0519 | 17.16 | 0.0701 | 0.1488 | 14.60 |

- ETT의 Neocortex 발화율은 세 변형 모두 기준선보다 낮다. pop f-LIF의 rev는 Neocortex가 거의 침묵한다(네 칸 0.001 / 0.001 / 0.002 / 0.004). 그런데도 ETT MSE는 기준선과 차이가 없다(R −0.50 %, 8/12). ETT에서는 Neocortex가 거의 발화하지 않아도 정확도가 유지된다는 뜻이다.
- head 입력 발화율은 네 변형이 같다(0.069–0.070). ETT energy 증가는 embedding 곱셈 3개분에서 온다.
- syops가 세지 않는 비용(따로 적음, 위 energy에 없음):
  - 지름길 덧셈: ETT 0.058 µJ(기준선 0.015), MIT-BIH 0.030 µJ(기준선 0.008)
  - DCT 분해(freq·rev, 행렬 곱 상한 어림): ETT window당 0.644 µJ, MIT-BIH beat당 0.379 µJ

**보고 전용 — Spikformer식(`flif-v1-gen-ett`, `flif-v1-gen-mitbih`) 대비:**

| model | ETT R | A가 낮은 쌍 | ETT 판정 | ETT energy 비 | MIT-BIH Δ | MIT-BIH 판정 |
|---|---|---|---|---|---|---|
| pop LIF 기준선 | −0.12 % | 6/12 | 차이 없음 | 1.25 | −0.07 %p | 차이 없음 |
| pop LIF freq | −0.12 % | 9/12 | 차이 없음 | 1.39 | −0.93 %p | 나쁨 |
| pop LIF same | +0.03 % | 7/12 | 차이 없음 | 1.39 | −0.20 %p | 차이 없음 |
| pop LIF rev | −0.39 % | 10/12 | 차이 없음 | 1.38 | −0.64 %p | 나쁨 |
| pop f-LIF 기준선 | −0.21 % | 6/12 | 차이 없음 | 1.51 | +0.04 %p | 차이 없음 |
| pop f-LIF freq | −0.05 % | 8/12 | 차이 없음 | 1.66 | −0.64 %p | 나쁨 |
| pop f-LIF same | −0.37 % | 8/12 | 차이 없음 | 1.66 | −0.21 %p | 차이 없음 |
| pop f-LIF rev | −0.72 % | 10/12 | 차이 없음 | 1.64 | −0.40 %p | 차이 없음 |

**사전 예상 대조:**

| 예상 | 결과 | 맞음 / 틀림 |
|---|---|---|
| 정확도: F1·F2·F3 모두 두 과제에서 차이 없음(ETT \|R\| < 1 %, MIT-BIH \|Δ\| < 0.5 %p) | ETT: neuron별 R 6개가 모두 \|R\| < 1 %, 결론 모두 차이 없음. MIT-BIH: F1은 −0.86 / −0.68 %p로 "나쁨", F2는 pop LIF −0.73 %p로 범위를 벗어남, F3는 범위 안 | 비교 × 과제 6칸 중 4칸 맞음. **MIT-BIH의 F1·F2 틀림** |
| energy: ETT(head 재계산) 네 칸 평균 +7 % 이상, MIT-BIH(기록값) +15 % 이상 | ETT +8 ~ +11 %, MIT-BIH +16 ~ +19 % | 맞음 |
| ETT 네 칸 평균 rho_neo: same ≥ freq ≥ rev (근거 약함) | pop LIF 0.0250 ≥ 0.0186 ≥ 0.0133, pop f-LIF 0.0283 ≥ 0.0233 ≥ 0.0020 | 맞음 |

- MIT-BIH의 손해는 예상하지 못했다. 사전 고정 때 "구간 3은 에너지 0.47 %라 BN으로 키우면 잡음일 가능성"을 적었지만 결론은 "차이 없음"으로 냈다.

**읽는 법 적용 (미리 적은 표):**
- **F1:** ETT "차이 없음", MIT-BIH "나쁨". 이 형태의 주파수 입력은 이득이 없고 MIT-BIH에서는 손해다. energy도 더 든다. 쓰지 않는다.
- **F2:** MIT-BIH에서 freq가 same보다 낮다(pop LIF "나쁨", pop f-LIF −0.43 %p로 문턱 바로 아래). same은 기준선과 차이가 없다. 그래서 손해는 embedding 4개(parameter·구조)가 아니라 주파수 분해에서 왔다.
- **F3 "차이 없음":** 어느 가지에 어느 구간을 넣든 같다. 가지의 τ와 주파수의 짝은 역할을 가르지 않았다. rev도 MIT-BIH에서 기준선보다 낮다(−0.57 / −0.44 %p).
- **결정:** `--neo_band freq / same / rev`는 기본값으로 두지 않는다. 기준 model은 Neocortex MS(`msn`) 그대로다. 코드는 선택지로 남긴다(기본값이면 비트 단위로 같다, c58a).

**이 결과가 말하지 않는 것:**
- 손해의 원인이 "작은 고주파 구간을 BN이 키운 것"인지 "window 전체 DCT가 짧은 변화(QRS)를 모든 계수로 퍼뜨린 것"인지는 가리지 못했다. 다음 시험(STFT, frame = token)의 (나)가 같은 구조에 변환만 바꾸므로 일부를 가른다.
- 주파수 정보 자체가 쓸모없다는 뜻은 아니다. 시험한 것은 한 가지 분해(전체 window DCT, 주파수 절반씩, 가지별 BN)다.

**한계:** 사전 고정 항목의 한계가 그대로다(분해가 window 전체를 씀, DCT 비용 별도, 가지별 BN의 증폭, 구간 경계 한 가지, 기준선은 다른 날 학습, lr 그대로, seed 3개, 탐색 수준).

**not run:** B 묶음(auxiliary loss), C 묶음(둘의 결합), 과거만 쓰는 필터, BN을 구간 사이에 공유하는 형태.

**결과 파일 (Git):**
- `nsmt_flif_v1/forecasting/results/flif-v1-ett-band/{raw.txt, pool_runs.txt, energy_recount.csv}`
- `nsmt_flif_v1/classification/results/flif-v1-mitbih-band/{raw.txt, pool_runs.txt}`
- `nsmt_flif_v1/classification/results/flif-v1-band-summary.md`

**로컬에만 둔 것:** `nsmt_flif_v1/forecasting/log/flif-v1-ett-band/`, `nsmt_flif_v1/classification/log/flif-v1-mitbih-band/`(checkpoint, TensorBoard, `logargs.txt` 등), pool 원본 로그.

**다음:** 사용자 요청 11-13(STFT, "(가) + soma 없는 pop과 (나)를 동시에 구현 및 실험하고 비교")을 이어서 사전 고정하고 시작한다.

**commit / tag:** 이 항목과 결과 파일을 commit 하고 annotated tag `exp/nsmt-flif-neo-20261113-band`(학습이 끝난 묶음, snapshot 아님)를 붙인다. `exp/nsmt-flif-neo`와 이 tag만 push 한다.

---

## 2026-11-13 22:05 KST — 사전 고정 + 구현: STFT 입력 시험, (가) soma 없는 population(τ 2, 각자 발화) 대 (나) soma 있는 population(τ 4–32) (사용자 요청 11-13) — Neocortex 입력을 STFT로 바꾼다. STFT의 frame을 token과 같게 두고(창 = patch 길이, 이동 폭 = stride), 주파수 칸을 4묶음으로 나눠 population neuron의 member 4개가 하나씩 받는다. (나)는 지금의 population(soma 하나가 발화, τ 4 / 8 / 16 / 32)이고, (가)는 soma를 없애 unit마다 독립된 neuron 4개(τ 2)가 각자 발화하고 OR로 합친다. (가)의 통제로 같은 구조에 원 신호를 4번 넣는 변형을 둔다. query pop LIF / f-LIF × (ETT 네 칸 + MIT-BIH) × seed 3 = 90 run. 이전 경로 117개 항목이 비트 단위로 같고, 점검 c59b–g 232개 통과, smoke 18/18

**직전 commit:** `555a373b1` (주파수 4구간 결과, tag `exp/nsmt-flif-neo-20261113-band`).

**사용자 요청 (11-13, 원문):**
- "주파수 변환 방법으로 STFT를 선택하고 1. Neocortex path에서 2. population 개수 k=4에 맞추어, [4개의 주파수 x 시간 frame x channel] 로 입력을 변환 3. 스파이킹 시간 축 T을 [시간 frame] 축에 일치시킴 - Neo 모듈에서만 - 단방향 Neo-Mixer(직전 실험 구조 유지) vs. 양방향 Neo-Mixer 둘 중 성능이 좋은 것으로 선택 4. population LIF의 tau는 전부 2로 통일(각기 다른 주파수를 입력받는 것) 5. 나머지는 그대로 유지 - hippo, cross-attn, residual connection, hippo에서의 뉴런은 LIF 뉴런으로 등. 유지 / 위 내용에 대해서 성능 개선 가능성 및 예상되는 문제점을 검토해줘."
- 내 검토(τ를 통일한 채 soma를 두면 member 4개가 neuron 1개와 같아진다; 선택지 (가) member가 각자 발화, (나) τ를 다르게 유지, (다) 그대로 통일)에 대한 답: "[(가) + soma없는 pop]와 (나)를 동시에 구현 및 실험하고 비교해보자."

**검토 때 확인한 것 (학습 없음, 11-13 20:43):**
- soma가 있는 population에서 member의 τ가 모두 같으면, member마다 다른 전류 I_k를 넣는 것과 전류 하나(Σ w_k I_k / Σ w_k)를 넣는 것이 완전히 같은 spike를 낸다.
  - τ 2 / 2 / 2 / 2: 4,608개 위치 중 다른 곳이 pop LIF 0, pop f-LIF 0이다.
  - τ 4 / 8 / 16 / 32: pop LIF 238곳, pop f-LIF 78곳이 다르다.
  - 이유: member는 발화하지 않는 선형 필터이고 soma가 가중 합을 읽는다. 필터가 같으면 합의 순서를 바꿀 수 있다.
- 첫 token에서 발화하는 데 필요한 전류(soma 가중치 0.5, 문턱 1): τ 2면 2.0, τ 4–32면 8.53이다.

**정의:**
- **STFT (`model.stft_bands`):**
  - 끝을 stride만큼 늘린 입력을 patch와 같은 방식으로 자른다(창 = patch 길이 P, 이동 폭 = stride). frame n은 token n과 같은 sample이다. ETT는 P 8·frame 24개, MIT-BIH는 P 32·frame 11개다.
  - frame마다 Hann 창(주기형)을 곱하고 실수 FFT를 한다(정규화 orthonormal). 주파수 칸은 P/2 + 1개다(ETT 5, MIT-BIH 17).
  - 칸을 4묶음으로 나눈다. 경계는 11-13 DCT 시험과 같은 규칙(칸 수의 1/8, 1/4, 1/2에서 올림)이다.

    | 과제 | 묶음 0 (가장 낮음) | 묶음 1 | 묶음 2 | 묶음 3 (가장 높음) | 값 개수 |
    |---|---|---|---|---|---|
    | ETT (칸 0–4) | 칸 0 | 칸 1 | 칸 2 | 칸 3–4 | 1 / 2 / 2 / 3 = 8 |
    | MIT-BIH (칸 0–16) | 칸 0–2 | 칸 3–4 | 칸 5–8 | 칸 9–16 | 5 / 4 / 8 / 15 = 32 |

  - 묶음의 값은 그 칸들의 실수부와 허수부다. 크기만 쓰지 않는다(부호와 위치를 잃지 않기 위해). 칸 0과 마지막 칸의 허수부는 항상 0이라 뺀다. 그래서 네 묶음의 값 개수 합이 P와 같다.
- **member별 embedding:** 11-13의 `BandEmbedding`을 그대로 쓴다. member k는 자기 묶음을 자기 Linear(묶음 크기 → D, bias 없음)와 자기 BN 채널로 받는다. Linear weight 합계는 P × D로 기준선의 Linear(P → D)와 같다.
- **뒤 층:** 11-13과 같다. 지름길 흐름을 member마다 하나씩 두고, 층의 전류를 네 흐름에 똑같이 더한다.
- **(나) `--neo_band stft`:** population neuron은 지금과 같다(member는 발화하지 않고 soma 하나가 가중 합해 발화, τ 4 / 8 / 16 / 32). 가장 낮은 묶음이 가장 느린 member(τ 32)로 간다. 11-13의 `freq`에서 입력 변환만 DCT → STFT로 바꾼 형태다.
- **(가) `--neo_band stft --neo_pop fire --pop_taus 2,2,2,2`:**
  - soma가 없다. unit마다 독립된 neuron 4개(pop LIF면 spikeDE LIF, pop f-LIF면 spikeDE f-LIF, 모두 τ 2)가 각자 자기 묶음의 전류로 발화하고 reset한다.
  - unit의 출력은 OR다(넷 중 하나라도 발화하면 1). 출력이 0/1로 남고 parameter가 늘지 않는다.
  - Neocortex의 embedding neuron과 층 neuron이 모두 이 구조다.
  - τ가 같으므로 묶음 i가 member i로 간다.
- **(가)의 통제 `--neo_band same --neo_pop fire --pop_taus 2,2,2,2` (fire_same):** (가)와 같은 구조에서 네 member가 모두 나누지 않은 token을 자기 Linear(P → D)로 받는다. (가)는 구조와 τ를 함께 바꾸므로, 이득이 주파수 입력에서 오는지 구조에서 오는지 가르려고 넣었다.
- parameter(기준선 대비): (나) +384(ETT) / +2,304(MIT-BIH), (가) −384 / −2,304(soma 가중치가 없어짐), fire_same +1,152 / +34,560.

**범위 (내가 정함):**
- **단방향만 돌린다.** 요청 3의 "단방향 대 양방향 중 좋은 것"은 이번 묶음에 넣지 않았다. 이유는 둘이다.
  - 지금 코드는 Neocortex MS와 양방향을 함께 쓰지 못한다. member별 흐름과 두 방향을 어떻게 합칠지 새로 정해야 한다.
  - 둘 중 고르는 것은 validation으로 해야 한다. MIT-BIH는 지금 학습 파일 전체로 학습해 validation이 없다.
  - 11-13 21:05에 사용자에게 알렸다. 이번 결과를 본 뒤 진행한다.
- STFT 창은 Hann이다(STFT의 표준이고, 큰 저주파 성분이 다른 칸으로 새는 것을 줄인다). 직사각형 창은 보지 않는다.
- (가)의 합치는 방식은 OR 하나다. 이어 붙이기(다음 층 입력 4D)는 parameter가 MIT-BIH에서 약 2배가 되어 넣지 않았다.
- (다)(soma 유지 + τ 통일)는 돌리지 않는다. neuron 1개와 같음을 계산으로 확인했다.
- 모델은 query pop LIF와 pop f-LIF, 과제는 ETT 네 칸(ETTh2·ETTm2 × H96·H720)과 MIT-BIH, seed 42 / 7 / 2026이다. 하이퍼파라미터는 기준선과 같다(탐색 없음, validation 선택 없음).
- run 수: 3 변형 × 2 neuron × (ETT 12 + MIT-BIH 3) = 90.

**코드 (기본값이면 기존과 같음):**
- `classification/neurons.py`: member별 전류 입력을 soma 없는 PopulationFLIF에도 허용한다.
- `classification/layers.py`:
  - `build_neo_neuron(..., pop_soma='lif' | 'none')`
  - `NeoNeuron.forward_branches`: neuron이 member spike D × K개를 내면 member 축으로 최댓값(OR)을 취한다.
- `classification/model.py`:
  - `band_edges`, `stft_member_order`, `stft_band_dims`, `stft_bands`
  - `BandEmbedding(in_dims=)`: member마다 입력 크기가 다를 수 있고, 입력을 member별 tensor 목록으로도 받는다.
  - `myModel`: `neo_band`에 `stft` 추가, `neo_pop {soma, fire}` 추가(`fire`는 `neo_band`가 있어야 함), `_tokens_mc`가 STFT 묶음을 member 순서로 만든다.
- `classification/config.py`: `--neo_band stft`, `--neo_pop {soma, fire}`, 폴더 접미사 `_pop<mode>`. `--pop_taus`가 기본값이 아니면 붙는 접미사 `_pt…`를 pop_lif에도 붙인다(기본값이면 폴더 이름이 그대로다).
- `classification/load_model.py`: `neo_pop` 전달.
- 실행 스크립트: `run_ett_dual.sh`, `run_mitbih4.sh`에 조건 `nsmt4q_pop_<lif|flif>_msn_<stft|fire_stft|fire_same>`를 넣었다. A 묶음 pool이 끝난 뒤(21:48)에 고쳤다.
- 새 파일: `classification/fw_identity_bandvar.py`(c59a), `classification/check_stft.py`(c59b–g), `classification/scripts/make_queue_stft.sh`(대기열 → `scripts/queues/stft-20261113.txt`, git 제외), `classification/summarize_stft.py`(판정표).
- 작업 순서: A 묶음 pool이 도는 동안(20:59–21:05)에는 저장소의 기존 파일을 고치지 않았다. 대기 중인 run이 바뀐 코드를 읽기 때문이다. 수정은 scratchpad의 코드 사본에서 하고 점검한 뒤, pool이 끝나고 A 결과를 commit 한 다음 저장소에 넣었다.

**점검 (fail-closed):**
- **c59a 이전 경로 비트 동일** (고친 뒤 117개 항목 모두 같음):
  - `fw_identity_ms.py` 28개(Neocortex MS가 없는 경로)
  - `fw_identity_band.py` 38개(기준선 msn 경로)
  - `fw_identity_bandvar.py` 51개: 11-13의 freq / same / rev 경로. **고치기 전 코드로** 저장했고 다시 돌려 결정적임을 확인했다. 내용은 pop LIF / pop f-LIF 새 model(MIT-BIH, ETTm2 H96)의 state_dict·학습 출력·기울기와 학습된 pop LIF checkpoint(MIT-BIH, ETTm2 H96, ETTh2 H96)의 시험 출력·`step_features`다.
  - 11-13의 `check_band.py`(371개)도 다시 통과한다.
- **c59b STFT:** `stft_bands`가 `torch.stft`(주기형 Hann, n_fft = P, hop = stride, 중심 맞춤 없음, orthonormal)와 차이 0이다(P 8, P 32). frame 수 = token 수, 묶음 크기 합 = P.
- **c59c soma 없는 neuron:** member별 전류를 주면 member spike가 따로 만든 neuron 4개(`lif` / `flif`, τ 2)에 그 전류를 넣은 것과 완전히 같고, 출력은 그 OR다(pop LIF, pop f-LIF).
- **c59d 연결** (hook; 새 model 학습 모드; 2 neuron × 3 크기 × 3 변형):
  - member의 τ와 soma 유무가 조건과 같다.
  - embedding Linear k의 입력이 의도한 묶음이다(`torch.stft`로 따로 계산한 값과 차이 1e-06 이하; (나)는 묶음 0 → member 3, (가)는 묶음 i → member i, fire_same은 원 token).
  - member 전류 = embedding BN 출력, 층 member 전류 = embedding member 전류 + Σ BN_j(차이 0).
  - (가)·fire_same: neuron이 D × 4개의 member spike를 내고 층 출력이 그 OR다. (나): neuron이 D개를 낸다.
  - spike는 0/1이고, query Linear는 마지막 Neocortex 층의 출력을 읽는다.
- **c59e parameter:** STFT 변형의 embedding Linear weight 수가 기준선과 같다(ETT 512, MIT-BIH 12,288). fire_same은 4배다.
- **c59f 기울기:** 모두 유한하고 embedding Linear 4개 모두에 0이 아닌 기울기가 간다.
- **c59g 모든 묶음이 쓰인다:** embedding BN의 gain을 4배로 올려 새 Neocortex가 발화하게 한 뒤, member 하나의 입력을 0으로 바꾸면 Neocortex spike가 바뀐다(18개 조합 모두, 네 member 모두). gain을 올린 것은 새로 만든 soma population이 침묵하기 때문이다(c55c·c57f·c58h에서 본 것).
- c59b–g 합계 232개 통과. 사본에서 한 번, 저장소에 넣은 뒤 한 번 돌렸다.
- **smoke** (1 epoch, seed 42; ETTh2 H96·ETTm2 H96·MIT-BIH × 6조건 = 18 run; RESULT 18, SKIP 0):
  - `logargs.txt`를 msn smoke run과 비교했다. 다른 것은 `neo_band`·`neo_pop`·`pop_taus`와 날짜·경로뿐이다.
  - run 폴더 이름은 가장 긴 것이 194자다(한도 255).
  - syops가 STFT embedding Linear 4개를 실수 곱셈(MAC)으로 세고, 합계가 기준선의 Linear와 같다(ETT 86.02 K).
  - (가)의 Neocortex neuron은 unit당 LIF 4개로 센다(`neuron_energy.csv`의 neuron 수가 D × 4).
  - `energy_recount_ett.py`가 12 run에서 MSE를 정확히 재현했고 점검을 통과했다.
  - energy(1 epoch, 참고; msn smoke 대비): ETT head 재계산 기준 (나) +0.7 ~ +1.7 %, (가) −10.1 ~ +1.2 %, fire_same −2.6 ~ +12.9 %. MIT-BIH 기록값 (나) +1.6 / +4.0 %, (가) +6.0 / −1.0 %, fire_same +25.8 / +15.5 %(pop LIF / pop f-LIF).
  - Neocortex 발화율(1 epoch, 참고): (나) 0.006–0.017(ETT), (가) member 기준 0.061–0.074, fire_same 0.076–0.100. msn smoke는 0.020–0.059였다.
  - run당 시간(1 epoch): ETTh2 33–38초, ETTm2 92–107초, MIT-BIH 35–36초.

**기준선과 참고 run (이미 있음, c59a로 경로가 같음을 확인):**
- 기준선: `flif-v1-ett-ms`·`flif-v1-mitbih-ms`의 `nsmt4q_pop_<lif|flif>_msn`.
- 참고: `flif-v1-ett-band`·`flif-v1-mitbih-band`의 `freq`(DCT 구간)와 `same`(원 신호 4번, soma 구조).
- 보고 전용 Spikformer식: `flif-v1-gen-ett`, `flif-v1-gen-mitbih`.

**판정 (사전 고정; 값이 빠지거나 중복되거나 유한하지 않으면 멈춤):**
- 비교 (neuron마다):
  - **S1** (나) − 기준선
  - **S2** (가) − 기준선
  - **S3** (가) − (나): 사용자가 요청한 비교
  - **S4** (가) − fire_same: (가) 구조 안에서 주파수 입력의 몫
  - 보고 전용: (나) − freq(STFT 대 DCT, 같은 구조), (나) − same, fire_same − 기준선(soma 없는 τ 2 구조만의 몫)
- 규칙은 11-08·11-13과 같다.
  - **ETT:** r = A / B − 1 (test MSE), 12쌍. 좋음: 평균 ≤ −1 %이고 8/12 낮음. 나쁨: 그 거울. 칸별 판정(±1 %, 2/3 seed)을 함께 적는다.
  - **MIT-BIH:** Δ = A − B의 test macro-F1(%p). 좋음: 평균 ≥ +0.5 %p이고 2/3 seed 양수. 나쁨: 그 거울.
  - **결론:** 두 neuron 모두 좋으면 "좋음", 한 neuron만이면 "neuron에 따라 다름(약함)", 둘 다 나쁘면 "나쁨", 나머지는 "차이 없음".
- **보고 전용:** MAE, validation L1, 발화율, energy(ETT는 head 재계산, MIT-BIH는 기록값), parameter, Spikformer식 대비, syops가 세지 않는 비용(지름길 덧셈, STFT 계산; OR는 논리 연산이라 값을 매기지 않음).

**읽는 법 (미리 적음):**

| 결과 | 뜻 | 다음 후보 |
|---|---|---|
| S2 좋음 + S4 좋음 | 주파수마다 다른 neuron을 두는 것이 이득이다 | 양방향 구현, validation으로 단방향과 비교 |
| S2 좋음 + S4 차이 없음 | 이득은 soma 없는 τ 2 구조에서 왔다. 주파수 입력의 이득이 아니다 | fire_same을 기준으로 볼지 사용자 결정 |
| S1 좋음 | STFT 묶음을 지금 구조에 넣는 것이 이득이다 | (나)를 기준으로 |
| S1 나쁨 (MIT-BIH) | 변환을 바꿔도 주파수 분해는 손해다. 원인은 변환 방식이 아니다 | 묶음별 BN을 공유하는 형태를 볼지 사용자 결정 |
| S1 차이 없음, (나) − freq 양수(MIT-BIH) | DCT 시험의 손해는 window 전체 변환 때문이었다 | — |
| S3 | (가)와 (나) 중 어느 구조가 나은가. 차이 없으면 energy가 낮은 쪽 | — |
| 모두 차이 없음 | 주파수 입력과 neuron 구조 변경은 이 과제들에서 이득이 없다 | 기준 model 유지 |

**사전 예상:**
- 정확도:
  - ETT는 S1–S4 모두 차이 없음(|R| < 1 %). Neocortex 쪽 변경이 ETT를 움직인 적이 없다. 11-13 시험에서 Neocortex가 거의 침묵해도(rho_neo 0.002) MSE가 그대로였다.
  - MIT-BIH S1 (나) − 기준선: 두 neuron 모두 음수이고 크기는 DCT 시험(−0.86 / −0.68 %p)보다 작다. 판정은 차이 없음(|Δ| < 0.5 %p). 확신이 낮다. 묶음별 BN이 작은 고주파 묶음을 키우는 것은 DCT 때와 같다.
  - MIT-BIH S2 (가) − 기준선, S3 (가) − (나): 차이 없음.
  - MIT-BIH S4 (가) − fire_same: 음수, 차이 없음.
- energy:
  - (나)는 기준선의 0.97–1.06배다(ETT head 재계산, MIT-BIH 기록값 모두). embedding 곱셈 수가 기준선과 같기 때문이다.
  - (가)는 fire_same보다 낮다(두 과제, 두 neuron 모두).
  - fire_same은 MIT-BIH에서 기준선보다 +10 % 이상이다.
- 발화율(ETT 네 칸 평균 rho_neo): (나)는 기준선보다 낮고, (가)·fire_same은 기준선보다 높다. (가)의 값은 member 기준이다.

**실행:**
- NSMT/에서 tmux `flif_stft`로 `bash scripts/gpu_pool2.sh nsmt_flif_v1/classification/scripts/queues/stft-20261113.txt 0,1,2,3`을 띄운다. 출력은 `nsmt_flif_v1/forecasting/results/flif-v1-ett-stft-pool.log`에 덧붙인다.
- 순서: pop LIF(ETTm2 H720 → ETTm2 H96 → MIT-BIH → ETTh2), 이어서 pop f-LIF를 같은 순서로 돌린다.
- 결과 줄: `forecasting/results/flif-v1-ett-stft/raw.txt`, `classification/results/flif-v1-mitbih-stft/raw.txt`.
- 끝나면 pool 기록을 두 suite의 `pool_runs.txt`로 복사하고, `energy_recount_ett.py --suite flif-v1-ett-stft`와 `summarize_stft.py`를 돌린다.
- pool이 도는 동안 저장소의 기존 코드와 실행 스크립트를 고치지 않는다.
- 끝나는 시각은 어림하지 않는다.

**한계:**
- (가)와 (나)는 두 가지가 함께 다르다(soma 유무, τ). 사용자가 정한 비교다. 둘을 따로 가르는 조합(soma 없음 + τ 4–32)은 돌리지 않는다.
- (가)는 τ 2라 Neocortex가 token 1–2개만 기억한다. "Neocortex = 긴 memory" 설명과 맞지 않는다. CinC(memory가 도움이 된 과제)는 이번에 보지 않는다.
- fire_same은 embedding parameter가 (가)의 4배다. S4의 차이에는 이 차이도 섞인다.
- OR로 합치면 어느 주파수의 neuron이 발화했는지가 뒤 층에 전달되지 않는다.
- STFT 계산 비용은 syops가 세지 않는다. 요약에서 따로 적는다(행렬 곱 상한 어림: ETT window당 0.056 µJ, MIT-BIH beat당 0.053 µJ).
- 묶음별 BN이 작은 묶음을 키운다(11-13과 같은 한계).
- 단방향만 본다. 기준선은 11-08/09에 학습했다(짝은 seed로만 맞춤). lr 등은 기준선 값 그대로다. seed 3개, 탐색 수준이다.

**not run (보류):** 양방향, (다), B 묶음(auxiliary loss), 직사각형 창, 묶음별 BN 공유.

**commit:** 이 항목과 위 코드·스크립트·점검 스크립트·smoke 결과를 commit 하고 `exp/nsmt-flif-neo`만 push 한 뒤 pool을 시작한다.

---

## 2026-11-14 01:26 KST — 결과: STFT 입력 시험, (가) soma 없는 population(τ 2) 대 (나) soma 있는 population(τ 4–32) (90 run) — **"좋음"은 어디에도 없다.** ETT는 S1–S4 모두 "차이 없음"이다(neuron별 R −0.44 ~ +0.05 %). MIT-BIH는 pop LIF에서 네 비교 모두 차이 없음이고, **pop f-LIF에서 (나)와 (가)가 모두 기준선보다 나쁘다**((나) −0.78 %p, (가) −0.63 %p, 둘 다 seed 0/3 양수). 그래서 S1·S2의 MIT-BIH 결론은 "neuron에 따라 다름(약함)"이다. (가) 대 (나)(S3)는 두 과제 모두 차이 없음이고, energy는 (가)가 낮다(ETT 0.98 / 0.90배, MIT-BIH 0.94 / 0.88배). (가) 구조 안에서 주파수 입력의 몫(S4)은 pop LIF +0.20 %p, pop f-LIF −0.69 %p("나쁨")로 이득이 없다. 변환을 DCT에서 STFT로 바꾸자 pop LIF의 MIT-BIH 손해는 줄었지만(−0.86 → −0.34 %p) pop f-LIF는 그대로다(−0.68 → −0.78 %p). 이 형태들은 쓰지 않고 기준 model(Neocortex MS)을 유지한다

**사전 고정:** 2026-11-13 22:05 항목, commit `330d43b9b`. 규칙·예상·읽는 법은 그 항목을 그대로 적용했다(바꾼 것 없음).

**목적:** 사용자 요청 11-13("[(가) + soma없는 pop]와 (나)를 동시에 구현 및 실험하고 비교해보자")을 Neocortex-MS query population(pop LIF / pop f-LIF)에서 시험한다. Neocortex 입력은 STFT(frame = token)의 주파수 4묶음이다.

**branch / base:** `exp/nsmt-flif-neo`, 학습 코드 = `330d43b9b`(90 run 모두 RESULT의 `sha=330d43b9b`). pool이 도는 동안 저장소의 코드와 실행 스크립트를 고치지 않았다.

**환경:** `/home/yschoi/.conda/envs/snn_recall/bin/python`, `LD_LIBRARY_PATH=/home/yschoi/.conda/envs/snn_recall/lib`, GPU 0–3(A6000), GPU 하나에 run 하나.

**실행:**
- NSMT/에서 tmux `flif_stft`: `bash scripts/gpu_pool2.sh nsmt_flif_v1/classification/scripts/queues/stft-20261113.txt 0,1,2,3 2>&1 | tee -a nsmt_flif_v1/forecasting/results/flif-v1-ett-stft-pool.log`
  - 대기열은 `classification/scripts/make_queue_stft.sh`가 만든다(git 제외).
  - 11-13 22:07:06 시작, 11-14 01:16:36 마지막 run 끝.
- 90/90 DONE, SKIP 0. RESULT는 ETT 72, MIT-BIH 18이다.
- run당 시간:

  | 과제 | 시간 (초) |
  |---|---|
  | ETTh2 H96 | 173–231 |
  | ETTh2 H720 | 178–283 |
  | ETTm2 H96 | 686–1,140 |
  | ETTm2 H720 | 594–665 |
  | MIT-BIH | 508–578 |

- pool 기록: 원본 `forecasting/results/flif-v1-ett-stft-pool.log`(`*.log`라 git 제외, 로컬)를 두 suite의 `pool_runs.txt`로 복사했다.
- energy: `cd nsmt_flif_v1/classification && python energy_recount_ett.py --suite flif-v1-ett-stft` → 72 run, "all checks passed"(다시 계산한 test MSE = 기록값, head 입력 0/1).
- 요약: `python summarize_stft.py` → `classification/results/flif-v1-stft-summary.md`
- pool 도중에 결과를 미리 읽지 않았다. 판정은 `summarize_stft.py`의 출력만 쓴다.

**판정 전 점검 (fail-closed, 모두 통과):**
- 키: ETT 72개(2 neuron × 3 변형 × 4칸 × 3 seed), MIT-BIH 18개. 빠짐과 중복이 없다.
- 값: 모든 지표가 유한하다. sha는 90/90 `330d43b9b`다. MIT-BIH는 18/18 `epochs_run=30`, `lr=0.01`, `aux=0`이다.
- `logargs.txt` 90개가 모두 조건과 같다.

  | 변형 | `neo_band` | `neo_pop` | `pop_taus` | run 수 |
  |---|---|---|---|---|
  | (나) stft | stft | soma | 4,8,16,32 | 30 |
  | (가) fire_stft | stft | fire | 2,2,2,2 | 30 |
  | fire_same | same | fire | 2,2,2,2 | 30 |

  - 공통: `neo_res ms`, `res_mode iand`, `hippo_xattn_mode query`, `hippo_T 4`, `neo_grad 1.0`, `neo_where both`, lr은 ETT 0.0005 / MIT-BIH 0.01. `pop_soma_init`은 pop LIF 0.5, pop f-LIF 1.0이다.
- parameter는 (칸, 변형) 안에서 같다.

  | 변형 | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | MIT-BIH |
  |---|---|---|---|---|---|
  | (나) stft | 175,928 | 1,134,392 | 184,944 | 1,143,408 | 1,233,192 |
  | (가) fire_stft | 175,416 | 1,133,880 | 184,176 | 1,142,640 | 1,228,584 |
  | fire_same | 176,952 | 1,135,416 | 185,712 | 1,144,176 | 1,265,448 |

  - `n_spiking_layers`는 ETTh2 10, ETTm2 11이다.
- `energy_recount.csv`는 72줄이고 모두 유한하다.

**결과 — ETT (test MSE, best-validation weight; r = A / B − 1, %; 칸 판정은 ±1 %·2/3 seed)**

| 비교 | neuron | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | R | A가 낮은 쌍 | 판정 | energy A/B |
|---|---|---|---|---|---|---|---|---|---|
| S1 (나) − 기준선 | pop LIF | −0.44 | +0.88 | −0.49 | −0.13 | −0.04 | 7/12 | 차이 없음 | 1.02 |
| S1 (나) − 기준선 | pop f-LIF | +0.54 | +0.70 | −1.00 | −0.10 | +0.04 | 9/12 | 차이 없음 | 1.02 |
| S2 (가) − 기준선 | pop LIF | −1.48 (칸: 좋음) | +0.50 | +0.03 | +0.10 | −0.21 | 7/12 | 차이 없음 | 1.00 |
| S2 (가) − 기준선 | pop f-LIF | −1.06 (칸: 좋음) | −0.19 | −0.54 | +0.08 | −0.43 | 5/12 | 차이 없음 | 0.92 |
| S3 (가) − (나) | pop LIF | −1.05 (칸: 좋음) | −0.36 | +0.52 | +0.23 | −0.16 | 6/12 | 차이 없음 | 0.98 |
| S3 (가) − (나) | pop f-LIF | −1.59 (칸: 좋음) | −0.83 | +0.46 | +0.18 | −0.44 | 6/12 | 차이 없음 | 0.90 |
| S4 (가) − fire_same | pop LIF | −0.66 | +0.19 | +0.66 | −0.01 | +0.05 | 5/12 | 차이 없음 | 0.91 |
| S4 (가) − fire_same | pop f-LIF | −0.37 | −0.76 | +0.01 | −0.08 | −0.30 | 9/12 | 차이 없음 | 0.92 |
| 보고 전용 (나) − freq (STFT 대 DCT) | pop LIF | +1.04 (칸: 나쁨) | −1.79 (칸: 좋음) | +0.38 | +0.21 | −0.04 | 4/12 | 차이 없음 | 0.92 |
| 보고 전용 (나) − freq (STFT 대 DCT) | pop f-LIF | +0.26 | −1.30 (칸: 좋음) | +0.34 | +0.17 | −0.13 | 6/12 | 차이 없음 | 0.93 |
| 보고 전용 (나) − same | pop LIF | −0.75 | +0.30 | −0.46 | +0.11 | −0.20 | 6/12 | 차이 없음 | 0.92 |
| 보고 전용 (나) − same | pop f-LIF | +1.61 (칸: 나쁨) | +0.05 | −0.90 | +0.03 | +0.20 | 7/12 | 차이 없음 | 0.93 |
| 보고 전용 fire_same − 기준선 | pop LIF | −0.81 | +0.31 | −0.62 | +0.11 | −0.25 | 8/12 | 차이 없음 | 1.09 |
| 보고 전용 fire_same − 기준선 | pop f-LIF | −0.69 | +0.59 | −0.55 | +0.16 | −0.12 | 6/12 | 차이 없음 | 1.00 |

- (가)는 ETTh2 H96 한 칸에서 두 neuron 모두 기준선보다 낮다(−1.48 / −1.06 %, 칸 판정 "좋음"). 나머지 세 칸은 차이가 없어 전체 판정은 "차이 없음"이다.
  - 그 칸에서도 통제(fire_same)와는 차이가 없다(S4 −0.66 / −0.37 %). fire_same도 그 칸에서 기준선보다 낮은 쪽이다(−0.81 / −0.69 %). 그래서 이 칸의 차이를 주파수 입력의 이득으로 읽을 수 없다.
  - 차이의 크기는 기준선의 seed 표준편차와 비슷하다(MSE 0.2931 ± 0.0045 → 0.2887, 0.2904 ± 0.0039 → 0.2873).
- DCT 시험에서 나빴던 ETTh2 H720은 STFT에서 기준선과 차이가 없다((나) +0.88 / +0.70 %; DCT는 +2.76 / +2.05 %).
- 네 칸 평균 validation L1은 (나)가 기준선보다 낮다(pop LIF 0.3606 대 0.3624, pop f-LIF 0.3605 대 0.3618). (가)는 0.3613 / 0.3618, fire_same은 0.3618 / 0.3620이다. test 평균에서는 (나)의 이득이 없다(DCT 때와 같은 모양이다).

**결과 — MIT-BIH (test macro-F1 %, 마지막 epoch weight, lr 0.01; Δ = A − B, %p)**

| 비교 | neuron | seed 42 / 7 / 2026 | 평균 Δ | 양수 seed | 판정 | energy A/B |
|---|---|---|---|---|---|---|
| S1 (나) − 기준선 | pop LIF | −0.24 / −0.36 / −0.41 | −0.34 | 0/3 | 차이 없음 | 1.05 |
| S1 (나) − 기준선 | pop f-LIF | −0.61 / −0.26 / −1.48 | −0.78 | 0/3 | 나쁨 | 1.05 |
| S2 (가) − 기준선 | pop LIF | +0.32 / −0.28 / −0.09 | −0.02 | 1/3 | 차이 없음 | 0.99 |
| S2 (가) − 기준선 | pop f-LIF | −0.31 / −0.09 / −1.50 | −0.63 | 0/3 | 나쁨 | 0.92 |
| S3 (가) − (나) | pop LIF | +0.55 / +0.08 / +0.32 | +0.32 | 3/3 | 차이 없음 | 0.94 |
| S3 (가) − (나) | pop f-LIF | +0.30 / +0.17 / −0.02 | +0.15 | 2/3 | 차이 없음 | 0.88 |
| S4 (가) − fire_same | pop LIF | +0.59 / +0.18 / −0.17 | +0.20 | 2/3 | 차이 없음 | 0.84 |
| S4 (가) − fire_same | pop f-LIF | −0.82 / −0.36 / −0.90 | −0.69 | 0/3 | 나쁨 | 0.85 |
| 보고 전용 (나) − freq (STFT 대 DCT) | pop LIF | +0.75 / +0.31 / +0.52 | +0.52 | 3/3 | 좋음 | 0.88 |
| 보고 전용 (나) − freq (STFT 대 DCT) | pop f-LIF | +0.07 / −0.11 / −0.25 | −0.10 | 1/3 | 차이 없음 | 0.89 |
| 보고 전용 (나) − same | pop LIF | −0.27 / −0.08 / −0.26 | −0.20 | 0/3 | 차이 없음 | 0.90 |
| 보고 전용 (나) − same | pop f-LIF | −0.51 / −0.49 / −0.58 | −0.52 | 0/3 | 나쁨 | 0.91 |
| 보고 전용 fire_same − 기준선 | pop LIF | −0.27 / −0.46 / +0.08 | −0.22 | 1/3 | 차이 없음 | 1.18 |
| 보고 전용 fire_same − 기준선 | pop f-LIF | +0.51 / +0.27 / −0.60 | +0.06 | 2/3 | 차이 없음 | 1.09 |

평균 F1(%)과 class별 F1(N / S / V / F / Q):

| 변형 | pop LIF | pop f-LIF | pop LIF class별 | pop f-LIF class별 |
|---|---|---|---|---|
| 기준선 (msn) | 92.16 | 92.27 | 99.2 / 85.8 / 96.0 / 80.7 / 99.0 | 99.3 / 85.7 / 96.1 / 81.2 / 99.1 |
| (나) stft | 91.82 | 91.48 | 99.2 / 84.3 / 96.0 / 80.8 / 98.8 | 99.2 / 83.5 / 95.9 / 80.1 / 98.9 |
| (가) fire_stft | 92.14 | 91.64 | 99.2 / 84.6 / 96.1 / 81.8 / 99.0 | 99.2 / 84.7 / 96.0 / 79.5 / 98.8 |
| fire_same | 91.94 | 92.33 | 99.2 / 85.4 / 96.1 / 80.1 / 98.9 | 99.3 / 86.0 / 96.1 / 81.2 / 99.0 |
| 참고: freq (11-13, DCT) | 91.29 | 91.58 | 99.1 / 83.3 / 95.6 / 79.6 / 98.8 | 99.2 / 84.2 / 95.8 / 79.9 / 98.8 |
| 참고: same (11-13) | 92.02 | 92.01 | 99.2 / 85.0 / 96.1 / 80.8 / 99.0 | 99.2 / 85.3 / 96.2 / 80.3 / 99.0 |

- STFT 묶음을 넣은 변형은 모두 S class가 떨어진다(pop LIF 85.8 → 84.3 / 84.6, pop f-LIF 85.7 → 83.5 / 84.7). DCT 때와 같은 class다.
- pop f-LIF의 "나쁨" 두 개(S1, S2)는 기준선의 seed 2026이 높은 것(92.76; 다른 두 seed는 92.04, 92.00)에 기댄다. 그 seed의 Δ가 −1.48 / −1.50 %p이고, 나머지 두 seed는 −0.61 / −0.26, −0.31 / −0.09 %p다. 판정은 규칙대로 "나쁨"으로 둔다.
- 기준선을 쓰지 않는 비교에서도 pop f-LIF는 주파수 묶음 쪽이 낮고 seed 셋이 고르다: (가) − fire_same −0.82 / −0.36 / −0.90, (나) − same −0.51 / −0.49 / −0.58 %p.

**결론 (사전 고정 규칙):**

| 비교 | 과제 | pop LIF | pop f-LIF | 결론 |
|---|---|---|---|---|
| S1 (나) − 기준선 | ETT | 차이 없음 | 차이 없음 | 차이 없음 |
| S1 (나) − 기준선 | MIT-BIH | 차이 없음 | 나쁨 | neuron에 따라 다름 (약함) |
| S2 (가) − 기준선 | ETT | 차이 없음 | 차이 없음 | 차이 없음 |
| S2 (가) − 기준선 | MIT-BIH | 차이 없음 | 나쁨 | neuron에 따라 다름 (약함) |
| S3 (가) − (나) | ETT | 차이 없음 | 차이 없음 | 차이 없음 |
| S3 (가) − (나) | MIT-BIH | 차이 없음 | 차이 없음 | 차이 없음 |
| S4 (가) − fire_same | ETT | 차이 없음 | 차이 없음 | 차이 없음 |
| S4 (가) − fire_same | MIT-BIH | 차이 없음 | 나쁨 | neuron에 따라 다름 (약함) |

"좋음"은 어디에도 없다.

**보고 전용 — 발화율(spike를 내는 비율)과 energy:**

| neuron | 변형 | ETT rho_neo | ETT rho_hippo | ETT energy µJ (head 재계산) | MIT-BIH rho_neo | MIT-BIH rho_hippo | MIT-BIH energy µJ (기록값) |
|---|---|---|---|---|---|---|---|
| pop LIF | 기준선 | 0.0328 | 0.0574 | 13.04 | 0.0587 | 0.1506 | 11.37 |
| pop LIF | (나) stft | 0.0169 | 0.0592 | 13.30 | 0.0650 | 0.1661 | 11.96 |
| pop LIF | (가) fire_stft | 0.0604 | 0.0602 | 12.99 | 0.0336 | 0.1549 | 11.29 |
| pop LIF | fire_same | 0.0770 | 0.0592 | 14.23 | 0.0624 | 0.1478 | 13.43 |
| pop f-LIF | 기준선 | 0.0371 | 0.0581 | 15.86 | 0.0757 | 0.1476 | 12.57 |
| pop f-LIF | (나) stft | 0.0208 | 0.0619 | 16.14 | 0.0880 | 0.1621 | 13.19 |
| pop f-LIF | (가) fire_stft | 0.0567 | 0.0592 | 14.57 | 0.0286 | 0.1538 | 11.57 |
| pop f-LIF | fire_same | 0.0673 | 0.0604 | 15.80 | 0.0535 | 0.1461 | 13.67 |

- rho_neo는 Neocortex neuron의 발화율이다. (가)·fire_same의 값은 member(unit당 4개) 기준이다.
- ETT: (나)는 Neocortex 발화가 기준선의 절반쯤이고, (가)·fire_same은 기준선의 1.5–2.3배다. 칸별로는 예외가 있다((나) pop f-LIF ETTh2 H720 0.0216 대 기준선 0.0194, (가) ETTm2 H96 0.0503 / 0.0486 대 기준선 0.0537 / 0.0576).
- MIT-BIH: (가)는 Neocortex 발화가 기준선의 절반쯤이거나 그 아래다(pop LIF 0.034 대 0.059, pop f-LIF 0.029 대 0.076). (가)의 seed 6개 값이 모두 같은 neuron 기준선의 가장 낮은 seed보다 낮다. (나)는 평균이 기준선보다 높다(0.065 대 0.059, 0.088 대 0.076).
- ETT의 head 입력 발화율은 모든 변형이 0.067–0.070으로 같다.
- energy(기준선 대비):

  | 변형 | ETT pop LIF (칸별) | ETT pop f-LIF (칸별) | MIT-BIH pop LIF | MIT-BIH pop f-LIF |
  |---|---|---|---|---|
  | (나) stft | 1.01–1.03 | 1.01–1.03 | 1.05 | 1.05 |
  | (가) fire_stft | 0.97–1.01 | 0.89–0.94 | 0.99 | 0.92 |
  | fire_same | 1.06–1.13 | 0.96–1.03 | 1.18 | 1.09 |

  - (가) / fire_same은 ETT 칸별 0.90–0.93, MIT-BIH 0.84 / 0.85다.
- syops가 세지 않는 비용(따로 적음, 위 energy에 없음):
  - 지름길 덧셈: ETT 0.058 µJ(기준선 0.015), MIT-BIH 0.030 µJ(기준선 0.008)
  - STFT 계산((나)·(가), 행렬 곱 상한 어림): ETT window당 0.056 µJ, MIT-BIH beat당 0.053 µJ
  - 이 둘을 더해도 (가)의 pop f-LIF는 기준선보다 낮다(ETT 14.57 + 0.11 대 15.86 + 0.015, MIT-BIH 11.57 + 0.08 대 12.57 + 0.008). (가)의 pop LIF는 기준선과 거의 같아진다(ETT 13.10 대 13.06, MIT-BIH 11.37 대 11.38).

**보고 전용 — Spikformer식(`flif-v1-gen-ett`, `flif-v1-gen-mitbih`) 대비:**

| model | ETT R | A가 낮은 쌍 | ETT 판정 | ETT energy 비 | MIT-BIH Δ | MIT-BIH 판정 |
|---|---|---|---|---|---|---|
| pop LIF 기준선 | −0.12 % | 6/12 | 차이 없음 | 1.25 | −0.07 %p | 차이 없음 |
| pop LIF (나) stft | −0.18 % | 7/12 | 차이 없음 | 1.27 | −0.40 %p | 차이 없음 |
| pop LIF (가) fire_stft | −0.35 % | 6/12 | 차이 없음 | 1.24 | −0.08 %p | 차이 없음 |
| pop LIF fire_same | −0.39 % | 8/12 | 차이 없음 | 1.36 | −0.28 %p | 차이 없음 |
| pop f-LIF 기준선 | −0.21 % | 6/12 | 차이 없음 | 1.51 | +0.04 %p | 차이 없음 |
| pop f-LIF (나) stft | −0.19 % | 6/12 | 차이 없음 | 1.54 | −0.74 %p | 나쁨 |
| pop f-LIF (가) fire_stft | −0.65 % | 9/12 | 차이 없음 | 1.39 | −0.58 %p | 나쁨 |
| pop f-LIF fire_same | −0.34 % | 5/12 | 차이 없음 | 1.51 | +0.11 %p | 차이 없음 |

Spikformer식보다 "좋음"인 변형은 없다.

**사전 예상 대조:**

| 예상 | 결과 | 맞음 / 틀림 |
|---|---|---|
| ETT: S1–S4 모두 차이 없음(\|R\| < 1 %) | neuron별 R 8개가 −0.44 ~ +0.05 %, 결론 모두 차이 없음 | 맞음 |
| MIT-BIH S1: 두 neuron 모두 음수, 크기는 DCT 때(−0.86 / −0.68 %p)보다 작음, 판정 차이 없음 (확신 낮음) | pop LIF −0.34 %p(음수, 더 작음, 차이 없음). pop f-LIF −0.78 %p(음수이지만 DCT 때보다 크고 "나쁨") | pop LIF 맞음, **pop f-LIF 틀림** |
| MIT-BIH S2: 차이 없음 | pop LIF −0.02 %p 차이 없음, pop f-LIF −0.63 %p "나쁨" | pop LIF 맞음, **pop f-LIF 틀림** |
| MIT-BIH S3: 차이 없음 | +0.32 / +0.15 %p, 차이 없음 | 맞음 |
| MIT-BIH S4: 음수, 차이 없음 | pop LIF +0.20 %p(차이 없음이지만 부호가 반대), pop f-LIF −0.69 %p "나쁨" | **두 neuron 모두 틀림**(pop LIF는 부호, pop f-LIF는 판정) |
| energy: (나)는 기준선의 0.97–1.06배 | ETT 칸별 1.01–1.03, MIT-BIH 1.05 / 1.05 | 맞음 |
| energy: (가)는 fire_same보다 낮음 | ETT 0.90–0.93, MIT-BIH 0.84 / 0.85 | 맞음 |
| energy: fire_same은 MIT-BIH에서 기준선보다 +10 % 이상 | pop LIF +18 %, pop f-LIF +9 % | pop LIF 맞음, **pop f-LIF 틀림** |
| ETT 네 칸 평균 rho_neo: (나) < 기준선 < (가)·fire_same | pop LIF 0.0169 < 0.0328 < 0.0604 / 0.0770, pop f-LIF 0.0208 < 0.0371 < 0.0567 / 0.0673 | 맞음 |

- 결론 단위로 세면 비교 × 과제 8칸 중 5칸이 맞았다(ETT 4칸과 MIT-BIH S3). 틀린 3칸(MIT-BIH S1·S2·S4)은 모두 pop f-LIF가 "나쁨"으로 나온 데서 왔다.
- pop f-LIF가 주파수 묶음에서 손해를 본다는 것은 예상하지 못했다. DCT 시험에서도 pop f-LIF는 freq − same이 −0.43 %p였는데, 문턱(0.5) 아래라 "차이 없음"으로 읽고 넘어갔다.

**읽는 법 적용 (미리 적은 표):**
- **S2 "좋음" 없음, S4 "좋음" 없음:** "주파수마다 다른 neuron을 두는 것이 이득이다"는 성립하지 않는다. 양방향 구현으로 넘어가는 조건(S2 좋음 + S4 좋음)이 충족되지 않았다.
- **S1:** MIT-BIH에서 pop f-LIF만 "나쁨"이다.
  - pop f-LIF: "변환을 바꿔도 주파수 분해는 손해다"가 해당한다. (나) − freq가 −0.10 %p로, STFT로 바꿔도 DCT 때와 같다.
  - pop LIF: "S1 차이 없음, (나) − freq 양수"가 해당한다. (나) − freq가 +0.52 %p(3/3)다. pop LIF에서는 DCT 시험 손해의 일부가 window 전체를 쓰는 변환에서 왔다고 읽을 수 있다. 다만 (나)도 기준선보다 낮은 쪽이다(−0.34 %p, 0/3).
- **S3 "차이 없음":** (가)와 (나)는 정확도가 같다. 미리 적은 대로 energy가 낮은 쪽은 (가)다. 그러나 (가)는 기준선보다 좋지 않으므로 바꿀 이유가 없다.
- **fire_same − 기준선 "차이 없음"(보고 전용):** soma를 없애고 τ를 2로 줄인 구조만으로는 정확도가 바뀌지 않는다. energy는 더 든다(pop LIF +9 % ETT, +18 % MIT-BIH).
- **결정:** `--neo_band stft`, `--neo_pop fire`는 기본값으로 두지 않는다. 기준 model은 Neocortex MS(`msn`) 그대로다. 코드는 선택지로 남긴다(기본값이면 비트 단위로 같다, c59a).

**이 결과가 말하는 것 (두 시험을 합쳐):**
- 주파수로 나눈 입력을 population의 member마다 넣는 형태는 변환(DCT, STFT) 두 가지와 neuron 구조(soma 있음, soma 없음) 두 가지 모두에서 기준선보다 좋지 않았다. 과제는 ETT 네 칸과 MIT-BIH다.
- MIT-BIH에서 pop f-LIF는 주파수 묶음을 받은 세 경우 모두 같은 구조의 통제보다 낮다(DCT −0.43, STFT soma −0.52, STFT soma 없음 −0.69 %p).

**이 결과가 말하지 않는 것:**
- pop f-LIF만 손해를 보는 이유는 가리지 못했다(확인한 것이 없다).
- 양방향 Neocortex는 돌리지 않았다. 단방향 결과만으로 양방향의 결과를 말할 수 없다.
- (가)는 soma 유무와 τ가 함께 다르다. 둘 중 어느 쪽의 효과인지는 가르지 않았다.
- CinC(memory가 도움이 된 과제)에서 τ 2인 (가)가 어떤지는 보지 않았다.

**한계:** 사전 고정 항목의 한계가 그대로다((가)와 (나)는 두 가지가 함께 다름, fire_same의 embedding parameter가 4배, OR로 합쳐 주파수 구분이 뒤 층에 전달되지 않음, STFT 비용 별도, 묶음별 BN의 증폭, 단방향만, 기준선은 다른 날 학습, lr 그대로, seed 3개, 탐색 수준). 추가로 pop f-LIF 기준선의 seed 2026이 높아 S1·S2의 pop f-LIF 판정이 그 seed에 기댄다.

**not run (보류):** 양방향 Neocortex, (다)(soma 유지 + τ 통일; neuron 1개와 같음을 계산으로 확인), B 묶음(auxiliary loss), C 묶음, 직사각형 창, 묶음별 BN 공유, soma 없음 + τ 4–32.

**결과 파일 (Git):**
- `nsmt_flif_v1/forecasting/results/flif-v1-ett-stft/{raw.txt, pool_runs.txt, energy_recount.csv}`
- `nsmt_flif_v1/classification/results/flif-v1-mitbih-stft/{raw.txt, pool_runs.txt}`
- `nsmt_flif_v1/classification/results/flif-v1-stft-summary.md`

**로컬에만 둔 것:** `nsmt_flif_v1/forecasting/log/flif-v1-ett-stft/`, `nsmt_flif_v1/classification/log/flif-v1-mitbih-stft/`(checkpoint, TensorBoard, `logargs.txt` 등), pool 원본 로그.

**다음:** 사용자 결정을 기다린다. 남아 있는 후보는 양방향 Neocortex(이번 결과로는 진행 조건이 충족되지 않음), B 묶음(auxiliary loss)이다.

**commit / tag:** 이 항목과 결과 파일을 commit 하고 annotated tag `exp/nsmt-flif-neo-20261114-stft`(학습이 끝난 묶음, snapshot 아님)를 붙인다. `exp/nsmt-flif-neo`와 이 tag만 push 한다.

---

## 2026-11-16 22:51 KST — 사전 고정 + 구현: ETT 입력 길이 시험, 입력 336 (사용자 결정 11-16) — 질문은 "token이 많아지면 기준 model(Neocortex MS query population)과 Spikformer식의 격차가 커지는가"이다. 입력을 96 sample(token 24개)에서 336 sample(token 84개)로 늘리고, 다른 설정은 그대로 둔다. Spikformer식, 기준 model(pop LIF / pop f-LIF), 기준 model의 통제 2개(memory 끔, 순서 섞기)를 ETT 네 칸 × seed 3으로 돌린다. 입력 336이 84 run, 통제의 입력 96 기준값이 48 run이다. 통제 2개는 Neocortex MS 경로에 없어서 새로 넣었다. 이전 경로 117개 항목이 비트 단위로 같고, 점검 c60b–f 98개 통과, smoke 22/22

**직전 commit:** `91d3b2d93` (STFT 결과, tag `exp/nsmt-flif-neo-20261114-stft`).

**사용자 요청 (11-16, 원문):**
- "그러면 분석 결과를 바탕으로 너가 제안하는 다음 방향성은 무엇이야?"
- 내 제안(1. ETT 입력 길이 시험: 96 → 336 → 720, 기준 model·Spikformer식·memory를 끈 통제를 같은 길이에서 비교; 2. anomaly detection 앞단 결정; 3. auxiliary loss는 MIT-BIH에서만 작게)에 대한 답: "1번을 진행해보자. 우선 입력길이를 336으로 보고 나서 720을 확인해보자."

**제안의 근거 (11-16에 사용자에게 말한 것):**
- 11-04 이후 Neocortex나 head를 바꾼 묶음(head H2 / H6, membrane shortcut, DCT 구간, STFT × soma 있음 / 없음)이 ETT와 MIT-BIH에서 모두 "차이 없음" 또는 "나쁨"이었다.
- 이 model이 Spikformer식보다 좋았던 과제는 CinC뿐이고, 그 이득은 대부분 token 순서를 쓰는 데서 왔다(11-03).
- Neocortex가 읽는 token 수가 과제마다 다르다: CinC 117개, ETT 24개(입력 96), MIT-BIH 11개.
- "token 수가 적어서 이득이 없다"는 가설이다. 10-28 분석은 ETT에서 memory가 쓰이지만 도움이 안 된다는 것까지만 말한다.

**범위:**
- ETT 범위(사용자 결정 12: ETTh2 + ETTm2, H96 / H720)는 그대로다. 입력 길이라는 축을 사용자 결정 11-16으로 더했다.
- 이번 묶음은 입력 336이다. 입력 720은 이 결과를 기록한 뒤 따로 사전 고정한다.
- 바꾸는 것은 `--seq_len` 하나다. patch 8, stride 4, embedding 차원, head 수, layer 수, lr, batch, epoch 수, patience 10, L1 손실, seed 42 / 7 / 2026은 입력 96 때와 같다. 길이별로 다시 고르지 않는다.
- 입력이 길어지면 함께 바뀌는 것(모든 model에 똑같이):
  - token 수: 24 → 84.
  - head: Linear(N × D → H)라서 입력 크기가 1,536 → 5,376이 된다.
  - 학습 window 수: 240개 줄어든다(ETTh2 H96 8,449 → 8,209, ETTm2 H96 34,369 → 34,129).
  - validation·test의 window 수와 예측 대상은 그대로다(c60c).

**model과 통제:**

| 이름 | 조건 | 뜻 |
|---|---|---|
| Spikformer식 | `spk_ssa` | Neocortex 없음 |
| 기준 model | `nsmt4q_pop_<lif\|flif>_msn` | query population + Neocortex MS (11-13 사용자 결정) |
| memory 끔 (nomem) | `…_msn_nomem` (`--neo_memoryless`) | token마다 Neocortex를 한 step짜리로 따로 통과시킨다. 상태가 다음 token으로 넘어가지 않는다 |
| 순서 섞기 (nshuf) | `…_msn_nshuf` (`--neo_shuffle`) | Neocortex가 token을 섞인 순서로 읽고 출력은 원래 자리로 되돌린다. 상태는 넘어가지만 그 이력이 과거가 아니다. Hippocampus는 원래 순서를 본다. 학습 때는 표본마다 무작위 순열, 평가 때는 고정 순열 하나다 |

- 통제 2개는 11-03 CinC 묶음에서 쓴 것과 같은 정의다. 그때는 Neocortex MS가 없는 model이었다.
- parameter는 기준 model과 통제가 같다(c60b).

**run:**

| suite | 입력 | 조건 | run |
|---|---|---|---|
| `flif-v1-ett-len336` | 336 | Spikformer식 + 기준 model 2 + 통제 4 = 7조건 × 4칸 × seed 3 | 84 |
| `flif-v1-ett-len96ctl` | 96 | 통제 4조건 × 4칸 × seed 3 | 48 |

- 입력 96의 기준값은 이미 있다: Spikformer식 `flif-v1-gen-ett`(10-27), 기준 model `flif-v1-ett-ms`(11-08/09). 그 경로가 지금 코드와 같음은 c60a로 확인했다.
- 합계 132 run. 순서는 주 비교(Spikformer식 + 기준 model, 입력 336) 36 run → 통제(입력 336) 48 run → 통제(입력 96) 48 run이다. 각 묶음 안에서는 ETTm2가 먼저다.

**코드 (기본값이면 기존과 같음):**
- `classification/model.py`:
  - `--neo_res ms`와 `--neo_memoryless` / `--neo_shuffle`를 함께 쓸 수 있게 했다(전에는 구현 안 됨 오류). `--neo_band`와는 여전히 함께 쓸 수 없다.
  - `neo_forward`: memory 끔과 순서 섞기 분기 안에서 `neo_res ms`이면 지름길 경로(embedding 전류에서 시작하는 흐름)를 그대로 쓴다. MS가 없을 때의 분기는 글자 그대로 남아 있다.
- `forecasting/scripts/run_ett_dual.sh`: 환경 변수 `SEQ`(기본 96 → `--seq_len`), 조건 `nsmt4q_pop_<lif|flif>_msn_<nomem|nshuf>`, RESULT 줄에 `seq_len=`.
- `forecasting/scripts/run_ett_mixer.sh`(Spikformer식): 환경 변수 `SEQ`, RESULT 줄에 `seq_len=`.
- 새 파일:
  - `classification/check_len.py` (c60b–f)
  - `classification/scripts/make_queue_len.sh <336|720>` (대기열 → `scripts/queues/len<SEQ>-20261116.txt`, git 제외)
  - `classification/summarize_len.py` (판정표)
- 고칠 때 pool이 돌고 있지 않았다. smoke가 도는 동안에는 새 파일만 만들었다.

**점검 (fail-closed):**
- **c60a 이전 경로 비트 동일:** `fw_identity_ms.py` 28개, `fw_identity_band.py` 38개, `fw_identity_bandvar.py` 51개가 모두 수정 전 기준과 같다(117개).
- **c60b 크기** (ETTh2 H96, ETTm2 H720 × Spikformer식·기준 model·통제 × 입력 96 / 336 / 720):
  - token 수 24 / 84 / 180, head 입력 = N × D, 출력 [B, H, C]가 유한하다.
  - 기준 model·nomem·nshuf의 parameter 이름과 모양이 길이마다 같다.
- **c60c data** (네 칸):
  - validation·test window 수가 세 길이에서 같다(ETTh2 H96 2,785 / 2,785, ETTh2 H720 2,161, ETTm2 H96 11,425, ETTm2 H720 10,801).
  - window i의 예측 대상이 세 길이에서 같고, 긴 입력의 마지막 96 sample이 입력 96의 window와 같다(칸·split마다 6개 window, 처음과 끝 포함).
  - 그래서 길이가 다른 run의 test MSE를 같은 대상 위에서 비교할 수 있다.
- **c60d memory 끔 + MS** (평가 모드, 학습된 기준 model의 weight, ETTh2 H96·ETTm2 H96 × 2 neuron):
  - 한 token을 바꿔도 다른 23개 token의 Neocortex 출력이 그대로다. 기억이 있는 기준 model에서는 뒤 token 194–1,131곳이 바뀐다.
  - token i의 출력이 기준 model에 그 token 하나만 넣은 것과 같다(다른 곳 0).
- **c60e 순서 섞기 + MS** (같은 조건):
  - 평가용 순열이 24개 token의 순열이고 항등이 아니다.
  - 출력이 "기준 model에 순열된 token을 넣고 되돌린 것"과 같다(다른 곳 0).
  - 기준 model이 발화하는 네 경우 모두 순서를 섞으면 Neocortex 출력이 달라진다.
- **c60f 기울기** (학습 모드, 입력 336, 새 model): 모두 유한하다. Hippocampus와 head에 0이 아닌 기울기가 가고, 순서 섞기는 Neocortex embedding에도 간다.
- c60b–f 합계 98개 통과.
- **점검에서 본 것 (학습된 기준 model, 입력 96, 판정에 쓰지 않음):**
  - memory를 끄면 pop LIF의 Neocortex 발화율이 0.0000이다(pop f-LIF 0.0004 / 0.0026). member의 τ가 4–32라서 한 step으로는 문턱에 닿지 않는다.
  - ETTh2 H96 pop LIF는 순서를 섞거나 memory를 꺼도 예측값이 기준 model과 완전히 같다(차이 0). 이 칸에서는 학습된 model의 출력이 Neocortex에 의존하지 않는다. 11-13 c58h에서 본 것(attention neuron이 발화하지 않음)과 같은 현상이다.
- **smoke** (1 epoch, seed 42, 22 run; RESULT 22, SKIP 0):

  | 묶음 | run |
  |---|---|
  | 입력 336: 7조건 × ETTh2 H96·ETTm2 H96, pop f-LIF 기준 model ETTm2 H720 | 15 |
  | 입력 720: pop f-LIF 기준 model ETTh2 H720 (가능한지 확인) | 1 |
  | 입력 96 (`SEQ` 없이): pop LIF 기준 model, Spikformer식, 통제 4조건, ETTh2 H96 | 6 |

  - `SEQ` 없이 돌린 pop LIF 기준 model의 1 epoch test MSE가 11-08 smoke(`smoke-ms-ett-20261108`)와 같다(0.286664). 실행 스크립트의 기본 경로가 바뀌지 않았다.
  - `logargs.txt`를 입력 96의 본 run과 비교했다. 다른 것은 `seq_len`(336 / 720)과 통제 옵션(`neo_memoryless` / `neo_shuffle`)뿐이다(경로·날짜·epoch 수, 그리고 기준 run 뒤에 생긴 옵션의 기본값 제외).
  - `energy_recount_ett.py`가 22 run에서 MSE를 정확히 재현했고 점검을 통과했다.
  - parameter(입력 336): ETTh2 H96 Spikformer식 539,256 / 기준 model 545,144, ETTm2 H96 544,752 / 555,120, ETTm2 H720 기준 model 3,909,744. 입력 96은 169,656 / 175,544(ETTh2 H96)다.
  - 1 epoch 시간(초):

    | 칸, 입력 | Spikformer식 | nomem | 기준 model | nshuf |
    |---|---|---|---|---|
    | ETTh2 H96, 336 | 28 | 30–48 | 66–98 | 102–282 |
    | ETTm2 H96, 336 | 84 | 96–97 | 312–350 | 305–311 |
    | ETTm2 H720, 336 | — | — | 484 (pop f-LIF) | — |
    | ETTh2 H720, 720 | — | — | 218 (pop f-LIF) | — |
    | ETTh2 H96, 96 | 22 | 29–36 | 39 | 32–44 |

  - energy(1 epoch, head 재계산, 참고): 입력 336에서 Spikformer식 31.7 / 34.7 µJ, pop LIF 기준 model 39.8 / 46.3 µJ, pop f-LIF 기준 model 50.3 / 62.2 µJ(ETTh2 H96 / ETTm2 H96).
  - Neocortex 발화율(1 epoch, 입력 336, 참고): 기준 model 0.052–0.091, nshuf 0.018–0.039, nomem pop LIF 0.0001–0.0002, nomem pop f-LIF 0.003–0.005.
- **요약 스크립트 시험:** 입력 96 run을 복사해 만든 가짜 suite로 `summarize_len.py`를 돌렸다. 넣어 둔 차이를 판정이 그대로 잡고, `seq_len`이 틀린 줄이나 빠진 줄이 있으면 멈춘다.

**판정 (사전 고정; 값이 빠지거나 중복되거나 유한하지 않으면 멈춤):**
- 규칙은 11-08 이후와 같다. r = A / B − 1 (test MSE), 칸 × seed 12쌍. 좋음: 평균 ≤ −1 %이고 8/12 낮음. 나쁨: 그 거울. 칸별 판정(±1 %, 2/3 seed)을 함께 적는다. 결론은 두 neuron 모두 좋으면 "좋음", 한 neuron만이면 "neuron에 따라 다름(약함)", 둘 다 나쁘면 "나쁨", 나머지는 "차이 없음".
- **L1 (주 비교):** 기준 model − Spikformer식, 입력 336. 입력 96의 값(pop LIF −0.12 %, pop f-LIF −0.21 %, 둘 다 차이 없음)을 나란히 적는다.
- **L2 격차의 변화:** 쌍마다 g = r(336) − r(96) (%p). 커짐: 평균 ≤ −1이고 8/12 음수. 줄어듦: 그 거울. 나머지는 "변화 없음".
- **L3 통제:** 기준 model − nshuf(순서의 몫), 기준 model − nomem(memory의 몫)을 입력 96과 336에서 각각 본다. nshuf − nomem은 보고 전용이다.
- **L4 (보고 전용):** 각 model의 입력 336 − 입력 96(같은 예측 대상). 긴 입력이 그 model에 도움이 되는가.
- **보고 전용:** MAE, validation L1, 발화율, energy(head 재계산)와 Spikformer식 대비 비율, parameter, run 시간.

**읽는 법 (미리 적음):**

| 결과 | 뜻 | 다음 |
|---|---|---|
| L1 좋음 + L2 커짐 | token이 많아지면 기준 model이 Spikformer식보다 좋아진다 | 입력 720으로 같은 방향인지 확인 |
| 위 + L3 순서 좋음 | 그 이득은 Neocortex가 token 순서를 쓰는 데서 온다 (CinC와 같은 설명) | — |
| 위 + L3 순서·memory 차이 없음 | 이득은 있지만 Neocortex의 memory·순서로 설명되지 않는다 | 원인을 따로 봐야 함 |
| L1 차이 없음, L2 변화 없음 | 입력 336에서도 격차가 없다. "token 수가 적어서"라는 가설을 지지하지 않는다 | 입력 720은 사용자 계획대로 확인 |
| L1 나쁨 또는 L2 줄어듦 | 긴 입력에서 기준 model이 더 불리하다 | 720 진행 여부를 사용자에게 묻는다 |
| L4 나쁨 (어느 model이든) | 이 설정에서는 긴 입력이 그 model에 손해다 (head가 커져 과적합일 수 있음) | L1·L2 해석에 한계로 적는다 |

**사전 예상:**
- L1 (입력 336): 두 neuron 모두 차이 없음(|R| < 1 %). 확신은 중간이다. ETT에서 Neocortex 쪽 변경이 MSE를 움직인 적이 없고, 학습된 model의 출력이 Neocortex에 의존하지 않는 칸도 있다.
- L2: 두 neuron 모두 변화 없음.
- L3: 입력 96과 336 모두, 순서·memory 둘 다 차이 없음.
- L4: Spikformer식과 기준 model 모두 "좋음"(긴 입력이 도움). ETTm2 두 칸은 낮아지고, ETTh2는 H96이 차이 없음, H720은 방향을 모르겠다. 확신이 낮다.
- energy(head 재계산): 모든 model이 입력 336에서 입력 96의 3.0–4.0배다. 기준 model / Spikformer식 비율은 pop LIF 1.15–1.40(입력 96: 1.25), pop f-LIF 1.40–1.90(입력 96: 1.51)이다.
- nomem pop LIF의 Neocortex는 끝까지 학습해도 거의 침묵한다(네 칸 평균 rho_neo < 0.005, 두 길이 모두).

**실행:**
- NSMT/에서 tmux `flif_len336`으로 `bash scripts/gpu_pool2.sh nsmt_flif_v1/classification/scripts/queues/len336-20261116.txt 0,1,2,3`을 띄운다(GPU 하나에 run 하나). 출력은 `nsmt_flif_v1/forecasting/results/flif-v1-ett-len336-pool.log`에 덧붙인다.
- 결과 줄: `forecasting/results/flif-v1-ett-len336/raw.txt`, `forecasting/results/flif-v1-ett-len96ctl/raw.txt`.
- 끝나면 pool 기록을 두 suite의 `pool_runs.txt`로 복사하고, 두 suite에 `energy_recount_ett.py`를, 이어서 `summarize_len.py --lens 336`을 돌린다.
- pool이 도는 동안 저장소의 기존 코드와 실행 스크립트를 고치지 않는다.
- 끝나는 시각은 어림하지 않는다.

**한계:**
- 하이퍼파라미터를 입력 96 값 그대로 쓴다. 입력 336에 맞는 lr이나 크기가 model마다 다를 수 있다. 모든 model에 같은 조건이지만 길이별 최선끼리의 비교는 아니다.
- 입력이 길어지면 head도 커진다. "긴 입력의 효과"에는 head parameter가 늘어난 효과가 섞인다(모든 model에 똑같이).
- patch 8·stride 4를 그대로 둔다. token을 늘리는 다른 방법(같은 입력에 더 작은 patch)은 보지 않는다.
- memory 끔 통제는 pop LIF에서 "Neocortex 침묵"과 구분되지 않는다(점검에서 발화율 0).
- 순서 섞기의 평가는 고정 순열 하나를 쓴다.
- 입력 96의 기준값은 다른 날 학습했다(Spikformer식 10-27, 기준 model 11-08/09). 짝은 seed로만 맞춘다.
- 과제는 ETT뿐이다. seed 3개, 탐색 수준이다.
- energy는 입력이 길어지면 모든 model에서 크게 늘어난다. 정확도만 보는 비교가 아니도록 함께 적는다.

**not run (보류):** 입력 720(이 결과 뒤 따로 사전 고정), 길이별 하이퍼파라미터 탐색, 더 작은 patch, MIT-BIH·CinC의 입력 길이, 양방향 Neocortex, auxiliary loss, anomaly detection.

**commit:** 이 항목과 위 코드·스크립트·점검 스크립트·smoke 결과를 commit 하고 `exp/nsmt-flif-neo`만 push 한 뒤 pool을 시작한다.

---

## 2026-11-17 10:40 KST — 결과: ETT 입력 길이 시험, 입력 336 (132 run) — **"token이 많아지면 기준 model과 Spikformer식의 격차가 커진다"는 확인되지 않았다.** 격차의 변화(L2)는 두 neuron 모두 "변화 없음"이다. 입력 336에서의 주 비교(L1)는 pop LIF가 차이 없음(R −0.71 %, 10/12쌍 낮음), pop f-LIF가 "좋음"(R −1.57 %, 8/12쌍 낮음)이라 결론은 "neuron에 따라 다름(약함)"이다. pop f-LIF의 "좋음"은 ETTh2 H96 한 칸(−4.48 %)에 기대는데, 그 칸은 입력 336에서 Spikformer식의 seed 편차가 커진 칸이다(표준편차 / 평균 0.43 % → 4.10 %). 그 칸을 빼면 −0.60 %(5/9쌍)다. Neocortex의 memory와 순서의 몫(L3)은 두 길이 모두 "차이 없음"이고, memory를 끈 통제와 순서를 섞은 통제도 Spikformer식 대비 같은 크기의 차이를 보인다. 긴 입력 자체는 일곱 model 모두에서 MSE를 낮췄다(L4, R −2.45 ~ −3.92 %). 다만 MAE는 그대로이고 ETTh2 H96은 나빠졌다. energy는 3.2–3.7배가 됐다

**사전 고정:** 2026-11-16 22:51 항목, commit `c9bef7da0`. 규칙·예상·읽는 법은 그 항목을 그대로 적용했다(바꾼 것 없음).

**목적:** 사용자 결정 11-16("1번을 진행해보자. 우선 입력길이를 336으로 보고 나서 720을 확인해보자.")의 첫 단계다. 입력을 96 sample(token 24개)에서 336 sample(token 84개)로 늘렸을 때 기준 model(Neocortex-MS query population, `nsmt4q_pop_<lif|flif>_msn`)과 Spikformer식(`spk_ssa`)의 격차가 커지는지 본다.

**branch / base:** `exp/nsmt-flif-neo`, 학습 코드 = `c9bef7da0`(132 run 모두 RESULT의 `sha=c9bef7da0`). pool이 도는 동안 저장소의 코드와 실행 스크립트를 고치지 않았다.

**환경:** `/home/yschoi/.conda/envs/snn_recall/bin/python`, `LD_LIBRARY_PATH=/home/yschoi/.conda/envs/snn_recall/lib`, GPU 0–3(A6000), GPU 하나에 이 묶음의 run 하나.

**dataset / split / 전처리:** ETTh2, ETTm2(예측 길이 96 / 720). split 경계와 표준화는 입력 96 때와 같다. validation·test의 window 수와 예측 대상이 입력 길이와 무관하게 같음은 사전 고정의 c60c로 확인했다. 학습 window는 240개 줄어든다.

**hyperparameter:** `--seq_len 336`만 바꿨다. patch 8, stride 4, embedding 차원 64, lr 0.0005, patience 10, L1 손실, seed 42 / 7 / 2026 등은 입력 96의 본 run과 같다(아래 logargs 점검).

**실행:**
- NSMT/에서 tmux `flif_len336`: `bash scripts/gpu_pool2.sh nsmt_flif_v1/classification/scripts/queues/len336-20261116.txt 0,1,2,3 2>&1 | tee -a nsmt_flif_v1/forecasting/results/flif-v1-ett-len336-pool.log`
- 대기열은 `bash nsmt_flif_v1/classification/scripts/make_queue_len.sh 336`으로 다시 만들 수 있다(132줄).
- 시작 11-16 22:53:33, 끝 11-17 10:19:33. START 132, DONE 132, SKIP 0.
- **GPU를 다른 대화의 작업과 나눠 썼다.** 11-16 23:17에 확인했을 때 다른 작업 계열(`wt-flif-pop-v3`의 `cinc_mixer_v1`, ETT 학습)이 같은 GPU 4개에 올라와 있었고 네 GPU 모두 사용률 100 %였다. 그 작업은 건드리지 않았다. 언제 끝났는지는 확인하지 않았다(11-17 10:20에는 GPU가 비어 있었다). 그래서 이 묶음의 run 시간(109–7,066초)은 다른 묶음과 비교할 수 없다. 결과 값에는 영향이 없다.
- 끝난 뒤(classification 폴더):
  - pool 기록을 `forecasting/results/flif-v1-ett-len336/pool_runs.txt`와 `forecasting/results/flif-v1-ett-len96ctl/pool_runs.txt`로 복사
  - `python energy_recount_ett.py --suite flif-v1-ett-len336`, `python energy_recount_ett.py --suite flif-v1-ett-len96ctl`
  - `python check_len_results.py --len 336 --sha c9bef7da0`
  - `python summarize_len.py --lens 336` → `results/flif-v1-len336-summary.md`
  - `python len_extra.py --len 336 > results/flif-v1-len336-extra.txt`

**판정 전 점검 (fail-closed, 모두 통과):**
- `check_len_results.py`(이번에 추가):
  - `flif-v1-ett-len336` 84줄, `flif-v1-ett-len96ctl` 48줄. (dataset, 예측 길이, 조건, seed) 조합이 빠짐·중복 없이 하나씩이다. SKIP 0.
  - mse, mae, validation L1, 마지막 epoch mse, energy, 발화율, parameter, 시간이 모두 유한하다.
  - 132줄 모두 `sha=c9bef7da0`이고 `seq_len`이 기대값(336 / 96)이다.
  - parameter: 기준 model = nomem = nshuf(칸마다). 입력 336에서 ETTh2 H96 Spikformer식 539,256 / 기준 model 545,144, ETTm2 H720 3,899,376 / 3,909,744.
  - `logargs.txt` 132개를 같은 model·칸·seed의 입력 96 본 run과 비교했다. 다른 것은 `seq_len`과 통제 옵션(`neo_memoryless`, `neo_shuffle`)뿐이다(경로·날짜·epoch 수와, 기준 run 뒤에 생긴 옵션의 기본값은 제외하고 그 목록을 출력).
- `energy_recount_ett.py`: 84 + 48 run에서 test MSE를 기록된 값 그대로 재현했고 점검을 통과했다.
- 판정의 독립 재계산: `len_extra.py`는 `summarize_len.py`와 코드를 공유하지 않고 RESULT 줄에서 L1–L4를 다시 계산한다. 칸별 값, R, 쌍 수, 판정이 판정표와 모두 같다.
- 첫 점검 스크립트는 `logargs.txt` 형식(`이름----값`)을 읽지 못해 모든 줄을 실패로 냈다(값을 못 읽으면 실패로 처리하는 쪽이라 통과로 새지 않았다). 형식에 맞게 고친 뒤 통과했다.

**결과 — test MSE (seed 3개 평균, validation이 가장 좋았던 weight)**

| model | 입력 | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | validation L1 평균 |
|---|---|---|---|---|---|---|
| Spikformer식 | 96 | 0.2903 | 0.4223 | 0.1775 | 0.4034 | 0.3612 |
| Spikformer식 | 336 | 0.3094 | 0.3983 | 0.1744 | 0.3672 | 0.3649 |
| pop LIF 기준 model | 96 | 0.2931 | 0.4157 | 0.1776 | 0.4036 | 0.3624 |
| pop LIF 기준 model | 336 | 0.3086 | 0.3987 | 0.1714 | 0.3633 | 0.3651 |
| pop LIF memory 끔 | 96 | 0.2902 | 0.4174 | 0.1768 | 0.4034 | 0.3606 |
| pop LIF memory 끔 | 336 | 0.2975 | 0.3948 | 0.1765 | 0.3661 | 0.3646 |
| pop LIF 순서 섞기 | 96 | 0.2921 | 0.4123 | 0.1766 | 0.4029 | 0.3611 |
| pop LIF 순서 섞기 | 336 | 0.2925 | 0.3934 | 0.1760 | 0.3723 | 0.3645 |
| pop f-LIF 기준 model | 96 | 0.2904 | 0.4166 | 0.1782 | 0.4036 | 0.3618 |
| pop f-LIF 기준 model | 336 | 0.2952 | 0.3967 | 0.1708 | 0.3694 | 0.3660 |
| pop f-LIF memory 끔 | 96 | 0.2906 | 0.4156 | 0.1766 | 0.4024 | 0.3607 |
| pop f-LIF memory 끔 | 336 | 0.2920 | 0.4104 | 0.1749 | 0.3661 | 0.3640 |
| pop f-LIF 순서 섞기 | 96 | 0.2910 | 0.4160 | 0.1764 | 0.4036 | 0.3605 |
| pop f-LIF 순서 섞기 | 336 | 0.2954 | 0.3911 | 0.1740 | 0.3649 | 0.3647 |

- seed 표준편차는 `results/flif-v1-len336-summary.md`에 있다.

**결과 — L1 기준 model − Spikformer식 (r = A / B − 1, %; 칸 판정은 ±1 %·2/3 seed)**

| 비교 | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | R | 낮은 쌍 | 판정 |
|---|---|---|---|---|---|---|---|
| pop LIF, 입력 96 | +0.96 | −1.57 (좋음) | +0.08 | +0.04 | −0.12 | 6/12 | 차이 없음 |
| pop LIF, 입력 336 | −0.18 | +0.11 | −1.68 (좋음) | −1.07 (좋음) | −0.71 | 10/12 | 차이 없음 |
| pop f-LIF, 입력 96 | +0.04 | −1.35 (좋음) | +0.43 | +0.03 | −0.21 | 6/12 | 차이 없음 |
| pop f-LIF, 입력 336 | −4.48 (좋음) | −0.38 | −2.03 (좋음) | +0.60 | −1.57 | 8/12 | **좋음** |

- 입력 336의 seed별 r (seed 42 / 7 / 2026, %):
  - pop LIF: ETTh2 H96 +4.03 / −1.22 / −3.35, ETTh2 H720 −0.00 / −0.70 / +1.03, ETTm2 H96 −2.23 / −0.30 / −2.52, ETTm2 H720 −1.68 / −0.75 / −0.78.
  - pop f-LIF: ETTh2 H96 −0.12 / −9.87 / −3.46, ETTh2 H720 +0.75 / −1.55 / −0.35, ETTm2 H96 +0.58 / −2.88 / −3.80, ETTm2 H720 −0.03 / +1.38 / +0.46.
- **pop f-LIF의 "좋음"은 ETTh2 H96 한 칸에 기댄다.**
  - 그 칸의 Spikformer식 test MSE는 입력 336에서 0.2952 / 0.3195 / 0.3136이다(입력 96: 0.2916 / 0.2903 / 0.2891). seed 표준편차 / 평균이 0.43 %에서 4.10 %로 커졌다. −9.87 %는 seed 7의 0.3195에 대한 값이다.
  - ETTh2 H96을 뺀 9쌍: pop f-LIF −0.60 %(5/9 낮음), pop LIF −0.88 %(8/9 낮음). 입력 96에서는 −0.30 %(5/9), −0.48 %(5/9)다.
- pop LIF는 12쌍 중 10쌍이 낮지만 크기가 1 %에 못 미친다.
- 같은 비교를 validation L1로 하면 기준 model이 낮지 않다: 입력 336에서 pop LIF +0.04 %(5/12 낮음), pop f-LIF +0.25 %(5/12 낮음). 마지막 epoch weight의 test MSE로 하면 pop LIF −0.03 %(6/12), pop f-LIF −0.90 %(7/12)로 둘 다 차이 없음이다.

**결과 — L2 격차의 변화 (g = r(336) − r(96), %p; 음수 = 기준 model 쪽이 더 좋아짐)**

| neuron | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | 평균 g | 음수 쌍 | 판정 |
|---|---|---|---|---|---|---|---|
| pop LIF | −1.15 | +1.68 | −1.76 | −1.11 | −0.58 | 8/12 | 변화 없음 |
| pop f-LIF | −4.52 | +0.97 | −2.46 | +0.57 | −1.36 | 5/12 | 변화 없음 |

- pop LIF는 쌍 수는 채웠지만 평균이 −1 %p에 못 미친다. pop f-LIF는 평균은 넘었지만 음수 쌍이 5개뿐이다(평균을 ETTh2 H96 seed 7의 −11.32 %p가 끌었다).
- ETTh2 H720은 두 neuron 모두 반대 방향이다. 입력 96에서 이 칸은 기준 model이 "좋음"이었는데(−1.57 / −1.35 %) 입력 336에서는 차이가 없다(+0.11 / −0.38 %).

**결과 — L3 통제 (r %, 기준 model − 통제; 음수 = 순서 또는 memory가 도움)**

| 비교 | 입력 | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | R | 낮은 쌍 | 판정 |
|---|---|---|---|---|---|---|---|---|
| pop LIF 순서 (− 순서 섞기) | 96 | +0.35 | +0.83 | +0.57 | +0.18 | +0.48 | 4/12 | 차이 없음 |
| pop LIF 순서 | 336 | +5.56 (나쁨) | +1.34 (나쁨) | −2.50 (좋음) | −2.42 (좋음) | +0.50 | 5/12 | 차이 없음 |
| pop f-LIF 순서 | 96 | −0.19 | +0.14 | +1.02 (나쁨) | +0.00 | +0.24 | 4/12 | 차이 없음 |
| pop f-LIF 순서 | 336 | −0.03 | +1.45 (나쁨) | −1.71 (좋음) | +1.25 (나쁨) | +0.24 | 3/12 | 차이 없음 |
| pop LIF memory (− memory 끔) | 96 | +1.02 (나쁨) | −0.41 | +0.45 | +0.05 | +0.28 | 4/12 | 차이 없음 |
| pop LIF memory | 336 | +3.80 (나쁨) | +1.00 (나쁨) | −2.86 (좋음) | −0.76 | +0.30 | 5/12 | 차이 없음 |
| pop f-LIF memory | 96 | −0.06 | +0.24 | +0.93 | +0.29 | +0.35 | 4/12 | 차이 없음 |
| pop f-LIF memory | 336 | +1.09 (나쁨) | −3.31 (좋음) | −2.30 (좋음) | +0.91 | −0.90 | 7/12 | 차이 없음 |

- 입력 336에서는 칸별 값이 커졌지만(−3.31 ~ +5.56 %) 방향이 칸마다 갈린다. ETTm2 H96만 두 neuron·두 통제 모두에서 기준 model이 낮다(−1.71 ~ −2.86 %).
- 보고 전용, 순서 섞기 − memory 끔: pop LIF −0.20 % / −0.15 %(입력 96 / 336, 차이 없음), pop f-LIF +0.11 %(차이 없음) / −1.07 %(9/12, 좋음). pop f-LIF 입력 336의 값은 ETTh2 H720 한 칸(−4.69 %)에서 온다.
- 보고 전용(사전 고정하지 않은 비교), 통제 − Spikformer식, 입력 336: pop LIF memory 끔 −0.91 %(7/12), pop LIF 순서 섞기 −1.08 %(7/12), pop f-LIF memory 끔 −0.62 %(7/12), pop f-LIF 순서 섞기 −1.76 %(9/12, 좋음). 기준 model의 값(−0.71 / −1.57 %)과 같은 크기다. ETTh2 H96 칸은 통제 넷 모두 −3.68 ~ −5.51 %다.

**결과 — L4 (보고 전용) 각 model의 입력 336 − 입력 96 (같은 예측 대상, r %)**

| model | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | R (MSE) | 낮은 쌍 | 판정 | R (MAE) |
|---|---|---|---|---|---|---|---|---|
| Spikformer식 | +6.59 (나쁨) | −5.69 | −1.74 | −8.98 | −2.45 | 9/12 | 좋음 | +0.08 |
| pop LIF 기준 model | +5.29 (나쁨) | −4.08 | −3.47 | −9.99 | −3.06 | 9/12 | 좋음 | +0.02 |
| pop LIF memory 끔 | +2.55 (나쁨) | −5.42 | −0.15 | −9.25 | −3.07 | 8/12 | 좋음 | −0.18 |
| pop LIF 순서 섞기 | +0.15 | −4.57 | −0.37 | −7.59 | −3.10 | 9/12 | 좋음 | −0.24 |
| pop f-LIF 기준 model | +1.66 (나쁨) | −4.76 | −4.13 | −8.46 | −3.92 | 10/12 | 좋음 | −0.34 |
| pop f-LIF memory 끔 | +0.52 | −1.24 | −0.99 | −9.02 | −2.68 | 8/12 | 좋음 | +0.17 |
| pop f-LIF 순서 섞기 | +1.54 (나쁨) | −6.00 | −1.40 | −9.58 | −3.86 | 9/12 | 좋음 | −0.65 |

- MSE로는 일곱 model 모두 "좋음"이다. 예측 길이 720인 두 칸이 크게 내려갔다.
- 같은 비교를 MAE로 하면 일곱 model 모두 "차이 없음"이다(R −0.65 ~ +0.17 %). ETTh2 H96의 MAE는 모두 올랐고(+2.19 ~ +5.51 %), ETTm2 H96의 MAE도 내려가지 않았다(+0.00 ~ +1.52 %).
- ETTh2 H96은 긴 입력에서 MSE가 나빠졌다(Spikformer식 +6.59 %, pop LIF 기준 model +5.29 %).
- **멈춘 epoch:** validation이 가장 좋았던 epoch가 첫 epoch인 run이 입력 96에서는 84개 중 15개, 입력 336에서는 84개 중 43개다. 입력 336의 ETTm2 H720은 21개 모두, ETTh2 H720은 21개 중 17개가 첫 epoch다. 이 두 칸의 값은 사실상 1 epoch 학습한 model의 값이다.

**결론 (사전 고정 규칙):**

| 비교 | pop LIF | pop f-LIF | 결론 |
|---|---|---|---|
| L1 기준 model − Spikformer식, 입력 336 | 차이 없음 | 좋음 | neuron에 따라 다름(약함) |
| L2 격차의 변화 (336 − 96) | 변화 없음 | 변화 없음 | 변화 없음 |
| L3 순서, 입력 96 | 차이 없음 | 차이 없음 | 차이 없음 |
| L3 순서, 입력 336 | 차이 없음 | 차이 없음 | 차이 없음 |
| L3 memory, 입력 96 | 차이 없음 | 차이 없음 | 차이 없음 |
| L3 memory, 입력 336 | 차이 없음 | 차이 없음 | 차이 없음 |

**보고 전용 — 발화율(spike를 내는 비율), energy, parameter:**

| model | 입력 | Neocortex 발화율 (네 칸 평균) | energy µJ (네 칸 평균, head 재계산) | energy / Spikformer식 |
|---|---|---|---|---|
| Spikformer식 | 96 | — | 10.46 | 1.00 |
| Spikformer식 | 336 | — | 35.07 | 1.00 |
| pop LIF 기준 model | 96 | 0.0328 | 13.04 | 1.25 |
| pop LIF 기준 model | 336 | 0.0778 | 44.70 | 1.27 |
| pop LIF memory 끔 | 96 | 0.0001 | 12.60 | 1.20 |
| pop LIF memory 끔 | 336 | 0.0001 | 42.27 | 1.20 |
| pop LIF 순서 섞기 | 96 | 0.0275 | 13.06 | 1.25 |
| pop LIF 순서 섞기 | 336 | 0.0386 | 44.34 | 1.26 |
| pop f-LIF 기준 model | 96 | 0.0371 | 15.86 | 1.51 |
| pop f-LIF 기준 model | 336 | 0.0654 | 57.96 | 1.65 |
| pop f-LIF memory 끔 | 96 | 0.0033 | 12.99 | 1.24 |
| pop f-LIF memory 끔 | 336 | 0.0035 | 43.99 | 1.25 |
| pop f-LIF 순서 섞기 | 96 | 0.0308 | 15.87 | 1.52 |
| pop f-LIF 순서 섞기 | 336 | 0.0344 | 57.72 | 1.64 |

- energy는 입력 336에서 입력 96의 3.19–3.73배다(model × 칸). token 수는 3.5배다.
- 기준 model의 Neocortex 발화율은 입력 336에서 약 2배가 됐다(pop LIF 0.0328 → 0.0778, pop f-LIF 0.0371 → 0.0654). 순서를 섞은 통제는 덜 늘었다(0.0275 → 0.0386, 0.0308 → 0.0344). token이 많고 순서가 제대로일 때 Neocortex가 더 많이 발화하지만, 그 발화가 MSE를 바꾸지는 않았다(L3).
- memory를 끈 통제의 pop LIF Neocortex는 두 길이 모두 거의 침묵한다(0.0001). 이 통제의 MSE가 기준 model과 같다는 것은, pop LIF에서 Neocortex가 spike를 거의 내지 않아도 결과가 같다는 뜻이다.
- parameter: ETTh2 H96 Spikformer식 169,656 → 539,256, 기준 model 175,544 → 545,144. ETTm2 H720 1,132,656 → 3,899,376, 1,143,024 → 3,909,744. 늘어난 것은 head다.
- Hippocampus 발화율, MAE, 칸별 energy는 `results/flif-v1-len336-summary.md`에, seed별 값과 멈춘 epoch는 `results/flif-v1-len336-extra.txt`에 있다.

**사전 예상 대조:**

| 예상 | 결과 | 맞음 / 틀림 |
|---|---|---|
| L1: 두 neuron 모두 차이 없음(\|R\| < 1 %) | pop LIF −0.71 % 차이 없음, pop f-LIF −1.57 % "좋음" | pop LIF 맞음, **pop f-LIF 틀림** |
| L2: 두 neuron 모두 변화 없음 | −0.58 / −1.36 %p, 변화 없음 | 맞음 |
| L3: 입력 96·336, 순서·memory 모두 차이 없음 | 여덟 판정 모두 차이 없음 | 맞음 |
| L4: Spikformer식·기준 model 모두 "좋음" | 좋음(−2.45 / −3.06 / −3.92 %) | 맞음 |
| L4 칸: ETTm2 두 칸은 낮아짐 | −1.74 ~ −9.99 % | 맞음 |
| L4 칸: ETTh2 H96은 차이 없음 | +6.59 / +5.29 / +1.66 %, "나쁨" | **틀림** |
| L4 칸: ETTh2 H720은 방향 모름 | −5.69 / −4.08 / −4.76 %, "좋음" | (예상 없음) |
| energy: 입력 336이 입력 96의 3.0–4.0배 | 3.19–3.73배 | 맞음 |
| energy 비율 pop LIF 1.15–1.40 | 1.27 | 맞음 |
| energy 비율 pop f-LIF 1.40–1.90 | 1.65 | 맞음 |
| memory 끔 pop LIF의 Neocortex 발화율 < 0.005 | 0.0001 / 0.0001 | 맞음 |

- 결론 단위로는 L1이 틀렸다("차이 없음" 예상, 결과 "neuron에 따라 다름(약함)"). L2와 L3 네 결론은 맞았다.
- ETTh2 H96이 긴 입력에서 나빠진다는 것은 예상하지 못했다.

**읽는 법 적용 (미리 적은 표):**
- 미리 적은 표에는 "L1이 한 neuron에서만 좋음 + L2 변화 없음"에 해당하는 줄이 없다. 표를 만들 때 이 경우를 빠뜨렸다. 줄을 새로 만들지 않고 가까운 두 줄을 neuron별로 적용한다.
- **pop LIF — "L1 차이 없음, L2 변화 없음":** 입력 336에서도 격차가 없다. "token 수가 적어서 이득이 없다"는 가설을 지지하지 않는다.
- **pop f-LIF — L1 좋음, L2 변화 없음, L3 차이 없음:** "L1 좋음 + L2 커짐"이 아니므로 "token이 많아지면 좋아진다"고 읽지 않는다. L1의 차이는 "이득은 있지만 Neocortex의 memory·순서로 설명되지 않는다"는 줄에 해당한다. 통제 두 개도 Spikformer식보다 같은 만큼 낮기 때문이다.
- **"L1 나쁨 또는 L2 줄어듦"(사용자에게 묻는 조건):** 해당하지 않는다. 입력 720은 사용자 계획대로 진행한다.
- **"L4 나쁨":** 어느 model도 전체 판정이 "나쁨"은 아니다. 칸으로는 ETTh2 H96이 나빠졌으므로 한계에 적는다.

**이 결과가 말하는 것:**
- 입력을 96에서 336으로 늘려도 기준 model과 Spikformer식의 격차가 커졌다고 판정되지 않았다(두 neuron 모두).
- 입력 336에서 기준 model은 Spikformer식보다 낮은 쪽이다(pop LIF 10/12쌍, pop f-LIF 8/12쌍). 크기는 pop LIF가 1 % 미만이고, pop f-LIF는 1 %를 넘지만 한 칸에 기댄다.
- 그 차이는 Neocortex가 token 사이로 넘기는 상태나 token 순서에서 오지 않는다. memory를 끄거나 순서를 섞어도 MSE가 같고, 그 통제들도 Spikformer식보다 같은 만큼 낮다.
- 긴 입력은 이 설정에서 모든 model의 MSE를 낮췄다. 이득은 예측 길이 720에 몰려 있고, MAE로는 보이지 않는다.

**이 결과가 말하지 않는 것:**
- 입력 720에서 어떤지는 모른다(아직 돌리지 않았다).
- 기준 model이 Spikformer식보다 낮은 쪽인 이유는 가리지 못했다. Neocortex의 memory·순서가 아니라는 것까지만 말한다. query 경로가 생긴 것 자체, 늘어난 parameter(5,888–10,368개) 같은 후보는 확인하지 않았다.
- pop f-LIF의 "좋음"이 다시 나오는지는 모른다. seed 3개이고 ETTh2 H96의 Spikformer식 seed 값에 기댄다.
- 길이에 맞춰 lr이나 model 크기를 다시 고르면 어떻게 되는지는 모른다. 입력 336에서는 run의 절반(43/84)이 첫 epoch에서 validation 최저를 찍었다. 지금 학습 설정이 긴 입력에 맞지 않을 수 있다.
- ETT 밖의 과제는 보지 않았다.

**한계:** 사전 고정 항목의 한계가 그대로다(하이퍼파라미터를 입력 96 값 그대로 씀, head가 함께 커짐, patch 8·stride 4 고정, memory 끔 통제는 pop LIF에서 Neocortex 침묵과 구분되지 않음, 순서 섞기 평가는 고정 순열 하나, 입력 96 기준값은 다른 날 학습, ETT만, seed 3개, 탐색 수준). 추가로:
- ETTh2 H96은 입력 336에서 모든 model의 seed 편차가 커졌고(Spikformer식 4.10 %, 기준 model 2.08 / 2.50 %) L1·L2의 pop f-LIF 값이 이 칸에 기댄다.
- 예측 길이 720인 두 칸은 대부분 첫 epoch의 weight로 평가됐다.
- run 시간은 GPU를 다른 작업과 나눠 써서 참고할 수 없다.
- 읽는 법 표에 이번 결과에 해당하는 줄이 없었다.

**not run (보류):** 입력 720(다음 항목에서 사전 고정), 길이별 하이퍼파라미터 탐색, 더 작은 patch, MIT-BIH·CinC의 입력 길이, 양방향 Neocortex, auxiliary loss, anomaly detection.

**결과 파일 (Git):**
- `nsmt_flif_v1/forecasting/results/flif-v1-ett-len336/{raw.txt, pool_runs.txt, energy_recount.csv}`
- `nsmt_flif_v1/forecasting/results/flif-v1-ett-len96ctl/{raw.txt, pool_runs.txt, energy_recount.csv}`
- `nsmt_flif_v1/classification/results/flif-v1-len336-summary.md`, `nsmt_flif_v1/classification/results/flif-v1-len336-extra.txt`
- 새 스크립트: `nsmt_flif_v1/classification/check_len_results.py`(결과 점검), `nsmt_flif_v1/classification/len_extra.py`(보고 전용 값과 판정의 독립 재계산)

**로컬에만 둔 것:** `nsmt_flif_v1/forecasting/log/flif-v1-ett-len336/`, `nsmt_flif_v1/forecasting/log/flif-v1-ett-len96ctl/`(checkpoint, TensorBoard, `logargs.txt` 등), pool 원본 로그(`nsmt_flif_v1/forecasting/results/flif-v1-ett-len336-pool.log`).

**다음:** 사용자 계획대로 입력 720을 따로 사전 고정하고 돌린다.

**commit / tag:** 이 항목과 결과 파일을 commit 하고 annotated tag `exp/nsmt-flif-neo-20261117-len336`(학습이 끝난 묶음, snapshot 아님)를 붙인다. `exp/nsmt-flif-neo`와 이 tag만 push 한다.

---

## 2026-11-17 11:14 KST — 사전 고정: ETT 입력 길이 시험, 입력 720 (사용자 결정 11-16의 두 번째 단계) — 입력을 720 sample(token 180개)로 늘려 같은 일곱 조건을 ETT 네 칸 × seed 3으로 돌린다(84 run). 코드는 바꾸지 않는다(입력 336 때의 `c9bef7da0` 코드 그대로, 대기열만 새로 만든다). 판정 규칙은 입력 336 때와 같고, 비교 상대에 입력 336을 더한다. 입력 336에서 빠뜨렸던 "한 neuron에서만 좋음"의 읽는 법을 이번에는 미리 적는다. smoke 12/12

**직전 commit:** `b55fb3bcb` (입력 336 결과, tag `exp/nsmt-flif-neo-20261117-len336`).

**사용자 요청 (11-16, 원문):** "1번을 진행해보자. 우선 입력길이를 336으로 보고 나서 720을 확인해보자."
- 입력 336 결과(11-17 10:40 항목)는 "L1 나쁨 또는 L2 줄어듦"(진행 여부를 사용자에게 묻기로 한 조건)에 해당하지 않았다. 그래서 계획대로 720을 진행한다.

**목적:** token이 180개가 되면 기준 model(Neocortex-MS query population)과 Spikformer식의 격차가 커지는지 본다. 함께 보는 것:
- 입력 336에서 pop f-LIF만 "좋음"이었던 것이 다시 나오는지.
- Neocortex의 memory·순서의 몫이 token 180개에서 생기는지.

**branch / base:** `exp/nsmt-flif-neo`. 학습 코드는 입력 336 때와 같다(`model.py`, `layers.py`, 실행 스크립트 등 `c9bef7da0` 이후 바뀐 것 없음. `b55fb3bcb`에서 더한 것은 결과 파일과 결과 점검·요약 스크립트 2개뿐이다). RESULT 줄의 `sha=`는 이 항목의 commit이 된다.

**범위:**
- ETT 범위(사용자 결정 12: ETTh2 + ETTm2, H96 / H720)는 그대로다.
- 바꾸는 것은 `--seq_len 720` 하나다. patch 8, stride 4, embedding 차원, head 수, layer 수, lr, batch, epoch 수, patience 10, L1 손실, seed 42 / 7 / 2026은 입력 96·336 때와 같다. 길이별로 다시 고르지 않는다.
- 입력이 길어지면 함께 바뀌는 것(모든 model에 똑같이):
  - token 수: 24(입력 96) → 84(336) → 180(720).
  - head 입력 크기: 1,536 → 5,376 → 11,520.
  - 학습 window 수: 입력 96보다 624개 줄어든다.
  - validation·test의 window 수와 예측 대상은 그대로다(11-16의 c60c가 세 길이를 모두 확인했다).

**model과 통제 (입력 336 때와 같음):**

| 이름 | 조건 | 뜻 |
|---|---|---|
| Spikformer식 | `spk_ssa` | Neocortex 없음 |
| 기준 model | `nsmt4q_pop_<lif\|flif>_msn` | query population + Neocortex MS |
| memory 끔 (nomem) | `…_msn_nomem` (`--neo_memoryless`) | token마다 Neocortex를 따로 통과시킨다. 상태가 다음 token으로 넘어가지 않는다 |
| 순서 섞기 (nshuf) | `…_msn_nshuf` (`--neo_shuffle`) | Neocortex가 token을 섞인 순서로 읽고 출력은 원래 자리로 되돌린다 |

**run:** suite `flif-v1-ett-len720`, 7조건 × 4칸 × seed 3 = 84 run. 순서는 주 비교(Spikformer식 + 기준 model) 36 run → 통제 48 run이고, 각 묶음 안에서 ETTm2가 먼저다. 입력 96과 336의 값은 이미 있다(`flif-v1-gen-ett`, `flif-v1-ett-ms`, `flif-v1-ett-len96ctl`, `flif-v1-ett-len336`).

**코드:** 바꾼 것 없음. 대기열은 `bash nsmt_flif_v1/classification/scripts/make_queue_len.sh 720`(→ `scripts/queues/len720-20261116.txt`, 84줄, git 제외)으로 만든다.

**점검 (fail-closed):**
- 입력 720의 크기(token 180개, head 입력 = N × D)와 data(window 수·예측 대상이 세 길이에서 같음)는 11-16의 c60b·c60c에 들어 있다(98개 통과). 코드가 그대로이므로 다시 돌리지 않았다.
- **smoke** (1 epoch, seed 42, 입력 720, 12 run; suite `smoke-len-ett720-20261117`):
  - 12 run: ETTm2 H96의 일곱 조건, ETTm2 H720의 Spikformer식과 pop f-LIF 기준 model, ETTh2 H96의 Spikformer식과 pop LIF 기준 model, ETTh2 H720의 pop LIF memory 끔. RESULT 12, SKIP 0, 모두 rc 0.
  - `logargs.txt`를 입력 96의 본 run과 비교했다. 다른 것은 `seq_len`(720)과 통제 옵션(`neo_memoryless` / `neo_shuffle`)뿐이다(경로·날짜·epoch 수, 기준 run 뒤에 생긴 옵션의 기본값 제외).
  - `energy_recount_ett.py`가 12 run에서 test MSE를 정확히 재현했고 점검을 통과했다.
  - GPU memory 최고치: GPU당 20.9 GB(48 GB 중). GPU 하나에 run 하나로 충분하다.
  - parameter(입력 720): ETTh2 H96 Spikformer식 1,130,616 / 기준 model 1,136,504, ETTm2 H96 1,137,648 / 1,148,016, ETTm2 H720 8,326,128 / 8,336,496, ETTh2 H720 기준 model 8,324,984.
  - 1 epoch 시간(초, 이 시험 4개만 GPU를 쓸 때):

    | 칸 | Spikformer식 | nomem | 기준 model | nshuf |
    |---|---|---|---|---|
    | ETTm2 H96 | 220 | 237 / 237 | 924 / 927 | 912 / 931 |
    | ETTm2 H720 | 201 | — | 887 (pop f-LIF) | — |
    | ETTh2 H96 | 44 | — | 164 (pop LIF) | — |
    | ETTh2 H720 | — | 44 (pop LIF) | — | — |

  - energy(1 epoch, head 재계산, 참고): ETTm2 H96에서 Spikformer식 74.46 µJ, pop LIF 기준 model 101.15 µJ, pop f-LIF 기준 model 140.81 µJ. 입력 336 smoke(34.7 / 46.3 / 62.2 µJ)의 2.15 / 2.18 / 2.26배다. 기준 model / Spikformer식은 1.36 / 1.89다.
  - Neocortex 발화율(1 epoch, 참고): 기준 model 0.089–0.143, nshuf 0.060–0.063, nomem pop LIF 0.0000–0.0001, nomem pop f-LIF 0.003.
  - 1 epoch test MSE(참고, 판정에 쓰지 않음): ETTm2 H96 Spikformer식 0.1747, pop LIF 기준 model 0.1757, pop f-LIF 기준 model 0.1752.
  - **아래 사전 예상은 이 smoke 값을 보기 전에 썼고, 본 뒤에 고치지 않았다.** energy 비율(1.36 / 1.89)은 예상 구간의 위쪽 끝에 가깝다.

**판정 (사전 고정; 값이 빠지거나 중복되거나 유한하지 않으면 멈춤):**
- 규칙은 입력 336 때와 같다. r = A / B − 1 (test MSE), 칸 × seed 12쌍. 좋음: 평균 ≤ −1 %이고 8/12 낮음. 나쁨: 그 거울. 칸별 판정(±1 %, 2/3 seed)을 함께 적는다. 결론은 두 neuron 모두 좋으면 "좋음", 한 neuron만이면 "neuron에 따라 다름(약함)", 둘 다 나쁘면 "나쁨", 나머지는 "차이 없음".
- **L1 (주 비교):** 기준 model − Spikformer식, 입력 720. 입력 96(−0.12 / −0.21 %)과 336(−0.71 / −1.57 %)의 값을 나란히 적는다.
- **L2 격차의 변화:** 쌍마다 g = r(720) − r(96)이 주 판정이다. 커짐: 평균 ≤ −1 %p이고 8/12 음수. 줄어듦: 그 거울. 나머지는 "변화 없음". g = r(720) − r(336)도 같은 규칙으로 적는다(보조).
- **L3 통제:** 기준 model − nshuf(순서의 몫), 기준 model − nomem(memory의 몫), 입력 720. nshuf − nomem은 보고 전용이다.
- **L4 (보고 전용):** 각 model의 입력 720 − 입력 336, 입력 720 − 입력 96(같은 예측 대상).
- **보고 전용:**
  - L1에서 ETTh2 H96을 뺀 9쌍의 평균과 낮은 쌍 수. 입력 336에서 pop f-LIF의 판정이 이 칸에 기댔기 때문에 미리 정해 둔다. 판정 규칙은 바꾸지 않는다.
  - 통제 − Spikformer식, validation L1과 마지막 epoch MSE로 본 L1, MAE로 본 L4, validation이 가장 좋았던 epoch.
  - MAE, 발화율, energy(head 재계산)와 Spikformer식 대비 비율, parameter, run 시간.

**읽는 법 (미리 적음; 입력 336 때 빠뜨린 줄을 더했다):**

| 결과 | 뜻 | 다음 |
|---|---|---|
| L1 좋음(두 neuron) + L2(720 − 96) 커짐(두 neuron) | token이 많아지면 기준 model이 Spikformer식보다 좋아진다 | 사용자에게 보고하고 다음을 정한다 |
| 위 + L3 순서 또는 memory 좋음 | 그 이득은 Neocortex가 순서 또는 memory를 쓰는 데서 온다 | — |
| 위 + L3 차이 없음 | 이득은 있지만 Neocortex의 memory·순서로 설명되지 않는다 | 원인을 따로 봐야 함 |
| L1이 pop f-LIF에서만 좋음 (입력 336과 같은 neuron) | ETTh2 H96을 뺀 9쌍에서도 ≤ −1 %이고 6/9 낮으면 "pop f-LIF에서 약한 이득이 두 길이에서 반복됐다". 아니면 "한 칸에 기댄 값"으로 읽는다. 어느 쪽이든 L2가 "변화 없음"이면 token 수의 효과라고 읽지 않는다 | — |
| L1이 pop LIF에서만 좋음 (입력 336과 다른 neuron) | neuron이 바뀌었으므로 두 길이의 "좋음"을 같은 현상으로 읽지 않는다 | — |
| L1 차이 없음(두 neuron) + L2 변화 없음 | 입력 720에서도 격차가 없다. "token 수가 적어서 이득이 없다"는 가설을 지지하지 않는다. 입력 길이 방향을 닫는다 | 사용자에게 보고 |
| L1 나쁨 또는 L2 줄어듦 (어느 neuron이든) | 긴 입력에서 기준 model이 더 불리하다 | 사용자에게 보고 |
| L3 순서 또는 memory가 한 neuron에서만 좋음 | 약함. 칸별 값이 한 칸에 기대는지 함께 적는다 | — |
| L4(720 − 336) 나쁨 (어느 model이든) | 이 설정에서는 336보다 긴 입력이 그 model에 손해다(head가 커지고 첫 epoch에 멈추는 과적합일 수 있음) | L1·L2 해석에 한계로 적는다 |

**사전 예상:**
- L1 (입력 720): 두 neuron 모두 차이 없음. pop LIF는 확신 중간, pop f-LIF는 확신이 낮다(입력 336에서 틀렸다. 그 "좋음"을 한 칸의 seed 편차로 보고 있어서 이번에는 반복되지 않는다고 예상한다).
- L2: 720 − 96, 720 − 336 모두 두 neuron에서 변화 없음.
- L3: 순서·memory 모두 차이 없음.
- L4: 720 − 96은 Spikformer식과 기준 model 모두 "좋음"(예측 길이 720인 두 칸이 끈다). 720 − 336은 "차이 없음"(확신 낮음). ETTh2 H96은 720에서도 입력 96보다 나쁘다.
- validation이 가장 좋았던 epoch가 첫 epoch인 run이 84개 중 43개(입력 336)보다 많다.
- energy(head 재계산): 모든 model이 입력 720에서 입력 336의 1.9–2.4배다(token 수는 2.14배). 기준 model / Spikformer식 비율은 pop LIF 1.20–1.40(336: 1.27), pop f-LIF 1.55–1.95(336: 1.65)다.
- 기준 model의 Neocortex 발화율(네 칸 평균)은 입력 336보다 높다(pop LIF > 0.078, pop f-LIF > 0.065). 확신 낮음.
- nomem pop LIF의 Neocortex는 거의 침묵한다(네 칸 평균 발화율 < 0.005).

**실행:**
- NSMT/에서 tmux `flif_len720`으로 `bash scripts/gpu_pool2.sh nsmt_flif_v1/classification/scripts/queues/len720-20261116.txt 0,1,2,3 2>&1 | tee -a nsmt_flif_v1/forecasting/results/flif-v1-ett-len720-pool.log`을 띄운다(GPU 하나에 run 하나).
- 결과 줄: `nsmt_flif_v1/forecasting/results/flif-v1-ett-len720/raw.txt`.
- 끝나면(classification 폴더): pool 기록을 `pool_runs.txt`로 복사 → `python energy_recount_ett.py --suite flif-v1-ett-len720` → `python check_len_results.py --len 720 --sha <이 항목의 commit>` → `python summarize_len.py --lens 336,720` → `python len_extra.py --len 720 --ref 96`, `python len_extra.py --len 720 --ref 336`.
- pool이 도는 동안 저장소의 기존 코드와 실행 스크립트를 고치지 않는다.
- 끝나는 시각은 어림하지 않는다. 다른 대화의 작업이 GPU에 올라오면 더 느려진다.

**한계:** 입력 336 항목의 한계가 그대로다(하이퍼파라미터를 입력 96 값 그대로 씀, head가 함께 커짐, patch 8·stride 4 고정, memory 끔 통제는 pop LIF에서 Neocortex 침묵과 구분되지 않음, 순서 섞기 평가는 고정 순열 하나, 다른 길이의 기준값은 다른 날 학습, ETT만, seed 3개, 탐색 수준). 추가로:
- 입력 336에서 run의 절반이 첫 epoch에 validation 최저를 찍었다. 입력 720에서는 더 심할 수 있고, 그러면 비교하는 것은 사실상 1 epoch 학습한 model들이다.
- energy가 입력 96의 7–8배가 된다(3.5배 × 2.1배). 정확도가 같으면 긴 입력을 쓸 이유가 없다는 점을 결과에 함께 적는다.

**not run (보류):** 길이별 하이퍼파라미터 탐색, 더 작은 patch, MIT-BIH·CinC의 입력 길이, 양방향 Neocortex, auxiliary loss, anomaly detection.

**commit:** 이 항목과 smoke 결과를 commit 하고 `exp/nsmt-flif-neo`만 push 한 뒤 pool을 시작한다.

---

## 2026-11-17 22:10 KST — 점검 (학습 없음, 코드 변경 없음): query 형태에서 Neocortex 출력을 Hippocampus attention에 넣는 배치 — 오류 없음

**목적:** 사용자가 결합 모듈의 오류를 지적했다(11-17). Neocortex 출력 [N, B', 1, 64]를 4번 반복한 뒤 [4, B', N, 64]로 바꿔서 넣어야 한다는 내용이다. 지금 코드가 그렇게 하는지 실제 텐서로 확인했다.

**branch / 기준 commit:** `exp/nsmt-flif-neo`, HEAD `fdeaa24d3`(입력 720 pool이 이 코드로 돌고 있음). 학습 코드와 실행 스크립트는 바꾸지 않았다.

**코드:** `classification/model.py:381` `kv = mx.transpose(0, 2).expand(x.shape[0], -1, -1, -1).contiguous()`. mx [N, B', 1, D] → [1, B', N, D] → 4 step으로 복사 → [4, B', N, D]다. query 형태에서는 이 kv가 `SSA_rel_scl`의 q_linear 입력이 된다(`layers.py` `q_from_kv`). key·value는 Hippocampus 쪽에서 만든다.

**방법:** 새 파일 `classification/check_query_layout.py`를 썼다. 학습에는 import되지 않는다.
- `train_forecast.py`와 같은 방식으로 model을 만든다(`run_ett_dual.sh`의 msn 인자). 학습된 `best+model.pt`를 strict로 불러오고, CPU에서 spikingjelly backend를 torch로 바꿔 돌린다.
- 입력은 random walk [2, L, 7]이다.
- hook으로 Neocortex 출력(time_block), q_linear·k_linear·v_linear의 입력, Hippocampus embedding 출력을 잡는다.
- 판정 1: q_linear 입력 == `neo.repeat(1, 1, 4, 1).permute(2, 1, 0, 3)`이다.
- 판정 2: 모든 (step t, 행 b, token i)에서 q 입력 == Neocortex token i다.
- 판정 3: k·v 입력 == Hippocampus embedding spike다.
- 대조: transpose 없이 reshape만 한 잘못된 배치와는 달라야 하고, Neocortex spike가 0이 아니어야 한다.

**결과:** 6/6 PASS. `classification/results/check_query_layout-20261117.txt`에 있다.

| neuron | 데이터 | 입력 | H | Neocortex spike 비율 | 잘못된 배치와 다른 위치 비율 |
|---|---|---|---|---|---|
| pop LIF | ETTm2 | 96 | 96 | 0.1328 | 0.985 |
| pop f-LIF | ETTm2 | 96 | 96 | 0.1277 | 0.978 |
| pop LIF | ETTh2 | 96 | 720 | 0.1137 | 0.933 |
| pop f-LIF | ETTh2 | 336 | 96 | 0.1615 | 0.979 |
| pop LIF | ETTm2 | 720 | 720 | 0.2321 | 0.999 |
| pop f-LIF | ETTh2 | 720 | 720 | 0.1960 | 0.993 |

- checkpoint는 모두 seed 42 기준 model run이다. 입력 96은 `flif-v1-ett-ms`, 336은 `flif-v1-ett-len336`, 720은 `flif-v1-ett-len720`에서 가져왔다.

**내 실수:** 처음에는 학습 전 초기 weight를 평가 모드로 돌렸다. 그 상태에서는 Neocortex가 발화하지 않아(spike 비율 0.0000) 어떤 배치든 같다고 나온다. 대조 항목이 이를 FAIL로 잡았다. 그래서 학습된 checkpoint로 다시 돌렸고, spike 0을 실패로 처리하는 조건을 넣었다. 첫 시도 결과는 판정에 쓰지 않았다.

**결론:** 지금 코드는 사용자가 말한 연산(4번 반복 → [4, B', N, 64])과 원소 단위로 같다. 이전 점검 c51(10-30, MS 이전 model, CinC 크기)과도 맞는다. 고칠 것이 없으므로 결과 재실행도 필요 없다. 사용자가 다른 배치를 뜻했다면 그 내용을 받은 뒤 다시 판단한다.

**commit:** 입력 720 pool이 끝난 뒤 그 결과와 함께 commit 한다. pool의 남은 run이 HEAD sha를 기록하기 때문에 지금은 commit 하지 않는다.

---

## 2026-11-17 23:49 KST — 문헌 조사 + 측정 (학습 없음, 코드 변경 없음): 결합부 spiking attention 후보, 그리고 지금 base가 Neocortex에 얼마나 기대는가 — 시험 때 Neocortex를 0으로 바꿔도 test MSE 변화는 평균 −0.07 %(pop LIF) / +0.84 %(pop f-LIF)이고, 다른 행의 Neocortex를 넣으면 24개 모두 1 % 미만이다

**목적:** 사용자 질문(11-17)에 답한다. 질문은 "지금 Spikformer식 cross-attention이 최선인가, 다른 spiking attention이 낫지 않은가"였고, 신뢰도 높은 논문 위주로 후보를 정리하고 교체 시 기대효과와 우려를 분석해 달라는 요청이었다. 보고서를 쓰는 동안 조사 담당 하나가 가설을 냈다. "y가 드물게 발화해 gate가 Hippocampus를 거의 그대로 통과시킨다"는 것이다. 이를 지금 base에서 학습 없이 쟀다.

**branch / 기준 commit:** `exp/nsmt-flif-neo`, HEAD `fdeaa24d3`. 학습 코드와 실행 스크립트는 바꾸지 않았다. 입력 720 pool은 계속 돌고 있다.

**문헌 조사:** 네 갈래로 나눠 동시에 조사했다(vision 계열 spike 기반 attention / 시계열·언어 / cross-attention·softmax 유지 / 신뢰도·energy). 보고서 `NSMT/reports/NSMT 결합부 spiking attention 후보.md`(한국어)와 노트 4개(`NSMT/research_notes/NSMT 결합부 spiking attention 후보/`)가 있다. 요점은 다음과 같다.
- spiking cross-attention을 forecasting에서 다른 결합과 비교한 논문은 없다. ETT 숫자가 있는 peer-reviewed spiking forecaster는 SpikF(ICML 2025)뿐이고, attention을 쓰지 않는다. 논문 안에서 attention만 바꾼 효과는 0.03–2점이고 모두 seed 1번이다.
- 지금 score 식("0/1 dot product + 더하는 상대 위치 bias")이 NeurIPS 2025 Log-PE 논문에서는 forecasting에서 무너지거나 수렴하지 않았다. XNOR 유사도 + Log-PE는 정상이었다.
- 순위(추론): 1 XNOR + Log-PE, 2 발화율 기반 배율·정규화, 3 Hamming(SDHA), 4 key 쪽 거리 감쇠·window, 5 DSSA, 6 A²OS²A. gate형(QKFormer QKTA, SDSA-1·2)은 대조로만 쓴다. step 축을 섞는 방법(STAtten, TIM)과 softmax 복원은 낮게 봤다.
- 코드 확인 세 가지는 내가 다시 확인했다. 배율 0.125가 head당 channel 8 / 4개에 곱해지므로 내용 점수의 최대는 1.0 / 0.5다. attention 출력 LIF의 문턱은 1이다(Spikformer 공식 code는 0.5). 4 step 안에 발화하려면 입력이 16/15 이상이어야 한다.

**측정 방법:** 새 파일 `classification/coupling_probe.py`를 썼다. 학습에는 import되지 않는다.
- 대상은 base `nsmt4q_pop_<lif|flif>_msn`, 입력 96(suite `flif-v1-ett-ms`), ETT 4칸 × seed 3 = checkpoint 24개다. `model_state/checkpoint.pth`를 쓰고, test split 전체에 forward hook만 건다.
- intact: 손대지 않은 model. 보고된 test MSE / MAE / n을 2e-6 안에서 재현해야 하고, 못 하면 멈춘다. 결과는 24/24 재현이다.
- zero: Neocortex 출력(time_block 출력, query의 원천)을 0으로 바꾼다. 그러면 모든 위치의 q가 고정 벡터 q0가 된다.
- swap: 행 r의 Neocortex 출력을 행 r−1의 것으로 바꾼다. 행은 창 × channel 순서라 대부분 같은 창의 이웃 channel이다.
- 진단(intact, test 전체 합): Neocortex·q·y 발화율, attention gate x·(1−y)가 지우는 Hippocampus spike 비율, MLP gate가 지우는 비율, head까지 남는 비율.
- GPU 1에서 23:00–23:47에 돌렸다. pool과 다른 대화의 작업이 같이 돌고 있었다. checkpoint당 20–242초.
- 결과 파일은 `classification/results/flif-v1-coupling-probe-20261117.{md,json}`이다.

**결과 (seed 3개 평균, ΔMSE는 intact 대비 %):**

| model | 칸 | Neocortex 0 | 다른 행 Neocortex | attention gate가 지움 | MLP gate가 지움 | y 발화율 |
|---|---|---|---|---|---|---|
| pop LIF | ETTh2 H96 | −1.55 | −0.75 | 3.51 % | 12.89 % | 0.0223 |
| pop LIF | ETTh2 H720 | −0.51 | −0.16 | 3.55 % | 21.13 % | 0.0214 |
| pop LIF | ETTm2 H96 | +1.18 | +0.65 | 17.08 % | 30.82 % | 0.0721 |
| pop LIF | ETTm2 H720 | +0.61 | +0.37 | 7.84 % | 25.96 % | 0.0315 |
| pop f-LIF | ETTh2 H96 | +1.20 | +0.18 | 5.58 % | 10.93 % | 0.0227 |
| pop f-LIF | ETTh2 H720 | +1.52 | +0.30 | 6.31 % | 17.58 % | 0.0217 |
| pop f-LIF | ETTm2 H96 | +0.18 | −0.27 | 19.43 % | 30.05 % | 0.0692 |
| pop f-LIF | ETTm2 H720 | +0.49 | +0.32 | 9.17 % | 22.65 % | 0.0302 |

- 12쌍 전체: Neocortex 0은 pop LIF 평균 −0.07 %(6/12에서 나빠짐, 최대 +1.49 %), pop f-LIF +0.84 %(9/12, 최대 +2.84 %)다. 다른 행 Neocortex는 +0.03 % / +0.13 %이고, 24개 모두 |Δ| < 1 %(최대 +0.89 %)다.
- MAE: Neocortex 0은 +0.42 % / +0.78 %, 다른 행은 +0.32 % / +0.30 %다.
- head까지 남는 Hippocampus spike는 55–86 %다. gate가 지우는 양은 ETTm2 H96에서 가장 많다(attention 14–21 %).

**읽기 (설명용, 판정 아님):**
- 조사 담당의 가설은 ETTh2에서만 맞는다. 그곳에서 attention gate는 Hippocampus spike의 3–7 %만 지운다. ETTm2 H96에서는 14–21 %를 지우는데도, Neocortex를 0으로 바꾸거나 다른 행 것으로 바꿨을 때의 변화는 1.5 % 이하다. gate는 일을 하지만, 지우는 내용이 Neocortex의 내용에 거의 달려 있지 않다는 뜻이다(11-08 측정의 bias 항 지배와 맞는 모습).
- 학습된 model은 Neocortex의 내용에 거의 기대지 않는다. pop LIF ETTh2에서는 Neocortex를 0으로 바꾸면 오히려 MSE가 낮아졌다(−1.55 % / −0.51 %).

**한계:**
- 시험 때만 바꾼 개입이다. 처음부터 Neocortex 없이 학습한 model의 성능이 아니다. 그것은 Spikformer식 비교에서 이미 "차이 없음"으로 나왔다.
- swap은 대부분 같은 창의 이웃 channel이다. ETT channel끼리는 상관이 있어 약한 교란이다. zero가 더 강한 개입이다.
- 입력 96만 쟀다. 336 / 720은 재지 않았다.
- 이 측정은 "결합부가 Neocortex를 나르지 못한다"와 "ETT가 Neocortex를 보상하지 않아 model이 쓰지 않게 됐다"를 가르지 못한다. 가르려면 교체 시험(보고서 마지막 절)이나 Neocortex가 필요한 과제가 있어야 한다.

**Energy 계산의 빈칸 (지난 energy 숫자에 대한 정정 메모, 다시 계산하지 않음):**
- syops는 모듈 hook으로만 센다. `syops/ops.py`에서 attention 전용 hook은 `nn.MultiheadAttention`뿐이다. 그래서 `SSA_rel_scl.forward` 안의 q·kᵀ, score×v, 위치 bias 덧셈은 지금까지의 모든 energy 숫자에 들어 있지 않다. base와 Spikformer식 모두 같다.
- 창 하나(channel 7행)당 빠진 연산 수:
  - q·kᵀ와 score×v: 각 7·4·N²·64회, 즉 N = 24 / 84 / 180에서 각 1,032,192 / 12,644,352 / 58,060,800회.
  - bias 덧셈: 7·4·head·N²회. N = 24이면 129,024(ETTh2) / 258,048(ETTm2)회, N = 180·head 16이면 14,515,200회.
- 두 곱을 모두 AC 0.9 pJ로, 발화율 할인 없이 치면(내 계산) 1.86 / 22.8 / 104.5 µJ다.
  - 입력 96 / 336의 Spikformer식 평균 energy(10.46 / 35.07 µJ)의 약 18 % / 65 %다.
  - 입력 720 smoke의 ETTm2 H96 Spikformer식 값(74.46 µJ)보다 크다.
  - 발화율로 할인하는 Spikformer 관행이면 이보다 훨씬 작다. score×v를 MAC로 치면 더 크다.
- 두 model에 같은 양이 빠졌으므로 "base가 더 든다"는 순서는 바뀌지 않는다. 다만 base / Spikformer식 비(입력 336에서 pop LIF 1.27, pop f-LIF 1.65)는 이것을 넣으면 1 쪽으로 줄어든다.
- 입력 720 결과 항목에서 energy를 보고할 때 이 빈칸을 함께 적는다.

**GPU 공유:** 다른 대화의 작업(`wt-flif-pop-v3/NSMT/cinc_mixer_v1`, 23:48 기준 8개)이 약 20:30부터 GPU 4장 모두에 함께 돌고 있다. 손대지 않았다. 입력 720 run의 실행 시간은 비교할 수 없다. 순서 통제 run은 epoch당 약 1,600초였다.

**commit:** 입력 720 pool이 끝난 뒤 그 결과, 보고서, 노트와 함께 commit 한다. 지금 commit 하면 pool의 남은 run이 다른 sha를 기록한다.

---

## 2026-11-18 11:49 KST — 결과: ETT 입력 길이 시험, 입력 720 (84 run) — **입력 720에서도 기준 model과 Spikformer식의 격차는 없고, 입력 336에서 보였던 기준 model의 작은 앞섬은 사라졌다.** 주 비교(L1)는 두 neuron 모두 차이 없음이다(pop LIF R +0.52 %, 6/12쌍 낮음; pop f-LIF +0.25 %, 5/12쌍). 입력 96 대비 격차의 변화(L2 주 판정)도 둘 다 "변화 없음"이다. 입력 336 대비(보조 판정)로는 둘 다 "줄어듦"이다(+1.23 / +1.83 %p, 8/12쌍 양수). 미리 적은 읽는 법에 따라 입력 길이 방향을 닫는다. 순서의 몫(L3)은 pop LIF 차이 없음, pop f-LIF "나쁨"이라 결론은 "neuron에 따라 다름(약함)"이다(pop f-LIF에서 제 순서로 읽는 기준 model이 순서를 섞은 통제보다 +1.05 % 높음). 이 "나쁨"은 거의 모든 run이 첫 epoch에서 멈춘 두 칸에서 나왔다. memory의 몫은 둘 다 차이 없음이다. 입력 720은 일곱 model 모두 입력 336보다 나쁘다(MSE R +1.47 ~ +3.35 %). run 84개 중 54개가 첫 epoch에서 validation 최저를 찍었다(예측 길이 720인 두 칸은 42개 중 37개)

**사전 고정:** 2026-11-17 11:14 항목, commit `fdeaa24d3`. 규칙·예상·읽는 법은 그 항목을 그대로 적용했다(바꾼 것 없음).

**목적:** 사용자 결정 11-16("1번을 진행해보자. 우선 입력길이를 336으로 보고 나서 720을 확인해보자.")의 두 번째 단계다. 입력을 720 sample(token 180개)로 늘렸을 때 기준 model(Neocortex-MS query population, `nsmt4q_pop_<lif|flif>_msn`)과 Spikformer식(`spk_ssa`)의 격차가 커지는지 본다.

**branch / base:** `exp/nsmt-flif-neo`. 84 run 모두 RESULT의 `sha=fdeaa24d3`이다. 학습 코드는 입력 336 때의 `c9bef7da0`와 같다(`fdeaa24d3`은 사전 고정 기록과 smoke 결과만 더한 commit). pool이 도는 동안 저장소의 기존 코드와 실행 스크립트를 고치지 않았다. 새 파일 2개(`classification/check_query_layout.py`, `classification/coupling_probe.py`, 11-17 22:10·23:49 항목)를 더했지만 학습에서 import되지 않고, pool이 끝날 때까지 commit 하지 않았다(sha가 바뀌지 않도록).

**환경:** `/home/yschoi/.conda/envs/snn_recall/bin/python`, `LD_LIBRARY_PATH=/home/yschoi/.conda/envs/snn_recall/lib`, GPU 0–3(A6000), GPU 하나에 이 묶음의 run 하나.

**dataset / split / 전처리:** ETTh2, ETTm2(예측 길이 96 / 720). split 경계와 표준화는 입력 96 때와 같다. validation·test의 window 수와 예측 대상이 입력 길이와 무관하게 같음은 11-16의 c60c로 확인했다. 학습 window는 입력 96보다 624개 적다.

**hyperparameter:** `--seq_len 720`만 바꿨다. patch 8, stride 4, embedding 차원 64, lr 0.0005, patience 10, L1 손실, seed 42 / 7 / 2026 등은 입력 96의 본 run과 같다(아래 logargs 점검).

**실행:**
- NSMT/에서 tmux `flif_len720`: `bash scripts/gpu_pool2.sh nsmt_flif_v1/classification/scripts/queues/len720-20261116.txt 0,1,2,3 2>&1 | tee -a nsmt_flif_v1/forecasting/results/flif-v1-ett-len720-pool.log`
- 대기열은 `bash nsmt_flif_v1/classification/scripts/make_queue_len.sh 720`으로 다시 만들 수 있다(84줄).
- 시작 11-17 11:14:45, 끝 11-18 11:12:52. START 84, DONE(rc=0) 84, SKIP 0.
- **GPU를 다른 대화의 작업과 나눠 썼다.** 11-17 약 20:30부터 다른 작업 계열(`wt-flif-pop-v3/NSMT/cinc_mixer_v1`, 23:48 기준 8개)이 GPU 4개 모두에 함께 돌았다. 손대지 않았다. 내 결합부 측정(`coupling_probe.py`)도 11-17 23:00–23:47에 GPU 1을 썼다. 11-18 11:13에는 GPU가 비어 있었다. 그래서 run 시간(Spikformer식 201–1,372초, 기준 model 1,018–7,613초, 순서 섞기 1,024–21,321초)은 다른 묶음과 비교할 수 없다. 결과 값에는 영향이 없다.
- 끝난 뒤(classification 폴더):
  - pool 기록을 `forecasting/results/flif-v1-ett-len720/pool_runs.txt`로 복사(RESULT 84줄)
  - `python energy_recount_ett.py --suite flif-v1-ett-len720`
  - `python check_len_results.py --len 720 --sha fdeaa24d3`
  - `python summarize_len.py --lens 336,720 --out results/flif-v1-len720-summary.md`
  - `python len_extra.py --len 720 --ref 96 > results/flif-v1-len720-extra.txt`, `python len_extra.py --len 720 --ref 336 > results/flif-v1-len720-extra-vs336.txt`

**판정 전 점검 (fail-closed, 모두 통과):**
- `check_len_results.py`:
  - `flif-v1-ett-len720` 84줄. (dataset, 예측 길이, 조건, seed) 조합이 빠짐·중복 없이 하나씩이다. SKIP 0.
  - mse, mae, validation L1, 마지막 epoch mse, energy, 발화율, parameter, 시간이 모두 유한하다.
  - 84줄 모두 `sha=fdeaa24d3`이고 `seq_len=720`이다.
  - parameter: 기준 model = nomem = nshuf(칸마다). 입력 720에서 ETTh2 H96 Spikformer식 1,130,616 / 기준 model 1,136,504, ETTh2 H720 8,319,096 / 8,324,984, ETTm2 H96 1,137,648 / 1,148,016, ETTm2 H720 8,326,128 / 8,336,496.
  - `logargs.txt` 84개를 같은 model·칸·seed의 입력 96 본 run과 비교했다. 다른 것은 `seq_len`과 통제 옵션(`neo_memoryless`, `neo_shuffle`)뿐이다(경로·날짜·epoch 수와, 기준 run 뒤에 생긴 옵션의 기본값은 제외하고 그 목록을 출력).
- `energy_recount_ett.py`: 84 run 모두 test MSE를 기록된 값 그대로 재현했고(84/84) 점검을 통과했다.
- 판정의 독립 재계산: `len_extra.py`는 `summarize_len.py`와 코드를 공유하지 않고 RESULT 줄에서 다시 계산한다. 입력 720이 들어간 판정 26줄(L1 2, L2 4, L3 6, L4 14)의 칸별 값, R, 쌍 수, 판정이 두 script에서 모두 같다(스크립트로 대조).

**결과 — test MSE (seed 3개 평균, validation이 가장 좋았던 weight), 입력 720**

| model | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | validation L1 평균 |
|---|---|---|---|---|---|
| Spikformer식 | 0.2991 | 0.4072 | 0.1757 | 0.3896 | 0.3785 |
| pop LIF 기준 model | 0.2884 | 0.4427 | 0.1771 | 0.3740 | 0.3806 |
| pop LIF memory 끔 | 0.2966 | 0.4064 | 0.1791 | 0.3805 | 0.3766 |
| pop LIF 순서 섞기 | 0.2920 | 0.4104 | 0.1792 | 0.3787 | 0.3775 |
| pop f-LIF 기준 model | 0.2906 | 0.4120 | 0.1791 | 0.3920 | 0.3843 |
| pop f-LIF memory 끔 | 0.3025 | 0.4054 | 0.1784 | 0.3945 | 0.3774 |
| pop f-LIF 순서 섞기 | 0.2928 | 0.3998 | 0.1785 | 0.3863 | 0.3777 |

- 입력 96·336의 같은 표는 2026-11-17 10:40 항목에 있다. seed 표준편차는 `results/flif-v1-len720-summary.md`와 `results/flif-v1-len720-extra.txt`에 있다.
- validation L1 평균은 일곱 model 모두 입력 336(0.3640–0.3660)보다 높다(0.3766–0.3843).

**결과 — L1 기준 model − Spikformer식 (r = A / B − 1, %; 칸 판정은 ±1 %·2/3 seed)**

| 비교 | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | R | 낮은 쌍 | 판정 |
|---|---|---|---|---|---|---|---|
| pop LIF, 입력 96 | +0.96 | −1.57 (좋음) | +0.08 | +0.04 | −0.12 | 6/12 | 차이 없음 |
| pop LIF, 입력 336 | −0.18 | +0.11 | −1.68 (좋음) | −1.07 (좋음) | −0.71 | 10/12 | 차이 없음 |
| pop LIF, 입력 720 | −3.55 (좋음) | +8.78 (나쁨) | +0.81 | −3.96 (좋음) | +0.52 | 6/12 | 차이 없음 |
| pop f-LIF, 입력 96 | +0.04 | −1.35 (좋음) | +0.43 | +0.03 | −0.21 | 6/12 | 차이 없음 |
| pop f-LIF, 입력 336 | −4.48 (좋음) | −0.38 | −2.03 (좋음) | +0.60 | −1.57 | 8/12 | 좋음 |
| pop f-LIF, 입력 720 | −2.84 (좋음) | +1.27 (나쁨) | +1.96 (나쁨) | +0.62 | +0.25 | 5/12 | 차이 없음 |

- 입력 720의 seed별 r (seed 42 / 7 / 2026, %):
  - pop LIF: ETTh2 H96 −4.94 / −0.49 / −5.20, ETTh2 H720 +7.25 / +3.79 / +15.28, ETTm2 H96 +0.59 / +0.23 / +1.61, ETTm2 H720 −0.28 / −5.73 / −5.88.
  - pop f-LIF: ETTh2 H96 −3.93 / −1.57 / −3.03, ETTh2 H720 −3.63 / +1.70 / +5.73, ETTm2 H96 +0.30 / +4.24 / +1.34, ETTm2 H720 +1.27 / −0.32 / +0.91.
- 칸마다 방향이 크게 갈린다(−3.96 ~ +8.78 %). 평균이 0 근처인 것은 큰 값들이 서로 상쇄된 결과다.
- **pop LIF의 ETTh2 H720(+8.78 %)은 기준 model 쪽이 튀었다.** 기준 model의 seed 값은 0.4493 / 0.4194 / 0.4595(표준편차 / 평균 4.72 %)이고, Spikformer식은 0.4189 / 0.4040 / 0.3986이다. 같은 칸에서 pop LIF의 두 통제(0.4064 / 0.4104)도 기준 model보다 낮다. 이 칸은 21 run 중 20개가 첫 epoch weight로 평가됐다.
- ETTh2 H96은 입력 720에서 두 neuron 모두 기준 model이 낮다(−3.55 / −2.84 %). 입력 336에서 pop f-LIF의 "좋음"을 끌었던 칸이다. 이 칸 Spikformer식의 seed 편차는 입력 336의 4.10 %에서 1.47 %로 줄었다.
- 보고 전용(사전 고정), ETTh2 H96을 뺀 9쌍: pop LIF +1.87 %(3/9 낮음), pop f-LIF +1.28 %(2/9 낮음). 입력 336에서는 −0.88 %(8/9), −0.60 %(5/9), 입력 96에서는 −0.48 %(5/9), −0.30 %(5/9)였다.
- 보고 전용, 같은 비교를 다른 값으로:
  - validation L1: pop LIF +0.34 %(4/12 낮음, 차이 없음), pop f-LIF +1.17 %(1/12 낮음, 나쁨).
  - 마지막 epoch weight의 test MSE: pop LIF +1.78 %(4/12, 나쁨), pop f-LIF +1.24 %(5/12, 차이 없음).

**결과 — L2 격차의 변화 (g = r(720) − r(기준 길이), %p; 음수 = 기준 model 쪽이 더 좋아짐)**

| 비교 | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | 평균 g | 음수 쌍 | 판정 |
|---|---|---|---|---|---|---|---|
| pop LIF, 720 − 96 (주) | −4.51 | +10.35 | +0.73 | −4.00 | +0.64 | 7/12 | 변화 없음 |
| pop f-LIF, 720 − 96 (주) | −2.88 | +2.62 | +1.53 | +0.59 | +0.46 | 4/12 | 변화 없음 |
| pop LIF, 720 − 336 (보조) | −3.36 | +8.67 | +2.49 | −2.89 | +1.23 | 4/12 | 줄어듦 |
| pop f-LIF, 720 − 336 (보조) | +1.64 | +1.65 | +3.99 | +0.02 | +1.83 | 4/12 | 줄어듦 |

- 참고로 336 − 96(11-17 10:40 항목)은 −0.58 / −1.36 %p, 둘 다 변화 없음이었다.
- 주 판정(720 − 96)은 칸 값이 −4.51 ~ +10.35 %p로 크지만 서로 상쇄된다.
- 보조 판정(720 − 336)의 "줄어듦"은, 입력 336에서 기준 model이 낮은 쪽이던 것(pop LIF 10/12쌍, pop f-LIF 8/12쌍)이 입력 720에서 사라졌다는 뜻이다. pop LIF는 ETTh2 H720(+8.67 %p)이 평균을 끌었고, pop f-LIF는 네 칸 모두 양수다.

**결과 — L3 통제 (r %, 기준 model − 통제; 음수 = 순서 또는 memory가 도움)**

| 비교 | 입력 | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | R | 낮은 쌍 | 판정 |
|---|---|---|---|---|---|---|---|---|
| pop LIF 순서 (− 순서 섞기) | 96 | +0.35 | +0.83 | +0.57 | +0.18 | +0.48 | 4/12 | 차이 없음 |
| pop LIF 순서 | 720 | −1.23 (좋음) | +7.85 (나쁨) | −1.17 (좋음) | −1.13 (좋음) | +1.08 | 6/12 | 차이 없음 |
| pop f-LIF 순서 | 96 | −0.19 | +0.14 | +1.02 (나쁨) | +0.00 | +0.24 | 4/12 | 차이 없음 |
| pop f-LIF 순서 | 720 | −0.76 | +3.06 (나쁨) | +0.38 | +1.53 (나쁨) | +1.05 | 4/12 | **나쁨** |
| pop LIF memory (− memory 끔) | 96 | +1.02 (나쁨) | −0.41 | +0.45 | +0.05 | +0.28 | 4/12 | 차이 없음 |
| pop LIF memory | 720 | −2.75 (좋음) | +8.97 (나쁨) | −1.11 (좋음) | −1.71 (좋음) | +0.85 | 8/12 | 차이 없음 |
| pop f-LIF memory | 96 | −0.06 | +0.24 | +0.93 | +0.29 | +0.35 | 4/12 | 차이 없음 |
| pop f-LIF memory | 720 | −3.85 (좋음) | +1.62 (나쁨) | +0.43 | −0.45 | −0.56 | 5/12 | 차이 없음 |

- 입력 336의 같은 표는 11-17 10:40 항목에 있다(여덟 판정 모두 차이 없음).
- pop LIF는 입력 720에서 세 칸이 기준 model 쪽으로 낮다(순서 −1.13 ~ −1.23 %, memory −1.11 ~ −2.75 %). 그러나 ETTh2 H720 한 칸(+7.85 / +8.97 %)이 평균을 뒤집는다. 위 L1에서 본, 기준 model이 튄 칸이다.
- **pop f-LIF 순서의 "나쁨"은 예측 길이 720인 두 칸(+3.06 / +1.53 %)에서 나온다.** 이 두 칸은 거의 모든 run이 첫 epoch weight로 평가됐다(ETTh2 H720 21개 중 20개, ETTm2 H720 21개 중 17개). 입력 96·336에서는 차이 없음이었다.
- 보고 전용, 순서 섞기 − memory 끔(입력 720): pop LIF −0.23 %(8/12, 차이 없음), pop f-LIF −1.59 %(8/12, 좋음). pop f-LIF는 입력 336에서도 "좋음"(−1.07 %)이었다.
- 보고 전용(사전 고정하지 않은 비교), 통제 − Spikformer식, 입력 720: pop LIF memory 끔 −0.34 %(6/12), 순서 섞기 −0.58 %(8/12), pop f-LIF memory 끔 +0.91 %(5/12), 순서 섞기 −0.77 %(7/12). 넷 모두 차이 없음이다.

**결과 — L4 (보고 전용) 각 model의 입력 길이에 따른 변화 (같은 예측 대상, r %)**

입력 720 − 입력 336:

| model | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | R (MSE) | 낮은 쌍 | 판정 | R (MAE) | 판정 (MAE) |
|---|---|---|---|---|---|---|---|---|---|
| Spikformer식 | −3.21 (좋음) | +2.24 (나쁨) | +0.75 | +6.10 (나쁨) | +1.47 | 4/12 | 나쁨 | +2.54 | 나쁨 |
| pop LIF 기준 model | −6.53 (좋음) | +11.03 (나쁨) | +3.30 (나쁨) | +2.95 (나쁨) | +2.69 | 3/12 | 나쁨 | +3.12 | 나쁨 |
| pop LIF memory 끔 | −0.27 | +2.94 (나쁨) | +1.48 (나쁨) | +3.95 (나쁨) | +2.03 | 3/12 | 나쁨 | +2.82 | 나쁨 |
| pop LIF 순서 섞기 | −0.13 | +4.31 (나쁨) | +1.96 (나쁨) | +1.74 (나쁨) | +1.97 | 3/12 | 나쁨 | +2.50 | 나쁨 |
| pop f-LIF 기준 model | −1.54 (좋음) | +3.86 (나쁨) | +4.96 (나쁨) | +6.11 (나쁨) | +3.35 | 3/12 | 나쁨 | +3.17 | 나쁨 |
| pop f-LIF memory 끔 | +3.62 (나쁨) | −1.18 (좋음) | +2.07 (나쁨) | +7.78 (나쁨) | +3.07 | 3/12 | 나쁨 | +2.76 | 나쁨 |
| pop f-LIF 순서 섞기 | −0.77 | +2.22 (나쁨) | +2.73 (나쁨) | +5.91 (나쁨) | +2.52 | 3/12 | 나쁨 | +2.75 | 나쁨 |

입력 720 − 입력 96:

| model | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | R (MSE) | 낮은 쌍 | 판정 | R (MAE) | 판정 (MAE) |
|---|---|---|---|---|---|---|---|---|---|
| Spikformer식 | +3.02 (나쁨) | −3.58 (좋음) | −1.01 (좋음) | −3.44 (좋음) | −1.25 | 8/12 | 좋음 | +2.58 | 나쁨 |
| pop LIF 기준 model | −1.60 (좋음) | +6.50 (나쁨) | −0.29 | −7.34 (좋음) | −0.68 | 8/12 | 차이 없음 | +3.09 | 나쁨 |
| pop LIF memory 끔 | +2.20 (나쁨) | −2.63 (좋음) | +1.29 (나쁨) | −5.67 (좋음) | −1.20 | 6/12 | 차이 없음 | +2.61 | 나쁨 |
| pop LIF 순서 섞기 | −0.04 | −0.46 | +1.50 (나쁨) | −6.01 (좋음) | −1.25 | 7/12 | 차이 없음 | +2.24 | 나쁨 |
| pop f-LIF 기준 model | +0.05 | −1.07 (좋음) | +0.52 | −2.88 (좋음) | −0.84 | 8/12 | 차이 없음 | +2.79 | 나쁨 |
| pop f-LIF memory 끔 | +4.08 (나쁨) | −2.45 (좋음) | +1.04 (나쁨) | −1.95 (좋음) | +0.18 | 7/12 | 차이 없음 | +2.91 | 나쁨 |
| pop f-LIF 순서 섞기 | +0.63 | −3.91 (좋음) | +1.19 (나쁨) | −4.28 (좋음) | −1.59 | 7/12 | 차이 없음 | +2.05 | 나쁨 |

- **입력 720은 일곱 model 모두 입력 336보다 나쁘다.** MSE와 MAE 둘 다 "나쁨"이다.
- 입력 96과 비교하면 MSE로는 Spikformer식만 "좋음"이고 나머지 여섯은 차이 없음이다. MAE로는 일곱 모두 "나쁨"이다(+2.05 ~ +3.09 %).
- 세 길이 중 MSE가 가장 낮은 것은 일곱 model 모두 입력 336이다(입력 336 − 96은 일곱 모두 "좋음", 11-17 10:40 항목).
- **멈춘 epoch:** validation이 가장 좋았던 epoch가 첫 epoch인 run이 입력 720에서 84개 중 54개다(입력 96 15개, 입력 336 43개). 칸별로는 ETTh2 H720 21개 중 20개, ETTm2 H720 17개, ETTm2 H96 13개, ETTh2 H96 4개다. model별로는 Spikformer식 9/12, pop LIF 기준 model 9/12, pop f-LIF 기준 model 10/12, 통제 넷 5–7/12다. 첫 epoch에서 멈춘 run은 11 epoch에서 끝났다(patience 10).

**결론 (사전 고정 규칙):**

| 비교 | pop LIF | pop f-LIF | 결론 |
|---|---|---|---|
| L1 기준 model − Spikformer식, 입력 720 | 차이 없음 | 차이 없음 | 차이 없음 |
| L2 격차의 변화, 720 − 96 (주) | 변화 없음 | 변화 없음 | 변화 없음 |
| L2 격차의 변화, 720 − 336 (보조) | 줄어듦 | 줄어듦 | 줄어듦 |
| L3 순서, 입력 720 | 차이 없음 | 나쁨 | neuron에 따라 다름(약함) |
| L3 memory, 입력 720 | 차이 없음 | 차이 없음 | 차이 없음 |

- 사전 고정 문장은 "한 neuron만이면 neuron에 따라 다름(약함)"이다. 사전 고정 때 commit 한 `summarize_len.py`(`c9bef7da0`)는 한 neuron만 "좋음"인 경우와 한 neuron만 "나쁨"인 경우를 모두 이렇게 판정한다. 그 script를 따른다. 결과 초안을 쓸 때 나는 처음에 이 줄을 "차이 없음"으로 적었다가 script 출력과 대조하고 고쳤다.

**보고 전용 — 발화율(spike를 내는 비율), energy, parameter (입력 720):**

| model | Neocortex 발화율 (네 칸 평균) | Hippocampus 발화율 (네 칸 평균) | energy µJ (네 칸 평균, head 재계산) | energy / Spikformer식 |
|---|---|---|---|---|
| Spikformer식 | — | 0.0555 | 73.67 | 1.00 |
| pop LIF 기준 model | 0.1062 | 0.0590 | 95.58 | 1.30 |
| pop LIF memory 끔 | 0.0001 | 0.0475 | 89.17 | 1.21 |
| pop LIF 순서 섞기 | 0.0510 | 0.0607 | 94.73 | 1.28 |
| pop f-LIF 기준 model | 0.0935 | 0.0589 | 129.10 | 1.75 |
| pop f-LIF memory 끔 | 0.0037 | 0.0480 | 92.46 | 1.25 |
| pop f-LIF 순서 섞기 | 0.0483 | 0.0615 | 128.48 | 1.74 |

- 입력 96·336의 같은 값은 11-17 10:40 항목에 있다. 칸별 energy와 MAE는 `results/flif-v1-len720-summary.md`에 있다.
- energy는 입력 720에서 입력 336의 2.10–2.23배, 입력 96의 7.06–8.14배다(model별, 네 칸 평균의 비). token 수는 2.14배, 7.5배다.
- 기준 model / Spikformer식 energy 비는 길이에 따라 커졌다: pop LIF 1.25 → 1.27 → 1.30, pop f-LIF 1.51 → 1.65 → 1.75(입력 96 → 336 → 720).
- 기준 model의 Neocortex 발화율은 pop LIF 0.0328 → 0.0778 → 0.1062, pop f-LIF 0.0371 → 0.0654 → 0.0935로 늘었다. 순서를 섞은 통제는 덜 늘었다(0.0275 → 0.0386 → 0.0510, 0.0308 → 0.0344 → 0.0483). memory를 끈 pop LIF는 세 길이 모두 0.0001이다. 발화가 늘어도 MSE는 바뀌지 않았다(L3).
- parameter는 위 점검 항목에 있다. 늘어난 것은 head다(입력 720, 예측 길이 720에서 전체의 99.5 %).
- **energy 숫자의 빈칸 (11-17 23:49 항목에서 찾은 것):** syops는 attention의 q·kᵀ, score×v, 위치 bias 덧셈을 세지 않는다. 위 숫자에도 빠져 있다.
  - 입력 720에서 창 하나(channel 7행)당 두 곱은 각 58,060,800회다. 둘 다 AC 0.9 pJ로, 발화율 할인 없이 치면 104.5 µJ다(내 계산). Spikformer식의 네 칸 평균 73.67 µJ보다 크다.
  - 두 model의 attention 크기는 같으므로 같은 양을 더하면 기준 model / Spikformer식 비는 pop LIF 1.30 → 1.12, pop f-LIF 1.75 → 1.31이 된다(네 칸 평균 energy로 계산).
  - 발화율로 할인하는 Spikformer 관행을 따르면 빈칸은 이보다 훨씬 작고, 비는 위 표에 가까워진다. 어느 쪽이든 "기준 model이 더 든다"는 순서는 그대로다.

**사전 예상 대조:**

| 예상 | 결과 | 맞음 / 틀림 |
|---|---|---|
| L1 (입력 720): 두 neuron 모두 차이 없음 | +0.52 / +0.25 %, 둘 다 차이 없음 | 맞음 |
| L2 720 − 96: 두 neuron 모두 변화 없음 | +0.64 / +0.46 %p, 변화 없음 | 맞음 |
| L2 720 − 336: 두 neuron 모두 변화 없음 | +1.23 / +1.83 %p, 둘 다 줄어듦 | **틀림** |
| L3: 순서·memory 모두 차이 없음 | pop LIF 둘, pop f-LIF memory는 차이 없음. pop f-LIF 순서는 "나쁨" | 셋 맞음, **pop f-LIF 순서 틀림** |
| L4 720 − 96: Spikformer식과 기준 model 모두 "좋음" | Spikformer식 −1.25 % 좋음. 기준 model −0.68 / −0.84 %, 차이 없음 | Spikformer식 맞음, **기준 model 둘 틀림** |
| L4 720 − 336: 차이 없음(확신 낮음) | 일곱 model 모두 나쁨(+1.47 ~ +3.35 %) | **틀림** |
| ETTh2 H96은 720에서도 입력 96보다 나쁨 | Spikformer식 +3.02, memory 끔 +2.20 / +4.08 %는 나쁨. 기준 model −1.60 / +0.05 %, 순서 섞기 −0.04 / +0.63 % | 일곱 중 셋만 맞음, **대체로 틀림** |
| 첫 epoch에서 멈춘 run이 43개(입력 336)보다 많음 | 54개 | 맞음 |
| energy: 입력 720이 입력 336의 1.9–2.4배 | 2.10–2.23배 | 맞음 |
| energy 비율 pop LIF 1.20–1.40 | 1.30 | 맞음 |
| energy 비율 pop f-LIF 1.55–1.95 | 1.75 | 맞음 |
| 기준 model의 Neocortex 발화율이 입력 336보다 높음(pop LIF > 0.078, pop f-LIF > 0.065) | 0.1062 / 0.0935 | 맞음 |
| memory 끔 pop LIF의 Neocortex 발화율 < 0.005 | 0.0001 | 맞음 |

- 결론 단위로는 L1과 L2 주 판정이 맞았다. 보조 L2, pop f-LIF 순서, L4 720 − 336이 틀렸다.
- 입력 720이 입력 336보다 모든 model에서 나빠진다는 것은 예상하지 못했다.

**읽는 법 적용 (미리 적은 표):**
- **"L1 차이 없음(두 neuron) + L2 변화 없음"** 줄에 해당한다. 입력 720에서도 격차가 없다. "token 수가 적어서 이득이 없다"는 가설을 지지하지 않는다. 입력 길이 방향을 닫고 사용자에게 보고한다.
- **"L1 나쁨 또는 L2 줄어듦":** L2는 720 − 96이 주 판정이고 "변화 없음"이므로 이 줄은 해당하지 않는다. 보조 판정(720 − 336)은 "줄어듦"이다. 두 줄의 다음 단계는 모두 "사용자에게 보고"라 같다.
- **"L4(720 − 336) 나쁨":** 일곱 model 모두 해당한다. 이 설정에서는 336보다 긴 입력이 모든 model에 손해다. 첫 epoch에서 멈춘 run이 54/84이므로, 입력 720의 L1·L2·L3는 대부분 1 epoch 학습한 model끼리의 비교다. 이것을 L1·L2 해석의 한계로 적는다.
- **L3 순서 "neuron에 따라 다름(약함)", pop f-LIF만 나쁨:** 읽는 법 표에는 "한 neuron에서만 좋음"만 있고 "나쁨"은 없다. 그 줄처럼 약하게 읽고 칸을 본다. 값이 첫 epoch 멈춤이 몰린 두 칸에서 나오고, 입력 96·336에서는 차이 없음이었으므로 "제 순서로 읽는 것이 해롭다"고 읽지 않는다.

**이 결과가 말하는 것:**
- 세 입력 길이(96 / 336 / 720) 모두에서, 판정 기준으로 기준 model과 Spikformer식의 격차가 커지지 않았다. 주 비교는 입력 96 차이 없음, 336 neuron에 따라 다름(약함, 한 칸에 기댐), 720 차이 없음이다.
- 입력 336에서 기준 model이 낮은 쪽이던 것은 720에서 반복되지 않았다.
- Neocortex의 memory와 순서는 세 길이 모두에서 판정 기준으로 MSE를 낮추지 않았다. 그동안 기준 model의 Neocortex 발화율은 길이에 따라 늘었다(pop LIF 0.0328 → 0.0778 → 0.1062, pop f-LIF 0.0371 → 0.0654 → 0.0935).
- 이 설정(입력 96에서 정한 하이퍼파라미터, patch 8)에서 입력 720은 모든 model에서 336보다 나쁘고, run의 2/3가 첫 epoch에서 멈췄다.

**이 결과가 말하지 않는 것:**
- 길이에 맞춰 lr·patch·head를 다시 고르면 어떤지는 모른다. 입력 720 run의 2/3가 첫 epoch에서 멈췄으므로 지금 학습 설정은 긴 입력에 맞지 않는다. 이 시험은 "같은 설정에서 입력만 늘렸을 때"까지만 말한다.
- 기준 model이 Neocortex 정보를 쓰지 못하는 이유는 가리지 못한다. 결합부가 그 정보를 나르지 못하는지, ETT가 그 정보를 보상하지 않는지는 이 시험으로 나눌 수 없다(11-17 23:49 측정과 같은 한계).
- ETT 밖의 과제는 보지 않았다.

**한계:** 사전 고정 항목의 한계가 그대로다(하이퍼파라미터를 입력 96 값 그대로 씀, head가 함께 커짐, patch 8·stride 4 고정, memory 끔 통제는 pop LIF에서 Neocortex 침묵과 구분되지 않음, 순서 섞기 평가는 고정 순열 하나, 다른 길이의 기준값은 다른 날 학습, ETT만, seed 3개, 탐색 수준). 추가로:
- 예측 길이 720인 두 칸은 42 run 중 37개가 첫 epoch weight로 평가됐다.
- pop LIF 기준 model의 ETTh2 H720은 seed 편차가 4.72 %이고, L1·L2·L3의 pop LIF 값이 이 칸에 크게 흔들린다.
- run 시간은 GPU를 다른 작업과 나눠 써서 참고할 수 없다.
- energy에는 attention의 q·kᵀ, score×v, 위치 bias 덧셈이 빠져 있다(위 energy 항목).

**not run (보류):** 길이별 하이퍼파라미터 탐색, 더 작은 patch, MIT-BIH·CinC의 입력 길이, 양방향 Neocortex, auxiliary loss, anomaly detection, 결합부 attention 교체(11-17 23:49 항목의 보고서; 사용자 결정 대기).

**결과 파일 (Git):**
- `nsmt_flif_v1/forecasting/results/flif-v1-ett-len720/{raw.txt, pool_runs.txt, energy_recount.csv}`
- `nsmt_flif_v1/classification/results/flif-v1-len720-summary.md`, `flif-v1-len720-extra.txt`(720 대 96), `flif-v1-len720-extra-vs336.txt`(720 대 336)
- 같은 commit에 넣는 11-17 항목의 파일: `nsmt_flif_v1/classification/check_query_layout.py`와 `results/check_query_layout-20261117.txt`(22:10 항목), `nsmt_flif_v1/classification/coupling_probe.py`와 `results/flif-v1-coupling-probe-20261117.{md,json}`(23:49 항목), 보고서 `NSMT/reports/NSMT 결합부 spiking attention 후보.md`와 노트 폴더 `NSMT/research_notes/NSMT 결합부 spiking attention 후보/`(노트 4개).

**로컬에만 둔 것:** `nsmt_flif_v1/forecasting/log/flif-v1-ett-len720/`(checkpoint, TensorBoard, `logargs.txt` 등), pool 원본 로그(`nsmt_flif_v1/forecasting/results/flif-v1-ett-len720-pool.log`), 대기열(`classification/scripts/queues/len720-20261116.txt`).

**다음:** 입력 길이 방향은 미리 적은 읽는 법대로 닫는다. 다음 실험은 사용자가 정한다. 후보는 결합부 attention 교체(11-17 23:49 항목의 보고서)와 보류 항목들이다.

**commit / tag:** 이 항목과 결과 파일, 11-17의 두 항목과 그 파일을 commit 하고 annotated tag `exp/nsmt-flif-neo-20261118-len720`(학습이 끝난 묶음, snapshot 아님)를 붙인다. `exp/nsmt-flif-neo`와 이 tag만 push 한다.

---

## 2026-11-18 17:10 KST — 사전 고정 + 구현 (학습 전): 결합부 attention 교체 시험, XNOR + Log-PE (사용자 결정 11-18) — 기준 model(Neocortex MS query population)의 Hippocampus–Neocortex cross-attention과 Spikformer식의 self-attention에서, 점수 식 "q·k × 64^−0.5 + 학습되는 상대 위치 bias"를 Lv 외(NeurIPS 2025)의 "값이 같은 channel 수(XNOR) + 정수 log 거리 bias(Log-PE)"로 똑같이 바꾼다. ETT 네 칸 × seed 3 × 3 model = 36 run에, 같은 seed 재학습의 흔들림을 재는 참고 run 3개를 더한다. 이전 경로 16개 항목이 비트 단위로 같고, 점검 x1–x8 통과, check_ms 통과, smoke 3/3. 학습 없는 0단계 진단(지금 checkpoint 36개)도 함께 적는다

**직전 commit:** `827c9a1f1` (입력 720 결과, tag `exp/nsmt-flif-neo-20261118-len720`). branch `exp/nsmt-flif-neo`.

**사용자 요청 (11-18, 원문):** "1. 진행 2. 1번에서 개선이 없으면 진행"
- 1번 = 내가 11-18에 추천한 "결합부 attention 교체 시험": 보고서(`NSMT/reports/NSMT 결합부 spiking attention 후보.md`) 1순위인 XNOR 유사도 + Log-PE를 기준 model과 Spikformer식 양쪽에 똑같이 넣고, ETT 4칸 × seed 3으로 돌리며, 학습 없는 진단을 먼저 한다.
- 2번 = "긴 입력에 맞춘 학습 설정 다시 고르기"(입력 720에서 run 2/3가 첫 epoch에 멈춘 문제). 1번에서 개선이 없으면 이어서 진행한다. 아래 "2단계로 넘어가는 조건"에 미리 적는다.

**질문:** 결합부 점수 식을 문헌이 처방한 식으로 바꾸면 기준 model이 Neocortex를 쓰게 되어 Spikformer식보다 앞서는가. 보고서의 근거는 두 가지였다. (가) NeurIPS 2025 forecasting 실험에서 "0/1 dot product + 더하는 위치 bias"가 무너지거나 수렴하지 못했다. (나) 11-08 측정에서 ETTm2의 attention 입력은 bias 항이 지배했다.

**바꾸는 것 (두 model에 똑같이):**
- 지금(dot): head마다 score_ij = (q_i · k_j) × 64^−0.5 + b_h(j − i). b는 0에서 시작해 학습되는 표다. attention 출력 neuron의 문턱은 1이다.
- 새 식(xnor_log): head마다 score_ij = (d − |q_i| − |k_j| + 2 q_i·k_j + R_ij) × sigmoid(s).
  - 앞의 네 항은 "q와 k의 값이 같은 channel 수"다(둘 다 1이거나 둘 다 0). d는 head 하나의 channel 수다(ETTh2 8, ETTm2 4).
  - R_ij = ⌈log₂((N − 1)/(|i − j| + 1))⌉이고 0 아래는 0으로 자른다. 학습하지 않는 정수다. 가까울수록 크다. N = 24(입력 96)에서 거리 0 / 1 / 5 / 11이면 5 / 4 / 2 / 1이다.
  - s는 module마다 학습되는 숫자 하나이고, 처음 값은 −4다(sigmoid(−4) ≈ 0.018).
  - attention 출력 neuron의 문턱은 0.5다.
  - 학습되던 bias 표는 없어진다. parameter는 module마다 375개 줄고 1개 는다(smoke에서 model당 −375 확인).
- 배율·문턱·초기값은 저자 공식 코드(microsoft/SeqSNN `spikformer_xnor_log.py`)를 따랐다. 공식 코드에서 배율은 학습되는 sigmoid(s)이고 처음 값은 −4이며, attention 출력 neuron의 문턱은 `common_thr / 2` = 0.5다.
- **공식 코드와 다른 점 (일부러):**
  - Log-PE는 논문의 식을 썼다. 공식 코드의 `create_symmetric_matrix`는 거리에 대해 log가 아니라 직선으로 줄고, 같은 거리라도 행마다 값이 다르다. 상대 위치 bias라는 정의에 맞는 쪽은 논문 식이다.
  - surrogate 함수, q·k·v 앞의 Linear·BN·LIF는 우리 model 것을 그대로 둔다(공식 코드는 ATan, 우리는 Sigmoid). 바꾸는 것은 점수 식, 문턱, 배율뿐이다.
- **보고서의 S-X와 다른 점:** 보고서는 "XNOR + Log-PE + 발화율 배율"을 1순위 묶음으로 적었다. 이번에는 발화율 배율 대신 공식 코드의 학습 배율을 쓴다. 출판된 구현 그대로를 먼저 보려는 것이다. 발화율 배율(S-N)과 bias만 빼는 대조(S-B)는 돌리지 않는다.

**arm (ETTh2 / ETTm2 × H96 / H720, 입력 96, seed 42 / 7 / 2026):**

| arm | 조건 | suite |
|---|---|---|
| 기준 model, 지금 | `nsmt4q_pop_lif_msn`, `nsmt4q_pop_flif_msn` | `flif-v1-ett-ms` (11-08/09에 학습, 다시 돌리지 않음) |
| Spikformer식, 지금 | `spk_ssa` | `flif-v1-gen-ett` (다시 돌리지 않음) |
| 기준 model, XNOR | `nsmt4q_pop_lif_msn_xl`, `nsmt4q_pop_flif_msn_xl` (`--attn_score xnor_log`) | `flif-v1-ett-xnor` (새로 24 run) |
| Spikformer식, XNOR | `spk_ssa_xl` | `flif-v1-ett-xnor` (새로 12 run) |
| 재학습 흔들림 (보고 전용) | `spk_ssa`, `nsmt4q_pop_lif_msn`, `nsmt4q_pop_flif_msn`, ETTh2 H96 seed 42 | `flif-v1-ett-xnor-repro` (새로 3 run) |

- 다른 설정은 모두 그대로다: patch 8, stride 4, embedding 64, head 8(ETTh2) / 16(ETTm2), layer 수, lr 5e-4, batch 64, weight decay 0.06, reduce scheduler, epoch 100(ETTh2) / 50(ETTm2), patience 10, L1 손실, best-validation weight로 test, `--no-bias`, T_h = 4.
- "지금" arm을 다시 학습하지 않는 이유: 기본 경로는 고정 입력에서 비트 단위로 같고(아래 x0), 지금 checkpoint 36개가 새 코드에서 기록된 test MSE를 그대로 재현한다(아래 0단계). 이 GPU에서는 같은 seed라도 학습이 비트 단위로 재현되지 않으므로(10-29 이후 기록) 짝은 seed로만 맞춘다. 같은 seed를 다시 학습하면 얼마나 움직이는지는 참고 run 3개로 잰다. 이 값은 판정에 쓰지 않는다.
- 보고서는 "모든 arm을 같은 code sha에서"라고 적었다. 위 이유로 지금 arm은 재사용한다. 보고서와 다른 점으로 적어 둔다.

**코드 (기본값이면 기존과 같음):**
- `classification/layers.py` `SSA_rel_scl(score='dot' | 'xnor_log')`: 새 식, `log_pe` buffer(정수 계산으로 만듦), `xl_scale` parameter, 문턱 0.5 attention neuron. `xnor_log`에서는 bias 표와 `rel_pos_idx`를 만들지 않는다. `kv_cat`과 함께 쓰면 거부한다.
- `classification/model.py` `Block(attn_score=)`, `myModel` kwargs `attn_score`(hippo_ssa나 hippo_xattn이 없으면 거부). `load_model._neo_kwargs`에 전달. `config.py --attn_score {dot,xnor_log}`, 폴더 접미사 `_axl`.
- `forecasting/scripts/run_ett_mixer.sh`에 `spk_ssa_xl`, `run_ett_dual.sh`에 `nsmt4q_pop_<lif|flif>_msn_xl`.
- `classification/energy_recount_ett.py`: `spk_ssa_xl`도 head 재계산 대상에 넣었다(기존 조건의 결과는 바뀌지 않음).
- 새 스크립트:
  - `check_xnor.py`: 점검 x1–x8.
  - `fw_identity_xnor.py`: 점검 x0.
  - `coupling_diag.py`: 0단계와 학습 뒤 진단.
  - `summarize_xnor.py`: 판정.
  - `scripts/make_queue_xnor.sh`: 대기열.

**점검 (fail-closed):**
- **x0 이전 경로 비트 동일:** 수정 전에 `fw_identity_xnor.py save`로 저장하고 수정 뒤 `compare`로 비교했다. 대상은 ETTh2 / ETTm2 H96 seed 42의 `spk_ssa` 둘, 기준 model 둘(pop LIF ETTh2, pop f-LIF ETTm2)이다. 비교한 것은 같은 seed의 초기 weight, 학습 모드 출력과 모든 기울기, 저장된 checkpoint의 평가 출력이다. 16개 항목이 모두 같다(수정 전에도 두 번 돌려 같음을 먼저 확인).
- **`check_xnor.py` x1–x8 모두 통과:**
  - x1 Log-PE: 분수 계산으로 만든 식과 정확히 같다. 대칭이고 거리 |i − j|에만 달려 있다. 범위는 N = 24 / 84 / 180에서 0–5 / 0–7 / 0–8이다.
  - x2 / x3: attention neuron 입력이 손으로 센 "값이 같은 channel 수 + R" × sigmoid(s) × v와 최대 차이 0으로 같다. self 모드와 query 모드, head 8 / 16 모두다. query 모드에서는 q가 kv(Neocortex 쪽 입력)에서 나온다.
  - x4: 문턱은 dot 1.0, xnor 0.5다. 배율 초기값은 −4다. parameter 차이는 `xl_scale` 추가와 `relative_bias_table` 제거뿐이다.
  - x5: `xl_scale`과 q / k / v Linear에 0이 아닌 유한한 기울기가 간다.
  - x6: ETT 크기 model 4개(Spikformer식 ETTh2 / ETTm2, 기준 pop LIF ETTh2, 기준 pop f-LIF ETTm2)에서 같은 seed면 공유 parameter의 초기값이 같고, 다른 것은 bias 표 ↔ `xl_scale`·`log_pe`뿐이다. q / k / v는 같고 attention neuron 입력은 다르다.
    - 학습 모드에서 첫 attention 발화는 dot 0, xnor 0–0.009였다. 처음에는 두 식 모두 attention이 거의 침묵한다.
    - sigmoid(s)를 0.5로 올리면 xnor attention이 발화하고(0.57–0.58) 출력이 바뀐다.
  - x7 batch 불변성: 4개를 한 번에, 하나씩, 섞어서 넣은 출력의 최대 차이가 0이다. 새 model과 무작위로 흔든 model 모두다.
  - x8: `kv_cat`과 함께, 또는 hippo_ssa / hippo_xattn 없이 쓰면 거부한다.
- **`check_ms.py` 다시 통과(ALL PASS):** membrane shortcut 경로 점검이다.
- **smoke** (1 epoch, ETTh2 H96 seed 42, suite `smoke-xnor-20261118`, RESULT 3, SKIP 0):

| 조건 | test MSE | rho_neo | rho_hippo | params | 시간 s |
|---|---|---|---|---|---|
| `spk_ssa_xl` | 0.286609 | — | 0.0481 | 169,281 (`spk_ssa` 169,656) | 32 |
| `nsmt4q_pop_lif_msn_xl` | 0.286916 | 0.0205 | 0.0485 | 175,169 (`…_msn` 175,544) | 44 |
| `nsmt4q_pop_flif_msn_xl` | 0.285086 | 0.0228 | 0.0500 | 175,169 | 44 |

  - `logargs.txt`에 `attn_score xnor_log`가 찍혔다(기준 model은 `neo_res ms`도). 폴더는 `…_ssaT4_axl`, `…_xaT4_axl_xaquery_ng1_nresms_psi0.5 / psi1`이다. `model_state/{config.pt, best+model.pt, checkpoint.pth}`, `log/{best_log_0.csv, final+result.csv, train_0, val_0}`가 있다.
  - `energy_recount_ett.py --suite smoke-xnor-20261118`: 3/3 test MSE 재현, head 입력 0/1, 점검 통과.
  - `coupling_diag.py --arms new --suite_new smoke-xnor-20261118 --only ETTh2_96 --seeds 42`: 3/3 test MSE 재현, batch 불변(최대 차이 2.4e-7), attention 분해의 합이 실제 입력과 같다.
  - smoke에서 이미 보인 것(1 epoch, 판정에 쓰지 않음):
    - 기준 model의 "Neocortex가 바꾸는 항"의 비중이 0.042다(지금 checkpoint의 같은 칸은 0.57–0.69, 0단계 표).
    - 새 식에는 query와 무관한 큰 항(d − |k_j|)이 모든 query에 들어간다. 이 항이 그 자리를 차지했다.
    - y 발화율은 0.047 / 0.041로, 지금(0.026 / 0.027)보다 높다.
- **요약 스크립트 시험:** 지금 arm의 줄을 이름만 `_xl`로 바꾼 가짜 suite로 `summarize_xnor.py`를 돌렸다(시험 뒤 지움). V1 / V2 / V4는 0이고, V3은 입력 길이 시험의 입력 96 값(−0.12 / −0.21 %)을 그대로 재현했다. 한 칸 빼기 판정은 합성 값으로 시험했다(한 칸이 끌면 "one-cell (weak)", 고르면 "robust").

**0단계: 학습 없는 진단, 지금 checkpoint 36개 (`coupling_diag.py --arms now`; test split, best-validation weight, seed 평균)**

- **재현과 batch 불변성:** 36개 모두 새 코드에서 기록된 test MSE / MAE / n을 그대로 재현했다(차이 ≤ 2e-6, 아니면 스크립트가 멈춤). batch 불변성도 36개 모두 통과했다(최대 차이 4.8e-7). 결과 파일은 `classification/results/flif-v1-xnor-diag-now.{json,md}`다.
- **열의 뜻:**
  - "바꾸는 항 비중": attention neuron 입력을 세 항으로 나눈 크기 비중이다(11-08 방식). 기준 model은 Neocortex가 바꾸는 항, Spikformer식은 query가 바꾸는 항이다.
  - "위치 항 비중": 학습된 bias 항의 비중이다.
  - ΔMSE: test 때만 그 항을 없앴을 때의 test MSE 변화다.
  - 핵심 연산: syops가 세지 않는 q·kᵀ, 위치 덧셈, score × v다(window 하나, 모든 channel 행 합). 앞 숫자는 덧셈마다 0.9 pJ, 뒤 숫자는 정수 부분을 0.03 pJ로 센 값이다.

| model | 칸 | 바꾸는 항 비중 | 위치 항 비중 | ΔMSE % Neocortex 0 | ΔMSE % 위치 0 | ΔMSE % 내용 0 | y 발화율 | gate가 지우는 비율 | bias \|b\| 평균 / 최대 | 핵심 연산 µJ / window (0.9 pJ; 정수) |
|---|---|---|---|---|---|---|---|---|---|---|
| 기준 pop LIF | ETTh2 H96 | 0.673 | 0.327 | -1.55 | -0.17 | -1.55 | 0.0223 | 3.51 % | 0.020 / 0.070 | 0.172; 0.167 |
| 기준 pop LIF | ETTh2 H720 | 0.505 | 0.495 | -0.51 | -0.04 | -0.51 | 0.0214 | 3.55 % | 0.037 / 0.169 | 0.170; 0.166 |
| 기준 pop LIF | ETTm2 H96 | 0.185 | 0.813 | +1.18 | +1.44 | +1.16 | 0.0721 | 17.08 % | 0.137 / 0.555 | 0.335; 0.325 |
| 기준 pop LIF | ETTm2 H720 | 0.333 | 0.667 | +0.61 | -0.02 | +0.61 | 0.0315 | 7.84 % | 0.064 / 0.292 | 0.306; 0.299 |
| 기준 pop f-LIF | ETTh2 H96 | 0.611 | 0.389 | +1.20 | -0.18 | +1.20 | 0.0227 | 5.58 % | 0.022 / 0.079 | 0.176; 0.171 |
| 기준 pop f-LIF | ETTh2 H720 | 0.566 | 0.434 | +1.52 | +0.00 | +1.52 | 0.0217 | 6.31 % | 0.031 / 0.149 | 0.168; 0.164 |
| 기준 pop f-LIF | ETTm2 H96 | 0.160 | 0.836 | +0.18 | +2.08 | +0.24 | 0.0692 | 19.43 % | 0.148 / 0.679 | 0.339; 0.329 |
| 기준 pop f-LIF | ETTm2 H720 | 0.336 | 0.664 | +0.49 | +0.04 | +0.49 | 0.0302 | 9.17 % | 0.064 / 0.288 | 0.307; 0.299 |
| Spikformer식 | ETTh2 H96 | 0.559 | 0.441 | — | -0.07 | +1.18 | 0.0205 | 8.36 % | 0.036 / 0.141 | 0.175; 0.169 |
| Spikformer식 | ETTh2 H720 | 0.533 | 0.467 | — | +0.34 | -1.00 | 0.0227 | 10.55 % | 0.037 / 0.161 | 0.176; 0.171 |
| Spikformer식 | ETTm2 H96 | 0.167 | 0.833 | — | +3.29 | +1.48 | 0.0660 | 21.17 % | 0.158 / 0.688 | 0.341; 0.330 |
| Spikformer식 | ETTm2 H720 | 0.267 | 0.733 | — | +0.22 | +0.79 | 0.0227 | 10.69 % | 0.061 / 0.268 | 0.305; 0.300 |

- **기준 model의 내용 항은 전부 Neocortex에서 온다.** Neocortex가 침묵하는 token의 고정 query(q0)는 사실상 0이다(그 항의 평균 크기 0.0001–0.0004). 그래서 "Neocortex 0"과 "내용 0"이 거의 같다. 11-17 측정과 같은 숫자다(평균 −0.07 % / +0.84 %, 12개 중 6 / 9개가 양수).
- **위치 항이 쓸모 있는 칸은 ETTm2 H96 하나다.**
  - 그 칸에서 위치 항을 지우면 MSE가 기준 pop LIF +1.44 %, pop f-LIF +2.08 %, Spikformer식 +3.29 % 오른다.
  - 그 칸에서 위치 항 비중은 0.81–0.84다.
  - 다른 칸에서는 위치 항을 지워도 ±0.34 % 안이다.
  - 새 식은 학습 bias를 학습하지 않는 Log-PE로 바꾼다. 이 칸에서는 위치 정보를 잃을 수 있다. 두 model 모두에 해당하고, Spikformer식이 더 크게 기댄다.
- **점수의 97.5 %가 0이다.** dot product q·k가 0인 (query, key) 쌍의 비율이다. 세 model 모두 같다.
- **attention 핵심 연산 energy는 작다.** 0.17–0.34 µJ / window이고, head 재계산 energy(입력 96에서 Spikformer식 9.3–11.6 µJ, 기준 model 11.3–18.0 µJ)의 1–4 %다.

**판정 (사전 고정, `summarize_xnor.py`; 값이 빠지거나 중복되거나 유한하지 않으면 멈춤; 새 줄은 seq_len 96과 sha 하나여야 함):**
- 규칙은 지금까지와 같다. r = A / B − 1(test MSE)을 12쌍(4칸 × seed 3)에서 계산한다. 좋음: 평균 ≤ −1 %이고 8/12 이상 낮음. 나쁨: 그 거울. 나머지는 차이 없음. 칸별은 ±1 %와 2/3. 두 neuron 결론: 둘 다 같으면 그 판정, 하나만이면 "neuron에 따라 다름(약함)".
- **V1** 기준 XNOR − 기준 지금: 기준 model이 좋아지는가.
- **V2** Spikformer식 XNOR − Spikformer식 지금.
- **V3** 기준 XNOR − Spikformer식 XNOR: 새 식에서 기준 model의 앞섬.
- **V4** 격차의 변화: 쌍마다 g = r(V3) − r(지금 기준 − 지금 Spikformer식) (%p). 커짐: 평균 ≤ −1이고 8/12 음수. 줄어듦: 그 거울.
- **한 칸 빼기:** "차이 없음"이 아닌 판정마다 칸 하나를 뺀 9쌍 평균 네 개를 적는다. 넷 모두 같은 부호로 |평균| ≥ 1이면 "robust", 아니면 "한 칸 의존(약함)".
- **보고 전용:** MAE, validation L1, 첫 epoch 멈춤 수, 발화율, energy(head 재계산; attention 핵심 연산을 더한 값도), parameter, run 시간, 재학습 흔들림, 학습 뒤 진단(`coupling_diag.py --arms new`).

**읽는 법 (미리 적음):**
- **Neocortex 쪽 양성:** 다음이 모두 성립해야 한다.
  - V3 "좋음"이고 V4 "커짐"이다(두 neuron 모두, 또는 한 neuron이라도 robust).
  - 학습 뒤 진단에서 "Neocortex가 바꾸는 항"의 비중과 "Neocortex 0" ΔMSE가 지금보다 크다.
  - y가 퇴화하지 않았다(거의 0이거나 Hippocampus spike를 대부분 지우는 상태가 아님).
- **attention만의 개선:** V1과 V2가 함께 "좋음"이고 V3 / V4가 차이 없음이다. 두 model에 공통으로 쓸 수 있는 더 나은 점수 식이라는 뜻이다. Neocortex 주장의 근거로는 쓰지 않는다.
- **음성:** V3와 V4가 차이 없음이다. 그러면 attention 점수 식 교체는 멈춘다.
- **2단계로 넘어가는 조건 (사용자 결정 11-18의 2번):** 어느 neuron에서도 V1이 "좋음"이 아니고 V4가 "커짐"이 아니면, 2단계(긴 입력에 맞춘 학습 설정 다시 고르기)를 따로 사전 고정하고 진행한다. 하나라도 있으면 결과를 보고하고 사용자 결정을 기다린다.

**사전 예상:**
- V1 / V2 / V3: 모두 차이 없음(두 neuron 모두). 다만 ETTm2 H96 칸은 V1·V2 모두 나빠질 수 있다. 0단계에서 학습 bias가 쓸모 있는 위치 정보를 나른 유일한 칸이고, 새 식은 그것을 학습하지 않는 Log-PE로 바꾸기 때문이다. Spikformer식이 그 bias에 더 크게 기대므로(+3.29 %), 그 칸에서는 V2가 V1보다 더 나빠질 것이다.
- V4: 변화 없음.
- 진단:
  - 기준 model의 "Neocortex가 바꾸는 항" 비중은 지금보다 작아진다(smoke 0.042). 새 식의 query와 무관한 항(d − |k_j|)이 모든 query에 들어가기 때문이다. 그러면 이 후보는 보고서가 기대한 방향(Neocortex 항이 bias에 덮이지 않게 함)과 반대로 작동한다.
  - y 발화율과 attention gate가 지우는 Hippocampus spike 비율은 지금보다 높아진다.
  - "위치 항 0" ΔMSE는 지금처럼 ETTm2에서 더 크다.
- energy: attention 핵심 연산을 0.9 pJ로 세면 새 식이 몇 배 비싸다(smoke ETTh2 H96: 1.00 µJ 대 지금 0.17 µJ). 정수 덧셈 0.03 pJ로 세면 더 싸다(0.07 µJ). head 재계산 energy 자체는 비슷하다.
- 2단계로 넘어간다(위 조건이 성립한다).

**실행:**
- NSMT/에서 tmux `flif_xnor`으로 `bash scripts/gpu_pool2.sh nsmt_flif_v1/classification/scripts/queues/xnor-20261118.txt 0,1,2,3 2>&1 | tee -a nsmt_flif_v1/forecasting/results/flif-v1-ett-xnor-pool.log`을 띄운다(GPU 하나에 run 하나).
- 대기열은 `bash nsmt_flif_v1/classification/scripts/make_queue_xnor.sh`로 만든다(39개: 재학습 3, 그다음 ETTm2, ETTh2).
- 결과 줄: `nsmt_flif_v1/forecasting/results/flif-v1-ett-xnor/raw.txt`, `…/flif-v1-ett-xnor-repro/raw.txt`.
- 끝나면(classification 폴더):
  1. pool 기록을 `pool_runs.txt`로 복사한다.
  2. `python energy_recount_ett.py --suite flif-v1-ett-xnor`(와 `-repro`)를 돌린다.
  3. `python coupling_diag.py --arms new --out_json results/flif-v1-xnor-diag-new.json --out_md results/flif-v1-xnor-diag-new.md`를 돌린다.
  4. `python summarize_xnor.py --diag_now results/flif-v1-xnor-diag-now.json --diag_new results/flif-v1-xnor-diag-new.json`을 돌린다.
- pool이 도는 동안 저장소의 기존 코드와 실행 스크립트를 고치지 않는다. 끝나는 시각은 어림하지 않는다.

**한계:**
- XNOR + Log-PE는 self-attention forecasting에서 시험된 방법이다. 두 경로를 잇는 cross-attention, head 차원 4–8, ETT에서는 시험된 적이 없다.
- 공식 코드와 Log-PE 식이 다르다(위). 결과가 나빠도 "공식 구현이 나빴다"로 읽을 수 없고, 거꾸로도 마찬가지다.
- 0단계와 학습 뒤 진단의 test 때만 하는 제거(Neocortex 0, 위치 0, 내용 0)는 그 항을 쓰도록 학습된 model에서 재는 것이다. 절대값보다 arm 사이 차이로 읽는다.
- attention 핵심 연산 energy는 내가 정한 계산 관행이다(위 docstring). memory 접근 비용은 세지 않는다.
- 지금 arm은 다른 날, 다른 sha에서 학습됐다. 짝은 seed로만 맞춘다.
- 입력 96만 본다. ETT만 본다. seed 3개, 탐색 수준이다.

**not run (보류):** 발화율 배율만(S-N), bias만 제거(S-B), XNOR에서 memory 끔·순서 섞기 대조, 입력 336 / 720에서 XNOR, Hamming(SDHA)·거리 감쇠, CinC·MIT-BIH.

**commit:** 이 항목과 코드·스크립트·점검·smoke 결과·0단계 진단 결과를 commit 하고 `exp/nsmt-flif-neo`만 push 한 뒤 pool을 시작한다. 이 commit이 run들의 sha가 된다.

---

## 2026-11-18 19:38 KST — 결과: 결합부 attention 교체 시험, XNOR + Log-PE (39 run, 사전 고정 `7b2e186e6`) — **기준 model은 좋아지지 않았다(V1 두 neuron 모두 차이 없음, R −0.17 / +0.24 %). Spikformer식도 그대로다(V2 +0.20 %). 새 식에서도 기준 model과 Spikformer식의 차이는 없고(V3 −0.49 / −0.16 %), 격차도 바뀌지 않았다(V4 −0.37 / +0.05 %p).** 미리 적은 읽는 법으로 "음성"이므로 attention 점수 식 교체는 멈춘다. 2단계 조건(어느 neuron에서도 V1 "좋음"이 아니고 V4 "커짐"이 아님)이 성립하므로 2단계를 따로 사전 고정한다(다음 항목). **정정:** 같은 seed로 다시 학습한 3 run이 다른 날·다른 sha의 run을 비트 단위로 그대로 재현했다. 사전 고정 항목과 이전 항목 여러 곳의 "GPU 연산이 비트 단위로 재현되지 않는다"는 틀렸다

**branch / 기준:** `exp/nsmt-flif-neo`, 사전 고정 commit `7b2e186e6`(새 run 39개 모두 이 sha). 사전 고정은 2026-11-18 17:10 항목이다.

**실행:** tmux `flif_xnor`, GPU 4장에 run 하나씩, 17:11:09 시작, 18:57:04 마지막 run 끝. RESULT 39(재학습 3 + 새 식 36), SKIP 0. 이 시간에 다른 대화의 작업이 같은 GPU에서 돌았다(18:08부터).

**후처리 (사전 고정 순서 그대로, classification 폴더):**
1. pool 기록 `forecasting/results/flif-v1-ett-xnor-pool.log`를 `flif-v1-ett-xnor/pool_runs.txt`와 `flif-v1-ett-xnor-repro/pool_runs.txt`로 복사했다(START / DONE 39쌍).
2. `python energy_recount_ett.py --suite flif-v1-ett-xnor` → 36 run, test MSE 36/36 재현, "all checks passed". `--suite flif-v1-ett-xnor-repro` → 3 run, 3/3 재현, "all checks passed".
3. `python coupling_diag.py --arms new --out_json results/flif-v1-xnor-diag-new.json --out_md results/flif-v1-xnor-diag-new.md` → 36 run 모두 기록된 test MSE / MAE / n을 재현했다(차이 ≤ 2e-6이 아니면 스크립트가 멈춤). batch 불변성 36/36 통과(최대 차이 4.8e-7). 결과 파일 `classification/results/flif-v1-xnor-diag-new.{json,md}`.
4. `python summarize_xnor.py --diag_now results/flif-v1-xnor-diag-now.json --diag_new results/flif-v1-xnor-diag-new.json` → `classification/results/flif-v1-xnor-summary.md`.

**나쁜 것 먼저:**
- 기준 model이 Neocortex를 쓰게 만들려던 후보가 아무것도 바꾸지 못했다. 기준 model, Spikformer식, 둘의 격차 모두 차이 없음이다.
- 칸 하나에서 Spikformer식이 새 식으로 나빠졌다(V2 ETTh2 H96 +1.18 %, 칸 판정 "나쁨"). 사전 예상은 ETTm2 H96에서 나빠진다는 것이었는데, ETTm2 H96은 +0.06 %로 그대로였다.
- - 새 식은 사전 예상대로 "Neocortex가 바꾸는 항"의 비중을 크게 줄였다(기준 model 평균 0.42 → 0.06). 점수의 약 2/3가 query와 무관한 항이 됐다. 보고서가 기대한 방향(Neocortex 항이 bias에 덮이지 않게 함)과 반대다.

**test MSE (seed 42 / 7 / 2026 평균 ± 표준편차, best-validation weight, 입력 96):**

| model | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 |
|---|---|---|---|---|
| Spikformer식, 지금 | 0.2903 ± 0.0012 | 0.4223 ± 0.0024 | 0.1775 ± 0.0007 | 0.4034 ± 0.0016 |
| Spikformer식, XNOR + Log-PE | 0.2938 ± 0.0029 | 0.4197 ± 0.0069 | 0.1776 ± 0.0007 | 0.4041 ± 0.0017 |
| 기준 pop LIF, 지금 | 0.2931 ± 0.0045 | 0.4157 ± 0.0011 | 0.1776 ± 0.0004 | 0.4036 ± 0.0005 |
| 기준 pop LIF, XNOR + Log-PE | 0.2927 ± 0.0042 | 0.4134 ± 0.0027 | 0.1771 ± 0.0015 | 0.4047 ± 0.0030 |
| 기준 pop f-LIF, 지금 | 0.2904 ± 0.0039 | 0.4166 ± 0.0055 | 0.1782 ± 0.0011 | 0.4036 ± 0.0031 |
| 기준 pop f-LIF, XNOR + Log-PE | 0.2903 ± 0.0052 | 0.4202 ± 0.0027 | 0.1778 ± 0.0009 | 0.4050 ± 0.0023 |

**판정 (r = A / B − 1, test MSE, %; 12쌍 = 4칸 × seed 3; 좋음 = 평균 ≤ −1 %이고 8/12 낮음, 나쁨은 그 거울):**

| 비교 | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | R % | A가 낮은 쌍 | 판정 |
|---|---|---|---|---|---|---|---|
| V1 pop LIF: 기준 XNOR − 기준 지금 | −0.13 | −0.54 | −0.28 | +0.26 | −0.17 | 6/12 | 차이 없음 |
| V1 pop f-LIF: 기준 XNOR − 기준 지금 | −0.05 | +0.88 | −0.23 | +0.36 | +0.24 | 4/12 | 차이 없음 |
| V2 Spikformer식 XNOR − 지금 | +1.18 (칸: 나쁨) | −0.63 | +0.06 | +0.17 | +0.20 | 4/12 | 차이 없음 |
| V3 pop LIF: 기준 XNOR − Spikformer식 XNOR | −0.36 | −1.47 (칸: 좋음) | −0.27 | +0.13 | −0.49 | 9/12 | 차이 없음 |
| V3 pop f-LIF: 기준 XNOR − Spikformer식 XNOR | −1.16 (칸: 좋음) | +0.16 | +0.13 | +0.23 | −0.16 | 5/12 | 차이 없음 |
| (참고) pop LIF: 기준 지금 − Spikformer식 지금 | +0.96 | −1.57 (칸: 좋음) | +0.08 | +0.04 | −0.12 | 6/12 | 차이 없음 |
| (참고) pop f-LIF: 기준 지금 − Spikformer식 지금 | +0.04 | −1.35 (칸: 좋음) | +0.43 | +0.03 | −0.21 | 6/12 | 차이 없음 |

- **V4 격차의 변화** (쌍마다 g = r(V3) − r(참고), %p; 음수 = 새 식에서 기준 model이 더 앞섬): pop LIF 평균 −0.37(음수 6/12), pop f-LIF +0.05(6/12). 둘 다 "변화 없음"이다. 칸별로는 ETTh2 H96이 −1.32 / −1.20, ETTh2 H720이 +0.10 / +1.51이다.
- **결론 (두 neuron 규칙):** V1 차이 없음, V2 차이 없음, V3 차이 없음, V4 변화 없음.
- 모든 판정이 "차이 없음 / 변화 없음"이라 한 칸 빼기는 적용되지 않는다.
- energy(head 재계산)의 새 식 / 지금 비율은 1.01–1.02다.

**같은 seed 재학습 (참고 run 3개; ETTh2 H96 seed 42, 입력 96, 지금 식):**

| model | 원래 run (sha) | 재학습 (`7b2e186e6`) |
|---|---|---|
| Spikformer식 | MSE 0.291610, MAE 0.336512, validation 0.311086 (`f0950c9a1`) | 모두 같음 |
| 기준 pop LIF | 0.287947 / 0.332963 / 0.312045 (`16052238e`) | 모두 같음 |
| 기준 pop f-LIF | 0.286712 / 0.332825 / 0.312065 (`16052238e`) | 모두 같음 |

- 마지막 epoch의 MSE와 energy(total_fft_uJ)도 같다. 원래 run은 다른 날, 다른 code 버전에서 학습한 것이다.

**정정 (내 실수):**
- 사전 고정 항목(17:10)에 "이 GPU에서는 같은 seed라도 학습이 비트 단위로 재현되지 않으므로 재학습 3개는 참고값"이라고 적었다. `summarize_xnor.py`의 설명문에도 같은 문장이 있다. 틀렸다.
- 학습 code는 처음부터 결정적으로 돌도록 설정돼 있다. `classification/config.py`의 `set_random_seed`(19–34행)가 cuDNN 결정 모드, cuBLAS workspace 설정, `torch.use_deterministic_algorithms(True)`를 켠다. 학습마다 이 함수를 부른다.
- 같은 문장은 이전 항목 여러 곳에도 있다(11-04 이후 결과 항목의 "기준선은 다른 날 학습됐다. GPU 연산은 비트 단위로 재현되지 않으므로 짝은 seed로만 맞춘다" 등, 이 파일 6148·6292·6712·6921·7110행 근처). 측정한 적은 없고, 내가 가정을 사실처럼 옮겨 적은 것이다.
- **판정에 미치는 영향:** 없다. 그 항목들은 "짝은 seed로만 맞춘다"는 보수적인 처리를 했고, 재학습이 같다면 다른 날 run을 다시 쓰는 것은 같은 code로 다시 돌린 것과 같다. 이번 결과는 오히려 기존 run 재사용의 근거를 강하게 한다.
- **아직 모르는 것:** 확인한 것은 입력 96의 3 run이다. 다른 GPU 종류, 다른 library 버전에서는 확인하지 않았다. 다음 항목의 입력 720 재학습 3 run(보고 전용)이 하나를 더 확인한다.
- 사전 고정 항목과 이전 항목, `summarize_xnor.py`의 설명문은 고치지 않는다(기록은 덧붙이기만 함; 설명문은 사전 고정된 판정 code이므로 그대로 둔다).

**학습 뒤 진단 (`coupling_diag.py --arms new`; test split, best-validation weight, seed 평균):**

네 칸 × seed 3의 평균이다. "바뀌는 항"은 query가 바꾸는 점수 부분이다(기준 model에서는 Neocortex; 기준점은 기준 model은 Neocortex가 침묵하는 token의 고정 query, Spikformer식은 0). "고정 항"은 query와 무관한 부분이다(새 식의 d − |k_j|). 세 비중의 합은 1이다.

| model | 바뀌는 항 비중 | 위치 항 비중 | 고정 항 비중 | Neocortex 0 ΔMSE | attention spike 비율 | y 발화율 | gate가 지우는 Hippocampus spike | 점수 배율 | attention 핵심 연산 µJ (0.9 pJ / 정수 0.03 pJ) |
|---|---|---|---|---|---|---|---|---|---|
| Spikformer식, 지금 | 0.382 | 0.618 | 0.000 | — | 0.0105 | 0.0330 | 12.69 % | 0.125 (고정) | 0.249 / 0.242 |
| Spikformer식, XNOR + Log-PE | 0.054 | 0.291 | 0.655 | — | 0.0716 | 0.0474 | 10.71 % | 0.0187–0.0538 | 1.058 / 0.086 |
| 기준 pop LIF, 지금 | 0.424 | 0.576 | 0.000 | −0.07 % | 0.0109 | 0.0368 | 8.00 % | 0.125 (고정) | 0.246 / 0.239 |
| 기준 pop LIF, XNOR + Log-PE | 0.059 | 0.286 | 0.655 | +0.90 % | 0.0683 | 0.0509 | 10.98 % | 0.0190–0.0442 | 1.046 / 0.088 |
| 기준 pop f-LIF, 지금 | 0.418 | 0.581 | 0.001 | +0.84 % | 0.0121 | 0.0359 | 10.12 % | 0.125 (고정) | 0.248 / 0.241 |
| 기준 pop f-LIF, XNOR + Log-PE | 0.058 | 0.286 | 0.656 | +1.19 % | 0.0789 | 0.0512 | 10.74 % | 0.0198–0.0461 | 1.049 / 0.088 |

- 점수 배율은 새 식에서 학습되는 sigmoid(s)다. 처음 값 0.018에서 0.019–0.054로 조금 커졌다.
- attention spike 비율(점수가 문턱을 넘은 비율)은 새 식에서 6–7배다(0.0105–0.0121 → 0.0683–0.0789). 문턱이 0.5로 낮고 query와 무관한 항이 모든 쌍에 더해지기 때문으로 보인다(따로 재지 않음).
- **위치 항을 지우면 (ΔMSE, 칸별):** 새 식에서는 −1.60 ~ +0.45 %로, 어느 칸도 +0.5 % 넘게 나빠지지 않았다. 지금 식에서 위치 bias가 쓸모 있던 ETTm2 H96(+1.44 / +2.08 / +3.29 %)에서도 새 식의 Log-PE를 지우면 −0.26 / −0.63 / −0.96 %다(기준 pop LIF / pop f-LIF / Spikformer식).
- **Neocortex 0:** 새 식에서 손해가 조금 커졌다(pop LIF −0.07 → +0.90 %, pop f-LIF +0.84 → +1.19 %). 다만 새 식에서는 q를 0으로 바꾸면 점수 크기도 바뀐다(−|q_i| 항). 그래서 순수한 내용 제거가 아니다. 성능 판정(V1·V3)이 차이 없음이므로 이 차이를 Neocortex 이용의 증거로 쓰지 않는다.
- y는 퇴화하지 않았다(0.047–0.051).
- 칸별 값은 `flif-v1-xnor-diag-new.md`와 `flif-v1-xnor-summary.md`에 있다.
- **energy에 attention 핵심 연산을 더하면 (0.9 pJ / 덧셈):** Spikformer식 지금 대비 새 식 Spikformer식 1.09, 기준 pop LIF 1.24 → 1.33, 기준 pop f-LIF 1.50 → 1.60배다(head 재계산만이면 1.02, 1.25 → 1.26, 1.51 → 1.53).

**보고 전용:**
- **첫 epoch 멈춤** (validation 최저가 첫 epoch인 run, 12개 중): Spikformer식 지금 2 → XNOR 3, 기준 pop LIF 1 → 3, 기준 pop f-LIF 2 → 2.
- **학습 길이:** 기준 pop f-LIF XNOR의 ETTm2 H96 두 run이 길게 학습했다(seed 42: 최저 epoch 26, 37 epoch, 3352 s; seed 2026: 13, 24 epoch, 2583 s). 그 두 run의 test MSE는 0.176781 / 0.178054다.
- **발화율:** Neocortex(rho_neo) 0.0328 → 0.0348(pop LIF), 0.0371 → 0.0403(pop f-LIF). Hippocampus(rho_hippo)는 세 model 모두 0.06 안팎으로 조금 늘었다(Spikformer식 0.0560 → 0.0609).
- **parameter:** model마다 375개 줄었다(ETTh2 H96 Spikformer식 169,656 → 169,281; 기준 model 175,544 → 175,169).
- **MAE:** 같은 방향이다. 판정에는 쓰지 않는다(`flif-v1-xnor-summary.md`).

**사전 예상과 대조:**

| 예상 | 결과 | 맞음? |
|---|---|---|
| V1 / V2 / V3 모두 차이 없음 | 모두 차이 없음 | 맞음 |
| ETTm2 H96에서 V1·V2가 나빠지고, V2가 더 나빠짐 | V1 −0.28 / −0.23, V2 +0.06 %, 모두 차이 없음 | 틀림 |
| V4 변화 없음 | 두 neuron 모두 변화 없음 | 맞음 |
| 기준 model의 Neocortex가 바꾸는 항 비중이 작아짐 | pop LIF 0.424 → 0.059, pop f-LIF 0.418 → 0.058 | 맞음 |
| y 발화율과 gate가 지우는 비율이 높아짐 | y는 세 model 모두 늘었다(0.033–0.037 → 0.047–0.051). gate는 기준 model에서 늘고(8.00 → 10.98 %, 10.12 → 10.74 %), Spikformer식에서는 줄었다(12.69 → 10.71 %) | 대체로 맞음 (Spikformer식 gate는 틀림) |
| 위치 항 0 ΔMSE는 지금처럼 ETTm2에서 더 큼 | 새 식에서는 어느 칸도 +0.5 % 미만; ETTm2 H96은 음수 | 틀림 |
| attention 핵심 연산 energy: 0.9 pJ면 새 식이 몇 배, 정수 0.03 pJ면 더 쌈; head 재계산 energy는 비슷 | 1.05 대 0.25 µJ(약 4.2배); 정수로 세면 0.09 대 0.24 µJ; head 재계산 비율 1.01–1.02 | 맞음 |
| 2단계로 넘어감 | 조건 성립 | 맞음 |

**읽는 법 적용:**
- "음성"(V3와 V4가 차이 없음)이다. attention 점수 식 교체는 여기서 멈춘다. 보고서의 다른 후보(발화율 배율만, bias만 빼기, Hamming 거리 등)는 돌리지 않는다.
- "attention만의 개선"(V1과 V2가 함께 좋음)도 아니다.
- 2단계 조건이 성립한다. 2단계는 다음 항목에서 사전 고정한다.

**결론:**
- 결합부 점수 식을 XNOR + Log-PE로 바꿔도, 입력 96의 ETT 네 칸에서 기준 model도 Spikformer식도 좋아지지 않았고 둘의 격차도 그대로다.
- - 새 식에서 query(기준 model에서는 Neocortex)가 바꾸는 점수 부분은 지금 식보다 훨씬 작다(0.42 → 0.06). 점수의 약 2/3가 query와 무관한 항이고, 학습되는 위치 bias가 하던 일(ETTm2 H96)을 Log-PE가 대신하지 않았다.
- 결합부 점수 식이 기준 model과 Spikformer식의 격차를 막고 있다는 근거는 이 시험에서 나오지 않았다.

**한계:**
- 사전 고정의 한계 그대로다: cross-attention과 작은 head에서 처음 시험한 방법이고, Log-PE 식은 공식 code와 다르며, 입력 96·ETT만 보고 seed 3개다.
- 지금 arm은 다른 날 학습한 run을 다시 썼다. 위 재학습 결과로 보면 다시 돌려도 같은 값이 나왔을 것이다(입력 96의 3 run으로 확인).

**not run (보류):** 사전 고정 항목의 목록 그대로(발화율 배율만, bias만 제거, XNOR에서 memory 끔·순서 섞기 대조, 입력 336 / 720에서 XNOR, Hamming·거리 감쇠, CinC·MIT-BIH). 이번 결과가 음성이므로 다시 열지 않는다.

**산출물 (Git):**
- `nsmt_flif_v1/forecasting/results/flif-v1-ett-xnor/{raw.txt, pool_runs.txt, energy_recount.csv}`
- `nsmt_flif_v1/forecasting/results/flif-v1-ett-xnor-repro/{raw.txt, pool_runs.txt, energy_recount.csv}`
- `nsmt_flif_v1/classification/results/flif-v1-xnor-diag-new.{json,md}`, `flif-v1-xnor-summary.md`
- checkpoint, TensorBoard, stdout, pool log 원본은 로컬(`forecasting/log/flif-v1-ett-xnor*/`, `forecasting/results/flif-v1-ett-xnor-pool.log`).

**commit / tag:** 이 항목과 결과 파일을 commit 하고 annotated tag `exp/nsmt-flif-neo-20261118-xnor`를 붙인다. `exp/nsmt-flif-neo`와 이 tag만 push 한다. commit hash는 이 commit 안에 적을 수 없으므로 tag로 가리킨다.

---

## 2026-11-18 19:39 KST — 사전 고정 + 실행 준비 (학습 전): 긴 입력에서 learning rate 다시 고르기 (사용자 결정 11-18의 2번) — 입력 336 / 720에서 세 model(Spikformer식, 기준 model pop LIF / pop f-LIF)의 learning rate(lr)를 {0.00005, 0.0001, 0.00025, 0.0005(지금 값)} 중에서 seed 42의 validation으로 다시 고른다. 고른 lr이 지금 값이 아니면 seed 7 / 2026을 더 돌려, 지금 lr과 비교하고 기준 model과 Spikformer식을 다시 비교한다. 1단계(고르기) 72 run과 같은 seed 재학습 확인 3 run, 2단계(확인) 최대 48 run이다. 학습 code는 바꾸지 않는다. 실행 스크립트에 환경 변수 `LR`만 더했고, 비워 두면 명령줄이 24/24 같다. smoke 4/4

**직전 commit:** `057e81577` (XNOR 결과, tag `exp/nsmt-flif-neo-20261118-xnor`). branch `exp/nsmt-flif-neo`.

**사용자 요청 (11-18, 원문):** "1. 진행 2. 1번에서 개선이 없으면 진행". 2번은 "긴 입력에 맞춘 학습 설정 다시 고르기"다. 입력 720에서 run 2/3가 첫 epoch에 멈춘 문제를 다룬다. 직전 항목에서 1번(XNOR)은 개선이 없었고, 미리 적은 2단계 조건이 성립했다.

**질문:**
- 입력 336 / 720에서 lr을 그 길이에 맞게 다시 고르면 각 model이 좋아지는가(S1).
- 각자 고른 lr에서 기준 model과 Spikformer식의 차이가 생기거나 격차가 바뀌는가(S2 / S3).
- 입력 길이 시험(11-17, 11-18)은 "입력 96에서 정한 설정 그대로"였다. 그 결론("길이를 늘려도 격차 없음, 길이 방향을 닫음")이 학습 설정 탓인지 확인하는 것이다.

**왜 lr이고, 왜 아래쪽만 보는가 (근거):**
- 입력 720의 run은 첫 epoch 뒤 바로 과적합한다. 예를 들어 Spikformer식 ETTm2 H720 seed 7(입력 720)은 train L1이 0.371 → 0.329 → 0.309 → … → 0.281로 계속 내려가는데, validation L1은 첫 epoch의 0.3666이 가장 낮고 그 뒤 0.372–0.382로 올라간다.
- 세 model만 보면, validation 최저가 첫 epoch인 run의 수는 다음과 같다(칸마다 9 run).

| 입력 | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 |
|---|---|---|---|---|
| 336 | 1 | 8 | 4 | 9 |
| 720 | 4 | 8 | 7 | 9 |

- 예측 head는 입력이 길수록 커진다(token 수 × 64 × 예측 길이). ETTm2 H720 입력 720 model의 parameter는 8.33 M이고 대부분 head다.
- 큰 걸음이면 첫 epoch 안에서 과적합이 끝난다. 그래서 lr을 낮추는 쪽만 본다. 더 큰 lr(0.001 이상)은 돌리지 않는다.
- lr 말고 과적합을 다룰 다른 손잡이(dropout, weight decay, head 크기, patch)는 이번에 보지 않는다. 사용자가 이름을 든 것이 lr이고, forecasting wrapper에는 dropout이 없어서 code를 바꿔야 한다.

**무엇을 바꾸나:** lr만. 나머지는 입력 길이 시험과 같다: patch 8, stride 4, embedding 64, head 8(ETTh2) / 16(ETTm2), layer 수, batch 64, weight decay 0.06, reduce scheduler(validation이 2 epoch 좋아지지 않으면 lr × 0.1), epoch 100(ETTh2) / 50(ETTm2), patience 10, L1 손실, best-validation weight로 test, `--no-bias`, T_h = 4.

**model:** Spikformer식 `spk_ssa`, 기준 model `nsmt4q_pop_lif_msn` / `nsmt4q_pop_flif_msn`(Neocortex MS query population). 기준 model이 pop LIF와 pop f-LIF 둘 다 들어간다.

**칸:** ETTh2 / ETTm2 × H96 / H720, 입력 336과 720.

**1단계 (고르기, seed 42만):**
- 새 lr {0.00005, 0.0001, 0.00025} × 3 model × 입력 2 × 4칸 = **72 run**.
- lr 0.0005는 입력 길이 시험의 run을 다시 쓴다(suite `flif-v1-ett-len336` sha `c9bef7da0`, `flif-v1-ett-len720` sha `fdeaa24d3`).
- 다시 써도 되는 근거:
  - 학습 code는 결정적으로 돈다(`config.set_random_seed`).
  - 직전 항목에서 같은 seed 재학습 3개가 다른 날·다른 sha의 run을 비트 단위로 재현했다.
  - 실행 스크립트를 고친 뒤에도 `LR`을 비우면 명령줄이 같다(아래 점검).
  - 확인 삼아 입력 720 ETTh2 H96 seed 42를 세 model 모두 지금 lr로 다시 돌린다(suite `flif-v1-ett-lr-repro`, **3 run**, 보고 전용).
- **고르는 규칙 (validation만, test는 보지 않음):**
  - model과 입력 길이마다 s(lr) = 네 칸의 [validation L1(lr) / validation L1(0.0005) − 1]의 평균(%)을 구한다.
  - s가 가장 낮은 lr을 고른다.
  - 다른 lr이 0.0005보다 엄밀히 낮을 때만 바꾼다. 같으면 0.0005를 둔다.
  - `select_lrlong.py`가 고르고 `classification/results/flif-v1-lrlong-selected.json`에 적는다. 줄이 빠지거나 겹치거나, 값이 유한하지 않거나, seq_len·lr·run 폴더가 맞지 않으면 멈춘다.

**2단계 (확인):**
- 고른 lr이 0.0005가 아닌 (model, 입력 길이)마다 seed 7 / 2026 × 4칸 = 8 run을 더 돌린다. 최대 6 × 8 = **48 run**이다.
- seed 42 run은 1단계 run을 그대로 쓴다.
- 0.0005를 고른 경우 그 model의 "고른 arm"은 지금 arm과 같다(새 run 없음).

**판정 (사전 고정, `summarize_lrlong.py`; 입력 길이마다 따로):**
- r = A / B − 1 (test MSE). 12쌍 = 4칸 × seed 3. 좋음 = 평균 ≤ −1 %이고 8/12 낮음. 나쁨은 그 거울. 칸 판정 ±1 %, 2/3.
- **S1** 고른 lr − 0.0005, model마다: lr을 다시 고르면 그 model이 좋아지는가.
- **S2** 기준 model(자기가 고른 lr) − Spikformer식(자기가 고른 lr), neuron마다: 주 비교.
- **S3** 격차의 변화: 쌍마다 g = r(S2) − r(둘 다 0.0005) (%p). 커짐 = 평균 ≤ −1이고 8/12 음수. 줄어듦은 그 거울. "둘 다 0.0005"는 입력 길이 시험의 주 비교(L1)와 같은 값이다.
- **두 neuron 규칙:** 둘 다 같은 판정이면 그 판정. 하나만이면 "neuron에 따라 다름(약함)".
- **한 칸 빼기:** "차이 없음"이 아닌 판정마다 칸 하나를 뺀 9쌍 평균 네 개를 적는다. 넷 모두 같은 부호로 |평균| ≥ 1이면 "robust", 아니면 "한 칸 의존(약함)".
- **보고 전용:**
  - seed 42의 고르기 표: 모든 lr의 validation s와, 참고로 test 비율. 같은 설정에서 lr만 바꿨을 때의 변화를 나란히 보인다. test는 고르기에 쓰지 않는다.
  - 첫 epoch 멈춤 수, epoch 수, run 시간, MAE, energy(head 재계산), 발화율, 재학습 확인.

**읽는 법 (미리 적음):**
- **S1 "좋음"인 model:** 그 입력 길이에서 0.0005로 낸 숫자가 그 model을 낮게 평가했다는 뜻이다.
- **긴 입력에서 기준 model이 앞섬:** S2 "좋음"이고 S3 "커짐"이다(두 neuron 모두, 또는 한 neuron이라도 robust). 그러면 "입력 길이 방향을 닫는다"는 결론은 학습 설정 탓이었다. 보고하고 사용자 결정을 기다린다(길이 방향을 다시 열지 등).
- **결론 유지:** S2 차이 없음이고 S3 변화 없음이다. lr을 다시 골라도 입력 길이 시험의 결론이 그대로다.
- **기준 model이 뒤짐:** S2 "나쁨" 또는 S3 "줄어듦"이다. 보고한다.
- **lr만으로는 안 됨:** 고른 lr에서도 첫 epoch 멈춤이 run의 절반 이상이면, lr만으로는 과적합을 풀지 못한 것이다. 다른 손잡이(dropout, weight decay, head 크기, patch)는 시험하지 않았다고 적는다.
- **가장자리:** 어떤 (model, 입력 길이)가 가장 낮은 0.00005를 고르면 lr 범위가 그 model의 최적값을 감싸지 못한 것이다. 보고하고, 사용자 결정 없이 범위를 넓히지 않는다.
- 이 단계가 끝나면 결과를 보고하고 사용자 결정을 기다린다. 미리 허락된 다음 단계는 없다.

**사전 예상:**
- 고르기: 입력 720에서는 세 model 모두 0.0005보다 낮은 lr을 고른다. 입력 336에서는 셋 중 둘 이상이 그렇다.
- 가장자리: 입력 720에서 적어도 한 model이 0.00005를 고른다.
- 첫 epoch 멈춤: 고른 lr에서 줄지만, H720 칸에서는 여전히 1/3 이상이다.
- S1: 입력 길이마다 많아야 한 model이 "좋음"이고 나머지는 차이 없음이다. 첫 epoch weight도 이미 early stopping으로 고른 것이고, lr을 낮춰도 head가 큰 것은 그대로이기 때문이다.
- S2: 두 입력 길이 모두 두 neuron 차이 없음. S3: 변화 없음.

**코드 / 스크립트 (학습 code는 그대로):**
- `forecasting/scripts/run_ett_mixer.sh`, `run_ett_dual.sh`: 환경 변수 `LR`.
  - 비우면 지금과 같다.
  - 주면 dataset 설정 뒤에 `-lr $LR`을 붙인다(argparse는 마지막 값을 씀).
  - run 폴더를 `+epoch+E+lr+$LR+`로 찾고, RESULT 줄에 `lr=`을 더한다.
  - `LR`은 Python이 float를 찍는 모양으로 써야 한다(0.0001, 0.00025, 5e-05). 아니면 폴더를 못 찾아 SKIP이 된다(fail-closed).
- 새 `classification/scripts/make_queue_lrlong.sh`: 1단계 대기열 75개를 만든다. 재학습 3개가 먼저, 그다음 입력 720 → 336, ETTm2 → ETTh2, 낮은 lr부터다.
- 새 `classification/select_lrlong.py`: 위 고르는 규칙대로 고르고, 2단계 대기열을 만든다.
- 새 `classification/scripts/lrlong_driver.sh`: 1단계 pool → (RESULT 75, SKIP 0이 아니면 멈춤) → 고르기 → 2단계 pool. 모든 줄을 `forecasting/results/flif-v1-ett-lrlong-pool.log`에 남긴다.
- 새 `classification/summarize_lrlong.py`: 위 판정. 저장된 고르기 JSON이 새로 고른 것과 다르면 멈춘다. 새 run이 sha 하나가 아니어도 멈춘다.
- suite: 입력 길이와 lr마다 하나다(`flif-v1-ett-lr<L>-<lr>`). 같은 suite 안에서 run 폴더 이름에 입력 길이가 들어가지 않기 때문이다.

**점검 (fail-closed):**
- **명령줄 동일 (`LR` 비움):** 가짜 python(인자만 적고 끝남)으로 고치기 전 / 뒤 실행 스크립트를 돌렸다. 6 조건(`spk_ssa`, `spk_ssa_xl`, 기준 pop LIF / pop f-LIF, `nsmt4q_pop_lif_msn_nomem`, `nsmt4q_pop_flif_msn_xl`) × ETTh2 / ETTm2 × 입력 96 / 720 = 24개가 모두 같다. `LR=0.0001`이면 `-lr 0.0001` 두 인자만 더해진다.
- **smoke** (1 epoch, ETTh2 H96 seed 42, 입력 720, suite `smoke-lrlong-20261118` / `-def`, RESULT 4, SKIP 0):

| 조건 | LR | test MSE | logargs의 lr | 폴더의 lr | RESULT lr= | 1 epoch 시간 |
|---|---|---|---|---|---|---|
| spk_ssa | 0.0001 | 0.321704 | 0.0001 | `+lr+0.0001+` | 0.0001 | 93 s |
| 기준 pop LIF | 5e-05 | 0.341336 | 5e-05 | `+lr+5e-05+` | 5e-05 | 550 s |
| 기준 pop f-LIF | 0.00025 | 0.301481 | 0.00025 | `+lr+0.00025+` | 0.00025 | 603 s |
| spk_ssa | (비움) | 0.291673 | 0.0005 | `+lr+0.0005+` | (없음) | 101 s |

  - 1 epoch 시간은 다른 대화의 작업(GPU마다 2개)과 GPU를 나눠 쓴 값이다. 입력 길이 시험 때 기준 model ETTh2 H96 입력 720은 run 전체가 평균 883 s였다.
- **고르기·요약 스크립트 시험 (가짜 suite):** 입력 336 / 720의 실제 줄에 정해진 배율을 곱해 가짜 suite를 만들었다(시험 뒤 scratchpad에만 남김).
  - 고른 lr이 심어 둔 답과 같았다(동점이면 0.0005 유지 포함).
  - S1이 심어 둔 −2.00 / −5.00 / +2.00 %를 그대로 냈다.
  - "둘 다 0.0005" 줄이 입력 길이 시험의 L1 값(입력 720: +0.52 / +0.25 %, 입력 336: −0.71 / −1.57 %, 마지막은 "한 칸 의존(약함)")을 그대로 재현했다.
  - 실패해야 하는 8경우가 모두 멈췄다: 2단계 줄 빠짐, seed 42 줄 중복, 다른 lr 폴더, validation nan, 고친 고르기 JSON, seq_len 틀림(seed 42에서는 고르기가, seed 7에서는 요약이 잡음), sha 둘.
  - 처음 시험에서 두 경우가 통과해 버렸는데, 시험 자체가 잘못된 것이었다(grep이 자기 입력 파일에 덧붙이지 못함; seed 7 줄을 고쳐 고르기가 읽지 않음). 시험을 고쳐 다시 돌렸다.

**실행:**
- NSMT/에서 tmux `flif_lrlong`으로 `bash nsmt_flif_v1/classification/scripts/make_queue_lrlong.sh && bash nsmt_flif_v1/classification/scripts/lrlong_driver.sh 0,1,2,3`(GPU 하나에 run 하나).
- 다른 대화의 작업이 GPU마다 2개씩 돌고 있다. 그 작업에는 손대지 않는다.
- 측정한 run 시간 (입력 길이 시험, lr 0.0005, 세 model, 칸 평균): 입력 336은 ETTh2 535–597 s, ETTm2 3462–3719 s; 입력 720은 ETTh2 759–883 s, ETTm2 4992–5182 s. 그때 run은 11–15 epoch였다. 낮은 lr은 epoch가 늘 수 있고, 지금은 GPU를 나눠 쓴다. 끝나는 시각은 어림하지 않는다.
- 끝나면(classification 폴더):
  1. pool 기록을 suite마다 `pool_runs.txt`로 복사한다.
  2. 7개 suite(`flif-v1-ett-lr-repro`, `flif-v1-ett-lr{336,720}-{5e-05,0.0001,0.00025}`)에 `python energy_recount_ett.py --suite <suite>`를 돌린다.
  3. `python summarize_lrlong.py`.
- pool이 도는 동안 저장소의 code와 실행 스크립트를 고치지 않는다. 특히 `select_lrlong.py`는 1단계 뒤에 driver가 실행하므로 그 전에 고치지 않는다.

**한계:**
- 고르기는 seed 하나(42)의 validation이다. seed 42 run은 고르기와 판정에 함께 쓰인다(validation으로 골랐으므로 그 run의 test가 조금 좋게 나올 수 있다). 나머지 두 seed는 고르기와 무관하다.
- lr만, 아래쪽만 본다. 다른 손잡이는 보지 않는다.
- 0.0005 arm은 다른 날·다른 sha의 run이다. 짝은 seed로 맞춘다. 재학습 확인 3 run을 보고한다.
- ETT 네 칸, seed 3, 탐색 수준이다.

**not run:** 0.001 이상의 lr; dropout / weight decay / head 크기 / patch; 기준 model 통제(memory 끔, 순서 섞기)의 새 lr; 입력 96의 새 lr; 입력 336 / 720에서 XNOR; CinC·MIT-BIH.

**commit:** 이 항목과 실행 스크립트·고르기·요약 스크립트·smoke 결과를 commit 하고 `exp/nsmt-flif-neo`만 push 한 뒤 driver를 시작한다. 이 commit이 새 run들의 sha가 된다.

---

## 2026-11-18 20:47 KST — 중단 (사용자 결정): 긴 입력 learning rate 시험 — 75 run 중 4개 끝난 상태에서 멈췄다. 판정은 없다. 재시작은 비교 조건(SpikeDE 기준)이 확정된 뒤 논의한다

**사용자 결정 (11-18, 원문):** "1. (가) 2. 우선 중단. 비교 조건에 확정된 이후에 재시작 논의 3. Spikformer의 1.2–1.5배인 지금 상태가 "비교적 적은 전력"에 들어가지만 그래도 가능하면 Spikformer이하인 전력량이 좋음."
- 배경: 같은 날 사용자가 논문 목표를 다시 밝혔다. 세 과제(분류, 예측, 이상 탐지)에서 DNN보다 훨씬 적은 전력으로 DNN과 비슷한 성능을 보이는 공통 SNN model을 제안한다. contribution은 T = N이 temporal information을 더 잘 얻게 할 가능성이다. (수정한) Spikformer보다 평균적으로 좋아야 하고, 전력은 비교적 적어야 한다. 이 기준에서 긴 입력 lr 시험은 핵심 경로가 아니라고 내가 판단해 멈추기를 추천했다.
- 1번 (가) = Spikformer와 기준 model을 모두 SpikeDE neuron으로 맞춘 비교다. 다음 항목에서 사전 고정한다.
- 3번 = 지금 전력(Spikformer식의 1.2–1.5배)은 받아들일 수 있다. 가능하면 Spikformer식 이하가 좋다.

**멈춘 방법:** 20:46:58에 내 PID만 골라 kill 했다: driver, pool worker, 도는 run 4개와 그 data loader. 다른 대화의 작업(train_forecast 24개, `wt-flif-pop-v3`)은 건드리지 않았다. tmux `flif_lrlong`도 닫혔다. 1단계 대기열에 67줄이 남았다. 고르기와 2단계는 실행되지 않았다.

**끝난 run (4개, sha `0b2a40420`):**

| run | test MSE | MAE | validation | energy µJ | 최저 epoch / epoch 수 | 비교 |
|---|---|---|---|---|---|---|
| 재학습 Spikformer식, ETTh2 H96 입력 720 seed 42 | 0.301676 | 0.361672 | 0.335137 | 103.990984 | 4 / 15 | 11-17 run(`fdeaa24d3`)과 비트 단위로 같음 |
| 재학습 기준 pop LIF, 같은 칸 | 0.286764 | 0.348897 | 0.334321 | 120.780431 | 1 / 12 | 같음 |
| 재학습 기준 pop f-LIF, 같은 칸 | 0.289810 | 0.351539 | 0.337163 | 147.020940 | 0 / 11 | 같음 |
| Spikformer식, ETTm2 H720 입력 720 seed 42, lr 0.00005 | 0.363339 | 0.385122 | 0.356843 | 338.348034 | 1 / 12 | lr 0.0005 run은 0.381323 / 0.398192 / 0.363943, 최저 epoch 0 / 11 |

- 재학습 3개는 마지막 epoch MSE까지 같다. 입력 720에서도 학습이 결정적이라는 19:38 정정을 하나 더 확인했다. run 시간은 GPU를 나눠 써서 2배 안팎 길었다(1230 → 2396 s 등).
- lr 0.00005 run은 model 하나, 칸 하나, seed 하나다. test가 −4.7 % 낮고 validation도 −1.95 % 낮지만 판정이 아니다. 재시작 논의 때 참고한다.
- 도중에 멈춘 4개(기준 pop LIF / pop f-LIF ETTm2 H720 lr 0.00005, Spikformer식과 기준 pop LIF ETTm2 H720 lr 0.0001)는 결과가 없다. 남은 run 폴더와 stdout은 로컬에 그대로 둔다.

**산출물 (Git):** `nsmt_flif_v1/forecasting/results/flif-v1-ett-lr-repro/{raw.txt, pool_runs.txt}`, `flif-v1-ett-lr720-5e-05/{raw.txt, pool_runs.txt}`. energy 재계산은 하지 않았다(not run; 판정에 쓰지 않음). 완료된 학습 묶음이 아니므로 tag는 붙이지 않는다.

**재시작할 때:** `make_queue_lrlong.sh`가 대기열을 처음부터 다시 만든다. 끝난 4개는 같은 sha면 다시 돌려도 같은 값이 나오므로, 빼고 돌릴지 그때 정한다.

---

## 2026-11-18 20:57 KST — 사전 고정 + 구현 (학습 전): SpikeDE 기준 비교 (사용자 결정 11-18 "(가)") — Spikformer식과 기준 model(Neocortex MS query population)을 모두 SpikeDE neuron만으로 만들어 비교한다. 두 model에 남은 spikingjelly LIF 8개(embedding, attention, MLP)를 SpikeDE LIF로 바꾸고, 기준 model의 Neocortex(SpikeDE population)는 그대로 둔다. ETT 4칸 × seed 3 = 36 run, MIT-BIH seed 3 = 9 run, 재학습 확인 1 run이다. code 변경은 한 줄이다(query 형태에서도 `--neuron_all`을 허용). 기본 경로 16/16이 같고, 점검 s1–s6 36/36, smoke 6/6

**직전 commit:** `48a34f376` (긴 입력 lr 시험 중단). branch `exp/nsmt-flif-neo`.

**사용자 요청과 결정 (11-18, 원문):**
- 질문: "우선 현재 'Spikformer'가 "우리모델과 달리" 'spikingjelly LIF'를 사용하고 있다면, 'Spike DE' 라이브러리 기준으로 다시 계산한 값으로 비교해줘."
- 내 확인: 전제는 절반만 맞다. 두 model이 공유하는 부분(embedding, attention, MLP)은 둘 다 spikingjelly `MultiStepLIFNode`다(`layers.py` 161–174행 등). SpikeDE neuron은 기준 model의 Neocortex에만 있다. 그래서 Spikformer식만 SpikeDE로 바꾸면 우리 쪽에 유리하게 기운다. 10-29에 spikingjelly LIF를 SpikeDE LIF로 바꾸기만 해도 Neo-mixer가 1.0–2.3 % 나빠졌다. 세 가지 선택지를 드렸다: (가) 둘 다 전부 SpikeDE, (나) Spikformer만, (다) 그대로.
- 결정: "1. (가)". 같은 답에서 전력 기준도 정했다: "Spikformer의 1.2–1.5배인 지금 상태가 "비교적 적은 전력"에 들어가지만 그래도 가능하면 Spikformer이하인 전력량이 좋음."
- 이 비교는 사용자가 같은 날 밝힌 논문 목표의 일부다: (수정한) Spikformer보다 평균적으로 좋고, 전력은 비교적 적어야 한다.

**질문:** 두 model이 모두 SpikeDE neuron만 쓸 때 기준 model이 Spikformer식보다 좋은가. 그리고 그 격차가 지금 비교(공유 부분이 둘 다 spikingjelly)와 다른가.

**바꾸는 것:**
- 두 model 모두 `--neuron_all lif`를 쓴다. spikingjelly LIF 8개가 모두 SpikeDE LIF(`NeoNeuron(LIFNeuron)`)로 바뀐다. 설정은 τ 2, 문턱 1, reset spikede(발화 뒤 θ/τ를 뺌), 4 step이다.
- Spikformer식은 `spkall_lif`다(10-29에 만든 조건 그대로).
- 기준 model은 새 조건 `nsmt4q_pop_<lif|flif>_msn_sde`다. msn 옵션에 `--neuron_all lif`만 더했다.
- SpikeDE LIF와 spikingjelly LIF는 발화 뒤 reset 방식이 다르다(spikingjelly는 0으로, SpikeDE는 θ/τ를 빼서 τ 2이면 문턱의 절반). 학습에 쓰는 surrogate 함수도 다르다.
- **새 run은 기준 run과 같은 실행 스크립트를 쓴다.** 그래서 다른 점은 neuron library뿐이다.

| 과제 | 새 arm | 실행 스크립트 | 비교 기준 run |
|---|---|---|---|
| ETT | `spkall_lif` | `run_ett_mixer.sh` | `spk_ssa`, suite `flif-v1-gen-ett` |
| ETT | `nsmt4q_pop_<n>_msn_sde` | `run_ett_dual.sh` | `nsmt4q_pop_<n>_msn`, suite `flif-v1-ett-ms` |
| MIT-BIH | `spkall_lif` | `run_mitbih2.sh` | `spk_ssa`, suite `flif-v1-gen-mitbih` (10-27) |
| MIT-BIH | `nsmt4q_pop_<n>_msn_sde` | `run_mitbih4.sh` (lr 0.01, 학습 파일 전체) | `nsmt4q_pop_<n>_msn`, suite `flif-v1-mitbih-ms` |

- 나머지 설정은 그대로다.
  - ETT: 입력 96, patience 10, best-validation weight로 test, lr 5e-4.
  - MIT-BIH: 30 epoch, cosine, batch 512, lr 0.01, 마지막 epoch weight로 test.
- 기준 run은 다른 날 학습했다. 학습은 결정적이므로 다시 쓴다(11-18 19:38 정정, 20:47 확인).

**run:**
- suite `flif-v1-ett-sde`: `spkall_lif`와 `nsmt4q_pop_<lif|flif>_msn_sde` × ETTh2 / ETTm2 × H96 / H720 × seed 42 / 7 / 2026 = **36 run**.
- suite `flif-v1-mitbih-sde`: 같은 세 조건 × seed 3 = **9 run**.
- suite `flif-v1-mitbih-sde-repro`: MIT-BIH `spk_ssa` seed 42를 `run_mitbih2.sh`로 다시 학습한다(**1 run**, 보고 전용).
- ETTh2 H96의 `spkall_lif` 3 run은 10-29 quick run(`flif-v1-ett-nall`, sha `1aeffcc9a`)과 같은 값이 나와야 한다(보고 전용 재현 확인).

**판정 (사전 고정, `summarize_sde.py`; 두 neuron 규칙: 둘 다면 그 판정, 하나면 "neuron에 따라 다름(약함)"):**
- **E1** ETT 기준 SpikeDE − Spikformer식 SpikeDE (주 비교): r = A / B − 1(test MSE), 12쌍. 좋음 = 평균 ≤ −1 %이고 8/12 낮음. 나쁨은 그 거울. 칸 판정 ±1 %, 2/3.
- **E2** ETT 격차의 변화: 쌍마다 g = r(E1) − r(지금). 지금 = 기준 − Spikformer식, 공유 부분이 둘 다 spikingjelly. 커짐 = 평균 ≤ −1 %p이고 8/12 음수. 줄어듦은 그 거울.
- **M1** MIT-BIH 기준 SpikeDE − Spikformer식 SpikeDE (주 비교): seed마다 d = macro-F1 차이. 좋음 = 평균 ≥ +0.5 %p이고 2/3 양수. 나쁨은 그 거울.
- **M2** MIT-BIH 격차의 변화: seed마다 g = d(M1) − d(지금). 커짐 = 평균 ≥ +0.5 %p이고 2/3 양수. 줄어듦은 그 거울.
- **종합 (neuron마다):**
  - strong: E1 또는 M1이 좋음이고, 어느 과제도 나쁨이 아님.
  - weak(방향만): 좋음도 나쁨도 없고, ETT R < 0이고 MIT-BIH 평균 d > 0.
  - 나머지: 지지 안 됨.
- 한 칸 빼기(ETT)는 XNOR 시험과 같다.
- **보고 전용:**
  - library 효과(Spikformer식 SpikeDE − spikingjelly, 기준 SpikeDE − 지금).
  - energy 비율. 기준 / Spikformer식을 SpikeDE끼리, 그리고 지금 Spikformer식 대비로 적는다. 사용자는 1.0 이하를 선호한다.
  - MAE, 정확도, 발화율, 첫 epoch 멈춤, parameter, 재학습 확인.
- 값이 빠지거나 중복되거나 유한하지 않으면 멈춘다. MIT-BIH run이 30 epoch가 아니어도 멈춘다. 새 run 폴더에 `_nalif`가 없거나 기준 run 폴더에 있어도 멈춘다. ETT 줄의 seq_len이 96이 아니거나 lr 필드가 있어도, 새 줄이 sha 하나가 아니어도 멈춘다.

**읽는 법 (미리 적음):**
- **두 neuron 모두 종합 strong:** SpikeDE 기준에서 기준 model이 한 과제 이상에서 Spikformer식보다 좋고, 나쁜 과제는 없다.
- **weak:** 방향만 맞다. 논문 주장으로는 약하다.
- **E2 / M2 커짐:** 어느 library로 비교하느냐가 결론을 바꾼다. 지금 비교는 기준 model을 낮게 본 셈이다. 논문에서 어느 기준을 쓸지는 사용자가 정한다. 두 기준의 값을 모두 보고한다.
- **library 효과가 "나쁨":** SpikeDE로 바꾸면 그 model의 절대 성능이 떨어진다. SpikeDE 기준 수치는 지금보다 나쁘게 나온다는 것을 함께 적는다.
- **energy:** 기준 / Spikformer식 비율을 적는다. 1.2–1.5배는 받아들일 수 있고, 1.0 이하가 선호다(사용자 결정).
- 끝나면 결과를 보고하고 사용자 결정을 기다린다. lr 시험 재시작은 이 결과 뒤에 논의한다.

**사전 예상:**
- library 효과: Spikformer식 SpikeDE − spikingjelly는 ETT +0.5 ~ +1 %(차이 없음이거나 나쁨)이다. 기준 model도 Hippocampus만 바뀌므로 비슷한 크기로 나빠진다. MIT-BIH의 library 효과는 ±0.5 %p 안이다.
- E1 / M1: 두 neuron 모두 차이 없음. E2 / M2: 변화 없음.
- 종합: 많아야 한 neuron이 weak이다.
- energy 비율은 지금과 비슷하다(ETT 1.25 / 1.5, MIT-BIH 1.2 / 1.3).

**코드 / 스크립트:**
- `classification/model.py` (한 줄): `--neuron_all`의 허용 조건에 `hippo_xattn_mode == 'query'`를 더했다. 이 분기는 `neuron_all != sj_lif`일 때만 돈다.
- `forecasting/scripts/run_ett_dual.sh`, `classification/scripts/run_mitbih4.sh`: 조건 `nsmt4q_pop_<lif|flif>_msn_sde`.
- 새 `classification/check_sde.py`, `classification/summarize_sde.py`, `classification/scripts/make_queue_sde.sh`(대기열 46개: 재학습 1, ETTm2 18, MIT-BIH 9, ETTh2 18).

**점검 (fail-closed):**
- **기본 경로 동일:** 고치기 전에 `fw_identity_xnor.py save`로 저장하고, 고치기 전에 한 번 더 `compare`해 같음을 먼저 확인했다(16/16). 고친 뒤 `compare`도 16/16 같다.
  - 대상: ETTh2 / ETTm2 H96의 Spikformer식과 기준 model.
  - 비교한 것: 초기 weight, 학습 모드 출력, 모든 기울기, checkpoint의 eval 출력.
- **`check_sde.py` s1–s6, 36/36 통과.** 대상은 ETT 4개(ETTh2 H96 기준 pop LIF, ETTm2 H720 기준 pop f-LIF, 두 칸의 Spikformer식)와 MIT-BIH 3개다. 각각 저장된 config로 `sj_lif` model과 `lif` model을 같은 seed로 만들어 비교했다.
  - s1: spikingjelly LIF 8개가 모두 바뀌고 0개 남음.
  - s2: Neocortex의 population neuron 수가 그대로(ETTh2 2, ETTm2 / MIT-BIH 3)이고, 늘어난 SpikeDE LIF는 정확히 8개.
  - s3: 기존 state_dict가 모두 같고, 새 항목은 바뀐 neuron의 `tau` / `b` buffer 16개뿐이며, parameter 수가 같음.
  - s4: 학습 모드 forward / backward가 유한하고, attention(q_linear), head, Neocortex에 기울기가 닿으며, 출력이 기준과 다름(바꾼 것이 실제로 작동함).
  - s5: 바뀐 neuron은 τ 2, 문턱 1, reset spikede, 4 step.
  - s6: Neocortex가 spikingjelly인 query 형태에서는 거부됨.
- **smoke** (1 epoch, seed 42, RESULT 6, SKIP 0, run 폴더 6개 모두 `_nalif`):

| 과제 | 조건 | 값 | energy µJ | rho_hippo | parameter |
|---|---|---|---|---|---|
| ETTh2 H96 | `spkall_lif` | MSE 0.290513 | 13.75 → 재계산 9.29 | 0.0495 | 169,656 |
| ETTh2 H96 | 기준 pop LIF SpikeDE | MSE 0.289596 | 15.81 → 11.37 | 0.0507 | 175,544 |
| ETTh2 H96 | 기준 pop f-LIF SpikeDE | MSE 0.287268 | 18.07 → 13.62 | 0.0505 | 175,544 |
| MIT-BIH | `spkall_lif` | F1 0.6995 | 8.10 | 0.0701 | 904,488 |
| MIT-BIH | 기준 pop LIF SpikeDE | F1 0.5468 | 10.03 | 0.0722 | 1,230,888 |
| MIT-BIH | 기준 pop f-LIF SpikeDE | F1 0.5780 | 10.95 | 0.0716 | 1,230,888 |

  - ETT smoke의 energy 재계산은 "all checks passed"다(MSE 3/3 재현).
  - `spkall_lif` ETT smoke는 10-29 smoke(`smoke-nall-ett-20261029`, sha `913b413d5`)와 MSE / MAE / validation / energy가 비트 단위로 같다.
- **요약 스크립트 시험 (가짜 suite):** 실제 기준 줄에 정해진 배율(ETT MSE × 1.01 / 0.99 / 1.02)과 이동(MIT-BIH F1 −0.20 / +0.60 / 0.00 %p)을 넣어 만들었다.
  - library 효과와 격차 변화(+0.80 / +0.20 %p)가 심어 둔 값 그대로 나왔다.
  - "지금" 비교 줄은 기록된 값(ETT −0.12 / −0.21 %)을 재현했다.
  - 실패해야 하는 8경우가 모두 멈췄다: ETT 줄 빠짐, MIT-BIH 줄 중복, sha 둘, epoch 29, F1 nan, 새 폴더의 `_nalif` 없음, 기준 폴더의 `_nalif` 있음.
  - 처음에는 그중 둘이 통과했다. 둘 다 시험의 sed 패턴이 줄에 맞지 않은 탓이었다(폴더 이름이 줄 끝에 있음, MIT-BIH 줄에는 cond와 seed 사이에 `dataset=MITBIH`가 있음). 패턴을 고쳐 다시 돌렸다.

**실행:**
- NSMT/에서 tmux `flif_sde`로 다음을 띄운다(GPU 하나에 run 하나):
  `bash nsmt_flif_v1/classification/scripts/make_queue_sde.sh && bash scripts/gpu_pool2.sh nsmt_flif_v1/classification/scripts/queues/sde-20261118.txt 0,1,2,3 2>&1 | tee -a nsmt_flif_v1/forecasting/results/flif-v1-sde-pool.log`
- 다른 대화의 작업이 GPU를 함께 쓰고 있다(지금 GPU마다 사용률 98–100 %). 그 작업에는 손대지 않는다.
- 측정한 run 시간:
  - ETT 입력 96: 157–3352 s (XNOR 묶음).
  - MIT-BIH: 430–553 s.
  - 끝나는 시각은 어림하지 않는다.
- 끝나면(classification 폴더):
  1. pool 기록을 세 suite의 `pool_runs.txt`로 복사한다.
  2. `python energy_recount_ett.py --suite flif-v1-ett-sde`를 돌린다.
  3. `python summarize_sde.py`를 돌린다.
- pool이 도는 동안 저장소의 code와 실행 스크립트를 고치지 않는다.

**한계:**
- ETT와 MIT-BIH만 본다. CinC는 돌리지 않는다. 이상 탐지는 아직 이 model로 돌릴 수 없다.
- seed 3개, 탐색 수준이다.
- Hippocampus의 SpikeDE LIF는 SpikeDE 기본 설정 그대로다. BN 초기값, τ, reset을 따로 맞추지 않았다.
- 기준 run은 다른 날 학습했다. 짝은 seed로 맞추고, 재학습 확인을 보고한다.

**not run:** CinC, 이상 탐지, Hippocampus에 f-LIF나 population neuron 넣기, reset 방식 바꾸기, lr 다시 고르기.

**commit:** 이 항목과 code, 스크립트, 점검, smoke 결과를 commit 하고 `exp/nsmt-flif-neo`만 push 한 뒤 pool을 시작한다. 이 commit이 새 run들의 sha가 된다.

---

## 2026-11-18 23:17 KST — 결과: SpikeDE 기준 비교 (46 run, 사전 고정 `11c83b385`) — **두 model을 모두 SpikeDE neuron만으로 만들어도 기준 model과 Spikformer식의 차이는 "차이 없음"이다.** ETT에서는 기준 model이 낮은 쪽으로 기울었다(pop LIF R −0.80 %, 12쌍 중 11쌍 낮음; pop f-LIF −0.75 %, 9/12). 그러나 문턱(−1 %)에 못 미친다. MIT-BIH는 −0.04 / +0.07 %p다. 지금 비교와 견준 격차 변화도 두 과제 모두 "변화 없음"이다(ETT −0.67 / −0.54 %p, MIT-BIH +0.03 / +0.02 %p). 종합은 pop LIF "지지 안 됨", pop f-LIF "약함(방향만)"이다. energy는 Spikformer식의 1.21–1.51배로 지금과 같다

**branch / 기준:** `exp/nsmt-flif-neo`, 사전 고정 commit `11c83b385`(새 run 46개 모두 이 sha). 사전 고정은 2026-11-18 20:57 항목이다.

**실행:** tmux `flif_sde`, GPU 4장에 run 하나씩이다. 20:57:48에 시작했고 마지막 run은 23:12:30에 끝났다. RESULT 46(ETT 36, MIT-BIH 9, 재학습 1), SKIP 0. 앞쪽 run들은 다른 대화의 작업과 GPU를 나눠 썼다(22시 무렵부터 그 작업은 없음). run 시간은 ETT 126–2103 s, MIT-BIH 372–656 s다.

**후처리 (사전 고정 순서 그대로):**
1. pool 기록 `forecasting/results/flif-v1-sde-pool.log`를 세 suite의 `pool_runs.txt`로 복사했다(START / DONE 46쌍).
2. `python energy_recount_ett.py --suite flif-v1-ett-sde` → 36 run, test MSE 36/36 재현, "all checks passed".
3. `python summarize_sde.py` → `classification/results/flif-v1-sde-summary.md`. 빠지거나 중복되거나 유한하지 않은 값은 없었다. 새 폴더 46개는 모두 `_nalif`가 붙어 있고, 기준 폴더에는 없다. sha는 하나다.

**나쁜 것 먼저:**
- SpikeDE 기준에서도 사용자의 기준("Spikformer보다 평균적으로 좋음")을 판정 규칙으로 통과하는 neuron은 없다. ETT는 방향만 기준 model 쪽이고, MIT-BIH는 같다.
- energy는 그대로 Spikformer식보다 많다. ETT 1.25 / 1.51배, MIT-BIH 1.21 / 1.35배다(pop LIF / pop f-LIF, SpikeDE끼리). 사용자가 받아들일 수 있다고 한 범위(1.2–1.5배) 안이지만 선호(1.0 이하)는 아니다. pop f-LIF ETT 1.51배는 그 범위의 끝이다.
- MIT-BIH에서는 SpikeDE로 바꾸면 세 model 모두 F1이 0.25–0.28 %p 낮아졌다(차이 없음 범위 안).

**결과 (seed 3개 평균 ± 표준편차; ETT는 test MSE, best-validation weight; MIT-BIH는 test macro-F1 %, 마지막 epoch weight):**

| model | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | MIT-BIH F1 |
|---|---|---|---|---|---|
| Spikformer식, spikingjelly LIF (지금) | 0.2903 ± 0.0012 | 0.4223 ± 0.0024 | 0.1775 ± 0.0007 | 0.4034 ± 0.0016 | 92.22 ± 0.21 |
| Spikformer식, SpikeDE LIF | 0.2921 ± 0.0038 | 0.4229 ± 0.0062 | 0.1779 ± 0.0004 | 0.4048 ± 0.0023 | 91.94 ± 0.49 |
| 기준 pop LIF (지금) | 0.2931 ± 0.0045 | 0.4157 ± 0.0011 | 0.1776 ± 0.0004 | 0.4036 ± 0.0005 | 92.16 ± 0.05 |
| 기준 pop LIF, 전부 SpikeDE | 0.2914 ± 0.0021 | 0.4163 ± 0.0051 | 0.1763 ± 0.0009 | 0.4029 ± 0.0019 | 91.90 ± 0.26 |
| 기준 pop f-LIF (지금) | 0.2904 ± 0.0039 | 0.4166 ± 0.0055 | 0.1782 ± 0.0011 | 0.4036 ± 0.0031 | 92.27 ± 0.43 |
| 기준 pop f-LIF, 전부 SpikeDE | 0.2897 ± 0.0037 | 0.4181 ± 0.0065 | 0.1766 ± 0.0013 | 0.4034 ± 0.0020 | 92.01 ± 0.49 |

**판정 (사전 고정 규칙):**

| 비교 | 과제 | pop LIF | pop f-LIF | 두 neuron |
|---|---|---|---|---|
| E1 기준 − Spikformer식 (SpikeDE끼리) | ETT | R −0.80 %, 11/12 낮음, 차이 없음 | −0.75 %, 9/12, 차이 없음 | 차이 없음 |
| E2 격차 변화 (SpikeDE − 지금) | ETT | −0.67 %p, 9/12 음수, 변화 없음 | −0.54 %p, 8/12, 변화 없음 | 변화 없음 |
| M1 기준 − Spikformer식 (SpikeDE끼리) | MIT-BIH | −0.14 / −0.52 / +0.55, 평균 −0.04 %p, 차이 없음 | −0.30 / −0.12 / +0.62, +0.07 %p, 차이 없음 | 차이 없음 |
| M2 격차 변화 | MIT-BIH | +0.03 %p, 변화 없음 | +0.02 %p, 변화 없음 | 변화 없음 |
| 종합 | — | 지지 안 됨 (MIT-BIH 평균이 음수) | 약함(방향만) | — |

- E1 칸별(pop LIF / pop f-LIF): ETTh2 H96 −0.23 / −0.80, ETTh2 H720 −1.55(칸: 좋음) / −1.12(칸: 좋음), ETTm2 H96 −0.95 / −0.74, ETTm2 H720 −0.46 / −0.33 %. 네 칸 모두 같은 방향이다.
- 지금 비교(공유 부분이 spikingjelly)는 ETT −0.12 / −0.21 %(6/12, 6/12)이고 MIT-BIH −0.07 / +0.04 %p다. 기록된 값 그대로다.
- 모든 판정이 "차이 없음 / 변화 없음"이라 한 칸 빼기는 적용되지 않는다.

**보고 전용:**
- **library 효과 (SpikeDE − spikingjelly, 같은 model):**

| model | ETT R | ETT 낮은 쌍 | MIT-BIH 평균 d | 판정 |
|---|---|---|---|---|
| Spikformer식 | +0.34 % | 5/12 | −0.28 %p | 둘 다 차이 없음 |
| 기준 pop LIF | −0.34 % | 9/12 | −0.25 %p | 둘 다 차이 없음 |
| 기준 pop f-LIF | −0.20 % | 6/12 | −0.26 %p | 둘 다 차이 없음 |

  - ETT에서 SpikeDE로 바꾸면 Spikformer식은 조금 나빠지고 기준 model은 조금 좋아졌다. 그래서 SpikeDE 기준의 ETT 격차가 지금보다 기준 model 쪽으로 0.5–0.7 %p 기울었다(E2). 모두 문턱 아래다.
- **energy (µJ, 평균):**

| model | ETT | / Spikformer식 SpikeDE | / Spikformer식 지금 | MIT-BIH | / Spikformer식 SpikeDE | / Spikformer식 지금 |
|---|---|---|---|---|---|---|
| Spikformer식 SpikeDE | 10.55 | 1.00 | 1.01 | 9.45 | 1.00 | 0.99 |
| 기준 pop LIF SpikeDE | 13.14 | 1.25 | 1.26 | 11.42 | 1.21 | 1.20 |
| 기준 pop f-LIF SpikeDE | 15.93 | 1.51 | 1.52 | 12.77 | 1.35 | 1.34 |

  - ETT energy는 head를 spike 덧셈으로 다시 센 값이다. SpikeDE로 바꿔도 energy는 거의 그대로다(0.99–1.02배).
- **발화율:** MIT-BIH의 Hippocampus 발화율은 SpikeDE에서 낮아졌다(Spikformer식 0.145 → 0.117, 기준 model 0.151 / 0.148 → 0.124 / 0.124). ETT는 거의 같다(0.056–0.061).
- **첫 epoch 멈춤 (ETT, 12 run 중):** Spikformer식 2 → 2, 기준 pop LIF 1 → 3, 기준 pop f-LIF 2 → 4.
- **MAE (ETT):** 같은 방향이다. 판정에는 쓰지 않는다.
- **재학습 확인 (4/4 같음):**
  - MIT-BIH Spikformer식 seed 42는 10-27 run(`26915f45b`)과 F1, 정확도, energy가 같다.
  - ETTh2 H96 `spkall_lif` seed 3개는 10-29 run(`1aeffcc9a`)과 MSE, MAE, validation, energy, 마지막 epoch MSE가 같다.

**사전 예상과 대조:**

| 예상 | 결과 | 맞음? |
|---|---|---|
| Spikformer식 SpikeDE − spikingjelly: ETT +0.5 ~ +1 % | +0.34 %, 차이 없음 | 틀림 (더 작음) |
| 기준 model도 비슷한 크기로 나빠짐 | ETT −0.34 / −0.20 % (조금 좋아짐) | 틀림 |
| MIT-BIH library 효과 ±0.5 %p 안 | −0.28 / −0.25 / −0.26 %p | 맞음 |
| E1 / M1 차이 없음, E2 / M2 변화 없음 | 그대로 | 맞음 |
| 종합: 많아야 한 neuron이 약함 | pop f-LIF만 약함 | 맞음 |
| energy 비율 지금과 비슷 | ETT 1.25 / 1.51, MIT-BIH 1.21 / 1.35 | 맞음 |

**읽는 법 적용:**
- 종합 strong은 없다. pop f-LIF는 "약함(방향만)"으로 논문 주장으로는 약하다.
- E2 / M2가 "변화 없음"이므로 어느 library로 비교해도 판정은 같다. 지금 비교가 기준 model을 크게 낮게 본 것은 아니다. ETT에서는 방향이 0.5–0.7 %p 기준 model 쪽으로 움직였다(문턱 아래).
- library 효과는 모두 "차이 없음"이다. SpikeDE로 바꾼다고 절대 성능이 크게 떨어지지 않는다.
- energy는 받아들일 수 있는 범위 안이지만 선호 기준(Spikformer 이하)은 아니다.

**결론:**
- SpikeDE 기준으로 맞춰도, 입력 96 ETT 네 칸과 MIT-BIH에서 기준 model과 Spikformer식은 판정상 같다.
- ETT에서는 SpikeDE끼리 비교했을 때 기준 model의 MSE가 네 칸 모두 조금 낮다(평균 −0.80 / −0.75 %). 이것은 "평균적으로 조금 낮다"는 관찰이고, 미리 정한 문턱은 넘지 못했다.
- 전력은 Spikformer식의 1.2–1.5배다.

**한계:**
- seed 3개, 탐색 수준이다. ETT와 MIT-BIH만 봤다(CinC와 이상 탐지는 not run).
- 두 model 모두 lr은 이전 값 그대로다(ETT 5e-4, MIT-BIH 0.01). 다른 대화(`f_lif_pop_v3`)의 메모에 따르면 그쪽에서는 SpikeDE Spikformer의 lr을 다시 골라 쓴다. 이 비교는 그렇게 하지 않았다(확인 안 함).
- Hippocampus의 SpikeDE LIF는 기본 설정 그대로다.
- 기준 run은 다른 날 학습했지만, 재학습 확인 4/4가 같아 다시 돌려도 같은 값일 것이다.

**산출물 (Git):**
- `nsmt_flif_v1/forecasting/results/flif-v1-ett-sde/{raw.txt, pool_runs.txt, energy_recount.csv}`
- `nsmt_flif_v1/classification/results/flif-v1-mitbih-sde/{raw.txt, pool_runs.txt}`, `flif-v1-mitbih-sde-repro/{raw.txt, pool_runs.txt}`
- `nsmt_flif_v1/classification/results/flif-v1-sde-summary.md`
- checkpoint, TensorBoard, stdout, pool log 원본은 로컬에 둔다.

**commit / tag:** 이 항목과 결과 파일을 commit 하고 annotated tag `exp/nsmt-flif-neo-20261118-sde`를 붙인다. `exp/nsmt-flif-neo`와 이 tag만 push 한다.

**다음:** 결과를 보고하고 사용자 결정을 기다린다. lr 시험 재시작, 이상 탐지, DNN 비교표, 비교 기준 Spikformer의 lr을 맞출지가 남아 있다.

---

## 2026-11-18 23:57 KST — 분석 (학습 없음): 지금 실험들의 epoch별 train / validation loss 경향 (사용자 요청 11-18 밤의 3번) — ETT 180 run, MIT-BIH 18 run. **ETT: train loss는 학습 내내 내려가지만, validation loss는 대부분 epoch 0–3에서 가장 낮고 그 뒤 올라간다(과적합 표시 180 run 중 133개). 입력이 길수록 심하다(입력 720은 36 run 모두 과적합 표시이고, 28개가 첫 epoch에서 validation 최저).** 학습 끝에 train loss가 평평해지는 것은 수렴 때문이 아니라 lr이 1/100 이하로 깎였기 때문이다(180 run 모두 끝 lr ≤ 5e-6). **MIT-BIH: train CE는 0.006–0.008까지 내려가지만 test CE는 끝까지 크게 오르지 않고, test F1은 최고점에서 0.0–0.7 %p 안이다(과적합 표시 0/18).** 다만 train / test CE 차이가 8–10배다

**사용자 요청 (11-18 밤, 원문):** "3. 현재 각 실험에서 각 epoch마다의 loss를 추적해보고, train loss와 val loss의 **경향성**에 대해서 분석해줘. (1) train loss가 계속해서 감소하고 있는 형태인지 (2) overfitting은 없는지 등등"

**방법:** 학습 없이 각 run의 `log/best_log_0.csv`와 stdout(epoch별 lr)을 읽었다. 스크립트는 `classification/loss_trends.py`이고 결과는 `classification/results/flif-v1-loss-trends.{md,csv}`다.
- **대상 ETT:** 입력 96의 Spikformer식 / 기준 pop LIF / pop f-LIF(지금, SpikeDE, XNOR)와 입력 336 / 720의 같은 세 model이다. 각 4칸 × seed 3 = 12 run, 모두 180 run이다.
- **대상 MIT-BIH:** Spikformer식과 기준 model 둘(지금, SpikeDE)이다. 각 seed 3, 모두 18 run이다.
- **ETT 학습 방식(복습):**
  - lr 5e-4.
  - validation L1이 2 epoch 좋아지지 않으면 lr × 0.1.
  - 10 epoch 좋아지지 않으면 멈춤.
  - validation이 가장 낮은 epoch의 weight로 test.
- **MIT-BIH 학습 방식:** 30 epoch, cosine lr, 마지막 epoch weight로 test. epoch별 "val" 열은 test 파일이다. 무엇도 고르지 않고 여기서 읽기만 했다.
- **판정용 표시** (숫자를 보기 전에 정한 서술용 문턱이다, 사전 고정 판정은 아님):
  - ETT 과적합: 최저 epoch 뒤로 train이 2 % 이상 내려가는 동안 validation이 1 % 이상 올라감.
  - train 아직 하강: 마지막 3 epoch 동안 train이 0.5 % 이상 내려감.
  - MIT-BIH 과적합: test CE가 최저점에서 끝까지 10 % 이상 오르는 동안 train CE가 30 % 이상 내려감.
- **점검:**
  - 모든 run에서 log의 최저 epoch와 epoch 수가 RESULT 줄과 같다.
  - MIT-BIH 마지막 epoch F1이 RESULT와 같다.
  - 값이 빠지거나 유한하지 않으면 멈춘다.
  - stdout의 lr이 180/180 run에서 읽혔다.

**ETT (12 run씩, 중앙값):**

| 입력 | model | epoch 수 | 최저 epoch (중앙값; epoch 0 수) | train 변화 epoch 0 → 끝 | train 변화 최저 뒤 | validation 변화 최저 → 끝 | 과적합 표시 | 마지막 3 epoch train |
|---|---|---|---|---|---|---|---|---|
| 96 | Spikformer식 | 14 | 3; 2 | −8.1 % | −3.7 % | +1.2 % | 7/12 | −0.17 % |
| 96 | 기준 pop LIF | 13 | 2; 1 | −7.7 % | −4.0 % | +1.0 % | 6/12 | −0.17 % |
| 96 | 기준 pop f-LIF | 12 | 2; 2 | −7.8 % | −3.6 % | +1.0 % | 6/12 | −0.16 % |
| 96 SpikeDE | Spikformer식 | 14 | 2; 2 | −9.9 % | −5.3 % | +1.8 % | 8/12 | −0.26 % |
| 96 SpikeDE | 기준 pop LIF | 12 | 2; 3 | −9.1 % | −5.7 % | +1.5 % | 8/12 | −0.26 % |
| 96 SpikeDE | 기준 pop f-LIF | 12 | 2; 4 | −9.2 % | −5.4 % | +1.4 % | 8/12 | −0.26 % |
| 336 | Spikformer식 | 12 | 0; 6 | −18.3 % | −13.8 % | +1.7 % | 11/12 | −0.44 % |
| 336 | 기준 pop LIF | 11 | 0; 7 | −19.0 % | −15.8 % | +2.1 % | 11/12 | −0.52 % |
| 336 | 기준 pop f-LIF | 11 | 0; 9 | −18.8 % | −16.0 % | +2.1 % | 12/12 | −0.46 % |
| 720 | Spikformer식 | 11 | 0; 9 | −26.0 % | −24.1 % | +4.2 % | 12/12 | −0.74 % |
| 720 | 기준 pop LIF | 11 | 0; 9 | −26.6 % | −25.2 % | +3.7 % | 12/12 | −0.77 % |
| 720 | 기준 pop f-LIF | 11 | 0; 10 | −27.0 % | −25.3 % | +3.1 % | 12/12 | −0.77 % |

- XNOR 세 model은 입력 96의 지금 model과 같은 모양이다(과적합 6–7/12, 최저 epoch 중앙값 1–2).
- train이 내려간 epoch의 비율은 83–100 %다.
- **lr:** 180 run 모두 lr이 두 번 이상 깎여 끝 lr이 5e-6 이하다. 마지막 3 epoch의 train 변화(−0.15 ~ −0.77 %)가 작은 것은 이 때문이다.
- **칸별 (입력 96, spikingjelly, seed 3개):**
  - ETTh2 H96: 기준 model은 6 run 모두 epoch 1에서 최저다. 과적합 표시는 model마다 1/3이다.
  - ETTh2 H720, ETTm2 H720: 거의 모든 run이 과적합 표시다(2–3/3). 최저 epoch는 0–4다.
  - ETTm2 H96만 예외다. 최저 epoch가 4–13이고 그 뒤 validation이 거의 그대로다(+0.0 ~ +0.7 %). 과적합 표시 0/9.
- **train과 validation의 차이:** 최저 epoch에서 validation L1이 train L1보다 낮다(중앙값 −0.013 ~ −0.023). train은 학습 모드에서 epoch 동안 평균한 값이고 validation 구간은 다른 시기의 data라서, 이 차이 자체는 과적합의 척도가 아니다. 경향(최저 뒤 validation 상승)만 본다.

**MIT-BIH (seed 3개):**

| model | train CE epoch 0 → 끝 | 마지막 5 epoch train CE | test CE 최저 epoch | test CE 최저 → 끝 | test F1 최고 epoch | F1 최고 → 끝 | 끝 train / test CE | 과적합 표시 |
|---|---|---|---|---|---|---|---|---|
| Spikformer식 | −99.5 % | −38.4 % | 28 / 29 / 28 | +0.8 / +0.0 / +0.4 % | 26 / 27 / 27 | −0.26 / −0.04 / −0.17 %p | 0.0074 / 0.0561 | 0/3 |
| 기준 pop LIF | −99.5 % | −39.1 % | 26 / 27 / 25 | +1.2 / +1.1 / +3.5 % | 28 / 26 / 25 | −0.07 / −0.70 / −0.40 %p | 0.0072 / 0.0587 | 0/3 |
| 기준 pop f-LIF | −99.5 % | −40.2 % | 29 / 25 / 28 | +0.0 / +0.5 / +1.1 % | 29 / 25 / 28 | +0.00 / −0.13 / −0.24 %p | 0.0075 / 0.0570 | 0/3 |
| Spikformer식 SpikeDE | −99.6 % | −41.0 % | 20 / 27 / 25 | +2.3 / +0.9 / +0.2 % | 25 / 24 / 27 | −0.21 / −0.45 / −0.12 %p | 0.0069 / 0.0576 | 0/3 |
| 기준 pop LIF SpikeDE | −99.6 % | −43.4 % | 24 / 22 / 25 | +2.9 / +7.1 / +2.5 % | 25 / 27 / 27 | −0.04 / −0.23 / −0.06 %p | 0.0060 / 0.0626 | 0/3 |
| 기준 pop f-LIF SpikeDE | −99.6 % | −46.1 % | 24 / 23 / 25 | +0.9 / +2.2 / +1.5 % | 27 / 27 / 28 | −0.11 / −0.34 / −0.04 %p | 0.0059 / 0.0594 | 0/3 |

**사용자 질문에 대한 답:**
1. **train loss가 계속 감소하는가:**
   - ETT는 학습 내내 내려간다(입력 96에서 −8 ~ −10 %, 720에서 −26 %). 끝에서 거의 멈춘 것은 lr이 1/100 이하로 깎인 뒤라서다.
   - MIT-BIH도 끝까지 내려간다(마지막 5 epoch에 −38 ~ −46 %). 30 epoch를 다 써도 train CE가 아직 줄고 있다.
2. **과적합이 있는가:**
   - **ETT는 있다.** validation이 epoch 0–3에서 가장 낮고, 그 뒤 train이 3–25 % 더 내려가는 동안 validation은 1–4 % 올라간다. 비교된 model들은 사실상 1–3 epoch 학습한 weight다.
   - 입력이 길수록(head가 커질수록) 빨리, 크게 일어난다.
   - 기준 model과 Spikformer식의 모양은 같다. SpikeDE로 바꾸면 조금 더 심하다(과적합 표시 8/12, validation 상승 +1.4 ~ +1.8 %).
   - **MIT-BIH는 test 성능이 끝까지 거의 떨어지지 않는다.** 하지만 train CE가 test CE의 1/8–1/10까지 내려가 학습 data를 거의 외운 상태다. 기준 pop LIF SpikeDE의 seed 하나는 test CE가 최저점보다 7.1 % 올랐다.
3. **그 밖에:**
   - ETTm2 H96만 학습이 길게 이어진다(최저 epoch 4–13).
   - ETT에서 lr을 깎는 시점(2 epoch 정체)이 과적합이 시작되는 시점과 겹친다. 그래서 "더 학습하면 좋아질" 여지가 있는지는 이 기록으로는 알 수 없다.

**읽는 법 (내 판단, 행동하지 않음):**
- ETT 비교는 모두 "1–3 epoch 만에 과적합하는 학습 설정" 안에서 이뤄졌다. lr을 낮추거나 정규화(dropout, weight decay)를 더하면 결과가 바뀔 수 있다.
- 중단한 lr 시험의 끝난 run 하나(입력 720, Spikformer식, lr 0.00005: test 0.3633 대 0.3813)가 그 가능성을 보여 주지만, run 하나라 판정이 아니다.
- MIT-BIH는 마지막 epoch로 시험하므로 과적합이 생기면 바로 성능에 들어가는데, 지금은 그런 모습이 없다.

**한계:**
- 탐색 수준의 서술이다. 문턱은 내가 정했다.
- ETT train L1은 학습 모드에서 epoch 동안 평균한 값이라 validation과 같은 조건이 아니다.
- MIT-BIH의 epoch별 test 값은 고르기에 쓰지 않았지만 test를 읽은 것이다.
- CinC와 이상 탐지는 보지 않았다.

**산출물 (Git):** `classification/loss_trends.py`, `classification/results/flif-v1-loss-trends.{md,csv}`. 학습이 없으므로 tag는 붙이지 않는다.

---

## 2026-11-18 23:59 KST — 사전 고정 + 구현 (학습 전): auxiliary loss 시험 (사용자 요청 11-18 밤의 1번) — NSMT의 재구성 손실을 기준 model에 켠다. Neocortex 출력만 읽는 Linear decoder가 각 patch의 저주파 부분을 복원하고, 그 오차를 학습 손실에 더한다. 기준 model 두 가지(Hippocampus spikingjelly / 전부 SpikeDE) × pop LIF / pop f-LIF에, ETT 4칸 × seed 3 = 48 run과 MIT-BIH seed 3 = 12 run이다. 끈 run과 Spikformer식은 기존 run을 쓴다. ETT는 forecasting wrapper에 decoder 호출을 더했다. 기본 경로는 16/16 같고 1 epoch 기본 smoke가 0.286664를 재현했다. 점검 14/14, smoke 10/10

**직전 commit:** `a55b422c3` (SpikeDE 기준 비교 결과, tag `exp/nsmt-flif-neo-20261118-sde`). branch `exp/nsmt-flif-neo`.

**사용자 요청 (11-18 밤, 원문):**
1. "auxiliary loss를 ON해서 실험하여 비교해줘."
2. "현재 cross-attention이 아닌 hippo와 neo의 두 tensor를 합치는 데에 "효과적일 거라고 생각하는" 방법을 'SNN 선행 연구 기반'으로 리스트업 해줘." → 문헌 조사 중이다(따로 보고한다).
3. loss 경향 분석 → 바로 앞 항목.

**배경:**
- auxiliary loss = NSMT의 재구성 손실이다. `weak_decoder`(Linear D → patch 길이, bias 없음)가 Neocortex 출력 spike만 읽고, 입력 각 patch의 DCT 저역 부분을 복원한다. 손실은 (1 − r) × 과제 손실 + r × 재구성 MSE다.
- 기준 model은 10-29 B형부터 이 손실을 꺼 왔다(MIT-BIH AUX 0, ETT는 wrapper가 decoder를 부르지 않음). NSMT 논문과 원 code는 켠다.
- 10-20/21 시험(이전 NSMT 형태, CinC·SHD)에서는 끄거나 비중을 바꿔 좋아진 설정이 없었다. SHD population f-LIF만 비중이 클수록 좋았는데, SHD는 지금 과제가 아니다.
- 지금 기준 model은 Neocortex를 거의 쓰지 않는다. 시험 때 Neocortex를 0으로 바꿔도 ETT MSE가 1 % 안쪽으로 움직인다. 재구성 손실은 Neocortex 출력이 입력 내용을 담도록 직접 학습시키므로, Neocortex를 쓰게 만들 수 있는 후보다.

**무엇을 켜나:**
- **ETT** (NSMT 예측 설정, `run_ett.sh` / 논문 Table 13 값): r = α × 예측 길이 / 720.

| 데이터 | α | 저역 비율 (keep_ratio) | r (H96) | r (H720) |
|---|---|---|---|---|
| ETTh2 | 0.8 | 0.3 | 0.1067 | 0.8 |
| ETTm2 | 0.5 | 0.25 | 0.0667 | 0.5 |

  - validation, early stopping, weight 고르기는 지금처럼 예측 L1로만 한다. 원 NSMT는 합친 손실로 멈추고 마지막 weight를 썼다. 우리 비교 방식에 맞췄다.
- **MIT-BIH:** 0.9 × CE + 0.1 × 재구성 MSE, keep_ratio 0.15다. ECG framework 기본값이고 NSMT 재현 run과 같다.
- decoder는 시험(추론) 때 쓰지 않는다. 그래서 추론 energy는 바뀌지 않아야 한다.
- **기준 model 두 가지 모두에 켠다.** 비교 기준 Spikformer를 spikingjelly(`spk_ssa`)로 할지 SpikeDE(`spkall_lif`)로 할지 사용자가 아직 정하지 않았다. 그래서 각 기준 model을 같은 기준의 Spikformer식과 비교한다.

**run:**
- suite `flif-v1-ett-aux` (48 run): `nsmt4q_pop_<lif|flif>_{msn,msn_sde}_aux` × ETTh2 / ETTm2 × H96 / H720 × seed 42 / 7 / 2026. 나머지 설정은 그대로다.
- suite `flif-v1-mitbih-aux` (12 run): 같은 네 조건 × seed 3.
- 끈 쪽 비교 대상: `flif-v1-ett-ms` / `flif-v1-ett-sde`, `flif-v1-mitbih-ms` / `flif-v1-mitbih-sde`.
- Spikformer식 비교 대상: `flif-v1-gen-ett` / `flif-v1-gen-mitbih` (spk_ssa), `flif-v1-ett-sde` / `flif-v1-mitbih-sde` (spkall_lif).

**판정 (사전 고정, `summarize_aux.py`; 기준 model마다, neuron마다; 규칙은 SpikeDE 비교와 같음):**
- **A1** 켬 − 끔.
  - ETT: 12쌍. 좋음 = R ≤ −1 %이고 8/12 낮음.
  - MIT-BIH: 좋음 = 평균 ≥ +0.5 %p이고 2/3 양수.
  - 나쁨은 그 거울이다.
- **A2** 켠 기준 model − 같은 기준의 Spikformer식(같은 규칙). neuron마다 종합한다:
  - strong: 한 과제 이상 좋음이고 나쁨 없음.
  - weak: 방향만 맞음.
  - 나머지: 지지 안 됨.
- **A3** 격차 변화: A2 − (끈 기준 model − Spikformer식).
  - ETT: 쌍마다. 커짐 = 평균 ≤ −1 %p이고 8/12 음수.
  - MIT-BIH: seed마다. 커짐 = 평균 ≥ +0.5 %p이고 2/3.
- 두 neuron 규칙과 한 칸 빼기는 지금까지와 같다.
- **보고 전용:**
  - 마지막 epoch 재구성 MSE, Neocortex 발화율.
  - energy(켬 / 끔, Spikformer식 대비).
  - 첫 epoch 멈춤, run 시간.
  - spikingjelly 기준 model의 학습 뒤 진단(`coupling_diag.py --arms aux`): 시험 때 Neocortex를 0으로 바꾼 ΔMSE 등을 지금 checkpoint의 값(`flif-v1-xnor-diag-now.json`)과 나란히 적는다.
- 값이 빠지거나 중복되거나 유한하지 않으면 멈춘다. 새 run 폴더의 `_nalif`가 기준과 맞지 않아도 멈춘다. ETT 폴더의 keep_ratio가 0.3 / 0.25가 아니거나, MIT-BIH 줄이 aux=0.1이 아니거나, 새 줄이 sha 하나가 아니어도 멈춘다.

**읽는 법 (미리 적음):**
- **A1 좋음:** 재구성 손실이 그 기준 model에 도움이 된다. 기본으로 켤지는 사용자가 정한다.
- **A2 종합 strong:** 켠 기준 model이 Spikformer식보다 낫다고 말할 수 있다.
- **진단에서 "Neocortex 0" 손해가 지금보다 크면:** model이 Neocortex를 더 쓴다. T = N contribution의 근거로 쓸 수 있는지 함께 본다. 성능 판정(A1 / A2)이 차이 없음이면 근거로 쓰지 않는다.
- **A1 나쁨 (특히 ETT H720, r 0.5–0.8):** 예측 손실의 비중이 0.2–0.5로 줄어 생긴 손해일 수 있다. 칸을 따로 본다.

**사전 예상:**
- A1: 두 기준, 두 neuron, 두 과제 모두 차이 없음. ETT H720 칸에서는 조금 나빠질 수 있다(r이 크다).
- A2 / A3: 지금과 같다. spikingjelly 기준은 지지 안 됨, SpikeDE 기준은 많아야 weak.
- 재구성 MSE는 끈 run(학습되지 않은 decoder, MIT-BIH 0.08–0.10)보다 크게 낮다.
- 진단: Neocortex 0의 손해가 조금 커진다(Neocortex가 입력 내용을 더 담음). 그래도 1–2 % 안쪽이다.
- 추론 energy는 끈 run의 0.98–1.02배다.

**코드 / 스크립트:**
- `classification/forecast_wrap.py`:
  - `Forecaster.aux` 속성(기본 False)을 더했다. 켜면 forward에서 Neocortex 출력을 보관한다.
  - `aux_rec_loss()`는 `weak_decoder`로 복원하고 `org_x`(저역 목표)와의 MSE를 낸다. dual-path만 받는다.
- `classification/train_forecast.py`:
  - `--aux_alpha`(기본 0 = 지금과 같음)를 더했다. r = α × H / 720이고, r은 0과 1 사이여야 한다(아니면 멈춤).
  - 켜면 `best_log_0.csv`에 `train_task`, `train_rec` 열이 더해진다.
  - 끄면 학습 loop의 code가 이전과 같다.
- `forecasting/scripts/run_ett_dual.sh`: 조건 `nsmt4q_pop_<lif|flif>_{msn,msn_sde}_aux`. `_aux`로 끝나면 데이터마다 `--keep_ratio`, `--aux_alpha`를 붙인다.
- `classification/scripts/run_mitbih4.sh`: 같은 네 조건(AUX 0.1).
- `classification/coupling_diag.py`: `--arms aux`와 `--suite_aux`를 더했다. 기존 `now` / `new`는 그대로다.
- 새 `classification/check_aux.py`, `classification/summarize_aux.py`, `classification/scripts/make_queue_aux.sh`(대기열 60개: ETTm2 24, MIT-BIH 12, ETTh2 24).

**점검 (fail-closed):**
- **기본 경로 동일:**
  - 고치기 전 저장한 기준과 고친 뒤를 비교했다(`fw_identity_xnor.py`). Spikformer식 / 기준 model forecaster의 초기 weight, 출력, 기울기, checkpoint 출력 16/16이 같다.
  - 실행 스크립트 명령줄도 고치기 전과 같다: ETT 4개(`nsmt4q_pop_lif_msn`, `_flif_msn_sde`, `_lif_msn_xl`, `_flif_msn_nomem`), MIT-BIH 4개(`nsmt4q_pop_lif_msn`, `_flif_msn_sde`, `spk_ssa`, `nsmt4q_pop_flif_hattn`).
  - `_aux` 조건은 `--keep_ratio`, `--aux_alpha`(ETT) 또는 AUX 0.1(MIT-BIH)만 다르다.
  - **처음 MIT-BIH 명령줄 비교는 무효였다.** 가짜 python이 ETT 학습 script만 기록했고, 같은 이름의 ETT 결과 파일이 남아 있어 통과처럼 보였다. 기록 방식을 고쳐 다시 비교했다. 그 과정에서 조건 이름을 잘못 쓴 경우 하나(`nsmt4q_pop_flif_hattn`)도 고쳐 다시 돌렸다.
- **`check_aux.py` 14/14 통과.** 대상은 ETTh2 H96 pop LIF와 ETTm2 H720 pop f-LIF(seed 42 config) × spikingjelly / SpikeDE다.
  - a1: r 값 4개(0.106667 / 0.8 / 0.066667 / 0.5).
  - a2: 목표가 복원과 같은 모양([24, 28, 1, 8])이고 유한하며, 원 patch와 다르다(저역).
  - a3: 재구성 손실만으로 역전파하면 decoder와 Neocortex에만 기울기가 가고, attention의 q_linear와 head는 0이다.
  - a4: aux를 켜도 예측 출력은 같다.
  - a5: Spikformer식이나 forward 없이 부르면 거부한다.
- **smoke** (1 epoch, seed 42, RESULT 10, SKIP 0):
  - **기본 경로 끝단 확인:** `nsmt4q_pop_lif_msn` ETTh2 H96의 test MSE 0.286664, validation 0.313381이 11-14(`91d3b2d93`) / 11-08(`ebac2538e`) smoke와 같다.

| 조건 | 칸 | test MSE / F1 | r | 첫 epoch train 손실 = (1 − r) 과제 + r 재구성 |
|---|---|---|---|---|
| 기준 pop LIF aux | ETTh2 H96 | 0.287335 | 0.106667 | 0.388454 = 0.893333 × 0.362862 + 0.106667 × 0.602784 |
| 기준 pop f-LIF aux | ETTh2 H96 | 0.286287 | 0.106667 | 0.381331 (과제 0.362833, 재구성 0.536256) |
| 기준 pop LIF SpikeDE aux | ETTh2 H96 | 0.289371 | 0.106667 | 0.389233 |
| 기준 pop f-LIF SpikeDE aux | ETTh2 H96 | 0.288334 | 0.106667 | 0.382097 |
| 기준 pop f-LIF aux | ETTm2 H720 | 0.401541 | 0.5 | 0.307697 = 0.5 × 0.413244 + 0.5 × 0.202150 |
| MIT-BIH 네 조건 | — | F1 0.7004 / 0.6925 / 0.5799 / 0.5971 | — | 손실 = 0.9 CE + 0.1 MSE (예: 0.48183 = 0.9 × 0.533632 + 0.1 × 0.015615) |

  - ETT 폴더에는 `keep_ratio+0.3` / `+0.25`가 들어 있다. SpikeDE 조건에는 `_nalif`가 있다. MIT-BIH RESULT는 aux=0.1이다.
- **요약 스크립트 시험 (가짜 suite):** 기존 끈 run에 정해진 배율과 이동을 넣었다.
  - A1 / A3가 심어 둔 값을 그대로 냈다(ETT −2.00 / +2.00 %, MIT-BIH +0.60 / −0.60 %p 등).
  - 참고 줄은 기록된 값을 재현했다(spikingjelly −0.12 / −0.21 %, SpikeDE −0.80 / −0.75 %).
  - 실패해야 하는 3경우가 멈췄다: keep_ratio 틀림, aux 가중치 틀림, sha 둘.

**실행:**
- NSMT/에서 tmux `flif_aux`로 다음을 띄운다(GPU 하나에 run 하나):
  `bash nsmt_flif_v1/classification/scripts/make_queue_aux.sh && bash scripts/gpu_pool2.sh nsmt_flif_v1/classification/scripts/queues/aux-20261119.txt 0,1,2,3 2>&1 | tee -a nsmt_flif_v1/forecasting/results/flif-v1-aux-pool.log`
- 끝나는 시각은 어림하지 않는다.
- 끝나면(classification 폴더):
  1. pool 기록을 두 suite의 `pool_runs.txt`로 복사한다.
  2. `python energy_recount_ett.py --suite flif-v1-ett-aux`를 돌린다.
  3. `python coupling_diag.py --arms aux --out_json results/flif-v1-aux-diag.json --out_md results/flif-v1-aux-diag.md`를 돌린다.
  4. `python summarize_aux.py --diag results/flif-v1-aux-diag.json`을 돌린다.
- pool이 도는 동안 저장소의 code와 실행 스크립트를 고치지 않는다.

**한계:**
- aux 설정(α, keep_ratio)은 NSMT 값 그대로이고 다시 고르지 않았다.
- ETT H720은 예측 손실의 비중이 0.2(ETTh2) / 0.5(ETTm2)로 작아진다.
- 고르기는 예측 L1이다(원 NSMT와 다름).
- seed 3개, ETT와 MIT-BIH만 본다.
- 진단은 spikingjelly 기준 model만 한다.

**not run:** Spikformer식에 aux(Neocortex가 없어 해당 없음), 원 신호 그대로 복원(keep_ratio 0), α 탐색, CinC, 이상 탐지.

**commit:** 앞 항목(loss 경향 분석)과 이 항목, code, 스크립트, 점검, smoke 결과를 commit 하고 `exp/nsmt-flif-neo`만 push 한 뒤 pool을 시작한다. 이 commit이 새 run들의 sha가 된다.

---

## 2026-11-19 10:51 KST — 결과: auxiliary loss 시험, 저주파 복원 (60 run, 사전 고정 `d9a3e35ab`) — **켜도 기준 model은 좋아지지 않았다.** 두 기준 model(spikingjelly / 전부 SpikeDE) × pop LIF / pop f-LIF × ETT / MIT-BIH 모두 켬 − 끔이 "차이 없음"이다(ETT R +0.11 ~ +0.46 %, MIT-BIH −0.34 ~ +0.07 %p). Spikformer식 대비 판정과 격차도 바뀌지 않았다. 종합은 spikingjelly 기준 두 neuron 모두 "지지 안 됨", SpikeDE 기준 pop LIF "약함(방향만)", pop f-LIF "지지 안 됨"이다. 대신 Neocortex의 쓰임새는 바뀌었다. ETT에서 Neocortex 발화율이 약 4배가 됐고(0.033 → 0.13–0.14), 시험 때 Neocortex를 0으로 바꾼 손해가 pop LIF에서 −0.07 → +1.02 %로 커졌다

**branch / 기준:** `exp/nsmt-flif-neo`, 사전 고정 commit `d9a3e35ab`(새 run 60개 모두 이 sha). 사전 고정은 2026-11-18 23:59 항목이다.

**실행:** tmux `flif_aux`, GPU 4장에 run 하나씩이다. 11-18 23:59:30에 시작했고 마지막 run은 11-19 03:44에 끝났다. RESULT 60(ETT 48, MIT-BIH 12), SKIP 0.

**후처리 (사전 고정 순서 그대로):**
1. pool 기록을 두 suite의 `pool_runs.txt`로 복사했다(START / DONE 60쌍).
2. `energy_recount_ett.py --suite flif-v1-ett-aux` → 48 run, test MSE 48/48 재현, "all checks passed".
3. `coupling_diag.py --arms aux` → 24 run(spikingjelly 기준 두 neuron × 4칸 × seed 3). 기록된 test MSE를 재현했고 batch 불변성도 통과했다.
4. `summarize_aux.py --diag results/flif-v1-aux-diag.json` → `classification/results/flif-v1-aux-summary.md`.

**나쁜 것 먼저:**
- 재구성 손실은 성능을 올리지 못했다. 판정 16개(2 기준 × 2 neuron × 2 과제 × 켬−끔과 Spikformer식 대비)가 모두 "차이 없음 / 변화 없음"이다.
- ETTh2 H720 칸은 넷 중 셋이 나빠졌다(칸 판정 "나쁨" +1.27 ~ +1.47 %). 이 칸은 예측 손실의 비중이 0.2뿐이다(r 0.8).
- 추론 energy가 ETT에서 3–4 % 늘었다(Neocortex 발화가 늘어서다). 사전 예상(0.98–1.02배)은 틀렸다.

**결과 (seed 3개 평균; ETT test MSE, MIT-BIH macro-F1 %):**

| 기준 | model | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | MIT-BIH |
|---|---|---|---|---|---|---|
| spikingjelly | Spikformer식 | 0.2903 | 0.4223 | 0.1775 | 0.4034 | 92.22 |
| spikingjelly | pop LIF 끔 / 켬 | 0.2931 / 0.2927 | 0.4157 / 0.4218 | 0.1776 / 0.1766 | 0.4036 / 0.4023 | 92.16 / 92.06 |
| spikingjelly | pop f-LIF 끔 / 켬 | 0.2904 / 0.2899 | 0.4166 / 0.4224 | 0.1782 / 0.1773 | 0.4036 / 0.4030 | 92.27 / 91.92 |
| SpikeDE | Spikformer식 | 0.2921 | 0.4229 | 0.1779 | 0.4048 | 91.94 |
| SpikeDE | pop LIF 끔 / 켬 | 0.2914 / 0.2915 | 0.4163 / 0.4216 | 0.1763 / 0.1769 | 0.4029 / 0.4036 | 91.90 / 91.97 |
| SpikeDE | pop f-LIF 끔 / 켬 | 0.2897 / 0.2913 | 0.4181 / 0.4168 | 0.1766 / 0.1773 | 0.4034 / 0.4043 | 92.01 / 91.89 |

**판정 (사전 고정 규칙):**

| 기준 | 비교 | ETT pop LIF | ETT pop f-LIF | MIT-BIH pop LIF | MIT-BIH pop f-LIF |
|---|---|---|---|---|---|
| spikingjelly | A1 켬 − 끔 | +0.11 %, 6/12, 차이 없음 | +0.13 %, 6/12, 차이 없음 | −0.09 %p, 차이 없음 | −0.34 %p, 차이 없음 |
| spikingjelly | A2 켬 − Spikformer식 | −0.03 %, 8/12, 차이 없음 | −0.09 %, 7/12, 차이 없음 | −0.16 %p, 차이 없음 | −0.30 %p, 차이 없음 |
| spikingjelly | A3 격차 변화 | +0.10 %p, 변화 없음 | +0.12 %p, 변화 없음 | −0.09 %p, 변화 없음 | −0.34 %p, 변화 없음 |
| SpikeDE | A1 켬 − 끔 | +0.46 %, 4/12, 차이 없음 | +0.21 %, 4/12, 차이 없음 | +0.07 %p, 차이 없음 | −0.12 %p, 차이 없음 |
| SpikeDE | A2 켬 − Spikformer식 | −0.34 %, 8/12, 차이 없음 | −0.54 %, 9/12, 차이 없음 | +0.03 %p, 차이 없음 | −0.05 %p, 차이 없음 |
| SpikeDE | A3 격차 변화 | +0.46 %p, 변화 없음 | +0.21 %p, 변화 없음 | +0.07 %p, 변화 없음 | −0.12 %p, 변화 없음 |

- **종합:**
  - spikingjelly 기준: pop LIF, pop f-LIF 모두 지지 안 됨.
  - SpikeDE 기준: pop LIF 약함(방향만), pop f-LIF 지지 안 됨.
  - 끈 때(SpikeDE 기준)는 둘 다 ETT −0.80 / −0.75 %였다. 켜면 −0.34 / −0.54 %로 Spikformer식 쪽으로 조금 돌아갔다(모두 문턱 아래).
- 모든 판정이 "차이 없음 / 변화 없음"이라 한 칸 빼기는 적용되지 않는다.

**보고 전용:**
- **Neocortex 발화율 (ETT, 끔 → 켬):** spikingjelly pop LIF 0.0328 → 0.1426, pop f-LIF 0.0371 → 0.1407; SpikeDE 0.0332 → 0.1296, 0.0323 → 0.1360. MIT-BIH는 0.06–0.10 범위에서 조금 변했다.
- **energy (켬 / 끔):** ETT 1.03–1.04, MIT-BIH 1.00–1.02. Spikformer식 대비 기준 model은 ETT 1.29–1.56배, MIT-BIH 1.20–1.35배다.
- **재구성 MSE (마지막 epoch):**
  - ETT: spikingjelly 0.1687 / 0.0859, SpikeDE 0.1763 / 0.0877(pop LIF / pop f-LIF).
  - MIT-BIH: 켬 0.0035–0.0077, 끔 0.0955–0.1066(끈 run에서는 decoder가 학습되지 않음).
- **학습 뒤 진단** (spikingjelly 기준, 시험 때 Neocortex를 0으로 바꾼 ΔMSE, 네 칸 평균):

| neuron | 끔 (`flif-v1-xnor-diag-now.json`) | 켬 | 칸별 (켬: ETTh2 H96 / H720 / ETTm2 H96 / H720) |
|---|---|---|---|
| pop LIF | −0.07 % | +1.02 % | −1.07 / −0.55 / +3.68 / +2.01 % |
| pop f-LIF | +0.84 % | +0.69 % | +0.09 / −0.15 / +1.58 / +1.23 % |

  - Neocortex가 바꾸는 점수 비중은 0.42 → 0.45–0.46으로 거의 같다.
  - pop LIF는 ETTm2에서 Neocortex를 조금 더 쓰게 됐지만(지우면 +2–4 % 손해), 그 차이가 test 성능 향상으로 이어지지 않았다.
- **첫 epoch 멈춤 (ETT, 12 run 중):** 끔 1–4, 켬 1–4로 비슷하다.

**사전 예상과 대조:**

| 예상 | 결과 | 맞음? |
|---|---|---|
| A1: 모두 차이 없음, ETT H720 칸은 조금 나빠질 수 있음 | 모두 차이 없음; ETTh2 H720 칸 넷 중 셋 "나쁨" | 맞음 |
| A2 / A3: spikingjelly 지지 안 됨, SpikeDE 많아야 weak | 그대로 | 맞음 |
| 재구성 MSE가 끈 run보다 크게 낮음 | MIT-BIH 0.0035–0.0077 대 0.0955–0.1066 | 맞음 |
| Neocortex 0의 손해가 조금 커짐, 1–2 % 안쪽 | pop LIF −0.07 → +1.02 %(칸 최대 +3.68 %); pop f-LIF +0.84 → +0.69 % | 반만 맞음 |
| 추론 energy 0.98–1.02배 | ETT 1.03–1.04배 | 틀림 |

**읽는 법 적용:**
- A1 "좋음"이 없으므로 재구성 손실을 기본으로 켤 근거가 없다.
- 진단에서 pop LIF의 Neocortex 쓰임이 조금 늘었다. 하지만 성능 판정이 차이 없음이므로, 미리 적은 대로 T = N contribution의 근거로 쓰지 않는다.

**결론:**
- NSMT의 저주파 재구성 손실은 Neocortex를 더 발화하게 만들고(약 4배), pop LIF에서는 Neocortex를 조금 더 쓰게 만든다. 그러나 ETT와 MIT-BIH의 test 성능은 그대로이고, Spikformer식과의 차이도 그대로다.

**한계:** aux 설정은 NSMT 값 그대로다. seed 3개다. 진단은 spikingjelly 기준만 했다.

**다음 (사전 고정된 계획, 사용자 승인 11-19):** 원 시계열 복원 aux(`_auxf`)와 과적합 조치 시험을 다음 항목에서 사전 고정하고 driver 하나로 이어 돌린다.

**산출물 (Git):**
- `nsmt_flif_v1/forecasting/results/flif-v1-ett-aux/{raw.txt, pool_runs.txt, energy_recount.csv}`
- `nsmt_flif_v1/classification/results/flif-v1-mitbih-aux/{raw.txt, pool_runs.txt}`
- `nsmt_flif_v1/classification/results/flif-v1-aux-diag.{json,md}`, `flif-v1-aux-summary.md`

**commit / tag:** 이 항목과 결과 파일을 commit 하고 annotated tag `exp/nsmt-flif-neo-20261119-aux`를 붙인다. `exp/nsmt-flif-neo`와 이 tag만 push 한다.

---

## 2026-11-19 10:53 KST — 사전 고정 + 구현 (학습 전): (가) 원 시계열 복원 auxiliary loss, (나) 과적합 조치 후 Spikformer(DE)와 비교 (사용자 요청 11-19, plan 승인) — driver 하나로 이어 돌린다: F(원 시계열 aux 60 run) → S(기준 model의 aux 형태 고르기) → A1 learning rate → A2 head dropout → A3 weight decay(단계마다 seed 42 × 24 run) → B(최종 설정의 seed 7 / 2026, 최대 24 run). 고르기는 모두 validation으로 자동으로 하고, test는 판정에만 쓴다. 기본 경로 16/16 같음, 명령줄 9/9 같음, 1 epoch 기본 smoke 0.286664 재현, 점검 10/10, smoke 12/12

**직전 commit:** `2bb162037` (문헌 보고서). 그 앞은 `eb9807c86` (저주파 aux 결과, tag `exp/nsmt-flif-neo-20261119-aux`). branch `exp/nsmt-flif-neo`.

**사용자 요청 (11-19, 원문):**
1. "과적합에 대한 여러 조치를 취해서 해결한 상태에서의 test 값을 Spikformer(DE)와 비교해줘."
2. "저주파 auxiliary loss가 끝나면 이어서 원 시계열을 복원하는 auxiliary loss로 교체 후 실험해줘."
3. "우선, 문헌 조사가 끝나기 전에 위 1, 2번 항목에 대해서 plan 파일에 작성해줘."
- plan 파일(`~/.claude/plans/1-snuggly-galaxy.md`)을 사용자가 승인했다. 아래는 그 plan을 구체화한 것이다.
- "Spikformer(DE)" = 모든 neuron이 SpikeDE LIF인 Spikformer식(`spkall_lif`)이다. 기준 model도 전부 SpikeDE로 맞춘다(사용자 결정 11-18 "(가)").

### (가) 원 시계열을 복원하는 auxiliary loss
- **바꾸는 것은 복원 목표 하나다:** 저주파(keep_ratio 0.3 / 0.25 / 0.15) → 원 patch 그대로(`--keep_ratio 0`).
  - code상 keep_ratio가 0이면 `myModel._tokens_mc`가 저역 거르기를 건너뛰고 원 token을 목표로 쓴다. `check_of.py` k1로 확인했다(차이 0).
  - ETT 목표는 window 정규화된 입력의 patch다.
- **나머지는 저주파 시험과 같다:** α(ETTh2 0.8, ETTm2 0.5, r = α × H / 720; MIT-BIH 0.9 CE + 0.1 MSE), 두 기준 model × pop LIF / pop f-LIF.
- **run:** 조건 `nsmt4q_pop_<n>_{msn,msn_sde}_auxf`. suite `flif-v1-ett-auxf`(48 run), `flif-v1-mitbih-auxf`(12 run).
- **판정 (`summarize_auxf.py`; 문턱은 지금까지와 같음):**
  - F1 원 시계열 − aux 끔.
  - F2 원 시계열 − 저주파.
  - F3 원 시계열 켠 기준 model − 같은 library의 Spikformer식, 그리고 격차 변화.
  - neuron마다 종합.
- **보고 전용:**
  - `coupling_diag.py --arms auxf --out_json results/flif-v1-auxf-diag.json --out_md results/flif-v1-auxf-diag.md` (spikingjelly 기준).
  - 재구성 MSE, 발화율, energy, 첫 epoch 멈춤.
- **사전 예상:**
  - F1 / F2 / F3 모두 차이 없음. ETTh2 H720은 저주파 때처럼 나빠질 수 있다.
  - 원 신호는 고주파 잡음까지 복원해야 하므로 재구성 MSE는 저주파보다 높다.
  - Neocortex 발화율은 저주파 aux와 비슷하게 는다.

### (나) 과적합 조치 후 Spikformer(DE)와 비교 (ETT, 입력 96)
- **배경:** 11-18 23:57 loss 경향 분석. ETT validation이 epoch 0–3에서 가장 낮고 그 뒤 오른다(과적합 표시 133/180). lr은 모두 5e-6 이하로 깎인 채 끝났다.
- **model:** Spikformer(DE) `spkall_lif`, 전부 SpikeDE 기준 model pop LIF / pop f-LIF. 기준 model의 aux 형태는 S단계에서 고른다.
- **S단계 (자동, validation만):**
  - neuron마다 {끔(`flif-v1-ett-sde`), 저주파(`flif-v1-ett-aux`), 원 시계열(`flif-v1-ett-auxf`)} 중에서 고른다.
  - 기준은 4칸 × seed 3의 [validation L1 / 끔의 validation L1 − 1] 평균이 가장 낮은 것이다.
  - 끔보다 엄밀히 낮을 때만 바꾼다.
- **조치 세 단계 (두 model에 같은 후보, 고르기는 model마다, seed 42):**

| 단계 | 조치 | 후보 (지금 값은 기존 run을 다시 씀) |
|---|---|---|
| A1 | learning rate | 0.0005(지금), 0.0001, 0.00005 |
| A2 | head dropout (flat head 입력 앞, 학습 때만) | 0(지금), 0.1, 0.3 |
| A3 | weight decay (AdamW) | 0.06(지금), 0.2, 0.5 |

  - 단계마다 3 model × 4칸 × 새 값 2개 = 24 run이다.
  - **고르는 규칙:** s(v) = 네 칸의 [validation L1(v) / validation L1(앞 단계에서 고른 설정) − 1] 평균. 가장 낮은 새 값이 앞 단계 설정보다 엄밀히 낮으면 바꾸고, 아니면 그대로 둔다.
  - 가장자리 값(lr 0.00005, dropout 0.3, wd 0.5)을 고르면 "범위 끝"으로 표시한다. 사용자 결정 없이 범위를 넓히지 않는다.
  - suite는 `flif-v1-ett-of-<단계>-<값>`이다. run 폴더 이름에 dropout과 weight decay가 들어가지 않기 때문이다.
- **B단계:** 최종 설정이 지금과 다른 model만 seed 7 / 2026 × 4칸을 더 돌린다(최대 24 run). seed 42 run이 있는 suite에 넣는다.
- **판정 (`summarize_of.py`):**
  - **O1 과적합이 해결됐는가 (서술, model마다):** 최종 설정 12 run의 과적합 표시 수와 가장 좋았던 epoch의 중앙값. 정의는 `loss_trends.py`와 같다. "해결" = 과적합 표시 ≤ 3/12이고 중앙값 ≥ 4.
  - **O2 (주 비교):** 기준 model(최종) − Spikformer(DE)(최종). 12쌍이고, 좋음 = R ≤ −1 %이고 8/12 낮음, 나쁨은 그 거울이다. 두 neuron 결론과 energy를 함께 적는다.
  - **O3 격차 변화:** O2 − (지금 설정의 기준 model − Spikformer(DE)). 커짐 = 평균 ≤ −1 %p이고 8/12 음수.
  - **O4 조치의 효과:** 최종 − 지금, model마다 12쌍.
  - **종합 (neuron마다):** ETT는 O2를 쓴다. MIT-BIH는 S단계에서 고른 aux 형태의 SpikeDE 비교 값을 쓴다(MIT-BIH는 조치하지 않음; 과적합 표시 0/18).
  - **보고 전용:** 단계별 seed 42 고르기 표(validation, 참고용 test), 범위 끝 여부, epoch 수, run 시간, 발화율, energy.
- **읽는 법:**
  - O2 좋음(두 neuron, 또는 한 neuron robust)이면 과적합을 다룬 뒤 기준 model이 Spikformer(DE)보다 낫다.
  - O1 "해결 안 됨"이면 세 조치로 과적합이 풀리지 않은 것이다. 그때도 비교는 보고하되, 과적합이 남은 비교라고 적는다.
  - O4가 "좋음"이 아니면 조치가 test를 올리지 못한 것이다(validation으로 고른 설정이 test에서 이득이 없음).
- **사전 예상:**
  - S단계에서는 끔 또는 저주파가 근소한 차이로 뽑힌다.
  - A1에서는 세 model 모두 더 낮은 lr(0.0001 또는 0.00005)을 고른다. A2에서는 적어도 한 model이 dropout을 고른다. A3에서는 대부분 0.06이 유지된다.
  - O1: 과적합 표시는 줄지만 "해결" 기준(≤ 3/12, 중앙값 ≥ 4)은 많아야 한 model이 넘는다.
  - O4: Spikformer(DE)와 기준 model 모두 차이 없음이거나 −1 ~ −2 %다.
  - O2: 두 neuron 모두 차이 없음. O3: 변화 없음.

### 코드 / 스크립트 (기본값이면 지금과 같음)
- `classification/forecast_wrap.py`: `Forecaster(..., head_dropout=0.)`.
  - 0보다 크면 flat head 입력 앞에 `nn.Dropout`을 둔다. 0이면 module을 만들지 않는다.
  - h6 head와 p ≥ 1은 거부한다.
- `classification/train_forecast.py`: `--head_dropout`(기본 0)을 더했다. weight decay는 기존 `--weight_decay`를 쓴다.
- `forecasting/scripts/run_ett_dual.sh`, `run_ett_mixer.sh`:
  - env `WD`(`--weight_decay ${WD:-0.06}`)와 env `DROP`(주면 `--head_dropout`)을 더했다. RESULT 줄에는 준 경우에만 `wd=` / `drop=`이 붙는다.
  - `_auxf` 조건을 더했다. `--keep_ratio 0`에 같은 `--aux_alpha`를 쓴다.
- `classification/scripts/run_mitbih4.sh`: `_auxf` 조건(AUX 0.1, `--keep_ratio 0`가 고정값 0.15 뒤에 붙음).
- `classification/coupling_diag.py`: `--arms auxf` / `--suite_auxf`를 더했다. 기존 arm은 그대로다.
- **새 파일:**
  - `classification/select_of.py`: S / A1 / A2 / A3 고르기와 다음 단계 대기열. 상태 파일은 `results/flif-v1-of-selected.json`이다.
  - `classification/summarize_auxf.py`, `classification/summarize_of.py`, `classification/check_of.py`.
  - `classification/scripts/make_queue_auxf.sh`, `classification/scripts/of_driver.sh`.
- plan과 다른 점: `loss_trends.py`는 고치지 않았다. `summarize_of.py`가 그 `ett_run` 함수를 직접 불러 O1을 센다.

### 점검 (fail-closed)
- **기본 경로 동일:**
  - 고치기 전에 저장하고 고친 뒤 비교했다(`fw_identity_xnor.py`). 16/16 같다.
  - 실행 스크립트 명령줄도 고치기 전과 같다: ETT dual 4, mixer 2, MIT-BIH 3 = 9/9. 이번에는 모든 `*.py` 호출을 기록하는 가짜 python과 비교마다 다른 파일 이름을 썼다(11-18 실수 재발 방지).
  - 값을 주면 바뀌는 것만 바뀐다: `-lr`, `--head_dropout`, weight decay 값, `_auxf`의 `--keep_ratio 0`과 `--aux_alpha`.
- **`check_of.py` 10/10 통과** (SpikeDE 기준 pop LIF, Spikformer(DE); ETTh2 H96 seed 42 config):
  - d1: p 0이면 dropout module이 없고, p 0.3인 model과 state_dict 80 / 61 항목이 같다.
  - d2: eval 출력은 p 0.3과 0이 같다.
  - d3: 학습 모드 출력은 다르고 유한하다.
  - d4: p 1과 h6 head를 거부한다.
  - k1: keep_ratio 0이면 aux 목표 = 원 patch(차이 0). keep_ratio 0.3이면 다르다(최대 3.152).
- `check_aux.py`를 다시 돌렸다: 14/14.
- **smoke** (1 epoch, seed 42, RESULT 12, SKIP 0):
  - 기본 경로 끝단 확인: `nsmt4q_pop_lif_msn` ETTh2 H96 test 0.286664, validation 0.313381로 이전 smoke 세 번과 같다.
  - `_auxf` ETT 5개: 폴더 `keep_ratio+0.0`, "aux loss on: r = 0.106667 … keep_ratio 0.0" 4개, r 0.5 1개(ETTm2 H720). test MSE는 ETTh2 H96에서 0.286750–0.289841, ETTm2 H720에서 0.401662다.
  - `_auxf` MIT-BIH 4개: 폴더 `keep_ratio+0.0`, aux=0.1. 1 epoch F1 0.6647–0.7486.
  - 손잡이 2개: `spkall_lif` LR=0.0001 DROP=0.3 WD=0.2와 기준 pop LIF SpikeDE LR=5e-05 DROP=0.1 WD=0.5. `logargs.txt`의 lr / weight_decay / head_dropout이 준 값과 같다. 폴더는 `+lr+0.0001+` / `+lr+5e-05+`이고 RESULT는 lr= / wd= / drop=이다.
  - ETT smoke의 energy 재계산은 두 suite 모두 "all checks passed"다(dropout model 포함).
- **고르기·요약 script 시험 (가짜 suite):**
  - 가짜 실행기로 대기열을 실제처럼 돌려 S → A1 → A2 → A3 → B를 끝까지 진행했다. validation 배율을 심어 두었다.
  - 고른 값이 모두 심어 둔 답과 같았다: S pop LIF 저주파 / pop f-LIF 끔; A1 0.0001 / 0.00005(범위 끝) / 유지; A2 0.1 / 유지 / 유지; A3 유지 / 0.5(범위 끝) / 유지.
  - B 대기열은 바뀐 두 model만 16줄이었다.
  - `summarize_of.py`의 O4는 −2.49 / −3.97 %로 심어 둔 값과 같았다. "지금" 비교 줄은 기록값(−0.80 / −0.75 %, 저주파 −1.79 %)을 재현했다.
  - 실패해야 하는 6경우가 멈췄다: 줄 빠짐, RESULT lr 틀림, SKIP 줄, 단계 순서 어김, 같은 단계 반복, nan. 검색 패턴이 실제 줄에 맞는지 먼저 확인했다(4줄 일치).
  - `summarize_auxf.py`는 가짜 suite에서 심어 둔 −2.00 % / +0.60 %p를 그대로 냈다.

### 실행
- NSMT/에서 tmux `flif_of`로 `bash nsmt_flif_v1/classification/scripts/of_driver.sh 0,1,2,3`을 띄운다(GPU 하나에 run 하나).
- 기록은 `nsmt_flif_v1/forecasting/results/flif-v1-of-pool.log`에 남는다.
- 어느 단계든 RESULT 수가 맞지 않거나, SKIP이 있거나, 고르기가 실패하면 멈추고 다음 단계로 가지 않는다.
- 측정한 run 시간: ETT 입력 96은 126–4312 s(저주파 aux 묶음 포함), MIT-BIH는 372–656 s다. 낮은 lr은 epoch가 늘 수 있다. 끝나는 시각은 어림하지 않는다.
- **F단계가 끝나면** (가) 후처리: pool 기록 복사, `energy_recount_ett.py --suite flif-v1-ett-auxf`, `coupling_diag.py --arms auxf …`, `summarize_auxf.py --diag …`, 결과 기록, tag, 보고. driver는 (나)를 계속한다.
- **B단계가 끝나면** (나) 후처리: 쓰인 단계 suite마다 energy 재계산, `summarize_of.py`, 결과 기록, tag, 보고, 그리고 사용자 결정을 기다린다.
- driver가 도는 동안 저장소의 code와 실행 스크립트를 고치지 않는다. 특히 `select_of.py`는 단계 사이에 실행되므로 고치지 않는다.

### 한계와 not run
- **한계:**
  - 조치 고르기는 seed 하나(42)의 validation이고, 한 번에 하나씩 차례로 고른다(모든 조합을 보지 않음).
  - ETT 입력 96만 본다. MIT-BIH는 조치하지 않는다.
  - aux 설정은 NSMT 값 그대로다.
- **not run:**
  - MIT-BIH 과적합 조치(필요하면 80/20 validation 안을 따로 냄).
  - body 안의 dropout, head 크기 줄이기, patch 변경.
  - 같은 설정으로 두 model 맞추기.
  - 입력 336 / 720, CinC, 이상 탐지.

**commit:** 이 항목과 code, 스크립트, 점검, smoke 결과를 commit 하고 `exp/nsmt-flif-neo`만 push 한 뒤 driver를 시작한다. 이 commit이 새 run들의 sha가 된다.

---

## 2026-11-19 13:37 KST — 결과: (가) 원 시계열 복원 auxiliary loss (60 run, 사전 고정 `9c1262613`) — **복원 목표를 원 patch로 바꿔도 기준 model은 좋아지지 않았다.** 두 기준 model(spikingjelly / 전부 SpikeDE) × pop LIF / pop f-LIF × ETT / MIT-BIH에서 원 시계열 − 끔(F1), 원 시계열 − 저주파(F2), Spikformer식 대비(F3)와 격차 변화가 모두 "차이 없음 / 변화 없음"이다(F1 ETT R −0.05 ~ +0.47 %, MIT-BIH −0.26 ~ +0.10 %p). 종합은 spikingjelly 기준 pop LIF "약함(방향만)", 나머지 셋은 "지지 안 됨"이다. SpikeDE 기준의 Spikformer식 대비 R은 끈 때 −0.80 / −0.75 %에서 −0.59 / −0.29 %로 Spikformer식 쪽으로 돌아갔다(문턱 아래). Neocortex 발화율과 Neocortex를 0으로 바꾼 손해는 저주파 aux와 거의 같다

**branch / 기준:** `exp/nsmt-flif-neo`, 사전 고정 commit `9c1262613`(새 run 60개 모두 이 sha). 사전 고정은 2026-11-19 10:53 항목이다.

**실행:** tmux `flif_of`(`of_driver.sh`의 F단계), GPU 4장에 run 하나씩이다. 10:53:41에 시작했고 13:09:44에 끝났다. RESULT 60(ETT 48, MIT-BIH 12), SKIP 0, START / DONE 60쌍. run 시간은 ETT 182–1398 s, MIT-BIH 479–674 s다. driver는 확인 줄("phase F: ETT 48 RESULT, MIT-BIH 12 RESULT, 0 SKIP")을 남기고 (나)의 S단계와 A1단계로 넘어갔다(아래 "S단계" 참고).

**후처리 (사전 고정 순서 그대로):**
1. pool 기록(`forecasting/results/flif-v1-of-pool.log` 4–255행, F단계 부분)을 두 suite의 `pool_runs.txt`로 복사했다.
2. `energy_recount_ett.py --suite flif-v1-ett-auxf` → 48 run, test MSE 48/48 재현, "all checks passed".
3. `coupling_diag.py --arms auxf --out_json results/flif-v1-auxf-diag.json --out_md results/flif-v1-auxf-diag.md` → 24 run(spikingjelly 기준 두 neuron × 4칸 × seed 3). 기록된 test MSE와 최대 4.8e-7 차이로 같고, batch 불변성 24/24 통과.
4. `summarize_auxf.py --diag results/flif-v1-auxf-diag.json` → `classification/results/flif-v1-auxf-summary.md`.

**나쁜 것 먼저:**
- 원 시계열 복원도 성능을 올리지 못했다. 판정 24개(2 기준 × 2 neuron × 2 과제 × F1 / F2 / F3 / 격차 변화)가 모두 "차이 없음 / 변화 없음"이다.
- SpikeDE 기준에서 F1이 오히려 높은 쪽(나쁜 쪽)이다: pop LIF +0.21 %(5/12 낮음), pop f-LIF +0.47 %(4/12 낮음). pop f-LIF ETTh2 H96 칸은 칸 판정 "나쁨"(+1.04 %)이다.
- ETTh2 H720 칸은 F1 넷이 모두 높은 쪽이다(+0.53 ~ +0.94 %). 칸 판정 "나쁨"에는 못 미쳐 저주파 때(넷 중 셋 "나쁨", +1.27 ~ +1.47 %)보다는 덜하다.
- 추론 energy가 ETT에서 3–5 % 늘었다(F1 energy 비 1.03–1.05). Spikformer식 대비 기준 model은 ETT 1.30–1.57배, MIT-BIH 1.19–1.33배다.

**결과 (seed 3개 평균; ETT test MSE, MIT-BIH macro-F1 %):**

| 기준 | model | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | MIT-BIH |
|---|---|---|---|---|---|---|
| spikingjelly | Spikformer식 | 0.2903 | 0.4223 | 0.1775 | 0.4034 | 92.22 |
| spikingjelly | pop LIF 끔 / 저주파 / 원 시계열 | 0.2931 / 0.2927 / 0.2915 | 0.4157 / 0.4218 / 0.4179 | 0.1776 / 0.1766 / 0.1775 | 0.4036 / 0.4023 / 0.4031 | 92.16 / 92.06 / 92.26 |
| spikingjelly | pop f-LIF 끔 / 저주파 / 원 시계열 | 0.2904 / 0.2899 / 0.2900 | 0.4166 / 0.4224 / 0.4193 | 0.1782 / 0.1773 / 0.1774 | 0.4036 / 0.4030 / 0.4032 | 92.27 / 91.92 / 92.08 |
| SpikeDE | Spikformer식 | 0.2921 | 0.4229 | 0.1779 | 0.4048 | 91.94 |
| SpikeDE | pop LIF 끔 / 저주파 / 원 시계열 | 0.2914 / 0.2915 / 0.2916 | 0.4163 / 0.4216 / 0.4202 | 0.1763 / 0.1769 / 0.1762 | 0.4029 / 0.4036 / 0.4023 | 91.90 / 91.97 / 91.81 |
| SpikeDE | pop f-LIF 끔 / 저주파 / 원 시계열 | 0.2897 / 0.2913 / 0.2927 | 0.4181 / 0.4168 / 0.4209 | 0.1766 / 0.1773 / 0.1767 | 0.4034 / 0.4043 / 0.4040 | 92.01 / 91.89 / 91.75 |

**판정 (사전 고정 규칙; ETT는 R과 12쌍 중 A가 낮은 쌍 수, MIT-BIH는 seed 평균 d):**

| 기준 | 비교 | ETT pop LIF | ETT pop f-LIF | MIT-BIH pop LIF | MIT-BIH pop f-LIF |
|---|---|---|---|---|---|
| spikingjelly | F1 원 시계열 − 끔 | −0.05 %, 5/12, 차이 없음 | −0.02 %, 7/12, 차이 없음 | +0.10 %p, 차이 없음 | −0.18 %p, 차이 없음 |
| spikingjelly | F2 원 시계열 − 저주파 | −0.14 %, 7/12, 차이 없음 | −0.14 %, 6/12, 차이 없음 | +0.20 %p, 차이 없음 | +0.16 %p, 차이 없음 |
| spikingjelly | F3 원 시계열 − Spikformer식 | −0.17 %, 7/12, 차이 없음 | −0.23 %, 7/12, 차이 없음 | +0.04 %p, 차이 없음 | −0.14 %p, 차이 없음 |
| spikingjelly | F3 격차 변화 | −0.05 %p, 변화 없음 | −0.02 %p, 변화 없음 | +0.10 %p, 변화 없음 | −0.18 %p, 변화 없음 |
| SpikeDE | F1 원 시계열 − 끔 | +0.21 %, 5/12, 차이 없음 | +0.47 %, 4/12, 차이 없음 | −0.09 %p, 차이 없음 | −0.26 %p, 차이 없음 |
| SpikeDE | F2 원 시계열 − 저주파 | −0.24 %, 9/12, 차이 없음 | +0.26 %, 6/12, 차이 없음 | −0.16 %p, 차이 없음 | −0.14 %p, 차이 없음 |
| SpikeDE | F3 원 시계열 − Spikformer식 | −0.59 %, 10/12, 차이 없음 | −0.29 %, 8/12, 차이 없음 | −0.13 %p, 차이 없음 | −0.19 %p, 차이 없음 |
| SpikeDE | F3 격차 변화 | +0.21 %p, 변화 없음 | +0.46 %p, 변화 없음 | −0.09 %p, 변화 없음 | −0.26 %p, 변화 없음 |

- **종합 (Spikformer식보다 낫다는 주장):**
  - spikingjelly 기준: pop LIF 약함(방향만), pop f-LIF 지지 안 됨. pop LIF가 저주파 때 "지지 안 됨"에서 "약함"으로 바뀐 것은 ETT −0.17 %, MIT-BIH +0.04 %p라는 아주 작은 값의 방향 때문이다.
  - SpikeDE 기준: 두 neuron 모두 지지 안 됨. 끈 때는 pop f-LIF가 "약함"이었다.
- 모든 판정이 "차이 없음 / 변화 없음"이라 한 칸 빼기는 적용되지 않는다.

**보고 전용:**
- **Neocortex 발화율 (ETT, 끔 → 저주파 → 원 시계열):** spikingjelly pop LIF 0.0328 → 0.1426 → 0.1491, pop f-LIF 0.0371 → 0.1407 → 0.1542; SpikeDE 0.0332 → 0.1296 → 0.1378, 0.0323 → 0.1360 → 0.1456. MIT-BIH는 0.06–0.10 범위다.
- **재구성 MSE (마지막 epoch, pop LIF / pop f-LIF):**
  - ETT: spikingjelly 0.2818 / 0.1444, SpikeDE 0.2900 / 0.1484. 저주파는 0.1687 / 0.0859, 0.1763 / 0.0877이었다.
  - MIT-BIH: 0.0053–0.0109(저주파 0.0035–0.0077).
- **학습 뒤 진단** (spikingjelly 기준, 시험 때 Neocortex를 0으로 바꾼 ΔMSE, 네 칸 평균):

| neuron | 끔 | 저주파 | 원 시계열 | 칸별 (원 시계열: ETTh2 H96 / H720 / ETTm2 H96 / H720) |
|---|---|---|---|---|
| pop LIF | −0.07 % | +1.02 % | +0.92 % | −0.88 / −0.05 / +2.91 / +1.69 % |
| pop f-LIF | +0.84 % | +0.69 % | +0.72 % | −0.00 / +0.40 / +1.03 / +1.47 % |

  - Neocortex가 바꾸는 점수 비중은 네 칸 평균 0.43(pop LIF) / 0.44(pop f-LIF)다. 끔 0.42, 저주파 0.45–0.46과 거의 같다.
- **첫 epoch 멈춤 (ETT, 12 run 중 validation 최저가 epoch 0):** 원 시계열 3–4, 끔 1–4, 저주파 1–4. epoch 수는 11–26이다.

**사전 예상과 대조:**

| 예상 | 결과 | 맞음? |
|---|---|---|
| F1 / F2 / F3 모두 차이 없음 | 모두 차이 없음 / 변화 없음 | 맞음 |
| ETTh2 H720은 저주파 때처럼 나빠질 수 있음 | 넷 모두 높은 쪽(+0.53 ~ +0.94 %), 칸 판정 "나쁨"은 없음 | 방향만 맞음 |
| 재구성 MSE는 저주파보다 높음 | ETT 약 1.6–1.7배, MIT-BIH 약 1.4–1.7배 | 맞음 |
| Neocortex 발화율은 저주파와 비슷하게 늚 | 0.138–0.154 대 0.130–0.143 | 맞음 |

**(나)의 S단계 (driver가 자동으로 고름, validation만; 보고 전용):**
- 전부 SpikeDE 기준 model의 aux 형태는 두 neuron 모두 **원 시계열**이 뽑혔다. 4칸 × seed 3의 "끔 대비 validation L1" 평균이 pop LIF 저주파 −0.07 %, 원 시계열 −0.10 %; pop f-LIF 저주파 +0.05 %, 원 시계열 −0.02 %다.
- 사전 예상("끔 또는 저주파가 근소한 차이로 뽑힌다")은 틀렸다. 다만 차이는 0.1 % 안쪽으로 아주 작다.
- 같은 비교의 test는 반대쪽이다(위 F1 SpikeDE +0.21 / +0.47 %). 그래서 (나)의 기준 model은 test에서 끔보다 조금 나쁜 쪽에서 출발한다. 규칙은 사전 고정대로 두고 바꾸지 않았다.
- 상태는 `classification/results/flif-v1-of-selected.json`에 있다. A1단계(lr) 24 run이 13:09:44에 시작했다.

**읽는 법 적용:**
- F1에 "좋음"이 없으므로, 저주파와 마찬가지로 원 시계열 재구성 손실을 기본으로 켤 근거가 없다.
- 진단의 Neocortex 쓰임 변화는 저주파와 같은 크기다. 성능 판정이 차이 없음이므로 T = N contribution의 근거로 쓰지 않는다.

**결론:**
- 복원 목표를 저주파에서 원 patch로 바꿔도 결과는 같다. Neocortex는 더 발화하고(약 4배) pop LIF에서 조금 더 쓰이지만, ETT와 MIT-BIH의 test 성능과 Spikformer식과의 차이는 그대로다.

**한계:** aux 설정(α, AUX 0.1)은 NSMT 값 그대로이고 탐색하지 않았다. seed 3개다. 진단은 spikingjelly 기준만 했다.

**plan과 다른 점 (commit 시점):** plan은 "F단계가 끝나면 (가)를 기록, tag, 보고"였다. 그러나 지금 commit 하면 (나)에서 아직 돌 run들이 다른 sha를 기록하고, `summarize_of.py`의 "새 run은 sha 하나" 검사가 멈춘다. 그래서 이 항목과 (가)의 결과 파일은 지금 작업 트리에만 두고, (나)의 driver가 끝난 뒤 (나)의 결과보다 먼저 따로 commit 하고 tag `exp/nsmt-flif-neo-20261119-auxf`를 붙인다. 보고는 지금 한다.

**산출물 (Git, 위 commit 때 넣음):**
- `nsmt_flif_v1/forecasting/results/flif-v1-ett-auxf/{raw.txt, pool_runs.txt, energy_recount.csv}`
- `nsmt_flif_v1/classification/results/flif-v1-mitbih-auxf/{raw.txt, pool_runs.txt}`
- `nsmt_flif_v1/classification/results/flif-v1-auxf-diag.{json,md}`, `flif-v1-auxf-summary.md`

---

## 2026-11-19 17:23 KST — 결과: (나) 과적합 조치 후 Spikformer(DE)와 비교 (96 run, 사전 고정 `9c1262613`) — **과적합 조치 뒤에도 기준 model과 Spikformer(DE)의 차이는 "차이 없음"이고, 기준 model이 갖고 있던 작은 우위는 사라졌다.** 조치로 더 좋아진 쪽은 Spikformer(DE)다(test −0.86 %, 12쌍 중 10쌍 낮음; 문턱 −1 %에 조금 못 미침). Spikformer(DE)는 과적합이 "해결"됐지만(과적합 표시 8/12 → 0/12, 가장 좋은 epoch 중앙값 2.5 → 6) 기준 model 둘은 "해결 안 됨"이다(표시 5/12, 3/12이지만 중앙값 1.5 / 2.0). 기준 − Spikformer(DE)는 pop LIF +0.10 %(7/12), pop f-LIF −0.13 %(8/12)로, 조치 전(−0.59 / −0.29 %)보다 Spikformer(DE) 쪽으로 옮겨 갔다(격차 변화 +0.68 / +0.16 %p, "변화 없음"). 종합은 두 neuron 모두 "지지 안 됨"이다. energy는 Spikformer(DE)의 1.26 / 1.52배다

**branch / 기준:** `exp/nsmt-flif-neo`, 사전 고정 commit `9c1262613`(새 run 96개 모두 이 sha). 사전 고정은 2026-11-19 10:53 항목이다. (가) 결과는 앞 항목(commit `0c1dc595b`, tag `exp/nsmt-flif-neo-20261119-auxf`)이다.

**실행:** tmux `flif_of`, `of_driver.sh 0,1,2,3`, GPU 4장에 run 하나씩이다.
- S 고르기 13:09:44 → A1 13:09:44–14:28:13 → A2 14:28:13–15:21:39 → A3 15:21:39–16:21:28 → B 16:21:28–17:17:34, "ALL DONE".
- 단계마다 24 run, 모두 96 run이다. START / DONE(rc=0) 96쌍, RESULT 96, SKIP 0.
- B단계가 최대인 24 run이 된 것은 세 model 모두 최종 설정이 지금 설정과 달랐기 때문이다.

**후처리 (사전 고정 순서 그대로):**
1. pool 기록의 (나) 부분(`flif-v1-of-pool.log` 256–707행)을 단계 suite 6개의 `pool_runs.txt`로 복사했다.
2. 최종 설정이 쓰는 suite 두 개에 energy 재계산을 돌렸다. `energy_recount_ett.py --suite flif-v1-ett-of-A2-0.1`은 20 run, `--suite flif-v1-ett-of-A3-0.2`는 28 run이고 둘 다 "all checks passed"다.
3. `summarize_of.py` → `classification/results/flif-v1-of-summary.md`. fail-closed 검사(줄 수, SKIP, SpikeDE 접미사, lr 폴더, RESULT lr / wd / drop, 칸마다 seed 3개, 새 run sha 하나)를 모두 통과했다.

**나쁜 것 먼저:**
- **기준 model의 과적합은 풀리지 않았다.** 과적합 표시는 줄었지만(pop LIF 8 → 5/12, pop f-LIF 7 → 3/12), validation이 가장 낮은 epoch의 중앙값은 1.5 / 2.0으로 그대로다. 세 조치 가운데 lr은 기준 model에서 뽑히지 않았다(낮은 lr의 validation이 오히려 조금 높았다).
- **조치의 이득은 Spikformer(DE)가 더 크게 가져갔다.** Spikformer(DE) final − current는 −0.86 %(10/12)다. 칸 판정은 ETTh2 H96 −1.81 %, ETTm2 H96 −1.05 %가 "좋음"이다. 기준 model은 pop LIF −0.18 %(6/12), pop f-LIF −0.71 %(10/12)다. 셋 다 판정은 "차이 없음"이다.
- **그 결과 기준 model이 Spikformer(DE)보다 조금 낮던 test가 같아졌다.** pop LIF는 −0.59 → +0.10 %, pop f-LIF는 −0.29 → −0.13 %다. pop LIF ETTh2 H96 칸은 칸 판정 "나쁨"(+1.33 %)이다.
- 기준 model의 범위 끝 선택이 있다: head dropout 0.3(두 neuron 모두). 사전 고정대로 범위는 넓히지 않았다.

**고른 설정 (seed 42, validation; 표는 결과 파일에 있음):**

| 단계 | Spikformer(DE) | 기준 pop LIF | 기준 pop f-LIF |
|---|---|---|---|
| S (aux 형태) | 해당 없음 | 원 시계열 (끔 대비 −0.10 %) | 원 시계열 (−0.02 %) |
| A1 lr (0.0005 / 0.0001 / 0.00005) | **0.0001** (−0.04 %) | 0.0005 유지 (+0.08 / +0.01 %) | 0.0005 유지 (+0.01 / +0.01 %) |
| A2 head dropout (0 / 0.1 / 0.3) | **0.1** (−0.12 %) | **0.3** (−0.12 / −0.15 %, 범위 끝) | **0.3** (−0.09 / −0.16 %, 범위 끝) |
| A3 weight decay (0.06 / 0.2 / 0.5) | 0.06 유지 (+0.14 / +0.16 %) | **0.2** (−0.04 / −0.03 %) | **0.2** (−0.07 / −0.06 %) |

- 모든 단계에서 validation 차이가 0.16 % 이하로 아주 작다. 고르기는 사전 고정 규칙(엄밀히 낮으면 바꿈)을 그대로 따랐다.

**결과 (test MSE, seed 3개 평균 ± sd):**

| model | 설정 | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 |
|---|---|---|---|---|---|
| Spikformer(DE) | 지금 (lr 0.0005, dropout 0, wd 0.06) | 0.2921 ± 0.0038 | 0.4229 ± 0.0062 | 0.1779 ± 0.0004 | 0.4048 ± 0.0023 |
| Spikformer(DE) | 최종 (lr 0.0001, dropout 0.1, wd 0.06) | 0.2868 ± 0.0005 | 0.4222 ± 0.0015 | 0.1761 ± 0.0003 | 0.4031 ± 0.0008 |
| 기준 pop LIF | 지금 (원 시계열 aux) | 0.2916 ± 0.0016 | 0.4202 ± 0.0053 | 0.1762 ± 0.0007 | 0.4023 ± 0.0009 |
| 기준 pop LIF | 최종 (lr 0.0005, dropout 0.3, wd 0.2) | 0.2906 ± 0.0042 | 0.4208 ± 0.0061 | 0.1748 ± 0.0005 | 0.4034 ± 0.0004 |
| 기준 pop f-LIF | 지금 (원 시계열 aux) | 0.2927 ± 0.0044 | 0.4209 ± 0.0039 | 0.1767 ± 0.0007 | 0.4040 ± 0.0017 |
| 기준 pop f-LIF | 최종 (lr 0.0005, dropout 0.3, wd 0.2) | 0.2892 ± 0.0057 | 0.4204 ± 0.0061 | 0.1750 ± 0.0005 | 0.4018 ± 0.0022 |

- Spikformer(DE)는 최종 설정에서 seed 사이 흔들림(sd)도 크게 줄었다(ETTh2 H96 0.0038 → 0.0005).

**판정 (사전 고정 규칙):**

| 판정 | Spikformer(DE) | 기준 pop LIF | 기준 pop f-LIF |
|---|---|---|---|
| O1 과적합 해결 (표시 ≤ 3/12이고 중앙값 ≥ 4) | 해결 (8 → 0/12, 중앙값 2.5 → 6.0) | 해결 안 됨 (8 → 5/12, 1.5 → 1.5) | 해결 안 됨 (7 → 3/12, 1.5 → 2.0) |
| O2 기준(최종) − Spikformer(DE)(최종) | — | +0.10 %, 7/12, 차이 없음 | −0.13 %, 8/12, 차이 없음 |
| (참고) 같은 비교, 둘 다 지금 설정 | — | −0.59 %, 10/12, 차이 없음 | −0.29 %, 8/12, 차이 없음 |
| O3 격차 변화 | — | +0.68 %p, 음수 3/12, 변화 없음 | +0.16 %p, 음수 6/12, 변화 없음 |
| O4 최종 − 지금 | −0.86 %, 10/12, 차이 없음 | −0.18 %, 6/12, 차이 없음 | −0.71 %, 10/12, 차이 없음 |
| 종합 (ETT O2 + MIT-BIH) | — | 지지 안 됨 | 지지 안 됨 |

- MIT-BIH는 조치하지 않았다. S단계에서 고른 원 시계열 aux 기준 model − Spikformer(DE)는 −0.13 / −0.19 %p로 차이 없음이다((가) 항목의 값).
- 모든 판정이 "차이 없음 / 변화 없음"이라 한 칸 빼기는 적용되지 않는다.

**보고 전용:**
- **energy (ETT 평균, Spikformer(DE) 같은 설정 대비):** 지금 1.30 / 1.56배 → 최종 1.26 / 1.52배. Hippocampus 발화율이 조금 줄었다(0.0615 → 0.0523, 0.0619 → 0.0537). Neocortex 발화율은 0.137 / 0.144로 거의 같다. Spikformer(DE)는 10.55 → 10.69 µJ다.
- **epoch 수 중앙값:** Spikformer(DE) 14 → 17, 기준 model 12 → 12 / 13.
- **run 시간:** 145–1605 s.

**사전 예상과 대조:**

| 예상 | 결과 | 맞음? |
|---|---|---|
| S: 끔 또는 저주파가 근소한 차이로 뽑힘 | 두 neuron 모두 원 시계열 (근소한 차이) | 틀림 |
| A1: 세 model 모두 더 낮은 lr | Spikformer(DE)만 0.0001; 기준 model은 0.0005 유지 | 틀림 (1/3) |
| A2: 적어도 한 model이 dropout을 고름 | 세 model 모두 (기준 model은 범위 끝 0.3) | 맞음 |
| A3: 대부분 0.06 유지 | Spikformer(DE)만 유지, 기준 model 둘은 0.2 | 틀림 |
| O1: 표시는 줄지만 "해결"은 많아야 한 model | 표시 모두 줄음, Spikformer(DE)만 해결 | 맞음 |
| O4: 차이 없음 또는 −1 ~ −2 % | −0.18 ~ −0.86 %, 모두 차이 없음 | 맞음 |
| O2: 두 neuron 모두 차이 없음, O3: 변화 없음 | 그대로 | 맞음 |

**읽는 법 적용:**
- O1 "해결 안 됨"(기준 model): 세 조치로 기준 model의 이른 validation 최저점은 풀리지 않았다. 따라서 O2는 "기준 model에는 과적합이 남은 비교"다.
- O4가 셋 다 "좋음"이 아니다: validation으로 고른 설정이 test에서 문턱만큼의 이득을 주지 못했다. 다만 Spikformer(DE)는 −0.86 %로 문턱에 가깝다.
- 추론(검증 안 함): 기준 model의 validation이 epoch 1–2에서 가장 낮은 현상은 head 쪽 조치(dropout, weight decay)로 바뀌지 않았다. 원인이 head가 아닌 곳(예: Neocortex / 결합부의 학습 속도, aux loss)에 있을 수 있다. 이 시험은 그것을 가리지 못한다.

**결론:**
- 사용자 요청("과적합 조치 후 test를 Spikformer(DE)와 비교")에 대한 답: 같은 세 조치를 validation으로 고르면 Spikformer(DE)는 과적합이 풀리고 test가 조금 좋아진다(−0.86 %). 기준 model은 과적합이 남고 test가 덜 좋아진다(−0.18 / −0.71 %). 그 결과 둘의 차이는 "차이 없음"이고(+0.10 / −0.13 %), 조치 전 기준 model의 작은 우위(−0.59 / −0.29 %)는 사라졌다.
- 논문 목표("Spikformer보다 평균적으로 낫다")에 대해: ETT에서 그 근거는 이번 시험으로 더 약해졌다. energy는 여전히 1.26–1.52배다.

**한계:**
- seed 42 하나로 골랐고, 단계마다 후보는 두 개뿐이다(가장자리 dropout 0.3).
- 세 조치를 차례로 골랐다(함께 고르지 않음). 단계 사이 상호작용은 보지 않았다.
- 입력 96, ETT 4칸만 봤다. MIT-BIH는 조치하지 않았다.
- 과적합 정의는 `loss_trends.py`의 것(최고점 뒤 train ≥ 2 % 하락, validation ≥ 1 % 상승)이다.

**not run:** MIT-BIH 과적합 조치, body 안 dropout(spike dropout), head 크기 줄이기, patch 변경, 같은 설정으로 두 model 맞추기, dropout 범위 넓히기(0.3 초과), 입력 336 / 720, CinC, 이상 탐지.

**다음:** 사용자 결정을 기다린다. 열린 결정: 문헌 후보(1순위 문턱 앞 current 주입 등) 시험 여부, 비교 기준 설정(지금 설정 / 이번 최종 설정), lr 시험 재개, 이상 탐지, DNN 비교표.

**산출물 (Git):**
- `nsmt_flif_v1/forecasting/results/flif-v1-ett-of-{A1-0.0001, A1-5e-05, A2-0.1, A2-0.3, A3-0.2, A3-0.5}/{raw.txt, pool_runs.txt}`, 그리고 `flif-v1-ett-of-A2-0.1/energy_recount.csv`, `flif-v1-ett-of-A3-0.2/energy_recount.csv`
- `nsmt_flif_v1/classification/results/flif-v1-of-selected.json`, `flif-v1-of-summary.md`
- 대기열(`classification/scripts/queues/of-*.txt`)과 pool 기록(`flif-v1-of-pool.log`)은 local에 둔다.

**commit / tag:** 이 항목과 결과 파일을 commit 하고 tag `exp/nsmt-flif-neo-20261119-of`를 붙인다(이 항목은 자기 commit을 tag로 가리킨다).

---

## 2026-11-19 20:04 KST — 사전 고정 + 구현 (학습 전): positional encoding 끔 시험 (사용자 요청 11-19 저녁) — attention의 학습되는 relative position bias를 빼고(`--ssa_pe 0`) Spikformer(DE)와 기준 model(pop LIF / pop f-LIF, 전부 SpikeDE)을 다시 학습한다. embedding의 absolute position은 지금도 꺼져 있어서, 이것으로 두 positional encoding이 모두 꺼진다. ETT 4칸 × seed 3 × 3 model = 36 run, MIT-BIH seed 3 × 3 model = 9 run, 모두 45 run. 켠 쪽은 기존 run을 쓴다. 실행 스크립트 명령줄은 스위치를 안 주면 11/11 같고, 점검 24/24, smoke 6/6, 판정 script 가짜 data 시험 통과

**직전 commit:** `228850c4a` ((나) 과적합 시험 결과, tag `exp/nsmt-flif-neo-20261119-of`). branch `exp/nsmt-flif-neo`.

**사용자 요청 (11-19 저녁, 원문):** "relative positional encoding을 끄고 실험을 해줘. (Spikformer 도 마찬가지)". 같은 메시지의 앞 질문은 "attention에서 적용되는 relative positional encoding 과 embedding 단에서 더해지는 absolute positional encoding을 둘 다 OFF하게 되면 결과가 어떻게 달라져?"(11-19 오후)에서 이어진 것이다.

**질문:**
1. bias를 빼면 각 model의 성능이 어떻게 달라지는가.
2. bias가 없을 때 기준 model이 Spikformer(DE)보다 나은가. Spikformer(DE)는 token 순서 정보를 bias에서만 얻고, 기준 model은 Neocortex가 token을 순서대로 읽으므로(T = N) 순서 정보가 남는다.

**지금 상태 (code와 저장된 run 설정으로 확인):**
- embedding의 absolute position(`--pos_emb`)은 기준 model과 Spikformer(DE) 모두 꺼져 있다(`pos_emb False`).
- 켜져 있는 것은 attention의 relative position bias 하나다(`ssa_pe 1`; 거리 j − i마다 head별 값 하나를 학습해 attention 점수에 더함).
- Neocortex에는 positional encoding이 없다.
- 예측 head의 차이: ETT는 N개 token을 순서대로 이어 붙여 Linear에 넣는다(위치를 head가 앎). MIT-BIH는 token 평균을 읽는다(위치를 head가 모름).

**설계:**
- **model (모든 neuron SpikeDE, 사용자 결정 11-18 "(가)"):** Spikformer(DE) `spkall_lif`, 기준 model `nsmt4q_pop_lif_msn_sde` / `nsmt4q_pop_flif_msn_sde`. aux loss 없음.
- **학습 설정:** 지금 설정 그대로다(ETT lr 0.0005, head dropout 0, weight decay 0.06; MIT-BIH 30 epoch, lr 0.01). (나)에서 고른 최종 설정은 쓰지 않는다. 이유: 켠 쪽의 seed 3개 run이 지금 설정으로 있고, 이후 비교에 쓸 설정은 사용자 결정이 아직 없다.
- **끈 쪽 (새 run):** 실행 스크립트에 env `PE=0`을 주면 `--ssa_pe 0`이 붙는다. suite `flif-v1-ett-nope`(36 run), `flif-v1-mitbih-nope`(9 run).
- **켠 쪽 (기존 run):** `flif-v1-ett-sde`, `flif-v1-mitbih-sde`(11-18, sha `11c83b385`).
- seed 42 / 7 / 2026. ETT는 ETTh2 / ETTm2 × H96 / H720, 입력 96.

**판정 (`summarize_nope.py`; 문턱은 지금까지와 같음):**
- **N1 끔 − 켬 (model마다):** ETT는 12쌍의 test MSE 상대 차이 평균 R. 나쁨 = R ≥ +1 %이고 8/12 높음, 좋음은 그 거울. MIT-BIH는 seed별 macro-F1 차이 d. 나쁨 = 평균 ≤ −0.5 %p이고 2/3 음수.
- **N2 (주 비교) 기준(끔) − Spikformer(DE)(끔), neuron마다.** 참고 줄은 둘 다 켠 비교다(ETT −0.80 / −0.75 %, MIT-BIH −0.04 / +0.07 %p; 11-18 기록값).
- **N3 격차 변화 = N2 − 켠 비교.** ETT 커짐 = 평균 ≤ −1 %p이고 8/12 음수. MIT-BIH 커짐 = 평균 ≥ +0.5 %p이고 2/3 양수.
- **종합 (neuron마다, `summarize_sde.overall`):** N2의 ETT와 MIT-BIH로 strong / 약함(방향만) / 지지 안 됨.
- **보고 전용:** energy, 발화율, epoch 수, 첫 epoch 멈춤, MIT-BIH accuracy.

**읽는 법 (미리 정함):**
- N1에서 Spikformer(DE)가 "나쁨"이고 기준 model은 "나쁨"이 아니며 N2가 "좋음"이면: bias가 없을 때 Neocortex의 순서 처리가 Spikformer(DE)에 없는 순서 정보를 준다는 근거다. 다만 이것은 **"positional encoding이 없는 조건에서"**의 우위다. bias를 켠 Spikformer(DE)보다 낫다는 뜻이 아니므로, 논문 목표("Spikformer보다 평균적으로 낫다")의 근거로는 쓰지 않고 T = N contribution의 보조 근거로만 쓴다.
- N1이 세 model 모두 "차이 없음"이면: 이 두 과제에서는 relative position bias가 필요 없다. T = N 근거는 되지 않는다.
- 기준 model도 "나쁨"이면: 기준 model도 순서 정보를 bias에 기대고 있다.

**사전 예상:**
- ETT N1: 세 model 모두 차이 없음. head가 위치를 알고, 학습된 bias도 작다(평균 |b| 0.015–0.018). Spikformer(DE)는 ETTm2 H96에서 조금 나빠질 수 있다(11-18에 시험 때만 뺐을 때 +3.29 %).
- MIT-BIH N1: Spikformer(DE)는 음수 쪽이지만 −0.5 %p에 못 미칠 수 있다(차이 없음). 근거는 둘이다. beat가 창 가운데 맞춰져 있어 patch 내용만으로 위치가 대체로 드러난다. 아래 점검 n3에서 학습된 bias를 가진 Spikformer(DE)도 token을 섞었을 때 예측이 64개 중 2개만 바뀌었다(입력은 무작위 잡음). 기준 model은 차이 없음.
- N2 / N3: ETT 차이 없음 / 변화 없음. MIT-BIH는 기준 model 쪽으로 기울지만 "좋음"은 많아야 한 neuron.
- 종합: 많아야 한 neuron이 strong, 아니면 약함(방향만).

### 코드 / 스크립트
- model code는 고치지 않았다. `--ssa_pe`는 10-21부터 있던 옵션이다.
- `forecasting/scripts/run_ett_dual.sh`, `run_ett_mixer.sh`, `classification/scripts/run_mitbih4.sh`: env `PE`를 더했다. `PE=0`이면 `--ssa_pe 0`이 붙고 RESULT 줄에 `pe=0`이 붙는다. 0이 아닌 값은 거부한다. 안 주면 명령줄과 RESULT가 이전과 같다.
- run 폴더에는 기존 규칙대로 `_nope` 접미사가 붙는다(`config.py`).
- 새 파일: `classification/check_nope.py`, `classification/summarize_nope.py`, `classification/scripts/make_queue_nope.sh`(대기열 45줄: ETTm2 18, MIT-BIH 9, ETTh2 18).
- 보고서 정정: `reports/NSMT 결합부 비attention 융합 후보.md`의 "neo_grad = 0.5" 문장에 정정 줄을 더했다(아래 "내 실수").

### 점검 (fail-closed)
- **실행 스크립트 명령줄:** 고치기 전 사본과 고친 뒤를 가짜 python(모든 `*.py` 호출의 인자를 기록)으로 비교했다. `PE`를 안 주면 11/11 같다(ETT dual 4, mixer 2, LR / DROP / WD를 준 mixer 1, MIT-BIH 4). `PE=0`이면 `--ssa_pe 0` 두 인자만 늘어난다(4/4). `PE=1`은 두 스크립트 모두 python을 부르기 전에 rc 1로 멈춘다.
- **`check_nope.py` 24/24 통과** (ETT ETTh2 H96과 MIT-BIH의 seed 42 기준 run 설정, 3 model씩):
  - n0: 기준 run 설정이 `ssa_pe 1`, `pos_emb False`다(6/6).
  - n1: `ssa_pe 0`은 bias 표와 그 index buffer 두 항목만 없앤다. 나머지 state_dict 59–87 항목은 같은 seed의 `ssa_pe 1` model과 같다.
  - n2: 초기 상태(표 = 0)의 학습 모드 출력이 `ssa_pe 1`과 비트 단위로 같다.
  - n3 (MIT-BIH, 학습된 마지막 epoch weight, eval; Hippocampus와 Neocortex 입력의 token을 같은 순열로 섞음, 입력은 무작위 잡음 64개):

    | model | 학습된 bias 그대로 | bias 표 제거 |
    |---|---|---|
    | Spikformer(DE) | 출력 최대 차이 6.52, 예측 2/64 바뀜 | **최대 차이 0.00, 예측 0/64 바뀜 (순서를 못 봄)** |
    | 기준 pop LIF | 최대 차이 16.2, 13/64 | 최대 차이 17.1, 11/64 (순서를 봄) |
    | 기준 pop f-LIF | 최대 차이 10.1, 0/64 | 최대 차이 12.7, 3/64 (순서를 봄) |

    학습된 bias 평균 |b|는 0.37–0.42다.
  - n4 (ETT, 학습된 best-validation weight, bias 표 제거): 세 model 모두 token을 섞으면 출력이 바뀐다(최대 차이 1.57–1.79, 출력 평균 크기 0.26). head가 위치를 읽기 때문이다. ETT에서는 bias 없이도 순서를 못 보는 model이 없다. 학습된 bias 평균 |b|는 0.015–0.018이다.
- **smoke (1 epoch, seed 42, `PE=0`; RESULT 6, SKIP 0):**
  - ETT: `spkall_lif` ETTh2 H96 test MSE 0.290354, 기준 pop LIF ETTh2 H96 0.289104, 기준 pop f-LIF ETTm2 H720 0.401062.
  - MIT-BIH: macro-F1 0.6518 / 0.5452 / 0.6517(`spkall_lif` / pop LIF / pop f-LIF).
  - 6개 모두 run 폴더에 `_nope`, `logargs.txt`에 `ssa_pe 0`, RESULT에 `pe=0`이 있다.
  - ETT smoke의 energy 재계산은 3 run "all checks passed"다.
  - GPU 최대 사용 memory는 0.66 GB다.
- **판정 script 시험 (가짜 suite, `scratchpad/nope/fake_test.py`):**
  - 켠 쪽 줄을 복사해 끈 쪽을 만들고 차이를 심었다(ETT MSE × 1.05 / 1.01 / 1.03, MIT-BIH F1 −2.0 / −0.4 / +0.2 %p).
  - N1이 심은 값(+5.00 / +1.00 / +3.00 %, −2.00 / −0.40 / +0.20 %p)을 그대로 냈다. N2는 −4.58 / −2.64 %, +1.56 / +2.27 %p로 손계산과 같고, 참고 줄은 기록값(−0.80 %, 11/12; −0.75 %, 9/12; −0.04 / +0.07 %p)을 재현했다.
  - 실패해야 하는 7경우가 모두 멈췄다: RESULT에 `pe` 없음, 폴더에 `_nope` 없음, nan, sha 둘, 줄 빠짐, 줄 중복, 켠 쪽 줄에 `pe=0`.

### 실행
- NSMT/에서 tmux `flif_nope`로 `bash scripts/gpu_pool2.sh nsmt_flif_v1/classification/scripts/queues/nope-20261119.txt 0,1,2,3`을 띄운다(GPU 하나에 run 하나). 기록은 `nsmt_flif_v1/forecasting/results/flif-v1-nope-pool.log`다.
- 다른 대화(`wt-flif-pop-v3`)의 이상 탐지 run 8개가 같은 GPU 4장에서 돌고 있다(GPU당 2개, 각 약 1.3 GB). 건드리지 않는다. run 시간이 낮의 측정(ETT 126–1605 s, MIT-BIH 372–674 s)보다 길어질 수 있다. 끝나는 시각은 어림하지 않는다.
- 끝나면: RESULT 36 + 9, SKIP 0 확인 → pool 기록 복사 → `energy_recount_ett.py --suite flif-v1-ett-nope` → `summarize_nope.py` → 결과 기록, tag `exp/nsmt-flif-neo-20261119-nope`, 보고.
- pool이 도는 동안 저장소의 code와 실행 스크립트를 고치지 않고, commit 하지 않는다(run의 sha가 바뀌지 않게).

**내 실수 (이 항목에서 바로잡음):**
- 11-19 오후 설명과 문헌 보고서에 "지금 code는 Neocortex로 가는 gradient를 절반으로 줄인다(`neo_grad = 0.5`)"고 적었다. 틀렸다. 0.5는 code 기본값이고, 기준 model의 실행 스크립트는 `--neo_grad 1.0`을 준다. 저장된 run 설정도 1.0이다. 보고서에 정정 줄을 더했다.
- smoke를 기다리는 명령이 자기 자신의 명령줄을 찾아서 끝나지 않았다(낮의 감시 작업과 같은 실수). 그 명령만 멈췄고 run에는 영향이 없다. 앞으로 기다릴 때는 pool 기록의 끝 줄을 본다.

**한계 (미리 적음):** 지금 학습 설정 하나만 본다. seed 3개다. MIT-BIH의 "순서를 못 봄"은 head가 평균을 읽는 구조에서 나온 것이라 다른 head에서는 성립하지 않는다. ETT는 head가 위치를 읽으므로 이 시험이 T = N을 가리지 못한다.

**not run:** absolute position 켬, (나)의 최종 설정에서의 같은 시험, spikingjelly 기준, Neocortex memory 끔 / 순서 섞기 대조, 입력 336 / 720, CinC, 이상 탐지.

**commit:** 이 항목과 스크립트, 점검, 판정 script, smoke 결과, 보고서 정정을 commit 하고 `exp/nsmt-flif-neo`만 push 한 뒤 pool을 시작한다. 이 commit이 새 run들의 sha가 된다.

---

## 2026-11-19 22:12 KST — 결과: positional encoding 끔 시험 (45 run, 사전 고정 `96fb4dc2a`) — **bias를 빼도 기준 model이 Spikformer(DE)보다 낫다는 근거는 나오지 않았다.** bias 없는 조건의 기준 − Spikformer(DE)는 ETT −0.07 % / +0.02 %(pop LIF / pop f-LIF), MIT-BIH +0.24 / +0.14 %p로 모두 "차이 없음"이다. 종합은 pop LIF "약함(방향만)", pop f-LIF "지지 안 됨"이다. ETT에서는 bias를 빼자 Spikformer(DE)가 조금 좋아져서(−0.76 %, 9/12, 차이 없음) 기준 model이 갖고 있던 작은 우위(−0.80 / −0.75 %)가 없어졌다. MIT-BIH에서는 bias를 빼면 Spikformer(DE)가 나빠지지만(−0.67 %p, "나쁨") 순서를 전혀 못 보는 상태에서도 macro-F1 91.27 %다. 사후 측정(학습 없음): bias 없이 학습한 기준 model은 Neocortex로 순서를 실제로 쓴다(token 순서를 섞으면 −8.54 / −6.09 %p). 그런데도 순서를 못 보는 Spikformer(DE)보다 높지 않다

**branch / 기준:** `exp/nsmt-flif-neo`, 사전 고정 commit `96fb4dc2a`(새 run 45개 모두 이 sha). 사전 고정은 2026-11-19 20:04 항목이다. 켠 쪽은 11-18의 `flif-v1-ett-sde` / `flif-v1-mitbih-sde`(sha `11c83b385`)다.

**사용자 요청 (11-19 저녁, 원문):** "relative positional encoding을 끄고 실험을 해줘. (Spikformer 도 마찬가지)"

**실행:** NSMT/에서 tmux `flif_nope`, `bash scripts/gpu_pool2.sh nsmt_flif_v1/classification/scripts/queues/nope-20261119.txt 0,1,2,3`(GPU 4장에 run 하나씩).
- 20:05:41 시작, 21:55:26 "all workers finished". START / DONE(rc=0) 45쌍, RESULT 36(ETT) + 9(MIT-BIH), SKIP 0.
- run 시간: ETT 157–1294 s, MIT-BIH 367–1033 s. 다른 대화(`wt-flif-pop-v3`)의 작업이 같은 GPU를 함께 썼다.
- 환경: `/home/yschoi/.conda/envs/snn_recall/bin/python`, `LD_LIBRARY_PATH=/home/yschoi/.conda/envs/snn_recall/lib`.
- 설정(사전 고정 그대로): 모든 neuron SpikeDE, aux 없음, `--ssa_pe 0`(env `PE=0`). ETT는 ETTh2 / ETTm2 × H96 / H720, 입력 96, lr 0.0005, head dropout 0, weight decay 0.06. MIT-BIH는 30 epoch, lr 0.01. seed 42 / 7 / 2026.

**후처리 (사전 고정 순서 그대로):**
1. pool 기록(`forecasting/results/flif-v1-nope-pool.log`, 145행)을 두 suite의 `pool_runs.txt`로 복사했다.
2. `energy_recount_ett.py --suite flif-v1-ett-nope` → 36 run, test MSE 36/36 재현, "all checks passed".
3. `summarize_nope.py` → `classification/results/flif-v1-nope-summary.md`. 끈 쪽 45줄 모두 폴더에 `_nope`, RESULT에 `pe=0`, sha 하나.

### 결과 (seed 평균 ± 표준편차; ETT test MSE, MIT-BIH test macro-F1 %)

| model | bias | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | MIT-BIH macro-F1 % |
|---|---|---|---|---|---|---|
| Spikformer(DE) | 켬 | 0.2921 ± 0.0038 | 0.4229 ± 0.0062 | 0.1779 ± 0.0004 | 0.4048 ± 0.0023 | 91.94 ± 0.49 |
| Spikformer(DE) | 끔 | 0.2886 ± 0.0025 | 0.4179 ± 0.0011 | 0.1769 ± 0.0011 | 0.4044 ± 0.0025 | 91.27 ± 0.16 |
| 기준 pop LIF | 켬 | 0.2914 ± 0.0021 | 0.4163 ± 0.0051 | 0.1763 ± 0.0009 | 0.4029 ± 0.0019 | 91.90 ± 0.26 |
| 기준 pop LIF | 끔 | 0.2899 ± 0.0030 | 0.4164 ± 0.0044 | 0.1770 ± 0.0008 | 0.4028 ± 0.0016 | 91.51 ± 0.28 |
| 기준 pop f-LIF | 켬 | 0.2897 ± 0.0037 | 0.4181 ± 0.0065 | 0.1766 ± 0.0013 | 0.4034 ± 0.0020 | 92.01 ± 0.49 |
| 기준 pop f-LIF | 끔 | 0.2917 ± 0.0033 | 0.4166 ± 0.0022 | 0.1764 ± 0.0008 | 0.4027 ± 0.0018 | 91.41 ± 0.46 |

### 판정 (사전 고정 규칙)

**ETT (r = A / B − 1, test MSE, %; 12쌍):**

| 비교 | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | R % | A가 낮은 쌍 | 판정 | energy A/B |
|---|---|---|---|---|---|---|---|---|
| N1 Spikformer(DE): 끔 − 켬 | −1.18 | −1.16 | −0.60 | −0.11 | −0.76 | 9/12 | 차이 없음 | 1.00 |
| N1 기준 pop LIF: 끔 − 켬 | −0.52 | +0.02 | +0.40 | −0.05 | −0.04 | 8/12 | 차이 없음 | 1.00 |
| N1 기준 pop f-LIF: 끔 − 켬 | +0.66 | −0.34 | −0.12 | −0.19 | +0.00 | 6/12 | 차이 없음 | 1.00 |
| N2 pop LIF: 기준(끔) − Spikformer(DE)(끔) | +0.43 | −0.36 | +0.04 | −0.39 | −0.07 | 6/12 | 차이 없음 | 1.24 |
| (참고) pop LIF: 둘 다 켬 | −0.23 | −1.55 | −0.95 | −0.46 | −0.80 | 11/12 | 차이 없음 | 1.25 |
| N2 pop f-LIF: 기준(끔) − Spikformer(DE)(끔) | +1.04 | −0.30 | −0.27 | −0.41 | +0.02 | 5/12 | 차이 없음 | 1.51 |
| (참고) pop f-LIF: 둘 다 켬 | −0.80 | −1.12 | −0.74 | −0.33 | −0.75 | 9/12 | 차이 없음 | 1.51 |
| N3 격차 변화 pop LIF (음수 = bias를 빼면 기준 쪽이 유리해짐) | +0.66 | +1.19 | +1.00 | +0.06 | +0.73 | 음수 4/12 | 변화 없음 | |
| N3 격차 변화 pop f-LIF | +1.84 | +0.82 | +0.47 | −0.08 | +0.77 | 음수 3/12 | 변화 없음 | |

**MIT-BIH (d = A − B, test macro-F1, %p; seed 42 / 7 / 2026):**

| 비교 | seed별 d | 평균 | 판정 | energy A/B |
|---|---|---|---|---|
| N1 Spikformer(DE): 끔 − 켬 | −0.32 / −1.39 / −0.29 | −0.67 | 나쁨 | 0.98 |
| N1 기준 pop LIF: 끔 − 켬 | −0.28 / −0.62 / −0.29 | −0.39 | 차이 없음 | 0.99 |
| N1 기준 pop f-LIF: 끔 − 켬 | +0.04 / −0.56 / −1.28 | −0.60 | 나쁨 | 0.99 |
| N2 pop LIF: 기준(끔) − Spikformer(DE)(끔) | −0.10 / +0.25 / +0.55 | +0.24 | 차이 없음 | 1.23 |
| (참고) pop LIF: 둘 다 켬 | −0.14 / −0.52 / +0.55 | −0.04 | 차이 없음 | 1.21 |
| N3 격차 변화 pop LIF (양수 = bias를 빼면 기준 쪽이 유리해짐) | +0.05 / +0.77 / +0.01 | +0.28 | 변화 없음 | |
| N2 pop f-LIF: 기준(끔) − Spikformer(DE)(끔) | +0.06 / +0.72 / −0.36 | +0.14 | 차이 없음 | 1.37 |
| (참고) pop f-LIF: 둘 다 켬 | −0.30 / −0.12 / +0.62 | +0.07 | 차이 없음 | 1.35 |
| N3 격차 변화 pop f-LIF | +0.36 / +0.84 / −0.99 | +0.07 | 변화 없음 | |

**종합 (bias 없는 조건에서 기준 model이 Spikformer(DE)보다 나은가; `summarize_sde.overall`):** pop LIF **약함(방향만)**, pop f-LIF **지지 안 됨**.

**사전에 정한 읽는 법에 대 보면:**
- T = N 근거가 되는 조건은 "N1에서 Spikformer(DE)가 나쁨, 기준 model은 나쁨이 아님, N2가 좋음"이었다. 채워지지 않았다. MIT-BIH에서 Spikformer(DE)는 "나쁨"이지만 N2는 두 neuron 모두 "차이 없음"이고, pop f-LIF는 기준 model도 "나쁨"이다.
- ETT는 세 model 모두 N1 "차이 없음"이다. 이 과제에서는 relative position bias가 필요 없다.
- MIT-BIH pop f-LIF는 기준 model도 "나쁨"(−0.60 %p; seed 2026 하나가 −1.28)이다. 사전에 정한 읽기로는 "기준 model도 순서 정보를 bias에 기대고 있다"이다.

**보고 전용 (`flif-v1-nope-summary.md`의 report only 표):**
- energy(Spikformer(DE) 같은 쪽 대비): ETT 1.24 / 1.51배(켬 1.25 / 1.51), MIT-BIH 1.23 / 1.37배(켬 1.21 / 1.35). bias를 빼도 energy는 거의 같다.
- ETT Hippocampus 발화율: Spikformer(DE) 0.0608 → 0.0588, pop LIF 0.0585 → 0.0571, pop f-LIF 0.0584 → 0.0576. Neocortex 0.0332 → 0.0311, 0.0323 → 0.0314.
- MIT-BIH accuracy %: 98.53 → 98.33, 98.47 → 98.41, 98.54 → 98.39.
- ETT에서 validation 최저가 epoch 0인 run(12개 중): Spikformer(DE) 2 → 4, pop LIF 3 → 4, pop f-LIF 4 → 3. epoch 수 11–23.

### 사후 측정 (사전 고정 아님, 학습 없음): 저장된 MIT-BIH model이 test에서 token 순서를 쓰는가

- **이유:** N2가 "차이 없음"일 때 두 가지를 가려야 한다. 기준 model이 순서를 쓰지 않는 것인지, 쓰지만 점수로 이어지지 않는 것인지.
- **방법 (`classification/order_eval_nope.py`):** 18 run(켬 9, 끔 9)의 마지막 epoch weight로 test 32,833개를 다시 평가했다.
  - 정상 순서: 기록된 macro-F1을 18/18 재현(차이 ≤ 1e-6)해야 진행한다.
  - 전체 섞기: token 11개를 고정된 순열 하나(`TokenShuffle`의 평가용 순열)로 섞어 Hippocampus와 Neocortex에 같이 넣는다.
  - Neocortex 순서만 섞기(기준 model): model에 있던 `neo_shuffle` 대조를 평가 때만 켠다. Neocortex가 섞인 순서로 읽고 출력은 원래 자리에 되돌린다. Hippocampus는 정상 순서다.
- **명령:** classification 폴더에서 `CUDA_VISIBLE_DEVICES=2 python order_eval_nope.py` → "all checks passed", `results/flif-v1-nope-order-eval.{json,md}`.

| model | bias | 정상 순서 | 전체 섞기 | 하락 %p (seed별) | 예측이 바뀐 sample % | Neocortex 순서만 섞기 | 하락 %p (seed별) | 바뀐 % |
|---|---|---|---|---|---|---|---|---|
| Spikformer(DE) | 켬 | 91.94 | 72.04 | −19.91 (−15.90 / −21.74 / −22.08) | 10.53 | — | — | — |
| Spikformer(DE) | 끔 | 91.27 | 91.27 | 0.00 (0 / 0 / 0) | 0.00 | — | — | — |
| 기준 pop LIF | 켬 | 91.90 | 74.28 | −17.62 (−17.59 / −19.57 / −15.71) | 7.27 | 88.22 | −3.69 (−3.28 / −2.00 / −5.77) | 2.05 |
| 기준 pop LIF | 끔 | 91.51 | 82.96 | −8.54 (−8.53 / −9.79 / −7.31) | 3.90 | 82.96 | −8.54 (−8.53 / −9.79 / −7.31) | 3.90 |
| 기준 pop f-LIF | 켬 | 92.01 | 76.19 | −15.82 (−12.20 / −14.91 / −20.34) | 5.31 | 87.71 | −4.30 (−2.05 / −1.77 / −9.08) | 1.56 |
| 기준 pop f-LIF | 끔 | 91.41 | 85.32 | −6.09 (−6.07 / −7.72 / −4.48) | 2.53 | 85.32 | −6.09 (−6.07 / −7.72 / −4.48) | 2.53 |

- **확인된 것:**
  - bias 없이 학습한 Spikformer(DE)는 순서를 전혀 못 본다. 섞어도 32,833개 예측이 하나도 안 바뀐다(3 seed). 그 상태로 macro-F1 91.27 %다.
  - bias 없이 학습한 기준 model은 순서를 쓴다. 섞으면 −8.54 / −6.09 %p다(3 seed 모두 하락). bias가 없으면 "전체 섞기"와 "Neocortex 순서만 섞기"의 값이 정확히 같다. bias 없는 attention과 평균 head는 token 자리에 무관하므로, 이 model에 남은 순서 통로는 Neocortex뿐이라는 뜻이다(계산이 맞는지의 확인도 된다).
  - bias가 있을 때 Neocortex 순서만 섞으면 −3.69 / −4.30 %p다. bias를 빼고 학습하면 Neocortex 순서에 대한 의존이 더 크다(pop LIF는 3 seed 모두, pop f-LIF는 3 seed 중 2개).
- **읽기 (추론):** MIT-BIH에서 순서 정보의 값어치는 작다. 순서를 전혀 못 보는 Spikformer(DE)가 bias를 가진 것보다 0.67 %p 낮을 뿐이다. 기준 model은 Neocortex로 순서를 읽고 실제로 거기에 기대지만, 그것으로 얻는 점수가 이 0.67 %p 안쪽이라 문턱(0.5 %p)을 넘는 우위가 되지 못한다. "섞었을 때의 하락"은 model이 순서에 기대는 정도이고, 순서가 주는 이득이 아니다.
- **한계:** 사후 측정이라 문턱을 미리 정하지 않았다(서술만). 순열 하나만 썼다. bias를 켠 model의 "전체 섞기"에는 학습된 bias와 어긋나는 효과가 섞여 있다. ETT에는 하지 않았다.

### 사전 예상과 맞춰 보기

| 예상 | 결과 | 맞음 |
|---|---|---|
| ETT N1: 세 model 모두 차이 없음 | 세 model 모두 차이 없음 | 맞음 |
| Spikformer(DE)는 ETTm2 H96에서 조금 나빠질 수 있다 | −0.60 %(좋아지는 방향) | 틀림 |
| MIT-BIH N1 Spikformer(DE): 음수지만 −0.5 %p에 못 미칠 수 있다(차이 없음) | −0.67 %p, 3 seed 모두 음수, "나쁨" | 방향은 맞고 판정은 틀림 |
| MIT-BIH N1 기준 model: 차이 없음 | pop LIF 차이 없음, pop f-LIF "나쁨"(−0.60 %p) | pop f-LIF 틀림 |
| N2 / N3 ETT: 차이 없음 / 변화 없음 | 그대로 | 맞음 |
| N2 MIT-BIH: 기준 쪽으로 기울지만 "좋음"은 많아야 한 neuron | +0.24 / +0.14 %p, "좋음" 없음 | 맞음 |
| 종합: 많아야 한 neuron strong, 아니면 약함(방향만) | 약함(방향만) / 지지 안 됨 | pop f-LIF 틀림 |

### 결론

- **bias 없는 조건에서도 기준 model이 Spikformer(DE)보다 낫다는 근거는 없다.** T = N의 보조 근거로 쓰려던 조건이 채워지지 않았다.
- **ETT의 작은 우위는 이번에도 남지 않았다.** 기준 − Spikformer(DE)가 −0.80 / −0.75 %(11-18)였는데, 조건을 바꾼 세 경우에서 모두 줄거나 없어졌다: 기준에 aux를 더했을 때 −0.59 / −0.29 %(11-19 (가)), 각자 과적합 조치 뒤 +0.10 / −0.13 %(11-19 (나)), bias를 뺐을 때 −0.07 / +0.02 %(이번). 판정은 처음부터 계속 "차이 없음"이다.
- **MIT-BIH는 순서가 거의 필요 없는 과제다(사후 측정 포함).** 순서를 못 보는 model이 91.27 %이고 bias가 주는 이득은 0.67 %p다. T = N이 순서를 준다는 것을 MIT-BIH의 점수로 보이기는 어렵다.
- **기준 model의 Neocortex는 순서를 실제로 쓴다(사후 측정).** "Neocortex가 안 쓰인다"가 아니라 "쓰이지만 이 과제에서 점수로 이어질 여지가 작다" 쪽이다. 다만 사전 고정한 판정이 아니다.
- energy는 bias와 무관하게 1.2–1.5배다.

**한계:** 지금 학습 설정 하나, seed 3개다. MIT-BIH의 "순서를 못 봄"은 평균 head에서만 성립한다. ETT는 head가 위치를 읽으므로 이 시험이 T = N을 가리지 못한다. 켠 쪽과 끈 쪽의 sha가 다르다(`11c83b385` / `96fb4dc2a`; 그 사이 model code의 기본 경로는 점검으로 같다고 확인한 변경뿐이다).

**not run:** (나) 최종 설정에서의 bias 끔, 순서가 필요한 과제(CinC 등)에서의 bias 끔, 다른 head(MIT-BIH flat head), ETT의 순서 섞기 평가, 입력 336 / 720, 이상 탐지.

**다음:** 사용자 결정을 기다린다. 열린 결정: aux target 변경(과거 회상 / 다음 예측)과 기억 없는 대조 검증, 문헌 후보 시험(배치 (가) / (나)), hyperparameter 점검 범위, 비교 기준 설정, lr 시험 재개, 이상 탐지, DNN 비교표.

**산출물 (Git):**
- `nsmt_flif_v1/forecasting/results/flif-v1-ett-nope/{raw.txt, pool_runs.txt, energy_recount.csv}`
- `nsmt_flif_v1/classification/results/flif-v1-mitbih-nope/{raw.txt, pool_runs.txt}`
- `nsmt_flif_v1/classification/results/flif-v1-nope-summary.md`
- `nsmt_flif_v1/classification/order_eval_nope.py`, `results/flif-v1-nope-order-eval.{json, md}`
- 대기열(`classification/scripts/queues/nope-20261119.txt`), pool 기록(`flif-v1-nope-pool.log`), run 폴더(`log/flif-v1-*-nope/`)는 local에 둔다.

**commit / tag:** 이 항목과 결과 파일을 commit 하고 tag `exp/nsmt-flif-neo-20261119-nope`를 붙인다(이 항목은 자기 commit을 tag로 가리킨다).

---

## 2026-11-20 13:02 KST — 사용자 결정 기록 + 사전 고정 (학습 없음): (1) relative position bias 끔을 기본값으로 바꿈(실행 스크립트 3개; 명령줄 점검 33/33). (2) 저장된 model의 token 순서를 row마다 무작위로 섞어 test 하는 평가를 ETT(72 run)와 MIT-BIH(18 run)에 한다(사용자 요청 11-20). smoke 4/4 점검 통과

**직전 commit:** `022f66941` (positional encoding 끔 결과, tag `exp/nsmt-flif-neo-20261119-nope`). branch `exp/nsmt-flif-neo`.

**사용자 메시지 (11-20, 원문 중 해당 부분):**
1. "Positional encoding을 OFF하는 것을 default로 하자."
2. "순서 섞는 실험을 ETT예측에 대해서 해야하는 것 아니야? - 순열로 섞는게 아니라 "무작위로" 섞는 실험으로 해줘."

### (1) 사용자 결정: relative position bias 끔이 기본값

- **바꾼 것:** `forecasting/scripts/run_ett_dual.sh`, `forecasting/scripts/run_ett_mixer.sh`, `classification/scripts/run_mitbih4.sh`.
  - env `PE`의 기본값이 0이다. 안 주면 `--ssa_pe 0`이 붙고 run 폴더에 `_nope`가 붙는다.
  - `PE=1`이면 bias를 켠다. 명령줄은 11-20 이전의 기본 명령줄과 같다(`--ssa_pe`를 붙이지 않음).
  - 0과 1이 아닌 값은 python을 부르기 전에 rc 1로 멈춘다.
  - RESULT 줄에 항상 `pe=0` 또는 `pe=1`이 붙는다(이전에는 PE를 줄 때만).
- **안 바꾼 것:**
  - python 쪽 기본값(`config.py`의 `--ssa_pe` 기본 1)은 그대로다. 저장된 run 설정으로 model을 다시 만드는 점검 script들이 이 기본값에 기대므로 건드리지 않는다. 실행 스크립트를 거치지 않고 직접 python을 부르면 bias가 켜진다.
  - CinC 실행 스크립트(`run_rhythm*.sh`)는 그대로다. CinC는 주 결과가 아니고, 그 스크립트들에는 `spk_ssa_nope` 조건만 따로 있다.
  - 이미 있는 run과 기록은 그대로다. 11-19 이전 결과는 모두 bias 켬 조건의 결과다.
- **앞으로의 비교 기준:** 같은 학습 설정이면 bias 끈 suite(`flif-v1-ett-nope`, `flif-v1-mitbih-nope`; sha `96fb4dc2a`)가 기준 run이다. 그 비교 결과(기준 − Spikformer(DE): ETT −0.07 / +0.02 %, MIT-BIH +0.24 / +0.14 %p, 차이 없음)가 출발점이다.
- **점검 (가짜 python으로 명령줄 비교, scratchpad `pedef/harness.sh`):** 고치기 전 사본과 고친 뒤를 10가지 경우로 비교했다(ETT dual 3, mixer 4(LR / DROP / WD를 준 경우 포함), MIT-BIH 3).
  - 고친 뒤 PE 안 줌 = 고치기 전 `PE=0`: 10/10 같다.
  - 고친 뒤 `PE=1` = 고치기 전 PE 안 줌: 10/10 같고, `--ssa_pe`가 붙지 않는다.
  - `PE=2`: 10/10이 rc 1로 멈추고 python을 부르지 않는다.
  - RESULT echo 줄: 세 스크립트 모두 항상 `pe=$PE`(3/3).
  - 모두 33/33 통과. 처음 돌렸을 때 2개가 실패했는데, 내 시험 목록이 `spkall_lif`를 dual 스크립트로 불렀기 때문이다(이 조건은 mixer 스크립트에 있음). 목록을 고친 뒤 통과했다. 스크립트 문제는 아니었다.

### (2) 사전 고정: 무작위 token 순서 평가

**질문:**
1. ETT에서 기준 model의 body(attention + Neocortex)는 token 순서를 쓰는가. bias를 끈 model이 주 대상이다(새 기본값).
2. 그중 얼마가 Neocortex를 거치는가.
3. 어제 MIT-BIH 측정(고정된 순열 하나)이 무작위 순서에서도 같은가.

**대상 (학습 없음):**
- 저장된 run: bias 켬 `flif-v1-ett-sde` / `flif-v1-mitbih-sde`(sha `11c83b385`), bias 끔 `flif-v1-ett-nope` / `flif-v1-mitbih-nope`(sha `96fb4dc2a`).
- model: Spikformer(DE) `spkall_lif`, 기준 `nsmt4q_pop_lif_msn_sde` / `nsmt4q_pop_flif_msn_sde`.
- ETT 4칸 × seed 3 × 3 model × 2(켬 / 끔) = 72 run, MIT-BIH seed 3 × 3 × 2 = 18 run.
- weight는 test에 쓴 것이다: ETT `checkpoint.pth`(best validation), MIT-BIH `best+model.pt`(마지막 epoch).

**"무작위로" 섞는 방법:**
- 어제는 순열 하나(`default_rng(0).permutation(N)`)를 모든 sample에 똑같이 썼다.
- 이번에는 batch의 row마다 새 순서를 뽑는다. ETT는 한 window의 한 channel이 row 하나다(B × 7 row; 7개 변수는 원래 따로 처리됨). MIT-BIH는 beat 하나가 row 하나다.
- 순서는 `torch.argsort(torch.rand(row 수, N))`로 뽑는다. 반복 r(0–4, R = 5)마다 CPU generator seed 1000 + r을 쓴다.
- test loader는 섞지 않으므로, 같은 반복에서는 모든 변형과 모든 model이 같은 순서들을 받는다.

**변형:**
- **정상:** 원래 순서. 기록된 test 값을 재현해야 진행한다(ETT MSE와 MAE 차이 ≤ 2e-6, MIT-BIH macro-F1 ≤ 1e-6).
- **body:** Hippocampus 입력 [T_h, B', N, P]와 Neocortex 입력 [N, B', 1, P]의 token을 같은 무작위 순서로 섞는다. Hippocampus 출력 [T_h, B', N, D]는 head에 들어가기 전에 원래 자리로 되돌린다. head는 token을 제자리에서 읽으므로, 이 변형은 body가 순서를 쓰는 정도만 잰다.
- **neo (기준 model만):** model에 있던 Neocortex 순서 대조(`neo_shuffle`)에 이 무작위 순서를 넣는다. Neocortex만 섞인 순서로 읽고 출력은 원래 자리로 돌아간다. Hippocampus는 원래 순서다.
- **all (참고):** body와 같지만 되돌리지 않는다. ETT는 flat head가 token을 엉뚱한 자리에서 읽게 된다. MIT-BIH는 head가 token 평균을 읽으므로 body와 같아야 한다.

**점검 (fail-closed, 하나라도 실패하면 멈춤):**
- 정상 순서가 기록을 재현한다.
- 켬 / 끔이 run과 맞다(끔: RESULT `pe=0`, 폴더 `_nope`, 설정 `ssa_pe 0`; 켬: 셋 다 없음).
- bias 없는 Spikformer(DE)는 body에서 순서를 못 본다. ETT는 반복마다 |MSE 비 − 1| ≤ 1e-4, MIT-BIH는 예측이 모두 같다.
- bias 없는 기준 model은 body = neo다(남은 순서 통로가 Neocortex뿐이므로). ETT |MSE 비 − 1| ≤ 1e-4, MIT-BIH 예측 99.99 % 이상 같음.
- MIT-BIH all = body(예측 99.99 % 이상 같음).
- 변형 뒤에 정상 값이 그대로 돌아온다. 모든 값이 유한하다. 줄이 빠지거나 겹치지 않는다(ETT 72, MIT-BIH 18, 반복 5).
- 허용 오차를 두는 이유: token 순서가 바뀌면 attention 안의 덧셈 순서가 바뀌어 float 반올림이 달라질 수 있다.

**smoke (R = 1, bias 끔 seed 42; 점검과 시간만 출력, 값은 보지 않음):** ETT ETTh2 H96 기준 pop LIF 12.7 s, Spikformer(DE) 4.0 s; MIT-BIH 기준 pop LIF 19.6 s, Spikformer(DE) 8.7 s. 4/4 점검 통과.

**보고 (서술; 성능 판정이 아님):**
- ETT: r = 섞은 test MSE / 정상 test MSE − 1(%). run마다 R번 평균, model × bias마다 12 run의 평균, 최솟값–최댓값, r > 0인 run 수. 칸별 표도 낸다.
- MIT-BIH: 하락 = 섞은 macro-F1 − 정상(%p), seed별, 그리고 예측이 바뀐 beat 비율.

**읽는 법 (미리 정함):**
- "body가 순서를 쓴다" = body r의 평균 ≥ +0.5 %이고 12 run 중 10개 이상에서 r > 0. 아니면 "거의 안 쓴다".
- 섞었을 때의 손해는 model이 순서에 **기대는 정도**다. 순서가 주는 **이득**이 아니다. 이득은 다시 학습해서 비교한 값(11-19 N2: 차이 없음)이 말한다.
- ETT에서 기준 model이 순서를 많이 쓰는데도 N2가 "차이 없음"이면: ETT에서는 flat head가 위치를 이미 알려 주므로, Neocortex의 순서 정보가 다른 model이 head에서 얻는 것을 대신할 뿐이라는 해석이 가능하다(추론).

**사전 예상:**
- ETT body, bias 끔: Spikformer(DE) 0(점검). 기준 model은 평균 +0.3 ~ +2 %, 12 run 중 9개 이상에서 r > 0. 근거: spikingjelly 기준에서 시험 때 Neocortex를 0으로 만들어도 MSE가 −0.07 / +0.84 %만 변했다(11-19 (가) 항목의 진단, aux 끔). 다만 무작위 순서는 0보다 더 헷갈리는 입력이라 손해가 더 클 수 있다.
- ETT body, bias 켬: Spikformer(DE)는 |r| < 0.5 %(학습된 bias가 평균 |b| 0.015–0.018로 작음). 기준 model은 끈 쪽과 비슷하거나 조금 작다.
- ETT neo, bias 켬: body보다 작다.
- ETT all: 모든 model이 +20 % 이상(head가 위치를 읽음).
- MIT-BIH: 어제 고정 순열 결과와 같은 모양. bias 끔 Spikformer(DE) 0, 기준 model −5 ~ −10 %p. bias 켬은 모든 model이 −12 ~ −22 %p. bias 켬 기준의 neo는 −2 ~ −6 %p.

**실행:** classification 폴더에서 GPU마다 process 하나.
- ETT: `CUDA_VISIBLE_DEVICES=g python order_eval_rand.py --task ett --shard g/4` (g = 0–3).
- MIT-BIH: `CUDA_VISIBLE_DEVICES=0 python order_eval_rand.py --task mb --shard 0/1`.
- 다 끝나면 `python order_eval_rand.py --summarize` → `results/flif-v1-order-rand.{json,md}`, 결과 기록, tag `exp/nsmt-flif-neo-20261120-orderrand`, push.
- 환경: `/home/yschoi/.conda/envs/snn_recall/bin/python`, `LD_LIBRARY_PATH=/home/yschoi/.conda/envs/snn_recall/lib`. 다른 대화(`wt-flif-pop-v3`)의 작업이 같은 GPU에서 돌고 있다(건드리지 않음).

**새 파일:** `classification/order_eval_rand.py`.

**한계 (미리 적음):** 학습 없이 저장된 model을 잰다. seed 3개, 반복 5회다. ETT는 입력 96, 4칸만 본다. "기대는 정도"는 이득과 다르다.

**commit:** 이 항목, 실행 스크립트 3개, `order_eval_rand.py`를 commit 하고 `exp/nsmt-flif-neo`만 push 한 뒤 평가를 시작한다.

---

## 2026-11-20 13:42 KST — 결과: 무작위 token 순서 평가 (저장된 model 90개, 학습 없음; 사전 고정 `cd1c17c45`) — **ETT에서 body가 token 순서를 쓰는 정도는 작다.** bias 끈 기준 model은 body를 섞어도 test MSE가 +0.30 %(pop LIF, 12 run 중 8개 나빠짐; 판정 "거의 안 쓴다") / +0.91 %(pop f-LIF, 10/12; 판정 "순서를 쓴다")만 나빠진다. bias 없는 Spikformer(DE)는 정확히 0이다. 반면 head까지 섞으면(all) 모든 model이 +21 % 나빠진다. ETT의 순서 정보는 거의 전부 예측 head가 token 자리를 읽는 데서 온다. MIT-BIH에서는 bias 끈 기준 model이 −12.94 / −7.38 %p로 순서에 크게 기대지만, 순서를 못 보는 Spikformer(DE)도 91.27 %다. 기대는 정도와 이득은 다르다는 것이 bias 켠 Spikformer(DE)에서 가장 뚜렷하다(섞으면 −26.54 %p인데, bias를 빼고 다시 학습하면 −0.67 %p뿐)

**branch / 기준:** `exp/nsmt-flif-neo`, 사전 고정 commit `cd1c17c45`(2026-11-20 13:02 항목). 평가한 run의 sha는 `11c83b385`(bias 켬)와 `96fb4dc2a`(bias 끔)다.

**사용자 요청 (11-20, 원문):** "순서 섞는 실험을 ETT예측에 대해서 해야하는 것 아니야? - 순열로 섞는게 아니라 "무작위로" 섞는 실험으로 해줘."

**실행:** classification 폴더에서 13:02 시작, 13:42 다섯 process 모두 "all checks passed".
- ETT: `CUDA_VISIBLE_DEVICES=g python order_eval_rand.py --task ett --shard g/4` (g = 0–3), 각 18 run.
- MIT-BIH: `CUDA_VISIBLE_DEVICES=0 python order_eval_rand.py --task mb --shard 0/1`, 18 run.
- 이어서 `python order_eval_rand.py --summarize` → "all checks passed".
- model 하나에 ETT 14–531 s, MIT-BIH 41–122 s. 다른 대화의 작업이 같은 GPU를 함께 썼다.
- 환경: `/home/yschoi/.conda/envs/snn_recall/bin/python`, `LD_LIBRARY_PATH=/home/yschoi/.conda/envs/snn_recall/lib`.

**점검 (모두 통과):**
- 정상 순서가 90/90 run에서 기록된 test 값을 재현했다(ETT MSE와 MAE ≤ 2e-6, MIT-BIH macro-F1 ≤ 1e-6).
- 켬 / 끔이 run과 맞다(RESULT `pe`, 폴더 `_nope`, 설정 `ssa_pe`).
- bias 없는 Spikformer(DE)는 body에서 순서를 못 본다: ETT 12 run × 5 반복 모두 |MSE 비 − 1| ≤ 1e-4(표에서 +0.00), MIT-BIH 예측이 모두 같다.
- bias 없는 기준 model은 body = neo다(ETT ≤ 1e-4, MIT-BIH 예측 99.99 % 이상 같음; 표의 두 열이 같은 값).
- MIT-BIH all = body(예측 99.99 % 이상 같음). 변형 뒤 정상 값 복귀, 유한값, 줄 수(ETT 72, MIT-BIH 18, 반복 5).

### 결과: ETT (r = 섞은 test MSE / 정상 test MSE − 1, %; run마다 5번 평균, 12 run = 4칸 × seed 3)

| model | bias | 정상 MSE (12 run 평균) | body r % (최소 .. 최대) | 나빠진 run | neo r % (최소 .. 최대) | all r % | 반복 간 표준편차 최대 |
|---|---|---|---|---|---|---|---|
| Spikformer(DE) | 끔 | 0.3219 | +0.00 (+0.00 .. +0.00) | 0/12 | — | +21.7 | 0.00 |
| Spikformer(DE) | 켬 | 0.3244 | +0.39 (−0.25 .. +1.54) | 7/12 | — | +21.2 | 0.05 |
| 기준 pop LIF | 끔 | 0.3215 | +0.30 (−1.84 .. +2.10) | 8/12 | +0.30 (−1.84 .. +2.10) | +21.0 | 0.05 |
| 기준 pop LIF | 켬 | 0.3217 | +0.86 (−1.92 .. +6.61) | 7/12 | +0.62 (−1.92 .. +4.95) | +21.0 | 0.05 |
| 기준 pop f-LIF | 끔 | 0.3218 | +0.91 (−0.46 .. +2.95) | 10/12 | +0.91 (−0.46 .. +2.95) | +21.1 | 0.06 |
| 기준 pop f-LIF | 켬 | 0.3220 | +1.13 (−0.37 .. +3.60) | 11/12 | +1.01 (−0.36 .. +3.57) | +21.3 | 0.08 |

**칸별 body r % (seed 3개 평균; 괄호는 seed 42 / 7 / 2026):**

| model | bias | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 |
|---|---|---|---|---|---|
| Spikformer(DE) | 끔 | 0.00 | 0.00 | 0.00 | 0.00 |
| Spikformer(DE) | 켬 | −0.13 (−0.25 / −0.10 / −0.03) | +0.19 (+0.49 / +0.08 / −0.00) | +1.32 (+1.37 / +1.54 / +1.06) | +0.18 (−0.05 / +0.12 / +0.48) |
| 기준 pop LIF | 끔 | −0.41 (+0.78 / −1.84 / −0.16) | −0.18 (−0.79 / +0.48 / −0.25) | +1.44 (+2.10 / +1.19 / +1.02) | +0.34 (+0.17 / +0.63 / +0.21) |
| 기준 pop LIF | 켬 | −1.34 (−1.12 / −1.92 / −0.98) | +0.06 (−0.76 / +1.27 / −0.33) | +4.16 (+6.61 / +3.34 / +2.52) | +0.58 (+0.20 / +1.10 / +0.45) |
| 기준 pop f-LIF | 끔 | +1.22 (+2.11 / +2.00 / −0.46) | +0.98 (−0.17 / +2.95 / +0.16) | +1.03 (+0.01 / +0.75 / +2.32) | +0.43 (+0.28 / +0.51 / +0.49) |
| 기준 pop f-LIF | 켬 | +1.54 (+1.54 / +1.89 / +1.19) | +1.70 (+0.78 / +3.60 / +0.74) | +0.80 (+1.11 / −0.37 / +1.67) | +0.47 (+0.15 / +0.56 / +0.72) |

### 결과: MIT-BIH (macro-F1 %; 하락 = 섞은 값 − 정상, %p, seed마다 5번 평균; 바뀐 % = 예측이 바뀐 beat 비율)

| model | bias | 정상 | body 하락 %p (seed 42 / 7 / 2026) | 평균 | 바뀐 % | neo 하락 %p (seed별) | 평균 | 바뀐 % |
|---|---|---|---|---|---|---|---|---|
| Spikformer(DE) | 끔 | 91.27 | 0 / 0 / 0 | 0.00 | 0.00 | — | — | — |
| Spikformer(DE) | 켬 | 91.94 | −26.94 / −25.03 / −27.66 | −26.54 | 15.07 | — | — | — |
| 기준 pop LIF | 끔 | 91.51 | −10.63 / −16.36 / −11.82 | −12.94 | 5.62 | 같음 | −12.94 | 5.62 |
| 기준 pop LIF | 켬 | 91.90 | −24.11 / −33.51 / −26.30 | −27.97 | 15.91 | −3.25 / −2.59 / −6.77 | −4.20 | 2.13 |
| 기준 pop f-LIF | 끔 | 91.41 | −6.91 / −10.30 / −4.93 | −7.38 | 2.95 | 같음 | −7.38 | 2.95 |
| 기준 pop f-LIF | 켬 | 92.01 | −23.81 / −21.18 / −21.72 | −22.23 | 10.48 | −2.52 / −2.78 / −6.60 | −3.97 | 1.49 |

- 어제의 고정 순열 하나와 비교하면, row마다 무작위로 섞을 때 하락이 더 크다. 예: bias 켬 Spikformer(DE) −19.91 → −26.54 %p, bias 끔 기준 −8.54 / −6.09 → −12.94 / −7.38 %p. 어제의 순열 하나는 평균보다 덜 해로운 순서였다.

### 사전에 정한 읽는 법에 대 보면

- **ETT, bias 끔(새 기본값):** 기준 pop LIF는 "거의 안 쓴다"(평균 +0.30 % < +0.5 %, 8/12 < 10/12). 기준 pop f-LIF는 "순서를 쓴다"(+0.91 %, 10/12). 두 neuron 모두 손해 크기는 1 % 안쪽이다.
- **ETT의 순서 정보는 head가 준다.** head까지 섞으면(all) bias 없는 Spikformer(DE)를 포함해 모든 model이 +21.0 ~ +21.7 % 나빠진다. body만 섞을 때(최대 +0.91 %)와 비교하면 순서 정보 대부분이 head 쪽에 있다.
- 이것은 11-19 N2(bias 끔 기준 − Spikformer(DE) "차이 없음")와 맞는다. ETT에서는 모든 model이 head에서 위치를 얻으므로, Neocortex의 순서 처리가 더해 줄 몫이 작다(추론).
- **MIT-BIH:** bias 끈 기준 model은 순서에 크게 기댄다(−12.94 / −7.38 %p). 그런데도 다시 학습한 비교는 차이 없음이다(11-19 N2 +0.24 / +0.14 %p). 섞었을 때의 손해(기대는 정도)와 다시 학습했을 때의 차이(이득)가 다르다는 것이 bias 켠 Spikformer(DE)에서 가장 크게 보인다: 섞으면 −26.54 %p, bias를 빼고 다시 학습하면 −0.67 %p.

### 사전 예상과 맞춰 보기

| 예상 | 결과 | 맞음 |
|---|---|---|
| ETT body, bias 끔: Spikformer(DE) 0 | 0(12 run × 5 반복) | 맞음 |
| ETT body, bias 끔 기준: +0.3 ~ +2 %, 9/12 이상 나빠짐 | pop LIF +0.30 %, 8/12; pop f-LIF +0.91 %, 10/12 | pop LIF는 크기는 맞고 개수는 틀림 |
| ETT body, bias 켬 Spikformer(DE): \|r\| < 0.5 % | +0.39 %(ETTm2 H96만 +1.32 %) | 맞음 |
| ETT body, bias 켬 기준: 끈 쪽과 비슷하거나 조금 작음 | +0.86 / +1.13 %로 끈 쪽(+0.30 / +0.91 %)보다 큼 | 틀림 |
| ETT neo, bias 켬: body보다 작음 | +0.62 < +0.86, +1.01 < +1.13 | 맞음 |
| ETT all: 모두 +20 % 이상 | +21.0 ~ +21.7 % | 맞음 |
| MIT-BIH bias 끔: Spikformer(DE) 0, 기준 −5 ~ −10 %p | 0; −12.94(범위 밖) / −7.38 %p | pop LIF 틀림 |
| MIT-BIH bias 켬: 모두 −12 ~ −22 %p | −26.54 / −27.97 / −22.23 %p | 대체로 틀림(더 큼) |
| MIT-BIH bias 켬 neo: −2 ~ −6 %p | −4.20 / −3.97 %p | 맞음 |

### 결론

- ETT에서 기준 model의 body가 순서에 기대는 정도는 1 % 안쪽이다. 이 과제의 순서 정보는 예측 head가 token 자리를 읽는 데서 거의 다 나온다. bias를 끈 Spikformer(DE)도 head 덕분에 순서를 본다.
- 그래서 ETT 점수로 "T = N이 순서 정보를 준다"를 보이기는 어렵다. MIT-BIH는 head가 위치를 모르지만, 과제가 순서를 거의 필요로 하지 않는다(11-19 결과).
- T = N이 순서로 점수를 내는지 보이려면 두 조건이 다 필요하다(추론): (1) head가 위치를 모를 것, (2) 과제가 순서를 실제로 요구할 것. 지금의 ETT와 MIT-BIH 설정은 둘 중 하나씩만 맞는다.

**한계:** 학습 없이 저장된 model을 잰 서술 측정이다. seed 3개, 반복 5회, ETT는 입력 96, 4칸이다. 섞었을 때의 손해는 기대는 정도이지 이득이 아니다. bias 켬 / 끔 run은 sha가 다르다(`11c83b385` / `96fb4dc2a`).

**not run:** 섞은 순서로 다시 학습하기(shuffle-retrain)를 ETT / MIT-BIH에서, 위치를 모르는 head(token 평균)로 ETT 학습, 입력 336 / 720, CinC, 이상 탐지.

**다음:** 사용자 결정을 기다린다. 열린 결정: aux target 변경 전 기억 없는 대조 검증, hyperparameter 점검 범위 1(BN / bias를 weight decay에서 빼기, epoch 안 validation), 결합부 배치 (가) + (나), hyperparameter 범위 2, lr 시험 재개, 이상 탐지, DNN 비교표.

**산출물 (Git):**
- `nsmt_flif_v1/classification/results/flif-v1-order-rand/{ett-shard0of4, ett-shard1of4, ett-shard2of4, ett-shard3of4, mb-shard0of1}.jsonl`
- `nsmt_flif_v1/classification/results/flif-v1-order-rand.{json, md}`
- process 기록(`nsmt_flif_v1/forecasting/results/flif-v1-order-rand-logs/*.log`)은 local에 둔다.

**commit / tag:** 이 항목과 결과 파일을 commit 하고 tag `exp/nsmt-flif-neo-20261120-orderrand`를 붙인다(이 항목은 자기 commit을 tag로 가리킨다).

---

## 2026-11-20 20:58 KST — 사용자 결정 기록 + 사전 고정 + 구현 (학습 전): aux 목표의 기억 필요 검증 (4-1) — "과거 patch를 그려라 / 다음 patch를 그려라"라는 aux 목표가 정말 Neocortex의 기억을 요구하는지, 기억 없는 대조와 비교해 먼저 확인한다. 기억 있는 Neocortex / 기억 없는 Neocortex / 순서를 섞어 읽는 Neocortex × 목표 4개(자기 token, 2칸 전, 4칸 전, 다음) × pop LIF / pop f-LIF × ETTh2 H96 / ETTm2 H96 / MIT-BIH(80/20 validation) = 72 run, seed 42, bias 끔. 기본 경로 동일 16/16 + 12/12, 명령줄 점검 28/28, 단위 점검 40/40, 판정 script 가짜 data 시험 통과, smoke 6/6

**직전 commit:** `d5f7097f9` (무작위 순서 평가 결과, tag `exp/nsmt-flif-neo-20261120-orderrand`). branch `exp/nsmt-flif-neo`.

**사용자 메시지 (11-20, 원문):** "4-1 검증(작음) → 범위 1(이후 모든 비교의 학습 조건을 정함) → 4-2 (가) + (나) 순서로 수행하자. 그런데, 순서를 섞은 실험은 aux loss가 ON이야 OFF야?"

### 사용자 결정

- 순서: (1) 4-1 aux 목표의 기억 필요 검증 → (2) hyperparameter 범위 1(weight decay에서 BN과 bias 빼기, epoch 안에서 validation 여러 번) → (3) 4-2 결합부 배치 (가) + (나).
- 범위 1과 4-2는 각각 앞 단계가 끝난 뒤 따로 사전 고정한다. 이 항목은 (1)만 고정한다.
- 4-1을 통과한 목표로 aux 본 시험을 하는 것은 이 결정에 들어 있지 않다. 통과하더라도 자동으로 돌리지 않고 보고만 한다.

### 질문에 대한 답 (확인한 사실): 순서 섞기 평가의 model은 모두 aux가 꺼져 있었다

- **ETT bias 켬 (`flif-v1-ett-sde`, sha `11c83b385`):** 그 시점의 `train_forecast.py`에는 aux 기능이 없었다(`git show 11c83b385:...train_forecast.py`에 `aux_alpha` 0회). loss는 L1뿐이다.
- **ETT bias 끔 (`flif-v1-ett-nope`, sha `96fb4dc2a`):** 36 run 모두 `logargs.txt`의 `aux_alpha`가 0.0이다.
- **MIT-BIH 기준 model:** 두 suite 모두 RESULT `aux=0`이다(실행 스크립트의 `AUX=0`).
- **MIT-BIH Spikformer(DE):** bias 끔 suite의 RESULT에는 `aux=0.1`이 찍혀 있다. 그러나 저장된 weight에는 `data_block`, `encoding`, `head`만 있고 Neocortex 블록(`time_block`)이 없다. `train.py`는 `hasattr(model, 'time_block')`일 때만 aux를 더하므로 실제 loss는 cross entropy뿐이다.
- 따라서 11-20 순서 평가는 aux 없이 학습한 model에 대한 결과다. aux로 학습한 model에는 옮겨 말할 수 없다.

### 목적

- 지금 aux는 token i의 Neocortex 출력으로 token i 자신을 다시 그리게 한다. 방금 받은 입력이므로 기억 없이 풀린다. 두 번 시험했고(저주파 11-19, 원 시계열 11-19) 이득이 없었다.
- 기억해야 풀리는 목표(과거 patch 회상, 다음 patch 예측)로 바꾸기 전에, 그 목표가 정말 기억을 요구하는지 작은 시험으로 확인한다. 기억 없는 Neocortex도 똑같이 잘 풀면 그 목표는 버린다.

### 설계

**model:** 전부 SpikeDE인 기준 model에 원 patch aux(`_auxf`, keep_ratio 0)를 켠 것.
- 기억 있음: `nsmt4q_pop_<lif|flif>_msn_sde_auxf`.
- 기억 없음: `..._sde_nomem_auxf` = 위 + `--neo_memoryless`. token마다 Neocortex를 따로, 1 step으로 돌린다. token 사이에 상태가 넘어가지 않는다.
- 순서 섞음: `..._sde_nshuf_auxf` = 위 + `--neo_shuffle`. Neocortex가 token을 섞인 순서로 읽고 출력은 원래 자리로 돌아간다. 학습 때는 sample마다 무작위 순서, 평가 때는 고정된 순서 하나(`TokenShuffle`)다. 기억과 발화는 그대로지만, 넘어오는 기억이 "순서대로의 과거"가 아니다.
- 순서 섞음 대조를 넣은 이유: 1 epoch smoke에서 기억 없는 pop LIF Neocortex가 ETT에서 거의 발화하지 않았다(Neocortex 발화율 0.000076, 자기 token 대신 −2 목표의 e = 1.00). 1 step만 도는 neuron은 시간상수 4–32 때문에 문턱에 거의 닿지 못한다. 11-03 CinC에서도 같은 현상을 봤다. 이 상태로 끝까지 가면 "기억이 없어서 못 푼다"와 "발화를 못 해서 못 푼다"를 가릴 수 없다. 그래서 발화는 정상인 두 번째 대조를 넣었다. **이 결정은 smoke(1 epoch, 판정과 무관한 값)를 본 뒤에 내렸다.** 본 run의 값은 아직 아무것도 없다.

**aux 목표 (token i의 Neocortex 출력이 그려야 할 것), 새 옵션 `--aux_shift s`: 목표 = token i − s.**

| 이름 | s | ETT (patch 8, 간격 4) | MIT-BIH (patch 32, 간격 16) | 짝이 없는 출력 |
|---|---|---|---|---|
| 자기 token | 0 | 시점 [4i, 4i+8) | [16i, 16i+32) | 없음 |
| 2칸 전 | 2 | [4i−8, 4i): token i 바로 앞, 겹침 없음 | [16i−32, 16i) | 앞 2개 |
| 4칸 전 | 4 | [4i−16, 4i−8) | [16i−64, 16i−32) | 앞 4개 |
| 다음 | −2 | [4i+8, 4i+16): token i 바로 뒤, 겹침 없음 | [16i+32, 16i+64) | 뒤 2개 |

- 짝이 없는 출력은 loss에서 뺀다. 나머지(α, 목표 = window 정규화된 원 patch, decoder = Linear(D → P) 하나)는 원 시계열 aux와 같다.
- ETT: α = 0.8(ETTh2) / 0.5(ETTm2), r = α × 96 / 720 = 0.107 / 0.067. MIT-BIH: 0.9 CE + 0.1 MSE.

**과제:** ETTh2 H96, ETTm2 H96, MIT-BIH(`VAL=1`: 학습 파일의 80 / 20 validation 분할; 판정은 validation으로만 한다). seed 42. bias 끔(새 기본값).

**run:** 3 Neocortex × 4 목표 × 2 neuron × 3 과제 칸 = 72 run. suite `flif-v1-auxck-<ett|mb>-<s0|s2|s4|sm2>`(목표마다 suite를 나눈다. run 폴더 검색이 섞이지 않게 하기 위함). 대기열 `classification/scripts/make_queue_auxck.sh`(MIT-BIH → ETTm2 → ETTh2), `scripts/gpu_pool2.sh`로 GPU당 2개.

### 측정과 판정 (`classification/aux_check.py`)

**측정 (validation, test에 쓰는 weight: ETT best-validation `checkpoint.pth`, MIT-BIH 마지막 epoch; eval 모드):**
- E = 학습된 aux decoder가 그린 것과 목표의 평균 제곱 오차.
- Z = 목표가 (token 자리, 원소)별 평균에서 벗어나는 정도(분산). "자리마다 평균값을 말하는 것"의 오차다.
- e = E / Z = **목표의 분산 중 설명하지 못하고 남은 비율.** 0이면 완벽, 1이면 자리별 평균을 말하는 것과 같다.

**판정 (task마다, neuron마다; s = 2, 4, −2):**
- 대조 c(기억 없음 / 순서 섞음)마다 g_c(s) = e(c, s) − e(기억 있음, s), d_c(s) = g_c(s) − g_c(0).
  - g_c(0)을 빼는 이유: 대조 model은 자기 token을 그릴 때도 조금 못할 수 있다(발화가 적은 등). 그만큼은 기억과 무관한 손해이므로 뺀다.
- ETT는 두 칸의 평균을 쓰고, d가 두 칸 모두 0보다 커야 한다.
- 대조가 "유효"하려면 자기 token을 그릴 수 있어야 한다: e(c, 0) < 0.90(ETT는 두 칸 모두).
- 판정에 쓰는 대조: 기억 없음이 유효하면 그것. 아니면 순서 섞음이 유효하면 그것. 둘 다 아니면 "판정 불가".
- **"기억이 필요하다"** = d(s) ≥ 0.10이고 e(기억 있음, s) ≤ 0.90. 즉 대조가 목표 분산의 10 % 이상을 더 남기고, 기억 있는 model은 목표 분산의 10 % 이상을 설명한다.
- 목표가 task에서 **통과** = pop LIF와 pop f-LIF 모두 "기억이 필요하다". 통과한 목표 중 두 neuron의 d 평균이 가장 큰 것을 "가장 좋은 목표"로 적는다.
- 두 대조의 d와 판정은 언제나 함께 적는다.

**보고 전용:**
- 데이터 수준 선형 기준(학습된 model 없음): 학습 구간에서 ridge 회귀를 맞추고 validation에서 e를 잰다. (가) token i 하나만 보고 목표를 맞히기, (나) token i, i−1, …, 처음까지 보고 맞히기. (가)는 "기억 없이 선형으로 얻을 수 있는 몫"의 참고값이다. 과거 목표의 (나)는 정답이 입력에 들어 있으므로 0이어야 한다(점검 겸).
- 예측 / 분류 성능(validation, test), Neocortex 발화율, energy. seed 하나라 판정하지 않는다.

### 바꾼 코드 (기본값이면 이전과 같음)

- `classification/config.py`: `--aux_shift`(정수, 기본 0). 0이 아니면 run 폴더 끝에 `_auxs<s>`가 붙는다.
- `classification/load_model.py`: `aux_shift`를 model에 넘긴다.
- `classification/model.py`:
  - `self.aux_shift`. Neocortex가 없는 model(Spikformer식 등)이나 |s| ≥ token 수면 ValueError.
  - `aux_pair(rec_x, org_x)`: token 축(0)에서 s > 0이면 `rec[s:]`와 `org[:-s]`, s < 0이면 `rec[:s]`와 `org[-s:]`를 짝짓는다. 0이면 받은 tensor를 그대로 돌려준다.
  - `_training`(MIT-BIH 학습과 validation loss)에서 모양 확인 뒤 `aux_pair`를 부른다.
- `classification/forecast_wrap.py`: `aux_rec_loss()`(ETT)에서 `aux_pair`를 부른다.
- `forecasting/scripts/run_ett_dual.sh`, `classification/scripts/run_mitbih4.sh`:
  - 조건 `nsmt4q_pop_<lif|flif>_msn_sde_{nomem,nshuf}_auxf`.
  - env `AUXS`(0이 아닌 정수, `_auxf` 조건만): `--aux_shift=<s>`, run 폴더 검색에 `_auxs<s>`, RESULT에 `auxs=`. MIT-BIH는 폴더 tag에 `_s<s>`도 붙는다. 안 주면 명령줄이 같다.
- 새 파일: `classification/aux_check.py`(측정 / 기준 / 요약), `classification/check_auxs.py`(단위 점검), `classification/fw_identity_auxs.py`(aux 경로 동일성), `classification/scripts/make_queue_auxck.sh`.

### 점검 (모두 통과)

- **기본 경로 동일:**
  - 고치기 전에 저장하고 고친 뒤 비교했다. `fw_identity_xnor.py`(ETT 기본 경로 4 run의 초기 weight, 학습 출력, 모든 gradient, 저장 weight의 eval 출력): 16/16 같다.
  - `fw_identity_auxs.py`(aux 켠 경로: ETT 원 시계열 aux pop LIF와 MIT-BIH 원 시계열 aux pop f-LIF의 초기 weight, 학습 출력, aux loss, 모든 gradient, eval 출력): 12/12 같다. 고치기 전에 같은 비교를 두 번 돌려 결정적임을 먼저 확인했다(12/12).
- **명령줄 (가짜 python, scratchpad `auxs/harness.sh`):** 28/28 통과.
  - AUXS 안 줌: 고치기 전과 11/11 같다(ETT 7, MIT-BIH 4; PE=1, VAL=1, LR / WD / DROP을 준 경우 포함).
  - AUXS를 주면 `--aux_shift=<s>`가 `--tag` 앞에 하나 붙고 나머지는 같다(3/3). MIT-BIH는 폴더 tag가 `_s<s>`로 끝난다.
  - AUXS가 0, x, 1.5, +2이거나 `_auxf`가 아닌 조건: python을 부르지 않고 rc 1(6/6).
  - nomem / nshuf 조건 = `_sde_auxf` 명령 + `--neo_memoryless` / `--neo_shuffle` 하나(8/8).
  - 처음 돌렸을 때 1개가 실패했다. MIT-BIH 폴더 tag의 `_s4`를 내 시험 목록이 기대값에 넣지 않았기 때문이다(의도한 동작). 목록을 고친 뒤 통과했다.
- **단위 점검 (`check_auxs.py`): 40/40.**
  - a1: 짝짓기 방향(s = 2, 4, −2, 0).
  - a2: ETT aux loss가 손으로 계산한 값과 비트 단위로 같다(3 Neocortex × 3 s × 2 neuron).
  - a3: MIT-BIH 학습 출력의 짝과 모양 [N − |s|, B, 1, P].
  - a4: 학습된 weight로 eval 모드에서, 기억 있는 Neocortex는 인과적이다. token j의 입력을 바꾸면 j 앞의 출력은 비트 단위로 그대로이고, j 이후가 바뀐다. 기억 없는 Neocortex는 token j의 출력만 바뀐다(ETT, MIT-BIH × 2 neuron). 그래서 "다음 patch" 목표는 미래를 몰래 보고 풀 수 없다.
    - 처음에는 기억 없는 pop LIF(ETT)에서 실패했다. 기억을 쓰도록 학습된 weight를 기억 없이 돌리면 발화율이 약 1e-5라서, 0.5 크기의 변화로는 spike가 하나도 바뀌지 않았다. 변화를 5.0으로 키우니 token j만 바뀌었다. 시험 설정 문제였고 코드 문제는 아니었다.
  - a5: |s| ≥ token 수, Neocortex 없는 Spikformer(DE)에 aux_shift를 주면 ValueError.
- **판정 script (가짜 suite, 답을 심어 둠; scratchpad `auxs/test_auxck.py`):**
  - 12개 판정과 판정 대조가 심어 둔 답과 같다. 두 칸 모두 d > 0 규칙, e ≤ 0.90 규칙, 대조 교체, 판정 불가를 포함한다.
  - 멈춰야 하는 10가지가 모두 멈춘다: 줄 빠짐, SKIP, 중복, 폴더에 `_auxs` 없음, auxs 필드 없음, 대조 종류와 폴더 불일치, bias 켬, sha 둘, MIT-BIH validation 없음, 자기 token suite에 auxs 필드.
- **기준 선형 회귀 조각:** baseline token이 model의 aux 목표와 같다(ETT, MIT-BIH). 서로 독립인 무작위 token에서 알려진 답이 나온다(자기 token e = 0, 2칸 전 현재만 e ≈ 1, history e = 0, 다음 e ≈ 1).
- **smoke (1 epoch, scratchpad):** 6/6 RESULT. ETT 기억 없음 pop LIF s = −2, ETT 기억 있음 pop f-LIF s = 4, ETT 순서 섞음 pop LIF s = 2, MIT-BIH 기억 없음 pop f-LIF s = 2, 기억 있음 pop LIF s = 0, 순서 섞음 pop LIF s = −2.
  - `config.pt`의 aux_shift, neo_memoryless / neo_shuffle, ssa_pe 0, keep_ratio 0, aux 켬이 의도와 같다. `logargs.txt`는 값을 대시로 채워 쓰므로 음수의 부호가 보이지 않는다(−2가 "-----2"). 판정 script는 `config.pt`를 읽는다.
  - `aux_check.py`의 재현 점검을 6 run 모두 통과했다: ETT validation MSE가 기록과 같다(≤ 2e-6), MIT-BIH validation macro-F1이 기록과 같다(≤ 2e-6), aux MSE가 기록된 batch 평균과 1 % 안이다.
  - 실측 시간(1 epoch, 시작과 test 포함): ETTh2 26–33 s, ETTm2 102 s, MIT-BIH(VAL=1) 26–33 s. GPU memory 최대 3.1 GB.

### 사전 예상 (추론)

- 기억 없는 pop LIF는 ETT에서 끝까지 거의 발화하지 않아 "유효하지 않음"일 가능성이 크다. 그러면 순서 섞음 대조가 판정한다.
- ETT: 값이 매끄럽게 이어지는 시계열이라, token i 하나로도 바로 옆 patch를 꽤 맞힌다. 그래서 2칸 전과 다음 목표는 "기억 불필요"일 것이다. 4칸 전은 d ≥ 0.10일 수 있다.
- MIT-BIH: beat 모양은 위치에 따라 크게 다른데(R파가 가운데), 기억 없는 model은 자기 위치를 모른다. 그래서 과거 목표 둘은 "기억이 필요하다"일 것이다. 다음 목표는 확신이 없다.

### 한계

- seed 하나, ETT는 입력 96과 H96 두 칸이다. 두 neuron과 ETT 두 칸이 서로의 재현 역할을 한다.
- 이것은 목표가 기억을 **요구하는지**를 보는 시험이다. 그 목표로 학습하면 예측이나 분류가 **좋아지는지**는 말하지 않는다. 그것은 본 시험이 말한다.
- 순서 섞음 대조는 기억이 남아 있으므로, 순서와 무관한 window 요약(예: 평균 수준)은 여전히 쓸 수 있다. 이 대조로 "필요"가 나오면, 정확히는 "**순서대로의** 과거가 필요하다"는 뜻이다.
- d ≥ 0.10과 e ≤ 0.90은 미리 정한 기준이다. seed 사이의 흔들림은 아직 재지 않았다.

### not run

- aux 본 시험(통과한 목표로 aux를 바꿔 seed 3개로 성능 비교): 사용자 결정 없이 돌리지 않는다.
- H720, 입력 336 / 720, CinC.
- 범위 1과 4-2: 이 시험이 끝나고 보고한 뒤 각각 사전 고정한다.

### Git

- 이 항목, 코드, 점검 script를 하나의 commit으로 묶고 push 한 뒤 대기열을 시작한다. 결과는 새 항목으로 덧붙이고 tag `exp/nsmt-flif-neo-20261120-auxck`를 단다.

---

## 2026-11-20 23:18 KST — 결과: aux 목표의 기억 필요 검증 (4-1; 72 run, 사전 고정 `aa1e6649b`) — **과거 patch 목표(2칸 전, 4칸 전)는 두 과제와 두 neuron 모두에서 기억이 필요하다. 다음 patch 목표는 사전 규칙으로는 ETT에서 통과했지만, 그 판정은 보정항 하나에 기대고 있어 믿기 어렵다.** 사전 규칙의 결과: ETT 통과 = 2칸 전, 4칸 전, 다음 patch. MIT-BIH 통과 = 2칸 전, 4칸 전. 가장 좋은 목표는 두 과제 모두 4칸 전이다. 사전 예상 넷 중 둘이 틀렸다. 기억 없는 pop LIF가 판정에 못 쓰일 것이라 했지만 쓸 수 있었다. ETT 2칸 전 목표에는 기억이 필요 없을 것이라 했지만 필요했다. 뜻밖의 사실: 기억 없는 Neocortex가 자기 token을 기억 있는 Neocortex보다 6칸 모두에서 더 잘 그린다. 이 때문에 사전 규칙의 보정항이 음수가 되어 d를 키웠다. aux 본 시험은 돌리지 않는다(사용자 결정 필요)

**branch / 기준:** `exp/nsmt-flif-neo`, 사전 고정 commit `aa1e6649b`(2026-11-20 20:58 항목). 72 RESULT 모두 sha `aa1e6649b`다.

**실행:**
- tmux `flif_auxck`, `bash scripts/gpu_pool2.sh nsmt_flif_v1/classification/scripts/queues/auxck-20261120.txt 0,1,2,3,0,1,2,3`(GPU당 2개).
- 21:00:28 시작, 23:08 "[pool] all workers finished". RESULT 72, SKIP 0.
- run 시간: ETTh2 183–322 s, ETTm2 721–3077 s, MIT-BIH 526–941 s.
- pool 기록(`classification/log/flif-v1-auxck-pool.log`, 234행)을 suite 8개의 `pool_runs.txt`로 복사했다.
- 후처리(classification 폴더): `python aux_check.py --measure`(5분 18초) → `--baselines` → `--summarize`. 세 단계 모두 rc 0이고 "all checks passed"다.

**점검 (모두 통과, `aux_check.py` 안의 fail-closed 검사):**
- 72 RESULT, SKIP 0, 키 중복 없음, sha 하나, pe=0, `_nope` 폴더.
- auxs 필드, `_auxs<s>` 폴더 끝, `config.pt`의 aux_shift가 서로 같다. `_nomem` / `_nshuf`가 neo_memoryless / neo_shuffle과 같다. ssa_pe 0, keep_ratio 0, aux 켬, weight strict load.
- ETT: validation MSE를 다시 재면 기록된 best-epoch val_mse와 2e-6 안에서 같다(48 run).
- MIT-BIH: validation macro-F1이 기록된 마지막 epoch val_f1과 2e-6 안에서 같다. aux MSE는 기록된 batch 평균과 1 % 안이다(24 run).
- 모든 값이 유한하고 Z > 0이다. 선형 기준의 token이 model의 aux 목표와 같다.

### 결과: e = 목표의 분산 중 설명하지 못하고 남은 비율 (validation; 0 = 완벽, 1 = 자리별 평균과 같음)

| 칸 | neuron | 목표 | 기억 있음 | 기억 없음 | 순서 섞음 |
|---|---|---|---|---|---|
| ETTh2 | pop LIF | 자기 token (s = 0) | 0.5640 | 0.4737 | 0.6376 |
| ETTh2 | pop LIF | 2칸 전 (s = 2) | 0.7456 | 0.9824 | 0.9288 |
| ETTh2 | pop LIF | 4칸 전 (s = 4) | 0.8579 | 0.9999 | 0.9691 |
| ETTh2 | pop LIF | 다음 (s = −2) | 0.8526 | 0.9839 | 0.9262 |
| ETTh2 | pop f-LIF | 자기 token | 0.4079 | 0.1354 | 0.3201 |
| ETTh2 | pop f-LIF | 2칸 전 | 0.6946 | 0.8421 | 0.8402 |
| ETTh2 | pop f-LIF | 4칸 전 | 0.9090 | 0.9778 | 0.9442 |
| ETTh2 | pop f-LIF | 다음 | 0.8258 | 0.8387 | 0.8431 |
| ETTm2 | pop LIF | 자기 token | 0.2422 | 0.0501 | 0.4136 |
| ETTm2 | pop LIF | 2칸 전 | 0.3896 | 0.6473 | 0.7753 |
| ETTm2 | pop LIF | 4칸 전 | 0.4213 | 0.8897 | 0.9439 |
| ETTm2 | pop LIF | 다음 | 0.5829 | 0.6422 | 0.7778 |
| ETTm2 | pop f-LIF | 자기 token | 0.1234 | 0.0509 | 0.1233 |
| ETTm2 | pop f-LIF | 2칸 전 | 0.3933 | 0.6449 | 0.6438 |
| ETTm2 | pop f-LIF | 4칸 전 | 0.4585 | 0.8814 | 0.8709 |
| ETTm2 | pop f-LIF | 다음 | 0.5706 | 0.6354 | 0.6483 |
| MIT-BIH | pop LIF | 자기 token | 0.3155 | 0.0770 | 0.6294 |
| MIT-BIH | pop LIF | 2칸 전 | 0.3747 | 0.6139 | 0.7397 |
| MIT-BIH | pop LIF | 4칸 전 | 0.3595 | 0.8306 | 0.7288 |
| MIT-BIH | pop LIF | 다음 | 0.6288 | 0.5036 | 0.9067 |
| MIT-BIH | pop f-LIF | 자기 token | 0.1765 | 0.0721 | 0.2029 |
| MIT-BIH | pop f-LIF | 2칸 전 | 0.3352 | 0.6009 | 0.6894 |
| MIT-BIH | pop f-LIF | 4칸 전 | 0.3732 | 0.8208 | 0.7327 |
| MIT-BIH | pop f-LIF | 다음 | 0.5472 | 0.4888 | 0.5985 |

### 사전 규칙의 판정 (`results/flif-v1-auxck.md`)

- 판정에 쓴 대조: 4칸(과제 × neuron) 모두 **기억 없음**이다. 자기 token e의 최댓값이 pop LIF 0.4737 / 0.0770, pop f-LIF 0.1354 / 0.0721(ETT / MIT-BIH)로 모두 0.90보다 작다. 순서 섞음 대조는 판정에 쓰이지 않았고 보고만 한다.
- d = g(s) − g(0), g = e(대조) − e(기억 있음). ETT는 두 칸 평균이고 괄호는 ETTh2 / ETTm2다.

| 과제 | neuron | 목표 | e 기억 있음 | d, 기억 없음 | 판정 | (보고) d, 순서 섞음 |
|---|---|---|---|---|---|---|
| ETT | pop LIF | 2칸 전 | 0.5676 | +0.389 (+0.327 / +0.450) | 기억 필요 | +0.162 |
| ETT | pop LIF | 4칸 전 | 0.6396 | +0.446 (+0.232 / +0.661) | 기억 필요 | +0.194 |
| ETT | pop LIF | 다음 | 0.7177 | +0.237 (+0.222 / +0.251) | 기억 필요 | +0.012 |
| ETT | pop f-LIF | 2칸 전 | 0.5439 | +0.372 (+0.420 / +0.324) | 기억 필요 | +0.242 |
| ETT | pop f-LIF | 4칸 전 | 0.6837 | +0.419 (+0.342 / +0.495) | 기억 필요 | +0.268 |
| ETT | pop f-LIF | 다음 | 0.6982 | +0.211 (+0.285 / +0.137) | 기억 필요 | +0.092 |
| MIT-BIH | pop LIF | 2칸 전 | 0.3747 | +0.478 | 기억 필요 | +0.051 |
| MIT-BIH | pop LIF | 4칸 전 | 0.3595 | +0.710 | 기억 필요 | +0.056 |
| MIT-BIH | pop LIF | 다음 | 0.6288 | +0.113 | 기억 필요 | −0.036 |
| MIT-BIH | pop f-LIF | 2칸 전 | 0.3352 | +0.370 | 기억 필요 | +0.328 |
| MIT-BIH | pop f-LIF | 4칸 전 | 0.3732 | +0.552 | 기억 필요 | +0.333 |
| MIT-BIH | pop f-LIF | 다음 | 0.5472 | +0.046 | 기억 불필요 | +0.025 |

- **통과한 목표(두 neuron 모두 "기억 필요"):** ETT는 2칸 전, 4칸 전, 다음이다. MIT-BIH는 2칸 전, 4칸 전이다.
- **가장 좋은 목표(두 neuron d 평균 최대):** 두 과제 모두 4칸 전이다.

### 사후 점검 (사전 고정 아님; `classification/aux_check_posthoc.py` → `results/flif-v1-auxck-posthoc.md`)

**왜 했나:** 사전 규칙은 g(0)을 "대조가 자기 token을 그릴 때 원래 못하는 만큼"으로 보고 뺐다. g(0) ≥ 0을 가정한 것이다. 그런데 실제로는 6칸 모두에서 g(0)이 음수였다. 기억 없는 Neocortex가 자기 token을 더 잘 그린다(e 0.47 대 0.56, 0.05 대 0.24, 0.08 대 0.32; pop f-LIF 0.14 대 0.41, 0.05 대 0.12, 0.07 대 0.18). 그래서 g(0)을 빼면 d가 커진다. 기억 있는 model이 자기 token을 덜 잘 그리는 만큼이 "기억이 필요하다"는 쪽으로 더해진 것이다. 이 결과를 보고 판정이 무엇에 기대는지 따로 쟀다. **사전 판정은 바꾸지 않는다.**

| 과제 | neuron | 목표 | 보정 없는 차이 (기억 없음 − 기억 있음) | g(0) | 기억 있음이 "token i 하나만 보는 선형 회귀"보다 나은 정도 | 기억 없음 − 그 선형 회귀 |
|---|---|---|---|---|---|---|
| ETT | pop LIF | 2칸 전 | +0.237 / +0.258 → +0.247 | −0.141 | +0.093 / +0.285 → +0.189 | +0.058 |
| ETT | pop LIF | 4칸 전 | +0.142 / +0.468 → +0.305 | −0.141 | +0.096 / +0.508 → +0.302 | +0.003 |
| ETT | pop LIF | 다음 | +0.131 / +0.059 → **+0.095** | −0.141 | −0.016 / +0.089 → +0.037 | +0.059 |
| ETT | pop f-LIF | 2칸 전 | +0.148 / +0.252 → +0.200 | −0.173 | +0.144 / +0.281 → +0.213 | −0.013 |
| ETT | pop f-LIF | 4칸 전 | +0.069 / +0.423 → +0.246 | −0.173 | +0.045 / +0.471 → +0.258 | −0.012 |
| ETT | pop f-LIF | 다음 | +0.013 / +0.065 → **+0.039** | −0.173 | +0.011 / +0.102 → +0.056 | −0.017 |
| MIT-BIH | pop LIF | 2칸 전 | +0.239 | −0.239 | +0.347 | −0.107 |
| MIT-BIH | pop LIF | 4칸 전 | +0.471 | −0.239 | +0.592 | −0.121 |
| MIT-BIH | pop LIF | 다음 | **−0.125** | −0.239 | +0.068 | −0.193 |
| MIT-BIH | pop f-LIF | 2칸 전 | +0.266 | −0.104 | +0.386 | −0.120 |
| MIT-BIH | pop f-LIF | 4칸 전 | +0.448 | −0.104 | +0.578 | −0.131 |
| MIT-BIH | pop f-LIF | 다음 | **−0.058** | −0.104 | +0.149 | −0.208 |

**읽은 것:**
- **과거 목표(2칸 전, 4칸 전):** 보정 없이도 차이가 과제 평균 +0.20 ~ +0.47이다. 기억 있는 model은 token i 하나만 보는 선형 회귀보다 0.19 ~ 0.59 낫다. 기억 없는 model은 그 선형 회귀와 비슷하거나(ETT, −0.01 ~ +0.06) 낫다(MIT-BIH). 순서 섞음 대조와의 보정 없는 차이도 +0.20 ~ +0.37이다. 어느 방식으로 읽어도 기억이 필요하다.
  - 가장 약한 곳은 ETTh2 4칸 전이다. 기억 있는 model도 e 0.86 / 0.91로 거의 못 그린다. 보정 없는 차이는 +0.14 / +0.07이다.
- **다음 patch 목표:** 보정 없는 차이는 ETT +0.095 / +0.039로 문턱 0.10보다 작다. MIT-BIH에서는 음수다. **기억 없는 model이 다음 patch를 기억 있는 model보다 더 잘 맞힌다**(e 0.50 대 0.63, 0.49 대 0.55). 사전 규칙의 "기억 필요"(ETT 두 neuron, MIT-BIH pop LIF)는 음수 g(0)이 만든 것이다. 순서 섞음 대조로는 네 칸 모두 "기억 불필요"였다. 그래서 나는 다음 patch 목표가 기억을 요구한다고 보지 않는다.
- **조용해지는 대조:** ETTh2 pop LIF의 기억 없는 model은 과거 / 다음 목표에서 거의 발화하지 않았다(Neocortex 발화율 0.0003 ~ 0.001, 자기 token 목표 run은 0.018). 그 칸에서는 선형 회귀보다도 못하다(e가 +0.14 / +0.05 / +0.15 높음; 2칸 전 / 4칸 전 / 다음). 그 칸의 차이 일부는 "대조가 꺼짐" 때문이다. 다만 같은 칸에서 순서 섞음 대조(발화 정상)와의 차이도 +0.18 / +0.11 / +0.07(2칸 전 / 4칸 전 / 다음)이고, 기억 있는 model이 선형 회귀보다 낫다(+0.09). 그래서 과거 목표의 결론은 바뀌지 않는다.

### 사전 예상과 맞춰 보기

| 사전 예상 | 결과 | 맞음? |
|---|---|---|
| 기억 없는 pop LIF는 ETT에서 거의 발화하지 않아 판정에 못 쓴다 | 끝까지 학습하면 자기 token을 그린다(e 0.47 / 0.05, 발화율 0.018 / 0.075). 판정에 쓰였다 | 틀림. 1 epoch smoke와 기억으로 학습된 weight를 기억 없이 돌린 점검(a4)만 보고 잘못 일반화했다. 그래서 추가한 순서 섞음 24 run은 판정에 쓰이지 않았다 |
| ETT 2칸 전, 다음은 기억 불필요, 4칸 전은 필요할 수 있음 | 2칸 전 필요(보정 없이도 +0.25 / +0.20), 4칸 전 필요, 다음은 규칙상 필요지만 보정 없이 +0.10 미만 | 2칸 전 틀림. 다음은 규칙으로는 틀렸고, 보정 없는 차이로는 맞음 |
| MIT-BIH 과거 목표 둘은 기억 필요 | 둘 다 필요 | 맞음 |
| MIT-BIH 다음은 확신 없음 | 갈림(pop LIF 규칙상 필요, pop f-LIF 불필요; 보정 없이는 둘 다 음수) | — |

### 보고 전용 (seed 42 하나; 판정하지 않음)

- **기억 있는 model의 test MSE (s = 0 / 2 / 4 / −2):**
  - ETTh2: pop LIF 0.2908 / 0.2894 / 0.2880 / 0.2899, pop f-LIF 0.2891 / 0.2884 / 0.2870 / 0.2887.
  - ETTm2: pop LIF 0.1762 / 0.1765 / 0.1759 / 0.1761, pop f-LIF 0.1761 / 0.1756 / 0.1758 / 0.1765.
  - 참고로 aux 없는 bias 끔 suite(`flif-v1-ett-nope`)의 seed 42는 ETTh2 0.2885 / 0.2905, ETTm2 0.1778 / 0.1772다.
  - 차이는 1.2 % 안쪽이다. seed 하나라 판정하지 않는다. 자기 token 목표(s = 0)도 ETTm2에서 비슷하게 낮아서, 목표 때문이라고 말할 수 없다.
- **MIT-BIH test macro-F1** (VAL=1, 학습 data의 80 %): 0.8999 ~ 0.9100. 기억 있는 model은 0.9069 ~ 0.9100, 기억 없는 model은 0.9011 ~ 0.9099, 순서 섞음은 0.8999 ~ 0.9057이다.
- **Neocortex 발화율과 energy:** run별 값은 `results/flif-v1-auxck.md` 맨 아래 표에 있다. 기억 없는 model은 발화가 적어 energy가 같은 목표의 기억 있는 model보다 0.10 ~ 2.77 µJ 낮다.
- **선형 기준 (학습된 model 없음):** token i 하나만 보는 선형 회귀의 e는 2칸 전 0.84 / 0.67 / 0.72, 4칸 전 0.95 / 0.93 / 0.95, 다음 0.84 / 0.67 / 0.70이다(ETTh2 / ETTm2 / MIT-BIH). 과거 전체를 보면 과거 목표는 0이다(점검대로). 다음 patch는 0.65 / 0.61 / 0.59로, 과거 전체를 봐도 많이 남는다.

### 결론

- **과거 patch 회상(2칸 전, 4칸 전)은 기억이 필요한 aux 목표다.** 두 과제, 두 neuron, 사전 규칙, 보정 없는 차이, 선형 기준에서 모두 그렇다. 사전 규칙의 "가장 좋은 목표"는 4칸 전이다. 다만 ETTh2에서는 기억 있는 model도 4칸 전을 거의 못 그린다(e 0.86 / 0.91). 두 칸 모두에서 확실히 그리는 것은 2칸 전이다(e 0.75 / 0.39, 0.69 / 0.39).
- **다음 patch 예측은 기억이 필요한 목표라고 보기 어렵다.** 사전 규칙의 ETT 통과는 보정항에서 나왔다. MIT-BIH에서는 기억 없는 model이 더 잘한다.
- **덧붙인 사실 (해석은 추론):** 기억 있는 Neocortex의 출력은 자기 token을 덜 담는다(6칸 모두). 넘어온 기억이 현재 token 표현과 섞이는 것으로 보인다. 지금 aux(자기 token 그리기)에서 이득이 없었던 것과 맞을 수 있지만, 여기서 확인한 것은 아니다.
- 이 시험은 목표가 기억을 **요구하는지**만 본다. 과거 회상 aux로 학습하면 예측이나 분류가 **좋아지는지**는 말하지 않는다.

**한계:**
- seed 하나다. ETT는 입력 96, H96 두 칸이다. seed 사이의 흔들림은 재지 않았다.
- 사전 규칙의 보정항 가정(g(0) ≥ 0)이 틀렸다. 사후 점검은 사전 고정이 아니다.
- 순서 섞음 대조는 판정에 쓰이지 않았다. 그 대조가 자기 token을 그리는 정도는 칸마다 크게 달랐다(0.12 ~ 0.64).

**not run:**
- aux 본 시험(과거 회상 목표로 seed 3개 성능 비교). 사용자 결정 없이 돌리지 않는다. 정해 주신 순서(4-1 → 범위 1 → 4-2)에 없다.
- H720, 입력 336 / 720, CinC.

**다음:** 정해 주신 순서대로 범위 1(weight decay에서 BN과 bias 빼기, epoch 안에서 validation 여러 번)을 사전 고정하고 시작한다.

**산출물 (Git):**
- `nsmt_flif_v1/forecasting/results/flif-v1-auxck-ett-{s0, s2, s4, sm2}/{raw.txt, pool_runs.txt}`
- `nsmt_flif_v1/classification/results/flif-v1-auxck-mb-{s0, s2, s4, sm2}/{raw.txt, pool_runs.txt}`
- `nsmt_flif_v1/classification/results/flif-v1-auxck/{rows.jsonl, baselines.json}`, `nsmt_flif_v1/classification/results/flif-v1-auxck.{json, md}`, `nsmt_flif_v1/classification/results/flif-v1-auxck-posthoc.md`
- `nsmt_flif_v1/classification/aux_check_posthoc.py`(사후 점검 script)
- checkpoint, TensorBoard 기록, pool 기록 원본(`classification/log/flif-v1-auxck-pool.log`)은 local에 둔다.

**commit / tag:** 이 항목과 결과 파일을 commit 하고 tag `exp/nsmt-flif-neo-20261120-auxck`를 붙인다(이 항목은 자기 commit을 tag로 가리킨다).

---

## 2026-11-20 23:33 KST — 사전 고정 + 구현 (학습 전): hyperparameter 범위 1 — weight decay에서 BN weight / bias 빼기 + ETT는 epoch 안에서 validation 4번. Spikformer(DE)와 기준 pop LIF / pop f-LIF × ETT 4칸 × seed 3 + MIT-BIH × seed 3 = 45 run, bias 끔, aux 없음. 비교 기준은 bias 끈 기존 suite(`flif-v1-ett-nope`, `flif-v1-mitbih-nope`). 기본 경로 동일(1 epoch smoke 4개의 저장 weight 7/7과 RESULT 줄이 비트 단위로 같음, 16/16, 12/12), 명령줄 점검 19/19, 단위 점검 25/25, smoke 점검 22/22, 판정 script 가짜 data 시험 20/20

**직전 commit:** `f86ffa658` (4-1 결과, tag `exp/nsmt-flif-neo-20261120-auxck`). branch `exp/nsmt-flif-neo`.

**사용자 결정 (11-20, 원문):** "4-1 검증(작음) → 범위 1(이후 모든 비교의 학습 조건을 정함) → 4-2 (가) + (나) 순서로 수행하자." 이 항목은 둘째 단계다.

### 무엇을 바꾸나 (두 가지를 함께; 따로 떼어 재지 않음)

- **(a) BN의 weight와 bias에 weight decay를 주지 않는다** (`--wd_exclude_1d 1`, 실행 스크립트 env `WDX=1`; ETT와 MIT-BIH).
  - 차원이 1 이하이거나 이름이 `.bias`로 끝나는 parameter를 weight decay 0인 group에 넣는다(timm의 규칙). 이 model들에서는 그것이 모두 BatchNorm의 weight와 bias다(단위 점검 r2).
  - 빠지는 양: ETT 기준 model 175,168개 중 1,088개, Spikformer(DE) 169,280개 중 832개(weight decay 0.06). MIT-BIH 기준 model 1,230,720개 중 7,680개, Spikformer(DE) 904,320개 중 5,376개(weight decay 1e-4).
  - 이유: 정규화 층의 크기 / 위치 parameter를 0 쪽으로 당기는 것은 의도한 정규화가 아니다. 흔히 쓰는 관행이다.
- **(b) ETT: 한 epoch 안에서 validation을 4번 한다** (`--val_per_epoch 4`, env `VPE=4`).
  - 학습 step ⌈n·j/4⌉(j = 1, 2, 3) 뒤와 epoch 끝에 validation을 한다(ETTh2 n = 133, ETTm2 n = 528).
  - best checkpoint와 early stopping은 5번 모두를 본다. 한 epoch 안에서 한 번이라도 좋아지면 기다림 수를 0으로 되돌린다. lr scheduler와 `best_log_0.csv`는 지금처럼 epoch 끝 validation만 쓴다.
  - 이유: 11-18 loss 경향 분석에서 ETT validation은 epoch 0–3에서 가장 낮았다. bias 끈 기준 suite 36 run 중 11개가 epoch 0에서 best였다(26개가 3 이하). epoch 끝에서만 보면 첫 epoch 안의 더 좋은 지점을 놓칠 수 있다.
  - MIT-BIH는 validation 없이 마지막 epoch를 test 하므로(VAL=0) (b)가 없다.
- 나머지는 bias 끈 기준 suite와 같다: PE=0(기본값), 모든 neuron SpikeDE, aux 없음, lr / batch / epoch / patience 같음.

### run

- suite `flif-v1-ett-r1` (36 run): Spikformer(DE) `spkall_lif`(run_ett_mixer.sh), 기준 `nsmt4q_pop_<lif|flif>_msn_sde`(run_ett_dual.sh), ETTh2 / ETTm2 × H96 / H720 × seed 42 / 7 / 2026, `WDX=1 VPE=4`.
- suite `flif-v1-mitbih-r1` (9 run): 같은 세 model, seed 42 / 7 / 2026, `WDX=1`.
- 대기열 `classification/scripts/make_queue_r1.sh` → `scripts/queues/r1-20261120.txt`(ETTm2 → MIT-BIH → ETTh2). `scripts/gpu_pool2.sh`로 GPU당 2개. smoke의 GPU memory 최대 0.39–0.66 GB(ETT).

### 비교와 판정 (`classification/summarize_r1.py`; 규칙은 지금까지와 같음)

- **R1 새 학습 − 이전 학습, model마다:** 범위 1의 효과다. ETT는 12쌍(4칸 × seed 3) test MSE 비율 r. 평균 R ≤ −1 %이고 8/12쌍이 낮으면 "좋음", R ≥ +1 %이고 8/12가 높으면 "나쁨", 그 밖은 "차이 없음". MIT-BIH는 macro-F1 차이 d. 평균 ≥ +0.5 %p이고 2/3 seed가 양수면 "좋음", 반대면 "나쁨".
- **R2 기준 − Spikformer(DE), 새 학습 (주 비교):** neuron마다 같은 규칙.
- **R3 격차 변화:** R2 − bias 끈 기존 비교(11-19 N2).
- **종합:** `summarize_sde.overall`(ETT R2 + MIT-BIH R2).

**채택 규칙 (결과를 보기 전에 정함):**
- 범위 1을 이후 모든 비교의 기본 학습 조건으로 채택한다. R1의 결과가 "차이 없음"이어도 채택한다. 흔히 쓰는 관행이고, 사용자가 이 단계를 "이후 모든 비교의 학습 조건을 정함"으로 정했기 때문이다.
- 예외: R1이 어느 model, 어느 과제에서든 "나쁨"이면 채택하지 않고 보고한 뒤 사용자 결정을 기다린다.
- R2(어느 model이 이기는가)는 채택 여부에 쓰지 않는다. 학습 조건을 우리 model에 유리한 쪽으로 고르지 않기 위해서다.
- 채택하면 실행 스크립트의 기본값을 바꾸는 것은 따로 commit 한다(PE 때와 같은 방식; 이전 명령줄을 되살릴 수 있게 함).

**보고 전용:** energy(머리 재계산 `energy_recount_ett.py --suite flif-v1-ett-r1`), 발화율, epoch 수, best checkpoint가 epoch 안 validation에서 나온 run 수, run 시간, MIT-BIH accuracy.

### 바꾼 코드 (기본값이면 이전과 같음)

- `classification/utils.py`: `make_adamw(model, lr, weight_decay, exclude_1d=False)`. False면 `torch.optim.AdamW(model.parameters(), lr, weight_decay)` 그대로다.
- `classification/config.py`: `--wd_exclude_1d`(0 / 1, 기본 0), `--val_per_epoch`(기본 1). 켜면 run 폴더 끝에 `_wdx` / `_vpe<K>`가 붙는다(aux_shift 꼬리보다 앞).
- `classification/train.py`(MIT-BIH 등): 최적화기를 `make_adamw`로 만든다. `--val_per_epoch`가 1이 아니면 멈춘다.
- `classification/train_forecast.py`(ETT): `make_adamw`. `train_epoch(..., hook, marks)`가 표시된 step 뒤에 validation hook을 부르고 학습 모드로 되돌린다. K > 1이면 `best_epoch.txt`에 ` <step>/<n>`이 붙고 `log/val_inner.csv`(모든 validation)를 쓴다.
- 실행 스크립트 3개(`run_ett_dual.sh`, `run_ett_mixer.sh`, `run_mitbih4.sh`): env `WDX=1` → `--wd_exclude_1d 1`, `VPE=2..9` → `--val_per_epoch K`(ETT만; MIT-BIH는 멈춤). RESULT에 `wdx=` / `vpe=`가 붙는다. MIT-BIH 폴더 tag에 `_wdx`가 붙는다. 다른 값이면 python을 부르지 않고 멈춘다.
- 새 파일: `classification/summarize_r1.py`, `classification/check_r1.py`, `classification/scripts/make_queue_r1.sh`.

### 점검 (모두 통과)

- **기본 경로 동일:**
  - 1 epoch smoke 4개(Spikformer(DE) ETTh2 H96, 기준 pop LIF ETTh2 H96, 원 시계열 aux 기준 pop f-LIF ETTh2 H96, MIT-BIH 기준 pop f-LIF)를 코드를 넣기 전과 후에 돌렸다. 저장 weight 7개(`checkpoint.pth`, `best+model.pt`)가 비트 단위로 같고, RESULT 줄(시간, sha, 폴더 제외)과 run 폴더 이름이 같다.
  - `fw_identity_xnor.py` 16/16, `fw_identity_auxs.py` 12/12(넣기 전에 저장, 넣은 뒤 비교; 넣기 전에 한 번 더 돌려 결정적임을 확인).
- **명령줄 (가짜 python, scratchpad `range1/harness_merged.sh`; 넣은 뒤의 repo 대 넣기 전 사본):** 19/19.
  - WDX / VPE 안 줌: 6/6 같다(ETT dual 2, mixer 2, MIT-BIH 2).
  - 주면 정해진 option만 `--tag` 앞에 붙는다(6/6). MIT-BIH 폴더 tag는 `_wdx`로 끝난다.
  - WDX=0 / 2 / yes, VPE=1 / 10 / x, MIT-BIH에 VPE: python을 부르지 않고 rc 1(7/7).
  - 처음 만든 비교 harness는 mixer의 "넣기 전" 사본을 잘못 복사해서 mixer 비교가 의미 없었다(같은 파일끼리 비교). 고친 뒤 다시 돌려 19/19였다. 내 시험 script의 실수다.
- **단위 점검 (`check_r1.py`): 25/25.**
  - r1: 끄면 일반 AdamW와 같다(parameter 객체, 순서, state_dict). 6 model.
  - r2: 켜면 decay 없는 group = 1차원 이하 / `.bias` = 모두 BatchNorm. 두 group은 겹치지 않고 모든 parameter를 덮는다.
  - r3: gradient 0으로 한 step: decay 없는 parameter는 비트 단위로 그대로, 나머지는 p·(1 − lr·wd).
  - r4: `train_epoch`가 표시된 step(2, 4) 뒤에만 hook을 부르고 학습 모드로 되돌린다. 기본값은 hook이 없다(aux 경로 포함).
  - r5: 두 학습 script가 최적화기를 `make_adamw`로만 만든다. `train.py`는 `--val_per_epoch` ≠ 1을 거부한다.
- **smoke (scratchpad `range1/smoke/flags`):** ETTh2 H96 기준 pop LIF(6 epoch, patience 1), ETTh2 H96 Spikformer(DE)(2 epoch), ETTm2 H720 기준 pop f-LIF(1 epoch), MIT-BIH Spikformer(DE) / 기준 pop f-LIF(1 epoch), 모두 RESULT. `check_r1.py --smoke` 22/22:
  - `config.pt`, RESULT, 폴더 꼬리가 서로 맞다(기본 smoke 4개 포함).
  - epoch마다 validation이 step 34 / 67 / 100 / 133(ETTh2), 132 / 264 / 396 / 528(ETTm2)에서 4번 있다.
  - best = 모든 validation L1의 최솟값이고 기록된 (epoch, step)과 같다.
  - early stopping을 `val_inner.csv`로 다시 계산하면 실제 run과 같은 epoch에서 멈춘다(patience 1 run: 3 epoch).
  - 저장된 best checkpoint를 섞지 않은 validation으로 다시 재면 기록된 val MSE와 같다(2e-6 안).
  - smoke에서 이미 보인 것: ETTm2 H720 pop f-LIF의 best가 첫 epoch의 중간(step 264/528)이었고, ETTh2 Spikformer(DE)는 epoch 1의 step 100/133이었다.
- **판정 script (가짜 suite, scratchpad `range1/test_r1.py`): 20/20.**
  - 기존 bias 끈 suite를 복사해 test MSE에 ×1.00 / ×0.98 / ×1.02, MIT-BIH F1에 0 / +0.6 / −0.6 %p를 심었다. R1이 "차이 없음 / 좋음 / 나쁨"으로 나오고, epoch 안 best의 수가 심은 수와 같다.
  - 멈춰야 하는 11가지가 모두 멈춘다: ETT 행의 `_vpe4` 없음, vpe 필드 없음, best_epoch 3칸, wdx 없음, bias 켬, lr 필드, MIT-BIH `_wdx` 없음(폴더는 있음), MIT-BIH에 vpe, sha 둘, 행 빠짐, nan.
  - 통과하기 전에 세 번 실패했고, 모두 내 시험 script의 문제였다: 표의 줄 머리를 잘못 적었다("pop LIF"가 아니라 "query pop LIF"; ETT와 MIT-BIH 표가 같은 머리를 씀). epoch 안 best 기대값을 model마다 세지 않았다. "MIT-BIH `_wdx` 없음" 시험이 실제로 줄을 바꾸지 않았다. 판정 script는 고치지 않았다.
- **energy 재계산:** smoke suite에서 `energy_recount_ett.py`가 돌고 점검을 통과한다(새 폴더 꼬리 `_wdx_vpe4`에서도 됨).

### 사전 예상 (추론)

- (a)는 ETT에서 parameter의 0.5–0.6 %만 바꾸고, MIT-BIH에서는 weight decay가 1e-4라 거의 효과가 없을 것이다.
- (b)는 ETT에서 첫 epoch 안의 더 이른 지점을 고르게 해서, test MSE를 조금 낮출 수 있다. 특히 best가 epoch 0에 몰린 ETTm2 H720에서 그렇다. 그래도 R1은 세 model 모두 ETT "차이 없음"(|R| < 1 %)일 것이다.
- MIT-BIH R1은 세 model 모두 "차이 없음"일 것이다.
- R2(기준 − Spikformer(DE))는 bias 끈 기존 비교(ETT −0.07 / +0.02 %, MIT-BIH +0.24 / +0.14 %p)와 비슷하게 "차이 없음"일 것이다.

### 한계

- 두 변경을 함께 바꾸므로 각각의 효과는 나누지 못한다.
- epoch 안 validation은 섞인 validation loader를 더 돌리므로 난수 흐름이 달라진다. 같은 seed여도 학습 batch 순서가 이전과 다르다. 그래서 R1에는 seed를 바꿀 때와 비슷한 흔들림이 들어 있다.
- ETT의 validation L1은 batch별 평균의 평균이고 loader가 섞으므로, 고르는 기준에 작은 순서 잡음이 있다(이전부터 그랬다).
- MIT-BIH는 validation 없이 마지막 epoch를 쓰므로 (b)를 시험하지 않는다.

### not run

- (a)와 (b) 각각의 효과, validation 횟수 2 / 8.
- hyperparameter 범위 2(lr × batch × warmup), aux 본 시험, 4-2 결합부 배치(범위 1이 끝나고 보고한 뒤 사전 고정).

### Git

- 이 항목, 코드, 점검 script를 하나의 commit으로 묶고 push 한 뒤 대기열을 시작한다. 결과는 새 항목으로 덧붙이고 tag `exp/nsmt-flif-neo-20261120-r1`(날짜가 바뀌면 끝난 날짜)를 단다.

## 2026-11-21 01:21 KST — 결과: hyperparameter 범위 1 (weight decay에서 BN weight / bias 빼기 + ETT는 epoch 안에서 validation 4번), 45 run (사전 고정 `546d16ba5`)

### 한 줄로

- R1(새 학습 − 이전 학습)은 세 model(Spikformer(DE), 기준 pop LIF, 기준 pop f-LIF) × 두 과제 모두 "차이 없음"이다. 사전 규칙대로 범위 1을 이후 모든 비교의 기본 학습 조건으로 채택한다. 실행 스크립트 기본값 변경은 따로 commit 한다.
- 기준 model − Spikformer(DE)(R2)는 새 학습에서 기준 model 쪽으로 기울었지만(ETT −0.55 / −0.35 %, 둘 다 9/12쌍), 판정은 여전히 "차이 없음"이고 격차 변화(R3)도 "뚜렷한 변화 없음"이다. 그 기울기의 일부는 Spikformer(DE)가 ETTh2 H720에서 나빠진 탓이다.

### 나쁜 결과와 틀린 예상 (먼저)

- **칸 하나가 "나쁨":** Spikformer(DE) ETTh2 H720이 +1.68 %다. 채택 규칙은 model × 과제 단위(ETT 12쌍)로 판정하므로 채택을 막지 않는다. 그래도 적어 둔다.
  - 원인(사후 확인): seed 7에서 세 model 모두 epoch 1의 step 62/123을 best로 골랐다. 그 지점의 validation L1은 이전 학습보다 낮았지만(0.5324 / 0.5330 / 0.5335), test MSE는 셋 다 나빴다.
  - Spikformer(DE) 0.4349 (이전 0.4186), pop LIF 0.4261 (이전 0.4129), pop f-LIF 0.4292 (이전 0.4143).
- **예상 틀림:** (b)가 best가 epoch 0에 몰린 ETTm2 H720에서 test MSE를 조금 낮출 것이라고 했다. 실제 ETTm2 H720 칸 값은 +0.12 / +0.17 / +0.43 %(Spikformer(DE) / pop LIF / pop f-LIF)로, 낮아지지 않았다. best는 여전히 epoch 0–1 안이다.
- **사후 확인(사전 고정 아님, 보고 전용):** 새 학습에서 validation best는 12쌍 중 10–11쌍에서 낮아졌지만(평균 −0.24 % / −0.32 % / −0.32 %), test MSE는 6 / 7 / 7쌍에서만 낮아졌다. 고르는 지점을 촘촘히 하면 validation 숫자 자체는 낮아지지만 test로 이어지지 않는다. 고르는 지점이 많을수록 validation의 우연한 낮음에 맞춰 고르게 되는 효과로 읽는다(추론).

| model | validation best가 낮아진 쌍 (평균 변화) | test MSE가 낮아진 쌍 | validation은 낮아졌는데 test는 아닌 쌍 |
|---|---|---|---|
| Spikformer(DE) | 10/12 (−0.24 %) | 6/12 | 6/12 |
| 기준 pop LIF | 11/12 (−0.32 %) | 7/12 | 5/12 |
| 기준 pop f-LIF | 11/12 (−0.32 %) | 7/12 | 4/12 |

### 결과 (seed 평균 ± sd; ETT test MSE, MIT-BIH test macro-F1 %)

| model | 학습 | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | MIT-BIH macro-F1 % |
|---|---|---|---|---|---|---|
| Spikformer(DE) | 이전 | 0.2886 ± 0.0025 | 0.4179 ± 0.0011 | 0.1769 ± 0.0011 | 0.4044 ± 0.0025 | 91.27 ± 0.16 |
| Spikformer(DE) | 새 | 0.2903 ± 0.0032 | 0.4249 ± 0.0087 | 0.1767 ± 0.0002 | 0.4048 ± 0.0015 | 91.20 ± 0.29 |
| 기준 pop LIF | 이전 | 0.2899 ± 0.0030 | 0.4164 ± 0.0044 | 0.1770 ± 0.0008 | 0.4028 ± 0.0016 | 91.51 ± 0.28 |
| 기준 pop LIF | 새 | 0.2902 ± 0.0018 | 0.4196 ± 0.0057 | 0.1756 ± 0.0007 | 0.4034 ± 0.0007 | 91.39 ± 0.41 |
| 기준 pop f-LIF | 이전 | 0.2917 ± 0.0033 | 0.4166 ± 0.0022 | 0.1764 ± 0.0008 | 0.4027 ± 0.0018 | 91.41 ± 0.46 |
| 기준 pop f-LIF | 새 | 0.2897 ± 0.0047 | 0.4207 ± 0.0074 | 0.1765 ± 0.0009 | 0.4044 ± 0.0012 | 91.57 ± 0.14 |

- "이전" = bias 끈 기존 suite(`flif-v1-ett-nope`, `flif-v1-mitbih-nope`), "새" = `flif-v1-ett-r1`, `flif-v1-mitbih-r1`.
- 기준 model = `nsmt4q_pop_<lif|flif>_msn_sde`(query = Neocortex 출력, population SpikeDE Neocortex, MS, bias 끔). Spikformer(DE) = `spkall_lif`.

### 판정 (사전 규칙)

ETT는 test MSE 비율 r = A / B − 1(%), 12쌍. MIT-BIH는 macro-F1 차이 d(%p), seed 42 / 7 / 2026.

| 비교 | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | ETT R % (낮은 쌍) | ETT 판정 | MIT-BIH d %p (seed별 → 평균) | MIT-BIH 판정 |
|---|---|---|---|---|---|---|---|---|
| R1 Spikformer(DE) 새 − 이전 | +0.58 | +1.68 | −0.12 | +0.12 | +0.57 (6/12) | 차이 없음 | +0.02 / +0.15 / −0.39 → −0.07 | 차이 없음 |
| R1 기준 pop LIF 새 − 이전 | +0.12 | +0.79 | −0.76 | +0.17 | +0.08 (7/12) | 차이 없음 | +0.15 / −0.43 / −0.09 → −0.12 | 차이 없음 |
| R1 기준 pop f-LIF 새 − 이전 | −0.68 | +0.98 | +0.03 | +0.43 | +0.19 (7/12) | 차이 없음 | +0.18 / −0.21 / +0.50 → +0.16 | 차이 없음 |
| R2 pop LIF 기준 − Spikformer(DE), 새 학습 | −0.02 | −1.25 | −0.60 | −0.34 | −0.55 (9/12) | 차이 없음 | +0.03 / −0.33 / +0.85 → +0.18 | 차이 없음 |
| (참고) 같은 비교, 이전 학습 | +0.43 | −0.36 | +0.04 | −0.39 | −0.07 (6/12) | 차이 없음 | −0.10 / +0.25 / +0.55 → +0.24 | 차이 없음 |
| R2 pop f-LIF 기준 − Spikformer(DE), 새 학습 | −0.19 | −0.99 | −0.12 | −0.10 | −0.35 (9/12) | 차이 없음 | +0.22 / +0.36 / +0.52 → +0.37 | 차이 없음 |
| (참고) 같은 비교, 이전 학습 | +1.04 | −0.30 | −0.27 | −0.41 | +0.02 (5/12) | 차이 없음 | +0.06 / +0.72 / −0.36 → +0.14 | 차이 없음 |
| R3 격차 변화 pop LIF | −0.44 | −0.88 | −0.65 | +0.05 | −0.48 (음수 8/12) | 뚜렷한 변화 없음 | +0.13 / −0.58 / +0.30 → −0.05 | 뚜렷한 변화 없음 |
| R3 격차 변화 pop f-LIF | −1.23 | −0.69 | +0.15 | +0.31 | −0.37 (음수 7/12) | 뚜렷한 변화 없음 | +0.16 / −0.36 / +0.89 → +0.23 | 뚜렷한 변화 없음 |

- 종합(`summarize_sde.overall`, 새 학습에서 기준 model이 Spikformer(DE)보다 나은가): pop LIF "weak (방향만)", pop f-LIF "weak (방향만)". 이전 학습의 bias 끈 비교에서는 pop LIF weak, pop f-LIF 지지 안 됨이었다. R2는 사전 규칙상 채택에 쓰지 않는다.
- R2가 기운 이유의 일부: ETTh2 H720에서 기준 pop LIF는 +0.79 %, Spikformer(DE)는 +1.68 % 나빠졌다. 기준 model이 좋아진 것이 아니라 Spikformer(DE)가 더 나빠진 몫이 있다.
- energy(Spikformer(DE) 대비, 같은 학습): ETT 1.24 / 1.50배, MIT-BIH 1.25 / 1.38배. 이전 학습(ETT 1.24 / 1.51배, MIT-BIH 1.23 / 1.37배)과 거의 같다. 추론 구조가 그대로이므로 발화율 차이만 반영된다.

### 보고 전용

| model | 학습 | ETT best가 epoch 0 (12 중) | ETT epoch 수 (최소–최대) | ETT best가 epoch 안 중간 validation (12 중) | ETT rho_hippo / rho_neo | MIT-BIH accuracy % |
|---|---|---|---|---|---|---|
| Spikformer(DE) | 이전 | 4 | 11–23 | — | 0.0588 / — | 98.33 |
| Spikformer(DE) | 새 | 2 | 11–17 | 9 | 0.0610 / — | 98.32 |
| 기준 pop LIF | 이전 | 4 | 11–18 | — | 0.0571 / 0.0311 | 98.41 |
| 기준 pop LIF | 새 | 2 | 11–16 | 10 | 0.0600 / 0.0347 | 98.40 |
| 기준 pop f-LIF | 이전 | 3 | 11–22 | — | 0.0576 / 0.0314 | 98.39 |
| 기준 pop f-LIF | 새 | 2 | 11–17 | 11 | 0.0597 / 0.0346 | 98.42 |

- "epoch 안 중간 validation" = best가 epoch 끝이 아닌 step(⌈n/4⌉, ⌈n/2⌉, ⌈3n/4⌉)에서 나온 run 수. 12 run 중 9–11개다.

### 채택 (사전 규칙 적용)

- R1에 "나쁨"이 없다(세 model × 두 과제 모두 "차이 없음"). 그래서 범위 1(a: BN weight / bias를 weight decay에서 뺌, b: ETT epoch 안 validation 4번)을 이후 모든 비교의 기본 학습 조건으로 채택한다.
- 실행 스크립트(`run_ett_dual.sh`, `run_ett_mixer.sh`, `run_mitbih4.sh`)의 기본값을 바꾸는 것은 다음 commit으로 따로 한다. 이전 명령줄을 되살리는 방법도 그 항목에 적는다.
- 이후 비교의 기준점(이전 학습 대신 쓸 suite)은 `flif-v1-ett-r1`, `flif-v1-mitbih-r1`이다.

### 사전 예상과 비교

| 사전 예상 | 결과 |
|---|---|
| (a)는 효과가 거의 없을 것 | (a)와 (b)를 함께 바꿔서 나눠 볼 수 없다 |
| (b)가 ETTm2 H720 test를 조금 낮출 것 | **틀림.** +0.12 / +0.17 / +0.43 % |
| ETT R1은 세 model 모두 "차이 없음" | 맞음 (+0.57 / +0.08 / +0.19 %) |
| MIT-BIH R1은 세 model 모두 "차이 없음" | 맞음 (−0.07 / −0.12 / +0.16 %p) |
| R2는 이전과 비슷하게 "차이 없음" | 판정은 맞음. 방향은 기준 model 쪽으로 기울었다 (ETT −0.55 / −0.35 %, 이전 −0.07 / +0.02 %) |

### 점검

- RESULT 45줄(ETT 36, MIT-BIH 9), SKIP 0. 45줄 모두 sha `546d16ba5`.
- `energy_recount_ett.py --suite flif-v1-ett-r1`: 36 run, logged test MSE 재현, "all checks passed".
- `summarize_r1.py`: arm 점검(bias 끔, `_wdx` / `wdx=1`은 새 suite에만, ETT `_vpe4` / `vpe=4` / best epoch 4필드는 새 suite에만, MIT-BIH에는 vpe 없음)을 통과하고 요약을 썼다.
- `check_r1.py --smoke`를 실제 두 suite에 돌렸다. 190/190 PASS, FAIL 0.
  - s1 45: config / RESULT / 폴더 이름 일치.
  - s2 72: epoch마다 validation 4번이 정해진 step에서 돌았고, best가 기록된 (epoch, step)의 최소값이다.
  - s3 36: `val_inner.csv`로 early stopping을 다시 돌려 epoch 수가 같다.
  - s4 36: 저장된 best checkpoint를 섞지 않은 validation에서 다시 평가해 기록된 val MSE를 2e-6 안에서 재현한다.

### 환경과 명령

- `snn_recall` conda env, GPU 0–3에 GPU당 2개. pool 2026-11-20 23:34:21 시작, 2026-11-21 01:13:09 마지막 run 끝.
- run 시간: ETT 262–2600 s, MIT-BIH 544–1243 s.
- 명령 (NSMT/):
  - `bash scripts/gpu_pool2.sh nsmt_flif_v1/classification/scripts/queues/r1-20261120.txt 0,1,2,3,0,1,2,3 > nsmt_flif_v1/classification/log/flif-v1-r1-pool.log 2>&1` (대기열은 `classification/scripts/make_queue_r1.sh`가 만듦)
  - `classification/`: `python energy_recount_ett.py --suite flif-v1-ett-r1`, `python summarize_r1.py`, `python check_r1.py --smoke ../forecasting/results/flif-v1-ett-r1/raw.txt results/flif-v1-mitbih-r1/raw.txt`
- seed 42 / 7 / 2026. hyperparameter는 사전 고정 항목과 같다(lr 5e-4, ETT weight decay 0.06, MIT-BIH 1e-4, ETT patience 10, MIT-BIH 30 epoch 마지막 weight).

### 한계

- 두 변경을 함께 바꿔서 각각의 효과는 모른다.
- epoch 안 validation이 난수 흐름을 바꾸므로 같은 seed여도 학습 batch 순서가 이전과 다르다. R1에는 seed를 바꿀 때와 비슷한 흔들림이 들어 있다.
- seed 3개다. ETTh2 H720 seed 7처럼 한 seed가 칸 판정을 좌우한다.

### artifact

- Git: `nsmt_flif_v1/forecasting/results/flif-v1-ett-r1/{raw.txt,pool_runs.txt,energy_recount.csv}`, `nsmt_flif_v1/classification/results/flif-v1-mitbih-r1/{raw.txt,pool_runs.txt}`, `nsmt_flif_v1/classification/results/flif-v1-r1-summary.md`.
- 로컬만: `nsmt_flif_v1/forecasting/log/flif-v1-ett-r1/`, `nsmt_flif_v1/classification/log/flif-v1-mitbih-r1/`(checkpoint, TensorBoard, `val_inner.csv`), pool log `nsmt_flif_v1/classification/log/flif-v1-r1-pool.log`.

### not run

- (a)와 (b) 각각의 효과, validation 횟수 2 / 8.
- hyperparameter 범위 2, aux 본 시험(사용자 결정 대기), 4-2 결합부 배치(다음에 새 기본 학습 조건으로 사전 고정).

### Git

- 이 항목과 결과 파일을 하나의 commit으로 묶는다. 끝난 날짜가 11-21이므로 tag는 `exp/nsmt-flif-neo-20261121-r1`이다(사전 고정 항목의 규칙: 날짜가 바뀌면 끝난 날짜). 이 항목이 든 commit은 tag로 식별한다.

## 2026-11-21 01:27 KST — 실행 스크립트 기본값 변경: hyperparameter 범위 1 채택 (사전 규칙 적용, 학습 없음)

### 목적

- 01:21 항목에서 범위 1이 사전 채택 규칙을 통과했다(R1 "나쁨" 없음). 사전 고정 항목대로 실행 스크립트의 기본값을 바꾸는 일을 따로 commit 한다. 이전 명령줄은 env로 그대로 되살릴 수 있다.
- branch `exp/nsmt-flif-neo`, base commit `6b91bc2a3`(tag `exp/nsmt-flif-neo-20261121-r1`).

### 바꾼 것 (`.py`는 바꾸지 않음)

| 실행 스크립트 | 새 기본값 | 이전 명령줄을 되살리는 env | RESULT |
|---|---|---|---|
| `forecasting/scripts/run_ett_dual.sh` | WDX=1(`--wd_exclude_1d 1`), VPE=4(`--val_per_epoch 4`) | `WDX=0 VPE=1` (11-20 이전은 여기에 `PE=1`) | 항상 `wdx=` / `vpe=`를 적는다 |
| `forecasting/scripts/run_ett_mixer.sh` | 위와 같음 | 위와 같음 | 위와 같음 |
| `classification/scripts/run_mitbih4.sh` | WDX=1(`--wd_exclude_1d 1`, 폴더 tag와 run 폴더에 `_wdx`) | `WDX=0` (11-20 이전은 여기에 `PE=1`) | 항상 `wdx=`를 적는다. VPE는 ETT 전용이라 주면 멈춘다 |

- WDX는 0 / 1만, VPE는 1–9만 받는다. 다른 값은 python을 부르기 전에 멈춘다.
- MIT-BIH의 폴더 tag는 이전에 `${WDX:+_wdx}`였다. 기본값이 생기면 WDX=0에도 `_wdx`가 붙게 되므로, WDX=1일 때만 붙도록 바꿨다.
- 다시 돌리면 결과가 바뀌는 것: 저장소의 이전 대기열 생성 script(`classification/scripts/make_queue_*.sh`, `forecasting/scripts/make_queue_gen.sh`)와 단계 선택 script(`select_lrlong.py`, `select_of.py`)는 env를 주지 않으므로 이제 새 학습 조건으로 돈다. 이전 결과를 다시 만들려면 `WDX=0 VPE=1`(MIT-BIH는 `WDX=0`)과, 11-20 이전 run이면 `PE=1`을 붙인다.
- python의 argparse 기본값(`--wd_exclude_1d 0`, `--val_per_epoch 1`)은 그대로다. 실행 스크립트를 거치지 않는 호출은 이전과 같다.

### 점검

- **명령줄 점검(가짜 python이 인자를 기록), 30/30 통과:** 고친 실행 스크립트와, 고치기 전에 scratchpad에 복사해 둔 실행 스크립트를 비교했다.
  - 새 기본값 = 이전 스크립트 + `WDX=1 VPE=4`(ETT) / `WDX=1`(MIT-BIH): 6/6.
  - `WDX=0 VPE=1` / `WDX=0` = 이전 스크립트의 기본값: 6/6. `PE=1`을 함께 준 경우 = 이전 스크립트 + `PE=1`: 3/3.
  - 섞인 경우(`WDX=0` = 이전 + `VPE=4`, `VPE=1` = 이전 + `WDX=1`, `VPE=2` = 이전 + `WDX=1 VPE=2`): 3/3. `AUXS`를 준 `_auxf` 조건(ETT, MIT-BIH, `WDX=0 AUXS=-2`): 3/3.
  - 잘못된 값(WDX=2 / yes / −1, VPE=0 / 10 / x, MIT-BIH VPE=4 / 1, MIT-BIH WDX=2)은 python을 부르기 전에 멈춤: 9/9.
  - 비교가 자명하지 않음을 확인했다. 새 스크립트의 `WDX=0`는 이전 스크립트라면 멈추는 값이므로, 두 쪽이 뒤바뀌었다면 실패했을 것이다(11-20 harness 실수의 재발 방지).
- **실제 학습 smoke 4개, 모두 기준값을 비트 단위(소수 6자리)로 재현:**

| smoke | 결과 | 기준 (같은 설정의 이전 smoke) | RESULT와 폴더 |
|---|---|---|---|
| ETT 새 기본값, Spikformer(DE), ETTh2 H96 seed 42, 2 epoch | test MSE 0.287915, best `1:0.311735:2:100/133` | 범위 1 flag smoke(WDX=1 VPE=4): 같음 | `wdx=1 vpe=4`, 폴더 `_wdx_vpe4` |
| ETT `WDX=0 VPE=1`, 기준 pop LIF, ETTh2 H96 seed 42, 1 epoch | test MSE 0.289104, best `0:0.313469:1` | 범위 1 구현 전 기본 smoke: 같음 | `wdx=0 vpe=1`, 접미사 없음 |
| MIT-BIH 새 기본값, Spikformer(DE), seed 42, 1 epoch | macro-F1 0.729736 | 범위 1 flag smoke(WDX=1): 같음 | `wdx=1`, tag와 폴더 `_wdx` |
| MIT-BIH `WDX=0`, 기준 pop f-LIF, seed 42, 1 epoch | macro-F1 0.651742 | 범위 1 구현 전 기본 smoke: 같음 | `wdx=0`, 접미사 없음 |

- smoke와 harness는 scratchpad에서 돌렸다(결과 폴더는 저장소 밖). 명령: `PY=<snn_recall python> EPOCHS=<1|2> [WDX=0 VPE=1] COND=<cond> RES=<scratchpad> LOG=<scratchpad> bash nsmt_flif_v1/forecasting/scripts/run_ett_<mixer|dual>.sh ETTh2 96 42 <gpu>`, MIT-BIH는 `run_mitbih4.sh 42 <gpu>`.

### 한계

- harness는 명령줄만 본다. 실제 학습 경로는 smoke 4개로만 확인했다(Spikformer(DE)와 기준 model 각 1개씩, 과제당 2개).

### not run

- 학습 run 없음. 4-2 (가) + (나)는 이 기본값으로 다음 항목에서 사전 고정한다.

### Git

- 이 항목과 실행 스크립트 3개를 하나의 commit으로 묶어 push 한다. tag는 달지 않는다(학습 결과가 없는 설정 변경).

## 2026-11-21 01:49 KST — 사전 고정 + 구현 (학습 전): 4-2 결합부 배치 — (가) Neocortex 출력을 Hippocampus embedding neuron의 입력 전류에 더함(attention 유지), (나) 같은 것 + Hippocampus attention 없음. pop LIF / pop f-LIF × (ETT 4칸 × seed 3 + MIT-BIH × seed 3) × 두 배치 = 60 run, 새 기본 학습 조건(범위 1)

**사용자 결정 (11-20, 원문):** "4-1 검증(작음) → 범위 1(이후 모든 비교의 학습 조건을 정함) → 4-2 (가) + (나) 순서로 수행하자." 이 항목은 셋째 단계다.

### 목적

- (가)가 묻는 것: Neocortex 출력을 Hippocampus에 더 직접 넣으면 성능이 오르는가. 지금 Neocortex 출력은 Hippocampus attention의 query로만 들어가고, 측정해 보면 그 통로를 거의 쓰지 않는다(11-17 결합 진단).
- (나)가 묻는 것: T = N 순서 처리(Neocortex)가 Hippocampus attention을 대신할 수 있는가. 논문 contribution과 가장 직접 맞닿는다.
- branch `exp/nsmt-flif-neo`, base commit `9e3644b4e`.

### 설계

- **11-20 제안 원문:** "Neocortex 출력을 Hippocampus neuron의 입력 전류에 더 넣습니다. channel마다 세기 α를 학습합니다." 어느 neuron인지는 그때 정하지 않았다. 여기서 정한다.
- **넣는 곳: Hippocampus embedding neuron** (patch → Linear → BN → [여기서 더함] → LIF).
  - 이유: Hippocampus block의 출력은 x(1 − f(x))이므로 늘 입력 spike의 부분집합이다. block 안의 neuron에 넣으면 Neocortex는 Hippocampus spike를 지울 수만 있고 더할 수는 없다. embedding에 넣어야 Neocortex 정보가 spike로 더해져 head까지 간다.
- **식:** token i, channel c, T_h 반복 step t마다 입력 전류 = BN(W p_i)_c + α_c · s_{i,c}.
  - s는 Neocortex 출력 spike다([N, B, 1, D], 0 / 1임을 점검했다). 반복 4 step 모두에 같은 값을 더한다.
  - α는 channel마다 하나다(ETT D = 64, MIT-BIH D = 384). 초기값은 모두 1이다. 1-D parameter이므로 범위 1 규칙에 따라 weight decay가 0이다.
  - Neocortex로 가는 gradient 몫(neo_grad)은 기준과 같은 1이다.
- **α 초기값을 1로 정한 이유:** 0이면 (가)는 기준과 똑같이 시작하지만, (나)에서는 처음에 Neocortex가 Hippocampus에 전혀 닿지 않고 Neocortex parameter의 gradient도 0에서 시작한다. 두 배치에 같은 초기값을 쓰려고 1로 정했다. 1이면 Neocortex spike 하나가 전류 1을 더한다(BN 출력의 표준 크기 정도).
- **(나):** Hippocampus block이 x ← x(1 − MLP(x))만 남는다. token마다 따로 처리하므로, token끼리 정보를 섞는 길은 순서대로 읽는 Neocortex 하나다.
  - attention module은 기준과 같은 난수 순서로 만든 뒤 지운다. 그래서 나머지 parameter의 초기값이 (가)·기준과 같다.
  - query라는 개념이 없어진다(Neocortex는 embedding 전류로만 들어간다).

### model과 비교 상대

| 이름 | 조건 | run |
|---|---|---|
| Spikformer(DE) | `spkall_lif` | 범위 1 기존 run (`flif-v1-ett-r1`, `flif-v1-mitbih-r1`) |
| 기준 pop LIF / pop f-LIF | `nsmt4q_pop_<lif\|flif>_msn_sde` | 범위 1 기존 run |
| (가) | `nsmt4q_pop_<lif\|flif>_msn_sde_nc` (`--neo_current 1`) | 새 run, 폴더 접미사 `_nc` |
| (나) | `nsmt4q_pop_<lif\|flif>_msn_sde_ncna` (`--neo_current 1 --hippo_attn 0`) | 새 run, 폴더 접미사 `_nc_noattn` |

- parameter 수(ETTh2 H96): 기준 175,168 → (가) 175,232(+64) → (나) 158,336(attention 16,896 빠짐). MIT-BIH: 1,230,720 → 1,231,104 → 638,208.

### run

- 60 run = 두 배치 × pop LIF / pop f-LIF × (ETT ETTh2 / ETTm2 × H96 / H720 × seed 42 / 7 / 2026 + MIT-BIH seed 42 / 7 / 2026).
- suite `flif-v1-ett-nc`(48), `flif-v1-mitbih-nc`(12). 대기열은 `classification/scripts/make_queue_nc.sh`가 만든다(ETTm2 → MIT-BIH → ETTh2, GPU 0–3에 GPU당 2개).
- 학습 조건: 실행 스크립트 기본값 그대로다(범위 1: BN weight / bias weight decay 0, ETT epoch 안 validation 4번; relative position bias 끔; aux 없음; 모든 neuron SpikeDE). 나머지 hyperparameter는 기준과 같다(ETT lr 5e-4, weight decay 0.06, patience 10; MIT-BIH 30 epoch, lr 0.01, 마지막 epoch weight).

### 판정 규칙 (결과를 보기 전에 정함)

- **비교 넷, neuron마다:** G1 (가) − 기준, G2 (나) − 기준, G3 (가) − Spikformer(DE), G4 (나) − Spikformer(DE).
- **ETT:** 12쌍(4칸 × seed 3) test MSE 비율 r = A / B − 1. 평균 R ≤ −1 %이고 8/12쌍이 낮으면 "좋음", R ≥ +1 %이고 8/12가 높으면 "나쁨", 그 밖은 "차이 없음".
- **MIT-BIH:** macro-F1 차이 d. 평균 ≥ +0.5 %p이고 2/3 seed가 양수면 "좋음", 그 반대면 "나쁨", 그 밖은 "차이 없음".
- **두 neuron 결론:** 둘 다 같은 방향이면 그 방향, 하나만이면 "neuron에 따라 다름(약함)", 아니면 "차이 없음"(`summarize_ms.conclusion`).
- **종합(사용자 목표, G3 / G4):** `summarize_sde.overall`(과제 하나라도 나쁨 → 지지 안 됨; 좋음이 있으면 strong; ETT R < 0이고 MIT-BIH d > 0이면 weak).
- **권고 규칙(구조 결정은 사용자가 한다):**
  1. (나)가 G2에서 "나쁨"이 없으면(두 neuron × 두 과제) → (나)를 권한다.
  2. 아니면, (가)가 G1에서 "좋음"이 있고 "나쁨"이 없으면 → (가)를 권한다.
  3. 아니면 → 기준을 유지한다.
  - (나)를 먼저 보는 이유: attention이 없어 energy가 낮고 T = N contribution을 직접 보여주므로, 나빠지지만 않으면 우선한다.
- **보고 전용:**
  - α의 학습 후 값(평균, |α| 평균, 음수 비율).
  - energy(ETT는 head 재계산, MIT-BIH는 기록값). α 덧셈은 module이 아니라 syops가 세지 않는다. 그래서 상한(모든 Neocortex 출력이 모든 token에서 발화)을 따로 적는다: ETT 7 × 4 × 24 × 64번 덧셈 = 0.039 µJ, MIT-BIH 4 × 11 × 384번 = 0.015 µJ.
  - 발화율, epoch 수, epoch 안 best의 수, MIT-BIH accuracy.
  - 학습이 끝나면 학습 없이 (나) model에 무작위 token 순서 평가(`order_eval_rand.py` 방식)를 돌려 보고한다. (나)에서는 Hippocampus가 token을 섞지 않으므로 "body 섞기 = Neocortex 섞기"여야 한다.

### 구현

- `classification/model.py`:
  - `Embedding.forward(..., extra=None)`: BN 출력에 extra 전류를 더한 뒤 LIF로 보낸다. None이면 그대로다.
  - `Block`: `no_attn`이면 x ← x(1 − MLP(x)).
  - `myModel`: `neo_current` / `neo_current_init` / `hippo_attn`, parameter `neo_alpha_c`(다른 module을 다 만든 뒤 상수로 만들어 난수를 쓰지 않음), `hippo_encoding()`(Neocortex를 먼저 돌리고 그 출력을 embedding 전류로 넣음). forward에서 새 경로로 분기한다. 허용 범위는 query 형태, iand Hippocampus, Neocortex 한 줄이다. 그 밖은 멈춘다.
- `classification/forecast_wrap.py`: `Forecaster.step_features`는 model의 forward를 쓰지 않고 같은 순서를 따로 구현한다. 그래서 여기도 `neo_current`일 때 `hippo_encoding`을 쓰도록 고쳤다. forward만 고쳤다면 ETT run은 새 경로를 조용히 무시했을 것이다.
- `classification/load_model.py`, `classification/config.py`: 새 flag 3개, 폴더 접미사 `_nc`(초기값이 1이 아니면 그 값을 붙임), `_noattn`.
- 실행 스크립트 `run_ett_dual.sh`, `run_mitbih4.sh`: 조건 4개를 더했다(기준 CF + `--neo_current 1` [+ `--hippo_attn 0`]).
- 새 파일: `classification/check_nc.py`, `classification/fw_identity_nc.py`, `classification/summarize_nc.py`, `classification/scripts/make_queue_nc.sh`.

### 점검

- **기본 경로 동일:**
  - `fw_identity_nc.py`: 고치기 전에 저장하고 고친 뒤 비교해 20/20이 같다. 범위 1 기준 pop LIF / pop f-LIF와 Spikformer(DE)(ETT), 기준 둘(MIT-BIH)의 초기 weight, 학습 모드 출력, 모든 gradient, 저장 checkpoint의 평가 출력을 봤다.
  - 1 epoch 기준 smoke 3개(ETT pop LIF / pop f-LIF, MIT-BIH pop f-LIF)를 고치기 전후로 돌렸다. RESULT 줄(시간·sha·폴더 제외)이 같고, 저장 weight 파일 5/5가 비트 단위로 같다. config.pt 3개는 비교하지 않았다.
- **명령줄 점검(가짜 python), 13/13:** 기준 조건 4개는 고치기 전과 같다. 새 조건 8개는 기준 명령줄 + 정확히 새 flag이고 tag 이름만 다르다. 고치기 전 실행 스크립트는 새 조건을 거부한다(비교가 자명하지 않음).
- **단위 점검 `check_nc.py`, 102/102:**
  - n1: (가)의 α를 0으로 두면 기준과 같다. 초기 상태는 기준 + α이고, 학습 모드 출력과 공유 parameter gradient 30개(ETT) / 34개(MIT-BIH)가 비트 단위로 같다.
  - n2: α = 1에서 embedding neuron 입력 = 기준 입력 + Neocortex spike(정확히 일치, 4 step 모두). Neocortex 출력은 0 / 1이다. `--neo_current_init 0.5` → α = 0.5.
  - n3: (나)에는 attention module이 없다. parameter = 기준 − attention + D이고, 남은 초기 tensor는 기준과 같다. block 출력 = x(1 − MLP(x))(정확히 일치).
  - n4 token 섞임: 학습된 기준 weight를 각 변형에 넣고(빠진 key: α만, (나)의 남는 key: attention만) token j = N/2의 입력에 +10을 더했다.
    - 기준과 (가): 앞쪽 token이 바뀐다.
    - (나): 앞쪽 token은 하나도 안 바뀌고, token j와 뒤쪽 token이 바뀐다.
    - (나) + 기억 없는 Neocortex: token j만 바뀐다.
  - n5: (가)·(나) 모두 α와 Neocortex parameter에 gradient가 간다.
  - n6: α는 weight decay 0 group에 있다.
  - n7: `Forecaster.step_features` 출력 = `myModel.forward`의 Hippocampus 출력.
  - n8: 허용 밖 설정 3개(attention 없음 + 전류 없음, replace 형태, Hippocampus MS)는 멈춘다.
- **smoke (1 epoch, 새 조건 4개 × 두 과제 = 8개):** RESULT 줄, 폴더 접미사, parameter 수, logargs(`neo_current=1`, `neo_current_init=1.0`, `hippo_attn` 0 / 1, `wd_exclude_1d=1`, ETT `val_per_epoch=4`, `ssa_pe=0`)가 의도와 같다. ETT 4개에 energy 재계산을 돌려(scratchpad suite를 results에 임시 link로 연결했다가 지움) 기록된 test MSE를 재현하고 "all checks passed"가 나왔다.
- **판정 script 가짜 data 시험, 20/20:** 범위 1 기준 run에서 가짜 suite를 만들었다.
  - 심어 둔 답 3가지(권고 (가) / (나) / 기준 유지)가 그대로 나온다. (가) = 기준이면 G3가 범위 1의 R2(−0.55 / −0.35 %, 9/12)를 재현한다. 심어 둔 energy 비율 0.80과 α 통계도 재현된다.
  - 결함 7개(줄 빠짐, 중복, `_noattn` 빠짐, nan, α 없음, sha 둘, vpe = 1)는 모두 멈춘다.

### 내 실수와 바꾼 점검 (이번 구현에서)

- `check_nc.py`의 key 오타 2번(`'nev'`). 점검 script 쪽 문제였고 고친 뒤 다시 돌렸다.
- n3 첫 실패: `state_dict()`가 live tensor를 돌려주는데, 앞 단계에서 한 번 학습 step을 돈 기준 model의 BN 통계와 비교했다. 새로 만든 기준과 비교하도록 고쳤다(점검 쪽 문제).
- n4 첫 판: 학습 안 된 model은 평가 모드에서 거의 발화하지 않아 구조를 가려내지 못했다(ETT는 token j조차 안 바뀜). 학습된 기준 weight를 넣도록 바꿨다.
- n4 둘째 판: 학습된 ETT 기준에서 4 window, +3으로는 앞쪽 token이 하나도 안 바뀌었다. 32 window, +10으로 바꿔 민감도를 높였다. 판정 대상이 아니라 점검의 민감도를 바꾼 것이다.
- 가짜 data 시험의 행 선택 문자열 실수 1번(label이 "query pop"으로 시작). summarize_nc.py는 바꾸지 않았다.

### 보고 전용 관찰 (사후, 사전 고정 아님)

- 학습된 기준에서 token j의 입력을 바꿨을 때, 앞쪽 token의 Hippocampus 출력에서 바뀐 값의 수:

| 과제 | 기준 pop LIF | 기준 pop f-LIF | 같은 실험의 token j 자신 |
|---|---|---|---|
| ETT (32 window, +10) | 5 | 36 | 23,000–24,000 |
| MIT-BIH (32 beat, +10) | 5,449 | 6,291 | 10,700–13,200 |

- ETT 기준의 attention은 token 사이에 거의 아무것도 전하지 않는다. MIT-BIH 기준의 attention은 많이 전한다. (가)에서 α = 1(학습 전)로 Neocortex 전류를 넣으면, Neocortex가 뒤쪽 token에 전하는 변화가 ETT에서 154 → 69,041개(pop LIF)로 커진다.

### 사전 예상 (추론)

- G1 (가) − 기준: ETT "차이 없음"(ETT는 flat head가 위치를 처리하고 결합부를 거의 쓰지 않음), MIT-BIH "차이 없음".
- G2 (나) − 기준: ETT "차이 없음"(위 관찰: ETT 기준의 attention은 token 사이에 거의 아무것도 전하지 않음). MIT-BIH는 적어도 한 neuron에서 "나쁨"(attention 없는 Neo-mixer가 MIT-BIH에서 1.1–3.4 %p 낮았고, MIT-BIH 기준의 attention은 token 사이에 많이 전함).
- 그러면 권고 규칙상 (나)는 탈락하고, (가)에 "좋음"이 없으면 "기준 유지"가 된다. 가장 가능성이 높은 권고는 "기준 유지"다.
- energy: (나)는 ETT와 MIT-BIH 모두 Spikformer(DE)보다 낮을 것이다(1 epoch smoke: ETT 6.7 / 8.9 µJ, Spikformer(DE) 범위 1 평균 10.65 µJ; MIT-BIH 6.6 / 7.6 µJ, Spikformer(DE) 9.18 µJ).
- α는 학습 후에도 대부분 양수로 남을 것이다(약한 추론).

### 한계

- α 초기값은 1 하나만 본다. 넣는 곳도 embedding 하나만 본다.
- seed 3개다.
- (나)는 attention만 뺐고, hyperparameter는 기준용 그대로다(범위 2는 고른 구조에 한다).
- α 덧셈의 energy는 syops가 세지 않아 상한으로만 적는다.

### not run

- α 초기값 0 / 다른 값, block 안 neuron에 넣기, (나)의 기억 없는 Neocortex 학습 대조(학습 없는 순서 평가로 대신함).
- hyperparameter 범위 2, aux 본 시험(사용자 결정 대기), CinC, 이상 탐지.

### Git

- 이 항목, 코드, 점검 script를 하나의 commit으로 묶고 push 한 뒤 대기열을 시작한다. 결과는 새 항목으로 덧붙이고 tag `exp/nsmt-flif-neo-<끝난 날짜>-nc`를 단다.

## 2026-11-21 05:05 KST — 결과: 4-2 결합부 배치 (가) Neocortex 전류 + attention, (나) Neocortex 전류, attention 없음 — 60 run (사전 고정 `d53119ef4`) + 학습 없는 무작위 token 순서 평가 90 run (보고 전용)

**사용자 결정 (11-20, 원문):** "4-1 검증(작음) → 범위 1(이후 모든 비교의 학습 조건을 정함) → 4-2 (가) + (나) 순서로 수행하자." 이 항목으로 세 단계가 모두 끝났다.

### 한 줄로

- 사전 규칙의 권고는 **"기준 유지"**다. (나)는 pop f-LIF의 MIT-BIH에서 "나쁨"(−0.54 %p, seed 3개 모두 음수)이 나와 탈락했다. (가)는 G1에 "좋음"이 없다. 구조 결정은 사용자가 한다.
- (나) pop LIF는 기준과 두 과제 모두 "차이 없음"이면서 energy가 기준의 0.64 / 0.62배다. Spikformer(DE)와는 두 과제 모두 "차이 없음"(방향은 낫다: ETT −0.26 % 9/12, MIT-BIH +0.26 %p)이고 energy는 0.79 / 0.77배다.

### 나쁜 결과와 틀린 예상 (먼저)

1. **(가)는 어디서도 좋아지지 않았다.** G1은 두 neuron × 두 과제 모두 "차이 없음"이다. ETT는 오히려 기준보다 나쁜 방향이다(R +0.35 / +0.61 %, 12쌍 중 4쌍만 낮음). pop f-LIF의 ETTh2 H96 칸은 +1.56 %(칸 단위 "나쁨")다.
2. **(나) pop f-LIF는 MIT-BIH에서 나빠졌다:** −0.53 / −0.61 / −0.49 %p(seed 42 / 7 / 2026), 평균 −0.54 %p → "나쁨". 이것 하나로 권고 규칙 1이 막혔다.
3. **energy 예상이 하나 틀렸다.** "(나)는 두 과제 모두 Spikformer(DE)보다 낮을 것"이라고 했지만, (나) pop f-LIF의 ETT는 11.35 µJ로 Spikformer(DE)(10.65 µJ)의 1.06배다. 근거로 쓴 1 epoch smoke(6.7 / 8.9 µJ)보다 학습 뒤에 많이 발화했다(ETT Hippocampus 발화율 0.085). pop LIF(0.79 / 0.77배)와 pop f-LIF MIT-BIH(0.87배)는 예상대로 낮다.
4. **(가)는 energy가 기준보다 높다:** ETT 1.02배, MIT-BIH 1.17 / 1.09배다. Neocortex 발화율이 올랐다(ETT 0.035 → 0.046 / 0.050, MIT-BIH pop LIF 0.079 → 0.136).
5. **ETT의 α는 거의 움직이지 않았다.** α의 channel 평균은 model별(12 run 평균) 1.000–1.006, run별 0.989–1.037이다.
   - α가 학습되지 않은 것은 아니다. channel 사이 표준편차는 0.008–0.080, 범위는 0.83–1.20이다.
   - 이유: ETT의 best checkpoint가 epoch 0–5(대부분 0–2)에서 나와, α가 1 근처에서 위아래로 조금 퍼진 상태에서 멈췄다.
   - MIT-BIH(30 epoch 끝 weight)의 α는 channel 평균이 model별 1.43–1.63, run별 1.38–1.65이고, 범위 0.18–2.62, 음수가 없다.

### 예상과 맞은 것

| 사전 예상 | 결과 |
|---|---|
| G1 (가) − 기준: ETT, MIT-BIH "차이 없음" | 맞음 (두 neuron 모두) |
| G2 (나) − 기준: ETT "차이 없음" | 맞음 |
| G2 (나) − 기준: MIT-BIH 적어도 한 neuron "나쁨" | 맞음 (pop f-LIF) |
| 권고 "기준 유지" | 맞음 |
| (나) energy < Spikformer(DE), 두 과제 | pop LIF 맞음, pop f-LIF ETT 틀림 (1.06배) |
| α 대부분 양수 | 맞음 (모두 양수) |

### 결과 (seed 평균 ± sd; ETT test MSE, MIT-BIH test macro-F1 %)

| model | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | MIT-BIH macro-F1 % |
|---|---|---|---|---|---|
| Spikformer(DE) (범위 1) | 0.2903 ± 0.0032 | 0.4249 ± 0.0087 | 0.1767 ± 0.0002 | 0.4048 ± 0.0015 | 91.20 ± 0.29 |
| 기준 pop LIF (범위 1) | 0.2902 ± 0.0018 | 0.4196 ± 0.0057 | 0.1756 ± 0.0007 | 0.4034 ± 0.0007 | 91.39 ± 0.41 |
| (가) pop LIF | 0.2917 ± 0.0040 | 0.4221 ± 0.0064 | 0.1765 ± 0.0012 | 0.4027 ± 0.0022 | 91.68 ± 0.14 |
| (나) pop LIF | 0.2909 ± 0.0043 | 0.4235 ± 0.0066 | 0.1761 ± 0.0011 | 0.4023 ± 0.0019 | 91.46 ± 0.31 |
| 기준 pop f-LIF (범위 1) | 0.2897 ± 0.0047 | 0.4207 ± 0.0074 | 0.1765 ± 0.0009 | 0.4044 ± 0.0012 | 91.57 ± 0.14 |
| (가) pop f-LIF | 0.2942 ± 0.0047 | 0.4240 ± 0.0022 | 0.1768 ± 0.0003 | 0.4040 ± 0.0007 | 91.17 ± 0.09 |
| (나) pop f-LIF | 0.2926 ± 0.0031 | 0.4224 ± 0.0045 | 0.1766 ± 0.0008 | 0.4030 ± 0.0011 | 91.02 ± 0.11 |

### 판정 (사전 규칙)

| 비교 | neuron | ETT R % (낮은 쌍) | ETT 판정 | MIT-BIH d %p (seed 42 / 7 / 2026) | MIT-BIH 판정 | energy A/B (ETT / MIT-BIH) |
|---|---|---|---|---|---|---|
| G1 (가) − 기준 | pop LIF | +0.35 (4/12) | 차이 없음 | +0.03 / +0.83 / +0.00 (+0.29) | 차이 없음 | 1.02 / 1.17 |
| G1 (가) − 기준 | pop f-LIF | +0.61 (4/12) | 차이 없음 | −0.40 / −0.47 / −0.31 (−0.39) | 차이 없음 | 1.02 / 1.09 |
| G2 (나) − 기준 | pop LIF | +0.29 (7/12) | 차이 없음 | −0.28 / +0.44 / +0.07 (+0.08) | 차이 없음 | 0.64 / 0.62 |
| G2 (나) − 기준 | pop f-LIF | +0.30 (6/12) | 차이 없음 | −0.53 / −0.61 / −0.49 (−0.54) | **나쁨** | 0.71 / 0.63 |
| G3 (가) − Spikformer(DE) | pop LIF | −0.20 (7/12) | 차이 없음 | +0.07 / +0.50 / +0.86 (+0.48) | 차이 없음 | 1.26 / 1.46 |
| G3 (가) − Spikformer(DE) | pop f-LIF | +0.25 (5/12) | 차이 없음 | −0.18 / −0.11 / +0.21 (−0.03) | 차이 없음 | 1.53 / 1.51 |
| G4 (나) − Spikformer(DE) | pop LIF | −0.26 (9/12) | 차이 없음 | −0.24 / +0.12 / +0.92 (+0.26) | 차이 없음 | 0.79 / 0.77 |
| G4 (나) − Spikformer(DE) | pop f-LIF | −0.06 (8/12) | 차이 없음 | −0.31 / −0.25 / +0.03 (−0.18) | 차이 없음 | 1.06 / 0.87 |

- 두 neuron 결론: G1 ETT / MIT-BIH "차이 없음"; G2 ETT "차이 없음", MIT-BIH "neuron에 따라 다름(약함)"; G3, G4 모두 "차이 없음".
- 종합(사용자 목표): (가)와 (나) 모두 pop LIF "약함(방향만)", pop f-LIF "지지 안 됨".
- **권고(사전 규칙): 기준 유지.** G2에 "나쁨"이 있고(MIT-BIH pop f-LIF), G1에 "좋음"이 없다.
- energy: ETT는 head 재계산 값, MIT-BIH는 기록값이다. α 덧셈은 syops가 세지 않는다. 상한은 ETT 0.0387 µJ(가장 작은 (나) energy의 0.46 %), MIT-BIH 0.0152 µJ(0.21 %)다.

### 보고 전용 (사전 고정 표)

| model | ETT energy µJ (/ Spikformer(DE)) | MIT-BIH energy µJ (/ Spikformer(DE)) | ETT Hippocampus 발화율 | ETT Neocortex 발화율 | MIT-BIH Hippocampus | MIT-BIH Neocortex | MIT-BIH accuracy % | ETT epoch 0이 best (12 중) | ETT epoch 수 |
|---|---|---|---|---|---|---|---|---|---|
| Spikformer(DE) | 10.65 (1.00) | 9.18 (1.00) | 0.0610 | — | 0.1075 | — | 98.32 | 2 | 11–17 |
| 기준 pop LIF | 13.20 (1.24) | 11.45 (1.25) | 0.0600 | 0.0347 | 0.1271 | 0.0785 | 98.40 | 2 | 11–16 |
| (가) pop LIF | 13.45 (1.26) | 13.38 (1.46) | 0.0598 | 0.0461 | 0.1210 | 0.1360 | 98.47 | 4 | 11–15 |
| (나) pop LIF | 8.48 (0.79) | 7.10 (0.77) | 0.0816 | 0.0469 | 0.1618 | 0.1229 | 98.41 | 4 | 11–15 |
| 기준 pop f-LIF | 16.00 (1.50) | 12.65 (1.38) | 0.0597 | 0.0346 | 0.1253 | 0.0955 | 98.42 | 2 | 11–17 |
| (가) pop f-LIF | 16.34 (1.53) | 13.83 (1.51) | 0.0612 | 0.0497 | 0.1132 | 0.1113 | 98.36 | 4 | 11–15 |
| (나) pop f-LIF | 11.35 (1.06) | 8.02 (0.87) | 0.0847 | 0.0495 | 0.1492 | 0.1100 | 98.29 | 4 | 11–16 |

- (나)는 Hippocampus 발화율이 오른다(ETT 0.060 → 0.082 / 0.085). attention이 spike를 지우던 몫(x(1 − SSA))이 없어졌기 때문으로 본다(추론). 그래도 attention 연산이 빠져 energy는 낮다.
- run 시간: ETT (가) 428–2175 s, (나) 353–1950 s; MIT-BIH (가) 861–1153 s, (나) 578–871 s. pool은 01:50:57에 시작해 04:03:31에 끝났다(GPU 4개 × 2).

### 무작위 token 순서 평가 (학습 없음, 보고 전용)

- 사전 고정 항목이 정한 대상은 (나)다. 같은 학습 조건의 기준(범위 1 run)과 (가)는 비교용으로 **사전 고정 없이 더했다.** 앞선 `order_eval_rand.py`의 model은 범위 1 이전 학습이라 같은 조건의 기준이 따로 필요했다.
- 방법은 `order_eval_rand.py`와 같다(그 함수를 import함). 행마다 새 무작위 순서, 반복 5번(seed 1000 + r).
  - body: 두 경로 모두 섞고 Hippocampus 출력은 head 전에 제자리로 돌린다.
  - neo: Neocortex만 섞인 순서로 읽는다.
  - all: body와 같되 제자리로 돌리지 않는다.
- 결과 `classification/results/flif-v1-nc-order.md`:

| neuron | model | ETT body r % (12 run 평균, 최소 .. 최대) | ETT all r % | MIT-BIH body 하락 %p (seed 42 / 7 / 2026) | 평균 | 예측이 바뀐 beat % |
|---|---|---|---|---|---|---|
| pop LIF | 기준 | +0.66 (−1.93 .. +4.03) | +21.4 | −13.64 / −8.16 / −10.85 | −10.88 | 4.86 |
| pop LIF | (가) | +1.82 (−1.23 .. +8.81) | +21.5 | −53.86 / −51.57 / −53.59 | −53.01 | 36.01 |
| pop LIF | (나) | +1.88 (−1.38 .. +6.21) | +21.5 | −52.41 / −50.23 / −53.57 | −52.07 | 39.32 |
| pop f-LIF | 기준 | +0.59 (−1.15 .. +3.08) | +21.1 | −4.63 / −6.87 / −4.75 | −5.42 | 2.58 |
| pop f-LIF | (가) | +1.12 (−0.99 .. +3.72) | +21.0 | −42.91 / −42.42 / −42.73 | −42.69 | 26.38 |
| pop f-LIF | (나) | +1.42 (−1.07 .. +4.16) | +21.4 | −41.87 / −43.71 / −44.94 | −43.51 | 26.39 |

- **neo = body가 여섯 model 모두에서 같다**(표의 두 자리까지 같음).
  - (나)에서는 이것이 멈춤 점검이었다(ETT |MSE 비율 − 1| ≤ 1e-4, MIT-BIH 예측 일치 ≥ 99.99 %).
  - 기준과 (가)에서는 관찰이다. bias 없는 attention은 순서를 보지 못하므로, body의 순서 효과는 모두 Neocortex를 거친 것이다.
- **관찰 (사후, 사전 고정 아님):**
  - MIT-BIH: Neocortex 출력을 embedding 전류로 넣으면 model이 순서에 크게 기대게 된다. 섞었을 때 기준 −10.9 / −5.4 %p가 (가) −53.0 / −42.7, (나) −52.1 / −43.5 %p로 커진다. 그런데 정상 순서의 test 정확도는 기준과 같거나(pop LIF) 낮다(pop f-LIF). 순서 정보를 더 많이 쓰게 됐지만, 그것이 더 나은 판단으로 이어지지 않았다.
  - ETT: body 순서 효과는 모든 model에서 작다(+0.6–1.9 %). (가)·(나)가 기준보다 조금 크고, ETTm2 H96이 가장 크다((가) pop LIF +6.54 %, (나) pop LIF +5.65 %). all은 모두 +21 %로, 11-20과 같이 ETT 순서 정보는 flat head가 갖고 있다.
- 시간: ETT 25–203 s, MIT-BIH 50–75 s(run 하나, 반복 5번 × 세 변형). 04:13 시작, 05:04 끝.

### 점검

- RESULT 60/60(ETT 48, MIT-BIH 12), pool log에 SKIP 0, `DONE(rc=0)` 60. 모든 run의 sha는 `d53119ef4` 하나다.
- parameter 수가 사전 고정 값과 같다: ETTh2 H96 (가) 175,232 / (나) 158,336, MIT-BIH 1,231,104 / 638,208.
- energy 재계산 48 run: 기록된 test MSE 재현, "all checks passed".
- `summarize_nc.py`의 멈춤 점검(줄 수, 중복, 폴더 접미사, nan, α, sha, vpe)을 모두 통과해 표가 만들어졌다.
- 순서 평가:
  - smoke(학습 없음, 반복 1번, (나)와 기준 pop LIF, 두 과제)가 정상 지표를 재현하고 점검을 통과했다.
  - 본 평가 5 shard 모두 "all checks passed": 정상 지표 재현, 설정 일치(neo_current / hippo_attn, ssa_pe 0, wd_exclude_1d 1, ETT val_per_epoch 4), (나) body = neo, MIT-BIH all = body, 정상 지표 복원, 유한값, 행 완전·중복 없음.
- 실제로 돌린 launcher는 scratchpad 복사본(작업 폴더를 절대 경로로 고정)이었다. 저장소의 `classification/scripts/run_order_nc.sh`는 같은 명령을 경로만 스스로 찾게 바꾼 것이다(문법 점검만 함, 다시 돌리지 않음).

### 환경과 명령

- 서버 GPU 4 × NVIDIA RTX A6000, conda env `snn_recall`(torch 1.12.0+cu113), `LD_LIBRARY_PATH=/home/yschoi/.conda/envs/snn_recall/lib`.
- 학습(NSMT/): `tmux new-session -d -s flif_nc "bash scripts/gpu_pool2.sh nsmt_flif_v1/classification/scripts/queues/nc-20261121.txt 0,1,2,3,0,1,2,3 > nsmt_flif_v1/classification/log/flif-v1-nc-pool.log 2>&1"`(대기열은 `classification/scripts/make_queue_nc.sh`가 만듦).
- pool log를 두 suite의 `pool_runs.txt`로 복사했다.
- classification/: `python energy_recount_ett.py --suite flif-v1-ett-nc`, `python summarize_nc.py`.
- 순서 평가(classification/): `python order_eval_nc.py --smoke`, `tmux new-session -d -s flif_ncord "bash scripts/run_order_nc.sh"`(위 점검 참고), `python order_eval_nc.py --summarize`.
- seed 42 / 7 / 2026. hyperparameter는 사전 고정 항목과 같다(범위 1 기본값, ETT lr 5e-4, weight decay 0.06, patience 10; MIT-BIH 30 epoch, lr 0.01, 마지막 epoch weight).
- 데이터·분할·전처리는 앞 항목들과 같다(ETT 표준 분할과 window 정규화, MIT-BIH 5-class 기존 train / test csv).

### 산출물

- Git: `forecasting/results/flif-v1-ett-nc/{raw.txt,pool_runs.txt,energy_recount.csv}`, `classification/results/flif-v1-mitbih-nc/{raw.txt,pool_runs.txt}`, `classification/results/flif-v1-nc-summary.md`, `classification/results/flif-v1-nc-order/*.jsonl`, `classification/results/flif-v1-nc-order.{json,md}`, `classification/order_eval_nc.py`, `classification/scripts/run_order_nc.sh`.
- 로컬만: run 폴더 `forecasting/log/flif-v1-ett-nc/`, `classification/log/flif-v1-mitbih-nc/`(checkpoint, TensorBoard event), pool log `classification/log/flif-v1-nc-pool.log`, 순서 평가 log `classification/log/flif-v1-nc-order/`.

### 한계

- seed 3개다. α 초기값 1, 넣는 곳(embedding neuron) 하나만 봤다.
- ETT는 best가 epoch 0–5에서 나와 α가 거의 학습되지 않은 상태로 평가됐다. ETT에서 "Neocortex 전류의 세기를 학습한 결과"를 본 것은 아니다.
- (나)는 attention만 뺐고 hyperparameter는 기준용 그대로다.
- 순서 평가의 기준·(가) 행은 사전 고정 밖이다.

### not run

- α 초기값 0 / 다른 값, block 안 neuron에 넣기, (나)의 기억 없는 Neocortex 학습 대조.
- hyperparameter 범위 2, aux 본 시험(사용자 결정 대기), CinC, 이상 탐지.

### 결론

- 사전 규칙의 권고는 기준 유지다. (가)는 이득이 없고 energy만 조금 늘었다. (나)는 pop f-LIF가 MIT-BIH에서 나빠졌다.
- 사용자 목표(낮은 power에서 Spikformer(DE)보다 평균적으로 나음)에 비추면, (나) pop LIF가 정확도 "차이 없음"(방향은 나음)에 energy 0.79 / 0.77배로 현재 후보 중 유일하게 Spikformer(DE)보다 energy가 낮다. 다만 사전 규칙은 두 neuron을 함께 보므로 이것만으로 채택하지 않는다. 구조 결정은 사용자에게 맡긴다.

### Git

- 이 항목, 결과, 순서 평가 script와 launcher를 하나의 commit으로 묶고 tag `exp/nsmt-flif-neo-20261121-nc`를 단다(이 commit은 tag로 가리킨다). `exp/nsmt-flif-neo`와 그 tag만 push 한다.

## 2026-11-23 22:37 KST — 사용자 결정 기록 + 사후 분석 요약 + 사전 고정 + 구현 (학습 전): hyperparameter 범위 2 (learning rate × batch 크기 × warmup) — Spikformer(DE), 기준 pop LIF / pop f-LIF, (나) pop LIF / pop f-LIF 다섯 model에 같은 18조합. seed 42로 찾고(430 run, validation만 봄), 고른 설정을 seed 3개로 확정한다(최대 75 run). aux 본 시험은 돌리지 않고 닫는다

**사용자 메시지 (11-23, 원문):** "1. (나)가 어떤 설정이였어? 2. 기준과 (나)를 둘 다 'hyperparameter 조정)에 넣고 결정하자. 3. aux 본 시험의 '2칸 전 patch를 목표'로 하는 손실함수는 임의적이라고 생각해."

### 결정 기록

- **구조 결정은 범위 2 뒤로 미룬다.** 기준과 (나)를 둘 다 hyperparameter 조정에 넣고, 조정한 설정끼리 비교해서 정한다(사용자 결정 2번).
- **aux 본 시험(과거 patch를 목표로 하는 손실)은 돌리지 않고 닫는다.** 사용자 의견 3번("임의적")에 동의한다. 이유:
  - "2칸 전"이라는 값은 4-1 결과를 본 뒤에 고른 값이다(4칸 전은 ETTh2에서 model이 거의 못 그려서 2칸으로 물러났다). 과제에서 나온 값이 아니다.
  - 이 손실의 목표는 "예측 / 분류에 도움이 되는 것"이 아니라 "Neocortex가 기억을 쓰게 만드는 것"이다.
  - 4-2에서 Neocortex를 실제로 쓰이게 만들어도 정확도는 오르지 않았다(아래 사후 분석).
  - 임의적이지 않은 aux(NSMT 논문의 재구성 손실: 저주파, 원 시계열)는 11-19에 둘 다 "이득 없음"으로 끝났다.
- 1번 질문((나)의 설정)에는 대화에서 답했다. 내용은 2026-11-21 01:49 사전 고정 항목과 같다.

### 사후 분석 요약 (11-23, 학습 없음; 4-2 결과를 사용자 요청으로 다시 정리하면서 확인한 것)

기록된 RESULT 줄과 energy 재계산 파일에서 다시 뽑았다. 사전 고정이 아니다.

- **ETT에서 기준 / (나)가 Spikformer(DE)보다 test에서 나아 보이던 방향은 validation에서는 보이지 않는다.**

| 비교 (12쌍) | test MSE R % (A가 낮은 쌍) | test MAE R % | validation L1 R % (A가 낮은 쌍) |
|---|---|---|---|
| 기준 pop LIF − Spikformer(DE) | −0.55 (9/12) | −0.35 (10/12) | +0.15 (2/12) |
| 기준 pop f-LIF − Spikformer(DE) | −0.35 (9/12) | −0.25 (8/12) | +0.07 (7/12) |
| (나) pop LIF − Spikformer(DE) | −0.26 (9/12) | −0.22 (7/12) | +0.10 (4/12) |
| (나) pop f-LIF − Spikformer(DE) | −0.06 (8/12) | −0.11 (8/12) | +0.11 (5/12) |

  - 그동안 보고한 ETT의 "방향은 낫다"는 우연일 수 있다.
- **짝 비교 r 하나의 흔들림(12쌍의 표준편차)은 0.7–1.2 %다.** 4-2의 R(+0.3–0.6 %)은 그 안이다. 같은 model의 seed 사이 MSE 폭((최대 − 최소) / 평균)은 ETTh2 1.2–3.8 %, ETTm2 0.2–0.9 %다.
- **(나)와 (가)는 ETT에서 거의 같은 예측을 한다.** (나) − (가) pop LIF의 12쌍 표준편차가 0.28 %로 가장 작다.
- **(나) pop f-LIF의 MIT-BIH 하락(−0.54 %p)은 S class(−1.16 %p, seed 3개 모두 하락)와 F class(−1.06 %p, 241 beat라 흔들림이 큼)에서 나온다.** 기준이 Spikformer(DE)보다 나은 곳도 거의 S class뿐이다(+1.85 / +1.55 %p). (나) pop LIF는 그 우위를 유지하고(+1.88) (나) pop f-LIF는 대부분 잃는다(+0.39).
- **(나) pop LIF는 ETT 네 칸 모두(0.71 / 0.78 / 0.80 / 0.87배)와 MIT-BIH(0.77배)에서 Spikformer(DE)보다 energy가 낮다.** (나) pop f-LIF는 ETTm2 두 칸에서 더 높다(1.13 / 1.17배).
- **α(학습 뒤):** ETT run별 channel 평균 0.989–1.037(가장 좋은 checkpoint가 epoch 0–5라 거의 학습되지 않음), MIT-BIH 1.38–1.65, 음수 channel 없음.

### 목적

- 기준과 (나)는 지금까지 NSMT 논문 Table 13의 learning rate / batch 크기를 그대로 썼고, (나) 전용으로 고른 값이 없다. 구조를 정하기 전에 다섯 model 모두에 같은 조정 기회를 준다.
- 묻는 것: (1) 조정한 설정끼리 비교하면 (나)가 기준보다 나빠지는가. (2) 조정한 설정끼리 비교하면 기준 / (나)가 Spikformer(DE)보다 나은가.
- branch `exp/nsmt-flif-neo`, base commit `12b66dfcf`.

### 설계

**model (모든 neuron SpikeDE, relative position bias 끔, aux 없음, 범위 1 학습):**

| 이름 | 조건 | 실행 스크립트 | 지금 설정의 기존 run |
|---|---|---|---|
| Spikformer(DE) | `spkall_lif` | `run_ett_mixer.sh`, `run_mitbih4.sh` | `flif-v1-ett-r1`, `flif-v1-mitbih-r1` |
| 기준 pop LIF / pop f-LIF | `nsmt4q_pop_<lif\|flif>_msn_sde` | `run_ett_dual.sh`, `run_mitbih4.sh` | `flif-v1-ett-r1`, `flif-v1-mitbih-r1` |
| (나) pop LIF / pop f-LIF | `nsmt4q_pop_<lif\|flif>_msn_sde_ncna` | `run_ett_dual.sh`, `run_mitbih4.sh` | `flif-v1-ett-nc`, `flif-v1-mitbih-nc` |

**조합 (과제마다 3 × 3 × 2 = 18개; 굵게 = 지금 값):**

| 과제 | learning rate | batch 크기 | warmup |
|---|---|---|---|
| ETT | 0.00025 / **0.0005** / 0.001 | 32 / **64** / 128 | **없음** / 1 epoch |
| MIT-BIH | 0.005 / **0.01** / 0.02 | 256 / **512** / 1024 | **6 epoch** / 없음 |

- learning rate와 batch 크기는 지금 값의 절반과 두 배다. 두 과제에 같은 방식이다.
- **ETT warmup 1 epoch:** 첫 epoch의 optimizer step 동안 lr을 lr / W에서 lr까지 직선으로 올린다(W = 그 epoch의 step 수). 지금은 warmup이 없다.
- **MIT-BIH warmup:** 지금은 cosine 일정의 처음 6 epoch(30 epoch의 20 %)가 warmup이다. "없음"은 첫 epoch부터 lr 전체로 시작한다.
- 나머지는 그대로다: ETT weight decay 0.06(BN과 bias 제외), validation이 안 좋아지면 lr을 1/10로, epoch당 validation 4번, 10 epoch 개선 없으면 중단. MIT-BIH 30 epoch, weight decay 1e-4, 마지막 epoch weight.

**찾기 (seed 42, validation만 본다):**

- **ETT** suite `flif-v1-ett-r2s`: 새 조합 17개 × model 5개 × ETTh2 / ETTm2 × H96 / H720 = 340 run. 지금 조합은 기존 seed 42 run을 쓴다.
  - 점수(model마다, 데이터마다): s(c) = H96 / H720 두 칸의 [validation L1(c) / validation L1(지금) − 1] 평균. validation L1은 checkpoint를 고르는 값(`val_loss_best`)이다.
  - s가 가장 낮은 조합을 고른다. s < 0일 때만 지금 설정을 바꾼다.
  - 데이터마다(ETTh2, ETTm2) 따로 고른다. NSMT 논문도 데이터마다 lr / batch를 따로 둔다.
- **MIT-BIH** suite `flif-v1-mitbih-r2s`: 18조합 × model 5개 = 90 run, 모두 `VAL=1`(학습 파일의 80 %로 학습, 20 %가 validation; 11-01 방식).
  - 점수: 마지막 epoch의 validation macro-F1(`val_f1`). 가장 높은 조합을 고른다. 지금 조합보다 높을 때만 바꾼다.
- 점수가 같으면 조합 순서(lr → batch → warmup)에서 앞선 것을 쓴다.
- 고른 값이 lr이나 batch의 범위 끝이면 보고에 "범위 끝"이라고 적는다. 사용자 결정 없이 범위를 넓히지 않는다.

**확정 (seed 42 / 7 / 2026), 고른 설정이 지금과 다른 곳만:**

- ETT suite `flif-v1-ett-r2f`: 그 데이터의 H96 / H720 × seed 3개. 최대 5 × 2 × 2 × 3 = 60 run.
- MIT-BIH suite `flif-v1-mitbih-r2f`: `VAL=0`(학습 파일 전체) × seed 3개. 최대 15 run.
- 바뀌지 않은 곳은 기존 run(`-r1`, `-nc` suite)을 그대로 쓴다.
- ETT seed 42 확정 run은 찾기 run과 같은 설정을 다시 돌린 것이다. 두 run의 test MSE / MAE / validation이 정확히 같아야 한다(학습이 bit 단위로 재현되므로). 다르면 요약을 멈춘다.

### 판정 규칙 (결과를 보기 전에 정함; 모두 test, 각 model의 확정 설정, seed 3개)

- **문턱은 지금까지와 같다.** ETT: 12쌍(4칸 × seed 3)의 test MSE 비율 r = A / B − 1, 평균 R ≤ −1 %이고 8/12쌍이 낮으면 "좋음", R ≥ +1 %이고 8/12가 높으면 "나쁨", 그 밖은 "차이 없음". MIT-BIH: macro-F1 차이의 평균 ≥ +0.5 %p이고 2/3 seed가 양수면 "좋음", 그 반대면 "나쁨", 그 밖은 "차이 없음".
- **T (조정의 효과), model마다:** 확정 − 지금. 설정이 바뀌지 않은 과제는 "바뀌지 않음"으로 적는다.
- **S1 (구조), neuron마다:** (나) 확정 − 기준 확정.
- **S2 (사용자 목표), neuron마다:** 기준 확정 − Spikformer(DE) 확정, (나) 확정 − Spikformer(DE) 확정. 종합은 `summarize_sde.overall`(과제 하나라도 나쁨 → 지지 안 됨; 좋음이 있으면 strong; ETT R < 0이고 MIT-BIH d > 0이면 weak). energy 비율을 함께 적는다(ETT는 head 재계산, MIT-BIH는 기록값).
- **권고 규칙 (구조 결정은 사용자가 한다; 4-2와 같은 규칙):**
  1. S1에 "나쁨"이 없으면(두 neuron × 두 과제) → (나)를 권한다. 이유는 4-2와 같다(attention이 없어 energy가 낮고, T = N contribution을 직접 보여준다).
  2. 아니면 → 기준 유지를 권한다.
  - 보조(neuron별): S1의 "나쁨"이 한 neuron에만 있으면, 다른 neuron의 (나)를 "neuron 한정 후보"로 적는다. 그것을 채택하면 "결과를 본 뒤 neuron을 고른 것"으로 기록한다.
- **보고 전용:** 조합 18개의 validation 표(model마다), 고른 설정과 범위 끝 여부, MIT-BIH `VAL=1` run의 test macro-F1(고르기에 쓰지 않음), 가장 좋은 epoch, epoch 수, run 시간, 발화율, 지금 설정끼리의 같은 비교(4-2 값).

### 사전 예상 (틀릴 수 있다; 결과와 대조한다)

1. ETT에서 가장 좋은 새 조합과 지금 설정의 validation 차이는 다섯 model 모두 0.5 % 안쪽이다.
2. 그래도 후보가 17개라 대부분의 model이 적어도 한 곳에서 설정을 바꾼다(다섯 중 넷 이상).
3. T는 다섯 model × 두 과제 모두 "좋음"이 아니다.
4. S1: ETT는 두 neuron 모두 "차이 없음". MIT-BIH pop LIF "차이 없음". MIT-BIH pop f-LIF는 −0.5 %p 근처라 어느 쪽인지 예상하지 못한다.
5. S2 종합에 strong은 없다.

### 구현 (기본값이면 이전과 같다)

- `classification/config.py`: `--lr_warmup`(기본 −1 = 이전과 같음). 0 이상이면 run 폴더에 `_wu<값>`이 붙는다.
- `classification/utils.py` `get_scheduler`: cosine의 warmup epoch 수를 받는다(`warmup_epochs`; None이면 이전처럼 epoch 수의 20 %).
- `classification/train.py`: `--lr_warmup`을 cosine 일정에 넘긴다(정수 epoch만).
- `classification/train_forecast.py`: `LinearWarmup`(optimizer step마다 호출; 첫 W step에서 lr × (k + 1) / W, 그 뒤는 건드리지 않음). `--lr_warmup`은 0 초과 1 이하만 받는다(첫 epoch 안에서 끝나므로 lr을 줄이는 일정과 겹치지 않는다).
- `forecasting/scripts/run_ett_dual.sh`, `run_ett_mixer.sh`: env `BS`(batch 크기), `WU`(warmup epoch). 주면 폴더 tag가 `<조건>_b<BS>_w<WU>`가 되고 RESULT에 `bs=` / `wu=`가 붙는다. 조합마다 폴더가 달라져 동시에 돌려도 섞이지 않는다.
- `classification/scripts/run_mitbih4.sh`: env `BS`, `WU`(cosine warmup epoch 수, 0 = 없음). tag와 RESULT는 같은 방식이다.
- 새 파일:
  - `classification/select_r2.py`: 조합, 찾기 대기열(430줄), validation만 보는 고르기, 확정 대기열. 결과는 `classification/results/flif-v1-r2-selected.json`.
  - `classification/check_r2.py`: 새 옵션의 단위 점검.
  - `classification/scripts/r2_driver.sh`: 찾기 pool → 줄 수 확인(340 / 90 RESULT, SKIP 0이 아니면 멈춤) → 고르기(실패하면 멈춤) → 확정 pool.
- `classification/summarize_r2.py`(판정 표)는 학습이 도는 동안 쓴다. 학습 code가 import하지 않는 새 파일이고, 판정 규칙은 이 항목에 고정돼 있다.

### 점검 (모두 학습 전; 실패하면 시작하지 않음)

| 점검 | 결과 |
|---|---|
| 실행 스크립트 3개의 명령줄, 옵션을 주지 않았을 때 (가짜 python으로 기록; ETT dual 13, ETT mixer 5, MIT-BIH 15) | 고치기 전과 33/33 같음 |
| 기본값 학습이 bit 단위로 같은가: Spikformer(DE) ETTh2 H96 2 epoch, (나) pop LIF ETTh2 H96 2 epoch, Spikformer(DE) MIT-BIH 5 epoch, (나) pop LIF MIT-BIH 5 epoch(`VAL=1`) | 4/4, RESULT의 모든 값이 고치기 전과 같음 (Spikformer(DE) ETT는 기록된 0.287915, `1:0.311735:2:100/133`) |
| `check_r2.py` | 37/37 |
| a. `LinearWarmup`: W = 5일 때 lr × 1/5 … 5/5, 그 뒤 lr 그대로; 뒤이은 lr 줄이기는 lr 전체에서 시작; W = 0은 멈춤 | 통과 |
| b. `train_epoch`: warmup 없으면 step마다 lr 그대로, 있으면 계획한 값 | 통과 |
| c. cosine: 기본값 = warmup 6을 직접 준 것과 30 epoch 모두 같음; warmup 0은 lr 전체(0.0100)에서 시작해 내려가기만 함; warmup 6은 1e-5에서 올라가 epoch 6에 최고(0.0090) | 통과 |
| d. 실행 스크립트: 잘못된 `BS` / `WU`(0, 소수 batch, 범위 밖 warmup 등 21가지)는 python 전에 멈춤; 올바른 값은 명령줄과 tag에 들어감; MIT-BIH 기본값 그대로 | 통과 |
| 새 옵션 smoke 4개 (ETT: 기준 pop f-LIF ETTm2 H720 lr 0.001 / batch 128 / warmup 1, Spikformer(DE) ETTh2 H96 lr 0.00025 / batch 32 / warmup 1; MIT-BIH: 기준 pop f-LIF lr 0.02 / batch 1024 / warmup 0, (나) pop f-LIF lr 0.005 / batch 256) | RESULT 4, SKIP 0; `logargs.txt`의 lr / batch_size / lr_warmup이 의도와 같음; stdout "lr warmup on: 264 steps of 264 per epoch" |
| `select_r2.py` 시험 (가짜 찾기 파일에 답을 심음; 지금 설정 행은 실제 run): 심은 답 15개(바뀜, 유지, 동점, 지금과 같은 값), 점수 표, 범위 끝 표시, 확정 대기열 24줄, 찾기 대기열 430줄(model마다 86) | 21/21 |
| 〃 멈춰야 하는 경우 19가지 (줄 빠짐, 중복, 수는 맞지만 한 줄이 다른 줄로 바뀜, SKIP, nan, tag의 batch 불일치, `_wu` 없음, lr 폴더 불일치, vpe=1, pe=1, `_noattn` 없음, 기준 행에 `_noattn`, sha 둘, MIT-BIH `val=0` / 29 epoch / `_mbval` 없음 / nan / 줄 빠짐) | 19/19 멈춤 |
| 실제 smoke RESULT 4줄을 `select_r2.check_row`에 넣음 | 자기 조합으로는 통과, 다른 17조합으로는 모두 거부 |
| GPU memory (smoke 중 nvidia-smi 최대) | 4.8 GB 이하 (MIT-BIH batch 1024 기준 pop f-LIF). ETT `peak_mem_GB` 1.32 (batch 128, ETTm2 H720). GPU당 2개 가능 |

- 시험 script는 scratchpad에 있다(Git 밖): `cmdline.sh`, `test_select.py`.

### 환경과 명령

- 서버 RTX A6000 4장, python `/home/yschoi/.conda/envs/snn_recall/bin/python`(torch 1.12.0+cu113), `LD_LIBRARY_PATH=/home/yschoi/.conda/envs/snn_recall/lib`.
- 데이터와 분할은 지금까지와 같다. ETT: ETTh2 / ETTm2, 입력 96, H96 / H720, 표준 train / validation / test 분할, window 정규화. MIT-BIH: 5 class, 학습 파일 70 % / 시험 파일 30 %; `VAL=1`은 학습 파일을 층화 5-fold의 fold 0으로 80 / 20 나눈다.
- 실행: `cd NSMT && tmux new-session -d -s flif_r2 "bash nsmt_flif_v1/classification/scripts/r2_driver.sh 0,1,2,3,0,1,2,3"` (GPU당 2개).
- 대기열(로컬): `classification/scripts/queues/r2-search-20261123.txt`, `r2-final-20261123.txt`. pool 기록(로컬): `classification/results/flif-v1-r2-pool.log`.
- 줄 예: `COND=nsmt4q_pop_lif_msn_sde_ncna SUITE=flif-v1-ett-r2s LR=0.00025 BS=32 WU=1 bash nsmt_flif_v1/forecasting/scripts/run_ett_dual.sh ETTm2 720 42`, `COND=spkall_lif SUITE=flif-v1-mitbih-r2s VAL=1 LR=0.02 BS=1024 WU=0 bash nsmt_flif_v1/classification/scripts/run_mitbih4.sh 42`.
- 끝난 뒤(손으로): pool 기록을 suite의 `pool_runs.txt`로 복사 → `energy_recount_ett.py --suite flif-v1-ett-r2f` → `summarize_r2.py` → 결과 항목.

### 비용 (실측만; 끝나는 시각은 어림하지 않음)

- run 수: 찾기 430(ETT 340, MIT-BIH 90) + 확정 최대 75(ETT 60, MIT-BIH 15).
- 지금 설정의 실측 run 시간(GPU당 2개): ETT 262–2600 s(다섯 model × 네 칸의 seed 평균 합 20,949 s), MIT-BIH 544–1243 s(다섯 model 합 4,001 s). batch 32는 step 수가 두 배라 더 걸린다.
- GPU 4장은 시작할 때 비어 있었다. 다른 대화의 작업이 GPU를 함께 쓰면 느려진다.

### 한계

- 고르기는 seed 하나다. 조합 사이 validation 차이가 seed 사이 흔들림과 비슷한 크기일 수 있다. 특히 MIT-BIH validation macro-F1은 seed 사이 표준편차가 0.1–0.5 %p였다(11-02). 고른 설정이 "진짜 최적"이라는 보장은 없다. 다만 모든 model이 같은 절차를 거치고, 판정은 seed 3개의 test로 한다.
- ETT는 데이터마다 두 칸(H96, H720)으로 고른다.
- 범위는 지금 값의 절반 / 두 배까지다. weight decay, dropout(11-19에 따로 시험), Neocortex 시간상수(범위 3)는 건드리지 않는다.
- ETT의 lr 일정(개선 없으면 줄임)과 MIT-BIH의 30 epoch은 그대로다.

### not run

- 범위 3(Neocortex 시간상수), weight decay / dropout 다시 고르기, 입력 336 / 720, CinC, 이상 탐지.
- aux 본 시험(위 결정으로 닫음).
- (가): 4-2에서 이득이 없어 범위 2에 넣지 않았다.

### Git

- 이 항목과 구현을 하나의 commit으로 묶어 `exp/nsmt-flif-neo`에 push 한 뒤 시작한다. 학습이 도는 동안에는 commit 하지 않는다(run이 기록하는 sha가 하나여야 한다).

## 2026-11-23 22:41 KST — 정정 + 재시작 준비: 범위 2 첫 시작(22:37)을 3분 만에 멈췄다 — ETT run의 stdout 파일 이름에 lr / batch / warmup이 없어서 같은 model의 다른 조합 run들이 같은 stdout 파일에 겹쳐 썼다. 이름을 고치고 대기열 전체 점검을 더한 뒤 다시 시작한다

**내 실수:** 22:37 항목의 구현에서 run 폴더는 조합마다 나눴지만(tag `<조건>_b<BS>_w<WU>`), stdout 파일 이름(`ett_<데이터>_p<H>_<조건>_seed<S>_<날짜>_<sha>.stdout`)은 그대로 뒀다. 점검도 폴더만 봤다.

**무엇이 잘못됐나:**
- 22:37:54에 driver가 시작됐고 worker 8개가 ETTm2 H720의 첫 8줄을 가져갔다. model 5개의 (lr 0.00025, batch 32, warmup 없음)과 3개의 (lr 0.00025, batch 32, warmup 1)이다.
- stdout 파일은 5개뿐이었다. 같은 model의 두 조합이 한 파일에 썼다.
- 실행 스크립트는 RESULT 줄의 parameter 수를 이 파일에서 읽는다. 두 run의 줄이 섞이면 RESULT 줄이 깨질 수 있었다. test 값 자체는 run 폴더에서 읽으므로 섞이지 않는다.
- 시작 후 처음 진행 상황을 볼 때(약 3분 뒤) 파일 수가 run 수보다 적은 것을 보고 알았다. RESULT 줄은 하나도 나오지 않은 상태였다.

**멈춤:** driver(PID 7600)의 자손 process 64개만 PID로 멈췄다. 같은 시각에 시작된 다른 대화의 pool(`cinc_mixer_v1`, worktree `wt-flif-pop-v3`)은 건드리지 않았고, 멈춘 뒤에도 돌고 있는 것을 확인했다.

**남은 것 (지우지 않고 이름만 바꿈, 로컬):**
- `forecasting/log/flif-v1-ett-r2s-aborted-20261123-2237/`(끝나지 않은 run 8개의 폴더와 섞인 stdout 5개).
- `classification/results/flif-v1-r2-pool-aborted-20261123-2237.log`(START 8, DONE 0).
- `raw.txt`는 만들어지지 않았다. 이 8 run의 결과는 어디에도 쓰지 않는다.

**고친 것:**
- `forecasting/scripts/run_ett_dual.sh`, `run_ett_mixer.sh`: stdout 이름이 `ett_<데이터>_p<H>_<조건>[_b<BS>][_w<WU>][_lr<LR>]_seed…`가 된다. 옵션을 주지 않으면 이름이 이전과 같다.
- MIT-BIH 실행 스크립트는 stdout 이름에 이미 lr / batch / warmup이 들어간다(폴더 tag를 쓴다). 고치지 않았다.
- `classification/check_r2.py`에 점검 e를 더했다: 찾기 대기열 430줄을 전부 가짜 python으로 실행해서 stdout 파일 430개와 run 폴더(log 폴더, tag, seed, lr) 430개가 서로 다른지 본다.

**점검 (다시):**

| 점검 | 결과 |
|---|---|
| 실행 스크립트 명령줄, 옵션 없을 때 | 고치기 전과 33/33 같음 |
| `check_r2.py` (a–d 37개 + e 6개) | 43/43 |
| e. 대기열 430줄 → 서로 다른 stdout 파일 / run 폴더 | 430 / 430 |
| e. 옵션 없을 때 ETT stdout 이름 | 이전과 같음(두 스크립트) |

- 학습 code(`train_forecast.py`, `train.py`, `config.py`, `utils.py`)와 `select_r2.py`는 22:37 항목 그대로다. 그래서 기본값 재현 smoke와 고르기 시험은 다시 돌리지 않았다.

**설계와 판정 규칙은 22:37 항목 그대로다.** 바뀐 것은 stdout 파일 이름과 점검 하나다.

**GPU:** 다시 시작하는 시점에 다른 대화의 pool이 GPU 4장을 GPU당 2개씩 쓰고 있다. 내 run까지 GPU당 4개가 된다. memory는 충분하다(내 run 최대 4.8 GB, 지금 GPU당 사용 3 GB). 속도는 느려진다.

**Git:** 이 항목과 고친 스크립트, 점검을 하나의 commit으로 묶어 push 한 뒤 다시 시작한다. 새 run의 sha는 이 commit이다.

## 2026-11-24 18:05 KST — 정정 + 범위 2 찾기 단계 결과(validation만) + 공식 고르기 + 확정 단계 준비: 찾기 430 run 중 5개는 학습을 마쳤는데도 SKIP으로 기록됐다(실행 스크립트의 폴더 찾기 패턴에 기본 lr이 없었음). 다시 학습하지 않고 run 폴더에서 결과 줄을 되살리고, 패턴을 고친 뒤 사전 규칙 그대로 골랐다. 확정 단계는 69 run이다

**내 실수 (범위 2에서 두 번째):**
- 실행 스크립트(`run_ett_dual.sh`, `run_ett_mixer.sh`)는 학습이 끝나면 이름 패턴으로 그 run의 폴더를 찾아 결과를 읽는다.
- `LR`을 주지 않은 run(데이터셋 기본값 0.0005)은 이 패턴에 lr이 들어가지 않았다.
- 범위 2에서는 같은 model·batch·warmup의 lr 0.00025 / 0.0005 / 0.001 run이 같은 폴더 tag를 쓴다. 그래서 패턴이 세 lr의 폴더에 모두 맞았고, `ls -td | head -1`이 가장 최근에 바뀐 폴더를 골랐다.
- 그 폴더가 아직 학습 중인 다른 lr run이면 결과 파일이 없으므로 SKIP으로 기록됐다.
- 22:41 항목에서 더한 점검 e는 run이 쓰는 stdout 파일과 폴더가 서로 다른지만 봤다. 학습 뒤 폴더를 찾는 패턴은 보지 않았다.
- 11-24 00:50에 첫 SKIP(아래 표 첫 줄)을 보고 원인을 확인했다. pool이 도는 동안에는 실행 스크립트를 고치지 않으므로(돌고 있는 run이 깨짐) 찾기가 끝나기를 기다렸다.

**찾기 단계 경과:**
- driver: 11-23 22:41:59 시작, 11-24 15:28:10 끝, sha `2ee28acde`.
- ETT 335 + MIT-BIH 90 RESULT, SKIP 5. driver는 설계대로 "STOP: search incomplete"에서 멈췄다.
- GPU는 15:28부터 이 항목의 commit 뒤 확정 단계를 시작할 때까지 비어 있었다(사용자의 다음 메시지 전에는 이어갈 수 없었다).

**영향 (읽기만 하는 점검으로 확인):**
- 위험에 노출된 run은 `LR`을 주지 않은 ETT 찾기 run 100개(5조합 × 5 model × 4칸)다.
- SKIP이 된 run은 5개다. 5개 모두 학습이 끝났다. stdout에 "done in"이 있고 Traceback이 없으며, lr 0.0005 폴더가 하나뿐이고 그 안에 결과 파일이 있다.
- 다른 lr의 폴더를 잘못 읽은 RESULT 줄은 0개다. 425줄 모두 `select_r2.check_row`를 통과했다(줄의 lr / batch / warmup과 폴더의 lr / tag / `_wu` 접미사가 일치).
- MIT-BIH 실행 스크립트는 폴더 tag에 lr이 늘 들어가므로 영향이 없다.

| SKIP이 된 run (seed 42, lr 0.0005) | 설정 | stdout "done in" | 가장 좋은 validation |
|---|---|---|---|
| 기준 pop LIF, ETTm2 H720 | batch 32 | 2667 s | 0.360959 |
| 기준 pop f-LIF, ETTm2 H720 | batch 128, warmup 1 | 1590 s | 0.361599 |
| 기준 pop LIF, ETTm2 H96 | batch 32 | 3231 s | 0.236385 |
| 기준 pop LIF, ETTm2 H96 | batch 128, warmup 1 | 1563 s | 0.237268 |
| 기준 pop f-LIF, ETTh2 H720 | warmup 1 | 761 s | 0.532518 |

**되살리기 (`classification/recover_r2_rows.py`, 새 파일):**
- SKIP 줄과 그 stdout 파일 이름에서 model, 데이터, horizon, seed, batch, warmup, lr, sha를 읽는다.
- lr을 늘 넣은 패턴으로 폴더를 찾는다. 정확히 하나여야 한다.
- 저장된 설정(`model_state/config.pt`)이 데이터, horizon, seed, lr, batch, warmup, epoch, 입력 96, 범위 1 / 위치 bias 끔 설정(`wd_exclude_1d` 1, `val_per_epoch` 4, `ssa_pe` 0, weight decay 0.06, head dropout 0)과 같아야 한다.
- 실행 스크립트와 같은 순서와 값으로 RESULT 줄을 만들고 `select_r2.check_row`를 적용한다. 줄 끝에 `out=<SKIP 줄의 stdout> collected=1`을 붙인다.
- `time_s`는 stdout의 "done in" 초다. 학습과 test 시간이며, 실행 스크립트의 벽시계 시간보다 몇 초 짧다(보고 전용).
- 모든 검사를 먼저 하고, 하나라도 실패하면 아무것도 쓰지 않는다. 결과는 `raw.txt`에 덧붙인다. SKIP 줄은 남긴다(덧붙이기만 함).
- **시험:** 정상 기록된 335줄 각각에 가짜 SKIP 줄을 만들어 같은 방법으로 다시 만들었다. 335/335가 실행 스크립트의 줄과 글자 단위로 같았다(`time_s`만 다르고, 그 차이는 0–30 s).
- 실행: 5줄을 덧붙였다. 다시 실행하면 0줄이다. 이후 ETT 340 / MIT-BIH 90줄 모두 `check_row`를 통과했고, 빠짐 0, 중복 0, sha는 하나(`2ee28acde`)다.

**고친 것:**
- `forecasting/scripts/run_ett_dual.sh`, `run_ett_mixer.sh`:
  - 폴더 찾기 패턴에 lr이 늘 들어간다: `+lr+<LR>+`, `LR`이 없으면 `+lr+<데이터셋 HP의 -lr>+`.
  - lr을 읽지 못하면 python 전에 멈춘다.
  - 학습 명령줄, 폴더, RESULT 줄은 그대로다. 가짜 python으로 기록한 명령줄 66줄이 고치기 전과 같다.
- `classification/check_r2.py` 점검 f(새로 더함):
  - ETT 찾기 대기열 340줄이 가짜 python으로 먼저 각자 폴더를 만든다.
  - 그다음 줄마다 자기 폴더를 제외한 모든 폴더를 더 최근으로 바꾸고 다시 실행해서, RESULT 줄이 자기 폴더를 가리키는지 본다.
  - 고친 스크립트는 340/340이다. 고치기 전 스크립트(복사본)는 240/340이었다. 틀린 100개는 정확히 `LR`이 없는 줄이다.
  - `check_r2.py` 전체(a–f)는 44/44다.
- `classification/select_r2.py`:
  - 찾기 파일의 SKIP 줄은 그 stdout을 `out=`으로 가리키는 `collected=1` 줄이 정확히 하나 있을 때만 받아들인다.
  - 거꾸로, SKIP 줄 없이 `collected=1`인 줄이 있어도 멈춘다.
  - 고르기 결과 파일에 되살린 줄의 폴더 목록(`collected`)을 적는다.
  - 고르기 규칙과 점수 계산은 바꾸지 않았다.
  - 시험(scratch, 답을 심어 둔 가짜 결과): 45/45. 새 경우 5개를 포함한다. 되살린 줄 하나로 답이 된 SKIP은 받아들이고 고른 결과도 같다. 반면 `collected` 줄만 있는 경우, 한 SKIP에 `collected` 줄이 둘인 경우, `out`이 다른 경우, `out=`이 없는 SKIP은 멈춘다.
- `classification/summarize_r2.py` (새 파일, 11-23에 작성):
  - 22:37 항목의 판정(T / S1 / S2, 권고)을 계산한다.
  - 머리말에 되살린 줄의 수를 적는다.
  - 시험(scratch): 28/28. 설정이 하나도 바뀌지 않았다고 두면 4-2의 숫자를 그대로 재현한다.
- `classification/scripts/r2_final.sh` (새 파일): `r2_driver.sh`의 3단계(확정 단계 pool)만 돈다. 결과 수가 맞지 않거나 SKIP이 있으면 "STOP: final incomplete"를 남긴다.
- 학습 code(`train_forecast.py`, `train.py`, `config.py`, `utils.py`)는 22:37 항목 그대로다. 그래서 기본값 재현 smoke는 다시 돌리지 않았다.

**찾기 결과와 공식 고르기:**
- 기준은 seed 42의 validation이다. test는 읽지 않았다.
- 명령: `python select_r2.py --select --queue_final scripts/queues/r2-final-20261123.txt` (classification 폴더).
- 규칙은 22:37 항목 그대로다. ETT 점수 = H96 / H720 평균 (validation 손실 / 지금 설정의 validation 손실 − 1)이고, 0보다 엄밀히 작을 때만 바꾼다. MIT-BIH는 마지막 epoch validation macro-F1이 지금보다 높을 때만 바꾼다.

| model | ETTh2 선택 (점수) | ETTm2 선택 (점수) | ETT 18조합 점수 범위 (ETTh2 / ETTm2) |
|---|---|---|---|
| Spikformer(DE) | lr 0.00025, batch 32, warmup 1 (−0.477 %) | batch 32 (−0.059 %) | −0.48..+0.33 / −0.06..+0.36 % |
| 기준 pop LIF | warmup 1 (−0.376 %) | batch 32, warmup 1 (−0.025 %) | −0.38..+0.40 / −0.03..+0.38 % |
| 기준 pop f-LIF | lr 0.00025, batch 32, warmup 1 (−0.243 %) | **지금 설정 유지** (새 조합 최고 +0.007 %) | −0.24..+0.62 / 0..+0.28 % |
| (나) pop LIF | lr 0.001, batch 128 (−0.128 %) | batch 32, warmup 1 (−0.139 %) | −0.13..+0.30 / −0.14..+0.16 % |
| (나) pop f-LIF | lr 0.001 (−0.062 %) | lr 0.00025, batch 32 (−0.150 %) | −0.06..+0.38 / −0.15..+0.26 % |

(적지 않은 값은 지금 설정 그대로다: lr 0.0005, batch 64, warmup 없음.)

| model | MIT-BIH 지금 설정 validation macro-F1 | 선택 | 선택 validation macro-F1 | 18조합 범위 |
|---|---|---|---|---|
| Spikformer(DE) | 91.36 | lr 0.02, batch 256 | 92.61 (+1.25 %p) | 90.87–92.61 |
| 기준 pop LIF | 91.95 | warmup 없음 | 92.24 (+0.29 %p) | 90.73–92.24 |
| 기준 pop f-LIF | 91.60 | lr 0.005, batch 256, warmup 없음 | 92.64 (+1.04 %p) | 90.84–92.64 |
| (나) pop LIF | 91.59 | lr 0.02, batch 1024, warmup 없음 | 92.51 (+0.92 %p) | 91.12–92.51 |
| (나) pop f-LIF | 91.76 | lr 0.005, batch 256, warmup 없음 | 92.42 (+0.66 %p) | 90.91–92.42 |

(MIT-BIH 지금 설정: lr 0.01, batch 512, cosine warmup 6 epoch.)

- **범위 끝:** 격자의 지금 값이 가운데이므로, 바뀐 lr이나 batch는 모두 시험한 값의 가장 큰 값 또는 가장 작은 값이다. 사전 규칙대로 사용자 결정 없이 범위를 넓히지 않는다.
- **사전 예측 대조 (지금 확인할 수 있는 것만):**
  - "새 조합 중 최고도 ETT validation 0.5 % 안": 맞음. 10묶음 모두 |점수| ≤ 0.477 %.
  - "5 model 중 4개 이상이 어딘가에서 바뀐다": 맞음. 5/5.
  - T / S1 / S2 예측은 확정 단계 뒤에 대조한다.
- **해석 (seed 1개의 validation이고 판정이 아니다):**
  - ETT에서는 18조합이 지금 설정 대비 −0.48..+0.62 % 안에 모여 있다. 이 세 설정은 ETT validation을 거의 바꾸지 않는다. 바뀐 묶음도 아주 작은 차이로 골랐다(가장 작은 차이 −0.025 %).
  - MIT-BIH에서는 다섯 model 모두 validation이 0.29–1.25 %p 올랐다. Spikformer(DE)가 가장 크고, 기준 pop LIF가 가장 작다.

**확정 단계:**
- 대기열 69줄(`scripts/queues/r2-final-20261123.txt`, 로컬):
  - ETT 54 = 바뀐 9묶음 × H96 / H720 × seed 42 / 7 / 2026 (suite `flif-v1-ett-r2f`).
  - MIT-BIH 15 = 5 model × seed 3, VAL=0 (suite `flif-v1-mitbih-r2f`).
  - 기준 pop f-LIF ETTm2는 기존 run(`flif-v1-ett-r1`)을 쓴다.
- 대기열 점검: 69줄 → 서로 다른 stdout 파일 69개, run 폴더 69개. ETT 54줄의 폴더 찾기(점검 f와 같은 방식)는 54/54.
- 명령 (NSMT 폴더, 이 commit 뒤): `tmux new-session -d -s flif_r2f "bash nsmt_flif_v1/classification/scripts/r2_final.sh 0,1,2,3,0,1,2,3"`. GPU당 2 run이고, 새 run의 sha는 이 commit이다.
- **GPU:**
  - 18:01쯤 다른 대화(`wt-flif-pop-v3`, suite `flif-v1-ett-spkmux-full16`)가 학습 8개와 계산 4개를 시작했다. GPU당 약 6.8 GB를 쓴다.
  - 내 run은 ETT 최대 1.32 GB(찾기 stdout의 최대값), MIT-BIH는 11-23 측정 최대 4.8 GB라 memory는 충분하다. 속도는 느려진다.
  - 다른 대화의 작업은 건드리지 않는다.
- 끝나면: `pool_runs.txt` 정리, `energy_recount_ett.py --suite flif-v1-ett-r2f`, `summarize_r2.py`, 결과 항목, tag `exp/nsmt-flif-neo-<날짜>-r2`.

**환경, 데이터:** 22:37 항목과 같다(`snn_recall`, ETTh2 / ETTm2 입력 96, MIT-BIH 4-class 기존 분할).

**산출물:**
- Git: `forecasting/results/flif-v1-ett-r2s/raw.txt` (RESULT 340, 그중 `collected=1` 5개; SKIP 5), `classification/results/flif-v1-mitbih-r2s/raw.txt` (RESULT 90), `classification/results/flif-v1-r2-selected.json`.
- 로컬: run 폴더 `forecasting/log/flif-v1-ett-r2s/`, `classification/log/flif-v1-mitbih-r2s/`; pool log `classification/results/flif-v1-r2-pool.log`; 대기열 파일.

**한계:**
- 되살린 5줄의 `time_s`는 "done in" 값이라 벽시계 시간보다 몇 초 짧다. 판정에는 쓰지 않는다.
- ETT 선택은 사전 규칙대로 점수가 0보다 작으면 바꾼다. 차이가 아주 작아서, 확정 단계에서 바뀐 설정의 효과(T)가 "뚜렷한 차이 없음"으로 나올 가능성이 크다(사전 예측과 같은 방향).

**Git:** 이 항목, 고친 실행 스크립트 두 개, `check_r2.py`, `select_r2.py`, `recover_r2_rows.py`, `summarize_r2.py`, `r2_final.sh`, 찾기 결과 두 파일과 고르기 결과 파일을 하나의 commit으로 묶어 `exp/nsmt-flif-neo`에 push 한 뒤 확정 단계를 시작한다. tag는 결과 항목에서 붙인다.

## 2026-11-24 22:09 KST — 결과: hyperparameter 범위 2 (learning rate × batch 크기 × warmup) — 확정 단계 69 run (사전 고정 `97329e920`, 고르기 `baa782c76`). 조정은 test에서 아무것도 낫게 하지 못했고, 사전 규칙의 권고는 "기준 유지"다((나)가 두 neuron 모두 MIT-BIH에서 "나쁨")

**사용자 결정 (11-23, 원문):** "기준과 (나)를 둘 다 hyperparameter 조정에 넣고 결정하자". 찾기 단계와 고르기는 18:05 항목에 있다. 이 항목은 확정 단계(seed 3개, test)의 결과다.

### 한 줄로

- **조정의 효과(T)는 다섯 model × 두 과제 어디에도 "좋음"이 없다.** (나) pop LIF의 MIT-BIH는 오히려 "나쁨"(−0.67 %p, seed 3개 모두 음수)이다.
- **사전 규칙의 권고는 "기준 유지"다.** S1((나) − 기준)이 MIT-BIH에서 두 neuron 모두 "나쁨"이라 neuron 한정 후보도 없다. 구조 결정은 사용자가 한다.
- 기준 − Spikformer(DE)는 두 neuron 모두 두 과제 "차이 없음"이고, 종합은 "weak(방향만)"다. energy는 Spikformer(DE)의 1.24 / 1.50배(ETT, pop LIF / pop f-LIF)로 여전히 높다.

### 나쁜 결과와 틀린 예상 (먼저)

1. **조정이 test를 낫게 하지 못했다.** T는 ETT 다섯 model 모두 "차이 없음"(R −0.37..+0.51 %)이다. MIT-BIH는 네 model이 "차이 없음"(−0.04..+0.06 %p)이고 (나) pop LIF가 "나쁨"(−0.27 / −0.69 / −1.05 %p)이다.
2. **MIT-BIH의 validation 이득이 test로 옮겨가지 않았다.** 찾기 단계에서 고른 설정은 validation macro-F1을 +0.29..+1.25 %p 올렸지만, 확정 test의 T는 −0.67..+0.06 %p다.
   - 같은 찾기 run(seed 42, 학습 데이터의 20 %를 validation으로 뗀 run) 안에서도 고른 설정의 test는 지금 설정보다 −0.28..+0.21 %p다.
   - 사후(사전 고정 아님): 18조합의 validation 순위와 같은 run의 test 순위의 Spearman 상관은 model별 −0.26..+0.62(5개 중 p < 0.05는 (나) pop f-LIF 하나)다. ETT도 17개 새 조합의 validation 점수와 test 점수의 상관이 −0.15..+0.56(10개 중 p < 0.05는 2개)이다. seed 하나의 validation으로 이 범위의 조합을 가려내는 것은 거의 잡음 수준이었다.
3. **사전 예상 4가 틀렸다.** "S1 MIT-BIH pop LIF는 차이 없음"이라고 했지만 "나쁨"(−0.36 / −1.40 / −0.21 %p, 평균 −0.66)이다.
   - 지금 설정끼리의 S1 pop LIF MIT-BIH는 +0.08 %p("차이 없음")였다. 바뀐 것은 거의 전부 (나) pop LIF 자체의 조정 효과(T −0.67 %p)에서 온다. 즉 이 "나쁨"은 test로 옮겨가지 않은 설정 선택 때문이다.
   - pop f-LIF의 S1 MIT-BIH "나쁨"(+0.15 / −0.50 / −1.26, 평균 −0.54 %p)은 지금 설정에서도 "나쁨"(−0.54 %p, 4-2 결과)이었다.
4. **(나) pop f-LIF ETT의 T는 ETTh2 두 칸이 칸 단위 "나쁨"(+1.10 / +1.24 %)이다.** 12쌍 전체로는 "차이 없음"(R +0.51 %, 5/12 낮음)이다.
5. **기준은 여전히 Spikformer(DE)보다 energy가 높다**(ETT 1.24 / 1.50배, MIT-BIH 1.31 / 1.45배). 사용자 목표의 "낮은 power"를 기준은 채우지 못한다.
6. 확정 단계는 다른 대화의 pool과 GPU를 함께 썼다. ETT run 하나가 최대 5435 s(기준 pop LIF, batch 32) 걸렸다. 결과에는 영향이 없다(아래 재현 점검).

### 예상과 맞은 것

| 사전 예상 (22:37 항목) | 결과 |
|---|---|
| 1. ETT 가장 좋은 새 조합과 지금 설정의 validation 차이는 0.5 % 안 | 맞음 (가장 큰 것 −0.477 %) |
| 2. 다섯 중 넷 이상이 적어도 한 곳에서 설정을 바꾼다 | 맞음 (5/5) |
| 3. T에 "좋음"이 없다 | 맞음 (단, (나) pop LIF MIT-BIH "나쁨") |
| 4. S1 ETT 두 neuron "차이 없음" / MIT-BIH pop LIF "차이 없음" / pop f-LIF 모름 | ETT 맞음 / pop LIF **틀림**("나쁨") / pop f-LIF "나쁨" |
| 5. S2 종합에 strong이 없다 | 맞음 (기준 weak / weak, (나) 지지 안 됨 / 지지 안 됨) |

### 결과 (seed 42 / 7 / 2026 평균 ± sd; ETT test MSE, MIT-BIH test macro-F1 %)

| model | 설정 | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | MIT-BIH |
|---|---|---|---|---|---|---|
| Spikformer(DE) | 지금 | 0.2903 ± 0.0032 | 0.4249 ± 0.0087 | 0.1767 ± 0.0002 | 0.4048 ± 0.0015 | 91.20 ± 0.29 |
| Spikformer(DE) | 확정 | 0.2897 ± 0.0034 | 0.4214 ± 0.0039 | 0.1763 ± 0.0006 | 0.4044 ± 0.0013 | 91.16 ± 0.37 |
| 기준 pop LIF | 지금 | 0.2902 ± 0.0018 | 0.4196 ± 0.0057 | 0.1756 ± 0.0007 | 0.4034 ± 0.0007 | 91.39 ± 0.41 |
| 기준 pop LIF | 확정 | 0.2898 ± 0.0008 | 0.4199 ± 0.0045 | 0.1759 ± 0.0007 | 0.4031 ± 0.0003 | 91.45 ± 0.58 |
| (나) pop LIF | 지금 | 0.2909 ± 0.0043 | 0.4235 ± 0.0066 | 0.1761 ± 0.0011 | 0.4023 ± 0.0019 | 91.46 ± 0.31 |
| (나) pop LIF | 확정 | 0.2915 ± 0.0033 | 0.4267 ± 0.0080 | 0.1759 ± 0.0005 | 0.4009 ± 0.0005 | 90.79 ± 0.13 |
| 기준 pop f-LIF | 지금 | 0.2897 ± 0.0047 | 0.4207 ± 0.0074 | 0.1765 ± 0.0009 | 0.4044 ± 0.0012 | 91.57 ± 0.14 |
| 기준 pop f-LIF | 확정 | 0.2871 ± 0.0030 | 0.4182 ± 0.0048 | (지금과 같음) 0.1765 ± 0.0009 | (지금과 같음) 0.4044 ± 0.0012 | 91.54 ± 0.37 |
| (나) pop f-LIF | 지금 | 0.2926 ± 0.0031 | 0.4224 ± 0.0045 | 0.1766 ± 0.0008 | 0.4030 ± 0.0011 | 91.02 ± 0.11 |
| (나) pop f-LIF | 확정 | 0.2958 ± 0.0043 | 0.4277 ± 0.0047 | 0.1761 ± 0.0008 | 0.4029 ± 0.0014 | 91.00 ± 0.36 |

확정 설정(고르기는 validation만, seed 42; 18:05 항목): ETTh2 / ETTm2 / MIT-BIH 순서로 Spikformer(DE) lr 0.00025, batch 32, warmup 1 / batch 32 / lr 0.02, batch 256; 기준 pop LIF warmup 1 / batch 32, warmup 1 / warmup 없음; 기준 pop f-LIF lr 0.00025, batch 32, warmup 1 / 지금 유지 / lr 0.005, batch 256, warmup 없음; (나) pop LIF lr 0.001, batch 128 / batch 32, warmup 1 / lr 0.02, batch 1024, warmup 없음; (나) pop f-LIF lr 0.001 / lr 0.00025, batch 32 / lr 0.005, batch 256, warmup 없음.

### 판정 (사전 규칙; ETT는 12쌍의 test MSE 비율, MIT-BIH는 seed별 macro-F1 차이)

| 비교 | ETT R % (12쌍 중 A가 낮은 쌍) | ETT 판정 | MIT-BIH d %p (42 / 7 / 2026), 평균 | MIT-BIH 판정 | energy A/B (ETT / MIT-BIH) |
|---|---|---|---|---|---|
| T Spikformer(DE) 확정 − 지금 | −0.33 (9/12) | 차이 없음 | −0.61 / −0.19 / +0.69, −0.04 | 차이 없음 | 1.00 / 0.90 |
| T 기준 pop LIF | −0.00 (7/12) | 차이 없음 | −0.19 / +1.16 / −0.78, +0.06 | 차이 없음 | 1.00 / 0.94 |
| T (나) pop LIF | +0.14 (8/12) | 차이 없음 | −0.27 / −0.69 / −1.05, −0.67 | **나쁨** | 0.99 / 0.92 |
| T 기준 pop f-LIF | −0.37 (5/12; ETTm2는 바뀌지 않음) | 차이 없음 | −0.54 / +0.00 / +0.44, −0.03 | 차이 없음 | 1.00 / 0.95 |
| T (나) pop f-LIF | +0.51 (5/12) | 차이 없음 | +0.14 / +0.11 / −0.32, −0.02 | 차이 없음 | 0.99 / 0.97 |
| S1 pop LIF (나) − 기준, 확정 | +0.43 (7/12) | 차이 없음 | −0.36 / −1.40 / −0.21, −0.66 | **나쁨** | 0.63 / 0.61 |
| S1 pop f-LIF (나) − 기준, 확정 | +1.18 (6/12) | 차이 없음 | +0.15 / −0.50 / −1.26, −0.54 | **나쁨** | 0.70 / 0.65 |
| S2 pop LIF 기준 − Spikformer(DE) | −0.22 (10/12) | 차이 없음 | +0.45 / +1.02 / −0.62, +0.29 | 차이 없음 | 1.24 / 1.31 |
| S2 pop f-LIF 기준 − Spikformer(DE) | −0.39 (9/12) | 차이 없음 | +0.29 / +0.56 / +0.28, +0.37 | 차이 없음 | 1.50 / 1.45 |
| S2 pop LIF (나) − Spikformer(DE) | +0.20 (7/12) | 차이 없음 | +0.09 / −0.38 / −0.83, −0.37 | 차이 없음 | 0.79 / 0.79 |
| S2 pop f-LIF (나) − Spikformer(DE) | +0.78 (5/12) | 차이 없음 | +0.44 / +0.05 / −0.98, −0.16 | 차이 없음 | 1.05 / 0.94 |

- S2 종합(`summarize_sde.overall`): 기준 pop LIF weak(방향만), 기준 pop f-LIF weak(방향만), (나) pop LIF 지지 안 됨, (나) pop f-LIF 지지 안 됨.
- **권고 (사전 규칙):** S1에 "나쁨"이 있으므로 기준 유지. "나쁨"이 두 neuron 모두에 있어 neuron 한정 후보는 없다.
- 참고(지금 설정끼리, 4-2와 같은 값): 기준 − Spikformer(DE) ETT −0.55 / −0.35 %, MIT-BIH +0.18 / +0.37 %p; (나) − Spikformer(DE) ETT −0.26 / −0.06 %, MIT-BIH +0.26 / −0.18 %p. 조정 뒤 기준의 앞섬은 pop LIF ETT에서 줄었고(−0.55 → −0.22 %) 나머지는 거의 같다.

### 보고 전용

- energy(µJ, ETT 네 칸 평균 / MIT-BIH; 확정): Spikformer(DE) 10.67 / 8.27, 기준 pop LIF 13.26 / 10.81, 기준 pop f-LIF 16.05 / 12.03, (나) pop LIF 8.44 / 6.57, (나) pop f-LIF 11.27 / 7.81. Spikformer(DE)의 MIT-BIH energy는 조정 뒤 0.90배가 됐다(9.18 → 8.27).
- 발화율, MIT-BIH accuracy(98.27–98.42 %), ETT epoch 수(11–17), run 시간, 18조합 validation 표 전부: `classification/results/flif-v1-r2-summary.md`.
- ETT best checkpoint가 epoch 0인 run: 확정 설정에서 model별 12 run 중 1–3개.

### 점검

- RESULT: ETT 54/54, MIT-BIH 15/15, SKIP 0, `DONE(rc=0)` 69. 확정 run의 sha는 `baa782c76` 하나다.
- seed 42 ETT 확정 run 18개가 찾기 run과 test MSE / MAE / 가장 좋은 validation까지 정확히 같다(18/18; 학습이 bit 단위로 재현된다). GPU를 다른 대화와 함께 쓴 것은 결과를 바꾸지 않았다.
- energy 재계산 54 run: 기록된 test MSE 재현, "all checks passed".
- `summarize_r2.py`의 멈춤 점검(모든 줄에 `select_r2.check_row`: 조합 값, 폴더 tag, 범위 1 / 위치 bias 끔 / SpikeDE 설정; seed당 한 줄; 확정 파일 줄 수와 SKIP; sha 하나; energy 재계산 존재)을 모두 통과해 표가 만들어졌다.
- 되살린 찾기 단계 5줄은 고르기에만 쓰였고 판정(test)에는 쓰이지 않는다.

### 환경과 명령

- 서버 GPU 4 × NVIDIA RTX A6000, conda env `snn_recall`, `LD_LIBRARY_PATH=/home/yschoi/.conda/envs/snn_recall/lib`. 데이터와 분할은 22:37 항목과 같다(ETTh2 / ETTm2 입력 96, 표준 분할; MIT-BIH 기존 train / test, 확정 run은 학습 데이터 전부로 학습).
- 확정(NSMT/): `tmux new-session -d -s flif_r2f "bash nsmt_flif_v1/classification/scripts/r2_final.sh 0,1,2,3,0,1,2,3"` — 18:07:30 시작, 22:01:30 끝.
- pool log(`classification/results/flif-v1-r2-pool.log`, 로컬) 1–1744행을 찾기 suite 두 개의, 1745–2043행을 확정 suite 두 개의 `pool_runs.txt`로 복사했다.
- classification/: `python energy_recount_ett.py --suite flif-v1-ett-r2f --device cuda:0`, `python summarize_r2.py`.
- 사후 상관(사전 고정 아님): `results/flif-v1-r2-selected.json`의 MIT-BIH 표와 찾기 suite의 ETT 줄로 scratchpad에서 계산했다(Spearman, scipy). 저장소에 script는 넣지 않았다.
- seed 42 / 7 / 2026.

### 산출물

- Git: `forecasting/results/flif-v1-ett-r2f/{raw.txt,pool_runs.txt,energy_recount.csv}`, `classification/results/flif-v1-mitbih-r2f/{raw.txt,pool_runs.txt}`, `forecasting/results/flif-v1-ett-r2s/pool_runs.txt`, `classification/results/flif-v1-mitbih-r2s/pool_runs.txt`, `classification/results/flif-v1-r2-summary.md`.
- 로컬만: run 폴더 `forecasting/log/flif-v1-ett-r2f/`, `classification/log/flif-v1-mitbih-r2f/`(checkpoint, TensorBoard event), pool log, 대기열 파일.

### 한계

- seed 3개다. 고르기는 seed 42 하나의 validation으로 했고, 위 사후 상관이 보여주듯 이 범위의 조합 차이는 그 validation으로 거의 가려지지 않는다.
- 격자는 세 값씩이고, 바뀐 lr / batch는 모두 격자 끝 값이다. 사전 규칙대로 범위를 넓히지 않았다.
- weight decay, epoch 수, 조기 중단 등 다른 학습 설정은 보지 않았다.

### not run

- 격자 밖 값(범위 넓히기), seed 여러 개로 고르기, 다른 학습 설정.
- aux 본 시험(닫힘), CinC, 이상 탐지.

### 결론

- 이 범위의 learning rate / batch / warmup은 test 결과를 바꾸는 손잡이가 아니다. 지금 설정(NSMT 논문 값)과 고른 설정 사이에 "좋음"은 하나도 없고, 고른 설정이 나빠진 곳이 하나 있다.
- 사전 규칙의 권고는 기준 유지다. 다만 pop LIF의 S1 "나쁨"은 test로 옮겨가지 않은 설정 선택에서 생겼다(지금 설정끼리는 "차이 없음"). pop f-LIF의 "나쁨"은 두 설정 모두에서 나왔다.
- 사용자 목표에 비추면: 기준은 정확도에서 Spikformer(DE)보다 방향만 낫고(weak) energy가 1.24–1.50배다. (나) pop LIF는 energy 0.79배지만 정확도는 "지지 안 됨"(확정) / weak(지금 설정)으로, 설정 선택에 따라 방향이 바뀌는 수준이다. 구조와 이후 쓸 설정(지금 / 확정)은 사용자가 정한다.

### Git

- 이 항목과 결과 파일을 하나의 commit으로 묶고 tag `exp/nsmt-flif-neo-20261124-r2`를 단다(이 commit은 tag로 가리킨다). `exp/nsmt-flif-neo`와 그 tag만 push 한다.

---

## 2026-11-26 00:30 KST — 논의 기록 + 문헌 조사 (학습 없음, 코드 변경 없음): 논문 방향 논의(11-25)와 사용자 결정, 그리고 "순서와 과거 축적이 중요한 시계열 과제" 후보 조사 — 발표된 근거로 세 조건(순서·축적 입증, 신뢰할 baseline, 작은 model 도달 가능)을 모두 만족하는 benchmark는 찾지 못했다

**목적:** range 2 결과(11-24 22:09) 뒤의 사용자 질문에 답한 내용과 사용자 결정을 남긴다. 그리고 사용자 요청(11-25, "CinC 말고 순서가 중요하고 과거 정보와의 축적이 중요한 task 혹은 benchmark를 신뢰도 높은 문헌 기준으로 검토")의 조사 결과를 기록한다.

**branch / 기준 commit:** `exp/nsmt-flif-neo`, HEAD `3a97760dc`. 학습·코드 변경 없음. 도는 pool 없음.

### 내 실수

- 조사 담당에게 준 요청문에 CinC 점수를 "네 class macro-F1 약 66 %"라고 잘못 적었다. 기록(11-01)의 66–68 %는 대회 공식 점수(Normal·AF·Other F1 평균, 5-fold)이고, 네 class macro-F1은 61.39 / 62.36 / 62.27이다. classification 노트의 "격차 4–10점" 추론은 이 잘못된 전제 위에 있다. 보고서는 기록의 값으로 다시 계산했다(격차 약 7–12점).

### 11-25 논의 요약 (분석만, 새 실험 없음)

1. **(나)를 택할 경우:** Spikformer(DE) 비교는 main 표에서 빼도 되지만 ablation으로는 남기기를 권했다. NSMT 논문의 "저주파 기억"과 "Memory Replay(attention)" 주장은 (나)에 없으므로 유지할 수 없다.
2. **(나) 주장만으로 설득력 있는 논문이 되는가:** 어렵다고 답했다. ETT 4칸 평균 MSE가 (나) pop LIF 0.3232로 SpikF 0.3215, NSMT 논문 0.3178, SpkMixer 0.3205(다른 workstream)보다 높다. T = N은 "쓰인다"는 증거만 있고 "도움이 된다"는 증거가 없다. energy 이득은 같은 틀 대비 0.79배뿐이다. 가까운 선행 연구(DMP, SpikF, SpikeRNN)가 있다.
3. **원 NSMT 유지:** 결과표는 가장 강하지만(16칸 0.3644 / 0.3788, SpikF 0.3700 / 0.3819), 11-05 점검에서 확인되지 않은 주장(Neocortex 기억, Table 8, Table 9, F1 91.91, Table 7 서술)은 그대로 낼 수 없다고 답했다.
4. **사용자 (11-25):** "주 contribution은 Neocortex network"이고, hippo-only에서 정확도 대부분이 나오는 것이 크리티컬하다. → ETT·MIT-BIH에서는 시험한 모든 구조에서 Neocortex가 정확도를 올리지 못했고, 도움이 된 곳은 CinC뿐(11-01, 11-03)이라고 답했다.

### 사용자 결정 (11-25)

- CinC는 발표된 baseline이 우리 결과보다 너무 높아 main result로 두기 어렵다. 다른 과제를 문헌으로 검토한다(이 항목).
- **query form과 key/value form을 둘 다 해 보고, 의도(Neocortex가 contribution이 되는 것)에 맞는 구조를 고른다.** 과제가 정해진 뒤 사전 고정한다. 아직 실험하지 않았다.

### 문헌 조사

- 방법: 네 갈래를 동시에 조사했다(SNN sequence benchmark / 긴 시계열 classification / forecasting·regression·anomaly detection / 순서 입증 방법). 노트 4개는 `NSMT/research_notes/순서와 축적이 중요한 시계열 과제 후보/`(영어), 보고서는 `NSMT/reports/순서와 축적이 중요한 시계열 과제 후보.md`(한국어)다. 11-11 보고서 `SNN 장기 기억 과제 재검토`를 이어받았다.
- 수치는 조사 담당이 원문 표에서 읽은 값이다. 나는 보고서의 CinC 수치(65.74 / 67.73 / 67.58, 61.39 / 62.36 / 62.27)만 이 log와 대조했다. 다른 논문 수치는 내가 원문으로 다시 확인하지 않았다. review 내용은 자동 요약이라 인용 전에 원문 확인이 필요하다.

**요점:**

- 실제 시계열 dataset에서 "표본마다 순서를 섞어 다시 학습하면 떨어진다"를 보인 심사 통과 논문을 찾지 못했다. 발표된 근거는 대부분 "과거를 더 보면 좋아진다"(축적)까지다.
- recurrent SNN 문헌에서는 입력 한 step = spiking step 하나가 이미 기본이다(NSA IJCAI 2025; Ma 외 IEEE TNNLS 2026). T = N은 Spikformer식 model과 견줄 때만 새롭다. 비교 상대에 state를 나르는 SNN이 필요하다.
- CinC 2017: 80 %대(0.825–0.831)는 ensemble·feature 묶음의 hidden test 공식 점수다. 단일 deep network의 5-fold 값은 74.6–79.2(Zihlmann 외)다. 같은 조건의 격차는 약 7–12점이다(뺄셈). SNN baseline은 accuracy로만 있다.
- ETT: 가까운 순서와 주기만 쓰이고 순서는 flat head가 읽는다는 문헌 근거가 있다(Zeng 외 AAAI 2023; Liang 외 arXiv). 11-20 결과와 같은 방향이다. anomaly detection은 TSB-AD에서 PCA가 신경망과 같은 점수라 순서 근거로 쓸 수 없다.
- 입증 방법: 섞어서 **재학습**이 받아들여지는 시험이다(ROAR NeurIPS 2019; TRN ECCV 2018). 순서(shuffle 재학습), 긴 context(잘라내기), 축적(memory-less control)을 따로 보인다. 지연 XOR은 두 값을 바꿔도 답이 같아 축적만 보인다. "positional encoding을 준 attention이 격차를 메우는가"가 주장의 모양을 정한다.
- 확인 시험을 먼저 돌릴 순서(보고서의 추론): 1 Google Speech Commands, 2 Sleep-EDF 수면 단계, 3 WISDM-HAR / OpenBMI EEG-MI(NSA 설정), 4 Electricity look-back 96 → 336, 5 CinC(공식 점수로 재보고, 보조). 함께 둘 것: 순서를 바꾸면 답이 뒤집히는 구성 과제, QTDB, PS-MNIST / sequential CIFAR.
- 추천하지 않음: UEA의 긴 dataset(EigenWorms 포함), PTB-XL·CPSC 2018·Chapman, CHB-MIT, UCI-HAR류, anomaly detection benchmark(순서 근거로), Metr-la·Pems-bay, Exchange·ILI, C-MAPSS. PPG-DaLiA는 보류 유지, event dataset은 제외 유지.

### 한계

- 순위는 발표된 근거로 "만족이 확인된 순서"가 아니다. 어느 후보도 순서 요구가 확인되지 않았다.
- 조사 담당이 원문을 읽지 못한 항목이 보고서의 "조사로 확인하지 못한 것" 표(15행)에 있다.

### not run

- 실험 전체. 후보 과제의 확인 시험(shuffle 재학습, 순서를 못 보는 baseline, memory-less control), query form 대 key/value form 비교.

### 결론

- 과제 선택과 주장의 모양은 사용자가 정한다. 정해지면 두 결합 형태의 비교를 포함해 사전 고정 항목을 쓴다.

### Git

- 이 항목, 보고서, 노트 4개를 하나의 commit으로 묶는다(학습이 없어 tag는 달지 않는다). `exp/nsmt-flif-neo`만 push 한다.

## 2026-11-26 17:06 KST — 사용자 결정 기록 + 측정 (학습 없음): 과제 조건을 (A) 긴 시간 축적 / (B) 시간 순서로 정함, Speech Commands · Sleep-EDF의 "순서가 필요한가" 확인 시험을 하기로 함; MIT-BIH가 순서 과제인지 검토(지금 형태로는 근거 없음), PPT(ICLR 2025) 검토와 ACF-CoS 측정(우리 dataset 0.32–0.60, 백색잡음 0.30 — 과제를 가르지 못함)

**목적:** 11-26 사용자 메시지에 답하고, 확인 시험 계획 초안을 만든다. 학습은 없다. 확인 시험은 사용자 승인 뒤에 사전 고정한다.

**branch / 기준 commit:** `exp/nsmt-flif-neo`, 기준 `6cbafbd06`.

### 사용자 메시지 (11-26, 요지)

1. recurrent SNN 논문은 대부분 spatio-temporal task용이고, 순수 time-series dataset을 다루는 논문은 드물다.
2. `papers/ICLR-2025-ppt-patch-order-do-matters-in-time-series-pretext-task-Paper-Conference.pdf`(PPT)는 patch 순서가 중요한 dataset을 정의하고 pretext task를 제안한다. 참고하기 좋다.
3. **찾을 과제는 (A) 더 긴 시간 축적이 필요한 task/dataset, (B) 시간 순서가 중요한 task/dataset이다.** 둘 다 찾으면 좋고, 아니면 (A) 또는 (B)로 진행한다. **그 일환으로 Speech Commands와 Sleep-EDF에서 "순서가 필요한 과제인지" 확인한다.**
4. MIT-BIH도 심장박동의 기본 파형이 중요하니 순서가 중요한 dataset으로 볼 수 있지 않은가. 근거가 충분하면 단일 dataset으로도 논문을 쓸 수 있다(사용자 설명: 전처리가 P, QRS complex, T, (U)를 detection하고 그것을 기준으로 sample을 만든다).

### 확인한 것 1 — MIT-BIH 전처리 (원문 + 데이터)

- 우리(와 NSMT 논문)가 쓰는 MIT-BIH는 Kachuee et al. 2018 [NSMT 논문 참고문헌 19]의 beat dataset이다. 원문(arXiv 1805.00794, Section III-A의 7단계 목록, pdftotext로 읽음): 10 s 창으로 자름 → 0–1 정규화 → 1차 미분 zero-crossing으로 극대점 → **정규화 값 0.9 문턱으로 R-peak 후보** → R-R 간격의 중앙값 = T → **각 R-peak에서 길이 1.2T를 잘라냄** → 0으로 채워 고정 길이. 원문: "we have not used any form of filtering or any processing that makes any assumption about the signal morphology". **P, T, QRS 시작/끝은 찾지 않는다.** 125 Hz, 187점.
- 데이터 확인(`5class_mitbih_test_3_187.csv`, 32,833 beat): 첫 점이 0.8 이상인 beat 86.4 %(R-peak에서 시작), 0이 아닌 길이의 중앙값 108점(나머지 79점, 약 42 %는 0 채움; 5–95 백분위 72–165점).
- 그래서 한 sample에는 R-peak 뒤의 QRS 나머지, ST-T, **다음 beat의 P파**(다음 R-peak가 일찍 오면 그것까지)가 들어 있다. **그 beat 자신의 P파와 그 앞 R-R 간격은 sample에 없다.**
- 사용자 설명(P, QRS, T, U를 찾아 sample을 만든다)은 이 dataset에는 맞지 않는다.
- 참고: `nsmt_base/classification/ECG/data/denoise_patient_mitbih_{train,test}_{180,250,360,400,500}.csv`가 있다(train 50,084 / test 49,477 beat, label 0–4). 환자 단위 분할처럼 보이지만 만든 code나 출처 기록이 없다. 쓰지 않는다.

### 확인한 것 2 — MIT-BIH에 대한 우리 근거 (기존 기록 다시 읽음)

- 11-19 22:12 항목(bias 끔 시험, MIT-BIH token = patch 32, stride 16, 11개): Spikformer(DE) bias 켬 91.94 ± 0.49, **bias 끔(token 순서를 전혀 못 봄, 평균 head) 91.27 ± 0.16** → 순서를 빼고 다시 학습한 손해 −0.67 %p(3 seed 모두 음수). 기준 pop LIF / pop f-LIF(bias 끔, Neocortex T = N) 91.51 / 91.41, Spikformer(DE) 대비 +0.24 / +0.14 %p("차이 없음").
- 같은 항목 사후 측정: test에서 token 순서를 섞으면 bias 켬 Spikformer(DE) −19.91 %p(11-20 무작위 섞기 −26.54), 기준 model −8.54 / −6.09 %p. **model이 순서에 기대는 정도는 크지만, 순서가 주는 점수는 0.67 %p 안쪽이다.**
- 판단: 파형의 순서는 분명히 있지만 대부분 token 하나(256 ms) 안에 있고, patch embedding이 이미 잡는다. token 사이 순서의 값어치는 1 %p 미만이다. **지금 형태의 MIT-BIH로 "순서가 필요한 과제"를 주장할 근거는 없다.**
- 가능성이 있는 변형(추론, 아직 문헌 확인 안 함): 환자 단위 분할(de Chazal et al. 2004의 DS1/DS2) + 앞 beat들을 함께 넣는 입력. 이 설정에서는 지금 sample에 없는 정보(앞 R-R 간격, 그 beat의 P파, 그 환자의 평소 리듬)가 과거 축적과 순서의 문제가 된다. de Chazal 2004는 R-R 간격 특징(앞/뒤 R-R, 평균 R-R)을 쓴다. 위험: 지금의 MIT-BIH SNN baseline은 모두 무작위 beat 분할이라 비교 대상이 바뀐다. 환자 단위 분할의 SNN 결과가 있는지 모른다.

### 확인한 것 3 — PPT 논문 (원문 pdftotext + 저자 공개 code)

- 순서의 정의(Def. 3.1): 판별 함수가 patch 열과 그 순열을 구별할 수 있으면 순서가 있다.
- model 쪽 순서 시험은 **test에서만** 섞는 방식이다(Table 3, γ = 40). 다시 학습하지 않는다. 지도 학습 PatchTST / PITS의 정상 → 섞은 test 정확도: SleepEEG 61.6 → 58.5(−3.0 %p) / 55.4 → 55.1(−0.3 %p); PTB ECG 78.6 → 76.3(−2.3) / 82.0 → 71.6(−10.4); Gilon HAR 91.6 → 88.8(−2.8) / 91.6 → 85.3(−6.3).
- **PPT의 Sleep EEG는 TF-C(Zhang et al. 2022) 전처리본이다: 371,055개 × 178점, 1 channel, 5 class(App. E Table 6).** 표준 30 s epoch 수면 단계 분류가 아니고 정확도도 60 %대다. 그 짧은 조각 안의 순서는 약하다(위 −3.0 / −0.3 %p).
- ACF-CoS(Sec. 4, Eq. 4): 1 − cos(원 신호의 autocorrelation, patch를 섞은 신호의 autocorrelation). 24개 UEA 과제에서 PPT 이득 비율과의 OLS R² = 0.225(p = 0.019, App. L Table 15).
- **ACF-CoS 기준점 문제(저자 공개 notebook `github.com/eai-lab/PPT/minimal_implementation_for_acf_cos.ipynb`, 11-26 읽음):**
  - 백색잡음 칸은 "섞은" autocorrelation을 섞지 않은 원 신호에서 계산한다(`permute_acf = autocorrelation(sample_gaussian_noise)`). 그래서 0.000이 나온다(논문 0.001). 같은 함수로 실제로 섞으면 0.265다(T 100, patch 5, 10번 교환, 2,000번 평균).
  - 계단 함수 칸(50계단 × 10점, patch 10)은 재현된다: 그 칸의 순열 하나로 0.9279(우리 `acf()`도 같은 순열로 0.9279). 무작위 순열 2,000개 평균은 0.820(범위 0.154–0.964).
  - 즉 ACF-CoS의 잡음 수준은 0이 아니라 약 0.27–0.30이다.

### 측정 — 우리 dataset의 ACF-CoS (`acf_cos.py`, 학습 없음)

- 실행: `cd NSMT/nsmt_flif_v1/classification && python acf_cos.py` (seed 0, 표본 4,000). 출력 `results/acf-cos-20261126/acf_cos.txt`.
- 정의: 공개 notebook과 같다(평균을 뺀 autocorrelation, lag 0..T−1, cosine). patch 크기 T // 10, T // 20, T // 40의 평균. 매 표본 무작위 순열.

| 대상 | ACF-CoS |
|---|---|
| 백색잡음 (T 512, 실제로 섞음) | 0.301 |
| 계단 함수 (notebook 구성, 무작위 순열 평균) | 0.817 |
| 단일 계단 (T 512) | 0.703 |
| MIT-BIH beat 187점 (model이 보는 그대로) | 0.480 |
| MIT-BIH, 0 채움 없는 앞 71점 | 0.320 |
| CinC 2017, 가운데 30 s (3,750점) | 0.464 |
| ETTh2 / ETTm2 입력 96 (channel마다) | 0.454 / 0.514 |

- 읽기: 모두 잡음 수준(0.30)과 계단(0.82) 사이다. **ETT는 body의 순서 몫이 1 % 안쪽으로 측정됐는데(11-20), ACF-CoS는 MIT-BIH, CinC와 비슷하거나 높다.** MIT-BIH는 0 채움을 빼면 잡음 수준이다. ACF-CoS는 신호의 성질이지 label이 순서에 달렸는지가 아니어서, 우리 과제를 가르는 기준으로 쓸 수 없다. 보고용 서술 값으로만 쓴다.

### 답변 요지 (사용자에게)

- (1) 대체로 동의. 다만 Speech Commands는 recurrent SNN의 대표 benchmark라, main으로 쓰면 비교 상대가 recurrent SNN(95–96 %대)이 되고 T = N의 새로움 주장이 약해진다. Sleep-EDF와 MIT-BIH는 순수 time series 쪽이다.
- (3) (A) / (B) 틀에 동의. 두 가지를 더한다: 기대는 정도(test에서 섞기, PPT 방식)와 필요(섞어서 다시 학습)를 구분한다 — MIT-BIH가 그 차이를 보여 준다. 순서가 필요한 정도는 token 크기에 달려 있으므로 token 크기를 PPT 규칙(표본당 10–40개)으로 미리 정한다.
- (4) 위 확인 1, 2.

### 확인 시험 계획 초안 (사용자 승인 대기 — 사전 고정 아님)

- 진단용 reference model(결과표 baseline이 아님): GRU(순서를 구조로 봄)와 PatchTST식 Transformer(학습되는 위치 embedding, PPT의 기준 model 계열).
- (B) 순서: 정상 순서로 학습 vs 표본마다 token을 무작위로 섞어 학습·평가(매번 새 순열). 차이 = 순서의 값어치.
- (A) 축적: 입력 길이를 줄여 학습(Speech Commands 가운데 k token, Sleep-EDF 앞 epoch 수 L = 1 / 4 / 16).
- Speech Commands v0.02, 35단어, 공식 분할, log-mel 40 × 101 frame, token 4 frame(40 ms) → 25개, seed 3개, 정확도.
- Sleep-EDF-20(Fpz-Cz, 100 Hz, 30 s epoch, 5 class, DeepSleepNet 전처리), 환자 단위 5-fold, macro-F1과 정확도. 두 수준: epoch 하나 안(token 1 s → 30개; PPT와 비교 가능), epoch 사이(앞 L − 1개 epoch + 대상 epoch, 대상은 마지막에 고정하고 앞 epoch만 섞음).
- MIT-BIH(지금 형태)를 같은 잣대로 함께 잰다(token 17점 → 11개). 이미 약하다고 알려진 경우라 시험의 눈금 확인용이다.
- 판정 문턱(초안): 순서 값어치 ≥ 3 %p이고 seed/fold 모두 양수 = 강함, 1–3 %p = 중간, 그 밖 = 약함. 축적: 전체 − 가장 짧은 입력 ≥ 2 %p이고 일관 = 필요.
- 보고만: PPT 방식(test에서만 섞기) 하락, ACF-CoS.
- 규모(초안): 작은 DNN run 약 80개. 우리 SNN model은 과제를 정한 뒤 구조 비교(query form vs key/value form, pop LIF / pop f-LIF) 단계에서 들어간다.

### 진행 중 (학습 아님)

- 공개 data 내려받기를 시작했다(사용자가 확인하자고 한 두 dataset): Sleep-EDF-20(PhysioNet `sleep-edfx/1.0.0/sleep-cassette`, subject 0–19, PSG 39 + hypnogram 39, 목록 `dataset/sleep_edf20/FILES.txt`, 검증용 `SHA256SUMS_all.txt`)과 Speech Commands v0.02(2,428,923,189 byte, 서버 md5 `a3TzkBIUyywpNOmBloKYNQ==`). 위치 `nsmt_flif_v1/classification/dataset/`(Git 제외). 끝나면 checksum을 확인한다.

### 한계

- MIT-BIH 판단은 bias 켬/끔 Spikformer(DE)와 기준 model의 기존 run(3 seed, token 11개)에 기댄다. 표본마다 섞어 다시 학습하는 시험은 MIT-BIH에서 아직 안 했다.
- 환자 단위 분할 MIT-BIH에 대한 문헌(특히 SNN 결과)은 확인하지 않았다.
- ACF-CoS의 dataset 수준 계산 code는 저자가 공개하지 않았다(notebook은 두 기준점만). 우리 구현은 notebook의 함수와 같지만, 논문 Table 13의 수치를 재현했는지는 확인할 수 없다.

### not run

- 확인 시험 전부(사용자 승인 전), Speech Commands / Sleep-EDF의 ACF-CoS(내려받기 중), 환자 단위 MIT-BIH 문헌 조사.

### Git

- 이 항목과 `acf_cos.py`, `results/acf-cos-20261126/acf_cos.txt`를 하나의 commit으로 묶는다(학습이 없어 tag는 달지 않는다). `exp/nsmt-flif-neo`만 push 한다.

## 2026-11-26 17:28 KST — 사용자 결정 기록 + 사전 고정 + 구현 (학습 전): 순서 / 축적 확인 시험 — Speech Commands, Sleep-EDF-20(epoch 안 / epoch 사이), MIT-BIH(눈금 확인)에서 진단용 reference model(GRU, PatchTST식 Transformer)을 정상 순서와 token을 섞은 순서로 학습해 비교한다(80 run). data 검증 통과(Sleep-EDF class 개수와 Speech Commands 분할 개수가 발표값과 정확히 같음), 점검 30/30, smoke 14/14

**사용자 결정 (11-26, 원문 요지):** "1. 진행" — 17:06 항목의 확인 시험 계획 초안을 승인. "2. MIT-BIH 환자 단위 분할 + 앞 beat 입력이 선행 연구가 있는 방법이야? 단순 환자 단위 분할만 존재하는 것으로 알고 있는데 우선 선행 연구의 문헌들을 찾아보는 것이 좋겠어." "3. PPT에서는 순서를 섞어서 training을 하지는 않았어?"

**3번 답 (PPT 원문 다시 확인):** PPT는 섞은 patch 열을 학습에 쓴다. 다만 보조 손실(consistency: 원 순서 vs 강하게 섞은 순서를 맞히기, contrastive: 약하게 vs 강하게 섞은 것 구별)에만 쓰고, 분류기(CE)는 원 순서로만 학습한다. App. F: "the permuted sets were used to calculate the consistency and contrastive losses, but no logits from the patch sequences were directly penalized". 순서 시험(Table 3 "Permuted")은 "a previously unseen, strongly permuted (γ = 40) test set"이다. **섞은 data로 분류기를 학습해 정확도를 비교하는 시험은 없다.** 17:06 항목의 "test에서만 섞는다"는 순서 시험에 대해서는 맞지만, 섞은 열이 학습(보조 손실)에 쓰인다는 점을 빠뜨렸다.

**2번:** MIT-BIH 환자 단위 분할 + beat 문맥의 선행 연구 조사를 시작했다(학습 없음; 조사 세 갈래: 문맥을 쓰는 방법과 그 ablation, 환자 단위 분할 규약과 baseline, SNN의 환자 단위 결과). 결과는 따로 기록한다.

**branch / 기준 commit:** `exp/nsmt-flif-neo`, 기준 `6ac3e9102`.

### 목적

과제의 성질을 잰다: (B) token의 순서가 필요한가, (A) 긴 입력(축적)이 필요한가. 우리 SNN model의 성능 비교가 아니다. 통과한 과제에서만 구조 비교(query form vs key/value form × pop LIF / pop f-LIF)를 한다(사용자 결정 11-25).

### data (모두 `nsmt_flif_v1/classification/dataset/`, Git 제외)

- **Speech Commands v0.02** (Warden 2018): `download.tensorflow.org/data/speech_commands_v0.02.tar.gz`, 2,428,923,189 byte, md5(base64) `a3TzkBIUyywpNOmBloKYNQ==` = 서버 값. 35단어, 공식 `validation_list.txt` / `testing_list.txt`, 나머지가 학습. **개수 84,843 / 9,981 / 11,005 = 발표값.** 1 s(16 kHz)로 자르거나 0 채움, log-mel 40 band, 창 25 ms(400), hop 10 ms(160), 101 frame → 마지막 frame 버림 → 40 × 100. 학습 clip으로 band마다 평균 / 표준편차 정규화. cache `speech_commands/sc35_logmel40.npz`(float16).
- **Sleep-EDF-20** (Kemp et al. 2000; PhysioNet `sleep-edfx/1.0.0/sleep-cassette`, subject 0–19, 39 night): PSG 39 + hypnogram 39 = 78 file, **SHA256 78/78 일치**(`SHA256SUMS_20.txt`). EEG Fpz-Cz, 100 Hz, 30 s epoch. label은 DeepSleepNet(`prepare_physionet.py`) 규칙: W / 1 / 2 / 3 / 4 / R → W / N1 / N2 / N3 / N3 / REM, `Sleep stage ?`·`Movement time` 제거 뒤 첫 non-W 30분 전부터 마지막 non-W 30분 뒤까지(남은 epoch 기준 60개). **target 개수 W 8,285 / N1 2,804 / N2 17,799 / N3 5,703 / REM 7,717 = 42,308, 발표값(DeepSleepNet / AttnSleep 논문의 Sleep-EDF-20 Fpz-Cz)과 정확히 같다.** EDF reader는 직접 썼다(`oc_data.read_edf`; 환경에 pyedflib / mne 없음). 문맥 epoch는 같은 night의 바로 앞 원 epoch들(label과 무관)이고, night마다 첫 target 앞 15개를 남겨 모든 L에서 target 집합이 같다. cache `sleep_edf20/sleepedf20_fpzcz.npz`. 분할: subject 5-fold(fold f의 test = subject 4f..4f+3, validation = 다음 두 subject(순환), 나머지 14 = 학습). 정규화: 학습 target epoch의 전체 평균 / 표준편차.
- **MIT-BIH** (Kachuee et al. 2018 beat, 지금까지 쓴 파일): train_7 76,612 / test_3 32,833, validation = train의 class별 10 %(seed 0).

### token (PPT 규칙: 표본당 10–40개; SLEEPCTX는 epoch 하나가 token)

| 수준 | 입력 | token | 지표 |
|---|---|---|---|
| SC | log-mel 40 × 100 | 4 frame(40 ms) × 40 band = 160값, 25개 | 정확도 |
| MITBIH | 187점 | 17점, 11개 | macro-F1 |
| SLEEPIN (epoch 안) | 30 s epoch 하나 | 1 s(100점), 30개 | macro-F1 (정확도 보고) |
| SLEEPCTX (epoch 사이) | 대상 epoch + 앞 L − 1개 epoch | 30 s epoch(3,000점), L개 | macro-F1 (정확도 보고) |

### model (진단용; 결과표 baseline이 아님)

- token encoder: SC / MITBIH는 MLP(Linear-GELU-Linear-LayerNorm, 128), SLEEPIN은 1 s용 작은 CNN(3 conv, 평균 pooling), SLEEPCTX는 TinySleepNet(Supratak & Guo 2020)식 30 s CNN(conv 128 × k50 s6, maxpool 8, 3 conv k8, maxpool 4, flatten, Linear 128).
- `gru`: 2층 단방향 GRU(128), 마지막 step을 읽음(순서를 구조로 봄).
- `tf`: 2층 Transformer encoder(128, 4 head, pre-norm, FF 256) + 학습되는 절대 위치 embedding, token 평균(SLEEPCTX는 마지막 token = 대상 epoch)을 읽음.

### 조건 (`order_check.py`)

- `orig`: 원 순서. `shuf`: 표본마다, 뽑을 때마다 새 무작위 순열(학습, validation, test 모두; 평가 순열은 고정 seed 12345). token 자체는 그대로. SLEEPCTX는 앞 epoch만 섞고 대상 epoch는 마지막에 둔다.
- (A): SC `_k10` / `_k5` = 가운데 10 / 5 token(0.4 / 0.2 s; 가운데 시작 (25 − k) // 2), SLEEPCTX `_L16` / `_L4` / `_L1`(앞 7.5분 / 1.5분 / 없음).
- 보고만: `orig`로 학습한 model을 섞은 test로 5번 평가(PPT의 "Permuted" 방식).

### 학습

AdamW lr 1e-3, weight decay 1e-2, 1 epoch 선형 warm-up 뒤 cosine으로 0(step마다), batch 256(SLEEPCTX 64), 30 epoch, CE(class 가중 없음), gradient clip 1.0. 매 epoch validation, 최고 validation epoch(SC 정확도, 나머지 macro-F1)의 model로 test 1번. seed: SC / MITBIH 42 / 7 / 2026, SLEEP* fold 0–4 × seed 42.

### run (80개)

| 수준 | 조건 | 반복 | run |
|---|---|---|---|
| SLEEPCTX | gru / tf × orig / shuf (L16), gru orig L4, gru orig L1 | fold 5 | 30 |
| SLEEPIN | gru / tf × orig / shuf | fold 5 | 20 |
| SC | gru / tf × orig / shuf, gru orig k5, k10 | seed 3 | 18 |
| MITBIH | gru / tf × orig / shuf | seed 3 | 12 |

### 판정 (사전 고정, `summarize_oc.py`)

- 차이는 %p, seed 또는 fold로 짝지음.
- **(B) 순서:** 수준마다, model m ∈ {gru, tf}마다 d = orig − shuf. V_B = 두 model 중 평균 d가 큰 쪽의 평균, 그 model의 양수 쌍 수 pos / n. **강함:** V_B ≥ 3.0이고 pos = n. **중간:** 강함이 아니고 V_B ≥ 1.0이고 pos ≥ n − 1. **약함:** 그 밖.
- **(A) 축적(gru, 원 순서):** SC d = 정확도(25 token) − 정확도(10 token), 3 seed 모두 양수; SLEEPCTX d = MF1(L16) − MF1(L1), 5 fold 중 4 이상 양수. 평균 d ≥ 2.0이면 **필요**, 아니면 **보이지 않음**. k5와 L4는 보고만.
- **통과:** (B)가 강함 / 중간이거나 (A)가 필요. MITBIH는 눈금 확인용이다(우리 SNN run에서 순서 몫 0.67 %p; 약함이 예상).
- fail closed: 80개가 정확히 한 줄씩, epoch 30, batch 제한 없음, 값이 유한, sha 하나; SKIP이 있으면 요약하지 않는다.

### 실행

- tmux `flif_oc`: `bash nsmt_flif_v1/classification/scripts/oc_driver.sh 0,1,2,3,0,1,2,3`(GPU당 2개; 큐 `scripts/queues/oc-20261126.txt`, pool 로그 `results/flif-v1-oc-pool.log`, suite `flif-v1-oc`). 한 run: `SUITE=flif-v1-oc bash nsmt_flif_v1/classification/scripts/run_oc.sh <DS> <cond> <seed|fold> <gpu>`. driver가 끝에 `summarize_oc.py`를 돌린다.
- 산출물: run마다 `log/flif-v1-oc/<DS>/<날짜>/<cond>+seed<s>+fold<f>+ep30+<sha>/{logargs.txt, log/{best_log_0.csv, final+result.csv, train_0, val_0}, model_state/{config.pt, best+model.pt}}`, `results/flif-v1-oc/{raw.txt, summary.md, decision.json}`.

### 점검 (`check_oc.py`, 30/30 PASS)

- shuffle: 표본의 token 집합 유지, 95.8 %의 token 자리 이동, 64개 표본의 순열이 모두 다름, 같은 generator면 같은 결과, keep_last가 대상 epoch를 유지, L1이면 섞을 것이 없음.
- 조건 문자열 오류 5종 거부. SC 분할 개수와 token 배치(token j = frame 4j..4j+3), 가운데 자르기(k10 = token 7..16). MITBIH 개수, validation 층화(class별 0.0996–0.1002), token = 연속 17점, 분할 겹침 없음. Sleep target 개수 = 발표값, fold마다 subject 14 / 2 / 4 겹침 없음, 모든 subject가 한 번씩 test, 문맥 = 바로 앞 15 epoch이고 같은 night, SLEEPIN token = 대상 epoch의 j번째 초.
- model: gru, tf 모두 token 순서를 바꾸면 출력이 바뀜(2.7e-1 / 5.4e-3); tf에서 위치 embedding을 0으로 하면 순서를 못 봄(4.8e-7). 섞은 평가가 재현됨.
- `summarize_oc.py` 시험(가짜 suite, scratchpad): 심어 둔 답(SC 강함·필요, MITBIH 약함, SLEEPIN 중간(4/5), SLEEPCTX 강함·보이지 않음)을 그대로 냄. 멈춰야 하는 13경우(줄 빠짐, SKIP, 중복, sha 둘, epoch 1, batch 제한, test·validation nan, 섞은 test 없음, 예상 밖 조건, Sleep seed ≠ 42 등)가 모두 멈춤. 첫 시험에서 두 경우는 내 시험 문자열이 틀려 대상을 못 건드렸고(script 문제 아님), 고쳐 다시 돌려 멈춤을 확인했다.

### smoke (실험 아님)

- `results/smoke-oc-20261126/raw.txt`: 10 run(1 epoch, 5 batch; 네 수준, 두 model, orig / shuf, k5, L1), RESULT 10, SKIP 0. L1에서 섞은 test = 정상 test(섞을 것이 없음).
- `results/smoke-oc-20261126-ep1/raw.txt`: 1 full epoch 4 run, RESULT 4. run 시간(load 포함) MITBIH 7 s, SC 9 s, SLEEPIN 9 s, SLEEPCTX 21 s; 최대 GPU memory 0.2 / 1.7 / 1.7 / 2.5 GB → GPU당 2개.

### 한계

- 진단용 model 두 종류, 한 학습 설정(조정 없음). 순서 몫은 model에 따라 다를 수 있다 — 그래서 두 model 중 큰 값을 쓴다.
- token 크기 하나(PPT 규칙). token을 더 작게 하면 순서 몫이 커질 수 있다.
- SC의 가운데 자르기는 단어가 clip 가운데 있다고 가정한다.
- Sleep-EDF는 subject 20명, 5-fold 한 번. 표준 20-fold와 다르다.
- SLEEPCTX의 축적 몫에는 "앞 epoch의 단계가 이어지는 성질"도 들어 있다. 순서 몫(B)은 앞 epoch 집합을 같게 두고 순서만 바꾸므로 이것과 분리된다.

### not run

- 우리 SNN model(구조 비교 단계), MIT-BIH 환자 단위 분할(문헌 조사 중), Speech Commands / Sleep-EDF의 ACF-CoS(측정은 돌릴 예정, 보고만).

### Git

- 이 항목과 `oc_data.py`, `order_check.py`, `check_oc.py`, `summarize_oc.py`, `scripts/{run_oc.sh, make_queue_oc.sh, oc_driver.sh}`, smoke `raw.txt` 2개를 사전 고정 commit으로 묶어 push 한 뒤 시작한다. pool이 도는 동안 이 파일들을 고치지 않는다.

## 2026-11-26 18:16 KST — 결과: 순서 / 축적 확인 시험 (80 run, 사전 고정 `4263abe29`) — **"강함"인 순서 과제는 없다.** 사전 규칙으로 Speech Commands(순서 중간 +2.06 %p, 축적 필요 +14.06 %p)와 Sleep-EDF epoch 사이(순서 중간 +1.15 %p, 축적 필요 +3.01 %p)가 통과하고, Sleep-EDF epoch 안은 약함(−0.57 %p)이다. 그러나 Speech Commands의 순서 몫은 GRU에만 있고, 섞은 token으로 학습한 Transformer가 93.19 %로 가장 좋은 원 순서 model(93.42 %)에 0.23 %p 차이다. Sleep-EDF의 축적은 앞 4 epoch(1.5분)에서 포화한다(L16 − L4 = +0.18). 눈금용 MIT-BIH는 "약함" 예상과 달리 중간(+2.65 %p)이 나왔다 — token 17점에서는 순서 몫이 커진다. 함께: MIT-BIH 환자 단위 분할 + beat 문맥 문헌 보고서, Speech Commands / Sleep-EDF ACF-CoS

**branch / 기준:** `exp/nsmt-flif-neo`, 사전 고정 commit `4263abe29`(모든 RESULT 줄의 sha).

**실행:** tmux `flif_oc`, `oc_driver.sh 0,1,2,3,0,1,2,3`, 17:30:24 – 18:14:40. **RESULT 80 / 80, SKIP 0.** 요약은 driver가 `summarize_oc.py`로 냈다(`results/flif-v1-oc/{raw.txt, summary.md, decision.json}`). run 시간: SC 44–113 s, MITBIH 39–90 s, SLEEPIN 132–206 s, SLEEPCTX 148–726 s(GPU당 2개). 최대 GPU memory 2.5 GB. 다른 대화의 작업은 GPU에 없었다.

### 결과 (사전 규칙; SC 정확도, 나머지 macro-F1, %, 평균 ± 표준편차)

| 수준 | gru orig | gru shuf | tf orig | tf shuf |
|---|---|---|---|---|
| SC (seed 3) | 93.40 ± 0.07 | 91.34 ± 0.15 | 93.42 ± 0.23 | 93.19 ± 0.17 |
| MITBIH (seed 3) | 91.72 ± 0.31 | 89.08 ± 0.05 | 91.48 ± 0.38 | 89.85 ± 0.40 |
| SLEEPIN (fold 5) | 73.94 ± 4.50 | 74.55 ± 3.18 | 73.09 ± 4.27 | 73.65 ± 4.74 |
| SLEEPCTX L16 (fold 5) | 78.22 ± 3.61 | 77.07 ± 2.91 | 77.37 ± 4.09 | 76.78 ± 4.90 |

| 수준 | (B) 순서 d = orig − shuf (gru / tf, 양수 쌍) | 판정 | (A) 축적 | 판정 | 통과 |
|---|---|---|---|---|---|
| SC | +2.06 (3/3) / +0.23 (3/3) | 중간 | 25 − 10 token +14.06 (3/3); 25 − 5 token +32.63 | 필요 | 예 |
| MITBIH | +2.65 (3/3) / +1.63 (3/3) | 중간 | — | — | 예 (눈금용) |
| SLEEPIN | −0.60 (3/5) / −0.57 (2/5) | 약함 | — | — | 아니오 |
| SLEEPCTX | +1.15 (4/5) / +0.59 (3/5) | 중간 | L16 − L1 +3.01 (4/5); L16 − L4 +0.18 (2/5, 보고만) | 필요 | 예 |

- SLEEPCTX 축적 곡선(gru orig, MF1): L1 75.21, L4 78.04, L16 78.22. 정확도: 82.70, 83.71, 84.33.
- PPT 방식(test에서만 섞기, 보고만) 하락: SC gru 60.47 / tf 2.21, MITBIH 65.78 / 52.57, SLEEPIN 2.46 / 0.17, SLEEPCTX 5.15 / 1.08 %p. **섞어 다시 학습한 차이(최대 2.65 %p)보다 몇 배에서 수십 배 크다.** 기대는 정도와 필요는 다르다는 11-19 / 11-20의 관찰이 진단용 DNN에서도 같다.

### 사후 계산 (사전 고정 아님): 가장 좋은 원 순서 model − 가장 좋은 섞은 순서 model

| 수준 | 원 순서 최고 | 섞은 순서 최고 | 차이 |
|---|---|---|---|
| SC | 93.42 (tf) | 93.19 (tf) | +0.23 |
| MITBIH | 91.72 (gru) | 89.85 (tf) | +1.87 |
| SLEEPIN | 73.94 (gru) | 74.55 (gru) | −0.60 |
| SLEEPCTX | 78.22 (gru) | 77.07 (gru) | +1.15 |

- 사전 규칙은 model 안의 차이(orig − shuf)다. SC에서 GRU의 +2.06은 GRU가 "순서 없는 token 묶음"을 잘 못 다루는 탓이 섞여 있다(GRU shuf 91.34 vs tf shuf 93.19). 순서를 못 보는 model 중 가장 좋은 것과 비교하면 SC의 순서 몫은 0.23 %p다.
- 위치 embedding을 준 Transformer는 GRU와 거의 같다: SC 93.42 vs 93.40, MITBIH 91.48 vs 91.72, SLEEPCTX 77.37 vs 78.22(fold 표준편차 3.6–4.1 안).

### 사전 예상과 다른 점

- **MITBIH(눈금용)는 "약함"을 예상했는데 "중간"(+2.65 / +1.63, 모두 3/3)이 나왔다.** 11-19 SNN 결과(Spikformer(DE) bias 켬 − 끔 = +0.67 %p)는 token 32점(stride 16, 겹침, 11개)이었고, 이번은 겹침 없는 17점 token 11개다. token이 짧으면 token 안에 담긴 파형이 줄어 순서 몫이 커진다(추론). 사전 고정의 한계 항목("token을 더 작게 하면 순서 몫이 커질 수 있다")이 실제로 나타났다. 그래서 이 시험의 순서 몫은 token 크기를 함께 적어야 의미가 있다.

### 읽기 (추론)

- **어느 과제도 "강함"(≥ 3 %p)이 아니다.** 순서 몫은 많아야 2–3 %p이고, 순서를 못 보는 model과의 차이는 SC 0.23, Sleep 사이 1.15, MIT-BIH(17점) 1.87 %p다.
- **Speech Commands:** 40 ms frame의 순서 없는 묶음만으로 93.19 %다. 축적 필요(+14 %p)는 단어가 clip 전체에 걸쳐 있다는 뜻이고, attention도 clip 전체를 본다. Neocortex의 순서 처리가 더할 몫은 작다.
- **Sleep-EDF epoch 사이:** 앞 1.5분(L4)이 +2.8 %p를 주고 그 뒤는 늘지 않는다. 순서 몫은 GRU +1.15(4/5), Transformer +0.59(3/5)로 fold 사이 흔들림(표준편차 3–5 %p)과 비슷한 크기다. 두 조건을 통과했지만 "긴" 축적은 아니다.
- **Sleep-EDF epoch 안:** PPT의 짧은 Sleep EEG 결과와 같은 방향(순서 몫 없음).

### 함께 기록: MIT-BIH 환자 단위 분할 + beat 문맥 문헌 조사 (학습 없음)

- 보고서 `NSMT/reports/MIT BIH 환자 단위 beat 문맥.md`(사용자에게 보냄), 노트 `NSMT/research_notes/MIT BIH 환자 단위 beat 문맥/{interpatient_context_methods.md, interpatient_protocol_baselines.md, snn_ecg_interpatient.md}`.
- 요점: 이웃 beat 정보(RR feature)는 de Chazal 2004부터 기본 설정이다(12 configuration 모두 RR 4개 포함; 사용자의 "단순 환자 단위 분할만 있다"는 전제와 다름). 여러 beat 파형 입력도 2018–19년부터 있다. 비어 있는 곳: 과거 beat만 쓰는 다중 beat 입력은 드묾, beat / RR 순서를 섞은 시험은 없음, DS1/DS2에서 앞 beat를 network 입력으로 받는 SNN은 없음. DNN 기준 S F1 약 76–82 / V F1 약 90–95(거의 모두 다음 beat를 봄), SNN 최선 S Se 67 / +P 46. 위험: 순서 없는 요약(앞 RR, 과거 평균 RR)이 이득 대부분을 가져갈 수 있음, DS2 S beat의 75 %가 record 232, Mousavi & Afghah 2019의 sequence 구성 문제(저자 인정).
- 보고서는 이전 보고서의 "SVEB F1 51.08 → 61.25"를 고쳤다(Guo 2019 초록 값, 표는 61.94이고 ablation이 아님).

### 함께 기록: ACF-CoS (보고만; `acf_cos.py`에 `sc`, `sleep` 추가, pool과 무관한 파일)

- `results/acf-cos-20261126/acf_cos_sc_sleep.txt`: Speech Commands log-mel band(100 frame) 0.526, Sleep-EDF epoch(3,000점) 0.448(백색잡음 0.301). 이번 시험에서 순서 몫이 다른 과제들(SC 0.23 ~ 2.06, SLEEPIN −0.6)이 비슷한 값을 받는다 — 17:06 항목의 판단(과제를 가르지 못함)과 같다.

### 한계

- 진단용 model 두 종류, 한 학습 설정, 한 token 크기. 순서 몫은 token 크기와 model에 따라 달라진다(MITBIH가 보여 줌).
- Sleep-EDF는 5-fold 한 번(fold 사이 표준편차 3–5 %p).
- SC 가운데 자르기는 단어가 가운데 있다고 가정한다.

### not run

- 우리 SNN model의 구조 비교(query form vs key/value form × pop LIF / pop f-LIF): 과제 선택은 사용자가 한다.
- MIT-BIH 환자 단위 + 과거 beat 확인 시험(새 data 필요), 다른 token 크기.

### 결론

- 사전 규칙으로 통과: Speech Commands, Sleep-EDF epoch 사이(그리고 눈금용 MIT-BIH 17점 token). 통과 못함: Sleep-EDF epoch 안.
- 그러나 순서 몫은 어디서도 3 %p에 못 미치고, 순서를 못 보는 가장 좋은 model과의 차이는 0.2–1.9 %p다. 이 과제들에서 Neocortex의 순서 처리로 보일 수 있는 이득의 상한이 이 정도다(추론).
- 다음 과제 선택은 사용자가 한다.

### Git

- 이 항목, `results/flif-v1-oc/{raw.txt, summary.md, decision.json}`, run마다 `logargs.txt`, `log/{best_log_0.csv, final+result.csv}`(checkpoint, TensorBoard event, stdout은 로컬), `acf_cos.py`와 `results/acf-cos-20261126/acf_cos_sc_sleep.txt`, 보고서와 노트 3개를 한 commit으로 묶고 annotated tag `exp/nsmt-flif-neo-20261126-oc`를 단다. `exp/nsmt-flif-neo`와 그 tag만 push 한다.

## 2026-11-26 21:41 KST — 사용자 결정 기록 + 사전 고정 + 구현 (학습 전): 두 번째 진단 묶음 54 run — (나)의 front end 확인(SLEEPPSD: Sleep-EDF epoch spectrum token)과 (가) MIT-BIH 환자 단위 분할 + 과거 beat 확인(MBIP). data 검증 통과(MIT-BIH header checksum 48/48, 기록 100 / 232 / 222의 beat 수, DS1 / DS2 합계), 점검 24/24 + 기존 30/30, smoke 12/12. validation만 본 사전 탐색 두 번으로 beat 정규화를 정했다

**사용자 결정 (11-26 저녁, 원문):** "1. ①" — (나) Sleep-EDF epoch 사이 구조 비교의 front end는 epoch마다 주파수 spectrum. "2. 병렬로 진행해줘." — (가) MIT-BIH 환자 단위 분할 + 과거 beat 확인 시험을 (나)와 나란히 진행.

**그 사이의 질문과 답 (학습 없음):** 사용자는 (가)의 설명을 두 번 더 요청했다("과거 beat 확인이 기존 환자 단위 분할과 무엇이 다른지 + 참조 문헌", "R-R 숫자 같은 표현을 이해하지 못하겠다, 기초부터"). 내가 "R-R 숫자", "post-RR" 같은 말을 풀지 않고 써서 설명이 전달되지 않았다(내 실수, 용어 규칙 위반). 심전도 파형(P, QRS, T), R-peak, 박동 간격, S / V의 차이, 환자 단위 분할, 과거 박동 입력, 세 질문(축적, 순서, 숫자 두 개 요약)을 기초부터 다시 설명했다.

**branch / 기준 commit:** `exp/nsmt-flif-neo`, 기준 `fe2bedada`.

### 계획 (단계)

1. 지금: 진단 묶음 54 run(SLEEPPSD 30 + MBIP 24), 진단용 GRU / Transformer(첫 묶음과 같은 model과 학습 설정).
2. (나) SNN 구조 비교는 **SLEEPPSD가 통과할 때만** 시작한다(통과 규칙은 첫 묶음 SLEEPCTX와 같음). 통과하지 않으면 사용자에게 먼저 보고한다. SNN 쪽 code(Sleep-EDF data 경로, token 간격 option, 대상 epoch를 읽는 head)는 이 pool이 도는 동안 따로 구현하고(pool이 import하지 않는 파일만), 이 pool이 끝난 뒤 commit하고 따로 사전 고정한다.
3. (가)의 SNN 단계는 MBIP 결과를 보고 사용자와 정한다.

### data

- **MIT-BIH Arrhythmia Database** (PhysioNet `mitdb/1.0.0`, 기록 48개 × .dat / .hea / .atr = 144 file, **SHA256 144/144 일치**; `nsmt_flif_v1/classification/dataset/mitdb/`, Git 제외).
  - reader는 직접 썼다(`oc_data.read_mit_212`, `read_mit_atr`; 환경에 wfdb 없음). **header의 첫 sample 값과 checksum이 48개 기록의 두 signal 모두와 일치**(불일치면 멈춤).
  - beat = annotation 중 AAMI class로 가는 code(de Chazal 2004 Table I: N = N L R e j, S = A a J S, V = V E, F = F, Q = / f Q).
  - 검증: 기록 100 = N 2,239 / S 33 / V 1(PhysioNet의 beat 표와 같음), 기록 232 / 222의 S = 1,382 / 209(de Chazal Table VII와 같음). DS1 = 45,866 / 944 / 3,788 / 415 / 8(51,021), DS2 = 44,259 / 1,837 / 3,221 / 388 / 7(49,712) — **널리 인용되는 개수와 정확히 같다.** de Chazal Table II를 더한 값(51,020 / 49,711, 문헌 노트)과는 class마다 1–2개 다르다(어느 쪽이 맞는지는 원 표를 다시 봐야 함).
  - 신호: MLII lead(기록 114는 둘째 channel), mV = (adu − 1024) / 200, **causal** 2차 Butterworth high-pass 0.5 Hz(앞으로만 거름; 시각 t의 값은 t 뒤의 sample을 쓰지 않음 — 점검 b2).
  - beat 창: R-peak 앞 90 sample(0.25 s) ~ 뒤 144 sample(0.40 s), 2개씩 평균해 180 Hz, 117값. pre-RR = 직전 beat annotation까지의 거리(s).
- **Sleep-EDF epoch spectrum** (`oc_data.build_sleep_psd`): 30 s epoch마다 Welch(2 s Hann, 50 % 겹침, 0.5 Hz 간격), 0.5–30 Hz 60 bin, log10(µV²/Hz + 1e-6). 42,954 epoch(첫 묶음과 같은 epoch, 같은 순서).

### MBIP 설계 ((가))

- 분할: DS1 → DS2(de Chazal 2004; paced 102, 104, 107, 217 제외). **validation = DS1 기록 201, 118, 223, 114**(DS1 기록을 S beat 수로 세운 2 / 4 / 6 / 8번째; 학습 전에 정함. S가 가장 많은 209는 학습에 남는다). 학습 = 나머지 DS1 18개, test = DS2 22개.
- target: N / S / V / F beat 중 기록 안에서 앞에 beat가 17개 이상 있고 자기와 앞 16개의 창이 신호 안에 있는 것. 모든 조건이 같은 target 집합을 쓴다. 학습 N / S / V / F = 37,909 / 635 / 3,034 / 393, validation 7,598 / 309 / 730 / 20, test 43,902 / 1,826 / 3,201 / 388. DS2에서 빠지는 1,826 이외의 S는 11개(기록 시작 17 beat 안 374개 + 기록 끝 창 14개 중; 점검 c4).
- token = beat 하나 = 창 117값(**beat마다 자기 평균 / 표준편차로 표준화**) + pre-RR(s). L = 과거 beat 수 + 1, 현재 beat가 맨 끝.
- 조건: `gru_orig_L1 / L2 / L5 / L17`(과거 0 / 1 / 4 / 16 beat), `gru_shuf_L17`, `tf_orig_L17`, `tf_shuf_L17`(과거 16개를 표본마다 섞음, 현재 beat는 끝에 고정), `gru_orig_L1_rr`(현재 beat + pre-RR + **과거 16 beat의 pre-RR 평균**: "숫자 두 개" 요약). seed 42 / 7 / 2026.
- 학습: 첫 묶음과 같음(AdamW 1e-3, wd 1e-2, warm-up 1 + cosine, 30 epoch, batch 256) + **class 가중 CE(학습 target의 balanced 가중치)**. validation 4-class macro-F1로 epoch 선택.
- 지표: DS2 test S F1(주), S sensitivity / positive predictivity, V F1, 4-class macro-F1, 기록 232 / 222의 S sensitivity, PPT식 섞은 test.

### validation만 본 사전 탐색 (학습 설정을 정하기 위해; test 값은 읽지 않음)

- 탐색 1(`log/probe-oc2-val-20261126`, seed 42, 30 epoch): 창을 학습 target 전체의 표준편차 하나로 나눔. validation 4-class macro-F1 최고 36.3(L17) / 29.2(L1). validation 혼동표: L1은 N 7,598개 중 2,159개를 V, 1,027개를 S로 부름(S F1 8.4); L17은 S를 하나도 부르지 않음(S F1 0).
- 탐색 2(`log/probe-oc2-val2-20261126`): **beat마다 표준화**. validation per-class F1(N / S / V / F): L1 88.9 / 6.9 / 50.7 / 0.4, L17 95.5 / 10.8 / 80.2 / 0.0, L1_rr 72.6 / 11.0 / 37.7 / 3.0. V와 N은 좋아졌지만 **S는 처음 보는 환자 넷에서 여전히 약하다.**
- 결정: beat마다 표준화를 쓴다(환자나 기록의 통계를 쓰지 않는 표준 방법). 더 고치지 않는다 — validation 환자 넷에 맞춰 설정을 계속 고르면 그것도 결과를 고르는 일이 되기 때문이다. S F1이 낮은 상태로 비교한다는 점을 한계에 적는다.
- 두 탐색의 run은 첫 묶음 code(sha `fe2bedada`) + 작업 중 변경으로 돌렸고 판정에 쓰지 않는다.

### SLEEPPSD 설계 ((나)의 front end 확인)

- SLEEPCTX와 같은 target, fold, 문맥(점검 d2). token = epoch spectrum 60값(bin마다 학습 target으로 정규화), MLP token encoder. 조건: gru / tf × orig / shuf(L16), gru orig L4, gru orig L1; fold 0–4.

### run (54개; `scripts/make_queue_oc2.sh`)

| 수준 | 조건 | 반복 | run |
|---|---|---|---|
| MBIP | gru orig L17 / L5 / L2 / L1, gru shuf L17, tf orig / shuf L17, gru orig L1 + 숫자 두 개 | seed 3 | 24 |
| SLEEPPSD | gru / tf × orig / shuf L16, gru orig L4, gru orig L1 | fold 5 | 30 |

### 판정 (사전 고정, `summarize_oc2.py`)

- **SLEEPPSD** (macro-F1, fold 쌍): (B) d_m = orig_L16 − shuf_L16, V_B = 두 model 중 큰 평균; 강함 ≥ 3.0이고 5/5, 중간 ≥ 1.0이고 ≥ 4/5, 그 밖 약함. (A) gru L16 − L1 ≥ 2.0이고 ≥ 4/5면 필요. **통과 = (B) 강함 / 중간 또는 (A) 필요 → (나) SNN 비교를 시작할 수 있다. 통과하지 못하면 사용자에게 먼저 보고한다.**
- **MBIP** (DS2 S F1, seed 쌍):
  - (A) 축적: gru L17 − L1 ≥ 2.0이고 3/3이면 필요.
  - (B) 순서: d_m = m_orig_L17 − m_shuf_L17, V_B = 큰 평균; 강함 ≥ 3.0이고 3/3, 중간 ≥ 1.0이고 ≥ 2/3, 그 밖 약함.
  - (C) 숫자 두 개 요약: gru L17 − gru L1_rr ≥ 2.0이고 3/3이면 "요약을 넘음", 아니면 "요약을 넘지 못함".
  - 읽기: (B) 강함 / 중간 + (C) 넘음 = "숫자 요약 이상으로 순서가 필요"; (A) 필요 + (C) 넘음 + (B) 약함 = "요약 이상의 축적, 순서는 보이지 않음"; (A) 필요 + (C) 넘지 못함 = "과거는 돕지만 숫자 두 개 요약을 넘지 못함"; 그 밖 = "과거 beat가 돕는다는 것이 보이지 않음".
- 보고만: 같은 차이의 4-class macro-F1과 V F1, 기록 232 / 222 S sensitivity, 최고 원 순서 − 최고 섞은 순서(첫 묶음에서는 사후였고 이번에는 처음부터 보고), PPT식 섞은 test, SLEEPPSD vs 첫 묶음 CNN front end.
- fail closed: 54개가 한 줄씩, epoch 30, batch 제한 없음, 값 유한(MBIP는 S / V 지표와 기록별 값까지), sha 하나, SKIP 없음.

### 실행

- tmux `flif_oc2`: `bash nsmt_flif_v1/classification/scripts/oc2_driver.sh 0,1,2,3,0,1,2,3`(큐 `scripts/queues/oc2-20261126.txt`, pool 로그 `results/flif-v1-oc2-pool.log`, suite `flif-v1-oc2`). driver가 끝에 `summarize_oc2.py`를 돌린다. run 하나 = `SUITE=flif-v1-oc2 bash nsmt_flif_v1/classification/scripts/run_oc.sh <MBIP|SLEEPPSD> <cond> <seed|fold> <gpu>`(`run_oc.sh`에 MBIP = seed, SLEEPPSD = fold 대응을 더했다).

### 점검

- `check_oc2.py` **24/24 PASS**: reader(기록 100, 232 / 222, DS1 / DS2 합계, 분할 겹침 없음), 창 위치(저장된 창 = 걸러진 MLII R − 90 .. R + 144), high-pass가 causal, pre-RR, 분할(학습 / validation / test 기록), 문맥(같은 기록의 바로 앞 16 beat, 현재 beat 끝), target class, 빠지는 DS2 beat의 이유(시작 17개 374 + 끝 창 14, 그 밖 0), token 모양과 표준화, 숫자 두 개 token의 평균 = 앞 16 beat pre-RR 평균, class 가중치, 잘못된 조건 거부, SLEEPPSD = SLEEPCTX와 같은 target / fold / 문맥, spectrum 정규화, model 출력과 마지막 token 읽기, 섞을 때 현재 beat 유지.
  - **c4는 처음에 FAIL이었다**: 내 경계(기록당 17개)가 기록 끝 beat(창이 신호 끝을 넘는 경우)를 빠뜨렸다. 이유를 세어(시작 374 + 끝 14, 그 밖 0) data가 맞음을 확인하고 점검을 이유별 검사로 고쳤다.
- `check_oc.py` 30/30 PASS(첫 묶음 점검, 고친 code로 다시).
- **기존 수준이 그대로인지:** 첫 묶음 smoke 4개를 새 code로 다시 돌림 → SLEEPCTX / SC / MITBIH는 값이 정확히 같음. SLEEPIN은 validation이 같고 test가 예측 1개 정도 달랐다. 같은 code로 세 번 돌리자 세 번이 서로 달랐고(validation 19.0775 / 19.0775 / 19.0324), 그중 하나가 옛 값(test MF1 24.43336)과 정확히 같았다 → **1 s CNN(SLEEPIN)은 GPU 계산이 run마다 조금 다르다**(code 변경 때문이 아님). 첫 묶음 SLEEPIN 결과도 이 정도의 흔들림을 안고 있다.
- `summarize_oc2.py` 시험(가짜 suite): 심어 둔 답 두 벌(읽기 "과거는 돕지만 요약을 넘지 못함" / "요약 이상으로 순서가 필요")을 그대로 냄, 멈춰야 하는 9경우 모두 멈춤.

### smoke (실험 아님)

- `results/smoke-oc2-20261126/raw.txt` 6 run(1 epoch, 5 batch) + `-ep1` 2 run(1 full epoch: run 시간 4.4–4.7 s, 최대 memory 0.25 GB → GPU당 2개), `smoke-oc2-20261126b` 4 run(beat 표준화로 바꾼 뒤 MBIP 다시). 모두 RESULT, SKIP 0.

### 한계

- **MBIP의 S는 진단용 model에게도 어렵다**(validation S F1 6.9–11.0). DS2 S F1의 차이는 흔들릴 수 있다. DS2 S beat의 75 %가 기록 232 하나에 있다.
- validation은 환자 넷이다. 기록 201(validation)과 202(test)는 같은 사람이다(PhysioNet). 201을 학습에 쓰지 않아 이 겹침이 학습 가중치로는 들어가지 않는다.
- 현재 beat의 창은 R-peak 뒤 0.4 s까지라 판정은 0.4 s 늦다. 다음 beat는 쓰지 않는다. 문헌 수치(대부분 다음 beat를 봄)와 바로 견줄 수 없다.
- token 하나 = beat 하나로 정했다. 다른 크기는 재지 않는다.

### not run

- 다음 beat 하나까지 보는 판(+post-RR), DS2 → DS1 역방향, MBIP의 SNN 단계, (나) SNN 비교(위 조건부).

### Git

- 이 항목, `oc_data.py`, `order_check.py`, `check_oc2.py`, `summarize_oc2.py`, `scripts/{run_oc.sh, make_queue_oc2.sh, oc2_driver.sh}`, smoke `raw.txt` 3개를 사전 고정 commit으로 묶어 push 한 뒤 시작한다. pool이 도는 동안에는 commit하지 않는다(요약이 sha 하나를 요구).

## 2026-11-26 21:47 KST — 결과: 두 번째 진단 묶음 (54 run, 사전 고정 `1d6dafe74`) — **Sleep-EDF spectrum front end는 통과했다**(순서 중간 +1.60 %p, 5/5; 축적 필요 +6.68 %p, 5/5; 앞 1.5분 뒤에도 +2.37 %p 늘어남) → (나) SNN 비교를 시작할 수 있다. **MIT-BIH 환자 단위 + 과거 beat(MBIP)는 답을 주지 못했다**: 진단용 model이 처음 보는 환자에서 S를 거의 찾지 못해(DS2 S F1 3.1–6.3 %, 기록 232의 S sensitivity 0.1–0.4 %) 사전 규칙의 읽기("과거 beat가 돕는다는 것이 보이지 않음")는 바닥 효과다

**실행:** tmux `flif_oc2`, 21:42:24 – 21:46:15, **RESULT 54 / 54, SKIP 0**, sha 하나(`1d6dafe74`). 요약은 driver가 `summarize_oc2.py`로 냈다(`results/flif-v1-oc2/{raw.txt, summary.md, decision.json}`). run 평균 MBIP 34 s, SLEEPPSD 25 s, 최대 memory 0.2 GB.

### SLEEPPSD (Sleep-EDF, token = epoch spectrum; macro-F1 %, 5 fold)

| 조건 | gru orig L16 | gru shuf L16 | tf orig L16 | tf shuf L16 | gru orig L4 | gru orig L1 |
|---|---|---|---|---|---|---|
| macro-F1 | 75.92 ± 3.91 | 74.33 ± 3.32 | 73.92 ± 3.04 | 74.41 ± 2.95 | 73.55 ± 3.39 | 69.24 ± 4.29 |

- (B) 순서: gru +1.60(+2.63 / +0.73 / +1.50 / +2.84 / +0.29, 5/5), tf −0.49(4/5, fold 1이 −5.60) → **중간**(V_B +1.60, gru). 최고 원 순서 − 최고 섞은 순서 = +1.51.
- (A) 축적: L16 − L1 = **+6.68**(5/5) → **필요**. L16 − L4 = +2.37(5/5, 보고만).
- **통과 → 사전 고정대로 (나) SNN 비교를 시작할 수 있다.**
- front end 비교(보고만): CNN(첫 묶음) 대비 spectrum이 낮다 — gru L16 78.22 → 75.92, tf L16 77.37 → 73.92, gru L1 75.21 → 69.24. **spectrum은 epoch 하나만으로는 CNN보다 약하고(−6.0 %p), 그 몫을 문맥이 더 많이 메운다.** 그래서 축적 몫(L16 − L1)이 CNN의 +3.01보다 커졌다(+6.68). 이 차이는 front end의 성질이지 과제의 성질만은 아니다(추론).

### MBIP (MIT-BIH DS1 → DS2; S F1 %, seed 3)

| 조건 | S F1 | S Se | S +P | V F1 | macro-F1 (4) | S Se 232 | S Se 222 |
|---|---|---|---|---|---|---|---|
| gru orig L17 | 4.07 ± 0.99 | 4.82 | 4.62 | 69.21 | 42.62 | 0.17 | 15.79 |
| gru shuf L17 | 3.07 ± 1.00 | 3.43 | 2.88 | 61.87 | 39.04 | 0.07 | 14.04 |
| tf orig L17 | 6.27 ± 1.46 | 8.51 | 5.06 | 64.67 | 40.44 | 0.36 | 43.06 |
| tf shuf L17 | 4.51 ± 1.45 | 9.18 | 3.13 | 72.92 | 42.49 | 0.12 | 56.30 |
| gru orig L5 | 5.06 ± 1.44 | 9.44 | 3.88 | 68.26 | 40.30 | 0.07 | 43.38 |
| gru orig L2 | 3.56 ± 0.53 | 5.55 | 3.47 | 65.02 | 42.98 | 0.22 | 23.60 |
| gru orig L1 | 5.06 ± 1.27 | 9.55 | 3.76 | 45.14 | 32.87 | 0.22 | 56.94 |
| gru orig L1 + 숫자 두 개 | 4.79 ± 1.39 | 7.28 | 3.63 | 51.73 | 35.09 | 0.27 | 35.41 |

- 사전 규칙: (A) L17 − L1 = −1.00(0/3) → 보이지 않음; (B) gru +1.00(2/3), tf +1.76(3/3) → 중간(V_B +1.76, tf); (C) L17 − (L1 + 숫자 두 개) = −0.73(1/3) → 넘지 못함. **읽기: "과거 beat가 돕는다는 것이 보이지 않음".**
- **그러나 이 읽기는 믿을 수 없다(바닥 효과).** 모든 조건의 S F1이 3–6 %이고 S +P가 3–5 %다. 기록 232(DS2 S의 75 %)의 S는 거의 하나도 찾지 못했다(0.1–0.4 %). 문헌의 단일 beat model(S F1 0–31)이나 R-R 숫자만 쓴 XGBoost(S F1 45, Farag 2023)보다도 낮다. 이 진단용 model과 학습 설정으로는 "과거가 S를 돕는가"를 잴 수 없다. 사전 탐색의 validation S F1(6.9–11.0)이 이미 이것을 예고했다.
- 보고만(macro-F1, 4 class): L17 − L1 = **+9.74**(3/3), L17 − (L1 + 숫자 두 개) = **+7.53**(3/3). 이 이득은 S가 아니라 **V**에서 온다(V F1 45.1 → 69.2). 과거 beat가 그 환자의 평소 beat 모양을 알려 주어 V를 가르는 데 쓰인다는 해석이 가능하다(추론, 사전 고정 아님). 순서(macro): gru +3.58(2/3), tf −2.05(0/3).

### 내 판단과 다음

- (나): 사전 고정대로 SNN 비교를 진행한다. 구현은 이 pool이 도는 동안 따로 했고(아직 commit 안 함): `--token_step`(token 간격; 기존 `--patch_stride`는 다른 옛 option이라 이름을 바꿈), `--head_pool last`(대상 epoch token을 읽음), `--ctx_epochs`, data `SLEEPEDF`(`rhythm_data.sleep_psd_build`), 선택 점수 = macro-F1(`rhythm_eval`), key/value form(`replace`)에서도 `--neuron_all` 허용(두 결합 형태를 같은 SpikeDE 기반에서 비교하려고). 기본 경로 동일성: `fw_identity_xnor.py` 16/16, `fw_identity_head.py` 15/15 identical. 다섯 model(Spikformer(DE), query / key-value × pop LIF / pop f-LIF)이 16 token으로 만들어지고 spikingjelly LIF가 남지 않음, backward 확인. 사전 고정은 다음 항목.
- (가) MBIP: 설계를 고쳐야 답을 얻을 수 있다. 사용자와 정한다(후보는 보고에 적음).

### 한계

- MBIP는 진단용 model 하나의 학습 설정에 묶여 있다. validation 환자 넷으로 설정을 고른 한계도 그대로다.
- SLEEPPSD의 순서 몫(+1.60)은 fold 사이 흔들림(표준편차 3–4 %p) 안쪽 크기다. 5 fold 모두 양수라는 점이 근거다.

### Git

- 이 항목, `results/flif-v1-oc2/{raw.txt, summary.md, decision.json}`, run마다 `logargs.txt`, `log/{best_log_0.csv, final+result.csv}`를 한 commit으로 묶고 tag `exp/nsmt-flif-neo-20261126-oc2`를 단다. (나)의 SNN code 변경은 이 commit에 넣지 않는다(다음 사전 고정 commit).

## 2026-11-26 21:54 KST — 사전 고정 + 구현 (학습 전): (나) Sleep-EDF SNN 결합 형태 비교 — Spikformer(DE) vs query form vs key/value form × pop LIF / pop f-LIF, epoch spectrum token 16개(대상 epoch + 앞 15개), 5 fold. 1단계 lr 고르기(fold 0 validation, 10 run) → 2단계 fold 1–4(20 run). 기본 경로 동일 16/16 + 15/15, 점검 10/10, 고르기·요약 script 시험 통과, smoke 5/5

**근거:** 사용자 결정 11-25("query form과 key/value form 둘다 해보고 의도에 잘 부합할 수 있도록 하는 구조를 선택"), 11-26("(나) Sleep-EDF epoch 사이로 구조 비교", front end "①"). 사전 고정한 관문(21:41 항목): SLEEPPSD 통과 → 21:47 결과에서 통과했다.

**branch / 기준 commit:** `exp/nsmt-flif-neo`, 기준 `c0361f434`.

### 구현 (기본값이면 지금과 같음)

- `model.py`: `token_step`(> 0이면 token 간격 = 그 값, 끝 padding 없음; 0 = 지금처럼 patch // 2 + padding), `head_pool 'last'`(마지막 token = 대상 epoch를 읽음), `--neuron_all`을 key/value form(`hippo_xattn_mode replace`)에도 허용(두 결합 형태를 같은 전부-SpikeDE 기반에서 비교하려고; spikingjelly LIF가 남으면 멈추는 기존 검사는 그대로).
- `config.py`: `--token_step`(기존 `--patch_stride`는 dest `stride`인 다른 옛 option이라 처음 붙인 이름이 충돌해서 바꿈), `--head_pool last`, `--ctx_epochs`(기본 16); run 폴더 이름에 `_ts{n}`, Sleep-EDF는 `_f{fold}_ctx{L}`.
- `load_model.py`: `token_step` 전달. `rhythm_data.py`: data `SLEEPEDF`(`SleepPsdSet`, `sleep_psd_build`: 표본 = [60 bin, 16 epoch], bin마다 학습 target으로 정규화, label = 대상(마지막) epoch). `rhythm_eval.py`: SLEEPEDF의 선택 점수 = 5-class macro-F1.

### model (5개, 모두 spikeDE neuron, relative position bias 끔)

| 이름 | 무엇 | 설정 |
|---|---|---|
| `spkall_lif` | Spikformer(DE) — Hippocampus만, token 순서를 못 봄 | `--hippo_ssa --hippo_T 4 --neuron_all lif` |
| `q_pop_lif` / `q_pop_flif` | query form(지금의 기준 model) | `nsmt4q_pop_<n>_msn_sde`와 같은 option |
| `kv_pop_lif` / `kv_pop_flif` | key/value form(원 NSMT 방식) | 위와 같고 `--hippo_xattn_mode`만 기본(replace) |

공통: `--data SLEEPEDF --ctx_epochs 16 --patch_size 1 --token_step 1 --head_pool last --ssa_pe 0`, `-emb 384 -nh 8 --layers 1 --time_layers 2`, **aux loss 끔**(`--alpha 0`, 지금 기준 model과 같음), CE(class 가중 없음), AdamW weight decay 1e-4, cosine, batch 64, 30 epoch, seed 42. 최고 validation macro-F1 epoch로 test 1번(`train_rhythm.py`). parameter: Spikformer(DE) 915,072, 나머지 1,262,976.

### 단계

1. **lr 고르기(validation만):** fold 0, 5 model × lr {0.001, 0.003} = 10 run(suite `flif-v1-sleep-lr`). model마다 최고 validation macro-F1이 높은 lr; 같으면 0.001(`select_sleep.py` → `results/flif-v1-sleep-lr/selected.json`).
2. **본 비교:** 고른 lr로 fold 1–4, 5 model = 20 run(suite `flif-v1-sleep`). fold 0은 1단계의 고른 lr run을 쓴다.

### 판정 (사전 고정, `summarize_sleep.py`; test macro-F1 %, fold 5쌍)

- **Q1 (Neocortex model − Spikformer(DE)):** 평균 ≥ +1.0이고 5 중 4 이상 양수면 "좋음", ≤ −1.0이고 4 이상 음수면 "나쁨", 그 밖 "차이 없음".
- **Q2 (query − key/value, neuron마다):** 같은 문턱으로 "query 좋음" / "key/value 좋음" / "차이 없음".
- **구조 고르기:** Q1에서 "좋음"인 neuron이 더 많은 형태; 같으면 두 neuron Q1 평균이 큰 형태. 어느 형태도 "좋음"이 없으면 "어느 형태도 Spikformer(DE)를 넘지 못함"이라고 쓰고, 평균이 큰 쪽은 "방향만"으로 적는다.
- 보고만: accuracy, class별 F1(W / N1 / N2 / N3 / REM), syops 에너지(syn_energy_uJ)와 Spikformer(DE) 대비 배율, 발화율, 1단계 validation 값.
- fail closed: (model, fold)마다 한 줄, 고른 lr, epoch 30, batch 64, seed 42, 값 유한, 두 suite에 걸쳐 sha 하나, SKIP 없음.

### 실행

- tmux `flif_sleep`: `bash nsmt_flif_v1/classification/scripts/sleep_driver.sh 0,1,2,3,0,1,2,3`(GPU당 2개; pool 로그 `results/flif-v1-sleep-pool.log`; 큐 `scripts/queues/sleep-{lr,main}-20261126.txt`). run 하나 = `SUITE=<suite> LR=<lr> bash nsmt_flif_v1/classification/scripts/run_sleep.sh <model> <fold> <gpu>`.

### 점검

- 기본 경로 동일: 고치기 전 저장 → 고친 뒤 비교, `fw_identity_xnor.py` **16/16 identical**, `fw_identity_head.py` **15/15 identical**.
- `check_sleep.py` **10/10 PASS**: fold 0 / 3에서 SNN 분할 = 진단 SLEEPPSD 분할, SNN 입력 = 진단 token의 전치(같은 label), model 입력 모양 [60, 16]; token 16개(간격 1, padding 없음), token n = epoch n의 60 bin, head가 마지막 token을 읽음, 출력이 대상 epoch와 첫 문맥 epoch 모두에 반응. **b4는 처음에 FAIL이었다**: 초기화 직후 eval mode에서는 head까지 spike가 오지 않아 출력이 늘 0이었다(작은 입력 변화에 반응 없음). train mode(BN batch 통계)로 고쳐 통과(대상 epoch 변화 0.592, 첫 epoch 변화 0.114).
- 다섯 model 생성: 모두 token 16개, spikingjelly LIF 0개, backward 됨.
- `select_sleep.py` / `summarize_sleep.py` 시험(가짜 suite): 심어 둔 lr 선택(같은 값이면 0.001 포함), 2단계 큐 20줄, 심어 둔 판정(Q1 좋음 / 차이 없음 / 나쁨, Q2 query 좋음, 구조 = query form)을 그대로 냄. 멈춰야 하는 8경우 모두 멈춤.

### smoke (실험 아님)

- 첫 smoke(`log/smoke-sleep-20261126`, 1 epoch, 5 model): 학습은 모두 끝났지만 **runner의 run 폴더 찾는 줄에 따옴표 하나가 남아 있어**(`_ctx16"*`) bash가 그 줄에서 문법 오류로 멈췄고 RESULT 줄이 없었다. 고친 뒤 다시: `results/smoke-sleep-20261126b/raw.txt` **RESULT 5, SKIP 0**. 1 epoch 약 50 s(GPU 공유), 최대 memory 0.34 GB. 같은 설정 두 번의 test 값이 같았다(SNN 학습 bit 재현).

### 한계

- epoch spectrum front end는 진단에서 CNN보다 약했다(epoch 하나 기준 −6 %p). 결과는 이 front end에 묶인다.
- lr 두 값만 고르고, 다른 설정은 고르지 않는다. fold마다 seed 하나.
- aux loss 끔(지금 기준 model과 같음).

### not run

- SNN의 순서 사용 측정(문맥 epoch를 섞어 다시 학습, Neocortex만 섞기), 기억 없는 Neocortex 대조, MBIP 재설계(사용자 결정 대기).

### Git

- 이 항목과 위 code, `check_sleep.py`, `select_sleep.py`, `summarize_sleep.py`, `scripts/{run_sleep.sh, sleep_driver.sh}`, `results/smoke-sleep-20261126b/raw.txt`를 사전 고정 commit으로 묶어 push 한 뒤 시작한다. 도는 동안 commit하지 않는다.

## 2026-11-26 23:00 KST — 분석 (validation만, DS2 안 씀): MBIP가 S를 찾지 못한 이유 — **손실함수가 아니라 파형 입력이다.** 파형을 빼고 과거 16 beat의 간격 sequence만 주면 validation S F1이 4–17 %에서 49–54 %로 오른다. class 가중치 유무는 결과를 바꾸지 못한다

**사용자 질문 (11-26):** "(가)에서, S를 거의 찾지 못하는 이유가 뭐야? 손실함수?" 그 앞에 사용자가 (가)에 대한 분석 글을 붙였다(대조군 강화: 확장 간격 요약, 과거 간격 sequence, 순서 없는 과거 집합; 시험 때만 섞기 vs 다시 학습 구분; 예시의 한계; 미래 정보 배제; 기록 232; 주장 범위). 23:00 기준 답과 함께 정리했다(아래 "읽기"와 다음 단계).

**방법:** DS1만 쓴다(학습 = DS1에서 201 / 118 / 223 / 114를 뺀 18 기록, validation = 그 4 기록). DS2는 평가에 쓰지 않았다. `mbip_probe.py`(새 파일, pool이 import하지 않음): MBIP와 같은 model(MLP token encoder + 2층 GRU)과 학습(AdamW 1e-3, wd 1e-2, warm-up + cosine, 30 epoch, batch 256), validation 4-class macro-F1 최고 epoch의 validation 값, seed 42, run 하나씩. 출력 `results/mbip-probe-20261126/probes.txt`.

**1. data (label 통계, DS1):** 상대 간격 = 현재 beat의 직전 간격 / 그 앞 16 beat의 직전 간격 평균(과거만).

| 기록 | 쓰임 | S 수 | S 상대 간격 중앙값 | N 상대 간격 중앙값 | 상대 간격 < 0.9인 S 비율 |
|---|---|---|---|---|---|
| 209 | 학습 | 383 | 0.84 | 1.01 | 0.60 |
| 207 | 학습 | 107 | **0.99** | 1.00 | 0.16 |
| 220 | 학습 | 94 | 0.63 | 1.01 | 0.96 |
| 124 | 학습 | 31 | **0.97** | 1.00 | 0.10 |
| 201 | validation | 128 | 0.48 | 1.04 | 1.00 |
| 118 | validation | 96 | 0.76 | 1.00 | 0.98 |
| 223 | validation | 73 | 0.81 | 1.01 | 0.84 |
| 114 | validation | 12 | 0.83 | 1.00 | 0.83 |

- 학습 S 635개의 대부분이 기록 넷(209, 207, 220, 124)에서 온다. 그중 207과 124의 S(138개, 22 %)는 앞 16 beat보다 일찍 오지 않는다.
- **간격 규칙 하나**("상대 간격 < 0.83이면 S", 문턱은 학습 기록에서 S F1 최대로 정함; 학습 S F1 14.9)가 validation에서 S sensitivity 86.1, positive predictivity 29.1, **S F1 43.5**를 낸다. MBIP 신경망의 validation S F1(6.9–11.0)보다 훨씬 높다.

**2. 학습 설정 비교 (validation, seed 42):**

| 손실 | 입력 | 과거 beat | val S F1 | S Se | S +P | S 예측 / 실제 | V F1 | N F1 |
|---|---|---|---|---|---|---|---|---|
| class 가중 | 파형 + 직전 간격 (MBIP) | 0 | 6.9 | 3.9 | 30.0 | 40 / 309 | 50.7 | 88.9 |
| 가중 없음 | 파형 + 직전 간격 | 0 | 16.8 | 19.7 | 14.7 | 416 / 309 | 39.6 | 81.2 |
| class 가중 | 파형 + 직전 간격 (MBIP) | 16 | 10.8 | 13.3 | 9.1 | 451 / 309 | 80.2 | 95.5 |
| 가중 없음 | 파형 + 직전 간격 | 16 | 4.5 | 2.9 | 9.6 | 94 / 309 | 74.5 | 97.1 |
| class 가중 | 파형 + 직전 간격 + 상대 간격 | 0 | 12.9 | 18.1 | 10.1 | 556 / 309 | 34.0 | 77.7 |
| class 가중 | 파형 + 직전 간격 + 상대 간격 | 16 | 13.1 | 17.1 | 10.6 | 499 / 309 | 82.8 | 95.5 |
| 가중 없음 | 파형 + 직전 간격 + 상대 간격 | 16 | 6.0 | 4.8 | 7.8 | 193 / 309 | 66.7 | 95.8 |
| class 가중 | **직전 간격 + 상대 간격 (파형 없음)** | 0 | 31.0 | 20.4 | 64.3 | 98 / 309 | 59.1 | 96.0 |
| class 가중 | **직전 간격 sequence (파형 없음)** | 16 | **54.1** | 61.2 | 48.6 | 389 / 309 | 47.1 | 95.0 |
| 가중 없음 | **직전 간격 sequence (파형 없음)** | 16 | **49.4** | 43.0 | 57.8 | 230 / 309 | 48.2 | 96.4 |

### 읽기 (추론)

- **손실함수(class 가중)는 원인이 아니다.** 가중을 빼도 파형이 있는 model의 S F1은 4.5–16.8에 머문다.
- **원인은 파형 입력이다.** 파형이 있으면 model은 학습 환자 넷의 S 모양을 외우고(S = 이런 모양), 처음 보는 환자에게 그 모양이 맞지 않는다. 상대 간격을 직접 넣어 줘도 파형이 있으면 거의 쓰지 않는다(12.9–13.1). 파형을 빼면 model은 간격만 써야 하고, 그 규칙은 새 환자에게도 통한다(49.4–54.1).
- 학습 label의 성질이 이것을 부추긴다: 학습 S의 22 %(207, 124)는 일찍 오지 않아서, 간격만으로는 맞힐 수 없고 모양으로만 맞힐 수 있다.
- 반대로 **V는 파형이 필요하다**(파형 없으면 V F1 47–59, 있으면 74–83).
- 간격 sequence(16개)의 54.1은 간격 숫자 두 개(직전 + 상대, 31.0)와 간격 규칙(43.5)보다 높다. 과거 간격의 sequence가 요약보다 많이 담는다는 신호지만, run 하나·validation 환자 넷이라 증거는 아니다.

### 한계

- seed 하나, validation 환자 넷, 최고 validation epoch의 validation 값(낙관적). 원인 진단용이지 판정이 아니다.

### 다음 (사용자 결정 대기)

- (가) v2의 기준 model은 간격 경로를 따로 가져야 한다(예: 파형 경로와 간격 sequence 경로를 나누고 끝에서 합침, 또는 파형 경로에 강한 정규화). 사용자 분석의 "과거 간격 sequence" 대조가 바로 이 경로다. v2 설계는 DS1 validation으로만 정하고, DS2는 사전 고정 뒤 한 번만 연다.

### Git

- 이 항목, `mbip_probe.py`, `results/mbip-probe-20261126/probes.txt`는 지금 도는 Sleep pool이 끝난 뒤 그 결과와 함께 commit한다(pool이 도는 동안 commit하지 않음).

## 2026-11-26 23:31 KST — 결과: (나) Sleep-EDF SNN 결합 형태 비교 (30 run, 사전 고정 `ff583b0bc`) — **query form이 key/value form보다 두 neuron 모두 좋다**(pop LIF +1.83 %p, pop f-LIF +1.43 %p, 각 4/5). Spikformer(DE) 대비는 **query form pop LIF만 "좋음"**(+1.10 %p, 4/5; 문턱 +1.0 바로 위), query form pop f-LIF는 차이 없음(+0.29), key/value form pop LIF 차이 없음(−0.73), key/value form pop f-LIF "나쁨"(−1.14). 사전 규칙의 구조 선택 = **query form**. energy는 query form 1.15배, key/value form 1.04–1.07배

**실행:** tmux `flif_sleep`, 1단계 21:55–22:29(10 / 10), 2단계 22:29–23:29(20 / 20), SKIP 0, sha 하나(`ff583b0bc`). run 13–25분(GPU당 2개). 요약 `results/flif-v1-sleep/{summary.md, decision.json}`, lr 선택 `results/flif-v1-sleep-lr/selected.json`.

**1단계 lr (fold 0 validation macro-F1, 0.001 / 0.003 → 선택):** Spikformer(DE) 77.95 / 77.26 → 0.001; query pop LIF 77.51 / 79.41 → 0.003; query pop f-LIF 76.87 / 77.60 → 0.003; key/value pop LIF 76.92 / 77.54 → 0.003; key/value pop f-LIF 76.75 / 78.21 → 0.003.

### 결과 (test macro-F1 %, fold 0–4, 평균 ± 표준편차)

| model | lr | macro-F1 | accuracy | F1 W / N1 / N2 / N3 / REM | syops energy µJ | × Spikformer(DE) | 발화율 |
|---|---|---|---|---|---|---|---|
| Spikformer(DE) | 0.001 | 73.06 ± 3.65 | 79.75 | 83.6 / 36.6 / 85.2 / 86.4 / 73.5 | 16.142 | 1.00 | 0.404 |
| query form, pop LIF | 0.003 | **74.16 ± 3.26** | 80.50 | 85.6 / 37.4 / 85.3 / 87.2 / 75.4 | 18.547 | 1.15 | 0.453 |
| query form, pop f-LIF | 0.003 | 73.35 ± 3.29 | 79.96 | 83.8 / 36.5 / 85.3 / 87.4 / 73.8 | 18.630 | 1.15 | 0.453 |
| key/value form, pop LIF | 0.003 | 72.33 ± 4.90 | 78.81 | 83.3 / 35.5 / 84.6 / 86.4 / 71.9 | 16.799 | 1.04 | 0.446 |
| key/value form, pop f-LIF | 0.003 | 71.92 ± 3.04 | 79.50 | 82.3 / 32.6 / 85.8 / 87.2 / 71.7 | 17.346 | 1.07 | 0.448 |

| 비교 | fold별 d | 평균 | 양수 | 판정 |
|---|---|---|---|---|
| Q1 query pop LIF − Spikformer(DE) | +1.68 / −1.30 / +1.23 / +1.20 / +2.66 | +1.10 | 4/5 | **좋음** |
| Q1 query pop f-LIF − Spikformer(DE) | −0.00 / −0.44 / +1.26 / −0.21 / +0.85 | +0.29 | 2/5 | 차이 없음 |
| Q1 key/value pop LIF − Spikformer(DE) | +0.86 / −2.06 / +1.73 / −1.05 / −3.12 | −0.73 | 2/5 | 차이 없음 |
| Q1 key/value pop f-LIF − Spikformer(DE) | −1.65 / −1.15 / −3.79 / −0.64 / +1.54 | −1.14 | 1/5 | **나쁨** |
| Q2 pop LIF: query − key/value | +0.82 / +0.76 / −0.49 / +2.25 / +5.78 | +1.83 | 4/5 | **query 좋음** |
| Q2 pop f-LIF: query − key/value | +1.65 / +0.71 / +5.05 / +0.44 / −0.69 | +1.43 | 4/5 | **query 좋음** |

**구조 (사전 규칙):** query form — "좋음" neuron 1개(pop LIF), Q1 두 neuron 평균 +0.69 %p. key/value form은 "좋음" 0개, 평균 −0.94 %p.

### 읽기와 주의 (추론)

- **결합 형태 선택은 분명하다:** query form이 두 neuron 모두에서 key/value form보다 좋다(CinC 10-31의 방향과 같다).
- **Spikformer(DE) 대비 이득은 약하다:** query pop LIF +1.10 %p는 문턱(+1.0) 바로 위이고 fold 1은 −1.30이다. pop f-LIF는 차이 없음. energy 1.15배.
- **lr이 model마다 다르다:** validation이 Spikformer(DE)에는 0.001, Neocortex model 넷에는 0.003을 골랐다. fold 0에서 Spikformer(DE)의 test는 lr 0.003일 때 77.98로 고른 0.001(76.56)보다 높았다(validation은 반대). 그래서 Q1의 +1.10 일부가 lr 차이일 수 있다. 사전 규칙대로 validation 선택을 따른 결과이지만, 같은 lr로 맞춘 비교는 하지 않았다.
- 진단 model(같은 spectrum token)과 견주면: GRU 75.92, Transformer 73.92(SLEEPPSD). query pop LIF 74.16은 그 사이다.
- 이 결과는 순서 사용 자체를 재지 않았다(Neocortex만 섞어 다시 학습, 기억 없는 Neocortex 대조는 not run).

### not run

- 같은 lr로 맞춘 Spikformer(DE) 비교, SNN 안의 순서 / 기억 대조(문맥 섞기, 상태 초기화), seed 여럿, 20-fold 표준 평가.

### Git

- 이 항목, 앞 23:00 분석 항목, `results/flif-v1-sleep{,-lr}/{raw.txt, summary.md, decision.json, selected.json}`, run마다 text 산출물(`logargs.txt`, `log/{final+result.csv, best_log_0.csv, best_epoch.txt, confusion_matrix.csv, neuron_energy.csv, model+info+per+layer.txt}`, `log/last/` 같은 text), `mbip_probe.py`, `results/mbip-probe-20261126/probes.txt`를 한 commit으로 묶고 tag `exp/nsmt-flif-neo-20261126-sleep`를 단다. checkpoint, `test_probs.npz`, TensorBoard event, stdout은 로컬에 둔다.

## 2026-11-27 02:33 KST — 사용자 결정 기록 + 사전 고정 + 구현 (학습 전): (나) 후속 — 같은 lr 비교와 query form의 순서 / 기억 대조 (Sleep-EDF, 32 run). 점검 15/15, 기본 Sleep 경로 재현(값 동일), 요약 script 시험 통과, smoke 4/4

**사용자 결정 (11-27, 원문):** "1. 둘 다 진행해줘." — (나)의 lr을 맞춘 확인과 query form의 순서·기억 확인 둘 다. "2. (가) 우선 시작해보자." — (가) v2(파형 경로 + 간격 sequence 경로, validation으로 기준선부터)를 시작. (가) v2는 따로 기록한다.

**branch / 기준 commit:** `exp/nsmt-flif-neo`, 기준 `0e296adc6`.

### 구현 (기본값이면 지금과 같음)

- `rhythm_data.SleepPsdSet`: `shuffle_ctx`(표본마다 문맥 15 epoch를 무작위 순서로, 대상 epoch는 끝; 순열은 (seed, epoch, 표본)에서 뽑아 학습은 epoch마다 새로, validation / test는 고정), `set_epoch`. `sleep_psd_build(args, seed)`가 `--ctx_shuffle`을 넘긴다.
- `train_rhythm.py`: 학습 dataset에 `set_epoch`가 있으면 epoch마다 부른다(다른 data에는 없음).
- `config.py`: `--ctx_shuffle`, run 폴더 `_cshuf`.
- `scripts/run_sleep.sh`: 조건 접미사 `_cshuf`(문맥 섞기), `_nml`(기억 없는 Neocortex, 기존 `--neo_memoryless`: token마다 Neocortex를 따로 돌림), query form에만.

### run (32개, suite `flif-v1-sleep2`, seed 42)

| 묶음 | 조건 | lr | fold | run |
|---|---|---|---|---|
| 같은 lr | Spikformer(DE) | 0.003 | 1–4 | 4 |
| 같은 lr | query pop LIF / pop f-LIF | 0.001 | 1–4 | 8 |
| 순서 | query pop LIF / pop f-LIF + 문맥 섞기 | 0.003 | 0–4 | 10 |
| 기억 | query pop LIF / pop f-LIF + 기억 없는 Neocortex | 0.003 | 0–4 | 10 |

fold 0의 lr 0.001 / 0.003 값과 기존 fold 1–4는 1단계(`flif-v1-sleep-lr`)와 본 비교(`flif-v1-sleep`)의 run을 쓴다.

### 판정 (사전 고정, `summarize_sleep2.py`; test macro-F1 %, fold 5쌍; 문턱: 평균 ≥ +1.0이고 4/5 이상 양수 = 좋음, ≤ −1.0이고 4/5 이상 음수 = 나쁨, 그 밖 = 차이 없음)

- **L (같은 lr):** lr 0.003과 0.001 각각에서 query pop <n> − Spikformer(DE). neuron마다: 두 lr 모두 좋음 = "같은 lr에서 Spikformer(DE)를 넘음", 하나만 = "lr에 달림", 없음 = "지지 안 됨".
- **O (순서):** query pop <n> − 같은 model + 문맥 섞기(lr 0.003). 좋음 = Neocortex가 epoch 순서에서 이득을 얻음. (Hippocampus는 bias가 꺼져 있고 head는 대상 token을 읽으므로, 문맥 섞기는 Neocortex만 순서를 잃게 한다.)
- **M (기억):** query pop <n> − 같은 model + 기억 없는 Neocortex(lr 0.003). 좋음 = epoch 사이에 이어지는 Neocortex 상태가 도움.
- 보고만: accuracy, N1 F1, syops 에너지, 발화율.
- fail closed: 필요한 (model, lr, fold)가 한 줄씩, epoch 30, batch 64, seed 42, 값 유한, SKIP 없음, suite마다 sha 하나. 이번 suite는 새 code로 돈다 — 기본 Sleep 경로가 이전 run을 그대로 재현함을 아래 smoke로 확인했다.

### 점검

- `check_sleep.py` **15/15 PASS**(기존 10 + 새 5): 섞은 test 표본이 같은 15 epoch를 담고 대상은 끝에 남음, test 순서 고정, 학습 순서는 epoch마다 바뀜, 표본마다 순서가 다름(40/40), `--ctx_shuffle`이 없으면 `set_epoch` 뒤에도 표본이 그대로.
- **기본 Sleep 경로 재현:** 고친 code로 1 epoch smoke를 다시 돌린 query pop LIF, Spikformer(DE)의 test score, accuracy, class F1, energy가 이전 smoke(`smoke-sleep-20261126b`)와 **모든 자리까지 같다**.
- `summarize_sleep2.py` 시험(가짜 suite): 심어 둔 답 두 벌(L "넘음" / "지지 안 됨" / "lr에 달림", O, M)을 그대로 냄; 멈춰야 하는 6경우(줄 빠짐, SKIP, sha 둘, 중복, 예상 밖 줄, nan) 모두 멈춤. 첫 시험에서 내 기대값 하나가 틀렸다(심어 둔 값으로는 "지지 안 됨"이 맞았음) — script가 아니라 내 계산 실수였고, "lr에 달림"을 따로 심어 확인했다.

### smoke (실험 아님)

- `results/smoke-sleep2-20261127/raw.txt` 4 run(1 epoch): 위 재현 2개 + `q_pop_lif_cshuf`(run 폴더 `_cshuf`), `q_pop_flif_nml`(`_nomem`). RESULT 4, SKIP 0.

### 실행

- tmux `flif_sleep2`: `bash nsmt_flif_v1/classification/scripts/sleep2_driver.sh 0,1,2,3,0,1,2,3`(큐 `scripts/queues/sleep2-20261127.txt`, pool 로그 `results/flif-v1-sleep2-pool.log`). 끝에 `summarize_sleep2.py`.

### 한계

- seed 하나 / fold. 문맥 섞기와 기억 없는 대조는 lr 0.003에서만.
- 섞기는 표본마다 다른 순열이라 "순서 정보 전부"를 지운다. 어떤 순서 성질(예: 직전 epoch의 위치)이 중요한지는 가르지 않는다.

### Git

- 이 항목과 code 변경(`rhythm_data.py`, `train_rhythm.py`, `config.py`, `scripts/run_sleep.sh`), `check_sleep.py`, `summarize_sleep2.py`, `scripts/sleep2_driver.sh`, smoke `raw.txt`를 사전 고정 commit으로 묶어 push 한 뒤 시작한다. 도는 동안 commit하지 않는다.

## 2026-11-27 02:34 KST — 사전 고정 (학습 전, validation만): (가) v2 0단계 — "파형 경로 + 간격 sequence 경로" 기준 model 고르기. DS2는 쓰지 않는다

**사용자 결정 (11-27):** "(가) 우선 시작해보자." 근거: 23:00 분석(파형 입력 때문에 S를 못 찾음; 간격 sequence만으로 validation S F1 49–54).

**목적:** S와 V를 둘 다 쓸 만하게 찾는 기준 model을 DS1 validation만으로 정한다. 이 기준이 서야 1단계(DS2)에서 과거 간격의 축적·순서, 확장 간격 요약, 순서 없는 과거 집합 같은 대조(사용자 분석 A)를 비교할 수 있다.

**data:** MBIP와 같다(DS1 → DS2, MLII, causal high-pass, 창 R − 0.25 .. R + 0.40 s, beat마다 표준화, pre-RR). 단 target은 **기록 안에서 앞에 beat가 81개 이상** 있는 것으로 바꾼다(1단계에서 과거 80 간격의 긴 평균을 쓰는 대조와 같은 target 집합을 쓰려고). 학습 / validation 기록은 MBIP와 같다.

**model (`mbip2.py`, 새 파일):** 파형 경로 = 현재 beat 창(117) → MLP(128); 간격 경로 = 과거 16 beat + 현재의 pre-RR 17개 → 2층 GRU(64); 두 출력을 이어 붙여 MLP → 4 class. 학습은 MBIP와 같음(AdamW 1e-3, wd 1e-2, warm-up 1 + cosine, 30 epoch, batch 256, clip 1), seed 42, validation 4-class macro-F1 최고 epoch.

**후보 4개:** 손실 {class 가중, 가중 없음} × 파형 경로 출력 dropout {0, 0.5}.

**고르는 규칙:** validation S F1 ≥ 30이고 V F1 ≥ 70인 후보 중 validation macro-F1이 가장 높은 것. 하나도 없으면 1단계로 가지 않고 사용자에게 보고한다. 비교용(고르지 않음): 간격 sequence만(파형 없음), 파형만(간격 경로 없음).

**Git:** 지금 Sleep pool(`flif_sleep2`)이 돌고 있어 commit하지 않는다. 이 항목과 `mbip2.py`, 결과는 pool이 끝난 뒤 commit한다.

## 2026-11-27 02:35 KST — 결과 (validation만): (가) v2 0단계 — **통과한 후보 없음.** 파형 경로와 간격 경로를 이어 붙인 model 넷 모두 validation S F1 13.9–28.6으로 문턱 30에 못 미친다(가장 가까운 것: 가중 없음 + 파형 dropout 0.5, S 28.6 / V 77.8). 간격 경로만 쓰면 S 50.6, 파형만 쓰면 7.7. 사전 규칙대로 1단계(DS2)로 가지 않고 사용자에게 보고한다

**실행:** `mbip2.py`, seed 42, 30 epoch, target = 앞 beat 81개 이상(학습 40,819 / validation 8,401), 출력 `results/mbip2-stage0-20261127/stage0.txt`. Sleep pool(`flif_sleep2`)과 다른 대화의 작업이 같은 GPU에서 돌았다.

| 손실 | 파형 dropout | 경로 | val S F1 | S Se | S +P | S 예측 / 실제 | V F1 | N F1 | F F1 | macro-F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| 가중 | 0 | 둘 다 | 13.9 | 26.0 | 9.5 | 846 / 308 | 81.8 | 92.5 | 5.0 | 48.3 |
| 가중 없음 | 0 | 둘 다 | 24.0 | 27.9 | 21.1 | 408 / 308 | 81.1 | 96.7 | 18.2 | 55.0 |
| 가중 | 0.5 | 둘 다 | 14.8 | 13.3 | 16.7 | 246 / 308 | 72.6 | 92.7 | 1.3 | 45.4 |
| 가중 없음 | 0.5 | 둘 다 | **28.6** | 26.6 | 30.8 | 266 / 308 | 77.8 | 96.9 | 8.9 | 53.1 |
| 가중 | 0 | 간격만 (비교) | 50.6 | 45.5 | 57.1 | 245 / 308 | 46.7 | 95.1 | 0.0 | 48.1 |
| 가중 | 0 | 파형만 (비교) | 7.7 | 5.8 | 11.3 | 159 / 308 | 47.3 | 88.0 | 2.9 | 36.5 |

**읽기 (추론):** 두 경로를 이어 붙이기만 해서는 파형 쏠림이 풀리지 않는다. 간격 경로가 있어도 model은 S를 모양으로 정하려 한다(가중 손실이면 S를 846개나 부른다). dropout과 가중 없음이 조금 돕지만(28.6) 간격만 쓴 50.6에 한참 못 미친다.

**사용자에게 낼 선택지:** (가-1) 질문을 리듬으로 좁힘 — 파형 없이 간격만 쓰는 model로 "과거 간격의 순서·축적이 요약 통계를 넘는가"를 DS2 S로 잰다(사용자 분석 A의 "과거 간격 sequence" 대조가 중심). (가-2) 두 경로를 유지하되 파형 경로가 S를 정하지 못하게 다시 설계(예: S 판정은 간격 경로 head가 맡고 파형 경로는 N / V / F만 배움)하고 0단계를 다시 한다.

**Git:** pool이 끝난 뒤 이 항목, `mbip2.py`, `results/mbip2-stage0-20261127/stage0.txt`를 commit한다.

## 2026-11-27 02:54 KST — 사용자 결정 기록 + 사전 고정 + 구현 (학습 전): PTB(PPT의 심전도 dataset) 순서 확인 시험, 24 run. data 검증(198명 label 일치, 환자 단위 분할 142 / 28 / 28), 점검 10/10 + 기존 30/30 · 24/24, 요약 script 시험 통과, smoke 5/5. **Sleep 후속 pool이 끝난 뒤 commit하고 시작한다**

**사용자 질문 / 결정 (11-27, 원문):** "PPT 논문에서 검증에 활용한 time-series dataset을 고려해보는 것은 어때?" → 내 검토(PTB 후보 1, MS-HAR 후보 2, Gilon은 요청 필요, Sleep EEG / EMOPain / UEA는 제외; PPT의 근거는 test 때만 섞은 하락이라 다시 학습으로 확인 필요). 이어서 "1. 지금 우리가 이야기하는 '순서'는 patch token의 순서가 맞지? 2. 확인 시험을 진행하면서, 지금 사용하는 구체적인 확인 방법에 대해서 설명해줘." → 확인 시험 진행.

**data (`nsmt_flif_v1/classification/dataset/ppt_ptb/`, Git 제외):**
- PPT 저자 Google Drive(`eai-lab/PPT` readme의 link)에는 PTB의 분할 CSV(train / val / test_label.csv)만 있고 신호 file이 없다(MS-HAR도 학습 신호가 없다). 분할 CSV를 받았다: 62,370 표본, 환자 142 / 28 / 28, **겹침 없음**.
- 신호는 같은 출처의 Medformer 공개본(COMET 전처리; Medformer README의 Google Drive file `14fBIXc2gSHm00wLaejNIsPgitc-wZdXu`, 1,420,305,551 byte, SHA256 `dataset/ppt_ptb/medformer_ptb.zip.sha256`)을 받았다. COMET의 figshare 사본은 이 서버에서 빈 응답(HTTP 202)이었다. 내용: 198명, 박동 64,356개, 각 [300점(250 Hz, R-peak에서 시작, 0 채움), 15 lead], `allow_pickle=False`로만 읽었다(pickle file 없음).
- **PPT 분할과 대조:** 환자 id와 label이 198 / 198 일치. PPT의 표본 수(62,370)는 환자마다 조금 적고(예: 370 → 360), `trial_id`(1–5,395)는 박동 번호가 아니어서 PPT의 정확한 표본을 재현할 수 없다. **환자 분할은 PPT 그대로, 표본은 그 환자의 박동 전부(64,356)**를 쓴다 — 학습 55,621 / validation 3,543 / test 5,192(MI / 정상 = 47,807 / 7,814, 2,300 / 1,243, 3,758 / 1,434).
- 도구: `gdown`을 scratchpad에만 설치(환경은 바꾸지 않음).

**구현:** `ppt_data.py`(새 파일; 지금 도는 Sleep pool이 import하는 `oc_data.py`는 건드리지 않음), `order_check.py`에 level `PTB`(token = 10점 × 15 lead = 150값, 30개; PPT 지도 학습의 patch 10)와 `PTB30`(30점, 10개; token 크기 영향 보고용), `run_oc.sh`에 PTB = seed 대응, `check_oc3.py`, `summarize_oc3.py`, `scripts/{make_queue_oc3.sh, oc3_driver.sh}`.

**시험 (다른 진단과 같은 틀):** model = GRU(2층, 마지막 step) / Transformer(2층, 학습되는 위치 embedding, token 평균), 원 순서 vs 표본마다 매번 새로 섞은 순서(학습·validation·test 모두), AdamW 1e-3, wd 1e-2, warm-up + cosine, 30 epoch, batch 256, CE(가중 없음), validation macro-F1 최고 epoch로 test. seed 42 / 7 / 2026. 2 level × 4 조건 × 3 seed = **24 run**.

**판정 (사전 고정, `summarize_oc3.py`; PTB만 판정, PTB30은 보고):** test macro-F1(2 class), d_m = m 원 순서 − m 섞은 순서, V_B = 두 model 중 큰 평균. 강함 ≥ 3.0이고 3/3, 중간 ≥ 1.0이고 ≥ 2/3, 그 밖 약함. **강함 = 순서 주장의 후보 과제(시험 전에 사용자에게 말한 조건 "3 %p 이상"), 중간 = 약한 후보, 약함 = 후보 아님.** 보고만: accuracy 차이, 최고 원 순서 − 최고 섞은 순서, PPT식 test 때만 섞은 하락(PPT Table 3: PatchTST 78.6 → 76.3, PITS 82.0 → 71.6 accuracy), PTB30.

**점검:** `check_oc3.py` **10/10**(박동 수와 모양, 환자 분할 겹침 없음, 모든 환자가 PPT 분할·label과 같음, 환자당 label 하나, token j = 점 jP..jP+P−1의 15 lead 전부, 분할 = PPT 환자, 섞어도 표본의 token 집합 유지; PTB와 PTB30 각각). 기존 `check_oc.py` 30/30, `check_oc2.py` 24/24 다시 통과. `summarize_oc3.py` 시험: 심어 둔 답 세 벌(강함 / 중간 / 약함), 멈춰야 하는 6경우 모두 멈춤.

**smoke (실험 아님):** `results/smoke-oc3-20261127/raw.txt`(1 epoch 5 batch, 3 run) + `-ep1`(1 full epoch 2 run): RESULT 5, SKIP 0. 1 epoch 약 7 s, 최대 memory 1.4 GB. (smoke의 sha 칸은 아직 commit 전 HEAD `43afbb75e`다.)

**실행 (예정):** Sleep 후속 pool(`flif_sleep2`)이 끝나고 그 결과와 이 사전 고정을 commit · push 한 뒤, tmux `flif_oc3`: `bash nsmt_flif_v1/classification/scripts/oc3_driver.sh 0,1,2,3,0,1,2,3`.

**한계:** PPT와 표본 집합이 조금 다르다(64,356 vs 62,370). 단일 박동(1.2 s)이라 (A) 긴 축적은 재지 않는다. 순서는 시간 축 patch 순서만 섞는다(PPT의 channel별 섞기와 다름: 우리는 15 lead를 같이 옮긴다).

**not run:** MS-HAR(PPT 전처리 신호가 공개 Drive에 없어 원 data에서 다시 만들어야 함), Gilon(요청 필요), 우리 SNN의 PTB 학습.

## 2026-11-27 04:26 KST — 결과: (나) 후속 — 같은 lr 비교와 query form의 순서 / 기억 대조 (32 run, 사전 고정 `43afbb75e`) — **query form의 이점은 lr에 달려 있고(pop LIF: lr 0.001에서 +1.56 "좋음", lr 0.003에서 +0.13 "차이 없음"; pop f-LIF 지지 안 됨), Neocortex의 순서 몫과 기억 몫은 두 neuron 모두 "차이 없음"이다.** 21:54 비교의 "query pop LIF 좋음(+1.10)"은 일부가 lr 차이였다

**실행:** tmux `flif_sleep2`, 02:33:42 – 04:25:51, **RESULT 32 / 32, SKIP 0**, sha 하나(`43afbb75e`). 다른 대화의 ETT 작업 8개가 같은 GPU를 함께 썼다. 요약 `results/flif-v1-sleep2/{summary.md, decision.json}`(driver가 `summarize_sleep2.py`로 냄).

### 결과 (test macro-F1 %, fold 0–4)

| model | lr | macro-F1 | accuracy | N1 F1 | syops energy µJ |
|---|---|---|---|---|---|
| Spikformer(DE) | 0.001 | 73.06 ± 3.65 | 79.75 | 36.6 | 16.14 |
| Spikformer(DE) | 0.003 | 74.03 ± 3.27 | 81.06 | 34.8 | 16.12 |
| query pop LIF | 0.001 | 74.62 ± 3.88 | 81.06 | 36.9 | 18.19 |
| query pop LIF | 0.003 | 74.16 ± 3.26 | 80.50 | 37.4 | 18.55 |
| query pop f-LIF | 0.001 | 73.13 ± 3.03 | 79.93 | 34.7 | 18.22 |
| query pop f-LIF | 0.003 | 73.35 ± 3.29 | 79.96 | 36.5 | 18.63 |
| query pop LIF + 문맥 섞기 | 0.003 | 73.63 ± 3.15 | 80.40 | 36.2 | 18.54 |
| query pop f-LIF + 문맥 섞기 | 0.003 | 73.99 ± 3.19 | 80.74 | 37.0 | 18.45 |
| query pop LIF + 기억 없는 Neocortex | 0.003 | 73.41 ± 2.74 | 80.17 | 36.0 | 16.23 |
| query pop f-LIF + 기억 없는 Neocortex | 0.003 | 72.89 ± 4.06 | 79.96 | 34.6 | 16.49 |

| 비교 | fold별 d | 평균 | 양수 | 판정 |
|---|---|---|---|---|
| L pop LIF, lr 0.003 | +0.26 / −3.34 / +1.04 / +2.21 / +0.47 | +0.13 | 4/5 | 차이 없음 |
| L pop LIF, lr 0.001 | +0.24 / +4.44 / +1.07 / +0.77 / +1.26 | +1.56 | 5/5 | **좋음** |
| L pop f-LIF, lr 0.003 | −1.42 / −2.49 / +1.07 / +0.80 / −1.34 | −0.68 | 2/5 | 차이 없음 |
| L pop f-LIF, lr 0.001 | −2.65 / +0.26 / +1.08 / +0.57 / +1.07 | +0.07 | 4/5 | 차이 없음 |
| O pop LIF (원 순서 − 문맥 섞기) | +0.69 / −1.05 / +0.63 / +1.52 / +0.87 | +0.53 | 4/5 | 차이 없음 |
| O pop f-LIF | −1.17 / −1.86 / +1.27 / −0.03 / −1.37 | −0.63 | 1/5 | 차이 없음 |
| M pop LIF (기억 있음 − 없음) | +1.56 / −2.04 / +1.70 / +2.36 / +0.18 | +0.75 | 4/5 | 차이 없음 |
| M pop f-LIF | −0.77 / +1.58 / −1.13 / +1.00 / +1.64 | +0.47 | 3/5 | 차이 없음 |

**사전 규칙의 읽기:** pop LIF = "lr에 달림", pop f-LIF = "지지 안 됨". 순서(O)와 기억(M)은 두 neuron 모두 "차이 없음".

### 읽기 (추론)

- **21:54 비교의 "query pop LIF 좋음"은 lr 차이를 일부 안고 있었다.** Spikformer(DE)는 validation이 0.001을 골랐지만 0.003에서 test가 +0.97 %p 높았다(74.03). 같은 lr 0.003에서는 query pop LIF가 +0.13이다.
- **SNN 안에서 Neocortex는 epoch 순서를 쓰지 않는다**(섞어 다시 학습해도 차이 없음). 같은 spectrum token에서 진단용 GRU는 순서 몫이 +1.60(5/5)이었다(21:47). 과제에는 순서 정보가 조금 있지만 지금 query form의 Neocortex는 그것을 점수로 바꾸지 못한다.
- **기억 없는 Neocortex도 거의 같다**(+0.75 / +0.47, 차이 없음)이고 energy는 더 낮다(16.2–16.5 µJ). 문맥 epoch를 모으는 일은 Hippocampus attention(순서는 못 보지만 16 epoch 전부를 봄)이 하는 것으로 보인다.
- 이 양상은 ETT, MIT-BIH에서 본 것과 같다: Neocortex가 있어도 순서·기억으로 얻는 점수가 보이지 않는다.

### 한계

- fold마다 seed 하나, 5 fold, fold 사이 표준편차 3–4 %p. 순서 / 기억 대조는 lr 0.003에서만 했다.

### Git

- 이 항목, `results/flif-v1-sleep2/{raw.txt, summary.md, decision.json}`, run마다 text 산출물을 commit하고 tag `exp/nsmt-flif-neo-20261127-sleep2`를 단다. 같은 commit에 앞의 02:34 / 02:35 항목((가) v2 0단계), `mbip2.py`, `results/mbip2-stage0-20261127/stage0.txt`를 넣는다. PTB 사전 고정(02:54 항목과 code)은 다음 commit으로 따로 한다.

## 2026-11-27 04:31 KST — 결과: PTB 순서 확인 시험 (24 run, 사전 고정 `4320724aa`) — **PTB(token 10점)는 "중간" → 약한 후보.** GRU의 순서 몫은 평균 +5.33 %p지만 seed마다 −3.25 / +13.62 / +5.63으로 크게 흔들리고(2/3), Transformer는 +1.10(1/3)이다. token을 30점으로 키우면 순서 몫이 사라진다(GRU +0.31, Transformer −2.52)

**실행:** tmux `flif_oc3`, 04:27:10 – 04:30:36, **RESULT 24 / 24, SKIP 0**, sha 하나(`4320724aa`). run 평균 PTB 63 s, PTB30 53 s, 최대 memory 1.4 GB. 다른 대화의 작업이 같은 GPU를 함께 썼다. 요약 `results/flif-v1-oc3/{summary.md, decision.json}`.

### 결과 (test %, seed 42 / 7 / 2026, 평균 ± 표준편차)

| level | 조건 | macro-F1 | accuracy | test 때만 섞은 test (macro-F1 / acc, 보고) |
|---|---|---|---|---|
| PTB (token 10점, 30개) | gru 원 순서 | 84.04 ± 5.00 | 88.93 ± 2.90 | 53.48 / 74.29 |
| | gru 섞음 | 78.71 ± 3.62 | 85.42 ± 1.69 | — |
| | tf 원 순서 | 77.21 ± 2.94 | 84.47 ± 1.87 | 76.29 / 84.16 |
| | tf 섞음 | 76.11 ± 3.47 | 83.64 ± 1.60 | — |
| PTB30 (token 30점, 10개; 보고) | gru 원 순서 | 79.01 ± 3.51 | 85.89 ± 1.64 | 54.06 / 74.47 |
| | gru 섞음 | 78.71 ± 1.67 | 84.82 ± 0.74 | — |
| | tf 원 순서 | 74.18 ± 3.60 | 83.15 ± 1.80 | 71.42 / 81.98 |
| | tf 섞음 | 76.70 ± 3.40 | 84.01 ± 2.10 | — |

| 비교 (macro-F1) | seed별 d | 평균 | 양수 |
|---|---|---|---|
| PTB gru 원 순서 − 섞음 | −3.25 / +13.62 / +5.63 | **+5.33** | 2/3 |
| PTB tf 원 순서 − 섞음 | +4.37 / −1.01 / −0.05 | +1.10 | 1/3 |
| PTB30 gru | +1.52 / −4.49 / +3.88 | +0.31 | 2/3 |
| PTB30 tf | −2.11 / −2.47 / −2.98 | −2.52 | 0/3 |

- 사전 규칙: PTB = **중간**(V_B +5.33, gru, 2/3; 강함은 3/3이 필요) → **약한 후보**. PTB30 = 약함(보고).
- 보고만: accuracy로는 gru +3.51(2/3), tf +0.83. PPT식 test 때만 섞은 accuracy 하락은 gru 14.63, tf 0.31(PPT Table 3: PatchTST 2.3, PITS 10.4). 다시 학습한 차이와 비교하면 GRU에서 다시 크게 부풀려진다.

### 읽기 (추론)

- PTB의 순서 신호는 **가는 token(10점 = 40 ms)에서만** 보이고 30점 token에서는 사라진다. 박동 안의 순서 정보가 120 ms 조각 안에 대부분 담긴다는 뜻이다(MIT-BIH의 17점 vs 32점과 같은 양상).
- **흔들림이 크다:** test는 환자 28명이고 GRU 원 순서의 macro-F1 표준편차가 5.0이다. seed 셋으로는 +5.33이 우연인지 가를 수 없다. 더 확인하려면 seed를 늘리거나 환자 분할을 여러 번 바꿔야 한다(not run).
- 이 시험은 과제의 성질만 잰다. 우리 SNN(token 10점이면 30 step)이 이 순서를 쓰는지는 따로 재야 한다.

### not run

- seed / 환자 분할 추가, 우리 SNN의 PTB 학습, MS-HAR.

### Git

- 이 항목과 `results/flif-v1-oc3/{raw.txt, summary.md, decision.json}`, run마다 `logargs.txt`, `log/{best_log_0.csv, final+result.csv}`를 commit하고 tag `exp/nsmt-flif-neo-20261127-ptb`를 단다.

## 2026-11-27 16:19 KST — 사용자 결정 기록 + 사전 고정 + 구현 (학습 전): Neocortex membrane potential 출력과 축적 aux loss (Sleep-EDF, 60 run, lr 0.003). 기본 경로 동일 16/16 + 15/15, 기본 Sleep smoke 재현(값 동일), 점검 13/13, 명령줄 점검 10/10, 요약 script 시험 통과, smoke 8/8

**사용자 질문 (11-27, 원문 요지):** "energy 증가를 감수하고, neocortex network에서 cross-attention으로 검색할 때, spike 출력 대신 membrane potential을 사용하는 것은 어떻게 생각해? (1) 마지막 layer의 LIF의 membrane potential (2) 모든 layer의 (각 time step 별) 평균값 membrane potential", "지금 현재는 single block이지?", "aux loss를 수정해서 neocortex가 '시간 순서', '축적'을 더 잘 학습할 수 있도록 할 수 있을까? 선행 연구를 근거로". 내 답: (1)을 권함(membrane shortcut 흐름 u가 이미 앞 층들의 기여를 더해 담고 있고, 층 평균은 입력에 가까운 embedding 층을 섞어 기억 신호를 흐림); 구조는 Hippocampus block 1개(T_h 4) + Neocortex embedding neuron + NeoLayer 2층(membrane shortcut, population neuron); aux 후보는 순서(PPT ICLR 2025, Shuffle and Learn ECCV 2016, ALBERT 문장 순서 ICLR 2020)와 축적(Trinh et al. ICML 2018의 무작위 시점 과거 복원, CPC 2018) — 서지는 이번에 원문을 다시 확인하지 않았다고 밝힘.

**사용자 결정 (11-27, 원문):** "1. 진행" — membrane potential 출력 시험(내 권고 설정: (1) 마지막 층, Sleep-EDF, 순서 / 기억 대조와 같은 lr의 Spikformer(DE) 비교 포함). "2. 축적만 우선 진행" — 축적 aux만.

**branch / 기준 commit:** `exp/nsmt-flif-neo`, 기준 `a5603f85a`.

### 구현 (기본값이면 지금과 같음)

- `neurons.py`: `analog='pre'` = soma의 reset 전 membrane(subtract reset에서 reset 뒤 값 + θ·spike).
- `layers.NeoNeuron`: `_want_mem` 표시가 있으면 spike와 reset 전 membrane을 함께 낸다(module 호출로 지나가 hook이 그대로 작동). `layers` SSA: `q_once`가 켜지면 query 쪽 `q_linear`를 T_h step마다가 아니라 한 번 계산해 복사한다(Neocortex 출력은 T_h step마다 같으므로 값이 같음).
- `model.py`: `--neo_readout mem` = 마지막 NeoLayer soma의 reset 전 membrane(실수)을 Hippocampus query로 보낸다(query는 지금처럼 q_linear → BN → LIF로 다시 spike); 이때 `q_once`를 켠다. `--aux_past rand` = 축적 aux(Trinh et al. 2018 식): token t = 1..N−1마다 지연 d를 {1..t}에서 고르고, t의 Neocortex 출력(spike, 또는 mem일 때 membrane)과 d의 one-hot으로 작은 MLP가 원 입력 token t − d를 복원한다(학습 때만; 추론 energy 없음). 가중치는 train_rhythm 규칙대로 (1 − α) CE + α MSE, α = 0.1. decoder는 다른 모든 module 뒤에 CPU RNG를 갈라 만들어, 나머지 parameter의 초기값이 그대로다.
- `config.py` / `load_model.py`: 두 option 전달, run 폴더 `_nromem`, `_aprand`.
- `scripts/run_sleep.sh`: 접미사를 겹쳐 쓸 수 있게 바꿈 — `_mem`, `_acc`(α 0.1), `_cshuf`, `_nml`. 기존 조건의 명령줄은 같다(가짜 python으로 10조건 확인).

### run (60개, suite `flif-v1-sleep3`, lr 0.003, seed 42, fold 0–4)

query pop LIF / pop f-LIF × {`mem`, `acc`, `mem_acc`, `mem_cshuf`, `mem_nml`, `acc_cshuf`} × 5 fold. 비교 기준(이미 있음, 같은 lr 0.003): query spike model(`flif-v1-sleep-lr` fold 0, `flif-v1-sleep` fold 1–4), Spikformer(DE)(`flif-v1-sleep-lr` fold 0, `flif-v1-sleep2` fold 1–4), spike model의 `_cshuf` / `_nml`(`flif-v1-sleep2`).

### 판정 (사전 고정, `summarize_sleep3.py`; test macro-F1 %, fold 5쌍; 평균 ≥ +1.0이고 4/5 이상 양수 = 좋음, ≤ −1.0이고 4/5 이상 음수 = 나쁨, 그 밖 = 차이 없음)

- **E (바꾼 것의 효과):** mem − spike, acc − spike, mem+acc − spike.
- **S (같은 lr의 Spikformer(DE) 대비):** mem, acc, mem+acc − Spikformer(DE).
- **O (순서):** mem − mem 문맥 섞기, acc − acc 문맥 섞기. (spike model은 차이 없음이었다.)
- **M (기억):** mem − mem 기억 없는 Neocortex. (spike model은 차이 없음이었다.)
- **읽기 (neuron마다):** S가 좋음이고 O 또는 M이 좋음 = "기준 model 후보"; S만 좋음 = "Spikformer(DE)는 넘지만 Neocortex 순서·기억 몫은 보이지 않음"; O / M만 좋음 = "Neocortex 순서·기억은 쓰이지만 Spikformer(DE)는 못 넘음"; 둘 다 아님 = "둘 다 아님". mem+acc는 자체 대조가 없어 S만 읽는다.
- 보고만: syops energy와 Spikformer(DE) 대비 배율, accuracy, N1 F1.
- fail closed: 필요한 줄이 한 번씩, epoch 30, batch 64, seed 42, 값 유한, SKIP 없음, suite마다 sha 하나. 새 suite는 새 code로 돈다 — 기본 Sleep 경로가 이전 smoke를 그대로 재현함을 확인했다.

### 점검

- 기본 경로 동일: 고치기 전 저장 → 고친 뒤 비교, `fw_identity_xnor.py` **16/16**, `fw_identity_head.py` **15/15 identical**.
- `check_mem.py` **13/13**: 두 option이 공유 parameter의 초기값을 바꾸지 않음(aux는 decoder만 추가); spike = reset 전 membrane ≥ θ인 곳과 정확히 같음, reset 뒤 = reset 전 − θ·spike; mem 출력은 실수 [N, B, 1, D]이고 θ로 자르면 spike 출력과 같음; `q_once` = step마다 계산(spike / mem model 모두 차이 0); `q_once`는 mem에서만 켜짐; aux의 지연 d ∈ 1..t, 목표 = 원 token t − d, 출력 모양과 손실 유한, test 때 decoder 호출 없음, mem + aux에서 aux는 membrane을 읽음.
- 기본 Sleep smoke 재현: query pop LIF, Spikformer(DE)(lr 0.001, 1 epoch)의 test 값과 energy가 `smoke-sleep-20261126b`와 **모든 자리까지 같다**.
- 명령줄 점검(가짜 python): 기존 4조건(spike, `_cshuf`, `_nml`, Spikformer(DE))은 α 0과 같은 option, 새 6조건은 의도한 option과 α(acc만 0.1).
- `summarize_sleep3.py` 시험: 심어 둔 읽기 6개를 그대로 냄, 멈춰야 하는 6경우 모두 멈춤. 기준 suite에 필요한 줄 35개가 모두 있음.

### smoke (실험 아님; `results/smoke-sleep3-20261127/raw.txt`, 1 epoch)

RESULT 8, SKIP 0. **energy(syops):** spike query pop LIF 17.47 µJ → mem 27.41 µJ(MAC 2.22 M → 4.58 M: q_linear를 한 번, 실수 입력으로 16 × 384 × 384 = 2.36 M MAC; 11-27 추정 약 28 µJ와 맞음), acc는 18.77 µJ(decoder는 추론에 없음). Spikformer(DE) 15.10 µJ.

### 실행

- tmux `flif_sleep3`: `bash nsmt_flif_v1/classification/scripts/sleep3_driver.sh 0,1,2,3,0,1,2,3`(큐 `scripts/queues/sleep3-20261127.txt`, pool 로그 `results/flif-v1-sleep3-pool.log`). 끝에 `summarize_sleep3.py`.

### 한계

- lr 0.003 하나, fold마다 seed 하나, aux 가중치 α = 0.1 하나.
- membrane은 마지막 층 soma만 읽는다(member 4개의 상태는 쓰지 않음).
- 실수 query 입력은 Spikformer(DE)에 없는 통로다.

### not run

- (2) 층 평균 membrane, 순서 aux(PPT식), lr 0.001, graded spike, MIT-BIH / ETT / PTB에서의 같은 시험.

### Git

- 이 항목과 code(`neurons.py`, `layers.py`, `model.py`, `config.py`, `load_model.py`, `scripts/run_sleep.sh`), `check_mem.py`, `summarize_sleep3.py`, `scripts/sleep3_driver.sh`, smoke `raw.txt`를 사전 고정 commit으로 묶어 push 한 뒤 시작한다. 도는 동안 commit하지 않는다.

## 2026-11-27 19:47 KST — 결과: Neocortex membrane potential 출력과 축적 aux loss (Sleep-EDF, 60 run, 사전 고정 `3db4bebde`) — **둘 다 효과가 보이지 않는다.** pop LIF / pop f-LIF 모두 spike 출력 대비(E), 같은 lr의 Spikformer(DE) 대비(S), 순서(O), 기억(M)이 "차이 없음"이다. 예외 하나: pop f-LIF + membrane에서는 문맥을 섞은 쪽이 더 좋다(O −1.31, "나쁨"). 사전 규칙의 읽기는 여섯 변형 모두 "둘 다 아님" 또는 "Spikformer(DE)를 넘지 못함". membrane 출력의 energy는 Spikformer(DE)의 1.72–1.73배

**실행:** tmux `flif_sleep3`, 16:20:10 – 19:45:42, **RESULT 60 / 60, SKIP 0**, sha 하나(`3db4bebde`). 다른 대화의 작업이 같은 GPU를 함께 썼다. 요약 `results/flif-v1-sleep3/{summary.md, decision.json}`(driver가 `summarize_sleep3.py`로 냄).

### 결과 (test macro-F1 %, lr 0.003, fold 0–4)

| model | pop LIF | pop f-LIF | energy × Spikformer(DE) |
|---|---|---|---|
| Spikformer(DE) | 74.03 ± 3.27 | (같음) | 1.00 |
| query, spike 출력 | 74.16 ± 3.26 | 73.35 ± 3.29 | 1.15 / 1.16 |
| + membrane 출력 | 74.63 ± 3.40 | 73.23 ± 3.55 | 1.73 / 1.72 |
| + 축적 aux | 73.87 ± 3.79 | 73.94 ± 2.26 | 1.20 / 1.21 |
| + 둘 다 | 74.17 ± 3.72 | 74.24 ± 3.57 | 1.73 / 1.72 |
| membrane + 문맥 섞기 | 74.11 ± 2.80 | 74.54 ± 3.14 | 1.73 / 1.72 |
| membrane + 기억 없는 Neocortex | 74.60 ± 2.66 | 73.36 ± 2.44 | 1.68 / 1.69 |
| 축적 aux + 문맥 섞기 | 73.76 ± 3.17 | 74.21 ± 3.21 | 1.21 / 1.22 |

| 판정 | pop LIF (평균, 양수 fold) | pop f-LIF |
|---|---|---|
| E1 membrane − spike | +0.48 (4/5) 차이 없음 | −0.12 (1/5) 차이 없음 |
| E2 aux − spike | −0.28 (1/5) 차이 없음 | +0.58 (3/5) 차이 없음 |
| E3 둘 다 − spike | +0.01 (3/5) 차이 없음 | +0.88 (4/5) 차이 없음 |
| S membrane − Spikformer(DE) | +0.60 (3/5) 차이 없음 | −0.80 (1/5) 차이 없음 |
| S aux − Spikformer(DE) | −0.16 (3/5) 차이 없음 | −0.09 (3/5) 차이 없음 |
| S 둘 다 − Spikformer(DE) | +0.14 (3/5) 차이 없음 | +0.21 (3/5) 차이 없음 |
| O membrane 원 순서 − 섞음 | +0.52 (3/5) 차이 없음 | **−1.31 (1/5) 나쁨** |
| O aux 원 순서 − 섞음 | +0.12 (2/5) 차이 없음 | −0.27 (3/5) 차이 없음 |
| M membrane 기억 − 없음 | +0.03 (2/5) 차이 없음 | −0.13 (2/5) 차이 없음 |

### 읽기 (추론)

- **membrane 출력도, 축적 aux도 Neocortex의 순서·기억을 점수로 바꾸지 못했다.** spike 출력에서 본 결과(11-27 04:26)와 같다. Neocortex가 무엇을 내보내든(spike / membrane), 과거를 쥐도록 학습시키든(aux), Sleep-EDF의 이 설정에서는 Hippocampus attention이 16 epoch를 직접 모으는 길로 충분한 것으로 보인다.
- pop f-LIF + membrane에서는 순서를 지우는 쪽이 오히려 1.3 %p 나았다(4/5 fold). 원인은 모른다(추론 없음).
- membrane 출력은 energy만 1.7배로 늘었다.

### 이어서 (사용자 결정 11-27, 같은 날)

- 사용자 결정: "(b) + 지금까지 시도해왔던 수정 사항들에 대해서 standard LIF neuron으로만 재실험 진행", "기본으로 LIF, f-LIF, pop LIF 이렇게 3종만 넣어줘." → 일반 LIF / f-LIF 재실험을 다음 항목에서 사전 고정한다. 앞으로의 기본 neuron = LIF, f-LIF, pop LIF(pop f-LIF는 요청 시만).

### Git

- 이 항목, `results/flif-v1-sleep3/{raw.txt, summary.md, decision.json}`, run마다 text 산출물을 commit하고 tag `exp/nsmt-flif-neo-20261127-sleep3`를 단다.

## 2026-11-27 20:02 KST — 사용자 결정 기록 + 사전 고정 + 구현 (학습 전): 일반 LIF / f-LIF로 Sleep-EDF 수정 사항 재실험 (70 run). 기본 경로 동일 32/32 + 16/16 + 15/15, 기본 Sleep smoke 재현 3/3(값 동일), 점검 30/30(+ 고친 `check_mem.py` 13/13), 명령줄 점검 13/13 + 13 + 거절 3, 요약 script 시험 통과, smoke 15/15

**사용자 질문 (11-27, 원문):** "최근에 그냥 LIF에 대해서는 실험하지 않는 이유가 뭐지?" 내 답: 10-31 query form 결정 이후 Neocortex 비교를 population neuron(pop LIF / pop f-LIF)으로만 돌렸고, 10-21 규칙("population을 함께 넣는다")을 "population만"으로 잘못 좁혀 썼다. 일반 LIF의 membrane 출력은 code가 막혀 있었다(soma가 없는 neuron은 거절).

**사용자 결정 (11-27, 원문):** "1. (b) + (지금까지 시도해왔던 수정 사항들에 대해서 standard LIF neuron으로만 재실험 진행) 2. 기본으로 LIF, f-LIF, pop LIF 이렇게 3종만 넣어줘." — (b) = 일반 LIF와 f-LIF를 spike 출력과 membrane 출력 둘 다로 넣는다. 범위는 내 해석으로 "11-26 ~ 11-27에 Sleep-EDF에서 시험한 수정 사항"이며 사용자에게 그렇게 알렸다. 앞으로 구조 비교의 기본 neuron은 LIF, f-LIF, pop LIF 3종이다(pop f-LIF는 요청 시만).

**branch / 기준 commit:** `exp/nsmt-flif-neo`, 기준 `f30a53609`.

**정정 (append-only):**
- 바로 앞 결과 항목의 머리 시각 "19:47 KST"는 실제 `date` 출력 19:46보다 1분 늦게 적었다.
- 16:19 사전 고정의 `check_mem.py` c2("mem 출력을 θ로 자르면 spike 출력과 같다")는 eval 모드에서 돌았다. 이때 초기 model의 마지막 층은 한 번도 발화하지 않아(발화율 0) **비교할 spike가 없는 빈 통과**였다. 이번에 학습 모드로 바꿔 다시 확인했다: 발화율 2.7 %에서 같다(통과). 그래서 sleep3 결과는 바뀌지 않지만, 그 항목의 "13/13"에는 빈 점검 하나가 들어 있었다. `check_mem.py`의 c2는 이제 발화율 > 1 %도 요구한다.

### 구현 (기본값이면 지금과 같음)

- `neurons.py`: `analog='pre'`를 soma 없는 단일 neuron에도 허용한다. 조건은 정확히 `LIFNeuron` / `FLIFNeuron` class, member 1개, 스스로 발화, 입력 [T, B, D]이다. 읽는 값은 spike를 정하는 membrane, 곧 한 step 적분한 reset 전 값 look = v_t + (I_t − v_t) / τ다(`rhs`와 같은 계산). population neuron에서 soma의 reset 전 값을 읽는 것과 같은 뜻이다. soma 없는 K = 4 population과 reset 뒤 값(analog)은 여전히 거절한다.
- `model.py`: `--neo_readout mem` / `--aux_past rand`의 허용 neuron에 `lif`, `flif`를 더했다(나머지 조건은 그대로).
- `scripts/run_sleep.sh`: 조건 `q_lif`, `q_flif`, `kv_lif`, `kv_flif`를 더했다(일반 spikeDE LIF / f-LIF Neocortex; option은 `run_rhythm_addneo.sh`와 같은 `--neo_neuron lif`, `--neo_neuron flif --neo_alpha 0.5`). 접미사(`_mem`, `_acc`, `_cshuf`, `_nml`)는 `q_lif` / `q_flif`에도 붙는다.

### run (70개, suite `flif-v1-sleep4`, seed 42, fold 0–4)

| 묶음 | 일반 LIF | f-LIF | run |
|---|---|---|---|
| 결합 형태 + lr: `q_lif`, `kv_lif` × lr 0.001 / 0.003 | ✓ | — | 20 |
| 순서 / 기억 대조 (spike 출력): `q_lif_cshuf`, `q_lif_nml` | ✓ | — | 10 |
| membrane / 축적 aux / 둘 다: `q_lif_{mem, acc, mem_acc}`, `q_flif_mem` | ✓ | membrane만 | 15 + 5 |
| 변형의 대조: `q_lif_{mem_cshuf, mem_nml, acc_cshuf}` | ✓ | — | 15 |
| spike 출력 기준: `q_flif` | (위에 포함) | ✓ | 5 |

lr 표시가 없는 것은 lr 0.003이다(pop LIF 대조와 같음). 비교 기준은 이미 있는 run을 쓴다: Spikformer(DE) lr 0.001 / 0.003, query pop LIF lr 0.001 / 0.003, key/value pop LIF lr 0.003, pop LIF의 대조와 변형(`flif-v1-sleep-lr`, `flif-v1-sleep`, `flif-v1-sleep2`, `flif-v1-sleep3`).

### 판정 (사전 고정, `summarize_sleep4.py`; test macro-F1 %, fold 5쌍; 평균 ≥ +1.0이고 4/5 이상 양수 = 좋음, ≤ −1.0이고 4/5 이상 음수 = 나쁨, 그 밖 = 차이 없음)

- **lr 고르기 (11-26과 같음):** `q_lif`, `kv_lif` 각각 fold 0 validation macro-F1이 높은 lr; 같으면 0.001.
- **Q1:** 고른 lr의 `q_lif`, `kv_lif` − Spikformer(DE)(11-26에 고른 lr 0.001).
- **Q2:** `q_lif` − `kv_lif`(각자 고른 lr).
- **L (같은 lr):** `q_lif` − Spikformer(DE), lr 0.003과 0.001 각각. 읽기: 둘 다 좋음 = "같은 lr에서 Spikformer(DE)를 넘음", 하나 = "lr에 달림", 없음 = "지지 안 됨".
- **O / M (spike 출력, lr 0.003):** `q_lif` − `q_lif_cshuf`, `q_lif` − `q_lif_nml`.
- **E:** `q_lif_{mem, acc, mem_acc}` − `q_lif`; `q_flif_mem` − `q_flif`.
- **S (lr 0.003의 Spikformer(DE) 대비):** `q_lif_{mem, acc, mem_acc}`, `q_flif`, `q_flif_mem`.
- **변형의 O / M:** `q_lif_mem` − `q_lif_mem_cshuf`, `q_lif_acc` − `q_lif_acc_cshuf`, `q_lif_mem` − `q_lif_mem_nml`.
- **읽기 (model마다, 16:19 규칙과 같음):** S 좋음(spike 출력은 L의 lr 0.003)이고 O 또는 M 좋음 = "기준 model 후보"; S만 = "Spikformer(DE)는 넘지만 Neocortex 순서·기억 몫은 보이지 않음"; O / M만 = "순서·기억은 쓰이지만 Spikformer(DE)는 못 넘음"; 둘 다 아님 = "둘 다 아님". `q_lif_mem_acc`와 f-LIF 두 model은 자체 대조가 없어 S만 읽는다.
- **N (neuron 비교, lr 0.003):** `q_lif` − `q_pop_lif`, `q_flif` − `q_pop_lif`, `kv_lif` − `kv_pop_lif`, `q_lif_mem` − `q_pop_lif_mem`, `q_flif_mem` − `q_pop_lif_mem`.
- **보고만:** 기본 neuron 3종(LIF, f-LIF, pop LIF)을 출력 방식마다 나란히 놓은 표; accuracy, N1 F1, syops energy와 lr 0.003 Spikformer(DE) 대비 배율, 발화율; 같은 lr의 Q2와 `kv_lif` − Spikformer(DE); lr 0.001의 `q_lif` − `q_pop_lif`.
- **fail closed:** 필요한 줄이 한 번씩, epoch 30, batch 64, seed 42, 값 유한, SKIP 없음, suite마다 sha 하나, 새 suite에 예상 밖 줄 없음.

### 점검

- **기본 경로 동일** (고치기 전 저장 → 고친 뒤 비교): 새 `fw_identity_lifsleep.py` **32/32 identical**(Sleep 크기의 새 model 8종 — Spikformer(DE), query / key-value × LIF / f-LIF / pop LIF / pop f-LIF 중 runner의 기본 조합과 `q_lif_nml` — 의 초기 parameter, 학습 모드 출력과 모든 gradient, eval 출력), `fw_identity_xnor.py` **16/16**, `fw_identity_head.py` **15/15**.
- **명령줄 점검** (가짜 python, 고치기 전 / 뒤 runner): 기존 13조건의 명령줄이 같다(13/13). 새 13조건은 의도한 option과 α(acc만 0.1)를 받는다. 잘못된 조합 3개(`kv_lif_mem`, `spkall_lif_nml`, 없는 접미사)는 rc 2로 거절된다.
- **`check_lifmem.py` 30/30:** 단일 LIF / f-LIF에서 읽기를 켜도 spike는 그대로이고, spike = 1인 곳이 정확히 reset 전 membrane ≥ θ인 곳이다. reset 전 값 = v_t + (I_t − v_t) / τ(차이 2.4e-7). LIF는 v_{t+1} = 읽은 값 − θ s / τ(spikeDE reset)이다. 읽은 값으로 입력 전류에 gradient가 흐른다. 거절해야 할 두 경우(soma 없는 LIF의 reset 뒤 값, soma 없는 K = 4 population)는 거절된다. model 수준(LIF / f-LIF 각각): mem은 parameter를 더하지 않고 초기값이 같다. aux는 decoder만 더한다. 마지막 NeoLayer neuron이 일반 class다. mem 출력은 실수이고, θ로 자르면 spike 출력과 같다(학습 모드, 발화율 13.6 / 13.8 %). q_linear 한 번 = step마다(학습 / eval 모드 모두 차이 0). aux의 지연과 목표가 맞다. mem + aux에서 aux는 membrane을 읽는다. 학습 step의 손실과 gradient가 유한하다.
- **기본 Sleep smoke 재현** (1 epoch): Spikformer(DE) lr 0.001과 query pop LIF lr 0.001이 `smoke-sleep-20261126b`와, query pop LIF + membrane lr 0.003이 `smoke-sleep3-20261127`과 비교한 10개 값(score, accuracy, macro-F1, N1 F1, energy, AC / MAC 수, 발화율, 마지막 epoch score, validation)이 **모든 자리까지 같다**.
- **`test_summarize_sleep4.py`:** 실제 기준 run에 차이를 심은 가짜 새 suite에서 심어 둔 읽기 6개, L 읽기, lr 고르기(validation이 같으면 0.001), Q2, E가 그대로 나온다. 멈춰야 하는 7경우(줄 빠짐, 중복, nan, SKIP 줄, 예상 밖 줄, sha 둘, epoch 29)가 모두 멈춘다. 기준 suite 4개에 필요한 줄이 모두 있다.

### smoke (실험 아님; `results/smoke-sleep4-20261127/raw.txt`, 1 epoch, fold 0)

RESULT 15, SKIP 0. 모든 run의 `logargs.txt`에 의도한 option이 들어 있다(neo_neuron, neo_readout, aux_past, α, lr, 결합 형태, 문맥 섞기, 기억 없음).

| 조건 (lr 0.003) | energy µJ | MAC 백만 | 참고: 1 epoch macro-F1 |
|---|---|---|---|
| `q_lif` | 18.47 | 2.22 | 0.698 |
| `q_flif` | 18.56 | 2.22 | 0.680 |
| `q_lif_mem` | 27.42 | 4.58 | 0.661 |
| `q_flif_mem` | 27.16 | 4.58 | 0.684 |
| `q_lif_acc` | 18.83 | 2.22 | 0.681 |
| (참고) `q_pop_lif_mem` | 27.41 | 4.58 | 0.680 |

membrane 출력의 energy 증가(MAC 2.22 M → 4.58 M)는 pop LIF와 같다. aux decoder는 parameter 176,700개를 더하지만 추론에는 쓰이지 않는다.

### 실행

- tmux `flif_sleep4`: `bash nsmt_flif_v1/classification/scripts/sleep4_driver.sh 0,1,2,3,0,1,2,3`(큐 `scripts/queues/sleep4-20261127.txt`, pool 로그 `results/flif-v1-sleep4-pool.log`). RESULT 수가 70이 아니거나 SKIP이 있으면 요약하지 않고 멈춘다. 끝에 `summarize_sleep4.py`.

### 한계

- seed 하나(42), fold 5개. f-LIF는 lr 0.003 하나에서 spike / membrane만 돌린다(순서·기억 대조와 aux 없음).
- f-LIF의 membrane은 spike를 정하는 한 step 앞 값(spikeDE의 look-ahead)이다. f-LIF의 실제 다음 상태(분수 차수 적분)와는 다르다.
- 기준 run(pop LIF, Spikformer(DE))은 이전 code version으로 돌았다. 기본 경로가 같음은 위 점검으로 확인했다.

### not run

- 일반 LIF / f-LIF로 MIT-BIH, ETT, PTB 다시 돌리기, f-LIF의 순서·기억 대조와 aux, key/value f-LIF, pop f-LIF(요청 시만).

### Git

- 이 항목과 code(`neurons.py`, `model.py`, `scripts/run_sleep.sh`), `check_lifmem.py`, 고친 `check_mem.py`, `fw_identity_lifsleep.py`, `summarize_sleep4.py`, `test_summarize_sleep4.py`, `scripts/sleep4_driver.sh`, smoke `raw.txt`를 사전 고정 commit으로 묶어 push 한 뒤 시작한다. 도는 동안 commit하지 않는다.

## 2026-11-27 23:20 KST — 사용자 결정 기록: 논문 채택 기준 (+0.001)과 energy 상한 (학습 없음)

**사용자 질문 / 지적 (11-27, 원문):** "왜 [membrane + aux LIF − spike LIF (lr 0.003)]에 대해서 '효과 없음'이라고 결론 내리는 거야? 어쨌든 평균적으로 좋은 것 아니야?", "내가 지난번에 언급했던, 비교 모델 보다 0.001만큼이라도 성능 개선이 있으면 논문으로 채택하겠다고 한 사항을 기억해?"

**내 답과 잘못:** 이 기준은 내 기록상 다른 대화(f_lif_pop_v3, 11-19: ETT 4칸 평균 MSE·MAE가 각각 0.001 이상 낮고 energy ≤ SF-de의 1.05배)에서 받은 것이다. 이 대화의 기록은 11-18 "평균적으로 Spikformer보다 좋다고 판단 + 비교적 적은 전력"과 11-19 "1.2–1.5배는 비교적 적은 전력에 들어가지만 가능하면 그 이하"였다. 나는 Sleep-EDF 결과를 내 사전 규칙(평균 ≥ ±1 %p이고 5 fold 중 4 이상)으로만 판정했다. 이 규칙은 "fold 사이 흔들림을 넘는 뚜렷한 차이인가"를 묻는다. 그런데 나는 "차이 없음"을 채택할 수 없다는 뜻처럼 보고했다. 이 점이 잘못이었다.

**사용자 결정 (11-27, 원문):** "1. macro-F1 0.1 %p로 읽는 것으로 하자. 2. energy 상한은 1.5배로 하되, 최대한 저전력을 목표로 하자."

**앞으로의 보고 방식:**
- 결과마다 두 판정을 함께 낸다.
  - (1) 사전 고정한 "뚜렷한 차이" 판정. 지금까지처럼 유지한다.
  - (2) **채택 기준 판정**: 비교 model 대비 평균 개선 ≥ 0.001(분류 macro-F1에서는 0.1 %p)이고, syops energy가 비교 model의 1.5배 이하인가. 1.5배 이하에서는 energy가 낮을수록 낫다.
- 이미 기록한 사전 규칙 판정은 고치지 않는다(append-only). 채택 기준 판정은 보고용 읽기로 따로 붙인다.
- 정직하게 적어 둘 점이 있다. 이 기준을 이 대화에 적용하기로 한 때는 Sleep-EDF 결과 대부분을 이미 본 뒤다. 다만 기준 자체는 사용자가 11-18 / 11-19에 정한 논문 목표이고, 결과를 보고 고른 것이 아니다.
- +0.1 %p 수준의 차이는 fold 사이 흔들림(차이의 표준편차 약 1–2 %p)과 seed 하나의 한계 안에 있다. 그래서 최종 model은 seed를 늘려 평균 ± 표준편차로 보일 것을 권했다.

**Git:** 이 항목은 지금 도는 pool(`flif_sleep4`)이 끝난 뒤 결과와 함께 commit한다.

## 2026-11-27 23:24 KST — 비교 (학습 없음): 지금 ETT 기준 model vs SpikF와 SpikF 표의 SNN들 — **채택 기준으로 SpikF는 넘지 못한다(같은 수준).** query pop LIF의 4칸 평균은 SpikF 논문값보다 MSE 0.0007 높고 MAE는 같다. SpikF 재실행(같은 seed 3개)과는 MSE·MAE 모두 0.0000 차이다. SpikF에 LIF head를 단 재실행보다는 0.0023 / 0.0017 나쁘다. energy는 SpikF의 0.03배다. iSpikformer는 넘는다(4/4칸)

**사용자 요청 (11-27, 원문):** "SpikF와도 비교해줘."

- **범위:** SpikF(ICML 2025)는 장기 예측 전용 model이라 Sleep-EDF / MIT-BIH 결과가 없다. 그래서 이 대화의 ETT 4칸(ETTh2 / ETTm2 × H96 / H720, 입력 96)에서 비교했다.
- **우리 쪽:** suite `flif-v1-ett-r1`(지금 기준: query form, Neocortex membrane shortcut, 전부 SpikeDE, R1 설정, 상대 위치 bias 끔; sha 546d16ba5), seed 42 / 7 / 2026 평균. 일반 LIF / f-LIF의 ETT run은 없다.
- **비교 대상:** SpikF 표 12의 숫자(SpikF, SpikeRNN, iSpikformer)는 다른 대화가 옮겨 적고 대조한 `refs16.json`(origin/exp/f-lif-pop-v3, commit 4d7ee850b)에서 읽었다. SpikF 공개 code의 재실행(seed 3개, energy 포함; code commit ff425911c)도 같은 branch의 `spikf-act-ett/summary.json`에서 읽었다. 내가 다시 옮겨 적지 않았다.
- **script / 결과:** `nsmt_flif_v1/forecasting/compare_spikf_ett.py` → `results/flif-v1-ett-vs-spikf/{summary.md, decision.json}`.

| model | 4칸 MSE | 4칸 MAE | energy µJ |
|---|---|---|---|
| SpikF (논문) | 0.3215 | 0.3550 | — |
| SpikF 재실행 (공개 code) | 0.3222 | 0.3551 | 934.59 |
| SpikF-LIF 재실행 | 0.3199 | 0.3533 | 785.46 |
| SpikeRNN (논문) | 0.3270 | 0.3550 | — |
| iSpikformer (논문) | 0.3325 | 0.3605 | — |
| 우리 query pop LIF | 0.3222 | 0.3550 | 26.38 |
| 우리 query pop f-LIF | 0.3228 | 0.3553 | 26.37 |
| Spikformer(DE) | 0.3242 | 0.3564 | 25.82 |

**채택 기준 판정** (4칸 평균 MSE와 MAE가 각각 0.001 이상 낮아야 하고, energy ≤ 1.5배):

| 비교 | query pop LIF | query pop f-LIF |
|---|---|---|
| vs SpikF 논문 | 미달 (−0.0007 / −0.0000) | 미달 (−0.0013 / −0.0003) |
| vs SpikF 재실행 | 미달 (+0.0000 / +0.0000), energy 0.028배 | 미달 (−0.0006 / −0.0003) |
| vs SpikF-LIF 재실행 | 미달 (−0.0023 / −0.0017) | 미달 (−0.0029 / −0.0020) |
| vs SpikeRNN 논문 | 미달 (MSE +0.0048이지만 MAE −0.0000) | 미달 |
| vs iSpikformer 논문 | **통과** (+0.0103 / +0.0055, 4/4칸) | **통과** (+0.0097 / +0.0052) |
| vs Spikformer(DE) (보고: 같은 suite) | **통과** (+0.0020 / +0.0014, energy 1.02배) | **통과** (+0.0014 / +0.0011, energy 1.02배) |

**읽기:** 정확도는 SpikF와 같은 수준이고, energy는 약 35분의 1이다. 채택 기준(0.001 이상 개선)으로는 SpikF를 넘지 못한다. SpikF 재실행의 seed 사이 표준편차(16칸 평균 MSE 0.0027)를 생각하면, 이 차이(0.0000–0.0007)는 seed 흔들림보다 작다.

**한계:** 우리 ETT 분할·정규화가 SpikF code와 같은지는 이번에 다시 확인하지 않았다(NSMT 논문이 같은 표와 비교한 pipeline). SpikF의 energy는 SpikF code가 세는 syops 수(대부분 MAC)다. 칸은 4개뿐이다(이 대화의 ETT 범위).

**Git:** Sleep 일반 LIF pool이 끝난 뒤 그 결과와 함께 commit한다.

## 2026-11-27 23:46 KST — 결과: 일반 LIF / f-LIF로 Sleep-EDF 수정 사항 재실험 (70 run, 사전 고정 `091d93529`) — **사전 규칙으로는 어느 model도 Spikformer(DE)를 뚜렷하게 넘지 못한다.** 일반 LIF의 spike 출력에서는 Neocortex의 순서·기억이 오히려 손해다(문맥을 섞거나 기억을 끈 쪽이 더 좋음, 둘 다 "나쁨"). 반면 축적 aux를 켜면 일반 LIF Neocortex가 순서를 쓰고(O +2.25 "좋음"), membrane + aux는 spike 출력보다 "좋음"(+1.26)이다. 채택 기준(+0.1 %p, energy ≤ 1.5배)으로는 일반 LIF + aux(75.41, 1.22배), f-LIF spike(74.40, 1.19배), pop LIF spike(두 lr)가 Spikformer(DE)를 통과한다

**실행:** tmux `flif_sleep4`, 20:02:27 – 23:26:51, **RESULT 70 / 70, SKIP 0**, sha 하나(`091d93529`). 다른 대화의 forecasting 작업이 20:02–23:00 사이 같은 GPU를 함께 썼다. 요약은 `results/flif-v1-sleep4/{summary.md, decision.json}`(driver가 `summarize_sleep4.py`로 냄), 채택 기준 읽기는 `results/flif-v1-sleep4/adoption.{md,json}`(`adoption_sleep.py`, 보고용, 11-27 사용자 결정 이후 추가)이다.

### 기본 neuron 3종 (test macro-F1 %, lr 0.003, fold 0–4 평균 ± 표준편차)

| model | LIF | f-LIF | pop LIF |
|---|---|---|---|
| Spikformer(DE) | 74.03 ± 3.27 | | |
| query, spike | 73.39 ± 4.44 | 74.40 ± 3.66 | 74.16 ± 3.26 |
| key/value, spike | 73.70 ± 4.04 | — | 72.33 ± 4.90 |
| query, membrane | 73.45 ± 4.19 | 74.04 ± 4.05 | 74.63 ± 3.40 |
| query, 축적 aux | 75.41 ± 1.98 | — | 73.87 ± 3.79 |
| query, membrane + aux | 74.65 ± 3.19 | — | 74.17 ± 3.72 |
| query, 문맥 섞기 | 74.61 ± 2.83 | — | 73.63 ± 3.15 |
| query, 기억 없는 Neocortex | 74.80 ± 3.84 | — | 73.41 ± 2.74 |
| membrane + 문맥 섞기 | 73.39 ± 2.69 | — | 74.11 ± 2.80 |
| membrane + 기억 없음 | 73.77 ± 2.75 | — | 74.60 ± 2.66 |
| aux + 문맥 섞기 | 73.16 ± 3.71 | — | 73.76 ± 3.17 |

### 사전 규칙 판정 (평균 ≥ ±1 %p이고 4/5 이상 = 좋음 / 나쁨)

| 판정 | fold별 차이 | 평균 | 양수 fold | 결과 |
|---|---|---|---|---|
| O 일반 LIF spike: 원 순서 − 섞음 | +1.88 / −2.09 / −1.40 / −0.03 / −4.46 | −1.22 | 1/5 | **나쁨** |
| M 일반 LIF spike: 기억 − 없음 | +1.37 / −2.79 / −3.27 / −0.10 / −2.24 | −1.41 | 1/5 | **나쁨** |
| N membrane: LIF − pop LIF | −0.96 / −1.76 / +1.48 / −1.16 / −3.52 | −1.19 | 1/5 | **pop LIF 좋음** |
| L 같은 lr: query LIF − Spikformer(DE), lr 0.003 / 0.001 | | −0.64 / +0.93 | 1/5, 5/5 | 둘 다 차이 없음 → 읽기 "지지 안 됨" |
| Q1 query LIF / key-value LIF − Spikformer(DE) (고른 lr: 둘 다 0.003, Spikformer(DE) 0.001) | | +0.33 / +0.64 | 2/5, 3/5 | 차이 없음 |
| Q2 query − key/value (LIF) | | −0.31 | 2/5 | 차이 없음 |
| E membrane − spike (LIF / f-LIF) | | +0.06 / −0.35 | 3/5, 2/5 | 차이 없음 |
| E aux − spike (LIF) | −0.11 / −0.10 / +2.97 / +0.80 / +6.53 | +2.02 | 3/5 | 차이 없음 |
| E membrane + aux − spike (LIF) | +0.52 / +0.16 / −0.12 / +1.28 / +4.46 | +1.26 | 4/5 | **좋음** |
| O aux: 원 순서 − 섞음 (LIF) | −0.20 / +3.65 / +3.16 / +0.04 / +4.57 | +2.25 | 4/5 | **좋음** |
| O membrane: 원 순서 − 섞음 (LIF) | | +0.06 | 3/5 | 차이 없음 |
| M membrane: 기억 − 없음 (LIF) | | −0.32 | 3/5 | 차이 없음 |
| S (lr 0.003의 Spikformer(DE) 대비): LIF membrane / aux / 둘 다, f-LIF spike / membrane | | −0.58 / +1.38 / +0.62 / +0.37 / +0.01 | | 모두 차이 없음 |
| N 그 밖(spike LIF·f-LIF − pop LIF, key/value LIF − pop LIF, membrane f-LIF − pop LIF) | | −0.77 / +0.24 / +1.37 / −0.59 | | 차이 없음 |

**사전 규칙의 읽기:** q_lif "둘 다 아님", q_lif_mem "둘 다 아님", q_lif_acc "Neocortex 순서·기억은 쓰이지만 Spikformer(DE)는 못 넘음", q_lif_mem_acc / q_flif / q_flif_mem "Spikformer(DE)를 넘지 못함".

### 채택 기준 판정 (보고용; 11-27 결정: 같은 lr의 Spikformer(DE)보다 macro-F1 +0.1 %p 이상, syops energy ≤ 1.5배)

| model | lr | macro-F1 | 같은 lr 대비 | energy 배율 | 채택 | 더 높은 Spikformer(DE)(74.03) 대비 |
|---|---|---|---|---|---|---|
| query LIF + aux | 0.003 | 75.41 | +1.38 (3/5) | 1.22 | **통과** | 통과 |
| query pop LIF | 0.001 | 74.62 | +1.56 (5/5) | 1.13 | **통과** | 통과 |
| query f-LIF | 0.003 | 74.40 | +0.37 (2/5) | 1.19 | **통과** | 통과 |
| query pop LIF | 0.003 | 74.16 | +0.13 (4/5) | 1.15 | **통과** | 통과 |
| query LIF | 0.001 | 74.00 | +0.93 (5/5) | 1.20 | **통과** | 미달 (−0.03) |
| key/value LIF | 0.001 | 73.48 | +0.41 (5/5) | 1.16 | **통과** | 미달 |
| membrane이 들어간 것(LIF + aux, pop LIF, pop LIF + aux) | 0.003 | 74.17–74.65 | +0.14 ~ +0.62 | 1.73 | energy 초과 | energy 초과 |
| 나머지 (query LIF 0.003, LIF membrane, f-LIF membrane, pop LIF aux, key/value LIF 0.003, key/value pop LIF) | | | −1.70 ~ +0.01 | | 미달 | 미달 |

### 읽기 (추론)

- **일반 LIF의 spike Neocortex는 Sleep-EDF에서 순서·기억을 쓰지 못하고, 오히려 방해가 된다.** 문맥을 섞거나 기억을 끈 쪽이 1.2–1.4 %p 낫다. pop LIF에서는 이 손해가 없었다(11-27 04:26: 차이 없음).
- **축적 aux가 그 방향을 바꾼다.** aux를 켜면 원 순서가 섞은 순서보다 2.25 %p 낫다. aux 모델은 가장 높은 점수(75.41)를 냈다. 다만 큰 차이는 fold 4 하나에 크게 기대고(aux − spike: fold 4 +6.53, 나머지 평균 +0.89), seed는 하나다. fold 4는 결과를 보고 나서 붙이는 단서다.
- membrane 출력(지금 방식)은 일반 LIF / f-LIF에서도 정확도 이득이 없고, energy는 1.7배다.

### 이어서

- 11-27 사용자 결정 "1. 둘다", "2. 일단은 빼고 성능 변화만 본 다음에 후에 진행"과 승인된 plan(`/home/yschoi/.claude/plans/1-snuggly-galaxy.md`)에 따라, membrane 출력 (가)·(나)와 축적 aux를 ETT, MIT-BIH, Sleep-EDF(빈칸)에서 시험한다(다음 사전 고정 항목).

### Git

- 이 항목, run마다 text 산출물, `results/flif-v1-sleep4/{raw.txt, summary.md, decision.json, adoption.md, adoption.json}`, `adoption_sleep.py`, 앞의 두 항목(채택 기준 결정, SpikF 비교)과 `forecasting/compare_spikf_ett.py`, `forecasting/results/flif-v1-ett-vs-spikf/{summary.md, decision.json}`을 commit하고 tag `exp/nsmt-flif-neo-20261127-sleep4`를 단다.

## 2026-11-28 13:30 KST — 사용자 결정 기록 + 사전 고정 + 구현 (학습 전): Neocortex 출력 3가지(spike / membrane (가) / membrane (나)) × 축적 aux × 기본 neuron 3종을 MIT-BIH·Sleep-EDF·ETT에서 (295 run). 기본 경로 동일 81/81 + 32/32 + 16/16 + 15/15, 기존 경로 재현(ETT 첫 epoch, MIT-BIH 30 epoch 전체, Sleep smoke 모두 값 동일), 점검 36/36, 명령줄 점검 통과, 출력 경로 295/295 서로 다름, 요약 script 시험 통과, smoke 61 중 50 + 재실행 11 통과

**사용자 요청 / 결정 (11-27, 원문):**
- "내 말은, 축적 aux와 memebrane 출력으로 예측 과제와 분류 과제도 수행해서 성능 변화를 살펴보자는 이야기였어."
- "membrane 출력이라 하면 neocortex의 마지막 layer의 LIF neuron의 T개의 membrane 출력을 그대로 hippo의 cross-attention에 사용하는 구조가 맞지?" — 내 답: 마지막 층의 T(= N)개 step membrane(reset 전)을 쓰는 것은 맞지만, 지금 방식 (가)는 그 값이 q_linear → BN → query LIF를 거쳐 다시 spike가 된 뒤 attention에 들어간다. 그래서 "그대로"는 아니다. "그대로" 쓰는 (나)를 따로 제안했다.
- "1. 둘다" — (가)와 (나)를 모두 시험한다.
- "2. 일단은 빼고 성능 변화만 본 다음에 후에 진행하는 것으로 plan에 작성해줘." — 순서·기억 대조는 뒤로 미룬다.
- "3. 현재 진행되고 있는 것 + 지금 우리가 논의한 계획안 까지 안정적으로 수행을 완수할 수 있도록 plan에 정확하게 작성해줘." → plan `/home/yschoi/.claude/plans/1-snuggly-galaxy.md`를 쓰고 사용자가 승인했다.

**branch / 기준 commit:** `exp/nsmt-flif-neo`, 기준 `41ee16245`.

**정정:** 11-27 대화에서 "membrane 형태를 둘 다 쓰면 약 210 run"이라고 했다. 이것은 계산 실수였다. (나)+aux 조합과 Sleep 빈칸을 넣으면 295 run이다(plan에 적었다).

### 실험 의도 — 확인하려는 것

1. **과제 일반성:** Sleep-EDF에서 본 효과가 ETT(예측)와 MIT-BIH(분류)에서도 나타나는가? Sleep에서는 일반 LIF + aux가 +2.02였고, aux를 켜면 순서 몫이 "좋음"이 되었으며, membrane + aux는 "좋음"이었다.
2. **(나)가 (가)를 대신할 수 있는가:** 정확도를 지키면서 energy를 spike 출력 수준 이하로 낮출 수 있는가? (가)는 Spikformer(DE)의 1.7배였다.
3. **채택 후보:** 세 과제 모두에서 Spikformer(DE)를 채택 기준으로 넘고 energy가 1.5배 이하인 model은 무엇이며, 그중 energy가 가장 낮은 것은 무엇인가?
4. **ETT에서 SpikF를 넘는가.**
5. **neuron 비교:** 출력 방식과 aux 조합마다 LIF, f-LIF, pop LIF를 비교한다.

**미리 본 사실 (학습 없음, 기존 run):** 채택 기준으로는 지금 기준 model(query pop LIF, spike 출력)이 이미 세 과제 모두에서 Spikformer(DE)를 통과한다.

| 과제 | 차이 | energy 배율 |
|---|---|---|
| MIT-BIH | +0.18 %p (91.39 vs 91.20) | 1.17× |
| Sleep (lr 0.003) | +0.13 %p | 1.15× |
| ETT | MSE / MAE 각각 0.0020 / 0.0014 낮음 | 1.02× |

차이는 seed 흔들림 안에 있다. 그래서 이번 시험의 판정에서 이 model은 "비교 기준이자 후보"로 함께 읽힌다.

### 구현 (기본값이면 지금과 bit 단위로 같음)

- **`--neo_readout memd` ((나)):**
  - `model.py`: 허용 조건은 `mem`과 같다(query form, `neo_res ms`, 단방향 Neocortex 하나, lif / flif / pop_lif / pop_flif). 여기에 score `dot`이고 `kv_cat`이 없어야 한다.
  - 모든 module을 만든 뒤 data_block SSA의 `q_linear`와 query LIF를 없앤다(None). 그래서 나머지 parameter의 초기값은 `mem` model과 같다.
  - `layers.SSA_rel_scl`: `q_direct`면 q = q_bn(membrane)(실수)을 한 번 계산해 T_h step으로 복사한다. 점수는 (q · kᵀ) × scale이고, 실수 q를 key spike 위치에서 더하기만 한다.
  - `config.py`: choices에 `memd`를 더했다. run 폴더 접미사는 `_nromemd`다.
- **축적 aux의 ETT 연결:**
  - `model.py`: `_training_past`의 핵심을 `past_pair(x_neo, neo_in)`로 떼어냈다(분류 경로의 계산과 난수는 그대로).
  - `forecast_wrap.Forecaster`: 학습 forward에서 (x_neo, neo_in)을 보관하고, `aux_past_loss()`를 둔다.
  - `train_forecast.py`: `--past_aux_w`를 더했다. 학습 손실 = (1 − w)·L1 + w·MSE이고 w = 0.1이다. validation, 조기 종료, checkpoint 고르기는 예측 L1 그대로다. `--aux_alpha`와 함께 쓰면 멈춘다.
  - MIT-BIH는 `train.py`가 이미 출력 4·5번째로 MSE를 만든다. AUX 0.1이므로 0.9 CE + 0.1 MSE다.
- **runner:**
  - `run_ett_dual.sh`, `run_mitbih4.sh`: 새 조건 `rd_<lif|flif|pop_lif>_<spk|mem|memd>[_acc]`를 기존 해석과 따로 처리한다. `rd_pop_lif_spk`의 option은 `nsmt4q_pop_lif_msn_sde`와 같다.
  - `run_sleep.sh`: 접미사 `_memd`를 더했다.
- **energy 보고 보강 (보고 전용):**
  - syops는 attention의 행렬곱을 세지 않는다(어느 model이든).
  - `layers.SSA_rel_scl`에 기본으로 꺼진 집계기 `_op_counter`를 두었다. q kᵀ에서는 q ≠ 0이고 k = 1인 덧셈을, A v에서는 a ≠ 0이고 v = 1인 덧셈을 센다.
  - 새 `attn_ops.py`(보고 전용)가 이 집계기를 켜고 각 run의 test 때 쓴 가중치를 돌린다. 가중치는 ETT·Sleep은 best validation, MIT-BIH는 마지막 epoch(train.py가 test하는 것)이다. test 자료 앞 2048개에서 표본당 덧셈 수, 0.9 pJ 기준 energy, syops + attention energy와 그 Spikformer(DE) 대비 배율을 낸다. 끝난 뒤 수동으로 돌린다.
  - 집계 공식은 손으로 셀 수 있는 예(7개 / 12개)로 확인했다. smoke checkpoint에서는 attention이 0.007–0.085 µJ로 syops(6.7–17.5 µJ)보다 아주 작았다. (나)의 q·k 덧셈은 spike q보다 많다(q가 실수라 0이 없음).
  - 판정 energy는 syops 그대로다.

### run (295개)

| 과제 | suite | 새로 돌릴 것 | 재사용 |
|---|---|---|---|
| MIT-BIH (seed 42 / 7 / 2026, lr 0.01, 30 epoch) | `flif-v1-mitbih-rd` | 17 model × 3 = 51 | pop LIF spike·aux 끔, Spikformer(DE): `flif-v1-mitbih-r1` |
| Sleep-EDF (lr 0.003, fold 0–4, seed 42) | `flif-v1-sleep5` | 빈칸 8 model × 5 = 40 | 나머지 10 model, Spikformer(DE): `flif-v1-sleep*` |
| ETT 4칸 (seed 3개, runner 기본 설정) | `flif-v1-ett-rd` | 17 model × 12 = 204 | pop LIF spike·aux 끔, Spikformer(DE): `flif-v1-ett-r1` |

- model 18개 = neuron {LIF, f-LIF, pop LIF} × 출력 {spike, membrane (가), membrane (나)} × aux {끔, 켬}.
- Sleep 빈칸: LIF memd, memd+acc; f-LIF memd, memd+acc, acc, mem+acc; pop LIF memd, memd+acc.

### 판정 (사전 고정, `summarize_rd.py`)

- **뚜렷한 차이 (지금까지와 같음):**
  - ETT: 12쌍(칸 × seed), R = MSE 상대 변화 평균. R ≤ −1 %이고 8/12 이상 낮으면 좋음(반대는 나쁨).
  - MIT-BIH: seed 3쌍, macro-F1 %p. 평균 ≥ +0.5이고 2/3 이상이면 좋음.
  - Sleep: fold 5쌍. 평균 ≥ +1.0이고 4/5 이상이면 좋음.
- **채택 기준 (11-27 결정):** ETT는 4칸 평균 MSE와 MAE가 각각 0.001 이상 낮아야 한다. 분류는 macro-F1이 0.1 %p 이상 높아야 한다. 둘 다 syops energy(run 평균)가 비교 model의 1.5배 이하여야 한다.
- **E:** 같은 neuron의 spike·aux 끔 model 대비 5개 변형. 요인 대비(memd − mem, aux 켬 − 끔)도 함께 낸다.
- **S:** 18 model − Spikformer(DE). 뚜렷한 차이 판정과 채택 기준 판정을 함께 낸다.
- **F (ETT):** SpikF 논문값, SpikF 재실행, SpikF-LIF 재실행에 대해 채택 기준만 본다(다른 대화의 branch에 있는 숫자를 읽는다).
- **N:** 출력·aux 조합마다 LIF − pop LIF, f-LIF − pop LIF.
- **종합 (`--task all`):** 세 과제 모두 S 채택 기준을 통과한 model을 평균 energy 배율이 낮은 순으로 낸다. 없으면 과제별 통과 model을 낸다.
- **fail closed:** 필요한 줄이 한 번씩, 설정 확인(MIT-BIH: epoch 30, lr 0.01, val 0, wdx 1, pe 0, aux 0 / 0.1이 `_acc`와 맞음; ETT: seq_len 96, wdx 1, vpe 4, pe 0, lr / wd / batch는 기본; Sleep: epoch 30, batch 64), 값 유한, SKIP 없음, suite마다 sha 하나, 새 suite에 예상 밖 줄 없음.

### 점검

- **기본 경로 동일** (고치기 전 저장 → 고친 뒤 비교): `fw_identity_rd.py` **81/81 identical**. 이 script는 새로 만들었다. ETT·MIT-BIH r1 설정의 LIF / f-LIF / pop LIF와 그 `mem` 변형, MIT-BIH·Sleep의 `acc` 변형(aux 쌍 포함), Spikformer(DE)를 비교한다. 그 밖에 `fw_identity_lifsleep.py` **32/32**, `fw_identity_xnor.py` **16/16**, `fw_identity_head.py` **15/15**. 집계기를 넣은 뒤에도 다시 돌려 모두 같았다.
- **명령줄 점검** (가짜 python, 고치기 전 / 뒤 runner):
  - 기존 조건은 ETT 16/16, MIT-BIH 8/8, Sleep 15/15가 같다.
  - `rd_pop_lif_spk`의 option은 `nsmt4q_pop_lif_msn_sde`와 같다(ETT, MIT-BIH).
  - 새 조건(ETT 18, MIT-BIH 18, Sleep 8)은 의도한 option을 받는다. α는 MIT-BIH acc만 0.1, ETT는 `--past_aux_w 0.1`이다(이름을 바꾼 뒤 다시 확인: 기존 16/16 같음).
  - 잘못된 이름 8개는 python 전에 거절된다.
  - 전체 queue 295개의 stdout 이름이 모두 다르고(51 / 40 / 204), 모두 python까지 간다.
- **`check_rd.py` 36/36:**
  - (나)에서 q_linear / query LIF가 없다. 사라진 항목은 그 3개뿐이고, 나머지 초기값은 `mem` model과 같다.
  - q_bn의 입력은 Neocortex membrane(실수)과 같다. 학습 step이 유한하고, gradient가 q_bn과 마지막 Neocortex 층까지 간다. eval 출력도 유한하다(LIF / f-LIF / pop LIF).
  - query form 밖과 xnor score에서는 거절된다.
  - **ETT:** token은 정규화된 입력 patch(24개, 길이 8, 간격 4)이고, 목표는 token t − d(d ∈ 1..t)이며 손실은 유한하다. memd에서는 aux가 membrane을 읽는다. test 때 decoder 호출과 보관이 없다. 학습 forward 없이 aux를 부르면 멈춘다. `train_epoch`의 손실은 (1 − w)·L1 + w·aux와 같다.
  - **MIT-BIH:** 출력 4·5번째가 (원 token t − d, 복원)이다.
- **`test_summarize_rd.py`:** 실제 기준 run에 차이를 심은 가짜 새 suite에서 심은 판정·채택·후보·E·SpikF·N이 그대로 나온다. 멈춰야 하는 9경우(줄 빠짐, 중복, nan, SKIP, 예상 밖 줄, sha 둘, ETT vpe 1, MIT-BIH aux 불일치, Sleep epoch 29)가 모두 멈춘다.
- **기존 경로 재현 (학습):**
  - **ETT:** `nsmt4q_pop_lif_msn_sde`와 option이 같은 `rd_pop_lif_spk`를 ETTh2 H96 seed 42에서 1 epoch 돌렸다. 둘 다 r1 run의 epoch 0 값(train 0.362173, validation 0.313393)과 epoch 안 validation 3번이 모든 자리까지 같다.
  - **MIT-BIH:** r1 기준(seed 42)을 30 epoch 전부 다시 돌렸다. 39개 값(f1, accuracy, energy 등)이 r1과 모두 같다.
  - **Sleep:** 기본 smoke 2개가 `smoke-sleep-20261126b`와 10개 값에서 같다.
  - 그래서 r1과 Sleep 기준 run을 다시 돌리지 않고 쓴다.

### smoke (실험 아님; 1 epoch, MIT-BIH 재현만 30 epoch)

- **내 실수 (smoke가 잡음):** 처음 smoke에서 ETT aux 조건 11개가 모두 rc 2로 실패했다.
  - 원인: `train_forecast.py`의 첫 parser가 약어를 받아들인다. 그래서 model option `--aux_past rand`를 새 option `--aux_past_w`의 줄임으로 읽고, `rand`를 숫자로 바꾸지 못했다. 가짜 python 명령줄 점검은 python의 인자 해석을 거치지 않아 이를 잡지 못했다.
  - 고침: 새 option 이름을 `--past_aux_w`로 바꿨다. 기존 option 중 이 이름의 앞부분이 되는 것은 없다. 첫 parser 시험: `--aux_past rand --past_aux_w 0.1` → w 0.1이고 `--aux_past rand`는 model parser로 넘어간다. `--aux_shift=2`도 그대로 넘어간다.
  - 다시 돌린 11개(`results/smoke-rd-acc-20261128`)는 모두 통과했고, stdout에 "accumulation aux on: w = 0.1"과 의도한 출력 방식이 있다. 처음 실패는 `forecasting/results/smoke-rd-20261128/raw.txt`에 SKIP으로 남겨 두었다.
- **결과:** RESULT 50(분류 28, ETT 10, 재현 1) + 재실행 11, 실패는 위 11개뿐이다.
- **energy (syops, 1 epoch)** — (나)는 세 과제 모두 spike 출력보다 낮다(q_linear가 없어짐):

| 과제 | spike | membrane (가) | membrane (나) |
|---|---|---|---|
| MIT-BIH (LIF / f-LIF / pop LIF) | 7.92 / 7.34 / 7.48 µJ | 14.25 / 14.24 / 14.45 | 6.69 / 6.81 / 6.86 |
| ETT ETTh2 H96 | 10.72 / 10.71 / 10.51 | 13.65 / 13.65 / 13.55 | 10.17 / 10.18 / 10.14 |
| Sleep (pop LIF spike 17.47) | — | — | 16.18–16.51 |

- aux decoder는 parameter를 더하지만(MIT-BIH 164,000, ETT H96 6,152) 추론에는 쓰이지 않는다.
- **최대 GPU memory:** MIT-BIH 3.1 GB, ETTm2 H720 (나)+aux 2.0 GB, ETTh2 1.8 GB, Sleep 1.9 GB. 그래서 GPU당 2 run(8 slot)으로 한다.

### 실행

- tmux `flif_rd`: `bash nsmt_flif_v1/classification/scripts/rd_driver.sh 0,1,2,3,0,1,2,3`.
- 단계는 M(MIT-BIH 51) → S(Sleep 40) → E(ETT 204, ETTm2부터) 순이다. 단계마다 RESULT 수가 맞지 않거나 SKIP이 있으면 멈추고 다음 단계로 가지 않는다. 맞으면 `summarize_rd.py --task <과제>`를 돌리고, 끝에 `--task all`을 돌린다.
- queue는 `classification/scripts/queues/rd-*-<날짜>.txt`, pool 로그는 `classification/results/flif-v1-rd-pool.log`에 둔다.
- 끝난 뒤 `attn_ops.py --task mitbih|sleep|ett`를 수동으로 돌린다(보고 전용).
- 도는 동안 commit하지 않고, 실행 script와 import되는 `.py`를 고치지 않는다.

### 한계

- aux 무게 하나(0.1). lr은 과제마다 하나(r1 기본값, Sleep 0.003). seed는 ETT / MIT-BIH가 3개, Sleep은 fold마다 1개다.
- 판정 energy는 syops다. attention 덧셈은 보고용 열로만 낸다.
- (나)는 query 변환층이 없어서, 정확도가 떨어지면 그 원인이 변환층 제거인지 실수 입력인지 가를 수 없다.
- 순서·기억 대조가 없으므로, 좋아진 이유를 "Neocortex가 순서·기억을 썼다"고 말할 수 없다.

### not run (나중 단계, 사용자 결정 11-27)

- 채택 후보 또는 좋아진 변형의 순서·기억 대조(문맥 섞기, 기억 없는 Neocortex).
- 최종 후보의 seed 늘리기.
- 층 평균 membrane, 순서 aux, SpikF를 Sleep에 옮겨 돌리기(요청 시만).
- PTB의 seed·환자 분할 늘리기, MIT-BIH (가)의 방향(보류 중).

### Git

- 이 항목과 아래를 사전 고정 commit으로 묶어 push한 뒤 시작한다.
  - code: `model.py`, `layers.py`, `config.py`, `forecast_wrap.py`, `train_forecast.py`
  - runner: `scripts/run_mitbih4.sh`, `scripts/run_sleep.sh`, `forecasting/scripts/run_ett_dual.sh`
  - 점검과 요약: `check_rd.py`, `fw_identity_rd.py`, `summarize_rd.py`, `test_summarize_rd.py`, `attn_ops.py`, `scripts/rd_driver.sh`
  - smoke `raw.txt` 4개

## 2026-11-28 19:04 KST — 중간 결과 (rd batch, 사전 고정 `ebcf18399`): MIT-BIH 단계(51 run)와 Sleep-EDF 단계(40 run)가 끝났다. ETT 단계는 도는 중(22 / 204). **membrane (가)는 두 과제 모두 energy 상한(1.5배)을 넘는다(MIT-BIH 2.0배, Sleep 1.73배). 사전 규칙의 "좋음"은 Spikformer(DE) 대비 MIT-BIH 18개 중 1개, Sleep 18개 중 3개뿐이다.** membrane (나)(`memd`)는 energy를 spike 출력보다 낮추고(1.03–1.05배) 일반 LIF와 pop LIF에서 두 과제 모두 평균이 가장 좋은 편이다

- 상태: driver 로그 `classification/results/flif-v1-rd-pool.log`
  - M단계 13:30:45 → 15:27:16, RESULT 51 / 51, SKIP 0
  - S단계 15:27:16 → 17:21:16, RESULT 40 / 40, SKIP 0
  - E단계 17:21:16 시작, 19:02 현재 RESULT 22 / 204, SKIP 0
  - 모든 새 run의 code 버전은 `ebcf18399` 하나다. 재사용 run은 r1 `546d16ba5`(MIT-BIH), `flif-v1-sleep*`의 기존 sha들이다(요약 머리말에 적힘).
- 요약(driver가 자동 실행): `classification/results/flif-v1-mitbih-rd/{summary.md, decision.json}`, `classification/results/flif-v1-sleep5/{summary.md, decision.json}`(Sleep 요약은 sleep / sleep2 / sleep3 / sleep4 / sleep5 suite를 합쳐 읽는다).

### 나쁜 결과 먼저
1. **membrane (가)(`mem`: membrane → q_linear → BN → query LIF)는 모든 neuron에서 energy 상한을 넘는다.** MIT-BIH 2.01–2.04배, Sleep 1.72–1.73배. 정확도 이득도 작다(MIT-BIH +0.02 – +0.29 %p).
2. **사전 규칙("뚜렷한 차이")으로 Spikformer(DE)를 넘는 model은 적다.**
   - MIT-BIH: pop LIF memd 하나(+0.51 %p, 3/3).
   - Sleep: LIF memd(+1.88, 5/5), LIF memd+acc(+1.34, 5/5), f-LIF mem+acc(+1.37, 4/5) 셋.
3. **축적 aux는 MIT-BIH에서 도움이 되지 않는다.** aux 켬 − 끔은 모두 "뚜렷한 차이 없음"이고, memd에서는 LIF −0.35(0/3), pop LIF −0.34(0/3)로 평균이 낮다. Sleep에서도 pop LIF는 aux를 켜면 셋 다 평균이 낮다(−0.28, −0.46, −0.39). memd에서도 aux가 LIF·pop LIF 평균을 낮춘다(−0.54, −0.39).
4. **pop LIF가 일반 LIF보다 낫다는 결과는 나오지 않았다.** MIT-BIH는 neuron 비교 12개가 모두 "뚜렷한 차이 없음"이다. Sleep에서는 오히려 LIF가 "좋음"인 칸이 셋이다(memd +1.21 4/5, memd+acc +1.06 4/5, spk+acc +1.54 4/5). pop LIF가 "좋음"인 칸은 mem 하나다(−1.19 1/5, 이미 sleep4에서 보고한 값).
5. **평균은 양수인데 쌍 대부분이 음수인 칸이 있다.** 한 fold가 끌어올린 경우다: Sleep pop LIF memd − spk +0.54 %p(1/5), f-LIF memd+acc − memd +0.60(1/5). 사전 규칙으로는 "뚜렷한 차이 없음"이다. 채택 기준(평균)만 보면 양수다. 두 판정을 함께 적는다.
6. **선택 편향:** 과제마다 18개 model을 비교했으므로, 가장 좋은 칸의 이득은 실제보다 크게 보일 수 있다. MIT-BIH는 seed 3개, Sleep은 fold마다 seed 1개다. 아래 "두 과제 모두 통과" 목록은 결과를 본 뒤의 읽기이며, 사전 고정된 세 과제 후보 판정은 ETT 단계 뒤에 낸다.

### 좋은 결과
- **membrane (나)(`memd`: membrane → BN → 실수 Q)가 (가)보다 싸고, 같거나 더 좋다.**
  - energy(syops): MIT-BIH 1.03–1.04배, Sleep 1.04–1.05배. spike 출력(1.15–1.21배)보다 낮다. 판정 energy는 syops이고, attention 덧셈은 ETT 단계 뒤 `attn_ops.py`로 따로 보고한다(smoke에서는 0.007–0.085 µJ).
  - memd − mem(aux 끔): pop LIF MIT-BIH +0.37(3/3), LIF Sleep +2.46(5/5, "좋음").
- **seed·fold별 차이(macro-F1 %p, Spikformer(DE) 대비), 두 과제 평균이 큰 칸:**

| model | MIT-BIH seed 42 / 7 / 2026 | Sleep fold 0 / 1 / 2 / 3 / 4 | energy × (MIT-BIH / Sleep) |
|---|---|---|---|
| LIF memd | +0.24 / +0.41 / +0.70 (평균 +0.45) | +0.79 / +1.39 / +1.81 / +2.48 / +2.93 (평균 +1.88) | 1.04 / 1.05 |
| pop LIF memd | +0.51 / +0.41 / +0.62 (평균 +0.51) | −0.66 / +2.01 / +0.59 / +2.07 / −0.65 (평균 +0.67) | 1.04 / 1.04 |
| pop LIF spk (기준) | +0.03 / −0.33 / +0.85 (평균 +0.18) | +0.26 / −3.34 / +1.04 / +2.21 / +0.47 (평균 +0.13) | 1.17 / 1.15 |

  - LIF memd는 8쌍 모두 양수인 유일한 model이다. MIT-BIH 평균 +0.45는 사전 문턱 +0.5에 조금 못 미친다.
- **채택 기준(+0.1 %p, energy ≤ 1.5배)으로 두 분류 과제를 모두 통과한 model** (결과를 본 뒤의 읽기): LIF spk+acc(1.21 / 1.22배), LIF memd(1.04 / 1.05), f-LIF spk(1.17 / 1.19), f-LIF spk+acc(1.18 / 1.21), f-LIF memd+acc(1.03 / 1.05), pop LIF spk(1.17 / 1.15), pop LIF memd(1.04 / 1.04), pop LIF memd+acc(1.04 / 1.05). 한 과제에서만 통과: LIF spk(MIT-BIH), f-LIF memd(MIT-BIH). 둘 다 통과하지 못함: 모든 mem(가) 변형, LIF memd+acc(MIT-BIH +0.09), pop LIF spk+acc.

### 한계
- aux 무게 0.1 하나, lr은 과제마다 하나(MIT-BIH r1 기본값, Sleep 0.003).
- 순서·기억 대조는 이번에 뺐다(사용자 결정 11-27). 그래서 memd의 이득이 Neocortex의 순서·기억 사용에서 오는지는 말할 수 없다.
- memd는 query 변환층(q_linear)과 query LIF를 함께 없앤다. 이득이 어느 쪽에서 오는지 가를 수 없다.

### 기타
- 11-28 사용자 질문(pop LIF의 수학적 검증과 contribution)에 대한 문헌 조사 보고서를 만들었다: `NSMT/reports/pop LIF neuron 수학적 검증과 contribution.md`, 노트 `NSMT/research_notes/pop LIF neuron 수학적 검증과 contribution/`. pool이 도는 동안이라 commit하지 않았고, rd 결과와 함께 commit한다.
- commit / tag: 아직 없음(pool이 도는 동안 commit하지 않는다). 모두 끝나면 `exp/nsmt-flif-neo-<YYYYMMDD>-rd`.

## 2026-11-29 04:18 KST — 결과: Neocortex 출력 3가지(spike / membrane (가) / membrane (나) `memd`) × 축적 aux × LIF / f-LIF / pop LIF, 세 과제 295 run (사전 고정 `ebcf18399`) — **ETT에서 SpikF를 넘는 model은 18개 중 하나도 없다(세 비교 대상 모두).** 사전 규칙의 "좋음"(Spikformer(DE) 대비)은 MIT-BIH 18개 중 1개, Sleep 3개, ETT 0개다. 채택 기준으로 세 과제를 모두 통과한 후보는 4개다: pop LIF (나) 1.03배, pop LIF (나)+aux 1.03배, pop LIF spike(지금 기준) 1.12배, f-LIF spike+aux 1.14배(세 과제 평균 energy 배율 순). 분류에서 가장 좋았던 LIF (나)는 ETT에서 떨어진다. + 사용자 결정 기록(11-29)

### 상태
- driver `classification/scripts/rd_driver.sh`, tmux `flif_rd`, 로그 `classification/results/flif-v1-rd-pool.log`(local):
  - M단계 13:30:45 → 15:27:16, 51 / 51
  - S단계 → 17:21:16, 40 / 40
  - E단계 → 11-29 03:02:09, 204 / 204
  - 모두 SKIP 0, code `ebcf18399` 하나. 재사용 run: r1 `546d16ba5`(ETT, MIT-BIH 기준 pop LIF spike와 Spikformer(DE)), `flif-v1-sleep*`(Sleep).
- 요약:
  - `forecasting/results/flif-v1-ett-rd/{summary.md, decision.json}`
  - `classification/results/flif-v1-mitbih-rd/`, `classification/results/flif-v1-sleep5/`(19:04 항목)
  - 세 과제 종합 `classification/results/flif-v1-rd-summary/{summary.md, decision.json}`
- attention 덧셈 집계(보고 전용): `classification/results/flif-v1-rd-summary/attn_ops_{mitbih,sleep,ett}.{md,json}`. 03:53 → 04:08, 세 과제 rc 0.

### 나쁜 결과 먼저
1. **ETT에서 SpikF를 넘지 못했다.** 사용자 목표는 MSE와 MAE가 각각 0.0005–0.001 낮은 것이다. 채택 기준(0.001)으로 18개 × 세 비교 대상 모두 "not passed"다.

   | 비교 대상 | 4칸 평균 MSE / MAE | 가장 가까운 우리 model |
   |---|---|---|
   | SpikF 논문 | 0.3215 / 0.3550 | pop LIF spike, pop LIF (나)+aux, LIF spike (0.3222 / 0.3549–0.3551). MSE가 0.0007 높다 |
   | SpikF 재실행 | 0.3222 / 0.3551 | 차이 0.0000–0.0001 |
   | SpikF-LIF 재실행 | 0.3199 / 0.3533 | 모든 model이 0.0023 이상 나쁘다 |

2. **ETT 사전 규칙:** Spikformer(DE) 대비 18개 모두 "뚜렷한 차이 없음"이다(R −0.55 … +0.77 %).
   - "나쁨" 칸은 하나다: f-LIF (나) − f-LIF spike, +1.05 %(3/12).
   - neuron 비교 중 "pop LIF 좋음"은 f-LIF (나) − pop LIF (나), +1.04 %(1/12) 하나다.
3. **LIF (나)는 세 과제 후보에서 빠진다.** 분류는 1위였다(MIT-BIH +0.45 %p, Sleep +1.88 %p, 8쌍 모두 양수). ETT는 0.3245 / 0.3563으로 Spikformer(DE)보다 MSE가 0.0004 나쁘다.
   - ETTm2 두 칸에서는 18개 중 꼴찌다(H96 0.1781, H720 0.4054).
4. **(가) membrane은 어느 neuron에서도 세 과제를 통과하지 못한다.**
   - energy가 분류에서 1.72–2.04배로 상한(1.5배)을 넘는다. ETT는 1.14배다.
   - ETTm2에서는 pop LIF (가)가 칸 1등인 경우도 있었지만(H96 (가)+aux, H720 (가)) 후보가 될 수 없다.
5. **축적 aux는 세 과제 어디서도 일관된 이득이 없다.**
   - ETT의 aux 켬 − 끔은 모두 "뚜렷한 차이 없음"이다(R −0.40 … +0.52 %).
   - MIT-BIH는 (나)에서 평균이 낮아진다. Sleep의 pop LIF는 세 출력 모두 낮아진다(19:04 항목).
6. **ETT 칸 사이 순위가 흔들린다.** pop LIF (나)+aux는 ETTm2 H96에서 Spikformer(DE)보다 나빴다(0.1767). ETTh2 H96에서는 1등이었지만 seed 2026 하나(−0.0104)가 만든 것이다.
   - ETTh2 H96에서는 비교 기준 Spikformer(DE)부터 seed 2026에서 유난히 나쁘다. 그래서 그 칸의 평균 차이는 대부분 seed 하나가 정한다.
7. **선택 편향과 seed:** 과제마다 18개 중에서 골랐다. seed는 ETT·MIT-BIH 3개, Sleep fold당 1개다. 순서·기억 대조는 하지 않았다(사용자 결정 11-27).

### 세 과제 후보 (채택 기준, 사전 고정 읽기 = 세 과제 모두 통과, 평균 energy 배율 낮은 순)

| 후보 | MIT-BIH | Sleep | ETT MSE / MAE 낮아진 양 (4칸 평균) | energy × (MIT-BIH / Sleep / ETT) |
|---|---|---|---|---|
| pop LIF (나) | +0.51 %p ("좋음", 3/3) | +0.67 %p (3/5) | 0.0012 / 0.0012 (0.3230 / 0.3552; 8/12) | 1.04 / 1.04 / 1.00 |
| pop LIF (나)+aux | +0.17 | +0.28 | 0.0020 / 0.0015 (0.3222 / 0.3549) | 1.04 / 1.05 / 1.01 |
| pop LIF spike (지금 기준) | +0.18 | +0.13 | 0.0020 / 0.0014 (0.3222 / 0.3550) | 1.17 / 1.15 / 1.02 |
| f-LIF spike+aux | +0.14 | +0.97 | 0.0015 / 0.0011 (0.3227 / 0.3553) | 1.18 / 1.21 / 1.05 |

- 세 과제를 모두 통과하지 못한 나머지 14개: 모든 (가), LIF 전부(ETT 또는 Sleep에서 미달), f-LIF spike / (나) / (나)+aux(ETT 미달), pop LIF spike+aux(분류 미달). 칸별 판정은 종합 요약 표에 있다.
- pop LIF (나) − pop LIF spike(ETT, 사전 규칙): +0.28 %(2/12), "뚜렷한 차이 없음". 12쌍 중 10쌍에서 spike 쪽이 낮다.
- 사후(사전 고정 아님): 세 과제를 모두 통과한 4개 중 3개가 pop LIF다. neuron 직접 비교는 거의 "뚜렷한 차이 없음"이므로, "과제가 바뀌어도 덜 흔들린다"는 탐색적 관찰일 뿐이다.

### attention 덧셈 (보고 전용, 판정 energy는 syops)
- (나)는 실수 Q 때문에 q·k 덧셈이 늘어난다(test 앞 2048개 표본, sample당).

  | 과제 | (나) q·k 덧셈 | spike 출력 q·k 덧셈 |
  |---|---|---|
  | ETT | 70–72천 | 6–10천 |
  | MIT-BIH | 19천 | 6–9천 |
  | Sleep | 39–44천 | 7–16천 |

- 그래도 0.9 pJ로 환산한 attention energy는 0.03–0.11 µJ다. "syops + attention" 배율은 모든 model에서 syops 배율과 같거나 ±0.01 다르다. 판정은 바뀌지 않는다.

### 사후 관찰: ETT의 가장 좋은 시점 (이번 204 run, 0부터 센 epoch)

| 칸 | 가장 좋은 epoch | 멈춘 epoch |
|---|---|---|
| ETTm2 H720 | 51개 중 38개가 epoch 0(첫 epoch 안), 13개가 1 | 11–12 |
| ETTh2 H720 | 0–4 | 11–15 |
| ETTh2 H96 | 1–4 | 12–15 |
| ETTm2 H96 | 3–8 | 14–19 |

멈춘 시점은 patience 10을 기다린 결과다. 11-18 분석의 빠른 과적합과 같다.

### 세 과제의 최종 epoch 결정 방식 (code 확인, 11-29 사용자 질문 3)

| 과제 | 학습 길이 | 시험에 쓰는 가중치 |
|---|---|---|
| ETT (`train_forecast.py`, `run_ett_dual.sh`) | 최대 50(ETTm2) / 100(ETTh2) epoch. validation L1을 epoch마다 4번 잰다(VPE 4). 10 epoch 개선이 없으면 멈춘다(patience 10). ReduceLROnPlateau(patience 2, ×0.1) | validation L1이 가장 낮았던 시점(`checkpoint.pth`) |
| MIT-BIH (`train.py`, `run_mitbih4.sh`) | 30 epoch 고정, cosine 일정. 일찍 멈춤은 `--scheduler reduce`일 때만 켜지므로 여기서는 없다 | 마지막 epoch(`best+model.pt`). `--mitbih_val`(VAL=1)을 쓰지 않은 run에서는 epoch별 "val" 열이 test 파일 값이다. 고르는 데 쓰지 않는다. ECG framework의 3-seed 설정 그대로다 |
| Sleep-EDF (`train_rhythm.py`, `run_sleep.sh`) | 30 epoch 고정, 일찍 멈춤 없음 | 피험자 단위 validation에서 macro-F1이 가장 높은 epoch(`checkpoint.pth`) |

### 정정 (사용자에게 한 보고, log에는 없던 값)
- **11-28 22:38 브리핑의 ETTm2 H96 seed별 표:** 머리말은 "seed 42 / 7 / 2026"이었지만 값은 2026 / 42 / 7 순서였다. 확인용 script가 seed 문자열을 정렬했기 때문이다. "seed 3개 모두"라는 결론은 바뀌지 않는다. 11-29 01:25 브리핑에서 바로잡았다.
- **11-29 브리핑의 "channel 기준":** "채택 기준"의 오타다.

### 사용자 결정 (11-29, 원문)
1. "pop LIF (나)를 기준으로 바꾸고, seed를 늘려서 재확인해줘"
2. "ETT 예측과제에 대해서 튜닝할 필요성은? 튜닝해서 나아진다면 pop LIF (나)로 변경하는 것이 좋고, 그게 아니라면 2순위 모델을 택하는 것이 필요해."
3. 질문에 대한 답(선택지):
   - 채택 조건: "SpikF를 넘으면". 튜닝한 pop LIF (나)의 ETT 4칸 평균이 SpikF 논문값(0.3215 / 0.3550)보다 MSE와 MAE 모두 0.0005 이상 낮아야 한다. 즉 MSE ≤ 0.3210, MAE ≤ 0.3545다. 아니면 2순위가 기준이다.
   - 2순위: pop LIF (나)+aux.
   - 튜닝 축: "lr, hidden_dim, patch 길이, neocortex layer 개수 등".
   - seed: "방금의 ETT 결과가 3seed 결과였다면 우선은 seed를 늘리지말자." 이번 ETT는 seed 42 / 7 / 2026의 3개 결과다. 그래서 지금은 seed를 늘리지 않는다.
- **pop LIF (나)가 목표에 닿기 위해 필요한 것**(지금 0.3230 / 0.3552에서): MSE −0.0020(−0.6 %), MAE −0.0007.
  - 지난 ETT 튜닝(11-19 과적합 조치, 11-24 범위 2)에서 기준 model이 test로 나아진 적은 없다.
  - 가장 큰 튜닝 효과는 범위 2의 R −0.37 %(약 −0.0012)였다.
  - 그래서 목표 도달 가능성은 낮다고 미리 적는다.
- 다음: ETT 튜닝 계획(사전 고정)을 써서 승인을 받은 뒤 실행한다.

### 이 commit에 함께 넣는 것
- 11-28 사용자 질문(pop LIF 수학적 검증과 contribution)에 대한 문헌 조사 보고서. 19:04 항목에서 적은 대로다.
  - `NSMT/reports/pop LIF neuron 수학적 검증과 contribution.md`
  - 노트 `NSMT/research_notes/pop LIF neuron 수학적 검증과 contribution/`

### commit / tag
- 이 항목을 포함한 commit에 annotated tag `exp/nsmt-flif-neo-20261129-rd`를 단다. 이 항목은 자기 commit을 tag로 가리킨다.
- 산출물:
  - run마다 text 파일: `logargs.txt`, `log/{final+result.csv, best_log_0.csv, best_epoch.txt, confusion_matrix.csv, neuron_energy.csv, model+info+per+layer.txt, val_inner.csv}`, `log/last/`의 같은 파일들.
  - `raw.txt`, 요약, attention 집계.
- checkpoint, TensorBoard event, `test_probs.npz`, stdout, pool 로그는 local에 둔다.

## 2026-11-29 05:38 KST — 사전 고정 + 구현 (학습 전): ETT 튜닝으로 pop LIF (나)를 기준 model로 삼을지 정한다 (사용자 결정 11-29, plan 승인 `1-snuggly-galaxy.md`) — 1단계 96 run + 2단계 0–60 run, suite `flif-v1-ett-memdtune`. 명령줄 점검(기존 1820 / 1820 같음, 새 설정 46 맞음, 잘못된 값 8 거절), 고르기·판정 시험 통과(답 심기 7 + 멈춤 10 + 출력 경로 4788개 서로 다름), smoke 21 / 21(첫 epoch 값이 rd run과 모든 자리까지 같음)

### 사용자 결정 (11-29; 04:18 항목에 원문)
- 채택 조건: "SpikF를 넘으면". 튜닝한 pop LIF (나)의 ETT 4칸 평균이 MSE ≤ 0.3215 − 0.0005, MAE ≤ 0.3550 − 0.0005이면 기준 model = 튜닝한 pop LIF (나)다. 아니면 기준 model = pop LIF (나)+aux(rd 설정)다.
- 튜닝 축: "lr, hidden_dim, patch 길이, neocortex layer 개수 등". seed는 늘리지 않는다.
- **energy 상한 (새 답, 원문 선택지): "SpikF 기준만"**. SpikF(934 µJ)의 1.5배만 지키면 되므로 사실상 상한이 없다. Spikformer(DE) 대비 배율은 보고만 하고, 1.5배를 넘으면 세 과제 후보 조건에서 빠진다고 적는다.

### 확인하려는 것
- (1) 이 workstream에서 아직 튜닝하지 않은 축으로 pop LIF (나)의 ETT가 SpikF 목표(0.3210 / 0.3545)에 닿는가?
- (2) 그 결과로 기준 model을 정한다.

### 탐색 범위 (데이터셋마다 따로, 한 번에 한 축)
- 지금 설정(`run_ett_dual.sh`):
  - ETTh2: patch 8, emb 64, heads 8, MLP 0.5, Neocortex 층 1, lr 0.0005, epoch 최대 100
  - ETTm2: patch 8, emb 64, heads 16, MLP 1, Neocortex 층 2, lr 0.0005, epoch 최대 50
- 공통: batch 64, weight decay 0.06, patience 10, PE 0, WDX 1, VPE 4. model은 `COND=rd_pop_lif_memd`이다.

| 축 | 1단계 새 값 | 2a단계: 1단계 승자가 끝 값이면 한 칸 더 |
|---|---|---|
| learning rate (`LR`) | 0.00025, 0.001 | 0.00025 → 0.000125, 0.001 → 0.002 |
| hidden dim (`EMB`, `-emb`) | 32, 128 | 128 → 256 |
| patch 길이 (`PATCH`, 보폭 = patch/2) | 4 (token 48), 16 (token 12) | 4 → 2 (token 96), 16 → 32 (token 6) |
| Neocortex 층 (`TL`, `--time_layers`) | ETTh2 2, 3 / ETTm2 1, 3 | 3 → 4 |

- **2b단계:** 2개 이상의 축이 새 값을 고르면 그 값들을 합친 설정 하나를 돌린다. 2a 값이 1단계 승자보다 좋으면 2a 값으로 합친다.
- 설정마다 H96 / H720 × seed 42 / 7 / 2026 = 6 run이다. 1단계 96 run(ETTm2 먼저), 2a 0–48 run, 2b 0–12 run.
- 지금 설정은 다시 돌리지 않는다. rd batch의 `rd_pop_lif_memd` 12 run(`ebcf18399`)을 쓴다. python code가 그 뒤 바뀌지 않았고, 아래 smoke에서 첫 epoch이 같다.
- 넣지 않은 축: batch, warmup, weight decay, head dropout(11-19 / 11-24에 test 효과 없음). heads, MLP 비율, Hippocampus 층은 사용자가 원하면 나중에 넣는다.

### 고르는 규칙 (validation만, `select_memdtune.py`)
- **점수:** v(c, d) = 6쌍(같은 horizon, 같은 seed)에 걸친 val_L1(c) / val_L1(지금 설정) − 1의 평균이다.
  - val_L1은 `val_loss_best`(checkpoint를 고르는 값)이다. `best_epoch_val_epochs`의 둘째 값과 같은지 확인한다.
- **1단계:** 축마다 새 값 2개 중 v가 낮은 쪽이 v < 0일 때만 이긴다. 같은 값이면 먼저 적힌 값을 고른다.
- **최종:** 데이터셋마다 지금 설정(v = 0)과 돌린 모든 설정 중 v가 가장 낮은 것이다. test는 고른 뒤에만 읽는다.
- **멈추는 경우:**
  - SKIP, 빠진 줄, 중복, 예상 밖 줄, 값이 NaN일 때.
  - seq_len 96 / wdx 1 / vpe 4 / pe 0이 아니거나, wd / drop / bs / wu / auxs가 붙었을 때.
  - suite에 code 버전이 2개 이상일 때.
  - run 폴더 이름에 의도한 patch / 층 / emb / epoch / lr이 없을 때.
  - 지금 설정 12 run이 맞지 않을 때.
  - 이전 단계의 `select_*.json`이 다시 계산한 값과 다를 때.

### 판정 (test, `summarize_memdtune.py`)
- **사용자 규칙:** 4칸 평균(칸마다 seed 3개 평균, 4칸 평균; `compare_spikf_ett.py`와 같음)으로 판정한다.
  - 통과하면 기준 model = 튜닝한 pop LIF (나)다(데이터셋마다 고른 설정).
  - 못 하면 기준 model = pop LIF (나)+aux다.
- **함께 보고 (판정에 쓰지 않음):**
  - 튜닝 효과 T(튜닝 − 튜닝 안 함): 뚜렷한 차이 규칙(R ≤ −1 %이고 8/12쌍)과 채택 기준(0.001).
  - SpikF 재실행 / SpikF-LIF 재실행 대비 채택 기준.
  - Spikformer(DE)(튜닝 안 함, 공정하지 않음) 대비 판정, 채택 기준, energy 배율.
  - pop LIF (나)+aux 대비 차이.
  - 칸별 표, 고른 설정과 validation 점수, 가장 좋은 epoch, run 시간.
  - 사후: 설정들의 validation 점수와 test 변화의 Spearman 상관.
- **사전 예상:**
  - P1: 목표에 닿지 못해 기준 model은 pop LIF (나)+aux가 된다. 필요한 개선은 MSE −0.0020 / MAE −0.0007이고, 지금까지 본 가장 큰 튜닝 효과는 약 −0.0012였다.
  - P2: T는 "뚜렷한 차이 없음"이다.
  - P3: emb 128과 patch 4는 과적합이 빨라져 이기지 못한다.

### 구현 (python model code는 고치지 않음)
- **`forecasting/scripts/run_ett_dual.sh`:** env `EMB`, `PATCH`, `TL`을 추가했다.
  - 값 점검: EMB ≥ 8이고 그 데이터셋 `-nh`로 나누어질 것, PATCH는 2–48의 짝수, TL은 1–6. 아니면 python 전에 멈춘다.
  - 데이터셋 값 뒤에 덧붙인다(argparse는 마지막 값을 쓴다).
  - `_e / _p / _tl`이 stdout 이름, `--tag`, 폴더 찾기에 들어간다. RESULT에는 `emb= / patch= / tl=`이 붙는다.
  - 값을 정하지 않으면 지금과 같다. 이미 있던 `LR`을 그대로 쓴다.
- **새 파일 (forecasting/):**
  - `select_memdtune.py`(고르기, `--stage plan|1|2a|final`)
  - `summarize_memdtune.py`(판정)
  - `test_memdtune.py`(시험)
  - `check_memdtune_smoke.py`(smoke 점검)
  - `scripts/check_tune_cmd.sh`(명령줄 점검)
  - `scripts/memdtune_driver.sh`(driver: 1 → 고르기 → 2a → 고르기 → 2b → 최종 → 판정; 수가 맞지 않거나 SKIP이 있으면 멈춤)
- **slot 규칙:** GPU당 2개(8 slot)로 돌린다. 2a / 2b 대기열에 `EMB=256`이나 `PATCH=2`가 있으면 그 단계만 GPU당 1개로 돌린다. 아래 smoke의 memory 때문이다.

### 점검 결과
1. **명령줄**(`check_tune_cmd.sh`, 가짜 python, 고치기 전 / 뒤):
   - 기존 조건은 case 문의 모든 COND × ETTh2 / ETTm2 × H96 / H720 × env 7가지 = **1820 / 1820 같음**. 모두 python까지 갔다.
   - 새 설정 23 × 2 horizon: 의도한 값이 데이터셋 값 뒤에 붙고, tag와 stdout 이름에 접미사가 있다.
   - 잘못된 값 8개(EMB 40 with heads 16, EMB 4, PATCH 5 / 50 / 0, TL 0 / 7, EMB abc)는 python 전에 거절된다.
2. **`test_memdtune.py`: ALL PASS.**
   - t0: 실제 rd raw.txt의 지금 설정 12 run이 폴더 pattern까지 맞는다.
   - t1–t4: 심은 승자, 2a 대기열 12줄, 2b 합친 설정, 최종 선택이 그대로 나온다.
   - t5 / t6: 작은 test 이득은 "통과 못 함 → pop LIF (나)+aux", 큰 이득은 "통과 → 튜닝한 pop LIF (나)"로 나온다.
   - t7: ETTh2 6쌍에만 −6 %를 심으면 R −3 %, 6/12 → "뚜렷한 차이 없음"이다. 처음에는 제가 "좋음"을 기대했는데, 규칙상 8/12가 필요하므로 시험의 기대를 고쳤다.
   - 멈춤 10가지가 모두 멈췄다.
   - t9: 어느 단계에서든 나올 수 있는 설정 4788 run의 stdout 이름과 run 폴더가 서로 다르다.
3. **smoke**(`results/smoke-memdtune-20261129/raw.txt`, `EPOCHS=1`, seed 42; `check_memdtune_smoke.py` ALL PASS):
   - RESULT 21, SKIP 0.
   - 모든 run의 `logargs.txt`가 의도한 lr / embed_dim / patch_size / time_num_layers를 갖는다.
   - token 수가 patch에 맞다(2 / 4 / 8 / 16 / 32 → 96 / 48 / 24 / 12 / 6).
   - **지금 설정(ETTh2 H96)의 epoch 0 `best_log_0.csv` 줄과 `val_inner.csv` 4줄이 rd run과 모든 자리까지 같다.**

   1 epoch 뒤 값이라 energy는 다 학습된 뒤와 다르다. 규모만 본다.

   | 설정 | 최대 memory | run 시간 | energy µJ |
   |---|---|---|---|
   | ETTm2 H720 emb 256 + patch 2 + 층 4 (극단) | **19.20 GB** | **2900 s** | 709.1 |
   | ETTm2 H720 patch 2 | 4.60 GB | 622 s | 160.7 |
   | ETTm2 H720 emb 256 | 2.29 GB | 286 s | 175.0 |
   | ETTh2 H96 patch 2 / emb 256 | 3.08 / 1.87 GB | 156 / 122 s | 34.6 / 47.9 |
   | ETTh2 H96 patch 4 / emb 128 | 1.20 / 0.98 GB | 106 / 107 s | 18.3 / 21.5 |
   | ETTh2 H96 지금 설정 / lr 4가지 | 0.50 GB | 99–121 s | 10.1–10.2 |
   | ETTh2 H96 층 2 / 3 / 4 | 0.56–0.69 GB | 74–110 s | 10.2–10.5 |
   | ETTh2 H96 emb 32 / patch 16 / patch 32 | 0.27 / 0.23 / 0.11 GB | 102 / 67 / 67 s | 4.9 / 6.0 / 4.0 |

   smoke run의 sha 칸은 commit 전 HEAD(`eead8dd7c`)이다.

### 미리 막은 실수 (내 것)
- **처음 정한 suite 이름 `flif-v1-ett-tune`은 10월 튜닝 단계(10-30 / 10-31)의 기존 suite였다.** 그대로 돌렸다면 그 raw.txt에 새 줄을 덧붙일 뻔했다.
  - 고르기 script를 실제 tree에서 처음 돌렸을 때 "unexpected row ETTh2 lr 0.002"로 멈춰서 알았다.
  - 그 suite의 파일은 바뀌지 않았다(`git status` 깨끗함). 이름을 `flif-v1-ett-memdtune`으로 바꿨다.
- **처음 이름 `summarize_tune.py`는 classification/의 예전 script(10월 튜닝 단계 3)와 겹쳤다.** import 경로상 그쪽이 먼저 잡혀서 시험이 엉뚱한 `main()`을 불렀다. 이름을 `*_memdtune.py`로 바꿨다.

### 비용 (run 수와 실측 시간만)
- 1단계 96 run, 2단계 0–60 run.
- 지금 설정의 실측 run 시간(rd): ETTm2 H96 1954–4064 s, ETTm2 H720 1592–1890 s, ETTh2 594–812 s.
- 큰 설정은 위 smoke처럼 1 epoch부터 더 길다. 극단 설정은 1 epoch에 2900 s였다.

### 한계
- 한 번에 한 축만 바꾼다. 축끼리의 상호작용은 2b 합친 설정 하나로만 본다.
- 튜닝은 pop LIF (나)만 한다. 2순위와 Spikformer(DE)는 튜닝하지 않는다. SpikF 논문값은 저자가 튜닝한 값이다.
- seed 3개, validation과 test가 같은 seed다. 고르기는 validation만 보지만, test와의 상관이 약할 수 있다(11-24에서 그랬다).
- patch를 키우면 token이 줄어 Neocortex token 축의 역할이 약해진다. emb를 키우거나 patch를 줄이면 Spikformer(DE) 대비 energy가 1.5배를 넘을 수 있다(보고만 한다).

### commit
- 이 항목, runner, 새 script 6개, smoke `raw.txt`를 사전 고정 commit 하나로 묶는다. push하고 확인한 뒤 tmux `flif_tune`에서 driver를 시작한다.
- 도는 동안에는 commit하지 않고 code를 고치지 않는다.

## 2026-11-29 11:20 KST — 결과: ETT 튜닝으로 pop LIF (나)를 기준 model로 삼을지 (사전 고정 `8f5e555be`, suite `flif-v1-ett-memdtune`, 120 run) — **사용자 규칙을 통과했다: 기준 model = 튜닝한 pop LIF (나)(ETT는 두 데이터셋 모두 patch 32).** 4칸 평균 MSE 0.32038 / MAE 0.35311로 목표(≤ 0.3210 / ≤ 0.3545)를 넘는다. 다만 MSE 여유는 SpikF 논문값 대비 0.0011(목표 대비 0.0006)뿐이고, 4칸 중 2칸(ETTh2 H720, ETTm2 H96)의 MSE는 SpikF 논문값보다 나쁘다. 이긴 설정은 Neocortex token이 6개(지금 24개)다. Spikformer(DE)와 pop LIF (나)+aux는 patch 32로 돌리지 않았다. 제 사전 예상 P1(목표에 닿지 못함)은 틀렸다

### 나쁜 점과 제 실수 먼저
- **제 사전 예상 P1이 틀렸다.** "목표에 닿지 못해 기준 model은 pop LIF (나)+aux가 된다"고 적었는데, 튜닝한 pop LIF (나)가 통과했다. P2(T "뚜렷한 차이 없음")와 P3(emb 128과 patch 4는 이기지 못함)는 맞았다.
- **통과 여유가 좁다.**
  - MSE: 0.32038, 목표 0.3210까지 0.0006, SpikF 논문값 0.3215까지 0.0011.
  - seed별 4칸 평균 MSE(seed 42 / 7 / 2026): 0.3201 / 0.3209 / 0.3202. 세 seed가 따로도 목표 아래지만, seed 7은 0.0001 차이다.
  - MAE는 여유가 있다: 0.3533 / 0.3535 / 0.3525, 평균 0.35311.
- **칸별로 보면 4칸 중 2칸의 MSE가 SpikF 논문값보다 나쁘다.**
  - 나쁜 칸: ETTh2 H720 0.4167 vs 0.4160, ETTm2 H96 0.1756 vs 0.1750.
  - 좋은 칸: ETTh2 H96 0.2887 vs 0.2900, ETTm2 H720 0.4005 vs 0.4050.
  - 평균 통과는 ETTm2 H720(−0.0045)이 주로 만든다. MAE는 ETTm2 H96만 나쁘다(0.2526 vs 0.2510).
- **SpikF-LIF 재실행(0.3199 / 0.3533, 다른 대화의 수정 baseline)은 MSE에서 넘지 못한다**(−0.0005). 사용자 규칙의 비교 대상(SpikF 논문값)은 아니다.
- **튜닝 효과 T는 사전 규칙으로 "뚜렷한 차이 없음"이다.** R −0.76 %로 12/12쌍이 낮지만 R ≤ −1 %에 못 미친다. 채택 기준(0.001)으로는 통과한다(+0.0026 / +0.0021).
- **비교가 공정하지 않다.** 튜닝은 pop LIF (나)만 했다. Spikformer(DE)와 pop LIF (나)+aux는 patch 8 그대로다.
  - 이긴 축이 patch 길이다. 다른 대화(f_lif_pop_v3, `origin/exp/f-lif-pop-v3`의 `docs/PROJECT_LOG.md` 11-23 23:07 항목, tag `-sfpt16`)에서는 SF-de(Spikformer(DE)에 해당)를 그쪽 튜닝 model과 같은 patch 16으로 돌리자 두 model의 차이가 없어졌다(R +0.16 %, 6/12).
  - 그래서 Spikformer(DE) 대비 "좋음"(R −1.03 %, 11/12쌍)이 model 때문인지 patch 때문인지 이 batch로는 가릴 수 없다.
- **contribution 쪽 문제:** patch 32(보폭 16)에서 Neocortex token은 6개다(지금 24개). "Neocortex가 token 축을 따라 기억한다"는 주장의 근거가 약해진다. patch 32에서 순서·기억 통제(섞기, 기억 끄기)는 아직 하지 않았다.
- 가장 좋은 epoch은 여전히 이르다(epoch 0–7, 11–18 epoch에서 멈춤). 빠른 과적합은 그대로다.

### 무엇을 했나
- 사전 고정(`8f5e555be`, 05:38 항목) 그대로 돌렸다. driver `memdtune_driver.sh 0,1,2,3,0,1,2,3`, tmux `flif_tune`.
  - 1단계 96 run: 05:39:53 → 10:29:49. RESULT 96 / 96, SKIP 0.
  - 2a 12 run: → 10:52:56. RESULT 108 / 108, SKIP 0.
  - 2b 12 run: → 11:17:42. RESULT 120 / 120, SKIP 0.
  - 이어서 최종 고르기와 `summarize_memdtune.py`. ALL DONE 11:17:43.
- code 버전: 튜닝 run 모두 `8f5e555be`. 지금 설정은 rd `ebcf18399`, Spikformer(DE)는 r1 `546d16ba5`.
- emb 256 / patch 2가 대기열에 없어서 모든 단계를 GPU당 2개(8 slot)로 돌렸다.

### 고르기 (validation만; 숫자 = 6쌍 평균 val L1 상대 변화, 음수가 좋음)
| 축 | ETTm2 | ETTh2 |
|---|---|---|
| lr 0.00025 / 0.001 | +0.02 / +0.06 % → 0.0005 유지 | +0.12 / +0.11 % → 0.0005 유지 |
| emb 32 / 128 | **−0.12 %** (5/6쌍) / +0.31 % | **−0.14 %** (3/6쌍) / +0.42 % |
| patch 4 / 16 | +0.30 % / **−0.45 %** (6/6쌍) | +0.50 % / **−0.21 %** (4/6쌍) |
| Neocortex 층 | 1층 **−0.07 %** (4/6쌍) / 3층 −0.01 % | 2층 **−0.03 %** (3/6쌍) / 3층 +0.10 % |
| 2a: patch 32 | **−0.57 %** (6/6쌍) | **−0.28 %** (4/6쌍) |
| 2b: 합친 설정 | emb 32 + patch 32 + 1층: −0.45 % | emb 32 + patch 32 + 2층: +0.06 % |
| **최종 (v 최저)** | **patch 32** (lr 0.0005, emb 64, 층 2) | **patch 32** (lr 0.0005, emb 64, 층 1) |

- ETTh2의 2층 승리(−0.03 %, 3/6쌍)는 사실상 잡음이지만, 규칙("v < 0이면 이김")대로 2b에 넣었다.
- 사후: validation 점수와 test MSE 변화의 Spearman 상관은 ETTm2 +0.95, ETTh2 +0.58이다(설정 11개). 11-24 범위 2(seed 42 하나)보다 validation 고르기가 test를 잘 따랐다.
- 사후: ETTh2 합친 설정은 validation +0.06 %로 지고 test는 −0.99 %로 가장 좋았다. 규칙대로 고르지 않았다.

### 판정 (test, 사전 규칙; `results/flif-v1-ett-memdtune/summary.md`)
| model | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | 4칸 평균 | energy µJ |
|---|---|---|---|---|---|---|
| **튜닝한 pop LIF (나)** | 0.2887 / 0.3331 | 0.4167 / 0.4330 | 0.1756 / 0.2526 | 0.4005 / 0.3937 | **0.3204 / 0.3531** | **7.98** |
| pop LIF (나), 지금 설정 | 0.2912 / 0.3352 | 0.4208 / 0.4371 | 0.1763 / 0.2530 | 0.4037 / 0.3954 | 0.3230 / 0.3552 | 25.90 |
| pop LIF (나)+aux | 0.2881 / 0.3341 | 0.4216 / 0.4372 | 0.1767 / 0.2533 | 0.4022 / 0.3951 | 0.3222 / 0.3549 | 25.95 |
| Spikformer(DE) | 0.2903 / 0.3355 | 0.4249 / 0.4403 | 0.1767 / 0.2534 | 0.4048 / 0.3963 | 0.3242 / 0.3564 | 25.82 |
| SpikF (논문) | 0.2900 / 0.3360 | 0.4160 / 0.4360 | 0.1750 / 0.2510 | 0.4050 / 0.3970 | 0.3215 / 0.3550 | — |
| SpikF 재실행 | 0.2905 / 0.3355 | 0.4183 / 0.4358 | 0.1749 / 0.2524 | 0.4053 / 0.3965 | 0.3222 / 0.3551 | 934.59 |
| SpikF-LIF 재실행 | 0.2861 / 0.3311 | 0.4177 / 0.4360 | 0.1728 / 0.2507 | 0.4030 / 0.3956 | 0.3199 / 0.3533 | 785.46 |

- **사용자 규칙:** 0.32038 ≤ 0.3210이고 0.35311 ≤ 0.3545다. **통과 → 기준 model = 튜닝한 pop LIF (나)다.**
- 함께 보고 (두 판정):

| 비교 | 사전 규칙 (R, 낮은 쌍) | 판정 | 여유 MSE / MAE | energy 배율 | 채택 기준 |
|---|---|---|---|---|---|
| T: 튜닝 − 지금 설정 | −0.76 %, 12/12 | 뚜렷한 차이 없음 | +0.0026 / +0.0021 | 0.31 | 통과 |
| 튜닝 − Spikformer(DE) (튜닝 안 함, 공정하지 않음) | −1.03 %, 11/12 | **좋음** | +0.0038 / +0.0033 | 0.31 | 통과 |
| 튜닝 − pop LIF (나)+aux | | | +0.0018 / +0.0018 | 0.31 | |
| SpikF 논문값 대비 | | | +0.0011 / +0.0019 | — | 통과 |
| SpikF 재실행 대비 | | | +0.0019 / +0.0019 | 0.009 | 통과 |
| SpikF-LIF 재실행 대비 | | | −0.0005 / +0.0002 | 0.010 | 통과 못 함 |

- **energy:** patch 32는 token이 줄어 energy가 내려간다. 7.98 µJ로 지금 설정의 0.31배, SpikF 재실행의 0.009배다. 세 과제 후보 조건(Spikformer(DE)의 1.5배 이하)도 ETT에서는 문제가 없다.
- 가장 좋은 epoch : 그때 val : 돈 epoch(튜닝 run): ETTh2 5 / 3 / 4(H96), 3 / 4 / 5(H720); ETTm2 2 / 3 / 7(H96), 2 / 1 / 0(H720). seed 순서는 42 / 7 / 2026이다. run 시간은 ETTh2 416–472 s, ETTm2 1090–1387 s다.

### 결론
- **사용자 규칙(11-29)에 따라 기준 model은 튜닝한 pop LIF (나)다.** ETT 설정은 두 데이터셋 모두 patch 32이고, 나머지는 rd 설정 그대로다.
  - 분류 과제(MIT-BIH, Sleep-EDF)의 pop LIF (나)는 rd 설정 그대로다.
- runner 기본값은 바꾸지 않았다. 지금은 `PATCH=32`를 따로 줘야 한다. 기본값으로 둘지는 사용자 결정을 기다린다.
- 이 결론은 seed 3개, 튜닝한 쪽이 pop LIF (나)뿐이라는 조건에서다. 통과 여유가 좁다(MSE 0.0006).

### 다음 후보 (사용자 결정 대기; 하지 않았다)
1. **공정성 확인:** Spikformer(DE)와 pop LIF (나)+aux를 patch 32로 돌린다(각 12 run). 앞선 이유가 model인지 patch인지 가린다.
2. **patch 32에서 Neocortex가 하는 일:** 학습 없이 token 섞기와 기억 끄기 평가를 한다. token 6개에서도 순서와 기억을 쓰는지 본다.
3. seed 늘리기(사용자가 11-29에 미뤄 둠).

### 산출물
- Git: `results/flif-v1-ett-memdtune/{raw.txt, select_1.json, select_2a.json, select_final.json, summary.md, decision.json}`.
- Git: run 120개마다 text 파일 10개(`logargs.txt`, `log/{best_epoch.txt, best_log_0.csv, final+result.csv, model+info+per+layer.txt, neuron_energy.csv, val_inner.csv}`, `log/last/{final+result.csv, model+info+per+layer.txt, neuron_energy.csv}`), `log/flif-v1-ett-memdtune/` 아래 1200개.
- local만: checkpoint(`model_state/`), TensorBoard event(`log/train_0`, `log/val_0`), stdout 120개, pool 로그 `results/flif-v1-ett-memdtune-pool.log`.
- 대기열 파일(`scripts/queues/memdtune-{1,2a,2b}-20261129.txt`)은 pool이 읽으면서 비웠다. 내용은 `select_*.json`과 RESULT 줄로 다시 만들 수 있다.

### commit
- 이 항목과 위 산출물을 commit 하나로 묶는다. tag는 `exp/nsmt-flif-neo-20261129-tune`이다(이 항목의 commit은 tag로 찾는다).
- branch `exp/nsmt-flif-neo`와 이 tag만 push한다.

## 2026-11-29 12:15 KST — 사용자 요청 기록 + 사전 고정 + 구현 (학습 전): patch 32 batch, suite `flif-v1-ett-p32` (48 run + 학습 없는 평가 60개) — (1) 같은 patch 32에서 Spikformer(DE)와 pop LIF (나)+aux를 돌려 튜닝한 pop LIF (나)의 앞섬이 model 때문인지 patch 때문인지 가린다. (2) 튜닝한 pop LIF (나)에서 Neocortex의 순서·기억이 쓰이는지(학습 없는 평가)와 이득을 주는지(기억 끈 / 순서 섞은 Neocortex로 다시 학습)를 본다. (3) patch 32가 관행인지 문헌·공식 code 조사(진행 중, 학습과 별개). 명령줄 점검(기존 588 / 588 + 1848 / 1848 같음, 새 설정 32, 잘못된 값 7 거절), 판정 script 시험 18 / 18, smoke 5 / 5(Spikformer(DE) patch 8 첫 epoch이 r1 run과 모든 자리까지 같음), 평가 smoke 5 / 5

### 사용자 요청 (11-29, 원문)
"1. 1번을 진행하고 2. 튜닝한 pop LIF (나) 에 대해서 Neocortex 도입 배경의 근거(순서, 기억 등)의 근거가 될 수 있는 실험을 진행하자. 3. 우선은 관행적으로 patch 32 설정을 두는 것이 흔한 일인지 웹/학술 DB/공식 github code 등을 통해 조사해줘."
- "1번" = 11:20 항목의 다음 후보 1(공정성 확인: Spikformer(DE)와 pop LIF (나)+aux를 patch 32로).

### 확인하려는 것
- **(1) 공정성:** 튜닝한 pop LIF (나)(patch 32)가 같은 patch 32의 Spikformer(DE)보다 나은가? patch 8에서의 앞섬(11:20 항목: R −1.03 %, 11/12쌍, 여유 0.0038 / 0.0033)이 patch 길이에서 온 것인가?
- **(2) Neocortex의 순서·기억:**
  - 기대는 정도(학습 없음): 저장된 model에서 token 순서를 섞거나 Neocortex 기억을 끄면 test가 얼마나 나빠지는가?
  - 이득(다시 학습): 기억 없는 Neocortex, 순서를 섞어 읽는 Neocortex로 학습한 model보다 튜닝한 model이 나은가?
- **(3) 관행 조사:** 학습과 별개로 진행한다. 결과는 `NSMT/reports/ETT patch 길이 관행 조사.md`(조사 기록 `NSMT/research_notes/ETT patch 길이 관행 조사/`)에 둔다. 이 batch의 판정에는 쓰지 않는다.

### 새로 돌리는 run (48개, 모두 PATCH=32, ETTh2 / ETTm2 × H96 / H720 × seed 42 / 7 / 2026, ETTm2 먼저)
| 이름 | 조건 | runner | 뜻 |
|---|---|---|---|
| sf32 | `spkall_lif` | `run_ett_mixer.sh` | Spikformer(DE), patch 32 |
| aux32 | `rd_pop_lif_memd_acc` | `run_ett_dual.sh` | pop LIF (나)+aux, patch 32 |
| nml32 | `rd_pop_lif_memd_nml` (`--neo_memoryless`) | `run_ett_dual.sh` | 튜닝한 model과 같고, Neocortex가 token마다 따로 돈다(token 사이로 membrane 상태가 넘어가지 않음) |
| nshuf32 | `rd_pop_lif_memd_nshuf` (`--neo_shuffle`) | `run_ett_dual.sh` | 튜닝한 model과 같고, Neocortex만 token을 무작위 순서로 읽는다(학습 때 sample마다 새 순서, 평가 때 고정 순서 하나, 출력은 제자리로) |

- 나머지 설정은 모두 기본값이다(lr / emb / 층 / batch 그대로, PE 0, WDX 1, VPE 4, patience 10, best validation weight로 test).
- 비교 기준 run(다시 돌리지 않음):
  - 튜닝한 pop LIF (나) = `flif-v1-ett-memdtune`의 patch 32 행 12개(sha `8f5e555be`).
  - patch 8 기준: pop LIF (나) / (나)+aux = `flif-v1-ett-rd`(`ebcf18399`), Spikformer(DE) = `flif-v1-ett-r1`(`546d16ba5`).
- 쌍은 같은 칸, 같은 seed끼리 맞춘다.

### 학습 없는 평가 (`classification/order_eval_p32.py`; 11-20 `order_eval_rand.py`를 따름)
- 대상 60개: 튜닝한 pop LIF (나) p32, pop LIF (나) p8(token 24), aux32, sf32, nml32 각 12개. weight는 test에 쓴 것(`checkpoint.pth`)이다.
- 변형:
  - **body:** row(한 window의 한 channel)마다 새 무작위 순서로 Hippocampus와 Neocortex 입력 token을 함께 섞고, head 전에 제자리로 돌린다. 반복 5번(generator seed 1000 + r).
  - **neo:** Neocortex만 섞는다(pop LIF model).
  - **memoff:** Neocortex가 token마다 따로 돈다(pop LIF model, 결정적이라 1번).
  - **all(참고):** body와 같지만 제자리로 돌리지 않는다(head도 엉뚱한 자리를 읽음).
- 값 r = 바뀐 test MSE / 정상 test MSE − 1(%)이다.
- **점검(실패하면 멈춤):**
  - 정상 순서가 기록된 test MSE / MAE를 재현해야 한다(차이 ≤ 2e-6).
  - pe 0, token 수(6 / 24)가 맞아야 한다.
  - sf32와 nml32는 body가 정상과 같아야 한다(|비 − 1| ≤ 1e-4). bias가 없고 Neocortex 기억도 없으면 body는 순서를 못 보기 때문이다.
  - pop LIF model은 body = neo여야 한다(≤ 1e-4).
  - 변형 뒤 정상 값이 그대로 돌아와야 하고, 모든 값이 유한해야 한다.

### 판정 (사전 고정; `forecasting/summarize_p32.py`)
- **비교 규칙:** 각 비교마다 두 판정을 함께 낸다.
  - 뚜렷한 차이 규칙: R = 12쌍 MSE 비 − 1의 평균. R ≤ −1 %이고 8/12쌍 이상 낮으면 "좋음", 반대면 "나쁨".
  - 채택 기준: 4칸 평균 MSE와 MAE가 각각 0.001 이상 낮고, energy가 1.5배 이하.
- **F1 (주 판정, 요청 1):** 튜닝한 pop LIF (나) vs sf32.
  - 채택 기준을 통과하면 "같은 patch에서도 앞선다".
  - 아니면 "같은 patch에서는 앞서지 않는다": patch 8에서의 앞섬은 patch 길이와 함께 온 것이다.
- **F2 / F4 (보고):** sf32 vs Spikformer(DE) p8, aux32 vs pop LIF (나)+aux p8. patch 길이 효과가 튜닝 안 한 model에도 있는지 본다.
- **F3 (보고):** aux32 vs 튜닝한 pop LIF (나). aux32가 채택 기준을 통과하면 "사용자 결정 필요"로 표시한다. 기준 model은 여기서 바꾸지 않는다(11-29 사용자 규칙으로 이미 정함).
- **G1 기억 이득 / G2 순서 이득 (요청 2):** 튜닝한 model vs nml32 / nshuf32.
  - 튜닝한 쪽이 채택 기준을 통과하거나 "좋음"이면 "이득".
  - 대조 쪽이 채택 기준을 통과하거나 "나쁨"이면 "손해".
  - 둘 다 아니면 "이득이 보이지 않음".
- **기대는 정도 (학습 없음):**
  - "순서에 기댄다" = body r 평균 ≥ +0.5 %이고 12 run 중 10개 이상 r > 0.
  - "기억에 기댄다" = memoff r 평균 ≥ +0.5 %이고 10/12 이상.
  - 아니면 "거의 안 기댄다". 기대는 정도는 이득이 아니다(11-20 항목).
- **함께 보고:**
  - 모든 patch 32 model의 SpikF 비교: 사용자 목표 0.3210 / 0.3545, SpikF 재실행, SpikF-LIF 재실행.
  - 칸별 표, energy, 가장 좋은 epoch.
- **멈추는 경우:**
  - SKIP, 빠진 줄·중복·예상 밖 줄.
  - patch 32가 아니거나 다른 덮어쓰기(lr / emb 등)가 있을 때.
  - seq 96 / wdx 1 / vpe 4 / pe 0이 아닐 때, NaN일 때.
  - suite에 code 버전이 2개일 때, 평가 json이 빠졌을 때.

### 사전 예상
- **P1 (F1):** "같은 patch에서는 앞서지 않는다." 채택 기준을 통과하지 못하고, 뚜렷한 차이 규칙은 "뚜렷한 차이 없음"이다.
  - 근거: 다른 대화(11-23 `-sfpt16`)에서 같은 patch로 맞추자 차이가 없어졌다. 11-19 N2에서도 기준 − Spikformer(DE)는 차이가 없었다.
- **P2 (F2):** Spikformer(DE)도 patch 32에서 나아진다(R −0.5 ~ −1 %, 우리 쪽 T −0.76 %와 비슷).
- **P3 (F3):** aux32는 튜닝한 model과 차이가 없다(표시 없음).
- **P4 (기대는 정도):**
  - body는 두 patch 모두 "거의 안 기댄다"(11-20: spike 기준 model +0.30 %). patch 32는 token이 6개라 더 작을 것이다.
  - memoff r은 body r보다 크다. 다만 "기억에 기댄다"를 넘을지는 모르겠다.
- **P5 (G1 / G2):** 둘 다 "이득이 보이지 않음". ETT에서는 flat head가 token 자리를 읽어 순서 정보를 주기 때문이다(11-20 결론).

### 점검 결과 (모두 통과해야 시작)
1. **명령줄**(`forecasting/scripts/check_p32_cmd.sh`, 가짜 python, 고치기 전 사본은 scratchpad):
   - mixer runner의 모든 COND × ETTh2 / ETTm2 × H96 / H720 × env 7가지 = **588 / 588 같음**.
   - dual runner의 모든 COND(+ rd 7개) = **1848 / 1848 같음**.
   - 모두 python까지 갔다(2436 / 2436).
   - 새 설정:
     - mixer `PATCH=16 / 32`: 마지막에 `--patch_size P`, tag와 stdout에 `_p<P>`(16개).
     - dual `_nml` / `_nshuf`: 기준 조건 + `--neo_memoryless` / `--neo_shuffle` 하나만 다르고, tag와 stdout에 접미사(16개).
   - 잘못된 값 7개(PATCH 5 / 50 / 0 / abc, `rd_pop_lif_memd_nshuf_acc`, `rd_pop_lif_nml`, `rd_pop_lif_memd_nml_nshuf`)는 python 전에 거절된다.
2. **`forecasting/test_p32.py`: 18 / 18 PASS.**
   - 답 심기 8개: 모두 같음 → "앞서지 않음", sf32 3 % 나쁨 → "앞선다", 기억 이득 / 순서 손해, aux32 표시, energy 초과, SpikF 목표.
   - 멈춤 9개 + 평가 json 없이 도는 경우 1개.
3. **smoke**(`results/smoke-p32-20261129/raw.txt`, `EPOCHS=1`, ETTh2 H96 seed 42): RESULT 5, SKIP 0.
   - `logargs.txt`에 patch_size 32, `neo_memoryless` / `neo_shuffle` / `aux_past rand` / `hippo_ssa`가 의도대로 들어 있다.
   - token 수는 patch 32에서 6, patch 8에서 24다.
   - **Spikformer(DE) patch 8의 epoch 0 `best_log_0.csv` 줄과 `val_inner.csv` 4줄이 r1 run(`546d16ba5`)과 모든 자리까지 같다.** mixer 경로가 그 뒤 바뀌지 않았다는 뜻이다.
4. **평가 smoke**(`order_eval_p32.py --smoke`, R = 1; 점검과 시간만 출력, 값은 보지 않음): 5 / 5 model 점검 통과.
   - 튜닝한 model과 patch 8 model은 실제 run, 나머지는 smoke run으로 했다.
   - 시간은 model당 3–17 s다.

### 구현 (python model code는 고치지 않음)
- `forecasting/scripts/run_ett_mixer.sh`: env `PATCH`를 추가했다(run_ett_dual.sh와 같은 방식). 값을 정하지 않으면 그대로다.
- `forecasting/scripts/run_ett_dual.sh`: rd_* 끝 접미사 `_nml` / `_nshuf`를 추가했다. 붙이지 않으면 그대로다.
- 새 파일:
  - `classification/order_eval_p32.py`
  - `forecasting/summarize_p32.py`
  - `forecasting/test_p32.py`
  - `forecasting/scripts/check_p32_cmd.sh`
  - `forecasting/scripts/p32_driver.sh`(pool 48 → RESULT 48 / SKIP 0 확인 → 평가 4 shard → 평가 요약 → 판정; 하나라도 실패하면 멈춤)
- slot은 GPU당 2개(8 slot)다. patch 32 run의 memory는 smoke에서 0.11–0.23 GB였다(11-29 05:38 항목).

### 한계
- ETT의 flat head는 token 자리를 읽으므로 순서 정보가 head로 들어온다(11-20). 그래서 이 batch로는 "Neocortex가 순서로 점수를 낸다"를 보이기 어렵다.
  - 더 직접적인 시험은 head가 위치를 모르게 하는 것(token 평균 head)이다. 이 경우 bias 없는 Spikformer(DE)는 순서를 전혀 못 본다. 이번에는 하지 않는다(model code 변경 필요).
- seed 3개다. Spikformer(DE)와 (나)+aux는 patch만 바꿨고 다른 축은 튜닝하지 않았다.
- token 6개라 Neocortex가 거치는 시간 단계가 6개뿐이다.

### commit
- 이 항목, runner 2개, 새 파일 5개, smoke `raw.txt`를 사전 고정 commit 하나로 묶는다.
- push하고 확인한 뒤 tmux `flif_p32`에서 driver를 시작한다. 도는 동안에는 commit하지 않고 code를 고치지 않는다.
- 관행 조사(3)의 보고서와 조사 기록은 결과 commit에 넣는다(지금 작성 중).

## 2026-11-29 14:29 KST — 결과: patch 32 batch (사전 고정 `146d0a22d`, suite `flif-v1-ett-p32`, 48 run + 학습 없는 평가 60개) — **같은 patch 32에서는 튜닝한 pop LIF (나)가 Spikformer(DE)보다 앞서지 않는다**(F1: 채택 기준 미달, R +0.20 %, 12쌍 중 5쌍만 낮음, 여유 MSE −0.0006 / MAE −0.0001, energy 1.04배). patch 8에서의 앞섬은 patch 길이에서 왔다. Spikformer(DE)도 patch 32에서 R −1.22 %(12 / 12쌍), 여유 0.0044 / 0.0034로 좋아진다. **Neocortex 기억을 끄고 다시 학습한 model이 MSE 0.0011, MAE 0.0006 더 낮다**(채택 기준은 MAE에서 미달, 뚜렷한 차이 없음). Neocortex가 순서를 섞어 읽게 해도 차이가 없다. 튜닝한 model(token 6개)은 순서·기억에 거의 기대지 않는다(body −0.07 %, memoff +0.10 %). patch 8(token 24개) model은 기댄다(+1.67 % / +2.34 %, 11 / 12 run). 제 사전 예상 P4의 일부("patch 8도 거의 안 기댄다")는 틀렸다. patch 길이 관행 조사 보고서(요청 3)도 함께 넣는다

### 나쁜 결과와 틀린 예상 (먼저)
1. **F1:** 같은 patch 32에서 Spikformer(DE)가 4칸 평균으로 조금 낫다(0.3197 / 0.3530 vs 0.3204 / 0.3531). 두 판정 모두 차이 없음이다. 11:20 항목의 "튜닝한 pop LIF (나)가 Spikformer(DE)(patch 8)보다 낫다"(R −1.03 %, 11 / 12쌍, 여유 0.0038 / 0.0033)는 patch 길이를 맞추지 않은 비교였다.
2. **G1:** 기억 없는 Neocortex(`--neo_memoryless`, token마다 따로 돎)로 학습한 model이 4칸 중 3칸에서 낮고 1칸은 같다(12쌍 중 9쌍 낮음).
   - 4칸 평균 0.3193 / 0.3525로 이 batch의 patch 32 model 가운데 가장 좋다.
   - 기억 없는 model을 튜닝한 model 대신 채택하는지 보면: MSE 여유 0.0011은 기준(0.001)을 넘지만 MAE 0.0006은 넘지 못한다 → 미달. 뚜렷한 차이 규칙도 R −0.37 %(튜닝한 model 기준 +0.37 %)로 차이 없음이다.
   - 즉 이 설정에서 Neocortex의 token 축 기억은 이득이 없고, 평균으로는 조금 손해 쪽이다.
3. **학습 없는 평가:** ETTh2 H96에서는 튜닝한 model의 token 순서를 섞거나 기억을 끄면 test가 오히려 좋아진다(body −1.27 %, memoff −1.10 %, seed 3개 모두 음수). ETTm2 H96에서만 기댄다(body +1.08 %, memoff +1.50 %, seed 3개 모두 양수). 그러나 ETTm2 H96도 다시 학습한 기억 없는 model과 차이가 없다(0.1751 vs 0.1756). 쓰이지만 필요하지는 않다는 뜻이다.
4. **SpikF 비교:** Spikformer(DE) patch 32도 사용자 목표(≤ 0.3210 / ≤ 0.3545)를 넘는다. 여유는 SpikF 논문값 대비 +0.0018 / +0.0020으로 튜닝한 model(+0.0011 / +0.0019)보다 크다. "SpikF를 넘는다"는 우리 model만의 성질이 아니다. patch 32 model 5개 모두 SpikF-LIF 재실행(0.3199 / 0.3533)은 채택 기준으로 넘지 못한다.
5. **사전 예상 대조:**
   - P1(F1 "같은 patch에서는 앞서지 않는다", 두 판정 모두 차이 없음): **맞음.**
   - P2(Spikformer(DE)도 patch 32에서 R −0.5 ~ −1 %): **방향은 맞고 크기는 범위를 넘었다**(R −1.22 %, 12 / 12쌍, 사전 규칙 "좋음", 채택 기준 통과).
   - P3(aux32 = 튜닝한 model, 표시 없음): **맞음**(R +0.00 %, 여유 +0.0000 / −0.0001, F3 표시 없음).
   - P4(body는 두 patch 모두 "거의 안 기댄다", memoff r > body r): **patch 8 부분이 틀렸다.** patch 8 model은 body +1.67 %(11 / 12)로 "기댄다"이고 memoff도 +2.34 %(11 / 12)로 "기댄다"다. patch 32는 "거의 안 기댄다"로 맞다. memoff r > body r는 두 patch 모두 맞다(patch 32는 +0.10 vs −0.07로 둘 다 0 근처).
     - 틀린 이유(사후 추정): 11-20의 +0.30 %는 spike를 읽는 기준 model이었고, 이번 patch 8 model은 membrane을 그대로 query로 쓰는 (나)다.
   - P5(G1 / G2 "이득이 보이지 않음"): **판정은 맞음.** 다만 G1은 방향이 기억 없는 쪽으로 기울었다(위 2).

### 판정 (사전 고정 `forecasting/summarize_p32.py`; R = 12쌍 MSE 비 − 1의 평균, 여유 = B − A, 양수면 A가 낫다)
| id | A | B | R % | A가 낮은 쌍 | 뚜렷한 차이 | 여유 MSE / MAE | energy A/B | A를 B 대신 채택 | B를 A 대신 채택 |
|---|---|---|---|---|---|---|---|---|---|
| F1 | 튜닝한 pop LIF (나), patch 32 | Spikformer(DE), patch 32 | +0.20 | 5/12 | 차이 없음 | −0.0006 / −0.0001 | 1.04 | 미달 | 미달 |
| F2 | Spikformer(DE), patch 32 | Spikformer(DE), patch 8 | −1.22 | 12/12 | 좋음 | +0.0044 / +0.0034 | 0.30 | 통과 | 미달 |
| F3 | pop LIF (나)+aux, patch 32 | 튜닝한 pop LIF (나), patch 32 | +0.00 | 9/12 | 차이 없음 | +0.0000 / −0.0001 | 1.00 | 미달 | 미달 |
| F4 | pop LIF (나)+aux, patch 32 | pop LIF (나)+aux, patch 8 | −0.50 | 9/12 | 차이 없음 | +0.0018 / +0.0017 | 0.31 | 통과 | 미달 |
| G1 | 튜닝한 pop LIF (나), patch 32 | 기억 없는 Neocortex, patch 32 | +0.37 | 3/12 | 차이 없음 | −0.0011 / −0.0006 | 1.00 | 미달 | 미달 |
| G2 | 튜닝한 pop LIF (나), patch 32 | 순서 섞은 Neocortex, patch 32 | +0.04 | 4/12 | 차이 없음 | −0.0001 / +0.0002 | 1.00 | 미달 | 미달 |

- 읽기(사전 규칙): **F1 "같은 patch에서는 앞서지 않는다"**, **G1 기억 "이득이 보이지 않음"**, **G2 순서 "이득이 보이지 않음"**, F3 표시 없음.

### 칸별 test MSE / MAE (seed 3개 평균)
| model | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | 4칸 평균 | energy µJ |
|---|---|---|---|---|---|---|
| 튜닝한 pop LIF (나), patch 32 | 0.2887 / 0.3331 | 0.4167 / 0.4330 | 0.1756 / 0.2526 | 0.4005 / 0.3937 | 0.3204 / 0.3531 | 7.98 |
| Spikformer(DE), patch 32 | 0.2880 / 0.3326 | 0.4150 / 0.4325 | 0.1753 / 0.2532 | 0.4006 / 0.3937 | 0.3197 / 0.3530 | 7.68 |
| pop LIF (나)+aux, patch 32 | 0.2894 / 0.3332 | 0.4169 / 0.4332 | 0.1754 / 0.2527 | 0.3998 / 0.3936 | 0.3204 / 0.3532 | 7.99 |
| 기억 없는 Neocortex, patch 32 | 0.2865 / 0.3315 | 0.4149 / 0.4322 | 0.1751 / 0.2526 | 0.4006 / 0.3936 | 0.3193 / 0.3525 | 7.95 |
| 순서 섞은 Neocortex, patch 32 | 0.2883 / 0.3328 | 0.4173 / 0.4334 | 0.1755 / 0.2533 | 0.4000 / 0.3938 | 0.3203 / 0.3533 | 7.98 |
| pop LIF (나), patch 8 | 0.2912 / 0.3352 | 0.4208 / 0.4371 | 0.1763 / 0.2530 | 0.4037 / 0.3954 | 0.3230 / 0.3552 | 25.90 |
| pop LIF (나)+aux, patch 8 | 0.2881 / 0.3341 | 0.4216 / 0.4372 | 0.1767 / 0.2533 | 0.4022 / 0.3951 | 0.3222 / 0.3549 | 25.95 |
| Spikformer(DE), patch 8 | 0.2903 / 0.3355 | 0.4249 / 0.4403 | 0.1767 / 0.2534 | 0.4048 / 0.3963 | 0.3242 / 0.3564 | 25.82 |
| SpikF (논문) | 0.2900 / 0.3360 | 0.4160 / 0.4360 | 0.1750 / 0.2510 | 0.4050 / 0.3970 | 0.3215 / 0.3550 | — |
| SpikF 재실행 | 0.2905 / 0.3355 | 0.4183 / 0.4358 | 0.1749 / 0.2524 | 0.4053 / 0.3965 | 0.3222 / 0.3551 | 934.59 |
| SpikF-LIF 재실행 | 0.2861 / 0.3311 | 0.4177 / 0.4360 | 0.1728 / 0.2507 | 0.4030 / 0.3956 | 0.3199 / 0.3533 | 785.46 |

### patch 32 model vs SpikF 참조 (여유 = 참조 − model, 채택 기준 0.001)
| model | SpikF (논문) | SpikF 재실행 | SpikF-LIF 재실행 |
|---|---|---|---|
| 튜닝한 pop LIF (나) | +0.0011 / +0.0019 (통과) | +0.0019 / +0.0019 (통과) | −0.0005 / +0.0002 (미달) |
| Spikformer(DE) | +0.0018 / +0.0020 (통과) | +0.0025 / +0.0020 (통과) | +0.0002 / +0.0003 (미달) |
| pop LIF (나)+aux | +0.0011 / +0.0018 (통과) | +0.0019 / +0.0019 (통과) | −0.0005 / +0.0002 (미달) |
| 기억 없는 Neocortex | +0.0022 / +0.0025 (통과) | +0.0030 / +0.0026 (통과) | +0.0006 / +0.0008 (미달) |
| 순서 섞은 Neocortex | +0.0012 / +0.0017 (통과) | +0.0020 / +0.0017 (통과) | −0.0004 / −0.0000 (미달) |

- 다섯 model 모두 사용자 목표(≤ 0.3210 / ≤ 0.3545)를 넘는다.

### 학습 없는 평가 (`classification/order_eval_p32.py`, 반복 5번; r = 바뀐 test MSE / 정상 test MSE − 1)
| model | token | body r % (최소 .. 최대) | r > 0 run | 순서 | neo r % | memoff r % (최소 .. 최대) | r > 0 run | 기억 | all r % |
|---|---|---|---|---|---|---|---|---|---|
| 튜닝한 pop LIF (나), patch 32 | 6 | −0.07 (−1.44 .. +1.50) | 5/12 | 거의 안 기댐 | −0.07 | +0.10 (−1.17 .. +2.17) | 6/12 | 거의 안 기댐 | +22.7 |
| pop LIF (나), patch 8 | 24 | +1.67 (−0.55 .. +4.30) | 11/12 | 기댐 | +1.67 | +2.34 (−0.16 .. +5.22) | 11/12 | 기댐 | +21.4 |
| pop LIF (나)+aux, patch 32 | 6 | −0.35 (−2.25 .. +0.63) | 7/12 | 거의 안 기댐 | −0.35 | −0.31 (−2.33 .. +0.72) | 8/12 | 거의 안 기댐 | +23.1 |
| Spikformer(DE), patch 32 | 6 | +0.00 (점검: 0) | 0/12 | — | — | — | — | — | +23.0 |
| 기억 없는 Neocortex, patch 32 | 6 | +0.00 (점검: 0) | 0/12 | — | — | — | — | — | +23.1 |

- body r %, 칸별(seed 42 / 7 / 2026):

| model | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 |
|---|---|---|---|---|
| 튜닝한, patch 32 | −1.27 (−0.97 / −1.44 / −1.39) | −0.27 (−0.15 / −0.34 / −0.33) | +1.08 (+1.50 / +0.73 / +1.01) | +0.18 (−0.01 / +0.40 / +0.16) |
| patch 8 | +0.64 (−0.55 / +2.25 / +0.23) | +1.65 (+0.69 / +2.99 / +1.26) | +3.53 (+3.68 / +2.62 / +4.30) | +0.87 (+0.66 / +1.68 / +0.26) |
| aux32 | −1.76 (−2.25 / −1.60 / −1.42) | −0.19 (+0.01 / −0.48 / −0.09) | +0.47 (+0.38 / +0.39 / +0.63) | +0.09 (+0.11 / +0.07 / +0.08) |

- memoff r %, 칸별(seed 42 / 7 / 2026):

| model | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 |
|---|---|---|---|---|
| 튜닝한, patch 32 | −1.10 (−1.10 / −1.04 / −1.17) | −0.26 (−0.00 / −0.29 / −0.48) | +1.50 (+2.17 / +0.95 / +1.38) | +0.26 (+0.04 / +0.49 / +0.24) |
| patch 8 | +1.92 (−0.16 / +5.22 / +0.69) | +2.09 (+0.84 / +3.87 / +1.56) | +4.33 (+4.37 / +3.44 / +5.17) | +1.04 (+0.76 / +1.75 / +0.60) |
| aux32 | −1.83 (−2.33 / −1.77 / −1.39) | −0.13 (+0.02 / −0.56 / +0.16) | +0.56 (+0.47 / +0.49 / +0.72) | +0.14 (+0.18 / +0.11 / +0.15) |

- 점검: 4 shard 모두 "all checks passed"(정상 순서의 test 재현, pe 0, token 수 6 / 24, sf32·nml32의 body = 정상, pop LIF model의 body = neo, 변형 뒤 정상 값 복귀, 모든 값 유한). 다섯 model 모두 all(head도 엉뚱한 자리를 읽음)은 +21 ~ +23 %다. ETT의 순서 정보는 여전히 flat head가 token 자리를 읽어서 얻는다(11-20 결론과 같음).

### 해석 (사후, 판정에 쓰지 않음)
- 튜닝으로 patch 32(token 6개)를 고르면서, ETT에서 Neocortex의 token 축 역할(순서·기억)이 사실상 꺼졌다. 기억 없는 Neocortex가 같거나 조금 낫다.
- token 24개(patch 8)에서는 Neocortex가 순서·기억을 쓴다. 그러나 그 model은 정확도가 낮다(0.3230 vs 0.3204). patch 8에서 기억 없는 Neocortex로 다시 학습하는 비교는 이 batch에 없으므로, token 24개에서 기억이 이득을 주는지는 모른다.
- Neocortex T = N contribution을 ETT로 보이려면, token 수가 많으면서 정확도도 유지되는 설정이 있어야 한다. 사용자가 요청한 patch 길이 × stride 격자(token 3–46개)가 그 자료가 된다. 단, 그 격자는 pop LIF (나)만 돌리고 기억 없는 대조는 없다.
- 기준 model은 11-29 사용자 규칙대로 튜닝한 pop LIF (나)로 둔다. 이 결과로 자동으로 바꾸지 않는다. 바꿀지는 사용자 결정이다.

### 실행
- 환경: `/home/yschoi/.conda/envs/snn_recall/bin/python`, GPU 0–3에 GPU당 2 slot(8 slot), 다른 대화의 작업과 함께 돌았다.
- 명령(NSMT/에서): `tmux new-session -d -s flif_p32 "bash nsmt_flif_v1/forecasting/scripts/p32_driver.sh 0,1,2,3,0,1,2,3"`
  - pool 12:16:43 시작 → 14:09:19 RESULT 48 / 48, SKIP 0 → 평가 4 shard(`order_eval_p32.py --shard g/4`) → `--summarize` → `summarize_p32.py` → 14:27:31 ALL DONE.
- code 버전: 새 run 모두 sha `146d0a22d`. 비교 기준 run: 튜닝한 model `8f5e555be`(memdtune), patch 8 pop LIF `ebcf18399`(rd), Spikformer(DE) patch 8 `546d16ba5`(r1).
- seed 42 / 7 / 2026. 설정: patch 32, 나머지는 데이터셋 기본값(ETTh2: emb 64, heads 8, MLP 0.5, Neocortex 층 1; ETTm2: emb 64, heads 16, MLP 1, Neocortex 층 2), lr 0.0005, PE 0, WDX 1, VPE 4, patience 10, best validation weight로 test.
- run 시간(s, 최소–최대): Spikformer(DE) ETTh2 508–725 / ETTm2 1111–1414, aux32 452–650 / 1489–2020, nml32 466–689 / 1103–1721, nshuf32 498–626 / 1656–2321. 평가는 model당 12–216 s.
- 가장 좋은 epoch은 0–8이다(`summary.md`의 목록).

### 산출물
- Git: `forecasting/results/flif-v1-ett-p32/{raw.txt, summary.md, decision.json}`, `forecasting/results/flif-v1-ett-p32-order/shard{0..3}of4.jsonl`, `forecasting/results/flif-v1-ett-p32-order.{json,md}`, run 48개의 text 산출물(`logargs.txt`, `log/{best_epoch.txt, best_log_0.csv, final+result.csv, model+info+per+layer.txt, neuron_energy.csv, val_inner.csv}`, `log/last/{final+result.csv, model+info+per+layer.txt, neuron_energy.csv}`) under `forecasting/log/flif-v1-ett-p32/`.
- local만: checkpoint(`model_state/`), TensorBoard event(`log/train_0`, `log/val_0`), stdout, pool 로그 `forecasting/results/flif-v1-ett-p32-pool.log`, 평가 shard 로그 `forecasting/results/flif-v1-ett-p32-order-shard*.log`.

### 관행 조사 (요청 3, 학습과 별개)
- 보고서 `NSMT/reports/ETT patch 길이 관행 조사.md`, 조사 기록 `NSMT/research_notes/ETT patch 길이 관행 조사/{dnn_patch_settings.md, snn_patch_settings.md, token_count_evidence.md}`.
- 요점:
  - 입력 96에서 DNN patch model의 관행은 patch 16 / stride 8, token 12개다(TSLib PatchTST는 code에 고정, CARD / xPatch 공식 script도 같음). 입력 96에 32 / 16을 쓴 공식 script는 찾지 못했다.
  - token 6개 자체는 선례가 있다: TimeXer(같은 두 데이터셋, 입력 96, patch 16 / 16), SegRNN(segment 4 / 2), Pathformer(후보에 32 포함).
  - SpikF 공개 code는 입력 96을 길이 2짜리 patch 48개로 자른다(논문 Table 7의 "d_patch 32"는 embedding 폭).
  - patch ≥ 24 또는 token ≤ 8을 쓴 SNN forecaster는 찾지 못했다. 입력 96의 ETTh2 / ETTm2에서 patch 길이를 바꿔 본 발표 연구도 없다.
  - 권고: 논문에 "PatchTST를 따랐다"나 "SpikF와 같다"고 쓰지 않는다. "validation으로 고른 hyperparameter, token 수는 TimeXer와 같다"로 쓰고, energy 관점을 함께 든다.
- 이 보고서는 다른 agent가 문헌·code를 읽어 쓴 것이다. 표의 token 수 가운데 출처가 직접 적지 않은 값은 그 code의 식으로 계산했다.

### 한계
- seed 3개다. Spikformer(DE)와 (나)+aux는 patch만 바꿨고 다른 축은 튜닝하지 않았다(튜닝한 model은 120 run 튜닝에서 patch 32를 골랐다).
- ETT의 flat head가 token 자리를 읽으므로 순서 정보가 head로 들어온다. 이 batch로는 "Neocortex가 순서로 점수를 낸다"를 보이기 어렵다. 더 직접적인 시험(token 평균 head)은 하지 않았다.
- 학습 없는 평가의 "기댄다"는 이득이 아니다.

### commit / tag
- 이 항목, 위 Git 산출물, 관행 조사 보고서와 조사 기록을 결과 commit 하나로 묶는다. tag `exp/nsmt-flif-neo-20261129-p32`(완료된 학습 run의 결과)를 단다. branch와 tag만 push한다.
