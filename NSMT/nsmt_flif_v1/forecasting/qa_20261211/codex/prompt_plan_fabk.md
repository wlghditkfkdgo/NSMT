# 감사 요청 (read-only): 실험 4종 + test-time 분석 1종의 구현 계획안 검사

너는 이 저장소의 감사 에이전트다. **읽기만 한다.** 파일을 만들거나 고치지 않는다. `NSMT/docs/ASSESMENT.md`에 아무것도 덧붙이지 않는다. 결과는 마지막 답(markdown, 한국어 + 영어 paper 용어)으로만 낸다. 기록 속 약어(F/M/U/D, N-code)를 쓰지 말고 풀어 쓴다.

code: `NSMT/nsmt_flif_v1/classification/` — model.py(`myModel.__init__`, `forward`, `neo_forward`, `_training`, `hippo_blocks`, `TemporalBlock.forward`, `NeoLayer.forward_ms`, `Block.forward`의 xattn 경로), layers.py(`SSA.forward`의 `q_direct` / `q_once`, `NeoNeuron`, `build_neo_neuron`), neurons.py(`LIFNeuron.forward`, `FLIFNeuron.integrate`, `PopulationFLIF`), train.py(`train_one_epoch`), train_forecast.py(`train_epoch`, `split_args`), forecast_wrap.py(`Forecaster.step_features`, `aux_rec_loss`), utils.py(`make_adamw`), config.py. runner: `classification/scripts/run_mitbih4.sh`, `forecasting/scripts/run_ett_dual.sh`. 기록 `docs/MODI_PROJECT_LOG.md`.

## 공통
- branch `exp/nsmt-flif-neo` HEAD 2c151cfa2. 구현은 main checkout에서, 사전 등록 commit 뒤 새 worktree에서 pool 실행. 기본값(새 flag 끔)에서 기존 경로는 bit 단위로 같아야 한다.
- 기준 model = `rd_pop_lif_memd` (pop LIF Neocortex, membrane shortcut, reset 전 membrane query).
- 비교 대상은 새로 돌리지 않고 저장 결과를 쓴다:
  - MIT-BIH: `classification/results/flif-v1-mitbih-rd` 의 `rd_pop_lif_memd` seed 42 / 7 / 2026 (patch 32 / stride 16, 11 token, lr 0.01, 30 epoch, head 정규화 없음). Neocortex 제거 model은 `flif-v1-mitbih-r1` 의 `spkall_lif`.
  - ETT: `forecasting/results/flif-v1-ett-hdrop0.1` (입력 96, H720, ETTh1 / ETTh2 / ETTm1 / ETTm2 × 3 seed, HWD 10, DROP 0.1, PE 0, VPE 4, WDX 1, sha 1bc86ed99). Neocortex 제거 model은 `flif-v1-ett-hd01-wo96`.
- 재현 점검(학습 1단계): 고친 code로 기준 model MIT-BIH seed 42와 ETTh1 H720 seed 42를 다시 학습해 저장 행과 time_s / sha / dir 외 모든 열이 같아야 한다. 다르면 멈춘다.
- 판정(두 판정을 항상 함께):
  - MIT-BIH(seed 3쌍): 뚜렷한 차이 = macro-F1 평균 차이 ±0.5 %p 이상 & 3쌍 중 2쌍 이상 같은 방향. 채택 = +0.1 %p 이상 & energy(syops) 1.5배 이하.
  - ETT(4 dataset × H720 × 3 seed = 12쌍): R = 쌍별 (MSE_new / MSE_기준 − 1) 평균; R ≤ −1 % & 8/12 이상 낮음 = 좋음, R ≥ +1 % & 8/12 이상 높음 = 나쁨, 그 밖 = 뚜렷하지 않음. 채택 = 4 dataset 평균 MSE, MAE 모두 0.001 이상 낮음 & energy 1.5배 이하.
- fail-closed: 빠진 행, 중복, NaN, SKIP, sha 둘 이상, 예상 밖 조건, 재현 불일치면 판정하지 않는다.
- run 수: 각 실험 15 run(MIT-BIH 3 + ETT 12) × 4 = 60 + 재현 2 = 62.

## 실험 1 — 첫 token으로 branch 미리 채우기 (`_fill`)
- 사용자 요청: "첫 token으로 branch를 미리 채우는 실험. MIT-BIH와 ETT(입력 96, 예측 길이 720)."
- 정의: Neocortex의 모든 pop LIF neuron(embedding neuron `encoding_neo.emb_lif`, `time_block.Mem[0]`, `Mem[1]`)의 branch 초기값을 **그 neuron 자신의 token 0 입력 전류**로 둔다: u_{−1,k} = I_0 (모든 branch k). soma는 0. 그러면 t = 0에서 F = 0이라 u_0 = I_0 ("첫 token이 오래 이어져 온 정상 상태"). hippocampus neuron은 건드리지 않는다.
- 구현:
  - config `--neo_init {zero, first}` (기본 zero).
  - model: 생성 뒤 Neocortex 안의 `LIFNeuron` 계열 인스턴스에 `init_first = True`. 허용 조건: `--neo_res ms`, readout memd, neuron이 pop_lif(PopulationFLIF, method pred); `gl`, memoryless, shuffle, bidir, nqu, band와는 거절.
  - neurons.py `LIFNeuron.forward`: `u = x.new_zeros(B, D, K)` 대신 init_first면 `x[0].unsqueeze(-1).expand(B, D, K).clone()`(x 4차원이면 `x[0].clone()`). `FLIFNeuron.integrate`(pred)는 v_0 = 0을 가정해 nxt = b0 F_t + Σ b F_past 이므로, init_first면 `nxt = nxt + v0`(forward 시작에서 저장한 초기 u)를 더한다. alpha 1에서 이것이 Euler u_{t+1} = u_t + (I_t − u_t)/τ (u_{−1} = I_0)와 같음을 점검으로 확인한다. `_integrate_gl`은 init_first면 오류.
  - runner: 두 runner의 rd_* suffix에 `_fill` → `--neo_init first`, `rd_pop_lif_memd_fill`만 허용.
- 실행: MIT-BIH `COND=rd_pop_lif_memd_fill` seed 3개(기본 설정), ETT 4 dataset × PL 720 × seed 3개(HWD=10 DROP=0.1).
- 점검: (1) 기본값에서 neuron 출력이 고치기 전과 bit 단위 같음, (2) 일정한 입력에서 init_first branch가 모든 t에서 I로 유지, (3) pred + v0 = 손으로 짠 Euler loop(초기 I_0)와 같음(float64, 1e-12), (4) hippocampus neuron은 init_first가 아님, (5) runner 명령줄 비교(가짜 python).
- 사전 예상: MIT-BIH, ETT 모두 뚜렷하지 않음. 채우기는 "차오르는 시계"를 없애므로 MIT-BIH에서 약간 하락 가능.

## 실험 2 — 짧은 시간 상수 (`PT`)
- 사용자 질문 2의 {0.5, 1, 2, 4}: Euler에서 τ ≤ 1은 불가하므로 같은 per-step 감쇠 e^{−1/τ}를 주는 τ_eff = 1/(1 − e^{−1/τ}) = 1.1565, 1.582, 2.5415, 4.5208.
- 구현: ETT runner는 이미 env `PT`(`--pop_taus`)가 있다. MIT-BIH runner에 같은 규칙(값 검사, tag / 폴더 `_pt…`, RESULT `pt=`)으로 `PT`를 더한다. `--pop_taus`가 Neocortex의 세 pop neuron 모두에 쓰이는지 점검.
- 실행: `COND=rd_pop_lif_memd PT=1.1565,1.582,2.5415,4.5208` MIT-BIH 3 + ETT 12.
- 사전 예상: 둘 다 뚜렷하지 않음.

## 실험 3 — 아이디어 A: Neo가 Hippo에 귀속 (`_hq`)
- 사용자 원문 요지: Neo의 입력을 Hippo embedding layer의 출력으로 바꾼다 → Hippo block 입력(key, value layer 입력)과 같은 것이 Neo에 들어간다. Neo의 embedding layer를 뺀 나머지 구조·연산, membrane 출력이 query가 되는 것은 같다. Hippo block이 2개면 Neo도 두 번 연산된다.
- 정의(내 해석): hippocampus embedding의 출력 spike s_h [T_h, B, N, D]와 그 neuron 입력 전류 pre_h [T_h, B, N, D](반복 입력이라 T_h마다 같음)를, 원래 Neocortex embedding이 주던 (spike, 입력 전류 u0) 자리에 넣는다. T_h 축은 batch처럼 다룬다: Neo는 hippo step k마다 따로 token 축으로 돌고, 마지막 층 reset 전 membrane이 step k의 query가 된다(query [T_h, B, N, D], 지금은 T_h번 복사된 [N, B, 1, D]). 우리 설정은 hippo block이 1개라 Neo는 한 번 돈다. block 2개 버전은 만들지 않는다(설정 밖).
- 구현:
  - config `--neo_from_hippo 1`. 생성은 평소대로 한 뒤 마지막에 `del self.encoding_neo`(다른 parameter의 초기값 난수 순서 유지, Neo embedding의 parameter·연산 제거).
  - forward(`myModel.forward`, `Forecaster.step_features` 둘 다): `xh, pre = self.encoding(patched, return_pre=True)`; `s = xh.permute(2,0,1,3).reshape(N, T_h*B, 1, D)`, `u0 = pre`도 같은 꼴; `m = self.time_block(s, org_seq, u0=u0, readout='memd')` → `[N, T_h*B, 1, D]` → `x_neo = m.reshape(N, T_h, B, D).permute(0,2,1,3)` = `[N, B, T_h, D]`(stream k = hippo step k; `Block.forward`의 기존 "K streams = T_h" 경로).
  - layers.py SSA: 지금 `q_direct`는 `kv[0]`만 쓴다 → 새 flag `q_per_step`이면 `q = q_bn(kv 전체)`. `q_once`는 끈다.
  - MIT-BIH `_training`: alpha 0이 강제(aux 없음); `weak_decoder` 호출을 건너뛰고 rec_x = org_x.
  - 허용 조건: xattn query, q_direct(memd), neo_res ms, res_mode iand, hippo block 1개, neo_current 0, 다른 Neocortex 대조 flag 없음.
  - energy: syops hook이 Neo Linear를 T_h배 batch로 센다(자동). Neo embedding은 없어져 세지 않는다.
- 실행: MIT-BIH 3 + ETT 12 (`rd_pop_lif_memd_hq`).
- 점검: query shape, step별 query가 서로 다름(hippo spike가 T_h마다 다르므로), Neo embedding parameter 0, 다른 parameter 초기값이 기준 model과 같음(같은 seed), gradient가 hippo embedding까지 감.
- 사전 예상: ETT 뚜렷하지 않음, MIT-BIH 뚜렷하지 않음 또는 하락(Neo 입력이 token 축 기억 없는 hippo embedding spike가 됨), energy 증가(Neo ×4).

## 실험 4 — 아이디어 B: Neo spike로 hippo 출력 재구성 (`_kd`)
- 사용자 원문 요지: 지금 Neo spike는 쓰이지 않는다. 아주 작고 정규화가 강한 decoder가 Neo spike로 Hippo path 출력(head 입력 직전 [T, B, N, D])을 재구성하는 L2/L1 loss. target은 detach하고 T 축 평균 → [N, B, 1, D]. 이 손실은 Neo만 학습시킨다. 사용자는 이름을 "KL distillation"이라 했지만 서술은 feature regression이다 → MSE(L2)로 구현하고 이름 차이를 보고에 밝힌다.
- 정의: decoder 입력 = Neocortex 마지막 층(Mem.1) spike [N, B, 1, D](memd에서는 계산되지만 버려짐). target = hippocampus 마지막 block 출력의 T_h 평균, detach (MIT-BIH `_training`의 `x_data`가 이미 이것; ETT는 `step_features` 출력의 T_h 평균).
- decoder: Dropout(0.1) → Linear(D, D/8, no bias) → Linear(D/8, D, no bias); 별도 optimizer group, weight decay 1.0, 같은 lr / schedule. test 때 쓰지 않음(energy 불변).
- loss: total = task + λ · MSE(dec(spike), target). target detach, decoder 입력은 Neo 자신의 spike → kd gradient는 decoder와 Neo(Neo embedding 포함)에만 간다. task loss의 비중은 그대로(기존 aux의 (1 − r) 곱과 다름).
- λ 규칙(사전 등록): seed 42 smoke에서 학습 첫 batch(초기 weight)의 task loss / kd loss 비를 재서 λ = 0.1 × 그 비, 유효숫자 1자리. MIT-BIH 하나, ETT dataset마다 하나.
- 구현: TemporalBlock memd 경로에서 flag가 있으면 마지막 층 spike를 `_last_spk`로 보관; MIT-BIH `_training`에서 kd loss 계산 → train.py `train_one_epoch`에서 `loss = loss + λ·kd`(λ > 0일 때만); ETT `Forecaster.aux_kd_loss()` + train_forecast `--neo_kd_w`(aux_alpha / past_aux_w와 함께 못 씀); `make_adamw`에 decoder group.
- 점검: kd만 backward 했을 때 hippocampus / head / q_bn parameter의 grad가 None 또는 0, Neo + decoder는 0 아님; 기본값 bit 동일; test 출력에 decoder 무관.
- 실행: MIT-BIH 3 + ETT 12 (`rd_pop_lif_memd_kd`).
- 사전 예상: 둘 다 뚜렷하지 않음.

## 분석 5 — 과거 내용 vs 위치 신호 (test-time, 학습 없음)
- 질문: 학습된 model이 Neocortex 기억에서 쓰는 것이 "그 sample의 과거 내용"인가, "몇 번째 token인가"(0 시작 state가 차오르는 모양) 같은 위치 신호인가.
- 대상: 기준 model MIT-BIH 3 run, ETT 12 run(위 저장 suite), 실험 1의 채우기 model 15 run.
- 변형(모두 같은 weight, test set 전체):
  1. base: 그대로.
  2. memoff: token마다 따로 1 step(기억 끔; 기존 test-time memoff와 같은 정의).
  3. swap: token t의 query를 [다른 sample(donor)의 token 0..t−1, 자기 token t]로 계산한다(t마다 Neo를 따로 돌려 마지막 출력). 위치(경과 step 수)와 전형적 누적 크기는 그대로, 과거 내용만 남의 것. donor는 test set 전체에서 무작위(MIT-BIH는 class 무관; ETT는 같은 channel, 입력 window가 겹치지 않게 |i − j| ≥ 96). donor 추첨 3번 평균.
  4. posrestore: memoff query + (μ_t^base − μ_t^memoff). μ_t = token 위치 t의 query 평균, train set 표본(8192)에서 계산. 과거 내용 없이 평균 위치 차이만 되돌린다.
- 보고: base / swap / memoff / posrestore의 지표; 내용 효과 C = swap − base; 위치 몫 P = (memoff − posrestore) / (memoff − base); 위치 해독도 = query에서 token 번호를 맞히는 선형 분류 정확도(train 표본으로 맞추고 test 표본에서 잼, 우연 수준 1/N), base / memoff / 채우기 model.
- 판정(사전 등록):
  - 과거 내용을 씀: MIT-BIH swap이 base보다 0.5 %p 이상 낮고 3 seed 중 2개 이상; ETT swap MSE 평균 +1 % 이상 & 12 중 8 이상 증가.
  - 위치 신호가 큰 몫: P 평균 ≥ 0.5 & 개별 2/3(MIT-BIH) / 8/12(ETT) 이상 ≥ 0.5.
- 가설별 기대효과: (가) 내용 가설이면 swap ≈ memoff ≪ base, posrestore 회복 작음. (나) 위치 가설이면 swap ≈ base, posrestore가 memoff 하락 대부분 회복. (다) 섞임이면 중간. 채우기 model에서는 위치 해독도와 P가 기준 model보다 작아야 위치 가설과 맞는다.
- 내 예측: MIT-BIH swap 하락 큼(≥ 5 %p, 단 memoff 41 %p보다 작음), P < 0.5; ETTh1 swap ≈ base, P ≥ 0.5; ETTm1 swap 증가 > 1 %.
- 점검: donor = 자기 자신이면 swap = base(정확히); base가 저장 test 지표와 같음(MIT-BIH f1 1e-6, ETT mse 1e-6); memoff가 기존 값과 같음.

## 검사 요청
1. 각 정의가 사용자 원문에 충실한가(특히 아이디어 A의 T_h 처리와 u0 선택, 아이디어 B의 decoder 입력이 Mem.1 spike인 것, "Neo만 학습").
2. 구현 계획의 버그 위험: 기본 경로 bit 동일성, RNG 순서, BN 통계(Neo를 T_h배 batch로 돌릴 때), syops 계산, `q_once` / `q_direct`, checkpoint 로드(`del encoding_neo`), Forecaster 경로 누락, `_training`의 weak_decoder, val 손실 / checkpoint 선택에 kd가 섞이는지.
3. 실험 1 fill의 pred + v0 수식이 f-LIF(alpha 1)에서 정확한가; alpha < 1이었다면 어떻게 달라야 하나(참고용).
4. 분석 5의 설계: swap이 "위치는 그대로, 내용만 바꿈"을 실제로 만족하는가(donor의 token 0..t−1이 가진 위치는 같음), posrestore가 공정한가, 놓친 혼동 요인, 판정 규칙의 문턱이 타당한가.
5. 판정 규칙, 사전 예상, 비교 대상(저장 suite)의 공정성: 저장 suite는 다른 sha에서 돌았으므로 재현 점검 2개로 충분한가.
6. 우선순위가 높은 수정 사항을 "반드시 고칠 것 / 권장 / 선택"으로 나눠 달라.
