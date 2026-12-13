# 공통 배경 (세 감사 요청에 같은 내용)

너는 이 저장소의 감사 에이전트다. **읽기만 한다.** 파일을 만들거나 고치지 않는다. `NSMT/docs/ASSESMENT.md`에 아무것도 덧붙이지 않는다. 결과는 마지막 답(markdown, 한국어 + 영어 paper 용어)으로만 낸다. 기록 속 약어(F/M/U/D, N-code, C3, u0, q_bn 같은 내부 표기)를 답에 쓰지 말고 풀어 쓴다(예: "기억 없는 대조", "Neocortex 층을 뺀 model(query = embedding 입력 전류를 BatchNorm만 거친 값)"). 내 초안을 그대로 승인하지 말고 독립적으로 판단한다. 지난 감사에서도 내 초안을 여러 번 고쳤다.

- 저장소 root: 이 checkout. branch `exp/nsmt-flif-neo`, HEAD 3f5d6ffe4 (tag `exp/nsmt-flif-neo-20261212-fabk`). 기록: `docs/MODI_PROJECT_LOG.md` (최신 항목 2026-12-12 01:24 결과, 2026-12-11 21:31 사전 등록). 논문 초안: `NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md` v0.3.18 (수치 등록부 6절).
- code: `NSMT/nsmt_flif_v1/classification/` — `model.py` (`myModel.__init__` 690–1170행 근처, `forward`, `neo_forward`, `_training`, `TemporalBlock.forward`, `NeoLayer.forward_ms`, `Block.forward`의 xattn 경로), `layers.py` (`SSA_rel_scl.forward`의 `q_direct` / `q_per_step` / relative bias `pe`, `NeoNeuron.forward`의 `_want_mem`), `neurons.py` (`LIFNeuron.forward` 389행 근처: `analog='pre'`는 soma reset 전 membrane, `analog='analog'`는 reset 후, `Soma.forward` 123행: subtractive reset `charge - theta * s.detach()`, `PopulationFLIF`, `enable_learnable_tau`), `cvp_eval.py` (지난 '과거 내용 vs 위치 신호' 평가), `cvp_posdecomp.py`, `probe_mb.py` / `probe_ab.py` (recall probe, 학습 안 한 weight 대조), `train.py`, `train_forecast.py`, `forecast_wrap.py`, `utils.py` (`make_adamw`), `config.py`. runner: `classification/scripts/run_mitbih4.sh`, `forecasting/scripts/run_ett_dual.sh`. 지난 pool driver: `forecasting/scripts/fabk_driver.sh`.
- 기준 model = pop LIF (나) `rd_pop_lif_memd`: hippocampus(spiking attention, T_h = 4 반복, IAND, block 1개) + Neocortex(token 축 T = N, membrane shortcut: u = BN0(W_emb p_t) → u += BN(W s), population LIF neuron = reset 없는 branch 4개 τ 4 / 8 / 16 / 32 + reset 있는 soma τ 2(subtractive reset), 마지막 층 soma의 reset 전 membrane을 BatchNorm만 거쳐 hippocampus attention의 query로; q_linear / query LIF 없음). positional encoding 없음(`--ssa_pe 0`).
- 과제와 저장된 기준 run:
  - MIT-BIH: patch 32 / stride 16 (token 11), emb 384, lr 0.01, cosine 30 epoch, 별도 validation 없음(마지막 epoch test), seed 42 / 7 / 2026. 기준 macro-F1 91.713 (`classification/results/flif-v1-mitbih-rd`). 기억 없는 대조 91.36, 순서 섞은 대조 91.04 (`flif-v1-mitbih-ctl`), Neocortex 층을 뺀 model 91.04 (`flif-v1-mitbih-nqu`), Spikformer(DE) 91.20 (`flif-v1-mitbih-r1` `spkall_lif`).
  - ETT: 입력 96, patch 8 / stride 4 (token 24), 예측 길이 720, head weight decay 10 + head dropout 0.1 (recipe), ETTh1 / ETTh2 / ETTm1 / ETTm2 × seed 3 (`forecasting/results/flif-v1-ett-hdrop0.1`). 기억 없는 대조(`flif-v1-ett-ordctl` ETTh1 / ETTm1 + `flif-v1-ett-nml96b` ETTh2 / ETTm2), 순서 섞은 대조(`flif-v1-ett-ordctl`, ETTh1 / ETTm1만), Neocortex 층을 뺀 model(`flif-v1-ett-nqu96`), Spikformer(DE)(`flif-v1-ett-hd01-wo96`), 아이디어 B(`flif-v1-ett-kd`, `classification/results/flif-v1-mitbih-kd`).
- 판정 규칙(사전 고정, 두 판정을 항상 함께):
  - MIT-BIH(seed 3쌍): 뚜렷한 차이 = macro-F1 평균 차이 ±0.5 %p 이상 & 2쌍 이상 같은 방향. 채택 = +0.1 %p 이상 & energy(syops) 1.5배 이하.
  - ETT(4 dataset × 3 seed = 12쌍): R = 쌍별 (MSE_새 / MSE_기준 − 1) 평균; R ≤ −1 % & 8쌍 이상 낮음 = better, R ≥ +1 % & 8쌍 이상 높음 = worse, 그 밖 = 뚜렷한 차이 없음. 채택 = 4 dataset 평균 MSE, MAE 모두 0.001 이상 낮음 & energy 1.5배 이하.
  - fail-closed: 빠진 행, 중복, NaN, SKIP, sha 둘 이상, 예상 밖 조건, 재현 불일치면 판정하지 않는다.
- 최근 결과(2026-12-12 01:24, 사전 등록): 첫 token으로 branch 채우기(fill), 짧은 τ(연속 0.5 / 1 / 2 / 4의 Euler 값), 아이디어 A, 아이디어 B(마지막 Neocortex 층 spike → 작은 decoder → hippocampus 출력 T 평균(detach) MSE 보조 loss) 모두 채택 안 됨. 아이디어 A는 ETT worse. test 때 과거 바꾸기(같은 위치, 다른 sample의 과거) 하락: MIT-BIH 26.95 %p(기억 끄기 41.34), ETT 2.59 %(12 / 12); 평균 위치 profile 되돌리기 회복의 76 %는 위치와 무관한 평균 수준(사후). fill model은 위치 해독이 0.727 → 0.505로 줄고 위치별 평균의 분산 몫 0.076 → 0.015.
- 사용자 규칙: 사용자에게 보이는 글은 한국어, paper 용어와 표기는 영어. 내부 약어 금지. 나쁜 결과와 실수를 먼저. 수치는 log에 있는 것만.
- 자원: GPU A6000 4장(현재 비어 있음), 2 run / GPU 가능(긴 token run은 memory 측정 뒤 결정). MIT-BIH run 약 18분(token 11), patch 8 / stride 4(token 46) run 약 70분. ETT run 8–30분.
# 구현 감사 요청 (D): qa13 학습 batch의 code, runner, driver, 점검, 판정 code

너는 이 저장소의 감사 에이전트다. **읽기만 한다.** 파일을 만들거나 고치지 않는다. `NSMT/docs/ASSESMENT.md`에 아무것도 덧붙이지 않는다. 결과는 마지막 답(markdown, 한국어 + 영어 paper 용어)으로만 낸다. 내부 약어는 풀어 쓴다. 내 설명을 그대로 믿지 말고 code를 직접 읽어 판단한다. 지난 구현 감사(fabk)에서도 driver가 늘 STOP하는 P1 결함과 fail-closed 빈틈 5개를 찾아냈다.

## 위치 (첫 실행은 /dev/shm을 읽지 못해 감사가 되지 않았다; 아래 경로는 읽을 수 있다)
- 기준 code: 이 checkout(`-C`로 준 원본 저장소), HEAD 3f5d6ffe4 = 원격 `exp/nsmt-flif-neo`. 감사 대상 변경은 여기에 없다(별도 worktree에서 개발).
- **감사 대상:** `/home/yschoi/codex_audit_qa13_20261213/`
  - `qa13_code.diff`: 3f5d6ffe4 대비 tracked 파일 8개의 diff.
  - `tree/NSMT/...`: 고친 파일 8개와 새 파일 6개의 현재 사본(저장소와 같은 상대 경로). 비교는 예를 들어 `git diff --no-index NSMT/nsmt_flif_v1/classification/model.py /home/yschoi/codex_audit_qa13_20261213/tree/NSMT/nsmt_flif_v1/classification/model.py`.
  - `design/`: 설계 감사(이번 요청의 앞 단계) 결과 `out_A.md`(항목 1 / 3 / 5), `out_B.md`(항목 2 / 4), `out_C.md`(항목 6 / 7 / 실행 계획), 그 prompt들, 공통 배경 `common.md`, runner 원본 사본 `run_mitbih4.orig.sh`, `run_ett_dual.orig.sh`(= 3f5d6ffe4의 runner).
  - 사본의 import 경로는 저장소 안 위치를 기준으로 읽으면 된다(사본 폴더에서 실행하지는 말 것).
- 지난 pool의 같은 꼴 파일(비교용, 저장소 안): `NSMT/nsmt_flif_v1/forecasting/scripts/fabk_driver.sh`, `forecasting/summarize_fabk.py`, `forecasting/test_summarize_fabk.py`, `classification/check_fabk.py`, `forecasting/scripts/check_fabk_cmd.sh`.

## 바뀐 것 (내 설명; code로 확인할 것)
1. **항목 1** `--neo_tau_eps layer|unit` (`neurons.py` `enable_tau_eps`, `current_tau`; `layers.py` `build_neo_neuron(tau_eps)`; `utils.py` no-decay): Neocortex population neuron의 branch τ = 고정 τ_k + tanh(ε), ε는 neuron module(층)마다 branch 4개(`layer`), 0에서 시작, weight decay 없음, soma τ 2는 고정. learnable τ(ρ)와 함께 쓰거나 고정 τ < 2이면 거절. 주 조건: `--pop_taus 2,4,8,16` 고정(tauh)과 그 위의 `layer` ε(teps).
2. **항목 3** `--neo_readout memr|spkd` (`layers.py` `_want_mem_mode`, `model.py`): query 경로는 그대로 BatchNorm만(`q_direct`), 읽는 값만 reset 후 membrane(memr) 또는 spike(spkd)로. 기준은 reset 전 membrane(memd). MIT-BIH만.
3. **항목 5** 기존 `--ssa_pe 1`(relative position bias)을 PE=1 runner 경로로: full / Neocortex 뺀 model(nqu) / 기억 없는 대조(nml) / Spikformer(DE).
4. **항목 6** MIT-BIH: `PATCH`/`STRIDE`, `--attn_scale_mult` (attention scale × 11/46 = 0.2391304), `--token_lpad 24` (patch 32 / stride 4 + 왼쪽 24 padding으로 patch 8 / stride 4와 같은 46개 끝점에 32 sample 문맥), `EPOCHS=90` + `WU=6`, `VAL=1`(training file의 fold 0 = validation, RESULT에 val_f1).
5. **항목 7** 아이디어 B(kd) ablation: `rd_pop_lif_memd_kd_{nml,nshuf,ntrep}` + `rd_pop_lif_memd_ntrep`. `--neo_trep 4` = token마다 따로(상태 0에서) 그 입력을 4번 반복, 마지막 반복의 reset 전 membrane이 query(q_direct). kd decoder에 들어가는 마지막 층 spike를 원래 token 위치로 되돌림(nml / nshuf / ntrep).
6. runner `run_mitbih4.sh`, `run_ett_dual.sh`: 새 조건 접미사 `_tepsl` / `_tepsu` / `_ntrep` / `_kd_nml` / `_kd_nshuf` / `_kd_ntrep`, 새 조건 `rd_pop_lif_memr` / `rd_pop_lif_spkd`(MIT-BIH), 새 env `ASM`, `LPAD`(MIT-BIH; `EPOCHS`가 30이 아니면 이름에 `_e<EPOCHS>`). 기존 env(`PT`, `KDW`, `PATCH`, `STRIDE`, `WU`, `VAL`, `PE`, `WDX`, `HWD`, `DROP`)는 그대로 쓴다. 값을 주지 않으면 그대로. 원본 사본: `/home/yschoi/codex_audit_qa13_20261213/design/run_mitbih4.orig.sh`, `.../design/run_ett_dual.orig.sh`.
7. `forecasting/scripts/qa13_driver.sh`: 1단계 재현 gate 2개(ETTh1 H720 seed 42 base, MIT-BIH seed 42 base, 저장 run과 같은 값이어야 함) → `summarize_qa13.py --gate-only` → 2단계 189 run(ETT: tauh 12, teps 12, pe1 36, pe1sf 12, kdabl 48, nshuf96b 6; MIT-BIH: tauh 3, teps 3, rdo 6, pe1 9, pe1sf 3, kdabl 12, tok 27).
8. 점검: `forecasting/scripts/check_qa13_cmd.sh`(가짜 python으로 고치기 전 / 뒤 runner 명령 비교, 247 PASS), `classification/check_qa13.py`(실제 학습 경로를 process마다 돌려 scheduler 직전까지: 기본 경로 new = old bitwise, 새 경로의 항등식 점검; 첫 model은 마지막 층 spike가 0이라 정렬 점검이 공허해서 Neocortex 입력을 키우는 배율 SC를 고르도록 고침; 6차 실행 82 PASS / 3 FAIL — 기억 없는 kd model의 kd-only backward에서 decoder gradient 0: 학습 forward의 BatchNorm이 배율을 지워 마지막 층이 발화하지 않음 → 그 점검만 BatchNorm을 running statistics로 두고 다시 돌리는 중(7차), 초기 무발화율은 따로 기록), `forecasting/test_summarize_qa13_judge.py`(심은 답 + STOP 경우, 43 PASS).
9. 판정: `forecasting/summarize_qa13_judge.py` (docstring에 규칙). 사전 등록 log 항목은 아직 쓰지 않았다; 규칙의 원본은 이 docstring과 설계 감사 결과다.

## 확인해 줄 것 (우선순위 순)
1. **기본 경로 불변:** 새 option을 주지 않은 모든 기존 조건(ETT, MIT-BIH, 저장된 suite들의 조건)이 고치기 전과 같은 계산 / 같은 폴더 / 같은 stdout 이름인가. 특히 `model.py` `neo_forward`의 분기 순서, `_training`의 kd 정렬, `layers.py`의 `_want_mem_mode`, `utils.py` param group.
2. **새 경로가 설계대로인가:** teps(ε가 branch에만, 층마다 4개, 0 시작, wd 0, τ = τ_k + tanh(ε)이 decay factor에 실제로 들어감; checkpoint에 저장 / load_model 복원), memr / spkd(정말 reset 후 membrane / spike인가; 다음 층 입력은 바뀌지 않는가), ntrep(상태가 token 사이에 새지 않는가, R = 1 = 기억 없는 대조), kd spike 정렬, token_lpad(46개 끝점이 patch 8 / stride 4와 같은가; padding 값), attn_scale_mult(어디에 곱하는가: 합산 이득 11/46 보정이 맞는가), 90 epoch schedule(최고 lr 0.01, warm-up 6, cosine 90), VAL=1(val split이 test와 겹치지 않는가; val_f1이 마지막 epoch의 값인가).
3. **driver / runner:** 대기열이 설계와 같은가(조건 × dataset × seed 수, suite 이름, env), 출력 경로가 모두 다른가, gate가 실패하면 2단계를 시작하지 않는가, SKIP / 실패를 놓치지 않는가, driver가 dirty tracked code를 거부하는가, 같은 GPU에 몇 개를 넣는가.
4. **점검 code가 실제로 무언가를 점검하는가(공허한 PASS가 없는가):** `check_qa13.py`의 g0–g10 각각, 특히 SC 배율 도입 뒤의 g4 / g5 / g6, gradient 기반 g7, 고정 합성 입력 g8, schedule g9.
5. **판정 code:** fail-closed 빈틈(빠진 행, 중복, NaN, 다른 sha, 폴더 표지, 저장 suite 행 선택), 통계 / 부호 / 표지(item 5 I_U / I_M 부호와 label 표, item 6 r_pooled와 부분 회복 규칙, item 7 ETT / MIT-BIH 부호 반대 규칙과 mechanistic label), item 6이 val_f1만 읽는가.
6. 설계 감사(out_A / out_C)에서 요구한 것 중 구현에서 빠진 것.

## 답 형식
- 결함마다: 등급(P1 = 결과를 틀리게 하거나 실행을 망침 / P2 = fail-closed 빈틈이나 설계와 어긋남 / P3 = 사소함), 파일:행, 무엇이 왜 틀렸는지, 어떤 입력에서 드러나는지, 고칠 방법.
- 확인해서 문제없다고 본 것도 짧게 적는다(무엇을 읽고 그렇게 판단했는지).
- 마지막에 "실행 전에 반드시 고칠 것" 목록.
