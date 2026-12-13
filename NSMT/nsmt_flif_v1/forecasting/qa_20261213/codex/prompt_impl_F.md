# 구현 감사 요청 (F): qa13 학습 뒤 진단 script `qa13_diag.py` (보고만, 판정 없음)

너는 이 저장소의 감사 에이전트다. **읽기만 한다.** 파일을 만들거나 고치지 않는다. `NSMT/docs/ASSESMENT.md`에 아무것도 덧붙이지 않는다. 결과는 마지막 답(markdown, 한국어 문장 + 영어 paper 용어)으로만 낸다. 내부 약어(F/M/U/D, N-code 같은 것)는 쓰지 말고 풀어 쓴다. 내 설명을 그대로 믿지 말고 code를 직접 읽어 판단한다. 너는 이 진단들의 설계 감사(A, C)와 qa13 구현 감사(D: 12번 항목이 이 학습 뒤 진단을 요구함), 학습 없는 평가 구현 감사(E)를 했다.

## 위치
- 기준 code: 이 checkout(`-C`로 준 원본 저장소), HEAD beee79650 = 원격 `exp/nsmt-flif-neo`. 이 script가 import하는 `NSMT/nsmt_flif_v1/classification/{cvp_eval.py, probe_mb.py, probe_recall.py, order_eval_rand.py, layers.py, neurons.py, model.py, load_model.py}`, `NSMT/nsmt_flif_v1/forecasting/{order_eval_ordctl.py, summarize_qa13_judge.py, summarize_nqu.py, summarize_hwd.py}`, `NSMT/nsmt_flif_v1/classification/forecast_wrap.py`는 이 checkout에 있는 그대로다.
- **감사 대상 (새 파일, 아직 저장소에 없음):** `/home/yschoi/codex_audit_qa13_20261213/F/qa13_diag.py`. 실제 위치는 `NSMT/nsmt_flif_v1/classification/`이다(import 경로는 그 위치 기준).
- smoke 출력: `/home/yschoi/codex_audit_qa13_20261213/F/smoke/` (아래 목록).
- 등록 문서: `docs/MODI_PROJECT_LOG.md`의 2026-12-13 16:04 KST 사전 등록(qa13) 7절 "학습 없는 평가"와 7a절, 2026-12-13 17:00 KST 사전 등록(학습 없는 평가 1부, 이 script는 포함 안 됨). 설계 감사 A / C, 구현 감사 D / E의 기록: `NSMT/nsmt_flif_v1/forecasting/qa_20261213/codex/`.

## 무엇을 하는 script인가 (내 설명; code로 확인할 것)
- 학습하지 않는다. 판정(verdict)도 하지 않는다. qa13 판정은 `summarize_qa13_judge.py`가 한다. 이 script는 그 판정을 해석하는 데 필요한 진단 수치만 낸다.
- model 선택: `select(part)`가 `summarize_qa13_judge.build(res, cls, grid_only=True)`(저장 행과 새 행 전부를 fail-closed로 감사하고 `Z.SEL`을 채움)를 부른 뒤, 그 선택에서 part에 해당하는 (suite, 조건 key)만 고른다. spec 객체의 id로 역색인한다. 각 행에 raw.txt의 RESULT 행을 붙인다.
- part 다섯 개:
  1. **readout (요청 3, MIT-BIH, 9 model):** query 원천을 reset 전 membrane(저장된 기준 model) / reset 후 membrane / spike로 학습한 model 각 3 seed. 마지막 Neocortex neuron의 입력 전류를 hook으로 기록하고 그 neuron 하나에 다시 넣어 세 readout(같은 궤적)을 얻는다. gate: 자기 query 원천 = 재생한 해당 readout, post = pre − θ·spike, q_bn 입력 = query 원천(bitwise). readout마다 위치별 recall probe(lag 2 / 3 / 4, `probe_mb.pp_r2`, probe (c)의 표본: 학습 beat 16384로 맞추고 test beat 8192로 잼), class probe(token 평균, 표준화 ridge one-hot, macro-F1; 미리 고정), 분포(상수 channel 비율, 발화율, 한 번도 발화 안 한 channel 비율), q_bn 전 / 후 분포, attention 덧셈 수(`_op_counter`). 이름은 'linear decodability'.
  2. **pe (요청 5, 60 model):** relative position bias를 켠 전체 / Neocortex 뺀 / 기억 없는 / Spikformer(DE) model(ETT 4 dataset × 3 seed, MIT-BIH 3 seed). attention module과 head마다 상수 성분 c = N × N query–key 격자 위 bias 평균(출현 가중), 위치 성분 = bias − c. test 때 변형: 학습값(gate: RESULT 지표와 같음), 상수만, 위치 성분만, 0. 끝나면 원래 table로 되돌리고 같은 지표가 나오는지 확인.
  3. **tok (요청 6, MIT-BIH, 27 model, validation fold run):** attention 덧셈 수, attention 출력 전류(attn_lif 입력; attn_bn이 있으면 그 입력도) 통계, attn_lif 발화율, token 수 확인. test beat 4096개(입력만, label 안 씀).
  4. **teps (요청 1, 30 model):** checkpoint에서 Neocortex branch τ와 ε를 읽어 τ_k + tanh(ε_k), |tanh ε| > 0.9인 branch 수, max |ε|. tauh model은 2 / 4 / 8 / 16이고 ε가 없는지 확인.
  5. **kd (요청 7, 60 model):** 아이디어 B model(저장 kd)과 kd + ablation 3개(순서 섞기 / 기억 없음 / T = N 제거). 학습 표본(MIT-BIH 16384 beat, ETT 2048 window)에서 BatchNorm을 train mode로(running 통계는 끝나고 되돌리고 확인), Dropout은 끔. decoder 입력 발화율, 전부 0인 decoder 입력 vector 비율, kd loss, λ × kd, task loss(MIT-BIH CE, ETT L1, 학습과 같음), 비율. 같은 발화율을 eval mode BatchNorm에서도.
- 출력: `forecasting/results/flif-v1-qa13-diag/{part}-rows-shard*.jsonl`, `{part}-summary.md`, `{part}-rows-all.json`. 실행은 qa13 학습 pool이 끝난 뒤, 결과를 이 checkout으로 옮긴 다음(또는 `--res/--cls`로 pool worktree의 results를 가리켜) 분리된 worktree에서 한다. 결과 행의 `eval_sha`는 그 commit이어야 한다(요약이 확인).

## smoke (`--smoke`: model 하나, 출력만, RESULT gate는 확인 안 함)
- `diag_readout_smoke.log`: readout, 저장 기준 MIT-BIH seed 42(이전 판 code, 그 뒤 바뀐 것은 행 읽기 쪽뿐). recall pre 0.796 / 0.774 / 0.766, post 0.795 / 0.775 / 0.769, spike 0.715 / 0.701 / 0.701, 현재 token 0.395 / 0.234 / 0.150; class F1 pre 56.7, post 59.4, spike 59.9, token 27.0; gate own / post_identity 0.0.
- `diag_kd_mit_smoke.log`: kd, 저장 MIT-BIH kd seed 42: train BN 발화율 0.1422, 0 vector 0, task loss 0.0052, kd loss 0.0185, λ 5, λ·kd / task 17.8; eval BN 발화율 0.1423.
- `diag_kd_ett_smoke.log`: kd, 저장 ETT kd ETTh1 seed 42: train BN 발화율 0.2783, 0 vector 0.0395, task loss(L1) 0.529, kd loss 0.0606, λ 2, λ·kd / task 0.229; eval BN 발화율 0.2737.
- `diag_tok_smoke.log`: tok, 46 token 기억 없는 대조(`rd_pop_lif_memd_nml`, patch 32 / stride 4 / 왼쪽 padding 24) seed 42: token 46, attention 덧셈 450,556 / beat, attn_lif 입력 |x| 평균 0.473, 발화율 0.0722.
- pe, teps smoke: not run (pool의 해당 run이 아직 끝나지 않음; 끝나면 내가 따로 돌린다).

## 확인해 줄 것 (우선순위 순)
1. **측정 대상이 맞는가.**
   - readout: hook 위치(마지막 Neocortex population neuron의 forward pre-hook)가 query에 쓰이는 그 neuron인가. `replay_last`의 `analog='pre'`의 `aux['analog']`가 reset 전 membrane, `aux['voltage']`가 reset 후 membrane인가(`neurons.py`). reset 후 model(`memr`)과 spike model(`spkd`)에서 gate own이 정말 그 readout을 비교하는가. q_bn이 forward마다 여러 번 불릴 때 처리.
   - pe: 상수 / 위치 성분 분해가 `SSA_rel_scl`의 실제 bias 사용(색인 `rel_pos_idx`, 어느 module에 bias가 있는가, Spikformer(DE)의 module 구조)과 맞는가. 상수만 남기는 것이 softmax 없는 spiking attention에서 무엇을 뜻하는가. 되돌리기 확인이 충분한가.
   - tok: attention 덧셈 수가 46 token에서 맞게 세지는가, attn_bn이 없는 경로의 처리.
   - teps: checkpoint key 이름(`.tau`, `.tau_eps`)과 실제 module 구조, 층 mode(neuron module마다 branch 4개)인가. ETT의 checkpoint 파일 이름(`checkpoint.pth`)이 맞는가.
   - kd: train mode forward가 학습 때의 kd 계산과 같은가(MIT-BIH `body._kd_loss`, ETT `aux_kd_loss()`; `train_mode='training'`), ablation model에서 decoder 입력이 원래 token 위치로 되돌려진 spike인가, eval mode에서 `_last_spk`를 읽는 것이 맞는가, BatchNorm 되돌리기와 state 확인, 순서 섞기 ablation의 난수.
2. **선택과 행 확인이 fail-closed인가.** `select`가 정확히 등록 model(수, seed, dataset)을 고르는가, 공유 폴더 / 빠진 행 / 다른 sha / 중복 JSON key / NaN을 잡는가, 요약이 eval sha를 확인하는가.
3. **보고 표의 해석 한계.** 각 part의 수치로 할 수 있는 말 / 할 수 없는 말(특히 readout의 class probe와 recall probe, pe의 test 때 개입, kd 비율).
4. 그 밖의 결함(정밀도, 메모리, 재현성).

## 답의 형식
- 맨 앞에 판정 한 줄(승인 / 수정 후 승인 / 다시 설계).
- 결함 표: 우선순위(P1 = 실행 전 반드시 고침, P2 = 고치는 것이 좋음, P3 = 기록), 파일:줄, 무엇이 틀렸는가, 어떻게 고치는가.
- part마다 "이 수치로 쓸 수 있는 말 / 쓸 수 없는 말" 표.
- 실행하지 않은 것은 "not run"이라고 적는다.
