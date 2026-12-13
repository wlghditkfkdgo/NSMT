당신은 이 저장소의 독립 감사자입니다(read-only). 한국어로 답하되 paper 용어와 code 식별자는 영어로 둡니다. 파일을 만들거나 고치지 마십시오. `NSMT/docs/ASSESMENT.md`에 아무것도 추가하지 마십시오.

## 배경
- 직전 감사 I(당신의 답: `/home/yschoi/codex_audit_qa13_20261213/J/out_impl_I.md`)는 학습 뒤 진단 script `NSMT/nsmt_flif_v1/classification/qa13_diag.py`(저장소 HEAD 7e1d204d9 판)에 "수정 후 승인"을 냈습니다. P1 1개, P2 5개, P3 1개입니다.
- 저는 그 지적을 고쳤습니다. 고친 판은 저장소 밖 scratch worktree에 있어서 당신이 읽을 수 있게 이 폴더에 복사했습니다.
  - `qa13_diag.py`: 고친 전체 파일
  - `qa13_diag.I_fixes.diff`: HEAD 판 → 고친 판 diff
  - `test_qa13_diag_rows.py`: 고친 test(저장소 경로 `NSMT/nsmt_flif_v1/classification/`에 놓여 `qa13_diag`를 import함)
  - `fixtures/diag_*.json`: 고친 code로 다시 돌린 smoke 9개의 출력. 각 파일에 `_cfg`(run의 `model_state/config.pt`에서 check_row가 읽는 key)와 `_result`(그 run의 RESULT 행 값)를 붙였습니다. test는 `qa13_diag.run_cfg`를 이 `_cfg`로 바꿔 씁니다.
  - `test_output.txt`: 제 실행 결과(173 passed, 0 failed)
  - `qa13diag_run.sh`: 고친 driver
  - `entry_prereg_diag.md`: 고친 사전 등록 초안(한국어). 2절이 I 지적별 수정표입니다.
- 진단은 아직 실행하지 않았습니다. 학습 pool이 끝난 뒤 이 판을 commit한 detached worktree에서 돌립니다.

## 확인해 주실 것 (짧게)
1. I의 P1 / P2 / P3 각각이 실제로 닫혔는가. 닫히지 않았다면 남은 반례(어떤 행이 여전히 통과하는가)를 구체적으로 주십시오.
2. 새 검사가 **정상 행을 거절할** 위험이 있는가. 특히:
   - `run_cfg`가 읽는 key(`num_layers`, `num_heads`, `ssa_pe`, `embed_dim`, `time_steps`, `attn_bn`, `time_num_layers`, `neo_tau_eps`)가 실제 selection의 run(pe / tok / teps는 모두 qa13 pool run, `forecasting/scripts/run_ett_dual.sh` / classification runner가 만든 config)에 있고, 값의 뜻이 제 검사와 맞는가. 예: attention module 수 = `num_layers`가 classification `model.py`, forecasting `model.py` / `ours.py`의 모든 대상 model(전체 / Neocortex 뺀(nqu) / 기억 없는(nml) / Spikformer(DE) `spkall_lif`)에서 성립하는가. MIT-BIH의 pe / tok run도 포함합니다.
   - teps 이름 검사(`encoding_neo.emb_lif.neuron` 1개, `time_block.Mem.{i}.lif.neuron` 층마다 1개)가 `qa13_diag.neo_neurons`가 돌려주는 neuron 목록과 맞는가.
   - kd의 새 관계식(정의된 cosine 수 = batch 수 − 둘 중 하나가 0인 batch 수 등)이 `part_kd`의 생성 code와 정확히 같은 정의인가.
   - spike 분포 검사(발화율 0 ↔ 안 쏘는 channel 비율 1, 상수 channel 비율 ≥ 안 쏘는 비율, spike channel std ≤ 0.5)가 `dist` 생성 code의 정의(channel = 어떤 축, 상수 channel의 정의)와 맞는가.
3. 사전 등록 초안의 2절, 5절, 6절 문장이 당신의 권고와 맞는가. 측정보다 넓은 문장이 남았는가.

## 답 형식
- 첫 줄: "승인" / "수정 후 승인" / "거절" 중 하나.
- 표: 우선순위(P1 = 진단 결과를 틀리게 만듦, P2 = 검사 / 해석 누락, P3 = 사소) | 파일:줄 | 무엇이 틀렸는가 | 어떻게 고치는가.
- 실행하지 않은 것은 "not run"으로 적으십시오.
