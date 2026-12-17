너는 독립 계획 감사자다. 읽기 전용이다. 어떤 파일도 고치지 않는다. NSMT/docs/ASSESMENT.md에 append 금지(어떤 감사 파일에도 쓰지 않는다). 답은 한국어로, 표준 출력으로만 낸다.

## 대상

사전 등록 qa20 / E22 계획을 감사한다. 사용자는 다음 두 가지를 말했다.
- 원래 NSMT의 방식은 "learning rate scheduler와 함께 patience를 두고, patience를 모두 차감하면 마지막 epoch을 사용"하는 것이다.
- 그 규칙 (b)로 다시 돌려 보자("우선 (b)를 해보고 결과를 보자. 사후 판정은 아니니 상관없어").

계획 내용:
- ETT 최종 recipe에서 pop LIF (나)(F)와 Spikformer(DE)(D)를 SpikF step loss 없음 / 있음(F8, F8y, D8, D8y)으로 돌린다. ETTh2 / ETTm2 × H96 / H720 × seed 5개 = 80 run이다.
- 규칙 (b)는 patience 2, epoch당 validation 1회, 마지막 weight다.
- 재현 gate 2개는 규칙 (a)(qa18 설정)의 저장 행을 다시 내야 한다.
- 등록 비교는 S1 / S2 / S4다.
- 같은 commit에는 SpikeWeave(ICLR 2027 투고작) 공개 기록 정리와 PAPER_DRAFT v0.3.34 갱신도 들어간다.

입력 파일 (모두 이 폴더의 `in/` 아래):
- `entry_prereg.md`: 사전 등록 항목 초안. **주 감사 대상이다.**
- 코드
  - `run_ett_dual.sh`, `run_ett_mixer.sh`: 고친 runner. `runner_diff_vs_d863521f3.diff`는 기준 commit 대비 diff다.
  - `qa20_driver.sh`, `check_qa20_cmd.sh`, `summarize_qa20.py`, `test_summarize_qa20.py`: 새 driver, 명령 점검, 판정기, 판정기 test.
  - `summarize_qa18.py`: (a) 행을 읽을 때 쓰는 `load_stored`.
  - `qa18_driver.sh`: qa18 queue. gate 줄과 비교된다.
- 점검 출력
  - `check_qa20_cmd.txt`: 1,696 PASS
  - `test_summarize_qa20.txt`: 59 PASS
  - `smoke_check.txt`: 1 epoch smoke 8행의 판정기 행 점검
  - `smoke_raw.txt`: smoke RESULT 줄
  - `smoke.sh`, `check_smoke.py`
- 원래 NSMT code(`orig_nsmt/`)
  - `train.py`, `test.py`, `run_ett.sh`
  - `utils_EarlyStopping_excerpt.py`, `utils_get_scheduler_excerpt.py`
  - `model_load_excerpt.py`: `train=False`일 때 `best+model.pt`를 불러오는 부분
- 우리 학습 code: `train_forecast.py`(ETT 학습 loop, `final_test`의 last / best), `flif_utils_get_scheduler_excerpt.py`
- 저장 행(`stored/`)
  - `qa18sync_raw.txt`
  - F8 / D8 (a) 행의 원 suite raw: `flif-v1-ett-hdrop0.1h96`, `flif-v1-ett-hdrop0.1`, `flif-v1-ett-qa17p32`, `flif-v1-ett-hd01-wo96`
  - `flif-v1-qa18-summary.md`
- 문헌
  - `spikeweave_public_record.md`: research note
  - `paper_draft_v0334.diff`: PAPER_DRAFT 변경

## 요청

1. **원래 규칙 충실도 (가장 중요).**
   - `orig_nsmt/`를 직접 읽고, 원래 NSMT가 실제로 무엇으로 test하는지 확인한다. EarlyStopping의 `checkpoint.pth`인지, 학습 뒤 저장한 마지막 state인지 본다.
   - patience · validation 횟수 · scheduler · 기준 loss · 동점 처리를 확인한다.
   - 확인한 내용이 초안 2절 표와 맞는지, 빠진 차이가 있는지 본다.
   - `train_forecast.py`에서 VPE=1, patience 2일 때 동작이 원래와 같은지 본다: `wait` 계산, 'last' weight가 멈춘 epoch의 state인지, best epoch이 마지막이면 last = best인지.
   - "patience 2에서는 scheduler가 학습률을 줄이지 못한다"는 문장이 맞는지 본다(PyTorch ReduceLROnPlateau 규칙 기준).
2. **runner 변경의 안전성.**
   - PATIENCE를 주지 않으면 기존 명령과 RESULT가 정말 그대로인가(점검 k0 · kv의 범위)?
   - PATIENCE를 주면 이름 · RESULT · 마지막 weight energy field가 맞게 붙는가?
   - VPE=1일 때 `--val_per_epoch`가 빠지고 config 기본값 1이 쓰이는 것이 맞는가?
   - run folder 이름에 `_vpe`가 없어지는 것이 다른 suite와 충돌하지 않는가?
3. **판정기 · test · 점검의 구멍.**
   - `summarize_qa20.py`의 fail-closed 점검이 빠뜨린 것이 있는가? 예: logargs의 다른 핵심 key, 학습 epoch 수 규칙, best epoch = 마지막일 때의 처리, 반올림 4 모서리, (a) 보고 부분의 실패 처리.
   - test 답이 판정기를 그대로 베낀 것은 아닌가?
   - `check_qa20_cmd.sh`의 k1 기대값이 충분한가? 특히 D8 model option은 k3(qa18 줄과의 동일성)에만 기대는데 그것으로 충분한가?
4. **판정 규칙과 해석 계획.**
   - 20쌍 better 14 / 20, 채택 기준, label 규칙(9절)이 적절한가?
   - "(b)에서 step loss 채택 후보"의 조건이 너무 느슨하거나 엄격하지 않은가?
   - 규칙 (a) 대 (b) 보고가 오해를 부르지 않는가? (a) 행이 다른 batch에서 왔다는 점, 3 seed만 겹친다는 점을 본다.
   - 0절 2의 "결과를 본 뒤 정한 규칙" 처리가 충분히 정직한가? 판정을 더 보수적으로 해야 하는가?
   - 사전 예상(8절)이 채점 가능하게 쓰였는가?
5. **SpikeWeave · 문헌 서술.**
   - research note와 PAPER_DRAFT diff의 SpikeWeave 서술이 저자 comment(note 안의 인용)를 넘어서지 않는가?
   - 사용자가 "존재하지 않는다"고 한 것에 대한 기록 방식(0절 3, 13절)이 적절한가?
   - C-a · C-b · C-c 영향 판단이 과하거나 약하지 않은가?
   - MASSANet / Sci. Sin. Inf. 표시가 적절한가?
6. **한계와 빠진 대조.** 10절에 빠진 것이 있는가? 이 계획이 사용자 질문("원래 방식대로 하면 결과가 어떤가")에 답하기에 충분한가, 더 필요한 run이 있는가? 단 범위를 키우지 말고, 꼭 필요한 것만 적는다.

## 출력 형식

- 첫 줄: 판정 "그대로 승인" / "고친 뒤 승인" / "다시 설계" 중 하나.
- 이어서 P1(본 실행을 막아야 할 결함 · 틀린 사실 · 과장) / P2(중요한 문제 · 빠진 점검이나 한계) / P3(작은 문제)로 나눈 목록. 항목마다 위치(파일과 절 · 줄), 문제, 고칠 방법(가능하면 그대로 쓸 수 있는 문장이나 code 수정 방향)을 적는다.
- 원래 NSMT code에서 직접 확인한 사실은 파일과 줄 번호로 근거를 단다.
