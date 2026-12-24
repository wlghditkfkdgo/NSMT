# Codex 감사 BX3 — qa35 / E37 사전 등록: BX2 수정 확인 (read-only, 좁은 범위)

**규칙**
- read-only다. 어떤 파일도 만들거나 고치지 마라.
- `NSMT/docs/ASSESMENT.md`에 append하지 마라. 이 폴더 밖 어떤 파일에도 쓰지 마라.
- GPU 작업, 학습, 평가를 실행하지 마라. CPU에서 파일을 읽고 작은 계산을 하는 것은 괜찮다.
- 답은 한국어로 쓰고, paper 용어는 영어 그대로 둔다.
- 근거는 `in/` 안 파일의 경로와 행 번호로 인용하라. 추측은 "추측", 확인하지 못한 것은 "미확인"이라고 표시하라.

## 배경
- 너는 BX2(`in/out_BX2.md`)에서 이 등록을 "수정 후 승인"으로 판정했다. P1은 BX2-01–05, P2는 06–16, P3는 17–18이었다.
- 그 뒤 작성자가 다음과 같이 처리했다고 보고했다.
  - 17개를 고쳤다.
  - BX2-08(runner SUITE 보호)은 runner를 바꾸지 않고 한계 L14로 기록했다.
  - 학습 파일 8개는 바뀌지 않았다. TRAIN_BLOBS도 그대로다.
- 파일:
  - `in/bx2_saw/`: BX2 때 본 파일.
  - `in/cur/`: 지금 파일.
  - `in/changes_since_BX2.diff`: 둘의 차이.
  - `in/qa35_prereg_entry_draft.md`: 갱신된 초안. §9b가 BX2 표다.
  - `in/checks/`: 최종 상태의 점검 출력. 내가 다시 돌린 test 4개, command check, pool / driver mock이 있다. `build_final.out`은 build check 152 PASS다. `rh4_*`는 임시 clone에서 code check를 켜고 돌린 precheck와 command check다.

## 질문
1. **BX2-01–05(P1)가 실제 code에서 닫혔는가?** 수정이 새 결함, fail-open, 우회 경로를 만들지 않았는지도 보라.
   - EFF verify의 등록값 강제와 jsonl 재구성.
   - OFFICIAL marker의 원자적 마지막 기록과 attempt 1..N.
   - MIT-BIH run-end hash(`results/flif-v1-qa35-mitbih-runend.sha256`)와 55 파일 대조.
   - host lock(`/dev/shm/claude_scratch_29521dc8/locks/qa35-host.lock`)과 학습 process 검사.
   - official worktree 고정.
2. **BX2-06–18의 처리가 맞는가?**
   - 특히 BX2-13: 새 13:55 addendum, P6 / P7 채점. 원문과 이전 addendum이 byte 단위로 보존됐는지 `bx2_saw/qa35_predictions.md`와 대조하라.
   - BX2-08을 한계로 둔 것이 받아들일 만한가?
3. **새로 생긴 실행 위험이 있는가?**
   - 학습 mode가 host lock을 잡는다. 지금 다른 worktree에서 qa33 학습이 돌고 있고, qa35 학습은 qa33 종료 뒤 시작한다. qa33 driver는 이 lock을 모른다.
   - official worktree 경로가 고정됐다.
   - 학습 process 검사의 범위가 이 사용자 process뿐이다.
   - 이것들 때문에 정상 실행이 막히거나 잘못 통과할 수 있는가?
4. **초안 §0 · §6–§14의 새 문장이 code · 점검 출력과 맞는가?** 과장이나 빠진 공개가 있는가?
5. **지금 commit · tag해도 되는가?**

## 출력 형식
1. 판정("승인" / "수정 후 승인" / "보류")과 한 줄 이유.
2. 지적 표: ID(BX3-01 …), 등급(P1 / P2 / P3), 위치(파일:행), 지적, 권고 수정. 없으면 "없음".
3. BX2 ID별 확인 표: ID, 닫힘 / 부분 / 안 닫힘, 근거(파일:행).
4. 질문 1–5에 대한 짧은 답.
