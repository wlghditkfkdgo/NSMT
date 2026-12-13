# 구현 · 계획 감사 요청 (I): qa13 학습 뒤 진단 `qa13_diag.py` — 감사 G 지적 수정분, 실행 script, 사전 등록 초안

너는 이 저장소의 감사 에이전트다. **읽기만 한다.** 파일을 만들거나 고치지 않는다. `NSMT/docs/ASSESMENT.md`에 아무것도 덧붙이지 않는다. 결과는 마지막 답(markdown, 한국어 문장 + 영어 paper 용어)으로만 낸다. 내부 약어는 풀어 쓴다. 내 설명을 믿지 말고 code를 직접 읽는다.

## 대상
1. **`NSMT/nsmt_flif_v1/classification/qa13_diag.py`** (이 checkout HEAD 7e1d204d9에 있음; commit 8f92bc66b에서 들어옴). 네 재감사 G(`NSMT/nsmt_flif_v1/forecasting/qa_20261213/codex/out_recheck_G.md`)의 지적을 고친 판이다. G가 본 판과의 차이: `/home/yschoi/codex_audit_qa13_20261213/I/qa13_diag.G_to_8f92bc66b.diff`. 고친 내용 요약: `docs/MODI_PROJECT_LOG.md` 2026-12-13 17:40 KST 항목 1절.
2. **`I/qa13diag_run.sh`** (아직 저장소에 없음; 실제 위치 `NSMT/nsmt_flif_v1/classification/scripts/`): 5 part × shard 4개를 동시에 띄우고 요약을 쓰는 driver. pool 결과 root를 `RES` / `CLS` env로 받는다. 참고로 같은 꼴의 driver `classification/scripts/qa13eval_run.sh`는 이미 실행됐다.
3. **`I/test_qa13_diag_rows.py`** (저장소 판에 실제 ETT smoke fixture 5개 test를 더함) + `I/fixtures/`(pool run의 실제 smoke 출력: pe ETTm1 seed 42 — 전체 대신 Neocortex 뺀 U1 / 기억 없는 M1 / Spikformer(DE) D1, teps ETTm1 seed 7, tauh ETTm1 seed 42). 105 PASS.
4. **`I/entry_prereg_diag.md`**: 이 진단의 사전 등록 초안(보고만, 판정 없음). 사전 예상과 "할 수 있는 말 / 없는 말" 표가 있다. 상위 계획은 `docs/MODI_PROJECT_LOG.md` 2026-12-13 16:04 KST 사전 등록 항목의 7절과 7a절(요청별 기대효과)이다.

## 맥락
- 학습 pool(qa13, commit 6ea4f79c1의 분리된 worktree `/dev/shm/...`; 너는 읽을 수 없음)이 돌고 있다. 진단은 pool이 끝난 뒤 judge(`forecasting/summarize_qa13_judge.py`의 `build(res, cls, grid_only=True)`)가 감사한 run에 대해서만 돈다. `RES` / `CLS`는 pool worktree의 `forecasting/results`, `classification/results`다.
- 평가 sha는 이 진단을 등록하는 commit이 된다(분리된 깨끗한 worktree에서 실행). `qa13eval_validate.py`의 `ALLOWED_NEW`에 이 driver 이름이 이미 들어 있다.

## 확인해 줄 것
1. **G 지적 수정이 맞는가:** nested schema 검사, 다시 계산한 gate와 파생값, 0 attention count 허용, 0 gradient batch와 쓰이지 않는 parameter 기록, 정의되지 않는 cosine / 비율의 None 처리, `source_clean` 범위, markdown header. 고친 것이 새 결함을 만들지 않았는가. `check_row`가 정상 행을 잘못 거절하거나 잘못된 행을 통과시키는 경우가 남았는가(특히 pe / teps / kd / readout / tok 각 part).
2. **driver:** 실패를 놓치는 경우(`wait` / rc, 요약 단계, 이미 있는 출력, 깨끗하지 않은 checkout, RES / CLS 경로 오류), 20 process 동시 실행에서 shard 파일이나 요약이 서로 덮어쓰는 경우, `select()`가 pool 결과를 읽는 방식의 문제(judge의 `grid_only=True`, 저장 run과 pool run이 다른 root에 있을 때). 출력 폴더 `forecasting/results/flif-v1-qa13-diag`는 평가 checkout 쪽에 생기는데 이것이 맞는가.
3. **사전 등록 초안:** 각 part의 사전 예상이 smoke 값과 맞게 적혔는가(나는 pe 예상의 변형 이름을 한 번 거꾸로 적었다가 고쳤다; 다시 확인해 달라). "할 수 있는 말 / 없는 말"이 측정이 보장하는 범위를 넘는가. 특히 readout의 "같은 trajectory" 해석, pe 변형의 해석('상수만' = 위치 성분을 뺀 것), kd의 gradient cosine / baseline 해석.
4. 그 밖에 실행 전에 고쳐야 할 것.

## 답의 형식
- 맨 앞에 판정 한 줄: 승인 / 수정 후 승인 / 다시 설계.
- 결함 표: 우선순위(P1 / P2 / P3), 파일:줄, 무엇이 틀렸는가, 어떻게 고치는가.
- 사전 등록 초안에 대한 고칠 문장(있으면).
- 실행하지 않은 것은 "not run".
