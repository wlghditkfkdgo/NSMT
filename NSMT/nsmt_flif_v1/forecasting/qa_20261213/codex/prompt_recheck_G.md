# 재감사 요청 (G): 감사 E, F 지적을 고친 부분이 맞게 고쳐졌는가

너는 이 저장소의 감사 에이전트다. **읽기만 한다.** 파일을 만들거나 고치지 않는다. `NSMT/docs/ASSESMENT.md`에 아무것도 덧붙이지 않는다. 결과는 마지막 답(markdown, 한국어 문장 + 영어 paper 용어)으로만 낸다. 내부 약어는 풀어 쓴다. 내 설명을 믿지 말고 code를 직접 읽는다.

## 대상
1. **`NSMT/nsmt_flif_v1/classification/fillpos_eval.py`, `causal_eval.py`** — 이 checkout(HEAD beee79650)에 commit되어 지금 실행 중이다(분리된 worktree, 같은 commit). 너의 구현 감사 E(`NSMT/nsmt_flif_v1/forecasting/qa_20261213/codex/out_impl_E.md`)의 지적 11개를 고친 판이다. 고치기 전과의 차이: `/home/yschoi/codex_audit_qa13_20261213/G/fillpos_eval.E_fix.diff`, `causal_eval.E_fix.diff`. 고친 내용 요약은 `docs/MODI_PROJECT_LOG.md`의 2026-12-13 17:00 KST 항목 0절 표.
2. **`/home/yschoi/codex_audit_qa13_20261213/G/qa13_diag.py`** (아직 저장소에 없음; 실제 위치 `NSMT/nsmt_flif_v1/classification/`) — 너의 구현 감사 F(`/home/yschoi/codex_audit_qa13_20261213/F/out_impl_F.md`, 대상 `F/qa13_diag.py`)의 지적을 고친 판. 차이: `G/qa13_diag.F_to_G.diff`.

## F 지적별로 내가 고친 것 (code로 확인할 것)
- P1 MIT-BIH task loss: `mit_train`이 `create_loader`의 class 수를 받아 label과 대조하고, `mit_class_weights`가 `utils.get_class_weights`로 학습과 같은 weight를 만든다(전체 training file, validation fold 없는 저장 protocol만). 가중 CE를 task loss로, 가중치 없는 CE는 보고만.
- P1 eval BatchNorm: train mode pass 뒤, eval pass **전에** `restore_bn()`(복원 + bitwise 확인). `finally`에서도 복원, 마지막에 전체 `state_dict` 비교.
- P1 요약 검증: `check_row`(쓸 때와 읽을 때): key 집합(공통 + part별), 식별자 = judge 선택, 학습 sha와 RESULT 행 전체(`result_row`), judge가 계산한 weight sha256(`MANS`), 평가 sha와 source 깨끗함, part별 gate / 범위 / 개수.
- P2 순서 섞기 정책: `perm_policy` 문자열을 kd_nshuf 행에 기록(native 정책 비교라고 명시).
- P2 PE 복원: 재평가 값 finite 확인(`walk_finite`), table bitwise 비교, MIT-BIH는 예측 bitwise 비교, `restore` 기록.
- P2 시간 상수: checkpoint key 대신 strict load된 model의 Neocortex population neuron 전부에서 τ / ε(shape (4,)) / 실제 `current_tau()` 확인, model 전체의 `tau_eps` 수 대조.
- P2 평가 sha: `source_clean()`이 tracked code = HEAD, 추적 안 된 .py 없음을 확인(실행 때만; smoke는 제외).
- P2 PE 표 MAE 열과 칸 이름.
- P3 attention count float32: `layers.py`는 고치지 않고(학습 pool이 같은 code를 쓰는 중) 요약에 정확한 정수가 아니라고 적음.
- 추가(감사 D 12번 / F 마지막 문단): kd part에 Neocortex trainable parameter에 대한 task loss와 λ·kd gradient 크기, cosine, kd target의 평균 제곱(0 예측 baseline), batch 안 평균 예측 baseline 2개(unit별, 위치·unit별). 학습 중 변화 추적은 not run(마지막 checkpoint만 있음).
- 고친 뒤 smoke(`G/smoke/`): kd MIT-BIH seed 42 — 가중 CE 0.00746(가중치 없음 0.00520), λ·kd / task 12.37, gradient 비 kd / task 0.228, cosine 0.0054, kd 0.0185 vs 위치·unit 평균 baseline 0.0446; eval 발화율 0.14232 → 0.14182(고치기 전 값은 BatchNorm이 갱신된 상태였음). kd ETT ETTh1 seed 42 — gradient 비 0.839, cosine 0.108, kd 0.0606 vs 0.0840. readout gate own 오차 9.5e-7 / 4.8e-7(허용 2.6e-4), post identity 0.

## 확인해 줄 것
1. E의 11개 지적과 F의 지적이 **실제로** 고쳐졌는가(고친 것이 새 결함을 만들지 않았는가). 특히 `check_row`(fillpos / causal / qa13_diag)가 정상 행을 잘못 거절하거나, 잘못된 행을 통과시키는 경우가 있는가.
2. 지금 실행 중인 fillpos / causal 결과를 그대로 써도 되는가, 아니면 다시 돌려야 하는 결함이 있는가(P1이면 그 이유).
3. qa13_diag의 새 gradient / baseline 측정이 맞는가(graph, `retain_graph`, `allow_unused`, 어떤 parameter에 대한 gradient인가, BatchNorm train mode 상태에서 두 gradient를 같은 forward로 잰 것의 의미, 0 / 평균 baseline 정의), 그리고 그 수치로 쓸 수 있는 말 / 없는 말.

## 답의 형식
- 맨 앞에 판정 한 줄씩: (가) fillpos / causal 실행 결과 사용 가능 / 다시 실행 필요, (나) qa13_diag 승인 / 수정 후 승인 / 다시 설계.
- 결함 표: 우선순위(P1 / P2 / P3), 파일:줄, 무엇이 틀렸는가, 어떻게 고치는가.
- 실행하지 않은 것은 "not run".
