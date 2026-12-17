고친 뒤 승인

**P1 6건 · P2 7건 · P3 3건**

실험의 기본 설계는 타당하다. 특히 **`q_bn` 뒤에서 head별 query norm을 복원하고, 원래 hippocampus의 K/V를 유지하는 개입 위치는 적절하다.** 신규 학습 없이 진행할 가치가 있다.

다만 현재 판정기에는 정상적인 M checkpoint를 실패시킬 수 있는 수치 오류가 있다. 또한 Q1과 Q2를 모두 통과하더라도, 초안 8절에 적은 인과적 해석까지 입증되지는 않는다.

### 감사 범위와 검증 상태

지정된 `/dev/shm` 경로가 이 감사 환경에서는 보이지 않았고, 샌드박스 외부 읽기 승인 요청도 실패했다. 따라서 로컬 프로젝트 기록에서 **지정된 네 파일의 작성·수정 내용만** 복원해 검토했다. 실제 worktree의 최종 파일과 동일한지는 확인하지 못했다.

- 기준 commit은 `336c77c09bfffa7b4dac38a324d3ad1f59e596d5`로 확인했다.
- 복원한 초안은 166행, `qint_eval.py`는 608행, 시험은 136행, driver는 25행이다. 이하 행 번호는 이 작성본 기준이다.
- 기존 모델과 재사용 코드, 지정한 프로젝트 로그 및 AA·AE 감사 원문을 대조했다.
- 계산·판정 함수를 메모리에서 분리해 기존 CPU 시험 23개 통과를 확인했다. 추가 반례도 실행했다.
- 저장 RESULT 20행은 qa16에 등록된 8개 묶음의 SHA256과 모두 일치했다.
- 실제 checkpoint 20개 GPU 평가와 전체 driver 실행은 **not run**이다. 이 환경에서 checkpoint 파일까지 직접 확인할 수 있었던 것은 6개다. 나머지 14개는 `/dev/shm` 아래의 경로를 사용한다.

파일 수정, 문서 append, 학습은 하지 않았다.

---

## 1. A·B 종합 판정

| 검토 항목 | 판정 | 근거 및 판단 |
|---|---|---|
| head별 norm 통제 위치 | 적합 | `layers.py:267–276`, `qint_eval.py:288–295,395–400` |
| K/V 고정 | 적합 | `model.py:1463–1486`, `layers.py:244–256`, `qint_eval.py:379–382` |
| 현재 patch 고정 | 적합 | `model.py:1535–1547`, `causal_eval.py:95–117` |
| BN 통계 고정 | 적합 | `order_eval_rand.py:126–145`에서 `.eval()` 적용 |
| γ 및 head 분할 | 적합 | `layers.py:157,252,256,276,283`, `qint_eval.py:237–245,345–363` |
| relative bias 방향 | 적합 | `layers.py:207–210,288–295`, `qint_eval.py:317–322` |
| 4개 hippocampus step 처리 | 적합 | query는 공유하고 K/V는 step별로 유지 |
| Z 재구성 | 적합 | `layers.py:320,349–352`, `qint_eval.py:361–366` |
| `q_bn` 교체 hook | 적합 | `qint_eval.py:151–182,209–233,354–356` |
| M의 `neo_memoryless` 보존 | 적합 | `qint_eval.py:185–206`, `model.py:1592–1607` |
| reversal·새 동점 계산 | 적합 | `qint_eval.py:252–258` |
| 1위 변화 | 정의와 일치 | 기존 유일 1위가 공동 1위가 되는 경우도 포함 |
| rand 회전 | 수학적으로 적합 | `qint_eval.py:298–314`. 실제 주입 정밀도 점검 필요 |
| other 기준 | 적합 | 다른 beat의 원래 query 방향을 사용하는 기술적 기준 |
| `pred_metrics` | 적합 | `causal_eval.py:233–256`. margin 변화는 개입 후 − 개입 전 |
| M의 정확한 0 | **수정 필요** | 동일 벡터의 `acos` 수치 오차 |
| `check_row` 및 `load` | **수정 필요** | 출처, 내부 정합성, M 영값 검사 불완전 |
| AA 빈 고리 1 | 조건부 충족 | 상대 score 변화 및 순위 변화의 구분 필요 |
| AA 빈 고리 2 | 부분 충족 | 정답 방향은 관측할 수 있으나 선택적 접근의 효용은 미식별 |
| AA 빈 고리 3 | 이번 범위 밖 | late fusion·analog recurrence 대비 우위는 측정하지 않음 |

### norm control에 대한 핵심 판단

실제 모델의 한 head에서

\[
s^{(r)}_{ij}=\gamma q_i^\top k_j^{(r)}+B_{hij},
\qquad
Z_i^{(r)}=\sum_j s^{(r)}_{ij}v_j^{(r)}
\]

이고, 이번 개입은

\[
q_{\mathrm{nc}}'
=\frac{\lVert q\rVert}{\lVert q'\rVert}q'
\]

이다.

`q_bn`은 채널별 affine 변환을 포함하므로 그 입력에서 norm을 맞추면 실제 score에 들어가는 query norm이 달라질 수 있다. **현재 구현처럼 BN 출력에서 head를 나눈 뒤 맞추는 것이 옳다.**

또한 \(q'=a q,\ a>0\)인 순수한 크기 변화라면 \(q'_{\mathrm{nc}}=q\)이다. 따라서 bias가 있더라도 이 원인에 의한 순위 역전은 제거된다.

다만 query norm 고정은 \(Kq\)의 norm 고정까지 보장하지 않는다. 이 차이는 아래 P2-1에서 다룬다.

---

# 2. P1 — 등록 전 반드시 수정

## P1-1. 정상 M에서도 각도가 정확히 0이 되지 않아 본 실행이 중단될 수 있다

**근거**

- `qint_eval.py:268–275,278–285`
- `qint_eval.py:385–386,412–414,453–456`
- `entry_prereg.md:86–88`

현재 각도 계산은 다음 형태다.

\[
\arccos\frac{q^\top q'}{\lVert q\rVert\lVert q'\rVert}
\]

`torch.equal(q,q2)`가 참이어도 분모의 제곱근과 곱셈에서 반올림이 발생한다.

**실제로 재현했다.**

| CPU 합성 입력 | 계산 결과 |
|---|---:|
| 동일한 \(q=q'=(1,1,0,\ldots,0)\) | `ang_sum = 1.2074182697257333e-06`도 |
| 동일한 Z | `zang_sum = 1.2074182697257333e-06`도 |
| 동일한 무작위 query 32,768개 | `ang_sum = 0.005476985310724174`도 |
| 동일한 무작위 query의 크기 변화 | 정확히 0 |

정상적인 M이 `qq['ang_sum'] != 0.`에서 거절될 수 있다.

특히 smoke는 413행에서 `check_row`를 생략한다. 초안이 적은 smoke 통과로는 이 결함을 발견할 수 없다.

**수정안**

- `query_block`과 `score_block`에서 원소별로 동일한 벡터의 각도를 명시적으로 0으로 설정한다.
- 동일하지 않은 벡터에는 기존 각도 계산을 적용하거나 수치적으로 안정적인 `atan2` 기반 계산을 사용한다.
- M의 원본 query 및 logit 동일성 검사는 기존의 `torch.equal`을 유지한다.
- `check_row`가 기대 표본 수를 인자로 받아 smoke의 256개에도 동일한 검증을 수행하게 한다.
- `(1,1,0,…,0)` 자기 비교를 독립 회귀시험에 추가한다.

이 문제는 **등록 후 첫 본 실행을 중단시킬 가능성이 높은 실제 결함**이다.

## P1-2. Q1·Q2 동시 통과로 상대 재가중이 예측에 도달했다고 결론 내릴 수 없다

**근거**

- `entry_prereg.md:14–16,131–135`
- `qint_eval.py:242–275,394–408,528–555`
- `layers.py:283–295,320,349–352`
- AA `out_contrib_AA.md:576–599`
- AE `out_review_AE.md:215–235`

초안 132행의 다음 부분이 문제다.

> and this re-weighting reached the predictions

한 score 행을 평균과 중심화 성분으로 분리하면

\[
s=c+\bar{s}\mathbf1
\]

이므로

\[
\Delta Z
=\underbrace{\sum_j\Delta c_jv_j}_{\text{상대 score 변화}}
+\underbrace{\Delta\bar{s}\sum_jv_j}_{\text{공통 score 이동}}
\]

이다.

**실패 시나리오**

모든 key의 value가 동일하다면 상대 score의 순위가 크게 뒤집혀도 첫 번째 항은 정확히 0이다. 두 번째 항만으로 Z가 변하고 이후 LIF를 거쳐 예측이 바뀔 수 있다.

이때 Q1과 Q2는 모두 통과할 수 있다. 상대 재가중의 예측 기여는 0이다.

**수정안**

이번 등록에서 가장 간단한 해결책은 결론을 분리하는 것이다.

- Q1은 norm 통제 이후 상대 score와 순위 변화의 관측이다.
- Q2는 동일한 norm 통제 query 개입 전체의 예측 효과다.
- 두 결과의 동시 관측을 인과 매개 입증으로 표현하지 않는다.

더 강한 결론을 원한다면 `attn_lif` 입력에서 다음 두 개입을 사전 등록한다.

\[
Z_{\mathrm{relative}}=Z_0+\Delta c\,V
\]

\[
Z_{\mathrm{common}}=Z_0+\Delta\bar{s}\,\mathbf1^\top V
\]

각각을 실제 후속 계산에 넣어 logit과 margin을 측정한다. LIF가 비선형이므로 두 예측 효과의 가산성은 가정하지 않는다.

**이번 실험을 승인하는 데 이 추가 개입 자체가 필수인 것은 아니다.** 현재 측정에 맞게 허용 문장을 고치면 된다.

## P1-3. Q1 불통과를 크기 효과만으로 해석하면 AE의 명시적 요구를 위반한다

**근거**

- `entry_prereg.md:92–94,135`
- `qint_eval.py:247–265,531`
- AE `out_review_AE.md:231–235`

초안 135행은 다음과 같다.

> Q1 not shown: 뒤 query의 history 효과를 크기 조절로만 쓴다.

이는 삭제해야 한다.

**실패 시나리오**

동일한 norm의 query가

\[
q=(1,0),\qquad q'=(0.8,0.6)
\]

이고 key가 \((1,0),(0,1)\)이라면, bias가 없는 두 점수는 각각 \((1,0)\)과 \((0.8,0.6)\)에 비례한다.

순위는 그대로지만 두 key의 점수 차이는 1에서 0.2로 바뀐다. 중심화 상대 변화는 0.8이다. Q1은 reversal이 없어서 불통과한다.

이 결과를 크기 조절로만 설명할 수 없다. 이미 query norm은 같다.

**수정안**

Q1의 세 구성조건을 독립적으로 표시한다.

| 지표 | 허용 해석 |
|---|---|
| 중심화 score 변화 | key 간 score 차이의 변화 |
| reversal | 기존 비동점 쌍의 순서 역전 |
| top-1 변화 | 기존 유일 1위의 지위 상실 |
| Q1 종합 | 등록된 세 조건의 동시 충족 |

`not shown`은 복합 기준 미충족으로만 해석한다. `mixed`일 때도 같은 원칙을 쓴다.

## P1-4. Q3의 반대 방향 판정이 0을 양수로 취급한다

**근거**

- `entry_prereg.md:98–101,131–132`
- `qint_eval.py:539,545,554–555`

현재 구현은 음수 seed가 1개 이하면 반대 방향으로 판정한다.

실제로 다음 입력으로 재현했다.

| seed별 평균 margin 변화 | 현재 판정 | 타당한 판정 |
|---|---|---|
| `0, 0, 0, 0, 0` | altered history larger | 방향 없음 |
| `−.01, 0, 0, 0, 0` | altered history larger | mixed |
| `−.01, −.01, −.01, −.01, +1` | real history larger | 4/5 음수. 전체 평균은 양수 |

마지막 예시는 4/5 규칙과 초안 132행의 `on average`가 서로 다른 판정이라는 점도 보여 준다.

**수정안**

\[
n_-=\#\{\Delta m_s<0\},\quad
n_+=\#\{\Delta m_s>0\},\quad
n_0=\#\{\Delta m_s=0\}
\]

- \(n_-\ge4\)이면 실제 과거 방향.
- \(n_+\ge4\)이면 개입 과거 방향.
- 그 밖은 mixed. 전부 0이면 별도로 `all zero`를 표시해도 된다.
- 5개 seed의 산술평균과 부호 개수를 함께 기록한다.
- 문장의 주어는 `in four/five of five seeds`로 한정한다. 전체 평균의 방향을 주장하려면 평균 부호까지 확인한다.

## P1-5. 저장 행 검증이 fail-closed하지 않다

**근거**

- `qint_eval.py:347–348,364–368,421–482,557–558`
- `causal_eval.py:460–473,571–577`
- `cvp_eval.py:71–79`
- `docs/MODI_PROJECT_LOG.md:23838–23845,23933,23988`

중첩 JSON의 중복 key 거절, 전체 20개 key의 누락·중복 검출, 많은 필드의 정확한 key 집합 검사는 잘 구현됐다.

그러나 **필드가 존재하는 것과 그 값이 유효한 것은 다르다.**

메모리상의 완전한 20행을 만든 뒤 변조해 `load()`와 `check_row()`의 동작을 확인했다.

| 변조 사례 | 현재 결과 |
|---|---|
| 중첩 JSON에 `rev` 중복 | 거절 |
| 20행 중 한 행 삭제 | 거절 |
| `cen_n` 삭제 | 거절 |
| 모든 행의 `eval_sha = "stale"` | **통과** |
| `base = {}` | **통과** |
| `model_sha256 = "garbage"` | **통과** |
| `z_recon_maxabs = 1000000` | **통과** |
| `pairs = 0`, `rev = 1` | **통과** |
| `top1_n = 0`, `top1_ch = 1` | **통과** |
| `n_flip = 1`, `flip = 0` | **통과** |
| M의 `dmargin = 1`, `dz_rel = 1` | **통과** |
| M의 `zang_sum = 5` | **통과** |

마지막 경우에도 요약 결과는 `later_all_zero=True`다. 558행에서 이를 상수로 넣기 때문이다.

**수정안**

최소한 다음 검사를 등록 전에 구현한다.

1. `eval_sha`는 등록한 평가 commit과 대조한다. 같은 문자열 20개라는 조건만으로 통과시키지 않는다.
2. RESULT 원문 hash와 model 파일 hash를 검증한다. `config.pt` hash도 남기는 것을 권한다.
3. `base.q_norm`의 길이 11과 양의 유한값을 확인한다.
4. Z 재구성의 최대 기준 크기도 저장하고 요약 단계에서 허용 오차를 다시 계산한다.
5. count는 `type(x) is int`, 실수 지표는 `type(x) in (int,float)`와 유한성 검사를 적용한다. `walk_finite`만으로는 boolean과 문자열을 거절하지 못한다.
6. 아래 범위와 파생 관계를 검사한다.

\[
\begin{aligned}
0&\le rev+newtie\le pairs\le55\,rows\\
0&\le top1\_ch\le top1\_n\le rows\\
0&\le n_{\rm flip}\le n\\
flip&=n_{\rm flip}/n
\end{aligned}
\]

각도합은 해당 유효 행 수의 180배 이하여야 한다. 상대 변화합과 SE는 음수가 될 수 없다.

7. M에서는 `other`를 제외하고 query·score·Z·예측의 모든 변화 지표가 0인지 확인한다. `later_all_zero`는 검증 결과로 계산한다.

## P1-6. Q1에서 측정한 query와 Q2에서 실제 주입한 query의 정밀도가 다르다

**근거**

- `qint_eval.py:245–265,388–405`
- `entry_prereg.md:60–68,72`

현재 `qn`, `qr`은 float64로 만들어 score 지표에 사용한다. 반면 `Qnc`, `Qrd`에는 float32로 변환한 값을 넣는다.

동점 허용 오차는 \(10^{-9}(1+\max|s|)\)이다. float32 반올림 오차보다 작은 수준이다.

**실제로 순위 판정이 달라지는 합성 예를 확인했다.**

\[
q=(8,0),\quad q'=(3,2),\quad \gamma=384^{-1/2}
\]

두 key를 \((1,0),(0,0)\)으로 잡고 두 번째 bias를 `0.3396831154823303`으로 설정했다.

| 계산 | 두 key의 score 차이 | reversal | top-1 변화 |
|---|---:|---:|---:|
| float64 nc query | −5.239e−9 | 1 | 1 |
| float32 주입값을 다시 double로 올린 query | +6.661e−9 | 0 | 0 |

이 차이는 실제 저장 모델에서 관찰됐다는 뜻은 아니다. 현재 구현에서 가능한 반례다. Q1이 단 한 건의 reversal을 요구하므로 정밀도 차이를 무시하기 어렵다.

**수정안**

- 실제 주입할 float32 query를 먼저 확정한다.
- 그 동일한 값을 double로 올려 `score_block`에 사용한다.
- head별 norm 복원 오차와 rand의 각도 일치 오차를 기록하고 허용 오차를 고정한다.
- score 재구성의 FP32 연산 민감도 또는 의미 있는 score gap을 가진 reversal의 수도 보조 보고한다.

float64 score 재구성을 유지한다면, 지표를 고정밀 재구성 결과로 명시하고 실제 forward의 미세한 순위와 동일하다는 주장은 피한다.

---

# 3. P2 — 등록 전 권고

## P2-1. query norm 통제 후에도 내용 점수의 공통 배율과 bias의 상호작용이 남는다

**근거** — `qint_eval.py:245–250,288–295`, `layers.py:267–295`, AE `219–235행`.

다음 반례가 가능하다.

\[
q=(1,0),\quad q'=(0.5,\sqrt3/2)
\]

\[
K_1=(1,0),\quad K_2=(0,0),\quad B_2-B_1=0.75\gamma
\]

두 query의 norm은 1이다. 내용 점수 \(QK^\top\)는 원래 값의 0.5배로만 변하지만, bias를 더한 점수는 순위가 뒤집힌다.

실제 head 차원은 48이고 key는 11개이므로, 한 step에서 K가 관측하지 못하는 query 방향이 존재한다.

**수정안**

기존 Q1은 유지하되 다음을 보조 보고한다.

- bias 포함 실제 score의 reversal.
- bias를 제거한 내용 점수 \(\gamma QK^\top\)의 reversal.
- 중심화 score 행의 방향 변화 또는 양의 배율을 최적으로 맞춘 뒤 남는 상대 잔차.

이렇게 하면 실제 attention 계수 변화와 내용 점수 자체의 재배열을 구별할 수 있다. bias가 켜진 모델의 주 판정에 bias를 포함하는 현재 선택은 적절하다.

## P2-2. Q1·Q2의 존재 문턱은 약하다. rand 대비 보조 판정을 사전 등록하는 것이 좋다

**근거** — `entry_prereg.md:90–110,114–126`, `qint_eval.py:486–555`, 프로젝트 로그 `24122–24133행`.

seed 하나에서 primary score의 집계 규모는 다음과 같다.

- 원천·뒤 위치 조합은 \(9+8+\cdots+3=42\)개.
- score 행은 \(42\times4096\times8\times4=5,505,024\)개.
- 가능한 key 쌍은 최대 **302,776,320쌍**이다.
- 예측 개입 횟수는 28,672회다.

이 규모에서 reversal 한 개와 top-1 변화 한 개는 매우 약한 존재 조건이다. 두 사건이 서로 다른 beat나 head에서 발생해도 함께 통과한다.

N48의 통제 전 `dz_rel`은 0.0465–0.0521이고 flip은 57–77개였다. Q2의 0.01은 이보다 낮지만 nc의 결과를 아직 모르므로 자동 통과라고 단정할 수는 없다.

또한 **Q1의 0.01과 N48 K2의 0.01은 서로 다른 측정량이다.** 같은 숫자를 사용했다는 이유로 의미까지 같아지지 않는다.

**수정안**

기존 5/5 규칙은 최소 존재 판정으로 유지해도 된다. 아래 보조 판정 하나를 추가하는 것을 권한다.

\[
D_s^{\mathrm{rev}}
=R_s^{\mathrm{nc}}-R_s^{\mathrm{rand}}
\]

- bias 설정별로 5개 seed 각각의 차이와 비율을 보고한다.
- 4/5 이상에서 차이가 양수이고 평균 차이도 양수이면 `more reversals than matched-angle random rotations`로 기록한다.
- 0은 양수에 넣지 않는다.
- 판정이 성립해도 정확도 효용이나 최적 접근이라고 해석하지 않는다.

`other`는 규모를 읽는 기준으로 유지하는 편이 좋다. 다른 beat와의 각도까지 맞춘 대조가 아니므로 그보다 크거나 작다는 사실에 강한 판정을 부여하기 어렵다.

## P2-3. Q3는 일반 교란에 따른 margin 감소와 구별되지 않는다

**근거** — `entry_prereg.md:98–110,141`, `docs/MODI_PROJECT_LOG.md:24025,24129–24133,24172`.

N48에서 이미 이 문제를 보여 주는 결과가 있다.

| seed | 자기 과거 개입 Δmargin | 다른 표본 변화량 대조 Δmargin |
|---|---:|---:|
| 42 | −0.0185 | −0.0409 |
| 7 | −0.0176 | −0.0151 |
| 2026 | −0.0187 | −0.0200 |

다른 표본의 변화량에서도 세 seed 모두 margin이 감소했다.

초안 141행의 한계는 적절하다. 다만 rand의 margin을 단순히 나란히 보고하는 것보다 동일 beat와 source의 쌍별 차이를 등록하는 것이 유익하다.

\[
D_s^m=
\operatorname{mean}_{k,i}
\left[\Delta m_{\mathrm{nc},s,k,i}
-\Delta m_{\mathrm{rand},s,k,i}\right]
\]

현재 `rand`는 head별 각도와 norm을 맞추므로 유용한 대조다. 다만 위치·head 사이의 자연스러운 공동 변화 구조까지 보존하지 않는다.

**수정안**

- 동일 beat·source에서 nc와 rand의 margin 변화 차이를 구한다.
- source별 값과 seed별 평균, 부호를 보고한다.
- 가능하면 rand를 사전 고정한 여러 난수 draw로 반복한다.
- 양쪽 모두 비슷하게 감소하면 일반적인 query 교란 효과와 양립한다고 쓴다.

AA 빈 고리 2는 이번 실험으로 방향성 단서를 얻는 수준까지다. 정답에 유리한 선택적 접근을 확립하는 실험으로 분류하지 않는 것이 맞다.

## P2-4. `qang`과 `qnrel`이 모든 조건에서 raw 값을 반복한다

**근거** — `qint_eval.py:395–402,486–506,528–530`.

현재 `query_block(q,q2)`는 한 번만 계산한다. `pooled()`는 `cond`에 따라 score만 바꾸고 query 정보는 항상 같은 `p['q']`를 사용한다.

따라서 `readings.json`에서는 다음과 같은 문제가 생긴다.

- `nc.qnrel`에 raw query의 크기 변화가 기록된다.
- `other.qang`에 다른 beat와의 각도 대신 개입 query와의 각도가 기록된다.
- `rand.qang`은 실제 회전 결과를 직접 확인한 값이 아니다.

**수정안**

원본과 raw 사이의 query 측정값이라면 `raw_query_change`로 한 번만 저장한다. 또는 각 조건의 실제 query에 `query_block(q,qc)`를 적용한다.

후자를 권한다. nc·rand·other의 norm 오차를 함께 검증할 수 있다.

## P2-5. token 집합과 sham 검사가 초안 문구보다 약하다

**근거** — `entry_prereg.md:51,79–86`, `causal_eval.py:214–230,336–345`, `qint_eval.py:214–226,350–356,378–386,441`.

`tok_check`는 모든 beat에서 변화한 token의 **합집합**을 검사하고, 전혀 바뀌지 않은 beat 비율을 반환한다.

일반적으로 첫 beat에서 `{k−1}`, 다음 beat에서 `{k}`만 바뀌어도 합집합과 무변화율 검사는 통과한다. 이번 bump는 같은 16개 sample을 두 patch가 공유하므로 이러한 실패 가능성은 구조적으로 낮다. 그래도 초안이 해당 사실을 직접 확인한다고 선언했으므로 검사 자체를 일치시키는 것이 좋다.

또한 이번 `given=0` 검사는 q_bn 교체 경로의 자기 query 재주입이다. N48이 수행한 원래 raw token을 `NeoTok` 경로에 다시 넣는 별도의 sham 검사는 빠졌다.

**수정안**

- `[N,B]` 변경 마스크 전체를 기대 마스크와 직접 비교한다.
- `D=0`으로 `NeoTok` 경로를 통과시켜 원래 query·K/V·logit과 비교한다.
- `give` 경로에서도 K/V를 한 번 이상 직접 포착해 확인한다.
- BN running statistics의 실행 전후 동일성 검사를 추가하면 명시적인 고정 조건을 완성할 수 있다.

현재 모델 구조상 K/V가 query를 계산하기 전에 생성되며 block도 하나이므로, 주입이 K/V를 바꾸는 경로는 발견되지 않았다.

## P2-6. 시험의 수치 기대값은 독립적이지만 판정기 검증 범위가 좁다

**근거** — `test_qint_eval.py:33–84,87–134`.

손계산 tensor 시험은 좋다. 특히 순수 크기 변화, bias가 있는 역전, 동점, rand 재현성의 기대값은 판정기 결과를 그대로 읽어 만들지 않았다.

다만 합성 행은 다음 상수에 의존한다.

`Q.SKEYS`, `Q.QCOND`, `Q.PCOND`, `Q.NTOK`, `Q.SRC`, `Q.SEEDS`

또한 현재 fixture에서는 다음과 같은 불가능한 값이 허용된다.

- `rows=1`, `top1_n=10`
- `n_flip>0`, `flip=0`
- 모든 source가 동일한 `src` 객체를 공유
- 모든 조건과 두 family의 값이 동일

따라서 판정기가 실수로 `raw`나 `bump1`을 선택해도 시험이 통과할 수 있다. 현재 누락 시험은 `readings()`의 F seed 하나만 제거한다.

**추가할 독립 시험**

| 시험 | 기대 결과 |
|---|---|
| 동일한 비정규 단위벡터의 query·Z 각도 | 정확히 0 |
| bias가 있는 순수 배율 변화에 nc 적용 | reversal·top-1 변화 0 |
| 원래 비동점 → 새 동점 | reversal 0, newtie 1, 기존 유일 1위 상실 |
| 중심화 변화 있음, 순위 유지 | Q1 복합 기준 불통과, 중심화 변화는 양수 |
| 모든 margin 변화 0 | 반대 방향 판정 금지 |
| 4개 음수와 큰 양수 1개 | 부호 개수와 전체 평균 구분 |
| primary와 보조 family에 반대 결과 | primary만 주 판정 |
| raw·nc·rand에 서로 다른 값 | nc만 주 판정 |
| 서로 다른 source 길이와 유효 분모 | 손계산한 pooled rate와 일치 |
| 중첩 JSON 중복, 전체 key 누락·중복 | STOP |
| 잘못된 eval SHA, hash, 분모, M 영값 | STOP |
| `0.009`, `0.010`, `0.011` 경계 | 등록한 포함 규칙과 일치 |

여기서 schema 검사는 독립적인 완전한 20행 fixture를 만든 뒤 한 번에 한 필드만 변조하는 방식이 적절하다.

## P2-7. 실행 출처와 표본 수 검증을 강화해야 한다

**근거**

- `qint_eval.py:97–116,127–147,332–348`
- `cvp_eval.py:71–79,117–135`
- `scripts/qa19_qint_run.sh:5–24`
- `forecasting/summarize_qa16.py:120–165,278–309`

driver는 기존 결과 폴더를 거절하고, 시험 실패와 shard 실패를 요약 전에 전파한다. 이 부분은 적합하다.

그러나 `C.EVAL_SHA`는 현재 HEAD의 9자 해시다. 미커밋 변경과 미추적 평가 파일은 식별하지 못한다. driver에도 이전 실험에서 사용한 clean checkout 검사가 없다.

또한 `C.kv`는 중복 `key=value`를 마지막 값으로 덮어쓴다. qa16의 `strict_raw`는 이를 거절하고 등록된 저장 행 hash도 대조한다.

**수정안**

- driver 시작 시 등록 commit, 추적된 평가 코드, 관련 `.py`·`.sh`의 미커밋 변경을 확인한다.
- qa16의 저장 행 검증과 고정 hash를 재사용한다.
- 전체 test 길이 32,833, `RESULT.n_test`, subset 4,096, fit 8,192, 양의 유한한 σ를 확인한다.
- 20개 `config.pt`, `best+model.pt`가 모두 존재하는지 shard 실행 전에 점검한다.
- 셸의 `cd`, `mkdir`도 실패하면 즉시 중단하도록 한다.

현재 원격 파일이 사라졌다는 판단은 내릴 수 없다. 감사 환경에서 직접 접근할 수 없었던 14개의 경로를 실제 실행 환경에서 사전 확인해야 한다.

---

# 4. P3 — 사소한 수정

## P3-1. near-threshold의 적용 대상과 양끝 경계를 명시한다

**근거** — `entry_prereg.md:101`, `qint_eval.py:540–541`.

현재 코드는 Q1의 `cen`과 Q2의 `dz_rel`에만 표시한다. 이는 합리적이다.

다만 `abs(0.009 - 0.01) <= 0.001`은 실제 계산에서 거짓이 된다. 양끝 포함을 의도했다면 하한·상한을 명시적으로 비교한다.

등록 문장에 `0.009 ≤ x ≤ 0.011`인 두 연속 지표에만 적용한다고 적으면 된다. Q3의 0 기준에는 상대 ±10%가 정의되지 않는다.

## P3-2. lag 정정은 맞지만 출처 행 번호와 거리별 해석을 고친다

**근거** — `entry_prereg.md:6,53,109,142`, `model.py:692–715,1535–1547`, `기여별 데이터셋 감사 반영 재조사.md:140,246,332,401`.

이번 설계에서

\[
k\in\{1,\ldots,7\},\quad t\in\{k+1,\ldots,10\}
\]

이므로 \(t-k=1,\ldots,9\)이다. 정정은 맞다.

다만 보고서 140행에는 20개 checkpoint가 언급되지만 lag 22·44·69가 직접 결합되지는 않는다. 명시적인 오류는 246행과 401행이다. 332행은 긴 문맥에서 사용할 단일 branch의 잔존율 분석 지점이다.

또한 lag 1–3은 각각 source 7개가 기여하지만 lag 9에는 source 1개만 기여한다. 프로젝트 로그 24085행에 따르면 뒤 위치 7–10의 원신호 전부 0 비율은 54.5–94.4%다.

거리별 감소를 순수한 기억 감쇠로 해석하지 말고 lag별 source 수와 유효 분모를 함께 보고한다.

## P3-3. Q4 비율과 예측 동점의 용어를 정리한다

**근거** — `entry_prereg.md:106,119`, `qint_eval.py:542–544`, `causal_eval.py:249–256`, `cvp_eval.py:227`, `utils.py:342–347`.

`dz_rel(nc)/dz_rel(raw)`는 비선형 후속 계산을 포함한 두 개입 효과의 비율이다. 0.5–1.0이 나와도 전체 효과 중 방향 변화가 차지한 기여율이라고 해석할 수 없다. 특히 margin 비율은 분모가 0에 가까우면 불안정하다.

또한 전체 test 재현의 `get_pred`는 `topk(1)`이고 subset의 `pred_metrics`는 `argmax`다. logit 공동 1위에서 서로 다른 class를 선택할 수 있다.

두 비율의 분자·분모 및 부호를 함께 표시하고, 공동 1위가 없는 예측에서 발생한 flip 수도 보조 보고하기를 권한다.

---

# 5. 최종 해석 범위

### M을 점검으로만 사용하는 판단

**동의한다.**

`model.py:1592–1607`에서 M은 token을 batch 차원으로 옮겨 각각 1-step으로 처리한다. 현재 token 입력과 BN 통계가 같다면 뒤 query가 같아야 한다.

또한 `docs/MODI_PROJECT_LOG.md:25695–25704,26028–26038`에서 확인한 Neocortex 평균 발화율은 다음과 같다.

| 조건 | bias 끔 | bias 켬 |
|---|---:|---:|
| F | 8.52% | 5.90% |
| M | 0.28% | 0.28% |

M은 state 전달뿐 아니라 유효한 layer 계산도 변화시키는 조작이다. 이 진단에서 M을 경로 누출과 구현 오류를 찾는 음성 대조로 쓰는 판단은 정확하다.

### 이번 실험으로 주장할 수 있는 수준

| 주장 | 판정 |
|---|---|
| 과거 입력 개입이 이후 query 방향을 바꾼다 | 측정 가능 |
| 각 head의 norm을 유지해도 key 간 score 차이가 변한다 | 측정 가능 |
| 기존 비동점 key의 순위가 바뀐다 | 측정 가능 |
| 크기 통제 query를 주입하면 일부 예측이 바뀐다 | 측정 가능 |
| 정답 margin이 어느 방향으로 변하는지 관찰했다 | 측정 가능 |
| 상대 재가중 성분 자체가 예측 변화를 일으켰다 | 추가 개입 필요 |
| 실제 과거가 정답에 유리한 정보를 선택하게 한다 | 미확립 |
| carried state가 정확도를 높인다 | 미확립 |
| late fusion이나 analog recurrence보다 우수하다 | 이번 범위 밖 |

**AA의 빈 고리 1은 잘 설계된 직접 진단으로 접근하고 있다. 빈 고리 2는 정답 방향의 관측과 일반 교란 대조까지 진전시킬 수 있다. 빈 고리 3은 그대로 남는다.**

---

# 6. 등록 문서에 바로 넣을 수 있는 수정 문장

1. **Q1의 정의**

   > Q1은 head별 query norm을 복원한 뒤 key 간 score 차이가 변하는지, 기존 비동점 쌍의 순서가 역전되는지, 기존 유일 1위가 그 지위를 잃는지를 각각 측정한다. 세 조건의 동시 충족을 복합 판정으로 사용한다. 순위 역전이 관찰되지 않아도 상대 score 변화는 존재할 수 있다.

2. **크기 통제의 범위**

   > norm 통제는 q_bn 뒤 실제 query의 양의 배율 변화에 따른 효과를 제거한다. K가 관측하는 query 투영의 크기까지 고정하지는 않는다. bias를 켠 조건에서는 bias 포함 score와 내용 점수 γQKᵀ의 순위 변화를 구분해 보고한다.

3. **Q1·Q2의 관계**

   > Q1과 Q2는 동일한 norm 통제 query 개입에서 관측한 상대 score 변화와 예측 변화를 각각 판정한다. score 행평균의 변화도 Z에 기여할 수 있으므로, 두 판정의 동시 통과만으로 상대 재가중 성분의 예측 기여를 확정하지 않는다.

4. **Q3의 판정**

   > 정답 margin 변화는 개입 후 값에서 원래 값을 뺀 값이다. source 평균 변화가 음수인 seed와 양수인 seed를 각각 센다. 해당 방향이 5개 중 4개 이상일 때 그 방향을 보고한다. 정확히 0인 seed는 어느 방향에도 포함하지 않는다. 5개 seed의 산술평균은 별도로 보고한다.

5. **문턱과 일관성**

   > Q1과 Q2의 0.01은 각 지표에 적용하는 최소 존재 기준이다. 과제 효용이나 실질적인 효과 크기를 나타내는 기준은 아니다. 5/5와 4/5는 고정 test 표본에서의 학습 seed 일관성에 관한 운영 규칙이다. Q1의 cen과 Q2의 dz_rel이 각각 0.009 이상 0.011 이하이면 near threshold를 표시한다.

6. **M과 sham**

   > M에서는 뒤 query의 원소별 동일성을 확인하고, 동일한 query 및 Z의 각도는 정확히 0으로 정의한다. other를 제외한 모든 뒤 위치 변화 지표가 0인지 확인한다. 원래 token을 다시 넣는 sham과 원래 query를 다시 넣는 sham을 모두 수행한다. smoke와 본 실행에 동일한 검증 규칙을 적용한다.

7. **rand 보조 비교**

   > 동일한 beat·source에서 nc와 각도 일치 무작위 회전의 reversal rate 차이와 정답 margin 변화 차이를 보고한다. 이 대조는 query 교란의 일반적인 효과를 평가하는 데 사용한다. 위치와 head 사이의 자연스러운 공동 변화까지 일치시키지는 않는다.

8. **Q1 불통과 문장**

   > 등록한 상대 score 변화와 순위 변화의 복합 기준을 충족하지 못했다. 이 결과만으로 방향 효과의 부재나 순수한 크기 조절 기전을 결론 내리지 않는다.

9. **lag 정정**

   > 11개 token 중 마지막 직접 변경 token을 r로 정의하며, 이번 개입에서 관측 가능한 lag는 t−r = 1–9이다. lag 22·44·69는 긴 문맥에서 사용할 별도의 분석 지점이다. 거리별 source 구성과 현재 patch의 내용이 달라지므로 lag별 변화량을 단일 기억 감쇠율로 해석하지 않는다.

10. **8절의 영문 허용 문장 교체안**

   > In the trained models meeting the preregistered criteria, perturbing an earlier input segment changed pairwise attention-score differences and key rankings at later patches while preserving each query’s per-head norm. Injecting these norm-controlled queries also changed some predictions. In at least four of five seeds, the original queries yielded a larger mean correct-class margin than the perturbed queries. These observations do not isolate the predictive contribution of relative reweighting or establish a task-specific benefit of selective access.

**최종 권고는 P1을 수정하고 독립 회귀시험을 통과한 뒤 등록하는 것이다.** 기본적인 실험 구조를 폐기하거나 새로 학습할 이유는 없다.