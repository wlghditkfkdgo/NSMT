수정 후 승인

**P1 2건, P2 12건, P3 3건.** C-i의 기본 설계와 핵심 tensor 처리에는 재설계가 필요한 오류를 발견하지 못했다. 다만 J2 해석표가 실제 판정 규칙보다 강한 결론을 내리고, judge가 판정에 직접 사용되는 값의 모순을 허용한다. 이 두 문제는 등록 전에 해결해야 한다.

감사는 `in/`의 소스와 저장된 smoke JSON을 읽어 수행했다. Python AST parsing, `bash -n`, precheck 파일의 hash 및 JSON 내부 일관성 확인만 수행했다. 파일 생성·수정, 합성 test 실행, GPU 작업, 학습·평가는 하지 않았다. 실제 checkpoint, 원본 dataset, 저장 RESULT 파일, 등록 Git repository의 상태는 **미확인**이다.

---

## Q1. 설계 타당성

### 1. [P1] J2 `not shown`에서 connection-count sensitivity를 결론 내릴 수 없다

**근거** — `in/qa34_prereg_entry_draft.md:29–35,145–156,166–180`, `in/summarize_qa34.py:172–197,205–218`, `in/out_BP.md:1001–1010,1057–1062`

현재 판정표는 다음 두 추론을 허용한다.

- J1 drop + J2 not shown → `connection-count sensitivity, selectivity not shown`
- J1 drop + J2 lower → `selective future dependence`

첫 번째 추론에 논리적 문제가 있다. BP의 조건은 matched random도 비슷하게 하락하는 경우다. 현재 judge는 random 자체가 full보다 하락했는지조차 판정하지 않는다.

예를 들어 다음과 같은 5-seed 결과가 가능하다. 단위는 %p다.

| 비교 | seed별 차이 | 평균 | 판정 |
|---|---|---:|---|
| causal − full | −1, −1, −1, −1, −1 | −1 | drop shown |
| random − full | −2, −2, 0, +2, +2 | 0 | not shown |
| causal − random | +1, +1, −1, −3, −3 | −1 | not shown |

이 경우에도 현재 code는 connection-count sensitivity라고 쓴다. random의 평균 하락은 0이다.

두 번째 label도 미래 연결 제거가 세 random mask보다 더 해롭다는 관측을 넘어선다. 연결 수가 같아도 유지되는 key의 위치, 거리, 활성도, score와 current 분포가 다르다.

**수정안**

`in/summarize_qa34.py:189–197`과 초안 147–156행의 label을 다음처럼 바꾼다.

| J1 | J2 | 권장 label |
|---|---|---|
| drop shown | causal lower shown | `greater drop under causal than matched random masking` |
| drop shown | not shown | `causal drop shown, selectivity not shown` |
| drop shown | causal higher shown | `causal less harmful than matched random masking` |
| rise shown | 무관 | `causal mask raised the metric` |
| not shown | 무관 | `causal metric effect not shown` |
| withheld | 해당 조건 | `withheld (boundary)` |

추가로 `mean(random) − full`을 같은 5-seed 규칙으로 계산하여 보고한다. 이 값은 J1과 J2를 변경하지 않고도 산출할 수 있다.

두 조건에서 모두 하락하면 일반적인 연결 제거와 current scale 변화가 영향을 줬을 가능성을 논의할 수 있다. 두 하락이 비슷하다고 주장하려면 별도의 equivalence 기준이 필요하다.

초안 171행의 `about as much as`는 삭제해야 한다.

### 2. [P2] matched random mask 3개는 고정 대조로는 충분하지만 random mask 일반에 대한 결론에는 부족하다

**근거** — `in/causal_diag_qa34.py:274–285,438–442`, `in/qa34_prereg_entry_draft.md:80–82,257–261`, `in/smoke/mb_D_seed42.json:1`, `in/smoke/mb_F_seed42.json:1`

구현은 BP의 정의와 일치한다. row \(i\)에서 자기 자신과 나머지 중 \(i\)개를 비복원 추출한다. 같은 task의 F와 D에 mask를 공유하는 방식도 적절하다.

다만 다음 차이는 남는다.

- causal mask에서 column \(j\)의 사용 횟수는 \(N-j\)다.
- random mask에서 해당 횟수의 기댓값은 \(1+N/2-j/(N-1)\)이다.
- causal mask는 인접성과 prefix의 중첩 구조를 유지한다.
- random mask는 조용한 bin과 padding token을 포함하는 비율도 다르다.

저장된 MIT-BIH D smoke에서 random별 macro-F1은 0.83646, 0.84972, 0.89144다. 범위가 약 **5.50 %p**다. F에서도 약 1.84 %p다. 모두 주 판정 임계인 0.5 %p보다 크다. 전체 test에서의 변동폭은 **미확인**이다.

5개 학습 seed에 같은 mask를 공유하므로 mask 추출의 독립 반복 수는 3이다. 15가 아니다.

**수정안**

- 기존 3개 mask를 J2와 사전 예상 P2의 primary 조건으로 유지한다.
- `in/summarize_qa34.py:205–218,281–295`에 draw별 `causal − rand_r`, draw별 `rand_r − full`, 세 가지 leave-one-draw-out 평균을 추가한다.
- J2 결론에 `the three prespecified matched random masks`라는 범위를 붙인다.
- random mask 분포 일반에 관한 주장이 필요하면 추가 draw 수와 집계 방법을 등록 전에 고정하고 별도 sensitivity analysis로 구분한다.

추가로 연결 수에 따른 평균 current 변화만 더 직접적으로 보려면 다음 조건을 보고용으로 고려할 수 있다.

\[
Z_i^{\mathrm{expected}}
=Z_{ii}+\frac{i}{N-1}(Z_i^{\mathrm{full}}-Z_{ii}).
\]

여기서 \(Z_{ii}=A_{ii}v_i\)다. 이는 해당 random mask 분포에서 `attn_lif` 입력의 조건부 기댓값이다. LIF 이후 출력의 기댓값까지 같아지는 것은 아니다. 현재 C-i를 승인하는 데 이 추가 조건이 필수는 아니다.

### 3. [P2] suffix와 permutation에서 실제로 바뀐 token의 양을 기록해야 한다

**근거** — `in/causal_diag_qa34.py:288–305,330–342,480–519`, `in/train_shd_qa30.py:4–6`, `in/qa34_prereg_entry_draft.md:87–90,262–265`, `in/smoke/shd_F_seed42.json:1`, `in/smoke/mb_F_seed42.json:1`

derangement는 index가 달라지는 것만 보장한다. token 내용이 달라지는 것은 보장하지 않는다.

저장된 smoke에서 다음 현상이 확인된다.

| 조건 | F의 관측값 |
|---|---:|
| SHD perm99 평균 \(R_q\) | 2.8003 |
| SHD swap99 평균 \(R_q\) | 0 |
| SHD swap75 중앙값 \(R_q\) | 0.00081 |
| MIT-BIH swap10 중앙값 \(R_q\) | 0 |
| MIT-BIH causal suffix9 prediction flip | 0 |

SHD에서 짧은 sample이 zero padding된다는 점은 원본 training code에 명시돼 있다. 각 test sample의 실제 무음 구간 길이와 MIT-BIH 원본 beat의 zero padding 분포는 **미확인**이다.

**추측:** SHD perm99와 swap99의 큰 차이 중 상당 부분은 유효한 입력을 최근 위치로 이동시키는 효과와 긴 무음 구간의 재배치에서 발생했을 수 있다. 위 수치만으로 원인을 확정할 수 없다.

또한 raw input이 0인 token도 trained Linear와 BN을 통과하면 반드시 K/V spike가 0이 되는 것은 아니다.

**수정안**

`Probe.tok`의 330–342행에서 개입 전후 token을 비교하여 다음을 cut 또는 위치별로 집계한다.

- `changed_sample_fraction`
- `changed_token_fraction`
- 원본과 donor의 nonzero token 수
- perm 전후 마지막 nonzero predecessor와 \(d\) 사이의 거리
- suffix에서 실제 K/V가 달라진 sample 비율
- swap에서 교환된 두 token이 동일했던 sample 비율

기존 전체 sample 평균을 primary로 유지한다. 실제 token이 달라진 sample에 제한한 결과는 보고용으로 추가한다.

`swap`은 유용한 보조 조건이다. 다만 두 무음 token의 교환은 실질적인 순서 개입이 되지 않으므로, swap 결과가 작다는 사실만으로 장기 기억이나 근접 순서 민감성을 판단하지 않아야 한다.

### 4. [P2] MIT-BIH overlapping patch의 개입 단위와 시간적 의미를 더 명시해야 한다

**근거** — `in/model.py:698–724,1736–1752`, `in/causal_diag_qa34.py:330–342`, `in/qa34_prereg_entry_draft.md:83–90,175,265`, `in/out_BP.md:516,835`

MIT-BIH에서 token \(i\)는 기본 경로에서 raw sample \(16i\)부터 \(16i+31\)까지를 포함한다. 따라서 prefix의 마지막 token \(c-1\)과 donor의 첫 token \(c\)는 raw 시간축에서 16개 sample에 해당하는 영역이 중첩된다.

예를 들어 \(c=3\)이면 다음과 같다.

- 유지한 token 2는 원래 beat의 sample 32–63이다.
- donor token 3은 donor beat의 sample 48–79이다.

48–63에 대응하는 두 표현이 서로 다른 beat에서 온다. perm에서도 이웃 patch 사이의 공유 부분이 깨진다.

또한 모델이 추가하는 끝 padding은 `ReplicationPad1d`다. dataset에서 이미 들어 있는 zero padding과 구분해야 한다. 길이 187에서 마지막 token 10은 raw index 160–186과 복제된 마지막 값 5개를 사용한다.

**수정안**

초안 §4와 §12에 다음을 추가한다.

> All interventions operate on completed tokens. For MIT-BIH, overlapping patches can become mutually inconsistent after replacement or reordering. Token-level prefix invariance is evaluated at patch completion times.

현재 token-level 개입은 BP의 질문에 적절하다. raw ECG의 미래 내용 의존성까지 주장하려면 별도 조건으로 prefix 마지막 patch의 종료 시점 이후인 \(16c+16\)부터 raw suffix를 교체하고 다시 patching해야 한다. 이 조건은 현재 primary에 포함할 필요가 없다.

---

## Q2. 구현 정확성

핵심 forward 경로는 다음과 같이 확인했다.

| 항목 | 판정과 근거 |
|---|---|
| F `q_bn` | **정확.** `kv[0]`의 `[B,N,C]`를 `[B,C,N]`로 바꿔 BN에 입력한다. hook의 transpose로 `[B,N,C]`를 얻는다. `in/layers.py:300–302`, `in/causal_diag_qa34.py:320–321,346–348` |
| F 호출 횟수 | **정확.** `q_direct` 기본 경로에서 한 번 호출한 후 \(T_h\)로 expand한다. `in/model.py:1121–1127`, `in/layers.py:300–302` |
| D `q_lif` | **정확.** `[T_h,B,N,C]`의 query spike를 head 분할 전에 잡는다. `in/layers.py:303–309` |
| `k_lif`, `v_lif` | **정확.** `[T_h,B,N,C]`의 spike다. `in/layers.py:266–278,891–910` |
| `attn_lif` pre/post | **정확.** head를 합친 `[T_h,B,N,C]`의 current와 spike다. `in/layers.py:353,387–390` |
| `data_block[0]` | **정확.** IAND residual과 MLP가 끝난 block 출력 spike다. `in/model.py:385–392,400–414` |
| `_band` | **정확.** `[T_h,B,H,N,N]`의 score에 `[N,N]`을 broadcast하여 곱한다. `in/layers.py:316–331`, `in/causal_diag_qa34.py:355–364,379–381` |
| MIT-BIH override | **정확.** `OR.build`의 `m=body`이며 `hippo_ssa` 또는 `hippo_xattn`에서 `_tokens_mc`를 호출한다. `in/order_eval_rand.py:126–145`, `in/model.py:1607–1619` |
| SHD override | **정확.** `load_selected`가 반환한 모델 자체를 `body`로 사용한다. `in/train_shd_qa30.py:327–345`, `in/causal_diag_qa34.py:235–240` |
| donor 차원 | **정확.** MIT-BIH `[B,L]→[B,1,L]`, SHD `[B,700,100]` 유지. `in/causal_diag_qa34.py:243–258,334–339`, `in/rhythm_data.py:127–133` |
| token 축 | **정확.** hippocampus dim 2, Neocortex dim 0이다. `in/model.py:1744–1752`, `in/causal_diag_qa34.py:338–342` |
| permutation 방향 | **정확.** 새 위치 \(i\)에 원래 `idx[i]`를 놓으므로 K/V를 `[:, :, idx]`와 비교하는 방향이 맞다. `in/causal_diag_qa34.py:341–342,497–501` |
| \(R_q\) 위치 | **정확.** F `[:,dd]`, D `[:,:,dd]` 후 `[B,T_h*C]`로 펼친다. `in/causal_diag_qa34.py:502–512` |
| 미래 current 분해 | **정확.** 같은 Q/K/V, `attn_bn=None`, `kv_cat=False` 조건에서 `attn_lif` 이전에 성립한다. `in/layers.py:316–353,387–390`, `in/causal_diag_qa34.py:201–205,470–479` |

F의 마지막 soma reset 전 membrane을 사용하는 경로도 `in/model.py:501–520,622–634,1828–1832`와 `in/layers.py:599–622`에 부합한다. 다만 `neurons.py` 내부의 `analog='pre'` 계산 자체는 제공되지 않아 **미확인**이다.

### 5. [P2] 실제 모델과 개입 경로를 보증하는 gate가 부족하다

**근거** — `in/causal_diag_qa34.py:195–221,318–364,376–393`, `in/train_shd_qa30.py:94–177,327–345`, `in/model.py:1052–1055,1182–1191,1205–1216,1339–1365`

`check_built`가 현재 확인하는 내용은 상당히 좋다. 그러나 다음 설정은 직접 확인하지 않는다.

- `head_pool == 'mean'`
- MIT-BIH patch 32, stride 16, 오른쪽 replication padding
- SHD patch 1, stride 1, padding 없음
- `neuron_all == 'lif'`, population LIF 설정
- F의 `neo_query_u0`, `neo_trep`, `neo_bidir_merge`, `neo_mtq`
- 실제 SSA의 `q_from_kv`, `k_from_kv`, `q_form`, `k_mem`, `late_fuse`
- `attn_scale_mult`
- 모든 BN의 eval 상태와 running statistics 존재

특히 `load_selected`는 strict load와 linrec 확인을 수행하지만 `check_model`을 호출하지 않는다.

또한 `_tokens_mc` override의 실제 호출 횟수는 확인하지 않는다. suffix 개입이 실수로 빠진 경우 prefix 불변성 gate가 모두 통과할 수 있다.

**수정안**

- `in/causal_diag_qa34.py:236–240`에서 SHD에 `TS.check_model(a, m, mdl, built=False)`를 추가한다.
- 201–221행에서 위 설정과 task별 patch, stride, channel, head 수를 명시적으로 검사한다.
- `Probe`에 `ntok` counter를 추가하여 모든 forward에서 원본 입력에 대한 wrapper 호출이 정확히 한 번인지 검사한다. donor를 만드는 `orig(dx)`는 별도로 센다.
- 389행 앞에서 `set(pr.cap) == {'q','k','v','Z','S','B'}` 및 각 shape를 확인한다.
- D의 q와 양 모델의 K/V/S/B가 실제 0/1 tensor인지 검사한다.
- plain과 full의 logits 외에도 Q/K/V/Z/S/B의 일치를 확인한다.

`orig(dx)`가 `body.org_x`를 donor 값으로 덮어쓰는 부수 효과도 있다. 현재 testing 경로에서는 `_testing`이 이를 사용하지 않아 결과 오류는 발견되지 않았다. `in/model.py:1747–1750,1971–1976` 참조. 향후 경로 변화에 대비해 donor token 생성 뒤 원래 `org_x`를 복원하는 편이 안전하다.

### 6. [P2] 저장 평가와 prediction 산출 경로가 완전히 같지는 않다

**근거** — `in/causal_diag_qa34.py:405–416,494,519,528–540`, `in/order_eval_rand.py:180–191`, `in/cvp_eval.py:207–235`, `in/causal_eval.py:243–254`, `in/rhythm_eval.py:30–50,67–82`, `in/train_shd_qa30.py:269–278`

**MIT-BIH**

현재 전체 test의 `multiclass_f1_score(..., num_classes=5, average='macro')` 계산은 올바르며 기존 `causal_eval.py`와 같다. 하지만 `order_eval_rand.py`와 `cvp_eval.py`는 `utils.get_pred`와 GPU의 `MulticlassF1Score.update`를 사용한다.

`utils.get_pred`의 구현은 **미확인**이다. 따라서 저장 run과 완전히 동일한 prediction 처리라는 표현까지는 확인할 수 없다.

**SHD**

입력 transpose, sample 순서와 `rhythm_eval.metrics` 사용은 적절하다. 다만 저장 경로는 GPU에서 batch별 float32 softmax를 계산하고 CPU로 옮긴다. qa34는 logits를 CPU에 모은 뒤 CPU softmax를 계산한다. suffix·perm은 softmax 없이 GPU logits의 argmax를 사용한다.

통상 같은 argmax를 주지만 근접한 값의 반올림과 tie 처리에서 차이가 발생할 수 있다. 실제 발생 여부는 **미확인**이다.

전체 SHD gate에는 정확한 정답 수, probability 차이, argmax, units, Y, 파일 hash가 모두 포함되고 있어 강한 편이다. `1e-6`을 완화할 이유가 없다.

**수정안**

- MIT-BIH는 `get_pred`를 공통으로 사용하거나 `get_pred(z)`와 `z.argmax(1)`의 일치 gate를 추가한다.
- SHD는 저장 경로와 같이 GPU에서 `torch.softmax(z.float(), dim=1)`을 계산한 뒤 probability를 수집한다. 모든 prediction flip에도 같은 prediction 함수를 사용한다.
- 532–536행에서 저장 probability와 재계산 probability 양쪽의 `[2264,20]`, 유한성, 비음수성, row sum을 검사한다. `TS.check_probs`를 재사용할 수 있다.
- `P_max_abs`, `argmax_mismatch_count`, `test_probs_sha256` 실제값을 행에 남긴다.
- SHD의 보고용 macro-F1도 저장값과 비교한다.

---

## Q3. gate · judge · 판정 규칙

### 7. [P1] judge가 실제 판정값과 gate의 모순을 허용한다

**근거** — `in/summarize_qa34.py:68–97,104–164,219–258`, `in/test_summarize_qa34.py:54–82,126–149,206–246`

이 package에서 가장 직접적인 fail-closed 문제다.

현재 judge는 gate 이름의 정확한 집합과 `is True`를 검사한다. 누락·추가·False gate는 정상적으로 거부한다. 그러나 gate가 True인 행의 내부 수치가 그 gate와 일치하는지 확인하지 않는다.

실제로 합성 test의 정상 입력 자체에 다음 값들이 있다.

| 정상 test fixture의 값 | 모순 |
|---|---|
| D `z_rel.max = 0.1` | D gate 허용값 \(10^{-5}\)의 10,000배 |
| D `pred_flip = 0.01` | 표방하는 D 불변성과 모순 |
| `rq.n = 10` | 전체 test sample 수와 불일치 |
| `perm_index = identity` | derangement와 swap 모두 수행되지 않음 |
| `donor_sha256 = 'dd'` | SHA-256 형식이 아님 |
| MIT-BIH `correct=32000, acc=0.98` | \(32000/32833\)과 불일치 |
| full `pred_flip=100` | 자기 자신과 비교한 flip이 0이 아님 |
| full `attn_flip=0.01` | 자기 자신과 비교한 flip이 0이 아님 |

이 입력은 test 127–128행에서 정상 통과를 기대한다. 따라서 57 PASS가 위 무결성을 보증하지 않는다.

더 중요한 것은 F의 `perm*.rq.mean`만 변경해도 J4가 달라질 수 있다는 점이다. MIT-BIH causal F1을 범위 밖 float로 바꾸는 경우도 현재 type 검사만 통과한다.

**수정안**

`in/summarize_qa34.py:104–164`의 `load`에 다음 검사를 추가한다.

1. 최상위와 모든 중첩 객체의 정확한 field 집합, type, 범위.
2. `0 <= correct <= n`, 양 task 모두 `acc == correct/n`, metric과 비율은 `[0,1]`.
3. `pred_flip`은 조건별 `[0,n]` 정수, full의 모든 flip은 0.
4. `rq`, `rq_other`, `z_rel`의 `n == NTEST[t]`, 비음수, `p10 <= median <= p90 <= max`, `mean <= max`.
5. D의 모든 perm·swap에서 `rq.max == 0`, `z_rel.max <= TOL_DINV`.
6. causal suffix의 실제 `z_maxabs`와 허용값 검사 및 prefix spike flip 검사.
7. `future_pair_fraction == (N-1)/(2*N)`을 독립 계산.
8. `cond`, `stored_dir`, `stored_sha`, backend와 등록 조건 일치.
9. `json.load(..., object_pairs_hook=...)`에서 중복 JSON key 거부. 현재는 중복 key의 마지막 값이 살아남는다.
10. 정의되지 않은 수치에 대한 명시적 처리. `finite()`가 문자열·`None`·bool을 허용하므로 수치 field는 별도 type 검사가 필요하다.

또한 `stored_metric`은 행 안에서 가져온다. full, plain, stored_metric을 함께 바꾸면 재현 검사가 무력화된다. 등록 시 독립적으로 고정한 stored metric manifest 또는 기존 RESULT parser에서 기준값을 다시 읽어 비교해야 한다.

`test_summarize_qa34.py:54–82`의 fixture를 먼저 유효한 값으로 고치고, 위 모순 하나씩을 STOP test로 옮긴다.

단, schema만으로 범위 안의 임의 수치 변경까지 모두 탐지할 수는 없다. 그 문제는 14번의 생성 직후 hash 고정과 함께 해결해야 한다.

### 8. [P2] mask·permutation·donor의 등록값 일치를 검사하지 않는다

**근거** — `in/summarize_qa34.py:147–163`, `in/causal_diag_qa34.py:274–305,576–578`, `in/test_summarize_qa34.py:80–82,230–236`

현재 judge가 하는 검사는 row 합, 대각, task 내부 checkpoint 간 동일성이다.

다음 변조는 모든 checkpoint에 동일하게 적용하면 통과할 수 있다.

- random mask 세 개를 모두 causal mask로 교체
- 같은 random mask를 세 번 복제
- binary가 아닌 원소로 row 합 유지
- row 길이를 늘리고 0을 추가
- 모든 permutation을 identity로 교체
- 모든 donor hash를 같은 잘못된 문자열로 교체

다른 task의 원래 mask를 그대로 대입하면 N이 달라 일반적으로 거부된다. 하지만 task에 맞는 shape로 변형된 잘못된 mask나 같은 N의 다른 seed에서 만들어진 mask를 일관되게 사용하는 경우는 막지 못한다.

저장 smoke 네 행을 직접 대조한 결과 task 안에서 mask, permutation, donor hash는 일치했고, 실제 mask와 permutation의 구조도 정상이다.

**수정안**

등록 전에 task별 canonical mask, permutation, donor hash를 고정한다. judge가 표준 library만 사용해야 하므로 canonical JSON의 SHA-256을 pin하는 방법이 적합하다.

저장 smoke에서 `json.dumps(x, sort_keys=True, separators=(',', ':')).encode()`로 계산한 값의 앞 12자리는 다음과 같다.

| task | masks | perm_index | donor_sha256 |
|---|---|---|---|
| MIT-BIH | `bf3883d18644` | `7fe3fd590178` | `6366478d2384` |
| SHD | `a12ba97f58cf` | `d0f7a054ab3c` | `b31db7e6d0bc` |

근거는 `in/smoke/mb_F_seed42.json:1`, `in/smoke/mb_D_seed42.json:1`, `in/smoke/shd_F_seed42.json:1`, `in/smoke/shd_D_seed42.json:1`이다.

실제 code에는 전체 64자리 값을 고정한다. 추가로 다음 구조 검사도 둔다.

- 정확한 `N×N` binary integer mask, 대각 1, row별 합, causal과 다름, draw 사이 중복 없음.
- `perm`의 `idx[:d]`가 정확한 derangement이고 `idx[d:]`는 identity.
- `swap`은 정확히 두 지정 위치만 교환.

### 9. [P2] causal suffix gate의 허용 오차와 검사 대상이 불충분하다

**근거** — `in/causal_diag_qa34.py:448–450,481–494,541–550`, `in/out_BP.md:552–562,1059–1062`, `in/smoke/mb_F_seed42.json:1`, `in/smoke/shd_F_seed42.json:1`

BP가 요구한 prefix 비교를 `attn_lif` 이전 current와 이후 spike, block spike로 수행하는 것은 **충분하다**. 별도의 prefix logit은 필수가 아니다.

그러나 현재 gate는 prefix query와 current만 확인한다. spike와 block 출력은 측정만 한다.

또한 491행의 `zmax`는 prefix로 제한되지 않는다.

```python
float(c0['Z'].abs().max())
```

모든 위치와 batch에 걸친 최대값이 허용 오차를 결정한다. MIT-BIH F smoke의 `z_max≈60.94`에서는 약 \(6.19\times10^{-4}\)까지 허용한다. 개별 prefix의 작은 current 변화를 숨길 수 있다.

F와 D 모두 저장 smoke에서 causal suffix의 prefix current와 spike 변화는 정확히 0이었다.

**수정안**

- 491행을 `c0['Z'][:, :, :c].abs().max()`로 바꾼다.
- 가급적 batch별 또는 원소별 허용 오차로 검사한다.
- 현재처럼 계산 순서와 shape가 같은 causal suffix에서는 `torch.equal`을 우선 사용하고 허용 오차가 필요한 경우만 사전에 수치 기준을 명시한다.
- 다음 gate를 추가한다.

```python
gate[f'suffix{c}_causal_prefix_S'] = u['sflip'] == 0
gate[f'suffix{c}_causal_prefix_B'] = u['bflip'] == 0
```

- full과 causal 양쪽에서 prefix K/V가 원본과 정확히 같은지도 확인한다.
- 실제 suffix가 donor token과 같고 양 경로에 동일하게 적용됐는지 확인한다.

full suffix에서 prefix current 변화가 관측되면 해당 중간 표현이 미래 내용에 의존한다는 직접적 근거가 된다. 전체 sequence prediction의 변화는 이 결론의 필수 조건이 아니다.

### 10. [P2] D의 permutation 불변성을 실제 출력까지 검사해야 한다

**근거** — `in/model.py:385–392,1536–1546,1971–1976`, `in/layers.py:625–635`, `in/causal_diag_qa34.py:497–519,545–550`, `in/out_BP.md:779–835`

bias와 position embedding이 없는 full attention에서 D는 완성된 token의 permutation에 equivariant하다. mean pooling 후 prediction은 invariant하다.

현재 검사는 다음에 그친다.

- 모든 위치 K/V의 재배열
- 위치 \(d\)의 query 불변
- 위치 \(d\)의 current 상대 변화 \(10^{-5}\) 이하

따라서 다른 위치의 D 출력이 잘못 바뀌거나 D의 prediction이 뒤집혀도 gate가 통과할 수 있다.

**수정안**

`in/causal_diag_qa34.py:500–519`에서 D에 다음 검사를 추가한다.

- 모든 위치의 q가 원래 q의 `idx` 재배열과 같은지 확인.
- 모든 위치의 Z를 원래 Z의 `idx` 재배열과 비교.
- S와 B도 같은 재배열과 비교.
- prediction flip 수가 0인지 확인.

`TOL_DINV=1e-5` 자체는 합산 순서에 따른 floating-point 오차를 고려하면 합리적이다. 다만 상대 오차만 사용하면 원본 Z norm이 0에 가까울 때 과도하게 엄격해진다. 최대 절대 오차도 기록하고, 0인 경우의 규칙을 명시한다.

실수 연산에서의 구조적 불변성과 floating-point 구현에서의 불변성은 구분해야 한다. spike threshold 근처에서 수치 차이가 실제 spike flip으로 이어지면 이를 숨기지 말고 STOP 후 원인을 조사하는 규칙이 적절하다.

F의 전체 prediction flip은 \(d\) 위치 query 변화의 효과만을 나타내지 않는다. 다른 위치의 query와 출력도 함께 변한다.

### 11. [P2] 미래 score와 current 비중의 기준값·분모 정의를 보완해야 한다

**근거** — `in/causal_diag_qa34.py:355–364,474–479,567–575`, `in/summarize_qa34.py:245,293–306`, `in/out_BP.md:522–550`, `in/smoke/shd_D_seed42.json:1`

미래 score의 전체 합의 비와 미래 current 분해 구현은 올바르다. 다만 보고 방식에 세 문제가 있다.

**① 미래 pair 비율은 기하학적 기준값이다.**

\[
\frac{N-1}{2N}
\]

은 모든 pair에 같은 크기의 score가 주어졌을 때의 기준이다. D의 구조적 permutation invariance가 이 값 근처의 미래 score 비중을 보장하지 않는다. diagonal score, token 활성도, 시간에 따른 입력 분포가 다르기 때문이다.

D에서도 \(W_Q\)와 \(W_K\)가 다르므로 \(A_{ij}=A_{ji}\)가 일반적으로 성립하지 않는다.

**② `row_mean`은 전체 row 평균이 아니다.**

477–479행은 양쪽 norm이 모두 0인 row를 제외한다. SHD D smoke는 총 \(4\times64\times100=25,600\)개 중 21,685개만 사용한다. **3,915개, 약 15.29%가 제외**된다.

**③ 정의되지 않은 suffix 상대 변화를 0으로 출력한다.**

`in/summarize_qa34.py:305`의 `z_rel or 0.`은 기준 norm이 0인 경우를 변화 없음으로 처리한다.

**수정안**

- `future_pair_fraction`을 `uniform-pair reference`로 설명한다.
- 가능하면 diagonal score 비중과 off-diagonal 중 미래 score 비중을 추가한다.
- `row_mean`을 `nonzero_row_mean`으로 명시하고 `rows_total`, `rows_used`, `zero_row_fraction`을 기록한다.
- 분모가 0인 값은 `undefined`와 해당 개수를 표시한다. 판정에 사용하는 값이면 STOP한다.
- current 비중은 두 성분의 norm에 기반한 상대 크기다. F에서 signed contribution의 상쇄가 있으므로 full current 또는 task 기여의 비율로 표현하지 않는다.

### 12. [P2] \(R_q\)의 수치 안정성과 상대 기준을 명시해야 한다

**근거** — `in/causal_diag_qa34.py:502–516,555–558`, `in/summarize_qa34.py:219–228`, `in/predictions_qa34.md:11`, `in/qa34_prereg_entry_draft.md:158–165,218–232`

J4의 계산은 초안과 일치한다.

\[
v_s=\frac14\sum_{d\in D}
\frac1n\sum_{b=1}^{n}
\frac{\|q'_{b,d}-q_{b,d}\|_2}
{\|q_{b,d}\|_2+10^{-12}}.
\]

5/5에서 \(v_s\ge0.05\)라는 기준과 경계 보류도 구현됐다.

하지만 0.05는 실질적인 task 효과를 의미하는 기준이 아니다. BP도 이 임계값을 제안하지 않았다. BP가 제안한 것은 상대 변화량 자체다.

`R_q_other`의 구현은 같은 batch에서 한 칸 circular shift한 sample과 비교한다. 현재 token 내용까지 달라지며, dataset 순서와 batch 경계의 영향을 받는다. matched null로 해석할 수 없다.

실제로 SHD D smoke의 `perm99.rq_other.mean`은 0이다. `R_q/R_q_other`를 항상 정의할 수도 없다. `in/smoke/shd_D_seed42.json:1` 참조.

**수정안**

- smoke 전 정한 J4와 0.05를 그대로 유지한다. smoke를 본 뒤 새 primary threshold로 교체하지 않는다.
- J4를 `prespecified demonstration of query order sensitivity`로 한정한다.
- 각 위치에서 원본 query norm의 평균, 중앙값, p10, minimum, zero count와 절대 변화량을 추가한다.
- \(R_q\)의 중앙값, p10, p90, `frac_ge_005`를 summary에도 출력한다.
- `R_q_other`는 descriptive reference로 유지한다. 필요하면 등록된 전체 test derangement를 이용한 표본 간 비교를 추가한다.

상대 기준을 추가 primary로 요구할 필요는 없다. 자연스러운 입력 변동 대비 크기나 학습을 통해 획득한 order sensitivity까지 주장하려면 별도 대조 설계가 필요하다.

### 13. [P2] P1–P7의 채점 단위, 경계 처리, P4 자동 정답을 수정해야 한다

**근거** — `in/predictions_qa34.md:7–15`, `in/qa34_prereg_entry_draft.md:182–193`, `in/summarize_qa34.py:172–182,232–259,322–329,362`

5-seed 평균과 sign 규칙은 BP의 공통 규칙에 맞는다. SHD에서 `Fraction`을 유지하는 점도 적절하다.

사전 예상 채점에는 다음 차이가 있다.

| 예상 | 감사 결과 |
|---|---|
| P1 | 네 칸 모두 drop이라는 전체 채점은 맞다. 칸별 정답 여부도 별도 출력해야 한다. |
| P2 | 원문은 칸별 채점인데 code는 네 칸 동시 성공을 한 개의 점수로 계산한다. |
| P3 | 원문은 task별 채점인데 code는 두 task 동시 성공만 점수화한다. |
| P4 | gate가 실패하면 judge에 도달할 수 없어 항상 `True`다. |
| P5 | ±10 %p와 10/10 조건은 맞다. 기준값을 행에서 신뢰하지 말고 N에서 재계산해야 한다. |
| P6 | 칸별 평균 계산 취지는 맞다. 전체 성공만 채점하며 floating-point 경계 오류가 있다. |
| P7 | D의 causal과 세 random 각각이 full보다 낮아야 한다는 해석은 초안과 일치한다. F를 채점하지 않는 것도 맞다. |

P6의 구체적인 경계 사례가 있다. SHD flip 수가 `[219,231,232,223,227]`이면 합은 1,132이며 정확히 10%다. 현재 계산 순서를 적용한 일반적인 float 연산에서는 `0.10000000000000002`가 되어 `> 0.10`을 통과한다.

**수정안**

- 250–252행에서 정수 비교를 사용한다.

```python
total = sum(R[(t, m, s)]['pred_flip']['causal'] for s in SEEDS)
ok = total * (100 if t == 'mb' else 10) > 5 * NTEST[t]
```

- P1은 칸별과 전체, P2·P6은 칸별, P3은 task별 정답을 명시적으로 저장한다.
- P4는 `passed prerequisite`로 분리한다. 실패한 경우에는 해당 checkpoint의 실패 기록에 남긴다. 성공한 judge의 정답 수에 자동 포함하지 않는다.
- `withheld`는 별도 상태로 채점한다. 원래 등록 규칙상 판정 보류인 값을 자동 오답 처리하지 않는다.
- 362행의 단순 `right / 7` 출력은 삭제하거나 별도의 전체 conjunction 통계임을 명시한다.

사전 예상 원문은 보존하고 등록 항목에 채점 구현의 수정 사유를 기록하면 된다.

---

## Q4. 해석과 문장

### 14. [P2] 허용 문장에 fixed-weight intervention의 식별 범위를 반영해야 한다

**근거** — `in/qa34_prereg_entry_draft.md:5–8,168–180,256–271`, `in/out_BP.md:550–562,585–595,835–862,1057–1092`, `in/log_discussion_0443.md:83–90,109–114`

초안 §7의 금지 문장과 §12의 한계는 대체로 타당하다. 다만 J2 label과의 충돌, D의 불변성 범위, F − D 비교의 의미를 더 명확히 해야 한다.

**수정안**

결과에 따라 아래 문장을 사용한다.

| 결과 | 권장 문장 |
|---|---|
| J1 drop | “On the stored checkpoints, removing future attention connections at evaluation reduced macro-F1/accuracy by … percentage points. This intervention also changes the distribution of attention currents and firing rates.” |
| J2 not shown | “The difference between causal masking and the three prespecified matched random masks did not meet the five-seed criterion.” |
| J2 lower | “Causal masking produced a greater metric drop than the three prespecified random masks with matched row-wise connection counts.” |
| J4 shown | “With the current token and its position fixed, reordering preceding tokens changed F’s graded queries. This establishes order sensitivity of the query under the tested interventions.” |
| full suffix에서 prefix 변화 | “Replacing suffix tokens changed prefix attention currents under full attention.” |
| D 불변성 | “With positional encoding disabled, the full-attention D encoder is token-permutation equivariant, and mean pooling makes its prediction invariant to token permutations.” |

다음 사항도 명시한다.

- J1 drop에서 미래 내용 이용과 distribution shift의 영향을 분리할 수 없다.
- J2 not shown에서 연결 수가 하락의 원인이라는 결론도, 두 mask가 동등하다는 결론도 나오지 않는다.
- J4 shown에서 절대 위치 학습, 장기 기억의 유용성, task 기여는 확인되지 않는다.
- D의 불변성은 full attention에서 완성된 token의 순서에 대한 성질이다. raw ECG patch 내부 sample 순서까지 포함하지 않는다.
- scheduled causal mask 자체가 위치별 연결 구조를 추가하므로 D의 causal 조건에는 full 조건의 permutation invariance를 그대로 적용할 수 없다.

**F − D 비교 범위**

`in/summarize_qa34.py:228,319–321`의 J1 차이 비교는 descriptive report로 적절하다.

허용 범위는 다음 정도다.

> “The observed change under causal masking was … percentage points larger in F than in D across the five stored seeds.”

F의 memory가 미래 attention을 대체했다거나, F가 D보다 causal하게 동작한다거나, F의 성능 이득이 과거 기억에서 발생했다고 결론 내릴 수 없다. F와 D는 독립 학습됐으며 query의 형태, 부호, scale과 firing 특성도 다르다.

---

## Q5. driver · 재현성

### 15. [P2] 등록 commit과 실행 code의 동일성 확인을 강화해야 한다

**근거** — `in/causal_diag_qa34.py:62–71,128–154,224–240,261–266`, `in/qa34_driver.sh:83–98,124–135,138,154`, `in/summarize_qa34.py:332–357`, `in/qa34_prereg_entry_draft.md:37–40`, `in/summarize_qa16.py:456–470`

공식 driver 경로의 `clean()`은 평가 script의 자체 검사보다 강하다. `nsmt_flif_v1`과 `scripts`의 tracked 변경 및 지정된 untracked code 확장자를 확인하고, pool 전후와 judge 후에 반복한다. 이 구조는 유지할 가치가 있다.

다만 다음 문제가 남는다.

- 평가 script의 `require_registered()`는 classification 아래 `.py/.sh`만 검사한다. 직접 import하는 forecasting의 `summarize_qa16.py`는 자체 검사 범위 밖이다.
- judge의 등록 모드는 HEAD와 tag만 확인하며 clean 상태를 검사하지 않는다.
- `--no-git`에서도 기본 출력 경로를 사용할 수 있다.
- Python에서는 9자리 short SHA를 저장한다.
- `PY`를 환경변수로 바꿀 수 있으며, 실행 환경 정보에 대한 검증은 없다.
- `head_ok`는 매번 현재 HEAD와 현재 tag를 비교한다. 시작 시점 commit을 별도로 고정하지 않는다.

**수정안**

1. driver 시작 시 `refs/tags/...^{commit}`의 full SHA를 고정하고 이후 HEAD와 tag 양쪽을 이 값과 비교한다.
2. eval과 judge도 full SHA를 사용한다.
3. 공식 실행의 clean 검사 범위를 일치시키고, `--no-git`에서는 공식 rows 및 output 경로를 거부한다.
4. `PY` override는 dry check 전용 모드로 분리한다. 등록 모드에서는 Python 실제 경로와 버전을 검사하고 backend를 기록한다.
5. 등록 실행에서 `CE.BACKEND`, 실제 cuDNN 설정, `CUBLAS_WORKSPACE_CONFIG`를 비교한다. `in/causal_eval.py:56–60`에서 설정하는 `cudnn.deterministic=True`와 전체 deterministic algorithms 사용 여부를 구분해 기록한다.

**부모 commit이 `e6169f471`이 아닐 경우**

초안 39–40행의 `git diff --name-only` 기록만으로는 부족하다. full 재현은 변경된 code에서 plain과 full이 같이 달라지는 경우나 개입 경로만 변한 경우를 검출하지 못한다.

등록 전에 다음을 추가한다.

- Git repository 최상위에서 기준 commit과 실제 부모 commit의 path 및 내용 diff를 확인한다.
- `model.py`, `layers.py`, `neurons.py`, `load_model.py`, `config.py`, dataset loader, `train_shd_qa30.py`, 기존 평가 helper의 변경을 분류한다.
- `ssa_pe=0`, `T_h=4`, `q_direct`, `k_mem=none`, `attn_window=0`, linrec 및 기존 checkpoint config의 기본값 처리 경로를 확인한다.
- 변경이 개입 경로에 닿으면 기존 smoke와 같은 입력에 대해 양 revision의 token, Q/K/V, Z/S/B, logits, 개입 결과를 대조한다. 기존에 공개한 smoke 범위만 사용하는 것이 적절하다.
- 동일성을 확립하기 어렵다면 qa34를 `e6169f471`에서 분기하여 등록한다.

실제 qa33 변경 내용은 **미확인**이다.

### 16. [P2] driver의 STOP 동작과 결과 파일 무결성 보장이 초안보다 약하다

**근거** — `in/qa34_driver.sh:25–39,43–81,105–125,128–160`, `in/causal_diag_qa34.py:602–613`, `in/qa34_prereg_entry_draft.md:234–252`

#### 16-a. queue와 동시 실행

정상적인 한 driver 안에서는 같은 checkpoint를 두 worker가 동시에 실행할 경로를 발견하지 못했다.

- `flock 8`이 동일 worktree의 두 driver를 차단한다.
- `flock 9` 아래에서 queue의 한 줄을 선택하고 삭제한다.
- 초기 `--list` 비교와 종료 후 정확히 한 번 실행됐는지의 비교가 있다.
- worker별 `wait` 결과도 수집한다.

그러나 lock은 해당 worktree에 한정된다. 다른 worktree의 driver나 직접 실행한 `--key`는 같은 checkpoint를 동시에 평가할 수 있다.

특히 `causal_diag_qa34.py:605–612`의 `exists` 검사와 `.tmp` 생성 사이에는 경쟁 조건이 있다. 동일 출력 경로에 두 process가 진입하면 한쪽 결과를 덮어쓸 가능성이 있다.

**수정안** — 등록 실험의 중복 실행 자체를 막으려면 공통 lock 경로를 사용한다. 각 key에는 배타적 claim 파일 또는 per-key nonblocking lock을 두고, 임시 파일명은 process별로 고유하게 만든다. 최종 결과도 기존 파일을 덮어쓰지 않는 방식으로 게시한다.

#### 16-b. job 실패 후에도 새 job이 실행된다

74–76행에서 job이 실패해도 rc만 기록하고 다음 dequeue로 진행한다. 종료 시 judge는 차단되지만, 초안 250행의 “STOP이 하나라도 나면 driver가 끝난다”와 다르다.

**수정안** — job rc가 0이 아니면 queue lock 안에서 공통 STOP marker를 생성한다. 다음 dequeue는 이 marker를 먼저 확인한다. 이미 실행 중인 job의 종료와 rc는 수집하고 judge는 실행하지 않는다.

현재처럼 끝까지 모든 job을 수행하려면 초안의 실패 규칙을 그 동작에 맞춰 바꿔야 한다.

#### 16-c. 자원 확인 실패와 실제 자원 부족이 구분되지 않는다

108–121행에서 `nvidia-smi` 실행 실패도 G4 자원 부족과 같은 return code를 낸다. 그러면 다른 GPU 하나에서 G1 실행이 허용될 수 있다. 125행의 환경 정보 수집 실패 역시 외부 `say`의 성공으로 가려질 수 있다.

**수정안** — `res_ok`의 return code를 정상, 확인된 자원 부족, 측정 실패로 분리한다. 측정 실패에서는 STOP한다. 실제 측정한 값을 저장하고 출력 시 재조회하지 않는다.

CPU 수와 host memory 검사는 현재 등록된 숫자와 맞는다. 다만 GPU별 free memory는 예약이 아닌 측정 시점의 값이며, 4 worker의 CPU thread 사용량도 강제하지 않는다. 명시적인 thread 수 설정과 실제 GPU UUID 기록을 권한다.

#### 16-d. `rows.sha256` 생성 이전과 judge 이후에 검증 공백이 있다

현재 순서는 pool 종료 → 파일명 검사 → hash 생성 → judge → `sha256sum -c`다.

여기에는 다음 공백이 있다.

- job이 결과를 쓴 뒤 최초 hash 생성 전까지의 변경은 최초 manifest에 그대로 반영된다.
- 마지막 `sha256sum -c`는 목록에 없는 추가 파일을 검출하지 않는다.
- manifest 자체와 rows를 함께 바꾸면 최종 검사가 독립적인 기준이 되지 않는다.
- judge가 rc 0만 반환하고 `summary.md` 또는 `decision.json`을 쓰지 않아도 `ALL DONE`에 도달할 수 있다.
- 139–143행의 일부 command substitution과 process substitution 실패는 명시적으로 검사하지 않는다.

**수정안**

- 각 job이 JSON을 확정한 즉시 해당 파일의 hash를 별도 worker 기록에 남긴다.
- pool 종료 후 20개의 생성 시점 hash와 실제 파일을 대조하여 `rows.sha256`을 만든다.
- manifest 자신의 hash를 judge 전에 shell 변수에 저장하고 종료 후 재확인한다.
- judge 뒤에도 20개 파일의 정확한 집합과 regular file 여부를 다시 검사한다.
- judge rc 0, 두 출력물의 존재와 비어 있지 않음, `decision.json`의 SHA 및 필수 판정 key 집합을 검사한 뒤 `ALL DONE`을 출력한다.
- 139–143행의 상태 집계는 각 명령의 실패를 명시적으로 처리한다.

현재 `PIPESTATUS`로 pool과 두 tee의 종료 상태를 수집하고 judge와 tee의 rc까지 확인하는 부분은 적절하다.

### 17. [P3] state hash, `bitwise` 표현, smoke 공개 수치를 정리해야 한다

**근거** — `in/causal_diag_qa34.py:261–266,350–353,366–373,424–429,467–472,528–540`, `in/qa34_prereg_entry_draft.md:59,117–130,195–211,224–229`, `in/smoke/mb_F_seed42.json:1`, `in/smoke/mb_D_seed42.json:1`

세 가지 문서 정밀도 문제다.

**① state hash**

정렬된 `state_dict()`의 이름과 tensor bytes를 hash하는 방식은 parameter와 persistent BN buffer의 변경 검사에 적절하다. 다만 일반 Python attribute, nonpersistent buffer, hook 상태까지 보증하지는 않는다.

`in/model.py:898,1747`의 `shift_sched`와 `org_x`가 그 예다.

수정안은 hash에 dtype과 shape를 포함하고, 실제 `state_sha256_before`와 `state_sha256_after`를 행에 남기는 것이다. `Probe.__exit__`에서는 원래 `attn_window`가 존재했다면 기존 값을 복원한다.

**② bitwise 표현**

`torch.equal`은 동일한 원소값을 비교한다. 부동소수점의 `+0.0/-0.0`과 dtype까지 포함하는 엄밀한 byte 비교와는 다르다.

초안의 `bitwise`를 `exact elementwise equality`로 고치거나 shape, dtype을 확인한 후 byte 비교를 사용한다. 특히 D의 Z는 현 gate상 상대 오차 검사이므로 `bitwise`라고 기술하지 않는다.

**③ smoke 기록 불일치**

저장 JSON과 초안의 다음 값이 다르다.

| 항목 | 초안 | 제공된 JSON |
|---|---:|---:|
| MIT-BIH F `time_s` | 6.7 s | 7.7 s |
| MIT-BIH D random 최소 macro-F1 | 0.837 | 0.836456 → 0.836 |

또한 smoke 모드에서 MIT-BIH는 전체 metric 재현 gate를 수행하지 않으며 SHD는 probability subset만 비교한다. 초안 207행의 “모든 gate 통과”는 “smoke에서 활성화한 모든 gate 통과”로 수정한다.

MIT-BIH `strict=False` 경로 역시 unexpected key가 반드시 하나라는 검사는 없다. `in/order_eval_rand.py:138–142`는 missing key가 없고 모든 unexpected key에 `weak_decoder`가 포함되는지 확인한다.

---

## 추가 확인 사항

### checkpoint provenance

`in/ckpt_sha_precheck.json:1–151`의 실제 SHA-256은 다음과 같다.

```text
1ac00513f61d22381907ad512ba6e755dfe9e2c02565f3684c0e58678af0dbd4
```

`in/causal_diag_qa34.py:101–102`, `in/summarize_qa34.py:39–40`의 pin과 일치한다.

20개 key가 모두 존재하며 checkpoint hash와 directory도 각각 20개로 중복이 없다. 제공된 smoke 네 행의 checkpoint hash, config hash, stored directory도 precheck와 일치한다.

MIT-BIH의 기존 RESULT 선택은 `in/summarize_qa16.py:91–95,120–133,285–321`의 F0/D0 및 content hash 경로를 올바르게 재사용한다. SHD는 `in/train_shd_qa30.py:327–345`의 selected checkpoint 경로를 사용한다.

MIT-BIH D 5개의 학습 직후 checkpoint와 현재 파일의 동일성은 독립적으로 확인할 수 없다. 초안 69행과 268행의 한계 공개를 유지해야 한다. 실제 외부 manifest와 checkpoint bytes의 동일성도 이번 감사에서는 **미확인**이다.

### 사전 예상과 smoke 공개

`in/predictions_qa34.md:1–15`의 원문은 그대로 보존하는 것이 타당하다. 작성 시각과 실제 최초 작성 순서는 제공 파일만으로 독립 검증하기 어려워 **미확인**이다.

smoke 공개를 유지하고 이번 BW 감사에서 추가되는 판정 검증, 보조 지표, 문장 변경을 각각 기록해야 한다. 특히 smoke에서 이미 MIT-BIH D의 미래 score 비중이 0.34634로 pair 기준보다 약 10.82 %p 낮다는 사실은 공개된 결과다. 전체 test의 P5 성공 여부는 **미확인**이다.

---

## 등록 전에 반드시 고칠 것

1. **J2 해석표 수정.** `not shown`에서 connection-count sensitivity와 동등성을 도출하지 않는다.
2. **judge 무결성 강화.** 실제 gate 수치, metric 범위, 독립 stored 기준값, 중첩 schema, 등록 mask·permutation·donor hash를 검사한다.
3. **개입 검증 강화.** 실제 token 변화량, causal prefix S/B 불변성, D의 전체 permutation equivariance와 prediction 불변성을 확인한다.
4. **측정 정의 확정.** zero denominator 처리, current row 제외율, query norm, random draw별 결과와 공통 prediction 산출 경로를 고정한다.
5. **P1–P7 채점 수정.** 원문의 채점 단위를 보존하고 P4 자동 정답 및 P6 반올림 문제를 해결한다.
6. **driver와 provenance 보강.** 최초 commit 고정, qa33 변경 경로 검증, STOP 이후 dequeue 중단, 생성 직후 hash와 최종 출력물 재검사를 추가한다.
7. **합성 test와 초안 갱신.** 현재 모순된 정상 fixture를 수정하고 위 실패 사례를 STOP test로 추가한다. smoke 공개 수치도 바로잡는다.

이 수정들은 기존 20개 checkpoint와 재학습 0 run이라는 C-i의 범위를 유지하면서 수행할 수 있다.