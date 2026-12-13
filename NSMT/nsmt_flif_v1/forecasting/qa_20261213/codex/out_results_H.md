(가) **요청 2 해석 — 고쳐서 사용.** 초기 state의 효과와 within-position variance 증가는 지지되지만, weight의 역할 배제·일반적인 warm-up 상쇄·정보 보존까지는 입증되지 않았습니다.

(나) **요청 4 해석 — 고쳐서 사용.** model-internal causal influence는 지지됩니다. 다만 history specificity, 학습에 따른 전달 강화·약화, 예측상의 유용성과는 구분해야 합니다.

현재 결과를 무효로 만드는 측정 결함은 찾지 못했습니다. 아래 수치는 제공된 **원행에서 재계산**했습니다. 파일은 생성하거나 수정하지 않았습니다.

여기서 기준 model은 zero initialization으로 학습한 model, fill model은 first-token initialization으로 학습한 model입니다. `memd`는 **마지막 Neocortex 층의 reset 전 soma membrane 출력**, `share`는 \(V_{\rm pos}/(V_{\rm pos}+V_{\rm within})\)입니다.

**판정 재현과 사전 등록**

[사전 등록문](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/docs/MODI_PROJECT_LOG.md:23831), 두 측정 script, [원행](/home/yschoi/codex_audit_qa13_20261213/H/rows), `readings.json`, `validation.json`을 대조했습니다.

- **재계산:** 네 묶음, 총 30행의 저장 수치로 판정·보고값을 재생성했고, 네 `readings.json`의 해당 객체와 모두 정확히 일치했습니다.
- **재검사:** 파일을 쓰지 않도록 검사 함수만 메모리에서 실행했습니다. 저장 행의 schema·범위·파생값 검사는 통과했습니다. 단, config의 층 수는 checkpoint를 다시 열어 확인하지 않았습니다.
- **Git 확인:** `beee79650` 이후 두 측정 script 변경 없음. 등록문 변경은 뒤의 17:40 항목 44행 추가이며, 기존 등록 규칙을 고친 흔적은 없습니다.
- [driver log](/home/yschoi/codex_audit_qa13_20261213/H/flif-v1-qa13eval-run.log)에서 shard 14개 `rc=0`, 요약 4개, `ALL DONE`을 확인했습니다. 이것은 기록 확인이며 GPU 재실행은 아닙니다.

| 판정 | 재계산 결과 — seed 42 / 7 / 2026 순 | 등록 규칙과의 일치 |
|---|---|---|
| F1 위치 선형 해독 | 기준 weight 평균 효과 −0.251746, fill weight −0.254905; 각각 3/3 음수 | 두 weight 모두 감소 기준 충족 |
| F1 variance share | 평균 log ratio: 기준 −0.324158, fill −3.140125; 기준값 \(-\ln1.5=-0.405465\) | 기준 `no clear`, fill `decrease` |
| F2 | 위치 간 variance log ratio 0.114227 / 0.169301 / −0.062907; 위치 안 variance 1.752289 / 1.714449 / 1.695935 | 위치 간 variance `kept`, 위치 안 variance `up` |
| F3 | native 차이 0.066427; 기준 weight 안 교환 0.063240; fill weight 안 교환 0.040263 | 앞의 둘 `shown`, 마지막 `not shown` |
| K1 | carried change 0.069878 / 0.070853 / 0.077837 | 3/3에서 0.05 이상 |
| K2 | 정규화 logit 변화 0.052102 / 0.046522 / 0.050859; prediction flip 77 / 70 / 57 | 최소 존재 기준 충족 |
| K3 | 정답 margin 변화 −0.018526 / −0.017564 / −0.018710 | 관측된 평균 방향 기준 충족 |

**F3에는 ceiling effect가 있습니다.** fill weight·zero 시작에서 첫 token의 평균 \(R^2\)가 이미 **0.953678**입니다. \(R^2\le1\)이므로 가능한 최대 개선은 **0.046322**여서 등록 threshold 0.05에 도달할 수 없습니다. 따라서 이 칸의 `not shown`은 “첫 token 잔여 효과가 없다”는 근거가 아닙니다. 실제 개선은 세 seed 모두 양수입니다.

또한 **“사전 예상은 모두 맞았다”는 표현은 고쳐야 합니다.** [예상 기록](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/docs/MODI_PROJECT_LOG.md:23961)은 K3를 “불확실”로 적었고, ETT의 later-path MSE 변화는 양의 0.03–0.05%로 예상했지만 실제 부호는 섞였습니다. F1–F3 예상은 맞았으나 seed 42를 본 뒤 작성됐다는 제한도 유지해야 합니다.

**요청 2-1 — 고칠 것: “원인은 weight가 아니라 시작 state다.”**

방향에 관한 관측은 맞습니다. 다음은 모두 **재계산**, 세 seed 평균입니다.

| checkpoint / 시작 state | 위치 선형 해독 정확도 | \(V_{\rm pos}\) | \(V_{\rm within}\) |
|---|---:|---:|---:|
| 기준 / zero | 0.726984 | 72.833 | 889.384 |
| 기준 / first | 0.475238 | 835.654 | 14459.651 |
| fill / zero | 0.759425 | 137.774 | 244.706 |
| fill / first | 0.504520 | 78.135 | 4967.301 |

같은 checkpoint에서 초기 state를 바꾸면 위치 해독이 약 **25 percentage points** 낮아집니다. 시작 방식을 고정하고 기준→fill checkpoint로 바꾸면 해독 정확도는 두 시작 방식 모두에서 오히려 높습니다.

그러나 이것은 **선택된 checkpoint의 고정 parameter·BatchNorm 통계 아래에서 수행한 inference-time intervention**입니다. 교환 칸은 off-distribution이고, checkpoint 간 교환에는 weight뿐 아니라 BatchNorm running statistics도 포함됩니다. off-distribution이라는 사실이 관측된 초기 state의 인과 효과를 취소하지는 않지만, 이를 **학습 과정의 원인 분해**나 **weight의 역할 배제**로 일반화할 수는 없습니다.

권장 문장:

> 두 checkpoint 모두에서 parameter와 BatchNorm 통계를 고정한 채 branch initialization을 zero에서 first token으로 바꾸면 위치의 ridge-linear decodability가 감소했다. 따라서 학습된 checkpoint 차이만으로 native 감소를 설명하는 단순 가설은 지지되지 않는다.

근거: [초기화 교환과 측정 구현](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/fillpos_eval.py:324).

**요청 2-2 — 동의, 단 variance share에 한정.**

native 비교에서 \(V_{\rm pos}\)는 72.833→78.135, \(V_{\rm within}\)은 889.384→4967.301로 **약 5.59배**입니다. 등록된 허용 범위 안에서 전자는 유지되고 후자는 증가한다는 F2 판정은 맞습니다.

다만 “줄어든 것은 위치 사이 차이가 아니다”는 표현은 **이 \(V_{\rm pos}\) 통계에 한정**해야 합니다. 위치별 평균이 이루는 방향·배치나 전체 covariance가 그대로라는 뜻은 아닙니다. 또한 서로 다른 checkpoint의 절대 variance는 representation scale에도 의존합니다.

따라서 “낮아진 **variance share**는 주로 within-position variance 증가와 함께 나타났다”가 정확합니다. 이 하나의 scalar 분해가 **ridge decoding 감소까지 완전히 설명한 것은 아닙니다.** variance는 학습 표본에서, 해독 정확도는 별도 test 표본에서 측정했습니다.

**요청 2-3 — 고칠 것: 잔여 분해는 맞지만 warm-up 상쇄의 범위를 좁혀야 합니다.**

[분해 구현](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/fillpos_eval.py:262)은 **zero 시작으로 network를 돌려 얻은 입력 전류를 고정**하고, 각 neuron만 따로 재생합니다. 이 조건에서는

\[
b^{\rm first}_{it}=b^{\rm zero}_{it}+a^{t+1}c_{i0}
\]

이고, 잔여를 sample 평균 부분과 sample별 편차 부분으로 나누는 것은 타당합니다. 평균 부분의 within-position variance는 0이고, 편차 부분의 between-position variance는 수치 오차 수준입니다.

다음은 원행에서 **재계산한 \(2\operatorname{cov}_{\rm pos}\)** 입니다. 각 행은 세 seed 평균입니다.

| weight / 위치 | τ=4 | τ=8 | τ=16 | τ=32 |
|---|---:|---:|---:|---:|
| 기준 / embedding | +19.506 | +8.101 | +2.079 | +0.433 |
| 기준 / Neocortex 1층 | +18.866 | +6.270 | +0.933 | −0.011 |
| 기준 / Neocortex 2층 | +25.281 | +6.770 | +0.166 | −0.442 |
| fill / embedding | +19.324 | +6.768 | +1.177 | +0.074 |
| fill / Neocortex 1층 | −4.479 | −13.511 | −8.580 | −3.341 |
| fill / Neocortex 2층 | −43.735 | −48.251 | −25.569 | −9.331 |

fill 2층 τ=32에서는 실제로

\[
4.46 \simeq 6.07+7.72-9.33
\]

이므로 **음의 위치 공분산에 의한 부분 상쇄**가 수학적으로 따라 나옵니다. fill 2층은 모든 τ·모든 seed에서 음수입니다. 반면 embedding은 두 weight 모두 양수이며, 기준 weight도 대부분 양수입니다. fill 1층 τ=4도 seed 2026에서는 양수입니다.

따라서 **“모든 층에서 warm-up을 상쇄했다”는 해석은 반대**입니다. “fill weight의 후반 층에서, zero-start 위치 profile과 잔여 평균 profile이 부분적으로 반대 방향이었다”는 표현은 지지됩니다. 이것을 zero-start charging transient와 연결하는 것은 합리적인 기제 해석이지만, 입력 전류 자체도 위치에 따라 달라지므로 **순수한 warm-up 성분을 따로 식별한 것은 아닙니다.**

within-position 분해도 맞습니다. fill 2층 τ=32의 예는

\[
380.5 \simeq 9.6+320.1+50.9
\]

입니다. 마지막 50.9는 covariance 자체가 아니라 **\(2\operatorname{cov}_{\rm within}\)** 입니다. 모든 MIT-BIH branch에서 이 합산 항등식의 상대 잔차는 최대 \(2.04\times10^{-10}\)였습니다.

또한 **표 B의 `first`는 network 전체를 first 시작으로 돌린 표 A의 `first`와 다릅니다.** 앞선 층의 입력 전류 변화, branch mixing, soma의 누적·reset을 포함하지 않는 고정 전류 재생이기 때문입니다. 따라서 branch 수준의 상쇄와 최종 출력의 native \(V_{\rm pos}\) 유지 사이에는 모순이 없지만, 표 B만으로 최종 출력 차이를 완전히 분해했다고 쓸 수는 없습니다.

**요청 2-4 — 고칠 것: “정보가 사라진 것이 아니다.”**

**0.727→0.505는 사용한 ridge-linear probe에서 실제 감소한 결과**입니다. 동시에 0.505가 chance \(1/11=0.0909\)보다 높으므로 **위치 정보가 완전히 소실되지는 않았다**고 할 수 있습니다.

그러나 “정보 손실이 없다”, “같은 위치 정보가 그대로 보존돼 있고 가려졌을 뿐이다”는 입증되지 않았습니다. nonlinear decoder나 information-theoretic quantity는 측정하지 않았습니다. 정확한 표현은 다음과 같습니다.

> 위치 정보는 여전히 선형으로 해독되지만, 사용한 ridge probe의 해독 정확도는 낮아졌다. 이 변화는 within-position variance 증가 및 느린 branch에 남는 sample-dependent initialization residue와 함께 관측됐다.

첫 token의 \(R^2\) 증가도 **첫 token의 decodability**에 관한 결과이며, 위치 정보 보존이나 첫 token의 인과적 보존을 대신 증명하지 않습니다. 근거: [ridge probe 정의](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/cvp_eval.py:274).

**입력 자체의 위치 구조도 반드시 함께 적어야 합니다.** 원 token의 share는 0.304, 위치 해독은 0.283이며, 전부 0인 token 비율은 뒤 위치에서 크게 증가합니다. seed 42의 학습 표본에서는 위치 7/8/9/10에서 약 **54.5/77.6/88.4/94.4%**입니다. 따라서 출력의 위치 decodability에는 **입력의 비정상성·정렬·padding 단서와 state dynamics가 함께** 들어 있습니다. 출력 해독률 전체를 내부 clock 또는 charging transient의 몫으로 해석하면 안 됩니다. 입력은 두 checkpoint에 공통이므로 초기화 교환 결과 자체를 무효화하지는 않습니다.

**요청 2-5 — 동의. ETT로 “주로 분모” 결론을 옮기면 안 됩니다.**

ETT는 아래와 같이 **수치만** 쓰는 것이 적절합니다. variance 비율은 seed별 native fill/base 비율의 **기하평균**, share와 정확도는 seed 산술평균입니다. 모두 재계산했습니다.

| dataset | \(V_{\rm pos}\) 비 | \(V_{\rm within}\) 비 | share: 기준→fill | 위치 해독: 기준→fill |
|---|---:|---:|---:|---:|
| ETTh1 | 8.67× | 8.63× | 0.01294→0.01249 | 0.0958→0.0996 |
| ETTh2 | 54.06× | 11.28× | 0.00537→0.02542 | 0.0888→0.0922 |
| ETTm1 | 4.43× | 7.31× | 0.03387→0.02092 | 0.1599→0.1458 |
| ETTm2 | 6.23× | 7.63× | 0.02088→0.01697 | 0.1302→0.1219 |

ETTh2에서는 위치 간 variance의 상대 증가가 더 커서 share도 증가합니다. 따라서 ETT를 “fill이 위치 구조를 줄였다”로 묶을 수도 없습니다. **절대 variance 증가가 위치 정보량 증가와 동일한 것도 아닙니다.**

**요청 2: 쓸 수 있는 문장 / 쓸 수 없는 문장**

| 쓸 수 있는 문장 | 쓸 수 없는 문장 |
|---|---|
| 고정 checkpoint·BatchNorm에서 first-token initialization은 위치의 ridge-linear decodability를 낮췄다. | 원인은 시작 state이며 학습된 weight는 관계없다. |
| MIT-BIH의 native variance share 감소는 주로 within-position variance 증가와 함께 나타났다. | 위치 구조 감소는 단순한 출력 크기 증가이며 정보 손실은 없다. |
| 고정 전류 재생에서 느린 branch의 sample-dependent residue가 큰 within-position variance를 가졌다. | 그 residue가 최종 출력 차이 전부를 설명한다. |
| fill weight 후반 층에서 잔여 평균 profile과 zero-start 위치 profile의 부분 상쇄가 관측됐다. | 모든 층·weight에서 warm-up 상쇄가 일어났다. |
| 위치 정보는 여전히 해독되지만 해당 linear probe의 정확도는 낮아졌다. | 위치 정보가 그대로 보존됐음이 입증됐다. |

**요청 4-1 — 동의, 단 인과 효과의 대상과 분모를 명시해야 합니다.**

[개입 구현](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/causal_eval.py:95)은 원신호 구간 하나를 바꾸고 일관되게 다시 patching합니다. 직접 바뀐 token은 \(S=\{k-1,k\}\), 관측 대상은 \(t>k\)입니다. hippocampus 입력은 원래 sample로 유지합니다.

“약 7%”의 정확한 정의는

\[
\frac1{7}\sum_{k=1}^{7}\frac1{10-k}
\sum_{t=k+1}^{10}
\frac{\operatorname{mean}_i\|\Delta O_{ikt}\|_2}
{\sqrt{\operatorname{mean}_i\|O_{it}-\bar O_t\|_2^2}}.
\]

즉 **각 위치의 원래 표현에서 sample들이 퍼진 root-mean-square spread**에 대한 변화량입니다. 출력 자체의 norm 대비 7%, 바뀐 unit 비율 7%, 분산 7%라는 뜻이 아닙니다. 위치 평균을 낸 뒤 source를 동등하게 평균하므로 모든 source–target 쌍을 한꺼번에 평균한 값과도 구분됩니다.

“약 5%”는 뒤 query만 교체했을 때 **logit vector의 평균 L2 변화 / 원래 logit vector의 sample 간 root-mean-square spread**입니다. 확률이나 정확도가 5% 바뀌었다는 뜻이 아닙니다. 근거: [표현·예측 지표 정의](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/causal_eval.py:203).

prediction flip은 seed별로 다음과 같습니다.

| seed | flip / beat×source | 비율 |
|---|---:|---:|
| 42 | 77 / 28,672 | 0.2686% |
| 7 | 70 / 28,672 | 0.2441% |
| 2026 | 57 / 28,672 | 0.1988% |

분모는 **같은 4,096 beat에 source 7개를 각각 개입한 횟수**입니다. 서로 다른 28,672 beat도, 서로 독립적인 관측 28,672개도 아닙니다. 고유하게 바뀐 beat 수는 저장된 집계만으로 알 수 없습니다.

“현재 token이 과거 token과 인과적 관계에 있다”보다는 다음이 정확합니다.

> 국소 과거 구간에 대한 Neocortex-input intervention은 직접 변경된 두 token 이후의 Neocortex representation을 변화시켰다. 뒤 입력 token은 동일했고, token 간 state carry를 제거하면 뒤 변화는 정확히 0이었다. 또한 뒤 representation에서 유래한 query만 교체해도 logits와 일부 predictions가 바뀌었다.

이것은 **고정 model 내부에서 수행한 경로 개입의 인과 효과**입니다. 원신호의 현재 token 자체가 과거 때문에 바뀐다는 주장이나, 각 source token의 개별 효과를 분리했다는 주장은 아닙니다.

**요청 4-2 — 동의, 다만 해결한 confound를 정확히 한정해야 합니다.**

이번 원신호 개입은 겹치는 두 patch의 공통 구간을 함께 바꿉니다. 그 뒤 token의 입력은 동일하므로 fabk의 token 교체가 만들던 **patch overlap의 모순을 뒤 표현 변화의 필수 설명으로 삼을 필요가 없어졌습니다.**

다만 altered Neocortex와 원래 hippocampus를 결합하고, later-only 조건에서는 query 일부만 교체합니다. 따라서 **예측 margin 하락을 original-history specificity나 정상적인 실제 과거의 유용성으로 해석하는 문제는 남습니다.** 단일 token donor 영향 행렬 역시 raw-signal-consistent intervention은 아닙니다.

**요청 4-3 — 고칠 것: K3는 보고할 가치가 있지만 specificity 근거는 아닙니다.**

K3는 “효과가 존재한다”에 더해 **이번 intervention의 평균 방향**을 알려줍니다. 그러나 임의의 query perturbation 일반에 대한 결론으로 확대하면 안 됩니다.

K4에서 다른 sample의 변화량을 넣은 margin 변화는 −0.040905 / −0.015147 / −0.020043입니다. seed 42와 2026에서는 own-history intervention보다 더 음수지만, **seed 7에서는 덜 음수**입니다. 따라서 “같거나 더 내려간다”는 단정도 고쳐야 합니다.

query 변화량의 평균 norm 비는 약 **1.0065 / 1.0007 / 1.0002**로 매우 가깝습니다. 대조가 무의미한 것은 아니지만, **sample별·위치별 norm이나 방향 분포를 맞춘 대조는 아닙니다.**

가장 정직한 문장은 다음입니다.

> bump 0.3의 source 평균에서, 뒤 query 교체는 세 seed 모두 정답 margin을 낮췄다. 다른 sample의 변화량을 이식한 대조에서도 유사한 크기의 logit 변화와 margin 감소가 관측돼, 이 결과만으로 own-history specificity를 주장할 수 없다.

등록된 beat-level 95% 구간이 전부 음수인 source는 seed별 **5/7, 6/7, 5/7**입니다. K3 자체는 유의성 검정이 아니라 평균 부호 기준입니다.

다음 대조가 필요합니다. 모두 **not run**입니다.

- 같은 sample·source에서 **±bump를 짝지어 적용**해 부호와 비선형 반응을 분리.
- **BatchNorm 뒤 query 공간에서 sample별·위치별 norm을 맞춘 random direction**, 여러 draw.
- 다른 sample의 변화량도 같은 방식으로 rescale한 대조.
- 관측된 query covariance를 반영한 random-direction 대조와, source를 공유하는 beat 단위의 paired 비교.

**요청 4-4 — 결론에는 동의하지만, K5 설명은 반드시 고쳐야 합니다.**

“학습 전이 더 많이 전달한다”는 표현은 **각 network 자신의 spread로 정규화한 상대 변화량**에만 맞습니다. 절대 변화량을 같은 source·뒤 위치 평균으로 재계산하면 다음과 같습니다.

| seed | 학습 후 절대 변화 | 학습 전 절대 변화 | 학습 후 spread | 학습 전 spread |
|---|---:|---:|---:|---:|
| 42 | 2.465 | 2.444 | 35.912 | 18.607 |
| 7 | 2.667 | 2.522 | 38.377 | 19.379 |
| 2026 | 2.871 | 2.419 | 37.486 | 19.153 |

학습 후의 절대 변화는 세 seed 모두 같거나 더 큽니다. 상대 변화가 작은 데에는 **커진 분모가 중요한 역할**을 합니다. 표의 spread는 설명용 평균이며, 실제 지표는 위치별 나눗셈을 먼저 합니다.

token donor 영향 행렬의 source 0, lag 10은 정규화 값이 0.373 대 0.286이고, spread를 곱해 복원한 절대 변화의 seed 평균도 약 **15.762 대 6.188**입니다. 이는 작은 raw bump와는 다른 intervention입니다. source 2·5도 “비슷하거나 작음”으로 일괄 요약하면 안 됩니다. 표의 lag 5에서는 각각 **0.325>0.309**, **0.386>0.364**입니다.

따라서 겉보기 충돌은 없습니다. **정규화와 intervention 종류가 다르면 순위가 달라질 수 있으며, 실제로 분모 차이를 확인했습니다.** 학습 전 network는 BatchNorm 통계를 별도 재추정했으므로 parameter 학습 효과만 분리한 비교도 아닙니다. 다만 BatchNorm이 차이의 얼마를 설명하는지는 **not run**입니다. 근거: [학습 전 대조와 영향 행렬 구현](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/causal_eval.py:402).

**요청 4-5 — 동의, donor의 실제 개입 크기 차이를 추가해야 합니다.**

bump 0.1→0.3→1.0에서 세 seed 평균 carried change는 약 **0.0405→0.0729→0.1688**이며, prediction flip도 각 seed에서 증가합니다. 이를 dose dependence로 기술할 수 있습니다. 선형 비례는 아닙니다.

donor family의 later-path margin은 **−0.0431 / +0.0093 / +0.0363**으로 부호가 다릅니다. 또한 donor는 고정 크기 intervention이 아닙니다. source 7에서는 **30.57%의 beat에서 원신호가 아예 바뀌지 않았습니다.** 뒤쪽 zero 구간 등의 영향을 받으므로 bump와 donor의 크기나 source 추세를 동일 조건처럼 비교하면 안 됩니다.

**직접 변경 위치의 상대 변화가 줄어드는 현상도 분모와 함께 해석해야 합니다.** seed 42에서 source 1→7의 해당 상대값은 0.1318→0.0328이지만, 절대 변화는 **0.7916→1.1581**입니다. 원래 표현의 spread가 뒤로 갈수록 커집니다.

기억을 끈 조건의 상대값은 **그 조건 자신의 별도 spread**로 나눕니다. 따라서 0.14–0.17 부근이라는 사실로 “기억 없는 model의 절대 민감도가 일정하다”거나 “기억이 현재 입력의 영향을 억제한다”고 결론 내릴 수 없습니다. 현재 자료가 직접 보여주는 것은 **두 처리 조건의 정규화된 위치 의존성이 다르다**는 점입니다.

**요청 4-6 — 고칠 것: “예측에는 거의 닿지 않는다.”**

ETT의 주 intervention에서 carried change 0.08–0.15는 맞습니다. ETTm1·ETTm2에서 변화가 끝까지 유지되거나 커지는 수치도 확인했습니다.

그러나 뒤 query 경로의 **예측 vector 변화도 자체 spread의 약 0.9–2.8%**입니다. 따라서 “예측에 거의 닿지 않는다”보다는 다음이 정확합니다.

> 이번 bump 0.3 조건에서 뒤 representation과 forecast vector는 바뀌었으나, source 평균 예측오차 변화는 작고 부호가 섞였다.

MSE 상대 변화의 정확한 source 평균 범위는 **−0.04081%∼+0.03213%**입니다. 엄밀히는 “±0.04% 안”이 아닙니다. 개별 source까지 보면 **−0.07597%∼+0.07377%**이므로 “source 평균”도 명시해야 합니다. 작은 평균 MSE 변화가 작은 개별 예측 변화나 정보 미사용을 뜻하지는 않습니다.

ETT `readings.json`은 두 분석 모두 `numbers_report_only`를 사용하고, MIT-BIH의 `shown` 판정을 적용하지 않습니다. **수치만 보고한다는 원칙은 구현·저장 결과에서 지켜졌습니다.**

**요청 4: 쓸 수 있는 문장 / 쓸 수 없는 문장**

| 쓸 수 있는 문장 | 쓸 수 없는 문장 |
|---|---|
| 과거 구간에 대한 model-input intervention이 변경되지 않은 뒤 token의 representation에 영향을 줬다. | 현재 원신호 token의 물리적 원인이 과거 token임을 보였다. |
| 뒤 변화는 token 간 state carry를 제거하면 사라졌다. | 유용한 장기 기억이나 정확도 이득을 입증했다. |
| 원래 hippocampus 입력을 유지하고 뒤 query만 교체해도 logits와 일부 predictions가 바뀌었다. | 과거 입력의 전체 인과 효과를 측정했다. |
| 등록된 bump 조건에서 원래 query의 평균 정답 margin이 더 컸다. | 자기 과거에 특이적인 이득을 입증했다. |
| 학습 전 network에도 상당한 전달이 존재하며, 학습 전후 비교는 척도와 intervention에 의존했다. | 학습이 전달을 만들었다 / 학습이 전달을 줄였다. |
| ETT에서는 forecast vector 변화에 비해 source 평균 예측오차 변화가 작았다. | ETT에서는 전달된 표현이 예측에 사용되지 않는다. |

**fabk에 대한 사용자의 걱정에는 이렇게 답할 수 있습니다.**

[이전 fabk 결과](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/docs/MODI_PROJECT_LOG.md:23354)의 큰 성능 하락은 여전히 patch consistency, query 분포 변화, history mismatch를 섞고 있습니다. 이번 결과가 그 하락 전체를 과거 내용의 유용성으로 재해석하게 해주지는 않습니다.

이번 결과는 그와 별도로, **raw-signal-consistent한 과거 국소 개입만으로도 뒤 representation이 변하고, 그 변화가 뒤 query 경로를 통해 예측까지 도달한다**는 근거를 제공합니다. 따라서 “과거가 뒤 Neocortex representation에 계산상 영향을 준다는 주장에도 역행하는 것 아닌가”라는 걱정에는 답할 수 있습니다. **“자기 과거의 의미 있는 내용을 학습해 정확도에 활용한다”는 더 강한 주장에 대한 걱정은 아직 남습니다.**

**결함 및 판정상 한계**

현재 행을 무효화하는 **P1 결함은 발견하지 못했습니다.**

| 우선순위 | 파일:줄 | 무엇이 틀렸거나 부족한가 | 어떻게 고치는가 |
|---|---|---|---|
| P2 — 검증 공백 | [qa13eval_validate.py:123](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/qa13eval_validate.py:123) | `cross_within`의 유한성만 검사하고 variance 합산 항등식을 검사하지 않음. 메모리에서 해당 항에 1,000,000을 더해도 깊은 검사를 통과함. **원래 MIT-BIH 행의 항등식은 재계산으로 정상 확인.** | \(V_{\rm within}^{first}=V_{\rm within}^{zero}+V_{\rm within}^{dev}+cross_{\rm within}\) 검사를 추가. 공분산 bound와 term/common의 위치 variance 일치도 검사 가능. |
| P2 — 판정 민감도 한계 | [fillpos_eval.py:528](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/fillpos_eval.py:528) | fill weight 내부 F3는 baseline \(R^2>0.95\)여서 절대 개선 0.05 threshold에 도달 불가능. 계산 오류는 아니지만 `not shown`의 해석을 제한함. | 등록 판정은 유지하고 ceiling을 명시. 후속 연구에서 ceiling을 고려한 지표를 사전 등록. 이번 결과를 보고 threshold를 바꾸면 안 됨. |
| P3 — 표 설명 오류 | [tables_H.py:37](/home/yschoi/codex_audit_qa13_20261213/H/tables_H.py:37), [tables_H.md:51](/home/yschoi/codex_audit_qa13_20261213/H/tables_H.md:51) | 뒤쪽 all-zero token 증가를 `left padding`이라고 표기. 측정 대상 기본 patching은 오른쪽 replication padding이며, 해당 통계는 raw token이 전부 0인지 측정한 것임. | “position별 all-zero raw-token 비율”로 수정하고, 원자료의 trailing zeros와 model padding을 구분. |

**not run:** GPU forward 및 gate 재실행, ridge 재학습, checkpoint/config 재로딩, raw activation에서 variance 재측정, BatchNorm을 통제한 학습 전후 비교, 크기를 맞춘 대조, 추가 신뢰구간·유의성 분석. 이번 감사의 **재계산**은 저장된 원행의 집계·정규화·공분산 역산·항등식 검산과 등록 판정 재현입니다.