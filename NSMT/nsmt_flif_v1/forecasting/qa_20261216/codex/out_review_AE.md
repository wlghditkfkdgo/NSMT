# 종합 판정 — **고친 뒤 사용**

**P1 9건 · P2 7건 · P3 3건**

수정판은 사용자 요청 2번에 대한 최종 답변의 기반으로 사용할 수 있다. AB에서 지적한 핵심 문헌 누락과 과대 주장 상당 부분을 바로잡았고, 기여별 dataset의 탐색 우선순위도 대체로 타당하다. 전면적인 dataset 재조사까지 요구할 이유는 없다.

다만 다음 세 가지는 논문 심사에서 직접 문제가 될 수 있다.

- **Novelty를 뒷받침하는 선행 연구 비교에 중요한 오류가 남았다.** 특히 이번 감사에서 MASSANet의 공개 초록을 확인했다. ECG classification에서 pre-reset membrane을 attention score에 사용하는 선례다. PMSN도 수정판이 설명한 것보다 NSMT에 훨씬 가깝다.
- **세 primary dataset의 반증 진단에 각각 식별 문제가 있다.** CAMELS-US에는 잔여 교란과 미래 정보 문제가 있고, PMSM은 최종 평가 자료를 개발에 사용하게 되며, PVAD의 dominant-speaker 탈락 조건은 공식 paired protocol에서 성립하지 않는다.
- **학술 검색의 user-agent 사용 범위가 실제 보존된 코드와 일치하지 않는다.** 한 번의 요청이라는 서술은 정정해야 한다.

가장 설득력 있는 중심 기여는 다음과 같다.

> **기존 NSMT에서 기억이 K/V 표현을 구성하던 역할을 변경해, 시간에 따라 축적된 neuronal state가 각 patch의 attention query를 직접 구성하도록 만들었다. 이로써 과거 정보의 저장, 정보 접근에 대한 영향, 예측 효용을 분리해서 검증할 수 있다.**

이 개선은 최초성이나 정확도 우위가 없어도 성립한다. 사용자 추가 지침과도 잘 맞는다.

---

## 1. AB의 P1 12건 재판정

이하 파일 표기는 다음과 같다.

| 약칭 | 파일 |
|---|---|
| R | `NSMT/reports/기여별 데이터셋 감사 반영 재조사.md` |
| PA | `prior_art_novelty_controls.md` |
| AT | `accumulation_timescale_rescoring.md` |
| CQ | `cue_conditioned_selection_tasks.md` |
| AA | `/home/yschoi/codex_audit_qa16_20261215/AA/out_contrib_AA.md` |
| AB | `/home/yschoi/codex_audit_qa16_20261215/AB/out_review_AB.md` |
| LOG | `docs/MODI_PROJECT_LOG.md` |

PA·AT·CQ는 모두 `NSMT/research_notes/기여별 데이터셋 감사 반영 재조사/` 아래에 있다.

| AB | 1차 감사 지적 | 판정 | 수정판 확인 결과 |
|---|---|---|---|
| 1 | 학술 DB 전수성 과장 | **부분** | R253, 271–277. scoping review로 낮추고 실패한 DB를 공개한 것은 적절하다. 다만 user-agent 사용 범위가 보존된 검색 코드와 충돌한다. |
| 2 | 근거 등급별 점수 상한 위반 | **부분** | R22, 254. 표기된 등급에 대한 산술 위반은 0건이다. DCASE 파생 과제와 PMSM의 일부 E3 지정이 AA 정의에 맞지 않는다. 기존 87행 전체 미재채점은 명시했다. |
| 3 | Eligible과 M1–M10 불일치 | **부분** | R255. Eligible 0개로 수정했다. 그러나 M5가 모든 행에서 미확인이라는 설명은 CQ와 다르고, AA의 적용 대상 및 보조·제외 규칙도 일부 누락했다. |
| 4 | PMSM 단일·다중 decay 선행 누락 | **해결** | R146, 256. 학위논문 Table 6.2와 Fig. 6.12를 정확하게 반영했다. ISIE 2019 미열람도 공개했다. |
| 5 | PMSM baseline protocol 혼합 | **해결** | R148–164, 257. 논문·notebook·학위논문·complexNDM을 분리했다. TNN의 세부 feature 구성은 추론이라고 표시했다. 추가적인 표현 수정은 필요하다. |
| 6 | CAP 96.6%의 잘못된 해석 | **부분** | R118, 258. oracle timing, 학습 fold 적합, 정확한 pair 검색, T1/T2 분리는 개선됐다. Stage 구분과 독립 표본 수 해석에 오류가 남았다. |
| 7 | CAMELS 정적 변수 기간 중첩 | **부분** | R114–116, 259. 기후 지수의 평가 기간 중첩은 확인했다. 파생 protocol의 validation 통계와 MODIS vegetation 변수를 더 처리해야 한다. |
| 8 | DCASE 공식 근거의 파생 과제 이전 | **부분** | R205, 260. 공식·파생 과제를 분리하고 실제 training annotation을 조사했다. 자체 집계를 E3로 올린 부분은 여전히 부적절하다. |
| 9 | 반감기를 절대 기억 한계로 해석 | **새 오류** | R193, 236, 261. 반감기와 ET 설명은 고쳤다. 대신 단일 branch 잔존율을 최종 query 영향의 상한으로 규정했다. 수학적으로 성립하지 않는다. |
| 10 | 실제 신호 SNN 대조가 없다는 주장 | **부분** | R55–68, 262. 부재 주장은 철회했다. SpikF의 shuffle 재학습과 HG-RSNN의 memoryless 분류는 확인 근거를 넘어선다. |
| 11 | TS-Haystack 최신판과 REAL-T 누락 | **해결** | R120, 207, 263. 두 자원을 재조사하고 별도 채점했다. 광범위한 benchmark 부재 주장도 철회했다. |
| 12 | 과제 요구와 모델 우월성 혼동 | **부분** | R225–234, 264. 네 단계 구분은 적절하다. 그러나 R116, 166, 203, 205의 탈락 조건에서 과제 요구와 구현 차별성이 다시 섞인다. |

**합계는 해결 3건, 부분 8건, 미해결 0건, 새 오류 1건이다.**

여기서 ‘부분’은 이전 지적에 실질적인 수정이 이루어졌지만, 해당 문제의 해결을 선언하기에는 추가 수정이 필요하다는 의미다.

---

# 2. P1 — 반드시 고침

## P1-1. MASSANet은 제목만 확인된 논문이 아니다

**근거** — R3, 43, 47, 170–183, 213행.

이번 감사에서는 Springer의 공개 초록에 접근할 수 있었다.

[Yang et al., *Membrane-Augmented Self-attention Spiking Neural Networks for ECG Classification*, ICONIP 2026, LNCS 17155, pp. 220–233, Abstract](https://link.springer.com/chapter/10.1007/978-981-92-8122-0_16)

2026년 11월 26일 공개된 이 논문에서 다음을 확인했다.

- 제안 모델은 MASSANet이다.
- MASSA가 LIF spike와 **pre-reset membrane potential**을 함께 사용한다.
- 학습 가능한 residual coefficient를 이용해 attention score를 구성한다.
- MIT-BIH beat-level 및 PhysioNet/CinC 2017 window-level classification을 평가한다.

NSMT와 신호 영역 및 평가 dataset까지 겹친다는 점에서 중요한 선행이다.

전문은 구독이 필요해 **확인 못 함**이다. 따라서 막전위가 Q 자체인지, 별도 recurrent 경로에서 오는지, query projection을 제거하는지는 판단할 수 없다.

**수정 방법**

R47의 미열람 목록에서 MASSANet을 ‘초록 확인, 전문 미확인’으로 변경하고, R174의 가장 가까운 선행에 포함한다.

권장 문장은 다음과 같다.

> MASSANet combines spikes and pre-reset membrane potentials in attention-score construction for ECG classification. NSMT assigns the pre-reset potential of a separate patch-recurrent pathway a specific computational role as the query itself, with batch normalization as the only query transformation.

이 문장은 MASSANet의 미확인 구현을 추측하지 않으면서 NSMT의 설계를 명확히 한다.

---

## P1-2. SpikeWeave와의 차이를 초록에서 확정했다

**근거** — R47, 96, 213행, PA39, 75, 110, 125, 241행.

[SpikeWeave OpenReview](https://openreview.net/forum?id=NzTRW1A1Js)의 원문과 전문은 이번 감사에서 **확인 못 함**이다. 접근 제한을 우회하지 않았다.

그러나 보존된 초록 인용과 PA의 미확인 목록을 대조해도 수정판의 문제가 드러난다.

| 중복 가능성 | 현재 판정 |
|---|---|
| 한 sequence position에 한 neuronal step | 초록 인용상 중복 |
| Multiscale dendritic EMA | 초록 인용상 중복 |
| 별도 spike-generating soma | 초록 인용상 중복 |
| Somatic reset을 넘어 trace 유지 | 초록 인용상 중복 |
| Neuronal readout이 Q/K 생성에 관여 | 초록 인용상 중복 |
| 고정 decay인가 | **확인 못 함** |
| 동일 입력을 모든 branch에 공유하는가 | **확인 못 함** |
| 학습 선형 혼합으로 하나의 soma를 구동하는가 | **확인 못 함** |
| 최종 Q/K가 binary spike인가 | **확인 못 함** |
| 별도 경로의 pre-reset membrane이 직접 Q가 되는가 | **확인 못 함** |
| Query projection이 없는가 | **확인 못 함** |
| 별도 반복 attention 경로가 존재하는가 | **확인 못 함** |

특히 초록의 *events for query/key generation*은 Q/K를 생성하는 사건을 설명한다. 최종 Q/K tensor의 자료형과 계산 경로까지 확정하지 않는다.

R47의 ‘Q/K가 spike이고 둘 다 같은 DEMA readout에서 나온다’, R96의 ‘단일 causal 경로’, R213의 확정적 차이 네 가지는 삭제해야 한다.

**수정 방법**

> SpikeWeave reports token-aligned neuronal dynamics, persistent multiscale dendritic traces and a separate spiking soma involved in query/key generation. Its abstract leaves the exact query readout, decay parameterization and pathway topology unresolved.

C-b와 C-c 모두 SpikeWeave의 전문 확인 전까지 **중복 위험이 열린 상태**다. 그래도 현재 NSMT의 구체적 설계를 기여로 기술하는 데는 문제가 없다.

---

## P1-3. PMSN 및 TIM의 실제 계산을 반영해야 한다

**근거** — R3, 32–33, 124–138, 183행, PA33, 121–125, 230행.

### PMSN

[PMSN §IV Eq. 4, §V-A Eqs. 9–11](https://arxiv.org/html/2408.14917v2)

수정판은 PMSN의 일반적인 chain-coupled compartment를 설명하고 비교를 끝낸다. 실제 논문은 이를 diagonalized hidden dynamics로 변환한다.

\[
V_h[t]=\overline{\mathcal T}V_h[t-1]+\Phi_c I[t]
\]

\[
I_h[t]=\Phi_sV_h[t]+\gamma_n I[t]
\]

\[
v_s[t]=\alpha v_s[t-1]+I_h[t]-\theta S[t-1]
\]

논문은 해당 변환 후의 동역학과 혼합에 학습 가능한 parameter를 둔다.

따라서 **여러 diagonal trace, 공통 입력, 학습 혼합, resetting soma**라는 계산 자체가 이미 상당히 가까운 선행이다.

NSMT에서 남는 차이는 구체적으로 다음과 같다.

- 고정된 실수 decay \(1-1/\tau_k\)
- 입력 gain \(1/\tau_k\)까지 고정한 제약
- 정해진 기하학적 τ grid
- 해당 계산을 patch별 membrane query에 연결하는 역할

이것은 충분히 논문화할 수 있는 제한적 설계 개선이다. R124의 PMSN 인용 절도 §III에서 §IV–V로 고친다.

### TIM

[TIM §§4.1–4.3, Eq. 7](https://arxiv.org/html/2401.11687)

TIM의 실제 attention에는 다음 혼합이 들어간다.

\[
\alpha f(Q^{TIM}[t-1])+(1-\alpha)Q[t].
\]

기본 \(Q[t]\)는 spike이지만, 위 혼합을 다시 binary로 만드는 연산은 해당 식에 없다. 또 논문은 DVS event stream을 실험한다.

‘이전 simulation step의 spike query이며 query는 spike’라는 R33의 단정은 완화해야 한다.

### DH-SNN

R3은 DH-SNN에도 동일 전류 공유를 귀속한다. R124와 PA121은 branch별 입력 부분집합을 설명한다. 두 서술이 충돌한다.

[DH-SNN 원문](https://www.nature.com/articles/s41467-023-44614-z) 전문은 이번 감사에서 확인 못 함이다. 보존된 PA의 Methods Eqs. 8–10 설명에 맞춰 동일 전류 공유를 DH-SNN의 특징에서 제외하는 것이 타당하다.

**수정 방법**

C-b의 중심을 fixed-basis의 제약 및 물리적 시간척도에 맞춘 비교 가능성으로 좁힌다. 기존 연구와의 차이를 단순히 branch topology 개수로 세지 않는다.

---

## P1-4. C-c의 감쇠 상한과 교차항 해석이 잘못됐다

**근거** — R136, 170, 193–203, 236행, CQ129–150행, AA373–401, 580–615행.

### 감쇠율

\[
r(k)=(31/32)^k
\]

다시 계산한 값은 다음과 같다.

| 경과 token | 잔존율 |
|---:|---:|
| 22 | 49.73% |
| 44 | 24.74% |
| 69 | 11.18% |
| 100 | 4.18% |
| 177 | 0.363% |

수치 자체는 맞다.

문제는 R193에서 이 값을 ‘query에 닿는 양의 상한’이라고 해석한 것이다. 학습된 mixing weight와 BN gain은 크기를 증폭할 수 있고, soma의 threshold 및 reset은 작은 상태 차이를 불연속적인 출력 차이로 바꿀 수 있다.

저장소의 `NSMT/nsmt_flif_v1/classification/neurons.py:108–130`과 AA401행에서도 이러한 구별을 확인할 수 있다.

또한 R236의 ‘이 거리 안에 오지 않으면 attention 검색의 시험이 된다’는 결론도 성립하지 않는다. K/V에 cue를 제공하지 않는다면 장거리에서의 실패가 attention 검색으로 전환되는 것은 아니다.

### 교차항

R170의 계산식은 고정된 K/V와 해당 attention 연산 위치에서 맞다. 그러나 교차항의 관측만으로 selective access를 증명할 수 없다.

예를 들어 \(B_{\rm rel}=0\), \(Q_1=2Q_2\)이면 모든 key 순위가 그대로여도

\[
\gamma(Q_1-Q_2)(S_1-S_2)
\]

는 0이 아닐 수 있다.

이때 확인되는 것은 history와 K/V가 attention 출력에서 상호작용한다는 사실까지다.

**수정 방법**

- 22·44·69 token을 사전 정의된 분석 지점으로 사용한다.
- 각 head의 query norm, BN 통계, 현재 patch와 해당 attention layer의 K/V를 고정한다.
- Query 방향, 상대 score 변화, tie를 제외한 ranking 변화, attention 출력 방향, 정답 margin을 함께 측정한다.
- Zero-norm 및 sparse key 동점 처리 규칙을 정한다.
- Ranking reversal이 없다는 사실만으로 상대 가중치 변화까지 부정하지 않는다.

이 분석은 기존 20개 checkpoint로 우선 수행할 가치가 크다. 이번 감사에서 실행하지는 않았다.

---

## P1-5. PMSM 반증 절차가 최종 평가 자료를 개발에 사용한다

**근거** — R162–166, 238, 244행, AT891–899행, AA1333–1347행.

[Kirchgässner 2024 학위논문 §6.2–6.5, Tables 6.1–6.5, Fig. 6.12](https://digital.ub.uni-paderborn.de/download/pdf/7664038.pdf#page=86)를 직접 확인했다.

| 구분 | 논문 배정 |
|---|---|
| Tr | Training profiles |
| V | 71 |
| Te | 65 |
| G | 16, 20, 48, 53, 60 |

AT897–898행은 G에서 단일·다중 span 차이를 확인한 뒤 다음 실험의 실시 여부와 τ 집합을 결정하도록 한다.

G를 한 번만 열어도 그 결과가 이후 설계 결정에 쓰이면 독립적인 최종 평가가 아니다.

### 수정해야 할 절차

1. Tr 내부 profile-grouped CV에서 span 및 규제 강도를 탐색한다.
2. V 또는 사전에 분리한 development profiles에서 3% 선별 기준과 τ 범위를 결정한다.
3. 모델, 비교군, seed, 평가 지표, calibration 처리, 실패 기준을 동결한다.
4. G는 모든 비교가 준비된 뒤 한 번 평가한다.

### EWMA 환산도 수정해야 한다

R162·166의 span 799/1599/3199/6399는 선형 시간 단위 환산이다.

[학위논문 Eq. 6.6](https://digital.ub.uni-paderborn.de/download/pdf/7664038.pdf#page=81)과 [IEEE TEC §III-B Eq. 6](https://arxiv.org/pdf/2001.06246#page=4)의 \(\alpha=2/(s+1)\)을 사용하면, 100 sample stride에서 감쇠 계수를 일치시키는 조건은 다음과 같다.

\[
\left(\frac{s-1}{s+1}\right)^{100}=1-\frac1{\tau}.
\]

| NSMT τ | 수정판 span | 감쇠 계수 일치 span |
|---:|---:|---:|
| 4 | 799 | 695.2 |
| 8 | 1599 | 1497.8 |
| 16 | 3199 | 3098.9 |
| 32 | 6399 | 6299.5 |

첫 번째 조건에서 실제 잔존율은 0.77856과 0.75로 차이가 있다. 초기화와 patch 내부 입력 가중 방식까지 같아지는 것도 아니다.

가장 명확한 방법은 동일하게 patch를 구성한 뒤 같은 patch current에 서로 다른 decay를 적용하는 것이다.

또 τ 64/128을 추가하는 비교에는 branch 수 증가가 혼입된다. 4개 branch를 유지하면서 시간 범위만 재배치한 비교를 추가해야 한다.

---

## P1-6. CAMELS-US의 train-only 선언과 Stage 0 진단이 충분하지 않다

**근거** — R112–116, 229, 242행, AT144–156, 186–196, 872–886행.

다음 원문을 직접 확인했다.

- [Addor 2017 Table 2](https://hess.copernicus.org/articles/21/5293/2017/hess-21-5293-2017.pdf#page=5)에서 기후 지수 산출 기간은 1989-10-01부터 2009-09-30까지다.
- [Kratzert 2019 §2, Table A1](https://hess.copernicus.org/articles/23/5089/2019/hess-23-5089-2019.pdf#page=18)에서 evaluation은 1989–1999이고, 기후 지수와 vegetation 변수를 입력으로 사용한다.
- [Addor Table 4](https://hess.copernicus.org/articles/21/5293/2017/hess-21-5293-2017.pdf#page=11)에서 LAI와 GVF 통계의 산출 기간은 2002–2014다.

기후 지수 중첩에 대한 AB의 지적은 정확히 반영됐다. 그러나 다음 세 문제가 남았다.

**첫째**, 2006–2008을 validation으로 사용하면서 1999–2008 전체로 기후 지수를 계산하면 validation 정보를 사용한다. 각 fold의 training 기간만 사용해야 한다.

**둘째**, LAI/GVF 네 변수는 training 기간 이후까지 포함한다. 과거 기간에 대한 retrospective simulation이라는 운영 가정을 공개하거나, 이 변수를 제거한 주 분석을 제시해야 한다. 유량 정답 누수와 구별하되 ‘구성상 누수 없음’이라는 포괄적 선언은 피한다.

**셋째**, Stage 0은 최근 7일만 맞추고 31–180일의 강수 차이를 비교한다. 8–30일의 강수가 교란으로 남는다.

**수정 방법**

- 최근 30일의 forcing, 계절, 기온, 강수량 및 적설 관련 조건을 가능한 범위에서 함께 맞춘다.
- 31–180일 이력의 차이에 따른 유량 차이를 계산한다.
- 같은 유역 내 자기상관과 중복 window를 고려한다.
- Stage 1에서는 block shuffle 이후 exponential trace를 다시 계산한다.
- \((b)\approx(c)\)는 해당 진단에서 순서의 추가 효용을 발견하지 못했다는 의미로 한정한다.

[Gauch Table 1](https://arxiv.org/pdf/1911.07249#page=5)과 [Wang & Karimi Table 3](https://hess.copernicus.org/articles/26/2387/2022/)은 긴 문맥을 조사할 이유를 제공한다. 여기에 ordered integration의 필요성까지 입증됐다는 의미를 부여할 수는 없다.

---

## P1-7. TS-SUPERB PVAD의 가장 싼 반증 진단이 성립하지 않는다

**근거** — R191–203, 229–245행, CQ100, 205–208, 264–288, 365–366행.

이번 감사에서 [공식 test enrollment map](https://raw.githubusercontent.com/BUTSpeechFIT/TS_SUPERB/main/local/sparselibrimix/metadata/test/map_mixture2enrollment) 1,000행을 직접 집계했다.

| 확인 항목 | 결과 |
|---|---:|
| Map 행 | 1,000 |
| 고유 mixture ID | 500 |
| s1/s2가 모두 등록된 mixture ID | 500 |
| 고유 target speaker ID | 40 |
| 다른 mixture의 동일 화자 enrollment와 불일치 | 0 |

[공식 prepare_data.sh](https://github.com/BUTSpeechFIT/TS_SUPERB/blob/main/local/prepare_data.sh#L130-L143)는 같은 test map을 네 overlap 조건에 사용한다.

따라서 2,000개의 condition별 pair라는 주장은 맞다. 독립적인 mixture 2,000개로 해석해서는 안 된다.

### Dominant-speaker 탈락 조건

한 mixture의 dominant speaker가 A라고 하자.

- A를 target으로 채점하면 dominant-target 일치율은 1이다.
- B를 target으로 채점하면 일치율은 0이다.

두 target을 동일하게 평가하면 평균은 항상 0.5다.

따라서 R203의 ‘dominant 비율이 50%를 크게 넘으면 탈락’은 동률을 제외한 공식 paired protocol에서 작동할 수 없다.

발화시간 점유율을 뜻한다면 50%를 넘는 것만으로 shortcut의 예측력을 판단할 수 없다.

### SC의 근거도 다시 제한해야 한다

[Personal VAD Appendix C, Table 4](https://arxiv.org/pdf/1908.04284#page=9)를 확인했다.

| 조건 | SC | ET-CE | ET-WPL |
|---|---:|---:|---:|
| 원 논문 MTR의 tss AP | 0.777 | 0.878 | 0.916 |
| 공개 MLS 재현의 tss AP | 0.9435 | 0.9362 | 0.9432 |

공개 재현에서는 SC가 강하다. 원래 실험에서는 반대 결과다. 두 결과 모두 TS-SUPERB에서 SC를 직접 측정한 결과가 아니다.

또한 SC는 이미 학습된 VAD 및 speaker representation을 사용한다. ‘추가 결합 학습이 없는 SC’라고 적는 것이 정확하다.

### 수정할 반증 절차

1. Dev에서 동일 mixture와 동일 시간 구간을 유지한다.
2. 화자 한 명만 활성인 frame을 별도로 추출한다.
3. Cue-free, dominant-speaker rule, frozen SC를 평가한다.
4. 동일 frame에서 target 교체에 따른 정답 margin의 반전과 paired 성능을 측정한다.
5. 동일한 dev, 동일 metric에서 기존 conditioning과 비교한다.

[공식 dataset.py](https://github.com/BUTSpeechFIT/TS_SUPERB/blob/main/downstream/pvad/dataset.py#L142-L159)는 동시 발화 시 target speech를 우선한다. [공식 expert.py](https://github.com/BUTSpeechFIT/TS_SUPERB/blob/main/downstream/pvad/expert.py#L286-L294)는 tss AP와 micro-mAP를 별도로 계산한다.

SC가 강해도 cue 필요성은 유지된다. 감소하는 것은 NSMT 고유 구현의 추가 가치를 입증할 여지다.

**이 진단을 수정한다면 PVAD를 C-c의 탐색 1순위로 유지하는 데 동의한다.**

---

## P1-8. 점수의 산술적 적합성과 근거 등급의 적합성을 구분해야 한다

**근거** — R22, 164, 191, 205, 254–255행, AA1071–1116행, AT447–481, 611–619, 828행, CQ226–288행.

42개 protocol 행의 504개 항목을 대조한 결과는 다음과 같다.

| 검사 | 결과 |
|---|---:|
| 표기된 E등급 상한 위반 | 0 |
| A/B/C/D축 합계 불일치 | 0 |
| 총점 불일치 | 0 |

다만 E등급의 배정 근거에 문제가 있다.

### DCASE 파생 re-cue

CQ247–257행은 자체 training annotation 집계로 A1·A3·C1·C2·D2·D4에 E3를 부여했다.

[공식 DCASE Task 5](https://dcase.community/challenge2024/task-few-shot-bioacoustic-event-detection)는 평가 file별 단일 target을 지정한다. 자체 설계한 두 target 전환 protocol은 공식 정답 규칙으로 검증된 benchmark가 아니다.

AT611행은 동일하게 자체 구성한 CAP T2를 E2 이하로 제한한다. 이 기준을 일관되게 적용해야 한다.

| 항목 | 현재 | E2 상한 적용 |
|---|---:|---:|
| A1 | 8.0 | 7.5 |
| C1 | 11.0 | 9.0 |
| D4 | 5.0 | 3.7 |

이 세 항목만 고쳐도 총점은 **47.0 → 최대 43.2**, C축은 **17.0 → 최대 15.0**이다. 공식 규칙으로 직접 지지되는 항목과 자체 진단만으로 지지되는 항목을 다시 분리해야 한다.

### PMSM

AT447행의 G 평가 protocol에서 B1·B2에 사용한 Fig. 6.12는 Te에서 수행한 실험이다.

동일 split E3의 조건에 맞추려면 Te 분석을 별도 행으로 두거나 해당 근거를 E2로 처리한다. 현재 9점과 6점은 이미 E2 상한에 해당하므로 총점은 그대로 유지할 수 있다.

### M1–M10

R255의 ‘M5는 모든 행에서 미확인’도 수정한다.

AA825–827행은 M4·M5·M6의 적용 기여를 구분한다. CQ206–208행에서는 DCASE 파생 및 PVAD 행의 M5를 미확인으로 표시하지 않았다.

또 AA1113–1114행은 보조 후보에 필수 조건 확인 대기를 포함하며, 충분히 조사한 뒤 50점 미만인 후보의 제외 규칙도 명시한다. R22는 이 부분을 생략했다.

---

## P1-9. User-agent 사용을 한 번이라고 보고할 수 없다

**근거** — R253, 273–277행, AT120–123, 281–308행.

보존된 `scripts_accumulation_timescale/lit_search.py`를 읽었다. 실행하지 않았다.

7행에는 다음 설정이 있다.

```python
UA = {'User-Agent': 'Mozilla/5.0 (scoping-review client)'}
```

13–19행의 공통 `get()`은 이 값을 모든 요청에 적용한다.

해당 함수를 arXiv, Crossref, DBLP, Semantic Scholar, OATD 및 DART-Europe 검색이 사용한다. 실제 `lit_search_out.txt:14–35`에는 arXiv와 Crossref에서 1,055건을 가져온 기록 및 여러 실패 기록이 남아 있다.

따라서 다음 두 사실을 구분해야 한다.

- IEEE Xplore와 Paderborn 관련 별도 요청에서 browser-style 문자열을 사용했다는 조사자의 공개 기록.
- 보존된 학술 검색 스크립트가 여러 요청에 공통으로 Mozilla 형식의 user-agent를 설정한 사실.

실제 모든 HTTP 요청의 송신 기록과 실행 당시 코드가 완전히 같았는지는 **확인 못 함**이다. 차단을 성공적으로 우회했다거나 의도적으로 숨겼다고 단정할 증거도 없다.

그러나 ‘한 번뿐이었다’는 설명을 그대로 유지할 수는 없다.

**수정 방법**

다음 수준으로 공개한다.

> 별도 원문 접근 요청에서 browser-style user-agent를 사용했다는 기록이 있으며, 보존된 학술 API 검색 스크립트에서도 동일 계열의 문자열이 공통 요청에 설정되어 있었다. 실제 적용 횟수는 확인하지 못했다. 접근 제한이 걸린 원문은 미확인으로 유지했다.

R277의 ‘test 자료 열람을 하지 않았다’도 ‘test waveform과 정답을 이용한 모델 평가는 하지 않았으며, 공개 test enrollment map의 구조는 조사했다’로 수정한다.

---

# 3. Contribution별 novelty와 논리 사슬

## 3.1 C-a — Token-wise neuronal state update

**판정 — 독립 novelty는 제한적이다. C-c를 가능하게 하는 구조적 개선으로는 충분히 가치가 있다.**

| 단계 | 감사 의견 |
|---|---|
| 가장 가까운 선행 | [SpikeGPT §3.4](https://arxiv.org/html/2302.13939), [SeqSNN §3.3](https://arxiv.org/html/2402.01533), [sEMG Transformer Eq. 6](https://arxiv.org/html/2303.11860), [SpikeLite §§4.1–4.2](https://arxiv.org/html/2609.35097) |
| 추가한 것 | 각 chronological patch의 state trajectory를 유지하고 별도 반복 attention 경로에 위치별 query로 공급한다. |
| 왜 중요한가 | 같은 위치의 관측에서 이전 입력의 영향과 위치 자체의 영향을 개입으로 분리할 수 있다. |
| 지금 근거 | N34·N42의 학습 전 선형 복원, N48의 경로 개입이다. |
| 필요한 근거 | Calibrated M·P, local suffix를 유지한 shuffle 재학습, 순서 없는 집계, GRU, position-aware attention과의 V1 비교다. |

### 가장 중요한 누락 — 기존 NSMT 자체

기존 `NSMT/papers/NSMT.pdf` p.5 Fig. 3 및 attention 식을 직접 확인했다.

기존 원고에 이미 \(T=N\) 정렬과 dual pathway가 있다. 기존 구조에서 hippocampal embedding이 Q이고, Neocortex와 결합한 표현이 K/V다.

AA59–61, 274행도 이를 명시한다.

이 비교가 수정판의 중심 서사에 빠져 있다. 기존 구조를 아는 리뷰어에게는 가장 먼저 설명해야 할 발전이다.

**권장 영어 문장**

> We retain a neuronal state at each chronological patch and make the resulting trajectory available to a separate spiking attention pathway. This arrangement lets us trace how earlier observations influence the representation and prediction associated with a later patch.

---

## 3.2 C-b — Multi-timescale population LIF

**판정 — 고정된 시간척도를 가진 제약된 neuronal memory basis로 제시하면 방어 가능하다.**

| 단계 | 감사 의견 |
|---|---|
| 가장 가까운 선행 | PMSN의 diagonalized dynamics, DH-SNN, SpikeLite FSSE, Mega, SpikeWeave의 초록 인용 |
| 추가한 것 | 공통 patch current에 고정된 실수 decay와 입력 gain을 적용하고 학습 혼합으로 하나의 soma를 구동한다. |
| 왜 중요한가 | Tokenization을 고정한 상태에서 기억의 시간척도만 변경할 수 있다. 물리적 시간 단위와도 대응시킬 수 있다. |
| 지금 근거 | 초기 branch kernel의 비단일 지수 성질과 단일 지수 근사 오차다. |
| 필요한 근거 | Matched homogeneous branch decay, validation-selected single decay, 장·단기 복원력, 실제 학습된 kernel 및 예측 성능이다. |

특히 [Mega §§3.1–3.2, Eqs. 5–10](https://arxiv.org/html/2209.10655)는 학습 가능한 다차원 EMA로 문맥화된 표현을 만들고 Q/K에 사용한다. 이 선행 때문에 analog EMA-query는 C-b와 C-c 양쪽에서 핵심 대조가 된다.

AA431–441, 468–475행에 따라 H-fit의 6.63은 11-token 초기 kernel과 자유 gain 조건에서 얻은 값으로 한정해야 한다.

**권장 영어 문장**

> At a fixed patch resolution, we use four prescribed decay timescales to construct a neuronal memory basis. Their learned combination drives a resetting soma, allowing the temporal weighting of past observations to be varied independently of patch size and evaluated against matched homogeneous dynamics.

---

## 3.3 C-c — Membrane-guided spiking attention

**판정 — 가장 강한 기여다. 직접 interface와 경로 개입을 중심으로 설명해야 한다.**

| 단계 | 감사 의견 |
|---|---|
| 가장 가까운 선행 | MASSANet, SEDformer, TIM, sEMG Transformer, Mega, recurrent attention, 전문 미확인 SpikeWeave |
| 추가한 것 | 별도 patch-recurrent 경로의 graded pre-reset soma potential이 BN만 거쳐 다른 경로의 spike K/V를 읽는다. |
| 왜 중요한가 | 기억이 attention score에 개입하는 위치가 명확하며 K/V를 유지한 분석이 가능하다. |
| 지금 근거 | N48의 실제 예측 경로, N50의 readout별 복원력 차이, 비교한 L보다 적은 BN parameter다. |
| 필요한 근거 | Norm-controlled intervention, 상대 score 및 정답 margin, L·U·analog·recurrent query 비교, pre-reset과 post-reset·spike 비교다. |

[SEDformer §4.3.1, Eqs. 17–20](https://arxiv.org/html/2602.02230v2)의 구조를 다시 확인했다. 정규화된 projection에 EA-LIF mapping을 적용하며 Q/K에는 softplus가 포함된다. 별도 recurrent encoder의 membrane을 직접 Q로 쓰는 식은 제시하지 않는다. Mapping의 정확한 readout 종류는 해당 절만으로 확인할 수 없다.

현재 NSMT 구현은 `9565bfd18` 기준으로 다음과 일치한다.

- `classification/model.py:1096–1120` — query projection 및 query LIF 제거.
- `classification/layers.py:250–269` — spike K/V와 BN-only query.
- `classification/layers.py:283–320` — 실수값 attention score와 value 혼합.
- `classification/layers.py:355–360` — late fusion의 개입 위치.

**권장 영어 문장**

> We move neuronal history into the query-forming computation. At each patch, the batch-normalized pre-reset soma potential directly queries spike-based keys and values from a separate attention pathway. Path-specific interventions show that earlier inputs can affect predictions through later queries.

이 문장이 현재 가장 강하면서 안전하다.

---

## 3.4 전체 연결 — Introduction의 네 고리

사용자가 지정한 순서는 유지하는 것이 좋다. 다만 논리적으로 자동 성립하지 않는 연결을 명시해야 한다.

| Introduction 고리 | 성립하는 주장 | 추가 검증이 필요한 주장 |
|---|---|---|
| Token-wise update | 입력 순서에 따라 state가 진전한다. | 그 진전이 위치 대조보다 유용한가 |
| 순서·축적 | 누설 dynamics는 이력에 따라 다른 상태를 만들 수 있다. | 실제 과제가 순서와 축적을 동시에 요구하는가 |
| Multi-timescale population | 여러 decay가 시간 가중의 다양성을 제공한다. | 단일 decay보다 유리한가 |
| Membrane-guided attention | 해당 state가 직접 query를 구성한다. | 선택적 접근과 정답 예측을 개선하는가 |

특히 **순서 의존성과 다중 시간척도 필요성 사이에는 자동적인 논리적 함의가 없다.** 단일 지수 적분기도 순서에 민감하다. 여러 τ의 가치는 과제에 서로 다른 시간 간격의 정보가 존재한다는 별도 근거에서 출발해야 한다.

### 권장 Introduction 중심 문장

> A local observation can carry different implications depending on the history that precedes it. NSMT tracks this history through neuronal updates aligned with successive patches. A fixed set of decay timescales provides complementary temporal weightings of past inputs, and the resulting soma potential directly forms the query of a separate spiking attention pathway. This design makes it possible to examine how neuronal history shapes information access at each patch.

### 기존 NSMT 대비 발전을 강조하는 문장

> In the earlier NSMT formulation, neuronal memory contributed to the key–value representation. We move this memory to the query, giving the recurrent pathway a direct role in determining how the observation window is read.

이 두 문장을 함께 사용하면 ‘어떤 요소를 최초로 만들었는가’에 대한 부담을 줄이면서 실제 구조 변경의 의미를 전달할 수 있다.

---

## 3.5 평가 protocol

**판정 — 잠재적으로 모델 구조만큼 중요한 기여다. 현재는 제안 단계다.**

[Memory in Deep Time-Series Models §10.6](https://arxiv.org/pdf/2609.06006#page=42)는 저장, 접근, 예측을 분리해야 한다는 연구 동기를 제공한다. [EBES §5.2.3, Table 5](https://arxiv.org/html/2410.03399v2)는 실제 dataset에서 순서의 중요성이 비교적 작을 수 있음을 보여 준다.

R223의 다섯 질문은 이 문제에 적절하게 대응한다.

다만 CAMELS에서 V1, PMSM에서 V2, PVAD에서 V3를 각각 수행하는 것만으로 ‘같은 과제와 protocol에서 모든 대조를 결합했다’는 공백을 채웠다고 주장할 수 없다.

**최소 한 개의 공통 과제에서 주요 대조를 함께 실행하는 설계**가 필요하다. 세 primary dataset은 각 가설을 집중적으로 시험하는 별도 역할로 두면 된다.

**현재 사용할 수 있는 영어 문장**

> We propose an evaluation protocol that separates historical decodability, the influence of history on attention, predictive utility and the contribution of spiking dynamics. The protocol combines matched recurrence controls, order perturbations, timescale comparisons and interventions on the query pathway.

공개 code, split, 실제 결과가 갖춰진 뒤에는 수행 결과를 반영한 문장으로 변경할 수 있다.

---

# 4. AA rubric 점수 및 상태 표본 감사

AA의 항목별 상한은 다음과 같다. 수정판의 소수 첫째 자리 내림 정책을 적용했다.

| 배점 | E3 | E2 | E1 |
|---:|---:|---:|---:|
| 12 | 12 | 9 | 4.8 |
| 10 | 10 | 7.5 | 4 |
| 8 | 8 | 6 | 3.2 |
| 5 | 5 | 3.7 | 2 |

## 4.1 기여별 상위 후보 검수

| 기여 | 후보 | A/B/C/D | 총점 | 산술 | 근거·상태 판정 |
|---|---|---|---:|---|---|
| C-a | CAMELS-US 발표 | 14.5/10/5/24.5 | 54.0 | 적합 | Pending 타당. M2·5·7 미확인, M9 문제 |
| C-a | CAMELS-US train-only | 13.5/10/5/20.7 | 49.2 | 적합 | Pending 유지. M9 충족 단정 보류 |
| C-a | Cascaded Tanks | 18/6.5/3.5/21.5 | 49.5 | 적합 | Diagnostic only 타당. 시스템 하나 |
| C-a | CAP T1 | 19/5/6/18.5 | 48.5 | 적합 | Pending 타당. M3·M9 문제 |
| C-a | CAP T2 | 18.5/5/6.5/13.2 | 43.2 | 적합 | Diagnostic only 타당. 파생 label |
| C-b | PMSM 학위논문 | 19/15/4/22.5 | 60.5 | 적합 | Pending 타당. B1·B2의 G/Te 근거 구별 필요 |
| C-b | PMSM cold-start | 16.5/12.5/4/19.2 | 52.2 | 적합 | Pending 타당. 선별 절차를 고친 뒤 M9 재판정 |
| C-b | GEFCom | 13/10/4/16.9 | 43.9 | 적합 | Pending 타당. B2 근거 약함 |
| C-c | PVAD 공식 | 15.5/2/19/20 | 56.5 | 적합 | Pending 타당. 공식 pair 존재 확인 |
| C-c | PVAD prefix 파생 | 15.5/2/19/14 | 50.5 | 적합 | Pending 유지. C2의 신규 개입 구현 근거와 공식 pair 근거 분리 |
| C-c | DCASE 공식 | 10.5/4/11.5/23 | 49.0 | 적합 | 자연 paired switch가 부족함 |
| C-c | DCASE re-cue | 14/3/17/13 | 47.0 | 적합 | E3 과다 배정. 현재 기준으로는 최대 43.2 |

근거는 AT445–519, 571–582, 598–619, 634–645, 797–824행 및 CQ203–288행이다.

Cascaded Tanks의 FIR 1.43과 GRU 0.396은 [Champneys Table 3](https://arxiv.org/pdf/2405.10779v2#page=5)에서 확인했다. 이 비교가 9-sample window와 recurrent model 사이의 차이라는 수정판 해석은 적절하다.

**어느 후보도 AA의 주 후보 또는 기여별 특화 선정 조건을 충족하지 못한다는 핵심 결론은 유지된다.**

---

## 4.2 기여별 1순위와 가장 싼 반증 진단

| 기여 | 1순위 권고 | 판정 | 권장하는 첫 진단 |
|---|---|---|---|
| C-a | CAMELS-US train-only | 유지 | 최근 30일·계절·유역을 통제한 matched history 비교 |
| C-a 기전 | CAP T2 | 유지 | 고정 scorer label과 detector 기반 입력을 분리한 shortcut 재평가 |
| C-b | PMSM cold-start | 유지 | Tr/V 내부에서 단일 대 다중 EWMA 선형 적합 |
| C-c | TS-SUPERB PVAD | 유지 | Dev paired frame에서 cue-free·dominant·frozen SC의 동일 metric 비교 |

여기에 **dataset과 독립적으로 가장 먼저 수행할 C-c 진단**은 기존 F·M checkpoint의 K/V 고정 및 query norm 통제 개입이다.

새로운 과제를 학습하기 전에 지금 모델에서 상대적 attention weighting 변화가 관측되는지 확인할 수 있기 때문이다.

---

# 5. P2 — 고치는 것이 좋음

| 번호 | 근거 | 지적 및 수정 방법 |
|---|---|---|
| 1 | R118, 258, 277, `cap_exact_pairs.py:109–170`, `cap_exact_out.txt:1–28` | 2,081은 사례 재사용을 방지한 최대 matching 수다. 108개 recording 안에서 사례가 반복되므로 독립 표본의 실효 수라고 표현하지 않는다. Lookup과 threshold 적합은 Stage 1이다. |
| 2 | R118, AT887–889, [CAP.m](https://physionet.org/content/capslpdb/1.0.0/CAP.m) | T1은 공식 코드에서 재구성한 membership이고, 공식 반환값은 CAPtime과 rate다. Gap은 앞선 A-phase 종료부터 다음 A-phase 시작까지다. Detector 후속 실험에서는 scorer label과 평가 subset을 고정하고 detector는 입력에만 사용한다. |
| 3 | R55–64, PA174–176, 208 | [SpikF App. A.1](https://openreview.net/pdf?id=5jlvLwoO1n#page=13)는 shuffle 비교와 0.8% MAE 차이를 보고하지만 재학습 여부를 확인할 수 없다. 네 종류 모두 확인됐다는 문장을 수정한다. [HG-RSNN Table 1](https://arxiv.org/html/2612.17247)은 gated resetting 제거 실험이다. Full AUROC 0.91±0.00, −F 0.78±0.17, −S 0.91±0.01이다. Memoryless NoTD와 별도 분류한다. |
| 4 | R91, 104, [Modern Neuromorphic AI §§II-C–D](https://arxiv.org/html/2601.00245) | Intra-token은 token 내부 channel 연산, inter-token은 token 사이 정보 결합이다. Data time과 simulation time의 동의어로 인용하지 않는다. SeqSNN의 \(T_s=4\)와 한 token당 한 step도 구별한다. |
| 5 | R146, 152–164, AT86–92, 124 | [학위논문 Table 6.5](https://digital.ub.uni-paderborn.de/download/pdf/7664038.pdf#page=101)는 10회 반복 중 최저 MSE다. 초기 정답 온도를 주면 모든 recurrent model이 EWMA를 필요로 하지 않는다는 일반화는 삭제한다. G가 limit normalization의 fit 범위에 포함됐는지는 확인되지 않았다. |
| 6 | R191–193, CQ30–32 | [TS-SUPERB §III-B/E](https://arxiv.org/pdf/2505.06660#page=3)에서 BLSTM은 target extractor이고, PVAD decoder는 linear+softmax다. [LICENSE.NTT Exhibit A](https://github.com/BUTSpeechFIT/TS_SUPERB/blob/main/LICENSE.NTT#L33-L84)에 dev/test map 파일도 명시되어 있다. 별도 자유 이용 허가가 확인되지 않았다고 적되, Exhibit A 수록 사실을 반영한다. |
| 7 | R22, 100, 116, 238, AA961–971, 1333–1347 | AA의 regression local-only 선별 제안은 5%, 순서 없는 대조 대비 추가 이득과 V1 제안은 3%다. 보고서가 자체 3% 기준을 선택하는 것은 가능하다. AA의 서로 다른 기준과 구별하고 사전 고정 증빙이 없는 항목은 ‘사전 등록 예정’으로 표시한다. |

---

# 6. P3 — 표현 수정

### P3-1. 현재 증거의 수치와 분모를 더 정확하게 적을 것

R79, 87, 102, 177행.

- LOG26067행에서 bias 켬 P−M은 +0.135%p, 5/5, bar only다. 표의 ‘–’를 실제 값으로 바꾼다.
- LOG22240–22252행에서 ETT lag 3의 약 85%는 \((0.4463-0.1644)/(0.4970-0.1644)=84.76\%\)라는 **추가 linear-probe \(R^2\)의 비율**이다. 보유 정보량 자체의 비율로 표현하지 않는다.
- LOG24117–24133행에서 28,672는 4,096 beat × 7개 source intervention이다. 서로 다른 28,672개 sample로 오해되지 않도록 분모를 명시한다.

### P3-2. ‘attention 안은 spike’라는 표현을 정밀하게 쓸 것

R51, 170행.

현재 계산에서는 Q, attention score, value 혼합 결과가 실수값일 수 있다.

> A graded membrane query interacts with binary spike keys and values.

이 문장이 구현에 부합한다.

### P3-3. 정량적으로 보이는 novelty 개수 주장을 줄일 것

R3, 43, 213행.

‘다섯 특징 중 셋 이상을 가진 연구는 없었다’는 문장은 모든 논문에 대한 일관된 feature matrix가 공개되지 않아 재검증하기 어렵다. 미확인 특성을 부재로 계산할 위험도 있다.

> Among the studies whose mechanisms we could verify, we did not identify the full combination of these design choices.

이 정도면 충분하다.

---

# 7. 학술 DB 탐색 범위와 정직성

| 검사항목 | 판정 | 근거 |
|---|---|---|
| Scoping review 표기 | 적절 | R271–275 |
| PA 핵심 검색 7,316건 | 산술 확인 | PA262–293 |
| AT 검색 1,055건, 고유 제목 983개 | 보존 로그 확인 | `lit_search_out.txt:14–35` |
| CQ 검색 3,011건, 고유 제목 1,852개 | 노트 합계 대조 | CQ409–426. 원시 검색 결과 파일은 확인 못 함 |
| 세 노트 합계 11,382건 | 정확 | 7,316 + 1,055 + 3,011 |
| 노트 간 중복 미제거 | 정직하게 공개 | R273 |
| OpenAlex·Semantic Scholar·DBLP 실패 | 적절히 공개 | PA309–315, AT287–304, CQ421–423 |
| OATD·DART-Europe 403 | 보존 로그 확인 | `lit_search_out.txt:31–33` |
| 인용 추적 및 주요 유료 DB 미검색 | 적절히 공개 | R275 |
| User-agent 한 번 사용 | **수정 필수** | `lit_search.py:7, 13–19, 76–149` |
| Test 자료 미열람 | 범위 수정 필요 | CQ100에서 test map 집계를 명시 |

추가로 PA의 OpenReview는 검색식별 최대 600건이고 CQ의 OpenReview는 검색식별 100건이다. AT의 Crossref는 첫 200건만 가져왔다. 세 노트가 모두 동일한 pagination 정책을 사용한 것으로 읽히지 않게 해야 한다.

전수성을 회복해야만 보고서를 사용할 수 있는 상황은 아니다. 현재 범위를 정확히 설명하고, 해소되지 않은 선행 위험을 남긴 채 제한된 결론을 내리는 것이 타당하다.

---

# 8. 확인한 것과 확인하지 못한 것

## 직접 확인한 것

### 선행 연구 원문

- [MASSANet 공개 초록](https://link.springer.com/chapter/10.1007/978-981-92-8122-0_16)의 pre-reset membrane attention-score 구성.
- [PMSN §§IV–V](https://arxiv.org/html/2408.14917v2)의 일반 compartment 및 diagonalized recurrence.
- [TIM Eq. 7](https://arxiv.org/html/2401.11687)의 historical query 혼합.
- [Mega §§3.1–3.2](https://arxiv.org/html/2209.10655), [SEDformer §4.3.1](https://arxiv.org/html/2602.02230v2)의 Q/K 구성.
- [SpikeGPT](https://arxiv.org/html/2302.13939), [SpikeLite](https://arxiv.org/html/2609.35097), [SeqSNN](https://arxiv.org/html/2402.01533), [sEMG Transformer](https://arxiv.org/html/2303.11860)의 token 및 neuronal dynamics 관련 본문.
- [NSA Table 2](https://arxiv.org/html/2505.22035), [Ma et al. Table I](https://arxiv.org/html/2502.09449)의 NoTD 결과.
- EBES, SpikF, HG-RSNN, memory survey의 관련 본문 및 표.

### Dataset 및 protocol 원문

- Kirchgässner 2024 학위논문의 Tables 6.1–6.5와 Fig. 6.12 설명.
- [TNN Table III](https://arxiv.org/pdf/2103.16323#page=7)의 OLS 4.47, 81 features, 328 parameters.
- [TNN 공식 notebook](https://raw.githubusercontent.com/wkirgsn/thermal-nn/main/TNN_pytorch.ipynb)의 전체 자료 정규화와 정답 초기화.
- [complexNDM Table IV](https://arxiv.org/html/2511.16093v1)의 pfNDM 재인용.
- Addor, Kratzert, Gauch, Wang & Karimi의 관련 기간 및 결과.
- CAP.m, DCASE 공식 규칙 및 [2024 결과 65.2](https://dcase.community/challenge2024/task-few-shot-bioacoustic-event-detection-results).
- [TS-Haystack v6 Table 10](https://arxiv.org/html/2602.14200v6)의 Sleep·LTAF 자연 구간.
- [REAL-T 공식 사용 조건](https://huggingface.co/datasets/REAL-TSE/REAL-T/blob/main/README.md)의 DEV 포함 학습 제한.
- TS-SUPERB 원논문, test map 1,000행, 준비 코드, label과 metric 계산, LICENSE.NTT.
- Personal VAD 원 결과와 공개 재현 결과.

### 저장소와 감사 기록

- AA 원문, AB 원문, 수정판 283행, 재조사 노트 3개와 관련 스크립트.
- 기존 `NSMT/papers/NSMT.pdf`의 두 경로 및 Q/K/V 역할.
- `9565bfd18`의 모델 구현과 E18 결과 기록.
- LOG의 qa16, N34, N48 관련 수치.
- 점수 42행, 504개 세부 항목의 상한 및 합계.
- CAP 보존 출력 및 계산 코드. 원자료를 사용한 재실행은 하지 않았다.

## 확인 못 함

| 대상 | 확인하지 못한 범위 |
|---|---|
| SpikeWeave | 원문 직접 접근, 전문, decay 구성, 최종 Q/K 형태, pathway topology |
| MASSANet | 공개 초록 이후 전문 및 정확한 Q/K/V 구현 |
| [Sci. Sin. Inf. 2026](https://doi.org/10.1360/SSI-2025-0376) | 논문 본문과 attention 식. 저자 페이지의 서지 정보만 확인 |
| DH-SNN | 전문 재열람. Nature 접근 오류와 PMC bot check로 중단 |
| [Advanced Science 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13502350/) | 이번 감사의 원문 재확인. Browser check로 중단 |
| SEDformer | 공개 구현의 EA-LIF readout 종류 |
| ISIE 2019 | 단일·다중 EWMA 실험의 세부 내용 |
| Kaggle PMSM 및 HydroShare | 현재 배포본의 정확한 재사용 조건 |
| PVAD dev map | 1,500쌍 독립 재집계 |
| DCASE·REAL-T | 자체 annotation 집계 124쌍 및 1,809/1,991의 원자료 재계산 |
| 검색 운영 | 전체 HTTP 송신 기록, user-agent 실제 적용 횟수, 모든 검색·채점 기준의 사전 동결 증빙 |
| 후속 실험 | Matched homogeneous, analog EMA-query, calibrated M/P, norm-controlled query intervention |

---

# 9. 사용자 요청 2번에 대한 최종 감사 의견

**수정판을 그대로 사용자에게 최종 답으로 전달하는 것은 권하지 않는다. 위 P1을 고친 뒤 사용하면 된다.**

현재 가장 좋은 논문 전략은 다음 세 가지 기여를 하나의 연구 질문 아래 배치하는 것이다.

1. **C-a** — 관측 순서에 따라 진전하는 patch별 neuronal history를 형성한다.
2. **C-b** — 고정된 patch 해상도에서 서로 다른 시간 가중을 제공하고, 그 역할을 matched control로 시험할 수 있게 한다.
3. **C-c** — 축적된 neuronal history를 attention query에 직접 연결하여, 이전 관측이 정보 접근과 예측에 미치는 경로를 분리해 분석한다.

여기에 평가 protocol을 실증적 기여로 추가한다.

논문의 핵심 메시지로는 다음 문장을 권한다.

> **NSMT gives neuronal memory a direct role in attention by using the evolving pre-reset membrane potential of each patch as its query. This design allows us to investigate when retained history changes information access and whether those changes improve time-series prediction.**

이 주장은 MIT-BIH의 F−L +0.044/−0.107%p, F−P −0.252/−0.270%p, ETTh2의 E18 실패와 양립한다. Analog EMA와 matched homogeneous 대조가 아직 없는 상황에서도 방어할 수 있다.

**Dataset 권고는 CAMELS-US, PMSM, TS-SUPERB PVAD를 유지한다.** 세 곳 모두 탐색 우선순위이며 확인 실험 적격성이 확정된 후보는 없다. 특히 PMSM은 선행 연구가 이미 단일·다중 EWMA를 비교했다는 점 때문에 오히려 좋은 연구 질문을 제공한다. 이미 알려진 시간척도 계산을 neuronal query에 넣었을 때 무엇이 달라지는지를 직접 검증할 수 있기 때문이다.

이번 감사는 읽기 전용으로 수행했다. 파일 생성·수정, `ASSESMENT.md` append, 모델 학습, 접근 제한 우회 및 user-agent 위장은 수행하지 않았다.