# Codex 감사 BM — contribution 재검토 및 dendrite-only Neocortex 검토

검토 기준은 `SOURCE_COMMIT.txt`의 `025553044`와 PAPER_DRAFT v0.3.56이다. 지정된 자료만 읽었으며 파일 수정, 실험 실행, 다른 thread 접근은 하지 않았다.

이하 `P`는 `docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md`, `Log`는 `docs/MODI_PROJECT_LOG.md`, `BM`은 `my_draft_BM.md`를 뜻한다.

## 종합 결론

| 검토 항목 | 감사 판단 |
|---|---|
| 질문 2에 대한 답 | 용어 혼동과 과장 지적은 타당하다. 그러나 실제 과제에서 기억 이득이 한 번도 확인되지 않았다는 결론에는 명백한 반례가 있다. |
| Contribution 방향 | **C-a와 C-c를 결합한 구조적 기여를 유지하고, C7의 개입 분석을 중심 실증 기여로 올리는 방향**을 추천한다. |
| C-b | 구현 세부로만 내리는 것은 지나치다. 독립적인 성능 기여에서는 격하하되, 분석 가능한 기억 동역학의 설계로 남긴다. |
| Late fusion | 기본값 변경은 보류한다. SHD의 역전은 주요 반대 결과로 전면에 보고한다. |
| Dendrite-only 제안 | 연구 가치가 있다. 특히 시간척도별 상태가 soma에서 합쳐지는 문제를 직접 시험할 수 있다. 현재 근거로 기본 구조를 교체하기에는 이르다. |
| 비용 | 초안의 4.8배, 1.14배 계산은 조건부로 맞다. 전체 구조의 예상 energy로 제시하면 부정확하다. |
| 미보고 사항 | §4는 상당히 불완전하다. qa24·25·27 결과와 여러 절차상 공개 사항이 빠졌고, linrec의 spike flip 설명은 사실과 다르다. |

---

# A. 질문 2에 대한 coordinator 답 검증

## A.1. 가장 정확한 한 문장 답

> **아니요. 재확립안 A의 취지는 분류와 forecasting 모두에서 과거 상태의 전달이나 직접 membrane query 결합이 일관된 과제 성능 이득을 준다는 근거가 아직 부족하다는 것이지만, 설정에 따라 기억 전달의 이득이 확인된 사례도 있으므로 ‘이득이 생기지 않는다’는 표현은 정정해야 합니다.**

근거는 N19, N38, N54, N56–N59, N71, N74, N75다.

따라서 BM:15의 **“반만 맞다”보다는 위와 같이 직접 답하는 것이 정확하다.** 사용자가 질문한 범위와 coordinator가 잘못 일반화한 범위가 다르기 때문이다.

## A.2. §1 표 전수 대조

먼저 판정 용어를 구분해야 한다.

- `better / worse / no clear difference`는 효과 크기와 seed 방향에 따른 판정이다.
- `pass / below`는 채택 기준이다.
- `shown / bar only / not shown / reversed`는 해당 실험의 등록된 종합 판독이다.
- 실험마다 종합 판독 규칙이 다르다. 특히 E1은 채택 기준으로 최종 결정을 내렸고, qa30에는 별도 활성 검사가 있다.

근거는 P:53–57, Log:18641–18650, 25774–25780, 33323–33347이다.

아래에서 `ncd`는 `no clear difference`다. 분류 수치는 특별한 표시가 없으면 %p이고, ETT의 R은 쌍별 상대 MSE 변화율 평균이다.

| BM 행 | 비교 | 대조 결과 및 정정 |
|---|---|---|
| 23 | MIT-BIH F − D, bias 끔 | +0.555, 5/5, better, shown. 일치. N57 |
| 24 | MIT-BIH F − D, 켬 | −0.398, 0/5 양수, ncd, below, not shown. 수치 일치. N57 |
| 25 | SHD F − D | +7.412, 5/0, better, shown. 일치. N75 |
| 26 | ETT F − D | −0.50%, 9/12, ncd, below. ETTh1 −1.23%, 6/6, better는 dataset별 보고. 일치. N19·20 |
| 27 | SHD F − S | +8.330, 5/0, better, pass. 일치. N75 |
| 28 | MIT-BIH F − S | +0.434, 4/5, ncd **bar only** / −0.207, 1/5, ncd not shown. 끔의 bar 판독 누락. N57 |
| 29 | ETT F − S | −0.37%, 8/12, ncd, below. ETTh1 −1.56%, 6/6, better는 보고. 일치. N19·20 |
| 30 | MIT-BIH F − M | +0.281, 4/5, ncd bar only / −0.135, 2/5, ncd not shown. 일치. N57·58 |
| 31 | MIT-BIH F − M_cal | +0.21604, 5/5, ncd bar only. 일치. N74 |
| 32 | SHD F − M | +5.194, 3/2, ncd. **bar pass지만 memory note는 not shown이고 활성 fail**이다. N75 |
| 33 | ETT F − M | +0.08%, 6/12, ncd, below. 일치. N19 |
| 34 | MIT-BIH F − L | +0.044 / −0.107, 두 설정 모두 3/5 양수, ncd below, not shown. 일치. N58 |
| 35 | ETTh2 F − L | +1.41%, 1/3, ncd, below. 일치. N59 |
| 36 | SHD F − L | −2.915, 1/4, worse. 결합 label은 **reversed**다. N75 |
| 37 | MIT-BIH F − Qs / QKs | +0.2520, 3/2, ncd **bar only** / −0.0423, 3/2, ncd not shown. 첫 비교의 판독 누락. N71 |
| 38 | MIT-BIH F − U | +0.537, 4/5, better shown / −0.002, 2/5, ncd not shown. 일치. N57·58 |

원자료 대조 위치는 Log:18801–18819, 25463–25480, 26047–26070, 26591–26604, 33503–33509, 33934–33942, 34109–34117 및 `docs/qa30_summary.md:5–28`이다.

**표에 기재된 평균 수치 자체에서 중대한 산술 오류는 발견하지 못했다. 문제는 누락된 비교와 판정의 해석에 있다.**

## A.3. 결론을 바꾸는 누락 — 기억 효용의 양성 결과

BM:42의 다음 문장은 틀렸다.

> “과거 기억을 들고 가는 것(F − M, F − M_cal)의 이득은 어느 실제 과제에서도 등록 기준으로 shown이 아니다.”

다음 결과를 포함해야 한다.

| 실험 | F − M 결과 | 근거와 해석 |
|---|---:|---|
| MIT-BIH 46 token, 32-sample 문맥, 저장 protocol test | **+0.51%p, better, bar pass** | N54, Log:24959–24965. 3 seed 모두 양수. seed 42 제외 시 +0.22, 11 token과의 interaction은 불명확 |
| MIT-BIH 24 끝점, c8, bias 끔 | **+1.955%p, better** | N56, Log:25426–25431. validation 단계 |
| MIT-BIH 24 끝점, c32, bias 끔 | **+0.590%p, better** | N56. validation 단계 |
| ETT 입력 336, H720, 4 dataset | **R −1.72%, 8/12, better, pass** | N38, Log:22428. 사전 등록 실험의 보고 행. checkpoint 선택 문제와 ETTh1 영향이 큼 |
| ETT 구 설정, mean head, ETTm1 / ETTm2 | **−10.80% / −2.57%, 각각 6/6, better, pass** | N09 관련 Log:14765–14770. 순서를 읽지 못하는 head를 사용한 구 설정 |

특히 N54는 validation이나 합성 과제도 아니다. **실제 MIT-BIH test의 사전 등록된 비교**다.

다만 이 양성 결과를 통해 곧바로 기억 내용의 독립적 효용을 주장할 수도 없다.

- N54의 46-token 구성은 11-token 기준 대비 energy가 4.207배이고, 기억 gap 증가 interaction이 확인되지 않았다.
- N38은 입력 336에서 F의 12개 checkpoint 중 10개가 첫 epoch에서 선택됐다. N40은 checkpoint 선택의 불안정성을 보여준다.
- 기존 M은 state를 지우면서 Neocortex 발화와 일부 gradient도 크게 약화시킨다. 따라서 F − M에는 이 효과들이 함께 들어 있다.
- 구 mean head는 F 자체도 flat head보다 오차가 높았다.

근거는 N38, N40, N54, N74, P:476–482, Log:14767–14771이다.

**올바른 결론은 기억 효용이 설정에 따라 달라지며, 현재 선택한 대표 설정에 걸쳐 일관되게 확립되지 않았다는 것이다.**

## A.4. 추가해야 할 핵심 비교

### ① 모델 전체의 성능과 C6

| 비교 | 결과 | 해석 |
|---|---|---|
| ETT 16칸, 규칙 (a), F vs SpikF | MSE 0.3682 vs 0.3700, MAE 0.3804 vs 0.3819 | 공개 인쇄값 대비 등록 line pass. MSE 10/16칸 우위. N01·02 |
| 같은 비교의 energy | 20.13 µJ, SpikF 추정의 0.0222배 | synaptic-operation 추정치. N01 |
| ETT 16칸, 규칙 (b), F vs SpikF | 0.3699 / 0.3819, margin +0.0000676 / −0.0000119 | 등록 line fail. N68 |
| ETT 16칸, 규칙 (b), F vs Spikformer(DE) | R +0.215%, 22/48, ncd | 아래쪽 채택 기준도 미충족. N68 |
| ETT 입력 336 H720, F vs D | R −2.441%, 9/12, better | 집계 결과. 새 dataset들만 보면 ncd. N24·40 |
| AD 규칙 (a), F vs D | AUC-PR −0.04%p, ncd. PA-F1 −1.45%p, worse | AD 우위 없음. N26 |
| AD 규칙 (b), F vs D | AUC-PR −0.009%p, PA-F1 −0.953%p | 둘 다 ncd. N68 |
| Sleep-EDF 구 설정 | F − M +0.71, F − S +0.45, F − D +0.67 | 모두 ncd. N07 |

SpikF와 Spikformer(DE)는 다른 비교 대상이다. BM §1 표에는 전자에 대한 핵심 근거가 통째로 빠졌다.

또한 규칙 (a)는 qa21 test를 본 뒤 선택됐다. SpikF의 공개값 인쇄 오차를 고려하면 MAE margin 하한은 0.000990으로 등록 line 0.001에 조금 못 미친다. Energy도 16칸 중 12칸은 H720 checkpoint의 출력층 shape만 바꾼 추정이다.

근거는 P:579–611, Log:30029–30067, 30212–30226이다.

**추가 발견:** P:611과 Log:30219–30222의 “규칙 (a) D8은 H720 네 칸에만 있다”는 설명은 재점검이 필요하다. Log:18625–18632, 18786–18794에는 ETTh1·ETTm1 H96 D8 신규 6 run이 있고, Log:26285–26291, 26647–26657에는 ETTh2·ETTm2 H96 D8 신규 6 run도 있다. 16칸 전체 비교가 아직 없다는 결론은 맞지만, 36 run이 추가로 필요하다는 산정은 기존 H96 행의 재사용 가능성을 확인한 뒤 확정해야 한다.

### ② 기억·위치·결합 방식의 구분

| 비교 | 결과 | 의미 |
|---|---|---|
| MIT-BIH F − 반복 대조 | +0.549 better / −0.104 ncd | bias 끔에서 T=N 구성의 긍정 결과. N57 |
| MIT-BIH F − P | −0.252 / −0.270, 모두 not shown | 학습 절대 위치 대조 대비 우위 미확립. N58 |
| MIT-BIH P − M | +0.533 shown / +0.135 bar only | 위치 table의 효과가 적어도 특정 설정에서 확인됨. N58 |
| MIT-BIH L − LM | +0.334 / +0.202, 모두 bar only | L의 기억 효용도 뚜렷하지 않음. N58 |
| MIT-BIH 기억 gap의 결합 방식 interaction | −0.053 / −0.337 | 모두 no clear interaction. N58 |
| ETTh2 F − FR / P | +2.19% / +2.01%, 모두 worse | prefix history utility 실패. N59 |
| SHD F − P | +4.947, 4/1, better | P 활성 fail로 수치만 보고. N75 |
| MIT-BIH Qs − QKs | −0.2943, 1/4, ncd, reverse bar only | qa29의 핵심 routing 비교. N71 |

특히 BM:42는 F − L과 F − Qs/QKs를 같은 의미의 결합 방식 비교로 묶었다. Qs도 history를 query로 넣는다. F − Qs는 readout 값과 projection, query neuron을 함께 바꾸며, Qs − QKs가 key 출처를 바꾸는 비교다.

근거는 N58·71, Log:33542–33554이다.

## A.5. 세 가지 구분에 대한 판단

| 구분 | 감사 판단 |
|---|---|
| 용어 | 타당. forecasting error, classification performance, prediction change를 구분해야 한다. qa25의 Q2는 출력 변화 기준이다. N72 |
| 과장 | 타당. ncd는 효과 부재나 동등성의 입증이 아니다. 비열등성 검정 역시 그 자체로 완전한 동등성을 입증하지 않는다. Log:30127 |
| 범위 | 방향은 타당하나 불충분하다. 모델 전체, 경로 제거, 순서, state 전달, 위치, readout, 결합 위치를 분리해야 한다. 특히 N38·54·56의 양성 결과가 필요하다. |

---

# B. Contribution 방향 재검토

## B.1. 재확립안 A 원문의 문제

### 문제 1. C7을 중심으로 올리면서 연구 결과를 지나치게 부정적으로 축약했다

BM:7의 표현은 다음 두 결과 사이의 관계를 실제보다 강하게 해석한다.

1. 고정 weight에서 과거 입력의 변화가 attention을 바꾼다.
2. 별도로 재학습한 일부 대조에서 성능 우위가 확인되지 않았다.

두 결과는 서로 다른 실험으로 얻었다. 이들을 결합해 **접근이 성능 이득을 발생시키지 않는다는 인과적 결론**을 낼 수 없다.

더욱이 N38·54·56에는 실제 양성 결과가 있다.

C7의 중심 발견은 아래처럼 설정하는 편이 더 강하다.

> **기억의 선형 복원 가능성, attention을 통한 접근, 고정 모델의 의존성, 재학습 후의 성능 효용은 각각 별도로 측정해야 하며, 실제로 이 판정들은 과제와 설정에 따라 일치하지 않는다.**

근거는 P:260–271, 614–628, N19–22, N34, N37, N42–45, N54, N64, N69–75다.

### 문제 2. C-a의 가장 좋은 근거를 SHD로 대체하려 한다

BM:8에서 SHD를 C-a의 중심 근거로 두는 것은 권하지 않는다.

SHD에서는 다음까지만 확인됐다.

- 정상 순서 F가 순서를 섞어 재학습한 S보다 높다.
- F가 frame 순서 불변 Spikformer(DE)보다 높다.
- M과 P 활성 검사는 실패했다.
- 학습된 F를 고정한 순서 개입은 등록 실험에 없다.

C-a의 직접적인 표현 근거는 여전히 N22·34·42다. 특히 N34는 2·3·4 token 전 복원 개선분의 65·85·87%가 학습 전 동역학에 이미 존재한다는 중요한 결과다.

SHD는 **외부 과제에서의 조건부 성능 근거**로 두는 것이 적절하다.

근거는 N22, N34, N42, N75, Log:33169–33193, 34275–34297이다.

### 문제 3. C-b를 지나치게 버렸다

N70은 C-b의 성능 우위를 약화시키지만, 좋은 분석 자료다.

- 학습 후에도 τ4의 absolute window gain 비중이 모든 조사 대상 population neuron에서 가장 크다.
- 전체 branch 억제에서는 τ4 제거 손해가 크다.
- 학습 표본 RMS를 맞추면 MIT-BIH에서는 방향이 바뀌고 ETT에서는 불분명하다.
- 선형 branch 합은 관찰한 짧은 window에서 단일 지수로 잘 근사된다.

이는 시간척도별 기여를 해석할 때 **시간상수와 신호 크기를 함께 통제해야 한다**는 구체적인 진단 결과다.

따라서 C-b를 단순 구현 설명으로만 밀어내는 것은 아깝다. 다만 이질적인 τ가 필요하다거나 네 기억 척도를 의미 있게 학습했다는 주장은 철회해야 한다.

근거는 N63·66·70, Log:32539–32572, 32605–32627이다.

### 문제 4. C-c를 정확도 비교에 지나치게 종속시켰다

현 구조의 강점은 확인된 계산 경로에 있다.

K/V 및 bias를 고정하면 attention LIF 이전의 변화는 다음과 같이 표현된다.

\[
\Delta Z=\gamma\,\Delta QK^\top V
\]

이는 고정된 model 내부에서 history를 바꾼 뒤, query와 상대·공통 score 성분을 따로 조작할 수 있게 한다.

이 설계에서 N73은 특히 가치가 있다. 마지막 Neocortex 층의 동일 위치·동일 channel에서 soma spike가 유지되는 변화만으로도 attention score와 일부 예측이 바뀌었다.

다만 다음 한계가 있다.

- Q-only 진입점은 Qs도 공유한다.
- N73은 N64와 같은 표본을 재사용한 사후 후속 분석이다.
- 변화가 관찰됐다고 해서 예측 정확도 향상이나 spike routing의 정보 손실이 증명되지는 않는다.
- 상대 성분과 공통 성분의 효과는 후속 비선형 계산에서 단순 가산되지 않는다.

근거는 P:231–244, N64·71·73, Log:33544–33546, 33768, 33850–33863이다.

## B.2. Coordinator 수정판 §3 평가

수정판은 원문보다 분명히 낫다. 그러나 다음 보강이 필요하다.

| BM | 평가 |
|---|---|
| 85, C7 | 접근과 효용을 구분한 점은 좋다. MIT-BIH·ETT·SHD 모두에서 동일한 접근 진단을 완료한 것처럼 읽힐 수 있다. SHD에는 N64식 검증이 없다. |
| 86, C-a | N22·42는 이전 token 복원 근거다. 순서의 모든 성질을 해독했다는 뜻으로 확대하면 안 된다. N34·45·48도 포함해야 한다. |
| 87, C-c | 합리적이다. 다만 N73의 unchanged-spike 결과를 전면에 두고 N50·71·75를 반대 근거로 붙인다. |
| 88, C-b | 성능 기여 격하는 적절하다. RMS 통제에 따른 방향 변화까지 분석 기여로 보존할 필요가 있다. |
| 89, C6 | 기존 등급 표기는 유지할 수 있지만, (a)의 사후 선택과 (b)의 실패를 본문에 병기해야 한다. |
| 90, 새 구조 | 아직 미실험 가설이다. 실험 결과가 나오기 전에는 기존 contribution 등급을 바꿀 근거가 없다. |
| 누락 | C2의 위치와 T0의 교체 방안이 없다. C3도 기존 철회 권고를 처리해야 한다. P:403–410, 506–526 |

---

## B.3. 대안 contribution 방향 비교

| 방향 | 현재 근거 등급 | 가장 큰 위험 | 필요한 최소 추가 실험 |
|---|---|---|---|
| **① 구조와 개입 진단의 결합** | C1 B/C, C2 B, C5 C, C7 B | 분석이 한 구조에 종속되고 접근이 실제 과제 효용을 뜻하지 않는다는 비판 | 저장 SHD F에 고정 weight 순서·query 개입, 활성 보정 M/P 재학습. 기존 MIT-BIH 분석을 공통 사례로 통합 |
| ② 분석·진단 중심 논문 | C7 B, N69 보조 검증 | 합성 진단이 pilot 관찰 뒤 설계됐고 외부 model으로의 일반성이 부족함 | 판정기를 고정한 새 합성 data seed 및 별도 구조에서의 독립 진단 검증 |
| ③ 구조 중심 논문 + 효율 | C1 B, C4·5 C, C6 예측 등록 A | 구조 고유 정확도와 효율 우위가 약함. SpikF 대비 비용 차이를 기억 경로에 귀속할 수 없음 | matched homogeneous τ, 동일 readout 경로 대조, 규칙 (a) ETT F8/D8 누락 칸 보완, attention 포함 비용표 |
| ④ SHD 중심 외부 과제 논문 | 해당 비교는 강함. 일반화 주장은 C | F가 L보다 낮고 M·P가 저활성이다. 단일 validation 화자 선택에 민감할 수 있음 | 다른 사전 고정 validation 화자에서 F/L/S 재현, 활성 보정 M/P, 고정 weight 순서 개입 |

등급 해석은 P:44–51, 403–410을 따른다. 개별 실험의 `better` 판정과 논문 claim의 A등급은 서로 다른 구분이다.

### 추천 — ① 구조와 개입 진단의 결합

논문의 중심 질문을 다음과 같이 설정하는 것이 가장 설득력 있다.

> **시간축을 따라 누적된 spiking state가 attention에서 어떻게 읽히며, 그 경로의 존재와 과제 성능의 관계를 어떻게 검증할 수 있는가?**

이 방향을 추천하는 이유는 현재 결과를 가장 많이 살리면서도 양성·음성 결과를 같은 논리 안에 놓을 수 있기 때문이다.

권장 논문 흐름은 다음과 같다.

1. **C-a + C2** — token 시간 축과 반복 simulation 시간 축을 분리한 구조.
2. **C-b** — 서로 다른 고정 시간상수의 branch와 soma 동역학, 실제 kernel 분석.
3. **C-c** — 위치마다 누적된 graded state가 attention query가 되는 구체적 연결.
4. **C7** — 기억 저장, 접근, 출력 변화, 재학습 효용을 구분하는 평가.
5. **C6** — forecasting 성능과 비용, 분류 및 AD로의 적용 범위와 실패 사례.

핵심 실증 결과는 MIT-BIH와 ETT에서 서로 다른 진단이 실제로 다른 결론을 낸다는 점이다.

| 과제 | 기억 표현 | 상대 score 접근 | 예측 변화 | 재학습 효용 |
|---|---|---|---|---|
| MIT-BIH 11 token | 확인 | 확인 | 확인 | F − M 및 F − M_cal 뚜렷한 우위 미확립 |
| ETTh1 | 확인 | 확인 | mixed | 순서 대조에서 dataset별 better, 기억 대조는 ncd |
| ETTm1 | 확인 | 확인 | 확인 | 순서·기억 대조 모두 ncd |
| SHD | 동일 probe 미실시 | 동일 진단 미실시 | 동일 진단 미실시 | F > S·D, F < L, M·P 활성 fail |
| 합성 qa28 | 해당 진단 목적과 다름 | 정답 주소 방향 검출 | 조건부 전환 검출 | 결합 우열 결론 금지 |

근거는 N19–22, N42, N57–58, N64, N69, N72–75다.

**ETTh1과 ETTm1의 대비가 특히 좋은 논문 소재다.** ETTm1은 test-time 순서 교란에 크게 의존하지만, 순서를 섞어 재학습한 대조보다 좋아지지 않았다. ETTh1에서는 test-time 의존은 작고 재학습 순서 대조의 보고 행은 better다. 이 결과는 C7의 필요성을 구체적으로 보여준다. N20·21·72.

---

## B.4. Claim별 권고, 등급 및 영어 문장

### C-a / C1 — 수정 유지

**제안 등급: 표현·경로 B / 일반적인 성능 이득 C**

사용 가능:

> Advancing the neocortical pathway once per token produces within-window membrane states from which earlier normalized patches can be linearly decoded, including before task training.

사용 금지:

> We are the first to align neuronal time with token time.

> Intrinsic neuronal memory replaces positional encoding and consistently improves task accuracy.

근거: N22·34·42·45·48·57–59·75, P:130–152, 475–486.

### C-b / C4 — 독립 성능 기여에서 격하, 설계·분석 유지

**제안 등급: C**

사용 가능:

> We characterize how fixed, heterogeneous branch time constants contribute to the somatic input and how branch-suppression effects change after controlling for signal magnitude.

사용 금지:

> The model learns to select four distinct memory horizons.

> Heterogeneous time constants are necessary for accurate prediction.

근거: N11·12·44·49·63·66·70.

기존 C4의 `performs on par`와 `without their extra parameters`도 재검토해야 한다. N11은 차이 미확립이며, 현재 모델도 학습되는 branch mixing weight를 갖는다. P:530–542, `neurons.py:108`.

### C-c / C5 — 구조적 기여로 수정 유지

**제안 등급: C. 접근 진단 자체는 C7의 B 근거로 활용**

사용 가능:

> The pre-reset somatic membrane supplies the attention query through BatchNorm alone, and interventions on graded readouts with unchanged corresponding somatic spikes altered attention scores and some predictions on MIT-BIH.

사용 금지:

> Direct membrane queries outperform spike-based routing and late fusion.

> Spike-based routing discards information necessary for correct prediction.

근거: N50·58·59·64·71–73·75, Log:33852–33863.

N73에서는 bias 끔·켬 모두 주 판정이 통과했다. 다만 norm 통제 후 예측 변경은 각각 28,672건 중 44–66건, 23–50건이었다. **존재를 확인한 효과의 규모도 함께 보고해야 한다.**

### C-c와 연결되는 C2 — 수정 유지

**제안 등급: B, 구조 설명에 한정**

사용 가능:

> Our CLS-inspired architecture couples a token-recurrent spiking pathway to a parallel spiking attention pathway operating over repeated simulation steps.

사용 금지:

> The two pathways implement complementary biological learning systems.

> Their combination outperforms either pathway in isolation.

근거: P:489–504, N03·19·24·38.

CLS는 구조적 영감으로 둔다. 서로 다른 학습 속도나 biological consolidation을 구현·검증했다는 주장은 피한다.

### C6 — 범위를 좁혀 유지

**제안 등급: forecasting 기존 등록 A 유지 / 분류 C / AD D**

단, forecasting A는 규칙 (a)와 공개 인쇄값에 대한 등록 판정의 지위다. 사후 선택까지 포함한 강한 일반화 주장으로 승격하면 안 된다.

사용 가능:

> Across the ETT benchmark, the selected evaluation protocol yielded average forecasting errors competitive with published SpikF results at a small fraction of its archived synaptic-operation energy estimate.

사용 금지:

> Our memory mechanism reduces hardware energy consumption by 98%.

> Our model achieves superior accuracy across forecasting, classification and anomaly detection.

근거: N01·02·18·26·57·68·75, P:584–611.

### C7 — 중심 실증 기여로 승격

**제안 등급: B 유지**

논문에서의 중요도와 근거 등급을 구분해야 한다. 중심 기여로 올리는 것은 타당하지만, 이번 묶음으로 A등급까지 올리는 근거는 부족하다.

사용 가능:

> We separately evaluate past-token decodability, history-dependent changes in attention scores, prediction sensitivity and the task benefits of carrying state under retrained controls.

사용 금지:

> Attention changes establish task-relevant retrieval.

> Our experiments demonstrate that accessible memory provides no predictive benefit.

근거: N19–22·34·37·42·64·69·70·72–75, P:260–271.

기존 C7 문장(P:617)의 `so they do not by themselves induce memory`도 다소 강하다. N15는 복원 target을 현재 patch만으로 상당 부분 설명할 수 있음을 보여준다. 해당 목적함수가 어떤 경우에도 기억 학습을 유도하지 못한다는 결론까지 제공하지 않는다.

### T0 — 기존 문장 철회 후 교체

**제안 등급: 기존 T0 C, 새 T0는 보수적으로 C 유지. 분석 부분은 B**

사용 가능:

> We develop a spiking time-series architecture in which token-wise neuronal states supply attention queries and use controlled interventions and retrained comparisons to distinguish memory representation, access and task utility.

사용 금지:

> Aligning the neuronal and token time axes yields positional-encoding-free memory with Transformer-level accuracy across tasks.

> Direct membrane querying provides a universally effective and energy-efficient memory mechanism.

근거: P:61–70, 403–410, N19·26·57–59·68·75.

기존 T0의 `task-general`, `Transformer-level accuracy`, `positional-encoding-free`를 하나의 인과적 성능 주장으로 연결하는 근거는 부족하다.

참고로 C3의 일반적인 context-length scaling 주장도 기존 권고대로 철회하는 편이 타당하다. 입력 336의 일부 결과는 조건부 관찰로 보존한다. N04·05·24·38·40, P:506–526.

---

## B.5. Late fusion을 기본값으로 바꾸지 않는 판단

**동의한다. 다만 BM:11의 “MIT-BIH는 차이 없음”은 “뚜렷한 차이 미확립”으로 고쳐야 한다.**

| 실험 | F − L | 판정 |
|---|---:|---|
| MIT-BIH, bias 끔 | +0.044%p | ncd, not shown |
| MIT-BIH, bias 켬 | −0.107%p | ncd, not shown |
| ETTh2 E18 | +1.41% MSE | ncd, 관측 오차는 L이 낮음 |
| 합성 qa28 | +3.096%p, 5/5 | 보고 전용. 결합 우열 결론 금지 |
| SHD qa30 | **−2.915%p, 1/4** | **worse, reversed** |

근거: N58·59·69·75, Log:34035–34048.

SHD의 부정적 결과는 무시할 수 없다. L은 평균 83.67%, F는 80.76%다. 그러나 다음 이유로 전역 기본값 변경은 이르다.

1. F와 L 사이에 query 출처, 상태 결합 경로, BN, parameter 수, gradient 경로가 함께 바뀐다.
2. SHD의 평균 차이는 seed 123·1024의 영향을 크게 받았다. 미학습 화자 4·5 결과도 각각 −7.36, +1.00%p로 갈린다.
3. MIT-BIH와 ETTh2에서 L의 일반적인 우위가 확인되지 않았다.
4. L을 새 기본값으로 택하면 이번 결과를 보고 정한 사후 선택이다.
5. 기존 F에서 수행한 query-only 개입의 직접적인 해석을 L에 그대로 이전할 수 없다.

근거: Log:34013–34032, 34275–34297.

따라서 **F를 연구 기준 구조로 유지하고 L을 강한 경쟁 구성 및 후속 확인 후보로 두는 것**을 추천한다. SHD에서 최고 성능을 기록한 등록 구성은 L이라고 명시해야 한다.

## B.6. SpikeWeave와의 차별성

P §1A.7의 확인 범위에 따라 판단하면 다음과 같다.

| 항목 | 차별성 판단 |
|---|---|
| C-a 시간축 정렬 | 약하다. SpikeWeave와의 겹침이 있고 SeqSNN 등 선행도 있다. |
| C-b 다중 시간척도 dendritic trace | 부분적으로 겹친다. 고정 τ와 고정 gain, 병렬 branch의 구체적 정의가 남는다. |
| C-c graded direct query | 비교적 강한 구조적 차이다. 별도 token-recurrent 경로의 reset 전 membrane이 BN만 거쳐 Q가 된다. |
| C7 | 가장 유망하다. 동일 모델 내부에서 graded readout과 spike event의 차이를 통제하고 접근과 효용을 분리한 분석이다. |

근거: P:129–137, 179–187, 231–239, 340–367.

주의할 점이 두 가지 있다.

- **“SpikeWeave는 vision 위주이므로 시간축 정렬은 우리 고유 기여”라는 논리는 사용하지 않는다.** Log:30263의 후속 감사 요약에는 SHD와 LRA도 포함돼 있다. 다만 이번 감사에서 확정할 수 있는 문헌 범위는 P §1A.7로 제한했으므로 구체적인 전문 내용과 과제 구성의 최종 확인은 유보한다.
- qa29 QKs는 일부 routing 위상만 빌린 조건이다. SpikeWeave의 재현이나 직접 성능 비교가 아니다. N71, Log:33571–33578.

사용자 제안처럼 query를 다시 spike로 만들면 현재 C-c의 가장 명확한 차별점이 약해진다. 이 점이 새 구조를 바로 논문의 기준 구조로 바꾸지 말아야 하는 중요한 이유다.

---

# C. 사용자 제안 — dendrite-only Neocortex 검토

## C.1. 현재 구조의 사실 확인

BM §2.1은 기준 MIT-BIH와 SHD 구조에 대해서는 대체로 맞다.

다만 사용자의 질문에는 먼저 아래 사실을 정확히 알려야 한다.

**현재 모델은 마지막 단에서만 네 branch를 soma로 묶는 구조가 아니다. 임베딩과 각 Neocortex 층에서 이미 soma로 묶는다.**

```text
입력 token
    │
Embedding Linear + BN → u0
    │
4개 비발화 branch → Soma → s0
    │                       │
    └──── u1 = u0 + BN(W0 s0)
                         │
                4개 branch → Soma → s1
                         │
              u2 = u1 + BN(W1 s1)
                         │
                4개 branch → Soma
                         │
                  reset 전 membrane
                         │
                       q_bn
                         │
                 graded query Q
                         │
                     Q Kᵀ → AV
```

### 각 구성 확인

| 항목 | 코드상 사실 | 근거 |
|---|---|---|
| site 수 | embedding + L0 + L1의 세 site. 해당 실험 설정의 `time_layers=2` | `model.py:878–882, 958–973, 1428–1430`, `train_shd_qa30.py:125–138` |
| 네 branch | τ 4·8·16·32, 공통 전류, α=1, 비발화·비reset | `neurons.py:324–337, 581–621`, `layers.py:690–705` |
| soma | unit별 네 mixing weight, τ_s=2, subtractive reset | `neurons.py:86–111, 139–147` |
| 초기 weight | 클래스 기본은 1/K지만 해당 실험은 **0.5** | Log:31444–31448, 33238, 33282–33287 |
| 층 사이 | W에는 soma spike가 들어가며 별도 실수값 shortcut 전류가 이어짐 | `model.py:501–519, 620–636` |
| query | 마지막 soma의 reset 전 membrane에 BN만 적용 | `neurons.py:465–468`, `model.py:1117–1123`, `layers.py:275–277` |
| K/V | Hippocampus 입력에서 각자 Linear + BN + LIF로 생성 | `layers.py:244, 253–264` |
| 배치 | Neocortex 외부 표현 `[N,B,1,D]`, 내부 branch state는 `[B,D,K]` | `model.py:1630–1646, 1722–1726`, `neurons.py:324–329` |

두 가지 단서가 있다.

첫째, 3 site는 모든 실험에 적용되는 불변 정의가 아니다. E18은 population neuron 2개로 기록돼 있다. Log:30660.

둘째, `[N,B,1,D]`는 주로 모듈 사이의 표현이다. embedding neuron 입력은 `[N,B,D,1]`로 배치되기도 하며, branch별 상태를 현재 API로 읽으면 `[N,B,D,4]`에 해당한다. `model.py:197–225`, `layers.py:569–588`.

사용자가 제안한 `[N,B,4,D]`는 의미 있는 새 stream 표현이다. 내부 branch 축을 단순히 출력에 노출하는 것만으로 전체 층이 자동으로 그 형태가 되지는 않는다.

---

## C.2. 가장 중요한 구현상의 오해

### `pop_soma='none'`만으로 제안이 구현되지는 않는다

BM:57은 neuron 차원에서는 맞지만 모델 차원에서는 불완전하다.

현재 코드의 soma 없는 경로는 다음과 같이 동작한다.

- `PopulationFLIF(soma='none')`은 K개 member가 각각 발화하고 reset한다.
- `NeoNeuron.forward_branches()`는 출력이 D×K이면 K축을 `amax`로 합친다. 즉 OR 연산으로 다시 D축이 된다.
- 기존 `popk` stream은 K개 stream을 유지하지만, `hippo_xattn_mode='query'` 및 현재 membrane shortcut 구성과 함께 쓸 수 없다.
- `analog='pre'`의 soma 없는 현재 지원 범위는 단일 member neuron이다.
- 기존 `--neo_linrec 1`도 soma 없는 population에서는 거부된다.

근거:

- `neurons.py:441–444, 588–606, 626–635`
- `layers.py:603–613, 697–705`
- `model.py:786–802, 838–855, 1038–1042, 1109–1113`

따라서 제안에는 실제로 다음 변경이 필요하다.

1. branch 축을 보존하는 neuron adapter
2. branch별 shortcut과 층간 신호를 처리하는 TemporalBlock
3. 마지막 branch membrane의 gradient가 연결된 readout
4. `4D → D` query projection
5. query 반복과 LIF 실행 방법을 지원하는 attention 경로
6. memoryless·shuffle 대조와 진단·energy recorder의 대응

현재 API에 대한 단순 설정 변경으로 설명하면 안 된다.

---

## C.3. (a-ii)의 “하나의 선형 시불변 filter” 주장 검증

**조건부로 맞지만, BM:58은 그대로 쓰면 틀린 설명이다.**

### 추론 모드

비발화·비reset branch가 다음을 따른다고 하자.

\[
r_{t,k}
=
(1-\tau_k^{-1})r_{t-1,k}
+\tau_k^{-1}I_{t,k}
\]

고정된 Linear와 eval-mode BN, 고정된 τ를 사용하고 다른 비선형 연산이 없다면 branch recurrence는 선형이다.

BN은 eval에서 다음 affine 변환이다.

\[
\mathrm{BN}(x)=Ax+b
\]

membrane shortcut 또한 덧셈이므로 선형성 자체를 깨지 않는다.

따라서 초기 상태와 상수항을 분리하면 여러 층의 입력 의존 부분을 **다차원 선형 시불변 시스템**으로 나타낼 수 있다.

다만 다음은 별개의 주장이다.

- 단일 지수 kernel 하나로 표현된다.
- 단일 τ의 neuron 하나로 대체할 수 있다.
- 원래 여러 층과 같은 작은 상태 차원으로 줄일 수 있다.

이들은 일반적으로 성립하지 않는다. 여러 층의 서로 다른 filtering과 residual 연결은 고차의 합성 응답을 만들 수 있다.

### 학습 모드

`NeoLayer.forward_ms`는 다음 형태다.

```python
cur = self.bn(self.w_in(x).reshape(-1, D))
```

BN 통계가 batch와 여러 시간 위치에 의존한다. 따라서 train-mode 전체 계산은 고정 affine 변환이 아니며, LTI라는 설명이 성립하지 않는다. 미래 위치가 BN 통계를 통해 현재 위치에 영향을 줄 가능성도 있다.

근거: `model.py:187–213, 501–510`, `neurons.py:324–337`, `layers.py:275–283`.

### 권장 정정 문장

> branch가 발화하거나 reset하지 않고 전달되는 값도 연속 membrane이라면, 고정 BN 통계를 사용하는 추론 모드에서 Neocortex의 입력 의존 부분은 다중 상태 선형 시불변 시스템으로 표현할 수 있다. 학습 모드의 BN과 전체 attention network에는 이 설명을 적용할 수 없다.

또한 (a-ii)의 경우에도 Hippocampus는 spiking network다. 전체 모델이 SNN이라는 설명은 가능하지만, Neocortex 자체를 spike-driven memory pathway라고 부르기는 어려워진다.

---

## C.4. (a)–(e)에 추가로 결정해야 할 항목

| 결정 | 선택지 | 내 추천 |
|---|---|---|
| ① 층간 신호 | branch spike / 연속 membrane | **spike 중심**, 연속값은 별도 대조 |
| ② branch reset | spikeDE 방식 / subtract / 무reset | 기존 spikeDE 방식으로 시작하고 명확히 명시 |
| ③ embedding | 한 번 계산 후 4개 복제 / branch별 독립 Linear | 공통 embedding 후 복제 |
| ④ 층 Linear | 공유 D→D / 독립 D→D / 4D→4D | 공유 D→D |
| ⑤ BN | branch 공유 / branch별 통계와 affine | branch별 BN. 별도 발화 보정 |
| ⑥ shortcut | 제거 / branch마다 유지 / 공유 | `[N,B,4,D]` branch별 유지 |
| ⑦ 마지막 readout | reset 전 / reset 후 / 무reset state | 발화형은 reset 전, 비발화형은 현재 적분한 state |
| ⑧ Query | Linear+BN / Linear+BN+LIF | 둘 다 대조. 연구 기준은 graded 버전 우선 |
| ⑨ Query 반복 | Q 전체 한 번 / Linear만 한 번 / 전체 4회 | Linear 한 번을 고정하고 LIF의 반복 여부를 별도 정의 |
| ⑩ branch와 head | 모든 branch를 dense mixing / head별 branch 지정 | 사용자 원안 dense projection과 저비용 구조를 구분 |
| ⑪ 초기 발화 보정 | 없음 / 층별·branch별 보정 | train subset만 이용해 초기 발화율 보정 |
| ⑫ 최적화·비용 | 현재 채택 기준 유지 / 연구용으로 별도 평가 | 기존 채택 기준 유지. 초과 구성은 진단용으로 명시 |

### Reset에 관한 중요한 차이

현재 soma는 다음과 같이 reset한다.

\[
v_{\mathrm{post}}=v_{\mathrm{pre}}-\theta s
\]

반면 `pop_soma='none'`과 기본 spikeDE reset을 사용하는 개별 branch는 다음 형태다.

\[
v_{\mathrm{post}}
=
v_{\mathrm{pre}}-\frac{\theta}{\tau_k}s
\]

따라서 느린 branch일수록 한 번의 spike가 막전위를 낮추는 양이 작다. τ=32에서는 문턱의 1/32만 내려간다.

이 차이는 10월의 과다 발화와 직접 연결된다. `neurons.py:139–147, 329–353`, Log:1844–1855.

또한 BM:78의 “pre-reset이라는 이름은 남지 않는다”는 (a-i)에는 성립하지 않는다. **branch pre-reset membrane**이라는 정확한 표현이 남는다.

---

## C.5. Query 경로에서 반드시 구분해야 하는 계산

현재 F는 `q_direct=True`다.

```text
마지막 soma membrane
    → q_bn
    → T_h번 복사
    → QKᵀ
```

사용자 제안에는 기존의 `neo_readout='mem'` 경로가 더 가까운 부분이 있다.

```text
실수 membrane
    → q_linear 한 번
    → T_h번 복사
    → q_bn
    → q_lif를 T_h step 실행
    → QKᵀ
```

`q_once=True`는 **q_linear만 한 번 실행**하도록 한다. `q_lif`까지 한 번 실행해서 완성된 binary Q를 그대로 복사하는 구현이 아니다.

근거: `model.py:1114–1123`, `layers.py:272–284`.

따라서 아래 두 방식은 별도 설정이다.

- `Q = Spike(BN(Linear(m)))`를 한 번 만든 후 네 번 복사
- `I_Q = Linear(m)`을 한 번 만든 후 query LIF가 네 step 동안 적분·발화

두 번째 방식에서는 step별 query spike가 달라질 수 있다. 현재의 pre-reset membrane readout을 복사하는 방식과도 다르다.

또한 N71의 Qs는 soma **spike**를 projection하는 구조다. 제안은 branch **membrane**을 projection한다. 연산 블록이 비슷하더라도 동일한 실험으로 간주해서는 안 된다.

---

## C.6. 관련된 과거 실험 해석

### ① qa26 — 제안을 시험할 좋은 동기

BM:65의 숫자는 맞다.

| 분석 항목 | MIT-BIH | ETT |
|---|---:|---:|
| 단일 지수 적합 상대 잔차 중앙값 | 2.974–3.288% | 7.465–8.362% |
| 적합 τ 중앙값 | 6.58–7.13 | 6.85–7.71 |
| 초기 대비 gain 비중 최대 변화 | 0.0491 | 0.0527 |

근거: N70, Log:32605–32627.

주의할 점은 `win_share`가 개별 raw weight의 변화량이 아니라 unit 평균 absolute window gain의 정규화된 비중이라는 것이다. 실제 MIT 마지막 neuron의 평균 weight는 0.509–0.758까지 움직였다.

그리고 이것은 **branch 입력 → soma 입력의 선형 kernel**이다. soma reset과 여러 층의 spike를 포함한 모델 전체의 기억 응답은 아니다.

사용자의 제안은 이 선형 합 이전의 네 가지 정보를 query가 직접 읽도록 한다는 점에서 설득력 있는 가설이다. 그러나 네 가지 정보가 실제로 과제에 유용한지는 별도 문제다.

### ② qa22 MQ-m / MQ-s

| 조건 | MIT-BIH bias 끔 / 켬 | ETT validation R | 결과 |
|---|---:|---:|---|
| MQ-m | +0.324 / +0.063 | −0.10% | 모두 ncd, stop |
| MQ-s | +0.382 / −0.050 | −0.06% | 모두 ncd, 끔에서 screen bar만 통과 |

N66, Log:29450–29478.

MQ-m은 각 unit이 대응되는 branch 하나만 읽는다. 사용자가 제안한 4D 전체를 dense projection하는 실험과 다르다.

MQ-s도 후속 확인 자격만 얻었다. 성능 개선이 확립된 실험으로 취급해서는 안 된다.

### ③ 10월 soma 없는 구조

BM:67의 전체적인 경고는 타당하지만 서로 다른 구조의 결과를 합쳐 설명했다.

| 과거 구조 | 결과 |
|---|---|
| Neo-mixer popg | soma 대비 −3.79 / −1.22%p |
| Neo-mixer popk | −3.81 / −2.43%p |
| BiX popg·popk | −4.9~−8.8%p |
| popg 선형 합 G5 | 8개 모두 나쁨, −2.08~−5.16%p |
| T_h=4 스트림 정렬, LIF K1 | soma 복사 대비 **+1.02%p** |
| 같은 정렬, f-LIF K1 | −0.33%p, 차이 불명확 |
| 같은 정렬, LIF K2 | 단일 LIF 복사 대비 +0.10%p, 차이 불명확 |

Log:1785–1787, 2064–2067, 2104–2112, 2225–2243, 2444–2450.

여기서 Neocortex를 K/V로 넣는 설명이 정확히 해당하는 것은 T_h별 stream 정렬 구성이다. 일반 Neo-mixer와 BiX 실험 전체를 그 구조로 설명하면 안 된다.

### ④ 초안에서 빠진 11월 실험

11월에는 `--neo_pop fire`를 사용한 soma 없는 구조도 실험했다.

- τ=2로 통일된 독립 발화 branch
- 뒤에서 OR로 합치기
- 입력을 `same` 또는 STFT로 구성
- `fire_same` 기준 pop LIF energy는 ETT +9%, MIT-BIH +18%
- 뚜렷한 이득은 확인되지 않음
- soma 없음 + τ 4/8/16/32 조합은 실행하지 않음

Log:7314–7319, 7355, 7427, 7441, 7637–7652.

따라서 이번 제안은 과거 실험과 관련되지만 **그대로 시험된 적은 없는 조합**이다.

---

## C.7. 비용 독립 계산

### Parameter

bias 없는 `Linear(4D, D)`의 weight 수는 \(4D^2\)이다.

| 항목 | MIT-BIH | SHD |
|---|---:|---:|
| D | 384 | 128 |
| N | 11 | 100 |
| 기존 F 생성 parameter | 1,083,264 | 390,144 |
| 새 query weight | 589,824 | 65,536 |
| 생성 parameter 기준 증가율 | 54.45% | 16.80% |
| SHD 실제 사용 parameter 기준 증가율 | — | **21.81%** |

BM:71은 반올림 기준 맞다.

다만 SHD는 사용하지 않는 weak decoder가 포함된 생성 parameter와 실제 사용 parameter를 구분한다. F의 실제 사용 수는 300,544다.

또한 세 soma의 mixing weight \(3\times4D\)를 모두 제거하면, 다른 parameter 변화가 없다는 단순 가정 아래 순증가는 다음과 같다.

- MIT-BIH: 589,824 − 4,608 = 585,216
- SHD: 65,536 − 1,536 = 64,000

branch별 BN이나 독립 Linear를 넣으면 다시 달라진다.

근거: `neurons.py:108`, `layers.py:161–163`, Log:33311–33316, 33519–33525.

### Synaptic-operation energy

`energy.py:3–5, 33–34`의 규약은 다음과 같다.

- binary 입력 연산 AC: 0.9 pJ
- 실수값 입력 연산 MAC: 4.6 pJ

실수 membrane을 입력받는 dense query projection은 MAC으로 산정한다. 과거 membrane projection에서도 같은 현상이 관측됐다. Log:2100, 12385, N10.

\[
E_{\mathrm{query}}
=
4ND^2 \times 4.6\text{ pJ}
\]

| 항목 | MIT-BIH | SHD |
|---|---:|---:|
| query MAC 수 | 6,488,064 | 6,553,600 |
| 추가 query energy | 29.845 µJ | 30.147 µJ |
| 기존 F synaptic energy | 7.850 µJ | 216.3 µJ |
| 다른 비용이 일정할 때 합계 | 37.695 µJ | 246.447 µJ |
| 기존 대비 배율 | **4.802×** | **1.139×** |
| Linear까지 네 번 계산할 경우 | **16.208×** | **1.557×** |

위 표는 감사자가 식으로 다시 계산한 비용 어림이다. 실험 결과가 아니다.

따라서 BM:73–74의 계산은 **query Linear를 한 번만 계산하고 다른 연산 비용이 그대로라는 조건에서 정확하다.**

다만 SHD의 1.14배를 채택 가능성으로 단정해서는 안 된다.

- branch별 shared Linear는 같은 weight를 네 번 적용한다.
- branch별 BN은 parameter와 연산량을 바꾼다.
- 발화형은 실제 발화율에 따라 AC 비용이 달라진다.
- 비발화형에서 두 Neocortex 층 모두 네 stream의 실수값 \(D\to D\) Linear를 수행하면, 그 두 층의 연산 자체가 MIT-BIH 약 59.69 µJ, SHD 약 60.29 µJ에 해당한다. 기존 층 비용을 빼기 전의 값이다.
- SHD의 `q_once` 사용 여부까지 잘못 구현하면 query projection만으로도 1.5배 기준을 넘을 수 있다.

### Energy 계산기의 범위

초안에서 더 명확히 해야 하는 사항이다.

1. syops에는 attention의 `QKᵀ`, `AV`가 기본적으로 포함되지 않는다.
2. 일부 LIF hook은 입력 원소 수를 AC에 포함한다.
3. 별도 모델링한 neuron dynamics 비용은 `total_fft_uJ`, `total_direct_uJ`에 들어간다.
4. soma-less analog 경로를 추가하면 기존 firing-rate recorder가 필요한 연산을 정확히 반영하는지 다시 확인해야 한다.

근거: `energy.py:59–66, 82–106, 129–159`, `layers.py:328–335`, Log:29381, 33546, `docs/qa30_summary.md:60`.

제공 자료에는 외부 syops 패키지의 실제 hook 전체 소스가 없다. 따라서 `energy.py`의 규약과 과거 계산 기록까지 대조했으며, 새 구조의 실제 hook 집계 결과는 아직 검증할 수 없다.

### 비용 때문에 추천하는 추가 대조

사용자 원안의 dense \(4D\to D\) projection과 별개로 아래 저비용 조건을 강하게 추천한다.

\[
q_{t,d}
=
\mathrm{BN}\left(
\sum_{k=1}^{4}a_{k,d}r_{t,k,d}
\right)
\]

각 feature 안에서 네 branch만 섞는 방식이다.

- parameter는 \(4D\)
- query mixing MAC은 \(4ND\)
- MIT-BIH에서 실수 곱셈을 모두 MAC으로 세더라도 약 0.078 µJ
- soma의 별도 membrane 적분과 reset 없이 branch mixing 자체의 역할을 시험할 수 있다.

이 조건은 시간척도를 따로 읽는 효과와 589,824개 추가 parameter의 효과를 구분하는 데 유용하다. 현재의 soma와 동일한 계산은 아니다. `neurons.py:139–147`의 soma 적분·발화·reset이 빠지기 때문이다.

---

## C.8. 선행 연구상의 위치

요청에 따라 P §1A.7에서 허용되는 범위만 확정했다. 외부 문헌을 새로 검색하지 않았다.

| 계열 | 확인 가능한 내용 | 이번 제안과의 관계 |
|---|---|---|
| DH-SNN, Zheng et al. 2024 | branch별 시간척도 학습. 제공 구현은 dendritic current를 합산한 뒤 soma를 갱신함 | soma 이전의 여러 상태를 직접 query에 보내는 차이가 있다. P:304, `neurons.py:1038–1049` |
| Perez-Nieves et al. 2021 | membrane·synapse 시간상수 이질성이 시간 과제 학습에 도움 | 독립 발화 branch형은 heterogeneous neuron population과 가까워진다. P:303 |
| PMSN | 공통 입력, reset 없는 trace, 선형 혼합, resetting soma의 선례 | 기존 C-b의 계산 골격과 겹친다. P:179–186, 348 |
| Multi-compartment / two-compartment LIF | **구체적 비교 미확인** | 사용자가 제안한 전 층 soma 제거 및 flatten query의 선례 판단은 유보 |
| S4D | channel별 Δ 초기화로 시간척도를 분산한다. decay 실수부는 공통 | 비발화 선형 recurrence형과 관련된 문헌. 동일 구조라는 주장은 미확인. P:308, 328 |
| LRU | 고유값 초기화로 긴 상호작용을 다루는 근거 | 비발화형의 관련 계열. 실수 branch 구조와의 직접 동등성은 미확인. P:309 |
| SpikeWeave | 공개 comment 범위에서 dendritic trace, soma spike, Q/K routing이 확인됨 | spike query로 변경하면 C-c 차별성이 약해질 수 있다. P:182, 238, 346, 367 |

**새 구조가 문헌상 최초라는 주장은 현재 자료로 확인할 수 없다.**

## C.9. Contribution에 주는 득실

| 항목 | 이점 | 위험 |
|---|---|---|
| C-a | token마다 state를 갱신하는 성질을 유지할 수 있음 | 비발화형은 spiking neuronal state라는 설명이 약해짐 |
| C-b | 네 branch를 독립적으로 읽고 개입할 수 있음 | 독립 발화형은 heterogeneous LIF population에 가까워지고, 비발화형은 선형 filter bank 성격이 강해짐 |
| C-c | 시간척도별 query 형성을 직접 시험 가능 | BN-only direct graded query라는 현재의 핵심 차별점이 사라짐 |
| C7 | branch별 억제·시간상수·projection weight 분석 가능 | 4D projection의 용량과 상태 활용 효과가 섞임 |
| SNN 설명 | 발화형은 층간 binary 신호 유지 가능 | 실수 membrane의 projection은 MAC이고, 비발화형은 Neocortex 내부 spike가 없음 |
| C6 | SHD에서 상대 비용 증가가 작을 가능성 | MIT-BIH dense query는 query Linear만으로 기존 채택 비용을 크게 초과 |

특히 query projection weight의 크기만으로 모델이 어느 τ를 활용하는지 판단하면 안 된다. branch 간 상관, BN scale, 실제 activation과 입력 크기가 함께 작용한다. τ16·32 kernel cosine은 초기값에서 11 token 기준 0.9949다. N63·70.

---

## C.10. 최소 사전 등록 실험 설계

### 실험 목적

사용자 제안의 핵심을 다음 네 질문으로 나눈다.

1. soma 이전의 네 상태를 query가 모두 읽으면 도움이 되는가?
2. query 자체가 binary여야 하는가?
3. 중간 층의 soma를 제거해도 도움이 되는가?
4. 이질적인 시간상수가 실제로 필요한가?

### 조건 구성

| 조건 | Neocortex 내부 | Query | 주요 비교 목적 |
|---|---|---|---|
| F 저장 | 기존 soma 3개 | soma pre-reset → BN | 기준 |
| L 저장 | 기존 soma 3개 | 현재 전류 → BN, state는 late fusion | 결합 대조 |
| M 저장 | 매 token 초기화 | memd | 기억 없음 참고 |
| Q0 | 기존 soma 유지 | soma pre-reset D→D Linear+BN | projection 추가 효과 |
| Q1 | 기존 soma 유지 | 마지막 branch 4D→D Linear+BN | 전체 branch readout |
| Q2 | Q1과 동일 | Q1 + query LIF | query 발화 효과 |
| A | soma 제거, 연속 branch 전달 | Q2와 동일 | 비발화 dendrite-only 구성 |
| B | soma 제거, 독립 branch 발화·reset | branch pre-reset → Q2와 동일한 projection | 발화형 사용자 제안 |
| H | B와 동일, 네 τ를 동일하게 설정 | B와 동일 | 이질 τ 필요성 |

최소 핵심은 **Q1, Q2, A, B**다. Q0와 H는 해석을 위한 중요 대조로 분리 등록하는 것을 권한다.

주의할 점은 Q1에서 마지막 soma가 실제 task loss 경로에 참여하지 않을 수 있다는 것이다. 따라서 “마지막 soma를 유지했다”는 것은 계산 그래프에서 해당 soma를 실행한다는 뜻일 뿐이다. Q1과 B의 차이는 주로 embedding과 중간 층의 신호 전달 방식에서 생긴다. `model.py:625–630, 1332–1338`.

또한 Q2에서 A·B로 이동할 때는 soma 제거와 stream 확장이 함께 발생한다. 순수 soma 효과를 반드시 분리하려면 **동일한 네 stream 및 shared Linear를 사용하되 soma spike를 네 stream에 복제하는 중간 대조**를 추가해야 한다.

### 과제와 seed

| 항목 | MIT-BIH | SHD |
|---|---|---|
| Token | 11, P32/S16 | 100, 10 ms bin |
| Relative bias | 끔 | 끔 |
| D | 384 | 128 |
| T_h | 4 | 4 |
| Seed | 42, 7, 2026, 123, 1024 | 동일 |
| 판정 지표 | 마지막 epoch test macro-F1 | 화자 9 validation 최고 checkpoint의 공식 test accuracy |
| 저장 대조 | F, L, M, M_cal, Qs | F, L, M, S, P, D |
| 학습 | 기존 qa29 recipe | 기존 qa30 recipe |

근거: Log:31453–31468, 33234–33259, 33308–33318.

새 조건 4개를 두 과제에서 다섯 seed씩 돌리면 40 run이다. Q0와 H까지 포함하면 60 run이다. 재현 gate와 추가 memoryless 대조는 별도다.

다만 비용을 고려하면 다음 순서를 추천한다.

1. **1단계** — Q1과 Q2, 두 과제 20 run. query 변경 자체의 효과를 확인한다.
2. **2단계** — A와 B, 두 과제 20 run. 첫 단계 결과에 따른 진행 조건을 사전에 고정한다.
3. **3단계** — 유망한 구성의 matched homogeneous τ와 동일 구조 memoryless 대조를 등록한다.

사용자의 dense projection 원안은 MIT-BIH에서 비용 기준을 통과하기 어려우므로 연구용 비교라는 지위를 사전에 정한다.

### 판정 규칙

기존 5-seed 규칙을 재사용한다.

- `better`: 평균 차이 ≥ +0.5%p, 동일 방향 4/5 이상
- `worse`: 평균 차이 ≤ −0.5%p, 동일 방향 4/5 이상
- 나머지 `no clear difference`
- 채택 bar: 평균 ≥ +0.1%p, 평균 synaptic energy 비 ≤ 1.5
- 반올림에 따라 판정이 바뀌면 withheld
- 과제별 판정을 독립적으로 보고하고 좋은 과제만 선택하지 않는다.

근거: Log:25774–25781, 32936–32950, 33323–33346.

### 발화와 구현 검증

다음 항목을 학습 전에 고정해야 한다.

- 초기 동일 seed·동일 공통 weight 대조
- 학습 데이터만 사용한 site별·branch별 발화 보정
- 초기 및 학습 종료 시 발화율, dead channel 비율, 연속 발화, gradient norm
- branch별 pre-reset membrane norm과 Q norm
- `q_linear` 호출 횟수와 입력 shape 확인
- branch 순서와 flatten 순서를 고정
- syops, neuron dynamics, QKᵀ·AV 보조 비용을 분리 기록
- 기존 F 재현 gate와 새 구조 memoryless 대조

발화가 낮은 쪽만 경고하면 부족하다. 과거 10월에는 느린 spikeDE member에서 기준 대비 3–9배 과다 발화가 있었다. 상·하한을 모두 관리해야 한다. Log:1844–1855, `layers.py:880–887`.

기존 qa30의 M/P 활성 기준은 발화형 대조의 참고로 사용할 수 있다. 연속 membrane형에는 spike rate 검사를 그대로 적용할 수 없으므로 상태 분산과 gradient 등 별도 진단을 정의해야 한다.

또한 SHD에서 `--neo_mcal 1`만 넣어도 발화 보정이 되는 것은 아니다. qa30 trainer는 해당 calibration을 구현하지 않았다. Log:33249.

### 내 최종 구조 추천

첫 연구 후보로는 다음을 택하겠다.

> **임베딩과 중간 Neocortex의 soma 및 shortcut을 유지하고 마지막 네 branch 상태를 graded query로 읽는 구성부터 시작한다. 이후 동일 readout에서 query LIF와 전 층 soma 제거를 순차적으로 시험한다.**

이 순서가 사용자가 제기한 핵심 가설을 가장 작은 변경으로 검증한다. 동시에 기존 C-c와 직접 비교할 수 있다.

전 층 soma 제거 자체를 우선 시험하고 싶다면, shared Linear, branch별 BN, branch별 shortcut, 독립 발화형을 추천한다. 비발화형은 선형 기억 경로의 비교 대상으로 유지한다.

---

# D. SHD qa30의 F와 L 사실 확인

## D.1. Token과 입력

SHD의 token 하나는 **10 ms 동안 700개 입력 channel별로 발생한 spike 수를 모은 700차원 벡터**다.

처음 1초를 100개 bin으로 나누며, 짧은 sample은 뒤를 0으로 채운다. bin의 값은 0/1로 제한된 spike event 자체가 아니라 count다.

두 경로는 동일한 token을 받는다.

- Neocortex 입력 `[100,B,1,700]`
- Hippocampus 입력 `[4,B,100,700]`
- Embedding 이후 D=128

근거: `train_shd_qa30.py:4–8, 63–79, 93–100`, `model.py:1630–1646`, Log:33215–33217, 33311.

## D.2. F와 L의 정확한 차이

\(u_0\)를 Neocortex embedding Linear와 BN을 통과한 현재 token 전류, \(m_t\)를 마지막 Neocortex soma의 reset 전 membrane이라 두자.

| 항목 | F | L |
|---|---|---|
| Neocortex | token 순서대로 state 전달 | 동일 종류의 state 전달 |
| Query | \(Q_t=\mathrm{BN}_q(m_t)\) | \(Q_t=\mathrm{BN}_q(u_{0,t})\) |
| K/V | Hippocampus spike | 동일 |
| 과거 state가 들어가는 위치 | QKᵀ 이전 query | attention 및 output projection Linear·BN 이후 |
| Projection LIF 입력 | \(z\) | \(z+\mathrm{BN}_{lf}(m_t)\) |
| 추가 BN | 없음 | `lf_bn` 하나 |
| 생성 parameter | 390,144 | 390,400 |
| 사용 parameter | 300,544 | 300,800 |
| 평균 test accuracy | 80.76% | 83.67% |

여기서

\[
a=\mathrm{LIF}_{attn}(\gamma QK^\top V),\qquad
z=\mathrm{BN}_{proj}(W_{proj}a)
\]

L은 정확히 다음을 수행한다.

\[
y_L=\mathrm{LIF}_{proj}
\left(z+\mathrm{BN}_{lf}(m_t)\right)
\]

이후 IAND residual을 적용한다.

`lf_bn(state)`는 네 Hippocampus step에 동일하게 더해진다. 최종 classifier나 attention이 모두 끝난 후의 residual에 더하는 구조라는 설명은 부정확하다.

근거: `layers.py:266–284, 357–369`, `model.py:400–414, 1270–1300, 1722–1726`, `train_shd_qa30.py:82–85, 125–139`, Log:33316, 34013–34032.

### Gradient 차이

- F에서는 state가 QKᵀ와 AV 및 attention LIF를 거쳐 task gradient를 받는다.
- L에서는 state가 별도 `lf_bn`과 projection LIF를 통해 gradient를 받는다. 동시에 \(u_0\)는 query를 통해 gradient를 받는다.
- 두 조건 모두 `neo_grad=1.0`이다.

따라서 F와 L은 **같은 학습 완료 state를 두 위치에 번갈아 꽂아 본 실험이 아니다.** 각각 다른 계산 경로로 재학습한 두 구성이다.

SHD의 결론은 해당 구성에서 L이 F보다 높았다는 것이다. 결합 위치 자체가 우위의 원인이라는 결론은 허용되지 않는다. N75.

---

# E. 초안 §4에서 빠진 완료 실험·정정·공개 사항

다른 thread의 대화 이력은 확인하지 않았다. 따라서 아래 목록은 **로그에 완료 기록이 있지만 BM §4에 충분히 포함되지 않은 항목**이다. 사용자가 실제로 어느 항목까지 이미 전달받았는지는 확정할 수 없다.

## E.1. 결과 목록

| 실험 | 완료된 결과 | 사용자에게 전달할 요점 |
|---|---|---|
| qa21 / E23 | ETT 16칸 및 AD main table | 규칙 (b) SpikF line fail, D 대비 ncd, AD 약점. 이후 (a) 사후 선택. N68 |
| qa22 / E24 | MQ-m·MQ-s validation screen | MQ-m stop, MQ-s만 후속 확인 자격. 개선 입증은 아님. N66 |
| qa23 / E25 | SWA screen | F와 Spikformer(DE) 모두 네 읽기 ncd, bar 실패, stop. N67 |
| qa24 / E27 | unchanged-spike graded 개입 | 두 bias에서 score·일부 예측 변화 확인. 효과 규모 작음, G4와 가산성 한계. N73 |
| qa25 / E28 | ETT query 개입 | Q1 두 dataset 확인, Q2·Q2r ETTm1만 확인, ETTh1 mixed. N72 |
| qa26 / E26 | state reset 및 branch 진단 | E18의 경계 branch reset이 오히려 MSE 감소. RMS 통제 전후 방향 차이. N70 |
| qa27 / E31 | 발화 보정 M_cal | F − M_cal +0.216, 5/5 양수, bar only. 최종 발화는 F의 39.3%. N74 |
| qa28 / E29 | 합성 검색 | 검출 5/5, L도 학습 성공. F − L +3.096은 보고 전용. N69 |
| qa29 / E30 | spike Q / QK routing | 세 비교 모두 ncd, F는 parameter와 추정 synaptic energy가 작음. N71 |
| qa30 / E32 | SHD 외부 검증 | F > S·D, L > F, M·P 활성 fail. N75 |

특히 **qa24, qa25, qa27은 contribution을 판단하는 직접 근거인데 §4 목록에서 빠졌다.**

## E.2. 데이터·코드·절차에 관한 정정

### 1. 공유 GPU pool 종료 코드 결함 — 미수정

`gpu_pool2.sh`는 같은 echo 안에서 `$(date)`가 `$?`를 덮어써서 `DONE(rc=0)`을 출력한다.

따라서 과거 qa17·18·20·21·22·29 등에서 이 문자열은 개별 job 성공의 증거가 아니다. RESULT 수, SKIP 여부, 산출물 검사가 별도로 필요하다.

qa27은 runner와 driver의 독립된 완료 조건을 확인했고, qa26·30은 자체 pool을 사용했다.

근거: Log:32432–32437, 32763, 33146, 33488, 33919.

### 2. MIT-BIH train CSV hash 축약 오기

qa13tok0 및 qa29 등록문의 train 파일 hash 끝 `…a8906`은 잘못됐다.

정확한 값은 다음과 같다.

```text
211f0902ea83543081575b26f22df9e1815257e3b464760311062ec867358906
```

따라서 축약은 `211f0902…58906`이다. test 파일 축약은 맞다.

데이터 교체가 확인된 사건은 아니다. 문서상의 hash 오기 정정이다. Log:32785–32790.

### 3. qa24 첫 실행 실패와 fix1

- 두 shard가 첫 F key의 npz를 만든 직후 segfault로 중단됐다.
- JSONL은 0행이지만 npz 두 개는 생성됐다.
- 원인은 NumPy MKL 다중 thread `dsyrk` 경로였다.
- fix1 `3e3631c06`에서 Spearman의 Pearson 계산을 `pearson_sums`로 교체하고 검증·driver 보호를 보완했다.
- 판정 규칙, 지표, 표본, 문턱은 유지됐다.
- 실패 실행의 두 npz hash는 최종 실행과 일치했다.

근거: Log:31849–31875, 33778–33780.

### 4. qa23 driver 정정

PART B에서 `git ls-tree`가 현재 폴더 기준 경로를 중복 적용해 시작 단계에서 멈췄다. 사전 등록 driver의 사본에서 206행에 `--full-tree`를 추가해 실행했다. 학습과 판정 전에 정정된 절차상 이탈이다.

근거: Log:29813–29834, 29857–29861.

### 5. 판정기 검증 범위의 한계

| 실험 | 확인된 검사 공백 | 이번 결과에 대한 판단 |
|---|---|---|
| qa21 | checkpoint 내부 검증, 일부 CSV·추가 field·경로 검사 부족 | 실제 위반 보고 없음. v1/v2 판정 동일. Log:30094–30099 |
| qa22 | 일부 비유한 값, 중복 header, 여분 열, 저장 행 경로 검사 부족 | 실제 입력에는 해당 없음. Log:29524–29525 |
| qa24 | `dz_rel` 파생 관계, natural beat 수, SE 허용 오차, bool/int 구분 | 네 종류의 변조 입력이 통과했지만 실제 결과 별도 대조 정상. Log:33780 |
| qa25 | 등록문 상대 허용 오차와 code의 절대 허용 오차 추가가 다름 | 1,680 block 중 한 건 상대 오차 2.35e−9. 판정 영향 없음. Log:33612 |
| qa26 | manifest digest 직접 대조, B row 일부 field와 산술 일관성 검사 부족 | 감사의 별도 대조에서 불일치 없음. Log:32693–32697 |
| qa27 | 일부 경로 예외, 초기 진단·gradient·commit 검증 제한 | 실제 산출물 별도 검사 정상. checkpoint 자체 독립 재검증 제한. Log:33987–33988 |
| qa28 | pair accuracy와 count 등의 내부 산술 일관성 검사 부분 누락 | 실제 행에서 불일치 없음. 등록 tag에서 시험 53/55. Log:31658–31674 |
| qa29 | CSV 여분 열, 전체 열 정합성, 30-epoch weight 재로드 확인 부족 | 실제 결과에 영향이 확인되지는 않음. Log:33569–33578 |
| qa30 | manifest가 지정된 일부 파일만 hash, config 164개 중 51개 검사, 일부 CSV·확률 검사 제한 | BL이 실제 백업 산출물에서 정상임을 별도 확인. Log:34219–34225 |

이들은 모두 같은 심각도의 결함이 아니다. 이번 결과를 일괄 무효로 처리할 근거도 없다. 다만 “모든 오류에 대해 fail-closed 검증 완료”라는 설명은 사용할 수 없다.

### 6. 비맹검 및 등록 전 실행 범위 공개

| 실험 | 공개해야 할 사실 |
|---|---|
| qa21 | 판정 전 AD test 2행 열람. Log:30022–30027 |
| qa22 | 판정기 출력 뒤 후속 등록 전 새 RESULT 9행의 test 열 일부 열람. Log:29460–29468 |
| qa23 | 기존 smoke에서 한 validation 쌍을 알고 있었음. Log:29862 |
| qa24 | 사전 지침의 checkpoint·표본 범위를 넘어 M 4,096 beat 등을 평가. Log:33778 |
| qa25 | 등록 전 두 checkpoint smoke 및 기존 causal 결과 열람. Log:30293, 32034–32042 |
| qa26 | 등록 전 7개 checkpoint smoke, 일부 weight 기술 및 RMS 값을 본 뒤 예상 작성. Log:30663–30669 |
| qa28 | pilot은 30 epoch 전체 학습. pilot 관찰 후 지표 변경. Log:30306–30332 |
| qa29 | 판정기 실행 전 RESULT 6행 전체 field 열람. 규칙은 먼저 commit됐고 변경 없이 10개 본 run을 포함. Log:33481–33484 |
| qa30 | 등록 전 1-epoch 공식 test 수치 열람, M 침묵 관찰 후 10% 활성 문턱 문서화, MIT-BIH·ETT 전체 평가가 smoke 지침 범위 초과. Log:34085–34090 |

특히 qa28의 지표 변경은 중요하다. **v1이었다면 학습 F 5/5에서 not detected였고, G를 추가한 v2에서 5/5 detected로 바뀌었다.** 변경은 별도 pilot을 통해 본 등록 전에 이뤄졌지만, 완전히 독립적인 진단 검증으로 표현하면 안 된다. Log:31676–31684.

### 7. qa26 BG 정정 네 건

BM:94는 네 건이 있다고만 썼다. 실제 내용까지 전달해야 한다.

- 초기 대비 gain 변화의 집계 단위를 checkpoint 평균에서 population neuron 단위로 바로잡음.
- RMS matching은 학습 표본의 개입 없는 forward 기준이다. τ32는 전부, τ4는 일부를 제거한다.
- B1의 slow − fast 부호와 상대 손해의 방향, ETT %p 단위를 구분함.
- branch 개입의 발화율·query 크기를 추가하고 donor·shuffle의 draw 전체로 정정함.

또한 발화 감소가 MSE 개선의 공통 원인이라는 설명은 성립하지 않는다. shuffle은 발화가 증가했음에도 MSE가 감소했다.

근거: Log:32417–32428, 32561–32572, 32591–32599, 32605–32627.

### 8. 추가 코드 변경과 재현 주의사항

- qa22의 `neo_mtq`로 MQ-m·MQ-s가 추가됐다. `model.py:1332–1354`
- qa29의 `neo_key_neo`로 K의 입력 경로 변경이 추가됐다. `layers.py:250–258`
- qa27의 `neo_mcal`과 고정 gain buffer가 추가됐다. `layers.py:555–565`, `model.py:1398–1430`
- qa30의 `neo_linrec`와 SHD trainer가 추가됐다. `config.py:297`, Log:33203–33210
- qa27·29 판정기는 새 config key 때문에 이후 통합 tree에서 재실행 시 멈출 수 있다. 실제 판정은 각각의 등록 tag에서 이뤄졌다. Log:32783, 33144, 33577.
- qa30 trainer 자체에는 자료 sha256 검사가 없다. driver·judge·특징 baseline에서 확인한다. 성능 평가 1회와 별도로 syops·attention 측정으로 두 번 순회하므로 test forward는 세 번이다. Log:34226–34228.

---

## E.3. Linrec 동치성 독립 검토

### 수학적 동치성

기존 predictor는 다음을 계산한다.

\[
v_{t+1}=v_0+\sum_{j=0}^{t}b_{t-j}F_j
\]

α=1이고 `pred`, full history, 비발화 branch이면 모든 계수가 \(b_d=h\)다. 따라서

\[
v_{t+1}
=v_0+h\sum_{j=0}^{t-1}F_j+hF_t
=v_t+hF_t.
\]

해당 조건 아래에서는 실수 산술로 정확히 동일하다.

`neurons.py:546–562, 626–647, 669–683`이 이 조건과 구현을 확인해 준다.

단, 적용 범위는 제한된다.

- 정확히 `PopulationFLIF` 클래스
- α=1
- `method='pred'`
- full history
- `soma='lif'` 및 branch 비발화
- 모든 계수가 동일하고 step과 일치

fractional order, finite memory, selective/recurrent population, 발화 member는 지원하지 않는다.

### 계산 복잡도

| 항목 | 기존 | Linrec |
|---|---|---|
| branch history 재합산 | \(O(N^2)\) | \(O(N)\) |
| 저장되는 증분 history | 있음 | 없음 |
| boundary branch reset | 상태와 과거 증분 모두 제거 | branch 상태만 제거 |
| 전체 attention | \(O(N^2)\) | \(O(N^2)\) |

따라서 **Neocortex의 해당 branch 적분 구현이 선형이 된 것**이다. 전체 모델의 복잡도가 선형이 된 것은 아니다.

근거: `neurons.py:647–661`, `check_qa30_linrec.py:527–542`, Log:33426–33427.

### 수치 동치성 — BM:96의 오류

> “시험에서 spike 1개 flip이 있었다.”

이 문장은 근거와 맞지 않는다.

Log:33134의 `60 PASS + FLIP-NOTED 1`은 **시험 사례 한 건이 FLIP-NOTED**라는 뜻이다. spike event 한 개라는 뜻이 아니다.

`check_qa30_linrec.py:26–29, 68–73`은 첫 round에서 다음을 관찰했다고 명시한다.

- 409,600개 spike 중 **5개 flip**
- flip 없는 row 99.98%
- 전체 row membrane 상대 오차 0.056
- gradient 상대 오차 0.033
- 해당 결과 관찰 후 BD round에서 `FLIP-NOTED` 한계 설정

통합 등록 기록에서 예외 사례는 float32, T=100, `init_first`다. 실제 SHD 등록 모델은 `neo_init='zero'`를 사용한다. `train_shd_qa30.py:101–108, 131–135`.

| 검사 | 기록 |
|---|---|
| Neuron 단위 | 60 PASS + FLIP-NOTED 1 |
| Boundary reset | 9 PASS |
| Model 단위 | 54 PASS |
| 저장 결과 | 4 PASS |
| SHD smoke reload | 6 PASS |

근거: Log:33134–33136, 33410.

Model 검사에서는 관찰한 PopulationFLIF spike flip을 한 개라도 허용하지 않는다. Float64 허용치는 \(10^{-10}\), float32는 \(2\times10^{-4}\)다.

저장 checkpoint 비교에서는 다음 기준을 사용했다.

- MIT-BIH flag off: 기록 macro-F1 오차 ≤ 1e−6
- MIT-BIH flag on: F1 차이 ≤ 1e−4, 예측 일치율 ≥ 99.9%
- ETT flag off: MSE·MAE 기록 오차 ≤ 2e−6
- ETT flag on: MSE·MAE 차이 ≤ 1e−5

근거: `check_qa30_linrec.py:433–463, 468–495`.

**확인되지 않은 것:** 동일 seed로 기존 방식과 linrec 방식의 SHD 50-epoch 전체 학습을 각각 수행해 최종 weight와 결론이 같음을 입증한 실험은 없다. 동일 weight의 forward·gradient 비교와 전체 학습 궤적의 동치성은 구분해야 한다.

### 사용자에게 전달할 정정 문장

> SHD에서 사용한 linrec은 비발화 population LIF branch의 특정 조건에서 기존 계산과 실수 산술로 동치인 구현입니다. 부동소수점 합산 순서가 달라 완전한 수치 일치를 보장하지는 않습니다. 모델 단위 54개 점검은 통과했으며, 별도의 float32 초기화 변형 neuron 시험 한 건에서는 spike flip이 관찰됐습니다. 기존 MIT-BIH와 ETT 저장 모델은 원래 경로로 학습됐습니다.

---

# F. Coordinator 초안 오류 목록 및 수정 권고

## P1 — 결론을 바꾸는 오류

| 위치 | 문제 | 교체 문장 |
|---|---|---|
| BM:7, 42–43 | 실제 과제에서 기억 이득이 하나도 확인되지 않았다고 일반화 | “대표 설정에서는 기억 전달의 일관된 성능 이득이 확립되지 않았다. 46-token MIT-BIH와 일부 ETT 설정에서는 관련 양성 비교도 관찰됐다.” N38·54·56 |
| BM:42 | F − L과 F − Qs/QKs를 동일한 결합 위치 비교로 취급 | “F − L은 직접 query와 late fusion 구성 비교이며, F − Qs와 Qs − QKs는 각각 readout 경로와 key routing을 바꾸는 비교다.” N58·71·75 |
| BM:85 | 접근이 성능으로 이어지지 않는다는 인과적 해석과 SHD까지의 포괄 | “MIT-BIH·ETT에서 접근 경로가 검출됐다. 재학습 성능 비교는 설정에 따라 달랐으며 SHD에서는 완전한 접근 진단을 수행하지 않았다.” N64·72–75 |
| BM:57–58, 78 | 기존 soma 제거 옵션의 실제 출력과 branch pre-reset 가능성을 불완전하게 설명 | “현재 soma 없는 옵션은 member spike를 OR로 합치는 경로 또는 제약된 popk 경로다. 네 stream과 branch pre-reset readout을 보존하려면 별도 구현이 필요하다.” `layers.py:603–613`, `model.py:786–802` |

## P2 — 수정 필요

| 위치 | 문제 | 교체 문장 또는 수정 방향 |
|---|---|---|
| BM:11 | MIT-BIH “차이 없음” | “두 bias 설정 모두 뚜렷한 차이가 확인되지 않았다.” N58 |
| BM:18 | qa26 고정 weight 제거와 재학습 대조 혼동 가능 | “E18 재학습에서는 F − FR +2.19% worse였고, 고정 F의 경계 양쪽 reset은 R −4.815% better였다.” N59·70 |
| BM:21–38 | 중요한 대조 누락 | N01·26·38·54·56·58·68 및 SHD P, qa29 Qs − QKs 추가 |
| BM:42 | SHD 역전을 `shown`으로 표현 | “F − L은 worse이며 결합 label은 reversed다.” N75 |
| BM:50 | 실제 초기 mixing weight 모호 | “기준 모델은 각 mixing weight를 0.5로 시작한다.” P:381 |
| BM:58 | train-mode BN까지 LTI로 일반화 | “고정 BN 통계를 사용하는 추론의 입력 의존 부분에 한해 다중 상태 LTI 표현이 가능하다.” `model.py:501–510` |
| BM:59 | 공유·독립 Linear와 dense mixing만 구분하지 않음 | shared D→D, independent D→D, dense 4D→4D를 각각 parameter 1×·4×·16×로 구분 |
| BM:61, 68 | 제안을 Qs와 같은 조건으로 오인 가능 | “Qs는 soma spike를, 제안은 branch membrane을 projection한다.” N71 |
| BM:65 | kernel 근사를 시간척도 붕괴로 해석할 위험 | “조사한 window에서 branch 합의 선형 kernel이 단일 지수로 잘 근사됐다.” N70 |
| BM:67 | 다른 10월 실험들을 모두 K/V 구조로 설명 | “Neo-mixer·BiX·T_h 정렬 실험을 구분한다.” Log:2067, 2104–2109 |
| BM:71–75 | query 추가비용을 전체 구조 배율처럼 제시 | “다른 연산과 발화가 유지되는 조건에서 query projection 추가분을 합한 비용이다.” |
| BM:82 | memoryless 및 matched τ 대조 없음 | “저장 M·M_cal 참고와 함께 새 구조의 동일 경로 memoryless·homogeneous τ 대조를 등록한다.” N63·74 |
| BM:86 | 순서 해독을 과거 patch 복원과 동일시 | “이전 patch의 정규화된 값이 선형으로 복원되며, 교란 시 뒤 query가 변화한다.” N22·34·42·48 |
| BM:88 | RMS 통제에 따른 반전 누락 | “전체 억제와 RMS 통제 후의 branch 상대 손해가 다르게 나타났다.” N70 |
| BM:89 | C6의 선택 편향과 AD 반대 결과 누락 | 규칙 (a)의 사후 선택, (b) line fail, AD PA-F1 worse를 병기. N26·68 |
| BM:92–96 | 완료 및 공개 사항 목록 불충분 | E절 목록으로 보완 |
| BM:96 | FLIP-NOTED 시험 한 건을 spike 한 개로 해석 | “한 neuron 시험 조건에서 flip이 관찰됐고 첫 round 기록에는 409,600개 중 5개로 적혀 있다.” `check_qa30_linrec.py:71–73` |

## P3 — 사소하지만 고칠 사항

- `5/5`와 `5/0`을 혼용하지 않는다. 전자는 양수 seed 수/전체, 후자는 양수/음수 개수다.
- MIT-BIH는 macro-F1, SHD는 accuracy, forecasting은 상대 MSE라는 지표를 표 머리에서 명시한다.
- `ncd`, `bar only`, `not shown`을 한 열에 혼용하지 말고 판정과 채택 여부를 분리한다.
- `D`가 embedding dimension과 Spikformer(DE)의 조건명으로 동시에 쓰이므로 수식에서는 \(d_{\mathrm{model}}\)처럼 구분한다.
- C-a의 표현에서 `neuron 시간 = token 시간`은 Neocortex 경로에 한정한다.
- `pre-reset`, `non-resetting`, `post-reset`을 서로 구분한다.

---

## 최종 권고

이번 결과를 종합하면, 논문을 기억 효용의 실패 사례로 재정의하는 것보다 다음 세 기여로 재구성하는 것이 낫다.

1. **구조적 기여** — token별로 누적되는 spiking state와 병렬 attention을 직접 membrane query로 연결한다.
2. **분석적 기여** — 기억 표현, attention 접근, 출력 변화, 재학습 효용을 구분하고 각각의 성립 범위를 실험으로 보여준다.
3. **경험적 기여** — forecasting에서의 경쟁력과 낮은 추정 synaptic energy, 조건부 분류 이득, SHD 결합 역전 및 AD 한계를 함께 보고한다.

Dendrite-only 구조는 이 방향을 보강할 수 있는 후속 가설이다. 특히 soma에서 합치기 전 네 상태를 직접 읽는 실험이 C-b와 C-c의 관계를 재검토하는 데 유용하다. 현재 단계에서는 기존 F를 기준 구조로 유지하며, 새 구조의 검증과 논문 contribution 확정을 분리하는 것을 권한다.

**수정 후 사용**