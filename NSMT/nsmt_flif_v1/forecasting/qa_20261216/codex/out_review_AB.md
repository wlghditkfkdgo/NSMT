# 종합 판정 — **다시 조사 필요**

**P1 12건 · P2 5건 · P3 2건**

보고서의 후보 선별 작업은 유용합니다. 특히 CAP의 recency shortcut 발견과 PMSM의 물리적 시간척도 분석은 후속 연구에 남길 가치가 있습니다. 다만 **문헌 공백에 관한 핵심 주장 두 가지가 원문으로 반박됐고, 일부 후보는 AA의 근거 상한과 필수 조건을 충족하지 않았습니다.**

| 감사 질문 | 판정 |
|---|---|
| 기존 점수표에서 실제 과제 중 종합·특화 기준 통과 후보가 없는가? | **맞음.** 원점수 기준 |
| 실제 공개 과제 중 이 기여를 충분히 시험할 후보가 없는가? | 결론 유보. 누락된 원문과 채점 오류가 있음 |
| 단일·다중 decay를 비교한 PMSM 연구가 없는가? | **틀림.** 2024년 학위논문에서 직접 비교 |
| 실제 연속 신호의 시간척도를 대조한 SNN 연구가 없는가? | **틀림.** 기존 논문에 관련 실험 존재 |
| TS-Haystack은 코드가 공개되지 않은 반합성 benchmark인가? | **틀림.** 최신판은 공개 코드와 자연 신호 과제 포함 |
| 학술 DB 전수 탐색을 완료했는가? | **아님.** 제한된 검색 결과를 대상으로 한 선별 조사 |
| AA와 보고서가 사용자 요청 2번에 충분히 답했는가? | **부분 충족.** 구조적 novelty의 방향은 적절하며, 기여별 필요성과 문헌상 독창성은 추가 검증 필요 |

감사는 읽기 전용으로 수행했습니다. 파일 생성·수정, `ASSESMENT.md` append, 모델 학습, 데이터 다운로드는 하지 않았습니다.

아래에서 `보고서`는 `NSMT/reports/기여별 필요 데이터셋 전수 탐색.md`, 분야별 노트는 `NSMT/research_notes/기여별 필요 데이터셋 전수 탐색/` 아래 해당 파일을 가리킵니다. `AA`는 지정하신 `out_contrib_AA.md`입니다.

---

# 1. 지적 목록

## P1 — 사용자에게 보고하기 전에 반드시 수정

### 1. 학술 DB 전수 탐색의 범위를 과대하게 설명했다

**근거** — 보고서 229–239행, SNN 노트 322–358·380–393행, AA 975–992행.

검색하지 않은 DB를 공개한 점은 적절합니다. 하지만 OpenAlex·arXiv·OpenReview에 대해서도 전수라는 표현은 성립하지 않습니다.

| DB | 실제 수행 범위 |
|---|---|
| OpenAlex | 17개 검색식, relevance 순으로 각각 상위 25건 |
| arXiv API | 17개 검색식, 각각 최대 25건 |
| OpenReview API | 17개 검색식, 각각 최대 25건 |
| Semantic Scholar | HTTP 429로 실패 |
| Google Scholar·Scopus·Web of Science·IEEE Xplore·ACM DL·PubMed | 직접 검색하지 않음 |
| 나머지 4개 분야 | 일반 웹 검색 및 원문 직접 열람 |

예컨대 OpenAlex의 `memory deep time series models` 검색은 603,497건 중 25건을 가져왔습니다. 1,038건은 전체 검색 결과 수가 아니라 실제 가져온 결과 수입니다. 중복 제거 후 733건이라는 계산은 맞습니다.

웹 검색 125회라는 합계도 맞지만, 검색 횟수가 문헌 포괄성을 보장하지는 않습니다.

**수정 방법**

제목과 요약에서 전수를 삭제하고 다음처럼 명시하십시오.

> 5개 영역의 공개 자료와 학술 DB 검색 결과를 대상으로 수행한 제한적 scoping review. 학술 API는 검색식별 상위 25건으로 제한했으며, 분야별 문헌의 전체 포괄성은 보장되지 않는다.

후속 조사에서는 분야별 학술 DB 직접 검색, pagination, 인용·피인용 추적, 학위논문 저장소 검색을 추가해야 합니다. 이번에 발견한 가장 중요한 반례가 바로 미열람 학위논문이었습니다.

### 2. 근거 수준별 점수 상한이 실제로 위반됐다

**근거** — AA 1080–1105행, SNN 노트 185–188·278행, 착용 노트 578–582·609–613·650행, 물리 노트 90·532–546행.

AA의 상한을 그대로 적용하면 다음과 같습니다.

| 항목 배점 | E1 상한 | E2 상한 |
|---:|---:|---:|
| 12 | 4.8 | 9 |
| 10 | 4 | 7.5 |
| 8 | 3.2 | 6 |
| 5 | 2 | 3.75 |

실제 위반 또는 근거 부족 사례입니다.

| 후보 | 노트 점수 | 문제 |
|---|---:|---|
| CAMELS-US, SNN 노트 | A3 4, E1 | 상한 3.2 초과 |
| CAMELS-US, SNN 노트 | D3 3, E1 | 상한 2 초과 |
| DCASE | B1 5, E1 | 상한 4.8 초과 |
| Capture-24, SNN 노트 | D2 5·D3 3·D4 5·D5 4 | A1·D1 외 E1이라는 노트의 명시와 불일치 |
| Arrival-order diarization | D4 4·D5 5 | 나머지 E1–E2라는 표기와 불일치 |
| PMSM | D3 4 | 비용에 관한 동일 조건 실험이 없고 E2로 보면 상한 3.75 |
| OpenPack | D3 4 | runtime 근거가 없다고 직접 기록 |
| Hang-Time | D3 5 | runtime 근거가 없다고 직접 기록 |

특히 **Capture-24는 같은 후보에 51점과 43점이 부여된 이유를 채점자 간 주관적 차이만으로 설명할 수 없습니다.** SNN 노트의 세부 근거 수준을 문자 그대로 적용하면 D축에서만 9점이 줄어 42점이 됩니다. 이는 근거 표기를 그대로 적용한 예시이며 최종 재채점값은 아닙니다.

**수정 방법**

모든 후보에 12개 세부 항목별로 `점수 / E등급 / 원문 근거 / 적용 protocol`을 기록하십시오. 정수 점수를 쓴다면 상한을 내림 처리할지 소수점을 허용할지도 먼저 고정해야 합니다.

### 3. Eligible 판정이 AA의 M1–M10과 일치하지 않는다

**근거** — AA 820–833·852–866·1071–1076행, 보고서 138–160행.

| 후보 | 현재 | 감사 권고 | 미해결 필수 조건 |
|---|---|---|---|
| CAMELS-US | Eligible / Pending | Pending | M5·M7·M9, 정확한 forcing 버전 |
| PMSM | Eligible | Pending | 제안한 cold-start protocol의 M5·M7, 독립 profile 수 |
| DCASE 재-cue | Eligible | Pending | M3·M5·M7, 실제 재-cue 가능 녹음 수 |
| SzCORE | Eligible | Pending | M2·M7·M9, 인용 실험의 재현 범위 |
| OpenPack | Eligible | Pending | M7 및 protocol 확인 |
| Hang-Time | Eligible | Pending | M7 |
| N-CMAPSS | Eligible | Diagnostic only 또는 Pending | 모의 engine response, test label 접근·비용 미확인 |

환경 노트 473행은 CAMELS의 실행시간을 추정하지 못했다고 적고, 495행은 M1–M10을 모두 확인했다고 선언합니다. 착용 노트 662·782·827행에도 실행시간 근거가 없다고 명시돼 있습니다.

SzCORE는 더 중요한 문제가 있습니다. [LookAroundNet §3.2, Tables 1·6](https://arxiv.org/html/2601.06016v1)은 TUSZ와 비공개 Kvikna를 함께 훈련했고, 전체 기록을 사전 처리하는 offline 설정을 사용했습니다. 공개 자료만 쓰는 매초 causal 평가와 동일한 조건의 E3 근거로 옮길 수 없습니다.

**수정 방법**

공식 dataset의 이용 가능성, 발표 protocol의 재현 가능성, 새로 제안한 실험의 적격성을 별개로 판정하십시오. 모델 실행시간은 측정값 또는 입력량·연산량·비교 가능한 공개 runtime에 근거해야 합니다.

### 4. PMSM의 핵심 문헌 공백은 직접적인 반례가 있다

**근거** — 보고서 3·36·40·87·89·269행, 물리 노트 19·35·141·180·244·681행.

이번 감사에서 가장 중요한 발견입니다.

**Wilhelm Kirchgässner의 2024년 박사학위논문이 동일 Paderborn PMSM 자료에서 단일·다중 EWMA를 비교했습니다.**

[학위논문 §6.4, Fig. 6.12, 인쇄 p.75](https://digital.ub.uni-paderborn.de/hs/download/pdf/7664038#page=93)

- EWMA span 개수를 1개부터 10개까지 변경했습니다.
- OLS와 Ridge를 비교했습니다.
- 초기 calibration 시간을 0·10·30분으로 변경했습니다.
- 최저 MSE는 OLS에서 2개, Ridge에서 3개 span으로 나타났습니다.

같은 논문의 [§6.2–6.3, Tables 6.1–6.3](https://digital.ub.uni-paderborn.de/hs/download/pdf/7664038#page=86)에는 현재값만 이용한 대조도 있습니다.

| Plain OLS 구성 | Generalization set MSE, °C² |
|---|---:|
| 현재값 | 118.33 |
| EWMA 4개 추가 | 26.38 |
| EWMA와 EWMS 추가 | 23.45 |

해당 실험은 69 profiles를 사용했고, generalization set은 16·20·48·53·60, 별도 test set은 65, validation은 71입니다. Fig. 6.12의 span 탐색은 profile 65에서 평가했습니다.

따라서 269행의 현재값 대조 및 단일 EWMA 발표가 없다는 주장도 수정해야 합니다.

**수정 방법**

PMSM의 B2에 이 논문을 직접 반영하십시오. 현재 제안된 split과 일치하지 않으므로 우선 E2로 취급하는 것이 타당합니다. E2에서 B1과 B2가 받을 수 있는 최대 합은 15점입니다. 이 문헌을 발견했다는 이유만으로 B ≥ 16을 부여할 수는 없습니다.

오히려 연구 질문을 다음처럼 정교하게 만들 수 있습니다.

> 이미 2–3개의 고정 exponential trace로 설명되는 실제 열 상태 추정에서, heterogeneous neuronal dynamics가 추가적인 예측 가치를 제공하는가?

### 5. PMSM baseline의 feature·split·초기조건이 서로 섞였다

**근거** — 보고서 47·80·87·243행, 물리 노트 176–206행.

[TNN Table III](https://arxiv.org/pdf/2103.16323#page=7)의 OLS 4.47과 TNN 2.87은 맞습니다. 그러나 그 OLS가 보고서에서 말한 네 개 span의 EWMA만 썼다는 사실은 해당 표에서 확인되지 않습니다.

- [deep-pmsm 설정](https://github.com/upb-lea/deep-pmsm/blob/master/pmsm/preprocessing/config.py#L22-L24)의 span은 840·1320·3360·6360입니다.
- 박사학위논문 Table 6.2의 span은 1320·3360·6360·9480입니다.
- 학위논문 Table 6.3에서 basic feature와 EWMA만 쓴 OLS는 184 parameters이고, EWMS까지 포함하면 328입니다.
- TNN Table III의 328 parameters가 네 EWMA만 사용했다는 근거는 부족합니다.

또한 [공식 TNN notebook](https://raw.githubusercontent.com/wkirgsn/thermal-nn/main/TNN_pytorch.ipynb)의 전체 profile 최대값 정규화와 첫 정답 온도 초기화는 확인됩니다. 이를 다른 논문의 발표 수치에 일괄 귀속할 수 없습니다.

[complexNDM §V 및 Table IV](https://arxiv.org/html/2511.16093v1#S5)의 pfNDM 0.91은 선행 방법의 재인용 수치입니다.

**수정 방법**

논문·코드별로 feature, 초기조건, 평가 profile, sampling rate, normalization fit 범위를 구분하십시오. 초기 정답 온도 제공은 운영 가정과 cold-start 과제의 차이로 설명하고, 전체 데이터 통계 사용은 별도 누수 문제로 다루십시오.

### 6. CAP의 96.6%를 순서 필요성의 상한으로 해석한 것은 잘못이다

**근거** — 보고서 3·46·70·93행, 생체 노트 54–96행, `scripts/cap_multiwin.py:7–26,35–45`, `cap_shortcut.py:6–12,28–34`, `cap_diag.py:29–45,82–99`.

CAP 진단에는 네 가지 문제가 있습니다.

1. [공식 CAP.m](https://physionet.org/content/capslpdb/1.0.0/CAP.m)은 연속된 짧은 gap을 계산해 CAPtime과 rate를 출력합니다. T1의 개별 membership은 공식 규칙에서 재구성한 표지이고, T2는 자체 파생 label입니다.
2. 30·60·90·120·180초 nested count는 가까운 사건과 먼 사건을 구별합니다. gap 순열을 바꾸면 count도 달라질 수 있습니다. 이를 일반적인 permutation-invariant pooling으로 해석하면 안 됩니다.
3. 0.966은 oracle onset을 사용하고, 훈련 fold의 label로 lookup table의 다수결을 적합한 record-grouped 2-fold accuracy입니다. 완전한 training-free 통계량이 아닙니다.
4. 0.516·0.515는 전체 표본에서 최적 threshold를 찾은 결과입니다. 0.966과 동일한 평가 방식이 아닙니다.

결정적으로 **3.4%는 그 lookup predictor의 오분류율**입니다. 정확한 순차 논리가 필요한 사례의 비율은 추정할 수 없습니다.

추가로 `cap_diag.py:86–97`은 `round(gap/tol)`과 인접 bucket을 사용합니다. `tol=2`일 때 1초와 3초는 허용 오차 안이지만 Python의 반올림 결과는 0과 2여서 비교에서 누락될 수 있습니다. 5,828쌍은 표본 재사용을 허용한 match 개수이기도 합니다.

**수정 방법**

- T1과 T2를 독립 채점하십시오.
- 0.966은 `oracle-timing, lag-binned count lookup`으로 명시하십시오.
- 모든 shortcut을 동일한 외부 fold와 지표로 비교하십시오.
- matched pair 탐색을 완전 열거 또는 누락 없는 범위 검색으로 검산하십시오.
- detector 출력에서 같은 결과가 유지되는지 확인하기 전까지 Diagnostic only를 유지하십시오.

### 7. CAMELS-US의 static feature 기간 중첩은 원문에서 확인할 수 있다

**근거** — 보고서 68·253행, 환경 노트 19–36·473–497행, 감사 Z 635행.

[Addor et al. 2017 §2 및 Table 2](https://hess.copernicus.org/articles/21/5293/2017/hess-21-5293-2017.pdf#page=5)는 CAMELS의 climate indices를 **1989-10-01–2009-09-30** 자료로 계산했다고 명시합니다.

[Kratzert et al. 2019](https://hess.copernicus.org/articles/23/5089/2019/)의 평가 기간은 **1989-10-01–1999-09-30**입니다. 평가 기간 전체가 climate indices 산출 기간에 포함됩니다.

이는 관측 유량 정답을 직접 제공하는 누수와는 구별해야 하지만, 엄격한 인과적 history utility 실험에서는 중요한 사전 정보입니다.

또한 [저자 공식 저장소](https://github.com/kratzert/ealstm_regional_modeling)는 수정된 `maurer_extended` forcing을 사용했다고 명시합니다. 원본 CAMELS의 배포 버전만 적으면 재현성이 충분하지 않습니다.

**수정 방법**

공식 protocol 재현과 train-only 기후 통계 실험을 분리하십시오. 후자에서는 static climate index를 훈련 기간으로 재계산하거나 제거하고, 같은 조건을 모든 대조군에 적용해야 합니다.

환경 노트 477행의 test 기간 DOY climatology 진단도 AA §4g와 충돌합니다. 후보 선별에는 train/validation만 사용하십시오.

### 8. DCASE 공식 과제의 근거가 재-cue 파생 과제로 이전됐다

**근거** — 보고서 37·99·107·142·271행, 착용 노트 609·623–673행.

[DCASE 2024 공식 규칙](https://dcase.community/challenge2024/task-few-shot-bioacoustic-event-detection)은 다음을 확인해 줍니다.

- 훈련 자료에는 multi-class annotation이 있습니다.
- validation과 evaluation은 파일마다 단일 target class입니다.
- 최초 5개 POS 후의 event를 검출합니다.

훈련 자료에 여러 class의 annotation이 있다는 사실만으로 같은 녹음에서 충분한 재-cue 쌍이 확보된다고 결론 내릴 수 없습니다.

최소한 다음 조건을 만족해야 합니다.

- 두 target class가 각각 5개 이상의 유효한 support event를 가짐.
- 두 support가 끝난 뒤 공통 probe가 존재함.
- probe의 정답이 cue에 따라 실제로 바뀜.
- UNK와 불완전 annotation이 적절하게 처리됨.
- 독립된 recording·source 단위의 평가 분할이 가능함.

이 조건을 확인한 기록 수는 미확인입니다.

**수정 방법**

공식 DCASE와 파생 re-cue 과제를 분리하십시오. 공식 규칙은 C1 E3의 근거가 될 수 있습니다. C2의 자연 개입 가능성은 현재 E1로 두면 상한 3.2입니다. 그러면 10+6이었던 C축은 최대 13.2로 내려갑니다.

이 경우 DCASE는 C-c 특화 기준에 단 1점 부족하다는 현재 설명보다 상당히 멀어집니다.

### 9. 반감기 22 token을 기억의 절대 한계로 해석했다

**근거** — 보고서 27·95·105–107·115·285행, AA 580–628·1451–1530행.

가지의 무입력 감쇠 반감기 계산은 맞습니다. 하지만 τ=32인 가지에서 초기 신호의 잔존 비율은 다음과 같습니다.

\[
r(k)=\left(\frac{31}{32}\right)^k
\]

| 경과 token | 선형 branch 잔존 비율 |
|---:|---:|
| 22 | 약 49.7% |
| 44 | 약 24.7% |
| 69 | 약 11.2% |
| 100 | 약 4.2% |

22 token 뒤에도 절반에 가까운 신호가 남습니다. 실제 query에 전달되는 정보량은 branch mixing, soma reset, 입력, normalization에도 의존합니다.

물리적 감쇠 간격을 정하는 것은 일반적으로 **patch stride**입니다. patch 길이와 stride가 같은 경우에만 보고서의 단순 환산이 그대로 성립합니다.

더구나 DCASE 제안은 0.1초 token에 30–60초 probe입니다. prefix를 반복해도 probe 후반은 300–600 token 떨어져 있으므로 제안 자체가 보고서의 22-token 조건을 해결하지 않습니다.

[Personal VAD §2.2.3, Fig. 2](https://arxiv.org/pdf/1908.04284)에서 ET는 enrollment embedding을 매 frame 음향 입력에 결합하는 방식입니다. LSTM을 사용하므로 보고서의 `memoryless late fusion L`과 동일하지 않습니다.

**수정 방법**

22 token은 사전 정의한 lag 분석의 기준점으로 사용하십시오. 같은 K/V를 캐시한 상태에서 history 경로만 바꾸고, query norm을 맞춘 후 상대 ranking과 정답 margin을 측정해야 합니다. L, U, ET, analog recurrent query를 각각 구별하십시오.

### 10. 실제 신호의 SNN 시간척도·state 대조가 없다는 주장은 반박된다

**근거** — 보고서 3·117–119·127·287행, SNN 노트 24·35–36·49행.

| 선행 연구 | 원문에서 확인한 대조 |
|---|---|
| [SeqSNN Fig. 4(c,d)](https://arxiv.org/html/2402.01533) | METR-LA·Solar에서 LIF decay β 변화 |
| [Task-aware LIF time constants Fig. 4](https://arxiv.org/pdf/2508.20121#page=14) | 실제 ECG 분류의 time constant sweep |
| [Advanced Science 2026, Fig. 5b–d, §4.4](https://pmc.ncbi.nlm.nih.gov/articles/PMC13502350/) | EPHNOGRAM ECG·PCG에서 homogeneous와 heterogeneous adaptation time constants 비교 |
| [NSA Table 2](https://arxiv.org/pdf/2505.22035#page=5) | WISDM·OpenBMI 등 여러 과제의 NoTD 대조 |
| [Ma et al. Table I](https://arxiv.org/pdf/2502.09449#page=4) | GSC·TIMIT 등에서도 NoTD 결과 보고 |

EPHNOGRAM 연구는 adaptation 시간상수이고, 무작위 segment 분할을 사용하며, membrane τ와 정확히 같은 변수를 다루지는 않습니다. 그럼에도 실제 신호에서 시간척도를 대조한 SNN 연구가 전혀 없다는 주장은 유지할 수 없습니다.

**수정 방법**

다음 수준으로 제한하십시오.

> 이번에 검토한 연속값 시계열 SNN 문헌에서는 동일한 실제 과제와 평가 조건에서 calibrated memoryless control, sample-wise shuffle retraining, position-aware control을 함께 사용한 연구를 확인하지 못했다.

이 역시 전수 조사 후 확정할 수 있는 범위입니다. `최초`는 삭제하십시오.

### 11. TS-Haystack 최신판과 자연 대화 benchmark가 누락됐다

**근거** — 보고서 3·37·109·123–127·239·279행, SNN 노트 283–292행.

가장 가까운 선행 자원을 조사한 부분의 결론이 달라집니다.

#### TS-Haystack

보고서는 2026년 3월 v2를 사용했습니다. [최신 v6](https://arxiv.org/html/2602.14200v6)는 2026년 6월 30일 공개됐습니다.

| 자원 | 신호 | 구성 |
|---|---|---|
| Capture24-Haystack | 손목 가속도 | 반합성 |
| Sleep-Haystack | 13채널 PSG | 실제 연속 구간 |
| LTAF-Haystack | 2-lead ECG | 실제 연속 구간 |
| UK-DALE-Haystack | 가정 전력 | 반합성 |

[공식 GitHub](https://github.com/AI-X-Labs/TS-Haystack)는 생성 코드·학습·평가 코드를 제공하고, [Hugging Face collection](https://huggingface.co/collections/nz00shuuuu/ts-haystack)도 공개돼 있습니다. [저장소 라이선스](https://github.com/AI-X-Labs/TS-Haystack/blob/main/LICENSE)는 CC BY-NC 4.0입니다. 개별 데이터의 이용 조건은 별도로 확인해야 합니다.

이미 실제 신호를 사용한 Ordering, State Query, Antecedent 과제가 있습니다.

#### REAL-T

[REAL-T 공식 dataset card](https://huggingface.co/datasets/REAL-TSE/REAL-T/blob/main/README.md)는 실제 회의·대화 mixture, enrollment 음성, 화자별 활동 annotation, timing F1을 제공합니다.

- DEV 1,991쌍, EVAL1 2,000쌍, EVAL2 3,000쌍.
- CC BY-SA 4.0과 원 corpus 조건 적용.
- 평가 전용. DEV를 포함해 모델 훈련·fine-tuning은 허용되지 않음.
- DEV와 EVAL1은 session이 분리됨.

다만 [2025년 원논문 §3.3](https://www.isca-archive.org/interspeech_2025/li25da_interspeech.pdf#page=3)의 PRIMARY는 지배적으로 발화한 화자를 선택합니다. `dominant speaker` shortcut이 존재할 수 있습니다.

**수정 방법**

두 자원을 반드시 재조사하고 별도 점수표를 작성하십시오. 광범위한 benchmark 부재 주장을 삭제한 뒤, 새 benchmark가 추가할 차별점을 구체화해야 합니다.

### 12. 과제의 계산 요구와 제안 모델의 우월성이 섞였다

**근거** — 보고서 42·54·89·127·285–287행, AA 19·933–971·1324–1359행.

보고서 결론은 학습된 neuronal mechanism이 손 설계 대조를 넘어야 해당 과제가 기여를 필요로 한다고 해석합니다. 이 정의는 모델 성능을 보고 과제의 가치를 판정하게 만들 위험이 있습니다.

예를 들어 multi-EWMA가 PMSM의 온도 추정을 잘 수행한다면, 이는 multi-timescale 계산이 유용하다는 긍정적 근거가 될 수 있습니다. 동시에 특정 SNN 구현이 필요한 이유는 약해질 수 있습니다.

두 판단을 분리해야 합니다.

| 판단 단계 | 검증 대상 |
|---|---|
| 과제 요구 | 현재값·위치·단일 적분으로 충분한가 |
| 기전의 실현 | 실제 neuronal state가 다른 이력을 구별하는가 |
| 과제 효용 | 그 구별이 정답 예측을 개선하는가 |
| 구현의 차별성 | 같은 계산을 수행하는 analog·recurrent·handcrafted 대조보다 유리한가 |

OLS는 계수를 적합하는 모델입니다. AA 943–957행 기준 **Stage 1**입니다. CAP lookup table의 다수결 적합도 같은 구별이 필요합니다.

**수정 방법**

문헌 점수표를 고정하고 Stage 0, Stage 1, 최종 검증을 별도 기록하십시오. 내부 선별 결과로 기존 문헌 점수를 소급 변경하지 않는 방식을 권고합니다. V2는 반드시 matched homogeneous neuronal model과 비교해야 합니다.

---

## P2 — 고치는 것이 좋음

### 13. Arrival-order diarization의 평가 지표가 가설을 검증하지 못한다

**근거** — 보고서 35·62·72·143행, 착용 노트 675–710행.

[Sortformer §3](https://arxiv.org/html/2409.06656v3)는 화자의 첫 등장 순으로 label을 정렬합니다. 그런데 일반적인 [DER 평가](https://github.com/pyannote/pyannote-metrics-paper/blob/master/paper.tex)는 예측 화자와 참조 화자의 최적 대응을 먼저 계산합니다.

따라서 화자 ID를 뒤바꿔도 DER가 유지될 수 있습니다. 또한 clustering 후 첫 등장 순 정렬에는 이미 순서 정보가 사용됩니다.

**수정 방법** — 고정 ID 기준 slot-F1 또는 identity error를 추가하고 표준 DER와 분리하십시오. A 전체를 E3로 평가한 판단도 재검토해야 합니다.

### 14. EBES의 수치가 순수 shuffle 효과처럼 읽힌다

**근거** — 보고서 40행, SNN 노트 101·113행.

[EBES §5.2.3, Table 5](https://arxiv.org/html/2410.03399v2)의 실제 결과입니다.

| Dataset | timestamp 제거 | timestamp 제거 + permutation |
|---|---:|---:|
| Pendulum | −59.43% | −63.87% |
| ElectricDevices | −0.00% | −16.00% |
| MIMIC-III | −0.27% | −1.25% |
| PhysioNet2012 | −0.00% | −0.22% |

Pendulum의 −63.87% 전체를 순서 제거 효과로 해석하면 안 됩니다. 원문은 Pendulum을 합성 데이터로 분류합니다.

**수정 방법** — 두 대조를 함께 제시하고 `유일한 선례`를 `이번 조사에서 확인한 직접적인 선례`로 수정하십시오.

### 15. DWC의 단순 주기 shortcut과 license가 과장됐다

**근거** — 보고서 52·111·247행, 착용 노트 281·583행.

[ExRAC Tables 1–2](https://arxiv.org/pdf/2312.17330#page=6)의 test MAE입니다.

| 방법 | MAE ↓ |
|---|---:|
| Mean | 14.80 |
| Frequency-based | 28.65 |
| RepNet | 10.82 |
| ExRAC | 7.47 |

단순 dominant frequency로 충분하다는 해석은 실제 결과와 반대입니다. RepNet이 exemplar를 사용하지 않는다는 사실과 단순 주기 계수의 성능도 구별해야 합니다.

[공식 repository](https://github.com/cvlab-stonybrook/ExRAC)에서 라이선스를 발견하지 못했다는 사실만으로 별도 배포 데이터에 라이선스가 존재하지 않는다고 확정할 수 없습니다.

**수정 방법** — `data license 확인 못 함`으로 변경하고, 주기 기반 회귀 결과도 포함하십시오.

### 16. 누수 위험과 입증된 누수를 혼용했다

**근거** — 보고서 52·243·245·258행.

- [Apnea-ECG 공식 설명](https://physionet.org/content/apnea-ecg/1.0.0/)에서 c05·c06은 같은 원기록이지만 둘 다 training set입니다. 인구통계 일치는 train/test 동일인 가능성의 근거입니다.
- [TSER 부록 p.15](https://arxiv.org/pdf/2305.01429#page=15)의 30초 구간 70/30 표집은 session 간 오염 위험이 있습니다. 실제 인접 창의 split 교차 수는 확인하지 못했습니다.
- [NSA 부록 p.12](https://arxiv.org/pdf/2505.22035#page=12)는 WISDM에서 200-step window, 100-step hop, subject 혼합을 명시합니다. OpenBMI에는 subject 혼합이 명시되며, 같은 방식의 overlapping window까지 확인되지는 않습니다.

**수정 방법** — `확인된 중복`, `분할상 누수 위험`, `동일인 추정`, `배포 조건 미확인`을 구별하십시오.

### 17. 일부 baseline을 memoryless 또는 순서 불필요 근거로 과해석했다

**근거** — 보고서 68·74·113행, 물리 노트 91·157행, SNN 노트 205–217행.

[Champneys Eq. 9, Table 3](https://arxiv.org/pdf/2405.10779v2#page=4)의 MLP FIR은 과거 입력창을 명시적으로 사용합니다. recurrent state가 없다는 의미에서는 비순환 방식이지만 현재값 전용 대조가 아닙니다.

[수문 multi-frequency 연구 Fig. 2·C1](https://hess.copernicus.org/articles/29/1749/2025/)도 먼 과거의 입력 해상도를 낮춘 실험입니다. 블록 간 시간 순서는 유지됩니다.

[ESA-ADB Supplementary §1.6](https://arxiv.org/pdf/2406.17826#page=50)의 첫 rare nominal event 오경보 허용은 운영상 수용 가능한 조건입니다. 해당 첫 사건을 정답 anomaly로 다시 표시했다는 의미로 사용하면 안 됩니다.

**수정 방법** — 각 대조가 제거한 정보와 여전히 유지한 정보를 명시하십시오.

---

## P3 — 기록 및 표현 정정

### 18. 87개는 독립적인 실제 benchmark 개수가 아니다

**근거** — 보고서 31·133–223행, SNN 노트 185행.

점수가 있는 노트 행은 생체 19, 환경 19, 물리 23, SNN 10, 착용 19로 총 90건입니다. 중복 3건을 합친 87행은 맞습니다.

다만 그 안에는 반합성 제안, 기존 실험 재평가, 여러 dataset을 묶은 행, 근사 점수 2건이 있습니다.

TS-Haystack식 suite의 세부 합은 66입니다. 원래 노트의 65는 산술 오류입니다. A 25점이므로 숫자만 적용하면 C-a 특화 기준을 충족합니다. Diagnostic only라는 상태는 이와 별개입니다.

**수정 방법** — `87개 공개 실제 과제` 대신 `중복을 통합한 87개 평가 행`으로 적고, 해당 suite는 미구현 제안으로 별도 분류하십시오.

### 19. 이미 원문으로 해결 가능한 미확인 항목이 있다

**근거** — 보고서 269–281행.

| 항목 | 이번 감사에서 확인한 내용 |
|---|---|
| CAMELS-GB license | [공식 EIDC](https://catalogue.ceh.ac.uk/documents/8344e4f3-d2ea-44f5-8afa-86d2987543a9)의 Open Government Licence v3 |
| DCASE 52.14% | [2024 baseline Table II](https://arxiv.org/pdf/2403.18638#page=4)의 validation F1 52.14±0.20% |
| AMI license | [공식 CC BY 4.0](https://groups.inf.ed.ac.uk/ami/corpus/license.shtml) |
| LTST 심박수 관련 annotation | [PhysioNet 공식 README](https://www.physionet.org/content/ltstdb/1.0.0/trends/00README)에서 Is와 RR 구별 |
| OhioT1DM 신청 경로 | [공식 dataset 안내](https://webpages.charlotte.edu/rbunescu/data/ohiot1dm/OhioT1DM-dataset.html)에서 확인 |
| PMSM 69 profiles | Kirchgässner 박사학위논문에서 직접 확인 |

---

# 2. 원문으로 확인한 항목과 결과

요청하신 분야별 상위 2개 이상을 포함했습니다. 점수는 조사 노트의 값이며, 논문 자체가 부여한 점수는 아닙니다.

| 분야·후보 | 점수 | 원문 대조 결과 | 감사 판정 |
|---|---:|---|---|
| 생체 **CAP Sleep** | 61 | [PhysioNet](https://physionet.org/content/capslpdb/1.0.0/) 108 PSG, ODC-By 1.0. [CAP.m](https://physionet.org/content/capslpdb/1.0.0/CAP.m) `<60초` gap 2개 연속 확인. [Mendonça Table 3](https://www.mdpi.com/1099-4300/21/12/1203) 19명 LOSO, CAP-cycle accuracy 76.3%, AUC .778 | 공식 규칙과 발표 수치 일치. T2 점수와 자체 집계는 별도 |
| 생체 **SzCORE** | 56 | [LookAroundNet Tables 1·6](https://arxiv.org/html/2601.06016v1) TUSZ 64.4→69.5, Siena 54.5→59.4, SeizeIT1 16.6→24.5. TUSZ 579/53/43과 비공개 Kvikna 혼합 | 수치 일치. 공개 단독 causal E3는 불충족 |
| 환경 **CAMELS-US** | 63/62 | [UCAR](https://data.ucar.edu/dataset/camels-catchment-attributes-and-meteorology-for-large-sample-studies) CC BY 4.0. [Kratzert Tables 2–3](https://hess.copernicus.org/articles/23/5089/2019/hess-23-5089-2019.pdf#page=9) 531개 유역, 270일, static 27개, single MSE-trained LSTM median NSE .60→.73 | 수치 일치. climate index 기간 중첩 확인 |
| 환경 **CAMELS-GB** | 59 | [Lees 2021 §2–3](https://hess.copernicus.org/articles/25/5517/2021/) 669개 훈련 대상, 국가 비교 518개, 365일·static 21개. train 1988–97, validation 1975–80, test 1998–2008. ensemble NSE .88/.86 | 일치. license 미확인은 해소 가능 |
| 물리 **PMSM** | 60 | [TNN Table III](https://arxiv.org/pdf/2103.16323#page=7) 52 kW, 185 h, 2 Hz, OLS 4.47, TNN 2.87. [2020 Table III](https://arxiv.org/pdf/2001.06246#page=6) OLS 3.10, RNN 3.26, MLP 3.20, CNN 1.52. [학위논문 Fig. 6.12](https://digital.ub.uni-paderborn.de/hs/download/pdf/7664038#page=93) 단일·다중 span 비교 존재 | 핵심 문헌 공백 반박. Kaggle API 버전·라이선스 원문 재확인은 못 함 |
| 물리 **Cascaded Tanks** | 57 | [원 제안 §3–4](https://cris.vub.be/ws/portalfiles/portal/24190624/CascadedTanks_Maarten.pdf#page=3) 4초 간격, estimation/test 각각 1,024개. [TU/e](https://research.tue.nl/p/en/datasets/cascaded-tanks-benchmark-combining-soft-and-hard-nonlinearities) CC BY-SA 4.0. [Table 3](https://arxiv.org/pdf/2405.10779v2#page=4) FIR/GRU 1.43/.396 V | 수치 일치. Diagnostic only 적절 |
| SNN **TS-Haystack식 suite** | 65→66 | [v2 Table 2](https://arxiv.org/html/2602.14200v2) 평균 retrieval 29.6→23.2%, XGBoost AUC .499/.490. [v6 §3, Tables 6–9](https://arxiv.org/html/2602.14200v6) 4영역 및 자연 구간 포함 | 구판 수치 일치. 최신판과 제안 suite를 구별해야 함 |
| SNN **CAMELS-US** | 62 | [Wang & Karimi §3.1, Table 3](https://hess.copernicus.org/articles/26/2387/2022/) 10개 중 9개가 180–365일에서 최적, 유역 4 NSE .56→.81 | 일치. Daymet 10개 유역 결과라 531개 Maurer protocol에는 E2 |
| SNN **ESA-ADB** | 54 | [원논문 Table 2, pp. 15–16, §5](https://arxiv.org/pdf/2406.17826) Mission1 채널 41–46, chronological 분할, train 84개월, Telemanom-ESA-Pruned F0.5 .786. data CC BY 3.0 IGO, code MIT | 수치 일치. commanded/non-commanded 파생 과제는 미검증 |
| SNN **Capture-24** | 51/43 | [원논문 Table 5](https://arxiv.org/html/2402.19229v1) 151명, P001–100 개발·P101–151 평가, CC BY 4.0. intensity CNN .716→CNN+HMM .800 | 일치. 순서 고유 효과로 확대 금지 |
| 착용 **DCASE** | 59 | [공식 2024](https://dcase.community/challenge2024/task-few-shot-bioacoustic-event-detection) train 174개·21시간·47 classes·14,229 events, val 43개, eval 66개. eval 41.6/14.9/64.1. [2022 Table 2](https://arxiv.org/pdf/2305.13210#page=22) 60.22/74.4와 5.3/28.45 | 수치 일치. 재-cue 가능 표본 수 미확인 |
| 착용 **Arrival-order diarization** | 58 | [Sortformer](https://arxiv.org/html/2409.06656v3) 첫 등장 순 학습 확인. [LS-EEND Tables II·VII](https://arxiv.org/pdf/2410.06670) AMI IHM 136/18/16, test 평균 33.98분, online DER 20.76%, oracle SAD 16.66% | 수치와 공개성 확인. DER의 가설 적합성 부족 |
| 착용 **Personal VAD** | 51 | [Table 4](https://arxiv.org/pdf/1908.04284#page=9) SC tss AP .9435, ET .9362/.9432 | 수치 일치. ET 해석 오류 |
| 생체 **Apnea-ECG** | 47 | [Ryu Table 1](https://www.mdpi.com/2075-4418/16/18/2939) 69기록 31그룹, centred 1→5분 F1 71.48→80.77 | 수치 일치. 동일인 누수 확정은 불가 |

추가로 DCASE의 [DEV](https://explore.openaire.eu/search/result?pid=10.5281/zenodo.10829604)와 [2023·2024 공통 EVAL](https://explore.openaire.eu/search/dataset?pid=10.5281/zenodo.7879691)은 DOI를 수록한 OpenAIRE 메타데이터에서 CC BY 4.0을 확인했습니다. Zenodo 상세 페이지 자체는 이번 감사 환경에서 직접 확인하지 못했습니다.

### 환경 분야의 추가 수치 검증

- [Gauch Table 1B](https://arxiv.org/pdf/1911.07249#page=5)의 +.007/+.005/+.001은 일치합니다.
- [Nearing 2022 §3](https://hess.copernicus.org/articles/26/5493/2022/)의 autoregressive NSE .796→.879도 일치합니다.
- [Lees 2022 본문 및 Appendix A](https://hess.copernicus.org/articles/26/3079/2022/)의 토양 수분 probe는 CAMELS-GB 결과입니다. 본문 중앙 상관 .85/.90/.89/.77과 Appendix의 shift 실험 전 상관 .88/.90/.90/.84가 다릅니다. shift 후 .39/.26/.63/.50은 Appendix의 비교값과 함께 인용해야 합니다.

---

# 3. 점수표와 최종 결론의 타당성

## 3.1 원점수의 산술 결론

| 후보 | A | B | C | D | 합계 | 기준 충족 여부 |
|---|---:|---:|---:|---:|---:|---|
| CAMELS-US | 16 | 12 | 8 | 27 | 63 | 미달 |
| CAP T1/T2 통합 | 21 | 10 | 10 | 20 | 61 | 미달 |
| PMSM | 17 | 14 | 5 | 24 | 60 | 미달 |
| DCASE | 11 | 7 | 16 | 25 | 59 | 총점 미달 |
| Arrival-order diarization | 22 | 8 | 11 | 17 | 58 | 미달 |
| TS-Haystack식 제안 | 25 | 9 | 15 | 17 | 66 | C-a 숫자 기준 충족, Diagnostic only |

보고서의 87행과 5개 노트의 점수를 대조한 결과, **실제 과제에 한정한 통과 후보 0개라는 산술 결과는 유지됩니다.**

그러나 다음 두 가지를 명확히 구별해야 합니다.

- 기존 조사에서 채점한 후보가 기준을 통과하지 못했다.
- 학계의 공개 과제 중 충분한 후보가 존재하지 않는다.

현재 자료가 지지하는 것은 첫 번째입니다.

## 3.2 채점 기준 자체가 만드는 제약

AA rubric에서 B1과 B2가 모두 E2라면 B축 최대치는 다음과 같습니다.

\[
12\times0.75+8\times0.75=15
\]

C-b 특화 기준은 16입니다. 따라서 한 항목 이상에서 E3가 필요합니다.

같은 문제가 A와 C에도 있습니다.

| 축 | 모든 항목이 E2일 때 최대 | 특화 기준 |
|---|---:|---:|
| A | 22.5 | 23 |
| B | 15 | 16 |
| C | 15 | 16 |

**세 축 모두 기존 직접 실험 또는 공식 정답 규칙의 수준 높은 근거가 없으면 특화 후보가 되기 어렵도록 설계됐습니다.**

이 설계는 확인 실험의 보수적인 선정에는 타당합니다. 반면 아직 연구되지 않은 새로운 과제를 발견하는 목적에서는 불리하게 작용합니다.

기존 rubric을 사후 완화하는 방법은 권하지 않습니다. 대신 다음 두 결과를 함께 관리하는 편이 타당합니다.

1. **확인 실험 적격성** — 기존 AA rubric 유지.
2. **탐색 연구 우선순위** — 가설의 식별 가능성, 반례 구성 가능성, 저비용 반증 가능성을 별도로 기록.

---

# 4. 전수성의 한계와 빠진 중요 후보

이미 조사한 87행 외에 적어도 다음 자원은 후속 조사에 포함해야 합니다.

| 누락 자원 | 관련 기여 | 중요한 이유 | 한계 |
|---|---|---|---|
| [TS-Haystack v6 Sleep·LTAF](https://arxiv.org/html/2602.14200v6) | C-a, C-c | 자연 PSG·ECG에서 Ordering, State Query, Antecedent 제공 | QA와 neuronal query 개입은 다른 과제 |
| [REAL-T](https://huggingface.co/datasets/REAL-TSE/REAL-T) | C-c | 실제 대화와 enrollment, 화자별 시간 annotation | 평가 전용, dominant-speaker shortcut |
| [TS-SUPERB PVAD](https://arxiv.org/pdf/2505.06660) | C-c | 대상 화자의 frame별 활동을 평가하는 공개 benchmark와 [코드](https://github.com/BUTSpeechFIT/TS_SUPERB) | Noisy SparseLibri2Mix 기반 합성 mixture |
| [KU Leuven EEG-AAD](https://zenodo.org/records/4518754) | C-c | 동일 이야기의 attended·unattended 조건 비교 | EEG 자체가 달라지므로 K/V 고정 개입은 별도 필요 |
| [MS-AASD](https://zenodo.org/records/17149387) | C-c | 공간 단서 없는 혼합 음성에서 자발적 attention switching | 버튼·운동 단서 통제 필요 |
| [EPHNOGRAM의 heterogeneous LSNN 실험](https://pmc.ncbi.nlm.nih.gov/articles/PMC13502350/) | C-b | 실제 ECG·PCG에서 homogeneous 및 heterogeneous time constants 비교 | adaptation dynamics, 무작위 clip 분할 |
| [Urban-TSD-Strong+ 및 AudioSet-Strong 외부 평가](https://arxiv.org/html/2603.17025v1) | C-c | 같은 mixture에 대한 여러 reference와 target 부재 조건 | 합성 훈련 자료 및 별도 reference 입력 |

특히 **target speaker processing, targeted sound detection, auditory attention decoding**은 C-c의 핵심 질문과 직접 관련되는 과제 계열입니다. 착용·환경·생체라는 기존 분야 구분만으로는 이 문헌이 빠지기 쉽습니다.

후속 탐색은 분야 구분에 계산 요구별 분류를 추가하는 방식이 좋겠습니다.

---

# 5. 기여별 최종 권고

아래 후보는 확인 실험 통과를 선언한 후보가 아닙니다. 현재 근거에서 가장 먼저 반증해 볼 가치가 있는 후보입니다.

## C-a — Token-wise neuronal state update

**1순위 — CAMELS-US daily streamflow simulation**

보고서의 축적 후보 선택에 동의합니다. CAP T2는 별도 순서 진단으로 유지합니다.

CAMELS를 우선하는 이유는 관측 유량을 입력하지 않고도 물리적 저장 상태가 현재 정답에 영향을 미치며, 유역 단위의 불확실성 분석이 가능하기 때문입니다. 다만 이 과제가 정확한 순서까지 요구한다는 근거는 부족합니다.

| 단계 | 권고 진단 |
|---|---|
| Stage 0 | 같은 유역·계절·최근 7일 forcing을 맞추고 31–180일 선행 이력에 따른 유량 차이 확인 |
| Stage 1 | 최근값, DOY+static, 단일·다중 EWMA, pooling, GRU, position-aware Transformer 비교 |
| V1 | F와 calibrated M·P·D·shuffle retraining 비교. bias와 입력 조건 동일 |
| 통계 | 유역별 paired error 차이와 불확실성. 공간 상관에 대한 지역별 sensitivity analysis |
| 반증 | 강한 위치·축적 대조 대비 사전 정의한 추가 이득이 없거나, 이력 효과가 특정 계절·유역에만 제한됨 |

Shuffle에서는 현재 시점과 local suffix를 유지하고 이전 블록만 교란하는 조건이 필요합니다. 물리적으로 불가능해진 순열은 predictive information ablation으로 한정해 해석합니다.

CAP에서는 T2의 두 gap 자체를 교환하는 것과 이전 세 gap 중 앞의 두 개를 교환하는 것을 구별해야 합니다. 전자는 AND 규칙 때문에 정답이 유지됩니다.

**실패 시 문장**

> Neuronal states retained information about preceding observations, but their incremental predictive value over position-aware and aggregation-based controls was not established.

이력 보존까지 관측되지 않았다면 문장 앞부분도 삭제해야 합니다.

## C-b — Multi-timescale population LIF

**1순위 — Paderborn PMSM, 4-component temperature estimation**

보고서의 1순위를 유지합니다. 새로 확인된 학위논문 때문에 이 선택의 학술적 근거는 오히려 강화됐습니다.

| 단계 | 권고 진단 |
|---|---|
| Stage 0 | 유사한 현재 운전 조건에서 과거 부하에 따른 부품 온도 차이 확인 |
| Stage 1 | Current-only, 1·2·3·4-span EWMA OLS/Ridge, EWMS 추가, 부품별 최적 단일 span 비교 |
| V2 | 동일한 branch 수·용량을 갖는 homogeneous τ=4/8/16/32, validation-selected single τ, heterogeneous τ 비교 |
| 추가 대조 | 같은 exponential kernel을 사용하는 analog EMA-query |
| 평가 | profile 단위 독립 비교. cold-start와 알려진 초기 온도 설정 분리 |
| 반증 | heterogeneous model이 matched homogeneous model과 최적 단일 decay보다 일관된 이점을 보이지 못함 |

50초 stride는 물리적 근거가 있는 시작점입니다. 다만 기존 span과 discrete Euler τ가 수학적으로 완전히 일치하는 것은 아닙니다. 사전에 하나를 정하고 결과에 맞춘 재조정을 금지해야 합니다.

**실패 시 문장**

> Multiple neuronal decay timescales were implemented at a fixed patch resolution, but their predictive advantage over matched homogeneous dynamics was not established.

## C-c — Membrane-guided spiking attention

**1순위 — TS-SUPERB PVAD 기반 paired enrollment 진단**

이 부분은 보고서와 다르게 권고합니다.

DCASE는 실제 생체음향 자료라는 장점이 있지만 자연 재-cue 가능 표본 수를 아직 모릅니다. C-c의 첫 번째 반증에는 정답이 cue 변경에 따라 어떻게 바뀌는지 통제할 수 있는 과제가 더 적합합니다.

[TS-SUPERB Table I 및 §III-E](https://arxiv.org/pdf/2505.06660)는 Noisy SparseLibri2Mix에서 train/validation/test 70.1/6.1/5.8시간과 PVAD 평가를 제공합니다. 공식 recipe를 바탕으로 동일 mixture에서 target speaker만 바꾸는 진단을 별도 정의할 수 있습니다.

이 파생 과제는 **Diagnostic only**로 등록하고, 실제 신호 외부 검증 후보는 REAL-T로 지정하는 편을 권합니다. DCASE는 독립적인 생체음향 후보로 남겨 두십시오.

| 단계 | 권고 진단 |
|---|---|
| Stage 0 | 같은 mixture에 대해 두 화자의 서로 다른 정답이 모두 구성 가능한지 확인 |
| Shortcut | cue-free dominant-speaker, speaker cosine, prototype, framewise enrollment concatenation |
| 기전 개입 | 현재 patch·위치·K/V·normalization 고정, recurrent 경로의 과거 cue만 교체 |
| 측정 | query norm 보정 후 key ranking reversal, attention output 방향, 정답 margin 변화 |
| V3 | F 대 L·U·matched analog EMA-query·동일 용량 recurrent query |
| 지표 | target-speaker AP, paired cue-switch 정확도, 화자·녹음 단위 불확실성 |
| 반증 | cue에 따른 상대적 key 선택이 변하지 않거나 late fusion·analog query 대비 효과가 없음 |

특히 K/V를 고정하지 않고 원래 입력의 cue를 교체하면 attention이 cue token을 다시 직접 읽을 수 있습니다. 그러면 neuronal query 경로의 독립적 기여를 식별하지 못합니다.

**실패 시 문장**

> The pre-reset membrane provided a direct interface to attention queries. Its advantage over alternative conditioning mechanisms remained unestablished.

---

# 6. Benchmark 공백을 새로운 연구 기여로 삼을 수 있는가?

## 6.1 현재의 공백 문장은 지나치게 넓다

보고서의 다음 주장은 유지하기 어렵습니다.

> 실제 신호에서 history-conditioned selection이나 multi-timescale integration을 따로 시험하는 공개 benchmark도 없다.

TS-Haystack v6, REAL-T, TS-SUPERB, EPHNOGRAM의 존재와 충돌합니다.

[2026년 time-series memory survey §§10–11](https://arxiv.org/pdf/2609.06006#page=42)가 지적한 것은 memory 평가에서 저장·접근·예측을 구분하는 통제와 표준화의 부족입니다. 모든 개별 과제가 존재하지 않는다는 증명으로 확대하면 안 됩니다.

**현재 권고하는 공백 문장**은 다음과 같습니다.

> 기존 공개 benchmark는 실제 연속 신호에서 이력 검색, 조건부 정보 선택 또는 여러 시간척도의 처리를 각각 평가해 왔다. 이번 조사에서는 동일한 현재 관측과 위치를 유지한 이력 개입, 단일·다중 decay 대조, 위치·집계·smoothing shortcut 통제, query 경로의 독립적 개입을 하나의 평가 protocol에 결합한 자원을 확인하지 못했다.

이 문장은 여전히 조사 범위에 한정됩니다.

## 6.2 학술적으로 설득력 있는 기여의 형태

새로운 dataset을 만드는 것만으로는 novelty가 충분하지 않습니다. TS-Haystack이 이미 상당 부분을 구현했습니다.

제가 권하는 중심 기여는 **동일한 연속 신호에서 다음 질문들을 분리하여 식별하는 평가 protocol**입니다.

| 검증 질문 | 핵심 대조 |
|---|---|
| 과거 정보가 실제로 필요한가? | local-only, 동일 현재 관측 matched pair |
| 과거의 순서가 필요한가? | 동일 총량·동일 사건 집합·다른 순서 |
| 여러 시간척도가 필요한가? | validation-selected single decay, heterogeneous decay |
| 기억이 어떤 정보의 선택에 사용되는가? | K/V 고정, norm-controlled query intervention |
| spiking dynamics가 추가 가치를 주는가? | matched analog EMA·GRU·late fusion |

SNN 학계에는 neuronal state가 어떤 계산에 기여하는지 판별할 수 있는 실험을 제공합니다. 시계열 학계에는 긴 문맥의 이득을 위치, smoothing, 축적, 선택적 정보 접근으로 분해하는 방법을 제공합니다.

이 두 가지가 실현된다면 결과의 부호와 무관하게 학술적 가치가 있습니다. 단, 공개 코드·평가 splits·강한 대조군·재현 가능한 결과가 갖춰져야 합니다.

## 6.3 AA §4g와 양립하는 운영 방식

AA 1316–1379행을 그대로 적용해야 합니다.

1. E18의 실패와 기존 등록 문장을 보존합니다.
2. 기존 87행 평가표와 이번 감사 교정 내용을 별도 버전으로 고정합니다.
3. C-a·C-b·C-c primary 후보를 각 하나씩 지정하고 외부 검증 후보도 미리 정합니다.
4. 과제 구성 규칙과 lag 범위를 신호의 물리·annotation 근거로 결정합니다.
5. 선정에는 train/validation만 사용하고 test는 최종 판단 전까지 열지 않습니다.
6. 신규 모델 성능을 후보 점수에 반영하지 않습니다.
7. 선별 실패 후의 후보 교체는 별도 exploratory study로 기록합니다.
8. seed와 독립 표본 단위, primary comparison, 다중 비교 처리, 실패 문장을 사전 고정합니다.

특히 CAP에서는 이미 전체 annotation을 조사했습니다. 기존 108개 기록에서 얻은 결과를 완전히 미노출된 확인 근거로 취급하면 안 됩니다. 새로운 확인 실험에서 어느 정보를 이미 사용했는지 명시해야 합니다.

---

# 7. 사용자 요청 2번에 대한 최종 감사 의견

AA의 중심 방향은 적절합니다. 다만 세 가지 구조적 요소 각각을 독립적인 최초 발명처럼 주장하기는 어렵습니다.

| 기여 | novelty 감사 판정 | 방어 가능한 중심 |
|---|---|---|
| C-a | 단독으로는 약함 | chronological patch progression에 neuronal state를 정렬하고 반복 spiking simulation과 구별하는 설계 |
| C-b | 단독으로는 약함 | 고정 patch 해상도에서 이질적인 neuronal integration horizon을 구성하고 그 필요성을 검증 |
| C-c | **가장 강함** | 별도 recurrent pathway의 pre-reset membrane을 직접 query로 사용하고 spike K/V와 결합하는 구체적 계산 경로 |
| 평가 protocol | 잠재적으로 강함 | 이력 보존·시간척도 다양성·선택적 접근을 개별적으로 반증할 수 있는 실험 |

[ Mega §3](https://arxiv.org/pdf/2209.10655#page=6)는 multi-dimensional damped EMA로 query와 key를 구성합니다. [SEDformer §4.3.1](https://arxiv.org/html/2602.02230v2)은 membrane-based linear attention을 제안했습니다. 따라서 history-conditioned query 또는 membrane attention 일반의 최초성을 주장하면 방어가 어렵습니다.

제가 권하는 논문의 중심 문장은 다음과 같습니다.

> **We investigate how neuronal history can directly shape what a spiking Transformer attends to at each successive time-series patch.**

이 주장을 구체화할 세 기여는 다음과 같습니다.

1. **Token-wise neuronal state update**  
   Chronological patch의 진행을 따라 neuronal state를 갱신하는 경로를 구성하고, 과거 관측이 이후 patch의 표현에 미치는 영향을 측정한다.

2. **Multi-timescale population LIF**  
   동일한 patch resolution에서 서로 다른 decay dynamics를 적용하고, 동일 용량의 homogeneous dynamics와 비교해 시간척도 다양성의 역할을 검증한다.

3. **Membrane-guided spiking attention**  
   Recurrent pathway의 pre-reset membrane을 attention query에 직접 연결하고, spike-based key/value를 고정한 개입으로 이력이 상대적 정보 선택에 미치는 영향을 검증한다.

C-b와 C-c의 마지막 동사는 후속 실험을 완료한 뒤 그 결과에 맞춰야 합니다. 현재 구조가 존재한다는 사실만으로 예측 우위까지 주장할 수는 없습니다.

---

# 8. 확인하지 못한 것

다음 항목은 **확인 못 함**으로 남깁니다.

- CAP 108개 annotation의 51,822개 A-phase, 7,649개 order-critical 사례, 5,828개 matched pair와 0.966의 독립 재산출. 스크립트 로직은 검토했습니다.
- Apnea-ECG의 32개 인구통계 조합과 23/35 중첩의 독립 재집계 및 실제 participant identity.
- CTU-UHB의 pH < 7.05 양성 40건 독립 재집계.
- PMSM Kaggle v3 API 원문과 배포 파일의 정확한 버전. CC BY-SA 4.0은 검색 색인과 기존 노트에서 확인했습니다.
- TNN Table III의 정확한 generalization profile ID, 81개 OLS feature의 완전한 구성과 모든 발표 방법의 초기조건.
- CAMELS 현행 배포본과 저자 수정 Maurer forcing의 파일 단위 동일성.
- DCASE 파일별 적격 re-cue 쌍 수, 실제 annotation 완전성, 파생 과제의 독립 split.
- DWC 배포 archive 내부의 전체 annotation 및 별도 data license.
- REAL-T의 동일 mixture·서로 다른 target speaker 적격 쌍 수.
- TS-Haystack 각 파생 데이터의 개별 라이선스 및 실제 다운로드 가능 상태.
- 각 제안 실험의 공유 GPU 환경 실행시간, 메모리 사용량.
- 전체 87행에 대한 모든 세부 근거 수준의 독립 재채점.
- 검색하지 못한 학술 DB와 유료 원문까지 포함한 분야 전체의 최초성.

---

**최종 결론**

이번 보고서는 폐기할 필요가 없습니다. 기존 점수표를 보존하고 **PMSM 학위논문, TS-Haystack v6, target speaker processing, 실제 신호 SNN 시간척도 실험을 중심으로 재조사한 뒤 수정본을 사용하는 것**을 권고합니다.

가장 매력적이고 방어 가능한 연구 질문은 다음이라고 판단합니다.

> **동일한 현재 관측에 대해, 과거로부터 형성된 neuronal state가 attention의 상대적 정보 선택을 바꾸는가? 그리고 그 변화가 위치 정보, 고정 시간척도 필터, 일반적인 recurrent conditioning을 넘어 실제 예측에 기여하는가?**

이 질문은 AA의 Introduction 흐름을 유지하고, 기존 E18 실패를 보존하면서 SNN과 시계열 양쪽에 검증 가능한 학술적 기여를 제시할 수 있습니다.