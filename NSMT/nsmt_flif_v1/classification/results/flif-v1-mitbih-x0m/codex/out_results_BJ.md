# 판정 — 수정 후 사용

**결과 숫자, 등록 판정, 사전 예상 채점 22/26은 모두 맞다.** 두 bias 설정에서 주 판정 `shown`을 유지해도 된다. fix1도 등록한 bug fix 범위를 지켰다.

수정할 핵심은 세 가지다. SpikeWeave에 대한 추론 범위, margin 가산성 잔차의 해석, 그리고 보고 전용 A = 1.0에서 G4 방향이 달라진다는 사실이다. 검사 code에도 일부 누락이 있으나, 이번 결과를 독립적으로 다시 검사한 범위에서는 판정을 바꿀 오류가 발견되지 않았다. 재실행을 요구할 근거는 없다.

아래에서 등록문은 `prereg_entry_qa24.md`, 정정문은 `fix1_entry_qa24.md`, X는 `code/qint_eval_x0m.py`, Q는 `code/qint_eval.py`를 뜻한다.

---

# P1 — 결과 기록 전 필수 수정

## P1-1. SpikeWeave에서 잃는 정보라는 주장은 실험 범위를 넘는다

**근거** `prompt_results_BJ.md:43`, 등록문 25–30, 274–294행, `../BH/prereg_entry_qa29.md:33–40,283–290`.

이번 실험이 확립한 것은 다음이다.

- 같은 beat·뒤 patch 위치·마지막 Neocortex 층 channel에서 soma spike가 그대로여도 graded 값은 달라질 수 있다.
- 그 graded 변화를 F의 query에 제한적으로 주입하면 attention score와 일부 예측이 바뀐다.
- 이 효과는 I 안 norm을 맞춘 뒤에도 관찰된다.

해당 channel의 **같은 step binary event 자체**에는 그 graded 차이가 나타나지 않는다는 설명은 맞다.

그러나 SpikeWeave나 별도로 학습한 spike-projected model이 해당 정보를 잃는다는 결론은 성립하지 않는다. 다른 channel, 다른 시점의 spike, projection, 학습된 표현으로 비슷한 정보를 전달할 가능성이 남아 있다. 특히 I에서도 이전 시점과 이전 층의 spike는 달라졌을 수 있다.

**권고 문장**

> 마지막 Neocortex 층의 해당 위치·channel에서 같은 binary somatic event로는 구별되지 않는 graded 변화에 F의 attention과 예측이 민감함을 확인했다. 이는 학습된 F에서 graded readout을 통한 접근 경로가 작동한다는 근거다.

SpikeWeave와의 차이는 architecture 설명으로 남겨라. 정보 손실이나 성능 손실의 실증으로 확대하지 마라.

## P1-2. 가산성 잔차를 attention LIF 자체의 강한 비가산성으로 귀속하지 마라

**근거** `prompt_results_BJ.md:31`, 등록문 130, 223행, X 526–530, 829–835, 848–868행, fix1 tag의 `causal_eval.py:233–236`.

N에서 다시 계산한 결과다.

| 지표 | bias 끔 | bias 켬 |
|---|---:|---:|
| RMS(Δmargin_full) | 0.435–0.476 | 0.412–0.484 |
| RMS(잔차) | 0.303–0.351 | 0.343–0.418 |
| 잔차 비 | **0.697–0.796** | **0.834–0.880** |

분모가 거의 0이어서 비가 커진 현상도 아니다. **측정한 margin 변화가 상당히 비가산적**이라는 설명은 타당하다.

다만 잔차에는 다음이 함께 들어간다.

1. attention LIF의 threshold와 이후 network의 비선형 계산.
2. correct-class margin을 계산할 때 가장 높은 경쟁 class가 바뀌는 효과.
3. full query forward와 분해한 Z의 개별 float32 주입 사이의 수치 차이.

특히 margin은 \(z_y-\max_{j\ne y}z_j\)다. 개별 logit 변화가 가산적이어도 경쟁 class가 바뀌면 margin에는 잔차가 생길 수 있다.

N의 Z 분해 최대 오차는 \(1.433\times10^{-5}\) 이하였다. 입력 단계의 오차가 작다는 근거는 있지만, threshold를 거친 뒤의 영향까지 이 값으로 제한할 수는 없다.

**권고 문장**

> relative와 common 성분을 각각 주입했을 때의 correct-class margin 변화 합은 전체 변화와 크게 달랐다. 이 잔차는 attention LIF 이후의 계산, 경쟁 class 선택을 포함한 margin 정의, float32 주입 차이를 함께 반영한다. 각 원인의 크기는 분리하지 않았다.

등록 예상 `< 0.5`는 두 설정 모두 0/5 충족이다. 이 실패는 그대로 앞에 둬야 한다.

## P1-3. A = 1.0에서의 반대 방향을 결과 기록에 포함하라

**근거** 등록문 226, 293행, `results/readings.json:10280–11076,21241` 이하의 `bump1_report`. npz의 beat별 margin에서도 확인했다.

초안에서 빠진 가장 중요한 결과다.

| 진폭 | bias | R paired margin 평균 | 양수 seed | N paired margin 평균 | 양수 seed |
|---|---|---:|---:|---:|---:|
| 0.3 | 끔 | +0.000816 | 4/5 | +0.002624 | 4/5 |
| 0.3 | 켬 | +0.003510 | 3/5 | +0.004317 | 3/5 |
| 1.0 | 끔 | **−0.029958** | 1/5 | **−0.033848** | 0/5 |
| 1.0 | 켬 | **−0.009911** | 1/5 | **−0.008673** | 1/5 |

A = 1.0은 보고 전용이므로 새 `lower` 판정을 붙여서는 안 된다. 그러나 G4가 개입 강도에 걸쳐 일관된다는 인상을 주지 않도록 이 결과를 함께 공개해야 한다.

진폭이 바뀌면 random draw도 바뀌며 I/J 구성도 달라진다. 따라서 진폭 자체의 인과 효과를 분리한 결과로도 읽을 수 없다.

---

# P2 — 판정 신뢰성과 해석 보완

## P2-1. bias 끔 G4의 등록 판정은 맞지만, 방향의 안정성은 약하다

**근거** 등록문 198, 202행, `log/summary.out:22–43,64–85,127–148,169–190`.

독립 재계산한 G4 seed 값이다.

| seed | 끔 R | 끔 N | 켬 R | 켬 N |
|---|---:|---:|---:|---:|
| 42 | −0.006608 | −0.005753 | −0.000491 | +0.004293 |
| 7 | +0.002197 | **+0.000016** | +0.000450 | −0.004708 |
| 2026 | +0.000493 | +0.004322 | −0.003210 | −0.002673 |
| 123 | +0.007572 | +0.008755 | +0.005399 | +0.005063 |
| 1024 | +0.000426 | +0.005782 | +0.015404 | +0.019609 |

초안의 seed 42 표현은 정확하다. 여기에 **N seed 7의 차이가 +0.000015598**이라는 사실도 기록할 것을 권한다. 부호 기준에는 정확히 통과하지만 양의 차이가 매우 작다. 반올림 전 값으로 판정해야 한다.

원래 모델 대비 변화도 함께 적어야 한다.

| bias 끔 | 조건 평균 Δmargin | 기준 평균 Δmargin |
|---|---:|---:|
| R / rIR | −0.011206 | −0.012022 |
| N / rI | −0.006041 | −0.008665 |

따라서 `higher than the reference`는 맞다. 원래 모델의 margin을 개선했다는 해석은 틀린다.

bias 켬에서는 두 평균이 양수여도 3/5이므로 `mixed`를 유지한다. 특히 seed 1024가 평균에 크게 영향을 준다.

## P2-2. G2r의 sufficiency는 개별 주입에 한정해야 한다

**근거** 등록문 196, 217, 267, 281–283, 294행, X 829–835, 1375–1388행.

N decomposition의 flip 동시 발생 수를 다음과 같이 확인했다.

| beat × source 횟수, seed 5개 합 | bias 끔 | bias 켬 |
|---|---:|---:|
| full | 276 | 197 |
| rel | 231 | 182 |
| com | 179 | 143 |
| full∩rel | 180 | 112 |
| full∩com | 128 | 86 |
| rel∩com | 107 | 77 |
| full∩rel∩com | 95 | 57 |
| full only | 63 | 56 |
| rel only | 39 | 50 |
| com only | 39 | 37 |

등록 문장인 다음 표현은 사용 가능하다.

> The relative-score component of these changes was sufficient to alter some predictions.

다만 `N_rel`을 attention LIF 입력에 단독으로 주입한 조건이라는 설명을 붙여라.

- `N_com`도 각 seed에서 예측을 바꾼다. 끔 23–52회, 켬 15–41회다.
- `full only`와 `rel only`가 양쪽 설정에 모두 존재한다.
- 교집합에서도 최종 class가 동일한지는 저장 자료로 알 수 없다.

따라서 sufficiency를 full effect의 설명, 필요성, 매개율, relative 우위로 확장할 수 없다.

## P2-3. §5의 fail-closed 검증에 실제 누락이 있다

**근거** 등록문 140, 163행, X 1013–1049, 1103–1135, 1236–1249행, Q 693–707행.

fix1의 실제 검사 함수를 메모리에서 실행하고, 원본을 복사한 뒤 일부 값에만 오류를 넣어 검사했다. 파일은 수정하지 않았다.

| 메모리에서 만든 오류 | 검사 결과 |
|---|---|
| F0 seed 42의 주 진폭 N_rel 원천 7개에서 `dz > 0`을 유지하고 `dz_rel`만 0으로 변경 | 통과, G2r가 5/5에서 4/5로 변경 |
| 같은 seed의 원천 1에서 natural 변경 행 108,976개를 유지하고 `natchg_beats`를 1로 변경 | 통과 |
| `dmargin_se`를 상대적으로 \(5\times10^{-5}\) 증가 | 통과 |
| 원천 1의 `S=[0,1]`을 `[False,True]`로 변경 | 통과 |

첫 사례가 가장 중요하다. `dz_rel`은 모든 조건에서 같은 base logit spread로 `dz`를 나눈 값이다. 이 파생 관계는 현재 검사하지 않는다. npz에도 해당 logits가 없어 `dz_rel`을 직접 복원할 수 없다.

두 번째 사례도 물리적으로 불가능하다. 원천 1에서 beat 하나가 가질 수 있는 뒤 head 행은 최대 72개다.

세 번째는 등록문과 구현의 허용 오차 차이다. 등록문은 dmargin·SE에 \(10^{-5}\) 상대 오차를 적었지만, X 1248행의 SE 검사는 `1e-4 * SE + 1e-9 * scale`이다.

**이번 실제 결과에는 해당 오류가 없다.**

- F의 예측 기록 2,660개에서 동일 checkpoint의 raw로 복원한 spread를 사용하면 `dz_rel` 재계산 오차 0.
- F의 2,660개 dmargin 평균 재계산 오차 0, SE 최대 상대 오차 \(3.01\times10^{-14}\) 미만.
- natural 변경 beat 수는 실제 npz와 위치별 mask에서 일관됨.
- 실제 `S` 원소는 모두 정수.

따라서 이번 결과는 사용할 수 있다. 다만 결과 기록에서 “§5의 모든 파생 관계가 완전하게 fail-closed로 검증된다”는 표현은 피하고, 이 누락과 추가 감사 결과를 남겨라. 향후 검사기 보완 대상이다.

## P2-4. coordinator의 독립 재계산 범위를 정확히 기술하라

**근거** `recompute_qa24.py:70–90,101–111,191–202`.

coordinator의 재계산을 다시 실행해 `recompute_qa24.out`과 byte 단위로 일치함을 확인했다. `mismatches = 0`도 맞다.

다만 다음은 그 script에서 독립적으로 복원하지 않는다.

- Spearman과 가산성은 이미 계산된 `r['joint']` 값을 읽는다.
- G4는 원천별 저장 `pair.mean`을 평균한다.
- venn은 N의 두 교집합만 직접 센다.
- 마지막 M 검사는 `dz`와 `n_flip`만 확인한다.

BJ 감사에서는 npz에서 이들 항목을 추가로 재계산했고 모두 일치했다.

따라서 “coordinator가 비교한 항목에서 불일치 0, BJ가 npz 기반 결합 통계와 전체 M 변화까지 추가 검증”으로 기록하면 정확하다.

## P2-5. qa29는 bias 끔의 별도 학습 비교이며, 지표는 test macro-F1이다

**근거** `../BH/prereg_entry_qa29.md:187–197,281–290`, `../BH/results/flif-v1-qa29/flif-v1-qa29-summary.md:5–11,21–25`.

qa29 신규 raw 행과 저장 F 행으로 직접 다시 계산했다.

| 비교 | 평균 test macro-F1 차이 | 양수 seed | 판정 |
|---|---:|---:|---|
| F − Qs | +0.25200 %p | 3/5 | no clear difference, bar only |
| Qs − QKs | −0.29432 %p | 1/5 | no clear difference, reverse bar only |
| F − QKs | −0.04232 %p | 3/5 | no clear difference, not shown |

초안 수치는 맞다. 다음 한정을 추가해야 한다.

- qa29는 **relative position bias off만** 평가했다.
- 지표는 `overall_acc`가 아닌 마지막 epoch의 **test macro-F1**이다.
- F와 Qs는 readout, projection, query neuron이 함께 다르다. Qs에 parameter 147,456개가 더 있다.
- QKs는 key source까지 다르다. F − QKs는 다른 두 차이의 합이다.
- SpikeWeave-inspired routing 비교이며 SpikeWeave 재현은 아니다.
- `no clear difference`는 equivalence를 확립하지 않는다.

## P2-6. 등록 전 이탈과 최초 실패 실행을 결과 기록에도 남겨라

**근거** 등록문 5–21, 297행, 정정문 6–24, 93–105행.

사후 후속 분석이라는 단서만으로는 등록 전 실행 이탈의 공개를 대신할 수 없다.

등록 전 F·M 64 beat 점검과 별도 M 4,096 beat 평가가 있었다는 사실, 첫 등록 실행에서 JSONL은 0행이었지만 **npz 두 개는 생성됐다는 사실**을 함께 적어라.

추가로 다음을 확인했다.

- 실패 실행의 F0 seed 42·7 npz의 기록된 전체 SHA-256이 이번 fix1 npz와 각각 일치한다.
- 별도 재현 log에 `corrcoef → spearman → joint_summary`의 segfault와 MKL `dsyrk` stack이 남아 있다.
- 겹치지 않는 4,096 beat의 수정판 검증은 212.6초에 완료됐다.

근거는 `../parallel_20261223/x0m/fix1/out/sha256_files.txt:17–19`, `repro_alt.log:18–30`, `repro_gdb.log:30–41`, `repro_alt_fixed.log:178–182`다.

이는 bug fix 설명을 뒷받침한다. 당시 사람이 어떤 값을 열람했는지까지 독립적으로 증명하는 자료는 아니다.

---

# P3 — 보고와 표현 보완

## P3-1. flip 횟수와 서로 다른 beat 수를 함께 적어라

**근거** 등록문 205, 215행, X 1456행.

| 조건 | 끔 flip | 끔 서로 다른 beat | 켬 flip | 켬 서로 다른 beat |
|---|---:|---:|---:|---:|
| R | 54–79 | 19–24 | 29–58 | 9–23 |
| N | 44–66 | 16–23 | 23–50 | 7–18 |
| N_rel | 35–58 | 10–16 | 23–55 | 9–17 |
| Hn | 19–29 | 8–11 | 6–34 | 3–12 |

N의 flip 비율은 28,672회 중 끔 **0.153–0.230%**, 켬 **0.080–0.174%**다. 최소 존재 기준 통과와 효과 규모를 구별하는 데 중요한 숫자다.

G1과 G2가 반드시 같은 beat에서 성립하는 규칙도 아니다.

## P3-2. §7의 세 비와 보고 전용 항목을 빠뜨리지 마라

**근거** 등록문 210–227행, X 1457–1458, 1504–1510행.

§8의 예상 채점 대상 두 항목과 §7의 보고 대상 세 비는 다르다.

| `dz_rel` 비 | bias 끔 | bias 켬 |
|---|---:|---:|
| N / R | 0.8543–0.9123 | 0.9374–0.9662 |
| R / raw | 0.9720–0.9742 | 0.9716–0.9770 |
| C / raw | 0.2880–0.3698 | 0.3120–0.3656 |
| C / R, 예상 확인용 | 0.2963–0.3801 | 0.3193–0.3763 |

이 비들은 별개의 개입에 대한 output 변화 크기의 비다. I와 J의 기여율로 해석할 수 없다.

`readings.json`의 robust reversal은 주로 `rev_robust` 수와 `pairs` 분모로 저장된다. 보고할 때 `rev_robust / pairs`를 명시하고, margin SE는 원천별 rows 또는 npz와 연결하라. `lags_report`와 `bump1_report`도 결과 자료의 일부로 참조하는 것이 좋다.

## P3-3. Hn의 natural은 mask 선정 조건에 한정된다

**근거** 등록문 95, 108, 203, 288행, X 795–796, 813–816행.

주 진폭에서 natural 행 수는 다음과 같다.

- 끔 388,995–454,012행.
- 켬 461,689–559,872행.
- 모든 F seed에서 natural 행 중 실제 query가 바뀐 행 수가 natural 행 수와 같다.
- 모든 F seed에서 적어도 한 natural 변경 행이 있는 서로 다른 beat는 4,096개다.

특정 소수 beat에만 natural 행이 몰렸다는 우려는 이번 자료에서 해소된다. 단, Hn은 natural 행에만 nc를 넣는 인공 query이며, Hn G2는 전체 beat에서 평가한 효과다.

기존 `PAPER_DRAFT`의 E27 행은 `natural same-spike heads(보고)`로 적혀 있다. 등록문 §6에 따라 Hn은 조건부 판정, Hr은 보고 전용으로 구별하는 편이 정확하다.

## P3-4. 경계 처리와 수치 정밀도를 정확히 적어라

**근거** Q 318–320, 385–396, 885–887행, X 1459–1462행.

- `near()`는 등록 구간 양쪽에 \(10^{-12}\)를 더 허용한다. 이번 결과에서 표시는 정확히 0개다.
- G1의 `top1_ch`는 원래 유일한 1위가 개입 후 유일한 1위를 유지하지 못한 경우를 센다. 새 동점도 포함할 수 있다.
- forward의 query와 Z 주입은 float32이고, logits는 Q 320행에서 float64로 변환한 뒤 margin을 계산한다. X 868행의 float32 margin이라는 주석은 엄밀히 맞지 않는다.
- `torch.equal`에 의한 일치와 모든 tensor의 저장 byte 일치는 엄밀히 다른 표현이다. 이번에는 등록한 동일성 gate가 통과했다고 쓰면 충분하다.

---

# A–G 요약

## A. 숫자 — 전부 일치

등록 판정 집계와 독립 재계산 결과다.

| A = 0.3, F | bias 끔 | bias 켬 |
|---|---:|---:|
| R G1 / G2 | shown / shown | shown / shown |
| N G1 / G2 | shown / shown | shown / shown |
| PRIMARY | **shown** | **shown** |
| N G2r | shown | shown |
| R G3 / N G3 | more 5/5 · 5/5 | more 5/5 · 5/5 |
| R G4 / N G4 | higher 4/5 · 4/5 | mixed 3/5 · 3/5 |
| Hn G1 / G2 | shown / shown | shown / shown |
| near-threshold | 0 | 0 |

G1·G2·G2r·Hn의 `shown`은 모두 5/5다. R·N G1의 세 구성 조건도 각각 5/5다.

| 주요 연속값 | bias 끔 | bias 켬 |
|---|---:|---:|
| R cen | 0.08709–0.10337 | 0.03036–0.04304 |
| N cen | 0.07780–0.09421 | 0.02711–0.03895 |
| R dz_rel | 0.04525–0.05073 | 0.04415–0.04970 |
| N dz_rel | 0.04128–0.04538 | 0.04213–0.04802 |
| N_rel dz_rel | 0.03462–0.03647 | 0.03644–0.04124 |
| Hn dz_rel | 0.01462–0.01916 | 0.02187–0.02438 |
| natural 비율 | 28.265–32.989% | 33.547–40.681% |
| J 비율 | 2.795–3.254% | 2.283–2.890% |
| R 평균 D_rev | +0.005206 | +0.002321 |
| N 평균 D_rev | +0.005225 | +0.002366 |
| N Spearman(reversal rate, \|Δmargin\|) | 0.163–0.216 | 0.142–0.210 |
| nc 가산성 잔차 비 | 0.688–0.795 | 0.833–0.882 |
| N 가산성 잔차 비 | 0.697–0.796 | 0.834–0.880 |

세 가지 특별 확인 사항도 일치한다.

**(i) G2는 `n_flip`이다.** 등록문 131, 195–196, 215행에서 일반 뒤집힘과 동점 없는 뒤집힘을 구분하며, X 1361–1363행과 Q 898–901, 918–919행은 일반 뒤집힘을 사용한다. 실제 F·M 두 진폭의 5,320개 예측 기록 모두 `n_flip == n_flip_notie`다.

**(ii) G4는 원천 7개 동일 가중치다.** X 875–877, 903행에서 beat별 조건과 draw 세 개 평균의 차이를 구하고 원천 7개로 나눈다. npz에서 직접 계산한 40개 family·조건 평균의 최대 오차는 \(6.94\times10^{-18}\)이다.

**(iii) natural 분모는 주 진폭의 뒤 위치 head 행이다.**

\[
4096\times 8\times(9+8+7+6+5+4+3)
=1,376,256.
\]

J 분모는 여기에 48 channel을 곱한 66,060,288이다. hippocampus 4 step은 natural 분모에 들어가지 않는다.

추가 검증 결과도 모두 일치한다.

- npz 10개 SHA-256 일치, 각 995개 배열의 dtype·shape·유한성 확인.
- 두 진폭의 Spearman 340개를 SciPy로 재계산한 최대 차이 \(2.22\times10^{-16}\). 모두 유효 관측 28,672개, 제외 0개.
- nc·N의 가산성 RMS와 비 120개 값 일치.
- nc·N의 전체 venn 수와 distinct beat 수 일치.
- N의 `full∩rel ≥ full∩com`은 두 설정 각각 4/5.
- M 10개에서 두 진폭의 뒤 score·query·prediction·paired margin 변화 및 flip 목록이 모두 정확히 0 또는 빈 목록.
- fix1의 `check_row`, `check_npz`, `readings` 함수를 읽기 전용으로 재실행한 결과도 통과하며 저장된 `readings` 전체와 불일치 0.

## B. 규칙 준수 — 실제 결과 통과, 검사기 일부 보완 필요

- 등록문 §5의 핵심 forward 검사, spike–membrane 대응, mask isolation, norm·각도, 회전 fallback, qa19 일치, M 구조 검사, shard 배치 검사가 구현돼 있다. X 606–943, 1052–1345행.
- 실제 20행 모두 개입 forward 14개 확인, spike–membrane near/far 불일치 0, whole-test macro-F1 최대 편차 \(4.908\times10^{-7}\), N norm 최대 오차 \(3.971\times10^{-8}\).
- §6의 G1–G4, G2r, Hn, PRIMARY 규칙은 정확하다. X 1355–1363, 1467–1503행.
- Git에서 `31639178c`와 `3e3631c06`의 직접 부모 관계와 실제 diff를 확인했다. 변경은 code 4개와 `docs/MODI_PROJECT_LOG.md` 하나다. 제공된 code 5개는 fix1 tag의 blob과 모두 일치한다. Spearman 정의·표본·문턱·판정 변경은 없다.
- driver는 모든 PID를 `wait`하고 하나라도 실패하면 summary 전에 중단한다. `code/qa24_x0m_run.sh:46–56`, `code/check_qa24_driver.sh:85–90`. 실패 직후 다른 shard를 취소하는 방식은 아니지만 실패가 성공으로 처리되지는 않는다.
- P2-3의 누락 때문에 fail-closed 완전성에 대해서는 단서를 붙인다.

## C. 읽기 초안과 예상 채점 — 22/26 확정

등록문 231–258행에 따라 `R G1 / G2`는 설정별 한 칸이다. N과 Hn도 동일하고 G3·G4의 R·N도 각각 한 칸이다.

| 구분 | 충족 |
|---|---:|
| bias 끔 | 10/12 |
| bias 켬 | 10/12 |
| 두 설정 합산 예상 두 개 | 2/2 |
| **전체** | **22/26** |

불충족 네 항목도 초안과 같다. natural 예상은 끔 seed 123의 29.638%, seed 1024의 28.265% 때문에 실패했다.

“비 두 개는 각각 두 bias를 합친 한 항목”이라고 명시하면 모호함이 없다. 이 채점에는 서로 종속적인 판정도 포함되므로 독립 예측 26회의 적중률로 해석하지 마라.

§9의 네 문장은 모두 허용된다. G4는 P2-1과 같이 한정한다.

## D. 가산성 — 큰 잔차는 확실하고 원인별 귀속은 미확립

추가로 **사후 진단**을 했다. N·N_rel·N_com 중 어느 조건에서도 예측 class가 뒤집히지 않은 관측만 남겨 같은 잔차 비를 계산했다.

- bias 끔 0.696–0.796.
- bias 켬 0.835–0.878.

전체 잔차 제곱합의 98.7–99.6%가 이 관측들에 남는다. 즉 드문 최종 예측 flip만으로 큰 잔차가 생겼다는 설명은 맞지 않는다. 다만 최종 예측이 유지돼도 최고 경쟁 class는 바뀔 수 있으므로 그 효과까지 배제한 검사는 아니다.

등록된 N_rel G2r의 단독 주입 sufficiency는 유지된다. 가산적 기여율과 mediation은 확립되지 않는다.

## E. qa29와 함께 쓸 paper 문장

**한국어**

> MIT-BIH의 두 relative position bias 설정에서 마지막 Neocortex 층의 해당 somatic spike가 유지된 channel의 graded readout을 변경하자 attention score와 일부 예측이 바뀌었고, head별 query norm을 통제한 뒤에도 이 효과가 관찰됐다. 별도로 학습한 bias-off model 비교에서는 spike-projected query 또는 spike Q/K routing 대비 뚜렷한 test macro-F1 이득이 확립되지 않았다.

**English**

> In a post-hoc MIT-BIH analysis under both relative-position-bias settings, changing graded readouts in channels with unchanged corresponding last-layer somatic spikes altered attention scores and some predictions even after per-head query-norm control. Separate bias-free training comparisons established no clear macro-F1 advantage over spike-projected queries or spike-based Q/K routing.

Methods 또는 인접 문장에서 corresponding의 beat·위치·channel 범위와 qa19 표본 재사용을 명시하라.

**쓰면 안 되는 문장**

- “Spike-based routing discards information necessary for prediction.”
- “Graded queries outperform spike queries.”
- “Pre-reset potentials uniquely preserve useful history.”
- “Relative-score reweighting mediates the prediction changes.”
- “The model selectively retrieves the correct past information.”
- “The two readouts are equivalent.”

**C1 / C5는 근거 추가, 등급 유지**를 권고한다.

`PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md`의 `ed2189d07` 판 44–51, 404, 408, 412–417, 544–550, 568–575행을 기준으로 판단했다.

| 주장 | 현재 상태·등급 | 권고 |
|---|---|---|
| C1 | partial, 담음·씀 B / 이득 C | 유지. 접근 경로 근거 추가 |
| C5 | partial, C | 유지. unchanged-spike graded effect와 qa29 비교 근거 추가 |

C5의 설계 문장과 기존 정확도 제한은 유지할 수 있다. E27은 사후 후속 분석이고 E30은 정확도 우위를 확립하지 못했다. C1의 기억 효용이나 C5의 pre-reset 고유성으로 등급을 올릴 근거는 없다.

## F. 감사 범위 한계

- Git tag, 실제 diff, 등록문·정정문 원문, qa19 저장 shard 네 개, RESULT 원문 20개를 직접 대조했다.
- qa19 지정 재현 항목의 타입과 값 비교에서 20개 key 모두 일치했다.
- 실제 weight·config 파일은 bias 끔 F·M의 seed 42, 7, 2026 **6개 checkpoint**에서 직접 SHA-256을 다시 계산해 일치했다. 나머지 14개의 등록 경로는 이 환경에서 접근할 수 없었다.
- GPU forward, 전체 test macro-F1 평가, 원시 spike·membrane·logit 생성은 재실행하지 않았다. npz에는 전체 logits나 경쟁 class identity가 없다.
- 원래 실행 worktree와 shard console 전체, 실행 당시 추적 파일 상태, 사람의 열람 여부는 독립 확인하지 못했다. `log/driver.log:1–6`의 성공 기록과 저장 결과의 일관성은 확인했다.

## G. 결과 기록 전 최종 권고

1. 등록 전 실행 이탈과 최초 segfault, fix1의 변경 범위를 공개한다.
2. bias 켬 G4 `mixed`, 가산성 예상 실패, natural 예상 실패를 앞에 둔다.
3. A = 1.0의 반대 방향과 bias 끔 seed 42·7의 예외를 함께 적는다.
4. §7의 비 세 개, distinct beat, robust reversal, lag, paired decomposition 자료를 연결한다.
5. SpikeWeave 정보 손실 추론을 삭제하고, 가산성 잔차의 원인 귀속을 제한한다.
6. 검사기 누락과 이번 감사의 추가 검증 범위를 명시한다.

**등록 판정과 22/26 채점은 그대로 사용 가능하다. 해석과 공개 범위를 위와 같이 수정한 뒤 결과를 기록하는 것이 적절하다.**

모든 감사 작업은 읽기 전용으로 수행했다. `NSMT/docs/ASSESMENT.md`를 포함해 어떤 파일도 수정하지 않았다.