# pop LIF를 fractional이 아닌 고정 4-mode filter로 검증하라

pop LIF를 논문에서 수학적으로 검증하려면 fractional 미적분 정리를 빌려 올 것이 아니라, 이 neuron의 정체를 정확히 쓰고 그 성질을 증명해야 한다. 정체는 "τ = 4, 8, 16, 32인 네 개의 고정 지수 감쇠 성분(mode)을 학습 가중치로 섞어 LIF soma 하나에 넣는 선형 filter"다. 나쁜 소식부터 적는다. f-LIF 논문의 Theorem 2는 pop LIF와 같은 유한 LIF 묶음이 어떤 가중치로도 f-IF와 같아질 수 없음을 증명한다. 노트의 자체 계산으로는 지금의 τ grid가 우리 코드의 f-LIF kernel을 12–19 %(기억 가중치 부분)에서 71–82 %(soma 포함 전체 응답)의 상대 오차로만 흉내 낸다. 같은 입력을 여러 감쇠 상수의 LIF에 넣는 설계는 이미 LT-Gate(2025)와 ETT에서 평가된 SpikeLite(2026)가 썼다. 분기 구조는 DH-SNN(2024)과 같지만 모든 분기가 같은 입력을 받으므로 DH-SNN이 말하는 dendritic heterogeneity는 아니다. 그러므로 "fractional/power-law memory", "새로운 multi-timescale neuron", "LIF보다 낫다"는 과장이다. 방어할 수 있는 contribution은 네 가지다. 첫째, unit당 학습 parameter가 K개뿐이고 어떤 가중치에서도 안정하며 상태 크기가 고정된 설계다. 둘째, reduction, kernel·transfer function, 안정성·유계성, gradient 경로를 닫힌 꼴로 주는 정확한 분석이다. 셋째, Neocortex token 축 neuron이라는 배치다. 넷째, 여러 seed의 paired test와 ablation으로 범위를 정한 성능 주장이다. 이를 받치려면 짧은 명제 일곱 개가 필요하다. 실험으로는 "긴 τ 하나"·"여러 τ"·"DC gain 2배와 reset 크기 2배"(코드 확인 결과 pop LIF soma는 θ를, 기본 spikeDE LIF는 θ/τ = 0.5를 뺀다)를 떼어 내는 ablation ladder, K와 τ 범위 sweep, 같은 코드 경로의 f-LIF baseline, token 단위 지연을 둔 합성 기억 과제, multi-seed paired test가 필요하다. 우리 token 수(11–24)에서는 τ = 32 member가 24 token 뒤에도 입력의 47 %를 들고 있어 "긴 기억"은 저절로 성립한다. 그런데 네 kernel이 실제로 구분되는 방향은 약 두 개뿐이다. 그래서 memory 주장은 "N ≤ 24 token 위의 multi-timescale filtering"으로 좁혀야 한다.

## 읽는 법과 용어

각 문장의 근거는 꼬리표로 나눈다. **[논문]**은 발표된 논문·preprint·공개 코드에 적힌 내용이다. **[노트 계산]**은 연구 노트의 자체 계산이고, **[재계산]**은 이 보고서를 쓰며 다시 돌린 계산이다(`soe_calc/report_check.py`). gradient 경로 확인은 `soe_calc/grad_check.py`가 맡는다. [노트 계산]과 [재계산]은 모두 미발표이므로 논문에 쓰기 전에 독립적으로 다시 계산해야 한다. **[추론]**은 노트나 이 보고서의 해석이고, **[프로젝트]**는 우리 코드·로그에서 확인된 사실이다. 노트의 원문 일부(TC-LIF, TS-LIF, ELM, LT-Gate, SpikeLite, TV-MCN 등)는 요약형 fetch 도구로 읽었다. 그래서 이들 논문의 숫자는 인용 전에 PDF와 대조해야 한다. f-LIF 논문(PDF→text, HTML 수식 대조), DH-SNN·Perez-Nieves(PMC 전문), 수치해석 논문(pdftotext)은 전문을 직접 읽었다.

| 용어 | 쉬운 뜻 |
|---|---|
| subthreshold | membrane이 threshold 아래라 spike와 reset이 일어나지 않는 구간. 대부분의 정리는 이 구간만 다룬다. |
| kernel (impulse response) | 한 시점에 넣은 입력이 이후 각 lag에서 얼마나 남는지를 나타내는 가중치 열. |
| transfer function | kernel을 Z-transform한 것. 다항식의 비(rational)이면 유한 개의 상태로 구현할 수 있다. |
| SOE (sum of exponentials) | 지수 감쇠 함수 몇 개의 가중합. pop LIF member 혼합이 정확히 이것이다. |
| CM (completely monotone) | 양의 가중치를 가진 지수 감쇠들의 혼합으로 쓸 수 있는 함수. 단조 감소하고 볼록하다(Bernstein 정리). |
| Mittag-Leffler 함수 | 지수함수의 fractional 일반화. f-LIF의 이완 곡선이고, 꼬리가 거듭제곱(power-law)으로 줄어든다. |
| GL / ABM / pred | fractional 미분을 과거 값 전체의 가중합으로 근사하는 이산화 방식들. 우리 f-LIF는 spikeDE의 pred(Adams–Bashforth) 방식을 쓴다. |
| open loop / closed loop | open loop는 f-LIF의 기억 가중치 b_d만, closed loop는 leak까지 포함한 neuron 전체의 subthreshold 응답이다. |
| BIBO 안정 | 입력이 유계이면 출력도 유계라는 성질. |
| DC gain | 상수 입력을 오래 넣었을 때 출력/입력 비. pop LIF는 Σw_k다. |
| condition number | 여러 kernel이 서로 얼마나 구분되는지를 보는 수. 클수록 몇 개가 거의 겹쳐 실제로 쓸 수 있는 방향이 적다. |
| paired test | 같은 fold·seed에서 나온 두 모델의 점수 차이를 쌍으로 묶어 검정하는 방법. |
| surrogate gradient (σ′) | 계단 함수인 spike를 미분할 때 대신 쓰는 매끄러운 함수의 미분. 우리 코드는 arctan(κ = 5)을 쓴다. |
| Spikformer(DE) | 모든 neuron을 SpikeDE LIF(τ = 2)로 둔 Spikformer-style baseline. 프로젝트의 비교 기준이다. |
| adoption bar | 사용자가 정한 채택 기준. 평균이 0.001(또는 0.1 %p) 이상 낫고 syops 에너지가 1.5배 이하일 것. |
| syops 에너지 | synaptic operation 수로 센 에너지. 프로젝트의 에너지 판정 기준이고, neuron 내부 연산은 넣지 않는다. |

## f-LIF는 reset 없는 단일 neuron 정리와 single-run 실험으로 ICLR를 통과했다

f-LIF 논문(Ge et al., arXiv v3, ICLR 2026 poster)이 실제로 쓴 수학 장치는 생각보다 작다. [논문] 정의 2개(Caputo fractional 미분, 부록의 Grünwald–Letnikov 형식), proposition 1개, theorem 2개(부록에서 "Theorem 3"으로 다시 서술), corollary 1개, remark 7개가 전부이고 lemma는 없다 ([arXiv:2507.16937](https://arxiv.org/abs/2507.16937)). 증명된 것은 모두 **neuron 하나, subthreshold, reset 없음, 선형**이라는 가정 아래의 결과다. Proposition 1은 상수 입력에서 LIF가 지수로 이완할 때 f-LIF는 Mittag-Leffler 함수로 이완하고, 그 꼬리가 t^{−α}처럼 거듭제곱으로 줄어든다는 결과다. Theorem 1은 f-IF(leak 없는 fractional neuron)에서 상수 섭동에 대한 membrane 변화가 t 대신 t^α로 자란다는 결과다. Theorem 2는 유한 개의 LIF를 어떻게 가중합해도 모든 시점에서 f-IF membrane과 같아질 수 없다는 결과다. Corollary 1은 특별히 만든 입력(충격–침묵–촉발)으로 spike 수준에서도 같은 결론을 보인다. Reset이 있는 모델의 해의 존재와 유계성, network 수준 안정성, gradient 분석은 어디에도 없다. 복잡도(App. C.5)는 연산 수 서술일 뿐이고, 기억 창을 자르는 근사의 오차 한계도 없다 ([arXiv:2507.16937](https://arxiv.org/abs/2507.16937)).

이 이론의 상당 부분은 rebuttal에서 생겼다. [논문] 원래 제출본에는 장기 기억 결과 하나만 "Theorem 1"로 있었다. Reviewer 3jw6은 이 결과가 상수 입력만 다루고 알려진 해에 기대므로 "theorem이라 부르기에는 다소 소박하다(somewhat modest)"고 지적했다. 저자들은 이를 Proposition 1로 낮추고 robustness와 irreducibility theorem을 새로 넣었다. Corollary 1은 "membrane 수준 결과가 neuron 출력과 표현력에 어떻게 이어지느냐"는 두 번째 질문에 대한 답으로 추가되었다 ([OpenReview NJhBSLJ0nL](https://openreview.net/forum?id=NJhBSLJ0nL)). Reviewer XVNF는 안정성, gradient dynamics, 표현력 분석과 함께 속도·메모리 측정과 α ablation을 요구했다. xtnY는 "framework를 내고 여러 dataset에 시험한, engineering 문제에 가깝다"는 novelty 비판과 함께 neuron 자체의 에너지 계산을 요구했고, 저자들은 neuron 에너지 모델(App. D.3)을 덧붙였다. 점수는 4/6/4에서 6/≥7/6으로 올랐다. Meta-review는 세 가지 약점을 남긴 채 poster로 받아들였다. 이론이 단일 neuron·상수 입력에 머문다는 점, α → 0에서 학습이 불안정하다는 점, ALIF/GLIF/PSN 같은 강한 integer-order baseline이 없다는 점이다 ([OpenReview NJhBSLJ0nL](https://openreview.net/forum?id=NJhBSLJ0nL)). [추론] 이 분야의 이론 기준은 높지 않다. 그래도 reviewer가 묻는 질문 목록은 분명하다. gradient와 안정성, membrane 결과와 spike 출력의 연결, 상수가 아닌 입력, neuron 내부 비용, 구현을 맞춘(matched) baseline이다.

실험 쪽은 넓지만 얕다. [논문] neuromorphic·static vision 결과는 std 없는 단일 숫자다. α는 검증 split을 밝히지 않은 hyperparameter tuning으로 골랐고, graph 실험만 20회 평균 ± std다 ([arXiv:2507.16937](https://arxiv.org/abs/2507.16937)). 기억만 따로 시험하는 합성 과제는 없다. 게다가 f-LIF가 LIF로 줄어야 하는 α = 1.0에서도 graph 결과가 LIF baseline보다 크게 높다(SGCN-Photo 92.49 대 87.72). [추론] 그렇다면 이득의 일부는 fractional 기억이 아니라 solver·wrapper 구현 차이에서 왔을 수 있다. 기억 창 M ablation(Table 10)에서도 M ≤ 14인 모든 창이 plain LIF(0.9340)보다 낮고, 전체 기억(0.9362)만 LIF를 넘는다. 그 차이도 0.03 이하의 single run이다. 같은 그룹의 후속작 DF-SNN(NeurIPS 2026)에서는 AC가 수락 조건으로 multi-seed 결과, 같은 GL solver로 맞춘 f-LIF baseline, 가중치 부호 제약, 더 강한 temporal neuron baseline을 요구했다. 저자들은 5-seed HarDVS 결과(DF-LIF 47.28 ± 0.61 %, matched GL f-LIF 46.47 ± 0.30 %, LIF 45.37 ± 0.14 %)로 답했다 ([OpenReview SDhAA8uvvX](https://openreview.net/forum?id=SDhAA8uvvX)). [추론] 우리 논문은 처음부터 이 수준에 맞춰야 한다. DF-SNN에서 reviewer가 짚은 "이론은 음이 아닌 가중치를 가정하는데 학습된 가중치는 음수"라는 불일치는 sign 제약이 없는 pop LIF의 w_k에도 그대로 겨눌 수 있다.

노트 작성자는 v3를 직접 읽으며 reviewer가 짚지 않은 문제도 찾았다. 아래는 모두 **[노트 판단, 미검증]**이다. 첫째, τ와 τ^α 표기가 식마다 섞여 있다. 둘째, Theorem 2는 오차가 "O(k^{α−1})"라고 쓰지만 증명은 하한(Ω)을 보인다. 셋째, Corollary 1의 증명(eq. 51)에서는 θ = (5/4)h_T < 1이라 k = 0에서 이미 threshold를 넘는데, 증명은 reset을 무시한다. 넷째, Theorem 1의 "robustness"는 ΔU/U = ε/I_c로 IF와 f-IF가 같아 상대적 이점이 아니다 ([arXiv:2507.16937](https://arxiv.org/abs/2507.16937)). 또 spikeDE 저장소의 `solver.py`에는 FFT 코드가 없다. 그래서 에너지 식 eq. 61이 가정한 T·log₂T 비용은 실제 배포 코드(직접합, O(T²))의 하한이다 ([spikeDE solver.py](https://github.com/PhysAGI/spikeDE/blob/main/spikeDE/solver.py)). 이 지적을 논문에 쓰려면 PDF로 직접 확인해야 하지만, 교훈은 바로 쓸 수 있다. spike 수준 명제에서는 reset과 threshold 통과를 빠뜨리지 말아야 하고, 상대 비교가 아닌 "robustness"를 이점으로 내세우지 말아야 한다.

Fractional이 아닌 neuron 제안 논문 약 20편을 보면 번호 붙은 theorem은 필수가 아니다. [논문] PLIF, GLIF, PSN, TC-LIF, CLIF, LSNN, BRF, DCLS-delays, DH-SNN은 식 수준 분석(gradient 점화식, Jacobian norm, 발산 경계)과 실험만으로 주요 학회와 Nat Commun에 실렸다 ([PLIF](https://ar5iv.labs.arxiv.org/html/2007.05785); [TC-LIF](https://arxiv.org/html/2308.13250); [DH-SNN](https://pmc.ncbi.nlm.nih.gov/articles/PMC10766638/)). 번호 붙은 결과가 있는 소수의 논문(SE-adLIF, GRSN, LM-HT, HetSyn, PRF, TS-LIF)의 명제는 네 종류다. LIF로 줄어드는 reduction(HetSyn Prop. 1–3, PRF Thm. 2), 안정성·유계성(SE-adLIF Thm. 1.1과 Lemma 1.2, PRF Thm. 3, TS-LIF Thm. 1), gradient 구조(GRSN Thm. 1), 표현 범위(SE-adLIF: Nyquist까지의 모든 주파수에 도달 가능)다 ([HetSyn](https://arxiv.org/html/2508.11644); [PRF](https://arxiv.org/html/2410.03530); [SE-adLIF](https://pmc.ncbi.nlm.nih.gov/articles/PMC12218304/); [GRSN](https://arxiv.org/html/2404.15597)). 거의 모든 논문에 공통인 장치는 같은 architecture에서 LIF와 바꿔 끼운 비교, 그리고 새 neuron 구성요소의 ablation이다. 0.9 pJ(AC)/4.6 pJ(MAC) 에너지와 multi-seed std는 약 절반이 보고한다. 유의성 검정(SE-adLIF: 20 run, p < 10⁻⁶)과 목적형 합성 기억 과제(DH-SNN의 delayed·multi-timescale spiking XOR)는 드물다. neuron 내부 MAC을 synaptic AC와 따로 센 논문은 CLIF, neuron 연산 수를 LIF 대비 해석적으로 적은 논문은 PRF뿐이다 ([CLIF](https://arxiv.org/html/2402.04663); [PRF](https://arxiv.org/html/2410.03530)).

아래 표는 f-LIF 논문의 장치를 pop LIF에 옮길 때의 대응이다(오른쪽 열은 [추론]).

| f-LIF 장치 [논문] | 가정 | pop LIF에서 할 일 |
|---|---|---|
| Def. 1–2: Caputo 미분, GL 형식 | — | 정확한 이산 시간 정의(읽는 순서, detach된 reset, surrogate, 초기값까지) |
| Prop. 1: 상수 입력 이완(Mittag-Leffler) | subthreshold | 닫힌 꼴 step response a(t) = I·Σ_k w_k(1 − q_k^{t+1}) |
| Thm. 1: 섭동 robustness | f-IF, 상수 입력과 섭동 | 옮기지 않는다. 상대 robustness가 같다는 노트 지적이 있다 |
| Thm. 2: 유한 LIF 묶음으로 환원 불가 | 선형, reset 없음 | 그대로 적용되어 pop LIF ≠ f-IF. 대신 유한 창 근사 오차를 숫자로 적는다 |
| Cor. 1: spike 수준 환원 불가 | 만든 입력, reset 무시 | spike 수준 명제는 reset을 포함하거나 쓰지 않는다 |
| App. C.5: 복잡도 | 연산 수 | step당 O(K) 상태 대 f-LIF의 O(t) 이력 |
| App. D.3: neuron 에너지 | 45 nm, FFT 가정 | syops는 그대로 두고 neuron 내부 연산 표를 따로 만든다 |

## Theorem 2가 pop LIF를 정확히 겨냥한다: fractional이라는 수식어는 쓸 수 없다

pop LIF의 soma 입력 a_t = Σ_k w_k v_{t+1,k}는 f-LIF Theorem 2가 다루는 대상과 같다. [추론] 각 member는 reset 없는 LIF이고, leak는 q_k = 1 − 1/τ_k ∈ {0.75, 0.875, 0.9375, 0.96875}, 입력 gain은 1/τ_k다. 따라서 a_t는 Theorem 2의 Σ_i φ_i U^{LIF(β_i)}에서 β_i = q_k, φ_i = w_k/τ_k로 둔 형태다. Theorem 2의 핵심 논리는 다음과 같다. f-IF의 transfer function (1 − z^{−1})^{−α}는 rational이 아니다. 반면 유한 LIF 묶음의 transfer function은 차수 W 이하의 rational이다. 이산 선형 시불변 시스템이 유한 차원 상태로 구현되는 것은 transfer function이 rational일 때뿐이다 ([arXiv:2507.16937](https://arxiv.org/abs/2507.16937)). 그래서 어떤 w로도 pop LIF가 f-IF와 같아질 수 없다. 논문은 f-LIF판을 따로 서술하지 않는다. 다만 GL 형식의 f-LIF transfer function 1/(τ(1 − z^{−1})^α + 1)도 rational이 아니므로 같은 결론이 성립한다 [추론]. 2026년 9월의 fractional hardware review는 이 정리를 이렇게 평가한다. 정리는 참이지만 "power law가 유한 지수합이 아님을 알아차리면 거의 즉시 따라 나오고, 근사를 허용하는 순간 공학적 귀결이 없다". 귀결이 있는 질문은 "정해진 창에서 정해진 허용 오차에 지수 몇 개가 드는가"라는 것이다 ([arXiv:2609.10882](https://arxiv.org/abs/2609.10882)). [추론] 그러므로 pop LIF 논문은 Theorem 2를 넘어서려 하지 말고 이 질문에 숫자로 답해야 한다. 우리 쪽 숫자는 불리하다.

수학적 한계는 세 가지로 정리된다. 첫째, 유한 지수합은 가장 느린 rate p_min 밖의 거듭제곱 꼬리를 따라갈 수 없다. 노트 유도에 따르면 h(t)/t^{−β} ≤ (Σ|c_k|) t^β e^{−p_min t} → 0이므로 [δ, ∞)에서 상대 오차는 1로 간다. 짧은 쪽에서도 t^{α−1}의 특이한 시작을 따라가려면 임의로 빠른 rate가 필요한데, pop LIF의 가장 빠른 member는 τ = 4로 고정되어 있다 [노트 유도]. 둘째, Bernstein 정리에 따르면 함수가 양의 지수 혼합이라는 것과 CM이라는 것은 같은 말이다 ([Bernstein's theorem](https://en.wikipedia.org/wiki/Bernstein%27s_theorem_on_monotone_functions); [Mainardi, arXiv:1305.0161](https://arxiv.org/abs/1305.0161)). 그래서 w_k ≥ 0인 pop LIF kernel은 고정된 지수 네 개가 펼치는 볼록 원뿔 안에 있다. 부호가 자유로운 w(현재 코드)에서는 4차원 선형 공간이 되고, 어떤 kernel도 부호를 최대 3번만 바꾼다 [노트 유도. 교과서 출처(Pólya–Szegő)는 미확인]. 셋째, 우리 f-LIF의 closed loop 응답(α = 0.5, τ = 2, pred)은 lag 1에서 이미 음수다(g = 0.564, −0.085, 0.095, …). 따라서 CM이 아니고, 음이 아닌 pop LIF 혼합으로는 원리적으로 재현할 수 없다 ([soe_fit_out.txt](<../research_notes/pop LIF neuron 수학적 검증과 contribution/soe_calc/soe_fit_out.txt>), [노트 계산]).

근사 정도를 숫자로 보면 다음과 같다. 아래 표는 모두 [노트 계산]이고, 지표는 lag 0..N−1에서의 상대 L2 오차다. LS는 부호가 자유로운 최소제곱(코드와 같은 조건), NNLS는 음이 아닌 최소제곱이다.

| 근사 대상 (α = 0.5) | N = 11 | N = 24 |
|---|---|---|
| f-LIF 기억 가중치 b_d, pop LIF grid {4, 8, 16, 32}, LS / NNLS | 0.122 / 0.281 | 0.189 / 0.294 |
| 같은 대상, 빠른 member를 넣은 grid {1, 2, 4, …, 32} (K = 6) | 0.0012 / 0.0027 | 0.0027 / 0.0075 |
| 같은 대상, rate까지 자유로운 최적 4항 | 1.1 × 10⁻⁵ | 2.3 × 10⁻⁴ |
| 우리 f-LIF closed loop 응답 g, pop LIF grid + τ_s = 2 soma, LS / NNLS | 0.71 / 0.90 | 0.82 / 0.90 |

출처는 [soe_fit_out.txt](<../research_notes/pop LIF neuron 수학적 검증과 contribution/soe_calc/soe_fit_out.txt>)와 [soe_fractional_math.md](<../research_notes/pop LIF neuron 수학적 검증과 contribution/soe_fractional_math.md>)다. 이 표에서 세 가지를 읽을 수 있다. 첫째, pop LIF는 우리 f-LIF를 근사하지 않는다. 기억 가중치만 놓고도 12–19 %이고, soma까지 넣은 전체 응답은 71–82 %의 오차다. 둘째, 병목은 K나 간격이 아니라 **빠른 member의 부재**다. Rate를 자유롭게 둔 최적 4항은 오차가 10⁻⁵ 수준인데, 이때 네 rate 중 셋이 τ = 4보다 빠르다(τ ≈ 1.0, 1.5, 3.8, 32). 반대로 grid 간격 2배는 McLean의 정리로 계산한 이산화 잔물결이 1.85 × 10⁻⁶에 불과해 문제가 되지 않는다 ([McLean, arXiv:1606.00123](https://arxiv.org/abs/1606.00123); [노트 계산]). 셋째, LS 해의 가중치는 (37, −257, 742, −714)처럼 수백 크기로 부호가 번갈아 나온다. 따라서 "학습된 w_k가 fractional order를 드러낸다"는 해석은 성립하지 않는다. f-IF impulse response를 대상으로 한 다른 노트의 fit(L = 64에서 sup 오차 0.26)도 같은 방향이다. 다만 그 스크립트는 보관되어 있지 않다.

구조에서 나오는 한계도 있다. [추론] 모든 member가 같은 전류 I = Wx를 받으므로, 한 unit의 시공간 receptive field는 (Wx) ∗ h로 분해된다(입력 방향 × 시간 kernel의 rank 1). DH-LIF는 분기마다 다른 입력 부분집합을 받으므로 rank가 최대 D다. 그래서 pop LIF unit 하나는 "신호 1에는 느린 kernel, 신호 2에는 빠른 kernel"을 걸 수 없다. 이것이 정확히 DH-SNN의 multi-timescale XOR이 시험하는 능력이다 ([DH-SNN](https://pmc.ncbi.nlm.nih.gov/articles/PMC10766638/)). unit 사이의 다양성(unit마다 다른 w)으로만 이를 메울 수 있다. 또 4차원 기억이 soma에 들어가기 전에 스칼라 하나(w·v)로 줄어든다. ELM처럼 MLP로 기억 상태들을 비선형 결합하는 neuron과 비교하면 정보 병목이다. 마지막으로 kernel이 입력과 무관하게 고정되어 있으므로, TV-MCN이 지적한 time-invariant neuron의 약점도 그대로 지닌다. 같은 architecture 비교에서 DH-LIF는 STORE-RECALL에서 LIF를 크게 앞섰지만(99.27 대 20.05), selective copying에서는 LIF와 비슷했다(7.09 대 7.17) ([TV-MCN, arXiv:2610.23981](https://arxiv.org/pdf/2610.23981); [PDF 확인]).

### 11–24 token에서는 모든 member가 '긴' 기억이라 memory 주장이 싱거워진다

우리 task의 Neocortex는 sample당 11–24 token을 시간 축으로 쓴다 [프로젝트]. 이 길이에서 각 member가 n token 뒤에 남기는 비율 q_k^n은 다음과 같다 [재계산, [report_check_out.txt](<../research_notes/pop LIF neuron 수학적 검증과 contribution/soe_calc/report_check_out.txt>)].

| 남는 비율 | τ = 4 | τ = 8 | τ = 16 | τ = 32 | plain LIF soma τ = 2 |
|---|---|---|---|---|---|
| n = 11 | 0.042 | 0.230 | 0.492 | 0.705 | 0.0005 |
| n = 24 | 0.001 | 0.041 | 0.213 | 0.467 | 6 × 10⁻⁸ |
| n = 96 | ≈ 0 | ≈ 0 | 0.002 | 0.047 | ≈ 0 |

[추론] sample 길이가 가장 느린 τ보다 짧다. 그래서 τ = 16, 32 member는 sample 안에서 거의 잊지 않고, "장기 기억을 가진다"는 말은 사소하게 참이 된다. 이 길이에서 정작 중요한 것은 기억의 길이가 아니라 member들이 서로 다른 시간 모양을 얼마나 구분하느냐다. 네 member kernel을 단위 길이로 맞춘 행렬의 condition number는 N = 11, 16, 21, 24, 64에서 각각 1370, 478, 240, 176, 43이다. τ = 16과 τ = 32 kernel의 cosine 유사도는 N ≤ 24에서 0.98–0.99다 [재계산, 노트 값과 일치]. 즉 11–24 token에서 네 member는 사실상 두 방향 정도만 따로 쓸 수 있다. 이는 pop LIF가 plain LIF와 대부분 "no clear difference"인 이유를 일부 설명하고, K = 2와 K = 4를 비교하는 실험의 근거가 된다.

같은 창에서 우리 f-LIF와 비교하면 직관과 반대다. 우리 f-LIF(α = 0.5, τ = 2)의 closed loop 응답은 lag 10과 lag 23에서 lag 0 대비 0.019와 0.007로 떨어진다 [노트 계산]. 균일 w의 pop LIF member 혼합은 같은 lag에서 0.22와 0.075를 남겨 약 10배 더 많이 기억한다 [재계산]. f-LIF의 거듭제곱 꼬리가 pop LIF의 τ = 32 member를 앞지르는 지점은 closed loop 응답에서 lag 246–311(α = 0.3–0.7), open loop 가중치에서 lag 48–149다 ([crossover_out.txt](<../research_notes/pop LIF neuron 수학적 검증과 contribution/soe_calc/crossover_out.txt>), [노트 계산]). [추론] "f-LIF가 더 긴 기억을 가진다"는 우리 token 수에서는 점근적으로만 맞는 말이다. 거꾸로 pop LIF를 τ = 2 f-LIF와만 비교하면 이 창에서 f-LIF에 불리한 비교가 된다. 공정한 비교라면 f-LIF에도 느린 τ를 줘야 한다.

학습된 가중치도 같은 그림을 그린다. [프로젝트] MIT-BIH seed 42에서 학습 후 w는 embedding neuron 0.52/0.51/0.50/0.49, NeoLayer 1 0.40/0.42/0.42/0.43, NeoLayer 2 0.57/0.62/0.64/0.65로, 초기값 0.5 근처에 머문다. [재계산] DC gain Σw는 각각 2.02, 1.67, 2.48이다. τ = 2 LIF의 입력 gain이 1이므로, pop LIF soma는 같은 상수 전류에서 약 두 배의 구동을 받는다. reset 크기도 다르다. [프로젝트] 이 보고서를 쓰며 코드를 확인했다. 기본 spikeDE LIF(`--neo_reset spikede`)는 spike 때 θ/τ = 0.5만 빼지만(F = drift − θs/τ), pop LIF soma(`Soma`)는 θ = 1을 뺀다. spike를 판정하는 시점은 둘 다 갱신 직후의 membrane으로 같다. 그러므로 지금의 "LIF 대 pop LIF" 비교는 timescale 말고도 gain과 reset 두 군데가 다르다. 또 "균일 w"는 창 안에서 균일한 사용이 아니다. N = 11 창 안의 kernel 질량 비율은 τ = 4부터 차례로 38/30/20/12 %다. 느린 member는 gain 1/τ_k가 작고 질량의 대부분이 창 밖에 있기 때문이다. [노트 유도 + 재계산] 기하 grid에서 w_k ∝ τ_k^{1−β}이면 member 혼합은 t^{−β}의 사다리꼴 이산화가 된다. 이 관계로 log w를 log τ에 회귀하면 β는 1.03, 0.97, 0.94로 나온다. 균일 초기값 자체가 β = 1, 곧 rate를 log 척도에서 고르게 섞은 1/t 꼴의 prior다. [추론] 학습은 이 prior에서 거의 움직이지 않았다. 네트워크가 특정 timescale 모양을 찾아간 흔적은 없고, 2배 DC gain과 2배 reset 크기는 ablation에서 통제해야 할 교란 변수다.

## 재료는 모두 선행 연구에 있다: 남는 contribution은 조합, 배치, 정확한 분석이다

가장 가까운 선행 연구는 DH-SNN이다. [논문] DH-LIF는 분기 d마다 reset 없는 전류 i_d^{t+1} = α_d i_d^t + (1 − α_d) I_d^{t+1}를 두고, soma u^{t+1} = βu^t + (1 − β)Σ_d i_d^{t+1} − o^t u_th에서만 spike와 reset을 한다. α_d와 β는 sigmoid로 매개한 학습 parameter다. 핵심은 각 분기가 서로 겹치지 않는 입력 부분집합(|P_d| ≈ M/D)을 받는다는 점이다. 분기 수 ablation(늘리면 오르다 포화), 학습 대 고정 timing factor(학습 쪽이 우세), multi-timescale spiking XOR(vanilla SFNN 75 % 미만 대 DH 약 99 %)로 검증했다 ([DH-SNN, Nat Commun 15:277](https://pmc.ncbi.nlm.nih.gov/articles/PMC10766638/)). [추론] pop LIF의 member 갱신은 DH-LIF 분기 갱신에서 α_k = 1 − 1/τ_k로 둔 것과 같고, soma는 β = 1 − 1/τ_s = 0.5로 고정한 DH-LIF soma와 같다. 다른 점은 세 가지다. 모든 분기가 같은 입력을 받고, τ가 기하 grid에 고정되어 있으며, 분기별 synaptic 가중치 대신 분기별 혼합 가중치 w_k를 학습한다. 첫 번째 차이 때문에 DH-SNN의 핵심 기제인 "입력별 timescale 결속"이 사라진다. 코드 docstring의 "DH-SNN arrangement"라는 표현은 reset 없는 분기와 reset하는 soma라는 부분에만 맞다 [프로젝트]. 경고가 되는 결과도 있다. DH-SNN에서 분기 하나에 큰 timing factor로 초기화하기만 해도 vanilla SFNN보다 SHD +4.65 %p, SSC +5.16 %p가 올랐다 ([DH-SNN](https://pmc.ncbi.nlm.nih.gov/articles/PMC10766638/)). [추론] pop LIF의 이득도 다양성이 아니라 "τ_s = 2보다 긴 τ가 있다"는 사실에서 올 수 있다.

나머지 재료도 각각 선행 연구가 있다. [논문] 같은 입력을 감쇠가 다른 LIF 두 개에 넣고 τ는 고정한 채 혼합 γ(초기값 약 0.5)만 학습하는 설계는 LT-Gate가 먼저 썼다. 다만 벤치마크가 하나뿐이고 τ 값이 본문 안에서 엇갈리는 약한 preprint다 ([LT-Gate, arXiv:2510.12843](https://arxiv.org/html/2510.12843v1)). 같은 관측을 K개의 LIF 분기에 넣고 분기마다 학습 감쇠를 두는 SpikeLite(2026년 9월)는 SpikF 프로토콜의 ETTh1/ETTh2/ETTm1/ETTm2 등에서 평가되었다. 평균 MSE/MAE는 0.343/0.345로 SpikF의 0.346/0.346보다 낮다고 보고되었고, ablation은 encoder 전체를 빼는 것 하나뿐이다 ([SpikeLite, arXiv:2609.35097](https://arxiv.org/html/2609.35097); [PDF 확인]). SpikeLite의 분기는 각자 spike를 내고 reset한다는 점이 pop LIF와 다르다. 기하(log 간격) τ bank 자체도 오래된 생각이다. Shankar & Howard는 병렬 leaky integrator가 입력 이력의 Laplace transform을 계산한다고 보았다 ([SITH, arXiv:1712.07165](https://arxiv.org/pdf/1712.07165), 2012년 원 논문은 미열람). Pedersen et al.은 SNN에서 기하급수 τ가 "로그로 분포한 과거 기억"을 준다고 했다 ([Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12413456/fullTextXML)). ELM은 log 간격 초기화를 쓰고 "잘 초기화하면 학습이 꼭 필요하지 않다"고 적었다 ([ELM, arXiv:2306.16922v3](https://arxiv.org/html/2306.16922v3)). FRAC은 비-spiking 모델이지만, 양의 계수를 가진 기하 bank가 유한 구간에서 Mittag-Leffler 이완을 균등 오차 ε로 근사함을 증명했다(Thm. 2, Prop. 3). FRAC의 ablation에서는 학습 timescale이 고정 기하 grid보다 나빴다(ProofPile perplexity 54.1 대 47.2) ([FRAC, arXiv:2609.36314](https://arxiv.org/abs/2609.36314)). 반면 Perez-Nieves et al.에서는 고정된 이질적 τ의 이득이 작았고(SHD 71.7 → 73.7), 학습 τ의 이득이 컸다(82.7) ([Perez-Nieves, Nat Commun 2021](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8490404/fullTextXML)). [추론] 고정 τ와 학습 τ 중 어느 쪽이 나은지는 문헌이 엇갈리므로 우리 ablation이 직접 답해야 한다. 반대로 같은 입력과 분리된 입력을 비교한 ablation은 노트가 찾은 범위에서는 아무도 하지 않았으므로, 새롭고 정보가 많은 실험이 된다.

[추론] 결국 선행 연구가 가진 재료는 neuron 안의 여러 timescale(DH-SNN, PMSN, D-RF, TS-LIF, ELM), reset 없는 분기와 reset하는 soma(DH-SNN), 같은 입력(LT-Gate, SpikeLite), 고정 τ(LT-Gate, Perez-Nieves의 Het/Std), 기하 grid(Shankar & Howard, Pedersen, ELM), 선형 혼합 readout(LT-Gate, D-RF, PMSN)이다. pop LIF에 고유한 것은 이 조합을 spiking transformer 기억 경로의 token 축에 놓은 것이다. 이 조합 자체가 없다는 증거는 아니며, spiking transformer 쪽 선행 연구 검색은 노트에서 하지 않았다. 아래 표는 주장별 판정이다.

| 주장 | 판정 | 받치는 근거 / 더 필요한 것 |
|---|---|---|
| 고정 기하 τ, 같은 입력, reset 없는 member, 학습 선형 혼합, LIF soma 하나: unit당 parameter K개, 어떤 w에서도 안정, 상태 크기 고정 | 방어 가능 | 명제 1–3(증명 짧음) |
| subthreshold에서 pop LIF = 학습 가능한 4-pole synaptic filter를 단 LIF. kernel, transfer function, 기억 범위, gradient 경로가 닫힌 꼴 | 방어 가능(spike·reset 생략 범위를 명시) | 명제 2, 4와 그림 |
| f-LIF 대비 상태 비용 상수(O(K) 대 O(T)) | 방어 가능. 단 T ≤ 24에서 연산 이득은 상수배 수준 | 명제 6, 코드에서 연산 수 세기 |
| Neocortex token 축(T = N)에 multi-timescale neuron을 처음 썼다 | "to our knowledge"로만, 전용 검색 뒤에 | spiking transformer·기억 모듈 선행 검색 |
| Spikformer(DE)-style baseline 대비 3 task 우위(adoption bar 기준) | 범위를 한정하면 방어 가능 | multi-seed paired test |
| Sleep-EDF에서 plain LIF Neocortex는 순서·기억 때문에 손해를 보고 pop LIF는 보지 않는다 | 아직 가설(fold당 seed 1개) | seed를 늘린 재현, gradient 경로 명제와 연결 |
| fractional / power-law memory neuron, f-LIF 근사 | 과장(사실상 틀림) | Ge Thm. 2, 노트 fit 오차 12–82 % |
| f-LIF보다 기억이 길다 | 조건부: N ≤ 24, subthreshold, 우리 f-LIF 설정(τ = 2)에서만. 점근적으로는 반대 | 교차 lag 48–311 |
| 새로운 multi-timescale / multi-compartment / dendritic neuron | 과장 | DH-SNN, TC-LIF, TS-LIF, PMSN, D-RF |
| dendritic heterogeneity를 구현한다 | 과장(사실상 틀림) | 같은 입력이라 receptive field가 rank 1 |
| 같은 입력 multi-decay neuron을 forecasting에 처음 썼다 | 과장 | SpikeLite(ETT), LT-Gate |
| 고정 log 간격 τ를 처음 썼다 | 과장 | Shankar & Howard, Pedersen, ELM |
| 이론적으로 보장된 장기 기억 | 과장 | 선형 분석뿐, 실효 방향 약 2개, τ_max 한계 |
| LIF보다 낫다(일반 주장) | 현재 근거와 맞지 않음 | 대부분 no clear difference |
| 학습된 w가 timescale 사용이나 fractional order를 드러낸다 | 현재 근거 없음 | w가 초기값 근처(β ≈ 1) |
| "population"이라는 이름 | 오해 소지(생물학의 population coding으로 읽힘) | 설명적 이름 검토 |

## 증명할 명제 일곱 개와 각각의 가정

[추론] 번호 붙은 theorem이 수락 조건은 아니다. 다만 f-LIF reviewer는 "소박한" theorem을 깎아내렸다. 따라서 짧고 정확한 명제 몇 개를 가정과 함께 밝히고, 각 명제를 실험 하나와 짝짓는 것이 가장 안전하다. pop LIF의 member는 선형이고 reset이 없으며 서로 결합되지 않는다. 그래서 아래 증명은 대부분 몇 줄이면 된다. 아래 식은 노트와 이 보고서의 유도이며, 논문에 넣기 전에 각각 수치로 확인해야 한다(예: autograd로 gradient 식 검증).

정의는 코드와 글자 단위로 맞아야 한다. [프로젝트] member는 v_{t+1,k} = (1 − 1/τ_k)v_{t,k} + I_t/τ_k로 갱신한다(Euler, reset 없음, τ_k = 4, 8, 16, 32). soma는 갱신이 끝난 member를 읽어 a_t = Σ_k w_k v_{t+1,k}를 만들고, U_t = V_{t−1} + (a_t − V_{t−1})/τ_s, s_t = H(U_t − θ), V_t = U_t − θ·s_t를 계산한다(τ_s = 2, θ = 1, reset 항은 gradient에서 detach, arctan surrogate κ = 5). w_k는 unit·channel마다 학습되고 부호 제약이 없으며, 실행에서는 `--pop_soma_init 0.5`로 초기화한다. 클래스 기본값 1/K는 쓰이지 않는다. 노트 하나는 기본값을 0.5로, 다른 노트는 1/K로 적었는데, 실행값 0.5가 맞다. 시간 축은 token 축이다(T = N).

| 우선순위 | 명제 | 내용 | 가정 | 본보기 | 짝 실험 |
|---|---|---|---|---|---|
| P1 | 명제 1: reduction | (i) K = 1, τ_1 = 1(Euler에서 그대로 통과), w_1 = 1이면 θ를 빼는 subtractive reset LIF(τ_s)와 정확히 같다. 이는 `--neo_reset subtract`의 LIF이고, 기본 spikeDE LIF(θ/τ를 뺌)와는 reset 크기가 다르다. (ii) 모든 τ_k = τ이면 gain이 Σw인 단일 synaptic filter LIF가 된다. (iii) w = c·e_k이면 member 하나만 쓰는 neuron이 된다 | 없음(reset 포함 정확) | HetSyn Prop. 1, PRF Thm. 2 | ablation ladder의 양 끝. 코드 neutral-limit 검사로 subtract-reset LIF와 bit 단위 일치 확인 |
| P1 | 명제 2: kernel과 transfer function | a = h ∗ I, h[d] = Σ_k w_k τ_k^{−1} q_k^d. H(z) = Σ_k w_k τ_k^{−1}/(1 − q_k z^{−1})로 rational이고, 극점 4개는 고정이며 잔여(residue)만 학습된다. soma를 포함하면 G(z) = H(z)·τ_s^{−1}/(1 − (1 − τ_s^{−1})z^{−1}). DC gain = Σw. step response는 닫힌 꼴. w ≥ 0이면 CM이고, 부호가 자유로우면 부호 변화는 최대 3번. receptive field는 입력 × 시간의 rank 1 | subthreshold, reset 없음 | TS-LIF eqs. 17–18, SpikeLite, f-LIF Prop. 1 | 학습된 w의 kernel과 \|H(e^{iω})\| 그림 |
| P1 | 명제 3: 안정성·유계성 | 각 member kernel의 합이 1이므로 ‖h‖₁ ≤ Σ\|w_k\|이고 \|a_t\| ≤ Σ\|w_k\|·sup\|I\|. \|a_t\| ≤ A이면 V_0 = 0에서 모든 t에 대해 V_t ∈ [−A, max(A, θ)](귀납법) | spike와 subtractive reset 포함 | PRF Thm. 3, LM-HT Lemma A.1, SE-adLIF Lemma 1.2 | 따로 필요 없음. 어떤 w에서도 성립하므로 TS-LIF 같은 parameter 조건이 불필요 |
| P1 | 명제 4: gradient 경로 | ∂v_{t,k}/∂I_s = τ_k^{−1} q_k^{t−s}로 정확하다(surrogate나 reset 인자 없음). reset이 detach되어 있으므로 autograd 기준으로 ∂U_t/∂I_s = G[t−s]가 spike가 있어도 정확하다. 프로젝트 `Soma`로 24 step 중 18번 spike를 낸 상태에서 확인한 오차는 7 × 10⁻¹⁸이다([재계산], [grad_check_out.txt](<../research_notes/pop LIF neuron 수학적 검증과 contribution/soe_calc/grad_check_out.txt>)). 따라서 token s에서 spike s_t로 가는 신호는 σ′(U_t − θ)·G[t−s]다. G는 lag 2에서 최고점이고 lag 10에서 최고점의 0.37, lag 23에서 0.12. plain LIF(τ = 2)는 (1/2)^{t−s}에 비례해 lag 10에서 0.001 | reset detach(코드와 같음), surrogate 값 자체는 forward 상태에 의존 | TC-LIF eq. 6, CLIF eqs. 13–14, DH-SNN Fig. 3c, GRSN Thm. 1 | token별 gradient norm 대 lag(LIF, f-LIF, pop LIF), BPTT truncation ablation |
| P2 | 명제 5: 유한 창 근사와 그 한계 | (a) 부정: Ge Thm. 2에 따라 어떤 w로도 pop LIF ≠ f-IF. 유한 지수합의 t^{−β} 대비 상대 오차는 1/p_min 너머에서 1로 간다. (b) 긍정: FRAC Thm. 2와 Prop. 3, McLean, Beylkin–Monzón에 따르면 범위가 충분한 기하 bank는 [δ, T]에서 오차 ε를 내고, 필요한 mode 수는 대략 log(1/ε)·log(T/δ)로 늘어난다. (c) 실제 grid의 측정 오차를 N = 11–24에서 표로 적는다 | 선형, subthreshold | FRAC, hardware review의 "허용 오차와 창" 질문 | K·τ 범위 sweep으로 근사 품질이 정확도와 관련 있는지 확인 |
| P2 | 명제 6: step당 비용 | unit당 step마다 member 갱신 K번, 혼합 MAC K번, soma 갱신 1번(LIF 대비 multiply-add 약 9배, 노트 추정). 상태는 K + 1개. 직접합 f-LIF는 step t에서 MAC t번, T = 24에서 T(T−1)/2 = 276번이고 이력 저장이 필요하다 | 연산 수 세는 규칙을 명시 | PRF App. E, CLIF App. J | 비용 표와 wall-clock. 노트의 두 추정(K·T = 96 대 step당 약 9 MAC)이 달라 코드에서 다시 세야 함 |
| P3 | 명제 7: 분리성(부정 명제) | 같은 입력이면 unit의 receptive field가 (Wx) ∗ h로 분해되므로 unit 하나는 입력별로 다른 timescale을 걸 수 없다. DH-LIF는 rank가 최대 D | subthreshold | DH-SNN의 single-neuron XOR 논리 | multi-timescale XOR 음성 대조, 같은 입력 대 분리 입력 ablation |

명제 4는 우리 실험과 가장 직접 이어진다. [추론] plain LIF(τ = 2) Neocortex에서 10 token 전 입력이 spike에 주는 gradient는 0.001 수준이다. pop LIF에서는 최고점의 0.37이 남는다. 이 차이는 Sleep-EDF에서 plain LIF spike Neocortex가 순서·기억 대조에서 손해를 보고 pop LIF는 보지 않았다는 관찰 [프로젝트]과 같은 방향이다. 이 연결을 seed를 늘린 재현으로 확인하면, 이 neuron이 왜 Neocortex에 필요한지를 가장 정직하게 설명하는 길이 된다. 반대로 쓰지 말아야 할 명제도 있다. reset을 무시한 spike 수준 환원 불가 명제(f-LIF Cor. 1과 같은 실수), 상대 비교가 아닌 robustness 명제(Thm. 1 유형), "학습된 w가 fractional order를 추정한다"는 명제가 그렇다. 앞의 둘은 노트가 f-LIF 논문에서 찾은 결함의 반복이고, 마지막 것은 LS 가중치가 수백 크기로 진동한다는 계산과 모순된다.

## 실험은 '긴 τ', '여러 τ', gain·reset 차이를 떼어 내야 한다

지금의 실험 근거는 작은 차이에 기대고 있다. [프로젝트] adoption bar(평균 0.001 또는 0.1 %p 이상 개선, syops 에너지 1.5배 이하)로 보면 현재 base(query pop LIF, spike readout)는 Spikformer-style all-SpikeDE baseline을 세 task 모두에서 이긴다. MIT-BIH는 macro-F1 +0.18 %p(에너지 1.17배), Sleep-EDF는 +0.13 %p(1.15배), ETT는 MSE/MAE가 각각 0.0020/0.0014 낮다(1.02배). 그러나 ETT에서 SpikF는 이기지 못한다(4-cell MSE가 논문값보다 0.00072 높고 MAE는 같음). pop LIF와 plain LIF의 비교는 사전 등록한 ±1 %p 규칙에서 대체로 "no clear difference"다. 그리고 이 결과 대부분은 fold당 seed 하나다. 지금 돌고 있는 295-run 연구(Neocortex readout × accumulation aux × {LIF, f-LIF, pop LIF})는 readout과 aux 축을 다룬다. 아래 ablation 축은 그 연구에 들어 있지 않다. [추론] reviewer 눈으로 보면 +0.13–0.18 %p는 seed 분산 안에 있을 가능성이 크다. 그래서 무엇보다 먼저 seed를 늘린 paired test가 필요하다. 그다음으로 pop LIF가 plain LIF와 동시에 다른 네 가지를 떼어 내야 한다. τ_s = 2보다 훨씬 긴 τ가 있다는 점, τ가 여러 개라는 점, DC gain이 2배라는 점, spike 때 빼는 양이 2배(θ 대 θ/τ)라는 점이다. 필요한 조건 대부분은 이미 있는 option(`--pop_taus`, `--neo_tau`, `--neo_reset`, 클래스의 `heterogeneous`)으로 만들 수 있어 보인다. 다만 K ≠ 4가 모든 경로에서 허용되는지와 `heterogeneous`가 CLI로 노출되어 있는지는 확인하지 않았다.

| 우선순위 | 실험 | 조건 | 무엇을 떼어 내나 | 닫힌 꼴 예측 [추론] | 본보기 [논문] |
|---|---|---|---|---|---|
| P1 | E1 multi-seed paired test | 세 task에서 fold당 seed 3–5개, 같은 data 순서. (fold, seed) 쌍으로 평균 ± std, paired t 또는 Wilcoxon, effect size. 사전 등록 ±규칙과 adoption bar 유지. 모든 표에 LIF, f-LIF, pop LIF 세 neuron | seed 우연 | — | SE-adLIF(20 run, p 값), DCLS(95 % t 구간), DF-SNN AC 요구 |
| P1 | E2 ablation ladder | (a) LIF τ = 2(현재). (b) 단일 synaptic filter τ ∈ {4, 8, 16, 32}, Σw = 2로 gain 맞춤. (c) 동질 τ = 8.53(`heterogeneous=False`, 코드에 있음). (d) 4 τ에 균일 w 고정(학습 안 함). (e) 학습 w(현재). (f) softplus로 부호 제약한 w. (g) 학습 τ(PLIF/DH-SNN 방식). (h) reset을 맞춘 LIF(`--neo_reset subtract`)와 입력 gain 2배 LIF | 긴 τ, 다양성, w 학습, gain, reset | (b)의 τ = 16/32가 (e)와 같으면 contribution은 "느린 synaptic filter"이지 다양성이 아님 | DH-SNN 고정·학습 비교와 1-분기 큰 초기값, Perez-Nieves 2×2 설계 |
| P1 | E3 K와 τ 범위 | K ∈ {1, 2, 4, 8}. grid {4..32}, {1, 2, …, 32}, {1, 4, 16, 64}, {4..128} | 방향 수, 빠른 member | conditioning상 N ≤ 24에서 K = 2 ≈ K = 4. 빠른 member는 근사 오차를 0.12에서 0.001로 줄임. 정확도도 움직이는지가 관건 | DH-SNN·PMSN·D-RF 분기 수 ablation(포화) |
| P2 | E4 token 축 합성 기억 과제 | 단서 token과 질의 token 사이 지연 d ∈ {1, 2, 4, 8, 16, 32, 64, 96}, 중간은 잡음 token. 작은 Neocortex 단독 모델과 전체 모델. LIF, f-LIF(α sweep, 느린 τ 포함), pop LIF, 단일 τ = 32. multi-timescale XOR를 unit 수준 음성 대조로 | 실제 기억 사용 | LIF는 d ≈ 4–5에서 무너짐(0.5^d). pop LIF는 d ≈ 3τ_max ≈ 96 근처에서 꺾임(q^96 = 0.047). f-LIF의 이점은 약 100–300 token 너머에서만 나타남 | DH-SNN XOR, TS-LIF 지연 10–50, TV-MCN STORE-RECALL, FRAC E.1 |
| P2 | E5 matched f-LIF baseline | 같은 코드 경로, α ∈ {0.3, 0.5, 0.7, 0.9, 1.0}, τ ∈ {2, 8}, 전체 기억. α = 1은 LIF와 정확히 같아야 함(코드 neutral limit). hyperparameter는 검증 split에서 선택 | 구현 차이, f-LIF에 불리한 τ | α = 1 run이 LIF와 같아야 f-LIF 이득이 구현 효과가 아님 | f-LIF의 α = 1 교란, DF-SNN의 matched GL 요구 |
| P2 | E6 같은 입력 대 분리 입력 | member마다 겹치지 않는 channel 부분집합(DH 방식) 또는 별도 projection | 입력별 timescale 결속 | 명제 7에 따라 분리 입력만 unit 수준 XOR를 풀 수 있음 | 선행 ablation 없음(새 실험) |
| P3 | E7 기제 해석 | task·층별 학습 w(부호, log w–log τ 기울기에서 얻는 β), kernel·주파수 응답 그림, gradient 대 lag, neuron별 순서·기억 대조(섞기, memoryless)를 seed 여러 개로 | 무엇을 쓰는가 | 현재 β ≈ 0.94–1.03, 즉 초기 prior 근처 | PLIF τ 궤적, TC-LIF 학습 후 parameter, DH-SNN 학습된 α |
| P3 | E8 비용 | 판정은 syops 에너지 그대로. 별도 표로 neuron 내부 연산·상태 수와 wall-clock | 숨은 비용 | T ≤ 24에서 pop LIF와 직접합 f-LIF의 neuron 연산은 같은 자릿수. 차이는 상태 크기에서 남 | f-LIF App. D.3(reviewer 요구), CLIF AC/MAC 분리 |
| P3 | E9 robustness | token 결손(TS-LIF), patch 길이 변경으로 token 수 이동(Perez-Nieves의 timescale 이동), spike 잡음 | 시간 척도 민감도 | 기하 grid는 척도 이동에 덜 민감할 것(Pedersen의 척도 공변성 논리) | TS-LIF 결손 10–80 %, Perez-Nieves, DH-SNN |
| P3 | E10 강한 temporal baseline | PLIF(단일 학습 τ), TC-LIF/TS-LIF, DH-LIF. ETT related work에는 SpikeLite | "LIF만 이겼다"는 비판 | — | f-LIF meta-review, DF-SNN reviewer S4nR |

순서에는 이유가 있다. [추론] E1–E3은 기존 runner에 flag 몇 개를 더하면 된다. 그리고 "pop LIF에만 있는 효과가 있는가"를 처음으로 가른다. E2에서 (b)의 단일 τ = 16 또는 32가 (e)와 같게 나오면, 논문의 주장은 "Neocortex에는 느린 synaptic filter가 필요하다"로 바뀐다. 이것도 결과이고, 그 경우 PLIF 같은 단순한 대안을 함께 보고해야 한다. (e)가 (b)·(c)·(d)를 seed 여러 개에서 앞서야 "timescale 다양성과 학습 혼합"을 주장할 수 있다. E4는 기억을 직접 보여 주는 유일한 실험이다. 지연 sweep에서 성능이 꺾이는 지점이 명제 2·4의 닫힌 꼴 예측과 맞으면, 이론과 실험이 한 그림에서 만난다. 노트들이 공통으로 가장 강한 검증 장치로 꼽은 것이 이것이다. E5는 논문에 f-LIF를 넣는 한 피할 수 없다. 특히 우리 f-LIF의 τ = 2가 11–24 token 창에서 f-LIF를 불리하게 만든다는 계산이 있으므로, τ를 바꾼 f-LIF가 빠지면 reviewer가 공정성을 문제 삼을 것이다. E10의 baseline 추가와 SpikeLite를 ETT baseline 표에 넣을지는 사용자 결정 사항이다. 프로젝트 규칙상 ETT baseline은 SpikF 논문의 SNN 행과 DNN 행이므로, 여기서는 related work 구분과 선택지로만 제안한다. 비용은 사용자 규칙대로 syops로 판정한다. 다만 f-LIF reviewer가 neuron 에너지를 요구해 App. D.3이 생겼으므로, neuron 내부 연산을 별도 표로 내면 같은 질문을 미리 막을 수 있다.

## 결론

이번 정리로 바뀐 이해는 이렇다. pop LIF의 수학은 fractional 미적분이 아니라 선형 시스템과 근사 이론의 언어로 써야 하고, 그 언어에서는 대부분이 짧고 정확하게 증명된다. f-LIF Theorem 2는 pop LIF가 넘어야 할 벽이 아니다. 우리가 "fractional"이라는 말을 쓰지 않는 이유로 인용하면 된다. 남는 질문은 hardware review가 말한 "정해진 창에서 허용 오차에 지수 몇 개가 드는가"뿐이다. 그 답은 정직하게 적으면 불리하다. 빠른 member가 없어 f-LIF를 근사하지 못한다. 대신 11–24 token 창에서는 pop LIF가 우리 f-LIF보다 과거를 약 10배 더 많이 들고 있다. 그래서 pop LIF의 이론적 이점은 "더 긴 기억"이 아니라 "plain LIF Neocortex가 3–4 token이면 잃는 과거를 sample 전체에 걸쳐 고정 비용으로 들고 다닌다"는 점이다. 명제 4의 gradient 경로가 이를 정확한 식으로 보여 준다.

이 판단이 맞다면 다음 결정은 성능표가 아니라 E2와 E4가 내린다. 학습된 w는 초기값(β ≈ 1의 log 균일 prior)에서 거의 움직이지 않았고, 네 member는 우리 token 수에서 두 방향 정도만 구분된다. 이 두 사실은 지금의 task가 timescale 다양성을 쓰지 않을 가능성을 강하게 가리킨다. 그렇다면 가장 유망한 contribution 줄기는 Sleep-EDF에서 보인 Neocortex의 순서·기억 강건성이다. 이를 seed를 늘린 사전 등록 실험으로 재현하고, 단일 긴 τ와 gain을 맞춘 대조군 앞에서도 살아남는지 확인해야 한다. 살아남으면 논문은 "Neocortex token 축에는 다중 timescale 기억 filter가 필요하고, pop LIF는 그것을 가장 싸게, 닫힌 꼴로 분석 가능하게 구현한 형태"라고 주장할 수 있다. 살아남지 못하면 "느린 τ 하나면 충분하다"가 결론이다. 어느 쪽이든 지금의 "LIF와 차이 없음"보다 방어하기 쉬운 결론이 된다.
