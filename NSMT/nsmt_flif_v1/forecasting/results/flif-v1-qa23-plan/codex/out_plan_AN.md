# 1. 판정

**수정 후 승인** — 기존 checkpoint에서 출발하는 AdamW 기반 SWA의 validation screen으로는 타당하다. 다만 평균 효과와 BN 재계산 효과의 혼입, ETT의 budget 및 validation 선택 편향, Spikformer(DE) 실행 경로 누락, 기존 결과 수집기와의 불일치를 사전 등록 전에 해결해야 한다.

# 2. 지적 목록

계획과 제공된 코드·탐침 출력, 원 논문 및 저자 공개 구현을 대조했다. 실제 qa21·qa22 결과 행, checkpoint, `/data` 링크 대상, 모델 정의와 ETT data provider는 입력에 없어 실물 확인이 필요한 사항을 구분했다.

## P1 — 결론·타당성을 바꾸는 문제

### P1-1. 현재 세 arm으로는 평균의 효과를 분리할 수 없다

**위치** 계획 §3:36–40, §5:51–55, §8:80–83. `train.py:77–80,143`, `train_forecast.py:121,179–191`, `probe/test_out.txt:2–10,59–62`.

현재 SWA는 BN을 재계산하고, SWA-last는 학습 도중 누적한 BN을 사용한다. 따라서 `SWA − SWA-last`에는 가중치 평균과 BN 통계 변경이 동시에 들어간다. 특히 SNN에서는 BN 변화가 발화율과 에너지까지 바꿀 수 있다.

**수정안.** 동일한 훈련 표본·배치 순서·난수로 BN을 재계산하는 연산을 \(R\)이라고 두고 다음 두 평가를 추가한다. 추가 optimizer 학습은 필요 없다.

| 평가 arm | 가중치 | BN |
|---|---|---|
| A0 | ŵ | 저장된 원본 |
| A0-BN | ŵ | 재계산 |
| SWA-last | \(w_K\) | 학습 중 누적된 원본 |
| SWA-last-BN | \(w_K\) | 재계산 |
| SWA | \(\bar w\) | 재계산 |

- 평균의 효과는 `SWA − SWA-last-BN`으로 평가한다.
- 재시작을 포함한 추가 학습 효과는 `SWA-last-BN − A0-BN`으로 평가한다.
- 시작점의 BN 재계산 효과는 `A0-BN − A0`으로 평가한다.
- 기존 `SWA − A0`는 전체 recipe의 주 판정으로 유지한다.

ETT에서 세 효과를 가산 분해하려면 각 차이를 동일한 A0 loss로 나눠야 한다. 서로 다른 분모의 상대 변화율은 합산할 수 없다.

일정 lr 자체의 효과까지 주장하려면 동일한 새 AdamW와 K를 쓰면서 다른 lr schedule을 적용한 대조가 추가로 필요하다. 이번 screen에서는 재시작·추가 학습·일정 lr을 묶인 효과로 한정해도 충분하다.

### P1-2. ETT의 B와 ŵ는 서로 다른 학습 시점을 가리킨다

**위치** 계획 §0:9, §1:21, §2:27–32, §9:91. `train_forecast.py:350–355,388–417`, `summarize_qa22.py:203–210`.

원 논문 §4.1의 budget은 모델별로 통상적인 SGD 학습이 수렴하는 데 필요한 epoch 수다. 개별 seed의 early stopping 종료 시점을 그대로 사용한다는 정의는 없다. [Izmailov 외, §3.2·4.1](https://auai.org/uai2018/proceedings/papers/313.pdf)

규칙 (b)의 `val_per_epoch=1`, patience 3, 상한 50에서 0부터 세는 최저점 epoch를 \(b\)라고 하면,

\[
N=\text{epochs\_run}=\min(b+4,50),\qquad
\text{ŵ의 학습량}=b+1.
\]

| best_epoch | epochs_run | K | 평균 모델 수 | ŵ에서 이어진 총 학습량 |
|---:|---:|---:|---:|---:|
| 0 | 4 | 1 | 2 | 2 epoch |
| 4 | 8 | 2 | 3 | 7 epoch |
| 8 | 12 | 3 | 4 | 12 epoch |

첫 행은 실제로 5 epoch의 학습 비용을 지출하고, 1 epoch 시점에서 다시 출발한 두 가중치의 중점을 평가하는 경우다. 상한에 도달한 run은 3회 연속 미개선조차 보장되지 않는다.

K=1도 수학적으로 유효한 평균이다. 다만 K=1–3에서는 시작점의 비중이 각각 50%, 33%, 25%이고, 원 논문에서 기대한 다수의 탐색 지점 평균과는 증거의 강도가 다르다.

**수정안.**

- `epochs_run`을 **기존 recipe의 실제 학습 비용에 대한 대리값**으로 정의한다.
- 현재 K 공식을 유지하면 결론을 run별 길이가 달라지는 추가 학습 정책의 효과로 제한한다.
- 모델 간 동일한 추가 학습량을 비교하려는 목적이면 셀별 공통 K를 사전 고정한다.
- 각 run의 \(b,N,K\), 실제 optimizer step 수, 시작점 대비 가중치 이동량을 보고한다. 짧은 K를 결과 확인 후 제외하지 않는다.

### P1-3. ETT의 validation 비교에는 checkpoint 선택 편향이 있다

**위치** 계획 §0:8–9, §2:27–29, §5:51–55. `train_forecast.py:375–412,424–425`.

A0는 동일 validation에서 여러 번 관측한 loss 중 최저값이다. SWA는 그 최저점에서 출발해 미리 정한 K의 종점을 한 번 평가한다. 또한 K 자체에 같은 validation의 early stopping 결과가 반영된다.

따라서 A0에 유리한 최저값 선택 효과가 있을 수 있고, SWA도 시작점과 길이를 통해 그 validation에 의존한다. 이 비교를 독립적인 일반화 성능 추정으로 해석할 수 없다.

**수정안.** 주 판정은 기존 규칙 (b)에 SWA를 추가했을 때의 validation screen으로 명명한다. SWA 구간에서 최저 validation snapshot을 다시 선택하지 않는다. 현재 validation을 재사용한다는 한계와 이후 별도 test 확인의 범위를 명시한다. 이미 반복 열람한 test에 대해서도 완전히 독립적인 확인이라고 주장하지 않는다.

### P1-4. 제공된 ETT runner로는 S2의 Spikformer(DE) 12개를 실행할 수 없다

**위치** 계획 §4:45–48, §8:74–84. `run_ett_dual.sh:130–152,212–242,259–269,304–308,340–344`.

`spkall_<n>`은 이전 `run_ett_mixer.sh`의 사용법 주석에 등장하지만 실제 `case $COND`에는 해당 분기가 없다. `COND=spkall_lif`는 241행의 `bad cond`로 종료된다.

또한 runner 기본값은 patience 10, VPE 4이고 DROP과 HWD는 미설정이다. qa22가 고정한 qa21 F 조건은 다음과 같다.

`PATIENCE=3 VPE=1 DROP=0.1 HWD=10 WDX=1 PE=0`, 입력 길이 96, epoch 상한 50.

근거는 `summarize_qa22.py:70–80,94`다.

**수정안.** qa21 Spikformer(DE)의 실제 runner, 원본 12행, config와 checkpoint를 먼저 확보한다. 원래 runner에 SWA 경로를 연결하거나 같은 모델 인자를 구성하는 전용 분기를 만들고, F와 SF 각각 12개 명령을 대조한다. 원본 SF run이 확보되지 않으면 S2의 수량과 의존성을 수정해야 한다.

### P1-5. 기존 출력 구조를 그대로 사용하면 SWA 판정값이 잘못 기록될 수 있다

**위치** 계획 §5:51–54, §8:75–84. `run_mitbih4.sh:296–328`, `run_ett_dual.sh:346–361`, `train_forecast.py:230–244,259–260,413–425`, `summarize_qa22.py:385–416`.

**MIT-BIH**

- runner는 `best_log_0.csv`의 마지막 epoch가 `EPOCHS-1`인지 검사한다.
- 기존 qa22 검사기는 0–29의 30행을 요구한다.
- SWA의 K=8 학습 로그를 그대로 넣으면 검사에 실패한다. 마지막 학습 epoch의 validation을 가져오면 \(w_K\)를 판정할 위험도 있다.

**ETT**

- 실제 RESULT에는 독립적인 `epochs_run` 필드가 없다. `best_epoch_val_epochs`의 세 번째 값이다.
- `final_test()`는 validation을 재계산하지 않고 `args.best_val_loss`를 CSV와 JSON에 기록한다.
- 원본 config 값을 물려받으면 SWA의 validation 열에 A0 값이 들어갈 수 있다. 설정하지 않으면 `nan`이 가능하다.
- runner는 추가로 `log/last/final+result.csv`와 `log/best_epoch.txt`를 읽는다.

**수정안.** SWA 전용 결과 수집 경로를 둔다. 최소한 `source_best_epoch`, `source_epochs_run`, `K`, `n_models`, `arm`, `val_f1_swa` 또는 `val_loss_swa`, 동일한 가중치에서 측정한 `total_fft_uJ`를 명시한다. 원본의 최저점 정보, SWA 구간 마지막 iterate, BN 재계산 후 평균 모델을 별도 필드로 보존한다.

기존 파일명을 유지하더라도 그 의미를 구분하는 스키마와 전용 검증기가 필요하다.

### P1-6. qa22 판정기의 수치 규칙은 재사용할 수 있지만 판정 대상과 검증 조건은 변경해야 한다

**위치** 계획 §5:50–55. `summarize_qa22.py:76–80,173–210,432–539`, `run_mitbih4.sh:116,194,203–204,293,328`.

계획의 label과 bar 수치는 qa22와 일치한다.

| 과제 | better | worse | bar |
|---|---|---|---|
| MIT-BIH | 평균 ≥ +0.5%p, 양수 ≥ 2/3 | 평균 ≤ −0.5%p, 음수 ≥ 2/3 | 평균 ≥ +0.1%p, 양수 ≥ 2/3 |
| ETT | R ≤ −1%, 음수 ≥ 8/12 | R ≥ +1%, 양수 ≥ 8/12 | R ≤ −0.5%, 음수 ≥ 7/12 |

다음 사항은 그대로 가져오면 안 된다.

- `screen()`의 설정은 `mit pe0`, `mit pe1`, `ett`로 고정돼 있다. 이번에는 `mit pe0`, `ett` 두 개다.
- 기존 비교 기준은 항상 F다. 이번에는 각 모델 자신의 A0가 분모·기준이어야 한다.
- MIT runner에서 SF는 `aux=0.1`, F는 `aux=0`이다. qa22의 `MIT_FIX['aux']='0'`을 공통 적용하면 SF가 거절된다. 실제 손실에 미치는 영향은 `train.py:95–104`의 `time_block` 분기를 확인해야 한다.
- 기존 검사기는 `rho_neo=None`을 거절한다. Neocortex가 없는 SF에 대해서는 실제 원본 출력에 맞는 검증 규칙이 필요하다.

**수정안.** 모델별로 두 설정에 다음 순서를 명시한다.

1. 어느 label이든 반올림 상자에서 불확정이면 `withheld`.
2. 어느 label이든 `worse`이면 `stop`.
3. 한 설정 이상에서 bar와 energy를 모두 확실히 충족하면 `pass`.
4. 충족한 설정이 없고 결합 조건이 불확정이면 `withheld`.
5. 나머지는 `stop`.

에너지가 확실히 초과하면 해당 설정은 bar가 불확정이어도 미달이다. 정확도 bar가 확실히 미달이면 에너지 경계 여부와 무관하게 미달이다. `bar_status()`의 이 동작까지 유지해야 한다.

누락·중복·SKIP·잘못된 원본·비유한 값·A0 gate 실패는 통계적 `withheld`와 구분해 **판정 없이 오류 종료**해야 한다.

### P1-7. 에너지 조건과 모델 상호작용의 해석이 불완전하다

**위치** 계획 §0:7–8, §5:52–55. `summarize_qa22.py:15–34,474–513`, `train_forecast.py:213–233,257–264`.

qa22의 energy는 단순 syops나 synapse 에너지 단독이 아니다.

\[
E=\operatorname{mean}_{i}
\frac{\text{total\_fft\_uJ}_{SWA,i}}
     {\text{total\_fft\_uJ}_{A0,i}}.
\]

설정별로 쌍의 비율을 평균하고, 인쇄값의 반올림 상자 전체에서 \(E\le1.5\)인지 판단한다. ETT 분모는 원래의 **best checkpoint**다.

SWA의 발화율·syops·neuron energy를 BN 재계산 후 다시 측정해야 한다. 이 조건은 test 입력에 대한 추론 비용 추정치이므로 추가 K epoch, BN pass, 보간 진단의 학습 비용은 별도 보고해야 한다.

상호작용도 과제별로 정의해야 한다.

- MIT-BIH는 \(d_F-d_{SF}\), 양수가 F에 유리하다.
- ETT는 같은 셀·seed의 \(r_F-r_{SF}\), 음수가 F에 유리하다.

F pass와 SF stop이라는 사실만으로 F 고유의 SWA 이득이 입증되지는 않는다. 모델별 K가 다르면 상호작용에는 추가 학습량 차이도 포함된다.

**수정안.** F 중심의 진출 결정은 연구 목적상 유지할 수 있다. 다만 F가 `withheld`일 때의 처리와 F pass·SF worse 또는 withheld일 때도 모든 모델에 적용할지 명시한다. 12쌍은 같은 시계열과 세 seed를 재사용한 기술적 screen 기준이며 독립 표본 12개의 유의성 검정으로 해석하지 않는다.

## P2 — 정확성·재현성 문제

### P2-1. Algorithm 1의 평균식은 맞지만 capture 단위와 실험 설정을 구분해야 한다

**위치** 계획 §0:9, §1:17–22, §2:27–33. `lit/swa_literature.md:19–53`.

원 논문을 대조한 결과는 다음과 같다. [UAI 2018 원문](https://auai.org/uai2018/proceedings/papers/313.pdf) · [arXiv v3 Appendix A.1](https://arxiv.org/pdf/1803.05407v3#page=11)

| 항목 | 감사 결과 |
|---|---|
| ŵ 포함 | Algorithm 1의 초기화와 첫 갱신식을 그대로 따르면 맞다. K회 갱신 후 K+1개 균등 평균이다. |
| 일정 lr에서 매 epoch capture | §3.2 본문과 §3.3 비용 설명에 부합한다. |
| `c=1` | §3.1은 iteration을 한 batch로 정의하므로 의사코드를 문자 그대로 읽으면 매 batch가 된다. 본문과의 단위 차이를 밝혀야 한다. |
| full-budget pretrained 시작 | §3.2에서 허용한다. ImageNet의 10 epoch 추가 학습 사례는 cyclical lr였다. |
| `ceil(0.25B)` | 0.25B 자체는 실험에 등장한다. 올림 규칙은 이번 계획의 선택이다. |
| float64 누적 | 합리적인 구현 선택이다. 논문이 요구한 정밀도는 아니다. |
| BN 재계산 | 논문과 부합한다. 구체적 통계 가중 방식은 별도 선택이다. |

저자 공개 구현은 `swa_n=0`에서 첫 수집 모델을 그대로 복사하고 이후 epoch 단위로 평균한다. 따라서 시작 직전 pretrained weight를 자동으로 포함하지 않는다. 계획은 Algorithm 1의 초기화를 채택했다고 명시하면 된다. [저자 공개 train.py](https://github.com/timgaripov/swa/blob/master/train.py#L131-L146)

MIT-BIH의 총량은 \(30+8=38\) epoch, 즉 약 1.267B이고 평균 모델 수는 9개다. 논문의 대표적인 0.75B 사전 학습 후 0.25B 평균 실험과 총비용이 다르다. §0의 “원 알고리즘을 그대로”라는 표현은 **원 논문에서 착안한 pretrained AdamW SWA 변형**으로 고치는 것이 정확하다.

### P2-2. 초기 lr의 0.1배는 가능한 사전 선택이지만 논문에서 도출된 권장값은 아니다

**위치** 계획 §1:22, §2:30–31, §7:71. `utils.py:220–246`, `train.py:261–284`, `run_mitbih4.sh:290–294`, `run_ett_dual.sh:243–247,328–344`.

Appendix A.1의 일정 lr 실험에서 0.1–0.5배라는 계산은 맞다. 다만 CIFAR SGD의 개별 실험값들이다. §4.3의 중간값 권고가 AdamW에서도 초기 lr의 0.1배를 뜻하지는 않는다.

특히 ETT는 Plateau가 실제로 lr을 낮추기 전에 종료될 수 있다. 그러면 0.1배는 그 run에서 사용한 최대·최소 lr 사이에도 들어가지 않는다.

[Sanyal 외 2023](https://arxiv.org/pdf/2306.03241#page=14)의 발산 사례는 학습 초기에 SWA를 적용한 경우다. 높은 lr에서 LAWA의 이득이 커졌다는 결과도 있다. 이를 후기 AdamW SWA에서 0.1배를 정당화하는 근거로 쓰기는 어렵다.

**수정안.** 초기 lr을 scheduler 생성 전 `make_adamw`의 각 group에 설정되는 base lr로 정의한다. runner 기본값을 가정하면 다음과 같다.

| 과제 | base lr | SWA lr |
|---|---:|---:|
| MIT-BIH | 0.01 | 0.001 |
| ETTh1 | 0.0005 | 0.00005 |
| ETTm1 | 0.001 | 0.0001 |

실제 값은 원본 config에서 확인한다. MIT의 `--max_lr 0.005`, warmup 시작값, 마지막에 출력된 lr과 구분한다. 0.1배는 탐색하지 않는 보수적인 단일 사전 선택으로 기록한다.

### P2-3. AdamW 재시작과 weight decay의 영향이 과소평가돼 있다

**위치** 계획 §2:31, §6:61, §7:71, §9:89. `utils.py:252–339`, `train.py:298–305`, `train_forecast.py:340–348,391–415`, `probe/test_out.txt:16`.

원본에는 optimizer state가 저장되지 않는다. 새 AdamW에서는 1차·2차 moment와 step counter가 초기화되고 bias correction도 다시 시작된다. 특히 K가 짧은 run에서는 이 전환 효과가 전체 구간에서 큰 비중을 차지할 수 있다.

[PyTorch 1.12 AdamW 구현](https://github.com/pytorch/pytorch/blob/v1.12.0/torch/optim/adamw.py)에 따르면 감쇠 인자는 step마다 \(1-\eta\lambda\)다. 0.1배가 되는 것은 동일한 초기 lr을 기준으로 한 step별 \(\eta\lambda\)다. 원본 종료 시점 대비나 전체 누적 감쇠량에 일률적으로 적용할 수 없다.

예를 들어 ETTm1 기본 lr과 `head_wd=10`이면 SWA head의 감쇠 인자는 0.999다. gradient 항을 제외하면 1,000 step 후 약 \(0.999^{1000}=0.368\)이다. 따라서 lr이 작아서 iterate가 거의 움직이지 않을 것이라는 예상은 약하다.

**수정안.**

- 기존 scheduler 생성·`step(0)`·warmup·Plateau·early stopping을 SWA 분기에서 모두 건너뛴다.
- 원본과 동일한 parameter grouping을 구성한 뒤 각 group의 lr만 한 번 변경한다.
- group별 lr, WD, 실제 step 수, 누적 감쇠 인자, 가중치 상대 이동량을 남긴다.
- bias와 BN 등 WD가 0인 group은 그대로 유지한다.

### P2-4. BN 재계산 절차에 실제 데이터 구성과 모드 제어가 더 필요하다

**위치** 계획 §2:33–34, §6:58–60. `dataloader.py:60–86,280–307,365–389`, `train_forecast.py:31,44,87–91,121,179–210,304–309`, `config.py:89–92,225–226`, `probe/test_out.txt:5–10,53–62`.

다음 사항을 사전 등록해야 한다.

| 점검 대상 | 확인 결과 및 수정안 |
|---|---|
| 사용 데이터 | MIT는 fold 0을 제외한 80% train subset만 사용한다. ETT도 train split만 사용한다. train+val은 금지한다. |
| MIT sampler | `sampling='None'`은 전체 subset을 사용하지만 `torch.randperm`으로 순서를 섞는다. validation sampler도 동일하다. |
| augmentation | MIT CSV 경로에는 transform이 전달되지 않는다. ETT는 `augmentation_ratio=0`이다. |
| 마지막 batch | MIT는 `drop_last=False`다. ETT는 외부 provider를 확인해야 한다. |
| momentum | `None`은 batch별 동일 가중이다. 작은 마지막 batch도 동일한 비중을 받는다. |
| dropout | ETT head dropout 0.1은 train 모드에서 활성화된다. 위치가 모든 BN 뒤라면 직접적인 BN 오염은 없으므로 실제 forward 순서를 확인한다. |
| neuron reset | batch 전후 `reset_net`을 유지하되 실제 모델의 자체 LIF 상태가 초기화되는지 확인한다. |
| BN 하위 클래스 | `isinstance(m, _BatchNorm)`으로 수집하고 `TailStatBN`의 실제 forward와 통계 갱신 방식을 확인한다. |

저자 공개 BN 구현은 batch 크기 \(b\)와 누적 표본 수 \(n\)에 따라 `momentum=b/(n+b)`를 사용한다. `momentum=None`은 PyTorch 1.12 방식이며 마지막 batch 크기가 다르면 두 방법의 결과가 달라진다. [저자 공개 utils.py](https://github.com/timgaripov/swa/blob/master/utils.py#L100-L127)

또한 두 runner는 `--neuron_all lif`를 사용한다. `config.py:225–226`의 설명상 자체 spikeDE neuron 경로이므로 SpikingJelly LIF 탐침 결과만으로 실제 모델의 reset을 입증할 수 없다.

**수정안.** `no_grad`, `model.train()`, 필요한 `train_mode='training'`, `reset_running_stats()`, 개별 momentum과 하위 모듈 mode 저장·복원을 명시한다. `track_running_stats`, 동결 BN, 재사용 BN, 실제 호출되지 않는 BN을 구분한다. `num_batches_tracked`는 모듈별 실제 갱신 횟수와 대조하고 통계의 유한성 및 비BN 상태 불변도 검사한다.

### P2-5. A0 gate는 두 과제 모두 구현 가능하지만 동일 계산 경로가 조건이다

**위치** 계획 §3:37, §6:62. `train.py:163–222,231–241,274–305`, `utils.py:342–347,725–749`, `train_forecast.py:195–210,388–425`.

| 과제 | 기준 weight | 저장된 비교값 | 재계산 경로 |
|---|---|---|---|
| MIT-BIH | `best+model.pt` | `best_log_0.csv` epoch 29의 `val_f1`, RESULT `val_f1` | `val_one_epoch()['f1']` |
| ETT | `checkpoint.pth` | `best_epoch.txt`, `final+result.csv`의 `weights=best` 행 `val_loss_best`, RESULT | `evaluate()['loss']` |

**MIT-BIH.** 기존 검증은 `model.eval()`을 호출하지만 `model.train_mode='testing'`은 주석이다. 직전 학습에서 지정한 `'training'`이 유지된다. `get_pred()`의 `topk`와 torcheval macro-F1 계산을 재사용해야 한다. sklearn의 별도 per-class F1 출력으로 대체하면 안 된다.

**ETT.** `evaluate()`는 `(out-y).double()` 후 각 batch의 절대오차 평균을 구하고 다시 batch 수로 나눈다. 전체 원소 기준 `mae`와 다를 수 있다. `final_test()`가 복사한 저장값 자체를 재계산 결과로 사용하면 gate가 무의미하다.

두 과제 모두 원본 BN을 유지한 strict load, 첫 batch 전 reset, 동일한 precision과 데이터 구성에서 `:.6f` 문자열을 비교한다. 특히 ETT의 validation shuffle·`drop_last`가 불명확하다. 제외되는 표본이나 마지막 batch 구성이 바뀐다면 단순 재시드만으로 일치하지 않을 수 있다.

불일치 시 해당 run의 SWA 학습 전에 중단하고 원인을 확인한다. 사후에 허용 오차를 넓히지 않는다.

### P2-6. seed 사용 규칙은 학습·검증·BN·진단으로 분리해야 한다

**위치** 계획 §2:33–34, §6:64, §8:79. `config.py:19–39`, `train.py:274–279`, `dataloader.py:305–307,381–386`, `train_forecast.py:276–281,348,372–388`.

MIT는 매 epoch마다 동일한 seed로 초기화한다. 따라서 sampler 순서가 반복되고 stochastic 연산의 다양성도 줄어들 수 있다. 기존 recipe 재현을 위해 유지하는 것은 합리적이지만 SWA 탐색에 대한 한계로 남겨야 한다.

ETT는 학습 루프 시작 전에 재시드하고 매 epoch마다 초기화하지 않는다. SWA에서 MIT 방식을 공통 적용하면 기존 ETT 난수 정책이 바뀐다.

또한 MIT의 `worker_init_fn=np.random.seed(42)`는 함수를 전달하지 않고 즉시 호출한 반환값 `None`을 전달한다.

**수정안.** 원본과 같은 과제별 재시드 정책을 유지한다. A0 gate, 각 BN pass, 보간점 검증, 추가 진단이 다음 학습 batch의 RNG를 소비하지 않도록 분리한다. 동일 seed의 BN 비교는 동일한 표본 순서와 batch 경계를 사용하도록 고정한다.

ETT의 재시작 난수도 명시한다. 원본 optimizer와 RNG state를 저장하지 않았으므로 원래 궤적의 연속 재개는 보장할 수 없다.

### P2-7. config 전체 일치 규칙은 현행 저장 방식에서 실패한다

**위치** 계획 §6:62–63, §8:74–79. `config.py:66,173,334–337,494–550`, `train.py:247–249`, `train_forecast.py:269–276,310–313,414–415`, `summarize_qa22.py:315–341`.

- MIT 저장 config의 키는 `epochs`가 아니라 `epoch`다.
- 저장 config에는 `date`, `device`, `model_params`가 포함된다.
- ETT에는 `best_epoch`, `best_val_loss`, `epochs_run`이 학습 종료 후 추가된다.
- qa21에는 qa22에서 추가한 `neo_mtq`가 없다. qa22 검사기도 이를 별도 허용한다.
- ETT 전용 인자는 공통 config 설정 후 병합한다.

**수정안.** 원본 입력 설정, 실행 메타데이터, 학습 결과, SWA 설정을 분리한다. 버전 차이는 `neo_mtq` 누락을 `'none'`으로 해석하는 등 확인된 항목만 허용한다. 데이터 경로는 무조건 제외하지 말고 파일 해시와 실제 데이터 동일성을 확인한다. 모델 구조와 학습 인자, seed, validation 설정의 예상하지 못한 차이는 중단 사유로 둔다.

### P2-8. checkpoint 출처와 `/data` symlink 검증이 빠졌다

**위치** 계획 §4:45–48, §8:75. `summarize_qa22.py:68–78,214–224,264–310,375–377`.

제공된 qa22 검사기의 `QA21_ROWS`는 빈 사전이고, 구조상 F 12행만 기대한다. 실제 사전 등록본의 핀이 채워졌는지는 제공본으로 확인할 수 없다.

기존 링크 검사는 신규 run 폴더와 일부 로그를 대상으로 한다. 개별 checkpoint 또는 `model_state`가 `/data`로 연결돼 있는지, 그 대상이 올바른 weight인지까지 검증하지 않는다.

**수정안.**

- S2 원본 24개, S1에서 생성한 3개, qa22 F 3개에 대해 원본 RESULT 행·config·weight·데이터의 해시를 고정한다.
- checkpoint의 논리 경로와 실제 해석된 경로, 링크 대상의 존재·읽기 가능 여부를 확인한다.
- 원본에 허용한 `/data` 링크와 신규 출력 경로 검사를 구별한다.
- 원본과 출력의 실경로 중복, 다른 run의 checkpoint 재사용, 끊어진 링크를 거절한다.

실행 순서는 S1과 S2의 독립 진행이 가능하다. S2는 양쪽 모델의 qa21 원본이 검증된 뒤 시작하고, S3는 **S1 완료와 qa22 F 세 run 완료가 모두 필요**하다. seed 42의 G1 및 7·2026의 qa22v 매핑은 `summarize_qa22.py:525–529`와 일치한다.

### P2-9. 기본 경로 불변과 test 열 비열람을 보장할 장치가 부족하다

**위치** 계획 §0:8, §6:63, §8:73–84. `config.py:494–550`, `utils.py:701–711,743–749`, `run_mitbih4.sh:283–298,328`, `run_ett_dual.sh:335–361`, `train_forecast.py:244`.

새 argparse 옵션에 일반 기본값을 넣으면 SWA를 사용하지 않아도 `logargs.txt`와 `config.pt`에 새 키가 추가된다. 기존 명령 문자열만 비교해서는 이를 검출하지 못한다.

또한 `Config.load_args()`는 저장 경로를 원본 run으로 되돌린다. `EpochLog`는 기존 CSV에 append하고 runner는 조건에 맞는 최신 폴더를 선택한다. 경로 격리가 불완전하면 원본 오염이나 이전 결과의 오인식이 가능하다.

두 runner의 최종 `tee`는 test 성능이 들어 있는 RESULT 전체를 표준 출력에 노출한다.

**수정안.**

- SWA 미사용 시 신규 키 자체가 기존 config와 로그에 나타나지 않도록 한다.
- SWA 전용 고유 출력 폴더를 만들고 기존 폴더 재사용을 거절한다. 입력 config와 출력 경로를 분리한다.
- 기본 경로 회귀 시험에 명령, config 키, 로그 필드, checkpoint 의미, 수치 결과를 모두 포함한다.
- test 성능이 들어 있는 stdout·raw·CSV·JSON을 판정 전 열람 경로에서 격리한다. 사람이 보는 출력에는 validation과 등록된 energy만 허용한다.

### P2-10. 평균 정확성과 BN smoke의 합격 기준이 충분하지 않다

**위치** 계획 §6:58–65. `probe/test_swa_utils_112.py:12–38,69–94,129–132`, `probe/test_out.txt:2–10,53–62`.

K=1만 시험하면 매번 두 모델을 절반씩 섞는 잘못된 누적 구현도 통과한다. 또한 `state_dict()`의 참조를 독립 snapshot으로 착각하면 offline 평균 검증도 잘못될 수 있다.

**수정안.**

- K=1과 K≥2의 서로 다른 snapshot을 시험하고 실제 MIT 길이 K=8도 단위 시험에 포함한다.
- ŵ를 독립 복제해 초기 평균에 넣고, 매 capture에서 별도 복사본을 저장한다.
- BN affine parameter를 포함한 대상 parameter를 이름·shape 기준으로 평균하고 running 통계, 정수 counter, neuron state는 제외한다.
- float64 offline 평균과 누적 평균을 비교하고 모델 dtype 복원 및 저장 후 재로딩까지 확인한다.
- SWA 계산 과정에서 원본 \(w_K\)와 A0가 변하지 않았는지 검사한다.

BN의 “reset 없이 돌린 결과와 다름”은 모든 실제 모델에서 성립해야 하는 합격 조건이 아니다. 자체 neuron이 batch 상태를 보존하지 않으면 같은 결과가 정상일 수 있다. 상태가 확실히 남는 별도 예제와 실제 모델에서 reset 후 깨끗한 초기 상태와 일치하는지를 시험하는 방식이 적절하다.

제공된 탐침 스크립트는 T7f에서 끝나므로 출력의 T7g·T8·T9는 현재 제공된 스크립트만으로 재현할 수 없다.

### P2-11. 같은 basin 진단과 사전 예상을 과도하게 해석하지 않아야 한다

**위치** 계획 §6:64, §7:67–71, §9:87–90. `lit/swa_literature.md:74–78,90–92,104–107,187,193–198,223`.

- **보간 진단** — \(t=0\)에서 BN을 다시 계산하면 A0-BN이다. 원래 A0와 동일하다고 가정할 수 없다. 한 seed의 ŵ↔SWA 선분 11점은 전체 snapshot이 한 basin에 있거나 평균 모델이 더 평평하다는 증명이 아니다. 가능하면 ŵ↔\(w_K\)도 점검하고 동일한 BN 조건에서 train loss와 validation 지표의 장벽을 보고한다.
- **예상 P1** — [Kaddour 외 2022](https://arxiv.org/pdf/2202.00661)는 주로 기존 궤적을 직접 평균했다. ViT 실험은 SGD이며 AdamW 별도 실험은 ResNet-34 한 seed에서 SWA +0.57%p였다. 현재 SNN·AdamW 재시작 설정에 대한 직접적인 예측 근거는 약하다.
- **예상 P2** — [ReNF의 EMA 실험](https://arxiv.org/pdf/2509.25914v6#page=23)은 MLP, Adam, EMA 기반 early stopping을 사용한다. 해당 MSE 개선으로 이번 SWA validation L1의 부호를 예측하는 근거는 약하다.
- **예상 P3·P4** — 두 모델의 동일 label은 탐색적 예상으로 둘 수 있다. “0 근처”는 과제별 단위와 허용폭을 사전에 정하거나 정량 판정에서 제외한다. 가중치 상대 거리와 발화율 변화를 함께 보고한다.

## P3 — 서술·문헌 정정

### P3-1. 선행연구 부재에 관한 문헌 노트의 표현이 너무 강하다

**위치** 계획 §9:87–88. `lit/swa_literature.md:116–121,229`.

계획이 직접적인 SNN SWA 연구를 찾지 못했다고 한정한 것은 적절하다. 반면 노트의 EMA 적용 사례까지 찾지 못했다는 조사 결과는 보완할 수 있다.

2025년 [Hybrid Attention Spike Transformer, Table 1](https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/csy2.70010)은 Spiking Transformer 학습에 AdamW와 model EMA를 사용하고 decay 0.99996을 명시한다. 균등 평균 SWA의 효과를 검증한 사례로 해석할 근거는 없다.

노트 229행의 선행연구 부재 단정은 검색 범위에서 직접적인 SWA 결과를 확인하지 못했다는 수준으로 제한한다.

### P3-2. hard spike에 관한 이론적 한계를 더 정확히 기술해야 한다

**위치** 계획 §9:87. `lit/swa_literature.md:187`, `config.py:239–241`, `train_forecast.py:304–308`.

원 논문 §3.5의 연속 2회 미분 가능성과 가까운 가중치라는 가정을 확인한 것은 맞다. 다만 노트에서 고정 입력에 대한 전체 네트워크 출력이 가중치의 구간별 상수 함수라고 일반화한 것은 지나치다. 실수값 membrane query와 선형 head 등의 연속 경로가 있다.

**수정안.** hard threshold 때문에 원 논문의 매끄러움 가정을 일반적으로 보장할 수 없으며, 실제 평균 모델의 성능과 발화 변화를 경험적으로 확인한다고 기술한다.

### P3-3. MIT-BIH 정정 및 인용 경로

**위치** 계획 §0:10–15, §1:17. `dataloader.py:371–389`, `train.py:231–241`.

VAL=1의 fold 0 validation 정정은 맞다. 다만 코드가 직접 보장하는 사실은 환자 분리를 수행하지 않는다는 점이다. 실제 동일 환자 중복을 확정하려면 환자 식별 자료가 필요하다.

또한 계획의 `lit/swa.md`는 제공된 파일명 `lit/swa_literature.md`로 통일한다. 원 논문의 반복 횟수도 엄밀하게는 3 runs로 표현하는 것이 좋다.

# 3. 계획이 맞게 한 것

- Algorithm 1의 초기화와 갱신식에 따라 ŵ를 포함한 균등 평균을 선택했다.
- 일정 lr에서 epoch 끝마다 수집하고 최종 평균 모델의 BN을 다시 계산한다.
- MIT-BIH의 VAL=1과 마지막 epoch weight, ETT의 최저 validation checkpoint를 정확히 구분했다.
- 기존 scheduler와의 충돌을 피하고 SNN의 상태 초기화를 별도로 고려했다.
- F와 Spikformer(DE)에 동일한 SWA 절차를 적용하고 seed별 짝 비교를 계획했다.
- qa22의 label·bar 수치, 정확한 유리수 계산, 반올림 불확실성 처리와 validation 단계의 별도 판정을 유지했다.
- 단일 K·lr 정책을 미리 고정하고 test 단계 진출을 별도 등록하도록 했다.

**최종적으로 기존 33개 run의 기본 틀은 유지할 수 있다.** S2 원본과 실행 경로를 확보하고, BN 대조 두 개를 추가하며, SWA 전용 결과 수집·판정 규칙을 확정하는 것이 승인 조건이다. 이때 주 결론은 기존 checkpoint에 추가 학습과 평균을 적용한 전체 recipe의 효과로 한정하는 것이 타당하다.

읽기 전용으로 감사했으며 파일 수정·생성·append 및 학습·실험 실행은 하지 않았다.