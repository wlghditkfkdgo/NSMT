고친 뒤 승인

E18의 핵심인 **prefix → Neocortex state → 최근 token의 query** 경로는 의도대로 구현됐습니다. P32(patch 32 / stride 32)의 비교 구성도 유지할 만합니다. 다만 D83의 smoke에서 실제로 발견된 퇴화 징후, MIT-BIH 판정에 사용되는 test 정보, checkpoint 검증 누락을 해결하기 전에는 79 run을 시작하지 않는 편이 좋겠습니다.

아래에서 D는 Spikformer(DE), F는 population Leaky Integrate-and-Fire(LIF)의 membrane potential을 query에 사용하는 모델입니다. HU는 history utility, BN은 Batch Normalization, MSE는 mean squared error, MAE는 mean absolute error입니다.

## P1 — 실행 전 반드시 고칠 것

### 1. D83이 smoke에서 최근 평균을 그대로 예측하는 수준으로 퇴화했다

**근거** — `smoke_results.txt:2,11`, `forecast_wrap.py:160–166,264–272`, `model.py:200–222,385–392`, `forecasting/data_provider/data_loader.py:54–68,92–106`

이번 감사에서 가장 중요한 발견입니다. ETTh2 원본 CSV를 읽어 기존 전처리와 test 구간을 적용하고, 각 channel의 최근 96개 평균을 미래 96개 전체에 반복하는 단순 예측을 재계산했습니다.

| 예측 | MSE | MAE |
|---|---:|---:|
| 최근 96개 평균 반복 | 0.35298397154 | 0.38721589214 |
| D83 smoke best | 0.352984 | 0.387216 |
| D83 smoke last | 0.352984 | 0.387216 |
| D24 smoke best | 0.287524 | 0.334430 |

**D83의 best와 last가 모두 단순 평균 예측과 출력 여섯 자리까지 일치합니다.** D83의 `rho_hippo`는 0.000569로 D24의 0.054761보다 약 96배 작습니다. 이 지표는 hippocampus 전체의 집계이므로 마지막 24 token의 활성을 보장하지 않습니다.

현재 bias 없는 head에서 최근 token의 최종 spike가 사라지면 정규화를 되돌린 출력은 최근 평균이 됩니다. 관측 결과와 일치하는 경로입니다.

또한 학습 구간에서 최근 창 정규화가 만드는 prefix 크기를 재계산했습니다.

| 항목 | 재계산 결과 |
|---|---:|
| 학습 창 × channel | 57,463 |
| 최근 96개가 상수인 경우 | 3,164 |
| prefix의 최대 절댓값이 100을 넘는 경우 | 917 |
| 정규화된 prefix 최대 절댓값 | 약 1,175.90 |
| prefix의 root mean square | 61.81 |
| 최근 구간의 root mean square | 0.972 |

prefix 원소 중 절댓값이 100을 넘는 약 0.64%가 prefix 제곱합의 약 99.43%를 차지합니다. D83의 encoding BN은 이를 최근 token과 함께 통계에 넣습니다. F의 `TailStatBN`은 직접적인 통계 혼합을 막지만 큰 입력이 neuron state에 미치는 영향은 남습니다.

정규화가 퇴화의 원인이라고 확정할 수는 없습니다. 1 epoch 결과로 100 epoch의 실패를 예측할 수도 없습니다. 그러나 현재 규칙은 이런 퇴화를 그대로 stage A 실패로 해석하여 연구 방향을 바꿀 수 있습니다.

**수정안**

- 30 run 구성은 유지합니다.
- 실제 prefix를 읽는 D83·F·L·FS에 공통으로 적용할 크기 제한을 사전에 정하십시오. 한 가지 근거 있는 후보는 최근 창 자체의 정규화 값 상한인 \(\sqrt{96-1}\simeq9.747\)로 prefix만 clipping하는 방법입니다. 최적값이라는 근거는 없으며 학습 prefix 원소의 약 1.73%가 영향을 받습니다.
- 서로 다른 학습 batch에 상수 창과 극단적인 prefix를 포함시켜 보정하고, 별도 validation batch에서 최근 24 token의 마지막 활성, 정규화를 되돌리기 전 head 출력, 최근 평균 예측과의 차이를 검사하십시오.
- 정규화를 유지하는 경우에도 **퇴화 시 `stage A invalid — recipe failure`로 보류하는 규칙**을 등록하십시오. 해당 seed를 임의로 빼거나 다른 dataset으로 바꾸지 않습니다.
- 0절과 8절에 이번 smoke 관찰과 test 점수를 이미 확인했다는 사실을 기록하십시오.

### 2. MIT-BIH의 효율 판정에 test 입력에서 측정한 energy가 들어간다

**근거** — `entry_prereg.md:76,104–108,200`, `classification/test.py:144,212–215,248–270`, `classification/scripts/run_mitbih4.sh:290–314`, `summarize_qa17.py:604–624,720–730`

마지막 epoch의 validation macro-F1을 비교하는 것은 맞습니다. 하지만 `syn_energy_uJ`는 test loader에서 측정됩니다. 판정기는 이 값을 효율 기준, 채택 기준, 반올림 보류에 사용합니다.

따라서 test 입력의 firing rate가 이후 `VAL=0` 확인 실험으로 넘어갈지에 영향을 줍니다. test label의 분류 점수를 직접 순위에 사용하는 문제와는 구별해야 합니다.

**수정안**

1. 권장안은 새 조건과 저장된 F 11 token bias 끔 조건 모두 fold 0에서 energy를 다시 산출하여 판정하는 것입니다.
2. 79 run과 기존 저장 행을 그대로 유지하려면 `validation macro-F1 + test 입력 기반 추정 energy`의 혼합 판정이라고 명시하십시오. 76행의 “test file은 점수만 남기고 쓰지 않는다”는 삭제해야 합니다.
3. 독립된 validation 판정이 중요하다면 이번 단계에서는 test energy를 보고만 하고 진행 여부에서 제외하는 방법도 있습니다.

`classification/train.py:231–241,274–317`을 보면 이후 `VAL=0`도 test를 epoch별 평가에 사용하는 기존 절차입니다. 이를 완전히 미열람인 test 확인으로 설명하면 안 됩니다.

### 3. ETT의 주 지표를 실제로 산출한 checkpoint가 없어도 판정기를 통과한다

**근거** — `train_forecast.py:295,323–325,343–368`, `summarize_qa17.py:442–464,545–554,681–686`, `entry_prereg.md:112`

ETT에서 파일의 실제 역할은 다음과 같습니다.

| 파일 | 실제 의미 | 현재 판정기 |
|---|---|---|
| `model_state/checkpoint.pth` | validation best, 주 test 지표 산출 | 검사 안 함 |
| `model_state/best+model.pt` | 마지막 epoch | 존재 검사 및 SHA-256 |
| `model_state/config.pt` | 설정과 best 정보 | 검사 |

이름 때문에 혼동하기 쉽습니다. 현재는 `checkpoint.pth`가 유실되어도 79 run 판정이 성공할 수 있습니다.

**수정안** — ETT의 gate와 새 run 모두 두 weight 파일의 존재, 비어 있지 않음, symlink 여부를 검사하고 SHA-256을 각각 기록하십시오. MIT-BIH는 마지막 epoch가 판정 대상이므로 현재 파일 선택이 맞습니다.

추가로 `raw.txt`의 주 지표와 `log/final+result.csv`, 마지막 지표와 `log/last/final+result.csv`를 대조하면 올바른 config에 다른 측정값이 붙는 오류도 막을 수 있습니다.

### 4. 반올림 보류가 실용성·순서 의존 문구에 전달되지 않는다

**근거** — `summarize_qa17.py:584–601,635–666,695–698,738–747,764,789`, `entry_prereg.md:93–99,108,142`

주 E18 label의 보류 우선순위는 맞습니다. 문제는 파생 문구입니다.

- F−FR이 반올림 경계여도 `practicality`에는 명목상의 `pass`가 출력됩니다.
- F−FS가 반올림 경계이면 `order sensitivity not shown`으로 출력됩니다. 보류가 실패와 같은 문장으로 바뀝니다.
- Markdown에서 경계 표시가 마지막 표 구분자 밖에 붙습니다.
- 등록한 “두 판독 결과를 함께 보고”는 구현되지 않았습니다. 현재는 바뀐 항목의 이름만 남깁니다.

예를 들어 세 seed가 모두 다음 값이면 문제가 발생합니다.

| 지표 | F | FR |
|---|---:|---:|
| MSE | 0.290000 | 0.300000 |
| MAE | 0.329000 | 0.330000 |
| energy | 10 | 10 |

R은 −3.33%이고 명목상 채택 기준은 통과합니다. 하지만 MAE 차이가 정확히 0.001이므로 네 모서리 검사에서 채택 판정이 뒤집힙니다. E18은 보류되면서 실용성은 `pass`로 남습니다.

**수정안** — `order`, `practicality` 모두 `wh(c)`를 먼저 검사하십시오. 반올림 결과에는 명목값과 가능한 판정 집합을 저장하고 Markdown에 독립된 `rounding` 열을 넣으십시오. 4절 채점에서도 해당 항목을 제외해야 합니다.

### 5. 4절 사전 예상의 채점 규칙이 아직 하나로 결정되지 않는다

**근거** — `entry_prereg.md:117–142`

실행 후 해석 선택이 남는 부분입니다.

- C3, MIT E3·E4는 효율 예상이 비어 있지만 142행은 효율까지 맞아야 정답이라고 합니다.
- E18에는 효율 판정 자체가 없습니다.
- `|R| < 1%`와 “끝점 포함”이 충돌합니다.
- label은 문장 전체 일치를 요구하면서 예상에는 `…`가 있습니다.
- F·D 동시 예상과 MIT bias 끔·켬 동시 예상의 채점 단위가 불분명합니다.

**수정안** — 평균 14개, 방향 13개, 비교 판정 14개, 묶어서 채점하는 label 4개로 고정하는 방법을 권합니다. 효율 동시 채점은 명시적으로 예상한 C1·C2·E1·E2에만 적용하고, `<`는 열린 구간으로 유지하십시오. label은 고정된 식별자 또는 완전한 문자열로 등록하십시오. 보류 항목은 분모에서 제외하고 개수를 별도 보고합니다.

---

## P2 — 고치는 편이 좋은 것

### 6. Stage A의 해석 범위를 좁히고 초기 난수 설명을 정정해야 한다

**근거** — `entry_prereg.md:30,61,90–98,190`, `classification/layers.py:194,207–210,250–276,283–295`, `train_forecast.py:292`

D83의 relative position bias parameter가 D24보다 944개 많은 계산은 맞습니다. 그러나 해당 table은 `torch.zeros`, 위치 index는 `torch.arange`로 생성됩니다. **이 차이로 초기 난수 소비가 달라진다는 설명은 근거가 없습니다.** 학습 직전 seed도 다시 설정합니다.

공통 parameter 초기값과 random number generator(RNG) 상태를 D24·D83 사이에서 직접 대조하면 됩니다.

더 중요한 교란은 다음과 같습니다.

- D83의 encoding과 attention 내부 BN이 83 token을 함께 봅니다.
- softmax 없는 attention의 합산 길이가 달라집니다.
- prefix 마지막 patch 시작점 232에서 최근 첫 patch 시작점 240으로 넘어갑니다. 이 경계만 실제 간격이 8인데 relative index는 한 칸입니다.
- D83은 더 큰 relative table을 학습합니다.

D83의 전체 BN은 긴 입력 모델의 통상적인 구현으로 허용할 수 있습니다. 다만 최근 입력에 같은 표현을 유지하면서 과거 접근 권한만 바꾼 대조라고 해석하기는 어렵습니다.

**수정안** — A의 질문을 “등록한 Spikformer(DE) 학습 설정에서 긴 입력이 성능을 개선하는가”로 제한하십시오. A 실패에서 dataset에 유용한 과거가 없다는 결론을 내리지 마십시오. P1-1의 퇴화 보류 규칙과 함께 적용해야 합니다.

### 7. HU는 선별 기준으로 충분하지만 관련 있는 과거의 내용과 순서까지 입증하지는 못한다

**근거** — `entry_prereg.md:31–34,52–59,91–98,191–194`, `model.py:1623–1627`

F의 세 대조는 각각 의미가 있습니다.

| 비교 | 통제하는 요소 |
|---|---|
| F−FR, boundary reset | 경계를 넘는 state의 유용성 |
| F−P, memoryless + position table | 최근 위치 표현으로 설명 가능한 개선 |
| F−FC, content-free prefix | step 수와 입력 내용의 차이 |

세 비교 모두 3/3 seed와 R ≤ −1%를 요구하는 것은 보수적인 선별로 합리적입니다. 비교들이 하나의 F를 공유하므로 독립적인 증거 세 개로 세면 안 됩니다.

추가 대조의 우선순위는 다음과 같습니다.

- **관련 없는 실제 prefix**가 가장 가치 있습니다. FC의 0과 실제 prefix는 입력 분포 자체가 다릅니다. 이후 확장에서 시간적 관련성을 끊되 분포를 유지하는 대조를 권합니다. 미래 정보가 섞이지 않게 split과 시점을 제한해야 합니다.
- **F + position table**은 두 정보의 상보성을 주장할 때 필요합니다. 이번 첫 관문의 필수 조건까지는 아닙니다.
- F가 FS(shuffled prefix)를 이겨도 shuffle 자체가 손해를 준 결과일 수 있습니다. HU 통과 후에 과거 순서의 유용성을 해석하십시오.

또한 L(late additive fusion)은 별도로 훈련되고 추가 BN parameter 128개가 있습니다. “같은 state를 다른 곳에 넣었다”는 표현은 계산 구조에 한정하십시오. `F−FR`과 `L−LR`의 개선량 차이도 공통 척도로 보고하면 direct query의 기여를 더 명확히 볼 수 있습니다.

### 8. `cfg_problems`가 best epoch 정보와 경로를 완전히 검증하지 않는다

**근거** — `summarize_qa17.py:251–254,362–439,794–800`, `train_forecast.py:303–304,359–365`

`best_epoch_val_epochs`의 네 부분 중 현재 config와 대조하는 것은 첫째와 셋째뿐입니다. 따라서 config까지 함께 변조하면 `999:4.200000:0:0/0` 같은 값도 관련 검사를 통과할 수 있습니다. 별도 `val_loss_best`와 config의 정상적인 loss가 일치해도 가운데 loss 불일치를 잡지 못합니다.

**수정안**

- `0 ≤ best_epoch < epochs_run ≤ 등록 epoch`를 강제합니다.
- 두 번째 loss와 `val_loss_best`의 여섯 자리 출력을 대조합니다. 현재 `best_val_loss`와의 반올림 허용폭은 적절합니다.
- 마지막 step은 실제 batch 수와 `ceil(n_steps × j / 4)`의 허용 위치를 검사합니다. E18은 129 step, 일반 ETTh2는 133·123, ETTm2는 538·528입니다.
- `best_epoch.txt`, `val_inner.csv`와도 대조합니다.

추가로 ETT `root_path`는 문자열 끝만 맞으면 통과합니다. 다른 checkout의 동명 dataset도 가능합니다. 예상 경로와 실제 경로를 모두 `realpath`로 해석해 대조하거나 등록한 CSV hash를 강제하십시오.

`same()`은 tuple과 list를 같은 것으로 인정하고 manifest 생성 단계에서 이를 구분하지 않습니다. 112행의 “모든 type이 같다”는 설명을 수정하거나 직렬화 때 구분해야 합니다. `expect_cfg`에도 기본 `token_step`, `token_pad`, `head_wd`, `hippo_xattn_mode`, `val_per_epoch`를 명시하면 manifest와 runner가 함께 잘못 바뀌는 경우를 더 잘 잡습니다.

### 9. build 보정은 개선됐지만 `spike > 0`만으로는 충분하지 않다

**근거** — `check_qa17_build.py:54–95,159–160,199,215–232,335–345,364–402`, `entry_prereg.md:4–8,145–151`

`momentum=None`으로 running 통계를 재구성한 뒤 F·L·FS·D83의 출력이 prefix에 따라 달라지는 것을 확인한 e3는 의미가 있습니다. 각각 최대 차이 0.249·0.290·0.246·0.132는 경로가 살아 있다는 증거입니다.

다만 다음 한계가 있습니다.

- 같은 ETT 8개 또는 MIT-BIH 16개 입력을 20회 반복합니다. 서로 다른 20개 batch의 통계가 아닙니다.
- 측정 지점은 hippocampus encoding입니다. D83에서 prefix만 spike를 내도 통과합니다.
- ETT probe의 정규화된 prefix 최대 절댓값은 약 5.48입니다. P1-1의 큰 입력을 전혀 대표하지 못합니다.
- e1은 optimizer 생성까지 도달하지만 parameter group을 명시적으로 비교하지 않습니다. 146행의 해당 표현은 과합니다.
- e2는 FR만 입력 96 모델과 비교하고 `.b` buffer 전체를 제외합니다. 처음 24개를 직접 대조할 수 있습니다.
- e4는 D24의 relative table이 비어 있어도 `all([])`로 통과할 여지가 있습니다. 정확히 `(165,8)`, `(47,8)`, `(24,1,1,64)`인지 검사하십시오.
- e5는 prefix 쪽 출력 공식과 `num_batches_tracked`를 직접 검증하지 않습니다.

**수정안** — 독립 학습 batch로 보정하고 별도 probe에서 최근 token의 최종 spike와 정규화된 head 출력이 입력 변화에 반응하도록 양성 대조를 추가하십시오. e1의 MIT-BIH 11 token도 gate와 같은 `VAL=1`을 명시하십시오. 현재 e1의 11 token은 기본값 `VAL=0`, 6 token은 `VAL=1`입니다.

### 10. 판정기 시험과 명령줄 점검기에 실제 누락이 있다

**근거** — `test_summarize_qa17.py:193–208,325–366,371–421`, `judge_test_output.txt:1–24`, `check_qa17_cmd.sh:20–21,125–148,230–258`, `check_qa17_build.py:271–272,313–314`

- 판정기 시험에서 기대한 오류 사유인 `want`를 확인하지 않고 어떤 `Stop`이든 성공으로 처리하는 부분이 있습니다. 153행의 “각각 의도한 이유로 멈춤”은 입증되지 않았습니다.
- 출력상 일반 STOP 변조는 21가지이고 별도로 저장 hash 변조가 있습니다. 초안의 22가지에 hash를 추가한 수와 다릅니다.
- 실제 checkpoint 검사와 Git `code_same`을 포함한 통합 시험이 부족합니다.
- 명령줄 점검기의 147행 `elif isopt(x)`가 option을 순회하는 반복문 밖에 있습니다. 마지막 `x`를 다시 검사합니다. `--prefix_use=none` 같은 등호 형식과 argparse 축약형을 앞에 넣고 뒤에서 정상값으로 덮으면 충돌 탐지가 빠질 수 있습니다.
- `rm -rf "$SP"`와 기존 scratch에 대한 `rmtree`는 안전한 새 임시 디렉터리를 생성하는 방식으로 바꾸는 편이 좋습니다.

**수정안** — 오류 종류 또는 예상 메시지까지 검증하고, A가 명목상 `better`가 아닌 보류, HU 하나만 보류, F−FS·실용성 보류, MIT worse·보류, 실제 best checkpoint 누락을 회귀 시험에 추가하십시오. 명령줄은 등호 표기를 정규화하고 축약을 금지하거나 parser의 실제 해석 결과를 추적하십시오.

### 11. P32의 효율 판정은 평균에서 국소 손해가 가려질 수 있다

**근거** — `entry_prereg.md:68,73,77,101–107,196–205`, `summarize_qa17.py:566–581,604–624`, `model.py:702–715`, `forecast_wrap.py:78–80`

ETT 네 번째 token이 마지막 관측값 32개 복사라는 설명은 정확합니다. 기존 P8도 마지막 token 일부에 복사가 있습니다. P32는 독립 관측 구간이 세 개이고 마지막 값이 별도 token으로 강조됩니다.

ETTh2 H96의 flat head만 해도 parameter가 147,456개에서 24,576개로 6분의 1이 됩니다. patch embedding·시간 step 수·neuron의 실제 시간 기준 감쇠도 함께 달라집니다. MIT-BIH는 두 설정 모두 마지막 5개가 복사되고 head 용량 변화는 없습니다.

효율 기준을 선별용으로 유지할 수 있지만 다음 사례가 통과합니다.

- ETT 9쌍이 −1%, 한 cell의 3쌍이 +4.9%이면 R은 +0.475%이고 9/12쌍이 기준 안입니다. energy 0.60배면 효율 통과입니다.
- MIT-BIH가 +0.10, +0.10, −0.75%p이면 평균 −0.183%p로 2/3 조건까지 통과합니다.

**수정안** — 최악 cell 평균, 최악 seed, dataset·horizon 별 결과를 효율 label 옆에 함께 표시하십시오. 비열등성 주장은 피한다는 201행은 유지하십시오.

또한 energy는 `mean(A.syn_energy_uJ) / mean(B.syn_energy_uJ)`입니다. 개별 배율 평균과 다르고, H720의 영향이 큽니다. `total_direct_uJ`나 실제 GPU 소비전력과도 다릅니다. 효율 지표 이름과 집계식을 명시하십시오.

### 12. 0절·8절·9절의 일부 기록은 증거보다 강하다

**근거** — `entry_prereg.md:4–13,141,146,149,163,177,188–205,209–212`, `classification/check_qa16_build.py:89–143,223–297`, `docs/MODI_PROJECT_LOG.md:17856–17858,26047–26067`

다음과 같이 정정하는 것이 좋습니다.

| 현재 표현 | 권장 내용 |
|---|---|
| qa16에서 task 교체 필요성이 이미 나왔다 | 기존 MIT-BIH 설정에서 기억 주장을 지지할 근거가 부족했다 |
| 3/3 규칙이 기존 5 seed 규칙보다 느슨하다 | seed가 적은 선별이며 서로 다른 효과 크기·판정 기준이라 엄격성을 단순 비교하기 어렵다 |
| smoke energy는 학습 전 값 | 1 epoch 학습 과정에서 선택한 checkpoint의 평가값 |
| FR·LR·M·P 모두 24 step만 쓴다 | FR·LR은 24 step, M·P는 token을 독립적으로 처리하는 1-step 계산 |
| MIT-BIH 전처리 없음 | CSV 입력 사용, 결측치 검사·보간 경로, stratified 5-fold의 fold 0 및 고정 split seed 명시 |
| bias를 켜면 memory 관련 차이가 모두 `not shown` | 뚜렷한 우위 없음. L−LM은 +0.202%p로 `bar only` |

qa16 정정의 방향은 맞습니다. 다만 b2는 초기 parameter group·상태 검사이고, b3는 Neocortex 중간 출력 검사이므로 별도 검토 대상입니다. b6는 실제 class-weighted 학습 전체를 재현한 시험이 아니라 진단용 gradient 검사입니다. 보정 전 무활성에 대한 원자료가 제공 출력에 모두 남아 있지는 않아 독립적인 재실행 확인은 하지 않았습니다.

기존 ETT head dropout 0.1에는 과거 test 기반 선택 이력도 있습니다. 이번 사전 예상의 비맹검 범위에 저장 비교 행, 이전 격자 결과, smoke 확인, 기존 recipe 선택 이력을 함께 명시하십시오.

### 13. SpikF decoder 설명은 대체로 맞지만 ablation과 GELU 위치를 고쳐야 한다

**근거** — `entry_prereg.md:205,213–216`, 공식 code commit `041e3980ac77`의 `models/SpikF.py:108–113,129–142`, `run_long.py:27–31,42`, `exp/exp_ETT.py:196–204,242–246,312–319,349–354`

[ICML 2025 논문](https://proceedings.mlr.press/v267/wu25m.html), [원문 §3.5 식 (13)–(14)](https://openreview.net/pdf?id=5jlvLwoO1n#page=5), [Table 4](https://openreview.net/pdf?id=5jlvLwoO1n#page=9), 지정 commit의 로컬 원문을 대조했습니다.

확인 결과는 다음과 같습니다.

- 기본 decoder는 step별 flatten → Linear(720) → BN → GELU → Linear(H)입니다.
- 공식 code의 BN은 ETT에서 `[T×B, 7, 720]`에 적용됩니다.
- 학습은 step별 예측과 반복된 target의 L1 loss 평균, 추론은 step별 예측 평균입니다.
- GELU는 **마지막 Linear 앞의 hidden activation**입니다. 215행의 “마지막 층 GELU”는 부정확합니다.
- 논문의 약 0.5%는 temporal synchronization 제거에 관한 전체 설명입니다. ETTh1의 0.444에서 0.440은 약 0.90%입니다. 이 ablation으로 MLP와 linear decoder 자체의 차이를 분리할 수 없습니다.
- 기존 decoder의 약 1.2–1.6M parameter 설명은 맞습니다. 같은 구성을 옮기면 H96에서 현재 head 대비 P8은 약 7.97배, P32는 약 10.35배입니다.

선형 head와 step 평균의 순서 교환도 eval에서는 맞습니다. 학습 중 step마다 독립적인 dropout mask를 적용하면 같은 결과를 보장하지 않습니다.

이번 실험에 decoder를 추가하지 않는 판단은 타당합니다. novelty 역시 [TIM](https://ijcai.org/proceedings/2024/0347.pdf#page=4), [DH-SNN](https://www.nature.com/articles/s41467-023-44614-z), [TS-LIF](https://arxiv.org/abs/2503.05108), [Spike-driven Transformer](https://arxiv.org/abs/2307.01694) 등의 선례가 있어 E18 통과만으로 확정할 수 없습니다.

### 14. 몇 시간 뒤 STOP할 수 있는 경로를 시작 전에 줄여야 한다

**근거** — `qa17_driver.sh:87–130`, `summarize_qa17.py:394–403,507–527`, `qa17_config_manifest.json:2378`

제공된 파일에서 **현재 구성 그대로라면 반드시 79 run 뒤 STOP하는 결함은 발견하지 못했습니다.** 다만 아래 위험이 있습니다.

- MIT-BIH의 `DATA`는 driver에서 파일 존재만 확인하지만 manifest는 main checkout의 정확한 경로를 요구합니다. 다른 유효한 경로를 지정하면 gate에서 뒤늦게 실패합니다. 시작 전에 일치시켜야 합니다.
- ETT dataset symlink 자체는 현재 검사에 걸리지 않습니다. 대상 파일과 hash를 시작 전에 확인하십시오.
- `clean()`에서 Git 명령 실패가 빈 출력으로 처리될 수 있습니다. 종료 코드도 검사하십시오.
- pool 종료 코드를 직접 확인하지 않습니다. 행 수 검사에만 의존하면 일부 실행 실패의 원인을 늦게 파악합니다.
- stage 2의 새 조건에 대한 실제 artifact 검사는 마지막에 집중됩니다. 각 조건의 첫 seed가 끝날 때 같은 검증을 수행하면 수십 run 뒤의 오류를 줄일 수 있습니다.
- `code_same`의 `git diff --name-only` 결과는 공백으로 분리합니다. `-z`를 사용하고 `/qa_2026` 예외 경로도 실제 기록 디렉터리로 한정하는 편이 안전합니다.

현재 `docs/MODI_PROJECT_LOG.md`와 `NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md`는 `code_same`의 검사 범위 밖이며, 지정된 Codex 기록 디렉터리도 예외에 해당합니다. 이 세 종류의 등록 문서 때문에 STOP할 것으로 보이지 않습니다.

---

## P3 — 참고

### 15. 12월 1일 지시와 ETTh2 선택은 이번 관문에서 유지할 수 있다

**근거** — `entry_prereg.md:9–10,187`, `docs/MODI_PROJECT_LOG.md:14625–14640,26124–26132`, `out_results_V.md:233–243`

12월 1일의 지시는 당시 neuron 변경 검증에서 시간 순서 정보가 중요한 dataset을 사용하자는 취지였습니다. 12월 15일에는 ETTh2 첫 관문을 구체적으로 언급한 요청이 있습니다.

긴 과거의 유용성과 순서의 유용성은 구별됩니다. 이번에는 ETTh2를 유지하고 A·HU·F−FS의 결론을 각각 제한하는 것이 타당합니다. 실패 후 ETTh1·ETTm1로 자동 이동하지 않는 규칙도 적절합니다.

다만 현재 driver는 A와 HU를 함께 돌립니다. A의 실패로 나머지 조건을 절약하는 순차 실행은 아닙니다. HU만 통과하는 경우도 판정하려는 목적에는 현재 30 run 구성이 맞습니다.

### 16. GPU 4개 동시 실행 자체가 문자열 불일치를 일으킬 가능성은 낮다

**근거** — `entry_prereg.md:162,196,204`, `qa17_driver.sh:27–31,109–125`, `NSMT/scripts/gpu_pool2.sh:17–45`, `classification/config.py:19–34`

9,672 / 49,140 MiB는 약 **19.68%**입니다. 초안대로 GPU당 네 작업을 포함한 peak라면 여유가 약 39,468 MiB입니다. 이 값에 다시 4를 곱할 필요는 없습니다.

결정성 설정과 독립 프로세스, `time_s` 제외 조건을 고려하면 GPU 공유가 곧 문자열 불일치로 이어진다고 볼 근거는 없습니다. 다만 smoke가 가장 무거운 작업 네 개의 동시 조합까지 검증했는지는 확인되지 않았습니다.

권장 운영 방식은 다음과 같습니다.

- stage 1은 GPU 목록 `0,1,2,3`으로 네 worker만 사용합니다.
- stage 2에서 16 slot을 사용합니다.
- gate에서 문자열 일치 기준은 그대로 유지합니다.

현재 16 worker가 네 gate 작업을 경쟁적으로 가져가므로 같은 GPU에 두 작업이 배정될 수 있습니다.

### 17. attention 비용을 유지한다는 주장에는 전체 계산 비용을 병기해야 한다

**근거** — `entry_prereg.md:196,211`, `classification/neurons.py:525–537`, `train_forecast.py:369–371`

F의 attention은 24 token으로 유지됩니다. 그러나 현재 population LIF의 과거 재합산은 단순 연산 개수로 24 step의 276항에서 83 step의 3,403항까지 늘어납니다. 약 12.33배입니다. D83의 attention 행렬 크기도 D24 대비 약 11.96배입니다.

실제 smoke에서도 D83/D24의 `syn_energy_uJ` 비율은 1.123배지만 `total_direct_uJ` 비율은 1.708배입니다.

따라서 “attention token 수와 attention 행렬 크기를 유지한다”는 표현이 정확합니다. 전체 계산량과 실제 추론 시간이 일정하다는 주장은 별도 측정이 필요합니다. 현재 `time_s`는 전체 실행 시간이고 peak memory도 학습 과정 측정값입니다.

---

## 확인 결과 문제가 없던 부분

| 확인 항목 | 감사 결과 |
|---|---|
| F의 prefix 경로 | `forecast_wrap.py:153–172,259–272`, `model.py:1643–1660`에서 prefix 출력은 버리고 최근 24 token의 Neocortex 출력만 전달합니다. 최근 통계, `org_seq`, auxiliary loss, decoder, syops hook을 통한 별도 직접 경로는 발견하지 못했습니다. |
| `TailStatBN` | `model.py:541–568`에서 최근 token에 일반 BN을 한 번 적용하고 prefix는 최근 batch의 biased variance와 같은 affine parameter로 정규화합니다. running 통계 갱신과 eval 동작이 맞습니다. 해당 설정의 Neocortex BN 두 개가 포함됩니다. 깊은 층의 최근 통계에는 state를 통한 간접 영향이 남습니다. |
| FR·LR·M·P | prefix 값을 예측에 사용하지 않습니다. 83 step용 neuron의 앞부분 사용도 해당 neuron 구현과 일치합니다. FR의 입력 96 대응은 e2가 직접 확인합니다. |
| D83 | prefix 59 token을 hippocampus의 4 step에 반복하고 83 token의 encoding·attention을 수행한 뒤 마지막 24 token만 head에 전달합니다. |
| FC·FS | FC는 정규화 후 0입니다. FS는 `token_order.py:13–25`의 전용 `seed+1` Generator를 사용하고 eval은 NumPy seed 0의 고정 순열입니다. 정확한 학습 단위는 `B×C`의 각 channel이며 중간 재시작 시 Generator 상태 복원은 별도 구현이 필요합니다. |
| 기본 경로 | prefix 0의 기존 설정에서 수치 경로가 바뀌는 문제를 발견하지 못했습니다. forecasting late fusion은 명시적으로 선택한 경우에만 활성화되고 auxiliary loss와의 조합은 거절합니다. |
| 비교 방향과 짝 | `summarize_qa17.py:685–730`의 A, HU 세 개, direct, 보고 아홉 개, P32 C1–C4와 cell별 비교, MIT E1–E5와 보고 세 개가 3절과 일치합니다. |
| 주 label | A가 명목상 `better`가 아니어도 경계면 보류합니다. HU 중 하나만 보류여도 전체를 보류합니다. P32·MIT도 보류 → better → worse → 효율 → 나머지의 우선순위로 빈 갈래가 없습니다. |
| 네 모서리 검사 | 현재 양의 지표와 출력 정밀도에서 `ecmp`, `mcmp`의 단조성에 근거한 네 모서리 구성은 적절합니다. P1-4는 계산 이후의 전달 문제입니다. |
| 저장 행·대기열 | 저장 21행의 등록 hash를 대조했습니다. 저장 평균 MSE 여섯 개 및 MIT-BIH validation 값 세 개도 맞습니다. 대기열은 중복 없이 4 + 75개이며 gate 3 + 1, stage 2는 30 + 30 + 3 + 12입니다. |
| smoke 29행 | smoke의 epoch·sha·폴더명 차이를 반영해 읽기 전용으로 행 대응과 규칙을 확인했습니다. 29행 모두 등록 cell에 유일하게 대응하며 해당 행 검사를 통과합니다. |

## 최종 의견

**E18의 10조건과 P32의 45 run 구성은 유지해도 됩니다.** 핵심은 D83의 퇴화를 dataset 부적합으로 오판하지 않도록 하는 것입니다. 이 문제가 해결되지 않으면 stage A가 연구 방향을 결정하는 첫 관문으로 기능하기 어렵습니다.

이번 감사에서는 제공된 사본과 저장소, ETTh2 원본, SpikF 원문 및 지정 commit을 읽고 필요한 산술과 행 검증만 수행했습니다. 학습, build·판정기·명령줄 시험의 재실행, 실제 `/dev/shm` worktree의 checkpoint 및 등록 tag 검증은 **not run**입니다. 파일 생성·수정과 `ASSESMENT.md` append는 하지 않았습니다.