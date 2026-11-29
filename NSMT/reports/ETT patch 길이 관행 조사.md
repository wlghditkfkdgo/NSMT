# 입력 96의 patch 32는 드물고, token 6개는 선례가 있다

입력 96의 ETTh2 / ETTm2에서 patch 32, stride 16(PatchTST식 끝 padding, token 6개)은 **관행적인 설정이 아니다**. DNN patch model이 입력 96에서 쓰는 값은 거의 모두 **patch 16 / stride 8, token 11–12개**다. Time-Series-Library(TSLib)의 PatchTST는 이 값을 code에 고정해 두었고, CARD와 xPatch의 공식 script도 같은 값을 쓴다. 정확히 32 / 16을 입력 96에 쓴 공식 script는 찾지 못했다. SNN forecaster는 반대쪽 끝에 있다. SpikF 공개 code는 입력 96을 **길이 2짜리 patch 48개**로 자른다(논문 Table 7의 "d_patch 32"는 patch 길이가 아니라 embedding 폭이다). SeqSNN 계열은 patch 없이 time step마다 token 하나를 쓴다. 그러나 **token 6개라는 수 자체는 선례가 있다**. TimeXer는 같은 두 데이터셋, 같은 입력 96에서 겹치지 않는 patch 16으로 token 6개를 쓴다. SegRNN의 입력 96 공식 script는 segment 4개 / 2개를 쓰고, Pathformer는 patch 32(token 3개)를 후보로 둔다. patch 길이를 데이터셋마다 validation으로 고르는 관행(PITS, MTST, Pathformer, SegRNN)도 있고, "patch가 길어도 정확도가 같거나 낫다"는 sensitivity 결과도 있다. 다만 입력 96의 ETTh2 / ETTm2에서 patch 길이를 바꿔 본 발표 연구는 없다. 그래서 연구자가 돌린 validation sweep(4 / 8 / 16 / 32)이 이 조건의 첫 자료다. 논문에서는 "PatchTST를 따랐다"고 쓰면 안 된다. **"validation으로 고른 hyperparameter이며, token 수는 TimeXer와 같다"**로 방어하는 것이 맞다. 더 큰 위험은 관행이 아닌 다른 곳에 있다. baseline을 같은 patch로 돌리지 않았다는 공정성 문제, 32가 탐색 범위의 끝이라는 점, Neocortex의 T = N 시간축이 6 step으로 줄어 contribution 주장이 약해진다는 점을 reviewer가 짚을 것이다.

## 입력 96의 DNN 관행은 patch 16 / stride 8, token 12개다

기호부터 정한다. L은 입력 길이, P는 patch 길이, S는 stride(patch 시작점 사이 간격), N은 변수 하나당 시간 방향 token 수다. PatchTST식 끝 padding은 마지막 값을 S번 복사해 붙인 뒤 자르는 방식이다. 그래서 N = ⌊(L − P)/S⌋ + 2이고, L = 96, P = 32, S = 16이면 **N = 6**(padding 없이는 5)이다 ([PatchTST §3.1](https://arxiv.org/abs/2211.14730)). 출처는 세 갈래로 적는다. "논문"은 본문과 표, "공식 script"는 저자 repository의 실행 script와 code다. "TSLib 재구현"은 thuml의 Time-Series-Library처럼 원저자가 아닌 사람이 다시 짠 code다(TimesNet, iTransformer, TimeXer, TimeMixer는 thuml 자신의 model이다). token 수 가운데 출처가 직접 적지 않은 값은 그 code의 식으로 계산한 것이다. 이 보고서가 따로 계산하거나 판단한 문장에는 "추론"을 붙였다.

PatchTST 자체의 공식 설정은 입력 96이 아니다. supervised ETTh2 / ETTm2 공식 script에는 **L = 336, P = 16, S = 8, token 42개**("PatchTST/42")만 있다. 논문의 두 변형(L = 336, 512)도 모두 P = 16, S = 8이다 ([etth2.sh](https://github.com/yuqinie98/PatchTST/blob/204c21efe0b39603ad6e2ca640ef5896646ab1a9/PatchTST_supervised/scripts/PatchTST/etth2.sh#L8-L42); [ettm2.sh](https://github.com/yuqinie98/PatchTST/blob/204c21efe0b39603ad6e2ca640ef5896646ab1a9/PatchTST_supervised/scripts/PatchTST/ettm2.sh#L8-L45); [PatchTST 논문](https://arxiv.org/abs/2211.14730)). 부록 A.4.1의 patch 길이 sweep(patch 길이만 바꿔 가며 돌린 실험)은 L = 336에서 겹치지 않는 patch 2–40을 Weather, Electricity, Traffic에만 돌렸다. 저자의 결론은 "PatchTST benefits from increased patch length … P between {8, 16} seems to be general good numbers"였다 ([PatchTST App. A.4.1](https://arxiv.org/abs/2211.14730)). ETT에서도, 입력 96에서도 긴 patch는 시험하지 않았다. 논문 Table 9에 L = 96 결과가 있지만 그때의 P / S는 적혀 있지 않다.

입력 96 관행을 실제로 만든 것은 TSLib이다. TSLib의 PatchTST는 생성자 기본값 `patch_len=16, stride=8`을 쓴다. 실험 code가 `configs`만 넘기므로 `--patch_len` 인자는 무시된다. ETTh2 / ETTm2 script도 `--seq_len 96`만 준다. 그래서 **code를 고치지 않으면 token 12개 외의 설정은 쓸 수 없다** ([TSLib PatchTST.py](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/models/PatchTST.py#L36-L69); [exp_long_term_forecasting.py](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/exp/exp_long_term_forecasting.py#L23); [PatchTST_ETTh2.sh](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/scripts/long_term_forecast/ETT_script/PatchTST_ETTh2.sh#L14)). 따라서 TSLib 위에서 만든 iTransformer, TimeMixer, TimeXer 표의 "PatchTST, 입력 96" 행은 token 12개로 보는 것이 자연스럽다(추론: 각 논문은 그 값을 적지 않았다). 입력 96 공식 script가 있는 다른 patch model도 같은 값을 쓴다. CARD의 `long_term_forecast_l96`은 16 / 8이고 padding이 없어 token 11개다. xPatch는 "for a fair comparison with PatchTST and CARD"라며 16 / 8(token 12개)을 쓴다 ([CARD ETT.sh](https://github.com/wxie9/CARD/blob/ca6d34bcf26355bfdb6fc05f49c66e7601817f66/long_term_forecast_l96/scripts/CARD/ETT.sh#L73-L178); [xPatch 논문](https://arxiv.org/abs/2412.17323); [xPatch_unified.sh](https://github.com/stitsyuk/xPatch/blob/d12eecaa11409109582f5e2ffdebcc2cffd47b3e/scripts/xPatch_unified.sh#L14)).

**표 1. 입력 96에서 실제로 쓰인 시간 방향 분할 (ETTh2 / ETTm2 기준, 다른 데이터셋이면 비고에 적음)**

| model | 출처 종류 | patch / stride | token 수 (입력 96) | 비고 |
|---|---|---|---|---|
| PatchTST | TSLib 재구현, code에 고정 | 16 / 8, 끝 padding | 12 | `--patch_len` 무시 ([PatchTST.py](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/models/PatchTST.py#L36-L69)) |
| CARD | 논문 Table 6 + 공식 script | 16 / 8, padding 없음 | 11 | ([CARD](https://arxiv.org/abs/2305.12095)) |
| xPatch | 논문 + 공식 script | 16 / 8, 끝 padding | 12 | PatchTST·CARD와 맞춤 ([xPatch](https://arxiv.org/abs/2412.17323)) |
| MTST | 논문 App. C.2 | branch 2개: 12, 16 (S = P/2) | 11–16 (padding 여부 미확인) | 입력 336에서는 16 / 8 + 96 / 48 ([MTST](https://arxiv.org/abs/2311.04147)) |
| TTM | 논문 | 8 / 8 | 12 | 입력 512에서는 64 ([TTM](https://arxiv.org/abs/2401.03955)) |
| MultiPatchFormer | TSLib 재구현 | 8/8, 16/8, 24/7, 32/6 | 13, 12, 12, 12 | ETTh1 / ETTm1 script만 있음 ([MultiPatchFormer.py](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/models/MultiPatchFormer.py#L89-L101)) |
| Crossformer | TSLib 재구현, code에 고정 | 12 / 12 | 8 | ([Crossformer.py](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/models/Crossformer.py#L23-L35)) |
| TimeXer | 논문 + 공식 script + TSLib | 16 / 16 | 6 (+ global token 1) | ([TimeXer](https://arxiv.org/abs/2402.19072)) |
| Pathformer | 논문 + 공식 script | 층마다 후보 4개, 겹침 없음, 32 포함 | 32 → 3, 16 → 6 | 입력마다 후보 2개를 고름 ([ETTh2.sh](https://github.com/decisionintelligence/pathformer/blob/ea85d82932215e171357da47b3bc82d502344758/scripts/multivariate/ETTh2.sh#L8-L111)) |
| SegRNN | 공식 `Lookback_96` script + TSLib | ETTh2 24 / 24, ETTm2 48 / 48 | 4, 2 | RNN에 차례로 넣는 segment ([etth2.sh](https://github.com/lss-1138/SegRNN/blob/8e869ecfdf1daab3a0ba14d1d620796c1a5d2c4f/scripts/SegRNN/Lookback_96/etth2.sh#L15-L28)) |
| iTransformer | 논문 + TSLib | series 전체 | 변수마다 1 (ETT는 변수 token 7개) | ([Embed.py](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/layers/Embed.py#L129-L132)) |
| SpikF | 공식 code (논문에는 N이 없음) | 2 / 2 | 48 | ([SpikF.py](https://github.com/WWJ-creator/SpikF/blob/041e398/models/SpikF.py)) |
| SpikF (SpikingTSF 튜닝) | 제3자 benchmark | 6 / 6 | 16 | ETTh1만, 탐색 범위 비공개 ([ETTh1.yaml](https://github.com/spikora/SpikingTSF/blob/6154af0585/configs/SpikF/ETTh1.yaml)) |
| SeqSNN Spikformer 계열 | 공식 code | patch 없음 | time step마다 1 | 공식 ETT config 없음 ([spikformer.py](https://github.com/microsoft/SeqSNN/blob/15cbacb123/SeqSNN/network/snn/spikformer.py)) |
| MS-PatchSNN | GitHub만 (논문 없음) | 16 / 16 | 6, 한 벡터로 폄 | token으로 섞지 않음 ([model.py](https://github.com/kaitokid0502/MS-PatchSNN/blob/50f074152e/mspatchsnn/model.py)) |
| **이 연구** | | **32 / 16, 끝 padding** | **6** | |

표에서 읽을 것은 두 가지다. 첫째, **입력 96에서 patch ≥ 24를 단일 scale의 token으로 섞는 공식 설정은 없다**. SegRNN의 24 / 48은 RNN에 차례로 넣는 segment다. Pathformer의 32는 입력마다 patch 크기 후보 중 2개를 고르는 장치(router)의 후보 4개 가운데 하나다. 둘째, MultiPatchFormer는 patch 32를 쓰면서 stride를 6으로 줄여 token 12개를 유지한다. 긴 patch를 쓰더라도 token 수는 줄이지 않는 것이 관행이라는 신호다(추론).

### 입력 길이가 바뀌어도 patch 16은 그대로이고 token 수만 바뀐다

**표 2. 입력 길이별 공식 설정 (ETTh2 / ETTm2)**

| 입력 길이 | model | 출처 종류 | patch / stride | token 수 |
|---|---|---|---|---|
| 336 | PatchTST | 공식 script | 16 / 8 | 42 |
| 336 | PatchMixer, HDMixer (ETTh2만), GPT4TS (ETTh2) | 공식 script | 16 / 8 | 42 |
| 336 | PITS (ETTh2) | 공식 script | 24 / 12 | 27 (padding 시 28) |
| 336 | MTST | 논문 Table 6 + 공식 script | 16 / 8 + 96 / 48 | 42 + 7 |
| 512 | GPT4TS (ETTm2) | 공식 script | 16 / 16 | 33 |
| 512 | Time-LLM / PatchTSMixer | 공식 script / 논문 | 16 / 8 | 64 / 63 |
| 512 | WPMixer | TSLib 재구현 | ETTh2 16 / 8, ETTm2 48 / 24 (wavelet 계수 위) | 확인 안 됨 |
| 720 | SegRNN | 논문 + 공식 script | ETTh2 24, ETTm2 48 (겹침 없음) | 30 / 15 |
| 720 | CARD | 공식 script (`l720`) | 16 / 8 | 89 |
| 768 | PITS (ETTm2) | 공식 script | 24 / 12 | 63 (padding 시 64) |

출처: [PatchMixer etth2.sh](https://github.com/Zeying-Gong/PatchMixer/blob/cfc6c1386e7fe1633f92ef4b258ff1a4649008b4/scripts/PatchMixer/etth2.sh#L8-L37), [HDMixer etth2.sh](https://github.com/hqh0728/HDMixer/blob/da17f94b63b869633556b6bf65a5c68e3f322e2b/scripts/etth2.sh#L10-L22), [GPT4TS ETTh2.sh](https://github.com/DAMO-DI-ML/NeurIPS2023-One-Fits-All/blob/9f3875dbba9f52ee534ac0902572502746f3b29d/Long-term_Forecasting/scripts/ETTh2.sh#L3-L31), [GPT4TS ETTm2.sh](https://github.com/DAMO-DI-ML/NeurIPS2023-One-Fits-All/blob/9f3875dbba9f52ee534ac0902572502746f3b29d/Long-term_Forecasting/scripts/ETTm2.sh#L3-L31), [PITS etth2.sh](https://github.com/seunghan96/pits/blob/a4c56af8f22aa9bebbb9ecb1d2639946c8cdaea1/PITS_supervised/scripts/etth2.sh#L8-L33), [PITS ettm2.sh](https://github.com/seunghan96/pits/blob/a4c56af8f22aa9bebbb9ecb1d2639946c8cdaea1/PITS_supervised/scripts/ettm2.sh#L8-L33), [MTST etth2.sh](https://github.com/networkslab/MTST/blob/d52b6b52cf47f6c07c121bd3e2b6d851c3af00bc/scripts/MTST/etth2.sh#L8-L43), [Time-LLM script](https://github.com/KimMeen/Time-LLM/blob/b13e881f86cd0475ce1b72c17110430663334955/scripts/TimeLLM_ETTh2.sh#L24), [PatchTSMixer](https://arxiv.org/abs/2306.09364), [WPMixer_ETTm2.sh](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/scripts/long_term_forecast/ETT_script/WPMixer_ETTm2.sh#L10-L26), [SegRNN](https://arxiv.org/abs/2308.11200), [CARD](https://arxiv.org/abs/2305.12095).

입력 길이별로 보면 규칙이 더 뚜렷하다. 대부분의 model은 L이 336이든 512든 720이든 **P = 16을 유지하고 token 수를 L에 맞춰 늘린다**. 24 이상의 긴 patch는 긴 입력과 함께 나온다. PITS는 L = 336 / 768에서 24 / 12, MTST는 L = 336에서 96 / 48 branch, SegRNN은 L = 720에서 24 / 48, TSLib의 WPMixer는 ETTm2 L = 512에서 48 / 24를 쓴다. 여러 데이터로 미리 학습한 대형 foundation model도 긴 입력에 긴 patch를 쓴다. TimesFM은 32, Moirai는 hourly 데이터에 32 / 64와 minute 데이터에 32–128, Timer는 96이다 ([TimesFM](https://arxiv.org/abs/2310.10688); [Moirai App. B.1](https://arxiv.org/abs/2402.02592); [Timer](https://arxiv.org/abs/2402.02368)). 입력을 줄인 실험을 직접 보고한 두 논문은 모두 **짧은 입력에서 patch를 줄였다**. MTST는 L = 96에서 "we need P < L"이라며 branch를 [12, 16]으로 바꿨다. TTM은 sl = 512에서 64이던 pl을 sl = 96에서 8로 줄였다 ([MTST App. C.2](https://arxiv.org/abs/2311.04147); [TTM](https://arxiv.org/abs/2401.03955)). 입력 대비 patch 비율로 쓰면 PatchTST 공식 설정은 4.8 %(16 / 336), 입력 96 관행은 16.7 %(16 / 96), 연구자의 설정은 **33 %(32 / 96)**다(추론: 나눗셈). 비슷한 비율은 Pathformer의 patch 32 후보(33 %)와 MTST의 긴 branch(96 / 336 = 29 %)에서만 보인다. 둘 다 짧은 patch 경로를 함께 둔다.

## SNN forecaster는 반대쪽 끝에 있다: SpikF는 길이 2 patch 48개다

SpikF(ICML 2025) 논문은 입력을 "겹치지 않는 N개 patch"로 자른다고만 쓴다(식 5, "we assume L can be divided by N"). hyperparameter 표(Table 7)에는 Ts, 층 수, d_patch, d_hidden, batch, lr, epoch만 있다. **N이나 patch 길이를 적은 곳은 없다** ([SpikF PDF, §3.3, Table 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wu25m/wu25m.pdf)). 답은 공개 code에 있다. `run_long.py`의 기본값은 `--patch_num 48`, `--patch_dim 32`이고, encoder는 `nn.Linear(input_len // patch_num, patch_dim)`이다. ETTh1 / ETTh2 / ETTm1 / ETTm2 script는 `--patch_num`을 주지 않으므로 **입력 96이 길이 2 patch 48개**가 된다 ([run_long.py](https://github.com/WWJ-creator/SpikF/blob/041e398/run_long.py); [models/SpikF.py](https://github.com/WWJ-creator/SpikF/blob/041e398/models/SpikF.py); [scripts/](https://github.com/WWJ-creator/SpikF/tree/041e398/scripts)). Table 7의 **"d_patch 32"는 patch 하나를 넣는 embedding 폭**이다. 이번 조사 노트 가운데 하나도 논문 본문만으로는 이 값이 patch 길이(그러면 patch 3개)인지 가리지 못했다. reviewer도 같은 오독을 할 수 있다. 논문에 "SpikF도 patch 32를 쓴다"고 쓰면 사실과 다르다. Fig. 2 caption의 "L = 48"도 patch 축 길이 48과 맞는다. SpikF가 ETT 표에 함께 실은 SNN baseline(SpikeRNN, iSpikformer "with SPE")은 같은 encoder를 쓰므로 모두 48 × 2다 ([SpikF PDF](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wu25m/wu25m.pdf); [models/iSpikformer.py](https://github.com/WWJ-creator/SpikF/blob/041e398/models/iSpikformer.py)). SpikF의 sensitivity 실험은 patch dimension({4, 8, 16, 32}, 평균 변화 1.2 %), Ts, 입력 길이만 다루고 patch 길이는 다루지 않는다.

SeqSNN 계열은 patch를 아예 쓰지 않는다. Spikformer, QKFormer, Spikingformer, CPG-PE, RPE 변형은 **입력 time step 하나가 token 하나**다(창 168 또는 12). iSpikformer는 iTransformer처럼 변수 하나가 token 하나다. 공식 repository에는 ETT config가 없다 ([SeqSNN 논문](https://arxiv.org/abs/2402.01533); [exp/forecast](https://github.com/microsoft/SeqSNN/tree/15cbacb123/exp/forecast); [ispikformer.py](https://github.com/microsoft/SeqSNN/blob/15cbacb123/SeqSNN/network/snn/ispikformer.py)). 이후의 SNN forecaster도 비슷하다. TS-LIF와 SpikySpace는 ETT를 쓰지 않는다. SpikeLite는 입력 96 ETT에서 변수 token을 쓴다. SH²RFSSM은 SpikF 구조를 그대로 가져오면서 "SpikF's patch-based processing"이 긴 범위의 시간 상호작용을 제한한다고 적었다 ([TS-LIF](https://arxiv.org/abs/2503.05108); [SpikySpace](https://arxiv.org/abs/2601.02411); [SpikeLite](https://arxiv.org/abs/2609.35097); [SH²RFSSM](https://proceedings.mlr.press/v306/agrawal26c.html)).

입력 96 ETT에서 SpikF의 2보다 긴 patch는 정식 논문이 아닌 곳에만 있다. 제3자 benchmark인 SpikingTSF는 자동 hyperparameter 탐색 도구(Optuna)로 SpikF를 튜닝해 ETTh1에서 `patch_num: 16`(길이 6)을 골랐다. 하지만 문서가 가리키는 `hparam/` 폴더가 없어 탐색 범위는 공개되지 않았다 ([SpikingTSF ETTh1.yaml](https://github.com/spikora/SpikingTSF/blob/6154af0585/configs/SpikF/ETTh1.yaml); [PROTOCOL.md](https://github.com/spikora/SpikingTSF/blob/6154af0585/PROTOCOL.md)). 2026-11-27에 만들어진 GitHub repository MS-PatchSNN은 겹치지 않는 patch 16(6개)을 쓴다. 하지만 patch들을 한 벡터로 펴서(flatten) Linear 하나에 넣으므로 token으로 섞지 않는다 ([MS-PatchSNN model.py](https://github.com/kaitokid0502/MS-PatchSNN/blob/50f074152e/mspatchsnn/model.py)). 정리하면 **patch ≥ 24, 겹치는 patch(stride < patch), 시간 token ≤ 8개 가운데 어느 것도 발표된 SNN forecaster에 없다**. SpikF와 비교하면 연구자의 patch는 16배 길고 token은 8배 적다(추론: 32 / 2, 48 / 6).

SNN 시간축도 다르다. 조사한 patch·token 기반 SNN은 모두 token과 별개의 반복 축을 SNN time step으로 쓴다. SeqSNN과 SpikeLite는 Ts = 4, SpikF는 ETT에서 Ts = 16이다. SNN이 시퀀스를 직접 따라 도는 TS-LIF나 SeqSNN의 SpikeRNN은 patch가 아니라 원래 time step(입력 96이면 96 step)을 돈다 ([SeqSNN §3.2](https://arxiv.org/abs/2402.01533); [SpikF §3.3](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wu25m/wu25m.pdf); [TS-LIF App. A.3](https://arxiv.org/abs/2503.05108)). **patch token 6개를 그대로 SNN time step 6개로 쓰는 설계는 선례가 없다**. 새로운 점이지만, 아래에서 보듯 약점도 된다.

## token 6개는 TimeXer와 같고, 변수 하나를 token 하나로 써도 ETT에서는 버틴다

token 수만 보면 연구자의 설정은 관행 안에 있다. TimeXer(NeurIPS 2024)는 "we uniformly use the patch length 16 and fix the length of the look-back series at 96"이라고 쓰고 겹치지 않는 patch를 쓴다. 그래서 ETTh2 / ETTm2 입력 96에서 **patch token 6개와 global token(series 전체를 요약하는 학습 token) 1개**가 된다. 논문, 공식 script, TSLib이 모두 같다 ([TimeXer 논문](https://arxiv.org/abs/2402.19072); [TimeXer.py](https://github.com/thuml/TimeXer/blob/76011909357972bd55a27adba2e1be994d81b327/models/TimeXer.py); [TimeXer_ETTh2.sh](https://github.com/thuml/TimeXer/blob/76011909357972bd55a27adba2e1be994d81b327/scripts/multivariate/ETT/TimeXer_ETTh2.sh#L14)). SegRNN의 공식 `Lookback_96` script는 ETTh2에 segment 24(4개), ETTm2에 48(2개)을 쓰고 README에 입력 96 결과를 실었다 ([Lookback_96/ettm2.sh](https://github.com/lss-1138/SegRNN/blob/8e869ecfdf1daab3a0ba14d1d620796c1a5d2c4f/scripts/SegRNN/Lookback_96/ettm2.sh#L15-L28); [SegRNN README](https://github.com/lss-1138/SegRNN/blob/8e869ecfdf1daab3a0ba14d1d620796c1a5d2c4f/README.md#L95-L125)). TSLib의 Crossformer는 segment 12로 8개를 쓴다. Pathformer는 입력 96에서 patch 32(3개)와 16(6개)을 후보로 둔다. 다만 router가 추론 때 32를 실제로 고르는지는 보고되지 않았다 ([Pathformer ETTm2.sh](https://github.com/decisionintelligence/pathformer/blob/ea85d82932215e171357da47b3bc82d502344758/scripts/multivariate/ETTm2.sh#L8-L32); [Layer.py](https://github.com/decisionintelligence/pathformer/blob/ea85d82932215e171357da47b3bc82d502344758/layers/Layer.py#L40)). 가장 닮은 설정은 MTST의 긴 branch다. ETTh2 / ETTm2에서 L = 336, P = 96, S = 48, 끝 padding으로 token 7개다. S = P/2이고 patch가 입력의 약 1/3이라는 점이 연구자의 설정과 같다. 그러나 MTST는 이 branch를 16 / 8 branch와 함께 쓰고, 입력 96에서는 이 branch를 뺐다 ([MTST 논문 Table 6](https://arxiv.org/abs/2311.04147); [MTST etth2.sh](https://github.com/networkslab/MTST/blob/d52b6b52cf47f6c07c121bd3e2b6d851c3af00bc/scripts/MTST/etth2.sh#L8-L43)).

token을 극단까지 줄인 model은 iTransformer다. 변수 하나의 96-step series 전체를 token 하나로 넣고, 저자들은 이를 "the extreme case of Patching"이라고 불렀다. 그 근거는 시간 token을 잘게 나누면 "higher computational complexity and the potential interaction noise between time-unaligned patches"가 생긴다는 것이다 ([iTransformer](https://arxiv.org/abs/2310.06625)). 같은 논문의 Table 10(모든 model 입력 96)에서 ETTh2 / ETTm2 4칸 평균은 iTransformer **0.3290 / 0.3663**, PatchTST(token 12개) **0.3275 / 0.3632**로 거의 같다. token이 아예 없는 RLinear(선형층과 RevIN, 즉 입력마다 평균·분산을 빼고 되돌리는 정규화)는 0.3242 / 0.3603으로 둘보다 낫다(4칸 평균은 조사 노트의 계산). 이 결과는 조심해서 읽어야 한다. iTransformer의 token은 시간 조각이 아니라 변수다. attention도 변수 사이에서만 일어난다. 따라서 이 결과는 "시간 token이 적은 설정이 흔하다"의 근거가 아니다. **"이 두 데이터셋의 입력 96에서는 시간 방향을 얼마나 잘게 나누는지가 정확도를 거의 바꾸지 않는다"**의 근거다.

SegRNN의 segment 길이 sweep(ETTm1, 입력 192)은 그 사이의 모양을 보여 준다. time step마다 처리하면 MSE ≈ 0.405, segment 2개면 ≈ 0.328로 가장 좋다. 입력 전체를 한 segment로 쓰면(사실상 MLP) ≈ 0.332로 다시 나빠진다(그림에서 읽은 값) ([SegRNN Fig. 6](https://arxiv.org/abs/2308.11200)). **"적지만 하나보다는 많은" token**이 가장 좋다는 뜻이고, 연구자의 6개는 이 구간에 있다(추론).

**표 3. 입력 96, ETTh2 / ETTm2 × horizon 96 / 720의 4칸 평균 (관행 맥락용, 논문의 baseline 표가 아님)**

| model | 시간 token (변수당) | 4칸 MSE / MAE | 출처 |
|---|---|---|---|
| Pathformer | scale 여러 개 (3–48) | 0.3093 / 0.3480 | [Table 1](https://arxiv.org/abs/2402.05956) |
| MTST (P = [12, 16]) | 11–16 | 0.3133 / 0.3535 | [App. C.2 Table 8](https://arxiv.org/abs/2311.04147) |
| TimeXer | 6 (+1) | 0.3143 / 0.3550 | [full table](https://arxiv.org/abs/2402.19072) |
| TimeMixer | 없음 (평균 pooling 96 / 48 / 24 / 12점) | 0.3167 / 0.3572 | [Table 13](https://arxiv.org/abs/2405.14616) |
| SegRNN (README) | segment 4 / 2 | 0.3180 / 0.3630 (추론: README 값으로 계산) | [README](https://github.com/lss-1138/SegRNN/blob/8e869ecfdf1daab3a0ba14d1d620796c1a5d2c4f/README.md#L95-L125) |
| **이 연구 (튜닝한 pop LIF (나))** | **6** | **0.3204 / 0.3531** | [MODI 기록 11-29 11:20](../../docs/MODI_PROJECT_LOG.md) |
| PatchTST (자기 논문 Table 9) | 12로 추정 (P / S 미기재) | 0.3210 / 0.3585 | [Table 9](https://arxiv.org/abs/2211.14730) |
| SpikF (논문) | 48 | 0.3215 / 0.3550 | [SpikF](https://proceedings.mlr.press/v267/wu25m.html); [MODI 기록](../../docs/MODI_PROJECT_LOG.md) |
| RLinear | 없음 | 0.3242 / 0.3603 | [iTransformer Table 10](https://arxiv.org/abs/2310.06625) |
| CycleNet/Linear | 없음 | 0.3247 / 0.3575 | [Table 7](https://arxiv.org/abs/2409.18479) |
| PatchTST (iTransformer 재실행) | 12로 추정 | 0.3275 / 0.3632 | [iTransformer Table 10](https://arxiv.org/abs/2310.06625) |
| iTransformer | 0 (변수 token만) | 0.3290 / 0.3663 | [iTransformer Table 10](https://arxiv.org/abs/2310.06625) |

표 3도 같은 그림을 준다. token 6개인 TimeXer는 0.3143 / 0.3550이다. 연구자의 model(0.3204 / 0.3531)은 MSE가 PatchTST 자기 논문의 입력 96 값(0.3210)과 SpikF 논문값(0.3215) 근처이고, MAE는 표에서 좋은 편이다. 그러나 **같은 "PatchTST, 입력 96"이 논문마다 0.3210–0.3347로 0.014 넘게 흩어진다** ([TimeMixer Table 13](https://arxiv.org/abs/2405.14616); [Pathformer Table 1](https://arxiv.org/abs/2402.05956)). 연구자의 SpikF 대비 여유(MSE 0.0011)는 이 흩어짐보다 한 자릿수 작다. 그러니 다른 논문의 숫자와 견주는 판정은 의미가 약하고, 같은 code와 같은 seed로 돌린 비교만 믿을 수 있다(추론).

## patch 길이 튜닝은 선례가 충분하지만, 입력 96 ETTh2 / ETTm2 sweep은 발표된 것이 없다

patch 길이를 다루는 방식은 두 갈래다. 고정하는 쪽은 CARD(모든 ETT에 16 / 8), xPatch("for a fair comparison"), TimeXer(장기 예측은 16 하나, 단기 전력가격 예측은 24), TSLib PatchTST(code에 고정)다 ([CARD](https://arxiv.org/abs/2305.12095); [xPatch](https://arxiv.org/abs/2412.17323); [TimeXer](https://arxiv.org/abs/2402.19072)). 튜닝하는 쪽도 여럿이다. PITS는 validation으로 P ∈ {12, 18, 24}를 탐색해 ETTh2 / ETTm2에 24를 골랐다. MTST는 branch마다 P ∈ {4, …, 96}을 grid search했다. Pathformer는 데이터셋과 horizon마다 후보 목록을 따로 둔다. SegRNN은 ETTh에 24, ETTm에 48을 쓰고, SparseTSF는 ETTh에 24, ETTm에 4를 쓴다. Moirai는 sampling 주기마다 patch 크기를 정한다 ([PITS](https://arxiv.org/abs/2312.16427); [MTST](https://arxiv.org/abs/2311.04147); [Pathformer ETTh2.sh](https://github.com/decisionintelligence/pathformer/blob/ea85d82932215e171357da47b3bc82d502344758/scripts/multivariate/ETTh2.sh#L29-L111); [SparseTSF](https://arxiv.org/abs/2405.00946); [Moirai](https://arxiv.org/abs/2402.02592)). 따라서 **validation으로 patch 길이를 고르는 것 자체는 reviewer가 문제 삼을 일이 아니다**. 문제가 되는 것은 sweep 없이 고르거나 test로 고른 경우다. SNN 쪽에는 이런 선례가 거의 없다. SpikF의 탐색 범위는 층 {1, 2, 4}, patch dimension {8, 16, 32, 64}, hidden {180, 360, 540, 720}이고 patch 수는 들어 있지 않다 ([SpikF Table 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wu25m/wu25m.pdf)).

**표 4. patch(또는 segment) 길이를 바꿔 본 연구**

| 연구 | 입력 길이 | 데이터 | 바꾼 값 | 결과 방향 |
|---|---|---|---|---|
| [PatchTST App. A.4.1](https://arxiv.org/abs/2211.14730) | 336 | Weather, Electricity, Traffic | P 2–40, 겹침 없음 | 거의 평평하고 길수록 같거나 좋음. Traffic은 12 근처가 가장 낮음 |
| [PatchMixer Fig. 5–6](https://arxiv.org/abs/2310.00655) | 336 | 가장 큰 데이터셋 3개 | P 1–40, stride 1–16 | 길수록 좋음. stride는 MSE를 ±0.002 안에서만 흔듦 |
| [PITS App. I](https://arxiv.org/abs/2312.16427) | 512 | ETTh2, ETTm2 | P 1–32 | MLP encoder는 평평하고, ETTh2에서 P = 32가 낮은 편 (그림에서 읽은 값) |
| [TimeXer App. B.2, Table 7](https://arxiv.org/abs/2402.19072) | 96 | 단기 전력가격 5개 | P 2–24, 겹침 24 / 12 | 작은 patch가 나쁨. 겹침이 약간 나쁨 |
| [SegRNN Fig. 6](https://arxiv.org/abs/2308.11200) | 192 | ETTm1 | segment 1–192 | 길수록 좋다가 입력 전체 1개에서 다시 나빠짐 |
| [SparseTSF Table 6, 9](https://arxiv.org/abs/2405.00946) | 720 | ETTh1, ETTm2 | 주기 단위 1–144 | ETTh1은 하루 주기 24가 가장 좋음. ETTm2 H720은 작은 값이 좋음 |
| [MTST Table 3](https://arxiv.org/abs/2311.04147) | 336 | ETTh2, ETTm1 | 가장 가는 branch 빼기 | ETTh2는 +0.008–0.009로 약간 나빠지고, ETTm1은 약간 좋아짐 |
| [PatchTST Table 10](https://arxiv.org/abs/2211.14730) | 336 | ETTh2, ETTm2 | patch 있음 / 없음 | 차이 ≤ 0.004 |
| [이 연구 (validation)](../../docs/MODI_PROJECT_LOG.md) | 96 | ETTh2, ETTm2 | P 4, 8, 16, 32 (S = P/2) | 32가 가장 낮음: ETTm2 −0.57 % (6/6쌍), ETTh2 −0.28 % (4/6쌍) |

방향은 일관된다. **아주 짧은 patch(P ≤ 4)가 가장 나쁘고, 8부터 32–40까지는 평평하거나 길수록 좋아진다**. P = 32에서 크게 나빠진 연구는 없다. 겹침에 대한 근거는 갈린다. PatchMixer는 stride가 결과를 거의 바꾸지 않는다고 했다. TimeXer에서는 겹치는 24 / 12가 겹치지 않는 설정보다 약간 나빴다(전력가격 평균 0.316 / 0.269 vs 0.307 / 0.265). 저자는 "excessive overlap can result in a smoothed representation for each patch"라고 해석했다 ([TimeXer Table 7](https://arxiv.org/abs/2402.19072)). S = P/2는 PatchTST와 MTST의 관행이라 흠은 아니지만, 겹침이 이득이라는 근거도 없다. ETT에 한정한 근거는 짧은 patch의 과적합 쪽에 있다. PatchTST는 ETTh2 / ETTm2에서 patch를 쓰든 안 쓰든 MSE 차이가 0.004 이하라고 보고했고, 큰 데이터셋이 "less susceptible to overfitting"이라고 했다. MTST는 가장 가는 branch를 빼면 작은 데이터셋(ETTm1)에서 오히려 약간 좋아진다고 보고했고, 그 이유로 "overfitting, which usually focuses on high-frequency components"를 들었다 ([PatchTST App. A.4.3](https://arxiv.org/abs/2211.14730); [MTST §5.2](https://arxiv.org/abs/2311.04147)).

빈칸이 하나 있다. **입력 96의 ETTh2 / ETTm2에서 patch Transformer나 mixer의 patch 길이를 바꿔 본 발표 연구는 없다**. PatchTST·PatchMixer·TimeXer의 sweep은 ETT를 빼고 돌렸다. PITS는 입력 512에서, MTST는 입력 336에서 branch를 뺐을 뿐이다. 그래서 연구자의 sweep이 이 칸의 첫 자료다. 연구자는 사전 고정 규칙대로 validation만 보고 골랐다. P ∈ {4, 16}을 먼저 돌렸고(기존 8과 비교), 16이 이기자 32를 더했다(S는 늘 P/2). patch 32는 ETTm2에서 validation L1을 **−0.57 %(6쌍 모두 낮음)**, ETTh2에서 **−0.28 %(6쌍 중 4쌍)** 낮췄다. 11개 설정의 validation 점수와 test MSE 변화의 Spearman 상관은 ETTm2 +0.95, ETTh2 +0.58이었다 ([MODI 기록 11-29 11:20](../../docs/MODI_PROJECT_LOG.md)). 방향은 문헌과 같지만 크기는 작다. 튜닝 전체의 test 효과는 −0.76 %(12쌍 모두 낮음)로, 사전 규칙의 "뚜렷한 차이" 기준(−1 % 이하)에는 못 미친다.

## 방어 논리는 서지만, 약점은 관행보다 공정성과 T = N에 있다

방어 근거는 네 가지다. 첫째, P는 validation으로 고른 hyperparameter이고, 데이터셋별 patch 튜닝은 PITS·MTST·Pathformer·SegRNN에도 있는 관행이다. 둘째, token 6개는 같은 데이터셋·같은 입력 96에서 TimeXer가 쓰는 수이고, SegRNN은 더 적은 segment(4 / 2)로 경쟁력 있는 입력 96 결과를 냈다. 셋째, 발표된 sensitivity 연구는 모두 긴 patch가 같거나 낫다고 한다. ETT 같은 작은 데이터셋에서는 잘게 나눈 표현이 과적합한다는 해석도 있다(MTST, PatchTST). 넷째, 계산량이다. 연구자의 기존 설정(patch 8 / stride 4, token 24개)에서 6개로 가면, attention처럼 token 수의 제곱에 비례하는 항은 16배 줄고 token마다 도는 층은 4배 준다(추론: 24 / 6). 실제로 측정한 energy는 **25.90 µJ에서 7.98 µJ로 0.31배**가 됐다 ([MODI 기록 11-29 11:20](../../docs/MODI_PROJECT_LOG.md)). SNN의 energy는 시냅스 연산 수(SOPs = 발화율 × T × FLOPs)로 세므로, token이 줄면 energy도 그만큼 준다 ([SpikF App. C.1](https://proceedings.mlr.press/v267/wu25m.html)). 저전력을 내세우는 논문에서는 이 근거가 정확도보다 강하다. 물리적 길이도 적어 둘 만하다. ETTh2(1시간 간격)의 patch 하나는 32시간, ETTm2(15분 간격)의 patch 하나는 8시간이고, ETTm2의 입력 96은 정확히 하루다(추론: 곱셈).

약점은 다섯 가지다. 첫째, **정확한 선례가 없고 방향도 관행과 반대다**. MTST와 TTM은 짧은 입력에서 patch를 줄였지만 연구자는 늘렸다. SNN 기준인 SpikF(길이 2)와는 16배 차이가 난다. "PatchTST 설정을 따랐다"는 표현은 틀리다(PatchTST는 16 / 8). "SpikF와 같은 patch 32"도 틀리다(d_patch는 embedding 폭이다).

둘째, **탐색 범위가 32에서 끝났다**. 32는 시험한 값 중 가장 크므로, 최적점이 그 너머에 있을 수 있다. runner는 48까지 받으므로 P = 48(S = 24, token 4개)을 돌려 위쪽 끝을 확인할 수 있다. ETTh2에는 하루 주기에 맞춘 P = 24(S = 12, token 8개)가 더 자연스러운 후보다. PITS와 SegRNN이 ETTh 계열에 고른 값이 바로 24다. reviewer가 "왜 2의 거듭제곱만 봤나"라고 물으면 지금은 답이 없다. 끝 padding의 비중도 커진다. 마지막 token의 32개 값 중 16개는 마지막 관측값의 복사이고, 나머지 실제 값 16개는 다섯째 token에도 이미 들어 있다(추론: 자르는 위치 계산). 해가 없을 가능성이 크지만, padding 유무를 한 번 비교해 두면 이 질문을 미리 막을 수 있다.

셋째, 가장 심각한 것은 **공정성**이다. 튜닝은 pop LIF (나)에만 했고, Spikformer(DE)와 pop LIF (나)+aux는 patch 8 그대로다. 이긴 축이 patch 길이이므로, SpikF 대비 통과가 model 덕인지 patch 덕인지 이번 batch로는 가릴 수 없다. 다른 대화의 실험에서는 SF-de(Spikformer(DE)에 해당)를 튜닝한 model과 같은 patch 16으로 돌리자 두 model의 차이가 사라졌다(R +0.16 %) ([MODI 기록 11-29 11:20](../../docs/MODI_PROJECT_LOG.md)). SpikF의 48 × 2도 저자가 patch 수를 sweep하지 않은 값이다. 그래서 "baseline은 기본 patch, 제안 model만 튜닝한 patch"라는 지적을 받기 쉽다.

넷째, **T = N contribution이 약해진다**. Neocortex는 token 축을 SNN 시간축으로 쓰므로, token 6개는 기억이 쌓일 step이 6개뿐이라는 뜻이다. 앞서 보았듯 SNN forecaster 중 이런 설계는 없고, 시퀀스를 따라 도는 기존 설계는 원래 time step 96개를 돈다. token 24개였던 11-20 평가에서도 ETT의 body는 순서를 거의 쓰지 않았다(token을 섞어도 pop LIF test MSE +0.30 %). 순서 정보는 거의 전부 flat head가 token 자리를 읽는 데서 왔다 ([MODI 기록 11-20 13:42](../../docs/MODI_PROJECT_LOG.md)). patch 32에서의 token 섞기와 기억 끄기 평가는 아직 돌리지 않았다.

다섯째, **여유가 좁다**. 4칸 평균 MSE 0.32038은 목표(0.3210)보다 0.0006, SpikF 논문값보다 0.0011 낮을 뿐이다. 4칸 중 2칸(ETTh2 H720, ETTm2 H96)은 SpikF 논문값보다 나쁘다. SpikF의 LIF 수정판 재실행(0.3199)은 넘지 못했다 ([MODI 기록 11-29 11:20](../../docs/MODI_PROJECT_LOG.md)).

이를 종합하면 논문에는 다음과 같이 쓰기를 권한다(추론: 제안). 본문에서 patch를 hyperparameter로 명시하고 token 수와 SNN step 수를 함께 적는다.

> Patch length P is treated as a hyperparameter selected on the validation set from {4, 8, 16, 32} with stride S = P/2 and PatchTST-style end padding. The selected P = 32 gives N = 6 tokens at L = 96, the same number of temporal tokens as TimeXer at this input length; the Neocortex therefore integrates over 6 steps.

부록에는 P마다 validation·test MSE / MAE와 energy를 싣는다. 논문을 쓰기 전에 돌릴 것은 세 가지다. Spikformer(DE)를 patch 32로 돌려(12 run) SpikF 대비 통과가 model 덕인지 patch 덕인지 가린다. P = 24와 48을 더해 32가 탐색 범위 안쪽의 최적점인지 확인한다. patch 32에서 token 섞기·기억 끄기 평가를 해 Neocortex가 6 step에서도 무엇을 하는지 잰다. 첫째와 셋째는 이미 다음 후보로 올라 있다.

## 결론

"관행적인가"라는 질문은 둘로 나눠야 답이 나온다. token 수는 관행 안에 있다(TimeXer 6개, SegRNN 2–4개, iTransformer는 시간 token 없이 변수 token만). 반면 patch가 입력에서 차지하는 비율(33 %)은 관행 밖에 있다. 문헌에서 긴 patch는 늘 긴 입력이나 짧은 patch 경로와 짝지어 나왔다. 입력 96에서 단일 scale의 긴 patch가 validation에서 이겼다는 연구자의 결과는 이 빈칸을 채우는 첫 자료다. 또 iTransformer·RLinear·SegRNN이 보여 준 그림, 곧 "이 두 데이터셋의 입력 96에서는 token 수보다 token 안의 내용이 중요하다"는 그림과도 맞는다. 숨길 결과가 아니라 부록 표로 보여 줄 결과다.

결정할 것은 관행이 아니라, 이 설정이 논문의 주장에 어떤 영향을 주느냐다. 이 model에서 patch 길이는 정확도보다 energy를 움직였다. test MSE 변화는 1 %가 안 됐고 energy는 0.31배가 됐다. 그러니 patch 32는 "정확도를 짜낸 설정"보다 "정확도를 잃지 않고 energy를 1/3로 줄이는 설정"으로 내세우는 편이 튼튼하다(추론). 대신 token 6개의 ETT는 "Neocortex가 token 축을 따라 기억한다"는 T = N 주장을 보여 줄 무대가 되기 어렵다. 그 주장은 token 수를 줄이지 않은 분류 과제나 patch 32에서의 통제 실험에 기대야 한다(추론).
