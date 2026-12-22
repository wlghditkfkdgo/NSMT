# 판정 — 수정 후 사용

**P1 0건 / P2 8건 / P3 3건**

등록된 30 run의 주 지표, 판정, adoption bar, 활성 검사, 등록 label과 예상 채점은 모두 재현됐다. **현재 결과의 수치나 판정을 변경할 근거는 없다.** 결합 `reversed`도 유지한다.

수정이 필요한 핵심은 MIT-BIH 기록에 관한 단정, L의 우위를 결합 위치에 귀속하는 해석, checkpoint 선택 잡음에 관한 단정, 사전 열람 및 판정기 검증 범위의 공개다.

`/dev/shm` 직접 접근은 승인에 실패했지만, `/data/yschoi/claude_scratch_backup_20261223/wt-qa30run/`에서 같은 실행의 07:13 백업을 확보했다. 백업 hash 563개를 전부 검증한 뒤 **30개 run 전체와 특징 baseline의 저장 확률**을 독립 재계산했다. 추가 학습이나 model forward는 하지 않았다. 어떤 파일도 수정하지 않았으며 `ASSESMENT.md`에도 append하지 않았다.

---

# P1 — 결론을 바꾸는 오류

없음.

다만 아래 P2-1과 P2-2를 고치지 않으면 paper에서 실제 비교 결과보다 강한 결론을 전달하게 된다.

# P2 — 문장·공개 수정 필요

## P2-1. “두 자료 어디에서도 직접 query가 높았던 적이 없다”는 사실과 다르다

**근거**

- `prompt_results_BL.md:30,43`
- 저장소 `docs/MODI_PROJECT_LOG.md:25996,26024–26036,26047,26059`
- `results/summary.md:9`

| Dataset | 지표 | F − L 평균 | F가 높은 seed | 판정 |
|---|---|---:|---:|---|
| MIT-BIH qa16 bias off | macro-F1 | +0.044%p | 3/5 | no clear difference |
| MIT-BIH qa16 bias on | macro-F1 | −0.107%p | 3/5 | no clear difference |
| SHD qa30 | accuracy | −2.915%p | 1/5 | worse |

MIT-BIH bias off에서 관측 평균은 F가 높았다. 두 bias 설정에서 모두 F가 높은 seed가 세 개였다. SHD도 seed 2026에서는 F가 3.092%p 높았다.

또한 qa16의 주 지표는 macro-F1이다. 초안의 “MIT-BIH에서 정확도 우위 없음”은 지표와 판정의 의미를 모두 더 정확하게 쓰는 편이 좋다.

**수정안**

> MIT-BIH qa16의 두 bias 설정과 SHD qa30 중 직접 membrane query가 등록 기준에 따른 뚜렷한 우위를 보인 설정은 없었다. MIT-BIH에서는 두 설정 모두 macro-F1 차이가 확인되지 않았고, SHD에서는 등록한 late additive fusion의 test accuracy가 더 높았다.

## P2-2. L의 우위를 state의 결합 위치 하나에 귀속할 수 없다

**근거**

- `prompt_results_BL.md:37–38,43–45`
- `prereg_entry_qa30.md:130–135,208`
- 등록 commit `classification/model.py:1270–1278,1295–1300,1722–1726`
- 등록 commit `classification/layers.py:272–277,363–369`
- `runs/L_seed123/model+info+per+layer.txt:23,38–45`

실제 경로는 다음과 같다.

| 구성 | F | L |
|---|---|---|
| Query | `q_bn(state)` | `q_bn(u0)` |
| Output projection neuron 입력 | `BN(W_proj a)` | `BN(W_proj a) + lf_bn(state)` |
| 생성 parameter | 390,144 | 390,400 |
| 사용 parameter | 300,544 | 300,800 |

`u0`는 현재 token의 Neocortex embedding 입력 전류다. L에는 `lf_bn`이 추가되며 affine parameter가 256개 늘어난다. 선택 checkpoint에서도 이를 확인했다.

특히 **“before the output projection”은 구현 위치가 부정확하다.** L은 projection linear와 BN을 거친 뒤, projection LIF neuron 직전에 state를 더한다.

따라서 다음 세 가지를 구별해야 한다.

- 등록한 L 구성 전체가 F보다 높았다는 결론은 성립한다.
- state를 더하는 위치 자체가 정확도 차이의 원인인지는 분리되지 않았다.
- F − S와 L > F를 결합해 carried state의 효용을 별도로 입증할 수 없다. SHD에 L의 대응 memoryless 또는 shuffled control이 없기 때문이다.

축 1의 “기본값으로 둔 것이 정확도 손실과 함께 나타났다”는 **“이 recipe에서 F의 관측 정확도가 L보다 낮았다”**로 좁히는 것이 적절하다.

Contribution에는 직접 membrane query를 구현했다는 설계 사실과 비교 결과를 남길 수 있다. 핵심 contribution의 유지·격하 결정까지 이번 실험이 정하지는 않는다.

## P2-3. Validation 궤적은 확인되지만 선택 잡음의 기여는 확인되지 않았다

**근거**

- `prompt_results_BL.md:33`
- `recompute/traj_qa30.txt:2–6,14,23,29–30,33–39`
- `runs/D_seed2026/best_log_0.csv:51`
- `runs/D_seed123/best_log_0.csv:21,51`
- `runs/L_seed7/best_log_0.csv:51`
- `runs/S_seed2026/best_log_0.csv:51`

독립 재계산한 **조건별 5-seed 평균**은 다음과 같다.

| 조건 | Validation 최고 평균 | 최고 → epoch 49 하락 | Train CE@49 |
|---|---:|---:|---:|
| F | 71.78% | 6.12%p | 0.0168 |
| M | 67.35% | 6.70%p | 0.0220 |
| S | 66.41% | 6.70%p | 0.0301 |
| P | 70.08% | 5.27%p | 0.0196 |
| L | 77.44% | 5.66%p | 0.0117 |
| D | 68.46% | 8.95%p | 0.0324 |

초안의 0.012–0.032와 5–9%p는 조건 평균을 반올림한 범위로 맞다. 개별 run 범위는 각각 **0.007671–0.045020**, **0–17.775%p**다. D seed 2026은 epoch 49 자체가 최고다.

F seed 42의 validation 최고가 68.44%로 가장 낮고 test는 83.66%로 두 번째라는 관찰도 맞다.

다만 최고값을 선택했으므로 최고와 마지막 epoch의 차이가 양수인 것은 선택 규칙 자체의 영향도 받는다. 다른 validation 화자나 다른 선택 규칙에서의 test 결과가 없어 선택 잡음이 실제 seed 차이에 얼마나 기여했는지 분리할 수 없다.

**수정안**

> 사후 기술에서 조건별 5-seed 평균 train CE는 epoch 49에 0.0117–0.0324였고, validation accuracy는 각 run의 최고값보다 평균 5.27–8.95%p 낮았다. F의 validation 최고값과 test accuracy의 seed 순위는 일치하지 않았다. 단일 화자에 의한 checkpoint 선택이 결과 변동에 기여했을 가능성은 있으나 그 크기는 확인하지 않았다.

## P2-4. 특징 baseline 문장에서 수치 순서와 특징 구성을 고쳐야 한다

**근거**

- `prompt_results_BL.md:39`
- `prereg_entry_qa30.md:72–75,155–159`
- `code/shd_feature_baseline_qa30.py:35–47,80–88`
- `raw/qa30_feat_raw.txt:1`
- `results/summary.md:32`

초안은 F를 먼저 언급한 뒤 `54.06% 대 80.76%`로 적어 주어 순서와 숫자 순서가 반대다. 특징 설명에서는 총 spike count 1개가 빠졌다.

실제 704개 특징은 다음과 같다.

- 총 spike count 1개
- channel별 spike count 700개
- 시간 centroid, duration, 마지막 활성 bin 3개

저장 확률 재계산 결과는 1,224/2,264, accuracy 54.0636%, macro-F1 53.8409%다. F − baseline은 +26.6961%p다.

판정기 자체가 생성하는 “순서 정보를 쓰지 않는” 문장도 시간 요약 단서가 없어 단독 인용하면 §1을 충족하지 못한다.

**수정안**

> F의 평균 test accuracy는 80.76%였고, 총 spike 수·channel별 spike 수와 세 가지 시간 요약을 사용하는 logistic regression은 54.06%였다. 이 분류기는 frame sequence를 직접 입력받지 않는다. 해당 비교는 보고용이다.

## P2-5. 등록 전 열람 범위와 활성 문턱의 결정 시점을 결과에도 공개해야 한다

**근거**

- `prereg_entry_qa30.md:26–34,257–275,277–294`
- `raw/qa30_smoke_raw_committed.txt:1–7`
- `prompt_results_BL.md:34,47–49`

현재 공개 초안에는 통합 시 판정기 변경과 재감사 부재만 들어 있다. §9의 중요한 내용이 빠졌다.

최소한 다음 사항은 결과 기록에도 들어가야 한다.

1. 등록 전 SHD 1-epoch smoke에서 6조건의 공식 test 수치를 계산하고 열람했다. F 33.9664%, L 42.8445% 등도 이미 공개된 수치다.
2. 10% 활성 문턱과 p7의 문서 고정은 round 1 smoke 이후였다.
3. 특징 baseline의 validation 성능은 등록 전에 열람했다.
4. MIT-BIH와 ETTh1 저장 checkpoint에 대한 전체 test 재평가는 기존 점검 지침의 범위를 넘었으며, 별도 예외 승인이 없었다.
5. 등록 기록상 정식 50-epoch 결과와 특징 baseline test는 사전에 열람하지 않았다.

따라서 예상 채점은 **“§8에서 사전으로 분류한 항목 12/16”**이라고 쓰는 것이 정확하다. 이를 모든 test 정보에 대해 완전히 blind였던 예측으로 표현하면 안 된다.

## P2-6. 활성 fail에 동반되는 진단과 불리한 부분 집합 결과를 함께 보고해야 한다

**근거**

- `prereg_entry_qa30.md:228–240,344–350`
- `results/summary.md:38–47,53–58`
- `results/decision.json:931–937`
- `recompute/traj_qa30.txt:7–11,17–21`
- `code/train_shd_qa30.py:190–219`
- `runs/{M,P}_seed42/diag.csv:2,28–29`

### 활성 진단

M과 P 모두 다섯 seed 전체에서 epoch −1의 Neocortex 세 site가 `silent = 1.0`이었다. 선택 epoch에서도 마지막 층의 silent 비율은 상당히 높았다.

| 진단 | F | M | P |
|---|---:|---:|---:|
| 선택 epoch 마지막 층 silent 비율 | 0–1.56% | 39.06–69.53% | 50.00–71.09% |
| 선택 epoch query norm | 12.05–12.83 | 9.02–11.63 | 10.04–11.08 |
| P 위치표 Frobenius norm | — | — | 8.90–11.10 |

이 진단은 **validation 첫 256개**에서 측정했다. 활성 판정에 쓰는 `rho_neo`는 전체 test의 원소 가중 평균이다.

P의 위치표는 실제로 0에서 변했으며 query norm도 0이 아니다. 활성 fail을 근거로 위치 정보가 전혀 사용되지 않았다거나 Neocortex 경로가 완전히 죽었다고 결론 내릴 수 없다.

§7.3에 따라 선택 epoch 진단과 P 위치표 norm은 등록된 보고 항목이다. `traj_qa30.py`에서 추가한 epoch 49 및 마지막 5 epoch 궤적 분석과 구분해야 한다.

### F − L의 화자별 비대칭

등록된 화자별 관측 평균을 재계산하면 다음과 같다.

| 화자 | F | L | F − L |
|---|---:|---:|---:|
| 4 | 71.09% | 78.44% | −7.36%p |
| 5 | 84.85% | 83.85% | +1.00%p |
| 4·5 합산 | 78.12% | 81.21% | −3.087%p |

화자 4·5 합산은 seed 방향 2/3으로 `no clear difference`다. 전체 test의 `reversed`를 유지하되, 두 unseen speaker에서 일관된 L 우위로 확대해서는 안 된다.

F − D 역시 seed 123에서 전체 test는 +0.93%p지만 화자 4·5 합산은 −0.43%p다. F − S의 seed 1024 차이는 전체 test 정답 **5건**에 불과하다.

이 수치는 주 판정의 변경 사유는 없지만 결과의 이질성을 보여주므로 결과 기록에 함께 남길 가치가 있다.

## P2-7. Manifest와 fail-closed 검증 범위가 등록문보다 좁다

**근거**

- `prereg_entry_qa30.md:198,250–253`
- `code/summarize_qa30_shd.py:83–96,327–408,535–556,637–639`
- `results/manifest.json:1–12,181–188`
- `runs/F_seed123/artifact_sha256.txt:1–4`

가장 명확한 등록문과 구현의 차이다.

| 항목 | 실제 판정기 동작 |
|---|---|
| `checkpoint.pth` | 존재 및 hash 확인. P는 위치표 shape도 확인 |
| `config.pt` | 지정된 key와 대부분의 자료형 확인 및 hash |
| `test_probs.npz` | 확률·label·count·macro-F1 재계산 및 hash |
| `best+model.pt` | 존재 확인만 함. manifest hash 없음 |
| run별 CSV·로그 | 일부 내용 확인. manifest hash 없음 |
| `feature_test_probs.npz` | 지표 재계산. manifest hash 없음 |
| 특징 baseline `raw.txt` | `feat_sha256`으로 저장 |

판정기 주석 `:24–26`도 두 weight 파일 hash를 manifest에 넣는다고 설명하지만 실제 저장은 `:407–408`의 세 개뿐이다.

추가로 다음 검증 공백이 있다.

- `:327–332`의 config 검사는 전체 config를 검증하지 않는다. F의 실제 config 164개 key 중 지정 검사는 51개다. `num_layers`, `max_lr`, `best_val_acc` 등은 이 검사에 포함되지 않는다.
- `:332`의 `(cfg[k] or 0) != w`는 `neo_mcal`과 `neo_key_neo`에 대해 `None`, `False`, 빈 문자열, `0.0`도 허용할 수 있다. 엄격한 integer 0 검사는 아니다.
- `:341–343`은 지정된 17개 필드의 정확한 집합 대신 RESULT와 겹치는 필드가 17개 이상인지 확인한다.
- `:368–394`는 `speaker_result.csv`의 모든 화자 열과 `diag.csv`의 정확한 열 구성을 확인하지 않는다. `attn_ops.csv`도 양수 여부만 확인하며 energy 산식을 재검증하지 않는다.
- `:549–553`의 특징 baseline 확률 검사는 음수와 행 합을 확인하지 않는다. `macro_f1`에 대한 명시적 finite 검사도 없다.

**이번 실행의 실물 검증 결과는 정상이다.** 위 항목 중 실제 값에 대해서는 백업에서 추가 확인했다. 30개 config 모두 `neo_mcal`과 `neo_key_neo`가 integer 0이고 `num_layers=1`, `max_lr=0.005`이며 선택 epoch와 `best_val_acc`도 일치한다.

결과에는 등록문보다 좁은 manifest 범위를 밝히고 별도 보관 hash를 함께 명시하는 것이 적절하다.

## P2-8. Dataset hash와 test 순회 횟수의 설명을 정정해야 한다

**근거**

- `prereg_entry_qa30.md:106,122,209–210,248`
- `code/scripts_qa30_shd_driver.sh:80–84`
- `code/train_shd_qa30.py:51–79,264–282,370–384`
- `code/rhythm_eval.py:85–100`
- `code/shd_feature_baseline_qa30.py:70–75`
- `code/summarize_qa30_shd.py:295–306`

등록문 §3은 driver, trainer, judge, 특징 baseline이 각각 dataset SHA256을 확인한다고 적었다.

실제 trainer `shd_data()`는 NPZ를 읽고 shape·분할·class 등을 확인한다. **trainer 자체의 SHA256 검사는 없다.** 나머지 세 곳은 확인한다. 감사에서 읽은 dataset hash도 등록값과 일치한다.

또한 선택 weight에 대한 **성능 평가 1회**는 맞다. 전체 test forward는 다음 세 경로에서 수행된다.

1. `rhythm_eval.predict()`에서 성능과 firing rate 측정
2. `get_model_complexity_info()`에서 syops 측정
3. `attention_ops()`에서 QKᵀ·AV 연산 측정

세 번째 순회는 `final_test()` 밖에 있다. §7.4의 `final_test()` 자체에 대한 서술은 성립하지만 전체 실행의 test 순회를 두 번으로 설명하면 부정확하다.

**수정안**

> 선택한 checkpoint 하나에 대해 공식 test 성능을 한 번 평가했다. 별도로 syops와 attention 연산 측정에 각각 test를 한 번 더 순회했다. 저장 확률 재검증에는 추가 model forward를 사용하지 않았다.

---

# P3 — 사소한 오류 및 잠재적 분기 차이

## P3-1. 판정기 label의 현재 결과는 맞지만 모든 분기의 문구가 §7.3과 같지는 않다

**근거** `prereg_entry_qa30.md:228–239`, `code/summarize_qa30_shd.py:450–503`, `recompute/recompute_qa30.py:97–115`.

순서·위치 label은 `better / no clear difference / worse`의 9개 조합과 P 활성 세 상태를 직접 대입해 확인했다. 현재 결과를 포함해 주요 label 분류가 맞다.

아래 차이는 남는다.

| 분기 | 등록문 | 판정기 |
|---|---|---|
| F − D no clear, bar pass | `bar only` | `not shown (adoption bar passed)` |
| F − L no clear | 접근 경로 실현, 정확도 우위 미확인 | 정확도 우위 미확인만 출력 |
| M 활성 fail | 기억 기여로 해석하지 않는 수치 비교 | `reported, not interpreted alone` |

특히 F − D의 가상 `no clear + pass` 입력에서 판정기는 실제로 `F - D not shown (adoption bar passed)`를 반환했다. Coordinator 재계산은 이 경우 `bar only`를 반환한다.

또한 mixed 분기가 먼저 실행되므로 S가 worse이고 P가 better이면서 P 활성 fail인 경우, label 문자열 자체에는 P 수치 제한이 붙지 않는다. `allowed()`는 이 경우에도 P 우위 문장을 차단한다.

현재 F − D는 `better + pass`이므로 양쪽 모두 `shown`이다. F − L도 `worse`이므로 `reversed`가 정확하다. 기억 note는 초안의 한국어 표현이 등록 취지를 더 정확히 전달한다.

## P3-2. Driver의 stage 경계 검사와 배타적 생성 설명에 작은 차이가 있다

**근거** `prereg_entry_qa30.md:184–190`, `code/scripts_qa30_shd_driver.sh:66–79,89–130`.

- Stage 1·2는 각각 실행 전후에 `clean; head_ok`를 호출한다.
- Stage 3 직전에는 독립적인 재호출이 없다. Stage 2 종료 검사인 103행이 직전 검사 역할을 하며, stage 3 종료 뒤에는 124행에서 검사한다.
- Judge 종료 뒤에도 130행에서 검사한다.
- 97행의 `(set -o noclobber; cp ...)`는 `cp`가 기존 `.registered` 파일을 덮어쓰는 것을 막는 구현이 아니다.

따라서 “각 stage 전후에 독립적으로 HEAD와 tracked 상태를 로그로 남겼다”는 표현은 피한다. 실제 등록 queue 백업과 job 기록은 모두 일치했다.

## P3-3. “273개 불일치 0”의 검증 범위를 정확히 표시해야 한다

**근거** `recompute/recompute_qa30.py:163–229`, `recompute/recompute_qa30.out:44`, `code/summarize_qa30_shd.py:614–630`.

Coordinator 재계산의 파일 쓰기 부분을 제외하고 메모리에서 다시 실행했다. `.out`과 `_values.json`을 그대로 재현했으며 **273개 비교, 불일치 0**이 맞다.

다만 다음 제한이 있다.

- 보고용 10개 차이의 4-corner는 coordinator 코드가 재계산하지 않는다. 205행에 명시돼 있다. 이번 감사에서는 별도로 계산해 전부 확인했다.
- 273개에는 근사 허용 오차 비교와 label 의미 비교가 포함된다.
- 판정기의 cell accuracy는 6자리 raw 평균이다. 정확한 count 평균과 미세하게 다르다. 예를 들어 F는 80.75972% 대 80.7597173%다.
- `comparisons["F - P"]["reading"]`의 `shown`은 accuracy 차원에서의 출력이다. 최종 해석은 P 활성과 `labels`를 함께 읽어야 한다.

현재 보고 정밀도에서는 숫자가 바뀌지 않는다. “판정기와 독립 구현이 모든 분기와 산출물에서 완전히 일치한다”는 표현만 피하면 된다.

---

# 독립 재현 결과

## 1. 주 지표·energy·bar

`raw/qa30_raw.txt:1–30`에서 정답 수를 복원한 뒤 정확한 분수로 계산했다. seed 순서는 42 / 7 / 2026 / 123 / 1024다.

| 비교 | seed별 정답 수 차이 | 평균 %p | +/− | 판정 | Energy 비 | Bar |
|---|---|---:|---:|---|---:|---|
| F − S | 277 / 293 / 244 / 124 / 5 | +8.330389 | 5/0 | better | 0.998322 | pass |
| F − P | 157 / 213 / 204 / 55 / −69 | +4.946996 | 4/1 | better | 1.003262 | pass |
| F − L | −42 / −5 / 70 / −152 / −201 | −2.915194 | 1/4 | worse | 0.998906 | below |
| F − M | 166 / 212 / 305 / −31 / −64 | +5.194346 | 3/2 | no clear difference | 1.003126 | pass |
| F − D | 336 / 234 / 162 / 21 / 86 | +7.411661 | 5/0 | better | 1.229664 | pass |

판정기 `results/decision.json:5–149` 및 coordinator `recompute/recompute_qa30_values.json`과 일치한다.

Energy 반자리 보류를 정확한 소수 분수로 다시 계산한 결과도 다음과 같다.

| 비교 | Energy 비 최솟값 | 최댓값 |
|---|---:|---:|
| F − S | 0.9983222463 | 0.9983222555 |
| F − P | 1.0032621173 | 1.0032621266 |
| F − L | 0.9989057320 | 0.9989057413 |
| F − M | 1.0031256376 | 1.0031256469 |
| F − D | 1.2296643602 | 1.2296643729 |

모두 1.5 경계에서 멀다. F − L은 accuracy 조건에서 bar를 통과하지 못한다. **withheld 0건**이다.

F − D의 syn energy는 F가 약 **22.97% 높다.** Bar pass를 energy 이득으로 표현하면 안 된다. 사용 parameter도 F 300,544개, D 192,256개다.

## 2. 활성 및 등록 판독

`raw/qa30_raw.txt:1–30`, `results/decision.json:294–393` 대조 결과다.

| 조건 | seed별 rho 비 | 4-corner 전체 범위 | 결과 |
|---|---|---|---|
| M/F | .02136 / .01108 / .01437 / .01060 / .01826 | .010601–.021366 | fail |
| P/F | .00955 / .00789 / .01204 / .00902 / .00848 | .007892–.012042 | fail |

각 seed에서 네 모서리 모두 문턱 0.1보다 낮았다. `neuron_energy.csv`의 층별 `rho`와 원소 수를 이용해 가중 평균을 다시 계산한 결과도 raw와 일치한다.

판정기의 활성 함수는 실질적으로 두 극단 모서리를 검사한다. 해당 부등식의 단조성 때문에 네 모서리 검사와 동치다.

최종 판독도 전부 맞다.

- **순서·위치** — F − S better, F − P better 수치만, P 활성 fail로 consistent 차단.
- **결합** — reversed.
- **기억** — F − M no clear difference, bar pass, M 활성 fail로 기억 기여 해석 금지.
- **F − D** — shown.
- **Flags** — 없음.

보고용 10개 행도 4-corner에서 모두 판정이 유지됐다. `results/summary.md:38–47`의 수치와 일치한다.

## 3. 저장 확률 검증

백업의 모든 `test_probs.npz`에서 확률 shape, finite, 비음수, 행 합, unit 순서, 원래 `y_test` 일치를 확인했다. 전체 confusion matrix, 20-class F1, macro-F1, 부분 집합 및 개별 화자 accuracy를 재계산했다.

**30/30 일치.** 별도 특징 baseline도 일치한다.

요청한 네 run의 상세 결과다.

| Run | 전체 정답 / 2264 | Accuracy | Macro-F1 | 화자 4·5 / 1840 | 학습 화자 / 381 | 화자 9 / 43 |
|---|---:|---:|---:|---:|---:|---:|
| F 123 | 1744 | 77.0318% | 76.4124% | 1357 | 353 | 34 |
| L 123 | 1896 | 83.7456% | 83.2467% | 1493 | 368 | 35 |
| F 1024 | 1696 | 74.9117% | 74.4701% | 1329 | 338 | 29 |
| L 1024 | 1897 | 83.7898% | 83.3723% | 1504 | 360 | 33 |

근거는 `raw/qa30_raw.txt:22,24,28,30`, 해당 `runs/*/speaker_result.csv:2`, `results/manifest.json:37–48,67–78`이다.

특히 seed 123·1024의 F − L 정답 차이가 합계 −353건이다. 5-seed 전체 합계는 −330건이다. 큰 평균 차이가 이 두 seed에 집중됐다는 기술은 가능하다. 등록된 5-seed 판정은 그대로 유지한다.

절대 accuracy 평균 F 80.76%, M 75.57%, S 72.43%, P 75.81%, L 83.67%, D 73.35%도 모두 맞다.

## 4. 실행 무결성·gate

| 검사 | 독립 감사 결과 |
|---|---|
| 등록 tag | `72a795f44b6e660f4bf53beb9fafa27c9e421aaf` 일치 |
| 등록 순서 | Git commit 03:36:55, driver 시작 03:37:30 |
| 코드 | 새 코드 8개, 공유 `rhythm_eval.py`, smoke, 공유 diff 모두 등록 commit과 일치 |
| Gate | F·D seed 42 각각 38 field, 제외 3개 외 35/35 문자열 일치 |
| Stage 1 | 2개 job 각 1회, rc 0, GPU 0에서 2개 |
| Stage 2 | 30개 job 각 1회, rc 0, GPU 0·3 각각 15개 |
| 동시 실행 | GPU 0·3에서 각각 최대 4개 |
| Stage 3 | CPU feature RESULT 1개, converged=1 |
| Judge | rc 0, flags 없음 |
| 선택 checkpoint | 30/30 최초 최고 validation epoch 일치 |
| Manifest hash | 기록된 run별 90/90 일치 |
| 별도 보관 hash | `artifact_sha256.txt` 120/120 일치 |
| 백업 | 563/563 hash 일치, 제공된 run text 300개 전부 백업과 일치 |

근거 파일은 다음과 같다.

- `code/run_worktree_HEAD.txt:1–2`, `code/run_worktree_status.txt` 0 byte
- `log/driver_stdout.txt:1–9,72`
- `log/pool-s1.txt:1–8`, `log/pool-s2.txt:1–120`, `log/pool_all.txt:1–200`
- `results/jobs-s1.txt:1–2`, `results/jobs-s2.txt:1–30`
- `code/scripts_qa30_shd_driver.sh:49–79,89–132`
- `code/summarize_qa30_shd.py:232–263`
- 백업 `wt-qa30run_sha256.txt:1–564`

Gate의 committed smoke SHA256도 `a938342727f3936527856a556b13d1f4191603b3220189b27ea351151cbc00bb`로 일치한다. 판정기의 `gate()`를 읽기 전용으로 다시 호출해 PASS를 확인했다.

실제 동점 처리 사례인 S seed 42에서는 epoch 20과 21의 validation accuracy가 모두 0.684401이었다. 최초인 epoch 20을 선택했다. `runs/S_seed42/best_log_0.csv:22–23`, `best_epoch.txt:1`과 일치한다.

Pool의 `libtinfo.so.6` 경고는 각 job에 있었으나 job 실패, 누락, 중복과 연결되는 증거는 없다.

## 5. 예상 채점

`prereg_entry_qa30.md:255–275`, `recompute/recompute_qa30.py:135–159`를 대조했다.

| 사전 항목 | 방향 | 범위 | Label | 적중 |
|---|---|---|---|---:|
| p1 F − M | 맞음 | 맞음 | 틀림 | 2/3 |
| p2 F − D | 맞음 | 맞음 | 맞음 | 3/3 |
| p3 F − S | 맞음 | 맞음 | 맞음 | 3/3 |
| p4 F − P | 맞음 | 맞음 | 맞음 | 3/3 |
| p5 F − L | 채점 제외 | 틀림 | 틀림 | 0/2 |
| p8 F absolute accuracy | — | 맞음 | — | 1/1 |
| p9 화자 비교 | 틀림 | — | — | 0/1 |
| **합계** | | | | **12/16** |

세부 해석도 coordinator가 맞다.

- **p4** — +4.946996 < +8.330389이므로 범위 적중이다. P 활성 fail은 p4의 accuracy verdict 예상을 무효화하지 않는다. 활성에 따른 통합 판독은 p6이다.
- **p5** — 등록표가 방향 채점을 명시적으로 제외했다.
- **p9** — 화자 9 validation은 선택 epoch의 `val_acc_best`가 맞다. F의 화자 4·5 test는 7,187/9,200 = 78.1196%, 화자 9 validation은 2,968/4,135 = 71.7775%다. 따라서 예측 실패다. 공식 test에 포함된 화자 9의 43개 평균 74.42%와 구별해야 한다.
- **p10** — 두 조건을 한 범위 항목으로 채점하는 것이 타당하다. 결과는 1.004948과 1.229664다.
- **p11** — 방향과 label 모두 관측 후 항목이다.

관측 후 p6·p7·p7b·p10 각 1개와 p11 두 개를 합해 **6/6**이 맞다.

---

# 고친 KR / EN 문장 제안

## KR

> SHD에서 처음 1초를 10 ms bin 100개로 나누고 relative position bias를 끈 상태로 다섯 seed를 평가했다. 각 run의 checkpoint는 학습 자료에서 제외한 화자 9의 validation accuracy로 선택했다. 정상 순서로 학습한 F의 평균 test accuracy는 80.76%로, Neocortex 입력 순서를 섞어 재학습한 대조 S보다 8.33%p, frame 순서에 불변인 Spikformer(DE)보다 7.41%p 높았다. 두 비교 모두 다섯 seed에서 F가 높았다.
>
> 등록한 late additive fusion 모델 L의 평균 test accuracy는 83.67%로 F보다 2.92%p 높았으며, 다섯 seed 중 네 개에서 L이 높았다. L은 현재 token의 입력 전류를 query의 원천으로 사용하며, 별도 BatchNorm을 거친 Neocortex state를 output projection의 LIF neuron 직전에 더한다. 두 모델은 query의 원천과 결합 경로, BatchNorm 및 parameter 수가 함께 달라지므로 결합 위치 자체의 효과는 분리되지 않았다.
>
> Memoryless 대조 M과 학습 절대 위치를 추가한 memoryless 대조 P는 모두 등록한 Neocortex 활성 검사를 통과하지 못했다. 따라서 이들 비교에서 기억 기여나 위치 정보에 관한 결론을 내리지 않았다. F와 S의 재학습 비교만으로 학습된 F가 평가 시 순서 정보를 이용하는지도 확정할 수 없다.

## EN

> On SHD, we evaluated five seeds using 100 bins of 10 ms over the first second, with relative position bias disabled. For each run, we selected the checkpoint with the highest validation accuracy on speaker 9, held out from training. F achieved a mean test accuracy of 80.76%, exceeding the retrained Neocortex-order shuffle control S by 8.33 percentage points and the frame-order-invariant Spikformer(DE) by 7.41 percentage points. F scored higher in all five seeds in both comparisons.
>
> The preregistered late additive fusion model L achieved 83.67% mean test accuracy, exceeding F by 2.92 percentage points and scoring higher in four of five seeds. L derives its queries from the current token's input current and adds the separately batch-normalized Neocortex state immediately before the output projection's LIF neuron. The comparison jointly changes the query source, fusion pathway, batch normalization, and parameter count, so it does not isolate the effect of fusion location.
>
> Both the memoryless control M and its learned absolute-position variant P failed the preregistered Neocortex activity check. We therefore restrict these comparisons to numerical results and draw no mechanistic conclusions about memory or positional information from them. The retraining comparison between F and S also leaves open whether the trained F relies on temporal order at evaluation time.