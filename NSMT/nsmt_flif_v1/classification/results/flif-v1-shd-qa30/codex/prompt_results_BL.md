# Codex 결과 감사 BL — qa30 (E32, SHD 외부 기전 검증) 등록 실행 결과

너는 이 프로젝트의 결과 감사자다. 결과 숫자, 판정, 그리고 내(coordinator) 읽기 초안을 독립적으로 검증해 달라. **`NSMT/docs/ASSESMENT.md`에 append 금지.** 어떤 file도 고치지 말고 읽기만 한다. 답은 한국어로 쓰고, paper 용어는 영어로 둔다. (너는 계획 감사 BD와 같은 역할이다. 이번에는 결과 감사다.)

## 무엇이 돌았나
- 사전 등록: `prereg_entry_qa30.md`(log 2026-12-23 03:34 항목 전문; 조건 §4, 판정 §7, 허용 · 금지 §1, 예상 §8, 점검 공개 §9, 한계 §14). 등록 tag `exp/nsmt-flif-neo-20261223-qa30-prereg` = 72a795f44.
- 실행: tag에 고정한 worktree `wt-qa30run`(HEAD `code/run_worktree_HEAD.txt`, 추적 file 상태 `code/run_worktree_status.txt` = 빈 file)에서 `qa30_shd_driver.sh 0,0,0,0,3,3,3,3`. stage 1 gate(F · D seed 42, 1 epoch) 03:37:31–03:39:00 PASS → stage 2 등록 30 run 03:39:00–07:08:30, RESULT 30 / 30 → stage 3 특징 baseline 07:08:30–07:08:37 → judge rc 0 07:08:38. driver stdout `log/driver_stdout.txt`, pool log `log/pool_*.txt`, job 상태 `results/jobs-s*.txt`.
- 원자료 `raw/`: 등록 30행, gate 2행, 특징 baseline 1행, gate 기준인 committed smoke 7행.
- 판정기 출력 `results/{summary.md,decision.json,manifest.json}`.
- 실행 폴더 text 산출물 `runs/<cond>_seed<s>/`: logargs, best_log_0.csv(validation = 화자 9, 827개), diag.csv, speaker_result.csv, final+result.csv, attn_ops.csv, best_epoch.txt, neuron_energy.csv, confusion_matrix.csv, model+info+per+layer.txt, `artifact_sha256.txt`(checkpoint · config · test_probs.npz의 sha256; manifest와 대조 가능). checkpoint와 test_probs.npz 자체는 복사하지 않았다(필요하면 `/dev/shm/claude_scratch_29521dc8/wt-qa30run/NSMT/nsmt_flif_v1/classification/log/flif-v1-shd-qa30/SHD/261223/` 아래 원본을 읽기만 해도 된다; 특징 baseline 확률은 `.../classification/results/flif-v1-shd-qa30-feat/feature_test_probs.npz`, y_test는 `.../classification/dataset/shd/shd_bin10ms_1s.npz`).
- code `code/`: 새 qa30 file 8개(경로의 `/`를 `_`로 바꿈), 공유 `rhythm_eval.py`(변경 없음, final_test 참고용), 공유 3 file의 `git diff ed2189d07 72a795f44`(`shared_diff_*.diff`, `diffstat_*.txt`).
- 내 독립 재계산 `recompute/recompute_qa30.py` + `.out` + `_values.json`: 등록 text(§3, §4.2, §7, §8)를 보고 썼다. **공개: 쓰기 전에 판정기의 rule / cmp_acc / activity 함수(summarize_qa30_shd.py 413–480행)를 field 배치 확인용으로 읽었다.** raw 행에서 k = round(acc × 2264)를 되살려 정확한 분수로 F − {M,S,P,L,D}, 규칙, bar(energy 반자리 보류), M · P 활성(seed마다 4 모서리), 순서 · 결합 · 기억 · F − D label, 특징 baseline(확률 npz에서 accuracy와 macro-F1), 보고용 행, cell 평균, 예상 채점을 계산했다. 판정기 json 비교 block은 json 구조를 본 뒤에 덧붙였다. **273개 값 불일치 0.**
- 사후 기술(등록 안 됨, 판정 없음) `recompute/traj_qa30.{py,txt}`: validation 궤적(최대 · 그 epoch · epoch 49 · 45–49 평균), train CE, 선택 epoch의 diag(q_norm, silent 비율), P 위치표 norm(선택 checkpoint에서 읽음). test 값은 계산하지 않았다.

## 판정기 출력 요약 (주 지표 = 공식 test accuracy, %p; seed 42 / 7 / 2026 / 123 / 1024)
| 비교 | seed별 | 평균 | + / − | 판정 | energy F / C | bar | 등록 판독 |
|---|---|---|---|---|---|---|---|
| F − S | +12.23 / +12.94 / +10.78 / +5.48 / +0.22 | +8.330 | 5 / 0 | better | 0.998× | pass | shown |
| F − P | +6.93 / +9.41 / +9.01 / +2.43 / −3.05 | +4.947 | 4 / 1 | better | 1.003× | pass | 수치만(P 활성 fail) |
| F − L | −1.86 / −0.22 / +3.09 / −6.71 / −8.88 | −2.915 | 1 / 4 | worse | 0.999× | below | reversed |
| F − M | +7.33 / +9.36 / +13.47 / −1.37 / −2.83 | +5.194 | 3 / 2 | no clear difference | 1.003× | pass | 수치 비교(M 활성 fail) |
| F − D | +14.84 / +10.34 / +7.16 / +0.93 / +3.80 | +7.412 | 5 / 0 | better | 1.230× | pass | shown |
- 활성: M · P 모두 fail(rho_neo / rho_neo(F) M 0.011–0.021, P 0.008–0.012; 문턱 0.1).
- label: 순서 · 위치 "F − S better; F − P better 수치만 (P 활성 fail): consistent 차단"; 결합 "reversed"; 기억 note "F − M not shown (bar pass), M 활성 fail → 기억 기여로 해석하지 않는 수치 비교"; F − D shown. flags 없음.
- 절대값(5-seed 평균 test acc): F 80.76, M 75.57, S 72.43, P 75.81, L 83.67, D 73.35, 특징 baseline 54.06(F − baseline +26.70, 5 / 0, 보고만).
- 보고용(4 모서리): F − L acc_unseen45 −3.087(2 / 3, no clear), macro-F1 −2.944(1 / 4, worse); F − M 두 지표 모두 no clear; F − S · F − D · F − P는 better(F − P macro-F1 4 / 1).

## 내 읽기 초안 (감사 대상)
**0. 먼저 나쁜 결과 / 틀린 예상**
- **결합은 reversed다.** 등록한 late additive fusion L(query = 현재 token 입력 전류, Neocortex state는 output projection neuron 앞에서 더함)이 F(reset 전 membrane을 query로)보다 뚜렷하게 높았다: F − L −2.915 %p, 5 seed 중 4개에서 L이 높음. MIT-BIH qa16에서는 not shown(bias 끔 +0.044, 켬 −0.107)이었다. 지금까지 두 자료 어디에서도 직접 membrane query가 late fusion보다 높았던 적이 없고, SHD에서는 낮다. "직접 query가 더 나은 결합 방식"이라는 문장은 쓸 수 없다.
- F − M은 not shown(+5.194, 3 / 5; seed 123 · 1024 음수)이고 M 활성 fail이라 수치 비교로만 남는다.
- F − P는 수치상 better지만 P 활성 fail이라 등록 label이 consistent로 가지 못한다.
- F의 seed 간 편차가 크다: test 83.66 / 83.61 / 84.58 / 77.03 / 74.91, 선택 epoch 42 / 32 / 38 / 19 / 13. validation(화자 9 한 명) 최대가 test 순위와 맞지 않는다(F seed 42 validation 최대 68.44로 가장 낮지만 test는 높음). 모든 조건에서 train CE가 epoch 49에 0.012–0.032로 내려가고 validation이 최대에서 5–9 %p 떨어진다(사후 기술). 선택 잡음이 seed별 차이에 섞인다.
- 예상: 사전 항목 12 / 16. 틀린 것 p1 label(better 예상 → no clear), p5 범위와 label(|평균| < 0.5, no clear 예상 → −2.915, worse), p9(화자 4 · 5 test 78.12 %가 F의 화자 9 validation 최고 71.78 %보다 낮을 것으로 예상 → 높음). 관측 후 항목 6 / 6(p6, p7, p7b, p10, p11 방향 · label)은 사전 예상으로 세지 않는다. 내 재계산 script의 첫 판은 p11 방향을 사전 항목으로 셌다가 고쳤다(§8 표에서 p11 행 전체가 관측 후).

**1. 쓸 수 있는 문장 (§1 허용 표)**
- KR: "SHD(10 ms bin 100개, 상대 위치 bias 끔, 5 seed, 화자 9 validation으로 checkpoint 선택)에서 정상 순서로 학습한 F는 Neocortex 입력 순서를 섞어 학습한 대조(+8.33 %p, 5 / 5 seed)와 frame 순서에 불변인 Spikformer(DE)(+7.41 %p, 5 / 5)보다 test accuracy가 높았다. 같은 조건에서 Neocortex state를 output projection 앞에 더하는 late additive fusion은 F보다 높았다(F − L −2.92 %p, 4 / 5 seed에서 late fusion이 높음)."
- EN: "On SHD (100 bins of 10 ms, relative position bias off, five seeds, checkpoint selected on a held-out training speaker), the model trained with the normal Neocortex input order scored higher test accuracy than the same architecture trained with a shuffled Neocortex order (+8.33 percentage points; five of five seeds) and than the frame-order-invariant Spikformer(DE) (+7.41; five of five). Under the same setting, late additive fusion of the Neocortex state before the output projection scored higher than direct membrane querying (−2.92; late fusion higher in four of five seeds)."
- 특징 baseline(보고만): "F가 frame 순서를 직접 보지 않는 단순 특징 분류기(채널별 spike 수 + 시간 요약 3개, logistic regression)보다 높았다(54.06 % 대 80.76 %)." 특징에 시간 요약이 들어 있다는 단서를 같이 쓴다.
- 금지: "학습된 F가 순서 정보를 사용함을 입증"(S는 재학습 대조라 test 시 순서 사용을 보이지 않는다), "시간 기억이 SHD를 푼다", "직접 membrane query가 더 나은 결합", 순서 · 위치 "consistent", F − M · F − D를 기억 효용으로, "SpikeWeave보다 낫다" · 96.43 %와의 비교 · "SHD에서 경쟁력", 9단계 옛 SHD 수치를 기준으로, 5 seed 규칙을 유의성으로, syops 비로 전체 추론 energy 우위, bias와의 상호작용.

**2. contribution에 주는 함의 (결정은 사용자; 근거만)**
- 축 1("reset 전 membrane state를 직접 query로 쓴다" = 핵심 설계): MIT-BIH에서 정확도 우위 없음, SHD에서는 late fusion이 뚜렷하게 높다. 직접 query는 "구체적 설계"로만 남고, 결합 방식의 우위로 쓸 수 없다. 오히려 SHD에서 이 설계를 기본값으로 둔 것이 정확도 손실과 함께 나타났다는 것을 보고해야 한다.
- L도 Neocortex state를 나르는 모델이다. SHD에서 F − S가 뚜렷하다는 것과 L > F를 함께 보면, "순서대로 쌓인 Neocortex state"를 쓰는 경로가 이 recipe에서 정확도와 함께 나타났지만, 그 state를 query로 쓰는 것보다 output 앞에 더하는 것이 이 자료에서 더 높았다고 읽는다. L − S, L − M은 등록 비교가 아니다(계산하지 않았다).
- 축 2(시간축과 spiking 축 일치): F − S better와 F − D better는 "정상 순서 학습 > 섞은 순서 학습", "순서 불변 기준보다 높음"까지만 말한다. 위치 정보만으로 설명되는지는 P 활성 fail로 판정하지 못했다.

**3. 공개와 한계(초안)**
- 판정기 한 줄 통합 변경(`neo_mcal=0` 확인)은 등록 항목 coordinator 결정 2에 적혀 있다. BD 수정 뒤 · 통합 뒤 재감사는 없었다.
- validation 화자 1명, zero padding · 끝 무음 단서, M · D의 순서 불변, P 위치표는 Neocortex membrane에만, S는 순서 파괴의 한 형태, 5 seed는 고정 test의 학습 잡음, syops energy, linrec float32 rounding, 1 s 이후 spike 버림, 같은 recipe가 조건별 최적이라는 보장 없음, SpikeWeave와 protocol 다름.

## 감사해 줄 것
1. **수치 독립 재현**: raw 30행에서 F − C 차이, 판정, energy 비, bar(반자리 보류 포함), M · P 활성(4 모서리), label을 다시 계산해 판정기와 내 재계산 둘 다와 대조. 가능하면 test_probs.npz 몇 개(특히 F · L seed 123, 1024)에서 accuracy · macro-F1 · 화자 부분 집합을 다시 계산.
2. **판정기 code 검사**: `summarize_qa30_shd.py`의 label 논리가 §7.3 문구와 같은가(특히 순서 · 위치 label 분기, 결합 reversed, 기억 note, F − D bar only 분기), fail-closed(§7.5) 중 실제로 확인하지 않는 항목이 있는가, manifest의 sha256이 `runs/*/artifact_sha256.txt`와 맞는가, gate가 35 field를 실제로 비교했는가.
3. **driver · 실행 무결성**: driver stdout과 pool log에서 job이 정확히 한 번씩, rc 0으로 끝났는가, HEAD · tracked file 검사가 각 stage 전후로 있었는가, slot 사용이 등록(0,0,0,0,3,3,3,3)과 같은가.
4. **예상 채점**: §8 표를 보고 내 채점(사전 12 / 16, 관측 후 6 / 6)이 맞는가. 특히 p9의 "F의 화자 9 validation"을 선택 epoch의 validation 최고(val_acc_best, 827개)로 읽은 것이 맞는가, p4의 범위 조건, p5에서 방향을 채점하지 않은 것.
5. **읽기 초안의 과잉 해석**: 위 0–3의 모든 문장. 특히 (a) "두 자료 어디에서도 직접 query가 높았던 적이 없다"가 기록과 맞는가(MIT-BIH qa16 결과는 log에 있다; 필요하면 저장소 `docs/MODI_PROJECT_LOG.md` 2026-12-15 22:35 항목), (b) L > F에서 "state를 output 앞에 더하는 것이 더 높았다"는 해석이 L의 다른 차이(query 출처, 추가 BN, parameter 수 차이 256개)를 무시하는가, (c) validation 궤적 · 선택 잡음 문장이 사후 기술 범위를 넘는가, (d) 특징 baseline 문장, (e) contribution 함의가 사용자 결정을 앞서 가는가.
6. 내가 빠뜨린 나쁜 결과, 틀린 숫자, 공개해야 할 것.

출력 형식: 맨 위에 판정("그대로 사용" / "수정 후 사용" / "사용 불가")과 P1 / P2 / P3 개수. 그 다음 항목별(P1 = 결론을 바꾸는 오류, P2 = 문장 · 공개 수정 필요, P3 = 사소). 각 항목에 근거 file · 행 · 값을 적는다. 마지막에 고친 KR / EN 문장 제안.
