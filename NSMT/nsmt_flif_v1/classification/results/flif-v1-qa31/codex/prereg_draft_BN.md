# qa31 / E33 사전 등록 초안 v1 — dendrite 제안 1단계: query 읽기 Q0 / Q1 / Q2 (MIT-BIH + SHD)

> 이 문서는 `docs/MODI_PROJECT_LOG.md`에 붙일 사전 등록 항목의 본문 초안이다. 등록 tag는 `exp/nsmt-flif-neo-20261224-qa31-prereg`(SNAPSHOT, 학습 전)로 고정한다. Driver와 MIT-BIH judge가 이 이름을 code에 갖고 있다.
> 1-epoch smoke 수치는 구현 점검용이다. 어떤 판정에도 쓰지 않는다. Q0 / Q1 / Q2의 정식 30-epoch(MIT-BIH) · 50-epoch(SHD) 결과는 아직 아무도 보지 않았다.

## 0. 사용자 요청 원문과 해석

**원문 (12-23 늦은 저녁, 3번):** "dendrite 제안의 1단계(Q0 / Q1 / Q2, MIT-BIH + SHD, 각 5 seed, 30 run)를 사전 등록 / (가) + query에 spike 넣지 않음 마지막 LIF layer의 4개의 dendrite membrane potential을 Linear+BN 통과시킨 것으로 함. (왜? : 시간 + 메모리 측면에서)"

**제안의 출처 (12-23 18:2x, 1번 원문):** "만약에 Neocortex의 마지막 단에서 soma로 4개의 pop을 묶는 것이 아니라, 모든 Neocortex 네트워크 임베딩 레이어 부터 시작해서 soma 없이 dendrite로 이루어져서 연산하는 것은 어때? 연산 하는 내내 tensor의 형태는 [N, B, 4, D]가 되겠지. 그리고 나서 마지막 query가 되는 memebrane potential tensor도 [N, B, 4, D]일텐데 이를 [N, B, 1, 4*D]로 flatten하고 query layer(Linear+BN+Spike)를 통과시켜서 query matrix를 만드는거야. 그리고 바로 key와 dot product연산을 하는 거지." Codex 감사 BM과 내 답(12-23 18:42 항목)이 1단계 Q0 / Q1 / Q2, 2단계 soma 제거 (가) / (나)를 제안했다.

**해석 (coordinator):**
1. 1단계는 사용자가 적은 그대로 Q0 / Q1 / Q2 × MIT-BIH · SHD × 5 seed = 30 run이다.
2. 2단계 사양은 "(가) + query에 spike 없음"이다. (가) = 각 branch가 스스로 발화 · reset하고, 층 사이로 branch spike [N, B, 4, D]를 넘긴다. soma는 없다. query = 마지막 LIF 층의 branch 4개 membrane potential을 [N, B, 1, 4D]로 펴서 Linear + BN에 통과시킨 graded 값이다(spike 없음). 이유(원문): "시간 + 메모리 측면에서". **2단계는 이 등록에서 학습하지 않는다.** 1단계 결과를 본 뒤 사용자가 결정하면 별도 등록한다(§13).
3. **Q2(spike query)는 대조로 남겼다.** 사용자가 1단계에 Q2와 30 run을 적었다. G2 = Q1 − Q2는 같은 branch readout 위에서 "query에 spike를 넣지 않는" 선택의 정확도 비용 · 이득을 잰다. Q2를 빼면 20 run이 된다. 사용자가 원하면 다음 단계에서 뺄 수 있다(이 등록은 30 run).
4. Q1의 query 형태 = 2단계 query 형태(4 branch membrane → Linear + BN, graded)다. 차이는 1단계에 soma가 세 자리(embedding, L0, L1) 모두 있고 층 사이로 soma spike가 간다는 점이다. 1단계 branch는 발화하지 않는다(non-resetting).

## 1. 목적과 질문

F = pop LIF (나) memd query 모델: Neocortex 세 자리마다 비발화 · 비reset branch 4개(τ 4 / 8 / 16 / 32) + LIF soma(τ_s 2, mix 초기 0.5, subtractive reset); 층 사이 membrane shortcut; query `q = q_bn(m)`, m = 마지막 층 soma의 reset 전 membrane, token마다 한 번 계산해 T_h = 4 step에 복사. K / V는 hippocampus spike.

- **동기.** qa26(N70)에서 branch 4개를 soma 입력으로 합친 kernel은 시간상수 약 7의 단일 지수로 잘 근사됐다. 네 시간척도가 soma 앞에서 거의 하나로 합쳐진다. query가 네 branch state를 따로 받으면 정확도가 달라지는지 본다.
- **질문 1 (G1 = Q1 − Q0, 주):** query를 soma membrane 대신 마지막 층 branch 4개 state에서 읽으면(둘 다 학습 projection + BN, graded) 정확도가 달라지는가.
- **질문 2 (G2 = Q1 − Q2):** 같은 branch readout에서 graded query와 spike query(query LIF)의 차이. 양수 = graded가 높음.
- **질문 3 (G3 = Q1 − F, G4 = Q0 − F):** 기준 F와의 차이. G4는 projection만 더한 효과다. G3 = G1 + G4(seed별)라 독립 근거가 아니다.

## 2. branch · 기준 commit · code 변경

- Branch `exp/nsmt-flif-neo`. 기준 commit `8a95ef8fe`(tip, 12-23 18:45 논의 기록). 작업 worktree `/dev/shm/claude_scratch_29521dc8/wt-qa31`(detached).
- 학습 file 변경 8개(`git diff --numstat 8a95ef8fe`, +144 / −9). 모두 `# MODI 2026-12-23 (qa31 …)` 표시:
  - `neurons.py` (+5): `LIFNeuron.forward(analog='pre_members')` = [soma reset 전 membrane (D) ; branch 4개 state u(t+1, k), branch-major 펴기 index k D + d (4D)], graph 연결. subtractive soma reset과 비발화 branch에서만(아니면 ValueError).
  - `layers.py` (+16 / −1): `NeoNeuron` mode `pre_members`; `SSA_rel_scl`의 `q_form` 분기: `z = q_bn(q_linear(src))`를 token마다 한 번(복사본 하나) 계산. Q0 / Q1은 T_h step에 복사, Q2는 `q_lif`가 T_h step을 적분. kv 폭 · direct query · dot score · kv_cat 없음 · late fusion 없음 등을 확인하고 아니면 NotImplementedError.
  - `model.py` (+60): NeoLayer의 mem mode, TemporalBlock `_qform_branch`, myModel `neo_qform` 블록(허용 조건 검사; 모든 module을 만든 뒤 CPU RNG fork 안에서 `nn.Linear(D 또는 4D, D, bias=False)` + `_init_weights`(trunc_normal std 0.02); Q2는 `q_lif = deepcopy(k_lif)`), forward에서 attention block 뒤로 넘기는 Neocortex 출력을 soma 부분으로 자름(reconstruction decoder 입력; `--alpha 0`이라 쓰이지 않음).
  - `config.py` (+8): `--neo_qform {none, soma_proj, branch_proj, branch_proj_lif}`(기본 none). folder 접미사 `_nqf0` / `_nqf1` / `_nqf2`.
  - `load_model.py` (+17): myModel이 아닌 loader는 `neo_qform` ≠ none을 거부.
  - `train_shd_qa30.py` (+22 / −5): 조건 Q0 / Q1 / Q2, `check_model`이 q_form, Linear 모양 · bias 없음, Q2 query LIF(= k_lif 복사, LIFNeuron), spikeDE LIF 수(Q2 8, 나머지 7)를 확인.
  - `scripts/run_mitbih4.sh` (+7): `rd_pop_lif_memd`에만 `_q0` / `_q1` / `_q2` 접미사.
  - `scripts/run_shd_qa30.sh` (+9 / −3): `COND=Q0|Q1|Q2`.
- 새 비학습 file 11개(`classification/` 아래): `summarize_qa31_mitbih.py`, `test_summarize_qa31_mitbih.py`, `summarize_qa31_shd.py`, `test_summarize_qa31_shd.py`, `summarize_qa31.py`, `test_summarize_qa31.py`, `check_qa31_build.py`, `make_qa31_manifest.py`, `qa31_config_manifest.json`, `scripts/qa31_driver.sh`, `scripts/check_qa31_cmd.sh`.
- 학습 file 내용 고정: MIT-BIH judge의 `TRAIN_BLOBS`(git blob id 8개). judge는 등록 commit의 code가 `8a95ef8fe` + 이 8개 내용 + 비학습 file 11개뿐인지 확인한다(`NSMT/nsmt_flif_v1`, `NSMT/scripts` 전체 diff).
- 기본값 `none`: 생성 · RNG · 출력이 바뀌지 않는다(§9 b1, k0b, k0c).

## 3. 자료 · 분할 · protocol (둘 다 저장 protocol 그대로)

| | MIT-BIH | SHD |
|---|---|---|
| 자료 | `5class_mitbih_train_7_187.csv` · `5class_mitbih_test_3_187.csv` (sha256 pin: train `211f0902…58906`, test `39a4b250…a81e2`) | `dataset/shd/shd_bin10ms_1s.npz` (sha256 `91b2b096…`) |
| token | 11 (patch 32 / stride 16, 187 sample) | 100 (10 ms bin, 1 s, 700 channel count) |
| 분할 | 저장 protocol VAL=0: train file 전체 학습, test file(32,833 beat) | 학습 = 공식 train − 화자 9 (7,329), validation = 화자 9 (827), test 2,264 |
| 학습 | 30 epoch, lr 0.01, cosine, batch 512, D 384 | 50 epoch, lr 1e-3, cosine, batch 32, D 128, `--neo_linrec 1` |
| 평가 | 마지막 epoch test macro-F1 (`f1`, 6자리) | validation 최고 accuracy weight로 test 한 번, accuracy (정확한 count) |
| 위치 | relative position bias 끔 (`--ssa_pe 0`) | 끔 |
| seed | 42 / 7 / 2026 / 123 / 1024 | 같음 |

새 parameter(W0 / W1)에도 recipe를 바꾸지 않는다(tuning 없음).

## 4. 조건 · run

| 조건 | query | MIT-BIH cond | SHD COND | run |
|---|---|---|---|---:|
| F (저장) | q = BN(m), m = 마지막 층 soma reset 전 membrane | `rd_pop_lif_memd` (flif-v1-mitbih-rd `ebcf18399` seed 42/7/2026 + qa15t `6de61f99b` seed 123/1024) | F (qa30 `72a795f44`) | 0 |
| Q0 (새) | q = BN(W0 m), W0 = Linear(D, D) | `rd_pop_lif_memd_q0` | Q0 | 5 + 5 |
| Q1 (새) | q = BN(W1 r), r = 마지막 층 branch 4개 state(token t를 받은 뒤의 u(t+1, k)) branch-major [4D], W1 = Linear(4D, D) | `rd_pop_lif_memd_q1` | Q1 | 5 + 5 |
| Q2 (새) | q = LIF_q(BN(W1 r)), T_h 4 step 적분 (spike) | `rd_pop_lif_memd_q2` | Q2 | 5 + 5 |
| 보고만 (저장) | L (late additive fusion), Qs (spike-projected query, MIT-BIH), D (Spikformer(DE), SHD) | L qa16t `f96bcf639`, Qs qa29t `f3b081f37` | L, D (qa30) | 0 |
| **합계** | | | | **30** |
| gate (stage 1) | MIT-BIH F seed 42, 30 epoch: 저장 행과 time_s / sha / dir 외 모든 field 문자열 같음 + run file 점검 / SHD F seed 42, 1 epoch: commit된 qa30 smoke 행과 35 field 같음 | | | 2 |

- Linear와 q_bn은 token마다 한 번 돈다. Q0 / Q1은 graded query를 T_h step에 복사한다. Q2의 LIF는 같은 전류를 T_h step 동안 적분한다.
- Q1 / Q2의 마지막 층 soma는 query에 쓰이지 않는다(§12 한계 1).
- 저장 행 고정: MIT-BIH F0 content hash `16f6e870…`(rd) · `338937e9…`(qa15t), Qs0 `07365ad3…`, L0 `e7a7242f…`; SHD 저장 file `results/flif-v1-shd-qa30/raw.txt` sha256 `2da96542…`(sha `72a795f44`), gate 기준 `results/flif-v1-shd-qa30-smoke/raw.txt` sha256 `a9383427…`.

## 5. 비교와 판정 (두 과제 같은 규칙, 각 과제 따로)

- d_s = A − B (seed s). MIT-BIH: 100 × (f1_A − f1_B) %p. SHD: test accuracy %p (정확한 count 비).
- **정확도 판정 (5 seed):** better = 평균 ≥ +0.5 %p이고 5개 중 4개 이상 양수; worse = 평균 ≤ −0.5이고 4개 이상 음수; 그 밖 no clear difference. d_s = 0은 어느 쪽에도 세지 않는다.
- **채택 기준 (따로 보고):** bar A = 평균 ≥ +0.1 %p이고 energy 비 A / B ≤ 1.5; bar B(반대) = 평균 ≤ −0.1이고 B / A ≤ 1.5.
- **판독:** shown (better), reversed (worse), bar only (ncd + bar A), reverse bar only (ncd + bar B), not shown, withheld.
- **반올림:** MIT-BIH는 f1(6자리) · energy(2자리)의 4 corner를 정확한 유리수로 계산해, 판정 · bar A · bar B 중 하나라도 corner에서 바뀌면 withheld. SHD는 count가 정확하므로 판정은 보류하지 않는다. energy 반올림으로 bar만 바뀌면 그 bar를 withheld로 둔다(판정은 그대로, qa30 BD P2-6).

| 비교 | 내용 | 등록 label |
|---|---|---|
| G1 = Q1 − Q0 (주) | branch 4개 state vs soma membrane (각각 학습 projection + BN, graded). 정보(unit당 4 값 vs 1 값)와 용량(W1 vs W0: MIT-BIH +442,368, SHD +49,152 parameter)이 함께 바뀐다 | branch_label |
| G2 = Q1 − Q2 | graded vs spike query, 같은 branch readout · 같은 parameter | spike_label (SHD는 Q2 query 활성 통과가 조건) |
| G3 = Q1 − F | 1단계 readout vs 기준 | reference_label (G4를 옆에 씀) |
| G4 = Q0 − F | soma readout에 projection만 더함 | (reference_label 안에 보고) |

- **보고만 (판정 없음):** MIT-BIH Q2 − F, Q1 − L, Q2 − Qs; SHD Q2 − F, Q1 − L, Q1 − D, G1–G4의 화자 4 / 5 부분 집합 gap과 macro-F1 gap; W1의 branch block별 Frobenius norm 비 |W1[:, kD:(k+1)D]|² / |W1|²(학습 끝 weight, Q1 / Q2; weight 크기 서술이지 효용 측정이 아님).
- **SHD Q2 query 활성 검사 (등록):** best epoch의 `diag.csv` `fr:data_block.0.ssa.q_lif.neuron`(validation 처음 256개, 'testing' mode, 6자리)이 모든 seed에서 ≥ 0.001이면 통과. 아니면 spike label을 쓰지 않는다("Q2 query silent"). MIT-BIH에는 module별 발화 기록이 없어 검사하지 않는다(한계 4).
- **2단계 방향 label (두 과제 공동, `summarize_qa31.py`, 등록 판독 두 개가 모두 있을 때만):**
  - withheld: 어느 과제든 G1이 withheld.
  - not supported: 어느 과제든 G1 reversed(soma readout이 뚜렷하게 높음). 이 근거로는 2단계를 시작하지 않는다. 사용자가 결정한다.
  - supported: 한 과제 이상에서 G1 shown이고 다른 과제에서 reversed가 아님. 2단계(사용자 사양 (가) + spike 없는 query)가 등록된 다음 후보가 된다. 실행은 사용자가 결정한다.
  - not shown: 그 밖(두 과제 모두 G1 not shown; bar only 포함). 2단계는 1단계 정확도 근거 없는 구조 탐색이 된다. 사용자가 결정한다.
  - G2 · G3은 label 옆에 과제별로 쓰고 label을 바꾸지 않는다. "supported"는 soma 없는 network가 작동한다는 주장이 아니다(1단계는 soma를 둔다).

## 6. energy · parameter (smoke 1 epoch seed 42에서 잰 값; 정식 값은 학습 뒤 firing에 따라 다르다)

| | MIT-BIH params | MIT-BIH energy µJ | SHD params (used) | SHD energy µJ | SHD spiking layer |
|---|---:|---:|---:|---:|---:|
| F | 1,083,264 | 6.86 | 390,144 (300,544) | 213.54 | 10 |
| Q0 | 1,230,720 | 14.28 | 406,528 (316,928) | 221.01 | 10 |
| Q1 | 1,673,088 | 36.63 | 455,680 (366,080) | 243.33 | 10 |
| Q2 | 1,673,088 | 36.62 | 455,680 (366,080) | 243.52 | 11 |

- 비(smoke): MIT-BIH Q1 / Q0 2.565, Q1 / F 5.34, Q0 / F 2.08, Q1 / Q2 1.000; SHD Q1 / Q0 1.101, Q1 / F 1.140, Q0 / F 1.035.
- **MIT-BIH의 G1 · G3 · G4는 energy 비가 1.5를 넘어 bar A를 통과할 수 없다(구성상).** 판정(better / worse)은 energy와 무관하다.
- 이유: W0 / W1은 실수 membrane을 받으므로 syops가 곱셈-덧셈(MAC, 4.6 pJ)으로 센다(spike 입력 AC 0.9 pJ). syops는 QKᵀ · AV를 세지 않는다. Q2의 query LIF는 W1 앞이 아니라 뒤에 있어 W1 비용을 줄이지 않는다.

## 7. 허용 / 금지 문장

**허용 (판독이 통과할 때만, 과제 · 설정을 함께 씀):**
- G1 shown: "[과제, token 수, bias 끔]에서 query를 마지막 층 branch 4개 state에서 학습 projection + BN으로 읽은 모델이 soma membrane에서 같은 방식으로 읽은 모델보다 정확도가 높았다(projection 용량도 다르다)."
- G1 reversed: "soma membrane에서 읽은 query가 더 높았다."
- G2 shown: "같은 branch readout에서 graded query가 spike query보다 높았다." G2 reversed: "spike query가 더 높았다 — 이 설정에서 query에 spike를 넣지 않는 선택에는 정확도 비용이 있다."
- G3 / G4: 기준 F 대비 같은 형식.
- no clear difference: "차이가 확인되지 않았다(동등성이 아님)."

**금지:**
- "soma 없는 Neocortex(dendrite-only)가 작동한다 / 낫다" — 1단계는 soma를 세 자리 모두 둔다.
- "query가 네 시간척도를 따로 쓴다 / branch별 기억을 고른다" — W1 weight 비는 weight 크기 서술이다.
- G1을 정보만의 효과로 읽기 — 용량이 함께 바뀐다.
- syops energy 비만으로 효율 · 전체 추론 energy 우위 주장.
- 5 seed 규칙을 통계적 유의성 · 동등성 검정으로 쓰기.
- "2단계가 시간 · 메모리 면에서 낫다" — 1단계는 그것을 재지 않는다.
- contribution 문장(C-c 등) · 등급 수정 — 사용자가 PAPER_DRAFT 수정을 지시하기 전에는 하지 않는다.

## 8. 사전 예상 (실행 전 고정, 채점용)

| 항목 | MIT-BIH | SHD |
|---|---|---|
| G1 Q1 − Q0 | no clear difference (11 token에서는 branch가 따로 쓸 시간이 짧다) | better (≥ +0.5, 4 / 5) — 100 bin에서 느린 branch가 다른 정보를 담는다 |
| G2 Q1 − Q2 | no clear difference | no clear difference |
| G3 Q1 − F | no clear difference | better |
| G4 Q0 − F | no clear difference | no clear difference |
| bar | G1 · G3 · G4 bar A 실패(energy) | G1 bar A 통과 |
| Q2 활성 | (검사 없음) | 통과 (smoke 마지막 epoch q_lif 발화 0.151) |
| 2단계 방향 label | supported (SHD에서) | |

## 9. 점검 (등록 전, 작업 tree; 등록 commit에서 다시 돌린다)

| 점검 | 결과 |
|---|---|
| 명령 점검 `check_qa31_cmd.sh` (가짜 python, BASE `8a95ef8fe` runner · parser를 `git archive` / `git show`로 읽기 전용) | 1,007 PASS / 0 FAIL: k0a 4 (diff = 등록 학습 file 8개, 추가 file = 비학습 11개), k0b 408 (MIT-BIH legacy 277줄 · SHD legacy 98줄이 BASE와 현재 runner에서 같은 argv · stdout 이름; 새 30줄은 BASE runner가 'bad cond'로 거부, 현재가 받음), k0c 375 (legacy 줄이 BASE · 현재 parser에서 `neo_qform = none` 외 같은 option · 같은 run folder), k1 112, k2 39 (queue = 등록표 2 + 30줄; STAGE=3 · 기존 queue file 거부), k3 30 (새 줄과 F 쌍은 neo_qform + 이름만 다름), kn 39 (변형 12개 거부, runner 거부 25개, parser가 잘못된 값 거부) |
| 빌드 점검 `check_qa31_build.py` (GPU 2, 실제 학습 경로를 make_adamw까지) | 99 PASS / 0 FAIL: b1 F new = old(BASE top-level .py) 두 과제; b2 공유 tensor = F, 새 tensor = q_linear.weight(+Q2 q_lif buffer = k_lif), group · RNG = F, 초기 std 0.0199–0.0200, parameter 수; b3 time_block 출력 = F(Q0) / [F soma ; 독립 재계산 branch-major branch state](Q1 / Q2), q_linear 1회 · 입력 모양, q_bn 재계산 일치, Q2 spike = 독립 재계산(MIT-BIH 발화 0.0416, SHD 0.0657); b4 q_linear · w_in gradient 있음, 마지막 soma weight gradient Q1 / Q2 0, F / Q0 있음; b5 folder; b6 거부 7개; b7 config = 두 judge의 등록 config; b8 학습 경로가 읽는 module = BASE file만 |
| judge 시험 | MIT-BIH 77 / 77, SHD 82 / 82, 공동 47 / 47 PASS |
| smoke 1 epoch seed 42 | MIT-BIH F / Q0 / Q1 / Q2(GPU 1, 4개 동시), SHD F / Q0 / Q1 / Q2(GPU 2): rc 0; folder 이름 · parameter 수 · spiking layer 수 = judge 값; config.pt가 두 judge의 cfg_problems 통과(epoch만 조정); SHD smoke F가 gate 기준 행과 35 field 같음(새 code가 SHD F 경로를 재현); Q2 diag.csv에 q_lif 발화 열 있음 |
| precheck | MIT-BIH judge `--precheck` (저장 행 3 조건 hash, manifest 153 key) PASS; SHD judge `--precheck` (저장 30행) PASS |
| GPU memory | 4개 동시 peak 12,892 MiB(MIT-BIH) / 12,922 MiB(SHD), job당 약 3.2 GB |

## 10. 공개 (본 값의 범위)

- 1-epoch smoke test 값(구현 점검용, 판정에 쓰지 않음): MIT-BIH f1 F 0.6095, Q0 0.7101, Q1 0.6481, Q2 0.6915; SHD accuracy F 0.3397, Q0 0.3759, Q1 0.3918, Q2 0.3339.
- 빌드 점검의 check step loss(학습 전 모델, 16 sample)를 봤다.
- 정식 학습 결과는 아무도 보지 않았다. F · L · Qs · D 저장 행은 이미 보고된 값이다.

## 11. 실행 계획

- tag에 고정한 깨끗한 worktree `/dev/shm/claude_scratch_29521dc8/wt-qa31run`(dataset symlink만 더함), `DATA` = MIT-BIH csv 폴더, tmux `flif_qa31`.
- slot `0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3` (worker 20, GPU당 5, GPU당 약 16 GB). stage 1 = gate 2 run, stage 2 = 30 run (SHD 15줄 먼저).
- 시간 어림(약속 아님): qa30 SHD run 4,700–5,100 s(GPU당 4개), MIT-BIH run 1,500–1,650 s. stage 1 약 0.5 h + stage 2 약 1.5–2.5 h.
- 도는 동안 commit하지 않고, runner와 import되는 `.py`를 고치지 않는다. START / DONE 수만 센다(judge 전 지표를 열지 않음).

## 12. 한계

1. Q1 / Q2에서 마지막 층 soma는 task loss 경로에 없다(build b4: soma mixing weight gradient 0; AdamW weight decay가 그 weight를 줄인다). 그 층의 soma spike는 쓰이지 않고 branch state만 읽힌다.
2. G1에서 정보(4D vs D)와 용량(W1 vs W0)이 함께 바뀐다. 둘을 나누지 않는다.
3. G3 = G1 + G4(seed별). G4는 projection의 효과다.
4. MIT-BIH는 Q2 query 발화를 기록하지 않는다(module별 기록 없음; rho_hippo에 섞임). MIT-BIH spike label은 활성 검사 없이 쓴다.
5. seed는 고정 test set 위의 학습 noise다. MIT-BIH는 저장 protocol(VAL=0, 마지막 epoch test)을 따른다.
6. 새 parameter에 맞춘 recipe 조정이 없다.
7. 1단계는 사용자의 2단계(soma 제거, branch 발화)도, "시간 + 메모리" 이유도 재지 않는다. smoke epoch 시간(4개 동시, 정밀 측정 아님)은 MIT-BIH F / Q0 / Q1 / Q2 112 / 111 / 113 / 113 s, SHD 177 / 168 / 174 / 178 s였다.
8. energy는 syops 추정이며 attention matmul을 세지 않는다.
9. SHD L > F(qa30)의 원인은 이 등록이 다루지 않는다. Q1 − L은 보고만 한다.

## 13. 2단계 기록 (등록 아님, 학습 없음)

- 사양(사용자): (가) branch 스스로 발화 · reset, 층 사이 branch spike [N, B, 4, D], soma 없음; query = 마지막 LIF 층 branch 4개 membrane → [N, B, 1, 4D] → Linear + BN (spike 없음). 이유: "시간 + 메모리 측면에서".
- 등록 전에 정할 것: query에 쓰는 membrane이 reset 전인지 뒤인지, branch threshold · reset 방식(느린 branch의 reset θ/τ가 작아 과다 발화 위험, 18:42 항목), 층 사이 branch spike를 다음 층 Linear가 받는 방식([4D] → D), 대조(1단계 Q1, memoryless, τ 같게 둔 H).
- 시작 조건: 1단계 결과와 방향 label을 사용자에게 보고하고, 사용자가 결정한 뒤 별도 사전 등록.
