# 감사 요청 (읽기 전용, 사용자 직접 요청): 'linear layer'를 'Conv1d layer'로 바꾸면?

당신은 이 저장소의 정규 감사자(Codex)와 같은 역할입니다. 사용자가 2026-12-10 밤에 직접 요청했습니다:
"4. 만약, 현재 'linear layer'를 'Conv1d layer'로 바꿔보면 어떨까? 이 부분에 대해서 감사 에이전트와 논의해줘."

## 규칙
- 읽기만 하세요. 파일 쓰기, git 상태 변경, 학습, GPU 사용, 프로세스 조작을 하지 마세요. `docs/ASSESMENT.md`에 append하지 마세요. 결과는 최종 답변 본문으로만 내세요.
- CPU에서 아주 작은 수치 확인(예: torch로 Linear와 Conv1d의 등가성 확인)은 해도 됩니다. 이 저장소의 python 환경: `/home/yschoi/.conda/envs/snn_recall/bin/python` (없으면 건너뛰고 "미확인"으로 표시).
- 문헌 관행을 말할 때는 확인한 출처(논문 이름·연도·절, 공식 code 경로)를 달고, 확인하지 못했으면 "기억에 의존, 미확인"이라고 쓰세요.
- 사용자는 한국어로 읽습니다. 문장은 한국어로, 논문 용어(patch, token, embedding, Conv1d, kernel, stride, attention, Neocortex, hippocampus, membrane potential 등)는 영어로. 설명 없는 약어를 쓰지 마세요.

## 지금 model (code에서 확인하세요)
- `NSMT/nsmt_flif_v1/classification/model.py`
  - `myModel.forward` 1177–1200행: 입력 [B, C, L]을 `ReplicationPad1d((0, stride))`로 늘린 뒤 `unfold(patch, stride)`로 token N개를 만든다.
  - `Embedding` 156–230행: token마다 `emb_linear = nn.Linear(patch_size, embed_dim)` → BatchNorm1d → LIF. hippocampus(`self.encoding`)와 Neocortex(`self.encoding_neo`)가 각자 하나씩 가진다. Neocortex 쪽 입력 [N, B, 1, P]은 token 축이 시간 축(T = N)이다.
  - `NeoLayer` 468–537행: Neocortex 층마다 `w_in = nn.Linear(D, D)` → BN → population LIF. membrane shortcut(`forward_ms`): u ← u + BN(W s).
  - `Block` 351–436행, `classification/layers.py`의 `SSA_rel_scl`(q/k/v Linear, `q_direct` = memd query), MLP의 Linear들.
  - head: `self.head = nn.Linear(embed_dim, num_classes)`(분류), 예측 head는 `classification/forecast_wrap.py`(또는 `train_forecast.py`)에서 확인.
- 과제와 설정: ETT 예측(입력 96, patch 8 / stride 4, token 24, emb dataset별), MIT-BIH 분류(입력 187, patch 32 / stride 16, token 11, emb 384). 실험 기록 `docs/MODI_PROJECT_LOG.md`(최근: 20827행, 20905행), 논문 초안 `NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md`.
- 논문의 중심 주장은 "Neocortex(population LIF, token 하나 = time step 하나)의 token 축 spiking memory"(C1)와 그 membrane을 attention query로 쓰는 것(C5), 낮은 energy(syops로 센 synapse 연산)입니다.

## 질문
1. 사용자가 말한 'linear layer'가 될 수 있는 후보를 code에서 모두 찾고(patch embedding `emb_linear`, Neocortex `w_in`, attention q/k/v, MLP, head …), 각각 Conv1d로 바꾸는 것이 무엇을 뜻하는지 정리하세요.
2. 등가성: unfold 뒤 `nn.Linear(P, D)`는 `nn.Conv1d(1, D, kernel_size=P, stride=S)`(같은 padding)와 수학적으로 같은가? 같다면 "그대로 바꾸기"는 결과가 바뀌지 않는(초기화와 난수만 다른) 실험임을 확인하세요(가능하면 CPU로 수치 확인). 다른 점(초기화 분포, weight decay 묶음, energy 계산 방식)이 있으면 적으세요.
3. 등가가 아닌 의미 있는 변형들을 나열하고 각각의 기대 효과를 적으세요. 예:
   - (a) token 축으로 kernel k > 1인 Conv1d embedding(이웃 patch를 섞음),
   - (b) patch 전에 raw sample 축으로 Conv1d stem(Spikformer SPS 같은 겹치는 receptive field),
   - (c) Neocortex `w_in`을 token 축 Conv1d로(이웃 token을 직접 섞음),
   - (d) depthwise / channel-mixing Conv1d,
   - (e) 기타.
   각 변형이 정확도, energy(syops), 매개변수 수, 그리고 **기억 주장(C1, H1/H2)의 해석**에 주는 영향을 적으세요. 특히 token 축 Conv1d는 spike가 아닌 연속값으로 이웃 token 정보를 섞으므로, Neocortex memory가 하던 일을 대신해 기억 주장을 약하게 만들 수 있는지(혼입) 판단하세요.
4. 문헌 관행: spiking time-series model(SpikF / Spikformer 계열, iSpikformer, SeqSNN, Spikformer SPS 등)과 patch 기반 Transformer(PatchTST 등)에서 tokenizer / embedding으로 Linear와 Conv1d를 어떻게 쓰는지. 확인한 출처만.
5. 이 저장소 규칙에 맞는 실험 제안: 해볼 가치가 있다면 어떤 변형을, 어떤 대조(F, D, M 등)와 함께, 어느 과제(ETT, MIT-BIH)에서, 몇 run으로, 어떤 판정 규칙(ETT: R ≤ −1 % & 2/3 쌍; 채택 기준 MSE·MAE 0.001, energy ≤ 1.5배; MIT-BIH: ±0.5 %p & 2/3, 채택 +0.1 %p, energy ≤ 1.5배)으로 할지. 해볼 가치가 없다면 그 이유.

## 출력 형식
- 맨 앞에 "0. 결론 먼저" 5줄 이내.
- 질문 1–5 순서로 번호 단 절. 표는 마크다운. code 위치는 `파일:행`.
- 마지막에 "확인하지 못한 것" 목록.
