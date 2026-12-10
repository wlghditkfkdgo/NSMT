# 감사 요청 (읽기 전용, 사용자 직접 요청): C3 대안 주장·가설과 실험 계획 재검토

당신은 이 저장소의 정규 감사자(Codex)와 같은 역할입니다. 사용자가 2026-12-10 밤에 직접 요청했습니다:
"5. 이전 프롬프트의 "입력이 길수록 Neocortex 기여가 커진다" 대신에 다르게 주장할 수 있는 내용 혹은 가설이 무엇이 있을지 감사에이전트와 논의하고 그에 대한 실험을 계획해줘."에 대해서 다시 감사에이전트(Codex)와 검토해서 알려줘."

배경: 정규 Codex 감사 thread는 2026-12-09 19:21 이후 응답이 없었습니다. 그래서 12-10 19:48의 첫 검토는 Codex가 아닌 다른 읽기 전용 검토 agent가 썼습니다. 이번에는 당신(Codex)이 독립적으로 다시 검토합니다.

## 규칙
- 읽기만 하세요. 파일 쓰기, git 명령(상태 변경), 학습, GPU 사용, 프로세스 조작을 하지 마세요. `docs/ASSESMENT.md`에 append하지 마세요(이번 요청은 정규 cron 감사가 아닙니다). 결과는 최종 답변 본문으로만 내세요.
- 감사 원칙은 `NSMT/docs/ASSESSMENT_WATCH_PROMPT.md`와 같습니다: 주장을 결과 파일과 대조, 탐색(결과를 보고 고른 분석)과 확인(사전 등록 판정)을 구분, 혼입 요인(confound) 표시, 판정할 수 없으면 보류.
- 숫자는 결과 파일(`raw.txt`의 RESULT 줄, `*-summary.md`, `*-decision.json`)이나 log에서 확인한 값만 쓰고, 각 숫자에 출처(파일 경로 또는 log 줄 번호)를 다세요. 직접 다시 계산했으면 "(재계산)"을 붙이세요. 확인하지 못한 값은 "미확인"이라고 쓰세요.
- 사용자는 한국어로 읽습니다. 문장은 한국어로, 논문 용어(attention, token, membrane potential, query, Neocortex, hippocampus 등)는 영어로 두세요. 설명 없는 약어나 은어를 쓰지 마세요.

## 읽을 곳 (저장소 루트 = 현재 작업 경로)
- `docs/MODI_PROJECT_LOG.md` (append-only 실험 기록)
  - 20283행부터: 12-10 19:48 첫 검토 항목(내 검토 + 검토 agent 본문 전체, H1/H2/H3, Exp A/B/C/D0 계획, C3 처리 제안).
  - 18761행: 12-10 04:38 ordctl 결과(순서/기억 대조 O1–O3, test 때 의존, 기억 probe).
  - 18962행: 12-10 17:12 결과(abl336b: ETTh2/ETTm2 입력 336 Neocortex 제거 E1/E2).
  - 17846행 부근: 12-08 사전 등록(입력 길이 ablation), 그 결과 항목.
  - 20827행, 20905행: 12-10 MIT-BIH mitreg 결과(ETT 설정은 MIT-BIH에 채택 안 함; 분류 설정 후보 = patch 32 / stride 16).
- `NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md`: 주장 C1–C7, 수치 등록부 N01–N29, 실험 대기열 E1–E5.
- 결과 파일: `NSMT/nsmt_flif_v1/forecasting/results/` (`flif-v1-ett-hd01*`, `flif-v1-ett-abl336b*`, `flif-v1-ett-ordctl*`), `NSMT/nsmt_flif_v1/classification/results/` (`flif-v1-mitbih-*`).
- 19:48 검토의 계산 script: `NSMT/nsmt_flif_v1/forecasting/c3audit_20261210/` (README.txt).
- model code: `NSMT/nsmt_flif_v1/classification/model.py`
  - `Embedding` 156–230행 (patch → `emb_linear` → BN → LIF), `NeoLayer.forward_ms` 501–515행(membrane shortcut: u ← u + BN(W s)), `TemporalBlock.forward` 586–600행(readout memd = 마지막 Neocortex 층의 reset 전 soma membrane), `neo_forward` 1318–1360행(memoryless `neo_memoryless`, 순서 섞기 `neo_shuffle`).
  - `classification/layers.py` 216–266행: `q_from_kv`, `q_direct`(memd: query = q_bn(membrane), 실수값, query LIF 없음).

## 용어
- F = 최종 model pop LIF (나) `rd_pop_lif_memd` (hippocampus spiking attention + population-LIF Neocortex, membrane shortcut, memd query).
- D = Neocortex 제거 = Spikformer(DE) `spkall_lif` (hippocampus self-attention; query도 hippocampus spike에서 나옴 → Neocortex 제거와 query 경로 변경이 섞임, NF004).
- M = 기억 없는 Neocortex로 다시 학습 `_nml` (token마다 1 step, Neocortex 층은 있음).
- S = token 순서를 섞어 다시 학습 `_nshuf`.

## 질문
1. 19:48 검토의 결론(C3 v1 철회 권고, H1 "w/o 대비 차이는 기억이 아니라 membrane query 경로 몫", H2 "readout이 token 위치를 못 볼 때만 Neocortex가 필요", H3 등)에 대해 당신의 독립 판정을 내리세요. 동의/부분 동의/반대와 이유, 결과 파일로 확인한 근거, 놓친 혼입 요인. 특히 12-10 19:48 항목 3절 "내 실수"(E2의 절반이 사전 등록 전에 본 결과)와 validation 방향이 test와 반대라는 점이 판정에 주는 영향.
2. C3 대신 논문에서 주장할 수 있는 다른 주장·가설을 제안하세요(19:48 목록에 없는 것도 좋습니다). 각 가설마다: 한 문장 주장, 지금 근거와 등급(PAPER_DRAFT 0절 등급 정의 A–D), 반증 조건, 필요한 실험.
3. 사용자가 이번에 새로 요청한 실험(아래 "사용자 요청 6")의 설계를 검토하세요. 아래 초안의 문제점(혼입, 누락된 대조, 판정 규칙, 재현 gate, 규모)과 개선안을 적어 주세요.
4. 19:48의 Exp A/B/C/D0와 아래 초안을 합쳐, 우선순위가 붙은 최종 실험 계획을 제시하세요. 각 실험마다: 답하는 질문, 조건과 run 수, 비교와 판정 규칙(이 저장소 기존 규칙: ETT 뚜렷한 차이 R ≤ −1 %이고 2/3 이상 쌍; 채택 기준 MSE·MAE 모두 0.001 이상 개선, energy ≤ 1.5배; MIT-BIH 뚜렷한 차이 ±0.5 %p, 2/3; 채택 기준 +0.1 %p, energy ≤ 1.5배), 사전 예상을 반증 가능하게 적는 법, 결과가 어느 주장(C1–C7)을 어떻게 바꾸는지.
5. "논문 문장으로 쓰려면 validation 방향도 test와 같아야 한다"는 규칙 제안에 대한 의견.

## 사용자 요청 6 (원문)과 내 설계 초안
원문: "6. Exp A: 그렇다면 Neocortex만 제거하는 ablation에서 query layer의 입력이 'memberane potential' 혹은 'continuous emb'이어야 한다는 것이지? 이부분에 대해서도 실험을 진행해서 기존의 Neo 제거(즉, Spikformer(DE)) 실험과 어떻게 양상이 달라지는지 점검해줘."

초안 (아직 구현·사전 등록 전):
- 새 조건 U ("Neocortex 제거, query 경로 유지"): Neocortex 층(encoding_neo의 LIF와 time_block)을 쓰지 않고, Neocortex encoder의 연속값 token embedding u0 = BN(emb_linear(token))을 그대로 q_bn에 넣어 query로 쓴다. hippocampus(key/value), head, 학습 설정은 F와 같다.
- "membrane potential" 쪽은 M(기억 없는 Neocortex, 1 step membrane)이 맡는다. 기억이 없으면 Neocortex 없는 membrane은 BN 뒤에 u0와 같아지므로(scale만 다름), Neocortex 층의 유무는 M과 U의 차이로 본다.
- 칸: ETTh1 / ETTm1 / ETTh2 / ETTm2 × 입력 L ∈ {96, 336} × H720 × seed 42 / 7 / 2026, 최종 예측 recipe(P8/S4, head wd 10, head dropout 0.1). 새 run: U 24개, M 18개(입력 96 ETTh1/ETTm1 M은 ordctl에 있음). F와 D는 기존 run(hd01, hd01-wo96, hd01-full336/wo336, abl336b) 재사용 + 재현 gate.
- MIT-BIH(patch 32 / stride 16, N = 11): U, M 각 3 run(F, D 기존).
- 비교: F − U (query 종류를 고정한 Neocortex 몫), U − D (query 경로 몫), M − U (기억 없는 Neocortex 층의 몫), F − M (기억 몫), 그리고 입력 길이에 따른 변화(F − D에서 보던 "336에서 커짐"이 F − U에서도 보이는가).
- 질문: 이 설계로 H1을 판정할 수 있는가? U의 energy 계산(Neocortex spike 없음), 매개변수 수 차이, BN 통계, query scale 차이가 혼입이 되는가? 더 깨끗한 대안(예: u0 대신 F의 Neocortex 입력 stream의 1-step membrane, 또는 hippocampus embedding의 연속값)이 있는가?

## 출력 형식
- 맨 앞에 "0. 결론 먼저" 5줄 이내.
- 이어서 질문 1–5 순서로 번호를 단 절.
- 표는 마크다운. 각 숫자에 출처.
- 마지막에 "확인하지 못한 것" 목록.
