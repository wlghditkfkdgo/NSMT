# 결과 감사 요청 (H): qa13eval 1부 결과 — 요청 2(첫 token fill에서 위치 구조가 줄어든 이유), 요청 4(과거 token → 뒤 Neocortex 출력의 인과 영향)

너는 이 저장소의 감사 에이전트다. **읽기만 한다.** 파일을 만들거나 고치지 않는다. `NSMT/docs/ASSESMENT.md`에 아무것도 덧붙이지 않는다. 결과는 마지막 답(markdown, 한국어 문장 + 영어 paper 용어)으로만 낸다. 내부 약어는 풀어 쓴다. 내 설명을 믿지 말고 행 파일과 code를 직접 읽는다.

## 배경
- 사용자 요청 원문과 사전 등록(가설, 방법, 판정 규칙 F1–F3 / K1–K5, gate, 사전 예상): `docs/MODI_PROJECT_LOG.md`의 **2026-12-13 17:00 KST** 항목(저장소 root 기준). 요청 4가 인용한 이전 문장은 같은 파일 2026-12-12 01:24 KST 항목(fabk 결과)의 "과거 바꾸기" 부분이다.
- 측정 code(이 checkout, HEAD 8f92bc66b; 측정 code는 등록 commit beee79650 이후 바뀌지 않음): `NSMT/nsmt_flif_v1/classification/fillpos_eval.py`, `causal_eval.py`. 행 재검증기: `classification/qa13eval_validate.py`(17:40 KST 항목). 네 재감사 G의 판정은 "실행 결과 사용 가능, 검증기 보강 필요"였고, 보강 뒤 네 출력 모두 VALIDATION PASS였다.
- 평가 대상 model은 pop LIF (나) `rd_pop_lif_memd`(MIT-BIH ebcf18399, ETT 1bc86ed99)와 첫 token fill model(91e8bdc45). MIT-BIH: patch 32 / stride 16, token 11개, Neocortex 2층. ETT: 입력 96, patch 8 / stride 4, token 24개.

## 자료 (이 폴더: `/home/yschoi/codex_audit_qa13_20261213/H/`)
- `rows/flif-v1-{mitbih,ett}-{fillpos,causal}/`: 행(JSON lines), `readings.json`(사전 등록 판정), `validation.json`(재검증).
- `tables_H.md`: 행에서 만든 요약 표(만든 code `tables_H.py`). A = MIT-BIH 단계별 위치 구조, B = 재생 분해, C = MIT-BIH causal source별 / family별 / 영향 행렬, D = ETT causal, E = ETT fillpos.
- `flif-v1-qa13eval-run.log`: driver log(shard 14개 rc 0, 요약 4개, ALL DONE).

## 사전 등록 판정 결과 (readings.json 그대로)
- MIT-BIH fillpos: F1 "decrease criterion met in both weight sets"(E 위치 해독 base −0.252, fill −0.255; share 판정 base "no clear", fill "decrease"); F2 "mainly the denominator (within-position variance up)"(ln ρ_pos 0.114 / 0.169 / −0.063, ln ρ_within 1.752 / 1.714 / 1.696); F3 native shown(0.0664), base 안 교환 shown(0.0632), fill 안 교환 not shown(0.0403).
- MIT-BIH causal(bump 0.3): K1 shown(carried 0.0699 / 0.0709 / 0.0778), K2 shown(later dz_rel 0.0521 / 0.0465 / 0.0509, 바뀐 예측 77 / 70 / 57, 분모 7 source × 4096 beat), K3 shown(later margin 변화 −0.0185 / −0.0176 / −0.0187), K4 보고(other margin −0.0409 / −0.0151 / −0.0200, dz 비 ≈ 1.01–1.02), K5 보고(학습 전 carried 0.132 / 0.131 / 0.127 > 학습 후).
- 사전 예상은 모두 맞았다(다만 seed 42는 예상 전에 봤다).

## 내 해석 초안 (비판해 줄 것; 아래를 믿지 말고 자료로 확인)
**요청 2**
1. 원인은 학습된 weight가 아니라 시작 state다. 같은 weight 안에서 branch 시작만 0 → 첫 token으로 바꾸면 memd 위치 해독이 base 0.727 → 0.475, fill 0.759 → 0.505로 내려간다. 반대로 0 시작에서 weight만 base → fill로 바꾸면 0.727 → 0.759로 오히려 오른다. (가설 가 지지, 나 지지 안 됨.)
2. 줄어든 것은 위치 사이 차이(V_pos)가 아니라 위치 안 퍼짐(V_within)이 커진 탓이다. native fill vs native base에서 V_pos는 유지(72.8 vs 78.1), V_within은 약 5.6배(889 vs 4967).
3. 기제(표 B): 첫 token 잔여 a^(t+1) c_0 중 sample 편차 부분(dev)이 위치 안 분산을 크게 더하고, τ가 클수록 크다(fill 2층 τ 32: 0 시작 V_within 9.6 → 잔여 편차 320). 모집단 평균 부분(common)은 위치 사이 분산을 더하지만, 0 시작 궤적의 "0에서 차오르는 구간"(warm-up)과 반대 방향이라 일부 상쇄한다(fill 2층 τ 32: zero V_pos 6.07 + common 7.72인데 first V_pos는 4.46 → 위치 공분산이 음수). 그래서 기준 model의 위치 구조 일부는 "0에서 시작해 차오르는 과정"이 시간을 표시한 것이라고 본다.
4. 그래서 "위치 정보가 사라졌다"가 아니라 "sample마다 다른 첫 token 잔여가 느린 branch에 오래 남아 위치 차이를 묻었다"라고 쓰려 한다. 위치 해독 0.505는 우연 수준 1/11보다 높다.
5. ETT(수치만)에서는 V_pos도 크게 오른다(ln ρ_pos 1.5–4.0, ln ρ_within 2.0–2.4). 그래서 MIT-BIH의 "주로 분모" 결론은 ETT로 옮기지 않는다.

**요청 4**
1. 쓸 수 있는 말: 학습된 model에서 과거 원신호 한 구간만 바꾸면(뒤 원신호와 hippocampus 입력은 그대로), 뒤 Neocortex 출력이 위치 안 spread의 약 7 % 바뀌고, test 때 기억을 끄면 그 변화는 정확히 0이다. 그 뒤 query만 바꿔도 hippocampus logit이 logit spread의 약 5 % 바뀌고 일부 예측(beat × source 28,672개 중 57–77개)이 바뀐다. 즉 model 내부에서 과거 token이 뒤 출력에 carried state를 통해 인과적 영향을 준다.
2. 이 개입은 fabk의 "과거 바꾸기"와 달리 뒤 token의 원신호를 바꾸지 않으므로, 뒤 변화는 반쯤 겹치는 patch의 불일치에서 오지 않는다. 사용자가 걱정한 "자기 과거와 맞아야 한다는 민감도일 뿐"이라는 해석보다 한 단계 강하다.
3. K3(실제 과거에 맞는 query가 바뀐 과거의 query보다 정답 margin이 크다)는 통과했지만, 다른 sample의 변화량을 넣어도 margin이 같거나 더 내려간다(K4). 그래서 K3는 "학습된 model은 뒤 query가 흔들리면 평균적으로 margin이 줄어든다" 이상을 말하지 않는다. 자기 과거에 특이적이라는 말은 못 한다.
4. K5: 원신호 bump에서는 학습 전 network가 더 많이 전달한다(0.13 vs 0.07). 하지만 Neocortex token 0을 다른 beat의 token으로 바꾸는 영향 행렬에서는 학습 후가 먼 거리에서 더 크다(lag 5: 0.482 vs 0.361, lag 10: 0.373 vs 0.286; s = 2, 5에서는 비슷하거나 작음). 그래서 "학습이 전달을 만들었다"도, "학습이 전달을 줄였다"도 말하지 않는다.
5. family의 크기 의존: bump 0.1 → 0.3 → 1.0에서 carried 0.04 → 0.07 → 0.17, 뒤 경로 바뀐 예측 수도 증가. donor family의 margin 변화는 seed마다 부호가 다르다.
6. ETT(수치만): carried 0.08–0.15이고 ETTm1 / ETTm2에서는 끝 위치까지 거의 줄지 않는다. 그러나 뒤 query 경로의 MSE 변화는 ±0.04 % 안에서 부호가 섞인다. ETT에서는 표현에는 전달되지만 예측에는 거의 닿지 않는다.

## 확인해 줄 것
1. **판정 재현:** readings.json이 행과 사전 등록 규칙에서 그대로 나오는가(몇 개를 직접 다시 계산). 사전 등록 뒤에 규칙이나 label을 바꾼 흔적이 있는가.
2. **요청 2 해석:** 위 1–5가 자료로 뒷받침되는가. 특히
   - (a) 2 × 2 교환 칸(학습 때 보지 않은 시작 state, BatchNorm 고정)의 off-distribution 문제가 "원인은 시작 state"라는 말을 얼마나 약하게 만드는가.
   - (b) 3번의 "warm-up 상쇄" 해석이 분해 수치에서 수학적으로 따라 나오는가(V_pos(first) = V_pos(zero) + V_pos(term) + 2 cov_pos; 표 B의 다른 τ, 다른 층, base weight에서도 같은 방향인가). memd(최종 출력) 수준의 V_pos 유지와 어떻게 맞물리는가.
   - (c) 위치 해독은 ridge 선형 해독이다. 0.727 → 0.505는 선형 해독 가능성의 실제 감소다. "정보가 사라진 것이 아니다"라는 말이 이 자료로 정당한가, 아니면 "선형으로 읽기 어려워졌다"까지만 써야 하는가.
   - (d) 입력 자체의 위치 구조(token share 0.304, 뒤 위치일수록 전부 0인 token 비율이 커짐: 표 A 끝)가 해석에 어떤 영향을 주는가.
3. **요청 4 해석:** 위 1–6이 자료로 뒷받침되는가. 특히
   - (a) "model 내부의 인과 영향"이라는 말의 범위. 개입이 S = {k−1, k} 두 token을 바꾸므로 at_S에서 시작한 변화가 뒤로 전달되는 것인데, 이것을 "현재 token이 과거 token과 인과적 관계에 있다"고 쓸 수 있는가. 무엇을 덧붙여야 하는가.
   - (b) K3와 K4의 관계: K3를 쓸 가치가 있는가. 크기를 맞춘 대조가 없을 때 쓸 수 있는 가장 정직한 문장은 무엇인가. 다음에 필요한 대조(예: 같은 sample에서 부호만 바꾼 bump, query 공간에서 크기를 맞춘 무작위 방향)는 무엇인가.
   - (c) K5와 영향 행렬의 겉보기 충돌: 정규화(각 network 자기 spread로 나눔), 개입 종류(원신호 bump vs Neocortex token 교체), BatchNorm 통계 재추정 차이로 설명되는가.
   - (d) 숫자 표현: "약 7 %", "약 5 %", "57–77개 / 28,672"가 정의에 맞는가(분모가 무엇인지).
   - (e) at_S(기억 켬)가 source가 뒤로 갈수록 작아지고 memoffS(기억 끔)는 일정한 점의 의미.
4. **사용자가 걱정한 점:** 요청 4 원문은 fabk의 "과거 바꾸기" 결과가 우리 주장에 "약간 역행"하는 것 아니냐고 묻는다. 이번 결과로 그 걱정에 어떻게 답할 수 있는가(쓸 수 있는 말 / 없는 말).
5. **ETT:** 판정 없이 수치만 보고한다는 원칙이 지켜지는가. ETT fillpos에서 V_pos가 크게 오르는 것을 어떻게 적어야 하는가.
6. 행 파일이나 code에서 해석을 무효로 만들 결함을 찾으면 우선순위로 적는다.

## 답의 형식
- 맨 앞에 판정 한 줄씩: (가) 요청 2 해석 — 그대로 / 고쳐서 / 쓰면 안 됨, (나) 요청 4 해석 — 그대로 / 고쳐서 / 쓰면 안 됨.
- 내 초안 항목별(요청 2의 1–5, 요청 4의 1–6)로: 동의 / 고칠 것 / 반대 + 근거(수치, 파일).
- 쓸 수 있는 문장 / 쓸 수 없는 문장 표(요청 2, 요청 4 각각).
- 결함 표(있으면): 우선순위(P1 / P2 / P3), 파일:줄, 무엇이 틀렸는가, 어떻게 고치는가.
- 직접 다시 계산한 것은 "재계산", 하지 않은 것은 "not run".
