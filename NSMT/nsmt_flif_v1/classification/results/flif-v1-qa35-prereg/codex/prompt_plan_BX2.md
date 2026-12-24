# Codex 감사 BX2 — qa35 / E37 (dendrite 제안 2단계) 사전 등록: BX 이후 수정본 확인 감사 (read-only)

**규칙**
- read-only다. 어떤 파일도 만들거나 고치지 마라.
- `NSMT/docs/ASSESMENT.md`에 append하지 마라. 이 폴더 밖 어떤 파일에도 쓰지 마라.
- GPU 작업, 학습, 평가를 실행하지 마라. python으로 파일을 읽거나 CPU에서 작은 계산을 하는 것은 괜찮다.
- 답은 한국어로 쓰고, paper 용어는 영어 그대로 둔다.
- 근거는 `in/` 안 파일의 경로와 행 번호로 인용하라.
- 추측은 "추측", 확인하지 못한 것은 "미확인"이라고 표시하라.

## 배경
- 너는 감사 BX(`in/out_BX.md`)에서 이 등록의 계획을 "수정 후 승인"으로 판정했다. 그때의 base는 e6169f471이었고, 그때 본 파일은 `in/bx_saw/`에 있다.
- 그 뒤 바뀐 것:
  1. base를 **f543121da**로 옮겼다. 이 commit은 qa33 / E35 사전 등록이고 tag는 `exp/nsmt-flif-neo-20261224-qa33-prereg`(snapshot)다. 그 부모는 qa34 결과 cbaf3f207이다. qa33은 지금 이 tag의 별도 worktree에서 74 run을 학습 중이다.
  2. qa33도 고친 학습 파일 6개(config.py, load_model.py, model.py, train_shd_qa30.py, scripts/run_mitbih4.sh, scripts/run_shd_qa30.sh)에서 충돌이 났다. 손으로 풀었다(qa33 쪽을 먼저, qa35 쪽을 뒤에).
  3. BX 지적 23개를 반영했다(초안 §9 표).
  4. 실험 번호 E35 → E37로 바꿨다.
  5. manifest 두 개를 다시 만들었다(attn_causal 0 추가).
  6. build check b1에 qa33 경로를 넣었다.
  7. qa33의 비학습 파일 14개를 NONTRAIN에 넣었다.
  8. interaction (S2 − S2q) − (Q1 − Q2)를 보고용으로 추가했다.
- BX는 "BX2는 설계 재감사로는 필요 없다. 다만 등록 직전 수정본에서 EFF 공식 경로, 활성 CSV와 weight list, MIT-BIH 반올림 예외와 채점표, base · TRAIN_BLOBS · manifest · tag 일치, skip 없는 precheck를 다시 확인하라"고 권했다. 이번 감사가 그 확인이다.

## 파일 (`in/`)
- `diff_training_vs_f543121da.patch`: 현재 학습 code 변경(새 base f543121da 대비 8개 파일).
- `bx_saw/diff_training_vs_e6169f471.patch`: BX가 본 학습 code 변경(옛 base 대비).
- `base_f543/`: f543121da의 학습 파일 8개와 `qa33_reg.py`(qa33 등록 내용: TRAIN_CHANGED, NONTRAIN, TRAIN_BLOBS).
- `cur/`: 현재 파일 전부(학습 8개 + qa35 새 파일 16개).
- `bx_saw/`: BX 때의 파일(학습 8개, judge, test, 효율, 점검, driver, manifest, 초안, 예상). 그때 예상 파일 이름은 `predictions_qa35.md`였고, 지금은 `cur/qa35_predictions.md`다.
- `checks/`: 최종 수정 뒤 점검 출력.
  - `build_7th.out`: build check 7회차, 136 PASS.
  - `cmd.out`: command check 끝부분, 1251 PASS.
  - `pool.out`: pool mock test, 16 PASS.
  - `t3_*.out`: judge · 효율 test.
- `qa35_prereg_entry_draft.md`: 등록 항목 초안. §13은 사용자 결정 사항이고 등록안은 모두 BX 권고와 같다.
- `out_BX.md`: 네 BX 출력.

## 질문
**Q1. rebase와 충돌 해결.**
- `base_f543/`와 `cur/`의 학습 파일 6개를 비교하라. qa33 동작이 하나라도 바뀌었는가? 기본값, T_h 1 / 2 치환, `--attn_causal`, `_nkm` / `_nkms`, runner의 `--hippo_T` 정확히-한-번 검사, SUITE / RES / LOG 보호, tag 규칙이 대상이다.
- qa35 추가분이 BX 때와 같은 뜻으로 남았는가? `bx_saw/diff_training_vs_e6169f471.patch`와 비교하라.
- 새로 넣은 두 곳(model.py의 `not self.attn_causal` 거부, train_shd_qa30.py의 tag 규칙과 오류 문구)이 맞는가?
- build check b1이 qa33 기본값과 qa33 등록 줄을 old = new로 충분히 덮는가(`cur/check_qa35_build.py`, `checks/build_7th.out`)?

**Q2. BX P1 수정(BX-01–09)이 실제 code에서 끝났는가?** 수정이 새 결함을 만들지 않았는지도 보라.
- 특히 효율 공식 경로를 보라: attempt 예약, 즉시 기록, verify 뒤 OFFICIAL, 공식 뒤 재측정 거부, 공동 judge의 attempt 1..N 검사, GPU UUID와 idle 검사, batch hash.
- 활성 CSV ↔ RESULT 결합과 weight list(MIT-BIH 55 / SHD 44, list sha 고정, judge 전 · 사이 · 뒤 확인)도 보라.
- MIT-BIH 반올림 예외(BX-07)와 채점표(12:38 addendum)가 judge · test · 초안에서 같은지 보라.

**Q3. 등록 일치.**
- BASE_SHA = f543121da인가?
- TRAIN_BLOBS 8개가 `cur/`의 학습 파일과 맞는가? git blob id = sha1("blob <size>\0" + 내용)이니 직접 계산해 대조하라.
- TRAIN_CHANGED와 NONTRAIN 집합이 맞는가? NONTRAIN에 qa33 파일 14개, qa34 파일, qa35 파일 16개가 들어 있고, 그 밖의 변경은 거부되는가?
- manifest의 sha가 judge에 등록된 값과 같은가? tag 이름이 driver · judge · 초안에서 같은가?
- skip 없는 precheck(code check 켬)가 tag 뒤에 통과할 조건이 갖춰졌는가?

**Q4. 실행 안전.** qa35는 qa33 학습이 끝난 뒤 같은 GPU 4장에서 돈다. 효율 측정은 쉬는 GPU 하나가 필요하다. 다음이 qa33 · qa34 · 이전 실험과 충돌하지 않는가?
- queue · lock 이름, 결과 · log 폴더 이름, 저장 suite 보호, 자원 점검.
- 이 driver의 eff mode가 다른 driver가 도는 동안 실수로 공식 측정을 하지 않는지도 보라. idle 검사 범위가 한 GPU뿐인 것의 영향도 포함한다.

**Q5. 초안의 정확성.**
- 초안 §0–§14의 숫자와 문장이 code · 점검 출력과 맞는가?
- 과장, 빠진 한계, 고쳐야 할 표현을 지적하라. 특히 "시간 + 메모리" 해석(E1 / E2 / E3), G1의 해석, 노출 공개(§0, §7)를 보라.

**Q6.** 지금 상태로 commit · tag하고 qa33 뒤에 실행해도 되는가?

## 출력 형식
1. 판정: "승인" / "수정 후 승인" / "보류" 중 하나와 한 줄 이유.
2. 지적 표: ID(BX2-01 …), 등급(P1 = 판정을 바꿀 수 있거나 등록을 깨는 문제, P2 = 고쳐야 하지만 판정을 바꾸지 않는 문제, P3 = 표현), 위치(파일:행), 지적, 권고 수정.
3. Q1–Q6에 대한 짧은 답(각 질문당 몇 줄).
4. 확인했지만 문제가 없는 항목 목록(무엇을 어떻게 확인했는지).
