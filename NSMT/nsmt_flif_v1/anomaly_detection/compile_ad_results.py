"""MODI 2026-12-10 (user 12-10 "2. 현재 AD 실험들의 결과표를 전부 자세하게 정리해줘"): builds the AD results compilation (Korean
markdown; the ★ entry of docs/MODI_PROJECT_LOG.md 2026-12-10) from the repository's result files. Read-only on the repository;
writes only OUT. Companion: recompute_ad_verdicts.py (verdict recomputation, output results/ad-recompute-20261210.txt).
usage: python -I compile_ad_results.py <OUT>"""
import json, math, os, re, sys
from collections import OrderedDict

ROOT = '/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning'
R = ROOT + '/NSMT/nsmt_flif_v1/anomaly_detection/results'
OUT = sys.argv[1]
SEEDS = [42, 7, 2026]
DS = ['SMD', 'MSL', 'SMAP', 'PSM']


def load(suite):
    rows = []
    for line in open(os.path.join(R, suite, 'raw.txt')):
        line = line.strip()
        if not line:
            continue
        assert line.startswith('RESULT '), (suite, line[:80])
        d = dict(t.partition('=')[::2] for t in line.split()[1:])
        d['seed'] = int(d['seed'])
        d['suite'] = suite
        rows.append(d)
    return rows


SUITES = ['flif-v1-ad', 'flif-v1-ad-sfde', 'flif-v1-ad-sfde-repro', 'flif-v1-ad-ep100', 'flif-v1-ad-hd01', 'flif-v1-ad-hd01-repro',
          'flif-v1-ad-nsmtcap', 'flif-v1-ad-auxhd01', 'flif-v1-ad-auxcap', 'flif-v1-ad-aux-repro', 'flif-v1-ad-sfdecap',
          'flif-v1-ad-nsaux', 'flif-v1-ad-nsaux-repro']
ALL = {s: load(s) for s in SUITES}


def pick(suite, cond, ds):
    out = {}
    for d in ALL[suite]:
        if d['cond'] == cond and d['ds'] == ds:
            assert d['seed'] not in out
            out[d['seed']] = d
    assert sorted(out) == sorted(SEEDS), (suite, cond, ds, sorted(out))
    return out


G = OrderedDict()
G['pop10'] = ('pop LIF (나), cap 10', {ds: ('flif-v1-ad', 'rd_pop_lif_memd') for ds in DS})
G['aux10'] = ('pop LIF (나) + aux, cap 10', {ds: ('flif-v1-ad', 'rd_pop_lif_memd_acc') for ds in DS})
G['sf10'] = ('Spikformer(DE), cap 10', {ds: ('flif-v1-ad-sfde', 'spkall_lif') for ds in DS})
G['popN'] = ('pop LIF (나), NSMT caps', {'SMD': ('flif-v1-ad-ep100', 'rd_pop_lif_memd'), 'MSL': ('flif-v1-ad-nsmtcap', 'rd_pop_lif_memd'),
                                         'SMAP': ('flif-v1-ad-nsmtcap', 'rd_pop_lif_memd'), 'PSM': ('flif-v1-ad-nsmtcap', 'rd_pop_lif_memd')})
G['sfN'] = ('Spikformer(DE), NSMT caps', {'SMD': ('flif-v1-ad-ep100', 'spkall_lif'), 'MSL': ('flif-v1-ad-sfdecap', 'spkall_lif'),
                                          'SMAP': ('flif-v1-ad-sfdecap', 'spkall_lif'), 'PSM': ('flif-v1-ad-sfdecap', 'spkall_lif')})
G['auxN'] = ('pop LIF (나) + aux, cap 100', {'SMD': ('flif-v1-ad-ep100', 'rd_pop_lif_memd_acc'), 'PSM': ('flif-v1-ad-auxcap', 'rd_pop_lif_memd_acc')})
G['recN'] = ('pop LIF (나) + recipe, NSMT caps', {ds: ('flif-v1-ad-hd01', 'rd_pop_lif_memd') for ds in DS})
G['auxrecN'] = ('pop LIF (나) + aux + recipe, cap 100', {ds: ('flif-v1-ad-auxhd01', 'rd_pop_lif_memd_acc') for ds in ['SMD', 'PSM']})
G['nsauxN'] = ('pop LIF (나) + NSMT aux, cap 100', {ds: ('flif-v1-ad-nsaux', 'rd_pop_lif_memd_nsaux') for ds in ['SMD', 'PSM']})
CELLS = {(g, ds): pick(s, c, ds) for g, (n, m) in G.items() for ds, (s, c) in m.items()}
RAND = json.load(open(os.path.join(R, 'flif-v1-ad-random.json')))
DNN = json.load(open(os.path.join(R, 'flif-v1-ad-dnnref.json')))


def mean(v):
    return sum(v) / len(v)


def f2(x):
    return f'{x:.2f}'


L = []
w = L.append

# ------------------------------------------------------------------ header
w('# AD (anomaly detection) 실험 결과 전체 정리 — MODI workstream (`NSMT/nsmt_flif_v1/anomaly_detection`)')
w('')
w('- 작성: 2026-12-10, 읽기 전용 집계(학습 / GPU 사용 없음). 모든 숫자는 `raw.txt`의 RESULT 줄에서 다시 계산했고, 요약 파일(`*-summary.md`)과 칸마다 대조했다.')
w('- 경로 약어: **`R/`** = `' + R + '/`, **log** = `' + ROOT + '/docs/MODI_PROJECT_LOG.md` (줄 번호는 이 파일 기준), '
  '**draft** = `' + ROOT + '/NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md` §6.')
w('- 집계 script: `NSMT/nsmt_flif_v1/anomaly_detection/compile_ad_results.py`(이 표), `recompute_ad_verdicts.py`(판정 재계산; 출력 `R/ad-recompute-20261210.txt`).')
w('- 용어')
w('  - **cap** = 학습 epoch 상한. "cap 10" = 12-02 protocol(최대 10 epoch). "NSMT caps" = NSMT 원문 AD script의 상한(SMD / MSL / PSM 100, SMAP 50). SMD / PSM에서는 "cap 100" = NSMT cap이다. 모든 run이 patience 3(validation MSE) early stopping을 쓰고, validation이 가장 좋은 weight로 test한다.')
w('  - model 이름: **pop LIF (나)** = `rd_pop_lif_memd`(우리 model). **+ aux** = `rd_pop_lif_memd_acc`(accumulation aux, w 0.1; 과거 token 복원, 학습 때만). '
  '**+ NSMT aux** = `rd_pop_lif_memd_nsaux`(NSMT 원문 AD aux: weak_decoder가 지금 token의 (저주파) patch를 복원; SMD α 0.2 / keep_ratio 0, PSM α 0.9 / keep_ratio 0.25). '
  '**+ recipe** = ETT main recipe(head weight decay 10 + head dropout 0.1; RESULT `hwd=10 hdrop=0.1`). **Spikformer(DE)** = `spkall_lif`(Neocortex 없음, relative position bias 끔 = PE off).')
w('  - **d** = A − B(같은 dataset·seed 쌍). **%p** = percentage point. 표의 숫자는 모두 % 단위(×100)다.')
w('')

# ------------------------------------------------------------------ 0. key facts
w('## 0. 먼저 볼 것 (요약)')
w('')
w('1. **AD에서 우리 model의 이점은 보이지 않는다.** 주 지표 AUC-PR에서 pop LIF (나)와 Spikformer(DE)는 cap 10(20.21 vs 20.23)과 NSMT caps(21.05 vs 21.09) 모두 같은 수준이다(S0 −0.01 %p, S1 −0.04 %p, 둘 다 no clear difference). PA-F1은 NSMT caps에서 우리가 뚜렷하게 낮다(S1 −1.45 %p, 4 / 8쌍, "worse"; 주로 SMAP −3.43, SMD −1.87). energy는 우리가 1.031배다.')
w('2. **모든 model이 약한 detector다.** SMAP에서는 모든 model의 AUC-PR(11.17–11.88)이 uniform random 점수(12.79)보다 낮고 AUC-ROC가 50 % 아래(43.4–45.3)다. PA-F1 4-dataset 평균은 random 점수(88.53)가 모든 model(82.23–83.68)과 published DNN 5개(78.18–82.91)보다 높다. 그래서 "PA-F1 평균이 DNN보다 높다"는 탐지 능력의 근거가 되지 못한다(log 12-03 09:30, 19:02).')
w('3. **ETT recipe(head wd 10 + head dropout 0.1)는 AD에서 해롭다.** H1 AUC-PR −1.99 %p(0 / 12쌍, worse), K1(aux model) −3.25 %p(0 / 6, worse). energy는 1.397배(SMAP 2.01배). PA-F1만 +0.63 / +0.99 %p로 올라간다(no clear difference). → AD에 채택하지 않음(12-09 11:35, 12-10 17:12).')
w('4. **aux는 정확도를 바꾸지 않는다.** accumulation aux: A1 +0.02 %p(cap 10), K3 / N0 +0.08 %p(cap 100). NSMT aux: N1 −0.09, N2 −0.01 %p. 대신 Neocortex 발화율(rho_neo)을 약 4–4.7배로 올린다(F0 4.659배, F1 4.129배); energy는 1.02배.')
w('5. **학습된 AD model은 Neocortex에 거의 기대지 않는다.** test 때 Neocortex 출력을 0으로 바꿔도 AUC-PR 감소는 평균 +0.02–0.29 %p(사전 기준 "relies" = 0.5 %p 미달). recipe model은 오히려 오른다(감소 −0.09 / −0.16 %p). epoch 상한을 10 → NSMT caps로 올리면 AUC-PR은 +0.84 / +0.86 %p(pop / SF), PA-F1은 −0.77 / +0.04 %p로 지표 방향이 갈린다. **AD 표에 어느 cap을 쓸지는 사용자 결정 대기**(log 12-10 17:12 §8, draft E5).')
w('- 대조 결과: 요약 파일 6개의 지표 칸 452개, 판정 행 전부, energy 배율, 재현 gate 5개를 raw.txt에서 다시 계산했다. **불일치 0건.**')
w('')

# ------------------------------------------------------------------ 1. experiment list
w('## 1. 실험 목록 (시간순)')
w('')
w('공통: dataset별 hyperparameter는 NSMT 원문 AD script 값(튜닝 없음, 3절 표), seed 42 / 7 / 2026, patience 3, best-validation weight로 test, label은 고르기에 쓰지 않음. lr = SMD / MSL / SMAP 5e-4, PSM 1e-4(모든 suite 같음; run 폴더 이름으로 확인).')
w('')
w('| # | suite (`R/<suite>/raw.txt`) | log 항목 (줄) | 목적 | model (cond) | dataset | seed | cap / patience | code sha | RESULT | SKIP | tag (commit) |')
w('|---|---|---|---|---|---|---|---|---|---|---|---|')
rows = [
    ('1', 'flif-v1-ad', '사전 고정 12-02 18:52 (L15373); 정정 12-02 21:15 (L15592); 결과 12-03 09:30 (L15683)',
     'A1: aux가 AD 점수를 바꾸는가; A2: 학습된 model이 Neocortex를 쓰는가(test 때 변형, 보고만)',
     'pop LIF (나) `rd_pop_lif_memd`, + aux `rd_pop_lif_memd_acc`', 'SMD / MSL / SMAP / PSM', '42 / 7 / 2026', '10 / 3', '416a42457', '24', '0',
     '`exp/nsmt-flif-neo-20261203-ad` (78fdc9178)'),
    ('2', 'flif-v1-ad-sfde-repro', '사전 등록 12-03 12:20 (L15871); 결과 12-03 19:02 (L15954)', '재현 gate: 새 code로 pop LIF (나) SMD 42 cap 10 → 저장 행과 54칸 같음',
     'pop LIF (나)', 'SMD', '42', '10 / 3', '4d01ade9e', '1', '0', 'snapshot `-20261203-adsf-prereg` (4d01ade9e); 결과 `-20261203-adsf` (94ac84e72)'),
    ('3', 'flif-v1-ad-sfde', '같음', 'S1 / S2: 우리 두 model − Spikformer(DE) (PE off), cap 10', 'Spikformer(DE) `spkall_lif`',
     'SMD / MSL / SMAP / PSM', '42 / 7 / 2026', '10 / 3', '4d01ade9e', '12', '0', '같음'),
    ('4', 'flif-v1-ad-ep100', '같음', 'SMD 학습 상한 pilot: cap 100 vs cap 10 (보고만)', 'pop LIF (나), + aux, Spikformer(DE)',
     'SMD', '42 / 7 / 2026', '100 / 3', '4d01ade9e', '9', '0', '같음 (worktree `wt-nsmt-adsf`)'),
    ('5', 'flif-v1-ad-hd01-repro', '사전 등록 12-08 23:23 (L18034); 결과 12-09 11:35 (L18134)', '재현 gate (54칸 같음)', 'pop LIF (나)', 'SMD', '42', '10 / 3',
     '27c9afc97', '1', '0', '`exp/nsmt-flif-neo-20261209-adhd01` (536a24472)'),
    ('6', 'flif-v1-ad-hd01', '같음', 'H1: ETT recipe − no recipe, 둘 다 NSMT caps', 'pop LIF (나) + recipe (`HWD=10 DROP=0.1`)', 'SMD / MSL / SMAP / PSM',
     '42 / 7 / 2026', '100 / 100 / 50 / 100, 3', '27c9afc97', '12', '0', '같음'),
    ('7', 'flif-v1-ad-nsmtcap', '같음', 'H1의 no-recipe 행(NSMT caps); SMD는 #4 재사용', 'pop LIF (나)', 'MSL / SMAP / PSM', '42 / 7 / 2026', '100 / 50 / 100, 3',
     '27c9afc97', '9', '0', '같음'),
    ('8', 'flif-v1-ad-aux-repro', '사전 등록 12-09 16:16 (L18282, 실험 A L18307); 결과 12-10 17:12 §3 (L18962)', '재현 gate: aux SMD 42 cap 10 (54칸 같음)',
     'pop LIF (나) + aux', 'SMD', '42', '10 / 3', '6a4e891da', '1', '0', '`exp/nsmt-flif-neo-20261210-adaux` (470733375)'),
    ('9', 'flif-v1-ad-auxhd01', '같음', 'K1: aux + recipe − aux, cap 100 (사용자 "주요 데이터셋 두 개")', 'pop LIF (나) + aux + recipe', 'SMD / PSM', '42 / 7 / 2026',
     '100 / 3', '6a4e891da', '6', '0', '같음'),
    ('10', 'flif-v1-ad-auxcap', '같음', 'K1의 aux(no recipe) PSM 행; SMD는 #4 재사용', 'pop LIF (나) + aux', 'PSM', '42 / 7 / 2026', '100 / 3', '6a4e891da', '3', '0', '같음'),
    ('11', 'flif-v1-ad-nsaux-repro', '사전 등록 12-09 17:42 (L18389); 결과 12-10 17:12 §5', '재현 gate G1 pop LIF (나) 54칸, G2 Spikformer(DE) 42칸', 'pop LIF (나), Spikformer(DE)',
     'SMD', '42', '10 / 3', 'bb78ab9fe', '2', '0', 'snapshot `-20261209-adnsaux-prereg` (bb78ab9fe); 결과 `-20261210-adnsaux` (470733375)'),
    ('12', 'flif-v1-ad-sfdecap', '같음', 'S1 (NSMT caps): pop LIF (나) − Spikformer(DE); SMD는 #4 재사용', 'Spikformer(DE)', 'MSL / SMAP / PSM', '42 / 7 / 2026',
     '100 / 50 / 100, 3', 'bb78ab9fe', '9', '0', '같음 (worktree `wt-nsmt-adnsaux`)'),
    ('13', 'flif-v1-ad-nsaux', '같음', 'F1 / F2 발화, N1 / N2 정확도: NSMT AD aux', 'pop LIF (나) + NSMT aux', 'SMD / PSM', '42 / 7 / 2026', '100 / 3', 'bb78ab9fe', '6',
     '0 (첫 실행 때 2: 아래)', '같음'),
]
for r in rows:
    w('| ' + ' | '.join(r) + ' |')
w('')
w('- 학습 run 90개(#1, 3, 4, 6, 7, 9, 10, 12, 13) + 재현 gate 5개(#2, 5, 8, 11; 모두 저장 행과 time_s / sha / dir 말고 같음 — 이번에 다시 대조: 54 / 54, 54 / 54, 54 / 54, 54 / 54, 42 / 42칸).')
w('- pool 시각: #1 12-02 18:53:32 → 12-03 09:28:16; #2–4 12-03 12:22:15 → 18:59:03(worktree `wt-nsmt-adsf`, pool log는 그 worktree에만 있음); #5–7 12-08 23:24:34 → 12-09 11:29:46; '
  '#8–10 12-09 16:16:35 → 12-10 04:54:46; #11–13 12-09 17:43:12 → 12-10 12:49:57 STOP → 재실행 12:52:19 → 17:04:46 ALL DONE.')
w('- **SKIP (#13):** NSMT aux PSM seed 42 / 7이 12-09 19:32 root disk가 가득 찬 뒤 약 17시간 멈춰 있었다(GPU 사용 0 %). 12-10 12:49 PID로 종료 → `SKIP(rc=143, no result)` 2줄. 같은 명령·같은 sha로 다시 돌렸고(`scripts/adnsaux_resume.sh`), SKIP 2줄은 `R/flif-v1-ad-nsaux/raw_skipped_hung-20261209.txt`로 옮겨 raw.txt에는 RESULT 6줄만 남았다. 멈춘 run의 `best_log_0.csv` 앞부분은 재실행과 byte 단위로 같았다(log 12-10 17:12 §1–2). 그 사이 나는 이 run들을 "진행 중"으로 잘못 보고했다(같은 항목에 기록).')
w('- 다른 pool log(`R/flif-v1-ad-pool.log`, `-hd01-pool.log`, `-aux-pool.log`, `-nsaux-pool.log`, worktree의 `flif-v1-adsf-pool.log`)의 SKIP 줄은 위 2줄뿐이다.')
w('')
w('### 1.1 학습 없는 분석 / 참고 파일')
w('')
w('| 파일 | 내용 | log 항목 |')
w('|---|---|---|')
w('| `R/flif-v1-ad-random.{md,json}` | uniform random 점수 5회(같은 protocol·지표 code) | 12-02 18:52 |')
w('| `R/flif-v1-ad-dnnref.json` | published PA-F1: Informer / Autoformer / ETSformer / FEDformer(TimesNet Table 15), PatchTST(One Fits All Table 27); NSMT Table 9 행은 내부 참고만 | 12-02 18:52 |')
w('| `R/checks-ad/neo_reach.txt`, `gate_probe.txt` | Neocortex 출력이 model 출력에 닿는가(학습 전 / 1 epoch) | 12-02 18:52, 정정 21:15 |')
w('| `R/aux-target-r2-20261209.txt` (`diag_aux_target_r2.py`) | NSMT AD aux target을 자기 patch가 설명하는 R² | 12-09 19:40 (L18552–) |')
w('| `R/flif-v1-ad-nsaux-firing.{md,json}` (`diag_nsaux_firing.py`) | 층별 / token 위치별 발화, silent feature, readout 크기(test 앞 20 batch) | 12-10 17:12 §5.2 |')
w('')
w('### 1.2 점검 폴더 (결과 아님, "점검")')
w('')
w('- smoke(1 epoch, seed 42): `R/smoke-ad-20261202/` (4줄, sha 919519891), `R/smoke-ad-20261202b/` (2줄), `R/smoke-adhd01-20261208/` (2줄, sha 칸 비어 있음 — scratchpad 사본에서 돌림), `R/smoke-adaux-20261209/` (2줄, 536a24472), `R/smoke-adnsaux-20261209/` (3줄, 6a4e891da).')
w('- 명령줄 / 요약 script 시험: `R/checks-ad/`, `R/checks-adsf/`, `R/checks-adhd01/`, `R/checks-adaux/`, `R/checks-adnsaux/` (각 log 항목에 ALL PASS로 기록).')
w('')
w('### 1.3 사전 예상 채점 (log에서 옮김)')
w('')
w('| batch | 맞음 | 틀림 / 반 |')
w('|---|---|---|')
w('| flif-v1-ad (12-03 09:30) | P1, P3, P4, P5 | **P2 틀림**(SMD에서도 Neocortex가 모든 run에서 출력에 닿음) |')
w('| adsf (12-03 19:02) | P1–P4 | **P5 일부 틀림**(상한 100에서 AUC-PR은 세 model 모두 up, 우리 PA-F1은 down) |')
w('| adhd01 (12-09 11:35) | P2, P3, P4 | **P1 틀림**(AUC-PR worse), **P5 틀림**(energy 1.397배) |')
w('| adaux (12-10 17:12) | P1, P3, P4, P5 | **P2 틀림**(PA-F1 +0.99 < +1) |')
w('| adnsaux (12-10 17:12) | Q2, Q3, Q4, Q6, Q7 | **Q1 반**(PA-F1 worse), **Q5 틀림**(0.886배, 기준 0.833 미달), **Q8 틀림**(neozero 감소 +0.199 < +0.293) |')
w('')

# ------------------------------------------------------------------ 2. master tables
w('## 2. 마스터 표 (raw.txt에서 직접 계산; 칸 = 평균 (seed 42 / 7 / 2026), %)')
w('')
w('행별 출처(suite / cond):')
w('')
w('| 행 | SMD | MSL | SMAP | PSM |')
w('|---|---|---|---|---|')
for g, (name, m) in G.items():
    w(f'| {name} | ' + ' | '.join(f'`{m[ds][0]}` {m[ds][1]}' if ds in m else '— (not run)' for ds in DS) + ' |')
w('')
w('- "4개 평균" = 4 dataset 평균(4개가 모두 있을 때만). "SMD·PSM 평균" = 두 dataset 평균(aux / recipe / NSMT aux 비교가 이 두 dataset에서만 돌았기 때문에 함께 적음).')
w('- **SMAP의 NSMT caps 행 = cap 10 행(숫자가 완전히 같음).** pop LIF (나)와 Spikformer(DE) 모두 SMAP best epoch이 5 / 6 / 9라 상한 50에서도 같은 weight로 test했다(log 12-09 11:35).')
w('')
METRICS = [('aucpr', '2.1 AUC-PR (주 지표; threshold 없음)'), ('pa_f1', '2.2 PA-F1 (point-adjusted F1, NSMT Table 9 지표)'),
           ('aucroc', '2.3 AUC-ROC'), ('raw_f1', '2.4 raw F1 (point adjustment 없음)')]
MYTAB = {}
for key, title in METRICS:
    w(f'### {title}')
    w('')
    w('| model × cap | SMD | MSL | SMAP | PSM | 4개 평균 | SMD·PSM 평균 |')
    w('|---|---|---|---|---|---|---|')
    for g, (name, m) in G.items():
        cs, ms = [], {}
        for ds in DS:
            c = CELLS.get((g, ds))
            if c is None:
                cs.append('—')
                ms[ds] = None
                MYTAB[(key, g, ds)] = None
                continue
            v = [float(c[s][key]) for s in SEEDS]
            ms[ds] = mean(v)
            s_ = f'{f2(100 * mean(v))} ({" / ".join(f2(100 * x) for x in v)})'
            cs.append(s_)
            MYTAB[(key, g, ds)] = s_
        four = f2(100 * mean(list(ms.values()))) if all(x is not None for x in ms.values()) else '—'
        two = f2(100 * (ms['SMD'] + ms['PSM']) / 2)
        MYTAB[(key, g, '4')], MYTAB[(key, g, '2')] = four, two
        w(f'| {name} | ' + ' | '.join(cs) + f' | {four} | {two} |')
    rv = {ds: RAND[ds][key]['mean'] for ds in DS}
    rs = {ds: RAND[ds][key]['sd'] for ds in DS}
    for ds in DS:
        MYTAB[(key, 'rand', ds)] = f2(100 * rv[ds])
    MYTAB[(key, 'rand', '4')] = f2(100 * mean(list(rv.values())))
    MYTAB[(key, 'rand', '2')] = f2(100 * (rv['SMD'] + rv['PSM']) / 2)
    w('| *uniform random 점수 (5회, 평균 ± sd)* | ' + ' | '.join(f'{100 * rv[ds]:.2f} ± {100 * rs[ds]:.2f}' for ds in DS)
      + f' | {MYTAB[(key, "rand", "4")]} | {MYTAB[(key, "rand", "2")]} |')
    if key == 'pa_f1':
        # 4-dataset means copied from the summary file (its 2-decimal rounding); json recomputation noted below the table
        summ = {}
        for ln in open(os.path.join(R, 'flif-v1-ad-summary.md')):
            pp = [c.strip() for c in ln.strip().strip('|').split('|')]
            if len(pp) == 6 and pp[0] in DNN['rows']:
                summ[pp[0]] = pp[5]
        for nm, vals in DNN['rows'].items():
            lab = f'{nm} (published)' if 'NSMT' not in nm else 'NSMT Table 9 (published; 내부 참고만, 논문 baseline 아님)'
            w(f'| *{lab}* | ' + ' | '.join(f2(vals[ds]) for ds in DS) + f' | {summ[nm]}† | {f2((vals["SMD"] + vals["PSM"]) / 2)} |')
    w('')
    src = {'aucpr': '', 'pa_f1': '', 'aucroc': '', 'raw_f1': ''}
w('- 출처: 위 행별 `R/<suite>/raw.txt`; random 행 `R/flif-v1-ad-random.json`; published 행 `R/flif-v1-ad-dnnref.json`(PA-F1만 있음; 출처 문구: TimesNet arXiv 2210.02186v3 Table 15, One Fits All arXiv 2302.11939v6 Table 27; '
  'NSMT Table 9의 PSM 열 오류는 원문 값으로 고침). published 행은 그 논문의 pipeline이라 같은 protocol 비교가 아니다.')
w('- AUC-PR의 random 기댓값 = 이상 비율이다(SMD 4.16, MSL 10.55, SMAP 12.79, PSM 27.74 %).')
w('- † published 행의 4개 평균은 요약 파일(`R/flif-v1-ad-summary.md` references 표)의 값을 그대로 옮겼다. json에서 다시 계산하면 PatchTST 82.055, NSMT 83.665로 소수 둘째 자리 반올림 경계에 있다(요약 파일 82.06 / 83.66; 숫자 자체의 차이는 아님). 나머지 넷(78.18 / 82.14 / 82.36 / 82.91)은 같다.')
w('')

# ---- cross-check
LABELS = {
    'pop LIF (나)': 'pop10', 'pop LIF (나) + aux': 'aux10', 'Spikformer(DE) (PE off)': 'sf10',
    'pop LIF (나) + recipe (head wd 10, dropout 0.1), NSMT caps': 'recN', 'pop LIF (나), NSMT caps': 'popN',
    'pop LIF (나), cap 10 (12-02, stored)': 'pop10', 'Spikformer(DE) (PE off), cap 10 (12-03, stored; reference)': 'sf10',
    'pop LIF (나) + aux + recipe (head wd 10, dropout 0.1), cap 100': 'auxrecN', 'pop LIF (나) + aux, cap 100': 'auxN',
    'pop LIF (나) + recipe, cap 100 (12-09, stored)': 'recN', 'pop LIF (나), cap 100 (stored)': 'popN',
    'pop LIF (나) + aux, cap 10 (12-02, stored; report)': 'aux10', 'pop LIF (나), cap 10 (12-02, stored; report)': 'pop10',
    'Spikformer(DE) (PE off), NSMT caps': 'sfN', 'Spikformer(DE), cap 10 (12-03, stored; report)': 'sf10',
    'pop LIF (나) + NSMT aux (SMD a 0.2 / keep 0, PSM a 0.9 / keep 0.25)': 'nsauxN',
    'pop LIF (나) + accumulation aux (w 0.1)': 'auxN', 'pop LIF (나), no aux': 'popN',
    'uniform random scores (5 draws)': 'rand', 'uniform random scores (5 draws; reference)': 'rand'}
SEC = {'## AUC-PR': 'aucpr', '## point-adjusted F1': 'pa_f1', '## AUC-ROC': 'aucroc', '## raw F1': 'raw_f1'}
SUMS = ['flif-v1-ad-summary.md', 'flif-v1-adsf-summary.md', 'flif-v1-ad-hd01-summary.md', 'flif-v1-ad-aux-summary.md',
        'flif-v1-ad-sfdecap-summary.md', 'flif-v1-ad-nsaux-summary.md']
nchk, mism, persum = 0, [], {}
for sm in SUMS:
    key, cols, n0 = None, None, nchk
    for line in open(os.path.join(R, sm)):
        line = line.rstrip('\n')
        if line.startswith('## '):
            key = next((k for p, k in SEC.items() if line.startswith(p)), None)
            cols = None
            continue
        if key and line.startswith('| model |'):
            cols = [c.strip() for c in line.strip('|').split('|')][1:]
            continue
        if key and cols and line.startswith('| ') and not line.startswith('|---'):
            parts = [c.strip() for c in line.strip('|').split('|')]
            lab, vals = parts[0], parts[1:]
            if lab not in LABELS:
                assert 'published' in lab, (sm, lab)
                continue
            for col, v in zip(cols, vals):
                if v == '':
                    continue
                ck = {'SMD': 'SMD', 'MSL': 'MSL', 'SMAP': 'SMAP', 'PSM': 'PSM', '4-dataset mean': '4', '2-dataset mean': '2'}[col]
                mine = MYTAB.get((key, LABELS[lab], ck))
                nchk += 1
                if v != mine:
                    mism.append((sm, key, lab, col, v, mine))
    persum[sm] = nchk - n0
w('### 2.5 요약 파일과의 대조')
w('')
w('| 요약 파일 | 대조한 지표 칸 | 불일치 |')
w('|---|---|---|')
for sm in SUMS:
    w(f'| `R/{sm}` | {persum[sm]} | {sum(1 for x in mism if x[0] == sm)} |')
w(f'| 합계 | {nchk} | {len(mism)} |')
for x in mism:
    w(f'- MISMATCH {x}')
w('')
w('- 각 칸은 문자열 그대로(소수 둘째 자리, seed 괄호 포함) 비교했다. published DNN 행은 대조 대상이 아니다(같은 json에서 옴).')
w('')

# ------------------------------------------------------------------ 3. energy / firing
w('## 3. energy, 발화율, epoch, validation MSE, 시간 (3 seed 평균)')
w('')
w('- syn energy = `syn_energy_uJ`(syops 수로 계산한 synaptic energy, test loader의 window 하나(모든 channel)당 µJ; 실측 전력 아님). rho_neo / rho_hippo = test pass의 Neocortex / hippocampus 평균 발화율(비율). Spikformer(DE)는 Neocortex가 없어 rho_neo가 없다(—).')
w('- time s는 run 시간이다. GPU를 다른 pool과 나눠 쓴 정도가 batch마다 달라 model 사이 비교에 쓰지 않는다(log 12-03 19:02). params는 학습 때만 쓰는 decoder를 포함한 수다(+ aux는 accumulation decoder만큼 많음; NSMT aux의 weak_decoder는 모든 dual-path model에 이미 있음).')
w('- 출처: 2절 행별 `R/<suite>/raw.txt` (`syn_energy_uJ`, `rho_neo`, `rho_hippo`, `best_epoch`, `epochs_run`, `val_mse_best`, `time_s`, `params`, `AC_op_M`).')
w('')
w('### 3.1 dataset별')
w('')
w('| model × cap | dataset | syn energy µJ | rho_neo | rho_hippo | best epoch / 돈 epoch (42, 7, 2026) | val MSE (best) | time s 평균 (범위) | params | AC 연산 M |')
w('|---|---|---|---|---|---|---|---|---|---|')
EN = {}
for g, (name, m) in G.items():
    for ds in DS:
        c = CELLS.get((g, ds))
        if c is None:
            continue
        r = [c[s] for s in SEEDS]
        e = mean([float(x['syn_energy_uJ']) for x in r])
        EN[(g, ds)] = e
        rn = '—' if r[0]['rho_neo'] in ('None', 'nan', '') else f'{mean([float(x["rho_neo"]) for x in r]):.4f}'
        rh = f'{mean([float(x["rho_hippo"]) for x in r]):.4f}'
        be = ', '.join(f'{x["best_epoch"]}/{x["epochs_run"]}' for x in r)
        ts = [int(x['time_s']) for x in r]
        w(f'| {name} | {ds} | {e:.2f} | {rn} | {rh} | {be} | {mean([float(x["val_mse_best"]) for x in r]):.6f} | {mean(ts):.0f} ({min(ts)}–{max(ts)}) | '
          f'{",".join(sorted(set(x["params"] for x in r)))} | {mean([float(x["AC_op_M"]) for x in r]):.2f} |')
w('')
w('### 3.2 energy 요약 (µJ, 3 seed 평균)과 배율')
w('')
w('| model × cap | SMD | MSL | SMAP | PSM | 4개 평균 | SMD·PSM 평균 |')
w('|---|---|---|---|---|---|---|')
for g, (name, m) in G.items():
    v = [EN.get((g, ds)) for ds in DS]
    four = f'{mean(v):.2f}' if all(x is not None for x in v) else '—'
    w(f'| {name} | ' + ' | '.join('—' if x is None else f'{x:.2f}' for x in v) + f' | {four} | {(EN[(g, "SMD")] + EN[(g, "PSM")]) / 2:.2f} |')
w('')
w('- 판정에 쓴 energy 배율은 "12 run(또는 6 run) 평균 energy의 비"다(4절 표의 energy 열). 예: S1(NSMT caps) 1.031배, H1 1.397배(SMAP만 151.64 / 75.31 = 2.01배; recipe에서 SMAP AC 연산이 8.52 → 85.53 M으로 10배), K1 1.091배, N2 1.020배.')
w('- recipe 행은 validation MSE가 6–148배 높고(12 / 12쌍) 훨씬 일찍 멈춘다(MSL best epoch 1 / 1 / 3). PSM recipe 행은 3 seed 모두 best 24 / 돈 28 epoch이다(pop, aux 둘 다; 관찰만).')
w('- 모든 NSMT-caps / cap-100 run은 상한 전에 early stopping으로 멈췄다. cap 10에서는 36 run 중 30 run이 상한(10번째 epoch)에서 best였다(아직 좋아지는 중; 예외는 SMAP seed 42 / 7의 6 run).')
w('')
w('### 3.3 Neocortex 발화 비율 판정 (F0–F2; `R/flif-v1-ad-nsaux-summary.md`에서 그대로)')
w('')
src = open(os.path.join(R, 'flif-v1-ad-nsaux-summary.md')).read().split('\n')


def block_after(lines, head_prefix, stop_prefixes=('## ', '### ')):
    out, on = [], False
    for ln in lines:
        if ln.startswith(head_prefix):
            on = True
            continue
        if on:
            if any(ln.startswith(p) for p in stop_prefixes):
                break
            out.append(ln)
    while out and out[0].strip() == '':
        out.pop(0)
    while out and out[-1].strip() == '':
        out.pop()
    return out


for ln in block_after(src, '## firing'):
    w(ln)
w('')
w('- rho 비율은 raw.txt에서 다시 계산해 같았다(F1 rho_neo G 4.129, 6 / 0; F2 0.886, 1 / 5; F0 4.659, 6 / 0; rho_hippo 0.944 / 1.031 / 0.916).')
w('')
w('### 3.4 층별 발화율 (`R/flif-v1-ad-nsaux-summary.md`, 출처 각 run의 `log/neuron_energy.csv`)')
w('')
for hdr in ['### per-layer firing rate, SMD', '### per-layer firing rate, PSM']:
    w('**' + hdr.replace('### ', '') + '**')
    w('')
    for ln in block_after(src, hdr):
        w(ln)
    w('')
w('- 사후 분석(`R/flif-v1-ad-nsaux-firing.md`, test 앞 20 batch, 판정에 안 씀): aux 없음 PSM에서 Neocortex 입력층 4.2 %, 마지막 층 5.2 %의 feature가 한 번도 발화하지 않고, 두 aux model은 0 %다. '
  'Neocortex readout 크기(token별 평균 |값|)는 aux 없음 SMD 0.12 → 0.91, accumulation aux 0.35 → 1.47, NSMT aux 0.34 → 1.0(앞 몇 token 뒤 평평). token별 표 전체는 그 파일에 있다.')
w('')

# ------------------------------------------------------------------ 4. verdicts
w('## 4. 판정 표 (요약 파일에서 그대로 옮김)')
w('')
w('- 규칙(사전 고정, 12-02 A1 규칙): **뚜렷한 차이** = 평균 d ≥ +1 %p이고 d > 0이 8 / 12쌍(6쌍 비교는 4 / 6) 이상이면 "better", 반대면 "worse", 그 밖은 "no clear difference". '
  '**채택 기준(bar)** = 평균 d ≥ +0.1 %p이고 energy A / B ≤ 1.5배. 주 지표는 AUC-PR, PA-F1은 함께 보고; AUC-ROC / raw F1은 보고만. 두 판정을 늘 함께 낸다.')
w('- 대조: 모든 행의 평균 d, 쌍 수, energy 배율, dataset별 d를 raw.txt에서 다시 계산했다. **모두 같다**(`R/ad-recompute-20261210.txt` "VERDICT RECOMPUTE").')
w('')
w('| 비교 (d = A − B) | 쌍 | 지표 | 평균 d (%p) | d > 0 / d < 0 | 뚜렷한 차이 | energy A / B | bar | SMD | MSL | SMAP | PSM | 출처 |')
w('|---|---|---|---|---|---|---|---|---|---|---|---|---|')
# A1 (flif-v1-ad-summary; no per-dataset columns -> recomputed, marked *)


def recompute(ga, gb, dss, key):
    per = {}
    for ds in dss:
        a, b = CELLS[(ga, ds)], CELLS[(gb, ds)]
        per[ds] = mean([float(a[s][key]) - float(b[s][key]) for s in SEEDS])
    return per


a1 = open(os.path.join(R, 'flif-v1-ad-summary.md')).read().split('\n')
for ln in block_after(a1, '## A1'):
    if ln.startswith('| metric') or ln.startswith('|---') or not ln.startswith('|'):
        continue
    p = [c.strip() for c in ln.strip('|').split('|')]
    per = recompute('aux10', 'pop10', DS, p[0])
    w(f'| A1 pop LIF (나) + aux − pop LIF (나), cap 10 (사전 고정) | 12 | {p[0]} | {p[1]} | {p[2]} | {p[3]} | {p[4]} | {p[5]} | '
      + ' | '.join(f'{100 * per[ds]:+.2f}*' for ds in DS) + ' | `R/flif-v1-ad-summary.md` |')


def copy_verdicts(sm, npairs):
    lines = open(os.path.join(R, sm)).read().split('\n')
    body = block_after(lines, '## verdicts')
    hdr = [c.strip() for c in body[0].strip('|').split('|')]
    for ln in body[2:]:
        if not ln.startswith('|'):
            continue
        p = [c.strip() for c in ln.strip('|').split('|')]
        d = dict(zip(hdr, p))
        per = [d.get(f'{ds} d', '—') for ds in DS]
        clear = next(v for k, v in d.items() if k.startswith('clear difference'))
        en = next(v for k, v in d.items() if k.startswith('energy'))
        bar = next(v for k, v in d.items() if k.startswith('bar'))
        w(f'| {d["comparison"]} | {npairs} | {d["metric"]} | {d["mean d (%p)"]} | {d["pairs d > 0 / d < 0"]} | {clear} | {en} | {bar} | '
          + ' | '.join(per) + f' | `R/{sm}` |')


copy_verdicts('flif-v1-adsf-summary.md', 12)
copy_verdicts('flif-v1-ad-hd01-summary.md', 12)
copy_verdicts('flif-v1-ad-aux-summary.md', 6)
copy_verdicts('flif-v1-ad-sfdecap-summary.md', 12)
copy_verdicts('flif-v1-ad-nsaux-summary.md', 6)
w('')
w('- \\* A1의 dataset별 d는 요약 파일에 없어서 raw.txt에서 계산했다.')
w('- 같은 비교의 다른 이름: H2(12-09) = C2(12-10); K3(12-10 adaux) = N0(12-10 adnsaux); S1(12-03, cap 10) = S0(12-10).')
w('- "report only" 행은 사전 등록된 질문이 아니라 보고용이다. 사전 등록된 질문: A1, S1 / S2(12-03), H1, K1, S1(12-10, NSMT caps), N1 / N2, F1 / F2.')
w('')
w('### 4.1 SMD 학습 상한 pilot (`R/flif-v1-adsf-summary.md` 그대로; 보고만, 읽기 규칙: 평균 d ≥ +1 %p이고 3 / 3 seed면 "up", 반대면 "down")')
w('')
ad = open(os.path.join(R, 'flif-v1-adsf-summary.md')).read().split('\n')
for ln in block_after(ad, '## epoch-cap pilot'):
    if ln.startswith('Published PA-F1'):
        break
    w(ln)
w('')

# ------------------------------------------------------------------ 5. variants
w('## 5. test 때 Neocortex 변형 (같은 weight; 보고만)')
w('')
w('- 변형: **neozero** = Neocortex readout을 0으로(lesion), **memoff** = token마다 Neocortex를 따로 돌림(state가 token을 건너가지 않음), **neoshuf** = Neocortex가 row마다 무작위 순서로 token을 읽음(출력은 제자리로).')
w('- **drop** = AUC-PR(정상) − AUC-PR(변형), %p. 양수면 변형이 점수를 낮춘다(= model이 그 부분에 기댄다). 읽기 규칙(12-02 A2): "relies" = 평균 drop ≥ 0.5 %p이고 drop > 0이 10 / 12 run 이상, "reversed"는 반대, 그 밖은 "no clear reliance". 의존은 이득이 아니다.')
w('- fchg = 변형으로 test 점수가 하나라도 바뀐 test 지점의 비율. Spikformer(DE)는 Neocortex가 없어 해당 없음. 출처: 2절 행별 `R/<suite>/raw.txt` (`*_aucpr`, `*_fchg`).')
w('')
w('### 5.1 raw.txt에서 계산 (칸 = 평균 drop (drop > 0인 seed 수 / 3))')
w('')
w('| model × cap | 변형 | SMD | MSL | SMAP | PSM | 전체 평균 (drop > 0 / run) | fchg 범위 |')
w('|---|---|---|---|---|---|---|---|')
for g, (name, m) in G.items():
    if g.startswith('sf'):
        continue
    for var in ['neozero', 'memoff', 'neoshuf']:
        cs, alld, fch = [], [], []
        for ds in DS:
            c = CELLS.get((g, ds))
            if c is None:
                cs.append('—')
                continue
            dd = [float(c[s]['aucpr']) - float(c[s][var + '_aucpr']) for s in SEEDS]
            alld += dd
            fch += [float(c[s][var + '_fchg']) for s in SEEDS]
            cs.append(f'{100 * mean(dd):+.3f} ({sum(1 for x in dd if x > 0)}/3)')
        w(f'| {name} | {var} | ' + ' | '.join(cs) + f' | {100 * mean(alld):+.3f} ({sum(1 for x in alld if x > 0)} / {len(alld)}) | {min(fch):.3f}–{max(fch):.3f} |')
w('')
w('### 5.2 요약 파일의 표 (그대로)')
w('')
w('**A2 (`R/flif-v1-ad-summary.md`, cap 10, 12 run)**')
w('')
for ln in block_after(a1, '## A2'):
    w(ln)
w('')
w('**SMD / PSM만, cap 100 (`R/flif-v1-ad-aux-summary.md`)**')
w('')
ax = open(os.path.join(R, 'flif-v1-ad-aux-summary.md')).read().split('\n')
for ln in block_after(ax, '## test-time Neocortex variants'):
    if ln.startswith('Runs stopped early'):
        break
    w(ln)
w('')
w('**SMD / PSM만, cap 100 (`R/flif-v1-ad-nsaux-summary.md`)**')
w('')
for ln in block_after(src, '## test-time Neocortex variants'):
    if ln.startswith('Runs stopped early'):
        break
    w(ln)
w('')
w('- 대조: 5.1의 cap 10 전체 평균(pop +0.024 / +0.011 / +0.048, aux +0.069 / +0.052 / +0.084)과 SMD·PSM 6 run 평균(pop NSMT caps +0.293 / +0.008 / +0.164, aux +0.185 / +0.121 / +0.095, recipe −0.233 / −0.141 / −0.271, aux + recipe −0.159 / −0.016 / −0.132, NSMT aux +0.199 / +0.096 / +0.062)이 요약 파일과 같다.')
w('- 12-09 11:35 log의 hd01 4-dataset 값("원래 값 대비" = 변형 − 정상, 부호 반대): no recipe memoff −0.05 (10 / 12), neoshuf −0.17 (10 / 12), neozero −0.23 (8 / 12); recipe +0.04, +0.12, +0.09 → 5.1의 '
  '"pop LIF (나), NSMT caps" (+0.054 (10 / 12), +0.165 (10 / 12), +0.225 (8 / 12))와 "+ recipe" (−0.040, −0.123, −0.089)와 같다(반올림·부호만 다름).')
w('- 읽기: "relies" 기준(평균 0.5 %p)을 넘는 행은 없다. 가장 큰 감소는 pop LIF (나) NSMT caps의 PSM neozero +0.641 %p(3 / 3)다. SMAP에서는 recipe를 포함한 모든 model·모든 변형·모든 run에서 AUC-PR이 내려간다(+0.02 – +0.32 %p). 그러나 SMAP은 model이 random보다 나쁜 dataset이다. pop LIF (나) + recipe는 PSM에서 세 변형 모두 AUC-PR이 오른다(drop −0.275 – −0.501 %p, 0 / 3).')
w('')

# ------------------------------------------------------------------ 6. protocol
w('## 6. 프로토콜 메모와 알려진 문제')
w('')
w('### 6.1 평가 방식 (code: `NSMT/nsmt_flif_v1/classification/train_ad.py`, `ad_metrics.py`; log 12-02 18:52)')
w('')
w('- **model:** `forecast_wrap.Forecaster`를 pred_len = 입력 길이 = 100으로 쓴다. 출력은 자기 입력 window의 복원이다. channel마다 따로(channel-independent), window마다 정규화(window normalisation, 출력에서 되돌림), patch P / stride P/2(끝 padding), flat head N·D → 100. NSMT 원문 AD model(`_testing`)과 같은 배치.')
w('- **data:** TSLib AD loader(NSMT와 byte 단위로 같음). StandardScaler는 학습 파일로 맞춤. window 100, step 1(SMD는 100). label은 test 파일에만 있다.')
w('- **validation:** 학습 파일의 마지막 20 %를 **복사한** 것이다(`data_loader.py` `self.val = self.train[(int)(data_len * 0.8):]`). 학습 window와 겹치므로 early stopping은 독립 검증이 아니다(감사 지적, log 12-09 11:35 한계).')
w('- **학습:** MSE 복원 손실(+ aux: (1 − w)·MSE + w·aux). AdamW(body wd 0.06, 1-D parameter wd 제외), ReduceLROnPlateau(validation MSE), early stopping patience 3(delta 0), epoch당 validation 1번. **best-validation weight로 test**(NSMT `train.py`는 마지막 epoch weight로 test — 다른 점).')
w('- **점수:** 시점마다 channel 평균 제곱 복원 오차. test 점수 벡터 = test window를 loader 순서로 이어 붙인 것. MSL / SMAP / PSM은 step 1이라 한 시점이 여러 window에 들어간다(그래서 "test 지점" 수가 window 수 × 100).')
w('- **threshold:** (학습 점수 + test 점수)의 (100 − anomaly_ratio) 백분위. anomaly_ratio SMD 0.5, MSL / SMAP / PSM 1. 예측 = 점수 > threshold.')
w('- **PA-F1:** NSMT `adjustment` 글자 그대로 — 이상 구간 안에서 한 점만 맞혀도 그 구간 전체를 맞힌 것으로 바꾼 뒤 P / R / F1. **raw F1** = 바꾸지 않은 F1. **AUC-PR** = average precision(sklearn), **AUC-ROC**. AUC-PR / AUC-ROC는 threshold가 없다. 주 지표 = AUC-PR(PA-F1은 random 점수로도 높게 나오기 때문).')
w('- **energy:** syops 수로 계산한 synaptic energy(`syn_energy_uJ`), 판정에 이것만 쓴다.')
w('')
w('| dataset | channel | patch / stride | token | emb | mlp | Neocortex 층 | lr | batch | anomaly_ratio | test 지점 | 이상 비율 | params pop LIF (나) / SF(DE) |')
w('|---|---|---|---|---|---|---|---|---|---|---|---|---|')
ch = {'SMD': 38, 'MSL': 55, 'SMAP': 25, 'PSM': 25}
hpt = {'SMD': ('8 / 4', 32, 4, 2, '5e-4', 128, 0.5), 'MSL': ('12 / 6', 64, 4, 4, '5e-4', 128, 1), 'SMAP': ('8 / 4', 128, 2, 2, '5e-4', 64, 1),
       'PSM': ('16 / 8', 64, 4, 4, '1e-4', 256, 1)}
for ds in DS:
    c = CELLS[('pop10', ds)][42]
    s = CELLS[('sf10', ds)][42]
    h = hpt[ds]
    w(f'| {ds} | {ch[ds]} | {h[0]} | {c["tokens"]} | {h[1]} | {h[2]} | {h[3]} | {h[4]} | {h[5]} | {h[6]} | {int(c["n_points"]):,} | {float(c["anomaly_frac"]):.4f} | {int(c["params"]):,} / {int(s["params"]):,} |')
w('')
w('- 출처: log 12-02 18:52 표(channel, batch), run 폴더 이름과 `logargs.txt`(patch, 층, emb, mlp, lr, batch, anomaly_ratio, weight_decay 0.06을 이번에 확인), RESULT 줄(token, test 지점, 이상 비율, params).')
w('')
w('### 6.2 알려진 문제와 정정 (log에 기록된 것)')
w('')
w('1. **SMAP은 random보다 나쁘다.** 모든 model의 AUC-ROC 43.4–45.3 %(< 50 %), AUC-PR 11.17–11.88 %(< random 12.79). 이상 지점의 복원 오차가 정상 지점보다 평균적으로 작다(12-03 09:30).')
w('2. **PA-F1은 random 점수가 이긴다.** random PA-F1: SMD 79.81, MSL 84.57, SMAP 93.82, PSM 95.91(평균 88.53). 모든 model이 MSL / SMAP에서 random보다 낮고, PSM에서는 비슷한 수준이다(95.10–96.45 vs 95.91). SMAP에서는 AUC-ROC < 50 %인데도 PA-F1이 DNN보다 높다. point adjustment가 점수를 부풀린다는 비판(Kim et al., AAAI 2022)이 log에 적혀 있다(12-03 12:20).')
w('3. **"PA-F1 평균이 DNN 5개보다 높다"는 Spikformer(DE)에도 성립한다**(cap 10 83.64, NSMT caps 83.68 — 우리보다 높음). 우리 model만의 근거가 아니다(12-03 19:02). PA-F1 평균 차이는 SMAP에서 온다(SMAP을 빼면 S1 +0.30 %p, 사후).')
w('4. **validation = 학습 꼬리의 복사본**(6.1). early stopping과 ReduceLROnPlateau가 독립 data를 보지 않는다.')
w('5. **cap 10에서 학습이 끝나지 않았다:** 36 run 중 30 run이 10번째 epoch에서 best. SMD / PSM은 NSMT caps에서 AUC-PR이 오르고 PA-F1이 내려간다(H2 / C2: AUC-PR +0.84, PA-F1 −0.77 %p).')
w('6. **정정 12-02 21:15:** 18:52의 "학습 전에는 Neocortex 경로가 닫혀 있다"는 평가 모드 BatchNorm으로 잰 잘못된 측정이었다. 맞는 서술은 "SMD를 1 epoch(55 step)만 학습한 model은 test 때 attention 출력 neuron이 발화하지 않아 Neocortex가 결과에 닿지 않는다". 사전 예상 P2도 이 판단에 기대 틀렸다. (code docstring `train_ad.py`에도 옛 문장이 남아 있음.)')
w('7. **정정 12-09 11:35 (사용자 보고):** "cap 10 (12-02, stored)" 행은 12-02 batch(code 416a42457)의 run이다. SMD / PSM run은 자정 뒤 시작해 폴더 날짜가 261203이다(MSL / SMAP은 261202). 감사 NF-008: 판정 script가 symbolic link 폴더를 통과시키던 구멍을 고쳤고, 결과는 오염되지 않았다(요약 / 판정 파일 byte 단위로 같음).')
w('8. **정정 12-09 19:40:** "NSMT AD aux의 target = 지금 token"은 SMD(keep_ratio 0)에서만 정확하다. MSL / SMAP / PSM은 window 전체 저주파 성분의 patch라 자기 patch가 R² 0.81–0.97을 설명하고 과거가 +0.016 – +0.107을 더한다(`R/aux-target-r2-20261209.txt`). F / N 판정 규칙은 그대로.')
w('9. **12-10 사고:** 4 run(그중 AD는 NSMT aux PSM 42 / 7)이 disk full 뒤 약 17시간 멈췄고 "진행 중"으로 잘못 보고했다. 같은 명령으로 재실행(1절). 요약 script 두 개의 열 이름 표시 버그(`summarize_adnsaux.py` 세 model이 모두 "pop LIF", `summarize_adaux.py` 이름이 쉼표에서 잘림)를 고쳤다 — 숫자·판정 불변(`-decision.json` byte 단위로 같음).')
w('10. **NSMT aux는 NSMT 구현 그대로가 아니다:** decoder 입력이 Neocortex spike가 아니라 memd readout(membrane)이고, early stopping은 결합 손실이 아니라 과제 validation MSE다(12-09 17:42 한계).')
w('11. **recipe 값(head wd 10, dropout 0.1)은 ETT test를 보고 고른 값**이고 AD에서 다시 고르지 않았다. AD head는 재구성 head라 ETT 예측 head와 역할이 다르다.')
w('12. **다른 code sha의 행을 섞은 비교:** SMD의 NSMT caps 행(pop / aux / SF)은 12-03 `4d01ade9e`(worktree `wt-nsmt-adsf`) run이다. 뒤 batch마다 재현 gate로 기본 경로가 같음을 확인했다(1절 #2, 5, 8, 11).')
w('13. **seed 3개, 6쌍 비교(K / N / F)는 dataset 2개뿐.** published DNN PA-F1은 그 논문 pipeline의 값이고, 이 workstream에서 DNN을 같은 pipeline으로 돌린 적은 없다.')
w('14. **이 workstream의 "+ aux"는 모두 accumulation aux다**(NSMT 원래 aux와 다른 손실; log 12-09 16:16 답 1). accumulation aux는 decoder parameter만큼 params가 많지만 추론 구조는 같다.')
w('')

# ------------------------------------------------------------------ 7. missing
w('## 7. 빠진 것 (돌리지 않은 조합)')
w('')
w('| model | cap 10 | NSMT caps (cap 100 / SMAP 50) |')
w('|---|---|---|')
w('| pop LIF (나) | SMD / MSL / SMAP / PSM | SMD / MSL / SMAP / PSM |')
w('| pop LIF (나) + aux (accumulation) | SMD / MSL / SMAP / PSM | SMD / PSM만 — **MSL / SMAP not run** |')
w('| Spikformer(DE) (PE off) | SMD / MSL / SMAP / PSM | SMD / MSL / SMAP / PSM |')
w('| pop LIF (나) + recipe | **not run** | SMD / MSL / SMAP / PSM |')
w('| pop LIF (나) + aux + recipe | **not run** | SMD / PSM만 — **MSL / SMAP not run** |')
w('| pop LIF (나) + NSMT aux | **not run** | SMD / PSM만 — **MSL / SMAP not run** (runner에 α / keep_ratio 값은 있음: MSL 0.5 / 0.25, SMAP 0.1 / 0.1) |')
w('| Spikformer(DE) + recipe / + aux | **not run** (aux는 Neocortex가 필요해 Spikformer(DE)에서는 거절됨) | **not run** |')
w('')
w('- **SWaT:** 사용자 요청으로 처음부터 제외(12-02 "SwaT 제외").')
w('- **다시 학습한 통제(기억 없는 / 순서 섞은 Neocortex로 학습):** AD에서는 not run. Neocortex contribution 주장에 필요하다고 12-02 / 12-03에 적었다. 지금 있는 것은 test 때 변형(5절)뿐이다.')
w('- **lr을 키운 시험**(12-09 16:16 답 3의 (b): SMD / PSM pop LIF (나) lr ×3, 6 run): not run(사용자는 (a)를 골랐다).')
w('- **NSMT식 마지막 epoch weight로 test:** not run(우리는 best-validation weight).')
w('- **DNN을 같은 pipeline으로:** 이 workstream에서는 not run(published PA-F1만; AUC-PR / AUC-ROC는 DNN 행이 없음). DNN 대비 energy도 not run.')
w('- **seed 4개 이상 / threshold 다른 방식:** not run.')
w('- **결정 대기:** AD 표의 cap(NSMT caps vs 10; draft E5, log 12-10 17:12 §8 항목 1). draft §2.2에 AD 설정 "미확정".')
w('')
w('## 8. 논문 초안 수치 등록부의 AD 항목 (draft §6)')
w('')
w('- **N13** accumulation aux: AD AUC-PR +0.02 %p; SMD Neocortex 발화율 0.052 → 0.245 (cap 100).')
w('- **N15** NSMT AD aux target R²(위 6.2 항목 8).')
w('- **N16** AD: neozero AUC-PR −0.02 / −0.07 %p; SMAP AUC-PR 11.88 < random 12.79; vs Spikformer(DE) −0.01 / +0.01 %p; ETT recipe −1.99 %p (0 / 12).')
w('- **N25** K1 −3.25 %p (worse), PA-F1 +0.99 %p; K2 −0.06 / +0.01; K3 +0.08 / +0.28; energy 1.091배.')
w('- **N26** S1 (NSMT caps) AUC-PR 21.05 vs 21.09 (−0.04), PA-F1 82.23 vs 83.68 (−1.45, worse); energy 1.031배; S0 −0.01 / −0.64.')
w('- **N27** F1 rho_neo 4.129배, F2 0.886배, F0 4.659배; N1 −0.09 / −0.08, N2 −0.01 / +0.20 %p; energy 1.020배.')
w('- 위 값은 모두 이 문서의 2–5절 표와 같다.')
w('')

open(OUT, 'w').write('\n'.join(L) + '\n')
print('written', OUT, len(L), 'lines; cross-check cells', nchk, 'mismatches', len(mism))
