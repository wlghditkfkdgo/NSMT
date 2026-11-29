"""Independent recheck of summary_addnn.json (2026-11-29, exp/f-lif-pop-v3): re-reads the raw RESULT lines without adtune.py or the
summarizer; SpkMixer tags from results/check-adtune3-20261129/res_rule_adtune3.json (the residual-rule file, written before this suite)
and the G5 start tags written out here; recomputes every arm mean and every comparison (R, pair counts, verdict, mean difference,
energy ratio) and compares with the summary (1e-9). Prints PASS / FAIL lines and ALL CHECKS PASSED; exit 2 on any FAIL.
usage (from cinc_mixer_v1/): python -B results/check-addnn-20261129/recheck_addnn.py   (ADD_ROOT / ADD_OUT as the summarizer)
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
C = os.path.dirname(os.path.dirname(HERE))
ROOT = os.environ.get('ADD_ROOT') or os.path.join(C, 'results')
OUT = os.environ.get('ADD_OUT') or HERE
DSS, SEEDS = ('MSL', 'SMAP', 'PSM'), ('42', '7', '2026')
DNNS = ('ETSformer', 'PatchTST', 'Informer', 'Autoformer', 'FEDformer')
KEYS = ('aucpr', 'aucroc', 'pa_f1', 'raw_f1', 'pa_p', 'pa_r', 'syn_energy_uJ')
G5 = {'MSL': 'spkmx_lif_muxlin_or_lr0.002_L1', 'SMAP': 'spkmx_lif_muxlin_or_lr0.002_L1', 'PSM': 'spkmx_lif_muxlin_iand_lr0.002_L1'}
FAIL = []


def check(ok, m):
    print(('PASS ' if ok else 'FAIL ') + m)
    if not ok:
        FAIL.append(m)


def rows(*suites):
    out = []
    for su in suites:
        for l in open(os.path.join(ROOT, su, 'raw.txt')):
            if l.startswith('RESULT'):
                r = dict(t.split('=', 1) for t in l.split()[1:] if '=' in t)
                r['_su'] = su
                out.append(r)
    return out


S = json.load(open(os.path.join(OUT, 'summary_addnn.json')))
rr = json.load(open(os.path.join(ROOT, 'check-adtune3-20261129', 'res_rule_adtune3.json')))
tun = {ds: rr['arms']['selection'][ds]['tag'] for ds in DSS}
ian = {ds: rr['arms']['IAND-all'][ds]['tag'] for ds in DSS}
check(tun == S['final_tags'] and ian == S['iand_tags'], f'tags: tuned {tun}, IAND {ian} = summary')
spk = rows('flif-v1-ad-energy', 'flif-v1-ad-iand', 'flif-v1-ad-tune2', 'flif-v1-ad-tune3')
dnn = rows('flif-v1-ad-dnn')
check(not any(l.startswith('SKIP') for l in open(os.path.join(ROOT, 'flif-v1-ad-dnn', 'raw.txt'))), 'no SKIP line in the DNN suite')
check(len(dnn) == 45 and len({r['sha'] for r in dnn}) == 1, f'DNN suite: {len(dnn)} rows (want 45), one sha')
sfl = json.load(open(os.path.join(ROOT, 'flif-v1-ad-sfde', 'selected_lr.json')))['selected']
sfr = rows('flif-v1-ad-sfde')


def pick(L, pred):
    out = {}
    for ds in DSS:
        m = [r for r in L if r['ds'] == ds and r.get('holdout') == '0' and pred(ds, r)]
        got = sorted(r['seed'] for r in m)
        if got != sorted(SEEDS):
            check(False, f'rows {ds}: seeds {got}')
            return None
        out[ds] = {r['seed']: {k: float(r[k]) for k in KEYS} for r in m}
        if not all(math.isfinite(x) for s in out[ds].values() for x in s.values()) or any(r.get('energy_check') != 'ok' for r in m):
            check(False, f'rows {ds}: non-finite or energy_check')
    return out


A = {'SpkMixer tuned (OR, test-selected)': pick(spk, lambda ds, r: r['tag'] == tun[ds]),
     'SpkMixer IAND-all (tune3 res stage)': pick(spk, lambda ds, r: r['tag'] == ian[ds]),
     'SpkMixer start (11-19 G5)': pick(spk, lambda ds, r: r['tag'] == G5[ds]),
     'SF-de (11-18, lr only)': pick(sfr, lambda ds, r: r['tag'] == f'spk_ssa_lr{sfl[ds]}_L2_nalif')}
for n in DNNS:
    A[f'DNN {n}'] = pick(dnn, lambda ds, r, n=n: r['cond'] == f'dnn_{n}')
if any(v is None for v in A.values()):
    print(f'{len(FAIL)} CHECK(S) FAILED'); sys.exit(2)
m = lambda x: sum(x) / len(x)
for a, v in A.items():
    ok = all(abs(m([v[ds][s][k] for s in SEEDS]) - S['arms'][a][ds][k]) < 1e-9 for ds in DSS for k in KEYS)
    check(ok, f'arm means {a} = summary')
n_ok = 0
for c in S['comparisons']:
    a, b, k = c['A'], c['B'], c['metric']
    rd, flat, dd, es = [], [], [], []
    for ds in DSS:
        r_ = [100 * (A[a][ds][s][k] - A[b][ds][s][k]) / A[b][ds][s][k] for s in SEEDS]
        rd.append(m(r_)); flat += r_
        dd.append(m([A[a][ds][s][k] for s in SEEDS]) - m([A[b][ds][s][k] for s in SEEDS]))
        es.append(m([A[a][ds][s]['syn_energy_uJ'] for s in SEEDS]) / m([A[b][ds][s]['syn_energy_uJ'] for s in SEEDS]))
    R, hi, lo = m(rd), sum(t > 0 for t in flat), sum(t < 0 for t in flat)
    v = 'A better' if R >= 2 and hi >= 6 else ('A worse' if R <= -2 and lo >= 6 else 'no clear difference')
    ok = abs(R - c['R']) < 1e-9 and hi == c['hi'] and lo == c['lo'] and v == c['verdict'] and abs(m(dd) - c['d_mean']) < 1e-9 and abs(m(es) - c['energy']) < 1e-9
    n_ok += ok
    if not ok:
        check(False, f'comparison {k} {a} vs {b}')
check(n_ok == len(S['comparisons']) == 40, f'{n_ok} / {len(S["comparisons"])} comparisons recomputed equal (want 40)')
print('ALL CHECKS PASSED' if not FAIL else f'{len(FAIL)} CHECK(S) FAILED')
sys.exit(2 if FAIL else 0)
