"""MODI 2026-12-28 (qa38 / E40 part 1): my own recomputation of the MIT-BIH numbers, from other files than the judge and without its code.

usage (classification folder): <env python> -I -B scripts/recompute_qa38_mit.py --state <qa38 state> --state37 <qa37 state> --decision <decision_mit.json>

8 / 8 (validation): macro-F1 with sklearn from the saved predictions of every beat (p1_raw.npz of qa38 for P, of qa37 for the stored models);
  the judge reads confusion matrices. All conditions must hold the same 15,323 labels in the same order.
11 patches (test): macro-F1 from log/confusion_matrix.csv in the run folder of every RESULT row (stored and new); the judge reads the RESULT rows.
Then differences, signs and verdicts by plain arithmetic, against the judge's decision file (tolerance 2e-4 %p at 11 patches: 6-decimal rows).
"""
import argparse
import glob
import json
import os
import re

import numpy as np
from sklearn.metrics import f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
CLS = os.path.dirname(HERE)
ap = argparse.ArgumentParser()
for k in ('state', 'state37', 'decision'):
    ap.add_argument('--' + k, required=True)
a = ap.parse_args()
dec = json.load(open(a.decision))
bad, n = [], 0


def same(name, x, y, tol):
    global n
    n += 1
    if not abs(x - y) <= tol:
        bad.append(f'{name}: {x} against {y}')


def done(state, jid):
    d = os.path.join(state, 'jobs', jid)
    return os.path.join(d, json.load(open(os.path.join(d, 'DONE')))['attempt'])


def verdict(d, need):
    m = float(np.mean(d))
    return 'better' if m >= .5 and sum(x > 0 for x in d) >= need else 'worse' if m <= -.5 and sum(x < 0 for x in d) >= need else 'no clear difference'


# ---- 8 / 8
S3, f8, lab = (42, 7, 2026), {}, None
for c in 'FPXSMUD':
    f8[c] = []
    for s in S3:
        p = os.path.join(done(a.state, f'p-s{s}') if c == 'P' else done(a.state37, f'x-pe0-s{s}' if c == 'X' else f'st-pe0-{c}-s{s}'), 'out', 'p1_raw.npz')
        z = np.load(p)
        lab = z['label'] if lab is None else lab
        if len(z['label']) != 15323 or not np.array_equal(lab, z['label']):
            bad.append(f'{c} seed {s}: other labels')
        f8[c].append(100 * f1_score(z['label'], z['pred_own'], average='macro', labels=range(5), zero_division=0))
    for x, y in zip(f8[c], dec['A']['values'][c]):
        same(f'8/8 {c}', x, y, 1e-9)
for k, r in dec['A']['pairs'].items():
    x, y = k.split('-'); d = [p - q for p, q in zip(f8[x], f8[y])]
    same(f'8/8 {k} mean', float(np.mean(d)), r['mean'], 1e-9)
    n += 1
    if verdict(d, 2) != r['verdict'] or sum(v > 0 for v in d) != r['pos']:
        bad.append(f'8/8 {k}: verdict')
n += 1
if (np.mean([p - q for p, q in zip(f8['F'], f8['P'])]) >= .5 and sum(p > q for p, q in zip(f8['F'], f8['P'])) >= 2) != dec['A']['pairs']['F-P']['pass']:
    bad.append('F - P pass')
print('8 / 8 validation macro-F1 (%):', {c: [round(v, 3) for v in f8[c]] + [round(float(np.mean(f8[c])), 3)] for c in f8})
# ---- 11 patches
S5 = (42, 7, 2026, 123, 1024)
COND = {'F': 'rd_pop_lif_memd', 'Qs': 'rd_pop_lif_spk', 'QKs': 'rd_pop_lif_spk_nqk', 'KVs': 'rd_pop_lif_spk_kv', 'memr': 'rd_pop_lif_memr', 'spkd': 'rd_pop_lif_spkd',
        'lif': 'rd_lif_memd', 'M': 'rd_pop_lif_memd_nml', 'U': 'rd_pop_lif_memd_nqu', 'D': 'spkall_lif'}
SUITE = dict(F='rd', Qs='qa29t', QKs='qa29t', memr='rdo', spkd='rdo', lif='rd', M='ctl', U='nqu', D='r1')
NEW = dict(KVs='kv', memr='memr', spkd='spkd', lif='lif')
f11 = {}
for c, cond in COND.items():
    f11[c] = []
    for s in S5:
        if c in NEW and (c == 'KVs' or s in (123, 1024)):
            files = [os.path.join(done(a.state, f'{NEW[c]}-s{s}'), 'res', 'raw.txt')]
        else:
            files = [os.path.join(CLS, 'results', f"flif-v1-mitbih-{'qa15t' if s in (123, 1024) and c in 'FMUD' else SUITE[c]}", 'raw.txt')]
        hit = []
        for f in files:
            for l in open(f):
                m = re.search(r' dir=(\S+)', l)
                if l.startswith('RESULT') and m and f' cond={cond} ' in l and f' seed={s} ' in l and ' pe=0 ' in l and ' val=0 ' in l and ' epochs=30 ' in l \
                        and not re.search(r' (patch|stride|hwd|hdrop|asm|bs|wu|lpad|taulr|auxs|pt|ht|kdw)=', l):
                    hit.append(m.group(1))
        if len(hit) != 1 or not os.path.exists(os.path.join(hit[0], 'log', 'confusion_matrix.csv')):
            bad.append(f'{c} seed {s}: run folders {hit}'); f11[c].append(float('nan')); continue
        q = np.array([[int(x) for x in l.split(',')[1:]] for l in open(os.path.join(hit[0], 'log', 'confusion_matrix.csv')).read().split('\n')[1:6]])
        if q.sum() != 32833:
            bad.append(f'{c} seed {s}: {q.sum()} beats')
        tp = np.diag(q)
        f11[c].append(100 * float(np.mean(2 * tp / (q.sum(0) + q.sum(1)))))
    for x, y in zip(f11[c], dec['B']['values'][c]):
        same(f'11 patches {c}', x, y, 1.01e-4)
for k, r in dec['B']['pairs'].items():
    x, y = k.split('-'); d = [p - q for p, q in zip(f11[x], f11[y])]
    same(f'11 patches {k} mean', float(np.mean(d)), r['mean'], 2e-4)
    n += 1
    if verdict(d, 4) != r['verdict'] or sum(v > 0 for v in d) != r['pos'] or verdict(d[:3], 2) != r['old3']['verdict']:
        bad.append(f'11 patches {k}: verdict {verdict(d, 4)} / {r["verdict"]}')
print('11 patches test macro-F1 (%):', {c: [round(v, 3) for v in f11[c]] + [round(float(np.mean(f11[c])), 3)] for c in f11})
print(f'{n} values compared with the judge, {len(bad)} differ', *bad, sep='\n')
raise SystemExit(bool(bad))
