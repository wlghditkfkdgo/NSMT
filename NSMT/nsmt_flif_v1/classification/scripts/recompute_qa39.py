"""MODI 2026-12-29 (qa39 / E41): my own recomputation, from other files than the judge and without its code.

usage (classification folder): <env python> -I -B scripts/recompute_qa39.py --state <qa39 state> --state37 <qa37 state> --state38 <qa38 MIT state> --decision <decision_qa39.json>

macro-F1 with sklearn from the saved predictions of every validation beat (p1_raw.npz; the judge reads confusion matrices): the 24 runs at one
hippocampus step and the stored runs at four steps (qa37, and qa38 for state reset + position vector). All hold the same 15,323 labels in the same
order. Differences, signs, verdicts, differences of differences and the label by plain arithmetic; cross-entropy against the last epoch of the training
history (best_log_0.csv); energy from the operation counts of the record (0.9 pJ per AC, 4.6 pJ per MAC).
"""
import argparse
import csv
import json
import os

import numpy as np
from sklearn.metrics import f1_score

ap = argparse.ArgumentParser()
for k in ('state', 'state37', 'state38', 'decision'):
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


def verdict(d):
    m = float(np.mean(d))
    return 'better' if m >= .5 and sum(x > 0 for x in d) >= 2 else 'worse' if m <= -.5 and sum(x < 0 for x in d) >= 2 else 'no clear difference'


S3, C8, lab = (42, 7, 2026), ('F0', 'Fv', 'Fb', 'M0', 'Mv', 'Mb', 'D0', 'Db'), None
f1, f4 = {c: [] for c in C8}, {c: [] for c in C8 if c != 'Fv'}
for T, tab, val in ((1, f1, dec['values']), (4, f4, dec['values_T4'])):
    for c in tab:
        for s in S3:
            att = done(a.state, f'{c}-s{s}') if T == 1 else done(a.state38, f'p-s{s}') if c == 'Mv' else done(a.state37, f"st-pe{int(c[1] == 'b')}-{c[0]}-s{s}")
            z = np.load(os.path.join(att, 'out', 'p1_raw.npz'))
            lab = z['label'] if lab is None else lab
            if len(z['label']) != 15323 or not np.array_equal(lab, z['label']):
                bad.append(f'{c} T {T} seed {s}: other labels')
            tab[c].append(100 * f1_score(z['label'], z['pred_own'], average='macro', labels=range(5), zero_division=0))
            if T == 1:
                rec = json.load(open(os.path.join(att, 'out', 'p1.json')))
                run = open(os.path.join(att, 'run_dir.txt')).read().strip()
                h = list(csv.DictReader(open(os.path.join(run, 'log', 'best_log_0.csv'))))
                i = S3.index(s)
                same(f'{c} seed {s} last logged F1', float(h[-1]['val_f1']) * 100, tab[c][-1], 1.5e-4)
                ce = [k for k in ('val_ce', 'val_loss') if k in h[-1]]
                same(f'{c} seed {s} cross-entropy', float(h[-1][ce[0]]), dec['ce'][c][i], 1e-3)
                e = rec['energy']
                same(f'{c} seed {s} energy', (e['ac_op'] * 0.9 + e['mac_op'] * 4.6) * 1e-6, dec['energy'][c][i], 1e-9)
        for x, y in zip(tab[c], val[c]):
            same(f'{c} T {T}', x, y, 1e-9)
P = lambda tab, k: [p - q for p, q in zip(tab[k.split('-')[0]], tab[k.split('-')[1]])]
PAIRS = ['F0-M0', 'Fv-Mv', 'Fb-Mb', 'Fv-F0', 'Fb-F0', 'Mv-M0', 'Mb-M0', 'Db-D0', 'F0-Mv', 'F0-Mb', 'F0-D0', 'Fb-Db', 'Mb-Db', 'Fv-Db']
DD = ['F0-M0 minus Fv-Mv', 'F0-M0 minus Fb-Mb'] + [f'T_h 1 minus 4: {k}' for k in ('F0-M0', 'Fb-Mb', 'F0-D0', 'Fb-Db')]
lists = [(sorted(dec['pairs']), sorted(PAIRS)), (sorted(dec['pairs_T4']), sorted(k for k in PAIRS if 'Fv' not in k)), (sorted(dec['T1_minus_T4']), sorted(f4)), (sorted(dec['difference_of_differences']), sorted(DD)),
         (dec['registered'], PAIRS[:3]), (dec['registered_sub'], ['Fb-F0', 'Mb-M0']), (sorted(dec['values']), sorted(C8)), (sorted(dec['values_T4']), sorted(f4))]
n += len(lists)
bad += [f'list {x} against {y}' for x, y in lists if x != y]


def diffs(name, d, r):
    if len(r['diff']) != 3:
        bad.append(f'{name}: {len(r["diff"])} seeds')
    for i, (x, y) in enumerate(zip(d, r['diff'])):
        same(f'{name} seed {S3[i]}', x, y, 1e-9)


for nm, tab in (('pairs', f1), ('pairs_T4', f4)):
    for k, r in dec[nm].items():
        d = P(tab, k)
        diffs(f'{nm} {k}', d, r)
        same(f'{nm} {k} mean', float(np.mean(d)), r['mean'], 1e-9)
        same(f'{nm} {k} median', float(np.median(d)), r['median'], 1e-9)
        n += 1
        if verdict(d) != r['verdict'] or sum(v > 0 for v in d) != r['pos']:
            bad.append(f'{nm} {k}: verdict')
for c, r in dec['T1_minus_T4'].items():
    d = [p - q for p, q in zip(f1[c], f4[c])]
    diffs(f'T 1 - 4 {c}', d, r)
    same(f'T 1 - 4 {c}', float(np.mean(d)), r['mean'], 1e-9)
    n += 1
    if verdict(d) != r['verdict']:
        bad.append(f'T 1 - 4 {c}: verdict')
for k, r in dec['difference_of_differences'].items():
    if k.startswith('T_h'):
        p = k.split(': ')[1]
        d = [x - y for x, y in zip(P(f1, p), P(f4, p))]
    else:
        x, y = k.split(' minus ')
        d = [p - q for p, q in zip(P(f1, x), P(f1, y))]
    diffs(k, d, r)
    same(k, float(np.mean(d)), r['mean'], 1e-9)
v = [verdict(P(f1, k)) for k in ('F0-M0', 'Fv-Mv', 'Fb-Mb')]
b = [x == 'better' for x in v]
one = '위치 {}이 있을 때만 상태 유지의 추가 이득이 기준을 충족했다 (두 조건의 효과 크기가 다르다는 판정은 아니다)'
want = ('위치 벡터가 있을 때와 위치 편향이 있을 때 각각 상태 유지의 추가 이득이 기준을 충족했다' if b[1] and b[2] else one.format('벡터').replace('벡터이', '벡터가') if b[1] else one.format('편향') if b[2]
        else '위치 정보가 있는 두 조건 모두 상태 유지가 더 높다는 기준을 충족하지 못했다 (같다는 뜻은 아니다)') + '; 위치 정보가 없을 때는 기준을 충족' + ('했다' if b[0] else '하지 못했다')
low = [k for k, x in zip(('F0-M0', 'Fv-Mv', 'Fb-Mb'), v) if x == 'worse']
want += '; 상태 유지가 더 낮다고 판정된 비교: ' + ', '.join(low) if low else ''
n += 1
if want != dec['label']:
    bad.append(f"label {dec['label']} (mine: {want})")
e4 = {c: [] for c in f4}                                               # the stored energies at four steps: from the text records
RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
for c in f4:
    for i, s in enumerate(S3):
        p = f'flif-v1-qa38/runs/p-s{s}/p1.json' if c == 'Mv' else f'flif-v1-qa37/runs/st-pe1-{c[0]}-s{s}/p1.json' if c[1] == 'b' else f'flif-v1-qa36/runs/mit-c8s8-{c[0]}-s{s}/eval.json'
        e = json.load(open(os.path.join(RES, p)))['energy']
        same(f'{c} seed {s} energy at four steps', (e['ac_op'] * 0.9 + e['mac_op'] * 4.6) * 1e-6, dec['energy_T4'][c][i], 1e-9)
for T, tab in ((1, f1), (4, f4)):
    print(f'T = {T}, validation macro-F1 (%):', {c: [round(v, 3) for v in tab[c]] + [round(float(np.mean(tab[c])), 3)] for c in tab})
print({k: [round(v, 3) for v in P(f1, k)] + [round(float(np.mean(P(f1, k))), 3), verdict(P(f1, k))] for k in ('F0-M0', 'Fv-Mv', 'Fb-Mb')})
print(f'{n} values compared with the judge, {len(bad)} differ', *bad, sep='\n')
raise SystemExit(bool(bad))
