"""MODI 2026-12-28 (qa37 / E39): independent recomputation of the qa37 results from the raw predictions.

Shares no code with summarize_qa37.py / eval_qa37.py: F1 by sklearn from the stored per-beat predictions, the controls, the restorations,
the labels and the P1 differences are computed again here and compared with decision.json. The beat lengths and the blank tokens are
computed again from the training csv (pandas; the fold by StratifiedKFold(5, shuffle, random_state 42), first split). Validation only.

usage (snn_recall python, from classification/): python -I -B scripts/recompute_qa37.py --state <state> --decision <decision.json> [--csv <train csv>]
"""
import argparse
import json
import os
import re

import numpy as np
from sklearn.metrics import f1_score

ap = argparse.ArgumentParser()
ap.add_argument('--state', required=True)
ap.add_argument('--decision', required=True)
ap.add_argument('--csv', default=None)
a = ap.parse_args()
D = json.load(open(a.decision))
seeds = [42, 7, 2026]
n_cmp = n_bad = 0
worst = 0.


def cmp(name, got, want, tol=1e-9):
    global n_cmp, n_bad, worst
    n_cmp += 1
    if isinstance(want, (bool, str)) or want is None:
        bad = got != want
    else:
        e = abs(float(got) - float(want))
        worst = max(worst, e)
        bad = not e <= tol
    if bad:
        n_bad += 1
        print('DIFF', name, got, want)


def folder(jid):
    root = os.path.join(a.state, 'jobs', jid)
    att = json.loads(open(os.path.join(root, 'DONE')).read())['attempt']
    return os.path.join(root, att, 'out')


def mf1(y, p, cls=False):
    f = f1_score(y, p, labels=[0, 1, 2, 3, 4], average=None, zero_division=0) * 100
    return f if cls else f.mean()


REACHED = dict(dir='rdir', dev='mean', mean='dev', mag='rmag')
if any(k.startswith('F|') for k in D.get('p0', {})):
    cells = ['c8s8', 'c16s8', 'c24s8', 'c32s8']
    full_drop = {}
    for cond in 'FS':
        for cell in cells:
            per = {}
            for s in seeds:
                z = np.load(os.path.join(folder(f'p0-{cell}-{cond}-s{s}'), 'p0_raw.npz'))
                keys = json.load(open(os.path.join(folder(f'p0-{cell}-{cond}-s{s}'), 'p0.json')))['keys']
                y, P = z['label'], z['pred']
                table = {k: np.mean([mf1(y, P[i, j]) for j in range(P.shape[1])]) for i, k in enumerate(keys) if '.' not in k.split('|')[0]}
                per[s] = (mf1(y, z['pred0']), table, z['n_wave'], z['n_blank'], z['length'], y)
            sets = sorted({k.split('|')[0] for k in per[42][1]})
            for zz in sets:
                rec = D['p0'][f'{cond}|{cell}|{zz}']
                ex, ga = {}, {}
                for i, s in enumerate(seeds):
                    f0, t = per[s][:2]
                    cmp(f'{cond} {cell} {zz} f0 {s}', f0, rec['f0'][i])
                    g = lambda x: t[f'{zz}|{x}']
                    c = lambda x: np.mean([v for k, v in t.items() if re.fullmatch(re.escape(f'{zz}|{x}') + r'#\d+', k)])
                    for x in ('full', 'dev', 'mean', 'dir', 'mag'):
                        cmp(f'{cond} {cell} {zz} drop {x} {s}', f0 - g(x), rec['drop'][x][i])
                        ex.setdefault(x, []).append(c('c_' + x) - g(x))
                        cmp(f'{cond} {cell} {zz} excess {x} {s}', ex[x][-1], rec['excess'][x][i])
                    for p, r in REACHED.items():
                        ga.setdefault(p, []).append(g(r) - g('full'))
                        cmp(f'{cond} {cell} {zz} gain {p} {s}', ga[p][-1], rec['gain'][p][i])
                        cmp(f'{cond} {cell} {zz} cgain {p} {s}', c('cr_' + p) - g('full'), rec['cgain'][p][i])
                    full_drop[(cond, cell, zz, s)] = f0 - g('full')
                ok = {}
                for p in REACHED:
                    both = sum(1 for e, q in zip(ex[p], ga[p]) if e > 0 and q > 0)
                    ok[p] = both >= 2 and sum(ex[p]) > 0 and sum(ga[p]) > 0
                    cmp(f'{cond} {cell} {zz} pass {p}', ok[p], rec['passes'][p]['ok'])
                    cmp(f'{cond} {cell} {zz} seeds {p}', both, rec['passes'][p]['seeds'])
                dr = [full_drop[(cond, cell, zz, s)] for s in seeds]
                fe = sum(1 for d, e in zip(dr, ex['full']) if d > 0 and e > 0) >= 2 and sum(dr) > 0 and sum(ex['full']) > 0
                if ok['dir']:
                    lab = 'R1' if not (ok['mean'] or ok['mag']) else 'R2'
                elif ok['mean'] or ok['mag']:
                    lab = 'R3'
                else:
                    lab = 'R4' if fe else 'R5'
                cmp(f'{cond} {cell} {zz} label', lab, rec['label'])
            if cond == 'F':
                d = [full_drop[('F', cell, 'blank', s)] - full_drop[('F', cell, 'wave', s)] for s in seeds]
                for i in range(3):
                    cmp(f'{cell} blank - wave {i}', d[i], D['blank_dominant'][cell]['diff'][i])
                cmp(f'{cell} blank dominant', sum(1 for v in d if v > 0) >= 2 and sum(d) > 0, D['blank_dominant'][cell]['yes'])
                for cl in ('all', 0, 1, 2, 3, 4):
                    y = per[42][5]
                    g = np.ones(len(y), bool) if cl == 'all' else y == cl
                    b = D['beats'][f'{cell}|{cl}']
                    cmp(f'{cell} beats {cl}', int(g.sum()), b['n'])
                    cmp(f'{cell} n_wave {cl}', int(per[42][2][g].sum()), b['n_wave'])
                    cmp(f'{cell} n_blank {cl}', int(per[42][3][g].sum()), b['n_blank'])
    cmp('p0 primary', D['p0']['F|c8s8|wave']['label'], D['p0_primary'])
    if a.csv:
        import pandas as pd
        from sklearn.model_selection import StratifiedKFold
        if 'test' in os.path.basename(a.csv):
            raise SystemExit('the training csv only')
        df = pd.read_csv(a.csv, header=None).to_numpy()
        X, y = df[:, :-1], df[:, -1].astype(int)
        _, va = next(iter(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)))
        for cell in cells:
            P = int(cell[1:-2])
            z = np.load(os.path.join(folder(f'p0-{cell}-F-s42'), 'p0_raw.npz'))
            x = X[va].astype(np.float32)
            cmp(f'{cell} labels', bool(np.array_equal(y[va], z['label'])), True)
            ln = np.array([(np.flatnonzero(r)[-1] + 1) if r.any() else 0 for r in x])
            cmp(f'{cell} lengths', bool(np.array_equal(ln, z['length'])), True)
            xp = np.concatenate([x, np.repeat(x[:, -1:], 5, 1)], 1)      # 187 -> 192 by repeating the last sample
            nb = np.array([[not xp[:, max(0, 8 * t + 8 - P):8 * t + 8][i].any() for t in range(12, 24)] for i in range(0, len(x), 37)]).sum(1)
            cmp(f'{cell} blank tokens (every 37th beat)', bool(np.array_equal(nb, z['n_blank'][::37])), True)
if 'p1' in D and D['p1']:
    kk = {42: '0', 7: '1', 2026: '2'}
    for pe in (0, 1):
        v = {}
        for s in seeds:
            q = np.load(os.path.join(folder(f'x-pe{pe}-s{s}'), 'p1_raw.npz'))
            v.setdefault('X', []).append(mf1(q['label'], q['pred_own']))
            for c in 'FSMUD':
                r = np.load(os.path.join(folder(f'st-pe{pe}-{c}-s{s}'), 'p1_raw.npz'))
                if not np.array_equal(r['label'], q['label']):
                    raise SystemExit('labels differ')
                v.setdefault(c, []).append(mf1(r['label'], r['pred_own']))
                if c == 'S':
                    v.setdefault('Sm', []).append(mf1(r['label'], r[f'pred_{kk[s]}']))
        e = D['p1'][str(pe)]
        for c, w in v.items():
            for i in range(3):
                cmp(f'p1 pe{pe} {c} {seeds[i]}', w[i], e['values'][c][i])
        d = [x - y_ for x, y_ in zip(v['F'], v['X'])]
        cmp(f'p1 pe{pe} F-X mean', sum(d) / 3, e['F-X']['mean'])
        cmp(f'p1 pe{pe} F-X pass', sum(d) / 3 >= .5 and sum(1 for t in d if t > 0) >= 2, e['F-X']['ok'])
        for n in ('X-S', 'X-Sm', 'X-M', 'X-U', 'X-D', 'F-S', 'F-Sm', 'F-M', 'F-D'):
            p, q = n.split('-')
            t = [x - y_ for x, y_ in zip(v[p], v[q])]
            m = sum(t) / 3
            lab = 'better' if m >= .5 and sum(u > 0 for u in t) >= 2 else 'worse' if m <= -.5 and sum(u < 0 for u in t) >= 2 else 'no clear difference'
            cmp(f'p1 pe{pe} {n}', m, e[n]['mean'])
            cmp(f'p1 pe{pe} {n} verdict', lab, e[n]['verdict'])
print(f'{n_cmp} values and readings compared, {n_bad} differ, largest numeric difference {worst:.2e}')
raise SystemExit(bool(n_bad))
