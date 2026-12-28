"""MODI 2026-12-29 (qa39 / E41): numbers looked at AFTER the results. Not registered, no verdict; not evidence for a claim until confirmed elsewhere.

usage (classification folder): python3 -I -B scripts/explore_qa39.py --state <qa39 state> --state37 <qa37 state> --state38 <qa38 MIT state>

Prints for matched pairs at one and at four hippocampus steps: a t interval of the three paired differences (how much three seeds leave open), per-class F1,
cross-entropy (all beats, unweighted, and class V alone), accuracy and the mean F1 of the four classes other than F (113 beats) per seed; and at one step the
energy with the neurons' own updates added (energy.py, our convention for the population neuron; the main figure is synaptic operations only), and the share
of beats on which two models predict another class, next to the same share between two seeds of one model.
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
for k in ('state', 'state37', 'state38'):
    ap.add_argument('--' + k, required=True)
a = ap.parse_args()
S, ALL = (42, 7, 2026), ('F0', 'Fv', 'Fb', 'M0', 'Mv', 'Mb', 'D0', 'Db')


def rec(T, c, s):
    st, j = (a.state, f'{c}-s{s}') if T == 1 else (a.state38, f'p-s{s}') if c == 'Mv' else (a.state37, f"st-pe{int(c[1] == 'b')}-{c[0]}-s{s}")
    d = os.path.join(st, 'jobs', j)
    return json.load(open(os.path.join(d, json.load(open(os.path.join(d, 'DONE')))['attempt'], 'out', 'p1.json')))


R = {(T, c, s): rec(T, c, s) for T in (1, 4) for c in ALL for s in S if (T, c) != (4, 'Fv')}
cm = lambda *k: np.array(R[k]['base']['conf'], float)
f1c = lambda C: 200 * np.diag(C) / (C.sum(0) + C.sum(1))
ce = lambda *k: R[k]['orders']['own']['ce']
t3 = 4.302652729911275                                                  # 97.5 % point of t with 2 degrees of freedom
print('beats per class (N S V F Q):', cm(1, 'F0', 42).sum(1).astype(int).tolist())
for T in (1, 4):
    print(f'\nT = {T}')
    for x, y in (('F0', 'M0'), ('Fv', 'Mv'), ('Fb', 'Mb'), ('Fb', 'Db'), ('Mb', 'Db')):
        if (T, x, 42) not in R:
            continue
        d = np.array([f1c(cm(T, x, s)) - f1c(cm(T, y, s)) for s in S])
        m = d.mean(1)
        h = t3 * m.std(ddof=1) / 3 ** .5
        print(f'{x} - {y}: macro-F1 {m.round(3).tolist()} mean {m.mean():+.3f}, SD of the differences {m.std(ddof=1):.3f}, 95 % t interval [{m.mean() - h:+.2f}, {m.mean() + h:+.2f}]')
        for k, n in enumerate('NSVFQ'):
            print(f'    class {n}: {d[:, k].round(2).tolist()} mean {d[:, k].mean():+.2f}')
        print(f'    without class F: {d[:, [0, 1, 2, 4]].mean(1).round(3).tolist()} mean {d[:, [0, 1, 2, 4]].mean():+.3f}')
        q = np.array([ce(T, x, s) - ce(T, y, s) for s in S])
        print(f'    cross-entropy (lower is better): {q.round(4).tolist()} mean {q.mean():+.4f} ({100 * q.mean() / np.mean([ce(T, y, s) for s in S]):+.1f} %)')
        v = np.array([[R[T, m, s]['orders']['own']['ce_c'][2] for s in S] for m in (x, y)])
        print(f'    cross-entropy of class V alone: {(v[0] - v[1]).round(4).tolist()} ({100 * (v[0].mean() / v[1].mean() - 1):+.1f} %)')
        r = np.array([100 * (np.trace(cm(T, x, s)) - np.trace(cm(T, y, s))) / 15323 for s in S])
        print(f'    accuracy (%p): {r.round(3).tolist()} mean {r.mean():+.3f}')
print('\nT = 1, estimated energy (uJ, mean of 3 seeds): synaptic operations / neuron updates (our convention) / sum')
for c in ALL:
    e = [R[1, c, s]['energy'] for s in S]
    v = [np.mean([z['syn_energy_uJ'] for z in e]), np.mean([z['neuron']['neuron_model_direct_uJ'] for z in e]), np.mean([z['neuron']['total_direct_uJ'] for z in e])]
    print(f'    {c}: {v[0]:.3f} / {v[1]:.3f} / {v[2]:.3f}')
P = {}
for c in ALL:
    for s in S:
        d = os.path.join(a.state, 'jobs', f'{c}-s{s}')
        P[c, s] = np.load(os.path.join(d, json.load(open(os.path.join(d, 'DONE')))['attempt'], 'out', 'p1_raw.npz'))['pred_own']
dif = lambda p, q: 100 * float((p != q).mean())
print('\nT = 1, share of beats (%) with another predicted class: two models at the same seed (42 / 7 / 2026), and one model at two seeds (42-7 / 42-2026 / 7-2026)')
for x, y in (('F0', 'M0'), ('Fv', 'Mv'), ('Fb', 'Mb'), ('Fb', 'Db')):
    v = [dif(P[x, s], P[y, s]) for s in S]
    print(f'    {x} / {y}: {np.round(v, 2).tolist()} mean {np.mean(v):.2f}')
for c in ALL:
    v = [dif(P[c, s], P[c, t]) for s, t in ((42, 7), (42, 2026), (7, 2026))]
    print(f'    {c} / {c}: {np.round(v, 2).tolist()} mean {np.mean(v):.2f}')
