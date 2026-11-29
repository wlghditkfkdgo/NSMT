"""MODI 2026-11-30 (user question 11-30 "설정에 대한 충분한 과학/수학적 이유를 SNN 특성에 맞추어 설명할 수 있으면 괜찮아"): no training.
Token count N vs test error, syops energy and the Neocortex spike rates of the tuned pop LIF (나) (rd_pop_lif_memd) at input 96, read
from stored runs: the 15 new grid points of flif-v1-ett-pgrid, P32 S16 of flif-v1-ett-memdtune (the tuned model), P8 S4 of
flif-v1-ett-rd. 12 runs per point (ETTh2 / ETTm2 x H96 / H720 x seeds 42 / 7 / 2026). Fail closed: 17 points x 12 runs, every
neuron_energy.csv present, values finite.
  - spike rate = output spikes / output elements of the neuron module (energy.FiringRateRecorder), mean of the 12 runs
  - Neocortex modules: encoding_neo.emb_lif (input neuron), time_block.Mem.{0,1}.lif (layers; Mem.1 exists on ETTm2 only)
  - LIF charge: a member with time constant tau, from rest, under a constant current I: v_n = I (1 - (1 - 1/tau)^n)
    (the Euler update v <- v + (I - v) / tau of neurons.py); also the weight of the first token at the last step (1 - 1/tau)^(N - 1)
usage (forecasting folder): python neo_rate_by_tokens.py [--out results/flif-v1-ett-pgrid-neorate.md]
"""
import argparse
import csv
import math
import os
import statistics as st
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DSS, PLS, SEEDS = ('ETTh2', 'ETTm2'), ('96', '720'), ('42', '7', '2026')
NEO = ('encoding_neo.emb_lif.neuron', 'time_block.Mem.0.lif.neuron', 'time_block.Mem.1.lif.neuron')
HIP = 'encoding.emb_lif.neuron'
TAUS = (4., 8., 16., 32.)


def kv(l):
    return dict(t.split('=', 1) for t in l.split()[1:] if '=' in t)


def load():
    R = os.path.join(HERE, 'results')
    rows = []
    for l in open(os.path.join(R, 'flif-v1-ett-pgrid', 'raw.txt')):
        if l.startswith('RESULT') and ' cond=rd_pop_lif_memd ' in l:
            rows.append(kv(l))
    for l in open(os.path.join(R, 'flif-v1-ett-memdtune', 'raw.txt')):
        if l.startswith('RESULT') and ' cond=rd_pop_lif_memd ' in l and ' patch=32 ' in l and ' emb=' not in l and ' tl=' not in l \
                and ' lr=' not in l:
            rows.append(kv(l))
    for l in open(os.path.join(R, 'flif-v1-ett-rd', 'raw.txt')):
        if l.startswith('RESULT') and ' cond=rd_pop_lif_memd ' in l and ' patch=' not in l:
            d = kv(l); d['patch'] = '8'; rows.append(d)
    g = {}
    for r in rows:
        P = int(r['patch']); S = int(r.get('stride', P // 2))
        g.setdefault((P, S), []).append(r)
    return g


def rates(d):
    p = os.path.join(d, 'log', 'neuron_energy.csv')
    if not os.path.isfile(p):
        sys.exit(f'STOP: missing {p}')
    return {x['module']: float(x['rho']) for x in csv.DictReader(open(p))}


def spear(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default=os.path.join(HERE, 'results', 'flif-v1-ett-pgrid-neorate.md'))
    a = ap.parse_args(argv)
    g = load()
    if len(g) != 17:
        sys.exit(f'STOP: {len(g)} points, expected 17')
    out = []
    for (P, S), v in g.items():
        keys = sorted((r['ds'], r['pl'], r['seed']) for r in v)
        if keys != sorted((d, p, s) for d in DSS for p in PLS for s in SEEDS):
            sys.exit(f'STOP: P{P} S{S} has runs {keys}')
        N = (96 - P) // S + 2
        cell = lambda k: st.mean(st.mean(float(r[k]) for r in v if r['ds'] == d and r['pl'] == p) for d in DSS for p in PLS)
        R = [rates(r['dir']) for r in v]
        m = lambda name, ds=None: st.mean(x[name] for x, r in zip(R, v) if (ds is None or r['ds'] == ds))
        o = dict(P=P, S=S, N=N, mse=cell('mse'), mae=cell('mae'), E=cell('syn_energy_uJ'),
                 emb=m(NEO[0]), mem0=m(NEO[1]), mem1=m(NEO[2], 'ETTm2'), hip=m(HIP))
        o['rng'] = {k: (min(x[n] for x in R if n in x), max(x[n] for x in R if n in x)) for k, n in (('emb', NEO[0]), ('mem0', NEO[1]), ('mem1', NEO[2]))}
        if not all(math.isfinite(o[k]) for k in ('mse', 'mae', 'E', 'emb', 'mem0', 'mem1', 'hip')):
            sys.exit(f'STOP: non-finite value at P{P} S{S}')
        out.append(o)
    out.sort(key=lambda o: (o['N'], o['P']))
    N = np.array([o['N'] for o in out], float); E = np.array([o['E'] for o in out])
    b, c = np.polyfit(N, E, 1); r_e = float(np.corrcoef(N, E)[0, 1])
    sp = {k: spear(N, [o[k] for o in out]) for k in ('mse', 'mae', 'emb', 'mem0', 'mem1', 'hip')}
    L = ['# Token count vs test error, energy and Neocortex spike rate (tuned pop LIF (나), input 96, stored runs, no training)', '',
         'Script: neo_rate_by_tokens.py (docstring). 17 (patch P, stride S) points x 12 runs; test values = mean of 3 seeds per cell, '
         'then the 4 cells. Spike rate = output spikes / output elements, mean of the 12 runs (Mem.1: ETTm2 only, 6 runs).', '',
         '| P | S | tokens N | test MSE | test MAE | energy µJ | Neocortex input rate % | Neocortex layer 0 rate % | layer 1 rate % (ETTm2) | hippocampus input rate % |',
         '|---|---|---|---|---|---|---|---|---|---|']
    for o in out:
        L.append(f"| {o['P']} | {o['S']} | {o['N']} | {o['mse']:.4f} | {o['mae']:.4f} | {o['E']:.2f} | {100 * o['emb']:.3f} | {100 * o['mem0']:.3f} | "
                 f"{100 * o['mem1']:.3f} | {100 * o['hip']:.2f} |")
    L += ['', f'- energy fit over the 17 points: E = {c:.2f} + {b:.3f} N µJ (Pearson r = {r_e:.4f})',
          '- Spearman rank correlation with N: ' + ', '.join(f'{k} {v:+.2f}' for k, v in sp.items()), '']
    for P, S in ((32, 16), (8, 4)):
        o = next(x for x in out if (x['P'], x['S']) == (P, S))
        L.append(f"- P{P} S{S} (N = {o['N']}) per-run range %: " + ', '.join(f"{k} {100 * lo:.3f} .. {100 * hi:.3f}" for k, (lo, hi) in o['rng'].items()))
    L += ['', '## LIF charge of the Neocortex members (tau 4 / 8 / 16 / 32, arithmetic)', '',
          '| steps n | ' + ' | '.join(f'charge tau {t:g} %' for t in TAUS) + ' | ' + ' | '.join(f'first-token weight tau {t:g}' for t in TAUS) + ' |',
          '|---' * (1 + 2 * len(TAUS)) + '|']
    for n in (3, 4, 6, 10, 24, 46):
        L.append(f'| {n} | ' + ' | '.join(f'{100 * (1 - (1 - 1 / t) ** n):.1f}' for t in TAUS) + ' | '
                 + ' | '.join(f'{(1 - 1 / t) ** (n - 1):.3f}' for t in TAUS) + ' |')
    L += ['', '- constant current needed to reach the threshold within n steps (member alone, threshold 1): 1 / (1 - (1 - 1/tau)^n); '
          'n = 6: ' + ', '.join(f'tau {t:g} {1 / (1 - (1 - 1 / t) ** 6):.2f}' for t in TAUS)
          + '; n = 24: ' + ', '.join(f'tau {t:g} {1 / (1 - (1 - 1 / t) ** 24):.2f}' for t in TAUS), '']
    txt = '\n'.join(L) + '\n'
    open(a.out, 'w').write(txt)
    print(txt)


if __name__ == '__main__':
    main()
