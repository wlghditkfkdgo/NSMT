"""MODI 2026-12-30 (qa40 / E42): exploratory numbers written after the judge's output was seen (not registered, no verdict).

usage (from classification/): <env python> -I -B explore_post_qa40.py --state <state> --manifest <json> --pairs <pairs_qa40.csv> --decision <decision_qa40.json>
  (CPU; text records only)

  A  size of a mean difference that 5 seeds could show (MIT-BIH); intervals of the differences from Spikformer(DE)
  B  ETT: every measure that was reported without a verdict (best and last weights, MSE and MAE, validation L1): t interval over the 16 cells, over the four
     dataset means, over the three seed means; by dataset; without one dataset; energy ratio by cell
  C  ETT: last-epoch against best-validation weights of the same run; training length; horizons 96 and 720 against Spikformer(DE)
  D  mean over the three ranks (no rank chosen); correlation of the pair differences between ranks (they share the NSMT runs)
  E  the two attention products that the syops estimate leaves out: accumulations = 4 steps x rows x N^2 x D x firing rate (a real query has no zeros), 0.9 pJ
"""
import argparse
import csv
import itertools
import json
import os

import numpy as np
from scipy import stats

ap = argparse.ArgumentParser()
for k in ('state', 'manifest', 'pairs', 'decision'):
    ap.add_argument('--' + k, required=True)
a = ap.parse_args()
man, dec, P = json.load(open(a.manifest)), json.load(open(a.decision)), list(csv.DictReader(open(a.pairs)))
DS, PL, S3, S5 = ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2'), (96, 192, 336, 720), (42, 7, 2026), (42, 7, 2026, 123, 1024)
R, W = ('r16', 'r32', 'r64'), dict(MIT=384, ETTh1=32, ETTh2=64, ETTm1=64, ETTm2=64)


def tl(d):
    d = np.asarray(d, float)
    n, m, se = len(d), d.mean(), d.std(ddof=1) / len(d) ** .5
    q = stats.t.ppf(.975, n - 1) * se
    f = np.array(list(itertools.product((1., -1.), repeat=n)))
    return f'{m:+.3f} [{m - q:+.3f}, {m + q:+.3f}] p {2 * stats.t.sf(abs(m) / se, n - 1):.4f} flip {np.mean(np.abs(f @ d) >= abs(d.sum()) - 1e-12):.4f}'


def row(p):
    l = [x for x in open(p) if x.startswith('RESULT ')]
    assert len(l) == 1, p
    return dict(t.split('=', 1) for t in l[0].split()[1:] if '=' in t)


A = {}
for j in man['jobs']:
    p = os.path.join(a.state, 'jobs', j['id'])
    A[j['dataset'], j['pred_len'], f"r{j['rank']}", j['seed']] = row(os.path.join(p, json.load(open(os.path.join(p, 'DONE')))['attempt'], 'res', 'raw.txt'))
for k, v in man['stored'].items():
    n, d, h, s = k.split('|')
    A[d, None if h == 'None' else int(h), n, int(s)] = v['row']
rel = lambda d, h, c, s, m, ref='F': 100 * (float(A[d, h, c, s][m]) / float(A[d, h, ref, s][m]) - 1)

print('A. MIT-BIH: SD of the 5 seed differences, mean that a two-sided paired t test at 0.05 (0.05 / 3) would call different')
for c in R:
    k = dec['mit'][c]
    print(f"{c} SD {k['sd']:.3f}  {stats.t.ppf(.975, 4) * k['sd'] / 5 ** .5:.3f} ({stats.t.ppf(1 - .05 / 6, 4) * k['sd'] / 5 ** .5:.3f}) %p")
print('minus Spikformer(DE), no position bias (%p):')
for n, v in [('F', dec['mit']['F'])] + [(c, dec['mit'][c]['values']) for c in R]:
    print(' ', n, tl([x - y for x, y in zip(v, dec['mit']['D'])]))

print('\nB. ETT, relative change from NSMT (%), not corrected for the number of comparisons')
for m in ('mse', 'mae', 'last_mse', 'last_mae', 'val_loss_best'):
    for c in R:
        z = np.array([[[rel(d, h, c, s, m) for s in S3] for h in PL] for d in DS])
        cell = z.mean(2).ravel()
        print(f'{m:13s} {c}: 16 cells {tl(cell)} | pairs lower {int((z < 0).sum())}/48, cells lower {int((cell < 0).sum())}/16 | 4 dataset means {tl(z.mean((1, 2)))} | 3 seed means {tl(z.mean((0, 1)))}')
print('by dataset: mean over 12 pairs (pairs lower)')
for d in DS:
    for c in R:
        o = []
        for m in ('mse', 'mae', 'last_mse', 'last_mae', 'val_loss_best'):
            v = [rel(d, h, c, s, m) for h in PL for s in S3]
            o.append(f'{m} {np.mean(v):+.3f} ({sum(x < 0 for x in v)}/12)')
        print(f'{d} {c}: ' + ', '.join(o))
print('best-weight MSE without one dataset (12 cells):')
for c in R:
    print(c, '; '.join(f'without {o} ' + tl([np.mean([rel(d, h, c, s, 'mse') for s in S3]) for d in DS if d != o for h in PL]) for o in DS))
print('ETTh1 alone, 4 cells:', '; '.join(f'{c} ' + tl([np.mean([rel('ETTh1', h, c, s, 'mse') for s in S3]) for h in PL]) for c in R))
for c in R:
    e = {k: v['energy_ratio'] for k, v in dec['ett'][c]['cells'].items()}
    print(f'energy ratio by cell {c}: {min(e.values()):.3f} to {max(e.values()):.3f}; above 1.5: {[f"{k} {v:.3f}" for k, v in e.items() if v > 1.5]}')
print('mean over the 16 cells (3 seeds each):')
for m in ('mse', 'mae', 'last_mse', 'last_mae'):
    print(f'  {m}', {c: round(float(np.mean([float(A[d, h, c, s][m]) for d in DS for h in PL for s in S3])), 5) for c in ('F',) + R})

print('\nC. ETT: test error of the last-epoch weights against the best-validation weights of the same run (%); epoch of the best validation / epochs run')
for c in ('F',) + R + ('D',):
    ks = [k for k in A if k[0] != 'MIT' and k[2] == c]
    e = [A[k]['best_epoch_val_epochs'].split(':') for k in ks]
    print(f"{c:4s} n {len(ks)} (D: horizons 96, 720)  MSE {np.mean([100 * (float(A[k]['last_mse']) / float(A[k]['mse']) - 1) for k in ks]):+.2f}  "
          f"MAE {np.mean([100 * (float(A[k]['last_mae']) / float(A[k]['mae']) - 1) for k in ks]):+.2f}  epochs {np.mean([int(x[0]) for x in e]):.1f} / {np.mean([int(x[2]) for x in e]):.1f}")
print('against Spikformer(DE), horizons 96 and 720, 8 cells, 24 pairs (%):')
for m in ('mse', 'mae', 'last_mse', 'last_mae'):
    for c in ('F',) + R:
        z = np.array([[rel(d, h, c, s, m, 'D') for s in S3] for d in DS for h in (96, 720)])
        print(f'  {m:9s} {c:4s} {tl(z.mean(1))} pairs lower {int((z < 0).sum())}/24')

print('\nD. mean over the three ranks')
print('MIT-BIH macro-F1 (%p), 5 seeds', tl([np.mean([100 * (float(A['MIT', None, c, s]['f1']) - float(A['MIT', None, 'F', s]['f1'])) for c in R]) for s in S5]))
for m in ('mse', 'mae', 'last_mse', 'last_mae'):
    z = np.array([[[rel(d, h, c, s, m) for c in R] for s in S3] for d in DS for h in PL])
    k = np.corrcoef(z.reshape(48, 3).T)
    print(f'ETT {m} (%), 16 cells {tl(z.mean((1, 2)))}; correlation of the 48 pair changes r16-r32 {k[0, 1]:.2f}, r16-r64 {k[0, 2]:.2f}, r32-r64 {k[1, 2]:.2f}')

print('\nE. attention products left out of the estimate (uJ per window): Q K^T, (Q K^T) V; energy ratio to NSMT without and with them')


def rates(r):
    with open(os.path.join(r['dir'], 'log', 'neuron_energy.csv')) as f:
        return {x['module']: float(x['rho']) for x in csv.DictReader(f)}


syn = lambda r: float(r['syn_energy_uJ']) if 'mse' in r else float(r['total_fft_uJ']) - float(r['neuron_model_fft_uJ'])


def products(k):
    n, rows = (11, 1) if k[0] == 'MIT' else (24, 7)
    r = rates(A[k])
    b, q, key, val = 4 * rows * n * n * W[k[0]] * .9e-6, *(f'data_block.0.ssa.{c}_lif.neuron' for c in 'qkv')
    return b * r[key] * (1. if k[2] == 'F' else r[q]), b * r[val]


worst = 0.
for d in ('MIT',) + DS:
    for c in ('F',) + R + ('mem', 'D'):
        ks = [k for k in A if k[0] == d and k[2] == c]
        if ks:
            x, e = np.array([products(k) for k in ks]), np.array([syn(A[k]) for k in ks])
            f = [(k[0], k[1], 'F', k[3]) for k in ks]
            ef, xf = np.array([syn(A[k]) for k in f]), np.array([sum(products(k)) for k in f])
            u, v = np.mean(e / ef), np.mean((e + x.sum(1)) / (ef + xf))
            worst = max(worst, abs(u - v) if c in R else 0.)
            print(f'{d:6s} {c:4s} {x[:, 0].mean():.4f} {x[:, 1].mean():.4f}  ratio {u:.4f} / {v:.4f}')
print(f'largest change of a ratio of a rank condition: {worst:.4f}')
