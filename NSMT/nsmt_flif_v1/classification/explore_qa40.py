"""MODI 2026-12-29 (qa40 / E42): exploratory reading of the finished runs (not registered, no verdict; written while the runs were training).

usage (from classification/): <env python> -I -B explore_qa40.py --state <state> --manifest <json>      (CPU; reads text records and weights, no data)

  A  firing by layer: new runs, stored NSMT (F), full-rank projection (MIT-BIH, 3 seeds), Spikformer(DE)
  B  estimated energy against F, split into the projection (2 D r multiplications per row), the three extra BatchNorm copies and the rest
  C  the learned projection W_up W_down: how many directions it uses (participation ratio of the squared singular values; directions for 90 % of the
     squared norm) and how close it is to a multiple of the identity (|tr W| / (||W||_F sqrt(D)); 1 = c I, about 0 = unrelated); the full-rank W beside it
  D  training length and position of the best validation; spread between seeds; validation-L1 change against test-MSE change over the 48 pairs
  E  MIT-BIH: F1 by class, paired differences
"""
import argparse
import csv
import json
import math
import os

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument('--state', required=True)
ap.add_argument('--manifest', required=True)
a = ap.parse_args()
man = json.load(open(a.manifest))
R, S3, S5 = (16, 32, 64), (42, 7, 2026), (42, 7, 2026, 123, 1024)
DS, PL = ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2'), (96, 192, 336, 720)
D = dict(MIT=384, ETTh1=32, ETTh2=64, ETTm1=64, ETTm2=64)
mean = lambda v: float(np.mean(list(v)))


def row(p):
    l = [x for x in open(p) if x.startswith('RESULT ')]
    assert len(l) == 1, p
    return dict(t.split('=', 1) for t in l[0].split()[1:] if '=' in t)


new = {}
for j in man['jobs']:
    p = os.path.join(a.state, 'jobs', j['id'])
    if not os.path.exists(os.path.join(p, 'DONE')):
        raise SystemExit(f"{j['id']} is not DONE")
    new[j['dataset'], j['pred_len'], f"r{j['rank']}", j['seed']] = row(os.path.join(p, json.load(open(os.path.join(p, 'DONE')))['attempt'], 'res', 'raw.txt'))
old = {}
for k, v in man['stored'].items():
    n, d, h, s = k.split('|')
    old[d, None if h == 'None' else int(h), n, int(s)] = v['row']
ALL = {**new, **old}
MOD = (('embedding', 'encoding.emb_lif.neuron'), ('Q', 'data_block.0.ssa.q_lif.neuron'), ('K', 'data_block.0.ssa.k_lif.neuron'), ('V', 'data_block.0.ssa.v_lif.neuron'),
       ('attention', 'data_block.0.ssa.attn_lif.neuron'), ('proj', 'data_block.0.ssa.proj_linear.lif.neuron'), ('mlp1', 'data_block.0.mlp.fc1.lif.neuron'),
       ('mlp2', 'data_block.0.mlp.fc2.lif.neuron'), ('neo in', 'encoding_neo.emb_lif.neuron'), ('neo 1', 'time_block.Mem.0.lif.neuron'), ('neo 2', 'time_block.Mem.1.lif.neuron'))
fire = {}
for k, r in ALL.items():
    with open(os.path.join(r['dir'], 'log', 'neuron_energy.csv')) as f:
        fire[k] = {x['module']: 100 * float(x['rho']) for x in csv.DictReader(f)}


def syn(r):
    return float(r['syn_energy_uJ']) if 'mse' in r else float(r['total_fft_uJ']) - float(r['neuron_model_fft_uJ'])


print('A. firing rate (%), mean over seeds (ETT: and horizons)')
print('data   condition   n  ' + ' '.join(f'{n:>9s}' for n, _ in MOD))
for d in ('MIT',) + DS:
    for c in ('F', 'r16', 'r32', 'r64', 'mem', 'D'):
        ks = [k for k in fire if k[0] == d and k[2] == c]
        if ks:
            print(f'{d:6s} {c:9s} {len(ks):3d}  ' + ' '.join(f"{mean(fire[k][m] for k in ks):9.2f}" if all(m in fire[k] for k in ks) else f"{'-':>9s}" for _, m in MOD))
print('attention-output firing, new minus F, pairs lower:', {f'{d} {c}': f"{sum(fire[k][MOD[4][1]] < fire[k[0], k[1], 'F', k[3]][MOD[4][1]] for k in new if k[0] == d and k[2] == c)}/{sum(1 for k in new if k[0] == d and k[2] == c)}" for d in ('MIT',) + DS for c in ('r16', 'r32', 'r64')})

print('\nB. estimated synaptic energy, new minus F (uJ), mean over runs: projection, three extra BatchNorm copies, rest (spike-driven operations)')
for d in ('MIT',) + DS:
    for c in ('r16', 'r32', 'r64'):
        ks = [k for k in new if k[0] == d and k[2] == c]
        n, r = 11 if d == 'MIT' else 168, int(c[1:])
        dif = mean(syn(new[k]) - syn(old[k[0], k[1], 'F', k[3]]) for k in ks)
        pj, bn = 4.6 * n * 2 * D[d] * r / 1e6, 4.6 * n * 6 * D[d] / 1e6
        print(f'{d:6s} {c:4s} {dif:+7.3f} = {pj:.3f} + {bn:.3f} + {dif - pj - bn:+.3f}   ratio {mean(syn(new[k]) / syn(old[k[0], k[1], "F", k[3]]) for k in ks):.3f}')


def weight(k):
    r = ALL[k]
    s = torch.load(os.path.join(r['dir'], 'model_state', 'best+model.pt' if k[0] == 'MIT' else 'checkpoint.pth'), map_location='cpu')
    s = {n.replace('inner.', ''): v for n, v in s.items()}
    q = 'data_block.0.ssa.q_linear.'
    W = s[q + 'weight'] if q + 'weight' in s else s[q + 'up.weight'].double() @ s[q + 'down.weight'].double()
    return W.double().numpy()


def dirs(W):
    e = np.linalg.svd(W, compute_uv=False) ** 2
    c = np.cumsum(e) / e.sum()
    return e.sum() ** 2 / (e ** 2).sum(), int(np.searchsorted(c, .9) + 1), abs(np.trace(W)) / (np.linalg.norm(W) * math.sqrt(len(W)))


print('\nC. the learned projection: participation ratio, directions for 90 % of the squared norm, closeness to a multiple of the identity (mean [min, max])')
rng = np.random.default_rng(0)
for d in ('MIT',) + DS:
    for c in ('r16', 'r32', 'r64', 'mem'):
        ks = sorted((k for k in ALL if k[0] == d and k[2] == c), key=str)
        if not ks:
            continue
        v = np.array([dirs(weight(k)) for k in ks])
        r = D[d] if c == 'mem' else int(c[1:])
        z = np.array([dirs(rng.normal(size=(D[d], r)) @ rng.normal(size=(r, D[d])) if c != 'mem' else rng.normal(size=(r, r))) for _ in range(20)])
        print(f'{d:6s} {c:4s} n {len(ks):2d}  ' + '  '.join(f'{v[:, i].mean():6.2f} [{v[:, i].min():.2f}, {v[:, i].max():.2f}]' for i in range(3)) + f'   random weights of the same shape {z[:, 0].mean():.1f}, {z[:, 1].mean():.1f}, {z[:, 2].mean():.2f}')

print('\nD. ETT: epochs run, epoch of the best validation (mean over 12 runs); spread between seeds (SD of MSE, % of the cell mean, mean over cells)')
for c in ('F', 'r16', 'r32', 'r64'):
    out = []
    for d in DS:
        q = [ALL[d, h, c, s]['best_epoch_val_epochs'].split(':') for h in PL for s in S3]
        out.append(f"{d} {mean(int(x[2]) for x in q):.1f} / {mean(int(x[0]) for x in q):.1f}")
    sd = mean(100 * np.std([float(ALL[d, h, c, s]['mse']) for s in S3], ddof=1) / mean(float(ALL[d, h, c, s]['mse']) for s in S3) for d in DS for h in PL)
    print(f'{c:4s} ' + '  '.join(out) + f'   SD {sd:.2f} %')
rel = lambda k, m: 100 * (float(new[k][m]) / float(old[k[0], k[1], 'F', k[3]][m]) - 1)
for c in ('r16', 'r32', 'r64'):
    ks = [k for k in new if k[0] != 'MIT' and k[2] == c]
    x, y, z = (np.array([rel(k, m) for k in ks]) for m in ('val_loss_best', 'mse', 'last_mse'))
    print(f'{c}: change of validation L1 {x.mean():+.3f} %, of test MSE {y.mean():+.3f} % (last epoch {z.mean():+.3f} %); correlation of the two over 48 pairs {np.corrcoef(x, y)[0, 1]:+.2f}; same sign {int((x * y > 0).sum())}/48')
    big = sorted(ks, key=lambda k: -abs(rel(k, 'mse')))[:5]
    print('     largest changes:', ', '.join(f"{k[0]}-{k[1]} s{k[3]} {rel(k, 'mse'):+.2f} %" for k in big), f'| median {np.median(y):+.3f} %')
a_, b_ = [], []
for h in PL:
    for d in DS:
        b_.append(mean(rel((d, h, c, s), 'mse') for c in ('r16', 'r32', 'r64') for s in S3))
print('mean change over the three ranks by cell:', {f'{d}-{h}': round(b_[i * 4 + j], 2) for i, h in enumerate(PL) for j, d in enumerate(DS)})
# the seed offset of F: a rank run is compared with one stored F run; how much of a pair difference is common to the three ranks
q = np.array([[rel((d, h, c, s), 'mse') for c in ('r16', 'r32', 'r64')] for d in DS for h in PL for s in S3])
print('correlation of the pair changes between ranks (shared F run):', {f'r{R[i]}-r{R[j]}': round(float(np.corrcoef(q[:, i], q[:, j])[0, 1]), 2) for i in range(3) for j in range(i + 1, 3)})
q = np.array([[100 * float(new['MIT', None, c, s]['f1']) - 100 * float(old['MIT', None, 'F', s]['f1']) for c in ('r16', 'r32', 'r64')] for s in S5])
print('MIT-BIH pair differences by seed (rows 42, 7, 2026, 123, 1024; columns r16, r32, r64):', np.round(q, 3).tolist())

print('\nE. MIT-BIH F1 by class (%), new minus F, mean over 5 seeds and seeds higher')
for c in ('r16', 'r32', 'r64'):
    out = []
    for i, n in enumerate('NSVFQ'):
        q = [100 * (float(new['MIT', None, c, s][f'f1_{i}']) - float(old['MIT', None, 'F', s][f'f1_{i}'])) for s in S5]
        out.append(f'{n} {mean(q):+.2f} ({sum(x > 0 for x in q)}/5)')
    print(c, ', '.join(out))
