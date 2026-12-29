"""MODI 2026-12-29 (qa38 / E40 part 2): the records of the 36 anomaly-detection runs against each other. Written after the registration and before the
last runs finished; shares no code with the completion check, the judge or the recomputation. Reads records and weights only, no dataset file.

per run
  a  the epoch lines of the training console = val_history.json = best_log_0.csv (six decimals), running best and its epoch
  b  learning rate of every epoch = own replay of ReduceLROnPlateau (factor 0.1, patience 2, cooldown 1, relative threshold 1e-4)
  c  the selected validation MSE from the per-row scores: sum(windows x score) / sum(windows). Step 1: relative difference < 1e-5. SMD (step 100, one more
     window at the end when scoring): the rows of the last two windows overlap, so the value must lie between the two bounds
  d  counts (tp, fp, fn, tn) without and with point adjustment from scores.npz and the validation threshold
  e  eval.json = final+result.csv = RESULT row in every shared field (six decimals)
  f  synaptic energy = 0.9 pJ x AC + 4.6 pJ x MAC
  g  order in time: weights saved, selection, threshold, scores and result; data files opened before the threshold = the training file
  h  number of trainable values in the weight file = the manifest
all runs
  i  every job once in events.log: one launch, one DONE, no other attempt
  j  the options of F and R of one dataset and seed differ in the reset switch only; F and D in the Neocortex / attention switches only
  k  36 different weight files; F and R have the same tensor names and shapes; the window order (random state) is equal in the three models

usage (classification folder): <env python> -I -B scripts/check_history_qa38_ad.py --state <state> --manifest <json> [--partial 1]
"""
import argparse
import csv
import datetime as dt
import hashlib
import itertools
import json
import os
import re

import numpy as np
import torch

LINE = re.compile(r'(?m)^epoch (\d+) \(lr=(\S+)\) train (\S+) val MSE (\S+) \(best (\S+) @ (\d+)\) \d+s$')
PATHS = {'save_result_path', 'save_log_path', 'save_model_state_path', 'date', 'log_dir', 'best_epoch', 'best_val_loss', 'epochs_run', 'cond'}
DUAL = {'neo_neuron', 'neo_readout', 'neo_res', 'neo_grad', 'neo_where', 'pop_soma_init', 'hippo_xattn', 'hippo_xattn_mode', 'hippo_ssa'}   # NSMT against Spikformer(DE)


def options(run):
    """key -> value of logargs.txt (key, dashes, value)."""
    out = {}
    for l in open(os.path.join(run, 'logargs.txt')):
        m = re.match(r'^([A-Za-z_]\w*?)-+(.*)$', l.rstrip('\n'))
        if m:
            out[m[1]] = m[2]
    return out


def plateau(lr, losses):
    """learning rate after each epoch."""
    best, bad, cool, out = float('inf'), 0, 0, []
    for v in losses:
        if v < best * (1 - 1e-4):
            best, bad = v, 0
        else:
            bad += 1
        if cool > 0:
            cool, bad = cool - 1, 0
        if bad > 2:
            if lr - lr * .1 > 1e-8:
                lr *= .1
            cool, bad = 1, 0
        out.append(lr)
    return out


def spread(y, p):
    """point adjustment row by row: forward and backward pass inside a labelled run."""
    q = p.copy()
    for order in (range(1, len(y)), range(len(y) - 2, -1, -1)):
        d = 1 if order[0] == 1 else -1
        for i in order:
            if y[i] and y[i - d] and q[i - d]:
                q[i] = True
    return q


def one(j, att):
    run = open(os.path.join(att, 'run_dir.txt')).read().strip()
    log = os.path.join(run, 'log')
    J = lambda f: json.load(open(os.path.join(log, f)))
    h, sel, thr, ev = J('val_history.json'), J('selection.json'), J('threshold.json'), J('eval.json')
    z = np.load(os.path.join(log, 'scores.npz'))
    bad = []
    ok = lambda n, c: None if c else bad.append(n)
    # a
    base, k = os.path.split(att)                                       # an attempt that only repeated the test has no training console of its own
    con = [q for q in (os.path.join(base, f'a{i}', 'res', 'train.stdout') for i in range(int(k[1:]), 0, -1)) if os.path.exists(q)][0]
    con = LINE.findall(open(con, errors='replace').read())
    rows = list(csv.DictReader(open(os.path.join(log, 'best_log_0.csv'))))
    ok('a length', len(con) == len(h) == len(rows) == sel['epochs_run'])
    best, at = float('inf'), -1
    for i, (c, x, r) in enumerate(zip(con, h, rows)):
        if x['val_loss'] < best:
            best, at = x['val_loss'], i
        want = (str(i), f"{x['lr']:.3e}", f"{x['train_loss']:.6f}", f"{x['val_loss']:.6f}", f'{best:.6f}', str(at))
        ok(f'a epoch {i}', c == want and (r['epoch'], r['train_loss'], r['val_loss']) == (want[0], want[2], want[3]))
    ok('a best', (best, at) == (sel['best_val_mse'], sel['best_epoch']))
    # b
    lr = plateau(float(j['opts']['lr']), [x['val_loss'] for x in h])
    ok('b lr', all(abs(u - x['lr']) <= 1e-9 * u for u, x in zip(lr, h)))
    # c
    s, c = z['val_score'], z['val_count']
    if j['step'] == 1:
        m = float((s * c).sum() / c.sum())
        ok('c validation MSE', abs(m / best - 1) < 1e-5)
    else:
        n, k = len(s), (len(s) - 100) // j['step']                     # k = number of the last regular window
        two = c == 2                                                   # rows of the last regular window that the window at the end covers again
        only = np.arange(n) >= k * j['step'] + 100                     # rows of the window at the end only: not part of the validation MSE
        ok('c counts', set(np.unique(c)) <= {1, 2} and not np.any(two & only) and two.sum() + only.sum() in (0, 100))
        low, N = float(s[~two & ~only].sum()), (k + 1) * 100
        ok('c validation MSE', low / N * (1 - 1e-5) <= best <= (low + 2 * float(s[two].sum())) / N * (1 + 1e-5))
    # d
    y, p = z['label'].astype(bool), z['test_score'] > thr['thr_val']
    for tag, q in (('raw', p), ('pa', spread(y, p))):
        got = (int((q & y).sum()), int((q & ~y).sum()), int((~q & y).sum()), int((~q & ~y).sum()))
        ok(f'd {tag}', got == tuple(ev[f'{tag}_{k}'] for k in ('tp', 'fp', 'fn', 'tn')))
    # e
    c = next(csv.DictReader(open(os.path.join(log, 'final+result.csv'))))
    r = dict(t.split('=', 1) for t in [l for l in open(os.path.join(att, 'res', 'raw.txt')) if l.startswith('RESULT ')][-1].split()[1:] if '=' in t)
    keys = [k for k in c if k in ev]
    f = lambda v: f'{v:.6f}' if isinstance(v, float) else str(v)
    ok('e fields', len(keys) >= 45 and all(f(ev[k]) == c[k] for k in keys))
    ok('e RESULT', all(r[k] == c[k] for k in c if k in r and k != 'seconds') and sum(k in r for k in c) >= 45)
    # f
    ok('f energy', abs(.9 * ev['AC_op_M'] + 4.6 * ev['MAC_op_M'] - ev['syn_energy_uJ']) < 1e-6 * ev['syn_energy_uJ'])
    # g
    T = lambda v: dt.datetime.strptime(v, '%Y-%m-%dT%H:%M:%S%z').timestamp()
    w = os.path.join(run, 'model_state', 'best+model.pt')
    t = [os.path.getmtime(w), T(sel['finished']) + 1, T(thr['time']) + 1, os.path.getmtime(os.path.join(log, 'scores.npz')) + 1, T(ev['finished']) + 2]
    ok('g order', t == sorted(t))
    ok('g files', all([os.path.basename(q) for q in x['files_opened']] == [j['train_file']] for x in (sel, thr)))
    # h
    sd = torch.load(w, map_location='cpu')
    names = {k: tuple(v.shape) for k, v in sd.items()}
    buf = ('running_mean', 'running_var', 'num_batches_tracked')
    trainable = sum(v.numel() for k, v in sd.items() if v.is_floating_point() and not k.endswith(buf))
    sha = hashlib.sha256(open(w, 'rb').read()).hexdigest()
    ok('h weights', sha == sel['weights_sha'] == ev['weights_sha'])
    return bad, dict(run=run, names=names, trainable=trainable, sha=sha, rng=[x['rng'] for x in h], opt=options(run), params=sel['params'], want=j['params'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--state', required=True); ap.add_argument('--manifest', required=True); ap.add_argument('--partial', type=int, default=0)
    a = ap.parse_args()
    jobs = json.load(open(a.manifest))['jobs']
    D, nbad = {}, 0
    for j in jobs:
        base = os.path.join(a.state, 'jobs', j['id'])
        if j['kind'] != 'ad' or (a.partial and not os.path.exists(os.path.join(base, 'DONE'))):
            continue
        bad, d = one(j, os.path.join(base, json.load(open(os.path.join(base, 'DONE')))['attempt']))
        extra = d['trainable'] - d['want']                             # values in the file that are not trained (fixed time constants) are the same in F and R
        if d['params'] != d['want'] or extra < 0:
            bad.append(f"h number of values {d['trainable']} / {d['params']} / {d['want']}")
        D[j['ds'], j['model'], j['seed']] = d
        nbad += bool(bad)
        print(f"{j['id']}: {'ok' if not bad else 'DIFFERENT ' + '; '.join(bad[:6])}")
    # i
    ev = [l.split() for l in open(os.path.join(a.state, 'events.log'))]
    todo = [j['id'] for j in jobs if os.path.exists(os.path.join(a.state, 'jobs', j['id'], 'DONE'))]
    once = {i: (sum(e[1:3] == ['launch', i] for e in ev), sum(e[1:3] == ['DONE', i] for e in ev), sorted(x for x in os.listdir(os.path.join(a.state, 'jobs', i)) if re.fullmatch(r'a\d+', x))) for i in todo}
    odd = {i: v for i, v in once.items() if v != (1, 1, ['a1'])}
    print(f'events: {len(once)} jobs, {len(odd)} not exactly once {odd or ""}')
    # j, k
    diff = {}
    for (ds, s) in sorted({(d, s) for d, _, s in D}):
        for x, y, allowed in (('F', 'R', {'neo_memoryless'}), ('F', 'D', DUAL)):
            if (ds, x, s) in D and (ds, y, s) in D:
                u, v = D[ds, x, s]['opt'], D[ds, y, s]['opt']
                k = {q for q in set(u) | set(v) if u.get(q) != v.get(q)} - PATHS
                diff.setdefault(f'{x}-{y}', set()).update(k)
                if not k <= allowed or (x + y == 'FR' and k != allowed):
                    nbad += 1
                    print(f'DIFFERENT options {ds} s{s} {x} {y}: {sorted(k - allowed)}')
        if (ds, 'F', s) in D and (ds, 'R', s) in D and D[ds, 'F', s]['names'] != D[ds, 'R', s]['names']:
            nbad += 1
            print(f'DIFFERENT tensors {ds} s{s}')
        h = [D[ds, m, s]['rng'] for m in 'FRD' if (ds, m, s) in D]
        n = min(map(len, h))
        if any(q[:n] != h[0][:n] for q in h):
            nbad += 1
            print(f'DIFFERENT window order {ds} s{s}')
    print('options that differ: ' + '; '.join(f'{k}: {sorted(v)}' for k, v in diff.items()))
    sha = [d['sha'] for d in D.values()]
    if len(set(sha)) != len(sha):
        nbad += 1
        print('DIFFERENT: the same weight file twice')
    same = {f'{ds} {m}' for (ds, m, s), (e, n, r) in itertools.product(D, D) if ds == e and m == n and s < r and D[ds, m, s]['rng'] == D[e, n, r]['rng']}
    print(f'{len(D)} runs, {len(set(sha))} different weight files, window order equal in the three models of a dataset and seed; seeds with the same order: {sorted(same) or "none"}')
    if not a.partial and len(D) != 36:
        nbad += 1
        print(f'DIFFERENT: {len(D)} runs')
    print(f'{nbad} problems')
    raise SystemExit(1 if nbad or odd else 0)


if __name__ == '__main__':
    main()
