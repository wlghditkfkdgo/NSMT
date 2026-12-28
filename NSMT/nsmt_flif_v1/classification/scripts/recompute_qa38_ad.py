"""MODI 2026-12-28 (qa38 / E40 part 2; pre-registered in docs/MODI_PROJECT_LOG.md): the numbers of the 36 anomaly-detection runs computed a second
time, without the functions of the judge or of ad_split.py (own AP, ROC-AUC, percentile, F1, point adjustment, window counts, rule).

usage (classification folder): <env python> -B scripts/recompute_qa38_ad.py --state <state> --data <dataset folder> [--decision <decision_ad.json>]
          [--rescore SMD,MSL] [--partial 1]

Read per run: log/scores.npz, the label file itself, log/val_history.json, log/final+result.csv.
--rescore: for the seed-42 runs of these datasets the scores themselves are computed again from the weights: scaler from numpy means over the first
part, windows from sliding_window_view, another batch size, row by row sums (only the model code is shared).
--partial 1: finished runs only, no comparison with the decision (smoke).
"""
import argparse
import csv
import json
import os
import statistics as st
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
N = {'SMD': (708405, 708420, 100, .5), 'MSL': (58317, 73729, 1, 1.), 'SMAP': (135183, 427617, 1, 1.), 'PSM': (132481, 87841, 1, 1.)}   # train, test rows, step, ratio
LABEL = {'SMD': 'SMD_test_label.npy', 'MSL': 'MSL_test_label.npy', 'SMAP': 'SMAP_test_label.npy', 'PSM': 'test_label.csv'}
TRAIN = {'SMD': 'SMD_train.npy', 'MSL': 'MSL_train.npy', 'SMAP': 'SMAP_train.npy', 'PSM': 'train.csv'}
TEST = {'SMD': 'SMD_test.npy', 'MSL': 'MSL_test.npy', 'SMAP': 'SMAP_test.npy', 'PSM': 'test.csv'}
BAD, CHECKS = [], [0]


def ok(what, cond, info=''):
    CHECKS[0] += 1
    if not cond:
        BAD.append(what)
        print('DIFFERENT', what, info)


def table(p):
    """a csv or npy file as float64, the csv without its first column (own reader: csv module)."""
    if p.endswith('.npy'):
        return np.load(p).astype(np.float64)
    rows = list(csv.reader(open(p)))[1:]
    return np.nan_to_num(np.array([[float(v) if v.strip() else np.nan for v in r[1:]] for r in rows], dtype=np.float64))


def ap_auc(y, s):
    """average precision (sum of precision x recall step over the distinct thresholds) and the ROC-AUC (Mann-Whitney with half ties)."""
    o = np.argsort(-s, kind='stable')
    ys, ss = y[o].astype(np.int64), s[o]
    last = np.flatnonzero(np.append(ss[1:] != ss[:-1], True))          # last position of every distinct score
    tp = np.cumsum(ys)[last]
    fp = last + 1 - tp
    P, Q = int(ys.sum()), int(len(ys) - ys.sum())
    ap = float(np.sum(np.diff(np.append(0, tp)) / P * (tp / (tp + fp))))
    dtp, dfp = np.diff(np.append(0, tp)), np.diff(np.append(0, fp))
    auc = float(np.sum(dfp * (np.append(0, tp[:-1]) + dtp / 2.)) / P / Q)
    return ap, auc


def percentile(v, q):
    v = np.sort(v)
    x = (len(v) - 1) * q / 100.
    i = int(np.floor(x))
    return float(v[i] + (v[min(i + 1, len(v) - 1)] - v[i]) * (x - i))


def f1(y, p):
    tp, fp, fn = int(np.sum(p[y == 1])), int(np.sum(p[y == 0])), int(np.sum(~p[y == 1]))
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.


def adjusted(y, p):
    """a labelled run with one flagged step is flagged completely: runs numbered with cumsum, hits per run with bincount."""
    d = np.diff(np.append(0, y)) == 1
    run = np.cumsum(d) * y                                             # 0 outside, 1.. inside
    hit = np.bincount(run, weights=p.astype(float), minlength=run.max() + 1) > 0
    return np.where(y == 1, hit[run], p)


def counts(n, step):
    """windows per row: closed form for step 1, else by adding every window."""
    if step == 1:
        i = np.arange(n)
        return np.minimum(np.minimum(i + 1, n - i), 100)
    c = np.zeros(n, int)
    a = 0
    while a + 100 <= n:
        c[a:a + 100] += 1
        a += step
    if a - step + 100 < n:
        c[n - 100:] += 1
    return c


def rescore(run, ds, data, bs=300):
    import torch
    from spikingjelly.clock_driven import functional
    sys.path.insert(0, os.path.join(HERE, '..'))
    from train_ad_split import build_model                             # the model code is shared, nothing else
    args = types.SimpleNamespace(**torch.load(os.path.join(run, 'model_state', 'config.pt'), map_location='cpu'))
    args.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = build_model(args)
    model.load_state_dict(torch.load(os.path.join(run, 'model_state', 'best+model.pt'), map_location=args.device), strict=True)
    model.eval(); model.train_mode = 'testing'
    x, xt = table(os.path.join(data, ds, TRAIN[ds])), table(os.path.join(data, ds, TEST[ds]))
    cut, step = N[ds][0] * 8 // 10, N[ds][2]
    mu = x[:cut].mean(0)
    sd = np.sqrt(((x[:cut] - mu) ** 2).mean(0))
    sd[sd < 1e-12] = 1.
    out = []
    for z in ((x[cut:] - mu) / sd, (xt - mu) / sd):
        w = np.lib.stride_tricks.sliding_window_view(z, 100, axis=0)   # [n - 99, C, 100]
        a = list(range(0, len(w), step))
        if a[-1] != len(w) - 1:
            a.append(len(w) - 1)
        tot, cnt = np.zeros(len(z)), np.zeros(len(z), int)
        with torch.no_grad():
            for i in range(0, len(a), bs):
                q = np.array(a[i:i + bs])
                b = torch.from_numpy(np.ascontiguousarray(w[q].transpose(0, 2, 1)).astype(np.float32)).to(args.device)
                functional.reset_net(model)
                e = (model(b) - b).pow(2).mean(2).double().cpu().numpy()
                for k in range(100):                                   # the windows of a batch start at different rows: plain addition is safe
                    tot[q + k] += e[:, k]
                    cnt[q + k] += 1
        out.append((tot / cnt, cnt))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--state', required=True); ap.add_argument('--data', required=True); ap.add_argument('--decision', default='')
    ap.add_argument('--rescore', default=''); ap.add_argument('--partial', type=int, default=0)
    a = ap.parse_args()
    R, lab = {}, {}
    for d in sorted(os.listdir(os.path.join(a.state, 'jobs'))):
        p = d.split('-')
        if len(p) != 3 or p[0] not in N or not os.path.exists(os.path.join(a.state, 'jobs', d, 'DONE')):
            continue
        ds, m, s = p[0], p[1], int(p[2][1:])
        run = open(os.path.join(a.state, 'jobs', d, json.load(open(os.path.join(a.state, 'jobs', d, 'DONE')))['attempt'], 'run_dir.txt')).read().strip()
        z = np.load(os.path.join(run, 'log', 'scores.npz'))
        n_tr, n_te, step, ratio = N[ds]
        if ds not in lab:
            q = table(os.path.join(a.data, ds, LABEL[ds]))
            lab[ds] = (q[:, 0] if q.ndim == 2 else q).astype(int)
        y, sc, v = lab[ds], z['test_score'], z['val_score']
        ok(f'{d} labels', np.array_equal(y, z['label']) and len(y) == n_te == len(sc))
        ok(f'{d} windows per row', np.array_equal(z['test_count'], counts(n_te, step)) and np.array_equal(z['val_count'], counts(n_tr - n_tr * 8 // 10, step)))
        t = percentile(v, 100 - ratio)
        x = dict(zip(('ap', 'auroc'), ap_auc(y, sc)), raw_f1=f1(y, sc > t), pa_f1=f1(y, adjusted(y, sc > t)), thr_val=t)
        c = next(csv.DictReader(open(os.path.join(run, 'log', 'final+result.csv'))))
        for k, w in x.items():
            ok(f'{d} {k}', abs(w - float(c[k])) <= 5.1e-7 * max(1., abs(w)), f'{w} {c[k]}')
        h = [q['val_loss'] for q in json.load(open(os.path.join(run, 'log', 'val_history.json')))]
        b = min(range(len(h)), key=lambda i: (h[i], i))
        ok(f'{d} best epoch', b == int(c['best_epoch']) and len(h) == int(c['epochs_run']) and (len(h) - 1 - b == 3 or len(h) == (50 if ds == 'SMAP' else 100) or a.partial), f'{b} {len(h)}')
        if ds in a.rescore.split(',') and s == 42:
            for (u, cu), (w, cw), nm in zip(rescore(run, ds, a.data), ((v, z['val_count']), (sc, z['test_count'])), ('validation', 'test')):
                r = np.abs(u - w) / np.maximum(np.abs(w), 1e-3)        # rounding of the input flips a spike now and then: a few windows differ visibly
                t = f'relative difference: median {np.median(r):.1e}, rows above 1 %: {(r > .01).sum()} of {len(r)}, largest {r.max():.1e}'
                ok(f'{d} {nm} scores from the weights', np.array_equal(cu, cw) and np.median(r) < 1e-4 and (r > .01).mean() < 1e-3, t)
                print(f'{d}: {nm} scores computed again from the weights, {t}')
            e = ap_auc(y, u)[0] - x['ap']
            ok(f'{d} AP of the scores computed again', abs(e) < 1e-4, f"{e}")
            print(f'{d}: AP of these scores minus the AP of the run: {e:+.1e}')
        R[ds, m, s] = x
    print(f'{len(R)} runs read')
    if not a.partial:
        ok('36 runs', len(R) == 36)
        D = json.load(open(a.decision))
        for A, B in (('F', 'R'), ('F', 'D'), ('R', 'D')):
            for k in ('ap', 'auroc', 'raw_f1', 'pa_f1'):
                d = [R[q, A, s][k] - R[q, B, s][k] for q in N for s in (42, 7, 2026)]
                mean, up, dn = sum(d) / 12, sum(z > 0 for z in d), sum(z < 0 for z in d)
                g = D[f'{A}-{B}:{k}']
                ok(f'{A}-{B} {k}', abs(mean - g['mean']) < 1e-9 and (up, dn) == (g['pos'], g['neg']), f"{mean} {g['mean']}")
                if k == 'ap':
                    word = 'higher' if mean >= .01 and up >= 8 else 'lower' if mean <= -.01 and dn >= 8 else 'no clear difference'
                    ok(f'{A}-{B} verdict', word == g['verdict'], f"{word} {g['verdict']}")
                    for q in N:
                        e = [R[q, A, s][k] - R[q, B, s][k] for s in (42, 7, 2026)]
                        w = 'up' if st.fmean(e) >= .01 and min(e) > 0 else 'down' if st.fmean(e) <= -.01 and max(e) < 0 else 'no clear change'
                        ok(f'{A}-{B} {q}', w == g['datasets'][q]['reading'] and abs(st.fmean(e) - g['datasets'][q]['mean']) < 1e-9)
                    print(f"{A} - {B} AP: mean {100 * mean:+.3f} %p, {up} up / {dn} down of 12: {word}")
    for q in N:
        for m in 'FRD':
            v = [R[q, m, s] for s in (42, 7, 2026) if (q, m, s) in R]
            if v:
                print(q, m, ' '.join(f"{k} {100 * st.fmean(z[k] for z in v):.3f}" for k in ('ap', 'auroc', 'raw_f1', 'pa_f1')), f'({len(v)} seeds)')
    print(f'{CHECKS[0]} comparisons, {len(BAD)} different')
    sys.exit(1 if BAD else 0)


if __name__ == '__main__':
    main()
