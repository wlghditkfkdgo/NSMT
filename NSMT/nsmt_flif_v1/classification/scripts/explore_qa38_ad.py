"""MODI 2026-12-29 (qa38 / E40 part 2): numbers looked at AFTER the registered judge, for the discussion only. Not registered, no verdict, not for
claims. Reads the text records and the per-row scores that the registered evaluation wrote; opens no dataset file and no weights.

usage (classification folder): <env python> -I -B scripts/explore_qa38_ad.py --state <state> [--partial 1]

1. average precision relative to the share of anomalous rows, spread between the seeds of one model
2. differences F - R, F - D, R - D: 95 % t interval over the four dataset means (df 3) and over the three seeds of a dataset (df 2)
3. rank correlation (Spearman) of the per-row test scores between the models of one seed and between the seeds of one model
4. rank correlation of validation MSE and AP over the nine runs of a dataset
5. anomalous segments that hold at least one flagged row, and the share of the anomalous rows they hold (= recall after point adjustment)
6. training and validation MSE at the chosen epoch (from train.stdout) and their ratios to the other models
7. estimated energy with the neuron updates (convention of energy.py) beside the synaptic one
8. (after the Codex audit CJ) precision and recall of the flagged rows without point adjustment; point-adjusted F1 of the SAME alarms moved in time:
   the 0 / 1 vector of the flagged rows is rotated by 199 equal steps of the file, so that the number and the clustering of the alarms stay
--partial 1: finished runs only (test on synthetic runs)
"""
import argparse
import itertools
import json
import os
import re
import statistics as st

import numpy as np

DSS, MODELS, SEEDS = ('SMD', 'MSL', 'SMAP', 'PSM'), 'FRD', (42, 7, 2026)
LINE = re.compile(r'(?m)^epoch (\d+) \(lr=[^)]*\) train (\S+) val MSE (\S+) \(best')
T975 = {2: 4.302653, 3: 3.182446}                                      # two-sided 95 % quantiles of Student's t


def rank(x):
    """average ranks (ties share the mean rank)."""
    o = np.argsort(x, kind='stable')
    s = x[o]
    first = np.flatnonzero(np.append(True, s[1:] != s[:-1]))
    size = np.diff(np.append(first, len(s)))
    r = np.empty(len(x))
    r[o] = np.repeat(first + (size - 1) / 2., size)
    return r


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def interval(d):
    h = T975[len(d) - 1] * st.stdev(d) / len(d) ** .5
    return f'{100 * st.fmean(d):+.3f} [{100 * (st.fmean(d) - h):+.3f}, {100 * (st.fmean(d) + h):+.3f}]'


def hit(y, p):
    """number of segments of y = 1, number of them with a flagged row, share of the rows of y = 1 in the latter."""
    e = np.diff(np.concatenate([[0], (y > 0).astype(int), [0]]))
    a, b = np.flatnonzero(e == 1), np.flatnonzero(e == -1)
    c = np.append(0, np.cumsum(p))
    h = c[b] > c[a]
    return len(a), int(h.sum()), float((b - a)[h].sum() / (b - a).sum())


def moved(y, p, n=199):
    """point-adjusted F1 of the alarms p, and of p rotated by n equal steps: (value, mean of the rotated ones, share of them at or above the value)."""
    e = np.diff(np.concatenate([[0], (y > 0).astype(int), [0]]))
    a, b = np.flatnonzero(e == 1), np.flatnonzero(e == -1)
    pos, size, cy = int((b - a).sum()), b - a, np.append(0, np.cumsum(y > 0))

    def f1(q):                                                         # adjusted: a segment with one alarm counts as fully flagged
        c = np.append(0, np.cumsum(q))
        tp = int(size[c[b] > c[a]].sum())
        fp = int(q.sum()) - int((q & (y > 0)).sum())
        return 2 * tp / (tp + fp + pos)
    v, r = f1(p), [f1(np.roll(p, len(p) * k // (n + 1))) for k in range(1, n + 1)]
    return v, st.fmean(r), st.fmean(x >= v for x in r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--state', required=True)
    ap.add_argument('--partial', type=int, default=0)
    a = ap.parse_args()
    ev, sel, rk, seg, tr, raw = {}, {}, {}, {}, {}, {}
    for d, m, s in itertools.product(DSS, MODELS, SEEDS):
        job = os.path.join(a.state, 'jobs', f'{d}-{m}-s{s}')
        if not os.path.exists(os.path.join(job, 'DONE')):
            if a.partial:
                continue
            raise SystemExit(f'STOP: {d}-{m}-s{s} is not DONE')
        at = os.path.join(job, json.load(open(os.path.join(job, 'DONE')))['attempt'])
        run = open(os.path.join(at, 'run_dir.txt')).read().strip()
        ev[d, m, s] = json.load(open(os.path.join(run, 'log', 'eval.json')))
        sel[d, m, s] = json.load(open(os.path.join(run, 'log', 'selection.json')))
        z = np.load(os.path.join(run, 'log', 'scores.npz'))
        rk[d, m, s] = rank(z['test_score'])
        p, y = z['test_score'] > ev[d, m, s]['thr_val'], z['label'] > 0
        seg[d, m, s] = hit(z['label'], p)
        raw[d, m, s] = (float(y[p].mean()) if p.any() else 0., float(p[y].mean()), *moved(y, p))
        assert abs(raw[d, m, s][2] - ev[d, m, s]['pa_f1']) < 1e-9, (d, m, s)
        f = os.path.join(at, 'res', 'train.stdout')
        h = [(int(e), float(t), float(v)) for e, t, v in LINE.findall(open(f).read())] if os.path.exists(f) else []
        if h:
            tr[d, m, s] = min(h, key=lambda e: e[2])[1]                # training MSE of the epoch with the lowest validation MSE (first one of a tie)
    print(f'{len(ev)} runs (exploration after the judge: not registered, not for claims)')
    for d in DSS:
        have = [m for m in MODELS if all((d, m, s) in ev for s in SEEDS)]
        if not have:
            continue
        share = ev[d, have[0], 42]['anomaly_frac']
        print(f'\n{d}: share of anomalous rows {100 * share:.2f} %')
        for m in have:
            v = [ev[d, m, s]['ap'] for s in SEEDS]
            print(f"  {m}: AP {100 * st.fmean(v):.3f} %, {st.fmean(v) / share:.2f} x the share, sd over the seeds {100 * st.stdev(v):.3f} %p, range {100 * (max(v) - min(v)):.3f} %p; "
                  f"rows flagged: validation {100 * st.fmean(ev[d, m, s]['val_flagged'] for s in SEEDS):.2f} %, test {100 * st.fmean(ev[d, m, s]['test_flagged'] for s in SEEDS):.2f} %"
                  + (f", {100 * st.fmean(ev[d, m, s]['raw_p'] for s in SEEDS):.1f} % of the flagged test rows are anomalous ({st.fmean(ev[d, m, s]['raw_p'] for s in SEEDS) / share:.2f} x the share)" if 'raw_p' in ev[d, m, 42] else ''))
            print(f"     rank correlation of the test scores between the seeds of {m}: " + ' / '.join(f'{corr(rk[d, m, p], rk[d, m, q]):.4f}' for p, q in itertools.combinations(SEEDS, 2)))
            print(f"     segments with a flagged row: " + ' / '.join(f'{seg[d, m, s][1]} of {seg[d, m, s][0]} ({100 * seg[d, m, s][2]:.1f} % of the anomalous rows)' for s in SEEDS))
            w = [st.fmean(raw[d, m, s][k] for s in SEEDS) for k in range(5)]
            print(f'     flagged rows without point adjustment: precision {100 * w[0]:.2f} %, recall {100 * w[1]:.2f} %; point-adjusted F1 {100 * w[2]:.2f} %, the same alarms moved in time {100 * w[3]:.2f} % (at or above the real value in {100 * w[4]:.0f} % of the shifts)')
            if all((d, m, s) in tr for s in SEEDS):
                print('     training / validation MSE at the chosen epoch: ' + ' | '.join(f"{tr[d, m, s]:.5f} / {sel[d, m, s]['best_val_mse']:.5f}" for s in SEEDS))
            if 'total_fft_uJ' in ev[d, m, 42]:                              # not in the synthetic runs
                e = [st.fmean(float(ev[d, m, s][k]) for s in SEEDS) for k in ('syn_energy_uJ', 'neuron_model_fft_uJ', 'total_fft_uJ')]
                print(f'     estimated energy per window: synaptic {e[0]:.2f}, neuron updates {e[1]:.2f}, sum {e[2]:.2f} uJ')
        for x, y in (('F', 'R'), ('F', 'D'), ('R', 'D')):
            if x in have and y in have:
                q = [sel[d, x, s]['best_val_mse'] / sel[d, y, s]['best_val_mse'] for s in SEEDS]
                t = [tr[d, x, s] / tr[d, y, s] for s in SEEDS] if all((d, m, s) in tr for m in (x, y) for s in SEEDS) else []
                print(f"  {x} / {y}: validation MSE " + ' / '.join(f'{v:.3f}' for v in q) + f' (mean {st.fmean(q):.3f})' + (', training MSE ' + ' / '.join(f'{v:.3f}' for v in t) + f' (mean {st.fmean(t):.3f})' if t else '')
                      + (f", energy sum {st.fmean(float(ev[d, x, s]['total_fft_uJ']) for s in SEEDS) / st.fmean(float(ev[d, y, s]['total_fft_uJ']) for s in SEEDS):.3f}" if 'total_fft_uJ' in ev[d, x, 42] else ''))
                e = [ev[d, x, s]['ap'] - ev[d, y, s]['ap'] for s in SEEDS]
                print(f"  {x} - {y}: AP {interval(e)} %p over the seeds; rank correlation of the test scores at the same seed: " + ' / '.join(f'{corr(rk[d, x, s], rk[d, y, s]):.4f}' for s in SEEDS))
        k = [(m, s) for m in have for s in SEEDS]
        print(f"  validation MSE against AP over {len(k)} runs: rank correlation {corr(rank(np.array([sel[d, m, s]['best_val_mse'] for m, s in k])), rank(np.array([ev[d, m, s]['ap'] for m, s in k]))):+.2f}")
    if len(ev) == 36:
        print('\npoint-adjusted F1, mean over the four datasets (real alarms / the same alarms moved in time): ' + ', '.join(
            f'{m} {100 * st.fmean(raw[d, m, s][2] for d in DSS for s in SEEDS):.2f} / {100 * st.fmean(raw[d, m, s][3] for d in DSS for s in SEEDS):.2f}' for m in MODELS))
        print('\nfour dataset means (df 3), 95 % t interval:')
        for x, y in (('F', 'R'), ('F', 'D'), ('R', 'D')):
            for k in ('ap', 'auroc', 'pa_f1'):
                e = [st.fmean(ev[d, x, s][k] - ev[d, y, s][k] for s in SEEDS) for d in DSS]
                print(f'  {x} - {y} {k}: {interval(e)} %p')


if __name__ == '__main__':
    main()
