"""MODI 2026-12-28 (qa38 / E40 part 2): tests of ad_split.py on made-up data (no dataset file is opened).
usage (classification folder): python -B test_ad_split.py [--out <txt>]"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ad_split as A                                                   # noqa: E402
from ad_metrics import adjustment                                      # noqa: E402

LOG, BAD = [], []


def ok(name, cond, note=''):
    LOG.append(f"{'PASS' if cond else 'FAIL'}  {name}{'  ' + str(note) if note != '' else ''}")
    print(LOG[-1], flush=True)
    if not cond:
        BAD.append(name)


class Zero(nn.Module):
    """reconstructs zeros: the error of a row does not depend on the window."""
    train_mode = 'testing'

    def forward(self, x):
        return torch.zeros_like(x)


class WinMean(nn.Module):
    """reconstructs the window mean: the error of a row depends on the window."""
    train_mode = 'testing'

    def forward(self, x):
        return x.mean(1, keepdim=True).expand_as(x)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default=''); a = ap.parse_args()
    rng = np.random.default_rng(3)
    # ---- the cut
    want = dict(SMD=566724, MSL=46653, SMAP=108146, PSM=105984)
    ok('cut rows of the four training files', all(A.cut_row(A.SPECS[d]['n_train']) == w for d, w in want.items()), want)
    ok('cut = floor(0.8 n) for n = 100 .. 5000', all(A.cut_row(n) == (8 * n) // 10 for n in range(100, 5000)))
    # ---- scaler and arrays
    x = rng.normal(size=(1003, 5)); x[A.cut_row(1003):] += 1000.
    sp = A.split(x, 'clean')
    c = A.cut_row(1003)
    ok('clean: training part = the first 80 % of the rows, validation = the rest', len(sp['train']) == c == 802 and len(sp['val']) == 201)
    ok('clean: scaler from the first part only (a shift of 1000 in the last 20 % does not enter)',
       np.allclose(sp['scaler'].mean_, x[:c].mean(0)) and np.allclose(sp['scaler'].scale_, x[:c].std(0)) and sp['val'].mean() > 500)
    ok('clean: rows keep their order and place', np.allclose(sp['train'] * sp['scaler'].scale_ + sp['scaler'].mean_, x[:c])
       and np.allclose(sp['val'] * sp['scaler'].scale_ + sp['scaler'].mean_, x[c:]))
    lg = A.split(x, 'legacy')
    ok('legacy: everything is trained on, the scaler sees everything, validation = the last 20 % of it',
       len(lg['train']) == 1003 and np.allclose(lg['scaler'].mean_, x.mean(0)) and np.array_equal(lg['val'], lg['train'][802:]))
    # ---- windows against brute force
    good = True
    for n, step in [(1000, 1), (1000, 100), (1003, 100), (999, 1), (1250, 100), (507, 7), (601, 100), (505, 100)]:
        cut = A.cut_row(n)
        r = A.index_report(n, cut, step)
        t = {i for s in range(0, cut - 100 + 1, step) for i in range(s, s + 100)}
        v = {cut + i for s in range(0, n - cut - 100 + 1, step) for i in range(s, s + 100)}
        good &= not (t & v) and r['rows_in_both'] == 0 and r['train_rows'] == len(t) and r['val_rows'] == len(v) and max(t) == r['train_last_row'] < cut <= min(v) == r['val_first_row']
        good &= r['train_windows'] == len(range(0, cut - 99, step)) and r['val_windows'] == len(range(0, n - cut - 99, step)) and r['val_rows_scored'] == n - cut
    ok('index report = brute force (8 sizes / steps): no row in both parts, every validation row scored', good)
    good = True
    for n in (100, 101, 199, 200, 201, 250, 333, 1000):
        for step in (1, 7, 50, 99, 100):
            for tail in (False, True):
                s = A.starts(n, step, tail)
                b = np.zeros(n, int)
                for i in s:
                    b[i:i + 100] += 1
                good &= np.array_equal(b, A.cover_counts(n, s)) and s[0] == 0 and s[-1] <= n - 100 and len(set(s.tolist())) == len(s)
                good &= (b.min() >= 1 and s[-1] == n - 100) if tail else True
    ok('windows per row = brute force (80 cases); with the end window every row is covered', good)
    ok('SMD test file (708420 rows, step 100): 7085 windows with the end window, 20 rows only in it, 80 rows twice',
       (lambda k: len(A.starts(708420, 100, True)) == 7085 and (k == 2).sum() == 80 and (k == 1).sum() == 708340)(A.cover_counts(708420, A.starts(708420, 100, True))))
    ok('step 1: an inner row is in 100 windows, the first and last row in 1', (lambda k: k[0] == k[-1] == 1 and k[500] == 100)(A.cover_counts(1000, A.starts(1000, 1, True))))
    # ---- scores per row
    dev = torch.device('cpu')
    for n, step in [(530, 100), (530, 1), (400, 100)]:
        z = rng.normal(size=(n, 3)).astype(np.float32)
        z[n - 1] = 9.                                                   # the last row must keep its own score
        s, k = A.point_scores(Zero(), z, step, 7, 0, dev)
        ok(f'n {n} step {step}: a window-independent error comes back at its own row', np.allclose(s, (z.astype(np.float64) ** 2).mean(1), rtol=1e-6) and s.argmax() == n - 1)
        s, k = A.point_scores(WinMean(), z, step, 7, 2, dev)
        tot, cnt = np.zeros(n), np.zeros(n)
        for b in A.starts(n, step, True):
            w = z[b:b + 100].astype(np.float64)
            tot[b:b + 100] += ((w - w.mean(0)) ** 2).mean(1); cnt[b:b + 100] += 1
        ok(f'n {n} step {step}: a window-dependent error = the mean over the windows (brute force, 2 workers)', np.allclose(s, tot / cnt, rtol=1e-5) and np.array_equal(k, cnt))
    s, k = A.point_scores(Zero(), z[:350], 100, 7, 0, dev, tail=False)
    ok('without the end window the rows left over have count 0 (gate mode)', k[:300].min() == 1 and k[300:].max() == 0)
    # ---- metrics
    y = np.zeros(1000, int); y[100:130] = 1; y[400:420] = 1
    v = rng.random(2000); t = rng.random(1000); t[100] = 5.
    m = A.point_metrics(v, t, y, 1.)
    ok('threshold = the 99th percentile of the validation scores', m['thr_val'] == np.percentile(v, 99) and m['val_flagged'] == .01)
    ok('threshold does not move with the test scores', A.point_metrics(v, t * 50 + 3, y, 1.)['thr_val'] == m['thr_val'])
    ok('AP over the rows', m['ap'] == average_precision_score(y, t) and m['n_points'] == 1000 and m['n_anomaly'] == 50)
    f = t > m['thr_val']
    ok('F1 before the adjustment from the flagged rows', m['raw_tp'] == int((f & (y == 1)).sum()) and m['raw_fp'] == int((f & (y == 0)).sum()) and m['raw_tp'] + m['raw_fn'] == 50)
    ok('F1 after the adjustment: the hit segment counts completely, false alarms unchanged', m['pa_tp'] >= 30 and m['pa_fp'] == m['raw_fp'] and m['pa_f1'] > m['raw_f1'])
    a2 = 2 * m['raw_tp'] / (2 * m['raw_tp'] + m['raw_fp'] + m['raw_fn']); b2 = 2 * m['pa_tp'] / (2 * m['pa_tp'] + m['pa_fp'] + m['pa_fn'])
    ok('both F1 values = 2TP / (2TP + FP + FN)', abs(a2 - m['raw_f1']) < 1e-12 and abs(b2 - m['pa_f1']) < 1e-12)
    # point adjustment at the edges (review 2)
    cases = [([1, 1, 0, 1, 1], [0, 1, 0, 0, 1], [1, 1, 0, 1, 1]), ([1, 1, 1], [0, 0, 1], [1, 1, 1]), ([1, 1, 0], [0, 0, 1], [0, 0, 1]), ([0, 1, 1], [0, 0, 1], [0, 1, 1]),
             ([1], [1], [1]), ([0, 0], [1, 0], [1, 0]), ([1, 0, 1], [1, 0, 0], [1, 0, 0])]
    ok('point adjustment by segments, row 0 and the last row included (7 cases)', all(A.adjust_segments(np.array(q), np.array(p)).tolist() == w for q, p, w in cases))
    ok('the published helper leaves row 0 out (review 2)', np.asarray(adjustment(np.array(cases[0][0]), np.array(cases[0][1]))[1]).tolist() == [0, 1, 0, 1, 1])
    good = True
    for _ in range(300):
        n = int(rng.integers(5, 60)); q = (rng.random(n) < .5).astype(int); p = (rng.random(n) < .3).astype(int)
        w = p.copy(); i = 0
        while i < n:
            j = i
            while j < n and q[j] == 1:
                j += 1
            if j > i:
                w[i:j] = 1 if p[i:j].any() else p[i:j]; i = j
            else:
                i += 1
        r = A.adjust_segments(q, p); o = np.asarray(adjustment(q.copy(), p.copy())[1])
        good &= np.array_equal(r, w) and np.array_equal(r[1:], o[1:])
    ok('300 random cases: = brute force; = the published helper outside row 0', good)
    bad = 0
    for args in ((v, t[:-1], y, 1.), (v, np.where(np.arange(1000) == 3, np.nan, t), y, 1.), (np.append(v, np.inf), t, y, 1.)):
        try:
            A.point_metrics(*args)
        except ValueError as e:
            bad += 'scores: 1-D, finite, one per label' in str(e)
    ok('metrics refuse another length and non-finite scores', bad == 3)
    # ---- the guard, in its own process
    with tempfile.TemporaryDirectory() as d:
        d = os.path.realpath(d)
        os.makedirs(f'{d}/dataset/SMD'); os.makedirs(f'{d}/other')
        np.save(f'{d}/dataset/SMD/SMD_train.npy', x); np.save(f'{d}/dataset/SMD/SMD_test.npy', x); open(f'{d}/dataset/SMD/test.csv', 'w').write('a,b\n1,2\n')
        open(f'{d}/other/f.txt', 'w').write('x'); os.symlink(f'{d}/dataset/SMD/SMD_test.npy', f'{d}/other/link.npy')
        code = f'''
import os, sys, numpy as np, pandas as pd, torch
sys.path.insert(0, {HERE!r})
import ad_split as A
R = {d!r}
g = A.DataGuard(R + '/dataset', [R + '/dataset/SMD/SMD_train.npy'])
np.load(R + '/dataset/SMD/SMD_train.npy'); open(R + '/other/f.txt').read()
def tries(name, f):
    try:
        f(); print(name, 'OPENED')
    except PermissionError: print(name, 'refused')
tries('np.load', lambda: np.load(R + '/dataset/SMD/SMD_test.npy'))
tries('mmap', lambda: np.load(R + '/dataset/SMD/SMD_test.npy', mmap_mode='r'))
tries('open', lambda: open(R + '/dataset/SMD/SMD_test.npy', 'rb'))
tries('os.open', lambda: os.open(R + '/dataset/SMD/SMD_test.npy', os.O_RDONLY))
tries('csv', lambda: pd.read_csv(R + '/dataset/SMD/test.csv'))
tries('link', lambda: np.load(R + '/other/link.npy'))
tries('relative', lambda: (os.chdir(R + '/dataset/SMD'), open('test.csv')))
class D(torch.utils.data.Dataset):
    def __len__(self): return 2
    def __getitem__(self, i): return np.load(R + '/dataset/SMD/SMD_test.npy')[i]
try:
    list(torch.utils.data.DataLoader(D(), num_workers=1)); print('worker OPENED')
except Exception as e: print('worker', 'refused' if 'DataGuard' in str(e) else repr(e))
print('list', [os.path.basename(p) for p in g.opened], len(g.refused))
g.allowed.add(R + '/dataset/SMD/SMD_test.npy'); np.load(R + '/dataset/SMD/SMD_test.npy'); print('later', len(g.opened))
'''
        o = subprocess.run([sys.executable, '-B', '-c', code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
        names = ['np.load', 'mmap', 'open', 'os.open', 'csv', 'link', 'relative', 'worker']
        ok('the guard refuses the test files (8 ways, one in a loader process) and allows the training file and other folders',
           all(f'{n} refused' in o for n in names) and 'OPENED' not in o and "list ['SMD_train.npy'] 7" in o and 'later 2' in o, '' if 'later 2' in o else o[-600:])
    # ---- test-file reader: labels, time columns
    with tempfile.TemporaryDirectory() as d:
        old = dict(A.SPECS['PSM'])
        A.SPECS['PSM'].update(n_test=6, c=2)
        try:
            open(f'{d}/test.csv', 'w').write('t,a,b\n' + ''.join(f'{i},{i},{"" if i == 2 else 1}\n' for i in range(6)))
            open(f'{d}/test_label.csv', 'w').write('t,label\n' + ''.join(f'{i},{int(i > 3)}\n' for i in range(6)))
            xt, yt, same = A.read_test(d, 'PSM')
            ok('csv test file: time column dropped, empty cell = 0, labels by row, equal time columns seen', xt.shape == (6, 2) and xt[2, 1] == 0 and yt.tolist() == [0, 0, 0, 0, 1, 1] and same is True)
            open(f'{d}/test_label.csv', 'w').write('t,label\n' + ''.join(f'{i + 1},{int(i > 3)}\n' for i in range(6)))
            try:
                A.read_test(d, 'PSM'); e = ''
            except ValueError as x_:
                e = str(x_)
            ok('csv test file: shifted time columns are an error (nothing is scored)', 'time columns' in e, e)
            open(f'{d}/test_label.csv', 'w').write('t,label\n' + ''.join(f'{i}.0,{int(i > 3)}\n' for i in range(6)))
            ok('csv test file: 3 and 3.0 are the same time', A.read_test(d, 'PSM')[2] is True)
            ok('time columns that are not numbers are compared as text', A.same_times(['a', 'b'], ['a', 'b ']) and not A.same_times(['a', 'b'], ['b', 'a']) and not A.same_times([1, 2], [1, 2, 3]))
            r = 0
            for txt, why in (('t,label\n0,0\n', 'time columns'), ('t,label\n' + ''.join(f'{i},{i}\n' for i in range(6)), 'labels must be 0 / 1'),
                             ('t,label\n' + ''.join(f'{i},0\n' for i in range(6)), 'labels must be 0 / 1')):
                open(f'{d}/test_label.csv', 'w').write(txt)
                try:
                    A.read_test(d, 'PSM')
                except ValueError as e:
                    r += why in str(e)
            ok('a label file of another length, with other values or with one class is refused', r == 3)
        finally:
            A.SPECS['PSM'].clear(); A.SPECS['PSM'].update(old)
    LOG.append(f'{len(LOG)} checks, {len(BAD)} failed')
    print(LOG[-1])
    if a.out:
        open(a.out, 'w').write('\n'.join(LOG) + '\n')
    sys.exit(bool(BAD))


if __name__ == '__main__':
    main()
