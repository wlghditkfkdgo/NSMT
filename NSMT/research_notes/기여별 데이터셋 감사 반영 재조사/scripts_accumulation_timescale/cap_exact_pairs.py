"""Stage-0 (training-free annotation diagnostic) re-check for CAP Sleep DB, audit AB item 6.

Self-contained (no imports from the data directory). Run as:
    python3 -I cap_exact_pairs.py <dir with the 108 CAP *.txt scoring files>

What it does
1. Re-implements the CAP.m rule exactly as the earlier cap_diag.py did (gap = next A onset - (A onset + A duration);
   link if gap < 60 s; official membership if >= 2 consecutive links) and the derived causal label
   T2(i) = gaps[i-2] < 60 and gaps[i-1] < 60.
2. Order-critical subset: g3 < 60 and exactly one of (g1, g2) < 60, with (g1, g2, g3) = gaps[i-3], gaps[i-2], gaps[i-1].
   Swapping g1 and g2 keeps the gap multiset, the sum and the last gap but flips T2. (Swapping g2 and g3, the two
   label-defining gaps, would NOT flip the label because the rule is a symmetric AND.)
3. Matched swapped pairs: positive t, negative u with |u1-t2|<=tol, |u2-t1|<=tol, |u3-t3|<=tol.
   (a) the earlier bucket method (round(x/tol) +- 1 neighbour buckets), which can miss in-tolerance pairs
       (e.g. tol 2: values 1 and 3 round to buckets 0 and 2);
   (b) exact exhaustive range search;
   plus distinct positives / negatives with >= 1 match and a maximum one-to-one matching (no instance reuse).
4. Shortcut predictors evaluated with the SAME record-grouped 2-fold split and the SAME metric (accuracy and
   balanced accuracy), all fitted on training-fold labels only: scalar features use a threshold+direction fitted on
   the training fold; tuple features use a lookup table (cell majority, fallback = training majority).
   Repeated over 20 random record-to-fold assignments (seed 0 = the earlier split).
"""
import sys, os, glob, math, random, collections
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


def parse(path):
    lines = open(path, encoding='latin-1').read().splitlines()
    hi = next(i for i, l in enumerate(lines) if l.startswith('Sleep Stage'))
    hdr = lines[hi].split('\t')
    ti = next(i for i, h in enumerate(hdr) if h.startswith('Time'))
    ei = hdr.index('Event'); di = next(i for i, h in enumerate(hdr) if h.startswith('Duration'))
    ev = []; day = 0; prev = None
    for l in lines[hi + 1:]:
        f = l.split('\t')
        if len(f) <= max(ti, ei, di):
            continue
        try:
            hh, mm, ss = [int(x) for x in f[ti].replace('.', ':').split(':')[:3]]
            dur = float(f[di])
        except Exception:
            continue
        t = hh * 3600 + mm * 60 + ss
        if prev is not None and t + day * 86400 < prev - 6 * 3600:
            day += 1
        tt = t + day * 86400; prev = tt
        ev.append((tt, f[ei].strip(), dur))
    return ev


def capm(startA, durA):
    n = len(startA)
    gaps = [startA[i + 1] - (startA[i] + durA[i]) for i in range(n - 1)]
    member = [0] * n
    k = 0
    while k < len(gaps):
        if gaps[k] < 60:
            j = k
            while j < len(gaps) and gaps[j] < 60:
                j += 1
            if j - k >= 2:
                for a in range(k, j + 1):
                    member[a] = 1
            k = j
        else:
            k += 1
    return gaps, member


def load(d):
    rows = []  # dict per A_i, i >= 3
    for p in sorted(glob.glob(os.path.join(d, '*.txt'))):
        rec = os.path.basename(p)[:-4]
        A = sorted([(t, du) for t, e, du in parse(p) if e.startswith('MCAP-A')])
        A = [a for i, a in enumerate(A) if i == 0 or a != A[i - 1]]
        if len(A) < 4:
            continue
        sA = [a[0] for a in A]; dA = [a[1] for a in A]
        gaps, mem = capm(sA, dA)
        for i in range(3, len(sA)):
            g1, g2, g3 = gaps[i - 3], gaps[i - 2], gaps[i - 1]
            lab = int(g2 < 60 and g3 < 60)
            crit = (g3 < 60) and ((g1 < 60) != (g2 < 60))
            cnt = tuple(sum(1 for j in range(max(0, i - 30), i) if sA[j] >= sA[i] - W) for W in (30, 60, 90, 120, 180))
            tr = {tau: sum(math.exp(-(sA[i] - sA[j]) / tau) for j in range(max(0, i - 30), i)) for tau in (10.0, 20.0, 45.0, 90.0)}
            rows.append(dict(rec=rec, g=(g1, g2, g3), lab=lab, crit=crit, mem=mem[i], cnt=cnt, tr=tr))
    return rows


def bucket_pairs(pos, neg, tol):
    b = collections.defaultdict(list)
    for k, u in enumerate(neg):
        b[(round(u['g'][0] / tol), round(u['g'][1] / tol), round(u['g'][2] / tol))].append(k)
    n = 0; cross = 0
    for t in pos:
        g1, g2, g3 = t['g']
        for d1 in (-1, 0, 1):
            for d2 in (-1, 0, 1):
                for d3 in (-1, 0, 1):
                    for k in b.get((round(g2 / tol) + d1, round(g1 / tol) + d2, round(g3 / tol) + d3), []):
                        u = neg[k]['g']
                        if abs(u[0] - g2) <= tol and abs(u[1] - g1) <= tol and abs(u[2] - g3) <= tol:
                            n += 1; cross += (neg[k]['rec'] != t['rec'])
    return n, cross


def exact_pairs(pos, neg, tol):
    P = np.array([t['g'] for t in pos], dtype=float); N = np.array([u['g'] for u in neg], dtype=float)
    prec = np.array([t['rec'] for t in pos]); nrec = np.array([u['rec'] for u in neg])
    rows_i, cols_j = [], []
    for i in range(len(P)):
        m = (np.abs(N[:, 0] - P[i, 1]) <= tol) & (np.abs(N[:, 1] - P[i, 0]) <= tol) & (np.abs(N[:, 2] - P[i, 2]) <= tol)
        js = np.nonzero(m)[0]
        rows_i.extend([i] * len(js)); cols_j.extend(js.tolist())
    rows_i = np.array(rows_i, dtype=int); cols_j = np.array(cols_j, dtype=int)
    cross_mask = prec[rows_i] != nrec[cols_j] if len(rows_i) else np.array([], dtype=bool)
    out = dict(pairs=len(rows_i), cross=int(cross_mask.sum()),
               pos_matched=len(set(rows_i.tolist())), neg_matched=len(set(cols_j.tolist())))

    def mm(ri, cj):
        if len(ri) == 0:
            return 0
        G = csr_matrix((np.ones(len(ri)), (ri, cj)), shape=(len(P), len(N)))
        match = maximum_bipartite_matching(G, perm_type='column')
        return int((match >= 0).sum())
    out['one_to_one'] = mm(rows_i, cols_j)
    out['one_to_one_cross'] = mm(rows_i[cross_mask], cols_j[cross_mask]) if len(rows_i) else 0
    return out


def fit_thr(xs, ys):
    """Best threshold t and direction on the training fold (exact, via cumulative counts)."""
    xs = np.asarray(xs, dtype=float); ys = np.asarray(ys, dtype=int)
    vals = np.unique(xs)
    cand = np.concatenate([[vals[0] - 1], (vals[:-1] + vals[1:]) / 2, [vals[-1] + 1]])
    order = np.argsort(xs); xs_s = xs[order]; ys_s = ys[order]
    k = np.searchsorted(xs_s, cand, side='left')          # number of samples with x < t
    cpos = np.concatenate([[0], np.cumsum(ys_s)]); n = len(xs); P = ys_s.sum()
    pos_below = cpos[k]; neg_below = k - pos_below
    acc_ge = ((P - pos_below) + neg_below) / n            # predict 1 if x >= t
    acc_lt = 1 - acc_ge                                   # predict 1 if x < t
    i1 = int(np.argmax(acc_ge)); i2 = int(np.argmax(acc_lt))
    return (cand[i1], 1) if acc_ge[i1] >= acc_lt[i2] else (cand[i2], -1)


def evaluate(sub, featname, kind, seed):
    recs = sorted(set(r['rec'] for r in sub)); random.Random(seed).shuffle(recs)
    folds = [set(recs[::2]), set(recs[1::2])]
    yt, yp = [], []
    for k in (0, 1):
        tr = [r for r in sub if r['rec'] not in folds[k]]; te = [r for r in sub if r['rec'] in folds[k]]
        if kind == 'thr':
            t, s = fit_thr([feat(r, featname) for r in tr], [r['lab'] for r in tr])
            for r in te:
                x = feat(r, featname); p = int(x >= t) if s == 1 else int(x < t)
                yt.append(r['lab']); yp.append(p)
        else:
            c = collections.defaultdict(lambda: [0, 0]); g = [0, 0]
            for r in tr:
                c[feat(r, featname)][r['lab']] += 1; g[r['lab']] += 1
            maj = 1 if g[1] >= g[0] else 0
            for r in te:
                cc = c.get(feat(r, featname)); p = (1 if cc[1] >= cc[0] else 0) if cc else maj
                yt.append(r['lab']); yp.append(p)
    yt = np.array(yt); yp = np.array(yp)
    acc = (yt == yp).mean()
    tpr = (yp[yt == 1] == 1).mean(); tnr = (yp[yt == 0] == 0).mean()
    return acc, (tpr + tnr) / 2


def feat(r, name):
    g1, g2, g3 = r['g']
    if name == 'last_gap':
        return g3
    if name == 'sum3':
        return g1 + g2 + g3
    if name == 'cnt90':
        return (r['cnt'][2],)
    if name == 'nest':
        return r['cnt']
    if name.startswith('e1_'):
        return (round(r['tr'][float(name[3:])] / 0.25),)
    if name == 'e4':
        return tuple(round(r['tr'][t] / 0.25) for t in (10.0, 20.0, 45.0, 90.0))
    if name == 'rule':
        return (int(g2 < 60), int(g3 < 60))
    raise KeyError(name)


def main(d):
    rows = load(d)
    crit = [r for r in rows if r['crit']]
    pos = [r for r in crit if r['lab'] == 1]; neg = [r for r in crit if r['lab'] == 0]
    print('A_i rows with i>=3:', len(rows), '; order-critical:', len(crit), '(pos', len(pos), 'neg', len(neg), ')')
    print('records with >=1 order-critical:', len(set(r['rec'] for r in crit)))
    for tol in (2.0, 5.0):
        nb, cb = bucket_pairs(pos, neg, tol)
        ex = exact_pairs(pos, neg, tol)
        print('tol %.0f s | bucket method: pairs %d (cross-record %d) | exact: pairs %d (cross-record %d), positives matched %d, '
              'negatives matched %d, max one-to-one matching %d (cross-record only %d)'
              % (tol, nb, cb, ex['pairs'], ex['cross'], ex['pos_matched'], ex['neg_matched'], ex['one_to_one'], ex['one_to_one_cross']))
    feats = [('last_gap', 'thr'), ('sum3', 'thr'), ('cnt90', 'lut'), ('nest', 'lut'),
             ('e1_10.0', 'lut'), ('e1_20.0', 'lut'), ('e1_45.0', 'lut'), ('e1_90.0', 'lut'), ('e4', 'lut'), ('rule', 'lut')]
    for name, sub in (('all A_i (i>=3)', rows), ('order-critical', crit)):
        print('==', name, 'n', len(sub), 'pos rate %.3f' % np.mean([r['lab'] for r in sub]))
        for f, kind in feats:
            res = [evaluate(sub, f, kind, s) for s in range(20)]
            a0, b0 = res[0]
            accs = np.array([x[0] for x in res]); bals = np.array([x[1] for x in res])
            print('   %-9s (%s) seed0 acc %.3f bal %.3f | 20 splits acc mean %.3f [min %.3f, max %.3f] bal mean %.3f'
                  % (f, kind, a0, b0, accs.mean(), accs.min(), accs.max(), bals.mean()))
    # validation-selected single trace vs four traces (inner selection on the training fold only)
    print('== single-trace tau selected on training fold (inner record-grouped 2-fold) vs four traces, order-critical')
    out = []
    for s in range(20):
        recs = sorted(set(r['rec'] for r in crit)); random.Random(s).shuffle(recs)
        folds = [set(recs[::2]), set(recs[1::2])]
        cor1 = cor4 = tot = 0
        for k in (0, 1):
            tr = [r for r in crit if r['rec'] not in folds[k]]; te = [r for r in crit if r['rec'] in folds[k]]
            best = max((evaluate(tr, 'e1_%s' % t, 'lut', 1000 + s)[0], t) for t in ('10.0', '20.0', '45.0', '90.0'))[1]
            for fname, store in (('e1_' + best, 1), ('e4', 4)):
                c = collections.defaultdict(lambda: [0, 0]); g = [0, 0]
                for r in tr:
                    c[feat(r, fname)][r['lab']] += 1; g[r['lab']] += 1
                maj = 1 if g[1] >= g[0] else 0
                for r in te:
                    cc = c.get(feat(r, fname)); p = (1 if cc[1] >= cc[0] else 0) if cc else maj
                    if store == 1:
                        cor1 += (p == r['lab'])
                    else:
                        cor4 += (p == r['lab'])
            tot += len(te)
        out.append((cor1 / tot, cor4 / tot))
    o = np.array(out)
    print('   selected single trace acc mean %.3f [%.3f, %.3f]; four traces acc mean %.3f [%.3f, %.3f]; four > single in %d/20 splits'
          % (o[:, 0].mean(), o[:, 0].min(), o[:, 0].max(), o[:, 1].mean(), o[:, 1].min(), o[:, 1].max(), int((o[:, 1] > o[:, 0]).sum())))


if __name__ == '__main__':
    main(sys.argv[1])
