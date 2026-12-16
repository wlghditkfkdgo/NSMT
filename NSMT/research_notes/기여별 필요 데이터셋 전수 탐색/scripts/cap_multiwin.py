"""Order-free multi-window (nested) counts and single/multi exponential traces of A-phase onsets as
shortcuts for the causal CAP label; record-grouped 2-fold CV of a lookup-table (cell majority) rule."""
import sys, os, glob, collections, math, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cap_diag import parse, capm

def feats(sA, i, wins):
    return tuple(sum(1 for j in range(max(0, i-30), i) if sA[j] >= sA[i]-W) for W in wins)

def ewm(sA, i, tau, q=0.25):
    v = sum(math.exp(-(sA[i]-sA[j])/tau) for j in range(max(0, i-30), i))
    return round(v/q)

def cv_acc(rows, keyf, seed=0):
    recs = sorted(set(r[0] for r in rows)); random.Random(seed).shuffle(recs)
    folds = [set(recs[::2]), set(recs[1::2])]
    tot = 0; cor = 0
    for k in (0, 1):
        tr = [r for r in rows if r[0] not in folds[k]]; te = [r for r in rows if r[0] in folds[k]]
        c = collections.defaultdict(lambda: [0, 0]); g = [0, 0]
        for r in tr: c[keyf(r)][r[1]] += 1; g[r[1]] += 1
        maj = 1 if g[1] >= g[0] else 0
        for r in te:
            cc = c.get(keyf(r)); p = (1 if cc[1] >= cc[0] else 0) if cc else maj
            cor += (p == r[1]); tot += 1
    return cor/tot

rows = []
for p in sorted(glob.glob(os.path.join(sys.argv[1], '*.txt'))):
    rec = os.path.basename(p)[:-4]
    A = sorted([(t, du) for t, e, du, s in parse(p) if e.startswith('MCAP-A')])
    A = [a for i, a in enumerate(A) if i == 0 or a != A[i-1]]
    sA = [a[0] for a in A]; dA = [a[1] for a in A]
    gaps, mem = capm(sA, dA)
    for i in range(3, len(sA)):
        g1, g2, g3 = gaps[i-3], gaps[i-2], gaps[i-1]
        lab = int(g2 < 60 and g3 < 60); crit = g3 < 60 and ((g1 < 60) != (g2 < 60))
        f = {'w90': feats(sA, i, (90,)), 'nest': feats(sA, i, (30, 60, 90, 120, 180)),
             'e1': (ewm(sA, i, 45.0),), 'e4': tuple(ewm(sA, i, t) for t in (10.0, 20.0, 45.0, 90.0)),
             'gapsexact': (int(g2 < 60), int(g3 < 60))}
        rows.append((rec, lab, crit, f))
for name, sub in (('all', rows), ('order-critical', [r for r in rows if r[2]])):
    print(name, len(sub))
    for k in ('w90', 'nest', 'e1', 'e4', 'gapsexact'):
        print('   %-10s record-grouped 2-fold CV acc %.3f' % (k, cv_acc(sub, lambda r, k=k: r[3][k])))
