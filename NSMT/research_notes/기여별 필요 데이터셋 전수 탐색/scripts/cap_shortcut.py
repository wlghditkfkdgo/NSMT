"""Order-free shortcut check for the causal CAP label: count of A-phase onsets in a fixed past window."""
import sys, os, glob, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cap_diag import parse, capm

def best_thr_acc(xs, ys):
    # best accuracy of rule y = (x >= t) or (x < t)
    best = 0
    for t in sorted(set(xs)) + [max(xs)+1]:
        a = sum(1 for x, y in zip(xs, ys) if (x >= t) == bool(y)) / len(xs)
        best = max(best, a, 1-a)
    return best

def main(d):
    rows = []  # (rec, label, crit, {W: count_onsets_in_window}, last_gap, sum_last3)
    for p in sorted(glob.glob(os.path.join(d, '*.txt'))):
        rec = os.path.basename(p)[:-4]
        A = sorted([(t, du) for t, e, du, s in parse(p) if e.startswith('MCAP-A')])
        A = [a for i, a in enumerate(A) if i == 0 or a != A[i-1]]
        sA = [a[0] for a in A]; dA = [a[1] for a in A]
        gaps, mem = capm(sA, dA)
        for i in range(3, len(sA)):
            g1, g2, g3 = gaps[i-3], gaps[i-2], gaps[i-1]
            lab = int(g2 < 60 and g3 < 60)
            crit = g3 < 60 and ((g1 < 60) != (g2 < 60))
            cnt = {W: sum(1 for j in range(max(0, i-20), i) if sA[j] >= sA[i]-W) for W in (60, 90, 120, 150, 180)}
            rows.append((rec, lab, crit, cnt, g3, g1+g2+g3, mem[i]))
    for name, sub in (('all A_i (i>=3)', rows), ('order-critical', [r for r in rows if r[2]])):
        ys = [r[1] for r in sub]
        print(name, 'n', len(sub), 'pos rate %.3f' % (sum(ys)/len(ys)))
        for W in (60, 90, 120, 150, 180):
            print('   count onsets in last %ds: best-threshold acc %.3f' % (W, best_thr_acc([r[3][W] for r in sub], ys)))
        print('   last gap alone: %.3f' % best_thr_acc([round(r[4]) for r in sub], ys))
        print('   sum of last 3 gaps alone: %.3f' % best_thr_acc([round(r[5]) for r in sub], ys))
    # official offline label vs causal label agreement
    print('official member vs causal label agreement (i>=3): %.3f' % (sum(1 for r in rows if r[6] == r[1]) / len(rows)))

main(sys.argv[1])
