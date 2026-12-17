"""MODI 2026-12-17 (qa20 / E22): exploratory, not registered (computed after the results and after Codex results audit AI, to check
its post-hoc numbers with my own code). Seeds 42 / 7 / 2026 common to protocols (a) and (b).
(1) (b) last weights vs (a) best weights (= the qa18 registered values) by dataset: mean r and pair directions, per condition x horizon;
(2) seed spread (max - min) / mean by dataset: cells where (b) is larger, mean spread; (3) epochs run (a) vs (b) on the 48 common rows;
(4) (a) rows whose best validation came at a mid-epoch check (step < steps per epoch); (5) S1 pairs whose F8y and F8 best epochs differ
under (b); (6) S1 R at last weights leaving one seed out (16 pairs each); (7) S1 R swapping one side to last weights at a time.
usage: python -I -B bydataset_qa20.py <forecasting dir of the run worktree>"""
import importlib.util
import os
import statistics
import sys
from fractions import Fraction as Fr

F = sys.argv[1]
N = {('rd_pop_lif_memd', False): 'F8', ('rd_pop_lif_memd', True): 'F8y', ('spkall_lif', False): 'D8', ('spkall_lif', True): 'D8y'}
B = {}
for ln in open(os.path.join(F, 'results', 'flif-v1-ett-qa20orig', 'raw.txt')):
    if ln.startswith('RESULT '):
        d = dict(t.split('=', 1) for t in ln.split()[1:])
        B[(N[(d['cond'], d.get('sync') == '1')], d['ds'], d['pl'], d['seed'])] = d
assert len(B) == 80
spec = importlib.util.spec_from_file_location('q18', os.path.join(F, 'summarize_qa18.py'))
Q = importlib.util.module_from_spec(spec); spec.loader.exec_module(Q)
A = {}
DS = ('ETTh2', 'ETTm2')
PL = ('96', '720')
S3 = ('42', '7', '2026')
S5 = ('42', '7', '2026', '123', '1024')
CONDS = ('F8', 'F8y', 'D8', 'D8y')
for n in ('F8', 'D8'):
    for ds in DS:
        for pl in PL:
            r = Q.load_stored(f'{n}:{ds}:{pl}')
            for s in S3:
                A[(n, ds, pl, s)] = r[s]
for ln in open(os.path.join(F, 'results', 'flif-v1-ett-qa18sync', 'raw.txt')):
    if ln.startswith('RESULT '):
        d = dict(t.split('=', 1) for t in ln.split()[1:])
        A[(N[(d['cond'], True)], d['ds'], d['pl'], d['seed'])] = d
assert len(A) == 48 and all(k in A for k in ((n, ds, pl, s) for n in CONDS for ds in DS for pl in PL for s in S3))


def pct(x):
    return f'{float(100 * x):+.3f} %'


print('(1) (b) last vs (a) best, r = MSE_b / MSE_a - 1, seeds 42 / 7 / 2026')
for ds in DS:
    allr = []
    for n in CONDS:
        cells = []
        for pl in PL:
            r = [Fr(B[(n, ds, pl, s)]['last_mse']) / Fr(A[(n, ds, pl, s)]['mse']) - 1 for s in S3]
            allr += r
            cells.append(f'H{pl} {pct(sum(r) / 3)} (lower {sum(x < 0 for x in r)} / 3)')
        print(f'  {ds} {n}: ' + '; '.join(cells))
    print(f'  {ds} all: mean {pct(sum(allr) / len(allr))}, (b) lower {sum(x < 0 for x in allr)} / {len(allr)}, higher {sum(x > 0 for x in allr)}')
allr = [Fr(B[k]['last_mse']) / Fr(A[k]['mse']) - 1 for k in A]
srt = sorted(allr)
print(f'  both: (b) lower {sum(x < 0 for x in allr)} / 48, median r {pct((srt[23] + srt[24]) / 2)}')
print('(2) seed spread (max - min) / mean, seeds 42 / 7 / 2026')
for ds in DS:
    wb = 0
    sa_l, sb_l = [], []
    for n in CONDS:
        for pl in PL:
            a = [float(A[(n, ds, pl, s)]['mse']) for s in S3]
            b = [float(B[(n, ds, pl, s)]['last_mse']) for s in S3]
            ra = (max(a) - min(a)) / statistics.mean(a)
            rb = (max(b) - min(b)) / statistics.mean(b)
            wb += rb > ra
            sa_l.append(ra)
            sb_l.append(rb)
    print(f'  {ds}: (b) larger in {wb} / 8 cells; mean spread (a) {100 * statistics.mean(sa_l):.3f} % -> (b) {100 * statistics.mean(sb_l):.3f} %')
print('(3) epochs run on the 48 common rows')
ea = [int(A[k]['best_epoch_val_epochs'].split(':')[2]) for k in sorted(A)]
eb = [int(B[k]['best_epoch_val_epochs'].split(':')[2]) for k in sorted(A)]
print(f'  (a) median {statistics.median(ea)}, (b) median {statistics.median(eb)}; (b) shorter in {sum(y < x for x, y in zip(ea, eb))} / 48')
for ds in DS:
    ks = [k for k in sorted(A) if k[1] == ds]
    print(f'  {ds}: (a) median {statistics.median(int(A[k]["best_epoch_val_epochs"].split(":")[2]) for k in ks)}, '
          f'(b) median {statistics.median(int(B[k]["best_epoch_val_epochs"].split(":")[2]) for k in ks)}')
print('(4) (a) rows whose best validation is a mid-epoch check')
mid = 0
for k in sorted(A):
    p = A[k]['best_epoch_val_epochs'].split(':')
    st, tot = p[3].split('/')
    mid += int(st) < int(tot)
print(f'  {mid} / 48')
print('(5) S1 pairs (20) whose F8y and F8 best epochs differ under (b)')
diff = [(ds, pl, s) for ds in DS for pl in PL for s in S5
        if B[('F8y', ds, pl, s)]['best_epoch_val_epochs'].split(':')[0] != B[('F8', ds, pl, s)]['best_epoch_val_epochs'].split(':')[0]]
print(f'  {len(diff)} / 20: {diff}')
print('(6) S1 R at last weights leaving one seed out (16 pairs)')
for drop in S5:
    r = [Fr(B[('F8y', ds, pl, s)]['last_mse']) / Fr(B[('F8', ds, pl, s)]['last_mse']) - 1 for ds in DS for pl in PL for s in S5 if s != drop]
    print(f'  without {drop}: R {pct(sum(r) / 16)}, lower {sum(x < 0 for x in r)} / 16')
print('(7) S1 R swapping one side at a time (20 pairs)')
for fa, fb in (('mse', 'mse'), ('last_mse', 'mse'), ('mse', 'last_mse'), ('last_mse', 'last_mse')):
    r = [Fr(B[('F8y', ds, pl, s)][fa]) / Fr(B[('F8', ds, pl, s)][fb]) - 1 for ds in DS for pl in PL for s in S5]
    print(f'  F8y {fa:8s} / F8 {fb:8s}: R {pct(sum(r) / 20)}')
