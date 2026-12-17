"""MODI 2026-12-17 (qa20 / E22): exploratory readings, not registered (computed after the results).
(1) within each condition, last-weight vs best-weight test MSE of the same run; (2) runs whose best epoch is 0; (3) the single
learning-rate drop (stdout lines); (4) S1 / S4 pairs by direction; (5) per-pair S1 r at last and best weights.
usage: python -I -B extra_qa20.py <forecasting dir of the run worktree>"""
import glob
import os
import sys
from fractions import Fraction as Fr

F = sys.argv[1]
N = {('rd_pop_lif_memd', False): 'F8', ('rd_pop_lif_memd', True): 'F8y', ('spkall_lif', False): 'D8', ('spkall_lif', True): 'D8y'}
R = {}
for ln in open(os.path.join(F, 'results', 'flif-v1-ett-qa20orig', 'raw.txt')):
    if ln.startswith('RESULT '):
        d = dict(t.split('=', 1) for t in ln.split()[1:])
        R[(N[(d['cond'], d.get('sync') == '1')], d['ds'], d['pl'], d['seed'])] = d
SEEDS = ['42', '7', '2026', '123', '1024']
CELLS = [(ds, pl) for ds in ('ETTh2', 'ETTm2') for pl in ('96', '720')]
print('(1) last vs best test MSE within the same run (mean of last/best - 1; pairs = 20 runs)')
for n in ('F8', 'F8y', 'D8', 'D8y'):
    r = [Fr(R[(n, ds, pl, s)]['last_mse']) / Fr(R[(n, ds, pl, s)]['mse']) - 1 for ds, pl in CELLS for s in SEEDS]
    print(f'  {n}: {float(100 * sum(r) / 20):+.3f} %, last lower {sum(x < 0 for x in r)} / 20, higher {sum(x > 0 for x in r)}')
    for ds, pl in CELLS:
        rc = [Fr(R[(n, ds, pl, s)]['last_mse']) / Fr(R[(n, ds, pl, s)]['mse']) - 1 for s in SEEDS]
        print(f'     {ds} H{pl}: {float(100 * sum(rc) / 5):+.3f} % (last lower {sum(x < 0 for x in rc)} / 5)')
b0 = sorted(k for k, d in R.items() if d['best_epoch_val_epochs'].startswith('0:'))
print(f'(2) runs with best epoch 0 (trained 3 epochs, tested at epoch 2): {len(b0)} / 80: {b0}')
er = sorted(int(d['best_epoch_val_epochs'].split(':')[2]) for d in R.values())
print(f'    epochs run: min {er[0]}, median {(er[39] + er[40]) / 2}, max {er[-1]}')
print('(3) learning-rate lines of D8 ETTm2 H96 seed 7')
f = glob.glob(os.path.join(F, 'log', 'flif-v1-ett-qa20orig', 'ett_ETTm2_p96_spkall_lif_hwd10_pat2_seed7_*.stdout'))
assert len(f) == 1
for ln in open(f[0]):
    if ln.startswith('epoch ') or 'Early stopping' in ln:
        print('   ', ln.rstrip()[:110])
print('(4) / (5) per pair r = MSE_A / MSE_B - 1 (%), last weights | best weights')
for s_, (a, b) in (('S1', ('F8y', 'F8')), ('S4', ('F8', 'D8'))):
    for ds, pl in CELLS:
        row = []
        for q in SEEDS:
            rl = 100 * (Fr(R[(a, ds, pl, q)]['last_mse']) / Fr(R[(b, ds, pl, q)]['last_mse']) - 1)
            rb = 100 * (Fr(R[(a, ds, pl, q)]['mse']) / Fr(R[(b, ds, pl, q)]['mse']) - 1)
            row.append(f'{q} {float(rl):+.3f} | {float(rb):+.3f}')
        print(f'  {s_} {ds} H{pl}: ' + '; '.join(row))
