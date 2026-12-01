"""POST HOC checks on the Exchange order test (2026-12-01 17:40, exp/f-lif-pop-v3; written AFTER the results were seen, so nothing
here is a pre-registered verdict). Reads raw.txt, selected.json and order_base.json; no training, no GPU.
  A  the pre-registered pair comparisons and the base mixer-shuffle change with the one outlier run left out
     (base = spkmx_lif_muxlin_iand_lr0.0005_L2, H720 seed 7: lowest validation loss of all base H720 runs, highest test MSE)
  B  the lr each arm would get if the validation score used H96 / 192 / 336 only (H720 validation = 41 windows)
  C  report only, chosen on TEST (not usable for any verdict): seed-mean test MSE of every arm at every lr
  D  report only: base vs memoryless at the same lr, for every lr (the pre-registered C1 pairs each arm at its own lr)
usage (from cinc_mixer_v1/): python -B results/check-exorder-20261201/posthoc_exorder.py > results/check-exorder-20261201/posthoc_exorder.txt
"""
import json
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'results', 'flif-v1-fc-exchange', 'raw.txt')
m = st.fmean
rows = [dict(t.split('=', 1) for t in l.split()[1:] if '=' in t) for l in open(RES) if l.startswith('RESULT')]
assert len(rows) == 192 and len({(r['tag'], r['pl'], r['seed']) for r in rows}) == 192, 'want 192 distinct rows'
X = {(r['tag'], r['pl'], r['seed']): r for r in rows}
SUF = {'base': 'spkmx_lif_muxlin_iand_lr{}_L2', 'memoryless': 'spkmx_lif_muxlin_iand_lr{}_L2_tmoff', 'sfde': 'spk_ssa_lr{}_L2_nalif',
       'sfde_pe0': 'spk_ssa_lr{}_L2_nalif_pe0'}
sel = {k: v['lr'] for k, v in json.load(open(os.path.join(HERE, 'selected.json')))['selected'].items()}
PLS, S, LRS = ['96', '192', '336', '720'], ['42', '7', '2026'], ['0.0001', '0.00025', '0.0005', '0.001']
OUT = ('720', '7')
g = lambda a, lr, pl, s, k: float(X[(SUF[a].format(lr), pl, s)][k])
o = X[(SUF['base'].format(sel['base']), *OUT)]
print(f'selected lr {sel}')
print(f'outlier: {o["tag"]} H{OUT[0]} seed {OUT[1]}: test MSE {o["mse"]}, best validation {o["val_loss_best"]} (epoch:val:epochs {o["best_epoch_val_epochs"]})')
print('A  pairs without (H720, seed 7), 11 pairs; r = 100 (base - B) / B')
for B in ('memoryless', 'sfde', 'sfde_pe0'):
    for k in ('mse', 'mae'):
        p = [100 * (g('base', sel['base'], pl, s, k) - g(B, sel[B], pl, s, k)) / g(B, sel[B], pl, s, k) for pl in PLS for s in S if (pl, s) != OUT]
        print(f'   base vs {B:10s} {k}: mean r {m(p):+.2f} %, base lower {sum(x < 0 for x in p)}/11, higher {sum(x > 0 for x in p)}/11')
O = json.load(open(os.path.join(HERE, 'order_base.json')))
d = [x['mixer']['d_mse_pct'] for x in O['runs'] if (x['pl'], x['seed']) != OUT]
print(f'   base mixer shuffle without the outlier: mean {m(d):+.2f} % MSE, lower {sum(x < 0 for x in d)}/11, range {min(d):+.2f} .. {max(d):+.2f}')
print('B  lr chosen by validation on H96 / 192 / 336 only (score = mean over H of v(lr, H) / min v)')
for a in SUF:
    sc = {lr: m([m([g(a, lr, pl, s, 'val_loss_best') for s in S]) / min(m([g(a, l2, pl, s, 'val_loss_best') for s in S]) for l2 in LRS) for pl in PLS[:3]])
          for lr in LRS}
    print(f'   {a:10s} -> {min(sc, key=sc.get)}  ' + ' / '.join(f'{v:.4f}' for v in sc.values()))
print('C  REPORT ONLY (test-chosen): seed-mean test MSE averaged over H, per lr (1e-4 / 2.5e-4 / 5e-4 / 1e-3)')
for a in SUF:
    print(f'   {a:10s} ' + ' / '.join(f'{m([m([g(a, lr, pl, s, "mse") for s in S]) for pl in PLS]):.4f}' for lr in LRS))
print('D  REPORT ONLY: base vs memoryless at the SAME lr, every lr (R = mean over H of seed-mean r, MSE; pairs base lower / 12)')
for lr in LRS:
    p = [[100 * (g('base', lr, pl, s, 'mse') - g('memoryless', lr, pl, s, 'mse')) / g('memoryless', lr, pl, s, 'mse') for s in S] for pl in PLS]
    fl = [t for x in p for t in x]
    print(f'   lr {lr:7s}: R {m([m(x) for x in p]):+.2f} % (H96 / 192 / 336 / 720 ' + ' / '.join(f'{m(x):+.2f}' for x in p)
          + f'), base lower {sum(t < 0 for t in fl)}/12')
