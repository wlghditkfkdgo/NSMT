"""POST HOC checks on the Exchange rerun with NSMT exchange_96.sh settings (2026-12-01 19:01, exp/f-lif-pop-v3; written AFTER the
results were seen; not a verdict). No training, no GPU.
  A  the pre-registered pair comparisons without the one outlier run (base H720 seed 7: same checkpoint as in the first test,
     best validation 0.645, test MSE 1.122)
  B  order evaluation of the 24 same-checkpoint runs vs the first test (check-exorder-20261201/order_*.json; only the four arms'
     selected-lr runs exist there: base at 5e-4 is comparable, the others were selected at other lrs and are skipped)
usage (from cinc_mixer_v1/): python -B results/check-exnsmt-20261201/posthoc_exnsmt.py > results/check-exnsmt-20261201/posthoc_exnsmt.txt
"""
import json
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
C = os.path.dirname(os.path.dirname(HERE))
m = st.fmean
rows = [dict(t.split('=', 1) for t in l.split()[1:] if '=' in t) for l in open(os.path.join(C, 'results', 'flif-v1-fc-exchange-nsmt', 'raw.txt')) if l.startswith('RESULT')]
assert len(rows) == 48 and len({(r['tag'], r['pl'], r['seed']) for r in rows}) == 48
X = {(r['tag'], r['pl'], r['seed']): r for r in rows}
TAG = {'base': 'spkmx_lif_muxlin_iand_lr0.0005_L2_nsmt', 'memoryless': 'spkmx_lif_muxlin_iand_lr0.0005_L2_tmoff_nsmt',
       'sfde': 'spk_ssa_lr0.0005_L2_nalif_nsmt', 'sfde_pe0': 'spk_ssa_lr0.0005_L2_nalif_pe0_nsmt'}
PLS, S, OUT = ['96', '192', '336', '720'], ['42', '7', '2026'], ('720', '7')
g = lambda a, pl, s, k: float(X[(TAG[a], pl, s)][k])
print(f'outlier: base H720 seed 7 test MSE {g("base", *OUT, "mse")}, best epoch:val:epochs {X[(TAG["base"], *OUT)]["best_epoch_val_epochs"]}')
print('A  pairs without (H720, seed 7), 11 pairs; r = 100 (base - B) / B')
for B in ('memoryless', 'sfde', 'sfde_pe0'):
    for k in ('mse', 'mae'):
        p = [100 * (g('base', pl, s, k) - g(B, pl, s, k)) / g(B, pl, s, k) for pl in PLS for s in S if (pl, s) != OUT]
        print(f'   base vs {B:10s} {k}: mean r {m(p):+.2f} %, base lower {sum(x < 0 for x in p)}/11, higher {sum(x > 0 for x in p)}/11')
O = json.load(open(os.path.join(HERE, 'order_base.json')))
d = [x['mixer']['d_mse_pct'] for x in O['runs'] if (x['pl'], x['seed']) != OUT]
print(f'   base mixer shuffle without the outlier: mean {m(d):+.2f} % MSE, lower {sum(x < 0 for x in d)}/11, range {min(d):+.2f} .. {max(d):+.2f}')
print('B  base order evaluation on the same-checkpoint runs vs the first test (lr 5e-4 was base\'s selected lr there)')
P = {(x['pl'], x['seed']): x for x in json.load(open(os.path.join(HERE, 'predicted_stop.json'))) if x['arm'] == 'base'}
F = {(x['pl'], x['seed']): x for x in json.load(open(os.path.join(C, 'results', 'check-exorder-20261201', 'order_base.json')))['runs']}
N = {(x['pl'], x['seed']): x for x in O['runs']}
same = [k for k in P if P[k]['same_checkpoint']]
eq = [k for k in same if all(N[k][v]['mse_by_seed'] == F[k][v]['mse_by_seed'] for v in ('mixer', 'head', 'full')) and N[k]['mse'] == F[k]['mse']]
print(f'   same-checkpoint base runs {len(same)}; order-eval MSEs (none / mixer / head / full, 3 permutation seeds) identical to the first test: {len(eq)} / {len(same)}')
