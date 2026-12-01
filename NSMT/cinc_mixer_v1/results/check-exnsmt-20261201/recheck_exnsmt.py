"""Independent recheck of summary_exnsmt.json (2026-12-01, exp/f-lif-pop-v3; copy of check-exorder-20261201/recheck_exorder.py for the
NSMT-settings rerun, suite flif-v1-fc-exchange-nsmt, one lr 5e-4, tags *_nsmt, 48 rows, no R1): re-reads raw.txt and the order JSONs without importing
the summarizer, recomputes the lr selection, every comparison (R, pair counts, verdicts, mean differences, energy ratio, adoption),
the order verdicts, D2 and the claim, and compares with the summary (1e-9). Prints PASS / FAIL lines and ALL CHECKS PASSED; exit 2 on
any FAIL.  usage (from cinc_mixer_v1/): python -B results/check-exnsmt-20261201/recheck_exnsmt.py [--res_root <dir>] [--out_dir <dir>]
"""
import argparse
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--res_root', default=os.path.join(os.path.dirname(os.path.dirname(HERE)), 'results'))
ap.add_argument('--out_dir', default=HERE)
a = ap.parse_args()
S = json.load(open(os.path.join(a.out_dir, 'summary_exnsmt.json')))
F = []


def check(ok, m):
    print(('PASS ' if ok else 'FAIL ') + m)
    if not ok:
        F.append(m)


m = statistics.fmean
rows = [dict(t.split('=', 1) for t in l.split()[1:] if '=' in t) for l in open(os.path.join(a.res_root, S['suite'], 'raw.txt')) if l.startswith('RESULT')]
check(len(rows) == 48 and len({(r['tag'], r['pl'], r['seed']) for r in rows}) == 48, f'{len(rows)} distinct rows (want 48)')
check({r['sha'] for r in rows} == {S['sha']}, f'one sha {S["sha"]}')
X = {(r['tag'], r['pl'], r['seed']): r for r in rows}
SUF = {'base': 'spkmx_lif_muxlin_iand_lr{}_L2_nsmt', 'memoryless': 'spkmx_lif_muxlin_iand_lr{}_L2_tmoff_nsmt', 'sfde': 'spk_ssa_lr{}_L2_nalif_nsmt',
       'sfde_pe0': 'spk_ssa_lr{}_L2_nalif_pe0_nsmt'}
LRS, PLS, SEEDS = ['0.0005'], ['96', '192', '336', '720'], ['42', '7', '2026']
g = lambda arm, lr, pl, s, k: float(X[(SUF[arm].format(lr), pl, s)][k])
sel = {}
for arm in SUF:
    sc = []
    for lr in LRS:
        sc.append((m([m([g(arm, lr, pl, s, 'val_loss_best') for s in SEEDS]) / min(m([g(arm, l2, pl, s, 'val_loss_best') for s in SEEDS]) for l2 in LRS) for pl in PLS]),
                   m([g(arm, lr, pl, s, 'syn_energy_uJ') for pl in PLS for s in SEEDS]), float(lr), lr))
    best = min(x[0] for x in sc)
    sel[arm] = sorted([x for x in sc if abs(x[0] - best) <= 1e-12], key=lambda x: (x[1], x[2]))[0][3]
check({k: v[0] for k, v in S['selected'].items()} == sel, f'lr selection {sel}')


def cmp_(A, la, B, lb):
    o = {}
    for k in ('mse', 'mae'):
        p = [[100 * (g(A, la, pl, s, k) - g(B, lb, pl, s, k)) / g(B, lb, pl, s, k) for s in SEEDS] for pl in PLS]
        R = m([m(x) for x in p]); fl = [t for x in p for t in x]
        lo, hi = sum(t < 0 for t in fl), sum(t > 0 for t in fl)
        d = m([m([g(A, la, pl, s, k) for s in SEEDS]) - m([g(B, lb, pl, s, k) for s in SEEDS]) for pl in PLS])
        o[k] = (R, lo, hi, 'A better' if R <= -1 and lo >= 8 else ('A worse' if R >= 1 and hi >= 8 else 'no clear difference'), d)
    e = m([m([g(A, la, pl, s, 'syn_energy_uJ') for s in SEEDS]) / m([g(B, lb, pl, s, 'syn_energy_uJ') for s in SEEDS]) for pl in PLS])
    return o, e, (-o['mse'][4] >= 0.001 and -o['mae'][4] >= 0.001 and e <= 1.5)


W = {'C1 base vs memoryless': ('base', sel['base'], 'memoryless', sel['memoryless']), 'C2 base vs sfde_pe0': ('base', sel['base'], 'sfde_pe0', sel['sfde_pe0']),
     'C3 base vs sfde': ('base', sel['base'], 'sfde', sel['sfde']), 'C4 sfde vs sfde_pe0': ('sfde', sel['sfde'], 'sfde_pe0', sel['sfde_pe0'])}
check(sorted(W) == sorted(S['comparisons']), 'comparison set')
for k, args in W.items():
    o, e, ad = cmp_(*args)
    c = S['comparisons'][k]
    ok = all(abs(o[t][0] - c[t]['R_pct']) < 1e-9 and o[t][1] == c[t]['lower'] and o[t][2] == c[t]['higher'] and o[t][3] == c[t]['verdict']
             and abs(o[t][4] - c[t]['d_mean']) < 1e-9 for t in ('mse', 'mae')) and abs(e - c['energy']) < 1e-9 and ad == c['adoption']
    check(ok, f'{k}: MSE R {o["mse"][0]:+.4f} {o["mse"][3]}, energy {e:.4f}, adoption {ad}')
O = {}
for arm in SUF:
    j = json.load(open(os.path.join(a.out_dir, f'order_{arm}.json')))
    check(j['tag'] == SUF[arm].format(sel[arm]) and len(j['runs']) == 12, f'order_{arm}.json tag / 12 runs')
    O[arm] = {(x['pl'], x['seed']): x for x in j['runs']}
    check(all(abs(O[arm][(pl, s)]['mse'] - g(arm, sel[arm], pl, s, 'mse')) <= 1e-5 * g(arm, sel[arm], pl, s, 'mse') for pl in PLS for s in SEEDS),
          f'order_{arm}: unshuffled MSE = logged')
    for var in ('mixer', 'head', 'full'):
        R = m([m([O[arm][(pl, s)][var]['d_mse_pct'] for s in SEEDS]) for pl in PLS])
        hi = sum(O[arm][(pl, s)][var]['d_mse_pct'] > 0 for pl in PLS for s in SEEDS)
        o = S['order'][f'{arm}_{var}']
        check(abs(R - o['R_pct']) < 1e-9 and hi == o['runs_higher'] and o['verdict'] == ('order used' if R >= 1 and hi >= 8 else 'no evidence'),
              f'order {arm} {var}: R {R:+.4f}, higher {hi}, {o["verdict"]}')
D = [O['base'][(pl, s)]['mixer']['d_mse_pct'] - O['sfde'][(pl, s)]['mixer']['d_mse_pct'] for pl in PLS for s in SEEDS]
v = 'muxlin depends more' if m(D) >= 1 and sum(t > 0 for t in D) >= 8 else ('SF-de depends more' if m(D) <= -1 and sum(t < 0 for t in D) >= 8 else 'no difference')
check(abs(m(D) - S['D2']['mean_D']) < 1e-9 and v == S['D2']['verdict'], f'D2 {m(D):+.4f} {v}')
d1 = S['order']['base_mixer']['verdict']
cl = ('supported with accuracy' if d1 == 'order used' and cmp_('base', sel['base'], 'memoryless', sel['memoryless'])[2]
      else ('supported by mechanism only' if d1 == 'order used' and v == 'muxlin depends more' else 'not supported'))
check(cl == S['claim'] and d1 == S['D1'], f'claim {cl}')
print('ALL CHECKS PASSED' if not F else f'{len(F)} CHECK(S) FAILED')
sys.exit(2 if F else 0)
