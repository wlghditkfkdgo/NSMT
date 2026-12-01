"""Independent re-check of the Sleep-EDF (가) and ETT token-mean head (나) summaries (2026-12-01, exp/f-lif-pop-v3; PROJECT_LOG
pre-registration "Sleep-EDF SpkMixer order test (가) + ETT token-mean head (나)"; no training, CPU). Written separately from the
summarizers (no shared code): re-reads raw.txt, every run directory and the order JSONs, recomputes the selection, the main
comparisons, D1 / D2 and the claims, and compares them with summary_sleepspk.json / summary_etthmean.json.
  per run: final+result.csv equals the RESULT values; model_state/config.pt carries the arm's flags (dataset, fold / horizon, lr,
  head, readout, token step, memory, shuffle, position bias, the NSMT script sizes); best_epoch.txt equals best_epoch_val (Sleep);
  every run directory is distinct; one sha.
usage (from cinc_mixer_v1/): python -B results/check-sleephm-20261201/recheck_sleephm.py
"""
import csv
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
C = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(C, 'results')
fails, passes = [], 0


def check(cond, msg):
    global passes
    if cond:
        passes += 1
        print('PASS ' + msg)
    else:
        fails.append(msg)
        print('FAIL ' + msg)


def rows_of(suite):
    L = open(os.path.join(RES, suite, 'raw.txt')).read().splitlines()
    return [dict(t.split('=', 1) for t in l.split()[1:] if '=' in t) for l in L if l.startswith('RESULT')], sum(l.startswith('SKIP') for l in L)


def avg(x):
    return sum(x) / len(x)


# =========================================================================================== Sleep
R, nskip = rows_of('flif-v1-sleep-spk')
check(len(R) == 50 and nskip == 0, f'Sleep 50 RESULT rows, 0 SKIP ({len(R)}, {nskip})')
check(len({r['dir'] for r in R}) == 50, 'Sleep 50 distinct run directories')
shas = {r['sha'] for r in R}
SPK = dict(model='spkMixer', mixer='lif', mixer_comb='muxlin', connect_f='IAND')
SSA = dict(model='myModel', hippo_ssa=True, neuron_all='lif')
WANT = {'base': dict(SPK, token_memory='on', ctx_shuffle=False), 'memoryless': dict(SPK, token_memory='off', ctx_shuffle=False),
        'cshuf': dict(SPK, token_memory='on', ctx_shuffle=True), 'sfde': dict(SSA, ssa_pe=1, ctx_shuffle=False),
        'sfde_pe0': dict(SSA, ssa_pe=0, ctx_shuffle=False)}
COMMON = dict(data='SLEEPEDF', ctx_epochs=16, token_step=1, cls_read='last', patch_size=1, epoch=30, batch_size=64, embed_dim=384,
              num_heads=8, time_num_layers=2, num_layers=1, hippo_T=4, weight_decay=1e-4, max_lr=0.005, scheduler='cosine', seed=42)
bad_csv, bad_cfg, bad_be = [], [], []
V = {}
for r in R:
    d = r['dir']
    b = next(csv.DictReader(open(os.path.join(d, 'log', 'final+result.csv'))))
    if any(b[k] != r[k] for k in ('macro_f1', 'acc', 'syn_energy_uJ', 'f1_0', 'f1_4')):
        bad_csv.append(d)
    c = torch.load(os.path.join(d, 'model_state', 'config.pt'), map_location='cpu')
    want = dict(COMMON, **WANT[r['arm']], fold=int(r['fold']), lr=float(r['lr']))
    diff = {k: (c.get(k), v) for k, v in want.items() if c.get(k) != v}
    if diff:
        bad_cfg.append((r['tag'], r['fold'], diff))
    be = open(os.path.join(d, 'log', 'best_epoch.txt')).read().split()
    if f'{be[0]}:{be[1]}' != r['best_epoch_val']:
        bad_be.append(d)
    V[(r['arm'], r['lr'], r['fold'])] = (float(r['macro_f1']), float(be[1]), float(r['syn_energy_uJ']))
check(not bad_csv, f'Sleep final+result.csv = RESULT values ({len(bad_csv)} differ)')
check(not bad_cfg, f'Sleep config.pt flags as the arm ({bad_cfg[:2]})')
check(not bad_be, f'Sleep best_epoch.txt = best_epoch_val ({len(bad_be)} differ)')
S = json.load(open(os.path.join(HERE, 'summary_sleepspk.json')))
check(shas == {S['sha']}, f'Sleep one sha = summary sha {sorted(shas)}')
ARMS = ['base', 'memoryless', 'cshuf', 'sfde', 'sfde_pe0']
F = ['0', '1', '2', '3', '4']
sel = {}
for arm in ARMS:
    v1 = avg([V[(arm, '0.001', f)][1] for f in F]); v3 = avg([V[(arm, '0.003', f)][1] for f in F])
    if abs(v1 - v3) <= 1e-12:
        e1 = avg([V[(arm, '0.001', f)][2] for f in F]); e3 = avg([V[(arm, '0.003', f)][2] for f in F])
        sel[arm] = '0.001' if e1 <= e3 else '0.003'
    else:
        sel[arm] = '0.001' if v1 > v3 else '0.003'
check(sel == {k: v[0] for k, v in S['selected'].items()}, f'Sleep lr selection recomputed {sel}')


def cmp_sleep(A, B):
    d = [100 * (V[(A, sel[A], f)][0] - V[(B, sel[B], f)][0]) for f in F]
    m = avg(d); p = sum(x > 0 for x in d); n = sum(x < 0 for x in d)
    v = 'A better' if (m >= 1 and p >= 4) else 'A worse' if (m <= -1 and n >= 4) else 'no clear difference'
    e = avg([V[(A, sel[A], f)][2] for f in F]) / avg([V[(B, sel[B], f)][2] for f in F])
    return m, v, (m >= 0.1 and e <= 1.5)


for k, A, B in (('C1 base vs memoryless', 'base', 'memoryless'), ('C2 base vs cshuf', 'base', 'cshuf'), ('C3 base vs sfde', 'base', 'sfde'),
                ('C4 base vs sfde_pe0', 'base', 'sfde_pe0'), ('C5 sfde vs sfde_pe0', 'sfde', 'sfde_pe0')):
    m, v, ad = cmp_sleep(A, B)
    s = S['comparisons'][k]
    check(abs(m - s['mean']) < 1e-9 and v == s['verdict'] and ad == s['adoption'], f'Sleep {k}: {m:+.3f} %p, {v}, adoption {ad}')
rho = {}
for arm in ('base', 'memoryless', 'sfde', 'sfde_pe0'):
    j = json.load(open(os.path.join(HERE, f'order_{arm}.json')))
    by = {x['fold']: x for x in j['runs']}
    check(sorted(by) == F and j['tag'] == f'sl_{arm}_lr{sel[arm]}', f'Sleep order_{arm}.json folds / tag')
    check(all(abs(by[f]['macro_f1'] - V[(arm, sel[arm], f)][0]) <= 1e-6 for f in F), f'Sleep order_{arm}: unshuffled = logged')
    rho[arm] = [-100 * (avg(by[f]['shuffled']) - by[f]['macro_f1']) for f in F]
m = avg(rho['base']); dr = sum(x > 0 for x in rho['base'])
d1 = 'order used' if (m >= 1 and dr >= 4) else 'no evidence'
check(d1 == S['D1'], f'Sleep D1 {d1} (rho {m:+.3f} %p, {dr}/5 drop)')
D = [rho['base'][i] - rho['sfde'][i] for i in range(5)]
mD = avg(D)
d2 = 'SpkMixer depends more' if (mD >= 1 and sum(x > 0 for x in D) >= 4) else 'SF-de depends more' if (mD <= -1 and sum(x < 0 for x in D) >= 4) else 'no difference'
check(d2 == S['D2']['verdict'] and abs(mD - S['D2']['mean']) < 1e-9, f'Sleep D2 {d2} ({mD:+.3f} %p)')
c2 = cmp_sleep('base', 'cshuf')[2]
claim = 'supported with accuracy' if (d1 == 'order used' and c2) else 'supported by mechanism only' if d1 == 'order used' else 'not supported'
check(claim == S['claim'], f'Sleep claim {claim}')

# =========================================================================================== ETT
R, nskip = rows_of('flif-v1-ett-hmean')
check(len(R) == 96 and nskip == 0, f'ETT 96 RESULT rows, 0 SKIP ({len(R)}, {nskip})')
check(len({r['dir'] for r in R}) == 96, 'ETT 96 distinct run directories')
E = json.load(open(os.path.join(HERE, 'summary_etthmean.json')))
check({r['sha'] for r in R} == {E['sha']} and {E['sha']} == {S['sha']}, 'ETT one sha = Sleep sha = summary sha')
SIZE = {'ETTh1': dict(lr=0.0005, embed_dim=32, num_heads=2, keep_ratio=0.25, alpha=0.8),
        'ETTm1': dict(lr=0.001, embed_dim=64, num_heads=8, keep_ratio=0.2, alpha=0.5)}


def arm_of(tag):
    if tag.startswith('spkmx_lif_muxlin_iand'):
        return 'memoryless' if '_tmoff' in tag else 'base'
    return 'sfde_pe0' if '_pe0' in tag else 'sfde'


bad_csv, bad_cfg = [], []
W = {}
for r in R:
    d = r['dir']
    b = next(csv.DictReader(open(os.path.join(d, 'log', 'final+result.csv'))))
    if any(b[k] != r[k] for k in ('mse', 'mae', 'syn_energy_uJ', 'val_loss_best')):
        bad_csv.append(d)
    c = torch.load(os.path.join(d, 'model_state', 'config.pt'), map_location='cpu')
    arm = arm_of(r['tag']); head = 'mean' if r['tag'].endswith('_hmean') else 'flat'
    want = dict(SIZE[r['ds']], data=r['ds'], pred_len=int(r['pl']), patch_size=8, mlp_ratios=1.0, time_num_layers=2, num_layers=1,
                patience=3, epoch=50, batch_size=64, fc_head=head, seed=int(r['seed']))
    want.update(dict(model='spkMixer', mixer_comb='muxlin', connect_f='IAND', token_memory='off' if arm == 'memoryless' else 'on')
                if arm in ('base', 'memoryless') else dict(model='myModel', hippo_ssa=True, neuron_all='lif', ssa_pe=0 if arm == 'sfde_pe0' else 1))
    diff = {k: (c.get(k), v) for k, v in want.items() if c.get(k) != v}
    if diff:
        bad_cfg.append((r['tag'], r['ds'], r['pl'], r['seed'], diff))
    W[(arm, head, r['ds'], r['pl'], r['seed'])] = (float(r['mse']), float(r['mae']), float(r['syn_energy_uJ']))
check(not bad_csv, f'ETT final+result.csv = RESULT values ({len(bad_csv)} differ)')
check(not bad_cfg, f'ETT config.pt flags as the arm / head / NSMT script ({bad_cfg[:2]})')
check(len(W) == 96, 'ETT 96 distinct (arm, head, dataset, H, seed)')
CELLS = [('ETTh1', '96'), ('ETTh1', '720'), ('ETTm1', '96'), ('ETTm1', '720')]
SE = ['42', '7', '2026']


def cmp_ett(A, ha, B, hb):
    out = []
    for i in (0, 1):
        cells = [avg([100 * (W[(A, ha, ds, pl, s)][i] / W[(B, hb, ds, pl, s)][i] - 1) for s in SE]) for ds, pl in CELLS]
        pairs = [W[(A, ha, ds, pl, s)][i] - W[(B, hb, ds, pl, s)][i] for ds, pl in CELLS for s in SE]
        Rr = avg(cells); lo = sum(x < 0 for x in pairs); hi = sum(x > 0 for x in pairs)
        out.append((Rr, 'A better' if (Rr <= -1 and lo >= 8) else 'A worse' if (Rr >= 1 and hi >= 8) else 'no clear difference',
                    avg([avg([W[(A, ha, ds, pl, s)][i] for s in SE]) - avg([W[(B, hb, ds, pl, s)][i] for s in SE]) for ds, pl in CELLS])))
    e = avg([avg([W[(A, ha, ds, pl, s)][2] for s in SE]) / avg([W[(B, hb, ds, pl, s)][2] for s in SE]) for ds, pl in CELLS])
    return out, (-out[0][2] >= 0.001 and -out[1][2] >= 0.001 and e <= 1.5)


ok_all = True
for h, lab in (('mean', 'M'), ('flat', 'F')):
    for i, (A, B) in enumerate((('base', 'memoryless'), ('base', 'sfde_pe0'), ('base', 'sfde'), ('sfde', 'sfde_pe0'))):
        k = f'{lab}{i + 1} {A} vs {B} ({h} head)'
        (mse, mae), ad = cmp_ett(A, h, B, h)
        s = E['comparisons'][k]
        good = abs(mse[0] - s['mse']['R_pct']) < 1e-9 and mse[1] == s['mse']['verdict'] and mae[1] == s['mae']['verdict'] and ad == s['adoption']
        ok_all &= good
        print(f'  {k}: MSE R {mse[0]:+.3f} % {mse[1]}, MAE {mae[1]}, adoption {ad} {"" if good else "<- differs"}')
check(ok_all, 'ETT 8 head-wise comparisons recomputed (R, verdicts, adoption)')
OJ = {}
for arm in ('base', 'memoryless', 'sfde', 'sfde_pe0'):
    for h in ('flat', 'mean'):
        j = json.load(open(os.path.join(HERE, f'order_{arm}_{h}.json')))
        by = {(x['ds'], x['pl'], x['seed']): x for x in j['runs']}
        good = len(by) == 12 and all(x.get('fc_head') == h and abs(x['mse'] - W[(arm, h, *k)][0]) <= 1e-5 * W[(arm, h, *k)][0] for k, x in by.items())
        check(good, f'ETT order_{arm}_{h}.json: 12 runs, head {h}, unshuffled = logged')
        OJ[(arm, h)] = by
dm = [OJ[('base', 'mean')][(ds, pl, s)]['mixer']['d_mse_pct'] for ds, pl in CELLS for s in SE]
Rm = avg([avg(dm[i * 3:(i + 1) * 3]) for i in range(4)])
d1 = 'order used' if (Rm >= 1 and sum(x > 0 for x in dm) >= 8) else 'no evidence'
check(d1 == E['D1'], f'ETT D1 {d1} (R {Rm:+.3f} %)')
D = [OJ[('base', 'mean')][(ds, pl, s)]['mixer']['d_mse_pct'] - OJ[('sfde', 'mean')][(ds, pl, s)]['mixer']['d_mse_pct'] for ds, pl in CELLS for s in SE]
mD = avg(D)
d2 = 'SpkMixer depends more' if (mD >= 1 and sum(x > 0 for x in D) >= 8) else 'SF-de depends more' if (mD <= -1 and sum(x < 0 for x in D) >= 8) else 'no difference'
check(d2 == E['D2']['verdict'], f'ETT D2 {d2} ({mD:+.3f} %p)')
m1 = cmp_ett('base', 'mean', 'memoryless', 'mean')[1]
claim = 'supported with accuracy' if (d1 == 'order used' and m1) else 'supported by mechanism only' if d1 == 'order used' else 'not supported'
check(claim == E['claim'], f'ETT claim {claim}')
hm = max(abs(OJ[(arm, 'mean')][k]['head']['d_mse_pct']) for arm in ('base', 'memoryless', 'sfde', 'sfde_pe0') for k in OJ[(arm, 'mean')])
check(hm <= 1e-3, f'ETT mean head: head-input shuffle changes MSE by at most {hm:.2e} % (order-blind head)')
print(f'{passes} passed, {len(fails)} failed')
print('ALL CHECKS PASSED' if not fails else 'SOME CHECKS FAILED')
sys.exit(0 if not fails else 2)
