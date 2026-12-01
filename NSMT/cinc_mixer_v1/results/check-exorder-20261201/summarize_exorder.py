"""Exchange order test: learning-rate selection and final summary (2026-12-01, exp/f-lif-pop-v3; PROJECT_LOG "Exchange order test"
pre-registration; rules fixed here before any training row exists).

Suite flif-v1-fc-exchange: 4 arms x lr {1e-4, 2.5e-4, 5e-4, 1e-3} x H {96, 192, 336, 720} x seeds {42, 7, 2026} = 192 runs
  base        spkmx_lif_muxlin_iand_lr<lr>_L2             LIF SpkMixer (muxlin, IAND), the ETT base structure
  memoryless  spkmx_lif_muxlin_iand_lr<lr>_L2_tmoff       the same, every token-axis neuron of the mixer reset after each token
  sfde        spk_ssa_lr<lr>_L2_nalif                     SF-de (Spikformer-style SSA with relative position bias)
  sfde_pe0    spk_ssa_lr<lr>_L2_nalif_pe0                 SF-de without the position bias (order-blind body)

--stage select (after the pool; validation only): per arm, v(lr, H) = seed-mean best validation L1 (val_loss_best);
  score(lr) = mean over H of v(lr, H) / min_lr' v(lr', H); the lowest score wins; |difference| <= 1e-12 -> lower mean syops energy,
  then the smaller lr. Writes selected.json.
--stage final (after order_eval_fc.py on the selected tags of all four arms): accuracy comparisons at each arm's selected lr and the
  order verdicts. Writes summary_exorder.md / .json.

Accuracy rule (the ETT rule): per (H, seed) r = 100 (MSE_A - MSE_B) / MSE_B; R = mean over the 4 horizons of the seed-mean r;
  'A better' if R <= -1 % and >= 8 of 12 pairs lower, 'A worse' if R >= +1 % and >= 8 higher, else 'no clear difference'; MAE the same.
  Adoption bar (user 11-27): A passes vs B if the mean (over H) seed-mean MSE and MAE are both lower by >= 0.001 and the energy ratio
  (mean over H of seed-mean syops syn_energy_uJ A / B) <= 1.5.
  C1 base vs memoryless, C2 base vs sfde_pe0, C3 base vs sfde, C4 sfde vs sfde_pe0; R1 (report) base vs memoryless at base's lr.
Order rule (the 11-27 rule): per run d = % change of test MSE when the token mixer's input is shuffled (order_eval_fc.py, 3
  permutation seeds); R = mean over H of the seed-mean d; 'order used' if R >= +1 % and >= 8 of 12 runs higher, else 'no evidence'.
  D1 (main) base mixer; D2 paired D = d_base(mixer) - d_sfde(SSA) per (H, seed): 'muxlin depends more' if mean D >= +1 %p and >= 8
  larger, 'SF-de depends more' if <= -1 %p and >= 8 smaller, else 'no difference'. head / full shuffles, sfde_pe0 SSA and memoryless
  mixer shuffles are reported (the last two should be about 0: the module cannot see order).
Order claim on Exchange: 'supported with accuracy' if D1 = order used and C1 passes the adoption bar; 'supported by mechanism only'
  if D1 = order used and D2 = muxlin depends more but not the former; otherwise 'not supported'.
Fail closed (exit 2, 'STOP: ...'): any SKIP line, a missing / duplicate (arm, lr, H, seed), a non-finite or non-positive value, more
  than one sha (or not --sha), selected.json differing from the recomputation, an order JSON with a wrong tag / run set or an
  unshuffled MSE different from the logged one (relative 1e-5).
usage (from cinc_mixer_v1/): python -B results/check-exorder-20261201/summarize_exorder.py --stage select|final [--sha <sha>]
       [--res_root <dir>] [--out_dir <dir>]
"""
import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
C = os.path.dirname(os.path.dirname(HERE))
ap = argparse.ArgumentParser()
ap.add_argument('--stage', choices=['select', 'final'], required=True)
ap.add_argument('--suite', default='flif-v1-fc-exchange')
ap.add_argument('--res_root', default=os.path.join(C, 'results'))
ap.add_argument('--out_dir', default=HERE)
ap.add_argument('--sha', default=None)
a = ap.parse_args()
ARMS = {'base': ('spkmx_lif_muxlin_iand', ''), 'memoryless': ('spkmx_lif_muxlin_iand', '_tmoff'),
        'sfde': ('spk_ssa', '_nalif'), 'sfde_pe0': ('spk_ssa', '_nalif_pe0')}
LRS = ('0.0001', '0.00025', '0.0005', '0.001')
PLS = ('96', '192', '336', '720')
SEEDS = ('42', '7', '2026')
NUM = ('mse', 'mae', 'val_loss_best', 'syn_energy_uJ')


def stop(m):
    print('STOP: ' + m)
    sys.exit(2)


def tag_of(arm, lr):
    cond, suf = ARMS[arm]
    return f'{cond}_lr{lr}_L2{suf}'


def load():
    path = os.path.join(a.res_root, a.suite, 'raw.txt')
    lines = open(path).read().splitlines()
    if any(l.startswith('SKIP') for l in lines):
        stop('SKIP line in raw.txt')
    rows = [dict(t.split('=', 1) for t in l.split()[1:] if '=' in t) for l in lines if l.startswith('RESULT')]
    shas = {r['sha'] for r in rows}
    if len(shas) != 1 or (a.sha and shas != {a.sha}):
        stop(f'sha labels {sorted(shas)} (want one{", " + a.sha if a.sha else ""})')
    T = {}
    rev = {tag_of(arm, lr): (arm, lr) for arm in ARMS for lr in LRS}
    for r in rows:
        if r.get('ds') != 'Exchange' or r['tag'] not in rev or r['pl'] not in PLS or r['seed'] not in SEEDS:
            stop(f'unexpected row ds={r.get("ds")} tag={r["tag"]} pl={r["pl"]} seed={r["seed"]}')
        arm, lr = rev[r['tag']]
        k = (arm, lr, r['pl'], r['seed'])
        if k in T:
            stop(f'duplicate {k}')
        v = {}
        for n in NUM:
            x = float(r[n])
            if not (math.isfinite(x) and x > 0):
                stop(f'{k} {n}={r[n]}')
            v[n] = x
        T[k] = v
    want = [(arm, lr, pl, s) for arm in ARMS for lr in LRS for pl in PLS for s in SEEDS]
    miss = [k for k in want if k not in T]
    if miss or len(T) != 192:
        stop(f'{len(T)} rows, missing {miss[:4]}')
    return T, shas.pop()


def mean(x):
    return sum(x) / len(x)


def select(T):
    sel = {}
    for arm in ARMS:
        v = {(lr, pl): mean([T[(arm, lr, pl, s)]['val_loss_best'] for s in SEEDS]) for lr in LRS for pl in PLS}
        score = {lr: mean([v[(lr, pl)] / min(v[(l2, pl)] for l2 in LRS) for pl in PLS]) for lr in LRS}
        en = {lr: mean([T[(arm, lr, pl, s)]['syn_energy_uJ'] for pl in PLS for s in SEEDS]) for lr in LRS}
        best = min(score.values())
        tied = [lr for lr in LRS if abs(score[lr] - best) <= 1e-12]
        pick = sorted(tied, key=lambda lr: (en[lr], float(lr)))[0]
        sel[arm] = dict(lr=pick, tag=tag_of(arm, pick), score=score, val_seed_mean={f'{lr}|{pl}': v[(lr, pl)] for lr in LRS for pl in PLS},
                        energy_mean=en)
    return sel


def compare(T, A, la, B, lb):
    out = {}
    for met in ('mse', 'mae'):
        rc, flat, dd = [], [], []
        for pl in PLS:
            r_ = [100 * (T[(A, la, pl, s)][met] - T[(B, lb, pl, s)][met]) / T[(B, lb, pl, s)][met] for s in SEEDS]
            rc.append(mean(r_)); flat += r_
            dd.append(mean([T[(A, la, pl, s)][met] for s in SEEDS]) - mean([T[(B, lb, pl, s)][met] for s in SEEDS]))
        R, lo, hi = mean(rc), sum(t < 0 for t in flat), sum(t > 0 for t in flat)
        v = 'A better' if R <= -1 and lo >= 8 else ('A worse' if R >= 1 and hi >= 8 else 'no clear difference')
        out[met] = dict(R_pct=R, cells=rc, lower=lo, higher=hi, verdict=v, d_mean=mean(dd))
    out['energy'] = mean([mean([T[(A, la, pl, s)]['syn_energy_uJ'] for s in SEEDS]) / mean([T[(B, lb, pl, s)]['syn_energy_uJ'] for s in SEEDS]) for pl in PLS])
    out['adoption'] = bool(-out['mse']['d_mean'] >= 0.001 and -out['mae']['d_mean'] >= 0.001 and out['energy'] <= 1.5)
    return out


T, SHA = load()
sel = select(T)
os.makedirs(a.out_dir, exist_ok=True)
SP = os.path.join(a.out_dir, 'selected.json')
if a.stage == 'select':
    json.dump(dict(sha=SHA, selected=sel), open(SP, 'w'), indent=1)
    for arm in ARMS:
        print(f'{arm}: lr {sel[arm]["lr"]} (score ' + ', '.join(f'{lr} {sel[arm]["score"][lr]:.5f}' for lr in LRS) + ')')
    sys.exit(0)

old = json.load(open(SP))['selected']
if {k: (v['lr'], v['tag']) for k, v in old.items()} != {k: (v['lr'], v['tag']) for k, v in sel.items()}:
    stop('selected.json differs from the recomputation')
L = {arm: sel[arm]['lr'] for arm in ARMS}
cmp_ = {'C1 base vs memoryless': compare(T, 'base', L['base'], 'memoryless', L['memoryless']),
        'C2 base vs sfde_pe0': compare(T, 'base', L['base'], 'sfde_pe0', L['sfde_pe0']),
        'C3 base vs sfde': compare(T, 'base', L['base'], 'sfde', L['sfde']),
        'C4 sfde vs sfde_pe0': compare(T, 'sfde', L['sfde'], 'sfde_pe0', L['sfde_pe0']),
        'R1 base vs memoryless at base lr (report)': compare(T, 'base', L['base'], 'memoryless', L['base'])}
OJ = {}
for arm in ARMS:
    p = os.path.join(a.out_dir, f'order_{arm}.json')
    if not os.path.exists(p):
        stop(f'missing {p}')
    j = json.load(open(p))
    if j['tag'] != sel[arm]['tag'] or j['suite'] != a.suite:
        stop(f'{p}: tag {j["tag"]} / suite {j["suite"]} (want {sel[arm]["tag"]} / {a.suite})')
    runs = {(x['pl'], x['seed']): x for x in j['runs']}
    if sorted(runs) != sorted((pl, s) for pl in PLS for s in SEEDS) or len(j['runs']) != 12:
        stop(f'{p}: runs {sorted(runs)}')
    for (pl, s), x in runs.items():
        lm = T[(arm, L[arm], pl, s)]['mse']
        if abs(x['mse'] - lm) > 1e-5 * lm:
            stop(f'{p}: H{pl} seed {s} unshuffled {x["mse"]} != logged {lm}')
    OJ[arm] = runs
order = {}
for arm in ARMS:
    for var in ('mixer', 'head', 'full'):
        cells = [mean([OJ[arm][(pl, s)][var]['d_mse_pct'] for s in SEEDS]) for pl in PLS]
        flat = [OJ[arm][(pl, s)][var]['d_mse_pct'] for pl in PLS for s in SEEDS]
        R, hi = mean(cells), sum(t > 0 for t in flat)
        order[f'{arm}_{var}'] = dict(R_pct=R, cells=cells, runs_higher=hi, max_abs=max(abs(t) for t in flat),
                                     R_mae_pct=mean([mean([OJ[arm][(pl, s)][var]['d_mae_pct'] for s in SEEDS]) for pl in PLS]),
                                     verdict='order used' if R >= 1 and hi >= 8 else 'no evidence')
D = [OJ['base'][(pl, s)]['mixer']['d_mse_pct'] - OJ['sfde'][(pl, s)]['mixer']['d_mse_pct'] for pl in PLS for s in SEEDS]
mD, lg, sm = mean(D), sum(t > 0 for t in D), sum(t < 0 for t in D)
d2 = dict(mean_D=mD, larger=lg, smaller=sm, cells=[mean(D[i * 3:(i + 1) * 3]) for i in range(4)],
          verdict='muxlin depends more' if mD >= 1 and lg >= 8 else ('SF-de depends more' if mD <= -1 and sm >= 8 else 'no difference'))
d1 = order['base_mixer']['verdict']
claim = ('supported with accuracy' if d1 == 'order used' and cmp_['C1 base vs memoryless']['adoption']
         else ('supported by mechanism only' if d1 == 'order used' and d2['verdict'] == 'muxlin depends more' else 'not supported'))
acc = {arm: {pl: {m: mean([T[(arm, L[arm], pl, s)][m] for s in SEEDS]) for m in ('mse', 'mae', 'syn_energy_uJ', 'val_loss_best')} for pl in PLS} for arm in ARMS}
for arm in ARMS:
    acc[arm]['avg'] = {m: mean([acc[arm][pl][m] for pl in PLS]) for m in ('mse', 'mae', 'syn_energy_uJ', 'val_loss_best')}
S = dict(suite=a.suite, sha=SHA, selected={k: (v['lr'], v['tag']) for k, v in sel.items()},
         accuracy=acc, comparisons=cmp_, order=order, D2=d2, D1=d1, claim=claim)
json.dump(S, open(os.path.join(a.out_dir, 'summary_exorder.json'), 'w'), indent=1)
M = ['# Exchange order test (suite flif-v1-fc-exchange)', '', '## Selected learning rates (validation only)', '',
     '| arm | lr | score per lr (1e-4 / 2.5e-4 / 5e-4 / 1e-3) |', '|---|---|---|']
for arm in ARMS:
    M.append(f'| {arm} | {sel[arm]["lr"]} | ' + ' / '.join(f'{sel[arm]["score"][lr]:.4f}' for lr in LRS) + ' |')
M += ['', '## Test accuracy at the selected lr (seed means)', '', '| arm | ' + ' | '.join(f'H{pl} MSE / MAE' for pl in PLS) + ' | avg MSE / MAE | energy uJ (syops) |',
      '|---|' + '---|' * 6]
for arm in ARMS:
    M.append(f'| {arm} | ' + ' | '.join(f'{acc[arm][pl]["mse"]:.4f} / {acc[arm][pl]["mae"]:.4f}' for pl in PLS) +
             f' | {acc[arm]["avg"]["mse"]:.4f} / {acc[arm]["avg"]["mae"]:.4f} | {acc[arm]["avg"]["syn_energy_uJ"]:.2f} |')
M += ['', '## Accuracy comparisons', '', '| comparison | MSE R % (H96 / 192 / 336 / 720) | lower / higher | verdict | MAE R % | verdict | mean d MSE / MAE | energy A/B | adoption |',
      '|---|---|---|---|---|---|---|---|---|']
for k, c in cmp_.items():
    M.append(f'| {k} | {c["mse"]["R_pct"]:+.2f} (' + ' / '.join(f'{x:+.2f}' for x in c['mse']['cells']) + f') | {c["mse"]["lower"]} / {c["mse"]["higher"]} | '
             f'{c["mse"]["verdict"]} | {c["mae"]["R_pct"]:+.2f} | {c["mae"]["verdict"]} | {c["mse"]["d_mean"]:+.5f} / {c["mae"]["d_mean"]:+.5f} | '
             f'{c["energy"]:.3f} | {"pass" if c["adoption"] else "no"} |')
M += ['', '## Order (test-time shuffle, no training)', '', '| arm | shuffle | MSE R % (H96 / 192 / 336 / 720) | runs higher | max abs % | MAE R % | verdict |', '|---|---|---|---|---|---|---|']
for k, o in order.items():
    M.append(f'| {k.rsplit("_", 1)[0]} | {k.rsplit("_", 1)[1]} | {o["R_pct"]:+.2f} (' + ' / '.join(f'{x:+.2f}' for x in o['cells']) +
             f') | {o["runs_higher"]} / 12 | {o["max_abs"]:.3f} | {o["R_mae_pct"]:+.2f} | {o["verdict"]} |')
M += ['', f'D1 (main) base mixer shuffle: **{d1}**', f'D2 d_base(mixer) - d_sfde(SSA): mean {mD:+.2f} %p (cells ' + ' / '.join(f'{x:+.2f}' for x in d2['cells']) +
      f'), larger {lg} / smaller {sm} -> **{d2["verdict"]}**', '', f'Order claim on Exchange: **{claim}**']
open(os.path.join(a.out_dir, 'summary_exorder.md'), 'w').write('\n'.join(M) + '\n')
print('\n'.join(M))
