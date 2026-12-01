"""ETT token-mean head (나): final summary (2026-12-01, exp/f-lif-pop-v3; PROJECT_LOG pre-registration "Sleep-EDF SpkMixer order
test (가) + ETT token-mean head (나)"; rules fixed here before any training row exists).

Suite flif-v1-ett-hmean: 4 arms x head {flat, mean} x ETTh1 / ETTm1 x H {96, 720} x seeds {42, 7, 2026} = 96 runs, every argument of
the NSMT scripts upstream_ETTh1_96.sh / upstream_ETTm1_96.sh (scripts/run_fc_spk.sh HP=nsmt; lr ETTh1 5e-4, ETTm1 1e-3; patience 3)
  base        spkmx_lif_muxlin_iand_lr<lr>_L2_nsmt[_hmean]        LIF SpkMixer (muxlin, IAND)
  memoryless  spkmx_lif_muxlin_iand_lr<lr>_L2_tmoff_nsmt[_hmean]  the same, token-axis neurons of the mixer reset after each token
  sfde        spk_ssa_lr<lr>_L2_nalif_nsmt[_hmean]                SF-de (SSA with relative position bias)
  sfde_pe0    spk_ssa_lr<lr>_L2_nalif_pe0_nsmt[_hmean]            SF-de without the bias
  head flat = Linear(N*D -> H) on the flattened tokens (reads token positions directly); mean = Linear(D -> H) on the token mean
  (order-blind head: with it, the memoryless model and sfde_pe0 are order-blind as a whole).
No selection (the NSMT script's values). Cells = (dataset, H): ETTh1 H96, ETTh1 H720, ETTm1 H96, ETTm1 H720.

Accuracy rule (the ETT rule): per (cell, seed) r = 100 (MSE_A - MSE_B) / MSE_B; R = mean over the 4 cells of the seed-mean r; 'A better'
  if R <= -1 % and >= 8 of 12 pairs lower, 'A worse' if R >= +1 % and >= 8 higher, else 'no clear difference'; MAE the same.
  Adoption bar (user 11-27): A passes vs B if the mean (over cells) seed-mean MSE and MAE are both lower by >= 0.001 and the energy
  ratio (mean over cells of seed-mean syops syn_energy_uJ A / B) <= 1.5.
  Mean head (main): M1 base vs memoryless, M2 base vs sfde_pe0, M3 base vs sfde, M4 sfde vs sfde_pe0.
  Flat head (report): F1-F4 the same pairs. Head effect (report): H_<arm> = <arm> mean head vs <arm> flat head.
Order rule (the 11-27 rule; order_eval_hm.py, 3 permutation seeds): per run d = % change of test MSE when the token mixer's input is
  shuffled; R = mean over cells of the seed-mean d; 'order used' if R >= +1 % and >= 8 of 12 runs higher, else 'no evidence'.
  D1 (main) base mean-head mixer; D2 paired d_base(mixer) - d_sfde(SSA), mean head: 'SpkMixer depends more' if mean >= +1 %p and
  >= 8 larger, 'SF-de depends more' if <= -1 %p and >= 8 smaller, else 'no difference'. Every other arm / head / shuffle is reported.
Order claim with the order-blind head: 'supported with accuracy' if D1 = order used and M1 (base vs memoryless, mean head) passes
  the adoption bar; 'supported by mechanism only' if D1 = order used but not M1; otherwise 'not supported'.
Fail closed (exit 2, 'STOP: ...'): any SKIP line, a missing / duplicate (arm, head, dataset, H, seed), a non-finite or non-positive
  value, more than one sha (or not --sha), an order JSON with wrong tags / run set or an unshuffled MSE different from the logged one
  (relative 1e-5).
usage (from cinc_mixer_v1/): python -B results/check-sleephm-20261201/summarize_etthmean.py [--sha <sha>] [--res_root <dir>] [--out_dir <dir>]
"""
import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
C = os.path.dirname(os.path.dirname(HERE))
ap = argparse.ArgumentParser()
ap.add_argument('--suite', default='flif-v1-ett-hmean')
ap.add_argument('--res_root', default=os.path.join(C, 'results'))
ap.add_argument('--out_dir', default=HERE)
ap.add_argument('--sha', default=None)
a = ap.parse_args()
ARMS = {'base': ('spkmx_lif_muxlin_iand', ''), 'memoryless': ('spkmx_lif_muxlin_iand', '_tmoff'),
        'sfde': ('spk_ssa', '_nalif'), 'sfde_pe0': ('spk_ssa', '_nalif_pe0')}
HEADS = ('flat', 'mean')
LR = {'ETTh1': '0.0005', 'ETTm1': '0.001'}
CELLS = (('ETTh1', '96'), ('ETTh1', '720'), ('ETTm1', '96'), ('ETTm1', '720'))
SEEDS = ('42', '7', '2026')
NUM = ('mse', 'mae', 'val_loss_best', 'syn_energy_uJ')


def stop(m):
    print('STOP: ' + m)
    sys.exit(2)


def mean(x):
    return sum(x) / len(x)


def tag_of(arm, head, ds):
    cond, suf = ARMS[arm]
    return f'{cond}_lr{LR[ds]}_L2{suf}_nsmt' + ('_hmean' if head == 'mean' else '')


def load():
    lines = open(os.path.join(a.res_root, a.suite, 'raw.txt')).read().splitlines()
    if any(l.startswith('SKIP') for l in lines):
        stop('SKIP line in raw.txt')
    rows = [dict(t.split('=', 1) for t in l.split()[1:] if '=' in t) for l in lines if l.startswith('RESULT')]
    shas = {r['sha'] for r in rows}
    if len(shas) != 1 or (a.sha and shas != {a.sha}):
        stop(f'sha labels {sorted(shas)} (want one{", " + a.sha if a.sha else ""})')
    rev = {(tag_of(arm, h, ds), ds): (arm, h) for arm in ARMS for h in HEADS for ds in LR}
    T = {}
    for r in rows:
        key = (r.get('tag'), r.get('ds'))
        if key not in rev or (r['ds'], r['pl']) not in CELLS or r['seed'] not in SEEDS or r.get('lr') != LR[r['ds']]:
            stop(f'unexpected row ds={r.get("ds")} tag={r.get("tag")} pl={r.get("pl")} seed={r.get("seed")} lr={r.get("lr")}')
        arm, h = rev[key]
        k = (arm, h, r['ds'], r['pl'], r['seed'])
        if k in T:
            stop(f'duplicate {k}')
        v = {}
        for n in NUM:
            x = float(r[n])
            if not (math.isfinite(x) and x > 0):
                stop(f'{k} {n}={r[n]}')
            v[n] = x
        T[k] = v
    want = [(arm, h, ds, pl, s) for arm in ARMS for h in HEADS for ds, pl in CELLS for s in SEEDS]
    miss = [k for k in want if k not in T]
    if miss or len(T) != 96:
        stop(f'{len(T)} rows, missing {miss[:4]}')
    return T, shas.pop()


def compare(T, A, ha, B, hb):
    out = {}
    for met in ('mse', 'mae'):
        rc, flat, dd = [], [], []
        for ds, pl in CELLS:
            r_ = [100 * (T[(A, ha, ds, pl, s)][met] - T[(B, hb, ds, pl, s)][met]) / T[(B, hb, ds, pl, s)][met] for s in SEEDS]
            rc.append(mean(r_)); flat += r_
            dd.append(mean([T[(A, ha, ds, pl, s)][met] for s in SEEDS]) - mean([T[(B, hb, ds, pl, s)][met] for s in SEEDS]))
        R, lo, hi = mean(rc), sum(t < 0 for t in flat), sum(t > 0 for t in flat)
        v = 'A better' if R <= -1 and lo >= 8 else ('A worse' if R >= 1 and hi >= 8 else 'no clear difference')
        out[met] = dict(R_pct=R, cells=rc, lower=lo, higher=hi, verdict=v, d_mean=mean(dd))
    out['energy'] = mean([mean([T[(A, ha, ds, pl, s)]['syn_energy_uJ'] for s in SEEDS]) / mean([T[(B, hb, ds, pl, s)]['syn_energy_uJ'] for s in SEEDS])
                          for ds, pl in CELLS])
    out['adoption'] = bool(-out['mse']['d_mean'] >= 0.001 and -out['mae']['d_mean'] >= 0.001 and out['energy'] <= 1.5)
    return out


T, SHA = load()
PAIRS = (('base', 'memoryless'), ('base', 'sfde_pe0'), ('base', 'sfde'), ('sfde', 'sfde_pe0'))
cmp_ = {}
for h, lab in (('mean', 'M'), ('flat', 'F')):
    for i, (A, B) in enumerate(PAIRS):
        cmp_[f'{lab}{i + 1} {A} vs {B} ({h} head)'] = compare(T, A, h, B, h)
for arm in ARMS:
    cmp_[f'H {arm}: mean head vs flat head'] = compare(T, arm, 'mean', arm, 'flat')
OJ = {}
for arm in ARMS:
    for h in HEADS:
        p = os.path.join(a.out_dir, f'order_{arm}_{h}.json')
        if not os.path.exists(p):
            stop(f'missing {p}')
        j = json.load(open(p))
        want_tags = sorted({tag_of(arm, h, ds) for ds in LR})
        if sorted(j['tags']) != want_tags or j['suite'] != a.suite:
            stop(f'{p}: tags {j["tags"]} / suite {j["suite"]} (want {want_tags} / {a.suite})')
        runs = {(x['ds'], x['pl'], x['seed']): x for x in j['runs']}
        if sorted(runs) != sorted((ds, pl, s) for ds, pl in CELLS for s in SEEDS) or len(j['runs']) != 12:
            stop(f'{p}: runs {sorted(runs)}')
        for (ds, pl, s), x in runs.items():
            lm = T[(arm, h, ds, pl, s)]['mse']
            if abs(x['mse'] - lm) > 1e-5 * lm or x.get('fc_head') != h:
                stop(f'{p}: {ds} H{pl} seed {s} unshuffled {x["mse"]} != logged {lm} or head {x.get("fc_head")} != {h}')
        OJ[(arm, h)] = runs
order = {}
for (arm, h), runs in OJ.items():
    for var in ('mixer', 'head', 'full'):
        cells = [mean([runs[(ds, pl, s)][var]['d_mse_pct'] for s in SEEDS]) for ds, pl in CELLS]
        flat = [runs[(ds, pl, s)][var]['d_mse_pct'] for ds, pl in CELLS for s in SEEDS]
        R, hi = mean(cells), sum(t > 0 for t in flat)
        order[f'{arm}|{h}|{var}'] = dict(R_pct=R, cells=cells, runs_higher=hi, max_abs=max(abs(t) for t in flat),
                                         R_mae_pct=mean([mean([runs[(ds, pl, s)][var]['d_mae_pct'] for s in SEEDS]) for ds, pl in CELLS]),
                                         verdict='order used' if R >= 1 and hi >= 8 else 'no evidence')
D = [OJ[('base', 'mean')][(ds, pl, s)]['mixer']['d_mse_pct'] - OJ[('sfde', 'mean')][(ds, pl, s)]['mixer']['d_mse_pct'] for ds, pl in CELLS for s in SEEDS]
mD, lg, sm = mean(D), sum(t > 0 for t in D), sum(t < 0 for t in D)
d2 = dict(mean_D=mD, larger=lg, smaller=sm, cells=[mean(D[i * 3:(i + 1) * 3]) for i in range(4)],
          verdict='SpkMixer depends more' if mD >= 1 and lg >= 8 else ('SF-de depends more' if mD <= -1 and sm >= 8 else 'no difference'))
d1 = order['base|mean|mixer']['verdict']
m1 = cmp_['M1 base vs memoryless (mean head)']
claim = ('supported with accuracy' if d1 == 'order used' and m1['adoption']
         else ('supported by mechanism only' if d1 == 'order used' else 'not supported'))
acc = {}
for arm in ARMS:
    for h in HEADS:
        q = {f'{ds}|{pl}': {m: mean([T[(arm, h, ds, pl, s)][m] for s in SEEDS]) for m in NUM} for ds, pl in CELLS}
        q['avg'] = {m: mean([q[f'{ds}|{pl}'][m] for ds, pl in CELLS]) for m in NUM}
        acc[f'{arm}|{h}'] = q
S = dict(suite=a.suite, sha=SHA, accuracy=acc, comparisons=cmp_, order=order, D1=d1, D2=d2, claim=claim)
json.dump(S, open(os.path.join(a.out_dir, 'summary_etthmean.json'), 'w'), indent=1)
CL = ' / '.join(f'{ds} H{pl}' for ds, pl in CELLS)
M = ['# ETT token-mean head (suite flif-v1-ett-hmean, NSMT script settings)', '', f'## Test accuracy (seed means; cells {CL})', '',
     '| arm | head | ' + ' | '.join(f'{ds} H{pl} MSE / MAE' for ds, pl in CELLS) + ' | avg MSE / MAE | energy uJ (syops) |', '|---|---|' + '---|' * 6]
for arm in ARMS:
    for h in HEADS:
        q = acc[f'{arm}|{h}']
        M.append(f'| {arm} | {h} | ' + ' | '.join(f'{q[f"{ds}|{pl}"]["mse"]:.4f} / {q[f"{ds}|{pl}"]["mae"]:.4f}' for ds, pl in CELLS) +
                 f' | {q["avg"]["mse"]:.4f} / {q["avg"]["mae"]:.4f} | {q["avg"]["syn_energy_uJ"]:.2f} |')
M += ['', '## Accuracy comparisons', '', f'| comparison | MSE R % ({CL}) | lower / higher | verdict | MAE R % | verdict | mean d MSE / MAE | energy A/B | adoption |',
      '|---|---|---|---|---|---|---|---|---|']
for k, c in cmp_.items():
    M.append(f'| {k} | {c["mse"]["R_pct"]:+.2f} (' + ' / '.join(f'{x:+.2f}' for x in c['mse']['cells']) + f') | {c["mse"]["lower"]} / {c["mse"]["higher"]} | '
             f'{c["mse"]["verdict"]} | {c["mae"]["R_pct"]:+.2f} | {c["mae"]["verdict"]} | {c["mse"]["d_mean"]:+.5f} / {c["mae"]["d_mean"]:+.5f} | '
             f'{c["energy"]:.3f} | {"pass" if c["adoption"] else "no"} |')
M += ['', '## Order (test-time shuffle, no training)', '', f'| arm | head | shuffle | MSE R % ({CL}) | runs higher | max abs % | MAE R % | verdict |',
      '|---|---|---|---|---|---|---|---|']
for k, o in order.items():
    arm, h, var = k.split('|')
    M.append(f'| {arm} | {h} | {var} | {o["R_pct"]:+.2f} (' + ' / '.join(f'{x:+.2f}' for x in o['cells']) +
             f') | {o["runs_higher"]} / 12 | {o["max_abs"]:.3f} | {o["R_mae_pct"]:+.2f} | {o["verdict"]} |')
M += ['', f'D1 (main) base mean-head mixer shuffle: **{d1}**', f'D2 d_base(mixer) - d_sfde(SSA), mean head: mean {mD:+.2f} %p (cells ' +
      ' / '.join(f'{x:+.2f}' for x in d2['cells']) + f'), larger {lg} / smaller {sm} -> **{d2["verdict"]}**', '',
      f'Order claim with the order-blind (token-mean) head: **{claim}**']
open(os.path.join(a.out_dir, 'summary_etthmean.md'), 'w').write('\n'.join(M) + '\n')
print('\n'.join(M))
