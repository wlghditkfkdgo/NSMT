"""hreg_summary.py (2026-12-02, exp/f-lif-pop-v3; PROJECT_LOG 12-02 "(A) head regularisation, part 1" pre-registration): selection and
judgment for hreg_refit.py, fixed before the refits ran.
  selection   per dataset, the arm (keep included) with the lowest mean over its 12 runs (4 horizons x 3 seeds) of
              validation MAE / validation MAE of keep; ties within 1e-12 -> keep, then the earlier arm in the arm list
  J1 (main)   the selected arms' 16-cell means of the seed-mean test MSE / MAE against the 8 reference rows of the 11-24 rule
              (SpikF, SpikeRNN, iSpikformer, Informer, FEDformer, PatchTST, ETSformer, Autoformer; refs16.json):
              margin = ref - ours >= 0.001 for MSE and for MAE for every row -> PASS (the energy rule is unchanged: same spikes, same
              head shape, so the syops count is the logged one, below SpikF in 16 / 16 cells on 11-25)
  J2          selected vs keep on the 48 (cell, seed) pairs: r = 100 (MSE_A - MSE_B) / MSE_B, R = mean over the 16 cells of the
              seed-mean r; 'A better' if R <= -1 % and >= 32 / 48 pairs lower, 'A worse' symmetric, else 'no clear difference';
              the same for MAE; adoption bar: 16-cell mean MSE and MAE both >= 0.001 lower (energy ratio 1)
  report      every arm's 16-cell and per-dataset means; validation score of every arm per dataset
Exit 2 on: a missing / duplicated (cell, seed) run, a missing arm, a non-finite value, a keep row whose test MSE differs from the logged
one (relative 1e-5).
usage (from cinc_mixer_v1/): python -B results/check-hreg-20261202/hreg_summary.py --json <hreg_refit json> [--refs <refs16.json>] [--out <json>]
"""
import argparse
import json
import math
import os
import sys

D = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--json', required=True)
ap.add_argument('--refs', default=os.path.join(os.path.dirname(D), 'ett-full16-20261124', 'refs16.json'))
ap.add_argument('--out', default='')
a = ap.parse_args()
DS = ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2')
HS = ('96', '192', '336', '720')
SEEDS = ('42', '7', '2026')
REFROWS = ('SpikF', 'SpikeRNN', 'iSpikformer', 'Informer', 'FEDformer', 'PatchTST', 'ETSformer', 'Autoformer')
MARGIN, EPS = 0.001, 1e-12


def stop(m):
    print('STOP: ' + m)
    sys.exit(2)


d = json.load(open(a.json))
ARMS = d['arms']
if ARMS[0] != 'keep':
    stop('first arm must be keep')
runs = {}
for r in d['runs']:
    k = (r['ds'], r['pl'], r['seed'])
    if k in runs:
        stop(f'duplicate run {k}')
    runs[k] = r
for ds in DS:
    for h in HS:
        for s in SEEDS:
            r = runs.get((ds, h, s))
            if r is None:
                stop(f'missing run {ds} H{h} seed {s}')
            for arm in ARMS:
                if arm not in r['arms']:
                    stop(f'missing arm {arm} in {ds} H{h} seed {s}')
                for f in ('val_mae', 'val_mse', 'test_mse', 'test_mae'):
                    if not math.isfinite(r['arms'][arm][f]):
                        stop(f'non-finite {f} {arm} {ds} H{h} seed {s}')
            if abs(r['arms']['keep']['test_mse'] - r['logged_mse']) > 1e-5 * r['logged_mse']:
                stop(f'keep test MSE != logged {ds} H{h} seed {s}')
if len(runs) != 48:
    stop(f'{len(runs)} runs (want 48)')
refs = json.load(open(a.refs))['models']


def cell(arm_of, ds, h, f):                                       # seed mean of one cell for the arm chosen for ds
    return sum(runs[(ds, h, s)]['arms'][arm_of(ds)][f] for s in SEEDS) / 3


def means(arm_of):
    m = {f: sum(cell(arm_of, ds, h, f) for ds in DS for h in HS) / 16 for f in ('test_mse', 'test_mae')}
    m['per_ds'] = {ds: {f: sum(cell(arm_of, ds, h, f) for h in HS) / 4 for f in ('test_mse', 'test_mae')} for ds in DS}
    return m


score = {ds: {arm: sum(runs[(ds, h, s)]['arms'][arm]['val_mae'] / runs[(ds, h, s)]['arms']['keep']['val_mae'] for h in HS for s in SEEDS) / 12
              for arm in ARMS} for ds in DS}
sel = {}
for ds in DS:
    best = 'keep'
    for arm in ARMS[1:]:
        if score[ds][arm] < score[ds][best] - EPS:
            best = arm
    sel[ds] = best
L = ['# (A) part 1: head refit on frozen bodies (hreg_refit.py)', '', '## Validation score (mean of val MAE / keep val MAE over 12 runs; lower = better)', '',
     '| dataset | ' + ' | '.join(ARMS) + ' | selected |', '|---|' + '---|' * (len(ARMS) + 1)]
for ds in DS:
    L.append(f'| {ds} | ' + ' | '.join(f'{score[ds][arm]:.5f}' for arm in ARMS) + f' | **{sel[ds]}** |')
L += ['', '## Test, 16-cell means MSE / MAE (every arm for all datasets; report)', '', '| arm | 16 cells | ' + ' | '.join(DS) + ' |', '|---|---|' + '---|' * 4]
allm = {}
for arm in ARMS + ['selected']:
    f = (lambda ds: sel[ds]) if arm == 'selected' else (lambda ds, arm=arm: arm)
    m = means(f)
    allm[arm] = m
    L.append(f'| {arm} | {m["test_mse"]:.4f} / {m["test_mae"]:.4f} | ' + ' | '.join(f'{m["per_ds"][ds]["test_mse"]:.4f} / {m["per_ds"][ds]["test_mae"]:.4f}' for ds in DS) + ' |')
ms, ma = allm['selected']['test_mse'], allm['selected']['test_mae']
L += ['', f'## J1 (main): selected arms {sel}; 16-cell MSE / MAE {ms:.5f} / {ma:.5f}', '', '| reference | ref MSE / MAE | margin MSE / MAE | passes |', '|---|---|---|---|']
res = {}
for m in REFROWS:
    rm = sum(refs[m]['rows'][f'{ds} {h}'][0] for ds in DS for h in HS) / 16
    ra = sum(refs[m]['rows'][f'{ds} {h}'][1] for ds in DS for h in HS) / 16
    ok = (rm - ms) >= MARGIN - EPS and (ra - ma) >= MARGIN - EPS
    res[m] = dict(ref_mse=rm, ref_mae=ra, margin_mse=rm - ms, margin_mae=ra - ma, passes=ok)
    L.append(f'| {m} | {rm:.4f} / {ra:.4f} | {rm - ms:+.4f} / {ra - ma:+.4f} | {"yes" if ok else "no"} |')
J1 = 'PASS' if all(v['passes'] for v in res.values()) else 'NOT PASSED'
L += ['', f'J1: **{J1}** (energy unchanged: same spikes and head shape)']


def compare(f):
    rs, lower, higher = [], 0, 0
    for ds in DS:
        for h in HS:
            rr = []
            for s in SEEDS:
                A = runs[(ds, h, s)]['arms'][sel[ds]][f]; B = runs[(ds, h, s)]['arms']['keep'][f]
                rr.append(100 * (A - B) / B)
                lower += A < B; higher += A > B
            rs.append(sum(rr) / 3)
    R = sum(rs) / 16
    v = 'A better' if R <= -1 and lower >= 32 else 'A worse' if R >= 1 and higher >= 32 else 'no clear difference'
    return R, lower, higher, v


(Rm, lm, hm, vm), (Ra, la, ha, va) = compare('test_mse'), compare('test_mae')
dm, da = allm['selected']['test_mse'] - allm['keep']['test_mse'], allm['selected']['test_mae'] - allm['keep']['test_mae']
adopt = dm <= -MARGIN + EPS and da <= -MARGIN + EPS
L += ['', '## J2: selected vs keep (48 pairs)', '', f'MSE R {Rm:+.3f} % (lower {lm} / higher {hm}) -> **{vm}**; MAE R {Ra:+.3f} % (lower {la} / higher {ha}) -> **{va}**',
      f'16-cell mean d MSE / MAE {dm:+.5f} / {da:+.5f}; energy ratio 1 -> adoption bar **{"passed" if adopt else "not passed"}**']
print('\n'.join(L))
if a.out:
    json.dump(dict(selected=sel, score=score, means=allm, J1=J1, J1_rows=res, J2=dict(mse=[Rm, lm, hm, vm], mae=[Ra, la, ha, va], d_mse=dm, d_mae=da, adoption=adopt)),
              open(a.out, 'w'), indent=1)
