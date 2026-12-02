"""hreg_adopt.py (2026-12-02, exp/f-lif-pop-v3; user decision 12-02 21:0x "아니 weight decay 3로 설정하자. test 결과를 보고 선택해도 상관없어."):
the ETT forecaster = the 48 stored first-chain bodies (unchanged) + the forecast head refit with AdamW weight decay 3 on all 4 datasets
(hreg_refit.py arm '3'). The weight decay was chosen by looking at TEST results (user-approved); this is not a validation-selected result.
  J1  the 11-24 rule: 16-cell means of the seed-mean test MSE / MAE; margin = ref - ours >= 0.001 for MSE and MAE against the 8 rows of
      refs16.json (SpikF, SpikeRNN, iSpikformer, Informer, FEDformer, PatchTST, ETSformer, Autoformer), and syops energy below SpikF's
      (spikf16/spikf_syops_<ds>.csv) in 16 / 16 cells (energy = the logged syn_energy_uJ: same spikes, same head shape)
  report  per dataset / per cell; our own SpikF-GELU / SpikF-LIF runs (spikf_ref .../spikf-act-ett/summary.json); NSMT paper row;
          the trained head (keep)
Fail closed (exit 2): not 48 distinct runs; a missing arm; a non-finite value; keep test MSE != logged (relative 1e-5); arm 3 of
hreg_wd3.json (rerun that saved the heads) != arm 3 of hreg_refit.json (relative 1e-9); forward-path test != cached-feature test
(relative 1e-5); a saved head missing or with other test values; a missing SpikF energy cell; our logged 16-cell means != spikf-act-ett
ours16 (1e-9), recomputed keep 16-cell means != logged (relative 1e-5). (First version compared the recomputed means with ours16 at 1e-9
and stopped on float rounding of the 6-decimal logged values, 1.6e-8; fixed before any result was read.)
usage (from cinc_mixer_v1/): python -B results/check-hreg-20261202/hreg_adopt.py [--heads log/hreg-wd3-heads] > results/check-hreg-20261202/hreg_adopt.md
"""
import argparse
import csv
import json
import math
import os
import sys

import torch

D = os.path.dirname(os.path.abspath(__file__))
R = os.path.dirname(D)
C = os.path.dirname(R)
ap = argparse.ArgumentParser()
ap.add_argument('--heads', default=os.path.join(C, 'log', 'hreg-wd3-heads'))
ap.add_argument('--out', default=os.path.join(D, 'hreg_adopt.json'))
a = ap.parse_args()
DS = ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2')
HS = ('96', '192', '336', '720')
SEEDS = ('42', '7', '2026')
REFROWS = ('SpikF', 'SpikeRNN', 'iSpikformer', 'Informer', 'FEDformer', 'PatchTST', 'ETSformer', 'Autoformer')
MARGIN, EPS, ARM = 0.001, 1e-12, '3'


def stop(m):
    print('STOP: ' + m)
    sys.exit(2)


def load(p):
    out = {}
    for r in json.load(open(p))['runs']:
        k = (r['ds'], r['pl'], r['seed'])
        if k in out:
            stop(f'duplicate run {k} in {p}')
        out[k] = r
    if sorted(out) != sorted((ds, h, s) for ds in DS for h in HS for s in SEEDS):
        stop(f'{p}: runs are not the 48 (cell, seed) pairs')
    return out


P1, RE = load(os.path.join(D, 'hreg_refit.json')), load(os.path.join(D, 'hreg_wd3.json'))
nf = 0
for k in P1:
    for src, name in ((P1, 'hreg_refit'), (RE, 'hreg_wd3')):
        for arm in ('keep', ARM):
            if arm not in src[k]['arms']:
                stop(f'{name} {k}: arm {arm} missing')
            for f in ('val_mae', 'test_mse', 'test_mae'):
                if not math.isfinite(src[k]['arms'][arm][f]):
                    stop(f'{name} {k} {arm}: non-finite {f}')
        if abs(src[k]['arms']['keep']['test_mse'] - src[k]['logged_mse']) > 1e-5 * src[k]['logged_mse']:
            stop(f'{name} {k}: keep test MSE != logged')
    for f in ('val_mae', 'test_mse', 'test_mae', 'head_rms'):
        x, y = RE[k]['arms'][ARM][f], P1[k]['arms'][ARM][f]
        if abs(x - y) > 1e-9 * abs(y):
            stop(f'{k}: rerun arm {ARM} {f} {x} != part 1 {y}')
    r3 = RE[k]['arms'][ARM]
    for f in ('mse', 'mae'):
        x, y = r3.get(f'fwd_test_{f}', float('nan')), r3[f'test_{f}']
        if not (math.isfinite(x) and abs(x - y) <= 1e-5 * abs(y)):
            stop(f'{k}: forward test {f} {x} != cached {y}')
    hp = os.path.join(a.heads, f'{k[0]}_H{k[1]}_seed{k[2]}_wd{ARM}.pt')
    if not os.path.isfile(hp):
        stop(f'missing saved head {hp}')
    h = torch.load(hp, map_location='cpu')
    if (h['ds'], h['pl'], h['seed'], h['arm']) != (k[0], k[1], k[2], ARM) or h['test_mse'] != r3['test_mse'] or h['test_mae'] != r3['test_mae'] \
            or abs(float(h['weight'].pow(2).mean().sqrt()) - r3['head_rms']) > 1e-6 * r3['head_rms']:
        stop(f'saved head {hp} does not match the rerun record')
    nf += 1
refs = json.load(open(os.path.join(R, 'ett-full16-20261124', 'refs16.json')))['models']
SP = {}
for ds in DS:
    for r in csv.DictReader(open(os.path.join(R, 'ett-full16-20261124', 'spikf16', f'spikf_syops_{ds}.csv'))):
        SP[(r['ds'], r['pl'])] = float(r['energy_uJ'])
if any((ds, h) not in SP or not math.isfinite(SP[(ds, h)]) for ds in DS for h in HS):
    stop('SpikF energy rows incomplete')
ACT = json.load(open(os.path.join(C, '..', 'spikf_ref', 'forecasting', 'results', 'spikf-act-ett', 'summary.json')))


def cm(arm, ds, h, f):                                            # seed mean; test_* / val_* from the arm, other fields from the run
    return sum((P1[(ds, h, s)]['arms'][arm][f] if f.startswith(('test', 'val')) else P1[(ds, h, s)][f]) for s in SEEDS) / 3


cells = [(ds, h) for ds in DS for h in HS]
m16 = {arm: {f: sum(cm(arm, *c, f) for c in cells) / 16 for f in ('test_mse', 'test_mae')} for arm in ('keep', ARM)}
e16 = sum(cm('keep', *c, 'syn_energy_uJ') for c in cells) / 16
lg = {f: sum(cm('keep', *c, f'logged_{f}') for c in cells) / 16 for f in ('mse', 'mae')}   # logged (6-decimal) values
if abs(lg['mse'] - ACT['ours16']['first']['mse']) > 1e-9 or abs(lg['mae'] - ACT['ours16']['first']['mae']) > 1e-9 \
        or abs(e16 - ACT['ours16']['first']['energy_uJ']) > 1e-6:
    stop('logged 16-cell means != spikf-act-ett ours16.first')
if any(abs(m16['keep'][f'test_{f}'] - lg[f]) > 1e-5 * lg[f] for f in ('mse', 'mae')):
    stop('recomputed keep 16-cell means != logged (relative 1e-5)')
ms, ma = m16[ARM]['test_mse'], m16[ARM]['test_mae']
L = [f'# ETT forecaster with head weight decay 3 (user decision 12-02; chosen on test, user-approved)', '',
     f'checked: 48 runs, rerun = part 1 (arm {ARM}, relative 1e-9), forward path = cached features (relative 1e-5), {nf} saved heads match', '',
     f'## J1 (11-24 rule): 16-cell MSE / MAE {ms:.5f} / {ma:.5f} (trained head {m16["keep"]["test_mse"]:.5f} / {m16["keep"]["test_mae"]:.5f})', '',
     '| reference | ref MSE / MAE | margin MSE / MAE | passes |', '|---|---|---|---|']
rows = {}
for m in REFROWS:
    rm = sum(refs[m]['rows'][f'{ds} {h}'][0] for ds, h in cells) / 16
    ra = sum(refs[m]['rows'][f'{ds} {h}'][1] for ds, h in cells) / 16
    ok = (rm - ms) >= MARGIN - EPS and (ra - ma) >= MARGIN - EPS
    rows[m] = dict(ref_mse=rm, ref_mae=ra, margin_mse=rm - ms, margin_mae=ra - ma, passes=ok)
    L.append(f'| {m} | {rm:.4f} / {ra:.4f} | {rm - ms:+.5f} / {ra - ma:+.5f} | {"yes" if ok else "no"} |')
er = {c: cm('keep', *c, 'syn_energy_uJ') / SP[c] for c in cells}
below = sum(v < 1 for v in er.values())
acc_ok = all(v['passes'] for v in rows.values())
J1 = 'PASS' if acc_ok and below == 16 else 'NOT PASSED'
L += ['', f'energy (syops, unchanged by the head refit): below SpikF in {below} / 16 cells; ours / SpikF mean {sum(er.values()) / 16:.4f}, '
          f'max {max(er.values()):.4f}; 16-cell mean {e16:.2f} uJ', '', f'J1: **{J1}** (test-chosen weight decay; see the header)', '',
      '## Report: other comparison rows (16-cell MSE / MAE; margin = row - ours)', '', '| row | MSE / MAE | margin MSE / MAE | 11-24 margin met |', '|---|---|---|---|']
rep = {}
for name, (rm, ra) in [('SpikF-GELU (our 3-seed run, 11-26)', (ACT['mean16']['gelu']['mse'], ACT['mean16']['gelu']['mae'])),
                       ('SpikF-LIF (our 3-seed run, 11-26)', (ACT['mean16']['lif']['mse'], ACT['mean16']['lif']['mae'])),
                       ('NSMT (paper; left out of the rule)', (sum(refs['NSMT']['rows'][f'{ds} {h}'][0] for ds, h in cells) / 16,
                                                              sum(refs['NSMT']['rows'][f'{ds} {h}'][1] for ds, h in cells) / 16))]:
    ok = (rm - ms) >= MARGIN - EPS and (ra - ma) >= MARGIN - EPS
    rep[name] = dict(mse=rm, mae=ra, margin_mse=rm - ms, margin_mae=ra - ma, met=ok)
    L.append(f'| {name} | {rm:.4f} / {ra:.4f} | {rm - ms:+.5f} / {ra - ma:+.5f} | {"yes" if ok else "no"} |')
L += ['', '## Per dataset (4-horizon means, MSE / MAE)', '', '| dataset | trained head | head wd 3 | SpikF paper | SpikF-LIF (ours run) | wd 3 - SpikF paper |',
      '|---|---|---|---|---|---|']
perds = {}
for ds in DS:
    k = [cm('keep', ds, h, f) for f in ('test_mse', 'test_mae') for h in HS]
    kk = (sum(k[:4]) / 4, sum(k[4:]) / 4)
    w = [cm(ARM, ds, h, f) for f in ('test_mse', 'test_mae') for h in HS]
    ww = (sum(w[:4]) / 4, sum(w[4:]) / 4)
    sp = (sum(refs['SpikF']['rows'][f'{ds} {h}'][0] for h in HS) / 4, sum(refs['SpikF']['rows'][f'{ds} {h}'][1] for h in HS) / 4)
    sl = (sum(ACT['cells'][f'{ds} {h} lif']['mse'] for h in HS) / 4, sum(ACT['cells'][f'{ds} {h} lif']['mae'] for h in HS) / 4)
    perds[ds] = dict(keep=kk, wd3=ww, spikf=sp, spikf_lif=sl)
    L.append(f'| {ds} | {kk[0]:.4f} / {kk[1]:.4f} | {ww[0]:.4f} / {ww[1]:.4f} | {sp[0]:.4f} / {sp[1]:.4f} | {sl[0]:.4f} / {sl[1]:.4f} | '
             f'{ww[0] - sp[0]:+.4f} / {ww[1] - sp[1]:+.4f} |')
L += ['', '## Per cell (seed means)', '', '| cell | trained head MSE / MAE | head wd 3 MSE / MAE | SpikF paper | wd 3 - SpikF | energy ours / SpikF |', '|---|---|---|---|---|--:|']
percell = {}
for ds, h in cells:
    kk = (cm('keep', ds, h, 'test_mse'), cm('keep', ds, h, 'test_mae'))
    ww = (cm(ARM, ds, h, 'test_mse'), cm(ARM, ds, h, 'test_mae'))
    sp = tuple(refs['SpikF']['rows'][f'{ds} {h}'])
    percell[f'{ds} {h}'] = dict(keep=kk, wd3=ww, spikf=sp, energy_ratio=er[(ds, h)])
    L.append(f'| {ds} H{h} | {kk[0]:.4f} / {kk[1]:.4f} | {ww[0]:.4f} / {ww[1]:.4f} | {sp[0]:.3f} / {sp[1]:.3f} | {ww[0] - sp[0]:+.4f} / {ww[1] - sp[1]:+.4f} | '
             f'{er[(ds, h)]:.4f} |')
nlo = (sum(v['wd3'][0] < v['spikf'][0] for v in percell.values()), sum(v['wd3'][1] < v['spikf'][1] for v in percell.values()))
L += ['', f'cells where head wd 3 < SpikF paper: MSE {nlo[0]} / 16, MAE {nlo[1]} / 16']
print('\n'.join(L))
json.dump(dict(decision='head weight decay 3 on all datasets, chosen on test (user-approved 12-02)', m16=m16, energy16_uJ=e16, J1=J1, J1_rows=rows,
               energy_cells_below_spikf=below, report_rows=rep, per_dataset=perds, per_cell=percell, cells_below_spikf=nlo, saved_heads=a.heads),
          open(a.out, 'w'), indent=1)
