"""Sleep-EDF SpkMixer order test (가): learning-rate selection and final summary (2026-12-01, exp/f-lif-pop-v3; PROJECT_LOG
pre-registration "Sleep-EDF SpkMixer order test (가) + ETT token-mean head (나)"; rules fixed here before any training row exists).

Suite flif-v1-sleep-spk: 5 arms x lr {0.001, 0.003} x folds 0-4 (seed 42) = 50 runs (scripts/run_sleep_spk.sh, tag sl_<arm>_lr<lr>)
  base        LIF SpkMixer (muxlin, IAND), last-token readout
  memoryless  the same, every token-axis neuron of the mixer reset after each token (no context reaches the target token)
  cshuf       the same as base, context epochs in a random order per sample (training: new every epoch; evaluation: fixed)
  sfde        SF-de (SSA with relative position bias)
  sfde_pe0    SF-de without the bias (order-blind over the context)

--stage select (after the pool; validation only): per arm, v(lr) = mean over the 5 folds of the best validation macro-F1
  (best_epoch_val = epoch:score, score = macro-F1); the higher wins; |difference| <= 1e-12 -> lower mean syops energy, then the
  smaller lr. Writes selected.json.
--stage final (after order_eval_sleep.py on the selected tags of base / memoryless / sfde / sfde_pe0): comparisons and verdicts.
  Writes summary_sleepspk.md / .json.

Accuracy rule (the Sleep rule of 11-26): per fold d = 100 (macro-F1_A - macro-F1_B) in %p; mean over the 5 folds; 'A better' if
  mean >= +1.0 %p and >= 4 of 5 folds positive, 'A worse' if <= -1.0 %p and >= 4 negative, else 'no clear difference'. Adoption bar
  (user 11-27): A passes vs B if mean d >= +0.1 %p and the energy ratio (fold-mean syops syn_energy_uJ A / B) <= 1.5.
  At each arm's selected lr: C1 base vs memoryless, C2 base vs cshuf, C3 base vs sfde, C4 base vs sfde_pe0, C5 sfde vs sfde_pe0.
  Report only: the same comparisons at lr 0.001 and at lr 0.003 (both arms at that lr).
Order rule (test-time context shuffle, order_eval_sleep.py, 3 permutations): reliance rho = -d (%p drop of macro-F1 when the
  context order is shuffled). D1 (main) base: 'order used' if mean rho >= 1.0 %p and >= 4 of 5 folds drop, else 'no evidence'.
  D2 paired rho_base - rho_sfde per fold: 'SpkMixer depends more' if mean >= +1.0 %p and >= 4 larger, 'SF-de depends more' if
  <= -1.0 %p and >= 4 smaller, else 'no difference'. memoryless / sfde_pe0 are reported (they cannot see the order: about 0).
Order claim on Sleep-EDF: 'supported with accuracy' if D1 = order used and C2 (base vs cshuf, the same model trained without order)
  passes the adoption bar; 'supported by mechanism only' if D1 = order used but not C2; otherwise 'not supported'.
Fail closed (exit 2, 'STOP: ...'): any SKIP line, a missing / duplicate (arm, lr, fold), a non-finite value or one outside its range,
  more than one sha (or not --sha), selected.json differing from the recomputation, an order JSON with a wrong tag / fold set or an
  unshuffled macro-F1 different from the logged one (1e-6).
usage (from cinc_mixer_v1/): python -B results/check-sleephm-20261201/summarize_sleepspk.py --stage select|final [--sha <sha>]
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
ap.add_argument('--suite', default='flif-v1-sleep-spk')
ap.add_argument('--res_root', default=os.path.join(C, 'results'))
ap.add_argument('--out_dir', default=HERE)
ap.add_argument('--sha', default=None)
a = ap.parse_args()
ARMS = ('base', 'memoryless', 'cshuf', 'sfde', 'sfde_pe0')
ORD = ('base', 'memoryless', 'sfde', 'sfde_pe0')
LRS = ('0.001', '0.003')
FOLDS = ('0', '1', '2', '3', '4')
NUM = ('macro_f1', 'acc', 'syn_energy_uJ', 'f1_0', 'f1_1', 'f1_2', 'f1_3', 'f1_4')


def stop(m):
    print('STOP: ' + m)
    sys.exit(2)


def mean(x):
    return sum(x) / len(x)


def load():
    lines = open(os.path.join(a.res_root, a.suite, 'raw.txt')).read().splitlines()
    if any(l.startswith('SKIP') for l in lines):
        stop('SKIP line in raw.txt')
    rows = [dict(t.split('=', 1) for t in l.split()[1:] if '=' in t) for l in lines if l.startswith('RESULT')]
    shas = {r['sha'] for r in rows}
    if len(shas) != 1 or (a.sha and shas != {a.sha}):
        stop(f'sha labels {sorted(shas)} (want one{", " + a.sha if a.sha else ""})')
    T = {}
    for r in rows:
        arm, lr, f = r.get('arm'), r.get('lr'), r.get('fold')
        if arm not in ARMS or lr not in LRS or f not in FOLDS or r.get('seed') != '42' or r.get('tag') != f'sl_{arm}_lr{lr}':
            stop(f'unexpected row arm={arm} lr={lr} fold={f} seed={r.get("seed")} tag={r.get("tag")}')
        k = (arm, lr, f)
        if k in T:
            stop(f'duplicate {k}')
        v = {}
        for n in NUM:
            x = float(r[n])
            ok = math.isfinite(x) and (x > 0 if n == 'syn_energy_uJ' else 0 <= x <= 1)
            if not ok:
                stop(f'{k} {n}={r[n]}')
            v[n] = x
        be = r.get('best_epoch_val', '')
        try:
            ep, vs = be.split(':')
            v['val'] = float(vs); v['best_epoch'] = int(ep)
        except ValueError:
            stop(f'{k} best_epoch_val={be!r}')
        if not (math.isfinite(v['val']) and 0 <= v['val'] <= 1):
            stop(f'{k} validation score {v["val"]}')
        T[k] = v
    want = [(arm, lr, f) for arm in ARMS for lr in LRS for f in FOLDS]
    miss = [k for k in want if k not in T]
    if miss or len(T) != 50:
        stop(f'{len(T)} rows, missing {miss[:4]}')
    return T, shas.pop()


def select(T):
    sel = {}
    for arm in ARMS:
        v = {lr: mean([T[(arm, lr, f)]['val'] for f in FOLDS]) for lr in LRS}
        en = {lr: mean([T[(arm, lr, f)]['syn_energy_uJ'] for f in FOLDS]) for lr in LRS}
        best = max(v.values())
        tied = [lr for lr in LRS if abs(v[lr] - best) <= 1e-12]
        pick = sorted(tied, key=lambda lr: (en[lr], float(lr)))[0]
        sel[arm] = dict(lr=pick, tag=f'sl_{arm}_lr{pick}', val_mean=v, energy_mean=en)
    return sel


def compare(T, A, la, B, lb):
    d = [100 * (T[(A, la, f)]['macro_f1'] - T[(B, lb, f)]['macro_f1']) for f in FOLDS]
    m, pos, neg = mean(d), sum(x > 0 for x in d), sum(x < 0 for x in d)
    v = 'A better' if m >= 1.0 and pos >= 4 else ('A worse' if m <= -1.0 and neg >= 4 else 'no clear difference')
    en = mean([T[(A, la, f)]['syn_energy_uJ'] for f in FOLDS]) / mean([T[(B, lb, f)]['syn_energy_uJ'] for f in FOLDS])
    dacc = mean([100 * (T[(A, la, f)]['acc'] - T[(B, lb, f)]['acc']) for f in FOLDS])
    return dict(d=d, mean=m, pos=pos, neg=neg, verdict=v, energy=en, d_acc=dacc, adoption=bool(m >= 0.1 and en <= 1.5))


T, SHA = load()
sel = select(T)
os.makedirs(a.out_dir, exist_ok=True)
SP = os.path.join(a.out_dir, 'selected.json')
if a.stage == 'select':
    json.dump(dict(sha=SHA, selected=sel), open(SP, 'w'), indent=1)
    for arm in ARMS:
        print(f'{arm}: lr {sel[arm]["lr"]} (validation macro-F1 ' + ', '.join(f'{lr} {100 * sel[arm]["val_mean"][lr]:.3f}' for lr in LRS) + ')')
    sys.exit(0)

old = json.load(open(SP))['selected']
if {k: (v['lr'], v['tag']) for k, v in old.items()} != {k: (v['lr'], v['tag']) for k, v in sel.items()}:
    stop('selected.json differs from the recomputation')
L = {arm: sel[arm]['lr'] for arm in ARMS}
PAIRS = (('C1 base vs memoryless', 'base', 'memoryless'), ('C2 base vs cshuf', 'base', 'cshuf'), ('C3 base vs sfde', 'base', 'sfde'),
         ('C4 base vs sfde_pe0', 'base', 'sfde_pe0'), ('C5 sfde vs sfde_pe0', 'sfde', 'sfde_pe0'))
cmp_ = {k: compare(T, A, L[A], B, L[B]) for k, A, B in PAIRS}
same = {lr: {k: compare(T, A, lr, B, lr) for k, A, B in PAIRS} for lr in LRS}
OJ = {}
for arm in ORD:
    p = os.path.join(a.out_dir, f'order_{arm}.json')
    if not os.path.exists(p):
        stop(f'missing {p}')
    j = json.load(open(p))
    if j['tag'] != sel[arm]['tag'] or j['suite'] != a.suite:
        stop(f'{p}: tag {j["tag"]} / suite {j["suite"]} (want {sel[arm]["tag"]} / {a.suite})')
    runs = {x['fold']: x for x in j['runs']}
    if sorted(runs) != list(FOLDS) or len(j['runs']) != 5:
        stop(f'{p}: folds {sorted(runs)}')
    for f, x in runs.items():
        lm = T[(arm, L[arm], f)]['macro_f1']
        if abs(x['macro_f1'] - lm) > 1e-6 or not all(math.isfinite(t) for t in x['shuffled']) or len(x['shuffled']) != 3:
            stop(f'{p}: fold {f} unshuffled {x["macro_f1"]} != logged {lm} (or bad shuffled values)')
        if abs(x['d_pp'] - 100 * (mean(x['shuffled']) - x['macro_f1'])) > 1e-9:
            stop(f'{p}: fold {f} d_pp inconsistent')
    OJ[arm] = runs
order = {}
for arm in ORD:
    rho = [-OJ[arm][f]['d_pp'] for f in FOLDS]
    m, dr = mean(rho), sum(x > 0 for x in rho)
    order[arm] = dict(rho=rho, mean=m, folds_drop=dr, max_abs=max(abs(x) for x in rho),
                      verdict='order used' if m >= 1.0 and dr >= 4 else 'no evidence')
D = [order['base']['rho'][i] - order['sfde']['rho'][i] for i in range(5)]
mD, lg, sm = mean(D), sum(t > 0 for t in D), sum(t < 0 for t in D)
d2 = dict(D=D, mean=mD, larger=lg, smaller=sm,
          verdict='SpkMixer depends more' if mD >= 1.0 and lg >= 4 else ('SF-de depends more' if mD <= -1.0 and sm >= 4 else 'no difference'))
d1 = order['base']['verdict']
claim = ('supported with accuracy' if d1 == 'order used' and cmp_['C2 base vs cshuf']['adoption']
         else ('supported by mechanism only' if d1 == 'order used' else 'not supported'))
acc = {}
for arm in ARMS:
    for lr in LRS:
        acc[f'{arm}|{lr}'] = {n: mean([T[(arm, lr, f)][n] for f in FOLDS]) for n in NUM + ('val',)}
        acc[f'{arm}|{lr}']['folds'] = [T[(arm, lr, f)]['macro_f1'] for f in FOLDS]
S = dict(suite=a.suite, sha=SHA, selected={k: (v['lr'], v['tag']) for k, v in sel.items()}, accuracy=acc,
         comparisons=cmp_, same_lr=same, order=order, D1=d1, D2=d2, claim=claim)
json.dump(S, open(os.path.join(a.out_dir, 'summary_sleepspk.json'), 'w'), indent=1)
M = ['# Sleep-EDF SpkMixer order test (suite flif-v1-sleep-spk)', '', '## Learning rate (validation macro-F1, fold mean)', '',
     '| arm | lr 0.001 | lr 0.003 | selected |', '|---|---|---|---|']
for arm in ARMS:
    M.append(f'| {arm} | ' + ' | '.join(f'{100 * sel[arm]["val_mean"][lr]:.2f}' for lr in LRS) + f' | {sel[arm]["lr"]} |')
M += ['', '## Test (selected lr; macro-F1 % per fold 0-4, mean; accuracy; per-class F1 W / N1 / N2 / N3 / REM; syops energy)', '',
      '| arm | lr | folds | macro-F1 | acc | F1 per class | energy uJ |', '|---|---|---|---|---|---|---|']
for arm in ARMS:
    q = acc[f'{arm}|{L[arm]}']
    M.append(f'| {arm} | {L[arm]} | ' + ' / '.join(f'{100 * x:.2f}' for x in q['folds']) + f' | {100 * q["macro_f1"]:.2f} | {100 * q["acc"]:.2f} | '
             + ' / '.join(f'{100 * q[f"f1_{i}"]:.1f}' for i in range(5)) + f' | {q["syn_energy_uJ"]:.3f} |')
M += ['', '## Comparisons (selected lr)', '', '| comparison | d per fold %p | mean | + / - | verdict | d acc %p | energy A/B | adoption |',
      '|---|---|---|---|---|---|---|---|']
for k, c in cmp_.items():
    M.append(f'| {k} | ' + ' / '.join(f'{x:+.2f}' for x in c['d']) + f' | {c["mean"]:+.2f} | {c["pos"]} / {c["neg"]} | {c["verdict"]} | '
             f'{c["d_acc"]:+.2f} | {c["energy"]:.3f} | {"pass" if c["adoption"] else "no"} |')
for lr in LRS:
    M += ['', f'### Report only: both arms at lr {lr}', '', '| comparison | mean d %p | + / - | verdict | energy A/B | adoption |', '|---|---|---|---|---|---|']
    for k, c in same[lr].items():
        M.append(f'| {k} | {c["mean"]:+.2f} | {c["pos"]} / {c["neg"]} | {c["verdict"]} | {c["energy"]:.3f} | {"pass" if c["adoption"] else "no"} |')
M += ['', '## Order (test-time context shuffle, no training; rho = macro-F1 drop %p)', '', '| arm | rho per fold | mean | folds drop | max abs | verdict |',
      '|---|---|---|---|---|---|']
for arm in ORD:
    o = order[arm]
    M.append(f'| {arm} | ' + ' / '.join(f'{x:+.2f}' for x in o['rho']) + f' | {o["mean"]:+.2f} | {o["folds_drop"]} / 5 | {o["max_abs"]:.3f} | {o["verdict"]} |')
M += ['', f'D1 (main) base: **{d1}**', f'D2 rho_base - rho_sfde: ' + ' / '.join(f'{x:+.2f}' for x in D) + f', mean {mD:+.2f} %p, larger {lg} / smaller {sm} -> **{d2["verdict"]}**',
      '', f'Order claim on Sleep-EDF: **{claim}**']
open(os.path.join(a.out_dir, 'summary_sleepspk.md'), 'w').write('\n'.join(M) + '\n')
print('\n'.join(M))
