"""AD: the five TSLib DNN baselines run in our pipeline vs the LIF SpkMixer (2026-11-29, exp/f-lif-pop-v3; PROJECT_LOG pre-registration;
user 11-29: "TSLib DNN 5개를 ... 우리 모델이 학습 및 평가하는 코드로 학습/평가 ... 그리고 나서 AUC를 비교해보자", "각 모델을 튜닝할
필요는 없어. 원 논문에서 명시하고 있는 setting 값을 그대로 유지하자").
Rows (seed 42 / 7 / 2026, holdout 0, MSL / SMAP / PSM):
  DNN <name>             results/flif-v1-ad-dnn/raw.txt (train_ad.py --dnn, TSLib commit 2665a31, original settings, no tuning)
  SpkMixer tuned (OR)    the tune3 final configuration per dataset (residual OR for all three under the user rule; test-AUC-PR
                         selected = optimistic)
  SpkMixer IAND-all      the tune3 res-stage IAND rows (reference)
  SpkMixer start (G5)    the 11-19 G5 setting (not tuned on the test set; the fairer counterpart of untuned DNNs)
  SF-de                  the 11-18 Spikformer-style rows (lr tuned only)
Comparisons, AD rule (as summarize_adtune3): per seed r = 100 (A - B) / B, R = mean over the three datasets of the seed-mean r;
A better = R >= +2 % and >= 6 of 9 pairs higher, A worse = R <= -2 % and >= 6 of 9 lower, else no clear difference; also the mean
difference of the dataset means (adoption-bar reading: >= +0.001) and the syops energy ratio A / B (DNN energy = module ops only, a
lower bound, so A / B is an upper bound). A in {SpkMixer tuned (OR), SpkMixer start (G5)}, B = each DNN; metrics AUC-PR (main),
AUC-ROC, point-adjusted F1, raw F1.
Reproduction: DNN rerun point-adjusted P / R / F1 next to the paper rows (TimesNet Table 15, One Fits All Table 27).
Fails closed (exit 2): SKIP line, missing / duplicate / non-finite row, energy_check != ok, more than one sha in the DNN suite.
usage (from cinc_mixer_v1/): python -B results/check-addnn-20261129/summarize_addnn.py   (ADD_ROOT: results root, for dry runs)
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
C = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, C)
ROOT = os.environ.get('ADD_ROOT') or os.path.join(C, 'results')
os.environ['ADT_SUITE'] = 'flif-v1-ad-tune3'
os.environ['ADT_ROOT'] = ROOT
import adtune as T                                                       # noqa: E402

OUT = os.environ.get('ADD_OUT') or HERE
SUITE = 'flif-v1-ad-dnn'
DSS = ('MSL', 'SMAP', 'PSM')
SEEDS = ('42', '7', '2026')
DNNS = ('ETSformer', 'PatchTST', 'Informer', 'Autoformer', 'FEDformer')
K = ('pa_p', 'pa_r', 'pa_f1', 'raw_p', 'raw_r', 'raw_f1', 'aucpr', 'aucroc', 'syn_energy_uJ', 'epochs_run', 'best_epoch', 'time_s', 'params')
PAPER = {'ETSformer': ((85.13, 84.93, 85.03), (92.25, 55.75, 69.50), (99.31, 85.28, 91.76)),          # (MSL, SMAP, PSM) x (P, R, F1)
         'PatchTST': ((88.34, 70.96, 78.70), (90.64, 55.46, 68.82), (98.84, 93.47, 96.08)),           # TimesNet Table 15 / OFA Table 27
         'Informer': ((81.77, 86.48, 84.06), (90.11, 57.13, 69.92), (64.27, 96.33, 77.10)),
         'Autoformer': ((77.27, 80.92, 79.05), (90.40, 58.62, 71.12), (99.08, 88.15, 93.29)),
         'FEDformer': ((77.14, 80.07, 78.57), (90.47, 58.10, 70.76), (97.31, 97.16, 97.23))}
FREE_AUCPR = {'random': (10.53, 12.79, 27.75), 'window-mean distance': (14.96, 10.84, 38.12), 'train-deviation distance': (14.02, 10.56, 47.26)}
mean = lambda x: sum(x) / len(x)


def stop(m):
    print(f'STOP: {m}')
    sys.exit(2)


def parse(p):
    return [dict(t.split('=', 1) for t in l.split()[1:] if '=' in t) for l in open(p) if l.startswith('RESULT')]


def vals(r, where):
    v = {k: float(r[k]) for k in K if k in r}
    if set(v) != set(K) or not all(math.isfinite(x) for x in v.values()) or r.get('energy_check') != 'ok':
        stop(f'missing / non-finite field or energy_check != ok: {where}')
    return v


def dnn_rows():
    p = os.path.join(ROOT, SUITE, 'raw.txt')
    if not os.path.exists(p):
        stop(f'{p} missing')
    if any(l.startswith('SKIP') for l in open(p)):
        stop(f'SKIP line in {p}')
    L = parse(p)
    if len({r['sha'] for r in L}) != 1:
        stop(f'more than one sha in {p}: {sorted({r["sha"] for r in L})}')
    out = {n: {ds: {} for ds in DSS} for n in DNNS}
    for r in L:
        n = r['cond'][len('dnn_'):]
        if n not in DNNS or r['ds'] not in DSS or r['seed'] not in SEEDS or r.get('holdout') != '0':
            stop(f'unexpected row {r["cond"]} {r["ds"]} {r["seed"]}')
        if r['seed'] in out[n][r['ds']]:
            stop(f'duplicate row {n} {r["ds"]} {r["seed"]}')
        out[n][r['ds']][r['seed']] = vals(r, f'{n} {r["ds"]} {r["seed"]}')
    for n in DNNS:
        for ds in DSS:
            if sorted(out[n][ds]) != sorted(SEEDS):
                stop(f'missing seeds {n} {ds}: {sorted(out[n][ds])}')
    return out, L[0]['sha']


def spk_rows(cfgs):
    D = T.index()
    out = {}
    for ds in DSS:
        rr = T.three(D, ds, cfgs[ds])
        if rr is None:
            stop(f'missing SpkMixer rows {ds} {T.tag(cfgs[ds])}')
        out[ds] = {r['seed']: vals(r, f'{ds} {r["tag"]} {r["seed"]}') for r in rr}
    return out


def sfde_rows():
    sfl = json.load(open(os.path.join(ROOT, 'flif-v1-ad-sfde', 'selected_lr.json')))['selected']
    L = parse(os.path.join(ROOT, 'flif-v1-ad-sfde', 'raw.txt'))
    out = {}
    for ds in DSS:
        v = {r['seed']: vals(r, f'SF-de {ds} {r["seed"]}') for r in L
             if r['ds'] == ds and r['holdout'] == '0' and r['tag'] == f'spk_ssa_lr{sfl[ds]}_L2_nalif'}
        if sorted(v) != sorted(SEEDS):
            stop(f'SF-de {ds}')
        out[ds] = v
    return out


final = T.current('res')
sel = json.load(open(os.path.join(ROOT, T.SUITE, 'selected_res.json')))['selected']
iand = {}
for ds in DSS:
    final[ds] = T.apply(final[ds], ('res',), tuple(sel[ds]))
    iand[ds] = T.apply(final[ds], ('res',), ('iand',))
    if final[ds]['norm'] != 'window':
        stop(f'{ds} final norm {final[ds]["norm"]}')
DN, SHA = dnn_rows()
TU, IA, ST, SF = 'SpkMixer tuned (OR, test-selected)', 'SpkMixer IAND-all (tune3 res stage)', 'SpkMixer start (11-19 G5)', 'SF-de (11-18, lr only)'
ARM = {TU: spk_rows(final), IA: spk_rows(iand), ST: spk_rows(T.BASE), SF: sfde_rows()}
for n in DNNS:
    ARM[f'DNN {n}'] = DN[n]
summ = {a: {ds: {k: mean([v[ds][s][k] for s in SEEDS]) for k in K} for ds in DSS} for a, v in ARM.items()}


def comp(a, b, key):
    rd, flat, dd, es = [], [], [], []
    for ds in DSS:
        A, B = ARM[a][ds], ARM[b][ds]
        r_ = [100. * (A[s][key] - B[s][key]) / B[s][key] for s in SEEDS]
        rd.append(mean(r_)); flat += r_
        dd.append(summ[a][ds][key] - summ[b][ds][key])
        es.append(summ[a][ds]['syn_energy_uJ'] / summ[b][ds]['syn_energy_uJ'])
    R = mean(rd); hi = sum(t > 0 for t in flat); lo = sum(t < 0 for t in flat)
    v = 'A better' if R >= 2 and hi >= 6 else ('A worse' if R <= -2 and lo >= 6 else 'no clear difference')
    return dict(A=a, B=b, metric=key, R=R, per_ds_r=rd, hi=hi, lo=lo, verdict=v, d_mean=mean(dd), per_ds_d=dd, energy=mean(es))


METRICS = ('aucpr', 'aucroc', 'pa_f1', 'raw_f1')
comps = [comp(a, f'DNN {n}', k) for a in (TU, ST) for k in METRICS for n in DNNS]
P = lambda v: f'{100 * v:.2f}'
L = ['# AD: TSLib DNN baselines in our pipeline vs the LIF SpkMixer (flif-v1-ad-dnn)', '',
     f'DNN suite sha {SHA}; TSLib commit 2665a31; original settings, no tuning. Rules: this file\'s docstring.', '',
     '## AUC-PR / AUC-ROC % (seed means)', '', '| row | MSL | SMAP | PSM | mean AUC-PR | mean AUC-ROC |', '|---|---|---|---|--:|--:|']
for a in ARM:
    L.append(f'| {a} | ' + ' | '.join(f"{P(summ[a][ds]['aucpr'])} / {P(summ[a][ds]['aucroc'])}" for ds in DSS)
             + f" | {mean([100 * summ[a][ds]['aucpr'] for ds in DSS]):.2f} | {mean([100 * summ[a][ds]['aucroc'] for ds in DSS]):.2f} |")
for n, v in FREE_AUCPR.items():
    L.append(f'| training-free {n} (11-03; AUC-PR only) | ' + ' | '.join(f'{x:.2f} / —' for x in v) + f' | {mean(v):.2f} | — |')
L += ['', '## point-adjusted P / R / F1 % (seed means) and the paper rows', '', '| row | MSL | SMAP | PSM | mean F1 |', '|---|---|---|---|--:|']
for a in ARM:
    L.append(f'| {a} | ' + ' | '.join(f"{P(summ[a][ds]['pa_p'])} / {P(summ[a][ds]['pa_r'])} / **{P(summ[a][ds]['pa_f1'])}**" for ds in DSS)
             + f" | {mean([100 * summ[a][ds]['pa_f1'] for ds in DSS]):.2f} |")
for n, t in PAPER.items():
    src = 'One Fits All Table 27' if n == 'PatchTST' else 'TimesNet Table 15'
    L.append(f'| {n} paper ({src}) | ' + ' | '.join(f'{p:.2f} / {r:.2f} / {f:.2f}' for p, r, f in t) + f' | {mean([x[2] for x in t]):.2f} |')
L += ['', '## Reproduction: DNN rerun − paper, point-adjusted F1 %p', '', '| model | MSL | SMAP | PSM | mean |', '|---|--:|--:|--:|--:|']
repro = {}
for n in DNNS:
    d = [100 * summ[f'DNN {n}'][ds]['pa_f1'] - PAPER[n][j][2] for j, ds in enumerate(DSS)]
    repro[n] = d
    L.append(f'| {n} | ' + ' | '.join(f'{x:+.2f}' for x in d) + f' | {mean(d):+.2f} |')
L += ['', '## raw F1 % / syops energy µJ (DNN: module ops only, lower bound) / epochs run / params', '',
      '| row | MSL | SMAP | PSM |', '|---|---|---|---|']
for a in ARM:
    L.append(f'| {a} | ' + ' | '.join(f"{P(summ[a][ds]['raw_f1'])} / {summ[a][ds]['syn_energy_uJ']:.2f} / {summ[a][ds]['epochs_run']:.1f} / {summ[a][ds]['params']:.0f}" for ds in DSS) + ' |')
L += ['', '## Comparisons (AD rule; A vs each DNN)', '', '| metric | A | B | R % | per-dataset r % | higher / lower | verdict | mean Δ | energy A/B (upper bound) |',
      '|---|---|---|--:|---|---|---|--:|--:|']
for c in comps:
    L.append(f"| {c['metric']} | {c['A']} | {c['B']} | {c['R']:+.2f} | " + ' / '.join(f'{t:+.2f}' for t in c['per_ds_r'])
             + f" | {c['hi']} / {c['lo']} | {c['verdict']} | {c['d_mean']:+.4f} | {c['energy']:.3f} |")
count = {}
for a in (TU, ST):
    for k in METRICS:
        cs = [c for c in comps if c['A'] == a and c['metric'] == k]
        count[f'{a} | {k}'] = dict(mean_higher=sum(c['d_mean'] > 0 for c in cs), bar_0001=sum(c['d_mean'] >= 0.001 for c in cs),
                                   better=sum(c['verdict'] == 'A better' for c in cs), worse=sum(c['verdict'] == 'A worse' for c in cs))
L += ['', '## Count over the five DNNs', '', '| A | metric | mean higher | mean higher by >= 0.001 | better (AD rule) | worse (AD rule) |', '|---|---|--:|--:|--:|--:|']
for key, v in count.items():
    a, k = key.split(' | ')
    L.append(f"| {a} | {k} | {v['mean_higher']} / 5 | {v['bar_0001']} / 5 | {v['better']} / 5 | {v['worse']} / 5 |")
os.makedirs(OUT, exist_ok=True)
json.dump(dict(sha=SHA, arms=summ, comparisons=comps, count=count, reproduction=repro, paper=PAPER, free_aucpr=FREE_AUCPR,
               final_tags={ds: T.tag(final[ds]) for ds in DSS}, iand_tags={ds: T.tag(iand[ds]) for ds in DSS}),
          open(os.path.join(OUT, 'summary_addnn.json'), 'w'), indent=1)
open(os.path.join(OUT, 'summary_addnn.md'), 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
