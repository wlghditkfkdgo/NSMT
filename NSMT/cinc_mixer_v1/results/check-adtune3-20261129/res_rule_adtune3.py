"""Residual decision of the AD model after the tune3 tuning (2026-11-29, exp/f-lif-pop-v3; no training).
User decision 11-29 (verbatim): "만약 성능 차이가 크다면 G5를 선택하고, 성능 차이가 크지 않다면 'IAND'로 고정하는 것이 스토리텔링
관점에서 좋아", criterion chosen by the user: "AD 판정 규칙". Pre-stated reading (PROJECT_LOG 11-29 04:52): IAND-all is fixed unless it is
clearly worse than the per-dataset residual choice on AUC-PR OR on point-adjusted F1, using the tune3 res-stage rows.
AD rule: per seed r = 100 (A - B) / B; R = mean over MSL / SMAP / PSM of the seed-mean r; A worse = R <= -2 % and >= 6 of 9 pairs lower;
A better = R >= +2 % and >= 6 of 9 higher; else no clear difference.
A = IAND at the final tuned settings of each dataset, B = the per-dataset res selection (selected_res.json). Also reported: ADD vs the
selection, raw F1, syops energy, and mean point-adjusted F1 against the five DNN rows (original papers, summarize_adtune3.PAPER).
Caveats printed with the result: B was picked on seed-mean test AUC-PR among {OR, IAND, ADD}, so B >= A on that metric per dataset by
construction; the stages before res ran with the start residual (MSL / SMAP OR, PSM IAND).
Fails closed (exit 2): missing / duplicate / non-finite rows, energy_check != ok, a SKIP line.
usage (from cinc_mixer_v1/): python -B results/check-adtune3-20261129/res_rule_adtune3.py
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
C = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, C)
os.environ['ADT_SUITE'] = 'flif-v1-ad-tune3'
import adtune as T                                                       # noqa: E402

DSS = ('MSL', 'SMAP', 'PSM')
SEEDS = ('42', '7', '2026')
K = ('aucpr', 'pa_f1', 'raw_f1', 'aucroc', 'syn_energy_uJ')
PAPER_F1 = {'ETSformer': (85.03, 69.50, 91.76), 'PatchTST': (78.70, 68.82, 96.08), 'Informer': (84.06, 69.92, 77.10),
            'Autoformer': (79.05, 71.12, 93.29), 'FEDformer': (78.57, 70.76, 97.23)}      # (MSL, SMAP, PSM) PA-F1, original papers


def stop(m):
    print(f'STOP: {m}')
    sys.exit(2)


raw = os.path.join(T.ROOT, T.SUITE, 'raw.txt')
if any(l.startswith('SKIP') for l in open(raw)):
    stop('SKIP line in tune3 raw.txt')
D = T.index()                                                            # fails closed on duplicates
cur = T.current('res')
sel = json.load(open(os.path.join(T.ROOT, T.SUITE, 'selected_res.json')))['selected']


def arm(res_of):
    out = {}
    for ds in DSS:
        c = T.apply(cur[ds], ('res',), (res_of(ds),))
        if c['norm'] != 'window':
            stop(f'{ds} norm {c["norm"]}')
        v = {}
        for s in SEEDS:
            r = D.get((ds, T.tag(c), s))
            if r is None:
                stop(f'missing {ds} {T.tag(c)} seed {s}')
            v[s] = {k: float(r[k]) for k in K}
            if not all(math.isfinite(x) for x in v[s].values()) or r.get('energy_check') != 'ok':
                stop(f'non-finite / energy_check {ds} {T.tag(c)} {s}')
        out[ds] = dict(tag=T.tag(c), v=v)
    return out


A = {'IAND-all': arm(lambda ds: 'iand'), 'ADD-all': arm(lambda ds: 'add'), 'selection': arm(lambda ds: sel[ds][0])}
m = lambda x: sum(x) / len(x)


def comp(a, b, key):
    rd, flat = [], []
    for ds in DSS:
        r = [100. * (A[a][ds]['v'][s][key] - A[b][ds]['v'][s][key]) / A[b][ds]['v'][s][key] for s in SEEDS]
        rd.append(m(r)); flat += r
    R = m(rd); hi = sum(t > 0 for t in flat); lo = sum(t < 0 for t in flat)
    v = 'A better' if R >= 2 and hi >= 6 else ('A worse' if R <= -2 and lo >= 6 else 'no clear difference')
    e = m([m([A[a][ds]['v'][s]['syn_energy_uJ'] for s in SEEDS]) / m([A[b][ds]['v'][s]['syn_energy_uJ'] for s in SEEDS]) for ds in DSS])
    return dict(A=a, B=b, metric=key, R=R, per_ds=rd, hi=hi, lo=lo, verdict=v, energy=e)


L = ['# AD residual decision on the tune3 res-stage rows (user rule 11-29: IAND fixed unless clearly worse, AD rule)', '',
     'selection (test AUC-PR, per dataset): ' + json.dumps(sel), '',
     '| arm | dataset | tag | AUC-PR % | AUC-ROC % | PA-F1 % | raw F1 % | µJ | PA-F1 per seed (42 / 7 / 2026) |', '|---|---|---|--:|--:|--:|--:|--:|---|']
for n in A:
    for ds in DSS:
        v = A[n][ds]['v']
        L.append(f"| {n} | {ds} | {A[n][ds]['tag']} | " + ' | '.join(f"{100 * m([v[s][k] for s in SEEDS]):.2f}" for k in ('aucpr', 'aucroc', 'pa_f1', 'raw_f1'))
                 + f" | {m([v[s]['syn_energy_uJ'] for s in SEEDS]):.2f} | " + ' / '.join(f"{100 * v[s]['pa_f1']:.2f}" for s in SEEDS) + ' |')
cs = [comp(a, 'selection', k) for a in ('IAND-all', 'ADD-all') for k in ('aucpr', 'pa_f1', 'raw_f1')]
L += ['', '| A vs B | metric | R % | per-dataset r % (MSL / SMAP / PSM) | higher / lower of 9 | verdict | energy A/B |', '|---|---|--:|---|---|---|--:|']
for c in cs:
    L.append(f"| {c['A']} vs {c['B']} | {c['metric']} | {c['R']:+.2f} | " + ' / '.join(f'{t:+.2f}' for t in c['per_ds'])
             + f" | {c['hi']} / {c['lo']} | {c['verdict']} | {c['energy']:.3f} |")
worse = [c['metric'] for c in cs if c['A'] == 'IAND-all' and c['metric'] in ('aucpr', 'pa_f1') and c['verdict'] == 'A worse']
dec = ('per-dataset choice (G5 type) = ' + json.dumps({ds: sel[ds][0] for ds in DSS}) + f' (IAND-all clearly worse on {", ".join(worse)})') if worse \
    else 'IAND fixed (IAND-all not clearly worse on AUC-PR or point-adjusted F1)'
L += ['', f'Decision under the user rule: **{dec}**', '',
      'Caveats: the selection was picked on seed-mean test AUC-PR among OR / IAND / ADD, so it is >= IAND on AUC-PR per dataset by construction;',
      'the stages before res ran with the start residual (MSL / SMAP OR, PSM IAND), which favours OR on MSL / SMAP.', '',
      '## Mean point-adjusted F1 vs the DNN rows (original papers; test-selected tuning = optimistic for ours)', '',
      '| row | MSL | SMAP | PSM | mean of 3 | DNN rows beaten on the mean |', '|---|--:|--:|--:|--:|---|']
for n in ('selection', 'IAND-all'):
    f = [100 * m([A[n][ds]['v'][s]['pa_f1'] for s in SEEDS]) for ds in DSS]
    beat = [d for d, t in PAPER_F1.items() if m(f) > m(t)]
    L.append(f'| {n} | ' + ' | '.join(f'{x:.2f}' for x in f) + f' | {m(f):.2f} | {len(beat)} of 5 ({", ".join(beat) or "none"}) |')
for d, t in PAPER_F1.items():
    L.append(f'| {d} | ' + ' | '.join(f'{x:.2f}' for x in t) + f' | {m(t):.2f} | |')
open(os.path.join(HERE, 'res_rule_adtune3.md'), 'w').write('\n'.join(L) + '\n')
json.dump(dict(selection=sel, comparisons=cs, decision=dec, arms={n: {ds: A[n][ds] for ds in DSS} for n in A}),
          open(os.path.join(HERE, 'res_rule_adtune3.json'), 'w'), indent=1)
print('\n'.join(L))
