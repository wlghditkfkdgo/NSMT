"""MODI 2026-12-16 qa17: independent recomputation of the registered comparisons from the raw.txt rows (own parser, own row selection;
summarize_qa17.py is not imported), compared with the judge's decision json, and the scoring of the registered predictions.
usage: python recompute_qa17.py <nsmt_flif_v1 folder holding the qa17 results> <decision json>"""
import json
import os
import re
import statistics as st
import sys

ROOT, DEC = sys.argv[1], sys.argv[2]
F, C = os.path.join(ROOT, 'forecasting', 'results'), os.path.join(ROOT, 'classification', 'results')
SEEDS = ('42', '7', '2026')
MEAN0 = {('ETTh2', '96'): (0.352984, 0.387216), ('ETTh2', '720'): (0.450991, 0.460395),
         ('ETTm2', '96'): (0.229412, 0.307089), ('ETTm2', '720'): (0.433103, 0.418852)}


def rows(path):
    out = []
    for ln in open(path):
        if ln.strip():
            assert ln.startswith('RESULT '), ln[:60]
            out.append(dict(t.split('=', 1) for t in ln.split()[1:]))
    return out


def pick(path, **want):
    """one row per seed whose fields equal want (None = field absent)"""
    got = {}
    for d in rows(path):
        if all((d.get(k) is None) if v is None else d.get(k) == v for k, v in want.items()):
            assert d['seed'] not in got, (path, want, d['seed'])
            got[d['seed']] = d
    assert set(got) == set(SEEDS), (path, want, sorted(got))
    return [got[s] for s in SEEDS]


E18P = os.path.join(F, 'flif-v1-ett-qa17e18', 'raw.txt')
E = {'D24': dict(cond='spkall_lif', puse='none'), 'D83': dict(cond='spkall_lif', puse='all'),
     'F': dict(cond='rd_pop_lif_memd', puse='neo', pmode='real'), 'FR': dict(cond='rd_pop_lif_memd', puse='none'),
     'L': dict(cond='rd_pop_lif_memd_lf', puse='neo'), 'LR': dict(cond='rd_pop_lif_memd_lf', puse='none'),
     'M': dict(cond='rd_pop_lif_memd_nml', puse='none'), 'P': dict(cond='rd_pop_lif_memd_npos', puse='none'),
     'FC': dict(cond='rd_pop_lif_memd', puse='neo', pmode='blank'), 'FS': dict(cond='rd_pop_lif_memd', puse='neo', pmode='shuffle')}
ER = {k: pick(E18P, ds='ETTh2', pl='96', seq_len='336', pe='1', prefix='240', **v) for k, v in E.items()}
assert len(rows(E18P)) == 30

P32P = os.path.join(F, 'flif-v1-ett-qa17p32', 'raw.txt')
assert len(rows(P32P)) == 30
PR = {}
for ds in ('ETTh2', 'ETTm2'):
    for pl in ('96', '720'):
        PR[('F32', ds, pl)] = pick(P32P, cond='rd_pop_lif_memd', ds=ds, pl=pl, patch='32', stride='32')
        PR[('D32', ds, pl)] = pick(P32P, cond='spkall_lif', ds=ds, pl=pl, patch='32', stride='32')
        PR[('F8', ds, pl)] = pick(os.path.join(F, 'flif-v1-ett-hdrop0.1h96' if pl == '96' else 'flif-v1-ett-hdrop0.1', 'raw.txt'),
                                  cond='rd_pop_lif_memd', ds=ds, pl=pl)
        PR[('D8', ds, pl)] = (pick(P32P, cond='spkall_lif', ds=ds, pl=pl, patch=None) if pl == '96' else
                              pick(os.path.join(F, 'flif-v1-ett-hd01-wo96', 'raw.txt'), cond='spkall_lif', ds=ds, pl=pl))

MV, MVB = os.path.join(C, 'flif-v1-mitbih-qa17v', 'raw.txt'), os.path.join(C, 'flif-v1-mitbih-qa17vb', 'raw.txt')
assert len(rows(MV)) == 3 and len(rows(MVB)) == 12
MR = {'F32:0': pick(MV, cond='rd_pop_lif_memd', patch='32', pe='0', val='1'),
      'F32:1': pick(MVB, cond='rd_pop_lif_memd', patch='32', pe='1', val='1'),
      'F16:1': pick(MVB, cond='rd_pop_lif_memd', patch=None, pe='1', val='1'),
      'D32:1': pick(MVB, cond='spkall_lif', patch='32', pe='1', val='1'),
      'D16:1': pick(MVB, cond='spkall_lif', patch=None, pe='1', val='1'),
      'F16:0': pick(os.path.join(C, 'flif-v1-mitbih-tok', 'raw.txt'), cond='rd_pop_lif_memd', patch=None, pe='0', val='1')}


def ett(A, B, need, eff=False):
    f = lambda R, k: [float(d[k]) for d in R]                       # noqa: E731
    r = [a / b - 1 for a, b in zip(f(A, 'mse'), f(B, 'mse'))]
    R = 100 * st.mean(r)
    lo, hi = sum(x < 0 for x in r), sum(x > 0 for x in r)
    v = 'better' if R <= -1 and lo >= need else 'worse' if R >= 1 and hi >= need else 'no clear difference'
    dm = st.mean(f(B, 'mse')) - st.mean(f(A, 'mse')); da = st.mean(f(B, 'mae')) - st.mean(f(A, 'mae'))
    ex = st.mean(f(A, 'syn_energy_uJ')) / st.mean(f(B, 'syn_energy_uJ'))
    o = dict(r=[100 * x for x in r], R=R, lower=lo, verdict=v, margin_mse=dm, margin_mae=da, energy_x=ex,
             bar='pass' if dm >= 0.001 - 1e-12 and da >= 0.001 - 1e-12 and ex <= 1.5 else
             ('energy over' if dm >= 0.001 - 1e-12 and da >= 0.001 - 1e-12 else 'below'))
    if eff:
        w = sum(x <= 0.01 for x in r)
        o.update(within_1pct=w, efficiency='met' if R <= 0.5 and w >= need and ex <= 0.70 else 'not met')
    return o


def mit(A, B):
    d = [100 * (float(a['val_f1']) - float(b['val_f1'])) for a, b in zip(A, B)]
    m = st.mean(d)
    ex = st.mean(float(a['syn_energy_uJ']) for a in A) / st.mean(float(b['syn_energy_uJ']) for b in B)
    v = 'better' if m >= 0.5 and sum(x > 0 for x in d) >= 2 else 'worse' if m <= -0.5 and sum(x < 0 for x in d) >= 2 else 'no clear difference'
    return dict(d=d, mean_d=m, verdict=v, energy_x=ex, bar='pass' if m >= 0.1 and ex <= 1.5 else 'below',
                efficiency='met' if m >= -0.2 and sum(x >= -0.2 for x in d) >= 2 and ex <= 0.70 else 'not met', pos=sum(x > 0 for x in d))


mine = {}
e = lambda a, b: ett(ER[a], ER[b], 3)                                  # noqa: E731
mine['E18 A'] = e('D83', 'D24')
for k in ('F-FR', 'F-P', 'F-FC'):
    a, b = k.split('-'); mine[f'E18 HU {k}'] = e(a, b)
mine['E18 direct F-L'] = e('F', 'L')
for k in ('F-M', 'F-FS', 'L-LR', 'FS-FR', 'FC-FR', 'P-M', 'FR-D24', 'F-D24', 'F-D83'):
    a, b = k.split('-'); mine[f'E18 report {k}'] = e(a, b)
K = [(ds, pl) for ds in ('ETTh2', 'ETTm2') for pl in ('96', '720')]
pp = lambda m: [x for ds, pl in K for x in PR[(m, ds, pl)]]               # noqa: E731
mine['P32 C1 F32-F8'] = ett(pp('F32'), pp('F8'), 8, True)
mine['P32 C2 D32-D8'] = ett(pp('D32'), pp('D8'), 8, True)
mine['P32 C3 F32-D32'] = ett(pp('F32'), pp('D32'), 8, True)
mine['P32 C4 F8-D8'] = ett(pp('F8'), pp('D8'), 8)
for m, a, b in (('F32-F8', 'F32', 'F8'), ('D32-D8', 'D32', 'D8')):
    for ds, pl in K:
        mine[f'P32 cell {m} {ds} H{pl}'] = ett(PR[(a, ds, pl)], PR[(b, ds, pl)], 3)
for k, a, b in (('E1', 'F32:0', 'F16:0'), ('E2', 'F32:1', 'F16:1'), ('E3', 'F32:1', 'D32:1'), ('E4', 'D32:1', 'D16:1'),
                ('E5', 'F32:0', 'D32:1'), ('R1', 'F16:1', 'D16:1'), ('R2', 'F16:1', 'F16:0'), ('R3', 'F32:1', 'F32:0')):
    mine[f'MIT {k}'] = mit(MR[a], MR[b])

# ---- the judge's values
o = json.load(open(DEC))
J = {'E18 A': o['E18']['A'], 'E18 direct F-L': o['E18']['direct']}
J.update({f'E18 HU {k}': v for k, v in o['E18']['HU'].items()})
J.update({f'E18 report {k}': v for k, v in o['E18']['report'].items()})
J.update({'P32 ' + k.replace(' (report)', ''): v for k, v in o['P32']['cmp'].items()})
J.update({f'P32 cell {k}': v for k, v in o['P32']['per_cell'].items()})
mk = {'E1 F32-F16 bias off': 'E1', 'E2 F32-F16 bias on': 'E2', 'E3 F32-D32 bias on': 'E3', 'E4 D32-D16 bias on': 'E4',
      'E5 F32 off - D32 on (report)': 'E5', 'F16 on - D16 on (report)': 'R1', 'F16 bias on - off (report)': 'R2',
      'F32 bias on - off (report)': 'R3'}
J.update({f'MIT {mk[k]}': v for k, v in o['MIT']['cmp'].items()})
assert set(J) == set(mine), sorted(set(J) ^ set(mine))
nv = nr = 0
bad = []
for k, m in mine.items():
    j = J[k]
    for f in m:
        if f in ('r', 'd'):
            ok = len(m[f]) == len(j[f]) and all(abs(a - b) < 1e-9 for a, b in zip(m[f], j[f])); nv += len(m[f])
        elif isinstance(m[f], float):
            ok = abs(m[f] - j[f]) < 1e-9; nv += 1
        else:
            ok = m[f] == j[f]; nr += 1 if f in ('verdict', 'bar', 'efficiency') else 0; nv += 0 if f in ('verdict', 'bar', 'efficiency') else 1
        if not ok:
            bad.append((k, f, m[f], j[f]))
    if j.get('rounding') != 'stable':
        bad.append((k, 'rounding', j.get('rounding')))
print(f'comparisons {len(mine)}; numbers compared {nv}; readings (verdict / bar / efficiency) compared {nr}; mismatches {len(bad)}')
for b in bad:
    print('  MISMATCH', b)

# ---- collapse check (own): ETT rows vs the recent-mean forecast
worst = min((float(d['mse']) / MEAN0[(d['ds'], d['pl'])][0], d['cond'], d.get('puse', ''), d['ds'], d['pl'], d['seed'])
            for R_ in list(ER.values()) + [PR[k] for k in PR if k[0] in ('F32', 'D32') or (k[0] == 'D8' and k[2] == '96')] for d in R_)
col = [(d['cond'], d['seed']) for R_ in ER.values() for d in R_
       if abs(float(d['mse']) / MEAN0[(d['ds'], d['pl'])][0] - 1) <= 1e-3 and abs(float(d['mae']) / MEAN0[(d['ds'], d['pl'])][1] - 1) <= 1e-3]
print(f'collapsed E18 runs: {col or "none"}; highest MSE / recent-mean MSE among new ETT rows: {max(float(d["mse"]) / MEAN0[(d["ds"], d["pl"])][0] for R_ in ER.values() for d in R_):.3f} (E18)')

# ---- labels (own)
A, HU, FL = mine['E18 A'], [mine[f'E18 HU {k}'] for k in ('F-FR', 'F-P', 'F-FC')], mine['E18 direct F-L']
print('E18: stage A', 'passed' if A['verdict'] == 'better' else 'failed', '| history utility', 'passed' if all(h['verdict'] == 'better' for h in HU) else 'failed',
      '| direct F-L', FL['verdict'], '| order (F-FS)', mine['E18 report F-FS']['verdict'], '| practicality (F-FR bar)', HU[0]['bar'])
print('judge E18 label:', o['E18']['label']); print('judge order:', o['E18']['order'], '| practicality:', o['E18']['practicality'])
print('P32 own: F', mine['P32 C1 F32-F8']['verdict'], mine['P32 C1 F32-F8']['efficiency'], '| D', mine['P32 C2 D32-D8']['verdict'], mine['P32 C2 D32-D8']['efficiency'])
print('judge:', o['P32']['label_F'], '|', o['P32']['label_D'])
print('MIT own: E1', mine['MIT E1']['verdict'], mine['MIT E1']['efficiency'], '| E2', mine['MIT E2']['verdict'], mine['MIT E2']['efficiency'])
print('judge:', o['MIT']['label_off'], '|', o['MIT']['label_on'])

# ---- prediction scoring (registered 2026-12-16 01:17, section 4)
P = [('E18 A', ('in', -5, -1), (3, 3), 'better', None), ('E18 HU F-FR', ('in', -1.5, 1), (1, 3), 'no clear difference', None),
     ('E18 HU F-P', ('in', -1, 1.5), (0, 2), 'no clear difference', None), ('E18 HU F-FC', ('in', -1, 1), (1, 2), 'no clear difference', None),
     ('E18 direct F-L', ('abs', 1), (1, 2), 'no clear difference', None), ('E18 report F-FS', ('abs', 1), (1, 2), 'no clear difference', None),
     ('E18 report F-M', ('abs', 1.5), None, 'no clear difference', None),
     ('P32 C1 F32-F8', ('in', -1.5, 2), (4, 8), 'no clear difference', 'met'), ('P32 C2 D32-D8', ('in', -1.5, 2), (4, 8), 'no clear difference', 'met'),
     ('P32 C3 F32-D32', ('abs', 1), (4, 8), 'no clear difference', None),
     ('MIT E1', ('in', -0.4, 0.2), (1, 2), 'no clear difference', 'met'), ('MIT E2', ('in', -0.4, 0.2), (1, 2), 'no clear difference', 'met'),
     ('MIT E3', ('abs', 0.4), (1, 2), 'no clear difference', None), ('MIT E4', ('in', -0.4, 0.2), (1, 2), 'no clear difference', None)]
sm = sd = sv = nd = 0
for k, rng, dr, v, ef in P:
    c = mine[k]
    x = c.get('R', c.get('mean_d'))
    okm = (rng[1] <= x <= rng[2]) if rng[0] == 'in' else abs(x) < rng[1]
    n_better = c['lower'] if 'lower' in c else c['pos']
    okd = None if dr is None else dr[0] <= n_better <= dr[1]
    okv = c['verdict'] == v and (ef is None or c.get('efficiency') == ef)
    sm += okm; sv += okv
    if okd is not None:
        sd += okd; nd += 1
    print(f'  {k:18s} mean {x:+.3f} {"ok" if okm else "WRONG"} | direction {n_better} {"-" if okd is None else ("ok" if okd else "WRONG")} | '
          f'verdict {c["verdict"]}{" / eff " + c.get("efficiency", "") if ef else ""} {"ok" if okv else "WRONG"}')
lab = [o['E18']['label'] == ('stage A passed (the longer input helps the registered Spikformer(DE) setting) but history utility failed (the Neocortex '
                             'state does not beat the boundary reset, the position-only control and the content-free prefix together) -> (라): '
                             're-scope the claim sentences; no dataset / length / bias search to rescue the structure'),
       o['E18']['order'] == 'order sensitivity not shown (history aggregation at most)',
       o['P32']['label_F'] == 'pop LIF (나) ETT: P32 / S32 meets the efficiency criterion (comparable accuracy at <= 0.70x energy); no accuracy claim'
       and o['P32']['label_D'] == 'Spikformer(DE) ETT: P32 / S32 meets the efficiency criterion (comparable accuracy at <= 0.70x energy); no accuracy claim',
       o['MIT']['label_off'] == 'bias off: 6 tokens meet the efficiency criterion (validation stage) -> a VAL=0 5-seed confirmation is registered as a later step'
       and o['MIT']['label_on'] == 'bias on: 6 tokens meet the efficiency criterion (validation stage) -> a VAL=0 5-seed confirmation is registered as a later step']
print(f'predictions: means {sm} / {len(P)}, seed directions {sd} / {nd}, comparison verdicts {sv} / {len(P)}, labels {sum(lab)} / 4 '
      f'(L1 E18 {lab[0]}, L2 order {lab[1]}, L3 P32 {lab[2]}, L4 MIT {lab[3]}); withheld 0')
