"""MODI 2026-12-10 (user 12-10 AD results request): read-only compilation of every AD RESULT line (nsmt_flif_v1/anomaly_detection/
results). Prints markdown fragments + cross-checks (incl. "VERDICT RECOMPUTE") to stdout; stored as results/ad-recompute-20261210.txt.
Writes nothing into the repository.  usage: python -I recompute_ad_verdicts.py > <file>"""
import json, math, os, re, sys
from collections import defaultdict, OrderedDict

R = '/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/anomaly_detection/results'
SEEDS = [42, 7, 2026]
DS = ['SMD', 'MSL', 'SMAP', 'PSM']


def load(suite):
    rows = []
    with open(os.path.join(R, suite, 'raw.txt')) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if not line.startswith('RESULT '):
                print('NON-RESULT LINE', suite, line[:120])
                continue
            d = {}
            for tok in line.split()[1:]:
                k, _, v = tok.partition('=')
                d[k] = v
            d['suite'] = suite
            d['seed'] = int(d['seed'])
            # hyperparameters from the run folder
            m = re.search(r'keep_ratio\+([0-9.]+)\+patch_size\+(\d+)\+time_num_layers\+(\d+)\+embed_dim\+(\d+)\+num_heads\+(\d+)'
                          r'\+alpha\+[0-9.]+\+mlp_ratios\+([0-9.]+)\+epoch\+(\d+)\+lr\+([0-9.e-]+)', d['dir'])
            d['hp'] = m.groups() if m else None
            rows.append(d)
    return rows


SUITES = ['flif-v1-ad', 'flif-v1-ad-sfde', 'flif-v1-ad-sfde-repro', 'flif-v1-ad-ep100', 'flif-v1-ad-hd01', 'flif-v1-ad-hd01-repro',
          'flif-v1-ad-nsmtcap', 'flif-v1-ad-auxhd01', 'flif-v1-ad-auxcap', 'flif-v1-ad-aux-repro', 'flif-v1-ad-sfdecap',
          'flif-v1-ad-nsaux', 'flif-v1-ad-nsaux-repro']
ALL = {s: load(s) for s in SUITES}
SMOKE = ['smoke-ad-20261202', 'smoke-ad-20261202b', 'smoke-adhd01-20261208', 'smoke-adaux-20261209', 'smoke-adnsaux-20261209']

# ---- hyperparameter check per dataset
hp = defaultdict(set)
for s, rows in ALL.items():
    for d in rows:
        hp[(d['ds'], d['cond'])].add((d['hp'][0], d['hp'][1], d['hp'][2], d['hp'][3], d['hp'][5], d['hp'][7]) if d['hp'] else None)
print('## HP (keep_ratio, patch, layers, emb, mlp, lr) per ds/cond')
for k in sorted(hp):
    print(k, sorted(hp[k]))


def pick(suite, cond, ds, extra=None):
    out = {}
    for d in ALL[suite]:
        if d['cond'] == cond and d['ds'] == ds:
            if extra and any(d.get(k) != v for k, v in extra.items()):
                continue
            if d['seed'] in out:
                raise SystemExit(f'dup {suite} {cond} {ds} {d["seed"]}')
            out[d['seed']] = d
    return out


# ---- groups: model x cap -> per dataset (suite, cond)
G = OrderedDict()
G['pop10'] = ('pop LIF (나), cap 10', {ds: ('flif-v1-ad', 'rd_pop_lif_memd') for ds in DS})
G['aux10'] = ('pop LIF (나) + aux, cap 10', {ds: ('flif-v1-ad', 'rd_pop_lif_memd_acc') for ds in DS})
G['sf10'] = ('Spikformer(DE), cap 10', {ds: ('flif-v1-ad-sfde', 'spkall_lif') for ds in DS})
G['popN'] = ('pop LIF (나), NSMT caps', {'SMD': ('flif-v1-ad-ep100', 'rd_pop_lif_memd'), 'MSL': ('flif-v1-ad-nsmtcap', 'rd_pop_lif_memd'),
                                         'SMAP': ('flif-v1-ad-nsmtcap', 'rd_pop_lif_memd'), 'PSM': ('flif-v1-ad-nsmtcap', 'rd_pop_lif_memd')})
G['sfN'] = ('Spikformer(DE), NSMT caps', {'SMD': ('flif-v1-ad-ep100', 'spkall_lif'), 'MSL': ('flif-v1-ad-sfdecap', 'spkall_lif'),
                                          'SMAP': ('flif-v1-ad-sfdecap', 'spkall_lif'), 'PSM': ('flif-v1-ad-sfdecap', 'spkall_lif')})
G['auxN'] = ('pop LIF (나) + aux, cap 100', {'SMD': ('flif-v1-ad-ep100', 'rd_pop_lif_memd_acc'), 'PSM': ('flif-v1-ad-auxcap', 'rd_pop_lif_memd_acc')})
G['recN'] = ('pop LIF (나) + recipe, NSMT caps', {ds: ('flif-v1-ad-hd01', 'rd_pop_lif_memd') for ds in DS})
G['auxrecN'] = ('pop LIF (나) + aux + recipe, cap 100', {ds: ('flif-v1-ad-auxhd01', 'rd_pop_lif_memd_acc') for ds in ['SMD', 'PSM']})
G['nsauxN'] = ('pop LIF (나) + NSMT aux, cap 100', {ds: ('flif-v1-ad-nsaux', 'rd_pop_lif_memd_nsaux') for ds in ['SMD', 'PSM']})

CELLS = {}
for g, (name, m) in G.items():
    for ds, (suite, cond) in m.items():
        c = pick(suite, cond, ds)
        if sorted(c) != sorted(SEEDS):
            raise SystemExit(f'{g} {ds}: seeds {sorted(c)}')
        CELLS[(g, ds)] = c
used = set()
for (g, ds), c in CELLS.items():
    for d in c.values():
        used.add(id(d))
for s in SUITES:
    if s.endswith('-repro'):
        continue
    for d in ALL[s]:
        if id(d) not in used:
            print('UNUSED ROW', s, d['ds'], d['cond'], d['seed'])

# random reference
RAND = json.load(open(os.path.join(R, 'flif-v1-ad-random.json')))


def f(x, nd=2):
    return f'{x:.{nd}f}'


def cell(g, ds, key, scale=100, nd=2):
    c = CELLS.get((g, ds))
    if c is None:
        return None, '—'
    vals = [float(c[s][key]) for s in SEEDS]
    m = sum(vals) / 3
    return m, f'{f(scale * m, nd)} ({" / ".join(f(scale * v, nd) for v in vals)})'


METRICS = [('aucpr', 'AUC-PR (주 지표, threshold 없음)'), ('pa_f1', 'PA-F1 (point-adjusted F1, NSMT Table 9 지표)'),
           ('aucroc', 'AUC-ROC'), ('raw_f1', 'raw F1 (point adjustment 없음)')]
MYTAB = {}
for key, title in METRICS:
    print(f'\n### {title}\n')
    print('| model × 상한 | SMD | MSL | SMAP | PSM | 4개 평균 | SMD·PSM 평균 |')
    print('|---|---|---|---|---|---|---|')
    for g, (name, m) in G.items():
        cs, ms = [], {}
        for ds in DS:
            mm, s = cell(g, ds, key)
            cs.append(s)
            ms[ds] = mm
            MYTAB[(key, g, ds)] = s
        four = f(100 * sum(ms.values()) / 4) if all(v is not None for v in ms.values()) else '—'
        two = f(100 * (ms['SMD'] + ms['PSM']) / 2) if ms['SMD'] is not None and ms['PSM'] is not None else '—'
        MYTAB[(key, g, '4')] = four
        MYTAB[(key, g, '2')] = two
        print(f'| {name} | ' + ' | '.join(cs) + f' | {four} | {two} |')
    rk = {'aucpr': 'aucpr', 'pa_f1': 'pa_f1', 'aucroc': 'aucroc', 'raw_f1': 'raw_f1'}[key]
    rv = {ds: RAND[ds][rk]['mean'] for ds in DS}
    rsd = {ds: RAND[ds][rk]['sd'] for ds in DS}
    print('| uniform random 점수 (5회, ± sd) | ' + ' | '.join(f'{100 * rv[ds]:.2f} ± {100 * rsd[ds]:.2f}' for ds in DS)
          + f' | {100 * sum(rv.values()) / 4:.2f} | {100 * (rv["SMD"] + rv["PSM"]) / 2:.2f} |')
    for ds in DS:
        MYTAB[(key, 'rand', ds)] = f'{100 * rv[ds]:.2f}'
    MYTAB[(key, 'rand', '4')] = f'{100 * sum(rv.values()) / 4:.2f}'
    MYTAB[(key, 'rand', '2')] = f'{100 * (rv["SMD"] + rv["PSM"]) / 2:.2f}'

# ---- cross-check against summary.md metric tables
LABELS = {
    'pop LIF (나)': 'pop10', 'pop LIF (나) + aux': 'aux10', 'Spikformer(DE) (PE off)': 'sf10',
    'pop LIF (나) + recipe (head wd 10, dropout 0.1), NSMT caps': 'recN', 'pop LIF (나), NSMT caps': 'popN',
    'pop LIF (나), cap 10 (12-02, stored)': 'pop10', 'Spikformer(DE) (PE off), cap 10 (12-03, stored; reference)': 'sf10',
    'pop LIF (나) + aux + recipe (head wd 10, dropout 0.1), cap 100': 'auxrecN', 'pop LIF (나) + aux, cap 100': 'auxN',
    'pop LIF (나) + recipe, cap 100 (12-09, stored)': 'recN', 'pop LIF (나), cap 100 (stored)': 'popN',
    'pop LIF (나) + aux, cap 10 (12-02, stored; report)': 'aux10', 'pop LIF (나), cap 10 (12-02, stored; report)': 'pop10',
    'Spikformer(DE) (PE off), NSMT caps': 'sfN', 'Spikformer(DE), cap 10 (12-03, stored; report)': 'sf10',
    'pop LIF (나) + NSMT aux (SMD a 0.2 / keep 0, PSM a 0.9 / keep 0.25)': 'nsauxN',
    'pop LIF (나) + accumulation aux (w 0.1)': 'auxN', 'pop LIF (나), no aux': 'popN',
    'uniform random scores (5 draws)': 'rand', 'uniform random scores (5 draws; reference)': 'rand',
}
SEC = {'## AUC-PR': 'aucpr', '## point-adjusted F1': 'pa_f1', '## AUC-ROC': 'aucroc', '## raw F1': 'raw_f1'}
print('\n## CROSS-CHECK summary.md vs raw.txt')
nchk = 0
for sm in ['flif-v1-ad-summary.md', 'flif-v1-adsf-summary.md', 'flif-v1-ad-hd01-summary.md', 'flif-v1-ad-aux-summary.md',
           'flif-v1-ad-sfdecap-summary.md', 'flif-v1-ad-nsaux-summary.md']:
    key, cols = None, None
    for line in open(os.path.join(R, sm)):
        line = line.rstrip('\n')
        if line.startswith('## '):
            key = None
            for p, k in SEC.items():
                if line.startswith(p):
                    key = k
            cols = None
            continue
        if key and line.startswith('| model |'):
            cols = [c.strip() for c in line.strip('|').split('|')][1:]
            continue
        if key and cols and line.startswith('| ') and not line.startswith('|---'):
            parts = [c.strip() for c in line.strip('|').split('|')]
            lab, vals = parts[0], parts[1:]
            if lab not in LABELS:
                if 'published' not in lab:
                    print('  unmapped label', sm, lab)
                continue
            g = LABELS[lab]
            for col, v in zip(cols, vals):
                if v == '':
                    continue
                ck = {'SMD': 'SMD', 'MSL': 'MSL', 'SMAP': 'SMAP', 'PSM': 'PSM', '4-dataset mean': '4', '2-dataset mean': '2'}[col]
                mine = MYTAB.get((key, g, ck))
                if g == 'rand' and ck in DS:
                    ok = v == mine
                else:
                    ok = v == mine
                nchk += 1
                if not ok:
                    print(f'  MISMATCH {sm} [{key}] {lab} {col}: summary "{v}" vs raw "{mine}"')
print('  cells compared:', nchk)


# ---- energy / firing / epochs / val / time
def m(vals):
    return sum(vals) / len(vals)


print('\n## ENERGY')
print('| model × 상한 | dataset | syn energy µJ | rho_neo | rho_hippo | best epoch / run (42 / 7 / 2026) | val MSE best | time s (평균, 범위) | params | AC op M |')
print('|---|---|---|---|---|---|---|---|---|---|')
EN = {}
for g, (name, mm) in G.items():
    for ds in DS:
        c = CELLS.get((g, ds))
        if c is None:
            continue
        r = [c[s] for s in SEEDS]
        e = m([float(x['syn_energy_uJ']) for x in r])
        EN[(g, ds)] = e
        rn = [x['rho_neo'] for x in r]
        rn_s = '—' if rn[0] in ('None', 'nan', '') else f(m([float(v) for v in rn]), 4)
        rh = f(m([float(x['rho_hippo']) for x in r]), 4)
        be = ', '.join(f'{x["best_epoch"]}/{x["epochs_run"]}' for x in r)
        vm = m([float(x['val_mse_best']) for x in r])
        ts = [int(x['time_s']) for x in r]
        pr = sorted(set(x['params'] for x in r))
        ac = m([float(x['AC_op_M']) for x in r])
        print(f'| {name} | {ds} | {e:.2f} | {rn_s} | {rh} | {be} | {vm:.6f} | {m(ts):.0f} ({min(ts)}–{max(ts)}) | {",".join(pr)} | {ac:.2f} |')
print('\n## ENERGY mean over datasets')
for g, (name, mm) in G.items():
    ds_ = [ds for ds in DS if (g, ds) in EN]
    print(name, {ds: round(EN[(g, ds)], 2) for ds in ds_}, 'mean', round(m([EN[(g, ds)] for ds in ds_]), 2))


# ---- verdict recomputation (paired d)
def pairs(ga, gb, dss, key):
    ds_, ea, eb = [], [], []
    out = []
    per = {}
    for ds in dss:
        a, b = CELLS[(ga, ds)], CELLS[(gb, ds)]
        dd = []
        for s in SEEDS:
            d = float(a[s][key]) - float(b[s][key])
            out.append(d)
            dd.append(d)
            ea.append(float(a[s]['syn_energy_uJ']))
            eb.append(float(b[s]['syn_energy_uJ']))
        per[ds] = m(dd)
    return out, per, m(ea) / m(eb)


COMP = [('A1 aux − pop (cap 10)', 'aux10', 'pop10', DS), ('S1(12-03) pop − SF(DE) (cap 10) = S0', 'pop10', 'sf10', DS),
        ('S2 aux − SF(DE) (cap 10)', 'aux10', 'sf10', DS),
        ('pilot SMD pop: 100 − 10', 'popN', 'pop10', ['SMD']), ('pilot SMD aux: 100 − 10', 'auxN', 'aux10', ['SMD']),
        ('pilot SMD SF: 100 − 10', 'sfN', 'sf10', ['SMD']), ('cap100 SMD pop − SF', 'popN', 'sfN', ['SMD']),
        ('cap100 SMD aux − SF', 'auxN', 'sfN', ['SMD']),
        ('H1 recipe − pop (NSMT caps)', 'recN', 'popN', DS), ('H2 pop NSMT − cap 10 (= C2)', 'popN', 'pop10', DS),
        ('H3 recipe(NSMT) − pop(cap 10)', 'recN', 'pop10', DS),
        ('K1 aux+recipe − aux (cap 100)', 'auxrecN', 'auxN', ['SMD', 'PSM']), ('K2 aux+recipe − recipe', 'auxrecN', 'recN', ['SMD', 'PSM']),
        ('K3 aux − pop (cap 100) = N0', 'auxN', 'popN', ['SMD', 'PSM']), ('K4 aux+recipe − pop', 'auxrecN', 'popN', ['SMD', 'PSM']),
        ('K0 recipe − pop (SMD/PSM)', 'recN', 'popN', ['SMD', 'PSM']),
        ('S1(12-10) pop − SF(DE) (NSMT caps)', 'popN', 'sfN', DS), ('C1 SF(DE): NSMT − cap 10', 'sfN', 'sf10', DS),
        ('N1 NSMT aux − acc aux', 'nsauxN', 'auxN', ['SMD', 'PSM']), ('N2 NSMT aux − pop', 'nsauxN', 'popN', ['SMD', 'PSM'])]
print('\n## VERDICT RECOMPUTE (pp; mean d, pos/neg/zero, energy ratio, per ds)')
for lab, a, b, dss in COMP:
    for key in ['aucpr', 'pa_f1', 'aucroc', 'raw_f1']:
        d, per, er = pairs(a, b, dss, key)
        pos = sum(1 for x in d if x > 0)
        neg = sum(1 for x in d if x < 0)
        print(f'{lab:40s} {key:7s} {100 * m(d):+.2f} {pos}/{neg} (n {len(d)}) E {er:.3f}x  ' +
              ' '.join(f'{k} {100 * v:+.2f}' for k, v in per.items()))

# firing ratios F0-F2
print('\n## FIRING RATIOS (geo mean of per-pair rho_A / rho_B)')
for lab, a, b in [('F1 nsaux / pop', 'nsauxN', 'popN'), ('F2 nsaux / acc', 'nsauxN', 'auxN'), ('F0 acc / pop', 'auxN', 'popN')]:
    for fld in ['rho_neo', 'rho_hippo']:
        rs = []
        per = {}
        for ds in ['SMD', 'PSM']:
            rr = [float(CELLS[(a, ds)][s][fld]) / float(CELLS[(b, ds)][s][fld]) for s in SEEDS]
            rs += rr
            per[ds] = math.exp(m([math.log(x) for x in rr]))
        G_ = math.exp(m([math.log(x) for x in rs]))
        print(f'{lab:18s} {fld:9s} G {G_:.3f} up {sum(1 for x in rs if x > 1)}/{sum(1 for x in rs if x < 1)} ' +
              ' '.join(f'{k} {v:.3f}' for k, v in per.items()))

# ---- test-time Neocortex variants
print('\n## VARIANTS: drop = aucpr - variant_aucpr (pp); per ds mean, runs drop>0 / n; fchg range')
print('| model × 상한 | variant | SMD | MSL | SMAP | PSM | 전체 평균 (drop > 0 / n) | fchg 범위 |')
print('|---|---|---|---|---|---|---|---|')
for g, (name, mm) in G.items():
    if g.startswith('sf'):
        continue
    for var in ['neozero', 'memoff', 'neoshuf']:
        cs, alld, fch = [], [], []
        for ds in DS:
            c = CELLS.get((g, ds))
            if c is None:
                cs.append('—')
                continue
            dd = [float(c[s]['aucpr']) - float(c[s][var + '_aucpr']) for s in SEEDS]
            alld += dd
            fch += [float(c[s][var + '_fchg']) for s in SEEDS]
            cs.append(f'{100 * m(dd):+.3f} ({sum(1 for x in dd if x > 0)}/3)')
        print(f'| {name} | {var} | ' + ' | '.join(cs) + f' | {100 * m(alld):+.3f} ({sum(1 for x in alld if x > 0)} / {len(alld)}) | {min(fch):.3f}–{max(fch):.3f} |')

# SMD+PSM only variant means for groups with 4 ds (to compare with aux / nsaux summaries)
print('\n## VARIANTS SMD+PSM only')
for g in ['popN', 'recN', 'auxN', 'auxrecN', 'nsauxN']:
    for var in ['neozero', 'memoff', 'neoshuf']:
        dd = []
        for ds in ['SMD', 'PSM']:
            c = CELLS[(g, ds)]
            dd += [float(c[s]['aucpr']) - float(c[s][var + '_aucpr']) for s in SEEDS]
        print(g, var, f'{100 * m(dd):+.3f} ({sum(1 for x in dd if x > 0)}/6)')

# ---- gates
print('\n## GATES (fields compared except time_s / sha / dir)')
GATES = [('flif-v1-ad-sfde-repro', 'rd_pop_lif_memd', 'flif-v1-ad'), ('flif-v1-ad-hd01-repro', 'rd_pop_lif_memd', 'flif-v1-ad'),
         ('flif-v1-ad-aux-repro', 'rd_pop_lif_memd_acc', 'flif-v1-ad'), ('flif-v1-ad-nsaux-repro', 'rd_pop_lif_memd', 'flif-v1-ad'),
         ('flif-v1-ad-nsaux-repro', 'spkall_lif', 'flif-v1-ad-sfde')]
for gs, cond, ref in GATES:
    a = pick(gs, cond, 'SMD')[42]
    b = pick(ref, cond, 'SMD')[42]
    ks = [k for k in a if k not in ('time_s', 'sha', 'dir', 'suite', 'hp', 'RESULT')]
    diff = [k for k in ks if a.get(k) != b.get(k)]
    print(gs, cond, 'vs', ref, 'fields', len(ks), 'diff', diff, 'sha', a['sha'], 'aucpr', a['aucpr'], 'pa_f1', a['pa_f1'])

# ---- smoke
print('\n## SMOKE')
for s in SMOKE:
    with open(os.path.join(R, s, 'raw.txt')) as fh:
        for line in fh:
            d = dict(t.partition('=')[::2] for t in line.split()[1:])
            print(s, d['ds'], d['cond'], 'seed', d['seed'], 'ep', d['epochs'], 'hwd', d.get('hwd', '-'), 'nsa', d.get('nsa', '-'),
                  'aucpr', d['aucpr'], 'pa_f1', d['pa_f1'], 'sha', d.get('sha'))

# ---- n_points / anomaly_frac
print('\n## n_points')
for ds in DS:
    c = CELLS[('pop10', ds)]
    print(ds, c[42]['n_points'], c[42]['anomaly_frac'], 'tokens', c[42]['tokens'], 'params', c[42]['params'],
          'sf params', CELLS[('sf10', ds)][42]['params'])
# sha per suite
print('\n## sha per suite')
for s in SUITES:
    print(s, sorted(set(d['sha'] for d in ALL[s])), len(ALL[s]))
