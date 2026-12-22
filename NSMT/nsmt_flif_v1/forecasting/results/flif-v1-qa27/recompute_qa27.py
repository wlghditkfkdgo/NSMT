"""Independent recomputation of the qa27 / E31 judge (coordinator, written from the registered text sections 3, 5, 7 only).

usage: python -I -B recompute_qa27.py <classification/results dir> <decision.json>
Reads raw.txt rows directly, selects stored rows by condition / seed / pe / registered f1 values,
recomputes A1 / A2 / R, verdicts, bar, 4-corner rounding, activation class (8 corners), label,
gate field equality, site rho from neuron_energy.csv, calibration json fields, and scores the
registered predictions; then compares everything with the judge's decision json.
"""
import sys, json, os, csv, itertools, math

RD, DEC = sys.argv[1], sys.argv[2]
J = json.load(open(DEC))
SEEDS = [42, 7, 2026, 123, 1024]

def rows(suite):
    out = []
    for ln in open(os.path.join(RD, suite, 'raw.txt')):
        t = ln.split()
        assert t[0] == 'RESULT', (suite, ln[:40])
        d = {}
        for kv in t[1:]:
            k, v = kv.split('=', 1)
            assert k not in d, (suite, k)
            d[k] = v
        out.append(d)
    return out

def pick(suite, cond, seeds):
    sel = {}
    for r in rows(suite):
        if r['cond'] == cond and int(r['seed']) in seeds and r.get('pe') == '0' and r.get('val') == '0' and r.get('epochs') == '30':
            s = int(r['seed'])
            sel.setdefault(s, []).append(r)
    return sel

# registered stored f1 values (prereg section 3)
REG_F = {42: '0.919580', 7: '0.916718', 2026: '0.915101', 123: '0.918246', 1024: '0.909957'}
REG_M = {42: '0.912847', 7: '0.915086', 2026: '0.912866', 123: '0.912720', 1024: '0.912041'}

def stored(cond, reg, s1, s2):
    a = pick(s1, cond, [42, 7, 2026]); b = pick(s2, cond, [123, 1024])
    out = {}
    for s in SEEDS:
        cand = (a if s in (42, 7, 2026) else b).get(s, [])
        m = [r for r in cand if r['f1'] == reg[s]]
        print(f'   {cond} seed {s}: {len(cand)} candidate rows, {len(m)} with the registered f1')
        assert len(m) >= 1
        # several rows can share f1 only if they are the same run; require identical content apart from time_s/dir
        keys = set().union(*[set(r) for r in m]) - {'time_s', 'dir'}
        assert all(all(r.get(k) == m[0].get(k) for k in keys) for r in m), 'ambiguous stored row'
        out[s] = m[0]
    return out

print('== stored rows')
F = stored('rd_pop_lif_memd', REG_F, 'flif-v1-mitbih-rd', 'flif-v1-mitbih-qa15t')
M = stored('rd_pop_lif_memd_nml', REG_M, 'flif-v1-mitbih-ctl', 'flif-v1-mitbih-qa15t')
mc = rows('flif-v1-mitbih-qa27t')
assert sorted(int(r['seed']) for r in mc) == sorted(SEEDS) and all(r['cond'] == 'rd_pop_lif_memd_nmlcal' for r in mc)
MC = {int(r['seed']): r for r in mc}
assert all(r['sha'] == 'ed2189d07' and r['params'] == '1083264' and r['pe'] == '0' for r in mc)

# gates
def same(a, b):
    ks = (set(a) | set(b)) - {'time_s', 'sha', 'dir'}
    diff = [k for k in ks if a.get(k) != b.get(k)]
    return len(ks), diff
g1 = rows('flif-v1-mitbih-qa27-repro'); assert len(g1) == 1 and g1[0]['cond'] == 'rd_pop_lif_memd_nml' and g1[0]['seed'] == '42'
g2 = rows('flif-v1-mitbih-qa29-repro'); assert len(g2) == 1 and g2[0]['cond'] == 'rd_pop_lif_memd' and g2[0]['seed'] == '42'
n1, d1 = same(g1[0], M[42]); n2, d2 = same(g2[0], F[42])
print(f'== gates: qa27 M gate {n1} fields, diff {d1}, sha {g1[0]["sha"]}; qa29 F gate {n2} fields, diff {d2}, sha {g2[0]["sha"]}')

def f(x): return float(x)
H = 0.0000005  # half of the last printed f1 digit
EH = 0.005     # half of the last printed energy digit

def comp(A, B):
    d = [100 * (f(A[s]['f1']) - f(B[s]['f1'])) for s in SEEDS]
    eA = sum(f(A[s]['syn_energy_uJ']) for s in SEEDS) / 5; eB = sum(f(B[s]['syn_energy_uJ']) for s in SEEDS) / 5
    def judge(dd, ex):
        m = sum(dd) / 5; pos = sum(x > 0 for x in dd); neg = sum(x < 0 for x in dd)
        if abs(m) >= 0.5 and pos >= 4 and m > 0: v = 'better'
        elif abs(m) >= 0.5 and neg >= 4 and m < 0: v = 'worse'
        else: v = 'no clear difference'
        bar = 'pass' if (m >= 0.1 and ex <= 1.5) else 'below'
        rd = 'shown' if v == 'better' else 'reversed' if v == 'worse' else ('bar only' if bar == 'pass' else 'not shown')
        return m, pos, neg, v, bar, rd
    base = judge(d, eA / eB)
    corners = []
    for sf, se in itertools.product((-1, 1), (-1, 1)):
        dd = [x + sf * 2 * H * 100 for x in d]
        ex = (eA + se * EH) / (eB - se * EH)
        corners.append(judge(dd, ex)[3:])
    rounding = 'stable' if all(c == base[3:] for c in corners) else 'withheld'
    return dict(d=d, mean=base[0], pos=base[1], neg=base[2], verdict=base[3], bar=base[4], reading=base[5] if rounding == 'stable' else 'withheld', energy_x=eA / eB, eA=eA, eB=eB, rounding=rounding)

A1 = comp(F, MC); A2 = comp(MC, M); R = comp(F, M)
ident = max(abs(A1['d'][i] + A2['d'][i] - R['d'][i]) for i in range(5))
print('== comparisons (%p)')
for n, c in (('A1 F - Mcal', A1), ('A2 Mcal - M', A2), ('R F - M', R)):
    print(f"   {n}: seeds {' / '.join(f'{x:+.4f}' for x in c['d'])} -> mean {c['mean']:+.5f} ({c['pos']} / {c['neg']}), {c['verdict']}, energy {c['energy_x']:.4f}x ({c['eA']:.3f} / {c['eB']:.3f} uJ), bar {c['bar']}, rounding {c['rounding']}, reading {c['reading']}")
print(f'   max |A1 + A2 - R| per seed: {ident:.2e}')

# activation
rho = {k: sum(f(X[s]['rho_neo']) for s in SEEDS) / 5 for k, X in (('F', F), ('Mcal', MC), ('M', M))}
KEPT, LOW = 0.0283858, 0.0085332
def act(rm): return 'kept' if rm >= KEPT else 'low_at_end' if rm <= LOW else 'partial'
# 8 corners: move each of rho(F), rho(Mcal), rho(M) by half the printed unit (1e-6 / 2); bounds are fixed numbers,
# so only rho(Mcal) matters for the class; we still enumerate all 8.
cls = act(rho['Mcal']); cor = set()
for a, b, c in itertools.product((-1, 1), repeat=3):
    cor.add(act(rho['Mcal'] + b * 0.0000005))
print(f"== activation: rho F {rho['F']:.7f}, Mcal {rho['Mcal']:.7f}, M {rho['M']:.7f}; Mcal / F {rho['Mcal']/rho['F']:.4f}, Mcal / M {rho['Mcal']/rho['M']:.3f}; class {cls}, corners {sorted(cor)}")

# site rho from neuron_energy.csv (final) for the M_cal runs
SITES = {'emb': 'encoding_neo.emb_lif.neuron', 'L0': 'time_block.Mem.0.lif.neuron', 'L1': 'time_block.Mem.1.lif.neuron'}
site = {k: [] for k in SITES}
calib = {}
for s in SEEDS:
    dpath = MC[s]['dir']
    ne = {r['module']: r for r in csv.DictReader(open(os.path.join(dpath, 'log', 'neuron_energy.csv')))}
    for k, mod in SITES.items():
        cands = [m for m in ne if m == mod]
        if not cands:
            cands = [m for m in ne if m.startswith(mod.rsplit('.neuron', 1)[0])]
        assert len(cands) == 1, (s, k, list(ne)[:20])
        site[k].append(float(ne[cands[0]]['rho']))
    cj = json.load(open(os.path.join(dpath, 'log', 'mcal_calib.json')))
    calib[s] = cj
site_mean = {k: sum(v) / 5 for k, v in site.items()}
low_sites = [k for k, v in site_mean.items() if v <= LOW]
print('== final site rho (neuron_energy.csv, 5-seed mean): ' + ', '.join(f'{k} {v:.5f}' for k, v in site_mean.items()) + f'; low sites {low_sites}')
for s in SEEDS:
    print(f'   seed {s}: ' + ', '.join(f'{k} {site[k][SEEDS.index(s)]:.5f}' for k in SITES))

# label (first match)
if 'withheld' in (A1['reading'], A2['reading']) or (len(cor) > 1 and 'low_at_end' in cor): lab = 1
elif cls == 'low_at_end': lab = 2
elif A1['reading'] == 'shown': lab = 3
elif A1['reading'] == 'reversed': lab = 4
elif A2['reading'] == 'shown': lab = 5
elif A2['reading'] == 'reversed': lab = 6
else: lab = 7
cav = []
if len(cor) > 1: cav.append('activation class withheld')
if cls == 'partial': cav.append('partial')
if low_sites: cav.append('low sites ' + ','.join(low_sites))
print(f'== label {lab}, caveats {cav}')

# predictions (section 7)
eM = A2['eB']; eMc = A1['eB']; eF = A1['eA']
pred = [
    ('P1 A1 mean in [-0.30, +0.40]', -0.30 <= A1['mean'] <= 0.40),
    ('P2a A1 verdict no clear difference', A1['verdict'] == 'no clear difference'),
    ('P2b A1 reading not shown', A1['reading'] == 'not shown'),
    ('P3 A1 positive seeds 2-3', 2 <= A1['pos'] <= 3),
    ('P4 A2 mean in [-0.11916, +0.58084] (follows from P1)', -0.11916 <= A2['mean'] <= 0.58084),
    ('P5 A2 verdict no clear difference', A2['verdict'] == 'no clear difference'),
    ('P6 activation partial', cls == 'partial'),
    ('P7 energy M < Mcal < F', eM < eMc < eF),
    ('P8a label 7', lab == 7),
    ('P8b partial caveat present', 'partial' in cav),
]
print('== predictions')
for n, ok in pred: print(f"   {'HIT ' if ok else 'MISS'} {n}")
print(f'   total {sum(ok for _, ok in pred)} / {len(pred)}; energy means M {eM:.3f}, Mcal {eMc:.3f}, F {eF:.3f}')

# calibration json (independent read)
print('== calibration (mcal_calib.json)')
for s in SEEDS:
    cj = calib[s]
    def find(o, key):
        if isinstance(o, dict):
            if key in o: return o[key]
            for v in o.values():
                r = find(v, key)
                if r is not None: return r
        return None
    g = find(cj, 'gains') or find(cj, 'gain')
    print(f'   seed {s}: gains {g}')

# compare with judge
mm = []
def chk(name, a, b, tol=1e-9):
    ok = (abs(a - b) <= tol) if isinstance(a, float) else (a == b)
    if not ok: mm.append((name, a, b))
for n, c in (('A1', A1), ('A2', A2), ('R_F_M', R)):
    jc = J[n]
    for i in range(5): chk(f'{n}.d[{i}]', c['d'][i], jc['d'][i])
    chk(f'{n}.mean', c['mean'], jc['mean_d']); chk(f'{n}.pos', c['pos'], jc['pos']); chk(f'{n}.neg', c['neg'], jc['neg'])
    chk(f'{n}.verdict', c['verdict'], jc['verdict']); chk(f'{n}.bar', c['bar'], jc['bar']); chk(f'{n}.rounding', c['rounding'], jc['rounding'])
    chk(f'{n}.energy_x', c['energy_x'], jc['energy_x']); chk(f'{n}.reading', c['reading'], J['readings'][n])
ja = J['activation']
for k, kk in (('F', 'rho_F'), ('Mcal', 'rho_Mcal'), ('M', 'rho_M')): chk('rho_' + k, rho[k], ja[kk])
chk('activation', cls, ja['verdict']); chk('low_sites', low_sites, J['low_sites'])
chk('label', lab, J['label']['code']); chk('caveats', cav, J['label']['caveats'])
chk('gate1 fields', n1, J['gate']['fields']); chk('gate2 fields', n2, J['gate_F_qa29']['fields'])
chk('gate1 diff', d1, []); chk('gate2 diff', d2, [])
for s in SEEDS:
    for k in SITES: chk(f'site {k} {s}', site[k][SEEDS.index(s)], J['calibration'][str(s)]['final_site_rho'][k], 1e-12)
    for X, nm in ((F, 'F'), (M, 'M'), (MC, 'Mcal')):
        chk(f'cell {nm} {s} f1', X[s]['f1'], J['cells'][nm][str(s)]['f1'])
print(f'\nmismatches vs judge: {len(mm)}')
for x in mm: print('   ', x)
