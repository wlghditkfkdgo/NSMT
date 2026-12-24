# Independent recomputation of the qa33 readings (coordinator), v2 after Codex CA (CA-01, 04, 05, 06).
# v1 (recompute_qa33_v1.py / recompute_qa33_out_v1.txt, kept unchanged) reduced the SHD causal_label to the C1 reading ('bar only');
# the registered result set is {shown, reversed, not shown, withheld} (verdict-based) with reading and bars as separate fields.
# Does not import any judge or registry module. Own parser, own row selection, own rules (from the pre-registered entry 2026-12-24 12:51):
#   5-seed rule: |mean| >= 0.5 %p and >= 4 of 5 seeds in the direction of the mean -> better / worse, else no clear difference
#   bar A: mean >= +0.1 %p and E_A / E_B <= 1.5; bar B: mean <= -0.1 %p and E_B / E_A <= 1.5
#   reading: shown (better), reversed (worse), bar only (bar A), reverse bar only (bar B), bar withheld, withheld, not shown
#   SHD: exact counts / 2,264 (no accuracy boundary); energy corners (syn energy printed with 6 decimals): a bar that changes is withheld.
#   MIT-BIH: macro-F1 (6 decimals) and syn energy (2 decimals); pair 4-corner (F1 A, F1 B, energy A, energy B), interaction 2-corner;
#   a comparison whose verdict / bars / reading change at a corner is withheld as a whole.
# v2 checks (CA-04): every row's field set = its file's common base set + exactly the variant keys of its selector (ht / hippo_T / causal);
#   registered sha per suite; pe present; stored suites picked separately with their own seed lists and merged only if disjoint.
# v2 (CA-05 / 06): SHD energy corners, MIT-BIH interaction corners, MAC scope of the cost labels, K_ms activity from both sources
#   (exactly one data_block.0.ssa.k_lif.neuron row per seed in neuron_energy.csv, and the re-evaluation json), every label branch.
# Usage: python -I -B recompute_qa33.py <classification dir with results/ incl. flif-v1-qa33/runs/>
import json
import os
import sys
from itertools import product

CLS = sys.argv[1]
SEEDS = ['42', '7', '2026', '123', '1024']
VARIANT = ('ht', 'hippo_T', 'causal')
NEW_SHA = 'f543121da'


def stop(msg):
    raise SystemExit(f'STOP: {msg}')


def rows(path):
    out, base = [], None
    with open(path) as f:
        for ln in f:
            ln = ln.rstrip('\n')
            if not ln.startswith('RESULT '):
                stop(f'non-RESULT line in {path}')
            d = {}
            for tok in ln.split(' ')[1:]:
                if not tok:
                    continue
                k, v = tok.split('=', 1)
                if k in d:
                    stop(f'duplicate key {k} in {path}')
                d[k] = v
            b = frozenset(k for k in d if k not in VARIANT)
            if base is None:
                base = b
            elif b != base:
                stop(f'{path}: field set differs between rows ({sorted(b ^ base)})')
            out.append(d)
    return out


def pick(rs, label, sha, seeds, **sel):
    want = {k: v for k, v in sel.items() if v is not None}
    got = {}
    for d in rs:
        if any(k in d and k not in want for k in VARIANT):
            continue
        if all(d.get(k) == v for k, v in want.items()):
            if not d['sha'].startswith(sha):
                stop(f'{label}: sha {d["sha"]} is not {sha}')
            if d['seed'] in got:
                stop(f'{label}: two rows for seed {d["seed"]}')
            got[d['seed']] = d
    if sorted(got) != sorted(seeds):
        stop(f'{label}: seeds {sorted(got)} != {sorted(seeds)}')
    return got


def merge(*parts):
    out = {}
    for p in parts:
        if set(p) & set(out):
            stop('stored parts overlap in seeds')
        out.update(p)
    return out


def verdict(ds):
    m = sum(ds) / len(ds)
    pos = sum(1 for x in ds if x > 0)
    neg = sum(1 for x in ds if x < 0)
    if m >= 0.5 and pos >= 4:
        return 'better'
    if m <= -0.5 and neg >= 4:
        return 'worse'
    return 'no clear difference'


def bars(m, ratio):
    a = 'pass' if (m >= 0.1 and ratio <= 1.5) else 'below'
    b = 'pass' if (m <= -0.1 and 1 / ratio <= 1.5) else 'below'
    return a, b


def reading(v, a, b):
    if v == 'better':
        return 'shown'
    if v == 'worse':
        return 'reversed'
    if a == 'withheld' or b == 'withheld':
        return 'bar withheld'
    if a == 'pass':
        return 'bar only'
    if b == 'pass':
        return 'reverse bar only'
    return 'not shown'


def label_result(v):   # bias / causal / rep / split result set (verdict-based)
    return {'better': 'shown', 'worse': 'reversed'}.get(v, 'not shown')


# ---------------- SHD ----------------
shd_new = rows(os.path.join(CLS, 'results/flif-v1-shd-qa33/raw.txt'))
shd_old = rows(os.path.join(CLS, 'results/flif-v1-shd-qa30/raw.txt'))
if len(shd_new) != 40:
    stop(f'SHD new rows {len(shd_new)}')
for d in shd_new:
    if d['sha'] != NEW_SHA:
        stop('SHD new sha')


def sel(cond, pe='0', causal=None, ht=None):
    return dict(cond=cond, pe=pe, causal=causal, hippo_T=ht)


S = {
    'F4': pick(shd_old, 'F4', '72a795f44', SEEDS, **sel('F')), 'D4': pick(shd_old, 'D4', '72a795f44', SEEDS, **sel('D')),
    'F1': pick(shd_new, 'F1', NEW_SHA, SEEDS, **sel('F', ht='1')), 'F2': pick(shd_new, 'F2', NEW_SHA, SEEDS, **sel('F', ht='2')),
    'D1': pick(shd_new, 'D1', NEW_SHA, SEEDS, **sel('D', ht='1')), 'D2': pick(shd_new, 'D2', NEW_SHA, SEEDS, **sel('D', ht='2')),
    'Fb': pick(shd_new, 'Fb', NEW_SHA, SEEDS, **sel('F', pe='1')), 'Db': pick(shd_new, 'Db', NEW_SHA, SEEDS, **sel('D', pe='1')),
    'Fc': pick(shd_new, 'Fc', NEW_SHA, SEEDS, **sel('F', causal='1')), 'Dc': pick(shd_new, 'Dc', NEW_SHA, SEEDS, **sel('D', causal='1')),
}
if sum(len(S[k]) for k in S if k not in ('F4', 'D4')) != 40:
    stop('SHD: not every new row used exactly once')
for k, v in S.items():
    for d in v.values():
        if not (d['epochs'] == '50' and d['epochs_run'] == '50' and d['n'] == '2264' and d['dataset'] == 'SHD'):
            stop(f'SHD {k}: fixed values')


def cnt(d):
    c = float(d['acc']) * 2264
    r = round(c)
    if abs(c - r) >= 0.02:
        stop(f'SHD acc {d["acc"]} not an exact count')
    return r


EH_SHD = 0.5e-6


def shd_e(k, dev=0.0):
    return sum(float(S[k][s]['syn_energy_uJ']) + dev for s in SEEDS) / 5


def shd_d(a, b):
    return [(cnt(S[a][s]) - cnt(S[b][s])) / 2264 * 100 for s in SEEDS]


SHD_PAIRS = [('A1', 'F4', 'F1'), ('A2', 'F4', 'F2'), ('A3', 'D4', 'D1'), ('A4', 'D4', 'D2'), ('A5', 'F1', 'D1'), ('A6', 'F2', 'D2'),
             ('B1', 'Fb', 'Db'), ('B2', 'F4', 'Db'), ('B3', 'Db', 'D4'), ('B4', 'Fb', 'F4'),
             ('C1', 'F4', 'Dc'), ('C2', 'Dc', 'D4'), ('C3', 'Fc', 'F4'), ('C4', 'Fc', 'Dc'), ('A9', 'F2', 'F1'), ('A10', 'D2', 'D1')]
SHD_INTER = [('A7', ('F1', 'D1'), ('F4', 'D4')), ('A8', ('F2', 'D2'), ('F4', 'D4')), ('B5', ('Fb', 'Db'), ('F4', 'D4')),
             ('C5', ('Fc', 'F4'), ('Dc', 'D4'))]
print('# SHD (exact counts / 2264; seeds 42 / 7 / 2026 / 123 / 1024)')
print('| id | A - B | per seed | mean | + / - | verdict | E ratio (corners) | bar A | bar B | reading |')
print('|---|---|---|---|---|---|---|---|---|---|')
SO = {}
for i, a, b in SHD_PAIRS:
    ds = shd_d(a, b)
    m = sum(ds) / 5
    v = verdict(ds)
    r = shd_e(a) / shd_e(b)
    ra = [shd_e(a, x) / shd_e(b, y) for x, y in ((-EH_SHD, EH_SHD), (EH_SHD, -EH_SHD))]
    bset = {bars(m, x) for x in [r] + ra}
    ba = bb = None
    if len(bset) == 1:
        ba, bb = bars(m, r)
    else:                               # a bar that changes at an energy corner is withheld (accuracy verdict unchanged)
        ba = 'withheld' if len({x[0] for x in bset}) > 1 else bars(m, r)[0]
        bb = 'withheld' if len({x[1] for x in bset}) > 1 else bars(m, r)[1]
    rd = reading(v, ba, bb)
    SO[i] = dict(m=m, v=v, r=r, ra=ra, ba=ba, bb=bb, rd=rd, ds=ds)
    print(f'| {i} | {a} - {b} | {" / ".join(f"{x:+.2f}" for x in ds)} | {m:+.3f} | {sum(x > 0 for x in ds)} / {sum(x < 0 for x in ds)} '
          f'| {v} | {r:.4f}x ({min(ra):.4f} / {max(ra):.4f}) | {ba} | {bb} | {rd} |')
for i, (a1, b1), (a2, b2) in SHD_INTER:
    ds = [x - y for x, y in zip(shd_d(a1, b1), shd_d(a2, b2))]
    m = sum(ds) / 5
    v = verdict(ds)
    SO[i] = dict(m=m, v=v, rd=label_result(v), ds=ds)
    print(f'| {i} | ({a1} - {b1}) - ({a2} - {b2}) | {" / ".join(f"{x:+.2f}" for x in ds)} | {m:+.3f} | '
          f'{sum(x > 0 for x in ds)} / {sum(x < 0 for x in ds)} | {v} | (inter) | | | {SO[i]["rd"]} |')
print()
print('| cond | acc % per seed | mean acc % | mean syn uJ | mean rho_hippo | params | best epoch per seed |')
print('|---|---|---|---|---|---|---|')
for k in S:
    accs = [cnt(S[k][s]) / 2264 * 100 for s in SEEDS]
    rh = sum(float(S[k][s]['rho_hippo']) for s in SEEDS) / 5
    print(f'| {k} | {" / ".join(f"{x:.2f}" for x in accs)} | {sum(accs) / 5:.2f} | {shd_e(k):.2f} | {rh:.6f} | '
          f'{",".join(sorted(set(S[k][s]["params"] for s in SEEDS)))} | {" / ".join(S[k][s]["best_epoch"] for s in SEEDS)} |')
print()
for a, b in [('F1', 'F4'), ('F2', 'F4'), ('D1', 'D4'), ('D2', 'D4'), ('Fb', 'F4'), ('Fc', 'F4'), ('Db', 'D4'), ('Dc', 'D4')]:
    lo, hi = shd_e(a, -EH_SHD) / shd_e(b, EH_SHD), shd_e(a, EH_SHD) / shd_e(b, -EH_SHD)
    print(f'SHD energy {a} / {b} = {shd_e(a) / shd_e(b):.4f} (corners {lo:.4f} / {hi:.4f})')
SHD_MAC = {'F4': '45.5270', 'F1': '18.1786', 'F2': '27.2947'}   # registered (entry section 6 / predictions): every row of F1 (F2) and F4
mac_ok = {k: all(S[k][s]['MAC_op_M'] == v for s in SEEDS) for k, v in SHD_MAC.items()}
print('SHD MAC scope (F4 / F1 / F2 every row = registered):', mac_ok)
lab = {'rep': label_result(SO['A1']['v']) + f' (reading {SO["A1"]["rd"]})'}
for t, i, k in (('th1', 'A1', 'F1'), ('th2', 'A2', 'F2')):
    hi = shd_e(k, EH_SHD) / shd_e('F4', -EH_SHD)
    if SO[i]['v'] == 'better':
        lab[t] = 'not supported (accuracy)'
    elif not (shd_e(k) / shd_e('F4') < 1 and hi < 1):
        lab[t] = 'not supported (cost)'
    elif not (mac_ok[k] and mac_ok['F4']):
        lab[t] = 'withheld (MAC scope)'
    else:
        lab[t] = 'supported'
lab['split'] = {'better': 'supported', 'worse': 'against'}.get(SO['A7']['v'], 'not shown')
lab['bias'] = label_result(SO['B1']['v']) + f' (reading {SO["B1"]["rd"]}, bar A {SO["B1"]["ba"]}, bar B {SO["B1"]["bb"]})'
lab['causal'] = label_result(SO['C1']['v']) + f' (reading {SO["C1"]["rd"]}, bar A {SO["C1"]["ba"]}, bar B {SO["C1"]["bb"]})'
print('SHD labels:', lab)
print()

# ---------------- MIT-BIH ----------------
new = rows(os.path.join(CLS, 'results/flif-v1-mitbih-qa33t/raw.txt'))
if len(new) != 30:
    stop(f'MIT-BIH new rows {len(new)}')
for d in new:
    if d['sha'] != NEW_SHA:
        stop('MIT-BIH new sha')
rd_ = rows(os.path.join(CLS, 'results/flif-v1-mitbih-rd/raw.txt'))
r1_ = rows(os.path.join(CLS, 'results/flif-v1-mitbih-r1/raw.txt'))
q15 = rows(os.path.join(CLS, 'results/flif-v1-mitbih-qa15t/raw.txt'))
S3, N2 = ['42', '7', '2026'], ['123', '1024']


def ms(cond, ht=None):
    return dict(cond=cond, ht=ht, pe='0', val='0', dataset='MITBIH', lr='0.01')


POP, SPK = 'rd_pop_lif_memd', 'spkall_lif'
M = {
    'F4': merge(pick(rd_, 'F4 rd', 'ebcf18399', S3, **ms(POP)), pick(q15, 'F4 qa15t', '6de61f99b', N2, **ms(POP))),
    'D4': merge(pick(r1_, 'D4 r1', '546d16ba5', S3, **ms(SPK)), pick(q15, 'D4 qa15t', '6de61f99b', N2, **ms(SPK))),
    'F1': pick(new, 'F1', NEW_SHA, SEEDS, **ms(POP, '1')), 'F2': pick(new, 'F2', NEW_SHA, SEEDS, **ms(POP, '2')),
    'D1': pick(new, 'D1', NEW_SHA, SEEDS, **ms(SPK, '1')), 'D2': pick(new, 'D2', NEW_SHA, SEEDS, **ms(SPK, '2')),
    'Km': pick(new, 'Km', NEW_SHA, SEEDS, **ms(POP + '_nkm')), 'Kms': pick(new, 'Kms', NEW_SHA, SEEDS, **ms(POP + '_nkms')),
}
if sum(len(M[k]) for k in ('F1', 'F2', 'D1', 'D2', 'Km', 'Kms')) != 30:
    stop('MIT-BIH: not every new row used exactly once')
for k, v in M.items():
    for d in v.values():
        if not (d['epochs'] == '30' and d['epochs_run'] == '30'):
            stop(f'MIT-BIH {k}: epochs')
H = 0.5e-6
EH = 0.005


def mf(k, s, dev=0.0):
    return float(M[k][s]['f1']) + dev


def me(k, dev=0.0):
    return sum(float(M[k][s]['syn_energy_uJ']) + dev for s in SEEDS) / 5


def mit_read(a, b, fa=0.0, fb=0.0, ea=0.0, eb=0.0):
    ds = [100 * (mf(a, s, fa) - mf(b, s, fb)) for s in SEEDS]
    m = sum(ds) / 5
    r = me(a, ea) / me(b, eb)
    v = verdict(ds)
    ba, bb = bars(m, r)
    return ds, m, r, v, ba, bb, reading(v, ba, bb)


MIT_PAIRS = [('A1', 'F4', 'F1'), ('A2', 'F4', 'F2'), ('A3', 'D4', 'D1'), ('A4', 'D4', 'D2'), ('A5', 'F1', 'D1'), ('A6', 'F2', 'D2'),
             ('H1', 'F4', 'Km'), ('H2', 'Km', 'Kms'), ('H3', 'F4', 'Kms'), ('A9', 'F2', 'F1'), ('A10', 'D2', 'D1')]
print('# MIT-BIH (last-epoch test macro-F1 x 100; seeds 42 / 7 / 2026 / 123 / 1024)')
print('| id | A - B | per seed | mean | + / - | verdict | E ratio | bar A | bar B | reading | corners |')
print('|---|---|---|---|---|---|---|---|---|---|---|')
MO = {}
for i, a, b in MIT_PAIRS:
    ds, m, r, v, ba, bb, rd = mit_read(a, b)
    outs = {mit_read(a, b, *c)[3:] for c in product((-H, H), (-H, H), (-EH, EH), (-EH, EH))}
    stable = len(outs) == 1
    MO[i] = dict(m=m, v=v if stable else 'withheld', r=r, ba=ba if stable else 'withheld', bb=bb if stable else 'withheld',
                 rd=rd if stable else 'withheld')
    print(f'| {i} | {a} - {b} | {" / ".join(f"{x:+.4f}" for x in ds)} | {m:+.4f} | {sum(x > 0 for x in ds)} / {sum(x < 0 for x in ds)} '
          f'| {MO[i]["v"]} | {r:.4f}x | {MO[i]["ba"]} | {MO[i]["bb"]} | {MO[i]["rd"]} | {"stable (16 corners)" if stable else "BOUNDARY"} |')
for i, (a1, b1), (a2, b2) in [('A7', ('F1', 'D1'), ('F4', 'D4')), ('A8', ('F2', 'D2'), ('F4', 'D4'))]:
    def inter(sg):   # sg = +1 maximises, -1 minimises the interaction (2-corner)
        return [100 * ((mf(a1, s, sg * H) - mf(b1, s, -sg * H)) - (mf(a2, s, -sg * H) - mf(b2, s, sg * H))) for s in SEEDS]
    ds = inter(0)
    m = sum(ds) / 5
    vs = {verdict(inter(sg)) for sg in (1, -1)} | {verdict(ds)}
    v = verdict(ds) if len(vs) == 1 else 'withheld'
    MO[i] = dict(m=m, v=v, rd=label_result(v) if v != 'withheld' else 'withheld')
    print(f'| {i} | ({a1} - {b1}) - ({a2} - {b2}) | {" / ".join(f"{x:+.4f}" for x in ds)} | {m:+.4f} | '
          f'{sum(x > 0 for x in ds)} / {sum(x < 0 for x in ds)} | {v} | (inter) | | | {MO[i]["rd"]} | '
          f'{"stable (2 corners)" if len(vs) == 1 else "BOUNDARY"} |')
print()
print('| cond | F1 % per seed | mean | mean syn uJ | mean rho_hippo | params | sha |')
print('|---|---|---|---|---|---|---|')
for k in M:
    fs = [100 * mf(k, s) for s in SEEDS]
    rh = sum(float(M[k][s]['rho_hippo']) for s in SEEDS) / 5
    print(f'| {k} | {" / ".join(f"{x:.2f}" for x in fs)} | {sum(fs) / 5:.4f} | {me(k):.3f} | {rh:.6f} | '
          f'{",".join(sorted(set(M[k][s]["params"] for s in SEEDS)))} | {",".join(sorted(set(M[k][s]["sha"] for s in SEEDS)))} |')
print()
for a, b in [('F1', 'F4'), ('F2', 'F4'), ('D1', 'D4'), ('D2', 'D4'), ('Km', 'F4'), ('Kms', 'F4')]:
    lo, hi = me(a, -EH) / me(b, EH), me(a, EH) / me(b, -EH)
    print(f'MIT-BIH energy {a} / {b} = {me(a) / me(b):.4f} (corners {lo:.4f} / {hi:.4f})')
# per-run text copies: run_dir.txt -> folder
RUNS = os.path.join(CLS, 'results/flif-v1-qa33/runs')
bydir = {}
for f in sorted(os.listdir(RUNS)):
    rdir = open(os.path.join(RUNS, f, 'run_dir.txt')).read().strip()
    if rdir in bydir:
        stop('two copies of one run')
    bydir[rdir] = os.path.join(RUNS, f)
MIT_MAC = {'F1': '0.36', 'F2': '0.54', 'D1': '0.20', 'D2': '0.39', 'Km': '2.52', 'Kms': '2.52'}
mmac = {}
for k, want in MIT_MAC.items():
    vals = []
    for s in SEEDS:
        with open(os.path.join(bydir[M[k][s]['dir']], 'final+result.csv')) as f:
            hdr = [x.strip() for x in f.readline().split(',')]
            val = [x.strip() for x in f.readline().split(',')]
        vals.append(dict(zip(hdr, val))['MACop'])
    mmac[k] = all(x == f'{want} M Ops' for x in vals)
print('MIT-BIH MAC (final+result.csv MACop = registered, every row):', mmac)
# K_ms key-LIF activity: neuron_energy.csv (exactly one module row per seed) and the re-evaluation json
ree = json.load(open(os.path.join(CLS, 'results/flif-v1-qa33-mitbih-reeval.json')))['runs']
acts = []
for s in SEEDS:
    d = M['Kms'][s]['dir']
    with open(os.path.join(bydir[d], 'neuron_energy.csv')) as f:
        hdr = f.readline().rstrip('\n').split(',')
        hits = [float(dict(zip(hdr, ln.rstrip('\n').split(',')))['rho']) for ln in f
                if ln.split(',')[0] == 'data_block.0.ssa.k_lif.neuron']
    if len(hits) != 1:
        stop(f'K_ms seed {s}: {len(hits)} k_lif rows')
    rj = [e['k_lif_rho'] for e in ree.values() if e['dir'] == d]
    if len(rj) != 1:
        stop(f'K_ms seed {s}: {len(rj)} re-evaluation entries')
    acts.append((hits[0], rj[0]))
gate = len(acts) == 5 and all(a >= 0.001 and b >= 0.001 for a, b in acts)
print('K_ms key-LIF rho % (neuron_energy / re-eval):', ' / '.join(f'{100 * a:.4g}|{100 * b:.4g}' for a, b in acts), '; gate', gate)
labm = {'rep': label_result(MO['A1']['v']) + f' (reading {MO["A1"]["rd"]})'}
for t, i, k in (('th1', 'A1', 'F1'), ('th2', 'A2', 'F2')):
    hi = me(k, EH) / me('F4', -EH)
    if MO[i]['v'] == 'withheld':
        labm[t] = 'withheld'
    elif MO[i]['v'] == 'better':
        labm[t] = 'not supported (accuracy)'
    elif not hi < 1:
        labm[t] = 'not supported (cost)'
    elif not mmac[k]:
        labm[t] = 'withheld (MAC scope)'
    else:
        labm[t] = 'supported'
labm['split'] = {'better': 'supported', 'worse': 'against'}.get(MO['A7']['v'], 'not shown')
hi_k = me('F4', EH) / me('Km', -EH)
if MO['H1']['v'] == 'withheld':
    labm['cost'] = 'withheld'
elif MO['H1']['v'] == 'worse':
    labm['cost'] = 'not supported (accuracy)'
elif not hi_k < 1:
    labm['cost'] = 'not supported (cost)'
elif not (mmac['Km'] and mmac['Kms']):
    labm['cost'] = 'withheld (MAC scope)'
else:
    labm['cost'] = 'supported'
labm['key'] = MO['H2']['rd'] if gate else 'withheld (activity)'
labm['reference'] = MO['H3']['rd'] if gate else 'withheld (activity)'
print('MIT-BIH labels:', labm)
