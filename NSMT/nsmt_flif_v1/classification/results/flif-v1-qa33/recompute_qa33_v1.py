# Independent recomputation of the qa33 readings (coordinator; written 2026-12-24 after the judges ran).
# Does not import any judge or registry module. Own parser, own row selection, own rules (from the pre-registered entry):
#   5-seed rule: |mean| >= 0.5 %p and >= 4 of 5 seeds in the direction of the mean -> better / worse, else no clear difference
#   bar A: mean >= +0.1 %p and E_A / E_B <= 1.5; bar B: mean <= -0.1 %p and E_B / E_A <= 1.5
#   reading: shown (better), reversed (worse), bar only (bar A), reverse bar only (bar B), not shown
#   SHD: exact counts / 2,264. MIT-BIH: macro-F1 (6 decimals) and syn energy (2 decimals) with 4-corner rounding check.
# Usage: python -I -B recompute_qa33.py <classification dir of the qa33 run worktree>
import os
import sys
from itertools import product

CLS = sys.argv[1]
SEEDS = ['42', '7', '2026', '123', '1024']


def rows(path):
    out = []
    with open(path) as f:
        for ln in f:
            ln = ln.rstrip('\n')
            if not ln.startswith('RESULT '):
                raise SystemExit(f'non-RESULT line in {path}')
            d = {}
            for tok in ln.split(' ')[1:]:
                if not tok:
                    continue
                k, v = tok.split('=', 1)
                if k in d:
                    raise SystemExit(f'duplicate key {k} in {path}')
                d[k] = v
            out.append(d)
    return out


def pick(rs, pred, label):
    got = {}
    for d in rs:
        if pred(d):
            if d['seed'] in got:
                raise SystemExit(f'{label}: two rows for seed {d["seed"]}')
            got[d['seed']] = d
    return got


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
    if a == 'pass':
        return 'bar only'
    if b == 'pass':
        return 'reverse bar only'
    return 'not shown'


# ---------------- SHD ----------------
shd_new = rows(os.path.join(CLS, 'results/flif-v1-shd-qa33/raw.txt'))
shd_old = rows(os.path.join(CLS, 'results/flif-v1-shd-qa30/raw.txt'))
assert len(shd_new) == 40, len(shd_new)


def shd_sel(rs, cond, pe='0', causal=None, ht=None):
    return lambda d: (d['cond'] == cond and d['pe'] == pe and d.get('causal') == causal and d.get('hippo_T') == ht)


S = {
    'F4': pick(shd_old, shd_sel(shd_old, 'F'), 'F4'), 'D4': pick(shd_old, shd_sel(shd_old, 'D'), 'D4'),
    'F1': pick(shd_new, shd_sel(shd_new, 'F', ht='1'), 'F1'), 'F2': pick(shd_new, shd_sel(shd_new, 'F', ht='2'), 'F2'),
    'D1': pick(shd_new, shd_sel(shd_new, 'D', ht='1'), 'D1'), 'D2': pick(shd_new, shd_sel(shd_new, 'D', ht='2'), 'D2'),
    'Fb': pick(shd_new, shd_sel(shd_new, 'F', pe='1'), 'Fb'), 'Db': pick(shd_new, shd_sel(shd_new, 'D', pe='1'), 'Db'),
    'Fc': pick(shd_new, shd_sel(shd_new, 'F', causal='1'), 'Fc'), 'Dc': pick(shd_new, shd_sel(shd_new, 'D', causal='1'), 'Dc'),
}
for k, v in S.items():
    assert sorted(v) == sorted(SEEDS), (k, sorted(v))
    for d in v.values():
        assert d['epochs'] == '50' and d['epochs_run'] == '50' and d['n'] == '2264', k
used = sum(len(S[k]) for k in S if k not in ('F4', 'D4'))
assert used == 40


def cnt(d):
    c = float(d['acc']) * 2264
    r = round(c)
    assert abs(c - r) < 0.02, (d['acc'], c)
    return r


def shd_e(k):
    return sum(float(S[k][s]['syn_energy_uJ']) for s in SEEDS) / 5


def shd_d(a, b):
    return [(cnt(S[a][s]) - cnt(S[b][s])) / 2264 * 100 for s in SEEDS]


SHD_PAIRS = [('A1', 'F4', 'F1'), ('A2', 'F4', 'F2'), ('A3', 'D4', 'D1'), ('A4', 'D4', 'D2'), ('A5', 'F1', 'D1'), ('A6', 'F2', 'D2'),
             ('B1', 'Fb', 'Db'), ('B2', 'F4', 'Db'), ('B3', 'Db', 'D4'), ('B4', 'Fb', 'F4'),
             ('C1', 'F4', 'Dc'), ('C2', 'Dc', 'D4'), ('C3', 'Fc', 'F4'), ('C4', 'Fc', 'Dc'), ('A9', 'F2', 'F1'), ('A10', 'D2', 'D1')]
SHD_INTER = [('A7', ('F1', 'D1'), ('F4', 'D4')), ('A8', ('F2', 'D2'), ('F4', 'D4')), ('B5', ('Fb', 'Db'), ('F4', 'D4')),
             ('C5', ('Fc', 'F4'), ('Dc', 'D4'))]
print('# SHD (exact counts / 2264; seeds 42 / 7 / 2026 / 123 / 1024)')
print('| id | A - B | per seed | mean | + / - | verdict | E ratio | bar A | bar B | reading |')
print('|---|---|---|---|---|---|---|---|---|---|')
SHD_OUT = {}
for i, a, b in SHD_PAIRS:
    ds = shd_d(a, b)
    m = sum(ds) / 5
    r = shd_e(a) / shd_e(b)
    v = verdict(ds)
    ba, bb = bars(m, r)
    rd = reading(v, ba, bb)
    # SHD energy-boundary check: bar decisions at ratio 1.5 exactly (syn energy has 6 decimals; report if within 1e-4)
    flag = ' (energy near 1.5)' if abs(r - 1.5) < 1e-4 or abs(1 / r - 1.5) < 1e-4 else ''
    SHD_OUT[i] = (m, v, rd)
    print(f'| {i} | {a} - {b} | {" / ".join(f"{x:+.2f}" for x in ds)} | {m:+.3f} | {sum(x > 0 for x in ds)} / {sum(x < 0 for x in ds)} '
          f'| {v} | {r:.4f}x{flag} | {ba} | {bb} | {rd} |')
for i, (a1, b1), (a2, b2) in SHD_INTER:
    d1, d2 = shd_d(a1, b1), shd_d(a2, b2)
    ds = [x - y for x, y in zip(d1, d2)]
    m = sum(ds) / 5
    v = verdict(ds)
    rd = {'better': 'shown', 'worse': 'reversed'}.get(v, 'not shown')
    SHD_OUT[i] = (m, v, rd)
    print(f'| {i} | ({a1} - {b1}) - ({a2} - {b2}) | {" / ".join(f"{x:+.2f}" for x in ds)} | {m:+.3f} | '
          f'{sum(x > 0 for x in ds)} / {sum(x < 0 for x in ds)} | {v} | (inter) | | | {rd} |')
print()
print('| cond | acc % per seed | mean acc % | mean syn uJ | mean rho_hippo | params |')
print('|---|---|---|---|---|---|')
for k in S:
    accs = [cnt(S[k][s]) / 2264 * 100 for s in SEEDS]
    rh = sum(float(S[k][s]['rho_hippo']) for s in SEEDS) / 5
    print(f'| {k} | {" / ".join(f"{x:.2f}" for x in accs)} | {sum(accs) / 5:.2f} | {shd_e(k):.2f} | {rh:.6f} | '
          f'{",".join(sorted(set(S[k][s]["params"] for s in SEEDS)))} |')
print()
for a, b in [('F1', 'F4'), ('F2', 'F4'), ('D1', 'D4'), ('D2', 'D4'), ('Fb', 'F4'), ('Fc', 'F4'), ('Db', 'D4'), ('Dc', 'D4')]:
    print(f'SHD energy {a} / {b} = {shd_e(a) / shd_e(b):.4f}')
# SHD labels (registered wording reduced to the decision)
lab = {}
lab['rep'] = 'shown' if SHD_OUT['A1'][1] == 'better' else ('reversed' if SHD_OUT['A1'][1] == 'worse' else 'not shown')
for t, i, k in (('th1', 'A1', 'F1'), ('th2', 'A2', 'F2')):
    cheaper = shd_e(k) / shd_e('F4') < 1
    lab[t] = 'supported' if (SHD_OUT[i][1] != 'better' and cheaper) else 'not supported (accuracy)'
lab['split'] = SHD_OUT['A7'][2]
lab['bias'] = SHD_OUT['B1'][2]
lab['causal'] = SHD_OUT['C1'][2]
print('SHD labels (my reduction):', lab)
print()

# ---------------- MIT-BIH ----------------
new = rows(os.path.join(CLS, 'results/flif-v1-mitbih-qa33t/raw.txt'))
assert len(new) == 30, len(new)
rd_ = rows(os.path.join(CLS, 'results/flif-v1-mitbih-rd/raw.txt'))
r1_ = rows(os.path.join(CLS, 'results/flif-v1-mitbih-r1/raw.txt'))
q15 = rows(os.path.join(CLS, 'results/flif-v1-mitbih-qa15t/raw.txt'))


def msel(cond, ht=None, sha=None):
    return lambda d: d['cond'] == cond and d.get('ht') == ht and d.get('pe', '0') == '0' and (sha is None or d['sha'] == sha)


M = {}
f4 = pick(rd_, msel('rd_pop_lif_memd', sha='ebcf18399'), 'F4 rd')
f4.update(pick(q15, msel('rd_pop_lif_memd', sha='6de61f99b'), 'F4 qa15t'))
d4 = pick(r1_, msel('spkall_lif', sha='546d16ba5'), 'D4 r1')
d4.update(pick(q15, msel('spkall_lif', sha='6de61f99b'), 'D4 qa15t'))
M['F4'], M['D4'] = f4, d4
M['F1'] = pick(new, msel('rd_pop_lif_memd', ht='1'), 'F1')
M['F2'] = pick(new, msel('rd_pop_lif_memd', ht='2'), 'F2')
M['D1'] = pick(new, msel('spkall_lif', ht='1'), 'D1')
M['D2'] = pick(new, msel('spkall_lif', ht='2'), 'D2')
M['Km'] = pick(new, msel('rd_pop_lif_memd_nkm'), 'Km')
M['Kms'] = pick(new, msel('rd_pop_lif_memd_nkms'), 'Kms')
for k, v in M.items():
    assert sorted(v) == sorted(SEEDS), (k, sorted(v))
    for d in v.values():
        assert d['epochs'] == '30' and d['epochs_run'] == '30' and d['val'] == '0' and d['lr'] == '0.01', k
assert sum(len(M[k]) for k in ('F1', 'F2', 'D1', 'D2', 'Km', 'Kms')) == 30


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
MIT_OUT = {}
H = 0.5e-6
for i, a, b in MIT_PAIRS:
    ds, m, r, v, ba, bb, rd = mit_read(a, b)
    outs = set()
    for fa, fb, ea, eb in product((-H, H), (-H, H), (-0.005, 0.005), (-0.005, 0.005)):
        x = mit_read(a, b, fa, fb, ea, eb)
        outs.add((x[3], x[4], x[5]))
    corner = 'stable' if len(outs) == 1 else f'BOUNDARY {sorted(outs)}'
    MIT_OUT[i] = (m, v, rd)
    print(f'| {i} | {a} - {b} | {" / ".join(f"{x:+.4f}" for x in ds)} | {m:+.4f} | {sum(x > 0 for x in ds)} / {sum(x < 0 for x in ds)} '
          f'| {v} | {r:.4f}x | {ba} | {bb} | {rd} | {corner} |')
for i, (a1, b1), (a2, b2) in [('A7', ('F1', 'D1'), ('F4', 'D4')), ('A8', ('F2', 'D2'), ('F4', 'D4'))]:
    ds = [100 * ((mf(a1, s) - mf(b1, s)) - (mf(a2, s) - mf(b2, s))) for s in SEEDS]
    m = sum(ds) / 5
    v = verdict(ds)
    MIT_OUT[i] = (m, v, {'better': 'shown', 'worse': 'reversed'}.get(v, 'not shown'))
    print(f'| {i} | ({a1} - {b1}) - ({a2} - {b2}) | {" / ".join(f"{x:+.4f}" for x in ds)} | {m:+.4f} | '
          f'{sum(x > 0 for x in ds)} / {sum(x < 0 for x in ds)} | {v} | (inter) | | | {MIT_OUT[i][2]} | |')
print()
print('| cond | F1 % per seed | mean | mean syn uJ | mean rho_hippo | params | sha |')
print('|---|---|---|---|---|---|---|')
for k in M:
    fs = [100 * mf(k, s) for s in SEEDS]
    rh = sum(float(M[k][s]['rho_hippo']) for s in SEEDS) / 5
    print(f'| {k} | {" / ".join(f"{x:.2f}" for x in fs)} | {sum(fs) / 5:.3f} | {me(k):.3f} | {rh:.6f} | '
          f'{",".join(sorted(set(M[k][s]["params"] for s in SEEDS)))} | {",".join(sorted(set(M[k][s]["sha"] for s in SEEDS)))} |')
print()
for a, b in [('F1', 'F4'), ('F2', 'F4'), ('D1', 'D4'), ('D2', 'D4'), ('Km', 'F4'), ('Kms', 'F4')]:
    lo = me(a, -0.005) / me(b, 0.005)
    hi = me(a, 0.005) / me(b, -0.005)
    print(f'MIT-BIH energy {a} / {b} = {me(a) / me(b):.4f} (corners {lo:.4f} / {hi:.4f})')
# K_ms key-LIF activity from neuron_energy.csv (data_block.0.ssa.k_lif.neuron rho)
acts = []
for s in SEEDS:
    p = os.path.join(M['Kms'][s]['dir'], 'log', 'neuron_energy.csv')
    with open(p) as f:
        hdr = f.readline().rstrip('\n').split(',')
        for ln in f:
            c = dict(zip(hdr, ln.rstrip('\n').split(',')))
            if c['module'] == 'data_block.0.ssa.k_lif.neuron':
                acts.append(float(c['rho']))
print('K_ms key-LIF rho (%):', ' / '.join(f'{100 * x:.4g}' for x in acts), '; all >= 0.001:', all(x >= 0.001 for x in acts))
labm = {}
labm['rep'] = 'shown' if MIT_OUT['A1'][1] == 'better' else 'not shown'
for t, i, k in (('th1', 'A1', 'F1'), ('th2', 'A2', 'F2')):
    labm[t] = 'supported' if (MIT_OUT[i][1] != 'better' and me(k) < me('F4')) else 'not supported (accuracy)'
labm['split'] = MIT_OUT['A7'][2]
labm['cost'] = 'supported' if (MIT_OUT['H1'][1] != 'worse' and me('F4') < me('Km')) else 'not supported'
labm['key'] = MIT_OUT['H2'][2]
labm['reference'] = MIT_OUT['H3'][2]
print('MIT-BIH labels (my reduction):', labm)
