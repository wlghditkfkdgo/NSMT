# Independent recomputation of the qa35 / E37 accuracy readings (coordinator), v2. v1 (recompute_qa35_v1.py, kept unchanged) was written
# 2026-12-24 before 17:28 KST (its header says ~17:3x: wrong) while the SHD runs were still training and before any qa35 judge output
# existed; I had seen one MIT-BIH raw.txt line (S2 seed 1024) and the seed-42 S2 / S2q neuron_energy.csv for the format before writing it.
# v2 (after the judge outputs and Codex CB, 18:1x) changes only checks and printing (Codex CB-12 / CB-13): report-only rows print numbers
# and energy ratios without verdict / bar / reading; sha = the registered 9-character string exactly (not a prefix); every new row's
# field set = the stored suite's field set of that task; the S2q query LIF row's kind / path / T / neurons_per_sample are checked;
# rho_neo / rho_hippo = the RESULT values within print precision (STOP otherwise); SHD stored F / Q1 / Q0 / Q2 / L / D params and
# params_used checked. v2 after Codex CB2 (18:2x; CB2-01 / CB2-02): SHD correct-count tolerance = 0.5e-6 x 2264 = 0.001132 (x (1 + 1e-6))
# and the count in [0, 2264] (the first v2 draft used 0.0012, looser than the judge); every CSV rho and RESULT rho_neo / rho_hippo must
# be finite and in [0, 1] before the means are compared (the first v2 draft accepted NaN).
# Does not import any judge or registry module. Rules from the registered entry (docs/MODI_PROJECT_LOG.md 2026-12-24 14:50, section 6):
#   5-seed rule: |mean| >= 0.5 %p and >= 4 of 5 seeds of the mean's sign -> better / worse, else no clear difference
#   bar A: mean >= +0.1 %p and E = mean(E_A) / mean(E_B) <= 1.5; bar B: mean <= -0.1 %p and 1 / E <= 1.5
#   reading: shown / reversed / bar only / reverse bar only / not shown (+ withheld / bar withheld)
#   MIT-BIH: f1 (6 decimals), syn_energy_uJ (2 decimals); 4-corner: if verdict, bar or reverse bar changes -> 'withheld'
#     (bar-only flips also make the joint-label input withheld). SHD: exact counts / 2,264; energy corners (6 decimals): bar withheld only.
#   activity: neuron_energy.csv rho of the three soma-free Neocortex sites (encoding_neo.emb_lif, time_block.Mem.0.lif, .Mem.1.lif;
#     kind lif, path neo; MIT-BIH T 11 / 1536, SHD T 100 / 512) and, for S2q, the query LIF (data_block.0.ssa.q_lif.neuron), every seed in
#     [0.001, 0.5]; S2 fail -> G1 / G2 / G3 labels withheld; S2q fail -> G3 withheld.
#   labels soma (G1 S2 - Q1), reference (G2 S2 - F), spike (G3 S2 - S2q): better -> shown, worse -> reversed, withheld, else not shown.
#   joint (G1): any withheld -> withheld; any reversed -> not supported; one shown and the other not reversed -> supported; else not shown.
# Report-only: S2 - Q0, S2q - Q2, S2q - F, S2q - Q1, Q1 - F (+ SHD S2 - D, S2 - L); interaction (S2 - S2q) - (Q1 - Q2) without verdict.
# Usage: python -I -B recompute_qa35.py <classification dir of the qa35 run worktree>
import math
import os
import sys
from itertools import product

CLS = sys.argv[1]
SEEDS = ['42', '7', '2026', '123', '1024']
S3, N2 = ['42', '7', '2026'], ['123', '1024']
NEW = '81f03ddc9'
VARIANT = ('ht', 'hippo_T', 'causal')
SITES = ['encoding_neo.emb_lif', 'time_block.Mem.0.lif', 'time_block.Mem.1.lif']
QLIF = 'data_block.0.ssa.q_lif.neuron'


def stop(m):
    raise SystemExit(f'STOP: {m}')


def rows(path):
    out, base = [], None
    for ln in open(path):
        ln = ln.rstrip('\n')
        if not ln.startswith('RESULT '):
            stop(f'non-RESULT line in {path}')
        d = {}
        for t in ln.split(' ')[1:]:
            if t:
                k, v = t.split('=', 1)
                if k in d:
                    stop(f'duplicate {k} in {path}')
                d[k] = v
        b = frozenset(k for k in d if k not in VARIANT)
        if base is None:
            base = b
        elif b != base:
            stop(f'{path}: field sets differ')
        out.append(d)
    return out


def fields(rs):
    return frozenset(k for k in rs[0] if k not in VARIANT)


def pick(rs, label, sha, seeds, **want):
    got = {}
    for d in rs:
        if any(k in d for k in VARIANT):
            continue
        if all(d.get(k) == v for k, v in want.items()):
            if d['sha'] != sha:
                stop(f'{label}: sha {d["sha"]} != {sha}')
            if d['seed'] in got:
                stop(f'{label}: duplicate seed {d["seed"]}')
            got[d['seed']] = d
    if sorted(got) != sorted(seeds):
        stop(f'{label}: seeds {sorted(got)}')
    return got


def merge(*ps):
    out = {}
    for p in ps:
        if set(p) & set(out):
            stop('overlapping stored parts')
        out.update(p)
    return out


def verdict(ds):
    m = sum(ds) / len(ds)
    pos, neg = sum(x > 0 for x in ds), sum(x < 0 for x in ds)
    return 'better' if m >= 0.5 and pos >= 4 else 'worse' if m <= -0.5 and neg >= 4 else 'no clear difference'


def bars(m, r):
    return ('pass' if m >= 0.1 and r <= 1.5 else 'below'), ('pass' if m <= -0.1 and 1 / r <= 1.5 else 'below')


def reading(v, a, b):
    if v == 'better':
        return 'shown'
    if v == 'worse':
        return 'reversed'
    if 'withheld' in (a, b):
        return 'bar withheld'
    return 'bar only' if a == 'pass' else 'reverse bar only' if b == 'pass' else 'not shown'


def res(v):
    return {'better': 'shown', 'worse': 'reversed', 'withheld': 'withheld'}.get(v, 'not shown')


def activity(d, task):
    p = os.path.join(d, 'log', 'neuron_energy.csv')
    with open(p) as f:
        hdr = f.readline().rstrip('\n').split(',')
        rr = [dict(zip(hdr, ln.rstrip('\n').split(','))) for ln in f]
    by = {}
    for r in rr:
        if r['module'] in by:
            stop(f'duplicate module {r["module"]} in {p}')
        by[r['module']] = r
    T, N = ('11', '1536.0') if task == 'MIT' else ('100', '512.0')
    for r in rr:
        v = float(r['rho'])
        if not (math.isfinite(v) and 0.0 <= v <= 1.0):
            stop(f'{p}: rho {r["rho"]} of {r["module"]} not finite in [0, 1]')
    out = {}
    for s in SITES:
        r = by.get(s)
        if r is None or r['kind'] != 'lif' or r['path'] != 'neo' or r['T'] != T or r['neurons_per_sample'] != N:
            stop(f'{p}: site {s} missing or wrong kind / path / T / N')
        out[s] = float(r['rho'])
    hT, hN = ('4', '4224.0') if task == 'MIT' else ('4', '12800.0')
    if QLIF in by:
        r = by[QLIF]
        if r['kind'] != 'lif' or r['path'] != 'hippo' or r['T'] != hT or r['neurons_per_sample'] != hN:
            stop(f'{p}: query LIF row kind / path / T / N')
        out[QLIF] = float(r['rho'])
    hip = [r for r in rr if r['path'] == 'hippo']
    if any(r['kind'] != 'lif' or r['T'] != hT or r['neurons_per_sample'] != hN for r in hip):
        stop(f'{p}: hippo rows kind / T / N')
    out['_hippo_mean'] = sum(float(r['rho']) for r in hip) / len(hip)
    out['_neo_rows'] = sorted(r['module'] for r in rr if r['path'] == 'neo')
    return out


def act_check(rowsets, cond, task, need_q):
    vals, ok = {}, True
    for s in SEEDS:
        a = activity(rowsets[s]['dir'], task)
        if a.pop('_neo_rows') != sorted(SITES):
            stop(f'{task} {cond} seed {s}: neo rows are not the three sites')
        hm = a.pop('_hippo_mean')
        for key in ('rho_neo', 'rho_hippo'):
            v = float(rowsets[s][key])
            if not (math.isfinite(v) and 0.0 <= v <= 1.0):
                stop(f'{task} {cond} seed {s}: RESULT {key} {rowsets[s][key]} not finite in [0, 1]')
        nm = sum(a[x] for x in SITES) / 3
        if abs(nm - float(rowsets[s]['rho_neo'])) > 5e-7 + 1e-12 or abs(hm - float(rowsets[s]['rho_hippo'])) > 5e-7 + 1e-12:
            stop(f'{task} {cond} seed {s}: CSV means {nm} / {hm} vs RESULT rho_neo {rowsets[s]["rho_neo"]} / rho_hippo {rowsets[s]["rho_hippo"]}')
        if need_q and QLIF not in a:
            stop(f'{task} {cond} seed {s}: query LIF row missing')
        if not need_q and QLIF in a:
            stop(f'{task} {cond} seed {s}: unexpected query LIF row')
        vals[s] = a
        ok = ok and all(0.001 <= x <= 0.5 for x in a.values())
    return ok, vals


def report_act(name, vals):
    for s in SEEDS:
        print(f'  {name} seed {s}: ' + ', '.join(f'{k.split(".")[-2] if k.endswith("neuron") else k} {100 * v:.3f} %' for k, v in vals[s].items()))


OUT = {}

# ---------------- MIT-BIH ----------------
R = os.path.join(CLS, 'results')
mn = rows(f'{R}/flif-v1-mitbih-qa35t/raw.txt')
if len(mn) != 10 or any(d['sha'] != NEW for d in mn):
    stop('MIT-BIH new rows')
rd_, q15, q31 = rows(f'{R}/flif-v1-mitbih-rd/raw.txt'), rows(f'{R}/flif-v1-mitbih-qa15t/raw.txt'), rows(f'{R}/flif-v1-mitbih-qa31t/raw.txt')
POP = 'rd_pop_lif_memd'


def mw(cond):
    return dict(cond=cond, pe='0', val='0', dataset='MITBIH', lr='0.01', epochs='30', epochs_run='30')


M = {'F': merge(pick(rd_, 'F rd', 'ebcf18399', S3, **mw(POP)), pick(q15, 'F qa15t', '6de61f99b', N2, **mw(POP))),
     'Q0': pick(q31, 'Q0', 'a35181d8b', SEEDS, **mw(POP + '_q0')), 'Q1': pick(q31, 'Q1', 'a35181d8b', SEEDS, **mw(POP + '_q1')),
     'Q2': pick(q31, 'Q2', 'a35181d8b', SEEDS, **mw(POP + '_q2')),
     'S2': pick(mn, 'S2', NEW, SEEDS, **mw(POP + '_dend')), 'S2q': pick(mn, 'S2q', NEW, SEEDS, **mw(POP + '_dendq'))}
if not (fields(mn) == fields(q31)):
    stop('MIT-BIH new rows field set != stored qa31t field set')
for k, want in (('S2', '1673088'), ('S2q', '1673088'), ('Q1', '1673088'), ('Q2', '1673088'), ('F', '1083264'), ('Q0', '1230720')):
    if {M[k][s]['params'] for s in SEEDS} != {want}:
        stop(f'MIT-BIH {k} params')
H, EH = 0.5e-6, 0.005


def mf(k, s, dv=0.0):
    return float(M[k][s]['f1']) + dv


def me(k, dv=0.0):
    return sum(float(M[k][s]['syn_energy_uJ']) + dv for s in SEEDS) / 5


def mread(a, b, fa=0.0, fb=0.0, ea=0.0, eb=0.0):
    ds = [100 * (mf(a, s, fa) - mf(b, s, fb)) for s in SEEDS]
    m = sum(ds) / 5
    r = me(a, ea) / me(b, eb)
    v = verdict(ds)
    ba, bb = bars(m, r)
    return ds, m, r, v, ba, bb


print('# MIT-BIH (last-epoch test macro-F1 x 100; seeds 42 / 7 / 2026 / 123 / 1024)')
print('| id | A - B | per seed | mean | + / - | verdict | E ratio [interval] | bar A | bar B | reading | corners |')
print('|---|---|---|---|---|---|---|---|---|---|---|')
for i, a, b in [('G1', 'S2', 'Q1'), ('G2', 'S2', 'F'), ('G3', 'S2', 'S2q'), ('r S2-Q0', 'S2', 'Q0'), ('r S2q-Q2', 'S2q', 'Q2'),
                ('r S2q-F', 'S2q', 'F'), ('r S2q-Q1', 'S2q', 'Q1'), ('r Q1-F', 'Q1', 'F')]:
    ds, m, r, v, ba, bb = mread(a, b)
    outs = {mread(a, b, *c)[3:] for c in product((-H, H), (-H, H), (-EH, EH), (-EH, EH))}
    lo, hi = me(a, -EH) / me(b, EH), me(a, EH) / me(b, -EH)
    stable = len(outs) == 1
    vv, rd = (v, reading(v, ba, bb)) if stable else ('withheld', 'withheld')
    OUT[('MIT', i)] = dict(m=m, v=vv, rd=rd, r=r, lo=lo, hi=hi)
    ro = i.startswith('r ')
    print(f'| {i} | {a} - {b} | {" / ".join(f"{x:+.4f}" for x in ds)} | {m:+.4f} | {sum(x > 0 for x in ds)} / {sum(x < 0 for x in ds)} | '
          f'{"(report only)" if ro else vv} | {r:.4f}x [{lo:.4f}, {hi:.4f}] | {"" if ro else (ba if stable else "withheld")} | '
          f'{"" if ro else (bb if stable else "withheld")} | {"" if ro else rd} | {"" if ro else ("stable" if stable else "BOUNDARY")} |')
it = [100 * ((mf('S2', s) - mf('S2q', s)) - (mf('Q1', s) - mf('Q2', s))) for s in SEEDS]
print(f'| inter | (S2 - S2q) - (Q1 - Q2) | {" / ".join(f"{x:+.4f}" for x in it)} | {sum(it) / 5:+.4f} | '
      f'{sum(x > 0 for x in it)} / {sum(x < 0 for x in it)} | (report only, no verdict) | | | | | |')
print()
print('| cond | F1 % per seed | mean | mean syn uJ | mean rho_neo | mean rho_hippo | params |')
print('|---|---|---|---|---|---|---|')
for k in M:
    fs = [100 * mf(k, s) for s in SEEDS]
    print(f'| {k} | {" / ".join(f"{x:.2f}" for x in fs)} | {sum(fs) / 5:.4f} | {me(k):.3f} | '
          f'{sum(float(M[k][s]["rho_neo"]) for s in SEEDS) / 5:.6f} | {sum(float(M[k][s]["rho_hippo"]) for s in SEEDS) / 5:.6f} | '
          f'{M[k]["42"]["params"]} |')
okS2, vS2 = act_check(M['S2'], 'S2', 'MIT', False)
okS2q, vS2q = act_check(M['S2q'], 'S2q', 'MIT', True)
print(f'MIT-BIH activity: S2 {"pass" if okS2 else "fail"}, S2q {"pass" if okS2q else "fail"}')
report_act('S2', vS2)
report_act('S2q', vS2q)
print('  (three-site mean = RESULT rho_neo and hippo-row mean = rho_hippo within print precision, every run)')
lab = {}
for g, name, need in (('G1', 'soma', okS2), ('G2', 'reference', okS2), ('G3', 'spike', okS2 and okS2q)):
    lab[name] = res(OUT[('MIT', g)]['v']) if need else 'withheld (activity)'
print('MIT-BIH labels:', lab)
OUT['MIT_lab'] = lab
OUT['MIT_g1_joint_input'] = lab['soma']
print()

# ---------------- SHD ----------------
sn = rows(f'{R}/flif-v1-shd-qa35/raw.txt')
if len(sn) != 10 or any(d['sha'] != NEW for d in sn):
    stop(f'SHD new rows ({len(sn)})')
s30, s31 = rows(f'{R}/flif-v1-shd-qa30/raw.txt'), rows(f'{R}/flif-v1-shd-qa31/raw.txt')


def sw(cond):
    return dict(cond=cond, pe='0', dataset='SHD', n='2264', epochs='50', epochs_run='50')


if fields(sn) != fields(s30) or fields(sn) != fields(s31):
    stop('SHD new rows field set != stored qa30 / qa31 field set')
S = {'F': pick(s30, 'F', '72a795f44', SEEDS, **sw('F')), 'D': pick(s30, 'D', '72a795f44', SEEDS, **sw('D')),
     'L': pick(s30, 'L', '72a795f44', SEEDS, **sw('L')),
     'Q0': pick(s31, 'Q0', 'a35181d8b', SEEDS, **sw('Q0')), 'Q1': pick(s31, 'Q1', 'a35181d8b', SEEDS, **sw('Q1')),
     'Q2': pick(s31, 'Q2', 'a35181d8b', SEEDS, **sw('Q2')),
     'S2': pick(sn, 'S2', NEW, SEEDS, **sw('S2')), 'S2q': pick(sn, 'S2q', NEW, SEEDS, **sw('S2q'))}
for k in ('S2', 'S2q'):
    if {S[k][s]['params'] for s in SEEDS} != {'455680'} or {S[k][s]['MAC_op_M'] for s in SEEDS} != {'52.2342'}:
        stop(f'SHD {k} params / MAC')
for k, pu in (('F', ('390144', '300544')), ('Q0', ('406528', '316928')), ('Q1', ('455680', '366080')), ('Q2', ('455680', '366080')),
              ('L', ('390400', '300800')), ('D', ('192256', '192256')), ('S2', ('455680', '366080')), ('S2q', ('455680', '366080'))):
    if {(S[k][s]['params'], S[k][s]['params_used']) for s in SEEDS} != {pu}:
        stop(f'SHD {k} params / params_used')
EHS = 0.5e-6


def cnt(d):
    c = float(d['acc']) * 2264
    r = round(c)
    if abs(c - r) > 0.5e-6 * 2264 * (1 + 1e-6) or not 0 <= r <= 2264:
        stop('SHD acc not a count')
    return r


def se(k, dv=0.0):
    return sum(float(S[k][s]['syn_energy_uJ']) + dv for s in SEEDS) / 5


def sd(a, b):
    return [(cnt(S[a][s]) - cnt(S[b][s])) / 2264 * 100 for s in SEEDS]


print('# SHD (exact counts / 2264; seeds 42 / 7 / 2026 / 123 / 1024)')
print('| id | A - B | per seed | mean | + / - | verdict | E ratio [corners] | bar A | bar B | reading |')
print('|---|---|---|---|---|---|---|---|---|---|')
for i, a, b in [('G1', 'S2', 'Q1'), ('G2', 'S2', 'F'), ('G3', 'S2', 'S2q'), ('r S2-Q0', 'S2', 'Q0'), ('r S2q-Q2', 'S2q', 'Q2'),
                ('r S2q-F', 'S2q', 'F'), ('r S2q-Q1', 'S2q', 'Q1'), ('r Q1-F', 'Q1', 'F'), ('r S2-D', 'S2', 'D'), ('r S2-L', 'S2', 'L')]:
    ds = sd(a, b)
    m = sum(ds) / 5
    v = verdict(ds)
    r = se(a) / se(b)
    lo, hi = se(a, -EHS) / se(b, EHS), se(a, EHS) / se(b, -EHS)
    bs = {bars(m, x) for x in (r, lo, hi)}
    ba = bars(m, r)[0] if len({x[0] for x in bs}) == 1 else 'withheld'
    bb = bars(m, r)[1] if len({x[1] for x in bs}) == 1 else 'withheld'
    rd = reading(v, ba, bb)
    OUT[('SHD', i)] = dict(m=m, v=v, rd=rd, r=r, lo=lo, hi=hi, ba=ba, bb=bb)
    ro = i.startswith('r ')
    nz = sum(x == 0 for x in ds)
    print(f'| {i} | {a} - {b} | {" / ".join(f"{x:+.2f}" for x in ds)} | {m:+.3f} | {sum(x > 0 for x in ds)} / {sum(x < 0 for x in ds)}{f" / tie {nz}" if nz else ""} | '
          f'{"(report only)" if ro else v} | {r:.4f}x [{lo:.4f}, {hi:.4f}] | {"" if ro else ba} | {"" if ro else bb} | {"" if ro else rd} |')
it = [x - y for x, y in zip(sd('S2', 'S2q'), sd('Q1', 'Q2'))]
print(f'| inter | (S2 - S2q) - (Q1 - Q2) | {" / ".join(f"{x:+.2f}" for x in it)} | {sum(it) / 5:+.3f} | '
      f'{sum(x > 0 for x in it)} / {sum(x < 0 for x in it)} | (report only, no verdict) | | | | |')
print()
print('| cond | acc % per seed | mean | mean syn uJ | mean rho_neo | best epoch per seed | params (used) |')
print('|---|---|---|---|---|---|---|')
for k in S:
    ac = [cnt(S[k][s]) / 2264 * 100 for s in SEEDS]
    rn = [S[k][s]['rho_neo'] for s in SEEDS]
    rn_m = f'{sum(float(x) for x in rn) / 5:.6f}' if all(x not in ('None', '') for x in rn) else 'None'
    print(f'| {k} | {" / ".join(f"{x:.2f}" for x in ac)} | {sum(ac) / 5:.2f} | {se(k):.2f} | {rn_m} | '
          f'{" / ".join(S[k][s]["best_epoch"] for s in SEEDS)} | {S[k]["42"]["params"]} ({S[k]["42"].get("params_used", "?")}) |')
okS2s, vS2s = act_check(S['S2'], 'S2', 'SHD', False)
okS2qs, vS2qs = act_check(S['S2q'], 'S2q', 'SHD', True)
print(f'SHD activity: S2 {"pass" if okS2s else "fail"}, S2q {"pass" if okS2qs else "fail"}')
report_act('S2', vS2s)
report_act('S2q', vS2qs)
labs = {}
for g, name, need in (('G1', 'soma', okS2s), ('G2', 'reference', okS2s), ('G3', 'spike', okS2s and okS2qs)):
    labs[name] = res(OUT[('SHD', g)]['v']) if need else 'withheld (activity)'
print('SHD labels:', labs)
print()
# joint G1 label
a_, b_ = OUT['MIT_g1_joint_input'], labs['soma']
if 'withheld' in a_ or 'withheld' in b_:
    j = 'withheld'
elif 'reversed' in (a_, b_):
    j = 'not supported'
elif 'shown' in (a_, b_):
    j = 'supported'
else:
    j = 'not shown'
print(f'joint G1 label: {j} (MIT-BIH {a_}, SHD {b_})')
# P7 energy intervals
for t, key in (('MIT', 'G1'), ('MIT', 'G2'), ('SHD', 'G1'), ('SHD', 'G2')):
    o = OUT[(t, key)]
    print(f'P7 energy {t} {key}: {o["r"]:.4f} interval [{min(o["lo"], o["hi"]):.4f}, {max(o["lo"], o["hi"]):.4f}]')
