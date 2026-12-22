"""Independent recomputation of the qa30 / E32 SHD judge (coordinator; written from the registered text sections 3, 4.2, 7, 8).
I had read the judge's rule / activity functions for the field layout before writing this (disclosed in the entry);
the logic below follows the registered text, not that code.

usage: python -I -B recompute_qa30.py <classification dir> <decision.json>
"""
import sys, os, json, itertools, glob
from fractions import Fraction
import numpy as np

CL, DEC = sys.argv[1], sys.argv[2]
J = json.load(open(DEC)) if os.path.exists(DEC) else None
SEEDS = ['42', '7', '2026', '123', '1024']
CONDS = ['F', 'M', 'S', 'P', 'L', 'D']
N = 2264

def rows(path):
    out = []
    for ln in open(path):
        if not ln.strip():
            raise SystemExit('empty line in ' + path)
        t = ln.split()
        assert t[0] == 'RESULT', (path, ln[:60])
        d = {}
        for kv in t[1:]:
            k, v = kv.split('=', 1)
            assert k not in d
            d[k] = v
        out.append(d)
    return out

R = {}
for d in rows(os.path.join(CL, 'results', 'flif-v1-shd-qa30', 'raw.txt')):
    key = (d['cond'], d['seed'])
    assert key not in R and d['pe'] == '0' and d['epochs'] == '50' and d['epochs_run'] == '50' and d['n'] == str(N), key
    k = round(float(d['acc']) * N)
    assert f'{k / N:.6f}' == d['acc'], (key, d['acc'])
    d['_k'] = k
    R[key] = d
assert sorted(R) == sorted((c, s) for c in CONDS for s in SEEDS), sorted(R)

def half(sv):
    dec = len(sv.split('.')[1]) if '.' in sv else 0
    return 0.5 * 10 ** (-dec)

def rule(d):
    m = sum(d, Fraction(0)) / 5
    pos = sum(x > 0 for x in d); neg = sum(x < 0 for x in d)
    if m >= Fraction(1, 2) and pos >= 4: return m, pos, neg, 'better'
    if m <= -Fraction(1, 2) and neg >= 4: return m, pos, neg, 'worse'
    return m, pos, neg, 'no clear difference'

def comp(a, c):
    d = [Fraction(100 * (R[(a, s)]['_k'] - R[(c, s)]['_k']), N) for s in SEEDS]
    m, pos, neg, v = rule(d)
    ea = [float(R[(a, s)]['syn_energy_uJ']) for s in SEEDS]; ec = [float(R[(c, s)]['syn_energy_uJ']) for s in SEEDS]
    ha = [half(R[(a, s)]['syn_energy_uJ']) for s in SEEDS]; hc = [half(R[(c, s)]['syn_energy_uJ']) for s in SEEDS]
    ex = (sum(ea) / 5) / (sum(ec) / 5)
    hi = (sum(x + y for x, y in zip(ea, ha)) / 5) / (sum(x - y for x, y in zip(ec, hc)) / 5)
    lo = (sum(x - y for x, y in zip(ea, ha)) / 5) / (sum(x + y for x, y in zip(ec, hc)) / 5)
    acc_ok = m >= Fraction(1, 10)
    bar = 'pass' if acc_ok and ex <= 1.5 else 'below'
    if acc_ok and ((hi <= 1.5) != (ex <= 1.5) or (lo <= 1.5) != (ex <= 1.5)):
        bar = 'withheld'
    rd = 'shown' if v == 'better' else 'reversed' if v == 'worse' else 'not shown'
    return dict(d=d, mean=m, pos=pos, neg=neg, verdict=v, energy_x=ex, bar=bar, reading=rd)

def activity(c):
    res = []
    for s in SEEDS:
        sc, sf = R[(c, s)]['rho_neo'], R[('F', s)]['rho_neo']
        x, f, hx, hf = float(sc), float(sf), half(sc), half(sf)
        if f <= hf:
            res.append('withheld'); continue
        nom = x >= 0.1 * f
        corners = [(x + ax * hx) >= 0.1 * (f + af * hf) for ax, af in itertools.product((-1, 1), (-1, 1))]
        res.append(('pass' if nom else 'fail') if all(k == nom for k in corners) else 'withheld')
    tot = 'fail' if 'fail' in res else 'pass' if all(r == 'pass' for r in res) else 'withheld'
    return tot, res, [float(R[(c, s)]['rho_neo']) / float(R[('F', s)]['rho_neo']) for s in SEEDS]

C = {c: comp('F', c) for c in ['M', 'S', 'P', 'L', 'D']}
ACT = {c: activity(c) for c in ['M', 'P']}

print('== accuracy (%p, exact count ratio; seeds 42 / 7 / 2026 / 123 / 1024)')
for c in CONDS:
    acc = [100 * R[(c, s)]['_k'] / N for s in SEEDS]
    rho = '-' if c == 'D' else '%.5f' % (sum(float(R[(c, s)]['rho_neo']) for s in SEEDS) / 5)
    print(f"   {c}: acc {' / '.join(f'{x:.3f}' for x in acc)} -> mean {sum(acc)/5:.4f}; macro-F1 mean {sum(100*float(R[(c,s)]['macro_f1']) for s in SEEDS)/5:.4f}; "
          f"syn {sum(float(R[(c,s)]['syn_energy_uJ']) for s in SEEDS)/5:.3f} uJ; rho_neo {rho}; "
          f"best epoch {[int(R[(c,s)]['best_epoch']) for s in SEEDS]}; unseen45 {sum(100*float(R[(c,s)]['acc_unseen45']) for s in SEEDS)/5:.3f}; val_spk9 {sum(100*float(R[(c,s)]['acc_val_spk']) for s in SEEDS)/5:.3f}; val_best {sum(100*float(R[(c,s)]['val_acc_best']) for s in SEEDS)/5:.3f}")
print('== comparisons F - C')
for c, x in C.items():
    print(f"   F - {c}: {' / '.join(f'{float(v):+.3f}' for v in x['d'])} -> mean {float(x['mean']):+.4f} ({x['pos']} / {x['neg']}), {x['verdict']}, energy {x['energy_x']:.4f}x, bar {x['bar']}, reading {x['reading']}")
for c, (tot, res, ratio) in ACT.items():
    print(f"== activity {c}: {tot}; per seed {res}; rho ratio to F {[round(r, 5) for r in ratio]}")

# labels (section 7.3)
fs, fp = C['S']['verdict'], C['P']['verdict']; pact = ACT['P'][0]
if fs == 'better' and fp == 'better':
    olab = 'consistent' if pact == 'pass' else f'F - S better; F - P better numbers only (P activity {pact}): consistent blocked'
elif (fs == 'better' and fp == 'worse') or (fs == 'worse' and fp == 'better'):
    olab = 'mixed'
elif fs == 'better' or fp == 'better':
    olab = 'partial'
elif fs == 'worse' or fp == 'worse':
    olab = 'reversed'
else:
    olab = 'not shown'
fl = C['L']['verdict']
clab = 'direct-query coupling accuracy utility' if fl == 'better' else 'reversed' if fl == 'worse' else 'access path realised, accuracy advantage not confirmed'
mact = ACT['M'][0]
mnote = C['M']['verdict'] + ('' if mact == 'pass' else ' (numeric comparison, not read as a memory contribution; M activity ' + mact + ')')
fd = C['D']
fdr = 'shown' if fd['verdict'] == 'better' else 'reversed' if fd['verdict'] == 'worse' else ('bar only' if fd['bar'] == 'pass' else 'not shown')
print(f'== labels: order / position: {olab}; coupling: {clab}; memory note: {mnote}; F - D: {fdr}')

# feature baseline (section 4.2): recompute accuracy / macro-F1 from the saved probabilities
feat_raw = os.path.join(CL, 'results', 'flif-v1-shd-qa30-feat', 'raw.txt')
fb = None
if os.path.exists(feat_raw):
    fr = rows(feat_raw); assert len(fr) == 1; fr = fr[0]
    z = np.load(os.path.join(CL, 'results', 'flif-v1-shd-qa30-feat', 'feature_test_probs.npz'))
    yte = np.load(os.path.join(CL, 'dataset', 'shd', 'shd_bin10ms_1s.npz'))['y_test']
    assert (z['Y'] == yte).all() and z['P'].shape == (N, 20)
    pred = z['P'].argmax(1); kb = int((pred == yte).sum())
    f1s = []
    for k in range(20):
        tp = int(((pred == k) & (yte == k)).sum()); fp_ = int(((pred == k) & (yte != k)).sum()); fn = int(((pred != k) & (yte == k)).sum())
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp_ + fn))
    d = [Fraction(100 * (R[('F', s)]['_k'] - kb), N) for s in SEEDS]
    m, pos, neg, v = rule(d)
    fb = dict(acc=100 * kb / N, macro_f1=100 * float(np.mean(f1s)), raw_acc=fr.get('acc'), mean=float(m), pos=pos, neg=neg, verdict=v)
    print(f"== feature baseline: acc {fb['acc']:.4f} % (raw {fr.get('acc')}), macro-F1 {fb['macro_f1']:.4f} %; F - feat mean {fb['mean']:+.4f} ({pos} / {neg}) {v}")

# predictions (section 8): direction, range, label scored separately
mean = lambda c: float(C[c]['mean'])
facc = sum(100 * R[('F', s)]['_k'] / N for s in SEEDS) / 5
f45 = sum(100 * float(R[('F', s)]['acc_unseen45']) for s in SEEDS) / 5
fval = sum(100 * float(R[('F', s)]['val_acc_best']) for s in SEEDS) / 5
E = {c: sum(float(R[(c, s)]['syn_energy_uJ']) for s in SEEDS) / 5 for c in CONDS}
pr = [
    ('p1 F - M direction +', mean('M') > 0), ('p1 F - M mean >= +5', mean('M') >= 5), ('p1 F - M better', C['M']['verdict'] == 'better'),
    ('p2 F - D direction +', mean('D') > 0), ('p2 F - D mean >= +5', mean('D') >= 5), ('p2 F - D better', C['D']['verdict'] == 'better'),
    ('p3 F - S direction +', mean('S') > 0), ('p3 F - S mean >= +0.5', mean('S') >= 0.5), ('p3 F - S better', C['S']['verdict'] == 'better'),
    ('p4 F - P direction +', mean('P') > 0), ('p4 mean(F - P) < mean(F - S)', mean('P') < mean('S')), ('p4 F - P better', C['P']['verdict'] == 'better'),
    ('p5 F - L |mean| < 0.5', abs(mean('L')) < 0.5), ('p5 F - L no clear difference', C['L']['verdict'] == 'no clear difference'),
    ('p6 order label = consistent blocked (observed-after)', olab.startswith('F - S better; F - P better numbers only')),
    ('p7 M activity fail (observed-after)', mact == 'fail'), ('p7b P activity fail (observed-after)', pact == 'fail'),
    ('p8 F accuracy 70-85 %', 70 <= facc <= 85),
    ('p9 speakers 4+5 accuracy < F speaker-9 validation (best)', f45 < fval),
    ('p10 energy max/min(F,M,S,P,L) <= 1.05 and F/D <= 1.5 (observed-after)', max(E[c] for c in 'FMSPL') / min(E[c] for c in 'FMSPL') <= 1.05 and E['F'] / E['D'] <= 1.5),
]
if fb: pr += [('p11 F vs feature direction + (observed-after)', fb['mean'] > 0), ('p11 F vs feature higher (observed-after)', fb['verdict'] == 'better')]
print('== predictions')
for n, ok in pr: print(f"   {'HIT ' if ok else 'MISS'} {n}")
pre = [ok for n, ok in pr if 'observed-after' not in n]
print(f"   prior items {sum(pre)} / {len(pre)}; observed-after items {sum(ok for n, ok in pr if 'observed-after' in n)} / {sum('observed-after' in n for n, _ in pr)}")
print(f"   F acc mean {facc:.4f}, F unseen45 {f45:.4f}, F val_best {fval:.4f}; energy means " + ', '.join(f'{c} {E[c]:.3f}' for c in CONDS)
      + f"; max/min FMSPL {max(E[c] for c in 'FMSPL')/min(E[c] for c in 'FMSPL'):.4f}, F/D {E['F']/E['D']:.4f}")

OUT = dict(C={c: dict(d=[str(v) for v in x['d']], mean=str(x['mean']), pos=x['pos'], neg=x['neg'], verdict=x['verdict'], energy_x=x['energy_x'], bar=x['bar']) for c, x in C.items()},
           act={c: dict(result=v[0], per_seed=v[1]) for c, v in ACT.items()}, order_label=olab, coupling_label=clab, memory_note=mnote, FD=fdr, feature=fb)
json.dump(OUT, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'recompute_qa30_values.json'), 'w'), indent=1, default=str)
# ---- comparison with the judge decision json (block added after seeing its field layout; values compared, not copied)
if J is None:
    raise SystemExit('no decision json')
mm = []
def chk(name, mine, theirs, tol=None):
    ok = (abs(float(mine) - float(theirs)) <= tol * max(1.0, abs(float(theirs)))) if tol is not None else (mine == theirs)
    if not ok: mm.append((name, mine, theirs))
    return ok
nchk = [0]
def C_(name, mine, theirs, tol=None):
    nchk[0] += 1; chk(name, mine, theirs, tol)
assert J['sha'] == '72a795f44' and J['registered_reading'] is True and J['flags'] == []
assert sorted(J['comparisons']) == sorted('F - ' + c for c in C)
for c, x in C.items():
    j = J['comparisons']['F - ' + c]
    for i, s in enumerate(SEEDS):
        C_(f'F-{c} d_exact {s}', x['d'][i], Fraction(j['d_exact'][i]))
        C_(f'F-{c} d {s}', float(x['d'][i]), j['d'][i], 1e-12)
    C_(f'F-{c} mean_exact', x['mean'], Fraction(j['mean_exact']))
    C_(f'F-{c} mean', float(x['mean']), j['mean_d'], 1e-12)
    C_(f'F-{c} pos', x['pos'], j['pos']); C_(f'F-{c} neg', x['neg'], j['neg'])
    C_(f'F-{c} verdict', x['verdict'], j['accuracy_verdict'])
    C_(f'F-{c} energy_x', x['energy_x'], j['energy_x'], 1e-12)
    C_(f'F-{c} bar', x['bar'], j['adoption_bar'])
    C_(f'F-{c} reading', x['reading'], j['reading'].split(' (')[0])
for c, (tot, res, ratio) in ACT.items():
    j = J['activity'][c]
    C_(f'act {c} total', tot, j['result'])
    for i, s in enumerate(SEEDS):
        js = j['per_seed'][i]; assert js['seed'] == s
        C_(f'act {c} {s}', res[i], js['result'])
        C_(f'act {c} {s} ratio', ratio[i], js['ratio'], 1e-12)
        C_(f'act {c} {s} rho', float(R[(c, s)]['rho_neo']), js['rho_neo'], 0); C_(f'act {c} {s} rhoF', float(R[('F', s)]['rho_neo']), js['rho_neo_F'], 0)
# labels: judge strings are worded differently; compare the decision each encodes
L = J['labels']
C_('label order blocked', olab.startswith('F - S better; F - P better numbers only') and 'P activity fail' in olab,
   L['order_position'].startswith('F - S better; F - P better as a number only (P activity fail)') and 'blocked' in L['order_position'])
C_('label coupling', clab, L['coupling'].split(':')[0])
C_('label memory', mnote.startswith('no clear difference') and 'M activity fail' in mnote,
   L['memory_note'].startswith('F - M not shown') and 'M activity fail' in L['memory_note'])
C_('label F-D', fdr, L['reference_D'].replace('F - D ', ''))
# report-only rows: recompute from raw fields (4-corner rounding not re-done here; values and rule only)
for j in J['report_only']:
    nm = j['name']; c = nm.split(' ')[2]; fld = nm.split('[')[1].rstrip(']')
    d = [Fraction(R[('F', s)][fld]) * 100 - Fraction(R[(c, s)][fld]) * 100 for s in SEEDS]
    m, pos, neg, v = rule(d)
    for i in range(5): C_(f'{nm} d{i}', float(d[i]), j['d'][i], 1e-9)
    C_(f'{nm} mean', float(m), j['mean_d'], 1e-9); C_(f'{nm} pos', pos, j['pos']); C_(f'{nm} neg', neg, j['neg']); C_(f'{nm} verdict', v, j['accuracy_verdict'])
# feature baseline
jf = J['feature_baseline']
C_('feat acc', round(fb['acc'] / 100, 6), jf['acc'], 0); C_('feat acc raw', fb['raw_acc'], f"{jf['acc']:.6f}")
for i in range(5): C_(f'feat d{i}', float(Fraction(100 * (R[('F', SEEDS[i])]['_k'] - round(fb['acc'] / 100 * N)), N)), jf['d'][i], 1e-12)
C_('feat mean', fb['mean'], jf['mean_d'], 1e-12); C_('feat pos', fb['pos'], jf['pos']); C_('feat neg', fb['neg'], jf['neg'])
C_('feat label', {'better': 'higher', 'worse': 'lower', 'no clear difference': 'no clear difference'}[fb['verdict']], jf['label'])
C_('feat macro-F1 raw', f"{fb['macro_f1']/100:.6f}", fr['macro_f1'])
# cells
for c in CONDS:
    jc = J['cells'][c]
    C_(f'cell {c} acc', sum(100 * R[(c, s)]['_k'] / N for s in SEEDS) / 5, jc['acc'], 1e-6)
    C_(f'cell {c} macro_f1', sum(100 * float(R[(c, s)]['macro_f1']) for s in SEEDS) / 5, jc['macro_f1'], 1e-6)
    C_(f'cell {c} unseen45', sum(100 * float(R[(c, s)]['acc_unseen45']) for s in SEEDS) / 5, jc['acc_unseen45'], 1e-6)
    C_(f'cell {c} syn', E[c], jc['syn_energy_uJ'], 1e-9)
    C_(f'cell {c} best', [int(R[(c, s)]['best_epoch']) for s in SEEDS], jc['best_epoch'])
    if c != 'D': C_(f'cell {c} rho', sum(float(R[(c, s)]['rho_neo']) for s in SEEDS) / 5, jc['rho_neo'], 1e-9)
print(f'\n== judge comparison: {nchk[0]} values, mismatches {len(mm)}')
for x in mm: print('   MISMATCH', x)
