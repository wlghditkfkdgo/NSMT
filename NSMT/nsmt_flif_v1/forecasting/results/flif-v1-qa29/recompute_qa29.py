"""Independent recomputation of the qa29 / E30 readings from raw RESULT lines.

Written from the registered rules (prereg section 5) only, without reading summarize_qa29.py's logic.
usage: python -I -B recompute_qa29.py <classification results dir of the run worktree> <decision json>
"""
import json
import os
import sys
from fractions import Fraction as Fr

CLS = sys.argv[1]
DEC = json.load(open(sys.argv[2]))
S5 = [42, 7, 2026, 123, 1024]
S3 = [42, 7, 2026]


def rows(suite):
    out = []
    for ln in open(os.path.join(CLS, suite, 'raw.txt')):
        ln = ln.strip()
        if not ln:
            continue
        assert ln.startswith('RESULT '), ln[:40]
        d = {}
        for tok in ln.split()[1:]:
            k, v = tok.split('=', 1)
            assert k not in d
            d[k] = v
        out.append(d)
    return out


def pick(suite, cond, seeds):
    r = [d for d in rows(suite) if d['cond'] == cond]
    m = {}
    for d in r:
        s = int(d['seed'])
        assert s not in m, (suite, cond, s)
        m[s] = d
    assert sorted(m) == sorted(seeds), (suite, cond, sorted(m))
    return m


F = {**pick('flif-v1-mitbih-rd', 'rd_pop_lif_memd', S3), **pick('flif-v1-mitbih-qa15t', 'rd_pop_lif_memd', [123, 1024])}
QS = pick('flif-v1-mitbih-qa29t', 'rd_pop_lif_spk', S5)
QK = pick('flif-v1-mitbih-qa29t', 'rd_pop_lif_spk_nqk', S5)
B = pick('flif-v1-mitbih-rdo', 'rd_pop_lif_spkd', S3)
QO = pick('flif-v1-mitbih-r1', 'nsmt4q_pop_lif_msn_sde', S3)
G = rows('flif-v1-mitbih-qa29-repro')
assert len(G) == 1 and G[0]['cond'] == 'rd_pop_lif_memd' and G[0]['seed'] == '42'
for t in (QS, QK):
    for d in t.values():
        assert d['sha'] == 'f3b081f37' and d['epochs'] == '30' and d['epochs_run'] == '30' and d['params'] == '1230720'
        assert len(d['f1'].split('.')[1]) == 6 and len(d['syn_energy_uJ'].split('.')[1]) == 2

# gate: every field but time_s / sha / dir equal to the stored F seed 42 row
free = {'time_s', 'sha', 'dir'}
g, st = G[0], F[42]
diff = [k for k in set(g) | set(st) if k not in free and g.get(k) != st.get(k)]
print('gate fields compared', len([k for k in g if k not in free]), 'differences', diff)

# Qs repro note
for s in S3:
    dd = [k for k in set(QS[s]) | set(QO[s]) if k not in {'cond', 'time_s', 'sha', 'dir'} and QS[s].get(k) != QO[s].get(k)]
    print('Qs repro seed', s, 'fields differing', dd)


def comp(A, Bt, seeds, need, eps_f=Fr(0), eps_e=Fr(0), corner=(0, 0)):
    ds = [100 * (Fr(A[s]['f1']) - Fr(Bt[s]['f1'])) + corner[0] * Fr(1, 10000) for s in seeds]
    m = sum(ds) / len(ds)
    ea = sum(Fr(A[s]['syn_energy_uJ']) for s in seeds) / len(seeds) + corner[1] * Fr(5, 1000)
    eb = sum(Fr(Bt[s]['syn_energy_uJ']) for s in seeds) / len(seeds) - corner[1] * Fr(5, 1000)
    E = ea / eb
    pos = sum(d > 0 for d in ds)
    neg = sum(d < 0 for d in ds)
    if m >= Fr(1, 2) and pos >= need:
        v = 'better'
    elif m <= -Fr(1, 2) and neg >= need:
        v = 'worse'
    else:
        v = 'no clear difference'
    barA = m >= Fr(1, 10) and E <= Fr(3, 2)
    barB = m <= -Fr(1, 10) and 1 / E <= Fr(3, 2)
    if v == 'better':
        rd = 'shown'
    elif v == 'worse':
        rd = 'reversed'
    elif barA:
        rd = 'bar only'
    elif barB:
        rd = 'reverse bar only'
    else:
        rd = 'not shown'
    return ds, m, pos, neg, v, E, barA, barB, rd


def full(A, Bt, seeds, need):
    base = comp(A, Bt, seeds, need)
    states = set()
    for cf in (-1, 1):
        for ce in (-1, 1):
            r = comp(A, Bt, seeds, need, corner=(cf, ce))
            states.add((r[4], r[6], r[7]))
    withheld = len(states | {(base[4], base[6], base[7])}) > 1
    return base, withheld


out = {}
for name, A, Bt, seeds, need in [('C1', F, QS, S5, 4), ('C2', QS, QK, S5, 4), ('C3', F, QK, S5, 4),
                                 ('F-B', F, B, S3, 2), ('B-Qs', B, QS, S3, 2), ('F-Qs3', F, QS, S3, 2)]:
    (ds, m, pos, neg, v, E, bA, bB, rd), wh = full(A, Bt, seeds, need)
    out[name] = (ds, m, pos, neg, v, E, bA, bB, rd, wh)
    print(f"{name:6s} d " + " / ".join(f"{float(d):+.4f}" for d in ds) + f"  mean {float(m):+.4f}  +{pos}/-{neg}  {v:20s} E {float(E):.4f}x  barA {bA} barB {bB}  {rd}  withheld {wh}")
# C3 = C1 + C2 per seed
print('C3 == C1 + C2 per seed:', all(a + b == c for a, b, c in zip(out['C1'][0], out['C2'][0], out['C3'][0])))

# automatic comparison with the judge decision json (added 2026-12-23 after Codex BH P3-3: the first version only printed the keys)
mism = []
JMAP = {'C1': DEC['C1'], 'C2': DEC['C2'], 'C3': DEC['C3'], 'F-B': DEC['REF3']['F_B'], 'B-Qs': DEC['REF3']['B_Qs'], 'F-Qs3': DEC['REF3']['F_Qs3']}
for name, j in JMAP.items():
    ds, m, pos, neg, v, E, bA, bB, rd, wh = out[name]
    if [round(float(d), 4) for d in ds] != [round(x, 4) for x in j['d']]: mism.append((name, 'd'))
    if m != Fr(j['mean_exact']): mism.append((name, 'mean_exact'))
    if E != Fr(j['energy_exact']): mism.append((name, 'energy_exact'))
    if (pos, neg) != (j['pos'], j['neg']): mism.append((name, 'pos/neg'))
    if v != j['verdict']: mism.append((name, 'verdict'))
    if ('pass' if bA else 'below') != j['bar'] or ('pass' if bB else 'below') != j['bar_rev']: mism.append((name, 'bars'))
    if (j['rounding'] == 'stable') == wh: mism.append((name, 'rounding'))
for name in ('C1', 'C2', 'C3'):
    if out[name][8] != DEC['readings'][name]: mism.append((name, 'reading'))
# cells: per-seed f1 and energy of F / Qs / QKs equal the raw strings
for cname, tab in (('F', F), ('Qs', QS), ('QKs', QK)):
    for s, d in tab.items():
        c = DEC['cells'][cname][str(s)]
        if Fr(d['f1']) != Fr(str(c['f1'])) or Fr(d['syn_energy_uJ']) != Fr(str(c['syn_energy_uJ'])): mism.append((cname, s))
print('automatic comparison with the decision json:', len(mism), 'mismatches', mism)
