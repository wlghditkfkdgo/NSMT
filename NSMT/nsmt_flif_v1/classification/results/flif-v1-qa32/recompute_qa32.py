# Independent recompute of qa32 / E34 (SHD, key from the Neocortex membrane). My own parser and row selection;
# does not import the judge. Usage: python -I -B recompute_qa32.py <qa32 raw.txt> <qa30 raw.txt> <qa31 raw.txt>
import sys, re, csv, os
from fractions import Fraction as Fr

N = 2264
SEEDS = ['42', '7', '2026', '123', '1024']


def rows(path):
    out = []
    for line in open(path, encoding='utf-8'):
        if not line.startswith('RESULT '):
            continue
        d = dict(kv.split('=', 1) for kv in line.split()[1:] if '=' in kv)
        out.append(d)
    return out


def pick(rs, cond):
    m = {}
    for d in rs:
        if d['cond'] == cond and d['epochs'] == '50':
            assert d['seed'] not in m, ('duplicate', cond, d['seed'])
            m[d['seed']] = d
    return m


def correct(d):
    c = Fr(d['acc']) * N
    k = round(c)
    assert abs(c - k) <= Fr(N, 2 * 10 ** 6), (d["acc"], c)  # 6-decimal rounding of acc
    assert int(d['n']) == N
    return k


def verdict(diffs):
    s = sum(diffs)
    mean_pp = Fr(s * 100, N * len(diffs))
    pos = sum(1 for x in diffs if x > 0); neg = sum(1 for x in diffs if x < 0)
    if mean_pp >= Fr(1, 2) and pos >= 4:
        v = 'better'
    elif mean_pp <= -Fr(1, 2) and neg >= 4:
        v = 'worse'
    else:
        v = 'no clear difference'
    return mean_pp, pos, neg, v


def mean(xs):
    return sum(xs, Fr(0)) / len(xs)


H = Fr(5, 10 ** 7)  # half of the last printed digit (6 decimals)


def bars(mean_pp, eA, eB):
    # eA, eB: lists of Fractions (syn energy per seed). ratio of means.
    mA, mB = mean(eA), mean(eB)
    r = mA / mB
    cornersAB = [(mA + H) / (mB - H), (mA - H) / (mB + H)]
    rBA = mB / mA
    cornersBA = [(mB + H) / (mA - H), (mB - H) / (mA + H)]
    out = {}
    lim = Fr(3, 2)
    if mean_pp >= Fr(1, 10):
        ok = [x <= lim for x in [r] + cornersAB]
        out['A'] = 'pass' if all(ok) else ('withheld' if any(ok) else 'fail (energy)')
    else:
        out['A'] = 'fail (accuracy)'
    if mean_pp <= -Fr(1, 10):
        ok = [x <= lim for x in [rBA] + cornersBA]
        out['B'] = 'pass' if all(ok) else ('withheld' if any(ok) else 'fail (energy)')
    else:
        out['B'] = 'fail (accuracy)'
    return r, cornersAB, out


def reading(v, b):
    if v == 'better':
        return 'shown'
    if v == 'worse':
        return 'reversed'
    if b['A'] == 'pass':
        return 'bar only'
    if b['B'] == 'pass':
        return 'reverse bar only'
    if 'withheld' in (b['A'], b['B']):
        return 'bar withheld'
    return 'not shown'


def compare(name, A, B, condA, condB):
    diffs = [correct(A[s]) - correct(B[s]) for s in SEEDS]
    mp, pos, neg, v = verdict(diffs)
    eA = [Fr(A[s]['syn_energy_uJ']) for s in SEEDS]; eB = [Fr(B[s]['syn_energy_uJ']) for s in SEEDS]
    r, corners, b = bars(mp, eA, eB)
    print(f'{name} {condA} - {condB}: per-seed correct diff {diffs} (seeds {SEEDS}); mean {float(mp):+.4f} %p '
          f'(exact {mp}); + {pos} / - {neg}; verdict {v}; bar A {b["A"]}, bar B {b["B"]}; reading {reading(v, b)}; '
          f'syn energy mean {float(mean(eA)):.6f} / {float(mean(eB)):.6f} uJ, ratio {condA}/{condB} {float(r):.6f} '
          f'(corners {float(corners[0]):.6f}, {float(corners[1]):.6f})')
    return mp, pos, neg, v, r, corners, b


def main():
    new, q30, q31 = rows(sys.argv[1]), rows(sys.argv[2]), rows(sys.argv[3])
    conds = sorted(set(d['cond'] for d in new))
    print('new rows', len(new), 'conds', conds, 'sha', sorted(set(d['sha'] for d in new)))
    Km, Kms = pick(new, 'Km'), pick(new, 'Kms')
    F = pick(q30, 'F')
    for nm, m in (('Km', Km), ('Kms', Kms), ('F', F)):
        assert sorted(m) == sorted(SEEDS), (nm, sorted(m))
    print('F rows sha', sorted(set(F[s]['sha'] for s in SEEDS)))
    # MAC count check
    macs = sorted(set(d['MAC_op_M'] for d in list(Km.values()) + list(Kms.values())))
    print('MAC_op_M values in the 10 new runs:', macs, '(registered 47.0886)')
    for nm, m in (('F', F), ('Km', Km), ('Kms', Kms)):
        print(f'{nm}: acc ' + ' '.join(f'{s}:{m[s]["acc"]}' for s in SEEDS) + '  correct ' +
              ' '.join(str(correct(m[s])) for s in SEEDS) + f'  mean acc {float(mean([Fr(m[s]["acc"]) for s in SEEDS]))*100:.4f} %'
              + '  syn ' + ' '.join(m[s]['syn_energy_uJ'] for s in SEEDS) + '  best_epoch ' + ' '.join(m[s]['best_epoch'] for s in SEEDS))
    h1 = compare('H1', F, Km, 'F', 'Km')
    compare('H2', Km, Kms, 'Km', 'Kms')
    compare('H3', F, Kms, 'F', 'Kms')
    # cost label
    mp, pos, neg, v, r, corners, b = h1
    vals = [r] + corners
    if macs != ['47.0886']:
        lab = 'withheld (MAC count)'
    elif v == 'worse':
        lab = 'not supported (accuracy)'
    elif all(x < 1 for x in vals):
        lab = 'supported'
    elif all(x >= 1 for x in vals):
        lab = 'not supported (cost)'
    else:
        lab = 'withheld (cost)'
    print(f'cost label (my recompute): {lab}; F/Km ratio {float(r):.6f}, corners {[round(float(x), 6) for x in corners]}')
    # K_ms key-LIF activity check: diag.csv column, test-epoch (best epoch) row
    col = 'fr:data_block.0.ssa.k_lif.neuron'
    for s in SEEDS:
        dpath = os.path.join(Kms[s]['dir'], 'log', 'diag.csv')
        ne = os.path.join(Kms[s]['dir'], 'log', 'neuron_energy.csv')
        best = Kms[s]['best_epoch']
        val = None
        if os.path.exists(dpath):
            with open(dpath, newline='') as f:
                rr = list(csv.DictReader(f))
            ep_key = [k for k in rr[0].keys() if k.lower() in ('epoch', 'ep')] if rr else []
            for row in rr:
                if ep_key and row[ep_key[0]] == best:
                    val = row.get(col)
            print(f'Kms seed {s}: diag rows {len(rr)}, epoch key {ep_key}, best {best}, {col} = {val}')
        else:
            print(f'Kms seed {s}: diag.csv missing at {dpath}')
        if os.path.exists(ne):
            for line in open(ne, encoding='utf-8'):
                if 'ssa.k_lif' in line:
                    print(f'  neuron_energy k_lif: {line.strip()[:200]}')
    # report-only rows: Km / Kms - Q0 / Q1 / Q2 (qa31), - L / D / S (qa30); no verdicts
    refs = {}
    for c in ('Q0', 'Q1', 'Q2'):
        refs[c] = pick(q31, c)
    for c in ('L', 'D', 'S'):
        refs[c] = pick(q30, c)
    for a_name, A in (('Km', Km), ('Kms', Kms)):
        for c, B in refs.items():
            if sorted(B) != sorted(SEEDS):
                print(f'report {a_name} - {c}: reference seeds {sorted(B)} (skip)'); continue
            diffs = [correct(A[s]) - correct(B[s]) for s in SEEDS]
            mp = Fr(sum(diffs) * 100, N * 5)
            print(f'report {a_name} - {c}: mean {float(mp):+.4f} %p, + {sum(x > 0 for x in diffs)} / - {sum(x < 0 for x in diffs)}, '
                  f'energy ratio {float(mean([Fr(A[s]["syn_energy_uJ"]) for s in SEEDS]) / mean([Fr(B[s]["syn_energy_uJ"]) for s in SEEDS])):.6f}')


if __name__ == '__main__':
    main()
