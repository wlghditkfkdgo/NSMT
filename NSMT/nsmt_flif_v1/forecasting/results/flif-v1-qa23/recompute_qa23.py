"""Independent recomputation of the qa23 / E25 verdicts from the two SWA raw files (my own parser and row selection).

Usage: python -I -B recompute_qa23.py <mit raw.txt> <ett raw.txt>
Exact rationals of the printed strings; rounding box +-5e-7 on every printed value (interval arithmetic, sign counts by corners).
Reads only validation and energy columns (the RESULT rows have no test columns).
"""
import sys
from fractions import Fraction as Fr

E = Fr(5, 10 ** 7)
F, SF = 'rd_pop_lif_memd', 'spkall_lif'
SEEDS = ('42', '7', '2026')
CELLS = [('ETTh1', '96'), ('ETTh1', '720'), ('ETTm1', '96'), ('ETTm1', '720')]


def parse(p):
    rows = []
    for ln in open(p):
        if 'SKIP' in ln.split()[:1] or ln.startswith('SKIP'):
            sys.exit(f'{p}: SKIP line')
        if 'SWA STOP' in ln:
            sys.exit(f'{p}: STOP line')
        if not ln.startswith('RESULT '):
            continue
        kv = {}
        for t in ln.split()[1:]:
            k, v = t.split('=', 1)
            if k in kv:
                sys.exit(f'{p}: repeated field {k}')
            kv[k] = v
        rows.append(kv)
    return rows


def pick(rows, task):
    got = {}
    for r in rows:
        k = (r['cond'], r.get('ds'), r.get('pl'), r['seed']) if task == 'ett' else (r['cond'], r['seed'])
        if k in got:
            sys.exit(f'duplicate {k}')
        got[k] = r
    want = ({(c, ds, pl, s) for c in (F, SF) for ds, pl in CELLS for s in SEEDS} if task == 'ett'
            else {(c, s) for c in (F, SF) for s in SEEDS})
    if set(got) != want:
        sys.exit(f'{task}: row set differs: extra {sorted(set(got) - want)[:3]} missing {sorted(want - set(got))[:3]}')
    for r in got.values():
        if r['gate'] != 'PASS':
            sys.exit('gate not PASS')
    return got


def iv_mit(a, b):      # d = 100 (a - b), interval
    a, b = Fr(a), Fr(b)
    return 100 * (a - b), 100 * (a - b - 2 * E), 100 * (a - b + 2 * E)


def iv_ett(a, b):      # r = a / b - 1, interval
    a, b = Fr(a), Fr(b)
    return a / b - 1, (a - E) / (b + E) - 1, (a + E) / (b - E) - 1


def label(vals, task, rule):
    """vals: list of (v, lo, hi). returns 'yes' / 'no' / 'withheld' for one rule over the whole box."""
    n = len(vals)
    def test(pick_v):
        v = [pick_v(x) for x in vals]
        m = sum(v) / n
        if task == 'mit':
            if rule == 'better':
                return m >= Fr(1, 2) and sum(x > 0 for x in v) * 3 >= 2 * n
            if rule == 'worse':
                return m <= -Fr(1, 2) and sum(x < 0 for x in v) * 3 >= 2 * n
            if rule == 'bar':
                return m >= Fr(1, 10) and sum(x > 0 for x in v) * 3 >= 2 * n
        else:
            if rule == 'better':
                return m <= -Fr(1, 100) and sum(x < 0 for x in v) >= 8
            if rule == 'worse':
                return m >= Fr(1, 100) and sum(x > 0 for x in v) >= 8
            if rule == 'bar':
                return m <= -Fr(1, 200) and sum(x < 0 for x in v) >= 7
    # monotone rules: the extremes of the box decide (all lo or all hi), plus mixed corners for counts
    favour_up = (task == 'mit') == (rule in ('better', 'bar'))   # rule satisfied more easily with higher values?
    best = test(lambda x: x[2] if favour_up else x[1])
    worst = test(lambda x: x[1] if favour_up else x[2])
    return 'yes' if worst else ('no' if not best else 'withheld')


def verdict(vals, task):
    b, w = label(vals, task, 'better'), label(vals, task, 'worse')
    if 'withheld' in (b, w):
        lab = 'withheld'
    else:
        lab = 'better' if b == 'yes' else ('worse' if w == 'yes' else 'no clear difference')
    return lab, label(vals, task, 'bar')


def energy(rows):
    v = [(Fr(r['fft_SWA']) / Fr(r['fft_A0']), (Fr(r['fft_SWA']) - E) / (Fr(r['fft_A0']) + E),
          (Fr(r['fft_SWA']) + E) / (Fr(r['fft_A0']) - E)) for r in rows]
    n = len(v)
    m, lo, hi = (sum(x[i] for x in v) / n for i in range(3))
    st = 'ok' if hi <= Fr(3, 2) else ('over' if lo > Fr(3, 2) else 'withheld')
    return m, st


def main():
    mit = pick(parse(sys.argv[1]), 'mit')
    ett = pick(parse(sys.argv[2]), 'ett')
    res = {}
    for c in (F, SF):
        out = {}
        mr = [mit[(c, s)] for s in SEEDS]
        mv = [iv_mit(r['vf1_SWA'], r['vf1_A0']) for r in mr]
        out['mit'] = (verdict(mv, 'mit'), mv, energy(mr))
        er = [ett[(c, ds, pl, s)] for ds, pl in CELLS for s in SEEDS]
        ev = [iv_ett(r['vmae_SWA'], r['vmae_A0']) for r in er]
        out['ett'] = (verdict(ev, 'ett'), ev, energy(er))
        labs = [out[t][0][0] for t in ('mit', 'ett')]
        bars = [(out[t][0][1], out[t][2][1]) for t in ('mit', 'ett')]
        if 'withheld' in labs:
            scr = 'withheld'
        elif 'worse' in labs:
            scr = 'stop'
        elif any(b == 'yes' and e == 'ok' for b, e in bars):
            scr = 'pass'
        elif any((b == 'withheld' and e != 'over') or (b == 'yes' and e == 'withheld') for b, e in bars):
            scr = 'withheld'
        else:
            scr = 'stop'
        res[c] = (out, scr)
        print(f'== {c}: screen {scr}')
        for t in ('mit', 'ett'):
            (lab, bar), v, (em, est) = out[t]
            m = sum(x[0] for x in v) / len(v)
            pos = sum(x[0] > 0 for x in v); neg = sum(x[0] < 0 for x in v)
            unit = '%p' if t == 'mit' else '% (100 r)'
            scale = 1 if t == 'mit' else 100
            print(f'   {t}: {lab}; bar {bar}; mean {float(m * scale):+.4f} {unit}; positive {pos} / negative {neg} of {len(v)}; '
                  f'E {float(em):.4f} ({est}); per row {[round(float(x[0] * scale), 3) for x in v]}')
        # decomposition (same denominator A0 for ETT)
        for t, rows, key, sc in (('mit', mr, 'vf1', 100), ('ett', er, 'vmae', 100)):
            parts = {}
            for name, hi, lo in (('averaging', 'SWA', 'LASTBN'), ('extra training', 'LASTBN', 'A0BN'), ('BN recompute', 'A0BN', 'A0'), ('total', 'SWA', 'A0')):
                if t == 'mit':
                    d = [sc * (Fr(r[f'{key}_{hi}']) - Fr(r[f'{key}_{lo}'])) for r in rows]
                else:
                    d = [sc * (Fr(r[f'{key}_{hi}']) - Fr(r[f'{key}_{lo}'])) / Fr(r[f'{key}_A0']) for r in rows]
                parts[name] = float(sum(d) / len(d))
            print(f'   {t} decomposition (report): ' + ', '.join(f'{k} {v:+.4f}' for k, v in parts.items()))
    # SF ETT without the pair known before registration (ETTh1 H96 seed 42)
    er = [ett[(SF, ds, pl, s)] for ds, pl in CELLS for s in SEEDS if (ds, pl, s) != ('ETTh1', '96', '42')]
    v = [Fr(r['vmae_SWA']) / Fr(r['vmae_A0']) - 1 for r in er]
    print(f'== SF ETT without the known pair: R {float(100 * sum(v) / len(v)):+.4f} %, negative {sum(x < 0 for x in v)} / {len(v)}')
    for t in ('mit', 'ett'):
        dF = [x[0] for x in res[F][0][t][1]]; dS = [x[0] for x in res[SF][0][t][1]]
        x = [a - b for a, b in zip(dF, dS)]
        sc = 1 if t == 'mit' else 100
        print(f'== interaction {t} (F - SF, report): mean {float(sc * sum(x) / len(x)):+.4f}')


if __name__ == '__main__':
    main()
