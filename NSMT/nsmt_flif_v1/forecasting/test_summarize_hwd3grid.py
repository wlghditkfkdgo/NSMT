"""MODI 2026-12-04: planted-answer test of summarize_hwd3grid.py on a scratch root (synthetic run JSONs for all 264 runs + a synthetic
12-02 reference folder). Checks the validation choice (incl. the tie rule), W1 / W2 verdicts and the bar, W2 "not run", the
"same configuration" case and every stop condition (no decision file written on a stop).
usage (forecasting folder): python test_summarize_hwd3grid.py <scratch dir>
"""
import copy
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_hwd3grid as S  # noqa: E402

N_OK = [0]
BASEV = {('ETTh2', 96): (0.29, 0.335), ('ETTh2', 720): (0.42, 0.435), ('ETTm2', 96): (0.176, 0.253), ('ETTm2', 720): (0.40, 0.395)}
K1, K2 = 'W1 chosen wd3 - pop LIF (나) P32/S16 wd3', 'W2 chosen wd3 - Spikformer(DE) wd3, same combos'


def ok(name, cond):
    print(('PASS ' if cond else 'FAIL ') + name, flush=True)
    if not cond:
        raise SystemExit(f'test failed: {name}')
    N_OK[0] += 1


def feat(g):
    p, s = (int(x[1:]) for x in g.split('_')[1:])
    return ((96 - p) // s + 2) * 64


def run_json(g, ds, pl, sd, dtest=0.0, vl=1.0, energy=8.0, sha='aaaa'):
    m, a = BASEV[(ds, pl)]
    m += 1e-4 * S.SEEDS.index(sd); a += 1e-4 * S.SEEDS.index(sd)
    rows = []
    for b in S.BETAS:
        f = 1.0 if b == 3.0 else 1.01
        rows.append(dict(beta=b, epoch=3, val=[0.2 * vl * f, 0.3 * vl * f], train=[0.3, 0.3], test=[m * (1 + dtest), a * (1 + dtest)], wnorm=1.0))
    best = min(rows, key=lambda x: x['val'][1])
    return dict(group=g, ds=ds, pl=pl, seed=sd, logged=[m, a], head=dict(train=[0.3, 0.3], val=[0.2, 0.3], test=[m, a]), l1=best, l1_rows=rows,
                ridge=dict(test=[m, a]), x=dict(test=[m, a]), feat_dim=feat(g), syn_energy_uJ=energy, sha=sha)


def build(T, dtest=None, vl=None, energy=None, edit=None, ref_edit=None):
    """dtest / vl / energy: dict group -> value (or (group, ds) -> value); default 0 / 1 / 8."""
    dtest, vl, energy = dtest or {}, vl or {}, energy or {}
    R = os.path.join(T, 'forecasting', 'results', 'flif-v1-ett-hwd3grid'); F = os.path.join(T, 'ref')
    for d in (R, F):
        shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    for (g, ds, pl, sd) in sorted(S.want()):
        def pick(dct, dflt):
            return dct.get((g, ds), dct.get(g, dflt))
        r = run_json(g, ds, pl, sd, pick(dtest, 0.0), pick(vl, 1.0), pick(energy, 8.0))
        if edit:
            r = edit(g, ds, pl, sd, r)
        if r is not None:
            json.dump(r, open(os.path.join(R, f'run_{g}_{ds}_{pl}_{sd}.json'), 'w'))
        if g in S.REF:
            q = run_json(g, ds, pl, sd, pick(dtest, 0.0), pick(vl, 1.0), pick(energy, 8.0))
            if ref_edit:
                q = ref_edit(g, ds, pl, sd, q)
            if q is not None:
                json.dump(q, open(os.path.join(F, f'run_{S.REF[g]}_{ds}_{pl}_{sd}.json'), 'w'))


def run(T):
    p = subprocess.run([sys.executable, '-B', os.path.join(HERE, 'summarize_hwd3grid.py'), '--root', T, '--ref', os.path.join(T, 'ref')],
                       capture_output=True, text=True)
    dj = os.path.join(T, 'forecasting', 'results', 'flif-v1-ett-hwd3grid-decision.json')
    return p.returncode, p.stdout + p.stderr, (json.load(open(dj)) if os.path.exists(dj) else None)


def main():
    T = os.path.abspath(sys.argv[1])
    shutil.rmtree(T, ignore_errors=True)
    # 1: ETTh2 -> P16/S8, ETTm2 -> P32/S8 by validation; chosen wd3 2 % lower than base; energy 1.2x -> better / pass; W2 not run (no SF P16/S8)
    build(T, dtest={'pop_p16_s8': -0.02, 'pop_p32_s8': -0.02}, vl={('pop_p16_s8', 'ETTh2'): 0.9, ('pop_p32_s8', 'ETTm2'): 0.9},
          energy={'pop_p16_s8': 9.6, 'pop_p32_s8': 9.6})
    rc, out, d = run(T)
    ok(f'case 1: rc 0 ({out.strip().splitlines()[-1][:60] if out.strip() else ""})', rc == 0 and d is not None)
    ok(f"case 1: choice ETTh2 {d['choice']['ETTh2']} ETTm2 {d['choice']['ETTm2']}", d['choice'] == {'ETTh2': 'P16/S8', 'ETTm2': 'P32/S8'})
    w1 = d['decisions'][K1]
    ok(f"case 1: W1 {w1['verdict']} R {w1['R']:.4f} lower {w1['lower']} bar {w1['bar']} energy {w1['energy_x']:.2f}",
       w1['verdict'] == 'better' and abs(w1['R'] + 0.02) < 1e-9 and w1['lower'] == 12 and w1['bar'] == 'pass' and abs(w1['energy_x'] - 1.2) < 1e-9)
    ok(f"case 1: W2 not run ({d['decisions'][K2]['verdict']})", d['decisions'][K2]['verdict'].startswith('not run') and 'ETTh2 P16/S8' in d['decisions'][K2]['verdict'])
    ok('case 1: repro 4 groups x 12 runs, diff 0', all(x['runs'] == 12 and x['wd3_max_abs_diff'] == 0 for x in d['repro_12_02'].values()))
    ok('case 1: grid has 19 rows; best by test is one of the planted combos', len(d['grid']) == 19 and d['best_by_test'] in ('pop_p16_s8', 'pop_p32_s8'))
    # 2: same energy rule, energy 2x -> better but bar below
    build(T, dtest={'pop_p16_s8': -0.02, 'pop_p32_s8': -0.02}, vl={('pop_p16_s8', 'ETTh2'): 0.9, ('pop_p32_s8', 'ETTm2'): 0.9},
          energy={'pop_p16_s8': 16.0, 'pop_p32_s8': 16.0})
    rc, out, d = run(T)
    ok('case 2: energy 2x -> better, bar below', rc == 0 and d['decisions'][K1]['verdict'] == 'better' and d['decisions'][K1]['bar'] == 'below')
    # 3: chosen worse (+2 %) -> worse, below
    build(T, dtest={'pop_p16_s8': +0.02, 'pop_p32_s8': +0.02}, vl={('pop_p16_s8', 'ETTh2'): 0.9, ('pop_p32_s8', 'ETTm2'): 0.9})
    rc, out, d = run(T)
    ok('case 3: chosen +2 % -> worse, below', rc == 0 and d['decisions'][K1]['verdict'] == 'worse' and d['decisions'][K1]['bar'] == 'below')
    # 4: chosen = 11-29 choices (P12/S12, P32/S8) -> W2 computed vs sf_p12_s12 / sf_p32_s8; pop 0.5 % lower -> no clear difference
    build(T, dtest={'pop_p12_s12': -0.005, 'pop_p32_s8': -0.005}, vl={('pop_p12_s12', 'ETTh2'): 0.9, ('pop_p32_s8', 'ETTm2'): 0.9})
    rc, out, d = run(T)
    w2 = d['decisions'][K2]
    ok(f"case 4: choice {d['choice']}, W2 computed R {w2.get('R')} {w2.get('verdict')}",
       d['choice'] == {'ETTh2': 'P12/S12', 'ETTm2': 'P32/S8'} and abs(w2['R'] + 0.005) < 1e-9 and w2['verdict'] == 'no clear difference')
    # 5: base chosen on both -> W1 "same configuration", W2 vs sf_p32_s16
    build(T, dtest={'pop_p32_s16': -0.03}, vl={'pop_p32_s16': 0.9})
    rc, out, d = run(T)
    ok('case 5: base chosen -> W1 same configuration; W2 vs SF P32/S16 better',
       d['choice'] == {'ETTh2': 'P32/S16', 'ETTm2': 'P32/S16'} and d['decisions'][K1]['verdict'].startswith('same configuration')
       and d['decisions'][K2]['verdict'] == 'better')
    # 6: tie -> fewer features (P48/S48 has 3 tokens, P32/S32 has 4) -> P48/S48 on both
    build(T, vl={'pop_p48_s48': 0.9, 'pop_p32_s32': 0.9})
    rc, out, d = run(T)
    ok(f"case 6: tie -> fewer features ({d['choice']})", d['choice'] == {'ETTh2': 'P48/S48', 'ETTm2': 'P48/S48'})
    # 7: v is relative to pop_p8_s4 per run: halve every val of P8/S4 -> everything else looks worse -> P8/S4 chosen
    build(T, vl={'pop_p8_s4': 0.5})
    rc, out, d = run(T)
    ok(f"case 7: relative v -> P8/S4 ({d['choice']})", d['choice'] == {'ETTh2': 'P8/S4', 'ETTm2': 'P8/S4'})
    # stops
    stops = [
        ('missing run', dict(edit=lambda g, ds, pl, sd, r: None if (g, ds, pl, sd) == ('pop_p24_s6', 'ETTm2', 720, 7) else r)),
        ('two shas', dict(edit=lambda g, ds, pl, sd, r: dict(r, sha='bbbb') if (g, ds, pl, sd) == ('pop_p24_s6', 'ETTm2', 720, 7) else r)),
        ('content != file name', dict(edit=lambda g, ds, pl, sd, r: dict(r, seed=42) if (g, ds, pl, sd) == ('pop_p24_s6', 'ETTm2', 720, 7) else r)),
        ('NaN wd3 test', dict(edit=lambda g, ds, pl, sd, r: (lambda q: ([x for x in q['l1_rows'] if x['beta'] == 3.0][0]['test'].__setitem__(0, float('nan')), q)[1])(copy.deepcopy(r))
                              if (g, ds, pl, sd) == ('sf_p32_s8', 'ETTm2', 96, 42) else r)),
        ('missing energy', dict(edit=lambda g, ds, pl, sd, r: {k: v for k, v in r.items() if k != 'syn_energy_uJ'} if (g, ds, pl, sd) == ('pop_p4_s2', 'ETTh2', 96, 42) else r)),
        ('head != logged', dict(edit=lambda g, ds, pl, sd, r: dict(r, logged=[r['logged'][0] + 1e-5, r['logged'][1]]) if (g, ds, pl, sd) == ('pop_p4_s2', 'ETTh2', 96, 42) else r)),
        ('b row missing', dict(edit=lambda g, ds, pl, sd, r: dict(r, l1_rows=[x for x in r['l1_rows'] if x['beta'] != 10.0]) if (g, ds, pl, sd) == ('pop_p4_s2', 'ETTh2', 96, 42) else r)),
        ('b 3 duplicated', dict(edit=lambda g, ds, pl, sd, r: dict(r, l1_rows=r['l1_rows'][:-1] + [r['l1_rows'][4]]) if (g, ds, pl, sd) == ('pop_p4_s2', 'ETTh2', 96, 42) else r)),
        ('12-02 trained head differs', dict(ref_edit=lambda g, ds, pl, sd, q: dict(q, head=dict(q['head'], test=[q['head']['test'][0] + 1e-4, q['head']['test'][1]]))
                                            if (g, ds, pl, sd) == ('sf_p8_s4', 'ETTm2', 720, 2026) else q)),
        ('12-02 file missing', dict(ref_edit=lambda g, ds, pl, sd, q: None if (g, ds, pl, sd) == ('pop_p32_s16', 'ETTh2', 96, 7) else q)),
    ]
    for name, kw in stops:
        build(T, **kw)
        rc, out, d = run(T)
        last = out.strip().splitlines()[-1][:90] if out.strip() else ''
        ok(f'stop: {name} (rc {rc}, no decision file; "{last}")', rc != 0 and d is None and 'STOP' in out)
    build(T)
    open(os.path.join(T, 'forecasting', 'results', 'flif-v1-ett-hwd3grid', 'run_pop_p99_s9_ETTh2_96_42.json'), 'w').write(
        json.dumps(run_json('pop_p99_s9', 'ETTh2', 96, 42)))
    rc, out, d = run(T)
    ok(f'stop: extra run (rc {rc})', rc != 0 and d is None and 'STOP' in out)
    print(f'ALL PASS ({N_OK[0]} checks)')


if __name__ == '__main__':
    main()
