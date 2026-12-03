"""MODI 2026-12-04 (user request 12-04 "patch 32가 아닌 다른 patch 길이와 slide 조합에 대해서 wd 3을 적용해보고 싶은데"): summary and
pre-registered decisions for the head refit with weight decay 3 over the stored patch x stride combinations (classification/
head_refit_grid.py; no network training). Rules fixed in docs/MODI_PROJECT_LOG.md 2026-12-04 before any grid result was seen.

wd3 = the refit row with b = 3 (epoch chosen by validation L1 inside that b); trained = the stored head; l1* = the validation-chosen b.
Selection (validation only, per dataset, pop LIF (나) groups): v = mean over H96 / H720 x 3 seeds of (validation L1 of the wd3 head /
the same for pop_p8_s4 - 1); the lowest v wins; ties -> fewer features (tokens), then the larger patch.
  W1  chosen combos (ETTh2 runs from the ETTh2 choice, ETTm2 runs from the ETTm2 choice) wd3 - pop_p32_s16 wd3 (current base), 12 pairs
  W2  chosen combos wd3 - Spikformer(DE) wd3 at the same combos (only when a stored Spikformer(DE) group covers both chosen combos;
      otherwise "not run")
ETT rule on 12 pairs: R = mean(MSE_A / MSE_B - 1); "better" R <= -1 % with >= 8 / 12 lower, "worse" R >= +1 % with >= 8 / 12 higher,
else "no clear difference". Adoption bar: 4-cell mean margins (B - A) of MSE and MAE both >= 0.001 and energy (syops) A / B <= 1.5.
Report only: every combo (trained / wd3 / l1*, wd3 - trained, wd3 - P32/S16 wd3 on test = post hoc), the best combo by test (flagged as
test-chosen), Spikformer(DE) comparisons at P8/S4, P32/S16 and the 11-29 choices, SpikF paper margins, Spearman of v with the test change.
Stops (no decision file): missing / extra / duplicate runs, file name != content, two shas, non-finite values, stored head != logged
(> 2e-6), b-row set != {0, 0.06, 0.3, 1, 3, 10}, and the trained head of the four groups shared with the 12-02 refit differing from it.
usage (forecasting folder): python summarize_hwd3grid.py [--root <dir holding results/>] [--ref <12-02 headrefit dir>]
"""
import argparse
import json
import math
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'classification'))
SEEDS = (42, 7, 2026)
DSS = ('ETTh2', 'ETTm2')
PLS = (96, 720)
BETAS = [0.0, 0.06, 0.3, 1.0, 3.0, 10.0]
POP_GRID = ((4, 2), (8, 2), (8, 4), (8, 8), (12, 3), (12, 6), (12, 12), (16, 4), (16, 8), (16, 16), (24, 6), (24, 12), (24, 24),
            (32, 8), (32, 16), (32, 32), (48, 12), (48, 24), (48, 48))
SF = {'sf_p8_s4': ((8, 4), DSS), 'sf_p32_s16': ((32, 16), DSS), 'sf_p12_s12': ((12, 12), ('ETTh2',)), 'sf_p32_s8': ((32, 8), ('ETTm2',))}
REF = {'pop_p32_s16': 'tuned', 'pop_p8_s4': 'untuned', 'sf_p32_s16': 'sf32', 'sf_p8_s4': 'sf8'}
SPIKF = (0.3215, 0.355)
BASE = 'pop_p32_s16'


def pop(p, s):
    return f'pop_p{p}_s{s}'


def want():
    w = {(pop(p, s), ds, pl, sd) for p, s in POP_GRID for ds in DSS for pl in PLS for sd in SEEDS}
    w |= {(g, ds, pl, sd) for g, (_, dss) in SF.items() for ds in dss for pl in PLS for sd in SEEDS}
    return w


def fin(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def load(R):
    runs = {}
    for fn in sorted(os.listdir(R)):
        if not (fn.startswith('run_') and fn.endswith('.json')):
            continue
        r = json.load(open(os.path.join(R, fn)))
        k = (r.get('group'), r.get('ds'), r.get('pl'), r.get('seed'))
        if fn != f'run_{k[0]}_{k[1]}_{k[2]}_{k[3]}.json':
            raise SystemExit(f'STOP: {fn} holds {k}')
        if k in runs:
            raise SystemExit(f'STOP: duplicate {k}')
        runs[k] = r
    w = want()
    if set(runs) != w:
        raise SystemExit(f'STOP: {len(runs)} runs; missing {sorted(w - set(runs))[:3]}; extra {sorted(set(runs) - w)[:3]}')
    shas = {r.get('sha') for r in runs.values()}
    if len(shas) != 1 or not all(shas):
        raise SystemExit(f'STOP: shas {sorted(map(str, shas))}')
    for k, r in runs.items():
        betas = sorted(x.get('beta') for x in r.get('l1_rows', []))
        if betas != BETAS:
            raise SystemExit(f'STOP: {k}: b rows {betas}')
        vals = list(r['head']['test']) + list(r['l1']['test']) + list(r['logged']) + [r.get('syn_energy_uJ')]
        for x in r['l1_rows']:
            vals += list(x['test']) + list(x['val'])
        if not all(fin(v) for v in vals) or len(r['head']['test']) != 2:
            raise SystemExit(f'STOP: non-finite or malformed values in {k}')
        if abs(r['head']['test'][0] - r['logged'][0]) > 2e-6 or abs(r['head']['test'][1] - r['logged'][1]) > 2e-6:
            raise SystemExit(f'STOP: {k}: stored head {r["head"]["test"]} vs logged {r["logged"]}')
        r['wd3'] = [x for x in r['l1_rows'] if x['beta'] == 3.0][0]
    return runs, shas.pop()


def repro(runs, ref):
    out = {}
    for g, m in REF.items():
        dmax, n = 0.0, 0
        for (gg, ds, pl, sd), r in runs.items():
            if gg != g:
                continue
            fn = os.path.join(ref, f'run_{m}_{ds}_{pl}_{sd}.json')
            if not os.path.exists(fn):
                raise SystemExit(f'STOP: 12-02 refit file missing {fn}')
            q = json.load(open(fn))
            if any(abs(a - b) > 2e-6 for a, b in zip(r['head']['test'], q['head']['test'])):
                raise SystemExit(f'STOP: {g} {ds} {pl} {sd}: trained head {r["head"]["test"]} vs 12-02 {q["head"]["test"]}')
            q3 = [x for x in q['l1_rows'] if x['beta'] == 3.0][0]
            dmax = max(dmax, max(abs(a - b) for a, b in zip(r['wd3']['test'], q3['test'])))
            n += 1
        out[g] = dict(ref=m, runs=n, wd3_max_abs_diff=dmax)
    return out


def sel(runs, keys, f):
    return [f(runs[k]) for k in keys]


def mean2(runs, keys, part):
    def get(r):
        return r[part]['test'] if part in ('head', 'l1', 'wd3') else None
    return [st.mean(get(runs[k])[i] for k in keys) for i in (0, 1)]


def keys_of(g, dss):
    return [(g, ds, pl, sd) for ds in dss for pl in PLS for sd in SEEDS]


def compare(runs, ka, kb, part_a='wd3', part_b='wd3'):
    """ka, kb: aligned key lists (same ds, pl, seed order)."""
    ra = [runs[k][part_a]['test'] for k in ka]
    rb = [runs[k][part_b]['test'] for k in kb]
    rat = [a[0] / b[0] - 1 for a, b in zip(ra, rb)]
    R = st.mean(rat)
    lo, hi = sum(x < 0 for x in rat), sum(x > 0 for x in rat)
    n = len(rat)
    need = math.ceil(8 * n / 12)
    verdict = 'better' if R <= -0.01 and lo >= need else 'worse' if R >= 0.01 and hi >= need else 'no clear difference'
    A = [st.mean(a[i] for a in ra) for i in (0, 1)]
    B = [st.mean(b[i] for b in rb) for i in (0, 1)]
    ea = st.mean(runs[k]['syn_energy_uJ'] for k in ka); eb = st.mean(runs[k]['syn_energy_uJ'] for k in kb)
    margin = [B[0] - A[0], B[1] - A[1]]
    bar = 'pass' if margin[0] >= 0.001 and margin[1] >= 0.001 and ea / eb <= 1.5 else 'below'
    return dict(R=R, lower=lo, higher=hi, n=n, verdict=verdict, A=A, B=B, margin=margin, energy_x=ea / eb, bar=bar)


def spearman(x, y):
    def rank(v):
        o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v)
        i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for t in range(i, j + 1):
                r[o[t]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = rank(x), rank(y)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.join(HERE, '..'))
    ap.add_argument('--ref', default=None)
    a = ap.parse_args()
    RES = os.path.join(a.root, 'forecasting', 'results')
    R = os.path.join(RES, 'flif-v1-ett-hwd3grid')
    ref = a.ref or os.path.join(RES, 'flif-v1-ett-headrefit')
    for f in ('flif-v1-ett-hwd3grid-summary.md', 'flif-v1-ett-hwd3grid-decision.json'):
        if os.path.exists(os.path.join(RES, f)):
            os.remove(os.path.join(RES, f))
    runs, sha = load(R)
    rp = repro(runs, ref)
    # selection on validation
    v, choice = {}, {}
    for ds in DSS:
        for p, s in POP_GRID:
            g = pop(p, s)
            v[(g, ds)] = st.mean(runs[(g, ds, pl, sd)]['wd3']['val'][1] / runs[(pop(8, 4), ds, pl, sd)]['wd3']['val'][1] - 1
                                 for pl in PLS for sd in SEEDS)
        cand = sorted(POP_GRID, key=lambda ps: (v[(pop(*ps), ds)], runs[(pop(*ps), ds, 96, 42)]['feat_dim'], -ps[0]))
        choice[ds] = cand[0]
    kc = [(pop(*choice[ds]), ds, pl, sd) for ds in DSS for pl in PLS for sd in SEEDS]
    kb = keys_of(BASE, DSS)
    dec = {}
    same = all(choice[ds] == (32, 16) for ds in DSS)
    dec['W1 chosen wd3 - pop LIF (나) P32/S16 wd3'] = ({'verdict': 'same configuration as the base (no comparison)'} if same
                                                       else compare(runs, kc, kb))
    sfk = []
    for ds in DSS:
        g = [gg for gg, (ps, dss) in SF.items() if ps == choice[ds] and ds in dss]
        sfk.append(g[0] if g else None)
    if all(sfk):
        ks = [(sfk[DSS.index(ds)], ds, pl, sd) for ds in DSS for pl in PLS for sd in SEEDS]
        dec['W2 chosen wd3 - Spikformer(DE) wd3, same combos'] = compare(runs, kc, ks)
    else:
        dec['W2 chosen wd3 - Spikformer(DE) wd3, same combos'] = {'verdict': 'not run (no stored Spikformer(DE) run at ' + ', '.join(
            f'{ds} P{choice[ds][0]}/S{choice[ds][1]}' for ds, g in zip(DSS, sfk) if not g) + ')'}
    # report-only comparisons
    rep = {}
    rep['pop P32/S16 wd3 - Spikformer(DE) P32/S16 wd3'] = compare(runs, kb, keys_of('sf_p32_s16', DSS))
    rep['pop P8/S4 wd3 - Spikformer(DE) P8/S4 wd3'] = compare(runs, keys_of(pop(8, 4), DSS), keys_of('sf_p8_s4', DSS))
    k1129 = [(pop(12, 12), 'ETTh2', pl, sd) for pl in PLS for sd in SEEDS] + [(pop(32, 8), 'ETTm2', pl, sd) for pl in PLS for sd in SEEDS]
    s1129 = [('sf_p12_s12', 'ETTh2', pl, sd) for pl in PLS for sd in SEEDS] + [('sf_p32_s8', 'ETTm2', pl, sd) for pl in PLS for sd in SEEDS]
    rep['pop 11-29 choices wd3 - Spikformer(DE) same combos wd3'] = compare(runs, k1129, s1129)
    rep['pop P32/S16 wd3 - pop P32/S16 trained'] = compare(runs, kb, kb, 'wd3', 'head')
    rep['Spikformer(DE) P32/S16 wd3 - its trained head'] = compare(runs, keys_of('sf_p32_s16', DSS), keys_of('sf_p32_s16', DSS), 'wd3', 'head')
    grid = []
    for p, s in POP_GRID:
        g = pop(p, s); kg = keys_of(g, DSS)
        row = dict(group=g, patch=p, stride=s, tokens={ds: runs[(g, ds, 96, 42)]['feat_dim'] for ds in DSS},
                   trained=mean2(runs, kg, 'head'), wd3=mean2(runs, kg, 'wd3'), l1star=mean2(runs, kg, 'l1'),
                   energy=st.mean(runs[k]['syn_energy_uJ'] for k in kg), v={ds: v[(g, ds)] for ds in DSS},
                   wd3_vs_trained=compare(runs, kg, kg, 'wd3', 'head'), wd3_vs_base=compare(runs, kg, kb),
                   test_change={ds: st.mean(runs[(g, ds, pl, sd)]['wd3']['test'][0] / runs[(BASE, ds, pl, sd)]['wd3']['test'][0] - 1
                                            for pl in PLS for sd in SEEDS) for ds in DSS})
        grid.append(row)
    best_test = min(grid, key=lambda r: r['wd3'][0])
    sp = {ds: spearman([r['v'][ds] for r in grid], [r['test_change'][ds] for r in grid]) for ds in DSS}
    sfrows = {g: dict(dss=list(dss), trained=mean2(runs, keys_of(g, dss), 'head'), wd3=mean2(runs, keys_of(g, dss), 'wd3'),
                      energy=st.mean(runs[k]['syn_energy_uJ'] for k in keys_of(g, dss))) for g, (_, dss) in SF.items()}
    out = dict(sha=sha, repro_12_02=rp, choice={ds: f'P{p}/S{s}' for ds, (p, s) in choice.items()}, decisions=dec, report=rep,
               grid=grid, best_by_test=best_test['group'], spearman_v_test=sp, spikformer=sfrows,
               spikf_margin={'chosen wd3': [SPIKF[i] - st.mean(runs[k]['wd3']['test'][i] for k in kc) for i in (0, 1)],
                             'pop P32/S16 wd3': [SPIKF[i] - st.mean(runs[k]['wd3']['test'][i] for k in kb) for i in (0, 1)],
                             'Spikformer(DE) P32/S16 wd3': [SPIKF[i] - sfrows['sf_p32_s16']['wd3'][i] for i in (0, 1)]})
    L = ['# Head refit with weight decay 3 over stored patch x stride combinations (flif-v1-ett-hwd3grid; no network training)', '',
         f'code sha {sha}; ETTh2 / ETTm2 x H96 / H720 x seeds 42 / 7 / 2026; wd3 = refit with b = 3; l1* = validation-chosen b.', '',
         'Reproduction vs the 12-02 refit (trained head identical within 2e-6; wd3 test max |diff|): ' + '; '.join(
             f"{g} = {x['ref']} ({x['runs']} runs, {x['wd3_max_abs_diff']:.2e})" for g, x in rp.items()), '',
         f"Validation choice (wd3): ETTh2 {out['choice']['ETTh2']}, ETTm2 {out['choice']['ETTm2']}", '',
         '## pre-registered decisions', '', '| comparison | R | lower / higher | verdict | A MSE / MAE | B MSE / MAE | margin MSE / MAE | energy A / B | bar |',
         '|---|---|---|---|---|---|---|---|---|']

    def line(name, c):
        if 'R' not in c:
            return f"| {name} | | | {c['verdict']} | | | | | |"
        return (f"| {name} | {100 * c['R']:+.2f} % | {c['lower']} / {c['higher']} | {c['verdict']} | {c['A'][0]:.5f} / {c['A'][1]:.5f} | "
                f"{c['B'][0]:.5f} / {c['B'][1]:.5f} | {c['margin'][0]:+.4f} / {c['margin'][1]:+.4f} | {c['energy_x']:.2f}x | {c['bar']} |")
    L += [line(k, c) for k, c in dec.items()]
    L += ['', '## report only', '', '| comparison | R | lower / higher | verdict | A MSE / MAE | B MSE / MAE | margin MSE / MAE | energy A / B | bar |',
          '|---|---|---|---|---|---|---|---|---|'] + [line(k, c) for k, c in rep.items()]
    L += ['', '## grid (pop LIF (나); 4-cell means; v and the test change are relative, see the docstring; test columns are post hoc)', '',
          '| P | S | features ETTh2 / ETTm2 | trained | wd3 | l1* | wd3 - trained R (lower) | wd3 - P32/S16 wd3 R (lower) | v ETTh2 | v ETTm2 | '
          'energy uJ |', '|---|---|---|---|---|---|---|---|---|---|---|']
    for r in grid:
        L.append(f"| {r['patch']} | {r['stride']} | {r['tokens']['ETTh2']} / {r['tokens']['ETTm2']} | {r['trained'][0]:.5f} / {r['trained'][1]:.5f} | "
                 f"{r['wd3'][0]:.5f} / {r['wd3'][1]:.5f} | {r['l1star'][0]:.5f} / {r['l1star'][1]:.5f} | {100 * r['wd3_vs_trained']['R']:+.2f} % "
                 f"({r['wd3_vs_trained']['lower']}) | {100 * r['wd3_vs_base']['R']:+.2f} % ({r['wd3_vs_base']['lower']}) | {100 * r['v']['ETTh2']:+.3f} | "
                 f"{100 * r['v']['ETTm2']:+.3f} | {r['energy']:.2f} |")
    L += ['', f"best combo by test wd3 MSE (test-chosen, report only): {best_test['group']} {best_test['wd3'][0]:.5f} / {best_test['wd3'][1]:.5f}",
          f"Spearman(v, test change) ETTh2 {sp['ETTh2']:+.2f}, ETTm2 {sp['ETTm2']:+.2f}", '',
          '## Spikformer(DE) groups', '', '| group | datasets | trained | wd3 | energy uJ |', '|---|---|---|---|---|']
    L += [f"| {g} | {' / '.join(x['dss'])} | {x['trained'][0]:.5f} / {x['trained'][1]:.5f} | {x['wd3'][0]:.5f} / {x['wd3'][1]:.5f} | {x['energy']:.2f} |"
          for g, x in sfrows.items()]
    L += ['', 'SpikF paper 4-cell mean 0.3215 / 0.355, margins (positive = better): ' + '; '.join(
        f'{k} {m[0]:+.4f} / {m[1]:+.4f}' for k, m in out['spikf_margin'].items())]
    open(os.path.join(RES, 'flif-v1-ett-hwd3grid-summary.md'), 'w').write('\n'.join(L) + '\n')
    json.dump(out, open(os.path.join(RES, 'flif-v1-ett-hwd3grid-decision.json'), 'w'), indent=1)
    print('\n'.join(L))


if __name__ == '__main__':
    main()
