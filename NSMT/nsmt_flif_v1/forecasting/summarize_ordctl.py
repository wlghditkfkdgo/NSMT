"""MODI 2026-12-09 (user request 12-09 "3. 우선, 현재 예측 과제에서 최종 모델로 선택한 것에 대해 ETTh1/m1의 순서/기억대조를 돌려보자";
pre-registered in docs/MODI_PROJECT_LOG.md 2026-12-09): verdicts of the order / memory controls of the FINAL forecasting recipe.

Recipe (every model): input 96, runner default patch 8 / stride 4 (24 tokens), end-to-end, head weight decay 10 + head dropout 0.1
(HWD=10 DROP=0.1, wdx 1, vpe 4, pe 0). Cells ETTh1 / ETTm1 x H96 / H720, seeds 42 / 7 / 2026 -> 12 pairs per comparison.
  F  pop LIF (나) rd_pop_lif_memd           stored: H96 flif-v1-ett-hdrop0.1h96 (sha 8b386324b), H720 flif-v1-ett-hdrop0.1 (1bc86ed99)
  S  order-shuffled Neocortex _nshuf         new: flif-v1-ett-ordctl (12)
  M  memoryless Neocortex _nml               new: flif-v1-ett-ordctl (12)
  D  Spikformer(DE) spkall_lif               H96 new: flif-v1-ett-ordctl (6); H720 stored flif-v1-ett-hd01-wo96 (024e4ef91)
Gate (--gate-only; suite flif-v1-ett-ordctl-repro): G1 F ETTh1 H96 seed 42 vs flif-v1-ett-hdrop0.1h96, G2 D ETTh1 H720 seed 42 vs
flif-v1-ett-hd01-wo96: every RESULT field equal except time_s / sha / dir; gate folders distinct, absolute + normalised, inside the gate
suite's log folder, tagged with their own model, on disk.
Comparisons (rule of 12-02 part A, summarize_m1.compare): R = mean over pairs of (MSE_A / MSE_B - 1); "better" = R <= -1 % and A lower
in >= 8 / 12 pairs, "worse" mirrored, else "no clear difference". Adoption bar: margins (B - A, mean of the 4 cell means) of MSE and
MAE both >= 0.001 and energy (syn_energy_uJ, ratio of cell means) <= 1.5 -> pass ("below" / "energy over" otherwise).
  O1 order gain        F - S          O2 memory gain      F - M          O3 vs Spikformer(DE)   F - D
  decisions: order gain shown = O1 pass; memory gain shown = O2 pass; Neocortex contribution shown = O3 pass and (O1 or O2 pass)
  secondary (report): the same per dataset (6 pairs).
Report only: the 12-02 old-config numbers recomputed from flif-v1-ett-m1 (patch 32, flat head, no head wd / dropout) with the same
rule; test-time reliance (order_eval_ordctl.py json) and the frozen-state recall probe (probe_recall.py json) with their pre-registered
readings; Neocortex firing; best epochs.
Fail closed (no verdict): SKIP lines, missing / duplicate / extra rows, non-finite values, a non-recipe row, more than one sha in a new
suite, new run folders missing or outside their suite, order / probe json missing or inconsistent with the rows.
usage (forecasting folder): python summarize_ordctl.py [--gate-only] [--root <nsmt_flif_v1>]
Outputs: results/flif-v1-ett-ordctl-summary.md, results/flif-v1-ett-ordctl-decision.json (not with --gate-only).
"""
import argparse
import json
import math
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = ('42', '7', '2026')
CELLS = (('ETTh1', '96'), ('ETTh1', '720'), ('ETTm1', '96'), ('ETTm1', '720'))
BAR, EMAX = 0.001, 1.5
SU, SG = 'flif-v1-ett-ordctl', 'flif-v1-ett-ordctl-repro'
F96, F720, D720, M1 = 'flif-v1-ett-hdrop0.1h96', 'flif-v1-ett-hdrop0.1', 'flif-v1-ett-hd01-wo96', 'flif-v1-ett-m1'
COND = {'F': 'rd_pop_lif_memd', 'S': 'rd_pop_lif_memd_nshuf', 'M': 'rd_pop_lif_memd_nml', 'D': 'spkall_lif'}
NAME = {'F': 'pop LIF (나), final recipe', 'S': 'order-shuffled Neocortex', 'M': 'memoryless Neocortex', 'D': 'Spikformer(DE)'}
RECIPE = {'hwd': '10', 'drop': '0.1', 'wdx': '1', 'vpe': '4', 'pe': '0', 'seq_len': '96'}
FORBID = ('patch', 'stride', 'emb', 'tl', 'lr', 'head', 'auxs', 'pt', 'hrank', 'wd', 'bs', 'wu')
IGNORE = ('time_s', 'sha', 'dir')
NUM = ('mse', 'mae', 'syn_energy_uJ')
TAG = {'F': '+rd_pop_lif_memd_hwd10+', 'D': '+spkall_lif_hwd10+'}


def stop(msg):
    sys.exit(f'STOP: {msg}')


def kv(l):
    return dict(t.split('=', 1) for t in l.split()[1:] if '=' in t)


def read(root, suite):
    p = os.path.join(root, 'forecasting', 'results', suite, 'raw.txt')
    if not os.path.isfile(p):
        stop(f'missing {p}')
    rows = []
    for l in open(p):
        if l.startswith('SKIP'):
            stop(f'SKIP line in {suite}')
        if l.startswith('RESULT'):
            rows.append(kv(l))
    return rows


def finite(d, where):
    for k in NUM:
        try:
            v = float(d[k])
        except (KeyError, ValueError):
            stop(f'{where}: {k} missing or not a number ({d.get(k)})')
        if not math.isfinite(v) or v <= 0:
            stop(f'{where}: {k} = {d[k]}')


def recipe(d, where):
    bad = {k: d.get(k) for k, v in RECIPE.items() if d.get(k) != v}
    extra = [k for k in FORBID if k in d]
    if bad or extra:
        stop(f'{where}: not a recipe row ({bad}, extra {extra})')


def pick(rows, suite, cond, cells, where_new=False, root=None):
    """{(ds, pl, seed): row} for cond in cells; exactly 3 seeds per cell; rows of other cells / conditions are ignored."""
    got = {}
    for d in rows:
        if d.get('cond') != cond or (d.get('ds'), d.get('pl')) not in cells:
            continue
        k = (d['ds'], d['pl'], d['seed'])
        where = f'{suite} {cond} {k}'
        if k in got:
            stop(f'{where}: duplicate')
        if d['seed'] not in SEEDS:
            stop(f'{where}: unexpected seed')
        recipe(d, where)
        finite(d, where)
        if where_new:
            dd = d.get('dir', '')
            base = os.path.normpath(os.path.join(root, 'forecasting', 'log', suite)) + os.sep
            if not os.path.isabs(dd) or os.path.normpath(dd) != dd or not dd.startswith(base) or not os.path.isdir(dd):
                stop(f'{where}: run folder not on disk / outside {base}: {dd}')
        got[k] = d
    want = [(ds, pl, s) for ds, pl in cells for s in SEEDS]
    if sorted(got) != sorted(want):
        stop(f'{suite} {cond}: {len(got)} rows, missing {[k for k in want if k not in got]}')
    return got


def one_sha(rows, suite):
    shas = {d.get('sha') for d in rows}
    if len(shas) != 1 or None in shas:
        stop(f'{suite}: sha {sorted(map(str, shas))} (want exactly one)')
    return shas.pop()


def load(root):
    new = read(root, SU)
    for d in new:
        if d.get('cond') not in (COND['S'], COND['M'], COND['D']):
            stop(f'{SU}: unexpected condition {d.get("cond")}')
        if d.get('ds') not in ('ETTh1', 'ETTm1') or (d['cond'] == COND['D'] and d.get('pl') != '96'):
            stop(f'{SU}: unexpected row {d.get("cond")} {d.get("ds")} {d.get("pl")}')
    if len(new) != 30:
        stop(f'{SU}: {len(new)} RESULT rows (want 30)')
    sha = one_sha(new, SU)
    A = {}
    A['S'] = pick(new, SU, COND['S'], CELLS, True, root)
    A['M'] = pick(new, SU, COND['M'], CELLS, True, root)
    d96 = pick(new, SU, COND['D'], [c for c in CELLS if c[1] == '96'], True, root)
    d720 = pick(read(root, D720), D720, COND['D'], [c for c in CELLS if c[1] == '720'])
    A['D'] = {**d96, **d720}
    f96 = pick(read(root, F96), F96, COND['F'], [c for c in CELLS if c[1] == '96'])
    f720 = pick(read(root, F720), F720, COND['F'], [c for c in CELLS if c[1] == '720'])
    A['F'] = {**f96, **f720}
    return A, sha


def cmean(g, k, cells):
    return st.mean(st.mean(float(g[(ds, pl, s)][k]) for s in SEEDS) for ds, pl in cells)


def compare(A, B, cells):
    keys = [(ds, pl, s) for ds, pl in cells for s in SEEDS]
    rel = [float(A[k]['mse']) / float(B[k]['mse']) - 1 for k in keys]
    n = len(keys); need = -(-2 * n // 3)
    R = 100 * st.mean(rel); lo = sum(x < 0 for x in rel); hi = sum(x > 0 for x in rel)
    v = 'better' if (R <= -1 and lo >= need) else 'worse' if (R >= 1 and hi >= need) else 'no clear difference'
    dm = cmean(B, 'mse', cells) - cmean(A, 'mse', cells); da = cmean(B, 'mae', cells) - cmean(A, 'mae', cells)
    e = cmean(A, 'syn_energy_uJ', cells) / cmean(B, 'syn_energy_uJ', cells)
    acc = dm >= BAR - 1e-12 and da >= BAR - 1e-12
    return dict(R=R, lower=lo, n=n, verdict=v, margin_mse=dm, margin_mae=da, energy_x=e,
                adoption='pass' if acc and e <= EMAX else ('energy over' if acc else 'below'))


def gate(root):
    g = read(root, SG)
    if len(g) != 2:
        stop(f'{SG}: {len(g)} rows (want 2)')
    out, dirs = [], []
    for nm, m, ds, pl, ref in (('G1', 'F', 'ETTh1', '96', F96), ('G2', 'D', 'ETTh1', '720', D720)):
        a = [d for d in g if d.get('cond') == COND[m] and d.get('ds') == ds and d.get('pl') == pl and d.get('seed') == '42']
        b = [d for d in read(root, ref) if d.get('cond') == COND[m] and d.get('ds') == ds and d.get('pl') == pl and d.get('seed') == '42']
        if len(a) != 1 or len(b) != 1:
            stop(f'{nm}: {len(a)} gate rows, {len(b)} stored rows (want 1 / 1)')
        a, b = a[0], b[0]
        recipe(a, nm); finite(a, nm)
        dd = a.get('dir', '')
        base = os.path.normpath(os.path.join(root, 'forecasting', 'log', SG)) + os.sep
        if not os.path.isabs(dd) or os.path.normpath(dd) != dd or not dd.startswith(base) or not os.path.isdir(dd) or TAG[m] not in dd:
            stop(f'{nm}: gate folder not absolute / normalised / inside {base} / on disk / tagged {TAG[m]}: {dd}')
        if os.path.normpath(dd) == os.path.normpath(b.get('dir', '')):
            stop(f'{nm}: gate folder = stored folder')
        ka, kb = set(a) - set(IGNORE), set(b) - set(IGNORE)
        diff = sorted(k for k in ka | kb if a.get(k) != b.get(k))
        if diff:
            stop(f'{nm}: fields differ from {ref}: ' + ', '.join(f'{k} {a.get(k)} vs {b.get(k)}' for k in diff))
        dirs.append(os.stat(dd))
        out.append(f'{nm} {len(ka)} fields (mse {a["mse"]})')
    if (dirs[0].st_dev, dirs[0].st_ino) == (dirs[1].st_dev, dirs[1].st_ino):
        stop('G1 and G2 point to the same folder')
    return out, one_sha(g, SG)


def old_config(root):
    """12-02 part A (flif-v1-ett-m1): patch 32, flat head, no head wd / dropout; report only."""
    rows = [d for d in read(root, M1) if d.get('patch') == '32' and 'head' not in d and 'stride' not in d
            and d.get('ds') in ('ETTh1', 'ETTm1')]
    G = {}
    for m, c in COND.items():
        got = {}
        for d in rows:
            if d.get('cond') == c:
                k = (d['ds'], d['pl'], d['seed'])
                if k in got:
                    stop(f'{M1} {c} {k}: duplicate')
                finite(d, f'{M1} {c} {k}')
                got[k] = d
        if sorted(got) != sorted((ds, pl, s) for ds, pl in CELLS for s in SEEDS):
            stop(f'{M1} {c}: {len(got)} rows (want 12)')
        G[m] = got
    return G


def fmt(c):
    return (f"{c['R']:+.2f} % | {c['lower']}/{c['n']} | {c['verdict']} | {c['margin_mse']:+.5f} / {c['margin_mae']:+.5f} | "
            f"{c['energy_x']:.3f} | **{c['adoption']}**")


def side_json(root, name, need):
    p = os.path.join(root, 'forecasting', 'results', f'{SU}-{name}.json')
    if not os.path.isfile(p):
        stop(f'missing {p}')
    j = json.load(open(p))
    for k in need:
        if k not in j:
            stop(f'{p}: no {k}')
    return j


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.normpath(os.path.join(HERE, '..')))
    ap.add_argument('--gate-only', action='store_true')
    a = ap.parse_args(argv)
    root = os.path.normpath(a.root)
    gl, gsha = gate(root)
    print('GATE PASS: ' + ', '.join(gl) + f', sha {gsha}')
    if a.gate_only:
        return 0
    A, sha = load(root)
    if sha != gsha:
        stop(f'gate sha {gsha} != pool sha {sha}')
    C = {('O1', None): compare(A['F'], A['S'], CELLS), ('O2', None): compare(A['F'], A['M'], CELLS),
         ('O3', None): compare(A['F'], A['D'], CELLS)}
    for ds in ('ETTh1', 'ETTm1'):
        cs = [c for c in CELLS if c[0] == ds]
        for o, m in (('O1', 'S'), ('O2', 'M'), ('O3', 'D')):
            C[(o, ds)] = compare(A['F'], A[m], cs)
    order_shown = C[('O1', None)]['adoption'] == 'pass'
    mem_shown = C[('O2', None)]['adoption'] == 'pass'
    neo_shown = C[('O3', None)]['adoption'] == 'pass' and (order_shown or mem_shown)
    OG = old_config(root)
    OC = {o: compare(OG['F'], OG[m], CELLS) for o, m in (('O1', 'S'), ('O2', 'M'), ('O3', 'D'))}
    oj = side_json(root, 'order', ('models', 'R'))
    pj = side_json(root, 'probe', ('readings', 'horizon', 'lags', 'minlag'))
    want = sorted([ds, int(pl), int(s)] for ds, pl in CELLS for s in SEEDS)
    for m in ('F', 'D', 'M'):
        if sorted(map(list, oj['models'].get(m, {}).get('keys', []))) != want:
            stop(f'order json: model {m} rows do not match the 12 runs')
    if sorted(map(list, pj['keys'])) != want:
        stop('probe json: rows do not match the 12 runs')
    for m in ('F',):
        for x, k in zip(oj['models'][m]['normal'], oj['models'][m]['keys']):
            if abs(x - float(A[m][(k[0], str(k[1]), str(k[2]))]['mse'])) > 2e-6:
                stop(f'order json normal MSE {x} != RESULT row {k}')
    L = ['# Order / memory controls of the final forecasting recipe, ETTh1 / ETTm1 (pre-registered 2026-12-09)', '',
         f'Recipe: input 96, patch 8 / stride 4 (24 tokens), end-to-end, head wd 10 + head dropout 0.1. Pool sha {sha}; gate: '
         + '; '.join(gl) + '.', '',
         '## Main comparisons (12 pairs = ETTh1 / ETTm1 x H96 / H720 x seeds 42 / 7 / 2026)', '',
         '| id | A − B | R | A lower | clear difference | margin MSE / MAE (B − A) | energy A/B | adoption |', '|---|---|---|---|---|---|---|---|']
    lab = {'O1': 'F − S (order gain)', 'O2': 'F − M (memory gain)', 'O3': 'F − D (vs Spikformer(DE))'}
    for o in ('O1', 'O2', 'O3'):
        L.append(f'| {o} | {lab[o]} | ' + fmt(C[(o, None)]) + ' |')
    L += ['', f'- order gain shown: **{"yes" if order_shown else "no"}**; memory gain shown: **{"yes" if mem_shown else "no"}**; '
          f'Neocortex contribution shown (O3 pass and O1 or O2 pass): **{"yes" if neo_shown else "no"}**', '',
          '### per dataset (6 pairs, report)', '', '| id | dataset | R | A lower | clear difference | margin MSE / MAE | energy A/B | adoption |',
          '|---|---|---|---|---|---|---|---|']
    for o in ('O1', 'O2', 'O3'):
        for ds in ('ETTh1', 'ETTm1'):
            L.append(f'| {o} | {ds} | ' + fmt(C[(o, ds)]) + ' |')
    L += ['', '### cell means (MSE / MAE, mean of seeds 42 / 7 / 2026; seed MSEs in brackets)', '',
          '| model | ' + ' | '.join(f'{ds} H{pl}' for ds, pl in CELLS) + ' | energy µJ (mean) | rho_neo (mean) |', '|---' * 7 + '|']
    for m in ('F', 'S', 'M', 'D'):
        g = A[m]; cs = []
        for ds, pl in CELLS:
            ms = [float(g[(ds, pl, s)]['mse']) for s in SEEDS]
            cs.append(f"{st.mean(ms):.4f} / {st.mean(float(g[(ds, pl, s)]['mae']) for s in SEEDS):.4f} ({' / '.join(f'{x:.4f}' for x in ms)})")
        rn = [float(d['rho_neo']) for d in g.values() if d.get('rho_neo') not in (None, 'None')]
        L.append(f'| {NAME[m]} | ' + ' | '.join(cs) + f" | {st.mean(float(d['syn_energy_uJ']) for d in g.values()):.2f} | "
                 + (f'{st.mean(rn):.4f}' if rn else '—') + ' |')
    L += ['', '## Report: the same comparisons in the 12-02 old configuration (flif-v1-ett-m1: patch 32, flat head, no head wd / dropout)', '',
          '| id | A − B | R | A lower | clear difference | margin MSE / MAE | energy A/B | adoption |', '|---|---|---|---|---|---|---|---|']
    for o in ('O1', 'O2', 'O3'):
        L.append(f'| {o} | {lab[o]} | ' + fmt(OC[o]) + ' |')
    om = oj['models']
    mean = lambda xs: sum(xs) / len(xs)
    L += ['', '## Report: test-time reliance (order_eval_ordctl.py, no training; r = changed / normal test MSE − 1)', '',
          '| model | body r % (runs > 0) | order reading | memoff r % (runs > 0) | memory reading |', '|---|---|---|---|---|']
    for m in ('F', 'D', 'M'):
        x = om[m]
        L.append(f"| {NAME[m]} | {mean(x['body']):+.2f} ({sum(v > 0 for v in x['body'])}/12) | {x.get('order_reading', '— (check)')} | "
                 + (f"{mean(x['memoff']):+.2f} ({sum(v > 0 for v in x['memoff'])}/12) | {x['memory_reading']} |" if 'memoff' in x else '— | — |'))
    L += ['', '## Report: frozen-state recall probe (probe_recall.py; accumulation aux as a readout)', '',
          '| lag d | R2 input | R2 F | R2 Fmemoff | R2 M | K_mem | K_dyn |', '|---|---|---|---|---|---|---|']
    for d in pj['lags']:
        x = pj['readings'][str(d)]
        L.append(f"| {d} | {mean(x['input']):.4f} | {mean(x['F']):.4f} | {mean(x['Fmemoff']):.4f} | {mean(x['M']):.4f} | "
                 f"{mean(x['K_mem']):+.4f} {x['mem'] if d >= pj['minlag'] else '(report)'} | {mean(x['K_dyn']):+.4f} {x['dyn'] if d >= pj['minlag'] else '(report)'} |")
    L += ['', f"memory horizon (lags >= {pj['minlag']}): **{pj['horizon']} tokens**"]
    dec = dict(sha=sha, gate=gl, comparisons={f'{o}' + (f'_{ds}' if ds else ''): v for (o, ds), v in C.items()},
               old_config=OC, order_gain_shown=order_shown, memory_gain_shown=mem_shown, neocortex_contribution_shown=neo_shown,
               test_time={m: {k: om[m].get(k) for k in ('order_reading', 'memory_reading')} for m in om},
               probe_horizon=pj['horizon'], probe={d: {k: pj['readings'][str(d)][k] for k in ('mem', 'dyn')} for d in pj['lags'] if d >= pj['minlag']})
    res = os.path.join(root, 'forecasting', 'results')
    open(os.path.join(res, f'{SU}-summary.md'), 'w').write('\n'.join(L) + '\n')
    json.dump(dec, open(os.path.join(res, f'{SU}-decision.json'), 'w'), indent=1)
    print('\n'.join(L))
    return 0


if __name__ == '__main__':
    sys.exit(main())
