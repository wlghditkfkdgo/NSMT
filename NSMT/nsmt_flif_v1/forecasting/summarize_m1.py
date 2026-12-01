"""MODI 2026-12-01 (pre-registered in docs/MODI_PROJECT_LOG.md 2026-12-01; user request 12-01 "2. pop LIF (나)는 ETTm1/h1에서 실험. test
결과로 '시간 순서 사용'에 대해 비교 + head가 순서를 못 보게 하는 시험도 진행(m1 vs. m2) 3. learned τ ... soma learned τ 에서, patch 길이+slide를
다르게 해서 추가 실험 진행"): readings of suites flif-v1-ett-m1 (parts A, B), flif-v1-ett-ltaup (part C) and flif-v1-ett-m1-repro (gate).
Fail closed: any missing / duplicate / unexpected row, SKIP, non-finite value, more than one code sha (all three suites share one sha), a
reproduction that is not string-identical to its stored run (every field except time_s / sha / dir), or a missing file stops without a
decision.

Models (pairs = same dataset, horizon H96 / H720 and seed 42 / 7 / 2026; all input 96, no relative position bias, WDX 1, VPE 4):
  base / nml / nshuf / sf   pop LIF (나) rd_pop_lif_memd, its memoryless Neocortex (_nml), its order-shuffled Neocortex (_nshuf),
                            Spikformer(DE) spkall_lif; patch 32 / stride 16 (6 tokens)
  part A (flat head)        ETTh1 / ETTm1 (new); reference ETTh2 / ETTm2 = stored flif-v1-ett-memdtune (base) / flif-v1-ett-p32 (others)
  part B (HEAD=mean)        the same four models with the token-mean head on ETTm1 / ETTm2 (new); flat counterparts = part A (ETTm1) and
                            the stored ETTm2 runs
  part C (learnable tau)    rd_pop_lif_memd_ltau on ETTh2 / ETTm2 at patch / stride 8 / 4 (24 tokens), 16 / 8 (12 tokens), 32 / 8 (10
                            tokens); fixed-tau references flif-v1-ett-rd (8 / 4), flif-v1-ett-memdtune patch=16 (16 / 8), flif-v1-ett-pgrid
                            patch=32 stride=8 (32 / 8); report only: 32 / 16 from flif-v1-ett-bdlt vs memdtune patch=32
Comparisons A vs B: R = mean(A / B - 1) of MSE over the pairs; clear difference "better" iff R <= -1 % and A lower in >= 2/3 of the pairs
(8 of 12, 4 of 6), "worse" mirrored; adoption: margin = B - A of the cell means (mean of 3 seeds per cell, then the cells) >= 0.001 on MSE
AND MAE and energy A / B <= 1.5 -> "pass" ("energy over" / "below").
Pre-registered decisions:
  DA1 order gain on ETTh1 / ETTm1 shown iff A1 (base vs nshuf, 12 pairs) = pass; DA2 memory gain iff A2 (base vs nml) = pass;
  DA3 Neocortex contribution on ETTh1 / ETTm1 shown iff A3 (base vs sf) = pass AND (A1 = pass OR A2 = pass). Per dataset: secondary.
  DB1(X) order use pays off with the order-blind head on X (ETTm1, ETTm2; 6 pairs each) iff B1 (base_m vs nshuf_m) = pass on X;
  DB2(X) Neocortex contribution with the order-blind head iff B3 (base_m vs sf_m) = pass AND (B1 = pass OR B2 = pass) on X;
  DB3 (descriptive, no test across datasets) "ETTm1 needs the body's order more than ETTm2" iff DB1(ETTm1) shown and R_B1(ETTm1) <
  R_B1(ETTm2).
  DC(p) learnable tau adopted at point p iff C(p) (ltau vs fixed tau at p, 12 pairs) = pass; three points are tested, so a pass is a
  candidate for the base until confirmed (the base model does not change in this batch).
Report only: reliance (forecasting/results/flif-v1-ett-m1-order.json if present), Neocortex spike rates, learned time constants per point,
energy, SpikF paper rows for the new cells, best epochs, run times.
usage (forecasting folder): python summarize_m1.py [--root <nsmt_flif_v1 dir>]
  -> results/flif-v1-ett-m1/{summary.md, decision.json}
"""
import argparse
import csv
import json
import math
import os
import statistics as st
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SU, SUC, SUR = 'flif-v1-ett-m1', 'flif-v1-ett-ltaup', 'flif-v1-ett-m1-repro'
SEEDS = ('42', '7', '2026')
H = ('96', '720')
BAR, EMAX = 0.001, 1.5
CONDS = {'base': 'rd_pop_lif_memd', 'nml': 'rd_pop_lif_memd_nml', 'nshuf': 'rd_pop_lif_memd_nshuf', 'sf': 'spkall_lif'}
NAMES = {'base': 'pop LIF (나)', 'nml': 'memoryless Neocortex', 'nshuf': 'order-shuffled Neocortex', 'sf': 'Spikformer(DE)'}
EXTRA = ('emb', 'tl', 'lr', 'pt', 'bs', 'wu', 'drop', 'auxs', 'wd')   # every optional RESULT field of both runners except patch / stride / head
# (12-01 audit 200: 'wd' was missing, a non-default weight decay row would have been accepted; no queued run sets WD)
POINTS = {'8/4': (None, None, 24), '16/8': ('16', None, 12), '32/8': ('32', '8', 10)}
NEO = (('input', 'encoding_neo.emb_lif.neuron'), ('layer 0', 'time_block.Mem.0.lif.neuron'), ('layer 1', 'time_block.Mem.1.lif.neuron'))


def stop(msg):
    sys.exit(f'STOP: {msg}')


def kv(l):
    return dict(t.split('=', 1) for t in l.split()[1:] if '=' in t)


def read(root, suite):
    rows = []
    for l in open(os.path.join(root, 'forecasting', 'results', suite, 'raw.txt')):
        if l.startswith('SKIP'):
            stop(f'SKIP line in {suite}')
        if l.startswith('RESULT'):
            rows.append(kv(l))
    return rows


def cells_of(dss):
    return [(ds, pl) for ds in dss for pl in H]


def pick(rows, name, keep, cells):
    got = {}
    for d in rows:
        if keep(d):
            k = (d['ds'], d['pl'], d['seed'])
            if k in got:
                stop(f'duplicate {name} {k}')
            for m in ('mse', 'mae', 'syn_energy_uJ'):
                if not math.isfinite(float(d[m])):
                    stop(f'non-finite {m} in {name} {k}')
            got[k] = d
    want = {(ds, pl, s) for ds, pl in cells for s in SEEDS}
    if set(got) != want:
        stop(f'{name} has {len(got)} runs ({sorted(set(got) - want)} unexpected), missing {sorted(want - set(got))}')
    return got


def plain(d, patch, stride=None):
    return d.get('patch') == patch and d.get('stride') == stride and not any(k in d for k in EXTRA)


def check_new(d, suite):
    if d.get('pe') != '0' or d.get('seq_len') != '96' or d.get('wdx') != '1' or d.get('vpe') != '4' or any(k in d for k in EXTRA):
        stop(f'{suite} {d["cond"]} {d["ds"]} {d["pl"]} {d["seed"]}: setting pe {d.get("pe")} seq {d.get("seq_len")} wdx {d.get("wdx")} '
             f'vpe {d.get("vpe")} extra {[k for k in EXTRA if k in d]}')


def load(root):
    new, nc, rep = read(root, SU), read(root, SUC), read(root, SUR)
    shas = {d['sha'] for d in new + nc + rep}
    if len(shas) != 1:
        stop(f'code shas {sorted(shas)} in {SU} / {SUC} / {SUR}')
    M = {}
    for d in new:
        check_new(d, SU)
        if d['cond'] not in CONDS.values() or d.get('patch') != '32' or 'stride' in d or d.get('head') not in (None, 'mean'):
            stop(f'{SU}: unexpected row {d["cond"]} patch {d.get("patch")} stride {d.get("stride")} head {d.get("head")}')
    for m, c in CONDS.items():
        M[('A', m)] = pick(new, f'A {m}', lambda d, c=c: d['cond'] == c and 'head' not in d, cells_of(('ETTh1', 'ETTm1')))
        M[('B', m)] = pick(new, f'B {m}', lambda d, c=c: d['cond'] == c and d.get('head') == 'mean', cells_of(('ETTm1', 'ETTm2')))
    if len(new) != 96:
        stop(f'{SU} has {len(new)} rows, expected 96')
    ref = cells_of(('ETTh2', 'ETTm2'))
    md, p32 = read(root, 'flif-v1-ett-memdtune'), read(root, 'flif-v1-ett-p32')
    M[('R', 'base')] = pick(md, 'R base', lambda d: d['cond'] == CONDS['base'] and plain(d, '32'), ref)
    for m in ('nml', 'nshuf', 'sf'):
        M[('R', m)] = pick(p32, f'R {m}', lambda d, c=CONDS[m]: d['cond'] == c and plain(d, '32'), ref)
    for d in nc:
        check_new(d, SUC)
        if d['cond'] != 'rd_pop_lif_memd_ltau' or 'head' in d or (d.get('patch'), d.get('stride')) not in [v[:2] for v in POINTS.values()]:
            stop(f'{SUC}: unexpected row {d["cond"]} patch {d.get("patch")} stride {d.get("stride")} head {d.get("head")}')
    if len(nc) != 36:
        stop(f'{SUC} has {len(nc)} rows, expected 36')
    rd, pg, bd = read(root, 'flif-v1-ett-rd'), read(root, 'flif-v1-ett-pgrid'), read(root, 'flif-v1-ett-bdlt')
    for p, (pa, sd, _) in POINTS.items():
        M[('C', 'ltau', p)] = pick(nc, f'C ltau {p}', lambda d, pa=pa, sd=sd: d.get('patch') == pa and d.get('stride') == sd, ref)
    M[('C', 'fixed', '8/4')] = pick(rd, 'C fixed 8/4', lambda d: d['cond'] == CONDS['base'] and plain(d, None), ref)
    M[('C', 'fixed', '16/8')] = pick(md, 'C fixed 16/8', lambda d: d['cond'] == CONDS['base'] and plain(d, '16'), ref)
    M[('C', 'fixed', '32/8')] = pick(pg, 'C fixed 32/8', lambda d: d['cond'] == CONDS['base'] and plain(d, '32', '8'), ref)
    M[('C', 'ltau', '32/16')] = pick(bd, 'C ltau 32/16', lambda d: d['cond'] == 'rd_pop_lif_memd_ltau' and plain(d, '32'), ref)
    M[('C', 'fixed', '32/16')] = M[('R', 'base')]
    # reproduction gate: three fixed-tau runs, string-identical to the stored ones except time_s / sha / dir
    stored = {('8/4',): pick(rd, 'repro ref 8/4', lambda d: d['cond'] == CONDS['base'] and plain(d, None), ref),
              ('32/8',): pick(pg, 'repro ref 32/8', lambda d: d['cond'] == CONDS['base'] and plain(d, '32', '8'), ref),
              ('32/16',): M[('R', 'base')]}
    if len(rep) != 3:
        stop(f'{SUR} has {len(rep)} rows, expected 3')
    seen = set()
    for d in rep:
        check_new(d, SUR)
        pt = {(None, None): '8/4', ('32', '8'): '32/8', ('32', None): '32/16'}.get((d.get('patch'), d.get('stride')))
        if d['cond'] != CONDS['base'] or pt is None or (d['ds'], d['pl'], d['seed']) != ('ETTh2', '96', '42') or 'head' in d or pt in seen:
            stop(f'{SUR}: unexpected row {d["cond"]} {d["ds"]} {d["pl"]} {d["seed"]} patch {d.get("patch")} stride {d.get("stride")}')
        seen.add(pt)
        s = stored[(pt,)][('ETTh2', '96', '42')]
        diff = sorted(k for k in set(d) | set(s) if k not in ('time_s', 'sha', 'dir') and d.get(k) != s.get(k))
        if diff:
            stop(f'reproduction {pt} differs from the stored run in {diff}: ' + '; '.join(f'{k} {s.get(k)} -> {d.get(k)}' for k in diff[:6]))
    return M, shas.pop()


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


def rates(d):
    p = os.path.join(d['dir'], 'log', 'neuron_energy.csv')
    if not os.path.isfile(p):
        stop(f'missing {p}')
    return {x['module']: float(x['rho']) for x in csv.DictReader(open(p))}


def tau_table(M):
    """learned time constants of part C per point (checkpoint.pth = the tested best-validation model)."""
    import torch
    acc = {}
    for p in list(POINTS) + ['32/16']:
        for k, d in M[('C', 'ltau', p)].items():
            ck = os.path.join(d['dir'], 'model_state', 'checkpoint.pth')
            if not os.path.isfile(ck):
                stop(f'missing {ck}')
            sd = torch.load(ck, map_location='cpu')
            keys = [x for x in sd if x.endswith(('tau_rho', 'tau_s_rho'))]
            if not keys:
                stop(f'no tau parameters in {ck}')
            for x in keys:
                y = x[len('inner.'):] if x.startswith('inner.') else x
                part = 'input' if y.startswith('encoding_neo.') else ('layer ' + y.split('.')[2]) if y.startswith('time_block.Mem.') else None
                if part is None:
                    stop(f'tau parameter outside the Neocortex: {x}')
                tau = 1. + torch.exp(sd[x].double())
                if not torch.isfinite(tau).all():
                    stop(f'non-finite tau in {ck} {x}')
                cols = [('soma', 2., tau.reshape(-1))] if x.endswith('tau_s_rho') else \
                       [(f'branch {j}', (4., 8., 16., 32.)[j], tau[:, j]) for j in range(tau.shape[1])]
                for nm, t0, v in cols:
                    acc.setdefault((p, part, nm, t0), []).append(v)
    out = []
    for (p, part, nm, t0), vs in acc.items():
        v = torch.cat(vs)
        q = torch.quantile(v, torch.tensor([.1, .5, .9], dtype=v.dtype)).tolist()
        out.append(dict(point=p, part=part, tau=nm, init=t0, runs=len(vs), units=int(v.numel()), median=q[1], q10=q[0], q90=q[2],
                        shorter=float((v < 0.9 * t0).double().mean()), longer=float((v > 1.1 * t0).double().mean())))
    order = list(POINTS) + ['32/16']
    out.sort(key=lambda r: (order.index(r['point']), r['part'], r['init'] if r['tau'] != 'soma' else 1e9))
    return out


def spikf_rows():
    try:
        s = subprocess.check_output(['git', 'show', 'origin/exp/f-lif-pop-v3:NSMT/cinc_mixer_v1/results/ett-full16-20261124/refs16.json'],
                                    cwd=HERE, stderr=subprocess.DEVNULL)
        r = json.loads(s)['models']['SpikF']['rows']
        return {(ds, pl): tuple(r[f'{ds} {pl}']) for ds in ('ETTh1', 'ETTm1', 'ETTh2', 'ETTm2') for pl in H}
    except Exception:                                                  # report only
        return None


def fmt(c):
    return (f"{c['R']:+.2f} | {c['lower']}/{c['n']} | {c['verdict']} | {c['margin_mse']:+.4f} / {c['margin_mae']:+.4f} | "
            f"{c['energy_x']:.2f} | {c['adoption']}")


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--root', default=os.path.dirname(HERE)); ap.add_argument('--no_tau', action='store_true')
    a = ap.parse_args(argv)
    M, sha = load(a.root)
    CA, CB = cells_of(('ETTh1', 'ETTm1')), {x: cells_of((x,)) for x in ('ETTm1', 'ETTm2')}
    TA = {'A1': ('base', 'nshuf'), 'A2': ('base', 'nml'), 'A3': ('base', 'sf'), 'A4': ('nshuf', 'nml'), 'A5': ('nml', 'sf')}
    C = {}
    for t, (x, y) in TA.items():
        C[t] = compare(M[('A', x)], M[('A', y)], CA)
        for ds in ('ETTh1', 'ETTm1'):
            C[f'{t} {ds}'] = compare(M[('A', x)], M[('A', y)], cells_of((ds,)))
        C[f'{t} ref'] = compare(M[('R', x)], M[('R', y)], cells_of(('ETTh2', 'ETTm2')))
        for ds in ('ETTh2', 'ETTm2'):
            C[f'{t} ref {ds}'] = compare(M[('R', x)], M[('R', y)], cells_of((ds,)))
    flat = {('ETTm1', m): M[('A', m)] for m in CONDS}
    flat.update({('ETTm2', m): M[('R', m)] for m in CONDS})
    TB = {'B1': ('base', 'nshuf'), 'B2': ('base', 'nml'), 'B3': ('base', 'sf'), 'B6': ('nshuf', 'nml')}
    for ds, cl in CB.items():
        for t, (x, y) in TB.items():
            C[f'{t} {ds}'] = compare(M[('B', x)], M[('B', y)], cl)
        C[f'B4 {ds}'] = compare(M[('B', 'base')], flat[(ds, 'base')], cl)
        C[f'B5 {ds}'] = compare(M[('B', 'sf')], flat[(ds, 'sf')], cl)
    for t, (x, y) in TB.items():
        C[f'{t} both'] = compare(M[('B', x)], M[('B', y)], CB['ETTm1'] + CB['ETTm2'])
    for p in list(POINTS) + ['32/16']:
        C[f'C {p}'] = compare(M[('C', 'ltau', p)], M[('C', 'fixed', p)], cells_of(('ETTh2', 'ETTm2')))
        C[f'C {p} vs base'] = compare(M[('C', 'ltau', p)], M[('C', 'fixed', '32/16')], cells_of(('ETTh2', 'ETTm2')))
    P = lambda t: C[t]['adoption'] == 'pass'
    dec = {'DA1 order gain (ETTh1 / ETTm1)': 'shown' if P('A1') else 'not shown',
           'DA2 memory gain (ETTh1 / ETTm1)': 'shown' if P('A2') else 'not shown',
           'DA3 Neocortex contribution (ETTh1 / ETTm1)': 'shown' if P('A3') and (P('A1') or P('A2')) else 'not shown'}
    for ds in ('ETTh1', 'ETTm1'):
        dec[f'DA secondary {ds}: order / memory / contribution'] = ' / '.join(
            'shown' if v else 'not shown' for v in (P(f'A1 {ds}'), P(f'A2 {ds}'), P(f'A3 {ds}') and (P(f'A1 {ds}') or P(f'A2 {ds}'))))
    for ds in CB:
        dec[f'DB1 order use pays off, order-blind head ({ds})'] = 'shown' if P(f'B1 {ds}') else 'not shown'
        dec[f'DB2 Neocortex contribution, order-blind head ({ds})'] = 'shown' if P(f'B3 {ds}') and (P(f'B1 {ds}') or P(f'B2 {ds}')) else 'not shown'
    dec['DB3 ETTm1 needs the body order more than ETTm2 (descriptive)'] = \
        'supported' if P('B1 ETTm1') and C['B1 ETTm1']['R'] < C['B1 ETTm2']['R'] else 'not supported'
    for p in POINTS:
        dec[f'DC learnable tau at patch / stride {p}'] = 'candidate (adoption bar passed; 3 points tested, base unchanged)' if P(f'C {p}') else 'not adopted'
    # report only
    rate = {}
    for key in [('A', m) for m in CONDS if m != 'sf'] + [('B', m) for m in CONDS if m != 'sf'] + [('C', 'ltau', p) for p in POINTS]:
        g = M[key]; Rr = {k: rates(d) for k, d in g.items()}
        lab = ' '.join(key)
        rate[lab] = {}
        for nm, mod in NEO:
            v = [Rr[k][mod] for k in Rr if mod in Rr[k]]
            if nm != 'layer 1' and len(v) != len(g):
                stop(f'{lab}: {mod} in {len(v)} of {len(g)} runs')
            rate[lab][nm] = (100 * st.mean(v), 100 * min(v), 100 * max(v)) if v else None
    taus = [] if a.no_tau else tau_table(M)
    rel_path = os.path.join(a.root, 'forecasting', 'results', SU + '-order.json')
    rel = json.load(open(rel_path)) if os.path.isfile(rel_path) else None
    spk = spikf_rows()

    L = ['# ETTh1 / ETTm1 order use, order-blind head, learnable tau at other patch / stride (pre-registered reading)', '',
         f'Pre-registered: docs/MODI_PROJECT_LOG.md 2026-12-01. Code sha (all three suites): {sha}. Reproductions (3, fixed tau, ETTh2 H96 '
         'seed 42 at patch / stride 8 / 4, 32 / 8, 32 / 16): string-identical to the stored runs.', '', '## Decisions', '']
    L += [f'- **{k}: {v}**' for k, v in dec.items()]
    L += ['', '## Comparisons (A vs B; R = mean(A / B - 1) of MSE; margin = B - A of the cell means, positive = A better)', '',
          '| id | cells | A | B | R % | A lower | verdict | margin MSE / MAE | energy A/B | adoption |', '|---|---|---|---|---|---|---|---|---|---|']
    for t, (x, y) in TA.items():
        for suf, cl in (('', 'ETTh1 + ETTm1'), (' ETTh1', 'ETTh1'), (' ETTm1', 'ETTm1'), (' ref', 'ETTh2 + ETTm2 (stored)'),
                        (' ref ETTh2', 'ETTh2 (stored)'), (' ref ETTm2', 'ETTm2 (stored)')):
            L.append(f'| {t} | {cl} | {NAMES[x]} | {NAMES[y]} | {fmt(C[t + suf])} |')
    TBN = dict(TB, B4=('base', 'base'), B5=('sf', 'sf'))
    for t in ('B1', 'B2', 'B3', 'B6', 'B4', 'B5'):
        x, y = TBN[t]
        for ds in ('ETTm1', 'ETTm2') + (('both',) if t in TB else ()):
            yb = f'{NAMES[y]}, flat head' if t in ('B4', 'B5') else f'{NAMES[y]}, mean head'
            L.append(f'| {t} | {ds if ds != "both" else "ETTm1 + ETTm2"} | {NAMES[x]}, mean head | {yb} | {fmt(C[f"{t} {ds}"])} |')
    for p in list(POINTS) + ['32/16']:
        L.append(f'| C {p} | ETTh2 + ETTm2 | learnable tau, {p} | fixed tau, {p} | {fmt(C[f"C {p}"])} |')
        L.append(f'| C {p} vs base | ETTh2 + ETTm2 | learnable tau, {p} | fixed tau, 32/16 (base) | {fmt(C[f"C {p} vs base"])} |')
    L += ['', '## Per cell (test MSE / MAE, mean of 3 seeds)', '']
    groups = [('A', CA, 'flat head, new'), ('R', cells_of(('ETTh2', 'ETTm2')), 'flat head, stored'), ('B', CB['ETTm1'] + CB['ETTm2'], 'mean head, new')]
    for g, cl, lab in groups:
        L += [f'### {lab}', '', '| model | ' + ' | '.join(f'{ds} H{pl}' for ds, pl in cl) + ' | mean | energy µJ |', '|---' * (len(cl) + 3) + '|']
        for m in CONDS:
            d = M[(g, m)]
            L.append(f'| {NAMES[m]} | ' + ' | '.join(f"{st.mean(float(d[(ds, pl, s)]['mse']) for s in SEEDS):.4f} / "
                                                     f"{st.mean(float(d[(ds, pl, s)]['mae']) for s in SEEDS):.4f}" for ds, pl in cl)
                     + f" | {cmean(d, 'mse', cl):.4f} / {cmean(d, 'mae', cl):.4f} | {cmean(d, 'syn_energy_uJ', cl):.2f} |")
        if spk and g != 'B':
            L.append('| SpikF (paper) | ' + ' | '.join(f'{spk[c][0]:.4f} / {spk[c][1]:.4f}' for c in cl) + ' | '
                     f'{st.mean(spk[c][0] for c in cl):.4f} / {st.mean(spk[c][1] for c in cl):.4f} | — |')
        L.append('')
    cl = cells_of(('ETTh2', 'ETTm2'))
    L += ['### learnable tau (ETTh2 / ETTm2)', '', '| model | ' + ' | '.join(f'{ds} H{pl}' for ds, pl in cl) + ' | mean | energy µJ |', '|---' * 7 + '|']
    for p in list(POINTS) + ['32/16']:
        for kind in ('ltau', 'fixed'):
            d = M[('C', kind, p)]
            L.append(f'| {kind} {p} | ' + ' | '.join(f"{st.mean(float(d[(ds, pl, s)]['mse']) for s in SEEDS):.4f} / "
                                                     f"{st.mean(float(d[(ds, pl, s)]['mae']) for s in SEEDS):.4f}" for ds, pl in cl)
                     + f" | {cmean(d, 'mse', cl):.4f} / {cmean(d, 'mae', cl):.4f} | {cmean(d, 'syn_energy_uJ', cl):.2f} |")
    L += ['', '## Neocortex spike rates % (mean, min .. max over runs)', '', '| model | input | layer 0 | layer 1 |', '|---|---|---|---|']
    for lab, r in rate.items():
        L.append(f'| {lab} | ' + ' | '.join('—' if r[nm] is None else f'{r[nm][0]:.2f} ({r[nm][1]:.2f} .. {r[nm][2]:.2f})' for nm, _ in NEO) + ' |')
    if taus:
        L += ['', '## Learned time constants (part C; tau = 1 + exp(rho); runs / units = the checkpoints and units behind each row: ETTh2 has one '
              'Neocortex layer, so layer 1 rows come from the 6 ETTm2 runs only)', '',
              '| point | Neocortex neuron | tau | runs | units | initial | median | 10 % .. 90 % | units shorter by > 10 % | longer by > 10 % |',
              '|---|---|---|---|---|---|---|---|---|---|']
        for r in taus:
            L.append(f"| {r['point']} | {r['part']} | {r['tau']} | {r['runs']} | {r['units']} | {r['init']:g} | {r['median']:.3f} | {r['q10']:.3f} .. {r['q90']:.3f} | "
                     f"{100 * r['shorter']:.1f} % | {100 * r['longer']:.1f} % |")
    L += ['', 'Reliance (no training): ' + ('see ' + SU + '-order.md' if rel else 'not available when this summary was written'), '',
          'Best epoch : best val : epochs run : step, run time (new suites):', '']
    for key in [k for k in M if k[0] in ('A', 'B') or (k[0] == 'C' and k[1] == 'ltau' and k[2] in POINTS)]:
        g = M[key]
        L.append(f"- {' '.join(key)}: time {min(int(d['time_s']) for d in g.values())}-{max(int(d['time_s']) for d in g.values())} s; "
                 + ', '.join(f"{ds} H{pl} s{s} {g[(ds, pl, s)].get('best_epoch_val_epochs', '?')}" for ds, pl, s in sorted(g)))
    od = os.path.join(a.root, 'forecasting', 'results', SU)
    os.makedirs(od, exist_ok=True)
    open(os.path.join(od, 'summary.md'), 'w').write('\n'.join(L) + '\n')
    out = dict(decisions=dec, comparisons=C, rates=rate, taus=taus, sha=sha)
    json.dump(out, open(os.path.join(od, 'decision.json'), 'w'), indent=1)
    print('\n'.join(L))
    return out


if __name__ == '__main__':
    main()
