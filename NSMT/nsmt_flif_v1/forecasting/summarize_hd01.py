"""MODI 2026-12-08 (main recipe = head wd 10 + head dropout 0.1, user decision 12-08 "(나) dropout 0.1로 진행하자"; pre-registered in
docs/MODI_PROJECT_LOG.md). One end-to-end recipe for every row: body weight decay 0.06 (BN / bias none), the flat head's weights at
weight decay 10 (--head_wd 10), dropout 0.1 on the flat head's input during training (--head_dropout 0.1), no head refit; patch 8 /
stride 4, seeds 42 / 7 / 2026.
  gate     suite flif-v1-ett-hd01-repro, exactly 2 rows, string-identical to the stored rows in every field except time_s / sha / dir:
           G1 rd_pop_lif_memd HWD 10 DROP 0.1 ETTh1 H96 seed 42 vs flif-v1-ett-hdrop0.1h96; G2 spkall_lif (no HWD, no DROP) ETTh1 H96
           seed 42 vs flif-v1-ett-hwd-repro. Every new suite must carry the gate sha. Otherwise STOP (nothing judged).
  main     16-cell ETT table (input 96): pop LIF (나) rd_pop_lif_memd, H96 = flif-v1-ett-hdrop0.1h96 (stored), H192 / H336 =
           flif-v1-ett-hd01-mid (new, 24 runs), H720 = flif-v1-ett-hdrop0.1 (stored). Rows: SNN SpikF / SpikeRNN / iSpikformer (SpikF
           Table 12) and DNN Informer / FEDformer / PatchTST / ETSformer / Autoformer (TimesNet Table 13), from refs16.json on
           origin/exp/f-lif-pop-v3 (read only); SpikF syops energy per cell from spikf16/spikf_syops_<ds>.csv there.
           Report (the 11-24 table rule, no adoption decision): 16-cell mean of the seed means; per row: margins row - ours (MSE /
           MAE), 'line' = both >= 0.001, cells where ours is lower; energy rule = ours (syn_energy_uJ, seed mean) below SpikF in every
           cell; 'all rows' = every row's line and the energy rule. Per cell: rank among the 9 rows, mean ± std, seeds.
  ablation Neocortex removal, H720, both models trained with the recipe above. full = rd_pop_lif_memd (input 96 = flif-v1-ett-hdrop0.1
           stored; input 336 / 720 = flif-v1-ett-hd01-full336 / -full720, ETTh1 / ETTm1); w/o Neocortex = spkall_lif (input 96 =
           flif-v1-ett-hd01-wo96, 4 datasets; input 336 / 720 = flif-v1-ett-hd01-wo336 / -wo720, ETTh1 / ETTm1).
           B     input 96, 4 datasets x 3 seeds = 12 pairs: R = mean pair (MSE_full / MSE_w/o - 1); "better" R <= -1 % with >= 8 / 12
                 lower, "worse" the mirror, else "no clear difference"; bar: 4-dataset mean MSE and MAE both >= 0.001 lower, energy
                 <= 1.5x.
           A(L)  ETTh1 / ETTm1, 6 pairs at input L in 96 / 336 / 720; the same rule with >= 4 / 6 (2-dataset means for the bar).
           G(L)  per pair g = r(L) - r(96) in %p, L = 336 / 720; "grows" mean <= -1 with >= 4 / 6 negative, "shrinks" the mirror,
                 else "no change".
           claim supported = for L = 336 or 720: A(L) better and bar pass and G(L) grows; opposite = A(L) worse or G(L) shrinks for
                 some L (and nothing supported); mixed = both; partial = otherwise some A(L) better or G(L) grows; not supported = none
                 (the 12-05 16:03 rule).
           Report only: per dataset R, each model's input L - input 96 (6 pairs), per-seed values, energy, validation.
Any SKIP, missing / duplicate / extra row, override field, second sha in a suite, non-finite value, run folder outside its suite or
reused, or a failed gate stops. Gate run folders (added 12-08 23:2x after the pool, audit NF-006-HDROP-GATE-DIR): G1 and G2 must use
different folders, each an absolute normalised path carrying its own model tag, present on disk (so this needs the local log folder).
Folder identity (added 12-09 after both pools, audit NF-008-ADHD01-GATE-DIR / NF-006): no gate folder is or passes through a symbolic
link, and G1, G2 and their two stored folders are four different folders on disk (device, inode), all present.
usage (forecasting folder, snn_recall python): python summarize_hd01.py [--res results] [--gate-only]
  -> <res>/flif-v1-ett-hd01-summary.md, <res>/flif-v1-ett-hd01-decision.json
"""
import argparse
import csv
import io
import json
import math
import os
import statistics as st
import subprocess

from summarize_hdrop import OTHER
from summarize_hwd import BRANCH, REFS, fin, num, rows, stop

HERE = os.path.dirname(os.path.abspath(__file__))
HWD, DROP = '10', '0.1'
POP, WO = 'rd_pop_lif_memd', 'spkall_lif'
DSS, LDS = ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2'), ('ETTh1', 'ETTm1')
SEEDS = ('42', '7', '2026')
PL4, LS = ('96', '192', '336', '720'), ('96', '336', '720')
H96, H720 = 'flif-v1-ett-hdrop0.1h96', 'flif-v1-ett-hdrop0.1'
GATE, G2REF = 'flif-v1-ett-hd01-repro', 'flif-v1-ett-hwd-repro'
MID = 'flif-v1-ett-hd01-mid'
FULL = {'336': 'flif-v1-ett-hd01-full336', '720': 'flif-v1-ett-hd01-full720'}
WOS = {'96': 'flif-v1-ett-hd01-wo96', '336': 'flif-v1-ett-hd01-wo336', '720': 'flif-v1-ett-hd01-wo720'}
NEW = (MID, *FULL.values(), *WOS.values())
BASE = ('SpikF', 'SpikeRNN', 'iSpikformer', 'Informer', 'FEDformer', 'PatchTST', 'ETSformer', 'Autoformer')
SNN = BASE[:3]
SPIKF_E = 'NSMT/cinc_mixer_v1/results/ett-full16-20261124/spikf16/spikf_syops_{}.csv'
K4 = [(ds, s) for ds in DSS for s in SEEDS]
K2 = [(ds, s) for ds in LDS for s in SEEDS]


def recipe(d, cond, seq):
    return (d.get('cond') == cond and d.get('hwd') == HWD and d.get('drop') == DROP and d.get('seq_len') == seq and d.get('wdx') == '1'
            and d.get('vpe') == '4' and d.get('pe') == '0' and not any(k in d for k in OTHER))


def load(res, suite, cond, seq, pls, dss):
    """{(ds, pl, seed): values}; one sha, the full grid, run folders inside the suite and tagged <cond>_hwd10"""
    out, shas, dirs = {}, set(), set()
    for d in rows(res, suite):
        where = f'{suite} {d.get("cond")} {d.get("ds")} {d.get("pl")} {d.get("seed")} seq {d.get("seq_len")}'
        if not recipe(d, cond, seq):
            stop(f'{where}: unexpected row (cond / hwd / drop / seq_len / override / wdx / vpe / pe)')
        k = (d.get('ds'), d.get('pl'), d.get('seed'))
        if k[0] not in dss or k[1] not in pls or k[2] not in SEEDS:
            stop(f'{where}: cell outside the grid')
        if k in out:
            stop(f'{where}: duplicate row')
        if (d['dir'] in dirs or f'/{suite}/{k[0]}/p{k[1]}/' not in d['dir'] or f'+{cond}_hwd{HWD}+seed{k[2]}+' not in d['dir']
                or not d['dir'].endswith(f'_wdx_hwd{HWD}_vpe4')):
            stop(f'{where}: run folder reused or outside the suite / without the _hwd tag: {d["dir"]}')
        dirs.add(d['dir']); shas.add(d['sha'])
        out[k] = num(d, where)
    if len(shas) != 1:
        stop(f'{suite}: {len(shas)} code versions {sorted(shas)}')
    want = {(ds, pl, s) for ds in dss for pl in pls for s in SEEDS}
    if set(out) != want:
        stop(f'{suite}: {len(out)} / {len(want)} runs; missing {sorted(want - set(out))[:6]}')
    return out, shas.pop(), dirs


def is_g1(d):
    return recipe(d, POP, '96') and d.get('ds') == 'ETTh1' and d.get('pl') == '96' and d.get('seed') == '42'


def is_g2(d):
    return (d.get('cond') == WO and 'hwd' not in d and 'drop' not in d and d.get('seq_len') == '96' and d.get('wdx') == '1'
            and d.get('vpe') == '4' and d.get('pe') == '0' and not any(k in d for k in OTHER) and d.get('ds') == 'ETTh1'
            and d.get('pl') == '96' and d.get('seed') == '42')


def pick(rs, pred, name):
    x = [d for d in rs if pred(d)]
    if len(x) != 1:
        stop(f'{name}: {len(x)} matching rows, want 1')
    return x[0]


def same(g, r, name):
    diff = sorted(k for k in set(g) | set(r) if k not in ('time_s', 'sha', 'dir') and g.get(k) != r.get(k))
    if diff:
        stop(f'gate {name}: differs from the stored run in {diff}: ' + '; '.join(f'{k} {r.get(k)} -> {g.get(k)}' for k in diff[:8]))
    if f'/{GATE}/ETTh1/p96/' not in g['dir']:
        stop(f'gate {name}: run folder outside {GATE}: {g["dir"]}')
    return dict(fields=len(set(g) - {'time_s', 'sha', 'dir'}), mse=g['mse'], mae=g['mae'], sha_stored=r['sha'], sha=g['sha'], dir=g['dir'])


def gate_dir(g, tag, end, name):
    # MODI 2026-12-08 23:2x (audit NF-006-HDROP-GATE-DIR): the gate run folder must be an absolute normalised path, carry its own
    # model tag (so G1 / G2 cannot be swapped) and exist on disk. Added after the pool; the gate rows themselves are unchanged.
    p = g['dir']
    if not (os.path.isabs(p) and os.path.normpath(p) == p):
        stop(f'gate {name}: run folder is not an absolute normalised path: {p}')
    if f'+{tag}+seed42+' not in p or not p.endswith(end):
        stop(f'gate {name}: run folder is not a {tag} seed 42 folder ending {end}: {p}')
    if not os.path.isdir(p):
        stop(f'gate {name}: run folder missing on disk: {p}')
    if os.path.realpath(p) != p:      # MODI 2026-12-09 (audit NF-008-ADHD01-GATE-DIR / NF-006)
        stop(f'gate {name}: run folder is or passes through a symbolic link: {p} -> {os.path.realpath(p)}')


def distinct(items):
    # MODI 2026-12-09 (audit NF-008-ADHD01-GATE-DIR, same class as NF-006-HDROP-GATE-DIR; added after both pools): a name check cannot
    # tell an alias of a stored folder from a new run. The two gate folders and their two stored folders must exist, contain no
    # symbolic link (realpath = the path) and be four different folders on disk (device, inode).
    seen = {}
    for name, p in items:
        if not os.path.isdir(p):
            stop(f'gate: {name} run folder missing on disk: {p}')
        if os.path.realpath(p) != p:
            stop(f'gate: {name} run folder is or passes through a symbolic link: {p} -> {os.path.realpath(p)}')
        s = os.stat(p)
        if (s.st_dev, s.st_ino) in seen:
            stop(f'gate: {name} is the same folder on disk as {seen[(s.st_dev, s.st_ino)]}: {p}')
        seen[(s.st_dev, s.st_ino)] = name


def gate(res):
    got = rows(res, GATE)
    if len(got) != 2:
        stop(f'{GATE}: {len(got)} rows, want 2')
    g1, g2 = pick(got, is_g1, f'{GATE} G1'), pick(got, is_g2, f'{GATE} G2')
    if g1['sha'] != g2['sha']:
        stop(f'{GATE}: two code versions {g1["sha"]} / {g2["sha"]}')
    r1, r2 = pick(rows(res, H96), is_g1, f'{H96} stored G1 row'), pick(rows(res, G2REF), is_g2, f'{G2REF} stored G2 row')
    o = dict(G1=same(g1, r1, 'G1'), G2=same(g2, r2, 'G2'), sha=g1['sha'])
    if g1['dir'] == g2['dir']:
        stop(f'gate: G1 and G2 share one run folder: {g1["dir"]}')
    gate_dir(g1, f'{POP}_hwd{HWD}', f'_wdx_hwd{HWD}_vpe4', 'G1')
    gate_dir(g2, WO, '_wdx_vpe4', 'G2')
    distinct([('G1', g1['dir']), ('G2', g2['dir']), (f'stored {H96} G1', r1.get('dir', '')), (f'stored {G2REF} G2', r2.get('dir', ''))])
    return o


def git_show(path):
    return subprocess.check_output(['git', 'show', f'{BRANCH}:{path}'], cwd=HERE).decode()


def refs():
    j = json.loads(git_show(REFS))['models']
    out = {}
    for m in BASE:
        r = j[m]['rows']
        out[m] = {(ds, pl): tuple(float(x) for x in r[f'{ds} {pl}']) for ds in DSS for pl in PL4}
        if not all(len(v) == 2 and fin(*v) for v in out[m].values()):
            stop(f'{m}: reference values not finite')
    return out


def spikf_energy():
    out = {}
    for ds in DSS:
        for d in csv.DictReader(io.StringIO(git_show(SPIKF_E.format(ds)))):
            k = (d['ds'], d['pl'])
            if k in out:
                stop(f'SpikF energy: duplicate row {k}')
            out[k] = float(d['energy_uJ'])
    want = {(ds, pl) for ds in DSS for pl in PL4}
    if set(out) != want or not fin(*out.values()):
        stop(f'SpikF energy: {len(out)} / 16 cells or not finite')
    return out


def compare(A, B, K):
    """A = candidate, B = reference, both {(ds, seed): values}; pairs K"""
    need = math.ceil(2 * len(K) / 3)
    r = [A[k]['mse'] / B[k]['mse'] - 1 for k in K]
    R = 100 * st.mean(r)
    lo, hi = sum(x < 0 for x in r), sum(x > 0 for x in r)
    v = 'better' if R <= -1 and lo >= need else 'worse' if R >= 1 and hi >= need else 'no clear difference'
    a = [st.mean(A[k][x] for k in K) for x in ('mse', 'mae')]
    b = [st.mean(B[k][x] for k in K) for x in ('mse', 'mae')]
    m = [b[i] - a[i] for i in (0, 1)]
    e = st.mean(A[k]['syn_energy_uJ'] for k in K) / st.mean(B[k]['syn_energy_uJ'] for k in K)
    dss = [ds for ds in DSS if any(k[0] == ds for k in K)]
    per = {ds: 100 * st.mean(A[k]['mse'] / B[k]['mse'] - 1 for k in K if k[0] == ds) for ds in dss}
    return dict(n=len(K), need=need, R=R, lower=lo, higher=hi, verdict=v, A=a, B=b, margin=m, energy_x=e, per_ds_R=per,
                bar='pass' if m[0] >= 0.001 and m[1] >= 0.001 and e <= 1.5 else 'fail')


def gap_change(AL, BL, A0, B0, K):
    need = math.ceil(2 * len(K) / 3)
    g = [100 * ((AL[k]['mse'] / BL[k]['mse'] - 1) - (A0[k]['mse'] / B0[k]['mse'] - 1)) for k in K]
    m = st.mean(g)
    neg, pos = sum(x < 0 for x in g), sum(x > 0 for x in g)
    v = 'grows' if m <= -1 and neg >= need else 'shrinks' if m >= 1 and pos >= need else 'no change'
    return dict(n=len(K), g=m, negative=neg, positive=pos, verdict=v,
                per_ds={ds: st.mean(x for x, k in zip(g, K) if k[0] == ds) for ds in LDS})


def claim(A, G):
    sup = any(A[L]['verdict'] == 'better' and A[L]['bar'] == 'pass' and G[L]['verdict'] == 'grows' for L in ('336', '720'))
    opp = any(A[L]['verdict'] == 'worse' or G[L]['verdict'] == 'shrinks' for L in ('336', '720'))
    if sup and opp:
        return 'mixed'
    if sup:
        return 'supported'
    if opp:
        return 'opposite'
    if any(A[L]['verdict'] == 'better' or G[L]['verdict'] == 'grows' for L in ('336', '720')):
        return 'partial'
    return 'not supported'


def at720(M):
    return {(ds, s): M[(ds, '720', s)] for ds, _, s in M}


def build(res):
    g = gate(res)
    o96, sha96, d96 = load(res, H96, POP, '96', ('96',), DSS)
    o720, sha720, d720 = load(res, H720, POP, '96', ('720',), DSS)
    mid, shamid, dmid = load(res, MID, POP, '96', ('192', '336'), DSS)
    F, W, shas, alld = {'96': at720(o720)}, {}, {MID: shamid}, d96 | d720 | dmid
    if len(alld) != len(d96) + len(d720) + len(dmid):
        stop('main table: run folder shared between suites')
    for L, su in FULL.items():
        M, shas[su], dd = load(res, su, POP, L, ('720',), LDS)
        F[L] = at720(M)
        if dd & alld:
            stop(f'{su}: run folder shared with another suite')
        alld |= dd
    for L, su in WOS.items():
        M, shas[su], dd = load(res, su, WO, L, ('720',), DSS if L == '96' else LDS)
        W[L] = at720(M)
        if dd & alld:
            stop(f'{su}: run folder shared with another suite')
        alld |= dd
    if set(shas.values()) != {g['sha']}:
        stop(f'new suites: not all at the gate sha {g["sha"]}: {shas}')
    O = {**o96, **mid, **o720}
    ref, se = refs(), spikf_energy()
    o = dict(gate=g, suites=dict(h96=H96, mid=MID, h720=H720, full=FULL, wo=WOS), sha=dict(h96=sha96, h720=sha720, new=g['sha']),
             recipe=dict(hwd=HWD, drop=DROP, patch=8, stride=4), main={}, ablation={})
    cells = {}
    for ds in DSS:
        for pl in PL4:
            v = [O[(ds, pl, s)] for s in SEEDS]
            c = {x: st.mean(r[x] for r in v) for x in ('mse', 'mae', 'syn_energy_uJ', 'val_loss_best', 'best_epoch', 'epochs')}
            c.update(mse_sd=st.stdev(r['mse'] for r in v), mae_sd=st.stdev(r['mae'] for r in v), seeds_mse=[r['mse'] for r in v],
                     seeds_mae=[r['mae'] for r in v], spikf_energy=se[(ds, pl)])
            for i, x in enumerate(('mse', 'mae')):
                allv = [c[x]] + [ref[m][(ds, pl)][i] for m in BASE]
                c[f'rank_{x}'] = 1 + sum(y < c[x] for y in allv[1:])
                c[f'rank_snn_{x}'] = 1 + sum(ref[m][(ds, pl)][i] < c[x] for m in SNN)
            cells[f'{ds} {pl}'] = c
    mean16 = {x: st.mean(c[x] for c in cells.values()) for x in ('mse', 'mae', 'syn_energy_uJ')}
    avg = {ds: {x: st.mean(cells[f'{ds} {pl}'][x] for pl in PL4) for x in ('mse', 'mae')} for ds in DSS}
    rows_ = {}
    for m in BASE:
        r16 = [st.mean(ref[m][(ds, pl)][i] for ds in DSS for pl in PL4) for i in (0, 1)]
        mg = [r16[0] - mean16['mse'], r16[1] - mean16['mae']]
        rows_[m] = dict(mse=r16[0], mae=r16[1], margin=mg, line='pass' if mg[0] >= 0.001 and mg[1] >= 0.001 else 'fail',
                        lower_mse=sum(cells[f'{ds} {pl}']['mse'] < ref[m][(ds, pl)][0] for ds in DSS for pl in PL4),
                        lower_mae=sum(cells[f'{ds} {pl}']['mae'] < ref[m][(ds, pl)][1] for ds in DSS for pl in PL4),
                        avg={ds: [st.mean(ref[m][(ds, pl)][i] for pl in PL4) for i in (0, 1)] for ds in DSS},
                        cells={f'{ds} {pl}': list(ref[m][(ds, pl)]) for ds in DSS for pl in PL4})
    e_ok = all(c['syn_energy_uJ'] < c['spikf_energy'] for c in cells.values())
    o['main'] = dict(cells=cells, mean16=mean16, avg=avg, rows=rows_, energy_rule='pass' if e_ok else 'fail',
                     energy_x_spikf=mean16['syn_energy_uJ'] / st.mean(se.values()),
                     all_rows='pass' if e_ok and all(r['line'] == 'pass' for r in rows_.values()) else 'fail',
                     best_cells_mse=sum(c['rank_mse'] == 1 for c in cells.values()), best_cells_mae=sum(c['rank_mae'] == 1 for c in cells.values()),
                     best_snn_cells_mse=sum(c['rank_snn_mse'] == 1 for c in cells.values()),
                     best_snn_cells_mae=sum(c['rank_snn_mae'] == 1 for c in cells.values()))
    Bc = compare(F['96'], W['96'], K4)
    A = {L: compare(F[L], W[L], K2) for L in LS}
    G = {L: gap_change(F[L], W[L], F['96'], W['96'], K2) for L in ('336', '720')}
    own = {name: {L: compare(X[L], X['96'], K2) for L in ('336', '720')} for name, X in (('full', F), ('w/o', W))}
    tab = {}
    for name, X in (('full', F), ('w/o', W)):
        for L in LS:
            for ds in (DSS if L == '96' else LDS):
                v = [X[L][(ds, s)] for s in SEEDS]
                tab[f'{name} {L} {ds}'] = dict(mse=st.mean(r['mse'] for r in v), mae=st.mean(r['mae'] for r in v),
                                               seeds_mse=[r['mse'] for r in v], energy=st.mean(r['syn_energy_uJ'] for r in v),
                                               val=st.mean(r['val_loss_best'] for r in v), best_epoch=st.mean(r['best_epoch'] for r in v),
                                               epochs=st.mean(r['epochs'] for r in v))
    o['ablation'] = dict(B=Bc, A=A, G=G, claim=claim(A, G), own=own, cells=tab)
    for x in [g['G1'], g['G2'], mean16, Bc, *A.values(), *G.values(), *rows_.values()]:
        for v in x.values():
            if isinstance(v, float) and not math.isfinite(v):
                stop(f'non-finite summary value {x}')
    return o


def cmp_row(name, c):
    return (f'| {name} | {c["A"][0]:.5f} / {c["A"][1]:.5f} | {c["B"][0]:.5f} / {c["B"][1]:.5f} | {c["R"]:+.3f} % | {c["lower"]} / '
            f'{c["higher"]} (need {c["need"]}) | {c["verdict"]} | {c["margin"][0]:+.5f} / {c["margin"][1]:+.5f} | {c["energy_x"]:.3f} | '
            f'{c["bar"]} | ' + ', '.join(f'{ds} {r:+.2f}' for ds, r in c['per_ds_R'].items()) + ' |')


def markdown(o):
    m, ab, g = o['main'], o['ablation'], o['gate']
    L = [f'# Main recipe head wd 10 + head dropout 0.1: 16-cell ETT table and Neocortex ablation (generated by summarize_hd01.py; new '
         f'suites at sha {o["sha"]["new"]})', '',
         'pop LIF (나) rd_pop_lif_memd, patch 8 / stride 4, end-to-end, body weight decay 0.06, head weights at weight decay 10, dropout 0.1 '
         'on the head input in training. Test MSE / MAE; cell = mean over seeds 42 / 7 / 2026.', '',
         f'Gates: G1 (pop LIF (나) HWD 10 DROP 0.1 ETTh1 H96 seed 42) {g["G1"]["fields"]} fields identical to {H96} '
         f'(sha {g["G1"]["sha_stored"]} -> {g["G1"]["sha"]}); G2 (spkall_lif ETTh1 H96 seed 42, no HWD / DROP) {g["G2"]["fields"]} fields '
         f'identical to {G2REF} (sha {g["G2"]["sha_stored"]} -> {g["G2"]["sha"]}).', '',
         f'Sources: H96 {H96} (sha {o["sha"]["h96"]}), H192 / H336 {MID}, H720 {H720} (sha {o["sha"]["h720"]}).', '',
         '## 16-cell table (input 96): ours vs SNN 3 + DNN 5 (MSE / MAE)', '',
         '| cell | ours (mean ± std) | ' + ' | '.join(BASE) + ' | rank MSE / MAE (of 9) | energy ours / SpikF (µJ) |',
         '|---' * (len(BASE) + 4) + '|']
    for ds in DSS:
        for pl in PL4:
            c = m['cells'][f'{ds} {pl}']
            L.append(f'| {ds} {pl} | {c["mse"]:.4f} ± {c["mse_sd"]:.4f} / {c["mae"]:.4f} ± {c["mae_sd"]:.4f} | '
                     + ' | '.join(f'{m["rows"][b]["cells"][f"{ds} {pl}"][0]:.3f} / {m["rows"][b]["cells"][f"{ds} {pl}"][1]:.3f}' for b in BASE)
                     + f' | {c["rank_mse"]} / {c["rank_mae"]} | {c["syn_energy_uJ"]:.2f} / {c["spikf_energy"]:.1f} |')
        L.append(f'| **{ds} Avg** | {m["avg"][ds]["mse"]:.4f} / {m["avg"][ds]["mae"]:.4f} | '
                 + ' | '.join(f'{m["rows"][b]["avg"][ds][0]:.3f} / {m["rows"][b]["avg"][ds][1]:.3f}' for b in BASE) + ' | | |')
    L.append(f'| **16-cell mean** | {m["mean16"]["mse"]:.4f} / {m["mean16"]["mae"]:.4f} | '
             + ' | '.join(f'{m["rows"][b]["mse"]:.4f} / {m["rows"][b]["mae"]:.4f}' for b in BASE) + ' | | |')
    L += ['', f'Best of 9 rows: MSE {m["best_cells_mse"]} / 16 cells, MAE {m["best_cells_mae"]} / 16; best among ours + 3 SNN rows: MSE '
          f'{m["best_snn_cells_mse"]} / 16, MAE {m["best_snn_cells_mae"]} / 16.', '',
          '## 11-24 table rule (report): row - ours on the 16-cell means, line = both >= 0.001', '',
          '| row | 16-cell MSE / MAE | margin MSE / MAE (row - ours) | line | cells ours lower MSE / MAE |', '|---|---|---|---|---|']
    for b in BASE:
        r = m['rows'][b]
        L.append(f'| {b} | {r["mse"]:.4f} / {r["mae"]:.4f} | {r["margin"][0]:+.5f} / {r["margin"][1]:+.5f} | {r["line"]} | '
                 f'{r["lower_mse"]} / {r["lower_mae"]} |')
    L += ['', f'Energy rule (ours below SpikF syops energy in every cell): {m["energy_rule"]}; 16-cell mean energy ours '
          f'{m["mean16"]["syn_energy_uJ"]:.2f} µJ = {m["energy_x_spikf"]:.4f} x SpikF. All rows + energy: {m["all_rows"]}.', '',
          '## Neocortex ablation (H720; full = pop LIF (나), w/o = spkall_lif; both head wd 10 + dropout 0.1)', '',
          '| comparison | full MSE / MAE | w/o MSE / MAE | R | full lower / higher | verdict | margin MSE / MAE (w/o - full) | energy x | bar | '
          'R per dataset (%) |', '|---|---|---|---|---|---|---|---|---|---|',
          cmp_row('B input 96, 4 datasets (12 pairs)', ab['B'])]
    for Lx in LS:
        L.append(cmp_row(f'A({Lx}) ETTh1 / ETTm1 (6 pairs)', ab['A'][Lx]))
    L += ['', '| G(L) | mean g (%p) | negative / positive | verdict | per dataset |', '|---|---|---|---|---|']
    for Lx, c in ab['G'].items():
        L.append(f'| G({Lx}) | {c["g"]:+.3f} | {c["negative"]} / {c["positive"]} | {c["verdict"]} | '
                 + ', '.join(f'{ds} {v:+.2f}' for ds, v in c['per_ds'].items()) + ' |')
    L += ['', f'**Claim: {ab["claim"]}.**', '', '### Report only: each model at input L vs input 96 (ETTh1 / ETTm1, 6 pairs)', '',
          '| model input L | L MSE / MAE | 96 MSE / MAE | R | lower / higher | verdict | margin (96 - L) |', '|---|---|---|---|---|---|---|']
    for name, d in ab['own'].items():
        for Lx, c in d.items():
            L.append(f'| {name} {Lx} | {c["A"][0]:.5f} / {c["A"][1]:.5f} | {c["B"][0]:.5f} / {c["B"][1]:.5f} | {c["R"]:+.3f} % | '
                     f'{c["lower"]} / {c["higher"]} | {c["verdict"]} | {c["margin"][0]:+.5f} / {c["margin"][1]:+.5f} |')
    L += ['', '### Cells (H720; seeds 42, 7, 2026)', '', '| model input dataset | MSE | MAE | seed MSE | energy (µJ) | val L1 | best epoch / run |',
          '|---|---|---|---|---|---|---|']
    for k, c in ab['cells'].items():
        L.append(f'| {k} | {c["mse"]:.4f} | {c["mae"]:.4f} | ' + ', '.join(f'{x:.4f}' for x in c['seeds_mse'])
                 + f' | {c["energy"]:.2f} | {c["val"]:.4f} | {c["best_epoch"]:.1f} / {c["epochs"]:.1f} |')
    L += ['', '## Main-table cells: seeds and training length', '', '| cell | seed MSE (42, 7, 2026) | seed MAE | val L1 | best epoch / run |',
          '|---|---|---|---|---|']
    for k, c in m['cells'].items():
        L.append(f'| {k} | ' + ', '.join(f'{x:.4f}' for x in c['seeds_mse']) + ' | ' + ', '.join(f'{x:.4f}' for x in c['seeds_mae'])
                 + f' | {c["val_loss_best"]:.4f} | {c["best_epoch"]:.1f} / {c["epochs"]:.1f} |')
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', default=os.path.join(HERE, 'results'))
    ap.add_argument('--gate-only', action='store_true')
    a = ap.parse_args()
    if a.gate_only:
        g = gate(a.res)
        print(f'GATE PASS: G1 {g["G1"]["fields"]} fields (mse {g["G1"]["mse"]}), G2 {g["G2"]["fields"]} fields (mse {g["G2"]["mse"]}), '
              f'sha {g["sha"]}')
        return
    o = build(a.res)
    open(os.path.join(a.res, 'flif-v1-ett-hd01-summary.md'), 'w').write(markdown(o))
    json.dump(o, open(os.path.join(a.res, 'flif-v1-ett-hd01-decision.json'), 'w'), indent=1)
    print(markdown(o))


if __name__ == '__main__':
    main()
