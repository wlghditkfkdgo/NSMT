"""MODI 2026-12-09 (user request 12-09 "4. ETTh2/m2 입력 336 ablation을 진행해보자."; pre-registered in docs/MODI_PROJECT_LOG.md): the
Neocortex-removal ablation of 12-08 (summarize_hd01.py) at input 336, extended from ETTh1 / ETTm1 to ETTh2 / ETTm2. H720; both models
trained end-to-end with the main recipe (body weight decay 0.06, head weights wd 10, head dropout 0.1), patch 8 / stride 4, seeds 42 / 7 /
2026. full = pop LIF (나) rd_pop_lif_memd, w/o Neocortex = spkall_lif (Spikformer(DE) without position bias).
  gate     suite flif-v1-ett-abl336b-repro, exactly 2 rows, string-identical to the stored rows in every field except time_s / sha / dir:
           G1 rd_pop_lif_memd SEQ 336 ETTh1 H720 seed 42 vs flif-v1-ett-hd01-full336; G2 spkall_lif SEQ 336 ETTh1 H720 seed 42 vs
           flif-v1-ett-hd01-wo336 (both with the recipe). Gate folders: absolute normalised, in the gate suite, model-tagged, present, no
           symbolic link, and G1, G2 and the two stored folders four different folders on disk. Otherwise STOP (nothing judged).
  new      flif-v1-ett-abl336b-full (rd_pop_lif_memd SEQ 336) and flif-v1-ett-abl336b-wo (spkall_lif SEQ 336), H720 x ETTh2 / ETTm2 x 3
           seeds; loaded with summarize_hd01.load (recipe fields, one sha, the full grid, folders in the suite with the _hwd10 tag) and
           both at the gate sha. Input 96 rows: full = flif-v1-ett-hdrop0.1 (stored), w/o = flif-v1-ett-hd01-wo96 (stored); input 336
           ETTh1 / ETTm1 rows: flif-v1-ett-hd01-full336 / -wo336 (stored). Every run folder used is a different folder on disk.
  verdicts (R = mean pair (MSE_full / MSE_w/o - 1); "better" R <= -1 % with >= ceil(2n / 3) of n pairs lower, "worse" the mirror, else
           "no clear difference"; bar: mean MSE and MAE both >= 0.001 lower, energy <= 1.5x; g = r(336) - r(96) per pair in %p, "grows"
           mean <= -1 with >= ceil(2n / 3) negative, "shrinks" the mirror, else "no change"):
    E1 (pre-registered, the question): A(336) and G(336) on ETTh2 / ETTm2 (6 pairs, need 4). Claim on ETTh2 / ETTm2: supported = A
       better and bar pass and G grows; opposite = A worse or G shrinks; partial = otherwise A better or G grows; else not supported.
    E2 (pre-registered): the same on all 4 datasets (12 pairs, need 8; ETTh1 / ETTm1 pairs = the stored 12-08 runs).
    Report only: per dataset R, A(96) on ETTh2 / ETTm2 (stored), each model's input 336 vs input 96 on ETTh2 / ETTm2, cells and seeds.
usage (forecasting folder, snn_recall python): python summarize_abl336b.py [--res results] [--gate-only]
  -> <res>/flif-v1-ett-abl336b-summary.md, <res>/flif-v1-ett-abl336b-decision.json
"""
import argparse
import json
import math
import os
import statistics as st

import summarize_hd01 as S
from summarize_hwd import rows, stop

HERE = os.path.dirname(os.path.abspath(__file__))
GATE = 'flif-v1-ett-abl336b-repro'
NF, NW = 'flif-v1-ett-abl336b-full', 'flif-v1-ett-abl336b-wo'
POP, WO, HWD = S.POP, S.WO, S.HWD
DSS, SEEDS = S.DSS, S.SEEDS
D2, D1 = ('ETTh2', 'ETTm2'), ('ETTh1', 'ETTm1')
K2 = [(ds, s) for ds in D2 for s in SEEDS]
K4 = [(ds, s) for ds in DSS for s in SEEDS]


def is_g(cond):
    return lambda d: S.recipe(d, cond, '336') and d.get('ds') == 'ETTh1' and d.get('pl') == '720' and d.get('seed') == '42'


def same(g, r, name):
    diff = sorted(k for k in set(g) | set(r) if k not in ('time_s', 'sha', 'dir') and g.get(k) != r.get(k))
    if diff:
        stop(f'gate {name}: differs from the stored run in {diff}: ' + '; '.join(f'{k} {r.get(k)} -> {g.get(k)}' for k in diff[:8]))
    if f'/{GATE}/ETTh1/p720/' not in g['dir']:
        stop(f'gate {name}: run folder outside {GATE}: {g["dir"]}')
    return dict(fields=len(set(g) - {'time_s', 'sha', 'dir'}), mse=g['mse'], mae=g['mae'], sha_stored=r['sha'], sha=g['sha'], dir=g['dir'])


def gate(res):
    got = rows(res, GATE)
    if len(got) != 2:
        stop(f'{GATE}: {len(got)} rows, want 2')
    g1, g2 = S.pick(got, is_g(POP), f'{GATE} G1'), S.pick(got, is_g(WO), f'{GATE} G2')
    if g1['sha'] != g2['sha']:
        stop(f'{GATE}: two code versions {g1["sha"]} / {g2["sha"]}')
    r1 = S.pick(rows(res, S.FULL['336']), is_g(POP), f'{S.FULL["336"]} stored G1 row')
    r2 = S.pick(rows(res, S.WOS['336']), is_g(WO), f'{S.WOS["336"]} stored G2 row')
    o = dict(G1=same(g1, r1, 'G1'), G2=same(g2, r2, 'G2'), sha=g1['sha'])
    S.gate_dir(g1, f'{POP}_hwd{HWD}', f'_wdx_hwd{HWD}_vpe4', 'G1')
    S.gate_dir(g2, f'{WO}_hwd{HWD}', f'_wdx_hwd{HWD}_vpe4', 'G2')
    S.distinct([('G1', g1['dir']), ('G2', g2['dir']), (f'stored {S.FULL["336"]} G1', r1.get('dir', '')),
                (f'stored {S.WOS["336"]} G2', r2.get('dir', ''))])
    return o


def gap(AL, BL, A0, B0, K):
    need = math.ceil(2 * len(K) / 3)
    g = [100 * ((AL[k]['mse'] / BL[k]['mse'] - 1) - (A0[k]['mse'] / B0[k]['mse'] - 1)) for k in K]
    m = st.mean(g)
    neg, pos = sum(x < 0 for x in g), sum(x > 0 for x in g)
    v = 'grows' if m <= -1 and neg >= need else 'shrinks' if m >= 1 and pos >= need else 'no change'
    dss = [ds for ds in DSS if any(k[0] == ds for k in K)]
    return dict(n=len(K), need=need, g=m, negative=neg, positive=pos, verdict=v,
                per_ds={ds: st.mean(x for x, k in zip(g, K) if k[0] == ds) for ds in dss})


def claim(A, G):
    if A['verdict'] == 'better' and A['bar'] == 'pass' and G['verdict'] == 'grows':
        return 'supported'
    if A['verdict'] == 'worse' or G['verdict'] == 'shrinks':
        return 'opposite'
    if A['verdict'] == 'better' or G['verdict'] == 'grows':
        return 'partial'
    return 'not supported'


def distinct(items, what):
    # every run folder used (gate, new, stored): present, no symbolic link, pairwise different folders on disk (device, inode)
    seen = {}
    for name, p in items:
        if not os.path.isdir(p):
            stop(f'{what}: {name} run folder missing on disk: {p}')
        if os.path.realpath(p) != p:
            stop(f'{what}: {name} run folder is or passes through a symbolic link: {p} -> {os.path.realpath(p)}')
        s = os.stat(p)
        if (s.st_dev, s.st_ino) in seen:
            stop(f'{what}: {name} is the same folder on disk as {seen[(s.st_dev, s.st_ino)]}: {p}')
        seen[(s.st_dev, s.st_ino)] = name


def build(res):
    g = gate(res)
    nf, sha_f, _ = S.load(res, NF, POP, '336', ('720',), D2)
    nw, sha_w, _ = S.load(res, NW, WO, '336', ('720',), D2)
    if not (sha_f == sha_w == g['sha']):
        stop(f'new suites not at the gate sha {g["sha"]}: {NF} {sha_f}, {NW} {sha_w}')
    f96, _, _ = S.load(res, S.H720, POP, '96', ('720',), DSS)
    w96, _, _ = S.load(res, S.WOS['96'], WO, '96', ('720',), DSS)
    f336o, _, _ = S.load(res, S.FULL['336'], POP, '336', ('720',), D1)
    w336o, _, _ = S.load(res, S.WOS['336'], WO, '336', ('720',), D1)
    F96, W96 = S.at720(f96), S.at720(w96)
    F336, W336 = {**S.at720(f336o), **S.at720(nf)}, {**S.at720(w336o), **S.at720(nw)}
    items = [(f'{n} {k}', M[k]['dir']) for n, M in (('full 96', F96), ('w/o 96', W96), ('full 336', F336), ('w/o 336', W336)) for k in K4]
    items += [(f'gate {x}', g[x]['dir']) for x in ('G1', 'G2')]
    distinct(items, 'run folders')
    E1 = dict(A=S.compare(F336, W336, K2), G=gap(F336, W336, F96, W96, K2))
    E1['claim'] = claim(E1['A'], E1['G'])
    E2 = dict(A=S.compare(F336, W336, K4), G=gap(F336, W336, F96, W96, K4))
    E2['claim'] = claim(E2['A'], E2['G'])
    rep = dict(A96_2=S.compare(F96, W96, K2), full_336_vs_96=S.compare(F336, F96, K2), wo_336_vs_96=S.compare(W336, W96, K2))
    cells = {}
    for name, X in (('full 96', F96), ('w/o 96', W96), ('full 336', F336), ('w/o 336', W336)):
        for ds in DSS:
            v = [X[(ds, s)] for s in SEEDS]
            cells[f'{name} {ds}'] = dict(mse=st.mean(r['mse'] for r in v), mae=st.mean(r['mae'] for r in v), seeds_mse=[r['mse'] for r in v],
                                         energy=st.mean(r['syn_energy_uJ'] for r in v), val=st.mean(r['val_loss_best'] for r in v),
                                         best_epoch=st.mean(r['best_epoch'] for r in v), epochs=st.mean(r['epochs'] for r in v),
                                         new=(name.endswith('336') and ds in D2))
    for x in [E1['A'], E1['G'], E2['A'], E2['G'], *rep.values(), g['G1'], g['G2']]:
        for v in x.values():
            if isinstance(v, float) and not math.isfinite(v):
                stop(f'non-finite summary value {x}')
    return dict(gate=g, sha=g['sha'], suites=dict(full=NF, wo=NW, full96=S.H720, wo96=S.WOS['96'], full336_h1m1=S.FULL['336'],
                                                   wo336_h1m1=S.WOS['336']), E1=E1, E2=E2, report=rep, cells=cells)


def row(name, c):
    return S.cmp_row(name, c)


def markdown(o):
    g = o['gate']
    L = [f'# Neocortex ablation at input 336 on ETTh2 / ETTm2 (H720; generated by summarize_abl336b.py; new suites at sha {o["sha"]})', '',
         'full = pop LIF (나) rd_pop_lif_memd, w/o = spkall_lif; both end-to-end with head wd 10 + head dropout 0.1, patch 8 / stride 4. '
         'Test MSE / MAE; cell = mean over seeds 42 / 7 / 2026.', '',
         f'Gates: G1 (full SEQ 336 ETTh1 H720 seed 42) {g["G1"]["fields"]} fields identical to {S.FULL["336"]} (sha {g["G1"]["sha_stored"]} -> '
         f'{g["G1"]["sha"]}); G2 (w/o SEQ 336 ETTh1 H720 seed 42) {g["G2"]["fields"]} fields identical to {S.WOS["336"]} (sha '
         f'{g["G2"]["sha_stored"]} -> {g["G2"]["sha"]}).', '',
         '## Verdicts', '',
         '| comparison | full MSE / MAE | w/o MSE / MAE | R | full lower / higher | verdict | margin MSE / MAE (w/o - full) | energy x | bar | '
         'R per dataset (%) |', '|---|---|---|---|---|---|---|---|---|---|',
         row('E1 A(336) ETTh2 / ETTm2 (6 pairs)', o['E1']['A']), row('E2 A(336) 4 datasets (12 pairs)', o['E2']['A']),
         row('report: A(96) ETTh2 / ETTm2 (6 pairs, stored)', o['report']['A96_2']), '',
         '| G(336) | mean g (%p) | negative / positive | verdict | per dataset |', '|---|---|---|---|---|']
    for name, E in (('E1 ETTh2 / ETTm2', o['E1']), ('E2 4 datasets', o['E2'])):
        c = E['G']
        L.append(f'| {name} | {c["g"]:+.3f} | {c["negative"]} / {c["positive"]} (need {c["need"]}) | {c["verdict"]} | '
                 + ', '.join(f'{ds} {v:+.2f}' for ds, v in c['per_ds'].items()) + ' |')
    L += ['', f'**Claim on ETTh2 / ETTm2 (E1): {o["E1"]["claim"]}. Claim on 4 datasets (E2): {o["E2"]["claim"]}.**', '',
          '### Report only: each model at input 336 vs input 96 (ETTh2 / ETTm2, 6 pairs)', '',
          '| model | 336 MSE / MAE | 96 MSE / MAE | R | lower / higher | verdict | margin (96 - 336) |', '|---|---|---|---|---|---|---|']
    for name, k in (('full', 'full_336_vs_96'), ('w/o', 'wo_336_vs_96')):
        c = o['report'][k]
        L.append(f'| {name} | {c["A"][0]:.5f} / {c["A"][1]:.5f} | {c["B"][0]:.5f} / {c["B"][1]:.5f} | {c["R"]:+.3f} % | {c["lower"]} / '
                 f'{c["higher"]} | {c["verdict"]} | {c["margin"][0]:+.5f} / {c["margin"][1]:+.5f} |')
    L += ['', '### Cells (H720; seeds 42, 7, 2026; * = new runs)', '', '| model input dataset | MSE | MAE | seed MSE | energy (µJ) | val L1 | '
          'best epoch / run |', '|---|---|---|---|---|---|---|']
    for k, c in o['cells'].items():
        L.append(f'| {k}{" *" if c["new"] else ""} | {c["mse"]:.4f} | {c["mae"]:.4f} | ' + ', '.join(f'{x:.4f}' for x in c['seeds_mse'])
                 + f' | {c["energy"]:.2f} | {c["val"]:.4f} | {c["best_epoch"]:.1f} / {c["epochs"]:.1f} |')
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
    open(os.path.join(a.res, 'flif-v1-ett-abl336b-summary.md'), 'w').write(markdown(o))
    json.dump(o, open(os.path.join(a.res, 'flif-v1-ett-abl336b-decision.json'), 'w'), indent=1)
    print(markdown(o))


if __name__ == '__main__':
    main()
