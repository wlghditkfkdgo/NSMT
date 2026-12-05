"""MODI 2026-12-05 (Neocortex-removal ablation at long inputs, user decision 12-05 "(가) 진행해보자"). No training: stored runs + wd3 refits.
Full = pop LIF (나) rd_pop_lif_memd, w/o Neocortex = spkall_lif (the same model without the Neocortex; classification/head_refit_abl.py),
patch 8 / stride 4, input 96 / 336 / 720 (24 / 84 / 180 tokens), ETTh1 / ETTm1, seeds 42 / 7 / 2026, both with the wd3 head.
Sources: full  flif-v1-ett-lenp8-refit run_L{L}_*  (input 96 from flif-v1-ett-nswap, 336 / 720 from flif-v1-ett-lenp8-336 / -720)
         w/o   flif-v1-ett-abllen-refit run_sf_L{L}_* and, for input 96 H720, flif-v1-ett-ablneo-refit run_sf_p8_s4_*
Main (user scope "720 예측 길이만"): H720, 6 pairs (2 datasets x 3 seeds) per input length.
  A(L) = full - w/o at input L: R = mean pair (MSE_full / MSE_w/o - 1); "better" R <= -1 % with >= 4 / 6 pairs lower (the 2 / 3 share of
         the usual 8 / 12), "worse" the mirror, else "no clear difference"; bar: 2-dataset mean MSE and MAE both >= 0.001 lower, energy
         <= 1.5x.
  G(L) = Neocortex-effect change, per pair g = r(L) - r(96) in %p, L = 336 / 720; "grows" mean <= -1 with >= 4 / 6 negative,
         "shrinks" the mirror, else "no change".
  claim: supported   = for L = 336 or 720: A(L) better and bar pass and G(L) grows ("the Neocortex contributes at long inputs");
         opposite    = for L = 336 or 720: A(L) worse or G(L) shrinks (and nothing supported); mixed = both;
         partial     = otherwise some A(L) better or G(L) grows; not supported = none.
Report only: the same over H96 + H720 (12 pairs, 8 / 12) and H96 alone; trained heads; full wd3 - w/o trained head; each model's
input L - input 96; per dataset / per seed tables. Missing / duplicate / non-finite values, mismatched runs or beta != 3 stop.
usage (forecasting folder): python summarize_abllen.py [results dir]  -> results/flif-v1-ett-abllen-summary.md / -decision.json
"""
import json
import math
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DSS, SEEDS, LS, PLS = ('ETTh1', 'ETTm1'), (42, 7, 2026), (96, 336, 720), (96, 720)
TOK = {96: 24, 336: 84, 720: 180}
SUF = {'full': '_xaT4_nope_xaquery_ng1_nresms_nalif_psi0.5_nromemd_wdx_vpe4', 'wo': '_ssaT4_nope_nalif_wdx_vpe4'}


def stop(msg):
    raise SystemExit(f'STOP: {msg}')


def fin(*v):
    return all(isinstance(x, (int, float)) and math.isfinite(x) for x in v)


def src(res, model, L, ds, pl, s):
    if model == 'full':
        return os.path.join(res, 'flif-v1-ett-lenp8-refit', f'run_L{L}_{ds}_{pl}_{s}.json')
    if L == 96 and pl == 720:
        return os.path.join(res, 'flif-v1-ett-ablneo-refit', f'run_sf_p8_s4_{ds}_720_{s}.json')
    return os.path.join(res, 'flif-v1-ett-abllen-refit', f'run_sf_L{L}_{ds}_{pl}_{s}.json')


def load(res):
    """{(model, L): {(ds, pl, seed): dict(head, wd3, e, epoch, sha)}}"""
    D, dirs = {}, set()
    for model in ('full', 'wo'):
        for L in LS:
            M = {}
            for ds in DSS:
                for pl in PLS:
                    for s in SEEDS:
                        fn = src(res, model, L, ds, pl, s)
                        if not os.path.exists(fn):
                            stop(f'missing {fn}')
                        r = json.load(open(fn))
                        if r['ds'] != ds or int(r['pl']) != pl or int(r['seed']) != s or int(r.get('seq_len', -1)) != L:
                            stop(f'{fn}: {r["ds"]} {r["pl"]} {r["seed"]} seq_len {r.get("seq_len")}')
                        d = r['dir']
                        if d in dirs:
                            stop(f'{fn}: run used twice {d}')
                        dirs.add(d)
                        if '+patch_size+8+' not in d or not d.endswith(SUF[model]) or f'/p{pl}/' not in d or f'/{ds}/' not in d:
                            stop(f'{fn}: run folder {d}')
                        emb = 32 if ds == 'ETTh1' else 64
                        if r['feat_dim'] != TOK[L] * emb:
                            stop(f'{fn}: feat_dim {r["feat_dim"]} != {TOK[L]} x {emb}')
                        head, w = tuple(r['head']['test']), r['wd3']
                        if abs(head[0] - r['logged'][0]) > 2e-6 or abs(head[1] - r['logged'][1]) > 2e-6:
                            stop(f'{fn}: trained head {head} vs logged {r["logged"]}')
                        if w['beta'] != 3.0:
                            stop(f'{fn}: beta {w["beta"]}')
                        v = (head[0], head[1], w['test'][0], w['test'][1], r.get('syn_energy_uJ'))
                        if not fin(*v):
                            stop(f'{fn}: values {v}')
                        M[(ds, pl, s)] = dict(head=v[:2], wd3=v[2:4], e=float(v[4]), epoch=w['epoch'], sha=r.get('sha'))
            D[(model, L)] = M
    return D


def keys(pls):
    return [(ds, pl, s) for ds in DSS for pl in pls for s in SEEDS]


def compare(A, B, K):
    need = math.ceil(2 * len(K) / 3)
    rs = [A[k][0] / B[k][0] - 1 for k in K]
    R = 100 * st.mean(rs)
    lo, hi = sum(x < 0 for x in rs), sum(x > 0 for x in rs)
    v = 'better' if R <= -1 and lo >= need else 'worse' if R >= 1 and hi >= need else 'no clear difference'
    a = [st.mean(A[k][i] for k in K) for i in (0, 1)]
    b = [st.mean(B[k][i] for k in K) for i in (0, 1)]
    ma = [b[i] - a[i] for i in (0, 1)]
    ex = st.mean(A[k][2] for k in K) / st.mean(B[k][2] for k in K)
    per = {ds: 100 * st.mean(A[k][0] / B[k][0] - 1 for k in K if k[0] == ds) for ds in DSS}
    return dict(n=len(K), need=need, R=R, lower=lo, higher=hi, verdict=v, A=a, B=b, margin=ma, energy_x=ex, per_ds_R=per,
                bar='pass' if ma[0] >= 0.001 and ma[1] >= 0.001 and ex <= 1.5 else 'below')


def gap_change(AL, BL, A0, B0, K):
    need = math.ceil(2 * len(K) / 3)
    g = [100 * ((AL[k][0] / BL[k][0] - 1) - (A0[k][0] / B0[k][0] - 1)) for k in K]
    m = st.mean(g)
    neg, pos = sum(x < 0 for x in g), sum(x > 0 for x in g)
    v = 'grows' if m <= -1 and neg >= need else 'shrinks' if m >= 1 and pos >= need else 'no change'
    per = {ds: st.mean(x for x, k in zip(g, K) if k[0] == ds) for ds in DSS}
    return dict(n=len(K), g=m, negative=neg, positive=pos, verdict=v, per_ds=per)


def claim(A, G):
    sup = any(A[L]['verdict'] == 'better' and A[L]['bar'] == 'pass' and G[L]['verdict'] == 'grows' for L in (336, 720))
    opp = any(A[L]['verdict'] == 'worse' or G[L]['verdict'] == 'shrinks' for L in (336, 720))
    if sup and opp:
        return 'mixed'
    if sup:
        return 'supported'
    if opp:
        return 'opposite'
    if any(A[L]['verdict'] == 'better' or G[L]['verdict'] == 'grows' for L in (336, 720)):
        return 'partial'
    return 'not supported'


def view(D, model, L, head):
    return {k: D[(model, L)][k][head] + (D[(model, L)][k]['e'],) for k in D[(model, L)]}


def block(F, W, K):
    A = {L: compare(F[L], W[L], K) for L in LS}
    G = {L: gap_change(F[L], W[L], F[96], W[96], K) for L in (336, 720)}
    return A, G


def build(res):
    D = load(res)
    F = {L: view(D, 'full', L, 'wd3') for L in LS}
    Ft = {L: view(D, 'full', L, 'head') for L in LS}
    W = {L: view(D, 'wo', L, 'wd3') for L in LS}
    Wt = {L: view(D, 'wo', L, 'head') for L in LS}
    K720, K96, K12 = keys((720,)), keys((96,)), keys(PLS)
    A, G = block(F, W, K720)
    o = dict(A={str(L): A[L] for L in LS}, G={str(L): G[L] for L in G}, claim=claim(A, G))
    rep = {}
    for name, (f, w, K) in {'both wd3, H96 + H720 (12 pairs)': (F, W, K12), 'both wd3, H96 (6 pairs)': (F, W, K96),
                            'trained heads, H720': (Ft, Wt, K720), 'trained heads, H96 + H720': (Ft, Wt, K12),
                            'full wd3 - w/o trained head, H720': (F, Wt, K720)}.items():
        a, g = block(f, w, K)
        rep[name] = dict(A={str(L): a[L] for L in LS}, G={str(L): g[L] for L in g}, claim=claim(a, g))
    rep['input L - input 96, H720'] = {f'{m} L{L}': compare(M[L], M[96], K720) for m, M in (('full wd3', F), ('w/o wd3', W)) for L in (336, 720)}
    o['report'] = rep
    o['cells'] = {f'{n} | L{L}': {f'{ds} H{pl}': [st.mean(M[L][(ds, pl, s)][i] for s in SEEDS) for i in (0, 1, 2)] for ds in DSS for pl in PLS}
                  for n, M in (('full wd3', F), ('w/o Neocortex wd3', W), ('full trained head', Ft), ('w/o Neocortex trained head', Wt)) for L in LS}
    o['seeds'] = {f'{n} | L{L}': {ds: [M[L][(ds, 720, s)][0] for s in SEEDS] for ds in DSS}
                  for n, M in (('full wd3', F), ('w/o Neocortex wd3', W)) for L in LS}
    o['refit_shas'] = sorted({str(D[('wo', L)][k]['sha']) for L in LS for k in D[('wo', L)]})
    o['wd3_epochs_H720'] = {f'{m} L{L}': [D[(m, L)][k]['epoch'] for k in K720] for m in ('full', 'wo') for L in LS}
    return o


HDR = ['| comparison | full MSE / MAE | w/o MSE / MAE | R | full lower / higher | verdict | margin MSE / MAE (+ = full better) | energy | bar | R ETTh1 / ETTm1 (%) |',
       '|---|---|---|---|---|---|---|---|---|---|']


def row(name, c):
    return (f"| {name} | {c['A'][0]:.5f} / {c['A'][1]:.5f} | {c['B'][0]:.5f} / {c['B'][1]:.5f} | {c['R']:+.3f} % | {c['lower']} / {c['higher']} | "
            f"{c['verdict']} | {c['margin'][0]:+.5f} / {c['margin'][1]:+.5f} | {c['energy_x']:.2f}x | {c['bar']} | "
            f"{c['per_ds_R']['ETTh1']:+.2f} / {c['per_ds_R']['ETTm1']:+.2f} |")


def grow(name, g):
    return f"| {name} | {g['g']:+.3f} | {g['negative']} / {g['positive']} | {g['verdict']} | {g['per_ds']['ETTh1']:+.2f} / {g['per_ds']['ETTm1']:+.2f} |"


GHDR = ['| Neocortex effect, input L - input 96 | mean g (%p) | negative / positive | verdict | g ETTh1 / ETTm1 |', '|---|---|---|---|---|']


def markdown(o):
    L = ['# Neocortex-removal ablation at long inputs (patch 8 / stride 4, ETTh1 / ETTm1, seeds 42 / 7 / 2026, both with the wd3 head)', '',
         'Full = pop LIF (나); w/o Neocortex = spkall_lif (same model without the Neocortex). Main = H720 (6 pairs per input length); '
         f"input 96 / 336 / 720 = 24 / 84 / 180 tokens. Refit code shas (w/o): {o['refit_shas']}", '',
         f"**claim (main, H720): {o['claim']}**", '', '## main: H720', '', *HDR]
    L += [row(f'input {x}', o['A'][str(x)]) for x in LS]
    L += ['', *GHDR, *[grow(f'input {x}', o['G'][str(x)]) for x in (336, 720)], '', '## report only']
    for name, b in o['report'].items():
        if name.startswith('input L'):
            continue
        L += ['', f"### {name} (claim by the same rule: {b['claim']})", '', *HDR, *[row(f'input {x}', b['A'][str(x)]) for x in LS], '',
              *GHDR, *[grow(f'input {x}', b['G'][str(x)]) for x in (336, 720)]]
    L += ['', '### each model, input L - input 96 (H720)', '', *HDR]
    L += [row(k, c).replace(' / w/o', '') for k, c in o['report']['input L - input 96, H720'].items()]
    L += ['', '## per cell (mean of 3 seeds), MSE / MAE; energy uJ (mean of the 4 cells)', '',
          '| model | input | ETTh1 H96 | ETTh1 H720 | ETTm1 H96 | ETTm1 H720 | energy |', '|---|---|---|---|---|---|---|']
    for k, c in o['cells'].items():
        m, x = k.split(' | ')
        L.append(f'| {m} | {x[1:]} | ' + ' | '.join(f'{c[f"{ds} H{pl}"][0]:.4f} / {c[f"{ds} H{pl}"][1]:.4f}' for ds in DSS for pl in PLS)
                 + f' | {st.mean(v[2] for v in c.values()):.2f} |')
    L += ['', '## per seed MSE, H720 (seeds 42, 7, 2026)', '', '| model | input | ETTh1 | ETTm1 |', '|---|---|---|---|']
    for k, c in o['seeds'].items():
        m, x = k.split(' | ')
        L.append(f'| {m} | {x[1:]} | ' + ' | '.join(', '.join(f'{v:.4f}' for v in c[ds]) for ds in DSS) + ' |')
    L += ['', 'wd3 refit epochs, H720 (ETTh1 x3, ETTm1 x3): ' + '; '.join(f'{k} {v}' for k, v in o['wd3_epochs_H720'].items())]
    return '\n'.join(L) + '\n'


def main():
    res = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'results')
    o = build(res)
    md = markdown(o)
    open(os.path.join(res, 'flif-v1-ett-abllen-summary.md'), 'w').write(md)
    json.dump(o, open(os.path.join(res, 'flif-v1-ett-abllen-decision.json'), 'w'), indent=1)
    print(md)


if __name__ == '__main__':
    main()
