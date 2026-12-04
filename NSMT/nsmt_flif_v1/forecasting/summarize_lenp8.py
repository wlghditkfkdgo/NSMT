"""MODI 2026-12-04 (pre-registered in docs/MODI_PROJECT_LOG.md; user decisions 12-04 "결정 1 (나)", "결정 2 (나) ETTh1/m1 으로 진행"):
summary and decisions of the input-length test at the NSMT patch setting (patch 8 / stride 4, 24 / 84 / 180 tokens at input 96 / 336 / 720).
A = pop LIF (나) (rd_pop_lif_memd) with the body-frozen head refit at weight decay 3 (wd3, head_refit_len.py), B = Spikformer(DE)
(spkall_lif) with its trained head (decision 1 (나): the refit only for our model). ETTh1 / ETTm1 x H96 / H720 x seeds 42 / 7 / 2026.
Inputs: input 96 = flif-v1-ett-nswap (no patch field), input 336 / 720 = flif-v1-ett-lenp8-336 / -720, refits flif-v1-ett-lenp8-refit.
Rule (ETT, as before): r = MSE_A / MSE_B - 1 per pair (12 pairs); "better" mean <= -1 % with >= 8 / 12 lower, "worse" mirrored, else
"no clear difference". Gap change g = r(L) - r(96) in %p per pair: "grows" (A gains more) mean <= -1 with >= 8 / 12 negative, "shrinks"
mirrored, else "no change". Adoption bar: 4-cell mean margins (B - A) of MSE and MAE >= 0.001 and energy A / B <= 1.5.
  G1 (main)  A(L) - A(96), L = 336, 720        does our model get better with more tokens (longer input)?
  G2 (main)  gap change of A - B at L vs 96   does it gain more than Spikformer(DE)?
  G3         A(L) - B(L), L = 96, 336, 720    verdict + adoption bar
  G4         B(L) - B(96)                     does Spikformer(DE) get better with longer input?
  overall    "opposite" if any G2 shrinks; else "supported" if G1 better and G2 grows at the same L; else "longer input helps, not
             specific to our model" if any G1 better; else "not supported"
Report only: the same with the trained pop head, A(720) - A(336), per-cell table, energy, tokens, SpikF paper values (input 96 cells).
Stops (fail-closed) on SKIP lines, missing / duplicate / non-finite rows, more than one code sha per new suite or in the refits, wrong
seq_len, or a refit whose trained-head test differs from its RESULT row by more than 2e-6.
usage (forecasting folder): python summarize_lenp8.py [--res <results dir>] [--out <prefix>]
"""
import argparse
import glob
import json
import math
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LENGTHS = (96, 336, 720)
SUITES = {96: 'flif-v1-ett-nswap', 336: 'flif-v1-ett-lenp8-336', 720: 'flif-v1-ett-lenp8-720'}
REFIT = 'flif-v1-ett-lenp8-refit'
CELLS = (('ETTh1', 96), ('ETTh1', 720), ('ETTm1', 96), ('ETTm1', 720))
SEEDS = (42, 7, 2026)
KEYS = [(ds, pl, s) for ds, pl in CELLS for s in SEEDS]
POP, SF = 'rd_pop_lif_memd', 'spkall_lif'
OVERRIDES = ('emb', 'tl', 'lr', 'wd', 'drop', 'bs', 'wu', 'auxs', 'head', 'hrank', 'pt', 'taulr', 'dhtau', 'dhlr', 'patch', 'stride')
SPIKF = {('ETTh1', 96): (0.379, 0.391), ('ETTh1', 720): (0.474, 0.459), ('ETTm1', 96): (0.317, 0.345), ('ETTm1', 720): (0.461, 0.430)}
EMB = {'ETTh1': 32, 'ETTm1': 64}


def stop(msg):
    raise SystemExit(f'STOP: {msg}')


def fin(*v):
    return all(isinstance(x, float) and math.isfinite(x) for x in v)


def read(res, L):
    """{cond: {(ds, pl, seed): row}} of the plain P8/S4 rows of the two models at input L; stops on SKIP / duplicates / bad values."""
    suite = SUITES[L]
    fn = os.path.join(res, suite, 'raw.txt')
    if not os.path.exists(fn):
        stop(f'{fn} missing')
    out = {POP: {}, SF: {}}
    shas = set()
    for ln in open(fn):
        if ln.startswith('SKIP'):
            stop(f'{suite} has a SKIP line')
        if not ln.startswith('RESULT'):
            continue
        d = dict(t.split('=', 1) for t in ln.split()[1:] if '=' in t)
        if d['cond'] not in out or any(k in d for k in OVERRIDES) or d['ds'] not in ('ETTh1', 'ETTm1'):
            if L != 96:
                stop(f'{suite}: unexpected row {d["cond"]} {d["ds"]} {d["pl"]} {d["seed"]} {sorted(k for k in OVERRIDES if k in d)}')
            continue
        if d.get('seq_len') != str(L) or d.get('pe') != '0':
            stop(f'{suite}: {d["cond"]} {d["ds"]} {d["pl"]} {d["seed"]}: seq_len {d.get("seq_len")} pe {d.get("pe")}')
        k = (d['ds'], int(d['pl']), int(d['seed']))
        if k in out[d['cond']]:
            stop(f'{suite}: duplicate {d["cond"]} {k}')
        try:
            v = (float(d['mse']), float(d['mae']), float(d['syn_energy_uJ']))
        except (KeyError, ValueError):
            stop(f'{suite}: {d["cond"]} {k}: missing value')
        if not fin(*v):
            stop(f'{suite}: {d["cond"]} {k}: non-finite {v}')
        d['_v'] = v
        out[d['cond']][k] = d
        shas.add(d['sha'])
    for c in out:
        miss = [k for k in KEYS if k not in out[c]]
        extra = [k for k in out[c] if k not in KEYS]
        if miss or extra:
            stop(f'{suite} {c}: missing {miss} extra {extra}')
    if L != 96 and len(shas) != 1:
        stop(f'{suite}: code shas {sorted(shas)}')
    return out, shas


def refits(res, rows):
    """{L: {key: (head mse, head mae, wd3 mse, wd3 mae, energy, wd3 epoch)}}; checks each against its RESULT row."""
    R, shas = {}, set()
    files = glob.glob(os.path.join(res, REFIT, 'run_L*_*.json'))
    for L in LENGTHS:
        R[L] = {}
        for ds, pl, s in KEYS:
            fn = os.path.join(res, REFIT, f'run_L{L}_{ds}_{pl}_{s}.json')
            if not os.path.exists(fn):
                stop(f'refit missing {fn}')
            r = json.load(open(fn))
            d = rows[L][POP][(ds, pl, s)]
            if r['seq_len'] != L or r['ds'] != ds or r['pl'] != pl or r['seed'] != s or r['dir'] != d['dir']:
                stop(f'refit {fn} does not match its run ({r["seq_len"]} {r["ds"]} {r["pl"]} {r["seed"]})')
            h, w = tuple(r['head']['test']), tuple(r['wd3']['test'])
            if abs(h[0] - d['_v'][0]) > 2e-6 or abs(h[1] - d['_v'][1]) > 2e-6:
                stop(f'refit {fn}: trained head {h} vs RESULT {d["_v"][:2]}')
            if r['wd3']['beta'] != 3.0 or not fin(*(float(x) for x in h + w)):
                stop(f'refit {fn}: beta {r["wd3"]["beta"]} values {h} {w}')
            R[L][(ds, pl, s)] = (h[0], h[1], w[0], w[1], d['_v'][2], r['wd3']['epoch'])
            shas.add(r['sha'])
    if len(files) != len(LENGTHS) * len(KEYS):
        stop(f'{len(files)} refit files, expected {len(LENGTHS) * len(KEYS)}')
    if len(shas) != 1:
        stop(f'refit code shas {sorted(shas)}')
    return R, shas


def compare(A, B):
    """A, B: {key: (mse, mae, energy)} -> verdict dict (rule in the docstring)."""
    rs = [A[k][0] / B[k][0] - 1 for k in KEYS]
    R = 100 * st.mean(rs)
    lo, hi = sum(x < 0 for x in rs), sum(x > 0 for x in rs)
    v = 'better' if R <= -1 and lo >= 8 else 'worse' if R >= 1 and hi >= 8 else 'no clear difference'
    ma = [st.mean(B[k][i] for k in KEYS) - st.mean(A[k][i] for k in KEYS) for i in (0, 1)]
    ex = st.mean(A[k][2] for k in KEYS) / st.mean(B[k][2] for k in KEYS)
    return dict(R=R, lower=lo, higher=hi, verdict=v, A=[st.mean(A[k][i] for k in KEYS) for i in (0, 1)],
                B=[st.mean(B[k][i] for k in KEYS) for i in (0, 1)], margin=ma, energy_x=ex,
                bar='pass' if ma[0] >= 0.001 and ma[1] >= 0.001 and ex <= 1.5 else 'below')


def gap_change(AL, BL, A0, B0):
    g = [100 * ((AL[k][0] / BL[k][0] - 1) - (A0[k][0] / B0[k][0] - 1)) for k in KEYS]
    m = st.mean(g)
    neg, pos = sum(x < 0 for x in g), sum(x > 0 for x in g)
    v = 'grows' if m <= -1 and neg >= 8 else 'shrinks' if m >= 1 and pos >= 8 else 'no change'
    return dict(g=m, negative=neg, positive=pos, verdict=v)


def overall(G1, G2):
    if any(G2[L]['verdict'] == 'shrinks' for L in G2):
        return 'opposite'
    if any(G1[L]['verdict'] == 'better' and G2[L]['verdict'] == 'grows' for L in G1):
        return 'supported'
    if any(G1[L]['verdict'] == 'better' for L in G1):
        return 'longer input helps, not specific to our model'
    return 'not supported'


def build(res):
    rows, shas = {}, {}
    for L in LENGTHS:
        rows[L], shas[L] = read(res, L)
    RF, rsha = refits(res, rows)
    A = {L: {k: (RF[L][k][2], RF[L][k][3], RF[L][k][4]) for k in KEYS} for L in LENGTHS}       # pop wd3
    At = {L: {k: (RF[L][k][0], RF[L][k][1], RF[L][k][4]) for k in KEYS} for L in LENGTHS}      # pop trained head
    B = {L: {k: rows[L][SF][k]['_v'] for k in KEYS} for L in LENGTHS}                          # Spikformer(DE) trained head
    D = dict(shas={str(L): sorted(shas[L]) for L in LENGTHS}, refit_sha=sorted(rsha))
    D['G1'] = {L: compare(A[L], A[96]) for L in (336, 720)}
    D['G2'] = {L: gap_change(A[L], B[L], A[96], B[96]) for L in (336, 720)}
    D['G3'] = {L: compare(A[L], B[L]) for L in LENGTHS}
    D['G4'] = {L: compare(B[L], B[96]) for L in (336, 720)}
    D['overall'] = overall(D['G1'], D['G2'])
    D['report'] = dict(G1_trained={L: compare(At[L], At[96]) for L in (336, 720)},
                       G2_trained={L: gap_change(At[L], B[L], At[96], B[96]) for L in (336, 720)},
                       G3_trained={L: compare(At[L], B[L]) for L in LENGTHS},
                       A720_vs_A336=compare(A[720], A[336]), B720_vs_B336=compare(B[720], B[336]),
                       wd3_vs_trained={L: compare(A[L], At[L]) for L in LENGTHS})
    cells = {}
    for name, M in (('pop LIF (나) wd3', A), ('pop LIF (나) trained head', At), ('Spikformer(DE) trained head', B)):
        for L in LENGTHS:
            cells[f'{name} | input {L}'] = {f'{ds} H{pl}': [st.mean(M[L][(ds, pl, s)][i] for s in SEEDS) for i in (0, 1)] for ds, pl in CELLS}
    D['cells'] = cells
    D['energy'] = {f'{n} | input {L}': st.mean(M[L][k][2] for k in KEYS) for n, M in (('pop', A), ('sf', B)) for L in LENGTHS}
    D['tokens'] = {str(L): sorted({int(json.load(open(os.path.join(res, REFIT, f'run_L{L}_{ds}_{pl}_{s}.json')))['feat_dim'] / EMB[ds])
                                   for ds, pl, s in KEYS}) for L in LENGTHS}
    D['wd3_epochs'] = {str(L): [RF[L][k][5] for k in KEYS] for L in LENGTHS}
    D['spikf_paper'] = {f'{ds} H{pl}': v for (ds, pl), v in SPIKF.items()}
    D['seed_values'] = {f'{n} | input {L}': {f'{ds} H{pl}': [M[L][(ds, pl, s)][0] for s in SEEDS] for ds, pl in CELLS}
                        for n, M in (('pop wd3', A), ('sf', B)) for L in LENGTHS}
    return D


def row(name, c):
    return (f"| {name} | {c['A'][0]:.5f} / {c['A'][1]:.5f} | {c['B'][0]:.5f} / {c['B'][1]:.5f} | {c['R']:+.3f} % | {c['lower']} / {c['higher']} | "
            f"{c['verdict']} | {c['margin'][0]:+.5f} / {c['margin'][1]:+.5f} | {c['energy_x']:.2f}x | {c['bar']} |")


def markdown(D):
    H = ['| A - B | A MSE / MAE | B MSE / MAE | R | A lower / higher | verdict | margin MSE / MAE (+ = A better) | energy A / B | bar |',
         '|---|---|---|---|---|---|---|---|---|']
    L = ['# Input-length test at patch 8 / stride 4 (ETTh1 / ETTm1, H96 / H720, seeds 42 / 7 / 2026)', '',
         'A = pop LIF (나) with the wd3 head refit, B = Spikformer(DE) with its trained head (user decision 1 (나)).',
         f"code shas: {D['shas']}, refit {D['refit_sha']}; tokens per input length: {D['tokens']}", '',
         f"**overall: {D['overall']}**", '', '## G1 (main): pop LIF (나) wd3, input L - input 96', '', *H]
    L += [row(f'A input {k} - A input 96', v) for k, v in D['G1'].items()]
    L += ['', '## G2 (main): gap change, (A - B at input L) - (A - B at input 96), %p per pair', '',
          '| input | mean g (%p) | negative / positive | verdict |', '|---|---|---|---|']
    L += [f"| {k} | {v['g']:+.3f} | {v['negative']} / {v['positive']} | {v['verdict']} |" for k, v in D['G2'].items()]
    L += ['', '## G3: A - B at each input length', '', *H] + [row(f'input {k}', v) for k, v in D['G3'].items()]
    L += ['', '## G4: Spikformer(DE), input L - input 96', '', *H] + [row(f'B input {k} - B input 96', v) for k, v in D['G4'].items()]
    rp = D['report']
    L += ['', '## report only', '', *H]
    L += [row(f'trained pop head: A input {k} - A input 96', v) for k, v in rp['G1_trained'].items()]
    L += [row(f'trained pop head: A - B at input {k}', v) for k, v in rp['G3_trained'].items()]
    L += [row('A input 720 - A input 336', rp['A720_vs_A336']), row('B input 720 - B input 336', rp['B720_vs_B336'])]
    L += [row(f'pop wd3 - pop trained head, input {k}', v) for k, v in rp['wd3_vs_trained'].items()]
    L += ['', '| trained pop head gap change | mean g (%p) | negative / positive | verdict |', '|---|---|---|---|']
    L += [f"| input {k} | {v['g']:+.3f} | {v['negative']} / {v['positive']} | {v['verdict']} |" for k, v in rp['G2_trained'].items()]
    L += ['', '## per cell (mean of 3 seeds, MSE / MAE)', '', '| model | input | ' + ' | '.join(f'{ds} H{pl}' for ds, pl in CELLS) + ' | 4-cell mean |',
          '|---|---|---|---|---|---|---|']
    for k, v in D['cells'].items():
        n, inp = k.split(' | ')
        vals = list(v.values())
        L.append(f'| {n} | {inp} | ' + ' | '.join(f'{a:.4f} / {b:.4f}' for a, b in vals)
                 + f' | {st.mean(a for a, _ in vals):.5f} / {st.mean(b for _, b in vals):.5f} |')
    L.append('| SpikF (paper) | | ' + ' | '.join(f'{a:.3f} / {b:.3f}' for a, b in SPIKF.values())
             + f' | {st.mean(a for a, _ in SPIKF.values()):.5f} / {st.mean(b for _, b in SPIKF.values()):.5f} |')
    L += ['', '## energy (syn_energy_uJ, 4-cell mean)', '', '| model | input 96 | input 336 | input 720 |', '|---|---|---|---|']
    for n in ('pop', 'sf'):
        L.append(f'| {n} | ' + ' | '.join(f"{D['energy'][f'{n} | input {x}']:.2f}" for x in LENGTHS) + ' |')
    L += ['', '## per seed MSE (seeds 42, 7, 2026)', '', '| model | input | ' + ' | '.join(f'{ds} H{pl}' for ds, pl in CELLS) + ' |',
          '|---|---|---|---|---|---|']
    for k, v in D['seed_values'].items():
        n, inp = k.split(' | ')
        L.append(f'| {n} | {inp} | ' + ' | '.join(', '.join(f'{x:.4f}' for x in vv) for vv in v.values()) + ' |')
    L += ['', f"wd3 refit epochs per input length (ETTh1 H96 x3, ETTh1 H720 x3, ETTm1 H96 x3, ETTm1 H720 x3): {D['wd3_epochs']}"]
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', default=os.path.join(HERE, 'results'))
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    D = build(a.res)
    out = a.out or os.path.join(a.res, 'flif-v1-ett-lenp8')
    md = markdown(D)
    open(out + '-summary.md', 'w').write(md)
    json.dump(D, open(out + '-decision.json', 'w'), indent=1, default=str)
    print(md)


if __name__ == '__main__':
    main()
