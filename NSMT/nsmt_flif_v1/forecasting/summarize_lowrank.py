"""MODI 2026-12-02 (S3 low-rank head at patch 8; pre-registered in docs/MODI_PROJECT_LOG.md): summary and pre-registered verdicts of
suite flif-v1-ett-lowrank (pop LIF (나) rd_pop_lif_memd and Spikformer(DE) spkall_lif, patch 8, HEAD=lowrank HRANK 16 / 64, ETTh2 / ETTm2 x
H96 / H720 x seeds 42 / 7 / 2026) against stored flat-head runs.

Fail-closed loading (any failure stops before a number is written): no SKIP; exactly the 48 new rows (model, rank, cell, seed) once each;
head=lowrank, hrank in {16, 64}, no patch / stride / emb / tl / lr / wd / drop / bs / wu key (patch 8 runner defaults), pe 0, wdx 1, vpe 4,
seq_len 96; one code sha; finite mse / mae / syn_energy_uJ / validation value. Stored references (12 rows each, same filters, no head key):
pop LIF (나) P8 flat = flif-v1-ett-rd rd_pop_lif_memd; Spikformer(DE) P8 flat = flif-v1-ett-r1 spkall_lif; pop LIF (나) P32 flat (current base)
= flif-v1-ett-memdtune rd_pop_lif_memd patch 32; Spikformer(DE) P32 flat = flif-v1-ett-p32 spkall_lif patch 32.
Reproduction gate (--repro-only, and before every summary): the two flat runs of suite flif-v1-ett-lowrank-repro (ETTh2 H96 seed 42) equal
the stored rd / r1 rows in every RESULT field they share except time_s, sha, dir (and exist for mse, mae, syn_energy_uJ, val).
Rank choice (validation only): per model and dataset, r* = the rank with the lower mean best-validation L1 (field 2 of
best_epoch_val_epochs) over H96 / H720 x 3 seeds; tie -> 16.
Verdicts (12 pairs = 4 cells x 3 seeds; R = mean of MSE_A / MSE_B - 1): "better" R <= -1 % with >= 8 / 12 lower, "worse" R >= +1 % with
>= 8 / 12 higher, else "no clear difference"; adoption bar: 4-cell mean MSE and MAE margins >= 0.001 and energy (syn_energy_uJ) <= 1.5x.
  L1 (main) pop LIF (나) P8 low-rank(r*) - Spikformer(DE) P8 low-rank(r*)
  L2        pop LIF (나) P8 low-rank(r*) - pop LIF (나) P8 flat
  L3        pop LIF (나) P8 low-rank(r*) - pop LIF (나) P32 flat (current base)
  report    Spikformer(DE) P8 low-rank(r*) - Spikformer(DE) P8 flat / - Spikformer(DE) P32 flat; pop LIF P8 low-rank(r*) - Spikformer(DE) P32
            flat; every (model, r) - its P8 flat; SpikF paper margins (0.3215 / 0.3550); per cell; energy; rho_neo; best epochs
usage (forecasting folder): python summarize_lowrank.py [--root <results folder>] [--repro-only]
"""
import argparse
import json
import math
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SE, SER = 'flif-v1-ett-lowrank', 'flif-v1-ett-lowrank-repro'
CELLS = (('ETTh2', '96'), ('ETTh2', '720'), ('ETTm2', '96'), ('ETTm2', '720'))
SEEDS = ('42', '7', '2026')
POP, SF = 'rd_pop_lif_memd', 'spkall_lif'
NAMES = {POP: 'pop LIF (나)', SF: 'Spikformer(DE)'}
RANKS = ('16', '64')
BAN = ('patch', 'stride', 'emb', 'tl', 'lr', 'wd', 'drop', 'bs', 'wu', 'pt', 'taulr', 'dhtau', 'dhlr', 'auxs')
REFS = {'pop8': ('flif-v1-ett-rd', POP, None), 'sf8': ('flif-v1-ett-r1', SF, None), 'pop32': ('flif-v1-ett-memdtune', POP, '32'),
        'sf32': ('flif-v1-ett-p32', SF, '32')}
SPIKF = (0.3215, 0.3550)


def stop(m):
    raise SystemExit(f'STOP: {m}')


def kv(l):
    return dict(t.split('=', 1) for t in l.split()[1:] if '=' in t)


def num(d, k, key):
    try:
        x = float(d[k])
    except (KeyError, ValueError):
        stop(f'{key}: {k} missing or not a number ({d.get(k)})')
    if not math.isfinite(x):
        stop(f'{key}: {k} not finite')
    return x


def val(d, key):
    try:
        v = float(d['best_epoch_val_epochs'].split(':')[1])
    except (KeyError, ValueError, IndexError):
        stop(f'{key}: best_epoch_val_epochs {d.get("best_epoch_val_epochs")}')
    if not math.isfinite(v):
        stop(f'{key}: validation not finite')
    return v


def rows(root, suite):
    p = os.path.join(root, suite, 'raw.txt')
    if not os.path.exists(p):
        stop(f'{p} missing')
    out = []
    for l in open(p):
        if l.startswith('SKIP'):
            stop(f'{suite}: SKIP line')
        if l.startswith('RESULT'):
            out.append(kv(l))
    return out


def common(d, key):
    d['_raw'] = dict(d)
    bad = {k: d.get(k) for k, v in (('pe', '0'), ('wdx', '1'), ('vpe', '4'), ('seq_len', '96')) if d.get(k) != v}
    if bad:
        stop(f'{key}: {bad}')
    for k in ('mse', 'mae', 'syn_energy_uJ'):
        d[k] = num(d, k, key)
    d['val'] = val(d, key)
    return d


def load_refs(root):
    R = {}
    for name, (suite, cond, patch) in REFS.items():
        got = {}
        for d in rows(root, suite):
            if d.get('cond') != cond or d.get('patch') != patch or 'head' in d or any(k in d for k in BAN if k != 'patch'):
                continue
            k = (d['ds'], d['pl'], d['seed'])
            if k in got:
                stop(f'{suite} {cond}: duplicate {k}')
            got[k] = common(d, f'{name} {k}')
        want = {(ds, pl, s) for ds, pl in CELLS for s in SEEDS}
        if not want <= set(got):
            stop(f'{name}: missing {sorted(want - set(got))[:3]}')
        R[name] = {k: got[k] for k in want}
    return R


def load_new(root):
    G, shas = {}, set()
    for d in rows(root, SE):
        key = (d.get('cond'), d.get('hrank'), d.get('ds'), d.get('pl'), d.get('seed'))
        if key[0] not in (POP, SF) or key[1] not in RANKS or (key[2], key[3]) not in CELLS or key[4] not in SEEDS or d.get('head') != 'lowrank':
            stop(f'unexpected row {key} head {d.get("head")}')
        if any(k in d for k in BAN):
            stop(f'{key}: unexpected setting {[k for k in BAN if k in d]}')
        if key in G:
            stop(f'duplicate row {key}')
        G[key] = common(d, str(key))
        shas.add(d.get('sha'))
    want = {(c, r, ds, pl, s) for c in (POP, SF) for r in RANKS for ds, pl in CELLS for s in SEEDS}
    if set(G) != want:
        stop(f'{len(G)} rows, missing {sorted(want - set(G))[:3]}')
    if len(shas) != 1:
        stop(f'code shas {sorted(shas)}')
    return G, shas.pop()


def repro(root, R):
    got = {}
    for d in rows(root, SER):
        k = (d.get('cond'), d.get('ds'), d.get('pl'), d.get('seed'))
        if k not in ((POP, 'ETTh2', '96', '42'), (SF, 'ETTh2', '96', '42')) or 'head' in d or k in got:
            stop(f'repro: unexpected or duplicate row {k}')
        got[k] = d
    if len(got) != 2:
        stop(f'repro: {len(got)} rows')
    lines = []
    for (cond, ds, pl, s), d in got.items():
        raw = R['pop8' if cond == POP else 'sf8'][(ds, pl, s)]['_raw']
        shared = [k for k in d if k in raw and k not in ('time_s', 'sha', 'dir', 'exp')]
        for k in ('mse', 'mae', 'syn_energy_uJ', 'best_epoch_val_epochs'):
            if k not in shared:
                stop(f'repro {cond}: field {k} not shared')
        diff = [(k, d[k], raw[k]) for k in shared if d[k] != raw[k]]
        if diff:
            stop(f'repro {cond}: fields differ {diff[:4]}')
        lines.append(f'reproduction {NAMES[cond]} ETTh2 H96 seed 42: {len(shared)} shared fields equal (mse {d["mse"]}, mae {d["mae"]})')
    return lines


def pick(G, cond):
    out = {}
    for ds in ('ETTh2', 'ETTm2'):
        v = {r: st.mean(G[(cond, r, ds, pl, s)]['val'] for pl in ('96', '720') for s in SEEDS) for r in RANKS}
        out[ds] = ('16' if v['16'] <= v['64'] else '64', v)
    return out


def side(G, cond, choice=None, rank=None):
    return {(ds, pl, s): G[(cond, choice[ds][0] if choice else rank, ds, pl, s)] for ds, pl in CELLS for s in SEEDS}


def compare(A, B):
    ks = sorted(A)
    r = [A[k]['mse'] / B[k]['mse'] - 1 for k in ks]
    R_ = st.mean(r); lo = sum(x < 0 for x in r); hi = sum(x > 0 for x in r)
    v = 'better' if R_ <= -0.01 and lo >= 8 else 'worse' if R_ >= 0.01 and hi >= 8 else 'no clear difference'
    ma = [st.mean(A[k][m] for k in ks) for m in ('mse', 'mae')]; mb = [st.mean(B[k][m] for k in ks) for m in ('mse', 'mae')]
    ex = st.mean(A[k]['syn_energy_uJ'] for k in ks) / st.mean(B[k]['syn_energy_uJ'] for k in ks)
    return dict(R=R_, lower=lo, higher=hi, verdict=v, A=ma, B=mb, margin=[mb[0] - ma[0], mb[1] - ma[1]], energy_x=ex,
                adoption='pass' if mb[0] - ma[0] >= 0.001 and mb[1] - ma[1] >= 0.001 and ex <= 1.5 else 'below')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.join(HERE, 'results'))
    ap.add_argument('--repro-only', action='store_true')
    a = ap.parse_args()
    R = load_refs(a.root)
    rl = repro(a.root, R)
    print('\n'.join(rl))
    if a.repro_only:
        print('reproduction gate PASS')
        return
    G, sha = load_new(a.root)
    ch = {c: pick(G, c) for c in (POP, SF)}
    P = side(G, POP, ch[POP]); S = side(G, SF, ch[SF])
    D = {'L1 pop LIF (나) P8 low-rank - Spikformer(DE) P8 low-rank': compare(P, S),
         'L2 pop LIF (나) P8 low-rank - pop LIF (나) P8 flat': compare(P, R['pop8']),
         'L3 pop LIF (나) P8 low-rank - pop LIF (나) P32 flat (current base)': compare(P, R['pop32'])}
    REP = {'Spikformer(DE) P8 low-rank - Spikformer(DE) P8 flat': compare(S, R['sf8']),
           'Spikformer(DE) P8 low-rank - Spikformer(DE) P32 flat': compare(S, R['sf32']),
           'pop LIF (나) P8 low-rank - Spikformer(DE) P32 flat': compare(P, R['sf32']),
           'flat heads: pop LIF (나) P8 - Spikformer(DE) P8': compare(R['pop8'], R['sf8'])}
    for c, ref in ((POP, 'pop8'), (SF, 'sf8')):
        for r in RANKS:
            REP[f'{NAMES[c]} P8 low-rank r{r} - {NAMES[c]} P8 flat'] = compare(side(G, c, rank=r), R[ref])
    L = [f'# S3 low-rank head at patch 8 (suite {SE}, code {sha}): pop LIF (나) and Spikformer(DE), ETTh2 / ETTm2 x H96 / H720 x seeds 42 / 7 / 2026', '']
    L += rl + ['', '## rank chosen on validation (mean best-validation L1 over H96 / H720 x 3 seeds)', '', '| model | dataset | r=16 | r=64 | chosen |',
               '|---|---|---|---|---|']
    for c in (POP, SF):
        for ds, (r, v) in ch[c].items():
            L.append(f"| {NAMES[c]} | {ds} | {v['16']:.6f} | {v['64']:.6f} | {r} |")
    def table(title, Q):
        out = ['', f'## {title}', '', '| comparison A - B | R | A lower / higher | verdict | A MSE / MAE | B MSE / MAE | margin MSE / MAE | energy A / B | adoption bar |',
               '|---|---|---|---|---|---|---|---|---|']
        for n, q in Q.items():
            out.append(f"| {n} | {100 * q['R']:+.2f} % | {q['lower']} / {q['higher']} | {q['verdict']} | {q['A'][0]:.5f} / {q['A'][1]:.5f} | "
                       f"{q['B'][0]:.5f} / {q['B'][1]:.5f} | {q['margin'][0]:+.4f} / {q['margin'][1]:+.4f} | {q['energy_x']:.2f}x | {q['adoption']} |")
        return out
    L += table('pre-registered verdicts', D) + table('report only', REP)
    L += ['', '## per cell: test MSE / MAE, mean (seeds 42 / 7 / 2026 MSE)', '', '| model | ' + ' | '.join(f'{ds} H{pl}' for ds, pl in CELLS) + ' | 4-cell mean | energy uJ | rho_neo | best epochs |',
          '|---|' + '---|' * 8]
    sides = [('pop LIF (나) P8 low-rank (r*)', P), ('Spikformer(DE) P8 low-rank (r*)', S), ('pop LIF (나) P8 flat', R['pop8']),
             ('Spikformer(DE) P8 flat', R['sf8']), ('pop LIF (나) P32 flat (base)', R['pop32']), ('Spikformer(DE) P32 flat', R['sf32'])]
    for c in (POP, SF):
        for r in RANKS:
            sides.append((f'{NAMES[c]} P8 low-rank r{r}', side(G, c, rank=r)))
    for n, sd in sides:
        cells = []
        for ds, pl in CELLS:
            xs = [sd[(ds, pl, s)] for s in SEEDS]
            seeds = ' / '.join('%.4f' % x['mse'] for x in xs)
            cells.append('%.4f / %.4f (%s)' % (st.mean(x['mse'] for x in xs), st.mean(x['mae'] for x in xs), seeds))
        allr = list(sd.values())
        rho = [float(x['rho_neo']) for x in allr if x.get('rho_neo') not in (None, 'None', 'nan')]
        be = sorted(int(x['best_epoch_val_epochs'].split(':')[0]) for x in allr)
        L.append(f'| {n} | ' + ' | '.join(cells) + f" | {st.mean(x['mse'] for x in allr):.5f} / {st.mean(x['mae'] for x in allr):.5f} | "
                 f"{st.mean(x['syn_energy_uJ'] for x in allr):.2f} | {(100 * st.mean(rho)) if rho else float('nan'):.3f} % | median {st.median(be)} |")
    L += ['', f'SpikF paper 4-cell mean {SPIKF[0]} / {SPIKF[1]}: margins (positive = better) ' + '; '.join(
        f"{n} {SPIKF[0] - st.mean(x['mse'] for x in sd.values()):+.4f} / {SPIKF[1] - st.mean(x['mae'] for x in sd.values()):+.4f}" for n, sd in sides[:6])]
    os.makedirs(a.root, exist_ok=True)
    open(os.path.join(a.root, 'flif-v1-lowrank-summary.md'), 'w').write('\n'.join(L) + '\n')
    json.dump(dict(sha=sha, choice={c: {ds: r for ds, (r, _) in v.items()} for c, v in ch.items()}, decisions=D, report=REP),
              open(os.path.join(a.root, 'flif-v1-lowrank-decision.json'), 'w'), indent=1)
    print('\n'.join(L))


if __name__ == '__main__':
    main()
