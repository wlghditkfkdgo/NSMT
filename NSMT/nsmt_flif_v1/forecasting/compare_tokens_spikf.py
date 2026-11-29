"""MODI 2026-11-30 (user request 11-30 "pop LIF (나) 모델의 다른 token 개수(patch 길이) 실험들은 SpikF 대비 예측 성능이 어땠는지 비교 표를
제시해줘"): no training. Every stored input-96 setting of the tuned pop LIF (나) (rd_pop_lif_memd, other settings as tuned) that differs
only in patch length P / stride S, against the SpikF references of classification/summarize_rd.spikf_refs() (SpikF paper, SpikF rerun,
SpikF-LIF rerun; reruns from origin/exp/f-lif-pop-v3 NSMT/spikf_ref/forecasting/results/spikf-act-ett, sha ff425911c).
Sources (12 runs per point: ETTh2 / ETTm2 x H96 / H720 x seeds 42 / 7 / 2026):
  flif-v1-ett-pgrid      15 new (P, S) points (sha 9f4332aa7)
  flif-v1-ett-memdtune   P4 S2, P16 S8, P32 S16 (rows without emb / tl / lr keys; sha 8f5e555be)
  flif-v1-ett-rd         P8 S4 (sha ebcf18399)
Values: per cell the mean of the 3 seeds, then the mean of the 4 cells (as compare_spikf_ett.py). Margin = reference - model (positive =
model better); "pass" = margin >= 0.001 on MSE AND MAE (the adoption bar). Energy ratio = model / SpikF rerun (934.59 uJ, 4-cell mean).
Fail closed: 19 points, 12 distinct runs per point, finite values.
usage (forecasting folder): python compare_tokens_spikf.py [--out results/flif-v1-ett-tokens-vs-spikf.md]
"""
import argparse
import math
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'classification'))
from summarize_rd import spikf_refs  # noqa: E402

CELLS = (('ETTh2', '96'), ('ETTh2', '720'), ('ETTm2', '96'), ('ETTm2', '720'))
SEEDS = ('42', '7', '2026')
BAR = 0.001


def kv(l):
    return dict(t.split('=', 1) for t in l.split()[1:] if '=' in t)


def load():
    R = os.path.join(HERE, 'results')
    rows = []
    for suite, keep in (('flif-v1-ett-pgrid', lambda d: True),
                        ('flif-v1-ett-memdtune', lambda d: not any(k in d for k in ('emb', 'tl', 'lr'))),
                        ('flif-v1-ett-rd', lambda d: 'patch' not in d)):
        for l in open(os.path.join(R, suite, 'raw.txt')):
            if l.startswith('SKIP'):
                sys.exit(f'STOP: SKIP line in {suite}')
            if l.startswith('RESULT') and ' cond=rd_pop_lif_memd ' in l:
                d = kv(l)
                if keep(d):
                    d['patch'] = d.get('patch', '8'); d['suite'] = suite; rows.append(d)
    g = {}
    for d in rows:
        P = int(d['patch']); S = int(d.get('stride', P // 2))
        g.setdefault((P, S), []).append(d)
    if len(g) != 19:
        sys.exit(f'STOP: {len(g)} points, expected 19: {sorted(g)}')
    for k, v in g.items():
        keys = sorted((d['ds'], d['pl'], d['seed']) for d in v)
        if keys != sorted((ds, pl, s) for ds, pl in CELLS for s in SEEDS):
            sys.exit(f'STOP: P{k[0]} S{k[1]}: runs {keys}')
        if any(not math.isfinite(float(d[m])) for d in v for m in ('mse', 'mae', 'syn_energy_uJ')):
            sys.exit(f'STOP: non-finite value at P{k[0]} S{k[1]}')
    return g


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default=os.path.join(HERE, 'results', 'flif-v1-ett-tokens-vs-spikf.md'))
    a = ap.parse_args(argv)
    g = load(); refs = spikf_refs()
    ref4 = {nm: (st.mean(c[0] for c in v), st.mean(c[1] for c in v)) for nm, v in refs.items()}
    e_spikf = st.mean(c[2] for c in refs['SpikF rerun'])
    pts = []
    for (P, S), v in g.items():
        cell = {c: (st.mean(float(d['mse']) for d in v if (d['ds'], d['pl']) == c), st.mean(float(d['mae']) for d in v if (d['ds'], d['pl']) == c),
                    st.mean(float(d['syn_energy_uJ']) for d in v if (d['ds'], d['pl']) == c)) for c in CELLS}
        m4 = (st.mean(x[0] for x in cell.values()), st.mean(x[1] for x in cell.values()), st.mean(x[2] for x in cell.values()))
        pts.append(dict(P=P, S=S, N=(96 - P) // S + 2, cell=cell, m4=m4, suite=sorted({d['suite'] for d in v}), sha=sorted({d['sha'] for d in v})))
    pts.sort(key=lambda p: (p['N'], p['P']))
    L = ['# pop LIF (나) at every stored token count vs SpikF (input 96, ETTh2 / ETTm2 x H96 / H720, seeds 42 / 7 / 2026; no training)', '',
         'Script: compare_tokens_spikf.py (docstring). Margin = reference - model (positive = model better); pass = margin >= 0.001 on MSE '
         'AND MAE. Energy ratio = model / SpikF rerun (' + f'{e_spikf:.2f}' + ' µJ). The current setting is P32 S16 (6 tokens).', '',
         '| ref | MSE | MAE |', '|---|---|---|'] + [f'| {nm} | {m:.4f} | {e:.4f} |' for nm, (m, e) in ref4.items()] + ['',
         '| P | S | tokens | MSE | MAE | vs SpikF paper (MSE / MAE) | vs SpikF rerun | vs SpikF-LIF rerun | cells better than SpikF paper on MSE | energy µJ (x SpikF rerun) |',
         '|---|---|---|---|---|---|---|---|---|---|']
    for p in pts:
        cols = []
        for nm in ('SpikF (paper)', 'SpikF rerun', 'SpikF-LIF rerun'):
            dm = ref4[nm][0] - p['m4'][0]; da = ref4[nm][1] - p['m4'][1]
            cols.append(f'{dm:+.4f} / {da:+.4f} ' + ('(pass)' if dm >= BAR - 1e-12 and da >= BAR - 1e-12 else '(not passed)'))
        win = sum(p['cell'][c][0] < refs['SpikF (paper)'][i][0] for i, c in enumerate(CELLS))
        cur = ' **(current)**' if (p['P'], p['S']) == (32, 16) else ''
        L.append(f"| {p['P']} | {p['S']} | {p['N']}{cur} | {p['m4'][0]:.4f} | {p['m4'][1]:.4f} | " + ' | '.join(cols)
                 + f" | {win} / 4 | {p['m4'][2]:.2f} ({p['m4'][2] / e_spikf:.4f}) |")
    L += ['', '## Per cell (test MSE / MAE, mean of 3 seeds)', '',
          '| P | S | tokens | ' + ' | '.join(f'{d} H{h}' for d, h in CELLS) + ' |', '|---' * (3 + len(CELLS)) + '|']
    for nm, v in refs.items():
        L.append(f'| {nm} | | | ' + ' | '.join(f'{x[0]:.4f} / {x[1]:.4f}' for x in v) + ' |')
    for p in pts:
        L.append(f"| {p['P']} | {p['S']} | {p['N']} | " + ' | '.join(f"{p['cell'][c][0]:.4f} / {p['cell'][c][1]:.4f}" for c in CELLS) + ' |')
    L += ['', 'Sources: ' + '; '.join(f"P{p['P']} S{p['S']}: {'+'.join(p['suite'])} ({'/'.join(p['sha'])})" for p in pts), '']
    txt = '\n'.join(L) + '\n'
    open(a.out, 'w').write(txt)
    print(txt)


if __name__ == '__main__':
    main()
