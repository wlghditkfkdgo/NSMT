"""MODI 2026-12-02 21:15 (user request "Spikformer의 patch 8 (head 변경)을 실험해줘"; rule fixed in docs/MODI_PROJECT_LOG.md before the sf8
refit): pairwise comparisons of head_refit.py results (forecasting/results/flif-v1-ett-headrefit/run_*.json; no training).
Q1 (main) pop LIF (나) P8 + L1 refit - Spikformer(DE) P8 + L1 refit; report only: Q2 - Spikformer(DE) P32 + L1 refit, Q3 - current base
(pop LIF (나) P32, trained head), Q4 trained heads P8 vs P8, Q5 margins to the SpikF paper 4-cell mean (0.3215 / 0.3550).
Rule: R = mean over the 12 (cell, seed) pairs of MSE_A / MSE_B - 1; "better" R <= -1 % with >= 8 / 12 lower, "worse" mirrored, else
"no clear difference"; adoption bar: 4-cell mean MSE and MAE margins >= 0.001 and energy (syn_energy_uJ of the trained runs) <= 1.5x.
usage (classification folder): python compare_p8.py  -> forecasting/results/flif-v1-ett-headrefit/compare_p8.{md,json}
"""
import json
import os
import statistics as st

import head_refit as HR

O = os.path.join(HR.FC, 'flif-v1-ett-headrefit')
SPIKF = (0.3215, 0.3550)


def load():
    R = {}
    for m, (_, _, _, cells) in HR.MODELS.items():
        for ds, pl in cells:
            for s in HR.SEEDS:
                R[(m, ds, pl, s)] = json.load(open(os.path.join(O, f'run_{m}_{ds}_{pl}_{s}.json')))
    E = {(m, ds, pl, s): float(d['syn_energy_uJ']) for m, ds, pl, s, d in HR.runs()}
    return R, E


def side(R, E, m, k):
    keys = [(ds, pl, s) for ds, pl in HR.C2 for s in HR.SEEDS]
    return {kk: (R[(m,) + kk][k]['test'][0], R[(m,) + kk][k]['test'][1], E[(m,) + kk]) for kk in keys}


def compare(A, B):
    ks = sorted(A)
    r = [A[k][0] / B[k][0] - 1 for k in ks]
    R_ = st.mean(r); lo = sum(x < 0 for x in r); hi = sum(x > 0 for x in r)
    v = 'better' if R_ <= -0.01 and lo >= 8 else 'worse' if R_ >= 0.01 and hi >= 8 else 'no clear difference'
    ma = [st.mean(A[k][i] for k in ks) for i in (0, 1)]; mb = [st.mean(B[k][i] for k in ks) for i in (0, 1)]
    ex = st.mean(A[k][2] for k in ks) / st.mean(B[k][2] for k in ks)
    adopt = 'pass' if mb[0] - ma[0] >= 0.001 and mb[1] - ma[1] >= 0.001 and ex <= 1.5 else 'below'
    return dict(R=R_, lower=lo, verdict=v, A=ma, B=mb, margin=(mb[0] - ma[0], mb[1] - ma[1]), energy_x=ex, adoption=adopt)


def main():
    R, E = load()
    P8 = side(R, E, 'untuned', 'l1')
    Q = {'Q1 pop LIF P8 + refit - Spikformer(DE) P8 + refit': compare(P8, side(R, E, 'sf8', 'l1')),
         'Q2 pop LIF P8 + refit - Spikformer(DE) P32 + refit': compare(P8, side(R, E, 'sf32', 'l1')),
         'Q3 pop LIF P8 + refit - current base (pop LIF P32, trained head)': compare(P8, side(R, E, 'tuned', 'head')),
         'Q4 trained heads: pop LIF P8 - Spikformer(DE) P8': compare(side(R, E, 'untuned', 'head'), side(R, E, 'sf8', 'head')),
         'ref: Spikformer(DE) P8 + refit - Spikformer(DE) P32 + refit': compare(side(R, E, 'sf8', 'l1'), side(R, E, 'sf32', 'l1')),
         'ref: pop LIF P32 + refit - Spikformer(DE) P32 + refit': compare(side(R, E, 'tuned', 'l1'), side(R, E, 'sf32', 'l1'))}
    L = ['# Patch 8 with a refitted head vs Spikformer(DE) (no training; head_refit.py results)', '',
         '| comparison A - B | R (12 pairs) | A lower | verdict | A MSE / MAE | B MSE / MAE | margin MSE / MAE | energy A / B | adoption bar |',
         '|---|---|---|---|---|---|---|---|---|']
    for n, q in Q.items():
        L.append(f"| {n} | {100 * q['R']:+.2f} % | {q['lower']} / 12 | {q['verdict']} | {q['A'][0]:.5f} / {q['A'][1]:.5f} | {q['B'][0]:.5f} / "
                 f"{q['B'][1]:.5f} | {q['margin'][0]:+.4f} / {q['margin'][1]:+.4f} | {q['energy_x']:.2f}x | {q['adoption']} |")
    L += ['', f'Q5 margins to the SpikF paper 4-cell mean {SPIKF[0]} / {SPIKF[1]} (positive = better than SpikF):', '',
          '| model | 4-cell MSE / MAE | margin MSE / MAE | energy uJ (mean of 12) |', '|---|---|---|---|']
    for m, k, lab in (('untuned', 'l1', 'pop LIF (나) P8 + refit'), ('untuned', 'head', 'pop LIF (나) P8, trained head'),
                      ('sf8', 'l1', 'Spikformer(DE) P8 + refit'), ('sf8', 'head', 'Spikformer(DE) P8, trained head'),
                      ('tuned', 'l1', 'pop LIF (나) P32 + refit'), ('tuned', 'head', 'pop LIF (나) P32, trained head (current base)'),
                      ('sf32', 'l1', 'Spikformer(DE) P32 + refit'), ('sf32', 'head', 'Spikformer(DE) P32, trained head')):
        sd = side(R, E, m, k)
        a = [st.mean(v[i] for v in sd.values()) for i in (0, 1, 2)]
        L.append(f'| {lab} | {a[0]:.5f} / {a[1]:.5f} | {SPIKF[0] - a[0]:+.4f} / {SPIKF[1] - a[1]:+.4f} | {a[2]:.2f} |')
    open(os.path.join(O, 'compare_p8.md'), 'w').write('\n'.join(L) + '\n')
    json.dump(Q, open(os.path.join(O, 'compare_p8.json'), 'w'), indent=1)
    print('\n'.join(L))


if __name__ == '__main__':
    main()
