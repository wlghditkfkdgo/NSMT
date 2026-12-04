"""MODI 2026-12-04 (user request 12-04 "우리 모델에만 wd3 을 적용하고 SF-DE에는 적용하지 않았을 때 비교표를 작성해줘"): post hoc table, no
network training and no new refit. Reads the committed run JSONs of flif-v1-ett-hwd3grid (pre-reg 0ecbc31ea, results 9324d2af6) and
compares pop LIF (나) with the head refitted at weight decay 3 (wd3) against Spikformer(DE) with its trained head (no refit).
This treats the two models differently on purpose (the user's question); it is not one of the pre-registered decisions.
  A  same combination: pop wd3 vs Spikformer(DE) trained head at P32/S16, P8/S4 and the 11-29 choices (ETTh2 P12/S12 + ETTm2 P32/S8)
  B  every pop combination (wd3) vs Spikformer(DE) P32/S16 trained head (the Spikformer(DE) configuration used in all ETT comparisons)
  C  per cell for pop P32/S16 wd3, pop P32/S16 trained, Spikformer(DE) P32/S16 trained / wd3, SpikF paper
Rule (same as the pre-registered ones, report only here): R = mean(MSE_A / MSE_B - 1) over 12 pairs; "better" R <= -1 % with >= 8 / 12
lower, "worse" R >= +1 % with >= 8 / 12 higher, else "no clear difference"; bar: 4-cell margins (B - A) of MSE and MAE >= 0.001 and
energy A / B <= 1.5.
usage (forecasting folder): python compare_hwd3_asym.py   -> results/flif-v1-ett-hwd3grid-asym.md
"""
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_hwd3grid as S  # noqa: E402

SPIKF = {('ETTh2', 96): (0.290, 0.336), ('ETTh2', 720): (0.416, 0.436), ('ETTm2', 96): (0.175, 0.251), ('ETTm2', 720): (0.405, 0.397)}


def keys(g, dss=S.DSS):
    return [(g, ds, pl, sd) for ds in dss for pl in S.PLS for sd in S.SEEDS]


def fmt(name, c, tests_a=None):
    return (f"| {name} | {c['A'][0]:.5f} / {c['A'][1]:.5f} | {c['B'][0]:.5f} / {c['B'][1]:.5f} | {100 * c['R']:+.2f} % | {c['lower']} / {c['higher']} | "
            f"{c['verdict']} | {c['margin'][0]:+.4f} / {c['margin'][1]:+.4f} | {c['energy_x']:.2f}x | {c['bar']} |")


def main():
    runs, sha = S.load(os.path.join(HERE, 'results', 'flif-v1-ett-hwd3grid'))
    H = ('| comparison A - B | A MSE / MAE | B MSE / MAE | R | A lower / higher | verdict | margin MSE / MAE (+ = A better) | energy A / B | bar |',
         '|---|---|---|---|---|---|---|---|---|')
    L = ['# pop LIF (나) with the wd3 head refit vs Spikformer(DE) with its trained head (no refit) -- post hoc, report only', '',
         f'Source: flif-v1-ett-hwd3grid run JSONs (code sha {sha}); ETTh2 / ETTm2 x H96 / H720 x seeds 42 / 7 / 2026; 4-cell means.',
         'Only pop LIF (나) gets the refit; this asymmetric treatment is what was asked, not a fair comparison.', '',
         '## A. same combination', '', *H]
    k1129p = keys(S.pop(12, 12), ('ETTh2',)) + keys(S.pop(32, 8), ('ETTm2',))
    k1129s = keys('sf_p12_s12', ('ETTh2',)) + keys('sf_p32_s8', ('ETTm2',))
    for name, ka, kb in (('P32/S16: pop wd3 - SF(DE) trained', keys(S.pop(32, 16)), keys('sf_p32_s16')),
                         ('P8/S4: pop wd3 - SF(DE) trained', keys(S.pop(8, 4)), keys('sf_p8_s4')),
                         ('11-29 choices (ETTh2 P12/S12, ETTm2 P32/S8): pop wd3 - SF(DE) trained', k1129p, k1129s)):
        L.append(fmt(name, S.compare(runs, ka, kb, 'wd3', 'head')))
    L += ['', 'for reference, both trained heads (no refit) and both wd3:', '', *H]
    for name, ka, kb, pa, pb in (('P32/S16: pop trained - SF(DE) trained', keys(S.pop(32, 16)), keys('sf_p32_s16'), 'head', 'head'),
                                 ('P32/S16: pop wd3 - SF(DE) wd3', keys(S.pop(32, 16)), keys('sf_p32_s16'), 'wd3', 'wd3'),
                                 ('P8/S4: pop trained - SF(DE) trained', keys(S.pop(8, 4)), keys('sf_p8_s4'), 'head', 'head'),
                                 ('11-29 choices: pop trained - SF(DE) trained', k1129p, k1129s, 'head', 'head')):
        L.append(fmt(name, S.compare(runs, ka, kb, pa, pb)))
    L += ['', '## B. every pop combination (wd3) - Spikformer(DE) P32/S16 trained head', '',
          '(the combination column for pop; Spikformer(DE) is always P32/S16 trained, 0.31974 / 0.35301, 7.68 uJ)', '', *H]
    for p, s in S.POP_GRID:
        L.append(fmt(f'pop P{p}/S{s} wd3', S.compare(runs, keys(S.pop(p, s)), keys('sf_p32_s16'), 'wd3', 'head')))
    L += ['', '## C. per cell, P32/S16 (mean of 3 seeds; MSE / MAE)', '', '| row | ETTh2 H96 | ETTh2 H720 | ETTm2 H96 | ETTm2 H720 | 4-cell mean |',
          '|---|---|---|---|---|---|']
    for name, g, part in (('pop LIF (나) wd3', S.pop(32, 16), 'wd3'), ('pop LIF (나) trained', S.pop(32, 16), 'head'),
                          ('Spikformer(DE) trained', 'sf_p32_s16', 'head'), ('Spikformer(DE) wd3', 'sf_p32_s16', 'wd3')):
        cells = []
        for ds in S.DSS:
            for pl in S.PLS:
                v = [runs[(g, ds, pl, sd)][part]['test'] for sd in S.SEEDS]
                cells.append(f'{st.mean(x[0] for x in v):.4f} / {st.mean(x[1] for x in v):.4f}')
        m = [st.mean(runs[k][part]['test'][i] for k in keys(g)) for i in (0, 1)]
        L.append(f'| {name} | ' + ' | '.join(cells) + f' | {m[0]:.5f} / {m[1]:.5f} |')
    L.append('| SpikF (paper) | ' + ' | '.join(f'{SPIKF[(ds, pl)][0]:.4f} / {SPIKF[(ds, pl)][1]:.4f}' for ds in S.DSS for pl in S.PLS)
             + f' | {st.mean(v[0] for v in SPIKF.values()):.5f} / {st.mean(v[1] for v in SPIKF.values()):.5f} |')
    out = os.path.join(HERE, 'results', 'flif-v1-ett-hwd3grid-asym.md')
    open(out, 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
