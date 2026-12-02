"""MODI 2026-12-02 (dhtau, report only; pre-registered report items "칸별 ... 4칸 평균"): per-cell test MSE / MAE of the dhtau model and
its stored comparators, as summarize_dhtau.load picks them (same fail-closed checks): mean of 3 seeds, then seeds 42 / 7 / 2026; plus
energy, best epoch and run time of the dhtau runs. Writes results/flif-v1-dhtau-cells.md.  usage (forecasting folder): python cells_dhtau.py
"""
import os
import statistics as st

import summarize_dhtau as D
import summarize_nswap as S

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ('dht', 'dh', 'pop', 'tl', 'sf')


def main():
    G, sha, sha_old = D.load(os.path.dirname(HERE))
    L = [f'# dhtau per-cell tables (code {sha}; comparators {sha_old}: DH official init / tau-lr control = flif-v1-ett-nswap, '
         'pop LIF (나) / Spikformer(DE) = flif-v1-ett-m1)', '']
    for metric in ('mse', 'mae'):
        L += [f'## test {metric.upper()} per cell: mean (seeds 42 / 7 / 2026)', '',
              '| model | ' + ' | '.join(f'{ds} H{pl}' for ds, pl in S.ETT_CELLS) + ' | 4-cell mean |', '|---|' + '---|' * 5]
        for m in ORDER:
            g = G[m]
            cells = []
            for ds, pl in S.ETT_CELLS:
                xs = [float(g[(ds, pl, s)][metric]) for s in S.SEEDS]
                cells.append(f"{st.mean(xs):.4f} ({' / '.join(f'{x:.4f}' for x in xs)})")
            L.append(f'| {D.NAMES[m]} | ' + ' | '.join(cells) + f" | {S.cmean('ett', g, metric):.5f} |")
        L.append('')
    L += ['## dhtau runs: energy, best epoch, run time (per cell, seeds 42 / 7 / 2026)', '',
          '| cell | energy uJ (syops) | best epoch | epochs run | run time s |', '|---|---|---|---|---|']
    for ds, pl in S.ETT_CELLS:
        rs = [G['dht'][(ds, pl, s)] for s in S.SEEDS]
        en = ' / '.join('%.3f' % float(d['syn_energy_uJ']) for d in rs)
        be = ' / '.join(d['best_epoch_val_epochs'].split(':')[0] for d in rs)
        ep = ' / '.join(d['best_epoch_val_epochs'].split(':')[2] for d in rs)
        ts = ' / '.join(d['time_s'] for d in rs)
        L.append(f'| {ds} H{pl} | {en} | {be} | {ep} | {ts} |')
    out = os.path.join(HERE, 'results', 'flif-v1-dhtau-cells.md')
    open(out, 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
