"""MODI 2026-12-02 (pre-registered report item of the nswap batch: "cell별 표 (seed 42, 7, 2026 순서), energy 배율, best epoch, run 시간"):
per-cell tables of the model set summarize_nswap.load picks (same fail-closed checks). ETT: test MSE / MAE per cell (mean of 3 seeds, then
the seeds 42 / 7 / 2026), energy (syops, uJ), best epoch and run time; MIT-BIH: macro-F1 per seed, class S / V F1, energy, run time.
Writes results/flif-v1-nswap-cells.md.  usage (forecasting folder): python cells_nswap.py
"""
import os
import statistics as st

import summarize_nswap as S

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = [('dh', 'p32'), ('tl', 'p32'), ('pop', 'p32'), ('sf', 'p32')] + [(m, p) for p in ('8/4', '16/8') for m in ('sel', 'q1', 'pop', 'sf')]


def main():
    M, sha = S.load(os.path.dirname(HERE))
    L = [f'# nswap per-cell tables (code {sha}; pop LIF (나) / Spikformer(DE) p32 = stored runs flif-v1-ett-m1, flif-v1-mitbih-rd / -r1)', '']
    for metric in ('mse', 'mae'):
        L += [f'## ETT test {metric.upper()} per cell: mean (seeds 42 / 7 / 2026)', '',
              '| model | point | ' + ' | '.join(f'{ds} H{pl}' for ds, pl in S.ETT_CELLS) + ' | 4-cell mean |', '|---|---|' + '---|' * 5]
        for m, p in ORDER:
            g = M[('ett', m, p)]
            cells = []
            for ds, pl in S.ETT_CELLS:
                xs = [float(g[(ds, pl, s)][metric]) for s in S.SEEDS]
                cells.append(f"{st.mean(xs):.4f} ({' / '.join(f'{x:.4f}' for x in xs)})")
            L.append(f'| {S.NAMES[m]} | {p} | ' + ' | '.join(cells) + f" | {S.cmean('ett', g, metric):.5f} |")
        L.append('')
    L += ['## ETT energy, best epoch, run time (mean over the 12 runs)', '',
          '| model | point | energy uJ (syops) | x pop LIF (나) p32 | best epoch (min-max) | run time s (min-max) |', '|---|---|---|---|---|---|']
    e0 = S.cmean('ett', M[('ett', 'pop', 'p32')], 'syn_energy_uJ')
    for m, p in ORDER:
        g = M[('ett', m, p)]
        be = [int(d['best_epoch_val_epochs'].split(':')[0]) for d in g.values()]
        ts = [float(d['time_s']) for d in g.values()]
        e = S.cmean('ett', g, 'syn_energy_uJ')
        L.append(f'| {S.NAMES[m]} | {p} | {e:.3f} | {e / e0:.2f} | {st.mean(be):.1f} ({min(be)}-{max(be)}) | {st.mean(ts):.0f} ({min(ts):.0f}-{max(ts):.0f}) |')
    L += ['', '## MIT-BIH (seeds 42 / 7 / 2026)', '',
          '| model | point | macro-F1 % mean | per seed | F1 class S (1) | F1 class V (2) | energy uJ | x pop LIF (나) p32 | run time s |',
          '|---|---|---|---|---|---|---|---|---|']
    e0 = S.cmean('mit', M[('mit', 'pop', 'p32')], 'syn_energy_uJ')
    for m, p in ORDER:
        g = M[('mit', m, p)]
        f = [100 * float(g[(s,)]['f1']) for s in S.SEEDS]
        f1s = [100 * float(g[(s,)]['f1_1']) for s in S.SEEDS]; f2 = [100 * float(g[(s,)]['f1_2']) for s in S.SEEDS]
        ts = [float(g[(s,)]['time_s']) for s in S.SEEDS]
        e = S.cmean('mit', g, 'syn_energy_uJ')
        L.append(f"| {S.NAMES[m]} | {p} | {st.mean(f):.2f} | {' / '.join(f'{x:.2f}' for x in f)} | {st.mean(f1s):.2f} | {st.mean(f2):.2f} | "
                 f"{e:.3f} | {e / e0:.2f} | {st.mean(ts):.0f} |")
    # POST HOC (not pre-registered; written after the summary was read, 12-02 ~10:55): pop LIF (나) and f-LIF q = 1 against
    # Spikformer(DE) at the same patch point, with summarize_nswap.compare (same rules). Report only; no decision.
    L += ['', '## POST HOC (not pre-registered): Neocortex models vs Spikformer(DE) at the same patch point (same rules, report only)', '']
    for task in ('ett', 'mit'):
        for name, A, B in ([('pop LIF (나) - Spikformer(DE)', ('pop', p), ('sf', p)) for p in ('p32', '16/8', '8/4')]
                           + [('f-LIF q = 1 - Spikformer(DE)', ('q1', p), ('sf', p)) for p in ('16/8', '8/4')]
                           + [('pop LIF (나) 16/8 - Spikformer(DE) p32', ('pop', '16/8'), ('sf', 'p32'))]):
            c = S.compare(task, M[(task,) + A], M[(task,) + B])
            L.append(f"- {'ETT' if task == 'ett' else 'MIT-BIH'} {name} ({A[1]} vs {B[1]}): {S.fmt(task, c)}")
    out = os.path.join(HERE, 'results', 'flif-v1-nswap-cells.md')
    open(out, 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
