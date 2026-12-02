"""fcwhy_report.py (2026-12-02, exp/f-lif-pop-v3; PROJECT_LOG 12-02 forecasting analysis; ANALYSIS ONLY): tables from fcwhy_linear.json
(48 runs) and the published rows of ett-full16-20261124/refs16.json (SpikF, NSMT, PatchTST). Seed means per cell, then means over the
4 horizons per dataset and over all 16 cells. Exit 2 if a cell does not have 3 seeds.
usage (from cinc_mixer_v1/): python -B results/check-fcwhy-20261202/fcwhy_report.py > results/check-fcwhy-20261202/fcwhy_report.txt
"""
import json
import os
import statistics as st
import sys

D = os.path.dirname(os.path.abspath(__file__))
R = os.path.dirname(D)
runs = json.load(open(os.path.join(D, 'fcwhy_linear.json')))['runs']
refs = json.load(open(os.path.join(R, 'ett-full16-20261124', 'refs16.json')))['models']
DS = ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2')
HS = ('96', '192', '336', '720')
cell = {}
for ds in DS:
    for h in HS:
        rs = [r for r in runs if r['ds'] == ds and r['pl'] == h]
        if len(rs) != 3:
            sys.exit(f'STOP: {ds} H{h}: {len(rs)} runs')
        g = lambda f: st.mean(f(r) for r in rs)
        cell[(ds, h)] = {
            'ours': (g(lambda r: r['model']['test_mse']), g(lambda r: r['model']['test_mae'])),
            'ours_train': (g(lambda r: r['model']['train_mse']), None),
            'ours_val': (g(lambda r: r['model']['val_mse']), None),
            'X': (g(lambda r: r['ridge']['X']['test_mse']), g(lambda r: r['ridge']['X']['test_mae'])),
            'F': (g(lambda r: r['ridge']['F']['test_mse']), g(lambda r: r['ridge']['F']['test_mae'])),
            'XF': (g(lambda r: r['ridge']['XF']['test_mse']), g(lambda r: r['ridge']['XF']['test_mae'])),
            'X336': (g(lambda r: r['X336']['test_mse']), g(lambda r: r['X336']['test_mae'])),
            'X_train': (g(lambda r: r['ridge']['X']['train_mse']), None),
            'X_val': (g(lambda r: r['ridge']['X']['val_mse']), None),
            'sur': (g(lambda r: r['surrogate']['test_mse']), g(lambda r: r['surrogate']['test_mae'])),
            'r2': (g(lambda r: r['surrogate']['test_r2']), None),
            'SpikF': tuple(refs['SpikF']['rows'][f'{ds} {h}']), 'NSMT': tuple(refs['NSMT']['rows'][f'{ds} {h}']),
            'PatchTST': tuple(refs['PatchTST']['rows'][f'{ds} {h}']),
        }
COLS = [('ours', 'ours (trained SNN)'), ('X', 'linear on input 96'), ('F', 'best linear head on our spikes'),
        ('XF', 'linear on input 96 + our spikes'), ('sur', 'linear surrogate of ours'), ('X336', 'linear on input 336'),
        ('SpikF', 'SpikF (paper)'), ('NSMT', 'NSMT (paper)'), ('PatchTST', 'PatchTST (paper)')]


def avg(keys, k, i):
    v = [cell[c][k][i] for c in keys]
    return st.mean(v) if None not in v else None


print('## test MSE / MAE, seed means; dataset rows = mean of 4 horizons\n')
print('| rows | ' + ' | '.join(n for _, n in COLS) + ' |')
print('|---|' + '---|' * len(COLS))
for name, keys in [(ds, [(ds, h) for h in HS]) for ds in DS] + [('16 cells', list(cell))]:
    print(f'| {name} | ' + ' | '.join(f'{avg(keys, k, 0):.4f} / {avg(keys, k, 1):.4f}' for k, _ in COLS) + ' |')
print('\n## per cell test MSE (ours / linear 96 / spikes / linear 96 + spikes / linear 336 / SpikF) and surrogate R^2\n')
print('| cell | ours | X | F | XF | X336 | SpikF | ours - X | XF vs X % | R^2 | train / val / test MSE ours | train / val / test MSE X |')
print('|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|---|')
for c in cell:
    v = cell[c]
    print(f'| {c[0]} H{c[1]} | {v["ours"][0]:.4f} | {v["X"][0]:.4f} | {v["F"][0]:.4f} | {v["XF"][0]:.4f} | {v["X336"][0]:.4f} | '
          f'{v["SpikF"][0]:.3f} | {v["ours"][0] - v["X"][0]:+.4f} | {100 * (v["XF"][0] / v["X"][0] - 1):+.2f} | {v["r2"][0]:.3f} | '
          f'{v["ours_train"][0]:.4f} / {v["ours_val"][0]:.4f} / {v["ours"][0]:.4f} | {v["X_train"][0]:.4f} / {v["X_val"][0]:.4f} / {v["X"][0]:.4f} |')
allc = list(cell)
print(f'\ncells where ours < linear 96 (MSE): {sum(cell[c]["ours"][0] < cell[c]["X"][0] for c in allc)} / 16; '
      f'MAE: {sum(cell[c]["ours"][1] < cell[c]["X"][1] for c in allc)} / 16')
print(f'cells where linear 336 < ours (MSE): {sum(cell[c]["X336"][0] < cell[c]["ours"][0] for c in allc)} / 16; '
      f'linear 336 < SpikF: {sum(cell[c]["X336"][0] < cell[c]["SpikF"][0] for c in allc)} / 16')
print(f'surrogate R^2 over 48 runs: median {st.median(r["surrogate"]["test_r2"] for r in runs):.3f}, '
      f'min {min(r["surrogate"]["test_r2"] for r in runs):.3f}, max {max(r["surrogate"]["test_r2"] for r in runs):.3f}')
al = json.load(open(os.path.join(D, 'fcwhy_linear.json')))['alphas']
edge = [(r['ds'], r['pl'], r['seed'], k) for r in runs for k in ('X', 'F', 'XF') if r['ridge'][k]['alpha'] == max(al)] + \
       [(r['ds'], r['pl'], r['seed'], 'X336') for r in runs if r['X336']['alpha'] == max(al)]
print(f'WARNING: alpha at the grid maximum {max(al)} for {len(edge)} fits: {edge[:8]}' if edge else f'no fit chose the grid maximum alpha {max(al)}')
print(f'ridge alpha chosen (X336): {sorted(set(r["X336"]["alpha"] for r in runs))}')
print(f'ridge alpha chosen (X / F / XF): {sorted(set(r["ridge"]["X"]["alpha"] for r in runs))} / '
      f'{sorted(set(r["ridge"]["F"]["alpha"] for r in runs))} / {sorted(set(r["ridge"]["XF"]["alpha"] for r in runs))}')
