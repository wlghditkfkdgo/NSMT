"""hreg_posthoc.py (2026-12-02; REPORT ONLY, after the pre-registered judgment): for every refit arm applied to all 4 datasets (a choice
the validation did NOT make), counts of runs with lower test MSE / MAE than keep, the J2-style R, and the 11-24 margins against SpikF.
Also P4 of the pre-registration (arms 3 and 10 lower test MSE than keep in most runs)."""
import json, os
D = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(D, 'hreg_refit.json'))); runs = d['runs']
refs = json.load(open(os.path.join(os.path.dirname(D), 'ett-full16-20261124', 'refs16.json')))['models']['SpikF']['rows']
cells = sorted(set((r['ds'], r['pl']) for r in runs))
sm = sum(refs[f'{c[0]} {c[1]}'][0] for c in cells) / 16; sa = sum(refs[f'{c[0]} {c[1]}'][1] for c in cells) / 16
print('| arm (all datasets) | runs lower MSE / MAE (of 48) | MSE R % | MAE R % | 16-cell MSE / MAE | margin vs SpikF MSE / MAE | 11-24 SpikF row |')
print('|---|---|--:|--:|---|---|---|')
for arm in d['arms'][1:]:
    lm = sum(r['arms'][arm]['test_mse'] < r['arms']['keep']['test_mse'] for r in runs)
    la = sum(r['arms'][arm]['test_mae'] < r['arms']['keep']['test_mae'] for r in runs)
    def R(f):
        return sum(sum(100 * (r['arms'][arm][f] - r['arms']['keep'][f]) / r['arms']['keep'][f] for r in runs if (r['ds'], r['pl']) == c) / 3 for c in cells) / 16
    m = sum(sum(r['arms'][arm]['test_mse'] for r in runs if (r['ds'], r['pl']) == c) / 3 for c in cells) / 16
    a = sum(sum(r['arms'][arm]['test_mae'] for r in runs if (r['ds'], r['pl']) == c) / 3 for c in cells) / 16
    ok = (sm - m) >= 0.001 - 1e-12 and (sa - a) >= 0.001 - 1e-12
    print(f'| {arm} | {lm} / {la} | {R("test_mse"):+.3f} | {R("test_mae"):+.3f} | {m:.5f} / {a:.5f} | {sm - m:+.5f} / {sa - a:+.5f} | {"would pass" if ok else "no"} |')
for arm in ('3', '10'):
    print(f'arm {arm}: validation MAE lower than keep in {sum(r["arms"][arm]["val_mae"] < r["arms"]["keep"]["val_mae"] for r in runs)} / 48 runs; '
          f'best epoch median {sorted(r["arms"][arm]["best_epoch"] for r in runs)[24]}, head RMS keep / arm median '
          f'{sorted(r["arms"]["keep"]["head_rms"] for r in runs)[24]:.4f} / {sorted(r["arms"][arm]["head_rms"] for r in runs)[24]:.4f}')
