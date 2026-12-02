"""train_mse_count.py (2026-12-02, PROJECT_LOG 12-02 correction; no training): from results/check-fcwhy-20261202/fcwhy_linear.json,
count runs where the validation-chosen ridge head on our spikes (F) has a lower TRAIN MSE than the trained head, and lower test MSE / MAE."""
import json, os, statistics as st
R = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'check-fcwhy-20261202', 'fcwhy_linear.json')))['runs']
print(f'runs {len(R)} | ridge F train MSE < trained head: {sum(r["ridge"]["F"]["train_mse"] < r["model"]["train_mse"] for r in R)} | '
      f'test MSE lower: {sum(r["ridge"]["F"]["test_mse"] < r["model"]["test_mse"] for r in R)} | test MAE lower: {sum(r["ridge"]["F"]["test_mae"] < r["model"]["test_mae"] for r in R)}')
for ds in ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2'):
    x = [r for r in R if r['ds'] == ds]
    print(f'{ds}: train MSE median trained {st.median(r["model"]["train_mse"] for r in x):.4f} / ridge F {st.median(r["ridge"]["F"]["train_mse"] for r in x):.4f}, '
          f'ridge lower {sum(r["ridge"]["F"]["train_mse"] < r["model"]["train_mse"] for r in x)} / 12')
