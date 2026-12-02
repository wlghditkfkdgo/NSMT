"""MODI 2026-12-02 (AD batch, reference row; no model): the metrics of uniform random scores under the same protocol as train_ad.py
(ad_metrics.py, NSMT / TSLib): test labels in test-loader order (concatenated windows), as many random train scores as train_ad.py
scores (train windows x window length), threshold = (100 - anomaly ratio) percentile of both. 5 draws (numpy default_rng(0..4)) per
dataset; mean and standard deviation. Point-adjusted F1 is known to be high for random scores (one hit per labelled segment marks the
whole segment); AUC-PR of random scores = the anomaly share of the test points.
Writes results/flif-v1-ad-random.{md,json}.  usage (anomaly_detection folder): python ad_random_baseline.py
"""
import json
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'classification'))
sys.path.append(os.path.join(HERE, '..', 'forecasting'))
from ad_metrics import ad_metrics                                    # noqa: E402
from data_provider.data_factory import data_provider                 # noqa: E402

DATA_ROOT = os.path.join(HERE, '..', '..', 'anomaly_detection', 'dataset')
AR = {'SMD': 0.5, 'MSL': 1.0, 'SMAP': 1.0, 'PSM': 1.0}                 # as scripts/run_ad_dual.sh
KEYS = ('aucpr', 'aucroc', 'raw_f1', 'pa_p', 'pa_r', 'pa_f1')


def labels(ds, flag):
    a = types.SimpleNamespace(data=ds, task_name='anomaly_detection', root_path=os.path.join(DATA_ROOT, ds), seq_len=100,
                              batch_size=512, num_workers=0, embed='timeF', freq='h')
    dset, dl = data_provider(a, flag)
    if flag == 'train':
        return len(dset) * 100
    return np.concatenate([y.reshape(-1).numpy().astype(np.int8) for _, y in dl])


def main():
    out = {}
    for ds in AR:
        gt = labels(ds, 'test')
        n_tr = labels(ds, 'train')
        rows = []
        for i in range(5):
            rng = np.random.default_rng(i)
            rows.append(ad_metrics(rng.random(n_tr), rng.random(gt.size), gt, AR[ds]))
        out[ds] = {k: dict(mean=float(np.mean([r[k] for r in rows])), sd=float(np.std([r[k] for r in rows], ddof=1)))
                   for k in KEYS}
        out[ds]['n_test_points'], out[ds]['anomaly_frac'], out[ds]['n_train_points'] = int(gt.size), float(gt.mean()), int(n_tr)
        print(ds, {k: round(out[ds][k]['mean'], 4) for k in KEYS}, flush=True)
    json.dump(out, open(os.path.join(HERE, 'results', 'flif-v1-ad-random.json'), 'w'), indent=1)
    L = ['# AD reference: uniform random scores (5 draws, mean ± sd; same protocol and metric code as train_ad.py)', '',
         '| dataset | test points | anomaly share | AUC-PR | AUC-ROC | raw F1 | PA P | PA R | PA F1 |', '|---|---|---|---|---|---|---|---|---|']
    for ds, r in out.items():
        L.append(f"| {ds} | {r['n_test_points']} | {r['anomaly_frac']:.4f} | " +
                 ' | '.join(f"{100 * r[k]['mean']:.2f} ± {100 * r[k]['sd']:.2f}" for k in KEYS) + ' |')
    L += ['', 'Values in %. Point-adjusted (PA) scores mark a whole labelled segment once one of its points is above the threshold.']
    open(os.path.join(HERE, 'results', 'flif-v1-ad-random.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
