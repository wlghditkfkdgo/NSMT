"""MODI 2026-12-23 (qa30; coordinator decision 3 on Codex BD P3-3): the SHD order-free feature baseline, REPORT ONLY (no verdict).

Features per sample (from the same npz and the same split as train_shd_qa30.py; nothing tuned):
  total spike count (1), spike count per channel (700), time centroid of the spikes in bins (1), duration = last - first active bin
  + 1 (1), last active bin (1); an empty sample gets centroid / first / last = 0 and duration 0.
  None of them reads the order of the frames beyond these summary statistics.
Classifier: StandardScaler fitted on the training set only (7,329 = official train without speaker 9), then multinomial logistic
regression, C = 1.0 fixed, lbfgs, max_iter 5000, tol 1e-4 (deterministic; no selection, so the validation speaker 9 is reported
only). Test = the official 2,264, scored once: accuracy, macro-F1, the subsets of train_shd_qa30.py (speakers 4 / 5, training
speakers, speaker 9) and speakers 4 and 5 alone.
--smoke: fit on the first 1,000 training samples, score the validation speaker only (implementation gate before registration; no
test prediction is made). CPU only.
usage (classification folder): python shd_feature_baseline_qa30.py --out <results dir> --sha <sha> [--smoke]
"""
import argparse
import hashlib
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NPZ = os.path.join(HERE, 'dataset', 'shd', 'shd_bin10ms_1s.npz')
NPZ_SHA = '91b2b096f0da3a27f7c56a67e1603444bb1b2d4c3099599f2bfb7c81d909bfc9'
VAL_SPK = 9
C_FIXED, MAX_ITER, TOL = 1.0, 5000, 1e-4


def stop(msg):
    raise SystemExit(f'STOP (qa30 feature baseline): {msg}')


def features(x):
    """x [n, 100, 700] counts -> [n, 704]"""
    x = x.astype(np.float64)
    per_ch = x.sum(1)                                     # [n, 700]
    per_t = x.sum(2)                                      # [n, 100]
    tot = per_t.sum(1)
    t = np.arange(x.shape[1], dtype=np.float64)
    cen = np.where(tot > 0, (per_t * t).sum(1) / np.maximum(tot, 1), 0.)
    act = per_t > 0
    first = np.where(act.any(1), act.argmax(1), 0).astype(np.float64)
    last = np.where(act.any(1), x.shape[1] - 1 - act[:, ::-1].argmax(1), 0).astype(np.float64)
    dur = np.where(act.any(1), last - first + 1, 0.)
    return np.column_stack([tot, per_ch, cen, dur, last])


def f1_macro(y, p, k=20):
    c = np.zeros((k, k), int)
    np.add.at(c, (y, p), 1)
    f = [0. if c[i, i] == 0 else 2 * c[i, i] / (2 * c[i, i] + c[:, i].sum() - c[i, i] + c[i, :].sum() - c[i, i]) for i in range(k)]
    return float(np.mean(f))


def main(argv=None):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.exceptions import ConvergenceWarning
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--sha', required=True)
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args(argv)
    t0 = time.time()
    outs = [os.path.join(a.out, f) for f in ('raw.txt', 'feature_test_probs.npz')]
    if not a.smoke and any(os.path.exists(f) for f in outs):          # exclusive: never overwrite a scored baseline
        stop(f'{a.out} already holds a result')
    h = hashlib.sha256(open(NPZ, 'rb').read()).hexdigest()
    if h != NPZ_SHA:
        stop(f'npz sha256 {h}')
    d = np.load(NPZ)
    xtr, ytr, ktr = d['x_train'], d['y_train'], d['spk_train']
    tr, va = np.where(ktr != VAL_SPK)[0], np.where(ktr == VAL_SPK)[0]
    if (len(tr), len(va)) != (7329, 827):
        stop(f'split {len(tr)} / {len(va)}')
    if a.smoke:
        tr = tr[:1000]
    ftr = features(xtr[tr]); fva = features(xtr[va])
    sc = StandardScaler().fit(ftr)
    clf = LogisticRegression(C=C_FIXED, max_iter=MAX_ITER, tol=TOL, solver='lbfgs')
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always', ConvergenceWarning)
        clf.fit(sc.transform(ftr), ytr[tr])
    conv = not any(issubclass(x.category, ConvergenceWarning) for x in w)
    pva = clf.predict(sc.transform(fva))
    val_acc = float((pva == ytr[va]).mean())
    os.makedirs(a.out, exist_ok=True)
    if a.smoke:
        print(f'SMOKE (validation only, 1,000 training samples; no test prediction) val_acc={val_acc:.6f} n_iter={int(clf.n_iter_[0])} '
              f'converged={int(conv)} features={ftr.shape[1]} time_s={time.time() - t0:.0f}')
        return
    xte, yte, kte = d['x_test'], d['y_test'], d['spk_test']
    P = clf.predict_proba(sc.transform(features(xte)))
    if P.shape != (2264, 20) or not np.isfinite(P).all():
        stop('test probabilities')
    p = P.argmax(1)
    sub = dict(unseen45=np.isin(kte, (4, 5)), seen_train=~np.isin(kte, (4, 5, VAL_SPK)), val_spk=kte == VAL_SPK,
               spk4=kte == 4, spk5=kte == 5)
    vals = dict(acc=f'{(p == yte).mean():.6f}', macro_f1=f'{f1_macro(yte, p):.6f}', n=str(len(yte)))
    for k, m in sub.items():
        vals[f'acc_{k}'] = f'{(p[m] == yte[m]).mean():.6f}'
        vals[f'n_{k}'] = str(int(m.sum()))
    line = ('RESULT exp=nsmt_flif_v1_shd_qa30_feat dataset=SHD model=logreg C=1.0 features=704 ' + ' '.join(f'{k}={v}' for k, v in vals.items())
            + f' val_acc={val_acc:.6f} n_iter={int(clf.n_iter_[0])} converged={int(conv)} time_s={time.time() - t0:.0f} sha={a.sha}')
    with open(outs[1], 'xb') as f:
        np.savez(f, P=P, Y=yte, units=np.arange(len(yte)))
    with open(outs[0], 'x') as f:
        f.write(line + '\n')
    print(line)


if __name__ == '__main__':
    main()
