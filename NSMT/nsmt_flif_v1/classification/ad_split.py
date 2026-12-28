"""MODI 2026-12-28 (qa38 / E40 part 2; pre-registered in docs/MODI_PROJECT_LOG.md): anomaly detection with a validation part that is not
trained on, and one score per time step.

What was wrong with the stored protocol (train_ad.py with data_provider): the validation windows were the last 20 % of a training file that
was trained on completely, the scaler was fitted on the whole training file, the F1 threshold used the training AND test scores, and with
step 1 a time step entered the metrics up to 100 times (once per window).

Here ('clean' split):
  - the training file is cut ONCE in file order: the first floor(0.8 n) rows are trained on, the rest is validation. No row is in both.
    SMD / MSL / SMAP concatenate the recordings of many machines / channels: file order = time order inside a recording only.
  - the scaler is fitted on the first part only and applied to the rest and to the test file.
  - windows (100 rows) are taken inside each part, step 100 for SMD and 1 elsewhere (as before); none crosses the cut.
  - a time step's score = the mean, over all windows that contain it, of the channel mean of the squared reconstruction error. When the
    windows leave rows at the end of an array, one more window ending at the last row is scored, so every row has a score.
  - DataGuard: a Python audit hook that refuses to open any file of the dataset folder but the listed ones. Training lists the training
    file only; the test files are opened by eval_ad_split.py, a separate process, after the weights are fixed.
'legacy' split (reproduction gate only): training = the whole training file, scaler on it, validation = its last 20 %.
"""
import hashlib
import os
import sys

import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
from sklearn.preprocessing import StandardScaler
from spikingjelly.clock_driven import functional
from torch.utils.data import DataLoader, Dataset

from ad_metrics import adjustment

WIN = 100
# rows of the files (training: read; test: from the stored window counts), step of the windows, anomaly ratio (% of steps flagged), channels
SPECS = {'SMD': dict(step=100, ar=0.5, n_train=708405, n_test=708420, c=38), 'MSL': dict(step=1, ar=1., n_train=58317, n_test=73729, c=55),
         'SMAP': dict(step=1, ar=1., n_train=135183, n_test=427617, c=25), 'PSM': dict(step=1, ar=1., n_train=132481, n_test=87841, c=25)}
TRAIN_FILE = {'SMD': 'SMD_train.npy', 'MSL': 'MSL_train.npy', 'SMAP': 'SMAP_train.npy', 'PSM': 'train.csv'}
TEST_FILES = {'SMD': ('SMD_test.npy', 'SMD_test_label.npy'), 'MSL': ('MSL_test.npy', 'MSL_test_label.npy'),
              'SMAP': ('SMAP_test.npy', 'SMAP_test_label.npy'), 'PSM': ('test.csv', 'test_label.csv')}


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def array_sha(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str((a.dtype.str, a.shape)).encode() + a.tobytes()).hexdigest()


class DataGuard:
    """refuses open() below `root` for every file that is not in `allowed`; lists what was opened. An audit hook cannot be removed: one per
    process (DataLoader workers are forked and inherit it)."""
    def __init__(self, root, allowed):
        self.root = os.path.realpath(root) + os.sep
        self.allowed = {os.path.realpath(p) for p in allowed}
        self.opened, self.refused = [], []
        if any(not p.startswith(self.root) for p in self.allowed):
            raise ValueError('DataGuard: an allowed file outside the root')
        sys.addaudithook(self._hook)

    def _hook(self, event, args):
        if event != 'open' or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        p = os.path.realpath(os.fsdecode(args[0]))
        if p.startswith(self.root):
            if p not in self.allowed:
                self.refused.append(p)
                raise PermissionError(f'DataGuard: {p} is not open to this process')
            if p not in self.opened:
                self.opened.append(p)


def read_values(path):
    """the feature matrix of a data file, as data_provider/data_loader.py reads it (csv: without the time column, NaN -> 0)."""
    if path.endswith('.csv'):
        import pandas as pd
        return np.nan_to_num(pd.read_csv(path).values[:, 1:])
    return np.load(path)


def same_times(a, b):
    """two time columns, as numbers (1 and 1.0 are the same time) or, when they are not numbers, as text."""
    try:
        return bool(np.array_equal(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)))
    except (TypeError, ValueError):
        return [str(t).strip() for t in a] == [str(t).strip() for t in b]


def read_train(root, ds):
    x = read_values(os.path.join(root, TRAIN_FILE[ds]))
    if x.shape != (SPECS[ds]['n_train'], SPECS[ds]['c']):
        raise ValueError(f'{ds}: training file {x.shape}')
    return x


def read_test(root, ds):
    """-> test features, labels (row i of the label file belongs to row i of the test file), True when the two time columns are equal (csv; None
    for npy files, which have none). Different time columns are an error: nothing is scored."""
    fx, fy = (os.path.join(root, f) for f in TEST_FILES[ds])
    x, same_time = read_values(fx), None                               # (npy files have no time column: rows only)
    if fy.endswith('.csv'):
        import pandas as pd
        lab = pd.read_csv(fy)
        y = lab.values[:, 1:]
        same_time = same_times(pd.read_csv(fx, usecols=[0]).iloc[:, 0], lab.iloc[:, 0])
        if not same_time:
            raise ValueError(f'{ds}: the time columns of the test file and of the label file differ')
    else:
        y = np.load(fy)
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if x.shape != (SPECS[ds]['n_test'], SPECS[ds]['c']) or y.shape != (len(x),):
        raise ValueError(f'{ds}: test file {x.shape}, labels {y.shape}')
    if not np.isin(y, (0., 1.)).all() or y.min() == y.max():
        raise ValueError(f'{ds}: labels must be 0 / 1 with both present')
    return x, y.astype(np.int8), same_time


def cut_row(n):
    return n * 4 // 5


def split(x, mode='clean'):
    """-> dict(fit, train, val: arrays (scaled), scaler, cut)."""
    cut = cut_row(len(x))
    sc = StandardScaler()
    if mode == 'clean':
        sc.fit(x[:cut])
        tr, va = sc.transform(x[:cut]), sc.transform(x[cut:])
    elif mode == 'legacy':                                             # data_loader.py: everything is trained on; validation = its last 20 %
        sc.fit(x)
        tr = sc.transform(x)
        va = tr[int(len(tr) * 0.8):]
    else:
        raise ValueError(mode)
    return dict(train=tr, val=va, scaler=sc, cut=cut)


def starts(n, step, tail, win=WIN):
    """first rows of the windows of an array of n rows; tail: one more window ending at the last row when rows are left over."""
    s = np.arange(0, n - win + 1, step, dtype=np.int64)
    if len(s) == 0:
        raise ValueError(f'{n} rows: no window')
    if tail and s[-1] != n - win:
        s = np.append(s, n - win)
    return s


def cover_counts(n, s, win=WIN):
    """windows per row, from the window starts alone (difference array; independent of the scoring loop)."""
    d = np.zeros(n + 1, dtype=np.int64)
    np.add.at(d, s, 1)
    np.add.at(d, np.asarray(s) + win, -1)
    return np.cumsum(d)[:n]


def index_report(n, cut, step, win=WIN):
    """rows of the training file reached by training and validation windows ('clean' split)."""
    a, b = np.zeros(n, bool), np.zeros(n, bool)
    st, sv = starts(cut, step, False), starts(n - cut, step, False)
    a[:cut] = cover_counts(cut, st) > 0
    b[cut:] = cover_counts(n - cut, sv) > 0
    vt = cover_counts(n - cut, starts(n - cut, step, True))
    return dict(rows=n, cut=cut, train_windows=len(st), val_windows=len(sv), train_rows=int(a.sum()), val_rows=int(b.sum()),
                rows_in_both=int((a & b).sum()), train_last_row=int(np.flatnonzero(a)[-1]), val_first_row=int(np.flatnonzero(b)[0]),
                val_rows_scored=int((vt > 0).sum()))


class Windows(Dataset):
    """(window [win, C] float32, its first row)."""
    def __init__(self, x, s, win=WIN):
        self.x, self.s, self.win = x, np.asarray(s, dtype=np.int64), win

    def __len__(self):
        return len(self.s)

    def __getitem__(self, i):
        a = int(self.s[i])
        return np.float32(self.x[a:a + self.win]), a


def loader(x, s, bs, workers, shuffle):
    return DataLoader(Windows(x, s), batch_size=bs, shuffle=shuffle, num_workers=workers, drop_last=False)


@torch.no_grad()
def point_scores(model, x, step, bs, workers, device, tail=True):
    """-> (score per row (mean over its windows), windows per row). Rows are placed by the window's own first row, not by loader order."""
    model.eval(); model.train_mode = 'testing'
    functional.reset_net(model)
    s = starts(len(x), step, tail)
    tot, cnt = np.zeros(len(x), dtype=np.float64), np.zeros(len(x), dtype=np.int64)
    off = np.arange(WIN, dtype=np.int64)[None]
    for xb, a in loader(x, s, bs, workers, False):
        xb = xb.float().to(device)
        e = ((xb - model(xb)) ** 2).mean(-1).float().cpu().numpy().astype(np.float64)   # [B, win]
        functional.reset_net(model)
        i = (a.numpy()[:, None] + off).ravel()
        np.add.at(tot, i, e.ravel())
        np.add.at(cnt, i, 1)
    if not np.array_equal(cnt, cover_counts(len(x), s)):
        raise RuntimeError('point_scores: windows per row differ from the count of the window starts')
    if tail and cnt.min() < 1:
        raise RuntimeError('point_scores: a row without a score')
    with np.errstate(invalid='ignore', divide='ignore'):
        out = tot / cnt
    if not np.isfinite(out[cnt > 0]).all():
        raise RuntimeError('point_scores: non-finite score')
    return out, cnt


def adjust_segments(y, p):
    """point adjustment by labelled segments: every run of label 1 with at least one flagged step is flagged completely. (ad_metrics.adjustment,
    the published helper, walks back with range(i, 0, -1) and so leaves row 0 out when a segment starts there; it is kept as it is for the stored
    results and not used here. The two differ in row 0 only.)"""
    y, q = np.asarray(y).astype(bool), np.asarray(p).astype(bool).copy()
    if y.shape != q.shape or y.ndim != 1:
        raise ValueError('adjust_segments: two 1-D arrays of one length')
    d = np.diff(np.concatenate([[0], y.astype(np.int8), [0]]))
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        if q[a:b].any():
            q[a:b] = True
    return q.astype(int)


def confusion(y, p):
    y, p = np.asarray(y).astype(bool), np.asarray(p).astype(bool)
    return dict(tp=int((y & p).sum()), fp=int((~y & p).sum()), fn=int((y & ~p).sum()), tn=int((~y & ~p).sum()))


def prf(y, p, pre):
    a, b, f, _ = precision_recall_fscore_support(np.asarray(y).astype(int), np.asarray(p).astype(int), average='binary', zero_division=0)
    return {f'{pre}_p': float(a), f'{pre}_r': float(b), f'{pre}_f1': float(f)} | {f'{pre}_{k}': v for k, v in confusion(y, p).items()}


def point_metrics(val_score, test_score, y, ar):
    """AP / ROC-AUC on the test rows; the threshold = the (100 - ar) percentile of the VALIDATION rows' scores; F1 without and with point
    adjustment (adjust_segments: one flagged step marks its whole labelled segment)."""
    v, s, y = np.asarray(val_score, np.float64), np.asarray(test_score, np.float64), np.asarray(y).astype(int)
    if v.ndim != 1 or s.shape != y.shape or s.ndim != 1 or not (np.isfinite(v).all() and np.isfinite(s).all()):
        raise ValueError('scores: 1-D, finite, one per label')
    thr = float(np.percentile(v, 100 - ar))
    p = (s > thr).astype(int)
    q = adjust_segments(y, p)
    old = np.asarray(adjustment(y.copy(), p.copy())[1])               # the published helper: may differ in row 0 only
    if not np.array_equal(old[1:], q[1:]):
        raise RuntimeError('point adjustment: the two implementations differ outside row 0')
    return dict(ap=float(average_precision_score(y, s)), auroc=float(roc_auc_score(y, s)), thr_val=thr,
                val_flagged=float((v > thr).mean()), test_flagged=float(p.mean()), **prf(y, p, 'raw'), **prf(y, q, 'pa'),
                pa_row0_differs=int(old[0] != q[0]), n_points=int(y.size), n_anomaly=int(y.sum()), anomaly_frac=float(y.mean()))


def neo_steps_hook(model):
    """records the number of time steps every Neocortex neuron runs per call: the token count when the state is carried, 1 when it is reset at
    every patch. -> (set to read / clear, handles)."""
    from energy import FiringRateRecorder
    seen, handles = set(), []
    for name, m in model.inner.named_modules():
        if name.startswith(('encoding_neo', 'time_block')) and isinstance(m, FiringRateRecorder.TYPES):
            handles.append(m.register_forward_hook(lambda mod, i, o: seen.add(int((o[0] if isinstance(o, tuple) else o).shape[0]))))
    return seen, handles
