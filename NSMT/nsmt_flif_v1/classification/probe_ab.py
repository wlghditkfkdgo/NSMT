"""MODI 2026-12-11 (user 12-11 "## 정해 주실 것 ... 2. (a)와 (b) 진행 후 뚜렷한 결과가 안보인다면 (c) 진행", on the 12-10 request 3
"accumulation aux를 probe로 쓰는 ablation이 주장을 뒷받침하나"; pre-registered in docs/MODI_PROJECT_LOG.md 2026-12-11): two
add-ons to the frozen-state recall probe of probe_recall.py (ordctl, logged 2026-12-10 04:38). No training.

Model: pop LIF (나), final recipe (rd_pop_lif_memd, head wd 10, head dropout 0.1, patch 8 / stride 4, input 96 = 24 tokens),
ETTh1 / ETTm1 x H96 / H720 x seeds 42 / 7 / 2026 (the 12 F rows of order_eval_ordctl.runs()). Probe = probe_recall.py unchanged:
ridge from the Neocortex output at token t (the memd readout = the attention query the hippocampus receives) to the raw token
t - d, fitted on 2048 training windows, R^2 on 2048 test windows, every channel a separate series.

(a) untrained-weights control: the same network, built from the same seed exactly as train_forecast.main builds it (verified
    against the runner's real initial state by check_probe_ab_init.py), never trained.
      init     (main)   the initial weights; every BatchNorm's running statistics re-estimated on the 2048 fit windows (cumulative
                        average in train mode, no gradient, parameters checked unchanged) = what the layers see at training step 0
      initmem  (main)   init with the Neocortex run token by token (neo_memoryless: no state carried between tokens)
      initraw  (report) the initial weights with the default BatchNorm statistics (mean 0, variance 1)
      F, Fmemoff        the trained model, recomputed here (checked against the stored ordctl probe rows, |diff| <= 1e-4)
    readings over the 12 runs at lags d = 2, 3, 4 (d >= 2: no patch overlap), "shown" = mean >= 0.05 and > 0 in >= 10 / 12
    (the ordctl rule):
      a1  L(d)        = R2_F(d) - R2_init(d)          training enlarges what the state holds about token t - d
      a2  Kinit(d)    = R2_init(d) - R2_initmem(d)    the untrained dynamics already carry token t - d
      report: R2_init(d) - R2_input(d), initraw, the untrained model's test MSE, every lag.
(b) amnesic probe on the trained model: remove from the query (at every token, test time only) the k directions that carry the
    most linear information about the past tokens, and compare with removing k random directions of the same space.
      space: the state features standardised with the fit-set mean / sd over all tokens (constant features pass unchanged), then
      whitened with (cov + 1e-2 I)^-1/2, so every direction holds the same variance. Directions: the top-k left singular vectors of
      the whitened cross-covariance between the state at t and the raw token t - d, d = 2, 3, 4 side by side (rank <= 24).
      Removal (LEACE form, Belrose et al. 2023, rank-limited): z' = z - z Wh U U^T Whi, x' = mean + sd * z'.
      controls: 5 random orthonormal k-dim subspaces of the same whitened space (numpy default_rng(r), r = 0..4); report: the
      top-k directions for the current token (d = 0; k <= 8 only).
      k = 8 (main; = one token of 8 values), k = 4 and 16 (report).
      (A first design took the top singular vectors of the ridge weights in the standardised space; its smoke on ETTh1 H96 seed 42
      removed only 5.5 % of the variance and left the refitted probe reading most of the past, so it was replaced before
      registration; disclosed in the log.)
      readings per run: A = MSE_removed / MSE_normal - 1, Rn = mean over the 5 random subspaces of the same, G = A - Rn;
      b1 "the model uses what the probe reads" shown if mean G >= +1 % and G > 0 in >= 8 / 12; "opposite" if mean G <= -1 % and
      G < 0 in >= 8 / 12; else "not shown". MAE the same (report).
      check (fail closed): after the removal a refitted probe reads less at d = 2..4 (mean R^2 lower than before); the k = 0
      removal reproduces the normal MSE (relative 1e-5).
Trigger for (c) (input 336 / MIT-BIH extension), fixed before launch: (c) is designed and pre-registered if (a) shows neither a1
nor a2 at d = 2, or (b) b1 at k = 8 is "not shown".
Checks (fail closed): the normal test MSE / MAE of the rebuilt trained model reproduces the RESULT row (2e-6); 24 tokens; the
memoryless switch changes the state; every R^2 / metric finite; the model is restored afterwards (normal metric again identical);
complete, unique rows.
usage (classification folder): python probe_ab.py --part a|b --shard i/k | --part a|b --summarize | --part a|b --smoke
Rows: forecasting/results/flif-v1-ett-probeinit/ (a), flif-v1-ett-probeamn/ (b), shard<i>of<k>.jsonl; summaries
forecasting/results/flif-v1-ett-probeinit.{md,json}, flif-v1-ett-probeamn.{md,json}.
"""
import argparse
import json
import math
import os
import sys
import time
from types import SimpleNamespace as NS

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import order_eval_p32 as OE  # noqa: E402
import order_eval_ordctl as OC  # noqa: E402
import probe_recall as PR  # noqa: E402
from spikingjelly.clock_driven import functional  # noqa: E402

OUT = {'a': os.path.join(OE.FC, 'flif-v1-ett-probeinit'), 'b': os.path.join(OE.FC, 'flif-v1-ett-probeamn')}
STORED = os.path.join(OE.FC, 'flif-v1-ett-ordctl-probe')
MAIN = (2, 3, 4)
SHOWN, NEED = 0.05, 10
KS = (8, 4, 16)
NRAND = 5
USE, USE_NEED = 0.01, 8
TOL_STORED = 1e-4


# ---------------------------------------------------------------------------------------------------------------- shared
def runs_f():
    """the 12 F rows (model, ds, pl, seed, RESULT dict) of order_eval_ordctl.runs()."""
    out = [x for x in OC.runs() if x[0] == 'F']
    if len(out) != 12:
        raise RuntimeError(f'{len(out)} F rows (want 12)')
    return out


def check_trained(m, body, a, d, key):
    if int(body.num_patches) != 24 or int(a.patch_size) != 8 or int(a.ssa_pe) != 0:
        raise RuntimeError(f'{key}: {body.num_patches} tokens, patch {a.patch_size}, ssa_pe {a.ssa_pe}')
    if bool(getattr(body, 'neo_memoryless', False)):
        raise RuntimeError(f'{key}: memoryless model')
    v0, mae0 = OE.evaluate(m, a)
    if not (abs(v0 - float(d['mse'])) <= 2e-6 and abs(mae0 - float(d['mae'])) <= 2e-6):
        raise RuntimeError(f'{key}: normal mse {v0:.6f} / mae {mae0:.6f} != logged {d["mse"]} / {d["mae"]}')
    return v0, mae0


def split_sizes(a):
    from train_forecast import data_args
    from data_provider.data_factory import data_provider
    return len(data_provider(data_args(a, a), 'train')[0]), len(data_provider(data_args(a, a), 'test')[0])


def states(m, body, a, fi, ti, memoff=False):
    body.neo_memoryless = bool(memoff)
    try:
        tf, ff, _ = PR.collect(m, body, a, 'train', fi)
        tt, ft, _ = PR.collect(m, body, a, 'test', ti)
    finally:
        body.neo_memoryless = False
    return tf, ff, tt, ft


def finite(xs, where):
    for k, v in xs.items():
        if not math.isfinite(v):
            raise RuntimeError(f'{where}: non-finite value at {k}')


# ------------------------------------------------------------------------------------------------------------ part (a)
def build_init(d):
    """the untrained network of the run folder d: set_random_seed(seed) and the constructor, as train_forecast.main does
    (data providers do not draw from the torch RNG; check_probe_ab_init.py compares with the runner's real initial state)."""
    from load_model import LOAD_MODEL
    from forecast_wrap import Forecaster
    from config import set_random_seed
    cfg = torch.load(os.path.join(d, 'model_state', 'config.pt'), map_location='cpu')
    a = NS(**dict(cfg, device='cuda'))
    if getattr(a, 'fc_head', 'flat') != 'flat' or abs(float(getattr(a, 'head_dropout', 0.)) - 0.1) > 1e-12 or float(getattr(a, 'head_wd', 0.)) != 10.:
        raise RuntimeError(f'{d}: not the recipe')
    det0 = torch.are_deterministic_algorithms_enabled()
    set_random_seed(int(a.seed))                  # also switches deterministic algorithms on (training sets CUBLAS before CUDA);
    torch.use_deterministic_algorithms(det0)      # the constructor runs on the CPU, so the switch is restored right away
    body = LOAD_MODEL[a.model](a, True)
    m = Forecaster(body, a.embed_dim, a.pred_len, bias=a.bias, head_kind='flat', head_dim=getattr(a, 'fc_head_dim', 8),
                   seq_len=a.seq_len, head_dropout=float(a.head_dropout))
    state0 = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    m = m.cuda().eval()
    m.train_mode = 'testing'
    return m, body, a, state0


@torch.no_grad()
def calibrate_bn(m, a, idx):
    """every BatchNorm's running mean / var re-estimated on the training windows idx (cumulative average, train mode, no
    gradient); parameters must stay identical. Returns the number of BatchNorm layers."""
    from train_forecast import data_args
    from data_provider.data_factory import data_provider
    ds = data_provider(data_args(a, a), 'train')[0]
    bns = [x for x in m.modules() if isinstance(x, torch.nn.modules.batchnorm._BatchNorm)]
    if not bns:
        raise RuntimeError('no BatchNorm layer')
    p0 = {k: v.detach().clone() for k, v in m.named_parameters()}
    mom = [x.momentum for x in bns]
    for x in bns:
        x.reset_running_stats()
        x.momentum = None
    m.train()
    m.train_mode = 'testing'
    try:
        functional.reset_net(m)
        for s in range(0, len(idx), PR.BATCH):
            x = torch.stack([torch.as_tensor(np.asarray(ds[int(i)][0])) for i in idx[s:s + PR.BATCH]]).float().cuda()
            m(x)
            functional.reset_net(m)
    finally:
        for x, mo in zip(bns, mom):
            x.momentum = mo
        m.eval()
        m.train_mode = 'testing'
    for k, v in m.named_parameters():
        if not torch.equal(v, p0[k]):
            raise RuntimeError(f'BatchNorm calibration changed parameter {k}')
    if any(int(x.num_batches_tracked) == 0 for x in bns):
        raise RuntimeError('a BatchNorm layer saw no batch')
    return len(bns)


def stored_rows():
    rows = {}
    for fn in sorted(os.listdir(STORED)):
        if fn.endswith('.jsonl'):
            for ln in open(os.path.join(STORED, fn)):
                r = json.loads(ln)
                if r['model'] == 'F':
                    rows[(r['ds'], r['pl'], r['seed'])] = r
    if len(rows) != 12:
        raise RuntimeError(f'stored ordctl probe: {len(rows)} F rows')
    return rows


def run_a(ds, pl, seed, d, stored):
    t0 = time.time()
    key = f'a {ds} {pl} {seed}'
    m, body, a = OC.build(d['dir'])
    v0, mae0 = check_trained(m, body, a, d, key)
    fi, ti = PR.indices(*split_sizes(a))
    row = dict(ds=ds, pl=pl, seed=seed, normal=v0, normal_mae=mae0, sha=d.get('sha'), r2={})
    tf, ff, tt, ft = states(m, body, a, fi, ti)
    row['r2']['F'] = PR.lag_r2(tf, ff, tt, ft)
    row['r2']['input'] = PR.lag_r2(tf, tf, tt, tt)
    tf2, ff2, tt2, ft2 = states(m, body, a, fi, ti, memoff=True)
    if np.allclose(ff2, ff):
        raise RuntimeError(f'{key}: memoff left the trained state unchanged')
    row['r2']['Fmemoff'] = PR.lag_r2(tf2, ff2, tt2, ft2)
    vb, mb = OE.evaluate(m, a)
    if vb != v0 or mb != mae0:
        raise RuntimeError(f'{key}: normal metric not restored')
    s = stored[(ds, pl, seed)]
    diff = max(abs(row['r2'][v][k] - s['r2'][v][k]) for v in ('F', 'Fmemoff', 'input') for k in row['r2'][v])
    if not diff <= TOL_STORED:
        raise RuntimeError(f'{key}: recomputed trained-model R^2 differs from the stored ordctl row by {diff:.2e}')
    row['stored_maxdiff'] = diff
    del m, body
    torch.cuda.empty_cache()
    # untrained, default BatchNorm statistics (report)
    mi, bi, ai, s0 = build_init(d['dir'])
    row['init_state_sha'] = state_digest(s0)
    tfr, ffr, ttr, ftr = states(mi, bi, ai, fi, ti)
    if not (np.array_equal(tfr, tf) and np.array_equal(ttr, tt)):
        raise RuntimeError(f'{key}: input tokens differ between the trained and the untrained model')
    row['r2']['initraw'] = PR.lag_r2(tfr, ffr, ttr, ftr)
    row['initraw_mse'], row['initraw_mae'] = OE.evaluate(mi, ai)
    row['initraw_state_sd'] = float(ffr.std())
    # untrained, BatchNorm statistics re-estimated on the fit windows (main)
    row['n_bn'] = calibrate_bn(mi, ai, fi)
    tfi, ffi, tti, fti = states(mi, bi, ai, fi, ti)
    row['r2']['init'] = PR.lag_r2(tfi, ffi, tti, fti)
    row['init_mse'], row['init_mae'] = OE.evaluate(mi, ai)
    row['init_state_sd'] = float(ffi.std())
    tfm, ffm, ttm, ftm = states(mi, bi, ai, fi, ti, memoff=True)
    if np.allclose(ffm, ffi):
        raise RuntimeError(f'{key}: memoff left the untrained state unchanged')
    row['r2']['initmem'] = PR.lag_r2(tfm, ffm, ttm, ftm)
    for v, r in row['r2'].items():
        finite(r, f'{key} {v}')
    finite({k: row[k] for k in ('init_mse', 'init_mae', 'initraw_mse', 'initraw_mae', 'init_state_sd')}, key)
    row['time_s'] = round(time.time() - t0, 1)
    del mi, bi
    torch.cuda.empty_cache()
    return row


def state_digest(sd):
    import hashlib
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode())
        h.update(sd[k].numpy().tobytes())
    return h.hexdigest()[:16]


# ------------------------------------------------------------------------------------------------------------ part (b)
EPS = 1e-2   # whitening regulariser on the standardised covariance (= the probe's ridge lambda / n)


def stdz(ff):
    """mean / sd over every token of the fit states [S, N, D]; constant features: sd 1 and excluded (mask False)."""
    X = ff.reshape(-1, ff.shape[2])
    mu, sd = X.mean(0), X.std(0)
    keep = sd >= 1e-8
    sd = np.where(keep, sd, 1.)
    return mu, sd, keep


class Space:
    """standardised (fit-set mean / sd over all tokens) and whitened ((cov + EPS I)^-1/2) coordinates of the non-constant
    state features; erasers act on the standardised features z (row vectors): z' = z - z Wh U U^T Whi (LEACE form)."""
    def __init__(self, ff):
        self.mu, self.sd, self.keep = stdz(ff)
        Z = self.z(ff.reshape(-1, ff.shape[2]))
        C = np.cov(Z, rowvar=False, bias=True) + EPS * np.eye(Z.shape[1])
        ev, V = np.linalg.eigh(C)
        if ev.min() <= 0:
            raise RuntimeError('whitening: covariance not positive definite')
        self.Wh, self.Whi = (V / np.sqrt(ev)) @ V.T, (V * np.sqrt(ev)) @ V.T
        self.D, self.Dk = ff.shape[2], int(self.keep.sum())

    def z(self, X):
        return ((X - self.mu) / self.sd)[..., self.keep]

    def dirs_probe(self, tf, ff, lags, k):
        """top-k left singular vectors of Wh x [cross-covariance of z_t with the raw token t - d, d in lags] (whitened space)."""
        N = tf.shape[1]
        Cs = []
        for dl in lags:
            Z = self.z(ff[:, dl:]).reshape(-1, self.Dk)
            Y = tf[:, :N - dl].reshape(-1, tf.shape[2])
            Cs.append((Z - Z.mean(0)).T @ (Y - Y.mean(0)) / len(Z))
        U, S, _ = np.linalg.svd(self.Wh @ np.concatenate(Cs, 1), full_matrices=False)
        if U.shape[1] < k or S[k - 1] <= 1e-12 * S[0]:
            raise RuntimeError(f'rank budget: {U.shape[1]} directions, singular values {S[:k]}, k {k}')
        return U[:, :k]

    def dirs_rand(self, k, r):
        return np.linalg.qr(np.random.default_rng(r).standard_normal((self.Dk, k)))[0]

    def T(self, U):
        """[D, D] map on raw states: x' = mu + (x - mu) T (identity on constant features)."""
        E = self.Wh @ U @ U.T @ self.Whi
        Tk = np.diag(1. / self.sd[self.keep]) @ (np.eye(self.Dk) - E) @ np.diag(self.sd[self.keep])
        T = np.eye(self.D)
        T[np.ix_(self.keep, self.keep)] = Tk
        return T

    def apply(self, X, T):
        return self.mu + (X - self.mu) @ T

    def share(self, ff, T):
        """share of the standardised fit-state variance removed: |z - z'|^2 / |z|^2 (z centred)."""
        X = ff.reshape(-1, ff.shape[2])
        Z = self.z(X)
        Zp = self.z(self.apply(X, T))
        Zc = Z - Z.mean(0)
        return float(((Z - Zp) ** 2).sum() / (Zc ** 2).sum())


class Remover:
    """wraps body.neo_forward: the query stream o [N, B, 1, D] -> mu + (o - mu) @ T."""
    def __init__(self, body, mu, T):
        self.mu = torch.as_tensor(mu, dtype=torch.float32).cuda()
        self.T = torch.as_tensor(T, dtype=torch.float32).cuda()
        self.body, self.orig, self.calls = body, body.neo_forward, 0

    def __enter__(self):
        def nf(neo_in, org_seq=None):
            e, o = self.orig(neo_in, org_seq)
            self.calls += 1
            return e, self.mu + (o - self.mu) @ self.T
        self.body.neo_forward = nf
        return self

    def __exit__(self, *exc):
        self.body.__dict__.pop('neo_forward', None)
        return False


def run_b(ds, pl, seed, d):
    t0 = time.time()
    key = f'b {ds} {pl} {seed}'
    m, body, a = OC.build(d['dir'])
    v0, mae0 = check_trained(m, body, a, d, key)
    fi, ti = PR.indices(*split_sizes(a))
    tf, ff, tt, ft = states(m, body, a, fi, ti)
    sp = Space(ff)
    row = dict(ds=ds, pl=pl, seed=seed, normal=v0, normal_mae=mae0, state_dim=sp.D, n_const=sp.D - sp.Dk, sha=d.get('sha'), k={})
    with Remover(body, sp.mu, sp.T(np.zeros((sp.Dk, 0)))) as rm:
        e0, a0 = OE.evaluate(m, a)
    if rm.calls == 0 or abs(e0 / v0 - 1) > 1e-5 or abs(a0 / mae0 - 1) > 1e-5:
        raise RuntimeError(f'{key}: k = 0 removal gives {e0:.6f} / {a0:.6f} vs {v0:.6f} / {mae0:.6f} ({rm.calls} calls)')
    row['k0'] = [e0, a0]
    r2_before = PR.lag_r2(tf, ff, tt, ft)
    row['r2_before'] = {str(x): r2_before[str(x)] for x in MAIN}
    for k in KS:
        sets = {'probe': sp.dirs_probe(tf, ff, MAIN, k)}
        if k <= tf.shape[2]:
            sets['current'] = sp.dirs_probe(tf, ff, (0,), k)
        for r in range(NRAND):
            sets[f'rand{r}'] = sp.dirs_rand(k, r)
        out = {}
        for name, U in sets.items():
            if not np.allclose(U.T @ U, np.eye(k), atol=1e-8):
                raise RuntimeError(f'{key} k {k} {name}: directions not orthonormal')
            T = sp.T(U)
            with Remover(body, sp.mu, T):
                mse, mae = OE.evaluate(m, a)
            r2a = PR.lag_r2(tf, sp.apply(ff, T), tt, sp.apply(ft, T))
            out[name] = dict(mse=mse, mae=mae, share=sp.share(ff, T), r2_after={str(x): r2a[str(x)] for x in MAIN})
            finite(dict(mse=mse, mae=mae, **{f'r2_{x}': r2a[str(x)] for x in MAIN}), f'{key} k {k} {name}')
        before = np.mean([r2_before[str(x)] for x in MAIN])
        after = np.mean([out['probe']['r2_after'][str(x)] for x in MAIN])
        if not after < before:
            raise RuntimeError(f'{key} k {k}: removing the probe directions did not lower the refitted R^2 ({after:.4f} >= {before:.4f})')
        row['k'][str(k)] = out
    vb, mb = OE.evaluate(m, a)
    if vb != v0 or mb != mae0:
        raise RuntimeError(f'{key}: normal metric not restored')
    row['time_s'] = round(time.time() - t0, 1)
    del m, body
    torch.cuda.empty_cache()
    return row


# ------------------------------------------------------------------------------------------------------------- readings
def rule(xs, thr, need):
    mean = float(np.mean(xs))
    if mean >= thr - 1e-12 and sum(x > 0 for x in xs) >= need:
        return 'shown'
    if mean <= -thr + 1e-12 and sum(x < 0 for x in xs) >= need:
        return 'opposite'
    return 'not shown'


KEYS = [(ds, pl, s) for ds, pl in OC.CELLS for s in OE.SEEDS]


def readings_a(rows):
    R = {(r['ds'], r['pl'], r['seed']): r for r in rows}
    if sorted(R) != sorted(KEYS) or len(rows) != 12:
        raise RuntimeError(f'(a) rows: {len(rows)} ({len(R)} unique), want the 12 keys')
    out = {}
    for d in PR.LAGS:
        sd = str(d)
        g = lambda v: [R[k]['r2'][v][sd] for k in KEYS]   # noqa: E731
        L = [x - y for x, y in zip(g('F'), g('init'))]
        K = [x - y for x, y in zip(g('init'), g('initmem'))]
        I = [x - y for x, y in zip(g('init'), g('input'))]
        out[sd] = dict(a1=L, a2=K, init_minus_input=I, a1_reading=rule(L, SHOWN, NEED), a2_reading=rule(K, SHOWN, NEED),
                       **{v: g(v) for v in ('F', 'Fmemoff', 'init', 'initmem', 'initraw', 'input')})
    clear = out['2']['a1_reading'] == 'shown' or out['2']['a2_reading'] == 'shown'
    return out, clear


def readings_b(rows):
    R = {(r['ds'], r['pl'], r['seed']): r for r in rows}
    if sorted(R) != sorted(KEYS) or len(rows) != 12:
        raise RuntimeError(f'(b) rows: {len(rows)} ({len(R)} unique), want the 12 keys')
    out = {}
    for k in KS:
        sk = str(k)
        res = {}
        for met, base in (('mse', 'normal'), ('mae', 'normal_mae')):
            A = [R[x]['k'][sk]['probe'][met] / R[x][base] - 1 for x in KEYS]
            Rn = [float(np.mean([R[x]['k'][sk][f'rand{r}'][met] / R[x][base] - 1 for r in range(NRAND)])) for x in KEYS]
            C = [R[x]['k'][sk]['current'][met] / R[x][base] - 1 for x in KEYS] if 'current' in R[KEYS[0]]['k'][sk] else None
            G = [p - q for p, q in zip(A, Rn)]
            res[met] = dict(A=A, Rn=Rn, G=G, current=C, reading=rule(G, USE, USE_NEED))
        res['share_probe'] = [R[x]['k'][sk]['probe']['share'] for x in KEYS]
        res['share_rand'] = [float(np.mean([R[x]['k'][sk][f'rand{r}']['share'] for r in range(NRAND)])) for x in KEYS]
        res['share_current'] = [R[x]['k'][sk]['current']['share'] for x in KEYS] if 'current' in R[KEYS[0]]['k'][sk] else None
        res['r2_before'] = {d: [R[x]['r2_before'][str(d)] for x in KEYS] for d in MAIN}
        res['r2_after_probe'] = {d: [R[x]['k'][sk]['probe']['r2_after'][str(d)] for x in KEYS] for d in MAIN}
        res['r2_after_rand'] = {d: [float(np.mean([R[x]['k'][sk][f'rand{r}']['r2_after'][str(d)] for r in range(NRAND)])) for x in KEYS]
                                for d in MAIN}
        out[sk] = res
    clear = out['8']['mse']['reading'] != 'not shown'
    return out, clear


def load_rows(part):
    rows = []
    for fn in sorted(os.listdir(OUT[part])):
        if fn.endswith('.part'):
            raise RuntimeError(f'unfinished shard {fn}')
        if fn.endswith('.jsonl'):
            rows += [json.loads(ln) for ln in open(os.path.join(OUT[part], fn))]
    # MODI 2026-12-11 01:4x fix: the stored F models come from two suites trained at two code shas (H96 8b386324b, H720
    # 1bc86ed99); each row must carry the sha of its own stored RESULT row (the first version demanded one sha for all rows)
    want = {(ds, pl, seed): d.get('sha') for _, ds, pl, seed, d in runs_f()}
    for r in rows:
        k = (r['ds'], r['pl'], r['seed'])
        if k not in want or r['sha'] != want[k]:
            raise RuntimeError(f'{k}: row sha {r.get("sha")} != stored RESULT sha {want.get(k)}')
    return rows


def md_a(res, clear, rows):
    m = lambda xs: float(np.mean(xs))   # noqa: E731
    L = ['# (a) untrained-weights control for the Neocortex recall probe (pop LIF (나), final recipe, ETTh1 / ETTm1, input 96; no training)',
         '', 'Generated by probe_ab.py --part a --summarize. R^2 of the ridge probe from the Neocortex output at token t to the raw token '
         't - d (test windows), mean of 12 runs (ETTh1 / ETTm1 x H96 / H720 x seeds 42 / 7 / 2026). F = trained; init = same seed, '
         'untrained, BatchNorm statistics re-estimated on the fit windows; initmem = init with no state carried between tokens; '
         'initraw = untrained with default BatchNorm statistics (report); input = the current raw token only.', '',
         f'a1 = F - init (training enlarges the held past), a2 = init - initmem (untrained dynamics carry the past); "shown" = mean >= '
         f'{SHOWN} and > 0 in >= {NEED} / 12. Readings at d = 2, 3, 4; other lags report only.', '',
         '| lag d | input | F | Fmemoff | init | initmem | initraw | a1 F - init (> 0) | a1 | a2 init - initmem (> 0) | a2 | init - input |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for d in PR.LAGS:
        x = res[str(d)]
        main = d in MAIN
        L.append(f"| {d} | {m(x['input']):.4f} | {m(x['F']):.4f} | {m(x['Fmemoff']):.4f} | {m(x['init']):.4f} | {m(x['initmem']):.4f} | "
                 f"{m(x['initraw']):.4f} | {m(x['a1']):+.4f} ({sum(v > 0 for v in x['a1'])}/12) | {x['a1_reading'] if main else 'report'} | "
                 f"{m(x['a2']):+.4f} ({sum(v > 0 for v in x['a2'])}/12) | {x['a2_reading'] if main else 'report'} | {m(x['init_minus_input']):+.4f} |")
    L += ['', '| run | normal MSE (trained) | untrained MSE (init / initraw) | state sd (init / initraw) | stored-row max diff |', '|---|---|---|---|---|']
    for r in sorted(rows, key=lambda r: KEYS.index((r['ds'], r['pl'], r['seed']))):
        L.append(f"| {r['ds']} H{r['pl']} {r['seed']} | {r['normal']:.4f} | {r['init_mse']:.4f} / {r['initraw_mse']:.4f} | "
                 f"{r['init_state_sd']:.4f} / {r['initraw_state_sd']:.4f} | {r['stored_maxdiff']:.1e} |")
    L += ['', f'Clear result for the (c) trigger (a1 or a2 shown at d = 2): **{"yes" if clear else "no"}**']
    return L


def md_b(res, clear):
    m = lambda xs: float(np.mean(xs))   # noqa: E731
    L = ['# (b) amnesic probe: remove from the query the directions through which the probe reads the past (pop LIF (나), final recipe, '
         'ETTh1 / ETTm1, input 96; no training)', '',
         'Generated by probe_ab.py --part b --summarize. Per run: A = test MSE with the k probe directions (lags 2-4) removed / normal - 1; '
         f'Rn = the same for {NRAND} random k-dim subspaces (mean); G = A - Rn. "shown" = mean G >= {USE:.0%} and G > 0 in >= {USE_NEED} / 12 '
         '(k = 8 main, k = 4 report). current = the top-k directions of the d = 0 probe (report).', '']
    for k in KS:
        x = res[str(k)]
        L += [f'## k = {k}' + (' (main)' if k == 8 else ' (report)'), '',
              '| metric | A probe | Rn random | G = A - Rn (> 0) | reading | current token |', '|---|---|---|---|---|---|']
        for met in ('mse', 'mae'):
            y = x[met]
            L.append(f"| {met.upper()} | {m(y['A']):+.2%} | {m(y['Rn']):+.2%} | {m(y['G']):+.2%} ({sum(v > 0 for v in y['G'])}/12) | "
                     f"{y['reading'] if met == 'mse' else 'report'} | " + (f"{m(y['current']):+.2%}" if y['current'] else '-') + ' |')
        L += ['', f"removed share of the standardised state variance: probe {m(x['share_probe']):.3f}, random {m(x['share_rand']):.3f}, "
              f"current " + (f"{m(x['share_current']):.3f}" if x['share_current'] else '-'), '',
              '| lag d | refitted R^2 before | after probe removal | after random removal |', '|---|---|---|---|']
        for d in MAIN:
            L.append(f"| {d} | {m(x['r2_before'][d]):.4f} | {m(x['r2_after_probe'][d]):.4f} | {m(x['r2_after_rand'][d]):.4f} |")
        L.append('')
    L += [f'Clear result for the (c) trigger (b1 at k = 8 shown or opposite): **{"yes" if clear else "no"}**']
    return L


def summarize(part):
    rows = load_rows(part)
    if part == 'a':
        res, clear = readings_a(rows)
        L = md_a(res, clear, rows)
    else:
        res, clear = readings_b(rows)
        L = md_b(res, clear)
    name = os.path.basename(OUT[part])
    json.dump(dict(readings=res, clear=clear, keys=KEYS, model_shas=sorted({r['sha'] for r in rows})), open(os.path.join(OE.FC, name + '.json'), 'w'), indent=1)
    open(os.path.join(OE.FC, name + '.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))
    print('all checks passed')


def shard_main(part, shard):
    i, k = (int(x) for x in shard.split('/'))
    if not 0 <= i < k:
        raise ValueError('--shard i/k with 0 <= i < k')
    OC.install()
    tasks = runs_f()[i::k]
    stored = stored_rows() if part == 'a' else None
    os.makedirs(OUT[part], exist_ok=True)
    path = os.path.join(OUT[part], f'shard{i}of{k}.jsonl')
    if os.path.exists(path) or os.path.exists(path + '.part'):
        raise RuntimeError(f'{path} exists (refusing to overwrite)')
    with open(path + '.part', 'w') as f:
        for _, ds, pl, seed, d in tasks:
            row = run_a(ds, pl, seed, d, stored) if part == 'a' else run_b(ds, pl, seed, d)
            f.write(json.dumps(row) + '\n'); f.flush()
            print(f'done {part} {ds} {pl} {seed} ({row["time_s"]} s)', flush=True)
    os.rename(path + '.part', path)
    print(f'shard {i}/{k} part {part}: {len(tasks)} runs -> {path}; all checks passed', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', choices=('a', 'b'), required=True)
    ap.add_argument('--shard', default=None)
    ap.add_argument('--summarize', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    ag = ap.parse_args()
    if ag.summarize:
        summarize(ag.part)
    elif ag.smoke:
        OC.install()
        _, ds, pl, seed, d = runs_f()[0]
        if ag.part == 'a':
            row = run_a(ds, pl, seed, d, stored_rows())
            print(json.dumps({k: row[k] for k in ('ds', 'pl', 'seed', 'normal', 'init_mse', 'initraw_mse', 'init_state_sd',
                                                  'initraw_state_sd', 'stored_maxdiff', 'n_bn', 'time_s', 'init_state_sha')}))
            for v in ('input', 'F', 'Fmemoff', 'init', 'initmem', 'initraw'):
                print(f'smoke a {v}: ' + ' '.join(f'd{x}:{row["r2"][v][str(x)]:.3f}' for x in PR.LAGS))
        else:
            row = run_b(ds, pl, seed, d)
            print(f"smoke b {ds} {pl} {seed}: normal {row['normal']:.5f}, k0 {row['k0'][0]:.5f}, n_const {row['n_const']}, {row['time_s']} s")
            for k in KS:
                o = row['k'][str(k)]
                for nm in [n for n in ('probe', 'current', 'rand0', 'rand1') if n in o]:
                    print(f"  k {k} {nm}: mse {o[nm]['mse']:.5f} ({o[nm]['mse'] / row['normal'] - 1:+.2%}), share {o[nm]['share']:.3f}, "
                          f"r2 after " + ' '.join(f"d{x}:{o[nm]['r2_after'][str(x)]:.3f}" for x in MAIN))
            print('  r2 before ' + ' '.join(f"d{x}:{row['r2_before'][str(x)]:.3f}" for x in MAIN))
        print('smoke: all checks passed')
    elif ag.shard:
        shard_main(ag.part, ag.shard)
    else:
        raise SystemExit('--part a|b with --shard i/k, --summarize or --smoke')
