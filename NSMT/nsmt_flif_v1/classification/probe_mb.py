"""MODI 2026-12-11 (user 12-11 "2. (a)와 (b) 진행 후 뚜렷한 결과가 안보인다면 (c) 진행"; the (c) trigger was met at 02:33 because the
amnesic probe (b) on ETT came out "not shown"; pre-registered in docs/MODI_PROJECT_LOG.md 2026-12-11): probe (c), MIT-BIH part.
The frozen-state recall probe (probe_recall.py), its untrained control and its amnesic add-on (probe_ab.py) on the classification
task, where the head averages the tokens (it cannot read the token order itself). No training.

Models (MIT-BIH, patch 32 / stride 16 = 11 tokens of 32 samples, embedding 384, lr 0.01, 30 epochs, no head regularisation = the
classification candidate), weights = the tested ones (model_state/best+model.pt), seeds 42 / 7 / 2026:
  F  pop LIF (나) rd_pop_lif_memd               classification/results/flif-v1-mitbih-rd
  M  memoryless Neocortex rd_pop_lif_memd_nml   classification/results/flif-v1-mitbih-ctl   (retrained; every token runs alone)
State = the Neocortex output at token t (memd readout = the last layer's soma membrane before reset, before the query BatchNorm).
Target = the token t - d as it enters the Neocortex (32 raw samples of the beat; the classification model does not normalise).
Data: NFIT = 16384 beats of the training file (numpy default_rng(0), without replacement) to fit, NTEST = 8192 evenly spaced beats
of the test file to score; the macro-F1 of the interventions uses the whole test file (order_eval_rand.evaluate).

Why a per-position probe: MIT-BIH beats are aligned, so the mean token differs strongly between token positions and the state
knows its own position (the neurons start at 0 and charge up). A probe pooled over positions (the ETT form) can score by reading
the position alone. Main probe here: one ridge per (lag d, position t >= d) from the state at t to the token t - d, each with its
own intercept; R^2(d) = 1 - sum_t SSE_t / sum_t SST_t with SST_t around the test mean of that position. It measures only what
differs between beats. The pooled ETT-form R^2 is reported next to it. Ridge recipe = probe_recall.r2_probe (features standardised
on the fit set, constant features -> 0, lambda = 1e-2 x n_fit, target centred on the fit mean).
Lags d = 0, 1, 2, 3, 4, 5, 6, 8, 10 (d = 1 shares half a patch: report only; main lags d = 2, 3, 4).
All linear algebra runs in torch (float64, on the GPU when there is one): in a process that has loaded the model on CUDA, numpy's
MKL crashed (segmentation fault) on the 384-dim problems of this task (found by the first smoke run, 2026-12-11). test_probe_mb.py
checks the torch ridge against probe_recall.r2_probe and the eraser against probe_ab.Space on small CPU problems.

part p (probe + untrained control), per seed:
  F, Fmemoff (same weights, every token alone), M, input (the current raw token only)
  init     the untrained network of the same seed (built as train.py builds it; check_probe_mb_init.py compares with the runner's
           real initial state), BatchNorm running statistics re-estimated on the fit beats (cumulative average, train mode, no
           gradient, parameters checked unchanged)
  initmem  init with every token alone;  initraw (report) init with the default BatchNorm statistics
  readings over the 3 seeds at d = 2, 3, 4, "shown" = mean >= 0.05 and > 0 in 3 / 3 seeds:
    c1 K_mem(d)  = R2_F - R2_M            the trained state holds token t - d beyond a retrained memoryless Neocortex
    c2 K_dyn(d)  = R2_F - R2_Fmemoff      same weights: the share carried by the state between tokens
    c3 L(d)      = R2_F - R2_init         training enlarges it
    c4 Kinit(d)  = R2_init - R2_initmem   the untrained dynamics already carry it
    memory horizon = the largest listed d >= 2 with c1 shown at every listed d' in 2..d (0 if not shown at d = 2)
  report: test-time memory off of F (macro-F1 drop, %p; "relies" = mean >= 0.5 and > 0 in >= 2 / 3), every lag, pooled R^2.
part b (amnesic probe on F), per seed: remove from the Neocortex output (test time only) the k directions that carry the most
  linear information about the tokens t - 2, t - 3, t - 4, and compare with random directions. Everything is done separately for
  every token position t >= 2 (the positions 0 and 1 have no token at these lags and are never changed), as the main probe is.
    space at position t: the state minus its fit mean at t (so the mean state of every position, i.e. the position signal, is left
    untouched by every removal), divided by its sd at t (constant features pass unchanged), whitened with (cov_t + 1e-2 I)^-1/2.
    Directions at t: top-k left singular vectors of the whitened cross-covariance with the position-centred tokens t - d,
    d = 2, 3, 4 side by side (k_t = min(k, the numerical rank of that matrix; at most 32 x the number of these lags that exist
    at t)). Removal (LEACE form):
    x'_t = mu_t + (x_t - mu_t) T_t.
    controls, with the same k_t at every position:
      iso = 5 random orthonormal subspaces of the whitened space (numpy default_rng([r, t]), r = 0..4);
      vm  = 5 variance-matched random subspaces: orth(C_t^(g/2) G_rt) with the same Gaussian draws, one exponent g for all
            positions found by bisection so that their mean removed share of the standardised state variance equals the probe
            directions' share (relative 5 %); this answers the limitation disclosed for (b) on ETT (probe directions carried 0.48
            of the variance, random ones 0.10);
      current = the top-k directions for the current token (d = 0; k_t = min(k, rank), rank <= 32 and lower at the last
            token, which ends in padding; report).
    k = 32 (main; = one token of 32 values), k = 16 and 64 (report).
    per seed: A = normal - removed macro-F1 (%p; positive = worse), Rvm / Riso = the mean of the same over the 5 controls,
    G = A - Rvm (main), Giso = A - Riso (report).
    b1 "the model uses what the probe reads": shown if mean G >= +0.5 %p and G > 0 in >= 2 / 3 seeds; opposite if mean G <= -0.5
    and G < 0 in >= 2 / 3; else not shown (the MIT-BIH clear-difference rule).
    (A first design took one set of directions pooled over the positions, as (b) on ETT did; its smoke on seed 42 left the refitted
    per-position probe at R^2 0.54 / 0.58 / 0.66 (before 0.80 / 0.77 / 0.77) at k = 32, i.e. the removal did not fit the
    per-position probe, so it was replaced before registration; disclosed in the log.)
Checks (fail closed): the normal macro-F1 of the rebuilt model reproduces the RESULT row (1e-6); 11 tokens, patch 32, ssa_pe 0,
pop_lif / memd / ms, the memoryless flag fits the model; one Neocortex call per batch; memory off changes the state; the input
tokens are identical between variants; the k = 0 removal leaves >= 99.95 % of the predictions and the macro-F1 (1e-4) unchanged;
after the probe removal a refitted per-position probe reads less at d = 2..4; variance matching reached (5 %); directions
orthonormal; every value finite; the normal metric and predictions are restored afterwards; complete, unique rows.
usage (classification folder): python probe_mb.py --part p|b --shard i/k | --part p|b --summarize | --part p|b --smoke
Rows: results/flif-v1-mitbih-probec/<part>-shard<i>of<k>.jsonl; summaries results/flif-v1-mitbih-probec-<part>.{md,json}.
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
import order_eval_rand as OR  # noqa: E402
import probe_recall as PR  # noqa: E402
import probe_ab as PA  # noqa: E402
from spikingjelly.clock_driven import functional  # noqa: E402

RES = os.path.join(HERE, 'results')
OUTD = os.path.join(RES, 'flif-v1-mitbih-probec')
SEEDS = (42, 7, 2026)
SUITES = {'F': ('flif-v1-mitbih-rd', 'rd_pop_lif_memd'), 'M': ('flif-v1-mitbih-ctl', 'rd_pop_lif_memd_nml')}
LAGS = (0, 1, 2, 3, 4, 5, 6, 8, 10)
MAIN = (2, 3, 4)
MINLAG = 2
NTOK, PATCH = 11, 32
NFIT, NTEST, BATCH = 16384, 8192, 512
SHOWN = 0.05                     # R^2 readings: mean >= SHOWN and > 0 in 3 / 3 seeds
USE, USE_NEED = 0.5, 2           # macro-F1 readings (%p): mean >= USE and same sign in >= 2 / 3 seeds
KS = (32, 16, 64)
KMAIN = 32
NRAND = 5
VM_TOL = 0.05
TOL_K0_F1, TOL_K0_AGREE = 1e-4, 0.9995
EPS = PA.EPS
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


def T64(x):
    return torch.as_tensor(x, dtype=torch.float64, device=DEV)


# ------------------------------------------------------------------------------------------------------------------ runs
def kv(ln):
    return dict(t.split('=', 1) for t in ln.split()[1:] if '=' in t)


def runs():
    """[(model, seed, RESULT dict)]: F x 3 seeds, then M x 3 seeds; exactly one row per key."""
    out = []
    for model, (suite, cond) in SUITES.items():
        got = {}
        for ln in open(os.path.join(RES, suite, 'raw.txt')):
            if not ln.startswith('RESULT'):
                continue
            d = kv(ln)
            if d['cond'] != cond:
                continue
            if (d.get('lr') != '0.01' or d.get('val') != '0' or d.get('pe') != '0' or d.get('wdx') != '1' or d.get('epochs_run') != '30'
                    or any(k in d for k in ('patch', 'stride', 'hwd', 'hdrop', 'taulr', 'bs', 'wu'))):
                raise RuntimeError(f'{suite} {cond}: unexpected row {d.get("seed")}')
            k = int(d['seed'])
            if k in got:                                            # flif-v1-mitbih-ctl repeats nothing for _nml; rd has one row per seed
                raise RuntimeError(f'{suite} {cond}: duplicate seed {k}')
            got[k] = d
        if sorted(got) != sorted(SEEDS):
            raise RuntimeError(f'{suite} {cond}: seeds {sorted(got)}')
        out += [(model, s, got[s]) for s in SEEDS]
    return out


def check_cfg(body, a, model, key):
    bad = [f'{k}={getattr(a, k, None)}' for k, v in (('neo_neuron', 'pop_lif'), ('neo_readout', 'memd'), ('neo_res', 'ms'))
           if getattr(a, k, None) != v]
    if int(getattr(a, 'ssa_pe', 1)) != 0 or int(a.patch_size) != PATCH or int(body.num_patches) != NTOK:
        bad.append(f'ssa_pe {getattr(a, "ssa_pe", None)} patch {a.patch_size} tokens {body.num_patches}')
    if bool(getattr(body, 'neo_memoryless', False)) != (model == 'M') or getattr(body, 'neo_shuffle', None) is not None:
        bad.append(f'memoryless {getattr(body, "neo_memoryless", None)} shuffle {getattr(body, "neo_shuffle", None)}')
    if bad:
        raise RuntimeError(f'{key}: config {bad}')


# ------------------------------------------------------------------------------------------------------------------ data
_DATA = {}


def beats(a, split):
    """[n, 187] float32 beats of the training / test file, exactly as dataloader.create_loader prepares them."""
    key = (a.root_path, split)
    if key not in _DATA:
        from dataloader import create_loader
        if split == 'train':
            dl = create_loader(train=True, batch_size=BATCH, num_classes=a.num_classes, data_root=a.root_path + '/5class_mitbih_train_7_187.csv',
                               train_val_ratio=None, data_window_size=187, sampling='None', num_workers=0)[0]
        else:
            dl = OR.loader('mb', a)
        _DATA[key] = np.asarray(dl.dataset.x, dtype=np.float32)
        if _DATA[key].ndim != 2 or _DATA[key].shape[1] != 187:
            raise RuntimeError(f'{split}: beats {_DATA[key].shape}')
    return _DATA[key]


def indices(n_train, n_test):
    fit = np.sort(np.random.default_rng(0).choice(n_train, min(NFIT, n_train), replace=False))
    test = np.unique(np.linspace(0, n_test - 1, min(NTEST, n_test)).round().astype(int))
    return fit, test


def collect(m, body, X):
    """tokens [S, N, P] and Neocortex outputs [S, N, D] (torch float64 on the model's device) for the beats X [S, 187]."""
    cap = []
    orig = body.neo_forward

    def nf(neo_in, org_seq=None):
        e, o = orig(neo_in, org_seq)
        cap.append((neo_in[:, :, 0].detach().double(), o[:, :, 0].detach().double()))
        return e, o

    body.neo_forward = nf
    nb = 0
    try:
        with torch.no_grad():
            functional.reset_net(m)
            for s in range(0, len(X), BATCH):
                m(torch.as_tensor(X[s:s + BATCH]).float().cuda())
                functional.reset_net(m)
                nb += 1
    finally:
        body.__dict__.pop('neo_forward', None)
    if len(cap) != nb:
        raise RuntimeError(f'{len(cap)} Neocortex calls for {nb} batches')
    tok = torch.cat([c[0] for c in cap], 1).transpose(0, 1).contiguous()
    st = torch.cat([c[1] for c in cap], 1).transpose(0, 1).contiguous()
    if tok.shape[1:] != (NTOK, PATCH) or st.shape[:2] != tok.shape[:2]:
        raise RuntimeError(f'tokens {tok.shape}, states {st.shape}')
    return tok, st


def states(m, body, Xf, Xt, memoff=False):
    keep = bool(getattr(body, 'neo_memoryless', False))
    if memoff:
        body.neo_memoryless = True
    try:
        tf, ff = collect(m, body, Xf)
        tt, ft = collect(m, body, Xt)
    finally:
        body.neo_memoryless = keep
    return tf, ff, tt, ft


# ----------------------------------------------------------------------------------------------------------------- probes
def ridge_sse(Xf, Yf, Xt, Yt):
    """(SSE, SST) of the probe_recall.r2_probe ridge on the test pairs (SST around the test mean); torch float64."""
    Xf, Yf, Xt, Yt = T64(Xf), T64(Yf), T64(Xt), T64(Yt)
    mu, sd = Xf.mean(0), Xf.std(0, unbiased=False)
    const = sd < 1e-8
    sd = torch.where(const, torch.ones_like(sd), sd)
    Zf, Zt = (Xf - mu) / sd, (Xt - mu) / sd
    Zf[:, const] = 0.
    Zt[:, const] = 0.
    ym = Yf.mean(0)
    A = Zf.T @ Zf + PR.LAM * len(Zf) * torch.eye(Zf.shape[1], dtype=torch.float64, device=Zf.device)
    W = torch.linalg.solve(A, Zf.T @ (Yf - ym))
    E = Yt - (Zt @ W + ym)
    return float((E ** 2).sum()), float(((Yt - Yt.mean(0)) ** 2).sum())


def pp_r2(tf, ff, tt, ft, lags=LAGS):
    """per-position probe: R^2(d) = 1 - sum_t SSE_t / sum_t SST_t over the positions t >= d (features at t, target token t - d)."""
    N = tf.shape[1]
    out = {}
    for d in lags:
        if d >= N:
            raise RuntimeError(f'lag {d} >= {N} tokens')
        sse = sst = 0.
        for t in range(d, N):
            e, s_ = ridge_sse(ff[:, t], tf[:, t - d], ft[:, t], tt[:, t - d])
            sse += e; sst += s_
        if not sst > 0:
            raise RuntimeError(f'lag {d}: no target variance')
        out[str(d)] = 1. - sse / sst
    return out


def pooled_r2(tf, ff, tt, ft, lags=LAGS):
    """the ETT form (probe_recall.lag_r2 / r2_probe): one ridge per lag over all positions t >= d (report)."""
    N = tf.shape[1]
    out = {}
    for d in lags:
        e, s_ = ridge_sse(ff[:, d:].reshape(-1, ff.shape[2]), tf[:, :N - d].reshape(-1, tf.shape[2]),
                          ft[:, d:].reshape(-1, ft.shape[2]), tt[:, :N - d].reshape(-1, tt.shape[2]))
        out[str(d)] = 1. - e / s_
    return out


def finite(xs, where):
    for k, v in xs.items():
        if not math.isfinite(v):
            raise RuntimeError(f'{where}: non-finite value at {k}')


def build_trained(model, seed, d):
    key = f'{model} seed {seed}'
    m, body, a = OR.build('mb', d['dir'])
    check_cfg(body, a, model, key)
    f0, _, p0 = OR.evaluate('mb', m, a)
    if abs(f0 - float(d['f1'])) > 1e-6:
        raise RuntimeError(f'{key}: normal f1 {f0} != logged {d["f1"]}')
    return m, body, a, f0, p0


# ----------------------------------------------------------------------------------------------------------- part p
def build_init(d):
    """the untrained network of the run folder d: set_random_seed(seed), then the constructor, as train.py does (the loaders made
    in between do not draw from the torch generator; check_probe_mb_init.py compares with the runner's real initial state)."""
    from load_model import LOAD_MODEL
    from config import set_random_seed
    cfg = torch.load(os.path.join(d, 'model_state', 'config.pt'), map_location='cpu')
    a = NS(**dict(cfg, device='cuda'))
    det0 = torch.are_deterministic_algorithms_enabled()
    set_random_seed(int(a.seed))
    torch.use_deterministic_algorithms(det0)
    body = LOAD_MODEL[a.model](a, True)
    state0 = {k: v.detach().cpu().clone() for k, v in body.state_dict().items()}
    m = body.cuda().eval()
    m.train_mode = 'testing'
    return m, body, a, state0


@torch.no_grad()
def calibrate_bn(m, X):
    """every BatchNorm's running statistics re-estimated on the beats X (cumulative average, train mode, no gradient)."""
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
        for s in range(0, len(X), BATCH):
            m(torch.as_tensor(X[s:s + BATCH]).float().cuda())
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


def run_p(model, seed, d):
    t0 = time.time()
    key = f'p {model} seed {seed}'
    m, body, a, f0, p0 = build_trained(model, seed, d)
    Xtr, Xte = beats(a, 'train'), beats(a, 'test')
    fi, ti = indices(len(Xtr), len(Xte))
    Xf, Xt = Xtr[fi], Xte[ti]
    row = dict(part='p', model=model, seed=seed, f1_normal=f0, f1_logged=float(d['f1']), sha=d.get('sha'), n_fit=int(len(Xf)),
               n_test=int(len(Xt)), r2={}, pooled={})
    tf, ff, tt, ft = states(m, body, Xf, Xt)
    row['state_dim'] = int(ff.shape[2])
    row['r2'][model] = pp_r2(tf, ff, tt, ft); row['pooled'][model] = pooled_r2(tf, ff, tt, ft)
    row['r2']['input'] = pp_r2(tf, tf, tt, tt); row['pooled']['input'] = pooled_r2(tf, tf, tt, tt)
    if model == 'F':
        tf2, ff2, tt2, ft2 = states(m, body, Xf, Xt, memoff=True)
        if not (torch.equal(tf2, tf) and torch.equal(tt2, tt)):
            raise RuntimeError(f'{key}: memoff changed the input tokens')
        if torch.allclose(ff2, ff):
            raise RuntimeError(f'{key}: memoff left the state unchanged')
        row['r2']['Fmemoff'] = pp_r2(tf2, ff2, tt2, ft2); row['pooled']['Fmemoff'] = pooled_r2(tf2, ff2, tt2, ft2)
        body.neo_memoryless = True
        try:
            fm, _, pm = OR.evaluate('mb', m, a)
        finally:
            body.neo_memoryless = False
        row['memoff_drop'] = 100 * (f0 - fm); row['memoff_changed'] = float((pm != p0).double().mean())
    f1b, _, pb = OR.evaluate('mb', m, a)
    if f1b != f0 or not torch.equal(pb, p0):
        raise RuntimeError(f'{key}: normal not restored')
    del m, body
    torch.cuda.empty_cache()
    if model == 'F':
        mi, bi, ai, s0 = build_init(d['dir'])
        row['init_state_sha'] = PA.state_digest(s0)
        tfr, ffr, ttr, ftr = states(mi, bi, Xf, Xt)
        if not (torch.equal(tfr, tf) and torch.equal(ttr, tt)):
            raise RuntimeError(f'{key}: input tokens differ between the trained and the untrained model')
        row['r2']['initraw'] = pp_r2(tfr, ffr, ttr, ftr); row['pooled']['initraw'] = pooled_r2(tfr, ffr, ttr, ftr)
        row['initraw_state_sd'] = float(ffr.std(unbiased=False))
        row['n_bn'] = calibrate_bn(mi, Xf)
        tfi, ffi, tti, fti = states(mi, bi, Xf, Xt)
        row['r2']['init'] = pp_r2(tfi, ffi, tti, fti); row['pooled']['init'] = pooled_r2(tfi, ffi, tti, fti)
        row['init_state_sd'] = float(ffi.std(unbiased=False))
        row['init_f1'] = OR.evaluate('mb', mi, ai)[0]
        tfm, ffm, ttm, ftm = states(mi, bi, Xf, Xt, memoff=True)
        if torch.allclose(ffm, ffi):
            raise RuntimeError(f'{key}: memoff left the untrained state unchanged')
        row['r2']['initmem'] = pp_r2(tfm, ffm, ttm, ftm); row['pooled']['initmem'] = pooled_r2(tfm, ffm, ttm, ftm)
        finite({k: row[k] for k in ('init_state_sd', 'initraw_state_sd', 'init_f1', 'memoff_drop')}, key)
        del mi, bi
        torch.cuda.empty_cache()
    for grp in ('r2', 'pooled'):
        for v, r in row[grp].items():
            finite(r, f'{key} {grp} {v}')
    row['time_s'] = round(time.time() - t0, 1)
    return row


# ----------------------------------------------------------------------------------------------------------- part b
class SpacePos:
    """the eraser space of probe_ab.Space built separately at every token position t (torch float64): the state at t minus its
    fit mean at t, divided by its sd at t (constant features pass unchanged), whitened with (cov_t + EPS I)^-1/2. A removal is a
    list of directions U_t (None = position untouched) -> maps T [N, D, D]; x'_t = mu_t + (x_t - mu_t) T_t leaves the mean state
    of every position unchanged. Positions t < first are never changed."""
    def __init__(self, ff, first=MINLAG):
        ff = T64(ff)
        self.N, self.D, self.first = int(ff.shape[1]), int(ff.shape[2]), int(first)
        self.mu_t = ff.mean(0)                                   # [N, D]
        self.pos = []
        for t in range(self.N):
            X = ff[:, t] - self.mu_t[t]
            sd = X.std(0, unbiased=False)
            keep = sd >= 1e-8
            sd = torch.where(keep, sd, torch.ones_like(sd))
            Z = (X / sd)[:, keep]
            Zc = Z - Z.mean(0)
            Dk = int(keep.sum())
            C = Zc.T @ Zc / len(Z) + EPS * torch.eye(Dk, dtype=torch.float64, device=Z.device)
            ev, V = torch.linalg.eigh(C)
            if float(ev.min()) <= 0:
                raise RuntimeError(f'whitening at position {t}: covariance not positive definite')
            self.pos.append(dict(sd=sd, keep=keep, idx=keep.nonzero().squeeze(1), Dk=Dk, ev=ev, V=V,
                                 Wh=(V / ev.sqrt()) @ V.T, Whi=(V * ev.sqrt()) @ V.T))
        self.n_const = max(self.D - q['Dk'] for q in self.pos)

    def z(self, ff, t):
        """states [S, N, D] -> standardised coordinates of position t [S, Dk_t]."""
        q = self.pos[t]
        return ((T64(ff)[:, t] - self.mu_t[t]) / q['sd'])[:, q['keep']]

    def dirs_probe(self, tf, ff, lags, k):
        """per position t >= first: top-k_t left singular vectors of Wh_t x [cross-covariance of z_t with the position-centred
        token t - d, d in lags with t - d >= 0]; k_t = min(k, numerical rank of that matrix: singular values > 1e-10 x the largest)."""
        tf = T64(tf)
        Y = tf - tf.mean(0)
        out = [None] * self.N
        for t in range(self.first, self.N):
            use = [dl for dl in lags if t - dl >= 0]
            if not use:
                continue
            Z = self.z(ff, t)
            Zc = Z - Z.mean(0)
            Cs = [Zc.T @ (Y[:, t - dl] - Y[:, t - dl].mean(0)) / len(Z) for dl in use]
            U, S, _ = torch.linalg.svd(self.pos[t]['Wh'] @ torch.cat(Cs, 1), full_matrices=False)
            rank = int((S > 1e-10 * S[0]).sum()) if float(S[0]) > 0 else 0     # the last token ends in padding: fewer distinct values
            kt = min(k, rank)
            if kt < 1:
                raise RuntimeError(f'position {t}: no direction (S[0] {float(S[0])})')
            out[t] = U[:, :kt].contiguous()
        return out

    def dirs_rand(self, like, r, gamma=0.):
        """random orthonormal directions with the same number per position as the list `like`."""
        out = [None] * self.N
        for t, U in enumerate(like):
            if U is None:
                continue
            q = self.pos[t]
            G = T64(np.random.default_rng([r, t]).standard_normal((q['Dk'], U.shape[1])))
            if gamma != 0.:
                G = (q['V'] * q['ev'] ** (gamma / 2.)) @ (q['V'].T @ G)     # C_t^(gamma / 2) G
            out[t] = torch.linalg.qr(G)[0]
        return out

    def T(self, Us):
        """[N, D, D] maps on position-centred raw states (row vectors); identity where U is None and on constant features."""
        T = torch.eye(self.D, dtype=torch.float64, device=self.mu_t.device).repeat(self.N, 1, 1)
        for t, U in enumerate(Us):
            if U is None:
                continue
            if t < self.first:
                raise RuntimeError(f'position {t} < {self.first} must stay untouched')
            q = self.pos[t]
            I = torch.eye(q['Dk'], dtype=torch.float64, device=T.device)
            sdk = q['sd'][q['keep']]
            Tk = (1. / sdk)[:, None] * (I - q['Wh'] @ U @ U.T @ q['Whi']) * sdk[None, :]
            T[t][q['idx'][:, None], q['idx'][None, :]] = Tk
        return T

    def apply(self, X, T):
        return self.mu_t + torch.einsum('snd,nde->sne', T64(X) - self.mu_t, T)

    def share(self, ff, T):
        """share of the standardised (per position) fit-state variance removed, all positions together."""
        Xp = self.apply(ff, T)
        num = den = 0.
        for t in range(self.N):
            Z, Zp = self.z(ff, t), self.z(Xp, t)
            num += float(((Z - Zp) ** 2).sum()); den += float(((Z - Z.mean(0)) ** 2).sum())
        return num / den

    def gamma_for(self, ff, like, target, n=NRAND):
        """gamma such that the mean removed share of the n random direction sets orth(C_t^(gamma / 2) G_rt) equals target."""
        f = lambda g: float(np.mean([self.share(ff, self.T(self.dirs_rand(like, r, g))) for r in range(n)]))   # noqa: E731
        lo, hi = -8., 8.
        flo, fhi = f(lo), f(hi)
        if not flo <= target <= fhi:
            raise RuntimeError(f'variance matching: target share {target:.4f} outside [{flo:.4f}, {fhi:.4f}]')
        for _ in range(24):
            mid = 0.5 * (lo + hi)
            if f(mid) < target:
                lo = mid
            else:
                hi = mid
        g = 0.5 * (lo + hi)
        return g, f(g), f(0.)


def orthonormal(Us):
    return all(U is None or torch.allclose(U.T @ U, torch.eye(U.shape[1], dtype=torch.float64, device=U.device), atol=1e-8) for U in Us)


class Remover:
    """wraps body.neo_forward: the Neocortex output o [N, B, 1, D] -> mu_t + (o_t - mu_t) @ T_t."""
    def __init__(self, body, mu_t, T):
        self.mu = torch.as_tensor(mu_t).float().cuda()[:, None, None, :]
        self.T = torch.as_tensor(T).float().cuda()
        self.body, self.orig, self.calls = body, body.neo_forward, 0

    def __enter__(self):
        def nf(neo_in, org_seq=None):
            e, o = self.orig(neo_in, org_seq)
            self.calls += 1
            return e, self.mu + torch.einsum('nbod,nde->nboe', o - self.mu, self.T)
        self.body.neo_forward = nf
        return self

    def __exit__(self, *exc):
        self.body.__dict__.pop('neo_forward', None)
        return False


def run_b(seed, d):
    t0 = time.time()
    key = f'b F seed {seed}'
    m, body, a, f0, p0 = build_trained('F', seed, d)
    Xtr, Xte = beats(a, 'train'), beats(a, 'test')
    fi, ti = indices(len(Xtr), len(Xte))
    tf, ff, tt, ft = states(m, body, Xtr[fi], Xte[ti])
    sp = SpacePos(ff)
    row = dict(part='b', model='F', seed=seed, f1_normal=f0, f1_logged=float(d['f1']), sha=d.get('sha'), state_dim=sp.D,
               n_const=sp.n_const, k={})
    with Remover(body, sp.mu_t, sp.T([None] * sp.N)) as rm:
        fk0, _, pk0 = OR.evaluate('mb', m, a)
    agree = float((pk0 == p0).double().mean())
    if rm.calls == 0 or abs(fk0 - f0) > TOL_K0_F1 or agree < TOL_K0_AGREE:
        raise RuntimeError(f'{key}: k = 0 removal gives f1 {fk0:.6f} vs {f0:.6f}, {agree:.5f} identical ({rm.calls} calls)')
    row['k0'] = dict(f1=fk0, agree=agree)
    r2b = pp_r2(tf, ff, tt, ft, MAIN)
    row['r2_before'] = r2b
    for k in KS:
        Up = sp.dirs_probe(tf, ff, MAIN, k)
        share_p = sp.share(ff, sp.T(Up))
        gamma, share_vm_est, share_iso_est = sp.gamma_for(ff, Up, share_p)
        sets = {'probe': Up, 'current': sp.dirs_probe(tf, ff, (0,), k)}
        for r in range(NRAND):
            sets[f'iso{r}'] = sp.dirs_rand(Up, r)
            sets[f'vm{r}'] = sp.dirs_rand(Up, r, gamma)
        out = {}
        for name, U in sets.items():
            if not orthonormal(U) or any(u is not None for u in U[:MINLAG]):
                raise RuntimeError(f'{key} k {k} {name}: directions not orthonormal, or a position below {MINLAG} touched')
            T = sp.T(U)
            with Remover(body, sp.mu_t, T):
                fv, _, pv = OR.evaluate('mb', m, a)
            r2a = pp_r2(tf, sp.apply(ff, T), tt, sp.apply(ft, T), MAIN)
            out[name] = dict(f1=fv, drop=100 * (f0 - fv), changed=float((pv != p0).double().mean()), share=sp.share(ff, T),
                             r2_after=r2a)
            finite(dict(f1=fv, share=out[name]['share'], **{f'r2_{x}': r2a[str(x)] for x in MAIN}), f'{key} k {k} {name}')
        before = np.mean([r2b[str(x)] for x in MAIN])
        after = np.mean([out['probe']['r2_after'][str(x)] for x in MAIN])
        if not after < before:
            raise RuntimeError(f'{key} k {k}: the probe removal did not lower the refitted R^2 ({after:.4f} >= {before:.4f})')
        share_vm = float(np.mean([out[f'vm{r}']['share'] for r in range(NRAND)]))
        if abs(share_vm / share_p - 1) > VM_TOL:
            raise RuntimeError(f'{key} k {k}: variance matching missed (vm {share_vm:.4f} vs probe {share_p:.4f})')
        out['gamma'] = gamma
        out['k_t'] = [0 if u is None else int(u.shape[1]) for u in Up]
        out['k_t_current'] = [0 if u is None else int(u.shape[1]) for u in sets['current']]
        row['k'][str(k)] = out
    f1b, _, pb = OR.evaluate('mb', m, a)
    if f1b != f0 or not torch.equal(pb, p0):
        raise RuntimeError(f'{key}: normal not restored')
    row['time_s'] = round(time.time() - t0, 1)
    del m, body
    torch.cuda.empty_cache()
    return row


# ---------------------------------------------------------------------------------------------------------------- readings
def rule_r2(xs):
    if len(xs) != 3:
        raise RuntimeError(f'{len(xs)} seeds')
    return 'shown' if (float(np.mean(xs)) >= SHOWN - 1e-12 and all(x > 0 for x in xs)) else 'not shown'


def rule_f1(xs):
    if len(xs) != 3:
        raise RuntimeError(f'{len(xs)} seeds')
    mean = float(np.mean(xs))
    if mean >= USE - 1e-12 and sum(x > 0 for x in xs) >= USE_NEED:
        return 'shown'
    if mean <= -USE + 1e-12 and sum(x < 0 for x in xs) >= USE_NEED:
        return 'opposite'
    return 'not shown'


def load_rows(part):
    rows = []
    for fn in sorted(os.listdir(OUTD)):
        if not fn.startswith(part + '-'):
            continue
        if fn.endswith('.part'):
            raise RuntimeError(f'unfinished shard {fn}')
        if fn.endswith('.jsonl'):
            rows += [json.loads(ln) for ln in open(os.path.join(OUTD, fn)) if ln.strip()]
    want = {(mdl, s): d.get('sha') for mdl, s, d in runs() if part == 'p' or mdl == 'F'}
    got = [(r['model'], r['seed']) for r in rows]
    if len(got) != len(set(got)) or set(got) != set(want):
        raise RuntimeError(f'part {part}: rows {sorted(got)}, want {sorted(want)}')
    for r in rows:
        if r.get('part') != part or r['sha'] != want[(r['model'], r['seed'])]:
            raise RuntimeError(f'{r["model"]} {r["seed"]}: part / sha does not fit the stored RESULT row')
    return rows


def readings_p(rows):
    R = {(r['model'], r['seed']): r for r in rows}
    if sorted(R) != sorted((mdl, s) for mdl in ('F', 'M') for s in SEEDS) or len(rows) != 6:
        raise RuntimeError(f'part p: {len(rows)} rows ({len(R)} unique), want F and M x 3 seeds')
    out = {}
    for grp in ('r2', 'pooled'):
        res = {}
        for d in LAGS:
            sd = str(d)
            g = lambda v, mdl='F': [R[(mdl, s)][grp][v][sd] for s in SEEDS]   # noqa: E731
            F, Fm, M, I, In, Im = g('F'), g('Fmemoff'), g('M', 'M'), g('init'), g('input'), g('initmem')
            x = dict(F=F, Fmemoff=Fm, M=M, init=I, initmem=Im, initraw=g('initraw'), input=In, input_M=g('input', 'M'),
                     c1=[p - q for p, q in zip(F, M)], c2=[p - q for p, q in zip(F, Fm)], c3=[p - q for p, q in zip(F, I)],
                     c4=[p - q for p, q in zip(I, Im)], F_minus_input=[p - q for p, q in zip(F, In)])
            for c in ('c1', 'c2', 'c3', 'c4'):
                x[c + '_reading'] = rule_r2(x[c])
            if any(abs(p - q) > 1e-9 for p, q in zip(x['input'], x['input_M'])):
                raise RuntimeError(f'{grp} lag {d}: the input probe differs between F and M rows')
            res[sd] = x
        hz = 0
        for d in LAGS:
            if d < MINLAG:
                continue
            if res[str(d)]['c1_reading'] != 'shown':
                break
            hz = d
        out[grp] = dict(lags=res, horizon=hz)
    mo = [R[('F', s)]['memoff_drop'] for s in SEEDS]
    out['memoff'] = dict(drop=mo, reading='relies' if (np.mean(mo) >= USE - 1e-12 and sum(x > 0 for x in mo) >= USE_NEED) else 'barely relies')
    return out


def readings_b(rows):
    R = {r['seed']: r for r in rows}
    if sorted(R) != sorted(SEEDS) or len(rows) != 3 or any(r['model'] != 'F' for r in rows):
        raise RuntimeError(f'part b: {len(rows)} rows, want F x 3 seeds')
    out = {}
    for k in KS:
        sk = str(k)
        o = lambda s, name, f: R[s]['k'][sk][name][f]   # noqa: E731
        A = [o(s, 'probe', 'drop') for s in SEEDS]
        Rvm = [float(np.mean([o(s, f'vm{r}', 'drop') for r in range(NRAND)])) for s in SEEDS]
        Riso = [float(np.mean([o(s, f'iso{r}', 'drop') for r in range(NRAND)])) for s in SEEDS]
        G = [p - q for p, q in zip(A, Rvm)]
        Gi = [p - q for p, q in zip(A, Riso)]
        out[sk] = dict(A=A, Rvm=Rvm, Riso=Riso, G=G, Giso=Gi, current=[o(s, 'current', 'drop') for s in SEEDS],
                       reading=rule_f1(G), reading_iso=rule_f1(Gi),
                       share_probe=[o(s, 'probe', 'share') for s in SEEDS],
                       share_vm=[float(np.mean([o(s, f'vm{r}', 'share') for r in range(NRAND)])) for s in SEEDS],
                       share_iso=[float(np.mean([o(s, f'iso{r}', 'share') for r in range(NRAND)])) for s in SEEDS],
                       share_current=[o(s, 'current', 'share') for s in SEEDS],
                       gamma=[R[s]['k'][sk]['gamma'] for s in SEEDS],
                       r2_before={d: [R[s]['r2_before'][str(d)] for s in SEEDS] for d in MAIN},
                       r2_after_probe={d: [o(s, 'probe', 'r2_after')[str(d)] for s in SEEDS] for d in MAIN},
                       r2_after_vm={d: [float(np.mean([o(s, f'vm{r}', 'r2_after')[str(d)] for r in range(NRAND)])) for s in SEEDS] for d in MAIN},
                       r2_after_iso={d: [float(np.mean([o(s, f'iso{r}', 'r2_after')[str(d)] for r in range(NRAND)])) for s in SEEDS] for d in MAIN})
    return out


def md_p(res):
    m = lambda xs: float(np.mean(xs))   # noqa: E731
    s3 = lambda xs, p='{:+.4f}': ' / '.join(p.format(x) for x in xs)   # noqa: E731
    L = ['# Probe (c), MIT-BIH: frozen-state recall probe and its untrained control (no training)', '',
         'Generated by probe_mb.py --part p --summarize. pop LIF (나) (F) and the retrained memoryless Neocortex (M), patch 32 / stride 16 '
         '(11 tokens), seeds 42 / 7 / 2026 (in this order). Ridge from the Neocortex output at token t to the token t - d; R^2 on 8192 '
         'test beats, mean of the 3 seeds. Fmemoff = F with every token alone; init = the untrained network of the same seed with '
         'BatchNorm statistics re-estimated; initmem = init with every token alone; initraw = init with default BatchNorm statistics; '
         'input = the current raw token only.', '',
         f'"shown" = mean >= {SHOWN} and > 0 in 3 / 3 seeds; readings at d = 2, 3, 4 (d = 0, 1 and d >= 5: report).', '']
    for grp, title in (('r2', '## Main: per-position probe (one ridge per lag and token position; reads only what differs between beats)'),
                       ('pooled', '## Report: pooled probe (the ETT form; can also score by reading the token position)')):
        x = res[grp]['lags']
        L += [title, '', '| lag d | input | F | Fmemoff | M | init | initmem | initraw |', '|---|---|---|---|---|---|---|---|']
        for d in LAGS:
            y = x[str(d)]
            L.append(f"| {d} | " + ' | '.join(f"{m(y[v]):.4f}" for v in ('input', 'F', 'Fmemoff', 'M', 'init', 'initmem', 'initraw')) + ' |')
        L += ['', '| lag d | c1 F - M (42 / 7 / 2026) | c1 | c2 F - Fmemoff | c2 | c3 F - init | c3 | c4 init - initmem | c4 | F - input |',
              '|---|---|---|---|---|---|---|---|---|---|']
        for d in LAGS:
            y = x[str(d)]
            main = d in MAIN
            L.append(f"| {d} | " + ' | '.join(f"{m(y[c]):+.4f} ({s3(y[c])}) | {y[c + '_reading'] if main else 'report'}" for c in ('c1', 'c2', 'c3', 'c4'))
                     + f" | {m(y['F_minus_input']):+.4f} |")
        L += ['', f"memory horizon (c1 shown at every listed lag from {MINLAG} up to d): **{res[grp]['horizon']} tokens**", '']
    mo = res['memoff']
    L += ['## Report: test-time memory off of F (same weights, every token alone)', '',
          f"macro-F1 drop {m(mo['drop']):+.2f} %p ({s3(mo['drop'], '{:+.2f}')}) -> {mo['reading']} (relies = mean >= {USE} %p and > 0 in >= {USE_NEED} / 3)"]
    return L


def md_b(res):
    m = lambda xs: float(np.mean(xs))   # noqa: E731
    s3 = lambda xs, p='{:+.2f}': ' / '.join(p.format(x) for x in xs)   # noqa: E731
    L = ['# Probe (c), MIT-BIH: amnesic probe on pop LIF (나) (no training)', '',
         'Generated by probe_mb.py --part b --summarize. Seeds 42 / 7 / 2026 (in this order). drop = normal - removed test macro-F1 (%p; '
         'positive = worse). probe = the k directions of the Neocortex output that carry the most linear information about the tokens '
         't - 2 .. t - 4 (per-position centred, whitened); vm = 5 variance-matched random k-dim subspaces; iso = 5 isotropic random ones; '
         'current = the top directions for the current token. Every removal keeps the mean state of every token position.', '',
         f'G = drop(probe) - drop(vm) (main), Giso = drop(probe) - drop(iso) (report). "shown" = mean >= {USE} %p and > 0 in >= {USE_NEED} / 3 '
         f'seeds; "opposite" = mean <= -{USE} and < 0 in >= {USE_NEED} / 3. k = {KMAIN} main.', '']
    for k in KS:
        x = res[str(k)]
        L += [f'## k = {k}' + (' (main)' if k == KMAIN else ' (report)'), '',
              '| quantity | mean | 42 / 7 / 2026 |', '|---|---|---|',
              f"| drop, probe directions removed | {m(x['A']):+.2f} | {s3(x['A'])} |",
              f"| drop, variance-matched random | {m(x['Rvm']):+.2f} | {s3(x['Rvm'])} |",
              f"| drop, isotropic random | {m(x['Riso']):+.2f} | {s3(x['Riso'])} |",
              f"| drop, current-token directions | {m(x['current']):+.2f} | {s3(x['current'])} |",
              f"| **G = probe - variance-matched** | {m(x['G']):+.2f} | {s3(x['G'])} |",
              f"| Giso = probe - isotropic | {m(x['Giso']):+.2f} | {s3(x['Giso'])} |", '',
              f"reading (G): **{x['reading']}**" + ('' if k == KMAIN else ' (report)') + f"; with the isotropic control: {x['reading_iso']} (report)", '',
              f"removed share of the standardised within-position state variance: probe {m(x['share_probe']):.3f}, variance-matched "
              f"{m(x['share_vm']):.3f}, isotropic {m(x['share_iso']):.3f}, current {m(x['share_current']):.3f} (matching exponent "
              f"{s3(x['gamma'], '{:.2f}')})", '',
              '| lag d | refitted R^2 before | after probe removal | after variance-matched | after isotropic |', '|---|---|---|---|---|']
        for d in MAIN:
            L.append(f"| {d} | {m(x['r2_before'][d]):.4f} | {m(x['r2_after_probe'][d]):.4f} | {m(x['r2_after_vm'][d]):.4f} | {m(x['r2_after_iso'][d]):.4f} |")
        L.append('')
    return L


def summarize(part):
    rows = load_rows(part)
    res = readings_p(rows) if part == 'p' else readings_b(rows)
    L = md_p(res) if part == 'p' else md_b(res)
    name = f'flif-v1-mitbih-probec-{part}'
    json.dump(dict(readings=res, seeds=list(SEEDS), model_shas=sorted({r['sha'] for r in rows})), open(os.path.join(RES, name + '.json'), 'w'), indent=1)
    open(os.path.join(RES, name + '.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))
    print('all checks passed')


def tasks(part):
    return [x for x in runs() if part == 'p' or x[0] == 'F']


def shard_main(part, shard, outd=None):
    i, k = (int(x) for x in shard.split('/'))
    if not 0 <= i < k:
        raise ValueError('--shard i/k with 0 <= i < k')
    outd = outd or OUTD
    os.makedirs(outd, exist_ok=True)
    path = os.path.join(outd, f'{part}-shard{i}of{k}.jsonl')
    if os.path.exists(path) or os.path.exists(path + '.part'):
        raise RuntimeError(f'{path} exists (refusing to overwrite)')
    mine = tasks(part)[i::k]
    with open(path + '.part', 'w') as f:
        for model, seed, d in mine:
            row = run_p(model, seed, d) if part == 'p' else run_b(seed, d)
            f.write(json.dumps(row) + '\n'); f.flush()
            print(f'done {part} {model} seed {seed} ({row["time_s"]} s)', flush=True)
    os.rename(path + '.part', path)
    print(f'shard {i}/{k} part {part}: {len(mine)} runs -> {path}; all checks passed', flush=True)


def smoke(part):
    model, seed, d = tasks(part)[0]
    if part == 'p':
        for model, seed, d in (tasks('p')[0], tasks('p')[3]):
            row = run_p(model, seed, d)
            print(f"smoke p {model} seed {seed}: f1 {row['f1_normal']:.6f}, state {row['state_dim']}, {row['time_s']} s"
                  + (f", memoff drop {row['memoff_drop']:+.2f} %p, init f1 {row['init_f1']:.4f}, sd init {row['init_state_sd']:.3f} / raw "
                     f"{row['initraw_state_sd']:.3f}, {row['n_bn']} BN, init sha {row['init_state_sha']}" if model == 'F' else ''))
            for grp in ('r2', 'pooled'):
                for v, r in row[grp].items():
                    print(f'  {grp} {v}: ' + ' '.join(f'd{x}:{r[str(x)]:.3f}' for x in LAGS))
    else:
        row = run_b(seed, d)
        print(f"smoke b F seed {seed}: f1 {row['f1_normal']:.6f}, k0 {row['k0']}, n_const {row['n_const']}, {row['time_s']} s")
        print('  r2 before ' + ' '.join(f"d{x}:{row['r2_before'][str(x)]:.3f}" for x in MAIN))
        for k in KS:
            o = row['k'][str(k)]
            for nm in ('probe', 'current', 'vm0', 'vm1', 'iso0', 'iso1'):
                print(f"  k {k} {nm}: drop {o[nm]['drop']:+.2f} %p, changed {o[nm]['changed']:.4f}, share {o[nm]['share']:.3f}, r2 after "
                      + ' '.join(f"d{x}:{o[nm]['r2_after'][str(x)]:.3f}" for x in MAIN))
            print(f"  k {k} gamma {o['gamma']:.3f}")
    print('smoke: all checks passed')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', choices=('p', 'b'), required=True)
    ap.add_argument('--shard', default=None)
    ap.add_argument('--summarize', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    ag = ap.parse_args()
    if ag.summarize:
        summarize(ag.part)
    elif ag.smoke:
        smoke(ag.part)
    elif ag.shard:
        shard_main(ag.part, ag.shard)
    else:
        raise SystemExit('--part p|b with --shard i/k, --summarize or --smoke')
