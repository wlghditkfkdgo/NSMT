"""fcwhy_linear.py (2026-12-02, exp/f-lif-pop-v3; PROJECT_LOG 12-02 "예측에서 성능이 안 나오는 이유 분석"; user 12-02 "예측에서
성능이 안나오는 이유가 무엇인지 분석해줘"). ANALYSIS ONLY: no network is trained; the only fits are closed-form (ridge) least squares.

Runs: the 'first chain' final LIF SpkMixer of the 11-25 judgment (flif-v1-ett-spkmux-retune/judge.json; ETTh1 / ETTm1 = retuned
finals, ETTh2 / ETTm2 = 11-20 finals), 16 cells x seeds 42 / 7 / 2026 = 48 stored best-validation checkpoints. The seed means of the
logged test MSE must equal judge.json's cell values (else exit 2).

For every run, on the ETT loader's train / val / test splits (StandardScaler of the train split, as the logged metrics), with the
Forecaster's window normalisation (x~ = (x - mu) / sigma per window and channel, channel-independent rows):
  model   the trained network: test MSE / MAE (must equal the logged values, relative 1e-5), train and val MSE
  X       ridge on x~ (the 96 normalised inputs + bias)                    -> a linear forecaster on the same normalised input
  F       ridge on f  (the head input: the body's per-token spikes, N*D, averaged over T, + bias)  -> best linear head on these spikes
  XF      ridge on [x~, f]                                                 -> what the spikes add to a linear map of the input
  surrogate  ridge from x~ to the network's own normalised output (fit on train): test R^2 = share of the network's forecast that a
          linear function of the input reproduces; MSE(surrogate forecast vs target) on test
All ridge fits minimise the data-scale squared error on the TRAIN split (rows weighted by sigma^2, so the objective is the logged
MSE), bias not penalised, lambda = a * trace(A) / dim with a in ALPHAS chosen by the data-scale validation MSE.
Per cell (seed-independent) also X336: the same linear forecaster with input length 336 (same test targets: the loader's test border
starts seq_len before the test period).
usage (from cinc_mixer_v1/): CUDA_VISIBLE_DEVICES=<g> python -B -W ignore results/check-fcwhy-20261202/fcwhy_linear.py --out <json>
"""
import argparse
import copy
import json
import math
import os
import sys

import torch

C = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, C)
os.chdir(C)
sys.path.append(os.path.join(C, '..', 'forecasting'))
from spikingjelly.clock_driven import functional                 # noqa: E402
from torch.utils.data import DataLoader                          # noqa: E402
from load_model import LOAD_MODEL                               # noqa: E402
from forecast_wrap import Forecaster                            # noqa: E402
from train_forecast import data_args                            # noqa: E402
from data_provider.data_factory import data_provider            # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('--cells', default='')                            # optional subset 'ETTh1:96,ETTm1:720' (smoke)
ap.add_argument('--seeds', default='42,7,2026')
ap.add_argument('--alpha_curve', action='store_true')       # diagnostic: also store val / test MSE, MAE at every alpha (display only)
a = ap.parse_args()
R = os.path.join(C, 'results')
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
ALPHAS = [0.0, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 0.3, 1.0, 3.0, 10.0]   # v2: v1 stopped at 0.1 and chose it for every F / XF fit
J = json.load(open(os.path.join(R, 'flif-v1-ett-spkmux-retune', 'judge.json')))
FINAL = {'ETTh1': J['final_tags']['a']['ETTh1'], 'ETTm1': J['final_tags']['a']['ETTm1'],
         'ETTh2': 'spkmx_lif_muxlin_iand_lr0.0005_L1_pt16_wd0.1', 'ETTm2': 'spkmx_lif_muxlin_iand_lr0.0001_L1_pt16_mlp2_wd0.1'}
SUITES = ['flif-v1-ett-spkmux-retune', 'flif-v1-ett-spkmux-full16', 'flif-v1-ett-spkmux-ettune']
CELLS = [(d, h) for d in ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2') for h in ('96', '192', '336', '720')]
if a.cells:
    CELLS = [tuple(c.split(':')) for c in a.cells.split(',')]
SEEDS = a.seeds.split(',')

rows = []
for s in SUITES:
    for l in open(os.path.join(R, s, 'raw.txt')):
        if l.startswith('RESULT'):
            r = dict(t.split('=', 1) for t in l.split()[1:] if '=' in t)
            if r.get('ds') in FINAL and r.get('tag') == FINAL[r['ds']]:
                rows.append(r)
runs = {}
for ds, pl in CELLS:
    rs = [r for r in rows if r['ds'] == ds and r['pl'] == pl]
    if sorted(r['seed'] for r in rs) != sorted(['42', '7', '2026']):
        sys.exit(f'STOP: {ds} H{pl}: seeds {sorted(r["seed"] for r in rs)} (want 42 / 7 / 2026 once each)')
    m = sum(float(r['mse']) for r in rs) / 3
    if abs(m - J['models']['first']['cells'][f'{ds} {pl}']['mse']) > 1e-9:
        sys.exit(f'STOP: {ds} H{pl}: seed-mean MSE {m} != judge {J["models"]["first"]["cells"][f"{ds} {pl}"]["mse"]}')
    for r in rs:
        if r['seed'] in SEEDS:
            runs[(ds, pl, r['seed'])] = r
print(f'{len(runs)} runs; seed means equal judge.json for {len(CELLS)} cells', flush=True)


def loader(cfg, flag, seq_len=None):
    c = copy.copy(cfg)
    if seq_len is not None:
        c.seq_len = seq_len
    ds, _ = data_provider(data_args(c, c), flag)
    return DataLoader(ds, batch_size=512, shuffle=False, num_workers=0, drop_last=False)


def norm(x):                                                      # the Forecaster's window normalisation, rows [B*C, L]
    B, L, Cn = x.shape
    mu = x.mean(1, keepdim=True)
    xc = x - mu
    sd = torch.sqrt(torch.var(xc, dim=1, keepdim=True, unbiased=False) + 1e-5)
    xt = (xc / sd).permute(0, 2, 1).reshape(B * Cn, L)
    return xt, mu.permute(0, 2, 1).reshape(B * Cn, 1), sd.permute(0, 2, 1).reshape(B * Cn, 1)


def tgt(y, H):                                                    # [B, H, C] -> rows [B*C, H]
    y = y[:, -H:, :]
    return y.permute(0, 2, 1).reshape(-1, H)


@torch.no_grad()
def passes(model, dl, H, keep):
    """One pass over a split. Yields per batch: x~ [R, L], f [R, N*D] (or None), model normalised output [R, H] (or None), mu, sd,
    y [R, H] (data scale). keep: whether to run the network."""
    for x, y, _, _ in dl:
        x = x.float().to(dev); y = y.float().to(dev)
        xt, mu, sd = norm(x)
        f = out = None
        if keep:
            z = xt.unsqueeze(1)
            f = model.features(z).reshape(xt.shape[0], -1)
            out = model.head(f)
            functional.reset_net(model)
        yield xt.double(), (None if f is None else f.double()), (None if out is None else out.double()), mu.double(), sd.double(), tgt(y, H).double()


class Ridge:
    """Weighted least squares with sufficient statistics; weight = sigma^2 so the objective is the data-scale squared error."""
    def __init__(self, d, H):
        self.A = torch.zeros(d + 1, d + 1, dtype=torch.float64, device=dev)
        self.B = torch.zeros(d + 1, H, dtype=torch.float64, device=dev)
        self.yy = 0.
        self.n = 0

    def add(self, phi, t, w):
        p = torch.cat([phi, torch.ones(phi.shape[0], 1, dtype=phi.dtype, device=dev)], 1)
        pw = p * w
        self.A += pw.T @ p
        self.B += pw.T @ t
        self.yy += float((w * t * t).sum())
        self.n += t.numel()

    def solve(self, alpha):
        d = self.A.shape[0] - 1
        lam = alpha * float(torch.diagonal(self.A)[:d].sum()) / d
        P = torch.eye(d + 1, dtype=torch.float64, device=dev) * lam
        P[d, d] = 0.
        th = torch.linalg.solve(self.A + P, self.B)
        train_mse = (self.yy - 2 * float((th * self.B).sum()) + float((th * (self.A @ th)).sum())) / self.n
        return th, train_mse


def pred(th, phi):
    return torch.cat([phi, torch.ones(phi.shape[0], 1, dtype=phi.dtype, device=dev)], 1) @ th


def metrics_store(store, th_by_set):
    """store: list of (dict of feature tensors, mu, sd, y); returns {set: (mse, mae)} in data scale."""
    out = {}
    for k, th in th_by_set.items():
        se = ae = n = 0.
        for feats, mu, sd, y in store:
            p = pred(th, feats[k]) * sd + mu
            d = p - y
            se += float((d * d).sum()); ae += float(d.abs().sum()); n += d.numel()
        out[k] = (se / n, ae / n)
    return out


def fit_sets(train_stats, val_store, test_store, sets):
    res = {}
    curve = {}
    for k in sets:
        best = None
        for al in ALPHAS:
            try:
                th, tr = train_stats[k].solve(al)
            except Exception:                                     # singular at alpha 0
                continue
            if not torch.isfinite(th).all():
                continue
            v = metrics_store(val_store, {k: th})[k]
            if a.alpha_curve:
                curve.setdefault(k, []).append(dict(alpha=al, train_mse=tr, val_mse=v[0], val_mae=v[1],
                                                    test=metrics_store(test_store, {k: th})[k]))
            if best is None or v[0] < best[1][0]:
                best = (al, v, th, tr)
        if best is None:
            sys.exit(f'STOP: no finite ridge solution for {k}')
        te = metrics_store(test_store, {k: best[2]})[k]
        if a.alpha_curve:
            res.setdefault('curve', {})[k] = curve.get(k, [])
        res[k] = dict(alpha=best[0], train_mse=best[3], val_mse=best[1][0], val_mae=best[1][1], test_mse=te[0], test_mae=te[1])
    return res


def linear_only(cfg, H, seq_len):
    """X ridge for one (dataset, H, input length), seed-independent."""
    st = {'X': Ridge(seq_len, H)}
    for xt, _, _, mu, sd, y in passes(None, loader(cfg, 'train', seq_len), H, False):
        st['X'].add(xt, (y - mu) / sd, sd * sd)
    stores = {}
    for fl in ('val', 'test'):
        stores[fl] = [({'X': xt}, mu, sd, y) for xt, _, _, mu, sd, y in passes(None, loader(cfg, fl, seq_len), H, False)]
    return fit_sets(st, stores['val'], stores['test'], ['X'])['X']


results, lin = [], {}
for (ds, pl, seed), r in sorted(runs.items(), key=lambda kv: (kv[0][0], int(kv[0][1]), kv[0][2])):
    cfg = argparse.Namespace(**torch.load(os.path.join(r['dir'], 'model_state', 'config.pt'), map_location='cpu'))
    cfg.device = dev
    H = int(cfg.pred_len)
    model = Forecaster(LOAD_MODEL[cfg.model](cfg, True), cfg.embed_dim, cfg.pred_len, bias=cfg.bias,
                       head_kind=getattr(cfg, 'fc_head', 'flat'))
    model.load_state_dict(torch.load(os.path.join(r['dir'], 'model_state', 'checkpoint.pth'), map_location='cpu'))
    model = model.to(dev).eval(); model.train_mode = 'testing'
    L = int(cfg.seq_len)
    dF = None
    st = None
    mtr = [0., 0]
    for xt, f, out, mu, sd, y in passes(model, loader(cfg, 'train'), H, True):
        if st is None:
            dF = f.shape[1]
            st = {'X': Ridge(L, H), 'F': Ridge(dF, H), 'XF': Ridge(L + dF, H), 'S': Ridge(L, H)}
        t = (y - mu) / sd
        w = sd * sd
        st['X'].add(xt, t, w); st['F'].add(f, t, w); st['XF'].add(torch.cat([xt, f], 1), t, w)
        st['S'].add(xt, out, torch.ones_like(w))                  # surrogate: unweighted fit to the network's normalised output
        d = out * sd + mu - y
        mtr[0] += float((d * d).sum()); mtr[1] += d.numel()
    stores = {}
    mval = {}
    for fl in ('val', 'test'):
        sto = []
        se = ae = n = 0.
        for xt, f, out, mu, sd, y in passes(model, loader(cfg, fl), H, True):
            sto.append(({'X': xt, 'F': f, 'XF': torch.cat([xt, f], 1), 'S': xt, 'out': out}, mu, sd, y))
            d = out * sd + mu - y
            se += float((d * d).sum()); ae += float(d.abs().sum()); n += d.numel()
        stores[fl] = sto
        mval[fl] = (se / n, ae / n)
    if not (math.isfinite(mval['test'][0]) and abs(mval['test'][0] - float(r['mse'])) <= 1e-5 * float(r['mse'])):
        sys.exit(f'STOP: {ds} H{pl} seed {seed}: recomputed test MSE {mval["test"][0]} != logged {r["mse"]}')
    fits = fit_sets(st, stores['val'], stores['test'], ['X', 'F', 'XF'])
    # surrogate: alpha by validation fit to the network output (unweighted, normalised space); R^2 and target error on test
    best = None
    for al in ALPHAS:
        try:
            th, _ = st['S'].solve(al)
        except Exception:
            continue
        if not torch.isfinite(th).all():
            continue
        num = sum(float(((pred(th, fe['S']) - fe['out']) ** 2).sum()) for fe, _, _, _ in stores['val'])
        if best is None or num < best[1]:
            best = (al, num, th)
    th = best[2]
    num = sum(float(((pred(th, fe['S']) - fe['out']) ** 2).sum()) for fe, _, _, _ in stores['test'])
    allo = torch.cat([fe['out'] for fe, _, _, _ in stores['test']])
    den = float(((allo - allo.mean(0, keepdim=True)) ** 2).sum())
    se = ae = n = 0.
    for fe, mu, sd, y in stores['test']:
        d = pred(th, fe['S']) * sd + mu - y
        se += float((d * d).sum()); ae += float(d.abs().sum()); n += d.numel()
    sur = dict(alpha=best[0], test_r2=1 - num / den, test_mse=se / n, test_mae=ae / n)
    if (ds, pl) not in lin:
        lin[(ds, pl)] = {'X336': linear_only(cfg, H, 336)}
    o = dict(ds=ds, pl=pl, seed=seed, tag=r['tag'], n_tokens_x_dim=dF, model=dict(train_mse=mtr[0] / mtr[1], val_mse=mval['val'][0],
             val_mae=mval['val'][1], test_mse=mval['test'][0], test_mae=mval['test'][1]), ridge=fits, surrogate=sur, **lin[(ds, pl)])
    results.append(o)
    print(f'{ds} H{pl} seed {seed}: model test {o["model"]["test_mse"]:.4f} (train {o["model"]["train_mse"]:.4f}, val {o["model"]["val_mse"]:.4f}) | '
          f'X {fits["X"]["test_mse"]:.4f} F {fits["F"]["test_mse"]:.4f} XF {fits["XF"]["test_mse"]:.4f} X336 {o["X336"]["test_mse"]:.4f} | '
          f'surrogate R2 {sur["test_r2"]:.4f} mse {sur["test_mse"]:.4f} | dims {dF}', flush=True)
    del model, stores, st
    torch.cuda.empty_cache()
json.dump(dict(runs=results, alphas=ALPHAS, suites=SUITES, final=FINAL), open(a.out, 'w'), indent=1)
print('done', len(results))
