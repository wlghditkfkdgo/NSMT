"""fc_hrefit.py (2026-12-02, exp/f-lif-pop-v3; PROJECT_LOG pre-registration "remaining NSMT forecasting datasets"; user 12-02 "같은
방식으로 ... 남은 예측 데이터셋"): the head refit of results/check-hreg-20261202/hreg_refit.py (part 1, arm '3' = the ETT final of 12-02
21:41) for ONE trained run of any forecasting suite, written for datasets whose cached head inputs do not fit on the GPU.
Differences from hreg_refit.py (the refit itself is the same):
  - the run is found by (suite, tag, ds, pl, seed) in results/<suite>/raw.txt (exactly one RESULT line, else exit 2);
  - head inputs f (per-token spikes averaged over the T time steps, eval mode) are cached on the CPU as uint8 counts f * T; exit 2 if
    any f * T is not an integer in [0, T] (then uint8 would not be exact); window mean / std and targets stay float32 on the CPU;
  - feature caching runs in batches of min(256, max(1, 2048 // channels)) windows (ETT: 256, as hreg_refit.py);
  - evaluation sums run over chunks of min(1024, max(1, 2^28 // (channels * dF))) windows (ETT: 1024, as hreg_refit.py).
Refit (as hreg_refit.py): start from the trained head; AdamW(lr = the run's lr, constant, weight decay = the arm) on the head weight
only; batches of 64 windows (all channels) in the window order torch.randperm(generator seed 1000003 * seed + epoch); loss = mean
|f W^T * sigma + mu - y| (the data-scale L1 of training); at most 30 epochs, early stopping on the validation MAE with patience 3; the
arm's head = its best-validation epoch. Arms: keep (trained head; its test MSE must equal the logged one, relative 1e-5) and 3.
Each refit head is saved (<save_dir>/<ds>_H<pl>_seed<seed>_wd<arm>.pt) and evaluated through the full Forecaster forward on the test
loader (batch = the run's batch size); exit 2 if that differs from the cached-feature test values by more than relative 1e-5.
Energy: spikes and head shape unchanged -> the logged syops energy.
usage (from cinc_mixer_v1/): CUDA_VISIBLE_DEVICES=<g> python -B -W ignore results/check-fcrest-20261202/fc_hrefit.py --suite <suite>
       --tag <tag> --ds <DS> --pl <PL> --seed <S> --out <json> --save_dir <dir> [--arms keep,3]
"""
import argparse
import json
import math
import os
import sys
import time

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
for k in ('suite', 'tag', 'ds', 'pl', 'seed', 'out', 'save_dir'):
    ap.add_argument('--' + k, required=True)
ap.add_argument('--arms', default='keep,3')
a = ap.parse_args()
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
MAX_EP, PAT, BW = 30, 3, 64
ARMS = a.arms.split(',')
if ARMS[0] != 'keep':
    sys.exit('STOP: first arm must be keep')


def stop(m):
    print('STOP: ' + m, flush=True)
    sys.exit(2)


rows = []
for l in open(os.path.join(C, 'results', a.suite, 'raw.txt')):
    if l.startswith('RESULT'):
        r = dict(t.split('=', 1) for t in l.split()[1:] if '=' in t)
        if (r.get('tag'), r.get('ds'), r.get('pl'), r.get('seed')) == (a.tag, a.ds, a.pl, a.seed):
            rows.append(r)
if len(rows) != 1:
    stop(f'{len(rows)} RESULT lines for {a.suite} {a.tag} {a.ds} H{a.pl} seed {a.seed}')
r = rows[0]
t0 = time.time()
cfg = argparse.Namespace(**torch.load(os.path.join(r['dir'], 'model_state', 'config.pt'), map_location='cpu'))
cfg.device = dev
H = int(cfg.pred_len)
model = Forecaster(LOAD_MODEL[cfg.model](cfg, True), cfg.embed_dim, cfg.pred_len, bias=cfg.bias)
model.load_state_dict(torch.load(os.path.join(r['dir'], 'model_state', 'checkpoint.pth'), map_location='cpu'))
model = model.to(dev).eval(); model.train_mode = 'testing'
if model.head.bias is not None:
    stop('head has a bias')
T = int(model.T)


@torch.no_grad()
def cache(flag):
    ds_, _ = data_provider(data_args(cfg, cfg), flag)
    nch = ds_[0][0].shape[1]
    dl = DataLoader(ds_, batch_size=min(256, max(1, 2048 // nch)), shuffle=False, num_workers=0, drop_last=False)
    F, S, M, Y = [], [], [], []
    for x, y, _, _ in dl:
        x = x.float().to(dev); y = y.float().to(dev)[:, -H:, :]
        B, L, Cn = x.shape
        mu = x.mean(1, keepdim=True); xc = x - mu
        sd = torch.sqrt(torch.var(xc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        z = (xc / sd).permute(0, 2, 1).reshape(B * Cn, 1, L)
        f = model.features(z).reshape(B, Cn, -1)
        functional.reset_net(model)
        q = f * T
        qi = torch.round(q)
        if float((q - qi).abs().max()) > 1e-5 or float(qi.min()) < 0 or float(qi.max()) > T:
            stop(f'{flag}: head input * T is not an integer count in [0, {T}] (max dev {float((q - qi).abs().max()):.2e})')
        F.append(qi.to(torch.uint8).cpu()); S.append(sd.permute(0, 2, 1).cpu()); M.append(mu.permute(0, 2, 1).cpu())
        Y.append(y.permute(0, 2, 1).cpu())
    return torch.cat(F), torch.cat(S), torch.cat(M), torch.cat(Y)


def fl(Fu):                                                       # uint8 counts -> the exact float32 spike means
    return Fu.to(dev).float() / T


def forecast(W, F, S, M):
    return (F @ W.T) * S + M


@torch.no_grad()
def ev(W, split):
    F, S, M, Y = split
    ch = min(1024, max(1, 2 ** 28 // (F.shape[1] * F.shape[2])))
    se = ae = 0.
    for i in range(0, F.shape[0], ch):
        d = (forecast(W, fl(F[i:i + ch]), S[i:i + ch].to(dev), M[i:i + ch].to(dev)) - Y[i:i + ch].to(dev)).double()
        se += float((d * d).sum()); ae += float(d.abs().sum())
    n = Y.numel()
    return se / n, ae / n


def refit(W0, tr, va, lr, wd, seed):
    W = torch.nn.Parameter(W0.clone())
    opt = torch.optim.AdamW([W], lr=lr, weight_decay=wd)
    F, S, M, Y = tr
    best, best_W, best_ep, wait, ep = float('inf'), None, -1, 0, 0
    for ep in range(MAX_EP):
        g = torch.Generator().manual_seed(1000003 * int(seed) + ep)
        order = torch.randperm(F.shape[0], generator=g)
        for i in range(0, F.shape[0], BW):
            idx = order[i:i + BW]
            loss = (forecast(W, fl(F[idx]), S[idx].to(dev), M[idx].to(dev)) - Y[idx].to(dev)).abs().mean()
            opt.zero_grad(); loss.backward(); opt.step()
        v = ev(W.detach(), va)[1]
        if v < best:
            best, best_W, best_ep, wait = v, W.detach().clone(), ep, 0
        else:
            wait += 1
            if wait >= PAT:
                break
    return best_W, best_ep, ep + 1


@torch.no_grad()
def fwd_test(W):
    W_orig = model.head.weight.detach().clone()
    model.head.weight.copy_(W)
    ds_, _ = data_provider(data_args(cfg, cfg), 'test')
    se = ae = 0.; n = 0
    for x, y, _, _ in DataLoader(ds_, batch_size=int(cfg.batch_size), shuffle=False, num_workers=0, drop_last=False):
        d = (model(x.float().to(dev)) - y.float().to(dev)[:, -H:, :]).double()
        functional.reset_net(model)
        se += float((d * d).sum()); ae += float(d.abs().sum()); n += d.numel()
    model.head.weight.copy_(W_orig)
    return se / n, ae / n


tr, va, te = cache('train'), cache('val'), cache('test')
tc = time.time() - t0
W0 = model.head.weight.detach().clone()
k_te = ev(W0, te)
if not (math.isfinite(k_te[0]) and abs(k_te[0] - float(r['mse'])) <= 1e-5 * float(r['mse'])):
    stop(f'keep test MSE {k_te[0]} != logged {r["mse"]}')
o = dict(suite=a.suite, ds=a.ds, pl=a.pl, seed=a.seed, tag=a.tag, lr=float(cfg.lr), wd_run=float(cfg.weight_decay), logged_mse=float(r['mse']),
         logged_mae=float(r['mae']), syn_energy_uJ=float(r['syn_energy_uJ']), dF=int(W0.shape[1]), T=T, channels=int(tr[0].shape[1]),
         windows=dict(train=int(tr[0].shape[0]), val=int(va[0].shape[0]), test=int(te[0].shape[0])), cache_s=round(tc, 1), arms={})
for arm in ARMS:
    if arm == 'keep':
        W, be, ne = W0, None, 0
    else:
        W, be, ne = refit(W0, tr, va, float(cfg.lr), float(arm), a.seed)
    v, t, trm = ev(W, va), ev(W, te), ev(W, tr)
    o['arms'][arm] = dict(val_mse=v[0], val_mae=v[1], test_mse=t[0], test_mae=t[1], train_mae=trm[1], best_epoch=be, epochs=ne,
                          head_rms=float(W.pow(2).mean().sqrt()))
    if arm != 'keep':
        fw = fwd_test(W)
        o['arms'][arm]['fwd_test_mse'], o['arms'][arm]['fwd_test_mae'] = fw
        if not all(math.isfinite(x) and abs(x - y) <= 1e-5 * abs(y) for x, y in zip(fw, t)):
            stop(f'arm {arm}: forward test {fw} != cached-feature test {t}')
        os.makedirs(a.save_dir, exist_ok=True)
        torch.save(dict(weight=W.detach().cpu(), suite=a.suite, ds=a.ds, pl=a.pl, seed=a.seed, arm=arm, tag=a.tag, run_dir=r['dir'],
                        lr=float(cfg.lr), test_mse=t[0], test_mae=t[1], fwd_test_mse=fw[0], fwd_test_mae=fw[1], val_mae=v[1], best_epoch=be),
                   os.path.join(a.save_dir, f'{a.ds}_H{a.pl}_seed{a.seed}_wd{arm}.pt'))
o['time_s'] = round(time.time() - t0, 1)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(o, open(a.out, 'w'), indent=1)
print(f'{a.ds} H{a.pl} seed {a.seed} ({o["time_s"]:.0f}s, cache {tc:.0f}s): ' + ' | '.join(
    f'{arm} val {o["arms"][arm]["val_mae"]:.4f} test {o["arms"][arm]["test_mse"]:.4f}/{o["arms"][arm]["test_mae"]:.4f}' for arm in ARMS), flush=True)
