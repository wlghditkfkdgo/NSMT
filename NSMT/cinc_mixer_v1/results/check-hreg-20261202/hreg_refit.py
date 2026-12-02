"""hreg_refit.py (2026-12-02, exp/f-lif-pop-v3; PROJECT_LOG 12-02 "(A) head regularisation, part 1" pre-registration; user 12-02 "(A)").
Part 1 = the frozen-body version of (A): the spiking body of each stored checkpoint is NOT trained; only the forecast head
(Linear(N*D -> H), no bias, as trained) is trained again on the cached head inputs, with the training loss of the run (data-scale L1)
and AdamW weight decay on the head only.

Runs: the 48 stored best-validation checkpoints of the 'first chain' final LIF SpkMixer (16 ETT cells x seeds 42 / 7 / 2026; the
same rows as results/check-fcwhy-20261202; seed means must equal flif-v1-ett-spkmux-retune/judge.json, else exit 2).
Per run: head inputs f (per-token spikes averaged over T, N*D values; eval mode = the test path), window mean mu / std sigma and targets
y of the ETT loader's train / val / test splits are cached once. Arms:
  keep    the trained head (no refit); its recomputed test MSE must equal the logged one (relative 1e-5), else exit 2
  wd_run  refit with the run's own weight decay (0.06 / 0.1): control for 'more head training' without more regularisation
  0.3, 1, 3, 10, 30   refit with that AdamW weight decay on the head
Refit: start from the trained head; AdamW(lr = the run's lr, constant), batches of 64 windows (all channels) in a random window order
(generator seeded by the run seed and the epoch), loss = mean |head(f) * sigma + mu - y| (= nn.L1Loss of the trained Forecaster);
at most 30 epochs, early stopping on the validation MAE (patience 3); the arm's head = its best-validation epoch (epoch >= 0).
Recorded per arm: validation MAE / MSE, test MSE / MAE, train MAE, epochs, best epoch, head weight RMS.
Energy: the body's spikes and the head's shape are unchanged, so the syops count (synaptic energy) is the logged one for every arm.
--check runs the pre-training checks on the first run: (c1) cached-feature forecast = Forecaster forward (max abs diff),
(c2) an arm with lr 0 reproduces 'keep' exactly, (c3) the same arm twice gives identical heads. Exit 2 on failure.
--save_dir <dir> (added 12-02 21:xx after the user adopted head weight decay 3; default off = the part-1 behaviour unchanged): saves every
refit arm's head weight to <dir>/<ds>_H<pl>_seed<seed>_wd<arm>.pt and evaluates it through the full Forecaster forward on the whole test
loader (the normal model path, not the cached features); records fwd_test_mse / fwd_test_mae in the arm; exit 2 if they differ from the
cached-feature test values by more than relative 1e-5.
usage (from cinc_mixer_v1/): CUDA_VISIBLE_DEVICES=<g> python -B -W ignore results/check-hreg-20261202/hreg_refit.py --out <json> [--check] [--save_dir <dir>]
"""
import argparse
import copy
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
ap.add_argument('--out', required=True)
ap.add_argument('--cells', default='')
ap.add_argument('--seeds', default='42,7,2026')
ap.add_argument('--arms', default='keep,wd_run,0.3,1,3,10,30')
ap.add_argument('--check', action='store_true')
ap.add_argument('--save_dir', default='')
a = ap.parse_args()
R = os.path.join(C, 'results')
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
MAX_EP, PAT, BW = 30, 3, 64
J = json.load(open(os.path.join(R, 'flif-v1-ett-spkmux-retune', 'judge.json')))
FINAL = {'ETTh1': J['final_tags']['a']['ETTh1'], 'ETTm1': J['final_tags']['a']['ETTm1'],
         'ETTh2': 'spkmx_lif_muxlin_iand_lr0.0005_L1_pt16_wd0.1', 'ETTm2': 'spkmx_lif_muxlin_iand_lr0.0001_L1_pt16_mlp2_wd0.1'}
SUITES = ['flif-v1-ett-spkmux-retune', 'flif-v1-ett-spkmux-full16', 'flif-v1-ett-spkmux-ettune']
CELLS = [(d, h) for d in ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2') for h in ('96', '192', '336', '720')]
if a.cells:
    CELLS = [tuple(c.split(':')) for c in a.cells.split(',')]
SEEDS = a.seeds.split(',')
ARMS = a.arms.split(',')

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
        sys.exit(f'STOP: {ds} H{pl}: seeds {sorted(r["seed"] for r in rs)}')
    if abs(sum(float(r['mse']) for r in rs) / 3 - J['models']['first']['cells'][f'{ds} {pl}']['mse']) > 1e-9:
        sys.exit(f'STOP: {ds} H{pl}: seed-mean MSE != judge.json')
    for r in rs:
        if r['seed'] in SEEDS:
            runs[(ds, pl, r['seed'])] = r
print(f'{len(runs)} runs, arms {ARMS}', flush=True)


@torch.no_grad()
def cache(model, cfg, flag, H):
    ds_, _ = data_provider(data_args(cfg, cfg), flag)
    dl = DataLoader(ds_, batch_size=256, shuffle=False, num_workers=0, drop_last=False)
    F, S, M, Y = [], [], [], []
    for x, y, _, _ in dl:
        x = x.float().to(dev); y = y.float().to(dev)[:, -H:, :]
        B, L, Cn = x.shape
        mu = x.mean(1, keepdim=True); xc = x - mu
        sd = torch.sqrt(torch.var(xc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        z = (xc / sd).permute(0, 2, 1).reshape(B * Cn, 1, L)
        f = model.features(z).reshape(B, Cn, -1)
        functional.reset_net(model)
        F.append(f); S.append(sd.permute(0, 2, 1)); M.append(mu.permute(0, 2, 1)); Y.append(y.permute(0, 2, 1))
    return torch.cat(F), torch.cat(S), torch.cat(M), torch.cat(Y)    # [Nw, C, dF], [Nw, C, 1], [Nw, C, 1], [Nw, C, H]


def forecast(W, F, S, M):
    return (F @ W.T) * S + M                                      # [Nw, C, H], data scale


@torch.no_grad()
def ev(W, split):
    F, S, M, Y = split
    se = ae = 0.
    for i in range(0, F.shape[0], 1024):
        d = (forecast(W, F[i:i + 1024], S[i:i + 1024], M[i:i + 1024]) - Y[i:i + 1024]).double()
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
        order = torch.randperm(F.shape[0], generator=g).to(dev)
        for i in range(0, F.shape[0], BW):
            idx = order[i:i + BW]
            loss = (forecast(W, F[idx], S[idx], M[idx]) - Y[idx]).abs().mean()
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
def fwd_test(model, cfg, W, H):                                  # whole test loader through Forecaster.forward with head weight W
    W_orig = model.head.weight.detach().clone()
    model.head.weight.copy_(W)
    ds_, _ = data_provider(data_args(cfg, cfg), 'test')
    se = ae = 0.; n = 0
    for x, y, _, _ in DataLoader(ds_, batch_size=256, shuffle=False, num_workers=0, drop_last=False):
        d = (model(x.float().to(dev)) - y.float().to(dev)[:, -H:, :]).double()
        functional.reset_net(model)
        se += float((d * d).sum()); ae += float(d.abs().sum()); n += d.numel()
    model.head.weight.copy_(W_orig)
    return se / n, ae / n


out = []
for k, ((ds, pl, seed), r) in enumerate(sorted(runs.items(), key=lambda kv: (kv[0][0], int(kv[0][1]), kv[0][2]))):
    t0 = time.time()
    cfg = argparse.Namespace(**torch.load(os.path.join(r['dir'], 'model_state', 'config.pt'), map_location='cpu'))
    cfg.device = dev
    H = int(cfg.pred_len)
    model = Forecaster(LOAD_MODEL[cfg.model](cfg, True), cfg.embed_dim, cfg.pred_len, bias=cfg.bias)
    model.load_state_dict(torch.load(os.path.join(r['dir'], 'model_state', 'checkpoint.pth'), map_location='cpu'))
    model = model.to(dev).eval(); model.train_mode = 'testing'
    if model.head.bias is not None:
        sys.exit(f'STOP: {ds} H{pl} seed {seed}: head has a bias (this script refits a bias-free head)')
    tr, va, te = (cache(model, cfg, f, H) for f in ('train', 'val', 'test'))
    W0 = model.head.weight.detach().clone()
    k_te = ev(W0, te)
    if not (math.isfinite(k_te[0]) and abs(k_te[0] - float(r['mse'])) <= 1e-5 * float(r['mse'])):
        sys.exit(f'STOP: {ds} H{pl} seed {seed}: keep test MSE {k_te[0]} != logged {r["mse"]}')
    if a.check and k == 0:
        ds_, _ = data_provider(data_args(cfg, cfg), 'test')
        x, y, _, _ = next(iter(DataLoader(ds_, batch_size=64, shuffle=False)))
        with torch.no_grad():
            full = model(x.float().to(dev))                       # [B, H, C]
            functional.reset_net(model)
        mine = forecast(W0, te[0][:64], te[1][:64], te[2][:64]).permute(0, 2, 1)
        dmax = float((full - mine).abs().max())
        print(f'(c1) cached-feature forecast vs Forecaster forward: max abs diff {dmax:.3e}', flush=True)
        if dmax > 1e-4:
            sys.exit('STOP: (c1) failed')
        W_lr0, _, _ = refit(W0, tr, va, 0.0, 1.0, seed)
        same = torch.equal(W_lr0, W0)
        print(f'(c2) lr 0 refit reproduces the trained head exactly: {same}', flush=True)
        if not same:
            sys.exit('STOP: (c2) failed')
        Wa, ea, _ = refit(W0, tr, va, float(cfg.lr), 1.0, seed)
        Wb, eb, _ = refit(W0, tr, va, float(cfg.lr), 1.0, seed)
        same = torch.equal(Wa, Wb) and ea == eb
        print(f'(c3) the same refit twice gives identical heads: {same} (best epoch {ea}, changed from trained: {not torch.equal(Wa, W0)})', flush=True)
        if not same or torch.equal(Wa, W0):
            sys.exit('STOP: (c3) failed (non-deterministic, or the refit did not change the head)')
    o = dict(ds=ds, pl=pl, seed=seed, tag=r['tag'], lr=float(cfg.lr), wd_run=float(cfg.weight_decay), logged_mse=float(r['mse']),
             logged_mae=float(r['mae']), syn_energy_uJ=float(r['syn_energy_uJ']), dF=int(W0.shape[1]), arms={})
    for arm in ARMS:
        if arm == 'keep':
            W, be, ne = W0, None, 0
        else:
            wd = float(cfg.weight_decay) if arm == 'wd_run' else float(arm)
            W, be, ne = refit(W0, tr, va, float(cfg.lr), wd, seed)
        v, t, trm = ev(W, va), ev(W, te), ev(W, tr)
        o['arms'][arm] = dict(val_mse=v[0], val_mae=v[1], test_mse=t[0], test_mae=t[1], train_mae=trm[1], best_epoch=be, epochs=ne,
                              head_rms=float(W.pow(2).mean().sqrt()))
        if a.save_dir and arm != 'keep':
            fw = fwd_test(model, cfg, W, H)
            o['arms'][arm]['fwd_test_mse'], o['arms'][arm]['fwd_test_mae'] = fw
            if not all(math.isfinite(x) and abs(x - y) <= 1e-5 * abs(y) for x, y in zip(fw, t)):
                sys.exit(f'STOP: {ds} H{pl} seed {seed} arm {arm}: forward test {fw} != cached-feature test {t}')
            os.makedirs(a.save_dir, exist_ok=True)
            torch.save(dict(weight=W.detach().cpu(), ds=ds, pl=pl, seed=seed, arm=arm, tag=r['tag'], run_dir=r['dir'], lr=float(cfg.lr),
                            test_mse=t[0], test_mae=t[1], fwd_test_mse=fw[0], fwd_test_mae=fw[1], val_mae=v[1], best_epoch=be),
                       os.path.join(a.save_dir, f'{ds}_H{pl}_seed{seed}_wd{arm}.pt'))
    out.append(o)
    print(f'{ds} H{pl} seed {seed} ({time.time() - t0:.0f}s): ' + ' | '.join(
        f'{arm} val {o["arms"][arm]["val_mae"]:.4f} test {o["arms"][arm]["test_mse"]:.4f}/{o["arms"][arm]["test_mae"]:.4f}' for arm in ARMS), flush=True)
    del model, tr, va, te
    if dev == 'cuda':
        torch.cuda.empty_cache()
json.dump(dict(runs=out, arms=ARMS, max_epochs=MAX_EP, patience=PAT, batch_windows=BW, final=FINAL), open(a.out, 'w'), indent=1)
print('done', len(out))
