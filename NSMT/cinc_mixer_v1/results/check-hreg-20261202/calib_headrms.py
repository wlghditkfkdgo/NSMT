# calib_headrms.py (2026-12-02, PROJECT_LOG 12-02 correction; no training): RMS of the trained head weights vs the ridge head refit on the same spikes (alpha 0 / 0.3 / 1 / 3)
import argparse, json, os, sys, copy, torch
C = '/home/yschoi/CLS_spiking_transformer/wt-flif-pop-v3/NSMT/cinc_mixer_v1'
sys.path.insert(0, C); os.chdir(C); sys.path.append(os.path.join(C, '..', 'forecasting'))
from spikingjelly.clock_driven import functional
from torch.utils.data import DataLoader
from load_model import LOAD_MODEL
from forecast_wrap import Forecaster
from train_forecast import data_args
from data_provider.data_factory import data_provider
torch.set_num_threads(8)
J = json.load(open('results/flif-v1-ett-spkmux-retune/judge.json'))
want = sys.argv[1:]  # e.g. ETTh1:96:42
rows = [dict(t.split('=', 1) for t in l.split()[1:] if '=' in t) for l in open('results/flif-v1-ett-spkmux-retune/raw.txt') if l.startswith('RESULT')]
for w in want:
    ds, pl, seed = w.split(':')
    r = [x for x in rows if x['ds'] == ds and x['pl'] == pl and x['seed'] == seed and x['tag'] == J['final_tags']['a'][ds]][0]
    cfg = argparse.Namespace(**torch.load(os.path.join(r['dir'], 'model_state', 'config.pt'), map_location='cpu')); cfg.device = 'cpu'
    m = Forecaster(LOAD_MODEL[cfg.model](cfg, True), cfg.embed_dim, cfg.pred_len, bias=cfg.bias)
    m.load_state_dict(torch.load(os.path.join(r['dir'], 'model_state', 'checkpoint.pth'), map_location='cpu')); m.eval(); m.train_mode = 'testing'
    W = m.head.weight.detach().double()
    print(f'{w}: trained head {tuple(W.shape)} rms {W.pow(2).mean().sqrt():.5f} max {W.abs().max():.4f} | bias {m.head.bias is not None} | wd {cfg.weight_decay} lr {cfg.lr}', flush=True)
    ds_, _ = data_provider(data_args(cfg, cfg), 'train'); dl = DataLoader(ds_, batch_size=512, shuffle=False)
    H = int(cfg.pred_len); A = None
    with torch.no_grad():
        for x, y, _, _ in dl:
            x = x.float(); y = y.float()[:, -H:, :]
            B, L, Cn = x.shape
            mu = x.mean(1, keepdim=True); xc = x - mu; sd = torch.sqrt(torch.var(xc, 1, keepdim=True, unbiased=False) + 1e-5)
            z = (xc / sd).permute(0, 2, 1).reshape(B * Cn, 1, L)
            f = m.features(z).reshape(B * Cn, -1).double(); functional.reset_net(m)
            t = ((y - mu) / sd).permute(0, 2, 1).reshape(B * Cn, H).double(); wt = (sd * sd).permute(0, 2, 1).reshape(B * Cn, 1).double()
            p = torch.cat([f, torch.ones(f.shape[0], 1, dtype=f.dtype)], 1)
            if A is None: A = torch.zeros(p.shape[1], p.shape[1], dtype=torch.float64); Bm = torch.zeros(p.shape[1], H, dtype=torch.float64)
            A += (p * wt).T @ p; Bm += (p * wt).T @ t
    d = A.shape[0] - 1
    for al in (0.0, 0.3, 1.0, 3.0):
        P = torch.eye(d + 1, dtype=torch.float64) * al * float(torch.diagonal(A)[:d].sum()) / d; P[d, d] = 0
        th = torch.linalg.solve(A + P, Bm)
        print(f'   ridge alpha {al}: W rms {th[:d].pow(2).mean().sqrt():.5f} max {th[:d].abs().max():.4f}', flush=True)
