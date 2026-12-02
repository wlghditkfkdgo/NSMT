"""MODI 2026-12-02 (AD batch, design check; no training): does the Neocortex readout reach the output? For (a) a stored ETT model (pop LIF (나), ETTh1 H96 seed 42, flif-v1-ett-m1), (b) the same ETT config at random init, (c) the AD SMD config at random init, (d) the 1-epoch AD SMD smoke weights: the largest output change when the Neocortex readout is zeroed or scaled (x10 + 3), on random input.
usage (anomaly_detection folder): python diag_neo_reach.py <ETT run dir> <AD smoke run dir>
prints max |output change| when the Neocortex readout is zeroed / scaled."""
import os, sys, glob, torch
from types import SimpleNamespace as NS
C = '/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification'
sys.path.insert(0, C); sys.path.append(os.path.join(C, '..', 'forecasting')); os.chdir(C)
from spikingjelly.clock_driven import functional
from load_model import LOAD_MODEL
from forecast_wrap import Forecaster

def probe(m, body, x, tag):
    orig = body.neo_forward
    with torch.no_grad():
        y0 = m(x); functional.reset_net(m)
        body.neo_forward = lambda *aa, **kk: (lambda r: (r[0], torch.zeros_like(r[1])))(orig(*aa, **kk))
        y2 = m(x); functional.reset_net(m)
        body.neo_forward = lambda *aa, **kk: (lambda r: (r[0], r[1] * 10 + 3))(orig(*aa, **kk))
        y3 = m(x); functional.reset_net(m)
    body.neo_forward = orig
    print(f'{tag}: zeroed {float((y0 - y2).abs().max()):.3g}  scaled {float((y0 - y3).abs().max()):.3g}  (output mean|.| {float(y0.abs().mean()):.3g})', flush=True)

def build(d, H, ck, init=False):
    cfg = torch.load(os.path.join(d, 'model_state', 'config.pt'), map_location='cpu')
    a = NS(**dict(cfg, device='cuda'))
    torch.manual_seed(0)
    body = LOAD_MODEL[a.model](a, True)
    m = Forecaster(body, a.embed_dim, H, bias=a.bias, seq_len=a.seq_len)
    if not init:
        m.load_state_dict(torch.load(os.path.join(d, 'model_state', ck), map_location='cpu'))
    m = m.cuda().eval(); m.train_mode = 'testing'
    return m, body, a

ett, ad = sys.argv[1], sys.argv[2]
m, b, a = build(ett, a_pl := int(torch.load(os.path.join(ett, 'model_state', 'config.pt'), map_location='cpu')['pred_len']), 'checkpoint.pth')
probe(m, b, torch.randn(8, a.seq_len, 7, device='cuda'), f'ETT stored {a.data} H{a_pl}')
m, b, a = build(ett, a_pl, 'checkpoint.pth', init=True)
probe(m, b, torch.randn(8, a.seq_len, 7, device='cuda'), 'ETT config, random init')
m, b, a = build(ad, 100, 'best+model.pt', init=True)
probe(m, b, torch.randn(8, 100, 38, device='cuda'), 'AD SMD config, random init')
m, b, a = build(ad, 100, 'best+model.pt')
probe(m, b, torch.randn(8, 100, 38, device='cuda'), 'AD SMD smoke weights')
