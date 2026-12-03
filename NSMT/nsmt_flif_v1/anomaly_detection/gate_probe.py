"""probe: firing of the hippocampus attention output neuron (data_block.0.ssa.proj_linear.lif) and the effect of zeroing the
Neocortex readout, for random init (train-mode BN = batch statistics, and eval-mode BN) and stored weights (eval), on real data
(first test batch). MODI 2026-12-02 21:15 correction of the 18:52 "closed at init" claim (that one measured eval-mode BN only).
usage (anomaly_detection folder): python gate_probe.py <AD SMD 1-epoch smoke run dir> <ETT run dir (ETTh1 H96 seed 42, flif-v1-ett-m1)>"""
import os, sys, torch
from types import SimpleNamespace as NS
C = '/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification'
sys.path.insert(0, C); sys.path.append(os.path.join(C, '..', 'forecasting')); os.chdir(C)
from spikingjelly.clock_driven import functional
from load_model import LOAD_MODEL
from forecast_wrap import Forecaster
from data_provider.data_factory import data_provider

def build(d, H, ck=None):
    cfg = torch.load(os.path.join(d, 'model_state', 'config.pt'), map_location='cpu')
    a = NS(**dict(cfg, device='cuda'))
    torch.manual_seed(0)
    m = Forecaster(LOAD_MODEL[a.model](a, True), a.embed_dim, H, bias=a.bias, seq_len=a.seq_len)
    if ck:
        m.load_state_dict(torch.load(os.path.join(d, 'model_state', ck), map_location='cpu'))
    return m.cuda(), a

def probe(m, x, train_mode, tag):
    body = m.inner; rec = {}
    h = body.data_block[0].ssa.proj_linear.lif.register_forward_hook(lambda mod, i, o: rec.__setitem__('s', o.detach()))
    m.train(train_mode); m.train_mode = 'training' if train_mode else 'testing'
    orig = body.neo_forward
    with torch.no_grad():
        y0 = m(x); s0 = rec['s']; functional.reset_net(m)
        body.neo_forward = lambda *a_, **k_: (lambda r: (r[0], torch.zeros_like(r[1])))(orig(*a_, **k_))
        y1 = m(x); s1 = rec['s']; functional.reset_net(m)
    del body.neo_forward; h.remove()
    print(f'{tag}: output-neuron firing {100 * float(s0.float().mean()):.3f} % (Neocortex zeroed: {100 * float(s1.float().mean()):.3f} %), '
          f'max output change {float((y0 - y1).abs().max()):.3g}', flush=True)

ad, ett = sys.argv[1], sys.argv[2]
cfg = torch.load(os.path.join(ad, 'model_state', 'config.pt'), map_location='cpu')
dl = data_provider(NS(data=cfg['data'], task_name='anomaly_detection', root_path=cfg['root_path'], seq_len=100, batch_size=64, num_workers=0, embed='timeF', freq='h'), 'test')[1]
x = next(iter(dl))[0].float().cuda()
m, a = build(ad, 100); probe(m, x, True, 'AD SMD random init, training-mode BN (batch statistics)')
m, a = build(ad, 100); probe(m, x, False, 'AD SMD random init, eval-mode BN (untrained running statistics)')
m, a = build(ad, 100, 'best+model.pt'); probe(m, x, False, 'AD SMD after 1 epoch (55 steps), eval')
cfg2 = torch.load(os.path.join(ett, 'model_state', 'config.pt'), map_location='cpu')
from train_forecast import data_args
a2 = NS(**dict(cfg2, device='cuda'))
dl2 = data_provider(data_args(a2, a2), 'test')[1]
x2 = next(iter(dl2))[0].float().cuda()
m, a = build(ett, a2.pred_len); probe(m, x2, True, 'ETT config random init, training-mode BN')
m, a = build(ett, a2.pred_len, 'checkpoint.pth'); probe(m, x2, False, 'ETT trained (ETTh1 H96 seed 42), eval')
