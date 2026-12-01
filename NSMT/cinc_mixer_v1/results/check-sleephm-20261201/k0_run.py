"""k0 helper (2026-12-01, exp/f-lif-pop-v3; PROJECT_LOG "Sleep-EDF SpkMixer order test / ETT token-mean head" pre-registration):
build the default configurations with the model code of --code_dir (the code before the change = a HEAD copy, or the changed
code) at fixed seeds, run fixed inputs in training and evaluation mode, and save every output and parameter to --out. check_k0
compares the two files bit for bit. No data, CPU only.
  cls_spk   SpkMixer LIF muxlin IAND, CinC-like classification (L 3750, patch 64), the MIT-BIH / CinC default readout (token mean)
  cls_ssa   myModel --hippo_ssa --neuron_all lif (SF-de), same input
  fc_spk    Forecaster(flat head) around SpkMixer LIF muxlin IAND (patch 8, L 96, H 96)
  fc_ssa    Forecaster(flat head) around SF-de, same
  fc_spk_tm Forecaster(flat head) around the memoryless SpkMixer (token_memory off)
"""
import argparse
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument('--code_dir', required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args()
sys.path.insert(0, os.path.abspath(a.code_dir))
os.chdir(os.path.abspath(a.code_dir))
import torch                                                     # noqa: E402
from spikingjelly.clock_driven import functional                 # noqa: E402
from load_model import LOAD_MODEL                               # noqa: E402
from forecast_wrap import Forecaster                            # noqa: E402

torch.set_num_threads(4)


def base_args(**kw):
    d = dict(seed=0, keep_ratio=0.15, gating='attn', patch_size=64, embed_dim=48, num_heads=4, num_classes=4, num_channels=1,
             seq_len=3750, mlp_ratios=1, num_layers=1, time_num_layers=2, bias=False, tau=2.0, spk_encoding=False, hippo_T=4,
             mixer='lif', mixer_comb='muxlin', connect_f='IAND', device='cpu')
    d.update(kw)
    return argparse.Namespace(**d)


def run(name, args, fc=False, H=96):
    torch.manual_seed(1234)
    inner = LOAD_MODEL[args.model](args, True)
    m = Forecaster(inner, args.embed_dim, H, bias=args.bias) if fc else inner
    with torch.no_grad():                                         # make the neurons fire (random init alone gives all-zero outputs)
        for mod in m.modules():
            if isinstance(mod, torch.nn.Linear) or isinstance(mod, torch.nn.Conv1d):
                mod.weight.mul_(25.0)
    g = torch.Generator().manual_seed(5)
    x = torch.randn(6, 96, 3, generator=g) if fc else torch.randn(6, 1, args.seq_len, generator=g)
    out = {}
    m.train(); m.train_mode = 'training'
    functional.reset_net(m)
    y = m(x)
    y = y[0] if isinstance(y, tuple) else y
    out['train'] = y.detach().clone()
    functional.reset_net(m)
    for _ in range(3):                                            # BN running statistics from the same input
        m(x); functional.reset_net(m)
    m.eval(); m.train_mode = 'testing'
    with torch.no_grad():
        y = m(x)
    y = y[0] if isinstance(y, tuple) else y
    out['eval'] = y.detach().clone()
    functional.reset_net(m)
    out['params'] = {k: v.detach().clone() for k, v in m.state_dict().items()}
    sd_tr, sd_ev = float(out['train'].std()), float(out['eval'].std())
    print(name, tuple(out['train'].shape), f'train std {sd_tr:.6f} eval std {sd_ev:.6f}', len(out['params']), flush=True)
    if not (sd_tr > 1e-6 and sd_ev > 1e-6):
        sys.exit(f'STOP: {name}: trivial output (train std {sd_tr}, eval std {sd_ev})')
    return out


res = {}
res['cls_spk'] = run('cls_spk', base_args(model='spkMixer'))
res['cls_ssa'] = run('cls_ssa', base_args(model='myModel', hippo_ssa=True, neuron_all='lif'))
res['fc_spk'] = run('fc_spk', base_args(model='spkMixer', patch_size=8, seq_len=96, num_classes=1, embed_dim=32), fc=True)
res['fc_ssa'] = run('fc_ssa', base_args(model='myModel', hippo_ssa=True, neuron_all='lif', patch_size=8, seq_len=96, num_classes=1,
                                        embed_dim=32, num_heads=2), fc=True)
res['fc_spk_tm'] = run('fc_spk_tm', base_args(model='spkMixer', patch_size=8, seq_len=96, num_classes=1, embed_dim=32,
                                              token_memory='off'), fc=True)
torch.save(res, a.out)
print('saved', a.out)
