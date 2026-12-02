"""MODI 2026-12-02 (dhtau, design check before the pre-registration; no training; copied from the scratchpad as run). No training. DH Neocortex firing at initialization (and with the trained nswap weights) under candidate tau inits.
Candidates remap the official uniform draws affinely: p' = lo' + (p - lo) / (hi - lo) * (hi' - lo') (= uniform_(lo', hi') on the
same random numbers). Train-split batches only. usage: python init_fire.py <task ett|mit> <n_batches>"""
import glob
import math
import os
import sys
from types import SimpleNamespace as NS

import torch

CL = '/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification'
sys.path.insert(0, CL)
os.chdir(CL)
from spikingjelly.activation_based import functional  # noqa: E402
from config import set_random_seed  # noqa: E402
from load_model import LOAD_MODEL  # noqa: E402
from layers import DHNeoLayer  # noqa: E402

FC = os.path.join(os.path.dirname(CL), 'forecasting')
L3, L31 = math.log(3.), math.log(31.)
CANDS = {  # name: (branch lo, hi), (soma lo, hi) in parameter units, tau = 1 + exp(p)
    'A official n U(2,6) m U(0,4)': ((2., 6.), (0., 4.)),
    'B n tau 4-32, m official': ((L3, L31), (0., 4.)),
    'C n tau 4-32, m tau 2': ((L3, L31), (0., 0.)),
    'D n tau 1.46-8.39 (taum rule), m tau 2': ((math.log(0.463), math.log(7.385)), (0., 0.)),
}


def remap(model, n_rng, m_rng):
    for mod in model.modules():
        if isinstance(mod, DHNeoLayer):
            with torch.no_grad():
                for p, (lo, hi), (lo2, hi2) in ((mod.dh.tau_n, (2., 6.), n_rng), (mod.dh.tau_m, (0., 4.), m_rng)):
                    p.copy_(lo2 + (p - lo) / (hi - lo) * (hi2 - lo2))


def stats(model, run_fn):
    acc = {}
    hs = []
    for name, mod in model.named_modules():
        if isinstance(mod, DHNeoLayer):
            def fn(md, inp, out, name=name):
                a = acc.setdefault(name, dict(sp=0., n=0, mx=-1e9, q=[]))
                a['sp'] += float(out.sum()); a['n'] += out.numel()
                mm = md._mem_out.detach().float()
                a['mx'] = max(a['mx'], float(mm.max()))
                a['q'].append(float(torch.quantile(mm.flatten()[:200000], 0.99)))
            hs.append(mod.register_forward_hook(fn))
    run_fn()
    for h in hs:
        h.remove()
    return {k: (100 * v['sp'] / v['n'], v['mx'], sum(v['q']) / len(v['q'])) for k, v in acc.items()}


def ett_runs():
    return sorted(glob.glob(os.path.join(FC, 'log', 'flif-v1-ett-nswap', 'ETT*', 'p*', '*', '*rd_dh_memd_p32+seed42+*', 'seed42_*')))


def main():
    task, nb = sys.argv[1], int(sys.argv[2])
    if task == 'ett':
        dirs = ett_runs()
    else:
        dirs = sorted(glob.glob(os.path.join(CL, 'log', 'flif-v1-mitbih-nswap', '**', 'seed42_*_dh_*'), recursive=True))
        dirs = [d for d in dirs if os.path.isdir(os.path.join(d, 'model_state'))]
    print(len(dirs), 'run dirs')
    for d in dirs:
        cfg = torch.load(os.path.join(d, 'model_state', 'config.pt'), map_location='cpu')
        a = NS(**dict(cfg, device='cuda'))
        set_random_seed(int(a.seed))
        if task == 'ett':
            from train_forecast import data_args
            from data_provider.data_factory import data_provider
            from forecast_wrap import Forecaster
            dl = data_provider(data_args(a, a), 'train')[1]
            mk = lambda: Forecaster(LOAD_MODEL[a.model](a, True), a.embed_dim, a.pred_len, bias=a.bias)
            ck = os.path.join(d, 'model_state', 'checkpoint.pth')
            strict = True
        else:
            from dataloader import create_loader
            dl = create_loader(train=True, batch_size=a.batch_size, num_classes=a.num_classes,
                               data_root=a.root_path + '/5class_mitbih_train_7_187.csv', train_val_ratio=None, data_window_size=187,
                               sampling='None', num_workers=0)
            dl = dl[0] if isinstance(dl, tuple) else dl
            mk = lambda: LOAD_MODEL[a.model](a, True)
            ck = os.path.join(d, 'model_state', 'best+model.pt')
            strict = False
        set_random_seed(int(a.seed))
        base = mk()
        init_sd = {k: v.clone() for k, v in base.state_dict().items()}
        batches = []
        for i, b in enumerate(dl):
            if i >= nb:
                break
            batches.append(b[0].float())

        def run_on(model):
            def f():
                model.cuda().eval(); model.train_mode = 'testing'
                functional.reset_net(model)
                with torch.no_grad():
                    for x in batches:
                        model(x.cuda()); functional.reset_net(model)
            return f
        print('==', d.split('/log/')[1][:60], '| batches', len(batches))
        for cname, (nr, mr) in CANDS.items():
            m = mk(); m.load_state_dict(init_sd); remap(m, nr, mr)
            r = stats(m, run_on(m))
            print(f'  init  {cname:42s} ' + ' | '.join(f'{k.split(".")[-1] if "Mem" in k else "in"} {v[0]:.3f}% max {v[1]:.2f} q99 {v[2]:.2f}'
                                                       for k, v in r.items()))
        m = mk()
        w = torch.load(ck, map_location='cpu')
        m.load_state_dict(w, strict=strict)
        r = stats(m, run_on(m))
        print(f'  TRAINED (official init)                      ' + ' | '.join(
            f'{k.split(".")[-1] if "Mem" in k else "in"} {v[0]:.3f}% max {v[1]:.2f} q99 {v[2]:.2f}' for k, v in r.items()))


if __name__ == '__main__':
    main()
