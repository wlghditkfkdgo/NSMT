"""MODI 2026-12-02 (neuron swap, no training): build the new models from the runners' argument lists, one forward / backward / AdamW
step on random input (batch 4), and compare the DH model with the pop LIF memd model built from the same seed (RNG state after
construction and every non-Neocortex parameter identical). Written in the session scratchpad as build_test.py and run there and on the
merged repository code (same 30 PASS lines); the argument lists are the python command lines the runners gave to a fake python
(results/checks-nswap/{ett_lines.txt, mit_lines.txt}; their --log_dir paths point to a scratch folder and are not written).
usage (classification folder, PYTHONPATH=.): python check_nswap_build.py results/checks-nswap/ett_lines.txt results/checks-nswap/mit_lines.txt
(output of the repository run: results/checks-nswap/check_nswap_build.out)"""
import shlex
import sys

import torch
from spikingjelly.clock_driven import functional

FAILS = []


def ok(name, cond, info=''):
    print(f'{"PASS" if cond else "FAIL"} {name} {info}', flush=True)
    if not cond:
        FAILS.append(name)


def parse(line, ett):
    argv = shlex.split(line)[1:]
    sys.argv = ['x'] + argv
    from config import Config, parse_arguments
    if ett:
        import train_forecast as tf
        fc = tf.split_args()
    cfg = parse_arguments(); args = Config(); args.set_args(cfg)
    if ett:
        for k, v in vars(fc).items():
            setattr(args, k, v)
        args.num_classes, args.num_channels = 1, 1
        return args, fc
    return args, None


def build(args, fc, ett):
    from config import set_random_seed
    from load_model import LOAD_MODEL
    set_random_seed(args.seed)
    if ett:
        from forecast_wrap import Forecaster
        m = Forecaster(LOAD_MODEL[args.model](args, True), args.embed_dim, fc.pred_len, bias=args.bias, head_kind='flat', head_dim=8,
                       seq_len=args.seq_len, head_dropout=0.)
    else:
        m = LOAD_MODEL[args.model](args, True)
    return m.to('cuda'), torch.get_rng_state()


def step(m, args, ett):
    from utils import make_adamw
    from layers import dh_layers
    opt = make_adamw(m, args.lr, args.weight_decay, bool(int(getattr(args, 'wd_exclude_1d', 0))), tau_lr=float(getattr(args, 'tau_lr', 0.) or 0.))
    m.train(); m.train_mode = 'training'
    x = torch.randn(4, args.seq_len, 1, device='cuda') if ett else torch.randn(4, 1, args.seq_len, device='cuda')
    out = m(x)
    o = out[0] if isinstance(out, tuple) else out
    loss = o.float().pow(2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    for L in dh_layers(m):
        L.apply_mask()
    functional.reset_net(m)
    return opt, o


def main():
    ett_lines = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    mit_lines = [l.strip() for l in open(sys.argv[2]) if l.strip()]
    from layers import dh_layers, DHNeoLayer
    for ett, lines in ((True, ett_lines), (False, mit_lines)):
        for line in lines:
            tag = ('ETT ' if ett else 'MIT ') + shlex.split(line)[shlex.split(line).index('--tag') + 1]
            try:
                args, fc = parse(line, ett)
                m, rng = build(args, fc, ett)
                opt, o = step(m, args, ett)
            except Exception as e:
                import traceback; traceback.print_exc()
                ok(f'{tag}: build + step', False, repr(e)[:300]); continue
            ok(f'{tag}: build + step', bool(torch.isfinite(o).all()), f'out {tuple(o.shape)}, groups {[(len(g["params"]), g["lr"], g["weight_decay"]) for g in opt.param_groups]}')
            dl = dh_layers(m)
            if '--neo_dh' in line:
                ok(f'{tag}: 3 DH layers (embedding + 2 time_block)', len(dl) == 3 and type(m.inner.encoding_neo).__name__ == 'DHEmbedding' if ett else
                   len(dl) == 3 and type(m.encoding_neo).__name__ == 'DHEmbedding', str(len(dl)))
                ok(f'{tag}: masks hold after the step', all(float((L.dh.dense.weight * (1 - L.mask)).abs().max()) == 0. for L in dl))
                tg = opt.param_groups[-1]
                names = {id(p): n for n, p in m.named_parameters()}
                ok(f'{tag}: last group = the 6 DH tau tensors, lr 0.02, wd 0', tg['lr'] == 0.02 and tg['weight_decay'] == 0. and
                   sorted(names[id(p)].rsplit('.', 1)[-1] for p in tg['params']) == ['tau_m'] * 3 + ['tau_n'] * 3)
                # the same command without --neo_dh 1 --tau_lr 0.02: every other parameter starts equal, same RNG state after construction
                base = line.replace(' --neo_dh 1 --tau_lr 0.02', '')
                a2, f2 = parse(base, ett)
                m2, rng2 = build(a2, f2, ett)
                ok(f'{tag}: global RNG state after construction = pop LIF memd model', torch.equal(rng, rng2))
                p1 = dict(m.named_parameters()); p2 = dict(m2.named_parameters())
                common = [k for k in p1 if k in p2]
                neo = ('encoding_neo.', 'time_block.')
                outside = [k for k in p1 if not any(x in k for x in neo)]
                same = all(k in p2 for k in outside)
                ok(f'{tag}: every non-Neocortex parameter exists in both', same, f'{len(outside)} tensors')
                # compare initial values: rebuild the DH model fresh (the one above took a step)
                m1b, _ = build(*parse(line, ett), ett)
                q1 = dict(m1b.named_parameters())
                ok(f'{tag}: every non-Neocortex parameter starts equal', all(torch.equal(q1[k], p2[k]) for k in outside))
                ok(f'{tag}: Neocortex parameters are only DH ones', all(('.dh.' in k) for k in q1 if any(x in k for x in neo)),
                   str([k for k in q1 if any(x in k for x in neo)][:6]))
            elif '--tau_lr' in line:
                tg = opt.param_groups[-1]
                names = {id(p): n for n, p in m.named_parameters()}
                ok(f'{tag}: last group = rho tensors, lr 0.02, wd 0', tg['lr'] == 0.02 and tg['weight_decay'] == 0. and len(tg['params']) > 0 and
                   all(names[id(p)].endswith(('tau_rho', 'tau_s_rho')) for p in tg['params']), str(len(tg['params'])))
            else:
                ok(f'{tag}: no DH layer, two groups', not dl and len(opt.param_groups) == 2)
                nk = sorted({type(x).__name__ for x in m.modules() if type(x).__name__ in ('SelectiveFLIF', 'FLIFNeuron', 'PopulationFLIF')})
                al = sorted({float(x.alpha) for x in m.modules() if type(x).__name__ in ('SelectiveFLIF', 'FLIFNeuron')})
                ok(f'{tag}: Neocortex neuron class / alpha', nk == (['SelectiveFLIF'] if 'sel_flif' in line else ['FLIFNeuron']) and al == [0.7], f'{nk} {al}')
            del m
            torch.cuda.empty_cache()
    print('ALL PASS' if not FAILS else f'FAILED: {FAILS}')


if __name__ == '__main__':
    main()
