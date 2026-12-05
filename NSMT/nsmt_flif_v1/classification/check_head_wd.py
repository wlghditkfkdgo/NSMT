"""MODI 2026-12-05 (head weight decay, user decision 12-05 "body와 head의 weight decay를 따로 설정하고 전체 end-to-end 학습"): fail-closed
checks of make_adamw(head_wd=...) on the real forecasters (built from stored config.pt files, P8/S4: pop LIF (나) rd_pop_lif_memd ETTh1 /
ETTh2 (2 / 1 Neocortex layers), Spikformer(DE) spkall_lif ETTh1). Run from nsmt_flif_v1/classification.
  h1  head_wd None: the parameter groups of the new make_adamw equal those of the old one (a copy of utils.py before the change, --old):
      same parameter objects in the same order, same hyperparameters, exclude_1d True and False
  h2  head_wd v (0.3 / 1 / 3): three groups; group 3 = exactly [head.weight] with weight decay v and the model lr; group 1 = the old decay
      group without head.weight (order kept), group 2 = the old no-decay group; disjoint, covering every trainable parameter
  h3  one AdamW step with zero gradients: head.weight = p (1 - lr v), other decayed weights = p (1 - lr 0.06), no-decay ones unchanged
  h4  ReduceLROnPlateau (utils.get_scheduler 'reduce', as train_forecast.py): a reduction scales the head group's lr like the others
  h5  refusals: exclude_1d False, head_wd < 0, a model without head.* weights; 2026-12-06 (audit NF-006-HWD-FINITE): +inf (1e999), nan
  2026-12-06: h2 / h3 / h4 also for v = 5 / 10 (stage 1b)
usage: python check_head_wd.py --old <copy of the old utils.py>
"""
import argparse
import importlib.util
import os
import sys

import torch

sys.path.insert(0, os.getcwd())
from forecast_wrap import Forecaster  # noqa: E402
from load_model import LOAD_MODEL  # noqa: E402
from utils import get_scheduler, make_adamw  # noqa: E402

HERE = os.getcwd()
FAIL = []
WD = 0.06


def ok(name, cond, msg=''):
    print(('PASS ' if cond else 'FAIL ') + name + (f'  {msg}' if msg else ''), flush=True)
    if not cond:
        FAIL.append(name)


def find(path, **kv):
    for ln in open(path):
        if ln.startswith('RESULT') and all(f' {k}={v} ' in ln for k, v in kv.items()) and ' patch=' not in ln and ' stride=' not in ln:
            return dict(t.split('=', 1) for t in ln.split()[1:] if '=' in t)['dir']
    raise RuntimeError((path, kv))


def model(suite, cond, ds):
    run = find(os.path.join(HERE, '..', 'forecasting', 'results', suite, 'raw.txt'), cond=cond, ds=ds, pl=96, seed=42)
    a = argparse.Namespace(**dict(torch.load(os.path.join(run, 'model_state', 'config.pt'), map_location='cpu'), device='cuda'))
    torch.manual_seed(0)
    return Forecaster(LOAD_MODEL[a.model](a, True), a.embed_dim, a.pred_len, bias=a.bias).cuda(), a


def ids(g):
    return [id(p) for p in g['params']]


def hp(g):
    return {k: v for k, v in g.items() if k != 'params'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--old', required=True)
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location('utils_old', a.old)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    for name, (m, cfg) in (('pop LIF (나) ETTh1', model('flif-v1-ett-nswap', 'rd_pop_lif_memd', 'ETTh1')),
                           ('pop LIF (나) ETTh2', model('flif-v1-ett-rd', 'rd_pop_lif_memd', 'ETTh2')),
                           ('Spikformer(DE) ETTh1', model('flif-v1-ett-nswap', 'spkall_lif', 'ETTh1'))):
        lr = float(cfg.lr)
        names = {id(p): n for n, p in m.named_parameters()}
        hw = m.head.weight
        ok(f'{name}: config wd {cfg.weight_decay}, wdx {cfg.wd_exclude_1d}, head [{tuple(hw.shape)}] no bias, only head.* = head.weight',
           float(cfg.weight_decay) == WD and int(cfg.wd_exclude_1d) == 1 and m.head.bias is None
           and [n for n, _ in m.named_parameters() if n.startswith('head.')] == ['head.weight'])
        # h1
        for x in (True, False):
            go = old.make_adamw(m, lr, WD, x).param_groups
            gn = make_adamw(m, lr, WD, x).param_groups
            ok(f'h1 {name} exclude_1d {x}: head_wd None = old grouping ({len(gn)} groups)',
               len(go) == len(gn) and all(ids(p) == ids(q) and hp(p) == hp(q) for p, q in zip(go, gn)))
        go = old.make_adamw(m, lr, WD, True).param_groups
        trainable = [id(p) for p in m.parameters() if p.requires_grad]
        for v in (0.3, 1.0, 3.0, 5.0, 10.0):
            gn = make_adamw(m, lr, WD, True, head_wd=v).param_groups
            # h2
            ok(f'h2 {name} head_wd {v:g}: groups = [old decay - head.weight (wd {WD}), old no-decay (wd 0), [head.weight] (wd {v:g})], lr {lr:g}',
               len(gn) == 3 and ids(gn[0]) == [i for i in ids(go[0]) if i != id(hw)] and ids(gn[1]) == ids(go[1]) and ids(gn[2]) == [id(hw)]
               and id(hw) in ids(go[0]) and gn[0]['weight_decay'] == WD and gn[1]['weight_decay'] == 0. and gn[2]['weight_decay'] == v
               and all(g['lr'] == lr for g in gn) and sorted(sum((ids(g) for g in gn), [])) == sorted(trainable),
               f'{len(gn[0]["params"])} / {len(gn[1]["params"])} / {len(gn[2]["params"])} tensors')
            # h3
            opt = make_adamw(m, lr, WD, True, head_wd=v)
            before = {id(p): p.detach().clone() for p in m.parameters()}
            for p in m.parameters():
                p.grad = torch.zeros_like(p)
            opt.step()
            with torch.no_grad():
                e_head = torch.allclose(hw, before[id(hw)] * (1 - lr * v), rtol=0, atol=1e-7)
                e_dec = all(torch.allclose(p, before[id(p)] * (1 - lr * WD), rtol=0, atol=1e-7) for p in gn[0]['params'])
                e_nd = all(torch.equal(p, before[id(p)]) for p in gn[1]['params'])
                for p in m.parameters():                                   # restore for the next value
                    p.copy_(before[id(p)])
            ok(f'h3 {name} head_wd {v:g}: zero-gradient step = decay only (head x(1 - lr {v:g}), body x(1 - lr {WD}), no-decay unchanged)',
               e_head and e_dec and e_nd)
            # h4
            opt = make_adamw(m, lr, WD, True, head_wd=v)
            sch = get_scheduler('reduce', opt, max_lr=lr, min_lr=min(1e-6, lr * 1e-2), max_epochs=50)
            for _ in range(6):
                sch.step(1.0)
            lrs = [g['lr'] for g in opt.param_groups]
            ok(f'h4 {name} head_wd {v:g}: plateau reductions scale every group alike (lr {lrs[0]:.3g})', lrs[0] < lr and len(set(lrs)) == 1, str(lrs))
            m.zero_grad(set_to_none=True)
        del names
        # h5
        for kw, why in ((dict(exclude_1d=False, head_wd=1.0), 'exclude_1d False'), (dict(exclude_1d=True, head_wd=-1.0), 'head_wd -1'),
                        (dict(exclude_1d=True, head_wd=float('1e999')), 'head_wd 1e999 = inf'),
                        (dict(exclude_1d=True, head_wd=float('nan')), 'head_wd nan')):
            try:
                make_adamw(m, lr, WD, **kw)
                refused = False
            except ValueError:
                refused = True
            ok(f'h5 {name}: refused ({why})', refused)
        try:
            make_adamw(m.inner, lr, WD, True, head_wd=1.0)
            refused = False
        except ValueError:
            refused = True
        ok(f'h5 {name}: refused (model without head.* weights)', refused)
    print('ALL PASS' if not FAIL else f'FAILED: {FAIL}')
    sys.exit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
