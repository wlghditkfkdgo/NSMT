"""MODI 2026-12-02 (dhtau, user decision 12-02 "2. (나)"; no training): checks of the DH time-constant init option (--dh_tau_init) and
the DH synapse-weight lr option (--dh_lr), on the stored configurations of the nswap DH runs (ETTh1 / ETTm1 H96 seed 42, MIT-BIH seed 42).
  b1  default (config without dh_tau_init) = 'official': every DH mask equals the stored checkpoint's mask (the init is the nswap one)
  b2  'official' given explicitly: state dict bit-identical to b1's
  b3  br4-32 / taum: every tensor bit-identical to official except tau_n / tau_m; tau_n = lo' + (tau_n_official - 2) / 4 * (hi' - lo')
      (the same random numbers on the new range, |diff| <= 1e-6), tau_m = 0 (soma tau 2); tau range inside the preset's (tau = 1 + exp(p))
  b4  the global RNG state after construction is the same for the three presets (data order unchanged)
  b5  make_adamw dh_lr 0: three groups, the same parameters in the same order as the code before dhtau (rebuilt here from its rule)
  b6  make_adamw dh_lr 0.01: five groups; DH dense weights in group 3 (lr 0.01, model weight decay), DH dense biases in group 4 (lr 0.01,
      no decay); tau group unchanged; every trainable parameter in exactly one group
  b7  refusals: dh_tau_init != official without neo_dh; unknown preset; dh_lr > 0 without DH layers; dh_lr > 0 with tau_lr 0
usage (classification folder): python check_dhtau_build.py
"""
import glob
import math
import os
import sys
from types import SimpleNamespace as NS

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from config import set_random_seed  # noqa: E402
from load_model import LOAD_MODEL  # noqa: E402
from layers import DH_TAU_INITS, DHNeoLayer  # noqa: E402
from utils import make_adamw  # noqa: E402

FC = os.path.join(os.path.dirname(HERE), 'forecasting')
N_OK = [0]


def ok(name, cond):
    print(('PASS ' if cond else 'FAIL ') + name, flush=True)
    if not cond:
        raise SystemExit(f'check failed: {name}')
    N_OK[0] += 1


def runs():
    e = sorted(glob.glob(os.path.join(FC, 'log', 'flif-v1-ett-nswap', 'ETT*', 'p96', '*', '*rd_dh_memd_p32+seed42+*', 'seed42_*')))
    m = sorted(glob.glob(os.path.join(HERE, 'log', 'flif-v1-mitbih-nswap', '**', 'seed42_*_dh_*'), recursive=True))
    out = [(d, 'checkpoint.pth') for d in e] + [(d, 'best+model.pt') for d in m]
    ok(f'stored DH runs found: ETT {len(e)} (want 2), MIT-BIH {len(m)} (want 1)', len(e) == 2 and len(m) == 1)
    return out


LOADERS = [False]


def build(cfg, **over):
    """as the training scripts: seed, then (if LOADERS[0]) the data loaders, then the model (report_nswap_neo.rebuild_dh's two ways)."""
    a = NS(**dict(cfg, device='cpu', **over))
    set_random_seed(int(a.seed))
    if LOADERS[0]:
        if str(a.data).upper().startswith('ETT'):
            from train_forecast import data_args
            from data_provider.data_factory import data_provider
            da = data_args(a, a)
            for fl in ('train', 'val', 'test'):
                data_provider(da, fl)
        else:
            from dataloader import create_loader
            create_loader(train=True, batch_size=a.batch_size, num_classes=a.num_classes,
                          data_root=a.root_path + '/5class_mitbih_train_7_187.csv', train_val_ratio=None, data_window_size=187,
                          sampling='None', num_workers=0)
            create_loader(train=False, batch_size=a.batch_size, num_classes=a.num_classes,
                          data_root=a.root_path + '/5class_mitbih_test_3_187.csv', data_window_size=187, num_workers=0)
    body = LOAD_MODEL[a.model](a, True)
    return body, torch.get_rng_state()


def ck_mask(sd_ck, k):
    """the checkpoint tensor whose key is k or ends with '.' + k (the ETT checkpoint is the forecaster's state)."""
    hits = [v for kk, v in sd_ck.items() if kk == k or kk.endswith('.' + k)]
    if len(hits) != 1:
        raise SystemExit(f'{k}: {len(hits)} checkpoint keys')
    return hits[0]


def old_groups(model, wd, tau_lr):
    """make_adamw's grouping before dhtau (tau_lr > 0 branch), rebuilt from its rule."""
    is_tau = lambda n: n.endswith(('tau_rho', 'tau_s_rho', '.dh.tau_n', '.dh.tau_m'))
    decay, no_decay, taus = [], [], []
    for n, p in model.named_parameters():
        if p.requires_grad:
            (taus if is_tau(n) else no_decay if (p.ndim <= 1 or n.endswith('.bias')) else decay).append(p)
    return [decay, no_decay, taus]


def main():
    for d, ck in runs():
        tag = d.split('/log/')[1][:40]
        cfg = torch.load(os.path.join(d, 'model_state', 'config.pt'), map_location='cpu')
        cfg = {k: v for k, v in dict(cfg).items() if k not in ('dh_tau_init', 'dh_lr')}
        ok(f'{tag}: stored config has neo_dh 1, tau_lr 0.02', int(cfg.get('neo_dh', 0)) == 1 and float(cfg.get('tau_lr', 0)) == 0.02)
        sd_ck = torch.load(os.path.join(d, 'model_state', ck), map_location='cpu')
        tried = []
        for LOADERS[0] in (False, True):
            b0, r0 = build(cfg)
            s0 = b0.state_dict()
            masks = [k for k in s0 if k.endswith('.mask')]
            tried.append(len(masks) == 3 and all(torch.equal(s0[k], ck_mask(sd_ck, k)) for k in masks))
            if tried[-1]:
                break
        ok(f'b1 {tag}: default build, 3 DH masks equal the checkpoint (plain / with loaders: {tried})', tried[-1])
        b1, r1 = build(cfg, dh_tau_init='official')
        s1 = b1.state_dict()
        ok(f'b2 {tag}: official explicit = default (bit-identical)', s1.keys() == s0.keys() and all(torch.equal(s0[k], s1[k]) for k in s0))
        for name in ('br4-32', 'taum'):
            (nlo, nhi), (mlo, mhi) = DH_TAU_INITS[name]
            b2, r2 = build(cfg, dh_tau_init=name)
            s2 = b2.state_dict()
            other = [k for k in s0 if not k.endswith(('.dh.tau_n', '.dh.tau_m'))]
            ok(f'b3 {tag} {name}: every non-tau tensor bit-identical ({len(other)})', all(torch.equal(s0[k], s2[k]) for k in other))
            tn = [k for k in s0 if k.endswith('.dh.tau_n')]; tm = [k for k in s0 if k.endswith('.dh.tau_m')]
            ok(f'b3 {tag} {name}: 3 tau_n / 3 tau_m', len(tn) == 3 and len(tm) == 3)
            dmax = max(float((s2[k].double() - (nlo + (s0[k].double() - 2.) / 4. * (nhi - nlo))).abs().max()) for k in tn)
            ok(f'b3 {tag} {name}: tau_n = affine map of the official draws (max diff {dmax:.2e})', dmax <= 1e-6)
            ok(f'b3 {tag} {name}: tau_m = {mlo} (soma tau 2)', mlo == mhi == 0. and all(torch.equal(s2[k], torch.zeros_like(s2[k])) for k in tm))
            t = torch.cat([s2[k].flatten() for k in tn]).double()
            lo_t, hi_t = 1 + math.exp(nlo), 1 + math.exp(nhi)
            ok(f'b3 {tag} {name}: branch tau in [{lo_t:.3f}, {hi_t:.3f}] (min {float(1 + t.exp().min()):.3f}, max {float(1 + t.exp().max()):.3f})',
               float(1 + t.exp().min()) >= lo_t - 1e-5 and float(1 + t.exp().max()) <= hi_t + 1e-5)
            ok(f'b4 {tag} {name}: RNG state after construction = official', torch.equal(r0, r2) and torch.equal(r0, r1))
        # b5 / b6 (optimizer groups)
        wd = float(cfg.get('weight_decay', 0.06))
        o0 = make_adamw(b0, 5e-4, wd, True, tau_lr=0.02)
        og = old_groups(b0, wd, 0.02)
        ok(f'b5 {tag}: dh_lr 0 -> 3 groups, same parameters and order as before',
           len(o0.param_groups) == 3 and all([id(p) for p in g['params']] == [id(p) for p in h] for g, h in zip(o0.param_groups, og))
           and [g['lr'] for g in o0.param_groups] == [5e-4, 5e-4, 0.02] and [g['weight_decay'] for g in o0.param_groups] == [wd, 0., 0.])
        o1 = make_adamw(b0, 5e-4, wd, True, tau_lr=0.02, dh_lr=0.01)
        names = {id(p): n for n, p in b0.named_parameters()}
        g = o1.param_groups
        ok(f'b6 {tag}: dh_lr 0.01 -> 5 groups, lr {[x["lr"] for x in g]}, wd {[x["weight_decay"] for x in g]}',
           len(g) == 5 and [x['lr'] for x in g] == [5e-4, 5e-4, 0.02, 0.01, 0.01] and [x['weight_decay'] for x in g] == [wd, 0., 0., wd, 0.])
        ok(f'b6 {tag}: group 3 = the 3 DH dense weights, group 4 = the 3 DH dense biases',
           sorted(names[id(p)] for p in g[3]['params']) == sorted(n for n in names.values() if n.endswith('.dh.dense.weight'))
           and len(g[3]['params']) == 3
           and sorted(names[id(p)] for p in g[4]['params']) == sorted(n for n in names.values() if n.endswith('.dh.dense.bias'))
           and len(g[4]['params']) == 3)
        ok(f'b6 {tag}: tau group unchanged', [id(p) for p in g[2]['params']] == [id(p) for p in og[2]])
        allp = [id(p) for x in g for p in x['params']]
        ok(f'b6 {tag}: every trainable parameter in exactly one group',
           len(allp) == len(set(allp)) and set(allp) == {id(p) for p in b0.parameters() if p.requires_grad})
        # b7 refusals
        for over, what in (({'neo_dh': 0, 'tau_lr': 0., 'dh_tau_init': 'taum'}, 'taum without neo_dh'),
                           ({'dh_tau_init': 'nope'}, 'unknown preset')):
            try:
                build(cfg, **over); refused = False
            except (ValueError, KeyError):
                refused = True
            ok(f'b7 {tag}: refused {what}', refused)
        bn, _ = build(cfg, neo_dh=0, tau_lr=0.)
        for kw, what in ((dict(tau_lr=0.02, dh_lr=0.01), 'dh_lr without DH layers'),):
            try:
                make_adamw(bn, 5e-4, wd, True, **kw); refused = False
            except ValueError:
                refused = True
            ok(f'b7 {tag}: refused {what}', refused)
        try:
            make_adamw(b0, 5e-4, wd, True, tau_lr=0., dh_lr=0.01); refused = False
        except ValueError:
            refused = True
        ok(f'b7 {tag}: refused dh_lr with tau_lr 0', refused)
        ok(f'{tag}: DH layers built with the preset (DHNeoLayer count 3)', sum(isinstance(m, DHNeoLayer) for m in b0.modules()) == 3)
    print(f'ALL PASS ({N_OK[0]} checks)')


if __name__ == '__main__':
    main()
