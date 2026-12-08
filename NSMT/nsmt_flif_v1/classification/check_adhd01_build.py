"""MODI 2026-12-08 (AD recipe test: head wd 10 + head dropout 0.1): checks of the train_ad.py change on the real AD code path. Each
case runs train_ad.main() with the runner's exact arguments (recorded from scripts/run_ad_dual.sh by a fake python; --argv files) up to
the optimizer: Forecaster, make_adamw and get_scheduler are wrapped, and the run stops at get_scheduler (no training, CPU).
  b1  options unset: the new train_ad.py builds the same model as the old one (a copy given with --old): same state_dict keys and every
      tensor equal, no dropout module, the same parameter groups (parameter names, lr, weight decay) and the same RNG state (torch / numpy /
      random) after the build
  b2  --head_wd 10 --head_dropout 0.1: same state_dict as b1 (dropout has no parameters) and same RNG state; model.head_drop = Dropout(p
      0.1); parameter groups = the b1 groups with head.weight moved from the decay group into its own last group (weight decay 10, same
      lr); head.bias (if any) still without decay
  b3  --head_wd 10 only: b2 groups, no dropout module; --head_dropout 0.1 only: b1 groups, dropout module p 0.1
  b4  the dropout acts only in training mode: in eval mode the forward output with p 0.1 equals the output without dropout (same weights)
  b5  ... and in training mode it differs (the dropout is active)
usage (classification folder, CUDA_VISIBLE_DEVICES= ): python check_adhd01_build.py --old <copy of the old train_ad.py> --argv <file> ...
"""
import argparse
import importlib
import os
import random
import shutil
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FAIL = []


def ok(name, cond, msg=''):
    print(('PASS ' if cond else 'FAIL ') + name + (f'  {msg}' if msg else ''), flush=True)
    if not cond:
        FAIL.append(name)


class Stop(Exception):
    pass


def build(modname, argv, logdir):
    mod = importlib.import_module(modname)
    got = {}
    F, M = mod.Forecaster, mod.make_adamw

    def fwrap(*a, **k):
        got['fkw'] = dict(k)
        m = F(*a, **k)
        got['model'] = m
        return m

    def mwrap(*a, **k):
        got['mkw'] = dict(k)
        o = M(*a, **k)
        got['opt'] = o
        got['rng'] = (torch.get_rng_state().clone(), np.random.get_state()[1].copy(), random.getstate())
        return o

    def swrap(*a, **k):
        raise Stop()
    mod.Forecaster, mod.make_adamw, mod.get_scheduler = fwrap, mwrap, swrap
    a = list(argv)
    a[a.index('--log_dir') + 1] = logdir
    sys.argv = ['train_ad.py'] + a
    try:
        mod.main()
    except Stop:
        pass
    finally:
        mod.Forecaster, mod.make_adamw = F, M
    return got


def groups(opt, model):
    name = {id(p): n for n, p in model.named_parameters()}
    return [(tuple(name[id(p)] for p in g['params']), g['lr'], g['weight_decay']) for g in opt.param_groups]


def same_state(m1, m2):
    s1, s2 = m1.state_dict(), m2.state_dict()
    return list(s1) == list(s2) and all(torch.equal(s1[k], s2[k]) for k in s1)


def same_rng(r1, r2):
    return torch.equal(r1[0], r2[0]) and np.array_equal(r1[1], r2[1]) and r1[2] == r2[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--old', required=True)
    ap.add_argument('--argv', nargs='+', required=True)
    ap.add_argument('--tmp', required=True)
    a = ap.parse_args()
    shutil.copy(a.old, os.path.join(HERE, '_old_train_ad.py'))
    try:
        for f in a.argv:
            rec = open(f).read().rstrip('\n').split('\t')
            if rec[1] != './train_ad.py':
                raise SystemExit(f'{f}: not a train_ad.py call')
            argv = rec[2:]
            for flag in ('--head_wd', '--head_dropout'):
                if flag in argv:
                    raise SystemExit(f'{f}: give the unset command ({flag} present)')
            tag = f'{argv[argv.index("--data") + 1]} {argv[argv.index("--tag") + 1]} seed {argv[argv.index("--seed") + 1]}'
            o = build('_old_train_ad', argv, os.path.join(a.tmp, 'o'))
            n = build('train_ad', argv, os.path.join(a.tmp, 'n'))
            go, gn = groups(o['opt'], o['model']), groups(n['opt'], n['model'])
            ok(f'b1 {tag}: unset = old (state_dict, no dropout module, groups, RNG)',
               same_state(o['model'], n['model']) and n['model'].head_drop is None and o['model'].head_drop is None and go == gn
               and same_rng(o['rng'], n['rng']) and n['mkw'].get('head_wd') is None, f'{len(gn)} groups')
            i = argv.index('--tag')
            r = build('train_ad', argv[:i] + ['--head_wd', '10', '--head_dropout', '0.1'] + argv[i:], os.path.join(a.tmp, 'r'))
            gr = groups(r['opt'], r['model'])
            dec = [g for g in go if g[2] != 0 and 'head.weight' in g[0]]
            want = None
            if len(dec) == 1:
                want = [((tuple(x for x in g[0] if x != 'head.weight'), g[1], g[2]) if g is dec[0] else g) for g in go] + \
                       [(('head.weight',), dec[0][1], 10.0)]
            hb = [g for g in gr if 'head.bias' in g[0]]
            ok(f'b2 {tag}: head wd 10 + dropout 0.1: same init and RNG, Dropout(0.1), head.weight alone in a last group (wd 10, same lr)',
               same_state(o['model'], r['model']) and same_rng(o['rng'], r['rng']) and isinstance(r['model'].head_drop, torch.nn.Dropout)
               and r['model'].head_drop.p == 0.1 and want is not None and gr == want and all(g[2] == 0 for g in hb),
               f'groups {[(len(g[0]), g[1], g[2]) for g in gr]}')
            w = build('train_ad', argv[:i] + ['--head_wd', '10'] + argv[i:], os.path.join(a.tmp, 'w'))
            d = build('train_ad', argv[:i] + ['--head_dropout', '0.1'] + argv[i:], os.path.join(a.tmp, 'd'))
            ok(f'b3 {tag}: head wd only = b2 groups, no dropout; dropout only = b1 groups, Dropout(0.1)',
               groups(w['opt'], w['model']) == gr and w['model'].head_drop is None and groups(d['opt'], d['model']) == go
               and isinstance(d['model'].head_drop, torch.nn.Dropout) and d['model'].head_drop.p == 0.1)
            m0, m1 = o['model'], r['model']
            m0.eval(); m1.eval(); m0.train_mode = m1.train_mode = 'testing'
            torch.manual_seed(0)
            x = torch.randn(2, 100, int(n['model'].in_ch) if hasattr(n['model'], 'in_ch') else 3)
            from spikingjelly.clock_driven import functional
            with torch.no_grad():
                functional.reset_net(m0); y0 = m0(x)
                functional.reset_net(m1); y1 = m1(x)
            y0 = y0[0] if isinstance(y0, tuple) else y0
            y1 = y1[0] if isinstance(y1, tuple) else y1
            ok(f'b4 {tag}: eval-mode output with dropout 0.1 = output without dropout', torch.equal(y0, y1), f'shape {tuple(y0.shape)}')
            import copy
            t0, t1 = copy.deepcopy(m0), copy.deepcopy(m1)
            t0.train(); t1.train(); t0.train_mode = t1.train_mode = 'training'
            with torch.no_grad():
                torch.manual_seed(1); functional.reset_net(t0); z0 = t0(x)
                torch.manual_seed(1); functional.reset_net(t1); z1 = t1(x)
            z0 = z0[0] if isinstance(z0, tuple) else z0
            z1 = z1[0] if isinstance(z1, tuple) else z1
            ok(f'b5 {tag}: training-mode output with dropout 0.1 differs from the output without dropout (dropout active)',
               not torch.equal(z0, z1), f'max |diff| {float((z0 - z1).abs().max()):.4g}')
    finally:
        os.remove(os.path.join(HERE, '_old_train_ad.py'))
    print(f'FAILED {len(FAIL)}: {FAIL}' if FAIL else 'ALL PASS', flush=True)
    raise SystemExit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
