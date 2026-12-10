"""MODI 2026-12-10 (MIT-BIH with the ETT recipe: --head_wd on the classification head, --cls_head_dropout): fail-closed checks of the
train.py / model.py / load_model.py / config.py change on the real MIT-BIH code path. Each case runs train.train() in its own process
with the runner's exact arguments (recorded from scripts/run_mitbih4.sh by the fake python of check_mitreg_cmd.sh) up to the
scheduler: make_adamw and get_scheduler are wrapped (the real ones run), the run stops after the scheduler is built (no training).
The old code = a copy of every top-level .py of this folder with model.py / config.py / load_model.py / train.py replaced by the
copies taken before the change (--orig).
  m1  options unset (patch 32 and patch 8): new = old: same state_dict (every tensor), the same parameter groups (names, lr, weight
      decay), the same RNG state (torch CPU / CUDA, numpy, random) after make_adamw, the same lr of every group at epochs 0-29, the same
      eval-mode and training-mode outputs on the first test batch (training mode after the same seed); no dropout module
  m2  --head_wd 10 --cls_head_dropout 0.1: same state_dict and RNG state as m1; groups = the m1 groups with head.weight moved from the
      decay group into its own last group (weight decay 10, the same lr); that group's lr = the other groups' at epochs 0-29;
      cls_head_drop = Dropout(0.1); eval-mode output = m1's; training-mode output differs (the dropout is active)
  m3  --head_wd 10 alone: m2 groups, no dropout module; --cls_head_dropout 0.1 alone: m1 groups, Dropout(0.1)
      (m2 / m3 at patch 32 = arm (A) and at patch 8 = arm (C))
  m4  only head.weight carries the head_wd (the head has no bias: --no-bias), and it is the classification head [5, 384]
usage (classification folder, one free GPU): CUDA_VISIBLE_DEVICES=0 python check_mitreg_model.py --orig <dir with the 4 old files>
       --argv <recorded argv of the unset patch-32 run> <recorded argv of the unset patch-8 run> --data <MIT-BIH csv dir> --tmp <dir>
"""
import argparse
import copy
import glob
import os
import pickle
import random
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FAIL = []


def ok(name, cond, msg=''):
    print(('PASS ' if cond else 'FAIL ') + name + (f'  {msg}' if msg else ''), flush=True)
    if not cond:
        FAIL.append(name)


class Stop(Exception):
    pass


def worker(tree, argv, out):
    os.chdir(tree)
    sys.path.insert(0, tree)
    import numpy as np
    import torch
    import train as mod
    from spikingjelly.clock_driven import functional
    got = {}
    M, S, CL = mod.make_adamw, mod.get_scheduler, mod.create_loader

    def clwrap(*a, **k):
        r = CL(*a, **k)
        if not k.get('train', a[0] if a else True):
            got['test_loader'] = r[0]
        return r

    def mwrap(model, *a, **k):
        got['model'] = model
        o = M(model, *a, **k)
        got['opt'] = o
        got['rng'] = (torch.get_rng_state().clone(), torch.cuda.get_rng_state().clone(), np.random.get_state()[1].copy(),
                      random.getstate())
        return o

    def swrap(*a, **k):
        s = S(*a, **k)
        opt = a[1]
        traj = []
        for ep in range(int(k['max_epochs'])):
            s.step(ep)
            traj.append([g['lr'] for g in opt.param_groups])
        got['traj'] = traj
        raise Stop()
    mod.make_adamw, mod.get_scheduler, mod.create_loader = mwrap, swrap, clwrap
    sys.argv = ['train.py'] + argv
    cfg = mod.parse_arguments()
    args = mod.Config()
    args.set_args(cfg)
    mod.set_random_seed(args.seed)
    try:
        mod.train(args)
    except Stop:
        pass
    m = got['model']
    name = {id(p): n for n, p in m.named_parameters()}
    groups = [(tuple(name[id(p)] for p in g['params']), g['lr'], g['weight_decay']) for g in got['opt'].param_groups]
    x, _ = next(iter(got['test_loader']))
    x = x[:16].to(args.device)
    m.eval()
    with torch.no_grad():
        functional.reset_net(m)
        ye = m(x)
    t = copy.deepcopy(m)
    t.train()
    with torch.no_grad():
        torch.manual_seed(1); torch.cuda.manual_seed_all(1)
        functional.reset_net(t)
        yt = t(x)
    ye = ye[0] if isinstance(ye, tuple) else ye
    yt = yt[0] if isinstance(yt, tuple) else yt
    cd = getattr(m, 'cls_head_drop', 'absent')
    res = dict(state={k: v.detach().cpu() for k, v in m.state_dict().items()}, groups=groups,
               rng=(got['rng'][0], got['rng'][1].cpu(), got['rng'][2], got['rng'][3]), traj=got['traj'],
               ye=ye.detach().cpu(), yt=yt.detach().cpu(), drop=None if cd is None else ('absent' if cd == 'absent' else float(cd.p)),
               head=[(n, tuple(p.shape)) for n, p in m.named_parameters() if n.startswith('head.')],
               head_wd=getattr(args, 'head_wd', None), chd=getattr(args, 'cls_head_dropout', 'absent'))
    torch.save(res, out)


def run(tree, argv, out):
    p = subprocess.run([sys.executable, '-B', os.path.abspath(__file__), '--worker', tree, '--out', out, '--wargv', pickle.dumps(argv).hex()],
                       capture_output=True, text=True)
    if p.returncode != 0 or not os.path.isfile(out):
        print(p.stdout[-3000:], p.stderr[-3000:])
        raise SystemExit(f'worker failed: {tree} {out}')
    import torch
    return torch.load(out)


def same_state(a, b):
    import torch
    return list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a)


def same_rng(a, b):
    import numpy as np
    import torch
    return torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and np.array_equal(a[2], b[2]) and a[3] == b[3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker'); ap.add_argument('--out'); ap.add_argument('--wargv')
    ap.add_argument('--orig'); ap.add_argument('--argv', nargs='+'); ap.add_argument('--data'); ap.add_argument('--tmp')
    a = ap.parse_args()
    if a.worker:
        worker(a.worker, pickle.loads(bytes.fromhex(a.wargv)), a.out)
        return
    import torch
    old = os.path.join(os.path.realpath(a.tmp), 'old', 'classification')
    shutil.rmtree(os.path.dirname(old), ignore_errors=True); os.makedirs(old)
    for f in glob.glob(os.path.join(HERE, '*.py')):
        shutil.copy(f, old)
    for f in ('model.py', 'config.py', 'load_model.py', 'train.py'):
        shutil.copy(os.path.join(a.orig, f), os.path.join(old, f))
    for f in ('model.py', 'config.py', 'load_model.py', 'train.py'):
        ok(f'old tree {f} = --orig copy, new {f} differs from it',
           open(os.path.join(old, f), 'rb').read() == open(os.path.join(a.orig, f), 'rb').read()
           and open(os.path.join(HERE, f), 'rb').read() != open(os.path.join(a.orig, f), 'rb').read())
    W = os.path.join(os.path.realpath(a.tmp), 'w'); os.makedirs(W, exist_ok=True)
    for f in a.argv:
        argv = open(f).read().rstrip('\n').split('\n')
        if argv[0] != './train.py':
            raise SystemExit(f'{f}: not a train.py call')
        argv = argv[1:]
        for flag in ('--head_wd', '--cls_head_dropout'):
            if flag in argv:
                raise SystemExit(f'{f}: give the unset command ({flag} present)')
        argv[argv.index('--root_path') + 1] = a.data
        argv[argv.index('--log_dir') + 1] = os.path.join(W, 'log')
        pidx = [j for j, x in enumerate(argv) if x == '--patch_size']   # the runner passes --patch_size 32, then PATCH's (last wins)
        tag = f'{argv[argv.index("--tag") + 1]} patch {argv[pidx[-1] + 1]}'
        i = argv.index('--tag')
        o = run(old, argv, os.path.join(W, 'o.pt'))
        n = run(HERE, argv, os.path.join(W, 'n.pt'))
        ok(f'm1 {tag}: unset = old (state_dict {len(n["state"])} tensors, groups, RNG, lr at epochs 0-29, eval / training outputs), no dropout',
           same_state(o['state'], n['state']) and o['groups'] == n['groups'] and same_rng(o['rng'], n['rng']) and o['traj'] == n['traj']
           and torch.equal(o['ye'], n['ye']) and torch.equal(o['yt'], n['yt']) and n['drop'] is None and n['head_wd'] is None
           and n['chd'] == 0.0, f'{len(n["groups"])} groups, output {tuple(n["ye"].shape)}')
        ok(f'm4 {tag}: the only head.* parameter is head.weight [5, 384]', n['head'] == [('head.weight', (5, 384))], str(n['head']))
        r = run(HERE, argv[:i] + ['--head_wd', '10', '--cls_head_dropout', '0.1'] + argv[i:], os.path.join(W, 'r.pt'))
        go, gr = n['groups'], r['groups']
        dec = [g for g in go if g[2] != 0 and 'head.weight' in g[0]]
        want = None
        if len(dec) == 1:
            want = [((tuple(x for x in g[0] if x != 'head.weight'), g[1], g[2]) if g is dec[0] else g) for g in go] + [(('head.weight',), dec[0][1], 10.0)]
        ok(f'm2 {tag}: head wd 10 + dropout 0.1: same init and RNG, Dropout(0.1), head.weight alone in a last group (wd 10, same lr)',
           same_state(n['state'], r['state']) and same_rng(n['rng'], r['rng']) and r['drop'] == 0.1 and want is not None and gr == want,
           f'groups {[(len(g[0]), g[1], g[2]) for g in gr]}')
        ok(f'm2 {tag}: the head group follows the same lr schedule (epochs 0-29)',
           len(r['traj']) == 30 and all(len(set(e)) == 1 for e in r['traj']) and [e[0] for e in r['traj']] == [e[0] for e in n['traj']],
           f'lr epoch 0 / 6 / 29: {r["traj"][0][0]:.6g} / {r["traj"][6][0]:.6g} / {r["traj"][29][0]:.6g}')
        ok(f'm2 {tag}: eval-mode output = unset output', torch.equal(n['ye'], r['ye']))
        ok(f'm2 {tag}: training-mode output differs (dropout active)', not torch.equal(n['yt'], r['yt']),
           f'max |diff| {float((n["yt"] - r["yt"]).abs().max()):.4g}')
        w = run(HERE, argv[:i] + ['--head_wd', '10'] + argv[i:], os.path.join(W, 'w.pt'))
        d = run(HERE, argv[:i] + ['--cls_head_dropout', '0.1'] + argv[i:], os.path.join(W, 'd.pt'))
        ok(f'm3 {tag}: head wd only = m2 groups, no dropout; dropout only = m1 groups, Dropout(0.1)',
           w['groups'] == gr and w['drop'] is None and d['groups'] == go and d['drop'] == 0.1 and torch.equal(w['yt'], n['yt']))
    print(f'FAILED {len(FAIL)}: {FAIL}' if FAIL else 'ALL PASS', flush=True)
    raise SystemExit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
