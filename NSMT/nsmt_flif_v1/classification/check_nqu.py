"""MODI 2026-12-10 (condition U, user request 12-10 item 6): fail-closed checks of the --neo_query_u0 change (model.py / config.py /
load_model.py) on the real code paths: ETT through train_forecast.main() and MIT-BIH through train.train(), each case in its own
process with the runner's exact arguments (recorded by the fake python of forecasting/scripts/check_nqu_cmd.sh). make_adamw and
get_scheduler are wrapped (the real ones run); the run stops after the scheduler is built (no training). The old code = a copy of
every top-level .py of this folder with model.py / config.py / load_model.py replaced by the copies taken before the change (--orig).
  u1  F (rd_pop_lif_memd) and M (rd_pop_lif_memd_nml): new code = old code (state_dict, parameter groups, RNG state after make_adamw,
      eval-mode output on the first test batch)
  u2  U = F's initial state: the same state_dict (every tensor), the same parameter groups and the same RNG state after make_adamw
  u3  U forward: no module of the Neocortex embedding neuron (encoding_neo.emb_lif) or of time_block is called; emb_linear and
      emb_bn are; F calls them (sanity)
  u4  U's Neocortex output (what the hippocampus query layer q_bn receives) = u0 of F's own path on the same weights and input
      (encoding_neo(neo_in, return_pre=True)[1], the current the membrane shortcut starts from); F's output differs from u0
  u5  one training step of U (training mode, task loss on the first test batch, the real AdamW groups): emb_linear / emb_bn get a
      non-zero gradient; every emb_lif / time_block parameter gets none (None) and is unchanged after the step (AdamW skips it,
      so no weight decay either)
  u6  run folder / tag: U's log folder carries _nqu, F's and M's do not
usage (classification folder, one free GPU): CUDA_VISIBLE_DEVICES=0 python check_nqu.py --orig <dir with the 3 old files>
       --argv <scratch>/argv.txt --data <MIT-BIH csv dir> --tmp <dir>
  (argv.txt = check_nqu_cmd.sh's record; lines used: REF_F, Q2 (F input 336), Q51 (U input 96), Q30 (U input 336), REF_N (M input
   96), REF_MF, Q33 (MIT-BIH U), REF_MN (MIT-BIH M))
"""
import argparse
import glob
import os
import pickle
import random
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FAIL = []
CHANGED = ('model.py', 'config.py', 'load_model.py')


def ok(name, cond, msg=''):
    print(('PASS ' if cond else 'FAIL ') + name + (f'  {msg}' if msg else ''), flush=True)
    if not cond:
        FAIL.append(name)


class Stop(Exception):
    pass


def worker(tree, argv, out, task):
    os.chdir(tree)
    sys.path.insert(0, tree)
    import numpy as np
    import torch
    from spikingjelly.clock_driven import functional
    sys.argv = (['train_forecast.py'] if task == 'ett' else ['train.py']) + argv
    if task == 'ett':
        import train_forecast as mod
    else:
        import train as mod
    got = {}
    M, S = mod.make_adamw, mod.get_scheduler

    def mwrap(model, *a, **k):
        got['model'] = model
        got['state0'] = {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()}   # initial state (before any forward)
        o = M(model, *a, **k)
        got['opt'] = o
        got['rng'] = (torch.get_rng_state().clone(), torch.cuda.get_rng_state().clone(), np.random.get_state()[1].copy(),
                      random.getstate())
        return o

    def swrap(*a, **k):
        raise Stop()
    mod.make_adamw, mod.get_scheduler = mwrap, swrap
    if task == 'ett':
        DP = mod.data_provider

        def dwrap(da, flag):
            r = DP(da, flag)
            if flag == 'test':
                got['test'] = r[1]
            return r
        mod.data_provider = dwrap
        DA = mod.data_args

        def awrap(args, fc):
            got['log'] = args.save_log_path
            return DA(args, fc)
        mod.data_args = awrap
        try:
            mod.main()
        except Stop:
            pass
    else:
        CL = mod.create_loader

        def clwrap(*a, **k):
            r = CL(*a, **k)
            if not k.get('train', a[0] if a else True):
                got['test'] = r[0]
            return r
        mod.create_loader = clwrap
        cfg = mod.parse_arguments()
        args = mod.Config()
        args.set_args(cfg)
        mod.set_random_seed(args.seed)
        got['log'] = args.save_log_path
        try:
            mod.train(args)
        except Stop:
            pass
    m = got['model']
    inner = getattr(m, 'inner', m)
    dev = next(m.parameters()).device
    name = {id(p): n for n, p in m.named_parameters()}
    groups = [(tuple(name[id(p)] for p in g['params']), g['lr'], g['weight_decay']) for g in got['opt'].param_groups]
    b = next(iter(got['test']))
    x = b[0][:16].float().to(dev)
    y = b[1][:16].to(dev)
    # call counters on the Neocortex neuron / layer modules and on the embedding's linear + BN
    calls = {'neo_neuron_or_layer': 0, 'emb_linear': 0, 'emb_bn': 0}
    hs = []
    neo_mods = [inner.encoding_neo.emb_lif] + list(inner.encoding_neo.emb_lif.modules())[1:] + list(inner.time_block.modules())

    def cnt(key):
        def h(mod_, inp, outp):
            calls[key] += 1
        return h
    for mm in neo_mods:
        hs.append(mm.register_forward_hook(cnt('neo_neuron_or_layer')))
    hs.append(inner.encoding_neo.emb_linear.register_forward_hook(cnt('emb_linear')))
    hs.append(inner.encoding_neo.emb_bn.register_forward_hook(cnt('emb_bn')))
    cap = {}
    nf = inner.neo_forward

    def nwrap(neo_in, *a, **k):
        cap['neo_in'] = neo_in.detach().clone()
        r = nf(neo_in, *a, **k)
        cap['x_neo'] = r[1].detach().clone()
        return r
    inner.neo_forward = nwrap
    m.eval()
    if task == 'ett':
        m.train_mode = 'testing'                # as train_forecast.evaluate
    with torch.no_grad():
        functional.reset_net(m)
        ye = m(x)
    ye = ye[0] if isinstance(ye, tuple) else ye
    c_eval = dict(calls)
    for h in hs:
        h.remove()
    with torch.no_grad():                       # u0 of F's own path on the same weights / input (eval-mode BN)
        functional.reset_net(m)
        _, u0 = inner.encoding_neo(cap['neo_in'], return_pre=True)
        functional.reset_net(m)
    x_neo = cap['x_neo']
    inner.neo_forward = nf
    # one training step: task loss on the first test batch
    snap = {n: p.detach().clone() for n, p in m.named_parameters()}
    m.train()
    if task == 'ett':
        m.train_mode = 'training'               # as train_forecast.train_epoch
        functional.reset_net(m)
        yo = m(x)
        H = yo.shape[1]
        loss = torch.nn.functional.l1_loss(yo, y.float()[:, -H:, :])
    else:
        functional.reset_net(m)
        yo = m(x)
        yo = yo[0] if isinstance(yo, tuple) else yo
        loss = torch.nn.functional.cross_entropy(yo, y.long().squeeze(-1))
    opt = got['opt']
    opt.zero_grad(set_to_none=True)
    loss.backward()
    grads = {n: (None if p.grad is None else float(p.grad.abs().sum())) for n, p in m.named_parameters()}
    opt.step()
    moved = {n: (not torch.equal(snap[n], p.detach())) for n, p in m.named_parameters()}
    functional.reset_net(m)
    pre = 'inner.' if hasattr(m, 'inner') else ''
    res = dict(groups=groups, rng=(got['rng'][0], got['rng'][1].cpu(), got['rng'][2], got['rng'][3]),
               ye=ye.detach().cpu(), calls=c_eval, x_neo=x_neo.cpu(), u0=u0.detach().cpu(), grads=grads, moved=moved, pre=pre,
               log=got.get('log', ''), nqu=bool(getattr(inner, 'neo_query_u0', False)))
    res['state'] = got['state0']
    torch.save(res, out)


def run(tree, argv, out, task):
    p = subprocess.run([sys.executable, '-B', os.path.abspath(__file__), '--worker', tree, '--out', out, '--task', task,
                        '--wargv', pickle.dumps(argv).hex()], capture_output=True, text=True)
    if p.returncode != 0 or not os.path.isfile(out):
        print(p.stdout[-3000:], p.stderr[-3000:])
        raise SystemExit(f'worker failed: {tree} {out}')
    import torch
    r = torch.load(out)
    r['stdout'] = p.stdout
    return r


def same_state(a, b):
    import torch
    return list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a)


def same_rng(a, b):
    import numpy as np
    import torch
    return torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and np.array_equal(a[2], b[2]) and a[3] == b[3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker'); ap.add_argument('--out'); ap.add_argument('--wargv'); ap.add_argument('--task')
    ap.add_argument('--orig'); ap.add_argument('--argv'); ap.add_argument('--data'); ap.add_argument('--tmp')
    a = ap.parse_args()
    if a.worker:
        worker(a.worker, pickle.loads(bytes.fromhex(a.wargv)), a.out, a.task)
        return
    import torch
    old = os.path.join(os.path.realpath(a.tmp), 'old', 'classification')
    shutil.rmtree(os.path.dirname(old), ignore_errors=True); os.makedirs(old)
    for f in glob.glob(os.path.join(HERE, '*.py')):
        shutil.copy(f, old)
    for f in CHANGED:
        shutil.copy(os.path.join(a.orig, f), os.path.join(old, f))
    # train_forecast.py takes data_provider from ../forecasting (unchanged code): link the real folder next to the old tree
    os.symlink(os.path.realpath(os.path.join(HERE, '..', 'forecasting')), os.path.join(os.path.dirname(old), 'forecasting'))
    for f in CHANGED:
        ok(f'old tree {f} = --orig copy, new {f} differs from it',
           open(os.path.join(old, f), 'rb').read() == open(os.path.join(a.orig, f), 'rb').read()
           and open(os.path.join(HERE, f), 'rb').read() != open(os.path.join(a.orig, f), 'rb').read())
    L = {}
    for ln in open(a.argv):
        p = ln.rstrip('\n').split(' ', 2)
        if len(p) == 3:
            L[p[0]] = p[2].split()
    W = os.path.join(os.path.realpath(a.tmp), 'w'); os.makedirs(W, exist_ok=True)

    def prep(key):
        argv = list(L[key])
        script = argv.pop(0)
        if script not in ('./train_forecast.py', './train.py'):
            raise SystemExit(f'{key}: not a train call ({script})')
        task = 'ett' if script == './train_forecast.py' else 'mit'
        if task == 'mit':
            argv[argv.index('--root_path') + 1] = a.data
        argv[argv.index('--log_dir') + 1] = os.path.join(W, 'log', key)
        return argv, task

    R = {}
    for key in ('REF_F', 'Q2', 'Q51', 'Q30', 'REF_N', 'REF_MF', 'Q33', 'REF_MN'):
        argv, task = prep(key)
        R[key] = run(HERE, argv, os.path.join(W, f'{key}.pt'), task)
        if key in ('REF_F', 'REF_N', 'REF_MF', 'REF_MN'):
            R[key + '_old'] = run(old, argv, os.path.join(W, f'{key}_old.pt'), task)
    for key, lab in (('REF_F', 'ETT F input 96'), ('REF_N', 'ETT M input 96'), ('REF_MF', 'MIT-BIH F'), ('REF_MN', 'MIT-BIH M')):
        n, o = R[key], R[key + '_old']
        ok(f'u1 {lab}: new = old (initial state_dict {len(n["state"])} tensors, groups, RNG, eval output)',
           same_state(o['state'], n['state']) and o['groups'] == n['groups']
           and same_rng(o['rng'], n['rng']) and torch.equal(o['ye'], n['ye']) and not n['nqu'],
           f'{len(n["groups"])} groups, output {tuple(n["ye"].shape)}')
    for f, u, lab in (('REF_F', 'Q51', 'ETT input 96'), ('Q2', 'Q30', 'ETT input 336'), ('REF_MF', 'Q33', 'MIT-BIH')):
        F, U = R[f], R[u]
        ok(f'u2 {lab}: U = F initial state (state_dict {len(U["state"])} tensors, groups, RNG after make_adamw)',
           same_state(F['state'], U['state']) and F['groups'] == U['groups'] and same_rng(F['rng'], U['rng']) and U['nqu'] and not F['nqu'],
           f'state {same_state(F["state"], U["state"])}, groups {F["groups"] == U["groups"]}, RNG {same_rng(F["rng"], U["rng"])}')
        ok(f'u3 {lab}: U calls no Neocortex neuron / layer module, F does; both call emb_linear and emb_bn',
           U['calls']['neo_neuron_or_layer'] == 0 and F['calls']['neo_neuron_or_layer'] > 0
           and min(U['calls']['emb_linear'], U['calls']['emb_bn'], F['calls']['emb_linear'], F['calls']['emb_bn']) > 0,
           f'U {U["calls"]}, F {F["calls"]}')
        ok(f'u4 {lab}: U Neocortex output = u0 of the same path (shape {tuple(U["x_neo"].shape)}); F output differs from u0',
           U['x_neo'].shape == U['u0'].shape and torch.equal(U['x_neo'], U['u0']) and F['x_neo'].shape == F['u0'].shape
           and not torch.equal(F['x_neo'], F['u0']),
           f'F max |x_neo - u0| {float((F["x_neo"] - F["u0"]).abs().max()):.4g}, tokens {U["x_neo"].shape[0]}')
        pre = U['pre']
        e_ok = [n for n in U['grads'] if n.startswith(pre + 'encoding_neo.emb_linear') or n.startswith(pre + 'encoding_neo.emb_bn')]
        dead = [n for n in U['grads'] if n.startswith(pre + 'encoding_neo.emb_lif') or n.startswith(pre + 'time_block.')]
        ok(f'u5 {lab}: U step: emb_linear / emb_bn gradient > 0 ({len(e_ok)} tensors); emb_lif / time_block ({len(dead)} tensors): '
           f'no gradient, unchanged after AdamW',
           len(e_ok) >= 2 and all(U['grads'][n] is not None and U['grads'][n] > 0 for n in e_ok) and len(dead) > 0
           and all(U['grads'][n] is None and not U['moved'][n] for n in dead),
           f'F: {sum(F["grads"][n] is not None for n in dead)} / {len(dead)} of those tensors get a gradient')
    for key in ('REF_F', 'Q2', 'Q51', 'Q30', 'REF_N', 'REF_MF', 'Q33', 'REF_MN'):
        lg, want = R[key]['log'], key in ('Q51', 'Q30', 'Q33')
        rel = os.path.relpath(lg, W) if lg else ''                     # below the scratch dir (its own name may contain _nqu)
        ok(f'u6 {key}: run folder {"carries" if want else "has no"} _nqu', bool(rel) and (('_nqu' in rel) == want), rel)
    print(f'FAILED {len(FAIL)}: {FAIL}' if FAIL else 'ALL PASS', flush=True)
    raise SystemExit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
