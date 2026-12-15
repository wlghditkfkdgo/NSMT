"""MODI 2026-12-15 (qa16, user request 12-15 item 1 (가)): fail-closed checks of the --neo_late_fuse / --neo_qpos change (layers.py /
model.py / config.py / load_model.py / forecast_wrap.py) on the real MIT-BIH code path: train.train() runs with the runner's exact
arguments (recorded by the fake python of forecasting/scripts/check_qa16_cmd.sh) until the scheduler is built (make_adamw and
get_scheduler wrapped; the real make_adamw runs). Each case runs in its own process. The old code = a copy of every top-level .py of
this folder with the changed files taken from the base commit (--orig).
  b1  F0 / F1 / M0 / U0 (the gate conditions): new code = old code (initial state_dict, parameter groups, RNG state after make_adamw,
      eval output on the first test batch, the loss of one training step and every parameter after it)
  b2  late fusion L (bias off / on) = F's initial state plus lf_bn (BatchNorm defaults: weight 1, bias 0, running mean 0, var 1, 0
      batches); LM = M's plus lf_bn; P = M's plus neo_qpos_table (zeros [N, 1, 1, D]); the RNG state after make_adamw equals the twin's;
      the parameter groups equal the twin's apart from the new tensors (lf_bn in the no-decay group; the table in the decay group)
  b3  L's Neocortex output = [u0 ; F's Neocortex output] (u0 = encoding_neo(neo_in, return_pre=True)[1] on the same weights);
      LM's = [u0 ; M's Neocortex output]
  b4  L and LM with lf_bn weight and bias set to 0 give U's eval output (the query = q_bn(u0), the projection path unchanged)
  b5  P's eval output = M's (table at zero)
  b6  one training step: L: lf_bn, q_bn and the Neocortex layer weights get a non-zero gradient; LM: lf_bn and q_bn do, and the
      Neocortex tensors without a gradient are exactly those of M0 (one step from a zero state passes no spike to the Neocortex
      layers at the start, a property of the stored memoryless control); P: the table gets one
  b7  run folders: L _nlf (no _nomem), LM _nlf and _nomem, P _nomem and _nqpos; F / M / U neither _nlf nor _nqpos
usage (classification folder, one free GPU): CUDA_VISIBLE_DEVICES=0 python check_qa16_build.py --orig <dir with the old files>
       --argv <check_qa16_cmd.sh scratch>/argv.txt --data <MIT-BIH csv dir> --tmp <dir>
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
CHANGED = ('layers.py', 'model.py', 'config.py', 'load_model.py', 'forecast_wrap.py')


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
    from spikingjelly.clock_driven import functional
    sys.argv = ['train.py'] + argv
    import train as mod
    got = {}
    M = mod.make_adamw

    def mwrap(model, *a, **k):
        got['model'] = model
        got['state0'] = {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()}
        o = M(model, *a, **k)
        got['opt'] = o
        got['rng'] = (torch.get_rng_state().clone(), torch.cuda.get_rng_state().clone(), np.random.get_state()[1].copy(),
                      random.getstate())
        return o

    def swrap(*a, **k):
        raise Stop()
    mod.make_adamw, mod.get_scheduler = mwrap, swrap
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
    dev = next(m.parameters()).device
    name = {id(p): n for n, p in m.named_parameters()}
    groups = [(tuple(name[id(p)] for p in g['params']), g['lr'], g['weight_decay']) for g in got['opt'].param_groups]
    b = next(iter(got['test']))
    x = b[0][:16].float().to(dev)
    y = b[1][:16].to(dev)
    cap = {}
    nf = m.neo_forward

    def nwrap(neo_in, *a, **k):
        cap['neo_in'] = neo_in.detach().clone()
        r = nf(neo_in, *a, **k)
        cap['x_neo'] = r[1].detach().clone()
        return r
    m.neo_forward = nwrap
    m.eval()
    with torch.no_grad():
        functional.reset_net(m)
        ye = m(x)
    ye = ye[0] if isinstance(ye, tuple) else ye
    u0 = None
    if 'neo_in' in cap:
        with torch.no_grad():
            functional.reset_net(m)
            _, u0 = m.encoding_neo(cap['neo_in'], return_pre=True)
            functional.reset_net(m)
    lf = bool(getattr(m, 'neo_late_fuse', False))
    ye_lf0 = None
    if lf:                                      # lf_bn weight / bias at 0 -> the state adds nothing
        keep = {}
        with torch.no_grad():
            for i, blk in enumerate(m.data_block):
                keep[i] = (blk.ssa.lf_bn.weight.detach().clone(), blk.ssa.lf_bn.bias.detach().clone())
                blk.ssa.lf_bn.weight.zero_()
                blk.ssa.lf_bn.bias.zero_()
            functional.reset_net(m)
            y0 = m(x)
            for i, blk in enumerate(m.data_block):
                blk.ssa.lf_bn.weight.copy_(keep[i][0])
                blk.ssa.lf_bn.bias.copy_(keep[i][1])
        ye_lf0 = (y0[0] if isinstance(y0, tuple) else y0).detach().cpu()
    m.neo_forward = nf
    m.train()
    functional.reset_net(m)
    yo = m(x)
    yo = yo[0] if isinstance(yo, tuple) else yo
    loss = torch.nn.functional.cross_entropy(yo, y.long().squeeze(-1))
    opt = got['opt']
    opt.zero_grad(set_to_none=True)
    loss.backward()
    grads = {n: (None if p.grad is None else float(p.grad.abs().sum())) for n, p in m.named_parameters()}
    opt.step()
    functional.reset_net(m)
    after = {n: p.detach().cpu().clone() for n, p in m.named_parameters()}
    res = dict(groups=groups, rng=(got['rng'][0], got['rng'][1].cpu(), got['rng'][2], got['rng'][3]), ye=ye.detach().cpu(),
               x_neo=cap['x_neo'].cpu() if 'x_neo' in cap else None, u0=None if u0 is None else u0.detach().cpu(), ye_lf0=ye_lf0,
               loss=float(loss), grads=grads, after=after, log=got.get('log', ''), lf=lf, qpos=bool(getattr(m, 'neo_qpos', False)),
               state=got['state0'])
    torch.save(res, out)


def run(tree, argv, out):
    p = subprocess.run([sys.executable, '-B', os.path.abspath(__file__), '--worker', tree, '--out', out,
                        '--wargv', pickle.dumps(argv).hex()], capture_output=True, text=True)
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
    ap.add_argument('--orig'); ap.add_argument('--argv'); ap.add_argument('--data'); ap.add_argument('--tmp')
    a = ap.parse_args()
    if a.worker:
        worker(a.worker, pickle.loads(bytes.fromhex(a.wargv)), a.out)
        return
    import torch
    old = os.path.join(os.path.realpath(a.tmp), 'old', 'classification')
    shutil.rmtree(os.path.dirname(old), ignore_errors=True); os.makedirs(old)
    for f in glob.glob(os.path.join(HERE, '*.py')):
        shutil.copy(f, old)
    for f in CHANGED:
        shutil.copy(os.path.join(a.orig, f), os.path.join(old, f))
    os.symlink(os.path.realpath(os.path.join(HERE, '..', 'forecasting')), os.path.join(os.path.dirname(old), 'forecasting'))
    for f in CHANGED:
        ok(f'old tree {f} = --orig copy, new {f} differs from it',
           open(os.path.join(old, f), 'rb').read() == open(os.path.join(a.orig, f), 'rb').read()
           and open(os.path.join(HERE, f), 'rb').read() != open(os.path.join(a.orig, f), 'rb').read())
    L, LINE = {}, {}
    for ln in open(a.argv):
        t, n, msg, argv = ln.rstrip('\n').split('|', 3)
        if argv:
            L[t] = argv.split()
    q2 = [x.strip() for x in open(os.path.join(os.path.dirname(a.argv), 'q2.txt')) if x.strip()]
    q1 = [x.strip() for x in open(os.path.join(os.path.dirname(a.argv), 'q1.txt')) if x.strip()]
    key = {}
    for pre, Q in (('G', q1), ('Q', q2)):
        for j, l in enumerate(Q, 1):
            c = l.split('COND=')[1].split()[0]
            pe = '1' if ' PE=1 ' in l else '0'
            s = l.split()[-1]
            if s == '42':
                key[(c, pe)] = f'{pre}{j}'
    B = 'rd_pop_lif_memd'
    need = {('F', '0'): (B, '0'), ('F', '1'): (B, '1'), ('M', '0'): (B + '_nml', '0'), ('U', '0'): (B + '_nqu', '0'),
            ('L', '0'): (B + '_lf', '0'), ('L', '1'): (B + '_lf', '1'), ('LM', '0'): (B + '_lfnml', '0'), ('LM', '1'): (B + '_lfnml', '1'),
            ('P', '0'): (B + '_npos', '0'), ('P', '1'): (B + '_npos', '1')}
    W = os.path.join(os.path.realpath(a.tmp), 'w'); os.makedirs(W, exist_ok=True)

    def prep(k):
        t = key[need[k]]
        argv = list(L[t])
        if argv.pop(0) != './train.py':
            raise SystemExit(f'{t}: not a train.py call')
        argv[argv.index('--root_path') + 1] = a.data
        argv[argv.index('--log_dir') + 1] = os.path.join(W, 'log', f'{k[0]}{k[1]}')
        return argv
    R = {}
    for k in need:
        R[k] = run(HERE, prep(k), os.path.join(W, f'{k[0]}{k[1]}.pt'))
        if k in (('F', '0'), ('F', '1'), ('M', '0'), ('U', '0')):
            R[k + ('old',)] = run(old, prep(k), os.path.join(W, f'{k[0]}{k[1]}_old.pt'))
    # b1
    for k in (('F', '0'), ('F', '1'), ('M', '0'), ('U', '0')):
        n, o = R[k], R[k + ('old',)]
        ok(f'b1 {k[0]}{k[1]}: new = old (initial state_dict {len(n["state"])} tensors, groups, RNG, eval output, step loss, parameters after it)',
           same_state(o['state'], n['state']) and o['groups'] == n['groups'] and same_rng(o['rng'], n['rng'])
           and torch.equal(o['ye'], n['ye']) and o['loss'] == n['loss'] and same_state(o['after'], n['after']) and not n['lf'] and not n['qpos'],
           f"loss {n['loss']:.6f}")
    # b2
    def extra_ok(nw, tw, prefix_ok):
        ex = [kk for kk in nw['state'] if kk not in tw['state']]
        base = {kk: v for kk, v in nw['state'].items() if kk in tw['state']}
        return ex, (list(base) == list(tw['state']) and all(torch.equal(base[kk], tw['state'][kk]) for kk in base)
                    and len(ex) > 0 and all(prefix_ok(kk) for kk in ex))
    for k, tw, what in ((('L', '0'), ('F', '0'), 'lf_bn'), (('L', '1'), ('F', '1'), 'lf_bn'), (('LM', '0'), ('M', '0'), 'lf_bn'),
                        (('P', '0'), ('M', '0'), 'neo_qpos_table')):
        nw, t = R[k], R[tw]
        ex, good = extra_ok(nw, t, (lambda kk: '.ssa.lf_bn.' in kk) if what == 'lf_bn' else (lambda kk: kk == 'neo_qpos_table'))
        vals = True
        for kk in ex:
            v = nw['state'][kk]
            if kk.endswith('.weight') or kk.endswith('running_var'):
                vals = vals and bool((v == 1).all())
            elif kk.endswith('.bias') or kk.endswith('running_mean') or kk.endswith('num_batches_tracked') or kk == 'neo_qpos_table':
                vals = vals and bool((v == 0).all())
            else:
                vals = False
        if what == 'neo_qpos_table':
            vals = vals and tuple(nw['state']['neo_qpos_table'].shape) == (11, 1, 1, 384)
        gn = [(tuple(p for p in g[0] if p not in ex), g[1], g[2]) for g in nw['groups']]
        gn = [g for g in gn if g[0]]
        newg = {p: g[2] for g in nw['groups'] for p in g[0] if p in ex}
        gwant = all(v == 0.0 for kk, v in newg.items()) if what == 'lf_bn' else all(v > 0 for v in newg.values())
        ok(f'b2 {k[0]}{k[1]} = {tw[0]}{tw[1]} initial state + {len(ex)} new tensors ({what}, default values), same RNG, same groups apart from them',
           good and vals and same_rng(nw['rng'], t['rng']) and gn == t['groups'] and len(newg) > 0 and gwant,
           f'new {ex[:4]} weight decay {sorted(set(newg.values()))}')
    # b3
    for k, tw in ((('L', '0'), ('F', '0')), (('L', '1'), ('F', '1')), (('LM', '0'), ('M', '0')), (('LM', '1'), ('M', '0'))):
        nw, t = R[k], R[tw]
        D = nw['x_neo'].shape[-1] // 2
        first, second = nw['x_neo'][..., :D], nw['x_neo'][..., D:]
        if k == ('LM', '1'):                    # no stored M1 case here: compare the memoryless state with LM0's (bias does not touch it)
            t = R[('LM', '0')]
            ref2 = t['x_neo'][..., D:]
        else:
            ref2 = t['x_neo']
        e1 = float((first - nw['u0']).abs().max())
        ok(f'b3 {k[0]}{k[1]}: Neocortex output = [u0 ; {"F" if k[0] == "L" else "M"} state] (shape {tuple(nw["x_neo"].shape)})',
           nw['x_neo'].shape[-1] == 2 * ref2.shape[-1] and torch.equal(second, ref2) and e1 == 0.0, f'max |first half - u0| {e1:.3g}')
    # b4
    for k in (('L', '0'), ('LM', '0')):
        nw, u = R[k], R[('U', '0')]
        e = float((nw['ye_lf0'] - u['ye']).abs().max())
        ok(f'b4 {k[0]}{k[1]} with lf_bn at 0 = U0 eval output', torch.equal(nw['ye_lf0'], u['ye']), f'max diff {e:.3g}')
    # b5
    ok('b5 P0 eval output = M0 eval output (table at zero)', torch.equal(R[('P', '0')]['ye'], R[('M', '0')]['ye']))
    # b6
    for k in (('L', '0'), ('L', '1')):
        g = R[k]['grads']
        lfb = [n for n in g if '.ssa.lf_bn.' in n]
        qb = [n for n in g if '.ssa.q_bn.' in n]
        tb = [n for n in g if n.startswith('time_block.') and n.endswith('weight')]
        ok(f'b6 {k[0]}{k[1]} step: lf_bn ({len(lfb)}), q_bn ({len(qb)}), Neocortex layer weights ({len(tb)}) get a non-zero gradient',
           all(len(z) > 0 and all(g[n] is not None and g[n] > 0 for n in z) for z in (lfb, qb, tb)))
    # LM: the memoryless Neocortex (one step from a zero state) passes no spike to its layers at the start, so their input weights get
    # no gradient -- the same as the stored memoryless model M (checked: the same zero-gradient set as M0)
    g, gm = R[('LM', '0')]['grads'], R[('M', '0')]['grads']
    lfb = [n for n in g if '.ssa.lf_bn.' in n]
    qb = [n for n in g if '.ssa.q_bn.' in n]
    z_lm = sorted(n for n in g if n.startswith('time_block.') and not (g[n] or 0) > 0)
    z_m = sorted(n for n in gm if n.startswith('time_block.') and not (gm[n] or 0) > 0)
    ok(f'b6 LM0 step: lf_bn ({len(lfb)}) and q_bn ({len(qb)}) get a non-zero gradient; the Neocortex tensors without one = those of M0 '
       f'({len(z_m)})', all(len(z) > 0 and all(g[n] is not None and g[n] > 0 for n in z) for z in (lfb, qb)) and z_lm == z_m and len(z_m) > 0,
       f'{z_lm[:4]}')
    g = R[('P', '0')]['grads']
    ok('b6 P0 step: neo_qpos_table gets a non-zero gradient', g.get('neo_qpos_table') is not None and g['neo_qpos_table'] > 0,
       str(g.get('neo_qpos_table')))
    # b7
    for k in need:
        rel = os.path.relpath(R[k]['log'], W)
        nlf, nmem, nqp = '_nlf' in rel, '_nomem' in rel, '_nqpos' in rel
        want = {'F': (0, 0, 0), 'M': (0, 1, 0), 'U': (0, 0, 0), 'L': (1, 0, 0), 'LM': (1, 1, 0), 'P': (0, 1, 1)}[k[0]]
        ok(f'b7 {k[0]}{k[1]} run folder markers _nlf / _nomem / _nqpos = {want}', (nlf, nmem, nqp) == tuple(bool(v) for v in want), rel)
    print(f'FAILED {len(FAIL)}: {FAIL}' if FAIL else 'ALL PASS', flush=True)
    raise SystemExit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
