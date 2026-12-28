"""MODI 2026-12-28 (qa38 / E40): what the MIT-BIH models of qa38 read, on the real training code path (fail-closed).

usage (from NSMT/, one free GPU): <env python> -I -B nsmt_flif_v1/classification/check_qa38_build.py --tmp <new dir> --gpu 0 [--out <txt>]

Every case = the stored runner's command line (scripts/run_mitbih4.sh, recorded with a fake python), run by train.train() in its own process
up to the point where the optimizer exists. Only the training csv is opened (11 patches: --test_last 1; 8/8: --val_only 1); an audit hook
stops the process if a file with 'test' in its name is opened from the data folder.
  Q  rd_pop_lif_spk (Qs)       K  rd_pop_lif_spk_kv (KVs)       F  rd_pop_lif_memd       R  rd_pop_lif_memr       S  rd_pop_lif_spkd
  L  rd_lif_memd (one LIF)     M8 / P8  rd_pop_lif_memd_nml / _npos at patch 8 / stride 8 (24 patches)
Checks
     (d, f, g at the initial weights; a, b, c, e after 145 training steps, when every path is active)
  a  inputs seen by q_linear / k_linear / v_linear / q_bn (forward pre-hooks): which tensor, shape, 0 / 1 or real-valued
  b  interventions on one input only (eval mode): the first N // 2 patches of the Neocortex input, or of the hippocampus input, are taken
     from another beat; which of the attention's Q / K / V change, and at which patches (state carried from earlier patches)
  c  cuts: with the Neocortex input replaced but the listed attention input(s) held at their original values the logits are the original
     ones bit by bit (no other path from the Neocortex to the output)
  d  gradient: one training step reaches the Neocortex; with the listed attention input(s) detached it does not
  e  reset: the output of a batch does not depend on the batch before it (functional.reset_net as in train.py)
  f  parameters, initial state, optimizer groups and RNG: K = Q; P8 = M8 + a zero table [24, 1, 1, 384] (9,216 values)
  g  P8 with the zero table = M8: same logits, same loss, same gradient of every shared parameter; the table gets a gradient
"""
import argparse
import json
import os
import pickle
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = {'Q': ('rd_pop_lif_spk', 'TLAST=1'), 'K': ('rd_pop_lif_spk_kv', 'TLAST=1'), 'F': ('rd_pop_lif_memd', 'TLAST=1'),
         'R': ('rd_pop_lif_memr', 'TLAST=1'), 'S': ('rd_pop_lif_spkd', 'TLAST=1'), 'L': ('rd_lif_memd', 'TLAST=1'),
         'M8': ('rd_pop_lif_memd_nml', 'PATCH=8 STRIDE=8 VAL=1'), 'P8': ('rd_pop_lif_memd_npos', 'PATCH=8 STRIDE=8 VAL=1')}
PARAMS = {'Q': 1230720, 'K': 1230720, 'F': 1083264, 'R': 1083264, 'S': 1083264, 'L': 1078656}
FAIL, LINES = [], []


def ok(name, cond, msg=''):
    s = ('PASS ' if cond else 'FAIL ') + name + (f'  | {msg}' if msg else '')
    LINES.append(s)
    print(s, flush=True)
    if not cond:
        FAIL.append(name)


class Stop(Exception):
    pass


def worker(argv, out, data):
    os.chdir(HERE)
    sys.path.insert(0, HERE)
    real = os.path.realpath(data)

    def audit(ev, args):
        if ev == 'open' and isinstance(args[0], str) and os.path.realpath(args[0]).startswith(real) and 'test' in os.path.basename(args[0]).lower():
            print('REFUSED test file', args[0], flush=True)
            os._exit(77)
    sys.addaudithook(audit)
    import random
    import numpy as np
    import torch
    from spikingjelly.clock_driven import functional
    sys.argv = ['train.py'] + argv
    import train as mod
    got = {}
    A, CL = mod.make_adamw, mod.create_loader

    def awrap(model, *a, **k):
        got['model'] = model
        got['state0'] = {n: v.detach().cpu().clone() for n, v in model.state_dict().items()}
        o = A(model, *a, **k)
        got['opt'] = o
        got['rng'] = (torch.get_rng_state().clone(), torch.cuda.get_rng_state().cpu().clone(), np.random.get_state()[1].copy(), random.getstate())
        return o

    def clwrap(*a, **k):
        r = CL(*a, **k)
        got.setdefault('loader', r[0][0] if isinstance(r[0], tuple) else r[0])
        got['n_loaders'] = got.get('n_loaders', 0) + 1
        return r

    def swrap(*a, **k):
        raise Stop()
    mod.make_adamw, mod.create_loader, mod.get_scheduler = awrap, clwrap, swrap
    args = mod.Config()
    args.set_args(mod.parse_arguments())
    mod.set_random_seed(args.seed)
    try:
        mod.train(args)
    except Stop:
        pass
    m = got['model']
    dev = next(m.parameters()).device
    name = {id(p): n for n, p in m.named_parameters()}
    groups = [(tuple(name[id(p)] for p in g['params']), g['lr'], g['weight_decay']) for g in got['opt'].param_groups]
    mod.set_random_seed(0)
    b = next(iter(got['loader']))
    x, y = b[0][:32].float().to(dev), b[1][:32].long().squeeze(-1).to(dev)
    x2 = b[0][32:64].float().to(dev)
    ssa = m.data_block[0].ssa
    assert len(m.data_block) == 1                                      # one attention block: no later block the state could reach
    direct = bool(getattr(ssa, 'q_direct', False))                     # the query is q_bn's output (no q_linear, no query LIF)
    assert direct == (ssa.q_lif is None) == (ssa.q_linear is None)
    cap, mode = {}, {}
    NF, EN = m.neo_forward, m.encoding.forward

    def swap(t, tok, bat):                                             # the first N // 2 patches from the next beat of the batch
        n = t.shape[tok] // 2
        r = t.roll(1, bat)
        idx = [slice(None)] * t.dim()
        idx[tok] = slice(0, n)
        t = t.clone()
        t[tuple(idx)] = r[tuple(idx)]
        return t

    def nwrap(neo_in, *a, **k):
        if mode.get('neo'):
            neo_in = swap(neo_in, 0, 1)
        r = NF(neo_in, *a, **k)
        cap['neo'] = r[1].detach().clone()
        cap['neo_t'] = r[1]
        if r[1].requires_grad:
            r[1].retain_grad()
        return r

    def ewrap(px, *a, **k):
        if mode.get('hip'):
            px = swap(px, 2, 1)
        r = EN(px, *a, **k)
        cap['E'] = r.detach().clone()
        return r
    m.neo_forward, m.encoding.forward = nwrap, ewrap
    inp, outp, hold = {}, {}, {}
    det = set()

    def pre(tag):
        def f(_, i):
            inp[tag] = i[0].detach().clone()
            if tag in det:
                return (i[0].detach(),)
        return f

    def post(tag):
        def f(_, i, o):
            if tag in hold:
                return hold[tag]
            outp[tag] = o.detach().clone()
        return f
    for t in ('q_linear', 'k_linear', 'v_linear', 'q_bn'):             # q_linear / q_lif are None in the direct-query models
        if getattr(ssa, t) is not None:
            getattr(ssa, t).register_forward_pre_hook(pre(t))
    for t in ('q_lif', 'k_lif', 'v_lif', 'q_bn', 'attn_lif'):
        if getattr(ssa, t) is not None:
            getattr(ssa, t).register_forward_hook(post(t))

    @torch.no_grad()
    def run(xx, **md):
        mode.clear(); mode.update(md); inp.clear(); outp.clear()
        functional.reset_net(m)
        o = m(xx)
        functional.reset_net(m)
        return (o[0] if isinstance(o, tuple) else o).detach().cpu()
    rec = {}
    # gradients of one training step (the first training batch of set_random_seed(0)), then with attention inputs detached
    crit = torch.nn.CrossEntropyLoss()
    grads = {}
    sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
    for nm, d in (('all', ()), ('Q', ('q_bn',) if direct else ('q_linear',)), ('KV', ('k_linear', 'v_linear'))):
        m.load_state_dict(sd)
        det.clear(); det.update(d)
        m.train(); m.train_mode = 'training'
        mod.set_random_seed(1)
        mode.clear()
        functional.reset_net(m)
        o = m(x)
        loss = crit(o[0] if isinstance(o, tuple) else o, y)
        m.zero_grad(set_to_none=True)
        loss.backward()
        functional.reset_net(m)
        g = {n: (None if p.grad is None else p.grad.detach().cpu().clone()) for n, p in m.named_parameters()}
        nt = cap['neo_t'].grad
        grads[nm] = dict(loss=float(loss), neo_out=0. if nt is None else float(nt.abs().sum()),
                         neo_weights=float(sum(0. if v is None else v.abs().sum() for n, v in g.items() if n.startswith(('time_block.', 'encoding_neo.')))),
                         k=float(g['data_block.0.ssa.k_linear.weight'].abs().sum()), v=float(g['data_block.0.ssa.v_linear.weight'].abs().sum()),
                         q=0. if g.get('data_block.0.ssa.q_linear.weight') is None else float(g['data_block.0.ssa.q_linear.weight'].abs().sum()))
        if nm == 'all':
            rec['grad_full'] = g
    m.load_state_dict(sd)
    rec['grads'] = grads

    def passes(n, step):                                               # n training batches; step = with the optimizer
        m.train(); m.train_mode = 'training'
        mode.clear(); hold.clear(); det.clear()
        mod.set_random_seed(0)
        opt = got['opt']
        for i, bb in enumerate(got['loader']):
            if i == n:
                break
            functional.reset_net(m)
            with torch.set_grad_enabled(step):
                o = m(bb[0].float().to(dev))
            if step:
                opt.zero_grad(set_to_none=True)
                crit(o[0] if isinstance(o, tuple) else o, bb[1].long().squeeze(-1).to(dev)).backward()
                opt.step()
        functional.reset_net(m)
        m.eval(); m.train_mode = 'testing'
    # the BatchNorm running statistics start at mean 0 / variance 1, with which almost no neuron fires in eval mode: 60 training-mode passes
    # without a gradient (only the running statistics change) for the logits of check g, then 145 optimizer steps (about one epoch) so that
    # the spikes of every path are active for the checks a, b, c, e
    passes(60, False)
    rec['base0'] = run(x)
    passes(145, True)
    base = run(x)
    c0 = {k: v for k, v in cap.items() if k != 'neo_t'}
    in0, out0 = dict(inp), dict(outp)
    T, B, N, D = c0['E'].shape
    NEOx = c0['neo'].transpose(0, 2).expand(T, -1, -1, -1).contiguous()  # [T_h, B, N, D] as in Block.forward

    def src(t):
        """which tensor the module read: hippocampus embedding output over T_h | Neocortex output (over T_h, or one copy)."""
        if t not in in0:
            return 'not used'
        a = in0[t]
        a = a.transpose(-1, -2) if t == 'q_bn' else a
        for nm, ref in (('hippocampus', c0['E'].flatten(0, 1)), ('neocortex', NEOx.flatten(0, 1)), ('neocortex (one copy)', NEOx[0])):
            if a.shape == ref.shape and torch.equal(a, ref):
                return nm
        return f'other {tuple(a.shape)}'
    is01 = lambda t: bool(((t == 0) | (t == 1)).all())
    rec.update(params=int(sum(p.numel() for p in m.parameters() if p.requires_grad)), shape=(T, B, N, D), direct=direct,
               src={t: src(t) for t in ('q_linear', 'k_linear', 'v_linear')}, src_q_bn=src('q_bn') if direct else 'q_linear output',
               neo_binary=is01(c0['neo']), neo_shape=tuple(c0['neo'].shape), E_binary=is01(c0['E']),
               rates=dict(E=float(c0['E'].mean()), neo=float((c0['neo'] != 0).float().mean()), k=float(out0['k_lif'].mean()), v=float(out0['v_lif'].mean()),
                          q=float((out0['q_bn' if direct else 'q_lif'] != 0).float().mean())),
               kv_binary=is01(out0['k_lif']) and is01(out0['v_lif']), kv_shape=tuple(out0['k_lif'].shape),
               q_binary=None if direct else is01(out0['q_lif']), q_shape=tuple(out0['q_bn' if direct else 'q_lif'].shape), n_loaders=got['n_loaders'])

    def q_of(o):                                                       # [.., B, N, D]
        return o['q_bn'].transpose(-1, -2)[None] if direct else o['q_lif']

    def changed(o):
        r = {}
        for nm, a, z in (('q', q_of(o), q_of(out0)), ('k', o['k_lif'], out0['k_lif']), ('v', o['v_lif'], out0['v_lif'])):
            d = (a != z).any(-1).any(0).any(0)                         # per patch
            r[nm] = (int(d[:N // 2].sum()), int(d[N // 2:].sum()))
        return r
    y1 = run(x, neo=1)
    rec['neo_input_changed'] = changed(outp)
    rec['neo_changes_logits'] = not torch.equal(y1, base)
    run(x, hip=1)
    rec['hip_input_changed'] = changed(outp)
    # cuts: the Neocortex input replaced, the listed attention inputs held at their original values
    cuts = {'Q': ['q_bn'] if direct else ['q_lif'], 'KV': ['k_lif', 'v_lif'], 'K': ['k_lif'], 'V': ['v_lif']}
    rec['cut'] = {}
    for nm, ks in cuts.items():
        hold.clear(); hold.update({k: out0[k] for k in ks})
        rec['cut'][nm] = bool(torch.equal(run(x, neo=1), base))
    hold.clear()
    # reset between batches
    run(x2)
    rec['reset'] = bool(torch.equal(run(x), base))
    keep = torch.equal(run(x), base)
    rec['reset'] = rec['reset'] and bool(keep)
    rec['state0'], rec['groups'], rec['rng'] = got['state0'], groups, got['rng']
    torch.save(rec, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker'); ap.add_argument('--data')
    ap.add_argument('--tmp'); ap.add_argument('--gpu', default='0'); ap.add_argument('--out')
    a = ap.parse_args()
    if a.worker:
        w = pickle.load(open(a.worker, 'rb'))
        worker(w['argv'], w['out'], a.data)
        return
    sys.path.insert(0, os.path.join(HERE, 'scripts'))
    import qa36_jobs as q36
    import torch
    import numpy as np
    os.makedirs(a.tmp)
    R = {}
    for c, (cond, env) in CASES.items():
        with tempfile.TemporaryDirectory(prefix='qa38b.') as tmp:
            line = q36.capture(f'COND={cond} {env} SUITE=flif-v1-mitbih-qa38chk', q36.RM, [42, 0], tmp)
        if c in ('M8', 'P8'):
            line = q36.edit_argv(line, 'mitbih')
        line = [x.replace('{LOG}', os.path.join(a.tmp, c)).replace('{MITDATA}', q36.MITDATA) for x in line[1:]]
        line[line.index('--log_dir') + 1] = os.path.join(a.tmp, c, 'MITBIH')
        line[line.index('--root_path') + 1] = q36.MITDATA
        w = dict(argv=line, out=os.path.join(a.tmp, f'{c}.pt'))
        pickle.dump(w, open(os.path.join(a.tmp, f'{c}.pkl'), 'wb'))
        env_ = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpu, OMP_NUM_THREADS='4')
        p = subprocess.run([sys.executable, '-I', '-B', os.path.abspath(__file__), '--worker', os.path.join(a.tmp, f'{c}.pkl'), '--data', q36.MITDATA],
                           env=env_, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if p.returncode != 0:
            print(p.stdout[-4000:])
            raise SystemExit(f'worker {c}: rc {p.returncode}')
        R[c] = torch.load(w['out'])
    H, NE, N1 = 'hippocampus', 'neocortex', 'neocortex (one copy)'
    for c, r in R.items():
        T, B, N, D = r['shape']
        s = r['src']
        kv_neo = c == 'K'
        if c == 'K':
            want = dict(q_linear=H, k_linear=NE, v_linear=NE)
        elif c == 'Q':
            want = dict(q_linear=NE, k_linear=H, v_linear=H)
        else:
            want = dict(q_linear='not used', k_linear=H, v_linear=H)
        good = s == want and (r['direct'] == (c not in ('K', 'Q'))) and (r['src_q_bn'] == (N1 if r['direct'] else 'q_linear output'))
        ok(f'a {c}: attention inputs', good, f"q <- {s['q_linear'] if not r['direct'] else r['src_q_bn'] + ' through q_bn only'}, k <- {s['k_linear']}, v <- {s['v_linear']}")
        spk = c in ('K', 'Q', 'S')
        ok(f'a {c}: signal forms and shapes', r['E_binary'] and r['neo_binary'] == spk and r['kv_binary'] and r['q_binary'] in ((None,) if r['direct'] else (True,))
           and (T, N, D) == (4, 24 if c.endswith('8') else 11, 384) and r['kv_shape'] == (T, B, N, D) and r['neo_shape'] == (N, B, 1, D),
           f"Neocortex output {'0/1 spikes' if r['neo_binary'] else 'real-valued'} {r['neo_shape']}, K / V 0/1 {r['kv_shape']}, "
           f"Q {'real-valued' if r['direct'] else '0/1'} {r['q_shape']}")
        ok(f'a {c}: every signal is active (share of nonzero entries)', all(0.005 < v <= 1 for v in r['rates'].values()) and not (r['E_binary'] and r['rates']['E'] == 1),
           ', '.join(f'{k} {v:.3f}' for k, v in r['rates'].items()))
        n1, n2 = N // 2, N - N // 2
        nc, hc = r['neo_input_changed'], r['hip_input_changed']
        carry = c not in ('M8', 'P8')
        tgt, oth = (('k', 'v'), ('q',)) if kv_neo else (('q',), ('k', 'v'))
        ok(f'b {c}: Neocortex input of patches 0-{n1 - 1} replaced -> only {"K and V" if kv_neo else "Q"} change',
           all(nc[t][0] > 0 for t in tgt) and all(nc[t] == (0, 0) for t in oth), f'changed patches (early, later) {nc}')
        ok(f'b {c}: later patches {"also change (state carried across patches)" if carry else "do not change (state reset at every patch)"}',
           all((nc[t][1] > 0) == carry for t in tgt), f"{ {t: nc[t][1] for t in tgt} } of {n2}")
        ok(f'b {c}: hippocampus input of patches 0-{n1 - 1} replaced -> only {"Q" if kv_neo else "K and V"} change, at those patches',
           all(hc[t][0] > 0 and hc[t][1] == 0 for t in oth) and all(hc[t] == (0, 0) for t in tgt), f'{hc}')
        cu = r['cut']
        ok(f'c {c}: the Neocortex reaches the output only through {"K and V" if kv_neo else "Q"}', r['neo_changes_logits'] and cu['KV' if kv_neo else 'Q']
           and not cu['Q' if kv_neo else 'KV'] and (not kv_neo or (not cu['K'] and not cu['V'])), f'logits unchanged with the held input(s): {cu}')
        g = r['grads']
        a_, q_, k_ = g['all'], g['Q'], g['KV']
        on, off = (q_, k_) if kv_neo else (k_, q_)
        neo = 'neo_out'                                                # gradient at the Neocortex output (its weights: see the next line)
        ok(f'd {c}: the gradient reaches the Neocortex output, and only through {"K and V" if kv_neo else "Q"}',
           a_[neo] > 0 and on[neo] == a_[neo] and off[neo] == 0. and a_['loss'] == q_['loss'] == k_['loss'],
           f"sum|grad| {a_[neo]:.4g}; {'Q' if kv_neo else 'K, V'} detached {on[neo]:.4g}; {'K, V' if kv_neo else 'Q'} detached {off[neo]:.4g}")
        ok(f'd {c}: K, V{"" if r["direct"] else " and Q"} projections and the Neocortex weights get a gradient', a_['k'] > 0 and a_['v'] > 0 and a_['neo_weights'] > 0
           and (r['direct'] or a_['q'] > 0), f"k {a_['k']:.4g} v {a_['v']:.4g} q {a_['q']:.4g} Neocortex {a_['neo_weights']:.4g}")
        ok(f'e {c}: no state left from the batch before', r['reset'])
        ok(f'f {c}: number of parameters', r['params'] == PARAMS.get(c, r['params']), f"{r['params']:,}")
        ok(f'f {c}: one loader built (training csv only)', r['n_loaders'] == 1)
    import random                                                      # noqa: F401  (rng tuples hold random.getstate())
    same = lambda x, y: list(x) == list(y) and all(torch.equal(x[k], y[k]) for k in x)
    rng = lambda x, y: torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]) and np.array_equal(x[2], y[2]) and x[3] == y[3]
    q, k = R['Q'], R['K']
    ok('f K = Q: same modules, initial values, optimizer groups and RNG state', same(q['state0'], k['state0']) and q['groups'] == k['groups'] and rng(q['rng'], k['rng']),
       f"{len(q['state0'])} tensors")
    m8, p8 = R['M8'], R['P8']
    ex = [n for n in p8['state0'] if n not in m8['state0']]
    t = p8['state0'].get('neo_qpos_table')
    ok('f P8 = M8 + the position table', ex == ['neo_qpos_table'] and tuple(t.shape) == (24, 1, 1, 384) and bool((t == 0).all()) and p8['params'] - m8['params'] == 9216
       and same({n: v for n, v in p8['state0'].items() if n not in ex}, m8['state0']) and rng(p8['rng'], m8['rng']), f"new {ex} {tuple(t.shape)}, {p8['params']:,} - {m8['params']:,} parameters")
    gm, gp = m8['grad_full'], p8['grad_full']
    tg = gp['neo_qpos_table']
    eq = [n for n in gm if (gm[n] is None) != (gp[n] is None) or (gm[n] is not None and not torch.equal(gm[n], gp[n]))]
    ok('g P8 at the zero table = M8: logits, training loss and every shared gradient', torch.equal(p8['base0'], m8['base0']) and p8['grads']['all']['loss'] == m8['grads']['all']['loss'] and not eq,
       f"{len(gm)} shared tensors, different {eq[:3]}")
    ok('g P8: every patch of the table gets a gradient', tg is not None and bool((tg.abs().sum((1, 2, 3)) > 0).all()), f'sum|grad| {float(tg.abs().sum()):.4g}')
    LINES.append(f'{len(LINES)} checks, {len(FAIL)} failed')
    print(LINES[-1])
    if a.out:
        with open(a.out, 'w') as f:
            f.write('\n'.join(LINES) + '\n')
    sys.exit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
