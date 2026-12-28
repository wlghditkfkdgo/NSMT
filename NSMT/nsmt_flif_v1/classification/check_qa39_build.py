"""MODI 2026-12-29 (qa39 / E41): what the models of qa39 read at one hippocampus step (--hippo_T 1), and the code before against the code after
the change (fail-closed).

usage (from NSMT/): <env python> -I -B nsmt_flif_v1/classification/check_qa39_build.py --tmp <new dir> --old <NSMT folder of a checkout with the
       code before the change> [--gpus 0,1,2,3] [--out <txt>]

Every case = the command line of the runner (as in scripts/qa39_jobs.py), run by train.train() in its own process up to the point where the
optimizer exists; only the training csv may be opened (audit hook). 24 patches (8 / 8), seed 42.
  F0 / Fv / Fb  Neocortex state carried: no position / position vector added to the query / position bias of the scores
  M0 / Mv / Mb  the same with the state reset at every patch          D0 / Db  Spikformer(DE) without / with the bias
Checks
  a - g  as in check_qa38_build.py (its worker is used), for the six models with a Neocortex at one hippocampus step
  f      F0 = M0 at the start; each position variant = its base + one table of zeros
  g      at the zero table: logits, cross-entropy (32 training beats, no class weights) and every shared gradient of the variant = those of the base;
         the table gets a gradient
  t      the vector enters the query source only: with random vectors neo_forward returns exactly the state without vectors + the vector of the
         patch (so nothing of it runs on through the state), and the same embedding spikes; training and evaluation mode
  s      Spikformer(DE): Q / K / V read the hippocampus embedding, one step, no Neocortex module runs
  h      code before = code after: F, M and Mv at --hippo_T 4 and F0 / D0 at --hippo_T 1 (every model the old runner accepts): initial state, optimizer
         groups, RNG, first gradients, logits, and (not D0) firing rates / interventions after one training epoch (the worker stops at 145 steps;
         the training fold has 120 batches)
"""
import argparse
import os
import pickle
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
E = 'PATCH=8 STRIDE=8 VAL=1'
B = 'rd_pop_lif_memd'
CASES = {'F0': (B, E + ' HT=1'), 'Fv': (B + '_qpos', E + ' HT=1'), 'Fb': (B, E + ' PE=1 HT=1'), 'M0': (B + '_nml', E + ' HT=1'), 'Mv': (B + '_npos', E + ' HT=1'),
         'Mb': (B + '_nml', E + ' PE=1 HT=1'), 'F4': (B, E), 'M4': (B + '_nml', E), 'P4': (B + '_npos', E)}
CASES_D = {'D0': ('spkall_lif', E + ' HT=1'), 'Db': ('spkall_lif', E + ' PE=1 HT=1')}
PARAMS = {'F0': 1055616, 'Fv': 1064832, 'Fb': 1055992, 'M0': 1055616, 'Mv': 1064832, 'Mb': 1055992, 'F4': 1055616, 'M4': 1055616, 'P4': 1064832, 'D0': 895104, 'Db': 895480}
RB = 'data_block.0.ssa.relative_bias_table'
FAIL, LINES = [], []


def ok(name, cond, msg=''):
    s = ('PASS ' if cond else 'FAIL ') + name + (f'  | {msg}' if msg else '')
    LINES.append(s)
    print(s, flush=True)
    if not cond:
        FAIL.append(name)


class Stop(Exception):
    pass


def build(argv, data, cls):
    """the model, optimizer and training loader of train.train() (the code in the folder cls)"""
    os.chdir(cls)
    sys.path.insert(0, cls)
    real = os.path.realpath(data)

    def audit(ev, args):
        if ev == 'open' and isinstance(args[0], str) and os.path.realpath(args[0]).startswith(real) and 'test' in os.path.basename(args[0]).lower():
            print('REFUSED test file', args[0], flush=True)
            os._exit(77)
    sys.addaudithook(audit)
    import random
    import numpy as np
    import torch
    sys.argv = ['train.py'] + argv
    import train as mod
    got = {}
    A, CL = mod.make_adamw, mod.create_loader

    def awrap(model, *a, **k):
        got['model'] = model
        got['state0'] = {n: v.detach().cpu().clone() for n, v in model.state_dict().items()}
        got['opt'] = A(model, *a, **k)
        got['rng'] = (torch.get_rng_state().clone(), torch.cuda.get_rng_state().cpu().clone(), np.random.get_state()[1].copy(), random.getstate())
        return got['opt']

    def clwrap(*a, **k):
        r = CL(*a, **k)
        got.setdefault('loader', r[0][0] if isinstance(r[0], tuple) else r[0])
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
    return mod, got


def worker_d(argv, out, data, cls):
    """Spikformer(DE): sources and shapes of Q / K / V, one training step"""
    mod, got = build(argv, data, cls)
    import torch
    from spikingjelly.clock_driven import functional
    m = got['model']
    dev = next(m.parameters()).device
    mod.set_random_seed(0)
    b = next(iter(got['loader']))
    x, y = b[0][:32].float().to(dev), b[1][:32].long().squeeze(-1).to(dev)
    ssa = m.data_block[0].ssa
    cap, ran = {}, []
    EN = m.encoding.forward

    def ewrap(px, *a, **k):
        cap['E'] = EN(px, *a, **k)
        return cap['E']
    m.encoding.forward = ewrap
    for t in ('q_linear', 'k_linear', 'v_linear'):
        getattr(ssa, t).register_forward_pre_hook(lambda _, i, t=t: cap.__setitem__(t, i[0].detach().clone()))
    for n, q in m.named_modules():
        if n.startswith(('time_block', 'encoding_neo')):
            q.register_forward_hook(lambda _, i, o, n=n: ran.append(n))
    m.train(); m.train_mode = 'training'
    mod.set_random_seed(1)
    functional.reset_net(m)
    o = m(x)
    o = o[0] if isinstance(o, tuple) else o
    loss = torch.nn.CrossEntropyLoss()(o, y)
    m.zero_grad(set_to_none=True)
    loss.backward()
    functional.reset_net(m)
    g = {n: (None if p.grad is None else p.grad.detach().cpu().clone()) for n, p in m.named_parameters()}
    name = {id(p): n for n, p in m.named_parameters()}
    torch.save(dict(params=int(sum(p.numel() for p in m.parameters() if p.requires_grad)), shape=tuple(cap['E'].shape), binary=bool(((cap['E'] == 0) | (cap['E'] == 1)).all()),
                    src={t: bool(torch.equal(cap[t], cap['E'].detach().flatten(0, 1))) for t in ('q_linear', 'k_linear', 'v_linear')}, ran=sorted(set(ran)), loss=float(loss),
                    logits=o.detach().cpu(), grad=g, state0=got['state0'], rng=got['rng'],
                    groups=[(tuple(name[id(p)] for p in q['params']), q['lr'], q['weight_decay']) for q in got['opt'].param_groups]), out)


def worker_t(argv, out, data, cls):
    """the position vector: what neo_forward returns with random vectors against zero vectors"""
    mod, got = build(argv, data, cls)
    import torch
    from spikingjelly.clock_driven import functional
    m = got['model']
    dev = next(m.parameters()).device
    mod.set_random_seed(0)
    x = next(iter(got['loader']))[0][:32].float().to(dev)
    NF, cap = m.neo_forward, []

    def nwrap(*a, **k):
        r = NF(*a, **k)
        cap.append([t.detach().clone() for t in r])
        return r
    m.neo_forward = nwrap
    T = torch.randn_like(m.neo_qpos_table)
    rec = {}
    sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
    for md in ('train', 'eval'):
        for tab in ('zero', 'random'):
            m.load_state_dict(sd)
            m.neo_qpos_table.data.copy_(T if tab == 'random' else torch.zeros_like(T))
            m.train(md == 'train'); m.train_mode = 'training' if md == 'train' else 'testing'
            mod.set_random_seed(1)
            functional.reset_net(m)
            with torch.no_grad():
                m(x)
            functional.reset_net(m)
        (e0, u0), (e1, u1) = cap[-2:]
        rec[md] = dict(sum=bool(torch.equal(u1, u0 + T)), spikes=bool(torch.equal(e0, e1)), moved=bool((u1 != u0).any(-1).all()), active=float((u0 != 0).float().mean()),
                       shape=tuple(u1.shape), n=len(cap))
    torch.save(rec, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker'); ap.add_argument('--data')
    ap.add_argument('--tmp'); ap.add_argument('--gpus', default='0,1,2,3'); ap.add_argument('--old'); ap.add_argument('--out')
    a = ap.parse_args()
    if a.worker:
        w = pickle.load(open(a.worker, 'rb'))
        dict(d=worker_d, t=worker_t)[w['what']](w['argv'], w['out'], a.data, w['cls'])
        return
    sys.path.insert(0, os.path.join(HERE, 'scripts'))
    import qa36_jobs as q36
    import numpy as np
    import torch
    os.makedirs(a.tmp)
    old = os.path.join(os.path.abspath(a.old), 'nsmt_flif_v1', 'classification')
    if os.path.realpath(old) == os.path.realpath(HERE) or 'qa39' in open(os.path.join(old, 'model.py')).read() or 'qa39' not in open(os.path.join(HERE, 'model.py')).read():
        raise SystemExit('--old: a checkout before the change')
    todo = [(c, 'q38', HERE) for c in CASES] + [(c, 'd', HERE) for c in CASES_D] + [('Fv', 't', HERE), ('Mv', 't', HERE)] + [(c, 'q38', old) for c in ('F4', 'M4', 'P4', 'F0')] + [('D0', 'd', old)]
    todo.sort(key=lambda t: (t[1] != 'q38', t[0][0] != 'F', t[0][1] != '4'))
    run, R, key = {}, {}, lambda t: ('old ' if t[2] == old else '') + t[0] + ('' if t[1] != 't' else ' table')
    while todo or run:
        for g in a.gpus.split(','):
            if g in run and run[g][1].poll() is not None:
                t, p = run.pop(g)
                f = os.path.join(a.tmp, key(t).replace(' ', '_'))
                if p.returncode != 0:
                    print(open(f + '.txt').read()[-4000:])
                    raise SystemExit(f'worker {key(t)}: rc {p.returncode}')
                R[key(t)] = torch.load(f + '.pt')
                print('...', key(t), flush=True)
            if g not in run and todo:
                t = todo.pop(0)
                c, what, cls = t
                f = os.path.join(a.tmp, key(t).replace(' ', '_'))
                cond, env = {**CASES, **CASES_D}[c]
                with tempfile.TemporaryDirectory(prefix='qa39b.') as tmp:
                    line = q36.edit_argv(q36.capture(f'COND={cond} {env} SUITE=flif-v1-mitbih-qa39chk', q36.RM, [42, 0], tmp), 'mitbih')
                line = [x.replace('{MITDATA}', q36.MITDATA) for x in line[1:]]
                line[line.index('--log_dir') + 1] = os.path.join(f, 'MITBIH')
                pickle.dump(dict(argv=line, out=f + '.pt', what=what, cls=cls), open(f + '.pkl', 'wb'))
                script = os.path.join(cls, 'check_qa38_build.py') if what == 'q38' else os.path.abspath(__file__)
                run[g] = (t, subprocess.Popen([sys.executable, '-I', '-B', script, '--worker', f + '.pkl', '--data', q36.MITDATA], stdout=open(f + '.txt', 'w'), stderr=subprocess.STDOUT,
                                              env=dict(os.environ, CUDA_VISIBLE_DEVICES=g, OMP_NUM_THREADS='4')))
        import time
        time.sleep(1)
    H, NE = 'hippocampus', ('neocortex', 'neocortex (one copy)')
    for c in CASES:
        r = R[c]
        T, Bn, N, D = r['shape']
        want_T = 4 if c[1] == '4' else 1
        s = r['src']
        ok(f'a {c}: attention inputs', s == dict(q_linear='not used', k_linear=H, v_linear=H) and r['direct'] and r['src_q_bn'] in NE, f"q <- {r['src_q_bn']} through q_bn only, k <- {s['k_linear']}, v <- {s['v_linear']}")
        ok(f'a {c}: signal forms and shapes', r['E_binary'] and not r['neo_binary'] and r['kv_binary'] and r['q_binary'] is None and (T, N, D) == (want_T, 24, 384) and r['kv_shape'] == (T, Bn, N, D)
           and r['neo_shape'] == (N, Bn, 1, D), f"hippocampus steps {T}, Neocortex output real-valued {r['neo_shape']}, K / V 0/1 {r['kv_shape']}, Q {r['q_shape']}")
        ok(f'a {c}: every signal is active (share of nonzero entries)', all(0.005 < v <= 1 for v in r['rates'].values()) and r['rates']['E'] < 1, ', '.join(f'{k} {v:.3f}' for k, v in r['rates'].items()))
        nc, hc, carry = r['neo_input_changed'], r['hip_input_changed'], c[0] == 'F'
        ok(f'b {c}: Neocortex input of patches 0-11 replaced -> only Q changes', nc['q'][0] > 0 and nc['k'] == nc['v'] == (0, 0), f'changed patches (early, later) {nc}')
        ok(f'b {c}: Q of the later patches {"also changes (state carried)" if carry else "does not change (state reset at every patch)"}', nc['q'][1] == (12 if carry else 0), f"{nc['q'][1]} of 12")
        ok(f'b {c}: hippocampus input of patches 0-11 replaced -> only K and V change, at those patches', all(hc[t][0] > 0 and hc[t][1] == 0 for t in 'kv') and hc['q'] == (0, 0), f'{hc}')
        ok(f'c {c}: the Neocortex reaches the output only through Q', r['neo_changes_logits'] and r['cut']['Q'] and not r['cut']['KV'], f"logits unchanged with the held input(s): {r['cut']}")
        g = r['grads']
        ok(f'd {c}: gradient at the Neocortex output, only through Q; K, V and the Neocortex weights get one', g['all']['neo_out'] > 0 and g['KV']['neo_out'] == g['all']['neo_out'] and g['Q']['neo_out'] == 0.
           and g['all']['k'] > 0 and g['all']['v'] > 0 and g['all']['neo_weights'] > 0, f"sum|grad| {g['all']['neo_out']:.4g}; K, V detached {g['KV']['neo_out']:.4g}; Q detached {g['Q']['neo_out']:.4g}")
        ok(f'e {c}: no state left from the batch before', r['reset'])
        ok(f'f {c}: parameters, one loader', r['params'] == PARAMS[c] and r['n_loaders'] == 1, f"{r['params']:,}")
    same = lambda x, y: list(x) == list(y) and all(torch.equal(x[k], y[k]) for k in x)
    rng = lambda x, y: torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]) and np.array_equal(x[2], y[2]) and x[3] == y[3]
    ok('f F0 = M0: initial values, optimizer groups and RNG state', same(R['F0']['state0'], R['M0']['state0']) and R['F0']['groups'] == R['M0']['groups'] and rng(R['F0']['rng'], R['M0']['rng']),
       f"{len(R['F0']['state0'])} tensors")
    for v, b0, par, shape in (('Fv', 'F0', 'neo_qpos_table', (24, 1, 1, 384)), ('Mv', 'M0', 'neo_qpos_table', (24, 1, 1, 384)), ('P4', 'M4', 'neo_qpos_table', (24, 1, 1, 384)),
                              ('Fb', 'F0', RB, (47, 8)), ('Mb', 'M0', RB, (47, 8)), ('Db', 'D0', RB, (47, 8))):
        x, y = R[v], R[b0]
        new = [n for n in x['state0'] if n not in y['state0']]
        t = x['state0'].get(par)
        ok(f'f {v} = {b0} + a table of zeros', t is not None and set(new) <= {par, RB.rsplit('.', 1)[0] + '.rel_pos_idx'} and tuple(t.shape) == shape and bool((t == 0).all())
           and x['params'] - y['params'] == t.numel() and same({n: q for n, q in x['state0'].items() if n not in new}, y['state0']) and rng(x['rng'], y['rng']), f"{par} {tuple(t.shape)}, +{t.numel():,} parameters")
        gx, gy = (x['grad'], y['grad']) if v[0] == 'D' else (x['grad_full'], y['grad_full'])
        eq = [n for n in gy if (gy[n] is None) != (gx[n] is None) or (gy[n] is not None and not torch.equal(gy[n], gx[n]))]
        lx, ly, qx, qy = (x['logits'], y['logits'], x['loss'], y['loss']) if v[0] == 'D' else (x['base0'], y['base0'], x['grads']['all']['loss'], y['grads']['all']['loss'])
        ok(f'g {v} at the zero table = {b0}: logits, cross-entropy and every shared gradient', torch.equal(lx, ly) and qx == qy and not eq, f'{len(gy)} shared tensors, different {eq[:3]}')
        tg = gx[par]
        ok(f'g {v}: the table gets a gradient' + (' at every patch' if par[0] == 'n' else ''), tg is not None and bool((tg.abs().flatten(1).sum(1) > 0).all() if par[0] == 'n' else tg.abs().sum() > 0),
           f'sum|grad| {float(tg.abs().sum()):.4g}')
    for c in ('Fv', 'Mv'):
        for md, q in R[c + ' table'].items():
            ok(f't {c} ({md} mode): query source = state without vectors + the vector of the patch; same embedding spikes', q['sum'] and q['spikes'] and q['moved'] and q['active'] > .5, f'{q}')
    for c in CASES_D:
        r = R[c]
        ok(f's {c}: Q / K / V read the hippocampus embedding; one step; no Neocortex module runs', all(r['src'].values()) and r['binary'] and r['shape'] == (1, 32, 24, 384) and not r['ran']
           and r['params'] == PARAMS[c] and all(float(r['grad'][f'data_block.0.ssa.{t}_linear.weight'].abs().sum()) > 0 for t in 'qkv'), f"{r['shape']}, {r['params']:,} parameters")
    for c in ('F4', 'M4', 'P4', 'F0', 'D0'):
        x, y = R[c], R['old ' + c]
        gk = 'grad' if c == 'D0' else 'grad_full'
        gd = [n for n in y[gk] if (x[gk][n] is None) != (y[gk][n] is None) or (y[gk][n] is not None and not torch.equal(x[gk][n], y[gk][n]))]
        rest = ('params', 'shape', 'src', 'ran', 'loss') if c == 'D0' else ('params', 'shape', 'src', 'src_q_bn', 'rates', 'neo_input_changed', 'hip_input_changed', 'cut', 'grads')
        ok(f"h {c} (hippo_T {x['shape'][0]}): the code before = the code after", same(x['state0'], y['state0']) and x['groups'] == y['groups'] and rng(x['rng'], y['rng']) and not gd and list(x[gk]) == list(y[gk])
           and torch.equal(x['logits' if c == 'D0' else 'base0'], y['logits' if c == 'D0' else 'base0']) and all(x[k] == y[k] for k in rest),
           f"{len(y['state0'])} tensors, {len(y[gk])} gradients" + ('' if c == 'D0' else ', rates and interventions after one training epoch (120 steps)'))
    LINES.append(f'{len(LINES)} checks, {len(FAIL)} failed')
    print(LINES[-1])
    if a.out:
        with open(a.out, 'w') as f:
            f.write('\n'.join(LINES) + '\n')
    sys.exit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
