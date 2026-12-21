"""MODI 2026-12-21 (qa22 / E24, multi-timescale query): fail-closed checks of the --neo_mtq change (neurons.py / layers.py / model.py /
config.py / load_model.py) on the real training paths of the three tasks: train.py (MIT-BIH), train_forecast.py (ETT) and train_ad.py
(AD) run with the runners' exact arguments (recorded by the fake python of forecasting/scripts/check_qa22_cmd.sh) until the scheduler
is built (make_adamw and get_scheduler wrapped; the real make_adamw runs). Each case runs in its own process. The old code = a copy of
every top-level .py of this folder with the changed files taken from the base commit (--orig).
  b1  F (MIT-BIH VAL=1 bias off / on, ETTh1 H96, ETTm1 H96, AD SMD): new code = old code (initial state_dict, parameter groups, RNG
      state after make_adamw, eval output on the first eval batch, and one check optimizer step: its loss and every parameter after
      it). The check step is not the training loop (no scheduler; MIT-BIH: unweighted CE on a 16-sample validation batch; ETT: a
      small batch with a manual step), so b1 is a representative regression check of the default path, not a full-run equality
  b2  MQ-m = F's initial state exactly (no new tensor), MQ-s = F's apart from the last Neocortex soma weight (= blk_mask x the row
      sum of F's) plus the buffer blk_mask; the RNG state after make_adamw and the parameter groups equal F's
  b3  the query source (the time_block output) = an independent recomputation from the stream entering the last Neocortex neuron:
      F = its soma membrane before reset; MQ-m = branch k(d) state for unit d (k(d) = d // (D / K)); MQ-s = a hand-written soma loop
      over the masked branch mix (v <- v + (a - v) / tau_s, s = [v >= theta], v <- v - theta s); MQ queries and training-step
      losses differ from F's (the untrained eval outputs are equal in all three: reported)
  b4  the check step: MQ-m: q_bn and the Neocortex layer weights get a gradient, the last soma weight none (grad is None: its
      spikes are unused); MQ-s: the masked-out soma weights get exactly 0, the kept ones a non-zero gradient
  b5  the seed folder name (not its parents, which carry the condition name): MQ-m _mtqm_, MQ-s _mtqs_, F neither
  b6  heads: with H heads and K = 4 blocks, every head reads one branch (MIT-BIH / ETTm1 / AD SMD) or two (ETTh1, H = 2) -- reported
usage (classification folder, one GPU): CUDA_VISIBLE_DEVICES=0 python check_qa22_build.py --orig <dir with the old files>
       --argv <check_qa22_cmd.sh run folder>/argv.txt --tmp <dir> (a new private folder is made under --tmp; nothing is deleted)
"""
import argparse
import glob
import os
import pickle
import random
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
FAIL = []
CHANGED = ('neurons.py', 'layers.py', 'model.py', 'config.py', 'load_model.py')


def ok(name, cond, msg=''):
    print(('PASS ' if cond else 'FAIL ') + name + (f'  {msg}' if msg else ''), flush=True)   # msg also on PASS (reported values)
    if not cond:
        FAIL.append(name)


class Stop(Exception):
    pass


def worker(tree, entry, argv, out):
    os.chdir(tree)
    sys.path.insert(0, tree)
    import numpy as np
    import torch
    from spikingjelly.clock_driven import functional
    sys.argv = [entry] + argv
    mod = __import__(entry[:-3])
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
    if entry == 'train.py':
        CL = mod.create_loader

        def clwrap(*a, **k):
            r = CL(*a, **k)
            if not k.get('train', a[0] if a else True):
                got['test'] = r[0]
            elif isinstance(r[0], tuple):                           # --mitbih_val: (train, validation) loaders; the eval batch
                got['test'] = r[0][1]                               # comes from the (unshuffled) validation loader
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
    else:
        DP = mod.data_provider

        def dpwrap(da, flag, *a, **k):
            r = DP(da, flag, *a, **k)
            got[flag] = r[1]
            return r
        mod.data_provider = dpwrap
        CF = mod.Config.set_args

        def cfwrap(self, cfg):
            r = CF(self, cfg)
            got['args'] = self
            return r
        mod.Config.set_args = cfwrap
        try:
            mod.main()
        except Stop:
            pass
        got['log'] = got['args'].save_log_path
    m = got['model']
    dev = next(m.parameters()).device
    inner = getattr(m, 'inner', m)
    tb = inner.time_block
    lastn = tb.Mem[-1].lif
    name = {id(p): n for n, p in m.named_parameters()}
    groups = [(tuple(name[id(p)] for p in g['params']), g['lr'], g['weight_decay']) for g in got['opt'].param_groups]
    b = next(iter(got['test']))
    x = b[0][:(16 if entry == 'train.py' else 4)].float().to(dev)
    cap = {}
    h1 = tb.register_forward_hook(lambda mod_, i, o: cap.__setitem__('q', o.detach().clone()))
    h2 = lastn.register_forward_pre_hook(lambda mod_, i: cap.__setitem__('u', i[0].detach().clone()))
    m.eval()
    if hasattr(m, 'train_mode'):
        m.train_mode = 'testing'
    with torch.no_grad():
        functional.reset_net(m)
        ye = m(x)
    ye = ye[0] if isinstance(ye, tuple) else ye
    h1.remove(); h2.remove()
    n = lastn.neuron
    u = cap['u']                                                    # [T, B', N1, D]
    T, Bp, N1, D = u.shape
    with torch.no_grad():
        s_, aux = n(u.reshape(T, Bp * N1, D), analog='pre', return_aux=True)
    pre = aux['analog'].reshape(T, Bp, N1, D)
    st = aux['state']                                               # [T, B' N1, D, K]
    K = st.shape[-1]
    blk = torch.div(torch.arange(D, device=st.device), D // K, rounding_mode='floor')
    gath = st.gather(-1, blk.view(1, 1, D, 1).expand(T, Bp * N1, D, 1)).squeeze(-1).reshape(T, Bp, N1, D)
    soma = n.soma
    w = soma.weight.detach() * (soma.blk_mask if 'blk_mask' in soma._buffers else 1.)
    v = torch.zeros(Bp * N1, D, device=st.device)
    hand = []
    with torch.no_grad():
        for t in range(T):
            a = (w * st[t]).sum(-1)
            ch = v + (a - v) / soma.current_tau_s()
            sp = (ch - soma.threshold >= 0).to(ch.dtype)
            hand.append(ch)
            v = ch - soma.threshold * sp
    hand = torch.stack(hand).reshape(T, Bp, N1, D)
    q = cap['q'].reshape(T, Bp, N1, D)
    H = None
    for mm in inner.modules():
        if hasattr(mm, 'num_heads') and hasattr(mm, 'q_bn'):
            H = int(mm.num_heads)
            break
    m.train()
    if hasattr(m, 'train_mode'):
        m.train_mode = 'training'
    functional.reset_net(m)
    if entry == 'train.py':
        yb = b[1][:16].to(dev)
        yo = m(x)
        yo = yo[0] if isinstance(yo, tuple) else yo
        loss = torch.nn.functional.cross_entropy(yo, yb.long().squeeze(-1))
    elif entry == 'train_forecast.py':
        yo = m(x)
        loss = torch.nn.functional.l1_loss(yo, b[1][:4].float().to(dev)[:, -yo.shape[1]:, :])
    else:
        yo = m(x)
        loss = torch.nn.functional.mse_loss(yo, x)
    opt = got['opt']
    opt.zero_grad(set_to_none=True)
    loss.backward()
    grads = {nn_: (None if p.grad is None else p.grad.detach().cpu().clone()) for nn_, p in m.named_parameters()}
    opt.step()
    functional.reset_net(m)
    after = {nn_: p.detach().cpu().clone() for nn_, p in m.named_parameters()}
    sname = [k for k in got['state0'] if k.endswith('time_block.Mem.%d.lif.neuron.soma.weight' % (len(tb.Mem) - 1))]
    res = dict(groups=groups, rng=(got['rng'][0], got['rng'][1].cpu(), got['rng'][2], got['rng'][3]), ye=ye.detach().cpu(),
               q=q.cpu(), pre=pre.cpu(), gath=gath.cpu(), hand=hand.cpu(), loss=float(loss), grads=grads, after=after,
               log=got.get('log', ''), state=got['state0'], mtq=getattr(inner, 'neo_mtq', 'none'), D=D, K=K, H=H, sname=sname,
               mask=(soma.blk_mask.detach().cpu() if 'blk_mask' in soma._buffers else None))
    torch.save(res, out)


def run(tree, entry, argv, out):
    p = subprocess.run([sys.executable, '-B', os.path.abspath(__file__), '--worker', tree, '--entry', entry, '--out', out,
                        '--wargv', pickle.dumps(argv).hex()], capture_output=True, text=True)
    if p.returncode != 0 or not os.path.isfile(out):
        print(p.stdout[-3000:], p.stderr[-3000:])
        raise SystemExit(f'worker failed: {tree} {entry} {out}')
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
    ap.add_argument('--worker'); ap.add_argument('--entry'); ap.add_argument('--out'); ap.add_argument('--wargv')
    ap.add_argument('--orig'); ap.add_argument('--argv'); ap.add_argument('--tmp')
    a = ap.parse_args()
    if a.worker:
        worker(a.worker, a.entry, pickle.loads(bytes.fromhex(a.wargv)), a.out)
        return
    import torch
    # a new private folder under --tmp (Codex AK P2-9: never delete an existing path)
    old = os.path.join(tempfile.mkdtemp(prefix='qa22build_old_', dir=os.path.realpath(a.tmp)), 'classification')
    os.makedirs(old)
    for f in glob.glob(os.path.join(HERE, '*.py')):
        shutil.copy(f, old)
    for f in CHANGED:
        shutil.copy(os.path.join(a.orig, f), os.path.join(old, f))
    for d in ('forecasting', 'anomaly_detection'):
        os.symlink(os.path.realpath(os.path.join(HERE, '..', d)), os.path.join(os.path.dirname(old), d))
    for f in CHANGED:
        ok(f'old tree {f} = --orig copy, new {f} differs from it',
           open(os.path.join(old, f), 'rb').read() == open(os.path.join(a.orig, f), 'rb').read()
           and open(os.path.join(HERE, f), 'rb').read() != open(os.path.join(a.orig, f), 'rb').read())
    L = {}
    for ln in open(a.argv):
        t, n, msg, argv = ln.rstrip('\n').split('|', 3)
        if argv:
            L[t] = argv.split()
    q2 = [x.strip() for x in open(os.path.join(os.path.dirname(a.argv), 'q2.txt')) if x.strip()]
    q1 = [x.strip() for x in open(os.path.join(os.path.dirname(a.argv), 'q1.txt')) if x.strip()]
    find = {}
    for pre, Q in (('G', q1), ('Q', q2)):
        for j, l in enumerate(Q, 1):
            c = l.split('COND=')[1].split()[0]
            if 'run_mitbih4' in l and l.split()[-1] == '42':
                find[('mit', 'pe1' if ' PE=1 ' in l else 'pe0', c)] = f'{pre}{j}'
            if 'run_ett_dual' in l and l.split()[-1] == '42' and l.split()[-2] == '96':
                find[('ett', l.split()[-3], c)] = f'{pre}{j}'
    B = 'rd_pop_lif_memd'
    for c in (B, B + '_mtqm', B + '_mtqs'):
        find[('ad', 'SMD', c)] = f'A_{c}_SMD'
    for ds in ('ETTh1', 'ETTm1'):                                   # F on ETTm1 H96: not queued (stored qa21 rows); use the MQ line's twin
        if ('ett', ds, B) not in find:
            t = find[('ett', ds, B + '_mtqm')]
            find[('ett', ds, B)] = 'B' + t[1:]
    W = os.path.join(os.path.realpath(a.tmp), 'w'); os.makedirs(W, exist_ok=True)
    ENTRY = {'mit': 'train.py', 'ett': 'train_forecast.py', 'ad': 'train_ad.py'}

    def prep(k):
        t = find[k]
        argv = list(L[t])
        e = argv.pop(0)
        if e != './' + ENTRY[k[0]]:
            raise SystemExit(f'{t}: not a {ENTRY[k[0]]} call ({e})')
        argv[argv.index('--log_dir') + 1] = os.path.join(W, 'log', '_'.join(k))
        return argv
    SET = [('mit', 'pe0'), ('mit', 'pe1'), ('ett', 'ETTh1'), ('ett', 'ETTm1'), ('ad', 'SMD')]
    R = {}
    for task, st in SET:
        for c in (B, B + '_mtqm', B + '_mtqs'):
            k = (task, st, c)
            R[k] = run(HERE, ENTRY[task], prep(k), os.path.join(W, '_'.join(k) + '.pt'))
        k = (task, st, B)
        R[k + ('old',)] = run(old, ENTRY[task], prep(k), os.path.join(W, '_'.join(k) + '_old.pt'))
    for task, st in SET:
        f, fo, mm, ms = R[(task, st, B)], R[(task, st, B, 'old')], R[(task, st, B + '_mtqm')], R[(task, st, B + '_mtqs')]
        tag = f'{task} {st}'
        # b1
        ok(f'b1 {tag} F: new = old (initial state_dict {len(f["state"])} tensors, groups, RNG, eval output, step loss, parameters after it)',
           same_state(fo['state'], f['state']) and fo['groups'] == f['groups'] and same_rng(fo['rng'], f['rng'])
           and torch.equal(fo['ye'], f['ye']) and fo['loss'] == f['loss'] and same_state(fo['after'], f['after']) and f['mtq'] == 'none',
           f"loss {f['loss']:.6f}")
        # b2
        ok(f'b2 {tag} MQ-m: initial state = F exactly, same RNG and groups', same_state(mm['state'], f['state']) and same_rng(mm['rng'], f['rng'])
           and mm['groups'] == f['groups'] and mm['mtq'] == 'member')
        sn = ms['sname']
        ex = [k for k in ms['state'] if k not in f['state']]
        base = {k: v for k, v in ms['state'].items() if k in f['state']}
        same_rest = list(base) == list(f['state']) and all(torch.equal(base[k], f['state'][k]) for k in base if k not in sn)
        msk = ms['mask']
        wsoma = (len(sn) == 1 and msk is not None and torch.equal(ms['state'][sn[0]], msk * f['state'][sn[0]].sum(-1, keepdim=True))
                 and not torch.equal(ms['state'][sn[0]], f['state'][sn[0]]))
        ok(f'b2 {tag} MQ-s: initial state = F apart from {sn} (= mask x row sum) + {ex}; same RNG and groups',
           same_rest and wsoma and ex == [sn[0][:-len('weight')] + 'blk_mask'] and same_rng(ms['rng'], f['rng']) and ms['groups'] == f['groups']
           and ms['mtq'] == 'soma' and bool((msk.sum(-1) == 1).all()))
        # b3
        e_f = float((f['q'] - f['pre']).abs().max())
        e_m = float((mm['q'] - mm['gath']).abs().max())
        e_s = float((ms['q'] - ms['hand']).abs().max())
        e_s2 = float((ms['q'] - ms['pre']).abs().max())
        ok(f'b3 {tag} F query = the soma membrane before reset (recomputed)', torch.equal(f['q'], f['pre']), f'max diff {e_f:.3g}')
        ok(f'b3 {tag} MQ-m query = branch k(d) state of unit d (recomputed)', torch.equal(mm['q'], mm['gath']), f'max diff {e_m:.3g}')
        ok(f'b3 {tag} MQ-s query = the hand-written soma loop over the masked mix (|diff| <= 1e-6) and = its pre-reset readout',
           e_s <= 1e-6 and torch.equal(ms['q'], ms['pre']), f'max diff {e_s:.3g} / {e_s2:.3g}')
        # untrained eval (BatchNorm running statistics at their defaults): the attention output does not reach the readout in any
        # model, so the eval outputs of F / MQ-m / MQ-s are equal at initialisation (reported); the training-mode step loss differs
        ok(f'b3 {tag} MQ queries and training-step losses differ from F', not torch.equal(mm['q'], f['q']) and not torch.equal(ms['q'], f['q'])
           and mm['loss'] != f['loss'] and ms['loss'] != f['loss'],
           f"eval outputs equal to F at init: MQ-m {torch.equal(mm['ye'], f['ye'])}, MQ-s {torch.equal(ms['ye'], f['ye'])}; "
           f"loss F {f['loss']:.6f} MQ-m {mm['loss']:.6f} MQ-s {ms['loss']:.6f}")
        # b4
        g = mm['grads']
        sw = [k for k in g if k == mm['sname'][0]] if mm['sname'] else []
        qb = [k for k in g if '.q_bn.' in k]
        tw = [k for k in g if '.time_block.Mem.' in ('.' + k) and k.endswith('w_in.weight')]
        nz = lambda t: t is not None and float(t.abs().sum()) > 0
        ok(f'b4 {tag} MQ-m step: q_bn ({len(qb)}) and Neocortex w_in ({len(tw)}) get a gradient, the last soma weight none (grad is None)',
           len(sw) == 1 and g[sw[0]] is None and qb and all(nz(g[k]) for k in qb) and tw and all(nz(g[k]) for k in tw),
           f"last soma grad {'None' if not sw or g[sw[0]] is None else float(g[sw[0]].abs().sum())}")
        g = ms['grads']
        gs = g[ms['sname'][0]]
        ok(f'b4 {tag} MQ-s step: masked-out soma weights get exactly 0, the kept ones a non-zero gradient',
           gs is not None and float((gs * (1 - msk)).abs().max()) == 0. and float((gs * msk).abs().sum()) > 0)
        # b5
        for c, r, want in ((B, f, ''), (B + '_mtqm', mm, '_mtqm'), (B + '_mtqs', ms, '_mtqs')):
            rel = os.path.basename(os.path.dirname(r['log']))          # the seed folder only (its parents carry the condition name)
            okm = (f'{want}_' in rel and ('_mtqs' if want == '_mtqm' else '_mtqm') not in rel) if want else ('_mtqm' not in rel and '_mtqs' not in rel)
            ok(f'b5 {tag} {c} run folder marker {want or "none"}', okm, rel)
        # b6
        D, K, H = f['D'], f['K'], f['H']
        per = sorted({len({(h * (D // H) + i) // (D // K) for i in range(D // H)}) for h in range(H)}) if H else None
        want = [2] if (task, st) == ('ett', 'ETTh1') else [1]
        ok(f'b6 {tag} D {D}, H {H}, K {K}: branches per head {per}', per == want)
    print(f'FAILED {len(FAIL)}: {FAIL}' if FAIL else 'ALL PASS', flush=True)
    raise SystemExit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
