"""MODI 2026-12-29 (qa40 / E42): what the low-rank membrane query computes, on the real training code path (fail-closed).

usage (from NSMT/): <env python> -I -B nsmt_flif_v1/classification/check_qa40_build.py --tmp <new dir> --old <NSMT folder of a checkout before
                    the change> [--gpus 0,1,2,3] [--only s,o,g,v,t] [--out <txt>]

Every case = the stored runner's command line (run_mitbih4.sh / run_ett_dual.sh / run_ett_mixer.sh, recorded with a fake python), run by the
training script itself in its own process. No test row is used in s, o, g, t: the MIT-BIH test csv cannot be opened (audit hook; --test_last 1) and the
ETT script is given no test loader. Parts
  s  structure of F (rd_pop_lif_memd), mem (rd_pop_lif_mem) and r16 / r32 / r64 (rd_pop_lif_mem_qr<r>) on MIT-BIH and the four ETT datasets:
     s1 path and shapes   the last Neocortex soma membrane before its reset (recomputed here from that neuron's input current with the LIF
                          equations) -> down -> up -> q_bn -> q_lif -> binary query; real-valued input, no spike; every product recomputed
     s2 calls per forward down, up, q_bn, q_lif once each; the same projected row enters all 4 hippocampus steps; the query LIF runs over
                          those steps (recomputed; the SpikeDE LIF of --neuron_all lif: spike at v + (x - v) / 2 >= 1, v += (x - v - spike) / 2)
     s3 K / V             read the hippocampus embedding spikes, as in F and mem
     s4 gradients         finite and nonzero in down, up, q_bn, the Neocortex, K, V; none reaches the Neocortex with the projection input cut
     s5 initial values    every shared tensor, the optimizer groups of the shared parameters and all RNG states = F and mem; down and up are
                          trunc_normal(0.02) draws
     s6 size              parameters F + 2 D r (mem: F + D^2); real-valued multiplications of the two Linear layers per window
  o  no new option: the code before = the code after (all rows the run writes, every validation, the final weights and RNG states after two
     epochs on truncated loaders) for conditions of all three runners
  g  the new code reproduces the first training epochs of stored runs (F on MIT-BIH and ETT, mem on MIT-BIH): the rows of best_log_0.csv
     (MIT-BIH: train columns) and every validation of the epoch (ETT) as printed strings; ETT with NW=0 (no data loader worker processes),
     the setting of the registered runs, while the stored runs used 2 workers
  v  ETT: the stored best-validation weights of 4 finished F runs, evaluated by final_test of this code (the script's own evaluation of the
     test split), give every field of the stored RESULT row; only equal / different is printed
  t  report only, one training epoch on training data: scale of the query BatchNorm input (its eps is 1e-5) and the query firing by step
"""
import argparse
import csv
import hashlib
import json
import os
import pickle
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ETT = {'ETTh1': 32, 'ETTh2': 64, 'ETTm1': 64, 'ETTm2': 64}             # embedding width D
RANKS = (16, 32, 64)
FAIL, LINES = [], []


def ok(name, cond, msg=''):
    s = ('PASS ' if cond else 'FAIL ') + name + (f'  | {msg}' if msg else '')
    LINES.append(s)
    print(s, flush=True)
    if not cond:
        FAIL.append(name)


def note(s):
    LINES.append(s)
    print(s, flush=True)


class Stop(Exception):
    pass


class Few:
    """The first k batches of a loader."""
    def __init__(self, dl, k):
        self.dl, self.k, self.dataset = dl, k, dl.dataset

    def __len__(self):
        return min(self.k, len(self.dl))

    def __iter__(self):
        for i, b in enumerate(self.dl):
            if i == self.k:
                return
            yield b


# ---------------------------------------------------------------------------------------------------------------- in the worker process
def boot(task, argv, cls, data):
    os.chdir(cls)
    sys.path.insert(0, cls)
    real = os.path.realpath(data)

    def audit(ev, args):
        if ev == 'open' and isinstance(args[0], str) and os.path.realpath(args[0]).startswith(real) and 'test' in os.path.basename(args[0]).lower():
            print('REFUSED test file', args[0], flush=True)
            os._exit(77)
    sys.addaudithook(audit)
    sys.argv = [argv[0]] + argv[1:]
    if task == 'mit':
        import train as mod
    else:
        import train_forecast as mod
    return mod


def states():
    import random
    import numpy as np
    import torch
    return (torch.get_rng_state().clone(), torch.cuda.get_rng_state().cpu().clone(), np.random.get_state()[1].copy(), random.getstate())


def digest(sd):
    h = hashlib.sha256()
    for k in sd:
        t = sd[k].detach().cpu().contiguous()
        h.update(f'{k} {t.dtype} {tuple(t.shape)}'.encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def build(task, mod, few=None):
    """Run the training script up to its scheduler; returns the model, the optimizer, the training loader and the states there."""
    got = {}
    A = mod.make_adamw

    def aw(model, *a, **k):
        got['model'] = model
        got['state0'] = {n: v.detach().cpu().clone() for n, v in model.state_dict().items()}
        got['opt'] = A(model, *a, **k)
        got['rng'] = states()
        return got['opt']

    def sw(*a, **k):
        raise Stop()
    mod.make_adamw, mod.get_scheduler = aw, sw
    patch_loaders(task, mod, got, few)
    try:
        start(task, mod)
    except Stop:
        pass
    return got


def patch_loaders(task, mod, got, few):
    cut = lambda dl, k: dl if few is None else Few(dl, k)
    if task == 'mit':
        CL = mod.create_loader

        def cl(*a, **k):
            r = CL(*a, **k)
            assert not isinstance(r[0], tuple)                         # --test_last 1: the full training file, no validation part
            got.setdefault('loader', r[0])
            got['n_loaders'] = got.get('n_loaders', 0) + 1
            return (cut(r[0], few),) + tuple(r[1:])
        mod.create_loader = cl
    else:
        DP = mod.data_provider

        def dp(da, flag):
            if flag == 'test':
                return None, None                                      # no test loader in this check
            r = DP(da, flag)
            got.setdefault('loader' if flag == 'train' else flag, r[1])
            return r[0], cut(r[1], few if flag == 'train' else 3)
        mod.data_provider = dp


def start(task, mod):
    if task == 'mit':
        args = mod.Config()
        args.set_args(mod.parse_arguments())
        mod.set_random_seed(args.seed)
        mod.train(args)
    else:
        mod.main()


def batch(task, got, n, dev):
    b = next(iter(got['loader']))
    if task == 'mit':
        return b[0][:n].float().to(dev), b[1][:n].long().squeeze(-1).to(dev)
    return b[0][:n].float().to(dev), b[1][:n].float().to(dev)


def loss_fn(task, H):
    import torch
    if task == 'mit':
        ce = torch.nn.CrossEntropyLoss()
        return lambda o, y: ce(o[0] if isinstance(o, tuple) else o, y)
    l1 = torch.nn.L1Loss()
    return lambda o, y: l1(o, y[:, -H:, :])


def worker_s(w, data):
    mod = boot(w['task'], w['argv'], w['cls'], data)
    import torch
    from spikingjelly.clock_driven import functional
    task = w['task']
    got = build(task, mod)
    m = got['model']
    dev = next(m.parameters()).device
    inner = m if task == 'mit' else m.inner
    ssa = inner.data_block[0].ssa
    assert len(inner.data_block) == 1
    name = {id(p): n for n, p in m.named_parameters()}
    rec = dict(params=int(sum(p.numel() for p in m.parameters() if p.requires_grad)), state0=got['state0'], rng=got['rng'],
               groups=[(tuple(name[id(p)] for p in g['params']), g['lr'], g['weight_decay'], g['betas'], g['eps']) for g in got['opt'].param_groups])
    mod.set_random_seed(0)
    x, y = batch(task, got, 32 if task == 'mit' else 8, dev)
    crit = loss_fn(task, w['H'])
    low = type(ssa.q_linear).__name__ == 'LowRankLinear'
    direct = ssa.q_linear is None
    io, calls = {}, {}

    def hook(tag, module):
        def f(_, i, o):
            calls[tag] = calls.get(tag, 0) + 1
            io[tag] = (i[0].detach().clone(), (o[0] if isinstance(o, tuple) else o).detach().clone())
        module.register_forward_hook(f)
    if low:
        hook('down', ssa.q_linear.down), hook('up', ssa.q_linear.up)
    if not direct:
        hook('q_linear', ssa.q_linear), hook('q_lif', ssa.q_lif)
    for t in ('q_bn', 'k_linear', 'v_linear', 'k_lif', 'v_lif'):
        hook(t, getattr(ssa, t))
    last = inner.time_block.Mem[-1].lif
    hook('last_neuron', last)
    hook('hippo_embedding', inner.encoding)
    # the hippocampus embedding output that enters the attention block, and the attention products' operand q
    BF = inner.data_block[0].ssa.forward

    def bf(xx, *a, **k):
        io['ssa_x'] = (xx.detach().clone(),)
        return BF(xx, *a, **k)
    ssa.forward = bf
    ssa._op_counter = {}
    if low:
        kids = [(n, type(c).__name__) for n, c in ssa.q_linear.named_modules() if n]
        rec['kids'] = kids
        rec['bias'] = [ssa.q_linear.down.bias, ssa.q_linear.up.bias]
        rec['shapes'] = (tuple(ssa.q_linear.down.weight.shape), tuple(ssa.q_linear.up.weight.shape))
        rec['init'] = {t: dict(std=float(getattr(ssa.q_linear, t).weight.std()), mean=float(getattr(ssa.q_linear, t).weight.mean()),
                               absmax=float(getattr(ssa.q_linear, t).weight.abs().max())) for t in ('down', 'up')}
    rec['types'] = dict(q_bn=type(ssa.q_bn).__name__)
    if not direct:                                                     # --neuron_all lif: every hippocampus neuron is the SpikeDE LIF
        ql = ssa.q_lif.neuron
        rec['types'].update(q_lif=type(ql).__name__, layout=ssa.q_lif.layout, tau=float(ql.tau), th=float(ql.threshold), reset=ql.reset_mode, step=float(ql.step))
    # one training step (forward and backward) on the initial weights
    m.train(); m.train_mode = 'training'
    mod.set_random_seed(1)
    functional.reset_net(m)
    out = m(x)
    loss = crit(out, y)
    m.zero_grad(set_to_none=True)
    loss.backward()
    functional.reset_net(m)
    g = {n: (None if p.grad is None else p.grad.detach().cpu().clone()) for n, p in m.named_parameters()}
    rec['loss'] = float(loss)
    rec['calls'] = dict(calls)
    q_pre = 'data_block.0.ssa.' if task == 'mit' else 'inner.data_block.0.ssa.'
    tb = '' if task == 'mit' else 'inner.'
    gsum = lambda pred: float(sum(0. if v is None else v.abs().sum() for n, v in g.items() if pred(n)))
    fin = all(v is None or bool(torch.isfinite(v).all()) for v in g.values())
    rec['grad'] = dict(finite=fin, neo=gsum(lambda n: n.startswith((tb + 'time_block.', tb + 'encoding_neo.'))),
                       q_bn=gsum(lambda n: n.startswith(q_pre + 'q_bn.')), k=gsum(lambda n: n.startswith(q_pre + 'k_linear')),
                       v=gsum(lambda n: n.startswith(q_pre + 'v_linear')),
                       **({t: gsum(lambda n, t=t: n == q_pre + f'q_linear.{t}.weight') for t in ('down', 'up')} if low else
                          {} if direct else {'q_linear': gsum(lambda n: n == q_pre + 'q_linear.weight')}))
    if low:                                                            # every rank direction trains: a gradient in each row of down, each column of up
        gd, gu = g[q_pre + 'q_linear.down.weight'], g[q_pre + 'q_linear.up.weight']
        rec['grad_dirs'] = (int((gd.abs().sum(1) > 0).sum()), int((gu.abs().sum(0) > 0).sum()))
    # s1: the membrane recomputed from the neuron's input current [N, B, 1, D]
    nrn = last.neuron
    I = io['last_neuron'][0][:, :, 0, :]
    N, B, D = I.shape
    tau, wt = nrn.current_tau().reshape(-1), nrn.soma.weight.detach()
    u, v = I.new_zeros(B, D, tau.numel()), I.new_zeros(B, D)
    mem, spk = [], []
    for t in range(N):
        u = u + (I[t].unsqueeze(-1) - u) / tau                         # the branches: leaky integration, no reset
        c = v + ((wt * u).sum(-1) - v) / nrn.soma.tau_s                # the soma before its reset
        s = (c >= nrn.soma.threshold).to(c.dtype)
        v = c - nrn.soma.threshold * s
        mem.append(c), spk.append(s)
    mem, spk = torch.stack(mem, 1), torch.stack(spk, 1)                # [B, N, D]
    src = io['q_bn'][0].transpose(-1, -2) if direct else io['down' if low else 'q_linear'][0]
    rec['neo'] = dict(N=N, D=D, tau=[float(z) for z in tau], tau_s=float(nrn.soma.tau_s), src_shape=tuple(src.shape),
                      mem_err=float((src - mem).abs().max()), far=float(((src - mem).abs() > 1e-4).float().mean()),
                      distinct=int(torch.unique(src).numel()), is01=bool(((src == 0) | (src == 1)).all()),
                      soma_rate=float(spk.mean()), spike_err=float((io['last_neuron'][1][:, :, 0, :].transpose(0, 1) != spk).float().mean()),
                      reset_gap=float((mem * spk).sum() / spk.sum().clamp(min=1)), above=float((src >= nrn.soma.threshold).float().mean()))
    T = 4
    if not direct:
        z = src @ (ssa.q_linear.down.weight.T @ ssa.q_linear.up.weight.T if low else ssa.q_linear.weight.T)
        bi, bo = io['q_bn']
        li, lo = io['q_lif']
        rows = bi.transpose(-1, -2).reshape(T, B, N, D)
        X = bi.transpose(-1, -2).reshape(-1, D)
        bn = ssa.q_bn
        mu, var = X.mean(0), X.var(0, unbiased=False)
        own = ((X - mu) / torch.sqrt(var + bn.eps) * bn.weight.detach() + bn.bias.detach()).reshape(T, B, N, D)
        vv, sp = torch.zeros_like(li[0]), []
        for t in range(T):                                             # SpikeDE LIF: spike on v + (x - v) / 2 >= 1, then v += (x - v - spike) / 2
            s = (vv + (li[t] - vv) / 2. >= 1.).to(vv.dtype)
            vv = vv + (li[t] - vv) / 2. - s / 2.
            sp.append(s)
        sp = torch.stack(sp)
        rec['path'] = dict(bn_in=tuple(bi.shape), lif_in=tuple(li.shape), lif_out=tuple(lo.shape), proj_err=float((rows[0] - z).abs().max() / z.abs().max()),
                           same_rows=all(bool(torch.equal(rows[0], rows[t])) for t in range(1, T)), bn_err=float((li - own).abs().max()),
                           bn_to_lif=bool(torch.equal(li, bo.transpose(-1, -2).reshape(T, B, N, D))), lif_err=float((sp != lo).float().mean()),
                           out01=bool(((lo == 0) | (lo == 1)).all()), rate=float(lo.mean()), by_step=[float(lo[t].mean()) for t in range(T)],
                           bn_var_med=float(var.median()), bn_var_min=float(var.min()))
        if low:
            rec['path'].update(down_out=tuple(io['down'][1].shape), up_in_is_down_out=bool(torch.equal(io['down'][1], io['up'][0])),
                               up_out_is_bn_in=bool(torch.equal(io['up'][1], rows[0])),
                               mac=int(io['down'][0].numel() // B * ssa.q_linear.rank + io['up'][0].numel() // B * D))
        else:
            rec['path'].update(mac=int(io['q_linear'][0].numel() // B * D))
    else:
        rec['path'] = dict(bn_in=tuple(io['q_bn'][0].shape), mac=0)
    rec['rows_per_window'] = B // x.shape[0]
    E = io['ssa_x'][0]
    rec['kv'] = dict(k_in=bool(torch.equal(io['k_linear'][0].reshape(E.shape), E)), v_in=bool(torch.equal(io['v_linear'][0].reshape(E.shape), E)),
                     e01=bool(((E == 0) | (E == 1)).all()), shape=tuple(E.shape), k01=bool(((io['k_lif'][1] == 0) | (io['k_lif'][1] == 1)).all()),
                     v01=bool(((io['v_lif'][1] == 0) | (io['v_lif'][1] == 1)).all()), rate_k=float(io['k_lif'][1].mean()), rate_v=float(io['v_lif'][1].mean()))
    oc = ssa._op_counter
    rec['ops'] = dict(qk=oc['qk'] / x.shape[0], kv_binary=oc['kv_binary'], calls=oc['calls'])
    # s4: the projection input cut -> no gradient in the Neocortex
    tgt = ssa.q_bn if direct else (ssa.q_linear.down if low else ssa.q_linear)
    h = tgt.register_forward_pre_hook(lambda _, i: (i[0].detach(),))
    mod.set_random_seed(1)
    functional.reset_net(m)
    l2 = crit(m(x), y)
    m.zero_grad(set_to_none=True)
    l2.backward()
    functional.reset_net(m)
    h.remove()
    rec['cut'] = dict(loss=float(l2), neo=float(sum(0. if p.grad is None else p.grad.abs().sum() for n, p in m.named_parameters() if n.startswith((tb + 'time_block.', tb + 'encoding_neo.')))))
    torch.save(rec, w['out'])


def worker_e(w, data):
    """w['epochs'] epochs of the real training loop (w['few'] batches per epoch if set), then stop: the rows written, every validation, the
    weights and the RNG states."""
    mod = boot(w['task'], w['argv'], w['cls'], data)
    import torch
    got, ev, rows = {}, [], []
    few = w['few']
    patch_loaders(w['task'], mod, got, few)
    A = mod.make_adamw

    def aw(model, *a, **k):
        got['model'] = model
        got['h0'] = digest(model.state_dict())
        return A(model, *a, **k)
    mod.make_adamw = aw
    if w['task'] == 'ett':
        EV = mod.evaluate

        def ew(*a, **k):
            r = EV(*a, **k)
            ev.append([f"{r[t]:.6f}" for t in ('loss', 'mse', 'mae')])
            return r
        mod.evaluate = ew
    WR = mod.EpochLog.write

    def wr(self, **k):
        WR(self, **k)
        if int(k['epoch']) + 1 == w['epochs']:
            with open(self.save_log_path) as f:
                rows.extend(list(csv.reader(f)))
            raise Stop()
    mod.EpochLog.write = wr
    t0 = time.time()
    try:
        start(w['task'], mod)
    except Stop:
        pass
    else:
        raise SystemExit('the loop ended before the epoch asked for')
    torch.save(dict(rows=rows, ev=ev, h0=got['h0'], h1=digest(got['model'].state_dict()), rng=states(), sec=time.time() - t0,
                    peak=torch.cuda.max_memory_allocated() / 2 ** 30), w['out'])


def worker_v(w, data):
    """The stored best-validation weights of one finished run through final_test of this code: the row it writes."""
    mod = boot(w['task'], w['argv'], w['cls'], data)
    import torch
    got = {}

    def aw(model, *a, **k):
        got['model'] = model
        raise Stop()
    DP, PI = mod.data_provider, mod.Config.print_info

    def dp(da, flag):
        r = DP(da, flag)
        got[flag] = r[1]
        return r

    def pi(self):
        got['args'] = self
        PI(self)
    mod.make_adamw, mod.data_provider, mod.Config.print_info = aw, dp, pi
    try:
        mod.main()
    except Stop:
        pass
    m = got['model']
    m.load_state_dict(torch.load(w['ckpt'], map_location=got['args'].device))
    d = w['out'][:-3] + '_final'
    mod.final_test(got['args'], m, got['test'], d, w['H'], 'best')
    with open(os.path.join(d, 'final+result.csv')) as f:
        rows = list(csv.DictReader(f))
    torch.save(dict(rows=rows), w['out'])


def worker_t(w, data):
    """One training epoch (training data only): the variance of the query BatchNorm input and the query firing by step."""
    mod = boot(w['task'], w['argv'], w['cls'], data)
    import torch
    got = {}
    patch_loaders(w['task'], mod, got, None)
    A = mod.make_adamw
    log, n = [], [0]

    def aw(model, *a, **k):
        got['model'] = model
        ssa = (model if w['task'] == 'mit' else model.inner).data_block[0].ssa
        cap = {}

        def f1(_, i, o):
            if model.training:
                b = i[0].detach()
                v = b.transpose(-1, -2).reshape(-1, b.shape[1]).var(0, unbiased=False)
                cap['v'] = (float(v.median()), float(v.min()), float((v < 1e-4).float().mean()))

        def f2(_, i, o):
            if model.training:
                o = (o[0] if isinstance(o, tuple) else o).detach()
                if n[0] in w['steps']:
                    log.append((n[0],) + cap['v'] + (float(o.mean()), float((o.mean((0, 1, 2)) == 0).float().mean())))
                n[0] += 1
        ssa.q_bn.register_forward_hook(f1), ssa.q_lif.register_forward_hook(f2)
        return A(model, *a, **k)
    mod.make_adamw = aw
    WR = mod.EpochLog.write

    def wr(self, **k):
        raise Stop()
    mod.EpochLog.write = wr
    if w['task'] == 'ett':                                             # no validation pass in this report
        mod.evaluate = lambda *a, **k: dict(loss=1., mse=1., mae=1., n=1)
    try:
        start(w['task'], mod)
    except Stop:
        pass
    torch.save(dict(log=log, steps=n[0]), w['out'])


# ------------------------------------------------------------------------------------------------------------------------- in the parent
def stored_dir(path, **want):
    """the run folder of one stored RESULT row"""
    hits = []
    for l in open(path):
        if not l.startswith('RESULT '):
            continue
        d = dict(t.split('=', 1) for t in l.split()[1:] if '=' in t)
        if all(d.get(k) == v for k, v in want.items()):
            hits.append(d)
    if len(hits) != 1:
        raise SystemExit(f'{path} {want}: {len(hits)} rows')
    return hits[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker'); ap.add_argument('--data')
    ap.add_argument('--tmp'); ap.add_argument('--gpus', default='0,1,2,3'); ap.add_argument('--old'); ap.add_argument('--out')
    ap.add_argument('--only', default='s,o,g,v')
    a = ap.parse_args()
    if a.worker:
        w = pickle.load(open(a.worker, 'rb'))
        dict(s=worker_s, e=worker_e, v=worker_v, t=worker_t)[w['what']](w, a.data)
        return
    sys.path.insert(0, os.path.join(HERE, 'scripts'))
    import qa36_jobs as q36
    import torch
    import numpy as np
    parts = a.only.split(',')
    os.makedirs(a.tmp)
    MAIN = q36.MAIN_NSMT
    RX = 'nsmt_flif_v1/forecasting/scripts/run_ett_mixer.sh'
    old = os.path.join(os.path.abspath(a.old), 'nsmt_flif_v1', 'classification') if a.old else None
    if old and (os.path.realpath(old) == os.path.realpath(HERE) or 'qa40' in open(os.path.join(old, 'model.py')).read()):
        raise SystemExit('--old: a checkout before the change')
    work = []

    def add(key, what, task, env, args, cls=HERE, runner=None, **kw):
        with tempfile.TemporaryDirectory(prefix='qa40b.') as tmp:
            line = q36.capture(env + ' SUITE=qa40chk', runner or (q36.RM if task == 'mit' else q36.RD), args, tmp)
        line[line.index('--root_path') + 1] = q36.MITDATA if task == 'mit' else q36.ETTDATA
        f = os.path.join(a.tmp, key.replace(' ', '_'))
        line[line.index('--log_dir') + 1] = os.path.join(f, 'MITBIH' if task == 'mit' else f'{args[0]}/p{args[1]}')
        work.append((key, dict(what=what, task=task, argv=line, out=f + '.pt', cls=cls, H=None if task == 'mit' else int(args[1]), **kw), f))
    HD = 'HWD=10 DROP=0.1'
    models = [('F', 'rd_pop_lif_memd'), ('mem', 'rd_pop_lif_mem')] + [(f'r{r}', f'rd_pop_lif_mem_qr{r}') for r in RANKS]
    if 's' in parts:
        for k, c in models:
            add(f's MIT {k}', 's', 'mit', f'COND={c} TLAST=1', [42, 0])
            for ds in ETT:
                add(f's {ds} {k}', 's', 'ett', f'COND={c} {HD}', [ds, 96, 42, 0])
    OLD_MIT = ['rd_pop_lif_memd', 'rd_pop_lif_mem', 'rd_pop_lif_spk', 'rd_pop_lif_spk_kv', 'rd_pop_lif_memd_nml', 'rd_pop_lif_memd_npos', 'rd_pop_lif_memd_qpos',
               'rd_pop_lif_memd_q1', 'rd_pop_lif_memd_dendq', 'rd_lif_memd', 'spkall_lif']
    OLD_ETT = [(q36.RD, 'rd_pop_lif_memd', 'ETTh1', 96), (q36.RD, 'rd_pop_lif_memd', 'ETTm2', 720), (q36.RD, 'rd_pop_lif_mem', 'ETTh2', 96), (q36.RD, 'rd_pop_lif_spk', 'ETTm1', 96),
               (q36.RD, 'rd_pop_lif_memd_nml', 'ETTh1', 336), (RX, 'spkall_lif', 'ETTh1', 96)]
    if 'o' in parts:
        for v, cls in (('new', HERE), ('old', old)):
            for c in OLD_MIT:
                add(f'o MIT {c} {v}', 'e', 'mit', f'COND={c} TLAST=1', [42, 0], cls=cls, few=5, epochs=2)
            for rn, c, ds, pl in OLD_ETT:
                add(f'o {ds}-{pl} {c} {v}', 'e', 'ett', f'COND={c} {HD}', [ds, pl, 42, 0], cls=cls, runner=rn, few=8, epochs=2)
    GATES = [('MIT', 'rd_pop_lif_memd', 42, 'flif-v1-mitbih-rd', None), ('MIT', 'rd_pop_lif_mem', 42, 'flif-v1-mitbih-rd', None), ('MIT', 'rd_pop_lif_memd', 123, 'flif-v1-mitbih-qa15t', None),
             ('ETTh1', 'rd_pop_lif_memd', 42, 'flif-v1-ett-hdrop0.1h96', 96), ('ETTh2', 'rd_pop_lif_memd', 42, 'flif-v1-ett-hdrop0.1h96', 96),
             ('ETTm1', 'rd_pop_lif_memd', 42, 'flif-v1-ett-hdrop0.1h96', 96), ('ETTm2', 'rd_pop_lif_memd', 42, 'flif-v1-ett-hdrop0.1h96', 96),
             ('ETTh2', 'rd_pop_lif_memd', 7, 'flif-v1-ett-hd01-mid', 192), ('ETTm1', 'rd_pop_lif_memd', 7, 'flif-v1-ett-hd01-mid', 336),
             ('ETTh1', 'rd_pop_lif_memd', 2026, 'flif-v1-ett-hdrop0.1', 720), ('ETTm2', 'rd_pop_lif_memd', 2026, 'flif-v1-ett-hdrop0.1', 720)]
    if 'g' in parts:
        for ds, c, s, suite, pl in GATES:
            add(f'g {ds}-{pl} {c} s{s}', 'e', 'mit' if ds == 'MIT' else 'ett', f'COND={c} ' + ('TLAST=1' if ds == 'MIT' else HD + ' NW=0'), [s, 0] if ds == 'MIT' else [ds, pl, s, 0],
                few=None, epochs=2 if ds in ('MIT', 'ETTh1', 'ETTh2') else 1)
    FINAL = [('ETTh1', 42, 'flif-v1-ett-hdrop0.1h96', 96), ('ETTh2', 7, 'flif-v1-ett-hd01-mid', 192), ('ETTm1', 7, 'flif-v1-ett-hd01-mid', 336), ('ETTm2', 2026, 'flif-v1-ett-hdrop0.1', 720)]
    if 'v' in parts:
        for ds, s, suite, pl in FINAL:
            d = stored_dir(f'{MAIN}/nsmt_flif_v1/forecasting/results/{suite}/raw.txt', cond='rd_pop_lif_memd', seed=str(s), ds=ds, pl=str(pl))
            add(f'v {ds}-{pl} s{s}', 'v', 'ett', f'COND=rd_pop_lif_memd {HD} NW=0', [ds, pl, s, 0], ckpt=os.path.join(d['dir'], 'model_state', 'checkpoint.pth'))
    if 't' in parts:
        st = {0, 1, 2, 5, 10, 20, 50, 100, 133, 200, 400, 537}
        for k, c in models[1:]:
            add(f't MIT {k}', 't', 'mit', f'COND={c} TLAST=1', [42, 0], steps=st)
            for ds in ETT:
                add(f't {ds} {k}', 't', 'ett', f'COND={c} {HD}', [ds, 96, 42, 0], steps=st)
    run, R, todo = {}, {}, sorted(work, key=lambda t: not t[0].startswith('g ETTm'))
    slots = [g for g in a.gpus.split(',')] * 2                          # two workers per GPU
    while todo or run:
        for i, g in enumerate(slots):
            if i in run and run[i][2].poll() is not None:
                key, f, p = run.pop(i)
                if p.returncode != 0:
                    print(open(f + '.txt').read()[-4000:])
                    for _, _, q in run.values():
                        q.terminate()
                    raise SystemExit(f'worker {key}: rc {p.returncode}')
                R[key] = torch.load(f + '.pt')
            if i not in run and todo:
                key, w, f = todo.pop(0)
                pickle.dump(w, open(f + '.pkl', 'wb'))
                run[i] = (key, f, subprocess.Popen([sys.executable, '-I', '-B', os.path.abspath(__file__), '--worker', f + '.pkl', '--data', q36.MITDATA], stdout=open(f + '.txt', 'w'),
                                                   stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=g, OMP_NUM_THREADS='4')))
        time.sleep(.5)
    same = lambda x, y, ks: all(torch.equal(x[k], y[k]) for k in ks)
    rng = lambda x, y: torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]) and np.array_equal(x[2], y[2]) and x[3] == y[3]
    if 's' in parts:
        for ds in ['MIT'] + list(ETT):
            D, N, rw, B = (384, 11, 1, 32) if ds == 'MIT' else (ETT[ds], 24, 7, 56)
            F, M = R[f's {ds} F'], R[f's {ds} mem']
            for k, _ in models[1:]:
                r = R[f's {ds} {k}']
                p, n, c, g = r['path'], r['neo'], r['calls'], r['grad']
                low = k != 'mem'
                q = int(k[1:]) if low else None
                ok(f's1 {ds} {k}: projection input = the soma membrane before the reset, real-valued', n['src_shape'] == (B, N, D) and n['far'] == 0 and n['mem_err'] < 1e-4 and not n['is01'] and n['distinct'] > 1000
                   and n['spike_err'] == 0 and n['above'] == n['soma_rate'] > 0, f"{n['src_shape']}, largest difference {n['mem_err']:.1e}, {n['distinct']} distinct values, {n['above']:.3f} at or above the threshold (= the spikes)")
                if low:
                    ok(f's1 {ds} {k}: two Linear layers without bias, nothing between or after them before the BatchNorm', r['kids'] == [('down', 'Linear'), ('up', 'Linear')] and r['bias'] == [None, None]
                       and r['shapes'] == ((q, D), (D, q)) and p['down_out'] == (B, N, q) and p['up_in_is_down_out'] and p['up_out_is_bn_in'], f"D {D} -> {q} -> {D}; intermediate {p['down_out']}")
                ok(f's1 {ds} {k}: BatchNorm then LIF, 0 / 1 query [T_h, B, N, D]', p['proj_err'] < 1e-4 and p['bn_in'] == (4 * B, D, N) and p['bn_err'] < 1e-3 and p['bn_to_lif'] and p['lif_in'] == p['lif_out'] == (4, B, N, D)
                   and p['out01'] and r['types'] == dict(q_bn='BatchNorm1d', q_lif='LIFNeuron', layout='ND', tau=2.0, th=1.0, reset='spikede', step=1.0), f"product error {p['proj_err']:.1e}, BatchNorm error {p['bn_err']:.1e}, {r['types']}")
                ok(f's2 {ds} {k}: each module once per forward; one projected row for the 4 steps; the LIF runs over them',
                   all(c[t] == 1 for t in (('down', 'up') if low else ()) + ('q_linear', 'q_bn', 'q_lif', 'last_neuron', 'k_linear', 'v_linear')) and p['same_rows'] and p['lif_err'] == 0,
                   f"firing by step {[round(z, 4) for z in p['by_step']]}, mean {p['rate']:.4f}")
                ok(f's3 {ds} {k}: K and V from the hippocampus embedding spikes', all(r['kv'][t] for t in ('k_in', 'v_in', 'e01', 'k01', 'v01')) and r['kv']['shape'] == (4, B, N, D) == F['kv']['shape'] and r['ops']['kv_binary'])
                need = (['down', 'up'] if low else ['q_linear']) + ['q_bn', 'neo', 'k', 'v']
                ok(f's4 {ds} {k}: finite gradients everywhere, nonzero in {", ".join(need)}; the Neocortex only through the projection', g['finite'] and all(g[t] > 0 for t in need) and r['cut']['neo'] == 0. and r['cut']['loss'] == r['loss']
                   and (not low or r['grad_dirs'] == (q, q)), ', '.join(f'{t} {g[t]:.3g}' for t in need))
                sh = [z for z in F['state0'] if z in r['state0']]
                new = [z.split('ssa.')[1] for z in r['state0'] if z not in F['state0']]
                grp = lambda rr: [(tuple(z for z in names if z in F['state0']),) + tuple(rest) for names, *rest in rr['groups']]
                lif = ['q_lif.neuron.tau', 'q_lif.neuron.b']               # the fixed constants of the query LIF (F has no query LIF)
                shm = [z for z in M['state0'] if not z.endswith('ssa.q_linear.weight')]
                ok(f's5 {ds} {k}: every tensor of F and of mem (but its projection) starts at the same value, same RNG states and optimizer groups',
                   len(sh) == len(F['state0']) and same(r['state0'], F['state0'], sh) and same(r['state0'], M['state0'], shm) and rng(r['rng'], F['rng']) and rng(r['rng'], M['rng'])
                   and grp(r) == grp(F) and new == (['q_linear.down.weight', 'q_linear.up.weight'] if low else ['q_linear.weight']) + lif, f'{len(sh)} tensors of F; new {new}')
                if low:
                    i = r['init']
                    ok(f's5 {ds} {k}: down and up start as trunc_normal(0, 0.02)', all(abs(i[t]['std'] - .02) < .02 * 6 / (2 * D * q) ** .5 and abs(i[t]['mean']) < .02 * 5 / (D * q) ** .5 and i[t]['absmax'] < .02 * 6 for t in i),
                       ', '.join(f"{t} std {i[t]['std']:.4f}" for t in i))
                ok(f's6 {ds} {k}: parameters and real-valued multiplications', r['params'] - F['params'] == (2 * D * q if low else D * D) and p['mac'] == N * (2 * D * q if low else D * D) and r['rows_per_window'] == rw,
                   f"{r['params']:,} = {F['params']:,} + {r['params'] - F['params']:,}; {p['mac'] * rw:,} multiplications per window ({rw} row(s) x {N} tokens)")
            note(f"     {ds}: parameters F {F['params']:,}; additions of Q K^T per window at the initial weights " + ', '.join(f"{k} {R[f's {ds} {k}']['ops']['qk']:,.0f}" for k, _ in models))
    if 'o' in parts:
        for key in [k for k in R if k.startswith('o ') and k.endswith(' new')]:
            x, y = R[key], R[key[:-4] + ' old']
            ok(key[:-4] + ': the code before = the code after', x['rows'] == y['rows'] and len(x['rows']) == 3 and x['ev'] == y['ev'] and x['h0'] == y['h0'] and x['h1'] == y['h1'] != x['h0'] and rng(x['rng'], y['rng']),
               f"2 epochs, {len(x['ev'])} validations, weights {x['h1'][:12]}")
    if 'g' in parts:
        for ds, c, s, suite, pl in GATES:
            r = R[f'g {ds}-{pl} {c} s{s}']
            raw = f"{MAIN}/nsmt_flif_v1/{'classification' if ds == 'MIT' else 'forecasting'}/results/{suite}/raw.txt"
            d = stored_dir(raw, cond=c, seed=str(s), **({} if ds == 'MIT' else dict(ds=ds, pl=str(pl))))
            st = list(csv.reader(open(os.path.join(d['dir'], 'log', 'best_log_0.csv'))))
            n = len(r['rows'])
            if ds == 'MIT':                                            # --test_last 1 writes no validation columns
                cols = [st[0].index(t) for t in r['rows'][0]]
                good = [[z[i] for i in cols] for z in st[:n]] == r['rows'] and r['rows'][0] == ['epoch', 'train_loss', 'train_ce', 'train_mse']
                more = ''
            else:
                vi = list(csv.reader(open(os.path.join(d['dir'], 'log', 'val_inner.csv'))))
                good = st[:n] == r['rows'] and [z[3:] for z in vi[1:1 + len(r['ev'])]] == r['ev'] and len(r['ev']) == 4 * (n - 1)
                more = f", {len(r['ev'])} validations"
            ok(f"g {ds}{'' if pl is None else f' H{pl}'} {c} seed {s}: the first {n - 1} epoch(s) = the stored run ({suite}, code {d.get('sha', '?')})", good, f"{len(r['rows'][0])} columns{more}, {r['sec'] / (n - 1):.0f} s per epoch, peak {r['peak']:.2f} GB")
    if 'v' in parts:
        for ds, s, suite, pl in FINAL:
            d = stored_dir(f'{MAIN}/nsmt_flif_v1/forecasting/results/{suite}/raw.txt', cond='rd_pop_lif_memd', seed=str(s), ds=ds, pl=str(pl))
            rows = R[f'v {ds}-{pl} s{s}']['rows']
            cols = [k for k in (rows[0] if rows else {}) if k not in ('weights', 'val_loss_best')]
            bad = [k for k in cols if rows[0][k] != d.get(k)]
            ok(f'v {ds} H{pl} F seed {s}: final_test of this code on the stored best-validation weights = the stored row ({suite}, code {d.get("sha", "?")})',
               len(rows) == 1 and len(cols) >= 18 and {'mse', 'mae', 'n', 'syn_energy_uJ', 'MAC_op_M', 'rho_neo'} <= set(cols) and not bad, f'{len(cols)} fields, different: {bad}')
    if 't' in parts:
        for ds in ['MIT'] + list(ETT):
            for k, _ in models[1:]:
                r = R[f't {ds} {k}']
                note(f't {ds} {k} ({r["steps"]} steps): step: BatchNorm input variance median / min, share of channels below 1e-4, query firing, share of silent channels')
                for l in r['log']:
                    note(f'     {l[0]:4d}: {l[1]:.2e} / {l[2]:.2e}  {l[3]:.3f}  {l[4]:.4f}  {l[5]:.3f}')
    n = sum(l.startswith(('PASS', 'FAIL')) for l in LINES)
    note(f'{n} checks, {len(FAIL)} failed')
    if a.out:
        with open(a.out, 'w') as f:
            f.write('\n'.join(LINES) + '\n')
    sys.exit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
