"""MODI 2026-12-11 (fabk_driver.sh; first-token fill, idea A, idea B, short time constants): fail-closed checks of the code change on the
real code paths (ETT through train_forecast.main(), MIT-BIH through train.train(), each case in its own process with the runner's exact
arguments as recorded by the fake python of forecasting/scripts/check_fabk_cmd.sh, seed 42). make_adamw / get_scheduler are wrapped
(the real make_adamw runs); the run stops when the scheduler is built (no training). The old code = a copy of every top-level .py of
this folder with the changed files replaced by their HEAD versions (git show HEAD:...).
  f0  neuron level (CPU, float64): fill = the Euler recursion started at v_0 = I_0 (hand loop), state at token 0 = I_0, constant input
      stays at I; the default path unchanged by the flag code (output identical with init_first off before and after a fill run);
      init_first refused for LIF / f-LIF / alpha < 1 / truncated memory / method gl / step != 1
  f1  default path, new = old, on every dataset configuration (MIT-BIH; ETTh1 / ETTh2 (one Neocortex layer) / ETTm1 / ETTm2 H720):
      initial state_dict (every tensor), parameter groups (names, lr, weight decay), RNG state after make_adamw, eval output on the
      first test batch, one training step (task loss): every gradient and every parameter after the AdamW step, bitwise
  f2  fill (MIT-BIH, ETTh1, ETTh2): init_first set on exactly the Neocortex neurons (embedding + every Neocortex layer: 3 / 3 / 2) and
      on no hippocampus neuron; one eval forward calls the fill path once per flagged neuron; initial state, groups and RNG = the base
      model's; the query BN input (Neocortex output) of the eval forward differs from the base model's and the training-step gradients
      of time_block differ (the eval output itself is only reported: at initialization it does not depend on the query, first run
      2026-12-11: equal to the base output on all 3 datasets, MIT-BIH logits all 0)
  f3  hq (idea A): no encoding_neo; initial state = the base model's without encoding_neo.* (nothing else added or changed); groups =
      the base groups without those parameters; RNG = base; SSA q_per_step on; the query BN input of step k = the Neocortex output of
      hippocampus step k (bitwise); each step's Neocortex output = time_block run on that step alone (state separation); a loss built
      from the queries alone sends a non-zero gradient to the hippocampus embedding (encoding.*) and to time_block
  f4  kd (idea B): decoder Dropout(0.1) -> Linear(D, D // 8) -> Linear(D // 8, D), no bias; initial state = base + only neo_kd_dec.*;
      groups = the base groups + one last group = exactly the decoder weights, weight decay 1.0, same lr; RNG = base; eval output =
      the base model's (bitwise); kd-only backward: gradients only in encoding_neo / time_block / neo_kd_dec (every decoder weight
      non-zero, time_block non-zero), none (None) elsewhere; the decoder input = the spikes returned by the last Neocortex layer
      (Mem[-1]) in that forward; an eval-mode forward computes no kd loss (MIT-BIH validation runs _training under eval())
  f5  spt: the Neocortex neurons' tau buffers = PTS, every other tensor (hippocampus taus included) = base; groups and RNG = base;
      the query BN input of the eval forward differs from the base model's
  f6  run folders: fill _nifirst, hq _nfh, kd _kd<w>-r0-d0.1-wd1, spt _pt<PTS>; the base folders carry none of them
usage (classification folder, GPUs free): python check_fabk.py --argv <cmd-check scratch>/argv.txt --q <cmd-check scratch>/q.txt
       --data <MIT-BIH csv dir> --tmp <dir>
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
CHANGED = ('neurons.py', 'layers.py', 'model.py', 'config.py', 'load_model.py', 'forecast_wrap.py', 'train.py', 'train_forecast.py',
           'utils.py')
PTS = (1.156518, 1.581977, 2.541494, 4.520812)


def ok(name, cond, msg=''):
    print(('PASS ' if cond else 'FAIL ') + name + (f'  {msg}' if msg else ''), flush=True)
    if not cond:
        FAIL.append(name)


class Stop(Exception):
    pass


# ------------------------------------------------------------------------------------------------------------------- f0
def neuron_checks():
    sys.path.insert(0, HERE)
    import torch
    from neurons import FLIFNeuron, LIFNeuron, PopulationFLIF
    torch.manual_seed(0)
    T, B, D = 9, 3, 5
    taus = (4., 8., 16., 32.)
    n = PopulationFLIF(D, tau=taus, alpha=1.0, method='pred', memory=None, max_length=16, dtype=torch.float64).double()
    x = torch.randn(T, B, D, dtype=torch.float64)
    y0 = n(x).clone()
    n.init_first = True
    st = {}

    def grab(t, u, F, xt, hist, oracle_p):     # the branch state entering step t (u) as the forward sees it
        st.setdefault('u', []).append(u.detach().clone())
        return orig(t, u, F, xt, hist, oracle_p)
    orig = n.integrate
    n.integrate = grab
    n(x)
    n.integrate = orig
    tau = torch.tensor(taus, dtype=torch.float64)
    v = x[0].unsqueeze(-1).expand(B, D, 4).clone()
    hand = [v.clone()]
    for t in range(T - 1):                     # Euler from v_0 = I_0, branches never reset
        v = v + (x[t].unsqueeze(-1) - v) / tau
        hand.append(v.clone())
    err = max(float((a - b).abs().max()) for a, b in zip(st['u'], hand))
    ok('f0 fill = Euler recursion from v_0 = I_0 (branch states at every step)', err < 1e-12, f'max |diff| {err:.2e}')
    ok('f0 fill: branch state entering token 0 = I_0 exactly', torch.equal(st['u'][0], x[0].unsqueeze(-1).expand(B, D, 4)))
    st.clear()
    c = torch.randn(1, B, D, dtype=torch.float64).expand(T, B, D).contiguous()
    n.integrate = grab
    n(c)
    n.integrate = orig
    dev = max(float((u - c[0].unsqueeze(-1)).abs().max()) for u in st['u'])
    ok('f0 fill: constant input current -> every branch stays at it', dev < 1e-12, f'max |diff| {dev:.2e}')
    n.init_first = False
    ok('f0 default path: output with init_first off unchanged after a fill run', torch.equal(n(x), y0))
    ok('f0 fill: no v_0 kept on the module after a forward', getattr(n, '_v0', None) is None)
    bad = []
    for name, m in (('LIF', LIFNeuron(D, tau=4., dtype=torch.float64)), ('f-LIF', FLIFNeuron(D, tau=4., alpha=0.5, dtype=torch.float64)),
                    ('pop alpha 0.7', PopulationFLIF(D, tau=taus, alpha=0.7, method='pred', dtype=torch.float64)),
                    ('pop memory 4', PopulationFLIF(D, tau=taus, alpha=1.0, method='pred', memory=4, dtype=torch.float64)),
                    ('pop gl', PopulationFLIF(D, tau=taus, alpha=1.0, method='gl', dtype=torch.float64)),
                    ('pop step 0.5', PopulationFLIF(D, tau=taus, alpha=1.0, method='pred', step=0.5, dtype=torch.float64))):
        m.init_first = True
        try:
            m(x.to(next(iter(m.buffers())).dtype))
            bad.append(name)
        except NotImplementedError:
            pass
    ok('f0 init_first refused for LIF / f-LIF / alpha 0.7 / memory 4 / gl / step 0.5', not bad, f'accepted: {bad}')


# --------------------------------------------------------------------------------------------------------------- worker
def worker(tree, argv, out, task):
    os.chdir(tree)
    sys.path.insert(0, tree)
    import numpy as np
    import torch
    from spikingjelly.clock_driven import functional
    sys.argv = (['train_forecast.py'] if task == 'ett' else ['train.py']) + argv
    mod = __import__('train_forecast' if task == 'ett' else 'train')
    got = {}
    M = mod.make_adamw

    def mwrap(model, *a, **k):
        got['model'] = model
        got['state0'] = {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()}
        o = M(model, *a, **k)
        got['opt'] = o
        got['rng'] = (torch.get_rng_state().clone(), torch.cuda.get_rng_state().clone(), np.random.get_state()[1].copy(), random.getstate())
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
    pre = 'inner.' if hasattr(m, 'inner') else ''
    dev = next(m.parameters()).device
    name = {id(p): n for n, p in m.named_parameters()}
    groups = [(tuple(name[id(p)] for p in g['params']), g['lr'], g['weight_decay']) for g in got['opt'].param_groups]
    b = next(iter(got['test']))
    x = b[0][:16].float().to(dev)
    y = b[1][:16].to(dev)
    from neurons import LIFNeuron
    neurons = [(n_, type(mm).__name__, bool(getattr(mm, 'init_first', False)), mm.tau.detach().cpu().clone())
               for n_, mm in m.named_modules() if isinstance(mm, LIFNeuron)]
    res = dict(groups=groups, rng=(got['rng'][0], got['rng'][1].cpu(), got['rng'][2], got['rng'][3]), log=got.get('log', ''), pre=pre,
               neurons=neurons, has_neo_emb=hasattr(inner, 'encoding_neo'), state=got['state0'],
               q_per_step=[bool(getattr(blk.ssa, 'q_per_step', False)) for blk in inner.data_block],
               D=int(inner.time_block.Mem[0].w.weight.shape[0]) if hasattr(inner.time_block.Mem[0], 'w') else None)
    # fill: count the fill-path calls in one eval forward
    calls = {'init': 0}
    if any(nn_[2] for nn_ in neurons):
        CI = LIFNeuron._check_init_first

        def cnt(self):
            calls['init'] += 1
            return CI(self)
        LIFNeuron._check_init_first = cnt
    # hq: capture the Neocortex output per hippocampus step and the query BN input
    cap = {}
    if getattr(inner, 'neo_from_hippo', False):
        HF = inner.hippo_fed_neo

        def hwrap(px, org=None):
            r = HF(px, org)
            cap['px'], cap['org'], cap['out'] = px.detach().clone(), (None if org is None else org.detach().clone()), r[1].detach().clone()
            return r
        inner.hippo_fed_neo = hwrap
        hq_h = inner.data_block[0].ssa.q_bn.register_forward_pre_hook(lambda mod_, inp: cap.__setitem__('qin', inp[0].detach().clone()))
    qall = {}                                                          # the query BN input (Neocortex output) of the eval forward
    qa_h = inner.data_block[0].ssa.q_bn.register_forward_pre_hook(lambda mod_, inp: qall.__setitem__('q', inp[0].detach().cpu().clone()))
    m.eval()
    if task == 'ett':
        m.train_mode = 'testing'
    with torch.no_grad():
        functional.reset_net(m)
        ye = m(x)
        functional.reset_net(m)
    qa_h.remove()
    ye = ye[0] if isinstance(ye, tuple) else ye
    res['ye'] = ye.detach().cpu()
    res['qin'] = qall['q']
    res['init_calls'] = calls['init']
    if any(nn_[2] for nn_ in neurons):
        LIFNeuron._check_init_first = CI
    if getattr(inner, 'neo_from_hippo', False):
        hq_h.remove()
        qo = cap['out']                                                # [N, B', T_h, D]
        N_, B_, T_, D_ = qo.shape
        q_in = cap['qin'].reshape(T_, B_, D_, N_).transpose(-1, -2)    # [T_h, B', N, D]
        res['hq_q_match'] = bool(torch.equal(q_in, qo.permute(2, 1, 0, 3)))
        with torch.no_grad():                                          # each step alone (state separation)
            functional.reset_net(m)
            s, p_ = inner.encoding(cap['px'], return_pre=True)
            dmax, scale = 0., float(qo.abs().max())
            for k in range(T_):
                functional.reset_net(inner.time_block)
                o_k = inner.time_block(s[k].permute(1, 0, 2).unsqueeze(2), cap['org'], u0=p_[k].permute(1, 0, 2).unsqueeze(2), readout='memd')
                dmax = max(dmax, float((o_k[:, :, 0] - qo[:, :, k]).abs().max()))
            functional.reset_net(m)
        res['hq_sep'] = (dmax, scale, T_)
        inner.hippo_fed_neo = HF
        # a loss from the queries alone
        m.train()
        if task == 'ett':
            m.train_mode = 'training'
        qq = {}
        h2 = inner.data_block[0].ssa.q_bn.register_forward_hook(lambda mod_, inp, o: qq.__setitem__('q', o))
        functional.reset_net(m)
        m.zero_grad(set_to_none=True)
        m(x)
        h2.remove()
        qq['q'].float().pow(2).mean().backward()
        res['hq_qgrad'] = {n_: (None if p.grad is None else float(p.grad.abs().sum())) for n_, p in m.named_parameters()}
        m.zero_grad(set_to_none=True)
        functional.reset_net(m)
        m.eval()
        if task == 'ett':
            m.train_mode = 'testing'
    # kd: kd-only backward, spike identity, no kd loss under eval
    if float(getattr(inner, 'neo_kd_w', 0.) or 0.) > 0:
        tb = inner.time_block
        last = tb.Mem[len(tb.Mem) - 1]
        FM = last.forward_ms
        sp = {}

        def fwrap(*a, **k):
            r = FM(*a, **k)
            sp['spk'] = r[1]
            return r
        last.forward_ms = fwrap
        dh = inner.neo_kd_dec.register_forward_pre_hook(lambda mod_, inp: sp.__setitem__('dec_in', inp[0]))
        m.train()
        if task == 'ett':
            m.train_mode = 'training'
        functional.reset_net(m)
        m.zero_grad(set_to_none=True)
        m(x)
        kd = m.aux_kd_loss() if task == 'ett' else inner._kd_loss
        kd.backward()
        res['kd_grad'] = {n_: (None if p.grad is None else float(p.grad.abs().sum())) for n_, p in m.named_parameters()}
        ref = sp['spk'][:, :, 0].transpose(0, 1) if task == 'ett' else sp['spk']
        res['kd_spk_match'] = bool(torch.equal(sp['dec_in'], ref))
        res['kd_layers'] = len(tb.Mem)
        m.zero_grad(set_to_none=True)
        functional.reset_net(m)
        m.eval()                                                       # MIT-BIH validation: eval() with train_mode 'training'
        if task == 'ett':                                              # ETT evaluate(): eval() with train_mode 'testing'
            m.train_mode = 'testing'
        with torch.no_grad():
            inner._kd_loss = 'unset'
            m(x)
            functional.reset_net(m)
        res['kd_eval_none'] = (inner._kd_loss is None) if task == 'mit' else (getattr(m, '_kd', None) is None)
        dh.remove()
        last.forward_ms = FM
        res['kd_dec'] = [(n_, tuple(p.shape)) for n_, p in inner.neo_kd_dec.named_parameters()]
        res['kd_drop'] = float(inner.neo_kd_dec[0].p)
        if task == 'ett':
            m.train_mode = 'testing'
    # one training step on the task loss
    snap = {n_: p.detach().clone() for n_, p in m.named_parameters()}
    m.train()
    if task == 'ett':
        m.train_mode = 'training'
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
    res['grads'] = {n_: (None if p.grad is None else p.grad.detach().cpu().clone()) for n_, p in m.named_parameters()}
    opt.step()
    res['after'] = {n_: p.detach().cpu().clone() for n_, p in m.named_parameters()}
    res['moved'] = {n_: (not torch.equal(snap[n_], p.detach())) for n_, p in m.named_parameters()}
    functional.reset_net(m)
    torch.save(res, out)


def run(tree, argv, out, task, gpu):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    return subprocess.Popen([sys.executable, '-B', os.path.abspath(__file__), '--worker', tree, '--out', out, '--task', task,
                             '--wargv', pickle.dumps(argv).hex()], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)


def same_state(a, b, drop=()):
    import torch
    ka = [k for k in a if not any(k.startswith(d) or ('.' + d) in k for d in drop)]
    kb = [k for k in b if not any(k.startswith(d) or ('.' + d) in k for d in drop)]
    return ka == kb and all(torch.equal(a[k], b[k]) for k in ka)


def same_rng(a, b):
    import numpy as np
    import torch
    return torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and np.array_equal(a[2], b[2]) and a[3] == b[3]


def same_grads(a, b):
    import torch
    return list(a) == list(b) and all((a[k] is None and b[k] is None) or (a[k] is not None and b[k] is not None and torch.equal(a[k], b[k]))
                                      for k in a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker'); ap.add_argument('--out'); ap.add_argument('--wargv'); ap.add_argument('--task')
    ap.add_argument('--argv'); ap.add_argument('--q'); ap.add_argument('--data'); ap.add_argument('--tmp')
    ap.add_argument('--gpus', default='0,1,2,3')
    a = ap.parse_args()
    if a.worker:
        worker(a.worker, pickle.loads(bytes.fromhex(a.wargv)), a.out, a.task)
        return
    neuron_checks()
    import torch
    old = os.path.join(os.path.realpath(a.tmp), 'old', 'classification')
    shutil.rmtree(os.path.dirname(old), ignore_errors=True); os.makedirs(old)
    for f in glob.glob(os.path.join(HERE, '*.py')):
        shutil.copy(f, old)
    for f in CHANGED:
        src = subprocess.run(['git', '-C', HERE, 'show', f'HEAD:./{f}'], capture_output=True, check=True).stdout
        open(os.path.join(old, f), 'wb').write(src)
    os.symlink(os.path.realpath(os.path.join(HERE, '..', 'forecasting')), os.path.join(os.path.dirname(old), 'forecasting'))
    nd = sum(open(os.path.join(old, f), 'rb').read() != open(os.path.join(HERE, f), 'rb').read() for f in CHANGED)
    ok(f'old tree: {len(CHANGED)} files from HEAD, all differ from the working copy', nd == len(CHANGED), f'{nd} differ')
    L = {}
    for ln in open(a.argv):
        p = ln.rstrip('\n').split(' ', 2)
        if len(p) == 3:
            L[p[0]] = p[2].split()
    Q = [ln.strip() for ln in open(a.q) if ln.strip()]
    W = os.path.join(os.path.realpath(a.tmp), 'w'); os.makedirs(W, exist_ok=True)

    def prep(key):
        argv = list(L[key])
        script = argv.pop(0)
        task = 'ett' if script == './train_forecast.py' else 'mit'
        if task == 'mit':
            argv[argv.index('--root_path') + 1] = a.data
        argv[argv.index('--log_dir') + 1] = os.path.join(W, 'log', key)
        return argv, task
    # seed-42 lines: (change, dataset) -> queue index (1-based); base line of the same index = 'B<i>'
    idx = {}
    for i, line in enumerate(Q, 1):
        if i <= 2 or line.split()[-1] != '42':
            continue
        c = line.split('COND=')[1].split()[0]
        x = 'fill' if c.endswith('_fill') else 'hq' if c.endswith('_hq') else 'kd' if c.endswith('_kd') else 'spt'
        ds = 'MITBIH' if 'run_mitbih4.sh' in line else line.split()[-3]
        idx[(x, ds)] = i
    DS = ('MITBIH', 'ETTh1', 'ETTh2', 'ETTm1', 'ETTm2')
    jobs = []                                       # (name, tree, key, task)
    for ds in DS:
        i = idx[('fill', ds)]
        jobs += [(f'base {ds}', HERE, f'B{i}'), (f'old {ds}', old, f'B{i}')]
    for x in ('fill', 'hq', 'kd', 'spt'):
        for ds in ('MITBIH', 'ETTh1', 'ETTh2'):
            jobs.append((f'{x} {ds}', HERE, f'Q{idx[(x, ds)]}'))
    gpus = a.gpus.split(',')
    R, procs = {}, []
    for j, (nm, tree, key) in enumerate(jobs):
        argv, task = prep(key)
        out = os.path.join(W, nm.replace(' ', '_') + '.pt')
        procs.append((nm, out, task, run(tree, argv, out, task, gpus[j % len(gpus)])))
        if len(procs) >= 2 * len(gpus) or j == len(jobs) - 1:
            for nm_, out_, task_, p in procs:
                so, se = p.communicate()
                if p.returncode != 0 or not os.path.isfile(out_):
                    print(so[-2000:], se[-3000:])
                    raise SystemExit(f'worker failed: {nm_}')
                R[nm_] = torch.load(out_)
                R[nm_]['task'] = task_
            procs = []
    # f1 default path
    for ds in DS:
        n, o = R[f'base {ds}'], R[f'old {ds}']
        ok(f'f1 {ds}: new = old (state_dict {len(n["state"])} tensors, {len(n["groups"])} groups, RNG, eval output, step gradients, '
           f'parameters after AdamW)',
           same_state(n['state'], o['state']) and n['groups'] == o['groups'] and same_rng(n['rng'], o['rng'])
           and torch.equal(n['ye'], o['ye']) and same_grads(n['grads'], o['grads']) and same_state(n['after'], o['after']),
           f'state {same_state(n["state"], o["state"])}, groups {n["groups"] == o["groups"]}, RNG {same_rng(n["rng"], o["rng"])}, '
           f'eval {torch.equal(n["ye"], o["ye"])}, grads {same_grads(n["grads"], o["grads"])}, after {same_state(n["after"], o["after"])}')
    for ds in ('MITBIH', 'ETTh1', 'ETTh2'):
        B = R[f'base {ds}']
        pre = B['pre']
        neo = lambda nm_: nm_.startswith(pre + 'encoding_neo.') or nm_.startswith(pre + 'time_block.')
        nneo = sum(neo(x[0]) for x in B['neurons'])
        # f2 fill
        F = R[f'fill {ds}']
        flagged = [x[0] for x in F['neurons'] if x[2]]
        ok(f'f2 {ds} fill: init_first on exactly the {nneo} Neocortex neurons, no hippocampus neuron; {F["init_calls"]} fill calls in one '
           f'eval forward', sorted(flagged) == sorted(x[0] for x in F['neurons'] if neo(x[0])) and len(flagged) == nneo
           and nneo == (2 if ds == 'ETTh2' else 3) and F['init_calls'] == nneo, f'{flagged}')
        dq = float((F['qin'] - B['qin']).abs().max())
        dg = [k for k in B['grads'] if k.startswith(pre + 'time_block.') and B['grads'][k] is not None
              and not torch.equal(F['grads'][k], B['grads'][k])]
        ok(f'f2 {ds} fill: initial state / groups / RNG = base; the query BN input (Neocortex output) of the eval forward differs; '
           f'the training-step gradients of time_block differ',
           same_state(F['state'], B['state']) and F['groups'] == B['groups'] and same_rng(F['rng'], B['rng']) and dq > 0 and len(dg) > 0,
           f'max |query input diff| {dq:.3g}, time_block grads differing {len(dg)}; eval output equal to base: {torch.equal(F["ye"], B["ye"])} '
           f'(reported only: the untrained model output does not depend on the query)')
        # f3 hq
        H = R[f'hq {ds}']
        ng = [(tuple(n_ for n_ in g[0] if not n_.startswith(pre + 'encoding_neo.')), g[1], g[2]) for g in B['groups']]
        ok(f'f3 {ds} hq: no encoding_neo; initial state = base without encoding_neo.*; groups = base without them; RNG = base; '
           f'q_per_step on', not H['has_neo_emb'] and same_state(H['state'], B['state'], drop=('encoding_neo.',))
           and not any('encoding_neo.' in k for k in H['state']) and H['groups'] == ng and same_rng(H['rng'], B['rng'])
           and all(H['q_per_step']) and not any(B['q_per_step']))
        dmax, scale, T_ = H['hq_sep']
        ok(f'f3 {ds} hq: query BN input of step k = Neocortex output of step k (bitwise, {T_} steps); each step = time_block on that step '
           f'alone', H['hq_q_match'] and dmax <= 1e-5 * max(scale, 1.), f'max |diff| {dmax:.2e} (scale {scale:.3g})')
        qg = H['hq_qgrad']
        e_ = [k for k in qg if k.startswith(pre + 'encoding.')]
        t_ = [k for k in qg if k.startswith(pre + 'time_block.')]
        ok(f'f3 {ds} hq: a loss from the queries alone reaches the hippocampus embedding ({len(e_)} tensors) and time_block',
           any(qg[k] for k in e_) and any(qg[k] for k in t_),
           f'encoding grad sum {sum(qg[k] or 0 for k in e_):.3g}, time_block {sum(qg[k] or 0 for k in t_):.3g}')
        # f4 kd
        K = R[f'kd {ds}']
        dec = [k for k in K['state'] if k.startswith(pre + 'neo_kd_dec.')]
        Dm = K['state'][pre + 'time_block.Mem.0.w.weight'].shape[0] if pre + 'time_block.Mem.0.w.weight' in K['state'] else None
        shapes = sorted(s for _, s in K['kd_dec'])
        Dd = max(max(s) for s in shapes)
        ok(f'f4 {ds} kd: decoder Dropout {K["kd_drop"]} -> Linear({Dd}, {Dd // 8}) -> Linear({Dd // 8}, {Dd}), no bias; initial state = '
           f'base + only neo_kd_dec.*', K['kd_drop'] == 0.1 and shapes == sorted([(Dd // 8, Dd), (Dd, Dd // 8)]) and len(dec) == 2
           and same_state(K['state'], B['state'], drop=('neo_kd_dec.',)), f'{K["kd_dec"]}, D (Mem.0) {Dm}')
        last = K['groups'][-1]
        ok(f'f4 {ds} kd: groups = base + one last group = the 2 decoder weights, weight decay 1.0, same lr; RNG = base; eval output = '
           f'base (bitwise)', K['groups'][:-1] == B['groups'] and sorted(last[0]) == sorted(k for k in dec) and last[2] == 1.0
           and last[1] == B['groups'][0][1] and same_rng(K['rng'], B['rng']) and torch.equal(K['ye'], B['ye']))
        g = K['kd_grad']
        allowed = lambda k: k.startswith(pre + 'encoding_neo.') or k.startswith(pre + 'time_block.') or k.startswith(pre + 'neo_kd_dec.')
        stray = [k for k, v in g.items() if v is not None and not allowed(k)]
        ok(f'f4 {ds} kd: kd-only backward -> gradients only in encoding_neo / time_block / neo_kd_dec; every decoder weight and time_block '
           f'non-zero; decoder input = spikes of the last Neocortex layer (Mem[-1], {K["kd_layers"]} layers); no kd loss under eval()',
           not stray and all(g[k] for k in dec) and any(g[k] for k in g if k.startswith(pre + 'time_block.')) and K['kd_spk_match']
           and K['kd_eval_none'] and K['kd_layers'] == (1 if ds == 'ETTh2' else 2), f'stray {stray[:4]}')
        # f5 spt
        P = R[f'spt {ds}']
        taus = {x[0]: x[3] for x in P['neurons']}
        btaus = {x[0]: x[3] for x in B['neurons']}
        neo_ok = all(torch.allclose(taus[k].double(), torch.tensor(PTS, dtype=torch.float64), rtol=0, atol=1e-6) for k in taus if neo(k))
        hip_ok = all(torch.equal(taus[k], btaus[k]) for k in taus if not neo(k))
        ok(f'f5 {ds} spt: {sum(neo(k) for k in taus)} Neocortex neurons tau = PTS; hippocampus taus and every other tensor = base; groups '
           f'and RNG = base', neo_ok and hip_ok and same_state(P['state'], B['state'], drop=tuple(k[len(pre):] + '.tau' for k in taus if neo(k)))
           and all(not torch.equal(P['state'][k + '.tau'], B['state'][k + '.tau']) for k in taus if neo(k))
           and P['groups'] == B['groups'] and same_rng(P['rng'], B['rng']) and not torch.equal(P['qin'], B['qin']),
           f'max |query input diff| {float((P["qin"] - B["qin"]).abs().max()):.3g}')
        # f6 folders
        mk = dict(fill='_nifirst', hq='_nfh', kd='_kd', spt='_pt1.156518-1.581977-2.541494-4.520812')
        rel = {x: os.path.relpath(R[f'{x} {ds}']['log'], W) for x in mk}
        relb = os.path.relpath(B['log'], W)
        ok(f'f6 {ds}: run folders carry their marker; the base folder none', all(mk[x] in rel[x] for x in mk)
           and not any(v in relb for v in mk.values()), f'base {relb[-60:]}')
    print(f'FAILED {len(FAIL)}: {FAIL}' if FAIL else 'ALL PASS', flush=True)
    raise SystemExit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
