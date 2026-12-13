"""MODI 2026-12-13 (qa13_driver.sh; user requests 12-12 items 1, 3, 5, 6, 7): fail-closed checks of the code change on the real code
paths (ETT through train_forecast.main(), MIT-BIH through train.train(), each case in its own process with the runner's exact arguments
as recorded by the fake python of forecasting/scripts/check_qa13_cmd.sh, seed 42). make_adamw / get_scheduler are wrapped (the real
make_adamw runs; get_scheduler's arguments are kept and the run stops there, no training). The old code = a copy of every top-level .py
of this folder with the changed files replaced by their versions at the base commit BASE = 3f5d6ffe4 (git show BASE:...; pinned so
the check stays valid after this change is committed -- Codex implementation audit 2026-12-13 P2-6).
Codex implementation audit 2026-12-13 (P2-6) additions: the one training step uses the real training loss (MIT-BIH: class-weighted
cross-entropy with the run's own class weights and alpha; ETT: L1), plus kd_w x the kd loss when the model has the kd decoder; g1 also
covers the stored kd model (rd_pop_lif_memd_kd, MIT-BIH KDW 5 and ETTm1 KDW 1: task + kd loss step, new = old bitwise); g3 adds a
checkpoint round trip for every teps model after the step (eps != 0): config.pt + weights saved, a fresh model built by
order_eval_rand.build (MIT-BIH) / order_eval_ordctl.build (ETT recipe; the evaluation paths), eval output and tau_eps bitwise equal; the kd decoder-input hooks must have fired.
  g0  neuron level (CPU, float64): tau_eps at 0 gives the output of the fixed time constants bitwise (layer and unit); the soma tau_s is
      not changed by it; tau = tau_k + tanh(eps) for a set eps; tau_eps refused with tau_rho / a fixed tau < 2
  g1  default path, new = old (initial state_dict, parameter groups, RNG after make_adamw, eval output on the first test batch, one
      training step: every gradient and every parameter after AdamW, bitwise) on: MIT-BIH base; ETTh1 / ETTh2 / ETTm1 / ETTm2 base;
      MIT-BIH and ETTh1 with PE=1, _nml, _nshuf, _nqu; MIT-BIH spkall_lif PE=1; MIT-BIH PATCH=8 VAL=1; MIT-BIH base VAL=1
  g2  tauh (PT=2,4,8,16): the Neocortex neurons' tau = (2, 4, 8, 16), hippocampus taus and every other tensor = base; groups, RNG = base
  g3  teps (_tepsl PT=2,4,8,16): one tau_eps [4] per Neocortex neuron (3; ETTh2 2), all 0, none elsewhere; state = tauh state + them;
      groups = tauh groups with the tau_eps tensors added to a weight-decay-0 group at the model lr; RNG = tauh; eval output = tauh's
      (bitwise); one training step: every common gradient and every common parameter after AdamW = tauh's (bitwise), every tau_eps
      gradient non-zero and every tau_eps moved
  g4  readouts (MIT-BIH memr / spkd): state, groups, RNG = base; the query BN input of the eval forward: spkd in {0, 1}; memd - memr =
      theta x spkd (|diff| <= 1e-5); memr != memd somewhere (spikes happen)
  g5  ntrep (_ntrep, R = 4): state, groups, RNG = base; the query BN input = q_direct path (no q_per_step), and for every token the
      last of 4 repeats of that token alone (manual loop, tolerance); R = 1 (extra case) equals _nml bitwise (eval output and query)
  g6  kd + controls (_kd_nml / _kd_nshuf / _kd_ntrep; MIT-BIH, ETTh1, ETTh2): state, groups, RNG = the stored kd model's (_kd line);
      the kd spikes handed to the decoder are on the token positions: nml = each token alone, ntrep = last repeat of each token alone,
      nshuf = the spike of the shuffled step j at token perm[b, j] (per-sample random permutations, manual loop); a one-position shift
      of the reference mismatches (the check can fail); kd-only backward: gradients only in encoding_neo / time_block / neo_kd_dec;
      no kd loss under eval()
  g7  asm (PATCH=8 ASM=0.2391304 VAL=1): attention scale = the PATCH=8 model's x 0.2391304; state, groups, RNG = PATCH=8; eval differs
  g8  lpad (PATCH=32 STRIDE=4 LPAD=24 VAL=1): 46 tokens; the last 8 samples of every token = the PATCH=8 token of the same index
      (bitwise, first test batch)
  g9  schedules: EPOCHS=90 WU=6 VAL=1 -> the real get_scheduler (timm cosine, warm-up inside the cosine): max_lr 0.01 as the 30-epoch
      run, max_epochs 90, warm-up 6 (the 30-epoch default None = 6); per-epoch lr rises over epochs 0-6, largest at 6, then non-increasing
      to 89; the 30-epoch schedule also largest at epoch 6. Codex audit 12-13 P2-3: every per-epoch lr equals the closed form
      (e < 6: 1e-5 + e (0.01 - 1e-5) / 6; e >= 6: 0.005 (1 + cos(pi e / E))), so the largest lr is 0.0098907 at epoch 6 of 90
      (0.0090451 at epoch 6 of the stored 30-epoch protocol), not 0.01: the same timm rule, recorded, not changed
  g10 run folders: tepsl _tepslayer, ntrep _ntrep4, memr _nromemr, spkd _nrospkd, lpad _lpad24, asm _asm0.2391304, kd-combos _kd + the
      control's tag, nshuf _nshuf, nml _nomem; base folders carry none of the new markers
usage (classification folder, GPUs free): python check_qa13.py --argv <cmd-check scratch>/argv.txt --q <cmd-check scratch>/q.txt
       --data <MIT-BIH csv dir> --tmp <dir>
"""
import argparse
import glob
import math
import os
import pickle
import random
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FAIL = []
CHANGED = ('neurons.py', 'layers.py', 'model.py', 'config.py', 'load_model.py', 'utils.py', 'forecast_wrap.py')
ASMV = 0.2391304
BASE = '3f5d6ffe4'                                                   # the commit this batch starts from (pinned, Codex audit 12-13 P2-6)


def ok(name, cond, msg=''):
    print(('PASS ' if cond else 'FAIL ') + name + (f'  {msg}' if msg else ''), flush=True)
    if not cond:
        FAIL.append(name)


class Stop(Exception):
    pass


# ------------------------------------------------------------------------------------------------------------------- g0
def neuron_checks():
    sys.path.insert(0, HERE)
    import torch
    from neurons import PopulationFLIF
    torch.manual_seed(0)
    T, B, D = 9, 3, 5
    x = torch.randn(T, B, D, dtype=torch.float64) * 2
    for mode in ('layer', 'unit'):
        n = PopulationFLIF(D, tau=(2., 4., 8., 16.), alpha=1.0, method='pred', memory=None, max_length=16, dtype=torch.float64).double()
        y0, a0 = n(x, analog='pre')
        n.enable_tau_eps(per_unit=(mode == 'unit'))
        y1, a1 = n(x, analog='pre')
        ok(f'g0 tau_eps {mode} at 0: output and reset-before membrane = fixed taus (bitwise)', torch.equal(y0, y1) and torch.equal(a0['analog'], a1['analog']))
        ok(f'g0 tau_eps {mode}: shape {tuple(n.tau_eps.shape)}, soma tau_s fixed {n.soma.current_tau_s()}',
           tuple(n.tau_eps.shape) == ((D, 4) if mode == 'unit' else (4,)) and n.soma.current_tau_s() == 2.0
           and n.soma._parameters.get('tau_s_rho') is None)
        with torch.no_grad():
            n.tau_eps.fill_(0.3)
        want = torch.tensor((2., 4., 8., 16.), dtype=torch.float64) + torch.tanh(torch.tensor(0.3, dtype=torch.float64))
        y2, a2 = n(x, analog='pre')
        ok(f'g0 tau_eps {mode}: tau = tau_k + tanh(eps); eps 0.3 changes the reset-before membrane',
           torch.allclose(n.current_tau().reshape(-1, 4)[0], want, rtol=0, atol=1e-15) and not torch.equal(a2['analog'], a0['analog']),
           f'tau {n.current_tau().reshape(-1, 4)[0].tolist()}')
    bad = []
    n = PopulationFLIF(D, tau=(2., 4., 8., 16.), alpha=1.0, method='pred', dtype=torch.float64)
    n.enable_learnable_tau()
    try:
        n.enable_tau_eps(); bad.append('with tau_rho')
    except ValueError:
        pass
    n = PopulationFLIF(D, tau=(1.5, 4., 8., 16.), alpha=1.0, method='pred', dtype=torch.float64)
    try:
        n.enable_tau_eps(); bad.append('tau 1.5')
    except ValueError:
        pass
    from utils import make_adamw as MA                                 # Codex audit 12-13 P2-5: tau_eps + --tau_lr refused at the optimizer
    for pu in (True, False):
        n = PopulationFLIF(D, tau=(2., 4., 8., 16.), alpha=1.0, method='pred', dtype=torch.float64)
        n.enable_tau_eps(per_unit=pu)
        try:
            MA(n, 0.01, 0.1, True, tau_lr=0.02); bad.append(f'tau_lr with tau_eps (per_unit {pu})')
        except ValueError:
            pass
        g_ = MA(n, 0.01, 0.1, True).param_groups                         # without tau_lr: tau_eps in a weight-decay-0 group
        if not any(any(p_ is n.tau_eps for p_ in gg['params']) and gg['weight_decay'] == 0. for gg in g_):
            bad.append(f'tau_eps not in a weight-decay-0 group (per_unit {pu})')
    ok('g0 tau_eps refused with tau_rho, with a fixed tau < 2 and with --tau_lr (layer and unit); without --tau_lr it is in a '
       'weight-decay-0 group (layer and unit)', not bad, f'accepted: {bad}')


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
    GS = mod.get_scheduler

    def mwrap(model, *a, **k):
        got['model'] = model
        got['state0'] = {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()}
        o = M(model, *a, **k)
        got['opt'] = o
        got['rng'] = (torch.get_rng_state().clone(), torch.cuda.get_rng_state().clone(), np.random.get_state()[1].copy(), random.getstate())
        return o

    def swrap(*a, **k):
        got['sched'] = (a, k)
        raise Stop()
    mod.make_adamw, mod.get_scheduler = mwrap, swrap
    if task == 'mit':                                                  # Codex audit 12-13 P2-6: the run's own class weights (real loss)
        GW = mod.get_class_weights

        def gwrap(*a, **k):
            r = GW(*a, **k)
            got['cw'] = r.detach().clone()
            return r
        mod.get_class_weights = gwrap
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
            got['args'] = args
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
            if isinstance(r[0], tuple):                                # --mitbih_val: (train, validation) loaders from the train=True call
                got['test'] = r[0][1]
            elif not k.get('train', a[0] if a else True):
                got['test'] = r[0]
            return r
        mod.create_loader = clwrap
        cfg = mod.parse_arguments()
        args = mod.Config()
        args.set_args(cfg)
        mod.set_random_seed(args.seed)
        got['log'] = args.save_log_path
        got['args'] = args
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
    neurons = [(n_, type(mm).__name__, mm.tau.detach().cpu().clone()) for n_, mm in m.named_modules() if isinstance(mm, LIFNeuron)]
    res = dict(groups=groups, rng=(got['rng'][0], got['rng'][1].cpu(), got['rng'][2], got['rng'][3]), log=got.get('log', ''), pre=pre,
               neurons=neurons, state=got['state0'], num_patches=int(inner.num_patches),
               scale=[float(blk.ssa.scale) for blk in inner.data_block],
               q_per_step=[bool(getattr(blk.ssa, 'q_per_step', False)) for blk in inner.data_block],
               q_direct=[bool(getattr(blk.ssa, 'q_direct', False)) for blk in inner.data_block])
    # schedule (MIT-BIH cosine): per-epoch lr of the real get_scheduler on a fresh optimizer with the same lr
    if task == 'mit' and 'sched' in got:
        a_, k_ = got['sched']
        p_ = torch.nn.Parameter(torch.zeros(1))
        o_ = torch.optim.AdamW([p_], lr=got['opt'].param_groups[0]['lr'])
        sch = GS(a_[0], o_, **k_)
        lrs = []
        for e in range(int(k_['max_epochs'])):
            sch.step(e)
            lrs.append(o_.param_groups[0]['lr'])
        res['lrs'] = lrs
        res['opt_lr0'] = got['opt'].param_groups[0]['lr']
        res['sched_kw'] = {kk: (vv if isinstance(vv, (int, float, str, type(None))) else str(vv)) for kk, vv in k_.items()}
    qall = {}                                                          # the query BN input and the Neocortex input of the eval forward
    qa_h = inner.data_block[0].ssa.q_bn.register_forward_pre_hook(lambda mod_, inp: qall.__setitem__('q', inp[0].detach().cpu().clone()))
    NF = inner.neo_forward

    def nwrap(neo_in_, org_=None):
        qall['neo_in'] = neo_in_.detach().clone()
        return NF(neo_in_, org_)
    inner.neo_forward = nwrap
    m.eval()
    if task == 'ett':
        m.train_mode = 'testing'
    with torch.no_grad():
        functional.reset_net(m)
        ye = m(x)
        functional.reset_net(m)
    qa_h.remove()
    inner.neo_forward = NF
    ye = ye[0] if isinstance(ye, tuple) else ye
    res['ye'] = ye.detach().cpu()
    res['qin'] = qall['q']
    res['tok'] = qall['neo_in'].cpu() if 'neo_in' in qall else None   # the Neocortex input tokens [N, B', 1, C*P] (none: Spikformer(DE))
    if task == 'mit':                                                  # tokens of a fixed synthetic input (independent of loader order)
        with torch.no_grad():
            xs = torch.sin(torch.linspace(0, 20, 187, device=dev)).repeat(4, 1).unsqueeze(1) * torch.arange(1, 5, device=dev).view(4, 1, 1)
            res['tok_fixed'] = inner._tokens_mc(xs)[1].detach().cpu()
    # first run 2026-12-13: the freshly built models fire no last-layer spike on the test batch (rate 0), so spike-alignment and
    # readout identities were vacuous. The Neocortex input is scaled by the smallest SC in (1, 3, 10, 30, 100, 300) that gives a
    # last-layer spike rate >= 0.02 in this model's own path (eval); the identities hold for any input.
    SC = None
    # condition U (neo_query_u0): no Neocortex neuron runs in neo_forward, so there is no spike rate to raise (SC stays None)
    if qall.get('neo_in') is not None and hasattr(inner, 'time_block') and not getattr(inner, 'neo_query_u0', False):
        tb0 = inner.time_block
        k0 = getattr(tb0, '_keep_spk', False)
        with torch.no_grad():
            for sc_ in (1., 3., 10., 30., 100., 300.):
                functional.reset_net(m)
                tb0._keep_spk = True
                inner.neo_forward(qall['neo_in'] * sc_, None)
                r_ = float(tb0._last_spk.float().mean())
                tb0._keep_spk = k0
                tb0._last_spk = None
                if r_ >= 0.02:
                    SC = sc_
                    break
            functional.reset_net(m)
        res['SC'], res['SC_rate'] = SC, (r_ if SC is not None else None)
        if SC is not None:                                             # query BN input of the full eval forward on the scaled input
            qh = {}
            hh = inner.data_block[0].ssa.q_bn.register_forward_pre_hook(lambda mod_, inp: qh.__setitem__('q', inp[0].detach().cpu().clone()))
            inner.neo_forward = lambda ni, org=None: NF(ni * SC, org)
            with torch.no_grad():
                functional.reset_net(m)
                m(x)
                functional.reset_net(m)
            inner.neo_forward = NF
            hh.remove()
            res['qin_hot'] = qh['q']
    # Neocortex-level checks (eval mode, running BN statistics) on that input
    with torch.no_grad():
        neo_in = qall.get('neo_in') if SC is None else qall['neo_in'] * SC
        N, Bn = (neo_in.shape[0], neo_in.shape[1]) if neo_in is not None else (0, 0)
        tb = getattr(inner, "time_block", None)
        keep0 = getattr(tb, '_keep_spk', False)

        def alone(tok, R=1):                                           # one token (or its R repeats) alone: (query source, last spikes)
            functional.reset_net(m)
            e_, u_ = inner.encoding_neo(tok.expand(R, *tok.shape[1:]).contiguous(), return_pre=True)
            tb._keep_spk = True
            q_ = tb(e_, None, u0=u_, readout='memd')
            s_ = tb._last_spk
            tb._keep_spk = keep0
            return q_[-1], s_[-1]
        trep = int(getattr(inner, 'neo_trep', 0) or 0)
        newtree = os.path.realpath(tree) == os.path.realpath(HERE)    # the old code has no kd-spike alignment: checked on the new code only
        if neo_in is not None and newtree and (trep or getattr(inner, 'neo_memoryless', False) or getattr(inner, 'neo_shuffle', None) is not None):
            tb._keep_spk = True
            ctl = {}
            if getattr(inner, 'neo_shuffle', None) is not None:      # per-sample random permutations (eval rows are all the same)
                g_ = torch.Generator(device='cpu'); g_.manual_seed(5)
                perm = torch.argsort(torch.rand(Bn, N, generator=g_), dim=1).to(dev)
                P0 = inner.neo_shuffle.perms
                inner.neo_shuffle.perms = lambda B_, d_, t_: perm
            functional.reset_net(m)
            _, qo = inner.neo_forward(neo_in, None)
            al = tb._last_spk
            tb._keep_spk = keep0
            if getattr(inner, 'neo_shuffle', None) is not None:
                inner.neo_shuffle.perms = P0
                functional.reset_net(m)
                e_, u_ = inner.encoding_neo(torch.stack([neo_in[perm[b_], b_] for b_ in range(Bn)], 1), return_pre=True)
                tb._keep_spk = True
                qs = tb(e_, None, u0=u_, readout='memd')
                ss = tb._last_spk
                tb._keep_spk = keep0
                ref_s, ref_q = torch.empty_like(al), torch.empty_like(qo)
                for b_ in range(Bn):
                    for j in range(N):
                        ref_s[perm[b_, j], b_] = ss[j, b_]
                        ref_q[perm[b_, j], b_] = qs[j, b_]
            else:
                R = trep if trep else 1
                qs, ss = zip(*[alone(neo_in[n_:n_ + 1], R) for n_ in range(N)])
                ref_q, ref_s = torch.stack(qs), torch.stack(ss)
            sc = float(ref_q.abs().max())
            ctl['q_err'] = float((qo - ref_q).abs().max()) / max(sc, 1.)
            ctl['s_mis'] = float((al != ref_s).double().mean())
            ctl['s_mis_shift'] = float((al != torch.roll(ref_s, 1, dims=0)).double().mean())
            ctl['s_rate'] = float(ref_s.double().mean())
            ctl['shape'] = tuple(al.shape)
            res['ctl'] = ctl
            functional.reset_net(m)
    # kd: kd-only backward, no kd loss under eval
    if float(getattr(inner, 'neo_kd_w', 0.) or 0.) > 0:
        # sixth run 2026-12-13: in a training forward BatchNorm uses the batch statistics, so the input scale SC is normalised away and
        # the memoryless kd model's last layer fired no spike (decoder gradient 0: the route check failed for a non-code reason).
        # (a) the unscaled training forward of the freshly built model gives the decoder input rate (reported, not judged);
        # (b) the route check runs the training forward with every BatchNorm on its running statistics, so SC reaches the spikes.
        sd0 = {k_: v_.detach().clone() for k_, v_ in m.state_dict().items()}
        dec_in = {}
        hk = inner.neo_kd_dec.register_forward_pre_hook(lambda mod_, inp: dec_in.__setitem__('r', float(inp[0].float().mean())))
        m.train()
        if task == 'ett':
            m.train_mode = 'training'
        functional.reset_net(m)
        with torch.no_grad():
            m(x)
            if task == 'ett':                                          # ETT: the decoder runs in aux_kd_loss (forecast_wrap.py)
                m.aux_kd_loss()
        res['kd_dec_in_rate_raw'] = dec_in.pop('r', None)
        if res['kd_dec_in_rate_raw'] is None:                          # Codex audit 12-13 P1-1: the decoder hook must have fired
            raise RuntimeError('kd decoder hook not called in the unscaled training forward')
        functional.reset_net(m)
        m.load_state_dict(sd0)                                         # BatchNorm running statistics back
        m.zero_grad(set_to_none=True)
        bns = [mod_ for mod_ in m.modules() if isinstance(mod_, torch.nn.modules.batchnorm._BatchNorm)]
        for b_ in bns:
            b_.eval()
        if SC is not None:
            inner.neo_forward = lambda ni, org=None: NF(ni * SC, org)
        m(x)
        inner.neo_forward = NF
        for b_ in bns:
            b_.train()
        kd = m.aux_kd_loss() if task == 'ett' else inner._kd_loss
        kd.backward()
        hk.remove()
        res['kd_grad'] = {n_: (None if p.grad is None else float(p.grad.abs().sum())) for n_, p in m.named_parameters()}
        res['kd_val'] = float(kd)
        res['kd_dec_in_rate'] = dec_in.pop('r', None)
        if res['kd_dec_in_rate'] is None:
            raise RuntimeError('kd decoder hook not called in the route-check forward')
        m.zero_grad(set_to_none=True)
        functional.reset_net(m)
        m.eval()
        if task == 'ett':
            m.train_mode = 'testing'
        with torch.no_grad():
            inner._kd_loss = 'unset'
            m(x)
            functional.reset_net(m)
        res['kd_eval_none'] = (inner._kd_loss is None) if task == 'mit' else (getattr(m, '_kd', None) is None)
    # one training step on the real training loss (Codex audit 12-13 P2-6): ETT L1 (train_forecast.train_epoch); MIT-BIH the class-
    # weighted cross-entropy with the run's own weights, ce (1 - alpha) + mse alpha for a tuple output (train.train_one_epoch);
    # + kd_w x the kd loss of this forward when the model has the kd decoder
    snap = {n_: p.detach().clone() for n_, p in m.named_parameters()}
    m.train()
    kdw_ = float(getattr(inner, 'neo_kd_w', 0.) or 0.)
    if task == 'ett':
        m.train_mode = 'training'
        functional.reset_net(m)
        yo = m(x)
        H = yo.shape[1]
        loss = torch.nn.L1Loss()(yo, y.float()[:, -H:, :])
        if kdw_ > 0:
            loss = loss + kdw_ * m.aux_kd_loss()
    else:
        functional.reset_net(m)
        m.train_mode = 'training'
        yo = m(x)
        lab = y.long().squeeze(-1)
        ce_ = torch.nn.CrossEntropyLoss(weight=got['cw'].to(dev))
        if isinstance(yo, tuple):
            out_, _, _, org_, rec_ = yo
            ce = ce_(out_, lab)
            mse_ = ((org_ - rec_) ** 2).mean()
        else:
            ce = ce_(yo, lab)
            mse_ = torch.tensor([0.]).to(dev)
        r_ = float(got['args'].alpha)
        loss = ce * (1 - r_) + mse_ * r_ if hasattr(m, 'time_block') else ce
        if kdw_ > 0:
            kd_ = inner._kd_loss
            inner._kd_loss = None
            if kd_ is None or r_ != 0:
                raise RuntimeError('kd: no kd loss in the training forward (or alpha != 0)')
            loss = loss + kdw_ * kd_
    res['loss_kind'] = ('L1' if task == 'ett' else f'weighted CE (alpha {float(got["args"].alpha)})') + (f' + {kdw_} kd' if kdw_ > 0 else '')
    opt = got['opt']
    opt.zero_grad(set_to_none=True)
    loss.backward()
    res['grads'] = {n_: (None if p.grad is None else p.grad.detach().cpu().clone()) for n_, p in m.named_parameters()}
    opt.step()
    res['after'] = {n_: p.detach().cpu().clone() for n_, p in m.named_parameters()}
    res['moved'] = {n_: (not torch.equal(snap[n_], p.detach())) for n_, p in m.named_parameters()}
    functional.reset_net(m)
    # checkpoint round trip (Codex audit 12-13 P2-6): every model with tau_eps, after the step (eps != 0): config.pt (Config.save_arg)
    # + weights under the run's own model_state folder, a fresh model through order_eval_rand.build (the evaluation path); eval output
    # on the same batch and every tau_eps tensor bitwise equal
    if any(n_.endswith('tau_eps') for n_, _ in m.named_parameters()):
        import order_eval_rand as OR_
        a_ = got['args']
        os.makedirs(a_.save_model_state_path, exist_ok=True)
        a_.save_arg()
        torch.save(m.state_dict(), os.path.join(a_.save_model_state_path, 'checkpoint.pth' if task == 'ett' else 'best+model.pt'))
        m.eval()
        if task == 'ett':
            m.train_mode = 'testing'
        with torch.no_grad():
            functional.reset_net(m)
            y1 = m(x)
            functional.reset_net(m)
        if task == 'ett':                                              # the recipe builder used by cvp_eval / fillpos_eval
            import order_eval_ordctl as OC_
            m2, body2, _ = OC_.build(a_.save_result_path)
        else:
            m2, body2, _ = OR_.build('mb', a_.save_result_path)
        with torch.no_grad():
            functional.reset_net(m2)
            y2 = m2(x)
            functional.reset_net(m2)
        y1 = y1[0] if isinstance(y1, tuple) else y1
        y2 = y2[0] if isinstance(y2, tuple) else y2
        e1 = {n_: p.detach().cpu() for n_, p in m.named_parameters() if n_.endswith('tau_eps')}
        e2 = {n_: p.detach().cpu() for n_, p in m2.named_parameters() if n_.endswith('tau_eps')}
        res['roundtrip'] = dict(out_equal=bool(torch.equal(y1.cpu(), y2.cpu())), eps_equal=(list(e1) == list(e2) and all(torch.equal(e1[k], e2[k]) for k in e1)),
                                eps_nonzero=all(bool(v.abs().sum() > 0) for v in e1.values()), n_eps=len(e1))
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


def same_grads(a, b, keys=None):
    import torch
    ks = list(a) if keys is None else keys
    if keys is None and list(a) != list(b):
        return False
    return all((a[k] is None and b[k] is None) or (a[k] is not None and b[k] is not None and torch.equal(a[k], b[k])) for k in ks)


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
        src = subprocess.run(['git', '-C', HERE, 'show', f'{BASE}:./{f}'], capture_output=True, check=True).stdout
        open(os.path.join(old, f), 'wb').write(src)
    os.symlink(os.path.realpath(os.path.join(HERE, '..', 'forecasting')), os.path.join(os.path.dirname(old), 'forecasting'))
    nd = sum(open(os.path.join(old, f), 'rb').read() != open(os.path.join(HERE, f), 'rb').read() for f in CHANGED)
    ok(f'old tree: {len(CHANGED)} files from the base commit {BASE}, all differ from the working copy', nd == len(CHANGED), f'{nd} differ')
    L = {}
    for ln in open(a.argv):
        p = ln.rstrip('\n').split(' ', 2)
        if len(p) == 3:
            L[p[0]] = p[2].split()
    Q = [ln.strip() for ln in open(a.q) if ln.strip()]
    W = os.path.join(os.path.realpath(a.tmp), 'w'); os.makedirs(W, exist_ok=True)

    def prep(job, key, add=()):
        argv = list(L[key])
        script = argv.pop(0)
        task = 'ett' if script == './train_forecast.py' else 'mit'
        if task == 'mit':
            argv[argv.index('--root_path') + 1] = a.data
        argv[argv.index('--log_dir') + 1] = os.path.join(W, 'log', job.replace(' ', '_'))     # own folder per job
        tg = argv.index('--tag')
        if add:
            argv[tg + 1] = argv[tg + 1] + '_x'
        return argv + list(add), task
    # seed-42 lines -> queue index; key: (condition label, dataset)
    idx = {}
    for i, line in enumerate(Q, 1):
        if i <= 2 or line.split()[-1] != '42':
            continue
        c = line.split('COND=')[1].split()[0]
        ds = 'MITBIH' if 'run_mitbih4.sh' in line else line.split()[-3]
        env = ' '.join(t for t in line.split() if '=' in t and not t.startswith(('COND=', 'SUITE=', 'HWD=', 'DROP=')))
        idx[(c + ('|' + env if env else ''), ds)] = i
    q = lambda c, ds: idx[(c, ds)]
    DS = ('MITBIH', 'ETTh1', 'ETTh2', 'ETTm1', 'ETTm2')
    P = 'rd_pop_lif_memd'
    HT = 'PT=2,4,8,16'
    jobs = []                                       # (name, tree, key, extra argv)
    i_kd = {ds: q(f'{P}_kd_nml|KDW={dict(MITBIH="5", ETTh1="2", ETTh2="1", ETTm1="1", ETTm2="0.9")[ds]}', ds) for ds in DS}
    for ds in DS:                                   # base = the base line of a kd_nml queue line (COND=rd_pop_lif_memd, no env)
        jobs += [(f'base {ds}', HERE, f'B{i_kd[ds]}', ()), (f'old {ds}', old, f'B{i_kd[ds]}', ())]
    # existing conditions, new vs old (PE=1 / nml / nshuf / nqu / spkall_lif PE=1 / PATCH=8 VAL=1 / VAL=1)
    ex = [('pe1', 'MITBIH', q(f'{P}|PE=1', 'MITBIH')), ('pe1', 'ETTh1', q(f'{P}|PE=1', 'ETTh1')),
          ('nqu_pe1', 'MITBIH', q(f'{P}_nqu|PE=1', 'MITBIH')), ('nml_pe1', 'ETTh1', q(f'{P}_nml|PE=1', 'ETTh1')),
          ('sf_pe1', 'MITBIH', q('spkall_lif|PE=1', 'MITBIH')), ('nshuf', 'ETTh2', q(f'{P}_nshuf', 'ETTh2')),
          ('p8v1', 'MITBIH', q(f'{P}|PATCH=8 VAL=1', 'MITBIH')), ('v1', 'MITBIH', q(f'{P}|VAL=1', 'MITBIH')),
          ('nml_v1', 'MITBIH', q(f'{P}_nml|VAL=1', 'MITBIH'))]
    for nm, ds, i in ex:
        jobs += [(f'new {nm} {ds}', HERE, f'Q{i}', ()), (f'oldx {nm} {ds}', old, f'Q{i}', ())]
    # the stored kd model (Codex audit 12-13 P2-6): c1 lines N16 (MIT-BIH, KDW 5) and N8 (ETTm1, KDW 1), new vs old, task + kd step
    exk = [('kd', 'MITBIH', 'N16'), ('kd', 'ETTm1', 'N8')]
    for nm, ds, k in exk:
        if '--neo_kd_w' not in L[k] or ('--data_path' not in L[k] if ds == 'MITBIH' else ds not in ' '.join(L[k])):
            raise SystemExit(f'{k}: not the stored kd line of {ds}: {L[k][:12]}')
        jobs += [(f'new {nm} {ds}', HERE, k, ()), (f'oldx {nm} {ds}', old, k, ())]
    # changes
    for ds in DS:
        jobs += [(f'tauh {ds}', HERE, f'Q{q(P + "|" + HT, ds)}', ()), (f'teps {ds}', HERE, f'Q{q(P + "_tepsl|" + HT, ds)}', ())]
    for ds in ('MITBIH', 'ETTh1', 'ETTh2'):
        k = dict(MITBIH='5', ETTh1='2', ETTh2='1')[ds]
        jobs += [(f'ntrep {ds}', HERE, f'Q{q(P + "_ntrep", ds)}', ()),
                 (f'ntrep1 {ds}', HERE, f'B{q(P + "_ntrep", ds)}', ('--neo_trep', '1')),
                 (f'nml {ds}', HERE, f'B{q(P + "_ntrep", ds)}', ('--neo_memoryless',)),
                 (f'kd {ds}', HERE, f'B{q(P + "_ntrep", ds)}', ('--neo_kd_w', k))]
        for c in ('kd_nml', 'kd_nshuf', 'kd_ntrep'):
            jobs.append((f'{c} {ds}', HERE, f'Q{q(f"{P}_{c}|KDW={k}", ds)}', ()))
    jobs += [('memr MITBIH', HERE, f'Q{q("rd_pop_lif_memr", "MITBIH")}', ()), ('spkd MITBIH', HERE, f'Q{q("rd_pop_lif_spkd", "MITBIH")}', ()),
             ('p8 MITBIH', HERE, f'Q{q(P + "|PATCH=8 VAL=1", "MITBIH")}', ()),
             ('asm MITBIH', HERE, f'Q{q(P + f"|PATCH=8 ASM={ASMV} VAL=1", "MITBIH")}', ()),
             ('lpad MITBIH', HERE, f'Q{q(P + "|PATCH=32 STRIDE=4 LPAD=24 VAL=1", "MITBIH")}', ()),
             ('e90 MITBIH', HERE, f'Q{q(P + "|PATCH=8 EPOCHS=90 WU=6 VAL=1", "MITBIH")}', ())]
    gpus = a.gpus.split(',')
    R, procs = {}, []
    for j, (nm, tree, key, add) in enumerate(jobs):
        argv, task = prep(nm, key, add)
        out = os.path.join(W, nm.replace(' ', '_') + '.pt')
        procs.append((nm, out, task, run(tree, argv, out, task, gpus[j % len(gpus)])))
        if len(procs) >= 3 * len(gpus) or j == len(jobs) - 1:
            for nm_, out_, task_, p in procs:
                so, se = p.communicate()
                if p.returncode != 0 or not os.path.isfile(out_):
                    print(so[-2000:], se[-3000:])
                    raise SystemExit(f'worker failed: {nm_}')
                R[nm_] = torch.load(out_)
                R[nm_]['task'] = task_
            procs = []

    def same_all(n, o):
        return (same_state(n['state'], o['state']) and n['groups'] == o['groups'] and same_rng(n['rng'], o['rng'])
                and torch.equal(n['ye'], o['ye']) and same_grads(n['grads'], o['grads']) and same_state(n['after'], o['after']))
    # g1 default path
    for ds in DS:
        n, o = R[f'base {ds}'], R[f'old {ds}']
        ok(f'g1 {ds} base: new = old (state_dict {len(n["state"])} tensors, {len(n["groups"])} groups, RNG, eval output, step gradients, '
           f'parameters after AdamW)', same_all(n, o))
    for nm, ds, i in ex + exk:
        n, o = R[f'new {nm} {ds}'], R[f'oldx {nm} {ds}']
        ok(f'g1 {ds} {nm}: new = old (all of the above; step loss {n.get("loss_kind")})', same_all(n, o) and n.get('loss_kind') == o.get('loss_kind'))
    for ds in DS:
        B = R[f'base {ds}']
        pre = B['pre']
        neo = lambda nm_: nm_.startswith(pre + 'encoding_neo.') or nm_.startswith(pre + 'time_block.')
        # g2 tauh
        H = R[f'tauh {ds}']
        taus = {x[0]: x[2] for x in H['neurons']}
        btaus = {x[0]: x[2] for x in B['neurons']}
        nneo = sum(neo(k) for k in taus)
        ok(f'g2 {ds} tauh: {nneo} Neocortex neurons tau = (2, 4, 8, 16); hippocampus taus and every other tensor = base; groups, RNG = base',
           nneo == (2 if ds == 'ETTh2' else 3)
           and all(torch.equal(taus[k].double(), torch.tensor((2., 4., 8., 16.), dtype=torch.float64)) for k in taus if neo(k))
           and all(torch.equal(taus[k], btaus[k]) for k in taus if not neo(k))
           and same_state(H['state'], B['state'], drop=tuple(k[len(pre):] + '.tau' for k in taus if neo(k)))
           and H['groups'] == B['groups'] and same_rng(H['rng'], B['rng']))
        # g3 teps
        E = R[f'teps {ds}']
        ek = [k for k in E['state'] if k.endswith('tau_eps')]
        ok(f'g3 {ds} teps: {len(ek)} tau_eps tensors, each [4] and 0, all on Neocortex neurons; state = tauh + them',
           len(ek) == nneo and all(tuple(E['state'][k].shape) == (4,) and not bool(E['state'][k].any()) and neo(k) for k in ek)
           and same_state(E['state'], H['state'], drop=('tau_eps',)) and len(E['state']) == len(H['state']) + len(ek), f'{ek}')
        eg = [g for g in E['groups'] if any(n_.endswith('tau_eps') for n_ in g[0])]
        strip = [(tuple(n_ for n_ in g[0] if not n_.endswith('tau_eps')), g[1], g[2]) for g in E['groups']]
        ok(f'g3 {ds} teps: tau_eps in weight-decay-0 groups at the model lr; the other groups = tauh; RNG = tauh; eval output = tauh (bitwise)',
           all(g[2] == 0.0 and g[1] == H['groups'][0][1] for g in eg) and sum(sum(n_.endswith('tau_eps') for n_ in g[0]) for g in eg) == len(ek)
           and [g for g in strip if g[0]] == H['groups'] and same_rng(E['rng'], H['rng']) and torch.equal(E['ye'], H['ye']))
        common = [k for k in H['grads']]
        ok(f'g3 {ds} teps: one training step -> common gradients and parameters after AdamW = tauh (bitwise); every tau_eps gradient '
           f'non-zero and every tau_eps moved', same_grads(E['grads'], H['grads'], common)
           and all(torch.equal(E['after'][k], H['after'][k]) for k in common)
           and all(E['grads'][k] is not None and bool(E['grads'][k].abs().sum() > 0) and E['moved'][k] for k in E['grads'] if k.endswith('tau_eps')))
        rt = E.get('roundtrip', {})
        ok(f'g3 {ds} teps: checkpoint round trip after the step (config.pt + weights -> order_eval_rand.build): eval output and the '
           f'{rt.get("n_eps")} tau_eps tensors bitwise equal, eps != 0', bool(rt) and rt['out_equal'] and rt['eps_equal'] and rt['eps_nonzero']
           and rt['n_eps'] == len(ek), f'{rt}')
    # g4 readouts
    B = R['base MITBIH']
    for r_ in ('memr', 'spkd'):
        X = R[f'{r_} MITBIH']
        ok(f'g4 MITBIH {r_}: state, groups, RNG = base; q_direct on', same_state(X['state'], B['state']) and X['groups'] == B['groups']
           and same_rng(X['rng'], B['rng']) and all(X['q_direct']))
    sc3 = (B.get('SC'), R['memr MITBIH'].get('SC'), R['spkd MITBIH'].get('SC'))
    okh = sc3[0] is not None and len(set(sc3)) == 1 and all('qin_hot' in X for X in (B, R['memr MITBIH'], R['spkd MITBIH']))
    s, mr, md = (R['spkd MITBIH']['qin_hot'], R['memr MITBIH']['qin_hot'], B['qin_hot']) if okh else (None, None, None)
    ok('g4 MITBIH readouts (Neocortex input scaled until the last layer fires, same scale in the 3 models): spkd in {0, 1}; '
       'memd - memr = 1 x spkd (theta 1); memr != memd somewhere; at the unscaled input memd = memr = qin where nothing fires',
       okh and bool(((s == 0) | (s == 1)).all()) and float((md - mr - s).abs().max()) <= 1e-5 and bool((md != mr).any())
       and float(s.mean()) >= 0.02,
       (f'scale {sc3}, max |memd - memr - spk| {float((md - mr - s).abs().max()):.2e}, spike rate {float(s.mean()):.4f}' if okh else f'scale {sc3}'))
    # g5 ntrep, g6 kd + controls
    for ds in ('MITBIH', 'ETTh1', 'ETTh2'):
        B = R[f'base {ds}']
        T4, T1, NM = R[f'ntrep {ds}'], R[f'ntrep1 {ds}'], R[f'nml {ds}']
        ok(f'g5 {ds} ntrep: state, groups, RNG = base; q_direct, no q_per_step', same_state(T4['state'], B['state']) and T4['groups'] == B['groups']
           and same_rng(T4['rng'], B['rng']) and all(T4['q_direct']) and not any(T4['q_per_step']))
        c = T4['ctl']
        ok(f'g5 {ds} ntrep: query = last of 4 repeats of each token alone; kd spikes likewise (shift mismatches; spikes present)',
           c['q_err'] <= 1e-4 and c['s_mis'] <= 1e-3 and c['s_mis_shift'] > 10 * max(c['s_mis'], 1e-4) and c['s_rate'] >= 0.01,
           f'input scale {T4.get("SC")}, q rel err {c["q_err"]:.2e}, spike mismatch {c["s_mis"]:.2e} (shifted ref {c["s_mis_shift"]:.3f}), '
           f'rate {c["s_rate"]:.3f}')
        ok(f'g5 {ds} ntrep R = 1 = nml (eval output and query, bitwise)', torch.equal(T1['ye'], NM['ye']) and torch.equal(T1['qin'], NM['qin']))
        K = R[f'kd {ds}']
        for cc in ('kd_nml', 'kd_nshuf', 'kd_ntrep'):
            X = R[f'{cc} {ds}']
            c = X['ctl']
            ok(f'g6 {ds} {cc}: state, groups, RNG = kd model', same_state(X['state'], K['state']) and X['groups'] == K['groups']
               and same_rng(X['rng'], K['rng']))
            ok(f'g6 {ds} {cc}: kd spikes {c["shape"]} on the token positions (manual), query likewise; shifted reference mismatches; '
               f'spikes present', c['q_err'] <= 1e-4 and c['s_mis'] <= 1e-3 and c['s_mis_shift'] > 10 * max(c['s_mis'], 1e-4)
               and c['s_rate'] >= 0.01,
               f'input scale {X.get("SC")}, q rel err {c["q_err"]:.2e}, spike mismatch {c["s_mis"]:.2e} (shifted {c["s_mis_shift"]:.3f}), '
               f'rate {c["s_rate"]:.3f}')
            pre = X['pre']
            g = X['kd_grad']
            allowed = lambda k: k.startswith(pre + 'encoding_neo.') or k.startswith(pre + 'time_block.') or k.startswith(pre + 'neo_kd_dec.')
            stray = [k for k, v in g.items() if v is not None and not allowed(k)]
            ok(f'g6 {ds} {cc}: kd-only backward reaches only encoding_neo / time_block / neo_kd_dec (decoder and time_block non-zero); '
               f'no kd loss under eval()', not stray and any(g[k] for k in g if k.startswith(pre + 'neo_kd_dec.'))
               and any(g[k] for k in g if k.startswith(pre + 'time_block.')) and X['kd_eval_none'],
               f'stray {stray[:4]}, kd {X["kd_val"]:.4g}, decoder input rate {X["kd_dec_in_rate"]:.4f} (unscaled training forward at init: '
               f'{X["kd_dec_in_rate_raw"]:.4f}; kd model {K["kd_dec_in_rate_raw"]:.4f})')
    # g7 asm, g8 lpad, g9 schedules
    P8, AS, LP, E9 = R['p8 MITBIH'], R['asm MITBIH'], R['lpad MITBIH'], R['e90 MITBIH']
    ok('g7 asm: scale = PATCH=8 scale x 0.2391304; state, groups, RNG = PATCH=8; training-step gradients differ (at initialisation '
       'the eval output does not depend on the query)',
       all(abs(s1 - s0 * ASMV) <= 1e-12 for s0, s1 in zip(P8['scale'], AS['scale'])) and same_state(AS['state'], P8['state'])
       and AS['groups'] == P8['groups'] and same_rng(AS['rng'], P8['rng']) and not same_grads(AS['grads'], P8['grads']),
       f'{P8["scale"]} -> {AS["scale"]}')
    ok('g8 lpad: 46 tokens (PATCH=8: 46); last 8 samples of every token = the PATCH=8 token (bitwise, fixed synthetic input; the loader '
       'order differs between the two models)',
       LP['num_patches'] == 46 and P8['num_patches'] == 46 and torch.equal(LP['tok_fixed'][..., -8:], P8['tok_fixed'])
       and not torch.equal(LP['tok_fixed'][..., -16:-8], LP['tok_fixed'][..., -8:]),
       f'fixed synthetic input; shapes {tuple(LP["tok_fixed"].shape)} / {tuple(P8["tok_fixed"].shape)}')
    l9, l3 = E9.get('lrs', []), P8.get('lrs', [])
    k9, k3 = E9.get('sched_kw', {}), P8.get('sched_kw', {})
    ok('g9 EPOCHS=90 WU=6: the real cosine schedule (optimizer lr 0.01 and max_lr as in the 30-epoch run), max_epochs 90, warm-up 6 (30-epoch default: '
       'None = int(0.2 x 30) = 6); per-epoch lr increasing over epochs 0-6, largest at epoch 6, non-increasing from 6 to 89; the 30-epoch '
       'schedule also largest at epoch 6',
       len(l9) == 90 and len(l3) == 30 and k9.get('max_lr') == k3.get('max_lr') and E9.get('opt_lr0') == P8.get('opt_lr0') == 0.01
       and k9.get('max_epochs') == 90
       and k3.get('max_epochs') == 30 and k9.get('warmup_epochs') == 6 and k3.get('warmup_epochs') is None
       and all(l9[i] < l9[i + 1] for i in range(6)) and all(l9[i + 1] <= l9[i] + 1e-15 for i in range(6, 89))
       and l9.index(max(l9)) == 6 and l3.index(max(l3)) == 6
       and all(abs(l_[e] - ((1e-5 + e * (0.01 - 1e-5) / 6) if e < 6 else 0.005 * (1 + math.cos(math.pi * e / len(l_))))) <= 1e-12
               for l_ in (l9, l3) for e in range(len(l_))),
       f'lr90 e0 {l9[0] if l9 else float("nan"):.3g} e5 {l9[5] if len(l9) > 5 else float("nan"):.4g} e6 {l9[6] if len(l9) > 6 else float("nan"):.4g} '
       f'e89 {l9[-1] if l9 else float("nan"):.3g}; lr30 e6 {l3[6] if len(l3) > 6 else float("nan"):.4g}; kw90 {k9}; kw30 {k3}')
    # g10 folders
    mk = {'teps MITBIH': '_tepslayer', 'ntrep MITBIH': '_ntrep4', 'memr MITBIH': '_nromemr', 'spkd MITBIH': '_nrospkd',
          'lpad MITBIH': '_lpad24', 'asm MITBIH': '_asm0.2391304', 'kd_nml ETTh1': '_nomem', 'kd_nshuf ETTh1': '_nshuf',
          'kd_ntrep ETTh1': '_ntrep4', 'teps ETTh1': '_tepslayer', 'ntrep ETTh1': '_ntrep4'}
    rel = {k: os.path.relpath(R[k]['log'], W) for k in mk}
    newm = set(mk.values()) | {'_kd'}
    okf = all(v in rel[k] for k, v in mk.items()) and all('_kd' in rel[k] for k in mk if k.startswith('kd_'))
    okb = all(not any(v in os.path.relpath(R[f'base {ds}']['log'], W) for v in newm) for ds in DS)
    ok('g10 run folders carry their markers; the base folders none', okf and okb, '; '.join(f'{k}: {rel[k][-70:]}' for k in mk if mk[k] not in rel[k]))
    print(f'FAILED {len(FAIL)}: {FAIL}' if FAIL else 'ALL PASS', flush=True)
    raise SystemExit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
