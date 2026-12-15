"""MODI 2026-12-15 (qa17: E18 bounded attention + prefix, and P32 / S32; user request 12-15 items 3 and 4): fail-closed checks of the
--prefix_len / --prefix_use / --prefix_mode change (model.py, load_model.py, forecast_wrap.py, train_forecast.py) and of the runners'
new suffixes, on the real code paths. Every command line comes from the runners themselves (run_ett_dual.sh / run_ett_mixer.sh /
run_mitbih4.sh with a fake python that prints its arguments). train_forecast.main() / train.train() then run in their own process until
the optimizer is built (make_adamw wrapped, the real one runs; the scheduler call stops the run). The old code = a copy of every
top-level .py of this folder with the changed files taken from the base commit (--base, default f8edac271).
  e1  default path, new code = old code (initial state_dict, RNG state after make_adamw, eval output on the first test batch, the L1
      / cross-entropy loss of one training step and every parameter after it): ETTh2 H96 F (bias off / on), Spikformer(DE), memoryless
      M (the ETT final recipe, P8 / S4); ETTm2 H720 F P32 / S32; MIT-BIH F VAL=0 and VAL=1 (the qa17 gate line) and F P32 / S32 VAL=1
  e2  prefix 240 + recent 96 (ETTh2 H96, bias on): F with PUSE=none (prefix-boundary reset) = F built for input 96 (new code): the
      same initial parameters, the same eval output and training-step loss / parameters on the recent 96 samples of the same batch
      (the prefix clip of e8 does not touch the recent samples)
  e3  eval outputs do not change when the prefix samples are replaced by noise for PUSE=none (F, L, M, P, Spikformer(DE)) and for
      PMODE=blank; they change for PUSE=neo (F, L, shuffle) and PUSE=all. Eval comparisons (e1-e3) are also made on a copy whose
      BatchNorm running statistics were set by 20 no-gradient training passes (calib), with hippocampus spikes required: at
      initialization the eval-mode model is silent on real data, so the raw eval comparison alone is vacuous (found 12-16)
  e4  the hippocampus embedding reads 24 tokens (neo / none) or 83 (all); the Neocortex neurons are built for 83 steps (dual-path
      prefix models); the relative position table of PUSE=all fits 83 tokens; P's position table is [24, 1, 1, D]
  e5  TailStatBN (F, PUSE=neo, one training forward): every Neocortex BatchNorm's running statistics move as plain BatchNorm1d on the
      24 recent tokens alone would move them (the prefix never enters them); its recent-token output equals that plain BatchNorm's
  e6  F (neo, real / blank / shuffle) and F (none) have the same parameter names, shapes and initial values; L adds only lf_bn, P only
      neo_qpos_table; the shuffle prefix tokens in evaluation = the real ones in the fixed order, in training a per-sample order
  e8  (12-16, Codex W P1-1) the normalized prefix reaching the model = clamp((x - mean_r) / std_r, +-sqrt(Lr - 1)), the recent samples
      unclipped, on the probe batch and on a copy with a constant recent window (|z| of the prefix >> the bound)
  e7  rejected: PUSE=neo with a memoryless condition, PMODE with PUSE=none, a prefix whose length does not end on a token step, a prefix
      with a non-flat head (python checks; the runner checks are in check_qa17_cmd.sh)
usage (classification folder, one free GPU): CUDA_VISIBLE_DEVICES=0 python check_qa17_build.py --tmp <scratch dir>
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
FDIR = os.path.realpath(os.path.join(HERE, '..', 'forecasting'))
NSMT = os.path.realpath(os.path.join(HERE, '..', '..'))
FAIL = []
CHANGED = ('model.py', 'load_model.py', 'forecast_wrap.py', 'train_forecast.py')
MITDATA = '/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_base/classification/ECG/data'


def ok(name, cond, msg=''):
    print(('PASS ' if cond else 'FAIL ') + name + (f'  {msg}' if msg else ''), flush=True)
    if not cond:
        FAIL.append(name)


class Stop(Exception):
    pass


# ---------------------------------------------------------------- worker (one process per case)
def calib(m, xc, xs, dev, n=20):
    """eval outputs of a deep copy of m whose BatchNorm running statistics were set by n no-gradient training-mode passes on xc (own
    RNG: the global RNG state and m are untouched), and the hippocampus embedding spike count on each input (the last 24 tokens = the
    recent ones; PUSE=all reads 83, 12-16 Codex W P2-9). xc is a training batch, not one of xs (Codex W P2-9). An untrained model in eval
    mode with the initial running statistics (mean 0, variance 1) emits no hippocampus spikes on real data (debug 12-16), so eval
    comparisons on it are vacuous; these are not"""
    import copy
    import torch
    from spikingjelly.clock_driven import functional
    stash = []                                     # TokenShuffle keeps a torch.Generator (not copyable): the copy makes its own
    for o in (m, getattr(m, 'inner', None)):
        for v in (list(vars(o).values()) if o is not None else []):
            if isinstance(getattr(v, 'gen', None), torch.Generator):
                stash.append((v, v.gen)); v.gen = None
    try:
        c = copy.deepcopy(m)
    finally:
        for v, g in stash:
            v.gen = g
    for mm in c.modules():                         # running statistics = the plain average of the n passes' batch statistics (with
        if isinstance(mm, torch.nn.modules.batchnorm._BatchNorm):     # momentum 0.1 the initial variance 1 still dominated after 20
            mm.reset_running_stats(); mm.momentum = None               # passes on MIT-BIH, whose pre-activation variance is ~0.0015)
    enc = getattr(c, 'inner', c).encoding
    cnt = []
    h = enc.register_forward_hook(lambda mod_, i, o: cnt.append(float((o[0] if isinstance(o, tuple) else o)[:, :, -24:].detach().abs().sum())))

    def mode(v):
        if hasattr(c, 'train_mode'):
            c.train_mode = v
    outs, acts = [], []
    with torch.random.fork_rng(devices=[dev] if dev.type == 'cuda' else []):
        torch.manual_seed(0)
        c.train(); mode('training')
        with torch.no_grad():
            for _ in range(n):
                functional.reset_net(c); c(xc)
        c.eval(); mode('testing')
        with torch.no_grad():
            for x in xs:
                cnt.clear(); functional.reset_net(c); y = c(x)
                outs.append((y[0] if isinstance(y, tuple) else y).detach().cpu()); acts.append(sum(cnt))
    h.remove()
    return outs, acts


def worker(tree, kind, argv, out, probe, pslice):
    os.chdir(tree)
    sys.path.insert(0, tree)
    import numpy as np
    import torch
    from spikingjelly.clock_driven import functional
    got = {}
    if kind == 'ett':
        sys.argv = ['train_forecast.py'] + argv
        import train_forecast as mod
        DP = mod.data_provider

        def dpwrap(da, flag):
            r = DP(da, flag)
            got[flag] = r[1]
            return r
        mod.data_provider = dpwrap
    else:
        sys.argv = ['train.py'] + argv
        import train as mod
        CL = mod.create_loader

        def clwrap(*a, **k):
            r = CL(*a, **k)
            if isinstance(r[0], tuple):                                # VAL=1: (train, val) from one call; the val fold is the probe
                got['train'], got['test'] = r[0][0], r[0][1]
            else:
                got['train' if k.get('train', a[0] if a else True) else 'test'] = r[0]
            return r
        mod.create_loader = clwrap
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
    try:
        if kind == 'ett':
            mod.main()
        else:
            cfg = mod.parse_arguments(); args = mod.Config(); args.set_args(cfg)
            mod.set_random_seed(args.seed)
            mod.train(args)
    except Stop:
        pass
    m = got['model']
    dev = next(m.parameters()).device
    res = dict(state=got['state0'], rng=(got['rng'][0], got['rng'][1].cpu(), got['rng'][2], got['rng'][3]))
    if kind == 'ett':
        H = int(m.pred_len)
        if probe:
            P = torch.load(probe)['probe']                         # the probe batch saved by the Fr worker
            xe, xt, yt = P['xe'][:, pslice:], P['xt'][:, pslice:], P['yt']
        else:
            be, bt = next(iter(got['test'])), next(iter(got['train']))
            xe, xt, yt = be[0][:8].float(), bt[0][:8].float(), bt[1][:8].float()[:, -H:]
        res['probe'] = dict(xe=xe, xt=xt, yt=yt)
        xe, xt, yt = xe.to(dev), xt.to(dev), yt.to(dev)
        inner = m.inner
        ntok = []
        h = inner.encoding.register_forward_pre_hook(lambda mod_, inp: ntok.append(int(inp[0].shape[2])))
        m.eval(); m.train_mode = 'testing'
        with torch.no_grad():
            functional.reset_net(m); ye = m(xe)
            res['ntok'] = ntok[-1]
            if getattr(m, 'prefix_len', 0):
                g = torch.Generator().manual_seed(123)
                xn = xe.clone()
                xn[:, :m.prefix_len] = (torch.randn(xn[:, :m.prefix_len].shape, generator=g) * 5).to(dev)
                functional.reset_net(m); res['ye_noise'] = m(xn).cpu()
                if m.prefix_shuffle is not None:                       # the eval prefix tokens = the real ones in the fixed order
                    z = ((xe - xe[:, m.prefix_len:].mean(1, keepdim=True)) / 1.).permute(0, 2, 1).reshape(-1, 1, xe.shape[1])
                    zp = z[..., :m.prefix_len]
                    m.prefix_mode = 'real'; tr = m._prefix_tok(zp); m.prefix_mode = 'shuffle'
                    ts = m._prefix_tok(zp)
                    res['shuf_eval'] = bool(torch.equal(ts, tr[m.prefix_shuffle.eval_perm.to(dev)]))
                    m.train()
                    p1 = m.prefix_shuffle.perms(4, dev, True); p2 = m.prefix_shuffle.perms(4, dev, True)
                    m.eval()
                    res['shuf_train'] = bool(not torch.equal(p1[0], p1[1]) and not torch.equal(p1, p2)
                                             and all(sorted(r.tolist()) == list(range(m.n_prefix)) for r in p1))
            if getattr(m, 'prefix_use', 'none') == 'neo':              # e5: recent-token outputs of the Neocortex embedding BN in
                eb = inner.encoding_neo.emb_bn                         # training do not depend on the prefix (statistics: recent only)
                cap = []
                hh = eb.register_forward_hook(lambda mod_, inp, outp: cap.append(outp.detach().clone()))
                m.train(); m.train_mode = 'training'
                with torch.no_grad():
                    functional.reset_net(m); m(xe); functional.reset_net(m); m(xn)
                hh.remove(); m.eval(); m.train_mode = 'testing'
                T_ = m.n_prefix + 24
                r1 = cap[0].reshape(T_, -1, *cap[0].shape[1:])[m.n_prefix:]; r2 = cap[1].reshape(T_, -1, *cap[1].shape[1:])[m.n_prefix:]
                res['tail_inv'] = (bool(torch.allclose(r1, r2, atol=1e-6, rtol=0)), float((r1 - r2).abs().max()))
        h.remove()
        if getattr(m, 'prefix_len', 0):                            # e8 (12-16, Codex W P1-1): the normalized prefix is clipped to
            zc = []                                                # +-sqrt(Lr - 1); the recent samples are not
            fo = m.features
            m.features = lambda z: (zc.append(z.detach().clone()), fo(z))[1]
            Lp = m.prefix_len; Lr = xe.shape[1] - Lp; c = float(Lr - 1) ** 0.5
            xk = xe.clone(); xk[:, Lp:] = xk[:, Lp:Lp + 1]          # a constant recent window: |z| of the prefix becomes very large
            with torch.random.fork_rng(devices=[dev] if dev.type == 'cuda' else []), torch.no_grad():
                for xx in (xe, xk):
                    functional.reset_net(m); m(xx)
            del m.features                                         # back to the class method
            ref = []
            for xx in (xe, xk):
                xr = xx[:, Lp:]; mu = xr.mean(1, keepdim=True); sd = torch.sqrt(torch.var(xr - mu, dim=1, keepdim=True, unbiased=False) + 1e-5)
                ref.append(((xx - mu) / sd).permute(0, 2, 1).reshape(-1, 1, xx.shape[1]))
            d_rec = max(float((zc[i][..., Lp:] - ref[i][..., Lp:]).abs().max()) for i in range(2))
            d_pre = float((zc[0][..., :Lp] - ref[0][..., :Lp].clamp(-c, c)).abs().max())
            d_prek = float((zc[1][..., :Lp] - ref[1][..., :Lp].clamp(-c, c)).abs().max())
            res['clip'] = dict(c=c, d_rec=d_rec, d_pre=d_pre, d_prek=d_prek, maxk=float(zc[1][..., :Lp].abs().max()),
                               raw_maxk=float(ref[1][..., :Lp].abs().max()), frac_e=float((ref[0][..., :Lp].abs() > c).float().mean()))
        res['ye'] = ye.cpu()
        res['yc'], res['act'] = calib(m, xt, [xe] + ([xn] if getattr(m, 'prefix_len', 0) else []), dev)
        res['tmax'] = {n: int(b.numel()) for n, b in inner.named_buffers() if n.endswith('.b') and ('encoding_neo' in n or 'time_block' in n)}
        res['rel'] = {n: tuple(p.shape) for n, p in inner.named_parameters() if 'rel' in n.lower() or 'bias_table' in n.lower()}
        res['qpos'] = tuple(inner.neo_qpos_table.shape) if getattr(inner, 'neo_qpos', False) else None
        res['nbn'] = len(getattr(inner, '_prefix_bns', []))
        # e5: one training forward with the TailStatBN statistics recorded
        m.train(); m.train_mode = 'training'
        tbn = list(getattr(inner, '_prefix_bns', []))
        rec = []
        hs = [b.register_forward_hook(lambda mod_, inp, outp: rec.append((mod_, inp[0].detach().clone(), outp.detach().clone(),
                                                                          mod_.tail))) for b in tbn]
        before = [(b.running_mean.clone(), b.running_var.clone()) for b in tbn]
        functional.reset_net(m)
        yo = m(xt)
        for h_ in hs:
            h_.remove()
        if tbn and getattr(m, 'prefix_use', 'none') == 'neo':
            okk, worst = True, 0.
            for b, (rm0, rv0) in zip(tbn, before):
                calls = [r for r in rec if r[0] is b]
                if len(calls) != 1 or calls[0][3] is None:
                    okk = False; continue
                _, xin, yout, (T, t0) = calls[0]
                ref = torch.nn.BatchNorm1d(b.num_features, eps=b.eps, momentum=b.momentum).to(dev)
                ref.load_state_dict({'weight': b.weight.detach(), 'bias': b.bias.detach(), 'running_mean': rm0, 'running_var': rv0,
                                     'num_batches_tracked': torch.zeros((), dtype=torch.long)})
                ref.train()
                xs = xin.reshape(T, -1, *xin.shape[1:])
                yr = ref(xs[t0:].reshape(-1, *xin.shape[1:]))
                d1 = float((b.running_mean - ref.running_mean).abs().max()); d2 = float((b.running_var - ref.running_var).abs().max())
                d3 = float((yout.reshape(T, -1, *xin.shape[1:])[t0:].reshape(yr.shape) - yr).abs().max())
                worst = max(worst, d1, d2, d3)
                okk = okk and T == 83 and t0 == 59
            res['tailbn'] = (okk and worst < 1e-5, worst, len(tbn))
        loss = torch.nn.functional.l1_loss(yo, yt)
    else:
        b = next(iter(got['test'])); bt = next(iter(got['train']))
        x = b[0][:16].float().to(dev); y = b[1][:16].to(dev); xc = bt[0][:16].float().to(dev)
        m.eval()
        with torch.no_grad():
            functional.reset_net(m); ye = m(x)
        res['ye'] = (ye[0] if isinstance(ye, tuple) else ye).detach().cpu()
        res['yc'], res['act'] = calib(m, xc, [x], dev)
        m.train(); functional.reset_net(m)
        yo = m(x); yo = yo[0] if isinstance(yo, tuple) else yo
        loss = torch.nn.functional.cross_entropy(yo, y.long().squeeze(-1))
    opt = got['opt']
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    functional.reset_net(m)
    res['loss'] = float(loss)
    res['after'] = {n: p.detach().cpu().clone() for n, p in m.named_parameters()}
    res['names'] = [(n, tuple(p.shape)) for n, p in m.named_parameters()]
    torch.save(res, out)


def run_worker(tree, kind, argv, out, probe='', pslice=0, expect_fail=False):
    p = subprocess.run([sys.executable, '-B', os.path.abspath(__file__), '--worker', tree, '--kind', kind, '--out', out,
                        '--wargv', pickle.dumps(argv).hex(), '--probe', probe, '--pslice', str(pslice)],
                       capture_output=True, text=True)
    if expect_fail:
        return p.returncode != 0 and not os.path.isfile(out), (p.stdout + p.stderr)[-600:]
    if p.returncode != 0 or not os.path.isfile(out):
        print(p.stdout[-3000:], p.stderr[-3000:])
        raise SystemExit(f'worker failed: {tree} {out}')
    import torch
    return torch.load(out)


def runner_argv(tmp, tag, env, script, args):
    """the runner's python arguments for one line (fake python), as a list without the script name"""
    if not os.path.isfile(os.path.join(tmp, '.check_qa17_build')):
        raise SystemExit(f'refused: {tmp} has no scratch marker')
    d = os.path.join(tmp, 'argv', tag)
    shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    fake = os.path.join(tmp, 'fakepy')
    if not os.path.isfile(fake):
        with open(fake, 'w') as f:
            f.write('#!/usr/bin/env bash\necho "ARGV $*"\nexit 1\n')
        os.chmod(fake, 0o755)
    e = dict(os.environ, PY=fake, RES=os.path.join(d, 'res'), LOG=os.path.join(d, 'log'), DATA=MITDATA, **env)
    subprocess.run(['bash', script] + args, cwd=NSMT, env=e, capture_output=True, text=True)
    outs = glob.glob(os.path.join(d, 'log', '*.stdout'))
    if len(outs) != 1:
        raise SystemExit(f'{tag}: no single stdout from the runner ({outs})')
    line = [l for l in open(outs[0]) if l.startswith('ARGV ')]
    t = line[0].split()[1:]
    i = next(k for k, x in enumerate(t) if x.endswith('.py'))
    return t[i + 1:]


def same_state(a, b, skip=()):
    import torch
    ka = [k for k in a if not any(k.endswith(s) for s in skip)]; kb = [k for k in b if not any(k.endswith(s) for s in skip)]
    return ka == kb and all(torch.equal(a[k], b[k]) for k in ka)


def same_rng(a, b):
    import numpy as np
    import torch
    return torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and np.array_equal(a[2], b[2]) and a[3] == b[3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker'); ap.add_argument('--kind'); ap.add_argument('--out'); ap.add_argument('--wargv')
    ap.add_argument('--probe', default=''); ap.add_argument('--pslice', type=int, default=0)
    ap.add_argument('--tmp'); ap.add_argument('--base', default='f8edac271')
    a = ap.parse_args()
    if a.worker:
        worker(a.worker, a.kind, pickle.loads(bytes.fromhex(a.wargv)), a.out, a.probe, a.pslice)
        return
    import torch
    tmp = os.path.realpath(a.tmp)
    mark = os.path.join(tmp, '.check_qa17_build')                 # 12-16 (Codex W P2-10): remove only inside a scratch dir of this check
    if os.path.exists(tmp) and os.listdir(tmp) and not os.path.isfile(mark):
        raise SystemExit(f'refused: {tmp} is not empty and not an earlier scratch dir of this check')
    os.makedirs(tmp, exist_ok=True); open(mark, 'a').close()
    old = os.path.join(tmp, 'old', 'classification')
    shutil.rmtree(os.path.dirname(old), ignore_errors=True); os.makedirs(old)
    for f in glob.glob(os.path.join(HERE, '*.py')):
        shutil.copy(f, old)
    for f in CHANGED:
        src = subprocess.run(['git', 'show', f'{a.base}:NSMT/nsmt_flif_v1/classification/{f}'], cwd=HERE, capture_output=True)
        if src.returncode != 0:
            raise SystemExit(f'cannot read {f} at {a.base}')
        open(os.path.join(old, f), 'wb').write(src.stdout)
        ok(f'old tree {f} = {a.base}, new {f} differs', open(os.path.join(HERE, f), 'rb').read() != src.stdout)
    os.symlink(FDIR, os.path.join(os.path.dirname(old), 'forecasting'))
    RD = 'nsmt_flif_v1/forecasting/scripts/run_ett_dual.sh'; RX = 'nsmt_flif_v1/forecasting/scripts/run_ett_mixer.sh'
    RM = 'nsmt_flif_v1/classification/scripts/run_mitbih4.sh'
    FR = dict(HWD='10', DROP='0.1')
    W = lambda t: os.path.join(tmp, f'{t}.pt')

    # e1: default path identity
    e1 = [('F0', dict(FR, COND='rd_pop_lif_memd'), RD, ['ETTh2', '96', '42', '0'], 'ett'),
          ('F1', dict(FR, COND='rd_pop_lif_memd', PE='1'), RD, ['ETTh2', '96', '42', '0'], 'ett'),
          ('D0', dict(FR, COND='spkall_lif'), RX, ['ETTh2', '96', '42', '0'], 'ett'),
          ('M0', dict(FR, COND='rd_pop_lif_memd_nml'), RD, ['ETTh2', '96', '42', '0'], 'ett'),
          ('F32', dict(FR, COND='rd_pop_lif_memd', PATCH='32', STRIDE='32'), RD, ['ETTm2', '720', '42', '0'], 'ett'),
          ('MF', dict(COND='rd_pop_lif_memd', SUITE='x'), RM, ['42', '0'], 'cls'),
          ('MF1', dict(COND='rd_pop_lif_memd', SUITE='x', VAL='1'), RM, ['42', '0'], 'cls'),
          ('MF32', dict(COND='rd_pop_lif_memd', SUITE='x', VAL='1', PATCH='32', STRIDE='32'), RM, ['42', '0'], 'cls')]
    for t, env, sc, args, kind in e1:
        av = runner_argv(tmp, t, env, sc, args)
        rn = run_worker(HERE, kind, av, W(t + '_new')); ro = run_worker(old, kind, av, W(t + '_old'))
        ok(f'e1 {t} initial state_dict', same_state(rn['state'], ro['state']))
        ok(f'e1 {t} RNG after make_adamw', same_rng(rn['rng'], ro['rng']))
        ok(f'e1 {t} eval output (initial running statistics; vacuous if silent)', torch.equal(rn['ye'], ro['ye']))
        ok(f'e1 {t} eval output after BatchNorm calibration, hippocampus active', torch.equal(rn['yc'][0], ro['yc'][0])
           and rn['act'][0] > 0 and ro['act'][0] > 0, f"spikes {rn['act'][0]:.0f} / {ro['act'][0]:.0f}")
        ok(f'e1 {t} training-step loss and parameters', rn['loss'] == ro['loss'] and same_state(rn['after'], ro['after']))

    # e2 .. e6: prefix cases (new code only)
    P = dict(FR, PE='1', SEQ='336', PREFIX='240')
    cases = {'Fr': (dict(P, COND='rd_pop_lif_memd', PUSE='none'), RD), 'Fn': (dict(P, COND='rd_pop_lif_memd', PUSE='neo'), RD),
             'Ln': (dict(P, COND='rd_pop_lif_memd_lf', PUSE='neo'), RD), 'Lr': (dict(P, COND='rd_pop_lif_memd_lf', PUSE='none'), RD),
             'Mr': (dict(P, COND='rd_pop_lif_memd_nml', PUSE='none'), RD), 'Pr': (dict(P, COND='rd_pop_lif_memd_npos', PUSE='none'), RD),
             'Fb': (dict(P, COND='rd_pop_lif_memd', PUSE='neo', PMODE='blank'), RD),
             'Fs': (dict(P, COND='rd_pop_lif_memd', PUSE='neo', PMODE='shuffle'), RD),
             'Dr': (dict(P, COND='spkall_lif', PUSE='none'), RX), 'Da': (dict(P, COND='spkall_lif', PUSE='all'), RX)}
    R = {}
    for t, (env, sc) in cases.items():
        av = runner_argv(tmp, t, env, sc, ['ETTh2', '96', '42', '0'])
        ok(f'argv {t} carries --prefix_len 240 and --seq_len 336', '--prefix_len' in av and av[av.index('--prefix_len') + 1] == '240'
           and av[av.index('--seq_len') + 1] == '336')
        R[t] = run_worker(HERE, 'ett', av, W(t), probe=(W('Fr') if t != 'Fr' else ''))
    av96 = runner_argv(tmp, 'F96', dict(FR, COND='rd_pop_lif_memd', PE='1'), RD, ['ETTh2', '96', '42', '0'])
    r96 = run_worker(HERE, 'ett', av96, W('F96'), probe=W('Fr'), pslice=240)
    fr = R['Fr']
    ok('e2 PUSE=none: initial parameters = the input-96 model', same_state(fr['state'], r96['state'], skip=('.b',))
       and [k for k in fr['state'] if k.endswith('.b')] == [k for k in r96['state'] if k.endswith('.b')])
    ok('e2 PUSE=none: eval output = the input-96 model on the recent 96 samples (initial running statistics)', torch.equal(fr['ye'], r96['ye']))
    ok('e2 PUSE=none: eval output after BatchNorm calibration = the input-96 model, hippocampus active',
       torch.equal(fr['yc'][0], r96['yc'][0]) and fr['act'][0] > 0, f"spikes {fr['act'][0]:.0f} / {r96['act'][0]:.0f}")
    ok('e2 PUSE=none: training-step loss and parameters = the input-96 model', fr['loss'] == r96['loss']
       and same_state(fr['after'], r96['after']))
    for t in ('Fr', 'Lr', 'Mr', 'Pr', 'Dr', 'Fb'):                     # calibrated copies (see calib): the hippocampus must spike
        ok(f'e3 {t}: eval output does not depend on the prefix samples (calibrated, active)', torch.equal(R[t]['yc'][0], R[t]['yc'][1])
           and min(R[t]['act']) > 0, f"spikes {R[t]['act'][0]:.0f} / {R[t]['act'][1]:.0f}")
    for t in ('Fn', 'Ln', 'Fs', 'Da'):
        ok(f'e3 {t}: eval output depends on the prefix samples (calibrated, active)', not torch.equal(R[t]['yc'][0], R[t]['yc'][1])
           and min(R[t]['act']) > 0, f"max |diff| {float((R[t]['yc'][0] - R[t]['yc'][1]).abs().max()):.3g}, spikes {R[t]['act'][0]:.0f}")
    for t in ('Fn', 'Fr', 'Ln', 'Lr', 'Mr', 'Pr', 'Fb', 'Fs', 'Dr'):
        ok(f'e4 {t}: hippocampus embedding reads 24 tokens', R[t]['ntok'] == 24, str(R[t]['ntok']))
    ok('e4 Da: hippocampus embedding reads 83 tokens', R['Da']['ntok'] == 83, str(R['Da']['ntok']))
    for t in ('Fn', 'Fr', 'Ln', 'Lr', 'Mr', 'Pr', 'Fb', 'Fs'):
        tm = R[t]['tmax']
        ok(f'e4 {t}: Neocortex neurons built for 83 steps', tm and set(tm.values()) == {83}, str(sorted(set(tm.values()))))
        ok(f'e4 {t}: TailStatBN on the Neocortex BatchNorms', R[t]['nbn'] >= 2, str(R[t]['nbn']))
    ok('e4 F96: Neocortex neurons built for 24 steps', set(r96['tmax'].values()) == {24})
    ok('e4 Da: relative position table exactly {data_block.0.ssa.relative_bias_table: (165, 8)} (83 tokens)',
       R['Da']['rel'] == {'data_block.0.ssa.relative_bias_table': (165, 8)}, str(R['Da']['rel']))
    for t in ('Dr', 'Fn', 'Fr', 'Ln', 'Lr', 'Mr', 'Pr', 'Fb', 'Fs'):
        ok(f'e4 {t}: relative position tables all (47, 8) (24 tokens)', R[t]['rel'] and set(R[t]['rel'].values()) == {(47, 8)}, str(R[t]['rel']))
    ok('e4 Pr: position table exactly [24, 1, 1, 64]', R['Pr']['qpos'] == (24, 1, 1, 64), str(R['Pr']['qpos']))
    for t in ('Fn', 'Fr', 'Ln', 'Lr', 'Mr', 'Pr', 'Fb', 'Fs', 'Dr', 'Da'):
        cl = R[t].get('clip')
        ok(f'e8 {t}: normalized prefix clipped to +-sqrt(95), recent samples unclipped (real batch and a constant recent window)',
           cl is not None and abs(cl['c'] - 95 ** 0.5) < 1e-12 and cl['d_rec'] < 1e-5 and cl['d_pre'] < 1e-5 and cl['d_prek'] < 1e-5
           and abs(cl['maxk'] - cl['c']) < 1e-5 and cl['raw_maxk'] > 10 * cl['c'], str(cl))
    tb = R['Fn'].get('tailbn')
    ok('e5 Fn: TailStatBN statistics and recent outputs = plain BatchNorm1d on the recent tokens', tb is not None and tb[0], str(tb))
    tb = R['Ln'].get('tailbn')
    ok('e5 Ln: same', tb is not None and tb[0], str(tb))
    for t in ('Fn', 'Ln', 'Fs'):
        ti = R[t].get('tail_inv')
        ok(f'e5 {t}: recent-token output of the Neocortex embedding BN (training) does not depend on the prefix', ti is not None and ti[0], str(ti))
    for t in ('Fn', 'Fb', 'Fs'):
        ok(f'e6 {t}: parameter names, shapes and initial values = Fr', same_state(R[t]['state'], fr['state']))
    nf = dict(fr['names']); nl = dict(R['Ln']['names']); npos = dict(R['Pr']['names'])
    ok('e6 L adds only lf_bn', set(nl) - set(nf) == {n for n in nl if 'lf_bn' in n} and set(nf) <= set(nl))
    ok('e6 P adds only neo_qpos_table', set(npos) - set(nf) == {'inner.neo_qpos_table'} and set(nf) <= set(npos))
    ok('e6 Fs: eval prefix tokens = the real ones in the fixed order', R['Fs'].get('shuf_eval') is True)
    ok('e6 Fs: training prefix order per sample and per call', R['Fs'].get('shuf_train') is True)

    # e7: python-level rejections (the runner would refuse most of these earlier; here the arguments are edited directly)
    base = runner_argv(tmp, 'X0', dict(P, COND='rd_pop_lif_memd', PUSE='neo'), RD, ['ETTh2', '96', '42', '0'])
    avm = runner_argv(tmp, 'X1', dict(P, COND='rd_pop_lif_memd_nml', PUSE='none'), RD, ['ETTh2', '96', '42', '0'])

    def edit(av, k, v):
        av = list(av)
        if k in av:
            av[av.index(k) + 1] = v
        else:
            av += [k, v]
        return av
    bad = {'nml+neo': (edit(avm, '--prefix_use', 'neo'), 'not with neo_memoryless'),
           'none+blank': (edit(edit(base, '--prefix_use', 'none'), '--prefix_mode', 'blank'), 'blank / shuffle with neo only'),
           'len 242': (edit(base, '--prefix_len', '242'), '--prefix_len 242'), 'mean head': (edit([a for i, a in enumerate(base) if a != '--head_dropout' and (i == 0 or base[i - 1] != '--head_dropout')], '--fc_head', 'mean'),
                         'prefix: flat head'),
           'no prefix_len + neo': (edit(base, '--prefix_len', '0'), 'need --prefix_len > 0')}
    for t, (av, want) in bad.items():
        f, msg = run_worker(HERE, 'ett', av, W('bad_' + t.replace(' ', '_').replace('+', '_')), expect_fail=True)
        last = msg.strip().splitlines()[-1] if msg.strip() else ''
        ok(f'e7 rejected: {t} ({want})', f and want in msg, last)
    print(f'{"ALL PASS" if not FAIL else "FAILED: " + ", ".join(FAIL)}')
    sys.exit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
