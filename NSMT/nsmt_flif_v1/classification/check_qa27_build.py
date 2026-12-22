"""MODI 2026-12-23 (qa27 M_cal; pre-registration draft parallel_20261223/mcal; revised after Codex plan audit BE P1-5 / P1-6 / P2-4 /
P2-5 / P2-7): fail-closed checks of the --neo_mcal change (layers.py / model.py / config.py / load_model.py / train.py /
scripts/run_mitbih4.sh, new mcal.py) on the real MIT-BIH code path. train.train() runs with the runner's exact arguments
(scripts/run_mitbih4.sh with a fake python) until the optimizer is built (make_adamw wrapped, the real one runs; the M_cal calibration
runs before it), until the first real optimizer step of epoch 0 (optimizer.step wrapped, the real step runs), or until the first epoch
row is logged (epoch-0 parity). Each case runs in its own process.
The old code = a copy of the FULL base tree --orig (the nsmt_flif_v1 folder of `git archive <BASE>`, checked file by file against
`git ls-tree <BASE>`: every file and link of the base, nothing else). The changed files are listed against the base (git diff +
untracked); after integrating other streams that list grows (e.g. qa30 neurons.py) and the b-checks below cover it.
What is bitwise here (and only this): the tensors, RNG states and flags listed per check, on the first 16 test samples / the
calibration batches / the first real training batch of seed 42. b2 compares a 6-decimal log row.
  b0  --orig = BASE exactly; the old tree copy = --orig before and after the runs; the files that differ from BASE are reported
  b1  F0 / M0 / U0 (bias off, seed 42) at make_adamw: new code = old code: initial state_dict, parameter groups, the full RNG state
      (torch CPU, every CUDA device, numpy's full state tuple, random), every module's training flag; eval and training-mode output
      (no gradient, state put back) on the first 16 test samples; the qa16 diagnostic step: loss, every gradient TENSOR, every
      parameter after one optimizer step
  b3  F0 / M0 / U0: the first real training step (epoch 0, batch 0, the training loop's own optimizer.step): new = old for every
      gradient tensor before the step, every parameter and buffer after it, the full RNG state and every training flag at it
  b4  (integration) the modules the training path loads (F0 / M0 / U0 / M_cal0 up to the first real step, from sys.modules): no file
      added since BASE (committed by other streams, or new and untracked) is loaded, apart from mcal.py and this checker; mcal.py is
      always in sys.modules here (the worker imports it to wrap calibrate), so its use is checked by calls instead: M_cal0 calls
      mcal.calibrate and mcal.TrainProbe once each, F0 / M0 / U0 call neither
  b2  epoch-0 parity: F0 and M0 seed 42 with the new code, the registered 30-epoch command, stopped after epoch 0 is logged: the row
      of log/best_log_0.csv equals the stored run's row (6-decimal string)
  u1  M_cal0 (seed 42) twice, separate processes: log/mcal_calib.json byte-identical (gains as float.hex)
  u2  training data only: calibrate() received the training loader's dataset (identity); the calibration samples = the rows of the
      training csv at mcal.cal_indices (sha256 recomputed from the csv), n_train = the training file's row count
  u3  M_cal0 initial state = M0 initial state + exactly the cal_gain buffers (values = the json gains, > 1); same parameter groups,
      the same full RNG state and training flags after make_adamw (calibrate put everything back)
  u3w weight spec (forecasting/qa27_weight_spec.json, from the stored M0 seed 42 checkpoint): M0 and F0 initial state keys / dtypes /
      shapes = the spec (same order); M_cal0 = the spec + 3 float32 0-dim gains
  u4  M_cal0 with every gain put back to 1 gives M0's outputs (eval and training mode, bit-identical); with its gains the
      training-mode output differs (the eval output at initialisation is all zeros for every model: not informative)
  u4s the first real training step of M_cal0 with its gains put back to 1 after calibrate (TrainProbe hooks on) = M0's first step:
      every gradient tensor, parameter and non-gain buffer after it, the full RNG state and the training flags; with its gains the
      gradients differ (reported: the Neocortex tensors without gradient at that real step, M0 vs M_cal0)
  u5  the json targets = the per-site spike counts of the F0 model itself (state carried, built from F's own command) on the
      calibration batches; the json uncalibrated counts = M0's
  u6  bisection bracket recomputed directly (a copy of the initial M_cal0 model, upstream gains final, downstream 1): spikes(gain) =
      json spikes >= target > spikes(gain_below) = json spikes_below; gain_below = nextafter(float32(gain), -inf); excess = spikes -
      target; spikes_at_gain_1 < target (emb: = the uncalibrated count); gains finite float32 > 1
  u7  qa16 diagnostic step (test file first 16 samples, unweighted CE, one optimizer step): the Neocortex tensors without gradient
      in M0 = the 4 recorded in qa16 (time_block.Mem.{0,1}.{w_in,bn}.weight); M_cal0 has fewer (reported)
  u8  run folder markers: M_cal _nomem and _ncal; F0 / M0 / U0 no _ncal
  u9  the model refuses --neo_mcal 1 outside its registered context (NotImplementedError at construction): F's command + neo_mcal
      (no --neo_memoryless), M + neo_mcal + late fusion, M + neo_mcal + position table, M + neo_mcal + membrane-token query (member),
      the Neocortex-removed model U + neo_mcal, and (when the parser knows them, i.e. after integration) M + neo_mcal + --neo_key_neo 1 /
      --neo_linrec 1; M + neo_mcal (= M_cal) builds
  u10 run identity in mcal_calib.json (strict JSON: no duplicate key, no NaN / Infinity): seed 42, run folder = the last two
      components of save_result_path, commit = git HEAD of this checkout, init_state_sha256 = state hash of the initial state with
      gains 1, cal_state_sha256 = state hash after the gains (recomputed with mcal.state_sha256)
  u11 setup check (P2-7): calibrate() stops ('mcal: not the registered M_cal setup') for M_cal + --neo_grad 0.5 / --pop_soma_init
      0.25 / --time_layers 3 / --pop_taus 4,8,16,64 / --neo_tau 4 (and --neo_key_neo 1 / --neo_linrec 1 when the parser knows them:
      refused at construction, by the neo_mcal check or by that option's own check, which in the integrated model.py runs first,
      or stopped at the setup check); the registered M_cal command passes check_setup
  u12 guard: a model with gains refuses a training-mode forward before calibrate ('neo_mcal: training-mode forward before'); its
      eval-mode forward runs; M0's training-mode forward runs
usage (classification folder, one free GPU): CUDA_VISIBLE_DEVICES=<k> python -B check_qa27_build.py --orig <base nsmt_flif_v1 tree>
       [--base 6dd0070fc] --data <MIT-BIH csv dir> --tmp <existing scratch parent>
  --orig: e.g. mkdir <d>; git archive 6dd0070fc NSMT/nsmt_flif_v1 | tar -x -C <d>; then --orig <d>/NSMT/nsmt_flif_v1. A new folder
  qa27build.XXXXXX is made under --tmp and printed; nothing existing is deleted.
"""
import argparse
import copy
import glob
import hashlib
import json
import os
import pickle
import random
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
FAIL = []
QA27_CHANGED = ['classification/config.py', 'classification/layers.py', 'classification/load_model.py', 'classification/model.py',
                'classification/scripts/run_mitbih4.sh', 'classification/train.py']
QA27_NEW = ['classification/check_qa27_build.py', 'classification/check_qa27_reload.py', 'classification/mcal.py',
            'forecasting/qa27_config_manifest.json', 'forecasting/qa27_weight_spec.json', 'forecasting/scripts/check_qa27_cmd.sh',
            'forecasting/scripts/qa27_driver.sh', 'forecasting/summarize_qa27.py', 'forecasting/test_summarize_qa27.py']
QA16_ZERO = ['time_block.Mem.0.bn.weight', 'time_block.Mem.0.w_in.weight', 'time_block.Mem.1.bn.weight', 'time_block.Mem.1.w_in.weight']
GAIN_KEYS = ['encoding_neo.emb_lif.cal_gain', 'time_block.Mem.0.lif.cal_gain', 'time_block.Mem.1.lif.cal_gain']
STORED_E0 = {   # stored runs (seed 42, bias off): row of log/best_log_0.csv for epoch 0
    'F0': ('flif-v1-mitbih-rd', '0,1.564342,1.564342,0.161260,1.511010,1.511010,0.159788,0.856486,0.279643,0.295441,0.354200'),
    'M0': ('flif-v1-mitbih-ctl', '0,1.568724,1.568724,0.080990,1.516727,1.516727,0.080446,0.836475,0.224712,0.225826,0.352878'),
}


def ok(name, cond, msg=''):
    print(('PASS ' if cond else 'FAIL ') + name + (f'  {msg}' if msg else ''), flush=True)
    if not cond:
        FAIL.append(name)


class Stop(Exception):
    pass


def rng_state():
    import numpy as np
    import torch
    return (torch.get_rng_state().clone(), [s.clone() for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else [],
            np.random.get_state(), random.getstate())


def flags(m):
    return {n: mod.training for n, mod in m.named_modules()}


def grads(m):
    return {n: (None if p.grad is None else p.grad.detach().cpu().clone()) for n, p in m.named_parameters()}


def worker(tree, argv, out, job):
    os.chdir(tree)
    sys.path.insert(0, tree)
    import numpy as np
    import torch
    from spikingjelly.clock_driven import functional
    sys.argv = ['train.py'] + argv
    import train as mod
    got = {}
    cfg = mod.parse_arguments()
    args = mod.Config()
    args.set_args(cfg)
    got['log'] = args.save_log_path
    if job in ('refuse', 'setup', 'guard'):            # u9 / u11 / u12: build the model only (no data, no training)
        from load_model import LOAD_MODEL
        try:
            model = LOAD_MODEL[args.model](args, True)
        except NotImplementedError as e:
            torch.save(dict(err='NotImplementedError', msg=str(e)[:300]), out)
            return
        if job == 'refuse':
            torch.save(dict(err=None), out)
            return
        import mcal
        if job == 'setup':
            try:
                if os.environ.get('QA27_SETUP_OK'):
                    mcal.check_setup(model, args)         # the registered command: passes
                else:
                    mcal.calibrate(model, None, None, 0., os.path.join(args.save_log_path, 'x'), args=args)
                torch.save(dict(err=None), out)
            except RuntimeError as e:
                torch.save(dict(err='RuntimeError', msg=str(e)[:300]), out)
            return
        dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = model.to(dev)
        x = torch.randn(8, 1, 187, device=dev)
        res = {}
        for mode in ('train', 'eval'):
            getattr(model, mode)()
            try:
                with torch.no_grad():
                    functional.reset_net(model)
                    model(x)
                res[mode] = None
            except RuntimeError as e:
                res[mode] = str(e)[:300]
        res['gains'] = sorted(k for k in model.state_dict() if k.endswith('.cal_gain'))
        torch.save(res, out)
        return
    if job == 'epoch0':
        EL = mod.EpochLog

        class EL1(EL):
            def write(self, **k):
                super().write(**k)
                raise Stop()
        mod.EpochLog = EL1
        mod.set_random_seed(args.seed)
        try:
            mod.train(args)
        except Stop:
            pass
        rows = [l.strip() for l in open(os.path.join(args.save_log_path, 'best_log_0.csv')) if l.strip()]
        torch.save(dict(rows=rows, log=args.save_log_path), out)
        return
    M = mod.make_adamw

    def mwrap(model, *a, **k):
        got['model'] = model
        if job == 'step1g1':                             # u4s: the gains put back to 1 after calibrate, before the optimizer
            with torch.no_grad():
                for _, site in model.mcal_sites():
                    site._buffers['cal_gain'].fill_(1.0)
        got['state0'] = {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()}
        o = M(model, *a, **k)
        got['opt'] = o
        got['rng'] = rng_state()
        got['flags'] = flags(model)
        if job == 'init':
            raise Stop()
        st = o.step

        def step_wrap(*sa, **sk):                        # b3 / u4s: the training loop's first optimizer.step
            got['g1'] = grads(model)
            got['rng1'] = rng_state()
            got['flags1'] = flags(model)
            r = st(*sa, **sk)
            got['p1'] = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
            got['b1'] = {n: b.detach().cpu().clone() for n, b in model.named_buffers()}
            raise Stop()
        o.step = step_wrap
        return o
    mod.make_adamw = mwrap
    CL = mod.create_loader

    def clwrap(*a, **k):
        r = CL(*a, **k)
        if k.get('train', a[0] if a else True):
            got['train_ds'] = r[0].dataset if not isinstance(r[0], tuple) else r[0][0].dataset
        else:
            got['test'] = r[0]
        return r
    mod.create_loader = clwrap
    try:
        import mcal as _mc
        C0 = _mc.calibrate

        def cwrap(model, dataset, *a, **k):
            got['cal_ds_is_train'] = dataset is got.get('train_ds')
            got.setdefault('mcal_calls', []).append('calibrate')
            return C0(model, dataset, *a, **k)
        _mc.calibrate = cwrap
        TP0 = _mc.TrainProbe

        def tpwrap(*a, **k):                             # b4: which mcal entry points the training path calls
            got.setdefault('mcal_calls', []).append('TrainProbe')
            return TP0(*a, **k)
        _mc.TrainProbe = tpwrap
    except ImportError:
        _mc = None
    mod.set_random_seed(args.seed)
    try:
        mod.train(args)
    except Stop:
        pass
    m = got['model']
    if job in ('step1', 'step1g1'):
        if 'p1' not in got:
            raise SystemExit('step1: the training loop did not reach optimizer.step')
        mods = sorted({os.path.realpath(x.__file__) for x in list(sys.modules.values()) if getattr(x, '__file__', None)})
        torch.save(dict(g1=got['g1'], rng1=got['rng1'], flags1=got['flags1'], p1=got['p1'], b1=got['b1'], log=got['log'], mods=mods,
                        mcal_calls=list(got.get('mcal_calls', []))), out)
        return
    dev = next(m.parameters()).device
    name = {id(p): n for n, p in m.named_parameters()}
    groups = [(tuple(name[id(p)] for p in g['params']), g['lr'], g['weight_decay']) for g in got['opt'].param_groups]
    res = dict(groups=groups, rng=got['rng'], flags=got['flags'], log=got['log'], res_path=args.save_result_path,
               state=got['state0'], cal_ds_is_train=got.get('cal_ds_is_train'))
    b = next(iter(got['test']))
    x = b[0][:16].float().to(dev)
    y = b[1][:16].to(dev)
    m.eval()
    with torch.no_grad():
        functional.reset_net(m)
        ye = m(x)
    res['ye'] = (ye[0] if isinstance(ye, tuple) else ye).detach().cpu()

    def train_out():                                  # training-mode forward (BatchNorm batch statistics), no gradient; the state
        snap = {kk: v.detach().clone() for kk, v in m.state_dict().items()}   # (running statistics) is put back afterwards. The
        m.train()                                     # eval output at initialisation is all zeros (vacuous), this one is not
        with torch.no_grad():
            functional.reset_net(m)
            yt = m(x)
            functional.reset_net(m)
        m.load_state_dict(snap)
        m.eval()
        return (yt[0] if isinstance(yt, tuple) else yt).detach().cpu()
    res['yt'] = train_out()
    gk = [k for k in m.state_dict() if k.endswith('.cal_gain')]
    if tree == HERE and gk:                           # u6: the bracket recomputed on a copy of the initial model (train mode)
        import mcal
        J = json.load(open(os.path.join(got['log'], 'mcal_calib.json')))
        mc = copy.deepcopy(m)
        mc.train()
        mc.train_mode = 'training'
        mc.neo_memoryless = True
        idx, X, Y = mcal.cal_data(got['train_ds'])
        sites = [n for n, _ in mc.mcal_sites()]
        br = {}
        for i, n in enumerate(sites):
            br[n] = {}
            for which, g in (('gain', J['gains'][n]), ('below', J['search'][n]['gain_below']), ('one', 1.0)):
                gg = {s: (J['gains'][s] if j < i else (g if j == i else 1.0)) for j, s in enumerate(sites)}
                mcal._set_gains(mc, gg)
                br[n][which] = mcal._neo_pass(mc, X, Y, dev)[n]['spikes']
        res['bracket'] = br
        del mc
    if gk:                                            # u4: the same weights with every gain at 1
        keep = {k: m.state_dict()[k].clone() for k in gk}
        with torch.no_grad():
            for _, site in m.mcal_sites():
                site._buffers['cal_gain'].fill_(1.0)
            functional.reset_net(m)
            y1 = m(x)
        res['ye_gain1'] = (y1[0] if isinstance(y1, tuple) else y1).detach().cpu()
        res['yt_gain1'] = train_out()
        with torch.no_grad():
            sd = m.state_dict()
            for k in gk:
                sd[k].copy_(keep[k])
    if tree == HERE and not getattr(m, 'neo_query_u0', False):   # u5: per-site spike counts of this model on the calibration batches
        import mcal
        mc = copy.deepcopy(m)
        mc.train()
        mc.train_mode = 'training'
        idx, X, Y = mcal.cal_data(got['train_ds'])
        res['site_counts'] = mcal._neo_pass(mc, X, Y, dev)
        res['n_train'] = len(got['train_ds'])
        del mc
    m.train()
    functional.reset_net(m)
    yo = m(x)
    yo = yo[0] if isinstance(yo, tuple) else yo
    loss = torch.nn.functional.cross_entropy(yo, y.long().squeeze(-1))
    opt = got['opt']
    opt.zero_grad(set_to_none=True)
    loss.backward()
    res['grads'] = grads(m)
    opt.step()
    functional.reset_net(m)
    res['after'] = {n: p.detach().cpu().clone() for n, p in m.named_parameters()}
    res['loss'] = float(loss)
    torch.save(res, out)


def run(tree, argv, out, job='init', env=None):
    p = subprocess.run([sys.executable, '-B', os.path.abspath(__file__), '--worker', tree, '--out', out, '--job', job,
                        '--wargv', pickle.dumps(argv).hex()], capture_output=True, text=True, env=env)
    if p.returncode != 0 or not os.path.isfile(out):
        print(p.stdout[-3000:], p.stderr[-3000:])
        raise SystemExit(f'worker failed: {tree} {out}')
    import torch
    return torch.load(out)


def runner_argv(cond, data, logdir, scratch, runner):
    """the train.py arguments the runner writes for COND (bias off, seed 42), via a fake python"""
    fb = os.path.join(scratch, 'fakebin')
    os.makedirs(fb, exist_ok=True)
    fp = os.path.join(fb, 'python')
    with open(fp, 'w') as f:
        f.write('#!/usr/bin/env bash\necho "ARGV $*"\nexit 1\n')
    os.chmod(fp, 0o755)
    d = tempfile.mkdtemp(prefix=f'argv-{cond}.', dir=scratch)
    env = dict(os.environ, PY=fp, COND=cond, SUITE='x', RES=os.path.join(scratch, 'res'), LOG=os.path.join(d, 'log'), DATA=data)
    for k in ('PE', 'VAL', 'EPOCHS', 'PATCH', 'STRIDE', 'LPAD', 'ASM', 'HWD', 'DROP', 'PT', 'KDW', 'BS', 'WU', 'TAULR', 'WDX', 'AUXS'):
        env.pop(k, None)
    subprocess.run(['bash', runner, '42', '0'], env=env, capture_output=True, text=True)
    f = glob.glob(os.path.join(d, 'log', '*.stdout'))
    if len(f) != 1:
        raise SystemExit(f'runner gave no stdout for {cond}')
    a = [l for l in open(f[0]) if l.startswith('ARGV ')][0].split()[1:]
    if a[0] != './train.py':
        raise SystemExit(f'{cond}: not a train.py call')
    a = a[1:]
    a[a.index('--log_dir') + 1] = logdir
    return a


def teq(a, b):
    import torch
    if a is None or b is None:
        return a is None and b is None
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)


def same_map(a, b, skip=()):
    ka = [k for k in a if k not in skip]
    kb = [k for k in b if k not in skip]
    return ka == kb and all(teq(a[k], b[k]) for k in ka)


def same_rng(a, b):
    import numpy as np
    import torch
    na, nb = a[2], b[2]
    return (torch.equal(a[0], b[0]) and len(a[1]) == len(b[1]) and all(torch.equal(x, y) for x, y in zip(a[1], b[1]))
            and na[0] == nb[0] and np.array_equal(na[1], nb[1]) and tuple(na[2:]) == tuple(nb[2:]) and a[3] == b[3])


def blob_sha1(p):
    data = os.readlink(p).encode() if os.path.islink(p) else open(p, 'rb').read()
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


def tree_blobs(root):
    out = {}
    for d, dirs, files in os.walk(root, followlinks=False):
        for x in list(dirs):
            if os.path.islink(os.path.join(d, x)):     # a link to a folder is a git blob (mode 120000), not a folder to walk
                dirs.remove(x)
                files.append(x)
        for x in files:
            p = os.path.join(d, x)
            out[os.path.relpath(p, root)] = ('120000' if os.path.islink(p) else 'file', blob_sha1(p))
    return out


def git(*a):
    r = subprocess.run(['git', '-C', HERE] + list(a), capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f'git {" ".join(a)} failed: {r.stderr.strip()[:300]}')
    return r.stdout


def strict_json(p):
    def hook(pairs):
        ks = [k for k, _ in pairs]
        if len(ks) != len(set(ks)):
            raise ValueError(f'duplicate keys in {p}')
        return dict(pairs)

    def bad_const(c):
        raise ValueError(f'{c} in {p}')
    return json.loads(open(p).read(), object_pairs_hook=hook, parse_constant=bad_const)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker'); ap.add_argument('--out'); ap.add_argument('--wargv'); ap.add_argument('--job', default='init')
    ap.add_argument('--orig'); ap.add_argument('--base', default='6dd0070fc'); ap.add_argument('--data'); ap.add_argument('--tmp')
    ap.add_argument('--skip-epoch0', action='store_true')
    a = ap.parse_args()
    if a.worker:
        worker(a.worker, pickle.loads(bytes.fromhex(a.wargv)), a.out, a.job)
        return
    import numpy as np
    import pandas as pd
    import torch
    sys.path.insert(0, HERE)
    import mcal
    if not (a.tmp and os.path.isdir(a.tmp)):
        raise SystemExit(f'--tmp {a.tmp}: an existing scratch parent')
    T = tempfile.mkdtemp(prefix='qa27build.', dir=os.path.realpath(a.tmp))
    print(f'scratch: {T}', flush=True)
    # b0: --orig = the base tree, file by file
    top = git('rev-parse', '--show-toplevel').strip()
    pre = os.path.relpath(os.path.dirname(HERE), top)                     # NSMT/nsmt_flif_v1
    base = git('rev-parse', '--verify', a.base + '^{commit}').strip()
    ls = {}
    for ln in subprocess.run(['git', '-C', top, 'ls-tree', '-r', '--full-tree', base, '--', pre + '/'], capture_output=True, text=True,
                             check=True).stdout.splitlines():
        meta, path = ln.split('\t', 1)
        mode, typ, sha = meta.split()
        ls[os.path.relpath(path, pre)] = ('120000' if mode == '120000' else 'file', sha)
    orig = os.path.realpath(a.orig)
    ob = tree_blobs(orig)
    diff = sorted(set(ob) ^ set(ls)) + sorted(k for k in set(ob) & set(ls) if ob[k] != ls[k])
    ok(f'b0 --orig = {a.base} ({base[:12]}) file by file: {len(ls)} files and links, nothing else', not diff, str(diff[:8]))
    old_root = os.path.join(T, 'old')
    shutil.copytree(orig, old_root, symlinks=True)
    ok('b0 the old tree copy = --orig', tree_blobs(old_root) == ob)
    old = os.path.join(old_root, 'classification')
    ch = sorted(os.path.relpath(os.path.join(top, p), os.path.join(top, pre)) for p in
                subprocess.run(['git', '-C', top, 'diff', '--name-only', base, '--', pre + '/'], capture_output=True, text=True,
                               check=True).stdout.split())
    un = sorted(os.path.relpath(os.path.join(top, p), os.path.join(top, pre)) for p in
                subprocess.run(['git', '-C', top, 'ls-files', '--others', '--exclude-standard', '--', pre + '/'], capture_output=True,
                               text=True, check=True).stdout.split())
    print(f'b0 files changed from {a.base} (tracked): {ch}', flush=True)
    print(f'b0 files new (untracked): {un}', flush=True)
    ok('b0 the qa27 changed files differ from the base; the qa27 new files are new', set(QA27_CHANGED) <= set(ch)
       and all(f in un or f in ch for f in QA27_NEW if os.path.exists(os.path.join(top, pre, f))), str(sorted(set(QA27_CHANGED) - set(ch))))
    W = os.path.join(T, 'w'); os.makedirs(W)
    B = 'rd_pop_lif_memd'
    RN_NEW = os.path.join(HERE, 'scripts', 'run_mitbih4.sh')
    RN_OLD = os.path.join(old, 'scripts', 'run_mitbih4.sh')
    conds = {'F0': B, 'M0': B + '_nml', 'U0': B + '_nqu', 'C0': B + '_nmlcal'}
    av = lambda k, tag, runner=RN_NEW: runner_argv(conds[k], a.data, os.path.join(W, 'log', tag), T, runner)
    R = {}
    for k in conds:
        R[k] = run(HERE, av(k, k), os.path.join(W, f'{k}.pt'))
        R[k + 's'] = run(HERE, av(k, k + 's'), os.path.join(W, f'{k}_s.pt'), job='step1')
        if k != 'C0':
            R[k + 'old'] = run(old, av(k, k + 'old', RN_OLD), os.path.join(W, f'{k}_old.pt'))
            R[k + 'sold'] = run(old, av(k, k + 'sold', RN_OLD), os.path.join(W, f'{k}_sold.pt'), job='step1')
    R['C0b'] = run(HERE, av('C0', 'C0b'), os.path.join(W, 'C0b.pt'))
    R['C0g1'] = run(HERE, av('C0', 'C0g1'), os.path.join(W, 'C0g1.pt'), job='step1g1')
    # b1
    for k in ('F0', 'M0', 'U0'):
        n, o = R[k], R[k + 'old']
        part = dict(state=same_map(o['state'], n['state']), groups=o['groups'] == n['groups'], rng=same_rng(o['rng'], n['rng']),
                    flags=o['flags'] == n['flags'], eval=torch.equal(o['ye'], n['ye']), train=torch.equal(o['yt'], n['yt']),
                    loss=o['loss'] == n['loss'], grads=same_map(o['grads'], n['grads']), after=same_map(o['after'], n['after']),
                    no_gain=not any(kk.endswith('cal_gain') for kk in n['state']))
        ok(f'b1 {k}: new = old at make_adamw (state_dict {len(n["state"])} tensors, groups, full RNG, {len(n["flags"])} training flags, '
           f'eval / training output, diagnostic step loss, every gradient tensor, parameters after it)', all(part.values()),
           f"loss {n['loss']:.6f} {[p for p, v in part.items() if not v]}")
    # b3
    for k in ('F0', 'M0', 'U0'):
        n, o = R[k + 's'], R[k + 'sold']
        part = dict(grads=same_map(o['g1'], n['g1']), params=same_map(o['p1'], n['p1']), buffers=same_map(o['b1'], n['b1']),
                    rng=same_rng(o['rng1'], n['rng1']), flags=o['flags1'] == n['flags1'],
                    nonvacuous=any(v is not None and bool((v != 0).any()) for v in n['g1'].values()))
        ok(f'b3 {k}: first real training step new = old ({len(n["g1"])} gradient tensors, parameters and {len(n["b1"])} buffers after '
           f'it, full RNG, training flags)', all(part.values()), str([p for p, v in part.items() if not v]))
    # b4
    tree_top = os.path.join(top, pre)
    added = {os.path.realpath(os.path.join(tree_top, f)) for f in un} | {
        os.path.realpath(os.path.join(top, p)) for p in subprocess.run(['git', '-C', top, 'diff', '--name-only', '--diff-filter=A', base, '--',
                                                                         pre + '/'], capture_output=True, text=True, check=True).stdout.split()}
    mc = os.path.realpath(os.path.join(HERE, 'mcal.py'))
    me = os.path.realpath(os.path.abspath(__file__))
    for k in ('F0s', 'M0s', 'U0s', 'C0s', 'C0g1'):
        m_ = set(R[k]['mods'])
        bad = sorted((m_ & added) - {mc, me})
        calls = R[k].get('mcal_calls')
        want = ['calibrate', 'TrainProbe'] if k.startswith('C0') else []
        ok(f'b4 {k[:2]} ({k}): the training path loads no file added since {a.base} ({len(added)} added files) apart from mcal.py, '
           f'mcal calls {want}', not bad and calls == want, f'{bad[:4]} calls {calls}')
    # b2
    if not a.skip_epoch0:
        for k in ('F0', 'M0'):
            e = run(HERE, av(k, k + 'e0'), os.path.join(W, f'{k}_e0.pt'), job='epoch0')
            suite, want = STORED_E0[k]
            ok(f'b2 {k}: epoch-0 row of the new code = stored {suite} row (6-decimal log)', len(e['rows']) == 2 and e['rows'][1] == want,
               f"{e['rows'][1:]} vs {want}")
    # u1
    jp = [os.path.join(R[k]['log'], 'mcal_calib.json') for k in ('C0', 'C0b')]
    j = [open(p, 'rb').read() for p in jp]
    try:
        J = strict_json(jp[0])
        jok = True
    except ValueError as e:
        J, jok = json.loads(j[0]), False
        print(e)
    ok('u1 M_cal0 twice: mcal_calib.json byte-identical', j[0] == j[1], str(J['gains_hex']))
    # u2
    ok('u2 calibrate() received the training loader dataset', R['C0']['cal_ds_is_train'] is True and R['C0b']['cal_ds_is_train'] is True)
    df = pd.read_csv(os.path.join(a.data, '5class_mitbih_train_7_187.csv'), header=None)
    Xc = df.iloc[:, :-1].to_numpy(dtype=np.float64)
    if np.isnan(Xc).any():
        raise SystemExit('u2: NaN in the training csv (the loader interpolates; recompute not implemented)')
    idx = mcal.cal_indices(len(df))
    xs = torch.tensor(Xc[idx], dtype=torch.float32).unsqueeze(1).numpy()
    ok('u2 calibration samples = training csv rows at cal_indices (sha256), n_train = csv rows',
       mcal._hash(xs) == J['x_sha256'] and J['n_train'] == len(df) == R['C0']['n_train'] and mcal._hash(idx.astype(np.int64)) == J['idx_sha256'],
       f"n_train {J['n_train']} rows {len(df)} labels {J['labels']}")
    # u3
    c, m0 = R['C0'], R['M0']
    gk = sorted(k for k in c['state'] if k.endswith('.cal_gain'))
    base_sd = {k: v for k, v in c['state'].items() if k not in gk}
    gv = {k: float(c['state'][k]) for k in gk}
    ok('u3 M_cal0 initial state = M0 + exactly 3 cal_gain buffers (= json gains, > 1); same groups, full RNG and training flags',
       gk == GAIN_KEYS and same_map(base_sd, m0['state']) and c['groups'] == m0['groups'] and same_rng(c['rng'], m0['rng'])
       and c['flags'] == m0['flags'] and [gv[k] for k in GAIN_KEYS] == [J['gains'][s] for s in ('emb', 'L0', 'L1')]
       and all(v > 1 for v in gv.values()), str(gv))
    # u3w
    ws = json.load(open(os.path.join(HERE, '..', 'forecasting', 'qa27_weight_spec.json')))['M']
    spec = [[k, str(v.dtype), list(v.shape)] for k, v in m0['state'].items()]
    specF = [[k, str(v.dtype), list(v.shape)] for k, v in R['F0']['state'].items()]
    specC = [[k, str(v.dtype), list(v.shape)] for k, v in c['state'].items()]
    ok(f'u3w M0 / F0 initial state keys / dtypes / shapes = qa27_weight_spec.json ({len(ws)} tensors, same order); '
       'M_cal0 = the spec + 3 float32 0-dim gains', spec == ws and specF == ws
       and sorted(map(tuple, (x[:2] + [tuple(x[2])] for x in specC))) == sorted(map(tuple, (x[:2] + [tuple(x[2])] for x in ws + [[g, 'torch.float32', []] for g in GAIN_KEYS]))),
       f'M0 {len(spec)} F0 {len(specF)} M_cal0 {len(specC)}')
    # u4
    ok('u4 M_cal0 with gains 1 = M0 (eval output and training-mode output, bit-identical); with its gains the training-mode output '
       'differs (the eval output at initialisation is all zeros in both, not informative)',
       torch.equal(c['ye_gain1'], m0['ye']) and torch.equal(c['yt_gain1'], m0['yt']) and not torch.equal(c['yt'], m0['yt'])
       and bool((m0['yt'] != 0).any()), f"eval output all zero: {bool((m0['ye'] == 0).all())}; max |yt diff| "
       f"{float((c['yt'] - m0['yt']).abs().max()):.3g}")
    # u4s
    g1, ms, cs = R['C0g1'], R['M0s'], R['C0s']
    part = dict(grads=same_map(g1['g1'], ms['g1']), params=same_map(g1['p1'], ms['p1']),
                buffers=same_map(g1['b1'], ms['b1'], skip=set(GAIN_KEYS)), rng=same_rng(g1['rng1'], ms['rng1']),
                flags=g1['flags1'] == ms['flags1'], gains_in=all(k in g1['b1'] for k in GAIN_KEYS))
    ok('u4s M_cal0 with gains reset to 1 after calibrate (probe on): first real training step = M0 (every gradient tensor, parameter and '
       'non-gain buffer after it, full RNG, training flags)', all(part.values()), str([p for p, v in part.items() if not v]))
    zero = lambda gg: sorted(n for n, v in gg.items() if n.startswith(('encoding_neo.', 'time_block.')) and (v is None or not bool((v != 0).any())))
    ok('u4s M_cal0 with its gains: first real step gradients differ from M0', not same_map(cs['g1'], ms['g1']),
       f'zero-gradient Neocortex tensors at the real first step: M0 {zero(ms["g1"])} | M_cal0 {zero(cs["g1"])}')
    # u5
    fc, mc = R['F0']['site_counts'], R['M0']['site_counts']
    ok('u5 json targets = F0 own per-site spike counts; json uncalibrated = M0 counts',
       all(J['target'][s]['spikes'] == fc[s]['spikes'] and J['target'][s]['elems'] == fc[s]['elems'] for s in J['sites'])
       and all(J['uncalibrated'][s]['spikes'] == mc[s]['spikes'] for s in J['sites']),
       ' '.join(f"{s} F {fc[s]['spikes']} M {mc[s]['spikes']}" for s in J['sites']))
    # u6
    sr, br = J['search'], c['bracket']
    f32 = lambda g: float(np.float32(g)) == g and np.isfinite(g)
    u6 = {s: dict(direct=br[s]['gain'] == sr[s]['spikes'] and br[s]['below'] == sr[s]['spikes_below'],
                  order=sr[s]['spikes'] >= sr[s]['target_spikes'] > sr[s]['spikes_below'],
                  next=sr[s]['gain_below'] == float(np.nextafter(np.float32(J['gains'][s]), np.float32(-np.inf))),
                  excess=sr[s]['excess'] == sr[s]['spikes'] - sr[s]['target_spikes'] >= 0,
                  one=br[s]['one'] == sr[s]['spikes_at_gain_1'] < sr[s]['target_spikes'],
                  gain=f32(J['gains'][s]) and J['gains'][s] > 1 and sr[s]['target_spikes'] == J['target'][s]['spikes'])
          for s in J['sites']}
    u6['emb']['uncal'] = sr['emb']['spikes_at_gain_1'] == J['uncalibrated']['emb']['spikes']
    ok('u6 bisection bracket recomputed directly: spikes(gain) >= target > spikes(nextafter(gain, -inf)); excess; spikes at gain 1; '
       'gains finite float32 > 1', all(all(v.values()) for v in u6.values()),
       ' '.join(f"{s} {sr[s]['spikes_below']} < {sr[s]['target_spikes']} <= {sr[s]['spikes']} (excess {sr[s]['excess']}, at 1: "
                f"{sr[s]['spikes_at_gain_1']}) {[p for p, v in u6[s].items() if not v]}" for s in J['sites']))
    # u7
    zm = sorted(n for n, v in m0['grads'].items() if n.startswith(('encoding_neo.', 'time_block.')) and (v is None or not bool((v != 0).any())))
    zc = sorted(n for n, v in c['grads'].items() if n.startswith(('encoding_neo.', 'time_block.')) and (v is None or not bool((v != 0).any())))
    ok('u7 qa16 diagnostic step: M0 zero-gradient Neocortex tensors = the 4 of qa16; M_cal0 has fewer', zm == QA16_ZERO and len(zc) < len(zm),
       f'M0 {zm} | M_cal0 {zc} | loss M0 {m0["loss"]:.6f} M_cal0 {c["loss"]:.6f}')
    sab = lambda v: float('nan') if v is None else float(v.abs().sum(dtype=torch.float64))
    print('u7 detail (sum |grad|): ' + ' | '.join(f"{n.replace('time_block.', 'tb.')} M0 {sab(m0['grads'][n]):.4g} Mcal {sab(c['grads'][n]):.4g}"
                                             for n in QA16_ZERO + ['encoding_neo.emb_linear.weight', 'data_block.0.ssa.q_bn.weight']
                                             if n in c['grads']), flush=True)
    # u8
    for k in ('F0', 'M0', 'U0', 'C0'):
        rel = os.path.relpath(R[k]['log'], W)
        want = (k in ('M0', 'C0'), k == 'C0')
        ok(f'u8 {k} run folder markers _nomem / _ncal = {want}', ('_nomem' in rel, '_ncal' in rel) == want, rel)
    # u10
    sd0 = dict(c['state'])
    for k in GAIN_KEYS:
        sd0[k] = torch.ones((), dtype=torch.float32)
    run_id = J.get('run', {})
    want_folder = '/'.join(os.path.normpath(c['res_path']).split(os.sep)[-2:])
    head = git('rev-parse', 'HEAD').strip()
    part = dict(strict=jok, seed=run_id.get('seed') == 42 and type(run_id.get('seed')) is int, folder=run_id.get('folder') == want_folder,
                commit=run_id.get('commit') == head, init=run_id.get('init_state_sha256') == mcal.state_sha256(sd0),
                cal=run_id.get('cal_state_sha256') == mcal.state_sha256(c['state']),
                keys=set(run_id) == {'seed', 'folder', 'commit', 'init_state_sha256', 'cal_state_sha256'})
    ok('u10 mcal_calib.json run identity (strict JSON; seed, run folder, commit = HEAD, state hashes before / after the gains)',
       all(part.values()), f"{[p for p, v in part.items() if not v]} folder {run_id.get('folder')} commit {str(run_id.get('commit'))[:12]}")
    # u9 / u11 / u12
    bargv = {k: av(k, 'r' + k) for k in ('F0', 'M0', 'U0')}
    knows = lambda opt: opt in open(os.path.join(HERE, 'config.py')).read()
    cases = [('F0 + neo_mcal (no memoryless)', bargv['F0'] + ['--neo_mcal', '1'], ('neo_mcal',)),
             ('M0 + neo_mcal + late fusion', bargv['M0'] + ['--neo_mcal', '1', '--neo_late_fuse', '1'], ('neo_mcal',)),
             ('M0 + neo_mcal + position table', bargv['M0'] + ['--neo_mcal', '1', '--neo_qpos', '1'], ('neo_mcal',)),
             ('M0 + neo_mcal + membrane-token query', bargv['M0'] + ['--neo_mcal', '1', '--neo_mtq', 'member'], ('neo_mcal', 'neo_mtq')),
             ('U0 + neo_mcal', bargv['U0'] + ['--neo_mcal', '1'], ('neo_mcal',)),
             ('M0 + neo_mcal (= M_cal)', bargv['M0'] + ['--neo_mcal', '1'], None)]
    for opt in ('--neo_key_neo', '--neo_linrec'):
        if knows(f"'{opt}'"):
            cases.append((f'M0 + neo_mcal + {opt} 1', bargv['M0'] + ['--neo_mcal', '1', opt, '1'], ('neo_mcal', 'neo_key_neo', 'neo_linrec')))
        else:
            print(f'u9 {opt}: not an option of this config.py (this tree does not have that stream); case not built', flush=True)
    for i, (nm, avv, by) in enumerate(cases):
        r = run(HERE, avv, os.path.join(W, f'refuse{i}.pt'), job='refuse')
        ok(f'u9 {nm}: ' + ('refused' if by else 'builds'), (r['err'] == 'NotImplementedError') == bool(by)
           and (not by or r['msg'].split(':')[0] in by), str(r))
    cargv = av('C0', 'rC0')
    scases = [('--neo_grad 0.5', ['--neo_grad', '0.5'], ('neo_mcal',)), ('--pop_soma_init 0.25', ['--pop_soma_init', '0.25'], ('neo_mcal',)),
              ('--time_layers 3', ['--time_layers', '3'], ('neo_mcal',)), ('--pop_taus 4,8,16,64', ['--pop_taus', '4,8,16,64'], ('neo_mcal',)),
              ('--neo_tau 4', ['--neo_tau', '4'], ('neo_mcal',))]
    for opt in ('--neo_key_neo', '--neo_linrec'):
        if knows(f"'{opt}'"):                           # refused by the neo_mcal check or by the option's own check (qa29 runs first)
            scases.append((f'{opt} 1', [opt, '1'], ('neo_mcal', opt[2:])))
        else:
            print(f'u11 {opt}: not an option of this config.py (this tree does not have that stream); case not built', flush=True)
    for i, (nm, extra, by) in enumerate(scases):
        r = run(HERE, cargv + extra, os.path.join(W, f'setup{i}.pt'), job='setup')
        ok(f'u11 M_cal + {nm}: stopped (setup check at calibrate, or refused at construction)',
           (r['err'] == 'RuntimeError' and r['msg'].startswith('mcal: not the registered M_cal setup'))
           or (r['err'] == 'NotImplementedError' and r['msg'].split(':')[0] in by), str(r))
    r = run(HERE, cargv, os.path.join(W, 'setup_ok.pt'), job='setup', env=dict(os.environ, QA27_SETUP_OK='1'))
    ok('u11 the registered M_cal command passes check_setup', r['err'] is None, str(r))
    g = run(HERE, cargv, os.path.join(W, 'guard_c.pt'), job='guard')
    gm = run(HERE, bargv['M0'], os.path.join(W, 'guard_m.pt'), job='guard')
    ok('u12 guard: M_cal training-mode forward before calibrate refused, eval-mode forward runs; M0 training-mode forward runs',
       str(g.get('train')).startswith('neo_mcal: training-mode forward before') and g.get('eval') is None and g.get('gains') == GAIN_KEYS
       and gm.get('train') is None and gm.get('eval') is None and gm.get('gains') == [], str(g) + ' | ' + str(gm))
    ok('b0 the old tree copy = --orig after the runs (nothing written into it)', tree_blobs(old_root) == ob
       and tree_blobs(orig) == ob)
    print('MCAL json: ' + json.dumps({s: dict(gain=J['gains'][s], target=J['target'][s]['rate'], achieved=J['achieved'][s]['rate'],
                                              excess=J['search'][s]['excess']) for s in J['sites']}), flush=True)
    print(f'FAILED {len(FAIL)}: {FAIL}' if FAIL else 'ALL PASS', flush=True)
    raise SystemExit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
