"""MODI 2026-12-16 (qa18; user request 12-16 items 1 / 1'): fail-closed checks of --step_loss (forecast_wrap.Forecaster.forward_steps,
train_forecast.train_epoch step_loss) on the real ETT code path: train_forecast.main() runs with the runner's exact arguments (recorded by
the fake python of forecasting/scripts/check_qa18_cmd.sh) until the optimizer is built (make_adamw wrapped; get_scheduler stops it).
Each case runs in its own process. The old code = a copy of every top-level .py of this folder with the changed files (forecast_wrap.py,
train_forecast.py) taken from the base commit (--base, default 9565bfd18).
  s1  default path (no --step_loss) of F8 / D8 / F32-S1: new code = old code -- initial state_dict, parameter groups, RNG state after
      make_adamw, the eval output on the first test batch, the loss of one training step (train_epoch on the first training batch) and
      every parameter after it
  s2  --step_loss 1 changes nothing before training: initial state_dict and the RNG state after make_adamw equal the default line's
  s3  training mode, same random state: forward_steps(x).mean(0) = forward(x) (head dropout 0.1 on; one shared mask), for F8 and D8;
      the per-step forecasts are not all equal (the steps differ); forward_steps has T_h = 4 steps
  s4  the step loss of train_epoch (one batch) = the mean over the 4 steps of L1(step forecast, target) recomputed here, and >= the L1 of
      the step mean (Jensen); the returned 'task' = that step-mean L1
  s5  one --step_loss 1 training step changes the parameters (named_parameters(), not the BatchNorm buffers; Codex AC P2-8) differently
      from the default step (the loss differs), and the eval output afterwards still comes from forward() (eval forward of the new code
      = the same function as the old code: s1)
  s6  refusals: forward_steps with the mean head, with a prefix, with the mixer; train_forecast --step_loss 1 --fc_head mean stops
  The plain eval comparisons (s1 / s2 'eval output') run an untrained model with the initial BatchNorm running statistics, which emits
  no hippocampus spikes on real data (qa17 finding, log 2026-12-16 01:17 section 0), so they are kept but are not evidence. The evidence
  is the training-mode comparisons and the BN-calibrated eval comparisons (calib, copied from check_qa17_build.py: a deep copy whose
  running statistics are the plain average of 20 no-gradient training-mode passes on a training batch, own RNG), each with a
  hippocampus input spike count > 0 on the test batch. Limits (Codex AC P2-8): the calibration repeats one training batch 20 times (not 20
  batches); the spike hook covers the hippocampus embedding output of the last 24 tokens only (not the head and not all 66 tokens of
  F32 / S1). The s3 forwards (training mode) run on the model and their BatchNorm / state changes are undone before the training step
  (state_dict restored), so s5 compares one training step from the same state as the default worker.
usage (classification folder, one free GPU): CUDA_VISIBLE_DEVICES=0 python check_qa18_build.py --argv <dir>/argv.txt --tmp <dir>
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
CHANGED = ('forecast_wrap.py', 'train_forecast.py')


def ok(name, cond, msg=''):
    print(('PASS ' if cond else 'FAIL ') + name + (f'  {msg}' if msg else ''), flush=True)
    if not cond:
        FAIL.append(name)


class Stop(Exception):
    pass


def calib(m, xc, xs, dev, n=20):
    """(copied from check_qa17_build.py) eval outputs of a deep copy of m whose BatchNorm running statistics were set by n no-gradient
    training-mode passes on xc (own RNG: the global RNG state and m are untouched), and the hippocampus embedding spike count on each
    input (the last 24 tokens). xc is a training batch, not one of xs."""
    import copy
    import torch
    from spikingjelly.clock_driven import functional
    stash = []
    for o in (m, getattr(m, 'inner', None)):
        for v in (list(vars(o).values()) if o is not None else []):
            if isinstance(getattr(v, 'gen', None), torch.Generator):
                stash.append((v, v.gen)); v.gen = None
    try:
        c = copy.deepcopy(m)
    finally:
        for v, g in stash:
            v.gen = g
    for mm in c.modules():
        if isinstance(mm, torch.nn.modules.batchnorm._BatchNorm):
            mm.reset_running_stats(); mm.momentum = None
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


def worker(tree, argv, out, mode):
    os.chdir(tree)
    sys.path.insert(0, tree)
    import numpy as np
    import torch
    from spikingjelly.clock_driven import functional
    sys.argv = ['train_forecast.py'] + argv
    import train_forecast as mod
    got = {}
    M = mod.make_adamw

    def mwrap(model, *a, **k):
        got['model'] = model
        got['state0'] = {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()}
        o = M(model, *a, **k)
        got['opt'] = o
        got['groups'] = [(sorted(n for n, p in model.named_parameters() if any(p is q for q in g['params'])), g['lr'], g['weight_decay'])
                         for g in o.param_groups]
        got['rng'] = (torch.get_rng_state().clone(), torch.cuda.get_rng_state().clone(), np.random.get_state()[1].copy(),
                      random.getstate())
        raise Stop()
    mod.make_adamw = mwrap
    DP = mod.data_provider
    dls = {}

    def dpwrap(da, flag):
        r = DP(da, flag)
        dls[flag] = r[1]
        return r
    mod.data_provider = dpwrap
    fc_box = {}
    SA = mod.split_args

    def sawrap():
        fc = SA()
        fc_box['fc'] = fc
        return fc
    mod.split_args = sawrap
    try:
        mod.main()
    except Stop:
        pass
    except Exception as e:                                             # refusals (s6)
        pickle.dump({'error': f'{type(e).__name__}: {e}'}, open(out, 'wb'))
        return
    model, opt, fc = got['model'], got['opt'], fc_box['fc']
    dev = next(model.parameters()).device
    res = {'state0': got['state0'], 'groups': got['groups'], 'rng': got['rng'], 'T_h': int(getattr(model.inner, 'T_h', 0))}
    xb, yb = next(iter(dls['test']))[:2]
    model.eval(); model.train_mode = 'testing'; functional.reset_net(model)
    with torch.no_grad():
        res['eval0'] = model(xb.float().to(dev)).cpu()
    functional.reset_net(model)
    xc = next(iter(dls['train']))[0].float().to(dev)                   # before the seeded training step below (both trees alike)
    res['ceval0'], res['cact0'] = calib(model, xc, [xb.float().to(dev)], dev)
    if mode == 'steps':                                                # s3 / s4 (new code only)
        keep = {kk: v.detach().clone() for kk, v in model.state_dict().items()}   # Codex AC P2-8: restored after the s3 forwards
        tr = next(iter(dls['train']))
        x = tr[0].float().to(dev); y = tr[1].float().to(dev)[:, -fc.pred_len:, :]
        model.train(); model.train_mode = 'training'
        st = torch.get_rng_state(); cst = torch.cuda.get_rng_state()
        with torch.no_grad():
            a = model(x)
        functional.reset_net(model)
        torch.set_rng_state(st); torch.cuda.set_rng_state(cst)
        with torch.no_grad():
            ys = model.forward_steps(x)
        functional.reset_net(model)
        res['fwd'] = a.cpu(); res['steps'] = ys.cpu(); res['y'] = y.cpu()
        model.load_state_dict(keep)
        res['restored'] = all(torch.equal(v.cpu(), got['state0'][kk]) for kk, v in model.state_dict().items())
    torch.manual_seed(123); torch.cuda.manual_seed_all(123)
    tr = next(iter(dls['train']))
    r = mod.train_epoch(model, [tr], opt, fc.pred_len, dev, step_loss=bool(getattr(fc, 'step_loss', 0))) \
        if 'step_loss' in mod.train_epoch.__code__.co_varnames else mod.train_epoch(model, [tr], opt, fc.pred_len, dev)
    res['train'] = r
    res['state1'] = {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()}
    res['param1'] = {kk: v.detach().cpu().clone() for kk, v in model.named_parameters()}
    model.eval(); model.train_mode = 'testing'; functional.reset_net(model)
    with torch.no_grad():
        res['eval1'] = model(xb.float().to(dev)).cpu()
    res['ceval1'], res['cact1'] = calib(model, xc, [xb.float().to(dev)], dev)
    pickle.dump(res, open(out, 'wb'))


def run(tree, argv, tmp, tag, mode='plain'):
    out = os.path.join(tmp, f'{tag}.pkl')
    if os.path.exists(out):
        os.remove(out)
    p = subprocess.run([sys.executable, '-B', os.path.abspath(__file__), '--worker', tree, '--out', out, '--mode', mode, '--'] + argv,
                       capture_output=True, text=True)
    if p.returncode != 0 or not os.path.exists(out):
        print(p.stdout[-3000:], p.stderr[-3000:])
        raise SystemExit(f'worker {tag} failed')
    return pickle.load(open(out, 'rb'))


def same_state(a, b):
    import torch
    if a.keys() != b.keys():
        return False, f'keys differ: {sorted(set(a) ^ set(b))[:5]}'
    bad = [k for k in a if not torch.equal(a[k], b[k])]
    return not bad, f'{len(bad)} tensors differ: {bad[:3]}'


def same_rng(a, b):
    import torch
    import numpy as np
    return torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and np.array_equal(a[2], b[2]) and a[3] == b[3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--argv', required=True)
    ap.add_argument('--tmp', required=True)
    ap.add_argument('--base', default='9565bfd18')
    a = ap.parse_args()
    import torch
    lines = {}
    for l in open(a.argv):
        t, rest = l.rstrip('\n').split('|', 1)
        lines[t] = rest.split()[1:]                                    # drop ./train_forecast.py
    for t in ('F8', 'F8s', 'D8', 'D8s', 'F32s1'):
        if t not in lines:
            raise SystemExit(f'STOP: argv line {t} missing')
    os.makedirs(a.tmp, exist_ok=True)
    old = os.path.join(a.tmp, 'old')
    if os.path.exists(old):
        shutil.rmtree(old)
    os.makedirs(old)
    for f in glob.glob(os.path.join(HERE, '*.py')):
        shutil.copy(f, old)
    fl = os.path.join(a.tmp, 'forecasting')                            # train_forecast.py appends <its folder>/../forecasting
    if not os.path.exists(fl):
        os.symlink(os.path.abspath(os.path.join(HERE, '..', 'forecasting')), fl)
    for f in CHANGED:
        src = subprocess.run(['git', 'show', f'{a.base}:NSMT/nsmt_flif_v1/classification/{f}'], cwd=HERE, capture_output=True, text=True)
        if src.returncode != 0:
            raise SystemExit(f'cannot read {f} at {a.base}')
        open(os.path.join(old, f), 'w').write(src.stdout)
    for f in CHANGED:
        ok(f'old copy of {f} differs from the new file', open(os.path.join(old, f)).read() != open(os.path.join(HERE, f)).read())
    # s1
    R = {}
    for t in ('F8', 'D8', 'F32s1'):
        n = run(HERE, lines[t], a.tmp, f'{t}_new'); o = run(old, lines[t], a.tmp, f'{t}_old')
        R[t] = n
        s, why = same_state(n['state0'], o['state0']); ok(f's1 {t}: initial state_dict new = old', s, why)
        ok(f's1 {t}: parameter groups new = old', n['groups'] == o['groups'])
        ok(f's1 {t}: RNG state after make_adamw new = old', same_rng(n['rng'], o['rng']))
        ok(f's1 {t}: eval output new = old', torch.equal(n['eval0'], o['eval0']))
        ok(f's1 {t}: one training step loss new = old', n['train'] == o['train'], f"{n['train']} vs {o['train']}")
        s, why = same_state(n['state1'], o['state1']); ok(f's1 {t}: every tensor after one step new = old', s, why)
        ok(f's1 {t}: eval output after the step new = old', torch.equal(n['eval1'], o['eval1']))
        for k, w in (('0', 'before'), ('1', 'after')):
            ok(f's1 {t}: BN-calibrated eval output {w} the step new = old, with hippocampus input spikes',
               torch.equal(n['ceval' + k][0], o['ceval' + k][0]) and n['cact' + k][0] > 0 and o['cact' + k][0] > 0,
               f"spikes new {n['cact' + k][0]:.0f} old {o['cact' + k][0]:.0f}")
    # s2-s5
    for t, base in (('F8s', 'F8'), ('D8s', 'D8')):
        s_ = run(HERE, lines[t], a.tmp, f'{t}_new', mode='steps')
        b = R[base]
        s, why = same_state(s_['state0'], b['state0']); ok(f's2 {t}: initial state_dict = {base}', s, why)
        ok(f's2 {t}: RNG state after make_adamw = {base}', same_rng(s_['rng'], b['rng']))
        ok(f's2 {t}: eval output before training = {base}', torch.equal(s_['eval0'], b['eval0']))
        ok(f's2 {t}: BN-calibrated eval output before training = {base}, with hippocampus input spikes',
           torch.equal(s_['ceval0'][0], b['ceval0'][0]) and s_['cact0'][0] > 0, f"spikes {s_['cact0'][0]:.0f}")
        ok(f's5 {t}: BN-calibrated eval output after one step differs from {base}', not torch.equal(s_['ceval1'][0], b['ceval1'][0]))
        ys, fw, y = s_['steps'], s_['fwd'], s_['y']
        ok(f's3 {t}: forward_steps has T_h = 4 steps', ys.shape[0] == 4 == s_['T_h'], f'{tuple(ys.shape)} T_h {s_["T_h"]}')
        d = (ys.mean(0) - fw).abs().max().item(); sc = fw.abs().max().item()
        ok(f's3 {t}: step mean = forward() on the same random state (dropout on)', d <= 1e-5 * max(1., sc), f'max |diff| {d:.3e} (scale {sc:.3e})')
        sd = (ys - ys.mean(0, keepdim=True)).abs().max().item()
        ok(f's3 {t}: the step forecasts differ', sd > 1e-6, f'max |step - mean| {sd:.3e}')
        # s4: recompute the loss of the first training batch at the initial weights from the per-step forecasts of the same random state
        l_steps = torch.stack([(ys[k] - y).abs().mean() for k in range(ys.shape[0])]).mean().item()
        l_mean = (ys.mean(0) - y).abs().mean().item()
        ok(f's4 {t}: mean of the per-step L1 >= L1 of the step mean (Jensen)', l_steps >= l_mean - 1e-7, f'{l_steps:.6f} vs {l_mean:.6f}')
        tr = s_['train']
        ok(f"s4 {t}: train_epoch returns loss and task", set(tr) == {'loss', 'task'}, str(tr))
        ok(f"s4 {t}: step loss >= task (step-mean L1)", tr['loss'] >= tr['task'] - 1e-7, str(tr))
        ok(f's3 {t}: the state after the s3 forwards was restored to the initial state_dict', s_['restored'] is True)
        s, why = same_state(s_['param1'], b['param1'])
        ok(f's5 {t}: one step-loss training step changes named_parameters() differently from {base}', not s, why)
    # s4 exact: the train_epoch loss on one batch = the recomputed mean of the per-step L1 under the same seed (separate worker)
    for t in ('F8s', 'D8s'):                                           # Codex AC P2-8: D8s added
        q = run(HERE, lines[t], a.tmp, f'{t}_exact', mode='exact')
        ok(f's4 {t}: train_epoch step loss = recomputed mean of the per-step L1 (same random state)', abs(q['train']['loss'] - q['recomputed']) <= 1e-6,
           f"{q['train']['loss']:.8f} vs {q['recomputed']:.8f}; task {q['train']['task']:.8f} vs {q['recomputed_task']:.8f}")
        ok(f's4 {t}: train_epoch task = recomputed L1 of the step mean', abs(q['train']['task'] - q['recomputed_task']) <= 1e-6)
    # s6 refusals
    bad = list(lines['F8s'])
    i = bad.index('--head_dropout'); del bad[i:i + 2]                  # the mean head refuses head dropout first (forecast_wrap)
    bad += ['--fc_head', 'mean']
    r = run(HERE, bad, a.tmp, 'X_mean', mode='plain')
    ok('s6 --step_loss 1 with --fc_head mean stops', 'error' in r and 'step_loss' in r['error'], str(r.get('error')))
    r = run(HERE, lines['F8s'], a.tmp, 'X_fs', mode='refuse')
    ok('s6 forward_steps refuses the mean head / prefix / mixer kinds', r.get('refused') == 3, str(r))
    print('ALL PASS' if not FAIL else f'FAILED: {len(FAIL)}: {FAIL}')
    sys.exit(0 if not FAIL else 1)


def worker_exact(tree, argv, out):
    """s4: one train_epoch step from the initial weights, its loss recomputed from forward_steps on the same random state."""
    os.chdir(tree)
    sys.path.insert(0, tree)
    import torch
    from spikingjelly.clock_driven import functional
    sys.argv = ['train_forecast.py'] + argv
    import train_forecast as mod
    got = {}
    M = mod.make_adamw

    def mwrap(model, *a, **k):
        got['model'] = model
        got['opt'] = M(model, *a, **k)
        raise Stop()
    mod.make_adamw = mwrap
    DP = mod.data_provider
    dls = {}

    def dpwrap(da, flag):
        r = DP(da, flag)
        dls[flag] = r[1]
        return r
    mod.data_provider = dpwrap
    try:
        mod.main()
    except Stop:
        pass
    model, opt = got['model'], got['opt']
    dev = next(model.parameters()).device
    H = int(argv[argv.index('--pred_len') + 1])
    tr = next(iter(dls['train']))
    x = tr[0].float().to(dev); y = tr[1].float().to(dev)[:, -H:, :]
    torch.manual_seed(7); torch.cuda.manual_seed_all(7)
    model.train(); model.train_mode = 'training'
    with torch.no_grad():
        ys = model.forward_steps(x)
    functional.reset_net(model)
    rec = torch.stack([(ys[k] - y).abs().mean() for k in range(ys.shape[0])]).mean().item()
    rec_t = (ys.mean(0) - y).abs().mean().item()
    torch.manual_seed(7); torch.cuda.manual_seed_all(7)
    r = mod.train_epoch(model, [tr], opt, H, dev, step_loss=True)
    pickle.dump({'train': r, 'recomputed': rec, 'recomputed_task': rec_t}, open(out, 'wb'))


def worker_refuse(tree, argv, out):
    os.chdir(tree)
    sys.path.insert(0, tree)
    import torch
    sys.argv = ['train_forecast.py'] + argv
    import train_forecast as mod
    got = {}
    M = mod.make_adamw

    def mwrap(model, *a, **k):
        got['model'] = model
        raise Stop()
    mod.make_adamw = mwrap
    try:
        mod.main()
    except Stop:
        pass
    m = got['model']
    x = torch.randn(2, int(argv[argv.index('--seq_len') + 1]), 7, device=next(m.parameters()).device)
    n = 0
    for attr, val in (('head_kind', 'mean'), ('prefix_len', 240), ('kind', 'mixer')):
        old = getattr(m, attr)
        setattr(m, attr, val)
        try:
            m.forward_steps(x)
        except NotImplementedError:
            n += 1
        finally:
            setattr(m, attr, old)
    pickle.dump({'refused': n}, open(out, 'wb'))


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--worker':
        tree, out, mode = sys.argv[2], sys.argv[4], sys.argv[6]
        argv = sys.argv[sys.argv.index('--') + 1:]
        if mode == 'exact':
            worker_exact(tree, argv, out)
        elif mode == 'refuse':
            worker_refuse(tree, argv, out)
        else:
            worker(tree, argv, out, mode)
    else:
        main()
