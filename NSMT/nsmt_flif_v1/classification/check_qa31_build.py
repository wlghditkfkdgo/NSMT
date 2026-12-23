"""MODI 2026-12-23 (qa31 / E33): fail-closed checks of the --neo_qform change (neurons.py / layers.py / model.py / config.py /
load_model.py / train_shd_qa30.py) on the real training paths of both tasks: train.py (MIT-BIH) and train_shd_qa30.py (SHD) run with
the runners' exact arguments (recorded by the fake python of scripts/check_qa31_cmd.sh) until the scheduler is built (make_adamw
wrapped, the real one runs; get_scheduler raises). Each case runs in its own process (up to 4 at once on the one visible GPU). The old
code = every top-level .py of this folder AT THE BASE COMMIT (git show <base>:...); the new tree may differ from it only in the
registered training files (summarize_qa31_mitbih.TRAIN_CHANGED) and the registered non-training files.
  b1  F (MIT-BIH rd_pop_lif_memd, SHD F): new code = old code (initial state_dict, parameter groups, RNG state after make_adamw, eval
      output on the first 16 evaluation samples, one check optimizer step on them: its loss and every parameter after it). The check
      step is not the training loop (no scheduler, unweighted CE): a regression check of the default path, not a full-run equality
      (that is the stage-1 reproduction gates)
  b2  Q0 / Q1 / Q2: every tensor F has starts exactly as in F; the only new parameter is data_block.0.ssa.q_linear.weight (Q2: plus
      the query LIF's buffers = a copy of k_lif's); the same parameter groups once q_linear is taken out, q_linear in the weight-decay
      group; RNG state after make_adamw = F's; q_linear starts as trunc_normal std 0.02 (sample std and mean); Q1 and Q2 start
      identical (the same W1); parameter counts (MIT-BIH F 1,083,264, Q0 1,230,720, Q1 = Q2 1,673,088; SHD F 390,144, Q0 406,528,
      Q1 = Q2 455,680)
  b3  the query source (training-mode forward of the check step; hooks on the last Neocortex NeoNeuron's input, the time_block output,
      the attention block's Neocortex input, q_linear, q_bn and q_lif):
      the time_block output of Q0 = F's (bit-exact); for Q1 / Q2 its first D = F's and the rest = an independent recomputation of the
      last layer's 4 branch states (neuron(x, analog='members'), flattened branch-major k D + d), the first D = neuron(x, analog='pre');
      q_linear runs once per forward on [B, N, D] (Q0: the soma membrane) or [B, N, 4 D] (Q1 / Q2: the branch states only, not the
      soma); q_bn once; Q0 / Q1 queries graded (q_lif None, q_bn output = BN(q_linear(input)) recomputed), Q2 queries = an independent
      recomputation q_lif(BN(q_linear(input)) copied to the T_h steps), 0 / 1 and not silent; Q1 and Q2 get the same q_linear input
  b4  check step: q_linear and both Neocortex w_in get a non-zero gradient; the last soma mixing weight gets none in Q1 / Q2 (not on
      the task-loss path: limitation) and a non-zero one in Q0 / F; the four step losses differ
  b5  run folders: _nqf0 / _nqf1 / _nqf2 exactly for Q0 / Q1 / Q2 (SHD: = summarize_qa31_shd.BASE), none for F
  b6  refusals: MIT-BIH construction raises NotImplementedError for --neo_qform with --neo_memoryless, --neo_late_fuse 1,
      --neo_mtq member, the spike readout (no --neo_readout memd) and --model neoMixer; SHD train_shd_qa30 stops a Q1 run without
      --neo_qform and an F run with it
  b7  the config the run writes (Config after set_args + model_params) = the registered config: MIT-BIH summarize_qa31_mitbih.cfg_problems
      (manifest keys exactly) for F (gate), Q0, Q1, Q2; SHD summarize_qa31_shd.cfg_problems for Q0 / Q1 / Q2 and the F gate against the
      same table with neo_qform none, 1 epoch; a config judged as the wrong condition is flagged
  b8  the modules the training paths load from this folder are base-commit files (none added, none NONTRAIN); the old tree loads the
      same module set for F
  b9  (Codex BN P3-3, a hand calculation rather than the same module) the last Neocortex neuron of Q1 / Q2 on a synthetic input
      (6 steps, fixed generator): K = 4, tau 4 / 8 / 16 / 32, branch states = u(t + 1, k) = u + (I_t - u) / tau_k; b3 adds T_h = 4
      explicitly and the Q2 spikes = a hand spikeDE LIF (tau 2, threshold 1, the spikeDE reset) on the q_bn output; b4 adds that the
      last soma gradient of Q1 / Q2 is a zero tensor (not None) and that the AdamW step still moves that weight (decoupled decay);
      b1 / b2 compare the whole NumPy RNG state
  b10 (optional, --smoke_shd <log folder of 1-epoch SHD smoke runs>) the registered re-evaluation recipe (Codex BN P2-10):
      train_shd_qa30.load_selected (config.pt rebuild, checkpoint.pth strict) + eval() + train_mode 'testing' on the first 64 test
      samples reproduces the stored test_probs.npz rows of F / Q0 / Q1 / Q2
usage (classification folder, one GPU): CUDA_VISIBLE_DEVICES=2 python check_qa31_build.py [--base <sha>] [--smoke_shd <log folder>]
       --argv <check_qa31_cmd.sh run folder>/argv.txt --tmp <dir> (a new private folder is made under --tmp; nothing is deleted;
       --base defaults to summarize_qa31_mitbih.BASE_SHA)
"""
import argparse
import concurrent.futures as cf
import glob
import os
import pickle
import random
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
FAIL = []
sys.path.insert(0, HERE)
J = S = None                                                        # the judges: imported in main() only (the parent), so a worker's
#                                                                    module list (b8) holds the training path only
REL = 'NSMT/nsmt_flif_v1/classification/'
QLIN = 'data_block.0.ssa.q_linear.weight'


def ok(name, cond, msg=''):
    print(('PASS ' if cond else 'FAIL ') + name + (f'  {msg}' if msg else ''), flush=True)
    if not cond:
        FAIL.append(name)


class Stop(Exception):
    pass


def worker(tree, task, argv, out):
    os.chdir(tree)
    sys.path.insert(0, tree)
    import numpy as np
    import torch
    from spikingjelly.clock_driven import functional
    script = 'train.py' if task == 'mitbih' else 'train_shd_qa30.py'
    sys.argv = [script] + argv
    mod = __import__(script[:-3])
    got = {}
    M = mod.make_adamw

    def mwrap(model, *a, **k):
        got['model'] = model
        got['state0'] = {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()}
        o = M(model, *a, **k)
        got['opt'] = o
        ns = np.random.get_state()                                # Codex BN P3-3: the whole NumPy state, not only its key array
        got['rng'] = (torch.get_rng_state().clone(), torch.cuda.get_rng_state().clone(), (ns[0], ns[1].copy(), ns[2], ns[3], ns[4]),
                      random.getstate())
        return o

    def swrap(*a, **k):
        raise Stop()
    mod.make_adamw, mod.get_scheduler = mwrap, swrap
    if task == 'mitbih':
        CL = mod.create_loader

        def clwrap(*a, **k):
            r = CL(*a, **k)
            if not k.get('train', a[0] if a else True):
                got['test'] = r[0]
            return r
        mod.create_loader = clwrap
    else:
        SD, CM = mod.shd_data, mod.check_model

        def sdwrap():
            d = SD()
            got['data'] = d
            return d

        def cmwrap(args, model, cond, *a, **k):
            got['args'] = args                                       # the same object main() goes on to fill (model_params ...)
            return CM(args, model, cond, *a, **k)
        mod.shd_data, mod.check_model = sdwrap, cmwrap
    try:
        if task == 'mitbih':
            cfg = mod.parse_arguments()
            args = mod.Config()
            args.set_args(cfg)
            mod.set_random_seed(args.seed)
            got['args'] = args
            mod.train(args)
        else:
            mod.main()
    except Stop:
        pass
    except NotImplementedError as e:
        torch.save(dict(refused=str(e)), out)
        return
    except SystemExit as e:
        if str(e).startswith('STOP'):
            torch.save(dict(refused=str(e)), out)
            return
        raise
    args = got['args']
    cfgd = {k: v for k, v in args.__dict__.items() if not k.startswith('__') and not callable(v)}
    m = got['model']
    dev = next(m.parameters()).device
    ssa = m.data_block[0].ssa
    name = {id(p): n for n, p in m.named_parameters()}
    groups = [(tuple(name[id(p)] for p in g['params']), g['lr'], g['weight_decay']) for g in got['opt'].param_groups]
    if task == 'mitbih':
        b = next(iter(got['test']))
        x, y = b[0][:16].float().to(dev), b[1][:16].to(dev).long().squeeze(-1)
        train_mode = 'training'
    else:
        ds = got['data']['val']
        it = [ds[i] for i in range(16)]
        x = torch.stack([t[0] for t in it]).float().to(dev)
        y = torch.tensor([t[1] for t in it], dtype=torch.long, device=dev)
        train_mode = 'testing'                                       # train_shd_qa30.train_epoch: decoder not run, BN in training mode
    m.eval()
    m.train_mode = 'testing'
    with torch.no_grad():
        functional.reset_net(m)
        ye = m(x)
    ye = ye[0] if isinstance(ye, tuple) else ye
    cap, cnt = {}, {'q_linear': 0, 'q_bn': 0}
    last = m.time_block.Mem[-1].lif

    def put(k, v):                                                  # every hook returns None (a value would replace the output)
        cap[k] = v.detach().clone()

    def h_qbn(mod_, i, o):
        put('qbn_in', i[0]); put('qbn', o); cnt['q_bn'] += 1

    def h_qlin(mod_, i, o):
        put('q_in', i[0]); put('q_lin', o); cnt['q_linear'] += 1
    hs = [m.time_block.register_forward_hook(lambda mod_, i, o: put('tb', o if torch.is_tensor(o) else o[0])),
          m.data_block[0].register_forward_pre_hook(lambda mod_, i: put('mx', i[1])),
          last.register_forward_pre_hook(lambda mod_, i: put('lif_in', i[0])),
          ssa.q_bn.register_forward_hook(h_qbn),
          ssa.k_lif.register_forward_hook(lambda mod_, i, o: put('k', o))]
    if ssa.q_linear is not None:
        hs.append(ssa.q_linear.register_forward_hook(h_qlin))
    if ssa.q_lif is not None:
        hs.append(ssa.q_lif.register_forward_hook(lambda mod_, i, o: put('q', o)))
    m.train()
    m.train_mode = train_mode
    functional.reset_net(m)
    yo = m(x)
    for h in hs:
        h.remove()
    yo = yo[0] if isinstance(yo, tuple) else yo
    loss = torch.nn.functional.cross_entropy(yo, y)
    rec = {}
    with torch.no_grad():                                           # independent recomputations (no module state touched but the
        neu = last.neuron                                           # query LIF, reset before and after)
        xi = cap['lif_in']
        T, B, N1, D = xi.shape
        _, ap = neu(xi.reshape(T, B * N1, D), analog='pre')
        rec['pre'] = ap['analog'].reshape(T, B, N1, D).cpu()
        if type(neu).__name__ == 'PopulationFLIF' and neu.has_soma and not neu.members_fire:
            _, am = neu(xi.reshape(T, B * N1, D), analog='members')     # [T, B N1, D, K] -> branch-major [T, B N1, K D]
            mm = am['analog']
            rec['members_bm'] = mm.permute(0, 1, 3, 2).reshape(T, B, N1, mm.shape[-1] * D).cpu()
            rec['K'] = int(mm.shape[-1])
            gs = torch.Generator().manual_seed(1234)                   # Codex BN P3-3: a small synthetic input for the hand formula
            xs = (0.6 * torch.randn(6, 2, D, generator=gs)).to(xi.device)
            _, asyn = neu(xs, analog='members')
            rec['syn'] = dict(x=xs.cpu(), members=asyn['analog'].cpu(), tau=neu.current_tau().detach().cpu())
        if 'q_in' in cap:
            z = ssa.q_linear(cap['q_in'])
            zb = torch.nn.functional.batch_norm(z.transpose(-1, -2), None, None, ssa.q_bn.weight, ssa.q_bn.bias, True, 0.0,
                                                ssa.q_bn.eps)
            rec['qbn'] = zb.cpu()
            if ssa.q_lif is not None:
                Th = cap['q'].shape[0]
                functional.reset_net(ssa.q_lif)
                rec['q'] = ssa.q_lif(zb.transpose(-1, -2).unsqueeze(0).expand(Th, -1, -1, -1).contiguous()).cpu()
                functional.reset_net(ssa.q_lif)
    opt = got['opt']
    opt.zero_grad(set_to_none=True)
    loss.backward()
    grads = {nn_: (None if p.grad is None else p.grad.detach().cpu().clone()) for nn_, p in m.named_parameters()}
    opt.step()
    functional.reset_net(m)
    after = {nn_: p.detach().cpu().clone() for nn_, p in m.named_parameters()}
    res = dict(groups=groups, rng=(got['rng'][0], got['rng'][1].cpu(), got['rng'][2], got['rng'][3]), ye=ye.detach().cpu(),
               cap={k: v.cpu() for k, v in cap.items()}, cnt=cnt, rec=rec, loss=float(loss), grads=grads, after=after,
               log=str(getattr(args, 'save_log_path', '')), state=got['state0'],
               nparam=sum(p.numel() for p in m.parameters() if p.requires_grad), cfg=cfgd,
               q_form=getattr(ssa, 'q_form', 'none'), q_lif_none=ssa.q_lif is None, q_linear_none=ssa.q_linear is None,
               k_lif_state={k: v.detach().cpu().clone() for k, v in ssa.k_lif.state_dict().items()})
    rt, me = os.path.realpath(tree) + os.sep, os.path.realpath(os.path.abspath(__file__))
    fl = [(k_, os.path.realpath(mm_.__file__)) for k_, mm_ in list(sys.modules.items()) if isinstance(getattr(mm_, '__file__', None), str)]
    res['mods'] = sorted({os.path.relpath(p_, rt) for k_, p_ in fl if p_.startswith(rt) and p_ != me})
    res['self_names'] = sorted(k_ for k_, p_ in fl if p_ == me)
    torch.save(res, out)


def reload_worker(dirs, out):
    """b10: the registered SHD re-evaluation recipe on finished (smoke) runs: load_selected + eval() + train_mode 'testing', then
    rhythm_eval.predict on the official test set, against the run's own test_probs.npz"""
    import numpy as np
    import torch
    os.chdir(HERE)
    import train_shd_qa30 as T
    import rhythm_eval as RE
    data = T.shd_data()
    res = {}
    for c, d in dirs.items():
        model, a = T.load_selected(d, 'cuda')
        model.eval()
        model.train_mode = 'testing'
        P, Y, U = RE.predict(model, data['test'], torch.device('cuda'), bs=32)
        z = np.load(os.path.join(d, 'log', 'test_probs.npz'))
        res[c] = dict(maxdiff=float(np.abs(P - z['P']).max()), argmax_same=bool((P.argmax(1) == z['P'].argmax(1)).all()),
                      units_same=bool(np.array_equal(U, z['units'])), y_same=bool(np.array_equal(Y, z['Y'])), n=int(P.shape[0]),
                      qform=str(getattr(a, 'neo_qform', '')))
    torch.save(res, out)


def run(tree, task, argv, out):
    p = subprocess.run([sys.executable, '-B', os.path.abspath(__file__), '--worker', tree, '--task', task, '--out', out,
                        '--wargv', pickle.dumps(argv).hex()], capture_output=True, text=True)
    if p.returncode != 0 or not os.path.isfile(out):
        print(p.stdout[-3000:], p.stderr[-3000:])
        raise SystemExit(f'worker failed: {tree} {task} {out}')
    import torch
    return torch.load(out)


def same_state(a, b, keys=None):
    import torch
    keys = list(a) if keys is None else keys
    return all(k in a and k in b for k in keys) and all(torch.equal(a[k], b[k]) for k in keys)


def same_rng(a, b):
    import numpy as np
    import torch
    na, nb = a[2], b[2]
    return (torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and len(na) == len(nb) == 5 and na[0] == nb[0]
            and np.array_equal(na[1], nb[1]) and tuple(na[2:]) == tuple(nb[2:]) and a[3] == b[3])


def main():
    global J, S
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker'); ap.add_argument('--task'); ap.add_argument('--out'); ap.add_argument('--wargv')
    ap.add_argument('--base'); ap.add_argument('--argv'); ap.add_argument('--tmp')
    ap.add_argument('--smoke_shd', default=None, help='b10: the log folder of 1-epoch SHD smoke runs F / Q0 / Q1 / Q2 (optional)')
    ap.add_argument('--reload', default=None)
    a = ap.parse_args()
    if a.reload:
        reload_worker(pickle.loads(bytes.fromhex(a.reload)), a.out)
        return
    if a.worker:
        worker(a.worker, a.task, pickle.loads(bytes.fromhex(a.wargv)), a.out)
        return
    import summarize_qa31_mitbih as J                               # TRAIN_CHANGED, NONTRAIN, BASE_SHA, cfg_problems
    import summarize_qa31_shd as S                                  # cfg_problems, BASE, CFG tables
    a.base = a.base or J.BASE_SHA
    import torch
    top = subprocess.run(['git', '-C', HERE, 'rev-parse', '--show-toplevel'], capture_output=True, text=True, check=True).stdout.strip()
    git = lambda *c: subprocess.run(['git', '-C', top] + list(c), capture_output=True, check=True).stdout   # paths from the top
    priv = tempfile.mkdtemp(prefix='qa31build_', dir=os.path.realpath(a.tmp))
    old = os.path.join(priv, 'old', 'classification')
    os.makedirs(old)
    base_py = [p for p in git('ls-tree', '--name-only', a.base, REL).decode().split() if p.endswith('.py') and '/' not in p[len(REL):]]
    if len(base_py) < 10 or f'{REL}train.py' not in base_py or f'{REL}train_shd_qa30.py' not in base_py:
        raise SystemExit(f'the base commit {a.base} has no classification tree ({len(base_py)} .py files)')
    for p in base_py:                                              # the old tree: every top-level .py at the base commit
        open(os.path.join(old, p[len(REL):]), 'wb').write(git('show', f'{a.base}:{p}'))
    for d in ('forecasting', 'anomaly_detection'):
        os.symlink(os.path.realpath(os.path.join(HERE, '..', d)), os.path.join(os.path.dirname(old), d))
    os.symlink(os.path.realpath(os.path.join(HERE, 'dataset')), os.path.join(old, 'dataset'))   # SHD npz (rhythm_data.SHD_NPZ)
    new_py = sorted(os.path.basename(f) for f in glob.glob(os.path.join(HERE, '*.py')))
    old_py = sorted(p[len(REL):] for p in base_py)
    differ = sorted(f for f in old_py if f in new_py and open(os.path.join(old, f), 'rb').read() != open(os.path.join(HERE, f), 'rb').read())
    gone = sorted(set(old_py) - set(new_py))
    added = sorted(set(new_py) - set(old_py))
    reg_train = sorted(p[len(REL):] for p in J.TRAIN_CHANGED if p.startswith(REL) and p.endswith('.py') and '/' not in p[len(REL):])
    reg_non = {p[len(REL):] for p in J.NONTRAIN if p.startswith(REL)}
    ok(f'old tree = the {len(old_py)} top-level .py of {a.base}; the new tree differs from it exactly in the registered training files',
       differ == reg_train and not gone, f'differ {differ}, registered {reg_train}, removed {gone}')
    ok('files only in the new tree are registered non-training files', all(f in reg_non for f in added), f'added {added}')
    L = {}
    for ln in open(a.argv):
        t, rc, n, msg, argv = ln.rstrip('\n').split('|', 4)
        if t.startswith('new:') and argv:
            L[t[4:]] = argv.split()
    sd = os.path.dirname(a.argv)
    q1 = [x.strip() for x in open(os.path.join(sd, 'q1.txt')) if x.strip()]
    q2 = [x.strip() for x in open(os.path.join(sd, 'q2.txt')) if x.strip()]
    if len(q1) != 2 or 'COND=rd_pop_lif_memd ' not in q1[0] or 'COND=F ' not in q1[1] or any(l.split()[-1] != '42' for l in q1):
        raise SystemExit('q1 is not the two F gate lines')

    def find(cond, task):
        r = 'run_mitbih4.sh' if task == 'mitbih' else 'run_shd_qa30.sh'
        js = [j for j, l in enumerate(q2, 1) if f'COND={cond} ' in l and r in l and l.split()[-1] == '42']
        if len(js) != 1:
            raise SystemExit(f'{cond} seed 42 not found once in q2')
        return f'Q2_{js[0]}'
    W = os.path.join(priv, 'w'); os.makedirs(W)

    def prep(t, name, task, extra=(), drop=()):
        argv = list(L[t])
        e = argv.pop(0)
        want = './train.py' if task == 'mitbih' else './train_shd_qa30.py'
        if e != want:
            raise SystemExit(f'{t}: not a {want} call ({e})')
        argv[argv.index('--log_dir') + 1] = os.path.join(W, 'log', name, 'MITBIH' if task == 'mitbih' else 'SHD')
        for o in drop:                                             # drop an option and its values
            i = argv.index(o)
            j = i + 1
            while j < len(argv) and not argv[j].startswith('-'):
                j += 1
            del argv[i:j]
        return argv + list(extra)
    MQ = {c: find(x, 'mitbih') for c, x in (('Q0', J.Q0C), ('Q1', J.Q1C), ('Q2', J.Q2C))}
    SQ = {c: find(c, 'shd') for c in ('Q0', 'Q1', 'Q2')}
    jobs = dict(
        mF=(HERE, 'mitbih', prep('Q1_1', 'mF', 'mitbih')), mF_old=(old, 'mitbih', prep('Q1_1', 'mF_old', 'mitbih')),
        sF=(HERE, 'shd', prep('Q1_2', 'sF', 'shd')), sF_old=(old, 'shd', prep('Q1_2', 'sF_old', 'shd')),
        **{f'm{c}': (HERE, 'mitbih', prep(t, f'm{c}', 'mitbih')) for c, t in MQ.items()},
        **{f's{c}': (HERE, 'shd', prep(t, f's{c}', 'shd')) for c, t in SQ.items()},
        X_nml=(HERE, 'mitbih', prep(MQ['Q1'], 'X_nml', 'mitbih', ('--neo_memoryless',))),
        X_lf=(HERE, 'mitbih', prep(MQ['Q1'], 'X_lf', 'mitbih', ('--neo_late_fuse', '1'))),
        X_mtq=(HERE, 'mitbih', prep(MQ['Q0'], 'X_mtq', 'mitbih', ('--neo_mtq', 'member'))),
        X_spk=(HERE, 'mitbih', prep(MQ['Q1'], 'X_spk', 'mitbih', drop=('--neo_readout',))),
        X_mix=(HERE, 'mitbih', prep(MQ['Q2'], 'X_mix', 'mitbih', ('--model', 'neoMixer'))),
        X_snone=(HERE, 'shd', prep(SQ['Q1'], 'X_snone', 'shd', ('--neo_qform', 'none'))),
        X_sF=(HERE, 'shd', prep('Q1_2', 'X_sF', 'shd', ('--neo_qform', 'branch_proj'))),
    )
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        fut = {k: ex.submit(run, tr, task, argv, os.path.join(W, f'{k}.pt')) for k, (tr, task, argv) in jobs.items()}
        R = {k: f.result() for k, f in fut.items()}
    nz = lambda t: t is not None and float(t.abs().sum()) > 0
    binary = lambda t: bool(((t == 0) | (t == 1)).all())
    PAR = dict(mitbih=dict(F=1083264, Q0=1230720, Q1=1673088, Q2=1673088), shd=dict(F=390144, Q0=406528, Q1=455680, Q2=455680))
    for task, p in (('mitbih', 'm'), ('shd', 's')):
        TN = 'MIT-BIH' if task == 'mitbih' else 'SHD'
        f, fo = R[f'{p}F'], R[f'{p}F_old']
        q = {c: R[f'{p}{c}'] for c in ('Q0', 'Q1', 'Q2')}
        # b1
        ok(f'b1 {TN} F: new = old (initial state_dict {len(f["state"])} tensors, groups, RNG, eval output, step loss, parameters after it)',
           list(fo['state']) == list(f['state']) and same_state(fo['state'], f['state']) and fo['groups'] == f['groups']
           and same_rng(fo['rng'], f['rng']) and torch.equal(fo['ye'], f['ye']) and fo['loss'] == f['loss']
           and same_state(fo['after'], f['after']) and f['q_form'] == 'none' and f['q_linear_none'] and f['q_lif_none'],
           f"loss {f['loss']:.6f}")
        # b2
        for c, r in q.items():
            new = sorted(set(r['state']) - set(f['state']))
            ql = [k for k in new if k.startswith('data_block.0.ssa.q_lif.')]
            want_new = sorted([QLIN] + ql)
            klif = {k[len('data_block.0.ssa.q_lif.'):]: r['state'][k] for k in ql}
            ok(f'b2 {TN} {c}: every F tensor starts as in F; new tensors = q_linear.weight' + (' + the query LIF buffers (= k_lif)' if c == 'Q2' else ''),
               same_state(f['state'], r['state'], list(f['state'])) and new == want_new and (bool(ql) == (c == 'Q2') or not ql)
               and (c != 'Q2' or (set(klif) == set(r['k_lif_state']) and all(torch.equal(klif[k], r['k_lif_state'][k]) for k in klif))),
               f'new {new}')
            gw = [(tuple(n for n in g[0] if n != QLIN), g[1], g[2]) for g in r['groups']]
            gq = [g for g in r['groups'] if QLIN in g[0]]
            ok(f'b2 {TN} {c}: parameter groups = F\'s once q_linear is taken out; q_linear in one weight-decay group; RNG after make_adamw = F\'s',
               gw == f['groups'] and len(gq) == 1 and gq[0][2] > 0 and same_rng(r['rng'], f['rng']), str([(len(g[0]), g[1], g[2]) for g in r['groups']]))
            w = r['state'][QLIN].float()
            D = int(w.shape[0])
            ok(f'b2 {TN} {c}: q_linear {tuple(w.shape)} starts as trunc_normal std 0.02 (sample std, mean)',
               tuple(w.shape) == (D, D if c == 'Q0' else 4 * D) and 0.0195 < float(w.std()) < 0.0205 and abs(float(w.mean())) < 0.001,
               f'std {float(w.std()):.5f} mean {float(w.mean()):.2e}')
        ok(f'b2 {TN} Q1 and Q2 start identical in every shared tensor (the same W1)',
           same_state(q['Q1']['state'], q['Q2']['state'], list(q['Q1']['state'])) and set(q['Q1']['state']) <= set(q['Q2']['state']))
        ok(f'b2 {TN} parameters F / Q0 / Q1 / Q2 = {PAR[task]}',
           dict(F=f['nparam'], **{c: r['nparam'] for c, r in q.items()}) == PAR[task],
           f"{f['nparam']} / {q['Q0']['nparam']} / {q['Q1']['nparam']} / {q['Q2']['nparam']}")
        # b3
        D = int(f['cap']['tb'].shape[-1])
        ok(f'b3 {TN} F: time_block output = the recomputed soma membrane before reset (neuron(x, analog=pre))',
           torch.equal(f['cap']['tb'], f['rec']['pre']), str(tuple(f['cap']['tb'].shape)))
        for c, r in q.items():
            cp, rc, tb = r['cap'], r['rec'], r['cap']['tb']
            if c == 'Q0':
                ok(f'b3 {TN} Q0: time_block output = F\'s (bit-exact)', torch.equal(tb, f['cap']['tb']), str(tuple(tb.shape)))
                src = tb.transpose(0, 2)[0]
            else:
                K = rc.get('K')
                ok(f'b3 {TN} {c}: time_block output [.., (1 + K) D] = [F\'s soma membrane ; recomputed branch states, branch-major]',
                   K == 4 and tb.shape[-1] == 5 * D and torch.equal(tb[..., :D], f['cap']['tb']) and torch.equal(tb[..., :D], rc['pre'])
                   and torch.equal(tb[..., D:], rc['members_bm']), f'{tuple(tb.shape)} K {K}')
                src = tb.transpose(0, 2)[0][..., D:]
            ok(f'b3 {TN} {c}: the attention block gets the time_block output; q_linear runs once on {tuple(src.shape)} = '
               + ('the soma membrane' if c == 'Q0' else 'the branch states only'),
               torch.equal(cp['mx'], tb) and r['cnt']['q_linear'] == 1 and r['cnt']['q_bn'] == 1 and torch.equal(cp['q_in'], src)
               and cp['q_in'].shape[-1] == (D if c == 'Q0' else 4 * D), f"calls {r['cnt']}, q_in {tuple(cp['q_in'].shape)}")
            ok(f'b3 {TN} {c}: q_bn output = BN(q_linear(input)) recomputed on the batch statistics', torch.equal(cp['qbn'], rc['qbn']))
            if c == 'Q2':
                ok(f'b3 {TN} Q2: queries = the recomputation q_lif(BN(q_linear(input)) copied to the T_h steps), 0 / 1, not silent',
                   not r['q_lif_none'] and torch.equal(cp['q'], rc['q']) and binary(cp['q']) and float(cp['q'].mean()) > 0,
                   f"rate {float(cp['q'].mean()):.4f}, shape {tuple(cp['q'].shape)}")
                Th = int(cp['q'].shape[0])
                ok(f'b3 {TN} Q2: T_h = 4 explicitly (query steps, config hippo_T, the key spikes)', Th == 4 and r['cfg'].get('hippo_T') == 4
                   and int(cp['k'].shape[0]) == 4, f"q {tuple(cp['q'].shape)}, k {tuple(cp['k'].shape)}, hippo_T {r['cfg'].get('hippo_T')}")
                z = rc['qbn'].transpose(-1, -2).float()               # [B, N, D]; hand spikeDE LIF of q_lif (a copy of k_lif):
                v, hs_, ss_ = torch.zeros_like(z), [], []             # tau 2, threshold 1, reset 'spikede' (-theta s / tau inside F)
                for _ in range(4):
                    dr = (z - v) / 2.0
                    look = v + dr
                    sp_ = (look - 1.0 >= 0).float()                     # ArcTanSpike forward: x >= 0
                    hs_.append(look); ss_.append(sp_)
                    v = v + (dr - sp_ * 1.0 / 2.0)
                hand, H_ = torch.stack(ss_), torch.stack(hs_)
                mis = hand != cp['q'].float()
                near = bool((H_[mis] - 1.0).abs().max() < 1e-5) if bool(mis.any()) else True
                ok(f'b3 {TN} Q2: the 4-step query spikes = a hand spikeDE LIF on the q_bn output (tau 2, threshold 1, the spikeDE '
                   'reset, the same current every step), disagreements only within 1e-5 of the threshold',
                   near and float(mis.float().mean()) < 1e-4,
                   f'{int(mis.sum())} of {mis.numel()} differ; spikes per step ' + ' / '.join(f'{float(t.mean()):.4f}' for t in hand))
            else:
                ok(f'b3 {TN} {c}: graded query (no query LIF; q_bn output not 0 / 1)', r['q_lif_none'] and not binary(cp['qbn']))
        ok(f'b3 {TN} Q1 and Q2 get the same q_linear input', torch.equal(q['Q1']['cap']['q_in'], q['Q2']['cap']['q_in']))
        # b4
        soma = sorted(k for k in f['grads'] if re.fullmatch(r'time_block\.Mem\.\d+\.lif\.neuron\.soma\.weight', k))
        lsoma = soma[-1] if soma else None
        for c, r in [('F', f)] + list(q.items()):
            g = r['grads']
            tw = [k for k in g if k.startswith('time_block.Mem.') and k.endswith('w_in.weight')]
            dead = c in ('Q1', 'Q2')
            ok(f'b4 {TN} {c} step: ' + ('q_linear and ' if c != 'F' else '') + f'both Neocortex w_in get a gradient; the last soma '
               f'weight ({lsoma}) gets {"none (not on the task-loss path)" if dead else "one"}',
               len(soma) == 2 and (c == 'F' or nz(g.get(QLIN))) and len(tw) == 2 and all(nz(g[k]) for k in tw)
               and (not nz(g[lsoma])) == dead,
               f"|grad soma| {0. if g[lsoma] is None else float(g[lsoma].abs().sum()):.3g}")
            if dead:                                              # Codex BN P3-2: a zero tensor (not None); AdamW weight decay moves it
                b0, b1_ = r['state'][lsoma].float(), r['after'][lsoma].float()
                ok(f'b4 {TN} {c}: the last soma gradient is a zero tensor (not None) and the AdamW step only shrinks the weight '
                   '(decoupled weight decay)', g[lsoma] is not None and float(g[lsoma].abs().sum()) == 0 and not torch.equal(b0, b1_)
                   and bool((b1_.abs() <= b0.abs()).all()), f'mean {float(b0.mean()):.7f} -> {float(b1_.mean()):.7f}')
        ls = [f['loss']] + [r['loss'] for r in q.values()]
        ok(f'b4 {TN} the four check-step losses differ', len(set(ls)) == 4, ' / '.join(f'{v:.6f}' for v in ls))
        # b9 (Codex BN P3-3): the branch states of the last Neocortex neuron on a synthetic input = the hand formula
        for c, r in q.items():
            sy = r['rec'].get('syn')
            if c == 'Q0' or sy is None:
                continue
            x_, mb, tau = sy['x'].double(), sy['members'].double(), sy['tau'].double()
            K = mb.shape[-1]
            u = torch.zeros(x_.shape[1], x_.shape[2], K, dtype=torch.float64)
            hand = []
            for t in range(x_.shape[0]):
                u = u + (x_[t].unsqueeze(-1) - u) / tau             # Euler LIF without reset: u(t+1, k) = u + (I_t - u) / tau_k
                hand.append(u)
            err = float((torch.stack(hand) - mb).abs().max())
            tv = sorted({round(float(v_), 6) for v_ in tau.reshape(-1)})
            ok(f'b9 {TN} {c}: K = 4 branches with tau 4 / 8 / 16 / 32; the branch states on a synthetic input = the hand formula '
               'u(t + 1, k) = u + (I_t - u) / tau_k (holding token t)', K == 4 and tv == [4.0, 8.0, 16.0, 32.0] and err < 1e-5,
               f'K {K}, tau {tv}, max |err| {err:.2e}')
        # b5
        for c, r in [('F', f)] + list(q.items()):
            rel = os.path.basename(os.path.dirname(r['log']))
            tags = re.findall(r'_nqf\d', rel)
            want = [] if c == 'F' else [f'_nqf{c[1]}']
            extra = True if (task == 'mitbih' or c == 'F') else (rel == S.BASE[c].format(s='42'))
            ok(f'b5 {TN} {c} run folder: {want or "no _nqf"}' + (' (= the SHD judge folder name)' if task == 'shd' and c != 'F' else ''),
               tags == want and extra, rel)
        # b8
        nontrain = {p_[len(REL):] for p_ in J.NONTRAIN if p_.startswith(REL)}
        for c, r in [('F', f)] + list(q.items()):
            md = r['mods']
            ok(f'b8 {TN} {c}: the {len(md)} modules the training path loads from this folder are base-commit files (none added, none NONTRAIN)',
               len(md) >= 5 and all(x in old_py for x in md) and not set(md) & (set(added) | nontrain), ', '.join(md))
        ok(f'b8 {TN} F: the old tree loads the same modules', fo['mods'] == f['mods'], f"{len(fo['mods'])} / {len(f['mods'])}")
    # b6
    for k, what in (('X_nml', 'MIT-BIH Q1 + --neo_memoryless'), ('X_lf', 'MIT-BIH Q1 + --neo_late_fuse 1'),
                    ('X_mtq', 'MIT-BIH Q0 + --neo_mtq member'), ('X_spk', 'MIT-BIH Q1 without --neo_readout memd (spike readout)'),
                    ('X_mix', 'MIT-BIH Q2 + --model neoMixer')):
        ok(f'b6 {what}: refused at construction (NotImplementedError)', 'refused' in R[k] and 'STOP' not in R[k]['refused'],
           R[k].get('refused', 'NOT REFUSED')[:100])
    for k, what in (('X_snone', 'SHD Q1 tag with --neo_qform none'), ('X_sF', 'SHD F tag with --neo_qform branch_proj')):
        ok(f'b6 {what}: stopped by train_shd_qa30.check_model', 'refused' in R[k] and 'query readout' in R[k]['refused'],
           R[k].get('refused', 'NOT REFUSED')[:100])
    # b7
    for c, cond in (('F', J.POP), ('Q0', J.Q0C), ('Q1', J.Q1C), ('Q2', J.Q2C)):
        r = R[f'm{c}']
        cfg = r['cfg']
        d = dict(dir=cfg.get('save_result_path', ''), params=str(r['nparam']))
        pr = J.cfg_problems(cfg, d, J.sp(cond), '42')
        ok(f'b7 MIT-BIH {c}: the config the run writes = the registered config (manifest keys exactly, base + delta, run keys)',
           pr == {}, str(dict(list(pr.items())[:4])))
    r = R['mF']
    pr = J.cfg_problems(r['cfg'], dict(dir=r['cfg'].get('save_result_path', ''), params=str(r['nparam'])), J.sp(J.Q1C), '42')
    ok('b7 MIT-BIH the F config judged as Q1 is flagged (neo_qform, model_params)', 'neo_qform' in pr and 'model_params' in pr, str(sorted(pr)[:6]))
    for c in ('Q0', 'Q1', 'Q2'):
        pr = S.cfg_problems(R[f's{c}']['cfg'], c, '42', None)
        ok(f'b7 SHD {c}: the config = summarize_qa31_shd.cfg_problems (values and types)', pr == {}, str(dict(list(pr.items())[:4])))
    pr = S.cfg_problems(R['sQ0']['cfg'], 'Q1', '42', None)
    ok('b7 SHD the Q0 config judged as Q1 is flagged (neo_qform, cond)', 'neo_qform' in pr and 'cond' in pr, str(sorted(pr)[:6]))
    cfg = R['sF']['cfg']
    want = dict(S.CFG_COMMON, **S.CFG_NEO, neo_qform='none', seed=42, cond='F', epoch=1, **S.CFG_DEFAULT)
    pr = {k: (cfg.get(k, '<missing>'), w) for k, w in want.items() if k not in cfg or cfg[k] != w or type(cfg[k]) is not type(w)}
    ok('b7 SHD F (gate): the config = the same table with neo_qform none, 1 epoch', pr == {}, str(dict(list(pr.items())[:4])))
    # b10 (optional): strict reload of finished SHD runs = their stored test probabilities
    if a.smoke_shd:
        dirs = {}
        for c in ('F', 'Q0', 'Q1', 'Q2'):
            g_ = glob.glob(os.path.join(a.smoke_shd, 'SHD', '*', f'*+{c}_pe0+seed42+*', 'seed42_*'))
            if len(g_) != 1:
                raise SystemExit(f'b10: {len(g_)} smoke folders for {c}')
            dirs[c] = g_[0]
        out = os.path.join(W, 'reload.pt')
        p_ = subprocess.run([sys.executable, '-B', os.path.abspath(__file__), '--reload', pickle.dumps(dirs).hex(), '--out', out],
                            capture_output=True, text=True)
        if p_.returncode != 0 or not os.path.isfile(out):
            print(p_.stdout[-3000:], p_.stderr[-3000:])
            raise SystemExit('b10 reload worker failed')
        rr = torch.load(out)
        for c in ('F', 'Q0', 'Q1', 'Q2'):
            x = rr[c]
            ok(f'b10 SHD {c}: load_selected (checkpoint.pth, strict) + eval() + testing mode reproduces the stored test probabilities',
               x['maxdiff'] < 1e-6 and x['argmax_same'] and x['units_same'] and x['y_same'] and x['n'] == 2264
               and x['qform'] == dict(F='none', Q0='soma_proj', Q1='branch_proj', Q2='branch_proj_lif')[c],
               f"max |dP| {x['maxdiff']:.2e}, argmax same {x['argmax_same']}, n {x['n']}, qform {x['qform']}")
    else:
        print('b10 not run (no --smoke_shd)', flush=True)
    print(f'FAILED {len(FAIL)}: {FAIL}' if FAIL else 'ALL PASS', flush=True)
    raise SystemExit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
