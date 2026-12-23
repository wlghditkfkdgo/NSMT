"""MODI 2026-12-24 (qa32 / E34): fail-closed checks of the --neo_key_mem change (layers.py / model.py / config.py / load_model.py /
train_shd_qa30.py) on the real training paths: train_shd_qa30.py (SHD) and, for the unchanged default path of the shared model code,
train.py (MIT-BIH F), run with the runners' exact arguments (recorded by the fake python of scripts/check_qa32_cmd.sh) until the
scheduler is built (make_adamw wrapped, the real one runs; get_scheduler raises). Each case runs in its own process (up to 4 at once on
the one visible GPU). The old code = every top-level .py of this folder AT THE BASE COMMIT (git show <base>:...); the new tree may
differ from it only in the registered training files (summarize_qa32_shd.TRAIN_CHANGED) and the registered non-training files.
  b1  F (SHD F, MIT-BIH rd_pop_lif_memd): new code = old code (initial state_dict, parameter groups, RNG state after make_adamw, eval
      output on the first 16 evaluation samples, one check optimizer step on them: its loss and every parameter after it). The check
      step is not the training loop (no scheduler, unweighted CE): a regression check of the default path, not a full-run equality
      (that is the stage-1 reproduction gate)
  b2  Km / Kms: the same tensors as F (names, shapes) and every one starts exactly as in F (no new parameter, buffer or RNG use: k_linear /
      k_bn / k_lif reused); the same parameter groups; RNG state after make_adamw = F's; parameter count 390,144 (= F)
  b3  the key source (training-mode forward of the check step; hooks on the attention block's Neocortex input, k_linear, k_bn, k_lif,
      q_bn, v_lif and the attention output neuron):
      Km / Kms: k_linear runs once on [B, N, D] = kv[0] (the membrane the query reads; the attention block gets the time_block output, =
      F's bit-exact) and k_bn once; its output = BN(k_linear(kv[0])) recomputed on the batch statistics; Km: k_lif is not run, the keys
      are graded; Kms: k_lif runs once on the T_h = 4 copies and its spikes = a hand spikeDE LIF on the k_bn output (tau 2, threshold 1,
      the spikeDE reset, the same current every step), 0 / 1 and not silent; F: k_linear on the hippocampus tokens [T_h B, N, D].
      The query is F's (q_bn of kv[0]) in all three. The attention output (the input of attn_lif) = a hand recomputation
      ((q k^T) scale) v with q = the q_bn output, k = the recomputed keys (Km: graded copies; Kms / F: the k_lif output), v = the v_lif
      output
  b4  check step: k_linear and both Neocortex w_in get a non-zero gradient in F / Km / Kms; the three check-step losses differ
  b5  run folders: _nkm / _nkms exactly for Km / Kms (= summarize_qa32_shd.BASE), none for F
  b6  refusals: Km construction raises NotImplementedError with --neo_memoryless, --neo_late_fuse 1, --neo_qform soma_proj,
      --neo_shuffle, --neo_key_neo 1 and the spike readout (no --neo_readout memd); MIT-BIH --model neoMixer --neo_key_mem graded is
      refused by the loader; train_shd_qa30 stops a Km run with --neo_key_mem none and an F run with --neo_key_mem graded
  b7  the config the run writes (Config after set_args + model_params) = the registered config: summarize_qa32_shd.cfg_problems for Km /
      Kms and the F gate against the same table with neo_key_mem none, 1 epoch; a config judged as the wrong condition is flagged
  b8  the modules the training paths load from this folder are base-commit files (none added, none NONTRAIN); the old tree loads the
      same module set for F
  b9  train_shd_qa30.attention_ops on the first 16 validation samples (initial weights): Km = graded MAC counts (as run = T_h x once,
      <= T_h heads N^2 d, attn_uJ = 4.6 pJ MAC + 0.9 pJ adds), Kms / F = the binary-key addition counts (attn_uJ = 0.9 pJ x adds; 0
      allowed here: the eval-mode hippocampus spikes are silent before training)
  b10 (optional, --smoke_shd <log folder of 1-epoch SHD smoke runs>) the registered re-evaluation recipe: train_shd_qa30.load_selected
      (config.pt rebuild, checkpoint.pth strict) + eval() + train_mode 'testing' reproduces the stored test_probs.npz of Km / Kms; the
      smoke runs' attn_ops.csv pass the judge's attention check (with the key / value firing bounds of neuron_energy.csv) with non-zero
      counts; each smoke run's own hash record (log/run_hashes.sha256, written by the trainer) = its files (judge.run_hashes) and its
      checkpoints carry the fixed key-LIF buffers (judge.check_sd); the MAC count of the smoke rows = the registered one (Codex BQ)
usage (classification folder, one GPU): CUDA_VISIBLE_DEVICES=2 python check_qa32_build.py [--base <sha>] [--smoke_shd <log folder>]
       --argv <check_qa32_cmd.sh run folder>/argv.txt --tmp <dir> (a new private folder is made under --tmp; nothing is deleted;
       --base defaults to summarize_qa32_shd.BASE_SHA)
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
S = None                                                            # the judge: imported in main() only (the parent), so a worker's
#                                                                    module list (b8) holds the training path only
REL = 'NSMT/nsmt_flif_v1/classification/'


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
        ns = np.random.get_state()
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
            got['args'] = args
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
    cap, cnt = {}, {'k_linear': 0, 'k_bn': 0, 'k_lif': 0, 'q_bn': 0}

    def put(k, v):                                                  # every hook returns None (a value would replace the output)
        cap[k] = v.detach().clone()

    def h_klin(mod_, i, o):
        put('k_in', i[0]); put('k_lin', o); cnt['k_linear'] += 1

    def h_kbn(mod_, i, o):
        put('kbn', o); cnt['k_bn'] += 1

    def h_klif(mod_, i, o):
        put('k', o); put('klif_in', i[0]); cnt['k_lif'] += 1

    def h_qbn(mod_, i, o):
        put('qbn_in', i[0]); put('qbn', o); cnt['q_bn'] += 1
    ain = ssa.attn_bn if ssa.attn_bn is not None else ssa.attn_lif
    hs = [m.time_block.register_forward_hook(lambda mod_, i, o: put('tb', o if torch.is_tensor(o) else o[0])),
          m.data_block[0].register_forward_pre_hook(lambda mod_, i: put('mx', i[1])),
          ssa.k_linear.register_forward_hook(h_klin), ssa.k_bn.register_forward_hook(h_kbn), ssa.k_lif.register_forward_hook(h_klif),
          ssa.q_bn.register_forward_hook(h_qbn), ssa.v_lif.register_forward_hook(lambda mod_, i, o: put('v', o)),
          ain.register_forward_pre_hook(lambda mod_, i: put('ain', i[0]))]
    m.train()
    m.train_mode = train_mode
    functional.reset_net(m)
    yo = m(x)
    for h in hs:
        h.remove()
    yo = yo[0] if isinstance(yo, tuple) else yo
    loss = torch.nn.functional.cross_entropy(yo, y)
    rec = {}
    km = getattr(ssa, 'k_mem', 'none')
    if task == 'shd':
        with torch.no_grad():                                       # independent recomputations (no module state touched)
            kv0 = cap['tb'].transpose(0, 2)[0]                     # [B, N, D]: the time_block output [N, B, 1, D] read per token
            T = int(cap['v'].shape[0])                              # (the attention's kv[0], the same at every T_h step)
            rec['kv0'] = kv0.cpu()
            if km != 'none':
                z = ssa.k_linear(kv0)
                zb = torch.nn.functional.batch_norm(z.transpose(-1, -2), None, None, ssa.k_bn.weight, ssa.k_bn.bias, True, 0.0, ssa.k_bn.eps)
                rec['kbn'] = zb.cpu()
                kk = zb.transpose(-1, -2).unsqueeze(0).expand(T, -1, -1, -1) if km == 'graded' else cap['k']
            else:
                kk = cap['k']
            B, N, C = kv0.shape
            H = ssa.num_heads
            heads = lambda t: t.reshape(T, B, N, H, C // H).permute(0, 1, 3, 2, 4)
            q = cap['qbn'].transpose(-1, -2).unsqueeze(0).expand(T, -1, -1, -1)
            att = (heads(q) @ heads(kk).transpose(-2, -1)) * ssa.scale
            xo = (att @ heads(cap['v'])).transpose(2, 3).reshape(T, B, N, C)
            rec['attn_out'] = xo.cpu()
            rec['scale'] = float(ssa.scale)
            rec['pe'] = bool(ssa.pe)
        functional.reset_net(m)
        ao = mod.attention_ops(m, torch.utils.data.Subset(got['data']['val'], list(range(16))), dev, 8)   # b9 (eval mode inside)
        rec['ao'] = ao
        m.train()
        m.train_mode = train_mode
    opt = got['opt']
    opt.zero_grad(set_to_none=True)
    functional.reset_net(m)
    yo = m(x)                                                       # the same check-step forward again (attention_ops ran between)
    yo = yo[0] if isinstance(yo, tuple) else yo
    loss2 = torch.nn.functional.cross_entropy(yo, y)
    loss2.backward()
    grads = {nn_: (None if p.grad is None else p.grad.detach().cpu().clone()) for nn_, p in m.named_parameters()}
    opt.step()
    functional.reset_net(m)
    after = {nn_: p.detach().cpu().clone() for nn_, p in m.named_parameters()}
    res = dict(groups=groups, rng=(got['rng'][0], got['rng'][1].cpu(), got['rng'][2], got['rng'][3]), ye=ye.detach().cpu(),
               cap={k: v.cpu() for k, v in cap.items()}, cnt=cnt, rec=rec, loss=float(loss), loss2=float(loss2), grads=grads, after=after,
               log=str(getattr(args, 'save_log_path', '')), state=got['state0'],
               nparam=sum(p.numel() for p in m.parameters() if p.requires_grad), cfg=cfgd, k_mem=km,
               k_lif_state={k: v.detach().cpu().clone() for k, v in ssa.k_lif.state_dict().items()},
               q_linear_none=ssa.q_linear is None, q_lif_none=ssa.q_lif is None)
    rt, me = os.path.realpath(tree) + os.sep, os.path.realpath(os.path.abspath(__file__))
    fl = [(k_, os.path.realpath(mm_.__file__)) for k_, mm_ in list(sys.modules.items()) if isinstance(getattr(mm_, '__file__', None), str)]
    res['mods'] = sorted({os.path.relpath(p_, rt) for k_, p_ in fl if p_.startswith(rt) and p_ != me})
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
                      kmem=str(getattr(a, 'neo_key_mem', '')),
                      ssa_kmem=str(getattr(model.data_block[0].ssa, 'k_mem', 'none')))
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
    global S
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker'); ap.add_argument('--task'); ap.add_argument('--out'); ap.add_argument('--wargv')
    ap.add_argument('--base'); ap.add_argument('--argv'); ap.add_argument('--tmp')
    ap.add_argument('--smoke_shd', default=None, help='b10: the log folder of 1-epoch SHD smoke runs Km / Kms (optional)')
    ap.add_argument('--reload', default=None)
    a = ap.parse_args()
    if a.reload:
        reload_worker(pickle.loads(bytes.fromhex(a.reload)), a.out)
        return
    if a.worker:
        worker(a.worker, a.task, pickle.loads(bytes.fromhex(a.wargv)), a.out)
        return
    import summarize_qa32_shd as S                                  # TRAIN_CHANGED, NONTRAIN, BASE_SHA, cfg_problems, BASE, tables
    a.base = a.base or S.BASE_SHA
    import torch
    top = subprocess.run(['git', '-C', HERE, 'rev-parse', '--show-toplevel'], capture_output=True, text=True, check=True).stdout.strip()
    git = lambda *c: subprocess.run(['git', '-C', top] + list(c), capture_output=True, check=True).stdout
    priv = tempfile.mkdtemp(prefix='qa32build_', dir=os.path.realpath(a.tmp))
    old = os.path.join(priv, 'old', 'classification')
    os.makedirs(old)
    base_py = [p for p in git('ls-tree', '--name-only', a.base, REL).decode().split() if p.endswith('.py') and '/' not in p[len(REL):]]
    if len(base_py) < 10 or f'{REL}train.py' not in base_py or f'{REL}train_shd_qa30.py' not in base_py:
        raise SystemExit(f'the base commit {a.base} has no classification tree ({len(base_py)} .py files)')
    for p in base_py:
        open(os.path.join(old, p[len(REL):]), 'wb').write(git('show', f'{a.base}:{p}'))
    for d in ('forecasting', 'anomaly_detection'):
        os.symlink(os.path.realpath(os.path.join(HERE, '..', d)), os.path.join(os.path.dirname(old), d))
    os.symlink(os.path.realpath(os.path.join(HERE, 'dataset')), os.path.join(old, 'dataset'))
    new_py = sorted(os.path.basename(f) for f in glob.glob(os.path.join(HERE, '*.py')))
    old_py = sorted(p[len(REL):] for p in base_py)
    differ = sorted(f for f in old_py if f in new_py and open(os.path.join(old, f), 'rb').read() != open(os.path.join(HERE, f), 'rb').read())
    gone = sorted(set(old_py) - set(new_py))
    added = sorted(set(new_py) - set(old_py))
    reg_train = sorted(p[len(REL):] for p in S.TRAIN_CHANGED if p.startswith(REL) and p.endswith('.py') and '/' not in p[len(REL):])
    reg_non = {p[len(REL):] for p in S.NONTRAIN if p.startswith(REL)}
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
    lm = [x.strip() for x in open(os.path.join(sd, 'legacy_m.txt')) if x.strip()]
    if len(q1) != 1 or 'COND=F ' not in q1[0] or 'EPOCHS=1 ' not in q1[0] or q1[0].split()[-1] != '42':
        raise SystemExit('q1 is not the F gate line')
    jm = [j for j, l in enumerate(lm, 1) if re.fullmatch(r'COND=rd_pop_lif_memd SUITE=x bash \S+run_mitbih4\.sh 42', l)]
    if len(jm) != 1:
        raise SystemExit('the hand-written MIT-BIH F line is not found once in legacy_m')

    def find(cond):
        js = [j for j, l in enumerate(q2, 1) if f'COND={cond} ' in l and l.split()[-1] == '42']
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
        for o in drop:
            i = argv.index(o)
            j = i + 1
            while j < len(argv) and not argv[j].startswith('-'):
                j += 1
            del argv[i:j]
        return argv + list(extra)
    SQ = {c: find(c) for c in ('Km', 'Kms')}
    MF = f'LM{jm[0]}'
    jobs = dict(
        sF=(HERE, 'shd', prep('Q1_1', 'sF', 'shd')), sF_old=(old, 'shd', prep('Q1_1', 'sF_old', 'shd')),
        mF=(HERE, 'mitbih', prep(MF, 'mF', 'mitbih')), mF_old=(old, 'mitbih', prep(MF, 'mF_old', 'mitbih')),
        **{f's{c}': (HERE, 'shd', prep(t, f's{c}', 'shd')) for c, t in SQ.items()},
        X_nml=(HERE, 'shd', prep(SQ['Km'], 'X_nml', 'shd', ('--neo_memoryless',))),
        X_lf=(HERE, 'shd', prep(SQ['Km'], 'X_lf', 'shd', ('--neo_late_fuse', '1'))),
        X_qf=(HERE, 'shd', prep(SQ['Kms'], 'X_qf', 'shd', ('--neo_qform', 'soma_proj'))),
        X_shuf=(HERE, 'shd', prep(SQ['Km'], 'X_shuf', 'shd', ('--neo_shuffle',))),
        X_kneo=(HERE, 'shd', prep(SQ['Km'], 'X_kneo', 'shd', ('--neo_key_neo', '1'))),
        X_spk=(HERE, 'shd', prep(SQ['Km'], 'X_spk', 'shd', drop=('--neo_readout',))),
        X_mix=(HERE, 'mitbih', prep(MF, 'X_mix', 'mitbih', ('--model', 'neoMixer', '--neo_key_mem', 'graded'))),
        X_snone=(HERE, 'shd', prep(SQ['Km'], 'X_snone', 'shd', ('--neo_key_mem', 'none'))),
        X_sF=(HERE, 'shd', prep('Q1_1', 'X_sF', 'shd', ('--neo_key_mem', 'graded'))),
    )
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        fut = {k: ex.submit(run, tr, task, argv, os.path.join(W, f'{k}.pt')) for k, (tr, task, argv) in jobs.items()}
        R = {k: f.result() for k, f in fut.items()}
    nz = lambda t: t is not None and float(t.abs().sum()) > 0
    binary = lambda t: bool(((t == 0) | (t == 1)).all())
    # b1
    for p, TN in (('s', 'SHD'), ('m', 'MIT-BIH')):
        f, fo = R[f'{p}F'], R[f'{p}F_old']
        ok(f'b1 {TN} F: new = old (initial state_dict {len(f["state"])} tensors, groups, RNG, eval output, step loss, parameters after it)',
           list(fo['state']) == list(f['state']) and same_state(fo['state'], f['state']) and fo['groups'] == f['groups']
           and same_rng(fo['rng'], f['rng']) and torch.equal(fo['ye'], f['ye']) and fo['loss'] == f['loss'] and fo['loss2'] == f['loss2']
           and same_state(fo['after'], f['after']) and f['k_mem'] == 'none', f"loss {f['loss']:.6f}")
        ok(f'b8 {TN} F: the old tree loads the same modules', fo['mods'] == f['mods'], f"{len(fo['mods'])} / {len(f['mods'])}")
    f = R['sF']
    q = {c: R[f's{c}'] for c in ('Km', 'Kms')}
    # b2
    for c, r in q.items():
        ok(f'b2 SHD {c}: the same tensors as F (names, shapes, dtypes) and every one starts exactly as in F',
           list(r['state']) == list(f['state']) and same_state(f['state'], r['state'])
           and all(r['state'][k].shape == f['state'][k].shape and r['state'][k].dtype == f['state'][k].dtype for k in f['state']),
           f"{len(r['state'])} tensors")
        ok(f'b2 SHD {c}: parameter groups = F\'s; RNG after make_adamw = F\'s; parameters 390,144; k_mem {S.KMEM[c]}; query = F\'s '
           '(q_linear / q_lif removed)', r['groups'] == f['groups'] and same_rng(r['rng'], f['rng']) and r['nparam'] == f['nparam'] == 390144
           and r['k_mem'] == S.KMEM[c] and r['q_linear_none'] and r['q_lif_none'] and f['q_linear_none'] and f['q_lif_none'],
           f"{r['nparam']} / {f['nparam']}")
        ok(f'b2 SHD {c}: the key-LIF buffers = F\'s', set(r['k_lif_state']) == set(f['k_lif_state'])
           and all(torch.equal(r['k_lif_state'][k], f['k_lif_state'][k]) for k in f['k_lif_state']), str(sorted(r['k_lif_state'])))
    # b3
    D = int(f['cap']['tb'].shape[-1])
    for c, r in [('F', f)] + list(q.items()):
        cp, rc, cn = r['cap'], r['rec'], r['cnt']
        ok(f'b3 SHD {c}: the attention block gets the time_block output (= F\'s, bit-exact); the query = q_bn of the membrane kv[0] '
           '[B, N, D], once', torch.equal(cp['mx'], cp['tb']) and torch.equal(cp['tb'], f['cap']['tb']) and cn['q_bn'] == 1
           and torch.equal(cp['qbn_in'], rc['kv0'].transpose(-1, -2)) and rc['kv0'].shape[-1] == D,
           f"tb {tuple(cp['tb'].shape)}, kv0 {tuple(rc['kv0'].shape)}")
        if c == 'F':
            ok('b3 SHD F: k_linear once on the hippocampus tokens [T_h B, N, D], k_lif once (spike keys)',
               cn['k_linear'] == 1 and cn['k_lif'] == 1 and tuple(cp['k_in'].shape) == (4 * rc['kv0'].shape[0], rc['kv0'].shape[1], D)
               and binary(cp['k']), f"k_in {tuple(cp['k_in'].shape)}")
        else:
            ok(f'b3 SHD {c}: k_linear once on [B, N, D] = kv[0] (the membrane the query reads), k_bn once, BN(k_linear(kv[0])) recomputed',
               cn['k_linear'] == 1 and cn['k_bn'] == 1 and torch.equal(cp['k_in'], rc['kv0']) and torch.equal(cp['kbn'], rc['kbn']),
               f"calls {cn}, k_in {tuple(cp['k_in'].shape)}")
        if c == 'Km':
            ok('b3 SHD Km: k_lif is not run; the keys are graded (k_bn output not 0 / 1)', cn['k_lif'] == 0 and 'k' not in cp
               and not binary(cp['kbn']), f"calls {cn}")
        if c == 'Kms':
            Th = int(cp['k'].shape[0])
            zin = rc['kbn'].transpose(-1, -2)
            ok('b3 SHD Kms: k_lif once on the T_h = 4 copies of the k_bn output; spikes 0 / 1, not silent',
               cn['k_lif'] == 1 and Th == 4 and r['cfg'].get('hippo_T') == 4 and binary(cp['k']) and float(cp['k'].mean()) > 0
               and all(torch.equal(cp['klif_in'][t], zin) for t in range(Th)), f"rate {float(cp['k'].mean()):.4f}, shape {tuple(cp['k'].shape)}")
            z = zin.float()                                       # hand spikeDE LIF of k_lif: tau 2, threshold 1, reset 'spikede'
            v, hs_, ss_ = torch.zeros_like(z), [], []
            for _ in range(4):
                dr = (z - v) / 2.0
                look = v + dr
                sp_ = (look - 1.0 >= 0).float()
                hs_.append(look); ss_.append(sp_)
                v = v + (dr - sp_ * 1.0 / 2.0)
            hand, H_ = torch.stack(ss_), torch.stack(hs_)
            mis = hand != cp['k'].float()
            near = bool((H_[mis] - 1.0).abs().max() < 1e-5) if bool(mis.any()) else True
            ok('b3 SHD Kms: the 4-step key spikes = a hand spikeDE LIF on the k_bn output (tau 2, threshold 1, the spikeDE reset, the '
               'same current every step), disagreements only within 1e-5 of the threshold', near and float(mis.float().mean()) < 1e-4,
               f'{int(mis.sum())} of {mis.numel()} differ; spikes per step ' + ' / '.join(f'{float(t.mean()):.4f}' for t in hand))
        ao = cp['ain']
        er = float((rc['attn_out'] - ao).abs().max()) / max(1e-12, float(ao.abs().max()))
        ok(f'b3 SHD {c}: the attention output = a hand ((q k^T) scale) v with the registered keys (no relative bias)',
           not rc['pe'] and tuple(ao.shape) == tuple(rc['attn_out'].shape) and er < 1e-5, f'max rel err {er:.2e}, scale {rc["scale"]:.6f}')
    # b4
    for c, r in [('F', f)] + list(q.items()):
        g = r['grads']
        tw = [k for k in g if k.startswith('time_block.Mem.') and k.endswith('w_in.weight')]
        ok(f'b4 SHD {c} step: k_linear and both Neocortex w_in get a non-zero gradient; the step forward reproduces the check loss',
           nz(g.get('data_block.0.ssa.k_linear.weight')) and len(tw) == 2 and all(nz(g[k]) for k in tw) and r['loss2'] == r['loss'],
           f"|grad k_linear| {float(g['data_block.0.ssa.k_linear.weight'].abs().sum()):.3g}")
    ls = [f['loss']] + [r['loss'] for r in q.values()]
    ok('b4 SHD the three check-step losses (F / Km / Kms) differ', len(set(ls)) == 3, ' / '.join(f'{v:.6f}' for v in ls))
    # b5
    for c, r in [('F', f)] + list(q.items()):
        rel = os.path.basename(os.path.dirname(r['log']))
        tags = re.findall(r'_nkms?(?=_)', rel)
        want = [] if c == 'F' else [{'Km': '_nkm', 'Kms': '_nkms'}[c]]
        extra = c == 'F' or rel == S.BASE[c].format(s='42')
        ok(f'b5 SHD {c} run folder: {want or "no _nkm / _nkms"}' + ('' if c == 'F' else ' (= the judge folder name)'), tags == want and extra, rel)
    # b8
    nontrain = {p_[len(REL):] for p_ in S.NONTRAIN if p_.startswith(REL)}
    for c, r in [('F', f), ('mF', R['mF'])] + list(q.items()):
        md = r['mods']
        ok(f'b8 {c}: the {len(md)} modules the training path loads from this folder are base-commit files (none added, none NONTRAIN)',
           len(md) >= 5 and all(x in old_py for x in md) and not set(md) & (set(added) | nontrain), ', '.join(md))
    # b6
    for k, what in (('X_nml', 'Km + --neo_memoryless'), ('X_lf', 'Km + --neo_late_fuse 1'), ('X_qf', 'Kms + --neo_qform soma_proj'),
                    ('X_shuf', 'Km + --neo_shuffle'), ('X_kneo', 'Km + --neo_key_neo 1'), ('X_spk', 'Km without --neo_readout memd (spike readout)'),
                    ('X_mix', 'MIT-BIH --model neoMixer --neo_key_mem graded')):
        ok(f'b6 {what}: refused at construction (NotImplementedError)', 'refused' in R[k] and 'STOP' not in R[k]['refused'],
           R[k].get('refused', 'NOT REFUSED')[:110])
    for k, what in (('X_snone', 'SHD Km tag with --neo_key_mem none'), ('X_sF', 'SHD F tag with --neo_key_mem graded')):
        ok(f'b6 {what}: stopped by train_shd_qa30.check_model', 'refused' in R[k] and 'key source' in R[k]['refused'],
           R[k].get('refused', 'NOT REFUSED')[:110])
    # b7
    for c in ('Km', 'Kms'):
        pr = S.cfg_problems(q[c]['cfg'], c, '42', None)
        ok(f'b7 SHD {c}: the config = summarize_qa32_shd.cfg_problems (manifest base + delta, the hand table; values and types)', pr == {},
           str(dict(list(pr.items())[:4])))
    pr = S.cfg_problems(q['Km']['cfg'], 'Kms', '42', None)
    ok('b7 SHD the Km config judged as Kms is flagged (neo_key_mem, cond)', 'neo_key_mem' in pr and 'cond' in pr, str(sorted(pr)[:6]))
    cfg = f['cfg']
    want = dict(S.CFG_COMMON, **S.CFG_NEO, neo_key_mem='none', seed=42, cond='F', epoch=1, **S.CFG_DEFAULT)
    pr = {k: (cfg.get(k, '<missing>'), w) for k, w in want.items() if k not in cfg or cfg[k] != w or type(cfg[k]) is not type(w)}
    ok('b7 SHD F (gate): the config = the same table with neo_key_mem none, 1 epoch', pr == {}, str(dict(list(pr.items())[:4])))
    mw = {k: v for k, v in S.manifest()['base'].items() if k != 'epoch'}
    pr = {k: (cfg.get(k, '<missing>'), v) for k, v in mw.items() if k not in cfg or not S.same(cfg[k], v)}
    ok('b7 SHD F (gate): every manifest base key but epoch has the same value and type (the gate run = the registered recipe)', pr == {},
       str(dict(list(pr.items())[:4])))
    # b9
    ak = q['Km']['rec']['ao']
    qk, q0, av = ak.get('qk_mac_per_sample'), ak.get('qk_mac_once_per_sample'), ak.get('av_adds_per_sample')
    ok('b9 SHD Km attention_ops: graded MAC counts, as run = T_h x once <= T_h heads N^2 d, energies 4.6 pJ MAC + 0.9 pJ adds',
       sorted(ak) == sorted(S.AO_HEAD['Km']) and ak['n'] == 16 and abs(qk - 4 * q0) < 1e-6 * qk and 0 < qk <= S.QK_MAX
       and abs(ak['attn_uJ'] - (qk * 4.6e-6 + av * 0.9e-6)) < 1e-9 and abs(ak['attn_uJ_once'] - (q0 * 4.6e-6 + av * 0.9e-6)) < 1e-9,
       str({k: round(v, 3) for k, v in ak.items()}))
    for c in ('Kms', 'F'):
        ak = (q[c] if c in q else f)['rec']['ao']
        ok(f'b9 SHD {c} attention_ops: binary-key addition counts (0 allowed at initialization: the eval-mode hippocampus spikes are '
           'silent before training), attn_uJ = 0.9 pJ x adds', sorted(ak) == sorted(S.AO_HEAD['Kms'])
           and ak['n'] == 16 and 0 <= ak['qk_adds_per_sample'] <= S.QK_MAX and ak['av_adds_per_sample'] >= 0
           and abs(ak['attn_uJ'] - (ak['qk_adds_per_sample'] + ak['av_adds_per_sample']) * 0.9e-6) < 1e-9, str({k: round(v, 3) for k, v in ak.items()}))
    # b10 (optional): strict reload of finished SHD runs = their stored test probabilities
    if a.smoke_shd:
        dirs = {}
        for c in ('Km', 'Kms'):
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
        for c in ('Km', 'Kms'):
            x = rr[c]
            ao_ = S.one_row(os.path.join(dirs[c], 'log', 'attn_ops.csv'), S.AO_HEAD[c], f'smoke {c}')
            ne_ = S.read_csv(os.path.join(dirs[c], 'log', 'neuron_energy.csv'), S.NE_HEAD, f'smoke {c}')
            S.FLAGS.clear()
            at_ = S.attn_check(ao_, c, f'smoke {c}', S.rhos(ne_))
            ok(f'b10 SHD {c} smoke attn_ops.csv (the trainer\'s own file after 1 epoch): the registered header, the judge\'s attention '
               'check with the firing bounds, non-zero counts', not S.FLAGS and all(v > 0 for v in at_.values() if v is not None)
               and (at_['attn_uJ_once'] is None) == (c == 'Kms'), str(at_))
            hs_ = S.run_hashes(dirs[c], f'smoke {c}')
            for f_ in ('checkpoint.pth', 'best+model.pt'):
                S.check_sd(torch.load(os.path.join(dirs[c], 'model_state', f_), map_location='cpu'), c, f'smoke {c}', f_)
            ok(f'b10 SHD {c} smoke: the run\'s own hash record (log/run_hashes.sha256) = its {len(hs_)} files; checkpoints = the registered '
               'signature with the fixed key-LIF buffers', len(hs_) == len(S.RUN_HASH_FILES), str(len(hs_)))
            fr_ = S.one_row(os.path.join(dirs[c], 'log', 'final+result.csv'), S.FR_HEAD, f'smoke {c}')
            ok(f'b10 SHD {c} smoke: MAC count = the registered {S.MAC_REG[c]} M', fr_['MAC_op_M'] == S.MAC_REG[c], fr_['MAC_op_M'])
            ok(f'b10 SHD {c}: load_selected (checkpoint.pth, strict) + eval() + testing mode reproduces the stored test probabilities',
               x['maxdiff'] < 1e-6 and x['argmax_same'] and x['units_same'] and x['y_same'] and x['n'] == 2264
               and x['kmem'] == S.KMEM[c] and x['ssa_kmem'] == S.KMEM[c],
               f"max |dP| {x['maxdiff']:.2e}, argmax same {x['argmax_same']}, n {x['n']}, key {x['kmem']} / {x['ssa_kmem']}")
    else:
        print('b10 not run (no --smoke_shd)', flush=True)
    print(f'FAILED {len(FAIL)}: {FAIL}' if FAIL else 'ALL PASS', flush=True)
    raise SystemExit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
