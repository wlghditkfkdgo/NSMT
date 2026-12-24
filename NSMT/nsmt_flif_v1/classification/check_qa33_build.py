"""MODI 2026-12-24 (qa33 / E35): fail-closed checks of the qa33 change (config.py / load_model.py / model.py: --attn_causal; train_shd_qa30.py:
T_h 1 / 2 and the causal mask for F and D; the runners: HT / CAUSAL, _nkm / _nkms) on the real training paths, run with the runners'
exact arguments (recorded by the fake python of scripts/check_qa33_cmd.sh, KEEP=1) until the scheduler is built (make_adamw wrapped,
the real one runs; get_scheduler raises). Each case runs in its own process (up to 4 at once on the one visible GPU). The old code =
every top-level .py of this folder AT THE BASE COMMIT; the new tree may differ from it only in the registered training files.
  Input of every case (Codex BV P2): the first 16 samples of the TRAINING split (SHD: data['train'] = the training part of the train
  file; MIT-BIH: the dataset of the train=True loader = 5class_mitbih_train_7_187.csv, indexed 0 .. 15, no shuffling); no test or
  validation sample is used for a check step. 27 jobs (cases), each in its own process: 4 default lines (new tree) + the same 4 in the
  old tree + 12 new lines (T_h 1 / 2 x 8, causal x 2, Km / Kms) + 2 PE=1 lines (part B) + 5 refusals; the number of assertions is
  printed separately (Codex BV P3: the earlier '26 cases' was wrong, 25 then, X_dtag was assigned twice).
  b1  default paths (SHD F / D gate lines, MIT-BIH rd_pop_lif_memd / spkall_lif gate lines): new code = old code (initial state_dict,
      parameter groups, RNG state after make_adamw, eval output on the 16 training samples, one check optimizer step: its loss and every
      parameter after it). A regression check of the default path on the checked inputs, not a full-run equality (= the stage-1 gates)
  b2  T_h 1 / 2 (SHD F / D, MIT-BIH F / D): the same tensors as the T_h 4 twin, every one starts exactly as in it but the hippocampus
      spike neurons' all-ones coefficient buffers '.neuron.b' (length T_h; their names and number are registered per family below),
      the same parameter groups, RNG after make_adamw = the twin's, the same parameter count; model.T_h = T and the hippocampus value
      spikes of the check step have T steps; every gradient of the check step finite
  b3  causal (SHD F / D): the same tensors / start / groups / RNG / count as the twin; every attention block attn_window = -1 (twin 0);
      the attention output (input of attn_lif) = a hand ((q k^T) scale [+ bias] [* lower-triangular band]) v from hooked q / k / v (F:
      q = the q_bn output copied over T_h; D: the q_lif spikes); the twin's = the same without the band; the PE=1 lines (part B, F / D):
      the same with the relative bias table b[j - i]; frame permutation (i) after the check step in training-mode BN (the earlier
      header said 'eval'; it was training-mode BN, Codex BV P3): D (no mask, no bias) gives the same logits up to 1e-4 relative, D +
      mask, D + bias, F, F + mask, F + bias change them (>= 1e-3); (ii) frozen-BN eval with TRAINED weights: the stored qa30 seed-42 SHD
      F_pe0 / D_pe0 best-validation checkpoints (sha256 pinned = qa34) loaded strictly into the models the qa33 twin / causal argv
      build: D keeps its logits, D + mask, F, F + mask change them, the mask changes the logits of the same weights (the same check on
      the one-step model in eval mode is printed as report only: its eval-mode attention is silent, every gap is 0); reload: a new
      model built by LOAD_MODEL from the run's args with the trained state_dict keeps attn_window and gives the same eval logits
  b4  MIT-BIH Km / Kms: the same tensors as F, every one starts exactly as in F, the same groups / RNG / count (1,083,264); k_linear once
      on [B, N, D] = the membrane the query reads, and the q_bn input = the same membrane (compared directly); Km: k_lif not run
      (graded keys); Kms: k_lif once on the T_h = 4 copies, 0 / 1, not silent; F: k_linear on the hippocampus tokens [T_h B, N, D] and
      q_bn on the membrane
  b5  run folders: SHD tag F|D_pe<p>[_ht<T>][_cz]; MIT-BIH _ht<T> with _xaT<T> / _ssaT<T>, _nkm / _nkms with _xaT4; none for the twins
  b6  refusals: MIT-BIH --model neoMixer --attn_causal 1 (loader); train_shd_qa30 stops F --attn_causal 1 with a tag without _cz, D
      --hippo_T 1 with a tag without _ht1, F --attn_causal 1 --ssa_pe 1, M --hippo_T 2
  b8  the modules the training paths load from this folder are base-commit files (none added, none NONTRAIN)
usage (classification folder, one GPU): CUDA_VISIBLE_DEVICES=2 python check_qa33_build.py [--base <sha>] --argv <check_qa33_cmd.sh
       run folder>/argv.txt --tmp <dir> (a new private folder is made under --tmp; nothing is deleted; --base = qa33_reg.BASE_SHA)
"""
import argparse
import concurrent.futures as cf
import glob
import hashlib
import io
import os
import pickle
import random
import re
import shlex
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
FAIL = []
sys.path.insert(0, HERE)
REL = 'NSMT/nsmt_flif_v1/classification/'


NOK = [0]
# b3 frozen-BN eval on trained weights (Codex BV P2): the stored qa30 seed-42 SHD F_pe0 / D_pe0 best-validation checkpoints (the same files
# and sha256 as qa34 / E36 results/flif-v1-qa34/ckpt_sha_precheck.json); loaded strictly into the models the qa33 argv builds (twin and causal)
_QA30 = ('/dev/shm/claude_scratch_29521dc8/wt-qa30run/NSMT/nsmt_flif_v1/classification/log/flif-v1-shd-qa30/SHD/261223/261223+{c}_pe0+seed42+model+'
         'myModel+keep_ratio+0.0+patch_size+1+time_num_layers+2+embed_dim+128+num_heads+8+alpha+0.0+mlp_ratios+1.0+epoch+50+lr+0.001+gating+'
         'attn/seed42_rec0_tau2.0_wmfull_{x}_ts1{n}_f0_wdx/model_state/checkpoint.pth')
TRAINED = {'D': (_QA30.format(c='D', x='ssaT4_nope_nalif', n=''), '72f0269e114858e1ba1929776f96dabe45bee8621687eea806a77f63e5383860'),
           'F': (_QA30.format(c='F', x='neopop_lif-both-a0.5_xaT4_nope_xaquery_ng1_nresms_nalif_psi0.5_nromemd', n='_nlr'),
                 'e02fb02b97c8428b4c595186cea3624649a77bf4ff910b054eb116c79b31a5a9')}
_HB = ['encoding.emb_lif.neuron.b', 'data_block.0.ssa.q_lif.neuron.b', 'data_block.0.ssa.k_lif.neuron.b', 'data_block.0.ssa.v_lif.neuron.b',
       'data_block.0.ssa.attn_lif.neuron.b', 'data_block.0.ssa.proj_linear.lif.neuron.b', 'data_block.0.mlp.fc1.lif.neuron.b',
       'data_block.0.mlp.fc2.lif.neuron.b']
# the registered names of the length-T_h all-ones '.neuron.b' buffers (hippocampus spike neurons; Codex BV P2): D 8, F 7 (no q_lif: the
# direct query reads the Neocortex membrane); the same in SHD and MIT-BIH; no Neocortex (time_block) buffer among them
HIPPO_B = {'shdD': _HB, 'mitbihD': _HB, 'shdF': [b for b in _HB if '.q_lif.' not in b], 'mitbihF': [b for b in _HB if '.q_lif.' not in b]}


def ok(name, cond, msg=''):
    NOK[0] += 1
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
            if k.get('train', a[0] if a else True):
                got['train'] = r[0]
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
    if task == 'mitbih':                                           # Codex BV P2: training split, samples 0 .. 15, no loader shuffling
        ds = got['train'].dataset
        it = [ds[i] for i in range(16)]
        x = torch.stack([torch.as_tensor(t[0]) for t in it]).float().to(dev)
        y = torch.stack([torch.as_tensor(t[1]) for t in it]).to(dev).long().reshape(16)
        train_mode = 'training'
    else:
        ds = got['data']['train']
        it = [ds[i] for i in range(16)]
        x = torch.stack([t[0] for t in it]).float().to(dev)
        y = torch.tensor([t[1] for t in it], dtype=torch.long, device=dev)
        train_mode = 'testing'
    m.eval()
    m.train_mode = 'testing'
    with torch.no_grad():
        functional.reset_net(m)
        ye = m(x)
    ye = ye[0] if isinstance(ye, tuple) else ye
    cap, cnt = {}, {'k_linear': 0, 'k_bn': 0, 'k_lif': 0, 'q_bn': 0, 'q_lif': 0}

    def put(k, v):
        cap[k] = v.detach().clone()

    def h_klin(mod_, i, o):
        put('k_in', i[0]); put('k_lin', o); cnt['k_linear'] += 1

    def h_kbn(mod_, i, o):
        put('kbn', o); cnt['k_bn'] += 1

    def h_klif(mod_, i, o):
        put('k', o); put('klif_in', i[0]); cnt['k_lif'] += 1

    def h_qbn(mod_, i, o):
        put('qbn_in', i[0]); put('qbn', o); cnt['q_bn'] += 1

    def h_qlif(mod_, i, o):
        put('qlif', o); cnt['q_lif'] += 1
    ain = ssa.attn_bn if ssa.attn_bn is not None else ssa.attn_lif
    hs = [ssa.k_linear.register_forward_hook(h_klin), ssa.k_bn.register_forward_hook(h_kbn), ssa.k_lif.register_forward_hook(h_klif),
          ssa.q_bn.register_forward_hook(h_qbn), ssa.v_lif.register_forward_hook(lambda mod_, i, o: put('v', o)),
          ain.register_forward_pre_hook(lambda mod_, i: put('ain', i[0]))]
    if getattr(ssa, 'q_lif', None) is not None:
        hs.append(ssa.q_lif.register_forward_hook(h_qlif))
    if getattr(m, 'time_block', None) is not None:
        hs.append(m.time_block.register_forward_hook(lambda mod_, i, o: put('tb', o if torch.is_tensor(o) else o[0])))
    if ssa.pe:                                                     # the bias table of this forward (before the check step)
        put('rbt', ssa.relative_bias_table); put('rpi', ssa.rel_pos_idx)
    m.train()
    m.train_mode = train_mode
    functional.reset_net(m)
    yo = m(x)
    for h in hs:
        h.remove()
    yo = yo[0] if isinstance(yo, tuple) else yo
    loss = torch.nn.functional.cross_entropy(yo, y)
    rec = {}
    with torch.no_grad():                                          # hand attention: ((q k^T) scale [* band]) v
        v_ = cap['v']
        T = int(v_.shape[0])
        B, N, C = int(v_.shape[1]), int(v_.shape[2]), int(v_.shape[3])
        H = ssa.num_heads
        heads = lambda t: t.reshape(T, B, N, H, C // H).permute(0, 1, 3, 2, 4)
        if getattr(ssa, 'q_direct', False):
            q = cap['qbn'].transpose(-1, -2).unsqueeze(0).expand(T, -1, -1, -1)
        else:
            q = cap['qlif'].reshape(T, B, N, C)
        km = getattr(ssa, 'k_mem', 'none')
        kk = cap['kbn'].transpose(-1, -2).unsqueeze(0).expand(T, -1, -1, -1) if km == 'graded' else cap['k'].reshape(T, B, N, C)
        att = (heads(q) @ heads(kk).transpose(-2, -1)) * ssa.scale
        if ssa.pe:                                                 # b[h, i, j] = table[j - i + N - 1, h]
            rb = torch.stack([torch.stack([cap['rbt'][j - i + N - 1] for j in range(N)]) for i in range(N)])   # [N, N, H]
            att = att + rb.permute(2, 0, 1)[None, None].to(att.dtype)
            rec['rpi_ok'] = bool(torch.equal(cap['rpi'].cpu(), (torch.arange(N)[None, :] - torch.arange(N)[:, None] + N - 1)))
        if int(getattr(ssa, 'attn_window', 0) or 0):
            att = att * torch.tril(torch.ones(N, N, device=att.device, dtype=att.dtype))
        xo = (att @ heads(v_.reshape(T, B, N, C))).transpose(2, 3).reshape(T, B, N, C)
        rec['attn_out'] = xo.cpu()
        rec['pe'] = bool(ssa.pe)
        if 'tb' in cap:
            rec['kv0'] = cap['tb'].transpose(0, 2)[0].cpu()
            qi = cap['qbn_in']                                     # Codex BV P2: the q_bn input = the membrane kv[0] (direct query)
            rec['qbn_in_shape'] = tuple(qi.shape)
            rec['qbn_is_mem'] = bool(qi.dim() == 3 and tuple(qi.transpose(-1, -2).shape) == tuple(rec['kv0'].shape)
                                     and torch.equal(qi.transpose(-1, -2).cpu(), rec['kv0']))
    opt = got['opt']
    opt.zero_grad(set_to_none=True)
    functional.reset_net(m)
    yo = m(x)
    yo = yo[0] if isinstance(yo, tuple) else yo
    loss2 = torch.nn.functional.cross_entropy(yo, y)
    loss2.backward()
    gl = [(nn_, p.grad) for nn_, p in m.named_parameters() if p.requires_grad]
    gfin = (sum(g is not None for _, g in gl), sum(g is None for _, g in gl), all(bool(torch.isfinite(g).all()) for _, g in gl if g is not None))
    opt.step()
    functional.reset_net(m)
    after = {nn_: p.detach().cpu().clone() for nn_, p in m.named_parameters()}
    pg = pge = rl = res_tr = None
    if task == 'shd':        # b3: frame permutation, after the check step, (i) training-mode BN, (ii) frozen-BN eval; reload; no grad
        perm = torch.randperm(x.shape[-1], generator=torch.Generator().manual_seed(0)).to(dev)
        lg = lambda o: o[0] if isinstance(o, tuple) else o
        gap = lambda a_, b_: float((a_ - b_).abs().max() / (1. + b_.abs().max()))
        m.train()
        m.train_mode = train_mode
        with torch.no_grad():
            functional.reset_net(m); z0 = lg(m(x))
            functional.reset_net(m); z0b = lg(m(x))
            functional.reset_net(m); z1 = lg(m(x[..., perm]))
            functional.reset_net(m)
            pg = (gap(z1, z0), float((z0b - z0).abs().max()), float(z0.std()))
            for _ in range(30):                                    # settle the BN running statistics on these samples
                functional.reset_net(m); m(x)
            functional.reset_net(m)
            m.eval(); m.train_mode = 'testing'
            functional.reset_net(m); e0 = lg(m(x))
            functional.reset_net(m); e0b = lg(m(x))
            functional.reset_net(m); e1 = lg(m(x[..., perm]))
            functional.reset_net(m); ez = lg(m(torch.zeros_like(x)))
            functional.reset_net(m)
            pge = (gap(e1, e0), float((e0b - e0).abs().max()), float(e0.std(0).max()), float((e0 - ez).abs().max()), float((e0 - z0).abs().max()))
            m2 = mod.LOAD_MODEL[args.model](args, True).to(dev)    # reload: a new model from the run's args + the trained state_dict
            m2.load_state_dict(m.state_dict())
            m2.eval(); m2.train_mode = 'testing'
            functional.reset_net(m2); e2 = lg(m2(x)); functional.reset_net(m2)
            rl = ([int(getattr(blk.ssa, 'attn_window', 0) or 0) for blk in m2.data_block], float((e2 - e0).abs().max()))
            ck = TRAINED['F' if getattr(args, 'hippo_xattn', False) else 'D']
            if os.path.realpath(tree) == os.path.realpath(HERE) and int(args.hippo_T) == 4 and not int(getattr(args, 'ssa_pe', 0) or 0):
                b_ = open(ck[0], 'rb').read()
                if hashlib.sha256(b_).hexdigest() != ck[1]:
                    raise SystemExit(f'trained checkpoint {ck[0]}: sha256 differs from the pinned value')
                m3 = mod.LOAD_MODEL[args.model](args, True).to(dev)
                m3.load_state_dict(torch.load(io.BytesIO(b_), map_location=dev), strict=True)
                m3.eval(); m3.train_mode = 'testing'
                functional.reset_net(m3); t0 = lg(m3(x))
                functional.reset_net(m3); t0b = lg(m3(x))
                functional.reset_net(m3); t1 = lg(m3(x[..., perm]))
                functional.reset_net(m3)
                res_tr = (gap(t1, t0), float((t0b - t0).abs().max()), float(t0.std(0).max()), t0.cpu(),
                          [int(getattr(blk.ssa, 'attn_window', 0) or 0) for blk in m3.data_block], ck[1][:12])
    res = dict(groups=groups, rng=(got['rng'][0], got['rng'][1].cpu(), got['rng'][2], got['rng'][3]), ye=ye.detach().cpu(),
               cap={k: v.cpu() for k, v in cap.items()}, cnt=cnt, rec=rec, loss=float(loss), loss2=float(loss2), after=after,
               log=str(getattr(args, 'save_log_path', '')), state=got['state0'], pg=pg, pge=pge, rl=rl, tr=res_tr, gfin=gfin, T_h=int(m.T_h),
               windows=[int(getattr(blk.ssa, 'attn_window', 0) or 0) for blk in m.data_block],
               nparam=sum(p.numel() for p in m.parameters() if p.requires_grad), cfg=cfgd, k_mem=getattr(ssa, 'k_mem', 'none'))
    rt, me = os.path.realpath(tree) + os.sep, os.path.realpath(os.path.abspath(__file__))
    fl = [(k_, os.path.realpath(mm_.__file__)) for k_, mm_ in list(sys.modules.items()) if isinstance(getattr(mm_, '__file__', None), str)]
    res['mods'] = sorted({os.path.relpath(p_, rt) for k_, p_ in fl if p_.startswith(rt) and p_ != me})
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
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker'); ap.add_argument('--task'); ap.add_argument('--out'); ap.add_argument('--wargv')
    ap.add_argument('--base'); ap.add_argument('--argv'); ap.add_argument('--tmp')
    a = ap.parse_args()
    if a.worker:
        worker(a.worker, a.task, pickle.loads(bytes.fromhex(a.wargv)), a.out)
        return
    import qa33_reg as R
    a.base = a.base or R.BASE_SHA
    import torch
    top = subprocess.run(['git', '-C', HERE, 'rev-parse', '--show-toplevel'], capture_output=True, text=True, check=True).stdout.strip()
    git = lambda *c: subprocess.run(['git', '-C', top] + list(c), capture_output=True, check=True).stdout
    priv = tempfile.mkdtemp(prefix='qa33build_', dir=os.path.realpath(a.tmp))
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
    reg_train = sorted(p[len(REL):] for p in R.TRAIN_CHANGED if p.startswith(REL) and p.endswith('.py') and '/' not in p[len(REL):])
    reg_non = {p[len(REL):] for p in R.NONTRAIN if p.startswith(REL)}
    ok(f'old tree = the {len(old_py)} top-level .py of {a.base}; the new tree differs from it exactly in the registered training files',
       differ == reg_train and not gone, f'differ {differ}, registered {reg_train}, removed {gone}')
    ok('files only in the new tree are registered non-training files', all(f in reg_non for f in added), f'added {added}')
    L = {}
    for ln in open(a.argv):
        t, rc, n, msg, argv = ln.rstrip('\n').split('|', 4)
        if t.startswith('new:') and argv:
            L[t[4:]] = shlex.split(argv)                           # check_qa33_cmd.sh prints %q-quoted arguments (Codex BV P1-4)
    sd = os.path.dirname(a.argv)
    q1 = [x.strip() for x in open(os.path.join(sd, 'q1.txt')) if x.strip()]
    q2 = [x.strip() for x in open(os.path.join(sd, 'q2.txt')) if x.strip()]

    def find(Q, pre, pat):
        js = [j for j, l in enumerate(Q, 1) if re.search(pat, l) and l.split()[-1] == '42']
        if len(js) != 1:
            raise SystemExit(f'{pat} seed 42 not found once in {pre}')
        return f'{pre}_{js[0]}'
    G = dict(sF=find(q1, 'Q1', r'COND=F EPOCHS=1 '), sD=find(q1, 'Q1', r'COND=D EPOCHS=1 '),
             mF=find(q1, 'Q1', r'COND=rd_pop_lif_memd SUITE='), mD=find(q1, 'Q1', r'COND=spkall_lif SUITE='))
    N2 = dict(sF1=find(q2, 'Q2', r'COND=F HT=1 '), sF2=find(q2, 'Q2', r'COND=F HT=2 '), sD1=find(q2, 'Q2', r'COND=D HT=1 '),
              sD2=find(q2, 'Q2', r'COND=D HT=2 '), sFc=find(q2, 'Q2', r'COND=F CAUSAL=1 '), sDc=find(q2, 'Q2', r'COND=D CAUSAL=1 '),
              mF1=find(q2, 'Q2', r'COND=rd_pop_lif_memd HT=1 '), mF2=find(q2, 'Q2', r'COND=rd_pop_lif_memd HT=2 '),
              mD1=find(q2, 'Q2', r'COND=spkall_lif HT=1 '), mD2=find(q2, 'Q2', r'COND=spkall_lif HT=2 '),
              mKm=find(q2, 'Q2', r'COND=rd_pop_lif_memd_nkm '), mKms=find(q2, 'Q2', r'COND=rd_pop_lif_memd_nkms '),
              sFb=find(q2, 'Q2', r'COND=F PE=1 '), sDb=find(q2, 'Q2', r'COND=D PE=1 '))
    W = os.path.join(priv, 'w'); os.makedirs(W)

    def prep(t, name, task, extra=(), drop=(), sub=None):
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
        if sub:
            argv = [sub.get(x, x) for x in argv]
        return argv + list(extra)
    tk = lambda k: 'mitbih' if k[0] == 'm' else 'shd'
    jobs = {k: (HERE, tk(k), prep(t, k, tk(k))) for k, t in {**G, **N2}.items()}
    jobs.update({f'{k}_old': (old, tk(k), prep(t, f'{k}_old', tk(k))) for k, t in G.items()})
    # b6 refusals
    jobs['X_mix'] = (HERE, 'mitbih', prep(G['mF'], 'X_mix', 'mitbih', ('--model', 'neoMixer', '--attn_causal', '1')))
    jobs['X_ftag'] = (HERE, 'shd', prep(G['sF'], 'X_ftag', 'shd', ('--attn_causal', '1')))
    jobs['X_dtag'] = (HERE, 'shd', [('1' if (i > 0 and v == '4' and L[G['sD']][i] == '--hippo_T') else v)
                                    for i, v in enumerate(prep(G['sD'], 'X_dtag', 'shd'))])
    jobs['X_fpe'] = (HERE, 'shd', [x for x in prep(N2['sFc'], 'X_fpe', 'shd') if True])
    a_fpe = jobs['X_fpe'][2]
    i_ = a_fpe.index('--ssa_pe'); del a_fpe[i_:i_ + 2]
    a_fpe[a_fpe.index('--tag') + 1] = 'F_pe1_cz'
    a_m = prep(G['sF'], 'X_m2', 'shd', ('--neo_memoryless',))
    a_m[a_m.index('--hippo_T') + 1] = '2'
    a_m[a_m.index('--tag') + 1] = 'M_pe0_ht2'
    jobs['X_m2'] = (HERE, 'shd', a_m)
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        fut = {k: ex.submit(run, tr, task, argv, os.path.join(W, f'{k}.pt')) for k, (tr, task, argv) in jobs.items()}
        Rr = {k: f.result() for k, f in fut.items()}
    binary = lambda t: bool(((t == 0) | (t == 1)).all())
    # b1
    for k, TN in (('sF', 'SHD F'), ('sD', 'SHD D'), ('mF', 'MIT-BIH F'), ('mD', 'MIT-BIH D')):
        f, fo = Rr[k], Rr[f'{k}_old']
        ok(f'b1 {TN}: new = old (initial state_dict {len(f["state"])} tensors, groups, RNG, eval output, step loss, parameters after it)',
           list(fo['state']) == list(f['state']) and same_state(fo['state'], f['state']) and fo['groups'] == f['groups']
           and same_rng(fo['rng'], f['rng']) and torch.equal(fo['ye'], f['ye']) and fo['loss'] == f['loss'] and fo['loss2'] == f['loss2']
           and same_state(fo['after'], f['after']) and f['windows'] == [0] * len(f['windows']) and f['T_h'] == 4, f"loss {f['loss']:.6f}")
        ok(f'b8 {TN}: the old tree loads the same modules', fo['mods'] == f['mods'], f"{len(fo['mods'])} / {len(f['mods'])}")
    def fam(f):
        return ('shd' if 'train_shd' in str(f['cfg'].get('save_log_path', '')) or 'SHD' in f['log'] else 'mitbih') + \
               ('F' if f['cfg'].get('hippo_xattn') else 'D')
    for k in ('sF', 'sD', 'mF', 'mD'):
        bk_ = [x for x in Rr[k]['state'] if x.endswith('.neuron.b') and tuple(Rr[k]['state'][x].shape) == (4,)]
        print(f'      {k} ({fam(Rr[k])}): length-4 .neuron.b buffers {len(bk_)}: {bk_}', flush=True)
    def same_start(r, f):
        """the same tensors, every one equal, but the hippocampus spike neurons' fixed coefficient buffers '.neuron.b' (all ones, length
        T_h: 4 in the twin; the Neocortex ones have the token count and are compared); the same groups / RNG after make_adamw / count"""
        ks = list(f['state'])
        bk = [k for k in ks if k.endswith('.neuron.b') and tuple(f['state'][k].shape) == (4,)]
        Tr = int(r['T_h'])
        okb = all(k in r['state'] and tuple(r['state'][k].shape) == (Tr,) and bool((r['state'][k] == 1).all()) and bool((f['state'][k] == 1).all())
                  for k in bk)
        return (list(r['state']) == ks and bk == HIPPO_B.get(fam(f)) and okb and same_state(f['state'], r['state'], [k for k in ks if k not in bk])
                and r['groups'] == f['groups'] and same_rng(r['rng'], f['rng']) and r['nparam'] == f['nparam'])
    # b2
    for k in ('sF1', 'sF2', 'sD1', 'sD2', 'mF1', 'mF2', 'mD1', 'mD2'):
        tw = Rr[k[:2]]
        T = int(k[-1])
        r = Rr[k]
        ok(f'b2 {k}: the same tensors / start (but the length-T_h all-ones .neuron.b buffers) / groups / RNG / count as the T_h 4 twin '
           f'({r["nparam"]:,})', same_start(r, tw))
        ok(f'b2 {k}: model.T_h = {T}; the check-step value spikes have {T} steps (twin 4); no band', r['T_h'] == T and r['cfg'].get('hippo_T') == T
           and int(r['cap']['v'].shape[0]) == T and int(tw['cap']['v'].shape[0]) == 4 and r['windows'] == [0] * len(r['windows']),
           f"v {tuple(r['cap']['v'].shape)}")
    for k in sorted(Rr):
        if 'gfin' in Rr[k]:
            g_ = Rr[k]['gfin']
            ok(f'b2 {k}: every gradient of the check step finite ({g_[0]} with a gradient, {g_[1]} without)', g_[2] and g_[0] > 0, str(g_))
    # b3
    for k in ('sFc', 'sDc'):
        tw, r = Rr[k[:2]], Rr[k]
        ok(f'b3 {k}: the same tensors / start / groups / RNG / count as the twin; attn_window -1 in every block (twin 0)',
           same_start(r, tw) and r['windows'] == [-1] * len(r['windows']) and tw['windows'] == [0] * len(tw['windows'])
           and r['cfg'].get('attn_causal') == 1 and tw['cfg'].get('attn_causal') == 0, str(r['windows']))
    for k in ('sF', 'sD', 'sFc', 'sDc', 'sFb', 'sDb'):
        r = Rr[k]
        ao = r['cap']['ain']
        er = float((r['rec']['attn_out'] - ao).abs().max()) / max(1e-12, float(ao.abs().max()))
        pe_ = k.endswith('b')
        ok(f'b3 {k}: the attention output = a hand ((q k^T) scale{" + b[j - i]" if pe_ else ""}{" * band" if k.endswith("c") else ""}) v '
           f'from the hooked q / k / v', r['rec']['pe'] == pe_ and (not pe_ or r['rec'].get('rpi_ok')) and r['windows'] == ([-1] if k.endswith('c') else [0]) * len(r['windows'])
           and tuple(ao.shape) == tuple(r['rec']['attn_out'].shape) and er < 1e-5, f'max rel err {er:.2e}')
    pgs = {k: Rr[k]['pg'] for k in ('sD', 'sDc', 'sDb', 'sF', 'sFc', 'sFb')}
    ok('b3 frame permutation after the check step (training-mode BN, 16 training samples): repeat = 0, logits not constant; D (no mask, no bias) '
       'keeps its logits (<= 1e-4 relative); D + mask and D + bias change them (>= 1e-3); F, F + mask, F + bias change them',
       all(v[1] == 0. and v[2] > 0. for v in pgs.values()) and pgs['sD'][0] <= 1e-4 and all(pgs[k][0] >= 1e-3 for k in ('sDc', 'sDb', 'sF', 'sFc', 'sFb')),
       ', '.join(f'{k} {v[0]:.2e} (repeat {v[1]:.1e}, std {v[2]:.2e})' for k, v in pgs.items()))
    pge_ = {k: Rr[k]['pge'] for k in ('sD', 'sDc', 'sDb', 'sF', 'sFc', 'sFb')}
    print('      report only: eval after the check step and 30 settling passes (permutation gap, repeat, across-sample std, |x - 0 input|, '
          '|eval - train|): ' + ', '.join(f'{k} ' + ' / '.join(f'{v:.2e}' for v in vv) for k, vv in pge_.items())
          + ' -- every gap 0 even for F and D + mask: the eval-mode attention of a one-step model is silent, so this is not a test; the '
          'frozen-BN eval test below uses trained weights', flush=True)
    tr = {k: Rr[k]['tr'] for k in ('sD', 'sDc', 'sF', 'sFc')}
    ok('b3 frozen-BN eval with the trained qa30 seed-42 weights (sha256 pinned, strict load into the qa33-built twin / causal models; 16 '
       'training samples): repeat = 0, logits vary across samples; D (no mask) keeps its logits under frame permutation (<= 1e-4 relative); '
       'D + mask, F, F + mask change them (>= 1e-3); the causal models attn_window -1; the mask changes the logits of the same weights (>= 1e-3)',
       all(v is not None for v in tr.values()) and all(v[1] == 0. and v[2] > 0. for v in tr.values()) and tr['sD'][0] <= 1e-4
       and all(tr[k][0] >= 1e-3 for k in ('sDc', 'sF', 'sFc')) and tr['sDc'][4] == [-1] * len(tr['sDc'][4]) and tr['sFc'][4] == [-1] * len(tr['sFc'][4])
       and tr['sD'][4] == [0] * len(tr['sD'][4]) and float((tr['sDc'][3] - tr['sD'][3]).abs().max()) >= 1e-3
       and float((tr['sFc'][3] - tr['sF'][3]).abs().max()) >= 1e-3,
       ', '.join(f'{k} {v[0]:.2e} (repeat {v[1]:.1e}, std {v[2]:.2e}, windows {v[4]}, ckpt {v[5]})' for k, v in tr.items() if v is not None)
       + (f"; mask effect D {float((tr['sDc'][3] - tr['sD'][3]).abs().max()):.2e}, F {float((tr['sFc'][3] - tr['sF'][3]).abs().max()):.2e}"
          if all(v is not None for v in tr.values()) else ''))
    for k in ('sF', 'sD', 'sFc', 'sDc', 'sFb', 'sDb'):
        w_, d_ = Rr[k]['rl']
        ok(f'b3 {k} reload: a new LOAD_MODEL model + the trained state_dict keeps attn_window {Rr[k]["windows"][:1]} and the eval logits',
           w_ == Rr[k]['windows'] and d_ <= 1e-6, f'windows {w_}, max abs diff {d_:.1e}')
    # b4
    f = Rr['mF']
    for c in ('mKm', 'mKms'):
        r = Rr[c]
        km = 'graded' if c == 'mKm' else 'lif'
        ok(f'b4 MIT-BIH {c[1:]}: the same tensors / start / groups / RNG as F; parameters 1,083,264; k_mem {km}',
           same_start(r, f) and r['nparam'] == f['nparam'] == 1083264 and r['k_mem'] == km and f['k_mem'] == 'none')
        cp, cn = r['cap'], r['cnt']
        ok(f'b4 MIT-BIH {c[1:]}: k_linear once on [B, N, D] = kv[0] (the membrane the query reads), k_bn once; the q_bn input = the same membrane',
           cn['k_linear'] == 1 and cn['k_bn'] == 1 and 'kv0' in r['rec'] and torch.equal(cp['k_in'], r['rec']['kv0'])
           and r['rec'].get('qbn_is_mem') is True and cn['q_bn'] == 1,
           f"calls {cn}, k_in {tuple(cp['k_in'].shape)}, q_bn in {r['rec'].get('qbn_in_shape')}")
        if c == 'mKm':
            ok('b4 MIT-BIH Km: k_lif not run; graded keys', cn['k_lif'] == 0 and 'k' not in cp and not binary(cp['kbn']), str(cn))
        else:
            ok('b4 MIT-BIH Kms: k_lif once on the T_h = 4 copies; spikes 0 / 1, not silent', cn['k_lif'] == 1 and int(cp['k'].shape[0]) == 4
               and binary(cp['k']) and float(cp['k'].mean()) > 0, f"rate {float(cp['k'].mean()):.4f}")
        ao = cp['ain']
        er = float((r['rec']['attn_out'] - ao).abs().max()) / max(1e-12, float(ao.abs().max()))
        ok(f'b4 MIT-BIH {c[1:]}: the attention output = a hand ((q k^T) scale) v with the registered keys', er < 1e-5, f'{er:.2e}')
    cf_ = f['cnt']
    ok('b4 MIT-BIH F: k_linear on the hippocampus tokens [T_h B, N, D], k_lif once (spike keys); the q_bn input = the membrane kv[0]',
       cf_['k_linear'] == 1 and cf_['k_lif'] == 1 and int(f['cap']['k_in'].shape[0]) == 4 * int(f['rec']['kv0'].shape[0])
       and binary(f['cap']['k']) and f['rec'].get('qbn_is_mem') is True, f"{tuple(f['cap']['k_in'].shape)}, q_bn in {f['rec'].get('qbn_in_shape')}")
    for k in ('sF', 'sF1', 'sF2', 'sFc', 'sFb', 'mF1', 'mF2'):
        ok(f'b4 {k}: the q_bn input = the membrane kv[0] (direct query)', Rr[k]['rec'].get('qbn_is_mem') is True, str(Rr[k]['rec'].get('qbn_in_shape')))
    # b5
    for k, want, no in (('sF', ['+F_pe0+', '_xaT4_'], ['_cz']), ('sD', ['+D_pe0+', '_ssaT4_'], ['_cz']),
                        ('sF1', ['+F_pe0_ht1+', '_xaT1_'], ['_cz']), ('sF2', ['+F_pe0_ht2+', '_xaT2_'], ['_cz']),
                        ('sD1', ['+D_pe0_ht1+', '_ssaT1_'], ['_cz']), ('sD2', ['+D_pe0_ht2+', '_ssaT2_'], ['_cz']),
                        ('sFc', ['+F_pe0_cz+', '_xaT4_', '_cz_'], []), ('sDc', ['+D_pe0_cz+', '_ssaT4_', '_cz_'], [])):
        p = Rr[k]['log']
        tail = p.split('/')[-2]
        ok(f'b5 SHD {k} run folder: {want}, none of {no} in the last folder', all(w in p for w in want) and not any(x in tail for x in no),
           p[-230:])
    for k, want, no in (('mF', ['_xaT4'], ['_ht', '_nkm', '_cz']), ('mD', ['_ssaT4'], ['_ht', '_cz']), ('mF1', ['_ht1', '_xaT1'], ['_nkm', '_cz']),
                        ('mF2', ['_ht2', '_xaT2'], ['_nkm']), ('mD1', ['_ht1', '_ssaT1'], ['_cz']), ('mD2', ['_ht2', '_ssaT2'], ['_cz']),
                        ('mKm', ['_nkm', '_xaT4'], ['_nkms', '_ht']), ('mKms', ['_nkms', '_xaT4'], ['_ht'])):
        p = Rr[k]['log']
        ok(f'b5 MIT-BIH {k} run folder: {want}, none of {no}', all(w in p for w in want) and not any(x in p for x in no), p[-160:])
    # b8
    nontrain = {p_[len(REL):] for p_ in R.NONTRAIN if p_.startswith(REL)}
    for k in list(G) + list(N2):
        md = Rr[k]['mods']
        ok(f'b8 {k}: the {len(md)} modules the training path loads are base-commit files (none added, none NONTRAIN)',
           len(md) >= 5 and all(x in old_py for x in md) and not set(md) & (set(added) | nontrain), ', '.join(md)[:200])
    # b6
    ok('b6 MIT-BIH --model neoMixer --attn_causal 1: refused by the loader', 'refused' in Rr['X_mix'] and 'attn_causal' in Rr['X_mix']['refused'],
       Rr['X_mix'].get('refused', 'NOT REFUSED')[:110])
    for k, what, key in (('X_ftag', 'SHD F --attn_causal 1 with the tag F_pe0', 'tag'), ('X_dtag', 'SHD D --hippo_T 1 with the tag D_pe0', 'tag'),
                         ('X_fpe', 'SHD F --attn_causal 1 with the bias (tag F_pe1_cz)', 'attn_causal'), ('X_m2', 'SHD M --hippo_T 2', 'hippo_T')):
        ok(f'b6 {what}: stopped by train_shd_qa30', 'refused' in Rr[k] and 'STOP' in Rr[k]['refused'] and key in Rr[k]['refused'],
           Rr[k].get('refused', 'NOT REFUSED')[:140])
    print(f'{len(jobs)} jobs (cases), {NOK[0]} assertions', flush=True)
    print(f'FAILED {len(FAIL)}: {FAIL}' if FAIL else 'ALL PASS', flush=True)
    raise SystemExit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
