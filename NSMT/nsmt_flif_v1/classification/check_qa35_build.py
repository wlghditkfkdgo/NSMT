"""MODI 2026-12-24 (qa35 / E37, dendrite proposal stage 2; to be pre-registered in docs/MODI_PROJECT_LOG.md): fail-closed checks of the
--neo_dend change (neurons.py DendriteLIF / layers.py dend_proj / model.py / config.py / load_model.py / train_shd_qa30.py / the two
runners) on the real training paths: train.py (MIT-BIH) and train_shd_qa30.py (SHD), run with the runners' exact arguments (recorded here
through a fake python, RES / LOG in the private folder) until the scheduler is built (make_adamw wrapped, the real one runs;
get_scheduler raises). Each case runs in its own process (up to 4 at once on the one visible GPU). The old code = every top-level .py of
this folder AT THE BASE COMMIT (git show <base>:...); the new tree may differ from it only in the registered training files
(summarize_qa35_shd.TRAIN_CHANGED) and the registered non-training files.
  u1  DendriteLIF = K separate neurons.LIFNeuron(D, tau_k, reset) on the branch currents (CPU, T 11 and 100, reset 'subtract' and
      'spikede'): spikes and pre-reset membranes (LIFNeuron analog 'pre') bitwise in float32 and float64; the input gradient of a random
      loss on both within 1e-6 x max|g| (float32) and 1e-12 x max|g| (float64): LIFNeuron recomputes the pre-reset membrane for its
      analog output, so its backward sums the same terms in another order (a first run asked for bitwise gradients and failed at
      2.4e-7 .. 3.6e-7 absolute in float32; forward outputs were bitwise equal)
  b1  default path, new code = old code (initial state_dict, parameter groups, RNG state after make_adamw, eval output on the first 16
      training samples, one check optimizer step on them: its loss and every parameter after it): SHD F / Q1 / D / Km and MIT-BIH
      rd_pop_lif_memd / rd_pop_lif_memd_q1, each with the qa33 defaults of the base (attn_causal 0, T_h 4 = HT unset, no attention
      band; no --attn_causal and --hippo_T 4 in the runner line); and the 14 qa33 registered new lines of the base commit f543121da
      (SHD F / D with HT=1, HT=2, CAUSAL=1, PE=1; MIT-BIH rd_pop_lif_memd and spkall_lif with HT=1 and HT=2, rd_pop_lif_memd_nkm /
      _nkms) and the qa33 MIT-BIH D4 gate line (spkall_lif, T_h 4; Codex BX2-14), each with its attn_causal / T_h / band. Both trees
      run the argv of the current runner (that the base runner gives the same argv for every qa33 line is the command check's k0b / k0c).
      A regression check of these representative paths (initial state, one step), not a full-run equality (that is the gate)
  b2  S2 / S2q against Q1 of the same task and seed (Q1 = the qa31 branch-state query; the soma kept): every tensor both hold with the
      same shape starts equal (q_linear included: built with the CPU RNG forked, as Q1's); the tensors only Q1 holds are exactly the
      population-neuron tensors of the three sites; only S2 holds the three DendriteLIF tau buffers (4 / 8 / 16 / 32); the layer BNs are
      BatchNorm1d(4D) starting at weight 1 / bias 0 / running mean 0 / running var 1 (= Q1's BatchNorm1d(D) start, per branch); RNG after
      make_adamw = Q1's = F's; parameter groups = Q1's without the soma mixing weights; parameter count = Q1's (SHD 455,680 / used
      366,080; MIT-BIH 1,673,088); S2q's query-LIF buffers = the key LIF's
  b3  the S2 / S2q forward (training mode of the check step; hooks): the embedding current emb_bn(emb_linear(token)) reaches the 4
      branches unchanged; each site's spikes / pre-reset membranes = 4 separate LIFNeuron(D, tau_k, subtract) on its currents (bitwise);
      layer i: w_in reads the previous site's spikes, BN = per-branch batch statistics (recomputed), the current = previous current +
      BN output (membrane shortcut per branch); the attention block gets [N, B, 1, 4D] = the last site's pre-reset membranes branch-major
      (index k D + d); q_linear runs once on [B, N, 4D] = those membranes, q_bn once on its output; S2: the query = the q_bn output copied to the
      T_h = 4 steps (graded, no query LIF); S2q: q_lif runs once on the copies and = a hand spikeDE LIF (tau 2, threshold 1); the attention
      output = a hand ((q k^T) scale) v (keys and values 0 / 1, no relative bias)
  b4  check step: w_in of both layers, both layer BNs, q_linear, emb_linear get a non-zero gradient in S2 / S2q; the step forward
      reproduces the check loss; the check-step losses of F / Q1 / S2 / S2q differ
  b5  run folders: _ndg / _ndl exactly for S2 / S2q (= the judges' folder names), none for F / Q1
  b6  refusals: S2 with --neo_memoryless, --neo_late_fuse 1, --neo_qform branch_proj, --neo_key_mem graded, --neo_shuffle, --neo_linrec 1,
      the spike readout (no --neo_readout memd), --neo_neuron lif; MIT-BIH --model neoMixer --neo_dend graded is refused by the loader;
      train_shd_qa30 stops an S2 run with --neo_dend none; an F line with --neo_dend graded is refused by the loader (its --neo_linrec 1)
      and, with --neo_linrec removed, stopped by train_shd_qa30.check_model; Codex BX2-14 / BX2-16 (each with its reason fixed): S2 with
      --attn_causal 1 refused by the model (MIT-BIH; SHD with the _cz tag), the SHD tag rule (S2 / F with --attn_causal 1 or F with
      --hippo_T 2 and a tag without _cz / _ht2), SHD S2 with --hippo_T 2 and the _ht2 tag stopped by check_model (T_h 1 / 2 for F and D only)
  b7  the config the run writes (Config after set_args + model_params) = the registered config (summarize_qa35_shd.cfg_problems for SHD
      S2 / S2q; summarize_qa35_mitbih.expect_cfg / manifest base for MIT-BIH S2 / S2q); a config judged as the wrong condition is flagged
  b8  the modules the training paths load from this folder are base-commit files (none added, none NONTRAIN)
  b9  train_shd_qa30.attention_ops on 16 training samples (initial weights): S2 / S2q = binary-key addition counts (header = F's; 0 at
      initialization, the keys are silent)
  b10 (optional, --smoke_shd <log folder of 1-epoch SHD smoke runs>) train_shd_qa30.load_selected (config.pt rebuild, checkpoint.pth
      strict) + eval() + 'testing' reproduces the stored test_probs.npz of S2 / S2q; the smoke runs' own hash records = their files;
      attention_ops on the smoke weights and 16 training samples gives non-zero counts (the non-zero fixture of b9)
Data (Codex BX-19): every loss / step / forward of b1 - b9 uses the first 16 TRAINING samples (MIT-BIH: the training file in dataset order;
SHD: the speaker-held-out training split); the 4th run before this change (109 PASS) used the first 16 MIT-BIH test and SHD validation
samples for them (no result of the registered runs is affected: no weights are kept; disclosed in the registration entry). b10 evaluates
the smoke runs on the SHD test set as the judge does (the registered re-evaluation recipe).
Environment (Codex BX2-07): every runner variable of qa35_efficiency.RUNNER_ENV (HT, CAUSAL, PE, ...) is removed before a runner call
unless the case sets it.
usage (classification folder, one GPU): CUDA_VISIBLE_DEVICES=2 python check_qa35_build.py --tmp <dir> [--base <sha>] [--smoke_shd <dir>]
       (DATA = the MIT-BIH csv folder, as for the runner; a new private folder is made under --tmp; nothing is deleted)
"""
import argparse
import concurrent.futures as cf
import glob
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
TAUS = (4., 8., 16., 32.)


def ok(name, cond, msg=''):
    print(('PASS ' if cond else 'FAIL ') + name + (f'  {msg}' if msg else ''), flush=True)
    if not cond:
        FAIL.append(name)


class Stop(Exception):
    pass


# ------------------------------------------------------------------------------------------------------------------ worker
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
            if k.get('train', a[0] if a else True) and 'train' not in got:   # Codex BX-19: training samples (not the test set)
                got['train'] = r[0][0] if isinstance(r[0], tuple) else r[0]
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
    except (NotImplementedError, ValueError, RuntimeError) as e:     # refusals (b6): construction / loader / linear recurrence
        torch.save(dict(refused=f'{type(e).__name__}: {e}'), out)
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
    if task == 'mitbih':                                             # Codex BX-19: the first 16 training samples (dataset order, the
        dl = got['train']                                            # loader's collate; no shuffle draw)
        b = dl.collate_fn([dl.dataset[i] for i in range(16)])
        x, y = b[0].float().to(dev), b[1].to(dev).long().squeeze(-1)
        train_mode = 'training'
    else:
        ds = got['data']['train']                                     # Codex BX-19: the first 16 training samples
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
    dend = (getattr(m, 'neo_dend', 'none') or 'none') != 'none'
    cap, cnt = {}, {}

    def put(k, v):                                                  # every hook returns None (a value would replace the output)
        if v is not None:                                           # (D has no Neocortex input: x_neo None, nothing to record)
            cap[k] = v.detach().clone()

    def hk(key, inp=True):
        def fn(mod_, i, o):
            cnt[key] = cnt.get(key, 0) + 1
            if inp:
                put(key + '_in', i[0])
            if isinstance(o, tuple):
                put(key + '_s', o[0]); put(key + '_m', o[1])
            else:
                put(key + '_out', o)
        return fn
    ain = ssa.attn_bn if ssa.attn_bn is not None else ssa.attn_lif
    hs = [m.data_block[0].register_forward_pre_hook(lambda mod_, i: put('mx', i[1])),
          ssa.k_lif.register_forward_hook(hk('klif', False)), ssa.v_lif.register_forward_hook(hk('vlif', False)),
          ssa.q_bn.register_forward_hook(hk('qbn')), ain.register_forward_pre_hook(lambda mod_, i: put('ain', i[0]))]
    if ssa.q_linear is not None:
        hs.append(ssa.q_linear.register_forward_hook(hk('qlin')))
    if ssa.q_lif is not None:
        hs.append(ssa.q_lif.register_forward_hook(hk('qlif')))
    if dend:
        hs += [m.encoding_neo.emb_bn.register_forward_hook(hk('embbn', False)), m.encoding_neo.emb_lif.register_forward_hook(hk('site0'))]
        for j, lay in enumerate(m.time_block.Mem):
            hs += [lay.w_in.register_forward_hook(hk(f'win{j}')), lay.bn.register_forward_hook(hk(f'bn{j}')),
                   lay.lif.register_forward_hook(hk(f'site{j + 1}'))]
    m.train()
    m.train_mode = train_mode
    functional.reset_net(m)
    yo = m(x)
    for h in hs:
        h.remove()
    yo = yo[0] if isinstance(yo, tuple) else yo
    loss = torch.nn.functional.cross_entropy(yo, y)
    rec = {}
    if dend:
        rec['bn'] = [dict(w=lay.bn.weight.detach().cpu().clone(), b=lay.bn.bias.detach().cpu().clone(), eps=float(lay.bn.eps))
                     for lay in m.time_block.Mem]
        rec['scale'], rec['pe'], rec['heads'] = float(ssa.scale), bool(ssa.pe), int(ssa.num_heads)
    if task == 'shd':
        functional.reset_net(m)
        rec['ao'] = mod.attention_ops(m, _Idx(got['data']['train'], 16), dev, 8)   # b9 (eval inside; 16 training samples)
        m.train()
        m.train_mode = train_mode
    opt = got['opt']
    opt.zero_grad(set_to_none=True)
    functional.reset_net(m)
    yo = m(x)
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
               nparam=sum(p.numel() for p in m.parameters() if p.requires_grad),
               nused=sum(p.numel() for n_, p in m.named_parameters() if p.requires_grad and not n_.startswith('weak_decoder.')),
               cfg=cfgd, dend=getattr(m, 'neo_dend', None), q_form=getattr(ssa, 'q_form', None),
               attn_causal=getattr(m, 'attn_causal', None), T_h=int(getattr(m, 'T_h', -1)),     # qa33 (the base): causal mask, T_h
               attn_window=[int(getattr(getattr(b_, 'ssa', None), 'attn_window', 0) or 0) for b_ in m.data_block],
               q_linear=None if ssa.q_linear is None else (ssa.q_linear.in_features, ssa.q_linear.out_features, ssa.q_linear.bias is None),
               q_lif_state=None if ssa.q_lif is None else {k: v.detach().cpu().clone() for k, v in ssa.q_lif.state_dict().items()},
               k_lif_state={k: v.detach().cpu().clone() for k, v in ssa.k_lif.state_dict().items()},
               sites=([] if not hasattr(m, 'encoding_neo') else                 # D (Spikformer(DE)) has no Neocortex
                      [type(n_).__name__ for n_ in ([m.encoding_neo.emb_lif] + [lay.lif for lay in m.time_block.Mem])]))
    rt, me = os.path.realpath(tree) + os.sep, os.path.realpath(os.path.abspath(__file__))
    fl = [(k_, os.path.realpath(mm_.__file__)) for k_, mm_ in list(sys.modules.items()) if isinstance(getattr(mm_, '__file__', None), str)]
    res['mods'] = sorted({os.path.relpath(p_, rt) for k_, p_ in fl if p_.startswith(rt) and p_ != me})
    torch.save(res, out)


class _Idx:
    """the first n items of a training set with their index appended (attention_ops reads (x, y, index) items)"""
    def __init__(self, ds, n):
        self.ds, self.n = ds, n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        x, y = self.ds[i][:2]
        return x, y, i


def reload_worker(dirs, out):
    """b10: the registered SHD re-evaluation recipe on finished (smoke) runs, against the run's own test_probs.npz"""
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
                      dend=str(getattr(a, 'neo_dend', '')), m_dend=str(getattr(model, 'neo_dend', '')))
        # Codex BX-19: a non-zero attention fixture (the trained smoke weights fire): attention_ops on 16 training samples
        res[c]['ao'] = T.attention_ops(model, _Idx(data['train'], 16), torch.device('cuda'), 8)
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


# ------------------------------------------------------------------------------------------------------------- argv (fake python)
def runner_argv(priv, task, env):
    """the python argv a runner line gives (fake python; RES / LOG in the private folder; the runner's own checks run)"""
    fb = os.path.join(priv, 'fakebin')
    os.makedirs(fb, exist_ok=True)
    fp = os.path.join(fb, 'python')
    if not os.path.exists(fp):
        open(fp, 'w').write('#!/usr/bin/env bash\necho "ARGV $*"\nexit 1\n')
        os.chmod(fp, 0o755)
    tag = re.sub(r'[^A-Za-z0-9]+', '_', ' '.join(f'{k}{v}' for k, v in sorted(env.items())))
    rr = os.path.join(priv, 'runner', task, tag)
    os.makedirs(rr)
    import qa35_efficiency as E                                       # Codex BX2-07: no inherited runner variable (HT, CAUSAL, ...)
    e = {k: v for k, v in os.environ.items() if k not in E.RUNNER_ENV or k in env}
    e.update(PY=fp, RES=os.path.join(rr, 'res'), LOG=os.path.join(rr, 'log'), **env)
    nsmt = os.path.realpath(os.path.join(HERE, '..', '..'))
    sc = os.path.join('nsmt_flif_v1', 'classification', 'scripts', 'run_mitbih4.sh' if task == 'mitbih' else 'run_shd_qa30.sh')
    p = subprocess.run(['bash', sc, '42', '0'], cwd=nsmt, env=e, capture_output=True, text=True)
    outs = glob.glob(os.path.join(rr, 'log', '*.stdout'))
    lines = [ln for f in outs for ln in open(f) if ln.startswith('ARGV ')]
    if len(lines) != 1:
        raise SystemExit(f'runner {task} {env}: no single ARGV line (rc {p.returncode}: {p.stdout[-300:]} {p.stderr[-300:]})')
    argv = shlex.split(lines[0][5:])
    if argv[0] != ('./train.py' if task == 'mitbih' else './train_shd_qa30.py'):
        raise SystemExit(f'runner {task} {env}: not a trainer call ({argv[0]})')
    return argv[1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker'); ap.add_argument('--task'); ap.add_argument('--out'); ap.add_argument('--wargv')
    ap.add_argument('--base'); ap.add_argument('--tmp')
    ap.add_argument('--smoke_shd', default=None, help='b10: the log folder of 1-epoch SHD smoke runs S2 / S2q (optional)')
    ap.add_argument('--reload', default=None)
    a = ap.parse_args()
    if a.reload:
        reload_worker(pickle.loads(bytes.fromhex(a.reload)), a.out)
        return
    if a.worker:
        worker(a.worker, a.task, pickle.loads(bytes.fromhex(a.wargv)), a.out)
        return
    import summarize_qa35_shd as S                                  # TRAIN_CHANGED, NONTRAIN, BASE_SHA, cfg_problems, BASE, tables
    import summarize_qa35_mitbih as JM
    a.base = a.base or S.BASE_SHA
    import torch
    from neurons import DendriteLIF, LIFNeuron
    # u1 ----------------------------------------------------------------------------------------------------------------------
    for reset in ('subtract', 'spikede'):
        for T in (11, 100):
            g = torch.Generator().manual_seed(7 + T)
            x = (torch.randn(T, 6, 4, 5, generator=g) * 2.5 + 0.8).requires_grad_(True)
            dn = DendriteLIF(5, tau=TAUS, reset=reset)
            s, mm = dn(x)
            ws, wm = torch.randn(s.shape, generator=g), torch.randn(mm.shape, generator=g)
            gx, = torch.autograd.grad((s * ws).sum() + (mm * wm).sum(), x)
            xs = [x.detach()[:, :, k, :].clone().requires_grad_(True) for k in range(4)]
            outs = [LIFNeuron(5, tau=t, reset=reset, max_length=T)(xk, analog='pre') for t, xk in zip(TAUS, xs)]
            rs = torch.stack([o[0] for o in outs], 2)
            rm = torch.stack([o[1]['analog'] for o in outs], 2)
            gr = torch.autograd.grad((rs * ws).sum() + (rm * wm).sum(), xs)
            gr = torch.stack(gr, 2)
            # spikes and pre-reset membranes bitwise; the input gradient within 1e-6 x max|g| (float32): LIFNeuron recomputes the
            # pre-reset membrane for its analog output, so the backward sums the same terms in another order (ulp-level differences)
            dg = float((gx - gr).abs().max())
            ok(f'u1 DendriteLIF = 4 LIFNeuron(D, tau_k, {reset}) (T {T}, float32): spikes, pre-reset membranes bitwise, input gradient '
               'within 1e-6 x max|g|', torch.equal(s, rs) and torch.equal(mm, rm) and dg <= 1e-6 * max(1., float(gx.abs().max()))
               and float(s.mean()) > 0, f'max |dg| {dg:.3g}, rate {float(s.mean()):.3f}, per branch '
               + ' / '.join(f'{float(s[:, :, k].mean()):.3f}' for k in range(4)))
            x64 = x.detach().double().requires_grad_(True)                # the same in float64: gradient within 1e-12 x max|g|
            s6, m6 = DendriteLIF(5, tau=TAUS, reset=reset)(x64)
            g6, = torch.autograd.grad((s6 * ws.double()).sum() + (m6 * wm.double()).sum(), x64)
            xs6 = [x64.detach()[:, :, k, :].clone().requires_grad_(True) for k in range(4)]
            o6 = [LIFNeuron(5, tau=t, reset=reset, max_length=T)(xk, analog='pre') for t, xk in zip(TAUS, xs6)]
            r6s, r6m = torch.stack([o[0] for o in o6], 2), torch.stack([o[1]['analog'] for o in o6], 2)
            q6 = torch.stack(torch.autograd.grad((r6s * ws.double()).sum() + (r6m * wm.double()).sum(), xs6), 2)
            dg6 = float((g6 - q6).abs().max())
            ok(f'u1 DendriteLIF = 4 LIFNeuron(D, tau_k, {reset}) (T {T}, float64): spikes, pre-reset membranes bitwise, input gradient '
               'within 1e-12 x max|g|', s6.dtype == torch.float64 and torch.equal(s6, r6s) and torch.equal(m6, r6m)
               and dg6 <= 1e-12 * max(1., float(g6.abs().max())), f'max |dg| {dg6:.3g}')
    # trees -------------------------------------------------------------------------------------------------------------------
    top = subprocess.run(['git', '-C', HERE, 'rev-parse', '--show-toplevel'], capture_output=True, text=True, check=True).stdout.strip()
    git = lambda *c: subprocess.run(['git', '-C', top] + list(c), capture_output=True, check=True).stdout
    priv = tempfile.mkdtemp(prefix='qa35build_', dir=os.path.realpath(a.tmp))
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
    if not os.environ.get('DATA'):
        raise SystemExit('DATA (the MIT-BIH csv folder) is not set')
    av = {}
    for c in ('F', 'Q1', 'D', 'Km', 'S2', 'S2q'):
        sx = {} if c in ('F', 'D') else {'SUITE': f'chk-qa35-{c.lower()}'}
        av[f's{c}'] = runner_argv(priv, 'shd', dict(COND=c, EPOCHS='1', **sx))
    for c, suf in (('F', ''), ('Q1', '_q1'), ('S2', '_dend'), ('S2q', '_dendq')):
        av[f'm{c}'] = runner_argv(priv, 'mitbih', dict(COND=f'rd_pop_lif_memd{suf}', EPOCHS='1', SUITE='chk-qa35'))
    # qa33 (the base commit f543121da): its registered non-default lines, through the old and the new tree (b1)
    Q33 = dict(sF_ht1=('shd', dict(COND='F', HT='1')), sD_ht2=('shd', dict(COND='D', HT='2')), sF_cz=('shd', dict(COND='F', CAUSAL='1')),
               sD_cz=('shd', dict(COND='D', CAUSAL='1')), sF_pe1=('shd', dict(COND='F', PE='1')), sD_pe1=('shd', dict(COND='D', PE='1')),
               mF_ht2=('mitbih', dict(COND='rd_pop_lif_memd', HT='2')), mD_ht1=('mitbih', dict(COND='spkall_lif', HT='1')),
               mKm=('mitbih', dict(COND='rd_pop_lif_memd_nkm')), mKms=('mitbih', dict(COND='rd_pop_lif_memd_nkms')),
               # Codex BX2-14: the other 4 qa33 new lines and the MIT-BIH D4 gate line
               sF_ht2=('shd', dict(COND='F', HT='2')), sD_ht1=('shd', dict(COND='D', HT='1')),
               mF_ht1=('mitbih', dict(COND='rd_pop_lif_memd', HT='1')), mD_ht2=('mitbih', dict(COND='spkall_lif', HT='2')),
               mD=('mitbih', dict(COND='spkall_lif')))
    for k, (task, env) in Q33.items():
        av[k] = runner_argv(priv, task, dict(env, EPOCHS='1', SUITE=f'chk-qa35-{k.lower()}'))
    W = os.path.join(priv, 'w'); os.makedirs(W)

    def prep(key, name, extra=(), drop=(), retag=None):
        argv = list(av[key])
        argv[argv.index('--log_dir') + 1] = os.path.join(W, 'log', name, 'MITBIH' if key[0] == 'm' else 'SHD')
        if retag:
            argv[argv.index('--tag') + 1] = retag
        for o in drop:
            i = argv.index(o)
            j = i + 1
            while j < len(argv) and not argv[j].startswith('-'):
                j += 1
            del argv[i:j]
        return argv + list(extra)
    T_ = lambda k: 'mitbih' if k[0] == 'm' else 'shd'
    jobs = {k: (HERE, T_(k), prep(k, k)) for k in av}
    B1 = ('sF', 'sQ1', 'sD', 'sKm', 'mF', 'mQ1') + tuple(Q33)
    for k in B1:
        jobs[k + '_old'] = (old, T_(k), prep(k, k + '_old'))
    jobs.update(
        X_nml=(HERE, 'shd', prep('sS2', 'X_nml', ('--neo_memoryless',))),
        X_lf=(HERE, 'shd', prep('sS2', 'X_lf', ('--neo_late_fuse', '1'))),
        X_qf=(HERE, 'shd', prep('sS2q', 'X_qf', ('--neo_qform', 'branch_proj'))),
        X_km=(HERE, 'shd', prep('sS2', 'X_km', ('--neo_key_mem', 'graded'))),
        X_shuf=(HERE, 'shd', prep('sS2', 'X_shuf', ('--neo_shuffle',))),
        X_lin=(HERE, 'shd', prep('sS2', 'X_lin', ('--neo_linrec', '1'))),
        X_spk=(HERE, 'shd', prep('sS2', 'X_spk', drop=('--neo_readout',))),
        X_lifn=(HERE, 'mitbih', prep('mS2', 'X_lifn', ('--neo_neuron', 'lif'))),
        X_mix=(HERE, 'mitbih', prep('mF', 'X_mix', ('--model', 'neoMixer', '--neo_dend', 'graded'))),
        X_snone=(HERE, 'shd', prep('sS2', 'X_snone', ('--neo_dend', 'none'))),
        X_sF=(HERE, 'shd', prep('sF', 'X_sF', ('--neo_dend', 'graded'))),             # refused by the loader (linrec, no population neuron)
        X_sFn=(HERE, 'shd', prep('sF', 'X_sFn', ('--neo_dend', 'graded'), drop=('--neo_linrec',))),   # reaches check_model
        # Codex BX2-14: the qa33 options with the soma-free model, and the qa33 tag rule
        X_mcz=(HERE, 'mitbih', prep('mS2', 'X_mcz', ('--attn_causal', '1'))),
        X_scz=(HERE, 'shd', prep('sS2', 'X_scz', ('--attn_causal', '1'))),
        X_scz2=(HERE, 'shd', prep('sS2', 'X_scz2', ('--attn_causal', '1'), retag='S2_pe0_cz')),
        X_sht2=(HERE, 'shd', prep('sS2', 'X_sht2', ('--hippo_T', '2'), retag='S2_pe0_ht2')),
        X_sFht=(HERE, 'shd', prep('sF', 'X_sFht', ('--hippo_T', '2'))),
        X_sFcz=(HERE, 'shd', prep('sF', 'X_sFcz', ('--attn_causal', '1'))),
    )
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        fut = {k: ex.submit(run, tr, task, argv, os.path.join(W, f'{k}.pt')) for k, (tr, task, argv) in jobs.items()}
        R = {k: f.result() for k, f in fut.items()}
    nz = lambda t: t is not None and float(t.abs().sum()) > 0
    binary = lambda t: bool(((t == 0) | (t == 1)).all())
    # b1 ----------------------------------------------------------------------------------------------------------------------
    # the qa33 settings each line must have (old and new tree alike): attn_causal, T_h, the band of every block
    Q33W = dict(sF_ht1=(0, 1), sD_ht2=(0, 2), sF_cz=(1, 4), sD_cz=(1, 4), mF_ht2=(0, 2), mD_ht1=(0, 1), sF_ht2=(0, 2), sD_ht1=(0, 1),
                mF_ht1=(0, 1), mD_ht2=(0, 2))
    for k in B1:
        f, fo = R[k], R[k + '_old']
        cz, th = Q33W.get(k, (0, 4))                                  # the qa33 defaults: attn_causal 0, HT unset (T_h 4), no band
        q33 = all(x['attn_causal'] == cz and x['T_h'] == th and x['attn_window'] == [-1 if cz else 0] * len(x['attn_window'])
                  and len(x['attn_window']) >= 1 for x in (f, fo))
        ok(f'b1 {k}: new = old (initial state_dict {len(f["state"])} tensors, groups, RNG, eval output, step loss, parameters after it); '
           f'attn_causal {cz}, T_h {th}',
           list(fo['state']) == list(f['state']) and same_state(fo['state'], f['state']) and fo['groups'] == f['groups']
           and same_rng(fo['rng'], f['rng']) and torch.equal(fo['ye'], f['ye']) and fo['loss'] == f['loss'] and fo['loss2'] == f['loss2']
           and same_state(fo['after'], f['after']) and f['dend'] == 'none' and q33,
           f"loss {f['loss']:.6f}, attn_causal {f['attn_causal']} / {fo['attn_causal']}, T_h {f['T_h']} / {fo['T_h']}, "
           f"band {f['attn_window']}")
        ok(f'b8 {k}: the old tree loads the same modules', fo['mods'] == f['mods'], f"{len(fo['mods'])} / {len(f['mods'])}")
    ok('b1 the qa33 defaults: no line of F / Q1 / D / Km (SHD) or F / Q1 (MIT-BIH) passes --attn_causal or a --hippo_T other than 4',
       all('--attn_causal' not in av[k] and av[k][av[k].index('--hippo_T') + 1] == '4' for k in ('sF', 'sQ1', 'sD', 'sKm', 'mF', 'mQ1')))
    # b2 ----------------------------------------------------------------------------------------------------------------------
    PQ = {'s': (455680, 366080), 'm': (1673088, None)}
    for t in ('s', 'm'):
        q1, f = R[f'{t}Q1'], R[f'{t}F']
        for c in ('S2', 'S2q'):
            r = R[f'{t}{c}']
            st_, sq = r['state'], q1['state']
            both = [k for k in st_ if k in sq and st_[k].shape == sq[k].shape]
            only_q = sorted(set(sq) - set(st_))
            only_s = sorted(set(st_) - set(sq))
            reshaped = sorted(k for k in st_ if k in sq and st_[k].shape != sq[k].shape)
            pop = [k for k in sq if k.startswith(('encoding_neo.emb_lif.neuron.', 'time_block.Mem.0.lif.neuron.', 'time_block.Mem.1.lif.neuron.'))]
            want_s = ['encoding_neo.emb_lif.tau', 'time_block.Mem.0.lif.tau', 'time_block.Mem.1.lif.tau']
            if c == 'S2q':
                want_s = sorted(want_s + ['data_block.0.ssa.q_lif.neuron.b', 'data_block.0.ssa.q_lif.neuron.tau'])
            want_r = sorted(f'time_block.Mem.{j}.bn.{p}' for j in (0, 1) for p in ('weight', 'bias', 'running_mean', 'running_var'))
            ok(f'b2 {t} {c}: every tensor shared with Q1 (same name and shape, {len(both)}) starts equal, q_linear included',
               same_state(st_, sq, both) and 'data_block.0.ssa.q_linear.weight' in both, f'{len(both)} tensors')
            ok(f'b2 {t} {c}: only Q1 has the population-neuron tensors ({len(pop)}); only {c} has the DendriteLIF tau buffers'
               + (' and the query-LIF buffers' if c == 'S2q' else '') + '; only the layer BNs change shape',
               only_q == sorted(pop) and len(pop) > 0 and only_s == sorted(want_s) and reshaped == want_r,
               f'only Q1 {len(only_q)}, only {c} {only_s}, reshaped {len(reshaped)}')
            D = int(sq['time_block.Mem.0.bn.weight'].numel())
            bn_ok = all(torch.equal(st_[f'time_block.Mem.{j}.bn.{p}'], torch.full((4 * D,), v))
                        and torch.equal(sq[f'time_block.Mem.{j}.bn.{p}'], torch.full((D,), v))
                        for j in (0, 1) for p, v in (('weight', 1.), ('bias', 0.), ('running_mean', 0.), ('running_var', 1.)))
            tau_ok = all(torch.equal(st_[k], torch.tensor(TAUS)) for k in want_s if k.endswith('lif.tau') and 'q_lif' not in k)
            ql_ok = c != 'S2q' or (r['q_lif_state'] is not None and set(r['q_lif_state']) == set(r['k_lif_state'])
                                   and all(torch.equal(r['q_lif_state'][k], r['k_lif_state'][k]) for k in r['k_lif_state']))
            ok(f'b2 {t} {c}: layer BNs BatchNorm1d({4 * D}) start at weight 1 / bias 0 / mean 0 / var 1 (= Q1\'s BatchNorm1d({D}) per '
               'branch); DendriteLIF tau 4 / 8 / 16 / 32' + ('; query-LIF buffers = the key LIF\'s' if c == 'S2q' else ''),
               bn_ok and tau_ok and ql_ok)
            soma = {n_ for g in q1['groups'] for n_ in g[0] if n_ not in st_}
            gq = [(tuple(n_ for n_ in g[0] if n_ not in soma), g[1], g[2]) for g in q1['groups']]
            pw, pu = PQ[t]
            ok(f'b2 {t} {c}: RNG after make_adamw = Q1\'s = F\'s; parameter groups = Q1\'s without the {len(soma)} soma mixing weights; '
               f'parameters {pw:,}' + (f' / used {pu:,}' if pu else ''),
               same_rng(r['rng'], q1['rng']) and same_rng(r['rng'], f['rng']) and r['groups'] == gq
               and all(s_.endswith('soma.weight') for s_ in soma) and len(soma) == 3 and r['nparam'] == q1['nparam'] == pw
               and (pu is None or r['nused'] == pu), f"{r['nparam']} / {q1['nparam']}, used {r['nused']}")
            ok(f'b2 {t} {c}: sites DendriteLIF x 3, q_form {"dend_proj" if c == "S2" else "dend_proj_lif"}, q_linear Linear({4 * D}, {D}) '
               'no bias', r['sites'] == ['DendriteLIF'] * 3 and r['q_form'] == ('dend_proj' if c == 'S2' else 'dend_proj_lif')
               and r['q_linear'] == (4 * D, D, True) and r['dend'] == ('graded' if c == 'S2' else 'lif'), f"{r['sites']} {r['q_form']}")
    # b3 ----------------------------------------------------------------------------------------------------------------------
    import torch.nn.functional as Fn
    for t in ('s', 'm'):
        for c in ('S2', 'S2q'):
            r = R[f'{t}{c}']
            cp, cn, rc = r['cap'], r['cnt'], r['rec']
            u0 = cp['site0_in']
            N, B, K, D = u0.shape
            eb = cp['embbn_out']
            ok(f'b3 {t} {c}: the embedding current (emb_bn output) reaches the 4 branches unchanged [N {N}, B {B}, K {K}, D {D}]',
               K == 4 and all(torch.equal(u0[:, :, k], u0[:, :, 0]) for k in range(4)) and torch.equal(eb.reshape(N, B, D), u0[:, :, 0]))
            good, msg = True, []
            for j in range(3):
                uin = cp[f'site{j}_in']
                outs = [LIFNeuron(D, tau=tt, reset='subtract', max_length=N)(uin[:, :, k].float(), analog='pre') for k, tt in enumerate(TAUS)]
                hs_ = torch.stack([o[0] for o in outs], 2)
                hm_ = torch.stack([o[1]['analog'] for o in outs], 2)
                good &= torch.equal(hs_, cp[f'site{j}_s']) and torch.equal(hm_, cp[f'site{j}_m']) and cn.get(f'site{j}') == 1
                msg.append(f"site {j} rate {float(cp[f'site{j}_s'].mean()):.4f}")
            ok(f'b3 {t} {c}: each site\'s spikes / pre-reset membranes = 4 separate LIFNeuron(D, tau_k, subtract) on its currents (bitwise, '
               'once per forward)', good, ', '.join(msg))
            good, err = True, 0.
            for j in range(2):
                bi, bo = cp[f'bn{j}_in'], cp[f'bn{j}_out']
                hb = Fn.batch_norm(bi, None, None, rc['bn'][j]['w'], rc['bn'][j]['b'], True, 0.0, rc['bn'][j]['eps'])
                err = max(err, float((hb - bo).abs().max()))
                good &= (torch.equal(cp[f'win{j}_in'], cp[f'site{j}_s']) and tuple(bi.shape) == (N * B, K * D)
                         and torch.equal(bi, cp[f'win{j}_out'].reshape(N * B, K * D))
                         and torch.equal(cp[f'site{j + 1}_in'], cp[f'site{j}_in'] + bo.reshape(N, B, K, D))
                         and cn.get(f'win{j}') == 1 and cn.get(f'bn{j}') == 1)
            ok(f'b3 {t} {c}: layer i: w_in reads the previous site\'s spikes, BN on [N B, 4D] with per-branch batch statistics, current = '
               'previous current + BN output (membrane shortcut per branch)', good and err < 1e-5, f'BN max err {err:.2e}')
            mlast = cp['site2_m']
            src = mlast.permute(1, 0, 2, 3).reshape(B, N, K * D)
            ok(f'b3 {t} {c}: the attention block gets [N, B, 1, 4D] = the last site\'s pre-reset membranes branch-major; q_linear once on '
               '[B, N, 4D] = those membranes, q_bn once', torch.equal(cp['mx'], mlast.reshape(N, B, 1, K * D))
               and torch.equal(cp['qlin_in'], src) and cn.get('qlin') == 1 and cn.get('qbn') == 1, f"mx {tuple(cp['mx'].shape)}")
            ok(f'b3 {t} {c}: q_bn reads the q_linear output directly ([B, N, D] -> [B, D, N]; Codex BX-19)',
               tuple(cp['qlin_out'].shape) == (B, N, D) and torch.equal(cp['qbn_in'], cp['qlin_out'].transpose(-1, -2)),
               f"q_linear out {tuple(cp['qlin_out'].shape)}, q_bn in {tuple(cp['qbn_in'].shape)}")
            Th = int(cp['vlif_out'].shape[0])
            qb = cp['qbn_out'].transpose(-1, -2)                    # q_bn runs on [B, D, N] (layers.py q_form block)
            qcopies = qb.unsqueeze(0).expand(Th, -1, -1, -1)
            if c == 'S2':
                q = qcopies
                ok('b3 S2: no query LIF; the query = the q_bn output copied to the T_h = 4 steps (graded)',
                   'qlif' not in cn and Th == 4 and not binary(qb))
            else:
                z = qcopies.float()
                v, ss_ = torch.zeros_like(z[0]), []
                for tt in range(Th):
                    dr = (z[tt] - v) / 2.0
                    look = v + dr
                    sp_ = (look - 1.0 >= 0).float()
                    ss_.append(sp_)
                    v = v + (dr - sp_ * 1.0 / 2.0)
                hand = torch.stack(ss_)
                q = cp['qlif_s'] if 'qlif_s' in cp else cp['qlif_out']
                mis = hand != q.float()
                ok('b3 S2q: q_lif once on the T_h = 4 copies of the q_bn output; spikes 0 / 1, not silent; = a hand spikeDE LIF (tau 2, '
                   'threshold 1), disagreements < 1e-4 of the entries', cn.get('qlif') == 1 and Th == 4 and binary(q)
                   and float(q.mean()) > 0 and torch.equal(cp['qlif_in'], qcopies) and float(mis.float().mean()) < 1e-4,
                   f'rate {float(q.mean()):.4f}, {int(mis.sum())} differ')
            H = rc['heads']
            heads = lambda tt: tt.reshape(Th, B, N, H, D // H).permute(0, 1, 3, 2, 4)
            kk = cp['klif_out']
            att = (heads(q.float()) @ heads(kk).transpose(-2, -1)) * rc['scale']
            xo = (att @ heads(cp['vlif_out'])).transpose(2, 3).reshape(Th, B, N, D)
            ao = cp['ain']
            er = float((xo - ao).abs().max()) / max(1e-12, float(ao.abs().max()))
            ok(f'b3 {t} {c}: the attention output = a hand ((q k^T) scale) v (keys / values = hippocampus spikes, no relative bias)',
               not rc['pe'] and binary(kk) and binary(cp['vlif_out']) and tuple(ao.shape) == tuple(xo.shape) and er < 1e-5,
               f'max rel err {er:.2e}; keys / values 0 / 1 (Codex BX-19)')
    # b4 ----------------------------------------------------------------------------------------------------------------------
    for t in ('s', 'm'):
        for c in ('S2', 'S2q'):
            r = R[f'{t}{c}']
            g = r['grads']
            ks = (['time_block.Mem.0.w_in.weight', 'time_block.Mem.1.w_in.weight', 'time_block.Mem.0.bn.weight', 'time_block.Mem.1.bn.weight',
                   'data_block.0.ssa.q_linear.weight', 'encoding_neo.emb_linear.weight'])
            ok(f'b4 {t} {c} step: w_in / layer BN of both layers, q_linear, emb_linear get a non-zero gradient; the step forward reproduces '
               'the check loss', all(nz(g.get(k)) for k in ks) and r['loss2'] == r['loss'],
               ', '.join(f'{k.split(".")[-2]} {float(g[k].abs().sum()):.3g}' for k in ks if g.get(k) is not None))
        ls = [R[f'{t}{c}']['loss'] for c in ('F', 'Q1', 'S2', 'S2q')]
        ok(f'b4 {t}: the check-step losses of F / Q1 / S2 / S2q differ', len(set(ls)) == 4, ' / '.join(f'{v:.6f}' for v in ls))
    # b5 ----------------------------------------------------------------------------------------------------------------------
    for k, want in (('sF', []), ('sQ1', []), ('sS2', ['_ndg']), ('sS2q', ['_ndl']), ('mF', []), ('mQ1', []), ('mS2', ['_ndg']),
                    ('mS2q', ['_ndl'])):
        rel = os.path.basename(os.path.dirname(R[k]['log']))
        tags = re.findall(r'_nd[gl](?=_)', rel)
        extra = True
        if k == 'sS2' or k == 'sS2q':
            extra = rel == S.BASE[k[1:]].format(s='42')
        if k in ('mS2', 'mS2q'):
            extra = rel == JM.base_name(JM.sp(JM.S2C if k == 'mS2' else JM.S2QC), '42')
        ok(f'b5 {k} run folder: {want or "no _ndg / _ndl"}' + (' (= the judge folder name)' if want else ''), tags == want and extra, rel)
    # b8 ----------------------------------------------------------------------------------------------------------------------
    nontrain = {p_[len(REL):] for p_ in S.NONTRAIN if p_.startswith(REL)}
    for k in ('sS2', 'sS2q', 'mS2', 'mS2q'):
        md = R[k]['mods']
        ok(f'b8 {k}: the {len(md)} modules the training path loads from this folder are base-commit files (none added, none NONTRAIN)',
           len(md) >= 5 and all(x in old_py for x in md) and not set(md) & (set(added) | nontrain), ', '.join(md))
    # b6 ----------------------------------------------------------------------------------------------------------------------
    ND = 'NotImplementedError: neo_dend: on the pop LIF memd query model only'      # Codex BX2-16: the reason fixed, not only its kind
    for k, what, kind in (('X_nml', 'S2 + --neo_memoryless', ND), ('X_lf', 'S2 + --neo_late_fuse 1', ND),
                          ('X_qf', 'S2q + --neo_qform branch_proj', ND), ('X_km', 'S2 + --neo_key_mem graded', ND),
                          ('X_shuf', 'S2 + --neo_shuffle', ND), ('X_spk', 'S2 without --neo_readout memd', ND),
                          ('X_lifn', 'MIT-BIH S2 with --neo_neuron lif', ND),
                          ('X_mix', 'MIT-BIH --model neoMixer --neo_dend graded', 'NotImplementedError: --neo_dend graded: myModel only (not load_neo_mixer)'),
                          ('X_mcz', 'MIT-BIH S2 + --attn_causal 1 (qa33 option; Codex BX2-14)', ND),
                          ('X_scz2', 'SHD S2 + --attn_causal 1 with the tag S2_pe0_cz (Codex BX2-14)', ND),
                          ('X_lin', 'S2 + --neo_linrec 1 (no population neuron for the linear recurrence)',
                           'NotImplementedError: linrec: the model has no population neuron')):   # Codex BX-19: the reason fixed
        rr = R[k].get('refused', 'NOT REFUSED')
        ok(f'b6 {what}: refused before training', 'refused' in R[k] and 'STOP' not in rr and rr.startswith(kind), rr[:120])
    rr = R['X_sF'].get('refused', 'NOT REFUSED')       # the F line keeps --neo_linrec 1: the loader refuses first (no population neuron)
    ok('b6 SHD F tag with --neo_dend graded (F line, --neo_linrec 1): refused before training by the loader', 'refused' in R['X_sF']
       and rr.startswith('NotImplementedError: linrec'), rr[:120])
    for k, what, w in (('X_snone', 'SHD S2 tag with --neo_dend none', 'STOP (qa30 shd): S2: neo_dend is not graded'),
                       ('X_sFn', 'SHD F tag with --neo_dend graded and without --neo_linrec', 'STOP (qa30 shd): F: neo_dend is not none'),
                       ('X_sht2', 'SHD S2 + --hippo_T 2 with the tag S2_pe0_ht2 (Codex BX2-14)', 'STOP (qa30 shd): S2: --hippo_T 2 (4; 1 / 2 for F and D only)')):
        rr = R[k].get('refused', 'NOT REFUSED')
        ok(f'b6 {what}: stopped by train_shd_qa30.check_model', 'refused' in R[k] and rr.startswith(w), rr[:120])
    for k, what, w in (('X_scz', 'SHD S2 + --attn_causal 1, tag S2_pe0', '(S2_pe0_cz)'), ('X_sFht', 'SHD F + --hippo_T 2, tag F_pe0', '(F_pe0_ht2)'),
                       ('X_sFcz', 'SHD F + --attn_causal 1, tag F_pe0', '(F_pe0_cz)')):
        rr = R[k].get('refused', 'NOT REFUSED')
        ok(f'b6 {what}: stopped by the qa33 tag rule before the model is built (Codex BX2-14)', 'refused' in R[k]
           and rr.startswith('STOP (qa30 shd): --tag ') and rr.rstrip().endswith(w), rr[:160])
    # b7 ----------------------------------------------------------------------------------------------------------------------
    for c in ('S2', 'S2q'):
        pr = S.cfg_problems(R[f's{c}']['cfg'], c, '42', None)
        ep = pr.pop('epoch', None)                      # the check runs the runner line with EPOCHS=1 (the registered runs: 50)
        ok(f'b7 SHD {c}: the config = summarize_qa35_shd.cfg_problems (manifest base + delta, the hand table; values and types; epoch 1 '
           'here)', pr == {} and ep == (1, 50), f'{dict(list(pr.items())[:4])} epoch {ep}')
    pr = S.cfg_problems(R['sS2']['cfg'], 'S2q', '42', None)
    ok('b7 SHD the S2 config judged as S2q is flagged (neo_dend, cond)', 'neo_dend' in pr and 'cond' in pr, str(sorted(pr)[:6]))
    for c, cc in (('S2', JM.S2C), ('S2q', JM.S2QC)):
        pr = JM.cfg_problems_build(R[f'm{c}']['cfg'], JM.sp(cc), '42')
        ok(f'b7 MIT-BIH {c}: the config = summarize_qa35_mitbih manifest base + delta + expect_cfg (values and types; epoch 1 here)',
           pr == {}, str(dict(list(pr.items())[:4])))
    pr = JM.cfg_problems_build(R['mS2']['cfg'], JM.sp(JM.S2QC), '42')
    ok('b7 MIT-BIH the S2 config judged as S2q is flagged (neo_dend)', 'neo_dend' in pr, str(sorted(pr)[:6]))
    # b9 ----------------------------------------------------------------------------------------------------------------------
    for c in ('S2', 'S2q', 'F'):
        ak = R[f's{c}']['rec'].get('ao') if c != 'F' else R['sF'].get('rec', {}).get('ao')
        ok(f'b9 SHD {c} attention_ops: binary-key addition counts (0 allowed at initialization), attn_uJ = 0.9 pJ x adds',
           ak is not None and sorted(ak) == sorted(S.AO_HEAD[c]) and ak['n'] == 16 and 0 <= ak['qk_adds_per_sample'] <= S.QK_MAX
           and ak['av_adds_per_sample'] >= 0 and abs(ak['attn_uJ'] - (ak['qk_adds_per_sample'] + ak['av_adds_per_sample']) * 0.9e-6) < 1e-9,
           str({k: round(v, 3) for k, v in (ak or {}).items()}))
    # b10 ---------------------------------------------------------------------------------------------------------------------
    if a.smoke_shd:
        dirs = {}
        for c in ('S2', 'S2q'):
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
        for c in ('S2', 'S2q'):
            x = rr[c]
            hs_ = S.run_hashes(dirs[c], f'smoke {c}')
            for f_ in ('checkpoint.pth', 'best+model.pt'):
                S.check_sd(torch.load(os.path.join(dirs[c], 'model_state', f_), map_location='cpu'), c, f'smoke {c}', f_)
            ok(f'b10 SHD {c} smoke: the run\'s own hash record = its {len(hs_)} files; checkpoints = the registered signature',
               len(hs_) == len(S.RUN_HASH_FILES), str(len(hs_)))
            ok(f'b10 SHD {c}: load_selected (checkpoint.pth, strict) + eval() + testing mode reproduces the stored test probabilities',
               x['maxdiff'] < 1e-6 and x['argmax_same'] and x['units_same'] and x['y_same'] and x['n'] == 2264
               and x['dend'] == S.DEND[c] and x['m_dend'] == S.DEND[c],
               f"max |dP| {x['maxdiff']:.2e}, argmax same {x['argmax_same']}, n {x['n']}, dend {x['dend']} / {x['m_dend']}")
            ak = x['ao']
            ok(f'b10 SHD {c} smoke weights: attention_ops on 16 training samples gives non-zero binary-key addition counts, attn_uJ = '
               '0.9 pJ x adds (the non-zero fixture of b9; Codex BX-19)', sorted(ak) == sorted(S.AO_HEAD[c]) and ak['n'] == 16
               and 0 < ak['qk_adds_per_sample'] <= S.QK_MAX and ak['av_adds_per_sample'] > 0
               and abs(ak['attn_uJ'] - (ak['qk_adds_per_sample'] + ak['av_adds_per_sample']) * 0.9e-6) < 1e-9,
               str({k: round(v, 3) for k, v in ak.items()}))
    else:
        print('b10 not run (no --smoke_shd)', flush=True)
    print(f'FAILED {len(FAIL)}: {FAIL}' if FAIL else 'ALL PASS', flush=True)
    raise SystemExit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
