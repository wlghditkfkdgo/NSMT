"""MODI 2026-12-23 (qa29 X1): fail-closed checks of the --neo_key_neo change (layers.py / model.py / config.py / load_model.py) on the
real MIT-BIH training path: train.py runs with the runner's exact arguments (recorded by the fake python of
forecasting/scripts/check_qa29_cmd.sh) until the scheduler is built (make_adamw and get_scheduler wrapped; the real make_adamw runs).
Each case runs in its own process. The old code = every top-level .py of this folder AT THE BASE COMMIT (git show <base>:..., Codex BB
P1-3: not new files with a few old ones laid over them, so a file another stream changes cannot enter the old tree); the new tree may
differ from it only in the registered training files (summarize_qa29.TRAIN_CHANGED) and the registered non-training files.
  b1  F (rd_pop_lif_memd) and Qs (rd_pop_lif_spk): new code = old code (initial state_dict, parameter groups, RNG state after make_adamw,
      eval output on the first eval batch, one check optimizer step: its loss and every parameter after it). The check step is not the
      training loop (no scheduler; unweighted CE on the first 16 samples of the eval loader), so b1 is a representative regression
      check of the default path, not a full-run equality (the epoch-0 parity against stored rows is checks.md e1 / e2)
  b1' Qs = nsmt4q_pop_lif_msn_sde (the stored Qs condition name; only the run tag differs) in all of the b1 items, new code
  b2  QKs = Qs's initial state exactly (no new tensor), the same parameter groups and RNG state; parameters F 1,083,264, Qs = QKs
      1,230,720 (+ q_linear 384 x 384)
  b3  key source (the training-mode forward of the check step: the untrained eval forward is silent, no spike anywhere; hooks on the
      inputs of q_linear / k_linear / v_linear and the time_block output s):
      QKs: k_linear input = q_linear input = s copied to every T_h step, v_linear input = the hippocampus block input (not s);
      Qs: k_linear input = v_linear input = the hippocampus block input, q_linear input = s; s and the K / Q spikes are 0 / 1;
      QKs keys = an independent recomputation k_lif(k_bn(k_linear(s copied))) (exact)
  b4  check step: QKs: k_linear and the Neocortex w_in get a non-zero gradient; Qs: k_linear and the Neocortex w_in too (reported);
      the QKs step loss differs from Qs's (the keys changed)
  b5  the seed folder name: QKs _nkey_, Qs / F / nsmt4q none; F _nromemd, Qs none
  b6  the model refuses --neo_key_neo 1 on the memd model (F) and with --neo_memoryless (construction raises NotImplementedError)
  b7  the config that save_arg would write (Config after set_args + model_params, the full 30-epoch commands) = the registered
      config of summarize_qa29.cfg_problems: F (gate) = manifest + neo_readout memd, Qs and QKs = manifest + their switch (Codex BB P1-1)
  b8  (qa29 integration) the modules the training path of F / Qs / nsmt4q / QKs loads from this folder are all base-commit files: no
      file added since the base (qa29's checkers, the other streams' OTHER_NONTRAIN) and no NONTRAIN file is loaded; the old tree
      loads the same module set (F, Qs)
usage (classification folder, one GPU): CUDA_VISIBLE_DEVICES=2 python check_qa29_build.py [--base <sha>]
       --argv <check_qa29_cmd.sh run folder>/argv.txt --tmp <dir> (a new private folder is made under --tmp; nothing is deleted;
       --base defaults to summarize_qa29.BASE_SHA)
"""
import argparse
import glob
import os
import pickle
import random
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
FAIL = []
sys.path.insert(0, os.path.join(HERE, '..', 'forecasting'))
import summarize_qa29 as J                                         # noqa: E402  (TRAIN_CHANGED, NONTRAIN, BASE_SHA, cfg_problems)
REL = 'NSMT/nsmt_flif_v1/classification/'


def ok(name, cond, msg=''):
    print(('PASS ' if cond else 'FAIL ') + name + (f'  {msg}' if msg else ''), flush=True)
    if not cond:
        FAIL.append(name)


class Stop(Exception):
    pass


def worker(tree, argv, out):
    os.chdir(tree)
    sys.path.insert(0, tree)
    import numpy as np
    import torch
    from spikingjelly.clock_driven import functional
    sys.argv = ['train.py'] + argv
    mod = __import__('train')
    got = {}
    M = mod.make_adamw

    def mwrap(model, *a, **k):
        got['model'] = model
        got['state0'] = {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()}
        o = M(model, *a, **k)
        got['opt'] = o
        got['rng'] = (torch.get_rng_state().clone(), torch.cuda.get_rng_state().clone(), np.random.get_state()[1].copy(),
                      random.getstate())
        return o

    def swrap(*a, **k):
        raise Stop()
    mod.make_adamw, mod.get_scheduler = mwrap, swrap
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
    except NotImplementedError as e:
        torch.save(dict(refused=str(e)), out)
        return
    # b7: what Config.save_arg writes at the end of training (model_params is set before make_adamw)
    cfgd = {k: v for k, v in args.__dict__.items() if not k.startswith('__') and not callable(k)}
    m = got['model']
    dev = next(m.parameters()).device
    ssa = m.data_block[0].ssa
    name = {id(p): n for n, p in m.named_parameters()}
    groups = [(tuple(name[id(p)] for p in g['params']), g['lr'], g['weight_decay']) for g in got['opt'].param_groups]
    b = next(iter(got['test']))
    x = b[0][:16].float().to(dev)
    m.eval()
    m.train_mode = 'testing'
    with torch.no_grad():
        functional.reset_net(m)
        ye = m(x)
    ye = ye[0] if isinstance(ye, tuple) else ye
    # b3 captures on the training-mode forward of the check step (BatchNorm on batch statistics): at initialisation the eval forward
    # is silent (running statistics at their defaults: no spike anywhere), so it cannot show where the keys come from
    cap = {}
    hs = [ssa.k_linear.register_forward_pre_hook(lambda mod_, i: cap.__setitem__('k_in', i[0].detach().clone())),
          ssa.v_linear.register_forward_pre_hook(lambda mod_, i: cap.__setitem__('v_in', i[0].detach().clone())),
          m.data_block[0].register_forward_pre_hook(lambda mod_, i: cap.__setitem__('blk_in', i[0].detach().clone())),
          m.time_block.register_forward_hook(lambda mod_, i, o: cap.__setitem__('s', o.detach().clone())),
          ssa.k_lif.register_forward_hook(lambda mod_, i, o: cap.__setitem__('k', o.detach().clone()))]
    if ssa.q_linear is not None:
        hs.append(ssa.q_linear.register_forward_pre_hook(lambda mod_, i: cap.__setitem__('q_in', i[0].detach().clone())))
        hs.append(ssa.q_lif.register_forward_hook(lambda mod_, i, o: cap.__setitem__('q', o.detach().clone())))
    m.train()
    m.train_mode = 'training'
    functional.reset_net(m)
    yb = b[1][:16].to(dev)
    yo = m(x)
    for h in hs:
        h.remove()
    yo = yo[0] if isinstance(yo, tuple) else yo
    loss = torch.nn.functional.cross_entropy(yo, yb.long().squeeze(-1))
    rec = None
    if getattr(ssa, 'k_from_kv', False):                            # independent recomputation of the QKs keys (training-mode BN on the
        s = cap['s']                                                # batch statistics, without touching the running statistics)
        T = cap['blk_in'].shape[0]
        se = s.transpose(0, 2).expand(T, -1, -1, -1).contiguous()   # [T_h, B, N, D] = Block.forward's kv
        Tn, B, N, C = se.shape
        with torch.no_grad():
            kk = ssa.k_linear(se.flatten(0, 1))
            kb = torch.nn.functional.batch_norm(kk.transpose(-1, -2), None, None, ssa.k_bn.weight, ssa.k_bn.bias, True, 0.0, ssa.k_bn.eps)
            functional.reset_net(ssa.k_lif)
            rec = ssa.k_lif(kb.transpose(-1, -2).reshape(Tn, B, N, C).contiguous()).cpu()
    opt = got['opt']
    opt.zero_grad(set_to_none=True)
    loss.backward()
    grads = {nn_: (None if p.grad is None else p.grad.detach().cpu().clone()) for nn_, p in m.named_parameters()}
    opt.step()
    functional.reset_net(m)
    after = {nn_: p.detach().cpu().clone() for nn_, p in m.named_parameters()}
    res = dict(groups=groups, rng=(got['rng'][0], got['rng'][1].cpu(), got['rng'][2], got['rng'][3]), ye=ye.detach().cpu(),
               cap={k: v.cpu() for k, v in cap.items()}, rec=rec, loss=float(loss), grads=grads, after=after, log=got.get('log', ''),
               state=got['state0'], nparam=sum(p.numel() for p in m.parameters() if p.requires_grad),
               k_from_kv=bool(getattr(ssa, 'k_from_kv', False)), q_direct=bool(getattr(ssa, 'q_direct', False)), cfg=cfgd)
    # b8 (qa29 integration): every module this training path loaded from the tree; this checker's own file is excluded by its path
    # (it lives in the new tree only and is loaded under more than one module name; the names are reported)
    rt, me = os.path.realpath(tree) + os.sep, os.path.realpath(os.path.abspath(__file__))
    fl = [(k_, os.path.realpath(mm.__file__)) for k_, mm in list(sys.modules.items()) if isinstance(getattr(mm, '__file__', None), str)]
    res['mods'] = sorted({os.path.relpath(p_, rt) for k_, p_ in fl if p_.startswith(rt) and p_ != me})
    res['self_names'] = sorted(k_ for k_, p_ in fl if p_ == me)
    torch.save(res, out)


def run(tree, argv, out):
    p = subprocess.run([sys.executable, '-B', os.path.abspath(__file__), '--worker', tree, '--out', out,
                        '--wargv', pickle.dumps(argv).hex()], capture_output=True, text=True)
    if p.returncode != 0 or not os.path.isfile(out):
        print(p.stdout[-3000:], p.stderr[-3000:])
        raise SystemExit(f'worker failed: {tree} {out}')
    import torch
    return torch.load(out)


def same_state(a, b):
    import torch
    return list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a)


def same_rng(a, b):
    import numpy as np
    import torch
    return torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and np.array_equal(a[2], b[2]) and a[3] == b[3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker'); ap.add_argument('--out'); ap.add_argument('--wargv')
    ap.add_argument('--base', default=J.BASE_SHA); ap.add_argument('--argv'); ap.add_argument('--tmp')
    a = ap.parse_args()
    if a.worker:
        worker(a.worker, pickle.loads(bytes.fromhex(a.wargv)), a.out)
        return
    import torch
    top = subprocess.run(['git', '-C', HERE, 'rev-parse', '--show-toplevel'], capture_output=True, text=True, check=True).stdout.strip()
    git = lambda *c: subprocess.run(['git', '-C', top] + list(c), capture_output=True, check=True).stdout   # paths from the top
    old = os.path.join(tempfile.mkdtemp(prefix='qa29build_old_', dir=os.path.realpath(a.tmp)), 'classification')
    os.makedirs(old)
    base_py = [p for p in git('ls-tree', '--name-only', a.base, REL).decode().split() if p.endswith('.py') and '/' not in p[len(REL):]]
    if len(base_py) < 10 or f'{REL}train.py' not in base_py:
        raise SystemExit(f'the base commit {a.base} has no classification tree ({len(base_py)} .py files)')
    for p in base_py:                                              # the old tree: every top-level .py at the base commit
        open(os.path.join(old, p[len(REL):]), 'wb').write(git('show', f'{a.base}:{p}'))
    for d in ('forecasting', 'anomaly_detection'):
        os.symlink(os.path.realpath(os.path.join(HERE, '..', d)), os.path.join(os.path.dirname(old), d))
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
        t, n, msg, argv = ln.rstrip('\n').split('|', 3)
        if argv:
            L[t] = argv.split()
    sd = os.path.dirname(a.argv)
    q1 = [x.strip() for x in open(os.path.join(sd, 'q1.txt')) if x.strip()]
    q2 = [x.strip() for x in open(os.path.join(sd, 'q2.txt')) if x.strip()]
    if len(q1) != 1 or 'COND=rd_pop_lif_memd ' not in q1[0] or q1[0].split()[-1] != '42':
        raise SystemExit('q1 is not the F gate line')
    jq = next(j for j, l in enumerate(q2, 1) if 'COND=rd_pop_lif_spk_nqk ' in l and l.split()[-1] == '42')
    js = next(j for j, l in enumerate(q2, 1) if 'COND=rd_pop_lif_spk ' in l and l.split()[-1] == '42')
    W = os.path.join(os.path.realpath(a.tmp), 'w'); os.makedirs(W, exist_ok=True)

    def prep(t, name, extra=()):
        argv = list(L[t])
        e = argv.pop(0)
        if e != './train.py':
            raise SystemExit(f'{t}: not a train.py call ({e})')
        argv[argv.index('--log_dir') + 1] = os.path.join(W, 'log', name, 'MITBIH')   # as the runner: <suite>/MITBIH/<date>/...
        return argv + list(extra)
    R = {}
    R['F'] = run(HERE, prep('G1', 'F'), os.path.join(W, 'F.pt'))
    R['F_old'] = run(old, prep('G1', 'F_old'), os.path.join(W, 'F_old.pt'))
    R['Qs'] = run(HERE, prep(f'Q{js}', 'Qs'), os.path.join(W, 'Qs.pt'))
    R['Qs_old'] = run(old, prep(f'Q{js}', 'Qs_old'), os.path.join(W, 'Qs_old.pt'))
    R['QsN'] = run(HERE, prep(f'O{js}', 'QsN'), os.path.join(W, 'QsN.pt'))
    R['QKs'] = run(HERE, prep(f'Q{jq}', 'QKs'), os.path.join(W, 'QKs.pt'))
    R['X_memd'] = run(HERE, prep('G1', 'X_memd', ('--neo_key_neo', '1')), os.path.join(W, 'X_memd.pt'))
    R['X_nml'] = run(HERE, prep(f'Q{jq}', 'X_nml', ('--neo_memoryless',)), os.path.join(W, 'X_nml.pt'))
    f, fo, qs, qso, qsn, qk = R['F'], R['F_old'], R['Qs'], R['Qs_old'], R['QsN'], R['QKs']
    # b1 / b1'
    for tag, n_, o_ in (('F', f, fo), ('Qs', qs, qso)):
        ok(f'b1 {tag}: new = old (initial state_dict {len(n_["state"])} tensors, groups, RNG, eval output, step loss, parameters after it)',
           same_state(o_['state'], n_['state']) and o_['groups'] == n_['groups'] and same_rng(o_['rng'], n_['rng'])
           and torch.equal(o_['ye'], n_['ye']) and o_['loss'] == n_['loss'] and same_state(o_['after'], n_['after'])
           and not n_['k_from_kv'], f"loss {n_['loss']:.6f}")
    ok("b1' Qs (rd_pop_lif_spk) = nsmt4q_pop_lif_msn_sde (state, groups, RNG, eval output, step loss, parameters after it)",
       same_state(qs['state'], qsn['state']) and qs['groups'] == qsn['groups'] and same_rng(qs['rng'], qsn['rng'])
       and torch.equal(qs['ye'], qsn['ye']) and qs['loss'] == qsn['loss'] and same_state(qs['after'], qsn['after']))
    # b2
    ok('b2 QKs: initial state = Qs exactly (no new tensor), same parameter groups and RNG state',
       same_state(qk['state'], qs['state']) and qk['groups'] == qs['groups'] and same_rng(qk['rng'], qs['rng']) and qk['k_from_kv'])
    ok('b2 parameters: F 1,083,264, Qs 1,230,720, QKs 1,230,720', (f['nparam'], qs['nparam'], qk['nparam']) == (1083264, 1230720, 1230720),
       f"{f['nparam']} / {qs['nparam']} / {qk['nparam']}")
    # b3
    for tag, r in (('QKs', qk), ('Qs', qs)):
        c = r['cap']
        s = c['s']
        T = c['blk_in'].shape[0]
        se = s.transpose(0, 2).expand(T, -1, -1, -1).flatten(0, 1)
        hip = c['blk_in'].flatten(0, 1)
        binary = lambda t: bool(((t == 0) | (t == 1)).all())
        ok(f'b3 {tag} (training-mode forward): s, Q spikes and K spikes are 0 / 1 and not silent', binary(s) and binary(c['q'])
           and binary(c['k']) and float(s.mean()) > 0 and float(c['q'].mean()) > 0 and float(c['k'].mean()) > 0,
           f"rate s {float(s.mean()):.4f}, q {float(c['q'].mean()):.4f}, k {float(c['k'].mean()):.4f}")
        ok(f'b3 {tag}: q_linear input = s copied to every T_h step; v_linear input = the hippocampus block input',
           torch.equal(c['q_in'], se) and torch.equal(c['v_in'], hip) and not torch.equal(se, hip))
        if tag == 'QKs':
            ok('b3 QKs: k_linear input = s copied to every T_h step (= the q_linear input), not the hippocampus input',
               torch.equal(c['k_in'], se) and torch.equal(c['k_in'], c['q_in']) and not torch.equal(c['k_in'], hip))
            ok('b3 QKs: keys = the independent recomputation k_lif(k_bn(k_linear(s copied)))', r['rec'] is not None and torch.equal(r['rec'], c['k']))
        else:
            ok('b3 Qs: k_linear input = the hippocampus block input (= the v_linear input)', torch.equal(c['k_in'], hip) and torch.equal(c['k_in'], c['v_in']))
    ok('b3 Qs and QKs: same Neocortex spikes and queries on the first training-mode forward, different keys',
       torch.equal(qs['cap']['s'], qk['cap']['s']) and torch.equal(qs['cap']['q'], qk['cap']['q'])
       and not torch.equal(qs['cap']['k'], qk['cap']['k']),
       f"untrained eval outputs equal: {torch.equal(qs['ye'], qk['ye'])} (reported; the eval forward is silent at initialisation)")
    # b4
    nz = lambda t: t is not None and float(t.abs().sum()) > 0
    for tag, r in (('QKs', qk), ('Qs', qs)):
        g = r['grads']
        kw = [k for k in g if k.endswith('ssa.k_linear.weight')]
        tw = [k for k in g if k.startswith('time_block.Mem.') and k.endswith('w_in.weight')]
        ok(f'b4 {tag} step: k_linear ({len(kw)}) and the Neocortex w_in ({len(tw)}) get a non-zero gradient',
           len(kw) == 1 and nz(g[kw[0]]) and len(tw) == 2 and all(nz(g[k]) for k in tw),
           f"|grad k_linear| {float(g[kw[0]].abs().sum()) if kw and g[kw[0]] is not None else None:.4g}")
    ok('b4 the QKs step loss differs from the Qs step loss', qk['loss'] != qs['loss'], f"Qs {qs['loss']:.6f} QKs {qk['loss']:.6f} F {f['loss']:.6f}")
    # b5
    for tag, r, key, nro in (('F', f, False, True), ('Qs', qs, False, False), ('nsmt4q', qsn, False, False), ('QKs', qk, True, False)):
        rel = os.path.basename(os.path.dirname(r['log'])) + '_'
        ok(f'b5 {tag} run folder: _nkey {"present" if key else "absent"}, _nromemd {"present" if nro else "absent"}',
           (('_nkey_' in rel) == key) and (('_nromemd_' in rel) == nro), rel)
    # b6
    ok('b6 --neo_key_neo 1 on the memd model (F) is refused at construction', 'refused' in R['X_memd'], R['X_memd'].get('refused', '')[:90])
    ok('b6 --neo_key_neo 1 with --neo_memoryless is refused at construction', 'refused' in R['X_nml'], R['X_nml'].get('refused', '')[:90])
    # b7
    for tag, r, cond in (('F (gate)', f, J.POP), ('Qs', qs, J.QS), ('QKs', qk, J.QK)):
        c = r['cfg']
        d = dict(dir=c.get('save_result_path', ''), params=str(r['nparam']))
        pr = J.cfg_problems(c, d, J.sp(cond), '42')
        ok(f'b7 {tag}: the config save_arg writes = the registered config (manifest + switch + MANIFEST_EXC; run-specific keys)',
           pr == {}, str(dict(list(pr.items())[:4])))
    pr = J.cfg_problems(f['cfg'], dict(dir=f['cfg'].get('save_result_path', ''), params=str(f['nparam'])), J.sp(J.QS), '42')
    ok('b7 the F config judged as Qs is flagged (neo_readout, params)', 'neo_readout' in pr and 'model_params' in pr, str(sorted(pr)[:6]))
    # b8 (qa29 integration, prereg_draft section 10): the training path loads only base-commit files; no added file (qa29's own
    # checkers or the other streams' OTHER_NONTRAIN files) and the same module set in the old and the new tree
    nontrain = {p[len(REL):] for p in J.NONTRAIN if p.startswith(REL)}
    for tag, r in (('F', f), ('Qs', qs), ('nsmt4q', qsn), ('QKs', qk)):
        md = r['mods']
        ok(f'b8 {tag}: the {len(md)} modules the training path loads from this folder are base-commit files (none added, none NONTRAIN)',
           len(md) >= 5 and 'train.py' in md and all(x in old_py for x in md) and not set(md) & (set(added) | nontrain),
           ', '.join(md))
    ok('b8 F and Qs: the old tree loads the same modules as the new tree', fo['mods'] == f['mods'] and qso['mods'] == qs['mods'],
       f"old {len(fo['mods'])} / {len(qso['mods'])}, new {len(f['mods'])} / {len(qs['mods'])}; this checker loaded as "
       f"{f['self_names']} (excluded by path)")
    print(f'FAILED {len(FAIL)}: {FAIL}' if FAIL else 'ALL PASS', flush=True)
    raise SystemExit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
