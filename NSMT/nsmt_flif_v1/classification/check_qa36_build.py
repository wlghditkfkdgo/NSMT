"""MODI 2026-12-27 (qa36 / E38; pre-registered in docs/MODI_PROJECT_LOG.md): build / unit checks of the repeated-retrieval code
(retrieval.py, myModel / Forecaster rr options), the validation-only guards and the event functions of eval_qa36.py. GPU, a few
seconds; random inputs shaped like the registered runs (MIT-BIH 16/8: 24 tokens, ETT 8/4: 24 tokens) unless stated.

usage: python -I -B check_qa36_build.py <scratch folder for the throw-away run folders>
Prints one PASS / FAIL line per check and 'ALL PASS' (exit 0) or 'FAILED n' (exit 1).
  b1  parameter count / state_dict keys and shapes: fb, nou, inj = F (no module, parameter or buffer added), both tasks
  b2  fb / nou with r = 0 = F's own forward, bit-identical (eval and train mode), and the BN running statistics after one train-mode
      forward are identical (search 0 is F)
  b3  alpha = 0 (set after construction): fb r = 1 = r = 0, bit-identical (the second read starts from the same zero neuron state and
      recomputes the same query: no state crosses reads)
  b4  K / V are computed once per forward and equal the keys / values of F's own attention call (forward hooks on k_lif / v_lif)
  b5  the input currents of the searches: fb I_1 = U + alpha mean_T(H_0), nou I_1 = alpha mean_T(H_0), inj I_0 = U + alpha mean_T(E)
      (exact), E / U / K / V shared by the searches (one tensor each)
  b6  backpropagation of the final loss through every search: train mode, r = 1, d loss / d H_0 != 0 and d loss / d U differs from
      the same loss with the feedback detached
  b7  BN sharing: the BN modules a training forward calls are F's own (no other BN) and the calls per forward are: Neocortex layer
      BNs, q_bn, proj BN, MLP BNs r + 1 times; Neocortex emb_bn, hippocampus emb_bn, k_bn, v_bn once
  b8  configurations outside F's form are refused (rr with neo_memoryless / neo_shuffle / hippo_ssa / relative bias; inj with r 1)
  b9  cost: syops per sample of F, fb (r = 1) and inj on the same inputs (printed; fb / F reported, not judged here)
  v1  validation-only guards: dataloader.create_loader(train=False) and a *test* file name raise with VAL_ONLY; test.evaluation raises
  e1  eval_qa36 rank counts with ties (hand-made rows), event masks A / B on hand-made scores, the matched perturbation (the same
      multiset of changes per row, distinct non-event eligible targets, shortfall counted)
"""
import os
import sys
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)

RESULTS = []


def rec(name, ok, msg=''):
    RESULTS.append((name, bool(ok)))
    print(f"{'PASS' if ok else 'FAIL'} {name}{(' -- ' + msg) if msg else ''}", flush=True)


MIT = ('--model myModel --seed 42 --log_dir {L} --gating attn --attn SSA -s --print_epoch 1 -nd 0 -e 30 --warm_up_epoch 0 '
       '--num_channels 1 -bs 512 -lr 0.01 --max_lr 0.005 -emb 384 -nh 8 --mlp_ratios 1 --layers 1 --keep_ratio 0.15 --time_layers 2 '
       '--alpha 0 --patch_size 32 --no-bias --scheduler cosine --data UEA --data_path ECG --seq_len 187 --root_path /nonexistent '
       '--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query '
       '--neo_grad 1.0 --neo_res ms --neuron_all lif --neo_readout memd --mitbih_val --ssa_pe 0 --wd_exclude_1d 1 '
       '--patch_size 16 --token_step 8 --token_pad 1 --token_lpad 8 --val_only 1')
ETT = ('--log_dir {L} --seed 42 -s -nd 0 --gating attn --no-bias --scheduler reduce -e 50 --warm_up_epoch 0 --layers 1 --tau 2.0 '
       '--weight_decay 0.06 --data ETTh1 --data_path ETTh1.csv --root_path /nonexistent --seq_len 96 '
       '--patch_size 8 -emb 32 -nh 2 --mlp_ratios 1 --time_layers 2 -lr 0.0005 -bs 64 '
       '--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query '
       '--neo_grad 1.0 --neo_res ms --neuron_all lif --neo_readout memd --head_wd 10 --ssa_pe 0 --wd_exclude_1d 1 --val_only 1')


def build(task, extra, logd, seed=42):
    from config import Config, parse_arguments, set_random_seed
    from load_model import LOAD_MODEL
    argv = (MIT if task == 'mit' else ETT).format(L=logd).split() + extra.split() + ['--tag', f'chk{abs(hash(extra)) % 10 ** 6}', 'seed42']
    old = sys.argv
    sys.argv = ['x'] + argv
    try:
        cfg = parse_arguments()
    finally:
        sys.argv = old
    a = Config(); a.set_args(cfg)
    if task == 'ett':
        a.num_classes, a.num_channels = 1, 1
    set_random_seed(seed)
    m = LOAD_MODEL[a.model](a, True)
    if task == 'ett':
        from forecast_wrap import Forecaster
        m = Forecaster(m, a.embed_dim, 96, bias=a.bias, head_kind='flat', seq_len=96, head_dropout=0.1, shuffle_seed=seed)
    return m.cuda(), a


def inputs(task, B=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    if task == 'mit':
        return torch.randn(B, 187, generator=g).cuda()
    return torch.randn(B, 96, 7, generator=g).cuda()


def inner(m):
    return m.inner if hasattr(m, 'inner') else m


def out_of(task, m, x):
    o = m(x)
    return o[0] if isinstance(o, tuple) else o


def bn_stats(m):
    return {k: v.clone() for k, v in m.state_dict().items() if 'running_' in k or 'num_batches' in k}


def same_sd(a, b):
    if a.keys() != b.keys():
        return False
    return all(torch.equal(a[k], b[k]) for k in a)


def tokens(task, m, x):
    mm = inner(m)
    if task == 'mit':
        x3 = x.unsqueeze(1)
        p, n = mm._tokens_mc(x3)
        return p, n, x3.clone().detach()
    B, L, C = x.shape
    means = x.mean(1, keepdim=True).detach()
    xc = x - means
    sd = torch.sqrt(torch.var(xc, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
    z = (xc / sd).permute(0, 2, 1).reshape(B * C, 1, L)
    p, n = mm._tokens_mc(z)
    return p, n, z.clone().detach()


def main():
    logd = sys.argv[1]
    os.makedirs(logd, exist_ok=True)
    import retrieval as rr
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':16:8')
    torch.use_deterministic_algorithms(True)
    for task in ('mit', 'ett'):
        F, _ = build(task, '', logd)
        mods = {k: build(task, f'--rr_mode {k} --rr_r {0 if k == "inj" else 1}', logd)[0] for k in ('fb', 'nou', 'inj')}
        sdF = F.state_dict()
        # b1
        for k, m in mods.items():
            sd = m.state_dict()
            okk = sd.keys() == sdF.keys() and all(sd[q].shape == sdF[q].shape for q in sd)
            nF = sum(p.numel() for p in F.parameters()); nm = sum(p.numel() for p in m.parameters())
            same_init = all(torch.equal(sd[q], sdF[q]) for q in sd)
            rec(f'b1 {task} {k}: same parameters / buffers as F', okk and nF == nm and same_init, f'{nm} parameters, same init {same_init}')
        x = inputs(task)
        # b2
        for k in ('fb', 'nou'):
            m = mods[k]
            m.load_state_dict(sdF)
            im = inner(m)
            im.rr_eval_r = 0
            F.eval(); m.eval(); F.train_mode = m.train_mode = 'testing'
            with torch.no_grad():
                e_ok = torch.equal(out_of(task, F, x), out_of(task, m, x))
            F.train(); m.train(); F.train_mode = m.train_mode = 'training'
            F.load_state_dict(sdF); m.load_state_dict(sdF)
            torch.manual_seed(5); oF = out_of(task, F, x)
            torch.manual_seed(5); om = out_of(task, m, x)
            t_ok = torch.equal(oF, om) and same_sd(bn_stats(F), bn_stats(m))
            im.rr_eval_r = None
            rec(f'b2 {task} {k} r=0 = F (eval / train outputs, BN statistics)', e_ok and t_ok, f'eval {e_ok} train {t_ok}')
        F.load_state_dict(sdF)
        # b3
        m = mods['fb']; im = inner(m); m.load_state_dict(sdF)
        m.eval(); m.train_mode = 'testing'
        with torch.no_grad():
            im.rr_alpha = 0.0
            im.rr_eval_r = 1; o1 = out_of(task, m, x)
            im.rr_eval_r = 0; o0 = out_of(task, m, x)
            im.rr_alpha = 0.25; im.rr_eval_r = None
        rec(f'b3 {task} alpha 0: r=1 = r=0 (no state crosses reads)', torch.equal(o0, o1))
        # b4 / b5
        with torch.no_grad():
            got = []
            s = im.data_block[0].ssa
            hs = [s.k_lif.register_forward_hook(lambda mod, i, o: got.append(('k', o.clone()))),
                  s.v_lif.register_forward_hook(lambda mod, i, o: got.append(('v', o.clone())))]
            F.eval(); F.train_mode = 'testing'
            sF = inner(F).data_block[0].ssa
            hF = [sF.k_lif.register_forward_hook(lambda mod, i, o: got.append(('Fk', o.clone()))),
                  sF.v_lif.register_forward_hook(lambda mod, i, o: got.append(('Fv', o.clone())))]
            out_of(task, F, x)
            p, n, org = tokens(task, m, x)
            tr = []
            rr.rr_hippo(im, p, n, org, r=2, trace=tr)
            for h in hs + hF:
                h.remove()
            kinds = [g[0] for g in got]
            Kref = dict(got)['Fk']; Vref = dict(got)['Fv']
            T, B, N, C = Kref.shape
            K, V = tr[0]['K'], tr[0]['V']
            kv_ok = (kinds.count('k') == 1 and kinds.count('v') == 1
                     and torch.equal(K, Kref.reshape(T, B, N, s.num_heads, C // s.num_heads).permute(0, 1, 3, 2, 4))
                     and torch.equal(V, Vref.reshape(T, B, N, s.num_heads, C // s.num_heads).permute(0, 1, 3, 2, 4)))
            rec(f'b4 {task} K / V once per forward (r=2), = F attention keys / values', kv_ok, f'k_lif calls {kinds.count("k")}')
            U, E = tr[0]['U'], tr[0]['E']
            fb_ok = torch.equal(tr[2]['I'], U + 0.25 * rr.mean_T(tr[1]['H'])) and torch.equal(tr[3]['I'], U + 0.25 * rr.mean_T(tr[2]['H'])) \
                and torch.equal(tr[1]['I'], U)
            mn = mods['nou']; mn.load_state_dict(sdF); mn.eval(); mn.train_mode = 'testing'
            trn = []
            rr.rr_hippo(inner(mn), p, n, org, r=1, trace=trn)
            nou_ok = torch.equal(trn[2]['I'], 0.25 * rr.mean_T(trn[1]['H'])) and torch.equal(trn[1]['I'], trn[0]['U'])
            mi = mods['inj']; mi.load_state_dict(sdF); mi.eval(); mi.train_mode = 'testing'
            tri = []
            rr.rr_hippo(inner(mi), p, n, org, trace=tri)
            inj_ok = len(tri) == 2 and torch.equal(tri[1]['I'], tri[0]['U'] + 0.25 * rr.mean_T(tri[0]['E']))
            shp = tuple(rr.mean_T(E).shape) == tuple(U.shape)
            rec(f'b5 {task} input currents (fb / nou / inj), mean_T on the token axis', fb_ok and nou_ok and inj_ok and shp,
                f'fb {fb_ok} nou {nou_ok} inj {inj_ok} shape {tuple(U.shape)}')
        # b6
        m.train(); m.train_mode = 'training'; m.load_state_dict(sdF)
        p, n, org = tokens(task, m, x)
        def loss_of(detach_fb):
            tr = []
            orig = rr.mean_T
            if detach_fb:                                           # fb mode: mean_T is applied to H only
                rr.mean_T = lambda X: orig(X).detach()
            try:
                H, _ = rr.rr_hippo(im, p, n, org, r=1, trace=tr)
            finally:
                if detach_fb:
                    rr.mean_T = orig
            for t in tr[1:]:
                t['H'].retain_grad()
            tr[0]['U'].retain_grad()
            L = H.float().pow(2).mean() + H.mean(0).sum() * 1e-3
            L.backward()
            return tr
        im.zero_grad(set_to_none=True)
        trA = loss_of(False)
        g0 = trA[1]['H'].grad
        gU = trA[0]['U'].grad.clone()
        im.zero_grad(set_to_none=True)
        trB = loss_of(True)
        gU2 = trB[0]['U'].grad.clone()
        bp_ok = g0 is not None and float(g0.abs().sum()) > 0 and not torch.equal(gU, gU2)
        rec(f'b6 {task} the final loss reaches search 0 through the feedback', bp_ok,
            f'|dL/dH0| {float(g0.abs().sum()) if g0 is not None else None:.3e}')
        # b7
        import torch.nn as nn
        calls = {}
        hs = []
        names = {mod: nm for nm, mod in im.named_modules()}
        for mod in im.modules():
            if isinstance(mod, nn.modules.batchnorm._BatchNorm):
                hs.append(mod.register_forward_hook(lambda mod, i, o: calls.__setitem__(names[mod], calls.get(names[mod], 0) + 1)))
        m.train(); m.train_mode = 'training'
        out_of(task, m, x)
        for h in hs:
            h.remove()
        callsF = {}
        namesF = {mod: nm for nm, mod in inner(F).named_modules()}
        hs = [mod.register_forward_hook(lambda mod, i, o: callsF.__setitem__(namesF[mod], callsF.get(namesF[mod], 0) + 1))
              for mod in inner(F).modules() if isinstance(mod, nn.modules.batchnorm._BatchNorm)]
        F.train(); F.train_mode = 'training'
        out_of(task, F, x)
        for h in hs:
            h.remove()
        twice = {k for k in callsF if k.startswith('time_block.') or (k.startswith('data_block.') and not k.endswith(('ssa.k_bn', 'ssa.v_bn')))}
        once = set(callsF) - twice
        bn_ok = (set(calls) == set(callsF) and all(calls[k] == 1 for k in once) and all(calls[k] == 2 for k in twice)
                 and all(v == 1 for v in callsF.values()) and any(k.endswith('q_bn') for k in twice)
                 and any(k.startswith('time_block') for k in twice) and any(k.startswith('encoding_neo') for k in once))
        rec(f'b7 {task} BN modules shared, calls per forward (r=1)', bn_ok,
            f'once {sorted(once)}; twice {sorted(twice)}')
        F.load_state_dict(sdF)
    # b8
    bad = {'memoryless': '--rr_mode fb --neo_memoryless', 'shuffle': '--rr_mode fb --neo_shuffle', 'bias': '--rr_mode fb --ssa_pe 1',
           'inj r1': '--rr_mode inj --rr_r 1', 'fb r0': '--rr_mode fb --rr_r 0'}
    for k, extra in bad.items():
        try:
            build('mit', extra, logd)
            rec(f'b8 refuses {k}', False)
        except (NotImplementedError, ValueError) as e:
            rec(f'b8 refuses {k}', True, str(e)[:90])
    try:
        from config import Config, parse_arguments
        old = sys.argv
        sys.argv = ['x'] + '--model myModel --hippo_ssa --hippo_T 4 --neuron_all lif --rr_mode fb --log_dir {L} --tag q seed42'.format(L=logd).split()
        try:
            cfg = parse_arguments()
        finally:
            sys.argv = old
        a = Config(); a.set_args(cfg)
        from load_model import LOAD_MODEL
        LOAD_MODEL[a.model](a, True)
        rec('b8 refuses hippo_ssa', False)
    except (NotImplementedError, ValueError) as e:
        rec('b8 refuses hippo_ssa', True, str(e)[:90])
    # b9
    from syops import get_model_complexity_info
    from syops.ops import LIF_syops_counter_hook
    from neurons import LIFNeuron, FLIFNeuron
    from utils import get_energy_consumption
    xs = [inputs('mit', 16, s).cpu() for s in range(2)]
    dl = [(x, torch.zeros(len(x), dtype=torch.long)) for x in xs]
    en = {}
    for k, extra in (('F', ''), ('fb', '--rr_mode fb --rr_r 1'), ('inj', '--rr_mode inj --rr_r 0')):
        m, _ = build('mit', extra, logd)
        m.eval(); m.train_mode = 'testing'
        with open(os.devnull, 'w') as fo:
            ops, _, _ = get_model_complexity_info(model=m, input_res=((187,),), dataloader=dl, as_strings=False, print_per_layer_stat=True,
                                                  verbose=False, ost=fo, custom_modules_hooks={LIFNeuron: LIF_syops_counter_hook,
                                                                                              FLIFNeuron: LIF_syops_counter_hook})
        en[k] = get_energy_consumption(O_ac=ops[1], O_mac=ops[2], unit='u')
    rec('b9 mit syops energy per sample (uJ, init weights, random input)', en['fb'] > en['F'],
        ' '.join(f'{k} {v:.4f}' for k, v in en.items()) + f'; fb / F {en["fb"] / en["F"]:.3f}, inj / F {en["inj"] / en["F"]:.3f}')
    # v1
    import dataloader as dlm, test as tm
    dlm.VAL_ONLY = True; tm.VAL_ONLY = True
    try:
        try:
            dlm.create_loader(train=False, batch_size=4, data_root='/nonexistent/5class_mitbih_test_3_187.csv')
            r1 = False
        except RuntimeError:
            r1 = True
        try:
            dlm.create_loader(train=True, batch_size=4, data_root='/nonexistent/x_test.csv')
            r2 = False
        except RuntimeError:
            r2 = True
        try:
            tm.evaluation(types.SimpleNamespace())
            r3 = False
        except RuntimeError:
            r3 = True
    finally:
        dlm.VAL_ONLY = False; tm.VAL_ONLY = False
    rec('v1 val_only guards (test loader, *test* file, evaluation())', r1 and r2 and r3, f'{r1} {r2} {r3}')
    # e1
    import eval_qa36 as ev
    c = torch.tensor([[[3., 1., 3., 0., 2.]]])
    el = torch.tensor([[[True, True, True, False, True]]])
    n, gt, ge = ev.rank_counts(c, el)
    r_ok = n.item() == 4 and gt[0, 0].tolist() == [0, 3, 0, 4, 2] and ge[0, 0].tolist()[:3] == [2, 4, 2] and ge[0, 0, 4].item() == 3
    S1 = torch.zeros(1, 1, 1, 2, 8)
    S2 = torch.zeros(1, 1, 1, 2, 8)
    S1[..., 0, :] = torch.tensor([8., 7., 6., 5., 4., 3., 2., 1.])            # row 0: key 7 weakest in search 1
    S2[..., 0, :] = torch.tensor([1., 2., 3., 4., 5., 6., 7., 9.])            # ... and strongest in search 2 -> B; keys 6, 5 too
    S1[..., 1, :] = torch.tensor([0., 1., 1., 1., 1., 1., 1., 1.])            # row 1: key 0 zero in search 1, active in search 2 -> A
    S2[..., 1, :] = torch.tensor([1., 1., 1., 1., 1., 1., 1., 1.])
    K = torch.ones(1, 1, 1, 8, 4); V = torch.ones(1, 1, 1, 8, 4)
    elm, evA, evB = ev.event_masks(S1, S2, K, V)
    eA = evA[0, 0, 0].tolist(); eB = evB[0, 0, 0].tolist()
    m_ok = eA[1] == [True] + [False] * 7 and not any(eA[0]) and eB[0] == [False] * 6 + [True, True] and not any(eB[1])
    g = torch.Generator().manual_seed(0)
    S2c, ap, tot, na, nt = ev.matched_perturbation(S1, S2, evB, elm, g)
    P = (S2c - S2)[0, 0, 0, 0]
    dl_ev = sorted((S1 - S2)[0, 0, 0, 0][evB[0, 0, 0, 0]].tolist())
    tgt = (P != 0) & ~evB[0, 0, 0, 0]
    p_ok = (sorted(P[P != 0].tolist()) == sorted(v for v in dl_ev if v != 0) and int(tgt.sum()) == 2 and not bool((P != 0)[evB[0, 0, 0, 0]].any())
            and na == 2 and nt == 2 and abs(ap - tot) < 1e-6)
    ev_short = torch.zeros_like(evB); ev_short[..., 0, :7] = True            # 7 events, 1 non-event key: shortfall 6
    _, ap2, tot2, na2, nt2 = ev.matched_perturbation(S1, S2, ev_short, elm, g)
    s_ok = na2 == 1 and nt2 == 7 and ap2 < tot2
    rec('e1 rank counts / event masks / matched perturbation', r_ok and m_ok and p_ok and s_ok, f'rank {r_ok} masks {m_ok} perturb {p_ok} shortfall {s_ok}')
    nfail = sum(1 for _, ok in RESULTS if not ok)
    print('ALL PASS' if nfail == 0 else f'FAILED {nfail}', flush=True)
    sys.exit(0 if nfail == 0 else 1)


if __name__ == '__main__':
    main()
