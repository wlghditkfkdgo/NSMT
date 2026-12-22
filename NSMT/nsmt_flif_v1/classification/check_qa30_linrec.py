"""MODI 2026-12-23 (qa30, part 1): checks of the exact linear recurrence of the alpha = 1 population branch path (--neo_linrec 1,
neurons.PopulationFLIF.enable_linrec). No training; random weights, or stored checkpoints read only.

    v_{t+1} = b_0 F_t + sum_{j<t} b_{t-j} F_j  (FLIFNeuron.integrate, alpha 1: b_d = b_0 = h)   ==   v_{t+1} = v_t + b_0 F_t

Sections (each writes one JSON line to <out>/<section>.jsonl and prints a short PASS / FAIL table; any FAIL -> exit 1):
  neuron    PopulationFLIF alone, N = 6, 11, 24, 83, 100, 250: float64 (CPU) and float32 (GPU); spikes, soma pre-reset membrane, branch
            states, aux statistics, gradients wrt the input current, the soma mix weights (and tau_eps); variants init_first,
            per-member currents, tau_eps, learnable tau, return_aux, layers.spikes_and_charge; refusals; default path untouched.
  model     whole models, same weights, flag off vs on, eval and train mode (logits, Neocortex query source, every parameter gradient):
            MIT-BIH F (stored config, N = 11 and seq_len rescaled to N = 24 / 83 / 100), SHD F / M / S / P / L (700-dim tokens,
            D 128, N = 100), ETT F (stored config, N = 24), E18 F (stored config: prefix 240 + recent 96 = 59 + 24 = 83 Neocortex steps);
            float64 and float32; SHD also with model.train() + train_mode 'testing' (the SHD training forward, BD P2-3).
            Status (BD P2-3): PASS = no spike flip and every compared quantity within the tolerance; any spike flip in a model = FAIL.
  stored    default-path parity on stored outputs (flag off must reproduce the logged metric within the existing gate tolerances:
            MIT-BIH macro-F1 <= 1e-6, ETT MSE / MAE <= 2e-6), and the same checkpoint with the flag on (reported; prediction agreement).
            BD P1-6: these are full-test evaluations of already-reported checkpoints (MIT-BIH 32,833, ETTh1 2,785 windows); the flag-off
            pass is the parity the logged values need, the flag-on pass is an extra numerical comparison (no decision uses either).
  reload    BD P2-2: train_shd_qa30.load_selected on a copy of a finished SHD smoke run whose best+model.pt is replaced by other
            weights: the model is rebuilt from config.pt with the flag decided before the build, checkpoint.pth (not best+model.pt)
            is loaded strictly, the coefficients are re-checked (a checkpoint whose b differs is refused); flag 1 vs 0 on the first
            64 validation-speaker samples (no test sample is read).
  reset     boundary reset: predictor form with u_b <- 0 only (incomplete), predictor with u_b <- 0 and history F_{<b} <- 0, linear
            form with u_b <- 0; against a fresh start at b (branches 0, soma carried).
  bench     forward + backward time and peak memory, flag off vs on (GPU; neuron and model level).
Neuron status (BD P2-3): PASS = no spike flip, membrane (all rows), gradients and aux statistics within the tolerance; FLIP-NOTED =
float32 only, with spike flips inside limits fixed in the BD round after round 1 had seen 5 flips (flip rate <= 1e-4, rows without a
flip >= 99 %, membrane on those rows <= TOL32, all rows <= 0.5, gradients <= 0.1, everything finite); FAIL otherwise (float64 flips
always FAIL). Flips, affected rows, membrane error on all / clean rows and gradient error are printed for every row.
usage (classification folder): python -I -B check_qa30_linrec.py <section> [--out DIR]
"""
import argparse
import copy
import json
import math
import os
import sys
import time
from types import SimpleNamespace as NS

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.append(os.path.join(HERE, '..', 'forecasting'))
import torch  # noqa: E402

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

import neurons as NR  # noqa: E402
from neurons import PopulationFLIF, enable_linrec  # noqa: E402
import layers as LY  # noqa: E402

ROOT = '/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT'
MB_F42 = (ROOT + '/nsmt_flif_v1/classification/log/flif-v1-mitbih-rd/MITBIH/261128/261128+rd_pop_lif_memd_lr0.01_v0_wdx+seed42+model+myModel'
          '+keep_ratio+0.15+patch_size+32+time_num_layers+2+embed_dim+384+num_heads+8+alpha+0.0+mlp_ratios+1.0+epoch+30+lr+0.01+gating+attn/'
          'seed42_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4_nope_xaquery_ng1_nresms_nalif_psi0.5_nromemd_wdx')
MB_F42_F1 = 0.919580                    # results/flif-v1-mitbih-rd/raw.txt (sha ebcf18399), the qa16-registered stored row
ETT_F42 = (ROOT + '/nsmt_flif_v1/forecasting/log/flif-v1-ett-hd01-repro/ETTh1/p96/261208/261208+rd_pop_lif_memd_hwd10+seed42+model+myModel'
           '+keep_ratio+0.15+patch_size+8+time_num_layers+2+embed_dim+32+num_heads+2+alpha+0.1+mlp_ratios+1.0+epoch+50+lr+0.0005+gating+attn/'
           'seed42_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4_nope_xaquery_ng1_nresms_nalif_psi0.5_nromemd_wdx_hwd10_vpe4')
ETT_F42_MSE, ETT_F42_MAE = 0.379023, 0.387210   # forecasting/results/flif-v1-ett-hd01-repro/raw.txt (sha 024e4ef91)
E18_F42 = ('/dev/shm/claude_scratch_29521dc8/wt-qa17/NSMT/nsmt_flif_v1/forecasting/log/flif-v1-ett-qa17e18/ETTh2/p96/261216/'
           '261216+rd_pop_lif_memd_hwd10_pf240neo+seed42+model+myModel+keep_ratio+0.15+patch_size+8+time_num_layers+1+embed_dim+64+num_heads+8'
           '+alpha+0.1+mlp_ratios+0.5+epoch+100+lr+0.0005+gating+attn/seed42_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4_xaquery_ng1_nresms_nalif'
           '_psi0.5_nromemd_wdx_hwd10_vpe4')
E18_F42_MSE, E18_F42_MAE = 0.296321, 0.340021    # wt-qa17 forecasting/results/flif-v1-ett-qa17e18/raw.txt (sha 713b3c335), prefix real
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
# documented tolerances (relative to the largest magnitude of the compared tensor)
TOL64 = 1e-10          # float64: rounding of a different summation order, over <= 250 steps
TOL32 = 2e-4           # float32, continuous quantities on rows without a spike flip (see the check record)
# BD P2-3: limits of FLIP-NOTED (float32 neuron rows with spike flips), fixed in the BD round (after round 1: 5 / 409,600 flips,
# rows without a flip 99.98 %, membrane all rows 5.6e-2, gradient 3.3e-2)
FLIP_RATE_MAX, CLEAN_MIN, FLIP_VALL_MAX, FLIP_GRAD_MAX = 1e-4, 0.99, 0.5, 0.1
FAILS, NOTED = [], []


def rel(a, b):
    a, b = a.detach().double(), b.detach().double()
    return float((a - b).abs().max() / (1. + b.abs().max())) if a.numel() else 0.


def check(name, ok, detail=''):
    print(f'  {"PASS" if ok else "FAIL"}  {name}  {detail}')
    if not ok:
        FAILS.append(name)
    return bool(ok)


def status(name, st, detail=''):
    """BD P2-3: PASS / FLIP-NOTED / FAIL"""
    print(f'  {st:10s}  {name}  {detail}')
    if st == 'FAIL':
        FAILS.append(name)
    elif st == 'FLIP-NOTED':
        NOTED.append(name)
    return st


def neuron_status(r, f64, tl):
    vals = [r['v_rel'], r['v_rel_all']] + list(r['grad_rel']) + ([r['aux_rel']] if 'aux_rel' in r else [])
    base = all(math.isfinite(v) for v in vals) and r['v_t0_bitwise'] and r['v_rel'] <= tl
    if r['variant'] == 'aux':
        base = base and r['aux_keys_same'] and r['coeff_none']
    if r['spike_flips'] == 0:
        ok = base and r['v_rel_all'] <= tl and max(r['grad_rel']) <= tl and r.get('aux_rel', 0.) <= tl
        return 'PASS' if ok else 'FAIL'
    if f64:
        return 'FAIL'
    lim = (r['spike_flip_rate'] <= FLIP_RATE_MAX and r.get('clean_rows', 0.) >= CLEAN_MIN and r['v_rel_all'] <= FLIP_VALL_MAX
           and max(r['grad_rel']) <= FLIP_GRAD_MAX)
    return 'FLIP-NOTED' if base and lim else 'FAIL'


def put(out, section, row):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f'{section}.jsonl'), 'a') as f:
        f.write(json.dumps(row, sort_keys=True) + '\n')


# ------------------------------------------------------------------------------------------------------------------- neuron
def pop(D, T, dtype, **kw):
    n = LY.build_neo_neuron('pop_lif', D, T, 'ND', pop_soma_init=0.5, **kw).neuron
    return n.to(dtype)


def neuron_run(n, x, analog='pre', aux=False):
    if aux:
        s, a = n(x, return_aux=True, analog=analog)
        return s, a['analog'], a
    s, a = n(x, analog=analog)
    return s, a['analog'], None


def neuron_pair(T, B, D, dtype, dev, variant='base', seed=0):
    g = torch.Generator().manual_seed(1000 + T + seed)
    kw = {}
    if variant == 'tau_eps':
        kw['tau_eps'] = 'unit'
    if variant == 'learn_tau':
        kw['learn_tau'] = True
    n0 = pop(D, T, dtype, **kw)
    with torch.no_grad():                                        # mix weights / eps away from their initial values
        n0.soma.weight.add_(0.2 * torch.randn(n0.soma.weight.shape, generator=g, dtype=torch.float64).to(dtype))
        if variant == 'tau_eps':
            n0.tau_eps.add_(0.5 * torch.randn(n0.tau_eps.shape, generator=g, dtype=torch.float64).to(dtype))
    if variant == 'init_first':
        n0.init_first = True
    n0 = n0.to(dev)
    n1 = copy.deepcopy(n0)
    n1.enable_linrec()
    shape = (T, B, D, n0.num_members) if variant == 'members' else (T, B, D)
    x = (1.2 * torch.randn(shape, generator=g, dtype=torch.float64) + 0.6).to(dtype).to(dev)
    return n0, n1, x


def compare_neuron(T, B, D, dtype, dev, variant='base'):
    n0, n1, x = neuron_pair(T, B, D, dtype, dev, variant)
    analog = 'members' if variant == 'members_out' else 'pre'
    aux = variant == 'aux'
    r = dict(T=T, B=B, D=D, dtype=str(dtype), dev=dev, variant=variant)
    xs = []
    outs = []
    for n in (n0, n1):
        xi = x.clone().requires_grad_(True)
        s, v, a = neuron_run(n, xi, analog=analog, aux=aux)
        g = torch.Generator().manual_seed(7)
        w1 = torch.randn(v.shape, generator=g, dtype=torch.float64).to(v.dtype).to(dev)
        w2 = torch.randn(s.shape, generator=g, dtype=torch.float64).to(s.dtype).to(dev)
        loss = (v * w1).sum() + (s * w2).sum()
        params = [p for p in n.parameters() if p.requires_grad]
        grads = torch.autograd.grad(loss, [xi] + params)
        outs.append((s.detach(), v.detach(), a, grads))
        xs.append(xi)
    (s0, v0, a0, g0), (s1, v1, a1, g1) = outs
    flip = (s0 != s1)
    r['spike_flip_rate'] = float(flip.double().mean())
    r['spike_flips'] = int(flip.sum())
    if analog == 'pre':                                          # rows (batch, unit) without any flip over the sequence
        clean = ~flip.any(0)                                     # [B, D]
        r['clean_rows'] = float(clean.double().mean())
        r['v_rel'] = rel(v1[:, clean], v0[:, clean]) if bool(clean.any()) else 0.
        r['v_rel_all'] = rel(v1, v0)
    else:
        r['v_rel'] = r['v_rel_all'] = rel(v1, v0)
    r['v_t0_bitwise'] = bool(torch.equal(v1[0], v0[0]))
    r['grad_rel'] = [rel(a, b) for a, b in zip(g1, g0)]
    if aux:
        keys = ('state', 'voltage') + NR.KEEP
        r['aux_rel'] = max(rel(a1[k], a0[k]) for k in keys)
        r['aux_keys_same'] = bool(set(a1) == set(a0) and torch.equal(a1['has_history'], a0['has_history'])
                                  and all(torch.equal(a1[k], a0[k]) for k in NR.KEEP))
        r['coeff_none'] = bool(all(c is None for c in a1['coeff']))
    return r


def section_neuron(out):
    print('[neuron] PopulationFLIF alone')
    tol = {torch.float64: TOL64, torch.float32: TOL32}
    # structure: the default path does not run any new code
    n = pop(8, 16, torch.float32)
    check('class method unchanged (PopulationFLIF.integrate is FLIFNeuron.integrate)', PopulationFLIF.integrate is NR.FLIFNeuron.integrate)
    check('default neuron has no instance integrate', 'integrate' not in n.__dict__ and not getattr(n, 'linrec', False))
    n.enable_linrec()
    check('enabled neuron: instance integrate', n.__dict__.get('integrate') is not None and n.linrec)
    h = n.new_history()
    u = torch.zeros(2, 8, 4)
    for t in range(3):
        F, _ = n.rhs(u, torch.randn(2, 8))
        u, c, _ = n.integrate(t, u, F, None, h)
    check('linrec stores no increments (history F empty)', h['F'] == [] and c is None)
    # refusals
    def refused(fn):
        try:
            fn()
        except NotImplementedError:
            return True
        return False
    check('refuse pop_flif alpha 0.5', refused(lambda: LY.build_neo_neuron('pop_flif', 8, 16, 'ND', alpha=.5).neuron.enable_linrec()))
    check('refuse finite memory', refused(lambda: LY.build_neo_neuron('pop_lif', 8, 16, 'ND', memory=4).neuron.enable_linrec()))
    check('refuse soma none (firing members)', refused(lambda: LY.build_neo_neuron('pop_lif', 8, 16, 'ND', pop_soma='none').neuron.enable_linrec()))
    check('refuse pop_rec (RecurrentPopulationFLIF)', refused(lambda: LY.build_neo_neuron('pop_rec', 8, 16, 'ND').neuron.enable_linrec()))
    check('refuse SelectivePopulationFLIF', refused(lambda: NR.SelectivePopulationFLIF(8, q=1., alpha=1., max_length=16).enable_linrec()))
    check('refuse step != 1 coefficients? (b_d = h still equal -> allowed)',
          not refused(lambda: LY.build_neo_neuron('pop_lif', 8, 16, 'ND', step=.5).neuron.enable_linrec()))
    check('model without population neuron refused', refused(lambda: enable_linrec(torch.nn.Sequential(NR.LIFNeuron(4)))))
    check('model with one non-exact population neuron refused',
          refused(lambda: enable_linrec(torch.nn.ModuleList([pop(4, 8, torch.float32), LY.build_neo_neuron('pop_flif', 4, 8, 'ND', alpha=.5).neuron]))))
    # BD P2-1: all or none, an installed integrator, the coefficient table, the exact type, a stale table at run time
    good, bad = pop(4, 8, torch.float32), LY.build_neo_neuron('pop_flif', 4, 8, 'ND', alpha=.5).neuron
    refused(lambda: enable_linrec(torch.nn.ModuleList([good, bad])))
    check('mixed model: nothing switched (all or none)', not getattr(good, 'linrec', False) and 'integrate' not in good.__dict__)
    n = pop(4, 8, torch.float32); n.integrate = lambda *a, **k: None
    check('refuse an already installed instance integrator', refused(n.enable_linrec))
    n = pop(4, 8, torch.float32); n.enable_linrec()
    check('refuse enabling twice', refused(n.enable_linrec))
    for what, fn in (('b_3 != b_0', lambda b: b.__setitem__(3, b[3] + 1e-3)), ('b = 2 h', lambda b: b.mul_(2.)),
                     ('b_0 = inf', lambda b: b.__setitem__(0, float('inf'))), ('b <= 0', lambda b: b.mul_(-1.))):
        n = pop(4, 8, torch.float32)
        with torch.no_grad():
            fn(n.b)
        check(f'refuse a coefficient table with {what}', refused(n.enable_linrec))
    n = pop(4, 8, torch.float32)
    n.__class__ = type('SubPop', (PopulationFLIF,), {})
    check('refuse a PopulationFLIF subclass (exact type only)', refused(n.enable_linrec))
    n = pop(4, 8, torch.float32); n.enable_linrec()
    with torch.no_grad():
        n.b.mul_(2.)
    try:
        n(torch.randn(8, 2, 4), analog='pre'); stale = False
    except RuntimeError:
        stale = True
    check('stale table after enabling (b replaced) -> RuntimeError at t = 0', stale)
    from load_model import LOAD_MODEL as LM
    for k in ('neoMixer', 'streamMixer'):
        try:
            LM[k](NS(neo_linrec=1), True); ok = False
        except NotImplementedError:
            ok = True
        check(f'load_model {k} refuses --neo_linrec 1 (myModel only)', ok and getattr(LM[k], '__wrapped__', None) is not None)
    check('load_model myModel is not wrapped (the linrec switch is inside load_mymodel)', not hasattr(LM['myModel'], '__wrapped__'))
    # equivalence
    rows = []
    for dtype, dev, B, D in ((torch.float64, 'cpu', 6, 32), (torch.float32, DEV, 32, 128)):
        for T in (6, 11, 24, 83, 100, 250):
            for variant in (('base', 'aux', 'init_first', 'members', 'tau_eps', 'learn_tau', 'members_out') if T in (11, 100) else ('base',)):
                r = compare_neuron(T, B, D, dtype, dev, variant)
                rows.append(r)
                r['status'] = neuron_status(r, dtype == torch.float64, tol[dtype])
                put(out, 'neuron', r)
                status(f'{str(dtype)[6:]} T={T} {variant}', r['status'],
                       f"flips {r['spike_flips']} ({r['spike_flip_rate']:.2e}), rows with a flip {1 - r.get('clean_rows', 1.):.2e}, "
                       f"membrane all rows {r['v_rel_all']:.2e} / clean rows {r['v_rel']:.2e}, grad max {max(r['grad_rel']):.2e}"
                       + (f", aux {r['aux_rel']:.2e}" if 'aux_rel' in r else ''))
    # spikes_and_charge (layers helper used by the charge readouts) goes through n.integrate too
    n0, n1, x = neuron_pair(24, 4, 16, torch.float64, 'cpu')
    s0, h0 = LY.spikes_and_charge(n0, x)
    s1, h1 = LY.spikes_and_charge(n1, x)
    check('spikes_and_charge float64 T=24', torch.equal(s0, s1) and rel(h1, h0) <= TOL64, f'h_rel {rel(h1, h0):.2e}')
    return rows


# -------------------------------------------------------------------------------------------------------------------- model
def load_cfg(d):
    cfg = torch.load(os.path.join(d, 'model_state', 'config.pt'), map_location='cpu')
    return NS(**dict(cfg, device=DEV))


def build_body(a):
    from load_model import LOAD_MODEL
    torch.manual_seed(0)
    return LOAD_MODEL[a.model](a, True)


def mb_args(seq_len=187):
    a = load_cfg(MB_F42)
    a.seq_len = seq_len
    a.neo_linrec = 0
    return a


def shd_args(cond='F'):
    """the SHD runner's model arguments (scripts/run_shd_qa30.sh): 700-dim one-bin tokens, N = 100, D 128, 8 heads."""
    a = mb_args(100)
    a.num_channels, a.num_classes, a.patch_size, a.token_step, a.token_pad = 700, 20, 1, 1, 0
    a.embed_dim, a.num_heads, a.keep_ratio, a.alpha, a.data = 128, 8, 0.0, 0.0, 'SHD'
    a.neo_memoryless = cond in ('M', 'P')
    a.neo_shuffle = cond == 'S'
    a.neo_qpos = int(cond == 'P')
    a.neo_late_fuse = int(cond == 'L')
    return a


def capture_neo(model):
    """hooks: every PopulationFLIF's spikes, the Neocortex query source (time_block output)."""
    cap = {'spk': [], 'q': []}
    hs = []
    body = getattr(model, 'inner', model)
    for nm, m in model.named_modules():
        if isinstance(m, PopulationFLIF):
            hs.append(m.register_forward_hook(lambda mod, i, o: cap['spk'].append((o[0] if isinstance(o, tuple) else o).detach())))
    hs.append(body.time_block.register_forward_hook(lambda mod, i, o: cap['q'].append(o.detach())))
    return cap, hs


def model_pair(m0, x, y, train, loss_fn, dtype, seed=0, mode=None):
    from spikingjelly.clock_driven import functional
    m1 = copy.deepcopy(m0)
    names = enable_linrec(m1)
    res = []
    for m in (m0, m1):
        m.train(train)
        body = getattr(m, 'inner', m)
        body.train_mode = mode or ('training' if train else 'testing')
        if getattr(m, 'kind', None):                              # Forecaster: the inner model always runs 'testing' (no decoder)
            body.train_mode = 'testing'
        cap, hs = capture_neo(m)
        m.zero_grad(set_to_none=True)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        o = m(x)
        z = o[0] if isinstance(o, tuple) else o
        loss = loss_fn(z, y)
        loss.backward()
        functional.reset_net(m)
        for h in hs:
            h.remove()
        grads = {n: (p.grad.detach().clone() if p.grad is not None else None) for n, p in m.named_parameters()}
        res.append((z.detach(), cap, grads))
    (z0, c0, g0), (z1, c1, g1) = res
    flips = sum(int((a != b).sum()) for a, b in zip(c0['spk'], c1['spk']))
    nspk = sum(a.numel() for a in c0['spk'])
    gk = [n for n in g0 if g0[n] is not None]
    if set(gk) != {n for n in g1 if g1[n] is not None}:
        raise RuntimeError('gradient sets differ')
    grel = max(rel(g1[n], g0[n]) for n in gk)
    gworst = max(gk, key=lambda n: rel(g1[n], g0[n]))
    neo = [n for n in gk if n.split('.')[0 if not n.startswith('inner.') else 1] in ('encoding_neo', 'time_block')]
    neo_norm = math.sqrt(sum(float(g0[n].double().pow(2).sum()) for n in neo))
    neo_rel = max(rel(g1[n], g0[n]) for n in neo) if neo else 0.
    return dict(linrec_neurons=len(names), logits_rel=rel(z1, z0), q_rel=max(rel(a, b) for a, b in zip(c1['q'], c0['q'])),
                neo_grad_norm=neo_norm, neo_grad_rel=neo_rel, n_neo_grads=len(neo),
                spike_flips=flips, spike_elems=nspk, grad_rel=grel, grad_worst=gworst, n_grads=len(gk),
                pred_same=float((z1.argmax(-1) == z0.argmax(-1)).double().mean()) if z0.ndim == 2 else None)


def cls_case(name, a, B, dtype, train, nclass, ckpt=None, mode=None):
    m = build_body(a)
    skipped = []
    if ckpt is not None:                                          # stored weights; keys whose shape depends on N are left at init
        w = torch.load(ckpt, map_location='cpu')
        own = m.state_dict()
        skipped = [k for k in w if k in own and own[k].shape != w[k].shape]
        r = m.load_state_dict({k: v for k, v in w.items() if k not in skipped}, strict=False)
        if [k for k in r.missing_keys if k not in skipped] or not all('weak_decoder' in k for k in r.unexpected_keys):
            raise RuntimeError('weights do not fit')
    m = m.to(DEV).to(dtype)
    g = torch.Generator().manual_seed(11)
    if a.num_channels > 1:                                        # SHD-like counts [B, 700, 100] (sparse, integer)
        x = torch.poisson(0.08 * torch.ones(B, a.num_channels, a.seq_len), generator=g)
    else:
        x = torch.randn(B, a.seq_len, generator=g)
    x = x.to(dtype).to(DEV)
    y = torch.randint(0, nclass, (B,), generator=g).to(DEV)
    if ckpt is None:                                              # random weights: BN running statistics from this batch first
        from spikingjelly.clock_driven import functional          # (else the eval-mode Neocortex gradient is exactly 0: vacuous)
        m.train(); m.train_mode = 'testing'
        with torch.no_grad():
            for _ in range(30):
                m(x); functional.reset_net(m)
        if getattr(m, 'neo_shuffle', None) is not None:          # S: its training generator restarts (seed + 1) in both copies
            m.neo_shuffle.gen = None
    r = model_pair(m, x, y, train, torch.nn.functional.cross_entropy, dtype, mode=mode)
    r.update(case=name, dtype=str(dtype), train=train, mode=mode or ('training' if train else 'testing'), B=B, N=int(m.num_patches),
             skipped=skipped)
    return r


def fc_build(d, prefix=0):
    from forecast_wrap import Forecaster
    a = load_cfg(d)
    a.neo_linrec = 0
    if prefix:
        sl = a.seq_len
        a.seq_len = sl - prefix
        try:
            body = build_body(a)
        finally:
            a.seq_len = sl
        m = Forecaster(body, a.embed_dim, a.pred_len, bias=a.bias, head_kind=getattr(a, 'fc_head', 'flat'), head_dim=getattr(a, 'fc_head_dim', 8),
                       seq_len=a.seq_len, head_dropout=0.1, prefix_len=prefix, prefix_use='neo', prefix_mode='real', shuffle_seed=int(a.seed))
    else:
        body = build_body(a)
        m = Forecaster(body, a.embed_dim, a.pred_len, bias=a.bias, head_kind=getattr(a, 'fc_head', 'flat'), head_dim=getattr(a, 'fc_head_dim', 8),
                       seq_len=a.seq_len, head_dropout=0.1)
    w = torch.load(os.path.join(d, 'model_state', 'checkpoint.pth'), map_location='cpu')
    m.load_state_dict(w)
    return m, a


def fc_case(name, d, prefix, B, dtype, train):
    m, a = fc_build(d, prefix)
    m = m.to(DEV).to(dtype)
    g = torch.Generator().manual_seed(12)
    x = torch.randn(B, a.seq_len, 7, generator=g).cumsum(1).to(dtype).to(DEV) * 0.1
    y = torch.randn(B, a.pred_len, 7, generator=g).to(dtype).to(DEV)
    r = model_pair(m, x, y, train, lambda z, t: (z - t).abs().mean(), dtype)
    neo_steps = int(m.inner.num_patches) + int(getattr(m.inner, 'prefix_tokens', 0) or 0)
    r.update(case=name, dtype=str(dtype), train=train, mode='testing', B=B, N=int(m.inner.num_patches), neo_steps=neo_steps)
    return r


def section_model(out):
    print('[model] whole models, same weights, flag off vs on')
    cases = []
    for dtype in (torch.float64, torch.float32):
        for train in (False, True):
            cases.append(cls_case('MIT-BIH F stored seed 42 (N 11)', mb_args(187), 64, dtype, train, 5, os.path.join(MB_F42, 'model_state', 'best+model.pt')))
            for N in (24, 83, 100):
                cases.append(cls_case(f'MIT-BIH F stored seed 42 weights, seq_len for N {N}', mb_args(16 * (N - 2) + 32), 16, dtype, train, 5,
                                      os.path.join(MB_F42, 'model_state', 'best+model.pt')))
            for c in ('F', 'M', 'S', 'P', 'L'):
                cases.append(cls_case(f'SHD {c} random (N 100, D 128)', shd_args(c), 8, dtype, train, 20))
                if train:                                             # BD P2-3: the SHD training forward (train_shd_qa30.train_epoch)
                    cases.append(cls_case(f'SHD {c} random (N 100, D 128) train_mode testing', shd_args(c), 8, dtype, True, 20, mode='testing'))
            cases.append(fc_case('ETT F stored ETTh1 H96 seed 42 (N 24)', ETT_F42, 0, 8, dtype, train))
            cases.append(fc_case('E18 F stored ETTh2 H96 seed 42 (59 + 24 = 83 steps)', E18_F42, 240, 8, dtype, train))
    for r in cases:
        f64 = 'float64' in r['dtype']
        tl = TOL64 if f64 else TOL32
        ok = r['logits_rel'] <= tl and r['q_rel'] <= tl and r['grad_rel'] <= tl and r['spike_flips'] == 0   # BD P2-3: a flip = FAIL
        if r['case'].startswith(('SHD M', 'SHD P')):                # memoryless: one-step sequences, the two forms are the same arithmetic
            ok = ok and r['logits_rel'] == 0. and r['grad_rel'] == 0.
        # the Neocortex gradient comparison must not be vacuous, except for the untrained SHD models in eval mode: there the Neocortex
        # gradient is exactly 0 in both forms (the untrained eval-mode attention does not pass it on; the train-mode rows carry it)
        vac_ok = r['case'].startswith('SHD') and not r['train']
        r['neo_grad_vacuous'] = r['neo_grad_norm'] == 0.
        ok = ok and r['n_neo_grads'] > 0 and (r['neo_grad_norm'] > 0. or vac_ok)
        check(f"{r['case']} {r['dtype'][6:]} {'train' if r['train'] else 'eval'} ({r['mode']})", ok,
              f"neurons {r['linrec_neurons']} N {r['N']} flips {r['spike_flips']}/{r['spike_elems']} logit {r['logits_rel']:.1e} "
              f"q {r['q_rel']:.1e} grad {r['grad_rel']:.1e} neo |g| {r['neo_grad_norm']:.1e} rel {r['neo_grad_rel']:.1e}"
              + (' (Neocortex gradient 0 in both: forward-only comparison)' if r['neo_grad_vacuous'] else ''))
        put(out, 'model', r)
    return cases


# ------------------------------------------------------------------------------------------------------------------- stored
def section_stored(out):
    print('[stored] default-path parity on stored outputs; the same checkpoints with the flag on')
    import order_eval_rand as OR
    rows = []
    # MIT-BIH F seed 42: whole-test macro-F1
    m, body, a = OR.build('mb', MB_F42)
    f0, _, p0 = OR.evaluate('mb', m, a)
    names = enable_linrec(m)
    f1, _, p1 = OR.evaluate('mb', m, a)
    r = dict(case='MIT-BIH F seed 42', logged_f1=MB_F42_F1, off_f1=f0, on_f1=f1, pred_agree=float((p0 == p1).double().mean()),
             n=int(p0.numel()), linrec_neurons=len(names))
    rows.append(r); put(out, 'stored', r)
    check('MIT-BIH F42 flag off reproduces logged macro-F1 (<= 1e-6)', abs(f0 - MB_F42_F1) <= 1e-6, f'{f0:.6f} vs {MB_F42_F1:.6f}')
    check('MIT-BIH F42 flag on: macro-F1 within 1e-4, >= 99.9 % same predictions', abs(f1 - f0) <= 1e-4 and r['pred_agree'] >= 0.999,
          f"on {f1:.6f} agree {r['pred_agree']:.6f} of {r['n']}")
    del m, body
    torch.cuda.empty_cache()
    # ETT F seed 42 ETTh1 H96: test MSE / MAE
    m, body, a = OR.build('ett', ETT_F42)
    mse0, mae0, _ = OR.evaluate('ett', m, a)
    names = enable_linrec(m)
    mse1, mae1, _ = OR.evaluate('ett', m, a)
    r = dict(case='ETT F ETTh1 H96 seed 42', logged=(ETT_F42_MSE, ETT_F42_MAE), off=(mse0, mae0), on=(mse1, mae1), linrec_neurons=len(names))
    rows.append(r); put(out, 'stored', r)
    check('ETT F42 flag off reproduces logged MSE / MAE (<= 2e-6)', abs(mse0 - ETT_F42_MSE) <= 2e-6 and abs(mae0 - ETT_F42_MAE) <= 2e-6,
          f'{mse0:.6f} / {mae0:.6f}')
    check('ETT F42 flag on: |dMSE|, |dMAE| <= 1e-5', abs(mse1 - mse0) <= 1e-5 and abs(mae1 - mae0) <= 1e-5, f'{mse1:.7f} / {mae1:.7f}')
    return rows


# -------------------------------------------------------------------------------------------------------------------- reset
def run_manual(n, x, b, mode):
    """the forward loop of LIFNeuron.forward (soma neuron, analog 'pre'), with a branch reset at step b:
       'none'    no reset
       'u'       u_b <- 0 only (predictor: the stored increments F_{<b} still enter later steps)
       'u+hist'  u_b <- 0 and every stored increment F_j, j < b, replaced by zeros (predictor-form exact reset)
       'fresh'   reference: the branches restart from 0 at b as a new sequence (history restarts), soma carried"""
    T, B, D = x.shape
    u = x.new_zeros(B, D, n.num_members)
    soma = n.initial_soma(x)
    hist = n.new_history()
    pre = []
    t0 = 0
    for t in range(T):
        if t == b and mode != 'none':
            u = torch.zeros_like(u)
            if mode == 'u+hist':
                hist['F'] = [torch.zeros_like(f) for f in hist['F']]
            if mode == 'fresh':
                hist = n.new_history()
                t0 = b
        F, s = n.rhs(u, x[t])
        nxt, _, _ = n.integrate(t - t0, u, F, x[t], hist, None)
        out, soma, _ = n.emit(nxt, s, soma)
        pre.append(soma + n.soma.threshold * out.detach())
        u = nxt
    return torch.stack(pre)


def section_reset(out):
    print('[reset] boundary reset of the branch state at b')
    rows = []
    for T, b in ((83, 59), (100, 50), (24, 12)):
        n0, n1, x = neuron_pair(T, 4, 16, torch.float64, 'cpu')
        with torch.no_grad():
            ref = run_manual(n0, x, b, 'fresh')
            r = dict(T=T, b=b,
                     pred_u_only=rel(run_manual(n0, x, b, 'u'), ref), pred_u_hist=rel(run_manual(n0, x, b, 'u+hist'), ref),
                     lin_u=rel(run_manual(n1, x, b, 'u'), ref), lin_fresh=rel(run_manual(n1, x, b, 'fresh'), ref),
                     none=rel(run_manual(n0, x, b, 'none'), ref))
        rows.append(r); put(out, 'reset', r)
        check(f'T={T} b={b}: predictor u-only reset is incomplete (differs from fresh)', r['pred_u_only'] > 1e-3, f"{r['pred_u_only']:.2e}")
        check(f'T={T} b={b}: predictor u + zeroed F_<b = fresh (float64)', r['pred_u_hist'] <= TOL64, f"{r['pred_u_hist']:.2e}")
        check(f'T={T} b={b}: linear u_b <- 0 = fresh (float64)', r['lin_u'] <= TOL64 and r['lin_fresh'] <= TOL64, f"{r['lin_u']:.2e}")
    return rows


# ------------------------------------------------------------------------------------------------------------------- reload
def section_reload(out, smoke_dir=None):
    """BD P2-2: train_shd_qa30.load_selected = the registered SHD re-evaluation (checkpoint.pth, flag decided before the build)"""
    import shutil
    import tempfile
    import numpy as np
    import train_shd_qa30 as T
    import rhythm_data as rd
    from neurons import linrec_names
    from spikingjelly.clock_driven import functional
    print('[reload] load_selected on a copy of the SHD smoke F run (seed 42, 1 epoch)')
    src = smoke_dir
    if not src or not os.path.isfile(os.path.join(src, 'model_state', 'checkpoint.pth')):
        check('smoke run folder given (--smoke_dir) with model_state/checkpoint.pth', False, str(src))
        return []
    tmp = tempfile.mkdtemp(prefix='qa30reload_')
    try:
        d = os.path.join(tmp, 'run'); os.makedirs(os.path.join(d, 'model_state'))
        for f in ('config.pt', 'checkpoint.pth'):
            shutil.copyfile(os.path.join(src, 'model_state', f), os.path.join(d, 'model_state', f))
        w = torch.load(os.path.join(d, 'model_state', 'checkpoint.pth'), map_location='cpu')
        other = {k: (v + 0.5 if v.is_floating_point() and not k.endswith('.b') else v) for k, v in w.items()}
        torch.save(other, os.path.join(d, 'model_state', 'best+model.pt'))   # the 'last epoch' file: other weights
        m1, a1 = T.load_selected(d, DEV)
        m0, a0 = T.load_selected(d, DEV, linrec=0)
        sd = m1.state_dict()
        same = all(torch.equal(sd[k].cpu(), w[k]) for k in w) and set(sd) == set(w)
        check('load_selected reads checkpoint.pth (not best+model.pt), strict', same)
        check('flag from config.pt: 3 population neurons linear', len(linrec_names(m1)) == 3 and int(a1.neo_linrec) == 1, str(linrec_names(m1)))
        check('flag 0 decided before the build: no neuron linear', linrec_names(m0) == [] and int(a0.neo_linrec) == 0)
        z = np.load(rd.SHD_NPZ)
        va = np.where(z['spk_train'] == 9)[0][:64]                   # validation speaker only; no test sample
        x = torch.from_numpy(np.ascontiguousarray(z['x_train'][va].astype(np.float32).transpose(0, 2, 1))).to(DEV)
        outs = []
        for m in (m0, m1):
            m.eval(); m.train_mode = 'testing'
            with torch.no_grad():
                o = m(x); outs.append((o[0] if isinstance(o, tuple) else o).detach()); functional.reset_net(m)
        perm = torch.randperm(x.shape[-1], generator=torch.Generator().manual_seed(0)).to(DEV)
        pg = T.perm_gap(m1, x, perm)                                 # non-vacuous: the Neocortex reaches the logits of this model
        r = dict(n=len(va), logits_rel=rel(outs[1], outs[0]), pred_same=float((outs[1].argmax(1) == outs[0].argmax(1)).double().mean()),
                 perm_gap=pg)
        put(out, 'reload', r)
        check('validation speaker, 64 samples: flag 1 vs 0 logits within TOL32, same predictions',
              r['logits_rel'] <= TOL32 and r['pred_same'] == 1.0, f"{r['logits_rel']:.2e} / {r['pred_same']:.4f}")
        check('positive control: a frame permutation changes the F logits (PE 0: only the Neocortex sees the order)', pg > 1e-3, f'{pg:.2e}')
        bad = dict(w)
        lin = set(linrec_names(m1))                                  # mutate a coefficient table of a LINEAR neuron (the first
        kb = [k for k in w if k.endswith('.b') and k[:-2] in lin][0]  # '.b' key is a non-linear FLIF, which keeps its own b)
        bad[kb] = w[kb] * 2.
        torch.save(bad, os.path.join(d, 'model_state', 'checkpoint.pth'))
        try:
            T.load_selected(d, DEV); refusedb = False
        except SystemExit as e:
            refusedb = 'coefficients' in str(e)
        check(f'a checkpoint whose coefficient table differs ({kb}) is refused', refusedb)
        return [r]
    finally:
        shutil.rmtree(tmp)


# -------------------------------------------------------------------------------------------------------------------- bench
def timed(fn, reps=5, warm=2):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    t = []
    for _ in range(reps):
        torch.cuda.synchronize(); t0 = time.time()
        fn()
        torch.cuda.synchronize(); t.append(time.time() - t0)
    t.sort()
    return 1000. * t[len(t) // 2], (torch.cuda.max_memory_allocated() - base) / 2 ** 20


def section_bench(out):
    print('[bench] forward + backward, median ms and peak extra MiB (GPU, float32)')
    from spikingjelly.clock_driven import functional
    # the GPU is shared: cap this process at about 11.5 GB (an out-of-memory case is recorded as nan, not a failure)
    dix = torch.cuda.current_device(); tot = torch.cuda.get_device_properties(dix).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, 11.5 * 2 ** 30 / tot), dix)
    rows = []
    # neuron level: one PopulationFLIF, [N, B*N_tok?] -> here [T, R, D] rows as the Neocortex layer sees them
    for T, R, D in ((11, 512, 384), (24, 224, 32), (83, 224, 64), (100, 32, 128), (250, 32, 128)):
        for lin in (0, 1):
            n = pop(D, T, torch.float32).to(DEV)
            if lin:
                n.enable_linrec()
            x = (torch.randn(T, R, D, device=DEV) + .5).requires_grad_(True)

            def fn():
                s, a = n(x, analog='pre')
                (a['analog'].sum() + s.sum()).backward()
            try:
                ms, mib = timed(fn)
            except torch.cuda.OutOfMemoryError:
                ms, mib = float('nan'), float('nan')
            r = dict(level='neuron', T=T, rows=R, D=D, linrec=lin, ms=ms, peak_MiB=mib)
            rows.append(r); put(out, 'bench', r)
            del n, x
            torch.cuda.empty_cache()
    # model level (train mode, CE / L1 loss, one step without the optimizer)
    def mk_cls(a, B):
        m = build_body(a).to(DEV)
        m.train(); m.train_mode = 'testing'
        g = torch.Generator().manual_seed(1)
        x = (torch.poisson(0.08 * torch.ones(B, a.num_channels, a.seq_len), generator=g) if a.num_channels > 1 else torch.randn(B, a.seq_len, generator=g)).to(DEV)
        y = torch.randint(0, a.num_classes, (B,), generator=g).to(DEV)
        def fn():
            o = m(x); z = o[0] if isinstance(o, tuple) else o
            torch.nn.functional.cross_entropy(z, y).backward(); functional.reset_net(m)
        return m, fn
    def mk_fc(d, prefix, B):
        m, a = fc_build(d, prefix)
        m = m.to(DEV).train()
        m.inner.train_mode = 'testing'
        x = torch.randn(B, a.seq_len, 7, device=DEV); y = torch.randn(B, a.pred_len, 7, device=DEV)
        def fn():
            (m(x) - y).abs().mean().backward(); functional.reset_net(m)
        return m, fn
    specs = [('MIT-BIH F (N 11, B 512, D 384)', lambda: mk_cls(mb_args(187), 512)),
             ('MIT-BIH F (N 24, B 512, D 384)', lambda: mk_cls(mb_args(16 * 22 + 32), 512)),
             ('MIT-BIH F (N 100, B 128, D 384)', lambda: mk_cls(mb_args(16 * 98 + 32), 128)),
             ('SHD F (N 100, B 32, D 128)', lambda: mk_cls(shd_args('F'), 32)),
             ('SHD S (N 100, B 32, D 128)', lambda: mk_cls(shd_args('S'), 32)),
             ('SHD M (N 100, B 32, D 128)', lambda: mk_cls(shd_args('M'), 32)),
             ('ETT F (N 24, B 32 x 7)', lambda: mk_fc(ETT_F42, 0, 32)),
             ('E18 F (83 steps, B 32 x 7)', lambda: mk_fc(E18_F42, 240, 32))]
    for name, mk in specs:
        for lin in (0, 1):
            m, fn = mk()
            if lin:
                enable_linrec(m)
            try:
                ms, mib = timed(fn, reps=5, warm=2)
            except torch.cuda.OutOfMemoryError:
                ms, mib = float('nan'), float('nan')
            r = dict(level='model', case=name, linrec=lin, ms=ms, peak_MiB=mib)
            rows.append(r); put(out, 'bench', r)
            del m, fn
            torch.cuda.empty_cache()
    print(f"  {'level':6s} {'case':40s} {'off ms':>9s} {'on ms':>9s} {'x':>6s} {'off MiB':>9s} {'on MiB':>9s}")
    keyf = lambda r: (r['level'], r.get('case') or f"T {r['T']} rows {r['rows']} D {r['D']}")
    for k in dict.fromkeys(keyf(r) for r in rows):
        a, b = [r for r in rows if keyf(r) == k]
        x = a['ms'] / b['ms'] if b['ms'] == b['ms'] and b['ms'] > 0 else float('nan')
        print(f"  {k[0]:6s} {k[1]:40s} {a['ms']:9.1f} {b['ms']:9.1f} {x:6.2f} {a['peak_MiB']:9.0f} {b['peak_MiB']:9.0f}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('section', choices=('neuron', 'model', 'stored', 'reset', 'reload', 'bench', 'all'))
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'qa30-linrec-check'))
    ap.add_argument('--smoke_dir', default='', help='reload: a finished SHD F run folder (read only; copied)')
    a = ap.parse_args()
    secs = ('neuron', 'reset', 'model', 'stored', 'reload', 'bench') if a.section == 'all' else (a.section,)
    for s in secs:
        p = os.path.join(a.out, f'{s}.jsonl')
        if os.path.exists(p):
            os.remove(p)
        if s == 'reload':
            section_reload(a.out, a.smoke_dir)
        else:
            globals()[f'section_{s}'](a.out)
    print(f'\nFLIP-NOTED: {len(NOTED)}' + (f' ({"; ".join(NOTED)})' if NOTED else ''))
    print(f'{"ALL PASS" if not FAILS else "FAIL: " + "; ".join(FAILS)}')
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()
