"""MODI 2026-12-23 (qa26 / E26; revised after Codex plan audit AZ): unit checks of state_iv.py on stand-alone population neurons built
exactly as the Neocortex builds them (layers.build_neo_neuron('pop_lif', ...), soma weights perturbed so that the branches differ),
for the shapes of the registered models: E18 (T 83 = 59 prefix + 24 recent, D 64, boundary 59), MIT-BIH (T 11, D 384), ETTh1 (T 24,
D 32), ETTm1 (T 24, D 64). The weights are built once on the CPU and copied to the GPU (same weights on both devices).
Per device (bitwise unless a tolerance is named; every line prints the observed maximum next to its pass criterion):
  U0  source pins and the supported-path checks pass on the built neuron; a neuron with a changed tau / learnable soma tau / tau_eps /
      an extra attribute / a changed soma threshold or tau_s / an instance integrate is refused; neo_linrec != 0 in the model args or
      on the body is refused (Codex BD P2-4: qa30's linear recurrence leaves history['F'] empty, so the history cut would be void)
  U1  identity: the installed forward without options = the original forward (spikes, analog 'pre'; same dtype)
  U2  R_ds at b = the ORIGINAL forward (return_aux) on x[b:] from zero state: spikes, analog, branch states, soma (t >= b); = the
      original before b
  U3  R_d at b: branch states at t >= b = the original fresh run's (bitwise); the soma continues: its outputs at t >= b = an
      independent soma loop that starts from the original soma membrane after step b - 1 and reads the fresh branch states
      (spikes equal, analog within 1e-5)
  U4  R_s at b: branch states = the original's at every step; outputs at t >= b = an independent soma loop from 0 (analog 1e-5)
  U5  hazard (must be nonzero): the branch-only zeroing without the history cut ('naive') differs from the fresh branch states, and
      naive = fresh + rho^(t-b) u_b (u_b = the stored pre-b increments), tolerance 1e-4 (1 + max)
  U6  carry 1 on every branch + soma_every = every step alone (1-step runs of the original forward; the memoryless path)
  U7  full 1 on every branch: no spike, analog 0
  U8  carry 1 on branch k (k = tau 4 / 8 / 16 / 32) = an independent Euler loop in which branch k restarts from 0 at every step
      (analog 1e-4 (1 + max), spike agreement >= 0.999)
  U8b partial fractions (carry 0.37 on tau 8, full 0.37 on tau 16), a single-branch full mask (tau 4) and per-unit one-branch masks
      [D, K] against the same independent loop (same tolerances)
  U9  record: the accumulated sums (readout, carried part, soma input, removed soma input) = a direct computation (float64)
  U10 two stacked neurons (spikes -> fixed linear -> second neuron): R_ds on both = the original fresh run of the stack from b
      (bitwise); R_d on both: the first neuron's branches = fresh (bitwise), the second neuron's branches differ from fresh (the
      equivalence of R_d holds only for a neuron whose input after b is unchanged; Codex AZ P2-1)
Across devices (report + tolerance): the original forward and R_ds on the CPU vs the GPU (analog 1e-4 (1 + max), spikes >= 0.999).
usage (classification folder): python -B check_state_iv.py [--cpu-only]
"""
import argparse
import copy
import os
import sys
import types
from types import SimpleNamespace as NS

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from layers import build_neo_neuron  # noqa: E402
import state_iv as SI  # noqa: E402
from state_iv import StateIV  # noqa: E402

RES = []


def ok(name, cond, detail=''):
    RES.append((name, bool(cond)))
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


def neuron_cpu(D, T, seed):
    torch.manual_seed(seed)
    n = build_neo_neuron('pop_lif', D, T, 'ND', tau=2., pop_taus=(4., 8., 16., 32.), pop_soma_init=0.5).neuron
    with torch.no_grad():
        n.soma.weight.add_(0.3 * torch.randn_like(n.soma.weight))
    return n.eval()


def run(n, x, analog=False, **spec):
    with StateIV(neurons=[n]) as iv:
        cap = {'u': [], 'soma': []}
        iv.set(0, capture=cap, **spec)
        out = n(x, analog=analog)
    s, a = (out if analog else (out, None))
    return s, (a['analog'] if analog else None), torch.stack(cap['u']), torch.stack(cap['soma'])


def orig_aux(n, x):
    """the ORIGINAL forward (no instance forward installed) with its aux: spikes, analog 'pre', branch states, soma after reset"""
    if 'forward' in n.__dict__:
        raise RuntimeError('instance forward installed')
    s, aux = n(x, return_aux=True, analog='pre')
    return s, aux['analog'], aux['state'], aux['voltage']


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and bool(torch.equal(a, b))


def maxd(a, b):
    return float((a.double() - b.double()).abs().max()) if a.numel() else 0.


def soma_loop(n, U, v0):
    """independent soma loop on branch states U [T', B, D, K] from the membrane v0 [B, D]; returns spikes, pre-reset membranes"""
    v, outs, pres = v0.clone(), [], []
    for t in range(U.shape[0]):
        a = (n.soma.weight * U[t]).sum(-1)
        ch = v + (a - v) / n.soma.tau_s
        sp = (ch - n.soma.threshold >= 0).to(ch.dtype)
        pres.append(ch)
        v = ch - n.soma.threshold * sp
        outs.append(sp)
    return torch.stack(outs), torch.stack(pres)


def euler_loop(n, x, ro_fn):
    """independent Euler loop of the branches (u <- u + (x - u) / tau) and the soma, the soma reading ro_fn(u_{t+1}, x_t)"""
    tau = n.tau
    T, B, D = x.shape
    uu = torch.zeros(B, D, len(tau), device=x.device, dtype=x.dtype)
    v = torch.zeros(B, D, device=x.device, dtype=x.dtype)
    pres, outs = [], []
    for t in range(T):
        uu = uu + (x[t].unsqueeze(-1) - uu) / tau
        a = (n.soma.weight * ro_fn(uu, x[t])).sum(-1)
        ch = v + (a - v) / n.soma.tau_s
        sp = (ch - 1. >= 0).to(ch.dtype)
        pres.append(ch); outs.append(sp)
        v = ch - sp
    return torch.stack(outs), torch.stack(pres)


def loop_ok(tag, name, n, x, spec, ro_fn):
    sk, ak, _, _ = run(n, x, analog='pre', **spec)
    so, pr = euler_loop(n, x, ro_fn)
    agree = float((sk == so).float().mean())
    tol = 1e-4 * (1 + float(pr.abs().max()))
    ok(f'{tag} {name}', maxd(ak, pr) <= tol and agree >= 0.999, f'(analog max {maxd(ak, pr):.2e} <= {tol:.1e}; spike agreement {agree:.5f} >= 0.999)')


def args_refused(a, body=None):
    try:
        SI.check_args(a, body)
    except RuntimeError:
        return True
    return False


def refused(n, mutate):
    m = copy.deepcopy(n)
    mutate(m)
    try:
        SI.check_supported(m, 'mutated')
    except RuntimeError:
        return True
    return False


@torch.no_grad()
def case(tag, D, T, b, dev, seed):
    n = copy.deepcopy(neuron_cpu(D, T, seed)).to(dev)
    g = torch.Generator().manual_seed(seed + 1)
    x = (1.5 * torch.randn(T, 48, D, generator=g) + 0.4).to(dev)
    K = n.num_members
    # U0
    try:
        SI.check_sources(); SI.check_supported(n, tag); u0 = True
    except RuntimeError as e:
        u0 = False; print(e)
    ok(f'{tag} U0 source pins + supported path', u0)
    ok(f'{tag} U0 refuses changed tau / learnable soma tau / tau_eps / extra attribute / threshold',
       refused(n, lambda m: m.tau.mul_(2.)) and refused(n, lambda m: m.soma.enable_learnable_tau())
       and refused(n, lambda m: m.enable_tau_eps()) and refused(n, lambda m: setattr(m, 'new_option', False))
       and refused(n, lambda m: setattr(m.soma, 'threshold', 0.5)) and refused(n, lambda m: setattr(m.soma, 'tau_s', 4.0)))
    ok(f'{tag} U0 refuses an instance integrate (e.g. qa30 --neo_linrec) and neo_linrec != 0 in the args / body (Codex BD P2-4)',
       refused(n, lambda m: setattr(m, 'integrate', types.MethodType(type(m).integrate, m))) and args_refused(NS(neo_linrec=1))
       and args_refused(NS(neo_linrec=0), NS(neo_linrec=2)) and not args_refused(NS(neo_linrec=0), NS()) and not args_refused(NS()))
    # U1
    s0p, a0p, u0r, v0r = orig_aux(n, x)
    s0 = n(x)
    s1, _, u1, v1 = run(n, x)
    s1p, a1p, _, _ = run(n, x, analog='pre')
    ok(f'{tag} U1 identity spikes', same(s0, s1) and same(s0p, s1p) and same(s0, s0p), f'(spike rate {float(s0.mean()):.3f}, dtype {s1.dtype})')
    ok(f'{tag} U1 identity analog pre / branch states / soma', same(a0p, a1p) and same(u0r, u1) and same(v0r, v1))
    # U2 fresh reference from the original forward
    sf, af, uf, vf = orig_aux(n, x[b:])
    sds, ads, uds, vds = run(n, x, analog='pre', reset_at=b, reset='ds')
    ok(f'{tag} U2 R_ds = original fresh run at t >= b', same(sds[b:], sf) and same(ads[b:], af) and same(uds[b:], uf) and same(vds[b:], vf),
       f'(max analog {maxd(ads[b:], af):.1e})')
    ok(f'{tag} U2 R_ds = original before b', same(sds[:b], s0p[:b]) and same(ads[:b], a0p[:b]) and same(uds[:b], u0r[:b]))
    # U3
    sd, ad, ud, vd = run(n, x, analog='pre', reset_at=b, reset='d')
    ok(f'{tag} U3 R_d branch states = original fresh run (t >= b), original before b', same(ud[b:], uf) and same(ud[:b], u0r[:b]))
    so, po = soma_loop(n, uf, v0r[b - 1])
    ok(f'{tag} U3 R_d soma continues: = soma loop from the original membrane after b - 1 on the fresh branches',
       same(sd[b:], so) and maxd(ad[b:], po) <= 1e-5, f'(analog max {maxd(ad[b:], po):.1e} <= 1e-5)')
    ok(f'{tag} U3 R_d differs from R_ds (the soma state matters)', not same(ad[b:], ads[b:]), f'(max {maxd(ad[b:], ads[b:]):.3f})')
    # U4
    ss, as_, us, vs = run(n, x, analog='pre', reset_at=b, reset='s')
    ok(f'{tag} U4 R_s branch states = original', same(us, u0r))
    so, po = soma_loop(n, us[b:], torch.zeros_like(vs[0]))
    ok(f'{tag} U4 R_s outputs = soma-only loop from 0', same(ss[b:], so) and maxd(as_[b:], po) <= 1e-5, f'(analog max {maxd(as_[b:], po):.1e} <= 1e-5)')
    # U5 hazard
    sn, an, un, vn = run(n, x, analog='pre', reset_at=b, reset='d', naive=True)
    F, u = [], torch.zeros_like(u0r[0])
    for t in range(b):
        Ft, _ = n.rhs(u, x[t])
        F.append(Ft)
        u = u0r[t]
    pre_sum = torch.stack(F).sum(0)
    dn = maxd(un[b:], uf)
    ok(f'{tag} U5 hazard: naive branch reset differs from fresh', dn > 1e-3, f'(max |naive - fresh| branch state {dn:.3f})')
    rho = (1. - 1. / n.tau).reshape(1, 1, 1, -1)
    expo = torch.arange(T - b, device=dev, dtype=x.dtype).reshape(-1, 1, 1, 1)
    pred = uf + rho ** expo * pre_sum.unsqueeze(0)
    tol = 1e-4 * (1 + float(uf.abs().max()))
    ok(f'{tag} U5 hazard: naive = fresh + rho^(t-b) u_b', maxd(un[b:], pred) <= tol,
       f'(max {maxd(un[b:], pred):.1e} <= {tol:.1e}; max |naive - no reset| {maxd(un[b:], u0r[b:]):.3f})')
    # U6 / U7
    sm, am, _, _ = run(n, x, analog='pre', carry=torch.ones(K), soma_every=True)
    s1s, a1s = n(x.reshape(1, T * x.shape[1], D), analog='pre')
    ok(f'{tag} U6 carry-all + soma_every = 1-step runs of the original forward', same(sm, s1s.reshape(sm.shape)) and same(am, a1s['analog'].reshape(am.shape)))
    sz, az, _, _ = run(n, x, analog='pre', full=torch.ones(K))
    ok(f'{tag} U7 full-all: no spike, analog 0', float(sz.abs().max()) == 0. and float(az.abs().max()) == 0.)
    # U8 / U8b independent loop
    tau = n.tau
    for k in range(K):
        c = torch.zeros(K); c[k] = 1.

        def ro(uu, xt, k=k):
            r = uu.clone(); r[..., k] = xt / tau[k]; return r
        loop_ok(tag, f'U8 carry-only tau{int(tau[k])} = Euler loop with that branch restarted', n, x, dict(carry=c), ro)
    c = torch.zeros(K); c[1] = 0.37

    def ro_pc(uu, xt):
        r = uu.clone(); r[..., 1] = uu[..., 1] - 0.37 * (uu[..., 1] - xt / tau[1]); return r
    loop_ok(tag, 'U8b carry 0.37 on tau8', n, x, dict(carry=c), ro_pc)
    c = torch.zeros(K); c[2] = 0.37

    def ro_pf(uu, xt):
        r = uu.clone(); r[..., 2] = (1 - 0.37) * uu[..., 2]; return r
    loop_ok(tag, 'U8b full 0.37 on tau16', n, x, dict(full=c), ro_pf)
    c = torch.zeros(K); c[0] = 1.

    def ro_f1(uu, xt):
        r = uu.clone(); r[..., 0] = 0.; return r
    loop_ok(tag, 'U8b full 1 on tau4 (single-branch mask)', n, x, dict(full=c), ro_f1)
    gm = torch.Generator().manual_seed(seed + 7)
    j = torch.randint(0, K, (D,), generator=gm)
    msk = torch.zeros(D, K).scatter_(1, j[:, None], 1.)
    mskd = msk.to(dev)

    def ro_m(uu, xt):
        return uu * (1 - mskd)
    loop_ok(tag, 'U8b per-unit one-branch full mask [D, K]', n, x, dict(full=msk), ro_m)
    # U9 record (with a suppression: full 0.37 on tau16)
    with StateIV(neurons=[n]) as iv:
        rec = iv.new_record(0)
        cap = {'u': [], 'soma': []}
        c = torch.zeros(K); c[2] = 0.37
        iv.set(0, record=rec, capture=cap, full=c)
        n(x)
        U = torch.stack(cap['u']).double()
    w = n.soma.weight.double()
    direct = x.double().unsqueeze(-1) / n.tau.double()
    fs = ((w * U) ** 2).sum((0, 1, 2))
    cs = ((w * (U - direct)) ** 2).sum((0, 1, 2))
    as_ = float(((w * U).sum(-1) ** 2).sum())
    rs = float(((w[:, 2] * 0.37 * U[..., 2]) ** 2).sum())
    e1 = float(((rec['full_ss'] - fs).abs() / fs).max())
    e2 = float(((rec['carry_ss'] - cs).abs() / cs.clamp_min(1e-30)).max())
    e3, e4 = abs(rec['a_ss'] - as_) / as_, abs(rec['rem_ss'] - rs) / rs
    ok(f'{tag} U9 record sums', rec['n'] == T * x.shape[1] * D and max(e1, e3) <= 1e-9 and max(e2, e4) <= 1e-6,
       f'(rel readout {e1:.0e}, carry {e2:.0e}, soma input {e3:.0e}, removed {e4:.0e}; <= 1e-9 / 1e-6)')
    ok(f'{tag} state restored (no instance forward left)', 'forward' not in n.__dict__ and 'window_start' not in n.__dict__ and '_iv' not in n.__dict__)
    return n.cpu(), x.cpu()


@torch.no_grad()
def stack_case(tag, D, T, b, dev, seed):
    nA = copy.deepcopy(neuron_cpu(D, T, seed)).to(dev)
    nB = copy.deepcopy(neuron_cpu(D, T, seed + 50)).to(dev)
    g = torch.Generator().manual_seed(seed + 2)
    W = (torch.randn(D, D, generator=g) / D ** 0.5 * 3.).to(dev)
    x = (1.5 * torch.randn(T, 48, D, generator=g) + 0.4).to(dev)

    def fwd(xx):
        sA = nA(xx)
        return sA, nB(sA @ W + 0.2)
    sAf, sBf = fwd(x[b:])                                            # the original fresh stack from b
    _, _, uAf, _ = orig_aux(nA, x[b:])
    _, _, uBf, _ = orig_aux(nB, sAf @ W + 0.2)
    with StateIV(neurons=[nA, nB]) as iv:
        iv.set_all(reset_at=b, reset='ds')
        sA, sB = fwd(x)
        capA, capB = {'u': [], 'soma': []}, {'u': [], 'soma': []}
        iv.set(0, reset_at=b, reset='d', capture=capA); iv.set(1, reset_at=b, reset='d', capture=capB)
        fwd(x)
    ok(f'{tag} U10 stack: R_ds on both = original fresh stack from b', same(sA[b:], sAf) and same(sB[b:], sBf))
    uA, uB = torch.stack(capA['u']), torch.stack(capB['u'])
    dB = maxd(uB[b:], uBf)
    ok(f'{tag} U10 stack: R_d first neuron branches = fresh; second neuron branches differ (input after b changed)',
       same(uA[b:], uAf) and dB > 1e-3, f'(second neuron max |R_d - fresh| branch {dB:.3f})')


def cross(tag, n_cpu, x_cpu, b):
    with torch.no_grad():
        ng = copy.deepcopy(n_cpu).cuda()
        sc, ac, _, _ = orig_aux(n_cpu, x_cpu)
        sg, agp, _, _ = orig_aux(ng, x_cpu.cuda())
        dc, adc, _, _ = run(n_cpu, x_cpu, analog='pre', reset_at=b, reset='ds')
        dg, adg, _, _ = run(ng, x_cpu.cuda(), analog='pre', reset_at=b, reset='ds')
    for nm, (s1, a1, s2, a2) in (('original', (sc, ac, sg, agp)), ('R_ds', (dc, adc, dg, adg))):
        agree = float((s1 == s2.cpu()).float().mean())
        tol = 1e-4 * (1 + float(a1.abs().max()))
        ok(f'{tag} cross-device {nm} CPU vs GPU (same weights)', maxd(a1, a2.cpu()) <= tol and agree >= 0.999,
           f'(analog max {maxd(a1, a2.cpu()):.1e} <= {tol:.1e}; spike agreement {agree:.6f} >= 0.999; not required bitwise)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cpu-only', action='store_true')
    a = ap.parse_args()
    gpu = not a.cpu_only and torch.cuda.is_available()
    shapes = (('E18 T83 D64 b59', 64, 83, 59, 1), ('MIT T11 D384 b5', 384, 11, 5, 2), ('ETTh1 T24 D32 b12', 32, 24, 12, 3),
              ('ETTm1 T24 D64 b12', 64, 24, 12, 4))
    for nm, D, T, b, seed in shapes:
        n_cpu, x_cpu = case(f'[cpu {nm}]', D, T, b, 'cpu', seed)
        stack_case(f'[cpu {nm}]', D, T, b, 'cpu', seed)
        if gpu:
            case(f'[cuda {nm}]', D, T, b, 'cuda', seed)
            stack_case(f'[cuda {nm}]', D, T, b, 'cuda', seed)
            cross(f'[{nm}]', n_cpu, x_cpu, b)
    nf = sum(1 for _, c in RES if not c)
    print(f'{len(RES) - nf} PASS, {nf} FAIL')
    sys.exit(1 if nf else 0)


if __name__ == '__main__':
    main()
