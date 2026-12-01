"""MODI 2026-12-02 (neuron swap, plan 1-snuggly-galaxy.md checks 5.2 / 5.6; no training):
 (1) old vs new neurons.py: every pre-existing neuron class gives bit-identical spikes, membrane readouts (where the old file
     allowed them) and input gradients on the same input and init. The old file is given with --before
     (git show <commit>:NSMT/nsmt_flif_v1/classification/neurons.py). The old file refuses SelectiveFLIF's analog 'pre'
     readout; the new file allows it (the declared edit) -- checked as a refusal in the old file only.
 (2) neutral limit inside the Neocortex adapter (layers.build_neo_neuron + NeoNeuron, layout 'ND', membrane readout as memd):
     'sel_flif' q = 1 equals 'flif' (alpha 0.7) in spikes, membrane readout and input gradient; q = 0.5 differs (not vacuous).
usage (classification folder): python check_nswap_neurons.py --before <old neurons.py>"""
import argparse
import importlib.util
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import neurons as NEW  # noqa: E402
from layers import build_neo_neuron  # noqa: E402

FAILS = []


def ok(name, cond, info=''):
    print(f'{"PASS" if cond else "FAIL"} {name} {info}', flush=True)
    if not cond:
        FAILS.append(name)


def load_old(path):
    spec = importlib.util.spec_from_file_location('neurons_old', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T, B, D = 12, 3, 16
COMMON = dict(threshold=1., surrogate_scale=5., step=1., max_length=T, reset='spikede')


def cases(M):
    """(name, constructor, analog readouts the old file allows) for the classes that existed before the change."""
    pop = dict(tau=(4., 8., 16., 32.), soma='lif', tau_s=2., heterogeneous=True)
    return [
        ('LIFNeuron', lambda: M.LIFNeuron(D, tau=2., **COMMON), (False, 'pre')),
        ('FLIFNeuron a.5', lambda: M.FLIFNeuron(D, tau=2., alpha=.5, method='pred', memory=None, **COMMON), (False, 'pre')),
        ('FLIFNeuron a.7', lambda: M.FLIFNeuron(D, tau=2., alpha=.7, method='pred', memory=None, **COMMON), (False, 'pre')),
        ('PopulationFLIF pop_lif', lambda: M.PopulationFLIF(D, alpha=1., method='pred', memory=None, **pop, **COMMON),
         (False, 'pre', 'analog', 'drive')),
        ('PopulationFLIF pop_flif', lambda: M.PopulationFLIF(D, alpha=.5, method='pred', memory=None, **pop, **COMMON),
         (False, 'pre', 'analog', 'drive')),
        ('SelectiveFLIF q.5', lambda: M.SelectiveFLIF(D, q=.5, stat='pearson', axis='shared', part='all', tau=2., alpha=.7,
                                                       method='pred', memory=None, **COMMON), (False,)),
        ('SelectivePopulationFLIF q.5', lambda: M.SelectivePopulationFLIF(D, q=.5, stat='pearson', axis='shared', part='all',
                                                                         alpha=.7, method='pred', memory=None, **pop, **COMMON),
         (False, 'pre')),
    ]


def run(make, x, analog, seed=0):
    torch.manual_seed(seed)
    n = make()
    xx = x.clone().requires_grad_(True)
    res = n(xx, analog=analog) if analog else n(xx)
    s, a = (res if analog else (res, None))
    w = torch.linspace(-1., 1., s.numel()).reshape(s.shape)
    loss = (s * w).sum() + (0. if a is None else (a['analog'] * w[..., :a['analog'].shape[-1]]).sum())
    loss.backward()
    return s.detach(), (None if a is None else a['analog'].detach()), xx.grad.detach()


def same(a, b):
    return all((p is None and q is None) or (p is not None and q is not None and torch.equal(p, q)) for p, q in zip(a, b))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--before', required=True)
    args = ap.parse_args(argv)
    OLD = load_old(args.before)
    g = torch.Generator().manual_seed(1)
    x = 3. * torch.randn(T, B, D, generator=g)

    # (1) old vs new
    for (name, mk_new, analogs), (_, mk_old, _) in zip(cases(NEW), cases(OLD)):
        xs = x * (10. if 'Population' in name else 1.)               # population soma mixes members by 1/K: larger drive to fire
        for an in analogs:
            rn, ro = run(mk_new, xs, an), run(mk_old, xs, an)
            ok(f'old = new: {name} analog={an}', same(rn, ro) and 0. < rn[0].mean().item() < 1.,
               f'spike rate {rn[0].mean().item():.3f} (must be in (0, 1))')
    try:
        run(cases(OLD)[5][1], x, 'pre')
        ok('old file refuses SelectiveFLIF analog pre', False)
    except ValueError as e:
        ok('old file refuses SelectiveFLIF analog pre', 'soma' in str(e), str(e)[:60])

    # (2) neutral limit through the Neocortex adapter (layout ND, membrane readout = memd)
    N1 = 4
    x4 = 3. * torch.randn(T, B, N1, D, generator=g)

    def neo(kind, q):
        kw = dict(tau=2., alpha=.7, method='pred', memory=0, reset='spikede')
        if kind == 'sel_flif':
            kw.update(sel_q=q, sel_stat='pearson', sel_axis='shared')
        torch.manual_seed(0)
        m = build_neo_neuron(kind, D, T, 'ND', **kw)
        xx = x4.clone().requires_grad_(True)
        m._want_mem = True
        s = m(xx)
        mem = m._mem_out
        w = torch.linspace(-1., 1., s.numel()).reshape(s.shape)
        ((s * w).sum() + (mem * w).sum()).backward()
        return s.detach(), mem.detach(), xx.grad.detach(), m

    f = neo('flif', None)
    s1 = neo('sel_flif', 1.)
    s5 = neo('sel_flif', .5)
    ok('neo classes', type(f[3].neuron) is NEW.FLIFNeuron and type(s1[3].neuron) is NEW.SelectiveFLIF
       and f[3].neuron.alpha == .7 and s1[3].neuron.alpha == .7 and s1[3].neuron.q == 1. and s5[3].neuron.q == .5)
    ok('neutral limit: sel_flif q=1 = flif alpha .7 (spikes, memd membrane, input grad)', same(f[:3], s1[:3]),
       f'spike rate {f[0].mean().item():.3f}')
    ok('not vacuous: spikes fire', 0. < f[0].mean().item() < 1.)
    ok('q = .5 differs from q = 1 (memd membrane)', not torch.equal(s5[1], s1[1]),
       f'max |diff| {(s5[1] - s1[1]).abs().max().item():.4f}')
    print('ALL PASS' if not FAILS else f'FAILED: {FAILS}')
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()
