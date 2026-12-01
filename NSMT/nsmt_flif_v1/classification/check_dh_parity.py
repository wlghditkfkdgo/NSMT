"""MODI 2026-12-02 (neuron swap, plan 1-snuggly-galaxy.md check 3 / 4): the DH-SNN adapter (layers.DHNeoLayer) against the official
code run from a clone of https://github.com/eva1801/DH-SNN (commit 79ab1fb) in a separate python -I process. Fail closed.
  - construction: official SHD settings on the wrapped object (branch 4, vth 1, dt 1, tau_n in [2, 6], tau_m in [0, 4], sparsity 1/4,
    mask_share 1); the mask gives every unit's 4 branches disjoint input sets that cover all inputs (paper Eq. 10); the kept synapses
    are D_out x D_in; weights outside the mask are 0 after construction, after an optimizer step + apply_mask, and after
    state_dict save / load into a freshly built layer (the buffer carries the mask)
  - parity: same weights, bias, tau_n, tau_m, mask and input; the official layer run in the official way (set_neuron_state, then our
    two deviations: mem = spike = 0; then one official forward per token in order) gives the same (mem, spike) at every step as the
    adapter, bit for bit, in float32 on the CPU; the adapter's _mem_out / spikes are those values
  - order: reversing the token order changes the last step's membrane (the layer integrates over tokens)
  - RNG: a forward leaves the global CPU RNG state untouched (set_neuron_state's torch.rand runs in a forked RNG)
  - syops: the masked Linear is not matched by syops' nn.Linear hook (exact type), the custom hook counts rows x (D_out x D_in) + bias
usage (classification folder): python check_dh_parity.py --repo <clone of eva1801/DH-SNN at 79ab1fb>
"""
import argparse
import os
import subprocess
import sys
import tempfile

import torch

FAILS = []


def ok(name, cond, info=''):
    print(f'{"PASS" if cond else "FAIL"} {name} {info}', flush=True)
    if not cond:
        FAILS.append(name)


OFFICIAL = r'''
import sys, torch
sys.path.insert(0, sys.argv[1])
from SNN_layers.spike_dense import spike_dense_test_denri_wotanh_R
d = torch.load(sys.argv[2])
L = spike_dense_test_denri_wotanh_R(d['din'], d['dout'], tau_ninitializer='uniform', low_n=2, high_n=6, vth=1, dt=1, branch=4,
                                    device='cpu', test_sparsity=False)
with torch.no_grad():
    L.dense.weight.copy_(d['w']); L.dense.bias.copy_(d['b']); L.tau_n.copy_(d['tau_n']); L.tau_m.copy_(d['tau_m'])
L.mask = d['mask'].clone()
L.apply_mask()
x = d['x']                                    # [T, B, D_in]
L.set_neuron_state(x.shape[1])
L.mem = torch.zeros_like(L.mem); L.spike = torch.zeros_like(L.spike)
mems, spikes = [], []
for t in range(x.shape[0]):
    m, s = L(x[t]); mems.append(m.detach()); spikes.append(s.detach())
torch.save({'mem': torch.stack(mems), 'spike': torch.stack(spikes)}, sys.argv[3])
'''


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--repo', required=True); a = ap.parse_args(argv)
    from layers import DHNeoLayer, MaskedDense, dh_dense_syops_counter_hook, DH_SYOPS_HOOKS
    import syops.ops as sops
    torch.manual_seed(0)
    for din, dout in ((32, 64), (24, 32), (64, 64)):
        tag = f'{din}->{dout}'
        L = DHNeoLayer(din, dout)
        dh = L.dh
        ok(f'{tag}: official settings', dh.branch == 4 and dh.vth == 1 and dh.dt == 1 and abs(dh.sparsity - .25) < 1e-12 and dh.mask_share == 1
           and float(dh.tau_n.min()) >= 2 and float(dh.tau_n.max()) <= 6 and float(dh.tau_m.min()) >= 0 and float(dh.tau_m.max()) <= 4
           and tuple(dh.tau_n.shape) == (dout, 4) and tuple(dh.tau_m.shape) == (dout,) and dh.pad == 0)
        M = L.mask.reshape(dout, 4, din)
        ok(f'{tag}: mask partitions every unit\'s inputs over 4 branches', bool((M.sum(1) == 1).all()) and bool((M.sum(2) == din // 4).all()),
           f'kept {int(L.mask.sum())} = {dout} x {din}: {int(L.mask.sum()) == dout * din}')
        ok(f'{tag}: weights outside the mask are 0 after construction', float((dh.dense.weight * (1 - L.mask)).abs().max()) == 0.)
        ok(f'{tag}: Linear class for syops', type(dh.dense) is MaskedDense and nn_linear_not_hooked(sops, dh.dense) and dh.dense._dh_nnz == dout * din)
        # parity with the official code: as built, and with the weights scaled x 40 so that the layer fires (the as-built layer may
        # stay below threshold for a few steps; a parity test on all-zero spikes would prove nothing about the spike / reset path)
        T, B = 7, 5
        x = (torch.rand(T, B, din) < .3).float() if din == dout else torch.randn(T, B, din)
        for scale in (1., 40.):
            if scale != 1.:
                with torch.no_grad():
                    dh.dense.weight.mul_(scale)
            state = torch.get_rng_state()
            s_ad = L(x.unsqueeze(2)).squeeze(2)
            ok(f'{tag} x{scale:g}: forward leaves the global CPU RNG untouched', torch.equal(state, torch.get_rng_state()))
            m_ad = L._mem_out.squeeze(2)
            rate = float(s_ad.mean())
            if scale != 1.:
                ok(f'{tag} x{scale:g}: the layer fires (spike / reset path exercised)', .02 < rate < .9 and bool((s_ad[:-1] > 0).any()), f'rate {rate:.3f}')
            with tempfile.TemporaryDirectory() as td:
                fi, fo = os.path.join(td, 'in.pt'), os.path.join(td, 'out.pt')
                torch.save({'din': din, 'dout': dout, 'w': dh.dense.weight.detach().clone(), 'b': dh.dense.bias.detach().clone(),
                            'tau_n': dh.tau_n.detach().clone(), 'tau_m': dh.tau_m.detach().clone(), 'mask': L.mask.clone(), 'x': x}, fi)
                r = subprocess.run([sys.executable, '-I', '-B', '-c', OFFICIAL, os.path.join(a.repo, 'SHD'), fi, fo], capture_output=True,
                                   text=True, cwd=td)
                ok(f'{tag} x{scale:g}: official process ran', r.returncode == 0, r.stderr[-300:])
                if r.returncode == 0:
                    o = torch.load(fo)
                    ok(f'{tag} x{scale:g}: membrane identical at every step', torch.equal(o['mem'], m_ad.detach()),
                       f"max |diff| {float((o['mem'] - m_ad).abs().max()):.3g}")
                    ok(f'{tag} x{scale:g}: spikes identical at every step', torch.equal(o['spike'], s_ad.detach()), f'rate {rate:.3f}')
        L(x.flip(0).unsqueeze(2))
        ok(f'{tag}: reversed token order changes the last membrane', not torch.equal(L._mem_out[-1].squeeze(1), m_ad[-1]))
        # optimizer step + apply_mask, save / load
        opt = torch.optim.AdamW(L.parameters(), lr=0.1, weight_decay=0.1)
        (L(x.unsqueeze(2)).sum() + L._mem_out.pow(2).mean()).backward()
        opt.step()
        moved = float((dh.dense.weight * (1 - L.mask)).abs().max())
        L.apply_mask()
        ok(f'{tag}: optimizer moves masked weights, apply_mask zeroes them again', moved > 0 and float((dh.dense.weight * (1 - L.mask)).abs().max()) == 0.)
        sd = {k: v.clone() for k, v in L.state_dict().items()}
        ok(f'{tag}: state_dict keys', set(sd) == {'mask', 'dh.tau_m', 'dh.tau_n', 'dh.dense.weight', 'dh.dense.bias'}, str(sorted(sd)))
        torch.manual_seed(123)
        L2 = DHNeoLayer(din, dout)
        L2.load_state_dict(sd)
        y1, y2 = L(x.unsqueeze(2)), L2(x.unsqueeze(2))
        ok(f'{tag}: reloaded layer: same mask and outputs', torch.equal(L2.dh.mask, L.mask) and torch.equal(y1, y2) and torch.equal(L._mem_out, L2._mem_out))
        # syops hook
        L.dh.dense.__syops__ = [0, 0, 0, 0]
        inp = (torch.rand(B, din) < .25).float()
        out = L.dh.dense(inp)
        dh_dense_syops_counter_hook(L.dh.dense, (inp,), out)
        want = B * dout * din + 4 * dout
        ok(f'{tag}: syops count = rows x kept synapses + bias', L.dh.dense.__syops__[0] == want and abs(L.dh.dense.__syops__[1] - want * float(inp.mean())) < 1e-6,
           f'{L.dh.dense.__syops__[:2]} want {want}')
    ok('DH_SYOPS_HOOKS', DH_SYOPS_HOOKS == {MaskedDense: dh_dense_syops_counter_hook})
    print('ALL PASS' if not FAILS else f'FAILED: {FAILS}')
    sys.exit(1 if FAILS else 0)


def nn_linear_not_hooked(sops, lin):
    import torch.nn as nn
    return nn.Linear in sops.MODULES_MAPPING and type(lin) not in sops.MODULES_MAPPING


if __name__ == '__main__':
    main()
