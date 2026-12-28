"""MODI 2026-12-28 (qa37 / E39): a second implementation of the P0 interventions, compared with the stored predictions.

Does not import eval_qa37 / retrieval: the model's own forward runs with hooks. Query, keys and values are captured from q_bn / k_lif /
v_lif, the scores and their split into mean and deviation are computed in numpy (float64), and the mixed current is written into the
input of the attention neuron by a forward pre-hook. The first --batches validation batches of one stored run; prints the share of equal
predictions and the cross-entropy differences per state (no accuracy).

usage (snn_recall python, from classification/): python -I -B scripts/replay_qa37.py --p0 <attempt>/out --data <folder> [--batches 1]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import eval_qa36 as loader                                             # noqa: E402  (loads the run and the validation fold only)

ap = argparse.ArgumentParser()
ap.add_argument('--p0', required=True)
ap.add_argument('--data', required=True)
ap.add_argument('--batches', type=int, default=1)
ap.add_argument('--perms', default='0,3')
a = ap.parse_args()
rec = json.load(open(os.path.join(a.p0, 'p0.json')))
Z = np.load(os.path.join(a.p0, 'p0_raw.npz'))
kid = {k: i for i, k in enumerate(rec['keys'])}
T = loader.Task(rec['run'], 'mitbih', a.data)
m = T.model
ssa = m.data_block[0].ssa
cap, inject = {}, {}
ssa.q_bn.register_forward_hook(lambda mod, i, o: cap.__setitem__('q', o.detach().transpose(-1, -2).cpu().numpy().astype(np.float64)))
ssa.k_lif.register_forward_hook(lambda mod, i, o: cap.__setitem__('k', o.detach().cpu().numpy().astype(np.float64)))
ssa.v_lif.register_forward_hook(lambda mod, i, o: cap.__setitem__('v', o.detach().cpu().numpy().astype(np.float64)))


def pre(mod, inp):
    cap['A'] = inp[0].detach().clone()
    if inject:
        x = inp[0].clone()
        g = inject['mask'].view(1, *inject['mask'].shape, 1).expand_as(x)
        x[g] = inject['A'].to(x)[g]
        return (x,) + tuple(inp[1:])
    return None


ssa.attn_lif.register_forward_pre_hook(pre)
own_neo = m.neo_forward
P = int(rec['cell'][1:-2])
res, n0 = {}, 0


def split(x):                                                         # [T, B, N, D] -> [T, B, heads, N, d]
    return x.reshape(*x.shape[:-1], 8, 48).transpose(0, 1, 3, 2, 4)


with torch.no_grad():
    for b, (x, y) in enumerate(T.batches()):
        if b >= a.batches:
            break
        out = m(x)
        out = (out[0] if isinstance(out, tuple) else out)
        q0, k, v, A0 = cap['q'], split(cap['k']), split(cap['v']), cap['A']
        B, N = q0.shape[0], 24
        sl = slice(n0, n0 + B)
        n0 += B
        agree0 = float((out.argmax(-1).cpu().numpy() == Z['pred0'][sl]).mean())
        raw = (x if x.dim() == 2 else x[:, 0]).cpu().numpy()
        xp = np.concatenate([raw, np.repeat(raw[:, -1:], 5, 1)], 1)
        has = np.stack([(xp[:, max(0, 8 * t + 8 - P):8 * t + 8] != 0).any(1) for t in range(N)], 1)
        later = np.arange(N) >= 12
        tq = lambda q: split(np.broadcast_to(q[None], (4,) + q.shape))
        S0 = np.einsum('tbhnd,tbhmd->tbhnm', tq(q0), k) * float(ssa.scale)
        res.setdefault('orig', []).append((agree0, 0.))
        res.setdefault('captured current vs S V', []).append((1., float(np.abs((S0 @ v).transpose(0, 1, 3, 2, 4).reshape(4, B, N, 384) - A0.cpu().numpy()).max())))
        for j in [int(t) for t in a.perms.split(',')]:
            idx = torch.tensor(rec['perms'][j] + list(range(12, 24)), device=x.device)
            m.neo_forward = lambda n, org=None: own_neo(n.index_select(0, idx), org)
            m(x)
            m.neo_forward = own_neo
            S1 = np.einsum('tbhnd,tbhmd->tbhnm', tq(cap['q']), k) * float(ssa.scale)
            m0, m1 = S0.mean(-1, keepdims=True), S1.mean(-1, keepdims=True)
            d0, d1 = S0 - m0, S1 - m1
            r0, r1 = np.sqrt((d0 ** 2).sum(-1, keepdims=True)), np.sqrt((d1 ** 2).sum(-1, keepdims=True))
            lim = 1e-6 * np.maximum(np.sqrt((S0 ** 2).sum(-1, keepdims=True)), np.sqrt((S1 ** 2).sum(-1, keepdims=True)))
            good = (r0 > lim) & (r1 > lim)
            with np.errstate(all='ignore'):
                st = dict(full=S1, dev=m0 + d1, mean=m1 + d0, dir=np.where(good, m0 + d1 * (r0 / r1), S0), mag=np.where(good, m0 + d0 * (r1 / r0), S0),
                          rdir=np.where(good, m1 + d0 * (r1 / r0), S1), rmag=np.where(good, m1 + d1 * (r0 / r1), S1))
            cur = {n: (s @ v).transpose(0, 1, 3, 2, 4).reshape(4, B, N, 384) for n, s in st.items()}
            A_np = A0.cpu().numpy().astype(np.float64)
            todo = [(z, n, cur[n]) for z in ('wave', 'blank') for n in st]
            for z in ('wave', 'blank'):                               # two channel-shift controls: from the original and from the whole replacement
                g = (later & (has if z == 'wave' else ~has))[None, :, :, None]
                todo.append((z, 'c_dir#192', A_np + np.roll(np.where(g, cur['dir'] - A_np, 0.), 192, -1)))
                f = np.where(g, cur['full'], A_np)
                todo.append((z, 'cr_dir#96', f + np.roll(np.where(g, cur['rdir'] - f, 0.), 96, -1)))
            for z, n, c in todo:
                inject['mask'] = torch.as_tensor(later & (has if z == 'wave' else ~has)).to(x.device)
                inject['A'] = torch.as_tensor(c.astype(np.float32))
                o = m(x)
                inject.clear()
                o = (o[0] if isinstance(o, tuple) else o)
                i = kid[f'{z}|{n}']
                ce = torch.nn.functional.cross_entropy(o, y, reduction='none').cpu().numpy()
                dc = np.abs(ce - Z['ce'][i, j, sl])
                res.setdefault(f'{z}|{n}', []).append((float((o.argmax(-1).cpu().numpy() == Z['pred'][i, j, sl]).mean()), float(np.quantile(dc, .99)), float(dc.max()),
                                                       float((Z['pred'][i, j, sl] != Z['pred0'][sl]).mean())))
print(f"{rec['cond']} {rec['cell']} seed {rec['seed']}: {n0} beats, permutations {a.perms}")
low = 1.
for n, v in res.items():
    q = np.array([t[:2] for t in v])
    e = [t for t in v if len(t) > 2]
    low = min(low, float(q[:, 0].min()))
    print(f'{n:26s} equal predictions {100 * q[:, 0].mean():.3f} %  ' + (f'|CE difference| 99 % {q[:, 1].max():.1e} max {max(t[2] for t in e):.1e}; beats changed by the state {100 * np.mean([t[3] for t in e]):.2f} %'
                                                                          if e else f'max difference {q[:, 1].max():.1e}'))
print('lowest share of equal predictions', f'{100 * low:.3f} %')
