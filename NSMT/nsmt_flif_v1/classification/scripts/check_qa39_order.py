"""MODI 2026-12-29 (qa39 / E41, after the results; a structural check, not a registered comparison): can a trained model tell the order of the patches?

usage (classification folder): <env python> -I -B scripts/check_qa39_order.py --state <qa39 state> --data <ECG data folder> [--batches 8]

The 24 patches of every validation beat are put into another order before both networks (one fixed permutation per run of the check; the same for the
Hippocampus input and the Neocortex input). Weights are fixed. A model without position information and without a carried state must give the same
logits (up to the order of floating-point additions in the pooling) and the same classes; the other models must not. No score is computed: only the
largest logit difference and the number of beats whose class changes. Validation split only (eval_qa36 refuses any test file).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import eval_qa36 as e36                                                # noqa: E402  (sets dataloader.VAL_ONLY)
from spikingjelly.clock_driven import functional                      # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--state', required=True)
ap.add_argument('--data', required=True)
ap.add_argument('--batches', type=int, default=8)
a = ap.parse_args()
perms = [torch.as_tensor(np.random.default_rng(k).permutation(24)) for k in (0, 1)]
BLIND, bad = ('M0', 'D0'), []
print(f'first {a.batches} validation batches of 512; permutations of 24 patches:', [p.tolist() for p in perms])
for c in ('F0', 'Fv', 'Fb', 'M0', 'Mv', 'Mb', 'D0', 'Db'):
    for s in (42, 7, 2026):
        d = os.path.join(a.state, 'jobs', f'{c}-s{s}')
        att = json.load(open(os.path.join(d, 'DONE')))['attempt']
        T = e36.Task(open(os.path.join(d, att, 'run_dir.txt')).read().strip(), 'mitbih', a.data)
        m, cut = T.inner, T.inner._tokens_mc
        n, worst, flips = 0, 0., [0, 0]
        with torch.no_grad():
            for i, (x, _) in enumerate(T.batches()):
                if i == a.batches:
                    break
                outs = []
                for p in [None] + perms:
                    def tokens(z, p=p):
                        h, q = cut(z)                                  # [T_h, B, N, P], [N, B, 1, P]
                        assert h.shape[2] == 24 and q.shape[0] == 24, (h.shape, q.shape)
                        return (h, q) if p is None else (h[:, :, p.to(h.device)], q[p.to(q.device)])
                    m._tokens_mc = tokens
                    functional.reset_net(T.model)
                    outs.append(T.own_forward(x))
                m._tokens_mc = cut
                n += len(x)
                for j in (0, 1):
                    worst = max(worst, float((outs[j + 1] - outs[0]).abs().max()))
                    flips[j] += int((outs[j + 1].argmax(1) != outs[0].argmax(1)).sum())
        blind = max(flips) == 0 and worst < 1e-4
        if blind != (c in BLIND):
            bad.append(f'{c}-s{s}')
        print(f'{c}-s{s:<5} beats {n}  largest logit difference {worst:.2e}  beats whose class changes {flips}  -> ' + ('cannot tell the order' if blind else 'uses the order'), flush=True)
print('expected: only M0 and D0 cannot tell the order;', 'as expected in all 24 runs' if not bad else f'NOT as expected: {bad}')
sys.exit(bool(bad))
