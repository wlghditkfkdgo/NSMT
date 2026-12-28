"""MODI 2026-12-28 (qa37 / E39): is the current input of the Neocortex the same for every beat at the all-zero tokens?

If yes, two beats can only have different queries at such a token because of the state carried over from the earlier tokens.
Runs the model's own forward on the first validation batch of a stored run (validation fold of the training file only).

usage (snn_recall python, from classification/): python -I -B scripts/check_blank_input_qa37.py --data <folder> --p0 <attempt>/out [<attempt>/out ...]
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import eval_qa36 as loader                                             # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True)
ap.add_argument('--p0', nargs='+', required=True)
a = ap.parse_args()
for folder in a.p0:
    rec = json.load(open(os.path.join(folder, 'p0.json')))
    T = loader.Task(rec['run'], 'mitbih', a.data)
    m, got = T.model, {}
    own = m.neo_forward

    def spy(n, org=None):
        got['in'], got['u'] = n.detach(), m.encoding_neo.current(n).detach()
        r = own(n, org)
        got['q'] = r[1].detach()
        return r

    m.neo_forward = spy
    x, _ = next(iter(T.batches()))
    with torch.no_grad():
        m(x)
    N, B = got['in'].shape[:2]
    has = (got['in'].flatten(2) != 0).any(-1)                          # [N, B]: the token holds at least one non-zero sample
    u, q = got['u'].reshape(N, B, -1), got['q'].reshape(N, B, -1)[N // 2:]
    ub, qb, qw = u[~has], q[~has[N // 2:]], q[has[N // 2:]]
    print(f"{rec['job']}: {B} beats, {int((~has).sum())} all-zero tokens; largest difference of the Neocortex input current between them {float((ub.amax(0) - ub.amin(0)).max()):.1e}; "
          f"mean over channels of the SD over beats and positions of the pre-reset membrane, later all-zero tokens {float(qb.std(0).mean()):.4f}, later waveform tokens {float(qw.std(0).mean()):.4f}")
