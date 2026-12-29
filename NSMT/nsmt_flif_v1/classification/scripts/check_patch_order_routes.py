"""MODI 2026-12-29 (after the results of qa38 part 2; a structural check, not a comparison): can the stored forecasting and reconstruction models tell the
patch positions apart? It supports the split "no other route / another route" of explore_state_reset_pairs.py for the two tasks whose output layers
differ (the heartbeat models were checked by check_qa39_order.py).

usage (classification folder): <env python> -I -B scripts/check_patch_order_routes.py --ad_state <qa38_ad state>

Trained weights (seed 42), random-walk inputs made here: no dataset file is opened. The patch tokens of every window are put into another order before
both networks, with the same order for the Hippocampus and the Neocortex; weights are fixed. A model that cannot tell the positions apart must give the
same output up to the order of floating-point additions. Only what comes from the POSITION is tested: clues inside the patches (overlapping samples, the
repeated last value that fills the end) move with the patches.
"""
import argparse
import glob
import os
import re
import sys
import types

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from forecast_wrap import Forecaster                                  # noqa: E402
from spikingjelly.clock_driven import functional                      # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--ad_state', required=True)
a = ap.parse_args()
real_argv, sys.argv = sys.argv, sys.argv[:1]
from train_ad_split import LOAD_MODEL                                 # noqa: E402
sys.argv = real_argv
NAME = {'rd_pop_lif_memd': 'NSMT', 'rd_pop_lif_memd_nml': 'reset', 'spkall_lif': 'Spikformer(DE)', 'F': 'NSMT', 'R': 'reset', 'D': 'Spikformer(DE)'}
runs = []
for suite, ds in (('flif-v1-ett-m1', 'ETTm1'), ('flif-v1-ett-m1', 'ETTm2')):
    for line in open(os.path.join(HERE, '..', '..', 'forecasting', 'results', suite, 'raw.txt')):
        d = dict(re.findall(r'(\S+?)=(\S*)', line)) if line.startswith('RESULT') else {}
        if d.get('ds') == ds and d.get('pl') == '96' and d.get('seed') == '42' and d.get('cond') in NAME:
            runs.append((f"{ds} H96", 'mean' if d.get('head') == 'mean' else 'flat', NAME[d['cond']], d['dir']))
for ds in ('SMD', 'MSL', 'SMAP', 'PSM'):
    for m in 'FRD':
        att = sorted(glob.glob(os.path.join(a.ad_state, 'jobs', f'{ds}-{m}-s42', 'a*')))[-1]
        runs.append((f'{ds} reconstruction', 'flat', NAME[m], open(os.path.join(att, 'run_dir.txt')).read().strip()))
bad = 0
for task, head, model, run in runs:
    if not os.path.isabs(run):
        run = os.path.join(os.path.realpath(a.ad_state), '..', '..', '..', 'nsmt_flif_v1', 'classification', run)
    c = types.SimpleNamespace(**torch.load(os.path.join(run, 'model_state', 'config.pt'), map_location='cpu'))
    c.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    c.num_classes, c.num_channels = 1, 1
    out = int(c.pred_len) if 'H96' in task else int(c.seq_len)
    net = Forecaster(LOAD_MODEL[c.model](c, True), c.embed_dim, out, bias=c.bias, head_kind=getattr(c, 'fc_head', 'flat'),
                     head_dim=getattr(c, 'fc_head_dim', 8), seq_len=c.seq_len, head_dropout=float(getattr(c, 'head_dropout', 0.) or 0.)).to(c.device)
    net.load_state_dict(torch.load(os.path.join(run, 'model_state', 'best+model.pt'), map_location='cpu'), strict=True)
    net.eval()
    net.train_mode = 'testing'
    assert net.head_kind == head and (net.kind == 'ssa' or bool(net.inner.neo_memoryless) == (model == 'reset')), (net.head_kind, head, model)
    x = torch.as_tensor(np.cumsum(np.random.default_rng(0).standard_normal((64, int(c.seq_len), 7)), 1), dtype=torch.float32, device=c.device)
    cut, N = net.inner._tokens_mc, net.num_patches
    res = []
    with torch.no_grad():
        for k in (None, 0, 1):
            p = None if k is None else torch.as_tensor(np.random.default_rng(k).permutation(N), device=c.device)

            def tokens(z, p=p):
                h, q = cut(z)                                          # [T_h, B', N, P], [N, B', 1, P]
                assert h.shape[2] == N and q.shape[0] == N
                return (h, q) if p is None else (h[:, :, p], q[p])
            net.inner._tokens_mc = tokens
            functional.reset_net(net)
            res.append(net(x))
    net.inner._tokens_mc = cut
    worst = max(float((r - res[0]).abs().max()) for r in res[1:]) / float(res[0].std())
    blind = worst < 1e-4
    want = head == 'mean' and model != 'NSMT'                          # the averaging layer without a carried state
    bad += blind != want
    print(f'{task:<20} output layer {"averages the patches" if head == "mean" else "per position":<20} {model:<15} {N:>2} patches  largest change / output SD {worst:.2e}  -> '
          + ('cannot tell the positions apart' if blind else 'tells them apart') + ('' if blind == want else '   NOT AS EXPECTED'), flush=True)
print(f'{len(runs)} runs; expected: only the reset model and Spikformer(DE) with the averaging layer cannot; not as expected: {bad}')
sys.exit(bool(bad))
