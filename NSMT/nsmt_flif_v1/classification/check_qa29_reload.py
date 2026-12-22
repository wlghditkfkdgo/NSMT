# MODI 2026-12-23 (qa29 X1; Codex BB P2-4): checkpoint reload check on the 1-epoch smoke runs (scratch, nothing registered).
"""qa29 (Codex BB P2-4, after check_qa22_reload.py): reload the QKs and Qs 1-epoch smoke checkpoints through the real config.pt ->
LOAD_MODEL path (CPU) and check that --neo_key_neo survives saving:
  r1  config.pt neo_key_neo = 1 (QKs) / 0 (Qs), the int; strict load of the saved weights
  r2  every attention block of the rebuilt QKs has k_from_kv = True, of the rebuilt Qs none
  r3  eval forward on a real MIT-BIH test batch (the first 64 rows of the test file): not silent (the soma spikes, the key and query
      spikes of every block are 0 / 1 with some 1); QKs keys = the independent recomputation k_lif(k_bn_eval(k_linear(s copied)));
      two independent reloads give the same output
  r4  the same weights built with the flag forced the other way (strict load passes: same keys) give another output -> only
      config.pt keeps QKs and Qs apart
  r5  the common entry point refuses --neo_key_neo 1 on neoMixer / streamMixer and a value other than the int 0 / 1 on myModel
usage (classification folder; CPU): python check_qa29_reload.py <QKs smoke run dir> <Qs smoke run dir> <MIT-BIH test csv>"""
import os
import sys
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)
from load_model import LOAD_MODEL                     # noqa: E402
from spikingjelly.clock_driven import functional      # noqa: E402

fails = []


def ok(n, c, m=''):
    print(('PASS ' if c else 'FAIL ') + n + (f'  [{m}]' if m else ''), flush=True)
    if not c:
        fails.append(n)


def build(d, key=None):
    cfg = torch.load(os.path.join(d, 'model_state', 'config.pt'), map_location='cpu')
    a = NS(**dict(cfg, device='cpu'))
    if key is not None:
        a.neo_key_neo = key
    m = LOAD_MODEL[a.model](a, True)
    res = m.load_state_dict(torch.load(os.path.join(d, 'model_state', 'best+model.pt'), map_location='cpu'), strict=True)
    m.eval()
    m.train_mode = 'testing'
    return a, m, cfg, res


def out(m, x, cap=None):
    hs = []
    if cap is not None:
        for i, blk in enumerate(m.data_block):
            hs.append(blk.ssa.k_lif.register_forward_hook(lambda mod_, i_, o, i=i: cap.__setitem__(f'k{i}', o.detach().clone())))
            hs.append(blk.ssa.q_lif.register_forward_hook(lambda mod_, i_, o, i=i: cap.__setitem__(f'q{i}', o.detach().clone())))
            hs.append(blk.register_forward_pre_hook(lambda mod_, i_, i=i: cap.__setitem__(f'blk{i}', i_[0].detach().clone())))
        hs.append(m.time_block.register_forward_hook(lambda mod_, i_, o: cap.__setitem__('s', o.detach().clone())))
    functional.reset_net(m)
    with torch.no_grad():
        y = m(x)
    for h in hs:
        h.remove()
    y = y[0] if isinstance(y, (tuple, list)) else y
    functional.reset_net(m)
    return y


def main():
    dq, ds, csv = sys.argv[1], sys.argv[2], sys.argv[3]
    X = pd.read_csv(csv, header=None, nrows=64).to_numpy(dtype=np.float64)
    x = torch.tensor(X[:, :-1], dtype=torch.float32).unsqueeze(-2)          # [B, 1, 187], as dataloader.CustomCSVDataset
    torch.manual_seed(0)
    Y = {}
    for name, d, want in (('QKs', dq, 1), ('Qs', ds, 0)):
        a, m, cfg, res = build(d)
        ok(f'r1 {name}: config.pt neo_key_neo is the int {want}; strict load of best+model.pt',
           type(cfg.get('neo_key_neo')) is int and cfg.get('neo_key_neo') == want and not res.missing_keys and not res.unexpected_keys,
           repr(cfg.get('neo_key_neo')))
        flags = [bool(getattr(b.ssa, 'k_from_kv', False)) for b in m.data_block]
        ok(f'r2 {name}: k_from_kv on every attention block = {bool(want)}', len(flags) >= 1 and all(f == bool(want) for f in flags), str(flags))
        cap = {}
        y1 = out(m, x, cap)
        binary = lambda t: bool(((t == 0) | (t == 1)).all())
        ks = [cap[f'k{i}'] for i in range(len(m.data_block))]
        qs = [cap[f'q{i}'] for i in range(len(m.data_block))]
        ok(f'r3 {name}: eval forward not silent (soma spikes, every block\'s Q / K spikes 0 / 1 with some 1)',
           binary(cap['s']) and float(cap['s'].mean()) > 0 and all(binary(t) and float(t.mean()) > 0 for t in ks + qs),
           f"rate s {float(cap['s'].mean()):.4f}, k {[round(float(t.mean()), 4) for t in ks]}, q {[round(float(t.mean()), 4) for t in qs]}")
        if want:
            ssa = m.data_block[0].ssa
            T = cap['blk0'].shape[0]
            se = cap['s'].transpose(0, 2).expand(T, -1, -1, -1).contiguous()
            Tn, B, N, C = se.shape
            with torch.no_grad():
                kk = ssa.k_linear(se.flatten(0, 1))
                kb = ssa.k_bn(kk.transpose(-1, -2)).transpose(-1, -2)          # eval: running statistics
                functional.reset_net(ssa.k_lif)
                rec = ssa.k_lif(kb.reshape(Tn, B, N, C).contiguous())
                functional.reset_net(ssa.k_lif)
            ok('r3 QKs: block-0 keys = k_lif(k_bn(k_linear(s copied to every T_h step))) (eval, running statistics)', torch.equal(rec, ks[0]))
        _, m2, _, _ = build(d)
        y2 = out(m2, x)
        ok(f'r3 {name}: two independent reloads give the same eval output', torch.equal(y1, y2), f'shape {tuple(y1.shape)}')
        _, mf, _, rf = build(d, key=1 - want)
        yf = out(mf, x)
        ok(f'r4 {name}: the same weights built with neo_key_neo={1 - want} load strictly and give another output (config.pt keeps them apart)',
           not rf.missing_keys and not rf.unexpected_keys and not torch.equal(yf, y1), f'max |diff| {float((yf - y1).abs().max()):.3g}')
        Y[name] = y1
    ok('r3 QKs and Qs (different checkpoints) give different eval outputs', not torch.equal(Y['QKs'], Y['Qs']))
    # r5: the common entry point
    for mdl in ('neoMixer', 'streamMixer'):
        try:
            LOAD_MODEL[mdl](NS(neo_key_neo=1, model=mdl), True)
            ok(f'r5 {mdl} refuses --neo_key_neo 1', False)
        except NotImplementedError as e:
            ok(f'r5 {mdl} refuses --neo_key_neo 1', 'myModel only' in str(e), str(e)[:80])
    for bad in (2, 1.0, True):
        try:
            build(dq, key=bad)
            ok(f'r5 myModel refuses neo_key_neo={bad!r}', False)
        except ValueError as e:
            ok(f'r5 myModel refuses neo_key_neo={bad!r}', 'int 0 or 1' in str(e), str(e)[:80])
    print('ALL PASS' if not fails else f'FAILED {fails}')
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
