# MODI 2026-12-21 (qa22 / E24; Codex AK P3-2): checkpoint reload check on the 1-epoch smoke runs.
"""qa22 (Codex AK P3-2): reload the 1-epoch smoke checkpoints through the real config.pt -> LOAD_MODEL path (CPU) and check that
neo_mtq survives saving: MQ-m rebuilt as MQ-m (time_block._mtq == 'member'), MQ-s with its blk_mask buffer (= the registered block
mask); strict load of the saved weights; the reloaded eval output = the output of a second independent reload; a forced 'none' build
gives another output (MQ-m: same keys, so only config.pt keeps it apart) or refuses the weights (MQ-s: blk_mask is an unexpected key).
usage: python reload.py <classification dir> <smoke res dir>"""
import os
import sys
from types import SimpleNamespace as NS

import torch

CD, RES = sys.argv[1], sys.argv[2]
sys.path.insert(0, CD)
os.chdir(CD)
from load_model import LOAD_MODEL                     # noqa: E402
from spikingjelly.clock_driven import functional      # noqa: E402

fails = []


def ok(n, c, m=''):
    print(('PASS ' if c else 'FAIL ') + n + (f'  [{m}]' if m else ''))
    if not c:
        fails.append(n)


def rundir(name):
    return open(os.path.join(RES, name, 'raw.txt')).read().strip().split(' dir=')[1]


def build(d, task, mtq=None, w=None):
    cfg = torch.load(os.path.join(d, 'model_state', 'config.pt'), map_location='cpu')
    a = NS(**dict(cfg, device='cpu'))
    if mtq is not None:
        a.neo_mtq = mtq
    if task == 'ett':
        sys.path.insert(0, os.path.join(CD, '..', 'forecasting'))
        from forecast_wrap import Forecaster
        m = Forecaster(LOAD_MODEL[a.model](a, True), a.embed_dim, a.pred_len, bias=a.bias, head_kind=getattr(a, 'fc_head', 'flat'),
                       head_dim=getattr(a, 'fc_head_dim', 8), seq_len=a.seq_len)
        w = w or 'checkpoint.pth'
    else:
        m = LOAD_MODEL[a.model](a, True)
        w = w or 'best+model.pt'
    res = m.load_state_dict(torch.load(os.path.join(d, 'model_state', w), map_location='cpu'), strict=True)
    m.eval()
    m.train_mode = 'testing'
    return a, m, cfg


def inner(m):
    return getattr(m, 'model', getattr(m, 'backbone', m))


def out(m, x):
    functional.reset_net(m)
    with torch.no_grad():
        y = m(x)
    y = y[0] if isinstance(y, (tuple, list)) else y
    functional.reset_net(m)
    return y


torch.manual_seed(0)
for name, task, want in (('m_f', 'mit', 'none'), ('m_mtqm', 'mit', 'member'), ('m_mtqs', 'mit', 'soma'), ('e_mtqm', 'ett', 'member')):
    d = rundir(name)
    a, m, cfg = build(d, task)
    ok(f'{name}: config.pt neo_mtq = {want}', cfg.get('neo_mtq') == want, str(cfg.get('neo_mtq')))
    mods = dict(m.named_modules())
    tb = [mm for k, mm in mods.items() if k.endswith('time_block')]
    soma = [(k, mm) for k, mm in mods.items() if k.endswith('soma') and 'blk_mask' in mm._buffers]
    if want == 'member':
        ok(f'{name}: rebuilt time_block._mtq == member', len(tb) == 1 and getattr(tb[0], '_mtq', 'none') == 'member')
    else:
        ok(f'{name}: rebuilt time_block._mtq is not member', len(tb) == 1 and getattr(tb[0], '_mtq', 'none') != 'member')
    if want == 'soma':
        D, K = soma[0][1].weight.shape if soma else (0, 0)
        exp = torch.zeros(D, K)
        if soma:
            exp[torch.arange(D), torch.div(torch.arange(D), D // K, rounding_mode='floor')] = 1.
        ok(f'{name}: one masked soma ({soma[0][0] if soma else None}), mask = the registered blocks',
           len(soma) == 1 and torch.equal(soma[0][1].blk_mask, exp))
    else:
        ok(f'{name}: no masked soma', not soma)
    if task == 'mit':
        x = torch.randn(4, 1, a.seq_len) if not hasattr(a, 'num_channels') else torch.randn(4, int(a.num_channels), int(a.seq_len))
    else:                                             # a real ETT test batch (random input can leave the keys silent)
        sys.path.insert(0, os.path.join(CD, '..', 'forecasting'))
        from data_provider.data_factory import data_provider
        from train_forecast import data_args
        dl = data_provider(data_args(a, a), 'test')[1]
        x = next(iter(dl))[0][:8].float()
    try:
        y1 = out(m, x)
        _, m2, _ = build(d, task)
        y2 = out(m2, x)
        ok(f'{name}: two independent reloads give the same eval output', torch.equal(y1, y2), f'shape {tuple(y1.shape)}')
    except Exception as e:                            # noqa: BLE001
        ok(f'{name}: eval forward on the reloaded model', False, repr(e)[:200])
        continue
    if want == 'member':
        _, mf, _ = build(d, task, mtq='none')
        yf = out(mf, x)
        ok(f'{name}: the same weights built as F (strict load passes: same keys) give another output -> config.pt keeps MQ-m apart',
           not torch.equal(yf, y1), f'max |diff| {float((yf - y1).abs().max()):.3g}')
    if want == 'soma':
        try:
            build(d, task, mtq='none')
            ok(f'{name}: the MQ-s weights refuse an F build (blk_mask unexpected)', False)
        except RuntimeError as e:
            ok(f'{name}: the MQ-s weights refuse an F build (blk_mask unexpected)', 'blk_mask' in str(e))
print('FAILS', fails)
sys.exit(1 if fails else 0)
