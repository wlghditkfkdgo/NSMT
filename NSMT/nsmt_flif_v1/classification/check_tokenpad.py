"""MODI 2026-11-29 (patch x stride grid): checks of --token_pad (model.py / config.py / load_model.py), run with the code dir first on
sys.path (the scratch copy before the merge, the repo after). Fail closed.
  c1  default path unchanged: for stored configs (pop LIF (나) patch 8 / patch 32, Spikformer(DE) patch 8 / 32) the model built by this
      code and by the reference code dir (--ref) has identical parameters and identical outputs on a fixed input (train and eval mode)
  c2  token_step = P/2 with token_pad 1 is the default path: built from the same config with token_step P/2, token_pad 1, the model has
      the same parameters and outputs as the default; the stored patch-32 / patch-8 checkpoints load strictly and reproduce the logged
      test MSE / MAE (|diff| <= 2e-6)
  c3  token counts of the 18 grid points (P in 8, 12, 16, 24, 32, 48; S in P/4, P/2, P) = floor((96 - P) / S) + 2, and a forward pass runs
  c4  token_pad 1 without token_step stops
usage: python check_tokenpad.py --code <dir with model.py> --ref <dir with the unchanged model.py> --cls <classification dir>
       (run from the classification folder; CUDA_VISIBLE_DEVICES picks the GPU)
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

FAILS = []


def ok(name, cond, info=''):
    print(f'{"PASS" if cond else "FAIL"} {name} {info}', flush=True)
    if not cond:
        FAILS.append(name)


CHILD = r'''
import sys, os, json, torch
code, cls, cfgp, over, outp, ckpt = sys.argv[1:7]
sys.path.insert(0, code); sys.path.insert(1, cls); sys.path.append(os.path.join(cls, '..', 'forecasting'))
os.chdir(cls)
from types import SimpleNamespace as NS
from spikingjelly.clock_driven import functional
import model as M
assert os.path.dirname(os.path.abspath(M.__file__)) == os.path.abspath(code), M.__file__
from load_model import LOAD_MODEL
from forecast_wrap import Forecaster
cfg = torch.load(cfgp, map_location='cpu'); cfg.update(json.loads(over))
a = NS(**dict(cfg, device='cuda'))
torch.manual_seed(0)
try:
    body = LOAD_MODEL[a.model](a, True)
except ValueError as e:
    torch.save(dict(error=str(e)), outp); sys.exit(0)
m = Forecaster(body, a.embed_dim, a.pred_len, bias=a.bias).cuda()
res = dict(n=int(body.num_patches), sd={k: v.detach().cpu().clone() for k, v in m.state_dict().items()})
g = torch.Generator().manual_seed(123)
x = torch.randn(4, a.seq_len, 7, generator=g).cuda()
m.train(); functional.reset_net(m); torch.manual_seed(1)
with torch.no_grad():
    o = m(x); res['train'] = (o[0] if isinstance(o, tuple) else o).cpu()
m.eval(); m.train_mode = 'testing'; functional.reset_net(m)
with torch.no_grad():
    res['eval'] = m(x).cpu()
if ckpt != '-':
    m.load_state_dict(torch.load(ckpt, map_location='cpu'))
    from train_forecast import data_args
    from data_provider.data_factory import data_provider
    dl = data_provider(data_args(a, a), 'test')[1]
    se = ae = 0.; cnt = 0
    functional.reset_net(m)
    with torch.no_grad():
        for xb, yb, _, _ in dl:
            xb = xb.float().cuda(); yb = yb.float().cuda()[:, -a.pred_len:, :]
            o = m(xb); functional.reset_net(m)
            d = (o - yb).double(); se += float((d ** 2).sum()); ae += float(d.abs().sum()); cnt += d.numel()
    res['mse'], res['mae'] = se / cnt, ae / cnt
torch.save(res, outp)
'''


def child(code, cls, cfg, over, ckpt='-'):
    fd, outp = tempfile.mkstemp(suffix='.pt'); os.close(fd)
    py = sys.executable
    r = subprocess.run([py, '-c', CHILD, code, cls, cfg, json.dumps(over), outp, ckpt], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-2000:]); raise SystemExit(f'child failed: {code} {over}')
    import torch
    res = torch.load(outp); os.remove(outp)
    return res


def same(a, b):
    import torch
    if set(a['sd']) != set(b['sd']):
        return False, 'keys differ'
    for k in a['sd']:
        if not torch.equal(a['sd'][k], b['sd'][k]):
            return False, f'param {k}'
    for k in ('train', 'eval'):
        if not torch.equal(a[k], b[k]):
            return False, f'{k} output max diff {(a[k] - b[k]).abs().max().item():.3e}'
    return True, ''


def raw_row(suite, cond, patch, cls):
    fc = os.path.join(cls, '..', 'forecasting', 'results', suite, 'raw.txt')
    for ln in open(fc):
        if not ln.startswith('RESULT'):
            continue
        d = dict(t.split('=', 1) for t in ln.split()[1:] if '=' in t)
        if (d['cond'] == cond and d['ds'] == 'ETTh2' and d['pl'] == '96' and d['seed'] == '42' and d.get('patch') == patch
                and not any(k in d for k in ('emb', 'tl', 'lr'))):
            return d
    raise SystemExit(f'no row {suite} {cond} patch {patch}')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--code', required=True); ap.add_argument('--ref', required=True); ap.add_argument('--cls', required=True)
    ag = ap.parse_args()
    cases = {'pop LIF (나) patch 8': ('flif-v1-ett-rd', 'rd_pop_lif_memd', None, 8),
             'pop LIF (나) patch 32': ('flif-v1-ett-memdtune', 'rd_pop_lif_memd', '32', 32),
             'Spikformer(DE) patch 8': ('flif-v1-ett-r1', 'spkall_lif', None, 8)}
    try:
        raw_row('flif-v1-ett-p32', 'spkall_lif', '32', ag.cls)
        cases['Spikformer(DE) patch 32'] = ('flif-v1-ett-p32', 'spkall_lif', '32', 32)
    except (SystemExit, FileNotFoundError):
        cases['Spikformer(DE) patch 32 (smoke run)'] = ('smoke-p32-20261129', 'spkall_lif', '32', 32)
    for nm, (suite, cond, patch, P) in cases.items():
        d = raw_row(suite, cond, patch, ag.cls)
        cfg = os.path.join(d['dir'], 'model_state', 'config.pt'); ck = os.path.join(d['dir'], 'model_state', 'checkpoint.pth')
        a = child(ag.code, ag.cls, cfg, {}); b = child(ag.ref, ag.cls, cfg, {})
        s, why = same(a, b); ok(f'c1 {nm}: default path identical to the reference code', s, why)
        c = child(ag.code, ag.cls, cfg, {'token_step': P // 2, 'token_pad': 1}, ck)
        s, why = same(a, c); ok(f'c2 {nm}: token_step {P // 2} + token_pad 1 = default (parameters, outputs)', s and c['n'] == a['n'], why)
        ok(f'c2 {nm}: stored checkpoint reproduces the logged test', abs(c['mse'] - float(d['mse'])) <= 2e-6 and abs(c['mae'] - float(d['mae'])) <= 2e-6,
           f'{c["mse"]:.6f} / {c["mae"]:.6f} vs {d["mse"]} / {d["mae"]}')
    d = raw_row('flif-v1-ett-memdtune', 'rd_pop_lif_memd', '32', ag.cls)
    cfg = os.path.join(d['dir'], 'model_state', 'config.pt')
    for P in (8, 12, 16, 24, 32, 48):
        for S in (P // 4, P // 2, P):
            r = child(ag.code, ag.cls, cfg, {'patch_size': P, 'token_step': S, 'token_pad': 1})
            n_exp = (96 - P) // S + 2
            ok(f'c3 P {P} S {S}: {n_exp} tokens, forward runs', 'error' not in r and r['n'] == n_exp and r['eval'].shape[1] == 96,
               str(r.get('error', r.get('n'))))
    r = child(ag.code, ag.cls, cfg, {'token_pad': 1})
    ok('c4 token_pad without token_step stops', 'error' in r and 'token_pad needs token_step' in r['error'], str(r.get('error')))
    print('ALL PASS' if not FAILS else f'FAILED: {FAILS}')
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()
