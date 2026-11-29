"""MODI 2026-11-30 ((나)): checks of the 1-epoch smoke runs (suite smoke-taum-20261130). Fail closed.
  - RESULT 7, SKIP 0: the 5 conditions of the batch at ETTh2 H96 seed 42 (PATCH=32, PT on the pop LIF ones), the tau-matched pop LIF at
    ETTm2 H720 seed 42, and the default identity rd_pop_lif_memd PATCH=32 without PT at ETTh2 H96 seed 42
  - logargs: patch_size 32, pop_taus = PT (or the default 4,8,16,32); stdout: 6 tokens, peak memory printed; energy finite
  - the built model (model_state/config.pt) has the time constants PT in every population Neocortex neuron (tau buffers of 4 values in
    the encoding_neo / time_block modules) and the default ones without PT
  - the default identity reproduces epoch 0 of its stored run (flif-v1-ett-memdtune) exactly (best_log_0.csv row, 4 val_inner rows)
  - prints the Neocortex spike rates after 1 epoch (information only)
usage (forecasting folder): python check_taum_smoke.py
"""
import csv
import math
import os
import re
import sys
from types import SimpleNamespace as NS

import torch
import torch.fx  # noqa: F401  (timm, imported by load_model, needs it loaded; the evaluation scripts get it via spikingjelly)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'classification'))
SU = 'smoke-taum-20261130'
PTV = '1.463,2.417,4.395,8.385'
FAILS = []


def ok(name, cond, info=''):
    print(f'{"PASS" if cond else "FAIL"} {name} {info}', flush=True)
    if not cond:
        FAILS.append(name)


def kv(l):
    return dict(t.split('=', 1) for t in l.split()[1:] if '=' in t)


def logargs(d):
    out = {}
    for ln in open(os.path.join(d, 'logargs.txt')):
        m = re.match(r'^(\w+)-+(.*)$', ln.rstrip('\n'))
        if m:
            out[m.group(1)] = m.group(2)
    return out


def neo_taus(d):
    from load_model import LOAD_MODEL
    cfg = torch.load(os.path.join(d, 'model_state', 'config.pt'), map_location='cpu')
    a = NS(**dict(cfg, device='cpu'))
    torch.manual_seed(0)
    body = LOAD_MODEL[a.model](a, True)
    found = []
    for name, m in body.named_modules():
        if name.startswith(('encoding_neo', 'time_block')) and isinstance(getattr(m, 'tau', None), torch.Tensor) and m.tau.numel() == 4:
            found.append((name, [round(float(x), 3) for x in m.tau]))
    return found


def epoch0(a, b):
    x = next(csv.DictReader(open(os.path.join(a, 'log', 'best_log_0.csv')))); y = next(csv.DictReader(open(os.path.join(b, 'log', 'best_log_0.csv'))))
    va = [r for r in csv.DictReader(open(os.path.join(a, 'log', 'val_inner.csv'))) if r['epoch'] == '0']
    vb = [r for r in csv.DictReader(open(os.path.join(b, 'log', 'val_inner.csv'))) if r['epoch'] == '0']
    return x == y and va == vb and len(va) == 4


def main():
    raw = open(os.path.join(HERE, 'results', SU, 'raw.txt')).read().splitlines()
    ok('no SKIP lines', not any(l.startswith('SKIP') for l in raw))
    rows = [kv(l) for l in raw if l.startswith('RESULT')]
    ok('7 RESULT lines', len(rows) == 7, str(len(rows)))
    outs = os.listdir(os.path.join(HERE, 'log', SU))
    want_pt = [float(x) for x in PTV.split(',')]
    for r in rows:
        tag = f"{r['cond']} {r['ds']} H{r['pl']}{' PT' if 'pt' in r else ''}"
        la = logargs(r['dir'])
        exp_pt = r.get('pt', '4,8,16,32')
        ok(f'{tag}: logargs patch 32, pop_taus {exp_pt}', la.get('patch_size') == '32' and la.get('pop_taus') == exp_pt, f"{la.get('patch_size')} {la.get('pop_taus')}")
        if 'pt' in r:
            ok(f'{tag}: RESULT pt = PT', r['pt'] == PTV)
        pre = f"ett_{r['ds']}_p{r['pl']}_{r['cond']}_p32" + (f"_pt{r['pt'].replace(',', '-')}" if 'pt' in r else '') + '_seed42_'
        mine = [f for f in outs if f.startswith(pre) and f.endswith('.stdout')]
        ok(f'{tag}: one stdout file', len(mine) == 1, str(mine))
        if len(mine) == 1:
            txt = open(os.path.join(HERE, 'log', SU, mine[0])).read()
            nt = re.findall(r'len of tokens in sequence >> (\d+)', txt)
            ok(f'{tag}: 6 tokens', bool(nt) and all(int(x) == 6 for x in nt), str(nt[:2]))
            pm = re.findall(r'peak_mem_GB ([0-9.]+)', txt)
            ok(f'{tag}: peak memory printed', bool(pm), pm[-1] if pm else '')
        ok(f'{tag}: energy finite', all(math.isfinite(float(r[k])) for k in ('syn_energy_uJ', 'mse', 'mae')))
        if r['cond'].startswith('rd_pop_lif'):
            ft = neo_taus(r['dir'])
            target = want_pt if 'pt' in r else [4., 8., 16., 32.]
            ok(f'{tag}: model Neocortex taus', bool(ft) and all(all(abs(a - b) < 1e-3 for a, b in zip(t, target)) for _, t in ft),
               f'{len(ft)} neurons, {ft[:1]}')
        rates = {x['module']: float(x['rho']) for x in csv.DictReader(open(os.path.join(r['dir'], 'log', 'neuron_energy.csv')))}
        neo = {k.replace('.lif.neuron', '').replace('.emb_lif.neuron', '.emb'): f'{100 * v:.3f} %' for k, v in rates.items()
               if k.startswith(('encoding_neo', 'time_block'))}
        print(f"  info {tag}: test {float(r['mse']):.4f}, energy {float(r['syn_energy_uJ']):.2f} uJ, time {r['time_s']} s, Neocortex rates {neo}")
    a = [r for r in rows if r['cond'] == 'rd_pop_lif_memd' and 'pt' not in r]
    b = [kv(l) for l in open(os.path.join(HERE, 'results', 'flif-v1-ett-memdtune', 'raw.txt')) if l.startswith('RESULT')
         and ' cond=rd_pop_lif_memd ' in l and ' ds=ETTh2 pl=96 ' in l and ' seed=42 ' in l and ' patch=32 ' in l and not re.search(r' (emb|tl|lr)=', l)]
    ok('default identity smoke and its stored run found', len(a) == 1 and len(b) == 1, f'{len(a)} / {len(b)}')
    if len(a) == 1 and len(b) == 1:
        ok(f"default identity: epoch 0 identical to flif-v1-ett-memdtune ({b[0]['sha']})", epoch0(a[0]['dir'], b[0]['dir']))
    print('ALL PASS' if not FAILS else f'FAILED: {FAILS}')
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()
