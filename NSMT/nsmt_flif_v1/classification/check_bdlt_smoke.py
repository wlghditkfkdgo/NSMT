"""MODI 2026-11-30: checks of the 1-epoch smoke runs of the bidirectional / learnable-tau Neocortex (suites smoke-bdlt-mitbih-20261130,
smoke-bdlt-ett-20261130). Fail closed.
  - RESULT rows as queued (MIT-BIH: pop LIF x 6 variants, LIF bdhalf / ltau, the unidirectional pop LIF; ETT ETTh2 H96: pop LIF x 6
    variants + the unidirectional one, and ETTm2 H720 bdgate), SKIP 0
  - logargs: neo_bidir_merge / neo_learn_tau as the suffix says, neo_readout memd, ssa_pe 0, the Neocortex neuron of the condition
  - run folder carries _bd<m> / _ltau (none for the unidirectional run), the stdout prints the token count (MIT-BIH 11, ETT 6)
  - macro-F1 / MSE, energy and rho_neo finite; _ltau checkpoints hold finite tau parameters of the Neocortex only, initialised at the
    fixed values and moved after one epoch
  - ETT default path: the unidirectional smoke run's epoch-0 row (best_log_0.csv) and its inner validations (val_inner.csv, epoch 0)
    equal the stored flif-v1-ett-memdtune run (ETTh2 H96 seed 42, patch 32) string for string
Prints energy / parameter ratios against the unidirectional smoke run (report only).
usage (classification folder): python check_bdlt_smoke.py
"""
import math
import os
import re
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SU = {'mitbih': (os.path.join(HERE, 'results', 'smoke-bdlt-mitbih-20261130'), os.path.join(HERE, 'log', 'smoke-bdlt-mitbih-20261130')),
      'ett': (os.path.join(ROOT, 'forecasting', 'results', 'smoke-bdlt-ett-20261130'), os.path.join(ROOT, 'forecasting', 'log', 'smoke-bdlt-ett-20261130'))}
VAR = ('bdmean', 'bdsum', 'bdbnsum', 'bdhalf', 'bdgate', 'ltau')
WANT = {'mitbih': {f'rd_pop_lif_memd_{v}' for v in VAR} | {'rd_lif_memd_bdhalf', 'rd_lif_memd_ltau', 'rd_pop_lif_memd'},
        'ett': {(f'rd_pop_lif_memd_{v}', 'ETTh2', '96') for v in VAR} | {('rd_pop_lif_memd', 'ETTh2', '96'), ('rd_pop_lif_memd_bdgate', 'ETTm2', '720')}}
NTOK = {'mitbih': 11, 'ett': 6}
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


def suffix(c):
    for v in VAR:
        if c.endswith('_' + v):
            return v
    return ''


def main():
    for task, (res, log) in SU.items():
        raw = open(os.path.join(res, 'raw.txt')).read().splitlines()
        ok(f'{task}: no SKIP lines', not any(l.startswith('SKIP') for l in raw))
        rows = [kv(l) for l in raw if l.startswith('RESULT')]
        keys = [r['cond'] if task == 'mitbih' else (r['cond'], r['ds'], r['pl']) for r in rows]
        ok(f'{task}: RESULT rows as queued', sorted(map(str, keys)) == sorted(map(str, WANT[task])) and len(keys) == len(set(keys)), str(len(rows)))
        base = [r for r in rows if r['cond'] == 'rd_pop_lif_memd']
        e0 = float(base[0]['syn_energy_uJ']) if base else float('nan')
        p0 = float(base[0].get('params', 'nan')) if base else float('nan')
        for r in rows:
            v = suffix(r['cond']); tag = f"{task} {r['cond']}" + ('' if task == 'mitbih' else f" {r['ds']} H{r['pl']}")
            la = logargs(r['dir'])
            neu = 'pop_lif' if r['cond'].startswith('rd_pop_lif') else 'lif'
            want = {'neo_bidir_merge': v[2:] if v.startswith('bd') else 'none', 'neo_learn_tau': '1' if v == 'ltau' else '0',
                    'neo_readout': 'memd', 'ssa_pe': '0', 'neo_neuron': neu}
            got = {k: la.get(k) for k in want}
            ok(f'{tag}: logargs', got == want, str(got))
            comp = f'_bd{v[2:]}' if v.startswith('bd') else ('_ltau' if v == 'ltau' else '')
            bn = os.path.basename(r['dir'])
            ok(f'{tag}: run folder component', (comp in bn) if comp else ('_bd' not in bn and '_ltau' not in bn), bn[-60:])
            pre = f"mitbih_{r['cond']}_lr" if task == 'mitbih' else f"ett_{r['ds']}_p{r['pl']}_{r['cond']}_p32_seed"   # exact (11-30 fix: the
            so = [f for f in os.listdir(log) if f.endswith('.stdout') and f.startswith(pre)]                     # substring matched the suffixed runs)
            ok(f'{tag}: one stdout file', len(so) == 1, str(so))
            if len(so) == 1:
                nt = re.findall(r'len of tokens in sequence >> (\d+)', open(os.path.join(log, so[0])).read())
                ok(f'{tag}: {NTOK[task]} tokens', bool(nt) and all(int(x) == NTOK[task] for x in nt), str(nt[:2]))
            met = r['f1'] if task == 'mitbih' else r['mse']
            ok(f'{tag}: finite values', all(math.isfinite(float(x)) for x in (met, r['syn_energy_uJ'], r['rho_neo'])))
            same = task == 'mitbih' or (r['ds'], r['pl']) == ('ETTh2', '96')                                     # uni smoke = ETTh2 H96 only
            e, pr = float(r['syn_energy_uJ']), float(r.get('params', 'nan'))
            er = f'{e / e0:.3f}x uni smoke' if same else 'no uni smoke for this cell'
            prr = f'{pr / p0:.3f}x' if same else '-'
            ms = f'macro-F1 {100 * float(met):.2f}' if task == 'mitbih' else f'MSE {float(met):.4f}'
            print(f"  info {tag}: {ms}, energy {e:.3f} uJ ({er}), params {r.get('params', '?')} ({prr}), rho_neo {float(r['rho_neo']):.4f}, time {r['time_s']} s")
            if v == 'ltau':
                ck = os.path.join(r['dir'], 'model_state', 'best+model.pt' if task == 'mitbih' else 'checkpoint.pth')
                sd = torch.load(ck, map_location='cpu')
                rho = {(k[6:] if k.startswith('inner.') else k): t for k, t in sd.items() if k.endswith(('tau_rho', 'tau_s_rho'))}   # ETT: 'inner.' wrapper
                nn_ = 1 + int(la['time_num_layers'])                                                                       # embedding neuron + layers
                ok(f'{tag}: tau parameters in the checkpoint, Neocortex only', len(rho) == nn_ * (2 if neu == 'pop_lif' else 1)
                   and all(k.startswith(('encoding_neo.', 'time_block.')) for k in rho), f'{len(rho)} tensors, {sorted(rho)[:2]}')
                moved = []
                for k, t in rho.items():
                    tau = 1 + torch.exp(t.double())
                    init = torch.tensor([2.] if (neu == 'lif' or 'tau_s' in k) else [4., 8., 16., 32.], dtype=torch.float64)
                    init = init if tau.ndim == 1 else init.reshape(1, -1)
                    moved.append(float((tau / init - 1).abs().max()))
                    ok(f'{tag}: {k} finite', bool(torch.isfinite(tau).all()))
                ok(f'{tag}: tau moved after one epoch', max(moved) > 1e-4, f'max relative change {max(moved):.4f}')
    # ETT default path, epoch 0 vs the stored run
    st = [kv(l) for l in open(os.path.join(ROOT, 'forecasting', 'results', 'flif-v1-ett-memdtune', 'raw.txt')) if l.startswith('RESULT')]
    st = [d for d in st if d['cond'] == 'rd_pop_lif_memd' and d['ds'] == 'ETTh2' and d['pl'] == '96' and d['seed'] == '42' and d.get('patch') == '32'
          and not any(k in d for k in ('emb', 'tl', 'lr', 'stride', 'pt'))]
    sm = [kv(l) for l in open(os.path.join(SU['ett'][0], 'raw.txt')) if l.startswith('RESULT') and ' cond=rd_pop_lif_memd ' in l]
    ok('ETT default path: one stored and one smoke run', len(st) == 1 and len(sm) == 1)
    if len(st) == 1 and len(sm) == 1:
        a = open(os.path.join(st[0]['dir'], 'log', 'best_log_0.csv')).read().splitlines()[:2]
        b = open(os.path.join(sm[0]['dir'], 'log', 'best_log_0.csv')).read().splitlines()[:2]
        ok('ETT default path: epoch-0 row = stored run', a == b, f'{a[1:]} vs {b[1:]}')
        ia = [l for l in open(os.path.join(st[0]['dir'], 'log', 'val_inner.csv')).read().splitlines() if l.startswith('0,') or l.startswith('epoch')]
        ib = [l for l in open(os.path.join(sm[0]['dir'], 'log', 'val_inner.csv')).read().splitlines() if l.startswith('0,') or l.startswith('epoch')]
        ok('ETT default path: epoch-0 inner validations = stored run', ia == ib and len(ia) >= 4, f'{len(ia)} vs {len(ib)} lines')
    print('ALL PASS' if not FAILS else f'FAILED: {FAILS}')
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()
