"""MODI 2026-12-01: checks of the 1-epoch smoke runs of the m1 batch (suites smoke-m1-20261201, smoke-ltaup-20261201, smoke-m1id-20261201).
Fail closed.
  - RESULT rows as queued, SKIP 0
  - logargs: data, patch_size, token_step (stride runs), fc_head (flat / mean), neo_learn_tau, neo_memoryless / neo_shuffle as the cond
    says, ssa_pe 0; the run folder carries _hmean / _ltau exactly when set; the stdout prints the token count (32/16: 6, 8/4: 24, 16/8: 12,
    32/8: 10)
  - mse / mae / energy finite; the saved head is Linear(D -> H) for HEAD=mean and Linear(N * D -> H) otherwise
  - _ltau checkpoints hold finite Neocortex-only tau parameters that moved after one epoch
  - default-path identity (smoke-m1id): the fixed-tau ETTh2 H96 seed 42 runs at 8/4, 32/8, 32/16 give the stored runs' epoch-0 row
    (best_log_0.csv) and epoch-0 inner validations (val_inner.csv) string for string (flif-v1-ett-rd, -pgrid, -memdtune)
Prints energy of the mean-head runs against their flat counterparts and the peak GPU memory per run from the sampling file (report only).
usage (forecasting folder): python check_m1_smoke.py [--gpu_samples <file of nvidia-smi samples>]
"""
import argparse
import math
import os
import re
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RS = os.path.join(HERE, 'results'); LG = os.path.join(HERE, 'log')
NTOK = {(None, None): 24, ('16', None): 12, ('32', '8'): 10, ('32', None): 6}
WANT = {'smoke-m1-20261201': {('rd_pop_lif_memd', 'ETTh1', '96', None), ('rd_pop_lif_memd_nml', 'ETTh1', '96', None),
                              ('rd_pop_lif_memd_nshuf', 'ETTh1', '96', None), ('spkall_lif', 'ETTh1', '96', None),
                              ('rd_pop_lif_memd', 'ETTm1', '96', None), ('rd_pop_lif_memd', 'ETTm1', '96', 'mean'),
                              ('rd_pop_lif_memd_nml', 'ETTm1', '96', 'mean'), ('rd_pop_lif_memd_nshuf', 'ETTm1', '96', 'mean'),
                              ('spkall_lif', 'ETTm1', '96', 'mean'), ('rd_pop_lif_memd', 'ETTm2', '720', 'mean')},
        'smoke-ltaup-20261201': {('rd_pop_lif_memd_ltau', 'ETTh2', '96', (None, None)), ('rd_pop_lif_memd_ltau', 'ETTh2', '96', ('16', None)),
                                 ('rd_pop_lif_memd_ltau', 'ETTh2', '96', ('32', '8')), ('rd_pop_lif_memd_ltau', 'ETTm2', '720', (None, None))},
        'smoke-m1id-20261201': {('rd_pop_lif_memd', 'ETTh2', '96', (None, None)), ('rd_pop_lif_memd', 'ETTh2', '96', ('32', '8')),
                                ('rd_pop_lif_memd', 'ETTh2', '96', ('32', None))}}
STORED = {(None, None): 'flif-v1-ett-rd', ('32', '8'): 'flif-v1-ett-pgrid', ('32', None): 'flif-v1-ett-memdtune'}
EXTRA = ('emb', 'tl', 'lr', 'pt', 'bs', 'wu', 'drop', 'auxs', 'wd')   # 12-01 audit 200: + wd
FAILS = []


def ok(name, cond, info=''):
    print(f'{"PASS" if cond else "FAIL"} {name} {info}', flush=True)
    if not cond:
        FAILS.append(name)


def kv(l):
    return dict(t.split('=', 1) for t in l.split()[1:] if '=' in t)


def rows(suite):
    raw = open(os.path.join(RS, suite, 'raw.txt')).read().splitlines()
    ok(f'{suite}: no SKIP lines', not any(l.startswith('SKIP') for l in raw))
    return [kv(l) for l in raw if l.startswith('RESULT')]


def logargs(d):
    out = {}
    for ln in open(os.path.join(d, 'logargs.txt')):
        m = re.match(r'^(\w+)-+(.*)$', ln.rstrip('\n'))
        if m:
            out[m.group(1)] = m.group(2)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--gpu_samples', default=None); a = ap.parse_args(argv)
    got = {}
    for suite, want in WANT.items():
        R = rows(suite)
        keys = []
        for r in R:
            pt = (r.get('patch'), r.get('stride'))
            keys.append((r['cond'], r['ds'], r['pl'], r.get('head') if suite == 'smoke-m1-20261201' else pt))
        ok(f'{suite}: RESULT rows as queued', sorted(map(str, keys)) == sorted(map(str, want)) and len(keys) == len(set(keys)), str(len(R)))
        for r, k in zip(R, keys):
            tag = f'{suite} {r["cond"]} {r["ds"]} H{r["pl"]} head {r.get("head")} p/s {r.get("patch")}/{r.get("stride")}'
            got[(suite,) + k] = r
            la = logargs(r['dir'])
            pt = (r.get('patch'), r.get('stride'))
            want_la = {'data': r['ds'], 'patch_size': pt[0] or '8', 'ssa_pe': '0', 'fc_head': r.get('head') or 'flat',
                       'neo_learn_tau': '1' if r['cond'].endswith('_ltau') else '0',
                       'neo_memoryless': str(r['cond'].endswith('_nml')), 'neo_shuffle': str(r['cond'].endswith('_nshuf'))}
            if r['cond'] == 'spkall_lif':
                want_la.pop('neo_learn_tau'); want_la.pop('neo_memoryless'); want_la.pop('neo_shuffle')
            gl = {k2: la.get(k2) for k2 in want_la}
            ok(f'{tag}: logargs', gl == want_la, str(gl) if gl != want_la else '')
            if pt[1]:
                ok(f'{tag}: token_step', la.get('token_step') == pt[1] and la.get('token_pad') == '1', f"{la.get('token_step')} {la.get('token_pad')}")
            ok(f'{tag}: no other overrides', r.get('pe') == '0' and r.get('wdx') == '1' and r.get('vpe') == '4' and not any(x in r for x in EXTRA))
            bn = os.path.basename(os.path.dirname(r['dir']))
            ok(f'{tag}: folder components', (('_hmean' in bn) == (r.get('head') == 'mean')) and (('_ltau' in bn) == r['cond'].endswith('_ltau')), bn[-70:])
            pat = (rf"^ett_{r['ds']}_p{r['pl']}_{re.escape(r['cond'])}" + (rf"_p{pt[0]}" if pt[0] else '') + (rf"_s{pt[1]}" if pt[1] else '')
                   + ('_hmean' if r.get('head') == 'mean' else '') + rf"_seed{r['seed']}_.*\.stdout$")   # exact: runner order _p _s _h, then _seed
            so = [f for f in os.listdir(os.path.join(LG, suite)) if re.match(pat, f)]
            ok(f'{tag}: one stdout file', len(so) == 1, str(so))
            if len(so) == 1:
                nt = re.findall(r'len of tokens in sequence >> (\d+)', open(os.path.join(LG, suite, so[0])).read())
                ok(f'{tag}: {NTOK[pt]} tokens', bool(nt) and all(int(x) == NTOK[pt] for x in nt), str(nt[:2]))
            ok(f'{tag}: finite', all(math.isfinite(float(r[x])) for x in ('mse', 'mae', 'syn_energy_uJ')))
            sd = torch.load(os.path.join(r['dir'], 'model_state', 'checkpoint.pth'), map_location='cpu')
            hw = sd.get('head.weight')
            emb = int(la.get('embed_dim', la.get('emb', '0')) or 0)
            want_shape = (int(r['pl']), emb if r.get('head') == 'mean' else emb * NTOK[pt])
            ok(f'{tag}: head weight {want_shape}', hw is not None and tuple(hw.shape) == want_shape, str(None if hw is None else tuple(hw.shape)))
            rho = {k2: t for k2, t in sd.items() if k2.endswith(('tau_rho', 'tau_s_rho'))}
            if r['cond'].endswith('_ltau'):
                ok(f'{tag}: tau parameters, Neocortex only', len(rho) > 0 and all(k2.startswith(('inner.encoding_neo.', 'inner.time_block.')) for k2 in rho),
                   f'{len(rho)} tensors')
                mv = []
                for k2, t in rho.items():
                    tau = 1 + torch.exp(t.double())
                    init = torch.tensor([2.] if 'tau_s' in k2 else [4., 8., 16., 32.], dtype=torch.float64)
                    init = init if tau.ndim == 1 else init.reshape(1, -1)
                    ok(f'{tag}: {k2} finite', bool(torch.isfinite(tau).all()))
                    mv.append(float((tau / init - 1).abs().max()))
                ok(f'{tag}: tau moved after one epoch', max(mv) > 1e-4, f'max relative change {max(mv):.4f}')
            else:
                ok(f'{tag}: no tau parameters', not rho)
            print(f"  info {tag}: MSE {float(r['mse']):.4f}, energy {float(r['syn_energy_uJ']):.3f} uJ, params {r.get('params')}, time {r['time_s']} s")
    # mean vs flat energy (report)
    for c in ('rd_pop_lif_memd',):
        f, m = got.get(('smoke-m1-20261201', c, 'ETTm1', '96', None)), got.get(('smoke-m1-20261201', c, 'ETTm1', '96', 'mean'))
        if f and m:
            print(f"  info energy mean head / flat head (ETTm1 H96, 1 epoch): {float(m['syn_energy_uJ']) / float(f['syn_energy_uJ']):.3f}x, "
                  f"params {m.get('params')} vs {f.get('params')}")
    # default-path identity vs the stored runs
    for pt, su in STORED.items():
        r = got.get(('smoke-m1id-20261201', 'rd_pop_lif_memd', 'ETTh2', '96', pt))
        st = [kv(l) for l in open(os.path.join(RS, su, 'raw.txt')) if l.startswith('RESULT')]
        st = [d for d in st if d['cond'] == 'rd_pop_lif_memd' and (d['ds'], d['pl'], d['seed']) == ('ETTh2', '96', '42')
              and (d.get('patch'), d.get('stride')) == pt and not any(x in d for x in EXTRA + ('head',))]
        ok(f'identity {pt}: one stored and one smoke run', r is not None and len(st) == 1)
        if r is None or len(st) != 1:
            continue
        a0 = open(os.path.join(st[0]['dir'], 'log', 'best_log_0.csv')).read().splitlines()[:2]
        b0 = open(os.path.join(r['dir'], 'log', 'best_log_0.csv')).read().splitlines()[:2]
        ok(f'identity {pt}: epoch-0 row = stored run', a0 == b0, f'{a0[1:]} vs {b0[1:]}')
        ia = [l for l in open(os.path.join(st[0]['dir'], 'log', 'val_inner.csv')).read().splitlines() if l.startswith(('0,', 'epoch'))]
        ib = [l for l in open(os.path.join(r['dir'], 'log', 'val_inner.csv')).read().splitlines() if l.startswith(('0,', 'epoch'))]
        ok(f'identity {pt}: epoch-0 inner validations = stored run', ia == ib and len(ia) >= 4, f'{len(ia)} vs {len(ib)} lines')
    if a.gpu_samples and os.path.isfile(a.gpu_samples):
        peak = {}
        for ln in open(a.gpu_samples):
            p = ln.strip().split(',')
            if len(p) >= 2 and p[0].strip().isdigit():
                peak[p[0].strip()] = max(peak.get(p[0].strip(), 0), int(re.sub(r'\D', '', p[1]) or 0))
        print(f'  info peak GPU memory of the sampled smoke processes (MiB): max {max(peak.values()) if peak else "n/a"}, '
              f'{len(peak)} processes: {sorted(peak.values())[-6:]}')
    print('ALL PASS' if not FAILS else f'FAILED: {FAILS}')
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()
