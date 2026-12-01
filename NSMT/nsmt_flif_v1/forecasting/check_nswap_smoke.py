"""MODI 2026-12-02: checks of the 1-epoch smoke runs of the nswap batch (suite smoke-nswap-<date> in forecasting/results (ETT) and
classification/results (MIT-BIH); queue in the log entry). Fail closed.
  - RESULT rows exactly as queued (WANT), SKIP 0; every metric and energy finite
  - logargs: neo_neuron / neo_dh / tau_lr / neo_alpha / neo_sel_* / patch_size as the condition says, ssa_pe 0, wd_exclude_1d 1; the run
    folder carries _dh / _tlr0.02 / _sq0.5-pearson-shared exactly when set; the stdout prints the planned token count
  - DH runs: checkpoint holds the 3 mask buffers (density 1/4, D_out x D_in kept) and the masked weights are 0; rho_neo is a number
    (the DH layers are recorded); 6 DH tau tensors; tau_n / tau_m moved after one epoch (they are trained)
  - _ltau TAULR=0.02 runs: rho tensors present and moved; MIT-BIH sel / flif7 rows carry alpha=0.7
  - default-path identity (ETT): the fixed-tau rd_pop_lif_memd ETTh1 H96 seed 42 PATCH=32 smoke gives the stored m1 run's epoch-0 row
    (best_log_0.csv) and epoch-0 inner validations (val_inner.csv) string for string (the MIT-BIH default path is the reproduction
    gate of the driver: a full 30-epoch run, since one epoch changes its cosine schedule)
Reports (not checks): time per run and peak GPU memory per process from an nvidia-smi sampling file, the initial DH firing rate.
usage (forecasting folder): python check_nswap_smoke.py --suite smoke-nswap-<date> [--gpu_samples <file>]
"""
import argparse
import math
import os
import re
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
# (task, cond, ds, pl, patch, taulr) -> planned token count
WANT = {('ett', 'rd_dh_memd', 'ETTh1', '96', '32', None): 6, ('ett', 'rd_pop_lif_memd_ltau', 'ETTh1', '96', '32', '0.02'): 6,
        ('ett', 'rd_selflif_memd', 'ETTm1', '96', None, None): 24, ('ett', 'rd_flif7_memd', 'ETTm1', '96', None, None): 24,
        ('ett', 'rd_selflif_memd', 'ETTh1', '720', '16', None): 12, ('ett', 'spkall_lif', 'ETTh1', '96', '16', None): 12,
        ('ett', 'rd_pop_lif_memd', 'ETTh1', '96', '32', None): 6,
        ('mit', 'rd_dh_memd', 'MITBIH', '-', None, None): 11, ('mit', 'rd_pop_lif_memd_ltau', 'MITBIH', '-', None, '0.02'): 11,
        ('mit', 'rd_selflif_memd', 'MITBIH', '-', '8', None): 46, ('mit', 'rd_flif7_memd', 'MITBIH', '-', '8', None): 46,
        ('mit', 'rd_pop_lif_memd', 'MITBIH', '-', '16', None): 23, ('mit', 'spkall_lif', 'MITBIH', '-', '8', None): 46}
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


def state(d, task):
    p = os.path.join(d, 'model_state', 'checkpoint.pth' if task == 'ett' else 'best+model.pt')
    sd = torch.load(p, map_location='cpu')
    for k in ('model', 'state_dict', 'model_state_dict'):
        if isinstance(sd, dict) and k in sd and isinstance(sd[k], dict):
            sd = sd[k]
    return sd


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--suite', required=True); ap.add_argument('--gpu_samples', default=None)
    a = ap.parse_args(argv)
    rows = []
    for task, sub in (('ett', 'forecasting'), ('mit', 'classification')):
        raw = open(os.path.join(ROOT, sub, 'results', a.suite, 'raw.txt')).read().splitlines()
        ok(f'{task}: no SKIP lines', not any(l.startswith('SKIP') for l in raw))
        rows += [(task, kv(l)) for l in raw if l.startswith('RESULT')]
    keys = [(t, d['cond'], d.get('ds', d.get('dataset')), d.get('pl', '-'), d.get('patch'), d.get('taulr')) for t, d in rows]
    ok('RESULT rows exactly as queued', sorted(map(str, keys)) == sorted(map(str, WANT)) and len(keys) == len(set(keys)), f'{len(keys)} rows')
    for (task, d), k in zip(rows, keys):
        c = d['cond']; tag = ' '.join(str(x) for x in k)
        mets = ('mse', 'mae', 'syn_energy_uJ') if task == 'ett' else ('f1', 'overall_acc', 'syn_energy_uJ')
        ok(f'{tag}: finite', all(math.isfinite(float(d.get(m, 'nan'))) for m in mets))
        la = logargs(d['dir'])
        dh, tl, sel, q1 = c == 'rd_dh_memd', 'taulr' in d, c == 'rd_selflif_memd', c == 'rd_flif7_memd'
        want = {'ssa_pe': '0', 'wd_exclude_1d': '1', 'patch_size': k[4] or ('8' if task == 'ett' else '32')}
        if c != 'spkall_lif':
            want.update(neo_neuron='sel_flif' if sel else 'flif' if q1 else 'pop_lif', neo_dh='1' if dh else '0',
                        tau_lr='0.02' if (dh or tl) else '0.0')
            if sel or q1:
                want['neo_alpha'] = '0.7'
            if sel:
                want.update(neo_sel_q='0.5', neo_sel_stat='pearson', neo_sel_axis='shared')
        got = {x: la.get(x) for x in want}
        ok(f'{tag}: logargs', got == want, str(got) if got != want else '')
        ok(f'{tag}: no token_step', la.get('token_step') in (None, '0'))
        leaf = os.path.basename(d['dir'].rstrip('/'))
        ok(f'{tag}: run folder suffixes', ('_dh' in leaf) == dh and ('_tlr0.02' in leaf) == (dh or tl) and ('_sq0.5-pearson-shared' in leaf) == sel, leaf[-90:])
        if task == 'mit':
            ok(f'{tag}: RESULT alpha', d.get('alpha') == ('0.7' if (sel or q1) else '0.5'), d.get('alpha'))
        logd = os.path.join(ROOT, 'forecasting' if task == 'ett' else 'classification', 'log', a.suite)
        # MODI 2026-12-02 (smoke fix): the name after '<prefix><cond>' is matched as a whole: MIT-BIH puts _lr<v>_v<k>_wdx before
        # _p<patch> / _tlr<v> (my first pattern wanted _tlr right after the condition and missed the MIT-BIH TAULR run); a
        # remainder such as _ltau / _nml (another condition with this one as prefix) does not match
        pref = f"ett_{k[2]}_p{k[3]}_" if task == 'ett' else 'mitbih_'
        rest = re.compile(r'^(_lr[0-9.e-]+_v\d+)?(_wdx)?' + (rf'_p{k[4]}' if k[4] else '') + ('_tlr0.02' if tl else '')
                          + r'_seed42_\d{8}_[0-9a-f]+\.stdout$')
        so = [f for f in os.listdir(logd) if f.startswith(pref + c) and rest.match(f[len(pref + c):])]
        ok(f'{tag}: one stdout file', len(so) == 1, str(so))
        if len(so) == 1:
            txt = open(os.path.join(logd, so[0]), errors='replace').read()
            nt = re.findall(r'len of tokens in sequence >> (\d+)', txt)
            ok(f'{tag}: {WANT[k]} tokens', bool(nt) and all(int(x) == WANT[k] for x in nt), str(nt[:2]))
        sd = state(d['dir'], task)
        dhk = [x for x in sd if '.dh.' in x or x.endswith('layer.mask') or re.search(r'Mem\.\d+\.mask$', x)]
        if dh:
            masks = [x for x in sd if x.endswith('.mask') and ('encoding_neo' in x or 'time_block' in x)]
            ok(f'{tag}: 3 DH mask buffers', len(masks) == 3, str(masks))
            for mk in masks:
                pre = mk[:-len('mask')]
                M = sd[mk].float(); W = sd[pre + 'dh.dense.weight'].float()
                ok(f'{tag}: {mk} density 1/4, masked weights 0', abs(float(M.mean()) - .25) < 1e-9 and float((W * (1 - M)).abs().max()) == 0.)
            taus = [x for x in sd if x.endswith(('.dh.tau_n', '.dh.tau_m'))]
            ok(f'{tag}: 6 DH tau tensors', len(taus) == 6)
            # MODI 2026-12-02 (smoke fix): my first bound (U(2, 6) +- 0.5) ignored that tau_n / tau_m train at lr 0.02 (AdamW moves
            # about lr per step): bound = start range +- 0.02 x steps (ETT: steps of the epoch from the RESULT row; MIT-BIH one
            # epoch <= 160 steps at batch 512), all finite
            steps = int(d['best_epoch_val_epochs'].split(':')[-1].split('/')[1]) if task == 'ett' else 160
            w = .02 * steps
            rng = {'tau_n': (2., 6.), 'tau_m': (0., 4.)}
            ok(f'{tag}: DH tau_n / tau_m finite and within start range +- 0.02 x {steps} steps',
               all(bool(torch.isfinite(sd[x]).all()) and float(sd[x].min()) > rng[x.rsplit('.', 1)[1]][0] - w
                   and float(sd[x].max()) < rng[x.rsplit('.', 1)[1]][1] + w for x in taus),
               ', '.join(f"{x.rsplit('.', 3)[-3]}.{x.rsplit('.', 1)[1]} {float(sd[x].min()):.2f}..{float(sd[x].max()):.2f}" for x in taus))
            ok(f'{tag}: rho_neo recorded (DH layers counted)', d.get('rho_neo') not in (None, 'None') and math.isfinite(float(d['rho_neo'])),
               f"initial-epoch Neocortex firing rate {d.get('rho_neo')}")
        else:
            ok(f'{tag}: no DH tensors', not dhk, str(dhk[:3]))
        rho = {x: t for x, t in sd.items() if x.endswith(('tau_rho', 'tau_s_rho'))}
        if tl:
            mv = []
            for x, t in rho.items():
                init = torch.tensor([2.] if 'tau_s' in x else [4., 8., 16., 32.], dtype=torch.float64)
                init = init if t.ndim == 1 else init.reshape(1, -1)
                mv.append(float(((1 + torch.exp(t.double())) / init - 1).abs().max()))
            ok(f'{tag}: rho tensors present and moved', len(rho) > 0 and max(mv) > 1e-4, f'{len(rho)} tensors, max relative change {max(mv) if mv else 0:.4f}')
        else:
            ok(f'{tag}: no rho tensors', not rho)
        print(f"  info {tag}: {'MSE ' + d['mse'] if task == 'ett' else 'F1 ' + d['f1']}, energy {d['syn_energy_uJ']} uJ, rho_neo {d.get('rho_neo')}, "
              f"params {d.get('params')}, time {d['time_s']} s")
    # default-path identity (ETT, fixed tau, patch 32) against the stored m1 run
    ref = [kv(l) for l in open(os.path.join(ROOT, 'forecasting', 'results', 'flif-v1-ett-m1', 'raw.txt')) if l.startswith('RESULT')]
    ref = [d for d in ref if d['cond'] == 'rd_pop_lif_memd' and (d['ds'], d['pl'], d['seed']) == ('ETTh1', '96', '42') and d.get('patch') == '32'
           and 'head' not in d and 'stride' not in d]
    new = [d for t, d in rows if t == 'ett' and d['cond'] == 'rd_pop_lif_memd']
    ok('identity: one stored and one smoke run', len(ref) == 1 and len(new) == 1)
    if len(ref) == 1 and len(new) == 1:
        a0 = open(os.path.join(ref[0]['dir'], 'log', 'best_log_0.csv')).read().splitlines()[:2]
        b0 = open(os.path.join(new[0]['dir'], 'log', 'best_log_0.csv')).read().splitlines()[:2]
        ok('identity: epoch-0 row = stored m1 run', a0 == b0, f'{a0[1:]} vs {b0[1:]}')
        ia = [l for l in open(os.path.join(ref[0]['dir'], 'log', 'val_inner.csv')).read().splitlines() if l.startswith(('0,', 'epoch'))]
        ib = [l for l in open(os.path.join(new[0]['dir'], 'log', 'val_inner.csv')).read().splitlines() if l.startswith(('0,', 'epoch'))]
        ok('identity: epoch-0 inner validations = stored m1 run', ia == ib and len(ia) >= 4, f'{len(ia)} vs {len(ib)} lines')
    if a.gpu_samples and os.path.isfile(a.gpu_samples):
        peak = {}
        for ln in open(a.gpu_samples):
            p = ln.strip().split(',')
            if len(p) >= 2 and p[0].strip().isdigit():
                peak[p[0].strip()] = max(peak.get(p[0].strip(), 0), int(re.sub(r'\D', '', p[1]) or 0))
        print(f'  info peak GPU memory of the sampled smoke processes (MiB): max {max(peak.values()) if peak else "n/a"}, '
              f'{len(peak)} processes: {sorted(peak.values())[-8:]}')
    print('ALL PASS' if not FAILS else f'FAILED: {FAILS}')
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()
