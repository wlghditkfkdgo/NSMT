"""MODI 2026-11-30 (learnable tau, pre-registered in docs/MODI_PROJECT_LOG.md 2026-11-30; REPORT ONLY, no decision): the time constants
the _ltau runs learned. For every _ltau row of flif-v1-mitbih-bdlt / flif-v1-ett-bdlt it loads the checkpoint that was tested (MIT-BIH
model_state/best+model.pt = the final model; ETT model_state/checkpoint.pth = the best-validation model) and reads every 'tau_rho'
(tau[d, k] = 1 + exp(rho), branch k of unit d) and 'tau_s_rho' (soma tau_s[d]) of the Neocortex neurons. Per task, neuron type, Neocortex
neuron (input = encoding_neo, layer i = time_block.Mem.i) and branch: the initial value, the median and the 10 / 90 % quantiles over all units
of all runs, and the share of units that moved by more than 10 % from the initial value (in each direction).
Fail closed: a missing checkpoint, a run without tau parameters or a non-finite value stops.
Writes classification/results/flif-v1-cls-bdlt/{tau.md, tau.json}.
usage (classification folder): python tau_report_bdlt.py [--root <nsmt_flif_v1 dir>]
"""
import argparse
import json
import math
import os

import torch

import summarize_rd as SR

HERE = os.path.dirname(os.path.abspath(__file__))
SUITES = {'mitbih': ('classification', 'flif-v1-mitbih-bdlt', 'best+model.pt'), 'ett': ('forecasting', 'flif-v1-ett-bdlt', 'checkpoint.pth')}
INIT = {'lif': (2.,), 'pop_lif': (4., 8., 16., 32.)}


def part(key):
    key = key[len('inner.'):] if key.startswith('inner.') else key    # ETT checkpoints: the Forecaster wrapper prefixes 'inner.' (11-30 fix)
    if key.startswith('encoding_neo.'):
        return 'input'
    if key.startswith('time_block.Mem.'):
        return 'layer ' + key.split('.')[2]
    raise SystemExit(f'STOP: tau parameter outside the Neocortex: {key}')


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--root', default=os.path.dirname(HERE))
    ap.add_argument('--suites', default=None, help='mitbih_suite,ett_suite (test on other suites, e.g. the smoke ones); output to --out')
    ap.add_argument('--out', default=None); a = ap.parse_args(argv)
    suites = dict(SUITES)
    if a.suites:
        sm, se = a.suites.split(',')
        suites = {'mitbih': (SUITES['mitbih'][0], sm, SUITES['mitbih'][2]), 'ett': (SUITES['ett'][0], se, SUITES['ett'][2])}
    acc, nruns = {}, {}
    for task, (sub, suite, ck) in suites.items():
        for r in SR.read(os.path.join(a.root, sub, 'results', suite, 'raw.txt')):
            if not r['cond'].endswith('_ltau'):
                continue
            neu = 'pop_lif' if r['cond'].startswith('rd_pop_lif') else 'lif'
            p = os.path.join(r['dir'], 'model_state', ck)
            if not os.path.isfile(p):
                raise SystemExit(f'STOP: missing {p}')
            sd = torch.load(p, map_location='cpu')
            keys = [k for k in sd if k.endswith(('tau_rho', 'tau_s_rho'))]
            if not keys:
                raise SystemExit(f'STOP: no tau parameters in {p}')
            nruns[(task, neu)] = nruns.get((task, neu), 0) + 1
            for k in keys:
                tau = 1. + torch.exp(sd[k].double())
                if not torch.isfinite(tau).all():
                    raise SystemExit(f'STOP: non-finite tau in {p} {k}')
                if k.endswith('tau_s_rho'):
                    cols = [('soma', 2., tau.reshape(-1))]
                else:
                    cols = [(f'branch {j}' if neu == 'pop_lif' else 'membrane', INIT[neu][j], tau[:, j]) for j in range(tau.shape[1])]
                for nm, t0, v in cols:
                    acc.setdefault((task, neu, part(k), nm, t0), []).append(v)
    if not acc:
        raise SystemExit('STOP: no _ltau rows')
    # MODI 2026-12-01 (audit 198 fix): 'runs' / 'units' are counted per row (the checkpoints and units behind that row). Before, every row
    # showed the task x neuron run count, so the ETT layer-1 rows said 12 runs although only the 6 ETTm2 runs have a layer 1 (ETTh2: 1 layer).
    L = ['# Learned Neocortex time constants (_ltau runs; tau = 1 + exp(rho))', '',
         '| task | neuron | Neocortex neuron | tau | initial | median | 10 % .. 90 % | units shorter by > 10 % | units longer by > 10 % | runs | units |',
         '|---|---|---|---|---|---|---|---|---|---|---|']
    out = []
    for (task, neu, prt, nm, t0), vs in sorted(acc.items(), key=lambda x: (x[0][0], x[0][1], x[0][2], x[0][4] if x[0][3] != 'soma' else 1e9)):
        v = torch.cat(vs)
        q = torch.quantile(v, torch.tensor([.1, .5, .9], dtype=v.dtype)).tolist()
        sh, lo = float((v < 0.9 * t0).double().mean()), float((v > 1.1 * t0).double().mean())
        if not all(math.isfinite(x) for x in q):
            raise SystemExit('STOP: non-finite quantile')
        L.append(f'| {task} | {neu} | {prt} | {nm} | {t0:g} | {q[1]:.3f} | {q[0]:.3f} .. {q[2]:.3f} | {100 * sh:.1f} % | {100 * lo:.1f} % | {len(vs)} | {int(v.numel())} |')
        out.append(dict(task=task, neuron=neu, part=prt, tau=nm, init=t0, median=q[1], q10=q[0], q90=q[2], shorter=sh, longer=lo, runs=len(vs),
                        units=int(v.numel()), runs_task_neuron=nruns[(task, neu)]))
    od = a.out or os.path.join(a.root, 'classification', 'results', 'flif-v1-cls-bdlt')
    os.makedirs(od, exist_ok=True)
    open(os.path.join(od, 'tau.md'), 'w').write('\n'.join(L) + '\n')
    json.dump(out, open(os.path.join(od, 'tau.json'), 'w'), indent=1)
    print('\n'.join(L))


if __name__ == '__main__':
    main()
