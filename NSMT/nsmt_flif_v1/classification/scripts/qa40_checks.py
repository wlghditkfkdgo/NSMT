"""MODI 2026-12-29 (qa40 / E42): the completion checks of the qa40 jobs (used by qa40_driver.py; no torch; tested by test_qa40.py).

Each check returns '' (accepted) or the reason. No score is judged here: only that the run is the registered one, complete and consistent.
  both   the run folder is inside the log root of the attempt; every argument in logargs.txt is the registered one (the complete list, qa40_jobs.py); the
         data folder is the registered one; the query LIF is among the recorded spiking layers; TensorBoard events and weights exist
  't'    the MIT-BIH checks of qa38 (one RESULT row, 30 epochs, no validation column, F1 = the confusion matrix, the test file evaluated once, after
         the training)
  'e'    one RESULT row with exactly the fields of the stored rows + nw; 4 validations per epoch at the registered steps; the best weights = the lowest
         validation L1; the stop = 10 epochs without a new best (or the epoch limit); both test evaluations after the training, once each; the row =
         final+result.csv = full_precision.json; size and window count as registered; real-valued operations at most the registered number (syops takes
         an all-zero input for spikes, so a layer that is silent for a whole test batch lowers the count)
  both   the two Linear layers of the projection appear with D x r real-valued multiplications per row each (per-layer record)
"""
import csv
import glob
import json
import math
import os
import re

import qa38_checks as q

PATHS = ('date', 'device', 'save_result_path', 'save_log_path', 'save_model_state_path', 'root_path')
FIELDS = {'exp', 'ds', 'pl', 'cond', 'seed', 'mse', 'mae', 'val_loss_best', 'n', 'total_op_M', 'AC_op_M', 'MAC_op_M', 'params_M', 'syops_firing_rate', 'syn_energy_uJ', 'neuron_lif_uJ',
          'neuron_model_fft_uJ', 'neuron_model_direct_uJ', 'total_fft_uJ', 'total_direct_uJ', 'rho_neo', 'rho_hippo', 'n_spiking_layers', 'kappa', 'last_mse', 'last_mae',
          'best_epoch_val_epochs', 'params', 'time_s', 'seq_len', 'drop', 'wdx', 'vpe', 'hwd', 'nw', 'pe', 'sha', 'dir'}
QLIF = 'data_block.0.ssa.q_lif.neuron'
PATIENCE = 10
ROWS = {'t': 11, 'e': 168}                                             # projected rows per window: 11 patches; 24 patches x 7 channels


def table(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def common(j, att, run):
    if not os.path.realpath(run).startswith(os.path.realpath(open(os.path.join(att, 'lroot.txt')).read().strip()) + os.sep):
        return 'the run folder is not in the log root of this attempt'
    a = q.logargs(run)
    bad = {k: (a.get(k), v) for k, v in j['args'].items() if a.get(k) != v}
    more = sorted(set(a) - set(j['args']) - set(PATHS))
    if bad or more:
        return f'arguments of the run: {bad} {more}'
    if os.path.realpath(a['root_path']) != os.path.realpath(j['root']):
        return f"data folder {a['root_path']}"
    for p in ('model_state/best+model.pt', 'model_state/config.pt') + (('model_state/checkpoint.pth',) if j['kind'] == 'e' else ()):
        if not os.path.exists(os.path.join(run, p)) or not os.path.getsize(os.path.join(run, p)):
            return f'no {p}'
    if any(not glob.glob(os.path.join(run, 'log', t, 'events*')) for t in ('train_0', 'val_0')):
        return 'no TensorBoard events'
    t = open(os.path.join(run, 'log', 'model+info+per+layer.txt'), errors='replace').read()
    m = re.findall(r'\(q_linear\): LowRankLinear\(\n\s*\(down\): Linear\((.*)\)\n\s*\(up\): Linear\((.*)\)\n\s*\)\n', t)
    for x in m[0] if len(m) == 1 else ('', ''):                        # 'params, % Params, ACs, % ACs, MACs, % MACs, spike rate'
        x = x.split(', ')
        if len(x) != 7 or x[2] != '0.0 Ops' or not x[4].endswith(' K Ops') or abs(float(x[4].split()[0]) - j['D'] * j['rank'] * ROWS[j['kind']] / 1e3) > .0051:
            return f'the operations of the projection {x}'
    e = table(os.path.join(run, 'log', 'neuron_energy.csv'))
    r = [x for x in e if x['module'] == QLIF]
    if len(r) != 1 or r[0]['kind'] != 'lif' or r[0]['T'] != '4' or not 0. <= float(r[0]['rho']) <= 1.:
        return 'the query LIF is not recorded once'
    return ''


def check_t(j, att):
    why = q.check_t(j, att)
    return why or common(j, att, q.result_row(os.path.join(att, 'res', 'raw.txt'))['dir'])


def check_e(j, att):
    r = q.result_row(os.path.join(att, 'res', 'raw.txt'))
    if set(r) != FIELDS:
        return f'RESULT fields {sorted(set(r) ^ FIELDS)}'
    want = dict(exp='nsmt_flif_v1_ett_dual', ds=j['dataset'], pl=str(j['pred_len']), cond=j['cond'], seed=str(j['seed']), n=str(j['n']), params=str(j['params']), n_spiking_layers=str(j['n_layers']),
                seq_len='96', drop='0.1', hwd='10', wdx='1', vpe='4', pe='0', nw='0')
    bad = {k: r[k] for k, v in want.items() if r[k] != v}
    if bad:
        return f'RESULT values {bad}'
    run = r['dir']
    e = common(j, att, run)
    if e:
        return e
    num = {k: float(r[k]) for k in ('mse', 'mae', 'last_mse', 'last_mae', 'val_loss_best', 'AC_op_M', 'MAC_op_M', 'syn_energy_uJ', 'syops_firing_rate', 'rho_neo', 'rho_hippo')}
    if not all(math.isfinite(v) for v in num.values()) or min(num['mse'], num['mae'], num['last_mse'], num['last_mae']) <= 0:
        return 'non-finite or non-positive values'
    if num['MAC_op_M'] > j['mac_M'] + 1.01e-4:                          # both sides rounded at 1e-4
        return f"real-valued operations {r['MAC_op_M']} M, more than {j['mac_M']:.4f} M"
    if abs(num['syn_energy_uJ'] - .9 * num['AC_op_M'] - 4.6 * num['MAC_op_M']) > 3e-4:
        return 'energy is not 0.9 pJ x AC + 4.6 pJ x MAC'
    # the training record
    log = os.path.join(run, 'log')
    h, v = table(os.path.join(log, 'best_log_0.csv')), table(os.path.join(log, 'val_inner.csv'))
    E = len(h)
    if [int(x['epoch']) for x in h] != list(range(E)) or not E or not all(math.isfinite(float(x[k])) for x in h for k in ('train_loss', 'val_loss', 'val_mse', 'val_mae')):
        return f'{E} epochs logged, or non-finite losses'
    n = int(v[0]['steps_per_epoch'])
    steps = [math.ceil(n * k / 4) for k in (1, 2, 3)] + [n]
    if [(int(x['epoch']), int(x['step']), int(x['steps_per_epoch'])) for x in v] != [(i, s, n) for i in range(E) for s in steps]:
        return 'the validations are not 4 per epoch at the registered steps'
    if any(v[4 * i + 3][k] != h[i][k] for i in range(E) for k in ('val_loss', 'val_mse', 'val_mae')):
        return 'the epoch rows are not the last validation of the epoch'
    m = re.fullmatch(r'(\d+) (\d+\.\d{6}) (\d+) (\d+)/(\d+)\n?', open(os.path.join(log, 'best_epoch.txt')).read())
    if not m:
        return 'best_epoch.txt'
    be, bv, ne, bs, ns = int(m[1]), m[2], int(m[3]), int(m[4]), int(m[5])
    at = [x['val_loss'] for x in v if (int(x['epoch']), int(x['step'])) == (be, bs)]
    if ne != E or ns != n or at != [bv] or min(float(x['val_loss']) for x in v) != float(bv) or r['val_loss_best'] != bv or r['best_epoch_val_epochs'] != f'{be}:{bv}:{ne}:{bs}/{ns}':
        return 'the best weights are not those of the lowest validation L1'
    wait = E - 1 - be
    if not (wait == PATIENCE and E <= j['epochs'] or E == j['epochs'] and wait < PATIENCE):
        return f'{E} epochs with the best at epoch {be}: not the stopping rule'
    # the two evaluations
    for w, d, ks in (('best', log, {'mse': 'mse', 'mae': 'mae'}), ('last', os.path.join(log, 'last'), {'mse': 'last_mse', 'mae': 'last_mae'})):
        t, p = table(os.path.join(d, 'final+result.csv')), json.load(open(os.path.join(d, 'full_precision.json')))
        if len(t) != 1 or t[0]['weights'] != w or p['weights'] != w or p['n'] != j['n'] or t[0]['n'] != str(j['n']) or any(t[0][a] != r[b] or f'{p[a]:.6f}' != r[b] for a, b in ks.items()):
            return f'{w}: final+result.csv, full_precision.json and the RESULT row differ'
        if w == 'best' and any(t[0][k] != r[k] for k in t[0] if k in r):
            return 'final+result.csv and the RESULT row differ'
    c = open(os.path.join(att, 'console.txt'), errors='replace').read().splitlines()
    ep = [i for i, l in enumerate(c) if re.match(r'epoch \d+ \(lr=', l)]
    te = [(i, l.split()[0]) for i, l in enumerate(c) if ' test mse=' in l]
    if len(ep) != E or [t for _, t in te] != ['[last]', '[best]'] or not ep[-1] < te[0][0]:
        return 'the test split was not evaluated once per weights after the training'
    if ('Early stopping' in c) != (wait == PATIENCE):
        return 'early stopping line'
    return ''


CHECK = {'t': check_t, 'e': check_e}
