"""MODI 2026-12-17 (qa20 / E22; user decision 12-17: the original NSMT checkpoint protocol, option (b); pre-registered in
docs/MODI_PROJECT_LOG.md 2026-12-17). Judge of qa20_driver.sh, nothing trained here.

Protocol (b) = the original NSMT procedure (nsmt_base/forecasting/train.py): early stopping on the end-of-epoch validation L1 with
the paper's patience for ETTh2 / ETTm2 (2), one validation per epoch (VPE=1), and the test on the weights of the epoch at which
training stopped (the 'last' weights; RESULT last_mse / last_mae / last_syn_energy_uJ). Everything else = the final ETT recipe
(HWD=10, DROP=0.1, patch 8 / stride 4, bias off), as qa18.

Runs (suite flif-v1-ett-qa20orig, 80): F8 = rd_pop_lif_memd, F8y = F8 + SYNC=1 (SpikF step loss), D8 = spkall_lif (Spikformer(DE)),
D8y = D8 + SYNC=1; ETTh2 / ETTm2 x H96 / H720 x seeds 42 / 7 / 2026 / 123 / 1024; PATIENCE=2 VPE=1 HWD=10 DROP=0.1.
Reproduction gates (suite flif-v1-ett-qa20-repro, 2): F8y and D8y, ETTh2 H96 seed 42 with the qa18 settings (PATIENCE / VPE unset)
= the stored qa18 rows (results/flif-v1-ett-qa18sync/raw.txt, content hashes below) in every field but time_s / sha / dir.

Registered comparisons (A vs B, pairs = ds x pl x seed, 20 pairs; registered values = the last weights):
  S1 F8y vs F8 (primary), S2 D8y vs D8, S4 F8 vs D8.
  r = MSE_A / MSE_B - 1 per pair, R = mean r. better = R <= -1 % and >= 14 / 20 pairs lower (2 / 3, rounded up); worse = R >= +1 %
  and >= 14 / 20 higher; else no clear difference. Bar = mean MSE and mean MAE (all 20 rows) of B minus A >= 0.001 each and energy
  ratio of means (last_syn_energy_uJ) <= 1.5 -> 'pass'; margins met but energy over -> 'energy over'; else 'below'.
  Rounding: every label is recomputed at 4 corners (metric of A +/- h, B -/+ h; energy of A +/- h, B -/+ h; h = half a unit of
  the printed 6th decimal, widened by 1e-6); a label that changes at any corner is 'withheld (rounding)'.
Reported only: S3 = R(S1) - R(S2) (percentage points); S5 F8y vs D8y; the 3-seed subset 42 / 7 / 2026 (12 pairs, >= 8 / 12, the
qa18 rule) and the new seeds 123 / 1024 alone (8 pairs, >= 6 / 8) for S1 / S2 / S4 / S5; the validation-best weights of the same runs (mse / mae / syn_energy_uJ) for S1 / S2 / S4; per-cell
mean r; best epoch and epochs run per condition and cell; protocol (b) vs (a) (qa18 settings, patience 10, VPE 4; stored rows,
seeds 42 / 7 / 2026) per condition, and S1 / S2 / S4 / S5 under (a) with best and with last weights; per condition and cell,
the number of runs whose learning rate fell before the stop (run stdout). A failure of this report-only
part is printed and does not withhold the registered verdicts.

Fail-closed: a missing / duplicate / extra RESULT, any SKIP, a field set other than the registered one, a fixed value off, a sha
other than the tag commit, n other than the test size, a non-finite / non-positive metric, epochs_run != min(E, best + 1 + 2), a
last value that differs from the best value when the best epoch is the last epoch, a run folder outside the suite or without the
registered name parts, a log/[last/]final+result.csv string that differs from RESULT -> stop (exit 1), no verdicts.

usage: python -I -B summarize_qa20.py --sha <short sha> [--gate-only | --precheck] [--no-artifacts] [--root <test folder>]
"""
import argparse
import glob
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
from decimal import Decimal, getcontext

getcontext().prec = 60
HERE = os.path.dirname(os.path.abspath(__file__))
TAG = 'exp/nsmt-flif-neo-20261217-qa20-prereg'
SB = 'flif-v1-ett-qa20orig'
GE = 'flif-v1-ett-qa20-repro'
OUTN = 'flif-v1-qa20'
STORED_SUITE = 'flif-v1-ett-qa18sync'
SEEDS = ('42', '7', '2026', '123', '1024')
SUB3 = ('42', '7', '2026')
NEWS = ('123', '1024')          # seeds not in qa18 (report only)
DSS = ('ETTh2', 'ETTm2')
PLS = ('96', '720')
EPOCHS = {'ETTh2': 100, 'ETTm2': 50}
PATIENCE = 2
NTEST = {('ETTh2', '96'): '1871520', ('ETTh2', '720'): '10891440', ('ETTm2', '96'): '7677600', ('ETTm2', '720'): '54437040'}
DATA_SHA = {'ETTh2.csv': 'a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b',
            'ETTm2.csv': 'db973ca252c6410a30d0469b13d696cf919648d0f3fd588c60f03fdbdbadd1fd'}
COND = {'F8': ('rd_pop_lif_memd', False), 'F8y': ('rd_pop_lif_memd', True), 'D8': ('spkall_lif', False), 'D8y': ('spkall_lif', True)}
EXP = {'rd_pop_lif_memd': 'nsmt_flif_v1_ett_dual', 'spkall_lif': 'nsmt_flif_v1_gen_ett'}
# stored qa18 rows of the two gates: sha256 of the whole RESULT line (computed 2026-12-17 from the committed raw.txt)
GATES = {'F8y': '998994fbe985fc80589c650a505a9df5219c5a97e3165a87c590f860cc14cf5d',
         'D8y': '92e09ce96c0c7bb08ff9b7d26ded06aba4c229779416e7d6e2a43c002325a122'}
GATE_FREE = ('time_s', 'sha', 'dir')
BASEKEYS = ('exp ds pl cond seed mse mae val_loss_best n total_op_M AC_op_M MAC_op_M params_M syops_firing_rate syn_energy_uJ '
            'neuron_lif_uJ neuron_model_fft_uJ neuron_model_direct_uJ total_fft_uJ total_direct_uJ rho_neo rho_hippo n_spiking_layers '
            'kappa last_mse last_mae').split()
LASTE = ('last_syn_energy_uJ', 'last_total_fft_uJ', 'last_total_direct_uJ', 'last_syops_firing_rate')
TAILKEYS = ('best_epoch_val_epochs', 'params', 'time_s', 'seq_len', 'drop', 'wdx', 'vpe', 'hwd')
POS = ('mse', 'mae', 'val_loss_best', 'last_mse', 'last_mae', 'syn_energy_uJ', 'total_fft_uJ', 'total_direct_uJ',
       'last_syn_energy_uJ', 'last_total_fft_uJ', 'last_total_direct_uJ', 'params_M', 'kappa')
FIXED = {'seq_len': '96', 'drop': '0.1', 'wdx': '1', 'vpe': '1', 'hwd': '10', 'pe': '0', 'patience': str(PATIENCE)}
CSV_BEST = ('mse', 'mae', 'val_loss_best', 'n', 'syn_energy_uJ', 'total_fft_uJ', 'total_direct_uJ', 'syops_firing_rate')
CSV_LAST = {'last_mse': 'mse', 'last_mae': 'mae', 'last_syn_energy_uJ': 'syn_energy_uJ', 'last_total_fft_uJ': 'total_fft_uJ',
            'last_total_direct_uJ': 'total_direct_uJ', 'last_syops_firing_rate': 'syops_firing_rate'}
# rounding half unit of the printed 6th decimal, widened by 1e-6 relative (Codex AH P1-3: exact Decimal arithmetic from the printed
# strings, no tolerance on the margins)
H = Decimal('0.0000005') * (1 + Decimal('0.000001'))
SIX = re.compile(r'\d+\.\d{6}')
SIXF = ('mse', 'mae', 'val_loss_best', 'last_mse', 'last_mae', 'syn_energy_uJ', 'last_syn_energy_uJ', 'total_fft_uJ', 'total_direct_uJ',
        'last_total_fft_uJ', 'last_total_direct_uJ', 'syops_firing_rate', 'last_syops_firing_rate')
# expected parameter counts per (model, ds, pl), from the stored qa18sync rows (step loss adds no parameter); Codex AH P2-3
PARAMS = {('rd_pop_lif_memd', 'ETTh2', '96'): '171072', ('rd_pop_lif_memd', 'ETTh2', '720'): '1129536',
          ('rd_pop_lif_memd', 'ETTm2', '96'): '179712', ('rd_pop_lif_memd', 'ETTm2', '720'): '1138176',
          ('spkall_lif', 'ETTh2', '96'): '169280', ('spkall_lif', 'ETTh2', '720'): '1127744',
          ('spkall_lif', 'ETTm2', '96'): '173440', ('spkall_lif', 'ETTm2', '720'): '1131904'}
# model options in logargs (Codex AH P2-4), read with the logargs format 'key---value' (a leading '-' of a value merges into the
# dashes, so negative defaults are not checked here)
LOGARGS_MODEL = {'rd_pop_lif_memd': {'model': 'myModel', 'neo_neuron': 'pop_lif', 'neo_where': 'both', 'hippo_ssa': 'False', 'hippo_T': '4',
                                     'hippo_xattn': 'True', 'hippo_xattn_mode': 'query', 'res_mode': 'iand', 'neo_res': 'ms',
                                     'neuron_all': 'lif', 'pop_soma_init': '0.5', 'neo_readout': 'memd'},
                 'spkall_lif': {'model': 'myModel', 'neo_neuron': 'sj_lif', 'hippo_ssa': 'True', 'hippo_T': '4', 'hippo_xattn': 'False',
                                'res_mode': 'iand', 'neo_res': 'none', 'neuron_all': 'lif', 'neo_readout': 'spike'}}
LOGARGS_COMMON = {'batch_size': '64', 'lr': '0.0005', 'scheduler': 'reduce', 'weight_decay': '0.06', 'patch_size': '8', 'embed_dim': '64',
                  'token_step': '0', 'ssa_pe': '0', 'wd_exclude_1d': '1', 'aux_alpha': '0.0', 'prefix_len': '0'}
# per dataset (runner HP lines: ETTh2 -nh 8 --mlp_ratios 0.5 --time_layers 1; ETTm2 -nh 16 --mlp_ratios 1 --time_layers 2)
LOGARGS_DS = {'ETTh2': {'num_heads': '8', 'mlp_ratios': '0.5', 'time_num_layers': '1'},
              'ETTm2': {'num_heads': '16', 'mlp_ratios': '1.0', 'time_num_layers': '2'}}
# test MSE / MAE of the recent-mean forecast (= summarize_qa18.MEAN0): a run within 0.1 % of both is a collapsed run
MEAN0 = {('ETTh2', '96'): ('0.352984', '0.387216'), ('ETTh2', '720'): ('0.450991', '0.460395'), ('ETTm2', '96'): ('0.229412', '0.307089'),
         ('ETTm2', '720'): ('0.433103', '0.418852')}
DEGEN_TOL = Decimal('0.001')
ROOTS = {'ett': HERE}           # tests point this elsewhere


class Stop(Exception):
    pass


def stop(msg):
    raise Stop(msg)


def keyset(name, sync, patience):
    ks = ['exp', 'ds', 'pl', 'cond', 'seed'] + BASEKEYS[5:] + (list(LASTE) if patience else []) + list(TAILKEYS)
    return ks + (['sync'] if sync else []) + (['patience'] if patience else []) + ['pe', 'sha', 'dir']


def parse_line(line, where):
    t = line.rstrip('\n').split(' ')
    if t[0] != 'RESULT':
        stop(f'{where}: not a RESULT line')
    d, order = {}, []
    for tok in t[1:]:
        if '=' not in tok:
            stop(f'{where}: token without "=": {tok!r}')
        k, v = tok.split('=', 1)
        if k in d:
            stop(f'{where}: key {k} twice')
        d[k] = v
        order.append(k)
    d['_order'] = order
    d['_line'] = line.rstrip('\n')
    return d


def read_raw(suite):
    p = os.path.join(ROOTS['ett'], 'results', suite, 'raw.txt')
    if not os.path.isfile(p):
        stop(f'{p}: missing')
    rows, skips = [], []
    with open(p) as f:
        for i, ln in enumerate(f, 1):
            if not ln.strip():
                continue
            if ln.startswith('SKIP'):
                skips.append(ln.strip())
            elif ln.startswith('RESULT '):
                rows.append(parse_line(ln, f'{suite}:{i}'))
            else:
                stop(f'{suite}:{i}: unexpected line {ln[:60]!r}')
    if skips:
        stop(f'{suite}: {len(skips)} SKIP line(s): {skips[0][:120]}')
    return rows


def fnum(d, k, where):
    try:
        x = float(d[k])
    except (KeyError, ValueError):
        stop(f'{where}: {k}={d.get(k)!r} is not a number')
    if not math.isfinite(x):
        stop(f'{where}: {k} not finite')
    return x


def which(d):
    for name, (c, y) in COND.items():
        if d.get('cond') == c and (d.get('sync') == '1') == y:
            return name
    return None


def check_row(d, sha, where, artifacts=True):
    name = which(d)
    if name is None:
        stop(f'{where}: unregistered condition cond={d.get("cond")} sync={d.get("sync")}')
    c, y = COND[name]
    want = keyset(name, y, True)
    if d['_order'] != want:
        stop(f'{where}: field set / order differs from the registered one (missing {sorted(set(want) - set(d["_order"]))}, '
             f'extra {sorted(set(d["_order"]) - set(want))})')
    if d['exp'] != EXP[c]:
        stop(f'{where}: exp={d["exp"]}')
    if d['ds'] not in DSS or d['pl'] not in PLS or d['seed'] not in SEEDS:
        stop(f'{where}: cell {d["ds"]} {d["pl"]} {d["seed"]} not registered')
    for k, v in FIXED.items():
        if d[k] != v:
            stop(f'{where}: {k}={d[k]} (registered {v})')
    if y and d['sync'] != '1':
        stop(f'{where}: sync={d["sync"]}')
    if d['sha'] != sha:
        stop(f'{where}: sha {d["sha"]} is not the registered commit {sha}')
    if d['n'] != NTEST[(d['ds'], d['pl'])]:
        stop(f'{where}: n={d["n"]}')
    for k in POS:
        if fnum(d, k, where) <= 0:
            stop(f'{where}: {k} <= 0')
    for k in SIXF:
        if not SIX.fullmatch(d[k]):
            stop(f'{where}: {k}={d[k]!r} is not printed with 6 decimals')
    for k in ('total_op_M', 'AC_op_M', 'MAC_op_M', 'neuron_lif_uJ', 'neuron_model_fft_uJ', 'neuron_model_direct_uJ', 'rho_hippo',
              'syops_firing_rate', 'last_syops_firing_rate'):
        if fnum(d, k, where) < 0:
            stop(f'{where}: {k} < 0')
    for k in ('syops_firing_rate', 'last_syops_firing_rate', 'rho_hippo') + (('rho_neo',) if c == 'rd_pop_lif_memd' else ()):
        if not 0 <= fnum(d, k, where) <= 1:
            stop(f'{where}: {k}={d[k]} outside [0, 1]')
    if c == 'spkall_lif' and d['rho_neo'] != 'None':
        stop(f'{where}: rho_neo={d["rho_neo"]} (Spikformer(DE) has no Neocortex: None)')
    if not d['n_spiking_layers'].isdigit():
        stop(f'{where}: n_spiking_layers={d["n_spiking_layers"]!r}')
    m = re.fullmatch(r'(\d+):(\d+\.\d{6}):(\d+)', d['best_epoch_val_epochs'])
    if not m:
        stop(f'{where}: best_epoch_val_epochs={d["best_epoch_val_epochs"]!r} (VPE=1: best:val:epochs)')
    b, v, e = int(m.group(1)), m.group(2), int(m.group(3))
    if v != d['val_loss_best']:
        stop(f'{where}: best_epoch val {v} != val_loss_best {d["val_loss_best"]}')
    if not 0 <= b < e <= EPOCHS[d['ds']]:
        stop(f'{where}: best epoch {b} / epochs run {e} outside 0 <= best < run <= E')
    if e != min(EPOCHS[d['ds']], b + 1 + PATIENCE):
        stop(f'{where}: epochs_run {e} != min(E, best {b} + 1 + {PATIENCE})')
    if b == e - 1 and any(d[f'last_{k}'] != d[k] for k in ('mse', 'mae', 'syn_energy_uJ', 'total_fft_uJ', 'total_direct_uJ',
                                                         'syops_firing_rate')):
        stop(f'{where}: best epoch = last epoch but last != best values')
    if not d['params'].isdigit() or abs(int(d['params']) / 1e6 - float(d['params_M'])) > 1e-6:
        stop(f'{where}: params {d["params"]} vs params_M {d["params_M"]}')
    if d['params'] != PARAMS[(c, d['ds'], d['pl'])]:
        stop(f'{where}: params {d["params"]} (registered {PARAMS[(c, d["ds"], d["pl"])]} for {c} {d["ds"]} {d["pl"]})')
    part = f'+{c}_hwd10{"_sync" if y else ""}_pat{PATIENCE}+seed{d["seed"]}+'
    root = os.path.join(ROOTS['ett'], 'log', SB, d['ds'], f'p{d["pl"]}') + os.sep
    rr = os.path.realpath(root) + os.sep
    if (not d['dir'].startswith(root) or not os.path.realpath(d['dir']).startswith(rr) or '..' in d['dir'].split(os.sep)
            or part not in d['dir'] or f'+epoch+{EPOCHS[d["ds"]]}+' not in d['dir']):
        stop(f'{where}: run folder {d["dir"]} is not a {SB} folder with {part}')
    if artifacts:
        artifact_checks(d, where)
    return name, b, e


def read_csv(p, where):
    if not os.path.isfile(p):
        stop(f'{where}: {p} missing')
    with open(p) as f:
        lines = [x.rstrip('\n') for x in f if x.strip()]
    if len(lines) != 2:
        stop(f'{where}: {p} has {len(lines)} lines')
    h, v = lines[0].split(','), lines[1].split(',')
    if len(h) != len(v):
        stop(f'{where}: {p} header / row length')
    if len(set(h)) != len(h):
        stop(f'{where}: {p} has a repeated column')
    return dict(zip(h, v))


def artifact_checks(d, where):
    b = read_csv(os.path.join(d['dir'], 'log', 'final+result.csv'), where)
    la = read_csv(os.path.join(d['dir'], 'log', 'last', 'final+result.csv'), where)
    if b.get('weights') != 'best' or la.get('weights') != 'last':
        stop(f'{where}: csv weights labels {b.get("weights")} / {la.get("weights")}')
    for k in CSV_BEST:
        if b.get(k) != d[k]:
            stop(f'{where}: log/final+result.csv {k}={b.get(k)} != RESULT {d[k]}')
    for k, ck in CSV_LAST.items():
        if la.get(ck) != d[k]:
            stop(f'{where}: log/last/final+result.csv {ck}={la.get(ck)} != RESULT {k}={d[k]}')
    for k in ('n', 'val_loss_best'):
        if la.get(k) != d[k]:
            stop(f'{where}: log/last/final+result.csv {k}={la.get(k)} != RESULT {d[k]}')
    for sub, cs in (('log', b), (os.path.join('log', 'last'), la)):
        fp = os.path.join(d['dir'], sub, 'full_precision.json')
        try:
            j = json.load(open(fp))
        except (OSError, ValueError) as ex:
            stop(f'{where}: {fp}: {ex}')
        for k in ('mse', 'mae', 'val_loss_best', 'syn_energy_uJ', 'total_fft_uJ', 'total_direct_uJ', 'syops_firing_rate'):
            if not isinstance(j.get(k), float) or f'{j[k]:.6f}' != cs.get(k):
                stop(f'{where}: {fp} {k}={j.get(k)} does not round to the csv {cs.get(k)}')
        if j.get('n') != int(cs.get('n', -1)) or j.get('weights') != cs.get('weights'):
            stop(f'{where}: {fp} n / weights differ from the csv')
    be = os.path.join(d['dir'], 'log', 'best_epoch.txt')
    bt = open(be).read().split() if os.path.isfile(be) else None
    if bt != d['best_epoch_val_epochs'].split(':'):
        stop(f'{where}: log/best_epoch.txt {bt} != RESULT best_epoch_val_epochs {d["best_epoch_val_epochs"]}')
    la_ = os.path.join(d['dir'], 'logargs.txt')
    if not os.path.isfile(la_):
        stop(f'{where}: logargs.txt missing')
    args = {}
    for ln in open(la_):
        m = re.match(r'^(\w+)-+(.*)$', ln.rstrip('\n'))
        if m:
            if m.group(1) in args:
                stop(f'{where}: logargs key {m.group(1)} twice')
            args[m.group(1)] = m.group(2)
    want = {'patience': str(PATIENCE), 'val_per_epoch': '1', 'head_wd': '10.0', 'head_dropout': '0.1',
            'step_loss': '1' if d.get('sync') == '1' else '0', 'seed': d['seed'], 'pred_len': d['pl'], 'seq_len': '96',
            'data': d['ds'], 'epoch': str(EPOCHS[d['ds']])}
    want.update(LOGARGS_COMMON)
    want.update(LOGARGS_DS[d['ds']])
    want.update(LOGARGS_MODEL[d['cond']])
    for k, v in want.items():
        if args.get(k) != v:
            stop(f'{where}: logargs {k}={args.get(k)!r} (want {v})')


def load_new(sha, artifacts=True):
    rows = read_raw(SB)
    got, meta = {}, {}
    for i, d in enumerate(rows):
        name, b, e = check_row(d, sha, f'{SB} row {i + 1}', artifacts)
        k = (name, d['ds'], d['pl'], d['seed'])
        if k in got:
            stop(f'{SB}: {k} twice')
        got[k] = d
        meta[k] = (b, e)
    want = {(n, ds, pl, s) for n in COND for ds in DSS for pl in PLS for s in SEEDS}
    if set(got) != want:
        stop(f'{SB}: {len(got)} rows; missing {sorted(want - set(got))[:4]} extra {sorted(set(got) - want)[:4]}')
    # params: the same per (condition family, ds, pl) for every seed and with / without SYNC
    for c in ('rd_pop_lif_memd', 'spkall_lif'):
        for ds in DSS:
            for pl in PLS:
                ps = {got[(n, ds, pl, s)]['params'] for n in COND if COND[n][0] == c for s in SEEDS}
                if len(ps) != 1:
                    stop(f'{SB}: params differ within {c} {ds} {pl}: {sorted(ps)}')
    return got, meta


def stored_rows():
    p = os.path.join(ROOTS['ett'], 'results', STORED_SUITE, 'raw.txt')
    out = {}
    with open(p) as f:
        for ln in f:
            if not ln.startswith('RESULT '):
                continue
            d = parse_line(ln, STORED_SUITE)
            if d.get('ds') == 'ETTh2' and d.get('pl') == '96' and d.get('seed') == '42':
                name = 'F8y' if d.get('cond') == 'rd_pop_lif_memd' else ('D8y' if d.get('cond') == 'spkall_lif' else None)
                if name:
                    if name in out:
                        stop(f'{STORED_SUITE}: two stored rows for {name}')
                    out[name] = d
    for name, h in GATES.items():
        if name not in out:
            stop(f'{STORED_SUITE}: stored {name} row missing')
        if hashlib.sha256(out[name]['_line'].encode()).hexdigest() != h:
            stop(f'{STORED_SUITE}: stored {name} row content hash differs')
    return out


def gate_check(sha):
    st = stored_rows()
    rows = read_raw(GE)
    got = {}
    for i, d in enumerate(rows):
        name = which(d)
        if name not in GATES:
            stop(f'{GE} row {i + 1}: not a gate ({d.get("cond")} sync={d.get("sync")})')
        if name in got:
            stop(f'{GE}: {name} twice')
        if d.get('sha') != sha:
            stop(f'{GE} {name}: sha {d.get("sha")} != {sha}')
        got[name] = d
    if set(got) != set(GATES):
        stop(f'{GE}: gates {sorted(got)} (want {sorted(GATES)})')
    out = []
    for name in sorted(GATES):
        a, b = got[name], st[name]
        if a['_order'] != b['_order']:
            stop(f'gate {name}: field set / order differs from the stored row')
        diff = [k for k in a['_order'] if k not in GATE_FREE and a[k] != b[k]]
        if diff:
            stop(f'gate {name}: differs from the stored qa18 row in {diff}: ' +
                 ', '.join(f'{k} {a[k]} vs {b[k]}' for k in diff[:6]))
        out.append(f'gate {name} ETTh2 H96 seed 42: PASS ({len(a["_order"]) - len(GATE_FREE)} fields equal)')
    return out


# ---------------------------------------------------------------- verdicts
def need(n):
    return math.ceil(2 * n / 3)


def labels(ma, mb, aa, ab, ea=None, eb=None):
    """Decimal lists (paired): MSE of A / B, MAE of A / B, energy of A / B (None = no energy: bar 'N/A'). Exact arithmetic."""
    n = len(ma)
    r = [a / b - 1 for a, b in zip(ma, mb)]
    R = sum(r) / n
    lo = sum(a < b for a, b in zip(ma, mb))
    hi = sum(a > b for a, b in zip(ma, mb))
    k = need(n)
    v = 'better' if (R <= Decimal('-0.01') and lo >= k) else ('worse' if (R >= Decimal('0.01') and hi >= k) else 'no clear difference')
    dm = sum(mb) / n - sum(ma) / n
    da = sum(ab) / n - sum(aa) / n
    acc = dm >= Decimal('0.001') and da >= Decimal('0.001')
    if ea is None:
        ex, bar = None, 'N/A'
    else:
        ex = (sum(ea) / n) / (sum(eb) / n)
        bar = 'pass' if (acc and ex <= Decimal('1.5')) else ('energy over' if acc else 'below')
    return {'verdict': v, 'bar': bar}, {'R_pct': float(100 * R), 'n_lower': lo, 'n_higher': hi, 'n': n, 'need': k,
                                        'mse_margin': float(dm), 'mae_margin': float(da),
                                        'energy_ratio': None if ex is None else float(ex), 'r_pct': [float(100 * x) for x in r]}


def dec(X, q, k):
    v = X[q][k]
    if not SIX.fullmatch(v):
        stop(f'{q} {k}={v!r}: not printed with 6 decimals')
    return Decimal(v)


def compare(A, B, keys, mk='last_mse', ak='last_mae', ek='last_syn_energy_uJ'):
    """ek None: no energy (the (a) last weights have no energy of their own; Codex AH P1-4)"""
    g = lambda X, k: [dec(X, q, k) for q in keys]  # noqa: E731
    ma, mb, aa, ab = g(A, mk), g(B, mk), g(A, ak), g(B, ak)
    ea, eb = (g(A, ek), g(B, ek)) if ek else (None, None)
    lab, num = labels(ma, mb, aa, ab, ea, eb)
    out = dict(lab)
    for sm in (1, -1):
        for se in (1, -1):
            c, _ = labels([x + sm * H for x in ma], [x - sm * H for x in mb], [x + sm * H for x in aa], [x - sm * H for x in ab],
                          None if ea is None else [x + se * H for x in ea], None if eb is None else [x - se * H for x in eb])
            for k in lab:
                if c[k] != lab[k]:
                    out[k] = f'withheld (rounding; nominal {lab[k]})'
    num.update(out)
    return num


def degenerate(d, mk='last_mse', ak='last_mae'):
    """recent-mean collapse (as summarize_qa18.degenerate, Codex AC P1-2 there; Codex AH P2-3 here): 'collapsed' = both printed MSE and
    MAE within 0.1 % of the recent-mean forecast; 'possibly collapsed (rounding)' = within it for some value inside the printed half
    unit; None otherwise. Applied to the registered (last) weights and to the best weights of the reported view."""
    m0, a0 = (Decimal(x) for x in MEAN0[(d['ds'], d['pl'])])

    def gaps(v, ref):
        v = Decimal(v)
        near = Decimal(0) if v - H <= ref <= v + H else min(abs(v - H - ref), abs(v + H - ref)) / ref
        return abs(v / ref - 1), near
    (em, nm), (ea, na) = gaps(d[mk], m0), gaps(d[ak], a0)
    if em <= DEGEN_TOL and ea <= DEGEN_TOL:
        return 'collapsed'
    if nm <= DEGEN_TOL and na <= DEGEN_TOL:
        return 'possibly collapsed (rounding)'
    return None


def with_degen(x, A, B, keys, mk, ak):
    """a comparison with a collapsed or possibly collapsed run in it is withheld (no seed excluded)"""
    bad = [f'{q} {w}' for q in keys for X in (A, B) for w in [degenerate(X[q], mk, ak)] if w]
    if bad:
        x['verdict'] = f'withheld: recipe failure (collapsed run(s): {"; ".join(bad[:4])})'
        x['bar'] = 'withheld: recipe failure'
        x['degenerate'] = bad
    return x


def pairs(got, a, b, seeds):
    keys = [(ds, pl, s) for ds in DSS for pl in PLS for s in seeds]
    A = {k: got[(a,) + k] for k in keys}
    B = {k: got[(b,) + k] for k in keys}
    return A, B, keys


COMPS = {'S1': ('F8y', 'F8', 'step loss on pop LIF (na)'), 'S2': ('D8y', 'D8', 'step loss on Spikformer(DE)'),
         'S4': ('F8', 'D8', 'pop LIF (na) vs Spikformer(DE)'), 'S5': ('F8y', 'D8y', 'with step loss, pop LIF (na) vs Spikformer(DE)')}
REGISTERED = ('S1', 'S2', 'S4')


QA18SYNC_SHA = '9befd69f4fda34ec913d24c332534c1949f8eededaa47c96db79fd45a6b13a39'   # whole raw.txt of flif-v1-ett-qa18sync (24 rows)


def stored_a():
    """Protocol (a) rows (qa18 settings: patience 10, VPE 4) for the report-only protocol comparison, seeds 42 / 7 / 2026:
    F8 / D8 via summarize_qa18.load_stored (content hashes fixed at the qa18 registration), F8y / D8y from the qa18sync raw.txt
    (whole-file sha256 fixed above). Read only."""
    spec = importlib.util.spec_from_file_location('summarize_qa18_for_qa20', os.path.join(HERE, 'summarize_qa18.py'))
    Q = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(Q)        # Codex AH P1-2: by path (python -I does not put the script folder on sys.path)
    out = {}
    for name in ('F8', 'D8'):
        for ds in DSS:
            for pl in PLS:
                rows = Q.load_stored(f'{name}:{ds}:{pl}')
                for s in SUB3:
                    out[(name, ds, pl, s)] = rows[s]
    p = os.path.join(ROOTS['ett'], 'results', STORED_SUITE, 'raw.txt')
    if hashlib.sha256(open(p, 'rb').read()).hexdigest() != QA18SYNC_SHA:
        stop(f'{p}: content differs from the qa18sync file fixed at the qa20 registration')
    for i, ln in enumerate(open(p), 1):
        if not ln.startswith('RESULT '):
            continue
        d = parse_line(ln, f'{STORED_SUITE}:{i}')
        name = {'rd_pop_lif_memd': 'F8y', 'spkall_lif': 'D8y'}.get(d.get('cond'))
        k = (name, d.get('ds'), d.get('pl'), d.get('seed'))
        if name is None or d.get('sync') != '1' or d.get('vpe') != '4' or k in out:
            stop(f'{STORED_SUITE}:{i}: unexpected or duplicate row {k}')
        out[k] = d
    want = {(n, ds, pl, s) for n in COND for ds in DSS for pl in PLS for s in SUB3}
    if set(out) != want:
        stop(f'protocol (a) rows: {len(out)} (want 48)')
    for k, d in out.items():
        for f in ('mse', 'mae', 'last_mse', 'last_mae', 'syn_energy_uJ'):
            if fnum(d, f, f'(a) {k}') <= 0:
                stop(f'(a) {k}: {f} <= 0')
    return out


def protocol_report(got, A):
    """report only: (b) vs (a) per condition (12 pairs, seeds 42 / 7 / 2026), and S1 / S2 / S4 / S5 under (a) best and (a) last"""
    keys = [(ds, pl, s) for ds in DSS for pl in PLS for s in SUB3]
    out = {}
    for n in COND:
        for va, vb, mk_a, mk_b in (('(b) last', '(a) best = registered under (a)', 'last_mse', 'mse'),
                                   ('(b) last', '(a) last', 'last_mse', 'last_mse'), ('(b) best', '(a) best', 'mse', 'mse')):
            r = [float(got[(n,) + k][mk_a]) / float(A[(n,) + k][mk_b]) - 1 for k in keys]
            lo = sum(x < 0 for x in r)
            out[f'{n}: {va} vs {vb}'] = {'R_pct': 100 * sum(r) / len(r), 'n_lower': lo, 'n': len(r)}
    for s, (a, b, _) in COMPS.items():
        AA = {k: A[(a,) + k] for k in keys}
        BB = {k: A[(b,) + k] for k in keys}
        out[f'{s} under (a), best weights'] = compare(AA, BB, keys, 'mse', 'mae', 'syn_energy_uJ')
        out[f'{s} under (a), last weights (no energy: the (a) rows have none for the last weights; bar N/A)'] = \
            compare(AA, BB, keys, 'last_mse', 'last_mae', None)
    return out


LRLINE = re.compile(r'^epoch (\d+) \(lr=([0-9.]+e[+-]\d+)\) ')


def lr_report(got, meta):
    """report only: per run, did the learning rate fall below its first value before training stopped? Read from the run's
    stdout (log/<suite>/ett_<ds>_p<pl>_<cond>_hwd10[_sync]_pat2_seed<s>_*.stdout, lines 'epoch k (lr=...)', printed after
    the scheduler step). With patience 2 the plateau scheduler (patience 2, threshold 1e-4 relative) can lower the rate only
    when an improvement smaller than its threshold resets early stopping but not the scheduler."""
    out, bad = {}, []
    for (n, ds, pl, s), d in got.items():
        c, y = COND[n]
        pat = os.path.join(ROOTS['ett'], 'log', SB, f'ett_{ds}_p{pl}_{c}_hwd10{"_sync" if y else ""}_pat2_seed{s}_*.stdout')
        fs = glob.glob(pat)
        if len(fs) != 1:
            bad.append(f'{n} {ds} {pl} {s}: {len(fs)} stdout files')
            continue
        lrs = [(int(m.group(1)), float(m.group(2))) for m in map(LRLINE.match, open(fs[0], errors='replace')) if m]
        if [e for e, _ in lrs] != list(range(meta[(n, ds, pl, s)][1])):
            bad.append(f'{n} {ds} {pl} {s}: epoch lines {len(lrs)} != epochs run {meta[(n, ds, pl, s)][1]}')
            continue
        k = f'{n} {ds} H{pl}'
        o = out.setdefault(k, {'runs_with_lr_drop': 0, 'n': 0, 'first_drop_epoch': []})
        o['n'] += 1
        dr = [e for e, lr in lrs if lr < lrs[0][1]]
        if dr:
            o['runs_with_lr_drop'] += 1
            o['first_drop_epoch'].append(dr[0])
            o.setdefault('epochs_after_first_drop', []).append(len(lrs) - 1 - dr[0])
    if bad:
        return {'not computed': '; '.join(bad[:4]) + (f' (+{len(bad) - 4} more)' if len(bad) > 4 else '')}
    return dict(sorted(out.items()))


def tie_report(got, meta):
    """report only (Codex AH P2-1): epochs after the best whose validation loss equals the best value at the 6 printed decimals of
    log/best_log_0.csv (the original EarlyStopping counts an equal value as an improvement, ours does not; float ties are not visible
    here, so this is an upper-level indicator only)"""
    n_runs, n_eq, where = 0, 0, []
    for (n, ds, pl, s), d in got.items():
        p = os.path.join(d['dir'], 'log', 'best_log_0.csv')
        if not os.path.isfile(p):
            return {'not computed': f'{p} missing'}
        rows = [ln.rstrip('\n').split(',') for ln in open(p) if ln.strip()]
        h = rows[0]
        if 'val_loss' not in h or len(rows) - 1 != meta[(n, ds, pl, s)][1]:
            return {'not computed': f'{p}: no val_loss column or {len(rows) - 1} epochs (run {meta[(n, ds, pl, s)][1]})'}
        vi = h.index('val_loss')
        b = meta[(n, ds, pl, s)][0]
        eq = [int(r[0]) for r in rows[1:] if int(r[0]) > b and r[vi] == d['val_loss_best']]
        n_runs += 1
        if eq:
            n_eq += 1
            where.append(f'{n} {ds} {pl} {s} epochs {eq}')
    return {'runs': n_runs, 'runs_with_a_6_decimal_tie_after_best': n_eq, 'where': where}


def action_label(x):
    """S1 label with priority (Codex AH P2-7); 'no clear difference' is not 'no effect'"""
    v, b = x['verdict'], x['bar']
    if v.startswith('withheld') or b.startswith('withheld'):
        return 'S1 withheld -> no adoption decision'
    if v == 'worse':
        return 'S1 worse -> keep the existing loss'
    if v == 'better' and b == 'pass':
        return 'S1 better and bar pass -> step loss is an adoption candidate for pop LIF (na) under protocol (b)'
    if b == 'energy over':
        return 'S1 accuracy margins met but energy over 1.5x -> not adopted'
    if b == 'below':
        return 'S1 adoption margins not met -> keep the existing loss under protocol (b) as well'
    return 'S1 no basis for the step loss under protocol (b) (bar pass without a clear difference)'


def score_predictions(res, meta):
    """registered predictions P1-P5 (entry section 8, scoring rule fixed after Codex AH P2-9); None = scoring withheld"""
    R = res['registered']
    out = {}
    w = lambda x: x['verdict'].startswith('withheld') or x['bar'].startswith('withheld')  # noqa: E731
    s1 = R['S1']
    out['P1'] = None if w(s1) else (s1['verdict'] == 'no clear difference' and s1['bar'] == 'below' and -1 < s1['R_pct'] < 0
                                    and s1['mae_margin'] < 0.001)
    out['P1_direction_12of20'] = s1['n_lower'] >= 12
    out['P2'] = None if w(R['S2']) else (R['S2']['verdict'] == 'no clear difference' and R['S2']['bar'] == 'below')
    s4 = R['S4']
    out['P3'] = None if w(s4) else (s4['verdict'] == 'no clear difference' and s4['bar'] == 'below' and abs(s4['R_pct']) < 1)
    pr = res['report'].get('protocol', {})
    if 'not computed' in pr:
        out['P4_hits_of_4'] = None
    else:
        out['P4_hits_of_4'] = sum(pr[f'{n}: (b) last vs (a) best = registered under (a)']['R_pct'] > 0 for n in COND)
    meds = {}
    for ds in DSS:                     # P5: per dataset, median epochs run of its 40 runs <= 10, and no run reaches the epoch cap
        es = sorted(meta[k][1] for k in meta if k[1] == ds)
        meds[ds] = (es[len(es) // 2 - 1] + es[len(es) // 2]) / 2
    out['P5_medians'] = meds
    out['P5'] = all(m <= 10 for m in meds.values()) and not any(meta[k][1] == EPOCHS[k[1]] for k in meta)
    return out


def readings(got, meta):
    res = {'registered': {}, 'report': {}}
    for s, (a, b, what) in COMPS.items():
        A, B, keys = pairs(got, a, b, SEEDS)
        x = with_degen(compare(A, B, keys), A, B, keys, 'last_mse', 'last_mae')
        x['what'] = what
        x['cells'] = {f'{ds} H{pl}': {'mean_r_pct': sum(100 * (float(A[(ds, pl, q)]['last_mse']) / float(B[(ds, pl, q)]['last_mse']) - 1)
                                                        for q in SEEDS) / len(SEEDS),
                                       'n_lower': sum(float(A[(ds, pl, q)]['last_mse']) < float(B[(ds, pl, q)]['last_mse']) for q in SEEDS)}
                      for ds in DSS for pl in PLS}
        (res['registered'] if s in REGISTERED else res['report'])[s] = x
        A3, B3, k3 = pairs(got, a, b, SUB3)
        res['report'][f'{s}_3seed_qa18rule'] = with_degen(compare(A3, B3, k3), A3, B3, k3, 'last_mse', 'last_mae')
        An, Bn, kn = pairs(got, a, b, NEWS)
        res['report'][f'{s}_newseeds_123_1024'] = with_degen(compare(An, Bn, kn), An, Bn, kn, 'last_mse', 'last_mae')
        res['report'][f'{s}_bestweights'] = with_degen(compare(A, B, keys, 'mse', 'mae', 'syn_energy_uJ'), A, B, keys, 'mse', 'mae')
    res['report']['S3_interaction_pp'] = res['registered']['S1']['R_pct'] - res['registered']['S2']['R_pct']
    ep = {}
    for n in COND:
        for ds in DSS:
            for pl in PLS:
                bs = [meta[(n, ds, pl, s)][0] for s in SEEDS]
                es = [meta[(n, ds, pl, s)][1] for s in SEEDS]
                ep[f'{n} {ds} H{pl}'] = {'best_epoch': bs, 'epochs_run': es}
    res['report']['epochs'] = ep
    res['report']['lr_drop'] = lr_report(got, meta)
    try:                     # report only: a failure here does not withhold the registered verdicts; it is printed
        res['report']['protocol'] = protocol_report(got, stored_a())
    except (Exception, SystemExit) as e:          # summarize_qa18.Stop is a SystemExit (Codex AH P1-2)
        res['report']['protocol'] = {'not computed': f'{type(e).__name__}: {e}'}
    res['report']['ties'] = tie_report(got, meta)
    res['action_S1'] = action_label(res['registered']['S1'])
    res['predictions'] = score_predictions(res, meta)
    return res


def fmt(x):
    return (f"{x['verdict']}; bar {x['bar']} | R {x['R_pct']:+.3f} %, lower {x['n_lower']} / {x['n']} (need {x['need']}), "
            f"MSE margin {x['mse_margin']:+.6f}, MAE margin {x['mae_margin']:+.6f}, "
            + ('energy N/A' if x['energy_ratio'] is None else f"energy {x['energy_ratio']:.3f}x"))


def write_summary(res, sha, gates):
    od = os.path.join(ROOTS['ett'], 'results', OUTN)
    os.makedirs(od, exist_ok=True)
    L = [f'# qa20 (E22) summary — protocol (b): patience 2, one validation per epoch, last weights; sha {sha}', '']
    L += [f'- {g}' for g in gates] + ['', '## Registered (20 pairs, last weights)', '']
    for s, x in res['registered'].items():
        L.append(f"- **{s}** {COMPS[s][0]} vs {COMPS[s][1]} ({x['what']}): {fmt(x)}")
        L.append('  - cells: ' + '; '.join(f"{c} {v['mean_r_pct']:+.3f} % ({v['n_lower']} / 5)" for c, v in x['cells'].items()))
    L += ['', f"**S1 label:** {res['action_S1']}",
          f"  - beside it (Codex AH P2-8), new seeds 123 / 1024 only (8 pairs, report only): {fmt(res['report']['S1_newseeds_123_1024'])}", '',
          'Note: 14 / 20 is a 2/3 rule, not a significance test (the pairs share one test period and the seeds).', '']
    L += ['## Reported only', '', f"- S3 interaction R(S1) - R(S2): {res['report']['S3_interaction_pp']:+.3f} pp"]
    for s in ('S5', 'S1_3seed_qa18rule', 'S2_3seed_qa18rule', 'S4_3seed_qa18rule', 'S5_3seed_qa18rule', 'S1_newseeds_123_1024',
              'S2_newseeds_123_1024', 'S4_newseeds_123_1024', 'S5_newseeds_123_1024', 'S1_bestweights', 'S2_bestweights',
              'S4_bestweights', 'S5_bestweights'):
        L.append(f'- {s}: {fmt(res["report"][s])}')
    L += ['', '## Epochs (best epoch / epochs run, seeds 42 / 7 / 2026 / 123 / 1024)', '']
    for k, v in res['report']['epochs'].items():
        L.append(f"- {k}: best {v['best_epoch']}, run {v['epochs_run']}")
    L += ['', '## Learning-rate drops before the stop (report only; from the run stdout)', '']
    for k, v in res['report']['lr_drop'].items():
        L.append(f'- {k}: {v}' if isinstance(v, str) else f"- {k}: {v['runs_with_lr_drop']} / {v['n']} runs, first drop epochs {v['first_drop_epoch']}")
    t = res['report']['ties']
    L += ['', f'- 6-decimal validation ties after the best epoch: {t}']
    L += ['', '## Predictions (section 8; None = scoring withheld)', '', f"- {res['predictions']}"]
    L += ['', '## Protocol (b) vs (a) (report only; seeds 42 / 7 / 2026, 12 pairs; (a) = qa18 settings, patience 10, VPE 4)', '']
    for k, v in res['report']['protocol'].items():
        if isinstance(v, str):
            L.append(f'- {k}: {v}')
        elif 'verdict' in v:
            L.append(f'- {k}: {fmt(v)}')
        else:
            L.append(f"- {k}: R {v['R_pct']:+.3f} %, lower {v['n_lower']} / {v['n']}")
    open(os.path.join(od, 'summary.md'), 'w').write('\n'.join(L) + '\n')
    json.dump({'sha': sha, 'gates': gates, **res}, open(os.path.join(od, 'decision.json'), 'w'), indent=1)
    return '\n'.join(L)


def data_check():
    for f, h in DATA_SHA.items():
        p = os.path.join(ROOTS['ett'], 'dataset', 'ETT-small', f)
        if hashlib.sha256(open(p, 'rb').read()).hexdigest() != h:
            stop(f'{p}: sha256 differs from the registered data')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--sha', required=True)
    ap.add_argument('--gate-only', action='store_true')
    ap.add_argument('--precheck', action='store_true')
    ap.add_argument('--no-artifacts', action='store_true')
    ap.add_argument('--root', default=None, help='tests only: a forecasting-folder copy with results/ log/ dataset/ (default: this folder)')
    a = ap.parse_args(argv)
    if a.root:
        ROOTS['ett'] = a.root
    try:
        if a.precheck:
            stored_rows()
            data_check()
            print(f'precheck: stored qa18 gate rows (2, content hashes) and data sha256 OK; sha {a.sha}')
            return 0
        gates = gate_check(a.sha)
        for g in gates:
            print(g)
        if a.gate_only:
            return 0
        got, meta = load_new(a.sha, not a.no_artifacts)
        print(write_summary(readings(got, meta), a.sha, gates))
        return 0
    except Stop as e:
        print(f'STOP: {e}')
        return 1


if __name__ == '__main__':
    sys.exit(main())
