"""MODI 2026-12-28 (qa38 / E40 part 2; pre-registered in docs/MODI_PROJECT_LOG.md): the anomaly-detection jobs of qa38_driver.py -- the shell
text of a job (BODY) and its completion check (CHECK: '' = accepted, or the reason). No torch, no numpy; tested by test_qa38_ad.py.

kinds  'ad'   training on the clean split and test (run_ad_split.sh). If an earlier attempt of the job finished its training (selection.json),
              the new attempt only repeats the test of those weights.
       'adt'  reproduction gate: training with the stored (legacy) split; history byte for byte and final weights bit by bit as the stored run
       'ade'  reproduction gate: the new test code on a stored run (stored scaler and windows): the stored AP / ROC-AUC on the same rows
"""
import csv
import json
import math
import os
import re
import shlex

from qa38_checks import logargs, result_row, sha256

HERE = os.path.dirname(os.path.abspath(__file__))
CLS = os.path.abspath(os.path.join(HERE, '..'))
AD = os.path.abspath(os.path.join(CLS, '..', 'anomaly_detection'))
Q = lambda c: ' '.join(shlex.quote(str(x)) for x in c)
PY = '/home/yschoi/.conda/envs/snn_recall/bin/python'
METRICS = ('ap', 'auroc', 'thr_val', 'raw_p', 'raw_r', 'raw_f1', 'pa_p', 'pa_r', 'pa_f1', 'syn_energy_uJ')


def trained_before(att):
    """the run folder of the latest earlier attempt whose training is complete, or ''."""
    d, k = os.path.split(att)
    for i in range(int(k[1:]) - 1, 0, -1):
        p = os.path.join(d, f'a{i}', 'res', 'run_dir.txt')
        if os.path.exists(p):
            run = open(p).read().strip()
            if run and os.path.exists(os.path.join(run, 'log', 'selection.json')) and not os.path.exists(os.path.join(run, 'log', 'eval.json')):
                return run
    return ''


def body_ad(d, j, att, lr, gpu):
    env = dict(COND=j['cond'], SUITE=j['suite'], RES=os.path.join(att, 'res'), LOG=lr, DATA_ROOT=d.ph['{ADDATA}'], PY=PY, THREADS='4', EPOCHS=j['epochs'],
               PATIENCE=j['patience'], SPLIT=j['split'])
    if j['kind'] == 'ad' and trained_before(att):
        env['RUN_DIR'] = trained_before(att)
    run = ['env'] + [f'{k}={v}' for k, v in env.items()] + ['bash', os.path.join(AD, 'scripts', 'run_ad_split.sh'), j['ds'], j['seed'], gpu]
    s = f'{Q(run)} > runner.stdout 2>&1; RC=$?; cat res/*.stdout > console.txt 2>/dev/null; cp res/run_dir.txt run_dir.txt'
    if j['kind'] == 'adt':
        g = j['gate']
        s += (f'; if [ $RC = 0 ]; then {Q([PY, "-I", "-B", os.path.join(HERE, "qa38_same_weights.py")])} "$(cat run_dir.txt)" '
              f'{shlex.quote(g["run"])} {g["weights_sha"]} weights_cmp.json > weights.stdout 2>&1; RC=$?; fi')
    return s


def body_ade(d, j, att, lr, gpu):
    c = [PY, '-B', os.path.join(CLS, 'eval_ad_split.py'), '--gate', '1', '--run', j['gate']['run'], '--root_path', os.path.join(d.ph['{ADDATA}'], j['ds']),
         '--out', os.path.join(att, 'out')]
    return f'{Q(c)} > eval.stdout 2>&1; RC=$?'


def replay(h, cap, patience):
    """best epoch and number of epochs that the early-stopping rule gives for the logged validation losses."""
    best, at, wait = float('inf'), -1, 0
    for i, r in enumerate(h):
        if r['val_loss'] < best:
            best, at, wait = r['val_loss'], i, 0
        else:
            wait += 1
        if wait >= patience:
            return at, i + 1, 'patience'
    return at, len(h), 'cap' if len(h) == cap else 'unfinished'


def windows(n, step, tail, win=100):
    k = (n - win) // step + 1
    return k + (1 if tail and (n - win) % step else 0)


def check_ad(j, att):
    r = result_row(os.path.join(att, 'res', 'raw.txt'))
    run = open(os.path.join(att, 'run_dir.txt')).read().strip()
    want = dict(ds=j['ds'], cond=j['cond'], seed=str(j['seed']), split='clean', epochs=str(j['epochs']), patience=str(j['patience']), pe='0', wdx='1', check='ok', dir=run)
    bad = {k: r.get(k) for k, v in want.items() if r.get(k) != v}
    if bad:
        return f'RESULT fields {bad}'
    roots = [os.path.realpath(open(os.path.join(os.path.dirname(att), a, 'lroot.txt')).read().strip()) + os.sep
             for a in os.listdir(os.path.dirname(att)) if re.fullmatch(r'a\d+', a)]
    if not any(os.path.realpath(run).startswith(x) for x in roots):
        return 'the run folder is not in a log root of this job'
    a = logargs(run)
    bad = [f'{k}={a.get(k)} (not {v})' for k, v in j['opts'].items() if a.get(k) != v]
    if bad:
        return f'options of the run: {bad}'
    log = os.path.join(run, 'log')
    sel, ev, thr, h = (json.load(open(os.path.join(log, f))) for f in ('selection.json', 'eval.json', 'threshold.json', 'val_history.json'))
    dual, reset = j['cond'] != 'spkall_lif', j['cond'].endswith('_nml')
    want = dict(data=j['ds'], seed=j['seed'], split='clean', kind='dual' if dual else 'ssa', neo_memoryless=reset, cap=j['epochs'], patience=j['patience'], params=j['params'],
                tokens=j['tokens'], cut=j['cut'], step=j['step'], train_file_sha=j['train_file_sha'], source=j.get('source') or sel['source'])
    bad = {k: sel.get(k) for k, v in want.items() if sel.get(k) != v}
    if bad:
        return f'selection record {bad}'
    # the split and the files
    ix = sel['index']
    if ix['rows_in_both'] != 0 or not ix['train_last_row'] < j['cut'] <= ix['val_first_row'] or ix['rows'] != j['n_train'] or ix['cut'] != j['cut'] \
            or ix['val_rows_scored'] != j['n_train'] - j['cut'] or ix['train_windows'] != windows(j['cut'], j['step'], False) \
            or ix['val_windows'] != windows(j['n_train'] - j['cut'], j['step'], False):
        return f'index report {ix}'
    for f, who in ((sel['files_opened'], 'training'), (thr['files_opened'], 'threshold')):
        if [os.path.basename(p) for p in f] != [j['train_file']]:
            return f'data files opened before the test ({who}): {f}'
    # early stopping, replayed from the full-precision history
    if [x['epoch'] for x in h] != list(range(len(h))) or replay(h, j['epochs'], j['patience']) != (sel['best_epoch'], sel['epochs_run'], sel['stop']):
        return f"early stopping: {replay(h, j['epochs'], j['patience'])} against {sel['best_epoch'], sel['epochs_run'], sel['stop']}"
    if h[sel['best_epoch']]['val_loss'] != sel['best_val_mse'] or not all(math.isfinite(x['train_loss']) and math.isfinite(x['val_loss']) for x in h):
        return 'validation history'
    rows = list(csv.DictReader(open(os.path.join(log, 'best_log_0.csv'))))
    if len(rows) != len(h) or any(abs(float(x['val_loss']) - y['val_loss']) > 1e-6 or abs(float(x['train_loss']) - y['train_loss']) > 1e-6 for x, y in zip(rows, h)):
        return 'best_log_0.csv against val_history.json'
    if sel['weights_sha'] != sha256(os.path.join(run, 'model_state', 'best+model.pt')) or ev['weights_sha'] != sel['weights_sha'] or thr['weights_sha'] != sel['weights_sha']:
        return 'weights'
    # the state is carried over all patches / reset at every patch, in training, validation and test
    steps = [] if not dual else [1] if reset else [j['tokens']]
    seen = [x['neo_steps_train'] for x in h] + [x['neo_steps_val'] for x in h] + [ev['neo_steps_val'], ev['neo_steps_test']]
    if any(s != steps for s in seen):
        return f'Neocortex steps {[s for s in seen if s != steps][:3]}, expected {steps}'
    # the test
    want = dict(data=j['ds'], seed=j['seed'], gate=0, kind=sel['kind'], neo_memoryless=reset, rows=j['n_test'], rows_scored=j['n_test'], n_points=j['n_test'],
                windows=windows(j['n_test'], j['step'], True), train_file_sha=j['train_file_sha'], best_epoch=sel['best_epoch'], thr_val=thr['thr_val'], check='ok')
    bad = {k: ev.get(k) for k, v in want.items() if ev.get(k) != v}
    if bad or ev['count_min'] < 1 or ev['label_time_equal'] is False:
        return f"test record {bad} count_min {ev['count_min']} time columns equal {ev['label_time_equal']}"
    if abs(ev['val_mse_repeat'] - sel['best_val_mse']) > 1e-7 * sel['best_val_mse']:
        return 'the validation MSE was not repeated'
    if not all(isinstance(ev[k], (int, float)) and math.isfinite(ev[k]) for k in METRICS) or not 0 < ev['ap'] < 1 or ev['n_anomaly'] <= 0:
        return 'metrics'
    for p in ('raw', 'pa'):
        t, f, n, u = (ev[f'{p}_{k}'] for k in ('tp', 'fp', 'fn', 'tn'))
        if t + f + n + u != ev['n_points'] or t + n != ev['n_anomaly'] or abs((2 * t / (2 * t + f + n) if t else 0.) - ev[f'{p}_f1']) > 1e-9:
            return f'{p} F1 against its counts'
    if ev['pa_fp'] != ev['raw_fp'] or ev['pa_tp'] < ev['raw_tp'] or sha256(os.path.join(log, 'scores.npz')) != ev['scores_sha']:
        return 'point adjustment counts or the score file'
    if abs(float(r['ap']) - ev['ap']) > 1e-6:
        return 'RESULT row against eval.json'
    return ''


def check_adt(j, att):
    run, g = open(os.path.join(att, 'run_dir.txt')).read().strip(), j['gate']
    if sha256(os.path.join(run, 'log', 'best_log_0.csv')) != g['csv_sha']:
        return 'gate: the history is not byte-identical to the stored run'
    sel = json.load(open(os.path.join(run, 'log', 'selection.json')))
    if sel['split'] != 'legacy' or [os.path.basename(p) for p in sel['files_opened']] != [j['train_file']]:
        return f"gate: split {sel['split']}, files {sel['files_opened']}"
    w = json.load(open(os.path.join(att, 'weights_cmp.json')))
    return '' if w['equal'] and w['n'] >= 20 else f"gate: final weights differ from the stored run ({w['different'][:3]} of {w['n']})"


def check_ade(j, att):
    ev, g = json.load(open(os.path.join(att, 'out', 'eval.json'))), j['gate']
    if ev['weights_sha'] != g['weights_sha'] or ev['gate'] != 1:
        return 'gate: weights'
    bad = {k: (ev[k], v) for k, v in dict(ap=g['aucpr'], auroc=g['aucroc'], anomaly_frac=g['anomaly_frac']).items() if abs(ev[k] - float(v)) > 5.1e-7}
    if bad or ev['n_points'] != int(g['n_points']):
        return f"gate: stored test values {bad}, rows {ev['n_points']} / {g['n_points']}"
    return ''


BODY = {'ad': body_ad, 'adt': body_ad, 'ade': body_ade}
CHECK = {'ad': check_ad, 'adt': check_adt, 'ade': check_ade}
