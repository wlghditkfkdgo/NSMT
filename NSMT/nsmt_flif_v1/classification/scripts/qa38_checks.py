"""MODI 2026-12-28 (qa38 / E40): the completion checks of the MIT-BIH jobs (used by qa38_driver.py; no torch, tested by test_qa38_checks.py).

check_p / check_t return '' (accepted) or the reason. F1 is never compared as a rounded string (qa37: float64 against the logged float32
value failed next to a rounding tie): the integer confusion matrices are compared, and logged values within 1.5e-6.
"""
import csv
import hashlib
import json
import math
import os
import re

N_VAL, N_TEST, N_CLS = 15323, 32833, 5                             # beats of validation fold 0 / of the test file
SKIP_FIELDS = ('time_s', 'sha', 'dir', 'tlast')                        # may differ between a gate run and the stored row
TRAIN_COLS = ['epoch', 'train_loss', 'train_ce', 'train_mse']


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def macro_f1(c):
    f = []
    for i in range(len(c)):
        s = sum(c[i]) + sum(r[i] for r in c)
        f.append(2 * c[i][i] / s if s else 0.)
    return sum(f) / len(f), f


def logargs(run):
    d = {}
    for l in open(os.path.join(run, 'logargs.txt'), encoding='utf-8'):
        m = re.match(r'^([A-Za-z_]\w*?)-{2,}(.*)$', l.rstrip('\n'))
        if m:
            d[m.group(1)] = m.group(2).lstrip('-')                     # (a leading minus sign is lost: no checked option is negative)
    return d


def options(j, run):
    a = logargs(run)
    bad = [f'{k}={a.get(k)} (not {v})' for k, v in j['opts'].items() if a.get(k) != v]
    return f'options of the run: {bad}' if bad else ''


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def history(run, epochs, val):
    rows = list(csv.DictReader(open(os.path.join(run, 'log', 'best_log_0.csv'))))
    if [int(r['epoch']) for r in rows] != list(range(epochs)):
        return rows, f'{len(rows)} epochs logged'
    has = any(c.startswith('val_') for c in rows[0])
    if has != val:
        return rows, f'validation columns {has}, expected {val}'
    if not all(math.isfinite(float(r['train_loss'])) for r in rows):
        return rows, 'non-finite training loss'
    return rows, ''


def last_confusion(stdout):
    line = [l for l in open(stdout, errors='replace') if '[CONFUSION]' in l]
    if not line:
        return None
    v = [int(t) for t in re.findall(r'\d+', line[-1].split('[CONFUSION]', 1)[1])]
    return [v[i * N_CLS:(i + 1) * N_CLS] for i in range(N_CLS)] if len(v) == N_CLS ** 2 else None


def check_p(j, att):
    run = open(os.path.join(att, 'run_dir.txt')).read().strip()
    d = json.load(open(os.path.join(att, 'out', 'p1.json')))
    o = d['orders'].get('own')
    want = dict(cond=j['cond'], seed=j['seed'], pe=j.get('pe', 0), n_tokens=24, params=j['params'], stored=0, fixed=-1, rr_mode='none')
    bad = {k: d.get(k) for k, v in want.items() if d.get(k) != v}
    if bad or list(d['orders']) != ['own']:
        return f'evaluation record {bad}'
    if o['n'] != N_VAL or sum(map(sum, o['conf'])) != N_VAL or not finite(o['f1']) or not finite(d['energy']['syn_energy_uJ']):
        return 'evaluation values'
    e = options(j, run)
    if e:
        return e
    rows, e = history(run, j['epochs'], True)
    if e:
        return e
    if d.get('raw_sha') != sha256(os.path.join(att, 'out', 'p1_raw.npz')):       # MODI 2026-12-29 (qa39)
        return 'the raw predictions are not those of the record'
    if not math.isfinite(float(rows[-1]['val_f1'])):
        return 'non-finite validation F1'
    if last_confusion(os.path.join(att, 'train.stdout')) != o['conf']:
        return 'the evaluated confusion matrix is not the one of the last epoch'
    if abs(float(rows[-1]['val_f1']) - macro_f1(o['conf'])[0]) > 1.5e-6:
        return f"logged F1 {rows[-1]['val_f1']} against {macro_f1(o['conf'])[0]:.8f}"
    q = json.load(open(os.path.join(run, 'log', 'qa36_run.json')))
    if set(q) != {'start', 'end'} or q['end']['epochs_run'] != j['epochs']:
        return 'start / end records'
    if d['weights_sha'] != sha256(os.path.join(run, 'model_state', 'best+model.pt')):
        return 'weights changed after the evaluation'
    if j['gate']:
        if sha256(os.path.join(run, 'log', 'best_log_0.csv')) != j['gate']['csv_sha']:
            return 'gate: the history is not byte-identical to the stored run'
        return same_weights(att)
    return ''


def same_weights(att):
    w = json.load(open(os.path.join(att, 'weights_cmp.json')))
    return '' if w['equal'] and w['n'] > 50 else f"gate: final weights differ from the stored run ({w['different'][:3]} of {w['n']})"


def result_row(raw):
    rows, skip = [], 0
    for l in open(raw):
        if l.startswith('RESULT '):
            rows.append(dict(kv.split('=', 1) for kv in l.split()[1:]))
        elif l.strip():
            skip += 1
    if len(rows) != 1 or skip:
        raise ValueError(f'{len(rows)} RESULT rows, {skip} other lines')
    return rows[0]


def check_t(j, att):
    r = result_row(os.path.join(att, 'res', 'raw.txt'))
    want = dict(cond=j['cond'], seed=str(j['seed']), dataset='MITBIH', lr='0.01', val='0', pe='0', wdx='1', epochs=str(j['epochs']), epochs_run=str(j['epochs']), tlast='1',
                params=str(j['params']), n_test=str(N_TEST))
    bad = {k: r.get(k) for k, v in want.items() if r.get(k) != v}
    extra = {'patch', 'stride', 'ht', 'pt', 'hwd', 'hdrop', 'asm', 'bs', 'wu', 'lpad', 'kdw', 'taulr', 'auxs'} & set(r)
    if bad or extra:
        return f'RESULT fields {bad} {sorted(extra)}'
    run = r['dir']
    if not os.path.realpath(run).startswith(os.path.realpath(open(os.path.join(att, 'lroot.txt')).read().strip()) + os.sep):
        return 'the run folder is not in the log root of this attempt'
    e = options(j, run)
    if e:
        return e
    rows, e = history(run, j['epochs'], False)
    if e:
        return e
    c = [[int(x) for x in l.strip().split(',')[1:]] for l in open(os.path.join(run, 'log', 'confusion_matrix.csv')).read().splitlines()[1:]]
    if sum(map(sum, c)) != int(r['n_test']):
        return 'confusion matrix total'
    m, f = macro_f1(c)
    if abs(m - float(r['f1'])) > 1.5e-6 or any(abs(f[i] - float(r[f'f1_{i}'])) > 1.5e-6 for i in range(N_CLS)):
        return f"F1 {r['f1']} against {m:.8f} from the confusion matrix"
    if not all(math.isfinite(float(r[k])) for k in ('overall_acc', 'syn_energy_uJ', 'firing_rate')):
        return 'non-finite metrics'
    out = [l for l in open(os.path.join(att, 'console.txt'), errors='replace')]
    n = [i for i, l in enumerate(out) if l.startswith('test_last: weights of the last epoch saved')]
    if len(n) != 1 or any('[CONFUSION]' in l for l in out[:n[0]]):
        return 'the test file was evaluated before the end of the training'
    if j['gate']:
        w = j['gate']['row']
        diff = {k: (r.get(k), v) for k, v in w.items() if k not in SKIP_FIELDS and r.get(k) != v}
        new = [k for k in r if k not in w and k not in SKIP_FIELDS]
        if diff or new:
            return f'gate: RESULT fields differ from the stored row {diff} {new}'
        old = list(csv.DictReader(open(os.path.join(j['gate']['run'], 'log', 'best_log_0.csv'))))
        if sha256(os.path.join(j['gate']['run'], 'log', 'best_log_0.csv')) != j['gate']['csv_sha']:
            return 'gate: the stored history changed'
        if [[x[k] for k in TRAIN_COLS] for x in old] != [[x[k] for k in TRAIN_COLS] for x in rows]:
            return 'gate: training columns differ from the stored history'
        return same_weights(att)
    return ''


CHECK = {'p': check_p, 't': check_t}
