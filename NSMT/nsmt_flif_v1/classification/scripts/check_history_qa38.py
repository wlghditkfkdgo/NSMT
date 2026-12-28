"""MODI 2026-12-28 (qa38 / E40 part 1): the records of every MIT-BIH run trained for qa38 against each other (written after the registration).

24 patches (kind p, validation fold): the confusion matrix of the evaluation (p1.json) against its raw predictions, the last [CONFUSION] line of the
  training console, and F1 / accuracy / recall / precision of the last logged epoch, computed from the raw predictions with the library, batch size and
  device of the training code (as check_history_qa37.py).
11 patches (kind t, test file read once after the last epoch): F1, precision, recall, accuracy and the class values computed from
  confusion_matrix.csv against final+result.csv and the RESULT row (six decimals); one 'test_last' line in the console and no validation or test
  column in the epoch log; 30 epochs. (The options of a run are compared by the completion check of the queue.)

usage (snn_recall python, a visible GPU, from classification/): python -I -B scripts/check_history_qa38.py --state <state> --manifest <json>
"""
import argparse
import csv
import json
import os
import re

import numpy as np
import torch
from torcheval.metrics import MulticlassAccuracy, MulticlassF1Score, MulticlassPrecision

ap = argparse.ArgumentParser()
ap.add_argument('--state', required=True)
ap.add_argument('--manifest', required=True)
a = ap.parse_args()


def logged(y, p):
    """the four logged metrics as train.val_one_epoch computes them"""
    y, p = (torch.tensor(v.astype(np.int64)).cuda() for v in (y, p))
    m = dict(val_f1=MulticlassF1Score(num_classes=5, average='macro'), val_tot_acc=MulticlassAccuracy(), val_acc=MulticlassAccuracy(num_classes=5, average=None),
             val_pre=MulticlassPrecision(num_classes=5, average='macro'))
    m = {k: v.to('cuda') for k, v in m.items()}
    for i in range(0, len(y), 512):
        for v in m.values():
            v.update(p[i:i + 512], y[i:i + 512])
    return {k: v.compute().mean().item() for k, v in m.items()}


def part_p(att, run):
    rec = json.load(open(os.path.join(att, 'out', 'p1.json')))
    z = np.load(os.path.join(att, 'out', 'p1_raw.npz'))
    c = np.array(rec['orders']['own']['conf'])
    r = np.zeros((5, 5), int)
    np.add.at(r, (z['label'], z['pred_own']), 1)
    line = [t for t in open(os.path.join(att, 'train.stdout'), errors='replace') if '[CONFUSION]' in t][-1]
    v = [int(t) for t in re.findall(r'-?\d+', line.split('[CONFUSION]', 1)[1])][-25:]
    h = list(csv.DictReader(open(os.path.join(run, 'log', 'best_log_0.csv'))))
    s = {k: f'{x:.6f}' == h[-1][k] for k, x in logged(z['label'], z['pred_own']).items()}
    return dict(raw_is_record=bool((r == c).all()), console_matrix=v == c.reshape(-1).tolist(), logged_metrics=all(s.values()), epochs=len(h) == 30, beats=int(c.sum()) == 15323)


def part_t(att, run):
    q = np.array([[int(x) for x in l.split(',')[1:]] for l in open(os.path.join(run, 'log', 'confusion_matrix.csv')).read().split('\n')[1:6]])
    tp, rec, pre = np.diag(q), np.diag(q) / q.sum(1), np.diag(q) / q.sum(0)
    f = 2 * tp / (q.sum(0) + q.sum(1))
    want = dict(overall_acc=tp.sum() / q.sum(), average_acc=rec.mean(), f1=f.mean(), precision=pre.mean(), sensitivity=rec.mean(),
                **{f'acc{i}': rec[i] for i in range(5)}, **{f'f1_{i}': f[i] for i in range(5)})
    row = {k.strip(): v.strip() for k, v in next(csv.DictReader(open(os.path.join(run, 'log', 'final+result.csv')))).items()}
    res = dict(t.split('=', 1) for t in [l for l in open(os.path.join(att, 'res', 'raw.txt')) if l.startswith('RESULT ')][0].split()[1:] if '=' in t)
    near = lambda x, y: abs(float(x) - float(y)) <= 1.01e-6            # the training code averages in float32
    con = open(os.path.join(att, 'console.txt'), errors='replace').read()
    h = list(csv.DictReader(open(os.path.join(run, 'log', 'best_log_0.csv'))))
    return dict(csv=all(near(row[k], v) for k, v in want.items()), result_row=near(res['f1'], want['f1']), beats=int(q.sum()) == 32833, epochs=len(h) == 30,
                test_once=con.count('test_last: weights of the last epoch saved') == 1 and con.count('Test was successfully done') == 1,
                no_test_in_history=not [k for k in h[0] if re.search('val|test|f1|acc', k)])


n = bad = 0
for j in json.load(open(a.manifest))['jobs']:
    root = os.path.join(a.state, 'jobs', j['id'])
    if not os.path.exists(os.path.join(root, 'DONE')):
        print(f"{j['id']:16s} not done"); bad += 1; continue                   # MODI 2026-12-29 (qa39): an unfinished run is an error
    att = os.path.join(root, json.load(open(os.path.join(root, 'DONE')))['attempt'])
    r = (part_p if j['kind'] == 'p' else part_t)(att, open(os.path.join(att, 'run_dir.txt')).read().strip())
    n += 1
    bad += not all(r.values())
    print(f"{j['id']:16s} {'ok ' if all(r.values()) else 'BAD'} {'all of ' + ', '.join(r) if all(r.values()) else r}")
print(f'{n} runs checked, {bad} bad')
raise SystemExit(bool(bad))
