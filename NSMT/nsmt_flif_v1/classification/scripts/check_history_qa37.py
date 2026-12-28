"""MODI 2026-12-28 (qa37 / E39): the same record check for every trained and stored run of P1 (written after the registration).

For each job of kind train / p1 that is DONE: the confusion matrix of the evaluation (p1.json, own order) against
  the raw predictions of the evaluation;
  the last [CONFUSION] line of the training console (the runs trained here only; the consoles of the stored qa15 runs are not read);
  val_f1, accuracy, mean recall and mean precision of the last logged validation epoch (best_log_0.csv), computed again from the raw
  predictions with the library, batch size and device of the training code (torcheval, 512, cuda: float32 sums on the GPU).
  The float64 string of F1 is shown too: the driver compared that one, which can differ in the last digit next to a rounding tie.
The first version of this check cast the float64 values to float32 instead; that order of rounding differs from the training code and
  marked the mean recall of two stored runs (st-pe1-M-s2026, st-pe1-U-s7) although their predictions are the same.

usage (snn_recall python, a visible GPU, from classification/): python -I -B scripts/check_history_qa37.py --state <state> --manifest <json>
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


n = bad = ties = con = 0
for j in json.load(open(a.manifest))['jobs']:
    root = os.path.join(a.state, 'jobs', j['id'])
    if j['kind'] not in ('train', 'p1') or not os.path.exists(os.path.join(root, 'DONE')):
        continue
    att = os.path.join(root, json.load(open(os.path.join(root, 'DONE')))['attempt'])
    rec = json.load(open(os.path.join(att, 'out', 'p1.json')))
    z = np.load(os.path.join(att, 'out', 'p1_raw.npz'))
    c = np.array(rec['orders']['own']['conf'])
    r = np.zeros((5, 5), int)
    np.add.at(r, (z['label'], z['pred_own']), 1)
    raw = bool((r == c).all())
    if j['kind'] == 'train':
        line = [t for t in open(os.path.join(att, 'train.stdout'), errors='replace') if '[CONFUSION]' in t][-1]
        v = [int(t) for t in re.findall(r'-?\d+', line.split('[CONFUSION]', 1)[1])][-25:]
        same = v == c.reshape(-1).tolist()
        con += 1
        run = open(os.path.join(att, 'run_dir.txt')).read().strip()
    else:
        same, run = None, rec['run']
    last = list(csv.DictReader(open(os.path.join(run, 'log', 'best_log_0.csv'))))[-1]
    d = np.diag(c).astype(float)
    exact = float(np.mean(2 * d / (c.sum(0) + c.sum(1))))
    s = {k: f'{x:.6f}' == last[k] for k, x in logged(z['label'], z['pred_own']).items()}
    ok = raw and same is not False and all(s.values())
    n += 1
    bad += not ok
    ties += f'{exact:.6f}' != last['val_f1']
    print(f"{j['id']:16s} {'ok ' if ok else 'BAD'} raw = record {raw}; console matrix {'25 / 25 equal' if same else 'not read (stored run)' if same is None else 'DIFFERS'}; "
          f"exact F1 {exact:.12f} logged {last['val_f1']} float64 {exact:.6f}; F1, accuracy, recall, precision as logged: {'4 / 4 equal' if all(s.values()) else s}")
print(f'{n} runs checked ({con} with the console matrix), {bad} bad; float64 string of F1 differs from the log in {ties}')
raise SystemExit(bool(bad))
