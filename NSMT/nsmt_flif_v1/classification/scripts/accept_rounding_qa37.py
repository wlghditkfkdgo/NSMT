"""MODI 2026-12-28 (qa37 / E39): accept a finished attempt that the driver refused only because of a rounding tie (written after the registration).

qa37_driver.check compares two six-digit strings: the F1 from the confusion matrix (float64) and the val_f1 of the training log. The training
log prints a float32 value, so a value next to a rounding tie can differ in the last digit although the predictions are the same.
This tool accepts the attempt (no new training) only if
  the refusal is that comparison and both return codes are 0;
  the exact F1, cast to float32 as in the training log, prints the logged string, and the two differ by less than 6e-7;
  accuracy, mean recall and mean precision, computed again from the raw predictions, print the logged strings;
  every other check of the driver passes (its own function, run with the logged F1 in place of the evaluated one).
The refusal stays as FAILED.rounding; DONE says who accepted it and why; the judge reads the confusion matrix, which does not change.

usage (snn_recall python, from classification/): python -I -B scripts/accept_rounding_qa37.py --state <state> --manifest <json> --job <id>
"""
import argparse
import csv
import json
import os
import re
import shutil
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qa37_driver as drv                                              # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--state', required=True)
ap.add_argument('--manifest', required=True)
ap.add_argument('--job', required=True)
a = ap.parse_args()
j = next(q for q in json.load(open(a.manifest))['jobs'] if q['id'] == a.job)
root = os.path.join(a.state, 'jobs', a.job)
if os.path.exists(os.path.join(root, 'DONE')) or not os.path.exists(os.path.join(root, 'FAILED')):
    raise SystemExit('the job is not in the refused state')
f = json.load(open(os.path.join(root, 'FAILED')))
if not re.fullmatch(r'(evaluated F1 \S+ != last logged \S+|own-order val F1 \S+ != stored \S+)', f['why']):
    raise SystemExit(f'refused for another reason: {f["why"]}')
att = os.path.join(root, f['attempt'])
rc = [open(os.path.join(att, n)).read().strip() for n in ('job.rc', 'train.rc') if os.path.exists(os.path.join(att, n))]
rec = json.load(open(os.path.join(att, 'out', 'p1.json')))
z = np.load(os.path.join(att, 'out', 'p1_raw.npz'))
y, p = z['label'], z['pred_own']
c = np.zeros((5, 5))
np.add.at(c, (y, p), 1)
exact = float(np.mean(2 * np.diag(c) / (c.sum(0) + c.sum(1))))
run = open(os.path.join(att, 'run_dir.txt')).read().strip() if j['kind'] == 'train' else rec['run']
last = list(csv.DictReader(open(os.path.join(run, 'log', 'best_log_0.csv'))))[-1]
own = dict(val_f1=exact, val_tot_acc=float((p == y).mean()), val_acc=float(np.mean(np.diag(c) / c.sum(1))), val_pre=float(np.mean(np.diag(c) / c.sum(0))))
same = {k: f'{float(np.float32(v)):.6f}' == last[k] for k, v in own.items()}
with tempfile.TemporaryDirectory() as t:
    os.makedirs(os.path.join(t, 'out'))
    q = json.load(open(os.path.join(att, 'out', 'p1.json')))
    if abs(q['orders']['own']['f1'] - exact) > 1e-12:
        raise SystemExit('the record and the raw predictions differ')
    q['orders']['own']['f1'] = float(last['val_f1'])
    json.dump(q, open(os.path.join(t, 'out', 'p1.json'), 'w'))
    if j['kind'] == 'train':
        shutil.copyfile(os.path.join(att, 'run_dir.txt'), os.path.join(t, 'run_dir.txt'))
    rest = drv.check(j, t, None)
ok = all(r == '0' for r in rc) and all(same.values()) and abs(exact - float(last['val_f1'])) < 6e-7 and rest == ''
print(a.job, f['attempt'], 'exact F1 %.12f' % exact, 'logged', last['val_f1'], 'same strings in float32', same, 'other checks:', rest or 'passed', '->', 'accepted' if ok else 'refused')
if not ok:
    raise SystemExit(1)
now = time.strftime('%Y-%m-%dT%H:%M:%S%z')
why = f"rounding tie: exact F1 {exact:.12f} prints {last['val_f1']} in float32 as in the training log; accuracy, recall, precision equal to six digits; all other checks passed"
os.rename(os.path.join(root, 'FAILED'), os.path.join(root, 'FAILED.rounding'))
drv.put(os.path.join(root, 'DONE'), json.dumps(dict(attempt=f['attempt'], time=now, accepted_by='accept_rounding_qa37.py', why=why)))
with open(os.path.join(a.state, 'events.log'), 'a') as g:
    g.write(f"{now} ACCEPTED {a.job} {f['attempt']} by accept_rounding_qa37.py: {why}\n")
