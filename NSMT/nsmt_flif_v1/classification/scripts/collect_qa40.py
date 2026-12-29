"""MODI 2026-12-29 (qa40 / E42): copy the text records of the 159 jobs into the results folder (from collect_qa38.py; ETT runs also have the last-epoch
evaluation and the validation history). No weights, console or TensorBoard files: their sha256 go to artifact_sha256.txt of the job.

usage (from classification/): python3 -I -B scripts/collect_qa40.py --state <state> --manifest <json> --out <results folder>
  every job of the manifest must be DONE; <out>/runs and <out>/provenance must not exist.
"""
import argparse
import glob
import hashlib
import json
import os
import shutil

ap = argparse.ArgumentParser()
for k in ('state', 'manifest', 'out'):
    ap.add_argument('--' + k, required=True)
a = ap.parse_args()
ATT = ('cmd.json', 'launch.json', 'check.json', 'run_dir.txt', 'res/raw.txt')
RUN = {'logargs.txt': 1, 'log/best_log_0.csv': 1, 'log/final+result.csv': 1, 'log/neuron_energy.csv': 1, 'log/model+info+per+layer.txt': 1,
       'log/confusion_matrix.csv': 't', 'log/full_precision.json': 'e', 'log/best_epoch.txt': 'e', 'log/val_inner.csv': 'e',
       'log/last/final+result.csv': 'e', 'log/last/full_precision.json': 'e'}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


jobs = json.load(open(a.manifest))['jobs']
miss = [j['id'] for j in jobs if not os.path.exists(os.path.join(a.state, 'jobs', j['id'], 'DONE'))]
if miss:
    raise SystemExit(f'not DONE: {miss}')
os.makedirs(os.path.join(a.out, 'runs'))
os.makedirs(os.path.join(a.out, 'provenance'))
n = 0
for j in jobs:
    src = os.path.join(a.state, 'jobs', j['id'])
    att = json.load(open(os.path.join(src, 'DONE')))['attempt']
    s, d = os.path.join(src, att), os.path.join(a.out, 'runs', j['id'])
    os.makedirs(d)
    shutil.copyfile(os.path.join(src, 'DONE'), os.path.join(d, 'DONE.json'))
    for other in sorted(x for x in os.listdir(src) if x[0] == 'a' and x[1:].isdigit() and x != att):     # earlier attempts: why they were not accepted
        for f in ('check.json', 'cmd.json'):
            if os.path.exists(os.path.join(src, other, f)):
                shutil.copyfile(os.path.join(src, other, f), os.path.join(d, f'{other}_{f}'))
    run = open(os.path.join(s, 'run_dir.txt')).read().strip()
    for base, fs in ((s, ATT), (run, [f for f, k in RUN.items() if k in (1, j['kind'])])):
        for f in fs:                                                   # a missing file stops the copy
            shutil.copyfile(os.path.join(base, f), os.path.join(d, ('last_' if '/last/' in f else '') + os.path.basename(f)))
            n += 1
    raw = [os.path.join(s, 'console.txt'), os.path.join(s, 'runner.stdout')]
    raw += sorted(p for p in glob.glob(os.path.join(glob.escape(run), '**', '*'), recursive=True) if p.endswith(('.pt', '.pth')) or 'events.out' in os.path.basename(p))
    with open(os.path.join(d, 'artifact_sha256.txt'), 'w') as f:
        f.write(''.join(f'{sha(p)}  {p}\n' for p in raw))
for f, t in (('events.log', 'driver_events.txt'), ('driver.out', 'driver_console.txt'), ('launch.sh', 'launch.sh')):
    shutil.copyfile(os.path.join(a.state, f), os.path.join(a.out, 'provenance', t))
print(f'{len(jobs)} jobs, {n} text files copied')
