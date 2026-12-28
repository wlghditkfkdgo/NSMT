"""MODI 2026-12-28 (qa38 / E40): copy the text records of the qa38 jobs (both parts) into a results folder. No weights, raw arrays, console or
TensorBoard files: their sha256 go to artifact_sha256.txt of the job.

usage (from classification/): python3 -I -B scripts/collect_qa38.py --state <state> --manifest <json> --out <results folder>
  every job of the manifest must be DONE; <out>/runs and <out>/provenance must not exist.
"""
import argparse
import glob
import hashlib
import json
import os
import shutil

ap = argparse.ArgumentParser()
ap.add_argument('--state', required=True)
ap.add_argument('--manifest', required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args()
ATT = ('cmd.json', 'launch.json', 'check.json', 'run_dir.txt', 'weights_cmp.json', 'res/raw.txt', 'out/p1.json', 'out/eval.json', 'out/threshold.json')
RUN = ('logargs.txt', 'log/best_log_0.csv', 'log/final+result.csv', 'log/confusion_matrix.csv', 'log/neuron_energy.csv', 'log/qa36_run.json', 'log/full_precision.json',
       'log/val_history.json', 'log/selection.json', 'log/threshold.json', 'log/eval.json')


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
    for f in ATT:
        if os.path.exists(os.path.join(s, f)):
            shutil.copyfile(os.path.join(s, f), os.path.join(d, ('out_' if f.startswith('out/e') or f.startswith('out/t') else '') + os.path.basename(f)))
            n += 1
    raw = sorted(p for p in glob.glob(os.path.join(s, '**', '*'), recursive=True) if p.endswith(('.npz', '.stdout')) or os.path.basename(p) == 'console.txt')
    if os.path.exists(os.path.join(s, 'run_dir.txt')):
        run = open(os.path.join(s, 'run_dir.txt')).read().strip()
        for f in RUN:
            if os.path.exists(os.path.join(run, f)):
                shutil.copyfile(os.path.join(run, f), os.path.join(d, os.path.basename(f)))
                n += 1
        raw += sorted(p for p in glob.glob(os.path.join(glob.escape(run), '**', '*'), recursive=True)
                      if os.path.isfile(p) and (p.endswith(('.pt', '.pth', '.npz')) or 'events.out' in os.path.basename(p)))
    open(os.path.join(d, 'artifact_sha256.txt'), 'w').write(''.join(f'{sha(p)}  {p}\n' for p in raw))
for f, t in (('events.log', 'driver_events.txt'), ('driver.out', 'driver_console.txt'), ('launch.sh', 'launch.sh')):
    shutil.copyfile(os.path.join(a.state, f), os.path.join(a.out, 'provenance', t))
print(f'{len(jobs)} jobs, {n} text files copied')
