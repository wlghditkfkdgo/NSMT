"""MODI 2026-12-28 (qa37 / E39): copy the text records of the qa37 jobs into the results folder (no weights, raw arrays, console or TensorBoard files;
their sha256 go to artifact_sha256.txt).

usage (from classification/): python3 -I -B scripts/collect_qa37.py --state <state> --manifest results/flif-v1-qa37/qa37_manifest.json --out results/flif-v1-qa37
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
    if os.path.exists(os.path.join(src, 'FAILED.rounding')):                 # the driver's first refusal, kept beside the acceptance
        shutil.copyfile(os.path.join(src, 'FAILED.rounding'), os.path.join(d, 'FAILED_rounding.json'))
    for f, t in (('cmd.json', 'cmd.json'), ('launch.json', 'launch.json'), ('check.json', 'check.json'), ('job.rc', 'job_rc.txt'), ('train.rc', 'train_rc.txt'),
                 ('run_dir.txt', 'run_dir.txt'), ('out/p0.json', 'p0.json'), ('out/p1.json', 'p1.json')):
        if os.path.exists(os.path.join(s, f)):
            shutil.copyfile(os.path.join(s, f), os.path.join(d, t))
            n += 1
    raw = sorted(glob.glob(os.path.join(s, 'out', '*.npz')) + glob.glob(os.path.join(s, '*.stdout')))
    if j['kind'] == 'train':
        run = open(os.path.join(s, 'run_dir.txt')).read().strip()
        for f in ('logargs.txt', 'log/best_log_0.csv', 'log/qa36_run.json', 'log/full_precision.json', 'log/final+result.csv'):
            p = os.path.join(run, f)
            if os.path.exists(p):
                shutil.copyfile(p, os.path.join(d, os.path.basename(f)))
                n += 1
        raw += sorted(p for p in glob.glob(os.path.join(run, '**', '*'), recursive=True) if os.path.isfile(p) and p.endswith(('.pt', '.pth')) or 'events.out' in os.path.basename(p))
    open(os.path.join(d, 'artifact_sha256.txt'), 'w').write(''.join(f'{sha(p)}  {p}\n' for p in raw))
for f, t in (('events.log', 'driver_events.txt'), ('driver.out', 'driver_console.txt'), ('launch.sh', 'launch.sh')):
    shutil.copyfile(os.path.join(a.state, f), os.path.join(a.out, 'provenance', t))
print(f'{len(jobs)} jobs, {n} text files copied')
