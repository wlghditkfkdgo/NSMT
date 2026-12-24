# Copy the text artifacts of every qa33 run (40 SHD + 2 SHD gate + 30 MIT-BIH + 2 MIT-BIH gate) into
# <dst>/results/flif-v1-qa33/runs/<suite>__<tag>_seed<s>/ (checkpoints, npz and TensorBoard events stay local;
# their sha256 go to artifact_sha256.txt; the source folder to run_dir.txt). Usage: copy_runs_qa33.py <src cls> <dst cls>
import hashlib
import os
import shutil
import sys

SRC, DST = sys.argv[1], sys.argv[2]
RAWS = ['results/flif-v1-shd-qa33/raw.txt', 'results/flif-v1-shd-qa33-gate/raw.txt',
        'results/flif-v1-mitbih-qa33t/raw.txt', 'results/flif-v1-mitbih-qa33-repro/raw.txt']
BIN = ('.pt', '.pth', '.npz')
SKIPD = {'train_0', 'val_0'}
out = os.path.join(DST, 'results/flif-v1-qa33/runs')
os.makedirs(out, exist_ok=False)
n = nf = 0
for r in RAWS:
    for ln in open(os.path.join(SRC, r)):
        d = dict(t.split('=', 1) for t in ln.split() if '=' in t)
        rd = d['dir']
        suite = rd.split('/log/')[1].split('/')[0]
        seg = [p for p in rd.split('/') if '+seed' in p][0]
        tag = seg.split('+')[1]
        name = f'{suite}__{tag}_seed{d["seed"]}'
        dd = os.path.join(out, name)
        os.makedirs(dd, exist_ok=False)
        bins = []
        for root, dirs, files in os.walk(rd):
            dirs[:] = sorted(x for x in dirs if x not in SKIPD)
            for f in sorted(files):
                p = os.path.join(root, f)
                rel = os.path.relpath(p, rd)
                if f.endswith(BIN):
                    bins.append((hashlib.sha256(open(p, 'rb').read()).hexdigest(), rel))
                    continue
                tgt = os.path.join(dd, os.path.basename(rel))
                if os.path.exists(tgt):
                    raise SystemExit(f'name collision {tgt}')
                shutil.copy2(p, tgt)
                nf += 1
        with open(os.path.join(dd, 'artifact_sha256.txt'), 'w') as f:
            for h, rel in bins:
                f.write(f'{h}  {rel}\n')
        with open(os.path.join(dd, 'run_dir.txt'), 'w') as f:
            f.write(rd + '\n')
        n += 1
print(f'{n} run folders, {nf} text files copied')
