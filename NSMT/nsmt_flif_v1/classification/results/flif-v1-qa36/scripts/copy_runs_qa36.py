"""MODI 2026-12-28 (qa36 / E38): copy the text records of the 93 registered jobs into <dst>/runs/<job id>/ (checkpoints, TensorBoard
events and stdout stay local; the sha256 of the checkpoint files and of train.stdout / eval.stdout go to artifact_sha256.txt, the source
folders to run_dir.txt). Read-only on the sources. usage: python -I -B copy_runs_qa36.py <scripts folder> <manifest> <sources.json> <dst>"""
import hashlib
import json
import os
import shutil
import sys

SCR, MAN, SRC, DST = sys.argv[1:5]
sys.path.insert(0, SCR)
import recompute_qa36 as RC                                           # noqa: E402

man, src = json.load(open(MAN)), json.load(open(SRC))
R, _, exc = RC.load(man, src)
out = os.path.join(DST, 'runs')
os.makedirs(out, exist_ok=False)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


nf, status = 0, []
for j in man['jobs']:
    jid, t = j['id'], 'mitbih' if j['task'] == 'mitbih' else 'ett'
    dd = os.path.join(out, jid)
    os.makedirs(dd, exist_ok=False)
    base = os.path.join(src[t]['state'], 'jobs', jid)
    marks = [m for m in ('DONE', 'FAILED') if os.path.isfile(os.path.join(base, m))]
    atts = sorted((x for x in os.listdir(base) if x[:1] == 'a' and x[1:].isdigit()), key=lambda x: int(x[1:]))
    att = os.path.join(base, R[jid]['attempt'] if jid in R else atts[-1])
    status.append(f'{jid} {"/".join(marks) or "undecided"} {os.path.basename(att)} of {len(atts)} {"used" if jid in R else "excluded: " + exc.get(jid, "?")}')
    items = [(os.path.join(base, m), m + '.json') for m in marks]
    items += [(os.path.join(att, f), f) for f in ('cmd.json', 'intent.json', 'launch.json', 'check.json', 'eval.json', 'gate_early.json')]
    items += [(os.path.join(att, f), f.replace('.', '_') + '.txt') for f in ('train.rc', 'eval.rc', 'train.rc.tmp', 'eval.rc.tmp')]      # exit codes and unfinished exit codes
    run = open(os.path.join(att, 'run_dir.txt')).read().strip() if os.path.isfile(os.path.join(att, 'run_dir.txt')) else None
    big = [os.path.join(att, f) for f in ('train.stdout', 'eval.stdout')]
    if run:
        items += [(os.path.join(run, 'log', f), f) for f in ('best_log_0.csv', 'final+result.csv', 'full_precision.json', 'best_epoch.txt', 'qa36_run.json', 'qa36_val_hist.json')]
        items += [(os.path.join(run, 'log', 'last', f), 'last_' + f) for f in ('final+result.csv', 'full_precision.json', 'neuron_energy.csv')]
        items += [(os.path.join(run, 'logargs.txt'), 'logargs.txt'), (os.path.join(run, 'log', 'logargs.txt'), 'logargs.txt')]
        for dp, _, fs in os.walk(run):
            big += [os.path.join(dp, f) for f in fs if f.endswith(('.pt', '.pth')) or f.startswith('events.out.')]
    if t == 'mitbih':
        rb = os.path.join(src['mitbih']['reeval'], jid)
        items += [(os.path.join(rb, 'PRECHECK_FAILED'), 'reeval_PRECHECK_FAILED.txt')]
        for k in sorted(os.listdir(rb)) if os.path.isdir(rb) else []:
            if os.path.isdir(os.path.join(rb, k)):
                items += [(os.path.join(rb, k, f), f'reeval_{k}_{f}') for f in ('cmd.json', 'eval.json', 'compare.json', 'dead.json')]
                items += [(os.path.join(rb, k, f), f'reeval_{k}_{f.replace(".", "_")}.txt') for f in ('eval.rc', 'eval.rc.tmp')]
                big.append(os.path.join(rb, k, 'eval.stdout'))
    for s, n in items:
        if os.path.isfile(s):
            tgt = os.path.join(dd, n)
            if os.path.exists(tgt):
                raise SystemExit(f'name collision {tgt}')
            shutil.copy2(s, tgt)
            nf += 1
    with open(os.path.join(dd, 'artifact_sha256.txt'), 'w') as f:
        f.writelines(f'{sha(p)}  {p}\n' for p in sorted(set(big)) if os.path.isfile(p))
    with open(os.path.join(dd, 'run_dir.txt'), 'w') as f:
        f.write(f'attempt {att}\nrun {run}\n' + (f'reeval {R[jid]["eval_dir"]}\n' if jid in R and t == 'mitbih' else ''))
with open(os.path.join(DST, 'runs_status.txt'), 'w') as f:
    f.write('\n'.join(status) + '\n')
print(f'{len(man["jobs"])} job folders, {nf} text files; used {len(R)}, excluded {len(exc)}')
