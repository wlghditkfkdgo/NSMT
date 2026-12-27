"""MODI 2026-12-28 (qa36 / E38): copy the validation histories of the 33 stored runs that qa36 repeats (27 QA15 MIT-BIH, 6 QA21 ETT) and of the 6
QA21 Spikformer(DE) runs used as the ETT baseline into <dst>. Refuses any file whose header has a test column.
usage: python -I -B copy_stored_hist.py <scripts> <manifest> <dst>"""
import hashlib, json, os, sys
SCR, MAN, DST = sys.argv[1:4]
sys.path.insert(0, SCR)
import recompute_qa36 as RC                                           # noqa: E402
man = json.load(open(MAN)); os.makedirs(DST, exist_ok=False); out = []
jobs = [(j['id'], j['task'], RC.stored_run(j)) for j in man['jobs'] if j.get('qa15_same') or j.get('qa21_same')]
Q21 = RC.STORED['ett']
for ds in ('ETTh1', 'ETTm1'):
    for s in (42, 7, 2026):
        jobs.append((f'QA21-D-{ds}-s{s}', 'ett', [dp for dp, _, _ in os.walk(os.path.join(Q21, ds, 'p96')) if os.path.basename(dp).startswith(f'seed{s}_')
                                                  and f'+spkall_lif_hwd10_pat3+seed{s}+' in os.path.basename(os.path.dirname(dp))]))
for jid, t, hits in jobs:
    if len(hits) != 1:
        raise SystemExit(f'{jid}: {len(hits)} runs')
    for nm in ('best_log_0.csv',) + (('best_epoch.txt',) if t != 'mitbih' else ()):
        b = open(os.path.join(hits[0], 'log', nm), 'rb').read()
        if nm.endswith('.csv') and b'test' in b.split(b'\n')[0]:
            raise SystemExit(f'{jid}: test column')
        d = os.path.join(DST, jid); os.makedirs(d, exist_ok=True)
        open(os.path.join(d, nm), 'wb').write(b)
        out.append(f'{hashlib.sha256(b).hexdigest()}  {jid}/{nm}  <- {os.path.join(hits[0], "log", nm)}')
open(os.path.join(DST, 'SOURCES.txt'), 'w').write('\n'.join(out) + '\n')
print(len(jobs), 'runs', len(out), 'files')
