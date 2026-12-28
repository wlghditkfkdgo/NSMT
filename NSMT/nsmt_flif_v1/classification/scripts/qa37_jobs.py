"""MODI 2026-12-28 (qa37 / E39; pre-registered in docs/MODI_PROJECT_LOG.md): the registered job table of qa37.

usage (from NSMT/): python -I -B nsmt_flif_v1/classification/scripts/qa37_jobs.py <out manifest.json>

p0     the stored qa36 runs F, S, M of the cells 8/8, 32/8, 16/8, 24/8 (stride 8, 24 tokens, no position bias), seeds 42 / 7 / 2026:
       eval_qa37.py --mode p0. Order: F 8/8, F 32/8, F 16/8, F 24/8, then M and S in the same cell order.
train  P1: X = F with one fixed Neocortex token order per seed (--neo_shuffle --neo_shuffle_fixed k; k = 0 / 1 / 2 for seeds 42 / 7 / 2026;
       0 = the evaluation order of the stored random-order control S), 8/8, position bias off and on: 6 runs. The command line is the
       stored runner's line of S (run_mitbih4.sh COND=rd_pop_lif_memd_nshuf PATCH=8 STRIDE=8 VAL=1 [PE=1], captured with a fake python and
       edited as qa36_jobs.edit_argv: no --test, --val_only 1) + '--neo_shuffle_fixed k' after '--neo_shuffle' and '_fx<k>' in the tag.
       + 2 reproduction runs of S seed 42 (bias off: the stored qa36 run; bias on: the stored qa15 run): best_log_0.csv byte-identical.
p1     evaluations of the stored 8/8 runs on the validation fold: S under the orders k = 0, 1, 2 (matched to X of each seed), and F / M / U /
       D (own path); bias on also the energy (bias off: qa36 has it for F / S / M / D).
"""
import glob
import hashlib
import json
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qa36_jobs as q36                                                # noqa: E402

CLS = os.path.abspath(os.path.join(HERE, '..'))
R36 = os.path.join(CLS, 'results', 'flif-v1-qa36', 'runs')
QA15 = {0: '/dev/shm/claude_scratch_29521dc8/wt-qa15/NSMT/nsmt_flif_v1/classification/log/flif-v1-mitbih-qa15v/MITBIH/261215',
        1: '/dev/shm/claude_scratch_29521dc8/wt-qa15/NSMT/nsmt_flif_v1/classification/log/flif-v1-mitbih-qa15vb/MITBIH/261215'}
RAW15 = {0: 'flif-v1-mitbih-qa15v', 1: 'flif-v1-mitbih-qa15vb'}
SEEDS = (42, 7, 2026)
FIXED = {42: 0, 7: 1, 2026: 2}
COND = {'F': 'rd_pop_lif_memd', 'S': 'rd_pop_lif_memd_nshuf', 'M': 'rd_pop_lif_memd_nml', 'U': 'rd_pop_lif_memd_nqu', 'D': 'spkall_lif'}


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def run36(jid):
    """the run folder of a stored qa36 job and the recorded sha256 of its weights (checked against the file)."""
    d = os.path.join(R36, jid)
    run = [l[4:].strip() for l in open(os.path.join(d, 'run_dir.txt')) if l.startswith('run ')][0]
    w = os.path.join(run, 'model_state', 'best+model.pt')
    rec = [l.split()[0] for l in open(os.path.join(d, 'artifact_sha256.txt')) if l.rstrip('\n').endswith(w)]
    s = sha256(w)
    if rec != [s]:
        raise SystemExit(f'{jid}: the weights differ from the recorded sha256')
    return run, s


def run15(cond, seed, pe):
    g = glob.glob(os.path.join(glob.escape(QA15[pe]), f'*+{COND[cond]}_lr0.01_v1_wdx_p8_s8+seed{seed}+*', f'seed{seed}_*'))
    if len(g) != 1:
        raise SystemExit(f'qa15 {cond} {seed} pe {pe}: {len(g)} folders')
    if ('_nope_' in os.path.basename(g[0]) + '_') != (pe == 0) and cond != 'D':
        raise SystemExit(f'qa15 {cond} {seed} pe {pe}: folder {g[0]}')
    return g[0], sha256(os.path.join(g[0], 'model_state', 'best+model.pt'))


def val15(cond, seed, pe):
    """val_f1 (last epoch, 6 decimals) of the stored raw row; no other metric field is read."""
    out = []
    for l in open(os.path.join(CLS, 'results', RAW15[pe], 'raw.txt')):
        if l.startswith('RESULT') and f' cond={COND[cond]} ' in l and f' seed={seed} ' in l and ' patch=8 ' in l and f' pe={pe} ' in l:
            out.append(re.search(r' val_f1=([0-9.]+) ', l).group(1))
    if len(out) != 1:
        raise SystemExit(f'qa15 raw row {cond} {seed} pe {pe}: {len(out)}')
    return out[0]


def main():
    dst = sys.argv[1]
    if os.path.exists(dst):
        raise SystemExit(f'{dst} exists')
    jobs = []

    def add(**kw):
        kw['order'] = len(jobs)
        jobs.append(kw)
    for conds in (('F',), ('M', 'S')):
        for c in conds:
            for cell in ('c8s8', 'c32s8', 'c16s8', 'c24s8'):
                for s in SEEDS:
                    run, w = run36(f'mit-{cell}-{c}-s{s}')
                    ref = f'results/flif-v1-qa36/runs/mit-{cell}-{c}-s{s}/eval.json'
                    add(id=f'p0-{cell}-{c}-s{s}', kind='p0', cond=c, cell=cell, seed=s, run=run, weights_sha=w, ref=ref,
                        ref_sha=sha256(os.path.join(CLS, ref)))
    with tempfile.TemporaryDirectory(prefix='qa37jobs.') as tmp:
        line = {}
        for pe in (0, 1):
            for s in SEEDS:
                env = 'COND=rd_pop_lif_memd_nshuf PATCH=8 STRIDE=8 VAL=1' + (' PE=1' if pe else '') + ' SUITE=flif-v1-mitbih-qa37cap'
                line[(pe, s)] = (env, q36.edit_argv(q36.capture(env, q36.RM, [s, 0], tmp), 'mitbih'))
    for s in SEEDS:                                                    # the bias-on line = the bias-off line without '--ssa_pe 0'
        a, b = list(line[(0, s)][1]), line[(1, s)][1]
        i = a.index('--ssa_pe')
        if a[i:i + 2] != ['--ssa_pe', '0'] or a[:i] + a[i + 2:] != b:
            raise SystemExit('bias on / off lines differ in more than --ssa_pe 0')

    def train(kind_id, pe, s, k, stored_csv=None, stored_sha=None):
        env, argv = line[(pe, s)]
        a = list(argv)
        if a.count('--neo_shuffle') != 1 or a.count('--tag') != 1:
            raise SystemExit('unexpected line')
        if k is not None:
            i = a.index('--neo_shuffle')
            a[i + 1:i + 1] = ['--neo_shuffle_fixed', str(k)]
            t = a.index('--tag') + 1
            a[t] = a[t].replace('_nshuf_', f'_nshuf_fx{k}_')
        add(id=kind_id, kind='train', cond='X' if k is not None else 'S', cell='c8s8', pe=pe, seed=s, fixed=-1 if k is None else k, argv=a,
            runner=f'{env} bash {q36.RM} {s} <gpu>', orders='own,id,0,1,2' if k is not None else 'own', stored_csv=stored_csv,
            stored_csv_sha=stored_sha, epochs=30)
    for s in SEEDS:
        for pe in (0, 1):
            train(f'x-pe{pe}-s{s}', pe, s, FIXED[s])
    c36 = os.path.join(R36, 'mit-c8s8-S-s42', 'best_log_0.csv')
    c15 = os.path.join(run15('S', 42, 1)[0], 'log', 'best_log_0.csv')
    train('gate-pe0-S-s42', 0, 42, None, c36, sha256(c36))
    train('gate-pe1-S-s42', 1, 42, None, c15, sha256(c15))
    for pe in (0, 1):
        for c in ('S', 'F', 'M', 'U', 'D'):
            for s in SEEDS:
                run, w = run15(c, s, pe)
                add(id=f'st-pe{pe}-{c}-s{s}', kind='p1', cond=c, cell='c8s8', pe=pe, seed=s, run=run, weights_sha=w, stored_val_f1=val15(c, s, pe),
                    orders='own,0,1,2' if c == 'S' else 'own', energy=int(pe == 1))
    man = dict(exp='qa37', n_jobs=len(jobs), placeholders={'{MITDATA}': q36.MITDATA, '{LOG}': 'the attempt log root'}, fixed=FIXED, jobs=jobs)
    with open(dst + '.tmp', 'w') as f:
        json.dump(man, f, indent=1)
    os.replace(dst + '.tmp', dst)
    for j in jobs:
        print(j['order'], j['id'], j['kind'], ' '.join(j.get('argv', [])) or j['run'][-90:])
    print(len(jobs), 'jobs')


if __name__ == '__main__':
    main()
