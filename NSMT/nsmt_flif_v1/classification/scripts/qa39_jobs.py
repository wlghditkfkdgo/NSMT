"""MODI 2026-12-29 (qa39 / E41; pre-registered in docs/MODI_PROJECT_LOG.md): the registered job table of qa39 (24 runs + 1 gate).

usage (from NSMT/): python3 -I -B nsmt_flif_v1/classification/scripts/qa39_jobs.py <out manifest.json>

One hippocampus step (--hippo_T 1), patch 8 / stride 8 (24 patches), validation fold 0 of the training file only (--val_only 1; the test file is
never opened), 30 epochs, seeds 42 / 7 / 2026. Neocortex state carried (F) or reset at every patch (M) x position information: none (0), a learned
vector per patch added to the query (v), the relative position bias of the attention scores (b); and Spikformer(DE) without / with the bias.
The command line = the stored runner's line (captured with a fake python) edited by qa36_jobs.edit_argv, as in qa36 - qa38; then eval_qa37.py --mode p1.
gate (counted separately) = NSMT at --hippo_T 4, seed 42, with this code: the stored qa36 run (best_log_0.csv byte by byte, final weights bit by bit).
"""
import glob
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qa36_jobs as q36                                                # noqa: E402
import qa38_jobs as q38                                                # noqa: E402  (sha256, BASE, OPT)

CLS = os.path.abspath(os.path.join(HERE, '..'))
SEEDS = (42, 7, 2026)
# short name -> stored runner condition, position bias, trainable parameters, memory need (MiB: measured peak of a 2-epoch run 3,494 / 2,422 / 1,940 + a margin)
CONDS = {'Fv': ('rd_pop_lif_memd_qpos', 0, 1064832, 4200), 'F0': ('rd_pop_lif_memd', 0, 1055616, 4200), 'Fb': ('rd_pop_lif_memd', 1, 1055992, 4200),
         'Mv': ('rd_pop_lif_memd_npos', 0, 1064832, 3000), 'M0': ('rd_pop_lif_memd_nml', 0, 1055616, 3000), 'Mb': ('rd_pop_lif_memd_nml', 1, 1055992, 3000),
         'D0': ('spkall_lif', 0, 895104, 2500), 'Db': ('spkall_lif', 1, 895480, 2500)}
OPT = dict(q38.OPT)
OPT['rd_pop_lif_memd_qpos'] = dict(OPT['rd_pop_lif_memd'], neo_qpos='1')
OPT['spkall_lif'] = dict(alpha='0.1', hippo_ssa='True', hippo_xattn='False', hippo_xattn_mode='replace', neo_grad='0.5', neo_res='none', neo_neuron='sj_lif', neo_readout='spike',
                         neo_memoryless='False', neo_qpos='0')
COMMON = dict(val_only='1', mitbih_val='True', test='False', test_last='0', patch_size='8', token_step='8', token_pad='1', neo_shuffle='False')


def main():
    dst = sys.argv[1]
    if os.path.exists(dst):
        raise SystemExit(f'{dst} exists')
    jobs = []
    with tempfile.TemporaryDirectory(prefix='qa39jobs.') as tmp:
        def line(cond, pe, s, ht):
            env = f'COND={cond} PATCH=8 STRIDE=8 VAL=1' + (' PE=1' if pe else '') + (f' HT={ht}' if ht != 4 else '')
            return env, q36.edit_argv(q36.capture(f'{env} SUITE=flif-v1-mitbih-qa39cap', q36.RM, [s, 0], tmp), 'mitbih')

        def add(jid, name, s, ht, gate=None):
            cond, pe, par, mem = CONDS[name]
            env, argv = line(cond, pe, s, ht)
            jobs.append(dict(id=jid, part='mit', kind='p', name=name, cond=cond, pe=pe, hippo_T=ht, seed=s, mem=7500 if ht == 4 else mem, epochs=30, params=par,
                             runner=f'{env} bash {q36.RM} {s} <gpu>', argv=argv, gate=gate, order=len(jobs),
                             opts={**q38.BASE, **OPT[cond], **COMMON, 'ssa_pe': str(pe), 'hippo_T': str(ht), 'seed': str(s)}))
        src = os.path.join('results', 'flif-v1-qa36', 'runs', 'mit-c8s8-F-s42')
        run = [l[4:].strip() for l in open(os.path.join(CLS, src, 'run_dir.txt')) if l.startswith('run ')][0]
        csv = os.path.join(src, 'best_log_0.csv')
        if q38.sha256(os.path.join(CLS, csv)) != q38.sha256(os.path.join(run, 'log', 'best_log_0.csv')):
            raise SystemExit('the committed history of the gate is not the one of the run')
        add('gate-F4-s42', 'F0', 42, 4, dict(run=run, csv=csv, csv_sha=q38.sha256(os.path.join(CLS, csv)), weights_sha=q38.sha256(os.path.join(run, 'model_state', 'best+model.pt'))))
        for n in CONDS:                                                # the runs that carry the state are the longest
            for s in SEEDS:
                add(f'{n}-s{s}', n, s, 1)
        # every --hippo_T 1 line = the --hippo_T 4 line with that option (and the tag) changed
        for j in jobs[1:]:
            a = line(j['cond'], j['pe'], j['seed'], 4)[1]
            i, t = a.index('--hippo_T') + 1, a.index('--tag') + 1
            if a.count('--hippo_T') != 1 or a[i] != '4':
                raise SystemExit(f"{j['id']}: --hippo_T")
            a[i], a[t] = '1', a[t] + '_ht1'
            if a != j['argv']:
                raise SystemExit(f"{j['id']}: unexpected line\n{a}\n{j['argv']}")
    A = {j['id']: j['argv'] for j in jobs}

    def tagless(a):
        a = list(a)
        i = a.index('--tag')
        return a[:i] + a[i + 2:]

    def plus(a, b, *x):                                                # a == b with the options x inserted once
        a, b = tagless(a), tagless(b)
        i = a.index(x[0])
        return a[i:i + len(x)] == list(x) and a[:i] + a[i + len(x):] == b
    for s in SEEDS:
        if not (plus(A[f'Fv-s{s}'], A[f'F0-s{s}'], '--neo_qpos', '1') and plus(A[f'Mv-s{s}'], A[f'M0-s{s}'], '--neo_qpos', '1') and plus(A[f'M0-s{s}'], A[f'F0-s{s}'], '--neo_memoryless')
                and all(plus(A[f'{c}0-s{s}'], A[f'{c}b-s{s}'], '--ssa_pe', '0') for c in 'FMD')):
            raise SystemExit(f'seed {s}: the lines differ in more than the named options')
    man = dict(exp='qa39-mit', n_jobs=len(jobs), n_runs=sum(1 for j in jobs if not j['gate']), n_gates=sum(1 for j in jobs if j['gate']),
               placeholders={'{MITDATA}': q36.MITDATA, '{LOG}': 'the attempt log root'}, jobs=jobs,
               data_sha={os.path.basename(f): q38.sha256(f) for f in sorted(glob.glob(os.path.join(q36.MITDATA, '5class_mitbih_train_7_187.csv')))})
    if man['n_runs'] != 24 or man['n_gates'] != 1 or len({j['id'] for j in jobs}) != 25:
        raise SystemExit(f"{man['n_runs']} runs, {man['n_gates']} gates")
    with open(dst + '.tmp', 'w') as f:
        json.dump(man, f, indent=1)
    os.replace(dst + '.tmp', dst)
    for j in jobs:
        print(j['order'], j['id'], j['runner'], '| gate' if j['gate'] else '')
    print(man['n_runs'], 'runs +', man['n_gates'], 'gate; sha256', q38.sha256(dst))


if __name__ == '__main__':
    main()
