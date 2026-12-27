"""MODI 2026-12-27 (qa36 / E38; pre-registered in docs/MODI_PROJECT_LOG.md): the registered job table of qa36 (both studies).

Every training command line is taken from the stored runners (run_mitbih4.sh = the QA15 MIT-BIH protocol, run_ett_dual.sh = the QA21
ETT rule (b) protocol) by running them with a fake python that records its argv; then, and only then:
  MIT-BIH: '--test' is removed (it only adds the test-file evaluation after training; train.py), '--val_only 1' is put before '--tag'
  ETT:     '--val_only 1' is put before '--tag' (train_forecast.py then builds no test loader and evaluates the validation split)
  rr runs: the F line of the same cell / dataset and seed + '--rr_mode <m> --rr_r <r> --rr_alpha 0.25' before '--tag'
  paths:   the per-attempt log folder replaces --log_dir (MIT-BIH '<attempt>/MITBIH', ETT '<attempt>/<DS>/p96'), the data folders are
           the main checkout's local copies ({MITDATA}, {ETTDATA}; the runners' defaults point at the same files through local links)

usage (from NSMT/): python -I -B nsmt_flif_v1/classification/scripts/qa36_jobs.py <out manifest.json>
  writes the manifest (refuses an existing file); every captured line is printed with its job id.
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
NSMT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
MAIN_NSMT = '/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT'
MITDATA = MAIN_NSMT + '/nsmt_base/classification/ECG/data'
ETTDATA = MAIN_NSMT + '/forecasting/dataset/ETT-small'
RM = 'nsmt_flif_v1/classification/scripts/run_mitbih4.sh'
RD = 'nsmt_flif_v1/forecasting/scripts/run_ett_dual.sh'
SEEDS = (42, 7, 2026)
ALPHA = '0.25'
# MIT-BIH cells: name, patch, stride, LPAD (P - S, the QA15 convention for stride < patch; none for 8 / 8), expected tokens
CELLS = (('c16s8', 16, 8, 8, 24), ('c24s12', 24, 12, 12, 16), ('c24s8', 24, 8, 16, 24), ('c8s8', 8, 8, None, 24), ('c32s8', 32, 8, 24, 24))
MIT_COND = {'F': 'rd_pop_lif_memd', 'S': 'rd_pop_lif_memd_nshuf', 'M': 'rd_pop_lif_memd_nml', 'D': 'spkall_lif'}
RR = {'fb': ['--rr_mode', 'fb', '--rr_r', '1', '--rr_alpha', ALPHA],
      'nou': ['--rr_mode', 'nou', '--rr_r', '1', '--rr_alpha', ALPHA],
      'inj': ['--rr_mode', 'inj', '--rr_r', '0', '--rr_alpha', ALPHA]}
ETT_DS = ('ETTh1', 'ETTm1')
ETT_ENV = 'COND=rd_pop_lif_memd HWD=10 DROP=0.1 PATIENCE=3 VPE=1'          # the QA21 rule (b) line (qa21_driver.sh)
# QA15 val-stage runs (suite flif-v1-mitbih-qa15v, VAL=1, PE=0) and QA21 rule (b) runs (suite flif-v1-ett-qa21orig) with the same
# training command line apart from --test / --val_only / --log_dir: reproduction checks (the validation history must be identical)
QA15_SAME = {('c16s8', 'F')} | {(c, k) for c in ('c8s8', 'c32s8') for k in ('F', 'S', 'M', 'D')}
GATES = ('mit-c16s8-F-s42', 'ett-ETTh1-F-s42')
ANALYSES = {('mitbih', 'F'): 'base,energy,dep', ('mitbih', 'S'): 'base,energy,dep', ('mitbih', 'M'): 'base,energy,dep',
            ('mitbih', 'D'): 'base,energy', ('mitbih', 'fb'): 'base,energy,rsweep,events', ('mitbih', 'nou'): 'base,energy,rsweep,events',
            ('mitbih', 'inj'): 'base,energy', ('ett', 'F'): 'base,energy,zeroshot', ('ett', 'fb'): 'base,energy,rsweep,events',
            ('ett', 'nou'): 'base,energy,rsweep,events', ('ett', 'inj'): 'base,energy'}
ZEROSHOT_MIT = {'c16s8'}                                                     # F 16/8 also gets the zero-shot feedback sweep


def capture(env_line, runner, args, tmp):
    """Run the stored runner with a fake python; returns the argv of its training call (relative to the runner's cd)."""
    fake = os.path.join(tmp, 'fakepy')
    rec = os.path.join(tmp, 'argv.jsonl')
    if os.path.exists(rec):
        os.remove(rec)
    with open(fake, 'w') as f:
        f.write('#!/usr/bin/env python3\nimport json, os, sys\n'
                f'open({rec!r}, "a").write(json.dumps(sys.argv[1:]) + "\\n")\nsys.exit(1)\n')
    os.chmod(fake, 0o755)
    env = {'PATH': '/usr/bin:/bin', 'HOME': os.environ.get('HOME', '/tmp'), 'PY': fake, 'RES': os.path.join(tmp, 'res'),
           'LOG': os.path.join(tmp, 'log'), 'DATA': MITDATA}
    for kv in env_line.split():
        k, v = kv.split('=', 1)
        env[k] = v
    p = subprocess.run(['bash', os.path.join(NSMT, runner)] + [str(a) for a in args], cwd=NSMT, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = [json.loads(l) for l in open(rec)] if os.path.exists(rec) else []
    calls = [l for l in lines if l and l[0] in ('./train.py', './train_forecast.py')]
    if len(calls) != 1 or p.returncode == 0:
        raise SystemExit(f'capture failed: {env_line} {runner} {args}: rc {p.returncode}, {len(calls)} training calls\n{p.stdout[-2000:]}')
    return calls[0]


def edit_argv(argv, task, rr=None):
    a = list(argv)
    if task == 'mitbih':
        if a.count('--test') != 1:
            raise SystemExit(f'MIT-BIH line without exactly one --test: {a}')
        a.remove('--test')
    if a.count('--log_dir') != 1 or a.count('--tag') != 1 or '--val_only' in a or '--rr_mode' in a:
        raise SystemExit(f'unexpected line: {a}')
    i = a.index('--log_dir')
    old_log = a[i + 1]
    a[i + 1] = '{LOG}/MITBIH' if task == 'mitbih' else '{LOG}/' + old_log.split('/')[-2] + '/' + old_log.split('/')[-1]
    if '--root_path' in a:
        j = a.index('--root_path')
        a[j + 1] = '{MITDATA}' if task == 'mitbih' else '{ETTDATA}'
    t = a.index('--tag')
    a[t:t] = ['--val_only', '1'] + (RR[rr] if rr else [])
    return a


def jobs(tmp):
    out = []
    order = 0

    def add(**kw):
        nonlocal order
        kw['order'] = order
        order += 1
        out.append(kw)
    mit_argv = {}
    for cell, P, S, L, ntok in CELLS:
        for k, cond in MIT_COND.items():
            for s in SEEDS:
                env = f'COND={cond} PATCH={P} STRIDE={S}' + (f' LPAD={L}' if L else '') + ' VAL=1 SUITE=flif-v1-mitbih-qa36cap'
                mit_argv[(cell, k, s)] = (env, capture(env, RM, [s, 0], tmp))
    ett_argv = {}
    for ds in ETT_DS:
        for s in SEEDS:
            env = ETT_ENV + ' SUITE=flif-v1-ett-qa36cap'
            ett_argv[(ds, s)] = (env, capture(env, RD, [ds, 96, s, 0], tmp))

    def mit(cell, k, s, rr=None):
        P, S, L, ntok = [c[1:] for c in CELLS if c[0] == cell][0]
        env, argv = mit_argv[(cell, 'F' if rr else k, s)]
        kk = rr or k
        jid = f'mit-{cell}-{kk}-s{s}'
        an = ANALYSES[('mitbih', kk)] + (',zeroshot' if kk == 'F' and cell in ZEROSHOT_MIT else '')
        add(id=jid, task='mitbih', cond=kk, cell=cell, patch=P, stride=S, lpad=L, n_tokens=ntok, seed=s, dataset='MITBIH',
            study=('1' if rr or (cell == 'c16s8' and k == 'F') else '') + ('2' if not rr else ''),
            runner=f'{env} bash {RM} {s} <gpu>', cwd='nsmt_flif_v1/classification', argv=edit_argv(argv, 'mitbih', rr),
            analyses=an, epochs=30, gate=jid in GATES, qa15_same=(not rr) and (cell, k) in QA15_SAME,
            weights='model_state/best+model.pt = the weights after the last (30th) epoch',
            split='fold 0 of StratifiedKFold(5, shuffle, random_state 42) of 5class_mitbih_train_7_187.csv (row-wise; the test file is never read)',
            select='none (fixed 30 epochs, cosine; the last-epoch validation macro-F1 is the metric)')

    def ett(ds, k, s):
        env, argv = ett_argv[(ds, s)]
        jid = f'ett-{ds}-{k}-s{s}'
        add(id=jid, task='ett', cond=k, cell='p8s4', patch=8, stride=4, lpad=None, n_tokens=24, seed=s, dataset=ds, study='1',
            runner=f'{env} bash {RD} {ds} 96 {s} <gpu>', cwd='nsmt_flif_v1/classification',
            argv=edit_argv(argv, 'ett', None if k == 'F' else k), analyses=ANALYSES[('ett', k)], epochs=50, gate=jid in GATES,
            qa21_same=k == 'F', weights='model_state/best+model.pt = the weights of the stopped epoch (rule (b))',
            split='ETT time split (12 / 4 / 4 months; ETTm1 x 4), standardised with training statistics; validation windows only',
            select='early stopping on the validation L1 (patience 3, ReduceLROnPlateau); metric = validation MSE of the stopped-epoch weights')
    # 1. the two reproduction gates (also the F runs of their cells)
    mit('c16s8', 'F', 42)
    ett('ETTh1', 'F', 42)
    # 2. study 1, MIT-BIH 16/8 (longest first: fb / nou carry two searches)
    for s in SEEDS:
        for rr in ('fb', 'nou'):
            mit('c16s8', None, s, rr=rr)
    for s in SEEDS:
        mit('c16s8', None, s, rr='inj')
        if s != 42:
            mit('c16s8', 'F', s)
    # 3. study 1, ETT (short runs)
    for ds in ('ETTm1', 'ETTh1'):
        for s in SEEDS:
            for k in ('F', 'fb', 'nou', 'inj'):
                if (ds, k, s) != ('ETTh1', 'F', 42):
                    ett(ds, k, s)
    # 4. study 2, 16/8 controls and 24/12, then 24/8, then 8/8 and 32/8 (token-by-token models first in each cell)
    for cell in ('c16s8', 'c24s12', 'c24s8', 'c8s8', 'c32s8'):
        for s in SEEDS:
            for k in ('F', 'S', 'M', 'D'):
                if cell == 'c16s8' and k == 'F':
                    continue
                mit(cell, k, s)
    ids = [j['id'] for j in out]
    if len(ids) != len(set(ids)):
        raise SystemExit('duplicate job ids')
    return out


def main():
    dst = sys.argv[1]
    if os.path.exists(dst):
        raise SystemExit(f'{dst} exists')
    with tempfile.TemporaryDirectory(prefix='qa36jobs.') as tmp:
        js = jobs(tmp)
    n = {}
    for j in js:
        n[(j['task'], j['cond'])] = n.get((j['task'], j['cond']), 0) + 1
    man = dict(exp='qa36', n_jobs=len(js), counts={f'{a}/{b}': v for (a, b), v in sorted(n.items())},
               placeholders={'{LOG}': 'the attempt folder', '{MITDATA}': MITDATA, '{ETTDATA}': ETTDATA}, gates=list(GATES), jobs=js)
    with open(dst + '.tmp', 'w') as f:
        json.dump(man, f, indent=1)
    os.replace(dst + '.tmp', dst)
    for j in js:
        print(j['order'], j['id'], ' '.join(j['argv']))
    print(f"{len(js)} jobs: {man['counts']}")


if __name__ == '__main__':
    main()
