"""MODI 2026-12-28 (qa38 / E40; pre-registered in docs/MODI_PROJECT_LOG.md): the registered MIT-BIH job table of qa38 (14 runs + 6 gates).

usage (from NSMT/): python3 -I -B nsmt_flif_v1/classification/scripts/qa38_jobs.py <out manifest.json>

kind 'p'  patch 8 / stride 8 (24 patches), position bias off, validation fold 0 of the training file only (--val_only 1; the test file is never
          opened): P = state reset at every patch + a learned absolute position table (rd_pop_lif_memd_npos), seeds 42 / 7 / 2026: 3 runs.
          The command line = the stored runner's line (captured with a fake python) edited by qa36_jobs.edit_argv, as in qa36 / qa37;
          then eval_qa37.py --mode p1 (own order, energy).
kind 't'  patch 32 / stride 16 (11 patches), position bias off, the full training file, weights of the last (30th) epoch, run by the stored
          runner (run_mitbih4.sh) with TLAST=1 (the test file is opened once, after the weights are saved): 11 runs
          KVs rd_pop_lif_spk_kv x 5 seeds; rd_pop_lif_memr / rd_pop_lif_spkd / rd_lif_memd x seeds 123 / 1024.
gates     (counted separately) seed 42 of the stored runs with this code: 11 patches F, Qs, memr, spkd, one LIF (every stored RESULT field but
          time_s / sha / dir, the training columns of best_log_0.csv and the final weights bit by bit), 8/8 M (best_log_0.csv byte by byte
          and the final weights bit by bit).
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
SEEDS3, SEEDS5 = (42, 7, 2026), (42, 7, 2026, 123, 1024)
SUITE = 'flif-v1-mitbih-qa38'
MEM = {'p': 7500, 't': 5000}                                           # MiB per job on the GPU (measured peaks, with a margin)
PARAMS = {'rd_pop_lif_memd': 1083264, 'rd_pop_lif_memr': 1083264, 'rd_pop_lif_spkd': 1083264, 'rd_lif_memd': 1078656, 'rd_pop_lif_spk': 1230720,
          'rd_pop_lif_spk_kv': 1230720}
# options that must appear in the run's logargs.txt (name -> value as printed there)
BASE = dict(epoch='30', batch_size='512', lr='0.01', scheduler='cosine', wd_exclude_1d='1', num_layers='1', time_num_layers='2', embed_dim='384',
            ssa_pe='0', alpha='0.0', hippo_T='4', neo_where='both', neo_grad='1.0', neo_res='ms', neuron_all='lif', hippo_xattn='True')
OPT = {'rd_pop_lif_memd': dict(neo_neuron='pop_lif', neo_readout='memd', hippo_xattn_mode='query', neo_memoryless='False', neo_qpos='0'),
       'rd_pop_lif_memr': dict(neo_neuron='pop_lif', neo_readout='memr', hippo_xattn_mode='query', neo_memoryless='False', neo_qpos='0'),
       'rd_pop_lif_spkd': dict(neo_neuron='pop_lif', neo_readout='spkd', hippo_xattn_mode='query', neo_memoryless='False', neo_qpos='0'),
       'rd_lif_memd': dict(neo_neuron='lif', neo_readout='memd', hippo_xattn_mode='query', neo_memoryless='False', neo_qpos='0'),
       'rd_pop_lif_spk': dict(neo_neuron='pop_lif', neo_readout='spike', hippo_xattn_mode='query', neo_memoryless='False', neo_qpos='0'),
       'rd_pop_lif_spk_kv': dict(neo_neuron='pop_lif', neo_readout='spike', hippo_xattn_mode='replace', neo_memoryless='False', neo_qpos='0'),
       'rd_pop_lif_memd_npos': dict(neo_neuron='pop_lif', neo_readout='memd', hippo_xattn_mode='query', neo_memoryless='True', neo_qpos='1'),
       'rd_pop_lif_memd_nml': dict(neo_neuron='pop_lif', neo_readout='memd', hippo_xattn_mode='query', neo_memoryless='True', neo_qpos='0')}
STORED = {'rd_pop_lif_memd': 'flif-v1-mitbih-rd', 'rd_lif_memd': 'flif-v1-mitbih-rd', 'rd_pop_lif_memr': 'flif-v1-mitbih-rdo',
          'rd_pop_lif_spkd': 'flif-v1-mitbih-rdo', 'rd_pop_lif_spk': 'flif-v1-mitbih-qa29t'}


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def stored_row(cond, seed):
    """the stored 11-patch RESULT row (no bias, 30 epochs, no extra option) as a dict; exactly one per suite."""
    out = []
    for l in open(os.path.join(CLS, 'results', STORED[cond], 'raw.txt')):
        if l.startswith('RESULT') and f' cond={cond} ' in l and f' seed={seed} ' in l:
            d = dict(kv.split('=', 1) for kv in l.split()[1:])
            if d['pe'] == '0' and d['val'] == '0' and d['epochs'] == '30' and d['wdx'] == '1' and not {'patch', 'stride', 'ht', 'pt', 'hwd', 'hdrop', 'asm', 'bs', 'wu'} & set(d):
                out.append(d)
    if len(out) != 1:
        raise SystemExit(f'stored row {cond} {seed}: {len(out)}')
    return out[0]


def main():
    dst = sys.argv[1]
    if os.path.exists(dst):
        raise SystemExit(f'{dst} exists')
    jobs = []

    def add(**kw):
        kw['order'] = len(jobs)
        jobs.append(kw)
    with tempfile.TemporaryDirectory(prefix='qa38jobs.') as tmp:
        def p(cond, s, jid, gate=None):
            env = f'COND={cond} PATCH=8 STRIDE=8 VAL=1'
            argv = q36.edit_argv(q36.capture(f'{env} SUITE=flif-v1-mitbih-qa38cap', q36.RM, [s, 0], tmp), 'mitbih')
            add(id=jid, part='mit', kind='p', cond=cond, seed=s, mem=MEM['p'], epochs=30, params=1064832 if cond.endswith('_npos') else 1055616,
                runner=f'{env} bash {q36.RM} {s} <gpu>', argv=argv, opts=dict(BASE, **OPT[cond], seed=str(s), val_only='1', mitbih_val='True', test='False', test_last='0'), gate=gate)

        def t(cond, s, jid, gate=None):
            env = f'COND={cond} TLAST=1'
            argv = q36.capture(f'{env} SUITE=flif-v1-mitbih-qa38cap', q36.RM, [s, 0], tmp)
            argv[argv.index('--log_dir') + 1] = '{LOG}/MITBIH'
            argv[argv.index('--root_path') + 1] = '{MITDATA}'
            add(id=jid, part='mit', kind='t', cond=cond, seed=s, mem=MEM['t'], epochs=30, params=PARAMS[cond], env=env, suite=SUITE,
                runner=f'{env} bash {q36.RM} {s} <gpu>', argv=argv, opts=dict(BASE, **OPT[cond], seed=str(s), val_only='0', mitbih_val='False', test='True', test_last='1'), gate=gate)
        for s in SEEDS3:
            p('rd_pop_lif_memd_npos', s, f'p-s{s}')
        src = os.path.join(CLS, 'results', 'flif-v1-qa36', 'runs', 'mit-c8s8-M-s42')
        run = [l[4:].strip() for l in open(os.path.join(src, 'run_dir.txt')) if l.startswith('run ')][0]
        p('rd_pop_lif_memd_nml', 42, 'gate-M8-s42', gate=dict(run=run, csv=os.path.join('results', 'flif-v1-qa36', 'runs', 'mit-c8s8-M-s42', 'best_log_0.csv'),
                                                              csv_sha=sha256(os.path.join(src, 'best_log_0.csv')), weights_sha=sha256(os.path.join(run, 'model_state', 'best+model.pt'))))
        for s in SEEDS5:
            t('rd_pop_lif_spk_kv', s, f'kv-s{s}')
        for c, n in (('rd_pop_lif_memr', 'memr'), ('rd_pop_lif_spkd', 'spkd'), ('rd_lif_memd', 'lif')):
            for s in (123, 1024):
                t(c, s, f'{n}-s{s}')
        for c, n in (('rd_pop_lif_spk', 'Qs'), ('rd_pop_lif_memr', 'memr'), ('rd_pop_lif_spkd', 'spkd'), ('rd_lif_memd', 'lif'), ('rd_pop_lif_memd', 'F')):
            row = stored_row(c, 42)
            t(c, 42, f'gate-{n}-s42', gate=dict(run=row['dir'], row=row, csv_sha=sha256(os.path.join(row['dir'], 'log', 'best_log_0.csv')),
                                                weights_sha=sha256(os.path.join(row['dir'], 'model_state', 'best+model.pt'))))
    a = {j['id']: j['argv'] for j in jobs}                             # KVs = Qs with one option changed (and the tag)
    x, y = list(a['kv-s42']), list(a['gate-Qs-s42'])
    i = y.index('--hippo_xattn_mode')
    y[i + 1] = 'replace'
    y[y.index('--tag') + 1] = x[x.index('--tag') + 1]
    if x != y or a['p-s42'][:a['p-s42'].index('--neo_qpos')] != a['gate-M8-s42'][:a['p-s42'].index('--neo_qpos')]:
        raise SystemExit('unexpected command lines')
    man = dict(exp='qa38-mit', n_jobs=len(jobs), n_runs=sum(1 for j in jobs if not j['gate']), n_gates=sum(1 for j in jobs if j['gate']),
               placeholders={'{MITDATA}': q36.MITDATA, '{LOG}': 'the attempt log root'}, jobs=jobs,
               data_sha={os.path.basename(f): sha256(f) for f in sorted(glob.glob(os.path.join(q36.MITDATA, '5class_mitbih_train_7_187.csv')))},
               stored_rows={f'{c}|{s}': stored_row(c, s) for c, ss in (('rd_pop_lif_memr', SEEDS3), ('rd_pop_lif_spkd', SEEDS3), ('rd_lif_memd', SEEDS3), ('rd_pop_lif_spk', SEEDS5)) for s in ss})
    if man['n_runs'] != 14 or man['n_gates'] != 6 or len({j['id'] for j in jobs}) != 20:
        raise SystemExit(f"{man['n_runs']} runs, {man['n_gates']} gates")
    with open(dst + '.tmp', 'w') as f:
        json.dump(man, f, indent=1)
    os.replace(dst + '.tmp', dst)
    for j in jobs:
        print(j['order'], j['id'], j['kind'], j['runner'], '| gate' if j['gate'] else '')
    print(man['n_runs'], 'runs +', man['n_gates'], 'gates; sha256', sha256(dst))


if __name__ == '__main__':
    main()
