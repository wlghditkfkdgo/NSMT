"""MODI 2026-12-28 (qa38 / E40 part 2; pre-registered in docs/MODI_PROJECT_LOG.md): the registered anomaly-detection job table of qa38
(36 runs + 3 reproduction gates).

usage (from NSMT/): python3 -I -B nsmt_flif_v1/classification/scripts/qa38_ad_jobs.py <out manifest.json> [--data <dataset folder>] [--smoke 1]

36 runs   SMD / MSL / SMAP / PSM x seeds 42 / 7 / 2026 x F (NSMT, rd_pop_lif_memd), R (state reset at every patch, retrained:
          rd_pop_lif_memd_nml), D (Spikformer(DE), spkall_lif); clean split, NSMT's epoch caps, patience 3; test after the weights are fixed.
3 gates   (counted separately) SMD seed 42, stored protocol, cap 10: training of F and D again (history and final weights), and the new test code
          on the stored weights of F (AP / ROC-AUC). They run first.
Order: long runs first (epoch time x epochs of the stored runs).
--smoke 1: the 12 dataset x model cells at seed 42 with one epoch on made-up data (--data), no gates.
"""
import argparse
import csv
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from qa38_checks import sha256                                          # noqa: E402

MAIN = '/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT'
DATA = MAIN + '/anomaly_detection/dataset'
SEEDS = (42, 7, 2026)
COND = {'F': 'rd_pop_lif_memd', 'R': 'rd_pop_lif_memd_nml', 'D': 'spkall_lif'}
DS = {  # rows, first validation row, window step, epoch cap, tokens, parameters (F = R, D; stored runs), GPU memory per job (MiB, measured + margin)
    'SMAP': dict(n_train=135183, cut=108146, n_test=427617, step=1, epochs=50, tokens=25, params=(474880, 454144), mem=(8000, 7000), file='SMAP_train.npy'),
    'PSM': dict(n_train=132481, cut=105984, n_test=87841, step=1, epochs=100, tokens=12, params=(144512, 128256), mem=(8500, 7000), file='train.csv'),
    'MSL': dict(n_train=58317, cut=46653, n_test=73729, step=1, epochs=100, tokens=16, params=(169344, 153600), mem=(12500, 10000), file='MSL_train.npy'),
    'SMD': dict(n_train=708405, cut=566724, n_test=708420, step=100, epochs=100, tokens=25, params=(95296, 93184), mem=(8000, 7000), file='SMD_train.npy')}
HP = {'SMD': dict(patch_size='8', embed_dim='32', num_heads='8', mlp_ratios='4.0', time_num_layers='2', lr='0.0005', batch_size='128'),
      'MSL': dict(patch_size='12', embed_dim='64', num_heads='8', mlp_ratios='4.0', time_num_layers='4', lr='0.0005', batch_size='128'),
      'SMAP': dict(patch_size='8', embed_dim='128', num_heads='8', mlp_ratios='2.0', time_num_layers='2', lr='0.0005', batch_size='64'),
      'PSM': dict(patch_size='16', embed_dim='64', num_heads='8', mlp_ratios='4.0', time_num_layers='4', lr='0.0001', batch_size='256')}
BASE = dict(scheduler='reduce', wd_exclude_1d='1', weight_decay='0.06', num_layers='1', seq_len='100', ssa_pe='0', hippo_T='4', neuron_all='lif', tau='2.0', gating='attn',
            bias='False', warm_up_epoch='0', model='myModel', neo_shuffle='False', neo_qpos='0', neo_query_u0='0', neo_trep='0', aux_past='none', head_wd='None')
OPT = {'F': dict(neo_neuron='pop_lif', neo_readout='memd', neo_res='ms', neo_grad='1.0', neo_where='both', pop_soma_init='0.5', hippo_xattn='True', hippo_xattn_mode='query',
                 hippo_ssa='False', neo_memoryless='False'),
       'D': dict(hippo_ssa='True', hippo_xattn='False', neo_memoryless='False')}
OPT['R'] = dict(OPT['F'], neo_memoryless='True')
ORDER = [('SMAP', 'F'), ('SMAP', 'R'), ('PSM', 'F'), ('PSM', 'R'), ('SMAP', 'D'), ('MSL', 'F'), ('MSL', 'R'), ('PSM', 'D'), ('SMD', 'F'), ('SMD', 'R'), ('MSL', 'D'), ('SMD', 'D')]
STORED = {'F': (MAIN + '/nsmt_flif_v1/anomaly_detection', 'flif-v1-ad'),
          'D': ('/home/yschoi/CLS_spiking_transformer/wt-nsmt-adsf/NSMT/nsmt_flif_v1/anomaly_detection', 'flif-v1-ad-sfde')}


def stored(m):
    """the stored SMD seed-42 run (cap 10): RESULT fields and run folder."""
    root, suite = STORED[m]
    rows = [dict(t.split('=', 1) for t in l.split()[1:] if '=' in t) for l in open(f'{MAIN}/nsmt_flif_v1/anomaly_detection/results/{suite}/raw.txt') if l.startswith('RESULT ')]
    rows = [r for r in rows if (r['ds'], r['cond'], r['seed'], r['epochs']) == ('SMD', COND[m], '42', '10')]
    runs = [p for p in glob.glob(f'{root}/log/{suite}/SMD/*/*+{COND[m]}_ep10_pt3+seed42+*/seed42_*') if os.path.exists(p + '/model_state/best+model.pt')]
    if len(rows) != 1 or len(runs) != 1:
        raise SystemExit(f'stored run {m}: {len(rows)} rows, {len(runs)} folders')
    r, run = rows[0], runs[0]
    c = next(csv.DictReader(open(run + '/log/final+result.csv')))
    if any(c[k] != r[k] for k in ('aucpr', 'aucroc', 'n_points', 'anomaly_frac', 'val_mse_best')) or os.path.basename(run) != os.path.basename(r['dir']):
        raise SystemExit(f'stored run {m}: row and folder differ')
    return dict(run=run, weights_sha=sha256(run + '/model_state/best+model.pt'), csv_sha=sha256(run + '/log/best_log_0.csv'),
                **{k: r[k] for k in ('aucpr', 'aucroc', 'n_points', 'anomaly_frac', 'sha')})


def job(ds, m, seed, data, epochs=None, kind='ad'):
    d = DS[ds]
    e = epochs or d['epochs']
    return dict(id=f'{ds}-{m}-s{seed}', part='ad', kind=kind, ds=ds, model=m, cond=COND[m], seed=seed, split='clean' if kind == 'ad' else 'legacy', epochs=e, patience=3,
                n_train=d['n_train'], cut=d['cut'], n_test=d['n_test'], step=d['step'], tokens=d['tokens'], params=d['params'][m == 'D'], mem=d['mem'][m == 'D'],
                train_file=d['file'], train_file_sha=sha256(f'{data}/{ds}/{d["file"]}'), opts=dict(BASE, **HP[ds], **OPT[m], seed=str(seed), epoch=str(e), data=ds), gate=None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--data', default=DATA); ap.add_argument('--smoke', type=int, default=0)
    a = ap.parse_args()
    data, jobs = os.path.realpath(a.data), []
    if a.smoke:
        jobs = [dict(job(ds, m, 42, data, epochs=1), suite='smoke-qa38-ad') for ds, m in ORDER]
    else:
        for m in ('F', 'D'):
            j = job('SMD', m, 42, data, epochs=10, kind='adt')
            jobs.append(dict(j, id=f'gate-train-SMD-{m}-s42', suite='flif-v1-qa38-ad', gate=stored(m)))
        j = dict(job('SMD', 'F', 42, data, epochs=10, kind='ade'), id='gate-test-SMD-F-s42', suite='flif-v1-qa38-ad', gate=stored('F'))
        jobs.append(j)
        jobs += [dict(job(ds, m, s, data), suite='flif-v1-qa38-ad') for ds, m in ORDER for s in SEEDS]
    for i, j in enumerate(jobs):
        j['order'] = i
    man = dict(exp='qa38-ad', placeholders={'{ADDATA}': data}, jobs=jobs)
    with open(a.out, 'w') as f:
        json.dump(man, f, indent=1)
    print(len(jobs), 'jobs', sha256(a.out))


if __name__ == '__main__':
    main()
