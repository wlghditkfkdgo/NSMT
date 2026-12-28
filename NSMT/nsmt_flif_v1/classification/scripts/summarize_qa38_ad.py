"""MODI 2026-12-28 (qa38 / E40 part 2; pre-registered in docs/MODI_PROJECT_LOG.md): tables and registered verdicts of the 36 anomaly-detection
runs on the clean split.

usage (classification folder): <env python> -B scripts/summarize_qa38_ad.py --state <state> --manifest <json> --manifest_sha <sha256> --out <new folder>

Stops before a number is written unless every job of the manifest is DONE (36 runs, 3 gates), every run passes its completion check again, and
the runs of a dataset share the training file, scaler, test file, labels and number of rows; one code version for all runs.
Main metric: average precision over the test rows (AP). d = A - B per dataset and seed, 12 pairs.
  verdict (the rule registered 2026-12-02 for these data): 'higher' if the mean d >= +1 %p and d > 0 in >= 8 of 12 pairs, 'lower' for the mirror
  image, else 'no clear difference'. Pairs: F - R and F - D (registered), R - D (context).
  per dataset (3 seeds): 'up' if the mean d >= +1 %p and d > 0 in 3 of 3, 'down' for the mirror image, else 'no clear change'.
ROC-AUC, F1 without and with point adjustment (threshold from validation rows): report only, same arithmetic, no verdict.
References: AP of random scores = share of anomalous rows; F1 of uniform random scores (5 draws, same percentile rule).
"""
import argparse
import json
import os
import statistics as st
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(HERE, '..'))
import qa38_ad_checks as C                                             # noqa: E402

DSS, SEEDS, MODELS = ('SMD', 'MSL', 'SMAP', 'PSM'), (42, 7, 2026), ('F', 'R', 'D')
NAME = {'F': 'NSMT (F)', 'R': 'reset at every patch, retrained (R)', 'D': 'Spikformer(DE) (D)'}
METRIC = (('ap', 'AP (main)'), ('auroc', 'ROC-AUC'), ('raw_f1', 'F1 without point adjustment'), ('pa_f1', 'F1 with point adjustment'))
SAME = ('train_file_sha', 'test_file_sha', 'label_file_sha', 'label_sha', 'rows', 'rows_scored', 'n_anomaly', 'windows')


def stop(m):
    raise SystemExit(f'STOP: {m}')


def verdict(d):
    if len(d) != 12:
        stop(f'{len(d)} pairs')
    m, p, n = st.fmean(d), sum(x > 0 for x in d), sum(x < 0 for x in d)
    return dict(mean=m, pos=p, neg=n, verdict='higher' if m >= .01 and p >= 8 else 'lower' if m <= -.01 and n >= 8 else 'no clear difference')


def cell(d):
    if len(d) != 3:
        stop(f'{len(d)} seeds')
    m = st.fmean(d)
    return dict(mean=m, d=d, reading='up' if m >= .01 and all(x > 0 for x in d) else 'down' if m <= -.01 and all(x < 0 for x in d) else 'no clear change')


def load(state, man):
    jobs = man['jobs']
    left = [j['id'] for j in jobs if not os.path.exists(os.path.join(state, 'jobs', j['id'], 'DONE'))]
    if left:
        stop(f'not DONE: {left}')
    G, gates = {}, {}
    for j in jobs:
        att = os.path.join(state, 'jobs', j['id'], json.load(open(os.path.join(state, 'jobs', j['id'], 'DONE')))['attempt'])
        why = C.CHECK[j['kind']](j, att)
        if why:
            stop(f"{j['id']}: {why}")
        if j['kind'] != 'ad':
            gates[j['id']] = 'equal'
            continue
        run = open(os.path.join(att, 'run_dir.txt')).read().strip()
        k = (j['ds'], j['model'], j['seed'])
        if k in G:
            stop(f'{k} twice')
        G[k] = dict(run=run, id=j['id'], **{n: json.load(open(os.path.join(run, 'log', f + '.json'))) for n, f in (('ev', 'eval'), ('sel', 'selection'), ('hist', 'val_history'))})
    if set(G) != {(d, m, s) for d in DSS for m in MODELS for s in SEEDS}:
        stop(f'{len(G)} runs')
    if len({g['sel']['source'] for g in G.values()}) != 1:
        stop(f"code versions {sorted({g['sel']['source'] for g in G.values()})}")
    for d in DSS:
        for f in SAME:
            v = {G[d, m, s]['ev'][f] for m in MODELS for s in SEEDS}
            if len(v) != 1:
                stop(f'{d}: {f} differs between the runs: {v}')
        if len({G[d, m, s]['sel']['scaler_sha'] for m in MODELS for s in SEEDS}) != 1:
            stop(f'{d}: scaler')
    return G, gates


def data_order(G):
    """does the random generator that orders the training windows have the same state in the three models at every common epoch?"""
    out = {}
    for d in DSS:
        for s in SEEDS:
            h = [[x['rng'] for x in G[d, m, s]['hist']] for m in MODELS]
            n = min(map(len, h))
            out[f'{d}-s{s}'] = h[0][:n] == h[1][:n] == h[2][:n]
    return out


def random_ref(G):
    """5 draws of uniform scores per dataset with the same threshold rule."""
    from ad_split import SPECS, point_metrics
    out = {}
    for d in DSS:
        z = np.load(os.path.join(G[d, 'F', 42]['run'], 'log', 'scores.npz'))
        rng = np.random.default_rng(20261228)
        m = [point_metrics(rng.random(len(z['val_score'])), rng.random(len(z['label'])), z['label'], SPECS[d]['ar']) for _ in range(5)]
        out[d] = {k: st.fmean(x[k] for x in m) for k, _ in METRIC}
        out[d]['share'] = m[0]['anomaly_frac']
    return out


P = lambda x: f'{100 * x:.2f}'
PD = lambda x: f'{100 * x:+.2f}'


def main():
    ap = argparse.ArgumentParser()
    for k in ('state', 'manifest', 'manifest_sha', 'out'):
        ap.add_argument('--' + k, required=True)
    a = ap.parse_args()
    if C.sha256(a.manifest) != a.manifest_sha:
        stop('manifest sha256')
    if os.path.exists(a.out):
        stop(f'{a.out} exists')
    man = json.load(open(a.manifest))
    G, gates = load(os.path.abspath(a.state), man)
    ref, order = random_ref(G), data_order(G)
    val = lambda d, m, s, k: G[d, m, s]['ev'][k]
    L = ['# qa38 part 2: anomaly detection on the clean split (36 runs)', '',
         'Training = the first 80 % of the training file, validation = the rest, scaler from the first part; weights of the lowest validation MSE (patience 3, NSMT caps); one score per '
         'test row (mean over the windows that contain it). Values in %, mean of the seeds (42 / 7 / 2026).', '', f'Reproduction gates: {gates}', '']
    for k, title in METRIC:
        L += [f'## {title}', '', '| model | ' + ' | '.join(DSS) + ' | mean of the 4 datasets |', '|---|' + '---|' * 5]
        for m in MODELS:
            c = [f"{P(st.fmean(val(d, m, s, k) for s in SEEDS))} ({' / '.join(P(val(d, m, s, k)) for s in SEEDS)})" for d in DSS]
            L.append(f'| {NAME[m]} | ' + ' | '.join(c) + f' | {P(st.fmean(val(d, m, s, k) for d in DSS for s in SEEDS))} |')
        L.append('| uniform random scores (5 draws) | ' + ' | '.join(P(ref[d][k]) for d in DSS) + f' | {P(st.fmean(ref[d][k] for d in DSS))} |')
        if k == 'ap':
            L.append('| share of anomalous rows | ' + ' | '.join(P(ref[d]['share']) for d in DSS) + f" | {P(st.fmean(ref[d]['share'] for d in DSS))} |")
        L.append('')
    dec = {}
    L += ['## Differences (12 pairs of dataset and seed, %p)', '', '| pair | metric | mean | pairs + / - | reading | ' + ' | '.join(f'{d} (seeds)' for d in DSS) + ' |', '|---|---|---|---|---|' + '---|' * 4]
    for x, y, role in (('F', 'R', 'registered'), ('F', 'D', 'registered'), ('R', 'D', 'context')):
        for k, title in METRIC:
            d = {q: [val(q, x, s, k) - val(q, y, s, k) for s in SEEDS] for q in DSS}
            v = verdict([z for q in DSS for z in d[q]])
            cells = {q: cell(d[q]) for q in DSS}
            if k != 'ap':
                v['verdict'] = 'report only'
                for q in cells:
                    cells[q]['reading'] = 'report only'
            dec[f'{x}-{y}:{k}'] = dict(role=role if k == 'ap' else 'report only', **v, datasets=cells)
            L.append(f"| {x} - {y} ({role}) | {title} | {PD(v['mean'])} | {v['pos']} / {v['neg']} | {v['verdict']} | " + ' | '.join(
                f"{PD(cells[q]['mean'])} ({' / '.join(PD(z) for z in cells[q]['d'])}){', ' + cells[q]['reading'] if k == 'ap' else ''}" for q in DSS) + ' |')
    L += ['', '## Training and cost', '', '| dataset | model | best epoch / epochs run (seeds) | stop | validation MSE (seeds) | energy uJ per window | ratio to D | Neocortex firing % | test rows flagged % | hours |',
          '|---|---|---|---|---|---|---|---|---|---|']
    en = {(d, m): st.fmean(val(d, m, s, 'syn_energy_uJ') for s in SEEDS) for d in DSS for m in MODELS}
    for d in DSS:
        for m in MODELS:
            g = [G[d, m, s] for s in SEEDS]
            rho = '-' if m == 'D' else ' / '.join(f"{100 * float(q['ev']['rho_neo']):.2f}" for q in g)
            L.append(f"| {d} | {m} | {' / '.join(str(q['sel']['best_epoch']) + ' of ' + str(q['sel']['epochs_run']) for q in g)} | {' / '.join(q['sel']['stop'] for q in g)} | "
                     f"{' / '.join('%.5f' % q['sel']['best_val_mse'] for q in g)} | {en[d, m]:.2f} | {en[d, m] / en[d, 'D']:.3f} | {rho} | "
                     f"{' / '.join(P(q['ev']['test_flagged']) for q in g)} | {' / '.join('%.1f' % (q['sel']['seconds'] / 3600) for q in g)} |")
    vm = {f'{x}-{y}': [G[d, x, s]['sel']['best_val_mse'] / G[d, y, s]['sel']['best_val_mse'] - 1 for d in DSS for s in SEEDS] for x, y in (('F', 'R'), ('F', 'D'))}
    L += ['', 'Validation MSE, relative difference over the 12 pairs (report only): ' + '; '.join(f"{k} {100 * st.fmean(v):+.2f} % ({sum(z < 0 for z in v)} / 12 lower)" for k, v in vm.items()),
          f"Same order of the training windows in the three models at every common epoch: {sum(order.values())} of 12 dataset x seed cells.", '']
    dec['energy_ratio'] = {f'{x}/{y}': st.fmean(en[d, x] / en[d, y] for d in DSS) for x, y in (('F', 'D'), ('F', 'R'))}
    dec.update(gates=gates, random=ref, same_order=order, val_mse=vm, manifest_sha=a.manifest_sha,
               runs={G[k]['id']: dict(run=G[k]['run'], weights_sha=G[k]['sel']['weights_sha'], scores_sha=G[k]['ev']['scores_sha'], **{m: G[k]['ev'][m] for m, _ in METRIC}) for k in G})
    os.makedirs(a.out)
    open(os.path.join(a.out, 'tables_qa38_ad.md'), 'w').write('\n'.join(L) + '\n')
    json.dump(dec, open(os.path.join(a.out, 'decision_ad.json'), 'w'), indent=1)
    print('\n'.join(L))


if __name__ == '__main__':
    main()
