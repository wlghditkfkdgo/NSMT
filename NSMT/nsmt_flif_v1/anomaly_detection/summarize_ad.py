"""MODI 2026-12-02 (AD batch; pre-registered in docs/MODI_PROJECT_LOG.md): summary and pre-registered verdicts of suite flif-v1-ad
(pop LIF (나) = rd_pop_lif_memd and pop LIF (나) + aux = rd_pop_lif_memd_acc; SMD / MSL / SMAP / PSM x seeds 42 / 7 / 2026).

Fail-closed loading (any failure stops before a number is written): no SKIP line; exactly the 24 (dataset, model, seed) rows, each once;
one code sha; epochs 10, patience 3, reliance 1, pe 0, wdx 1; anomaly ratio and token count as the runner (SMD 0.5 / 25, MSL 1 / 16,
SMAP 1 / 25, PSM 1 / 12); check=ok; every metric used finite.
Verdicts (pairs = 4 datasets x 3 seeds = 12, d = aux - base per pair; both are always reported):
  A1  AUC-PR (main) and point-adjusted F1 (NSMT Table 9 metric): "better" if mean d >= +0.01 and d > 0 in >= 8 / 12 pairs, "worse" if
      mean d <= -0.01 and d < 0 in >= 8 / 12, else "no clear difference"; adoption bar: mean d >= 0.001 and energy (syn_energy_uJ, mean
      over the 12 runs) <= 1.5x the base.
  A2  (per model; test-time variants of the same weights, report only) drop = AUC-PR(normal) - AUC-PR(variant) per run, variants
      neozero (Neocortex readout zeroed), memoff (no state across tokens), neoshuf (random token order): "relies" if mean drop >= 0.005
      and drop > 0 in >= 10 / 12 runs, "reversed" if mean drop <= -0.005 and drop < 0 in >= 10 / 12, else "no clear reliance"; plus the
      number of runs in which the variant changed any test score (fchg > 0; for neozero: the Neocortex reaches the output).
Reliance is not gain: a gain needs retrained controls. References (report only): results/flif-v1-ad-random.json (uniform random
scores) and, if present, results/flif-v1-ad-dnnref.json (published DNN rows).
usage (anomaly_detection folder): python summarize_ad.py [--root <nsmt_flif_v1 folder>]
"""
import argparse
import json
import math
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
SUITE = 'flif-v1-ad'
DSS = ('SMD', 'MSL', 'SMAP', 'PSM')
SEEDS = ('42', '7', '2026')
BASE, AUX = 'rd_pop_lif_memd', 'rd_pop_lif_memd_acc'
CONDS = (BASE, AUX)
NAMES = {BASE: 'pop LIF (나)', AUX: 'pop LIF (나) + aux'}
AR = {'SMD': '0.5', 'MSL': '1', 'SMAP': '1', 'PSM': '1'}
TOKENS = {'SMD': '25', 'MSL': '16', 'SMAP': '25', 'PSM': '12'}
VARS = ('neozero', 'memoff', 'neoshuf')
NUM = ['aucpr', 'aucroc', 'raw_f1', 'pa_p', 'pa_r', 'pa_f1', 'syn_energy_uJ', 'rho_neo', 'rho_hippo', 'best_epoch', 'epochs_run',
       'time_s', 'val_mse_best'] + [f'{v}_{k}' for v in VARS for k in ('aucpr', 'aucroc', 'dmax', 'fchg')]


def stop(msg):
    raise SystemExit(f'STOP: {msg}')


def kv(line):
    return dict(t.split('=', 1) for t in line.split()[1:] if '=' in t)


def load(root):
    p = os.path.join(root, 'anomaly_detection', 'results', SUITE, 'raw.txt')
    if not os.path.exists(p):
        stop(f'{p} missing')
    G, shas = {}, set()
    for ln in open(p):
        if ln.startswith('SKIP'):
            stop(f'SKIP line: {ln.strip()[:120]}')
        if not ln.startswith('RESULT'):
            continue
        d = kv(ln)
        k = (d.get('ds'), d.get('cond'), d.get('seed'))
        if k[0] not in DSS or k[1] not in CONDS or k[2] not in SEEDS:
            stop(f'unexpected row {k}')
        if k in G:
            stop(f'duplicate row {k}')
        want = dict(epochs='10', patience='3', reliance='1', pe='0', wdx='1', ar=AR[k[0]], tokens=TOKENS[k[0]], check='ok')
        bad = {f: d.get(f) for f, v in want.items() if d.get(f) != v}
        if bad:
            stop(f'{k}: {bad}')
        for f in NUM:
            try:
                x = float(d[f])
            except (KeyError, ValueError):
                stop(f'{k}: {f} missing or not a number ({d.get(f)})')
            if not math.isfinite(x):
                stop(f'{k}: {f} not finite')
            d[f] = x
        shas.add(d.get('sha'))
        G[k] = d
    want = {(ds, c, s) for ds in DSS for c in CONDS for s in SEEDS}
    if set(G) != want:
        stop(f'{len(G)} rows, missing {sorted(want - set(G))[:4]}')
    if len(shas) != 1:
        stop(f'code shas {sorted(shas)}')
    return G, shas.pop()


def compare(G, metric):
    d = [G[(ds, AUX, s)][metric] - G[(ds, BASE, s)][metric] for ds in DSS for s in SEEDS]
    m = st.mean(d)
    pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
    v = 'better' if m >= 0.01 and pos >= 8 else 'worse' if m <= -0.01 and neg >= 8 else 'no clear difference'
    ea = st.mean(G[(ds, AUX, s)]['syn_energy_uJ'] for ds in DSS for s in SEEDS)
    eb = st.mean(G[(ds, BASE, s)]['syn_energy_uJ'] for ds in DSS for s in SEEDS)
    return dict(metric=metric, mean_d=m, pos=pos, neg=neg, verdict=v, energy_x=ea / eb,
                adoption='pass' if m >= 0.001 and ea / eb <= 1.5 else 'below')


def reliance(G, cond, var):
    dr = [G[(ds, cond, s)]['aucpr'] - G[(ds, cond, s)][f'{var}_aucpr'] for ds in DSS for s in SEEDS]
    m = st.mean(dr)
    pos, neg = sum(x > 0 for x in dr), sum(x < 0 for x in dr)
    r = 'relies' if m >= 0.005 and pos >= 10 else 'reversed' if m <= -0.005 and neg >= 10 else 'no clear reliance'
    ch = sum(G[(ds, cond, s)][f'{var}_fchg'] > 0 for ds in DSS for s in SEEDS)
    return dict(cond=cond, var=var, mean_drop=m, pos=pos, neg=neg, reading=r, changed_runs=ch)


def f4(x):
    return f'{100 * x:.2f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.dirname(HERE))
    a = ap.parse_args()
    G, sha = load(a.root)
    res = os.path.join(a.root, 'anomaly_detection', 'results')
    A1 = {m: compare(G, m) for m in ('aucpr', 'pa_f1')}
    A2 = {c: {v: reliance(G, c, v) for v in VARS} for c in CONDS}
    L = [f'# AD batch (suite {SUITE}, code {sha}): pop LIF (나) vs pop LIF (나) + aux, SMD / MSL / SMAP / PSM x seeds 42 / 7 / 2026', '',
         'Values in % (AUC-PR, AUC-ROC, F1); per cell: mean of 3 seeds (42 / 7 / 2026).', '']
    for metric, title in (('aucpr', 'AUC-PR (main, threshold-free)'), ('pa_f1', 'point-adjusted F1 (NSMT Table 9 metric)'),
                          ('aucroc', 'AUC-ROC'), ('raw_f1', 'raw F1 (no point adjustment)')):
        L += [f'## {title}', '', '| model | ' + ' | '.join(DSS) + ' | 4-dataset mean |', '|---|' + '---|' * 5]
        for c in CONDS:
            cells = []
            for ds in DSS:
                xs = [G[(ds, c, s)][metric] for s in SEEDS]
                cells.append(f"{f4(st.mean(xs))} ({' / '.join(f4(x) for x in xs)})")
            L.append(f'| {NAMES[c]} | ' + ' | '.join(cells) + f" | {f4(st.mean(G[(ds, c, s)][metric] for ds in DSS for s in SEEDS))} |")
        L.append('')
    L += ['## A1: aux - base (12 pairs; pre-registered)', '', '| metric | mean d (%p) | pairs d > 0 / d < 0 | clear difference | energy aux / base | adoption bar |',
          '|---|---|---|---|---|---|']
    for m, r in A1.items():
        L.append(f"| {m} | {100 * r['mean_d']:+.2f} | {r['pos']} / {r['neg']} | {r['verdict']} | {r['energy_x']:.3f}x | {r['adoption']} |")
    L += ['', '## A2: test-time Neocortex variants of the same weights (report only; drop = AUC-PR normal - variant)', '',
          '| model | variant | mean drop (%p) | runs drop > 0 / < 0 | reading | runs with any score change |', '|---|---|---|---|---|---|']
    for c in CONDS:
        for v in VARS:
            r = A2[c][v]
            L.append(f"| {NAMES[c]} | {v} | {100 * r['mean_drop']:+.3f} | {r['pos']} / {r['neg']} | {r['reading']} | {r['changed_runs']} / 12 |")
    L += ['', '## per run: energy, firing, epochs, variants', '',
          '| dataset | model | seed | syn energy uJ | rho_neo | best epoch / run | time s | neozero dAUC-PR / fchg | memoff dAUC-PR | neoshuf dAUC-PR |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for ds in DSS:
        for c in CONDS:
            for s in SEEDS:
                g = G[(ds, c, s)]
                L.append(f"| {ds} | {NAMES[c]} | {s} | {g['syn_energy_uJ']:.3f} | {100 * g['rho_neo']:.3f} % | {int(g['best_epoch'])} / "
                         f"{int(g['epochs_run'])} | {int(g['time_s'])} | {100 * (g['aucpr'] - g['neozero_aucpr']):+.3f} / {g['neozero_fchg']:.3f} | "
                         f"{100 * (g['aucpr'] - g['memoff_aucpr']):+.3f} | {100 * (g['aucpr'] - g['neoshuf_aucpr']):+.3f} |")
    L += ['', '## references (report only)', '']
    rp = os.path.join(res, 'flif-v1-ad-random.json')
    if os.path.exists(rp):
        R = json.load(open(rp))
        L += ['| row | ' + ' | '.join(f'{ds} AUC-PR / PA-F1' for ds in DSS) + ' |', '|---|' + '---|' * 4,
              '| uniform random scores (5 draws) | ' + ' | '.join(f"{f4(R[ds]['aucpr']['mean'])} / {f4(R[ds]['pa_f1']['mean'])}" for ds in DSS) + ' |']
    else:
        L.append('random-score reference: not available')
    dp = os.path.join(res, 'flif-v1-ad-dnnref.json')
    if os.path.exists(dp):
        D = json.load(open(dp))
        L += ['', f"Published PA-F1 ({D.get('source', '')}):", '', '| row | ' + ' | '.join(DSS) + ' | mean |', '|---|' + '---|' * 5]
        for n, row in D['rows'].items():
            L.append(f'| {n} | ' + ' | '.join(f'{row[ds]:.2f}' for ds in DSS) + f' | {st.mean(row[ds] for ds in DSS):.2f} |')
    else:
        L.append('published DNN rows: not available')
    os.makedirs(res, exist_ok=True)
    open(os.path.join(res, 'flif-v1-ad-summary.md'), 'w').write('\n'.join(L) + '\n')
    json.dump(dict(sha=sha, A1=A1, A2=A2), open(os.path.join(res, 'flif-v1-ad-decision.json'), 'w'), indent=1)
    print('\n'.join(L))


if __name__ == '__main__':
    main()
