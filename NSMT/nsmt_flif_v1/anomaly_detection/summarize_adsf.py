"""MODI 2026-12-03 (AD, Spikformer(DE) without relative position bias; user request 12-03 "SF-DE 모델(PE없음)과 비교하면 성능 차이가
어떻게 되는지 popLIF(나)와 그것의 +aux 모델 기준으로 비교해줘"; pre-registered in docs/MODI_PROJECT_LOG.md): summary and pre-registered
verdicts of suite flif-v1-ad-sfde (Spikformer(DE) = spkall_lif, --ssa_pe 0; SMD / MSL / SMAP / PSM x seeds 42 / 7 / 2026) against the
stored suite flif-v1-ad (pop LIF (나) and pop LIF (나) + aux, 12-02 / 12-03, loaded with summarize_ad.load: every check of that summary).

Fail-closed loading (any failure stops before a number is written):
  new suite: no SKIP line; exactly the 12 (dataset, seed) rows of spkall_lif, each once; one code sha; epochs 10, patience 3, reliance 0,
  pe 0, wdx 1; anomaly ratio and token count as the runner (SMD 0.5 / 25, MSL 1 / 16, SMAP 1 / 25, PSM 1 / 12); check=ok; every metric
  used finite.
  reproduction gate (suite flif-v1-ad-sfde-repro): no SKIP line; exactly one row, rd_pop_lif_memd SMD seed 42, with the new suite's sha;
  every field it shares with the stored flif-v1-ad row of the same cell is the same string, except time_s / sha / dir (the modified
  train_ad.py / run_ad_dual.sh leave the pop LIF (나) path unchanged). --repro-only checks the gate and stops (no files written).
Verdicts (pairs = 4 datasets x 3 seeds = 12, d = ours - Spikformer(DE) per pair; both are always reported):
  S1  pop LIF (나) - Spikformer(DE);  S2  pop LIF (나) + aux - Spikformer(DE).
      Metrics AUC-PR (main, threshold-free) and point-adjusted F1 (PA-F1, NSMT Table 9 metric): "better" if mean d >= +0.01 and d > 0 in
      >= 8 / 12 pairs, "worse" if mean d <= -0.01 and d < 0 in >= 8 / 12, else "no clear difference" (the 12-02 A1 rule); bar: mean
      d >= 0.001 and energy (syn_energy_uJ, mean over the 12 runs) <= 1.5x Spikformer(DE). AUC-ROC and raw F1: the same numbers, report
      only. Per dataset: mean d over 3 seeds, report only.
Epoch-cap pilot (suite flif-v1-ad-ep100; user question 12-03 "'학습 상한'을 늘리면 ...", option (나); report only): rd_pop_lif_memd /
  rd_pop_lif_memd_acc / spkall_lif x SMD x seeds 42 / 7 / 2026 with NSMT's own cap (epochs 100, patience 3). Loading as the new suite
  (9 rows, epochs 100, patience 3, reliance 1 for the dual-path models / 0 for spkall_lif, the new suite's sha). Per model, d = cap 100 -
  cap 10 per seed (cap 10: flif-v1-ad for pop LIF (나) / + aux, flif-v1-ad-sfde for Spikformer(DE)); reading per metric (AUC-PR, PA-F1):
  "up" if mean d >= +0.01 and d > 0 in 3 / 3 seeds, "down" if mean d <= -0.01 and d < 0 in 3 / 3, else "no clear change". Also ours -
  Spikformer(DE) at cap 100 (3 pairs, report only). Whether the other datasets get the higher cap is the user's decision; any cap chosen
  applies to all datasets and all three models.
References (report only): results/flif-v1-ad-random.json (uniform random scores) and results/flif-v1-ad-dnnref.json (published DNN PA-F1).
usage (anomaly_detection folder): python summarize_adsf.py [--root <nsmt_flif_v1 folder>] [--repro-only]
"""
import argparse
import json
import math
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_ad as SA   # noqa: E402

SE, SER, SEP = 'flif-v1-ad-sfde', 'flif-v1-ad-sfde-repro', 'flif-v1-ad-ep100'
DSS, SEEDS = SA.DSS, SA.SEEDS
SF, BASE, AUX = 'spkall_lif', SA.BASE, SA.AUX
NAMES = {SF: 'Spikformer(DE) (PE off)', BASE: 'pop LIF (나)', AUX: 'pop LIF (나) + aux'}
NUM = ['aucpr', 'aucroc', 'raw_f1', 'pa_p', 'pa_r', 'pa_f1', 'syn_energy_uJ', 'best_epoch', 'epochs_run', 'time_s', 'val_mse_best']
METRICS = (('aucpr', 'AUC-PR (main, threshold-free)'), ('pa_f1', 'point-adjusted F1 (NSMT Table 9 metric)'), ('aucroc', 'AUC-ROC'),
           ('raw_f1', 'raw F1 (no point adjustment)'))


def stop(msg):
    raise SystemExit(f'STOP: {msg}')


def raw_lines(root, suite):
    p = os.path.join(root, 'anomaly_detection', 'results', suite, 'raw.txt')
    if not os.path.exists(p):
        stop(f'{p} missing')
    L = open(p).read().splitlines()
    for ln in L:
        if ln.startswith('SKIP'):
            stop(f'{suite}: SKIP line: {ln.strip()[:120]}')
    return [ln for ln in L if ln.startswith('RESULT')]


def load_sf(root):
    G, shas = {}, set()
    for ln in raw_lines(root, SE):
        d = SA.kv(ln)
        k = (d.get('ds'), d.get('seed'))
        if d.get('cond') != SF or k[0] not in DSS or k[1] not in SEEDS:
            stop(f'{SE}: unexpected row {(d.get("ds"), d.get("cond"), d.get("seed"))}')
        if k in G:
            stop(f'{SE}: duplicate row {k}')
        want = dict(epochs='10', patience='3', reliance='0', pe='0', wdx='1', ar=SA.AR[k[0]], tokens=SA.TOKENS[k[0]], check='ok')
        bad = {f: d.get(f) for f, v in want.items() if d.get(f) != v}
        if bad:
            stop(f'{SE} {k}: {bad}')
        for f in NUM:
            try:
                x = float(d[f])
            except (KeyError, ValueError):
                stop(f'{SE} {k}: {f} missing or not a number ({d.get(f)})')
            if not math.isfinite(x):
                stop(f'{SE} {k}: {f} not finite')
            d[f] = x
        shas.add(d.get('sha'))
        G[k] = d
    want = {(ds, s) for ds in DSS for s in SEEDS}
    if set(G) != want:
        stop(f'{SE}: {len(G)} rows, missing {sorted(want - set(G))[:4]}')
    if len(shas) != 1:
        stop(f'{SE}: code shas {sorted(shas)}')
    return G, shas.pop()


def load_pilot(root, sha_new):
    P = {}
    for ln in raw_lines(root, SEP):
        d = SA.kv(ln)
        k = (d.get('cond'), d.get('seed'))
        if d.get('ds') != 'SMD' or k[0] not in (BASE, AUX, SF) or k[1] not in SEEDS:
            stop(f'{SEP}: unexpected row {(d.get("ds"), d.get("cond"), d.get("seed"))}')
        if k in P:
            stop(f'{SEP}: duplicate row {k}')
        want = dict(epochs='100', patience='3', reliance='0' if k[0] == SF else '1', pe='0', wdx='1', ar=SA.AR['SMD'], tokens=SA.TOKENS['SMD'],
                    check='ok', sha=sha_new)
        bad = {f: d.get(f) for f, v in want.items() if d.get(f) != v}
        if bad:
            stop(f'{SEP} {k}: {bad}')
        for f in NUM:
            try:
                x = float(d[f])
            except (KeyError, ValueError):
                stop(f'{SEP} {k}: {f} missing or not a number ({d.get(f)})')
            if not math.isfinite(x):
                stop(f'{SEP} {k}: {f} not finite')
            d[f] = x
        P[k] = d
    want = {(c, s) for c in (BASE, AUX, SF) for s in SEEDS}
    if set(P) != want:
        stop(f'{SEP}: {len(P)} rows, missing {sorted(want - set(P))[:4]}')
    return P


def pilot_reading(d):
    m = st.mean(d)
    pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
    return dict(mean_d=m, pos=pos, neg=neg, reading='up' if m >= 0.01 and pos == 3 else 'down' if m <= -0.01 and neg == 3 else 'no clear change')


def repro_gate(root, sha_new):
    rows = raw_lines(root, SER)
    if len(rows) != 1:
        stop(f'{SER}: {len(rows)} rows (want 1)')
    d = SA.kv(rows[0])
    if (d.get('ds'), d.get('cond'), d.get('seed')) != ('SMD', BASE, '42'):
        stop(f'{SER}: unexpected row {(d.get("ds"), d.get("cond"), d.get("seed"))}')
    if d.get('sha') != sha_new:
        stop(f'{SER}: sha {d.get("sha")} differs from the new suite ({sha_new})')
    st_rows = [SA.kv(ln) for ln in raw_lines(root, SA.SUITE)]
    ref = [e for e in st_rows if (e.get('ds'), e.get('cond'), e.get('seed')) == ('SMD', BASE, '42')]
    if len(ref) != 1:
        stop(f'{SA.SUITE}: {len(ref)} stored rows for SMD {BASE} 42')
    ref = ref[0]
    skip = {'time_s', 'sha', 'dir'}
    keys = (set(d) | set(ref)) - skip
    diff = {k: (ref.get(k), d.get(k)) for k in sorted(keys) if ref.get(k) != d.get(k)}
    if diff:
        stop(f'reproduction gate: {len(diff)} fields differ from the stored run, e.g. {dict(list(diff.items())[:4])}')
    return dict(cell='SMD rd_pop_lif_memd seed 42', fields_compared=len(keys), stored_sha=ref.get('sha'), new_sha=d.get('sha'))


def compare(A, B, metric):
    """A: ours [(ds, seed)] rows, B: Spikformer(DE) rows; d = A - B."""
    d = [A[(ds, s)][metric] - B[(ds, s)][metric] for ds in DSS for s in SEEDS]
    m = st.mean(d)
    pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
    v = 'better' if m >= 0.01 and pos >= 8 else 'worse' if m <= -0.01 and neg >= 8 else 'no clear difference'
    ea = st.mean(A[(ds, s)]['syn_energy_uJ'] for ds in DSS for s in SEEDS)
    eb = st.mean(B[(ds, s)]['syn_energy_uJ'] for ds in DSS for s in SEEDS)
    per_ds = {ds: st.mean(A[(ds, s)][metric] - B[(ds, s)][metric] for s in SEEDS) for ds in DSS}
    return dict(metric=metric, mean_d=m, pos=pos, neg=neg, verdict=v, energy_x=ea / eb,
                bar='pass' if m >= 0.001 and ea / eb <= 1.5 else 'below', per_dataset=per_ds)


def f4(x):
    return f'{100 * x:.2f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.dirname(HERE))
    ap.add_argument('--repro-only', action='store_true')
    a = ap.parse_args()
    S, sha = load_sf(a.root)
    gate = repro_gate(a.root, sha)
    print(f"reproduction gate PASS: {gate['cell']}, {gate['fields_compared']} fields identical (stored sha {gate['stored_sha']}, "
          f"new sha {gate['new_sha']})")
    P = load_pilot(a.root, sha)
    if a.repro_only:
        return
    G, sha_old = SA.load(a.root)
    M = {SF: S, BASE: {(ds, s): G[(ds, BASE, s)] for ds in DSS for s in SEEDS}, AUX: {(ds, s): G[(ds, AUX, s)] for ds in DSS for s in SEEDS}}
    res = os.path.join(a.root, 'anomaly_detection', 'results')
    CMP = {'S1 pop LIF (나) - Spikformer(DE)': (BASE, SF), 'S2 pop LIF (나) + aux - Spikformer(DE)': (AUX, SF)}
    DEC = {k: {m: compare(M[x], M[y], m) for m, _ in METRICS} for k, (x, y) in CMP.items()}
    L = [f'# AD: Spikformer(DE) (PE off; suite {SE}, code {sha}) vs pop LIF (나) / + aux (suite {SA.SUITE}, code {sha_old})', '',
         'SMD / MSL / SMAP / PSM x seeds 42 / 7 / 2026, the 12-02 AD protocol (10 epochs, patience 3, NSMT AD hyperparameters). '
         'Values in %; per cell: mean of 3 seeds (42 / 7 / 2026).', '',
         f"Reproduction gate: PASS ({gate['cell']} rerun with the new code: {gate['fields_compared']} fields identical to the stored run).", '']
    R = json.load(open(os.path.join(res, 'flif-v1-ad-random.json'))) if os.path.exists(os.path.join(res, 'flif-v1-ad-random.json')) else None
    D = json.load(open(os.path.join(res, 'flif-v1-ad-dnnref.json'))) if os.path.exists(os.path.join(res, 'flif-v1-ad-dnnref.json')) else None
    for metric, title in METRICS:
        L += [f'## {title}', '', '| model | ' + ' | '.join(DSS) + ' | 4-dataset mean |', '|---|' + '---|' * 5]
        for c in (SF, BASE, AUX):
            cells = []
            for ds in DSS:
                xs = [M[c][(ds, s)][metric] for s in SEEDS]
                cells.append(f"{f4(st.mean(xs))} ({' / '.join(f4(x) for x in xs)})")
            L.append(f'| {NAMES[c]} | ' + ' | '.join(cells) + f" | {f4(st.mean(M[c][(ds, s)][metric] for ds in DSS for s in SEEDS))} |")
        if R is not None and metric in R[DSS[0]]:
            L.append('| uniform random scores (5 draws) | ' + ' | '.join(f4(R[ds][metric]['mean']) for ds in DSS)
                     + f" | {f4(st.mean(R[ds][metric]['mean'] for ds in DSS))} |")
        if D is not None and metric == 'pa_f1':
            for n, row in D['rows'].items():
                if n.startswith('NSMT'):
                    continue
                L.append(f'| {n} (published) | ' + ' | '.join(f'{row[ds]:.2f}' for ds in DSS) + f' | {st.mean(row[ds] for ds in DSS):.2f} |')
        L.append('')
    L += ['## verdicts (12 pairs; pre-registered; d = ours - Spikformer(DE))', '',
          '| comparison | metric | mean d (%p) | pairs d > 0 / d < 0 | clear difference | energy ours / SF(DE) | bar (+0.1 %p, <= 1.5x) | '
          + ' | '.join(f'{ds} d' for ds in DSS) + ' |', '|---|---|---|---|---|---|---|' + '---|' * 4]
    for k, dm in DEC.items():
        for m, r in dm.items():
            tag = '' if m in ('aucpr', 'pa_f1') else ' (report only)'
            L.append(f"| {k} | {m}{tag} | {100 * r['mean_d']:+.2f} | {r['pos']} / {r['neg']} | {r['verdict']} | {r['energy_x']:.3f}x | "
                     f"{r['bar']} | " + ' | '.join(f"{100 * r['per_dataset'][ds]:+.2f}" for ds in DSS) + ' |')
    L += ['', '## per run: energy, epochs, time', '', '| dataset | model | seed | syn energy uJ | best epoch / run | val MSE best | time s |',
          '|---|---|---|---|---|---|---|']
    for ds in DSS:
        for c in (SF, BASE, AUX):
            for s in SEEDS:
                g = M[c][(ds, s)]
                L.append(f"| {ds} | {NAMES[c]} | {s} | {g['syn_energy_uJ']:.3f} | {int(g['best_epoch'])} / {int(g['epochs_run'])} | "
                         f"{g['val_mse_best']:.6f} | {int(g['time_s'])} |")
    L += ['', '## energy (mean of 3 seeds, uJ)', '', '| model | ' + ' | '.join(DSS) + ' | mean |', '|---|' + '---|' * 5]
    for c in (SF, BASE, AUX):
        L.append(f'| {NAMES[c]} | ' + ' | '.join(f"{st.mean(M[c][(ds, s)]['syn_energy_uJ'] for s in SEEDS):.2f}" for ds in DSS)
                 + f" | {st.mean(M[c][(ds, s)]['syn_energy_uJ'] for ds in DSS for s in SEEDS):.2f} |")
    PIL = {}
    L += ['', f'## epoch-cap pilot (suite {SEP}): SMD, cap 100 (patience 3) vs cap 10; report only', '',
          '| model | metric | cap 10 (42 / 7 / 2026) | cap 100 (42 / 7 / 2026) | mean d (%p) | seeds d > 0 / < 0 | reading |', '|---|---|---|---|---|---|---|']
    for c in (BASE, AUX, SF):
        PIL[c] = {}
        for m in ('aucpr', 'pa_f1', 'aucroc', 'raw_f1'):
            x10 = [M[c][('SMD', s)][m] for s in SEEDS]
            x100 = [P[(c, s)][m] for s in SEEDS]
            r = pilot_reading([b - a_ for a_, b in zip(x10, x100)])
            if m not in ('aucpr', 'pa_f1'):
                r['reading'] = r['reading'] + ' (report only)'
            PIL[c][m] = r
            L.append(f"| {NAMES[c]} | {m} | {f4(st.mean(x10))} ({' / '.join(f4(v) for v in x10)}) | {f4(st.mean(x100))} ({' / '.join(f4(v) for v in x100)}) | "
                     f"{100 * r['mean_d']:+.2f} | {r['pos']} / {r['neg']} | {r['reading']} |")
    L += ['', '| model | seed | cap 10: best epoch / run, val MSE | cap 100: best epoch / run, val MSE | energy uJ cap 10 / 100 | time s cap 100 |',
          '|---|---|---|---|---|---|']
    for c in (BASE, AUX, SF):
        for s in SEEDS:
            g, h = M[c][('SMD', s)], P[(c, s)]
            L.append(f"| {NAMES[c]} | {s} | {int(g['best_epoch'])} / {int(g['epochs_run'])}, {g['val_mse_best']:.6f} | {int(h['best_epoch'])} / "
                     f"{int(h['epochs_run'])}, {h['val_mse_best']:.6f} | {g['syn_energy_uJ']:.2f} / {h['syn_energy_uJ']:.2f} | {int(h['time_s'])} |")
    L += ['', '| at cap 100 (SMD, 3 pairs) | metric | mean d (%p) | seeds d > 0 / < 0 |', '|---|---|---|---|']
    for c in (BASE, AUX):
        for m in ('aucpr', 'pa_f1'):
            d = [P[(c, s)][m] - P[(SF, s)][m] for s in SEEDS]
            L.append(f"| {NAMES[c]} - {NAMES[SF]} | {m} | {100 * st.mean(d):+.2f} | {sum(x > 0 for x in d)} / {sum(x < 0 for x in d)} |")
    if D is not None:
        L += ['', f"Published PA-F1 source: {D.get('source', '')}"]
    os.makedirs(res, exist_ok=True)
    open(os.path.join(res, 'flif-v1-adsf-summary.md'), 'w').write('\n'.join(L) + '\n')
    json.dump(dict(sha_sfde=sha, sha_stored=sha_old, gate=gate, decisions=DEC, pilot=PIL), open(os.path.join(res, 'flif-v1-adsf-decision.json'), 'w'), indent=1)
    print('\n'.join(L))


if __name__ == '__main__':
    main()
