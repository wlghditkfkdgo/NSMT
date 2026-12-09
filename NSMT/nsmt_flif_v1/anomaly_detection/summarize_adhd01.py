"""MODI 2026-12-08 (AD recipe test; user 12-08 "2. ETT에서 정한 recipe을 적용하고 성능 변화를 지켜보자", choices 19:10 "(나)" = NSMT's
epoch caps with validation early stopping, "(A)" = after the ETT hd01 pool; pre-registered in docs/MODI_PROJECT_LOG.md): summary and
pre-registered verdicts of the ETT main recipe (head weight decay 10 + head dropout 0.1, end-to-end) on pop LIF (나) (rd_pop_lif_memd)
for reconstruction anomaly detection, SMD / MSL / SMAP / PSM x seeds 42 / 7 / 2026, at NSMT's own epoch caps (SMD / MSL / PSM 100,
SMAP 50; patience 3 on the validation MSE; the best-validation weights are tested).

Suites (anomaly_detection/results/<suite>/raw.txt):
  flif-v1-ad-hd01         recipe: HWD=10 DROP=0.1, 12 rows (4 datasets x 3 seeds), new code sha
  flif-v1-ad-nsmtcap      no recipe at NSMT caps: MSL / SMAP / PSM x 3 seeds = 9 rows, new code sha
  flif-v1-ad-ep100        stored 12-03 epoch-cap pilot: its 3 rd_pop_lif_memd SMD rows (cap 100) = the no-recipe SMD rows (reused)
  flif-v1-ad-hd01-repro   reproduction gate: rd_pop_lif_memd SMD seed 42 at the 12-02 protocol (cap 10), new code sha
  flif-v1-ad              stored 12-02 pop LIF (나) rows at cap 10 (summarize_ad.load: every check of that summary); report only
  flif-v1-ad-sfde         stored Spikformer(DE) rows at cap 10 (summarize_adsf.load_sf); report only

Fail-closed loading (any failure stops before a number is written):
  every suite: no SKIP line; rd_pop_lif_memd rows only (flif-v1-ad-ep100: its rd_pop_lif_memd rows); each (dataset, seed) exactly once
  and the full grid; one code sha per suite; flif-v1-ad-hd01, -nsmtcap and -repro share one sha; epochs = the cap of the dataset (repro:
  10), patience 3, reliance 1, pe 0, wdx 1, anomaly ratio and token count as the runner (SMD 0.5 / 25, MSL 1 / 16, SMAP 1 / 25, PSM 1 /
  12), check=ok; every metric used finite; recipe rows carry hwd=10 and hdrop=0.1, every other row carries neither.
  reproduction gate: every field the repro row shares with the stored flif-v1-ad row of the same cell is the same string, except time_s /
  sha / dir (the modified train_ad.py / run_ad_dual.sh leave the default path unchanged). --gate-only checks the gate and stops.
  Run folders (gate and every row of the new / reused suites): absolute normalised path inside <suite>/<ds>/, runner tag
  <cond>_ep<E>_pt3[_hwd10_hdrop0.1]+seed<s>+, config suffix _wdx[_hwd10], present on disk; otherwise STOP.
  Folder identity (12-09, audit NF-008-ADHD01-GATE-DIR, after the pool): no run folder is or passes through a symbolic link; the
  reproduction folder and the stored flif-v1-ad SMD 42 folder are different folders on disk; the reproduction folder and all 24 H1
  folders are pairwise different folders on disk (device, inode); otherwise STOP.
Verdicts (pairs = 4 datasets x 3 seeds = 12, d = A - B per pair; both readings are always reported):
  H1 (pre-registered, the question): recipe - no recipe, both at NSMT caps. Metrics AUC-PR (main, threshold-free) and point-adjusted F1
     (PA-F1, NSMT Table 9 metric): "better" if mean d >= +0.01 and d > 0 in >= 8 / 12 pairs, "worse" if mean d <= -0.01 and d < 0 in
     >= 8 / 12, else "no clear difference" (the 12-02 A1 rule); bar: mean d >= 0.001 and energy (syn_energy_uJ, mean of the 12 runs)
     <= 1.5x. AUC-ROC and raw F1: the same numbers, report only. Per dataset: mean d over 3 seeds, report only.
  H2 (report only): no recipe, NSMT caps - cap 10 (the cap effect; the same rule's numbers).
  H3 (report only): recipe at NSMT caps - no recipe at cap 10 (the stored 12-02 row; total change).
  Also reported: runs stopped early (epochs_run < cap) vs at the cap, best epochs, energy, time; Spikformer(DE) at cap 10, uniform random
  scores and published DNN PA-F1 as reference rows (different caps / pipelines: not compared by a rule).
usage (anomaly_detection folder): python summarize_adhd01.py [--root <nsmt_flif_v1 folder>] [--gate-only]
"""
import argparse
import json
import math
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_ad as SA     # noqa: E402
import summarize_adsf as SFS  # noqa: E402

HD, NC, EP, RP = 'flif-v1-ad-hd01', 'flif-v1-ad-nsmtcap', 'flif-v1-ad-ep100', 'flif-v1-ad-hd01-repro'
DSS, SEEDS, BASE = SA.DSS, SA.SEEDS, SA.BASE
CAP = {'SMD': '100', 'MSL': '100', 'SMAP': '50', 'PSM': '100'}
NUM = SA.NUM
METRICS = (('aucpr', 'AUC-PR (main, threshold-free)'), ('pa_f1', 'point-adjusted F1 (NSMT Table 9 metric)'), ('aucroc', 'AUC-ROC'),
           ('raw_f1', 'raw F1 (no point adjustment)'))
stop = SA.stop


def raw(root, suite):
    p = os.path.join(root, 'anomaly_detection', 'results', suite, 'raw.txt')
    if not os.path.exists(p):
        stop(f'{p} missing')
    L = open(p).read().splitlines()
    for ln in L:
        if ln.startswith('SKIP'):
            stop(f'{suite}: SKIP line: {ln.strip()[:120]}')
    return [SA.kv(ln) for ln in L if ln.startswith('RESULT')]


def check(d, suite, k, epochs, recipe):
    want = dict(cond=BASE, epochs=epochs, patience='3', reliance='1', pe='0', wdx='1', ar=SA.AR[k[0]], tokens=SA.TOKENS[k[0]], check='ok')
    bad = {f: d.get(f) for f, v in want.items() if d.get(f) != v}
    if bad:
        stop(f'{suite} {k}: {bad}')
    if recipe and (d.get('hwd') != '10' or d.get('hdrop') != '0.1'):
        stop(f'{suite} {k}: recipe row without hwd=10 / hdrop=0.1 ({d.get("hwd")}, {d.get("hdrop")})')
    if not recipe and ('hwd' in d or 'hdrop' in d):
        stop(f'{suite} {k}: row without the recipe carries hwd / hdrop')
    for f in NUM:
        try:
            x = float(d[f])
        except (KeyError, ValueError):
            stop(f'{suite} {k}: {f} missing or not a number ({d.get(f)})')
        if not math.isfinite(x):
            stop(f'{suite} {k}: {f} not finite')
        d[f] = x
    return d


def folder(d, suite, k, epochs, recipe):
    # MODI 2026-12-08 23:4x: the same class of gap as audit NF-006-HDROP-GATE-DIR (ETT summarize_hd01.py): every run folder must be an
    # absolute normalised path inside <suite>/<ds>/, carry the runner tag <cond>_ep<E>_pt3[_hwd10_hdrop0.1]+seed<s>+ and the config
    # suffix _wdx[_hwd10] (head wd reached the config), and exist on disk (so this needs the local log folder).
    p = d.get('dir', '')
    tg = f'{BASE}_ep{epochs}_pt3' + ('_hwd10_hdrop0.1' if recipe else '')
    end = '_wdx_hwd10' if recipe else '_wdx'
    if not (os.path.isabs(p) and os.path.normpath(p) == p):
        stop(f'{suite} {k}: run folder is not an absolute normalised path: {p}')
    if (f'/log/{suite}/{k[0]}/' not in p or f'+{tg}+seed{k[1]}+' not in p or not os.path.basename(p).startswith(f'seed{k[1]}_')
            or not p.endswith(end)):
        stop(f'{suite} {k}: run folder outside {suite}/{k[0]} or without the tag {tg}+seed{k[1]} / end {end}: {p}')
    if not os.path.isdir(p):
        stop(f'{suite} {k}: run folder missing on disk: {p}')
    if os.path.realpath(p) != p:      # MODI 2026-12-09 (audit NF-008-ADHD01-GATE-DIR)
        stop(f'{suite} {k}: run folder is or passes through a symbolic link: {p} -> {os.path.realpath(p)}')


def distinct(items, what):
    # MODI 2026-12-09 (audit NF-008-ADHD01-GATE-DIR, after the pool): a name check cannot tell an alias of the stored folder from a
    # new run. Every folder named here must exist, contain no symbolic link (realpath = the path) and be a different folder on disk
    # (device, inode) from every other one.
    seen = {}
    for name, p in items:
        if not os.path.isdir(p):
            stop(f'{what}: {name} run folder missing on disk: {p}')
        if os.path.realpath(p) != p:
            stop(f'{what}: {name} run folder is or passes through a symbolic link: {p} -> {os.path.realpath(p)}')
        s = os.stat(p)
        if (s.st_dev, s.st_ino) in seen:
            stop(f'{what}: {name} is the same folder on disk as {seen[(s.st_dev, s.st_ino)]}: {p}')
        seen[(s.st_dev, s.st_ino)] = name


def load(root, suite, dss, recipe, only_base=False):
    G, shas = {}, set()
    for d in raw(root, suite):
        if only_base and d.get('cond') != BASE:
            continue
        k = (d.get('ds'), d.get('seed'))
        if k[0] not in dss or k[1] not in SEEDS:
            stop(f'{suite}: unexpected row {(d.get("ds"), d.get("cond"), d.get("seed"))}')
        if k in G:
            stop(f'{suite}: duplicate row {k}')
        G[k] = check(d, suite, k, CAP[k[0]], recipe)
        folder(d, suite, k, CAP[k[0]], recipe)
        shas.add(d.get('sha'))
    want = {(ds, s) for ds in dss for s in SEEDS}
    if set(G) != want:
        stop(f'{suite}: {len(G)} rows, missing {sorted(want - set(G))[:4]}')
    if len(shas) != 1:
        stop(f'{suite}: code shas {sorted(shas)}')
    return G, shas.pop()


def gate(root):
    rows = raw(root, RP)
    if len(rows) != 1:
        stop(f'{RP}: {len(rows)} rows (want 1)')
    d = rows[0]
    if (d.get('ds'), d.get('cond'), d.get('seed')) != ('SMD', BASE, '42'):
        stop(f'{RP}: unexpected row {(d.get("ds"), d.get("cond"), d.get("seed"))}')
    if 'hwd' in d or 'hdrop' in d or d.get('epochs') != '10':
        stop(f'{RP}: not the 12-02 protocol (epochs {d.get("epochs")}, hwd {d.get("hwd")}, hdrop {d.get("hdrop")})')
    ref = [e for e in raw(root, SA.SUITE) if (e.get('ds'), e.get('cond'), e.get('seed')) == ('SMD', BASE, '42')]
    if len(ref) != 1:
        stop(f'{SA.SUITE}: {len(ref)} stored rows for SMD {BASE} 42')
    ref = ref[0]
    keys = (set(d) | set(ref)) - {'time_s', 'sha', 'dir'}
    diff = {k: (ref.get(k), d.get(k)) for k in sorted(keys) if ref.get(k) != d.get(k)}
    if diff:
        stop(f'reproduction gate: {len(diff)} fields differ from the stored run, e.g. {dict(list(diff.items())[:4])}')
    folder(d, RP, ('SMD', '42'), '10', False)
    distinct([('reproduction', d['dir']), (f'stored {SA.SUITE}', ref.get('dir', ''))], 'reproduction gate')
    return dict(cell='SMD rd_pop_lif_memd seed 42 (cap 10)', fields_compared=len(keys), stored_sha=ref.get('sha'), new_sha=d.get('sha'))


def compare(A, B, metric):
    d = [A[(ds, s)][metric] - B[(ds, s)][metric] for ds in DSS for s in SEEDS]
    m = st.mean(d)
    pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
    v = 'better' if m >= 0.01 and pos >= 8 else 'worse' if m <= -0.01 and neg >= 8 else 'no clear difference'
    ea = st.mean(A[(ds, s)]['syn_energy_uJ'] for ds in DSS for s in SEEDS)
    eb = st.mean(B[(ds, s)]['syn_energy_uJ'] for ds in DSS for s in SEEDS)
    return dict(metric=metric, mean_d=m, pos=pos, neg=neg, verdict=v, energy_x=ea / eb,
                bar='pass' if m >= 0.001 and ea / eb <= 1.5 else 'below',
                per_dataset={ds: st.mean(A[(ds, s)][metric] - B[(ds, s)][metric] for s in SEEDS) for ds in DSS})


def f4(x):
    return f'{100 * x:.2f}'


def build(root):
    g = gate(root)
    R, sha = load(root, HD, DSS, True)
    N3, sha_n = load(root, NC, ('MSL', 'SMAP', 'PSM'), False)
    E1, sha_e = load(root, EP, ('SMD',), False, only_base=True)
    if not (sha == sha_n == g['new_sha']):
        stop(f'code shas differ: {HD} {sha}, {NC} {sha_n}, {RP} {g["new_sha"]}')
    N = {**N3, **E1}
    distinct([('reproduction', raw(root, RP)[0]['dir'])] + [(f'{su} {k}', X[k]['dir']) for su, X in ((HD, R), (NC, N3), (EP, E1))
                                                                  for k in sorted(X)], 'run folders')
    G10, sha10 = SA.load(root)
    B10 = {(ds, s): G10[(ds, BASE, s)] for ds in DSS for s in SEEDS}
    S10, sha_sf = SFS.load_sf(root)
    M = {'rec': R, 'cap': N, 'b10': B10, 'sf10': S10}
    DEC = {'H1 recipe - no recipe (NSMT caps)': {m: compare(R, N, m) for m, _ in METRICS},
           'H2 no recipe: NSMT caps - cap 10 (report only)': {m: compare(N, B10, m) for m, _ in METRICS},
           'H3 recipe (NSMT caps) - no recipe (cap 10) (report only)': {m: compare(R, B10, m) for m, _ in METRICS}}
    early = {k: sum(M[k][(ds, s)]['epochs_run'] < int(CAP[ds]) for ds in DSS for s in SEEDS) for k in ('rec', 'cap')}
    return dict(gate=g, sha=sha, sha_smd_nocap=sha_e, sha_cap10=sha10, sha_sfde=sha_sf, M=M, DEC=DEC, early=early)


def markdown(B, root):
    M, DEC = B['M'], B['DEC']
    res = os.path.join(root, 'anomaly_detection', 'results')
    NAMES = {'rec': 'pop LIF (나) + recipe (head wd 10, dropout 0.1), NSMT caps', 'cap': 'pop LIF (나), NSMT caps',
             'b10': 'pop LIF (나), cap 10 (12-02, stored)', 'sf10': 'Spikformer(DE) (PE off), cap 10 (12-03, stored; reference)'}
    g = B['gate']
    L = [f'# AD: ETT main recipe on pop LIF (나) at NSMT epoch caps (suites {HD} / {NC} code {B["sha"]}; SMD no recipe = {EP} code '
         f'{B["sha_smd_nocap"]})', '',
         'SMD / MSL / SMAP / PSM x seeds 42 / 7 / 2026; caps SMD / MSL / PSM 100, SMAP 50, patience 3 (validation MSE), best-validation '
         'weights tested. Values in %; per cell: mean of 3 seeds (42 / 7 / 2026).', '',
         f"Reproduction gate: PASS ({g['cell']} rerun with the new code: {g['fields_compared']} fields identical to the stored run, "
         f"stored sha {g['stored_sha']}).", '']
    Rr = os.path.join(res, 'flif-v1-ad-random.json'); Dd = os.path.join(res, 'flif-v1-ad-dnnref.json')
    R = json.load(open(Rr)) if os.path.exists(Rr) else None
    D = json.load(open(Dd)) if os.path.exists(Dd) else None
    for metric, title in METRICS:
        L += [f'## {title}', '', '| model | ' + ' | '.join(DSS) + ' | 4-dataset mean |', '|---|' + '---|' * 5]
        for c in ('rec', 'cap', 'b10', 'sf10'):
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
    L += ['## verdicts (12 pairs; H1 pre-registered; d = A - B)', '',
          '| comparison | metric | mean d (%p) | pairs d > 0 / d < 0 | clear difference | energy A / B | bar (+0.1 %p, <= 1.5x) | '
          + ' | '.join(f'{ds} d' for ds in DSS) + ' |', '|---|---|---|---|---|---|---|' + '---|' * 4]
    for k, dm in DEC.items():
        for m, r in dm.items():
            tag = '' if (m in ('aucpr', 'pa_f1') and k.startswith('H1')) else ' (report only)'
            L.append(f"| {k} | {m}{tag} | {100 * r['mean_d']:+.2f} | {r['pos']} / {r['neg']} | {r['verdict']} | {r['energy_x']:.3f}x | "
                     f"{r['bar']} | " + ' | '.join(f"{100 * r['per_dataset'][ds]:+.2f}" for ds in DSS) + ' |')
    L += ['', f"Runs stopped early (epochs run < cap): recipe {B['early']['rec']} / 12, no recipe {B['early']['cap']} / 12.", '',
          '## per run: epochs, validation MSE, energy, time', '',
          '| dataset | seed | cap | recipe: best epoch / run, val MSE | no recipe: best epoch / run, val MSE | cap 10: best / run | '
          'energy uJ recipe / no recipe | time s recipe / no recipe |', '|---|---|---|---|---|---|---|---|']
    for ds in DSS:
        for s in SEEDS:
            a, b, c = M['rec'][(ds, s)], M['cap'][(ds, s)], M['b10'][(ds, s)]
            L.append(f"| {ds} | {s} | {CAP[ds]} | {int(a['best_epoch'])} / {int(a['epochs_run'])}, {a['val_mse_best']:.6f} | "
                     f"{int(b['best_epoch'])} / {int(b['epochs_run'])}, {b['val_mse_best']:.6f} | {int(c['best_epoch'])} / {int(c['epochs_run'])} | "
                     f"{a['syn_energy_uJ']:.2f} / {b['syn_energy_uJ']:.2f} | {int(a['time_s'])} / {int(b['time_s'])} |")
    if D is not None:
        L += ['', f"Published PA-F1 source: {D.get('source', '')}"]
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.dirname(HERE))
    ap.add_argument('--gate-only', action='store_true')
    a = ap.parse_args()
    if a.gate_only:
        g = gate(a.root)
        print(f"GATE PASS: {g['cell']}, {g['fields_compared']} fields identical (stored sha {g['stored_sha']}, new sha {g['new_sha']})")
        return
    B = build(a.root)
    L = markdown(B, a.root)
    res = os.path.join(a.root, 'anomaly_detection', 'results')
    open(os.path.join(res, 'flif-v1-ad-hd01-summary.md'), 'w').write('\n'.join(L) + '\n')
    js = dict(gate=B['gate'], sha=B['sha'], sha_smd_nocap=B['sha_smd_nocap'], sha_cap10=B['sha_cap10'], sha_sfde=B['sha_sfde'],
              decisions=B['DEC'], early=B['early'],
              cells={c: {f'{ds} {s}': {m: B['M'][c][(ds, s)][m] for m in ('aucpr', 'pa_f1', 'aucroc', 'raw_f1', 'syn_energy_uJ', 'best_epoch',
                                                                           'epochs_run', 'val_mse_best')} for ds in DSS for s in SEEDS}
                     for c in B['M']})
    json.dump(js, open(os.path.join(res, 'flif-v1-ad-hd01-decision.json'), 'w'), indent=1)
    print('\n'.join(L))


if __name__ == '__main__':
    main()
