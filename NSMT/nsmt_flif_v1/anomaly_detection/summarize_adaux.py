"""MODI 2026-12-09 (user request 12-09 "2. head wd 10 + head dropout 0.1 을 [pop LIF (나) + aux]에 적용하고 NSMT 상한으로 AD를 측정해줘.
주요 데이터셋 두 개만 골라서 실험을 진행하고 결과를 비교해줘."; pre-registered in docs/MODI_PROJECT_LOG.md): summary and pre-registered
verdicts of the ETT main recipe (head weight decay 10 + head dropout 0.1, end-to-end) on pop LIF (나) + aux (rd_pop_lif_memd_acc: the
accumulation aux, --aux_past rand --past_aux_w 0.1) for reconstruction anomaly detection on SMD and PSM x seeds 42 / 7 / 2026, at NSMT's
epoch cap 100 (patience 3 on the validation MSE; the best-validation weights are tested).

Suites (anomaly_detection/results/<suite>/raw.txt):
  flif-v1-ad-auxhd01     aux + recipe (HWD=10 DROP=0.1), SMD / PSM x 3 seeds = 6 rows, new code sha
  flif-v1-ad-auxcap      aux, no recipe, PSM x 3 seeds = 3 rows, new code sha (SMD aux no recipe at cap 100 = the stored
                         flif-v1-ad-ep100 rd_pop_lif_memd_acc rows, reused)
  flif-v1-ad-aux-repro   reproduction gate: rd_pop_lif_memd_acc SMD seed 42 at the 12-02 protocol (cap 10, no recipe) vs the stored
                         flif-v1-ad row; every shared field the same string except time_s / sha / dir. --gate-only checks it and stops.
  stored, loaded with every check of summarize_adhd01.py: flif-v1-ad-hd01 (pop LIF (나) + recipe), flif-v1-ad-nsmtcap (pop LIF (나) PSM,
  no recipe), flif-v1-ad-ep100 (pop LIF (나) SMD, no recipe); flif-v1-ad (both models at cap 10; report only).
Fail-closed loading of the aux rows (any failure stops before a number is written): no SKIP line; cond rd_pop_lif_memd_acc only
(flif-v1-ad-ep100: its aux rows); each (dataset, seed) exactly once and the full grid; one code sha per suite; the two new suites and the
gate share one sha; epochs = 100 (gate 10), patience 3, reliance 1, pe 0, wdx 1, anomaly ratio and token count as the runner (SMD 0.5 /
25, PSM 1 / 12), check=ok; every metric used finite; recipe rows carry hwd=10 and hdrop=0.1, every other row carries neither. Run
folders: absolute normalised path inside <suite>/<ds>/, runner tag rd_pop_lif_memd_acc_ep<E>_pt3[_hwd10_hdrop0.1]+seed<s>+, config
suffix _aprand_wdx[_hwd10], present on disk, no symbolic link; the gate folder and every folder of the compared rows (aux and pop LIF
(나), SMD / PSM, NSMT cap) are pairwise different folders on disk (device, inode). Otherwise STOP.
Verdicts (pairs = 2 datasets x 3 seeds = 6, d = A - B per pair; both readings are always reported):
  K1 (pre-registered, the question): aux + recipe - aux, both at cap 100. AUC-PR (main) and PA-F1: "better" if mean d >= +0.01 and d > 0
     in >= 4 / 6 pairs, "worse" the mirror, else "no clear difference" (the 12-02 A1 rule, 8 / 12 scaled to 4 / 6); bar: mean d >= 0.001
     and energy (syn_energy_uJ, mean of the 6 runs) <= 1.5x. AUC-ROC / raw F1: report only.
  K2 (report): aux + recipe - pop LIF (나) + recipe.   K3 (report): aux - pop LIF (나), both without the recipe.
  K4 (report): aux + recipe - pop LIF (나) without the recipe (the current AD row at NSMT caps).
  K0 (report): pop LIF (나) + recipe - pop LIF (나) on SMD / PSM only (the 12-09 H1 restricted to these two datasets).
  Also reported: test-time Neocortex variants (drop in AUC-PR), runs stopped early, best epochs, validation MSE, energy, firing, time.
usage (anomaly_detection folder): python summarize_adaux.py [--root <nsmt_flif_v1 folder>] [--gate-only]
  -> results/flif-v1-ad-aux-summary.md, results/flif-v1-ad-aux-decision.json
"""
import argparse
import json
import math
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_ad as SA        # noqa: E402
import summarize_adhd01 as H     # noqa: E402

XR, XC, RP = 'flif-v1-ad-auxhd01', 'flif-v1-ad-auxcap', 'flif-v1-ad-aux-repro'
DS2, SEEDS, BASE, AUX = ('SMD', 'PSM'), SA.SEEDS, SA.BASE, SA.AUX
K6 = [(ds, s) for ds in DS2 for s in SEEDS]
METRICS = H.METRICS
stop = SA.stop


def check(d, suite, k, epochs, recipe):
    want = dict(cond=AUX, epochs=epochs, patience='3', reliance='1', pe='0', wdx='1', ar=SA.AR[k[0]], tokens=SA.TOKENS[k[0]], check='ok')
    bad = {f: d.get(f) for f, v in want.items() if d.get(f) != v}
    if bad:
        stop(f'{suite} {k}: {bad}')
    if recipe and (d.get('hwd') != '10' or d.get('hdrop') != '0.1'):
        stop(f'{suite} {k}: recipe row without hwd=10 / hdrop=0.1 ({d.get("hwd")}, {d.get("hdrop")})')
    if not recipe and ('hwd' in d or 'hdrop' in d):
        stop(f'{suite} {k}: row without the recipe carries hwd / hdrop')
    for f in SA.NUM:
        try:
            x = float(d[f])
        except (KeyError, ValueError):
            stop(f'{suite} {k}: {f} missing or not a number ({d.get(f)})')
        if not math.isfinite(x):
            stop(f'{suite} {k}: {f} not finite')
        d[f] = x
    return d


def folder(d, suite, k, epochs, recipe):
    p = d.get('dir', '')
    tg = f'{AUX}_ep{epochs}_pt3' + ('_hwd10_hdrop0.1' if recipe else '')
    end = '_aprand_wdx' + ('_hwd10' if recipe else '')
    if not (os.path.isabs(p) and os.path.normpath(p) == p):
        stop(f'{suite} {k}: run folder is not an absolute normalised path: {p}')
    if (f'/log/{suite}/{k[0]}/' not in p or f'+{tg}+seed{k[1]}+' not in p or not os.path.basename(p).startswith(f'seed{k[1]}_')
            or not p.endswith(end)):
        stop(f'{suite} {k}: run folder outside {suite}/{k[0]} or without the tag {tg}+seed{k[1]} / end {end}: {p}')
    if not os.path.isdir(p):
        stop(f'{suite} {k}: run folder missing on disk: {p}')
    if os.path.realpath(p) != p:
        stop(f'{suite} {k}: run folder is or passes through a symbolic link: {p} -> {os.path.realpath(p)}')


def load_aux(root, suite, dss, recipe, epochs='100', only_aux=False):
    G, shas = {}, set()
    for d in H.raw(root, suite):
        if only_aux and d.get('cond') != AUX:
            continue
        k = (d.get('ds'), d.get('seed'))
        if k[0] not in dss or k[1] not in SEEDS or d.get('cond') != AUX:
            stop(f'{suite}: unexpected row {(d.get("ds"), d.get("cond"), d.get("seed"))}')
        if k in G:
            stop(f'{suite}: duplicate row {k}')
        G[k] = check(d, suite, k, epochs, recipe)
        folder(d, suite, k, epochs, recipe)
        shas.add(d.get('sha'))
    want = {(ds, s) for ds in dss for s in SEEDS}
    if set(G) != want:
        stop(f'{suite}: {len(G)} rows, missing {sorted(want - set(G))[:4]}')
    if len(shas) != 1:
        stop(f'{suite}: code shas {sorted(shas)}')
    return G, shas.pop()


def gate(root):
    rows = H.raw(root, RP)
    if len(rows) != 1:
        stop(f'{RP}: {len(rows)} rows (want 1)')
    d = rows[0]
    if (d.get('ds'), d.get('cond'), d.get('seed')) != ('SMD', AUX, '42'):
        stop(f'{RP}: unexpected row {(d.get("ds"), d.get("cond"), d.get("seed"))}')
    if 'hwd' in d or 'hdrop' in d or d.get('epochs') != '10':
        stop(f'{RP}: not the 12-02 protocol (epochs {d.get("epochs")}, hwd {d.get("hwd")}, hdrop {d.get("hdrop")})')
    ref = [e for e in H.raw(root, SA.SUITE) if (e.get('ds'), e.get('cond'), e.get('seed')) == ('SMD', AUX, '42')]
    if len(ref) != 1:
        stop(f'{SA.SUITE}: {len(ref)} stored rows for SMD {AUX} 42')
    ref = ref[0]
    keys = (set(d) | set(ref)) - {'time_s', 'sha', 'dir'}
    diff = {k: (ref.get(k), d.get(k)) for k in sorted(keys) if ref.get(k) != d.get(k)}
    if diff:
        stop(f'reproduction gate: {len(diff)} fields differ from the stored run, e.g. {dict(list(diff.items())[:4])}')
    folder(d, RP, ('SMD', '42'), '10', False)
    H.distinct([('reproduction', d['dir']), (f'stored {SA.SUITE}', ref.get('dir', ''))], 'reproduction gate')
    return dict(cell=f'SMD {AUX} seed 42 (cap 10)', fields_compared=len(keys), stored_sha=ref.get('sha'), new_sha=d.get('sha'),
                dir=d['dir'])


def compare(A, B, metric):
    d = [A[k][metric] - B[k][metric] for k in K6]
    m = st.mean(d)
    pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
    v = 'better' if m >= 0.01 and pos >= 4 else 'worse' if m <= -0.01 and neg >= 4 else 'no clear difference'
    ea, eb = st.mean(A[k]['syn_energy_uJ'] for k in K6), st.mean(B[k]['syn_energy_uJ'] for k in K6)
    return dict(metric=metric, mean_d=m, pos=pos, neg=neg, verdict=v, energy_x=ea / eb, bar='pass' if m >= 0.001 and ea / eb <= 1.5 else 'below',
                per_dataset={ds: st.mean(A[(ds, s)][metric] - B[(ds, s)][metric] for s in SEEDS) for ds in DS2})


def build(root):
    g = gate(root)
    XRr, sha_r = load_aux(root, XR, DS2, True)
    XCp, sha_c = load_aux(root, XC, ('PSM',), False)
    XCs, sha_e = load_aux(root, H.EP, ('SMD',), False, only_aux=True)
    if not (sha_r == sha_c == g['new_sha']):
        stop(f'code shas differ: {XR} {sha_r}, {XC} {sha_c}, {RP} {g["new_sha"]}')
    XN = {**XCs, **XCp}
    PR, sha_pr = H.load(root, H.HD, H.DSS, True)
    PN3, sha_pn = H.load(root, H.NC, ('MSL', 'SMAP', 'PSM'), False)
    PE1, sha_pe = H.load(root, H.EP, ('SMD',), False, only_base=True)
    PN = {**PN3, **PE1}
    M = {'auxrec': XRr, 'aux': XN, 'poprec': {k: PR[k] for k in K6}, 'pop': {k: PN[k] for k in K6}}
    H.distinct([('reproduction', g['dir'])] + [(f'{c} {k}', M[c][k]['dir']) for c in M for k in K6], 'run folders')
    G10, sha10 = SA.load(root)
    M['aux10'] = {k: G10[(k[0], AUX, k[1])] for k in K6}
    M['pop10'] = {k: G10[(k[0], BASE, k[1])] for k in K6}
    DEC = {'K1 aux + recipe - aux (cap 100)': {m: compare(M['auxrec'], M['aux'], m) for m, _ in METRICS},
           'K2 aux + recipe - pop LIF (나) + recipe (report only)': {m: compare(M['auxrec'], M['poprec'], m) for m, _ in METRICS},
           'K3 aux - pop LIF (나), no recipe (report only)': {m: compare(M['aux'], M['pop'], m) for m, _ in METRICS},
           'K4 aux + recipe - pop LIF (나) no recipe (report only)': {m: compare(M['auxrec'], M['pop'], m) for m, _ in METRICS},
           'K0 pop LIF (나) + recipe - pop LIF (나) (report only)': {m: compare(M['poprec'], M['pop'], m) for m, _ in METRICS}}
    REL = {c: {v: dict(mean_drop=st.mean(M[c][k]['aucpr'] - M[c][k][f'{v}_aucpr'] for k in K6),
                       pos=sum(M[c][k]['aucpr'] - M[c][k][f'{v}_aucpr'] > 0 for k in K6)) for v in SA.VARS} for c in ('auxrec', 'aux', 'poprec', 'pop')}
    early = {c: sum(M[c][k]['epochs_run'] < 100 for k in K6) for c in ('auxrec', 'aux', 'poprec', 'pop')}
    for dm in DEC.values():
        for r in dm.values():
            for v in (r['mean_d'], r['energy_x'], *r['per_dataset'].values()):
                if not math.isfinite(v):
                    stop(f'non-finite verdict value {r}')
    return dict(gate=g, sha=sha_r, sha_aux_smd=sha_e, sha_pop=dict(rec=sha_pr, psm=sha_pn, smd=sha_pe), sha_cap10=sha10, M=M, DEC=DEC,
                REL=REL, early=early)


NAMES = {'auxrec': 'pop LIF (나) + aux + recipe (head wd 10, dropout 0.1), cap 100', 'aux': 'pop LIF (나) + aux, cap 100',
         'poprec': 'pop LIF (나) + recipe, cap 100 (12-09, stored)', 'pop': 'pop LIF (나), cap 100 (stored)',
         'aux10': 'pop LIF (나) + aux, cap 10 (12-02, stored; report)', 'pop10': 'pop LIF (나), cap 10 (12-02, stored; report)'}


def f2(x):
    return f'{100 * x:.2f}'


def markdown(B, root):
    M, DEC, g = B['M'], B['DEC'], B['gate']
    res = os.path.join(root, 'anomaly_detection', 'results')
    L = [f'# AD: ETT main recipe on pop LIF (나) + aux at NSMT epoch cap 100, SMD / PSM (suites {XR} / {XC} code {B["sha"]})', '',
         'Seeds 42 / 7 / 2026; cap 100, patience 3 (validation MSE), best-validation weights tested. Values in %; per cell: mean of 3 '
         'seeds (42 / 7 / 2026).', '',
         f"Reproduction gate: PASS ({g['cell']} rerun with the new code: {g['fields_compared']} fields identical to the stored run, stored "
         f"sha {g['stored_sha']}).", '']
    Rr = os.path.join(res, 'flif-v1-ad-random.json')
    R = json.load(open(Rr)) if os.path.exists(Rr) else None
    for metric, title in METRICS:
        L += [f'## {title}', '', '| model | SMD | PSM | 2-dataset mean |', '|---|---|---|---|']
        for c in NAMES:
            cells = [f"{f2(st.mean(M[c][(ds, s)][metric] for s in SEEDS))} ({' / '.join(f2(M[c][(ds, s)][metric]) for s in SEEDS)})" for ds in DS2]
            L.append(f'| {NAMES[c]} | ' + ' | '.join(cells) + f' | {f2(st.mean(M[c][k][metric] for k in K6))} |')
        if R is not None and metric in R[DS2[0]]:
            L.append('| uniform random scores (5 draws) | ' + ' | '.join(f2(R[ds][metric]['mean']) for ds in DS2)
                     + f" | {f2(st.mean(R[ds][metric]['mean'] for ds in DS2))} |")
        L.append('')
    L += ['## verdicts (6 pairs; K1 pre-registered; d = A - B)', '',
          '| comparison | metric | mean d (%p) | pairs d > 0 / d < 0 | clear difference (need 4) | energy A / B | bar (+0.1 %p, <= 1.5x) | SMD d | PSM d |',
          '|---|---|---|---|---|---|---|---|---|']
    for k, dm in DEC.items():
        for m, r in dm.items():
            tag = '' if (m in ('aucpr', 'pa_f1') and k.startswith('K1')) else ' (report only)'
            L.append(f"| {k} | {m}{tag} | {100 * r['mean_d']:+.2f} | {r['pos']} / {r['neg']} | {r['verdict']} | {r['energy_x']:.3f}x | {r['bar']} | "
                     + ' | '.join(f"{100 * r['per_dataset'][ds]:+.2f}" for ds in DS2) + ' |')
    L += ['', '## test-time Neocortex variants (report only): AUC-PR drop = normal - variant (%p), runs with drop > 0 of 6', '',
          '| model | ' + ' | '.join(SA.VARS) + ' |', '|---|---|---|---|']
    for c, d in B['REL'].items():
        L.append(f'| {NAMES[c]} | ' + ' | '.join(f"{100 * d[v]['mean_drop']:+.3f} ({d[v]['pos']} / 6)" for v in SA.VARS) + ' |')
    L += ['', 'Runs stopped early (epochs run < 100): ' + ', '.join(f'{NAMES[c].rsplit(", cap", 1)[0]} {n} / 6' for c, n in B['early'].items()) + '.', '',
          '## per run: epochs, validation MSE, energy, firing, time', '',
          '| dataset | seed | aux + recipe: best / run, val MSE | aux: best / run, val MSE | energy uJ aux + recipe / aux / pop + recipe / pop | '
          'rho_neo / rho_hippo aux + recipe | rho_neo / rho_hippo aux | time s aux + recipe / aux |', '|---|---|---|---|---|---|---|---|']
    for ds, s in K6:
        a, b = M['auxrec'][(ds, s)], M['aux'][(ds, s)]
        L.append(f"| {ds} | {s} | {int(a['best_epoch'])} / {int(a['epochs_run'])}, {a['val_mse_best']:.6f} | {int(b['best_epoch'])} / "
                 f"{int(b['epochs_run'])}, {b['val_mse_best']:.6f} | {a['syn_energy_uJ']:.2f} / {b['syn_energy_uJ']:.2f} / "
                 f"{M['poprec'][(ds, s)]['syn_energy_uJ']:.2f} / {M['pop'][(ds, s)]['syn_energy_uJ']:.2f} | {a['rho_neo']:.4f} / {a['rho_hippo']:.4f} | "
                 f"{b['rho_neo']:.4f} / {b['rho_hippo']:.4f} | {int(a['time_s'])} / {int(b['time_s'])} |")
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
    open(os.path.join(res, 'flif-v1-ad-aux-summary.md'), 'w').write('\n'.join(L) + '\n')
    js = dict(gate=B['gate'], sha=B['sha'], sha_aux_smd=B['sha_aux_smd'], sha_pop=B['sha_pop'], sha_cap10=B['sha_cap10'], decisions=B['DEC'],
              reliance=B['REL'], early=B['early'],
              cells={c: {f'{ds} {s}': {m: B['M'][c][(ds, s)][m] for m in ('aucpr', 'pa_f1', 'aucroc', 'raw_f1', 'syn_energy_uJ', 'best_epoch',
                                                                           'epochs_run', 'val_mse_best', 'rho_neo', 'rho_hippo')} for ds, s in K6}
                     for c in B['M']})
    json.dump(js, open(os.path.join(res, 'flif-v1-ad-aux-decision.json'), 'w'), indent=1)
    print('\n'.join(L))


if __name__ == '__main__':
    main()
