"""MODI 2026-12-09 (user 12-09 "1. (a)로 진행하자" and "2. AD aux를 기존 NSMT 것으로 하는 것에 대해서: - 설계상 논리적으로 타당한지
검증해줘. - 발화가 어떻게 달라지는 지 실험을 통해 분석해줘."; pre-registered in docs/MODI_PROJECT_LOG.md). Two parts:
  --part sfde   Spikformer(DE) (spkall_lif, PE off) at NSMT's epoch caps (SMD / MSL / PSM 100, SMAP 50; patience 3 on the validation MSE;
                best-validation weights tested) and the verdict pop LIF (나) - Spikformer(DE), both at NSMT caps (the AD table row of
                option (a): NSMT lr, NSMT caps). -> results/flif-v1-ad-sfdecap-summary.md / -decision.json
  --part nsaux  pop LIF (나) + NSMT's own AD aux loss (rd_pop_lif_memd_nsaux: weak_decoder Linear(D -> P) on the Neocortex readout of
                token t reconstructs patch t of the window, or of its DCT low-pass when keep_ratio > 0; loss = task (1 - a) + aux a with
                NSMT's per-dataset a / keep_ratio: SMD 0.2 / 0, PSM 0.9 / 0.25) on SMD and PSM at cap 100, against pop LIF (나) without
                aux and pop LIF (나) + the accumulation aux (rd_pop_lif_memd_acc), both at cap 100: firing and accuracy.
                -> results/flif-v1-ad-nsaux-summary.md / -decision.json
  --gate-only   the two reproduction gates only (no files written).

Suites (anomaly_detection/results/<suite>/raw.txt):
  flif-v1-ad-nsaux-repro  gates (new code sha): rd_pop_lif_memd SMD 42 cap 10 vs stored flif-v1-ad; spkall_lif SMD 42 cap 10 vs stored
                          flif-v1-ad-sfde. Every field shared with the stored row is the same string except time_s / sha / dir.
  flif-v1-ad-sfdecap      spkall_lif, MSL / SMAP / PSM x 3 seeds = 9 rows, NSMT caps, new code sha
  flif-v1-ad-nsaux        rd_pop_lif_memd_nsaux, SMD / PSM x 3 seeds = 6 rows, cap 100, nsa / kr as NSMT, new code sha
  stored: flif-v1-ad-ep100 (12-03; SMD cap 100 rows of all three models, reused), flif-v1-ad-nsmtcap (pop LIF (나) MSL / SMAP / PSM at
  NSMT caps, 12-09), flif-v1-ad-auxcap (pop LIF (나) + accumulation aux, PSM cap 100, the other 12-09 pool; --part nsaux only),
  flif-v1-ad / flif-v1-ad-sfde (cap 10; report rows).
Fail-closed loading (any failure stops before a number is written): no SKIP line; the expected model only; each (dataset, seed) exactly
once and the full grid; one code sha per suite; the new suites and the gates share one sha; epochs = the cap of the dataset (gates 10),
patience 3, reliance 1 (dual-path) / 0 (Spikformer(DE)), pe 0, wdx 1, anomaly ratio and token count as the runner, check=ok; every metric
used finite (firing rates > 0 where a ratio is taken); no hwd / hdrop; nsa / kr only on, and as NSMT for, the NSMT-aux rows. Run folders:
absolute normalised path inside <suite>/<ds>/, runner tag <cond>_ep<E>_pt3+seed<s>+, the expected config suffix (and keep_ratio for the
NSMT-aux rows), present on disk, no symbolic link; all folders of one part pairwise different on disk (device, inode).
Verdicts (both readings always reported):
  S1 (pre-registered): pop LIF (나) - Spikformer(DE), NSMT caps, 12 pairs (4 datasets x 3 seeds). AUC-PR (main) and PA-F1: "better" if
     mean d >= +0.01 and d > 0 in >= 8 / 12, "worse" the mirror, else "no clear difference" (12-02 A1 rule); bar: mean d >= 0.001 and
     energy (syn_energy_uJ, mean of the 12 runs) <= 1.5x. AUC-ROC / raw F1: report only.
     Report only: S0 the same at cap 10 (stored 12-03 S1), C1 Spikformer(DE) NSMT caps - cap 10, C2 pop LIF (나) NSMT caps - cap 10.
  N1 (pre-registered): NSMT aux - accumulation aux; N2 (pre-registered): NSMT aux - no aux; N0 (report): accumulation aux - no aux.
     6 pairs (SMD / PSM x 3 seeds); accuracy: the same rule with 4 / 6; bar as above (energy mean of the 6 runs).
  F1 (pre-registered) NSMT aux / no aux, F2 (pre-registered) NSMT aux / accumulation aux, F0 (report) accumulation aux / no aux: firing
     rho_neo (Neocortex) and rho_hippo (hippocampus) of the test pass (RESULT fields); per pair r = rho_A / rho_B, G = geometric mean of
     the 6 r: "higher" if G >= 1.2 and r > 1 in >= 4 / 6, "lower" if G <= 1 / 1.2 and r < 1 in >= 4 / 6, else "no clear change".
  Report only: per-layer firing (log/neuron_energy.csv of every run), test-time Neocortex variants (AUC-PR drop), early stops, best
  epochs, validation MSE, energy, time.
usage (anomaly_detection folder): python summarize_adnsaux.py --part sfde|nsaux [--root <nsmt_flif_v1 folder>] | --gate-only
"""
import argparse
import csv
import json
import math
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_ad as SA        # noqa: E402
import summarize_adhd01 as H     # noqa: E402
import summarize_adaux as X      # noqa: E402
import summarize_adsf as SFS     # noqa: E402

SG, SS, SN = 'flif-v1-ad-nsaux-repro', 'flif-v1-ad-sfdecap', 'flif-v1-ad-nsaux'
SF, BASE, AUX, NSA = 'spkall_lif', SA.BASE, SA.AUX, 'rd_pop_lif_memd_nsaux'
DSS, SEEDS, CAP = SA.DSS, SA.SEEDS, H.CAP
DS2 = ('SMD', 'PSM')
K6 = [(ds, s) for ds in DS2 for s in SEEDS]
NSPAR = {'SMD': ('0.2', '0'), 'MSL': ('0.5', '0.25'), 'SMAP': ('0.1', '0.1'), 'PSM': ('0.9', '0.25')}   # NSMT --alpha / --keep_ratio
END = {SF: '_nalif_wdx', BASE: '_nromemd_wdx', NSA: '_nromemd_wdx'}
FR = 1.2
METRICS = H.METRICS
SF_NUM = [f for f in SFS.NUM] + ['rho_hippo']
stop = SA.stop


def check_row(d, suite, k, cond, epochs):
    rel = '0' if cond == SF else '1'
    want = dict(cond=cond, epochs=epochs, patience='3', reliance=rel, pe='0', wdx='1', ar=SA.AR[k[0]], tokens=SA.TOKENS[k[0]], check='ok')
    bad = {f: d.get(f) for f, v in want.items() if d.get(f) != v}
    if bad:
        stop(f'{suite} {k}: {bad}')
    if 'hwd' in d or 'hdrop' in d:
        stop(f'{suite} {k}: row carries hwd / hdrop')
    if cond == NSA:
        if (d.get('nsa'), d.get('kr')) != NSPAR[k[0]]:
            stop(f'{suite} {k}: nsa / kr {(d.get("nsa"), d.get("kr"))}, want NSMT {NSPAR[k[0]]}')
    elif 'nsa' in d or 'kr' in d:
        stop(f'{suite} {k}: row without the NSMT aux carries nsa / kr')
    if cond == SF and d.get('rho_neo') != 'None':
        stop(f'{suite} {k}: Spikformer(DE) row with a Neocortex firing rate ({d.get("rho_neo")})')
    for f in (SF_NUM if cond == SF else SA.NUM):
        try:
            x = float(d[f])
        except (KeyError, ValueError):
            stop(f'{suite} {k}: {f} missing or not a number ({d.get(f)})')
        if not math.isfinite(x):
            stop(f'{suite} {k}: {f} not finite')
        d[f] = x
    return d


def folder(d, suite, k, cond, epochs):
    p = d.get('dir', '')
    tg = f'{cond}_ep{epochs}_pt3'
    if not (os.path.isabs(p) and os.path.normpath(p) == p):
        stop(f'{suite} {k}: run folder is not an absolute normalised path: {p}')
    if (f'/log/{suite}/{k[0]}/' not in p or f'+{tg}+seed{k[1]}+' not in p or not os.path.basename(p).startswith(f'seed{k[1]}_')
            or not p.endswith(END[cond])):
        stop(f'{suite} {k}: run folder outside {suite}/{k[0]} or without the tag {tg}+seed{k[1]} / end {END[cond]}: {p}')
    if cond == NSA and f'+keep_ratio+{float(NSPAR[k[0]][1])}+' not in p:
        stop(f'{suite} {k}: run folder without keep_ratio {float(NSPAR[k[0]][1])}: {p}')
    if not os.path.isdir(p):
        stop(f'{suite} {k}: run folder missing on disk: {p}')
    if os.path.realpath(p) != p:
        stop(f'{suite} {k}: run folder is or passes through a symbolic link: {p} -> {os.path.realpath(p)}')


def load_rows(root, suite, cond, dss, only=False):
    G, shas = {}, set()
    for d in H.raw(root, suite):
        if only and d.get('cond') != cond:
            continue
        k = (d.get('ds'), d.get('seed'))
        if d.get('cond') != cond or k[0] not in dss or k[1] not in SEEDS:
            stop(f'{suite}: unexpected row {(d.get("ds"), d.get("cond"), d.get("seed"))}')
        if k in G:
            stop(f'{suite}: duplicate row {k}')
        G[k] = check_row(d, suite, k, cond, CAP[k[0]])
        folder(d, suite, k, cond, CAP[k[0]])
        shas.add(d.get('sha'))
    want = {(ds, s) for ds in dss for s in SEEDS}
    if set(G) != want:
        stop(f'{suite}: {len(G)} rows, missing {sorted(want - set(G))[:4]}')
    if len(shas) != 1:
        stop(f'{suite}: code shas {sorted(shas)}')
    return G, shas.pop()


def gate(root):
    rows = H.raw(root, SG)
    if len(rows) != 2:
        stop(f'{SG}: {len(rows)} rows (want 2)')
    by = {}
    for d in rows:
        key = (d.get('ds'), d.get('cond'), d.get('seed'))
        if key in by:
            stop(f'{SG}: duplicate row {key}')
        by[key] = d
    if set(by) != {('SMD', BASE, '42'), ('SMD', SF, '42')}:
        stop(f'{SG}: unexpected rows {sorted(by)}')
    shas = {d.get('sha') for d in rows}
    if len(shas) != 1:
        stop(f'{SG}: code shas {sorted(shas)}')
    cells, dirs = [], []
    for cond, ref_suite in ((BASE, SA.SUITE), (SF, SFS.SE)):
        d = by[('SMD', cond, '42')]
        if 'hwd' in d or 'hdrop' in d or 'nsa' in d or 'kr' in d or d.get('epochs') != '10':
            stop(f'{SG} {cond}: not the 12-02 protocol (epochs {d.get("epochs")}, hwd / hdrop / nsa / kr present)')
        ref = [e for e in H.raw(root, ref_suite) if (e.get('ds'), e.get('cond'), e.get('seed')) == ('SMD', cond, '42')]
        if len(ref) != 1:
            stop(f'{ref_suite}: {len(ref)} stored rows for SMD {cond} 42')
        ref = ref[0]
        keys = (set(d) | set(ref)) - {'time_s', 'sha', 'dir'}
        diff = {k: (ref.get(k), d.get(k)) for k in sorted(keys) if ref.get(k) != d.get(k)}
        if diff:
            stop(f'reproduction gate {cond}: {len(diff)} fields differ from the stored run, e.g. {dict(list(diff.items())[:4])}')
        folder(d, SG, ('SMD', '42'), cond, '10')
        H.distinct([('reproduction', d['dir']), (f'stored {ref_suite}', ref.get('dir', ''))], f'reproduction gate {cond}')
        cells.append(dict(cell=f'SMD {cond} seed 42 (cap 10) vs {ref_suite}', fields_compared=len(keys), stored_sha=ref.get('sha')))
        dirs.append((f'reproduction {cond}', d['dir']))
    return dict(cells=cells, new_sha=shas.pop(), dirs=dirs)


def pop_nsmtcap(root):
    PN3, sha_n = H.load(root, H.NC, ('MSL', 'SMAP', 'PSM'), False)
    PE1, sha_e = H.load(root, H.EP, ('SMD',), False, only_base=True)
    return {**PN3, **PE1}, sha_n, sha_e


def early(G, keys):
    return sum(G[k]['epochs_run'] < int(CAP[k[0]]) for k in keys)


def build_sfde(root):
    g = gate(root)
    S3, sha_s = load_rows(root, SS, SF, ('MSL', 'SMAP', 'PSM'))
    if sha_s != g['new_sha']:
        stop(f'code shas differ: {SS} {sha_s}, {SG} {g["new_sha"]}')
    S1, sha_e = load_rows(root, H.EP, SF, ('SMD',), only=True)
    SFc = {**S1, **S3}
    PN, sha_pn, sha_pe = pop_nsmtcap(root)
    for k in PN:
        if 'nsa' in PN[k] or 'kr' in PN[k]:
            stop(f'pop LIF (나) {k}: row without the NSMT aux carries nsa / kr')
    if sha_e != sha_pe:
        stop(f'{H.EP}: Spikformer(DE) sha {sha_e} vs pop LIF (나) sha {sha_pe}')
    K12 = [(ds, s) for ds in DSS for s in SEEDS]
    H.distinct(g['dirs'] + [(f'Spikformer(DE) {k}', SFc[k]['dir']) for k in K12] + [(f'pop LIF (나) {k}', PN[k]['dir']) for k in K12],
               'run folders')
    S10, sha_sf10 = SFS.load_sf(root)
    G10, sha10 = SA.load(root)
    P10 = {(ds, s): G10[(ds, BASE, s)] for ds in DSS for s in SEEDS}
    M = {'pop': PN, 'sf': SFc, 'pop10': P10, 'sf10': S10}
    DEC = {'S1 pop LIF (나) - Spikformer(DE), NSMT caps': {m: H.compare(PN, SFc, m) for m, _ in METRICS},
           'S0 pop LIF (나) - Spikformer(DE), cap 10 (stored 12-03; report only)': {m: H.compare(P10, S10, m) for m, _ in METRICS},
           'C1 Spikformer(DE): NSMT caps - cap 10 (report only)': {m: H.compare(SFc, S10, m) for m, _ in METRICS},
           'C2 pop LIF (나): NSMT caps - cap 10 (report only)': {m: H.compare(PN, P10, m) for m, _ in METRICS}}
    for dm in DEC.values():
        for r in dm.values():
            for v in (r['mean_d'], r['energy_x'], *r['per_dataset'].values()):
                if not math.isfinite(v):
                    stop(f'non-finite verdict value {r}')
    return dict(gate=g, sha=sha_s, sha_stored=dict(ep100=sha_e, nsmtcap=sha_pn, cap10_pop=sha10, cap10_sf=sha_sf10), M=M, DEC=DEC,
                early={c: early(M[c], K12) for c in ('pop', 'sf')})


def fire(A, B, f):
    r = []
    for k in K6:
        a, b = A[k][f], B[k][f]
        if not (a > 0 and b > 0):
            stop(f'{f} {k}: firing rate not > 0 ({a}, {b})')
        r.append(a / b)
    gm = math.exp(st.mean(math.log(x) for x in r))
    up, dn = sum(x > 1 for x in r), sum(x < 1 for x in r)
    v = 'higher' if gm >= FR and up >= 4 else 'lower' if gm <= 1 / FR and dn >= 4 else 'no clear change'
    per = {ds: math.exp(st.mean(math.log(A[(ds, s)][f] / B[(ds, s)][f]) for s in SEEDS)) for ds in DS2}
    return dict(field=f, geo_ratio=gm, up=up, down=dn, reading=v, per_dataset=per)


def layers(M):
    """per-layer test firing rate from <run>/log/neuron_energy.csv: {model: {ds: {module: mean rho over seeds}}}; the module list must
    be the same in every run of one dataset."""
    out, mods = {}, {}
    for c, G in M.items():
        out[c] = {}
        for ds in DS2:
            per = []
            for s in SEEDS:
                p = os.path.join(G[(ds, s)]['dir'], 'log', 'neuron_energy.csv')
                if not os.path.exists(p):
                    stop(f'{c} {ds} {s}: {p} missing')
                rows = list(csv.DictReader(open(p)))
                R = {}
                for r in rows:
                    x = float(r['rho'])
                    if not math.isfinite(x):
                        stop(f'{p}: rho not finite for {r["module"]}')
                    R[(r['path'], r['module'])] = x
                per.append(R)
            ks = tuple(sorted(per[0]))
            if any(tuple(sorted(R)) != ks for R in per) or (ds in mods and mods[ds] != ks):
                stop(f'{c} {ds}: neuron_energy.csv module lists differ between runs')
            mods[ds] = ks
            out[c][ds] = {f'{p}:{m}': st.mean(R[(p, m)] for R in per) for p, m in ks}
    return out


def build_nsaux(root):
    g = gate(root)
    NS, sha_n = load_rows(root, SN, NSA, DS2)
    if sha_n != g['new_sha']:
        stop(f'code shas differ: {SN} {sha_n}, {SG} {g["new_sha"]}')
    PN, sha_pn, sha_pe = pop_nsmtcap(root)
    AP, sha_ap = X.load_aux(root, X.XC, ('PSM',), False)
    AS, sha_as = X.load_aux(root, H.EP, ('SMD',), False, only_aux=True)
    M = {'nsaux': NS, 'acc': {**AS, **AP}, 'none': {k: PN[k] for k in K6}}
    for c in ('acc', 'none'):
        for k in K6:
            if 'nsa' in M[c][k] or 'kr' in M[c][k]:
                stop(f'{c} {k}: row without the NSMT aux carries nsa / kr')
    H.distinct(g['dirs'] + [(f'{c} {k}', M[c][k]['dir']) for c in M for k in K6], 'run folders')
    DEC = {'N1 NSMT aux - accumulation aux (cap 100)': {m: X.compare(M['nsaux'], M['acc'], m) for m, _ in METRICS},
           'N2 NSMT aux - no aux (cap 100)': {m: X.compare(M['nsaux'], M['none'], m) for m, _ in METRICS},
           'N0 accumulation aux - no aux (report only)': {m: X.compare(M['acc'], M['none'], m) for m, _ in METRICS}}
    FIRE = {'F1 NSMT aux / no aux': {f: fire(M['nsaux'], M['none'], f) for f in ('rho_neo', 'rho_hippo')},
            'F2 NSMT aux / accumulation aux': {f: fire(M['nsaux'], M['acc'], f) for f in ('rho_neo', 'rho_hippo')},
            'F0 accumulation aux / no aux (report only)': {f: fire(M['acc'], M['none'], f) for f in ('rho_neo', 'rho_hippo')}}
    for dm in DEC.values():
        for r in dm.values():
            for v in (r['mean_d'], r['energy_x'], *r['per_dataset'].values()):
                if not math.isfinite(v):
                    stop(f'non-finite verdict value {r}')
    REL = {c: {v: dict(mean_drop=st.mean(M[c][k]['aucpr'] - M[c][k][f'{v}_aucpr'] for k in K6),
                       pos=sum(M[c][k]['aucpr'] - M[c][k][f'{v}_aucpr'] > 0 for k in K6)) for v in SA.VARS} for c in M}
    return dict(gate=g, sha=sha_n, sha_stored=dict(nsmtcap=sha_pn, ep100=sha_pe, auxcap=sha_ap, ep100_aux=sha_as), M=M, DEC=DEC,
                FIRE=FIRE, LAYERS=layers(M), REL=REL, early={c: early(M[c], K6) for c in M})


def f2(x):
    return f'{100 * x:.2f}'


def ref_rows(root, dss, metric):
    L = []
    Rr = os.path.join(root, 'anomaly_detection', 'results', 'flif-v1-ad-random.json')
    if os.path.exists(Rr):
        R = json.load(open(Rr))
        if metric in R[dss[0]]:
            L.append('| uniform random scores (5 draws; reference) | ' + ' | '.join(f2(R[ds][metric]['mean']) for ds in dss)
                     + f" | {f2(st.mean(R[ds][metric]['mean'] for ds in dss))} |")
    return L


def verdict_table(DEC, keys, pre, dss, need):
    L = [f'| comparison | metric | mean d (%p) | pairs d > 0 / d < 0 | clear difference (need {need}) | energy A / B | bar (+0.1 %p, <= 1.5x) | '
         + ' | '.join(f'{ds} d' for ds in dss) + ' |', '|---|---|---|---|---|---|---|' + '---|' * len(dss)]
    for k in keys:
        for m, r in DEC[k].items():
            tag = '' if (m in ('aucpr', 'pa_f1') and k.split()[0] in pre) else ' (report only)'
            L.append(f"| {k} | {m}{tag} | {100 * r['mean_d']:+.2f} | {r['pos']} / {r['neg']} | {r['verdict']} | {r['energy_x']:.3f}x | {r['bar']} | "
                     + ' | '.join(f"{100 * r['per_dataset'][ds]:+.2f}" for ds in dss) + ' |')
    return L


NAMES_S = {'pop': 'pop LIF (나), NSMT caps', 'sf': 'Spikformer(DE) (PE off), NSMT caps',
           'pop10': 'pop LIF (나), cap 10 (12-02, stored; report)', 'sf10': 'Spikformer(DE), cap 10 (12-03, stored; report)'}
NAMES_N = {'nsaux': 'pop LIF (나) + NSMT aux (SMD a 0.2 / keep 0, PSM a 0.9 / keep 0.25)', 'acc': 'pop LIF (나) + accumulation aux (w 0.1)',
           'none': 'pop LIF (나), no aux'}
# short column labels (12-10 fix: the old split(' (')[0] turned all three into "pop LIF")
SHORT_N = {'nsaux': 'NSMT aux', 'acc': 'accumulation aux', 'none': 'no aux'}


def md_sfde(B, root):
    M, g = B['M'], B['gate']
    L = [f'# AD: pop LIF (나) vs Spikformer(DE) at NSMT epoch caps (suite {SS}, code {B["sha"]}; SMD Spikformer(DE) = stored {H.EP})', '',
         'NSMT lr and caps (SMD / MSL / PSM 100, SMAP 50), patience 3 on the validation MSE, best-validation weights tested. Values in %; '
         'per cell: mean (42 / 7 / 2026).', '',
         'Reproduction gates: PASS (' + '; '.join(f"{c['cell']}: {c['fields_compared']} fields identical, stored sha {c['stored_sha']}"
                                                  for c in g['cells']) + ').', '']
    for metric, title in METRICS:
        L += [f'## {title}', '', '| model | ' + ' | '.join(DSS) + ' | 4-dataset mean |', '|---|' + '---|' * (len(DSS) + 1)]
        for c, nm in NAMES_S.items():
            cells = [f"{f2(st.mean(M[c][(ds, s)][metric] for s in SEEDS))} ({' / '.join(f2(M[c][(ds, s)][metric]) for s in SEEDS)})" for ds in DSS]
            L.append(f'| {nm} | ' + ' | '.join(cells) + f' | {f2(st.mean(M[c][(ds, s)][metric] for ds in DSS for s in SEEDS))} |')
        L += ref_rows(root, DSS, metric) + ['']
    L += ['## verdicts (12 pairs; S1 pre-registered; d = A - B)', ''] + verdict_table(B['DEC'], list(B['DEC']), ('S1',), DSS, 8)
    L += ['', 'Runs stopped early (epochs run < cap): ' + ', '.join(f'{NAMES_S[c]} {n} / 12' for c, n in B['early'].items()) + '.', '',
          '## per run: best / run epochs, validation MSE, energy (uJ), time (s)', '',
          '| dataset | seed | pop LIF (나) | Spikformer(DE) |', '|---|---|---|---|']
    for ds in DSS:
        for s in SEEDS:
            a, b = M['pop'][(ds, s)], M['sf'][(ds, s)]
            L.append(f"| {ds} | {s} | {int(a['best_epoch'])} / {int(a['epochs_run'])}, {a['val_mse_best']:.6f}, {a['syn_energy_uJ']:.2f}, "
                     f"{int(a['time_s'])} | {int(b['best_epoch'])} / {int(b['epochs_run'])}, {b['val_mse_best']:.6f}, {b['syn_energy_uJ']:.2f}, "
                     f"{int(b['time_s'])} |")
    return L


def md_nsaux(B, root):
    M, g = B['M'], B['gate']
    L = [f'# AD: NSMT aux vs accumulation aux vs no aux on pop LIF (나), SMD / PSM, cap 100 (suite {SN}, code {B["sha"]})', '',
         'Cap 100, patience 3 (validation MSE), best-validation weights tested. Values in %; per cell: mean (42 / 7 / 2026).', '',
         'Reproduction gates: PASS (' + '; '.join(f"{c['cell']}: {c['fields_compared']} fields identical" for c in g['cells']) + ').', '',
         '## firing (test pass; F1 / F2 pre-registered): r = rho_A / rho_B per pair, G = geometric mean of 6', '',
         '| comparison | field | G | pairs r > 1 / r < 1 | reading (G >= 1.2 or <= 1 / 1.2 with 4 / 6) | SMD G | PSM G |', '|---|---|---|---|---|---|---|']
    for k, dm in B['FIRE'].items():
        for f, r in dm.items():
            L.append(f"| {k} | {f} | {r['geo_ratio']:.3f} | {r['up']} / {r['down']} | {r['reading']} | {r['per_dataset']['SMD']:.3f} | "
                     f"{r['per_dataset']['PSM']:.3f} |")
    L += ['', '| model | rho_neo SMD | rho_neo PSM | rho_hippo SMD | rho_hippo PSM |', '|---|---|---|---|---|']
    for c, nm in NAMES_N.items():
        L.append(f'| {nm} | ' + ' | '.join(f"{st.mean(M[c][(ds, s)][f] for s in SEEDS):.4f} ({' / '.join(f'{M[c][(ds, s)][f]:.4f}' for s in SEEDS)})"
                                          for f in ('rho_neo', 'rho_hippo') for ds in DS2) + ' |')
    for ds in DS2:
        L += ['', f'### per-layer firing rate, {ds} (mean of 3 seeds; log/neuron_energy.csv)', '',
              '| layer | ' + ' | '.join(SHORT_N[c] for c in NAMES_N) + ' | NSMT aux / no aux |', '|---|---|---|---|---|']
        for m in B['LAYERS']['none'][ds]:
            v = [B['LAYERS'][c][ds][m] for c in NAMES_N]
            L.append(f'| {m} | ' + ' | '.join(f'{x:.4f}' for x in v) + f" | {(v[0] / v[2]) if v[2] > 0 else float('nan'):.3f} |")
    for metric, title in METRICS:
        L += ['', f'## {title}', '', '| model | SMD | PSM | 2-dataset mean |', '|---|---|---|---|']
        for c, nm in NAMES_N.items():
            cells = [f"{f2(st.mean(M[c][(ds, s)][metric] for s in SEEDS))} ({' / '.join(f2(M[c][(ds, s)][metric]) for s in SEEDS)})" for ds in DS2]
            L.append(f'| {nm} | ' + ' | '.join(cells) + f' | {f2(st.mean(M[c][k][metric] for k in K6))} |')
        L += ref_rows(root, DS2, metric)
    L += ['', '## verdicts (6 pairs; N1 / N2 pre-registered; d = A - B)', ''] + verdict_table(B['DEC'], list(B['DEC']), ('N1', 'N2'), DS2, 4)
    L += ['', '## test-time Neocortex variants (report only): AUC-PR drop = normal - variant (%p), runs with drop > 0 of 6', '',
          '| model | ' + ' | '.join(SA.VARS) + ' |', '|---|---|---|---|']
    for c, d in B['REL'].items():
        L.append(f'| {NAMES_N[c]} | ' + ' | '.join(f"{100 * d[v]['mean_drop']:+.3f} ({d[v]['pos']} / 6)" for v in SA.VARS) + ' |')
    L += ['', 'Runs stopped early (epochs run < 100): ' + ', '.join(f'{SHORT_N[c]} {n} / 6' for c, n in B['early'].items()) + '.',
          '', '## per run: best / run epochs, validation MSE, energy (uJ), time (s)', '',
          '| dataset | seed | ' + ' | '.join(SHORT_N[c] for c in NAMES_N) + ' |', '|---|---|---|---|---|']
    for ds, s in K6:
        L.append(f'| {ds} | {s} | ' + ' | '.join(
            f"{int(M[c][(ds, s)]['best_epoch'])} / {int(M[c][(ds, s)]['epochs_run'])}, {M[c][(ds, s)]['val_mse_best']:.6f}, "
            f"{M[c][(ds, s)]['syn_energy_uJ']:.2f}, {int(M[c][(ds, s)]['time_s'])}" for c in NAMES_N) + ' |')
    return L


CELLF = ('aucpr', 'pa_f1', 'aucroc', 'raw_f1', 'syn_energy_uJ', 'best_epoch', 'epochs_run', 'val_mse_best', 'rho_hippo')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.dirname(HERE))
    ap.add_argument('--part', choices=('sfde', 'nsaux'))
    ap.add_argument('--gate-only', action='store_true')
    a = ap.parse_args()
    if a.gate_only:
        g = gate(a.root)
        print('GATE PASS: ' + '; '.join(f"{c['cell']}, {c['fields_compared']} fields identical (stored sha {c['stored_sha']})" for c in g['cells'])
              + f" (new sha {g['new_sha']})")
        return
    if a.part is None:
        stop('--part sfde | nsaux (or --gate-only)')
    res = os.path.join(a.root, 'anomaly_detection', 'results')
    if a.part == 'sfde':
        B = build_sfde(a.root)
        L = md_sfde(B, a.root)
        keys = [(ds, s) for ds in DSS for s in SEEDS]
        js = dict(gate=B['gate'], sha=B['sha'], sha_stored=B['sha_stored'], decisions=B['DEC'], early=B['early'],
                  cells={c: {f'{ds} {s}': {m: B['M'][c][(ds, s)][m] for m in CELLF} for ds, s in keys} for c in B['M']})
        name = 'flif-v1-ad-sfdecap'
    else:
        B = build_nsaux(a.root)
        L = md_nsaux(B, a.root)
        js = dict(gate=B['gate'], sha=B['sha'], sha_stored=B['sha_stored'], decisions=B['DEC'], firing=B['FIRE'], layers=B['LAYERS'],
                  reliance=B['REL'], early=B['early'],
                  cells={c: {f'{ds} {s}': {m: B['M'][c][(ds, s)][m] for m in CELLF + ('rho_neo',)} for ds, s in K6} for c in B['M']})
        name = 'flif-v1-ad-nsaux'
    open(os.path.join(res, f'{name}-summary.md'), 'w').write('\n'.join(L) + '\n')
    json.dump(js, open(os.path.join(res, f'{name}-decision.json'), 'w'), indent=1)
    print('\n'.join(L))


if __name__ == '__main__':
    main()
