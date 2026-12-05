"""MODI 2026-12-05 (head weight decay, stage 1; user decisions 12-05 "1. 변경 2. (가) 3. {0.3, 1, 3} 으로 우선 하자. 단, optimal value는 test
값을 보고 결정할거야"; pre-registered in docs/MODI_PROJECT_LOG.md). One end-to-end training recipe: body weight decay 0.06 (BN / bias
none), the flat head's weights at head weight decay v (--head_wd v), no head refit. pop LIF (나) rd_pop_lif_memd, patch 8 / stride 4,
input 96, ETTh1 / ETTh2 / ETTm1 / ETTm2 x H96 / H720 x seeds 42 / 7 / 2026, v in {0.3, 1, 3} (suite flif-v1-ett-hwd, 72 runs).
Reference rows (no new training):
  hwd06  the same model with the head at the body weight decay 0.06 (the recipe so far; trained heads): flif-v1-ett-nswap (ETTh1 / ETTm1,
         sha e39f0d32d) and flif-v1-ett-rd (ETTh2 / ETTm2, sha ebcf18399), no override field (both reproduced by later gates)
  refit  the two-step recipe of 12-02: those runs with the head refit at weight decay 3 (body frozen): flif-v1-ett-lenp8-refit run_L96_*
         (ETTh1 / ETTm1), flif-v1-ett-hwd3grid run_pop_p8_s4_* (ETTh2 / ETTm2); each JSON must name the same run folder as its hwd06 row
  SpikF  SpikF paper rows (Table 12, refs16.json on origin/exp/f-lif-pop-v3, read only), H96 / H720
Per value (pre-registered): 8-cell mean test MSE / MAE (cell = 3-seed mean), and against hwd06 (24 pairs): R = mean pair (MSE_v / MSE_ref - 1),
clear difference = |R| >= 1 % with >= 16 / 24 pairs in that direction, margins = hwd06 - v of the 8-cell means, adoption bar = both
margins >= 0.001 and energy <= 1.5x. The value is chosen by the user from the test values; validation (val L1 at the best checkpoint)
and the 'val would choose' line are reported only. Any SKIP, missing / duplicate / extra row, override field, second sha, non-finite
value or mismatched refit stops.
usage (forecasting folder): python summarize_hwd.py  -> results/flif-v1-ett-hwd-summary.md, results/flif-v1-ett-hwd-decision.json
2026-12-06 (stage 1b, user decision 12-06 "(나)": head wd 5 / 10 in suite flif-v1-ett-hwd5, same grid; pre-registered in docs/MODI_PROJECT_LOG.md):
  python summarize_hwd.py --five  -> results/flif-v1-ett-hwd5-summary.md / -decision.json, all five values (each suite: one sha, full
  grid); the same per-value rules vs hwd06; report only: 5 and 10 vs head wd 3 (24 pairs, same rule) and whether the lowest value is the
  grid edge (10). Without --five the stage-1 output is unchanged. Run with the snn_recall python (the driver's): statistics.stdev of
  python 3.8 differs from 3.10 in the last digit (12-06 check).
"""
import json
import math
import os
import statistics as st
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SUITE = 'flif-v1-ett-hwd'
POP = 'rd_pop_lif_memd'
VALS = ('0.3', '1', '3')
SUITE5, VALS5 = 'flif-v1-ett-hwd5', ('5', '10')                      # 2026-12-06 stage 1b
DSS = ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2')
PLS = ('96', '720')
SEEDS = ('42', '7', '2026')
REF_SUITE = {'ETTh1': 'flif-v1-ett-nswap', 'ETTm1': 'flif-v1-ett-nswap', 'ETTh2': 'flif-v1-ett-rd', 'ETTm2': 'flif-v1-ett-rd'}
OVERRIDES = ('emb', 'tl', 'lr', 'wd', 'drop', 'bs', 'wu', 'auxs', 'head', 'hrank', 'pt', 'taulr', 'dhtau', 'dhlr', 'patch', 'stride')
BRANCH = 'origin/exp/f-lif-pop-v3'
REFS = 'NSMT/cinc_mixer_v1/results/ett-full16-20261124/refs16.json'
NUM = ('mse', 'mae', 'val_loss_best', 'syn_energy_uJ')


def stop(msg):
    raise SystemExit(f'STOP: {msg}')


def fin(*v):
    return all(isinstance(x, (int, float)) and math.isfinite(x) for x in v)


def rows(res, suite):
    out = []
    path = os.path.join(res, suite, 'raw.txt')
    if not os.path.exists(path):
        stop(f'{path} missing')
    for ln in open(path):
        if ln.startswith('SKIP'):
            stop(f'{suite}: SKIP line: {ln.strip()[:120]}')
        if ln.startswith('RESULT'):
            out.append(dict(t.split('=', 1) for t in ln.split()[1:] if '=' in t))
    return out


def num(d, where):
    try:
        v = {k: float(d[k]) for k in NUM}
    except (KeyError, ValueError) as e:
        stop(f'{where}: bad numeric field ({e})')
    if not fin(*v.values()):
        stop(f'{where}: non-finite value {v}')
    be = d.get('best_epoch_val_epochs', '').split(':')
    if len(be) < 3:
        stop(f'{where}: best_epoch_val_epochs {d.get("best_epoch_val_epochs")}')
    v['best_epoch'], v['epochs'] = int(be[0]), int(be[2])
    v['dir'] = d['dir']
    return v


def plain(d):
    return not any(k in d for k in OVERRIDES) and d.get('seq_len') == '96' and d.get('wdx') == '1' and d.get('vpe') == '4' and d.get('pe') == '0'


def load_new(res, suite=SUITE, vals=VALS):
    """{(v, ds, pl, seed): values} for the 72 stage-1 runs"""
    out, shas, dirs = {}, set(), set()
    for d in rows(res, suite):
        where = f'{suite} {d.get("cond")} {d.get("ds")} {d.get("pl")} {d.get("seed")} hwd {d.get("hwd")}'
        if d.get('cond') != POP or d.get('hwd') not in vals or not plain(d):
            stop(f'{where}: unexpected row (cond / hwd / override / seq_len / wdx / vpe / pe)')
        k = (d['hwd'], d['ds'], d['pl'], d['seed'])
        if k[1] not in DSS or k[2] not in PLS or k[3] not in SEEDS:
            stop(f'{where}: cell outside the grid')
        if k in out:
            stop(f'{where}: duplicate row')
        if d['dir'] in dirs or f'+{POP}_hwd{d["hwd"]}+seed{d["seed"]}+' not in d['dir'] or not d['dir'].endswith(f'_wdx_hwd{float(d["hwd"]):g}_vpe4'):
            stop(f'{where}: run folder reused or without the _hwd tag / suffix: {d["dir"]}')
        dirs.add(d['dir']); shas.add(d['sha'])
        out[k] = num(d, where)
    if len(shas) != 1:
        stop(f'{suite}: {len(shas)} code versions {sorted(shas)}')
    want = {(v, ds, pl, s) for v in vals for ds in DSS for pl in PLS for s in SEEDS}
    if set(out) != want:
        stop(f'{suite}: {len(out)} / {len(want)} runs; missing {sorted(want - set(out))[:6]}')
    return out, shas.pop()


def load_ref(res):
    """{(ds, pl, seed): values} of the hwd06 reference rows"""
    out = {}
    for suite in sorted(set(REF_SUITE.values())):
        for d in rows(res, suite):
            if d.get('cond') != POP or not plain(d) or 'hwd' in d or d.get('ds') not in DSS or REF_SUITE[d['ds']] != suite:
                continue
            if d['pl'] not in PLS or d['seed'] not in SEEDS:
                continue
            k = (d['ds'], d['pl'], d['seed'])
            if k in out:
                stop(f'{suite}: two reference rows for {k}')
            out[k] = num(d, f'{suite} {k}')
    want = {(ds, pl, s) for ds in DSS for pl in PLS for s in SEEDS}
    if set(out) != want:
        stop(f'reference rows: {len(out)} / {len(want)}; missing {sorted(want - set(out))[:6]}')
    return out


def refit_path(res, ds, pl, s):
    if ds in ('ETTh1', 'ETTm1'):
        return os.path.join(res, 'flif-v1-ett-lenp8-refit', f'run_L96_{ds}_{pl}_{s}.json')
    return os.path.join(res, 'flif-v1-ett-hwd3grid', f'run_pop_p8_s4_{ds}_{pl}_{s}.json')


def load_refit(res, ref):
    """{(ds, pl, seed): (mse, mae)} of the wd3 refit heads on the hwd06 runs"""
    out = {}
    for (ds, pl, s), r in ref.items():
        fn = refit_path(res, ds, pl, s)
        if not os.path.exists(fn):
            stop(f'{fn} missing')
        j = json.load(open(fn))
        if os.path.normpath(j['dir']) != os.path.normpath(r['dir']):
            stop(f'{fn}: refit of {j["dir"]}, not of the reference run {r["dir"]}')
        w = j['wd3'] if 'wd3' in j else [x for x in j['l1_rows'] if x['beta'] == 3.0]
        if isinstance(w, list):
            if len(w) != 1:
                stop(f'{fn}: {len(w)} beta-3 rows')
            w = w[0]
        if w['beta'] != 3.0 or not fin(*w['test'][:2]):
            stop(f'{fn}: beta {w["beta"]} / test {w["test"]}')
        out[(ds, pl, s)] = tuple(float(x) for x in w['test'][:2])
    return out


def spikf():
    refs = json.loads(subprocess.check_output(['git', 'show', f'{BRANCH}:{REFS}'], cwd=HERE))['models']['SpikF']['rows']
    out = {(ds, pl): tuple(float(x) for x in refs[f'{ds} {pl}']) for ds in DSS for pl in PLS}
    if not all(fin(*v) for v in out.values()):
        stop('SpikF reference values not finite')
    return out


def cellmean(M, ds, pl, key):
    return st.mean(M[(ds, pl, s)][key] for s in SEEDS)


def compare(A, B):
    """A, B: {(ds, pl, seed): {'mse', 'mae', 'syn_energy_uJ'}}; A = candidate, B = reference"""
    keys = [(ds, pl, s) for ds in DSS for pl in PLS for s in SEEDS]
    r = [A[k]['mse'] / B[k]['mse'] - 1 for k in keys]
    R = 100 * st.mean(r)
    lower, higher = sum(x < 0 for x in r), sum(x > 0 for x in r)
    need = math.ceil(2 * len(keys) / 3)
    verdict = 'better' if R <= -1 and lower >= need else 'worse' if R >= 1 and higher >= need else 'no clear difference'
    m = [st.mean(cellmean(B, ds, pl, x) for ds in DSS for pl in PLS) - st.mean(cellmean(A, ds, pl, x) for ds in DSS for pl in PLS)
         for x in ('mse', 'mae')]
    e = st.mean(A[k]['syn_energy_uJ'] for k in keys) / st.mean(B[k]['syn_energy_uJ'] for k in keys)
    bar = 'pass' if m[0] >= 0.001 and m[1] >= 0.001 and e <= 1.5 else 'fail'
    return dict(R=R, lower=lower, higher=higher, n=len(keys), need=need, verdict=verdict, margin=m, energy_x=e, bar=bar)


def build(res, parts=((SUITE, VALS),)):
    new, shas = {}, {}
    for suite, vals in parts:
        n, shas[suite] = load_new(res, suite, vals)
        new.update(n)
    VALS = tuple(v for _, vs in parts for v in vs)                      # noqa: N806 (all values of this build, in order)
    sha = shas[SUITE] if len(parts) == 1 else shas
    ref = load_ref(res)
    rf = load_refit(res, ref)
    sp = spikf()
    V = {v: {(ds, pl, s): new[(v, ds, pl, s)] for ds in DSS for pl in PLS for s in SEEDS} for v in VALS}
    o = dict(suite=SUITE if len(parts) == 1 else [p[0] for p in parts], sha=sha, values=list(VALS), per_value={}, ref={}, refit={}, spikf={})
    for v in VALS:
        M = V[v]
        cells = {f'{ds} {pl}': [cellmean(M, ds, pl, x) for x in ('mse', 'mae')] +
                 [st.stdev(M[(ds, pl, s)][x] for s in SEEDS) for x in ('mse', 'mae')] for ds in DSS for pl in PLS}
        o['per_value'][v] = dict(
            cells=cells,
            mean=[st.mean(c[i] for c in cells.values()) for i in (0, 1)],
            val=st.mean(M[k]['val_loss_best'] for k in M),
            energy=st.mean(M[k]['syn_energy_uJ'] for k in M),
            best_epoch={ds: st.mean(M[(ds, pl, s)]['best_epoch'] for pl in PLS for s in SEEDS) for ds in DSS},
            epochs={ds: st.mean(M[(ds, pl, s)]['epochs'] for pl in PLS for s in SEEDS) for ds in DSS},
            vs_hwd06=compare(M, ref),
            vs_spikf=[st.mean(sp[(ds, pl)][i] for ds in DSS for pl in PLS) - st.mean(c[i] for c in cells.values()) for i in (0, 1)],
            seeds={f'{ds} {pl}': [M[(ds, pl, s)]['mse'] for s in SEEDS] for ds in DSS for pl in PLS})
    rcells = {f'{ds} {pl}': [cellmean(ref, ds, pl, x) for x in ('mse', 'mae')] for ds in DSS for pl in PLS}
    o['ref'] = dict(cells=rcells, mean=[st.mean(c[i] for c in rcells.values()) for i in (0, 1)],
                    val=st.mean(r['val_loss_best'] for r in ref.values()), energy=st.mean(r['syn_energy_uJ'] for r in ref.values()))
    fcells = {f'{ds} {pl}': [st.mean(rf[(ds, pl, s)][i] for s in SEEDS) for i in (0, 1)] for ds in DSS for pl in PLS}
    o['refit'] = dict(cells=fcells, mean=[st.mean(c[i] for c in fcells.values()) for i in (0, 1)])
    o['spikf'] = dict(cells={f'{ds} {pl}': list(sp[(ds, pl)]) for ds in DSS for pl in PLS},
                      mean=[st.mean(sp[(ds, pl)][i] for ds in DSS for pl in PLS) for i in (0, 1)])
    pv = o['per_value']
    o['lowest_test_mse'] = min(VALS, key=lambda v: pv[v]['mean'][0])
    o['lowest_test_mae'] = min(VALS, key=lambda v: pv[v]['mean'][1])
    o['val_would_choose'] = min(VALS, key=lambda v: pv[v]['val'])
    if len(parts) > 1:                                                     # 2026-12-06 stage 1b (report only)
        o['vs_3'] = {v: compare(V[v], V['3']) for v in VALS if v != '3'}
        o['lowest_is_edge'] = o['lowest_test_mse'] == max(VALS, key=float)
    return o


def markdown(o):
    pv = o['per_value']
    VALS = o['values']                                                   # noqa: N806
    src = f'suite {o["suite"]}, sha {o["sha"]}' if isinstance(o['sha'], str) else 'suites ' + ' + '.join(f'{k} (sha {v})' for k, v in o['sha'].items())
    L = [f'# Head weight decay, stage 1{"" if isinstance(o["sha"], str) else " + 1b"} (generated by summarize_hwd.py; {src})', '',
         'pop LIF (나), patch 8 / stride 4, input 96, end-to-end with the head weights at weight decay v (body 0.06). Test MSE / MAE, '
         'cell = mean over seeds 42 / 7 / 2026; mean = mean of the 8 cells. hwd06 = the head at the body weight decay 0.06 (recipe so far, '
         'trained heads, stored runs); refit = those runs with the 12-02 head refit (weight decay 3, body frozen); SpikF = paper Table 12.', '',
         '## 8-cell means', '', '| row | MSE | MAE | val L1 (report only) | energy (µJ) |', '|---|---|---|---|---|']
    for v in VALS:
        L.append(f'| head wd {v} | {pv[v]["mean"][0]:.4f} | {pv[v]["mean"][1]:.4f} | {pv[v]["val"]:.4f} | {pv[v]["energy"]:.2f} |')
    L += [f'| hwd06 (stored) | {o["ref"]["mean"][0]:.4f} | {o["ref"]["mean"][1]:.4f} | {o["ref"]["val"]:.4f} | {o["ref"]["energy"]:.2f} |',
          f'| refit wd3 (stored) | {o["refit"]["mean"][0]:.4f} | {o["refit"]["mean"][1]:.4f} | - | {o["ref"]["energy"]:.2f} |',
          f'| SpikF paper | {o["spikf"]["mean"][0]:.4f} | {o["spikf"]["mean"][1]:.4f} | - | - |', '',
          f'Lowest test MSE: head wd {o["lowest_test_mse"]}; lowest test MAE: head wd {o["lowest_test_mae"]}; validation would choose '
          f'head wd {o["val_would_choose"]} (report only; the user chooses from the test values).', '',
          '## Each value vs hwd06 (24 pairs) and vs SpikF (8-cell means)', '',
          '| head wd | R (MSE) | lower / higher | verdict | margin MSE / MAE (hwd06 - v) | energy x | bar | SpikF - v (MSE / MAE) |',
          '|---|---|---|---|---|---|---|---|']
    for v in VALS:
        c = pv[v]['vs_hwd06']
        L.append(f'| {v} | {c["R"]:+.2f} % | {c["lower"]} / {c["higher"]} | {c["verdict"]} | {c["margin"][0]:+.5f} / {c["margin"][1]:+.5f} | '
                 f'{c["energy_x"]:.3f} | {c["bar"]} | {pv[v]["vs_spikf"][0]:+.5f} / {pv[v]["vs_spikf"][1]:+.5f} |')
    L += ['', '## Cells (MSE / MAE; head wd rows: mean ± std over 3 seeds)', '',
          '| cell | ' + ' | '.join(f'head wd {v}' for v in VALS) + ' | hwd06 | refit wd3 | SpikF |', '|---|' + '---|' * (len(VALS) + 3)]
    for ds in DSS:
        for pl in PLS:
            k = f'{ds} {pl}'
            L.append(f'| {k} | ' + ' | '.join(f'{pv[v]["cells"][k][0]:.4f} ± {pv[v]["cells"][k][2]:.4f} / {pv[v]["cells"][k][1]:.4f}' for v in VALS)
                     + f' | {o["ref"]["cells"][k][0]:.4f} / {o["ref"]["cells"][k][1]:.4f} | {o["refit"]["cells"][k][0]:.4f} / '
                     f'{o["refit"]["cells"][k][1]:.4f} | {o["spikf"]["cells"][k][0]:.3f} / {o["spikf"]["cells"][k][1]:.3f} |')
    L += ['', '## Per-seed test MSE (seeds 42, 7, 2026)', '', '| cell | ' + ' | '.join(f'head wd {v}' for v in VALS) + ' |', '|---|' + '---|' * len(VALS)]
    for ds in DSS:
        for pl in PLS:
            k = f'{ds} {pl}'
            L.append(f'| {k} | ' + ' | '.join(', '.join(f'{x:.4f}' for x in pv[v]['seeds'][k]) for v in VALS) + ' |')
    if 'vs_3' in o:
        L += ['', '## Report only: each value vs head wd 3 (24 pairs, same rule)', '', '| head wd | R (MSE) | lower / higher | verdict | '
              'margin MSE / MAE (3 - v) | energy x |', '|---|---|---|---|---|---|']
        for v, c in o['vs_3'].items():
            L.append(f'| {v} | {c["R"]:+.2f} % | {c["lower"]} / {c["higher"]} | {c["verdict"]} | {c["margin"][0]:+.5f} / {c["margin"][1]:+.5f} | '
                     f'{c["energy_x"]:.3f} |')
        L += ['', f'Lowest test MSE at the grid edge (largest value): {"yes" if o["lowest_is_edge"] else "no"}.']
    L += ['', '## Training length (mean over H96 / H720 and seeds): best epoch / epochs run', '',
          '| head wd | ' + ' | '.join(DSS) + ' |', '|---|' + '---|' * len(DSS)]
    for v in VALS:
        L.append(f'| {v} | ' + ' | '.join(f'{pv[v]["best_epoch"][ds]:.1f} / {pv[v]["epochs"][ds]:.1f}' for ds in DSS) + ' |')
    return '\n'.join(L) + '\n'


def main():
    res = os.path.join(HERE, 'results')
    five = '--five' in sys.argv[1:]                                        # 2026-12-06 stage 1b
    o = build(res, ((SUITE, VALS), (SUITE5, VALS5)) if five else ((SUITE, VALS),))
    md = markdown(o)
    name = 'flif-v1-ett-hwd5' if five else 'flif-v1-ett-hwd'
    open(os.path.join(res, f'{name}-summary.md'), 'w').write(md)
    json.dump(o, open(os.path.join(res, f'{name}-decision.json'), 'w'), indent=1)
    print(md)


if __name__ == '__main__':
    sys.exit(main())
