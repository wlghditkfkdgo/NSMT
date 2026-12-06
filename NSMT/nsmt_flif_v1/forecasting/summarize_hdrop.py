"""MODI 2026-12-06 (head dropout, light test; user decision 12-06 "1. 우리의 목표는 end-to-end 학습이야. 2. dropout을 가볍게 시험해보자.
4개의 ETT 데이터셋에서 H=720만 end-to-end로 학습 후 test 성능을 비교해줘."; pre-registered in docs/MODI_PROJECT_LOG.md).
End-to-end recipe of head weight decay stage 1b at head wd 10 (body weight decay 0.06, the flat head's weights at 10, no refit) plus
dropout p on the flat head's input during training. pop LIF (나) rd_pop_lif_memd, patch 8 / stride 4, input 96, H720 only,
ETTh1 / ETTh2 / ETTm1 / ETTm2 x seeds 42 / 7 / 2026, p in {0.1, 0.3} (suites flif-v1-ett-hdrop0.1 / -hdrop0.3, 24 runs).
  gate   suite flif-v1-ett-hdrop-repro: exactly one row, HWD 10 ETTh1 H720 seed 42 without dropout, string-identical to the stored
         stage-1b row (flif-v1-ett-hwd5) in every field except time_s / sha / dir; otherwise STOP (nothing judged)
  base   p = 0: the stored stage-1b head wd 10 H720 rows (flif-v1-ett-hwd5, 12 runs)
Per p (pre-registered): 4-cell mean test MSE / MAE (cell = 3-seed mean); against p = 0 (12 pairs): R = mean pair (MSE_p / MSE_0 - 1),
clear difference = |R| >= 1 % with >= 8 / 12 pairs in that direction, margins = p0 - p of the 4-cell means, adoption bar = both margins
>= 0.001 and energy <= 1.5x. Report only: validation (val L1 at the best checkpoint), cells, per-seed MSE (42, 7, 2026), best epoch,
SpikF H720 (paper Table 12), hwd06 and refit wd3 H720 rows (stored). Any SKIP, missing / duplicate / extra row, override field, second
sha, non-finite value, run-folder reuse or failed gate stops.
usage (forecasting folder, snn_recall python): python summarize_hdrop.py [--res results]
  -> <res>/flif-v1-ett-hdrop-summary.md, <res>/flif-v1-ett-hdrop-decision.json
"""
import argparse
import json
import math
import os
import statistics as st

from summarize_hwd import DSS, POP, SEEDS, fin, load_new, load_ref, load_refit, num, rows, spikf, stop

HERE = os.path.dirname(os.path.abspath(__file__))
PL = '720'
PS = ('0.1', '0.3')
SUITES = {p: f'flif-v1-ett-hdrop{p}' for p in PS}
GATE = 'flif-v1-ett-hdrop-repro'
BASE = 'flif-v1-ett-hwd5'
HWD = '10'
OTHER = ('emb', 'tl', 'lr', 'wd', 'bs', 'wu', 'auxs', 'head', 'hrank', 'pt', 'taulr', 'dhtau', 'dhlr', 'patch', 'stride')
KEYS = [(ds, s) for ds in DSS for s in SEEDS]


def setup(d):
    return (d.get('cond') == POP and d.get('pl') == PL and d.get('hwd') == HWD and d.get('seq_len') == '96' and d.get('wdx') == '1'
            and d.get('vpe') == '4' and d.get('pe') == '0' and not any(k in d for k in OTHER))


def load_drop(res, p):
    suite = SUITES[p]
    out, shas, dirs = {}, set(), set()
    for d in rows(res, suite):
        where = f'{suite} {d.get("cond")} {d.get("ds")} {d.get("pl")} {d.get("seed")} drop {d.get("drop")}'
        if not setup(d) or d.get('drop') != p:
            stop(f'{where}: unexpected row (cond / pl / hwd / drop / override / seq_len / wdx / vpe / pe)')
        k = (d.get('ds'), d.get('seed'))
        if k[0] not in DSS or k[1] not in SEEDS:
            stop(f'{where}: cell outside the grid')
        if k in out:
            stop(f'{where}: duplicate row')
        if (d['dir'] in dirs or f'/{suite}/{k[0]}/p{PL}/' not in d['dir'] or f'+{POP}_hwd{HWD}+seed{k[1]}+' not in d['dir']
                or not d['dir'].endswith(f'_wdx_hwd{HWD}_vpe4')):
            stop(f'{where}: run folder reused or outside the suite / without the _hwd tag: {d["dir"]}')
        dirs.add(d['dir']); shas.add(d['sha'])
        out[k] = num(d, where)
    if len(shas) != 1:
        stop(f'{suite}: {len(shas)} code versions {sorted(shas)}')
    if set(out) != set(KEYS):
        stop(f'{suite}: {len(out)} / {len(KEYS)} runs; missing {sorted(set(KEYS) - set(out))[:6]}')
    return out, shas.pop(), dirs


def gate(res):
    got = rows(res, GATE)
    if len(got) != 1:
        stop(f'{GATE}: {len(got)} rows, want 1')
    g = got[0]
    if not (setup(g) and 'drop' not in g and g.get('ds') == 'ETTh1' and g.get('seed') == '42'):
        stop(f'{GATE}: not the HWD 10 ETTh1 H720 seed 42 row without dropout')
    ref = [d for d in rows(res, BASE) if setup(d) and 'drop' not in d and d.get('ds') == 'ETTh1' and d.get('seed') == '42']
    if len(ref) != 1:
        stop(f'{BASE}: {len(ref)} stored rows for HWD 10 ETTh1 H720 seed 42')
    r = ref[0]
    diff = sorted(k for k in set(g) | set(r) if k not in ('time_s', 'sha', 'dir') and g.get(k) != r.get(k))
    if diff:
        stop(f'gate: differs from the stored run in {diff}: ' + '; '.join(f'{k} {r.get(k)} -> {g.get(k)}' for k in diff[:8]))
    return dict(fields=len(set(g) - {'time_s', 'sha', 'dir'}), mse=g['mse'], mae=g['mae'], sha_stored=r['sha'], sha=g['sha'], dir=g['dir'])


def cm(M, ds, key):
    return st.mean(M[(ds, s)][key] for s in SEEDS)


def mean4(M, key):
    return st.mean(cm(M, ds, key) for ds in DSS)


def compare(A, B):
    """A = candidate, B = reference; 12 pairs (dataset x seed) at H720"""
    r = [A[k]['mse'] / B[k]['mse'] - 1 for k in KEYS]
    R = 100 * st.mean(r)
    lower, higher = sum(x < 0 for x in r), sum(x > 0 for x in r)
    need = math.ceil(2 * len(KEYS) / 3)
    verdict = 'better' if R <= -1 and lower >= need else 'worse' if R >= 1 and higher >= need else 'no clear difference'
    m = [mean4(B, x) - mean4(A, x) for x in ('mse', 'mae')]
    e = st.mean(A[k]['syn_energy_uJ'] for k in KEYS) / st.mean(B[k]['syn_energy_uJ'] for k in KEYS)
    bar = 'pass' if m[0] >= 0.001 and m[1] >= 0.001 and e <= 1.5 else 'fail'
    return dict(R=R, lower=lower, higher=higher, n=len(KEYS), need=need, verdict=verdict, margin=m, energy_x=e, bar=bar)


def build(res):
    g = gate(res)
    base8, base_sha = load_new(res, BASE, ('5', HWD))
    B = {(ds, s): base8[(HWD, ds, PL, s)] for ds, s in KEYS}
    V, shas, alld = {}, {}, {v['dir'] for v in B.values()}
    for p in PS:
        V[p], shas[p], dirs = load_drop(res, p)
        if dirs & alld:
            stop(f'{SUITES[p]}: run folder shared with another suite')
        alld |= dirs
    if len(set(shas.values()) | {g['sha']}) != 1:
        stop(f'new runs: more than one code version (gate {g["sha"]}, suites {shas})')
    ref8 = load_ref(res)
    rf8 = load_refit(res, ref8)
    sp = spikf()
    rows_ = {'0': B, **V}
    o = dict(gate=g, base_suite=BASE, base_sha=base_sha, suites=SUITES, sha=g['sha'], ps=list(PS), rows={}, cells={}, seeds={},
             train_len={}, per_p={}, spikf={}, hwd06={}, refit={})
    for p, M in rows_.items():
        o['rows'][p] = dict(mse=mean4(M, 'mse'), mae=mean4(M, 'mae'), val=mean4(M, 'val_loss_best'), energy=mean4(M, 'syn_energy_uJ'))
        o['cells'][p] = {ds: [cm(M, ds, 'mse'), cm(M, ds, 'mae'), st.stdev(M[(ds, s)]['mse'] for s in SEEDS)] for ds in DSS}
        o['seeds'][p] = {ds: [M[(ds, s)]['mse'] for s in SEEDS] for ds in DSS}
        o['train_len'][p] = {ds: [cm(M, ds, 'best_epoch'), cm(M, ds, 'epochs')] for ds in DSS}
    for p in PS:
        o['per_p'][p] = compare(V[p], B)
    o['spikf'] = dict(cells={ds: list(sp[(ds, PL)]) for ds in DSS}, mse=st.mean(sp[(ds, PL)][0] for ds in DSS),
                      mae=st.mean(sp[(ds, PL)][1] for ds in DSS))
    o['hwd06'] = dict(cells={ds: [st.mean(ref8[(ds, PL, s)][x] for s in SEEDS) for x in ('mse', 'mae')] for ds in DSS})
    o['refit'] = dict(cells={ds: [st.mean(rf8[(ds, PL, s)][i] for s in SEEDS) for i in (0, 1)] for ds in DSS})
    for k in ('hwd06', 'refit'):
        o[k]['mse'] = st.mean(v[0] for v in o[k]['cells'].values())
        o[k]['mae'] = st.mean(v[1] for v in o[k]['cells'].values())
    for p in rows_:
        o['rows'][p]['spikf_minus'] = [o['spikf']['mse'] - o['rows'][p]['mse'], o['spikf']['mae'] - o['rows'][p]['mae']]
    order = ['0', *PS]
    o['lowest_test_mse'] = min(order, key=lambda p: o['rows'][p]['mse'])
    o['lowest_test_mae'] = min(order, key=lambda p: o['rows'][p]['mae'])
    o['val_would_choose'] = min(order, key=lambda p: o['rows'][p]['val'])
    o['lowest_is_edge'] = o['lowest_test_mse'] == PS[-1]
    for x in [o['gate']] + list(o['rows'].values()) + list(o['per_p'].values()):
        for v in x.values():
            if isinstance(v, float) and not math.isfinite(v):
                stop(f'non-finite summary value {x}')
    return o


def name(p):
    return 'dropout 0 (head wd 10, stored)' if p == '0' else f'dropout {p}'


def markdown(o):
    L = [f'# Head dropout, light test (generated by summarize_hdrop.py; suites {", ".join(o["suites"].values())}, sha {o["sha"]})', '',
         'pop LIF (나), patch 8 / stride 4, input 96, H720 only; end-to-end with the head weights at weight decay 10 (body 0.06) and '
         'dropout p on the head input during training. Test MSE / MAE, cell = mean over seeds 42 / 7 / 2026; mean = mean of the 4 cells. '
         f'Dropout 0 = the stored stage-1b head wd 10 runs ({o["base_suite"]}, sha {o["base_sha"]}).', '',
         f'Gate: HWD 10 ETTh1 H720 seed 42 without dropout reproduced the stored run ({o["gate"]["fields"]} fields identical, mse '
         f'{o["gate"]["mse"]}, mae {o["gate"]["mae"]}, sha {o["gate"]["sha_stored"]} -> {o["gate"]["sha"]}).', '',
         '## 4-cell means (H720)', '', '| row | MSE | MAE | val L1 (report only) | energy (µJ) | SpikF - row (MSE / MAE) |',
         '|---|---|---|---|---|---|']
    for p, r in o['rows'].items():
        L.append(f'| {name(p)} | {r["mse"]:.4f} | {r["mae"]:.4f} | {r["val"]:.4f} | {r["energy"]:.2f} | '
                 f'{r["spikf_minus"][0]:+.5f} / {r["spikf_minus"][1]:+.5f} |')
    L.append(f'| hwd06 (stored) | {o["hwd06"]["mse"]:.4f} | {o["hwd06"]["mae"]:.4f} | - | - | - |')
    L.append(f'| refit wd3 (stored) | {o["refit"]["mse"]:.4f} | {o["refit"]["mae"]:.4f} | - | - | - |')
    L.append(f'| SpikF paper | {o["spikf"]["mse"]:.4f} | {o["spikf"]["mae"]:.4f} | - | - | - |')
    L += ['', f'Lowest test MSE: {name(o["lowest_test_mse"])}; lowest test MAE: {name(o["lowest_test_mae"])}; validation would choose '
          f'{name(o["val_would_choose"])} (report only). Lowest test MSE at the grid edge (0.3): {"yes" if o["lowest_is_edge"] else "no"}.',
          '', '## Each dropout vs dropout 0 (12 pairs)', '',
          '| dropout | R (MSE) | lower / higher | verdict | margin MSE / MAE (p0 - p) | energy x | bar |', '|---|---|---|---|---|---|---|']
    for p, c in o['per_p'].items():
        L.append(f'| {p} | {c["R"]:+.2f} % | {c["lower"]} / {c["higher"]} | {c["verdict"]} | {c["margin"][0]:+.5f} / '
                 f'{c["margin"][1]:+.5f} | {c["energy_x"]:.3f} | {c["bar"]} |')
    L += ['', '## Cells (MSE ± std / MAE)', '', '| dataset H720 | ' + ' | '.join(name(p) for p in o['cells']) + ' | hwd06 | refit wd3 | SpikF |',
          '|---' * (len(o['cells']) + 4) + '|']
    for ds in DSS:
        L.append(f'| {ds} | ' + ' | '.join(f'{c[ds][0]:.4f} ± {c[ds][2]:.4f} / {c[ds][1]:.4f}' for c in o['cells'].values())
                 + f' | {o["hwd06"]["cells"][ds][0]:.4f} / {o["hwd06"]["cells"][ds][1]:.4f} | {o["refit"]["cells"][ds][0]:.4f} / '
                 f'{o["refit"]["cells"][ds][1]:.4f} | {o["spikf"]["cells"][ds][0]:.3f} / {o["spikf"]["cells"][ds][1]:.3f} |')
    L += ['', '## Per-seed test MSE (seeds 42, 7, 2026)', '', '| dataset H720 | ' + ' | '.join(name(p) for p in o['seeds']) + ' |',
          '|---' * (len(o['seeds']) + 1) + '|']
    for ds in DSS:
        L.append(f'| {ds} | ' + ' | '.join(', '.join(f'{x:.4f}' for x in s[ds]) for s in o['seeds'].values()) + ' |')
    L += ['', '## Training length (mean over seeds): best epoch / epochs run', '', '| row | ' + ' | '.join(DSS) + ' |',
          '|---' * (len(DSS) + 1) + '|']
    for p, t in o['train_len'].items():
        L.append(f'| {name(p)} | ' + ' | '.join(f'{t[ds][0]:.1f} / {t[ds][1]:.1f}' for ds in DSS) + ' |')
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', default=os.path.join(HERE, 'results'))
    a = ap.parse_args()
    o = build(a.res)
    open(os.path.join(a.res, 'flif-v1-ett-hdrop-summary.md'), 'w').write(markdown(o))
    json.dump(o, open(os.path.join(a.res, 'flif-v1-ett-hdrop-decision.json'), 'w'), indent=1)
    print(markdown(o))


if __name__ == '__main__':
    main()
