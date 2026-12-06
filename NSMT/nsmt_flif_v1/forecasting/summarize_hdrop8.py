"""MODI 2026-12-06 (head dropout 0.1 on all 8 ETT cells; user decision 12-06 "(가)"; pre-registered in docs/MODI_PROJECT_LOG.md).
Recipe = head wd 10 end-to-end (body weight decay 0.06, the flat head's weights at 10, no refit) + dropout 0.1 on the flat head input
during training. pop LIF (나) rd_pop_lif_memd, patch 8 / stride 4, input 96.
  new    H96: suite flif-v1-ett-hdrop0.1h96 (12 runs, this batch); H720: suite flif-v1-ett-hdrop0.1 (12 runs, stored, 12-06 19:46)
  base   dropout 0 = the stored head wd 10 runs of stage 1b (flif-v1-ett-hwd5, H96 + H720, 24 runs)
  gate   suite flif-v1-ett-hdrop8-repro, exactly two rows, each string-identical to its stored row in every field except time_s / sha /
         dir: G1 HWD 10 ETTh1 H96 seed 42 without dropout (vs flif-v1-ett-hwd5), G2 HWD 10 dropout 0.1 ETTh1 H720 seed 42 (vs
         flif-v1-ett-hdrop0.1); otherwise STOP (nothing judged)
Decision (pre-registered), 8 cells x 3 seeds = 24 pairs vs dropout 0: R = mean pair (MSE_0.1 / MSE_0 - 1), clear difference = |R| >= 1 %
with >= 16 / 24 pairs in that direction; adoption bar = 8-cell mean test MSE and MAE margins both >= 0.001 and energy <= 1.5x
(summarize_hwd.compare). Report only: the H96 half (12 pairs, same rule as summarize_hdrop), validation, cells, per-seed MSE (42, 7,
2026), best epoch, SpikF (paper Table 12), hwd06 / refit wd3 (stored). Any SKIP, missing / duplicate / extra row, override field, second
sha, non-finite value, run-folder reuse or failed gate stops.
usage (forecasting folder, snn_recall python): python summarize_hdrop8.py [--res results]
  -> <res>/flif-v1-ett-hdrop8-summary.md, <res>/flif-v1-ett-hdrop8-decision.json
"""
import argparse
import json
import math
import os
import statistics as st

import summarize_hdrop as S1
from summarize_hwd import DSS, PLS, POP, SEEDS, compare, load_new, load_ref, load_refit, num, rows, spikf, stop

HERE = os.path.dirname(os.path.abspath(__file__))
P = '0.1'
HWD = '10'
SU96 = 'flif-v1-ett-hdrop0.1h96'
GATE = 'flif-v1-ett-hdrop8-repro'
BASE = 'flif-v1-ett-hwd5'
K8 = [(ds, pl, s) for ds in DSS for pl in PLS for s in SEEDS]


def setup(d, pl):
    return (d.get('cond') == POP and d.get('pl') == pl and d.get('hwd') == HWD and d.get('seq_len') == '96' and d.get('wdx') == '1'
            and d.get('vpe') == '4' and d.get('pe') == '0' and not any(k in d for k in S1.OTHER))


def load96(res):
    out, shas, dirs = {}, set(), set()
    for d in rows(res, SU96):
        where = f'{SU96} {d.get("cond")} {d.get("ds")} {d.get("pl")} {d.get("seed")} drop {d.get("drop")}'
        if not setup(d, '96') or d.get('drop') != P:
            stop(f'{where}: unexpected row (cond / pl / hwd / drop / override / seq_len / wdx / vpe / pe)')
        k = (d.get('ds'), d.get('seed'))
        if k[0] not in DSS or k[1] not in SEEDS:
            stop(f'{where}: cell outside the grid')
        if k in out:
            stop(f'{where}: duplicate row')
        if (d['dir'] in dirs or f'/{SU96}/{k[0]}/p96/' not in d['dir'] or f'+{POP}_hwd{HWD}+seed{k[1]}+' not in d['dir']
                or not d['dir'].endswith(f'_wdx_hwd{HWD}_vpe4')):
            stop(f'{where}: run folder reused or outside the suite / without the _hwd tag: {d["dir"]}')
        dirs.add(d['dir']); shas.add(d['sha'])
        out[k] = num(d, where)
    if len(shas) != 1:
        stop(f'{SU96}: {len(shas)} code versions {sorted(shas)}')
    want = {(ds, s) for ds in DSS for s in SEEDS}
    if set(out) != want:
        stop(f'{SU96}: {len(out)} / {len(want)} runs; missing {sorted(want - set(out))[:6]}')
    return out, shas.pop(), dirs


def same(g, r, what):
    diff = sorted(k for k in set(g) | set(r) if k not in ('time_s', 'sha', 'dir') and g.get(k) != r.get(k))
    if diff:
        stop(f'gate {what}: differs from the stored run in {diff}: ' + '; '.join(f'{k} {r.get(k)} -> {g.get(k)}' for k in diff[:8]))
    return dict(fields=len(set(g) - {'time_s', 'sha', 'dir'}), mse=g['mse'], mae=g['mae'], sha_stored=r['sha'], sha=g['sha'])


def gate(res):
    got = rows(res, GATE)
    g1 = [d for d in got if setup(d, '96') and 'drop' not in d and d.get('ds') == 'ETTh1' and d.get('seed') == '42']
    g2 = [d for d in got if setup(d, '720') and d.get('drop') == P and d.get('ds') == 'ETTh1' and d.get('seed') == '42']
    if len(got) != 2 or len(g1) != 1 or len(g2) != 1:
        stop(f'{GATE}: {len(got)} rows ({len(g1)} G1, {len(g2)} G2); want exactly G1 (H96, no dropout) and G2 (H720, dropout {P})')
    r1 = [d for d in rows(res, BASE) if setup(d, '96') and 'drop' not in d and d.get('ds') == 'ETTh1' and d.get('seed') == '42']
    r2 = [d for d in rows(res, S1.SUITES[P]) if setup(d, '720') and d.get('drop') == P and d.get('ds') == 'ETTh1' and d.get('seed') == '42']
    if len(r1) != 1 or len(r2) != 1:
        stop(f'stored gate rows: {len(r1)} in {BASE}, {len(r2)} in {S1.SUITES[P]}')
    if g1[0]['sha'] != g2[0]['sha']:
        stop(f'gate rows from two code versions {g1[0]["sha"]} / {g2[0]["sha"]}')
    return dict(G1=same(g1[0], r1[0], 'G1 (H96, no dropout)'), G2=same(g2[0], r2[0], f'G2 (H720, dropout {P})'))


def m8(M, key):
    return st.mean(st.mean(M[(ds, pl, s)][key] for s in SEEDS) for ds in DSS for pl in PLS)


def build(res):
    g = gate(res)
    base8, base_sha = load_new(res, BASE, ('5', HWD))
    B = {k: base8[(HWD, *k)] for k in K8}
    a720, sha720, d720 = S1.load_drop(res, P)
    a96, sha96, d96 = load96(res)
    if sha96 != g['G1']['sha']:
        stop(f'{SU96} sha {sha96} != gate sha {g["G1"]["sha"]}')
    bd = {v['dir'] for v in B.values()}
    if (d96 & d720) or ((d96 | d720) & bd):
        stop('run folder shared between suites')
    A = {**{(ds, '96', s): a96[(ds, s)] for ds in DSS for s in SEEDS}, **{(ds, '720', s): a720[(ds, s)] for ds in DSS for s in SEEDS}}
    ref8 = load_ref(res)
    rf8 = load_refit(res, ref8)
    sp = spikf()
    o = dict(gate=g, base_suite=BASE, base_sha=base_sha, suites={'96': SU96, '720': S1.SUITES[P]}, sha={'96': sha96, '720': sha720},
             rows={}, half={}, cells={}, seeds={}, train_len={})
    for name, M in (('0', B), (P, A)):
        o['rows'][name] = dict(mse=m8(M, 'mse'), mae=m8(M, 'mae'), val=m8(M, 'val_loss_best'), energy=m8(M, 'syn_energy_uJ'))
        o['cells'][name] = {f'{ds} {pl}': [st.mean(M[(ds, pl, s)][x] for s in SEEDS) for x in ('mse', 'mae')] +
                            [st.stdev(M[(ds, pl, s)]['mse'] for s in SEEDS)] for ds in DSS for pl in PLS}
        o['seeds'][name] = {f'{ds} {pl}': [M[(ds, pl, s)]['mse'] for s in SEEDS] for ds in DSS for pl in PLS}
        o['train_len'][name] = {f'{ds} {pl}': [st.mean(M[(ds, pl, s)][x] for s in SEEDS) for x in ('best_epoch', 'epochs')]
                                for ds in DSS for pl in PLS}
    o['decision'] = compare(A, B)
    for pl in PLS:
        o['half'][pl] = S1.compare({(ds, s): A[(ds, pl, s)] for ds in DSS for s in SEEDS}, {(ds, s): B[(ds, pl, s)] for ds in DSS for s in SEEDS})
    o['spikf'] = dict(cells={f'{ds} {pl}': list(sp[(ds, pl)]) for ds in DSS for pl in PLS},
                      mse=st.mean(sp[k][0] for k in sp), mae=st.mean(sp[k][1] for k in sp))
    o['hwd06'] = dict(mse=st.mean(st.mean(ref8[(ds, pl, s)]['mse'] for s in SEEDS) for ds in DSS for pl in PLS),
                      mae=st.mean(st.mean(ref8[(ds, pl, s)]['mae'] for s in SEEDS) for ds in DSS for pl in PLS))
    o['refit'] = dict(cells={f'{ds} {pl}': [st.mean(rf8[(ds, pl, s)][i] for s in SEEDS) for i in (0, 1)] for ds in DSS for pl in PLS})
    o['refit']['mse'] = st.mean(v[0] for v in o['refit']['cells'].values())
    o['refit']['mae'] = st.mean(v[1] for v in o['refit']['cells'].values())
    for r in o['rows'].values():
        r['spikf_minus'] = [o['spikf']['mse'] - r['mse'], o['spikf']['mae'] - r['mae']]
    o['val_would_choose'] = min(o['rows'], key=lambda p: o['rows'][p]['val'])
    for x in list(o['rows'].values()) + [o['decision']] + list(o['half'].values()):
        for v in x.values():
            if isinstance(v, float) and not math.isfinite(v):
                stop(f'non-finite summary value {x}')
    return o


def nm(p):
    return 'dropout 0 (head wd 10, stored)' if p == '0' else f'dropout {p}'


def markdown(o):
    g1, g2 = o['gate']['G1'], o['gate']['G2']
    L = [f'# Head dropout 0.1 on all 8 ETT cells (generated by summarize_hdrop8.py; H96 suite {o["suites"]["96"]} sha {o["sha"]["96"]}, '
         f'H720 suite {o["suites"]["720"]} sha {o["sha"]["720"]})', '',
         'pop LIF (나), patch 8 / stride 4, input 96; end-to-end with the head weights at weight decay 10 (body 0.06) and dropout 0.1 on '
         'the head input during training. Test MSE / MAE, cell = mean over seeds 42 / 7 / 2026; mean = mean of the 8 cells. Dropout 0 = '
         f'the stored stage-1b head wd 10 runs ({o["base_suite"]}, sha {o["base_sha"]}).', '',
         f'Gate: G1 (H96, no dropout) {g1["fields"]} fields identical (mse {g1["mse"]}, sha {g1["sha_stored"]} -> {g1["sha"]}); '
         f'G2 (H720, dropout 0.1) {g2["fields"]} fields identical (mse {g2["mse"]}, sha {g2["sha_stored"]} -> {g2["sha"]}).', '',
         '## 8-cell means', '', '| row | MSE | MAE | val L1 (report only) | energy (µJ) | SpikF - row (MSE / MAE) |', '|---|---|---|---|---|---|']
    for p, r in o['rows'].items():
        L.append(f'| {nm(p)} | {r["mse"]:.4f} | {r["mae"]:.4f} | {r["val"]:.4f} | {r["energy"]:.2f} | '
                 f'{r["spikf_minus"][0]:+.5f} / {r["spikf_minus"][1]:+.5f} |')
    L.append(f'| hwd06 (stored) | {o["hwd06"]["mse"]:.4f} | {o["hwd06"]["mae"]:.4f} | - | - | - |')
    L.append(f'| refit wd3 (stored) | {o["refit"]["mse"]:.4f} | {o["refit"]["mae"]:.4f} | - | - | - |')
    L.append(f'| SpikF paper | {o["spikf"]["mse"]:.4f} | {o["spikf"]["mae"]:.4f} | - | - | - |')
    c = o['decision']
    L += ['', f'Validation would choose: {nm(o["val_would_choose"])} (report only).', '',
          '## Decision: dropout 0.1 vs dropout 0 (24 pairs)', '',
          '| R (MSE) | lower / higher | verdict | margin MSE / MAE (p0 - p) | energy x | bar |', '|---|---|---|---|---|---|',
          f'| {c["R"]:+.2f} % | {c["lower"]} / {c["higher"]} | {c["verdict"]} | {c["margin"][0]:+.5f} / {c["margin"][1]:+.5f} | '
          f'{c["energy_x"]:.3f} | {c["bar"]} |', '', '## Report only: each horizon (12 pairs, same rule)', '',
          '| horizon | R (MSE) | lower / higher | verdict | margin MSE / MAE | energy x | bar |', '|---|---|---|---|---|---|---|']
    for pl, h in o['half'].items():
        L.append(f'| H{pl} | {h["R"]:+.2f} % | {h["lower"]} / {h["higher"]} | {h["verdict"]} | {h["margin"][0]:+.5f} / '
                 f'{h["margin"][1]:+.5f} | {h["energy_x"]:.3f} | {h["bar"]} |')
    L += ['', '## Cells (MSE ± std / MAE)', '', '| cell | dropout 0 | dropout 0.1 | refit wd3 | SpikF |', '|---|---|---|---|---|']
    for k in o['cells']['0']:
        a, b = o['cells']['0'][k], o['cells'][P][k]
        L.append(f'| {k} | {a[0]:.4f} ± {a[2]:.4f} / {a[1]:.4f} | {b[0]:.4f} ± {b[2]:.4f} / {b[1]:.4f} | '
                 f'{o["refit"]["cells"][k][0]:.4f} / {o["refit"]["cells"][k][1]:.4f} | {o["spikf"]["cells"][k][0]:.3f} / '
                 f'{o["spikf"]["cells"][k][1]:.3f} |')
    L += ['', '## Per-seed test MSE (seeds 42, 7, 2026)', '', '| cell | dropout 0 | dropout 0.1 |', '|---|---|---|']
    for k in o['seeds']['0']:
        L.append(f'| {k} | ' + ' | '.join(', '.join(f'{x:.4f}' for x in o['seeds'][p][k]) for p in ('0', P)) + ' |')
    L += ['', '## Training length (mean over seeds): best epoch / epochs run', '', '| cell | dropout 0 | dropout 0.1 |', '|---|---|---|']
    for k in o['train_len']['0']:
        L.append(f'| {k} | ' + ' | '.join(f'{o["train_len"][p][k][0]:.1f} / {o["train_len"][p][k][1]:.1f}' for p in ('0', P)) + ' |')
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', default=os.path.join(HERE, 'results'))
    a = ap.parse_args()
    o = build(a.res)
    open(os.path.join(a.res, 'flif-v1-ett-hdrop8-summary.md'), 'w').write(markdown(o))
    json.dump(o, open(os.path.join(a.res, 'flif-v1-ett-hdrop8-decision.json'), 'w'), indent=1)
    print(markdown(o))


if __name__ == '__main__':
    main()
