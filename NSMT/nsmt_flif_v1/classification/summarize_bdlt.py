"""MODI 2026-11-30 (user decision 11-30: "1. 둘 다 2. 평균, 합, 방향별 BN 후 합, 방향마다 채널 절반 concat, 채널별 gate 3. MIT-BIH, ETT 일부
먼저 4. (f-LIF) 뺌 5. 역방향 입력 투영 공유"; pre-registered in docs/MODI_PROJECT_LOG.md 2026-11-30): pre-registered reading of the MUX-free
bidirectional Neocortex (5 membrane merges) and the learnable-tau Neocortex on MIT-BIH (LIF, pop LIF) and ETT (pop LIF, patch 32).

Rows (fail closed: every needed row once, the settings below, finite values, no SKIP, one code sha per new suite and the same sha in both,
no unexpected row in a new suite):
  new  flif-v1-mitbih-bdlt  rd_<lif|pop_lif>_memd_<v> x seeds 42 / 7 / 2026, v in VAR; reproductions rd_pop_lif_memd / rd_lif_memd seed 42;
                            epochs 30, lr 0.01, val 0, wdx 1, pe 0, aux 0, dataset MITBIH
       flif-v1-ett-bdlt     rd_pop_lif_memd_<v> x ETTh2 / ETTm2 x H96 / H720 x 3 seeds; reproduction rd_pop_lif_memd ETTh2 H96 seed 42;
                            patch 32 (stride 16), pe 0, wdx 1, vpe 4, seq_len 96, no emb / tl / lr / stride / pt / bs / wu
  stored unidirectional base and Spikformer(DE): MIT-BIH summarize_rd.load_mitbih (rd + r1 suites); ETT tuned pop LIF (나) patch 32
       (flif-v1-ett-memdtune, as summarize_taum 'current') and Spikformer(DE) patch 32 (flif-v1-ett-p32 spkall_lif).
Reproduction gate: each reproduction row must equal the stored row in every field except time_s / sha / dir / out (string-identical);
otherwise STOP (the stored rows are then not valid pairs).
Comparisons (pairs: MIT-BIH seeds, ETT cell x seed), summarize_rd.clear and summarize_rd.adoption:
  V-uni  <n>_<v> vs the unidirectional fixed-tau <n> (stored)   V-SF  <n>_<v> vs Spikformer(DE)
  checks bdsum vs bdmean, bdgate vs bdmean (predicted: no clear difference)
  clear difference: MIT-BIH mean >= +0.5 %p and >= 2/3; ETT R <= -1 % and >= 8/12 (worse mirrored).
  adoption bar (user 11-27): MIT-BIH mean gain >= +0.1 %p, ETT margins >= 0.001 on MSE and MAE; energy (syops) <= 1.5x.
Decisions (per task and neuron):
  bidirectional: "shown" iff the PRIMARY merge (bdmean, fixed before the runs) passes the adoption bar against the unidirectional model.
    Other merges that pass are listed as "candidate (chosen on test)"; on ETT the merge with the lowest validation loss is also named
    (validation-selected, report only).
  learnable tau: "adopt" iff ltau passes the adoption bar against the fixed-tau model.
Report only: the elementwise merge operations syops does not count (per token and channel: mean 2, sum 1, bnsum 1 add (its BNs are
counted), half 0, gate 7), as energy at 4.6 pJ each (upper bound) next to syops; the learned time constants (tau_report_bdlt.py).
Writes classification/results/flif-v1-cls-bdlt/{summary.md, decision.json}.
usage (classification folder): python summarize_bdlt.py [--root <nsmt_flif_v1 copy>] [--no-tau]
"""
import argparse
import json
import math
import os

import numpy as np

import summarize_rd as SR

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = ('42', '7', '2026')
CELLS = SR.CELLS
VAR = ('bdmean', 'bdsum', 'bdbnsum', 'bdhalf', 'bdgate', 'ltau')
BIDIR = VAR[:5]
PRIMARY = 'bdmean'
NEW = {'mitbih': 'flif-v1-mitbih-bdlt', 'ett': 'flif-v1-ett-bdlt'}
NEU = {'mitbih': ('pop_lif', 'lif'), 'ett': ('pop_lif',)}
SKIPK = ('time_s', 'sha', 'dir', 'out')
MERGE_OPS = {'bdmean': 2, 'bdsum': 1, 'bdbnsum': 1, 'bdhalf': 0, 'bdgate': 7, 'ltau': 0}
ELEMS = {'mitbih': 11 * 384, 'ett': 7 * 6 * 64}      # token x channel elements of the query input per sample (= q_bn ops / 2)
E_OP_UJ = 4.6e-6
VNAME = {'bdmean': 'bidirectional, mean', 'bdsum': 'bidirectional, sum', 'bdbnsum': 'bidirectional, BN per direction + sum',
         'bdhalf': 'bidirectional, half-width concat', 'bdgate': 'bidirectional, per-channel gate', 'ltau': 'learnable tau'}
TASKN = {'mitbih': 'MIT-BIH', 'ett': 'ETT (ETTh2 / ETTm2 x H96 / H720, patch 32)'}


def stop(msg):
    raise SystemExit(f'STOP: {msg}')


def mname(m):
    if m == 'SF':
        return 'Spikformer(DE)'
    n, _, v = m.partition(':')
    return ('pop LIF' if n == 'pop_lif' else 'LIF') + (f' {VNAME[v]}' if v else ' unidirectional, fixed tau')


def cond(m):
    n, _, v = m.partition(':')
    return f'rd_{n}_memd' + (f'_{v}' if v else '')


def repro(stored, new, label):
    ks = set(stored) | set(new)
    diff = sorted(k for k in ks if k not in SKIPK and stored.get(k) != new.get(k))
    if diff:
        stop(f'{label} reproduction differs from the stored row in {diff[:6]} '
             f'({", ".join(f"{k}: {stored.get(k)} vs {new.get(k)}" for k in diff[:3])})')
    return len(ks - set(SKIPK))


def load_new_mitbih(root):
    rows = SR.read(os.path.join(root, 'classification', 'results', NEW['mitbih'], 'raw.txt'))
    want = {(cond(f'{n}:{v}'), s) for n in NEU['mitbih'] for v in VAR for s in SEEDS} | {('rd_pop_lif_memd', '42'), ('rd_lif_memd', '42')}
    got, sh = {}, set()
    for r in rows:
        key = (r['cond'], r['seed'])
        if key not in want:
            stop(f'unexpected row {key} in {NEW["mitbih"]}')
        if key in got:
            stop(f'duplicate {key} ({NEW["mitbih"]})')
        bad = {k: r.get(k) for k, v in (('epochs', '30'), ('lr', '0.01'), ('val', '0'), ('wdx', '1'), ('pe', '0'), ('dataset', 'MITBIH'),
                                         ('aux', '0')) if r.get(k) != v}
        if bad:
            stop(f'{key} settings {bad}')
        SR.finite(r, ('f1', 'overall_acc', 'syn_energy_uJ', 'firing_rate', 'rho_neo'), key)
        got[key] = r; sh.add(r['sha'])
    miss = sorted(want - set(got))
    if miss:
        stop(f'{NEW["mitbih"]} missing {miss[:4]} ({len(miss)})')
    if len(sh) != 1:
        stop(f'{NEW["mitbih"]} code versions {sorted(sh)}')
    return got, sh.pop()


def ett_rows(root, suite):
    return SR.read(os.path.join(root, 'forecasting', 'results', suite, 'raw.txt'))


def load_ett(root):
    """-> (Task over the 12 (ds, pl, seed) pairs with conds rd_pop_lif_memd[_v] and spkall_lif, new sha, reproduction field count)."""
    plain = lambda d: not any(k in d for k in ('emb', 'tl', 'lr', 'stride', 'pt', 'bs', 'wu'))
    want_pairs = {(ds, pl, s) for ds, pl in CELLS for s in SEEDS}
    T = {}

    def take(rows, c, label, keep):
        got = {}
        for d in rows:
            if d['cond'] == c and keep(d):
                k = (d['ds'], d['pl'], d['seed'])
                if k in got:
                    stop(f'duplicate {label} {k}')
                SR.finite(d, ('mse', 'mae', 'syn_energy_uJ', 'val_loss_best'), (label,) + k)
                got[k] = d
        if set(got) != want_pairs:
            stop(f'{label} has {len(got)} runs, missing {sorted(want_pairs - set(got))[:3]}')
        for k, d in got.items():
            T[(c,) + k] = d
        return got
    base = take(ett_rows(root, 'flif-v1-ett-memdtune'), 'rd_pop_lif_memd', 'stored pop LIF (나) patch 32',
                lambda d: d.get('patch') == '32' and plain(d))
    take(ett_rows(root, 'flif-v1-ett-p32'), 'spkall_lif', 'Spikformer(DE) patch 32', lambda d: d.get('patch') == '32')
    new = ett_rows(root, NEW['ett'])
    allowed = {cond(f'pop_lif:{v}') for v in VAR} | {'rd_pop_lif_memd'}
    sh = set()
    for d in new:
        if d['cond'] not in allowed:
            stop(f'unexpected cond {d["cond"]} in {NEW["ett"]}')
        bad = {k: d.get(k) for k, v in (('patch', '32'), ('pe', '0'), ('wdx', '1'), ('vpe', '4'), ('seq_len', '96')) if d.get(k) != v}
        if bad or not plain(d):
            stop(f'{NEW["ett"]} row {d["cond"]} {d.get("ds")} {d.get("pl")} {d.get("seed")} settings {bad or "extra override"}')
        SR.finite(d, ('rho_neo',), d['cond'])
        sh.add(d['sha'])
    if len(sh) != 1:
        stop(f'{NEW["ett"]} code versions {sorted(sh)}')
    for v in VAR:
        take(new, cond(f'pop_lif:{v}'), f'{NEW["ett"]} {v}', lambda d: True)
    rep = [d for d in new if d['cond'] == 'rd_pop_lif_memd']
    if len(rep) != 1 or (rep[0]['ds'], rep[0]['pl'], rep[0]['seed']) != ('ETTh2', '96', '42'):
        stop(f'{NEW["ett"]}: need exactly one reproduction row rd_pop_lif_memd ETTh2 H96 seed 42, got {len(rep)}')
    nrep = repro(base[('ETTh2', '96', '42')], rep[0], 'ETT')
    t = SR.Task('ett', T, cond, [(ds, pl, s) for ds, pl in CELLS for s in SEEDS], {NEW['ett']: sorted(sh)})
    return t, sh.pop(), nrep


def compare(task, t, A, B):
    met = SR.metric(task)
    va = t.values(A, met) * (1 if task == 'ett' else 100)
    vb = t.values(B, met) * (1 if task == 'ett' else 100)
    cl = SR.clear(task, va, vb)
    ad = SR.adoption(task, t, A, ref=B)
    out = dict(A=A, B=B, stat=cl['stat'], unit=cl['unit'], positive=cl['pos'], n=cl['n'], verdict=cl['verdict'],
               energy_x=ad['energy_x'], adoption=ad['adoption'])
    out.update({k: ad[k] for k in ('gain', 'margin_mse', 'margin_mae') if k in ad})
    for k in ('stat', 'energy_x') + tuple(k for k in ('gain', 'margin_mse', 'margin_mae') if k in out):
        if not math.isfinite(out[k]):
            stop(f'non-finite {k} in {A} vs {B}')
    return out


def fmt_cmp(task, c):
    gain = f"{c['gain']:+.2f} %p" if task != 'ett' else f"{c['margin_mse']:+.4f} / {c['margin_mae']:+.4f}"
    stat = f"{c['stat']:+.2f} %p" if task != 'ett' else f"R {c['stat']:+.2f} %"
    return f"{stat} | {c['positive']}/{c['n']} | {c['verdict']} | {gain} | {c['energy_x']:.3f} | **{c['adoption']}**"


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--root', default=os.path.dirname(HERE)); ap.add_argument('--no-tau', action='store_true')
    a = ap.parse_args(argv)
    dec = {'tasks': {}}
    L = ['# Bidirectional Neocortex (5 membrane merges) and learnable tau — pre-registered reading', '',
         'Pre-registered: docs/MODI_PROJECT_LOG.md 2026-11-30. Primary merge: bdmean. Clear difference: MIT-BIH mean ≥ +0.5 %p and ≥ 2/3 '
         'seeds, ETT R ≤ −1 % and ≥ 8/12 (worse mirrored). Adoption bar: MIT-BIH ≥ +0.1 %p, ETT margins ≥ 0.001 on MSE and MAE; energy '
         '(syops) ≤ 1.5×.', '']
    # ---- MIT-BIH
    tb = SR.load_mitbih(a.root)
    got, sha_m = load_new_mitbih(a.root)
    nrep = {n: repro(tb.T[(f'rd_{n}_memd', '42')], got[(f'rd_{n}_memd', '42')], f'MIT-BIH {n}') for n in NEU['mitbih']}
    T = dict(tb.T)
    for k, r in got.items():
        if k not in ((f'rd_{n}_memd', '42') for n in NEU['mitbih']):
            T[k] = r
    tm = SR.Task('mitbih', T, cond, tb.pairs, dict(tb.shas, **{NEW['mitbih']: [sha_m]}))
    # ---- ETT
    te, sha_e, nrep_e = load_ett(a.root)
    if sha_m != sha_e:
        stop(f'the two new suites have different code versions {sha_m} / {sha_e}')
    for task, t, reps in (('mitbih', tm, nrep), ('ett', te, {'pop_lif': nrep_e})):
        met = SR.metric(task)
        L += [f'## {TASKN[task]}', '', 'Reproduction: ' + '; '.join(f'{mname(n)} equals the stored run in all {k} compared fields' for n, k in reps.items())
              + f'. Code version of the new runs: {sha_m}.', '']
        hdr = ('| model | macro-F1 % per seed (42 / 7 / 2026) | mean | energy µJ (syops) | × Spikformer(DE) | merge ops µJ (not in syops) | Neocortex firing (rho_neo) |'
               if task == 'mitbih' else
               '| model | ' + ' | '.join(f'{ds} H{pl}' for ds, pl in CELLS) + ' | 4-cell MSE / MAE | energy µJ (syops) | × Spikformer(DE) | merge ops µJ (not in syops) | Neocortex firing (rho_neo) |')
        L += [hdr, '|---' * (hdr.count('|') - 1) + '|']
        e_sf = t.values('SF', 'syn_energy_uJ').mean()
        models = []
        for n in NEU[task]:
            models += [f'{n}:'] + [f'{n}:{v}' for v in VAR]
        for m in models + ['SF']:
            e = t.values(m, 'syn_energy_uJ').mean()
            v = m.partition(':')[2]
            mo = f"{MERGE_OPS[v] * ELEMS[task] * E_OP_UJ:.3f}" if v else '0'
            rn = '—' if m == 'SF' else f"{t.values(m, 'rho_neo').mean():.4f}"
            if task == 'mitbih':
                f1 = t.values(m, 'f1') * 100
                L.append(f'| {mname(m)} | {" / ".join(f"{x:.2f}" for x in f1)} | {f1.mean():.2f} | {e:.2f} | {e / e_sf:.3f} | {mo} | {rn} |')
            else:
                cells = []
                for ds, pl in CELLS:
                    idx = [i for i, p in enumerate(t.pairs) if p[:2] == (ds, pl)]
                    cells.append(f"{t.values(m, 'mse')[idx].mean():.4f} / {t.values(m, 'mae')[idx].mean():.4f}")
                L.append(f"| {mname(m)} | {' | '.join(cells)} | {t.values(m, 'mse').mean():.4f} / {t.values(m, 'mae').mean():.4f} | {e:.2f} | "
                         f"{e / e_sf:.3f} | {mo} | {rn} |")
        L += ['', ('| A | B | mean A − B | A better | clear difference | adoption gain | energy A/B | adoption |' if task == 'mitbih' else
                   '| A | B | R (MSE) | A lower | clear difference | margins MSE / MAE (B − A) | energy A/B | adoption |'),
              '|---|---|---|---|---|---|---|---|']
        dt = {'comparisons': {}, 'decisions': {}}
        for n in NEU[task]:
            pairs = [(f'{n}:{v}', f'{n}:') for v in VAR] + [(f'{n}:{v}', 'SF') for v in VAR] + [(f'{n}:', 'SF'),
                     (f'{n}:bdsum', f'{n}:bdmean'), (f'{n}:bdgate', f'{n}:bdmean')]
            for A, B in pairs:
                c = compare(task, t, A, B)
                dt['comparisons'][f'{A} vs {B}'] = c
                L.append(f'| {mname(A)} | {mname(B)} | {fmt_cmp(task, c)} |')
            cc = dt['comparisons']
            prim = cc[f'{n}:{PRIMARY} vs {n}:']['adoption']
            cand = [v for v in BIDIR if v != PRIMARY and cc[f'{n}:{v} vs {n}:']['adoption'] == 'pass']
            d = {'bidirectional': 'shown' if prim == 'pass' else 'not shown',
                 'bidirectional_candidates_chosen_on_test': cand,
                 'learnable_tau': 'adopt' if cc[f'{n}:ltau vs {n}:']['adoption'] == 'pass' else 'not adopted'}
            if task == 'ett':
                vl = {v: float(np.mean(t.values(f'{n}:{v}', 'val_loss_best') / t.values(f'{n}:', 'val_loss_best') - 1)) for v in BIDIR}
                best = min(vl, key=vl.get)
                d['validation_selected_merge'] = dict(merge=best, val_loss_change_pct=100 * vl[best],
                                                      test_adoption=cc[f'{n}:{best} vs {n}:']['adoption'],
                                                      test_verdict=cc[f'{n}:{best} vs {n}:']['verdict'])
            dt['decisions'][n] = d
        L.append('')
        for n, d in dt['decisions'].items():
            L.append(f"- **{mname(n + ':')}**: bidirectional (primary bdmean vs unidirectional): **{d['bidirectional']}**; "
                     f"other merges passing the bar (chosen on test): {', '.join(d['bidirectional_candidates_chosen_on_test']) or 'none'}; "
                     f"learnable tau: **{d['learnable_tau']}**"
                     + (f"; validation-selected merge {d['validation_selected_merge']['merge']} (val loss {d['validation_selected_merge']['val_loss_change_pct']:+.2f} %, "
                        f"test {d['validation_selected_merge']['test_verdict']}, adoption {d['validation_selected_merge']['test_adoption']})" if 'validation_selected_merge' in d else ''))
        L += ['', 'Run time (s): ' + ', '.join(f"{mname(m)} {int(min(t.values(m, 'time_s')))}-{int(max(t.values(m, 'time_s')))}"
                                                for m in models if m.partition(':')[2]), '']
        dec['tasks'][task] = dt
    if not a.no_tau:
        p = os.path.join(a.root, 'classification', 'results', 'flif-v1-cls-bdlt', 'tau.md')
        if not os.path.isfile(p):
            stop(f'{p} missing (run tau_report_bdlt.py first)')
        L += ['## Learned time constants (tau_report_bdlt.py)', ''] + open(p).read().splitlines()[1:]
    dec['new_sha'] = sha_m
    od = os.path.join(a.root, 'classification', 'results', 'flif-v1-cls-bdlt')
    os.makedirs(od, exist_ok=True)
    open(os.path.join(od, 'summary.md'), 'w').write('\n'.join(L) + '\n')
    json.dump(dec, open(os.path.join(od, 'decision.json'), 'w'), indent=1)
    print('\n'.join(L))
    print('all checks passed')
    return dec


if __name__ == '__main__':
    main()
