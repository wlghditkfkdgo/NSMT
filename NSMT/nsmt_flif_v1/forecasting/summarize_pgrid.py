"""MODI 2026-11-29 (user request 11-29 "입력 96에서 적절한 patch 길이와 slide를 탐색해보자"; answers: full grid, Spikformer(DE) only at the
chosen setting, adopt only past the test adoption bar): patch length P x token step S grid of the tuned pop LIF (나) (rd_pop_lif_memd,
other settings unchanged) on ETTh2 / ETTm2 x H96 / H720 x seeds 42 / 7 / 2026, input 96, end padding of one step (PatchTST style).

Grid: P in (8, 12, 16, 24, 32, 48) x S in (P/4, P/2, P) = 18 points per dataset; tokens N = floor((96 - P) / S) + 2.
  existing rows (not rerun): (8, 4) = flif-v1-ett-rd (the reference of the score), (16, 8) and (32, 16) = flif-v1-ett-memdtune;
  new rows: suite flif-v1-ett-pgrid, PATCH=P (+ STRIDE=S unless S = P/2), 15 points x 12 runs = 180.
Stage select (validation only): score v(c, d) = mean over the 6 (horizon, seed) pairs of val_loss_best(c) / val_loss_best(8, 4) - 1;
  chosen(d) = the lowest v of the 18 points (ties: the first in P, then S order). Writes select.json and the stage-2 queue: Spikformer(DE)
  spkall_lif at chosen(d) for each dataset whose chosen(d) has no Spikformer(DE) rows yet ((8, 4) = flif-v1-ett-r1, (32, 16) =
  flif-v1-ett-p32 have them), 0 / 6 / 12 runs.
Stage final (test): current = (32, 16) on both datasets (the base setting since 11-29 11:20). If chosen = current on both: no change.
  Else the chosen setting replaces the current one only if its 4-cell mean (12 runs) is lower than the current one's by >= 0.001 on
  MSE AND MAE (adoption bar; energy cap: user 11-29 "SpikF 기준만" = <= 1.5x the SpikF rerun energy), else the current one stays.
  Also reported: clear-difference verdict (R <= -1 %, >= 8/12 pairs) of chosen vs current; chosen vs Spikformer(DE) at the same setting
  (clear, adoption bar, energy); the SpikF threshold (0.3210 / 0.3545) and the SpikF references; per-point table (tokens, validation
  score, post hoc test change, energy) and the post hoc Spearman correlation of validation score and test change per dataset.
Fail-closed: SKIP lines, missing / duplicate / unexpected rows, other overrides (lr / emb / tl / wd / drop / bs / wu / auxs), not seq 96 /
wdx 1 / vpe 4 / pe 0, non-finite values, more than one code version in the grid suite, select.json not equal to a recomputation.
usage (forecasting folder): python summarize_pgrid.py --stage select --queue <file> | --stage final  [--root <nsmt_flif_v1 copy>]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'classification')); sys.path.insert(0, HERE)
import summarize_rd as SR  # noqa: E402

SUITE, TUNE, P32 = 'flif-v1-ett-pgrid', 'flif-v1-ett-memdtune', 'flif-v1-ett-p32'
DSS, PLS, SEEDS = ('ETTm2', 'ETTh2'), ('96', '720'), ('42', '7', '2026')
PS = (8, 12, 16, 24, 32, 48)
GRID = [(p, s) for p in PS for s in (p // 4, p // 2, p)]
REF, CUR = (8, 4), (32, 16)
EXISTING = {(8, 4): 'flif-v1-ett-rd', (16, 8): TUNE, (32, 16): TUNE}
NEW = [g for g in GRID if g not in EXISTING]
SF_HAVE = {(8, 4): 'flif-v1-ett-r1', (32, 16): P32}
GAIN, MARGIN, EMAX = 0.001, 0.0005, 1.5
OVERRIDES = ('emb', 'tl', 'lr', 'wd', 'drop', 'bs', 'wu', 'auxs')


def ntok(g):
    return (96 - g[0]) // g[1] + 2


def name(g):
    return f'P{g[0]} S{g[1]}'


def key_of(r):
    p = int(r.get('patch', 8)); s = int(r.get('stride', p // 2))
    return (p, s)


def check(r, where, patch_expected=True):
    bad = {k: r.get(k) for k, v in (('seq_len', '96'), ('wdx', '1'), ('vpe', '4'), ('pe', '0')) if r.get(k) != v}
    bad.update({k: r[k] for k in OVERRIDES if k in r})
    if patch_expected and 'patch' not in r:
        bad['patch'] = None
    if bad:
        raise SystemExit(f'STOP: {where} settings {bad}')
    SR.finite(r, ('mse', 'mae', 'syn_energy_uJ', 'val_loss_best'), where)
    bv = float(r['best_epoch_val_epochs'].split(':')[1])
    if abs(bv - float(r['val_loss_best'])) > 1e-6:
        raise SystemExit(f'STOP: {where} val_loss_best {r["val_loss_best"]} != best_epoch_val_epochs {r["best_epoch_val_epochs"]}')


def res(root, s):
    return os.path.join(root, 'forecasting', 'results', s, 'raw.txt')


def load(root, sf_expected):
    """V[(model, g, ds, pl, seed)] for model 'pop' (the 18 points) and 'sf' (Spikformer(DE) at the points of sf_expected / SF_HAVE)."""
    V, shas = {}, {}
    pairs = [(d, p, s) for d in DSS for p in PLS for s in SEEDS]

    def put(k, r):
        if k in V:
            raise SystemExit(f'STOP: duplicate {k}')
        V[k] = r
    for r in SR.read(res(root, 'flif-v1-ett-rd')):                     # (8, 4): the rd rows of rd_pop_lif_memd
        if r.get('cond') == 'rd_pop_lif_memd':
            check(r, ('rd',), patch_expected=False); put(('pop', REF, r['ds'], r['pl'], r['seed']), r)
    for r in SR.read(res(root, TUNE)):                                  # (16, 8), (32, 16): tuning rows with only patch set
        if r.get('cond') == 'rd_pop_lif_memd' and r.get('patch') in ('16', '32') and not any(k in r for k in OVERRIDES):
            check(r, ('memdtune',)); put(('pop', key_of(r), r['ds'], r['pl'], r['seed']), r)
    sh = set()
    if os.path.exists(res(root, SUITE)):
        for r in SR.read(res(root, SUITE)):
            g = key_of(r); m = {'rd_pop_lif_memd': 'pop', 'spkall_lif': 'sf'}.get(r.get('cond'))
            ok = (m == 'pop' and g in NEW) or (m == 'sf' and sf_expected.get(r.get('ds')) == g)
            if not ok or (r.get('ds'), r.get('pl'), r.get('seed')) not in pairs:
                raise SystemExit(f'STOP: unexpected row {r.get("cond")} {name(g)} {r.get("ds")} {r.get("pl")} {r.get("seed")} in {SUITE}')
            if 'stride' in r and int(r['stride']) * 2 == g[0]:
                raise SystemExit(f'STOP: stride = patch / 2 given explicitly ({name(g)})')
            check(r, (SUITE, m, name(g))); put((m, g, r['ds'], r['pl'], r['seed']), r); sh.add(r['sha'])
    if len(sh) > 1:
        raise SystemExit(f'STOP: {SUITE} code versions {sorted(sh)}')
    shas[SUITE] = sorted(sh)
    for g, s in SF_HAVE.items():                                       # Spikformer(DE) rows that exist already
        for r in SR.read(res(root, s)):
            if r.get('cond') == 'spkall_lif' and (s != P32 or r.get('patch') == '32') and (s == P32 or 'patch' not in r):
                if s == 'flif-v1-ett-r1' and any(k in r for k in OVERRIDES):
                    continue
                check(r, (s, 'sf'), patch_expected=(s == P32)); put(('sf', g, r['ds'], r['pl'], r['seed']), r)
    miss = [('pop', g, *k) for g in GRID for k in pairs if ('pop', g, *k) not in V]
    miss += [('sf', g, d, p, s) for d, g in sf_expected.items() for p in PLS for s in SEEDS if ('sf', g, d, p, s) not in V]
    if miss:
        raise SystemExit(f'STOP: missing {miss[:3]} ({len(miss)})')
    return V, shas


def score(V, d, g):
    if g == REF:
        return 0.
    r = [float(V[('pop', g, d, p, s)]['val_loss_best']) / float(V[('pop', REF, d, p, s)]['val_loss_best']) - 1. for p in PLS for s in SEEDS]
    v = float(np.mean(r))
    if not np.isfinite(v):
        raise SystemExit(f'STOP: score {d} {name(g)} = {v}')
    return v


def select(V):
    out = {}
    for d in DSS:
        sc = {g: score(V, d, g) for g in GRID}
        best = min(GRID, key=lambda g: sc[g])                           # ties: the first in GRID order
        out[d] = dict(chosen=list(best), scores={name(g): sc[g] for g in GRID})
    return out


def sf_needed(sel):
    return {d: tuple(sel[d]['chosen']) for d in DSS if tuple(sel[d]['chosen']) not in SF_HAVE}


def queue_lines(sel):
    L = []
    for d, g in sf_needed(sel).items():
        st = '' if g[1] * 2 == g[0] else f' STRIDE={g[1]}'
        for p in PLS:
            for s in SEEDS:
                L.append(f'COND=spkall_lif SUITE={SUITE} PATCH={g[0]}{st} bash nsmt_flif_v1/forecasting/scripts/run_ett_mixer.sh {d} {p} {s}')
    return L


def arr(V, m, gs, f):
    """values over the 12 (cell, seed) pairs in SR.CELLS x SEEDS order; gs = {ds: grid point}."""
    return np.array([float(V[(m, gs[d], d, p, s)][f]) for d, p in SR.CELLS for s in SR.SEEDS])


def compare(V, a, b):
    am, aa, ae = arr(V, *a, 'mse'), arr(V, *a, 'mae'), arr(V, *a, 'syn_energy_uJ')
    bm, ba, be = arr(V, *b, 'mse'), arr(V, *b, 'mae'), arr(V, *b, 'syn_energy_uJ')
    c = SR.clear('ett', am, bm)
    c.update(margin_mse=float(bm.mean() - am.mean()), margin_mae=float(ba.mean() - aa.mean()), energy_x=float(ae.mean() / be.mean()))
    return c


def spearman(x, y):
    def rank(a):
        a = np.asarray(a, float); o = np.argsort(a, kind='mergesort'); r = np.empty(len(a)); r[o] = np.arange(len(a))
        for v in np.unique(a):
            m = a == v; r[m] = r[m].mean()
        return r
    rx, ry = rank(x), rank(y)
    return float('nan') if rx.std() == 0 or ry.std() == 0 else float(np.corrcoef(rx, ry)[0, 1])


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--root', default=os.path.dirname(HERE))
    ap.add_argument('--stage', choices=('select', 'final'), required=True); ap.add_argument('--queue')
    ag = ap.parse_args(argv)
    od = os.path.join(ag.root, 'forecasting', 'results', SUITE); os.makedirs(od, exist_ok=True)
    if ag.stage == 'select':
        V, shas = load(ag.root, {})
        sel = select(V)
        if any(k[0] == 'sf' and k[1] not in SF_HAVE for k in V):
            raise SystemExit('STOP: Spikformer(DE) rows in the grid suite before the selection')
        q = queue_lines(sel)
        out = dict(select=sel, sf_needed={d: list(g) for d, g in sf_needed(sel).items()}, shas=shas)
        json.dump(out, open(os.path.join(od, 'select.json'), 'w'), indent=1, sort_keys=True)
        if ag.queue:
            open(ag.queue, 'w').write(''.join(x + '\n' for x in q))
        for d in DSS:
            print(f'{d}: chosen {name(tuple(sel[d]["chosen"]))} ({ntok(tuple(sel[d]["chosen"]))} tokens), score {sel[d]["scores"][name(tuple(sel[d]["chosen"]))] * 100:+.3f} %')
        print(f'stage-2 Spikformer(DE) queue: {len(q)} lines')
        return out
    prev = json.load(open(os.path.join(od, 'select.json')))
    need = {d: tuple(g) for d, g in prev['sf_needed'].items()}
    V, shas = load(ag.root, need)
    sel = select(V)
    if json.loads(json.dumps(sel, sort_keys=True)) != json.loads(json.dumps(prev['select'], sort_keys=True)) or sf_needed(sel) != need:
        raise SystemExit('STOP: select.json differs from the recomputation')
    ch = {d: tuple(sel[d]['chosen']) for d in DSS}; cur = {d: CUR for d in DSS}
    R = SR.spikf_refs()
    refs = {nm: (float(np.mean([c[0] for c in per])), float(np.mean([c[1] for c in per])),
                 None if per[0][2] is None else float(np.mean([c[2] for c in per]))) for nm, per in R.items()}
    e_cap = EMAX * refs['SpikF rerun'][2]
    T = compare(V, ('pop', ch), ('pop', cur))
    same = ch == cur
    passed = T['margin_mse'] >= GAIN - 1e-12 and T['margin_mae'] >= GAIN - 1e-12 and arr(V, 'pop', ch, 'syn_energy_uJ').mean() <= e_cap
    T['adoption'] = 'same setting' if same else ('pass' if passed else 'below')
    final = ch if (not same and passed) else cur
    Fsf = compare(V, ('pop', ch), ('sf', ch))
    Fsf['adoption'] = 'pass' if Fsf['margin_mse'] >= GAIN - 1e-12 and Fsf['margin_mae'] >= GAIN - 1e-12 and Fsf['energy_x'] <= EMAX else 'below'
    sp = {}
    for nm_, gs in (('chosen', ch), ('current', cur), ('final', final)):
        mm, ma = arr(V, 'pop', gs, 'mse').mean(), arr(V, 'pop', gs, 'mae').mean()
        sp[nm_] = dict(mse=float(mm), mae=float(ma), energy_uJ=float(arr(V, 'pop', gs, 'syn_energy_uJ').mean()),
                       user_threshold=bool(mm <= refs['SpikF (paper)'][0] - MARGIN + 1e-12 and ma <= refs['SpikF (paper)'][1] - MARGIN + 1e-12),
                       vs={nm: dict(margin_mse=float(rm - mm), margin_mae=float(ra - ma)) for nm, (rm, ra, _) in refs.items()})
    ph = {}
    for d in DSS:
        vs = [sel[d]['scores'][name(g)] for g in GRID]
        ts = [float(np.mean([float(V[('pop', g, d, p, s)]['mse']) / float(V[('pop', REF, d, p, s)]['mse']) - 1 for p in PLS for s in SEEDS])) for g in GRID]
        en = [float(np.mean([float(V[('pop', g, d, p, s)]['syn_energy_uJ']) for p in PLS for s in SEEDS])) for g in GRID]
        ph[d] = dict(spearman=spearman(vs, ts), points={name(g): dict(tokens=ntok(g), val=v, test_mse_rel=t, energy_uJ=e)
                                                       for g, v, t, e in zip(GRID, vs, ts, en)})
    dec = dict(chosen={d: list(g) for d, g in ch.items()}, final={d: list(g) for d, g in final.items()},
               decision=('no change (validation chose the current setting)' if same else
                         ('the chosen setting replaces patch 32 / stride 16' if passed else 'patch 32 / stride 16 stays (adoption bar not passed)')),
               T=T, same_setting_spikformer=Fsf, spikf=sp, posthoc=ph, shas=shas, energy_cap_uJ=e_cap)
    o = ['# Patch length x token step grid of the tuned pop LIF (나), input 96 (pre-registered reading)\n',
         f'Pre-registered: docs/MODI_PROJECT_LOG.md 2026-11-29. Code versions: {shas}. Selection on validation only; test read here.\n',
         '## Decision\n',
         f'- chosen (validation): ' + ', '.join(f'{d} {name(ch[d])} ({ntok(ch[d])} tokens)' for d in DSS),
         f'- chosen vs current (P32 S16): R {T["stat"]:+.2f} %, {T["pos"]}/12 lower, {T["verdict"]}; margins {T["margin_mse"]:+.4f} / '
         f'{T["margin_mae"]:+.4f}; energy {T["energy_x"]:.2f}x; adoption {T["adoption"]}',
         f'- **{dec["decision"]}** -> ETT setting: ' + ', '.join(f'{d} {name(final[d])}' for d in DSS),
         f'- chosen vs Spikformer(DE) at the same setting: R {Fsf["stat"]:+.2f} %, {Fsf["pos"]}/12 lower, {Fsf["verdict"]}; margins '
         f'{Fsf["margin_mse"]:+.4f} / {Fsf["margin_mae"]:+.4f}; energy {Fsf["energy_x"]:.2f}x; adoption {Fsf["adoption"]}', '',
         '## Grid (validation score = mean relative change of the best validation L1 vs P8 S4; test change post hoc, same reference)\n']
    for d in DSS:
        o += [f'### {d} (Spearman val / test over 18 points: {ph[d]["spearman"]:+.2f})\n',
              '| P | S | tokens | val score % | test MSE change % | energy µJ |', '|---|---|---|---|---|---|']
        for g in GRID:
            x = ph[d]['points'][name(g)]
            mark = ' **(chosen)**' if g == ch[d] else (' (current)' if g == CUR else '')
            o.append(f'| {g[0]} | {g[1]}{mark} | {x["tokens"]} | {x["val"] * 100:+.3f} | {x["test_mse_rel"] * 100:+.3f} | {x["energy_uJ"]:.2f} |')
        o.append('')
    o += ['## Per cell (test MSE / MAE, mean of 3 seeds)\n',
          '| model | ' + ' | '.join(f'{d} H{p}' for d, p in SR.CELLS) + ' | 4-cell | energy µJ |', '|---|' + '---|' * 6]
    for lab, m, gs in (('pop LIF (나), chosen', 'pop', ch), ('pop LIF (나), P32 S16 (current)', 'pop', cur), ('Spikformer(DE), chosen', 'sf', ch),
                       ('Spikformer(DE), P32 S16', 'sf', cur)):
        mm, ma, me = arr(V, m, gs, 'mse'), arr(V, m, gs, 'mae'), arr(V, m, gs, 'syn_energy_uJ')
        o.append(f'| {lab} | ' + ' | '.join(f'{mm[i * 3:(i + 1) * 3].mean():.4f} / {ma[i * 3:(i + 1) * 3].mean():.4f}' for i in range(4)) +
                 f' | {mm.mean():.4f} / {ma.mean():.4f} | {me.mean():.2f} |')
    for nm, per in R.items():
        o.append(f'| {nm} | ' + ' | '.join(f'{c[0]:.4f} / {c[1]:.4f}' for c in per) + f' | {refs[nm][0]:.4f} / {refs[nm][1]:.4f} | '
                 f'{"—" if refs[nm][2] is None else f"{refs[nm][2]:.2f}"} |')
    o += ['', '## SpikF (margin = reference - model; user threshold 0.3210 / 0.3545)\n', '| setting | 4-cell | threshold | ' + ' | '.join(refs) + ' |',
          '|---|---|---|' + '---|' * len(refs)]
    for nm_, x in sp.items():
        o.append(f'| {nm_} | {x["mse"]:.5f} / {x["mae"]:.5f} | {"pass" if x["user_threshold"] else "not passed"} | ' +
                 ' | '.join(f'{x["vs"][nm]["margin_mse"]:+.4f} / {x["vs"][nm]["margin_mae"]:+.4f}' for nm in refs) + ' |')
    txt = '\n'.join(o) + '\n'
    open(os.path.join(od, 'summary.md'), 'w').write(txt)
    json.dump(dec, open(os.path.join(od, 'decision.json'), 'w'), indent=1, sort_keys=True)
    print(txt)
    return dec


if __name__ == '__main__':
    main()
