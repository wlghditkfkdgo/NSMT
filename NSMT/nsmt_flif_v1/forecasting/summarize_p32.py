"""MODI 2026-11-29 (user request 11-29: "1. 1번을 진행하고 2. 튜닝한 pop LIF (나) 에 대해서 Neocortex 도입 배경의 근거(순서, 기억 등)의
근거가 될 수 있는 실험을 진행하자"): pre-registered reading of the patch-32 batch (suite flif-v1-ett-p32, 48 runs) next to the tuned
pop LIF (나) (patch 32 rows of flif-v1-ett-memdtune) and the patch-8 references (flif-v1-ett-rd, flif-v1-ett-r1, via summarize_rd.load_ett).

Models (ETTh2 / ETTm2 x H96 / H720 x seeds 42 / 7 / 2026; pairs matched by cell and seed):
  tuned    pop LIF (나) rd_pop_lif_memd, patch 32                      (memdtune, sha 8f5e555be)
  sf32     Spikformer(DE) spkall_lif, patch 32                         (p32 suite)
  aux32    pop LIF (나)+aux rd_pop_lif_memd_acc, patch 32               (p32 suite)
  nml32    tuned with the memoryless Neocortex (every token alone)     (p32 suite)
  nshuf32  tuned with the Neocortex reading the tokens in a random order (outputs put back)   (p32 suite)
  untuned / aux8 / sf8  the patch-8 references (rd / r1 suites)
Comparisons (each: summarize_rd.clear = R = mean(A / B - 1) over the 12 pairs, "better" if R <= -1 % with >= 8/12 pairs lower;
and the adoption bar = 4-cell mean MSE and MAE both lower by >= 0.001, energy <= 1.5x):
  F1 (main, item 1) tuned vs sf32: "same-patch lead" if the adoption bar passes, else "no same-patch lead" (the lead over Spikformer(DE)
     at patch 8 came with the patch length). The clear-difference verdict is reported with it.
  F2 sf32 vs sf8, F4 aux32 vs aux8: the patch-length effect on the untuned models (reported).
  F3 aux32 vs tuned: reported; if aux32 passes the adoption bar over tuned the summary flags a user decision (the base model is not
     changed here; user rule 11-29 already chose the tuned pop LIF (나)).
  G1 (item 2, memory gain) tuned vs nml32, G2 (order gain) tuned vs nshuf32: "gain" if the adoption bar passes or the verdict is
     "better"; "loss" if the control passes the adoption bar over tuned or the verdict is "worse"; else "no gain shown".
  SpikF: every patch-32 model's 4-cell mean vs SpikF paper - 0.0005 (0.3210 / 0.3545), SpikF rerun and SpikF-LIF rerun (reported).
  Reliance (no training): the readings of forecasting/results/flif-v1-ett-p32-order.json (order_eval_p32.py) are copied in.
Fail-closed: SKIP lines, missing / duplicate / unexpected rows, a row of the p32 suite without patch=32 or with other overrides, not
seq_len 96 / wdx 1 / vpe 4 / pe 0, non-finite values, more than one code version per suite, the order-eval json missing or incomplete.
usage (forecasting folder): python summarize_p32.py [--root <nsmt_flif_v1 copy, for tests>] [--no-order]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'classification')); sys.path.insert(0, HERE)
import summarize_rd as SR  # noqa: E402

SUITE, TUNE = 'flif-v1-ett-p32', 'flif-v1-ett-memdtune'
GAIN, MARGIN, EMAX = 0.001, 0.0005, 1.5
NEW = {'sf32': 'spkall_lif', 'aux32': 'rd_pop_lif_memd_acc', 'nml32': 'rd_pop_lif_memd_nml', 'nshuf32': 'rd_pop_lif_memd_nshuf'}
NAMES = {'tuned': 'tuned pop LIF (나), patch 32', 'sf32': 'Spikformer(DE), patch 32', 'aux32': 'pop LIF (나)+aux, patch 32',
         'nml32': 'tuned, memoryless Neocortex', 'nshuf32': 'tuned, Neocortex order shuffled', 'untuned': 'pop LIF (나), patch 8',
         'aux8': 'pop LIF (나)+aux, patch 8', 'sf8': 'Spikformer(DE), patch 8'}
OVERRIDES = ('emb', 'tl', 'lr', 'wd', 'drop', 'bs', 'wu', 'auxs')


def check(r, where):
    bad = {k: r.get(k) for k, v in (('seq_len', '96'), ('wdx', '1'), ('vpe', '4'), ('pe', '0'), ('patch', '32')) if r.get(k) != v}
    bad.update({k: r[k] for k in OVERRIDES if k in r})
    if bad:
        raise SystemExit(f'STOP: {where} settings {bad}')
    SR.finite(r, ('mse', 'mae', 'syn_energy_uJ', 'val_loss_best'), where)


def load(root):
    pairs = [(d, p, s) for d, p in SR.CELLS for s in SR.SEEDS]
    V, shas = {}, {}
    # tuned: the patch-32 rows of the tuning suite (other configs skipped)
    got, sh = {}, set()
    for r in SR.read(os.path.join(root, 'forecasting', 'results', TUNE, 'raw.txt')):
        if r.get('cond') != 'rd_pop_lif_memd' or r.get('patch') != '32' or any(k in r for k in OVERRIDES):
            continue
        k = (r['ds'], r['pl'], r['seed'])
        if k in got:
            raise SystemExit(f'STOP: duplicate tuned {k}')
        check(r, ('tuned',) + k); got[k] = r; sh.add(r['sha'])
    if set(got) != set(pairs):
        raise SystemExit(f'STOP: tuned rows {len(got)} / 12')
    V['tuned'] = got; shas['tuned'] = sorted(sh)
    # the p32 suite: exactly the four conditions x 12 pairs, nothing else
    rows = SR.read(os.path.join(root, 'forecasting', 'results', SUITE, 'raw.txt'))
    inv = {c: m for m, c in NEW.items()}
    got = {m: {} for m in NEW}; sh = set()
    for r in rows:
        m = inv.get(r.get('cond'))
        k = (r.get('ds'), r.get('pl'), r.get('seed'))
        if m is None or k not in pairs:
            raise SystemExit(f'STOP: unexpected row {r.get("cond")} {k} in {SUITE}')
        if k in got[m]:
            raise SystemExit(f'STOP: duplicate {m} {k}')
        check(r, (m,) + k); got[m][k] = r; sh.add(r['sha'])
    for m in NEW:
        if set(got[m]) != set(pairs):
            raise SystemExit(f'STOP: {m} rows {len(got[m])} / 12')
        V[m] = got[m]
    if len(sh) != 1:
        raise SystemExit(f'STOP: {SUITE} code versions {sorted(sh)}')
    shas[SUITE] = sorted(sh)
    t = SR.load_ett(root)
    for m, key in (('untuned', ('pop_lif', 'memd', 0)), ('aux8', ('pop_lif', 'memd', 1)), ('sf8', 'SF')):
        V[m] = {pk: t.T[(t.cond_of(key) if key != 'SF' else 'spkall_lif', *pk)] for pk in pairs}
    shas.update(t.shas)
    return V, pairs, shas


def arr(V, m, pairs, f):
    return np.array([float(V[m][k][f]) for k in pairs])


def compare(V, pairs, a, b):
    """a vs b: clear verdict on MSE (a better = 'better'), margins b - a, energy a / b, adoption of a over b and of b over a."""
    am, aa, ae = arr(V, a, pairs, 'mse'), arr(V, a, pairs, 'mae'), arr(V, a, pairs, 'syn_energy_uJ')
    bm, ba, be = arr(V, b, pairs, 'mse'), arr(V, b, pairs, 'mae'), arr(V, b, pairs, 'syn_energy_uJ')
    c = SR.clear('ett', am, bm)
    dm, da = float(bm.mean() - am.mean()), float(ba.mean() - aa.mean())
    ex = float(ae.mean() / be.mean())
    acc = dm >= GAIN - 1e-12 and da >= GAIN - 1e-12
    rev = -dm >= GAIN - 1e-12 and -da >= GAIN - 1e-12
    c.update(margin_mse=dm, margin_mae=da, energy_x=ex,
             adoption='pass' if acc and ex <= EMAX else ('energy over' if acc else 'below'),
             reverse_adoption='pass' if rev and 1 / ex <= EMAX else ('energy over' if rev else 'below'))
    return c


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--root', default=os.path.dirname(HERE)); ap.add_argument('--no-order', action='store_true')
    ag = ap.parse_args(argv)
    V, pairs, shas = load(ag.root)
    C = {'F1': compare(V, pairs, 'tuned', 'sf32'), 'F2': compare(V, pairs, 'sf32', 'sf8'), 'F3': compare(V, pairs, 'aux32', 'tuned'),
         'F4': compare(V, pairs, 'aux32', 'aux8'), 'G1': compare(V, pairs, 'tuned', 'nml32'), 'G2': compare(V, pairs, 'tuned', 'nshuf32')}
    f1 = C['F1']
    read1 = 'same-patch lead' if f1['adoption'] == 'pass' else 'no same-patch lead'

    def gain(c):
        if c['adoption'] == 'pass' or c['verdict'] == 'better':
            return 'gain'
        if c['reverse_adoption'] == 'pass' or c['verdict'] == 'worse':
            return 'loss'
        return 'no gain shown'
    dec = dict(F1_reading=read1, G1_memory=gain(C['G1']), G2_order=gain(C['G2']),
               F3_flag=('user decision: pop LIF (나)+aux at patch 32 passes the adoption bar over the tuned pop LIF (나)'
                        if C['F3']['adoption'] == 'pass' else None),
               comparisons=C, shas=shas)
    R = SR.spikf_refs()
    refs = {nm: (float(np.mean([c[0] for c in per])), float(np.mean([c[1] for c in per])),
                 None if per[0][2] is None else float(np.mean([c[2] for c in per]))) for nm, per in R.items()}
    pm, pa, _ = refs['SpikF (paper)']
    sp = {}
    for m in ('tuned', 'sf32', 'aux32', 'nml32', 'nshuf32'):
        mm, ma, me = arr(V, m, pairs, 'mse').mean(), arr(V, m, pairs, 'mae').mean(), arr(V, m, pairs, 'syn_energy_uJ').mean()
        sp[m] = dict(mse=float(mm), mae=float(ma), energy_uJ=float(me), user_threshold=bool(mm <= pm - MARGIN + 1e-12 and ma <= pa - MARGIN + 1e-12),
                     vs={nm: dict(margin_mse=float(rm - mm), margin_mae=float(ra - ma),
                                  adoption='pass' if rm - mm >= GAIN - 1e-12 and ra - ma >= GAIN - 1e-12 and (re is None or me / re <= EMAX)
                                  else 'not passed') for nm, (rm, ra, re) in refs.items()})
    dec['spikf'] = sp
    order = None
    if not ag.no_order:
        p = os.path.join(ag.root, 'forecasting', 'results', 'flif-v1-ett-p32-order.json')
        if not os.path.exists(p):
            raise SystemExit(f'STOP: {p} missing (run order_eval_p32.py --summarize first)')
        order = json.load(open(p))
        if set(order.get('models', {})) != {'tuned', 'untuned', 'aux32', 'sf32', 'nml32'} or any(
                len(v['body']) != 12 for v in order['models'].values()):
            raise SystemExit('STOP: order-eval json incomplete')
        dec['reliance'] = {m: dict(body_mean=float(np.mean(v['body'])), body_pos=int(sum(x > 0 for x in v['body'])), order=v['order_reading'],
                                   memoff_mean=float(np.mean(v['memoff'])) if 'memoff' in v else None,
                                   memoff_pos=int(sum(x > 0 for x in v['memoff'])) if 'memoff' in v else None,
                                   memory=v.get('memory_reading')) for m, v in order['models'].items()}
    # text
    o = ['# Patch-32 batch: same-patch Spikformer(DE) / pop LIF (나)+aux and the Neocortex order / memory controls (pre-registered reading)\n',
         f'Pre-registered: docs/MODI_PROJECT_LOG.md 2026-11-29. Code versions: {shas}.\n',
         '## Readings\n',
         f'- **F1 (item 1) tuned pop LIF (나) vs Spikformer(DE), both patch 32: {read1}** (adoption {f1["adoption"]}; '
         f'R {f1["stat"]:+.2f} %, {f1["pos"]}/12 pairs lower, {f1["verdict"]}; margins {f1["margin_mse"]:+.4f} / {f1["margin_mae"]:+.4f}; '
         f'energy {f1["energy_x"]:.2f}x)',
         f'- **G1 memory (tuned vs memoryless Neocortex): {dec["G1_memory"]}**; **G2 order (tuned vs order-shuffled Neocortex): {dec["G2_order"]}**']
    if dec['F3_flag']:
        o.append(f'- **{dec["F3_flag"]}**')
    o += ['', '## Comparisons (A vs B; R = mean(A / B - 1) of MSE over 12 pairs; margin = B - A, positive = A better)\n',
          '| id | A | B | R % | A lower | verdict | margin MSE / MAE | energy A/B | A adopted over B | B adopted over A |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for cid, (a, b) in (('F1', ('tuned', 'sf32')), ('F2', ('sf32', 'sf8')), ('F3', ('aux32', 'tuned')), ('F4', ('aux32', 'aux8')),
                        ('G1', ('tuned', 'nml32')), ('G2', ('tuned', 'nshuf32'))):
        c = C[cid]
        o.append(f'| {cid} | {NAMES[a]} | {NAMES[b]} | {c["stat"]:+.2f} | {c["pos"]}/12 | {c["verdict"]} | {c["margin_mse"]:+.4f} / '
                 f'{c["margin_mae"]:+.4f} | {c["energy_x"]:.2f} | {c["adoption"]} | {c["reverse_adoption"]} |')
    o += ['', '## Per cell (test MSE / MAE, mean of 3 seeds)\n',
          '| model | ' + ' | '.join(f'{d} H{p}' for d, p in SR.CELLS) + ' | 4-cell | energy µJ | SpikF threshold |', '|---|' + '---|' * 7]
    for m in ('tuned', 'sf32', 'aux32', 'nml32', 'nshuf32', 'untuned', 'aux8', 'sf8'):
        mm, ma, me = arr(V, m, pairs, 'mse'), arr(V, m, pairs, 'mae'), arr(V, m, pairs, 'syn_energy_uJ')
        cells = ' | '.join(f'{mm[i * 3:(i + 1) * 3].mean():.4f} / {ma[i * 3:(i + 1) * 3].mean():.4f}' for i in range(4))
        thr = ('pass' if sp[m]['user_threshold'] else 'not passed') if m in sp else ''
        o.append(f'| {NAMES[m]} | {cells} | {mm.mean():.4f} / {ma.mean():.4f} | {me.mean():.2f} | {thr} |')
    for nm, (rm, ra, re) in refs.items():
        o.append(f'| {nm} | ' + ' | '.join(f'{c[0]:.4f} / {c[1]:.4f}' for c in R[nm]) + f' | {rm:.4f} / {ra:.4f} | '
                 f'{"—" if re is None else f"{re:.2f}"} | |')
    o += ['', '## Patch-32 models vs the SpikF references (margin = reference - model; adoption bar 0.001)\n',
          '| model | ' + ' | '.join(refs) + ' |', '|---|' + '---|' * len(refs)]
    for m, x in sp.items():
        o.append(f'| {NAMES[m]} | ' + ' | '.join(f'{x["vs"][nm]["margin_mse"]:+.4f} / {x["vs"][nm]["margin_mae"]:+.4f} ({x["vs"][nm]["adoption"]})'
                                                 for nm in refs) + ' |')
    if order is not None:
        o += ['', '## Reliance (no training; order_eval_p32.py; r = test MSE change %, 12 runs)\n',
              '| model | body r % | runs r > 0 | order | memoff r % | runs r > 0 | memory |', '|---|---|---|---|---|---|---|']
        for m, x in dec['reliance'].items():
            mo = '—' if x['memoff_mean'] is None else f'{x["memoff_mean"]:+.2f}'
            mp = '—' if x['memoff_pos'] is None else f'{x["memoff_pos"]}/12'
            o.append(f'| {m} | {x["body_mean"]:+.2f} | {x["body_pos"]}/12 | {x["order"]} | {mo} | {mp} | {x["memory"] or "—"} |')
    o += ['', 'Best epoch : best val : epochs run : step (patch-32 suite):', '']
    for m in NEW:
        o.append(f'- {NAMES[m]}: ' + ', '.join(f'{d} H{p} s{s} {V[m][(d, p, s)]["best_epoch_val_epochs"]}' for d, p, s in pairs))
    od = os.path.join(ag.root, 'forecasting', 'results', SUITE); os.makedirs(od, exist_ok=True)
    txt = '\n'.join(o) + '\n'
    open(os.path.join(od, 'summary.md'), 'w').write(txt)
    json.dump(dec, open(os.path.join(od, 'decision.json'), 'w'), indent=1, sort_keys=True)
    print(txt)
    return dec


if __name__ == '__main__':
    main()
