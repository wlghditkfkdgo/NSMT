"""MODI 2026-11-29 (ETT tuning of pop LIF (나); user decisions 11-29; approved plan 1-snuggly-galaxy.md, section 3): pre-registered test
reading after the validation-only choice of select_memdtune.py (recomputed here from the rows, so it cannot drift from select_final.json).

Decision (user rule 11-29 "SpikF를 넘으면"): the tuned pop LIF (나) (per dataset the chosen setting) is the base model when its 4-cell mean
test MSE <= SpikF paper - 0.0005 AND MAE <= SpikF paper - 0.0005 (paper 4-cell means 0.3215 / 0.3550 -> 0.3210 / 0.3545); otherwise the
base model is pop LIF (나)+aux (rd_pop_lif_memd_acc, rd settings). 4-cell mean = mean over the 12 (cell, seed) runs = mean of the cell
means (3 seeds each), as compare_spikf_ett.py. Energy: user 11-29 "SpikF 기준만" (<= 1.5x SpikF; reported against Spikformer(DE) too).
Also reported (not part of the decision): the tuning effect T = tuned - untuned (clear-difference rule of summarize_rd.clear: R <= -1 %
with >= 8/12 pairs lower; and the adoption bar, 0.001 on MSE and MAE); vs SpikF rerun / SpikF-LIF rerun (adoption bar); vs Spikformer(DE)
(untuned; clear difference, adoption bar, energy ratio; not a fair comparison); vs pop LIF (나)+aux; per-cell tables; chosen settings and
validation scores; best epochs; run times; post hoc Spearman correlation between the validation score and the test change over configs.
usage (forecasting folder): python summarize_memdtune.py [--root <nsmt_flif_v1 copy, for tests>]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'classification')); sys.path.insert(0, HERE)
import select_memdtune as ST  # noqa: E402
import summarize_rd as SR  # noqa: E402

MARGIN, GAIN, EMAX = 0.0005, 0.001, 1.5
UNTUNED, SECOND = ('pop_lif', 'memd', 0), ('pop_lif', 'memd', 1)


def spearman(x, y):
    def rank(a):
        a = np.asarray(a, float); o = np.argsort(a, kind='mergesort'); r = np.empty(len(a)); r[o] = np.arange(len(a))
        for v in np.unique(a):                                          # ties: average rank
            m = a == v; r[m] = r[m].mean()
        return r
    if len(x) < 3:
        return float('nan')
    rx, ry = rank(x), rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return float('nan')
    return float(np.corrcoef(rx, ry)[0, 1])


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--root', default=os.path.dirname(HERE)); a = ap.parse_args(argv)
    res = ST.build(a.root, 'final'); fin, V = res['final'], res['V']
    t = SR.load_ett(a.root)
    pairs = t.pairs                                                     # [(ds, pl, seed)] in CELLS x SEEDS order
    chosen = {d: tuple(tuple(x) for x in fin[d]['chosen']) for d in ST.DSS}
    for d, p, s in pairs:                                               # the current setting rows are the rd rows the Task holds
        for f in ('mse', 'mae', 'syn_energy_uJ'):
            if float(V[(d, ST.BASE, p, s)][f]) != float(t.T[('rd_pop_lif_memd', d, p, s)][f]):
                raise SystemExit(f'STOP: current-setting row {d} {p} {s} {f} differs between loaders')

    def tv(field):
        return np.array([float(V[(d, chosen[d], p, s)][field]) for d, p, s in pairs])
    tm, ta, te = tv('mse'), tv('mae'), tv('syn_energy_uJ')
    um, ua, ue = t.values(UNTUNED, 'mse'), t.values(UNTUNED, 'mae'), t.values(UNTUNED, 'syn_energy_uJ')
    sm, sa, se = t.values(SECOND, 'mse'), t.values(SECOND, 'mae'), t.values(SECOND, 'syn_energy_uJ')
    fm, fa, fe = t.values('SF', 'mse'), t.values('SF', 'mae'), t.values('SF', 'syn_energy_uJ')
    R = SR.spikf_refs()
    pm, pa = np.mean([c[0] for c in R['SpikF (paper)']]), np.mean([c[1] for c in R['SpikF (paper)']])
    adopt = bool(tm.mean() <= pm - MARGIN + 1e-12 and ta.mean() <= pa - MARGIN + 1e-12)
    dec = dict(user_rule=dict(tuned_mse=float(tm.mean()), tuned_mae=float(ta.mean()), spikf_paper_mse=float(pm), spikf_paper_mae=float(pa),
                              threshold_mse=float(pm - MARGIN), threshold_mae=float(pa - MARGIN), passed=adopt,
                              base_model='tuned pop LIF (나)' if adopt else 'pop LIF (나)+aux (rd settings)'),
               chosen={d: dict(name=fin[d]['chosen_name'], settings=fin[d]['chosen_settings'], val_scores=fin[d]['scores']) for d in ST.DSS},
               shas=dict(tune=res['shas'], rd_r1=t.shas))
    T = SR.clear('ett', tm, um); T.update(margin_mse=float(um.mean() - tm.mean()), margin_mae=float(ua.mean() - ta.mean()))
    T['adoption'] = 'pass' if T['margin_mse'] >= GAIN - 1e-12 and T['margin_mae'] >= GAIN - 1e-12 else 'below'
    S = SR.clear('ett', tm, fm); S.update(margin_mse=float(fm.mean() - tm.mean()), margin_mae=float(fa.mean() - ta.mean()),
                                          energy_x=float(te.mean() / fe.mean()))
    acc = S['margin_mse'] >= GAIN - 1e-12 and S['margin_mae'] >= GAIN - 1e-12
    S['adoption'] = 'pass' if acc and S['energy_x'] <= EMAX else ('energy over' if acc else 'below')
    dec.update(T=T, S_vs_spikformer_de=S,
               vs_second=dict(margin_mse=float(sm.mean() - tm.mean()), margin_mae=float(sa.mean() - ta.mean()),
                              energy_x=float(te.mean() / se.mean())))
    F = {}
    for nm, per in R.items():
        rm, ra = np.mean([c[0] for c in per]), np.mean([c[1] for c in per])
        ex = float(te.mean() / np.mean([c[2] for c in per])) if per[0][2] is not None else None
        ok = rm - tm.mean() >= GAIN - 1e-12 and ra - ta.mean() >= GAIN - 1e-12
        F[nm] = dict(margin_mse=float(rm - tm.mean()), margin_mae=float(ra - ta.mean()), energy_x=ex,
                     adoption='pass' if ok and (ex is None or ex <= EMAX) else ('energy over' if ok else 'not passed'))
    dec['F'] = F
    # post hoc: validation score vs test change over the configs of each dataset
    ph = {}
    for d in ST.DSS:
        ks = [k for k in [ST.BASE] + res['configs'][d]]
        vs = [ST.score(V, d, k) for k in ks]
        ts = [float(np.mean([float(V[(d, k, p, s)]['mse']) / float(V[(d, ST.BASE, p, s)]['mse']) - 1 for p in ST.PLS for s in ST.SEEDS]))
              for k in ks]
        ph[d] = dict(spearman=spearman(vs, ts), n=len(ks),
                     configs={ST.name(k): dict(val=v, test_mse_rel=x, energy_uJ=float(np.mean([float(V[(d, k, p, s)]['syn_energy_uJ'])
                                                                                                 for p in ST.PLS for s in ST.SEEDS])))
                              for k, v, x in zip(ks, vs, ts)})
    dec['posthoc_val_test'] = ph
    # text
    o = ['# ETT tuning of pop LIF (나): pre-registered reading\n',
         f'Pre-registered: docs/MODI_PROJECT_LOG.md 2026-11-29. Code versions: tuning {res["shas"]}, reference {t.shas}. '
         'Selection on validation only (select_memdtune.py); test read here.\n',
         '## Decision (user rule 11-29)\n',
         f'- tuned pop LIF (나), 4-cell mean: MSE {tm.mean():.5f}, MAE {ta.mean():.5f}',
         f'- SpikF paper {pm:.4f} / {pa:.4f} -> threshold {pm - MARGIN:.4f} / {pa - MARGIN:.4f}',
         f'- **{"passed" if adopt else "not passed"} -> base model = {dec["user_rule"]["base_model"]}**\n',
         '## Chosen settings (validation; score = mean relative change of the best validation L1 vs the current setting)\n',
         '| dataset | chosen | lr | emb | patch | Neocortex layers | score % |', '|---|---|---|---|---|---|---|']
    for d in ST.DSS:
        c = fin[d]['chosen_settings']
        o.append(f'| {d} | {fin[d]["chosen_name"]} | {c["lr"]} | {c["emb"]} | {c["patch"]} | {c["tl"]} | {fin[d]["scores"][fin[d]["chosen_name"]] * 100:+.3f} |')
    o += ['', '| dataset | config | val score % | test MSE change % (post hoc) | energy µJ |', '|---|---|---|---|---|']
    for d in ST.DSS:
        for nm, x in ph[d]['configs'].items():
            o.append(f'| {d} | {nm} | {x["val"] * 100:+.3f} | {x["test_mse_rel"] * 100:+.3f} | {x["energy_uJ"]:.2f} |')
        o.append(f'| {d} | Spearman (val, test) | {ph[d]["spearman"]:+.2f} over {ph[d]["n"]} configs | | |')
    o += ['', '## Per cell (test MSE / MAE, mean of 3 seeds)\n',
          '| model | ' + ' | '.join(f'{d} H{p}' for d, p in SR.CELLS) + ' | 4-cell | energy µJ |', '|---|' + '---|' * 6]

    def cells(m, a_, e_):
        cm = [f'{m[i * 3:(i + 1) * 3].mean():.4f} / {a_[i * 3:(i + 1) * 3].mean():.4f}' for i in range(4)]
        return ' | '.join(cm) + f' | {m.mean():.4f} / {a_.mean():.4f} | {e_.mean():.2f}'
    o.append(f'| tuned pop LIF (나) | {cells(tm, ta, te)} |')
    o.append(f'| pop LIF (나), current | {cells(um, ua, ue)} |')
    o.append(f'| pop LIF (나)+aux | {cells(sm, sa, se)} |')
    o.append(f'| Spikformer(DE) | {cells(fm, fa, fe)} |')
    for nm, per in R.items():
        o.append(f'| {nm} | ' + ' | '.join(f'{c[0]:.4f} / {c[1]:.4f}' for c in per) +
                 f' | {np.mean([c[0] for c in per]):.4f} / {np.mean([c[1] for c in per]):.4f} | '
                 f'{"—" if per[0][2] is None else f"{np.mean([c[2] for c in per]):.2f}"} |')
    o += ['', '## Also reported\n', '| comparison | statistic | lower pairs | verdict | margin MSE / MAE | energy × | adoption |',
          '|---|---|---|---|---|---|---|',
          f'| T tuned − current | {T["stat"]:+.2f} % | {T["pos"]}/{T["n"]} | **{T["verdict"]}** | {T["margin_mse"]:+.4f} / {T["margin_mae"]:+.4f} | '
          f'{te.mean() / ue.mean():.2f} | {T["adoption"]} |',
          f'| tuned − Spikformer(DE) (untuned; not fair) | {S["stat"]:+.2f} % | {S["pos"]}/{S["n"]} | **{S["verdict"]}** | '
          f'{S["margin_mse"]:+.4f} / {S["margin_mae"]:+.4f} | {S["energy_x"]:.2f} | {S["adoption"]} |',
          f'| tuned − pop LIF (나)+aux | | | | {dec["vs_second"]["margin_mse"]:+.4f} / {dec["vs_second"]["margin_mae"]:+.4f} | '
          f'{dec["vs_second"]["energy_x"]:.2f} | |']
    for nm, x in F.items():
        exs = '—' if x['energy_x'] is None else f'{x["energy_x"]:.3f}'
        o.append(f'| tuned vs {nm} | | | | {x["margin_mse"]:+.4f} / {x["margin_mae"]:+.4f} | {exs} | {x["adoption"]} |')
    be = [f'{d} H{p} seed {s}: {V[(d, chosen[d], p, s)]["best_epoch_val_epochs"]} ({V[(d, chosen[d], p, s)]["time_s"]} s)' for d, p, s in pairs]
    o += ['', 'Best epoch : best val : epochs run : step (tuned runs):', ''] + [f'- {x}' for x in be]
    od = os.path.join(a.root, 'forecasting', 'results', ST.SUITE); os.makedirs(od, exist_ok=True)
    txt = '\n'.join(o) + '\n'
    open(os.path.join(od, 'summary.md'), 'w').write(txt)
    json.dump(dec, open(os.path.join(od, 'decision.json'), 'w'), indent=1, sort_keys=True)
    print(txt)


if __name__ == '__main__':
    main()
