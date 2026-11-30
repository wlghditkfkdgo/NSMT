"""MODI 2026-11-30 (user decision 11-30 "1. [16 run + 학습 없는 의존도 평가] 진행"; pre-registered in docs/MODI_PROJECT_LOG.md 2026-11-30):
pre-registered reading of the Neocortex memory / order controls of the base pop LIF (나) on MIT-BIH and Sleep-EDF.

Rows (fail closed: every needed row once, the settings below, finite values, no SKIP, one code sha per suite and the same sha in both new
suites, no unexpected row in a new suite):
  new  flif-v1-mitbih-ctl  rd_pop_lif_memd_nml / rd_pop_lif_memd_nshuf x seeds 42 / 7 / 2026 + rd_pop_lif_memd seed 42 (reproduction);
                           epochs 30, lr 0.01, val 0, wdx 1, pe 0, aux 0, dataset MITBIH
       flif-v1-sleep-ctl   q_pop_lif_memd_nml / q_pop_lif_memd_nshuf x folds 0-4 + q_pop_lif_memd fold 0 (reproduction); lr 0.003,
                           select_sleep.check (epochs 30, batch 64, seed 42)
  base pop LIF (나) and Spikformer(DE): summarize_rd.load_mitbih / load_sleep (flif-v1-mitbih-rd + -r1; flif-v1-sleep5 + the Sleep
       reference suites), as in the 11-29 rd summary.
Reproduction (gate): each reproduction row must equal the stored base row in every field except time_s / sha / dir / out (the run time,
code version and the two file paths; 'out' added 11-30 10:58 after the first run stopped on it -- correction logged) (string-identical);
otherwise STOP (the stored base is then not a valid pair for the new controls).
Comparisons (A − B, macro-F1 in %p over the 3 seed / 5 fold pairs; summarize_rd.clear and summarize_rd.adoption):
  C1 base − memoryless control   (memory gain)      C2 base − order-shuffled control   (order gain)
  C3 base − Spikformer(DE)       (as 11-29)         C4 memoryless − Spikformer(DE)     C5 shuffled − Spikformer(DE)
  clear difference: MIT-BIH mean >= +0.5 %p and >= 2/3 positive, Sleep >= +1.0 %p and >= 4/5 (worse mirrored);
  adoption bar (user 11-27): mean gain >= +0.1 %p and syops energy <= 1.5x.
Decisions per task: memory gain shown iff C1 adoption pass; order gain shown iff C2 adoption pass; Neocortex contribution shown on the
task iff C3 adoption pass and (memory or order gain shown). Both verdicts are reported.
Writes classification/results/flif-v1-cls-ctl/{summary.md, decision.json}.
usage (classification folder): python summarize_ctl.py [--root <nsmt_flif_v1 copy, for tests>]
"""
import argparse
import json
import math
import os

import numpy as np

import summarize_rd as SR
import select_sleep as SS

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = ('42', '7', '2026')
COND = {'mitbih': {'base': 'rd_pop_lif_memd', 'nml': 'rd_pop_lif_memd_nml', 'nshuf': 'rd_pop_lif_memd_nshuf'},
        'sleep': {'base': 'q_pop_lif_memd', 'nml': 'q_pop_lif_memd_nml', 'nshuf': 'q_pop_lif_memd_nshuf'}}
NEW = {'mitbih': 'flif-v1-mitbih-ctl', 'sleep': 'flif-v1-sleep-ctl'}
NAME = {'base': 'pop LIF (나)', 'nml': 'memoryless Neocortex', 'nshuf': 'order-shuffled Neocortex', 'SF': 'Spikformer(DE)'}
TASKN = {'mitbih': 'MIT-BIH', 'sleep': 'Sleep-EDF'}
SKIPK = ('time_s', 'sha', 'dir', 'out')   # MODI 2026-11-30 10:58 correction: 'out' (the Sleep stdout path, which carries date / suite / sha)
                                          # was missing; it is a file path like dir, not a measured value
COMPS = [('C1', 'base', 'nml'), ('C2', 'base', 'nshuf'), ('C3', 'base', 'SF'), ('C4', 'nml', 'SF'), ('C5', 'nshuf', 'SF')]


def stop(msg):
    raise SystemExit(f'STOP: {msg}')


def load_new(root, task):
    path = os.path.join(root, 'classification', 'results', NEW[task], 'raw.txt')
    rows = SR.read(path)                                            # stops on SKIP lines
    c = COND[task]
    if task == 'mitbih':
        want = {(c[m], s) for m in ('nml', 'nshuf') for s in SEEDS} | {(c['base'], '42')}
    else:
        want = {(c[m], '0.003', f) for m in ('nml', 'nshuf') for f in range(5)} | {(c['base'], '0.003', 0)}
    got, sh = {}, set()
    for r in rows:
        key = (r['cond'], r['seed']) if task == 'mitbih' else (r['cond'], r['lr'], int(r['fold']))
        if key not in want:
            stop(f'unexpected row {key} in {NEW[task]}')
        if key in got:
            stop(f'duplicate {key} ({NEW[task]})')
        if task == 'mitbih':
            bad = {k: r.get(k) for k, v in (('epochs', '30'), ('lr', '0.01'), ('val', '0'), ('wdx', '1'), ('pe', '0'), ('dataset', 'MITBIH'),
                                             ('aux', '0')) if r.get(k) != v}
            if bad:
                stop(f'{key} settings {bad}')
            SR.finite(r, ('f1', 'overall_acc', 'syn_energy_uJ', 'firing_rate', 'rho_neo'), key)
        else:
            SS.check(r, key); SR.finite(r, ('syops_firing_rate', 'rho_neo'), key)
        got[key] = r; sh.add(r['sha'])
    miss = sorted(want - set(got), key=str)
    if miss:
        stop(f'{NEW[task]} missing {miss[:4]} ({len(miss)})')
    if len(sh) != 1:
        stop(f'{NEW[task]} code versions {sorted(sh)}')
    return got, sh.pop()


def repro(task, stored, new):
    ks = set(stored) | set(new)
    diff = sorted(k for k in ks if k not in SKIPK and stored.get(k) != new.get(k))
    if diff:
        stop(f'{task} reproduction differs from the stored base in {diff[:6]} '
             f'({", ".join(f"{k}: {stored.get(k)} vs {new.get(k)}" for k in diff[:3])})')
    return len(ks - set(SKIPK))


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--root', default=os.path.dirname(HERE)); a = ap.parse_args(argv)
    SS.HERE = os.path.join(a.root, 'classification')
    load = {'mitbih': SR.load_mitbih, 'sleep': SR.load_sleep}
    dec = {'tasks': {}}
    L = ['# Neocortex memory / order controls of pop LIF (나) on MIT-BIH and Sleep-EDF (pre-registered reading)', '',
         'Pre-registered: docs/MODI_PROJECT_LOG.md 2026-11-30. A − B in macro-F1 %p over the pairs (MIT-BIH 3 seeds, Sleep-EDF 5 folds). '
         'Clear difference: MIT-BIH mean ≥ +0.5 %p and ≥ 2/3 positive, Sleep ≥ +1.0 %p and ≥ 4/5 (worse mirrored). Adoption bar: mean gain '
         '≥ +0.1 %p and energy ≤ 1.5×.', '']
    new_shas = set()
    for task in ('mitbih', 'sleep'):
        t = load[task](a.root)
        got, sha = load_new(a.root, task); new_shas.add(sha)
        c = COND[task]
        base_key = (c['base'], '42') if task == 'mitbih' else (c['base'], '0.003', 0)
        nrep = repro(task, t.T[base_key], got[base_key])
        T = dict(t.T)
        for k, r in got.items():
            if k != base_key:
                T[k] = r
        tt = SR.Task(task, T, lambda m, c=c: c[m], t.pairs, dict(t.shas, **{NEW[task]: [sha]}))
        met = SR.metric(task)
        val = lambda m: tt.values(m, met) * 100
        fr = 'firing_rate' if task == 'mitbih' else 'syops_firing_rate'
        units = [p[-1] for p in tt.pairs]
        L += [f'## {TASKN[task]}', '', f'Reproduction: the new {c["base"]} run ({"seed 42" if task == "mitbih" else "fold 0"}) equals the stored '
              f'one in all {nrep} compared fields. Code versions: {tt.shas}.', '',
              '| model | macro-F1 ' + '/'.join(str(u) for u in units) + ' | mean | energy µJ | × Spikformer(DE) | Neocortex firing (rho_neo) | firing rate |',
              '|---|---|---|---|---|---|---|']
        e0 = tt.values('SF', 'syn_energy_uJ').mean()
        for m in ('base', 'nml', 'nshuf', 'SF'):
            v = val(m); e = tt.values(m, 'syn_energy_uJ').mean()
            rn = tt.values(m, 'rho_neo').mean() if m != 'SF' else float('nan')
            L.append(f'| {NAME[m]} | {" / ".join(f"{x:.2f}" for x in v)} | {v.mean():.2f} | {e:.2f} | {e / e0:.2f} | '
                     f'{"—" if m == "SF" else f"{rn:.4f}"} | {tt.values(m, fr).mean():.4f} |')
        L += ['', '| id | A − B | mean %p | positive pairs | clear difference | gain %p | energy A/B | adoption |', '|---|---|---|---|---|---|---|---|']
        dt = {'comparisons': {}, 'units': units, 'reproduction_fields': nrep}
        for cid, A, B in COMPS:
            cl = SR.clear(task, val(A), val(B))
            ad = SR.adoption(task, tt, A, ref=B)
            dt['comparisons'][cid] = dict(A=A, B=B, mean=cl['stat'], positive=cl['pos'], n=cl['n'], verdict=cl['verdict'],
                                          gain=ad['gain'], energy_x=ad['energy_x'], adoption=ad['adoption'])
            L.append(f'| {cid} | {NAME[A]} − {NAME[B]} | {cl["stat"]:+.2f} | {cl["pos"]}/{cl["n"]} | {cl["verdict"]} | {ad["gain"]:+.2f} | '
                     f'{ad["energy_x"]:.2f} | **{ad["adoption"]}** |')
        cc = dt['comparisons']
        dt['memory_gain'] = 'shown' if cc['C1']['adoption'] == 'pass' else 'not shown'
        dt['order_gain'] = 'shown' if cc['C2']['adoption'] == 'pass' else 'not shown'
        dt['contribution'] = ('shown' if cc['C3']['adoption'] == 'pass' and 'shown' in (dt['memory_gain'], dt['order_gain'])
                              else 'not shown')
        L += ['', f'- memory gain (C1): **{dt["memory_gain"]}**; order gain (C2): **{dt["order_gain"]}**; '
              f'Neocortex contribution on {TASKN[task]} (C3 pass and C1 or C2 pass): **{dt["contribution"]}**', '']
        dec['tasks'][task] = dt
    if len(new_shas) != 1:
        stop(f'the two new suites have different code versions {sorted(new_shas)}')
    for v in dec['tasks'].values():
        for x in v['comparisons'].values():
            if not all(math.isfinite(x[k]) for k in ('mean', 'gain', 'energy_x')):
                stop('non-finite comparison')
    dec['new_sha'] = new_shas.pop()
    od = os.path.join(a.root, 'classification', 'results', 'flif-v1-cls-ctl')
    os.makedirs(od, exist_ok=True)
    open(os.path.join(od, 'summary.md'), 'w').write('\n'.join(L) + '\n')
    json.dump(dec, open(os.path.join(od, 'decision.json'), 'w'), indent=1)
    print('\n'.join(L))
    print('all checks passed')
    return dec


if __name__ == '__main__':
    main()
