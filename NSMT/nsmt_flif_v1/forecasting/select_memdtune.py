"""MODI 2026-11-29 (ETT tuning of pop LIF (나) = rd_pop_lif_memd; user decisions 11-29; approved plan 1-snuggly-galaxy.md, sections 1-2):
pre-registered selection on VALIDATION only. Nothing here reads a test value.

Search, per dataset, one axis at a time around the runner defaults (run_ett_dual.sh; ETTh2 lr 0.0005, emb 64, patch 8, Neocortex layers
1; ETTm2 the same with 2 layers), seeds 42 / 7 / 2026, horizons 96 / 720:
  stage 1   lr {0.00025, 0.001}, emb {32, 128}, patch {4, 16}, Neocortex layers ETTh2 {2, 3} / ETTm2 {1, 3}  (8 configs x 6 = 48 runs)
  stage 2a  one more step on an axis whose stage-1 winner is an end value: lr 0.00025 -> 0.000125, 0.001 -> 0.002; emb 128 -> 256;
            patch 4 -> 2, 16 -> 32; layers 3 -> 4
  stage 2b  when >= 2 axes have a new value (the 2a value if it beat the stage-1 winner): their combination (one config)
  final     per dataset the config with the lowest score among the current setting (score 0) and every config run.
Score v(c, d) = mean over the 6 (horizon, seed) pairs of val_L1(c) / val_L1(current) - 1, val_L1 = val_loss_best (the best validation L1,
the checkpoint criterion; checked equal to the second field of best_epoch_val_epochs). A new axis value wins only with v < 0.
The current setting = the 12 rd_pop_lif_memd rows of flif-v1-ett-rd (sha ebcf18399; python code unchanged since).
Fail closed: SKIP lines, missing / duplicate / unexpected rows, non-finite values, settings other than seq_len 96, wdx 1, vpe 4, pe 0
(and no wd / drop / bs / wu / auxs), more than one code version in the tuning suite, a run folder whose name does not carry the
intended patch / layers / emb / epochs / lr, or a mismatch with an earlier select_*.json.
usage (forecasting folder): python select_memdtune.py --stage plan|1|2a|final [--queue <file>] [--root <nsmt_flif_v1 copy, for tests>]
  plan: write the stage-1 queue; 1: stage-1 selection + the 2a queue; 2a: 2a reading + the 2b queue; final: the final choice.
"""
import argparse
import itertools
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'classification'))
from summarize_rd import finite, read  # noqa: E402  (read stops on SKIP lines)

DSS, PLS, SEEDS = ('ETTm2', 'ETTh2'), ('96', '720'), ('42', '7', '2026')
DEF = {'ETTh2': dict(lr='0.0005', emb='64', patch='8', tl='1'), 'ETTm2': dict(lr='0.0005', emb='64', patch='8', tl='2')}
EPOCHS = {'ETTh2': 100, 'ETTm2': 50}
AXES = ('lr', 'emb', 'patch', 'tl')
AX1 = {'lr': {d: ('0.00025', '0.001') for d in DSS}, 'emb': {d: ('32', '128') for d in DSS},
       'patch': {d: ('4', '16') for d in DSS}, 'tl': {'ETTh2': ('2', '3'), 'ETTm2': ('1', '3')}}
EXT = {'lr': {'0.00025': '0.000125', '0.001': '0.002'}, 'emb': {'128': '256'}, 'patch': {'4': '2', '16': '32'}, 'tl': {'3': '4'}}
ENV = {'lr': 'LR', 'emb': 'EMB', 'patch': 'PATCH', 'tl': 'TL'}
COND, SUITE, BASE_SUITE, BASE_SHA = 'rd_pop_lif_memd', 'flif-v1-ett-memdtune', 'flif-v1-ett-rd', 'ebcf18399'
RUNNER = 'nsmt_flif_v1/forecasting/scripts/run_ett_dual.sh'
BASE = ()


def key_of(settings):
    """settings: {axis: value} of the non-default values -> a hashable config key (() = the current setting)."""
    return tuple(sorted(settings.items()))


def full(ds, key):
    c = dict(DEF[ds]); c.update(dict(key)); return c


def name(key):
    return 'current' if key == BASE else ', '.join(f'{k} {v}' for k, v in key)


def queue_lines(ds, key):
    env = ' '.join(f'{ENV[k]}={v}' for k, v in key)
    return [f'COND={COND} SUITE={SUITE} {env} bash {RUNNER} {ds} {pl} {s}' for pl in PLS for s in SEEDS]


def stage1_configs():
    return {d: [key_of({a: v}) for a in AXES for v in AX1[a][d]] for d in DSS}


def check_row(r, ds, key, where):
    bad = {k: r.get(k) for k, v in (('seq_len', '96'), ('wdx', '1'), ('vpe', '4'), ('pe', '0'), ('cond', COND)) if r.get(k) != v}
    bad.update({k: r[k] for k in ('wd', 'drop', 'bs', 'wu', 'auxs') if k in r})
    if bad:
        raise SystemExit(f'STOP: {where} {ds} {name(key)} settings {bad}')
    finite(r, ('mse', 'mae', 'syn_energy_uJ', 'val_loss_best'), (where, ds, name(key)))
    bv = float(r['best_epoch_val_epochs'].split(':')[1])
    if abs(bv - float(r['val_loss_best'])) > 1e-6:
        raise SystemExit(f'STOP: {where} {ds} {name(key)} val_loss_best {r["val_loss_best"]} != best_epoch_val_epochs {bv}')
    c = full(ds, key)
    want = (f'+patch_size+{c["patch"]}+time_num_layers+{c["tl"]}+embed_dim+{c["emb"]}+', f'+epoch+{EPOCHS[ds]}+lr+{c["lr"]}+')
    if not all(w in r['dir'] for w in want):
        raise SystemExit(f'STOP: {where} {ds} {name(key)} run folder does not carry {want}: {r["dir"]}')


def load(root, configs, strict=True):
    """configs: {ds: [keys]} expected in the tuning suite (each x 2 horizons x 3 seeds). strict: every row of the suite must be one of
    them; strict=False skips rows of other configs (used to recompute an earlier stage; the stage's own strict load checks them).
    Returns V[(ds, key, pl, seed)] (the current setting under key ()) and the tuning-suite shas."""
    V = {}
    for r in read(os.path.join(root, 'forecasting', 'results', BASE_SUITE, 'raw.txt')):
        if r.get('cond') != COND:
            continue
        k = (r['ds'], BASE, r['pl'], r['seed'])
        if r['ds'] not in DSS or r['pl'] not in PLS or r['seed'] not in SEEDS:
            raise SystemExit(f'STOP: unexpected current-setting row {k}')
        if any(a in r for a in AXES) or r.get('sha') != BASE_SHA:
            raise SystemExit(f'STOP: current-setting row {k} with overrides or sha {r.get("sha")}')
        if k in V:
            raise SystemExit(f'STOP: duplicate current-setting row {k}')
        check_row(r, r['ds'], BASE, 'current'); V[k] = r
    if len(V) != len(DSS) * len(PLS) * len(SEEDS):
        raise SystemExit(f'STOP: {len(V)} current-setting rows, need {len(DSS) * len(PLS) * len(SEEDS)}')
    p = os.path.join(root, 'forecasting', 'results', SUITE, 'raw.txt')
    rows = read(p) if os.path.exists(p) else []
    want = {(d, k, pl, s) for d in DSS for k in configs.get(d, []) for pl in PLS for s in SEEDS}
    shas = set()
    for r in rows:
        ds = r.get('ds')
        if ds not in DSS:
            raise SystemExit(f'STOP: unexpected dataset {ds}')
        key = key_of({a: r[a] for a in AXES if a in r})
        k = (ds, key, r.get('pl'), r.get('seed'))
        if k not in want:
            if strict or key not in set(itertools.chain.from_iterable(possible_configs().values())):
                raise SystemExit(f'STOP: unexpected row {ds} {name(key)} H{r.get("pl")} seed {r.get("seed")}')
            continue
        if k in V:
            raise SystemExit(f'STOP: duplicate row {ds} {name(key)} H{r["pl"]} seed {r["seed"]}')
        check_row(r, ds, key, SUITE); V[k] = r; shas.add(r['sha'])
    miss = sorted(want - set(V))
    if miss:
        raise SystemExit(f'STOP: missing {len(miss)} rows, e.g. {[(m[0], name(m[1]), m[2], m[3]) for m in miss[:3]]}')
    if len(shas) > 1:
        raise SystemExit(f'STOP: {SUITE} code versions {sorted(shas)}')
    return V, sorted(shas)


def possible_configs():
    """Every config any stage could run (for the non-strict skip and the output-path test): each axis at its default, a stage-1 value
    or a 2a value, with at least one axis changed."""
    out = {}
    for d in DSS:
        opts = {a: [None] + list(AX1[a][d]) + [EXT[a][v] for v in AX1[a][d] if v in EXT[a]] for a in AXES}
        out[d] = [key_of({a: v for a, v in zip(AXES, combo) if v is not None}) for combo in itertools.product(*(opts[a] for a in AXES))
                  if any(v is not None for v in combo)]
    return out


def score(V, ds, key):
    if key == BASE:
        return 0.
    r = [float(V[(ds, key, pl, s)]['val_loss_best']) / float(V[(ds, BASE, pl, s)]['val_loss_best']) - 1. for pl in PLS for s in SEEDS]
    v = float(np.mean(r))
    if not math.isfinite(v):
        raise SystemExit(f'STOP: score {ds} {name(key)} = {v}')
    return v


def stage1(V):
    out = {}
    for d in DSS:
        ax = {}
        for a in AXES:
            sc = {v: score(V, d, key_of({a: v})) for v in AX1[a][d]}
            best = min(AX1[a][d], key=lambda v: sc[v])                  # ties: the first listed value
            win = best if sc[best] < 0 else None
            ax[a] = dict(scores=sc, winner=win, ext=EXT[a].get(win) if win else None)
        out[d] = ax
    return out


def ext_configs(s1):
    return {d: [key_of({a: s1[d][a]['ext']}) for a in AXES if s1[d][a]['ext']] for d in DSS}


def stage2a(V, s1):
    out = {}
    for d in DSS:
        val, ext_scores = {}, {}
        for a in AXES:
            w = s1[d][a]['winner']
            if w is None:
                continue
            e = s1[d][a]['ext']
            se = score(V, d, key_of({a: e})) if e else None
            ext_scores[a] = se
            val[a] = e if (e is not None and se < s1[d][a]['scores'][w]) else w
        out[d] = dict(values=val, ext_scores=ext_scores, combo=key_of(val) if len(val) >= 2 else None)
    return out


def build(root, upto):
    """Recompute every stage up to `upto` ('1', '2a', 'final') from the rows. Each stage's expected rows are fixed by the earlier stages,
    which are recomputed from their own rows only."""
    c1 = stage1_configs()
    V1, sh = load(root, c1, strict=(upto == '1'))
    s1 = stage1(V1); ex = ext_configs(s1)
    res = dict(s1=s1, ext=ex, configs=c1, V=V1, shas=sh)
    if upto == '1':
        return res
    c2 = {d: c1[d] + ex[d] for d in DSS}
    V2, sh = load(root, c2, strict=(upto == '2a'))
    s2 = stage2a(V2, s1)
    res.update(s2=s2, configs=c2, V=V2, shas=sh)
    if upto == '2a':
        return res
    c3 = {d: c2[d] + ([s2[d]['combo']] if s2[d]['combo'] and s2[d]['combo'] not in c2[d] else []) for d in DSS}
    V, sh = load(root, c3, strict=True)
    fin = {}
    for d in DSS:
        keys = [BASE] + c3[d]
        sc = {k: score(V, d, k) for k in keys}
        best = min(keys, key=lambda k: sc[k])                           # ties: the current setting, then the run order
        fin[d] = dict(scores={name(k): v for k, v in sc.items()}, chosen=list(map(list, best)), chosen_name=name(best),
                      chosen_settings=full(d, best))
    res.update(final=fin, configs=c3, V=V, shas=sh)
    return res


def to_json(res, upto):
    j = {'stage': upto, 'shas': res['shas'],
         'stage1': {d: {a: dict(scores=res['s1'][d][a]['scores'], winner=res['s1'][d][a]['winner'], ext=res['s1'][d][a]['ext'])
                        for a in AXES} for d in DSS},
         'configs': {d: [name(k) for k in res['configs'][d]] for d in DSS}}
    if 's2' in res:
        j['stage2a'] = {d: dict(values=res['s2'][d]['values'], ext_scores=res['s2'][d]['ext_scores'],
                                combo=None if res['s2'][d]['combo'] is None else name(res['s2'][d]['combo'])) for d in DSS}
    if 'final' in res:
        j['final'] = res['final']
    return j


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True, choices=['plan', '1', '2a', 'final'])
    ap.add_argument('--queue'); ap.add_argument('--root', default=os.path.dirname(HERE)); a = ap.parse_args(argv)
    od = os.path.join(a.root, 'forecasting', 'results', SUITE)
    if a.stage == 'plan':
        lines = [ln for d in DSS for k in stage1_configs()[d] for ln in queue_lines(d, k)]
        open(a.queue, 'w').write('\n'.join(lines) + '\n'); print(f'stage-1 queue: {len(lines)} jobs -> {a.queue}'); return
    res = build(a.root, a.stage)
    j = to_json(res, a.stage)
    for prev in ('1', '2a'):                                            # an earlier stage's file must agree with the recomputation
        f = os.path.join(od, f'select_{prev}.json')
        if prev != a.stage and os.path.exists(f) and ['1', '2a', 'final'].index(prev) < ['1', '2a', 'final'].index(a.stage):
            old = json.load(open(f))
            keys = ['stage1'] + (['stage2a'] if prev == '2a' else [])
            if any(json.dumps(old[k], sort_keys=True) != json.dumps(j[k], sort_keys=True) for k in keys):
                raise SystemExit(f'STOP: {f} differs from the recomputation')
    os.makedirs(od, exist_ok=True)
    json.dump(j, open(os.path.join(od, f'select_{a.stage}.json'), 'w'), indent=1, sort_keys=True)
    if a.stage == '1':
        lines = [ln for d in DSS for k in res['ext'][d] for ln in queue_lines(d, k)]
    elif a.stage == '2a':
        lines = [ln for d in DSS if res['s2'][d]['combo'] and res['s2'][d]['combo'] not in res['configs'][d]
                 for ln in queue_lines(d, res['s2'][d]['combo'])]
    else:
        lines = None
    if lines is not None:
        if not a.queue:
            raise SystemExit('STOP: --queue needed')
        open(a.queue, 'w').write(''.join(ln + '\n' for ln in lines)); print(f'stage-{a.stage} next queue: {len(lines)} jobs -> {a.queue}')
    for d in DSS:
        s1 = j['stage1'][d]
        print(d, 'stage 1:', {ax: (s1[ax]['winner'], {v: round(x * 100, 3) for v, x in s1[ax]['scores'].items()}) for ax in AXES})
        if 'stage2a' in j:
            print(d, 'stage 2a:', j['stage2a'][d])
        if 'final' in j:
            print(d, 'final:', j['final'][d]['chosen_name'], {k: round(v * 100, 3) for k, v in j['final'][d]['scores'].items()})


if __name__ == '__main__':
    main()
