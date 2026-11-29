"""MODI 2026-11-30 ((나), pre-registered in docs/MODI_PROJECT_LOG.md 2026-11-30): no-training order / memory reliance of the new
patch-32 models of suite flif-v1-ett-taum, with the evaluation of order_eval_p32.py (11-29; its one_run, unchanged): body / all / neo
(random token order per row, R = 5, generator seed 1000 + r) and memoff (the Neocortex runs every token alone). Normal must reproduce
the logged test MSE / MAE (2e-6); body = neo (1e-4) for models with a Neocortex memory; memoryless model body = normal (1e-4).
Models (12 runs each): taum = pop LIF (나) with tau 1.463 / 2.417 / 4.395 / 8.385 (rd_pop_lif_memd, PT), taum_nml = its memoryless
control (checks only), lif32 = LIF Neocortex (rd_lif_memd), flif32 = f-LIF Neocortex (rd_flif_memd); all PATCH=32 (stride 16, 6 tokens).
Reading (as 11-29): "relies" = mean r >= +0.5 % and r > 0 in >= 10 of 12 runs, else "barely relies". Reliance is not gain.
usage (classification folder): python order_eval_taum.py --shard i/4 | --summarize | --smoke [--suite smoke-taum-20261130]
Rows: forecasting/results/flif-v1-ett-taum-order/shard<i>of<k>.jsonl; summary forecasting/results/flif-v1-ett-taum-order.{json,md}.
"""
import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import order_eval_p32 as OE  # noqa: E402

SU = 'flif-v1-ett-taum'
PTV = '1.463,2.417,4.395,8.385'
OUTD = os.path.join(OE.FC, SU + '-order')
MODELS = {'taum': (SU, 'rd_pop_lif_memd', '32', 6, 'pop'),
          'taum_nml': (SU, 'rd_pop_lif_memd_nml', '32', 6, 'nml'),
          'lif32': (SU, 'rd_lif_memd', '32', 6, 'pop'),
          'flif32': (SU, 'rd_flif_memd', '32', 6, 'pop')}
NAMES = {'taum': 'pop LIF (나), tau matched (taum)', 'taum_nml': 'pop LIF (나), tau matched, memoryless Neocortex',
         'lif32': 'LIF Neocortex, patch 32', 'flif32': 'f-LIF Neocortex, patch 32'}
PT_OF = {'taum': PTV, 'taum_nml': PTV, 'lif32': None, 'flif32': None}


def runs(suite=SU, smoke=False):
    got = {}
    for ln in open(os.path.join(OE.FC, suite, 'raw.txt')):
        if ln.startswith('SKIP'):
            raise RuntimeError(f'{suite}: SKIP line')
        if not ln.startswith('RESULT'):
            continue
        d = dict(t.split('=', 1) for t in ln.split()[1:] if '=' in t)
        m = next((k for k, v in MODELS.items() if v[1] == d['cond']), None)
        if m is None or (smoke and m == 'taum' and 'pt' not in d):     # smoke suite: the default-identity run (no PT) is not evaluated
            continue
        if d.get('patch') != '32' or d.get('pt') != PT_OF[m] or d.get('pe') != '0' or d.get('seq_len') != '96' or 'stride' in d:
            raise RuntimeError(f'{suite} {d["cond"]}: unexpected row (patch {d.get("patch")}, pt {d.get("pt")}, pe {d.get("pe")})')
        k = (m, d['ds'], int(d['pl']), int(d['seed']))
        if k in got:
            raise RuntimeError(f'{suite}: duplicate {k}')
        got[k] = d
    keys = [(m, 'ETTh2', 96, 42) for m in MODELS] if smoke else [(m, ds, pl, s) for m in MODELS for ds, pl in OE.CELLS for s in OE.SEEDS]
    if any(k not in got for k in keys) or (not smoke and len(got) != len(keys)):
        raise RuntimeError(f'{suite}: {len(got)} rows, missing {[k for k in keys if k not in got]}')
    return [k + (got[k],) for k in keys]


def install():
    OE.MODELS = MODELS
    OE.NAMES = NAMES


def shard_main(shard):
    i, k = (int(x) for x in shard.split('/'))
    if not 0 <= i < k:
        raise ValueError('--shard i/k with 0 <= i < k')
    install()
    todo = runs()[i::k]
    os.makedirs(OUTD, exist_ok=True)
    path = os.path.join(OUTD, f'shard{i}of{k}.jsonl')
    if os.path.exists(path) or os.path.exists(path + '.part'):
        raise RuntimeError(f'{path} exists (refusing to overwrite)')
    with open(path + '.part', 'w') as f:
        for model, ds, pl, seed, d in todo:
            row = OE.one_run(model, ds, pl, seed, d)
            f.write(json.dumps(row) + '\n'); f.flush()
            print(f'done {model} {ds} {pl} {seed} ({row["time_s"]} s)', flush=True)
    os.rename(path + '.part', path)
    print(f'shard {i}/{k}: {len(todo)} runs -> {path}; all checks passed', flush=True)


def summarize():
    install()
    rows = []
    for fn in sorted(os.listdir(OUTD)):
        if fn.endswith('.part'):
            raise RuntimeError(f'unfinished shard {fn}')
        if fn.endswith('.jsonl'):
            rows += [json.loads(ln) for ln in open(os.path.join(OUTD, fn))]
    want = {(m, ds, pl, s) for m, ds, pl, s, _ in runs()}
    got = [(r['model'], r['ds'], r['pl'], r['seed']) for r in rows]
    if len(got) != len(set(got)) or set(got) != want:
        raise RuntimeError(f'{len(got)} rows ({len(set(got))} unique), {len(want)} expected')
    R = OE.R

    def rel(r, v):
        if v == 'memoff':
            return 100 * (r['memoff']['val'] / r['normal'] - 1)
        return OE.mean(100 * (r['rep'][str(k)][v]['val'] / r['normal'] - 1) for k in range(R))

    L = ['# Test-time order / memory reliance of the (나) suite models at patch 32 (no training)', '',
         f'See order_eval_taum.py / order_eval_p32.py. R = {R}; r = changed test MSE / normal - 1 (%). body: tokens shuffled for both '
         'paths, hippocampus output put back; memoff: Neocortex runs every token alone; all: as body, not put back.', '',
         '| model | normal MSE (mean of 12) | body r % (min .. max) | runs r > 0 | order reading | memoff r % (min .. max) | runs r > 0 | '
         'memory reading | all r % |', '|---|---|---|---|---|---|---|---|---|']
    out = {'R': R, 'models': {}}
    for m in MODELS:
        g = [r for r in rows if r['model'] == m]
        b = [rel(r, 'body') for r in g]; al = [rel(r, 'all') for r in g]
        res = dict(body=b, all=al, normal=[r['normal'] for r in g])
        cell = [NAMES[m], f"{OE.mean(r['normal'] for r in g):.4f}", f'{OE.mean(b):+.2f} ({min(b):+.2f} .. {max(b):+.2f})', f'{sum(x > 0 for x in b)}/12']
        if MODELS[m][4] == 'pop':
            mo = [rel(r, 'memoff') for r in g]
            cell += [OE.reading(b), f'{OE.mean(mo):+.2f} ({min(mo):+.2f} .. {max(mo):+.2f})', f'{sum(x > 0 for x in mo)}/12', OE.reading(mo)]
            res.update(memoff=mo, order_reading=OE.reading(b), memory_reading=OE.reading(mo))
        else:
            cell += ['— (check: 0)', '—', '—', '—']
        cell.append(f'{OE.mean(al):+.1f}')
        L.append('| ' + ' | '.join(cell) + ' |')
        out['models'][m] = res
    for v in ('body', 'memoff'):
        L += ['', f'### {v} r % per cell (mean of 3 seeds; seeds 42 / 7 / 2026 in brackets)', '',
              '| model | ' + ' | '.join(f'{ds} H{pl}' for ds, pl in OE.CELLS) + ' |', '|---|' + '---|' * len(OE.CELLS)]
        for m in MODELS:
            if MODELS[m][4] != 'pop':
                continue
            cell = [NAMES[m]]
            for ds, pl in OE.CELLS:
                g = sorted([r for r in rows if r['model'] == m and r['ds'] == ds and r['pl'] == pl], key=lambda r: OE.SEEDS.index(r['seed']))
                x = [rel(r, v) for r in g]
                cell.append(f"{OE.mean(x):+.2f} ({' / '.join(f'{y:+.2f}' for y in x)})")
            L.append('| ' + ' | '.join(cell) + ' |')
    json.dump(out, open(os.path.join(OE.FC, SU + '-order.json'), 'w'), indent=1)
    open(os.path.join(OE.FC, SU + '-order.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))
    print('all checks passed')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard', default=None)
    ap.add_argument('--summarize', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--suite', default='smoke-taum-20261130')
    ag = ap.parse_args()
    if ag.summarize:
        summarize()
    elif ag.smoke:
        install()
        for x in runs(ag.suite, smoke=True):
            row = OE.one_run(*x, reps=1)
            print(f'smoke {x[0]} {x[1]} {x[2]} {x[3]}: checks passed, {row["time_s"]} s', flush=True)
        print('smoke: all checks passed')
    elif ag.shard:
        shard_main(ag.shard)
    else:
        raise SystemExit('--shard i/k, --summarize or --smoke')
