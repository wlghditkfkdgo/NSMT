"""MODI 2026-12-01 (pre-registered in docs/MODI_PROJECT_LOG.md 2026-12-01): no-training order / memory reliance of the new models of
suite flif-v1-ett-m1, with the evaluation of order_eval_p32.py (11-29; its one_run / evaluate unchanged): body / all / neo (random token
order per row, R = 5, generator seed 1000 + r) and memoff (the Neocortex runs every token alone). Only build() is replaced so that the
head of the stored config is rebuilt (--fc_head mean for part B); everything else is order_eval_p32.py.
Models (12 runs each, patch 32 / stride 16, 6 tokens):
  baseA  pop LIF (나) rd_pop_lif_memd, flat head, ETTh1 / ETTm1      sfA  Spikformer(DE) spkall_lif, flat head, ETTh1 / ETTm1 (checks)
  baseB  the same with the token-mean head, ETTm1 / ETTm2              sfB  Spikformer(DE) with the token-mean head, ETTm1 / ETTm2 (checks)
Checks (fail closed, from one_run): normal reproduces the logged test MSE / MAE (2e-6); pop LIF body = neo (1e-4: the Neocortex is the
only order channel of the body); Spikformer(DE) body = normal (1e-4); metric restored after the variants; plus here: the rebuilt head is
the logged one (flat for A, mean for B), and for the mean head 'all' = 'body' (1e-4: the head cannot see the order).
Reading (as 11-29): "relies" = mean r >= +0.5 % and r > 0 in >= 10 of 12 runs, else "barely relies". Reliance is not gain.
usage (classification folder): python order_eval_m1.py --shard i/4 | --summarize | --smoke [--suite smoke-m1-20261201]
Rows: forecasting/results/flif-v1-ett-m1-order/shard<i>of<k>.jsonl; summary forecasting/results/flif-v1-ett-m1-order.{json,md}.
"""
import argparse
import json
import os
import sys
from types import SimpleNamespace as NS

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import order_eval_p32 as OE  # noqa: E402

SU = 'flif-v1-ett-m1'
OUTD = os.path.join(OE.FC, SU + '-order')
MODELS = {'baseA': (SU, 'rd_pop_lif_memd', '32', 6, 'pop'), 'sfA': (SU, 'spkall_lif', '32', 6, 'sf'),
          'baseB': (SU, 'rd_pop_lif_memd', '32', 6, 'pop'), 'sfB': (SU, 'spkall_lif', '32', 6, 'sf')}
HEAD = {'baseA': None, 'sfA': None, 'baseB': 'mean', 'sfB': 'mean'}
CELLS = {'baseA': (('ETTh1', 96), ('ETTh1', 720), ('ETTm1', 96), ('ETTm1', 720)), 'sfA': (('ETTh1', 96), ('ETTh1', 720), ('ETTm1', 96), ('ETTm1', 720)),
         'baseB': (('ETTm1', 96), ('ETTm1', 720), ('ETTm2', 96), ('ETTm2', 720)), 'sfB': (('ETTm1', 96), ('ETTm1', 720), ('ETTm2', 96), ('ETTm2', 720))}
NAMES = {'baseA': 'pop LIF (나), flat head', 'sfA': 'Spikformer(DE), flat head', 'baseB': 'pop LIF (나), mean head',
         'sfB': 'Spikformer(DE), mean head'}
SMOKE = {'baseA': ('ETTh1', 96), 'sfA': ('ETTh1', 96), 'baseB': ('ETTm1', 96), 'sfB': ('ETTm1', 96)}


def build(d):
    """order_eval_p32.build with the logged head (fc_head) instead of the default flat one."""
    from load_model import LOAD_MODEL
    from forecast_wrap import Forecaster
    cfg = torch.load(os.path.join(d, 'model_state', 'config.pt'), map_location='cpu')
    a = NS(**dict(cfg, device='cuda'))
    torch.manual_seed(0)
    body = LOAD_MODEL[a.model](a, True)
    m = Forecaster(body, a.embed_dim, a.pred_len, bias=a.bias, head_kind=getattr(a, 'fc_head', 'flat'),
                   head_dim=getattr(a, 'fc_head_dim', 8), seq_len=a.seq_len)
    m.load_state_dict(torch.load(os.path.join(d, 'model_state', 'checkpoint.pth'), map_location='cpu'))   # strict
    m = m.cuda().eval()
    m.train_mode = 'testing'
    _HEADS[d] = m.head_kind
    return m, body, a


_HEADS = {}


def runs(suite=SU, smoke=False):
    got = {}
    for ln in open(os.path.join(OE.FC, suite, 'raw.txt')):
        if ln.startswith('SKIP'):
            raise RuntimeError(f'{suite}: SKIP line')
        if not ln.startswith('RESULT'):
            continue
        d = dict(t.split('=', 1) for t in ln.split()[1:] if '=' in t)
        m = next((k for k, v in MODELS.items() if v[1] == d['cond'] and HEAD[k] == d.get('head')), None)
        if m is None:
            continue
        if d.get('patch') != '32' or d.get('pe') != '0' or d.get('seq_len') != '96' or 'stride' in d or 'pt' in d:
            raise RuntimeError(f'{suite} {d["cond"]}: unexpected row (patch {d.get("patch")}, pe {d.get("pe")}, stride {d.get("stride")})')
        k = (m, d['ds'], int(d['pl']), int(d['seed']))
        if k in got:
            raise RuntimeError(f'{suite}: duplicate {k}')
        got[k] = d
    keys = [(m,) + SMOKE[m] + (42,) for m in MODELS] if smoke else [(m, ds, pl, s) for m in MODELS for ds, pl in CELLS[m] for s in OE.SEEDS]
    if any(k not in got for k in keys) or (not smoke and len(got) != len(keys)):
        raise RuntimeError(f'{suite}: {len(got)} rows, missing {[k for k in keys if k not in got]}')
    return [k + (got[k],) for k in keys]


def install():
    OE.MODELS = MODELS
    OE.NAMES = NAMES
    OE.build = build


def one_run(model, ds, pl, seed, d, reps=None):
    row = OE.one_run(model, ds, pl, seed, d, reps=reps)
    want = HEAD[model] or 'flat'
    if _HEADS.get(d['dir']) != want:
        raise RuntimeError(f'{model} {ds} {pl} {seed}: rebuilt head {_HEADS.get(d["dir"])}, expected {want}')
    if want == 'mean':
        for r, rep in row['rep'].items():
            if not abs(rep['all']['val'] / rep['body']['val'] - 1) <= OE.TOL_R:
                raise RuntimeError(f'{model} {ds} {pl} {seed} r{r}: mean head but all {rep["all"]["val"]:.6f} != body {rep["body"]["val"]:.6f}')
    row['head'] = want
    return row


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
            row = one_run(model, ds, pl, seed, d)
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

    L = ['# Test-time order / memory reliance, suite flif-v1-ett-m1 (no training)', '',
         f'See order_eval_m1.py / order_eval_p32.py. R = {R}; r = changed test MSE / normal - 1 (%). body: tokens shuffled for both paths, '
         'hippocampus output put back before the head; memoff: the Neocortex runs every token alone; all: as body, not put back '
         '(= body for the mean head).', '',
         '| model | cells | normal MSE (mean of 12) | body r % (min .. max) | runs r > 0 | order reading | memoff r % (min .. max) | '
         'runs r > 0 | memory reading | all r % |', '|---|---|---|---|---|---|---|---|---|---|']
    out = {'R': R, 'models': {}}
    for m in MODELS:
        g = [r for r in rows if r['model'] == m]
        b = [rel(r, 'body') for r in g]; al = [rel(r, 'all') for r in g]
        res = dict(body=b, all=al, normal=[r['normal'] for r in g], keys=[(r['ds'], r['pl'], r['seed']) for r in g])
        cell = [NAMES[m], ' / '.join(sorted({ds for ds, _ in CELLS[m]})), f"{OE.mean(r['normal'] for r in g):.4f}",
                f'{OE.mean(b):+.2f} ({min(b):+.2f} .. {max(b):+.2f})', f'{sum(x > 0 for x in b)}/12']
        if MODELS[m][4] == 'pop':
            mo = [rel(r, 'memoff') for r in g]
            cell += [OE.reading(b), f'{OE.mean(mo):+.2f} ({min(mo):+.2f} .. {max(mo):+.2f})', f'{sum(x > 0 for x in mo)}/12', OE.reading(mo)]
            res.update(memoff=mo, order_reading=OE.reading(b), memory_reading=OE.reading(mo))
        else:
            cell += ['— (check: 0)', '—', '—', '—']
        cell.append(f'{OE.mean(al):+.1f}')
        L.append('| ' + ' | '.join(cell) + ' |')
        out['models'][m] = res
    for v in ('body', 'memoff', 'all'):
        L += ['', f'### {v} r % per cell (mean of 3 seeds; seeds 42 / 7 / 2026 in brackets)', '',
              '| model | cell 1 | cell 2 | cell 3 | cell 4 |', '|---|---|---|---|---|']
        for m in MODELS:
            if v == 'memoff' and MODELS[m][4] != 'pop':
                continue
            cell = [NAMES[m]]
            for ds, pl in CELLS[m]:
                g = sorted([r for r in rows if r['model'] == m and r['ds'] == ds and r['pl'] == pl], key=lambda r: OE.SEEDS.index(r['seed']))
                x = [rel(r, v) for r in g]
                cell.append(f"{ds} H{pl}: {OE.mean(x):+.2f} ({' / '.join(f'{y:+.2f}' for y in x)})")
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
    ap.add_argument('--suite', default='smoke-m1-20261201')
    ag = ap.parse_args()
    if ag.summarize:
        summarize()
    elif ag.smoke:
        install()
        for x in runs(ag.suite, smoke=True):
            row = one_run(*x, reps=1)
            print(f'smoke {x[0]} {x[1]} {x[2]} {x[3]}: checks passed, {row["time_s"]} s', flush=True)
        print('smoke: all checks passed')
    elif ag.shard:
        shard_main(ag.shard)
    else:
        raise SystemExit('--shard i/k, --summarize or --smoke')
