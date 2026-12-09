"""MODI 2026-12-09 (user request 12-09 "3. 우선, 현재 예측 과제에서 최종 모델로 선택한 것에 대해 ETTh1/m1의 순서/기억대조를 돌려보자";
pre-registered in docs/MODI_PROJECT_LOG.md 2026-12-09): no-training order / memory reliance of the FINAL forecasting recipe
(pop LIF (나) rd_pop_lif_memd, input 96, patch 8 / stride 4 = 24 tokens, end-to-end, head weight decay 10 + head dropout 0.1), with the
evaluation of order_eval_p32.py (11-29; one_run / evaluate unchanged): body / all / neo (random token order per row, R = 5, generator
seed 1000 + r) and memoff (the Neocortex runs every token alone). Only runs() and build() are replaced: the rows are the recipe rows
(hwd 10, drop 0.1) and build() rebuilds the logged head (flat, head_dropout from config.pt; dropout is identity at evaluation).
Models (ETTh1 / ETTm1 x H96 / H720 x seeds 42 / 7 / 2026, 12 runs each):
  F  pop LIF (나), the final recipe               stored: H96 flif-v1-ett-hdrop0.1h96, H720 flif-v1-ett-hdrop0.1
  D  Spikformer(DE) spkall_lif, same recipe       H96 new (flif-v1-ett-ordctl), H720 stored flif-v1-ett-hd01-wo96   (checks only)
  M  memoryless Neocortex rd_pop_lif_memd_nml     new (flif-v1-ett-ordctl)                                           (checks only)
The order-shuffled control (rd_pop_lif_memd_nshuf) is not evaluated here (it is trained with a shuffling hook; not run).
Checks (fail closed, from one_run): normal reproduces the logged test MSE / MAE (2e-6); pe 0, patch 8, 24 tokens; F body = neo (1e-4:
the Neocortex is the only order channel of the body); D and M body = normal (1e-4); metric restored after the variants; plus here:
every row is a recipe row (hwd 10, drop 0.1, wdx 1, vpe 4, pe 0, seq_len 96, no patch / stride / emb / tl / lr / head key), the rebuilt
head is flat with the logged head_dropout 0.1.
Reading (as 11-29 / 12-01): "relies" = mean r >= +0.5 % and r > 0 in >= 10 of 12 runs, else "barely relies". Reliance is not gain.
usage (classification folder): python order_eval_ordctl.py --shard i/4 | --summarize | --smoke [--suite <smoke suite>]
Rows: forecasting/results/flif-v1-ett-ordctl-order/shard<i>of<k>.jsonl; summary forecasting/results/flif-v1-ett-ordctl-order.{json,md}.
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

SU = 'flif-v1-ett-ordctl'
OUTD = os.path.join(OE.FC, SU + '-order')
CELLS = (('ETTh1', 96), ('ETTh1', 720), ('ETTm1', 96), ('ETTm1', 720))
# model -> (suite per horizon, cond, patch key (None = runner default 8), tokens, kind)
SUITES = {'F': {96: 'flif-v1-ett-hdrop0.1h96', 720: 'flif-v1-ett-hdrop0.1'},
          'D': {96: SU, 720: 'flif-v1-ett-hd01-wo96'},
          'M': {96: SU, 720: SU}}
MODELS = {'F': ('recipe', 'rd_pop_lif_memd', None, 24, 'pop'),
          'D': ('recipe', 'spkall_lif', None, 24, 'sf'),
          'M': ('recipe', 'rd_pop_lif_memd_nml', None, 24, 'nml')}
NAMES = {'F': 'pop LIF (나), final recipe', 'D': 'Spikformer(DE), same recipe', 'M': 'memoryless Neocortex (retrained), same recipe'}
RECIPE = {'hwd': '10', 'drop': '0.1', 'wdx': '1', 'vpe': '4', 'pe': '0', 'seq_len': '96'}
FORBID = ('patch', 'stride', 'emb', 'tl', 'lr', 'head', 'auxs', 'pt', 'hrank', 'wd', 'bs', 'wu')


def build(d):
    """order_eval_p32.build with the logged head (flat) and head_dropout (identity at evaluation)."""
    from load_model import LOAD_MODEL
    from forecast_wrap import Forecaster
    cfg = torch.load(os.path.join(d, 'model_state', 'config.pt'), map_location='cpu')
    a = NS(**dict(cfg, device='cuda'))
    if getattr(a, 'fc_head', 'flat') != 'flat' or abs(float(getattr(a, 'head_dropout', 0.)) - 0.1) > 1e-12 or float(getattr(a, 'head_wd', 0.)) != 10.:
        raise RuntimeError(f'{d}: not the recipe (fc_head {getattr(a, "fc_head", None)}, head_dropout {getattr(a, "head_dropout", None)}, '
                           f'head_wd {getattr(a, "head_wd", None)})')
    torch.manual_seed(0)
    body = LOAD_MODEL[a.model](a, True)
    m = Forecaster(body, a.embed_dim, a.pred_len, bias=a.bias, head_kind='flat', head_dim=getattr(a, 'fc_head_dim', 8),
                   seq_len=a.seq_len, head_dropout=float(a.head_dropout))
    m.load_state_dict(torch.load(os.path.join(d, 'model_state', 'checkpoint.pth'), map_location='cpu'))   # strict
    m = m.cuda().eval()
    m.train_mode = 'testing'
    if m.head_drop is None:
        raise RuntimeError(f'{d}: head dropout module missing')
    return m, body, a


def recipe_row(d, where):
    bad = {k: d.get(k) for k, v in RECIPE.items() if d.get(k) != v}
    extra = [k for k in FORBID if k in d]
    if bad or extra:
        raise RuntimeError(f'{where}: not a recipe row ({bad}, extra keys {extra})')


def runs(smoke_suite=None):
    """[(model, ds, pl, seed, RESULT dict)], one row per key; smoke: ETTh1 H96 seed 42 of every model from smoke_suite
    (F from its stored suite)."""
    out = []
    for m, (_, cond, _, _, _) in MODELS.items():
        hs = (96,) if smoke_suite else (96, 720)
        for pl in hs:
            suite = SUITES[m][pl]
            if smoke_suite and suite == SU:
                suite = smoke_suite
            got = {}
            for ln in open(os.path.join(OE.FC, suite, 'raw.txt')):
                if ln.startswith('SKIP'):
                    raise RuntimeError(f'{suite}: SKIP line')
                if not ln.startswith('RESULT'):
                    continue
                d = dict(t.split('=', 1) for t in ln.split()[1:] if '=' in t)
                if d['cond'] != cond or int(d['pl']) != pl or d['ds'] not in ('ETTh1', 'ETTm1'):
                    continue
                recipe_row(d, f'{suite} {cond} {d["ds"]} {pl} {d["seed"]}')
                k = (d['ds'], pl, int(d['seed']))
                if k in got:
                    raise RuntimeError(f'{suite} {m}: duplicate {k}')
                got[k] = d
            keys = [('ETTh1', 96, 42)] if smoke_suite else [(ds, pl, s) for ds in ('ETTh1', 'ETTm1') for s in OE.SEEDS]
            miss = [k for k in keys if k not in got]
            if miss or (not smoke_suite and len(got) != len(keys)):
                raise RuntimeError(f'{suite} {m} H{pl}: {len(got)} rows, missing {miss}')
            for k in keys:
                if '_nope' not in os.path.basename(got[k]['dir']):
                    raise RuntimeError(f'{suite} {m} {k}: run folder without _nope')
                out.append((m,) + k + (got[k],))
    order = {(m, ds, pl, s): i for i, (m, ds, pl, s) in enumerate((m, ds, pl, s) for m in MODELS for ds, pl in CELLS for s in OE.SEEDS)}
    return sorted(out, key=lambda x: order[x[:4]])


def install():
    OE.MODELS = MODELS
    OE.NAMES = NAMES
    OE.build = build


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


def rel(r, v):
    if v == 'memoff':
        return 100 * (r['memoff']['val'] / r['normal'] - 1)
    return OE.mean(100 * (r['rep'][str(k)][v]['val'] / r['normal'] - 1) for k in range(OE.R))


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
    L = ['# Test-time order / memory reliance of the final forecasting recipe, ETTh1 / ETTm1 (no training)', '',
         f'See order_eval_ordctl.py / order_eval_p32.py. R = {OE.R}; r = changed test MSE / normal - 1 (%). body: tokens shuffled for both '
         'paths, hippocampus output put back before the flat head; memoff: the Neocortex runs every token alone; all: as body, not put back.', '',
         '| model | normal MSE (mean of 12) | body r % (min .. max) | runs r > 0 | order reading | memoff r % (min .. max) | runs r > 0 | '
         'memory reading | all r % |', '|---|---|---|---|---|---|---|---|---|']
    out = {'R': OE.R, 'models': {}}
    for m in MODELS:
        g = [r for r in rows if r['model'] == m]
        b = [rel(r, 'body') for r in g]; al = [rel(r, 'all') for r in g]
        res = dict(body=b, all=al, normal=[r['normal'] for r in g], keys=[(r['ds'], r['pl'], r['seed']) for r in g])
        cell = [NAMES[m], f"{OE.mean(r['normal'] for r in g):.4f}", f'{OE.mean(b):+.2f} ({min(b):+.2f} .. {max(b):+.2f})',
                f'{sum(x > 0 for x in b)}/12']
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
              '| model | ETTh1 H96 | ETTh1 H720 | ETTm1 H96 | ETTm1 H720 |', '|---|---|---|---|---|']
        for m in MODELS:
            if v == 'memoff' and MODELS[m][4] != 'pop':
                continue
            cell = [NAMES[m]]
            for ds, pl in CELLS:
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
    ap.add_argument('--suite', default='smoke-ordctl-20261209')
    ag = ap.parse_args()
    if ag.summarize:
        summarize()
    elif ag.smoke:
        install()
        for x in runs(ag.suite):
            row = OE.one_run(*x, reps=1)
            print(f'smoke {x[0]} {x[1]} {x[2]} {x[3]}: checks passed, {row["time_s"]} s', flush=True)
        print('smoke: all checks passed')
    elif ag.shard:
        shard_main(ag.shard)
    else:
        raise SystemExit('--shard i/k, --summarize or --smoke')
