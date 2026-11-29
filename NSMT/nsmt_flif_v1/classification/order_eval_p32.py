"""MODI 2026-11-29 (user request 11-29 "튜닝한 pop LIF (나) 에 대해서 Neocortex 도입 배경의 근거(순서, 기억 등)의 근거가 될 수 있는 실험을
진행하자"): test-time order / memory evaluation of stored ETT models (no training), after order_eval_rand.py (11-20).

Models (ETTh2 / ETTm2 x H96 / H720 x seeds 42 / 7 / 2026, 12 runs each; all without the relative position bias, pe=0):
  tuned    pop LIF (나) rd_pop_lif_memd, patch 32 (6 tokens)          forecasting/results/flif-v1-ett-memdtune (rows with patch=32 only)
  untuned  pop LIF (나) rd_pop_lif_memd, patch 8 (24 tokens)          forecasting/results/flif-v1-ett-rd
  aux32    pop LIF (나)+aux rd_pop_lif_memd_acc, patch 32               forecasting/results/flif-v1-ett-p32
  sf32     Spikformer(DE) spkall_lif, patch 32                         forecasting/results/flif-v1-ett-p32
  nml32    pop LIF (나) with the memoryless Neocortex rd_pop_lif_memd_nml, patch 32 (checks only)
Weights = the tested ones (model_state/checkpoint.pth = best validation).

Variants (random order: every row of a batch = one channel of one window gets its own permutation of the N tokens,
torch.argsort(torch.rand(rows, N)) from a CPU generator seeded 1000 + r, repeat r = 0 .. R-1, R = 5; the test loader does not shuffle):
  normal  true order; must reproduce the logged test MSE and MAE (|diff| <= 2e-6), else stop
  body    the same permutation for the hippocampus and the Neocortex input; the hippocampus output is put back before the flat head
          -> how much the body (attention + Neocortex) relies on the token order (the head reads the tokens at their positions)
  all     as body, not put back (reference: the flat head also reads the tokens at the wrong positions)
  neo     (pop LIF models) only the Neocortex reads the tokens in the random order (the model's neo_shuffle hook), outputs put back
  memoff  (pop LIF models, deterministic, computed once) the Neocortex runs every token alone (the model's neo_memoryless path): no
          membrane state crosses tokens -> how much the trained model relies on the Neocortex memory
Checks (fail-closed, any failure stops): normal reproduces the log; pe=0, folder _nope, ssa_pe 0; token count 6 (patch 32) / 24 (patch 8);
sf32 body = normal (|MSE ratio - 1| <= 1e-4 in every repeat: no bias, no Neocortex -> blind to the order inside the body);
pop LIF models body = neo (<= 1e-4: the Neocortex is the only order channel of the body); nml32 body = normal (<= 1e-4: memoryless
Neocortex + no bias -> order-blind body); the normal metric is restored exactly after the variants; every value finite; complete rows.
Reading (pre-registered, docs/MODI_PROJECT_LOG.md 2026-11-29): "relies on the order" = body r mean >= +0.5 % and r > 0 in >= 10 of 12
runs; "relies on the memory" = memoff r mean >= +0.5 % and r > 0 in >= 10 of 12. Reliance is not gain (gain = the retrained controls).
usage (classification folder):
  python order_eval_p32.py --shard 0/4          (one process per GPU; CUDA_VISIBLE_DEVICES picks the GPU)
  python order_eval_p32.py --summarize          -> forecasting/results/flif-v1-ett-p32-order.{json,md}
  python order_eval_p32.py --smoke              (R = 1, ETTh2 H96 seed 42 of every model from smoke-p32-20261129 for the p32-suite
                                                 models; prints checks and times only)
Rows go to forecasting/results/flif-v1-ett-p32-order/shard<i>of<k>.jsonl (an existing file is refused).
"""
import argparse
import json
import math
import os
import sys
import time
from types import SimpleNamespace as NS

import torch

sys.path.insert(0, os.getcwd())
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, '..', 'forecasting'))
from spikingjelly.clock_driven import functional  # noqa: E402

FC = os.path.join(HERE, '..', 'forecasting', 'results')
OUTD = os.path.join(FC, 'flif-v1-ett-p32-order')
SEEDS = (42, 7, 2026)
CELLS = (('ETTh2', 96), ('ETTh2', 720), ('ETTm2', 96), ('ETTm2', 720))
P32 = 'flif-v1-ett-p32'
# model -> (suite, cond, patch expected in the RESULT row (None = no patch key), token count, kind)
MODELS = {'tuned': ('flif-v1-ett-memdtune', 'rd_pop_lif_memd', '32', 6, 'pop'),
          'untuned': ('flif-v1-ett-rd', 'rd_pop_lif_memd', None, 24, 'pop'),
          'aux32': (P32, 'rd_pop_lif_memd_acc', '32', 6, 'pop'),
          'sf32': (P32, 'spkall_lif', '32', 6, 'sf'),
          'nml32': (P32, 'rd_pop_lif_memd_nml', '32', 6, 'nml')}
NAMES = {'tuned': 'tuned pop LIF (나), patch 32', 'untuned': 'pop LIF (나), patch 8', 'aux32': 'pop LIF (나)+aux, patch 32',
         'sf32': 'Spikformer(DE), patch 32', 'nml32': 'pop LIF (나) memoryless Neocortex, patch 32'}
R = 5
TOL_R = 1e-4
SMOKE_SUITE = 'smoke-p32-20261129'


def runs(smoke=False):
    """[(model, ds, pl, seed, RESULT dict)] in a fixed order; exactly one row per key."""
    out = []
    for m, (suite, cond, patch, ntok, kind) in MODELS.items():
        if smoke and suite == P32:
            suite = SMOKE_SUITE
        got = {}
        for ln in open(os.path.join(FC, suite, 'raw.txt')):
            if ln.startswith('SKIP'):
                raise RuntimeError(f'{suite}: SKIP line')
            if not ln.startswith('RESULT'):
                continue
            d = dict(t.split('=', 1) for t in ln.split()[1:] if '=' in t)
            if d['cond'] != cond or d.get('patch') != patch or any(k in d for k in ('emb', 'tl', 'lr', 'wd', 'drop', 'bs', 'wu', 'auxs')):
                continue
            k = (d['ds'], int(d['pl']), int(d['seed']))
            if k in got:
                raise RuntimeError(f'{suite} {m}: duplicate {k}')
            got[k] = d
        keys = [(ds, pl, s) for ds, pl in CELLS for s in SEEDS]
        if smoke:
            keys = [('ETTh2', 96, 42)]
        miss = [k for k in keys if k not in got]
        if miss or (not smoke and len(got) != len(keys)):
            raise RuntimeError(f'{suite} {m}: {len(got)} rows, missing {miss}')
        for k in keys:
            d = got[k]
            if d.get('pe') != '0' or '_nope' not in os.path.basename(d['dir']) or d.get('seq_len') != '96':
                raise RuntimeError(f'{suite} {m} {k}: not a bias-off input-96 run (pe={d.get("pe")}, {os.path.basename(d["dir"])})')
            out.append((m,) + k + (d,))
    return out


def draw(gen, rows, n):
    return torch.argsort(torch.rand(rows, n, generator=gen), dim=1)


class RandPerms:
    """stands in for token_order.TokenShuffle as the model's neo_shuffle: per-row random permutations, also at evaluation."""
    def __init__(self, n, gen):
        self.n, self.gen = n, gen

    def perms(self, B, device, training):
        return draw(self.gen, B, self.n).to(device)


def install(body, mode, gen):
    """mode 'body' / 'all': per-row random token order for both paths ('body' puts the hippocampus output back); returns undo()."""
    from token_order import permute_tokens
    orig_tok, orig_hb = body._tokens_mc, body.hippo_blocks
    state = {}

    def tok(x):
        h, n = orig_tok(x)                                           # [T_h, B', N, P], [N, B', 1, P] (None for Spikformer(DE))
        perm = draw(gen, h.shape[1], h.shape[2]).to(h.device)        # [B', N]; new position t holds original token perm[b, t]
        state['inv'] = torch.argsort(perm, dim=1)
        return permute_tokens(h, 2, perm), (permute_tokens(n, 0, perm) if n is not None else None)

    def hb(xh, xn):
        out = orig_hb(xh, xn)                                        # [T_h, B', N, D] in the shuffled order
        return permute_tokens(out, 2, state.pop('inv'))              # back to the original token positions

    body._tokens_mc = tok
    if mode == 'body':
        body.hippo_blocks = hb

    def undo():
        for k in ('_tokens_mc', 'hippo_blocks'):
            body.__dict__.pop(k, None)
    return undo


def build(d):
    from load_model import LOAD_MODEL
    from forecast_wrap import Forecaster
    cfg = torch.load(os.path.join(d, 'model_state', 'config.pt'), map_location='cpu')
    a = NS(**dict(cfg, device='cuda'))
    torch.manual_seed(0)
    body = LOAD_MODEL[a.model](a, True)
    m = Forecaster(body, a.embed_dim, a.pred_len, bias=a.bias)
    m.load_state_dict(torch.load(os.path.join(d, 'model_state', 'checkpoint.pth'), map_location='cpu'))   # strict
    m = m.cuda().eval()
    m.train_mode = 'testing'
    return m, body, a


_LOADERS = {}


def loader(a):
    key = (a.data, a.pred_len)
    if key not in _LOADERS:
        from train_forecast import data_args
        from data_provider.data_factory import data_provider
        _LOADERS[key] = data_provider(data_args(a, a), 'test')[1]
    return _LOADERS[key]


@torch.no_grad()
def evaluate(m, a):
    dl = loader(a)
    functional.reset_net(m)
    se = ae = 0.
    cnt = 0
    for x, y, _, _ in dl:
        x = x.float().cuda(); y = y.float().cuda()[:, -a.pred_len:, :]
        o = m(x)
        functional.reset_net(m)
        dd = (o - y).double()
        se += float((dd ** 2).sum()); ae += float(dd.abs().sum()); cnt += dd.numel()
    return se / cnt, ae / cnt


def one_run(model, ds, pl, seed, d, reps=None):
    reps = R if reps is None else reps
    t0 = time.time()
    suite, cond, patch, ntok, kind = MODELS[model]
    m, body, a = build(d['dir'])
    key = f'{model} {ds} {pl} {seed}'
    if int(a.ssa_pe) != 0 or int(a.patch_size) != (int(patch) if patch else 8):
        raise RuntimeError(f'{key}: ssa_pe {a.ssa_pe}, patch_size {a.patch_size}')
    n_tok = int(body.num_patches)
    if n_tok != ntok:
        raise RuntimeError(f'{key}: {n_tok} tokens, expected {ntok}')
    if (kind == 'nml') != bool(getattr(body, 'neo_memoryless', False)) or getattr(body, 'neo_shuffle', None) is not None:
        raise RuntimeError(f'{key}: neo_memoryless {getattr(body, "neo_memoryless", None)}, neo_shuffle {getattr(body, "neo_shuffle", None)}')
    v0, mae0 = evaluate(m, a)
    if not (abs(v0 - float(d['mse'])) <= 2e-6 and abs(mae0 - float(d['mae'])) <= 2e-6):
        raise RuntimeError(f'{key}: normal mse {v0:.6f} / mae {mae0:.6f} != logged {d["mse"]} / {d["mae"]}')
    row = dict(model=model, cond=cond, ds=ds, pl=pl, seed=seed, n_tokens=n_tok, normal=v0, normal_mae=mae0, sha=d.get('sha'), rep={})
    if kind == 'pop':
        body.neo_memoryless = True
        mo, mao = evaluate(m, a)
        body.neo_memoryless = False
        row['memoff'] = dict(val=mo, mae=mao)
    variants = ('body', 'all') + (('neo',) if kind == 'pop' else ())
    for r in range(reps):
        rep = {}
        for v in variants:
            gen = torch.Generator().manual_seed(1000 + r)
            if v == 'neo':
                body.neo_shuffle = RandPerms(n_tok, gen)
                val, mae = evaluate(m, a)
                body.neo_shuffle = None
            else:
                undo = install(body, v, gen)
                val, mae = evaluate(m, a)
                undo()
            rep[v] = dict(val=val, mae=mae)
        if kind in ('sf', 'nml') and not abs(rep['body']['val'] / v0 - 1) <= TOL_R:
            raise RuntimeError(f'{key} r{r}: order-blind body changed MSE by {rep["body"]["val"] / v0 - 1:.2e}')
        if kind == 'pop' and not abs(rep['body']['val'] / rep['neo']['val'] - 1) <= TOL_R:
            raise RuntimeError(f'{key} r{r}: body {rep["body"]["val"]:.6f} != neo {rep["neo"]["val"]:.6f}')
        for v in rep:
            for k, x in rep[v].items():
                if not math.isfinite(x):
                    raise RuntimeError(f'{key} r{r} {v}: non-finite {k}')
        row['rep'][r] = rep
    if 'memoff' in row and not all(math.isfinite(x) for x in row['memoff'].values()):
        raise RuntimeError(f'{key}: non-finite memoff')
    vb, mb = evaluate(m, a)
    if vb != v0 or mb != mae0:
        raise RuntimeError(f'{key}: normal metric not restored ({vb} vs {v0})')
    row['time_s'] = round(time.time() - t0, 1)
    del m, body
    torch.cuda.empty_cache()
    return row


def shard_main(shard):
    i, k = (int(x) for x in shard.split('/'))
    if not 0 <= i < k:
        raise ValueError('--shard i/k with 0 <= i < k')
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


def mean(xs):
    xs = list(xs)
    if not xs or any(not math.isfinite(x) for x in xs):
        raise RuntimeError('mean of nothing / non-finite')
    return sum(xs) / len(xs)


def reading(rs):
    return 'relies' if mean(rs) >= 0.5 and sum(x > 0 for x in rs) >= 10 else 'barely relies'


def summarize(outd=OUTD, dest=FC):
    rows = []
    for fn in sorted(os.listdir(outd)):
        if fn.endswith('.part'):
            raise RuntimeError(f'unfinished shard {fn}')
        if fn.endswith('.jsonl'):
            rows += [json.loads(ln) for ln in open(os.path.join(outd, fn))]
    want = {(m, ds, pl, s) for m, ds, pl, s, _ in runs()}
    got = [(r['model'], r['ds'], r['pl'], r['seed']) for r in rows]
    if len(got) != len(set(got)) or set(got) != want:
        raise RuntimeError(f'{len(got)} rows ({len(set(got))} unique), {len(want)} expected')
    for r in rows:
        if sorted(int(x) for x in r['rep']) != list(range(R)):
            raise RuntimeError(f'{r["model"]} {r["seed"]}: repeats {sorted(r["rep"])}')
    shas = sorted({r['sha'] for r in rows})

    def rel(r, v):
        if v == 'memoff':
            return 100 * (r['memoff']['val'] / r['normal'] - 1)
        return mean(100 * (r['rep'][str(k)][v]['val'] / r['normal'] - 1) for k in range(R))

    L = ['# Test-time order / memory evaluation at patch 32 (stored ETT models, no training)', '',
         f'See the docstring of order_eval_p32.py. R = {R} repeats (generator seed 1000 + r); a random token order per row. Run shas: '
         f'{", ".join(shas)}. r = changed test MSE / normal test MSE - 1 (%), mean of the R repeats per run (memoff: deterministic).', '',
         '- body: tokens shuffled for both paths, the hippocampus output put back before the head (does the body rely on the order?)',
         '- neo: only the Neocortex reads the tokens in the random order (pop LIF models)',
         '- memoff: the Neocortex runs every token alone, no state crosses tokens (pop LIF models)',
         '- all: as body, not put back (the flat head also reads the tokens at the wrong positions)', '',
         'Pre-registered reading: "relies" = mean r >= +0.5 % and r > 0 in >= 10 of 12 runs, else "barely relies". Reliance is not gain.', '',
         '| model | tokens | normal MSE (mean of 12) | body r % (min .. max) | runs r > 0 | order reading | neo r % | memoff r % (min .. max) | '
         'runs r > 0 | memory reading | all r % |', '|---|---|---|---|---|---|---|---|---|---|---|']
    out = {'shas': shas, 'R': R, 'models': {}}
    for mname in MODELS:
        g = [r for r in rows if r['model'] == mname]
        if len(g) != 12:
            raise RuntimeError(f'{mname}: {len(g)} runs')
        b = [rel(r, 'body') for r in g]; al = [rel(r, 'all') for r in g]
        cell = [NAMES[mname], str(g[0]['n_tokens']), f"{mean(r['normal'] for r in g):.4f}", f'{mean(b):+.2f} ({min(b):+.2f} .. {max(b):+.2f})',
                f'{sum(x > 0 for x in b)}/12', reading(b) if MODELS[mname][4] == 'pop' else '— (check: 0)']
        res = dict(body=b, all=al, normal=[r['normal'] for r in g], order_reading=cell[-1])
        if MODELS[mname][4] == 'pop':
            nn_ = [rel(r, 'neo') for r in g]; mo = [rel(r, 'memoff') for r in g]
            cell += [f'{mean(nn_):+.2f}', f'{mean(mo):+.2f} ({min(mo):+.2f} .. {max(mo):+.2f})', f'{sum(x > 0 for x in mo)}/12', reading(mo)]
            res.update(neo=nn_, memoff=mo, memory_reading=reading(mo))
        else:
            cell += ['—', '—', '—', '—']
        cell.append(f'{mean(al):+.1f}')
        L.append('| ' + ' | '.join(cell) + ' |')
        out['models'][mname] = res
    for v, title in (('body', 'body r %'), ('memoff', 'memoff r %')):
        L += ['', f'### {title} per cell (mean of 3 seeds; seeds 42 / 7 / 2026 in brackets)', '',
              '| model | ' + ' | '.join(f'{ds} H{pl}' for ds, pl in CELLS) + ' |', '|---|' + '---|' * len(CELLS)]
        for mname in MODELS:
            if v == 'memoff' and MODELS[mname][4] != 'pop':
                continue
            cell = [NAMES[mname]]
            for ds, pl in CELLS:
                g = sorted([r for r in rows if r['model'] == mname and r['ds'] == ds and r['pl'] == pl], key=lambda r: SEEDS.index(r['seed']))
                x = [rel(r, v) for r in g]
                cell.append(f"{mean(x):+.2f} ({' / '.join(f'{y:+.2f}' for y in x)})")
            L.append('| ' + ' | '.join(cell) + ' |')
    L += ['', f"run time per model: {min(r['time_s'] for r in rows):.0f}-{max(r['time_s'] for r in rows):.0f} s"]
    json.dump(out, open(os.path.join(dest, 'flif-v1-ett-p32-order.json'), 'w'), indent=1)
    open(os.path.join(dest, 'flif-v1-ett-p32-order.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))
    print('all checks passed')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard', default=None)
    ap.add_argument('--summarize', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    ag = ap.parse_args()
    if ag.summarize:
        summarize()
    elif ag.smoke:
        for x in runs(smoke=True):
            row = one_run(*x, reps=1)
            print(f'smoke {x[0]} {x[1]} {x[2]} {x[3]}: checks passed, {row["time_s"]} s', flush=True)
        print('smoke: all checks passed')
    elif ag.shard:
        shard_main(ag.shard)
    else:
        raise SystemExit('--shard i/k, --summarize or --smoke')
