"""MODI 2026-11-30 (user request 11-30 "순서 섞기 실험을 test 시에 original token 부터 섞으면 어떻게 되는지와 SpikF, SF-de 모델에도 적용하여
비교해줘"): test-time shuffle of the ORIGINAL input time steps (the 96 points of the look-back window, before any patching), applied
in the same way to every model; stored ETT checkpoints, no training.

Models (ETTh2 / ETTm2 x H96 / H720 x seeds 42 / 7 / 2026, 12 runs each; tested weights = best validation):
  ours (this repository, forecast_wrap.Forecaster; window mean / std normalisation, invariant to the shuffle)
    tuned    pop LIF (나) rd_pop_lif_memd, patch 32 / stride 16 (6 tokens)      forecasting/results/flif-v1-ett-memdtune (patch=32 rows)
    untuned  pop LIF (나) rd_pop_lif_memd, patch 8 / stride 4 (24 tokens)       forecasting/results/flif-v1-ett-rd
    nml32    pop LIF (나), memoryless Neocortex rd_pop_lif_memd_nml, patch 32    forecasting/results/flif-v1-ett-p32
    sf32     Spikformer(DE) (SF-de) spkall_lif, patch 32                         forecasting/results/flif-v1-ett-p32
    sf8      Spikformer(DE) (SF-de) spkall_lif, patch 8                          forecasting/results/flif-v1-ett-r1
  SpikF (exp/f-lif-pop-v3 NSMT/spikf_ref/forecasting at sha ff425911c = the code that trained them, extracted with git archive;
         window mean subtraction, invariant to the shuffle; 48 patches of length 2)
    spikf    SpikF rerun (GELU head)       checkpoints of suite spikf-act-ett (worktree wt-flif-pop-v3, read only)
    spikflif SpikF-LIF rerun (LIF head)
Variants (x [B, 96, C]; one permutation of the 96 time steps per window, the same for its C channels; targets untouched):
  normal  true order; must reproduce the logged test MSE and MAE (|diff| <= 2e-6), else stop
  rand    a random permutation per window: perms = argsort(rand(n_windows, 96)) from a CPU generator seeded 1000 + r for the whole test
          set at once, window i always gets row i (so every model sees the same shuffled windows); repeats r = 0 .. R-1, R = 5
  fixed   the fixed permutation of the SpikF code (exp/exp_ETT.py shuffle_indexs, commented out there) for every window
r = shuffled test MSE / normal test MSE - 1 (%). Checks (fail closed): normal reproduces the log; normal restored after the variants;
token count; every value finite; complete rows; all models see the same test windows (per cell: window count and the float64 sum of
all inputs agree to 1e-9 relative).
Reading (pre-registered, docs/MODI_PROJECT_LOG.md 2026-11-30): "relies on the input order" = mean r >= +0.5 % and r > 0 in >= 10 of 12
runs (rand); model A "uses the input order more than" B = mean r_A - mean r_B >= 1 %p and r_A > r_B in >= 8 of the 12 (cell, seed)
pairs, "less" mirrored, else "no clear difference".
usage (classification folder):
  python order_eval_raw.py --shard 0/4                          ours, one process per GPU (CUDA_VISIBLE_DEVICES)
  python order_eval_raw.py --spikf_code <dir> --shard 0/2       SpikF (dir = git archive ff425911c NSMT/spikf_ref/forecasting)
  python order_eval_raw.py --summarize                          -> forecasting/results/flif-v1-ett-rawshuf.{json,md}
  python order_eval_raw.py [--spikf_code <dir>] --smoke         R = 1, ETTh2 H96 seed 42 of every model; checks and times only
Rows go to forecasting/results/flif-v1-ett-rawshuf/{ours,spikf}_shard<i>of<k>.jsonl (an existing file is refused).
"""
import argparse
import json
import math
import os
import sys
import time
from types import SimpleNamespace as NS

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
FC = os.path.join(HERE, '..', 'forecasting', 'results')
OUTD = os.path.join(FC, 'flif-v1-ett-rawshuf')
SEEDS = (42, 7, 2026)
CELLS = (('ETTh2', 96), ('ETTh2', 720), ('ETTm2', 96), ('ETTm2', 720))
L_IN = 96
R = 5
TOL = 2e-6
SPIKF_LOG = '/home/yschoi/CLS_spiking_transformer/wt-flif-pop-v3/NSMT/spikf_ref/forecasting'
SPIKF_SUITE = 'spikf-act-ett'
SPIKF_SHA = 'ff425911c'
DATA = os.path.join(HERE, '..', '..', 'forecasting', 'dataset', 'ETT-small')
# SpikF code exp/exp_ETT.py, Exp_ETT.__init__ (released, commented out in train / valid / test)
FIXED = [18, 49, 62, 77, 51, 50, 35, 13, 32, 87, 54, 61, 15, 45, 25, 21, 6, 58, 93, 89, 1, 92, 83, 26, 47, 0, 78, 4, 38, 24, 16, 17, 8,
         20, 27, 67, 53, 82, 34, 10, 74, 44, 52, 43, 41, 30, 88, 84, 59, 3, 39, 57, 7, 68, 23, 79, 81, 66, 76, 31, 63, 86, 28, 71, 56, 9,
         90, 48, 14, 60, 94, 64, 12, 91, 5, 37, 29, 95, 2, 65, 80, 73, 55, 22, 11, 72, 75, 69, 85, 42, 46, 40, 70, 33, 36, 19]
# model -> (suite, cond, patch key in the RESULT row (None = absent), token count)
OURS = {'tuned': ('flif-v1-ett-memdtune', 'rd_pop_lif_memd', '32', 6),
        'untuned': ('flif-v1-ett-rd', 'rd_pop_lif_memd', None, 24),
        'nml32': ('flif-v1-ett-p32', 'rd_pop_lif_memd_nml', '32', 6),
        'sf32': ('flif-v1-ett-p32', 'spkall_lif', '32', 6),
        'sf8': ('flif-v1-ett-r1', 'spkall_lif', None, 24)}
SPIKF = {'spikf': 'gelu', 'spikflif': 'lif'}
NAMES = {'tuned': 'pop LIF (나), patch 32 (current)', 'untuned': 'pop LIF (나), patch 8', 'nml32': 'pop LIF (나) memoryless Neocortex, patch 32',
         'sf32': 'Spikformer(DE), patch 32', 'sf8': 'Spikformer(DE), patch 8', 'spikf': 'SpikF rerun (GELU)', 'spikflif': 'SpikF-LIF rerun'}
TOKENS = {**{k: v[3] for k, v in OURS.items()}, 'spikf': 48, 'spikflif': 48}


def kv(l):
    return dict(t.split('=', 1) for t in l.split()[1:] if '=' in t)


def ours_runs(smoke=False):
    out = []
    for m, (suite, cond, patch, ntok) in OURS.items():
        got = {}
        for ln in open(os.path.join(FC, suite, 'raw.txt')):
            if ln.startswith('SKIP'):
                raise RuntimeError(f'{suite}: SKIP line')
            if not ln.startswith('RESULT'):
                continue
            d = kv(ln)
            if d['cond'] != cond or d.get('patch') != patch or 'stride' in d or \
                    any(k in d for k in ('emb', 'tl', 'lr', 'wd', 'drop', 'bs', 'wu', 'auxs')):
                continue
            k = (d['ds'], int(d['pl']), int(d['seed']))
            if k in got:
                raise RuntimeError(f'{suite} {m}: duplicate {k}')
            got[k] = d
        keys = [('ETTh2', 96, 42)] if smoke else [(ds, pl, s) for ds, pl in CELLS for s in SEEDS]
        if any(k not in got for k in keys) or (not smoke and len(got) != 12):
            raise RuntimeError(f'{suite} {m}: {len(got)} rows, missing {[k for k in keys if k not in got]}')
        for k in keys:
            d = got[k]
            if d.get('pe') != '0' or d.get('seq_len') != '96':
                raise RuntimeError(f'{suite} {m} {k}: pe={d.get("pe")} seq_len={d.get("seq_len")}')
            out.append((m,) + k + (dict(dir=d['dir'], mse=float(d['mse']), mae=float(d['mae']), sha=d['sha']),))
    return out


def spikf_runs(smoke=False):
    got = {}
    for ln in open(os.path.join(SPIKF_LOG, 'results', SPIKF_SUITE, 'raw.txt')):
        if ln.startswith('SKIP'):
            raise RuntimeError(f'{SPIKF_SUITE}: SKIP line')
        if not ln.startswith('RESULT'):
            continue
        d = kv(ln)
        k = (d['act'], d['ds'], int(d['pl']), int(d['seed']))
        if k in got:
            raise RuntimeError(f'{SPIKF_SUITE}: duplicate {k}')
        got[k] = d
    out = []
    for m, act in SPIKF.items():
        keys = [('ETTh2', 96, 42)] if smoke else [(ds, pl, s) for ds, pl in CELLS for s in SEEDS]
        for k in keys:
            d = got.get((act,) + k)
            if d is None or d.get('sha') != SPIKF_SHA:
                raise RuntimeError(f'{m} {k}: no row of sha {SPIKF_SHA}')
            out.append((m,) + k + (dict(dir=d['dir'], mse=float(d['mse']), mae=float(d['mae']), sha=d['sha'], act=act),))
    return out


def perms_for(n, r):
    gen = torch.Generator().manual_seed(1000 + r)
    return torch.argsort(torch.rand(n, L_IN, generator=gen), dim=1)


@torch.no_grad()
def run_loader(dl, fwd, pl, perm=None, fixed=False):
    """perm: [n_windows, 96] (window i -> row i) or None; fixed: the SpikF permutation for every window.
    Returns mse, mae (float64 sums), n windows, float64 sum of all unshuffled inputs."""
    se = ae = 0.
    cnt = 0; off = 0; xs = 0.
    fx = torch.tensor(FIXED)
    for batch in dl:
        x, y = batch[0].float(), batch[1].float()
        B = x.shape[0]
        xs += float(x.double().sum())
        if perm is not None:
            p = perm[off:off + B]
            x = x.gather(1, p.unsqueeze(-1).expand(B, L_IN, x.shape[2]))
        elif fixed:
            x = x[:, fx, :]
        off += B
        o = fwd(x.cuda())
        dd = (o - y[:, -pl:, :].cuda()).double()
        se += float((dd ** 2).sum()); ae += float(dd.abs().sum()); cnt += dd.numel()
    return se / cnt, ae / cnt, off, xs


def evaluate_all(key, fwd, dl, n, pl, logged, reps):
    v0, a0, nw, xs = run_loader(dl, fwd, pl)
    if nw != n:
        raise RuntimeError(f'{key}: {nw} windows, dataset has {n}')
    if not (abs(v0 - logged['mse']) <= TOL and abs(a0 - logged['mae']) <= TOL):
        raise RuntimeError(f'{key}: normal mse {v0:.7f} / mae {a0:.7f} != logged {logged["mse"]:.7f} / {logged["mae"]:.7f}')
    row = dict(normal=v0, normal_mae=a0, n_windows=nw, x_sum=xs, rep={})
    for r in range(reps):
        v, a, _, _ = run_loader(dl, fwd, pl, perm=perms_for(n, r))
        row['rep'][r] = dict(val=v, mae=a)
    v, a, _, _ = run_loader(dl, fwd, pl, fixed=True)
    row['fixed'] = dict(val=v, mae=a)
    vb, ab, _, _ = run_loader(dl, fwd, pl)
    if vb != v0 or ab != a0:
        raise RuntimeError(f'{key}: normal metric not restored ({vb} vs {v0})')
    if not all(math.isfinite(x) for x in [row['fixed']['val'], row['fixed']['mae']] + [y for q in row['rep'].values() for y in q.values()]):
        raise RuntimeError(f'{key}: non-finite value')
    return row


def ours_one(model, ds, pl, seed, d, reps):
    sys.path.insert(0, HERE); sys.path.append(os.path.join(HERE, '..', 'forecasting'))
    from spikingjelly.clock_driven import functional
    from order_eval_p32 import build, loader
    t0 = time.time()
    m, body, a = build(d['dir'])
    key = f'{model} {ds} {pl} {seed}'
    if int(body.num_patches) != OURS[model][3] or int(a.seq_len) != L_IN:
        raise RuntimeError(f'{key}: {body.num_patches} tokens, seq_len {a.seq_len}')
    dl = loader(a)

    def fwd(x):
        functional.reset_net(m)
        o = m(x)
        functional.reset_net(m)
        return o
    row = evaluate_all(key, fwd, dl, len(dl.dataset), pl, d, reps)
    row.update(model=model, ds=ds, pl=pl, seed=seed, sha=d['sha'], n_tokens=int(body.num_patches), time_s=round(time.time() - t0, 1))
    del m, body
    torch.cuda.empty_cache()
    return row


def spikf_one(model, ds, pl, seed, d, reps, code):
    if sys.path[0] != code:        # the SpikF folders (utils, models, exp, data_provider) have no __init__.py: drop this folder
        sys.path[:] = [code] + [p for p in sys.path if p and os.path.abspath(p) != HERE]   # (its utils.py would shadow them)
    from spikingjelly.clock_driven import functional
    from exp.exp_ETT import Exp_ETT
    torch.autograd.set_detect_anomaly(False)
    t0 = time.time()
    a = NS(model='SpikF', save=False, data=ds, root_path=DATA, data_path=f'{ds}.csv', features='M', target='OT',
           checkpoints=os.path.join(d['dir'], 'checkpoints'), seq_len=L_IN, pred_len=pl, levels=1, T=16, patch_num=48, patch_dim=32,
           alpha=2.0, hidden_dim=720, random_seed=seed, cols=None, num_workers=1, itr=0, train_epochs=5, batch_size=32, patience=1,
           lr=5e-4, loss='mae', model_name=f'SpikF_{ds}_input96_output{pl}', evaluate=0, rank=0, tau=2.0, label_len=48,
           activ=d['act'], out='', fast_eval=True, eval_bs=256, syops_bs=1, use_amp=False, mean=False, last=False, std=False)
    torch.cuda.set_device(0)
    exp = Exp_ETT(a)
    setting = f'SpikF_{ds}_ftM_sl96_pl{pl}_lr0.0005_bs32'
    exp.model.load_state_dict(torch.load(os.path.join(a.checkpoints, setting, 'checkpoint.pth'), map_location='cuda:0'))   # strict
    exp.model.eval()
    if exp.model.SPE.patch_num != 48:
        raise RuntimeError('SpikF patch_num != 48')

    def fwd(x):
        functional.reset_net(exp.model)
        o = exp.model(x)
        return o.mean(dim=0) if o.dim() == 4 else o
    key = f'{model} {ds} {pl} {seed}'
    dl = exp.test_loader
    row = evaluate_all(key, fwd, dl, len(dl.dataset), pl, d, reps)
    row.update(model=model, ds=ds, pl=pl, seed=seed, sha=d['sha'], n_tokens=48, time_s=round(time.time() - t0, 1))
    del exp
    torch.cuda.empty_cache()
    return row


def shard_main(shard, code):
    i, k = (int(x) for x in shard.split('/'))
    if not 0 <= i < k:
        raise ValueError('--shard i/k with 0 <= i < k')
    side = 'spikf' if code else 'ours'
    todo = (spikf_runs() if code else ours_runs())[i::k]
    os.makedirs(OUTD, exist_ok=True)
    path = os.path.join(OUTD, f'{side}_shard{i}of{k}.jsonl')
    if os.path.exists(path) or os.path.exists(path + '.part'):
        raise RuntimeError(f'{path} exists (refusing to overwrite)')
    with open(path + '.part', 'w') as f:
        for model, ds, pl, seed, d in todo:
            row = spikf_one(model, ds, pl, seed, d, R, code) if code else ours_one(model, ds, pl, seed, d, R)
            f.write(json.dumps(row) + '\n'); f.flush()
            print(f'done {model} {ds} {pl} {seed} ({row["time_s"]} s)', flush=True)
    os.rename(path + '.part', path)
    print(f'{side} shard {i}/{k}: {len(todo)} runs -> {path}; all checks passed', flush=True)


def mean(xs):
    xs = list(xs)
    if not xs or any(not math.isfinite(x) for x in xs):
        raise RuntimeError('mean of nothing / non-finite')
    return sum(xs) / len(xs)


def summarize():
    rows = []
    for fn in sorted(os.listdir(OUTD)):
        if fn.endswith('.part'):
            raise RuntimeError(f'unfinished shard {fn}')
        if fn.endswith('.jsonl'):
            rows += [json.loads(ln) for ln in open(os.path.join(OUTD, fn))]
    want = {(m, ds, pl, s) for m in list(OURS) + list(SPIKF) for ds, pl in CELLS for s in SEEDS}
    got = [(r['model'], r['ds'], r['pl'], r['seed']) for r in rows]
    if len(got) != len(set(got)) or set(got) != want:
        raise RuntimeError(f'{len(got)} rows ({len(set(got))} unique), {len(want)} expected')
    for ds, pl in CELLS:
        g = [r for r in rows if r['ds'] == ds and r['pl'] == pl]
        if len({r['n_windows'] for r in g}) != 1 or max(abs(r['x_sum'] / g[0]['x_sum'] - 1) for r in g) > 1e-9:
            raise RuntimeError(f'{ds} {pl}: models saw different test windows')
    for r in rows:
        if sorted(int(x) for x in r['rep']) != list(range(R)):
            raise RuntimeError(f'{r["model"]}: repeats {sorted(r["rep"])}')
    ix = {(r['model'], r['ds'], r['pl'], r['seed']): r for r in rows}

    def rr(r):
        return mean(100 * (r['rep'][str(k)]['val'] / r['normal'] - 1) for k in range(R))

    def rmae(r):
        return mean(100 * (r['rep'][str(k)]['mae'] / r['normal_mae'] - 1) for k in range(R))

    def rf(r):
        return 100 * (r['fixed']['val'] / r['normal'] - 1)

    def absval(r, key='val'):
        return mean(r['rep'][str(k)][key] for k in range(R))

    models = list(OURS) + list(SPIKF)
    keys = [(ds, pl, s) for ds, pl in CELLS for s in SEEDS]
    per = {m: [ix[(m,) + k] for k in keys] for m in models}

    def c4(m, f):        # 4-cell mean of per-cell seed means
        return mean(mean(f(ix[(m, ds, pl, s)]) for s in SEEDS) for ds, pl in CELLS)

    L = ['# Test-time shuffle of the original 96 input time steps (stored ETT models, no training)', '',
         f'See the docstring of order_eval_raw.py. rand: a random permutation of the 96 time steps per window (same for its 7 channels), '
         f'R = {R} repeats (generator seed 1000 + r; every model sees the same shuffled windows); fixed: the permutation written in the '
         'SpikF code. r = shuffled test MSE / normal test MSE - 1 (%), per run; table values are means over the 12 runs.', '',
         'Pre-registered reading: "relies on the input order" = mean r >= +0.5 % and r > 0 in >= 10 of 12 runs.', '',
         '| model | tokens | normal MSE / MAE (4-cell) | shuffled MSE / MAE (rand, 4-cell) | rand r % MSE (min .. max) | rand r % MAE | runs r > 0 | '
         'fixed r % MSE | reading |', '|---|---|---|---|---|---|---|---|---|']
    out = {'R': R, 'models': {}}
    for m in models:
        g = per[m]; x = [rr(r) for r in g]
        rd = 'relies' if mean(x) >= 0.5 and sum(v > 0 for v in x) >= 10 else 'barely relies'
        L.append(f"| {NAMES[m]} | {TOKENS[m]} | {c4(m, lambda r: r['normal']):.4f} / {c4(m, lambda r: r['normal_mae']):.4f} | "
                 f"{c4(m, absval):.4f} / {c4(m, lambda r: absval(r, 'mae')):.4f} | {mean(x):+.1f} ({min(x):+.1f} .. {max(x):+.1f}) | "
                 f"{mean(rmae(r) for r in g):+.1f} | {sum(v > 0 for v in x)}/12 | {mean(rf(r) for r in g):+.1f} | {rd} |")
        out['models'][m] = dict(rand_r=x, fixed_r=[rf(r) for r in g], normal=[r['normal'] for r in g], reading=rd,
                                shas=sorted({r['sha'] for r in g}))
    L += ['', '## Per cell (rand r % of MSE, mean of 3 seeds; seeds 42 / 7 / 2026 in brackets)', '',
          '| model | ' + ' | '.join(f'{ds} H{pl}' for ds, pl in CELLS) + ' |', '|---|' + '---|' * len(CELLS)]
    for m in models:
        cells = []
        for ds, pl in CELLS:
            x = [rr(ix[(m, ds, pl, s)]) for s in SEEDS]
            cells.append(f"{mean(x):+.1f} ({' / '.join(f'{v:+.1f}' for v in x)})")
        L.append(f'| {NAMES[m]} | ' + ' | '.join(cells) + ' |')
    L += ['', '## Shuffled test MSE per cell (rand, mean of 3 seeds) vs normal', '',
          '| model | ' + ' | '.join(f'{ds} H{pl} normal -> shuffled' for ds, pl in CELLS) + ' |', '|---|' + '---|' * len(CELLS)]
    for m in models:
        L.append(f'| {NAMES[m]} | ' + ' | '.join(
            f"{mean(ix[(m, ds, pl, s)]['normal'] for s in SEEDS):.4f} -> {mean(absval(ix[(m, ds, pl, s)]) for s in SEEDS):.4f}"
            for ds, pl in CELLS) + ' |')
    pairs = [('tuned', 'sf32'), ('tuned', 'spikf'), ('tuned', 'spikflif'), ('sf32', 'spikf'), ('tuned', 'nml32'), ('untuned', 'sf8'),
             ('untuned', 'tuned'), ('sf8', 'sf32'), ('untuned', 'spikf')]
    L += ['', '## Model comparisons (pre-registered: A uses the input order more than B = mean r_A - r_B >= 1 %p and r_A > r_B in >= 8 of 12 '
          '(cell, seed) pairs)', '', '| A | B | mean r_A - r_B (%p) | pairs r_A > r_B | reading |', '|---|---|---|---|---|']
    out['pairs'] = {}
    for A, B in pairs:
        dx = [rr(ix[(A,) + k]) - rr(ix[(B,) + k]) for k in keys]
        md = mean(dx); n = sum(v > 0 for v in dx)
        v = 'A uses the input order more' if md >= 1 and n >= 8 else 'A uses it less' if md <= -1 and 12 - n >= 8 else 'no clear difference'
        L.append(f'| {NAMES[A]} | {NAMES[B]} | {md:+.2f} | {n}/12 | {v} |')
        out['pairs'][f'{A} vs {B}'] = dict(diff=md, n_greater=n, reading=v)
    L += ['', f"run time per run: {min(r['time_s'] for r in rows):.0f}-{max(r['time_s'] for r in rows):.0f} s; model shas: "
          + '; '.join(f"{m} {','.join(out['models'][m]['shas'])}" for m in models)]
    json.dump(out, open(os.path.join(FC, 'flif-v1-ett-rawshuf.json'), 'w'), indent=1)
    open(os.path.join(FC, 'flif-v1-ett-rawshuf.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))
    print('all checks passed')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard', default=None)
    ap.add_argument('--spikf_code', default=None)
    ap.add_argument('--summarize', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    ag = ap.parse_args()
    if ag.summarize:
        summarize()
    elif ag.smoke:
        todo = spikf_runs(smoke=True) if ag.spikf_code else ours_runs(smoke=True)
        for model, ds, pl, seed, d in todo:
            row = spikf_one(model, ds, pl, seed, d, 1, ag.spikf_code) if ag.spikf_code else ours_one(model, ds, pl, seed, d, 1)
            print(f"smoke {model} {ds} {pl} {seed}: normal {row['normal']:.6f} (logged {d['mse']:.6f}), rand r "
                  f"{100 * (row['rep'][0]['val'] / row['normal'] - 1):+.1f} %, fixed r {100 * (row['fixed']['val'] / row['normal'] - 1):+.1f} %, "
                  f"windows {row['n_windows']}, x_sum {row['x_sum']:.6f}, {row['time_s']} s", flush=True)
        print('smoke: all checks passed')
    elif ag.shard:
        shard_main(ag.shard, ag.spikf_code)
    else:
        raise SystemExit('--shard i/k, --summarize or --smoke')
