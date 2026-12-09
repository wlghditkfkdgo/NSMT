"""MODI 2026-12-09 (user request 12-09 "2. 너가 제안한 것 처럼 accumulation aux를 '진단 도구로써' 사용해보자"; pre-registered in
docs/MODI_PROJECT_LOG.md 2026-12-09): the accumulation-aux objective used as a frozen READOUT, not as a training loss.

The accumulation aux (model.past_pair, 11-27) asks the Neocortex output at token t to reconstruct the raw input token t - d. Here no
model is trained: for a stored model, the Neocortex output at every token (the memd readout = the soma membrane before reset, i.e.
exactly the attention query the hippocampus receives) and the raw tokens (the window-normalised patches entering the Neocortex,
the accumulation-aux target) are recorded, and a ridge regression from the state at t to the token t - d is fitted on training-split
windows and scored (R^2) on test-split windows, separately for every lag d. If the state at t still holds token t - d beyond what
the current input alone gives, the Neocortex dynamics carry the past (memory capacity, not use; use = the retrained controls).

Runs (ETTh1 / ETTm1 x H96 / H720 x seeds 42 / 7 / 2026; the rows of order_eval_ordctl.runs(), all recipe rows):
  F  pop LIF (나), final recipe        variants: F (normal), Fmemoff (same weights, the Neocortex runs every token alone), input
  M  memoryless Neocortex (retrained) variants: M (normal), input
  'input' = the same probe on the raw current token t (P values) instead of the state: what the input alone says about token t - d.
Data: NFIT = 2048 training windows (numpy default_rng(0) choice without replacement), NTEST = 2048 test windows (evenly spaced
indices), every channel a separate series (the Forecaster is channel independent): 24 tokens of 8 samples per series.
Probe: features standardised on the fit set (constant features -> 0), ridge lambda = 1e-2 x n_fit on the standardised features,
target centred on the fit mean; R^2 = 1 - SSE / SST on the test pairs, pooled over the 8 outputs; pairs = every t >= d (pooled over t).
Lags d = 0, 1, 2, 3, 4, 6, 8, 12, 16, 20 (tokens; stride 4 samples, so d = 1 still shares half a patch).
Checks (fail closed): the normal test MSE / MAE of the rebuilt model reproduces the RESULT row (2e-6); one Neocortex call per batch;
24 tokens; the memoff variant changes the state (else the variant did not act); every R^2 finite; the model is restored afterwards
(normal metric again identical); complete rows.
Readings (pre-registered, 12 pairs = (ds, pl, seed)):
  K_mem(d) = R2_F(d) - R2_M(d)        "shown" if the mean >= 0.05 and > 0 in >= 10 of 12 pairs
  K_dyn(d) = R2_F(d) - R2_Fmemoff(d)  same rule (same weights; isolates the state dynamics)
  memory horizon = the largest d >= 2 of the list such that K_mem is shown at every listed d' in 2..d (0 if not shown at d = 2)
  report only: d = 0 and d = 1 (patch 8 / stride 4: token t contains the second half of token t - 1, so the raw input already
  explains much of token t - 1; set before launch after the smoke run ETTh1 H96 seed 42 showed R2_F(1) 0.411 < R2_input(1) 0.674
  while R2_F(2..4) 0.338 / 0.267 / 0.177 > R2_input 0.195 / 0.047 / 0.080), R2_input(d), R2_F(d) - R2_input(d), per-dataset means.
  Caveat: at long lags the raw input can explain token t - d through periodicity (ETTh1: d = 6 tokens = 24 samples = one day).
usage (classification folder): python probe_recall.py --shard i/4 | --summarize | --smoke [--suite <smoke suite>]
Rows: forecasting/results/flif-v1-ett-ordctl-probe/shard<i>of<k>.jsonl; summary forecasting/results/flif-v1-ett-ordctl-probe.{json,md}.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import order_eval_p32 as OE  # noqa: E402
import order_eval_ordctl as OC  # noqa: E402
from spikingjelly.clock_driven import functional  # noqa: E402

SU = OC.SU
OUTD = os.path.join(OE.FC, SU + '-probe')
LAGS = (0, 1, 2, 3, 4, 6, 8, 12, 16, 20)
NFIT, NTEST, LAM, BATCH = 2048, 2048, 1e-2, 64
SHOWN, NEED = 0.05, 10
MINLAG = 2                                   # first lag of the horizon rule (no patch overlap from d = 2)
VARIANTS = {'F': ('F', 'Fmemoff', 'input'), 'M': ('M', 'input')}


def indices(n_train, n_test):
    fit = np.sort(np.random.default_rng(0).choice(n_train, min(NFIT, n_train), replace=False))
    test = np.unique(np.linspace(0, n_test - 1, min(NTEST, n_test)).round().astype(int))
    return fit, test


def collect(m, body, a, split, idx):
    """raw Neocortex tokens [S, N, P] and Neocortex outputs [S, N, D] for the windows idx of split (S = windows x channels)."""
    from train_forecast import data_args
    from data_provider.data_factory import data_provider
    ds = data_provider(data_args(a, a), split)[0]
    cap = []
    orig = body.neo_forward

    def nf(neo_in, org_seq=None):
        e, o = orig(neo_in, org_seq)
        cap.append((neo_in[:, :, 0].detach().double().cpu(), o[:, :, 0].detach().double().cpu()))
        return e, o

    body.neo_forward = nf
    nb = 0
    try:
        with torch.no_grad():
            functional.reset_net(m)
            for s in range(0, len(idx), BATCH):
                x = torch.stack([torch.as_tensor(np.asarray(ds[int(i)][0])) for i in idx[s:s + BATCH]]).float().cuda()
                m(x)
                functional.reset_net(m)
                nb += 1
    finally:
        body.__dict__.pop('neo_forward', None)
    if len(cap) != nb:
        raise RuntimeError(f'{len(cap)} Neocortex calls for {nb} batches')
    tok = torch.cat([c[0] for c in cap], 1).transpose(0, 1).numpy()      # [S, N, P]
    st = torch.cat([c[1] for c in cap], 1).transpose(0, 1).numpy()       # [S, N, D]
    return tok, st, len(ds)


def r2_probe(Xf, Yf, Xt, Yt):
    mu, sd = Xf.mean(0), Xf.std(0)
    sd[sd < 1e-8] = 1.
    Zf, Zt = (Xf - mu) / sd, (Xt - mu) / sd
    Zf[:, Xf.std(0) < 1e-8] = 0.
    Zt[:, Xf.std(0) < 1e-8] = 0.
    ym = Yf.mean(0)
    A = Zf.T @ Zf + LAM * len(Zf) * np.eye(Zf.shape[1])
    W = np.linalg.solve(A, Zf.T @ (Yf - ym))
    E = Yt - (Zt @ W + ym)
    sst = ((Yt - Yt.mean(0)) ** 2).sum()
    return float(1. - (E ** 2).sum() / sst)


def lag_r2(tf, ff, tt, ft):
    """R^2 per lag: features ff / ft [S, N, F] at t, targets tf / tt [S, N, P] at t - d, all t >= d pooled."""
    N = tf.shape[1]
    out = {}
    for d in LAGS:
        if d >= N:
            raise RuntimeError(f'lag {d} >= {N} tokens')
        out[str(d)] = r2_probe(ff[:, d:].reshape(-1, ff.shape[2]), tf[:, :N - d].reshape(-1, tf.shape[2]),
                               ft[:, d:].reshape(-1, ft.shape[2]), tt[:, :N - d].reshape(-1, tt.shape[2]))
    return out


def one_run(model, ds, pl, seed, d):
    t0 = time.time()
    key = f'{model} {ds} {pl} {seed}'
    m, body, a = OC.build(d['dir'])
    if int(body.num_patches) != 24 or int(a.patch_size) != 8 or int(a.ssa_pe) != 0:
        raise RuntimeError(f'{key}: {body.num_patches} tokens, patch {a.patch_size}, ssa_pe {a.ssa_pe}')
    if bool(getattr(body, 'neo_memoryless', False)) != (model == 'M'):
        raise RuntimeError(f'{key}: neo_memoryless {getattr(body, "neo_memoryless", None)}')
    v0, mae0 = OE.evaluate(m, a)
    if not (abs(v0 - float(d['mse'])) <= 2e-6 and abs(mae0 - float(d['mae'])) <= 2e-6):
        raise RuntimeError(f'{key}: normal mse {v0:.6f} / mae {mae0:.6f} != logged {d["mse"]} / {d["mae"]}')
    from train_forecast import data_args
    from data_provider.data_factory import data_provider
    n_tr = len(data_provider(data_args(a, a), 'train')[0]); n_te = len(data_provider(data_args(a, a), 'test')[0])
    fi, ti = indices(n_tr, n_te)
    tf, ff, _ = collect(m, body, a, 'train', fi)
    tt, ft, _ = collect(m, body, a, 'test', ti)
    row = dict(model=model, ds=ds, pl=pl, seed=seed, normal=v0, n_fit_series=int(tf.shape[0]), n_test_series=int(tt.shape[0]),
               n_tokens=int(tf.shape[1]), patch=int(tf.shape[2]), state_dim=int(ff.shape[2]), sha=d.get('sha'), r2={})
    row['r2'][model] = lag_r2(tf, ff, tt, ft)
    row['r2']['input'] = lag_r2(tf, tf, tt, tt)
    if model == 'F':
        body.neo_memoryless = True
        try:
            tf2, ff2, _ = collect(m, body, a, 'train', fi)
            tt2, ft2, _ = collect(m, body, a, 'test', ti)
        finally:
            body.neo_memoryless = False
        if not (np.array_equal(tf2, tf) and np.array_equal(tt2, tt)):
            raise RuntimeError(f'{key}: memoff changed the input tokens')
        if np.allclose(ff2, ff):
            raise RuntimeError(f'{key}: memoff left the Neocortex state unchanged')
        row['r2']['Fmemoff'] = lag_r2(tf2, ff2, tt2, ft2)
    for v, r in row['r2'].items():
        if not all(math.isfinite(x) for x in r.values()):
            raise RuntimeError(f'{key} {v}: non-finite R^2')
    vb, mb = OE.evaluate(m, a)
    if vb != v0 or mb != mae0:
        raise RuntimeError(f'{key}: normal metric not restored ({vb} vs {v0})')
    row['time_s'] = round(time.time() - t0, 1)
    del m, body
    torch.cuda.empty_cache()
    return row


def todo(smoke_suite=None):
    return [x for x in OC.runs(smoke_suite) if x[0] in VARIANTS]


def shard_main(shard):
    i, k = (int(x) for x in shard.split('/'))
    if not 0 <= i < k:
        raise ValueError('--shard i/k with 0 <= i < k')
    OC.install()
    tasks = todo()[i::k]
    os.makedirs(OUTD, exist_ok=True)
    path = os.path.join(OUTD, f'shard{i}of{k}.jsonl')
    if os.path.exists(path) or os.path.exists(path + '.part'):
        raise RuntimeError(f'{path} exists (refusing to overwrite)')
    with open(path + '.part', 'w') as f:
        for model, ds, pl, seed, d in tasks:
            row = one_run(model, ds, pl, seed, d)
            f.write(json.dumps(row) + '\n'); f.flush()
            print(f'done {model} {ds} {pl} {seed} ({row["time_s"]} s)', flush=True)
    os.rename(path + '.part', path)
    print(f'shard {i}/{k}: {len(tasks)} runs -> {path}; all checks passed', flush=True)


def readings(rows):
    """K_mem / K_dyn per lag over the 12 (ds, pl, seed) pairs; memory horizon."""
    F = {(r['ds'], r['pl'], r['seed']): r for r in rows if r['model'] == 'F'}
    M = {(r['ds'], r['pl'], r['seed']): r for r in rows if r['model'] == 'M'}
    keys = [(ds, pl, s) for ds, pl in OC.CELLS for s in OE.SEEDS]
    if sorted(F) != sorted(keys) or sorted(M) != sorted(keys):
        raise RuntimeError(f'probe rows: F {len(F)}, M {len(M)}, want 12 each')
    out = {}
    for d in LAGS:
        sd = str(d)
        km = [F[k]['r2']['F'][sd] - M[k]['r2']['M'][sd] for k in keys]
        kd = [F[k]['r2']['F'][sd] - F[k]['r2']['Fmemoff'][sd] for k in keys]
        ki = [F[k]['r2']['F'][sd] - F[k]['r2']['input'][sd] for k in keys]
        rd = lambda xs: 'shown' if (OE.mean(xs) >= SHOWN - 1e-12 and sum(x > 0 for x in xs) >= NEED) else 'not shown'
        out[sd] = dict(K_mem=km, K_dyn=kd, K_in=ki, mem=rd(km), dyn=rd(kd),
                       F=[F[k]['r2']['F'][sd] for k in keys], Fmemoff=[F[k]['r2']['Fmemoff'][sd] for k in keys],
                       M=[M[k]['r2']['M'][sd] for k in keys], input=[F[k]['r2']['input'][sd] for k in keys],
                       input_M=[M[k]['r2']['input'][sd] for k in keys])
    hz = 0
    for d in LAGS:
        if d < MINLAG:
            continue
        if out[str(d)]['mem'] != 'shown':
            break
        hz = d
    return out, hz, keys


def summarize():
    OC.install()
    rows = []
    for fn in sorted(os.listdir(OUTD)):
        if fn.endswith('.part'):
            raise RuntimeError(f'unfinished shard {fn}')
        if fn.endswith('.jsonl'):
            rows += [json.loads(ln) for ln in open(os.path.join(OUTD, fn))]
    want = {(m, ds, pl, s) for m, ds, pl, s, _ in todo()}
    got = [(r['model'], r['ds'], r['pl'], r['seed']) for r in rows]
    if len(got) != len(set(got)) or set(got) != want:
        raise RuntimeError(f'{len(got)} rows ({len(set(got))} unique), {len(want)} expected')
    for r in rows:   # the input probe depends only on the data: identical between F and M of the same (ds, pl)
        o = next(x for x in rows if x['ds'] == r['ds'] and x['pl'] == r['pl'] and x['model'] == 'F')
        if any(abs(o['r2']['input'][k] - r['r2']['input'][k]) > 1e-9 for k in o['r2']['input']):
            raise RuntimeError(f'input probe differs between runs of {r["ds"]} {r["pl"]}')
    res, hz, keys = readings(rows)
    L = ['# Frozen-state recall probe (accumulation aux as a readout), final recipe, ETTh1 / ETTm1 (no training)', '',
         f'See probe_recall.py. Ridge from the Neocortex output (memd = attention query) at token t to the raw token t - d; R^2 on test '
         f'windows, mean of 12 runs (ETTh1 / ETTm1 x H96 / H720 x seeds 42 / 7 / 2026). K_mem = F - M (retrained memoryless), '
         f'K_dyn = F - Fmemoff (same weights, memory off); "shown" = mean >= {SHOWN} and > 0 in >= {NEED} / 12.', '',
         '| lag d | R2 input | R2 F | R2 Fmemoff | R2 M | K_mem mean (> 0) | K_mem | K_dyn mean (> 0) | K_dyn | F - input |',
         '|---|---|---|---|---|---|---|---|---|---|']
    for d in LAGS:
        x = res[str(d)]
        L.append(f"| {d} | {OE.mean(x['input']):.4f} | {OE.mean(x['F']):.4f} | {OE.mean(x['Fmemoff']):.4f} | {OE.mean(x['M']):.4f} | "
                 f"{OE.mean(x['K_mem']):+.4f} ({sum(v > 0 for v in x['K_mem'])}/12) | {x['mem'] if d >= MINLAG else 'report'} | "
                 f"{OE.mean(x['K_dyn']):+.4f} ({sum(v > 0 for v in x['K_dyn'])}/12) | {x['dyn'] if d >= MINLAG else 'report'} | {OE.mean(x['K_in']):+.4f} |")
    L += ['', f'memory horizon (K_mem shown at every listed lag from {MINLAG} up to d): **{hz} tokens** ({4 * hz} samples)', '',
          '### per dataset (mean of 6 runs: H96 / H720 x 3 seeds): R2 F / Fmemoff / M / input', '',
          '| lag d | ETTh1 | ETTm1 |', '|---|---|---|']
    for d in LAGS:
        x = res[str(d)]
        cs = []
        for ds in ('ETTh1', 'ETTm1'):
            ix = [i for i, k in enumerate(keys) if k[0] == ds]
            cs.append(' / '.join(f"{OE.mean(x[v][i] for i in ix):.3f}" for v in ('F', 'Fmemoff', 'M', 'input')))
        L.append(f'| {d} | ' + ' | '.join(cs) + ' |')
    out = dict(lags=list(LAGS), minlag=MINLAG, horizon=hz, keys=keys, readings={d: {k: v for k, v in x.items()} for d, x in res.items()},
               nfit=NFIT, ntest=NTEST, lam=LAM)
    json.dump(out, open(os.path.join(OE.FC, SU + '-probe.json'), 'w'), indent=1)
    open(os.path.join(OE.FC, SU + '-probe.md'), 'w').write('\n'.join(L) + '\n')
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
        OC.install()
        for x in todo(ag.suite):
            row = one_run(*x)
            r = row['r2']
            print(f"smoke {x[0]} {x[1]} {x[2]} {x[3]}: {row['n_fit_series']} / {row['n_test_series']} series, state {row['state_dim']}; "
                  + '; '.join(f"{v} " + ' '.join(f'd{d}:{r[v][str(d)]:.3f}' for d in (0, 1, 2, 4, 8, 16)) for v in r)
                  + f"; {row['time_s']} s", flush=True)
        print('smoke: all checks passed')
    elif ag.shard:
        shard_main(ag.shard)
    else:
        raise SystemExit('--shard i/k, --summarize or --smoke')
