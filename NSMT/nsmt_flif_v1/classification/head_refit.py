"""MODI 2026-12-02 (user question 12-02: "다른 세션에서 예측 성능이 낮은 이유가 head에서의 과적합이라는 가설을 세웠어. 우리 [pop LIF (나)
모델]에서도 적용될 수 있는 가설인지 점검하고 이에 대한 효과적인 솔루션을 제시해줘"): analysis only, no network training. The trained body of
each stored ETT checkpoint is frozen; only the flat head (Linear(N*D -> H) on the T_h-averaged hippocampus spikes) is refitted on the
TRAIN split, its strength chosen on the VALIDATION split, then tested once. Same method as the other session (exp/f-lif-pop-v3,
cinc_mixer_v1/results/check-fcwhy-20261202/fcwhy_linear.py, 12-02 18:48 entry) plus an L1 refit that uses our training loss.

Models (best-validation weights model_state/checkpoint.pth = the reported test numbers; input 96, no position bias):
  tuned   pop LIF (나) rd_pop_lif_memd, patch 32 (6 tokens), ETTh2 / ETTm2 x H96 / H720 x seeds 42 / 7 / 2026   flif-v1-ett-memdtune
  m1      pop LIF (나) rd_pop_lif_memd, patch 32, ETTh1 / ETTm1 x H96 / H720 x 3 seeds (flat head rows)       flif-v1-ett-m1
  untuned pop LIF (나) rd_pop_lif_memd, patch 8 (24 tokens), ETTh2 / ETTm2 x H96 / H720 x 3 seeds             flif-v1-ett-rd
  sf32    Spikformer(DE) spkall_lif, patch 32, ETTh2 / ETTm2 x H96 / H720 x 3 seeds                          flif-v1-ett-p32
  sf8     Spikformer(DE) spkall_lif, patch 8, ETTh2 / ETTm2 x H96 / H720 x 3 seeds (added 21:15)            flif-v1-ett-r1
Per run (data scale = the logged metric scale; rows = (window, channel), window-normalised like the Forecaster):
  head    the trained head; train / val / test MSE and MAE; must reproduce the logged test MSE / MAE (|diff| <= 2e-6), else stop
  ridge   weighted ridge (row weight sigma^2 -> objective = data-scale squared error), unpenalised bias, lambda = a * trace / dim,
          a in ALPHAS chosen by validation MSE (as the other session)
  l1      linear head without bias (as ours) trained on the frozen train features with our training loss (data-scale L1), AdamW
          lr 1e-3, batch 4096 rows, zero init, decoupled weight decay b in BETAS, at most 30 epochs, early stop on validation L1
          (patience 3); (b, epoch) chosen by validation L1 (our model selection metric)
  x       reference: ridge on the window-normalised input itself (96 values; seed-independent), a by validation MSE
  curve   (report only) train / val / test MSE of the ridge head at every a
  learn   (report only) from log/best_log_0.csv: best epoch, epochs run, train-L1 and val-L1 change from the best epoch to the last
usage (classification folder): python head_refit.py --shard i/k --out <dir> ;  python head_refit.py --summarize --out <dir>
"""
import argparse
import copy
import csv
import json
import math
import os
import statistics as st
import sys
import time

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.getcwd())
HERE = os.getcwd()
sys.path.append(os.path.join(HERE, '..', 'forecasting'))
from spikingjelly.clock_driven import functional  # noqa: E402
import order_eval_p32 as OE  # noqa: E402

FC = os.path.join(HERE, '..', 'forecasting', 'results')
SEEDS = (42, 7, 2026)
C2 = (('ETTh2', 96), ('ETTh2', 720), ('ETTm2', 96), ('ETTm2', 720))
C1 = (('ETTh1', 96), ('ETTh1', 720), ('ETTm1', 96), ('ETTm1', 720))
MODELS = {'tuned': ('flif-v1-ett-memdtune', 'rd_pop_lif_memd', '32', C2), 'm1': ('flif-v1-ett-m1', 'rd_pop_lif_memd', '32', C1),
          'untuned': ('flif-v1-ett-rd', 'rd_pop_lif_memd', None, C2), 'sf32': ('flif-v1-ett-p32', 'spkall_lif', '32', C2),
          'sf8': ('flif-v1-ett-r1', 'spkall_lif', None, C2)}   # 21:15 user request: Spikformer(DE) patch 8
NAMES = {'tuned': 'pop LIF (나) P32 (ETTh2/ETTm2)', 'm1': 'pop LIF (나) P32 (ETTh1/ETTm1)', 'untuned': 'pop LIF (나) P8 (ETTh2/ETTm2)',
         'sf32': 'Spikformer(DE) P32 (ETTh2/ETTm2)', 'sf8': 'Spikformer(DE) P8 (ETTh2/ETTm2)'}
ALPHAS = [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
BETAS = [0.0, 0.06, 0.3, 1.0, 3.0, 10.0]
dev = 'cuda'


def runs():
    out = []
    for m, (suite, cond, patch, cells) in MODELS.items():
        got = {}
        for ln in open(os.path.join(FC, suite, 'raw.txt')):
            if ln.startswith('SKIP'):
                raise RuntimeError(f'{suite}: SKIP line')
            if not ln.startswith('RESULT'):
                continue
            d = dict(t.split('=', 1) for t in ln.split()[1:] if '=' in t)
            if d['cond'] != cond or d.get('patch') != patch or any(k in d for k in ('emb', 'tl', 'lr', 'wd', 'drop', 'bs', 'wu', 'auxs', 'head',
                                                                                    'stride', 'pt', 'taulr', 'dhtau', 'dhlr')):
                continue
            k = (d['ds'], int(d['pl']), int(d['seed']))
            if k in got:
                raise RuntimeError(f'{suite} {m}: duplicate {k}')
            got[k] = d
        keys = [(ds, pl, s) for ds, pl in cells for s in SEEDS]
        miss = [k for k in keys if k not in got]
        if miss:
            raise RuntimeError(f'{suite} {m}: missing {miss}')
        for k in keys:
            d = got[k]
            if d.get('pe') != '0' or d.get('seq_len') != '96':
                raise RuntimeError(f'{suite} {m} {k}: pe {d.get("pe")} seq_len {d.get("seq_len")}')
            out.append((m,) + k + (d,))
    return out


def loader(a, flag):
    from train_forecast import data_args
    from data_provider.data_factory import data_provider
    ds, _ = data_provider(data_args(a, a), flag)
    return DataLoader(ds, batch_size=512, shuffle=False, num_workers=0, drop_last=False)


def norm(x):
    B, L, Cn = x.shape
    mu = x.mean(1, keepdim=True)
    xc = x - mu
    sd = torch.sqrt(torch.var(xc, dim=1, keepdim=True, unbiased=False) + 1e-5)
    return (xc / sd).permute(0, 2, 1).reshape(B * Cn, L), mu.permute(0, 2, 1).reshape(B * Cn, 1), sd.permute(0, 2, 1).reshape(B * Cn, 1)


@torch.no_grad()
def collect(model, dl, H):
    """features f [R, N*D] (float32), normalised input xt [R, L] (float32), mu, sd [R, 1], y [R, H] data scale, trained-head output
    in data scale [R, H]."""
    F, X, MU, SD, Y, P = [], [], [], [], [], []
    for x, y, _, _ in dl:
        x = x.float().to(dev); y = y.float().to(dev)[:, -H:, :]
        xt, mu, sd = norm(x)
        f = model.features(xt.unsqueeze(1)).reshape(xt.shape[0], -1)
        p = model.head(f) * sd + mu
        functional.reset_net(model)
        F.append(f); X.append(xt); MU.append(mu); SD.append(sd); Y.append(y.permute(0, 2, 1).reshape(-1, H)); P.append(p)
    return [torch.cat(v) for v in (F, X, MU, SD, Y, P)]


def err(p, y):
    d = (p.double() - y.double())
    return float((d * d).mean()), float(d.abs().mean())


class Ridge:
    def __init__(self, phi, t, w):
        p = torch.cat([phi.double(), torch.ones(phi.shape[0], 1, dtype=torch.float64, device=dev)], 1)
        pw = p * w.double()
        self.A, self.B = pw.T @ p, pw.T @ t.double()

    def solve(self, alpha):
        d = self.A.shape[0] - 1
        lam = alpha * float(torch.diagonal(self.A)[:d].sum()) / d
        P = torch.eye(d + 1, dtype=torch.float64, device=dev) * lam
        P[d, d] = 0.
        return torch.linalg.solve(self.A + P, self.B)


def rpred(th, phi, mu, sd):
    return (torch.cat([phi.double(), torch.ones(phi.shape[0], 1, dtype=torch.float64, device=dev)], 1) @ th) * sd.double() + mu.double()


def ridge_fit(tr, va, te, key):
    """tr / va / te: dicts with key (features), mu, sd, y. Returns chosen alpha, metrics and the curve."""
    yn = (tr['y'] - tr['mu']) / tr['sd']
    R = Ridge(tr[key], yn, tr['sd'] ** 2)
    curve, best = [], None
    for al in ALPHAS:
        try:
            th = R.solve(al)
        except Exception:
            continue
        if not torch.isfinite(th).all():
            continue
        row = dict(alpha=al, train=err(rpred(th, tr[key], tr['mu'], tr['sd']), tr['y']), val=err(rpred(th, va[key], va['mu'], va['sd']), va['y']),
                   test=err(rpred(th, te[key], te['mu'], te['sd']), te['y']))
        curve.append(row)
        if best is None or row['val'][0] < best['val'][0]:
            best = row
    if best is None:
        raise RuntimeError(f'no finite ridge solution ({key})')
    return best, curve


def l1_fit(tr, va, te, H, seed=0):
    """linear head without bias, data-scale L1 (weights sd) on the frozen train features; (beta, epoch) by validation L1."""
    D = tr['f'].shape[1]
    ytr = (tr['y'] - tr['mu']) / tr['sd']
    best, rows = None, []
    for beta in BETAS:
        g = torch.Generator(device='cpu').manual_seed(seed)
        W = torch.zeros(D, H, device=dev, requires_grad=True)
        opt = torch.optim.AdamW([W], lr=1e-3, weight_decay=beta)
        bb, wait = None, 0
        for ep in range(30):
            perm = torch.randperm(tr['f'].shape[0], generator=g).to(dev)
            for i in range(0, perm.numel(), 4096):
                j = perm[i:i + 4096]
                loss = ((tr['f'][j] @ W - ytr[j]).abs() * tr['sd'][j]).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                v = err((va['f'] @ W) * va['sd'] + va['mu'], va['y'])
                if bb is None or v[1] < bb['val'][1]:
                    bb = dict(beta=beta, epoch=ep, val=v, train=err((tr['f'] @ W) * tr['sd'] + tr['mu'], tr['y']),
                              test=err((te['f'] @ W) * te['sd'] + te['mu'], te['y']), wnorm=float(W.norm()))
                    wait = 0
                else:
                    wait += 1
            if wait >= 3:
                break
        rows.append(bb)
        if best is None or bb['val'][1] < best['val'][1]:
            best = bb
    return best, rows


def learn(d):
    rows = list(csv.DictReader(open(os.path.join(d, 'log', 'best_log_0.csv'))))
    be, _, n = open(os.path.join(d, 'log', 'best_epoch.txt')).read().split()[:3]
    be, n = int(be), int(n)
    tr = [float(r['train_loss']) for r in rows]; vl = [float(r['val_loss']) for r in rows]
    if len(rows) != n:
        raise RuntimeError(f'{d}: {len(rows)} log rows vs {n} epochs')
    return dict(best_epoch=be, epochs=n, train_drop_after_best=tr[-1] / tr[be] - 1, val_rise_after_best=vl[-1] / vl[be] - 1,
                val_first_to_best=vl[be] / vl[0] - 1)


def one(m, ds, pl, seed, d):
    t0 = time.time()
    model, body, a = OE.build(d['dir'])
    split = {}
    for flag in ('train', 'val', 'test'):
        f, x, mu, sd, y, p = collect(model, loader(a, flag), pl)
        split[flag] = dict(f=f, x=x, mu=mu, sd=sd, y=y, p=p)
    te_head = err(split['test']['p'], split['test']['y'])
    if abs(te_head[0] - float(d['mse'])) > 2e-6 or abs(te_head[1] - float(d['mae'])) > 2e-6:
        raise RuntimeError(f'{m} {ds} {pl} {seed}: head test {te_head} vs logged {d["mse"]} / {d["mae"]}')
    out = dict(model=m, ds=ds, pl=pl, seed=seed, dir=d['dir'], logged=(float(d['mse']), float(d['mae'])),
               feat_dim=int(split['train']['f'].shape[1]), rows=[int(split[k]['f'].shape[0]) for k in ('train', 'val', 'test')],
               head=dict(train=err(split['train']['p'], split['train']['y']), val=err(split['val']['p'], split['val']['y']), test=te_head),
               head_wnorm=float(model.head.weight.norm()), head_params=int(model.head.weight.numel()),
               params=int(d['params']), learn=learn(d['dir']))
    out['ridge'], out['curve'] = ridge_fit(split['train'], split['val'], split['test'], 'f')
    out['x'], _ = ridge_fit(split['train'], split['val'], split['test'], 'x')
    out['l1'], out['l1_rows'] = l1_fit(split['train'], split['val'], split['test'], pl)
    out['time_s'] = time.time() - t0
    del split, model
    torch.cuda.empty_cache()
    return out


def summarize(outd):
    R = []
    for fn in sorted(os.listdir(outd)):
        if fn.endswith('.json') and fn.startswith('run_'):
            R.append(json.load(open(os.path.join(outd, fn))))
    keys = {(r['model'], r['ds'], r['pl'], r['seed']) for r in R}
    want = {(m, ds, pl, s) for m, (_, _, _, cells) in MODELS.items() for ds, pl in cells for s in SEEDS}
    if keys != want or len(R) != len(want):
        raise SystemExit(f'STOP: {len(R)} runs, missing {sorted(want - keys)[:4]}')
    for r in R:
        for k in ('head', 'ridge', 'l1', 'x'):
            if not all(math.isfinite(v) for v in r[k]['test']):
                raise SystemExit(f'STOP: non-finite {k} {r["model"]} {r["ds"]} {r["pl"]} {r["seed"]}')
    L = ['# Head refit on frozen bodies (no network training; train fit, validation choice, test once)', '',
         'r = test metric of the refitted head / the trained head - 1 (negative = the refitted head is better); 12 runs per model.', '',
         '| model | head params (share of all) | ridge r MSE / MAE | ridge runs MSE lower | L1 r MSE / MAE | L1 runs MSE lower / MAE lower | '
         'x (input-only linear) r MSE / MAE | best epoch median | train L1 after best | val L1 after best |', '|---|---|---|---|---|---|---|---|---|---|']
    S = {}
    for m in MODELS:
        rs = [r for r in R if r['model'] == m]
        def rr(k, i):
            return [r[k]['test'][i] / r['head']['test'][i] - 1 for r in rs]
        S[m] = dict(ridge_mse=st.mean(rr('ridge', 0)), ridge_mae=st.mean(rr('ridge', 1)), l1_mse=st.mean(rr('l1', 0)), l1_mae=st.mean(rr('l1', 1)),
                    x_mse=st.mean(rr('x', 0)), x_mae=st.mean(rr('x', 1)), ridge_lo=sum(v < 0 for v in rr('ridge', 0)),
                    l1_lo=sum(v < 0 for v in rr('l1', 0)), l1_lo_mae=sum(v < 0 for v in rr('l1', 1)),
                    hp=st.mean(r['head_params'] / r['params'] for r in rs), hpn=int(st.mean(r['head_params'] for r in rs)),
                    be=st.median(r['learn']['best_epoch'] for r in rs), trd=st.median(r['learn']['train_drop_after_best'] for r in rs),
                    vri=st.median(r['learn']['val_rise_after_best'] for r in rs))
        s = S[m]
        L.append(f"| {NAMES[m]} | {s['hpn']} ({100 * s['hp']:.1f} %) | {100 * s['ridge_mse']:+.2f} / {100 * s['ridge_mae']:+.2f} % | {s['ridge_lo']} / 12 | "
                 f"{100 * s['l1_mse']:+.2f} / {100 * s['l1_mae']:+.2f} % | {s['l1_lo']} / {s['l1_lo_mae']} of 12 | {100 * s['x_mse']:+.2f} / {100 * s['x_mae']:+.2f} % | "
                 f"{s['be']} | {100 * s['trd']:+.1f} % | {100 * s['vri']:+.1f} % |")
    L += ['', '## per cell (mean of 3 seeds): test MSE / MAE', '',
          '| model | cell | trained head | ridge (chosen a) | L1 refit (chosen b) | x input-only linear |', '|---|---|---|---|---|---|']
    for m, (_, _, _, cells) in MODELS.items():
        for ds, pl in cells:
            rs = [r for r in R if r['model'] == m and r['ds'] == ds and r['pl'] == pl]
            def mm(k):
                return f"{st.mean(r[k]['test'][0] for r in rs):.4f} / {st.mean(r[k]['test'][1] for r in rs):.4f}"
            al = '/'.join(f"{r['ridge']['alpha']:g}" for r in rs); be = '/'.join(f"{r['l1']['beta']:g}" for r in rs)
            L.append(f"| {NAMES[m]} | {ds} H{pl} | {mm('head')} | {mm('ridge')} ({al}) | {mm('l1')} ({be}) | {mm('x')} |")
        L.append(f"| {NAMES[m]} | 4-cell mean | " + ' | '.join(
            f"{st.mean(r[k]['test'][0] for r in R if r['model'] == m):.5f} / {st.mean(r[k]['test'][1] for r in R if r['model'] == m):.5f}"
            for k in ('head', 'ridge', 'l1', 'x')) + ' |')
    L += ['', '## ridge strength curve (report only): mean over the 12 runs of each model, data-scale MSE relative to the trained head', '',
          '| model | ' + ' | '.join(f'a={a:g}' for a in ALPHAS) + ' |', '|---|' + '---|' * len(ALPHAS)]
    for m in MODELS:
        rs = [r for r in R if r['model'] == m]
        for part in ('train', 'val', 'test'):
            cells = []
            for a_ in ALPHAS:
                v = [c[part][0] / r['head'][part][0] - 1 for r in rs for c in r['curve'] if c['alpha'] == a_]
                cells.append(f'{100 * st.mean(v):+.2f}' if len(v) == len(rs) else 'n/a')
            L.append(f'| {NAMES[m]} {part} | ' + ' | '.join(cells) + ' |')
    open(os.path.join(outd, 'summary.md'), 'w').write('\n'.join(L) + '\n')
    json.dump(S, open(os.path.join(outd, 'summary.json'), 'w'), indent=1)
    print('\n'.join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--out', required=True)
    ap.add_argument('--summarize', action='store_true')
    ap.add_argument('--only', default=None)        # smoke: model:ds:pl:seed
    ap.add_argument('--models', default=None)      # 21:15: comma list of models to compute (default: all)
    a = ap.parse_args()
    if a.summarize:
        return summarize(a.out)
    os.makedirs(a.out, exist_ok=True)
    i, k = map(int, a.shard.split('/'))
    todo = runs()
    if a.models:
        todo = [t for t in todo if t[0] in a.models.split(',')]
    if a.only:
        m, ds, pl, s = a.only.split(':')
        todo = [t for t in todo if t[:4] == (m, ds, int(pl), int(s))]
    for j, (m, ds, pl, seed, d) in enumerate(todo):
        if j % k != i:
            continue
        fn = os.path.join(a.out, f'run_{m}_{ds}_{pl}_{seed}.json')
        if os.path.exists(fn):
            continue
        r = one(m, ds, pl, seed, d)
        json.dump(r, open(fn, 'w'), indent=1)
        print(f"{m} {ds} H{pl} {seed}: head {r['head']['test'][0]:.5f}/{r['head']['test'][1]:.5f} ridge {r['ridge']['test'][0]:.5f}/"
              f"{r['ridge']['test'][1]:.5f} (a {r['ridge']['alpha']:g}) l1 {r['l1']['test'][0]:.5f}/{r['l1']['test'][1]:.5f} "
              f"(b {r['l1']['beta']:g}, ep {r['l1']['epoch']}) x {r['x']['test'][0]:.5f} {r['time_s']:.0f}s", flush=True)


if __name__ == '__main__':
    main()
