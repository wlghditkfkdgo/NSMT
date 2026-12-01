"""Token-order shuffle evaluation on the ETT token-mean-head suite (2026-12-01, exp/f-lif-pop-v3; PROJECT_LOG pre-registration "ETT
token-mean head (나)"; no training). A copy of results/check-exorder-20261201/order_eval_fc.py with two changes only: the rows are
every RESULT row of --suite whose tag is in --tags (comma list; the tag carries the lr, which differs between ETTh1 and ETTm1), keyed
by (dataset, horizon, seed) (want ETTh1 / ETTm1 x H96 / H720 x 3 seeds = 12 rows), and the Forecaster is rebuilt with the run's
head (config fc_head: flat, or mean = Linear(D -> H) on the token mean; with the mean head the 'head' shuffle cannot change the
forecast up to float summation order). Best-validation checkpoint, full test split. Per row of the batch (one series of one channel) a random permutation of the N tokens is drawn (generator seeded by the
permutation seed and the batch index; the same draws as the ETT script):
  none   no shuffle; its test MSE must equal the logged one (relative 1e-5), else the script stops (exit 2)
  mixer  the token mixer's input is shuffled along the token axis and its output is put back in the original order before the
         residual -- SpkMixer: the block's neo-mixer (blk.mix); Spikformer-style SF-de: the block's SSA. Only that module sees the
         shuffled order (embedding / MLP are per token, the flat head is position-aligned)
  head   only the forecast head's input tokens are shuffled (body unchanged)
  full   the patch tokens are shuffled before the embedding (token mixer and head both see the shuffled order)
Wrapper check (fail closed): on the first row every variant with the identity permutation must give exactly the 'none' MSE.
Each shuffle variant is run with permutation seeds 0, 1, 2 and averaged. --out writes a JSON for summarize_exorder.py.
usage (from cinc_mixer_v1/): CUDA_VISIBLE_DEVICES=<g> python -B results/check-sleephm-20261201/order_eval_hm.py --suite <suite> --tags <t1,t2> --out <json>
"""
import argparse
import json
import math
import os
import sys

import torch

C = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, C)
os.chdir(C)
sys.path.append(os.path.join(C, '..', 'forecasting'))
from spikingjelly.clock_driven import functional                 # noqa: E402
from load_model import LOAD_MODEL                               # noqa: E402
from forecast_wrap import Forecaster                            # noqa: E402
from train_forecast import data_args                            # noqa: E402
from data_provider.data_factory import data_provider            # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--suite', required=True)
ap.add_argument('--tags', required=True)
ap.add_argument('--res_root', default=os.path.join(C, 'results'))
ap.add_argument('--out', required=True)
a = ap.parse_args()
rows = [dict(t.split('=', 1) for t in l.split()[1:] if '=' in t) for l in open(os.path.join(a.res_root, a.suite, 'raw.txt')) if l.startswith('RESULT')]
TAGS = a.tags.split(',')
rows = [r for r in rows if r['tag'] in TAGS]
keys = sorted((r['ds'], int(r['pl']), r['seed']) for r in rows)
if len(rows) != 12 or len(set(keys)) != 12 or sorted(set(r['ds'] for r in rows)) != ['ETTh1', 'ETTm1']:
    sys.exit(f'STOP: {len(rows)} rows / {len(set(keys))} distinct (dataset, horizon, seed) for tags {TAGS} (want 12, ETTh1 + ETTm1)')
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
state = {'pseed': 0, 'batch': 0, 'identity': False}


def perm_for(Bp, N, device):
    if state['identity']:
        p = torch.arange(N, device=device).unsqueeze(0).expand(Bp, N).contiguous()
        return p, p
    g = torch.Generator().manual_seed(100003 * state['pseed'] + state['batch'])
    p = torch.argsort(torch.rand(Bp, N, generator=g), dim=1)
    return p.to(device), torch.argsort(p, dim=1).to(device)


def take(x, idx, dim):                                            # per-row permutation along `dim` (row axis = 1)
    shape = [1] * x.dim()
    shape[1], shape[dim] = idx.shape[0], idx.shape[1]
    full = idx.view(*shape).expand(*[x.shape[i] if i not in (1, dim) else (idx.shape[0] if i == 1 else idx.shape[1]) for i in range(x.dim())])
    return torch.gather(x, dim, full)


def evaluate(model, dl, H, variant):
    inner = model.inner
    ssa = model.kind == 'ssa'                                     # Spikformer-style: the token mixer is the block's SSA
    blk = inner.data_block[0] if ssa else inner.blocks[0]
    mod = blk.ssa if ssa else blk
    o_mix = mod.forward if ssa else blk.mix
    o_tok = inner._tokens_mc if ssa else inner.tokens
    o_feat = model.features
    if variant == 'mixer':
        def mix(x, *args, **kw):                                  # x [T, B', N, D]; output put back in the original order
            p, ip = perm_for(x.shape[1], x.shape[2], x.device)
            return take(o_mix(take(x, p, 2), *args, **kw), ip, 2)
        if ssa:
            mod.forward = mix
        else:
            blk.mix = mix
    elif variant == 'full':
        def tokens(x):
            t = o_tok(x)                                          # [T, B', N, P] (Spikformer-style: (patched, neo_in))
            pt = t[0] if ssa else t
            p, _ = perm_for(pt.shape[1], pt.shape[2], pt.device)
            return (take(pt, p, 2), t[1]) if ssa else take(pt, p, 2)
        if ssa:
            inner._tokens_mc = tokens
        else:
            inner.tokens = tokens
    elif variant == 'head':
        def features(z):
            f = o_feat(z)                                         # [B', N, D]
            p, _ = perm_for(f.shape[0], f.shape[1], f.device)
            return torch.gather(f, 1, p.unsqueeze(-1).expand_as(f))
        model.features = features
    se = ae = cnt = 0.
    try:
        with torch.no_grad():
            for bi, (x, y, _, _) in enumerate(dl):
                state['batch'] = bi
                x = x.float().to(dev); y = y.float().to(dev)[:, -H:, :]
                d = (model(x) - y).double()
                se += float((d ** 2).sum()); ae += float(d.abs().sum()); cnt += d.numel()
                functional.reset_net(model)
    finally:
        blk.__dict__.pop('mix', None)
        mod.__dict__.pop('forward', None) if ssa else None
        inner.__dict__.pop('tokens', None)
        inner.__dict__.pop('_tokens_mc', None)
        model.__dict__.pop('features', None)
    return se / cnt, ae / cnt


res = []
for r in sorted(rows, key=lambda r: (r['ds'], int(r['pl']), r['seed'])):
    cfg = torch.load(os.path.join(r['dir'], 'model_state', 'config.pt'), map_location='cpu')
    args = argparse.Namespace(**cfg); args.device = dev
    model = Forecaster(LOAD_MODEL[args.model](args, True), args.embed_dim, args.pred_len, bias=args.bias,
                       head_kind=getattr(args, 'fc_head', 'flat'))
    model.load_state_dict(torch.load(os.path.join(r['dir'], 'model_state', 'checkpoint.pth'), map_location='cpu'))
    model = model.to(dev).eval(); model.train_mode = 'testing'
    _, dl = data_provider(data_args(args, args), 'test')
    mse0, mae0 = evaluate(model, dl, args.pred_len, 'none')
    if not (math.isfinite(mse0) and abs(mse0 - float(r['mse'])) <= 1e-5 * float(r['mse'])):
        sys.exit(f'STOP: {r["ds"]} H{r["pl"]} seed {r["seed"]}: recomputed MSE {mse0} != logged {r["mse"]}')
    if not res:                                                   # wrapper check on the first run
        state['identity'] = True
        for var in ('mixer', 'head', 'full'):
            mi, _ = evaluate(model, dl, args.pred_len, var)
            if mi != mse0:
                sys.exit(f'STOP: identity permutation through {var} gives {mi} != {mse0}')
        state['identity'] = False
        print('identity-permutation check passed (mixer, head, full give the unshuffled MSE exactly)', flush=True)
    out = dict(ds=r['ds'], pl=r['pl'], seed=r['seed'], tag=r['tag'], fc_head=getattr(args, 'fc_head', 'flat'), mse=mse0, mae=mae0)
    for var in ('mixer', 'head', 'full'):
        ms, ma = [], []
        for ps in (0, 1, 2):
            state['pseed'] = ps
            m1, m2 = evaluate(model, dl, args.pred_len, var)
            ms.append(m1); ma.append(m2)
        out[var] = dict(mse=sum(ms) / 3, mae=sum(ma) / 3, d_mse_pct=100 * (sum(ms) / 3 - mse0) / mse0, d_mae_pct=100 * (sum(ma) / 3 - mae0) / mae0,
                        mse_by_seed=ms)
    res.append(out)
    print(f'{r["tag"]} {r["ds"]} H{r["pl"]} seed {r["seed"]}: MSE {mse0:.6f} (logged {float(r["mse"]):.6f}) | ' +
          ' | '.join(f'{v} {out[v]["d_mse_pct"]:+.2f} % MSE, {out[v]["d_mae_pct"]:+.2f} % MAE' for v in ('mixer', 'head', 'full')), flush=True)
    del model
json.dump(dict(suite=a.suite, tags=TAGS, runs=res), open(a.out, 'w'), indent=1)
print('done', len(res))
