"""MODI 2026-12-11 (user request 12-11 item 5 "과거 내용 vs. 위치 신호 실험을 진행하자"; pre-registered in docs/MODI_PROJECT_LOG.md):
test-time decomposition of what the trained pop LIF (나) model takes from its Neocortex memory -- the content of the sample's own
past tokens, or a position signal (how many tokens have passed; the neurons start at 0 and charge up). No training.

Models (weights = the tested ones):
  base  pop LIF (나) rd_pop_lif_memd       MIT-BIH flif-v1-mitbih-rd (patch 32 / stride 16, 11 tokens), seeds 42 / 7 / 2026
                                          ETT flif-v1-ett-hdrop0.1 (input 96, H720, recipe), ETTh1 / ETTh2 / ETTm1 / ETTm2 x 3 seeds
  fill  the same with first-token fill    flif-v1-mitbih-fill / flif-v1-ett-fill (rd_pop_lif_memd_fill, this batch)
Variants of the Neocortex output (= the query source; everything else unchanged), whole test set:
  base      unchanged
  memoff    every token alone (1-step sequence; the existing test-time memory-off)
  swap      the output at token t computed from [donor tokens 0..t-1, own tokens t..N-1] (one full-length Neocortex run per t, its
            output at t; the run is causal, so tokens after t do not enter, and the kernel shapes stay those of the base run): the
            same number of past steps, the past content of another sample. Donor j fixed per test sample and draw (one global mapping
            over the whole test set, independent of batching, the same for every seed and model): MIT-BIH j != i; ETT the same channel
            of window j with |i - j| >= seq_len + pred_len (the donor input overlaps neither the recipient's input nor its forecast
            target). The donor tokens are formed exactly as the model forms its own (ETT: the donor window normalised by its own
            mean / std, then patched; the recipient's hippocampus input and output de-normalisation stay its own). 3 draws
            (seeds 0 / 1 / 2), mean; per-draw values reported. Codex plan review 2026-12-11: a swap drop measures the sensitivity to
            the sample-specific history (it also breaks the continuity of the half-overlapping patches), not a pure causal share.
  pos       memoff output + (mu_t^base - mu_t^memoff), added to the Neocortex output (the reset-before membrane, before q_bn);
            mu_t = mean output at token position t over a training-set sample (MIT-BIH 8192 training beats; ETT 2048 training
            windows x all channels, channels pooled): the average position profile put back, without any past content. It also
            carries the average per-position input profile (mean beat shape, padding), so its share is a recovery ratio, not a
            causal position share.
  selfswap  swap with donor index = the sample itself, through the same donor path (check: the donor tokens equal the model's own
            tokens bitwise, and the result equals base)
  fill model: memoff runs every token as a 1-step sequence whose branches start at that token's own input current (the fill rule
            applied to the 1-step sequence); swap starts the branches at the donor's token 0.
Per run: d_x = base metric loss of variant x (MIT-BIH: macro-F1 drop in %p; ETT: MSE rise in %), share_pos = (d_memoff - d_pos) /
d_memoff = (E_memoff - E_pos) / (E_memoff - E_base) with E = 1 - F1 or MSE (undefined, never forced, when d_memoff < 0.5 %p /
1 %), share_content = d_swap / d_memoff (report); absolute recovery d_memoff - d_pos reported.
Position decodability (report): ridge one-hot classifier of the token index from the Neocortex output (fit on the training sample,
scored on a test sample), base / memoff / the current raw token; chance 1 / N.
Readings (pre-registered; base and fill separately):
  R1 past content used: MIT-BIH mean d_swap >= 0.5 %p and d_swap > 0 in >= 2 / 3; ETT mean d_swap >= 1 % and > 0 in >= 8 / 12
  R2 the position profile carries a large share: mean share_pos >= 0.5 and share_pos >= 0.5 in >= 2 / 3 (MIT-BIH) / 8 / 12 (ETT)
All linear algebra in torch float64 (numpy MKL crashes next to a CUDA model, 2026-12-11).
usage (classification folder): python cvp_eval.py --task mb|ett --model base|fill [--shard i --nshard n] | --summarize | --smoke
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.append(os.path.join(HERE, '..', 'forecasting'))
import order_eval_rand as OR  # noqa: E402
import order_eval_ordctl as OC  # noqa: E402
from spikingjelly.clock_driven import functional  # noqa: E402

RES = os.path.join(HERE, 'results')
FC = os.path.join(HERE, '..', 'forecasting', 'results')
SEEDS = (42, 7, 2026)
DSETS = ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2')
SUITES = {('mb', 'base'): (RES, 'flif-v1-mitbih-rd', 'rd_pop_lif_memd'), ('mb', 'fill'): (RES, 'flif-v1-mitbih-fill', 'rd_pop_lif_memd_fill'),
          ('ett', 'base'): (FC, 'flif-v1-ett-hdrop0.1', 'rd_pop_lif_memd'), ('ett', 'fill'): (FC, 'flif-v1-ett-fill', 'rd_pop_lif_memd_fill')}
OUTD = {'mb': os.path.join(RES, 'flif-v1-mitbih-cvp'), 'ett': os.path.join(FC, 'flif-v1-ett-cvp')}
NDRAW = 3
EXPECT_SHA = {('mb', 'base'): 'ebcf18399', ('ett', 'base'): '1bc86ed99'}   # training sha of the stored base suites (Codex 12-11)
NFIT_MB, NTEST_MB, NFIT_ETT, NTEST_ETT = 8192, 4096, 2048, 1024
BATCH = {'mb': 512, 'ett': 64}
TOL_SELF = {'mb': 1e-6, 'ett': 1e-5}    # selfswap = base: |F1 difference| (MIT-BIH) / relative MSE difference (ETT)
MIN_TOTAL = {'mb': 0.5, 'ett': 1.0}     # share_pos defined only when d_memoff reaches this
DEV = 'cuda'
try:
    import subprocess as _sp
    EVAL_SHA = _sp.run(['git', '-C', HERE, 'rev-parse', '--short=9', 'HEAD'], capture_output=True, text=True).stdout.strip() or 'unknown'
except Exception:  # noqa: BLE001
    EVAL_SHA = 'unknown'


def kv(ln):
    return dict(t.split('=', 1) for t in ln.split()[1:] if '=' in t)


def runs(task, model):
    """[(key, RESULT dict)] in a fixed order; exactly one row per key, fail-closed."""
    root, suite, cond = SUITES[(task, model)]
    got = {}
    for ln in open(os.path.join(root, suite, 'raw.txt')):
        if ln.startswith('SKIP'):
            raise RuntimeError(f'{suite}: SKIP line {ln.strip()[:80]}')
        if not ln.startswith('RESULT'):
            continue
        d = kv(ln)
        if d['cond'] != cond:
            continue
        if task == 'mb':
            if (d.get('lr') != '0.01' or d.get('val') != '0' or d.get('pe') != '0' or d.get('wdx') != '1' or d.get('epochs_run') != '30'
                    or any(k in d for k in ('patch', 'stride', 'hwd', 'hdrop', 'taulr', 'bs', 'wu', 'pt', 'kdw'))):
                raise RuntimeError(f'{suite} {cond}: unexpected row {d.get("seed")}')
            k = (int(d['seed']),)
        else:
            OC.recipe_row(d, f'{suite} {d.get("ds")} {d.get("seed")}')
            if d.get('pl') != '720' or 'kdw' in d:
                raise RuntimeError(f'{suite}: unexpected row {d.get("ds")} {d.get("pl")}')
            k = (d['ds'], int(d['seed']))
        if k in got:
            raise RuntimeError(f'{suite} {cond}: duplicate {k}')
        got[k] = d
    want = [(s,) for s in SEEDS] if task == 'mb' else [(ds, s) for ds in DSETS for s in SEEDS]
    if sorted(got) != sorted(want):
        raise RuntimeError(f'{suite} {cond}: keys {sorted(got)}')
    shas = {d['sha'] for d in got.values()}
    if len(shas) != 1 or ((task, model) in EXPECT_SHA and shas != {EXPECT_SHA[(task, model)]}):
        raise RuntimeError(f'{suite} {cond}: training sha {sorted(shas)}')
    return [(k, got[k]) for k in want]


# ------------------------------------------------------------------------------------------------------------------ data
def test_arrays(task, m, a):
    """(X, Y) torch float32 on the CPU for the whole test set, in loader order."""
    dl = OR.loader(task, a)
    if task == 'mb':
        X = torch.as_tensor(np.asarray(dl.dataset.x, dtype=np.float32))
        Y = torch.as_tensor(np.asarray(dl.dataset.y)).long().reshape(-1)
        return X, Y
    xs, ys = [], []
    for x, y, _, _ in dl:
        xs.append(x.float()); ys.append(y.float()[:, -a.pred_len:, :])
    return torch.cat(xs), torch.cat(ys)


def train_sample(task, a, n):
    if task == 'mb':
        import probe_mb as PM
        Xtr = PM.beats(a, 'train')
        idx = np.sort(np.random.default_rng(0).choice(len(Xtr), min(n, len(Xtr)), replace=False))
        return torch.as_tensor(Xtr[idx])
    from train_forecast import data_args
    from data_provider.data_factory import data_provider
    ds = data_provider(data_args(a, a), 'train')[0]
    idx = np.sort(np.random.default_rng(0).choice(len(ds), min(n, len(ds)), replace=False))
    return torch.stack([torch.as_tensor(np.asarray(ds[int(i)][0]), dtype=torch.float32) for i in idx])


def neo_tokens(task, body, x):
    """the Neocortex input tokens [N, B', 1, P] of a batch x, as the model forms them (ETT: per-window normalisation of
    Forecaster.forward, channels folded into the batch in the same order)."""
    if task == 'mb':
        return body._tokens_mc(x.unsqueeze(1) if x.dim() == 2 else x)[1]
    B, L, C = x.shape
    z = x - x.mean(1, keepdim=True)
    z = z / torch.sqrt(torch.var(z, dim=1, keepdim=True, unbiased=False) + 1e-5)
    return body._tokens_mc(z.permute(0, 2, 1).reshape(B * C, 1, L))[1]


def donors(task, n, r, gap=None):
    """one donor index per test sample for draw r (global, fixed): MIT-BIH j != i; ETT |i - j| >= gap (= seq_len + pred_len)."""
    rng = np.random.default_rng(int(r))
    j = rng.integers(0, n, size=n)
    for _ in range(1000):
        bad = np.where((j == np.arange(n)) if task == 'mb' else (np.abs(j - np.arange(n)) < int(gap)))[0]
        if bad.size == 0:
            return torch.as_tensor(j)
        j[bad] = rng.integers(0, n, size=bad.size)
    raise RuntimeError('donor draw did not converge')


# ------------------------------------------------------------------------------------------------------------- variants
class Variant:
    """patches body.neo_forward for one variant; ctx['donor'] = the donor tokens of the current batch (swap)."""
    def __init__(self, body, kind, delta=None):
        self.body, self.kind, self.delta, self.ctx, self.calls = body, kind, delta, {}, 0
        self.nsum, self.ncnt = 0., 0                                  # mean L2 norm of the Neocortex output per token (report)

    def __enter__(self):
        b, orig = self.body, type(self.body).neo_forward.__get__(self.body)
        self.keep = bool(getattr(b, 'neo_memoryless', False))
        if self.kind in ('memoff', 'pos'):
            b.neo_memoryless = True

        def nf(neo_in, org_seq=None):
            self.calls += 1
            if self.kind in ('swap', 'selfswap'):
                dn = self.ctx['donor']
                if dn.shape != neo_in.shape:
                    raise RuntimeError(f'donor tokens {tuple(dn.shape)} vs {tuple(neo_in.shape)}')
                if self.kind == 'selfswap' and not torch.equal(dn, neo_in):
                    raise RuntimeError('selfswap: the donor path does not reproduce the model tokens bitwise')
                outs = []
                for t in range(neo_in.shape[0]):                     # full length: [donor 0..t-1, own t..N-1], output at t
                    outs.append(orig(torch.cat([dn[:t], neo_in[t:]], 0), org_seq)[1][t:t + 1])
                o = torch.cat(outs, 0)
                self.nsum += float(o.double().norm(dim=-1).sum()); self.ncnt += o[..., 0].numel()
                return None, o
            e, o = orig(neo_in, org_seq)
            if self.kind == 'pos':
                o = o + self.delta.to(o.dtype).view(o.shape[0], 1, 1, -1)
            self.nsum += float(o.double().norm(dim=-1).sum()); self.ncnt += o[..., 0].numel()
            return e, o
        b.neo_forward = nf
        return self

    def __exit__(self, *exc):
        self.body.__dict__.pop('neo_forward', None)
        self.body.neo_memoryless = self.keep
        return False


@torch.no_grad()
def evaluate(task, m, body, a, X, Y, var=None, donor=None):
    """MIT-BIH: (macro-F1, predictions); ETT: (mse, mae). var = an entered Variant or None; donor = donor index per sample (swap)."""
    functional.reset_net(m)
    bs = BATCH[task]
    if task == 'mb':
        from torcheval.metrics import MulticlassF1Score
        from utils import get_pred
        f1 = MulticlassF1Score(num_classes=a.num_classes, average='macro').to(DEV)
        preds = []
    se = ae = 0.
    cnt = 0
    for s in range(0, len(X), bs):
        x = X[s:s + bs].to(DEV)
        if donor is not None:                                         # swap / selfswap: the donor tokens through the same path
            var.ctx['donor'] = neo_tokens(task, body, X[donor[s:s + bs]].to(DEV))
        o = m(x)
        o = o[0] if isinstance(o, tuple) else o
        functional.reset_net(m)
        if task == 'mb':
            p = get_pred(o)
            f1.update(p, Y[s:s + bs].to(DEV)); preds.append(p.cpu())
        else:
            dd = (o - Y[s:s + bs].to(DEV)).double()
            se += float((dd ** 2).sum()); ae += float(dd.abs().sum()); cnt += dd.numel()
    if var is not None:
        var.ctx.pop('donor', None)
    if task == 'mb':
        return f1.compute().item(), torch.cat(preds)
    return se / cnt, ae / cnt


@torch.no_grad()
def outputs(task, m, body, X, memoff=False):
    """Neocortex outputs [S', N, D] (float64) and their input tokens [S', N, P] for the inputs X (S' = S x channels for ETT)."""
    cap = []
    orig = type(body).neo_forward.__get__(body)
    keep = bool(getattr(body, 'neo_memoryless', False))

    def nf(neo_in, org_seq=None):
        e, o = orig(neo_in, org_seq)
        cap.append((neo_in[:, :, 0].double(), o[:, :, 0].double()))
        return e, o
    body.neo_forward = nf
    body.neo_memoryless = bool(memoff)
    try:
        functional.reset_net(m)
        for s in range(0, len(X), BATCH[task]):
            m(X[s:s + BATCH[task]].to(DEV))
            functional.reset_net(m)
    finally:
        body.__dict__.pop('neo_forward', None)
        body.neo_memoryless = keep
    tok = torch.cat([c[0] for c in cap], 1).transpose(0, 1).contiguous()
    out = torch.cat([c[1] for c in cap], 1).transpose(0, 1).contiguous()
    return tok, out


def per_class(pred, Y, k):
    """per-class F1 (report) from predictions and labels."""
    out = []
    for c in range(int(k)):
        tp = int(((pred == c) & (Y == c)).sum()); fp = int(((pred == c) & (Y != c)).sum()); fn = int(((pred != c) & (Y == c)).sum())
        out.append(2 * tp / max(2 * tp + fp + fn, 1))
    return out


def pos_accuracy(Ff, Ft):
    """ridge one-hot classifier of the token index (recipe of probe_recall.r2_probe: standardised features, constant -> 0,
    lambda = 1e-2 x n_fit, centred target); Ff [S, N, D] fit, Ft [S', N, D] test -> accuracy."""
    S, N, D = Ff.shape
    Xf, Xt = Ff.reshape(-1, D), Ft.reshape(-1, D)
    mu, sd = Xf.mean(0), Xf.std(0)
    sd = torch.where(sd > 1e-12, sd, torch.ones_like(sd))
    Zf, Zt = (Xf - mu) / sd, (Xt - mu) / sd
    Zf[:, Xf.std(0) <= 1e-12] = 0.; Zt[:, Xf.std(0) <= 1e-12] = 0.
    yf = torch.arange(N, device=Ff.device).repeat(S)
    yt = torch.arange(N, device=Ff.device).repeat(Ft.shape[0])
    Yf = torch.nn.functional.one_hot(yf, N).double()
    ym = Yf.mean(0)
    A = Zf.T @ Zf + 1e-2 * Zf.shape[0] * torch.eye(D, dtype=Zf.dtype, device=Zf.device)
    W = torch.linalg.solve(A, Zf.T @ (Yf - ym))
    pred = (Zt @ W + ym).argmax(1)
    return float((pred == yt).double().mean())


# ------------------------------------------------------------------------------------------------------------------- run
def build(task, d):
    if task == 'mb':
        m, body, a = OR.build('mb', d['dir'])
    else:
        m, body, a = OC.build(d['dir'])
        body = m.inner
    for k, v in (('neo_neuron', 'pop_lif'), ('neo_readout', 'memd'), ('neo_res', 'ms')):
        if getattr(a, k, None) != v:
            raise RuntimeError(f'{d["dir"]}: {k} = {getattr(a, k, None)}')
    if getattr(body, 'neo_memoryless', False) or getattr(body, 'neo_shuffle', None) is not None or int(getattr(a, 'ssa_pe', 1)) != 0:
        raise RuntimeError(f'{d["dir"]}: not the memory model')
    return m, body, a


def one_run(task, model, key, d):
    t0 = time.time()
    m, body, a = build(task, d)
    if (getattr(a, 'neo_init', 'zero') == 'first') != (model == 'fill'):
        raise RuntimeError(f'{key}: neo_init {getattr(a, "neo_init", None)} for model {model}')
    X, Y = test_arrays(task, m, a)
    n = len(X)
    if task == 'mb':
        f0, p0 = evaluate(task, m, body, a, X, Y)
        if abs(f0 - float(d['f1'])) > 1e-6:
            raise RuntimeError(f'{key}: base f1 {f0} != logged {d["f1"]}')
        base, loss = f0, (lambda v: 100. * (f0 - v[0]))
    else:
        mse0, mae0 = evaluate(task, m, body, a, X, Y)
        if abs(mse0 - float(d['mse'])) > 2e-6 or abs(mae0 - float(d['mae'])) > 2e-6:
            raise RuntimeError(f'{key}: base mse {mse0:.6f} / mae {mae0:.6f} != logged {d["mse"]} / {d["mae"]}')
        base, loss = mse0, (lambda v: 100. * (v[0] / mse0 - 1.))
    row = dict(task=task, model=model, key=list(key), ckpt_sha=d['sha'], eval_sha=EVAL_SHA, n_test=n, base=base,
               base_mae=(None if task == 'mb' else mae0))
    gap = None if task == 'mb' else int(a.seq_len) + int(a.pred_len)
    row['donor_gap'] = gap
    norms = {}
    with Variant(body, 'none') as v:
        evaluate(task, m, body, a, X, Y, v)
    norms['base'] = v.nsum / max(v.ncnt, 1)
    if task == 'mb':
        row['f1_class'] = dict(base=per_class(p0, Y, a.num_classes))
    with Variant(body, 'selfswap') as v:
        vs = evaluate(task, m, body, a, X, Y, v, donor=torch.arange(n))
    dev = abs(vs[0] - base) if task == 'mb' else abs(vs[0] / base - 1.)
    if v.calls == 0 or dev > TOL_SELF[task]:
        raise RuntimeError(f'{key}: selfswap {vs[0]} vs base {base} (deviation {dev:.2e}, {v.calls} calls)')
    row['selfswap_dev'] = dev
    with Variant(body, 'memoff') as v:
        vm = evaluate(task, m, body, a, X, Y, v)
    row['memoff'] = vm[0]; row['d_memoff'] = loss(vm); norms['memoff'] = v.nsum / max(v.ncnt, 1)
    if task == 'mb':
        row['f1_class']['memoff'] = per_class(vm[1], Y, a.num_classes)
    sw = []
    for r in range(NDRAW):
        dn = donors(task, n, r, gap)
        with Variant(body, 'swap') as v:
            vw = evaluate(task, m, body, a, X, Y, v, donor=dn)
        if v.calls == 0:
            raise RuntimeError(f'{key}: swap never called')
        sw.append(dict(draw=r, value=vw[0], d=loss(vw), norm=v.nsum / max(v.ncnt, 1)))
        if task == 'mb':
            row['f1_class'][f'swap{r}'] = per_class(vw[1], Y, a.num_classes)
    row['swap'] = sw
    row['d_swap'] = float(np.mean([s['d'] for s in sw]))
    norms['swap'] = float(np.mean([s['norm'] for s in sw]))
    # mean position profiles on a training sample; position decodability on the training sample (fit) and a test sample (score)
    Xf = train_sample(task, a, NFIT_MB if task == 'mb' else NFIT_ETT)
    ti = torch.as_tensor(np.unique(np.linspace(0, n - 1, min(NTEST_MB if task == 'mb' else NTEST_ETT, n)).round().astype(int)))
    tokf, Ff = outputs(task, m, body, Xf)
    _, Mf = outputs(task, m, body, Xf, memoff=True)
    tokt, Ft = outputs(task, m, body, X[ti])
    _, Mt = outputs(task, m, body, X[ti], memoff=True)
    delta = (Ff.mean(0) - Mf.mean(0)).float()                                      # [N, D]
    with Variant(body, 'pos', delta=delta.to(DEV)) as v:
        vp = evaluate(task, m, body, a, X, Y, v)
    row['pos'] = vp[0]; row['d_pos'] = loss(vp); norms['pos'] = v.nsum / max(v.ncnt, 1)
    row['recovered'] = row['d_memoff'] - row['d_pos']
    row['out_norm'] = norms
    if task == 'mb':
        row['f1_class']['pos'] = per_class(vp[1], Y, a.num_classes)
    row['share_pos'] = (row['d_memoff'] - row['d_pos']) / row['d_memoff'] if row['d_memoff'] >= MIN_TOTAL[task] else None
    row['share_content'] = row['d_swap'] / row['d_memoff'] if row['d_memoff'] >= MIN_TOTAL[task] else None
    row['delta_norm'] = float(delta.norm(dim=1).mean()); row['state_norm'] = float(Ff.mean(0).norm(dim=1).mean())
    row['between_pos_share'] = float(((Ff.mean(0) - Ff.mean((0, 1))) ** 2).sum() / ((Ff - Ff.mean((0, 1))) ** 2).sum(-1).mean(0).sum())
    row['pos_acc'] = dict(base=pos_accuracy(Ff, Ft), memoff=pos_accuracy(Mf, Mt), token=pos_accuracy(tokf, tokt), chance=1. / Ff.shape[1])
    for k in ('base', 'memoff', 'pos', 'd_memoff', 'd_pos', 'd_swap'):
        if not np.isfinite(row[k]):
            raise RuntimeError(f'{key}: {k} not finite')
    vb = evaluate(task, m, body, a, X, Y)
    if vb[0] != base:
        raise RuntimeError(f'{key}: base not restored ({vb[0]} vs {base})')
    row['time_s'] = round(time.time() - t0, 1)
    del m, body
    torch.cuda.empty_cache()
    return row


# -------------------------------------------------------------------------------------------------------------- readings
def rule(xs, thr, need):
    """mean >= thr and > 0 in >= need (fail-closed on None / NaN)."""
    if any(x is None or not np.isfinite(x) for x in xs):
        return False
    return float(np.mean(xs)) >= thr and sum(x > 0 for x in xs) >= need


def rule_share(xs, need):
    if any(x is None or not np.isfinite(x) for x in xs):
        ok = [x for x in xs if x is not None and np.isfinite(x)]
        return False if len(ok) < need else (float(np.mean(ok)) >= 0.5 and sum(x >= 0.5 for x in ok) >= need)
    return float(np.mean(xs)) >= 0.5 and sum(x >= 0.5 for x in xs) >= need


def readings(task, rows):
    need = 2 if task == 'mb' else 8
    thr = 0.5 if task == 'mb' else 1.0
    ds_ = [r['d_swap'] for r in rows]
    sh = [r['share_pos'] for r in rows]
    return dict(n=len(rows), R1_content=rule(ds_, thr, need), R2_position=rule_share(sh, need),
                mean_d_swap=float(np.mean(ds_)), n_pos_swap=int(sum(x > 0 for x in ds_)),
                mean_d_memoff=float(np.mean([r['d_memoff'] for r in rows])), mean_d_pos=float(np.mean([r['d_pos'] for r in rows])),
                mean_share_pos=(None if any(x is None for x in sh) else float(np.mean(sh))),
                n_share_ge_half=int(sum(x is not None and x >= 0.5 for x in sh)), n_share_defined=int(sum(x is not None for x in sh)))


NULLABLE = ('base_mae', 'donor_gap', 'share_pos', 'share_content')   # None by design (MIT-BIH has no MAE / donor gap; share undefined)
REQUIRED = ('task', 'model', 'key', 'ckpt_sha', 'eval_sha', 'n_test', 'base', 'memoff', 'd_memoff', 'swap', 'd_swap', 'pos', 'd_pos',
            'recovered', 'selfswap_dev', 'out_norm', 'pos_acc')


def check_row(task, model, r, sha):
    """Codex implementation audit 2026-12-11 (P2): a stored row is used (summary, resume) only if it is this task / model, from the
    checkpoint's training sha, evaluated by the current code (eval sha = HEAD), complete and finite; otherwise stop (no mixing)."""
    bad = []
    if r.get('task') != task or r.get('model') != model:
        bad.append(f'task/model {r.get("task")}/{r.get("model")}')
    if r.get('ckpt_sha') != sha:
        bad.append(f'ckpt_sha {r.get("ckpt_sha")} != {sha}')
    if r.get('eval_sha') != EVAL_SHA:
        bad.append(f'eval_sha {r.get("eval_sha")} != {EVAL_SHA}')
    bad += [f'missing {k}' for k in REQUIRED if k not in r]

    def walk(x, path):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, f'{path}.{k}')
        elif isinstance(x, list):
            for i, v in enumerate(x):
                walk(v, f'{path}[{i}]')
        elif x is None:
            if path.lstrip('.') not in NULLABLE:
                bad.append(f'None at {path}')
        elif isinstance(x, float) and not np.isfinite(x):
            bad.append(f'non-finite at {path}')
    walk(r, '')
    if bad:
        raise RuntimeError(f'{task} {model} {r.get("key")}: bad row ({"; ".join(bad[:5])})')


def load_rows(task, model):
    rows = []
    for f in sorted(os.listdir(OUTD[task])):
        if f.startswith(f'{model}-shard') and f.endswith('.jsonl'):
            rows += [json.loads(ln) for ln in open(os.path.join(OUTD[task], f)) if ln.strip()]
    rl = runs(task, model)
    sha = {tuple(k): d['sha'] for k, d in rl}
    for r in rows:
        if tuple(r.get('key', ())) not in sha:
            raise RuntimeError(f'{task} {model}: unexpected key {r.get("key")}')
        check_row(task, model, r, sha[tuple(r['key'])])
    want = [list(k) for k, _ in rl]
    got = [r['key'] for r in rows]
    if sorted(map(tuple, got)) != sorted(map(tuple, want)) or len(got) != len(want):
        raise RuntimeError(f'{task} {model}: rows {got} vs {want}')
    order = {tuple(k): i for i, k in enumerate(want)}
    return sorted(rows, key=lambda r: order[tuple(r['key'])])


def summarize(task):
    out, lines = {}, [f'# cvp ({task}): past content vs position signal, test time only\n']
    for model in ('base', 'fill'):
        try:
            rows = load_rows(task, model)
        except (FileNotFoundError, RuntimeError) as e:
            out[model] = dict(error=str(e)); lines.append(f'{model}: not available ({e})\n'); continue
        rd = readings(task, rows)
        out[model] = dict(readings=rd, rows=rows)
        unit = '%p F1 drop' if task == 'mb' else '% MSE rise'
        lines.append(f'## {model}\n')
        lines.append(f'| run | base | d_memoff ({unit}) | d_swap (draw min..max) | d_pos | recovered | share_pos | share_content | '
                     f'output norm base / memoff / swap / pos | pos acc base / memoff / token (chance) |')
        lines.append('|---|---|---|---|---|---|---|---|---|---|')
        for r in rows:
            f = lambda x: 'n/a' if x is None else f'{x:.3f}'
            pa, nm = r['pos_acc'], r['out_norm']
            dr = [w['d'] for w in r['swap']]
            lines.append(f"| {' '.join(map(str, r['key']))} | {r['base']:.6f} | {r['d_memoff']:.3f} | {r['d_swap']:.3f} ({min(dr):.3f}..{max(dr):.3f}) | "
                         f"{r['d_pos']:.3f} | {r['recovered']:.3f} | {f(r['share_pos'])} | {f(r['share_content'])} | "
                         f"{nm['base']:.2f} / {nm['memoff']:.2f} / {nm['swap']:.2f} / {nm['pos']:.2f} | "
                         f"{pa['base']:.3f} / {pa['memoff']:.3f} / {pa['token']:.3f} ({pa['chance']:.3f}) |")
        lines.append(f"\nreadings: {json.dumps(rd)}\n")
    os.makedirs(OUTD[task], exist_ok=True)
    stem = os.path.join(os.path.dirname(OUTD[task]), os.path.basename(OUTD[task]))
    json.dump(out, open(stem + '.json', 'w'), indent=1)
    open(stem + '.md', 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    if any('error' in v for v in out.values()):                        # fail-closed for the driver: every model must be complete
        raise SystemExit(f'cvp {task}: incomplete ({[k for k, v in out.items() if "error" in v]})')


def shard_main(task, model, shard, nshard, outd=None):
    outd = outd or OUTD[task]
    os.makedirs(outd, exist_ok=True)
    todo = runs(task, model)[shard::nshard]
    path = os.path.join(outd, f'{model}-shard{shard}of{nshard}.jsonl')
    done = set()
    if os.path.exists(path):                                           # resume: every stored row must pass check_row, else stop
        sha = {tuple(k): d['sha'] for k, d in todo}
        for ln in open(path):
            if ln.strip():
                r = json.loads(ln)
                if tuple(r.get('key', ())) not in sha or tuple(r['key']) in done:
                    raise RuntimeError(f'{path}: unexpected or duplicate key {r.get("key")}')
                check_row(task, model, r, sha[tuple(r['key'])])
                done.add(tuple(r['key']))
    for key, d in todo:
        if tuple(key) in done:
            continue
        row = one_run(task, model, key, d)
        with open(path, 'a') as f:
            f.write(json.dumps(row) + '\n')
        print(f"{task} {model} {key}: base {row['base']:.6f} d_memoff {row['d_memoff']:.3f} d_swap {row['d_swap']:.3f} "
              f"d_pos {row['d_pos']:.3f} share_pos {row['share_pos']} ({row['time_s']} s)", flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', choices=['mb', 'ett'])
    ap.add_argument('--model', choices=['base', 'fill'], default='base')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshard', type=int, default=1)
    ap.add_argument('--summarize', action='store_true')
    ap.add_argument('--smoke', action='store_true', help='first run of --task / --model into a scratch folder')
    ap.add_argument('--outd', default=None)
    g = ap.parse_args()
    if g.summarize:
        summarize(g.task)
    elif g.smoke:
        key, d = runs(g.task, g.model)[0]
        row = one_run(g.task, g.model, key, d)
        print(json.dumps(row, indent=1))
    else:
        shard_main(g.task, g.model, g.shard, g.nshard, g.outd)
