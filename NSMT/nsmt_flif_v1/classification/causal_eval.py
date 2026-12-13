"""MODI 2026-12-13 (user request 12-12 item 4: can we claim that, in the Neocortex output, the present token stands in a causal relation
to past tokens?; design = Codex design audit B, 'representative experiment'; implementation after Codex implementation audit E;
pre-registered in docs/MODI_PROJECT_LOG.md). No training. The claim tested is model-internal: an intervention on a past token changes
the later Neocortex representation and, through the later queries only, the prediction (not a physical / physiological cause).

A local raw-segment intervention, re-patched, sent to the Neocortex only (the hippocampus input, and for ETT the window normalisation
statistics, are the recipient's own), then:
  R  representation: change of the Neocortex output memd (the query source) at every token position, in particular after the last
     token r = max S that the changed raw segment touches (S = the directly changed tokens, checked bitwise on every sample) ->
     'carried' change. Controls: no-op (x' = x: zero, bitwise), test-time memory off (every token alone: zero after r, a gate), the
     untrained network of the same seed (BatchNorm statistics re-estimated; MIT-BIH; absolute changes and spreads stored for both),
     and the influence matrix of single Neocortex-token interventions M[s][t] (row = replaced source token s, column = target
     position t; path check: every entry with t < s is exactly 0).
  P  prediction, query interface (Codex B): the intervened Neocortex runs to the end; then only its outputs are passed as queries to
     the original hippocampus, conditions: source queries only (positions S) / later queries only (positions > r) / all; plus the
     other-sample change control (Codex E: not size-matched): later positions get the change that another sample's history produced
     under the same intervention (donor drawn with replacement); both changes are also measured in the query space (after the eval
     BatchNorm). Additivity of logit changes (source + later = all) reported, not assumed.
Interventions (raw units, one segment per source): MIT-BIH segment k = samples [16k, 16k + 16) (patch 32 / stride 16: S = {k-1, k},
r = k), k = 1..7; ETT segment k = steps [4k, 4k + 4) of the 96-step window (patch 8 / stride 4: S = {k-1, k}, r = k), k = 4, 8, 12,
16, 20. Families: MIT-BIH bump A = 0.1 / 0.3 / 1.0 (+ A sigma sign_i sin^2 window over the segment, sigma = the std of the fit beats,
sign_i fixed per sample) and donor (crossfade to another beat's segment with the same window); ETT bump A = 0.3 / 1.0 (sigma = 1 in
normalised units, sign per window and channel). Primary family: bump A = 0.3.
Samples: MIT-BIH the evenly spaced 4096 test beats of cvp_eval (fit beats only for sigma and BatchNorm re-estimation); ETT the evenly
spaced 1024 test windows x channels. The loaded config must carry the key's seed (and dataset) and reproduce the RESULT metric on the
whole test set. One cuDNN policy for the whole process (deterministic, no benchmark).
Readings (pre-registered; MIT-BIH, base model, 3 seeds, primary family):
  K1 carried representation change: mean over k of carried(k) = mean_{t > r} d_t / s_t >= 0.05 in 3 / 3 seeds (d_t = mean_i ||memd'_it
     - memd_it||, s_t = the within-position spread sqrt(mean_i ||memd_it - mean_i memd_it||^2)), with the memory-off gate -> 'shown'.
  K2 later-query path, minimal existence criterion: later-only mean ||z' - z|| / logit spread >= 0.01 and at least one prediction
     changed (summed over sources), 3 / 3 seeds -> 'shown' (z = logits; spread = sqrt(mean_i ||z_i - mean z||^2)); flip counts,
     denominators and per-source values reported.
  K3 observed mean direction: later-only mean change of the true-class margin (z_y - max_{c != y} z_c) < 0 in 3 / 3 seeds ->
     'on average the query matching the real history gave the correct class a larger margin than the altered-history query'
     (conditional, not an accuracy gain; per source the beat-level 95 % interval is reported).
  K4 (report): later-only vs the other-sample change control (||dz|| ratio, margin change, query-space change sizes).
  K5 (report): carried, trained vs untrained, with the absolute changes and spreads.
  ETT: the same quantities, numbers only.
usage (classification folder): python causal_eval.py --task mb|ett [--shard i --nshard n] | --summarize --task mb|ett | --smoke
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
import cvp_eval as C  # noqa: E402
from spikingjelly.clock_driven import functional  # noqa: E402

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':16:8')            # as config.set_random_seed (probe_mb.build_init calls it)
torch.backends.cudnn.deterministic = True                            # Codex E P3: one backend policy for every key of a process
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.enabled = True
BACKEND = dict(cudnn_deterministic=True, cudnn_benchmark=False, deterministic_algorithms=bool(torch.are_deterministic_algorithms_enabled()))

DEV = C.DEV
OUTD = {'mb': os.path.join(C.RES, 'flif-v1-mitbih-causal'), 'ett': os.path.join(C.FC, 'flif-v1-ett-causal')}
SRC = {'mb': (1, 2, 3, 4, 5, 6, 7), 'ett': (4, 8, 12, 16, 20)}
SEG = {'mb': 16, 'ett': 4}                                 # segment length = stride
FAM = {'mb': (('bump', 0.1), ('bump', 0.3), ('bump', 1.0), ('donor', 1.0)), 'ett': (('bump', 0.3), ('bump', 1.0))}
PRIMARY = ('bump', 0.3)
SHA = {'mb': 'ebcf18399', 'ett': '1bc86ed99'}
NTOK = {'mb': 11, 'ett': 24}
NSAMP = {'mb': C.NTEST_MB, 'ett': C.NTEST_ETT}
PKEYS = {'mb': {'dz', 'dz_rel', 'flip', 'n_flip', 'n', 'dmargin', 'dmargin_se', 'dce', 'df1'},
         'ett': {'dz', 'dz_rel', 'dmse_pct', 'dmae_pct', 'n'}}
SKEYS = {'S', 'r', 'd', 'd_rel', 'carried', 'at_S', 'memoff_at_S', 'memoff_after', 'tok_change', 'raw_change', 'no_change_share', 'P'}
PCOND = {'src', 'later', 'all', 'other', 'additivity_rel', 'q_norm_own', 'q_norm_other', 'raw_norm_own', 'raw_norm_other'}


def stop(msg):
    raise RuntimeError(f'STOP: {msg}')


def backend_now():
    return dict(cudnn_deterministic=bool(torch.backends.cudnn.deterministic), cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
                deterministic_algorithms=bool(torch.are_deterministic_algorithms_enabled()))


def fk_of(fam, amp):
    return f'{fam}{amp:g}'


def window(L):
    n = torch.arange(L, dtype=torch.float64)
    return torch.sin(math.pi * (n + 0.5) / L) ** 2


def intervene(task, X, k, fam, amp, sigma, donor):
    """the intervention as an additive change D (float32, shape of X) of the Neocortex's input: MIT-BIH raw beats [n, 187]; ETT the
    normalised window [n, L, C] (normalised with the recipient's own statistics, so no other token moves)."""
    a, L = SEG[task] * k, SEG[task]
    h = window(L).to(torch.float32)
    D = torch.zeros_like(X)
    if task == 'mb':
        if fam == 'bump':
            sg = torch.as_tensor(np.random.default_rng(1).choice([-1., 1.], size=len(X)), dtype=torch.float32)
            D[:, a:a + L] = amp * sigma * sg[:, None] * h[None]
        else:
            D[:, a:a + L] = h[None] * (X[donor, a:a + L] - X[:, a:a + L])
    else:
        sg = torch.as_tensor(np.random.default_rng(1).choice([-1., 1.], size=(len(X), X.shape[2])), dtype=torch.float32)
        D[:, a:a + L, :] = amp * sg[:, None, :] * h[None, :, None]
    return D


def tokens(task, body, Xb, Db=None):
    """Neocortex input tokens [N, B', 1, P] as the model forms them from the model inputs Xb (on DEV), plus the change Db. ETT: the
    normalisation of Forecaster.forward, same operations on the same device, then + Db; channels folded into the batch."""
    if task == 'mb':
        return body._tokens_mc((Xb if Db is None else Xb + Db).unsqueeze(1))[1]
    B, L, Cc = Xb.shape
    z = Xb - Xb.mean(1, keepdim=True).detach()
    z = z / torch.sqrt(torch.var(z, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
    if Db is not None:
        z = z + Db
    return body._tokens_mc(z.permute(0, 2, 1).reshape(B * Cc, 1, L))[1]


class Patch:
    """body.neo_forward patched: 'tok' -> run the Neocortex on ctx['tok'] (captures o); 'given' -> return ctx['o'] as the queries."""
    def __init__(self, body, memoff=False):
        self.body, self.memoff, self.ctx, self.cap = body, memoff, {}, []

    def __enter__(self):
        b, orig = self.body, type(self.body).neo_forward.__get__(self.body)
        self.keep = bool(getattr(b, 'neo_memoryless', False))
        b.neo_memoryless = bool(self.memoff)

        def nf(neo_in, org_seq=None):
            mode = self.ctx.get('mode', 'tok')
            if mode == 'given':
                o = self.ctx['o']
                if o.shape != (neo_in.shape[0], neo_in.shape[1], 1, o.shape[-1]):
                    stop(f'given queries {tuple(o.shape)} vs tokens {tuple(neo_in.shape)}')
                return None, o
            t = self.ctx.get('tok')
            if t is not None:
                if t.shape != neo_in.shape:
                    stop(f'tokens {tuple(t.shape)} vs {tuple(neo_in.shape)}')
                if self.ctx.get('check_same') and not torch.equal(t, neo_in):
                    stop('no-op tokens differ from the model tokens')
                neo_in = t
            e, o = orig(neo_in, org_seq)
            self.cap.append(o[:, :, 0].detach().float().cpu())
            return e, o
        b.neo_forward = nf
        return self

    def __exit__(self, *exc):
        self.body.__dict__.pop('neo_forward', None)
        self.body.neo_memoryless = self.keep
        return False


@torch.no_grad()
def memd(task, m, body, X, D=None, memoff=False, check_same=False):
    """Neocortex outputs [S', N, D] for model inputs X; D = the change of the Neocortex input (None = none). check_same: the Neocortex
    is fed tokens rebuilt here (no change) and they must equal the model's own tokens bitwise (no-op gate)."""
    out = []
    bs = C.BATCH[task]
    with Patch(body, memoff) as p:
        functional.reset_net(m)
        for s in range(0, len(X), bs):
            xb = X[s:s + bs].to(DEV)
            p.ctx['tok'] = (tokens(task, body, xb, None if D is None else D[s:s + bs].to(DEV)) if (D is not None or check_same) else None)
            p.ctx['check_same'] = check_same
            p.cap.clear()
            m(xb)
            functional.reset_net(m)
            if len(p.cap) != 1:
                stop(f'{len(p.cap)} Neocortex calls per forward')
            out.append(p.cap[0])
    return torch.cat(out, 1).transpose(0, 1).contiguous()


@torch.no_grad()
def logits(task, m, body, X, O=None):
    """model outputs [n, ...] (MIT-BIH logits [n, 5]; ETT predictions [n, H, C]) with the Neocortex outputs O [S', N, D] given as
    queries (None = the model's own)."""
    out = []
    bs = C.BATCH[task]
    per = 1 if task == 'mb' else int(X.shape[2])
    with Patch(body) as p:
        functional.reset_net(m)
        for s in range(0, len(X), bs):
            if O is not None:
                p.ctx['mode'] = 'given'
                p.ctx['o'] = O[s * per:(s + bs) * per].transpose(0, 1).unsqueeze(2).contiguous().to(DEV)
            z = m(X[s:s + bs].to(DEV))
            z = z[0] if isinstance(z, tuple) else z
            functional.reset_net(m)
            out.append(z.detach().double().cpu())
    return torch.cat(out, 0)


def spread(O):
    """within-position spread s_t [N] of O [S, N, D]."""
    return torch.sqrt(((O.double() - O.double().mean(0)) ** 2).sum(-1).mean(0))


def rep_change(O, O2, s_t):
    d = (O2.double() - O.double()).norm(dim=-1).mean(0)            # [N]
    return d, d / s_t


@torch.no_grad()
def tok_check(task, body, X, D, want):
    """Codex E: on every sample, the Neocortex input tokens that change (bitwise) under D; their union must be `want`; returns the
    share of sequences with no change at all and the mean token-change norm over S."""
    bs = C.BATCH[task]
    union, nseq, nzero, tn, tcount = set(), 0, 0, 0., 0
    for s in range(0, len(X), bs):
        xb, db = X[s:s + bs].to(DEV), D[s:s + bs].to(DEV)
        ta, tb = tokens(task, body, xb), tokens(task, body, xb, db)
        ch = (ta != tb).flatten(2).any(-1)                          # [N, B']
        union |= {int(t) for t in torch.nonzero(ch.any(1)).flatten()}
        nseq += ch.shape[1]
        nzero += int((~ch.any(0)).sum())
        dn = (tb - ta).double().flatten(2).norm(dim=-1)              # [N, B']
        tn += float(dn[want].mean(0).sum()); tcount += dn.shape[1]
    if sorted(union) != list(want):
        stop(f'changed tokens {sorted(union)} (want {list(want)})')
    return dict(no_change_share=nzero / nseq, tok_change=tn / tcount)


def margin(z, y):
    zt = z.gather(1, y[:, None]).squeeze(1)
    zo = z.clone(); zo.scatter_(1, y[:, None], -float('inf'))
    return zt - zo.max(1).values


def ce(z, y):
    return torch.nn.functional.cross_entropy(z, y, reduction='none')


def pred_metrics(task, z0, zc, Y):
    """change of the model outputs from z0 to zc."""
    if task == 'mb':
        dz = (zc - z0).norm(dim=-1)
        spr = float(torch.sqrt(((z0 - z0.mean(0)) ** 2).sum(-1).mean()))
        y = Y.long()
        from torcheval.metrics.functional import multiclass_f1_score
        f0 = float(multiclass_f1_score(z0.argmax(1), y, num_classes=5, average='macro'))
        fc = float(multiclass_f1_score(zc.argmax(1), y, num_classes=5, average='macro'))
        dm = margin(zc, y) - margin(z0, y)
        fl = (zc.argmax(1) != z0.argmax(1))
        return dict(dz=float(dz.mean()), dz_rel=float(dz.mean()) / spr, flip=float(fl.double().mean()), n_flip=int(fl.sum()), n=int(len(y)),
                    dmargin=float(dm.mean()), dmargin_se=float(dm.std(unbiased=True)) / math.sqrt(len(dm)),
                    dce=float((ce(zc, y) - ce(z0, y)).mean()), df1=100. * (fc - f0))
    d = (zc - z0)
    spr = float(torch.sqrt(((z0 - z0.mean(0)) ** 2).sum((1, 2)).mean()))
    Yd = Y.double()
    mse0, msec = float(((z0 - Yd) ** 2).mean()), float(((zc - Yd) ** 2).mean())
    return dict(dz=float(d.flatten(1).norm(dim=1).mean()), dz_rel=float(d.flatten(1).norm(dim=1).mean()) / spr, n=int(len(z0)),
                dmse_pct=100. * (msec / mse0 - 1.), dmae_pct=100. * (float((zc - Yd).abs().mean()) / float((z0 - Yd).abs().mean()) - 1.))


def pick_donors(task, ti, seed, gap):
    """one donor per sample of the subset (subset positions): MIT-BIH any other beat (cvp_eval.donors); ETT a window whose original
    index is >= gap = seq_len + pred_len away (no shared time steps), drawn uniformly among those (fixed seed)."""
    if task == 'mb':
        return torch.as_tensor(C.donors(task, len(ti), seed))
    rng = np.random.default_rng(int(seed))
    tv = ti.numpy()
    out = []
    for i in range(len(tv)):
        el = np.nonzero(np.abs(tv - tv[i]) >= int(gap))[0]
        if el.size == 0:
            stop(f'no donor window >= {gap} away from window {tv[i]}')
        out.append(int(rng.choice(el)))
    return torch.as_tensor(out)


def build_untrained(task, d, Xfit):
    import probe_mb as PM
    m, body, a, _ = PM.build_init(d['dir'])
    PM.calibrate_bn(m, Xfit.numpy() if hasattr(Xfit, 'numpy') else Xfit)
    if backend_now() != BACKEND:
        stop(f'backend changed by the untrained build: {backend_now()}')
    return m, body, a


def qscale(body):
    """per-channel scale of the eval query BatchNorm (the query is affine in memd): weight / sqrt(running_var + eps)."""
    qb = body.data_block[0].ssa.q_bn
    if qb.training or qb.running_var is None:
        stop('query BatchNorm not in eval mode with running statistics')
    return (qb.weight.detach().double() / torch.sqrt(qb.running_var.detach().double() + qb.eps)).cpu()


def cfg_of(task, key, a):
    cfg = dict(seed=int(a.seed), data=(getattr(a, 'data', None) if task == 'ett' else 'MITBIH'))
    if cfg['seed'] != int(key[-1]) or (task == 'ett' and cfg['data'] != key[0]):
        stop(f'{key}: loaded config seed / dataset {cfg} != the key')
    return cfg


def one_key(task, key, d, smoke=False):
    t0 = time.time()
    if d['sha'] != SHA[task]:
        stop(f'{key}: training sha {d["sha"]}')
    m, body, a = C.build(task, d)
    cfg = cfg_of(task, key, a)
    X, Y = C.test_arrays(task, m, a)
    # gate (Codex E P2): this checkpoint reproduces its RESULT metric on the whole test set
    ev = C.evaluate(task, m, body, a, X, Y)
    if task == 'mb':
        bdev = abs(ev[0] - float(d['f1']))
        ok = bdev <= 1e-6
    else:
        bdev = max(abs(ev[0] - float(d['mse'])), abs(ev[1] - float(d['mae'])))
        ok = bdev <= 2e-6
    if not ok:
        stop(f'{key}: whole-test metric {ev[:2] if task == "ett" else ev[0]} != RESULT (deviation {bdev:.2e})')
    n = len(X)
    ti = torch.as_tensor(np.unique(np.linspace(0, n - 1, min(NSAMP[task], n)).round().astype(int)))
    if smoke:
        ti = ti[::max(1, len(ti) // 512)][:512]
    Xt, Yt = X[ti], Y[ti]
    nt = len(Xt)
    row = dict(task=task, key=list(key), ckpt_sha=d['sha'], eval_sha=C.EVAL_SHA, backend=BACKEND, cfg=cfg, n=nt, gates=dict(base_metric_dev=bdev),
               fam={}, infl={})
    if task == 'mb':
        Xfit = C.train_sample(task, a, C.NFIT_MB)
        sigma = float(Xfit.std())
    else:
        sigma = 1.                                                 # normalised units
    row['sigma'] = sigma
    # gates: no-op (the Neocortex fed its own tokens through the substitution path) = the model's own outputs, bitwise
    O = memd(task, m, body, Xt)
    O_noop = memd(task, m, body, Xt, check_same=True)
    if not torch.equal(O, O_noop):
        stop(f'{key}: no-op Neocortex outputs differ')
    z0 = logits(task, m, body, Xt)
    z0g = logits(task, m, body, Xt, O=O)
    if not torch.equal(z0, z0g):
        stop(f'{key}: outputs with the own queries given differ from the plain forward')
    row['gates'].update(noop=0.0, given=0.0)
    s_t = spread(O)
    Om = memd(task, m, body, Xt, memoff=True)
    s_tm = spread(Om)
    row['spread'] = [float(x) for x in s_t]
    row['spread_memoff'] = [float(x) for x in s_tm]
    sc = qscale(body)
    gap = None if task == 'mb' else int(a.seq_len) + int(a.pred_len)
    donor = pick_donors(task, ti, 2, gap)
    per = 1 if task == 'mb' else int(Xt.shape[2])
    mdonor = pick_donors(task, ti, 3, gap)
    seq_md = (mdonor[:, None] * per + torch.arange(per)[None]).reshape(-1)        # other-sample donor per Neocortex sequence
    N = O.shape[1]
    if N != NTOK[task]:
        stop(f'{key}: {N} tokens')
    for fam, amp in FAM[task]:
        fk = fk_of(fam, amp)
        rows = {}
        for k in SRC[task]:
            Dk = intervene(task, Xt, k, fam, amp, sigma, donor)
            S = [t for t in (k - 1, k) if 0 <= t < N]
            tc = tok_check(task, body, Xt, Dk, S)
            r = max(S)
            O2 = memd(task, m, body, Xt, D=Dk)
            if not torch.equal(O2[:, :min(S)], O[:, :min(S)]):
                stop(f'{key} {fk} k {k}: outputs before the changed tokens differ (non-causal)')
            dd, dr = rep_change(O, O2, s_t)
            Om2 = memd(task, m, body, Xt, D=Dk, memoff=True)
            if not torch.equal(Om2[:, r + 1:], Om[:, r + 1:]):
                stop(f'{key} {fk} k {k}: memory off, outputs after r changed (gate)')
            dm, dmr = rep_change(Om, Om2, s_tm)
            rr = dict(S=S, r=r, d=[float(x) for x in dd], d_rel=[float(x) for x in dr], carried=float(dr[r + 1:].mean()),
                      at_S=float(dr[S].mean()), memoff_at_S=float(dmr[S].mean()), memoff_after=0.0,
                      tok_change=tc['tok_change'], no_change_share=tc['no_change_share'], raw_change=float(Dk.flatten(1).norm(dim=1).mean()))

            def comp(src, later, base=None):
                Oc = O.clone()
                if src:
                    Oc[:, S] = O2[:, S]
                if later:
                    Oc[:, r + 1:] = O2[:, r + 1:] if base is None else (O[:, r + 1:] + base[:, r + 1:])
                return Oc
            zs = logits(task, m, body, Xt, comp(True, False))
            zl = logits(task, m, body, Xt, comp(False, True))
            za = logits(task, m, body, Xt, comp(True, True))
            dO = (O2 - O)[seq_md]                                   # another sample's change, same intervention and positions
            zmc = logits(task, m, body, Xt, comp(False, True, base=dO))
            add = (za - z0) - (zs - z0) - (zl - z0)
            own = (O2 - O)[:, r + 1:].double()
            oth = dO[:, r + 1:].double()
            rr['P'] = dict(src=pred_metrics(task, z0, zs, Yt), later=pred_metrics(task, z0, zl, Yt), all=pred_metrics(task, z0, za, Yt),
                           other=pred_metrics(task, z0, zmc, Yt),
                           additivity_rel=float(add.flatten(1).norm(dim=1).mean()) / max(float((za - z0).flatten(1).norm(dim=1).mean()), 1e-30),
                           raw_norm_own=float(own.flatten(1).norm(dim=1).mean()), raw_norm_other=float(oth.flatten(1).norm(dim=1).mean()),
                           q_norm_own=float((own * sc).flatten(1).norm(dim=1).mean()), q_norm_other=float((oth * sc).flatten(1).norm(dim=1).mean()))
            rows[str(k)] = rr
        row['fam'][fk] = rows
    # influence matrix: single Neocortex-token interventions (another sample's token at position s), trained network
    row['infl']['trained'] = influence(task, m, body, Xt, O, s_t, donor)
    # untrained network (MIT-BIH): carried representation change of the primary family and the influence matrix
    if task == 'mb':
        del m, body
        torch.cuda.empty_cache()
        mu, bu, au = build_untrained(task, d, Xfit)
        Ou = memd(task, mu, bu, Xt)
        su = spread(Ou)
        cu = dict(spread=[float(x) for x in su])
        for k in SRC[task]:
            Dk = intervene(task, Xt, k, *PRIMARY, sigma, donor)
            S = [t for t in (k - 1, k) if 0 <= t < N]
            r = max(S)
            Ou2 = memd(task, mu, bu, Xt, D=Dk)
            if not torch.equal(Ou2[:, :min(S)], Ou[:, :min(S)]):
                stop(f'{key} untrained k {k}: outputs before the changed tokens differ')
            du, dr = rep_change(Ou, Ou2, su)
            cu[str(k)] = dict(carried=float(dr[r + 1:].mean()), at_S=float(dr[S].mean()), d=[float(x) for x in du], d_rel=[float(x) for x in dr])
        row['untrained'] = cu
        row['infl']['untrained'] = influence(task, mu, bu, Xt, Ou, su, donor)
        del mu, bu
    row['time_s'] = round(time.time() - t0, 1)
    walk_finite(row)
    if not smoke:
        check_row(task, row, key)
    torch.cuda.empty_cache()
    return row


def influence(task, m, body, Xt, O, s_t, donor):
    """M[s][t] = mean_i ||memd'_it - memd_it|| / s_t when only Neocortex token s is replaced by the donor sample's token s (row s =
    source, column t = target; t < s must stay exactly 0)."""
    N = O.shape[1]
    M = []
    bs = C.BATCH[task]
    for s in range(N):
        out = []
        with Patch(body) as p:
            functional.reset_net(m)
            for b0 in range(0, len(Xt), bs):
                tk = tokens(task, body, Xt[b0:b0 + bs].to(DEV)).clone()
                idx = donor[b0:b0 + bs]
                td = tokens(task, body, Xt[idx].to(DEV))
                tk[s] = td[s]
                p.ctx['tok'] = tk
                p.cap.clear()
                m(Xt[b0:b0 + bs].to(DEV))
                functional.reset_net(m)
                out.append(p.cap[0])
        O2 = torch.cat(out, 1).transpose(0, 1).contiguous()
        if not torch.equal(O2[:, :s], O[:, :s]):
            stop(f'influence s {s}: outputs before s changed (non-causal)')
        _, dr = rep_change(O, O2, s_t)
        M.append([float(x) for x in dr])
    return M


def walk_finite(x, path=''):
    if isinstance(x, dict):
        for k, v in x.items():
            walk_finite(v, f'{path}.{k}')
    elif isinstance(x, list):
        for i, v in enumerate(x):
            walk_finite(v, f'{path}[{i}]')
    elif isinstance(x, bool):
        return
    elif isinstance(x, (int, float)):
        if not math.isfinite(x):
            stop(f'non-finite at {path}')
    elif not isinstance(x, str):
        stop(f'unexpected value type {type(x).__name__} at {path}')


def check_row(task, r, key):
    """Codex E P1: the complete schema and every gate, before any reading."""
    want = {'task', 'key', 'ckpt_sha', 'eval_sha', 'backend', 'cfg', 'n', 'gates', 'fam', 'infl', 'sigma', 'spread', 'spread_memoff', 'time_s'}
    if task == 'mb':
        want.add('untrained')
    if set(r) != want:
        stop(f'{key}: row keys {sorted(set(r) ^ want)} differ')
    if r['task'] != task or list(r['key']) != list(key) or r['ckpt_sha'] != SHA[task]:
        stop(f'{key}: task / key / training sha {r["task"]} {r["key"]} {r["ckpt_sha"]}')
    if r['eval_sha'] in ('unknown', '') or r['eval_sha'] != C.EVAL_SHA:
        stop(f'{key}: eval sha {r["eval_sha"]} (this checkout {C.EVAL_SHA})')
    if r['backend'] != BACKEND or r['cfg'].get('seed') != int(key[-1]) or (task == 'ett' and r['cfg'].get('data') != key[0]):
        stop(f'{key}: backend / config {r["backend"]} {r["cfg"]}')
    if r['n'] != NSAMP[task]:
        stop(f'{key}: {r["n"]} samples (want {NSAMP[task]})')
    g = r['gates']
    if set(g) != {'base_metric_dev', 'noop', 'given'} or g['noop'] != 0.0 or g['given'] != 0.0 or not 0 <= g['base_metric_dev'] <= (1e-6 if task == 'mb' else 2e-6):
        stop(f'{key}: gates {g}')
    N = NTOK[task]
    if len(r['spread']) != N or len(r['spread_memoff']) != N:
        stop(f'{key}: spreads')
    if set(r['fam']) != {fk_of(*f) for f in FAM[task]}:
        stop(f'{key}: families {sorted(r["fam"])}')
    for fk, rows in r['fam'].items():
        if set(rows) != {str(k) for k in SRC[task]}:
            stop(f'{key} {fk}: sources {sorted(rows)}')
        for ks, rr in rows.items():
            k = int(ks)
            if set(rr) != SKEYS or rr['S'] != [k - 1, k] or rr['r'] != k or len(rr['d']) != N or len(rr['d_rel']) != N or rr['memoff_after'] != 0.0:
                stop(f'{key} {fk} {ks}: source row')
            if not 0. <= rr['no_change_share'] <= (0. if fk.startswith('bump') else 1.):
                stop(f'{key} {fk} {ks}: no-change share {rr["no_change_share"]}')
            if any(rr['d'][t] != 0. for t in range(k - 1)):
                stop(f'{key} {fk} {ks}: change before the source')
            P = rr['P']
            if set(P) != PCOND or any(set(P[c]) != PKEYS[task] or P[c]['n'] != r['n'] for c in ('src', 'later', 'all', 'other')):
                stop(f'{key} {fk} {ks}: prediction conditions / metric keys')
    for nm in (('trained', 'untrained') if task == 'mb' else ('trained',)):
        M = r['infl'].get(nm)
        if not (isinstance(M, list) and len(M) == N and all(len(x) == N for x in M)) or any(M[s][t] != 0. for s in range(N) for t in range(s)):
            stop(f'{key}: influence matrix {nm}')
    if set(r['infl']) != ({'trained', 'untrained'} if task == 'mb' else {'trained'}):
        stop(f'{key}: influence matrices {sorted(r["infl"])}')
    if task == 'mb':
        u = r['untrained']
        if set(u) != {'spread'} | {str(k) for k in SRC[task]} or len(u['spread']) != N:
            stop(f'{key}: untrained rows')
        for k in SRC[task]:
            if set(u[str(k)]) != {'carried', 'at_S', 'd', 'd_rel'} or len(u[str(k)]['d']) != N:
                stop(f'{key}: untrained source {k}')


def run(task, shard, nshard):
    os.makedirs(OUTD[task], exist_ok=True)
    path = os.path.join(OUTD[task], f'rows-shard{shard}of{nshard}.jsonl')
    if os.path.exists(path):
        stop(f'{path} exists')
    with open(path, 'w') as fh:
        for i, (k, d) in enumerate(C.runs(task, 'base')):
            if i % nshard != shard:
                continue
            r = one_key(task, k, d)
            fh.write(json.dumps(r) + '\n'); fh.flush()
            print(f'done {task} {k} {r["time_s"]} s', flush=True)


# ---------------------------------------------------------------------------------------------------------------- readings
def fam_mean(r, fk, f):
    return float(np.mean([f(v) for v in r['fam'][fk].values()]))


def readings(task, rows):
    fk = fk_of(*PRIMARY)
    car = [fam_mean(r, fk, lambda v: v['carried']) for r in rows]
    dzl = [fam_mean(r, fk, lambda v: v['P']['later']['dz_rel']) for r in rows]
    out = dict(family=fk, carried=car, later_dz_rel=dzl,
               K4_ratio_dz=[fam_mean(r, fk, lambda v: v['P']['later']['dz']) / fam_mean(r, fk, lambda v: v['P']['other']['dz']) for r in rows],
               K4_q_norm_ratio=[fam_mean(r, fk, lambda v: v['P']['q_norm_own']) / fam_mean(r, fk, lambda v: v['P']['q_norm_other']) for r in rows],
               additivity_rel=[fam_mean(r, fk, lambda v: v['P']['additivity_rel']) for r in rows])
    if task == 'mb':
        nfl = [int(sum(v['P']['later']['n_flip'] for v in r['fam'][fk].values())) for r in rows]
        dm = [fam_mean(r, fk, lambda v: v['P']['later']['dmargin']) for r in rows]
        below = [sum(v['P']['later']['dmargin'] + 1.96 * v['P']['later']['dmargin_se'] < 0 for v in r['fam'][fk].values()) for r in rows]
        out.update(later_n_flip=nfl, later_n_beats_x_sources=[int(sum(v['P']['later']['n'] for v in r['fam'][fk].values())) for r in rows],
                   later_dmargin=dm, later_sources_with_95ci_below_0=below,
                   K1=all(c >= 0.05 for c in car), K2=all(x >= 0.01 for x in dzl) and all(x > 0 for x in nfl), K3=all(x < 0 for x in dm),
                   K4_other_dmargin=[fam_mean(r, fk, lambda v: v['P']['other']['dmargin']) for r in rows],
                   K5_untrained_carried=[float(np.mean([r['untrained'][str(k)]['carried'] for k in SRC[task]])) for r in rows],
                   later_df1=[fam_mean(r, fk, lambda v: v['P']['later']['df1']) for r in rows])
    else:
        out.update(later_dmse_pct=[fam_mean(r, fk, lambda v: v['P']['later']['dmse_pct']) for r in rows],
                   other_dmse_pct=[fam_mean(r, fk, lambda v: v['P']['other']['dmse_pct']) for r in rows])
    return out


def loads_strict(ln):
    def hook(pairs):
        ks = [k for k, _ in pairs]
        if len(ks) != len(set(ks)):
            stop(f'duplicate JSON keys {sorted({k for k in ks if ks.count(k) > 1})}')
        return dict(pairs)
    return json.loads(ln, object_pairs_hook=hook)


def load(task):
    rows = []
    for f in sorted(os.listdir(OUTD[task])):
        if f.startswith('rows-shard') and f.endswith('.jsonl'):
            rows += [loads_strict(ln) for ln in open(os.path.join(OUTD[task], f)) if ln.strip()]
    want = [list(k) for k, _ in C.runs(task, 'base')]
    if sorted(map(tuple, (r['key'] for r in rows))) != sorted(map(tuple, want)) or len(rows) != len(want):
        stop(f'rows {[r["key"] for r in rows]} vs {want}')
    order = {tuple(k): i for i, k in enumerate(want)}
    for r in rows:
        walk_finite(r)
        check_row(task, r, r['key'])
    return sorted(rows, key=lambda r: order[tuple(r['key'])])


def summarize(task):
    rows = load(task)
    o = dict(task=task, n=len(rows), eval_sha=rows[0]['eval_sha'], keys=[r['key'] for r in rows])
    o['readings' if task == 'mb' else 'numbers_report_only'] = readings(task, rows)
    json.dump(o, open(os.path.join(OUTD[task], 'readings.json'), 'w'), indent=1)
    print(json.dumps(o, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', choices=('mb', 'ett'))
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshard', type=int, default=1)
    ap.add_argument('--summarize', action='store_true')
    ap.add_argument('--smoke', action='store_true', help='seed 42 (MIT-BIH) / first ETT key, 512 samples, printed, nothing written')
    a = ap.parse_args()
    if a.task is None:
        stop('--task needed')
    if a.smoke:
        torch.cuda.reset_peak_memory_stats()
        k, d = C.runs(a.task, 'base')[0]
        r = one_key(a.task, k, d, smoke=True)
        fk = fk_of(*PRIMARY)
        print(json.dumps(dict(time_s=r['time_s'], sigma=r['sigma'], gates=r['gates'], peak_gpu_GB=torch.cuda.max_memory_allocated() / 2 ** 30,
                              carried={k_: v['carried'] for k_, v in r['fam'][fk].items()},
                              no_change={fk_: [v['no_change_share'] for v in r['fam'][fk_].values()] for fk_ in r['fam']},
                              P={k_: v['P'] for k_, v in list(r['fam'][fk].items())[:2]},
                              untrained={k_: v['carried'] for k_, v in r.get('untrained', {}).items() if k_ != 'spread'},
                              infl_diag=[r['infl']['trained'][s][s] for s in range(len(r['infl']['trained']))]), indent=1))
        return 0
    if a.summarize:
        summarize(a.task)
        return 0
    run(a.task, a.shard, a.nshard)
    return 0


if __name__ == '__main__':
    sys.exit(main())
