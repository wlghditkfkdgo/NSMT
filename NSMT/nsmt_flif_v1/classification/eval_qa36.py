"""MODI 2026-12-27 (qa36 / E38; pre-registered in docs/MODI_PROJECT_LOG.md): validation-only analyses of one trained qa36 run.

Never opens a test file: dataloader.VAL_ONLY is set before any data is read (create_loader then refuses train=False and any file
named *test*), and the ETT data provider is only asked for the 'val' split (a sequential loader is built from that dataset).

usage: python -I -B eval_qa36.py --run <run folder: holds log/ and model_state/> --task mitbih|ett --out <json>
                                 [--data <MIT-BIH data folder | ETT-small folder>] [--analyses base,energy,rsweep,events,zeroshot,dep]

Weights: MIT-BIH model_state/best+model.pt (the weights after the last epoch, as train.py saves them); ETT model_state/best+model.pt
(train_forecast.py: the weights of the stopped epoch, rule (b)). Model settings from model_state/config.pt (the run's arguments).

Analyses (each optional; the driver passes the registered set of the run):
  base      the metric of the trained configuration on the validation split (MIT-BIH macro-F1 from the confusion matrix, per-class
            F1, accuracy; ETT MSE / MAE over all elements) and a self-check that this script's re-implemented forward equals the
            model's own forward on the first batch (bit-identical logits / forecasts)
  energy    syops (AC / MAC, uJ at 0.9 / 4.6 pJ) and the neuron-intrinsic energies (energy.FiringRateRecorder) on the validation split
            at the trained depth (rr models: also at r = 0)
  rsweep    rr models (fb / nou): the metric at r = 0 .. 5 with the same weights (no per-depth retraining)
  zeroshot  F (rr_mode none): the fb feedback (alpha 0.25) applied at evaluation only, r = 1 .. 5 (report only; never trained)
  events    rr models (fb / nou) at r = 1: candidate events between the first (k = 0) and the second (k = 1) search, the restore
            intervention and the size-matched perturbation control (see events_batch)
  dep       F / S / M (study 2): fixed-weight prefix-order dependency -- the first n_pre = N // 2 Neocortex input tokens are permuted
            (5 fixed permutations), the Neocortex runs on that sequence, only the queries of the later tokens (t >= n_pre) are replaced
            (the earlier queries, E, K and V unchanged); relative changes of the later tokens' query-source membrane, scores and
            attention currents, and the metric change

v2 (2026-12-27, after Codex audit CC; correction entry in docs/MODI_PROJECT_LOG.md):
  - ETT (CC-01): data_provider.data_loader.VAL_ONLY is set before the dataset is built, so the ETT file is read only up to the last
    validation row (the test-period rows are never read); the reads are recorded in the output (data_read: path, rows, bytes, rchar,
    first / last date).
  - non-finite outputs (NaN / inf) raise before argmax / error sums (CC-05).
  - events (CC-08, supplementary): per kind the events whose score changes (A_nz / B_nz), and the size of the interventions on the
    attention current: restore_abs = sum |S1 - S2| over the restored events, restore_rel = ||A(restore) - A(2nd search)|| /
    ||A(2nd search)||, ctl_rel the same for each control draw (computed after the v1 quantities, same operations and random draws).
  - provenance (CC-14): --job / --source / --manifest_sha are written with eval_version 'v2', eval_sha (sha256 of this file),
    trained_depth (the extra searches the run was trained with: F / S / M / D 0, fb / nou rr_r, inj 0), the run's seed.
  - val_result_files (MIT-BIH): log/final+result.csv and log/full_precision.json of the run are compared with this evaluation's
    values when they exist (an earlier evaluation wrote them: 'identical', or the evaluation fails), else written ('written').
"""
import argparse
import json
import math
import os
import sys
import time
import types

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import dataloader as dlmod                                            # noqa: E402
dlmod.VAL_ONLY = True                                                 # before anything reads data
from spikingjelly.clock_driven import functional                     # noqa: E402
from load_model import LOAD_MODEL                                     # noqa: E402
import retrieval as rr                                                # noqa: E402

N_CLASSES = 5
R_SWEEP = (0, 1, 2, 3, 4, 5)
CTL_DRAWS = (0, 1, 2)
DEP_PERMS = 5


def load_args(run):
    d = torch.load(os.path.join(run, 'model_state', 'config.pt'), map_location='cpu')
    a = types.SimpleNamespace(**d)
    a.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    return a


# ---------------------------------------------------------------------------------------------------------------- model / data
class Task:
    """One trained run: the model, the validation loader, the head and the metric of its task."""

    def __init__(self, run, task, data):
        self.run, self.task = run, task
        self.args = a = load_args(run)
        if int(getattr(a, 'val_only', 0) or 0) != 1:
            raise RuntimeError(f'{run}: not a val_only run')
        if task == 'mitbih':
            if not getattr(a, 'mitbih_val', False) or getattr(a, 'test', False):
                raise RuntimeError(f'{run}: MIT-BIH run without --mitbih_val or with --test')
            torch.manual_seed(0)
            (_, val_loader), _ = dlmod.create_loader(train=True, batch_size=a.batch_size, num_classes=a.num_classes,
                                                     data_root=os.path.join(data or a.root_path, '5class_mitbih_train_7_187.csv'),
                                                     train_val_ratio=[4, 1], data_window_size=187, sampling='None', num_workers=0)
            self.val_set = val_loader.dataset
            self.data_read = None
            self.dl = torch.utils.data.DataLoader(self.val_set, batch_size=a.batch_size, shuffle=False, num_workers=0)
            m = LOAD_MODEL[a.model](a, True)
            m.load_state_dict(torch.load(os.path.join(run, 'model_state', 'best+model.pt'), map_location='cpu'))
            self.model = m.to(a.device).eval()
            self.model.train_mode = 'testing'
            self.inner = self.model
        else:
            sys.path.append(os.path.join(HERE, '..', 'forecasting'))
            import data_provider.data_loader as ettdl                 # MODI 2026-12-27 (Codex CC-01): the test rows are never read
            ettdl.VAL_ONLY = True
            root = os.path.realpath(data or a.root_path)              # CD-01: the registered pair and data folder, before any open
            if a.data not in ('ETTh1', 'ETTm1') or a.data_path != f'{a.data}.csv' or root != os.path.realpath(a.root_path):
                raise SystemExit(f'ETT evaluation: data {a.data} / {a.data_path} / folder {root} vs the run {a.root_path} (nothing opened)')
            ettdl.VAL_ONLY_ROOT = root
            from data_provider.data_factory import data_provider
            from forecast_wrap import Forecaster
            da = types.SimpleNamespace(data=a.data, embed=a.embed, batch_size=a.batch_size, freq=a.freq, task_name='forecasting',
                                       root_path=data or a.root_path, data_path=a.data_path, seq_len=a.seq_len, label_len=a.label_len,
                                       pred_len=a.pred_len, features=a.features, target=a.target, seasonal_patterns='Monthly',
                                       num_workers=0, augmentation_ratio=0)
            ds, _ = data_provider(da, 'val')
            self.data_read = [dict(r) for r in ettdl.READS]
            self.dl = torch.utils.data.DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=0, drop_last=False)
            inner = LOAD_MODEL[a.model](a, True)
            fc = Forecaster(inner, a.embed_dim, a.pred_len, bias=a.bias, head_kind=getattr(a, 'fc_head', 'flat'),
                            head_dim=getattr(a, 'fc_head_dim', 8), seq_len=a.seq_len, head_dropout=a.head_dropout,
                            prefix_len=a.prefix_len, prefix_use=a.prefix_use, prefix_mode=a.prefix_mode, shuffle_seed=int(a.seed))
            fc.load_state_dict(torch.load(os.path.join(run, 'model_state', 'best+model.pt'), map_location='cpu'))
            self.model = fc.to(a.device).eval()
            self.model.train_mode = 'testing'
            self.inner = self.model.inner
        functional.reset_net(self.model)

    # -- inputs: tokens of a batch
    def tokens(self, x):
        """batch input -> (patched_x [T_h, B', N, P], neo_in [N, B', 1, P], org_seq, ctx) with ctx = what the head needs."""
        m = self.inner
        if self.task == 'mitbih':
            x3 = x if x.dim() == 3 else x.unsqueeze(1)
            org = x3.clone().detach()
            p, n = m._tokens_mc(x3)
            return p, n, org, None
        B, L, C = x.shape
        means = x.mean(1, keepdim=True).detach()
        xc = x - means
        stdev = torch.sqrt(torch.var(xc, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
        z = (xc / stdev).permute(0, 2, 1).reshape(B * C, 1, L)
        p, n = m._tokens_mc(z)
        return p, n, z.clone().detach(), (B, C, means, stdev)

    def head(self, H, ctx):
        """hippocampus output [T_h, B', N, D] -> MIT-BIH logits [B, classes] / ETT forecast [B, H, C] (eval mode, no dropout)."""
        if self.task == 'mitbih':
            return self.inner.head(self.inner._pool(H)).mean(0)
        B, C, means, stdev = ctx
        f = H.mean(0).reshape(B * C, -1)
        y = self.model.head(f).reshape(B, C, self.model.pred_len).permute(0, 2, 1)
        return y * stdev + means

    def own_forward(self, x):
        out = self.model(x)
        return out[0] if isinstance(out, tuple) else out

    def target(self, batch):
        if self.task == 'mitbih':
            return batch[1].long().squeeze(-1).to(self.args.device)
        return batch[1].float().to(self.args.device)[:, -self.args.pred_len:, :]

    def batches(self):
        for b in self.dl:
            yield b[0].float().to(self.args.device), self.target(b)


class Metric:
    """MIT-BIH: confusion matrix -> macro-F1 / per-class F1 / accuracy; ETT: squared / absolute error sums (all elements)."""

    def __init__(self, task):
        self.task = task
        self.conf = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
        self.se = self.ae = 0.
        self.cnt = 0
        self.pred = []

    def add(self, out, y):
        if not bool(torch.isfinite(out).all()):                       # MODI 2026-12-27 (Codex CC-05): before argmax / error sums
            raise RuntimeError(f'non-finite model output ({int((~torch.isfinite(out)).sum())} values)')
        if self.task == 'mitbih':
            p = out.argmax(-1)
            self.pred.append(p.cpu())
            self.conf += torch.bincount((y * N_CLASSES + p).cpu(), minlength=N_CLASSES ** 2).reshape(N_CLASSES, N_CLASSES).numpy()
        else:
            d = (out - y).double()
            self.se += float((d ** 2).sum()); self.ae += float(d.abs().sum()); self.cnt += d.numel()

    def result(self):
        if self.task == 'mitbih':
            return mitbih_metrics(self.conf)
        return dict(mse=self.se / self.cnt, mae=self.ae / self.cnt, n=self.cnt)

    def preds(self):
        return torch.cat(self.pred) if self.pred else None


def mitbih_metrics(conf):
    conf = np.asarray(conf, dtype=np.int64)
    tp = np.diag(conf).astype(float)
    fp = conf.sum(0) - tp
    fn = conf.sum(1) - tp
    f1c = [float(2 * t / (2 * t + a + b)) if (2 * t + a + b) > 0 else 0. for t, a, b in zip(tp, fp, fn)]
    acc_c = [float(t / n) if n > 0 else 0. for t, n in zip(tp, conf.sum(1))]
    return dict(f1=float(np.mean(f1c)), f1_c=f1c, acc_c=acc_c, tot_acc=float(tp.sum() / conf.sum()), n=int(conf.sum()),
                conf=conf.tolist())


def key_metric(task, res):
    return res['f1'] if task == 'mitbih' else res['mse']


# ---------------------------------------------------------------------------------------------------------------- forwards
def dual(m):
    """True for the query-form dual-path models (F / S / M and the rr models); False for Spikformer(DE) (hippo_ssa)."""
    return bool(getattr(m, 'hippo_xattn', False)) and not getattr(m, 'hippo_ssa', False)


def hippo_F(m, p, n, org):
    """F / S / M (rr_mode none): E, the model's own Neocortex output x_neo (its shuffle / memoryless path), K, V."""
    E = m.encoding(p)
    x_neo = m.neo_forward(n, org)[1]
    K, V = rr.kv_of(m, E)
    return E, x_neo, K, V


def attend(m, E, x_neo, K, V):
    S = rr.scores_of(m, rr.query_of(m, x_neo, E.shape[0]), K)
    A = rr.attn_current(S, V)
    return S, A, rr.block_out(m, E, A)


@torch.no_grad()
def run_base(T, rsel=None):
    """The metric at the trained depth (rsel = None) or at r = rsel (rr models), with this script's forward; the first batch is
    compared with the model's own forward (must be bit-identical)."""
    m = T.inner
    met = Metric(T.task)
    checked = None
    for i, (x, y) in enumerate(T.batches()):
        p, n, org, ctx = T.tokens(x) if dual(m) else (None, None, None, None)
        if not dual(m):                                               # Spikformer(DE): the model's own forward only
            out = T.own_forward(x)
        elif m.rr_mode == 'none':
            E, x_neo, K, V = hippo_F(m, p, n, org)
            out = T.head(attend(m, E, x_neo, K, V)[2], ctx)
        else:
            out = T.head(rr.rr_hippo(m, p, n, org, r=rsel)[0], ctx)
        if i == 0 and dual(m):
            if rsel is None or rsel == rr.depth(m):
                own = T.own_forward(x)
                checked = bool(torch.equal(own, out))
                if not checked:
                    raise RuntimeError(f'{T.run}: the re-implemented forward differs from the model forward '
                                       f'(max |diff| {float((own - out).abs().max()):.3e})')
        met.add(out, y)
    r = met.result()
    r['self_check_equal'] = checked
    return r, met


# ---------------------------------------------------------------------------------------------------------------- energy
@torch.no_grad()
def run_energy(T, rsel=None):
    from syops import get_model_complexity_info
    from syops.ops import LIF_syops_counter_hook
    from neurons import LIFNeuron, FLIFNeuron, SelectiveFLIF
    from layers import DH_SYOPS_HOOKS
    from energy import FiringRateRecorder
    from utils import get_energy_consumption
    m = T.inner
    old = m.rr_eval_r
    if m.rr_mode != 'none':
        m.rr_eval_r = rsel
    try:
        rec = FiringRateRecorder(m)
        functional.reset_net(T.model)
        n = 0
        for x, _ in T.batches():
            T.own_forward(x)
            rec.add_samples(x.shape[0])
            n += x.shape[0]
            functional.reset_net(T.model)
        rec.detach()
        T.model.train_mode = 'testing'
        functional.reset_net(T.model)
        x0 = next(iter(T.dl))[0]
        with open(os.devnull, 'w') as fo:
            ops, params, fr = get_model_complexity_info(model=T.model, input_res=(tuple(x0.shape[1:]),), dataloader=T.dl,
                                                        as_strings=False, print_per_layer_stat=True, verbose=False, ost=fo,
                                                        custom_modules_hooks={LIFNeuron: LIF_syops_counter_hook,
                                                                              FLIFNeuron: LIF_syops_counter_hook,
                                                                              SelectiveFLIF: LIF_syops_counter_hook, **DH_SYOPS_HOOKS})
        en = rec.summary(syn_energy_J=get_energy_consumption(O_ac=ops[1], O_mac=ops[2]) * 1e-12)
        out = dict(total_op=float(ops[0]), ac_op=float(ops[1]), mac_op=float(ops[2]), params=float(params), syops_firing_rate=float(fr),
                   syn_energy_uJ=float(get_energy_consumption(O_ac=ops[1], O_mac=ops[2], unit='u')), n_samples=n,
                   neuron=dict(zip(en['columns'], [float(v) if _isnum(v) else v for v in en['values']])))
    finally:
        m.rr_eval_r = old
        T.model.eval()
        T.model.train_mode = 'testing'
    return out


def _isnum(v):
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


# ---------------------------------------------------------------------------------------------------------------- events
def eligible(K, V):
    ka = K.sum(-1) > 0                                                # [T_h, B', heads, N]: key token j has a spike in this head
    vn = V.sum(-1).sqrt()                                             # ||V_j||_2 of the 0/1 value vector
    return (ka & (vn > 0)).unsqueeze(-2), vn.unsqueeze(-2)           # [T_h, B', heads, 1, N]


def rank_counts(c, el):
    """per query row: n = eligible keys, cnt_gt(j) = eligible keys with a strictly larger value, cnt_ge(j) = with a larger or equal
    value (j itself included). Ineligible entries are set to -1 (every c >= 0), so they never count for an eligible j."""
    v = torch.where(el, c, torch.full_like(c, -1.))
    srt, _ = torch.sort(v, dim=-1)
    n_all = v.shape[-1]
    lo = torch.searchsorted(srt.contiguous(), v.contiguous(), right=False)   # entries < v
    hi = torch.searchsorted(srt.contiguous(), v.contiguous(), right=True)    # entries <= v
    return el.sum(-1, keepdim=True), n_all - hi, n_all - lo                  # n, cnt_gt, cnt_ge


def event_masks(S1, S2, K, V):
    """A ('first contribution 0 -> active'): eligible, c1 == 0 exactly, c2 > 0. B ('weak candidate -> top candidate'): eligible,
    c1 > 0, n >= 2, weak in search 1 under every tie order (min rank cnt_gt1 + 1 > ceil(n / 2)) and top in search 2 under every
    tie order (max rank cnt_ge2 <= ceil(n / 4)). c_k = |S_k| * ||V_j||_2 (the size of key j's term in the value product)."""
    el, vn = eligible(K, V)
    el = el.expand_as(S1)
    c1, c2 = S1.abs() * vn, S2.abs() * vn
    evA = el & (c1 == 0) & (c2 > 0)
    n, gt1, _ = rank_counts(c1, el)
    _, _, ge2 = rank_counts(c2, el)
    half = torch.ceil(n.float() / 2)
    top = torch.ceil(n.float() / 4)
    evB = el & (c1 > 0) & (n >= 2) & ((gt1 + 1).float() > half) & (ge2.float() <= top)
    return el, evA, evB


def matched_perturbation(S1, S2, ev, el, gen):
    """The size-matched control of restoring the events ev: in every query row, as many non-event eligible keys as the row has events
    (fewer if the row has fewer; the shortfall is counted) are drawn at random (gen) and receive the events' changes
    delta = S1 - S2 (the same values, randomly paired). Returns (S2 + P, applied |delta| sum, total |delta| sum, applied count,
    total count)."""
    delta = torch.where(ev, S1 - S2, torch.zeros_like(S2))
    m_row = ev.sum(-1, keepdim=True)
    ne = el & ~ev
    n_ne = ne.sum(-1, keepdim=True)
    k_row = torch.minimum(m_row, n_ne)
    Kmax = int(m_row.max()) if ev.any() else 0
    if Kmax == 0:
        return S2, 0., 0., 0, 0
    r_ne = torch.where(ne, torch.rand(S2.shape, generator=gen, device=S2.device), torch.full_like(S2, 2.))
    r_ev = torch.where(ev, torch.rand(S2.shape, generator=gen, device=S2.device), torch.full_like(S2, 2.))
    o_ne = torch.argsort(r_ne, dim=-1)[..., :Kmax]                    # random non-event keys first
    o_ev = torch.argsort(r_ev, dim=-1)[..., :Kmax]                    # the row's events in random order
    rank = torch.arange(Kmax, device=S2.device).view(*([1] * (S2.dim() - 1)), Kmax)
    ok = rank < k_row
    d = torch.gather(delta, -1, o_ev) * ok
    P = torch.zeros_like(S2).scatter(-1, o_ne, d)                     # distinct targets per row (a permutation prefix)
    return S2 + P, float(d.abs().sum()), float(delta.abs().sum()), int(ok.sum()), int(m_row.sum())


@torch.no_grad()
def run_events(T):
    """rr models at r = 1: event counts, restore / matched-control metrics (both event kinds separately)."""
    m = T.inner
    if m.rr_mode not in ('fb', 'nou'):
        raise RuntimeError('events: fb / nou models only')
    base, rA, rB = Metric(T.task), Metric(T.task), Metric(T.task)
    cA = {g: Metric(T.task) for g in CTL_DRAWS}
    cB = {g: Metric(T.task) for g in CTL_DRAWS}
    gens = {g: torch.Generator(device=T.args.device) for g in CTL_DRAWS}
    for g in CTL_DRAWS:
        gens[g].manual_seed(1000 + g)
    cnt = dict(rows=0, eligible=0, A=0, B=0, rows_with_A=0, rows_with_B=0, A_nz=0, B_nz=0)   # MODI (Codex CC-08): + events with S1 != S2
    cur = {k: 0. for k in ['A2_sq', 'restore_A_sq', 'restore_B_sq', 'restore_A_abs', 'restore_B_abs']
           + [f'ctl_{k}{g}_sq' for k in 'AB' for g in CTL_DRAWS]}  # MODI (Codex CC-08): sizes of the interventions on the current
    mass = {f'{k}{g}': [0., 0., 0, 0] for k in 'AB' for g in CTL_DRAWS}
    chg = dict(q_rel_num=0., q_rel_den=0., s_rel_num=0., s_rel_den=0., fb_rms_num=0., u_rms_num=0., n_el=0)
    for x, y in T.batches():
        p, n, org, ctx = T.tokens(x)
        tr = []
        H1, _ = rr.rr_hippo(m, p, n, org, r=1, trace=tr)
        E, U, K, V = tr[0]['E'], tr[0]['U'], tr[0]['K'], tr[0]['V']
        S1, S2 = tr[1]['S'], tr[2]['S']
        base.add(T.head(H1, ctx), y)
        el, evA, evB = event_masks(S1, S2, K, V)
        cnt['rows'] += int(el[..., 0].numel()); cnt['eligible'] += int(el.sum())
        cnt['A'] += int(evA.sum()); cnt['B'] += int(evB.sum())
        cnt['rows_with_A'] += int(evA.any(-1).sum()); cnt['rows_with_B'] += int(evB.any(-1).sum())
        A2 = tr[2]['A']                                                 # the unedited second search's attention current
        cur['A2_sq'] += float((A2.double() ** 2).sum())
        for kind, ev, met in (('A', evA, rA), ('B', evB, rB)):
            S2r = torch.where(ev, S1, S2)
            Ar = rr.attn_current(S2r, V)
            met.add(T.head(rr.block_out(m, E, Ar), ctx), y)
            cnt[f'{kind}_nz'] += int((ev & (S1 != S2)).sum())
            cur[f'restore_{kind}_sq'] += float(((Ar - A2).double() ** 2).sum())
            cur[f'restore_{kind}_abs'] += float(torch.where(ev, (S1 - S2).abs(), torch.zeros_like(S1)).double().sum())
        for kind, ev, mets in (('A', evA, cA), ('B', evB, cB)):
            for g in CTL_DRAWS:
                S2c, ap, tot, na, nt = matched_perturbation(S1, S2, ev, el, gens[g])
                Ac = rr.attn_current(S2c, V)
                mets[g].add(T.head(rr.block_out(m, E, Ac), ctx), y)
                cur[f'ctl_{kind}{g}_sq'] += float(((Ac - A2).double() ** 2).sum())
                mm = mass[f'{kind}{g}']
                mm[0] += ap; mm[1] += tot; mm[2] += na; mm[3] += nt
        q0, q1 = tr[1]['mem'], tr[2]['mem']
        chg['q_rel_num'] += float(((q1 - q0) ** 2).sum()); chg['q_rel_den'] += float((q0 ** 2).sum())
        chg['s_rel_num'] += float(((S2 - S1) ** 2).sum()); chg['s_rel_den'] += float((S1 ** 2).sum())
        fbc = tr[2]['I'] - (U if m.rr_mode == 'fb' else 0.)
        chg['fb_rms_num'] += float((fbc ** 2).sum()); chg['u_rms_num'] += float((U ** 2).sum()); chg['n_el'] += U.numel()
    out = dict(counts=cnt, base=base.result(), restore_A=rA.result(), restore_B=rB.result(),
               ctl_A={str(g): cA[g].result() for g in CTL_DRAWS}, ctl_B={str(g): cB[g].result() for g in CTL_DRAWS},
               ctl_mass={k: dict(applied_abs=v[0], total_abs=v[1], applied_n=v[2], total_n=v[3]) for k, v in mass.items()},
               change=dict(mem_rel=math.sqrt(chg['q_rel_num'] / max(chg['q_rel_den'], 1e-300)),
                           score_rel=math.sqrt(chg['s_rel_num'] / max(chg['s_rel_den'], 1e-300)),
                           feedback_rms=math.sqrt(chg['fb_rms_num'] / chg['n_el']), U_rms=math.sqrt(chg['u_rms_num'] / chg['n_el'])),
               # MODI 2026-12-27 (Codex CC-08): the actual size of each intervention on the attention current, relative to the unedited
               # second-search current (Frobenius ratio over the validation set), and the restored score mass sum |S1 - S2| at the events
               current={k: dict(restore_abs=cur[f'restore_{k}_abs'],
                                restore_rel=math.sqrt(cur[f'restore_{k}_sq'] / max(cur['A2_sq'], 1e-300)),
                                ctl_rel={str(g): math.sqrt(cur[f'ctl_{k}{g}_sq'] / max(cur['A2_sq'], 1e-300)) for g in CTL_DRAWS})
                        for k in 'AB'})
    return out


# ---------------------------------------------------------------------------------------------------------------- dependency
def prefix_perms(n_pre, k=DEP_PERMS):
    out = []
    for j in range(k):
        rng = np.random.default_rng(2000 + j)
        while True:
            pp = rng.permutation(n_pre)
            if not np.array_equal(pp, np.arange(n_pre)):
                break
        out.append(pp.tolist())
    return out


@torch.no_grad()
def run_dep(T):
    """F / S / M: the fixed-weight prefix-order dependency (module docstring)."""
    m = T.inner
    if m.rr_mode != 'none':
        raise RuntimeError('dep: F / S / M models (no repeated retrieval)')
    N = int(m.num_patches)
    n_pre = N // 2
    perms = prefix_perms(n_pre)
    base = Metric(T.task)
    mets = [Metric(T.task) for _ in perms]
    acc = [dict(m_num=0., m_den=0., s_num=0., s_den=0., a_num=0., a_den=0.) for _ in perms]
    for x, y in T.batches():
        p, n, org, ctx = T.tokens(x)
        E, x_neo, K, V = hippo_F(m, p, n, org)
        S, A, H = attend(m, E, x_neo, K, V)
        base.add(T.head(H, ctx), y)
        for j, pp in enumerate(perms):
            idx = torch.tensor(pp + list(range(n_pre, N)), device=n.device)
            x_p = m.neo_forward(n.index_select(0, idx), org)[1]          # Neocortex on [permuted prefix; same later tokens]
            x_mix = torch.cat([x_neo[:n_pre], x_p[n_pre:]], 0)          # only the later tokens' queries are replaced
            S_, A_, H_ = attend(m, E, x_mix, K, V)
            mets[j].add(T.head(H_, ctx), y)
            a = acc[j]
            a['m_num'] += float(((x_p[n_pre:] - x_neo[n_pre:]) ** 2).sum()); a['m_den'] += float((x_neo[n_pre:] ** 2).sum())
            a['s_num'] += float(((S_[..., n_pre:, :] - S[..., n_pre:, :]) ** 2).sum()); a['s_den'] += float((S[..., n_pre:, :] ** 2).sum())
            a['a_num'] += float(((A_[:, :, n_pre:] - A[:, :, n_pre:]) ** 2).sum()); a['a_den'] += float((A[:, :, n_pre:] ** 2).sum())
    b = base.result()
    rows = []
    for j, pp in enumerate(perms):
        r = mets[j].result()
        a = acc[j]
        row = dict(perm=pp, metric=r, mem_rel=math.sqrt(a['m_num'] / max(a['m_den'], 1e-300)),
                   score_rel=math.sqrt(a['s_num'] / max(a['s_den'], 1e-300)), attn_rel=math.sqrt(a['a_num'] / max(a['a_den'], 1e-300)))
        if T.task == 'mitbih':
            row['flip'] = float((mets[j].preds() != base.preds()).float().mean())
        rows.append(row)
    return dict(n_tokens=N, n_pre=n_pre, base=b, perms=rows)


def write_val_result(run, res, reeval=False):
    """MIT-BIH: <run>/log/final+result.csv and full_precision.json of the validation split (the repository's logging convention;
    split = val; the training never writes these files under --val_only 1). MODI 2026-12-27 (Codex CC-05 / re-evaluation): when both
    files exist (an earlier evaluation of the same run wrote them) they are compared, never rewritten: the csv must be byte-identical
    and the json equal, else the evaluation fails; one of the two alone -> failure. Returns 'written' / 'identical'."""
    import csv
    import io
    b, e = res['base'], res['energy']
    paths = [os.path.join(run, 'log', f) for f in ('final+result.csv', 'full_precision.json')]
    have = [os.path.exists(q) for q in paths]
    if reeval and not all(have):                                       # MODI 2026-12-27 (Codex CD-03): a re-evaluation never writes
        print(f'{run}: --reeval 1 but the stored {[q for q, h in zip(paths, have) if not h]} missing', file=sys.stderr, flush=True)
        sys.exit(4)
    if any(have) and not all(have):
        raise SystemExit(f'{run}: only one of final+result.csv / full_precision.json exists')
    head = ['split', 'weights', 'f1', 'tot_acc'] + [f'f1_{i}' for i in range(N_CLASSES)] + [f'acc{i}' for i in range(N_CLASSES)] + \
        ['n', 'total_op_M', 'AC_op_M', 'MAC_op_M', 'params_M', 'syops_firing_rate', 'syn_energy_uJ'] + list(e['neuron'])
    row = ['val', 'last epoch (model_state/best+model.pt)', f"{b['f1']:.6f}", f"{b['tot_acc']:.6f}"] + [f'{v:.6f}' for v in b['f1_c']] + \
        [f'{v:.6f}' for v in b['acc_c']] + [str(b['n']), f"{e['total_op'] / 1e6:.4f}", f"{e['ac_op'] / 1e6:.4f}", f"{e['mac_op'] / 1e6:.4f}",
                                             f"{e['params'] / 1e6:.6f}", f"{e['syops_firing_rate']:.6f}", f"{e['syn_energy_uJ']:.6f}"] + \
        [f'{v:.6f}' if isinstance(v, float) else str(v) for v in e['neuron'].values()]
    sio = io.StringIO(newline='')
    w = csv.writer(sio); w.writerow(head); w.writerow(row)
    fp = dict(split='val', base=b, energy=e, rr_mode=res['rr_mode'], n_tokens=res['n_tokens'], params=res['params'])
    if all(have):
        same_csv = open(paths[0], newline='').read() == sio.getvalue()
        same_fp = json.load(open(paths[1])) == json.loads(json.dumps(fp, allow_nan=False))
        if not (same_csv and same_fp):
            if reeval:                                                 # CD-03: recorded (eval.json), then exit 3 (no retry)
                print(f'{run}: differs from the stored final+result.csv ({same_csv}) / full_precision.json ({same_fp})', file=sys.stderr)
                return 'differs'
            raise SystemExit(f'{run}: this evaluation differs from the stored final+result.csv ({same_csv}) / full_precision.json ({same_fp})')
        return 'identical'
    with open(paths[0], 'w', newline='') as f:
        f.write(sio.getvalue())
    with open(paths[1], 'w') as f:
        json.dump(fp, f, indent=1, allow_nan=False)
    return 'written'


# ---------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--task', required=True, choices=('mitbih', 'ett'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--data', default=None)
    ap.add_argument('--analyses', default='base,energy')
    ap.add_argument('--job', default=None, help='MODI 2026-12-27 (Codex CC-14): the manifest job id (recorded)')
    ap.add_argument('--source', default=None, help='the source commit of this code (recorded)')
    ap.add_argument('--manifest_sha', default=None, help='sha256 of the manifest (recorded)')
    ap.add_argument('--reeval', type=int, choices=[0, 1], default=0,
                    help='MODI 2026-12-27 (Codex CD-03): 1 = a re-evaluation of a MIT-BIH run evaluated before: the stored final+result.csv / '
                         'full_precision.json must exist (else exit 4, nothing evaluated) and agree (else eval.json with val_result_files '
                         "'differs' and exit 3); never writes them")
    a = ap.parse_args()
    want = [s for s in a.analyses.split(',') if s]
    bad = [s for s in want if s not in ('base', 'energy', 'rsweep', 'events', 'zeroshot', 'dep')]
    if bad or len(set(want)) != len(want):
        raise SystemExit(f'--analyses: unknown or repeated {bad or want}')
    if os.path.exists(a.out):
        raise SystemExit(f'{a.out} exists (one evaluation per attempt)')
    if a.reeval:
        if a.task != 'mitbih' or not {'base', 'energy'} <= set(want):
            raise SystemExit('--reeval 1: MIT-BIH with the base and energy analyses only')
        miss = [f for f in ('final+result.csv', 'full_precision.json') if not os.path.exists(os.path.join(a.run, 'log', f))]
        if miss:
            print(f'--reeval 1: {a.run}: the stored {miss} missing (nothing evaluated)', file=sys.stderr, flush=True)
            sys.exit(4)
    t0 = time.time()
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':16:8')
    torch.use_deterministic_algorithms(True)
    T = Task(a.run, a.task, a.data)
    m = T.inner
    import hashlib
    res = dict(eval_version='v2', job=a.job, source=a.source, manifest_sha=a.manifest_sha,
               eval_sha=hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest(),
               run=os.path.realpath(a.run), task=a.task, rr_mode=m.rr_mode, rr_r=m.rr_r, rr_alpha=m.rr_alpha,
               trained_depth=(rr.depth(m) if m.rr_mode != 'none' else 0),   # MODI (CC-14): extra searches in training (F / inj: 0)
               seed=int(T.args.seed), data_read=T.data_read,
               n_tokens=int(m.num_patches), params=int(sum(p.numel() for p in T.model.parameters() if p.requires_grad)),
               analyses=want, val_split='mitbih: StratifiedKFold(5, shuffle, rs 42) fold 0 of the training file' if a.task == 'mitbih'
               else 'ett: the val border of the data provider (train-statistics standardisation)')
    if 'base' in want:
        res['base'], _ = run_base(T)
    if 'energy' in want:
        res['energy'] = run_energy(T)
        if m.rr_mode in ('fb', 'nou'):
            res['energy_r0'] = run_energy(T, rsel=0)
    if 'rsweep' in want:
        if m.rr_mode not in ('fb', 'nou'):
            raise SystemExit('rsweep: fb / nou models only')
        res['rsweep'] = {str(r): run_base(T, rsel=r)[0] for r in R_SWEEP}
    if 'zeroshot' in want:
        if m.rr_mode != 'none':
            raise SystemExit('zeroshot: F (rr_mode none) only')
        rr.check_model(m)
        m.rr_mode, m.rr_r, m.rr_alpha = 'fb', 1, 0.25
        try:
            res['zeroshot_fb'] = {str(r): run_base(T, rsel=r)[0] for r in (1, 2, 3, 4, 5)}
        finally:
            m.rr_mode, m.rr_r, m.rr_alpha = 'none', 1, 0.25
    if 'events' in want:
        res['events'] = run_events(T)
    if 'dep' in want:
        res['dep'] = run_dep(T)
    if a.task == 'mitbih' and 'base' in want and 'energy' in want:
        res['val_result_files'] = write_val_result(a.run, res, reeval=bool(a.reeval))
    res['reeval'] = int(a.reeval)
    res['time_s'] = time.time() - t0
    tmp = a.out + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(res, f, indent=1, allow_nan=False)
    os.replace(tmp, a.out)
    print(f'eval_qa36 done in {res["time_s"]:.0f}s -> {a.out}', flush=True)
    if res.get('val_result_files') == 'differs':
        sys.exit(3)


if __name__ == '__main__':
    main()
