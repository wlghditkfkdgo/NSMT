"""MODI 2026-12-28 (qa37 / E39; pre-registered in docs/MODI_PROJECT_LOG.md): validation-only analyses of trained MIT-BIH runs.

Never opens a test file: eval_qa36 sets dataloader.VAL_ONLY before any data is read (create_loader then refuses train=False and any
file named *test*). Reads model_state/{config.pt, best+model.pt} of a stored run and the training csv; never the run's result files.

  --mode p0   fixed-weight decomposition of the score change caused by a permuted prefix (stored qa36 F / S / M runs, no position bias)
  --mode p1   evaluation of one run under given Neocortex token orders (the new fixed-order runs X and the stored controls)

P0. As eval_qa36 'dep': the first n_pre = N // 2 Neocortex input tokens are permuted (the 5 stored permutations), the Neocortex runs on
that sequence, and only the queries of later tokens are replaced; E, K, V, the earlier queries and every weight stay. For one query row
(T_h step, beat, head, query token) S = the N scores of the original, S' = those of the permuted prefix:
      S = mu 1 + d,  S' = mu' 1 + d'      (mu = mean over the N keys; computed in float64, the mixed row is cast back to float32)
  state   mean over keys   deviation                     read as
  orig    mu               d                             the original prediction
  full    mu'              d'                            the whole query replaced (= the stored 'dep')
  dev     mu               d'                            from orig: deviation replaced;  from full: mean restored
  mean    mu'              d                             from orig: mean replaced;       from full: deviation restored
  dir     mu               |d| d'/|d'|                   from orig: direction of the deviation replaced, its norm kept
  mag     mu               |d'| d/|d|                    from orig: norm of the deviation replaced, its direction kept
  rdir    mu'              |d'| d/|d|                    from full: direction restored
  rmag    mu'              |d| d'/|d'|                   from full: norm restored
Rows with |d| or |d'| at 0 (<= ZERO_REL times the larger row norm of S, S') are left at the start point in dir / mag / rdir / rmag (the
same rows on both sides); their share is recorded. The mixed scores give the current A = S V in front of the attention neuron; the
attention neuron (from its zero state) and everything after it are computed again.
Same-size control of a state X reached from Y (Y = orig, or full for the restorations): A_Y + roll(A_X - A_Y, s) over the D channels,
s = 96, 192, 288 (2 / 4 / 6 heads of 48 channels): the same size per step, beat and token, on other channels.
Target sets (which later query tokens are replaced; per beat): all; wave = tokens with at least one nonzero input sample; blank = tokens
whose samples are all zero; com = tokens whose newest 8 samples hold a nonzero sample (the same positions in every cell; = wave at 8/8).
Same current spike (auxiliary, F and S): z, z' = the last Neocortex layer's spikes; same48 = heads whose 48 spikes agree in z and z';
diff48 = the other heads; same384 = tokens whose 384 spikes agree: only those rows are replaced (sets all and wave).
Outputs: <out>/p0.json (checks, sizes, confusion matrices) and <out>/p0_raw.npz (labels, beat lengths, predictions, cross-entropies).
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import eval_qa36 as e36                                                # noqa: E402  (sets dataloader.VAL_ONLY)
import retrieval as rr                                                 # noqa: E402
from spikingjelly.clock_driven import functional                      # noqa: E402

SHIFTS = (96, 192, 288)
ZERO_REL = 1e-6
STATES = ('full', 'dev', 'mean', 'dir', 'mag', 'rdir', 'rmag')
FWD = ('full', 'dev', 'mean', 'dir', 'mag')                            # from orig
REV = {'mean': 'dev', 'dev': 'mean', 'dir': 'rdir', 'mag': 'rmag'}     # restored part -> the state reached from full
SPK_STATES = ('full', 'dev', 'dir')
SPK_CTL = ('full', 'dir')
SPK_MASKS = ('same48', 'diff48', 'same384')
N_VAL = 15323


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------------------- P0: decomposition
def decompose(S, S2):
    """float32 score rows S, S2 [..., N] -> {state: float32 rows}, ok [..., 1] (both deviations nonzero), and size statistics parts."""
    a, b = S.double(), S2.double()
    mu, mu2 = a.mean(-1, keepdim=True), b.mean(-1, keepdim=True)
    d, d2 = a - mu, b - mu2
    nd, nd2 = d.norm(dim=-1, keepdim=True), d2.norm(dim=-1, keepdim=True)
    tol = ZERO_REL * torch.maximum(a.norm(dim=-1, keepdim=True), b.norm(dim=-1, keepdim=True))
    ok = (nd > tol) & (nd2 > tol)
    u = d / torch.where(ok, nd, torch.ones_like(nd))
    u2 = d2 / torch.where(ok, nd2, torch.ones_like(nd2))
    out = {'full': mu2 + d2, 'dev': mu + d2, 'mean': mu2 + d,
           'dir': torch.where(ok, mu + nd * u2, a), 'mag': torch.where(ok, mu + nd2 * u, a),
           'rdir': torch.where(ok, mu2 + nd2 * u, b), 'rmag': torch.where(ok, mu2 + nd * u2, b)}
    return {k: v.float() for k, v in out.items()}, ok, dict(mu=mu, mu2=mu2, d=d, d2=d2, nd=nd, nd2=nd2, u=u, u2=u2)


def tail(T, E, A, ctx=None):
    """retrieval.block_out + the head, returning (logits, attention-neuron spikes): the same operations in the same order."""
    m = T.inner
    blk = m.data_block[0]
    s = blk.ssa
    sp = s.attn_lif(A)
    a = s.proj_linear(sp)
    x = E * (1. - a)
    H = x * (1. - blk.mlp(x))
    return T.head(H, ctx), sp


def last_nonzero(x):
    """x [B, L] -> the length up to the last nonzero sample (0: none)."""
    nz = x != 0
    L = x.shape[1]
    idx = torch.arange(1, L + 1, device=x.device)
    return (nz * idx).amax(1)


def plan_keys(cond, cell):
    """the registered list of (key) evaluated per permutation."""
    sets = ['all', 'wave', 'blank'] + ([] if cell == 'c8s8' else ['com'])
    keys = []
    for z in sets:
        for k in STATES:
            keys.append(f'{z}|{k}')
        if cond == 'M':
            continue
        for k in FWD:
            keys += [f'{z}|c_{k}#{s}' for s in SHIFTS]
        for k in REV:
            keys += [f'{z}|cr_{k}#{s}' for s in SHIFTS]
    if cond != 'M':
        for z in ('all', 'wave'):
            for w in SPK_MASKS:
                keys += [f'{z}.{w}|{k}' for k in SPK_STATES]
                for k in SPK_CTL:
                    keys += [f'{z}.{w}|c_{k}#{s}' for s in SHIFTS]
    return sets, keys


@torch.no_grad()
def run_p0(T, cond, cell, ref, max_batches=0):
    m = T.inner
    ssa = m.data_block[0].ssa
    if m.rr_mode != 'none' or ssa.pe or not e36.dual(m) or getattr(ssa, 'q_direct', False) is not True:
        raise SystemExit('p0: stored qa36 F / S / M runs (direct query, no position bias, one search) only')
    N, D, heads = int(m.num_patches), m.encoding.embed_dim, ssa.num_heads
    n_pre = N // 2
    P = int(m.patch_size)
    perms = e36.prefix_perms(n_pre)
    if N != 24 or int(m.stride) != 8 or cell != f'c{P}s8' or [r['perm'] for r in ref['dep']['perms']] != perms:
        raise SystemExit(f'p0: cell {cell} / N {N} / stride {m.stride} / the stored permutations do not agree')
    sets, keys = plan_keys(cond, cell)
    kid = {k: i for i, k in enumerate(keys)}
    npm = len(perms)
    dev = T.args.device
    pred = np.full((len(keys), npm, N_VAL), -1, np.int8)
    ce = np.full((len(keys), npm, N_VAL), np.nan, np.float32)
    pred0, ce0, lab = np.full(N_VAL, -1, np.int8), np.full(N_VAL, np.nan, np.float32), np.full(N_VAL, -1, np.int8)
    pred_id = np.full((len(STATES), N_VAL), -1, np.int8)
    meta = {k: np.full(N_VAL, -1, np.int16) for k in ('length', 'n_wave', 'n_blank', 'n_com', 'n_zero_before_end', 'pre_blank')}
    eqn = np.zeros((2, npm, N_VAL), np.int16)                          # per beat: later heads with 48 equal spikes, tokens with 384
    eqw = np.zeros((2, npm, N_VAL), np.int16)                          # the same on the wave tokens
    # sums over rows / tokens; index: [permutation][set]
    acc = {z: [dict() for _ in perms] for z in sets + ['all.same48', 'all.diff48', 'wave.same48', 'wave.diff48']}

    def add(d, **kw):
        for k, v in kw.items():
            d[k] = d.get(k, 0.) + float(v)
    chk = dict(own_equal=True, own_max=0., recompose_orig_equal=True, recompose_full_equal=True, id_logit_max={k: 0. for k in STATES},
               id_pred_changes={k: 0 for k in STATES}, id_score_max=0., mem_max=0., score_max=0., ctl_norm_rel_max=0., norm_keep_rel_max=0.)
    m.time_block._keep_spk = True
    c0 = 0
    for bi, (x, y) in enumerate(T.batches()):
        if max_batches and bi >= max_batches:
            break
        B = x.shape[0]
        sl = slice(c0, c0 + B)
        c0 += B
        p, n, org, ctx = T.tokens(x)
        E, x_neo, K, V = e36.hippo_F(m, p, n, org)
        z0 = m.time_block._last_spk
        S, A, H = e36.attend(m, E, x_neo, K, V)
        out0 = T.head(H, ctx)
        own = T.own_forward(x)
        chk['own_equal'] &= bool(torch.equal(own, out0))
        chk['own_max'] = max(chk['own_max'], float((own - out0).abs().max()))
        o2, sp0 = tail(T, E, A, ctx)
        if not torch.equal(o2, out0):
            raise RuntimeError('tail() differs from block_out + head')
        lab[sl], pred0[sl] = y.cpu().numpy(), out0.argmax(-1).cpu().numpy()
        ce0[sl] = F.cross_entropy(out0, y, reduction='none').cpu().numpy()
        # beats: length, blank tokens (from the tokens the network reads)
        raw = (x if x.dim() == 2 else x[:, 0])
        ln = last_nonzero(raw)
        blank = (n[:, :, 0, :] == 0).all(-1).t()                       # [B, N]
        start = torch.arange(N, device=dev) * 8 + 8 - P                # first sample of the token's window (raw coordinates)
        rp = torch.cat([raw, raw[:, -1:].expand(-1, N * 8 - raw.shape[1])], 1)   # the end padding of the tokenizer (last sample repeated)
        newest = (rp.reshape(B, N, 8) != 0).any(-1)                    # [B, N]
        later = torch.arange(N, device=dev) >= n_pre
        Z = dict(all=later.expand(B, N), wave=later & ~blank, blank=later & blank, com=later & newest)
        if cell == 'c8s8' and not torch.equal(Z['com'], Z['wave']):
            raise RuntimeError('8/8: com != wave')
        for k, v in (('length', ln), ('n_wave', Z['wave'].sum(1)), ('n_blank', Z['blank'].sum(1)), ('n_com', Z['com'].sum(1)),
                     ('n_zero_before_end', (blank & (start < ln.unsqueeze(1))).sum(1)), ('pre_blank', (blank & ~later).sum(1))):
            meta[k][sl] = v.cpu().numpy()

        def states_of(x_mix):
            q = rr.query_of(m, x_mix, E.shape[0])
            S2 = rr.scores_of(m, q, K)
            st, ok, parts = decompose(S, S2)
            return S2, st, ok, parts, {k: rr.attn_current(v, V) for k, v in st.items()}
        # identity control: the same path with the unpermuted prefix (every state must give the original output)
        x_i = m.neo_forward(n.index_select(0, torch.arange(N, device=dev)), org)[1]
        S2, st, ok, _, As = states_of(torch.cat([x_neo[:n_pre], x_i[n_pre:]], 0))
        chk['recompose_orig_equal'] &= bool(torch.equal(st['full'], S))
        chk['id_score_max'] = max(chk['id_score_max'], float((S2 - S).abs().max()))
        for i, k in enumerate(STATES):
            o, _ = tail(T, E, torch.where(Z['all'].view(1, B, N, 1), As[k], A), ctx)
            chk['id_logit_max'][k] = max(chk['id_logit_max'][k], float((o - out0).abs().max()))
            pi = o.argmax(-1).cpu().numpy()
            pred_id[i, sl] = pi
            chk['id_pred_changes'][k] += int((pi != pred0[sl]).sum())

        for j, pp in enumerate(perms):
            idx = torch.tensor(pp + list(range(n_pre, N)), device=dev)
            x_p = m.neo_forward(n.index_select(0, idx), org)[1]
            z1 = m.time_block._last_spk
            x_mix = torch.cat([x_neo[:n_pre], x_p[n_pre:]], 0)
            S2, st, ok, pt, As = states_of(x_mix)
            chk['recompose_full_equal'] &= bool(torch.equal(st['full'], S2))
            chk['mem_max'] = max(chk['mem_max'], float((x_p[n_pre:] - x_neo[n_pre:]).abs().max()))
            chk['score_max'] = max(chk['score_max'], float((S2 - S)[..., n_pre:, :].abs().max()))
            eq = (z0 == z1)[:, :, 0].permute(1, 0, 2).reshape(B, N, heads, D // heads).all(-1)   # [B, N, heads]
            eqa = eq.all(-1)
            for tgt, zz in ((eqn, Z['all']), (eqw, Z['wave'])):
                tgt[0, j, sl] = (eq & zz.unsqueeze(-1)).sum((1, 2)).cpu().numpy()
                tgt[1, j, sl] = (eqa & zz).sum(1).cpu().numpy()
            # sizes (rows of the target sets): mean part / deviation part of the score change, direction and norm of the deviation
            dmu2 = (N * (pt['mu2'] - pt['mu']) ** 2)[..., 0]                         # [T, B, h, N]
            dd2 = ((pt['d2'] - pt['d']) ** 2).sum(-1)
            s2, s22 = (S.double() ** 2).sum(-1), (N * pt['mu'] ** 2)[..., 0]
            cos = (pt['u'] * pt['u2']).sum(-1)
            okr = ok[..., 0]
            lr = torch.log(torch.where(okr, pt['nd2'][..., 0] / torch.where(okr, pt['nd'][..., 0], torch.ones_like(pt['nd'][..., 0])),
                                       torch.ones_like(s2)))
            rowm = {z: Z[z].view(1, B, 1, N) for z in sets}
            for z in ('all', 'wave'):
                rowm[f'{z}.same48'] = (eq & Z[z].unsqueeze(-1)).permute(0, 2, 1).unsqueeze(0)
                rowm[f'{z}.diff48'] = (~eq & Z[z].unsqueeze(-1)).permute(0, 2, 1).unsqueeze(0)
            for z, r in rowm.items():
                g = r.expand_as(s2)
                add(acc[z][j], rows=g.sum(), rows_ok=(g & okr).sum(), d_mean=(dmu2 * g).sum(), d_dev=(dd2 * g).sum(), s_all=(s2 * g).sum(),
                    s_mean=(s22 * g).sum(), cos_sum=(cos * (g & okr)).sum(), logratio_sum=(lr * (g & okr)).sum(),
                    dev_norm2=((pt['nd'][..., 0] ** 2) * g).sum(), dev_norm2_p=((pt['nd2'][..., 0] ** 2) * g).sum())
            chk['norm_keep_rel_max'] = max(chk['norm_keep_rel_max'], float(
                ((st['dir'].double() - st['dir'].double().mean(-1, keepdim=True)).norm(dim=-1) - pt['nd'][..., 0]).abs().max() /
                pt['nd'].max().clamp_min(1e-30)))
            mk = {z: Z[z].view(1, B, N, 1) for z in sets}

            def ev(key, A_mix, stat=None):
                o, sp = tail(T, E, A_mix, ctx)
                if not bool(torch.isfinite(o).all()):
                    raise RuntimeError(f'non-finite logits: {key}')
                i = kid[key]
                pred[i, j, sl] = o.argmax(-1).cpu().numpy()
                ce[i, j, sl] = F.cross_entropy(o, y, reduction='none').cpu().numpy()
                if stat is not None:
                    z, k = stat
                    g = mk[z]
                    add(acc[z][j], **{f'a_num_{k}': (((A_mix - A) ** 2) * g).sum(), f'spk_chg_{k}': ((sp != sp0) & g).sum()})
            for z in sets:
                g = mk[z]
                add(acc[z][j], a_den=((A ** 2) * g).sum(), tok=Z[z].sum(), spk_on=(sp0 * g).sum())
                Am = {k: torch.where(g, As[k], A) for k in STATES}
                for k in STATES:
                    ev(f'{z}|{k}', Am[k], (z, k))
                if cond == 'M':
                    continue
                for k in FWD:
                    dA = Am[k] - A
                    for s in SHIFTS:
                        Ac = A + torch.roll(dA, s, dims=-1)
                        ev(f'{z}|c_{k}#{s}', Ac, (z, f'c_{k}#{s}'))
                        if z == 'all':
                            a_, b_ = float(((Ac - A) ** 2).sum()), float((dA ** 2).sum())
                            chk['ctl_norm_rel_max'] = max(chk['ctl_norm_rel_max'], abs(a_ - b_) / max(b_, 1e-30))
                for k, st_ in REV.items():
                    dA = Am[st_] - Am['full']
                    for s in SHIFTS:
                        ev(f'{z}|cr_{k}#{s}', Am['full'] + torch.roll(dA, s, dims=-1))
            if cond != 'M':
                chan = eq.repeat_interleave(D // heads, dim=-1).unsqueeze(0)      # [1, B, N, D]: head h = channels 48 h .. 48 h + 47
                for z in ('all', 'wave'):
                    wm = {'same48': mk[z] & chan, 'diff48': mk[z] & ~chan, 'same384': mk[z] & eqa.view(1, B, N, 1)}
                    for w in SPK_MASKS:
                        for k in SPK_STATES:
                            Aw = torch.where(wm[w], As[k], A)
                            ev(f'{z}.{w}|{k}', Aw)
                            if k in SPK_CTL:
                                for s in SHIFTS:
                                    ev(f'{z}.{w}|c_{k}#{s}', A + torch.roll(Aw - A, s, dims=-1))
        functional.reset_net(T.model)
    m.time_block._keep_spk = False
    m.time_block._last_spk = None
    nb = c0
    if not max_batches and nb != N_VAL:
        raise RuntimeError(f'{nb} validation beats, not {N_VAL}')
    arr = dict(pred=pred[..., :nb], ce=ce[..., :nb], pred0=pred0[:nb], ce0=ce0[:nb], label=lab[:nb], pred_id=pred_id[:, :nb],
               eq_all=eqn[..., :nb], eq_wave=eqw[..., :nb], **{k: v[:nb] for k, v in meta.items()})
    return keys, arr, dict(sets=sets, perms=perms, n_pre=n_pre, n=nb, checks=chk, sizes=acc)


def conf_of(y, p):
    return np.bincount(y.astype(np.int64) * e36.N_CLASSES + p.astype(np.int64), minlength=e36.N_CLASSES ** 2).reshape(5, 5)


def p0_main(a):
    ref = json.load(open(a.ref))
    T = e36.Task(a.run, 'mitbih', a.data)
    if int(T.args.seed) != a.seed or bool(getattr(T.args, 'neo_shuffle', False)) != (a.cond == 'S') or \
            bool(getattr(T.args, 'neo_memoryless', False)) != (a.cond == 'M') or int(getattr(T.args, 'neo_shuffle_fixed', -1)) != -1:
        raise SystemExit(f'p0: the run is not {a.cond} seed {a.seed}')
    if os.path.realpath(ref['run']) != os.path.realpath(a.run):
        raise SystemExit(f'p0: the reference evaluation belongs to {ref["run"]}')
    keys, arr, info = run_p0(T, a.cond, a.cell, ref, a.max_batches)
    res = dict(eval_version='qa37-p0', job=a.job, source=a.source, eval_sha=sha256(os.path.abspath(__file__)),
               eval_qa36_sha=sha256(os.path.join(HERE, 'eval_qa36.py')), run=os.path.realpath(a.run), cond=a.cond, cell=a.cell, seed=a.seed,
               weights_sha=sha256(os.path.join(a.run, 'model_state', 'best+model.pt')), ref=os.path.realpath(a.ref), ref_sha=sha256(a.ref),
               shifts=list(SHIFTS), zero_rel=ZERO_REL, keys=keys, **info)
    y = arr['label']
    if not a.max_batches:
        c0 = conf_of(y, arr['pred0'])
        res['conf_orig'] = c0.tolist()
        res['conf'] = {k: [conf_of(y, arr['pred'][i, j]).tolist() for j in range(len(info['perms']))] for i, k in enumerate(keys)}
        # reproduction of the stored qa36 evaluation: the confusion matrices of the original and of the whole replacement (set 'all')
        rep = dict(orig=bool(c0.tolist() == ref['dep']['base']['conf'] == ref['base']['conf']),
                   full=[bool(res['conf']['all|full'][j] == ref['dep']['perms'][j]['metric']['conf']) for j in range(len(info['perms']))])
        res['reproduces_qa36'] = rep
        if arr['pred'].min() < 0 or not np.isfinite(arr['ce']).all() or not (rep['orig'] and all(rep['full'])):
            res['failed'] = 'missing predictions or no reproduction of the stored evaluation'
    ck = res['checks']
    zero = a.cond == 'M'
    if not (ck['own_equal'] and ck['recompose_orig_equal'] and ck['recompose_full_equal'] and ck['id_score_max'] == 0.
            and sum(ck['id_pred_changes'].values()) == 0 and (not zero or (ck['score_max'] == 0. and ck['mem_max'] == 0.))):
        res['failed'] = (res.get('failed', '') + ' check').strip()
    return res, arr


# ---------------------------------------------------------------------------------------------------------------- P1: token orders
_LOAD = e36.load_args


def stored_args(run):
    """The arguments of a stored qa15 validation-stage run (trained with --mitbih_val and --test): evaluated here on the validation
    fold only, so val_only is set and test cleared on the loaded copy (dataloader.VAL_ONLY refuses the test file in any case)."""
    a = _LOAD(run)
    if not getattr(a, 'mitbih_val', False):
        raise SystemExit(f'{run}: not a validation-split run')
    a.val_only, a.test = 1, False
    return a


@torch.no_grad()
def own_eval(T):
    met = e36.Metric('mitbih')
    ce, lab = [], []
    for x, y in T.batches():
        o = T.own_forward(x)
        met.add(o, y)
        ce.append(F.cross_entropy(o, y, reduction='none').cpu())
        lab.append(y.cpu())
        functional.reset_net(T.model)
    return met.result(), met.preds().numpy().astype(np.int8), torch.cat(ce).numpy(), torch.cat(lab).numpy().astype(np.int8)


def p1_main(a):
    if a.stored:
        e36.load_args = stored_args
    T = e36.Task(a.run, 'mitbih', a.data)
    m = T.inner
    ts = getattr(m, 'neo_shuffle', None)
    N = int(m.num_patches)
    orders = [s for s in a.orders.split(',') if s]
    if (ts is None) != (orders == ['own']) and orders != ['own']:
        raise SystemExit('p1: other token orders need a --neo_shuffle run')
    if int(T.args.seed) != a.seed:
        raise SystemExit(f'p1: the run has seed {T.args.seed}')
    res = dict(eval_version='qa37-p1', job=a.job, source=a.source, eval_sha=sha256(os.path.abspath(__file__)), run=os.path.realpath(a.run),
               cond=a.cond, seed=a.seed, stored=int(a.stored), weights_sha=sha256(os.path.join(a.run, 'model_state', 'best+model.pt')),
               pe=int(getattr(T.args, 'ssa_pe', 1)), n_tokens=N, params=int(sum(p.numel() for p in T.model.parameters() if p.requires_grad)),
               fixed=int(getattr(T.args, 'neo_shuffle_fixed', -1)), rr_mode=m.rr_mode, orders={})
    own = ts.eval_perm.clone() if ts is not None else None
    arr = {}
    for o in orders:
        if o == 'id':
            ts.eval_perm = torch.arange(N)
        elif o != 'own':
            ts.eval_perm = torch.as_tensor(np.random.default_rng(int(o)).permutation(N))
        elif ts is not None:
            ts.eval_perm = own.clone()
        r, pr, ce, lab = own_eval(T)
        r['ce'] = float(ce.astype(np.float64).mean())
        r['ce_c'] = [float(ce[lab == c].astype(np.float64).mean()) for c in range(5)]
        r['perm'] = ts.eval_perm.tolist() if ts is not None else None
        res['orders'][o] = r
        arr[f'pred_{o}'], arr[f'ce_{o}'], arr['label'] = pr, ce, lab
    if ts is not None:
        ts.eval_perm = own
    res['base'] = {k: v for k, v in res['orders'][orders[0]].items() if k in ('f1', 'f1_c', 'acc_c', 'tot_acc', 'n', 'conf')}
    if a.energy:
        res['energy'] = e36.run_energy(T)
    if a.write_log:
        res['val_result_files'] = e36.write_val_result(a.run, res)
    return res, arr


# ---------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=('p0', 'p1'))
    ap.add_argument('--run', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True, help='the output folder (new)')
    ap.add_argument('--cond', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--cell', default='c8s8')
    ap.add_argument('--ref', default=None, help='p0: the stored qa36 eval.json of this run')
    ap.add_argument('--orders', default='own', help='p1: own | id | k (default_rng(k).permutation(N)), comma-separated; the first is the base')
    ap.add_argument('--stored', type=int, default=0, choices=(0, 1), help='p1: 1 = a stored qa15 validation-stage run')
    ap.add_argument('--energy', type=int, default=0, choices=(0, 1))
    ap.add_argument('--write_log', type=int, default=0, choices=(0, 1), help="p1: write the run's log/final+result.csv (validation split)")
    ap.add_argument('--job', default=None)
    ap.add_argument('--source', default=None)
    ap.add_argument('--max_batches', type=int, default=0, help='p0 smoke: the first batches only; no metric is computed')
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f'{a.out} exists (one evaluation per folder)')
    t0 = time.time()
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':16:8')
    torch.use_deterministic_algorithms(True)
    res, arr = (p0_main if a.mode == 'p0' else p1_main)(a)
    res['time_s'] = time.time() - t0
    tmp = a.out.rstrip('/') + '.tmp'
    os.makedirs(tmp)
    np.savez_compressed(os.path.join(tmp, f'{a.mode}_raw.npz'), **arr)
    res['raw_sha'] = sha256(os.path.join(tmp, f'{a.mode}_raw.npz'))
    with open(os.path.join(tmp, f'{a.mode}.json'), 'w') as f:
        json.dump(res, f, indent=None, allow_nan=False)
    os.rename(tmp, a.out)
    print(f"eval_qa37 {a.mode} {a.cond} seed {a.seed}: {res['time_s']:.0f}s -> {a.out}" + (f" FAILED: {res['failed']}" if res.get('failed') else ''),
          flush=True)
    if res.get('failed'):
        sys.exit(3)


if __name__ == '__main__':
    main()
