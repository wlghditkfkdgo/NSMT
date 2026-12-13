"""MODI 2026-12-13 (qa13 pre-registration 2026-12-13 16:04 KST, section 7 '학습 없는 평가' and the post-training diagnostics of Codex
implementation audit D item 12; pre-registered separately in docs/MODI_PROJECT_LOG.md before it runs). No backbone retraining: every
model is a stored checkpoint selected by summarize_qa13_judge.build(grid_only=True) (the fail-closed audit of every stored and new row:
key sets, ranges, config.pt, weight files, shas). REPORT ONLY: no verdicts, no adoption; the judged quantities stay in the judge.

parts (task; models; what is measured)
  readout  request 3, MIT-BIH; pop LIF (나) trained with each query source (pre-reset membrane = stored flif-v1-mitbih-rd, post-reset
           membrane / spike = flif-v1-mitbih-rdo), seeds 42 / 7 / 2026. One forward per sample set records the last Neocortex neuron's
           input current; replaying that neuron gives all three readouts of the same trajectory within that checkpoint (Codex I P2: the
           three query-source models are separately trained checkpoints, so across them the trajectories differ) (gates: the model's own query source =
           its replayed readout; post = pre - theta * spike; q_bn input = the query source, bitwise). Per readout (and the raw current
           token as control): per-position recall probe R^2 at lags 2 / 3 / 4 (probe_mb.pp_r2, probe (c) samples: 16384 training beats
           fit, 8192 evenly spaced test beats scored), class probe (token mean, standardised ridge on one-hot labels, macro-F1 on the
           scored beats; pooling fixed in advance), distribution (per-channel std over beats x tokens, constant-channel share, mean |x|,
           firing rate, never-firing channel share). Own query source before / after q_bn (per-channel std, constant share, exact-zero
           share of the BN output). Attention additions per beat (q k^T and A v, attn_ops counting). Named 'linear decodability'.
  pe       request 5; relative position bias on: full / Neocortex-removed / memoryless / Spikformer(DE) (ETT 4 datasets x 3 seeds,
           MIT-BIH 3 seeds). Per attention module and head: constant part c = mean of the bias over the N x N query-key grid
           (occurrence-weighted), position part b - c. Test-time variants: learned (gate: = the RESULT metric), constant only,
           position part only, zero. ETT: 100 (MSE_variant / MSE_learned - 1) and the MAE form; MIT-BIH: macro-F1 difference (%p).
           Test-time interventions, not a causal decomposition (Codex A).
  tok      request 6, MIT-BIH, VAL=1 runs of flif-v1-mitbih-tok (9 conditions x 3 seeds): attention additions per beat, the attention
           output current (input of attn_lif; and of attn_bn when present: sum, square sum, |x| sum, max |x|, exact-zero share) and the
           attn_lif firing rate, on the 4096 evenly spaced test beats of cvp_eval (inputs only, no labels; diagnostics, not selection).
           syops energy from the RESULT rows.
  teps     request 1: learned offsets of the Neocortex branch time constants (teps: tau_k + tanh(eps_k), per neuron module); per
           neuron: fixed tau, eps, effective tau, |tanh eps| > 0.9 count (saturation), max |eps| (= movement from the start 0). The
           tauh rows are checked to carry the fixed 2 / 4 / 8 / 16 and no eps.
  kd       request 7: kd models (stored flif-v1-*-kd and the three kd ablations): on a fixed training sample (MIT-BIH 16384 beats,
           ETT 2048 windows; batches 512 / 64), training-mode forwards with BatchNorm in train mode and every Dropout off: decoder input
           firing rate, share of all-zero decoder input vectors, kd loss, lambda x kd, task loss as in training (MIT-BIH class-weighted
           cross-entropy with the whole training file's weights, ETT L1; Codex F P1), ratio; norms of the gradients of the task loss and of
           lambda x kd w.r.t. the trainable Neocortex parameters and their cosine (no optimizer step); kd target mean square and in-batch
           mean-prediction baselines. BatchNorm statistics restored and checked BEFORE the eval-mode pass (Codex F P1), which gives the
           same rate with the checkpoint BatchNorm. The order-shuffle model uses its native permutation policies (training: per sample,
           eval: fixed; recorded). Not run: the values during training (Codex I P2: only the stored checkpoint is read: forecasting = the
           best-validation checkpoint, classification = the stored last-epoch weights; linear probes are fitted separately on a
           training subset; the backbone's training trajectory is not measured).
Rows are checked when written and when read (schema, identity vs the judge's selection, RESULT row, weight sha256, gates, ranges;
Codex F P1); run() refuses a dirty checkout (Codex F P2). Codex I: the relative-position-bias RESULT gate is recomputed from the
learned metric and the selected RESULT row; module / neuron names and counts, heads, attn_bn presence and moment counts are checked
against the run's stored config (model_state/config.pt); the kd zero-gradient counts, cosine count, norms, parameter names, loss ratio
(None for a zero task loss) and class weights (recomputed from the recorded class counts) are checked for consistency; spike / moment
statistics are checked against each other; shard files are created exclusively. Codex J: module / neuron / parameter names must equal
those of the run's model rebuilt from its config and weights (expected(); the attention current count uses the model's T_h).
usage (classification folder): python qa13_diag.py --part P [--shard i --nshard n] | --summarize --part P | --smoke --part P --task
mit|ett --cond C --dir RUN_DIR (smoke: one model, printed, nothing written, RESULT gates not checked)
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
FCD = os.path.join(HERE, '..', 'forecasting')
sys.path.insert(0, HERE)
sys.path.insert(1, FCD)
import cvp_eval as C  # noqa: E402
import probe_mb as PM  # noqa: E402
import probe_recall as PR  # noqa: E402
import order_eval_rand as OR  # noqa: E402
import order_eval_ordctl as OC  # noqa: E402
from layers import SSA_rel_scl  # noqa: E402
from neurons import LIFNeuron  # noqa: E402
from spikingjelly.clock_driven import functional  # noqa: E402

DEV = 'cuda'
OUTD = os.path.join(C.FC, 'flif-v1-qa13-diag')
LAGS = (2, 3, 4)
E_AC_UJ = 0.9e-6
TOL_REPLAY = 1e-5
PARTS = dict(
    readout=[('mit', 'stored', 'base'), ('mit', 'flif-v1-mitbih-rdo', 'memr'), ('mit', 'flif-v1-mitbih-rdo', 'spkd')],
    pe=[('ett', 'flif-v1-ett-pe1', k) for k in ('F1', 'U1', 'M1')] + [('ett', 'flif-v1-ett-pe1sf', 'D1')]
    + [('mit', 'flif-v1-mitbih-pe1', k) for k in ('F1', 'U1', 'M1')] + [('mit', 'flif-v1-mitbih-pe1sf', 'D1')],
    tok=[('mit', 'flif-v1-mitbih-tok', k) for k in ('b11', 'n11', 'u11', 'p8', 'asm', 'e90', 'lp', 'lpn', 'lpu')],
    teps=[('ett', 'flif-v1-ett-teps', 'teps'), ('mit', 'flif-v1-mitbih-teps', 'teps'), ('ett', 'flif-v1-ett-tauh', 'ht'),
          ('mit', 'flif-v1-mitbih-tauh', 'ht')],
    kd=[('ett', 'stored', 'kd')] + [('ett', 'flif-v1-ett-kdabl', k) for k in ('kd_nml', 'kd_nshuf', 'kd_ntrep')]
    + [('mit', 'stored', 'kd')] + [('mit', 'flif-v1-mitbih-kdabl', k) for k in ('kd_nml', 'kd_nshuf', 'kd_ntrep')])
NEED = dict(readout=9, pe=60, tok=27, teps=30, kd=60)
READOUT = dict(base='memd', memr='memr', spkd='spkd')
TOKN = dict(b11=11, n11=11, u11=11, p8=46, asm=46, e90=46, lp=46, lpn=46, lpu=46)     # Codex F: expected Neocortex token counts
SEEDS = (42, 7, 2026)


def T64(x):
    return torch.as_tensor(x).to(DEV, torch.float64)


def walk_finite(x, path=''):
    if isinstance(x, dict):
        for k, v in x.items():
            walk_finite(v, f'{path}.{k}')
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            walk_finite(v, f'{path}[{i}]')
    elif isinstance(x, float) and not math.isfinite(x):
        raise RuntimeError(f'non-finite at {path}')


# ------------------------------------------------------------------------------------------------------------- selection
def select(part, res=None, cls=None):
    """[(task, suite, cond, ds, seed, dir, RESULT dict)] of one part from the judge's audited selection, in a fixed order."""
    import summarize_qa13_judge as Z
    import summarize_nqu as Q
    from summarize_hwd import rows as ett_rows
    res = res or C.FC
    cls = cls or C.RES
    Z.build(res, cls, grid_only=True)                                   # fail-closed audit of every row; fills Z.SEL
    rev = {}
    for su, specs in list(Z.ETT_NEW.items()) + list(Z.MIT_NEW.items()):
        for k, x in specs.items():
            rev[id(x)] = (su, k)
    for k, x in Z.STSP.items():
        rev[id(x)] = ('stored', k)
    raw = {}

    def result(task, su, p):
        if (task, su) not in raw:
            rr = ett_rows(res, su) if task == 'ett' else Q.parse_cls(os.path.join(cls, su, 'raw.txt'))
            raw[(task, su)] = {d.get('dir'): d for d in rr}
        d = raw[(task, su)].get(p)
        if d is None:
            raise RuntimeError(f'{su}: no RESULT row for {p}')
        return d
    want = set(PARTS[part])
    out = []
    for task in ('ett', 'mit'):
        for su, x, ds, s, p in Z.SEL[task]:
            src, k = rev[id(x)]
            if (task, src, k) in want:
                out.append((task, su, k, ds, int(s), p, result(task, su, p)))
    out.sort(key=lambda r: (r[0], r[1], r[2], r[3], SEEDS.index(r[4])))
    if len(out) != NEED[part] or len({r[5] for r in out}) != len(out):
        raise RuntimeError(f'{part}: {len(out)} selected rows (want {NEED[part]}) or shared folders')
    for task, su, k, ds, s, p, d in out:
        if int(d.get('seed')) != s or (task == 'ett' and d.get('ds') != ds):
            raise RuntimeError(f'{su} {k} {ds} {s}: RESULT row key mismatch')
        if p not in Z.MAN or not Z.MAN[p]:
            raise RuntimeError(f'{su} {k} {ds} {s}: no weight sha256 from the judge')
        MANS[p] = dict(Z.MAN[p])                                         # Codex F P1: weight file sha256 per run folder (judge)
    return out


MANS = {}


def source_clean():
    """Codex F P2 / G P2: the evaluation sha means something only if the code that runs is the commit's: every tracked .py / .sh under
    NSMT/nsmt_flif_v1 and NSMT/scripts equals HEAD, this file is tracked, and no untracked .py lies outside runtime-output folders
    (path components results / log / queues / assessment / __pycache__)."""
    import subprocess
    top = subprocess.run(['git', '-C', HERE, 'rev-parse', '--show-toplevel'], capture_output=True, text=True, check=True).stdout.strip()
    spec = ['NSMT/nsmt_flif_v1/*.py', 'NSMT/nsmt_flif_v1/*.sh', 'NSMT/scripts/*.py', 'NSMT/scripts/*.sh']
    if subprocess.run(['git', '-C', top, 'diff', '--quiet', 'HEAD', '--'] + spec).returncode != 0:
        raise RuntimeError('tracked code differs from HEAD')
    me = os.path.relpath(os.path.abspath(__file__), top)
    if subprocess.run(['git', '-C', top, 'ls-files', '--error-unmatch', me], capture_output=True).returncode != 0:
        raise RuntimeError(f'{me} is not tracked')
    u = subprocess.run(['git', '-C', top, 'ls-files', '--others', '--exclude-standard', '--', 'NSMT/nsmt_flif_v1', 'NSMT/scripts'],
                       capture_output=True, text=True, check=True).stdout.split()
    skip = {'results', 'log', 'queues', 'assessment', '__pycache__'}
    u = [f for f in u if f.endswith('.py') and not (set(f.split('/')) & skip)]
    if u:
        raise RuntimeError(f'untracked code files: {u[:4]}')
    return True


# ------------------------------------------------------------------------------------------------------------------ models
def build(task, d):
    if task == 'mit':
        m, body, a = OR.build('mb', d)
        return m, body, a
    m, body, a = OC.build(d)                                            # recipe checked (flat head, head dropout 0.1, head wd 10)
    return m, m.inner, a


def ctask(task):
    return 'mb' if task == 'mit' else 'ett'


def neo_neurons(body):
    emb = [n for n in body.encoding_neo.modules() if isinstance(n, LIFNeuron)]
    tb = [n for n in body.time_block.modules() if isinstance(n, LIFNeuron)]
    if len(emb) != 1 or len(tb) < 1 or any(type(n).__name__ != 'PopulationFLIF' for n in emb + tb):
        raise RuntimeError(f'{len(emb)} + {len(tb)} Neocortex neurons / types')
    return emb + tb


_TR = {}
_CN = {}


def mit_train(a):
    """(X [n, 187] float32, y [n] int64) of the training file as dataloader.create_loader prepares it (X checked = probe_mb.beats)."""
    if a.root_path not in _TR:
        from dataloader import create_loader
        dl, cn = create_loader(train=True, batch_size=PM.BATCH, num_classes=a.num_classes, data_root=a.root_path + '/5class_mitbih_train_7_187.csv',
                               train_val_ratio=None, data_window_size=187, sampling='None', num_workers=0)
        X = np.asarray(dl.dataset.x, dtype=np.float32)
        y = np.asarray(dl.dataset.y).reshape(-1).astype(np.int64)
        if not np.array_equal(X, PM.beats(a, 'train')) or len(y) != len(X):
            raise RuntimeError('training beats differ from probe_mb.beats')
        cn = torch.as_tensor(cn)
        if cn.numel() != a.num_classes or int(cn.sum()) != len(y) or any(int(cn[c]) != int((y == c).sum()) for c in range(a.num_classes)):
            raise RuntimeError(f'class counts {cn.tolist()} vs the labels')
        _TR[a.root_path] = (X, y)
        _CN[a.root_path] = cn
    return _TR[a.root_path]


def mit_class_weights(a):
    """Codex F P1: the training criterion's class weights, utils.get_class_weights of the whole training file's class counts (train.py,
    stored protocol without a validation fold), not re-estimated from the drawn subset."""
    if getattr(a, 'mitbih_val', False):
        raise RuntimeError('kd diagnostics: stored protocol (no validation fold) only')
    from utils import get_class_weights
    mit_train(a)
    return get_class_weights(class_num_samples=_CN[a.root_path]).to(DEV)


def mit_test(a):
    dl = OR.loader('mb', a)
    X = np.asarray(dl.dataset.x, dtype=np.float32)
    y = np.asarray(dl.dataset.y).reshape(-1).astype(np.int64)
    if not np.array_equal(X, PM.beats(a, 'test')) or len(y) != len(X):
        raise RuntimeError('test beats differ from probe_mb.beats')
    return X, y


def ett_train(a, n):
    from train_forecast import data_args
    from data_provider.data_factory import data_provider
    ds = data_provider(data_args(a, a), 'train')[0]
    idx = np.sort(np.random.default_rng(0).choice(len(ds), min(n, len(ds)), replace=False))
    xs, ys = [], []
    for i in idx:
        it = ds[int(i)]
        xs.append(torch.as_tensor(np.asarray(it[0]), dtype=torch.float32))
        ys.append(torch.as_tensor(np.asarray(it[1]), dtype=torch.float32)[-a.pred_len:])
    return torch.stack(xs), torch.stack(ys)


def ssa_modules(m):
    return [x for x in m.modules() if isinstance(x, SSA_rel_scl)]


_CFG = {}


def run_cfg(p):
    """Codex I P2: the selected run's stored config (model_state/config.pt), for the expected module structure in check_row (attention
    modules = num_layers, heads = num_heads, Neocortex neurons = 1 + time_num_layers, attn_bn, embed_dim, time_steps). Tests replace it."""
    if p not in _CFG:
        c = torch.load(os.path.join(p, 'model_state', 'config.pt'), map_location='cpu')
        _CFG[p] = c if isinstance(c, dict) else vars(c)
    return _CFG[p]


def attach_ops(m):
    ds = []
    for x in ssa_modules(m):
        x._op_counter = {}
        ds.append(x._op_counter)
    if not ds:
        raise RuntimeError('no attention module')
    return ds


def detach_ops(m):
    for x in ssa_modules(m):
        x._op_counter = None


def ops_summary(ds, n):
    if not all(c.get('kv_binary', False) for c in ds) or any(c.get('kv_cat_uncounted') for c in ds) or any(c.get('calls', 0) == 0 for c in ds):
        raise RuntimeError('attention counting: keys / values not 0 / 1, an uncounted term, or a module never called')
    qk, av = sum(c['qk'] for c in ds) / n, sum(c['av'] for c in ds) / n
    return dict(qk_per_sample=qk, av_per_sample=av, adds_per_sample=qk + av, attn_uJ=(qk + av) * E_AC_UJ)


# ----------------------------------------------------------------------------------------------------------- part readout
@torch.no_grad()
def capture_last(m, body, nl, X):
    """tokens [S, N, P], the last Neocortex neuron's input current [S, N, D], the Neocortex output o [S, N, D] and the q_bn input /
    output (channel-first [S, D, N] -> stored [S, N, D]) for beats X (float32 numpy), batches of probe_mb.BATCH."""
    cur, tok, out, qin, qout = [], [], [], [], []
    h1 = nl.register_forward_pre_hook(lambda mod, inp: cur.append(inp[0].detach().float().cpu()))
    qb = body.data_block[0].ssa.q_bn

    def qh(mod, inp, o):                                                  # returns None (a forward hook's value would replace o)
        qin.append(inp[0].detach().float().cpu()); qout.append(o.detach().float().cpu())
    h2 = qb.register_forward_hook(qh)
    orig = type(body).neo_forward.__get__(body)

    def nf(neo_in, org_seq=None):
        e, o = orig(neo_in, org_seq)
        tok.append(neo_in[:, :, 0].detach().float().cpu()); out.append(o[:, :, 0].detach().float().cpu())
        return e, o
    body.neo_forward = nf
    try:
        functional.reset_net(m)
        for s in range(0, len(X), PM.BATCH):
            m(torch.as_tensor(X[s:s + PM.BATCH]).float().to(DEV))
            functional.reset_net(m)
    finally:
        h1.remove(); h2.remove(); body.__dict__.pop('neo_forward', None)
    nb = math.ceil(len(X) / PM.BATCH)
    if len(cur) != nb or len(tok) != nb or len(qin) % nb != 0:
        raise RuntimeError(f'capture: {len(cur)} / {len(tok)} / {len(qin)} calls for {nb} batches')
    k = len(qin) // nb
    r = dict(cur=torch.cat(cur, 1).transpose(0, 1).contiguous(), tok=torch.cat(tok, 1).transpose(0, 1).contiguous(),
             o=torch.cat(out, 1).transpose(0, 1).contiguous())
    ref = r['o'].transpose(-1, -2)
    for j in range(k):
        qi = torch.cat(qin[j::k], 0)
        if qi.shape != ref.shape or not torch.equal(qi, ref):
            raise RuntimeError(f'q_bn input {j} != the Neocortex output')
    r['qin'] = ref.transpose(-1, -2)
    r['qout'] = torch.cat(qout[0::k], 0).transpose(-1, -2).contiguous()
    return r


@torch.no_grad()
def replay_last(nl, cur, chunk=4096):
    """pre-reset membrane, post-reset membrane, spikes [S, N, D] of the neuron nl on its recorded currents."""
    if getattr(nl, 'init_first', False):
        raise RuntimeError('readout replay: zero-start models only')
    pre, post, spk = [], [], []
    for s in range(0, cur.shape[0], chunk):
        x = cur[s:s + chunk].transpose(0, 1).contiguous().to(DEV)
        o, aux = nl(x, return_aux=True, analog='pre')
        pre.append(aux['analog'].transpose(0, 1).float().cpu()); post.append(aux['voltage'].transpose(0, 1).float().cpu())
        spk.append(o.transpose(0, 1).float().cpu())
    return torch.cat(pre, 0), torch.cat(post, 0), torch.cat(spk, 0)


def close(got, ref, what):
    err = float((got - ref).abs().max())
    rmax = float(ref.abs().max())
    tol = TOL_REPLAY * (1. + rmax)
    if not err <= tol:                                                    # NaN fails
        raise RuntimeError(f'{what}: max |difference| {err:.3e} > {tol:.3e}')
    return dict(err=err, tol=tol, ref_absmax=rmax)


def class_probe(Ff, yf, Ft, yt, ncls=5):
    """token-mean pooling, standardised ridge (probe_recall lambda) on one-hot labels, argmax; macro-F1 (%) on the scored beats."""
    from torcheval.metrics.functional import multiclass_f1_score
    Xf, Xt = T64(Ff.mean(1)), T64(Ft.mean(1))
    mu, sd = Xf.mean(0), Xf.std(0, unbiased=False)
    const = sd < 1e-8
    sd = torch.where(const, torch.ones_like(sd), sd)
    Zf, Zt = (Xf - mu) / sd, (Xt - mu) / sd
    Zf[:, const] = 0.
    Zt[:, const] = 0.
    Yf = torch.nn.functional.one_hot(torch.as_tensor(yf).to(DEV), ncls).double()
    ym = Yf.mean(0)
    A = Zf.T @ Zf + PR.LAM * len(Zf) * torch.eye(Zf.shape[1], dtype=torch.float64, device=DEV)
    W = torch.linalg.solve(A, Zf.T @ (Yf - ym))
    pred = (Zt @ W + ym).argmax(1)
    return 100. * float(multiclass_f1_score(pred, torch.as_tensor(yt).to(DEV), num_classes=ncls, average='macro'))


def dist(F, spikes=False):
    F = F.reshape(-1, F.shape[-1]).double()
    sd = F.std(0, unbiased=False)
    o = dict(const_share=float((sd < 1e-8).double().mean()), chan_std_mean=float(sd.mean()), abs_mean=float(F.abs().mean()),
             abs_max=float(F.abs().max()))
    if spikes:
        vals = torch.unique(F)
        if not set(vals.tolist()) <= {0., 1.}:
            raise RuntimeError(f'spike values {vals[:5].tolist()}')
        o.update(rate=float(F.mean()), never_share=float((F.sum(0) == 0).double().mean()))
    return o


def part_readout(task, cond, d, res=None):
    m, body, a = build(task, d)
    want = READOUT[cond]
    if getattr(a, 'neo_readout', None) != want or int(getattr(a, 'ssa_pe', 0)) != 0:
        raise RuntimeError(f'{d}: neo_readout {getattr(a, "neo_readout", None)} (want {want}) / ssa_pe {getattr(a, "ssa_pe", None)}')
    nl = neo_neurons(body)[-1]
    Xtr, ytr = mit_train(a)
    Xte, yte = mit_test(a)
    fi, ti = PM.indices(len(Xtr), len(Xte))
    row = dict(n_fit=len(fi), n_score=len(ti))
    caps = {}
    for nm, X in (('fit', Xtr[fi]), ('score', Xte[ti])):
        c = capture_last(m, body, nl, X)
        pre, post, spk = replay_last(nl, c['cur'])
        own = dict(memd=pre, memr=post, spkd=spk)[want]
        g = dict(own=close(own, c['o'], f'{nm}: replayed {want} vs the query source'))
        theta = nl.soma.threshold
        theta = float(theta) if not torch.is_tensor(theta) else theta.detach().float().cpu()
        g['post_identity'] = close(post, pre - theta * spk, f'{nm}: post = pre - theta * spike')
        if not set(torch.unique(spk).tolist()) <= {0., 1.}:
            raise RuntimeError(f'{nm}: spikes not 0 / 1')
        row[f'gate_{nm}'] = g
        caps[nm] = dict(tok=c['tok'], pre=pre, post=post, spk=spk, qin=c['qin'], qout=c['qout'])
    f, t = caps['fit'], caps['score']
    tf, tt = T64(f['tok']), T64(t['tok'])
    row['readouts'] = {}
    for nm in ('pre', 'post', 'spk'):
        ff, ft = T64(f[nm]), T64(t[nm])
        row['readouts'][nm] = dict(recall=PM.pp_r2(tf, ff, tt, ft, lags=LAGS), class_f1=class_probe(f[nm], ytr[fi], t[nm], yte[ti]),
                                   dist=dist(t[nm], spikes=(nm == 'spk')))
        del ff, ft
    row['token'] = dict(recall=PM.pp_r2(tf, tf, tt, tt, lags=LAGS), class_f1=class_probe(f['tok'], ytr[fi], t['tok'], yte[ti]))
    row['own_query'] = dict(source=want, bn_in=dist(t['qin']), bn_out=dist(t['qout']), bn_out_zero_share=float((t['qout'] == 0).double().mean()))
    ops = attach_ops(m)
    try:
        functional.reset_net(m)
        with torch.no_grad():
            X = Xte[ti]
            for s in range(0, len(X), PM.BATCH):
                m(torch.as_tensor(X[s:s + PM.BATCH]).float().to(DEV))
                functional.reset_net(m)
    finally:
        detach_ops(m)
    row['attn'] = ops_summary(ops, len(ti))
    if res is not None:
        row['result'] = {k: float(res[k]) for k in ('f1', 'f1_0', 'f1_1', 'f1_2', 'f1_3', 'f1_4', 'syn_energy_uJ', 'firing_rate', 'rho_neo')}
    return row


# ---------------------------------------------------------------------------------------------------------------- part pe
def pe_modules(m):
    mods = [x for x in ssa_modules(m) if getattr(x, 'pe', False) and getattr(x, 'score', 'dot') == 'dot'
            and getattr(x, 'relative_bias_table', None) is not None]
    if not mods:
        raise RuntimeError('no attention module with a relative position bias')
    return mods


def bias_parts(x):
    """learned table [2N - 1, H] -> constant c [H] (occurrence-weighted over the N x N grid) and the position part table - c."""
    tb = x.relative_bias_table.detach()
    grid = tb[x.rel_pos_idx]                                              # [N, N, H]
    c = grid.double().mean((0, 1)).to(tb.dtype)
    return tb.clone(), c


def part_pe(task, cond, d, res=None):
    m, body, a = build(task, d)
    if int(getattr(a, 'ssa_pe', 0)) != 1:
        raise RuntimeError(f'{d}: ssa_pe {getattr(a, "ssa_pe", None)}')
    mods = pe_modules(m)
    X, Y = C.test_arrays(ctask(task), m, a)

    preds = {}

    def ev(tag=None):
        r = C.evaluate(ctask(task), m, body, a, X, Y)
        if task == 'mit' and tag is not None:
            preds[tag] = torch.as_tensor(np.asarray(r[1])).clone()
        o = dict(f1=100. * r[0]) if task == 'mit' else dict(mse=float(r[0]), mae=float(r[1]))
        walk_finite(o)
        return o
    learned = ev('learned')
    if res is not None:
        if task == 'mit':
            g = abs(learned['f1'] / 100. - float(res['f1']))
            if g > 1e-6:
                raise RuntimeError(f'{d}: learned-bias F1 {learned["f1"]} != RESULT {res["f1"]}')
        else:
            g = max(abs(learned['mse'] - float(res['mse'])), abs(learned['mae'] - float(res['mae'])))
            if g > 2e-6:
                raise RuntimeError(f'{d}: learned-bias MSE / MAE {learned} != RESULT {res["mse"]} / {res["mae"]}')
    else:
        g = None
    keep = [bias_parts(x) for x in mods]
    names = {id(x): n for n, x in m.named_modules()}
    row = dict(learned=learned, gate_result=g, modules=[])
    for x, (tb, c) in zip(mods, keep):
        grid = tb[x.rel_pos_idx].double()
        pos = grid - c.double()
        row['modules'].append(dict(name=names[id(x)], N=int(x.rel_pos_idx.shape[0]), heads=int(tb.shape[1]), const=[float(v) for v in c],
                                   pos_std=[float(v) for v in pos.std((0, 1), unbiased=False)],
                                   pos_absmax=[float(v) for v in pos.abs().amax((0, 1))]))
    row['variants'] = {}
    try:
        for nm in ('const', 'pos', 'zero'):
            with torch.no_grad():
                for x, (tb, c) in zip(mods, keep):
                    x.relative_bias_table.copy_(c[None].expand_as(tb) if nm == 'const' else tb - c[None] if nm == 'pos' else torch.zeros_like(tb))
            v = ev()
            if task == 'mit':
                v['d_f1'] = v['f1'] - learned['f1']
            else:
                v['d_mse_pct'] = 100. * (v['mse'] / learned['mse'] - 1.)
                v['d_mae_pct'] = 100. * (v['mae'] / learned['mae'] - 1.)
            row['variants'][nm] = v
    finally:
        with torch.no_grad():
            for x, (tb, c) in zip(mods, keep):
                x.relative_bias_table.copy_(tb)
    teq = all(torch.equal(x.relative_bias_table.detach(), tb) for x, (tb, c) in zip(mods, keep))
    again = ev('again')                                                   # finite (walk_finite); Codex F P2: NaN cannot pass
    dev = max(abs(again[k] - learned[k]) for k in learned)
    peq = bool(torch.equal(preds['learned'], preds['again'])) if task == 'mit' else None
    if not teq or not dev <= 1e-9 * (1. + max(abs(learned[k]) for k in learned)) or peq is False:
        raise RuntimeError(f'{d}: restored bias table equal {teq}, metric deviation {dev}, predictions equal {peq}')
    row['restore'] = dict(table_equal=teq, metric_dev=dev, predictions_equal=peq)
    return row


# --------------------------------------------------------------------------------------------------------------- part tok
class Mom:
    def __init__(self):
        self.n = self.s = self.ss = self.sa = self.z = 0.
        self.mx = 0.

    def add(self, x):
        x = x.detach().double()
        self.n += x.numel(); self.s += float(x.sum()); self.ss += float((x * x).sum()); self.sa += float(x.abs().sum())
        self.z += float((x == 0).sum()); self.mx = max(self.mx, float(x.abs().max()))

    def out(self):
        mu = self.s / self.n
        return dict(mean=mu, std=math.sqrt(max(self.ss / self.n - mu * mu, 0.)), abs_mean=self.sa / self.n, abs_max=self.mx,
                    zero_share=self.z / self.n, n=self.n)


def part_tok(task, cond, d, res=None):
    m, body, a = build(task, d)
    Xte, _ = mit_test(a)
    ti = np.unique(np.linspace(0, len(Xte) - 1, min(C.NTEST_MB, len(Xte))).round().astype(int))
    X = Xte[ti]
    mods = ssa_modules(m)
    cur = [Mom() for _ in mods]
    raw = [Mom() if x.attn_bn is not None else None for x in mods]
    rate = [Mom() for _ in mods]
    hs = []
    for i, x in enumerate(mods):
        hs.append(x.attn_lif.register_forward_pre_hook(lambda mod, inp, i=i: cur[i].add(inp[0])))
        hs.append(x.attn_lif.register_forward_hook(lambda mod, inp, o, i=i: rate[i].add(o[0] if isinstance(o, tuple) else o)))
        if x.attn_bn is not None:
            hs.append(x.attn_bn.register_forward_pre_hook(lambda mod, inp, i=i: raw[i].add(inp[0])))
    ops = attach_ops(m)
    ntok = []
    orig = type(body).neo_forward.__get__(body)

    def nf(neo_in, org_seq=None):
        ntok.append(int(neo_in.shape[0]))
        return orig(neo_in, org_seq)
    body.neo_forward = nf
    try:
        functional.reset_net(m)
        with torch.no_grad():
            for s in range(0, len(X), PM.BATCH):
                m(torch.as_tensor(X[s:s + PM.BATCH]).float().to(DEV))
                functional.reset_net(m)
    finally:
        for h in hs:
            h.remove()
        detach_ops(m)
        body.__dict__.pop('neo_forward', None)
    if len(set(ntok)) != 1 or (cond in TOKN and ntok[0] != TOKN[cond]):
        raise RuntimeError(f'token counts {set(ntok)} (want {TOKN.get(cond)})')
    names = {id(x): n for n, x in m.named_modules()}
    row = dict(n=len(X), n_tokens=ntok[0], n_modules=len(mods), attn=ops_summary(ops, len(X)),
               modules=[dict(name=names[id(x)], lif_in=c.out(), bn_in=(r.out() if r is not None else None), lif_rate=q.out()['mean'])
                        for x, c, r, q in zip(mods, cur, raw, rate)])
    if res is not None:
        row['result'] = {k: float(res[k]) for k in ('val_f1', 'f1', 'syn_energy_uJ', 'firing_rate')}
    return row


# -------------------------------------------------------------------------------------------------------------- part teps
def part_teps(task, cond, d, res=None):
    """Codex F P2: read from the model built and strictly loaded by order_eval_rand.build / order_eval_ordctl.build, so every
    Neocortex population neuron of the model is checked (not only the ones found in the checkpoint keys)."""
    m, body, a = build(task, d)
    neo = neo_neurons(body)
    names = {id(x): n for n, x in m.named_modules()}
    rows = []
    for x in neo:
        tau = x.tau.detach().double().reshape(-1)
        if tau.tolist() != [2., 4., 8., 16.]:
            raise RuntimeError(f'{d}: {names[id(x)]}.tau = {tau.tolist()} (want 2 / 4 / 8 / 16)')
        eps = x._parameters.get('tau_eps')
        r = dict(neuron=names[id(x)], tau=tau.tolist())
        if cond == 'teps':
            if eps is None or tuple(eps.shape) != (4,):
                raise RuntimeError(f'{d}: {names[id(x)]} tau_eps {None if eps is None else tuple(eps.shape)} (want (4,), layer mode)')
            e = eps.detach().double()
            th = torch.tanh(e)
            eff = x.current_tau().detach().double().reshape(-1)
            if not bool(torch.isfinite(e).all()) or float((eff - (tau + th)).abs().max()) > 1e-6:
                raise RuntimeError(f'{d}: {names[id(x)]} effective tau {eff.tolist()} vs tau + tanh(eps)')
            r.update(eps=e.tolist(), tau_eff=eff.tolist(), n_sat=int((th.abs() > 0.9).sum()), max_abs_eps=float(e.abs().max()))
        elif eps is not None:
            raise RuntimeError(f'{d}: tau_eps present in a fixed-tau run')
        rows.append(r)
    alle = [n for n, _ in m.named_parameters() if n.endswith('tau_eps')]
    if (cond == 'teps' and len(alle) != len(neo)) or (cond == 'ht' and alle):
        raise RuntimeError(f'{d}: tau_eps parameters {alle} vs {len(neo)} Neocortex neurons')
    return dict(neurons=rows, n_neurons=len(neo))


# ---------------------------------------------------------------------------------------------------------------- part kd
def neo_params(body):
    """(names, parameters) of the trainable Neocortex parameters (encoding_neo + time_block); Codex I P2: names recorded."""
    nps = [(f'{pre}.{n}', p) for pre, mod in (('encoding_neo', body.encoding_neo), ('time_block', body.time_block))
           for n, p in mod.named_parameters() if p.requires_grad]
    if not nps:
        raise RuntimeError('no trainable Neocortex parameter')
    return [n for n, _ in nps], [p for _, p in nps]


_EXP = {}


def expected(part, task, p):
    """Codex J P2: the exact structure the row must name, from the run's model rebuilt from its config.pt with its strictly loaded weights
    (build, as the measurement), independent of the row: pe = the attention modules with a relative position bias, tok = every attention
    module and the hippocampus T_h (the repeat axis of the attention current), teps = the Neocortex population neurons, kd = the trainable
    Neocortex parameter names. Cached per run folder; tests replace it."""
    key = (part, p)
    if key not in _EXP:
        m, body, a = build(task, p)
        nm = {id(x): n for n, x in m.named_modules()}
        if part == 'pe':
            e = dict(names=[nm[id(x)] for x in pe_modules(m)])
        elif part == 'tok':
            e = dict(names=[nm[id(x)] for x in ssa_modules(m)], T_h=int(body.T_h))
        elif part == 'teps':
            e = dict(names=[nm[id(x)] for x in neo_neurons(body)])
        elif part == 'kd':
            e = dict(names=neo_params(body)[0])
        else:
            raise ValueError(part)
        del m, body, a, nm
        torch.cuda.empty_cache()
        _EXP[key] = e
    return _EXP[key]


PERM_POLICY = ('training forwards: one permutation per sample from the model generator (seed + 1, token_order.TokenShuffle); '
               'eval forwards: one fixed permutation (numpy default_rng(0)) -- native policies, not a paired comparison')


def part_kd(task, cond, d, res=None):
    """Training-mode pass (BatchNorm in train mode, every Dropout off, train_mode 'training' as in train.py / train_forecast.py), with
    gradients: task loss as in training (MIT-BIH class-weighted cross-entropy (Codex F P1; the unweighted one reported), ETT L1),
    kd loss, lambda x kd; per batch the norms of the gradients of the task loss and of lambda x kd w.r.t. the trainable Neocortex
    parameters (encoding_neo + time_block) and their cosine (no optimizer step; no .grad written); the kd target (the detached
    hippocampus output, T_h mean): mean square (= the kd loss of a zero prediction), the MSE of the per-unit batch mean and of the
    per-position-and-unit batch mean (in-batch baselines); decoder input firing rate and all-zero vector share. BatchNorm restored and
    checked BEFORE the eval-mode pass (Codex F P1), which reads the kept last-layer spikes. Every state restored and checked."""
    m, body, a = build(task, d)
    torch.manual_seed(0)
    lam = float(getattr(body, 'neo_kd_w', 0.))
    if not lam > 0 or getattr(body, 'neo_kd_dec', None) is None:
        raise RuntimeError(f'{d}: not a kd model')
    if task == 'mit' and float(getattr(a, 'alpha', 0.) or 0.) != 0.:
        raise RuntimeError(f'{d}: alpha {a.alpha} (kd runs train with --alpha 0)')
    bns = [x for x in m.modules() if isinstance(x, torch.nn.modules.batchnorm._BatchNorm)]
    keep = [{k: v.detach().clone() for k, v in x.state_dict().items()} for x in bns]
    p0 = {k: v.detach().clone() for k, v in m.state_dict().items()}

    def restore_bn():
        for x, k_ in zip(bns, keep):
            x.load_state_dict(k_)
        for x, k_ in zip(bns, keep):
            for kk, v in x.state_dict().items():
                if not torch.equal(v, k_[kk]):
                    raise RuntimeError(f'{d}: BatchNorm {kk} not restored')
    if task == 'mit':
        Xtr, ytr = mit_train(a)
        fi = np.sort(np.random.default_rng(0).choice(len(Xtr), min(PM.NFIT, len(Xtr)), replace=False))
        X, Y, bs = torch.as_tensor(Xtr[fi]), torch.as_tensor(ytr[fi]), PM.BATCH
        wts = mit_class_weights(a)
    else:
        X, Y = ett_train(a, C.NFIT_ETT)
        bs = C.BATCH['ett']
        wts = None
    pnames, params = neo_params(body)
    dec_in, dec_out = [], []

    def dh(mod, inp, o):                                                  # returns None (a forward hook's value would replace o)
        dec_in.append(inp[0].detach()); dec_out.append(o.detach())
    h = body.neo_kd_dec.register_forward_hook(dh)
    nb = math.ceil(len(X) / bs)
    out = dict(n=len(X), batch=bs, perm_policy=(PERM_POLICY if cond == 'kd_nshuf' else None),
               class_weights=([float(v) for v in wts] if wts is not None else None),
               class_counts=([int(v) for v in _CN[a.root_path]] if task == 'mit' else None), param_names=pnames)

    def rates(spk, st):
        if spk.dim() == 4:
            spk = spk[:, :, 0].transpose(0, 1)                            # [N, B', 1, D] -> [B', N, D]
        if not set(torch.unique(spk).tolist()) <= {0., 1.}:
            raise RuntimeError(f'{d}: decoder input not 0 / 1')
        st['rate_s'] += float(spk.sum()); st['rate_n'] += spk.numel()
        st['zero_s'] += float((spk.sum(-1) == 0).sum()); st['zero_n'] += spk.shape[0] * spk.shape[1]
    try:
        # ---------------------------------------------------------------- training-mode pass (with gradients)
        m.train()
        for x in m.modules():
            if isinstance(x, torch.nn.Dropout):
                x.eval()
        m.train_mode = 'training'
        st = dict.fromkeys(('task', 'task_unw', 'kd', 'g_task', 'g_kd', 'g_cos', 'tgt_ms', 'base_mean', 'base_posmean', 'kd_check',
                            'rate_s', 'rate_n', 'zero_s', 'zero_n', 'n_cos', 'z_task', 'z_kd', 'z_either'), 0.)
        unused = None
        functional.reset_net(m)
        for s in range(0, len(X), bs):
            xb, yb = X[s:s + bs].float().to(DEV), Y[s:s + bs].to(DEV)
            dec_in.clear(); dec_out.clear()
            with torch.enable_grad():
                o = m(xb)
                if task == 'mit':
                    z, tgt = o[0], o[1].detach()                          # [B, C]; x_data [N, B, 1, D]
                    kd = body._kd_loss
                    body._kd_loss = None
                    tl = torch.nn.functional.cross_entropy(z, yb.long(), weight=wts)
                    tlu = torch.nn.functional.cross_entropy(z, yb.long())
                    bdim = 1
                else:
                    kdp = getattr(m, '_kd', None)
                    if kdp is None:
                        raise RuntimeError(f'{d}: no kept kd pair after a training forward')
                    tgt = kdp[1].detach().mean(0)                         # [B', N, D]
                    kd = m.aux_kd_loss()
                    tl = torch.nn.functional.l1_loss(o, yb.float())
                    tlu = tl
                    bdim = 0
                if kd is None or len(dec_in) != 1 or len(dec_out) != 1:
                    raise RuntimeError(f'{d}: kd loss {kd} / {len(dec_in)} decoder calls')
                gt = torch.autograd.grad(tl, params, retain_graph=True, allow_unused=True)
                gk = torch.autograd.grad(lam * kd, params, allow_unused=True)
            un = (sum(g is None for g in gt), sum(g is None for g in gk))   # Codex G P2: parameters the graph does not reach
            if unused is None:
                unused = un
            elif un != unused:
                raise RuntimeError(f'{d}: unused parameter counts change between batches {unused} / {un}')
            nt = math.sqrt(sum(float((g.double() ** 2).sum()) for g in gt if g is not None))
            nk = math.sqrt(sum(float((g.double() ** 2).sum()) for g in gk if g is not None))
            dot = sum(float((u.double() * v.double()).sum()) for u, v in zip(gt, gk) if u is not None and v is not None)
            pred = dec_out[0]
            if pred.shape != tgt.shape:
                raise RuntimeError(f'{d}: decoder output {tuple(pred.shape)} != target {tuple(tgt.shape)}')
            t64, p64 = tgt.double(), pred.double()
            kd_re = float(((p64 - t64) ** 2).mean())
            st['kd_check'] = max(st['kd_check'], abs(kd_re - float(kd)) / max(abs(float(kd)), 1e-12))
            D = t64.shape[-1]
            st['tgt_ms'] += float((t64 ** 2).mean())
            st['base_mean'] += float(((t64 - t64.reshape(-1, D).mean(0)) ** 2).mean())
            st['base_posmean'] += float(((t64 - t64.mean(bdim, keepdim=True)) ** 2).mean())
            st['task'] += float(tl); st['task_unw'] += float(tlu); st['kd'] += float(kd)
            st['g_task'] += nt; st['g_kd'] += nk
            st['z_task'] += (nt == 0.); st['z_kd'] += (nk == 0.); st['z_either'] += (nt == 0. or nk == 0.)
            if nt > 0. and nk > 0.:                                       # Codex G P2: the cosine is undefined for a zero gradient
                st['g_cos'] += dot / (nt * nk); st['n_cos'] += 1
            rates(dec_in[0], st)
            del o, kd, tl, tlu, gt, gk, pred, tgt
            functional.reset_net(m)
        if st['kd_check'] > 1e-5:
            raise RuntimeError(f'{d}: kd loss recomputed from the hooked decoder output differs ({st["kd_check"]:.2e})')
        out['train'] = dict(rate=st['rate_s'] / st['rate_n'], zero_vec_share=st['zero_s'] / st['zero_n'], batches=nb,
                            task_loss=st['task'] / nb, task_loss_unweighted=st['task_unw'] / nb, kd_loss=st['kd'] / nb, lam=lam,
                            lam_kd=lam * st['kd'] / nb, ratio=(lam * st['kd'] / st['task'] if st['task'] > 0. else None),   # Codex I P2
                            grad_task=st['g_task'] / nb, grad_kd=st['g_kd'] / nb,
                            grad_ratio=(st['g_kd'] / st['g_task'] if st['g_task'] > 0. else None),   # ratio of the batch sums
                            grad_cos=(st['g_cos'] / st['n_cos'] if st['n_cos'] > 0 else None), n_cos_batches=int(st['n_cos']),
                            n_zero_grad_task=int(st['z_task']), n_zero_grad_kd=int(st['z_kd']), n_zero_grad_either=int(st['z_either']),
                            n_params=len(params),
                            n_unused_task=unused[0], n_unused_kd=unused[1],
                            target_ms=st['tgt_ms'] / nb, kd_mean_baseline=st['base_mean'] / nb,
                            kd_posmean_baseline=st['base_posmean'] / nb, kd_check_rel=st['kd_check'])
        # ---------------------------------------------------------------- eval-mode pass (checkpoint BatchNorm)
        restore_bn()
        m.eval()
        m.train_mode = 'testing'
        st = dict(rate_s=0., rate_n=0., zero_s=0., zero_n=0.)
        with torch.no_grad():
            functional.reset_net(m)
            for s in range(0, len(X), bs):
                dec_in.clear()
                m(X[s:s + bs].float().to(DEV))
                if dec_in:
                    raise RuntimeError(f'{d}: the decoder ran in an eval forward')
                spk = getattr(body.time_block, '_last_spk', None)          # eval forwards do not call the decoder: the kept spikes
                body.time_block._last_spk = None
                if spk is None:
                    raise RuntimeError(f'{d}: no kept last-layer spikes in eval mode')
                rates(spk, st)
                functional.reset_net(m)
        out['eval'] = dict(rate=st['rate_s'] / st['rate_n'], zero_vec_share=st['zero_s'] / st['zero_n'], batches=nb)
    finally:
        h.remove()
        restore_bn()
        m.eval()
        m.train_mode = 'testing'
        if task == 'ett':
            m._kd = None
    for k, v in m.state_dict().items():
        if not torch.equal(v, p0[k]):
            raise RuntimeError(f'{d}: state {k} changed by the diagnostic')
    return out


FUN = dict(readout=part_readout, pe=part_pe, tok=part_tok, teps=part_teps, kd=part_kd)


# ------------------------------------------------------------------------------------------------------------- run / summary
COMMON = {'part', 'task', 'suite', 'cond', 'ds', 'seed', 'dir', 'ckpt_sha', 'eval_sha', 'result_row', 'weights_sha256', 'source_clean',
          'time_s', 'peak_gpu_GB'}
PKEYS = dict(readout={'n_fit', 'n_score', 'gate_fit', 'gate_score', 'readouts', 'token', 'own_query', 'attn', 'result'},
             pe={'learned', 'gate_result', 'modules', 'variants', 'restore'},
             tok={'n', 'n_tokens', 'n_modules', 'attn', 'modules', 'result'},
             teps={'neurons', 'n_neurons'},
             kd={'n', 'batch', 'perm_policy', 'class_weights', 'class_counts', 'param_names', 'train', 'eval'})
RES_KEYS = dict(readout=('f1', 'f1_0', 'f1_1', 'f1_2', 'f1_3', 'f1_4', 'syn_energy_uJ', 'firing_rate', 'rho_neo'),
                tok=('val_f1', 'f1', 'syn_energy_uJ', 'firing_rate'))


def check_row(part, r, sel):
    """Codex F P1 / G P1: every row is checked against the selection when written and again when read: schema of every nested object,
    identity vs the judge's selection, RESULT row, weight sha256, gates re-derived from the stored inputs, ranges, and the derived
    quantities recomputed from the stored ones."""
    task, su, k, ds, s, p, d = sel
    where = f'{part} {su} {k} {ds} {s}'

    def need(c, what):
        if not c:
            raise RuntimeError(f'{where}: {what}')

    def num(x, what, lo=-math.inf, hi=math.inf):
        need(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and lo <= x <= hi, f'{what} = {x} outside [{lo}, {hi}]')

    def keys(x, want, what):
        need(isinstance(x, dict) and set(x) == set(want), f'{what} keys {sorted(set(x) ^ set(want)) if isinstance(x, dict) else type(x)}')

    def close_(a_, b_, what, rel=1e-9):
        need(abs(a_ - b_) <= rel * (1. + abs(b_)), f'{what}: stored {a_} vs recomputed {b_}')

    def dist_ok(x, what, spikes=False):
        keys(x, {'const_share', 'chan_std_mean', 'abs_mean', 'abs_max'} | ({'rate', 'never_share'} if spikes else set()), what)
        num(x['const_share'], f'{what} const share', 0., 1.); num(x['chan_std_mean'], f'{what} std', 0.)
        num(x['abs_mean'], f'{what} mean abs', 0.); num(x['abs_max'], f'{what} max abs', x['abs_mean'] - 1e-9)
        need(x['chan_std_mean'] <= x['abs_max'] * (1. + 1e-9) + 1e-12, f'{what}: channel std above the max |x|')   # Codex I P2
        if spikes:
            num(x['rate'], f'{what} rate', 0., 1.); num(x['never_share'], f'{what} never-firing share', 0., 1.)
            need(x['abs_max'] <= 1. and abs(x['rate'] - x['abs_mean']) <= 1e-9, f'{what}: spike values')
            need((x['rate'] == 0.) == (x['never_share'] == 1.), f'{what}: rate {x["rate"]} vs never-firing share {x["never_share"]}')
            need(x['const_share'] >= x['never_share'] - 1e-12, f'{what}: never-firing channels are constant channels')
            need(x['chan_std_mean'] <= 0.5 + 1e-9, f'{what}: spike channel std above 0.5')

    def mom_ok(x, what, n_want=None):
        keys(x, {'mean', 'std', 'abs_mean', 'abs_max', 'zero_share', 'n'}, what)
        num(x['std'], f'{what} std', 0.); num(x['abs_mean'], f'{what} mean abs', 0.); num(x['abs_max'], f'{what} max abs', x['abs_mean'] - 1e-9)
        need(x['std'] <= x['abs_max'] * (1. + 1e-9) + 1e-12, f'{what}: std above the max |x|')                           # Codex I P2
        need(isinstance(x['n'], (int, float)) and float(x['n']).is_integer() and (n_want is None or x['n'] == n_want),
             f'{what}: element count {x["n"]} (want {n_want})')
        num(x['zero_share'], f'{what} zero share', 0., 1.); num(x['n'], f'{what} n', 1.); num(x['mean'], f'{what} mean', -x['abs_mean'] - 1e-9, x['abs_mean'] + 1e-9)

    def attn_ok(x):
        keys(x, {'qk_per_sample', 'av_per_sample', 'adds_per_sample', 'attn_uJ'}, 'attention counts')
        for f_ in x:
            num(x[f_], f'attention {f_}', 0.)                             # Codex G P2: zero is a valid count
        close_(x['adds_per_sample'], x['qk_per_sample'] + x['av_per_sample'], 'attention adds')
        close_(x['attn_uJ'], x['adds_per_sample'] * E_AC_UJ, 'attention energy')

    def gate_ok(g, what):
        keys(g, {'own', 'post_identity'}, what)
        for nm, v in g.items():
            keys(v, {'err', 'tol', 'ref_absmax'}, f'{what} {nm}')
            num(v['err'], f'{what} {nm} error', 0.); num(v['ref_absmax'], f'{what} {nm} reference max', 0.)
            close_(v['tol'], TOL_REPLAY * (1. + v['ref_absmax']), f'{what} {nm} tolerance')
            need(v['err'] <= v['tol'], f'{what} {nm} failed')
    keys(r, COMMON | PKEYS[part], 'row')
    need((r['part'], r['task'], r['suite'], r['cond'], r['ds'], r['seed'], r['dir']) == (part, task, su, k, ds, s, p), 'identity')
    need(r['ckpt_sha'] == d['sha'] and r['result_row'] == dict(d), 'training sha / RESULT row differ from the selection')
    need(r['weights_sha256'] == MANS.get(p), 'weight sha256 differs from the judge')
    need(r['source_clean'] is True and r['eval_sha'] == C.EVAL_SHA and C.EVAL_SHA != 'unknown', 'evaluation source / sha')
    num(r['time_s'], 'time', 0.); num(r['peak_gpu_GB'], 'peak memory', 0.)
    if part in RES_KEYS:
        keys(r['result'], RES_KEYS[part], 'RESULT payload')
        need(all(r['result'][x] == float(d[x]) for x in RES_KEYS[part]), 'RESULT payload values')
    if part == 'readout':
        need(r['n_fit'] == PM.NFIT and r['n_score'] == PM.NTEST, 'sample counts')
        gate_ok(r['gate_fit'], 'fit gate'); gate_ok(r['gate_score'], 'score gate')
        keys(r['readouts'], {'pre', 'post', 'spk'}, 'readouts')
        for nm, x in list(r['readouts'].items()) + [('token', r['token'])]:
            keys(x, {'recall', 'class_f1', 'dist'} if nm != 'token' else {'recall', 'class_f1'}, nm)
            keys(x['recall'], {str(l) for l in LAGS}, f'{nm} recall lags')
            for l_, v in x['recall'].items():
                num(v, f'{nm} recall R^2 lag {l_}', hi=1.)
            num(x['class_f1'], f'{nm} class F1', 0., 100.)
            if nm != 'token':
                dist_ok(x['dist'], f'{nm} distribution', spikes=(nm == 'spk'))
        keys(r['own_query'], {'source', 'bn_in', 'bn_out', 'bn_out_zero_share'}, 'own query')
        need(r['own_query']['source'] == READOUT[k], 'own query source')
        dist_ok(r['own_query']['bn_in'], 'q_bn input'); dist_ok(r['own_query']['bn_out'], 'q_bn output')
        num(r['own_query']['bn_out_zero_share'], 'q_bn output zero share', 0., 1.)
        attn_ok(r['attn'])
    elif part == 'pe':
        lk = {'f1'} if task == 'mit' else {'mse', 'mae'}
        keys(r['learned'], lk, 'learned metric')
        for f_ in lk:
            num(r['learned'][f_], f'learned {f_}')
        # Codex I P1: the RESULT gate recomputed from the learned metric and the selected RESULT row (not only its stored range)
        if task == 'mit':
            g_ = abs(r['learned']['f1'] / 100. - float(d['f1']))
        else:
            g_ = max(abs(r['learned']['mse'] - float(d['mse'])), abs(r['learned']['mae'] - float(d['mae'])))
        need(g_ <= (1e-6 if task == 'mit' else 2e-6), f'learned-bias metric vs RESULT: {g_}')
        num(r['gate_result'], 'stored gate', 0.)
        need(abs(r['gate_result'] - g_) <= 1e-12, f'stored gate {r["gate_result"]} vs recomputed {g_}')
        for f_ in lk:
            num(r['learned'][f_], f'learned {f_}', 0. if task == 'ett' else 0., 100. if task == 'mit' else math.inf)
        keys(r['variants'], {'const', 'pos', 'zero'}, 'variants')
        for nm, v in r['variants'].items():
            keys(v, lk | ({'d_f1'} if task == 'mit' else {'d_mse_pct', 'd_mae_pct'}), f'variant {nm}')
            if task == 'mit':
                num(v['f1'], f'{nm} F1', 0., 100.); close_(v['d_f1'], v['f1'] - r['learned']['f1'], f'{nm} F1 change')
            else:
                num(v['mse'], f'{nm} MSE', 0.); num(v['mae'], f'{nm} MAE', 0.)
                close_(v['d_mse_pct'], 100. * (v['mse'] / r['learned']['mse'] - 1.), f'{nm} MSE change')
                close_(v['d_mae_pct'], 100. * (v['mae'] / r['learned']['mae'] - 1.), f'{nm} MAE change')
        keys(r['restore'], {'table_equal', 'metric_dev', 'predictions_equal'}, 'restore')
        need(r['restore']['table_equal'] is True and (r['restore']['predictions_equal'] is True if task == 'mit'
                                                       else r['restore']['predictions_equal'] is None), 'restore')
        num(r['restore']['metric_dev'], 'restore deviation', 0., 1e-9 * (1. + max(abs(r['learned'][f_]) for f_ in lk)))
        cf = run_cfg(p)                                                   # Codex I P2: expected structure from the stored config
        need(int(cf['ssa_pe']) == 1, 'config ssa_pe')
        need(isinstance(r['modules'], list) and len(r['modules']) == int(cf['num_layers']), f'{len(r["modules"])} bias modules vs config num_layers')
        need(len({mo.get('name') for mo in r['modules']}) == len(r['modules']), 'bias module names not unique')
        need([mo.get('name') for mo in r['modules']] == expected('pe', task, p)['names'],                        # Codex J P2
             f'bias module names {[mo.get("name") for mo in r["modules"]]} vs the rebuilt model')
        for mo in r['modules']:
            keys(mo, {'name', 'N', 'heads', 'const', 'pos_std', 'pos_absmax'}, 'module')
            need(isinstance(mo['name'], str) and mo['name'], 'module name')
            need(mo['N'] == (11 if task == 'mit' else 24) and mo['heads'] == int(cf['num_heads']), f'module N {mo["N"]} / heads {mo["heads"]}')
            need(len(mo['const']) == len(mo['pos_std']) == len(mo['pos_absmax']) == mo['heads'], 'module head counts')
            for i_ in range(mo['heads']):
                num(mo['const'][i_], 'constant'); num(mo['pos_std'][i_], 'position std', 0.); num(mo['pos_absmax'][i_], 'position max', mo['pos_std'][i_] - 1e-9)
    elif part == 'tok':
        need(r['n'] == C.NTEST_MB and r['n_tokens'] == TOKN[k], f'sample / token count {r["n"]} / {r["n_tokens"]}')
        cf = run_cfg(p)                                                   # Codex I P2: expected structure from the stored config
        need(isinstance(r['n_modules'], int) and r['n_modules'] == int(cf['num_layers']) and len(r['modules']) == r['n_modules'],
             f'attention modules {r["n_modules"]} vs config num_layers')
        need(len({mo.get('name') for mo in r['modules']}) == len(r['modules']), 'attention module names not unique')
        ex = expected('tok', task, p)                                     # Codex J P2: exact names; T_h = the repeat axis
        need([mo.get('name') for mo in r['modules']] == ex['names'], f'attention module names vs the rebuilt model {ex["names"]}')
        n_el = r['n'] * r['n_tokens'] * int(cf['embed_dim']) * ex['T_h']
        for mo in r['modules']:
            keys(mo, {'name', 'lif_in', 'bn_in', 'lif_rate'}, 'module')
            need(isinstance(mo['name'], str) and mo['name'], 'module name')
            mom_ok(mo['lif_in'], 'attn_lif input', n_el)
            need((mo['bn_in'] is None) == (not bool(cf['attn_bn'])), 'attn_bn presence vs config')
            if mo['bn_in'] is not None:
                mom_ok(mo['bn_in'], 'attn_bn input', n_el)
            num(mo['lif_rate'], 'attn_lif rate', 0., 1.)
        attn_ok(r['attn'])
    elif part == 'teps':
        cf = run_cfg(p)                                                   # Codex I P2: expected neurons from the stored config
        L_ = int(cf['time_num_layers'])
        need(isinstance(r['n_neurons'], int) and r['n_neurons'] == 1 + L_ and len(r['neurons']) == r['n_neurons'],
             f'neuron count {r["n_neurons"]} vs 1 + time_num_layers {L_}')
        nm_ = [n.get('neuron') for n in r['neurons']]
        need(all(isinstance(x, str) for x in nm_) and len(set(nm_)) == len(nm_), 'neuron names not unique')
        need(sum(x.endswith('encoding_neo.emb_lif.neuron') for x in nm_) == 1
             and all(sum(x.endswith(f'time_block.Mem.{i}.lif.neuron') for x in nm_) == 1 for i in range(L_)), f'neuron names {nm_}')
        need(nm_ == expected('teps', task, p)['names'], f'neuron names {nm_} vs the rebuilt model')            # Codex J P2
        need((cf.get('neo_tau_eps') or 'none') == ('layer' if k == 'teps' else 'none'), f'config neo_tau_eps {cf.get("neo_tau_eps")}')
        for n in r['neurons']:
            keys(n, {'neuron', 'tau'} | ({'eps', 'tau_eff', 'n_sat', 'max_abs_eps'} if k == 'teps' else set()), 'neuron')
            need(n['tau'] == [2., 4., 8., 16.], 'fixed taus')
            if k == 'teps':
                need(len(n['eps']) == 4 and len(n['tau_eff']) == 4, 'eps fields')
                for e_, t_, f_ in zip(n['eps'], n['tau_eff'], n['tau']):
                    num(e_, 'eps'); close_(t_, f_ + math.tanh(e_), 'effective tau', rel=1e-6)
                need(n['n_sat'] == sum(abs(math.tanh(e_)) > 0.9 for e_ in n['eps']), 'saturated count')
                close_(n['max_abs_eps'], max(abs(e_) for e_ in n['eps']), 'max |eps|')
    elif part == 'kd':
        need(r['n'] == (PM.NFIT if task == 'mit' else C.NFIT_ETT) and r['batch'] == (PM.BATCH if task == 'mit' else C.BATCH['ett']), 'samples / batch')
        need((r['perm_policy'] == PERM_POLICY) == (k == 'kd_nshuf') and (r['perm_policy'] is None) == (k != 'kd_nshuf'), 'permutation policy')
        if task == 'mit':
            need(isinstance(r['class_weights'], list) and len(r['class_weights']) == 5, 'class weights')
            cc = r['class_counts']
            need(isinstance(cc, list) and len(cc) == 5 and all(isinstance(c_, int) and not isinstance(c_, bool) and c_ > 0 for c_ in cc),
                 f'class counts {cc}')
            for w_, c_ in zip(r['class_weights'], cc):                   # Codex I P2: utils.get_class_weights recomputed
                num(w_, 'class weight', 1.)
                close_(w_, max(1., math.log(max(cc) / c_)), 'class weight from the class counts', rel=1e-6)
        else:
            need(r['class_weights'] is None and r['class_counts'] is None, 'class weights / counts on ETT')
        pn = r['param_names']
        need(isinstance(pn, list) and len(pn) >= 1 and all(isinstance(x, str) and x.startswith(('encoding_neo.', 'time_block.')) for x in pn)
             and len(set(pn)) == len(pn), 'Neocortex parameter names')
        need(pn == expected('kd', task, p)['names'], 'Neocortex parameter names vs the rebuilt model')          # Codex J P2
        nb = math.ceil(r['n'] / r['batch'])
        tr = r['train']
        keys(tr, {'rate', 'zero_vec_share', 'batches', 'task_loss', 'task_loss_unweighted', 'kd_loss', 'lam', 'lam_kd', 'ratio', 'grad_task',
                  'grad_kd', 'grad_ratio', 'grad_cos', 'n_cos_batches', 'n_zero_grad_task', 'n_zero_grad_kd', 'n_zero_grad_either', 'n_params', 'n_unused_task',
                  'n_unused_kd', 'target_ms', 'kd_mean_baseline', 'kd_posmean_baseline', 'kd_check_rel'}, 'train fields')
        keys(r['eval'], {'rate', 'zero_vec_share', 'batches'}, 'eval fields')
        need(tr['batches'] == nb == r['eval']['batches'], 'batches')
        num(tr['kd_check_rel'], 'kd recomputation', 0., 1e-5)
        for m_ in ('train', 'eval'):
            num(r[m_]['rate'], f'{m_} rate', 0., 1.); num(r[m_]['zero_vec_share'], f'{m_} zero share', 0., 1.)
        num(tr['task_loss'], 'task loss', 0.); num(tr['task_loss_unweighted'], 'unweighted task loss', 0.); num(tr['kd_loss'], 'kd loss', 0.)
        num(tr['lam'], 'lambda', 1e-12)
        if task == 'ett':
            need(tr['task_loss'] == tr['task_loss_unweighted'], 'ETT task loss')
        close_(tr['lam_kd'], tr['lam'] * tr['kd_loss'], 'lambda x kd')
        need((tr['ratio'] is None) == (tr['task_loss'] == 0.), 'loss ratio defined')                                     # Codex I P2
        if tr['ratio'] is not None:
            close_(tr['ratio'], tr['lam_kd'] / tr['task_loss'], 'loss ratio', rel=1e-7)
        num(tr['grad_task'], 'task gradient norm', 0.); num(tr['grad_kd'], 'kd gradient norm', 0.)
        for f_ in ('n_cos_batches', 'n_zero_grad_task', 'n_zero_grad_kd', 'n_zero_grad_either'):
            need(isinstance(tr[f_], int) and not isinstance(tr[f_], bool) and 0 <= tr[f_] <= nb, f'{f_} = {tr[f_]}')
        need(isinstance(tr['n_params'], int) and tr['n_params'] == len(pn) and all(isinstance(tr[f_], int) and 0 <= tr[f_] <= tr['n_params']
             for f_ in ('n_unused_task', 'n_unused_kd')), 'parameter counts')
        # Codex I P2: the zero-gradient counts, the defined-cosine count and the mean norms agree with each other
        ze = tr['n_zero_grad_either']
        need(max(tr['n_zero_grad_task'], tr['n_zero_grad_kd']) <= ze <= tr['n_zero_grad_task'] + tr['n_zero_grad_kd'], 'zero-gradient counts')
        need(tr['n_cos_batches'] == nb - ze, f'defined cosines {tr["n_cos_batches"]} vs batches without a zero gradient {nb - ze}')
        need((tr['n_zero_grad_task'] == nb) == (tr['grad_task'] == 0.), 'task gradient norm vs zero-gradient count')
        need((tr['n_zero_grad_kd'] == nb) == (tr['grad_kd'] == 0.), 'kd gradient norm vs zero-gradient count')
        need(tr['n_unused_task'] < tr['n_params'] or tr['n_zero_grad_task'] == nb, 'all parameters unused but a task gradient')
        need(tr['n_unused_kd'] < tr['n_params'] or tr['n_zero_grad_kd'] == nb, 'all parameters unused but a kd gradient')
        need((tr['grad_ratio'] is None) == (tr['grad_task'] == 0.), 'gradient ratio defined')
        if tr['grad_ratio'] is not None:
            close_(tr['grad_ratio'], tr['grad_kd'] / tr['grad_task'], 'gradient ratio', rel=1e-7)
        need((tr['grad_cos'] is None) == (tr['n_cos_batches'] == 0), 'cosine defined')
        if tr['grad_cos'] is not None:
            num(tr['grad_cos'], 'gradient cosine', -1. - 1e-9, 1. + 1e-9)
        num(tr['kd_posmean_baseline'], 'position-and-unit mean baseline', 0.)
        num(tr['kd_mean_baseline'], 'unit mean baseline', tr['kd_posmean_baseline'] - 1e-9)
        num(tr['target_ms'], 'zero baseline', tr['kd_mean_baseline'] - 1e-9)
        if 'kdw' in d:
            need(abs(tr['lam'] - float(d['kdw'])) <= 1e-12, f'lambda {tr["lam"]} vs RESULT kdw {d["kdw"]}')


def loads_strict(ln):
    def hook(pairs):
        d = {}
        for k, v in pairs:
            if k in d:
                raise RuntimeError(f'duplicate JSON key {k}')
            d[k] = v
        return d
    return json.loads(ln, object_pairs_hook=hook)


def run(part, shard, nshard, res=None, cls=None):
    if C.EVAL_SHA == 'unknown':
        raise RuntimeError('evaluation sha unknown (run from a git checkout)')
    clean = source_clean()
    sel = select(part, res, cls)
    os.makedirs(OUTD, exist_ok=True)
    path = os.path.join(OUTD, f'{part}-rows-shard{shard}of{nshard}.jsonl')
    with open(path, 'x') as fh:                                           # Codex I P3: exclusive creation (refuses an existing file)
        for i, (task, su, k, ds, s, p, d) in enumerate(sel):
            if i % nshard != shard:
                continue
            t0 = time.time()
            torch.cuda.reset_peak_memory_stats()
            r = FUN[part](task, k, p, d)
            r = dict(part=part, task=task, suite=su, cond=k, ds=ds, seed=s, dir=p, ckpt_sha=d['sha'], eval_sha=C.EVAL_SHA, **r,
                     result_row=dict(d), weights_sha256=MANS[p], source_clean=clean,
                     time_s=round(time.time() - t0, 1), peak_gpu_GB=torch.cuda.max_memory_allocated() / 2 ** 30)
            walk_finite(r)
            check_row(part, r, (task, su, k, ds, s, p, d))
            fh.write(json.dumps(r) + '\n'); fh.flush()
            print(f'done {part} {task} {su} {k} {ds} {s} {r["time_s"]} s', flush=True)
            torch.cuda.empty_cache()


def load(part, res=None, cls=None):
    sel = select(part, res, cls)
    rows = []
    for f in sorted(os.listdir(OUTD)):
        if f.startswith(f'{part}-rows-shard') and f.endswith('.jsonl'):
            rows += [loads_strict(ln) for ln in open(os.path.join(OUTD, f)) if ln.strip()]
    want = [(t, su, k, ds, s) for t, su, k, ds, s, _, _ in sel]
    got = [(r['task'], r['suite'], r['cond'], r['ds'], r['seed']) for r in rows]
    if sorted(got) != sorted(want) or len(got) != len(set(got)):
        raise RuntimeError(f'{part}: {len(got)} rows vs {len(want)} selected (missing {sorted(set(want) - set(got))[:4]})')
    if {r['eval_sha'] for r in rows} != {C.EVAL_SHA} or C.EVAL_SHA == 'unknown':       # one sha = this checkout's commit
        raise RuntimeError(f'{part}: eval shas {sorted({r["eval_sha"] for r in rows})} vs this checkout {C.EVAL_SHA}')
    byk = {(t, su, k, ds, s): (t, su, k, ds, s, p, d) for t, su, k, ds, s, p, d in sel}
    for r in rows:
        walk_finite(r)
        check_row(part, r, byk[(r['task'], r['suite'], r['cond'], r['ds'], r['seed'])])
    if part == 'kd':                                                      # Codex I P2: one Neocortex parameter set per model and dataset
        pset = {}
        for r in rows:
            pset.setdefault((r['task'], r['cond'], r['ds']), set()).add(tuple(r['param_names']))
        bad = [g for g, v in pset.items() if len(v) != 1]
        if bad:
            raise RuntimeError(f'kd: Neocortex parameter names differ across seeds for {bad}')
    order = {w: i for i, w in enumerate(want)}
    return sorted(rows, key=lambda r: order[(r['task'], r['suite'], r['cond'], r['ds'], r['seed'])])


def mean(xs):
    return float(np.mean(xs))


def fmt_mean(xs, f):
    """mean of the defined values (None = undefined: zero gradient), with the count when some are undefined."""
    v = [x for x in xs if x is not None]
    if not v:
        return 'undefined'
    return format(float(np.mean(v)), f) + ('' if len(v) == len(xs) else f' ({len(v)} / {len(xs)} defined)')


def seeds_of(rows):
    return [r['seed'] for r in rows]


def group(rows, keyf):
    g = {}
    for r in rows:
        g.setdefault(keyf(r), []).append(r)
    return g


def summarize(part, res=None, cls=None):
    rows = load(part, res, cls)
    L = [f'# qa13 diagnostics — {part} (report only; eval sha {rows[0]["eval_sha"]})', '']
    if part == 'readout':
        L += ['Per-position recall R^2 (lags 2 / 3 / 4), token-mean class probe macro-F1 (%), per training condition (query source) and '
              'readout; mean over seeds 42 / 7 / 2026 (per-seed values in the json).', '',
              '| trained with | readout | R^2 lag 2 | lag 3 | lag 4 | class F1 | const share | rate |', '|---|---|---|---|---|---|---|---|']
        for k, rs in group(rows, lambda r: r['cond']).items():
            for nm in ('pre', 'post', 'spk'):
                rr = [r['readouts'][nm] for r in rs]
                L.append(f'| {READOUT[k]} | {nm} | ' + ' | '.join(f'{mean([x["recall"][str(l)] for x in rr]):.4f}' for l in LAGS)
                         + f' | {mean([x["class_f1"] for x in rr]):.2f} | {mean([x["dist"]["const_share"] for x in rr]):.3f} | '
                         + (f'{mean([x["dist"]["rate"] for x in rr]):.4f}' if nm == 'spk' else '—') + ' |')
            tk = [r['token'] for r in rs]
            L.append(f'| {READOUT[k]} | current token | ' + ' | '.join(f'{mean([x["recall"][str(l)] for x in tk]):.4f}' for l in LAGS)
                     + f' | {mean([x["class_f1"] for x in tk]):.2f} | — | — |')
        L += ['', '| trained with | test F1 (RESULT) | attention adds / beat | q_bn in const share | q_bn out zero share |', '|---|---|---|---|---|']
        for k, rs in group(rows, lambda r: r['cond']).items():
            L.append(f'| {READOUT[k]} | {mean([100 * r["result"]["f1"] for r in rs]):.3f} | {mean([r["attn"]["adds_per_sample"] for r in rs]):,.0f} | '
                     f'{mean([r["own_query"]["bn_in"]["const_share"] for r in rs]):.3f} | {mean([r["own_query"]["bn_out_zero_share"] for r in rs]):.3f} |')
    elif part == 'pe':
        L += ['Test-time bias variants vs the learned bias (ETT: % change of MSE and of MAE, mean over the 12 cells; MIT-BIH: macro-F1 %p). '
              'Test-time interventions on a fixed checkpoint, not a causal decomposition.', '',
              '| task | model | variant | MSE % or F1 %p (mean) | MAE % (mean) | per cell (dataset seed: MSE / MAE, or F1) |', '|---|---|---|---|---|---|']
        for (t, k), rs in group(rows, lambda r: (r['task'], r['cond'])).items():
            for nm in ('const', 'pos', 'zero'):
                if t == 'mit':
                    xs = [r['variants'][nm]['d_f1'] for r in rs]
                    L.append(f'| {t} | {k} | {nm} | {mean(xs):+.3f} | — | ' + ', '.join(f'{r["seed"]}: {x:+.3f}' for r, x in zip(rs, xs)) + ' |')
                else:
                    xs = [r['variants'][nm]['d_mse_pct'] for r in rs]
                    ys = [r['variants'][nm]['d_mae_pct'] for r in rs]
                    L.append(f'| {t} | {k} | {nm} | {mean(xs):+.3f} | {mean(ys):+.3f} | '
                             + ', '.join(f'{r["ds"]} {r["seed"]}: {x:+.3f} / {y:+.3f}' for r, x, y in zip(rs, xs, ys)) + ' |')
        L += ['', '| task | model | mean absolute constant over heads / modules | position-part std mean |', '|---|---|---|---|']
        for (t, k), rs in group(rows, lambda r: (r['task'], r['cond'])).items():
            L.append(f'| {t} | {k} | {mean([abs(c) for r in rs for mo in r["modules"] for c in mo["const"]]):.4f} | '
                     f'{mean([v for r in rs for mo in r["modules"] for v in mo["pos_std"]]):.4f} |')
    elif part == 'tok':
        L += ['Attention additions are sums of float32 counters inside layers.py (Codex F P3: not exact integers above 2^24 per batch); '
              'attention µJ = additions x 0.9 pJ (an estimate under that AC cost, on 4096 test beats), not hardware energy.', '',
              '| condition | tokens | val F1 (%) | syops µJ | attention adds / beat | attention µJ | attn_lif input mean absolute value | attn_lif rate |',
              '|---|---|---|---|---|---|---|---|']
        for k, rs in group(rows, lambda r: r['cond']).items():
            L.append(f'| {k} | {rs[0]["n_tokens"]} | {mean([100 * r["result"]["val_f1"] for r in rs]):.3f} | {mean([r["result"]["syn_energy_uJ"] for r in rs]):.2f} | '
                     f'{mean([r["attn"]["adds_per_sample"] for r in rs]):,.0f} | {mean([r["attn"]["attn_uJ"] for r in rs]):.3f} | '
                     f'{mean([mo["lif_in"]["abs_mean"] for r in rs for mo in r["modules"]]):.4f} | {mean([mo["lif_rate"] for r in rs for mo in r["modules"]]):.4f} |')
    elif part == 'teps':
        L += ['| task | model | dataset | seed | neuron | effective tau (2 / 4 / 8 / 16 + tanh eps) | saturated |', '|---|---|---|---|---|---|---|']
        for r in rows:
            for n in r['neurons']:
                if r['cond'] == 'teps':
                    L.append(f'| {r["task"]} | teps | {r["ds"]} | {r["seed"]} | {n["neuron"]} | ' + ' / '.join(f'{v:.3f}' for v in n['tau_eff'])
                             + f' | {n["n_sat"]} |')
        nsat = sum(n['n_sat'] for r in rows if r['cond'] == 'teps' for n in r['neurons'])
        nbr = sum(len(n['eps']) for r in rows if r['cond'] == 'teps' for n in r['neurons'])   # Codex J: denominator = teps branches
        L += ['', f'saturated branches (|tanh eps| > 0.9): {nsat} of {nbr} teps branches; max |eps| over all: '
              f'{max(n["max_abs_eps"] for r in rows if r["cond"] == "teps" for n in r["neurons"]):.4f}; tauh rows carry 2 / 4 / 8 / 16 without eps (checked).']
    elif part == 'kd':
        L += ['Training-mode pass on a fixed training subset (BatchNorm train mode, Dropout off), means over batches and seeds. Task loss as in '
              'training (MIT-BIH class-weighted CE, ETT L1). Gradient norms w.r.t. the trainable Neocortex parameters (surrogate gradients of the '
              'spiking path). Loss ratios are not optimisation influence; grad kd / grad task is the ratio of the batch sums of the norms; the cosine '
              'column is the mean of the defined per-batch cosines (a mean near 0 does not show per-batch orthogonality; Codex I P2); kd '
              'baselines are in-batch (zero prediction = target mean square; per-unit mean; per-position-and-unit mean).', '',
              '| task | model | lambda | task loss | kd loss | lambda x kd / task | grad kd / grad task | grad cosine | kd zero-pred | kd mean-pred | kd pos-mean-pred | rate (train BN) | all-zero (train BN) | rate (eval BN) |',
              '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for (t, k), rs in group(rows, lambda r: (r['task'], r['cond'])).items():
            tr = [r['train'] for r in rs]
            lams = '/'.join(sorted({format(x['lam'], 'g') for x in tr}))
            L.append(f'| {t} | {k} | {lams} | {mean([x["task_loss"] for x in tr]):.4f} | {mean([x["kd_loss"] for x in tr]):.4f} | '
                     f'{fmt_mean([x["ratio"] for x in tr], ".3f")} | {fmt_mean([x["grad_ratio"] for x in tr], ".3f")} | {fmt_mean([x["grad_cos"] for x in tr], "+.3f")} | '
                     f'{mean([x["target_ms"] for x in tr]):.4f} | {mean([x["kd_mean_baseline"] for x in tr]):.4f} | {mean([x["kd_posmean_baseline"] for x in tr]):.4f} | '
                     f'{mean([x["rate"] for x in tr]):.4f} | {mean([x["zero_vec_share"] for x in tr]):.3f} | {mean([r["eval"]["rate"] for r in rs]):.4f} |')
    txt = '\n'.join(L) + '\n'
    open(os.path.join(OUTD, f'{part}-summary.md'), 'w').write(txt)
    json.dump(rows, open(os.path.join(OUTD, f'{part}-rows-all.json'), 'w'), indent=1)
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', required=True, choices=sorted(FUN))
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshard', type=int, default=1)
    ap.add_argument('--res', default=None, help='forecasting results root (default: this checkout)')
    ap.add_argument('--cls', default=None, help='classification results root (default: this checkout)')
    ap.add_argument('--summarize', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--task', choices=('mit', 'ett'))
    ap.add_argument('--cond')
    ap.add_argument('--dir')
    a = ap.parse_args()
    if a.smoke:
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        r = FUN[a.part](a.task, a.cond, a.dir, None)
        walk_finite(r)
        s = json.dumps(r, indent=1)
        print(s if len(s) < 8000 else s[:8000] + '\n...')
        print(f'smoke {a.part} {a.task} {a.cond}: {time.time() - t0:.1f} s, peak GPU {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB')
        return 0
    if a.summarize:
        summarize(a.part, a.res, a.cls)
        return 0
    run(a.part, a.shard, a.nshard, a.res, a.cls)
    return 0


if __name__ == '__main__':
    sys.exit(main())
