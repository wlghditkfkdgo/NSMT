"""MODI 2026-12-13 (user request 12-12 item 2 "[첫 token으로 branch를 미리 채우기] 실험에서 '위치 구조가 크게 줄어든 이유'에 대하여
분석해"; design after Codex design audit B, implementation after Codex implementation audit E; pre-registered in docs/MODI_PROJECT_LOG.md):
why the first-token fill model's Neocortex output carries much less position structure than the base model (MIT-BIH, log 2026-12-12
01:24: position decoding 0.727 -> 0.505, position share of the output variance 0.076 -> 0.015). No backbone retraining (the probes
are fitted). Linear algebra in torch float64 on the GPU.

Models: base = pop LIF (나) rd_pop_lif_memd (flif-v1-mitbih-rd, sha ebcf18399; ETT flif-v1-ett-hdrop0.1, 1bc86ed99) and fill = the
same with first-token fill (flif-v1-mitbih-fill / flif-v1-ett-fill, 91e8bdc45); MIT-BIH seeds 42 / 7 / 2026 (readings), ETT 4 datasets
x 3 seeds (numbers only, no readings). The loaded config must carry the key's seed (and dataset). Samples exactly as cvp_eval.py:
fit = training sample (MIT-BIH 8192 beats; ETT 2048 windows x channels), score = evenly spaced test sample (4096 / 1024). Every
BatchNorm in eval mode with the checkpoint statistics. One cuDNN policy for the whole process (deterministic, no benchmark).
Representation F [S, N, D] (sample, token position, unit): V_pos = mean_t ||mean_i F_it - mean F||^2, V_within = mean_t mean_i
||F_it - mean_i F_it||^2, share = V_pos / (V_pos + V_within) (= cvp_eval between_pos_share); norm = mean ||F_it||; position decoding
= cvp_eval.pos_accuracy (standardised ridge one-hot of the token index, fit on fit, scored on score).
  A  stages: the raw tokens; per Neocortex population neuron (embedding, then each layer) its input current, its 4 branch states
     (after the update), the soma drive sum_k w_k b_k, its soma membrane before reset, its spikes; the final output memd (the q_bn
     input) and the query (q_bn output). Input structure: share of all-zero raw tokens per position.
  B  2 x 2 initial-state swap: weights {base, fill} x branch initialisation {zero, first (every member at the neuron's own token-0
     current)}, the init_first flag set on every Neocortex population neuron (checked). init effect E(w) = metric(w, first) -
     metric(w, zero); the difference E(fill) - E(base) is reported per seed (not tested).
  C  replay: each neuron's input currents recorded in the network run (w, zero init) are replayed through that neuron alone with
     zero and first initialisation; check b_first - b_zero = a_k^(t+1) c_0 (a_k = 1 - 1 / tau_k, c_0 = that neuron's token-0
     current); split the init term into the population mean of c_0 (common decaying profile) and the per-sample deviation; V_pos /
     V_within of the zero-start branches, the init term and both parts.
  D  first-token decodability (Codex E: two targets): ridge R^2 at each position t from memd at t of (main) the raw first token
     (the same target for every model and cell) and (report) the model's own embedding token-0 input current (a different target
     per weight set). Linear decodability, not causal retention: later tokens correlated with the first one also raise it.
Readings (pre-registered; MIT-BIH, 3 seeds; observed-fact labels, Codex E):
  F1 init effect on the memd position decoding, per weight set: decrease criterion met if mean E <= -0.05 and E < 0 in >= 2 / 3 seeds
     (increase likewise). Label: 'decrease criterion met in both weight sets' / 'only in the fill weights' / 'only in the base
     weights' / 'in neither' (any increase -> 'other'); a label is not a test of the difference between the two effects (that
     difference is reported per seed). Same rule on the share with log ratios (|mean ln(share_first / share_zero)| >= ln 1.5 with
     >= 2 / 3 seeds of that sign).
  F2 native fill vs native base at memd: rho_pos = V_pos ratio, rho_within = V_within ratio (per seed, log): 'up' / 'down' if mean ln
     rho >= / <= +- ln 1.25 and >= 2 / 3 seeds beyond it, else 'kept' if |mean ln rho| <= ln 1.25 and >= 2 / 3 seeds inside, else
     'mixed' (at the exact boundary up / down take precedence). Label: pos kept + within up = 'mainly the denominator
     (within-position variance up)'; pos down + within kept = 'mainly the numerator (between-position variance down)'; pos down +
     within up = 'both'; else 'other'. Absolute variances of different representations also depend on their scale.
  F3 raw first-token decodability (common target): mean over t >= 3 of R^2(fill native) - R^2(base native) >= 0.05 with 3 / 3 seeds
     > 0 -> 'the raw first token is more linearly decodable from later fill-model outputs'; the same rule for the init swap inside
     each weight set (first - zero, same weights). The own-current form is reported with the same numbers, not read.
  Gates (fail-closed, checked when computed and again when the rows are read): the native base / fill memd share and position
  decoding equal the stored cvp_eval rows (|difference| <= 1e-6); memd = the q_bn input (bitwise) and query = the q_bn output; the
  replayed last-neuron membrane before reset equals memd (max abs <= 1e-5 x (1 + max |memd|)); the replay identity holds (max abs
  <= 1e-4 x (1 + max |c_0|)); every flag set as intended; training shas as registered; config seed / dataset = the key; the row
  schema (cells, stages, neurons, branches, positions) complete; one evaluation sha = this checkout's commit; all metrics finite; no
  duplicate JSON keys.
usage (classification folder): python fillpos_eval.py --task mb|ett [--shard i --nshard n] | --summarize --task mb|ett | --smoke [--task]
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
from neurons import LIFNeuron  # noqa: E402

torch.backends.cudnn.deterministic = True                            # Codex E P3: one backend policy for every key of a process
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.enabled = True
BACKEND = dict(cudnn_deterministic=True, cudnn_benchmark=False, deterministic_algorithms=bool(torch.are_deterministic_algorithms_enabled()))

DEV = C.DEV
SHA = {('mb', 'base'): 'ebcf18399', ('mb', 'fill'): '91e8bdc45', ('ett', 'base'): '1bc86ed99', ('ett', 'fill'): '91e8bdc45'}
OUTD = {'mb': os.path.join(C.RES, 'flif-v1-mitbih-fillpos'), 'ett': os.path.join(C.FC, 'flif-v1-ett-fillpos')}
CVPD = {'mb': os.path.join(C.RES, 'flif-v1-mitbih-cvp'), 'ett': os.path.join(C.FC, 'flif-v1-ett-cvp')}
NTOK = {'mb': 11, 'ett': 24}
K = 4
LAMBDA = 1e-2
INITS = ('zero', 'first')
WEIGHTS = ('base', 'fill')
CELLS = tuple(f'{w}/{i}' for w in WEIGHTS for i in INITS)
TOL_GATE, TOL_REPLAY, TOL_ID = 1e-6, 1e-5, 1e-4
MKEYS = {'v_pos', 'v_within', 'share', 'norm', 'pos_acc'}
NSTAGE = ('cur',) + tuple(f'b{k}' for k in range(K)) + ('drive', 'pre', 'spk')


def stop(msg):
    raise RuntimeError(f'STOP: {msg}')


def neo_neurons(body):
    emb = [n for n in body.encoding_neo.modules() if isinstance(n, LIFNeuron)]
    tb = [n for n in body.time_block.modules() if isinstance(n, LIFNeuron)]
    found = emb + tb
    if len(emb) != 1 or len(tb) < 1 or any(type(n).__name__ != 'PopulationFLIF' for n in found):
        stop(f'{len(emb)} + {len(tb)} Neocortex neurons / types {[type(n).__name__ for n in found]}')
    if any(n.num_members != K for n in found):
        stop(f'Neocortex neurons with {[n.num_members for n in found]} branches (want {K})')
    return found


def set_init(neurons, init):
    first = init == 'first'
    for n in neurons:
        if first:
            n._check_init_first()
        n.init_first = first
    if any(bool(getattr(n, 'init_first', False)) != first for n in neurons):
        stop('init flag not set on every Neocortex neuron')


@torch.no_grad()
def capture(task, m, body, X, neurons):
    """per neuron its input current [S', N, D]; memd (neo_forward o) and the q_bn input / output [S', N, D]; raw tokens [S', N, P]
    (float32, CPU)."""
    cur = [[] for _ in neurons]
    qin, qout, tok, memd = [], [], [], []

    def pre(mod, inp, i):
        if not inp or inp[0].dim() != 3:
            stop(f'neuron {i}: input current not positional [T, B, D]')
        cur[i].append(inp[0].detach().float().cpu())
    hs = [n.register_forward_pre_hook(lambda mod, inp, i=i: pre(mod, inp, i)) for i, n in enumerate(neurons)]
    qb = body.data_block[0].ssa.q_bn

    def qhook(mod, inp, out):                                        # returns None: a forward hook's return value replaces the output
        qin.append(inp[0].detach().float().cpu())
        qout.append(out.detach().float().cpu())
    hq = qb.register_forward_hook(qhook)
    orig = type(body).neo_forward.__get__(body)

    def nf(neo_in, org_seq=None):
        e, o = orig(neo_in, org_seq)
        tok.append(neo_in[:, :, 0].detach().float().cpu())
        memd.append(o[:, :, 0].detach().float().cpu())
        return e, o
    body.neo_forward = nf
    try:
        functional.reset_net(m)
        for s in range(0, len(X), C.BATCH[task]):
            m(X[s:s + C.BATCH[task]].to(DEV))
            functional.reset_net(m)
    finally:
        for h in hs:
            h.remove()
        hq.remove()
        body.__dict__.pop('neo_forward', None)
    calls = {len(c) for c in cur} | {len(tok)}
    if len(calls) != 1 or len(qin) % len(tok) != 0:
        stop(f'capture: unequal call counts {calls}, q_bn {len(qin)}')
    k = len(qin) // len(tok)                                          # q_bn may run more than once per forward (hippocampus steps)
    out = dict(cur=[torch.cat(c, 1).transpose(0, 1).contiguous() for c in cur],          # [S', N, D]
               memd=torch.cat(memd, 1).transpose(0, 1).contiguous(), tok=torch.cat(tok, 1).transpose(0, 1).contiguous())
    if out['memd'].shape[1] != NTOK[task]:
        stop(f'{out["memd"].shape[1]} tokens (want {NTOK[task]})')
    qi = [torch.cat(qin[j::k], 0) for j in range(k)]
    qo = [torch.cat(qout[j::k], 0) for j in range(k)]
    # gate: every q_bn call reads memd ([B, D, N] channel-first) and gives the same output (eval BatchNorm of the same input)
    ref = out['memd'].transpose(-1, -2)
    for j in range(k):
        if qi[j].shape != ref.shape or not torch.equal(qi[j], ref) or not torch.equal(qo[j], qo[0]):
            stop(f'q_bn call {j}: input != memd or output != the first call')
    out['query'] = qo[0].transpose(-1, -2).contiguous()
    return out


@torch.no_grad()
def replay(neuron, cur, init, chunk=4096):
    """one neuron alone on currents [S, N, D]: branches [S, N, D, K], soma drive / membrane before reset / spikes [S, N, D]."""
    keep = bool(getattr(neuron, 'init_first', False))
    neuron.init_first = init == 'first'
    br, drv, pre, spk = [], [], [], []
    try:
        for s in range(0, cur.shape[0], chunk):
            x = cur[s:s + chunk].transpose(0, 1).contiguous().to(DEV)                  # [N, B, D]
            out, aux = neuron(x, return_aux=True, analog='pre')
            b = aux['state']                                                            # [N, B, D, K]
            br.append(b.transpose(0, 1).float().cpu())
            drv.append((neuron.soma.weight * b).sum(-1).transpose(0, 1).float().cpu())
            pre.append(aux['analog'].transpose(0, 1).float().cpu())
            spk.append(out.transpose(0, 1).float().cpu())
    finally:
        neuron.init_first = keep
    return torch.cat(br, 0), torch.cat(drv, 0), torch.cat(pre, 0), torch.cat(spk, 0)


def vdec(F):
    """V_pos, V_within, share, norm of F [S, N, D] (float64 on DEV)."""
    mu_t = F.mean(0)
    mu = mu_t.mean(0)
    vp = float(((mu_t - mu) ** 2).sum(-1).mean())
    vw = float(((F - mu_t) ** 2).sum(-1).mean())
    return dict(v_pos=vp, v_within=vw, share=(vp / (vp + vw) if vp + vw > 0 else float('nan')), norm=float(F.norm(dim=-1).mean()))


def metrics(Ff, Ft, decode=True):
    Ff = Ff.to(DEV, torch.float64)
    r = vdec(Ff)
    if decode:
        r['pos_acc'] = C.pos_accuracy(Ff, Ft.to(DEV, torch.float64))
    return r


def ridge_r2(Xf, Yf, Xt, Yt):
    """standardised ridge (lambda = 1e-2 x n_fit, cvp_eval recipe), multi-output R^2 on the score set (pooled over outputs)."""
    mu, sd = Xf.mean(0), Xf.std(0)
    ok = sd > 1e-12
    Zf = torch.zeros_like(Xf); Zt = torch.zeros_like(Xt)
    Zf[:, ok] = (Xf[:, ok] - mu[ok]) / sd[ok]; Zt[:, ok] = (Xt[:, ok] - mu[ok]) / sd[ok]
    ym = Yf.mean(0)
    A = Zf.T @ Zf + LAMBDA * Zf.shape[0] * torch.eye(Zf.shape[1], dtype=Zf.dtype, device=Zf.device)
    W = torch.linalg.solve(A, Zf.T @ (Yf - ym))
    P = Zt @ W + ym
    ss_res = float(((Yt - P) ** 2).sum())
    ss_tot = float(((Yt - Yt.mean(0)) ** 2).sum())
    return 1. - ss_res / ss_tot if ss_tot > 0 else float('nan')


def residue(cf, ct, target):
    """R^2 of the first-token target from memd at each position t: target 'raw' = the raw token 0 (same for every model), 'cur' =
    the embedding neuron's token-0 input current (this weight set's own)."""
    if target == 'raw':
        yf, yt = cf['tok'][:, 0], ct['tok'][:, 0]
    else:
        yf, yt = cf['cur'][0][:, 0], ct['cur'][0][:, 0]
    yf, yt = yf.to(DEV, torch.float64), yt.to(DEV, torch.float64)
    N = cf['memd'].shape[1]
    return [ridge_r2(cf['memd'][:, t].to(DEV, torch.float64), yf, ct['memd'][:, t].to(DEV, torch.float64), yt) for t in range(N)]


def stage_metrics(cf, ct, neurons, init):
    """A: every stage of one (weights, init) cell; replays each neuron on its own recorded currents with the same init."""
    out = {'token': metrics(cf['tok'], ct['tok'])}
    zf = cf['tok'].reshape(cf['tok'].shape[0], cf['tok'].shape[1], -1).abs().amax(-1) == 0
    out['token_zero_share'] = [float(v) for v in zf.double().mean(0)]
    last = None
    for j, n in enumerate(neurons):
        rf, rt = replay(n, cf['cur'][j], init), replay(n, ct['cur'][j], init)
        if rf[0].shape[-1] != K:
            stop(f'neuron {j}: {rf[0].shape[-1]} branches')
        out[f'n{j}.cur'] = metrics(cf['cur'][j], ct['cur'][j])
        for k in range(K):
            out[f'n{j}.b{k}'] = metrics(rf[0][..., k], rt[0][..., k])
        out[f'n{j}.drive'] = metrics(rf[1], rt[1])
        out[f'n{j}.pre'] = metrics(rf[2], rt[2])
        out[f'n{j}.spk'] = metrics(rf[3], rt[3])
        out[f'n{j}.rate'] = float(rf[3].mean())
        last = (rf[2], rt[2])
    rel = 0.
    for got, ref, nm in ((last[0], cf['memd'], 'fit'), (last[1], ct['memd'], 'score')):
        e = float((got - ref).abs().max()) / (1. + float(ref.abs().max()))
        if not e <= TOL_REPLAY:
            stop(f'replayed last-neuron membrane != memd ({nm}: relative {e:.3e})')
        rel = max(rel, e)
    out['replay_rel'] = rel
    out['memd'] = metrics(cf['memd'], ct['memd'])
    out['query'] = metrics(cf['query'], ct['query'])
    out['residue_raw'] = residue(cf, ct, 'raw')
    out['residue'] = residue(cf, ct, 'cur')
    return out


def decompose(cf, neurons):
    """C: replay identity and the split of the init term (zero-init currents of this weight set, fit sample)."""
    out = {}
    for j, n in enumerate(neurons):
        c = cf['cur'][j]
        bz = replay(n, c, 'zero')[0]
        bf = replay(n, c, 'first')[0]
        tau = n.current_tau().detach().double().cpu().reshape(-1)                      # [K]
        a = 1. - 1. / tau
        N = c.shape[1]
        powv = torch.stack([a ** (t + 1) for t in range(N)], 0)                         # [N, K]
        c0 = c[:, 0].double()                                                            # [S, D]
        term = c0[:, None, :, None] * powv[None, :, None, :]                             # [S, N, D, K]
        diff = (bf.double() - bz.double())
        rel = float((diff - term).abs().max()) / (1. + float(c0.abs().max()))
        if not rel <= TOL_ID:
            stop(f'neuron {j}: replay identity b_first - b_zero = a^(t+1) c_0 fails (relative {rel:.3e})')
        common = c0.mean(0)[None, None, :, None] * powv[None, :, None, :]
        dev = term - common
        rows = []
        for k in range(bz.shape[-1]):
            r = dict(tau=float(tau[k]), a=float(a[k]), weight_mean=float(n.soma.weight[:, k].mean()))
            for nm, F in (('zero', bz[..., k]), ('first', bf[..., k]), ('term', term[..., k]), ('common', common.expand_as(term)[..., k]),
                          ('dev', dev[..., k])):
                r[nm] = vdec(F.to(DEV, torch.float64))
            # cross term of V_within(first) = V_within(zero) + V_within(dev) + 2 cov
            z = bz[..., k].double(); d = dev[..., k]
            r['cross_within'] = float((2 * ((z - z.mean(0)) * (d - d.mean(0))).sum(-1)).mean())
            rows.append(r)
        out[f'n{j}'] = dict(identity_rel=rel, branches=rows)
    return out


def loads_strict(ln):
    def hook(pairs):
        ks = [k for k, _ in pairs]
        if len(ks) != len(set(ks)):
            stop(f'duplicate JSON keys {sorted({k for k in ks if ks.count(k) > 1})}')
        return dict(pairs)
    return json.loads(ln, object_pairs_hook=hook)


def stored_cvp(task, model, key):
    rows = []
    for f in sorted(os.listdir(CVPD[task])):
        if f.startswith(f'{model}-shard') and f.endswith('.jsonl'):
            rows += [loads_strict(ln) for ln in open(os.path.join(CVPD[task], f)) if ln.strip()]
    got = [r for r in rows if tuple(r['key']) == tuple(key) and r['model'] == model]
    if len(got) != 1:
        stop(f'stored cvp {task} {model} {key}: {len(got)} rows')
    if got[0]['ckpt_sha'] != SHA[(task, model)]:
        stop(f'stored cvp {task} {model} {key}: ckpt sha {got[0]["ckpt_sha"]}')
    return got[0]


def cfg_of(task, key, a, w):
    cfg = dict(seed=int(a.seed), data=(getattr(a, 'data', None) if task == 'ett' else 'MITBIH'))
    if cfg['seed'] != int(key[-1]) or (task == 'ett' and cfg['data'] != key[0]):
        stop(f'{key} {w}: loaded config seed / dataset {cfg} != the key')
    return cfg


def one_key(task, key, dmap):
    t0 = time.time()
    row = dict(task=task, key=list(key), eval_sha=C.EVAL_SHA, backend=BACKEND, ckpt_sha={}, cfg={}, cells={}, decomp={}, gate={})
    for w in WEIGHTS:
        d = dmap[w]
        if d['sha'] != SHA[(task, w)]:
            stop(f'{key} {w}: training sha {d["sha"]}')
        row['ckpt_sha'][w] = d['sha']
        m, body, a = C.build(task, d)
        row['cfg'][w] = cfg_of(task, key, a, w)
        native = 'first' if w == 'fill' else 'zero'
        if (getattr(a, 'neo_init', 'zero') == 'first') != (w == 'fill'):
            stop(f'{key}: neo_init {getattr(a, "neo_init", None)} for weights {w}')
        neurons = neo_neurons(body)
        if any(bool(getattr(n, 'init_first', False)) != (native == 'first') for n in neurons):
            stop(f'{key} {w}: native init flags')
        X, _ = C.test_arrays(task, m, a)
        n = len(X)
        Xf = C.train_sample(task, a, C.NFIT_MB if task == 'mb' else C.NFIT_ETT)
        ti = torch.as_tensor(np.unique(np.linspace(0, n - 1, min(C.NTEST_MB if task == 'mb' else C.NTEST_ETT, n)).round().astype(int)))
        Xt = X[ti]
        caps = {}
        for init in INITS:
            set_init(neurons, init)
            cf, ct = capture(task, m, body, Xf, neurons), capture(task, m, body, Xt, neurons)
            row['cells'][f'{w}/{init}'] = stage_metrics(cf, ct, neurons, init)
            caps[init] = cf
        set_init(neurons, native)
        # gate: native memd share and decoding = the stored cvp_eval row
        sc = stored_cvp(task, w, key)
        mine = row['cells'][f'{w}/{native}']['memd']
        dg = dict(share=abs(mine['share'] - sc['between_pos_share']), pos_acc=abs(mine['pos_acc'] - sc['pos_acc']['base']))
        row['gate'][w] = dg
        if not (dg['share'] <= TOL_GATE and dg['pos_acc'] <= TOL_GATE):
            stop(f'{key} {w}: native memd differs from the stored cvp row {dg}')
        row['decomp'][w] = decompose(caps['zero'], neurons)
        nl = len(neurons) - 1
        if row.setdefault('n_layers', nl) != nl:
            stop(f'{key}: {nl} layers in {w} vs {row["n_layers"]}')
        del m, body, caps
        torch.cuda.empty_cache()
    row['time_s'] = round(time.time() - t0, 1)
    walk_finite(row)
    check_row(task, row, key)
    return row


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
    want = {'task', 'key', 'eval_sha', 'backend', 'ckpt_sha', 'cfg', 'cells', 'decomp', 'gate', 'n_layers', 'time_s'}
    if set(r) != want:
        stop(f'{key}: row keys {sorted(set(r) ^ want)} differ')
    if r['task'] != task or list(r['key']) != list(key):
        stop(f'{key}: task / key {r["task"]} {r["key"]}')
    if r['eval_sha'] in ('unknown', '') or r['eval_sha'] != C.EVAL_SHA:
        stop(f'{key}: eval sha {r["eval_sha"]} (this checkout {C.EVAL_SHA})')
    if r['backend'] != BACKEND:
        stop(f'{key}: backend {r["backend"]}')
    if r['ckpt_sha'] != {w: SHA[(task, w)] for w in WEIGHTS}:
        stop(f'{key}: training shas {r["ckpt_sha"]}')
    for w in WEIGHTS:
        c = r['cfg'].get(w, {})
        if c.get('seed') != int(key[-1]) or (task == 'ett' and c.get('data') != key[0]):
            stop(f'{key} {w}: config {c}')
    nl = r['n_layers']
    if not (isinstance(nl, int) and nl >= 1):
        stop(f'{key}: n_layers {nl}')
    N = NTOK[task]
    stages = {'token', 'token_zero_share', 'memd', 'query', 'residue', 'residue_raw', 'replay_rel'}
    stages |= {f'n{j}.{s}' for j in range(nl + 1) for s in NSTAGE + ('rate',)}
    if set(r['cells']) != set(CELLS):
        stop(f'{key}: cells {sorted(r["cells"])}')
    for cn, cell in r['cells'].items():
        if set(cell) != stages:
            stop(f'{key} {cn}: stages {sorted(set(cell) ^ stages)[:6]} differ')
        for s, v in cell.items():
            if s in ('token_zero_share', 'residue', 'residue_raw'):
                if not (isinstance(v, list) and len(v) == N):
                    stop(f'{key} {cn} {s}: length {len(v) if isinstance(v, list) else v}')
            elif s.endswith('.rate'):
                if not 0. <= v <= 1.:
                    stop(f'{key} {cn} {s}: {v}')
            elif s == 'replay_rel':
                if not 0. <= v <= TOL_REPLAY:
                    stop(f'{key} {cn}: replay gate {v}')
            elif set(v) != MKEYS or not 0. <= v['pos_acc'] <= 1. or not 0. <= v['share'] <= 1.:
                stop(f'{key} {cn} {s}: metric keys / ranges {v}')
    if set(r['gate']) != set(WEIGHTS) or any(set(g) != {'share', 'pos_acc'} or not (g['share'] <= TOL_GATE and g['pos_acc'] <= TOL_GATE)
                                             for g in r['gate'].values()):
        stop(f'{key}: stored-row gate {r["gate"]}')
    if set(r['decomp']) != set(WEIGHTS):
        stop(f'{key}: decomposition weight sets {sorted(r["decomp"])}')
    for w, dw in r['decomp'].items():
        if set(dw) != {f'n{j}' for j in range(nl + 1)}:
            stop(f'{key} {w}: decomposition neurons {sorted(dw)}')
        for j, dn in dw.items():
            if set(dn) != {'identity_rel', 'branches'} or not 0. <= dn['identity_rel'] <= TOL_ID or len(dn['branches']) != K:
                stop(f'{key} {w} {j}: identity gate / branches')


def keys(task):
    b, f = dict(C.runs(task, 'base')), dict(C.runs(task, 'fill'))
    if sorted(b) != sorted(f):
        stop('base / fill keys differ')
    return [(k, dict(base=b[k], fill=f[k])) for k in b]


def run(task, shard, nshard):
    os.makedirs(OUTD[task], exist_ok=True)
    ks = keys(task)
    path = os.path.join(OUTD[task], f'rows-shard{shard}of{nshard}.jsonl')
    if os.path.exists(path):
        stop(f'{path} exists')
    with open(path, 'w') as fh:
        for i, (k, dm) in enumerate(ks):
            if i % nshard != shard:
                continue
            r = one_key(task, k, dm)
            fh.write(json.dumps(r) + '\n'); fh.flush()
            print(f'done {task} {k} {r["time_s"]} s; gate {r["gate"]}', flush=True)


# ---------------------------------------------------------------------------------------------------------------- readings
def clear(xs, thr, need):
    """'decrease' / 'increase' / 'no clear' by mean and sign count (fail-closed on NaN)."""
    if any(not math.isfinite(x) for x in xs):
        return 'undefined'
    mu = float(np.mean(xs))
    if mu <= -thr and sum(x < 0 for x in xs) >= need:
        return 'decrease'
    if mu >= thr and sum(x > 0 for x in xs) >= need:
        return 'increase'
    return 'no clear'


def band(xs, thr, need):
    """log ratios: 'up' / 'down' beyond +- thr (mean, >= need seeds beyond), 'kept' inside (mean, >= need seeds inside), else 'mixed'."""
    if any(not math.isfinite(x) for x in xs):
        return 'undefined'
    mu = float(np.mean(xs))
    if mu >= thr and sum(x >= thr for x in xs) >= need:
        return 'up'
    if mu <= -thr and sum(x <= -thr for x in xs) >= need:
        return 'down'
    if abs(mu) <= thr and sum(abs(x) <= thr for x in xs) >= need:
        return 'kept'
    return 'mixed'


def numbers(rows):
    """the quantities behind F1-F3 (every task)."""
    out = {}
    for w in WEIGHTS:
        out[f'E_pos_acc_{w}'] = [r['cells'][f'{w}/first']['memd']['pos_acc'] - r['cells'][f'{w}/zero']['memd']['pos_acc'] for r in rows]
        out[f'ln_share_{w}'] = [math.log(r['cells'][f'{w}/first']['memd']['share'] / r['cells'][f'{w}/zero']['memd']['share']) for r in rows]
    out['E_diff_fill_minus_base'] = [f - b for f, b in zip(out['E_pos_acc_fill'], out['E_pos_acc_base'])]
    out['ln_rho_pos'] = [math.log(r['cells']['fill/first']['memd']['v_pos'] / r['cells']['base/zero']['memd']['v_pos']) for r in rows]
    out['ln_rho_within'] = [math.log(r['cells']['fill/first']['memd']['v_within'] / r['cells']['base/zero']['memd']['v_within']) for r in rows]
    for tgt in ('residue_raw', 'residue'):
        for nm, (a, b) in (('native', ('fill/first', 'base/zero')), ('swap_base', ('base/first', 'base/zero')), ('swap_fill', ('fill/first', 'fill/zero'))):
            out[f'gap_{tgt}_{nm}'] = [float(np.mean(r['cells'][a][tgt][3:])) - float(np.mean(r['cells'][b][tgt][3:])) for r in rows]
    return out


def readings(rows):
    need = 2
    q = numbers(rows)
    out = dict(numbers=q)
    v = {}
    for w in WEIGHTS:
        v[w] = clear(q[f'E_pos_acc_{w}'], 0.05, need)
        out[f'F1_{w}'] = dict(mean=float(np.mean(q[f'E_pos_acc_{w}'])), verdict=v[w], mean_ln_share=float(np.mean(q[f'ln_share_{w}'])),
                              verdict_share=clear(q[f'ln_share_{w}'], math.log(1.5), need))
    if 'increase' in v.values() or 'undefined' in v.values():
        lab = 'other: ' + ' / '.join(f'{w} {v[w]}' for w in WEIGHTS)
    else:
        lab = {(True, True): 'decrease criterion met in both weight sets', (False, True): 'decrease criterion met only in the fill weights',
               (True, False): 'decrease criterion met only in the base weights', (False, False): 'decrease criterion met in neither'}[
            (v['base'] == 'decrease', v['fill'] == 'decrease')]
    out['F1_label'] = lab
    out['F1_effect_difference_per_seed'] = q['E_diff_fill_minus_base']
    bp, bw = band(q['ln_rho_pos'], math.log(1.25), need), band(q['ln_rho_within'], math.log(1.25), need)
    out['F2'] = dict(pos=bp, within=bw,
                     label=('mainly the denominator (within-position variance up)' if (bp, bw) == ('kept', 'up') else
                            'mainly the numerator (between-position variance down)' if (bp, bw) == ('down', 'kept') else
                            'both' if (bp, bw) == ('down', 'up') else f'other ({bp} / {bw})'))
    for nm in ('native', 'swap_base', 'swap_fill'):
        g = q[f'gap_residue_raw_{nm}']
        out[f'F3_{nm}'] = dict(mean=float(np.mean(g)), shown=float(np.mean(g)) >= 0.05 and sum(x > 0 for x in g) == len(g))
    return out


def load(task):
    rows = []
    for f in sorted(os.listdir(OUTD[task])):
        if f.startswith('rows-shard') and f.endswith('.jsonl'):
            rows += [loads_strict(ln) for ln in open(os.path.join(OUTD[task], f)) if ln.strip()]
    want = [list(k) for k, _ in keys(task)]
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
    if task == 'mb':
        o['readings'] = readings(rows)
    else:
        o['numbers_report_only'] = numbers(rows)                     # Codex E: ETT carries no verdict or label
    json.dump(o, open(os.path.join(OUTD[task], 'readings.json'), 'w'), indent=1)
    print(json.dumps(o, indent=1)[:8000])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', choices=('mb', 'ett'))
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshard', type=int, default=1)
    ap.add_argument('--summarize', action='store_true')
    ap.add_argument('--smoke', action='store_true', help='first key of --task (default mb), printed, nothing written')
    a = ap.parse_args()
    if a.smoke:
        t = a.task or 'mb'
        torch.cuda.reset_peak_memory_stats()
        k, dm = keys(t)[0]
        r = one_key(t, k, dm)
        print(json.dumps(dict(task=t, key=k, gate=r['gate'], time_s=r['time_s'], peak_gpu_GB=torch.cuda.max_memory_allocated() / 2 ** 30,
                              memd={c: r['cells'][c]['memd'] for c in r['cells']},
                              residue_raw_mean_t3={c: float(np.mean(r['cells'][c]['residue_raw'][3:])) for c in r['cells']},
                              residue_cur_mean_t3={c: float(np.mean(r['cells'][c]['residue'][3:])) for c in r['cells']},
                              identity={w: {j: r['decomp'][w][j]['identity_rel'] for j in r['decomp'][w]} for w in WEIGHTS}), indent=1))
        return 0
    if a.summarize:
        summarize(a.task)
        return 0
    if a.task is None:
        stop('--task needed')
    run(a.task, a.shard, a.nshard)
    return 0


if __name__ == '__main__':
    sys.exit(main())
