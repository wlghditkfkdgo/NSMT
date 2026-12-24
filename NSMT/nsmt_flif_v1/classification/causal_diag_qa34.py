"""MODI 2026-12-24 (qa34 / C-i, Codex BP priority 1; user decision 12-24 ~10:4x "Codex BP 제안 C-i(0 run)"; pre-registered in
docs/MODI_PROJECT_LOG.md). No training. Test-time interventions on 20 stored checkpoints (fixed weights, eval mode, BatchNorm running
statistics frozen). These are interventions on fixed checkpoints: they measure how the stored models respond to removing / replacing /
reordering attention inputs at test time, not what a model trained that way would do and not a task-contribution proof.

Checkpoints (relative position bias off): MIT-BIH (11 tokens) F = rd_pop_lif_memd and D = spkall_lif (Spikformer(DE)), the stored rows
summarize_qa16.STORED F0 / D0 (strict RESULT parsing and the registered content hashes), weights model_state/best+model.pt (the tested
last-epoch weights of VAL=0 runs); SHD (100 tokens) F = F_pe0 and D = D_pe0 of results/flif-v1-shd-qa30/raw.txt (sha256 pinned),
weights model_state/checkpoint.pth through train_shd_qa30.load_selected (strict). Seeds 42 / 7 / 2026 / 123 / 1024. Every checkpoint and
config file must equal the sha256 in results/flif-v1-qa34/ckpt_sha_precheck.json (pinned; sources: qa19 qint rows for MIT-BIH F, the 12-23 backup manifest of wt-qa30run for
SHD, fixed at this registration for MIT-BIH D).

Model facts (code: layers.SSA_rel_scl; one attention block; no softmax): F: q = q_bn(m) [B, N, C] (m = the last Neocortex layer's
reset-before soma membrane), the same at the T_h = 4 hippocampus steps; D: q = q_lif(q_bn(W_q x)) spikes. k, v = hippocampus spikes
[T_h, B, N, C]. Score A_tij = scale q_ti . k_tj (per head), Z_ti = sum_j A_tij v_tj = the attention-LIF input. SSA_rel_scl multiplies
the scores by self._band(N, scores) when attn_window != 0; this script sets attn_window = -1 and replaces _band on the instance by the
condition's 0/1 mask [N, N] (row = query token i, column = key token j): never the '+ mask * -inf' path (no softmax: 0 x -inf = NaN).
The token-level interventions replace model._tokens_mc on the instance: the original tokens [T_h, B, N, P] / [N, B, 1, P] are built,
then spliced / reordered on the token axis for BOTH paths (hippocampus and Neocortex).

Conditions (every test sample, the same batches; mask conditions on the original tokens; "equal" = torch.equal, exact elementwise):
  plain    attn_window 0, no hook mask (the stored forward)
  full     all-ones mask through the band path (gate: logits and every capture equal to plain)
  causal   lower-triangular incl. the diagonal (key j <= query i)
  rand0-2  matched random mask: row i keeps i and i other columns drawn without replacement from the N - 1 others (row counts = causal;
           3 fixed draws per token count N, the same for every sample, step, head and checkpoint of a task: three prespecified masks,
           not a sample of the random-mask distribution)
  suffix   cut c: tokens 0..c-1 kept, tokens c..N-1 from a donor test sample (fixed derangement of the test indices); under the full and
           the causal mask; MIT-BIH c = 3 / 6 / 9, SHD c = 25 / 50 / 75
  perm     position d: tokens 0..d-1 reordered by a fixed derangement, tokens d..N-1 unchanged; full mask; MIT-BIH d = 3 / 6 / 9 / 10,
           SHD d = 25 / 50 / 75 / 99 (registered reading J4)
  swap     the minimal reorder at the same d: only tokens d-2 and d-1 exchanged (report only; SHD samples end in silent zero bins, so the
           derangement also moves silence into the sequence and changes the recency of the content)
  All interventions act on completed tokens (MIT-BIH: overlapping patches 32 / stride 16, so replaced / reordered neighbours no longer
  share their overlapping samples; token-level prefix invariance is a statement at patch completion times).
Prediction rule (Codex BW P2-6; every condition and every flip): MIT-BIH utils.get_pred on the GPU logits (= cvp_eval / order_eval_rand),
SHD argmax of the float32 GPU softmax (= rhythm_eval.predict); the count where it differs from the logit argmax is reported.
Quantities: task metrics (MIT-BIH macro-F1 (torcheval) and accuracy = correct / n; SHD accuracy as an exact count of 2,264 and macro-F1 =
rhythm_eval.metrics); prediction flips; attention-LIF and block-output firing and spike flips; future score share (full) = sum_{j>i}|A|
/ sum_j|A| pooled over steps, heads, rows and samples, the diagonal share and the off-diagonal future share; the uniform-pair reference
(N - 1) / 2N; future current share = ||Z_full - Z_causal|| / (||Z_causal|| + ||Z_full - Z_causal||) (pooled Frobenius; the mean over the
rows where either norm is non-zero, with the row counts); suffix: prefix (t < c) attention-current relative change (None = undefined),
prefix spike flips, prediction flips and the changed-sample / changed-token fractions, non-zero tokens of the original and the donor
suffix, the fraction of samples whose suffix k / v changed (Codex BW P2-3); perm / swap: R_q = ||q_d(X') - q_d(X)|| / (||q_d(X)|| + 1e-12)
per sample (F: q_bn output; D: the query spikes over T_h x C) with quantiles, the query norm and the absolute change, the between-sample
reference R_q_other (the previous sample of the same batch, same position; descriptive only), the attention current change at d, spike
flips at d, prediction flips, changed-sample / token fractions, the distance from d to the last non-zero predecessor before / after, and
(swap) the fraction of samples whose two exchanged tokens are identical.
Gates (every checkpoint; a failed gate stops the checkpoint, no row is written): checkpoint / config sha256 = the precheck file; config
facts (tokenization, head, options off; SHD also train_shd_qa30.check_model; every BatchNorm in eval with running statistics); per
forward exactly one q capture, one band call (0 for plain), one token build (+ one donor build for suffix), the capture set and shapes,
k / v / S / B (and D's q) 0 / 1 spikes, every capture finite; full = plain (logits and captures) on every batch; full macro-F1 and
accuracy = the RESULT row (<= 1e-6) (SHD: the exact correct count, the stored macro-F1 (6 decimals), the stored test_probs.npz checked
(train_shd_qa30.check_probs) with max abs <= 1e-6 and the same argmax, its sha256 = the precheck); q, k, v equal across the mask
conditions; suffix: the prefix queries and k / v equal (full and causal) and, under the causal mask, the prefix attention current equal
and no prefix attention / block spike flip (Codex BW P2-9); perm / swap: k / v = the reordered originals; D: q at d equal, the current at
d within 1e-5 relative, q at every position = the reordered q, the current at every position within 1e-5 (1 + max|Z|) of the reordered
one, S and B = the reordered ones, no prediction flip (Codex BW P2-10); model state (sha256 over name, dtype, shape, bytes of the
state_dict) unchanged by the evaluation (both hashes in the row).
Output: one compact JSON row per key, published without overwriting (an exclusive <row>.claim, a per-process temp file, os.link);
the row sha256 is printed.
usage (classification folder): python -I -B causal_diag_qa34.py --key mb:F:42 | --smoke | --list (registered runs: scripts/qa34_driver.sh)
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import causal_eval as CE  # noqa: E402  (sets the cuDNN policy: deterministic, no benchmark; CUBLAS_WORKSPACE_CONFIG)
import cvp_eval as C  # noqa: E402
import order_eval_rand as OR  # noqa: E402
from spikingjelly.clock_driven import functional  # noqa: E402

_spec = importlib.util.spec_from_file_location('summarize_qa16_ro', os.path.join(HERE, '..', 'forecasting', 'summarize_qa16.py'))
S16 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S16)          # stdlib only; read-only use of its strict RESULT parsing and registered stored-row hashes

DEV = 'cuda'
REG_TAG = 'exp/nsmt-flif-neo-20261224-qa34-prereg'
RES = os.path.join(HERE, 'results')
OUTD = os.path.join(RES, 'flif-v1-qa34', 'rows')
SMOKED = os.path.join(RES, 'scratch-qa34-smoke')
SEEDS = (42, 7, 2026, 123, 1024)
TASKS = ('mb', 'shd')
MODELS = ('F', 'D')
KEYS = [(t, m, s) for t in TASKS for m in MODELS for s in SEEDS]
NTOK = {'mb': 11, 'shd': 100}
NCLS = {'mb': 5, 'shd': 20}
NTEST = {'mb': 32833, 'shd': 2264}
BATCH = {'mb': 512, 'shd': 32}                       # = the stored evaluations (cvp / qint MIT-BIH 512; SHD eval_bs 32)
CUTS = {'mb': (3, 6, 9), 'shd': (25, 50, 75)}
POS = {'mb': (3, 6, 9, 10), 'shd': (25, 50, 75, 99)}
NRAND = 3
SEED_MASK, SEED_DONOR, SEED_PERM = 3400, 3499, 3500
TOL_F1 = 1e-6
TOL_PROB = 1e-6
TOL_PREFIX = 1e-5                                    # causal suffix: prefix attention current, max abs <= TOL (1 + max |Z|)
TOL_DINV = 1e-5                                      # D, perm: attention current at d, relative
EPS = 1e-12
SHD_RAW_SHA256 = '2da96542e1ea190d3c27f38b8656d64387b30fa74c56faaef4e6a4bc1f722cb2'
SHD_SHA = '72a795f44'
DATA_SHA256 = {'shd': '91b2b096f0da3a27f7c56a67e1603444bb1b2d4c3099599f2bfb7c81d909bfc9',     # dataset/shd/shd_bin10ms_1s.npz
               'mb': '39a4b250246133bf8d8c19d020912c52cb3daf44babbaed34dbd69c0654a81e2'}      # <root_path>/5class_mitbih_test_3_187.csv
MB_STORED = {'F': 'F0', 'D': 'D0'}
MB_COND = {'F': 'rd_pop_lif_memd', 'D': 'spkall_lif'}
PRECHECK = os.path.join(RES, 'flif-v1-qa34', 'ckpt_sha_precheck.json')   # sha256 of weights / config (/ SHD test_probs) per key,
PRECHECK_PIN = '1ac00513f61d22381907ad512ba6e755dfe9e2c02565f3684c0e58678af0dbd4'                                            # with the source of each value; pinned below


def stop(msg):
    raise RuntimeError(f'STOP (qa34): {msg}')


def file_sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load_expect():
    """the expected sha256 per key from the committed precheck file; its own sha256 must be PRECHECK_PIN."""
    if file_sha(PRECHECK) != PRECHECK_PIN:
        stop(f'{PRECHECK}: sha256 is not the registered one')
    d = json.load(open(PRECHECK))
    want = {f'{t}:{m}:{s}' for t, m, s in KEYS}
    if set(d) != want:
        stop(f'precheck keys {sorted(set(d) ^ want)}')
    return d


# ---------------------------------------------------------------------------------------------------------- provenance
def git(*args):
    r = subprocess.run(['git', '-C', HERE, *args], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def head_sha():
    return git('rev-parse', '--verify', 'HEAD')                     # full 40-hex SHA (Codex BW P2-15)


def require_registered():
    rs = git('rev-parse', '--verify', f'refs/tags/{REG_TAG}^{{commit}}')
    hs = head_sha()
    if rs is None or hs != rs:
        stop(f'evaluation commit {hs} is not the registration tag {REG_TAG} ({rs})')
    # the whole nsmt_flif_v1 tree (the read-only import of ../forecasting/summarize_qa16.py included) and NSMT/scripts
    out = git('status', '--porcelain', '--untracked-files=all', '--', '..', os.path.join('..', '..', 'scripts'))
    if out is None:
        stop('git status failed')
    bad = [ln for ln in out.splitlines() if ln.rstrip().endswith(('.py', '.sh'))]
    if bad:
        stop(f'uncommitted code: {bad[:5]}')
    return rs


def backend():
    return dict(CE.BACKEND, cudnn_now=bool(torch.backends.cudnn.deterministic), benchmark_now=bool(torch.backends.cudnn.benchmark),
                cublas=os.environ.get('CUBLAS_WORKSPACE_CONFIG'), torch=torch.__version__, gpu=torch.cuda.get_device_name(0))


# ---------------------------------------------------------------------------------------------------------- stored rows
_S16 = {}


def mb_row(mdl, seed):
    k = MB_STORED[mdl]
    if k not in _S16:
        _S16[k] = S16.load_stored(RES, k)
    d = _S16[k][str(seed)]
    want = dict(dataset='MITBIH', lr='0.01', val='0', epochs_run='30', wdx='1', cond=MB_COND[mdl], seed=str(seed), pe='0',
                n_test=str(NTEST['mb']))
    bad = {kk: d.get(kk) for kk, v in want.items() if d.get(kk) != v}
    if bad:
        stop(f'mb {mdl} {seed}: unexpected stored row {bad}')
    return d


def shd_row(mdl, seed):
    p = os.path.join(RES, 'flif-v1-shd-qa30', 'raw.txt')
    if file_sha(p) != SHD_RAW_SHA256:
        stop('flif-v1-shd-qa30/raw.txt differs from the pinned content')
    rows = []
    for ln in open(p):
        t = ln.split()
        if not t or t[0] != 'RESULT':
            continue
        r = dict(x.split('=', 1) for x in t[1:])
        if r.get('cond') == mdl and r.get('pe') == '0' and r.get('seed') == str(seed):
            rows.append(r)
    if len(rows) != 1:
        stop(f'shd {mdl} {seed}: {len(rows)} stored rows')
    r = rows[0]
    if r['sha'] != SHD_SHA or r['epochs'] != '50' or r['n'] != str(NTEST['shd']) or r['dataset'] != 'SHD':
        stop(f'shd {mdl} {seed}: unexpected stored row')
    return r


# ---------------------------------------------------------------------------------------------------------- build / data
def ssa_of(body):
    if len(body.data_block) != 1:
        stop(f'{len(body.data_block)} attention blocks')
    return body.data_block[0].ssa


def check_built(task, mdl, seed, m, body, a):
    s = ssa_of(body)
    if int(a.seed) != seed or int(a.ssa_pe) != 0 or bool(s.pe) or s.score != 'dot' or s.kv_cat or s.attn_bn is not None \
            or getattr(s, 'attn_window', 0) or int(body.num_patches) != NTOK[task] or int(body.T_h) != 4:
        stop(f'{task} {mdl} {seed}: seed / bias / score / kv_cat / attn_bn / window / tokens / T_h')
    if getattr(body.encoding, 'pos', None) is not None or bool(getattr(body, 'pos_emb', False)) or getattr(body, 'roll_mode', 'none') != 'none':
        stop(f'{task} {mdl} {seed}: hippocampus position embedding / roll')
    if getattr(body, 'token_shuffle', None) is not None or getattr(body, 'neo_shuffle', None) is not None or getattr(body, 'neo_band', 'none') != 'none':
        stop(f'{task} {mdl} {seed}: shuffle / band set')
    if mdl == 'F':
        if body.hippo_ssa or not body.hippo_xattn or body.hippo_xattn_mode != 'query' or body.neo_readout != 'memd' \
                or body.neo_memoryless or getattr(body, 'neo_late_fuse', False) or (getattr(body, 'neo_qform', 'none') or 'none') != 'none' \
                or (getattr(body, 'neo_key_mem', 'none') or 'none') != 'none' or not getattr(s, 'q_direct', False) \
                or getattr(s, 'q_per_step', False) or getattr(body, 'res_mode', 'iand') != 'iand':
            stop(f'{task} F {seed}: not the direct-query model')
    else:
        if not body.hippo_ssa or body.hippo_xattn or getattr(s, 'q_direct', False) or s.q_lif is None or getattr(body, 'res_mode', 'iand') != 'iand':
            stop(f'{task} D {seed}: not Spikformer(DE)')
    # Codex BW P2-5: the tokenization, head and the options that must be off, explicitly (SHD also through train_shd_qa30.check_model)
    tok = dict(mb=(32, 16, 'ReplicationPad1d((0, 16))', 32, 384), shd=(1, 1, 'Identity()', 700, 128))[task]
    if (int(body.patch_size), int(body.stride), repr(body.padding_patch_layer), int(body.tok_dim), int(s.q_bn.num_features)) != tok \
            or s.num_heads != 8 or body.head_pool != 'mean' or str(getattr(body, 'neuron_all', '')) != 'lif' \
            or float(getattr(body, 'attn_scale_mult', 1.0) or 1.0) != 1.0:
        stop(f'{task} {mdl} {seed}: patch / stride / padding / token width / embed / heads / head_pool / neuron_all / attn_scale_mult')
    off = dict(neo_query_u0=bool(getattr(body, 'neo_query_u0', False)), neo_trep=bool(getattr(body, 'neo_trep', 0)),
               neo_bidir=bool(getattr(body, 'neo_bidir', False)), neo_bidir_merge=(getattr(body, 'neo_bidir_merge', 'none') or 'none') != 'none',
               neo_mtq=(getattr(body, 'neo_mtq', 'none') or 'none') != 'none', neo_qpos=bool(getattr(body, 'neo_qpos', False)),
               k_from_kv=bool(getattr(s, 'k_from_kv', False)), q_form=(getattr(s, 'q_form', 'none') or 'none') != 'none',
               k_mem=(getattr(s, 'k_mem', 'none') or 'none') != 'none', late_fuse=bool(getattr(s, 'late_fuse', False)),
               q_once=bool(getattr(s, 'q_once', False)), q_from_kv=bool(s.q_from_kv) != (mdl == 'F'))
    if any(off.values()):
        stop(f'{task} {mdl} {seed}: options that must be off / set: {[k for k, v in off.items() if v]}')
    if task == 'shd':
        import train_shd_qa30 as TS
        TS.check_model(a, m, mdl, built=False)                          # the registered SHD condition (fail-closed)
    bns = [x for x in m.modules() if isinstance(x, torch.nn.modules.batchnorm._BatchNorm)]
    if not bns or any(x.training or x.running_mean is None or x.running_var is None for x in bns):
        stop(f'{task} {mdl} {seed}: a BatchNorm in training mode or without running statistics')
    if m.training or s.q_bn.training:
        stop('not in eval mode')
    return s


def build(task, mdl, seed, d, expect):
    ms = os.path.join(d['dir'], 'model_state')
    ck = os.path.join(ms, 'best+model.pt' if task == 'mb' else 'checkpoint.pth')
    cf = os.path.join(ms, 'config.pt')
    e = expect[f'{task}:{mdl}:{seed}']
    got = (file_sha(ck), file_sha(cf))
    if got != (e['ckpt'], e['config']):
        stop(f'{task} {mdl} {seed}: checkpoint / config sha256 differ from the registration')
    if task == 'mb':
        m, body, a = OR.build('mb', d['dir'])
    else:
        import train_shd_qa30 as TS
        m, a = TS.load_selected(d['dir'], device=DEV)
        body = m
        m.eval()
        m.train_mode = 'testing'
    return m, body, a, check_built(task, mdl, seed, m, body, a), got


def test_data(task, m, a):
    """X (CPU float32: MIT-BIH [n, 187] as the loader gives it; SHD [n, 700, 100]), Y (CPU long); the data file sha256 is pinned"""
    if task == 'mb':
        if file_sha(os.path.join(a.root_path, '5class_mitbih_test_3_187.csv')) != DATA_SHA256['mb']:
            stop('MIT-BIH test csv differs from the pinned file')
        X, Y = C.test_arrays('mb', m, a)
    else:
        import rhythm_data as rd
        if file_sha(rd.SHD_NPZ) != DATA_SHA256['shd']:
            stop('SHD npz differs from the pinned file')
        z = np.load(rd.SHD_NPZ)
        X = torch.from_numpy(np.ascontiguousarray(z['x_test'].astype(np.float32).transpose(0, 2, 1)))
        Y = torch.as_tensor(z['y_test'].astype(np.int64))
    if len(X) != NTEST[task] or len(Y) != NTEST[task]:
        stop(f'{task}: {len(X)} test samples')
    return X, Y


def state_hash(m):
    """sha256 over the sorted state_dict (name, dtype, shape, bytes): parameters and persistent buffers (Codex BW P3-17; plain Python
    attributes and non-persistent buffers are not covered)"""
    h = hashlib.sha256()
    for k, v in sorted(m.state_dict().items()):
        t = v.detach().cpu().contiguous()
        h.update(f'{k}|{t.dtype}|{tuple(t.shape)}|'.encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------------- masks / pairings
def tri_mask(N):
    return torch.tril(torch.ones(N, N))


def rand_mask(N, draw):
    g = np.random.default_rng(SEED_MASK + 1000 * draw + N)
    M = np.zeros((N, N))
    for i in range(N):
        M[i, i] = 1.
        others = [j for j in range(N) if j != i]
        if i:
            M[i, g.choice(others, size=i, replace=False)] = 1.
    M = torch.as_tensor(M, dtype=torch.float32)
    if not torch.equal(M.sum(1), tri_mask(N).sum(1)) or not bool((torch.diagonal(M) == 1).all()) or torch.equal(M, tri_mask(N)):
        stop(f'random mask {draw}: row counts / diagonal / equal to the causal mask')
    return M


def derangement(n, seed):
    g = np.random.default_rng(seed)
    for _ in range(1000):
        p = g.permutation(n)
        if not (p == np.arange(n)).any():
            return p
    stop(f'no derangement of {n} in 1000 draws')


def perm_index(N, d, kind='perm'):
    idx = np.arange(N)
    if kind == 'perm':
        idx[:d] = derangement(d, SEED_PERM + d)
    elif kind == 'swap':
        idx[d - 2], idx[d - 1] = d - 1, d - 2
    else:
        stop(f'perm kind {kind}')
    return torch.as_tensor(idx, dtype=torch.long)


# ---------------------------------------------------------------------------------------------------------- hooks
class Probe:
    """Captures q (F: q_bn output as [B, N, C]; D: q_lif spikes [T, B, N, C]), k / v spikes, the attention-LIF input Z and output S
    [T, B, N, C] and the block output; replaces _band (mask) and _tokens_mc (token interventions) on the instances. Counts the token
    builds (Codex BW P2-5: exactly one build of the input per forward, one more of the donor for suffix) and keeps the original /
    intervened Neocortex tokens of the last forward for the token-change counts (Codex BW P2-3)."""
    def __init__(self, mdl, body, ssa):
        self.mdl, self.body, self.ssa = mdl, body, ssa
        self.cap, self.mask, self.score = {}, None, None
        self.tok = None                                   # None | ('suffix', c, donor_x) | ('perm', idx)
        self.nq = self.nband = self.ntok = self.ndonor = 0
        self.tokinfo = None

    def __enter__(self):
        s, b = self.ssa, self.body
        self._aw = s.__dict__.get('attn_window', None) if 'attn_window' in s.__dict__ else 'absent'
        qmod = s.q_bn if self.mdl == 'F' else s.q_lif
        self.h = [qmod.register_forward_hook(self._q),
                  s.k_lif.register_forward_hook(lambda mod, i, o: self._put('k', o)),
                  s.v_lif.register_forward_hook(lambda mod, i, o: self._put('v', o)),
                  s.attn_lif.register_forward_pre_hook(lambda mod, i: self._put('Z', i[0])),
                  s.attn_lif.register_forward_hook(lambda mod, i, o: self._put('S', o)),
                  b.data_block[0].register_forward_hook(lambda mod, i, o: self._put('B', o[0] if isinstance(o, tuple) else o))]
        s._band = self._band
        orig = type(b)._tokens_mc.__get__(b)

        def tok(x):
            self.ntok += 1
            hip, neo = orig(x)
            self.tokinfo = None
            if self.tok is None:
                return hip, neo
            ox = getattr(b, 'org_x', None)
            if self.tok[0] == 'suffix':
                c, dx = self.tok[1], self.tok[2]
                self.ndonor += 1
                dh, dn = orig(dx if dx.dim() == 3 else dx.unsqueeze(1))   # model.forward unsqueezes [B, L] to [B, 1, L]
                b.org_x = ox                                               # the donor build overwrote it (unused in testing)
                h2, n2 = hip.clone(), neo.clone()
                h2[:, :, c:] = dh[:, :, c:]
                n2[c:] = dn[c:]
                if not (torch.equal(h2[:, :, :c], hip[:, :, :c]) and torch.equal(n2[:c], neo[:c]) and torch.equal(h2[:, :, c:], dh[:, :, c:])
                        and torch.equal(n2[c:], dn[c:])):
                    stop('suffix splice')
                self.tokinfo = dict(kind='suffix', c=c, neo=neo, new=n2, donor=dn)
                return h2.contiguous(), n2.contiguous()
            idx = self.tok[1].to(hip.device)
            h2, n2 = hip[:, :, idx].contiguous(), neo[idx].contiguous()
            self.tokinfo = dict(kind='perm', idx=idx, neo=neo, new=n2)
            return h2, n2
        b._tokens_mc = tok
        return self

    def _q(self, mod, inp, out):
        self.nq += 1
        self._put('q', out.transpose(-1, -2) if self.mdl == 'F' else out)

    def _put(self, n, t):
        if n in self.cap:
            stop(f'{n} captured twice in one forward')
        self.cap[n] = t.detach()

    def _band(self, N, ref):
        self.nband += 1
        if self.mask is None or tuple(self.mask.shape) != (N, N):
            stop('band called without a mask of the token count')
        if self.score is not None:                        # full only: future / diagonal score shares
            a = ref.detach().abs().double()
            fut = torch.triu(torch.ones(N, N, device=a.device, dtype=torch.bool), diagonal=1)
            dia = torch.eye(N, device=a.device, dtype=torch.bool)
            self.score[0] += float(a[..., fut].sum())
            self.score[1] += float(a.sum())
            self.score[2] += float(a[..., dia].sum())
        return self.mask.to(device=ref.device, dtype=ref.dtype)

    def __exit__(self, *exc):
        for h in self.h:
            h.remove()
        self.ssa.__dict__.pop('_band', None)
        self.body.__dict__.pop('_tokens_mc', None)
        self.ssa.__dict__.pop('attn_window', None)
        if self._aw != 'absent':                          # Codex BW P3-17: restore an attribute that existed before
            self.ssa.attn_window = self._aw
        return False


CAP_KEYS = {'q', 'k', 'v', 'Z', 'S', 'B'}


def binary(t):
    return bool(((t == 0) | (t == 1)).all())


@torch.no_grad()
def run(m, pr, xb, mask=None, tok=None, score=None):
    """one forward; mask None = plain (attn_window 0); returns logits (float32 on DEV) and the captures"""
    pr.cap, pr.tok, pr.score = {}, tok, score
    pr.ssa.attn_window = 0 if mask is None else -1
    pr.mask = mask
    q0, b0, t0, d0 = pr.nq, pr.nband, pr.ntok, pr.ndonor
    functional.reset_net(m)
    z = m(xb)
    functional.reset_net(m)
    z = z[0] if isinstance(z, tuple) else z
    want_d = 1 if (tok is not None and tok[0] == 'suffix') else 0
    if pr.nq - q0 != 1 or pr.nband - b0 != (0 if mask is None else 1) or pr.ntok - t0 != 1 or pr.ndonor - d0 != want_d:
        stop(f'{pr.nq - q0} query captures / {pr.nband - b0} band calls / {pr.ntok - t0} token builds / {pr.ndonor - d0} donor builds '
             'in one forward')
    cap = pr.cap
    if set(cap) != CAP_KEYS:                              # Codex BW P2-5: the capture set, shapes and spike tensors
        stop(f'captures {sorted(cap)}')
    T, Bn, N, C = cap['k'].shape
    if (T, Bn, N) != (pr.body.T_h, xb.shape[0], pr.body.num_patches) or C != pr.ssa.q_bn.num_features:
        stop(f'k shape {tuple(cap["k"].shape)}')
    if any(tuple(cap[n].shape) != (T, Bn, N, C) for n in ('v', 'Z', 'S', 'B')) \
            or tuple(cap['q'].shape) != ((Bn, N, C) if pr.mdl == 'F' else (T, Bn, N, C)) or tuple(z.shape) != (Bn, pr.ncls):
        stop('capture / logit shapes')
    if not all(binary(cap[n]) for n in ('k', 'v', 'S', 'B')) or (pr.mdl == 'D' and not binary(cap['q'])):
        stop('k / v / S / B (and D q) are not 0 / 1 spikes')
    for n, t in list(cap.items()) + [('logits', z)]:
        if not bool(torch.isfinite(t).all()):
            stop(f'non-finite {n}')
    pr.cap, pr.tok, pr.score = {}, None, None
    return z.detach(), cap


def flips(a, b):
    return int((a != b).sum())


def fro2(t):
    return float(t.double().pow(2).sum())


# ---------------------------------------------------------------------------------------------------------- one checkpoint
def pred_of(task, z):
    """Codex BW P2-6: the stored runs' prediction rule, used for every condition and every flip. MIT-BIH: utils.get_pred (top-1 of
    the GPU logits; cvp_eval / order_eval_rand). SHD: argmax of the float32 GPU softmax (rhythm_eval.predict). Returns the CPU
    prediction, the CPU float64 probabilities (SHD) and the count of samples where the rule differs from the logit argmax (report)."""
    if task == 'mb':
        from utils import get_pred
        p = get_pred(z).reshape(-1).long()
        return p.cpu(), None, int((p != z.argmax(1)).sum())
    P = torch.softmax(z.float(), dim=1).cpu().double()
    p = P.argmax(1).long()
    return p, P, int((p != z.argmax(1).cpu()).sum())


def metrics(task, preds, probs, Y):
    p = torch.cat(preds)
    n = int(len(Y))
    correct = int((p == Y).sum())
    if task == 'mb':
        from torcheval.metrics.functional import multiclass_f1_score
        return dict(f1=float(multiclass_f1_score(p, Y, num_classes=5, average='macro')), acc=correct / n, correct=correct, n=n), None
    import rhythm_eval as re_
    P = torch.cat(probs).numpy()
    mm, _ = re_.metrics(P, Y.numpy(), 'SHD')
    if abs(mm['acc'] - correct / n) > 1e-12 or not bool((torch.as_tensor(P.argmax(1)) == p).all()):
        stop('SHD accuracy / argmax differ between rhythm_eval.metrics and the prediction rule')
    return dict(acc=correct / n, macro_f1=float(mm['macro_f1']), correct=correct, n=n), P


def qstats(v):
    v = torch.cat(v).double().numpy()
    return dict(mean=float(v.mean()), median=float(np.median(v)), p10=float(np.quantile(v, .1)), p90=float(np.quantile(v, .9)),
                frac_ge_005=float((v >= 0.05).mean()), max=float(v.max()), min=float(v.min()), zero_count=int((v == 0).sum()), n=int(len(v)))


def nz_tokens(neo):
    """[N, B, 1, P] -> [N, B] bool: the token has a non-zero input value"""
    return (neo != 0).flatten(2).any(-1)


def one_key(task, mdl, seed, smoke=False, nbatch=None):
    t0 = time.time()
    expect = load_expect()
    d = mb_row(mdl, seed) if task == 'mb' else shd_row(mdl, seed)
    m, body, a, ssa, shas = build(task, mdl, seed, d, expect)
    h0 = state_hash(m)
    with Probe(mdl, body, ssa) as pr:
        pr.ncls = NCLS[task]
        row = _one_key(task, mdl, seed, smoke, nbatch, expect, d, m, body, a, ssa, shas, pr, t0)
    h1 = state_hash(m)
    if h1 != h0:
        stop(f'{task} {mdl} {seed}: model state changed by the evaluation')
    row['gates']['state_same'] = True
    row['state_sha256_before'], row['state_sha256_after'] = h0, h1
    return row


def _one_key(task, mdl, seed, smoke, nbatch, expect, d, m, body, a, ssa, shas, pr, t0):
    X, Y = test_data(task, m, a)
    N, bs = NTOK[task], BATCH[task]
    n_use = len(X) if nbatch is None else min(len(X), nbatch * bs)
    Xu, Yu = X[:n_use], Y[:n_use]
    donor = torch.as_tensor(derangement(len(X), SEED_DONOR), dtype=torch.long)
    MASK = {'full': torch.ones(N, N), 'causal': tri_mask(N)}
    for r in range(NRAND):
        MASK[f'rand{r}'] = rand_mask(N, r)
    PIDX = {(kd, dd): perm_index(N, dd, kd) for kd in ('perm', 'swap') for dd in POS[task]}
    conds = list(MASK)
    PR = {c: [] for c in ['plain'] + conds}                 # predictions (the stored rule)
    PB = {c: [] for c in ['plain'] + conds}                 # SHD probabilities
    MM = {c: 0 for c in ['plain'] + conds}                  # rule vs logit-argmax mismatches (report)
    sp = {c: dict(attn_spk=0, attn_n=0, blk_spk=0, blk_n=0, attn_flip=0, blk_flip=0) for c in conds}
    score = [0., 0., 0.]                                      # future |A|, all |A|, diagonal |A| (full)
    share = dict(ssf=0., ssc=0., row_sum=0., row_n=0, rows_total=0)
    suf = {(c, mo): dict(zd2=0., z2=0., sflip=0, sn=0, bflip=0, bn=0, pflip=0, zmaxabs=0., zmax=0., q_same=True, kv_same=True,
                         z_same=True, ch_samp=0, ch_tok=0, nz_orig=0, nz_donor=0, kv_ch_samp=0)
           for c in CUTS[task] for mo in ('full', 'causal')}
    per = {(kd, dd): dict(rq=[], rq_other=[], zrel=[], qn=[], dq=[], sflip=0, sn=0, bflip=0, bn=0, pflip=0, q_same=None, z_relmax=0.,
                          kv_ok=True, qall=None, zall_maxabs=0., zall_max=0., sb_same=None, ch_samp=0, ch_tok=0,
                          dist_before=0, dist_after=0, dist_n=0, same_pair=0)
           for kd in ('perm', 'swap') for dd in POS[task]}
    gate = dict(plain_eq_full=True, qkv_same_masks=True)
    for s in range(0, n_use, bs):
        xb = Xu[s:s + bs].to(DEV)
        Bn = xb.shape[0]
        zp, capp = run(m, pr, xb)
        p, P, mm = pred_of(task, zp)
        PR['plain'].append(p); PB['plain'].append(P); MM['plain'] += mm
        base = {}
        for c in conds:
            z, cap = run(m, pr, xb, mask=MASK[c], score=score if c == 'full' else None)
            p, P, mm = pred_of(task, z)
            PR[c].append(p); PB[c].append(P); MM[c] += mm
            if c in ('full', 'causal'):                                 # the random-mask captures are not kept
                base[c] = (z, cap, p)
            S, Bo = cap['S'], cap['B']
            sp[c]['attn_spk'] += float(S.double().sum()); sp[c]['attn_n'] += S.numel()
            sp[c]['blk_spk'] += float(Bo.double().sum()); sp[c]['blk_n'] += Bo.numel()
            if c == 'full':                                             # Codex BW P2-5: logits and every capture
                if not (torch.equal(z, zp) and all(torch.equal(cap[n], capp[n]) for n in CAP_KEYS)):
                    gate['plain_eq_full'] = False
            else:
                f = base['full'][1]
                if not all(torch.equal(cap[n], f[n]) for n in ('q', 'k', 'v')):
                    gate['qkv_same_masks'] = False
                sp[c]['attn_flip'] += flips(S, f['S']); sp[c]['blk_flip'] += flips(Bo, f['B'])
        del capp
        Zf, Zc = base['full'][1]['Z'].double(), base['causal'][1]['Z'].double()
        Fu = Zf - Zc
        share['ssf'] += float(Fu.pow(2).sum()); share['ssc'] += float(Zc.pow(2).sum())
        rf, rc = Fu.norm(dim=-1), Zc.norm(dim=-1)
        ok = (rf + rc) > 0
        share['row_sum'] += float((rf[ok] / (rf[ok] + rc[ok])).sum()); share['row_n'] += int(ok.sum()); share['rows_total'] += ok.numel()
        del Zf, Zc, Fu
        dx = X[donor[s:s + bs]].to(DEV)
        for c in CUTS[task]:
            for mo in ('full', 'causal'):
                z0, c0, p0 = base[mo]
                z, cap = run(m, pr, xb, mask=MASK[mo], tok=('suffix', c, dx))
                ti = pr.tokinfo
                if ti is None or ti['kind'] != 'suffix' or ti['c'] != c:
                    stop('suffix token record')
                p, _, _ = pred_of(task, z)
                u = suf[(c, mo)]
                qa, qb = (cap['q'][:, :c], c0['q'][:, :c]) if mdl == 'F' else (cap['q'][:, :, :c], c0['q'][:, :, :c])
                if not torch.equal(qa, qb):
                    u['q_same'] = False
                if not (torch.equal(cap['k'][:, :, :c], c0['k'][:, :, :c]) and torch.equal(cap['v'][:, :, :c], c0['v'][:, :, :c])):
                    u['kv_same'] = False
                if not torch.equal(cap['Z'][:, :, :c], c0['Z'][:, :, :c]):
                    u['z_same'] = False
                dz = (cap['Z'][:, :, :c] - c0['Z'][:, :, :c]).double()
                u['zd2'] += fro2(dz); u['z2'] += fro2(c0['Z'][:, :, :c])
                u['zmaxabs'] = max(u['zmaxabs'], float(dz.abs().max())); u['zmax'] = max(u['zmax'], float(c0['Z'][:, :, :c].abs().max()))
                u['sflip'] += flips(cap['S'][:, :, :c], c0['S'][:, :, :c]); u['sn'] += c0['S'][:, :, :c].numel()
                u['bflip'] += flips(cap['B'][:, :, :c], c0['B'][:, :, :c]); u['bn'] += c0['B'][:, :, :c].numel()
                u['pflip'] += flips(p, p0)
                ch = (ti['new'] != ti['neo']).flatten(2).any(-1)                       # [N, B] changed tokens (Codex BW P2-3)
                u['ch_samp'] += int(ch.any(0).sum()); u['ch_tok'] += int(ch.sum())
                u['nz_orig'] += int(nz_tokens(ti['neo'])[c:].sum()); u['nz_donor'] += int(nz_tokens(ti['donor'])[c:].sum())
                kch = (cap['k'][:, :, c:] != c0['k'][:, :, c:]).any(-1).any(-1).any(0) | (cap['v'][:, :, c:] != c0['v'][:, :, c:]).any(-1).any(-1).any(0)
                u['kv_ch_samp'] += int(kch.sum())
        z0, c0, p0 = base['full']
        for kd, dd in PIDX:
            idx = PIDX[(kd, dd)]
            idd = idx.to(DEV)
            z, cap = run(m, pr, xb, mask=MASK['full'], tok=('perm', idx))
            ti = pr.tokinfo
            if ti is None or ti['kind'] != 'perm' or not torch.equal(ti['idx'].cpu(), idx):
                stop('perm token record')
            p, _, _ = pred_of(task, z)
            u = per[(kd, dd)]
            if not (torch.equal(cap['k'], c0['k'][:, :, idd]) and torch.equal(cap['v'], c0['v'][:, :, idd])):
                u['kv_ok'] = False
            if mdl == 'F':
                qa, qb = cap['q'][:, dd].double(), c0['q'][:, dd].double()
            else:
                qa = cap['q'][:, :, dd].double().permute(1, 0, 2).reshape(Bn, -1)
                qb = c0['q'][:, :, dd].double().permute(1, 0, 2).reshape(Bn, -1)
                same = torch.equal(qa, qb)
                u['q_same'] = same if u['q_same'] is None else (u['q_same'] and same)
                # Codex BW P2-10: D is token-permutation equivariant at every position (q, Z, S, B) and its prediction is invariant
                qall = torch.equal(cap['q'], c0['q'][:, :, idd])
                u['qall'] = qall if u['qall'] is None else (u['qall'] and qall)
                zr = c0['Z'][:, :, idd]
                u['zall_maxabs'] = max(u['zall_maxabs'], float((cap['Z'] - zr).abs().max())); u['zall_max'] = max(u['zall_max'], float(zr.abs().max()))
                sb = torch.equal(cap['S'], c0['S'][:, :, idd]) and torch.equal(cap['B'], c0['B'][:, :, idd])
                u['sb_same'] = sb if u['sb_same'] is None else (u['sb_same'] and sb)
            qo = torch.roll(qb, 1, 0)
            nb = qb.norm(dim=-1)
            dq = (qa - qb).norm(dim=-1)
            u['rq'].append((dq / (nb + EPS)).cpu()); u['rq_other'].append(((qo - qb).norm(dim=-1) / (nb + EPS)).cpu())
            u['qn'].append(nb.cpu()); u['dq'].append(dq.cpu())
            za = cap['Z'][:, :, dd].double().permute(1, 0, 2).reshape(Bn, -1)
            zb = c0['Z'][:, :, dd].double().permute(1, 0, 2).reshape(Bn, -1)
            zr_ = (za - zb).norm(dim=-1) / (zb.norm(dim=-1) + EPS)
            u['zrel'].append(zr_.cpu()); u['z_relmax'] = max(u['z_relmax'], float(zr_.max()))
            u['sflip'] += flips(cap['S'][:, :, dd], c0['S'][:, :, dd]); u['sn'] += c0['S'][:, :, dd].numel()
            u['bflip'] += flips(cap['B'][:, :, dd], c0['B'][:, :, dd]); u['bn'] += c0['B'][:, :, dd].numel()
            u['pflip'] += flips(p, p0)
            ch = (ti['new'] != ti['neo']).flatten(2).any(-1)                           # [N, B] (Codex BW P2-3)
            u['ch_samp'] += int(ch.any(0).sum()); u['ch_tok'] += int(ch.sum())
            nzo = nz_tokens(ti['neo'])
            for nz, key in ((nzo[:dd], 'dist_before'), (nzo[idd][:dd], 'dist_after')):  # distance from d to the last non-zero predecessor
                pos = torch.arange(dd, device=nz.device)[:, None].expand(dd, Bn)
                last = torch.where(nz, pos, torch.full_like(pos, -1)).max(0).values
                if key == 'dist_before':
                    has = last >= 0
                    u['dist_n'] += int(has.sum())
                u[key] += int((dd - last)[has].sum())
            if kd == 'swap':
                u['same_pair'] += int((ti['neo'][dd - 2] == ti['neo'][dd - 1]).flatten(1).all(-1).sum())
        del base, c0, cap
    # ---- metrics
    met, pred, P_full = {}, {}, None
    for c in ['plain'] + conds:
        met[c], P = metrics(task, PR[c], PB[c], Yu)
        pred[c] = torch.cat(PR[c])
        if c == 'full':
            P_full = P
    gate['rows_full'] = met['full']['n'] == n_use
    repro = {}
    if task == 'shd':
        import train_shd_qa30 as TS
        TS.check_probs(P_full, Yu.numpy(), np.arange(n_use), np.arange(n_use), Y.numpy(), 'qa34 full')
        z = np.load(os.path.join(d['dir'], 'log', 'test_probs.npz'))
        TS.check_probs(z['P'], z['Y'], z['units'], np.arange(NTEST['shd']), Y.numpy(), 'stored test_probs.npz')
        Pz = z['P'][:n_use]
        repro = dict(P_max_abs=float(np.abs(Pz - P_full).max()), argmax_mismatch=int((Pz.argmax(1) != P_full.argmax(1)).sum()),
                     test_probs_sha256=file_sha(os.path.join(d['dir'], 'log', 'test_probs.npz')),
                     macro_f1_absdiff=abs(met['full']['macro_f1'] - float(d['macro_f1'])))
    if not smoke:
        if task == 'mb':
            gate['metric_repro'] = abs(met['full']['f1'] - float(d['f1'])) <= TOL_F1 and abs(met['full']['acc'] - float(d['overall_acc'])) <= TOL_F1
        else:
            gate['metric_repro'] = (met['full']['correct'] == round(float(d['acc']) * NTEST['shd']) and repro['P_max_abs'] <= TOL_PROB
                                    and repro['argmax_mismatch'] == 0)
            gate['test_probs_sha256'] = repro['test_probs_sha256'] == expect[f'shd:{mdl}:{seed}']['test_probs']
            gate['shd_macro_f1'] = repro['macro_f1_absdiff'] <= 5e-7 + 1e-12          # the stored value has 6 decimals
    elif task == 'shd':
        gate['metric_repro_subset'] = repro['P_max_abs'] <= TOL_PROB and repro['argmax_mismatch'] == 0
    for c in CUTS[task]:
        u = suf[(c, 'causal')]
        # Codex BW P2-9: under the causal mask the prefix current, attention spikes and block output are exactly unchanged
        gate[f'suffix{c}_causal_prefix_Z'] = u['z_same']
        gate[f'suffix{c}_causal_prefix_S'] = u['sflip'] == 0
        gate[f'suffix{c}_causal_prefix_B'] = u['bflip'] == 0
        gate[f'suffix{c}_prefix_q'] = suf[(c, 'full')]['q_same'] and u['q_same']
        gate[f'suffix{c}_prefix_kv'] = suf[(c, 'full')]['kv_same'] and u['kv_same']
    for kd, dd in PIDX:
        u = per[(kd, dd)]
        gate[f'{kd}{dd}_kv'] = u['kv_ok']
        if mdl == 'D':
            gate[f'{kd}{dd}_D_q'] = bool(u['q_same'])
            gate[f'{kd}{dd}_D_Z'] = u['z_relmax'] <= TOL_DINV
            gate[f'{kd}{dd}_D_qall'] = bool(u['qall'])
            gate[f'{kd}{dd}_D_Zall'] = u['zall_maxabs'] <= TOL_DINV * (1. + u['zall_max'])
            gate[f'{kd}{dd}_D_SB'] = bool(u['sb_same'])
            gate[f'{kd}{dd}_D_pred'] = u['pflip'] == 0
    bad = [k for k, v in gate.items() if v is not True]
    if bad:
        stop(f'{task} {mdl} {seed}: gates failed {bad}')
    # ---- row
    ns = n_use
    row = dict(key=f'{task}:{mdl}:{seed}', task=task, model=mdl, seed=seed, cond=MB_COND[mdl] if task == 'mb' else f'{mdl}_pe0',
               stored_dir=d['dir'], stored_sha=d['sha'], ckpt_sha256=shas[0], config_sha256=shas[1], eval_sha=head_sha(), backend=backend(),
               smoke=bool(smoke), n=n_use, N=N,
               stored_metric=dict(f1=float(d['f1']), acc=float(d['overall_acc'])) if task == 'mb' else dict(acc=float(d['acc']), macro_f1=float(d['macro_f1'])),
               metrics=met, repro=repro or None,
               pred_flip={c: flips(pred[c], pred['full']) for c in conds},
               pred_rule_vs_argmax={c: MM[c] for c in ['plain'] + conds},
               firing={c: dict(attn=sp[c]['attn_spk'] / sp[c]['attn_n'], block=sp[c]['blk_spk'] / sp[c]['blk_n'],
                               attn_flip=sp[c]['attn_flip'] / sp[c]['attn_n'], block_flip=sp[c]['blk_flip'] / sp[c]['blk_n']) for c in conds},
               future_score_share=score[0] / score[1] if score[1] > 0 else None,
               diag_score_share=score[2] / score[1] if score[1] > 0 else None,
               future_offdiag_score_share=score[0] / (score[1] - score[2]) if score[1] - score[2] > 0 else None,
               future_pair_fraction=(N - 1) / (2 * N),                          # the uniform-pair reference (Codex BW P2-11)
               future_current_share=dict(pooled=(math.sqrt(share['ssf']) / (math.sqrt(share['ssc']) + math.sqrt(share['ssf']))
                                                 if share['ssc'] + share['ssf'] > 0 else None),
                                         nonzero_row_mean=share['row_sum'] / share['row_n'] if share['row_n'] else None,
                                         rows_total=share['rows_total'], rows_used=share['row_n'],
                                         zero_row_fraction=1. - share['row_n'] / share['rows_total']),
               suffix={f'{c}_{mo}': dict(z_rel=math.sqrt(u['zd2'] / u['z2']) if u['z2'] > 0 else None, z_maxabs=u['zmaxabs'], z_max=u['zmax'],
                                          attn_flip=u['sflip'] / u['sn'], block_flip=u['bflip'] / u['bn'], pred_flip=u['pflip'] / ns,
                                          changed_sample_frac=u['ch_samp'] / ns, changed_token_frac=u['ch_tok'] / (ns * N),
                                          orig_nonzero_suffix_mean=u['nz_orig'] / ns, donor_nonzero_suffix_mean=u['nz_donor'] / ns,
                                          kv_changed_sample_frac=u['kv_ch_samp'] / ns)
                       for (c, mo), u in suf.items()},
               perm={f'{kd}{dd}': dict(rq=qstats(u['rq']), rq_other=qstats(u['rq_other']), z_rel=qstats(u['zrel']), q_norm=qstats(u['qn']),
                                       dq_abs=qstats(u['dq']), attn_flip=u['sflip'] / u['sn'], block_flip=u['bflip'] / u['bn'],
                                       pred_flip=u['pflip'] / ns, changed_sample_frac=u['ch_samp'] / ns, changed_token_frac=u['ch_tok'] / (ns * N),
                                       last_nonzero_pred_dist=dict(before_mean=u['dist_before'] / u['dist_n'] if u['dist_n'] else None,
                                                                   after_mean=u['dist_after'] / u['dist_n'] if u['dist_n'] else None,
                                                                   n_defined=u['dist_n']),
                                       swap_identical_frac=u['same_pair'] / ns if kd == 'swap' else None,
                                       D_z_all_maxabs=u['zall_maxabs'] if mdl == 'D' else None)
                     for (kd, dd), u in per.items()},
               masks={c: MASK[c].int().tolist() for c in conds if c.startswith('rand')},
               perm_index={f'{kd}{dd}': v.tolist() for (kd, dd), v in PIDX.items()},
               donor_sha256=hashlib.sha256(donor.numpy().astype(np.int64).tobytes()).hexdigest(),
               gates=gate, time_s=round(time.time() - t0, 1))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--key', default=None, help='task:model:seed, e.g. mb:F:42')
    ap.add_argument('--smoke', action='store_true', help='2 batches of 4 keys into results/scratch-qa34-smoke (not registered)')
    ap.add_argument('--list', action='store_true')
    a = ap.parse_args()
    if a.list:
        print('\n'.join(f'{t}:{m}:{s}' for t, m, s in KEYS))
        return
    if a.smoke:
        keys, outd, nb = [('mb', 'F', 42), ('mb', 'D', 42), ('shd', 'F', 42), ('shd', 'D', 42)], SMOKED, 2
    else:
        require_registered()
        if a.key is None:
            stop('--key task:model:seed')
        t, mm, s = a.key.split(':')
        keys, outd, nb = [(t, mm, int(s))], OUTD, None
        if keys[0] not in KEYS:
            stop(f'unknown key {a.key}')
    os.makedirs(outd, exist_ok=True)
    for t, mm, s in keys:
        p = os.path.join(outd, f'{t}_{mm}_seed{s}.json')
        claim = None
        if not a.smoke:                       # Codex BW P2-16a: an exclusive per-key claim; the row is published without overwriting
            if os.path.exists(p):
                stop(f'{p} exists')
            try:
                claim = os.open(p + '.claim', os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                stop(f'{p}.claim exists (another evaluation of this key)')
            os.write(claim, f'{os.getpid()} {time.time()}\n'.encode())
            os.close(claim)
        torch.cuda.reset_peak_memory_stats()
        row = one_key(t, mm, s, smoke=a.smoke, nbatch=nb)
        row['peak_mem_GiB'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)
        tmp = f'{p}.{os.getpid()}.tmp'
        with open(tmp, 'w') as f:
            json.dump(row, f, sort_keys=True, separators=(',', ':'))     # compact: SHD rows carry 3 masks of 100 x 100
            f.flush()
            os.fsync(f.fileno())
        if a.smoke:
            os.replace(tmp, p)
        else:
            os.link(tmp, p)                   # fails if the row exists (never overwrites)
            os.unlink(tmp)
            os.unlink(p + '.claim')
        print(f'{t}:{mm}:{s} done {row["time_s"]} s, peak {row["peak_mem_GiB"]} GiB, row sha256 {file_sha(p)}', flush=True)
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
