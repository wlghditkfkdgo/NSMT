"""MODI 2026-12-17 (user request 12-17 item 2, "checkpoint 20개 query 개입 진단부터 진행"; design = Codex AA section 3 'gap 1' and AE P1-4;
revised after the Codex plan audit AF; pre-registered in docs/MODI_PROJECT_LOG.md, qa19). No training.

Question. In the stored MIT-BIH models (11 tokens), when one past raw segment changes, do the queries of the LATER patches change the
relative attention scores across hippocampus keys -- score differences between keys, the order of key pairs, the top key -- even when
every query keeps its original per-head size, with the keys / values, the relative position bias, the BatchNorm statistics and the
current patches fixed? Does that norm-controlled query change reach the prediction, and in which direction for the correct class?

Model facts used (code: layers.SSA_rel_scl, q_direct path; model.forward testing mode): one hippocampus attention block; q = q_bn(memd)
[B, N, C], real-valued, the same at each of the T_h = 4 hippocampus steps; k, v = binary spikes [T_h, B, N, C] computed from the
hippocampus pathway only; per head h (8 heads, d_h = 48) score_tij = gamma q_i . k_tj + B_h(j - i) (B = 0 without the bias; gamma =
384^-0.5), Z_ti = sum_j score_tij v_tj (no softmax), then the attention LIF. The Neocortex output reaches the prediction only through q.

Checkpoints (20): F = rd_pop_lif_memd, M = rd_pop_lif_memd_nml (memoryless: every token alone from a zero state), relative position bias off
(ssa_pe 0) / on (1), seeds 42 / 7 / 2026 / 123 / 1024 -- the stored rows that qa16 used, read through summarize_qa16.load_stored (strict
RESULT parsing, the content hashes fixed at the qa16 registration). The whole-test macro-F1 of each loaded checkpoint must reproduce its
RESULT row.

Intervention (as causal_eval, Neocortex input only; the hippocampus input is the beat's own): raw segment k = samples [16k, 16k + 16),
k = 1..7, changes tokens S = {k-1, k} (the [token, beat] change mask equals the expected mask on every beat), r = k; family bump
A x sigma x sign_i x sin^2 window (sigma = std of 8192 fit beats; primary A = 0.3, report A = 1.0). Only the LATER queries (positions
t = r+1 .. 10, lag t - r = 1..9) are changed; the source queries and every earlier query keep their original values.

Query conditions at the later positions (per beat, position, head). Every condition query is first rounded to float32 -- the value the
model receives -- and that same value (upcast) is used for the score metrics (Codex AF P1-6):
  raw        q'                                 (the intervened query)
  nc         q' ||q|| / ||q'||                  (norm-controlled: the original per-head size; the PRIMARY condition)
  nc_content nc with the bias removed from both score rows (content score gamma q . k only; = nc without the bias; report)
  rand0..2   ||q|| (cos th q^ + sin th u^)      (u^ a random unit vector orthogonal to q^, th = angle(q, q'); 3 fixed draws; matched-angle reference)
  other      ||q|| d^                           (d = another beat's original query at the same position and head; between-beat reference, report)
Score-level sums (per source and later position; rows = steps x beats x heads): centred-score relative change ||c' - c|| / ||c|| (c = score
- mean over the 11 keys; rows with ||c|| <= 1e-9 excluded and counted); angle between the centred rows (scale-free); pairwise ranking
reversals among the key pairs not tied in the original (tie: |s_j - s_j'| <= 1e-9 (1 + max|s|)); reversals with both gaps above
1e-5 (1 + max|s|) ('robust'); new ties (not reversals); top-1 change (rows with a unique original maximum: the original top key is no longer
the unique maximum); attention-output Z (before the attention LIF) angle and relative change. Query-level sums per condition: angle and
relative size change against the original query. Angles: 2 atan2(|a^ - b^|, |a^ + b^|), exactly 0 for elementwise-equal rows (AF P1-1).
Prediction (the given queries replace q_bn's output; K / V from the unchanged hippocampus input): raw / nc / rand0..2 later-only, through
the attention LIF and the rest of the model: logit change relative to the logit spread, prediction flips (also flips without an exact top
logit tie), true-class margin change (mean, SE), cross-entropy and macro-F1 change on the subset (causal_eval.pred_metrics).
Decomposition at the attention-LIF input (AF P1-2): with the nc query, s' - s = (c' - c) + (mean' - mean) 1, so Z' - Z = (c' - c) V +
(mean' - mean) sum_j v_j. nc_rel feeds Z0 + (c' - c) V and nc_com feeds Z0 + (mean' - mean) sum_j v_j (later positions; Z0 = the captured
original attention-LIF input) to the rest of the model; the LIF is nonlinear, the two effects are not assumed to add up.
Paired margin (AF P2-3): per beat and source, margin change(nc) - mean over the 3 draws of margin change(rand).
Gates (every checkpoint, smoke included): whole-test macro-F1 = RESULT (<= 1e-6); own-query forward = plain forward, bitwise; zero-change
token path (D = 0 through the patched Neocortex input) = plain forward (logits, q, k, v bitwise); own-Z forward = plain forward, bitwise;
Z reconstructed from the captured (q, k, v) and the bias = the attention-LIF input (max abs error <= 1e-4 (1 + max|Z|)); captured Z0 + the
two parts = the attention-LIF input of the nc forward (same tolerance); K / V and every query before min(S) unchanged bitwise under each
intervention, K / V unchanged in the nc forward; one q_bn call per forward; nc / rand size relative error <= 1e-5 and rand angle error
<= 1e-4 degrees after the float32 rounding; model state (parameters and BatchNorm buffers) unchanged by the evaluation; M: every later
query unchanged bitwise, so all its later query / score / prediction changes are exactly 0 (except 'other').
usage (classification folder): python -I -B qint_eval.py --shard i --nshard n | --summarize | --smoke | --preflight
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
import causal_eval as CE  # noqa: E402  (sets the cuDNN policy: deterministic, no benchmark)
import cvp_eval as C  # noqa: E402
import order_eval_rand as OR  # noqa: E402
from spikingjelly.clock_driven import functional  # noqa: E402

_spec = importlib.util.spec_from_file_location('summarize_qa16_ro', os.path.join(HERE, '..', 'forecasting', 'summarize_qa16.py'))
S16 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S16)          # stdlib only; used read-only for its strict RESULT parsing and the registered stored-row hashes

DEV = C.DEV
OUTD = os.path.join(C.RES, 'flif-v1-mitbih-qint')
REG_TAG = 'exp/nsmt-flif-neo-20261217-qa19-prereg'    # the evaluation code must be the commit of this tag (snapshot tag of the pre-registration)
SEEDS = (42, 7, 2026, 123, 1024)
COND = {'F': 'rd_pop_lif_memd', 'M': 'rd_pop_lif_memd_nml'}
PARTS = {  # (model, pe, seeds 42/7/2026 = 'a' | 123/1024 = 'b') -> (suite, training sha); = summarize_qa16.STORED (checked)
    ('F', 0, 'a'): ('flif-v1-mitbih-rd', 'ebcf18399'), ('F', 0, 'b'): ('flif-v1-mitbih-qa15t', '6de61f99b'),
    ('M', 0, 'a'): ('flif-v1-mitbih-ctl', 'c75bce3a9'), ('M', 0, 'b'): ('flif-v1-mitbih-qa15t', '6de61f99b'),
    ('F', 1, 'a'): ('flif-v1-mitbih-pe1', '6ea4f79c1'), ('F', 1, 'b'): ('flif-v1-mitbih-qa15tb', '6de61f99b'),
    ('M', 1, 'a'): ('flif-v1-mitbih-pe1', '6ea4f79c1'), ('M', 1, 'b'): ('flif-v1-mitbih-qa15tb', '6de61f99b')}
KEYS = [(mdl, pe, sd) for mdl in ('F', 'M') for pe in (0, 1) for sd in SEEDS]
SRC = (1, 2, 3, 4, 5, 6, 7)
SEG = 16
NTOK = 11
HEADS = 8
DH = 48
TH = 4
NTEST_ALL = 32833
FAM = (('bump', 0.3), ('bump', 1.0))
PRIMARY = 'bump0.3'
NRAND = 3
RANDS = tuple(f'rand{i}' for i in range(NRAND))
QCOND = ('raw', 'nc', 'nc_content') + RANDS + ('other',)        # score / query level
PCOND = ('raw', 'nc') + RANDS + ('nc_rel', 'nc_com')             # prediction level
TOL = 1e-9
TOL_ROBUST = 1e-5
TOL_NORM, TOL_ANG = 1e-5, 1e-4
SKEYS = {'rows', 'cen_sum', 'cen_n', 'cang_sum', 'cang_n', 'pairs', 'rev', 'rev_robust', 'newtie', 'top1_n', 'top1_ch', 'zang_sum', 'zang_n',
         'zrel_sum', 'zrel_n'}
QKEYS = {'n', 'ang_sum', 'ang_n', 'nrel_sum', 'nrel_max', 'zero'}
PKEYS = {'dz', 'dz_rel', 'flip', 'n_flip', 'n_flip_notie', 'n', 'dmargin', 'dmargin_se', 'dce', 'df1'}
GKEYS = {'base_metric_dev', 'given', 'sham_tok', 'sham_z', 'z_recon_maxabs', 'z_max', 'decomp_maxabs', 'nc_norm_relerr_max',
         'rand_norm_relerr_max', 'rand_ang_err_max_deg', 'state_same', 'n_test_all', 'n_fit'}
ROWKEYS = {'key', 'suite', 'cond', 'ckpt_sha', 'result_sha256', 'model_sha256', 'config_sha256', 'eval_sha', 'backend', 'n', 'sigma', 'gates',
           'base', 'fam', 'pair', 'time_s'}
BACKEND = CE.BACKEND


def stop(msg):
    raise RuntimeError(f'STOP: {msg}')


def fk_of(fam, amp):
    return f'{fam}{amp:g}'


def part_of(seed):
    return 'a' if seed in (42, 7, 2026) else 'b'


# ---------------------------------------------------------------------------------------------------------- provenance
def git(*args):
    r = subprocess.run(['git', '-C', HERE, *args], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def reg_sha():
    """short (9) commit of the registration tag, or None"""
    return git('rev-parse', '--short=9', f'{REG_TAG}^{{commit}}')


def dirty_code():
    """uncommitted / untracked .py / .sh files below the classification folder"""
    out = git('status', '--porcelain', '--untracked-files=all', '--', '.')
    if out is None:
        stop('git status failed')
    return [ln for ln in out.splitlines() if ln.rstrip().endswith(('.py', '.sh'))]


def require_registered():
    rs = reg_sha()
    if rs is None or C.EVAL_SHA != rs:
        stop(f'evaluation commit {C.EVAL_SHA} is not the registration tag {REG_TAG} ({rs})')
    bad = dirty_code()
    if bad:
        stop(f'uncommitted code: {bad[:5]}')
    return rs


_STORED = {}


def result_row(mdl, pe, seed):
    """the stored RESULT row of a key: summarize_qa16.load_stored (strict parsing, registered content hash), the same suite / sha as
    PARTS, exactly one matching raw line, fixed values; returns (suite, raw line, row dict)."""
    suite, sha = PARTS[(mdl, pe, part_of(seed))]
    st = S16.STORED[f'{mdl}{pe}'][0 if part_of(seed) == 'a' else 1]
    if st[0] != suite or st[2] != sha or str(seed) not in st[3]:
        stop(f'{(mdl, pe, seed)}: PARTS differ from summarize_qa16.STORED {st[:3]}')
    if f'{mdl}{pe}' not in _STORED:
        _STORED[f'{mdl}{pe}'] = S16.load_stored(C.RES, f'{mdl}{pe}')
    d = _STORED[f'{mdl}{pe}'][str(seed)]
    lines = [ln.rstrip('\n') for ln in open(os.path.join(C.RES, suite, 'raw.txt'))
             if ln.split() and ln.split()[0] == 'RESULT' and dict(t.split('=', 1) for t in ln.split()[1:]) == d]
    if len(lines) != 1:
        stop(f'{(mdl, pe, seed)}: {len(lines)} raw lines equal the stored row')
    want = dict(exp='nsmt_flif_v1_cls', dataset='MITBIH', lr='0.01', val='0', epochs_run='30', wdx='1', alpha='0.5', aux='0', sha=sha,
                cond=COND[mdl], seed=str(seed), pe=str(pe), n_test=str(NTEST_ALL))
    bad = {k: d.get(k) for k, v in want.items() if d.get(k) != v}
    if bad or any(k in d for k in ('patch', 'stride', 'hwd', 'hdrop', 'taulr', 'bs', 'wu', 'pt', 'kdw')):
        stop(f'{(mdl, pe, seed)}: unexpected stored row {bad}')
    return suite, lines[0], d


def file_sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def ckpt_files(d):
    ms = os.path.join(d['dir'], 'model_state')
    ck, cf = os.path.join(ms, 'best+model.pt'), os.path.join(ms, 'config.pt')
    if not (os.path.isfile(ck) and os.path.isfile(cf)):
        stop(f'{d["dir"]}: missing best+model.pt / config.pt')
    return ck, cf


def build(mdl, pe, seed, d):
    m, body, a = OR.build('mb', d['dir'])
    want = dict(neo_neuron='pop_lif', neo_readout='memd', neo_res='ms')
    for k, v in want.items():
        if getattr(a, k, None) != v:
            stop(f'{d["dir"]}: {k} = {getattr(a, k, None)}')
    if int(a.seed) != seed or int(a.ssa_pe) != pe or bool(a.neo_memoryless) != (mdl == 'M') or bool(body.neo_memoryless) != (mdl == 'M'):
        stop(f'{(mdl, pe, seed)}: config seed / ssa_pe / neo_memoryless {a.seed} {a.ssa_pe} {a.neo_memoryless}')
    for k in ('neo_late_fuse', 'neo_qpos', 'neo_from_hippo', 'neo_current', 'no_neo', 'hippo_only', 'hippo_ssa'):
        if getattr(body, k, False):
            stop(f'{(mdl, pe, seed)}: body.{k} set')
    if getattr(body, 'neo_shuffle', None) is not None or getattr(body, 'res_mode', None) != 'iand' or body.neo_res != 'ms' or len(body.data_block) != 1:
        stop(f'{(mdl, pe, seed)}: shuffle / res_mode / {len(body.data_block)} blocks')
    s = body.data_block[0].ssa
    if not (getattr(s, 'q_direct', False) and not getattr(s, 'q_per_step', False) and not getattr(s, 'late_fuse', False)
            and s.score == 'dot' and not s.kv_cat and s.attn_bn is None and not getattr(s, 'attn_window', 0) and s.q_from_kv
            and bool(s.pe) == bool(pe) and s.num_heads == HEADS and abs(s.scale - 384 ** -0.5) < 1e-12):
        stop(f'{(mdl, pe, seed)}: attention block is not the direct-query form assumed here')
    if s.q_bn.training or m.training:
        stop('not in eval mode')
    return m, body, a, s


def state_hash(m):
    h = hashlib.sha256()
    for k, v in sorted(m.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


# --------------------------------------------------------------------------------------------------------------- hooks
class Hooks:
    """capture q (q_bn output as [B, N, C]), k / v (spikes [T, B, N, C]) and the attention-LIF input Z [T, B, N, C]; 'give' replaces
    q_bn's output by the given queries of the current batch; givez (independent) replaces the attention-LIF input."""
    def __init__(self, ssa):
        self.ssa, self.mode, self.want, self.cap, self.give_batch, self.givez_batch, self.nq = ssa, 'cap', set(), {}, None, None, 0

    def __enter__(self):
        s = self.ssa
        self.h = [s.q_bn.register_forward_hook(self._q),
                  s.k_lif.register_forward_hook(lambda mod, i, o: self._put('k', o)),
                  s.v_lif.register_forward_hook(lambda mod, i, o: self._put('v', o)),
                  s.attn_lif.register_forward_pre_hook(self._z)]
        return self

    def _put(self, n, t):
        if n in self.want:
            self.cap.setdefault(n, []).append(t.detach().clone())

    def _q(self, mod, inp, out):
        self.nq += 1
        if self.mode == 'give':
            g = self.give_batch
            if g is None or g.shape != (out.shape[0], out.shape[2], out.shape[1]) or g.dtype != out.dtype:
                stop(f'given queries {None if g is None else tuple(g.shape)} vs q_bn output {tuple(out.shape)}')
            return g.transpose(-1, -2).contiguous()
        self._put('q', out.transpose(-1, -2))
        return None

    def _z(self, mod, inp):
        x = inp[0]
        if self.givez_batch is not None:
            g = self.givez_batch
            if g.shape != x.shape or g.dtype != x.dtype:
                stop(f'given Z {tuple(g.shape)} vs attention-LIF input {tuple(x.shape)}')
            return (g.contiguous(),) + tuple(inp[1:])
        self._put('z', x)
        return None

    def __exit__(self, *exc):
        for h in self.h:
            h.remove()
        return False


class NeoTok:
    """body.neo_forward patched to run on ctx['tok'] (the changed Neocortex input tokens) when given; neo_memoryless is NOT touched (M
    stays memoryless, F keeps its memory)."""
    def __init__(self, body):
        self.body, self.ctx = body, {}

    def __enter__(self):
        b, orig = self.body, type(self.body).neo_forward.__get__(self.body)

        def nf(neo_in, org_seq=None):
            t = self.ctx.get('tok')
            if t is not None:
                if t.shape != neo_in.shape:
                    stop(f'tokens {tuple(t.shape)} vs {tuple(neo_in.shape)}')
                neo_in = t
            return orig(neo_in, org_seq)
        b.neo_forward = nf
        return self

    def __exit__(self, *exc):
        self.body.__dict__.pop('neo_forward', None)
        return False


@torch.no_grad()
def forward(m, body, hk, nt, X, D=None, give=None, givez=None, want=()):
    """logits [n, 5] (float64, CPU) and the captured tensors (on DEV) for inputs X; D = additive change of the Neocortex input (None:
    none); give = queries [n, N, C] float32 in place of q_bn's output; givez = attention-LIF input [T, n, N, C] float32 (on DEV)."""
    bs = C.BATCH['mb']
    if give is not None and 'q' in want:
        stop('q cannot be captured while given')
    if givez is not None and 'z' in want:
        stop('z cannot be captured while given')
    hk.want, hk.cap = set(want), {}
    hk.mode = 'give' if give is not None else 'cap'
    zs = []
    for s in range(0, len(X), bs):
        xb = X[s:s + bs].to(DEV)
        nt.ctx['tok'] = CE.tokens('mb', body, xb, D[s:s + bs].to(DEV)) if D is not None else None
        hk.give_batch = give[s:s + bs].to(DEV) if give is not None else None
        hk.givez_batch = givez[:, s:s + bs] if givez is not None else None
        n0 = hk.nq
        functional.reset_net(m)
        z = m(xb)
        functional.reset_net(m)
        if hk.nq - n0 != 1:
            stop(f'{hk.nq - n0} q_bn calls in one forward')
        zs.append((z[0] if isinstance(z, tuple) else z).detach().double().cpu())
    nt.ctx['tok'] = None
    hk.mode, hk.give_batch, hk.givez_batch = 'cap', None, None
    cap = {}
    for n, v in hk.cap.items():
        cap[n] = torch.cat(v, 0) if n == 'q' else torch.cat(v, 1)        # q [n, N, C]; k / v / z [T, n, N, C]
    return torch.cat(zs, 0), cap


@torch.no_grad()
def tok_mask(body, X, D, S):
    """the [token, beat] change mask of the Neocortex input tokens under D must equal the expected mask (tokens S on every beat, nothing
    else; Codex AF P2-5); returns the mean token-change norm over S."""
    bs = C.BATCH['mb']
    tn, cnt = 0., 0
    for s in range(0, len(X), bs):
        xb, db = X[s:s + bs].to(DEV), D[s:s + bs].to(DEV)
        ta, tb = CE.tokens('mb', body, xb), CE.tokens('mb', body, xb, db)
        ch = (ta != tb).flatten(2).any(-1)                          # [N, B']
        exp = torch.zeros_like(ch)
        exp[S] = True
        if not torch.equal(ch, exp):
            stop(f'token change mask differs from S = {S} (changed tokens {sorted({int(t) for t in torch.nonzero(ch.any(1)).flatten()})}, '
                 f'beats with a missing S token {int((~ch[S]).any(0).sum())})')
        dn = (tb - ta).double().flatten(2).norm(dim=-1)
        tn += float(dn[S].mean(0).sum())
        cnt += dn.shape[1]
    return tn / cnt


# ------------------------------------------------------------------------------------------------------------- metrics
def heads(t, dh=DH):
    """[..., C] -> [..., H, dh]"""
    return t.reshape(*t.shape[:-1], HEADS, dh)


def angle_rad(a, b):
    """angle between the rows of a and b (last dim), 2 atan2(|a^ - b^|, |a^ + b^|); exactly 0 where the rows are elementwise equal
    (Codex AF P1-1: acos of a rounded cosine is not 0 for identical vectors). Zero-norm rows give nan: callers mask them."""
    an, bn = a / a.norm(dim=-1, keepdim=True), b / b.norm(dim=-1, keepdim=True)
    ang = 2 * torch.atan2((an - bn).norm(dim=-1), (an + bn).norm(dim=-1))
    return torch.where((a == b).all(-1), torch.zeros_like(ang), ang)


def angle_deg(a, b):
    return torch.rad2deg(angle_rad(a, b))


def scores(q, K, Bt, gamma):
    return gamma * torch.einsum('bhd,tbhnd->tbhn', q, K) + Bt


def score_block(q, qc, K, V, Bt, gamma, tol=TOL, tol_r=TOL_ROBUST):
    """pooled sums for one query position. q, qc [n, H, dh] float64 (original / condition query, both float32-representable); K, V
    [T, n, H, N, dh] float64 (0 / 1); Bt [H, N] float64 (the bias row of this query position; zeros without the bias)."""
    s, s2 = scores(q, K, Bt, gamma), scores(qc, K, Bt, gamma)
    c, c2 = s - s.mean(-1, keepdim=True), s2 - s2.mean(-1, keepdim=True)
    cn, c2n = c.norm(dim=-1), c2.norm(dim=-1)
    ok = cn > 1e-9
    cen = (c2 - c).norm(dim=-1)[ok] / cn[ok]
    cok = ok & (c2n > 1e-9)
    cang = angle_deg(c, c2)[cok]
    N = s.shape[-1]
    iu = torch.triu_indices(N, N, 1, device=s.device)
    d, d2 = s[..., iu[0]] - s[..., iu[1]], s2[..., iu[0]] - s2[..., iu[1]]
    sm, sm2 = 1 + s.abs().amax(-1, keepdim=True), 1 + s2.abs().amax(-1, keepdim=True)
    tie = d.abs() <= tol * sm
    newtie = (~tie) & (d2.abs() <= tol * sm2)
    rev = (~tie) & (~newtie) & (d * d2 < 0)
    rrob = rev & (d.abs() > tol_r * sm) & (d2.abs() > tol_r * sm2)
    top = s.topk(2, dim=-1)
    uniq = (top.values[..., 0] - top.values[..., 1]) > tol * sm[..., 0]
    j = top.indices[..., :1]
    s2j = s2.gather(-1, j)[..., 0]
    oth = s2.scatter(-1, j, -math.inf)
    still = s2j > oth.amax(-1) + tol * sm2[..., 0]
    top1ch = uniq & ~still
    Z = torch.einsum('tbhn,tbhnd->tbhd', s, V)
    Z2 = torch.einsum('tbhn,tbhnd->tbhd', s2, V)
    zn, z2n = Z.norm(dim=-1), Z2.norm(dim=-1)
    zok = (zn > 1e-12) & (z2n > 1e-12)
    zr = zn > 1e-12
    return dict(rows=int(s[..., 0].numel()), cen_sum=float(cen.sum()), cen_n=int(ok.sum()), cang_sum=float(cang.sum()), cang_n=int(cok.sum()),
                pairs=int((~tie).sum()), rev=int(rev.sum()), rev_robust=int(rrob.sum()), newtie=int(newtie.sum()), top1_n=int(uniq.sum()),
                top1_ch=int(top1ch.sum()), zang_sum=float(angle_deg(Z, Z2)[zok].sum()), zang_n=int(zok.sum()),
                zrel_sum=float(((Z2 - Z).norm(dim=-1)[zr] / zn[zr]).sum()), zrel_n=int(zr.sum()))


def decomp(q, qc, K, V, Bt, gamma):
    """(c' - c) V and (mean' - mean) sum_j v_j, each [T, n, H, dh] float64: the two parts of Z' - Z for one query position."""
    s, s2 = scores(q, K, Bt, gamma), scores(qc, K, Bt, gamma)
    m, m2 = s.mean(-1, keepdim=True), s2.mean(-1, keepdim=True)
    dc = (s2 - m2) - (s - m)
    return torch.einsum('tbhn,tbhnd->tbhd', dc, V), (m2 - m) * V.sum(-2)


def query_block(q, qc):
    """angle (degrees) and |size ratio - 1| between the original and a condition query, per (beat, head); rows with a zero-norm query
    counted in 'zero' and left out."""
    n1, n2 = q.norm(dim=-1), qc.norm(dim=-1)
    ok = (n1 > 1e-12) & (n2 > 1e-12)
    nrel = (n2[ok] / n1[ok] - 1).abs()
    return dict(n=int(n1.numel()), ang_sum=float(angle_deg(q, qc)[ok].sum()), ang_n=int(ok.sum()), nrel_sum=float(nrel.sum()),
                nrel_max=float(nrel.max()) if nrel.numel() else 0., zero=int((~ok).sum()))


def norm_control(q, q2):
    """q2 rescaled to the per-head size of q; rows where q2 == q keep q exactly; zero-norm rows stop (none expected)."""
    n1, n2 = q.norm(dim=-1, keepdim=True), q2.norm(dim=-1, keepdim=True)
    if bool((n1 <= 1e-12).any()) or bool((n2 <= 1e-12).any()):
        stop('zero-norm query head under norm control')
    out = q2 * (n1 / n2)
    same = (q2 == q).all(-1, keepdim=True)
    return torch.where(same, q, out)


def rotate(q, q2, gen):
    """matched-angle random rotation of q (same per-head size), angle = angle(q, q2); rows with q2 == q keep q exactly."""
    n1 = q.norm(dim=-1, keepdim=True)
    qh = q / n1
    th = angle_rad(q, q2)[..., None]
    u = torch.randn(q.shape, generator=gen, dtype=torch.float64).to(q.device)
    u = u - (u * qh).sum(-1, keepdim=True) * qh
    u = u / u.norm(dim=-1, keepdim=True)
    out = n1 * (torch.cos(th) * qh + torch.sin(th) * u)
    same = (q2 == q).all(-1, keepdim=True)
    return torch.where(same, q, out)


def f32(x):
    """the float32 value the model receives, upcast for the metrics (Codex AF P1-6)"""
    return x.float().double()


def gen_for(key, fk, k, draw):
    h = hashlib.sha256(f'qint|{key}|{fk}|{k}|{draw}'.encode()).hexdigest()
    return torch.Generator().manual_seed(int(h[:15], 16))


def bias_rows(ssa, pe, N):
    """[N, H, N] float64: bias of query position t (dim 0) per head and key; zeros without the bias."""
    if not pe:
        return torch.zeros(N, HEADS, N, dtype=torch.float64, device=DEV)
    B = ssa.relative_bias_table.detach().double()[ssa.rel_pos_idx]          # [N (query), N (key), H]
    return B.permute(0, 2, 1).contiguous().to(DEV)


def notie(z):
    t2 = z.topk(2, dim=1).values
    return t2[:, 0] > t2[:, 1]


def pmetrics(z0, zc, Y):
    """causal_eval.pred_metrics plus flips without an exact top-logit tie in either output (Codex AF P3-3)."""
    P = CE.pred_metrics('mb', z0, zc, Y)
    P['n_flip_notie'] = int(((zc.argmax(1) != z0.argmax(1)) & notie(z0) & notie(zc)).sum())
    return P


def mean_se(x):
    x = x.double()
    return dict(mean=float(x.mean()), se=float(x.std(unbiased=True)) / math.sqrt(len(x)))


# ------------------------------------------------------------------------------------------------------------------ one
def one_key(key, smoke=False):
    t0 = time.time()
    mdl, pe, seed = key
    suite, line, d = result_row(mdl, pe, seed)
    ck, cf = ckpt_files(d)
    m, body, a, ssa = build(mdl, pe, seed, d)
    st0 = state_hash(m)
    X, Y = C.test_arrays('mb', m, a)
    if len(X) != NTEST_ALL:
        stop(f'{key}: {len(X)} test beats')
    f1, _ = C.evaluate('mb', m, body, a, X, Y)
    bdev = abs(f1 - float(d['f1']))
    if bdev > 1e-6:
        stop(f'{key}: whole-test macro-F1 {f1} != RESULT {d["f1"]}')
    n = len(X)
    ti = torch.as_tensor(np.unique(np.linspace(0, n - 1, min(C.NTEST_MB, n)).round().astype(int)))
    if smoke:
        ti = ti[::max(1, len(ti) // 256)][:256]
    Xt, Yt = X[ti], Y[ti]
    nt_ = len(Xt)
    Xfit = C.train_sample('mb', a, C.NFIT_MB)
    sigma = float(Xfit.std())
    if len(Xfit) != C.NFIT_MB or not (math.isfinite(sigma) and sigma > 0):
        stop(f'{key}: fit sample {len(Xfit)} sigma {sigma}')
    gamma = float(ssa.scale)
    row = dict(key=[mdl, pe, seed], suite=suite, cond=COND[mdl], ckpt_sha=d['sha'], result_sha256=hashlib.sha256(line.encode()).hexdigest(),
               model_sha256=file_sha(ck), config_sha256=file_sha(cf), eval_sha=C.EVAL_SHA, backend=BACKEND, n=nt_, sigma=sigma,
               gates=dict(base_metric_dev=bdev, n_test_all=n, n_fit=len(Xfit)), fam={}, pair={})
    G = row['gates']
    errs = dict(nc_norm_relerr_max=0., rand_norm_relerr_max=0., rand_ang_err_max_deg=0., decomp_maxabs=0.)
    with Hooks(ssa) as hk, NeoTok(body) as nt:
        z0, cap = forward(m, body, hk, nt, Xt, want=('q', 'k', 'v', 'z'))
        Q, K, V, Zc = cap['q'], cap['k'], cap['v'], cap['z']
        del cap
        if (Q.shape != (nt_, NTOK, 384) or K.shape != (TH, nt_, NTOK, 384) or V.shape != K.shape or Zc.shape != K.shape
                or not bool(((K == 0) | (K == 1)).all()) or not bool(((V == 0) | (V == 1)).all())):
            stop(f'{key}: captured shapes / non-binary K, V')
        zg, _ = forward(m, body, hk, nt, Xt, give=Q)
        if not torch.equal(zg, z0):
            stop(f'{key}: given own queries != plain forward')
        zt, capt = forward(m, body, hk, nt, Xt, D=torch.zeros_like(Xt), want=('q', 'k', 'v'))
        if not (torch.equal(zt, z0) and torch.equal(capt['q'], Q) and torch.equal(capt['k'], K) and torch.equal(capt['v'], V)):
            stop(f'{key}: zero-change token path != plain forward')
        del capt
        zz, _ = forward(m, body, hk, nt, Xt, givez=Zc)
        if not torch.equal(zz, z0):
            stop(f'{key}: given own Z != plain forward')
        G.update(given=0.0, sham_tok=0.0, sham_z=0.0)
        Bq = bias_rows(ssa, pe, NTOK)
        Kh = heads(K.double()).permute(0, 1, 3, 2, 4).contiguous()           # [T, n, H, N, dh]
        Vh = heads(V.double()).permute(0, 1, 3, 2, 4).contiguous()
        Qh = heads(Q.double())                                                # [n, N, H, dh]
        S_ = gamma * torch.einsum('bihd,tbhjd->tbhij', Qh, Kh) + Bq.permute(1, 0, 2)[None, None]   # [T, n, H, N(i), N(j)]
        Zr = torch.einsum('tbhij,tbhjd->tbihd', S_, Vh).reshape(TH, nt_, NTOK, 384)
        zmax = float(Zc.abs().max())
        zerr = float((Zr - Zc.double()).abs().max())
        del S_, Zr
        G.update(z_recon_maxabs=zerr, z_max=zmax)
        if zerr > 1e-4 * (1 + zmax):
            stop(f'{key}: Z reconstruction error {zerr}')
        donor = C.donors('mb', nt_, 5).to(DEV)
        row['base'] = dict(q_norm=[float(Qh[:, t].norm(dim=-1).mean()) for t in range(NTOK)])
        mg0 = CE.margin(z0, Yt.long())
        for fam, amp in FAM:
            fk = fk_of(fam, amp)
            rows = {}
            pacc = torch.zeros(nt_, dtype=torch.float64)
            for k in SRC:
                Dk = CE.intervene('mb', Xt, k, fam, amp, sigma, None)
                S = [k - 1, k]
                r = k
                tch = tok_mask(body, Xt, Dk, S)
                _, cap2 = forward(m, body, hk, nt, Xt, D=Dk, want=('q', 'k', 'v'))
                Q2 = cap2['q']
                if not (torch.equal(cap2['k'], K) and torch.equal(cap2['v'], V)):
                    stop(f'{key} {fk} k {k}: K / V changed')
                if not torch.equal(Q2[:, :min(S)], Q[:, :min(S)]):
                    stop(f'{key} {fk} k {k}: queries before the changed tokens differ')
                if mdl == 'M' and not torch.equal(Q2[:, r + 1:], Q[:, r + 1:]):
                    stop(f'{key} {fk} k {k}: memoryless model, later queries changed')
                del cap2
                Q2h = heads(Q2.double())
                gens = [gen_for(tuple(key), fk, k, i) for i in range(NRAND)]
                Qg = {c: Q.clone() for c in ('raw', 'nc') + RANDS}
                Qg['raw'][:, r + 1:] = Q2[:, r + 1:]
                Zrel, Zcom = Zc.clone(), Zc.clone()
                dZ = {}
                pos = {}
                zero_b = torch.zeros_like(Bq[0])
                for t in range(r + 1, NTOK):
                    q, q2 = Qh[:, t], Q2h[:, t]
                    qn = f32(norm_control(q, q2))
                    qrs = [f32(rotate(q, q2, g)) for g in gens]
                    qo = f32(q.norm(dim=-1, keepdim=True) * Qh[donor, t] / Qh[donor, t].norm(dim=-1, keepdim=True))
                    n1 = q.norm(dim=-1)
                    errs['nc_norm_relerr_max'] = max(errs['nc_norm_relerr_max'], float((qn.norm(dim=-1) / n1 - 1).abs().max()))
                    a2 = angle_deg(q, q2)
                    for qr in qrs:
                        errs['rand_norm_relerr_max'] = max(errs['rand_norm_relerr_max'], float((qr.norm(dim=-1) / n1 - 1).abs().max()))
                        errs['rand_ang_err_max_deg'] = max(errs['rand_ang_err_max_deg'], float((angle_deg(q, qr) - a2).abs().max()))
                    Qg['nc'][:, t] = qn.reshape(nt_, 384).float()
                    for i, qr in enumerate(qrs):
                        Qg[RANDS[i]][:, t] = qr.reshape(nt_, 384).float()
                    zr_, zc_ = decomp(q, qn, Kh, Vh, Bq[t], gamma)
                    dZ[t] = (zr_ + zc_).reshape(TH, nt_, 384)
                    Zrel[:, :, t] = (Zc[:, :, t].double() + zr_.reshape(TH, nt_, 384)).float()
                    Zcom[:, :, t] = (Zc[:, :, t].double() + zc_.reshape(TH, nt_, 384)).float()
                    del zr_, zc_
                    qc_all = dict(raw=q2, nc=qn, nc_content=qn, other=qo, **{RANDS[i]: qr for i, qr in enumerate(qrs)})
                    sb = {c: score_block(q, qc_all[c], Kh, Vh, zero_b if c == 'nc_content' else Bq[t], gamma) for c in QCOND}
                    pos[str(t)] = dict(lag=t - r, q={c: query_block(q, qc_all[c]) for c in QCOND}, s=sb)
                P, dm = {}, {}
                for c in ('raw', 'nc') + RANDS:
                    if c == 'nc':
                        zc, capn = forward(m, body, hk, nt, Xt, give=Qg[c], want=('k', 'v', 'z'))
                        if not (torch.equal(capn['k'], K) and torch.equal(capn['v'], V)):
                            stop(f'{key} {fk} k {k}: K / V changed in the nc forward')
                        Zn = capn['z'].double()
                        del capn
                        e = float((Zc[:, :, :r + 1].double() - Zn[:, :, :r + 1]).abs().max())
                        for t, dz_ in dZ.items():
                            e = max(e, float((Zc[:, :, t].double() + dz_ - Zn[:, :, t]).abs().max()))
                        errs['decomp_maxabs'] = max(errs['decomp_maxabs'], e)
                        del Zn
                    else:
                        zc, _ = forward(m, body, hk, nt, Xt, give=Qg[c])
                    P[c] = pmetrics(z0, zc, Yt)
                    dm[c] = CE.margin(zc, Yt.long()) - mg0
                for c, Zg in (('nc_rel', Zrel), ('nc_com', Zcom)):
                    zc, _ = forward(m, body, hk, nt, Xt, givez=Zg)
                    P[c] = pmetrics(z0, zc, Yt)
                del Zrel, Zcom, dZ, Qg
                if mdl == 'M':
                    for c, v in P.items():
                        if v['dz'] != 0. or v['n_flip'] != 0:
                            stop(f'{key} {fk} k {k} {c}: memoryless model, prediction changed')
                pd = dm['nc'] - torch.stack([dm[c] for c in RANDS]).mean(0)
                pacc += pd
                rows[str(k)] = dict(S=S, r=r, tok_change=tch, pos=pos, P=P, pair=mean_se(pd))
            row['fam'][fk] = rows
            row['pair'][fk] = mean_se(pacc / len(SRC))
    G.update(errs)
    for nm, tol in (('nc_norm_relerr_max', TOL_NORM), ('rand_norm_relerr_max', TOL_NORM), ('rand_ang_err_max_deg', TOL_ANG)):
        if G[nm] > tol:
            stop(f'{key}: {nm} {G[nm]} > {tol}')
    if G['decomp_maxabs'] > 1e-4 * (1 + zmax):
        stop(f'{key}: decomposition error {G["decomp_maxabs"]}')
    if state_hash(m) != st0:
        stop(f'{key}: model state changed during the evaluation')
    G['state_same'] = 0.0
    row['time_s'] = round(time.time() - t0, 1)
    CE.walk_finite(row)
    check_row(row, key, n_exp=nt_, reg=None if smoke else reg_sha())
    del m, body
    torch.cuda.empty_cache()
    return row


# ------------------------------------------------------------------------------------------------------------- checks
def num(x, where, lo=None, hi=None, integer=False):
    if integer:
        if type(x) is not int:
            stop(f'{where}: not an int ({type(x).__name__})')
    elif type(x) not in (int, float) or not math.isfinite(x):
        stop(f'{where}: not a finite number ({x!r})')
    if lo is not None and x < lo:
        stop(f'{where}: {x} < {lo}')
    if hi is not None and x > hi:
        stop(f'{where}: {x} > {hi}')
    return x


def check_sblock(sb, rows, where):
    if set(sb) != SKEYS:
        stop(f'{where}: score keys {sorted(set(sb) ^ SKEYS)}')
    for k in ('rows', 'cen_n', 'cang_n', 'pairs', 'rev', 'rev_robust', 'newtie', 'top1_n', 'top1_ch', 'zang_n', 'zrel_n'):
        num(sb[k], f'{where}.{k}', lo=0, integer=True)
    for k in ('cen_sum', 'cang_sum', 'zang_sum', 'zrel_sum'):
        num(sb[k], f'{where}.{k}', lo=0)
    if sb['rows'] != rows:
        stop(f'{where}: rows {sb["rows"]} != {rows}')
    num(sb['cen_n'], f'{where}.cen_n', hi=rows, integer=True)
    num(sb['cang_n'], f'{where}.cang_n', hi=sb['cen_n'], integer=True)
    num(sb['pairs'], f'{where}.pairs', hi=NTOK * (NTOK - 1) // 2 * rows, integer=True)
    num(sb['rev'] + sb['newtie'], f'{where}.rev+newtie', hi=sb['pairs'], integer=True)
    num(sb['rev_robust'], f'{where}.rev_robust', hi=sb['rev'], integer=True)
    num(sb['top1_n'], f'{where}.top1_n', hi=rows, integer=True)
    num(sb['top1_ch'], f'{where}.top1_ch', hi=sb['top1_n'], integer=True)
    num(sb['zang_n'], f'{where}.zang_n', hi=rows, integer=True)
    num(sb['zrel_n'], f'{where}.zrel_n', hi=rows, integer=True)
    num(sb['cang_sum'], f'{where}.cang_sum', hi=180. * sb['cang_n'])
    num(sb['zang_sum'], f'{where}.zang_sum', hi=180. * sb['zang_n'])


def check_qblock(qb, nq, where, sized):
    if set(qb) != QKEYS:
        stop(f'{where}: query keys {sorted(set(qb) ^ QKEYS)}')
    for k in ('n', 'ang_n', 'zero'):
        num(qb[k], f'{where}.{k}', lo=0, integer=True)
    for k in ('ang_sum', 'nrel_sum', 'nrel_max'):
        num(qb[k], f'{where}.{k}', lo=0)
    if qb['n'] != nq or qb['zero'] != 0 or qb['ang_n'] != nq:
        stop(f'{where}: query rows {qb["n"]} / {qb["ang_n"]} / zero {qb["zero"]} (want {nq} / {nq} / 0)')
    num(qb['ang_sum'], f'{where}.ang_sum', hi=180. * qb['ang_n'])
    if sized:
        num(qb['nrel_max'], f'{where}.nrel_max', hi=TOL_NORM)


def check_prow(v, n, where):
    if set(v) != PKEYS:
        stop(f'{where}: prediction keys {sorted(set(v) ^ PKEYS)}')
    num(v['n'], f'{where}.n', integer=True)
    if v['n'] != n:
        stop(f'{where}: n {v["n"]} != {n}')
    num(v['n_flip'], f'{where}.n_flip', lo=0, hi=n, integer=True)
    num(v['n_flip_notie'], f'{where}.n_flip_notie', lo=0, hi=v['n_flip'], integer=True)
    num(v['flip'], f'{where}.flip', lo=0, hi=1)
    if abs(v['flip'] - v['n_flip'] / n) > 1e-12:
        stop(f'{where}: flip {v["flip"]} != n_flip / n')
    for k in ('dz', 'dz_rel', 'dmargin_se'):
        num(v[k], f'{where}.{k}', lo=0)
    for k in ('dmargin', 'dce', 'df1'):
        num(v[k], f'{where}.{k}')


def check_pair(p, where):
    if set(p) != {'mean', 'se'}:
        stop(f'{where}: pair keys {sorted(p)}')
    num(p['mean'], f'{where}.mean')
    num(p['se'], f'{where}.se', lo=0)


ZERO_S = ('cen_sum', 'cang_sum', 'rev', 'rev_robust', 'newtie', 'top1_ch', 'zang_sum', 'zrel_sum')
ZERO_Q = ('ang_sum', 'nrel_sum', 'nrel_max')
ZERO_P = ('dz', 'dz_rel', 'flip', 'n_flip', 'n_flip_notie', 'dmargin', 'dmargin_se', 'dce', 'df1')


def m_zero(r):
    """True when every later query / score / prediction change of a row is exactly 0 (except 'other')."""
    for rows in r['fam'].values():
        for rr in rows.values():
            for p in rr['pos'].values():
                if any(p['s'][c][x] != 0 for c in QCOND if c != 'other' for x in ZERO_S):
                    return False
                if any(p['q'][c][x] != 0 for c in QCOND if c != 'other' for x in ZERO_Q):
                    return False
            if any(rr['P'][c][x] != 0 for c in PCOND for x in ZERO_P) or rr['pair']['mean'] != 0 or rr['pair']['se'] != 0:
                return False
    return all(v['mean'] == 0 and v['se'] == 0 for v in r['pair'].values())


def check_row(r, key, n_exp, reg):
    """Codex AF P1-5: identity, provenance, gates, every field's type and range, the derived relations and the M zeros; fail-closed.
    reg = the registered evaluation commit (None: smoke, only a non-empty sha is required)."""
    if set(r) != ROWKEYS:
        stop(f'{key}: row keys {sorted(set(r) ^ ROWKEYS)}')
    mdl, pe, seed = key
    suite, sha = PARTS[(mdl, pe, part_of(seed))]
    if list(r['key']) != [mdl, pe, seed] or r['suite'] != suite or r['cond'] != COND[mdl] or r['ckpt_sha'] != sha:
        stop(f'{key}: identity {r["key"]} {r["suite"]} {r["cond"]} {r["ckpt_sha"]}')
    for k in ('result_sha256', 'model_sha256', 'config_sha256'):
        if not (isinstance(r[k], str) and len(r[k]) == 64 and all(ch in '0123456789abcdef' for ch in r[k])):
            stop(f'{key}: {k} {r[k]!r}')
    if not isinstance(r['eval_sha'], str) or r['eval_sha'] in ('', 'unknown') or (reg is not None and r['eval_sha'] != reg):
        stop(f'{key}: eval sha {r["eval_sha"]!r} (registered {reg})')
    if r['backend'] != BACKEND:
        stop(f'{key}: backend {r["backend"]}')
    num(r['n'], f'{key}.n', integer=True)
    if r['n'] != n_exp:
        stop(f'{key}: n {r["n"]} != {n_exp}')
    num(r['sigma'], f'{key}.sigma', lo=1e-12)
    num(r['time_s'], f'{key}.time_s', lo=0)
    g = r['gates']
    if set(g) != GKEYS:
        stop(f'{key}: gate keys {sorted(set(g) ^ GKEYS)}')
    for k in GKEYS:
        num(g[k], f'{key}.gates.{k}', lo=0, integer=k in ('n_test_all', 'n_fit'))
    if (g['given'] != 0.0 or g['sham_tok'] != 0.0 or g['sham_z'] != 0.0 or g['state_same'] != 0.0 or g['base_metric_dev'] > 1e-6
            or g['n_test_all'] != NTEST_ALL or g['n_fit'] != C.NFIT_MB or g['z_recon_maxabs'] > 1e-4 * (1 + g['z_max'])
            or g['decomp_maxabs'] > 1e-4 * (1 + g['z_max']) or g['nc_norm_relerr_max'] > TOL_NORM or g['rand_norm_relerr_max'] > TOL_NORM
            or g['rand_ang_err_max_deg'] > TOL_ANG):
        stop(f'{key}: gates {g}')
    b = r['base']
    if set(b) != {'q_norm'} or not isinstance(b['q_norm'], list) or len(b['q_norm']) != NTOK:
        stop(f'{key}: base {b}')
    for i, x in enumerate(b['q_norm']):
        num(x, f'{key}.base.q_norm[{i}]', lo=1e-12)
    fams = {fk_of(*f) for f in FAM}
    if set(r['fam']) != fams or set(r['pair']) != fams:
        stop(f'{key}: families {sorted(r["fam"])} / {sorted(r["pair"])}')
    rows_s, nq = TH * n_exp * HEADS, n_exp * HEADS
    for fk, rows in r['fam'].items():
        check_pair(r['pair'][fk], f'{key}.pair.{fk}')
        if set(rows) != {str(k) for k in SRC}:
            stop(f'{key} {fk}: sources {sorted(rows)}')
        for ks, rr in rows.items():
            k = int(ks)
            w = f'{key}.{fk}.{ks}'
            if set(rr) != {'S', 'r', 'tok_change', 'pos', 'P', 'pair'} or rr['S'] != [k - 1, k] or rr['r'] != k or type(rr['r']) is not int:
                stop(f'{w}: source row')
            num(rr['tok_change'], f'{w}.tok_change', lo=1e-12)
            check_pair(rr['pair'], f'{w}.pair')
            if set(rr['pos']) != {str(t) for t in range(k + 1, NTOK)}:
                stop(f'{w}: later positions {sorted(rr["pos"])}')
            for ts, p in rr['pos'].items():
                if set(p) != {'lag', 'q', 's'} or p['lag'] != int(ts) - k or type(p['lag']) is not int or set(p['q']) != set(QCOND) or set(p['s']) != set(QCOND):
                    stop(f'{w}.{ts}: position row')
                for c in QCOND:
                    check_qblock(p['q'][c], nq, f'{w}.{ts}.q.{c}', sized=c in ('nc', 'nc_content') + RANDS + ('other',))
                    check_sblock(p['s'][c], rows_s, f'{w}.{ts}.s.{c}')
            if set(rr['P']) != set(PCOND):
                stop(f'{w}: prediction conditions {sorted(rr["P"])}')
            for c, v in rr['P'].items():
                check_prow(v, n_exp, f'{w}.P.{c}')
    if mdl == 'M' and not m_zero(r):
        stop(f'{key}: memoryless later changes not exactly 0')


def loads_strict(ln):
    return CE.loads_strict(ln)


def load(outd=OUTD, verify=True):
    """the 20 rows, fail-closed: strict JSON, every key once, one evaluation commit = the registration tag's commit, every row checked;
    verify: the RESULT line, the weight and config files re-hashed against the row."""
    rows = []
    files = sorted(f for f in os.listdir(outd) if f.startswith('rows-shard') and f.endswith('.jsonl'))
    for f in files:
        rows += [loads_strict(ln) for ln in open(os.path.join(outd, f)) if ln.strip()]
    got = sorted(tuple(r['key']) for r in rows)
    if got != sorted(KEYS) or len(rows) != len(KEYS):
        stop(f'rows {got} vs {sorted(KEYS)}')
    reg = reg_sha() if verify else None
    if verify and reg is None:
        stop(f'registration tag {REG_TAG} not found')
    shas = {r['eval_sha'] for r in rows}
    if len(shas) != 1 or (verify and shas != {reg}):
        stop(f'eval sha {shas} (registered {reg})')
    for r in rows:
        CE.walk_finite(r)
        check_row(r, tuple(r['key']), n_exp=C.NTEST_MB, reg=reg)
        if verify:
            _, line, d = result_row(*r['key'])
            ck, cf = ckpt_files(d)
            if (hashlib.sha256(line.encode()).hexdigest() != r['result_sha256'] or file_sha(ck) != r['model_sha256']
                    or file_sha(cf) != r['config_sha256']):
                stop(f'{r["key"]}: RESULT line / weight / config hash differs from the row')
    order = {k: i for i, k in enumerate(KEYS)}
    return sorted(rows, key=lambda r: order[tuple(r['key'])])


# ----------------------------------------------------------------------------------------------------------- readings
def pooled(r, fk, conds, lag=None):
    """pooled score / query sums over sources, later positions and the given conditions (lag = one lag only); also the number of
    sources that contribute."""
    tot = {k: 0 for k in SKEYS}
    qt = {k: 0 for k in QKEYS}
    nsrc = 0
    for rr in r['fam'][fk].values():
        hit = False
        for p in rr['pos'].values():
            if lag is not None and p['lag'] != lag:
                continue
            hit = True
            for c in conds:
                for k in SKEYS:
                    tot[k] += p['s'][c][k]
                for k in QKEYS:
                    qt[k] = max(qt[k], p['q'][c][k]) if k == 'nrel_max' else qt[k] + p['q'][c][k]
        nsrc += hit
    return tot, qt, nsrc


def div(a, b):
    return a / b if b else None


def rates(tot, qt, nsrc=None):
    return dict(cen=div(tot['cen_sum'], tot['cen_n']), cang=div(tot['cang_sum'], tot['cang_n']), rev_rate=div(tot['rev'], tot['pairs']),
                rev=tot['rev'], rev_robust=tot['rev_robust'], pairs=tot['pairs'], newtie=tot['newtie'],
                top1_rate=div(tot['top1_ch'], tot['top1_n']), top1_ch=tot['top1_ch'], top1_n=tot['top1_n'],
                zang=div(tot['zang_sum'], tot['zang_n']), zrel=div(tot['zrel_sum'], tot['zrel_n']),
                qang=div(qt['ang_sum'], qt['ang_n']), qnrel=div(qt['nrel_sum'], qt['ang_n']), qnrel_max=qt['nrel_max'], n_src=nsrc)


def pmean(r, fk, cond, f):
    return float(np.mean([f(rr['P'][cond]) for rr in r['fam'][fk].values()]))


def psum(r, fk, cond, k):
    return int(sum(rr['P'][cond][k] for rr in r['fam'][fk].values()))


Q1_CEN, Q2_DZ = 0.01, 0.01


def label(npass, n=5):
    return 'shown' if npass == n else ('not shown' if npass == 0 else 'mixed')


def near(v, thr):
    """within +-10 % of the threshold, both ends included (Codex AF P3-1)"""
    return v is not None and 0.9 * thr - 1e-12 <= v <= 1.1 * thr + 1e-12


def signs(xs):
    return sum(x < 0 for x in xs), sum(x > 0 for x in xs), sum(x == 0 for x in xs)


def ratio(num_, den):
    return dict(num=num_, den=den, ratio=num_ / den if den else None)


def p_of(r, fk, c):
    return dict(dz_rel=pmean(r, fk, c, lambda v: v['dz_rel']), n_flip=psum(r, fk, c, 'n_flip'), n_flip_notie=psum(r, fk, c, 'n_flip_notie'),
                dmargin=pmean(r, fk, c, lambda v: v['dmargin']), dce=pmean(r, fk, c, lambda v: v['dce']), df1=pmean(r, fk, c, lambda v: v['df1']),
                src_margin_95ci_below0=int(sum(rr['P'][c]['dmargin'] + 1.96 * rr['P'][c]['dmargin_se'] < 0 for rr in r['fam'][fk].values())))


def readings(rows):
    out = {}
    for pe in (0, 1):
        F = [r for r in rows if r['key'][0] == 'F' and r['key'][1] == pe]
        if [r['key'][2] for r in F] != list(SEEDS):
            stop(f'pe {pe}: F seeds {[r["key"][2] for r in F]}')
        per = []
        for r in F:
            nc = rates(*pooled(r, PRIMARY, ('nc',)))
            p = dict(seed=r['key'][2], nc=nc, raw=rates(*pooled(r, PRIMARY, ('raw',))), nc_content=rates(*pooled(r, PRIMARY, ('nc_content',))),
                     rand=rates(*pooled(r, PRIMARY, RANDS)), other=rates(*pooled(r, PRIMARY, ('other',))),
                     q1=dict(cen=bool(nc['cen'] is not None and nc['cen'] >= Q1_CEN), rev=bool(nc['rev'] >= 1), top1=bool(nc['top1_ch'] >= 1)),
                     P={c: p_of(r, PRIMARY, c) for c in PCOND}, pair=r['pair'][PRIMARY])
            p['q1_pass'] = all(p['q1'].values())
            p['q2_pass'] = bool(p['P']['nc']['dz_rel'] >= Q2_DZ and p['P']['nc']['n_flip'] >= 1)
            p['q2r_pass'] = bool(p['P']['nc_rel']['dz_rel'] >= Q2_DZ and p['P']['nc_rel']['n_flip'] >= 1)
            p['near_threshold'] = [nm for nm, v, thr in (('Q1 cen', nc['cen'], Q1_CEN), ('Q2 dz_rel', p['P']['nc']['dz_rel'], Q2_DZ),
                                                         ('Q2r dz_rel', p['P']['nc_rel']['dz_rel'], Q2_DZ)) if near(v, thr)]
            p['D_rev'] = nc['rev_rate'] - p['rand']['rev_rate'] if nc['rev_rate'] is not None and p['rand']['rev_rate'] is not None else None
            p['Q4_dz'] = ratio(p['P']['nc']['dz_rel'], p['P']['raw']['dz_rel'])
            p['Q4_margin'] = ratio(p['P']['nc']['dmargin'], p['P']['raw']['dmargin'])
            p['Q5_rev'] = ratio(nc['rev_rate'], p['rand']['rev_rate'])
            per.append(p)
        n1, n2, n2r = sum(p['q1_pass'] for p in per), sum(p['q2_pass'] for p in per), sum(p['q2r_pass'] for p in per)
        m3 = [p['P']['nc']['dmargin'] for p in per]
        neg3, pos3, zer3 = signs(m3)
        dr = [p['D_rev'] for p in per]
        if any(x is None for x in dr):
            stop(f'pe {pe}: reversal rate undefined')
        negd, posd, _ = signs(dr)
        pm = [p['pair']['mean'] for p in per]
        negp, posp, zerp = signs(pm)
        lags = {}
        for lag in range(1, NTOK - 1):
            lags[str(lag)] = [dict(seed=r['key'][2], nc=rates(*pooled(r, PRIMARY, ('nc',), lag)), rand=rates(*pooled(r, PRIMARY, RANDS, lag)))
                              for r in F]
        fam1 = [dict(seed=r['key'][2], nc=rates(*pooled(r, 'bump1', ('nc',))), P_nc=p_of(r, 'bump1', 'nc'), P_nc_rel=p_of(r, 'bump1', 'nc_rel'),
                     pair=r['pair']['bump1']) for r in F]
        out[f'pe{pe}'] = dict(
            Q1=dict(n_pass=n1, label=label(n1), components=dict(cen=sum(p['q1']['cen'] for p in per), rev=sum(p['q1']['rev'] for p in per),
                                                                 top1=sum(p['q1']['top1'] for p in per)),
                    rule=f'nc pooled centred-score relative change >= {Q1_CEN}, >= 1 reversal and >= 1 top-1 change, per seed (composite); '
                         '5/5 shown, 0/5 not shown, else mixed; not shown = the composite not met (no claim of a pure size effect)'),
            Q2=dict(n_pass=n2, label=label(n2), rule=f'nc later-only mean dz_rel >= {Q2_DZ} and >= 1 flip (summed over sources), per seed; 5/5 shown, 0/5 not shown'),
            Q2r=dict(n_pass=n2r, label=label(n2r), rule=f'nc_rel (relative-score part fed at the attention-LIF input) mean dz_rel >= {Q2_DZ} and >= 1 flip; 5/5 shown, 0/5 not shown'),
            Q3=dict(n_neg=neg3, n_pos=pos3, n_zero=zer3, mean=float(np.mean(m3)),
                    label=('all zero' if zer3 == len(m3) else 'real history larger margin (size held)' if neg3 >= 4
                           else 'altered history larger margin (size held)' if pos3 >= 4 else 'mixed'),
                    rule='seed value = nc later-only mean true-class margin change (after - before, mean over sources); negative in >= 4 / 5 '
                         'seeds -> real history larger; positive in >= 4 / 5 -> the opposite; zero counts on neither side; the 5-seed mean reported'),
            Q5aux=dict(n_pos=posd, n_neg=negd, mean=float(np.mean(dr)),
                       label=('more reversals than matched-angle random rotations' if posd >= 4 and np.mean(dr) > 0 else
                              'fewer reversals than matched-angle random rotations' if negd >= 4 and np.mean(dr) < 0 else 'no consistent difference'),
                       rule='D_rev = reversal rate(nc) - reversal rate(rand, 3 draws pooled) per seed; >= 4 / 5 positive and positive mean -> more; '
                            '>= 4 / 5 negative and negative mean -> fewer; zero on neither side'),
            Q3p=dict(n_neg=negp, n_pos=posp, n_zero=zerp, mean=float(np.mean(pm)),
                     label=('altered-history query lowers the margin more than a matched-angle random rotation' if negp >= 4 else
                            'altered-history query lowers the margin less than a matched-angle random rotation' if posp >= 4 else 'mixed'),
                     rule='per beat and source: margin change(nc) - mean over 3 draws of margin change(rand); seed value = mean over beats of the '
                          'source mean; >= 4 / 5 negative / positive; zero on neither side'),
            per_seed=per, lags_report=lags, bump1_report=fam1)
    M = [r for r in rows if r['key'][0] == 'M']
    out['M_gates'] = dict(n=len(M), later_all_zero=bool(len(M) == 10 and all(m_zero(r) for r in M)))
    return out


def summarize():
    rows = load()
    o = dict(n=len(rows), eval_sha=rows[0]['eval_sha'], keys=[r['key'] for r in rows], readings=readings(rows))
    json.dump(o, open(os.path.join(OUTD, 'readings.json'), 'w'), indent=1)
    print(json.dumps({pe: {q: o['readings'][pe][q] for q in ('Q1', 'Q2', 'Q2r', 'Q3', 'Q5aux', 'Q3p')} for pe in ('pe0', 'pe1')}, indent=1))
    print(json.dumps(o['readings']['M_gates']))


def preflight():
    """all 20 stored rows (strict, registered hashes), checkpoint files present; no model is loaded."""
    for k in KEYS:
        _, _, d = result_row(*k)
        ckpt_files(d)
    print(f'preflight: {len(KEYS)} stored rows and checkpoint folders OK')


def run(shard, nshard):
    require_registered()
    os.makedirs(OUTD, exist_ok=True)
    path = os.path.join(OUTD, f'rows-shard{shard}of{nshard}.jsonl')
    if os.path.exists(path):
        stop(f'{path} exists')
    with open(path, 'w') as fh:
        for i, k in enumerate(KEYS):
            if i % nshard != shard:
                continue
            r = one_key(k)
            fh.write(json.dumps(r) + '\n')
            fh.flush()
            print(f'done {k} {r["time_s"]} s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshard', type=int, default=1)
    ap.add_argument('--summarize', action='store_true')
    ap.add_argument('--preflight', action='store_true')
    ap.add_argument('--smoke', action='store_true', help='F (pe 0, seed 42) and M (pe 1, seed 42) on 256 beats: all gates and the full row '
                                                         'check; prints gates, shapes, time, memory; no metric values')
    a = ap.parse_args()
    if a.smoke:
        for k in (('F', 0, 42), ('M', 1, 42)):
            torch.cuda.reset_peak_memory_stats()
            r = one_key(k, smoke=True)
            print(json.dumps(dict(key=k, time_s=r['time_s'], n=r['n'], gates=r['gates'], peak_gpu_GB=torch.cuda.max_memory_allocated() / 2 ** 30,
                                  fam=sorted(r['fam']), positions={ks: sorted(rr['pos']) for ks, rr in r['fam'][PRIMARY].items()},
                                  row_check='PASS')), flush=True)
        return 0
    if a.preflight:
        preflight()
        return 0
    if a.summarize:
        summarize()
        return 0
    run(a.shard, a.nshard)
    return 0


if __name__ == '__main__':
    sys.exit(main())
