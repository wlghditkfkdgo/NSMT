"""MODI 2026-12-23 (qa24 = X0-M + N64 paired score decomposition; user approval 12-23 of the merged priority, Codex AW2 section 2 rows
2-3, R2-5; PW2 6.3; revised after Codex plan audit BA). No training. A post-hoc follow-up of qa19 ([N64]) on the SAME 20 checkpoints,
4,096 beats, sources and amplitudes: not an independent replication.

Proposition (AW2 R2-5 5.1). At later patch positions, changes in graded membrane values can alter attention scores and downstream
predictions even when the corresponding last-layer somatic spikes remain unchanged. ('corresponding' = the same beat, patch position
and channel of the LAST Neocortex layer's soma; earlier layers, earlier positions and the whole spike train are NOT claimed unchanged.)

Model facts (code): memd = the last Neocortex layer's pre-reset soma membrane m [N, B, 1, D] (TemporalBlock.forward, readout memd;
neurons.PopulationFLIF analog 'pre' = soma after reset + theta s); s = that layer's soma spikes at the same step (H(charge - theta)),
kept by TemporalBlock._keep_spk (store only; no effect on the output, checked); q = q_bn(m) channel by channel (kv = memd.transpose(0, 2),
checked by recomputing the eval BatchNorm affine), the same at the T_h = 4 hippocampus steps; heads = 8 contiguous blocks of 48 channels.
m_post = m_pre - theta s, so with the same theta, s = s' on a channel gives delta m_pre = delta m_post there (a relation of real
numbers; no bitwise claim about float differences): the change kept on those channels is graded variation that this step's binary
spike does not carry, and nothing here separates pre-reset from post-reset readouts.

Masks per (beat, later position t, channel): I = {s = s'}, J = {s != s'} (s, s' = last-layer soma spikes at t, original / perturbed).
Query conditions at the later positions t = r+1 .. 10 (r = k; source and earlier queries keep their values; K / V, the hippocampus
input, the relative bias, the BatchNorm statistics fixed). Every condition query is rounded to float32 (what the model receives) and
that value is used for the score metrics (as qa19):
  raw   q'                                      (= qa19 raw; reproduction gate)
  nc    q' ||q|| / ||q'||  (whole head)         (= qa19 nc; reproduction gate)
  R     q_I = q'_I, q_J = q_J                   (observed values on the unchanged-spike channels; PRIMARY)
  N     q_I = q'_I ||q_I|| / ||q'_I||, q_J = q_J (norm matched INSIDE I, so ||q^N|| = ||q|| and J stays exact; PRIMARY)
  C     q_J = q'_J, q_I = q_I                   (changed-spike channels only; report)
  rI0-2 q_I = ||q_I|| (cos th_I q^_I + sin th_I u^_I), q_J = q_J; th_I = angle(q_I, q'_I), u = the SAME draws as qa19 rand0-2
        (qint_eval.gen_for, same call order; checked bitwise) restricted to I and made orthogonal to q_I there (reference of N)
  rIR0-2 as rI with the size ||q'_I|| (reference of R: same I-angle, same head norm as R)
        Rows that cannot be rotated are decided from the inputs only (I empty, q'_I == q_I bitwise, ||q_I|| or ||q'_I|| <= 1e-12, or
        no direction orthogonal to q_I inside I, e.g. |I| = 1) and take the N value (rI) / the R value (rIR): no difference to the
        condition on those rows (Codex BA P2-1). Counts per draw and their union are kept.
  Hr / Hn natural same-spike heads: q' / nc on the (beat, position, head) rows whose 48 channels all keep their spike, q elsewhere
        (Hn is also an artificial query)
  rsubI / rsubJ (report only; NOT negative controls): per row a uniform random channel subset of size |I| / |J|; the history change
        q' - q on it, rescaled to ||(q' - q)_I|| / ||(q' - q)_J||
  rand0-2 qa19's whole-head rotations (score / query blocks only: reproduction of the stored qa19 blocks)
Decomposition at the attention-LIF input (qa19): with a condition query, Z' - Z = (c' - c) V + (mean' - mean) sum_j v_j. nc_rel / nc_com
(= qa19, reproduction) and N_rel / N_com feed Z0 + one part to the rest of the model.
Per beat and source (joint storage, AW2 1.4): centred-score change sums, reversals / pairs, top-1 changes (nc, R, N, C), ||dZ_rel||,
||dZ_com|| (nc, N), ||dq_I||, ||dq_J||, |J| and natural rows, the margin change of every prediction condition, the flipped beats of every
prediction condition (in the row) -> flip co-occurrence counts full / rel / com on the same observations; Spearman summaries in the row;
the arrays in a local npz (counts and flips integer, continuous values float64; sha256 in the row), re-read after writing and
re-checked against the row (pair means / SE, flips, per-beat sums, Spearman, additivity) here and in the summary.
Gates (every checkpoint; any failure stops): whole-test macro-F1 = RESULT; own-query / own-Z / zero-change-token forwards = plain forward
bitwise (with spikes and membranes); _keep_spk on = off bitwise; for the original AND every intervention forward (Codex BA P1-1): m, s,
q finite, s binary, s = H(m - theta) except within 1e-5 (1 + theta) of theta (counted), q = q_bn(m) recomputed (<= 1e-5 (1 + max|q|)),
kept separately for the original and the interventions; Z reconstruction <= 1e-4 (1 + max|Z|); decomposition of nc and N <= the same;
K / V and the queries before min(S) unchanged; mask isolation (R, N, rI, rIR, Hr, Hn: J channels bitwise q_J; C: I channels bitwise
q_I); non-rotatable rows: rI = N and rIR = R bitwise; empty mask -> q exactly; N / rI head-norm and rIR (vs ||R||) relative error <= 1e-5;
rI / rIR I-angle error <= 1e-4 degrees on the rotated rows; the rand draws = qint_eval.rotate's draws; model state unchanged; M: every
later spike, membrane, query, score and prediction change exactly 0; qa19 reproduction: the designated JSON fields (RESULT / weight /
config sha256, raw / nc / rand0-2 score and query blocks, raw / nc / nc_rel / nc_com prediction metrics, token changes, sigma, base norms,
the qa19 gate values) have the same type and value as the stored qa19 row (full run) or qint_eval.one_key on the same beats (smoke).
This is a conservative operating condition of this run, not a claim of bitwise reproduction of every forward; a failure stops and
withholds the reading (a tolerance change needs a separate amended registration).
usage (classification folder): python -I -B qint_eval_x0m.py --shard i --nshard n | --summarize | --preflight | --smoke [--nbeats 64]
"""
import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import sys
import tempfile
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qint_eval as Q  # noqa: E402  (qa19; imported read-only, its behaviour is not changed)

CE, C = Q.CE, Q.C
DEV = Q.DEV
OUTD = os.path.join(C.RES, 'flif-v1-mitbih-x0m')
JOINTD = os.path.join(HERE, 'log', 'flif-v1-mitbih-x0m', 'joint')      # local (per-beat arrays; sha256 kept in the rows)
REG_TAG = 'exp/nsmt-flif-neo-20261223-qa24-prereg'                     # the pre-registration commit (31639178c)
# fix1 (2026-12-23, after the registered run died with a segfault in numpy's MKL dsyrk inside np.corrcoef, before any row was written):
# the code runs at the correction tag, and REG_TAG..FIX_TAG may differ only in the fixed files (+ the two text records).
FIX_TAG = 'exp/nsmt-flif-neo-20261223-qa24-fix1'
_CL = 'NSMT/nsmt_flif_v1/classification/'
FIX_FILES = frozenset(_CL + x for x in ('qint_eval_x0m.py', 'test_qint_eval_x0m.py', 'scripts/qa24_x0m_run.sh', 'scripts/check_qa24_driver.sh'))
FIX_DOCS = frozenset(('docs/MODI_PROJECT_LOG.md', 'NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md'))
QA19_DIR = os.path.join(C.RES, 'flif-v1-mitbih-qint')
QA19_FILES = {  # sha256 of the committed qa19 rows (tag exp/nsmt-flif-neo-20261217-qa19), checked before use
    'rows-shard0of4.jsonl': 'ccf5d3a67f52d1cc4545631db2ce82621e3e1b09353929734f80b597c945ec48',
    'rows-shard1of4.jsonl': 'e3460e5ed1b394af6b24e6e97d16a662266bc30e8c7d329408524e282169fd8b',
    'rows-shard2of4.jsonl': '3192d6d9de882c3431552da96c442a58807d5d6104fe8d2e8d7d1b5c0dc024fa',
    'rows-shard3of4.jsonl': '28b3747c08770f4472f1d2bac358bc6bce76d5d76397cbc5c08b6aea44488110'}
KEYS, SEEDS, SRC, NTOK, HEADS, DH, TH = Q.KEYS, Q.SEEDS, Q.SRC, Q.NTOK, Q.HEADS, Q.DH, Q.TH
FAM, PRIMARY, NRAND, RANDS = Q.FAM, Q.PRIMARY, Q.NRAND, Q.RANDS
FKS = tuple(Q.fk_of(*f) for f in FAM)
RI = tuple(f'rI{i}' for i in range(NRAND))
RIR = tuple(f'rIR{i}' for i in range(NRAND))
SC_X = ('raw', 'nc', 'R', 'N', 'C') + RI + RIR + ('rsubI', 'rsubJ')        # the 13 X0-M score conditions over all later rows (+ 2 natural)
SC_FULL = SC_X + RANDS                                                      # + qa19 rand0-2 (reproduction of the stored blocks only)
SC_NAT = ('Hr', 'Hn')                                                       # score blocks over the natural same-spike head rows only
SCOND = SC_FULL + SC_NAT
QCHG = SCOND                                                                # rows whose condition query differs from q (mask block)
BEATC = ('nc', 'R', 'N', 'C')                                               # per-beat score quantities
BEAT_INT = ('cen_n', 'rev', 'pairs', 'top1_n', 'top1_ch')
PQ = ('raw', 'nc', 'R', 'N', 'C') + RI + RIR + ('Hr', 'Hn', 'rsubI', 'rsubJ')   # the 15 query-injection prediction conditions
DCOND = ('nc_rel', 'nc_com', 'N_rel', 'N_com')                              # the 4 Z-injection prediction conditions
PCOND = ('raw', 'nc', 'nc_rel', 'nc_com', 'R', 'N', 'C', 'N_rel', 'N_com') + RI + RIR + ('Hr', 'Hn', 'rsubI', 'rsubJ')   # 19
assert len(SC_X) == 13 and len(SC_X + ('Hr', 'Hn')) == 15 and len(PQ) == 15 and len(PCOND) == 19 and set(PCOND) == set(PQ) | set(DCOND)
REF = {'N': RI, 'R': RIR}
QA19_P = ('raw', 'nc', 'nc_rel', 'nc_com')
QA19_QS = ('raw', 'nc') + RANDS
EPS = 1e-12
TOL_NORM, TOL_ANG = Q.TOL_NORM, Q.TOL_ANG
TOL_THETA = 1e-5
TOL_DM = 1e-5            # float32 means / SE of pmetrics vs the float64 recomputation (scale-relative)
TOL_REL = 1e-9           # float64 recomputations
NPAIR = NTOK * (NTOK - 1) // 2
MKEYS = {'head_rows', 'ch', 'nJ', 'nat', 'nat_chg', 'I_empty', 'I_same', 'I_zero', 'I_one', 'noorth', 'noorth_union', 'rsubI_keep',
         'rsubJ_keep', 'chI_chg', 'chJ_chg', 'dqI_sum', 'dqJ_sum', 'angI_sum', 'angI_n', 'angJ_sum', 'angJ_n', 'qchg'}
GKEYS = {'base_metric_dev', 'given', 'sham_tok', 'sham_z', 'keep_spk_same', 'neo_finite', 'q_from_memd_maxabs', 'q_max', 'spk_binary',
         'spk_mem_near', 'spk_mem_far', 'int_n_checked', 'int_q_from_memd_maxabs', 'int_q_max', 'int_spk_binary', 'int_spk_mem_near',
         'int_spk_mem_far', 'z_recon_maxabs', 'z_max', 'decomp_maxabs', 'decomp_N_maxabs', 'nc_norm_relerr_max', 'rand_norm_relerr_max',
         'rand_ang_err_max_deg', 'rot_draw_same', 'N_norm_relerr_max', 'rI_norm_relerr_max', 'rI_ang_err_max_deg', 'rIR_norm_relerr_max',
         'rIR_ang_err_max_deg', 'mask_iso', 'fallback_same', 'empty_mask', 'state_same', 'n_test_all', 'n_fit', 'qa19_repro'}
GINT = ('n_test_all', 'n_fit', 'spk_mem_near', 'spk_mem_far', 'int_n_checked', 'int_spk_mem_near', 'int_spk_mem_far')
GZERO = ('given', 'sham_tok', 'sham_z', 'keep_spk_same', 'neo_finite', 'spk_binary', 'int_spk_binary', 'spk_mem_far', 'int_spk_mem_far',
         'rot_draw_same', 'mask_iso', 'fallback_same', 'empty_mask', 'state_same', 'qa19_repro')
ROWKEYS = {'key', 'suite', 'cond', 'ckpt_sha', 'result_sha256', 'model_sha256', 'config_sha256', 'eval_sha', 'backend', 'env', 'n',
           'ti_sha256', 'sigma', 'theta', 'gates', 'base', 'fam', 'pair', 'nat_beats', 'joint', 'joint_npz', 'time_s'}
SRCKEYS = {'S', 'r', 'tok_change', 'pos', 'P', 'pair', 'flips', 'nat_beats', 'natchg_beats'}
ENVKEYS = {'gpu', 'cuda', 'torch', 'cudnn', 'numpy', 'python'}
JPAIRS = (  # (name, x, y): Spearman over the beat x source observations of one family, report only
    ('nc_cen_absdm', 'nc:cen', 'nc:absdm'), ('nc_rev_absdm', 'nc:revrate', 'nc:absdm'),
    ('nc_zrel_absdm_rel', 'nc:zrel', 'nc_rel:absdm'), ('nc_zcom_absdm_com', 'nc:zcom', 'nc_com:absdm'), ('nc_zrel_zcom', 'nc:zrel', 'nc:zcom'),
    ('nc_dmrel_dmcom', 'nc_rel:dm', 'nc_com:dm'),
    ('N_cen_absdm', 'N:cen', 'N:absdm'), ('N_rev_absdm', 'N:revrate', 'N:absdm'),
    ('N_zrel_absdm_rel', 'N:zrel', 'N_rel:absdm'), ('N_zcom_absdm_com', 'N:zcom', 'N_com:absdm'), ('N_zrel_zcom', 'N:zrel', 'N:zcom'),
    ('N_dmrel_dmcom', 'N_rel:dm', 'N_com:dm'),
    ('R_cen_absdm', 'R:cen', 'R:absdm'), ('R_rev_absdm', 'R:revrate', 'R:absdm'), ('C_cen_absdm', 'C:cen', 'C:absdm'),
    ('dqJ_absdmC', 'dqJ', 'C:absdm'), ('dqI_absdmR', 'dqI', 'R:absdm'))
# per (family, source) npz arrays [n]: counts int64, flips int8, continuous float64
NPZ_PER = tuple([f'{c}:{x}' for c in BEATC for x in ('cen_sum',) + BEAT_INT] + [f'{c}:{x}' for c in ('nc', 'N') for x in ('zrel', 'zcom')]
                + ['dqI', 'dqJ', 'z0', 'nJ', 'nat'] + [f'{c}:{x}' for c in PCOND for x in ('dm', 'flip')])
SMOKE_KEYS = (('F', 0, 42), ('M', 1, 42))
stop = Q.stop


def npz_dtype(nm):
    if nm.endswith(':flip'):
        return np.dtype(np.int8)
    if nm in ('nJ', 'nat') or nm.split(':')[-1] in BEAT_INT:
        return np.dtype(np.int64)
    return np.dtype(np.float64)


def npz_names():
    return {f'{fk}|{k}|{nm}' for fk in FKS for k in SRC for nm in NPZ_PER} | {'ti'}


# ---------------------------------------------------------------------------------------------------------- provenance
def reg_sha():
    """short (9) commit of the pre-registration tag, or None"""
    return Q.git('rev-parse', '--short=9', f'{REG_TAG}^{{commit}}')


def fix_sha():
    """short (9) commit of the correction tag (the code that runs and writes eval_sha), or None"""
    return Q.git('rev-parse', '--short=9', f'{FIX_TAG}^{{commit}}')


def fix_diff_bad(changed):
    """REG_TAG..FIX_TAG paths (repository-root relative) that break the correction rule: every changed path is a fixed file or one of
    the two text records, and every fixed file changed. Returns the offending paths (empty = OK)."""
    ch = set(changed)
    return sorted(ch - FIX_FILES - FIX_DOCS) + sorted(FIX_FILES - ch)


def require_registered():
    """the running code = the correction tag's commit (fix1), whose difference from the pre-registration tag is only the fixed files
    (+ the two text records; git diff without a pathspec lists repository-root paths from any folder); no uncommitted / untracked .py /
    .sh below the classification folder (qint_eval.dirty_code stops if git status itself fails). Returns the correction commit."""
    rs, fs = reg_sha(), fix_sha()
    if rs is None:
        stop(f'registration tag {REG_TAG} not found')
    if fs is None or C.EVAL_SHA != fs:
        stop(f'evaluation commit {C.EVAL_SHA} is not the correction tag {FIX_TAG} ({fs})')
    out = Q.git('diff', '--name-only', '--no-renames', f'{REG_TAG}^{{commit}}', f'{FIX_TAG}^{{commit}}')
    if out is None:
        stop('git diff between the registration and the correction tags failed')
    bad = fix_diff_bad([x for x in out.splitlines() if x.strip()])
    if bad:
        stop(f'{REG_TAG}..{FIX_TAG} differs outside the fixed files or misses one: {bad[:8]}')
    bad = Q.dirty_code()
    if bad:
        stop(f'uncommitted code: {bad[:5]}')
    return fs


def env_now():
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'
    return dict(gpu=gpu, cuda=str(torch.version.cuda), torch=torch.__version__, cudnn=str(torch.backends.cudnn.version()),
                numpy=np.__version__, python=platform.python_version())


def ti_sha(ti):
    return hashlib.sha256(np.asarray(ti, dtype='<i8').tobytes()).hexdigest()


_QA19 = {}


def qa19_rows():
    """the 20 committed qa19 rows (strict JSON, file hashes fixed above)"""
    if not _QA19:
        for f, want in QA19_FILES.items():
            p = os.path.join(QA19_DIR, f)
            if Q.file_sha(p) != want:
                stop(f'qa19 rows {f}: sha256 differs from the registered value')
            for ln in open(p):
                if ln.strip():
                    r = Q.loads_strict(ln)
                    k = tuple(r['key'])
                    if k in _QA19:
                        stop(f'qa19 rows: duplicate {k}')
                    _QA19[k] = r
        if sorted(_QA19) != sorted(KEYS):
            stop(f'qa19 rows: keys {sorted(_QA19)}')
    return _QA19


# --------------------------------------------------------------------------------------------------- capture of s and m
class NeoCap(Q.NeoTok):
    """qint_eval.NeoTok (changed Neocortex input tokens when ctx['tok'] is set) that also captures, when `want` is set, the
    Neocortex output m = memd and the last-layer soma spikes s (time_block._keep_spk, store only), both as [B, N, D]."""
    def __init__(self, body):
        super().__init__(body)
        self.want, self.mem, self.spk, self.ncall = False, [], [], 0

    def __enter__(self):
        b = self.body
        tb = b.time_block
        self._had = '_keep_spk' in tb.__dict__
        self._keep0 = tb.__dict__.get('_keep_spk')
        if getattr(tb, '_keep_spk', False):
            stop('time_block._keep_spk already set (distillation model?)')
        tb._keep_spk = True
        orig = type(b).neo_forward.__get__(b)

        def nf(neo_in, org_seq=None):
            t = self.ctx.get('tok')
            if t is not None:
                if t.shape != neo_in.shape:
                    stop(f'tokens {tuple(t.shape)} vs {tuple(neo_in.shape)}')
                neo_in = t
            tb._last_spk = None
            e, o = orig(neo_in, org_seq)
            s = tb._last_spk
            tb._last_spk = None
            self.ncall += 1
            if self.want:
                if s is None or s.shape != o.shape:
                    stop(f'last-layer spikes {None if s is None else tuple(s.shape)} vs memd {tuple(o.shape)}')
                self.mem.append(o[:, :, 0].transpose(0, 1).detach().clone())
                self.spk.append(s[:, :, 0].transpose(0, 1).detach().clone())
            return e, o
        b.neo_forward = nf
        return self

    def __exit__(self, *exc):
        b = self.body
        b.__dict__.pop('neo_forward', None)
        tb = b.time_block
        tb._last_spk = None
        if self._had:
            tb._keep_spk = self._keep0
        else:
            tb.__dict__.pop('_keep_spk', None)
        return False


def fwd(m, body, hk, nc_, X, D=None, give=None, givez=None, want=(), neo=False):
    """qint_eval.forward through NeoCap; neo: also 'mem' and 'spk' [n, N, D] (float32, DEV)."""
    nc_.want, nc_.mem, nc_.spk = bool(neo), [], []
    n0 = nc_.ncall
    z, cap = Q.forward(m, body, hk, nc_, X, D=D, give=give, givez=givez, want=want)
    nb = (len(X) + C.BATCH['mb'] - 1) // C.BATCH['mb']
    if nc_.ncall - n0 != nb:
        stop(f'{nc_.ncall - n0} Neocortex calls for {nb} batches')
    if neo:
        cap['mem'], cap['spk'] = torch.cat(nc_.mem, 0), torch.cat(nc_.spk, 0)
    nc_.want, nc_.mem, nc_.spk = False, [], []
    return z, cap


def soma_of(body):
    """theta of the last Neocortex layer's population neuron, with the checks the pre-reset readout relies on"""
    lif = body.time_block.Mem[-1].lif
    nr = getattr(lif, 'neuron', None)
    if nr is None or not getattr(nr, 'has_soma', False) or nr.soma.reset_mode != 'subtract':
        stop('last Neocortex layer: not a population neuron with a subtractive soma')
    th = nr.soma.threshold
    if not (isinstance(th, float) and th > 0):
        stop(f'soma threshold {th!r}')
    return th


def check_neo(Mm, Ss, Qq, bn, theta):
    """spike / membrane / query consistency of one captured forward (Codex BA P1-1): finiteness of m, s, q; binary s; s = H(m - theta)
    (mismatches within TOL_THETA (1 + theta) of theta = 'near', others 'far'); q = q_bn(m) with the eval BatchNorm affine in float64.
    bn: an object with running_mean, running_var, eps, weight, bias. Returns the counts and errors (no stop)."""
    fin = bool(torch.isfinite(Mm).all() and torch.isfinite(Ss).all() and torch.isfinite(Qq).all())
    binary = bool(((Ss == 0) | (Ss == 1)).all())
    mism = Ss != (Mm >= theta).to(Ss.dtype)
    near = (Mm.double() - theta).abs() <= TOL_THETA * (1 + theta)
    w_, b_ = bn.weight.detach().double(), bn.bias.detach().double()
    qrec = (Mm.double() - bn.running_mean.double()) / torch.sqrt(bn.running_var.double() + bn.eps) * w_ + b_
    err = float((qrec - Qq.double()).abs().max())
    return dict(finite=fin, binary=binary, near=int((mism & near).sum()), far=int((mism & ~near).sum()), q_err=err,
                q_max=float(Qq.abs().max()))


def neo_ok(st):
    return st['finite'] and st['binary'] and st['far'] == 0 and st['q_err'] <= 1e-5 * (1 + st['q_max'])


# ---------------------------------------------------------------------------------------------------- query conditions
def masks(s, s2):
    """I = unchanged spike, J = changed spike [n, H, dh] (bool); nat [n, H]: the whole head keeps its spikes."""
    I = s == s2
    return I, ~I, I.all(-1)


def mix(I, a, b):
    """a on I, b elsewhere (exact values)"""
    return torch.where(I, a, b)


def sub_norm(x, I):
    return (x * I).norm(dim=-1, keepdim=True)


def classify(q, q2, I):
    """rows [n, H, 1] that N / rI / rIR cannot treat, from the inputs only: I empty, q'_I == q_I (bitwise), a zero-size subvector
    (||q_I|| or ||q'_I|| <= 1e-12; 'zero'). Disjoint."""
    empty = ~I.any(-1, keepdim=True)
    same = ((q2 == q) | ~I).all(-1, keepdim=True) & ~empty
    zero = ((sub_norm(q, I) <= EPS) | (sub_norm(q2, I) <= EPS)) & ~empty & ~same
    return dict(empty=empty, same=same, zero=zero)


def norm_inside(q, q2, I):
    """N: q_I = q'_I ||q_I|| / ||q'_I||, q_J = q_J; empty / same / zero rows keep q. Returns (query, classes)."""
    cls = classify(q, q2, I)
    n1, n2 = sub_norm(q, I), sub_norm(q2, I)
    out = torch.where(I, q2 * (n1 / n2), q)
    return torch.where(cls['empty'] | cls['same'] | cls['zero'], q, out), cls


def rotate_full(q, q2, u):
    """qint_eval.rotate with the draw u given (same arithmetic; checked bitwise against qint_eval.rotate)"""
    n1 = q.norm(dim=-1, keepdim=True)
    qh = q / n1
    th = Q.angle_rad(q, q2)[..., None]
    u = u - (u * qh).sum(-1, keepdim=True) * qh
    u = u / u.norm(dim=-1, keepdim=True)
    out = n1 * (torch.cos(th) * qh + torch.sin(th) * u)
    same = (q2 == q).all(-1, keepdim=True)
    return torch.where(same, q, out)


def rotate_inside(q, q2, I, u, size, fb):
    """rI (size 'q': ||q_I||) / rIR (size 'q2': ||q'_I||): q_I = size (cos th_I q^_I + sin th_I u^_I) with th_I = angle(q_I, q'_I) and
    u^_I = the draw u restricted to I, orthogonal to q_I there, unit; q_J = q_J. Rows that cannot be rotated are decided from the
    inputs (classify + no orthogonal direction inside I) and take fb (the N value for rI, the R value for rIR; Codex BA P2-1).
    Returns (query, noorth [n, H, 1])."""
    cls = classify(q, q2, I)
    bad = cls['empty'] | cls['same'] | cls['zero']
    qI, q2I = q * I, q2 * I
    n1 = qI.norm(dim=-1, keepdim=True)
    qh = qI / n1
    th = Q.angle_rad(qI, q2I)[..., None]
    uI = u * I
    uI = uI - (uI * qh).sum(-1, keepdim=True) * qh
    un = uI.norm(dim=-1, keepdim=True)
    noorth = (un <= EPS) & ~bad
    uI = uI / un
    sz = n1 if size == 'q' else q2I.norm(dim=-1, keepdim=True)
    out = torch.where(I, sz * (torch.cos(th) * qh + torch.sin(th) * uI), q)
    return torch.where(bad | noorth, fb, out), noorth


def rot_check(q, I, x, y, qN, qR, rot, angI):
    """the rI / rIR gate values of one draw: head-norm relative errors (rI vs ||q|| on every row, rIR vs ||R|| on rows with ||R|| > 0),
    I-angle errors on the rows decided rotatable from the inputs (a rotation that wrongly returned q there shows the full I-angle as
    error), and whether the non-rotatable rows equal N / R bitwise."""
    n1, nR = q.norm(dim=-1), qR.norm(dim=-1)
    okR = nR > EPS
    e = dict(rI_norm=float((x.norm(dim=-1) / n1 - 1).abs().max()),
             rIR_norm=float((y.norm(dim=-1) / nR - 1)[okR].abs().max()) if bool(okR.any()) else 0.,
             rI_ang=0., rIR_ang=0., fb_ok=bool(torch.equal(x[~rot], qN[~rot]) and torch.equal(y[~rot], qR[~rot])))
    if bool(rot.any()):
        e['rI_ang'] = float((Q.angle_deg(q * I, x * I) - angI)[rot].abs().max())
        e['rIR_ang'] = float((Q.angle_deg(q * I, y * I) - angI)[rot].abs().max())
    return e


def rsub(q, q2, cnt, target, gen):
    """report only: per row a uniform random channel subset of size cnt [n, H]; the history change (q' - q) on it rescaled to the norm
    target [n, H, 1]; rows with cnt 0, target <= 1e-12 or a zero change on the subset keep q. Returns (query, kept rows)."""
    key = torch.rand(q.shape, generator=gen, dtype=torch.float64).to(q.device)
    rank = key.argsort(-1).argsort(-1)
    sel = rank < cnt[..., None]
    d = (q2 - q) * sel
    dn = d.norm(dim=-1, keepdim=True)
    keep = (cnt[..., None] == 0) | (target <= EPS) | (dn <= EPS)
    out = torch.where(sel, q + d * (target / dn), q)
    return torch.where(keep, q, out), int(keep.sum())


def gen_x(key, fk, k, what):
    h = hashlib.sha256(f'x0m|{tuple(key)}|{fk}|{k}|{what}'.encode()).hexdigest()
    return torch.Generator().manual_seed(int(h[:15], 16))


def sub_angle(q, q2, I):
    """angle (degrees) between q_I and q'_I per row and the rows where it is defined (both sub-norms > 1e-12; Codex BA P1-2)"""
    ok = ((sub_norm(q, I) > EPS) & (sub_norm(q2, I) > EPS))[..., 0]
    return Q.angle_deg(q * I, q2 * I), ok


def mask_block(q, q2, I, J, nat, cls, noo, kI, kJ, cq):
    """the per-position mask statistics: spike changes, natural rows (and those whose query changed), degenerate rows by cause,
    no-orthogonal rows per draw and their union, the actual channel / row changes per subset and condition, the sub-vector sizes and
    angles of the change (angles only where both sub-norms are > 1e-12)."""
    dqv = q2 - q
    chg = q2 != q
    angI, okI = sub_angle(q, q2, I)
    angJ, okJ = sub_angle(q, q2, J)
    bad = cls['empty'] | cls['same'] | cls['zero']
    return dict(head_rows=int(nat.numel()), ch=int(I.numel()), nJ=int(J.sum()), nat=int(nat.sum()), nat_chg=int((nat & chg.any(-1)).sum()),
                I_empty=int(cls['empty'].sum()), I_same=int(cls['same'].sum()), I_zero=int(cls['zero'].sum()),
                I_one=int(((I.sum(-1, keepdim=True) == 1) & ~bad).sum()), noorth=[int(x.sum()) for x in noo],
                noorth_union=int(torch.stack(noo).any(0).sum()), rsubI_keep=kI, rsubJ_keep=kJ, chI_chg=int((chg & I).sum()),
                chJ_chg=int((chg & J).sum()), dqI_sum=float(sub_norm(dqv, I).sum()), dqJ_sum=float(sub_norm(dqv, J).sum()),
                angI_sum=float(angI[okI].sum()), angI_n=int(okI.sum()), angJ_sum=float(angJ[okJ].sum()), angJ_n=int(okJ.sum()),
                qchg={c: int((x != q).any(-1).sum()) for c, x in cq.items()})


# ------------------------------------------------------------------------------------------------------- per-beat metrics
def score_beat(q, qc, K, Bt, gamma, tol=Q.TOL):
    """per-beat sums [n] of qint_eval.score_block's centred change, reversals, pairs and top-1 quantities (same definitions; their
    totals are checked against score_block)."""
    s, s2 = Q.scores(q, K, Bt, gamma), Q.scores(qc, K, Bt, gamma)
    c, c2 = s - s.mean(-1, keepdim=True), s2 - s2.mean(-1, keepdim=True)
    cn = c.norm(dim=-1)
    ok = cn > 1e-9
    cen = torch.where(ok, (c2 - c).norm(dim=-1) / torch.where(ok, cn, torch.ones_like(cn)), torch.zeros_like(cn))
    N = s.shape[-1]
    iu = torch.triu_indices(N, N, 1, device=s.device)
    d, d2 = s[..., iu[0]] - s[..., iu[1]], s2[..., iu[0]] - s2[..., iu[1]]
    sm, sm2 = 1 + s.abs().amax(-1, keepdim=True), 1 + s2.abs().amax(-1, keepdim=True)
    tie = d.abs() <= tol * sm
    newtie = (~tie) & (d2.abs() <= tol * sm2)
    rev = (~tie) & (~newtie) & (d * d2 < 0)
    top = s.topk(2, dim=-1)
    uniq = (top.values[..., 0] - top.values[..., 1]) > tol * sm[..., 0]
    j = top.indices[..., :1]
    s2j = s2.gather(-1, j)[..., 0]
    oth = s2.scatter(-1, j, -math.inf)
    still = s2j > oth.amax(-1) + tol * sm2[..., 0]
    red = lambda x: x.sum(dim=(0, 2))           # noqa: E731  steps and heads -> [n]
    return dict(cen_sum=red(cen), cen_n=red(ok.long()), rev=red(rev.sum(-1)), pairs=red((~tie).sum(-1)), top1_n=red(uniq.long()),
                top1_ch=red((uniq & ~still).long()))


def nat_rows(nat, q, qc, Kh, Vh, Bt):
    """the natural rows as a [m, 1, ...] layout: q, qc [m, 1, dh], K / V [T, m, 1, N, dh], bias [m, 1, N]"""
    b, h = torch.nonzero(nat, as_tuple=True)
    return q[b, h][:, None], qc[b, h][:, None], Kh[:, b, h][:, :, None], Vh[:, b, h][:, :, None], Bt[h][:, None]


def rank_avg(x):
    o = np.argsort(x, kind='mergesort')
    xs = x[o]
    r = np.empty(len(x), dtype=np.float64)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[o[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return r


def spearman(a, b, ok=None):
    """Spearman rho with average ranks over the observations ok (those with a valid denominator; Codex BA P2-4). A non-finite value
    among them stops. Undefined (fewer than 3 observations or a constant side): rho 'NA', defined False. n = observations used,
    n_excl = observations left out for an invalid denominator."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    ok = np.ones(len(a), dtype=bool) if ok is None else np.asarray(ok, dtype=bool)
    a, b = a[ok], b[ok]
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        stop('Spearman: unexpected non-finite value')
    out = dict(rho='NA', n=int(len(a)), n_excl=int((~ok).sum()), defined=False)
    if len(a) < 3:
        return out
    ra, rb = rank_avg(a), rank_avg(b)
    if ra.std() == 0 or rb.std() == 0:
        return out
    out.update(rho=pearson_sums(ra, rb), defined=True)
    return out


def pearson_sums(x, y):
    """Pearson correlation from elementwise products and numpy's own (pairwise) sums, clipped to [-1, 1] like np.corrcoef; the same
    quantity as np.corrcoef(x, y)[0, 1] up to rounding. fix1: no BLAS call -- np.corrcoef -> np.cov -> dot(X, X.T) -> MKL's threaded
    cblas_dsyrk called a null function pointer (segfault) in the shard process after the GPU forwards (4,096 beats, 28,672
    observations); a 64-beat smoke (448 observations) and fresh processes did not."""
    dx, dy = x - x.mean(), y - y.mean()
    sxy, sxx, syy = float(np.sum(dx * dy)), float(np.sum(dx * dx)), float(np.sum(dy * dy))
    return max(-1., min(1., sxy / math.sqrt(sxx * syy)))


def additivity(full, rel, com):
    """rms(full - rel - com) / rms(full); 'NA' (defined False) when rms(full) = 0"""
    den = float(np.sqrt(np.mean(full ** 2)))
    res = float(np.sqrt(np.mean((full - rel - com) ** 2)))
    return dict(rms_full=den, rms_resid=res, ratio=res / den if den > 0 else 'NA', defined=bool(den > 0))


def flips_of(z0, zc):
    return [int(i) for i in torch.nonzero(zc.argmax(1) != z0.argmax(1)).flatten()]


# ------------------------------------------------------------------------------------------------------- qa19 reproduction
def repro_diff(mine, ref, path='', out=None):
    """paths where two JSON-like values differ (exact comparison of type and value)"""
    out = [] if out is None else out
    if isinstance(ref, dict):
        if not isinstance(mine, dict) or set(mine) != set(ref):
            out.append(f'{path}: keys')
            return out
        for k in ref:
            repro_diff(mine[k], ref[k], f'{path}.{k}', out)
    elif isinstance(ref, list):
        if not isinstance(mine, list) or len(mine) != len(ref):
            out.append(f'{path}: list')
            return out
        for i, (x, y) in enumerate(zip(mine, ref)):
            repro_diff(x, y, f'{path}[{i}]', out)
    elif type(mine) is not type(ref) or mine != ref:
        out.append(f'{path}: {mine!r} != {ref!r}')
    return out


QA19_GATES = ('base_metric_dev', 'z_recon_maxabs', 'z_max', 'decomp_maxabs', 'nc_norm_relerr_max', 'rand_norm_relerr_max',
              'rand_ang_err_max_deg', 'n_test_all', 'n_fit')


def qa19_view(row):
    """the designated fields that must be identical (type and value) between an X0-M row and the qa19 row of the same key and beats"""
    g = row['gates']
    fam = {}
    for fk, rows in row['fam'].items():
        fam[fk] = {ks: dict(tok_change=rr['tok_change'], P={c: rr['P'][c] for c in QA19_P},
                            pos={ts: dict(lag=p['lag'], q={c: p['q'][c] for c in QA19_QS}, s={c: p['s'][c] for c in QA19_QS})
                                 for ts, p in rr['pos'].items()}) for ks, rr in rows.items()}
    return dict(key=row['key'], suite=row['suite'], cond=row['cond'], ckpt_sha=row['ckpt_sha'], result_sha256=row['result_sha256'],
                model_sha256=row['model_sha256'], config_sha256=row['config_sha256'], n=row['n'], sigma=row['sigma'],
                q_norm=row['base']['q_norm'], gates={k: g[k] for k in QA19_GATES}, fam=fam)


def diff_report(key, dif):
    """on a qa19 mismatch: the kind and range of the differences (printed to the shard log), then stop"""
    print(f'qa19 reproduction differs for {key}: {len(dif)} places', flush=True)
    for d in dif[:200]:
        print('  ' + d, flush=True)
    stop(f'{key}: qa19 reproduction differs at {len(dif)} places, e.g. {dif[:3]} (reading withheld)')


# ------------------------------------------------------------------------------------------------------------------ one
def subset(n, nbeats=None):
    ti = torch.as_tensor(np.unique(np.linspace(0, n - 1, min(C.NTEST_MB, n)).round().astype(int)))
    if nbeats is not None:
        ti = torch.as_tensor(np.unique(np.linspace(0, n - 1, nbeats).round().astype(int)))
    return ti


def npz_path(key):
    mdl, pe, seed = key
    return os.path.join(JOINTD, f'{mdl}{pe}_seed{seed}.npz')


def npz_read(p):
    with np.load(p, allow_pickle=False) as z:
        return {nm: z[nm] for nm in z.files}


def nested(F):
    return {(fk, k): {nm: F[f'{fk}|{k}|{nm}'] for nm in NPZ_PER} for fk in FKS for k in SRC}


@torch.no_grad()
def one_key(key, nbeats=None, reg=None):
    """the X0-M row of one checkpoint. nbeats: smoke subset (evenly spaced beats); reg: the registered evaluation commit (None in
    smoke)."""
    t0 = time.time()
    mdl, pe, seed = key
    suite, line, d = Q.result_row(mdl, pe, seed)
    ck, cf = Q.ckpt_files(d)
    m, body, a, ssa = Q.build(mdl, pe, seed, d)
    theta = soma_of(body)
    st0 = Q.state_hash(m)
    X, Y = C.test_arrays('mb', m, a)
    if len(X) != Q.NTEST_ALL:
        stop(f'{key}: {len(X)} test beats')
    f1, _ = C.evaluate('mb', m, body, a, X, Y)
    bdev = abs(f1 - float(d['f1']))
    if bdev > 1e-6:
        stop(f'{key}: whole-test macro-F1 {f1} != RESULT {d["f1"]}')
    n = len(X)
    ti = subset(n, nbeats)
    Xt, Yt = X[ti], Y[ti]
    nt_ = len(Xt)
    Xfit = C.train_sample('mb', a, C.NFIT_MB)
    sigma = float(Xfit.std())
    if len(Xfit) != C.NFIT_MB or not (math.isfinite(sigma) and sigma > 0):
        stop(f'{key}: fit sample {len(Xfit)} sigma {sigma}')
    gamma = float(ssa.scale)
    row = dict(key=[mdl, pe, seed], suite=suite, cond=Q.COND[mdl], ckpt_sha=d['sha'], result_sha256=hashlib.sha256(line.encode()).hexdigest(),
               model_sha256=Q.file_sha(ck), config_sha256=Q.file_sha(cf), eval_sha=C.EVAL_SHA, backend=Q.BACKEND, env=env_now(), n=nt_,
               ti_sha256=ti_sha(ti.numpy()), sigma=sigma, theta=theta, gates=dict(base_metric_dev=bdev, n_test_all=n, n_fit=len(Xfit)),
               fam={}, pair={}, nat_beats={}, joint={}, joint_npz=dict(path='', sha256=''))
    G = row['gates']
    E = {k: 0. for k in ('decomp_maxabs', 'decomp_N_maxabs', 'nc_norm_relerr_max', 'rand_norm_relerr_max', 'rand_ang_err_max_deg',
                         'N_norm_relerr_max', 'rI_norm_relerr_max', 'rI_ang_err_max_deg', 'rIR_norm_relerr_max', 'rIR_ang_err_max_deg')}
    IG = dict(int_n_checked=0, int_q_from_memd_maxabs=0., int_q_max=0., int_spk_mem_near=0, int_spk_mem_far=0)
    arrays = {}
    with Q.Hooks(ssa) as hk:
        # plain forward (keep_spk off), then the capture forward (keep_spk on): bitwise equal
        with Q.NeoTok(body) as nt0:
            zp, capp = Q.forward(m, body, hk, nt0, Xt, want=('q', 'k', 'v', 'z'))
        with NeoCap(body) as nc_:
            z0, cap = fwd(m, body, hk, nc_, Xt, want=('q', 'k', 'v', 'z'), neo=True)
            if not (torch.equal(zp, z0) and all(torch.equal(capp[x], cap[x]) for x in ('q', 'k', 'v', 'z'))):
                stop(f'{key}: forward with _keep_spk differs from the plain forward')
            del capp, zp
            G['keep_spk_same'] = 0.0
            Q_, K, V, Zc, Mo, So = cap['q'], cap['k'], cap['v'], cap['z'], cap['mem'], cap['spk']
            del cap
            if (Q_.shape != (nt_, NTOK, 384) or K.shape != (TH, nt_, NTOK, 384) or V.shape != K.shape or Zc.shape != K.shape
                    or Mo.shape != Q_.shape or So.shape != Q_.shape or not bool(((K == 0) | (K == 1)).all())
                    or not bool(((V == 0) | (V == 1)).all())):
                stop(f'{key}: captured shapes / non-binary K, V')
            st = check_neo(Mo, So, Q_, ssa.q_bn, theta)
            if not neo_ok(st):
                stop(f'{key}: original forward spike / membrane / query check {st}')
            G.update(neo_finite=0.0, spk_binary=0.0, spk_mem_near=st['near'], spk_mem_far=st['far'], q_from_memd_maxabs=st['q_err'],
                     q_max=st['q_max'])
            zg, _ = fwd(m, body, hk, nc_, Xt, give=Q_)
            if not torch.equal(zg, z0):
                stop(f'{key}: given own queries != plain forward')
            zt, capt = fwd(m, body, hk, nc_, Xt, D=torch.zeros_like(Xt), want=('q', 'k', 'v'), neo=True)
            if not (torch.equal(zt, z0) and all(torch.equal(capt[x], y) for x, y in (('q', Q_), ('k', K), ('v', V), ('mem', Mo), ('spk', So)))):
                stop(f'{key}: zero-change token path != plain forward')
            del capt
            zz, _ = fwd(m, body, hk, nc_, Xt, givez=Zc)
            if not torch.equal(zz, z0):
                stop(f'{key}: given own Z != plain forward')
            G.update(given=0.0, sham_tok=0.0, sham_z=0.0)
            Bq = Q.bias_rows(ssa, pe, NTOK)
            Kh = Q.heads(K.double()).permute(0, 1, 3, 2, 4).contiguous()           # [T, n, H, N, dh]
            Vh = Q.heads(V.double()).permute(0, 1, 3, 2, 4).contiguous()
            Qh = Q.heads(Q_.double())                                              # [n, N, H, dh]
            Sh = Q.heads(So.double())
            S_ = gamma * torch.einsum('bihd,tbhjd->tbhij', Qh, Kh) + Bq.permute(1, 0, 2)[None, None]
            Zr = torch.einsum('tbhij,tbhjd->tbihd', S_, Vh).reshape(TH, nt_, NTOK, 384)
            zmax = float(Zc.abs().max())
            zerr = float((Zr - Zc.double()).abs().max())
            del S_, Zr
            G.update(z_recon_maxabs=zerr, z_max=zmax)
            if zerr > 1e-4 * (1 + zmax):
                stop(f'{key}: Z reconstruction error {zerr}')
            row['base'] = dict(q_norm=[float(Qh[:, t].norm(dim=-1).mean()) for t in range(NTOK)])
            # empty mask: every construction returns q exactly; the forward with those queries = the plain forward
            Ie = torch.zeros_like(Qh[:, 0], dtype=torch.bool)
            qe_ok = True
            for t in range(1, NTOK):
                q_, q2_ = Qh[:, t], Qh[:, t] * 1.01
                g_ = torch.Generator().manual_seed(0)
                u_ = torch.randn(q_.shape, generator=g_, dtype=torch.float64).to(q_.device)
                qNe, _ = norm_inside(q_, q2_, Ie)
                qRe = mix(Ie, q2_, q_)
                for qq in (qRe, qNe, rotate_inside(q_, q2_, Ie, u_, 'q', qNe)[0], rotate_inside(q_, q2_, Ie, u_, 'q2', qRe)[0]):
                    qe_ok = qe_ok and torch.equal(qq, q_)
            ze, _ = fwd(m, body, hk, nc_, Xt, give=Q.f32(Qh).reshape(nt_, NTOK, 384).float())
            if not (qe_ok and torch.equal(ze, z0)):
                stop(f'{key}: empty-mask identity')
            G['empty_mask'] = 0.0
            mg0 = CE.margin(z0, Yt.long())
            Z0later = {t: (Zc[:, :, t].double() ** 2).sum((0, 2)) for t in range(NTOK)}     # per beat, for the later-position norm
            iso, fbok = True, True
            for fam, amp in FAM:
                fk = Q.fk_of(fam, amp)
                rows = {}
                pacc = {c: torch.zeros(nt_, dtype=torch.float64) for c in ('N', 'R')}
                natf = {x: torch.zeros(nt_, dtype=torch.bool, device=DEV) for x in ('any', 'chg')}
                for k in SRC:
                    Dk = CE.intervene('mb', Xt, k, fam, amp, sigma, None)
                    S = [k - 1, k]
                    r = k
                    tch = Q.tok_mask(body, Xt, Dk, S)
                    _, cap2 = fwd(m, body, hk, nc_, Xt, D=Dk, want=('q', 'k', 'v'), neo=True)
                    Q2, S2, M2 = cap2['q'], cap2['spk'], cap2['mem']
                    st2 = check_neo(M2, S2, Q2, ssa.q_bn, theta)
                    if not neo_ok(st2):
                        stop(f'{key} {fk} k {k}: intervention forward spike / membrane / query check {st2}')
                    IG['int_n_checked'] += 1
                    IG['int_q_from_memd_maxabs'] = max(IG['int_q_from_memd_maxabs'], st2['q_err'])
                    IG['int_q_max'] = max(IG['int_q_max'], st2['q_max'])
                    IG['int_spk_mem_near'] += st2['near']
                    IG['int_spk_mem_far'] += st2['far']
                    if not (torch.equal(cap2['k'], K) and torch.equal(cap2['v'], V)):
                        stop(f'{key} {fk} k {k}: K / V changed')
                    if not torch.equal(Q2[:, :min(S)], Q_[:, :min(S)]):
                        stop(f'{key} {fk} k {k}: queries before the changed tokens differ')
                    if mdl == 'M' and not (torch.equal(Q2[:, r + 1:], Q_[:, r + 1:]) and torch.equal(S2[:, r + 1:], So[:, r + 1:])
                                           and torch.equal(M2[:, r + 1:], Mo[:, r + 1:])):
                        stop(f'{key} {fk} k {k}: memoryless model, later queries / spikes / membranes changed')
                    del cap2, M2
                    Q2h, S2h = Q.heads(Q2.double()), Q.heads(S2.double())
                    gens = [Q.gen_for(tuple(key), fk, k, i) for i in range(NRAND)]
                    gens_chk = [Q.gen_for(tuple(key), fk, k, i) for i in range(NRAND)]
                    gsub = {w: gen_x(key, fk, k, f'rsub{w}') for w in ('I', 'J')}
                    Qg = {c: Q_.clone() for c in PQ}
                    Zx = {c: Zc.clone() for c in DCOND}
                    dZ = {'nc': {}, 'N': {}}
                    pos = {}
                    bt = {c: dict(cen_sum=torch.zeros(nt_, dtype=torch.float64, device=DEV),
                                  **{x: torch.zeros(nt_, dtype=torch.long, device=DEV) for x in BEAT_INT}) for c in BEATC}
                    bz = {c: {x: torch.zeros(nt_, dtype=torch.float64, device=DEV) for x in ('zrel', 'zcom')} for c in ('nc', 'N')}
                    bq = dict(**{x: torch.zeros(nt_, dtype=torch.float64, device=DEV) for x in ('dqI', 'dqJ', 'z0')},
                              **{x: torch.zeros(nt_, dtype=torch.long, device=DEV) for x in ('nJ', 'nat')})
                    natb = {x: torch.zeros(nt_, dtype=torch.bool, device=DEV) for x in ('any', 'chg')}
                    for t in range(r + 1, NTOK):
                        q, q2 = Qh[:, t], Q2h[:, t]
                        I, J, nat = masks(Sh[:, t], S2h[:, t])
                        n1 = q.norm(dim=-1)
                        # qa19 conditions (same arithmetic): nc, rand draws (checked against qint_eval.rotate), raw
                        qn = Q.f32(Q.norm_control(q, q2))
                        E['nc_norm_relerr_max'] = max(E['nc_norm_relerr_max'], float((qn.norm(dim=-1) / n1 - 1).abs().max()))
                        us = [torch.randn(q.shape, generator=g, dtype=torch.float64).to(q.device) for g in gens]
                        a2 = Q.angle_deg(q, q2)
                        qrs = []
                        for i in range(NRAND):
                            qr = Q.f32(rotate_full(q, q2, us[i]))
                            if not torch.equal(qr, Q.f32(Q.rotate(q, q2, gens_chk[i]))):
                                stop(f'{key} {fk} k {k} t {t}: rotation draws differ from qint_eval.rotate')
                            E['rand_norm_relerr_max'] = max(E['rand_norm_relerr_max'], float((qr.norm(dim=-1) / n1 - 1).abs().max()))
                            E['rand_ang_err_max_deg'] = max(E['rand_ang_err_max_deg'], float((Q.angle_deg(q, qr) - a2).abs().max()))
                            qrs.append(qr)
                        # X0-M conditions
                        qR = mix(I, q2, q)
                        qC = mix(I, q, q2)
                        qN_, cls = norm_inside(q, q2, I)
                        qN = Q.f32(qN_)
                        E['N_norm_relerr_max'] = max(E['N_norm_relerr_max'], float((qN.norm(dim=-1) / n1 - 1).abs().max()))
                        angI, _ = sub_angle(q, q2, I)
                        bad = (cls['empty'] | cls['same'] | cls['zero'])[..., 0]
                        qrI, qrIR, noo = [], [], []
                        for i in range(NRAND):
                            x, no = rotate_inside(q, q2, I, us[i], 'q', qN)
                            y, no2 = rotate_inside(q, q2, I, us[i], 'q2', qR)
                            if not torch.equal(no, no2):
                                stop(f'{key} {fk} k {k} t {t}: rI / rIR rotatable rows differ')
                            x, y = Q.f32(x), Q.f32(y)
                            rot = ~(bad | no[..., 0])                      # decided from the inputs (Codex BA P2-1)
                            e_ = rot_check(q, I, x, y, qN, qR, rot, angI)
                            for nm, ek in (('rI_norm_relerr_max', 'rI_norm'), ('rIR_norm_relerr_max', 'rIR_norm'),
                                           ('rI_ang_err_max_deg', 'rI_ang'), ('rIR_ang_err_max_deg', 'rIR_ang')):
                                E[nm] = max(E[nm], e_[ek])
                            fbok = fbok and e_['fb_ok']
                            qrI.append(x)
                            qrIR.append(y)
                            noo.append(no[..., 0])
                        if not fbok:
                            stop(f'{key} {fk} k {k} t {t}: non-rotatable rows differ from N / R')
                        nJc = J.sum(-1)
                        dqv = q2 - q
                        qsI, kI = rsub(q, q2, I.sum(-1), sub_norm(dqv, I), gsub['I'])
                        qsJ, kJ = rsub(q, q2, nJc, sub_norm(dqv, J), gsub['J'])
                        qsI, qsJ = Q.f32(qsI), Q.f32(qsJ)
                        qHr = mix(nat[..., None], q2, q)
                        qHn = mix(nat[..., None], qn, q)
                        # mask isolation (bitwise)
                        iso = iso and torch.equal(qR[J], q[J]) and torch.equal(qN[J], q[J]) and torch.equal(qC[I], q[I])
                        for x in qrI + qrIR:
                            iso = iso and torch.equal(x[J], q[J])
                        iso = iso and torch.equal(qHr[~nat], q[~nat]) and torch.equal(qHn[~nat], q[~nat])
                        if not iso:
                            stop(f'{key} {fk} k {k} t {t}: mask isolation')
                        cq = dict(raw=q2, nc=qn, R=qR, N=qN, C=qC, rsubI=qsI, rsubJ=qsJ, Hr=qHr, Hn=qHn,
                                  **{RI[i]: qrI[i] for i in range(NRAND)}, **{RIR[i]: qrIR[i] for i in range(NRAND)},
                                  **{RANDS[i]: qrs[i] for i in range(NRAND)})
                        for c in PQ:
                            Qg[c][:, t] = cq[c].reshape(nt_, 384).float()
                        sb, qbk = {}, {}
                        for c in SC_FULL:
                            sb[c] = Q.score_block(q, cq[c], Kh, Vh, Bq[t], gamma)
                            qbk[c] = Q.query_block(q, cq[c])
                        for c, src in (('Hr', 'raw'), ('Hn', 'nc')):
                            qa_, qc_, Ks, Vs, Bs = nat_rows(nat, q, cq[src], Kh, Vh, Bq[t])
                            sb[c] = Q.score_block(qa_, qc_, Ks, Vs, Bs, gamma)
                            qbk[c] = Q.query_block(qa_, qc_)
                            del Ks, Vs
                        for c in BEATC:
                            pb = score_beat(q, cq[c], Kh, Bq[t], gamma)
                            tot = sb[c]
                            for x in BEAT_INT:
                                if int(pb[x].sum()) != tot[x]:
                                    stop(f'{key} {fk} k {k} t {t} {c}: per-beat {x} {int(pb[x].sum())} != pooled {tot[x]}')
                            if abs(float(pb['cen_sum'].sum()) - tot['cen_sum']) > TOL_REL * (1 + tot['cen_sum']):
                                stop(f'{key} {fk} k {k} t {t} {c}: per-beat centred sum')
                            for x in BEAT_INT:
                                bt[c][x] += pb[x].long()
                            bt[c]['cen_sum'] += pb['cen_sum'].double()
                        for c, qq in (('nc', qn), ('N', qN)):
                            zr_, zc_ = Q.decomp(q, qq, Kh, Vh, Bq[t], gamma)
                            dZ[c][t] = (zr_ + zc_).reshape(TH, nt_, 384)
                            Zx[f'{c}_rel'][:, :, t] = (Zc[:, :, t].double() + zr_.reshape(TH, nt_, 384)).float()
                            Zx[f'{c}_com'][:, :, t] = (Zc[:, :, t].double() + zc_.reshape(TH, nt_, 384)).float()
                            bz[c]['zrel'] += (zr_ ** 2).sum((0, 2, 3))
                            bz[c]['zcom'] += (zc_ ** 2).sum((0, 2, 3))
                            del zr_, zc_
                        bq['dqI'] += ((dqv * I) ** 2).sum((1, 2))
                        bq['dqJ'] += ((dqv * J) ** 2).sum((1, 2))
                        bq['nJ'] += nJc.sum(-1)
                        bq['nat'] += nat.sum(-1)
                        bq['z0'] += Z0later[t]
                        natb['any'] |= nat.any(-1)
                        natb['chg'] |= (nat & (q2 != q).any(-1)).any(-1)
                        pos[str(t)] = dict(lag=t - r, mask=mask_block(q, q2, I, J, nat, cls, noo, kI, kJ, cq), q=qbk, s=sb)
                    P, dm, fl = {}, {}, {}
                    zcs = {}
                    for c in PQ:
                        if c in ('nc', 'N'):
                            zc, capn = fwd(m, body, hk, nc_, Xt, give=Qg[c], want=('k', 'v', 'z'))
                            if not (torch.equal(capn['k'], K) and torch.equal(capn['v'], V)):
                                stop(f'{key} {fk} k {k}: K / V changed in the {c} forward')
                            Zn = capn['z'].double()
                            del capn
                            e = float((Zc[:, :, :r + 1].double() - Zn[:, :, :r + 1]).abs().max())
                            for t, dz_ in dZ[c].items():
                                e = max(e, float((Zc[:, :, t].double() + dz_ - Zn[:, :, t]).abs().max()))
                            nm = 'decomp_maxabs' if c == 'nc' else 'decomp_N_maxabs'
                            E[nm] = max(E[nm], e)
                            del Zn
                        else:
                            zc, _ = fwd(m, body, hk, nc_, Xt, give=Qg[c])
                        zcs[c] = zc
                    for c in DCOND:
                        zcs[c], _ = fwd(m, body, hk, nc_, Xt, givez=Zx[c])
                    del Zx, dZ, Qg
                    for c in PCOND:
                        P[c] = Q.pmetrics(z0, zcs[c], Yt)
                        dm[c] = (CE.margin(zcs[c], Yt.long()) - mg0).double().cpu()      # the float32 values, upcast exactly
                        fl[c] = flips_of(z0, zcs[c])
                    del zcs
                    if mdl == 'M':
                        for c, v in P.items():
                            if v['dz'] != 0. or v['n_flip'] != 0:
                                stop(f'{key} {fk} k {k} {c}: memoryless model, prediction changed')
                    pd = {c: dm[c] - torch.stack([dm[x] for x in REF[c]]).mean(0) for c in ('N', 'R')}
                    for c in pd:
                        pacc[c] += pd[c]
                    natf['any'] |= natb['any']
                    natf['chg'] |= natb['chg']
                    rows[str(k)] = dict(S=S, r=r, tok_change=tch, pos=pos, P=P, pair={c: Q.mean_se(pd[c]) for c in pd}, flips=fl,
                                        nat_beats=int(natb['any'].sum()), natchg_beats=int(natb['chg'].sum()))
                    if mdl == 'F':
                        A = {}
                        for c in BEATC:
                            A[f'{c}:cen_sum'] = bt[c]['cen_sum'].cpu().numpy().astype(np.float64)
                            for x in BEAT_INT:
                                A[f'{c}:{x}'] = bt[c][x].cpu().numpy().astype(np.int64)
                        for c in ('nc', 'N'):
                            A[f'{c}:zrel'] = bz[c]['zrel'].sqrt().cpu().numpy().astype(np.float64)
                            A[f'{c}:zcom'] = bz[c]['zcom'].sqrt().cpu().numpy().astype(np.float64)
                        for x in ('dqI', 'dqJ', 'z0'):
                            A[x] = bq[x].sqrt().cpu().numpy().astype(np.float64)
                        for x in ('nJ', 'nat'):
                            A[x] = bq[x].cpu().numpy().astype(np.int64)
                        for c in PCOND:
                            A[f'{c}:dm'] = dm[c].numpy().astype(np.float64)
                            fb = np.zeros(nt_, dtype=np.int8)
                            fb[fl[c]] = 1
                            A[f'{c}:flip'] = fb
                        arrays[(fk, k)] = A
                    del bt, bz, bq
                row['fam'][fk] = rows
                row['pair'][fk] = {c: Q.mean_se(pacc[c] / len(SRC)) for c in pacc}
                row['nat_beats'][fk] = dict(any=int(natf['any'].sum()), chg=int(natf['chg'].sum()))
    G.update(E)
    G.update(IG)
    G.update(int_spk_binary=0.0, mask_iso=0.0 if iso else 1.0, fallback_same=0.0 if fbok else 1.0, rot_draw_same=0.0)
    if IG['int_n_checked'] != len(FAM) * len(SRC):
        stop(f'{key}: {IG["int_n_checked"]} intervention forwards checked')
    for nm, tol in (('nc_norm_relerr_max', TOL_NORM), ('rand_norm_relerr_max', TOL_NORM), ('rand_ang_err_max_deg', TOL_ANG),
                    ('N_norm_relerr_max', TOL_NORM), ('rI_norm_relerr_max', TOL_NORM), ('rI_ang_err_max_deg', TOL_ANG),
                    ('rIR_norm_relerr_max', TOL_NORM), ('rIR_ang_err_max_deg', TOL_ANG)):
        if G[nm] > tol:
            stop(f'{key}: {nm} {G[nm]} > {tol}')
    for nm in ('decomp_maxabs', 'decomp_N_maxabs'):
        if G[nm] > 1e-4 * (1 + zmax):
            stop(f'{key}: {nm} {G[nm]}')
    if Q.state_hash(m) != st0:
        stop(f'{key}: model state changed during the evaluation')
    G['state_same'] = 0.0
    G['qa19_repro'] = 0.0                                 # compared by the caller (full run: stored rows; smoke: qint_eval.one_key)
    back = None
    if mdl == 'F':
        flat = {f'{fk}|{k}|{nm}': v for (fk, k), A in arrays.items() for nm, v in A.items()}
        flat['ti'] = np.asarray(ti.numpy(), dtype=np.int64)
        os.makedirs(JOINTD, exist_ok=True)
        p = npz_path(key)
        if os.path.exists(p):
            stop(f'{p} exists')
        np.savez_compressed(p, **flat)
        back = npz_read(p)                                 # re-read: the summaries below are computed from the file's arrays
        if set(back) != set(flat) or any(back[x].dtype != flat[x].dtype or not np.array_equal(back[x], flat[x]) for x in flat):
            stop(f'{key}: npz re-read differs from the arrays written')
        row['joint_npz'] = dict(path=os.path.relpath(p, HERE), sha256=Q.file_sha(p))
        row['joint'] = joint_summary(nested(back))
    row['time_s'] = round(time.time() - t0, 1)
    CE.walk_finite(row)
    check_row(row, key, n_exp=nt_, reg=reg)
    if back is not None:
        check_npz(row, back, nt_)
    del m, body
    torch.cuda.empty_cache()
    return row


def joint_summary(arrays):
    """per family: Spearman summaries over the beat x source observations (JPAIRS; rates only where their denominator is > 0) and the
    additivity residual of the margin parts; report only. arrays: {(family, source): {name: [n]}}"""
    out = {}
    for fk in FKS:
        cat = {nm: np.concatenate([arrays[(fk, k)][nm] for k in SRC]) for nm in NPZ_PER}
        nobs = len(cat['nc:dm'])
        val = {}
        for c in BEATC:
            cn, pr = cat[f'{c}:cen_n'], cat[f'{c}:pairs']
            cat[f'{c}:cen'] = np.where(cn > 0, cat[f'{c}:cen_sum'] / np.maximum(cn, 1), np.nan)
            cat[f'{c}:revrate'] = np.where(pr > 0, cat[f'{c}:rev'] / np.maximum(pr, 1), np.nan)
            val[f'{c}:cen'], val[f'{c}:revrate'] = cn > 0, pr > 0
        for c in PCOND:
            cat[f'{c}:absdm'] = np.abs(cat[f'{c}:dm'])
        one = np.ones(nobs, dtype=bool)
        sp = {nm: spearman(cat[x], cat[y], val.get(x, one) & val.get(y, one)) for nm, x, y in JPAIRS}
        add = {c: additivity(cat[f'{c}:dm'], cat[f'{c}_rel:dm'], cat[f'{c}_com:dm']) for c in ('nc', 'N')}
        out[fk] = dict(spearman=sp, additivity=add, n_obs=int(nobs))
    return out


# ------------------------------------------------------------------------------------------------------------- checks
num = Q.num


def check_mask(mk, n_exp, where):
    if set(mk) != MKEYS:
        stop(f'{where}: mask keys {sorted(set(mk) ^ MKEYS)}')
    hr, ch = n_exp * HEADS, n_exp * HEADS * DH
    for k in MKEYS - {'dqI_sum', 'dqJ_sum', 'angI_sum', 'angJ_sum', 'noorth', 'qchg'}:
        num(mk[k], f'{where}.{k}', lo=0, integer=True)
    for k in ('dqI_sum', 'dqJ_sum', 'angI_sum', 'angJ_sum'):
        num(mk[k], f'{where}.{k}', lo=0)
    if mk['head_rows'] != hr or mk['ch'] != ch:
        stop(f'{where}: rows {mk["head_rows"]} / {mk["ch"]}')
    if not isinstance(mk['noorth'], list) or len(mk['noorth']) != NRAND:
        stop(f'{where}: noorth')
    for i, x in enumerate(mk['noorth']):
        num(x, f'{where}.noorth[{i}]', lo=0, hi=hr, integer=True)
    if not isinstance(mk['qchg'], dict) or set(mk['qchg']) != set(QCHG):
        stop(f'{where}: qchg keys')
    for c, x in mk['qchg'].items():
        num(x, f'{where}.qchg.{c}', lo=0, hi=hr, integer=True)
    qc = mk['qchg']
    bad = mk['I_empty'] + mk['I_same'] + mk['I_zero']
    rules = (('nJ <= ch', mk['nJ'] <= ch), ('nat <= head rows', mk['nat'] <= hr), ('nat_chg <= nat', mk['nat_chg'] <= mk['nat']),
             ('degenerate <= head rows', bad <= hr), ('I_one <= rotatable', mk['I_one'] <= hr - bad),
             ('noorth union', max(mk['noorth']) <= mk['noorth_union'] <= min(hr - bad, sum(mk['noorth']))),
             ('|I| = 1 rows have no orthogonal direction', min(mk['noorth']) >= mk['I_one']),
             ('rsub kept', mk['rsubI_keep'] <= hr and mk['rsubJ_keep'] <= hr),
             ('chI_chg <= |I|', mk['chI_chg'] <= ch - mk['nJ']), ('chJ_chg <= |J|', mk['chJ_chg'] <= mk['nJ']),
             ('angI rows', mk['angI_n'] <= hr and mk['angI_sum'] <= 180. * mk['angI_n']),
             ('angJ rows', mk['angJ_n'] <= hr - mk['nat'] and mk['angJ_sum'] <= 180. * mk['angJ_n']),
             ('R changes exactly the rows with I non-empty and not same', qc['R'] == hr - mk['I_empty'] - mk['I_same']),
             ('N <= R - zero', qc['N'] <= qc['R'] - mk['I_zero']), ('rI / rIR <= R', all(qc[c] <= qc['R'] for c in RI + RIR)),
             ('R, C <= raw', qc['R'] <= qc['raw'] and qc['C'] <= qc['raw']), ('Hr = natural rows changed', qc['Hr'] == mk['nat_chg']),
             ('Hn <= Hr', qc['Hn'] <= qc['Hr']), ('raw unchanged iff no channel changed', (qc['raw'] == 0) == (mk['chI_chg'] + mk['chJ_chg'] == 0)),
             ('dq_I = 0 iff no I channel changed', (mk['dqI_sum'] == 0) == (mk['chI_chg'] == 0)),
             ('dq_J = 0 iff no J channel changed', (mk['dqJ_sum'] == 0) == (mk['chJ_chg'] == 0)),
             ('non-natural rows have a changed spike', mk['nat'] + mk['nJ'] >= hr),
             ('no changed spike -> all natural', mk['nJ'] > 0 or mk['nat'] == hr))
    for nm, okk in rules:
        if not okk:
            stop(f'{where}: {nm}')


def check_derived(r, n_exp):
    """relations between stored fields, recomputed (Codex BA P1-3): per source pair.mean = dmargin(c) - mean of the 3 reference draws'
    dmargin (float32 means: tolerance TOL_DM x scale, scale = 1 + |mean| + SE sqrt(n) per term); per family pair.mean = mean of the 7
    source pair means (float64); natural beat counts consistent with the position blocks."""
    key = tuple(r['key'])
    sq = math.sqrt(n_exp)
    for fk, rows in r['fam'].items():
        acc = {c: [] for c in ('N', 'R')}
        for ks, rr in rows.items():
            P = rr['P']
            sc = lambda x: 1 + abs(P[x]['dmargin']) + P[x]['dmargin_se'] * sq                  # noqa: E731
            for c in ('N', 'R'):
                want = P[c]['dmargin'] - sum(P[x]['dmargin'] for x in REF[c]) / NRAND
                tl = TOL_DM * (sc(c) + sum(sc(x) for x in REF[c]) / NRAND)
                if abs(rr['pair'][c]['mean'] - want) > tl:
                    stop(f'{key}.{fk}.{ks}.pair.{c}: mean {rr["pair"][c]["mean"]} != dmargin - reference mean {want}')
                acc[c].append(rr['pair'][c]['mean'])
            num(rr['nat_beats'], f'{key}.{fk}.{ks}.nat_beats', lo=0, hi=n_exp, integer=True)
            num(rr['natchg_beats'], f'{key}.{fk}.{ks}.natchg_beats', lo=0, hi=rr['nat_beats'], integer=True)
            tn = sum(p['mask']['nat'] for p in rr['pos'].values())
            tc = sum(p['mask']['nat_chg'] for p in rr['pos'].values())
            if (rr['nat_beats'] == 0) != (tn == 0) or (rr['natchg_beats'] == 0) != (tc == 0) or rr['nat_beats'] > tn or rr['natchg_beats'] > tc:
                stop(f'{key}.{fk}.{ks}: natural beat counts')
        for c in ('N', 'R'):
            want = sum(acc[c]) / len(acc[c])
            if abs(r['pair'][fk][c]['mean'] - want) > TOL_REL * (1 + sum(abs(x) for x in acc[c])):
                stop(f'{key}.pair.{fk}.{c}: mean {r["pair"][fk][c]["mean"]} != mean of the source pairs {want}')
        nb = r['nat_beats'][fk]
        if not isinstance(nb, dict) or set(nb) != {'any', 'chg'}:
            stop(f'{key}.nat_beats.{fk}')
        for x, sx in (('any', 'nat_beats'), ('chg', 'natchg_beats')):
            num(nb[x], f'{key}.nat_beats.{fk}.{x}', lo=0, hi=n_exp, integer=True)
            v = [rr[sx] for rr in rows.values()]
            if not max(v) <= nb[x] <= min(n_exp, sum(v)):
                stop(f'{key}.nat_beats.{fk}.{x}: {nb[x]} vs sources {v}')
        if nb['chg'] > nb['any']:
            stop(f'{key}.nat_beats.{fk}: chg > any')


def check_row(r, key, n_exp, reg):
    """fail-closed schema, provenance, gates, ranges, derived relations and the M zeros. reg = the registered evaluation commit (None:
    smoke)."""
    if set(r) != ROWKEYS:
        stop(f'{key}: row keys {sorted(set(r) ^ ROWKEYS)}')
    mdl, pe, seed = key
    suite, sha = Q.PARTS[(mdl, pe, Q.part_of(seed))]
    if list(r['key']) != [mdl, pe, seed] or r['suite'] != suite or r['cond'] != Q.COND[mdl] or r['ckpt_sha'] != sha:
        stop(f'{key}: identity')
    for k in ('result_sha256', 'model_sha256', 'config_sha256', 'ti_sha256'):
        if not (isinstance(r[k], str) and len(r[k]) == 64 and all(ch in '0123456789abcdef' for ch in r[k])):
            stop(f'{key}: {k} {r[k]!r}')
    if not isinstance(r['eval_sha'], str) or r['eval_sha'] in ('', 'unknown') or (reg is not None and r['eval_sha'] != reg):
        stop(f'{key}: eval sha {r["eval_sha"]!r} (registered {reg})')
    if r['backend'] != Q.BACKEND:
        stop(f'{key}: backend')
    if not isinstance(r['env'], dict) or set(r['env']) != ENVKEYS or not all(isinstance(v, str) and v for v in r['env'].values()):
        stop(f'{key}: env {r["env"]!r}')
    num(r['n'], f'{key}.n', integer=True)
    if r['n'] != n_exp:
        stop(f'{key}: n {r["n"]} != {n_exp}')
    num(r['sigma'], f'{key}.sigma', lo=1e-12)
    num(r['theta'], f'{key}.theta', lo=1e-12)
    num(r['time_s'], f'{key}.time_s', lo=0)
    g = r['gates']
    if set(g) != GKEYS:
        stop(f'{key}: gate keys {sorted(set(g) ^ GKEYS)}')
    for k in GKEYS:
        num(g[k], f'{key}.gates.{k}', lo=0, integer=k in GINT)
    tol = 1e-4 * (1 + g['z_max'])
    if (any(g[k] != 0 for k in GZERO) or g['base_metric_dev'] > 1e-6 or g['n_test_all'] != Q.NTEST_ALL or g['n_fit'] != C.NFIT_MB
            or g['int_n_checked'] != len(FAM) * len(SRC)
            or g['z_recon_maxabs'] > tol or g['decomp_maxabs'] > tol or g['decomp_N_maxabs'] > tol
            or g['q_from_memd_maxabs'] > 1e-5 * (1 + g['q_max']) or g['int_q_from_memd_maxabs'] > 1e-5 * (1 + g['int_q_max'])
            or any(g[k] > TOL_NORM for k in ('nc_norm_relerr_max', 'rand_norm_relerr_max', 'N_norm_relerr_max', 'rI_norm_relerr_max', 'rIR_norm_relerr_max'))
            or any(g[k] > TOL_ANG for k in ('rand_ang_err_max_deg', 'rI_ang_err_max_deg', 'rIR_ang_err_max_deg'))):
        stop(f'{key}: gates {g}')
    b = r['base']
    if set(b) != {'q_norm'} or not isinstance(b['q_norm'], list) or len(b['q_norm']) != NTOK:
        stop(f'{key}: base')
    for i, x in enumerate(b['q_norm']):
        num(x, f'{key}.base.q_norm[{i}]', lo=1e-12)
    fams = set(FKS)
    if set(r['fam']) != fams or set(r['pair']) != fams or not isinstance(r['nat_beats'], dict) or set(r['nat_beats']) != fams:
        stop(f'{key}: families')
    rows_s, nq = TH * n_exp * HEADS, n_exp * HEADS
    for fk, rows in r['fam'].items():
        if set(r['pair'][fk]) != {'N', 'R'}:
            stop(f'{key}.pair.{fk}: keys')
        for c in ('N', 'R'):
            Q.check_pair(r['pair'][fk][c], f'{key}.pair.{fk}.{c}')
        if set(rows) != {str(k) for k in SRC}:
            stop(f'{key} {fk}: sources')
        for ks, rr in rows.items():
            k = int(ks)
            w = f'{key}.{fk}.{ks}'
            if set(rr) != SRCKEYS or rr['S'] != [k - 1, k] or rr['r'] != k or type(rr['r']) is not int:
                stop(f'{w}: source row')
            num(rr['tok_change'], f'{w}.tok_change', lo=1e-12)
            if set(rr['pair']) != {'N', 'R'}:
                stop(f'{w}: pair keys')
            for c in ('N', 'R'):
                Q.check_pair(rr['pair'][c], f'{w}.pair.{c}')
            if set(rr['pos']) != {str(t) for t in range(k + 1, NTOK)}:
                stop(f'{w}: later positions')
            for ts, p in rr['pos'].items():
                if (set(p) != {'lag', 'mask', 'q', 's'} or p['lag'] != int(ts) - k or type(p['lag']) is not int or set(p['q']) != set(SCOND)
                        or set(p['s']) != set(SCOND)):
                    stop(f'{w}.{ts}: position row')
                check_mask(p['mask'], n_exp, f'{w}.{ts}.mask')
                nn = p['mask']['nat']
                for c in SCOND:
                    rows_c, nq_c = (rows_s, nq) if c in SC_FULL else (TH * nn, nn)
                    Q.check_qblock(p['q'][c], nq_c, f'{w}.{ts}.q.{c}', sized=c in ('nc', 'N', 'Hn') + RI + RANDS)
                    Q.check_sblock(p['s'][c], rows_c, f'{w}.{ts}.s.{c}')
            if set(rr['P']) != set(PCOND) or set(rr['flips']) != set(PCOND):
                stop(f'{w}: prediction conditions')
            for c, v in rr['P'].items():
                Q.check_prow(v, n_exp, f'{w}.P.{c}')
                fl = rr['flips'][c]
                if (not isinstance(fl, list) or len(fl) != v['n_flip'] or any(type(i) is not int or not 0 <= i < n_exp for i in fl)
                        or fl != sorted(set(fl))):
                    stop(f'{w}.flips.{c}')
    check_derived(r, n_exp)
    if not isinstance(r['joint_npz'], dict) or set(r['joint_npz']) != {'path', 'sha256'}:
        stop(f'{key}: joint_npz')
    if mdl == 'F':
        if r['joint_npz']['path'] != os.path.relpath(npz_path(key), HERE):
            stop(f'{key}: joint npz path {r["joint_npz"]["path"]!r} is not the expected one')
        h = r['joint_npz']['sha256']
        if not (isinstance(h, str) and len(h) == 64 and all(ch in '0123456789abcdef' for ch in h)):
            stop(f'{key}: joint npz sha256')
        if set(r['joint']) != fams:
            stop(f'{key}: joint families')
        nobs = n_exp * len(SRC)
        for fk, jj in r['joint'].items():
            if set(jj) != {'spearman', 'additivity', 'n_obs'} or set(jj['spearman']) != {nm for nm, _, _ in JPAIRS} or jj['n_obs'] != nobs:
                stop(f'{key}.joint.{fk}')
            for nm, v in jj['spearman'].items():
                w = f'{key}.joint.{fk}.{nm}'
                if set(v) != {'rho', 'n', 'n_excl', 'defined'} or not isinstance(v['defined'], bool):
                    stop(w)
                num(v['n'], f'{w}.n', lo=0, hi=nobs, integer=True)
                num(v['n_excl'], f'{w}.n_excl', lo=0, hi=nobs, integer=True)
                if v['n'] + v['n_excl'] != nobs:
                    stop(f'{w}: n + n_excl != {nobs}')
                if v['defined']:
                    num(v['rho'], f'{w}.rho', lo=-1 - 1e-12, hi=1 + 1e-12)
                    if v['n'] < 3:
                        stop(f'{w}: defined with n < 3')
                elif v['rho'] != 'NA':
                    stop(f'{w}: undefined rho must be NA')
            if set(jj['additivity']) != {'nc', 'N'}:
                stop(f'{key}.joint.{fk}.additivity')
            for c, ad in jj['additivity'].items():
                w = f'{key}.joint.{fk}.additivity.{c}'
                if set(ad) != {'rms_full', 'rms_resid', 'ratio', 'defined'} or not isinstance(ad['defined'], bool):
                    stop(w)
                num(ad['rms_full'], f'{w}.rms_full', lo=0)
                num(ad['rms_resid'], f'{w}.rms_resid', lo=0)
                if ad['defined'] != (ad['rms_full'] > 0):
                    stop(f'{w}: defined')
                if ad['defined']:
                    num(ad['ratio'], f'{w}.ratio', lo=0)
                    if abs(ad['ratio'] - ad['rms_resid'] / ad['rms_full']) > 1e-12 * (1 + ad['ratio']):
                        stop(f'{w}: ratio != rms_resid / rms_full')
                elif ad['ratio'] != 'NA':
                    stop(f'{w}: undefined ratio must be NA')
    else:
        if r['joint'] != {} or r['joint_npz'] != dict(path='', sha256=''):
            stop(f'{key}: M joint')
        if not m_zero(r):
            stop(f'{key}: memoryless later changes not exactly 0')


def check_npz(r, F, n_exp):
    """the re-read npz against its row (Codex BA P2-3 / P1-3): exact name set, dtype, shape, finiteness and ranges; the selected test
    indices (hash); per-beat sums = the pooled position blocks; flip arrays = the row's flip lists; per-beat margins -> each condition's
    dmargin / SE (float32 vs float64: TOL_DM), the per-source and per-family paired margins (mean and SE, TOL_REL); the joint summary
    recomputed = the row's (exact)."""
    key = tuple(r['key'])
    want = npz_names()
    if set(F) != want:
        stop(f'{key}: npz names {sorted(set(F) ^ want)[:5]}')
    ti = F['ti']
    if (ti.dtype != np.int64 or ti.shape != (n_exp,) or ti_sha(ti) != r['ti_sha256'] or not bool(np.all(np.diff(ti) > 0))
            or ti[0] < 0 or ti[-1] >= Q.NTEST_ALL):
        stop(f'{key}: npz test indices')
    sq = math.sqrt(n_exp)
    for fk in FKS:
        pacc = {c: np.zeros(n_exp) for c in ('N', 'R')}
        for k in SRC:
            w = f'{key}.npz.{fk}.{k}'
            A = {nm: F[f'{fk}|{k}|{nm}'] for nm in NPZ_PER}
            npos = NTOK - 1 - k
            rows_b = npos * TH * HEADS
            cap = dict(cen_n=rows_b, rev=rows_b * NPAIR, pairs=rows_b * NPAIR, top1_n=rows_b, top1_ch=rows_b, nJ=npos * HEADS * DH,
                       nat=npos * HEADS)
            for nm, v in A.items():
                if v.dtype != npz_dtype(nm) or v.shape != (n_exp,):
                    stop(f'{w}.{nm}: dtype {v.dtype} / shape {v.shape}')
                if v.dtype == np.float64:
                    if not bool(np.isfinite(v).all()):
                        stop(f'{w}.{nm}: non-finite')
                    if not nm.endswith(':dm') and bool((v < 0).any()):
                        stop(f'{w}.{nm}: negative')
                elif v.dtype == np.int8:
                    if not bool(((v == 0) | (v == 1)).all()):
                        stop(f'{w}.{nm}: flip not 0 / 1')
                else:
                    c_ = cap[nm.split(':')[-1]]
                    if bool((v < 0).any()) or bool((v > c_).any()):
                        stop(f'{w}.{nm}: out of range [0, {c_}]')
            rr = r['fam'][fk][str(k)]
            for c in BEATC:
                for x in BEAT_INT:
                    tot = sum(p['s'][c][x] for p in rr['pos'].values())
                    if int(A[f'{c}:{x}'].sum()) != tot:
                        stop(f'{w}.{c}:{x}: per-beat sum {int(A[f"{c}:{x}"].sum())} != pooled {tot}')
                if bool((A[f'{c}:rev'] > A[f'{c}:pairs']).any()) or bool((A[f'{c}:top1_ch'] > A[f'{c}:top1_n']).any()):
                    stop(f'{w}.{c}: per-beat reversals > pairs or top-1 changes > rows')
                tot = sum(p['s'][c]['cen_sum'] for p in rr['pos'].values())
                if abs(float(A[f'{c}:cen_sum'].sum()) - tot) > TOL_REL * (1 + tot):
                    stop(f'{w}.{c}:cen_sum')
            for x in ('nJ', 'nat'):
                tot = sum(p['mask'][x] for p in rr['pos'].values())
                if int(A[x].sum()) != tot:
                    stop(f'{w}.{x}: per-beat sum != mask total {tot}')
            if int((A['nat'] > 0).sum()) != rr['nat_beats']:
                stop(f'{w}: beats with natural rows {int((A["nat"] > 0).sum())} != {rr["nat_beats"]}')
            for c in PCOND:
                if np.flatnonzero(A[f'{c}:flip']).tolist() != rr['flips'][c]:
                    stop(f'{w}.{c}: flip array != flip list')
                dmv, P = A[f'{c}:dm'], rr['P'][c]
                sc = 1 + float(np.abs(dmv).mean())
                se = float(dmv.std(ddof=1)) / sq
                if abs(float(dmv.mean()) - P['dmargin']) > TOL_DM * sc or abs(se - P['dmargin_se']) > 1e-4 * P['dmargin_se'] + TOL_REL * sc:
                    stop(f'{w}.{c}: per-beat margins -> dmargin / SE differ from the row')
            for c in ('N', 'R'):
                pdv = A[f'{c}:dm'] - np.mean(np.stack([A[f'{x}:dm'] for x in REF[c]]), 0)
                pacc[c] += pdv
                m_, s_ = float(pdv.mean()), float(pdv.std(ddof=1)) / sq
                sc = 1 + abs(m_) + s_ * sq
                if abs(rr['pair'][c]['mean'] - m_) > TOL_REL * sc or abs(rr['pair'][c]['se'] - s_) > TOL_REL * sc:
                    stop(f'{w}.pair.{c}: row ({rr["pair"][c]}) != recomputed ({m_}, {s_})')
        for c in ('N', 'R'):
            x = pacc[c] / len(SRC)
            m_, s_ = float(x.mean()), float(x.std(ddof=1)) / sq
            sc = 1 + abs(m_) + s_ * sq
            if abs(r['pair'][fk][c]['mean'] - m_) > TOL_REL * sc or abs(r['pair'][fk][c]['se'] - s_) > TOL_REL * sc:
                stop(f'{key}.pair.{fk}.{c}: row != recomputed from the npz')
    dif = repro_diff(r['joint'], joint_summary(nested(F)))
    if dif:
        stop(f'{key}: joint summary != recomputed from the npz ({dif[:3]})')


def m_zero(r):
    for fk, rows in r['fam'].items():
        if r['nat_beats'][fk]['chg'] != 0:
            return False
        for rr in rows.values():
            if rr['natchg_beats'] != 0:
                return False
            for p in rr['pos'].values():
                mk = p['mask']
                if any(mk[x] != 0 for x in ('nJ', 'nat_chg', 'chI_chg', 'chJ_chg', 'dqI_sum', 'dqJ_sum', 'angI_sum', 'angJ_sum')):
                    return False
                if any(v != 0 for v in mk['qchg'].values()):
                    return False
                if any(p['s'][c][x] != 0 for c in SCOND for x in Q.ZERO_S) or any(p['q'][c][x] != 0 for c in SCOND for x in Q.ZERO_Q):
                    return False
            if any(rr['P'][c][x] != 0 for c in PCOND for x in Q.ZERO_P) or any(rr['flips'][c] for c in PCOND):
                return False
            if any(rr['pair'][c]['mean'] != 0 or rr['pair'][c]['se'] != 0 for c in ('N', 'R')):
                return False
    return all(v[c]['mean'] == 0 and v[c]['se'] == 0 for v in r['pair'].values() for c in ('N', 'R'))


SHARD_RE = re.compile(r'rows-shard(\d+)of(\d+)\.jsonl')


def load(outd=OUTD, verify=True):
    """the 20 rows, fail-closed (Codex BA P2-7): the row files are exactly rows-shard{0..n-1}of{n}.jsonl for one n in 1..4, each holding
    the keys i % n == shard in the fixed order; strict JSON; one evaluation commit = the registration tag's; every row checked (with the
    derived relations); verify: RESULT line / weight / config re-hashed, the test indices, the joint npz (path, hash, full re-check) and
    the qa19 reproduction."""
    names = sorted(x for x in os.listdir(outd) if x.startswith('rows'))
    ms = [SHARD_RE.fullmatch(x) for x in names]
    if not names or any(m_ is None for m_ in ms):
        stop(f'row files {names}')
    ns = {int(m_.group(2)) for m_ in ms}
    if len(ns) != 1:
        stop(f'row files of different shard counts {sorted(ns)}')
    nsh = ns.pop()
    if not 1 <= nsh <= 4 or sorted(int(m_.group(1)) for m_ in ms) != list(range(nsh)):
        stop(f'row files {names}: want rows-shard0..{nsh - 1}of{nsh}.jsonl')
    rows = []
    for i in range(nsh):
        rs = [Q.loads_strict(ln) for ln in open(os.path.join(outd, f'rows-shard{i}of{nsh}.jsonl')) if ln.strip()]
        want = [list(k) for j, k in enumerate(KEYS) if j % nsh == i]
        if [r_.get('key') for r_ in rs] != want:
            stop(f'rows-shard{i}of{nsh}.jsonl: keys {[r_.get("key") for r_ in rs]} != {want}')
        rows += rs
    got = sorted(tuple(r['key']) for r in rows)
    if got != sorted(KEYS) or len(rows) != len(KEYS):
        stop(f'rows {got}')
    reg = fix_sha() if verify else None                    # fix1: the rows are written by the correction tag's code
    if verify and reg is None:
        stop(f'correction tag {FIX_TAG} not found')
    shas = {r['eval_sha'] for r in rows}
    if len(shas) != 1 or (verify and shas != {reg}):
        stop(f'eval sha {shas} (correction tag {reg})')
    want_ti = ti_sha(subset(Q.NTEST_ALL).numpy())
    for r in rows:
        CE.walk_finite(r)
        check_row(r, tuple(r['key']), n_exp=C.NTEST_MB, reg=reg)
        if verify:
            _, line, d = Q.result_row(*r['key'])
            ck, cf = Q.ckpt_files(d)
            if (hashlib.sha256(line.encode()).hexdigest() != r['result_sha256'] or Q.file_sha(ck) != r['model_sha256']
                    or Q.file_sha(cf) != r['config_sha256']):
                stop(f'{r["key"]}: RESULT / weight / config hash')
            if r['ti_sha256'] != want_ti:
                stop(f'{r["key"]}: selected test indices differ from the registered 4,096')
            if r['key'][0] == 'F':
                p = npz_path(tuple(r['key']))
                if Q.file_sha(p) != r['joint_npz']['sha256']:
                    stop(f'{r["key"]}: joint npz hash')
                check_npz(r, npz_read(p), C.NTEST_MB)
            dif = repro_diff(qa19_view(r), qa19_view(qa19_rows()[tuple(r['key'])]))
            if dif:
                diff_report(tuple(r['key']), dif)
    order = {k: i for i, k in enumerate(KEYS)}
    return sorted(rows, key=lambda r: order[tuple(r['key'])])


# ----------------------------------------------------------------------------------------------------------- readings
THR = 0.01
NAT_MIN_FRAC = 0.01        # operating criterion set by the author (no separate row-count floor: at 4,096 beats 1 % >= 13,763 rows)
G4_LOW = 'mean correct-class margin lower than the reference (matched-angle random rotation within I)'
G4_HIGH = 'mean correct-class margin higher than the reference (matched-angle random rotation within I)'


def g1(r, fk, c):
    tot, qt, _ = Q.pooled(r, fk, (c,))
    rt = Q.rates(tot, qt)
    return rt, dict(cen=bool(rt['cen'] is not None and rt['cen'] >= THR), rev=bool(rt['rev'] >= 1), top1=bool(rt['top1_ch'] >= 1))


def g2(r, fk, c):
    p = Q.p_of(r, fk, c)
    return p, bool(p['dz_rel'] >= THR and p['n_flip'] >= 1)


def nadiv(a, b):
    return a / b if b else 'NA'


def nratio(a, b):
    """registered ratios: numerator, denominator, ratio ('NA' when the denominator is 0: scored as not met)"""
    return dict(num=a, den=b, ratio=a / b if b else 'NA')


def venn(r, fk, full, rel, com):
    """co-occurrence counts of flips on the same observation (beat x source), summed over sources, and the distinct beats per set.
    Counts only: not shares, contributions or mediation."""
    reg = {x: 0 for x in ('full', 'rel', 'com', 'full&rel', 'full&com', 'rel&com', 'full&rel&com', 'full_only', 'rel_only', 'com_only')}
    uniq = {x: set() for x in ('full', 'rel', 'com')}
    for rr in r['fam'][fk].values():
        F_, R_, C_ = (set(rr['flips'][c]) for c in (full, rel, com))
        reg['full'] += len(F_); reg['rel'] += len(R_); reg['com'] += len(C_)
        reg['full&rel'] += len(F_ & R_); reg['full&com'] += len(F_ & C_); reg['rel&com'] += len(R_ & C_)
        reg['full&rel&com'] += len(F_ & R_ & C_)
        reg['full_only'] += len(F_ - R_ - C_); reg['rel_only'] += len(R_ - F_ - C_); reg['com_only'] += len(C_ - F_ - R_)
        uniq['full'] |= F_; uniq['rel'] |= R_; uniq['com'] |= C_
    reg.update({f'uniq_{x}': len(v) for x, v in uniq.items()})
    return reg


def madd(a, b):
    if a is None:
        return json.loads(json.dumps(b))
    if isinstance(b, dict):
        return {k: madd(a[k], b[k]) for k in b}
    if isinstance(b, list):
        return [x + y for x, y in zip(a, b)]
    return a + b


def mask_tot(r, fk, lag=None):
    t = None
    for rr in r['fam'][fk].values():
        for p in rr['pos'].values():
            if lag is None or p['lag'] == lag:
                t = madd(t, p['mask'])
    return t


def subset_report(mt):
    """continuous values of the subsets (Codex BA P3-3): mean I / J angle over the rows where it is defined, the actual change ratio of
    channels and rows per condition, degenerate rows by cause"""
    hr, ch = mt['head_rows'], mt['ch']
    return dict(angI_mean=nadiv(mt['angI_sum'], mt['angI_n']), angI_rows=mt['angI_n'], angJ_mean=nadiv(mt['angJ_sum'], mt['angJ_n']),
                angJ_rows=mt['angJ_n'], dqI_mean_per_row=mt['dqI_sum'] / hr, dqJ_mean_per_row=mt['dqJ_sum'] / hr,
                chI_chg_frac=nadiv(mt['chI_chg'], ch - mt['nJ']), chJ_chg_frac=nadiv(mt['chJ_chg'], mt['nJ']),
                row_chg_frac={c: x / hr for c, x in mt['qchg'].items()},
                degenerate_frac=dict(I_empty=mt['I_empty'] / hr, I_same=mt['I_same'] / hr, I_zero=mt['I_zero'] / hr, I_one=mt['I_one'] / hr,
                                     noorth=[x / hr for x in mt['noorth']], noorth_union=mt['noorth_union'] / hr))


def readings(rows):
    out = {}
    for pe in (0, 1):
        F = [r for r in rows if r['key'][0] == 'F' and r['key'][1] == pe]
        if [r['key'][2] for r in F] != list(SEEDS):
            stop(f'pe {pe}: F seeds')
        per = []
        for r in F:
            p = dict(seed=r['key'][2])
            fam = r['fam'][PRIMARY]
            for c in ('R', 'N', 'C', 'Hn', 'Hr', 'rsubI', 'rsubJ', 'nc', 'raw'):
                rt, comp = g1(r, PRIMARY, c)
                p[f'{c}_score'] = rt
                p[f'{c}_g1'] = comp
                p[f'{c}_g1_pass'] = all(comp.values())
            for c in PCOND:
                pp, ok = g2(r, PRIMARY, c)
                p[f'{c}_P'] = pp
                p[f'{c}_g2_pass'] = ok
            for c in ('N', 'R'):
                ref = Q.rates(*Q.pooled(r, PRIMARY, REF[c]))
                p[f'{c}_rand_score'] = ref
                p[f'{c}_D_rev'] = p[f'{c}_score']['rev_rate'] - ref['rev_rate'] if p[f'{c}_score']['rev_rate'] is not None and ref['rev_rate'] is not None else None
                p[f'{c}_pair'] = r['pair'][PRIMARY][c]
                p[f'{c}_cond_dmargin'] = float(np.mean([rr['P'][c]['dmargin'] for rr in fam.values()]))
                p[f'{c}_ref_dmargin'] = float(np.mean([rr['P'][x]['dmargin'] for rr in fam.values() for x in REF[c]]))
            mt = mask_tot(r, PRIMARY)
            p['mask'] = mt
            p['subset'] = subset_report(mt)
            p['nat_frac'] = mt['nat'] / mt['head_rows']
            p['nat_rows'], p['nat_chg_rows'] = mt['nat'], mt['nat_chg']
            p['nat_beats'] = r['nat_beats'][PRIMARY]
            p['J_frac'] = mt['nJ'] / mt['ch']
            p['nat_ok'] = bool(p['nat_frac'] >= NAT_MIN_FRAC)
            p['uniq_flip_beats'] = {c: len(set().union(*(set(rr['flips'][c]) for rr in fam.values()))) for c in PCOND}
            p['dz_ratio'] = {nm: nratio(p[f'{a}_P']['dz_rel'], p[f'{b}_P']['dz_rel']) for nm, a, b in (('N/R', 'N', 'R'), ('R/raw', 'R', 'raw'),
                                                                                                     ('C/raw', 'C', 'raw'))}
            p['near_threshold'] = [nm for nm, v in (('R G1 cen', p['R_score']['cen']), ('N G1 cen', p['N_score']['cen']),
                                                    ('R G2 dz_rel', p['R_P']['dz_rel']), ('N G2 dz_rel', p['N_P']['dz_rel']),
                                                    ('N_rel G2r dz_rel', p['N_rel_P']['dz_rel']), ('Hn G1 cen', p['Hn_score']['cen']),
                                                    ('Hn G2 dz_rel', p['Hn_P']['dz_rel'])) if Q.near(v, THR)]
            p['venn_nc'] = venn(r, PRIMARY, 'nc', 'nc_rel', 'nc_com')
            p['venn_N'] = venn(r, PRIMARY, 'N', 'N_rel', 'N_com')
            p['joint'] = r['joint'][PRIMARY]
            per.append(p)
        lab = lambda n_: Q.label(n_)                                   # noqa: E731  5/5 shown, 0/5 not shown, else mixed
        V = {}
        for c in ('R', 'N'):
            n1 = sum(p[f'{c}_g1_pass'] for p in per)
            n2 = sum(p[f'{c}_g2_pass'] for p in per)
            V[f'{c}_G1'] = dict(n_pass=n1, label=lab(n1), components={x: sum(p[f'{c}_g1'][x] for p in per) for x in ('cen', 'rev', 'top1')})
            V[f'{c}_G2'] = dict(n_pass=n2, label=lab(n2))
            dr = [p[f'{c}_D_rev'] for p in per]
            if any(x is None for x in dr):
                stop(f'pe {pe} {c}: reversal rate undefined')
            ng, ps, _ = Q.signs(dr)
            V[f'{c}_G3'] = dict(n_pos=ps, n_neg=ng, mean=float(np.mean(dr)),
                                label=('more reversals than matched-angle random rotations within I' if ps >= 4 and np.mean(dr) > 0 else
                                       'fewer reversals than matched-angle random rotations within I' if ng >= 4 and np.mean(dr) < 0 else
                                       'no consistent difference'))
            pm = [p[f'{c}_pair']['mean'] for p in per]
            ng, ps, zr = Q.signs(pm)
            mn = float(np.mean(pm))
            V[f'{c}_G4'] = dict(n_neg=ng, n_pos=ps, n_zero=zr, mean=mn, label=G4_LOW if ng >= 4 else G4_HIGH if ps >= 4 else 'mixed',
                                seed_mean_sign_differs=bool((ng >= 4 and mn > 0) or (ps >= 4 and mn < 0)),
                                cond_dmargin=[p[f'{c}_cond_dmargin'] for p in per], ref_dmargin=[p[f'{c}_ref_dmargin'] for p in per],
                                note='cond / ref dmargin: each vs the original model (< 0 lowers, > 0 raises the correct-class margin)')
        n2r = sum(p['N_rel_g2_pass'] for p in per)
        V['N_G2r'] = dict(n_pass=n2r, label=lab(n2r))
        prim = all(V[x]['label'] == 'shown' for x in ('R_G1', 'R_G2', 'N_G1', 'N_G2'))
        V['PRIMARY'] = dict(label='shown' if prim else 'not shown',
                            rule='R and N each pass G1 and G2 in 5 / 5 seeds of this bias setting')
        nat_all = all(p['nat_ok'] for p in per)
        if nat_all:
            nh1 = sum(p['Hn_g1_pass'] for p in per)
            nh2 = sum(p['Hn_g2_pass'] for p in per)
            V['Hn_G1'] = dict(n_pass=nh1, label=lab(nh1))
            V['Hn_G2'] = dict(n_pass=nh2, label=lab(nh2), note='injection on the natural rows only, effect over all beats')
        else:
            V['Hn_G1'] = V['Hn_G2'] = dict(n_pass=None, label='insufficient natural same-spike head rows')
        V['claim'] = claim(V)
        V['claim_Hn'] = claim_hn(V, nat_all)
        lags = {str(lag): [dict(seed=r['key'][2], **{c: Q.rates(*Q.pooled(r, PRIMARY, (c,), lag)) for c in ('R', 'N', 'C')},
                                rI=Q.rates(*Q.pooled(r, PRIMARY, RI, lag)), rIR=Q.rates(*Q.pooled(r, PRIMARY, RIR, lag)), mask=mask_tot(r, PRIMARY, lag))
                           for r in F] for lag in range(1, NTOK - 1)}
        bump1 = [dict(seed=r['key'][2], **{f'{c}_score': g1(r, 'bump1', c)[0] for c in ('R', 'N', 'C')},
                      **{f'{c}_P': Q.p_of(r, 'bump1', c) for c in ('R', 'N', 'C', 'N_rel', 'N_com')}, pair=r['pair']['bump1'],
                      mask=mask_tot(r, 'bump1')) for r in F]
        out[f'pe{pe}'] = dict(verdicts=V, per_seed=per, lags_report=lags, bump1_report=bump1)
    M = [r for r in rows if r['key'][0] == 'M']
    out['M_gates'] = dict(n=len(M), later_all_zero=bool(len(M) == 10 and all(m_zero(r) for r in M)))
    return out


def claim(V):
    """the allowed sentence (AW2 R2-5 5.6) for one bias setting, from the registered labels (R / N part)"""
    s = lambda x: V[x]['label'] == 'shown'                         # noqa: E731
    if s('R_G1') and s('R_G2') and s('N_G1') and s('N_G2'):
        c = 'R and N: G1 and G2 shown -> "The effect of graded readout changes remained observable after controlling the query norm within each head."'
        if s('N_G2r'):
            c += ' + N G2r shown -> "The relative-score component of these changes was sufficient to alter some predictions."'
        return c
    if s('R_G1') and s('R_G2'):
        return ('R G1 and G2 shown, N not both -> "Changing the graded readout of units with unchanged somatic spikes altered attention scores '
                'and some predictions." (sensitivity observed; the norm-controlled directional effect not established)')
    if s('N_G1') and s('N_G2'):
        return 'N G1 and G2 shown, R not both -> no registered sentence (case not foreseen in AW2 5.6); labels reported only'
    if s('R_G1'):
        return 'R G1 only -> "Graded changes in units with unchanged somatic spikes altered relative attention scores."'
    return 'R / N not shown -> the unchanged-spike graded effect was not established for this intervention.'


def claim_hn(V, nat_all):
    """the natural-head sentence, only after the row-count criterion and Hn G1 (Codex BA P2-6)"""
    if not nat_all:
        return 'natural same-spike head rows below the operating criterion (1 % in every seed) -> no Hn sentence'
    if V['Hn_G1']['label'] == 'shown':
        return ('Hn G1 shown -> "We also observed score changes at positions where all somatic spikes within the examined head remained '
                'unchanged." (Hn = nc on the natural rows only: also an artificial query)')
    return 'Hn G1 not shown -> no Hn sentence'


def summarize():
    require_registered()
    rows = load()
    envs = sorted({json.dumps(r['env'], sort_keys=True) for r in rows})
    o = dict(n=len(rows), eval_sha=rows[0]['eval_sha'], keys=[r['key'] for r in rows], env=[json.loads(e) for e in envs],
             readings=readings(rows))
    json.dump(o, open(os.path.join(OUTD, 'readings.json'), 'w'), indent=1)
    print(json.dumps({pe: o['readings'][pe]['verdicts'] for pe in ('pe0', 'pe1')}, indent=1))
    print(json.dumps(o['readings']['M_gates']))


def preflight():
    for k in KEYS:
        _, _, d = Q.result_row(*k)
        Q.ckpt_files(d)
    qa19_rows()
    print(f'preflight: {len(KEYS)} stored rows, checkpoint folders and the qa19 rows OK')


def check_shards(shard, nshard):
    if type(shard) is not int or type(nshard) is not int or not 1 <= nshard <= 4 or not 0 <= shard < nshard:
        stop(f'--shard {shard} --nshard {nshard}: need 1 <= nshard <= 4 and 0 <= shard < nshard')


def run(shard, nshard):
    check_shards(shard, nshard)
    reg = require_registered()
    os.makedirs(OUTD, exist_ok=True)
    path = os.path.join(OUTD, f'rows-shard{shard}of{nshard}.jsonl')
    if os.path.exists(path):
        stop(f'{path} exists')
    ref = qa19_rows()
    with open(path, 'w') as fh:
        for i, k in enumerate(KEYS):
            if i % nshard != shard:
                continue
            r = one_key(k, reg=reg)
            dif = repro_diff(qa19_view(r), qa19_view(ref[k]))
            if dif:
                diff_report(k, dif)
            fh.write(json.dumps(r) + '\n')
            fh.flush()
            print(f'done {k} {r["time_s"]} s', flush=True)


def smoke(nbeats):
    """F (bias off, seed 42) and M (bias on, seed 42) on nbeats <= 64 beats: every gate, the full row check with the derived relations,
    the npz write / re-read / full re-check (temporary folder, deleted), the qa19 equivalence against qint_eval.one_key on the same
    beats. Prints gates, shapes, environment, time and memory only (no metric values). The reading code is not run on these rows."""
    global JOINTD
    keepd = JOINTD
    tmpd = tempfile.mkdtemp(prefix='x0m_smoke_')
    rc = 0
    try:
        JOINTD = tmpd
        for k in SMOKE_KEYS:
            torch.cuda.reset_peak_memory_stats()
            r = one_key(k, nbeats=nbeats)
            keep = C.NTEST_MB
            try:
                C.NTEST_MB = nbeats
                t1 = time.time()
                r19 = Q.one_key(k, smoke=True)
                t19 = round(time.time() - t1, 1)
            finally:
                C.NTEST_MB = keep
            dif = repro_diff(qa19_view(r), qa19_view(r19))
            info = dict(key=k, n=r['n'], time_s=r['time_s'], qa19_time_s=t19, peak_gpu_GB=torch.cuda.max_memory_allocated() / 2 ** 30,
                        env=r['env'], gates=r['gates'], qa19_equivalence='PASS' if not dif else f'FAIL {len(dif)} {dif[:5]}',
                        fam=sorted(r['fam']), positions={ks: sorted(rr['pos']) for ks, rr in r['fam'][PRIMARY].items()},
                        joint_keys=sorted(r['joint']), row_check='PASS (incl. derived relations)')
            if k[0] == 'F':
                p = os.path.join(HERE, r['joint_npz']['path'])
                F_ = npz_read(p)
                check_npz(r, F_, r['n'])
                info['npz'] = dict(arrays=len(F_), sha_ok=Q.file_sha(p) == r['joint_npz']['sha256'], check='PASS (re-read from disk)',
                                   dtypes=sorted({str(v.dtype) for v in F_.values()}))
                if not info['npz']['sha_ok']:
                    rc = 1
            print(json.dumps(info), flush=True)
            if dif:
                rc = 1
        return rc
    finally:
        JOINTD = keepd
        shutil.rmtree(tmpd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard', type=int, default=None)
    ap.add_argument('--nshard', type=int, default=None)
    ap.add_argument('--summarize', action='store_true')
    ap.add_argument('--preflight', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--nbeats', type=int, default=64)
    a = ap.parse_args()
    modes = [a.smoke, a.preflight, a.summarize, a.shard is not None or a.nshard is not None]
    if sum(modes) != 1:
        stop('choose exactly one of --smoke, --preflight, --summarize, --shard i --nshard n')
    if a.smoke:
        if not 1 <= a.nbeats <= 64:
            stop('--nbeats: 1 .. 64 (pre-registration discipline)')
        return smoke(a.nbeats)
    if a.preflight:
        preflight()
        return 0
    if a.summarize:
        summarize()
        return 0
    if a.shard is None or a.nshard is None:
        stop('--shard and --nshard are both required')
    run(a.shard, a.nshard)
    return 0


if __name__ == '__main__':
    sys.exit(main())
