"""MODI 2026-12-23 (stream qa25 = X0; merged experiment priority approved 12-23; design = Codex AW2 section 2 row 1, AX 4.3 / 4.7 / 4.8,
PW2 6.2; revised after the Codex plan audit BC): the qa19 K/V-fixed, norm-controlled membrane-query intervention (qint_eval.py,
MIT-BIH) carried over to ETT forecasting. No training. Pre-registration draft:
/home/yschoi/codex_audit_qa16_20261215/parallel_20261223/x0/prereg_draft.md.

Question. In the stored ETTh1 / ETTm1 forecasters of the final recipe (pop LIF (나), input 96, patch 8 / stride 4 = 24 tokens, head wd
10 + dropout 0.1; checkpoint rule (a): best-validation weights), when one earlier normalised input segment changes in the Neocortex
input only, do the queries of the LATER patches change the relative attention scores across hippocampus keys -- score differences, the
order of key pairs, the top key -- while every query keeps its original per-head size, with K / V, the BatchNorm statistics, the queries
of every other position and the window-normalisation statistics fixed? Do the forecasts change when these norm-controlled queries are
injected? (The forecast change of the nc injection contains the relative AND the common part of the score change; only nc_rel feeds the
relative part alone. Neither establishes a mediation share.)

Model facts used (code: layers.SSA_rel_scl q_direct path, forecast_wrap.Forecaster, model.myModel._tokens_mc): x [B, 96, 7] is
normalised per window and channel (mean / std over the 96 steps, not learned; forecast_wrap.forward), channels are folded into rows
(row = window x 7 + channel), the 24 tokens are patch 8 / step 4 with a 4-step end replication pad (token t = normalised steps
[4t, 4t + 8)); the hippocampus input is the token repeated T_h = 4 times, K / V = binary spikes of the hippocampus path only;
q = q_bn(memd) (pre-reset soma membrane of the last Neocortex layer, BN only), real-valued, the same at the 4 steps; one attention
block, heads ETTh1 2 x 16 (embed 32), ETTm1 8 x 8 (embed 64), gamma = embed^-0.5, no relative position bias (pe 0); Z_ti = sum_j
score_tij v_tj (no softmax), then the attention LIF, the per-token rest of the block, the T_h mean and the flat head Linear(24 D -> H)
with position-specific weights, then the window de-normalisation (the window's own mean / std). Data units = the ETT values standardised
with the training split (data_provider StandardScaler), not the raw physical units.

Checkpoints (24): F = rd_pop_lif_memd (stored suites flif-v1-ett-hdrop0.1h96 H96, flif-v1-ett-hdrop0.1 H720 = the rule (a) main-table
runs, raw.txt pinned by sha256 as in summarize_qa21) and M = rd_pop_lif_memd_nml (flif-v1-ett-ordctl), ETTh1 / ETTm1 x H96 / H720 x
seeds 42 / 7 / 2026; model_state/checkpoint.pth = the best-validation weights (train_forecast.py; RESULT mse / mae are measured on them).
Registration manifest qa25_manifest.json (pinned by sha256 below; Codex BC P1-3): per key the RESULT-line, weight, config and data-file
sha256 and the real paths; checked before loading, after the evaluation and at the summary.

Intervention (= causal_eval 'ett', Neocortex input only): segment k = normalised steps [4k, 4k + 4), k = 4, 8, 12, 16, 20; bump
A x sign x sin^2 window (sigma = 1 normalised unit, sign per window and channel from default_rng(1) -- the same sign array for every
source, amplitude and checkpoint of the same sample size; primary A = 0.3, report A = 1.0), added AFTER the window normalisation with
the window's own statistics. It changes tokens S = {k-1, k} on every row (checked bitwise). r = k. Only the LATER queries
(t = r+1 .. 23, lag 1 .. 23 - k) are replaced; the source queries and every earlier query keep their original values.

Query conditions, score metrics, angles, ties, robust reversals, top-1 change, Z change, decomposition (nc_rel / nc_com) and the
matched-angle random rotations are qint_eval's functions, used unchanged (score_block, decomp, query_block, norm_control, rotate,
angle_deg, f32). The hooks subclass qint_eval.Hooks (adds injection counters); the token patch is a counting copy of qint_eval.NeoTok
that also captures the model's own Neocortex input. nc_content is dropped: without the bias it equals nc. 'other' = another window's
original query (same channel, position and head) at least seq_len + pred_len steps away (causal_eval.pick_donors). The random draws:
one generator per (key, family, source, draw), consumed sequentially over the later positions (so rand differs between amplitudes).
Forecast metrics (pm): dz = mean over windows of ||y' - y|| ([H, 7] flattened, data units), dz_rel = dz / the between-window spread
sqrt(mean_i ||y_i - mean y||^2) (= causal_eval.pred_metrics 'ett'); MSE / MAE change (% and absolute) on the subset; direction flips
= forecast points whose sign relative to the last observed value of the window and channel changes, both gaps above 1e-6 (1 + |x_last|)
(robust: 1e-3 (1 + |x_last|)), with the number of windows holding a robust flip; report: per-row change, relative L2 changes, horizon
quarters; the per-window squared-error change for the paired comparison with the random rotations. Head attribution (report): the flat
head is linear (dropout = identity at evaluation), so the nc forecast change is sum_t W_t (f'_t - f_t) x std over the later positions t
(exact in the algebra, checked to rounding).
Gates (every checkpoint, smoke / pregate included; any failure stops): manifest hashes and real paths; whole-test MSE / MAE = RESULT;
own-query forward = plain forward bitwise; zero-change token path = plain forward (forecasts, q, k, v bitwise); the model's own
Neocortex input = the rebuilt tokens bitwise; own-Z forward = plain forward bitwise; one q_bn call, one attention-LIF call and exactly
one injection (query, Z or token, as given) per forward batch; Z rebuilt from (q, k, v) = the attention-LIF input (<= 1e-4 (1 + max|Z|));
every query-given forward: Z unchanged bitwise at positions <= r and = the Z rebuilt from the given queries at the later positions on
256 sampled rows; Z0 + the two parts = the nc forward's attention-LIF input; every forward: head input unchanged bitwise at positions
<= r; K / V and every query before min(S) unchanged bitwise under each intervention; [token, row] change mask = S; nc / rand size
relative error <= 1e-5, rand angle error <= 1e-4 degrees after the float32 rounding; head attribution sum = dy; every captured tensor and
every gate error finite; model state unchanged; M: every later query unchanged bitwise, so all its later query / score / forecast
changes are exactly 0 (except 'other').
usage (classification folder; exactly one mode): python -I -B qint_eval_ett.py --shard i --nshard n | --summarize | --preflight |
--pregate | --smoke [--smoke_key MODEL,DATASET,HORIZON,SEED]
"""
import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from types import SimpleNamespace as NS

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qint_eval as QI  # noqa: E402  (read-only reuse; imports causal_eval, which sets the cuDNN policy)
import causal_eval as CE  # noqa: E402
import cvp_eval as C  # noqa: E402
import order_eval_ordctl as OC  # noqa: E402
from spikingjelly.clock_driven import functional  # noqa: E402

DEV = C.DEV
OUTD = os.path.join(C.FC, 'flif-v1-ett-qint')
REG_TAG = 'exp/nsmt-flif-neo-20261223-qa25-prereg'   # set by the coordinator at registration (snapshot tag of the pre-registration)
MANIFEST = os.path.join(HERE, 'qa25_manifest.json')
MANIFEST_SHA256 = 'a167e28c78285e93cb06df4b8e281b045e5ef3d293257eb36d23211f758ebf7c'                             # sha256 of qa25_manifest.json (make_qa25_manifest.py, 2026-12-23)
AUDIT_CONCAT_SHA256 = '7b838b47bef904b8c589f8897ce2931f1ef01a6850aa5e6cd27889ee0cea9c05'   # Codex BC P1-3, computed independently
DATA_SHA256 = {'ETTh1.csv': 'f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066',     # = summarize_qa21.DATA_SHA
               'ETTm1.csv': '6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e'}
DATA_PROVIDER = os.path.normpath(os.path.join(HERE, '..', 'forecasting', 'data_provider'))
SEEDS = (42, 7, 2026)
DSETS = ('ETTh1', 'ETTm1')
HORIZONS = (96, 720)
CELLS = tuple((ds, pl) for ds in DSETS for pl in HORIZONS)
COND = {'F': 'rd_pop_lif_memd', 'M': 'rd_pop_lif_memd_nml'}
SUITE = {('F', 96): 'flif-v1-ett-hdrop0.1h96', ('F', 720): 'flif-v1-ett-hdrop0.1', ('M', 96): 'flif-v1-ett-ordctl', ('M', 720): 'flif-v1-ett-ordctl'}
TRAIN_SHA = {('F', 96): '8b386324b', ('F', 720): '1bc86ed99', ('M', 96): 'dabcd397f', ('M', 720): 'dabcd397f'}
RAW_SHA256 = {'flif-v1-ett-hdrop0.1h96': '1c46f70667c2998610e1bab70fb74558def72bf235797637a9cfe207fae84f16',   # = summarize_qa21.STORED_ETT
              'flif-v1-ett-hdrop0.1': 'e7d620e526fd34991d3ba1bb4ef3187365fe606d0a9ebe20a73beb02c58425df',      # = summarize_qa21.STORED_ETT
              'flif-v1-ett-ordctl': '372c01f073bcd56a7eb275035090e1c5606c352d365a6f3bf99d120420f64422'}        # computed 2026-12-23 at 6dd0070fc
ARCH = {'ETTh1': dict(dim=32, heads=2, lr=0.0005), 'ETTm1': dict(dim=64, heads=8, lr=0.001)}
KEYS = [(mdl, ds, pl, sd) for mdl in ('F', 'M') for ds, pl in CELLS for sd in SEEDS]
SMOKE_KEYS = (('F', 'ETTh1', 96, 42), ('M', 'ETTh1', 96, 42))
PREGATE_KEYS = (('F', 'ETTm1', 720, 42), ('M', 'ETTm1', 720, 42))   # Codex BC P2-2: first ETTm1 gates before any registered shard
SRC = (4, 8, 12, 16, 20)
NTOK, TH, NCH, SEQ, PATCH, STEP = 24, 4, 7, 96, 8, 4
FAM = (('bump', 0.3), ('bump', 1.0))
PRIMARY = 'bump0.3'
NRAND = QI.NRAND
RANDS = QI.RANDS
QCOND = ('raw', 'nc') + RANDS + ('other',)                       # score / query level (no nc_content: no bias)
PCOND = ('raw', 'nc') + RANDS + ('nc_rel', 'nc_com')              # forecast level
NSAMP, NSMOKE = 1024, 32
NZCHK = 256                                                       # sampled rows of the given-query Z check
MAXSHARD = 4
TOL_NORM, TOL_ANG = QI.TOL_NORM, QI.TOL_ANG
TOL_DIR, TOL_DIR_ROBUST = 1e-6, 1e-3
TOL_METRIC = 2e-6
REL_RTOL, REL_ATOL = 1e-9, 1e-12                                  # derived-relation tolerances (rounding only)
CHUNK = 2048
SKEYS = QI.SKEYS
QKEYS = QI.QKEYS
PKEYS = {'dz', 'dz_rel', 'n', 'dmse_pct', 'dmae_pct', 'dmse', 'dmae', 'dz_row', 'n_row', 'n_rows', 'n_pts', 'n_dirflip', 'n_dirflip_robust',
         'n_win_dirflip_robust', 'rel_norm', 'rel_data', 'dz_hq'}
NHQ = 4                                                           # horizon quarters (report)
GKEYS = {'base_mse_dev', 'base_mae_dev', 'given', 'sham_tok', 'sham_z', 'z_recon_maxabs', 'z_max', 'decomp_maxabs', 'nc_norm_relerr_max',
         'rand_norm_relerr_max', 'rand_ang_err_max_deg', 'head_attr_maxabs', 'zgive_maxabs', 'y_max', 'state_same', 'n_test_all'}
ROWKEYS = {'key', 'suite', 'cond', 'ckpt_sha', 'result_sha256', 'model_sha256', 'config_sha256', 'eval_sha', 'backend', 'n', 'n_rows', 'arch',
           'ident', 'gates', 'base', 'fam', 'pair', 'time_s'}
BASEKEYS = {'q_norm', 'spread', 'mse', 'mae', 'mse_all', 'mae_all'}
IDKEYS = {'n_all', 'ti_sha256', 'donor_sha256', 'sign_sha256'}
SRCKEYS = {'S', 'r', 'tok_change', 'draws', 'pos', 'P', 'pair', 'head_lag'}
SAMEKEYS = ('rows', 'pairs', 'top1_n', 'cen_n', 'zrel_n')          # depend on the original scores only: equal across conditions
BACKEND = CE.BACKEND
SHARD_RE = re.compile(r'^rows-shard(\d+)of(\d+)\.jsonl$')


def stop(msg):
    raise RuntimeError(f'STOP: {msg}')


def fk_of(fam, amp):
    return f'{fam}{amp:g}'


def ntest_all(key):
    """test windows of a cell (Dataset_ETT_* test border minus seq_len and pred_len, + 1); checked against the loader."""
    _, ds, pl, _ = key
    return {'ETTh1': 2880, 'ETTm1': 11520}[ds] - pl + 1              # 4 test months of hourly / 15-min steps (+ seq_len - seq_len)


def sha_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


def sha_arr(a, dt):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a, dtype=dt)).tobytes()).hexdigest()


def close(a, b, rtol=REL_RTOL, atol=REL_ATOL):
    return abs(a - b) <= atol + rtol * max(abs(a), abs(b))


def fin(t, what):
    """every element finite (Codex BC P2-4)"""
    if not bool(torch.isfinite(t).all()):
        stop(f'non-finite values in {what}')
    return t


def fmax(acc, x, what):
    """max of gate errors that refuses NaN / Inf (max(acc, nan) would silently keep acc; Codex BC P2-4)"""
    if not math.isfinite(x):
        stop(f'non-finite gate error {what}: {x}')
    return max(acc, x)


# ---------------------------------------------------------------------------------------------------------------- sample
def sample_idx(n_all, smoke=False):
    """the evaluation windows: 1024 evenly spaced test windows (= causal_eval / cvp_eval ETT); smoke / pregate: 32 of them."""
    ti = torch.as_tensor(np.unique(np.linspace(0, n_all - 1, min(NSAMP, n_all)).round().astype(int)))
    if smoke:
        ti = ti[::max(1, len(ti) // NSMOKE)][:NSMOKE]
    return ti


def sign_array(nw):
    """the intervention signs of causal_eval.intervene('ett') for nw windows (float32 [nw, 7]; reused by every source / amplitude)"""
    return np.random.default_rng(1).choice([-1., 1.], size=(nw, NCH)).astype(np.float32)


_ID = {}


def ident_of(key, n_exp):
    """identification of the sample, donors and intervention signs of a row (recomputed by the judge from the key alone; cached)."""
    ck = (tuple(key), n_exp)
    if ck not in _ID:
        _ID[ck] = _ident(key, n_exp)
    return dict(_ID[ck])


def _ident(key, n_exp):
    if n_exp not in (NSAMP, NSMOKE):
        stop(f'{key}: sample size {n_exp}')
    n_all = ntest_all(key)
    ti = sample_idx(n_all, smoke=n_exp == NSMOKE)
    if len(ti) != n_exp:
        stop(f'{key}: sample {len(ti)} != {n_exp}')
    don = CE.pick_donors('ett', ti, 2, SEQ + key[2])
    return dict(n_all=n_all, ti_sha256=sha_arr(ti.numpy(), '<i8'), donor_sha256=sha_arr(don.numpy(), '<i8'),
                sign_sha256=sha_arr(sign_array(n_exp), '<f4'))


def seed_for(key, fk, k, draw):
    return int(hashlib.sha256(f'qint_ett|{tuple(key)}|{fk}|{k}|{draw}'.encode()).hexdigest()[:15], 16)


def draw_seeds(key, fk, k):
    return [seed_for(key, fk, k, i) for i in range(NRAND)]


def gen_for(key, fk, k, draw):
    return torch.Generator().manual_seed(seed_for(key, fk, k, draw))


# ------------------------------------------------------------------------------------------------------------ provenance
def reg_sha():
    return QI.git('rev-parse', '--short=9', f'{REG_TAG}^{{commit}}')


def eval_code_paths():
    """the folders whose code the evaluation can import: this folder, the forecasting data_provider and the folder of every module
    already imported from this repository (Codex BC P1-6)."""
    top = QI.git('rev-parse', '--show-toplevel')
    if not top:
        stop('git rev-parse --show-toplevel failed')
    top = os.path.realpath(top)
    paths = {os.path.realpath(HERE), os.path.realpath(DATA_PROVIDER)}
    for mod in list(sys.modules.values()):
        f = getattr(mod, '__file__', None)
        if f:
            f = os.path.realpath(f)
            if f.startswith(top + os.sep):
                paths.add(os.path.dirname(f))
    return sorted(paths)


def status_paths(ln):
    """the path(s) of one `git status --porcelain` v1 line: both names of a rename / copy, C-style quotes removed (names with spaces)."""
    p = ln[3:]
    parts = p.split(' -> ') if ' -> ' in p else [p]
    return [s[1:-1] if len(s) >= 2 and s[0] == s[-1] == '"' else s for s in parts]


def dirty_eval_code(paths=None, cwd=HERE):
    """uncommitted / untracked .py / .sh files in the evaluation's code folders (either name of a rename counts); a failing git status
    stops."""
    paths = eval_code_paths() if paths is None else paths
    r = subprocess.run(['git', '-C', cwd, 'status', '--porcelain', '--untracked-files=all', '--', *paths], capture_output=True, text=True)
    if r.returncode != 0:
        stop(f'git status failed ({r.returncode}): {r.stderr.strip()[:200]}')
    return [ln for ln in r.stdout.splitlines() if any(s.rstrip().endswith(('.py', '.sh')) for s in status_paths(ln))]


def require_registered():
    rs = reg_sha()
    if rs is None or C.EVAL_SHA != rs:
        stop(f'evaluation commit {C.EVAL_SHA} is not the registration tag {REG_TAG} ({rs})')
    head = QI.git('rev-parse', '--short=9', 'HEAD')
    if head != rs:
        stop(f'HEAD {head} is not the registration tag {REG_TAG} ({rs})')
    bad = dirty_eval_code()
    if bad:
        stop(f'uncommitted code: {bad[:5]}')
    return rs


def kv_line(ln):
    toks = ln.split()[1:]
    ks = [t.split('=', 1)[0] for t in toks]
    if len(ks) != len(set(ks)) or any('=' not in t for t in toks):
        stop(f'RESULT line with duplicate / malformed fields: {ln[:80]}')
    return dict(t.split('=', 1) for t in toks)


_RAW = {}


def raw_rows(suite):
    """strict read of a pinned stored raw.txt: sha256 = RAW_SHA256, RESULT lines only (no SKIP), no duplicate field."""
    if suite not in _RAW:
        p = os.path.join(C.FC, suite, 'raw.txt')
        if not os.path.isfile(p) or QI.file_sha(p) != RAW_SHA256[suite]:
            stop(f'{p}: missing or content differs from the pinned sha256')
        out = []
        for i, ln in enumerate(open(p), 1):
            if not ln.strip():
                continue
            if not ln.startswith('RESULT '):
                stop(f'{suite}:{i}: not a RESULT line ({ln[:40]!r})')
            out.append((ln.rstrip('\n'), kv_line(ln)))
        _RAW[suite] = out
    return _RAW[suite]


def result_row(key):
    """(suite, raw line, row dict) of a key: exactly one RESULT row, the recipe (order_eval_ordctl.recipe_row), the training sha, a run
    folder of the suite with the _nope tag (and _nomem exactly for M)."""
    mdl, ds, pl, seed = key
    suite = SUITE[(mdl, pl)]
    hit = [(ln, d) for ln, d in raw_rows(suite) if d.get('cond') == COND[mdl] and d.get('ds') == ds and d.get('pl') == str(pl)
           and d.get('seed') == str(seed)]
    if len(hit) != 1:
        stop(f'{key}: {len(hit)} RESULT rows in {suite}')
    ln, d = hit[0]
    OC.recipe_row(d, f'{suite} {key}')
    if d.get('exp') != 'nsmt_flif_v1_ett_dual' or d.get('sha') != TRAIN_SHA[(mdl, pl)] or 'kdw' in d:
        stop(f'{key}: exp / training sha {d.get("exp")} {d.get("sha")}')
    base = os.path.basename(d['dir'])
    if f'/{suite}/' not in d['dir'] or '_nope' not in base or (('_nomem' in base) != (mdl == 'M')) or f'seed{seed}_' not in base:
        stop(f'{key}: run folder {d["dir"]}')
    for k in ('mse', 'mae'):
        x = float(d[k])
        if not (math.isfinite(x) and x > 0):
            stop(f'{key}: RESULT {k} {d[k]}')
    return suite, ln, d


def ckpt_files(d):
    ms = os.path.join(d['dir'], 'model_state')
    ck, cf = os.path.join(ms, 'checkpoint.pth'), os.path.join(ms, 'config.pt')
    if not (os.path.isfile(ck) and os.path.isfile(cf)):
        stop(f'{d["dir"]}: missing checkpoint.pth / config.pt')
    return ck, cf


# -------------------------------------------------------------------------------------------------------------- manifest
MANKEYS = {'key', 'suite', 'raw_sha256', 'result_sha256', 'dir', 'checkpoint', 'checkpoint_real', 'weight_sha256', 'config', 'config_real',
           'config_sha256', 'data', 'data_real', 'data_sha256'}


def concat_sha(entries):
    """sha256 of the lines 'model dataset horizon seed weight_sha256 config_sha256' + LF in KEYS order (Codex BC P1-3 format)."""
    by = {tuple(e['key']): e for e in entries}
    return sha_text(''.join(f'{m} {ds} {pl} {sd} {by[(m, ds, pl, sd)]["weight_sha256"]} {by[(m, ds, pl, sd)]["config_sha256"]}\n'
                            for m, ds, pl, sd in KEYS))


_MAN = {}


def manifest(path=MANIFEST, pin=None):
    """the registration manifest, fail-closed: file sha256 = MANIFEST_SHA256, strict JSON, the 24 keys in KEYS order with exactly the
    manifest fields, the suite / raw pins of this module, the concatenated weight / config hash = Codex BC's value."""
    pin = MANIFEST_SHA256 if pin is None else pin
    if path not in _MAN:
        if not os.path.isfile(path) or QI.file_sha(path) != pin:
            stop(f'{path}: missing or content differs from the pinned sha256 {pin}')
        m = CE.loads_strict(open(path).read())
        if set(m) != {'note', 'concat_sha256', 'keys'} or not isinstance(m['keys'], list):
            stop(f'{path}: manifest fields {sorted(m)}')
        if [tuple(e.get('key', ())) for e in m['keys']] != KEYS:
            stop(f'{path}: keys {[e.get("key") for e in m["keys"]]}')
        for e in m['keys']:
            k = tuple(e['key'])
            if set(e) != MANKEYS or e['suite'] != SUITE[(k[0], k[2])] or e['raw_sha256'] != RAW_SHA256[e['suite']]:
                stop(f'{path}: entry {k}')
            for f in ('result_sha256', 'weight_sha256', 'config_sha256', 'data_sha256'):
                if not (isinstance(e[f], str) and len(e[f]) == 64 and all(ch in '0123456789abcdef' for ch in e[f])):
                    stop(f'{path}: {k} {f}')
            if e['data_sha256'] != DATA_SHA256[f'{k[1]}.csv'] or os.path.basename(e['data']) != f'{k[1]}.csv':
                stop(f'{path}: {k} data file {e["data"]}')
        if m['concat_sha256'] != concat_sha(m['keys']) or m['concat_sha256'] != AUDIT_CONCAT_SHA256:
            stop(f'{path}: concatenated hash {m["concat_sha256"]} (recomputed {concat_sha(m["keys"])}, Codex BC {AUDIT_CONCAT_SHA256})')
        _MAN[path] = {tuple(e['key']): e for e in m['keys']}
    return _MAN[path]


def check_files(key, line, d, a=None):
    """the key's RESULT line, run folder, checkpoint / config paths, real paths and file sha256 = the manifest (and, given the config a,
    the data file the loader reads); returns (checkpoint, config)."""
    e = manifest()[tuple(key)]
    ck, cf = ckpt_files(d)
    got = dict(result_sha256=sha_text(line), dir=d['dir'], checkpoint=ck, checkpoint_real=os.path.realpath(ck), config=cf,
               config_real=os.path.realpath(cf), weight_sha256=QI.file_sha(ck), config_sha256=QI.file_sha(cf))
    if a is not None:
        data = os.path.join(a.root_path, a.data_path)
        got.update(data=data, data_real=os.path.realpath(data), data_sha256=QI.file_sha(data) if os.path.isfile(data) else None)
    bad = {k: (v, e[k]) for k, v in got.items() if v != e[k]}
    if bad:
        stop(f'{key}: differs from the registration manifest: {bad}')
    return ck, cf


def build(key, d):
    """order_eval_ordctl.build (checkpoint.pth = the best-validation weights, strict load, flat head, head_dropout 0.1, head wd 10) +
    the config / structure this evaluation assumes."""
    mdl, ds, pl, seed = key
    m, body, a = OC.build(d['dir'])
    want = dict(data=ds, pred_len=pl, seq_len=SEQ, seed=seed, patience=10, val_per_epoch=4, patch_size=PATCH, embed_dim=ARCH[ds]['dim'],
                num_heads=ARCH[ds]['heads'], lr=ARCH[ds]['lr'], neo_neuron='pop_lif', neo_readout='memd', neo_res='ms', ssa_pe=0,
                fc_head='flat', time_num_layers=2, model='myModel', data_path=f'{ds}.csv')
    bad = {k: getattr(a, k, None) for k, v in want.items() if getattr(a, k, None) != v}
    if bad or bool(a.neo_memoryless) != (mdl == 'M') or bool(getattr(a, 'neo_shuffle', False)) or float(a.head_wd) != 10. \
            or abs(float(a.head_dropout) - 0.1) > 1e-12 or not bool(getattr(a, 'hippo_xattn', False)):
        stop(f'{key}: config {bad} memoryless {a.neo_memoryless} shuffle {getattr(a, "neo_shuffle", None)} head {a.head_wd} {a.head_dropout}')
    if m.kind != 'dual' or m.head_kind != 'flat' or m.prefix_len or m.num_patches != NTOK or m.pred_len != pl or m.training or m.head_drop.training:
        stop(f'{key}: forecaster {m.kind} {m.head_kind} prefix {m.prefix_len} tokens {m.num_patches}')
    check_body(key, body, mdl)
    return m, body, a, body.data_block[0].ssa


def check_body(key, body, mdl):
    ds = key[1]
    if int(body.patch_size) != PATCH or int(body.stride) != STEP or int(body.num_patches) != NTOK or int(getattr(body, 'token_lpad', 0)) \
            or int(getattr(body, 'T_h', 0)) != TH or bool(body.neo_memoryless) != (mdl == 'M'):
        stop(f'{key}: tokens patch {body.patch_size} step {body.stride} N {body.num_patches} T_h {getattr(body, "T_h", None)}')
    for k in ('neo_late_fuse', 'neo_qpos', 'neo_from_hippo', 'neo_current', 'no_neo', 'hippo_only', 'hippo_ssa', 'neo_query_u0', 'neo_trep'):
        if getattr(body, k, False):
            stop(f'{key}: body.{k} set')
    if getattr(body, 'neo_shuffle', None) is not None or getattr(body, 'token_shuffle', None) is not None or getattr(body, 'res_mode', None) != 'iand' \
            or body.neo_res != 'ms' or len(body.data_block) != 1 or getattr(body, 'neo_band', 'none') != 'none':
        stop(f'{key}: shuffle / res_mode / band / {len(body.data_block)} blocks')
    s = body.data_block[0].ssa
    dim, H = ARCH[ds]['dim'], ARCH[ds]['heads']
    if not (getattr(s, 'q_direct', False) and not getattr(s, 'q_per_step', False) and not getattr(s, 'late_fuse', False)
            and s.score == 'dot' and not s.kv_cat and s.attn_bn is None and not getattr(s, 'attn_window', 0) and s.q_from_kv
            and not s.pe and s.num_heads == H and math.isfinite(s.scale) and abs(s.scale - dim ** -0.5) < 1e-12 and s.q_bn.num_features == dim):
        stop(f'{key}: attention block is not the direct-query form assumed here')
    if s.q_bn.training:
        stop('not in eval mode')


# --------------------------------------------------------------------------------------------------------------- forward
class Hooks(QI.Hooks):
    """qint_eval.Hooks + counters: q_bn calls (nq, inherited), query injections (ngive), attention-LIF calls (nz) and Z injections (ngivez)."""
    def __init__(self, ssa):
        super().__init__(ssa)
        self.ngive = self.nz = self.ngivez = 0

    def _q(self, mod, inp, out):
        if self.mode == 'give':
            self.ngive += 1
        return super()._q(mod, inp, out)

    def _z(self, mod, inp):
        self.nz += 1
        if self.givez_batch is not None:
            self.ngivez += 1
        return super()._z(mod, inp)


class NeoTok:
    """qint_eval.NeoTok (body.neo_forward runs on ctx['tok'] when given; neo_memoryless untouched) + a substitution counter and, with
    ctx['capture'], a copy of the Neocortex input the model formed itself."""
    def __init__(self, body):
        self.body, self.ctx, self.nsub, self.ncall, self.own = body, {}, 0, 0, None

    def __enter__(self):
        b, orig = self.body, type(self.body).neo_forward.__get__(self.body)

        def nf(neo_in, org_seq=None):
            self.ncall += 1
            t = self.ctx.get('tok')
            if t is not None:
                if t.shape != neo_in.shape:
                    stop(f'tokens {tuple(t.shape)} vs {tuple(neo_in.shape)}')
                neo_in = t
                self.nsub += 1
            elif self.ctx.get('capture'):
                self.own = neo_in.detach().clone()
            return orig(neo_in, org_seq)
        b.neo_forward = nf
        return self

    def __exit__(self, *exc):
        self.body.__dict__.pop('neo_forward', None)
        return False


class HeadCap:
    """capture the flat head's input [rows, N * D] (= the T_h-mean hippocampus spikes; dropout is the identity at evaluation)."""
    def __init__(self, m):
        self.m, self.on, self.cap = m, False, []

    def __enter__(self):
        self.h = self.m.head.register_forward_pre_hook(self._f)
        return self

    def _f(self, mod, inp):
        if self.on:
            self.cap.append(inp[0].detach().clone())
        return None

    def __exit__(self, *exc):
        self.h.remove()
        return False


def dev_of(mod):
    return next(mod.parameters()).device


@torch.no_grad()
def forward(m, body, hk, nt, X, D=None, give=None, givez=None, want=(), hc=None, tokcheck=False):
    """forecasts [n, H, 7] (float64, CPU) and the captured tensors (rows = window x 7 + channel, on the model's device) for windows
    X [n, 96, 7]; D = additive change of the normalised Neocortex input [n, 96, 7]; give = queries [rows, N, C] float32; givez =
    attention-LIF input [T, rows, N, C] float32; hc = HeadCap (captures the head input); tokcheck: the model's own Neocortex input must
    equal causal_eval.tokens bitwise. Per batch: exactly one q_bn call, one attention-LIF call, one Neocortex call and exactly one
    injection of each given kind (none of the others)."""
    bs = C.BATCH['ett']
    dev = dev_of(m)
    if give is not None and 'q' in want:
        stop('q cannot be captured while given')
    if givez is not None and 'z' in want:
        stop('z cannot be captured while given')
    if tokcheck and D is not None:
        stop('token check runs on the plain input')
    hk.want, hk.cap = set(want), {}
    hk.mode = 'give' if give is not None else 'cap'
    if hc is not None:
        hc.on, hc.cap = True, []
    ys = []
    nch = X.shape[2]
    for s in range(0, len(X), bs):
        xb = X[s:s + bs].to(dev)
        r0, r1 = s * nch, min(s + bs, len(X)) * nch
        nt.ctx['tok'] = CE.tokens('ett', body, xb, D[s:s + bs].to(dev)) if D is not None else None
        nt.ctx['capture'] = tokcheck
        hk.give_batch = give[r0:r1].to(dev) if give is not None else None
        hk.givez_batch = givez[:, r0:r1].to(dev) if givez is not None else None
        c0 = (hk.nq, hk.ngive, hk.nz, hk.ngivez, nt.nsub, nt.ncall)
        functional.reset_net(m)
        y = m(xb)
        functional.reset_net(m)
        c1 = (hk.nq, hk.ngive, hk.nz, hk.ngivez, nt.nsub, nt.ncall)
        dc = tuple(b - a for a, b in zip(c0, c1))
        want_c = (1, int(give is not None), 1, int(givez is not None), int(D is not None), 1)
        if dc != want_c:
            stop(f'per-batch calls (q_bn, query injections, attention LIF, Z injections, token substitutions, Neocortex) {dc} != {want_c}')
        if tokcheck:
            own, nt.own = nt.own, None
            if own is None or not torch.equal(own, CE.tokens('ett', body, xb)):
                stop("the model's own Neocortex input differs from causal_eval.tokens")
        ys.append(fin(y.detach().double().cpu(), 'forecasts'))
    nt.ctx['tok'], nt.ctx['capture'] = None, False
    hk.mode, hk.give_batch, hk.givez_batch = 'cap', None, None
    cap = {}
    for n, v in hk.cap.items():
        cap[n] = fin(torch.cat(v, 0) if n == 'q' else torch.cat(v, 1), f'captured {n}')
    if hc is not None:
        hc.on = False
        cap['f'] = fin(torch.cat(hc.cap, 0), 'head input')
        hc.cap = []
    return torch.cat(ys, 0), cap


@torch.no_grad()
def tok_mask(body, X, D, S):
    """the [token, row] change mask of the Neocortex input tokens under D must equal S on every row and nothing else; returns the mean
    token-change norm over S."""
    bs = C.BATCH['ett']
    dev = dev_of(body)
    tn, cnt = 0., 0
    for s in range(0, len(X), bs):
        xb, db = X[s:s + bs].to(dev), D[s:s + bs].to(dev)
        ta, tb = CE.tokens('ett', body, xb), CE.tokens('ett', body, xb, db)
        ch = (ta != tb).flatten(2).any(-1)                          # [N, rows]
        exp = torch.zeros_like(ch)
        exp[S] = True
        if not torch.equal(ch, exp):
            stop(f'token change mask differs from S = {S} (changed tokens {sorted({int(t) for t in torch.nonzero(ch.any(1)).flatten()})}, '
                 f'rows with a missing S token {int((~ch[S]).any(0).sum())})')
        dn = (tb - ta).double().flatten(2).norm(dim=-1)
        tn += float(dn[S].mean(0).sum())
        cnt += dn.shape[1]
    return tn / cnt


# ------------------------------------------------------------------------------------------------------------- metrics
def heads(t, H):
    """[..., C] -> [..., H, C / H] (head-major channels, as SSA_rel_scl)"""
    return t.reshape(*t.shape[:-1], H, t.shape[-1] // H)


def score_block_chunked(q, qc, K, V, Bt, gamma, chunk=CHUNK):
    """qint_eval.score_block summed over row chunks (dim 0 of q / qc, dim 1 of K / V): counts exact, float sums equal up to the
    summation order (checked with a tolerance)."""
    out = None
    for a in range(0, q.shape[0], chunk):
        r = QI.score_block(q[a:a + chunk], qc[a:a + chunk], K[:, a:a + chunk], V[:, a:a + chunk], Bt, gamma)
        out = r if out is None else {k: out[k] + r[k] for k in out}
    return out


def decomp_chunked(q, qc, K, V, Bt, gamma, chunk=CHUNK):
    a_, b_ = [], []
    for a in range(0, q.shape[0], chunk):
        x, y = QI.decomp(q[a:a + chunk], qc[a:a + chunk], K[:, a:a + chunk], V[:, a:a + chunk], Bt, gamma)
        a_.append(x)
        b_.append(y)
    return torch.cat(a_, 1), torch.cat(b_, 1)


def zrebuild(Qr, Kr, Vr, H, gamma, t0):
    """Z [T, b, N - t0, C] (float64) of the query positions t0.. rebuilt from queries Qr [b, N, C] and spikes Kr / Vr [T, b, H, N, dh]."""
    q = heads(Qr.double(), H)[:, t0:]                                   # [b, n, H, dh]
    S_ = gamma * torch.einsum('bihd,tbhjd->tbhij', q, Kr)
    return torch.einsum('tbhij,tbhjd->tbihd', S_, Vr).reshape(Kr.shape[0], Kr.shape[1], q.shape[1], -1)


def rows_of(y):
    """[n, H, C] -> [n * C, H] (row = window x C + channel)"""
    return y.permute(0, 2, 1).reshape(-1, y.shape[1])


def pm(z0, zc, Y, xlast, mu):
    """forecast change from z0 to zc ([n, H, C] float64, data units); Y the targets, xlast [n, C] the last observed input value, mu
    [n, C] the window means of the de-normalisation. Returns (metrics dict, per-window squared-error change [n] for the paired
    comparison). dz, dz_rel, n, dmse_pct, dmae_pct = causal_eval.pred_metrics('ett'). Report-only extras (AX 4.3 item 6): rel_norm =
    mean over rows of ||dy|| / ||y - mu|| (the relative L2 change in the normalised output space: the window std cancels), rel_data =
    mean over windows of ||dy|| / ||y|| (data units, level included), dz_hq = dz / spread within each horizon quarter;
    n_win_dirflip_robust = windows with at least one robust direction flip (Codex BC P2-6)."""
    P = CE.pred_metrics('ett', z0, zc, Y)
    Yd = Y.double()
    e0, ec = (z0 - Yd) ** 2, (zc - Yd) ** 2
    P['dmse'] = float(ec.mean() - e0.mean())
    P['dmae'] = float((zc - Yd).abs().mean() - (z0 - Yd).abs().mean())
    d, y0 = rows_of(zc - z0), rows_of(z0)
    den = (y0 - y0.mean(1, keepdim=True)).norm(dim=1)
    ok = den > 1e-9
    P['dz_row'] = float((d.norm(dim=1)[ok] / den[ok]).sum() / max(int(ok.sum()), 1))
    P['n_row'], P['n_rows'] = int(ok.sum()), int(d.shape[0])
    ref = xlast.double()[:, None, :]
    g0, g1 = z0 - ref, zc - ref
    tol, tolr = TOL_DIR * (1 + ref.abs()), TOL_DIR_ROBUST * (1 + ref.abs())
    fl = (g0.abs() > tol) & (g1.abs() > tol) & (g0 * g1 < 0)
    flr = fl & (g0.abs() > tolr) & (g1.abs() > tolr)
    P['n_pts'], P['n_dirflip'], P['n_dirflip_robust'] = int(z0.numel()), int(fl.sum()), int(flr.sum())
    P['n_win_dirflip_robust'] = int(flr.flatten(1).any(1).sum())
    dn = rows_of(z0 - mu.double()[:, None, :]).norm(dim=1)
    okn = dn > 1e-9
    P['rel_norm'] = float((d.norm(dim=1)[okn] / dn[okn]).sum() / max(int(okn.sum()), 1))
    dw, yw = (zc - z0).flatten(1).norm(dim=1), z0.flatten(1).norm(dim=1)
    okw = yw > 1e-9
    P['rel_data'] = float((dw[okw] / yw[okw]).sum() / max(int(okw.sum()), 1))
    hq = []
    for idx in torch.tensor_split(torch.arange(z0.shape[1]), NHQ):
        if len(idx) == 0:
            hq.append(0.)
            continue
        a, b = z0[:, idx], zc[:, idx]
        spr = float(torch.sqrt(((a - a.mean(0)) ** 2).sum((1, 2)).mean()))
        dq = float((b - a).flatten(1).norm(dim=1).mean())
        hq.append(dq / spr if spr > 0 else (0. if dq == 0 else float('inf')))
    P['dz_hq'] = hq
    return P, (ec - e0).mean((1, 2))


def window_stats(X, dev=DEV):
    """the de-normalisation statistics of forecast_wrap.forward, per window and channel ([n, C]; same operations in float32)"""
    x = X.to(dev)
    means = x.mean(1, keepdim=True)
    xc = x - means
    sd = torch.sqrt(torch.var(xc, dim=1, keepdim=True, unbiased=False) + 1e-5)
    return means[:, 0].double().cpu(), sd[:, 0].double().cpu()


def head_attr(W, f0, f1, later, sd, pl, nch):
    """flat-head attribution of the forecast change: W [H, N * D], f0 / f1 [rows, N * D]; per later position t the contribution
    W_t (f1_t - f0_t) x std (data units). Returns (per-position mean contribution norm over windows ([n, H, C] flattened), the summed
    change [n, H, C])."""
    N = NTOK
    D = W.shape[1] // N
    Wd = W.double().reshape(pl, N, D)
    df = (f1.double() - f0.double()).reshape(-1, N, D)
    tot = torch.zeros(df.shape[0], pl, dtype=torch.float64, device=df.device)
    norms = []
    sdr = sd.reshape(-1).to(df.device)                                 # [rows]
    for t in later:
        c = df[:, t] @ Wd[:, t].T                                       # [rows, H] normalised units
        tot += c
        cw = (c * sdr[:, None]).reshape(-1, nch, pl)                    # [n, C, H] data units
        norms.append(float(cw.flatten(1).norm(dim=1).mean()))
    if bool((df[:, [t for t in range(N) if t not in later]] != 0).any()):
        stop('head input changed at a position that is not later')
    dy = (tot * sdr[:, None]).reshape(-1, nch, pl).permute(0, 2, 1)     # [n, H, C]
    return norms, dy.cpu()


def head_same_before(f, F0, r, where):
    """the head input of a forward must equal the plain one bitwise at the positions 0..r (all later-only injections)."""
    D = F0.shape[1] // NTOK
    if not torch.equal(f.reshape(-1, NTOK, D)[:, :r + 1], F0.reshape(-1, NTOK, D)[:, :r + 1]):
        stop(f'{where}: head input changed at a position <= r')


def base_of(z0, Yt, Qh):
    return dict(q_norm=[float(Qh[:, t].norm(dim=-1).mean()) for t in range(NTOK)],
                spread=float(torch.sqrt(((z0 - z0.mean(0)) ** 2).sum((1, 2)).mean())),
                mse=float(((z0 - Yt.double()) ** 2).mean()), mae=float((z0 - Yt.double()).abs().mean()))


# ------------------------------------------------------------------------------------------------------------------ core
def core(key, m, body, ssa, Xt, Yt, ti):
    """the interventions, the query conditions and every metric for one model on the windows Xt (subset positions ti); returns (base,
    fam, pair, gate errors). Used by one_key and, with a random model and random inputs, by the cost / memory benchmark."""
    mdl, ds, pl, seed = key
    dev = dev_of(m)
    nw = len(Xt)
    nr = nw * NCH
    H = ARCH[ds]['heads']
    dim = ARCH[ds]['dim']
    gamma = float(ssa.scale)
    xlast = Xt[:, -1, :]
    mu, sd = window_stats(Xt, dev)
    errs = dict(nc_norm_relerr_max=0., rand_norm_relerr_max=0., rand_ang_err_max_deg=0., decomp_maxabs=0., head_attr_maxabs=0.,
                zgive_maxabs=0.)
    W = m.head.weight.detach()
    fam_out, pair_out = {}, {}
    zrows = torch.unique(torch.linspace(0, nr - 1, min(NZCHK, nr)).round().long()).to(dev)
    with Hooks(ssa) as hk, NeoTok(body) as nt, HeadCap(m) as hc:
        z0, cap = forward(m, body, hk, nt, Xt, want=('q', 'k', 'v', 'z'), hc=hc, tokcheck=True)
        Q, K, V, Zc, F0 = cap['q'], cap['k'], cap['v'], cap['z'], cap['f']
        del cap
        if (Q.shape != (nr, NTOK, dim) or K.shape != (TH, nr, NTOK, dim) or V.shape != K.shape or Zc.shape != K.shape
                or F0.shape != (nr, NTOK * dim) or z0.shape != (nw, pl, NCH)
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
        Kh = heads(K.double(), H).permute(0, 1, 3, 2, 4).contiguous()        # [T, rows, H, N, dh]
        Vh = heads(V.double(), H).permute(0, 1, 3, 2, 4).contiguous()
        Qh = heads(Q.double(), H)                                              # [rows, N, H, dh]
        zmax = float(Zc.abs().max())
        zerr = 0.
        for a0 in range(0, nr, CHUNK):
            Zr = zrebuild(Q[a0:a0 + CHUNK], Kh[:, a0:a0 + CHUNK], Vh[:, a0:a0 + CHUNK], H, gamma, 0)
            zerr = fmax(zerr, float((Zr - Zc[:, a0:a0 + CHUNK].double()).abs().max()), 'Z reconstruction')
            del Zr
        g = dict(given=0.0, sham_tok=0.0, sham_z=0.0, z_recon_maxabs=zerr, z_max=zmax, y_max=float(z0.abs().max()))
        if zerr > 1e-4 * (1 + zmax):
            stop(f'{key}: Z reconstruction error {zerr}')
        tol_z = 1e-4 * (1 + zmax)
        donor_w = CE.pick_donors('ett', ti, 2, SEQ + pl)                       # subset positions, >= seq_len + pred_len away
        donor = (donor_w[:, None] * NCH + torch.arange(NCH)[None]).reshape(-1).to(dev)
        zero_b = torch.zeros(H, NTOK, dtype=torch.float64, device=dev)
        base = base_of(z0, Yt, Qh)
        for fam, amp in FAM:
            fk = fk_of(fam, amp)
            rows = {}
            pacc = torch.zeros(nw, dtype=torch.float64)
            for k in SRC:
                Dk = CE.intervene('ett', Xt, k, fam, amp, 1.0, None)
                S = [k - 1, k]
                r = k
                later = list(range(r + 1, NTOK))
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
                Q2h = heads(Q2.double(), H)
                seeds = draw_seeds(key, fk, k)
                gens = [torch.Generator().manual_seed(sv) for sv in seeds]
                Qg = {c: Q.clone() for c in ('raw', 'nc') + RANDS}
                Qg['raw'][:, r + 1:] = Q2[:, r + 1:]
                Zrel, Zcom = Zc.clone(), Zc.clone()
                dZ, pos = {}, {}
                for t in later:
                    q, q2 = Qh[:, t], Q2h[:, t]
                    qn = fin(QI.f32(QI.norm_control(q, q2)), 'nc query')
                    qrs = [fin(QI.f32(QI.rotate(q, q2, gg)), 'rand query') for gg in gens]
                    qo = fin(QI.f32(q.norm(dim=-1, keepdim=True) * Qh[donor, t] / Qh[donor, t].norm(dim=-1, keepdim=True)), 'other query')
                    n1 = q.norm(dim=-1)
                    errs['nc_norm_relerr_max'] = fmax(errs['nc_norm_relerr_max'], float((qn.norm(dim=-1) / n1 - 1).abs().max()), 'nc size')
                    a2 = QI.angle_deg(q, q2)
                    for qr in qrs:
                        errs['rand_norm_relerr_max'] = fmax(errs['rand_norm_relerr_max'], float((qr.norm(dim=-1) / n1 - 1).abs().max()), 'rand size')
                        errs['rand_ang_err_max_deg'] = fmax(errs['rand_ang_err_max_deg'], float((QI.angle_deg(q, qr) - a2).abs().max()), 'rand angle')
                    Qg['nc'][:, t] = qn.reshape(nr, dim).float()
                    for i, qr in enumerate(qrs):
                        Qg[RANDS[i]][:, t] = qr.reshape(nr, dim).float()
                    zr_, zc_ = decomp_chunked(q, qn, Kh, Vh, zero_b, gamma)
                    fin(zr_, 'relative part')
                    fin(zc_, 'common part')
                    dZ[t] = (zr_ + zc_).reshape(TH, nr, dim)
                    Zrel[:, :, t] = (Zc[:, :, t].double() + zr_.reshape(TH, nr, dim)).float()
                    Zcom[:, :, t] = (Zc[:, :, t].double() + zc_.reshape(TH, nr, dim)).float()
                    del zr_, zc_
                    qc_all = dict(raw=q2, nc=qn, other=qo, **{RANDS[i]: qr for i, qr in enumerate(qrs)})
                    sb = {c: score_block_chunked(q, qc_all[c], Kh, Vh, zero_b, gamma) for c in QCOND}
                    pos[str(t)] = dict(lag=t - r, q={c: QI.query_block(q, qc_all[c]) for c in QCOND}, s=sb)
                P, dse = {}, {}
                hl = None
                for c in ('raw', 'nc') + RANDS:
                    zc, capn = forward(m, body, hk, nt, Xt, give=Qg[c], want=('k', 'v', 'z'), hc=hc)
                    if not (torch.equal(capn['k'], K) and torch.equal(capn['v'], V)):
                        stop(f'{key} {fk} k {k} {c}: K / V changed in a query-given forward')
                    Zn = capn['z']
                    if not torch.equal(Zn[:, :, :r + 1], Zc[:, :, :r + 1]):
                        stop(f'{key} {fk} k {k} {c}: Z changed at a position <= r')
                    Zs = zrebuild(Qg[c][zrows], Kh[:, zrows], Vh[:, zrows], H, gamma, r + 1)
                    errs['zgive_maxabs'] = fmax(errs['zgive_maxabs'], float((Zs - Zn[:, zrows, r + 1:].double()).abs().max()), 'given-query Z')
                    del Zs
                    head_same_before(capn['f'], F0, r, f'{key} {fk} k {k} {c}')
                    if c == 'nc':
                        Znd = Zn.double()
                        e = 0.
                        for t, dz_ in dZ.items():
                            e = fmax(e, float((Zc[:, :, t].double() + dz_ - Znd[:, :, t]).abs().max()), 'decomposition')
                        errs['decomp_maxabs'] = fmax(errs['decomp_maxabs'], e, 'decomposition')
                        hl, dyh = head_attr(W, F0, capn['f'], later, sd, pl, NCH)
                        errs['head_attr_maxabs'] = fmax(errs['head_attr_maxabs'], float((fin(dyh, 'head attribution') - (zc - z0)).abs().max()),
                                                        'head attribution')
                        del Znd
                    del Zn, capn
                    P[c], dse[c] = pm(z0, zc, Yt, xlast, mu)
                for c, Zg in (('nc_rel', Zrel), ('nc_com', Zcom)):
                    zc, capf = forward(m, body, hk, nt, Xt, givez=Zg, hc=hc)
                    head_same_before(capf['f'], F0, r, f'{key} {fk} k {k} {c}')
                    del capf
                    P[c], _ = pm(z0, zc, Yt, xlast, mu)
                del Zrel, Zcom, dZ, Qg
                if mdl == 'M':
                    for c, v in P.items():
                        if v['dz'] != 0. or v['n_dirflip'] != 0 or v['dmse'] != 0.:
                            stop(f'{key} {fk} k {k} {c}: memoryless model, forecast changed')
                pd = dse['nc'] - torch.stack([dse[c] for c in RANDS]).mean(0)
                pacc += pd
                rows[str(k)] = dict(S=S, r=r, tok_change=tch, draws=seeds, pos=pos, P=P, pair=QI.mean_se(pd), head_lag=hl)
            fam_out[fk] = rows
            pair_out[fk] = QI.mean_se(pacc / len(SRC))
    g.update(errs)
    for nm, tol in (('nc_norm_relerr_max', TOL_NORM), ('rand_norm_relerr_max', TOL_NORM), ('rand_ang_err_max_deg', TOL_ANG)):
        if g[nm] > tol:
            stop(f'{key}: {nm} {g[nm]} > {tol}')
    if g['decomp_maxabs'] > tol_z or g['zgive_maxabs'] > tol_z:
        stop(f'{key}: decomposition / given-query Z error {g["decomp_maxabs"]} {g["zgive_maxabs"]}')
    if g['head_attr_maxabs'] > 1e-4 * (1 + g['y_max']):
        stop(f'{key}: head attribution error {g["head_attr_maxabs"]}')
    return base, fam_out, pair_out, g


def one_key(key, smoke=False, reg=None):
    """one checkpoint: manifest check before loading, build, whole-test gate, the sample, core, state and manifest checks after the
    evaluation, the strict row check (reg = the registered evaluation commit; None: smoke)."""
    t0 = time.time()
    mdl, ds, pl, seed = key
    suite, line, d = result_row(key)
    check_files(key, line, d)
    m, body, a, ssa = build(key, d)
    ck, cf = check_files(key, line, d, a)
    st0 = QI.state_hash(m)
    X, Y = C.test_arrays('ett', m, a)
    if len(X) != ntest_all(key) or tuple(X.shape[1:]) != (SEQ, NCH) or tuple(Y.shape[1:]) != (pl, NCH):
        stop(f'{key}: test arrays {tuple(X.shape)} {tuple(Y.shape)} (want {ntest_all(key)} windows)')
    mse, mae = C.evaluate('ett', m, body, a, X, Y)
    if not (math.isfinite(mse) and math.isfinite(mae)):
        stop(f'{key}: whole-test MSE / MAE {mse} {mae}')
    dmse, dmae = abs(mse - float(d['mse'])), abs(mae - float(d['mae']))
    if max(dmse, dmae) > TOL_METRIC:
        stop(f'{key}: whole-test MSE / MAE {mse} {mae} != RESULT {d["mse"]} {d["mae"]}')
    ti = sample_idx(len(X), smoke)
    Xt, Yt = X[ti], Y[ti]
    nw = len(Xt)
    dim, H = ARCH[ds]['dim'], ARCH[ds]['heads']
    base, fam, pair, g = core(key, m, body, ssa, Xt, Yt, ti)
    base.update(mse_all=float(mse), mae_all=float(mae))
    g.update(base_mse_dev=dmse, base_mae_dev=dmae, n_test_all=len(X))
    if QI.state_hash(m) != st0:
        stop(f'{key}: model state changed during the evaluation')
    g['state_same'] = 0.0
    check_files(key, line, d, a)                                               # after the evaluation (Codex BC P1-3)
    row = dict(key=[mdl, ds, pl, seed], suite=suite, cond=COND[mdl], ckpt_sha=d['sha'], result_sha256=sha_text(line),
               model_sha256=QI.file_sha(ck), config_sha256=QI.file_sha(cf), eval_sha=C.EVAL_SHA, backend=BACKEND, n=nw, n_rows=nw * NCH,
               arch=dict(dim=dim, heads=H, dh=dim // H, gamma=float(ssa.scale), ntok=NTOK), ident=ident_of(key, nw), gates=g, base=base,
               fam=fam, pair=pair, time_s=round(time.time() - t0, 1))
    CE.walk_finite(row)
    check_row(row, key, n_exp=nw, reg=reg)
    del m, body
    torch.cuda.empty_cache()
    return row


# ------------------------------------------------------------------------------------------------------------- checks
num = QI.num
check_pair = QI.check_pair


def check_sblock(sb, rows, where):
    """qint_eval.check_sblock with N = 24 keys (276 pairs per row)."""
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


def check_prow(v, n, nrows, npts, where):
    if set(v) != PKEYS:
        stop(f'{where}: forecast keys {sorted(set(v) ^ PKEYS)}')
    for k, want in (('n', n), ('n_rows', nrows), ('n_pts', npts)):
        num(v[k], f'{where}.{k}', integer=True)
        if v[k] != want:
            stop(f'{where}: {k} {v[k]} != {want}')
    num(v['n_row'], f'{where}.n_row', lo=0, hi=nrows, integer=True)
    num(v['n_dirflip'], f'{where}.n_dirflip', lo=0, hi=npts, integer=True)
    num(v['n_dirflip_robust'], f'{where}.n_dirflip_robust', lo=0, hi=v['n_dirflip'], integer=True)
    num(v['n_win_dirflip_robust'], f'{where}.n_win_dirflip_robust', lo=0, hi=min(n, v['n_dirflip_robust']), integer=True)
    if (v['n_dirflip_robust'] > 0) != (v['n_win_dirflip_robust'] > 0):
        stop(f'{where}: robust flips {v["n_dirflip_robust"]} in {v["n_win_dirflip_robust"]} windows')
    for k in ('dz', 'dz_rel', 'dz_row', 'rel_norm', 'rel_data'):
        num(v[k], f'{where}.{k}', lo=0)
    if not isinstance(v['dz_hq'], list) or len(v['dz_hq']) != NHQ:
        stop(f'{where}: dz_hq {v["dz_hq"]}')
    for i, x in enumerate(v['dz_hq']):
        num(x, f'{where}.dz_hq[{i}]', lo=0)
    for k in ('dmse_pct', 'dmae_pct', 'dmse', 'dmae'):
        num(v[k], f'{where}.{k}')


def check_rel(v, b, where):
    """derived relations of a forecast block with the row's base (Codex BC P1-2): dz_rel = dz / spread, dmse_pct = 100 dmse / mse,
    dmae_pct = 100 dmae / mae; dz = 0 -> every change field 0."""
    if not close(v['dz_rel'], v['dz'] / b['spread']):
        stop(f'{where}: dz_rel {v["dz_rel"]} != dz / spread {v["dz"] / b["spread"]}')
    if not close(v['dmse_pct'], 100. * v['dmse'] / b['mse']):
        stop(f'{where}: dmse_pct {v["dmse_pct"]} != 100 dmse / mse {100. * v["dmse"] / b["mse"]}')
    if not close(v['dmae_pct'], 100. * v['dmae'] / b['mae']):
        stop(f'{where}: dmae_pct {v["dmae_pct"]} != 100 dmae / mae {100. * v["dmae"] / b["mae"]}')
    if v['dz'] == 0 and (any(v[x] != 0 for x in ZERO_P) or any(x != 0 for x in v['dz_hq'])):
        stop(f'{where}: dz = 0 but another change field is not 0')


ZERO_S = QI.ZERO_S
ZERO_Q = QI.ZERO_Q
ZERO_P = ('dz', 'dz_rel', 'dz_row', 'n_dirflip', 'n_dirflip_robust', 'n_win_dirflip_robust', 'dmse_pct', 'dmae_pct', 'dmse', 'dmae',
          'rel_norm', 'rel_data')


def m_zero(r):
    """True when every later query / score / forecast change of a row is exactly 0 (except 'other')."""
    for rows in r['fam'].values():
        for rr in rows.values():
            for p in rr['pos'].values():
                if any(p['s'][c][x] != 0 for c in QCOND if c != 'other' for x in ZERO_S):
                    return False
                if any(p['q'][c][x] != 0 for c in QCOND if c != 'other' for x in ZERO_Q):
                    return False
            if any(rr['P'][c][x] != 0 for c in PCOND for x in ZERO_P) or rr['pair']['mean'] != 0 or rr['pair']['se'] != 0:
                return False
            if any(x != 0 for c in PCOND for x in rr['P'][c]['dz_hq']) or any(x != 0 for x in rr['head_lag']):
                return False
    return all(v['mean'] == 0 and v['se'] == 0 for v in r['pair'].values())


def check_row(r, key, n_exp, reg):
    """identity, provenance (manifest), sample identification, gates, every field's type and range, the derived relations and the M
    zeros; fail-closed. reg = the registered evaluation commit (None: smoke, only a non-empty sha is required)."""
    if not isinstance(r, dict) or set(r) != ROWKEYS:
        stop(f'{key}: row keys {sorted(set(r) ^ ROWKEYS) if isinstance(r, dict) else type(r)}')
    mdl, ds, pl, seed = key
    if (list(r['key']) != [mdl, ds, pl, seed] or r['suite'] != SUITE[(mdl, pl)] or r['cond'] != COND[mdl]
            or r['ckpt_sha'] != TRAIN_SHA[(mdl, pl)]):
        stop(f'{key}: identity {r["key"]} {r["suite"]} {r["cond"]} {r["ckpt_sha"]}')
    e = manifest()[tuple(key)]
    for k, mk in (('result_sha256', 'result_sha256'), ('model_sha256', 'weight_sha256'), ('config_sha256', 'config_sha256')):
        if r[k] != e[mk]:
            stop(f'{key}: {k} {r[k]!r} != the registration manifest {e[mk]}')
    if not isinstance(r['eval_sha'], str) or r['eval_sha'] in ('', 'unknown') or (reg is not None and r['eval_sha'] != reg):
        stop(f'{key}: eval sha {r["eval_sha"]!r} (registered {reg})')
    if r['backend'] != BACKEND:
        stop(f'{key}: backend {r["backend"]}')
    dim, H = ARCH[ds]['dim'], ARCH[ds]['heads']
    if not isinstance(r['arch'], dict) or set(r['arch']) != {'dim', 'heads', 'dh', 'gamma', 'ntok'}:
        stop(f'{key}: arch {r["arch"]}')
    num(r['arch']['gamma'], f'{key}.arch.gamma', lo=1e-12)
    if r['arch'] != dict(dim=dim, heads=H, dh=dim // H, gamma=r['arch']['gamma'], ntok=NTOK) or abs(r['arch']['gamma'] - dim ** -0.5) > 1e-12:
        stop(f'{key}: arch {r["arch"]}')
    num(r['n'], f'{key}.n', integer=True)
    num(r['n_rows'], f'{key}.n_rows', integer=True)
    if r['n'] != n_exp or r['n_rows'] != n_exp * NCH:
        stop(f'{key}: n {r["n"]} / rows {r["n_rows"]} (want {n_exp} / {n_exp * NCH})')
    if r['ident'] != ident_of(key, n_exp):
        stop(f'{key}: sample / donor / sign identification {r["ident"]} != {ident_of(key, n_exp)}')
    num(r['time_s'], f'{key}.time_s', lo=0)
    g = r['gates']
    if set(g) != GKEYS:
        stop(f'{key}: gate keys {sorted(set(g) ^ GKEYS)}')
    for k in GKEYS:
        num(g[k], f'{key}.gates.{k}', lo=0, integer=k == 'n_test_all')
    if (g['given'] != 0.0 or g['sham_tok'] != 0.0 or g['sham_z'] != 0.0 or g['state_same'] != 0.0 or g['base_mse_dev'] > TOL_METRIC
            or g['base_mae_dev'] > TOL_METRIC or g['n_test_all'] != ntest_all(key) or g['z_recon_maxabs'] > 1e-4 * (1 + g['z_max'])
            or g['decomp_maxabs'] > 1e-4 * (1 + g['z_max']) or g['zgive_maxabs'] > 1e-4 * (1 + g['z_max'])
            or g['nc_norm_relerr_max'] > TOL_NORM or g['rand_norm_relerr_max'] > TOL_NORM
            or g['rand_ang_err_max_deg'] > TOL_ANG or g['head_attr_maxabs'] > 1e-4 * (1 + g['y_max'])):
        stop(f'{key}: gates {g}')
    b = r['base']
    if not isinstance(b, dict) or set(b) != BASEKEYS or not isinstance(b['q_norm'], list) or len(b['q_norm']) != NTOK:
        stop(f'{key}: base {b}')
    for i, x in enumerate(b['q_norm']):
        num(x, f'{key}.base.q_norm[{i}]', lo=1e-12)
    for k in ('spread', 'mse', 'mae', 'mse_all', 'mae_all'):
        num(b[k], f'{key}.base.{k}', lo=1e-12)
    _, _, d = result_row(key)
    if not (close(abs(b['mse_all'] - float(d['mse'])), g['base_mse_dev'], 0, 1e-15) and close(abs(b['mae_all'] - float(d['mae'])), g['base_mae_dev'], 0, 1e-15)):
        stop(f'{key}: whole-test MSE / MAE {b["mse_all"]} {b["mae_all"]} vs RESULT {d["mse"]} {d["mae"]} and the gate deviations')
    check_fam(key, r['fam'], r['pair'], b, n_exp)
    if mdl == 'M' and not m_zero(r):
        stop(f'{key}: memoryless later changes not exactly 0')


def check_fam(key, fam, pair, b, n_exp):
    """the family blocks of a row (types, ranges, condition-invariant counts, forecast relations with the base b, pair relations, the
    key's random-draw seeds); also used on core()'s output in the synthetic tests."""
    mdl, ds, pl, seed = key
    H = ARCH[ds]['heads']
    n_rows = n_exp * NCH
    fams = {fk_of(*f) for f in FAM}
    if set(fam) != fams or set(pair) != fams:
        stop(f'{key}: families {sorted(fam)} / {sorted(pair)}')
    rows_s, nq = TH * n_rows * H, n_rows * H
    npts = n_exp * pl * NCH
    for fk, rows in fam.items():
        check_pair(pair[fk], f'{key}.pair.{fk}')
        if set(rows) != {str(k) for k in SRC}:
            stop(f'{key} {fk}: sources {sorted(rows)}')
        smeans = []
        for ks, rr in rows.items():
            k = int(ks)
            w = f'{key}.{fk}.{ks}'
            if set(rr) != SRCKEYS or rr['S'] != [k - 1, k] or rr['r'] != k or type(rr['r']) is not int:
                stop(f'{w}: source row')
            if rr['draws'] != draw_seeds(key, fk, k):
                stop(f'{w}: random-draw seeds {rr["draws"]} are not this key\'s')
            num(rr['tok_change'], f'{w}.tok_change', lo=1e-12)
            check_pair(rr['pair'], f'{w}.pair')
            if not isinstance(rr['head_lag'], list) or len(rr['head_lag']) != NTOK - 1 - k:
                stop(f'{w}: head_lag')
            for i, x in enumerate(rr['head_lag']):
                num(x, f'{w}.head_lag[{i}]', lo=0)
            if set(rr['pos']) != {str(t) for t in range(k + 1, NTOK)}:
                stop(f'{w}: later positions {sorted(rr["pos"])}')
            for ts, p in rr['pos'].items():
                if set(p) != {'lag', 'q', 's'} or p['lag'] != int(ts) - k or type(p['lag']) is not int or set(p['q']) != set(QCOND) or set(p['s']) != set(QCOND):
                    stop(f'{w}.{ts}: position row')
                for c in QCOND:
                    QI.check_qblock(p['q'][c], nq, f'{w}.{ts}.q.{c}', sized=c != 'raw')
                    check_sblock(p['s'][c], rows_s, f'{w}.{ts}.s.{c}')
                for x in SAMEKEYS:
                    if any(p['s'][c][x] != p['s']['nc'][x] for c in QCOND):
                        stop(f'{w}.{ts}: {x} differs between conditions (it depends on the original scores only)')
            if set(rr['P']) != set(PCOND):
                stop(f'{w}: forecast conditions {sorted(rr["P"])}')
            for c, v in rr['P'].items():
                check_prow(v, n_exp, n_rows, npts, f'{w}.P.{c}')
                check_rel(v, b, f'{w}.P.{c}')
            want = rr['P']['nc']['dmse'] - sum(rr['P'][c]['dmse'] for c in RANDS) / NRAND
            if not close(rr['pair']['mean'], want, REL_RTOL, REL_ATOL + 1e-9 * b['mse']):
                stop(f'{w}: pair mean {rr["pair"]["mean"]} != dmse(nc) - mean dmse(rand) {want}')
            smeans.append(rr['pair']['mean'])
        if not close(pair[fk]['mean'], sum(smeans) / len(smeans), REL_RTOL, REL_ATOL + 1e-9 * b['mse']):
            stop(f'{key}.pair.{fk}: family pair mean {pair[fk]["mean"]} != the source mean {sum(smeans) / len(smeans)}')


def shard_files(outd):
    """the shard files of one complete run: rows-shard{i}of{n}.jsonl for i = 0..n-1, one n (1..4); besides them only readings.json
    may exist (a .part file of an unfinished shard or anything else stops)."""
    names = sorted(os.listdir(outd))
    got, other = [], []
    for f in names:
        mm = SHARD_RE.match(f)
        if mm:
            got.append((int(mm.group(1)), int(mm.group(2)), f))
        elif f not in ('readings.json',):
            other.append(f)
    if other:
        stop(f'{outd}: unexpected files {other}')
    ns = {n for _, n, _ in got}
    if len(ns) != 1 or not 1 <= next(iter(ns)) <= MAXSHARD:
        stop(f'{outd}: shard counts {sorted(ns)}')
    n = next(iter(ns))
    if sorted(i for i, _, _ in got) != list(range(n)):
        stop(f'{outd}: shards {sorted(i for i, _, _ in got)} of {n}')
    return n, sorted(got)


def assigned(i, n):
    return [k for j, k in enumerate(KEYS) if j % n == i]


def load(outd=OUTD, verify=True):
    """the 24 rows, fail-closed: the complete shard set, each shard holding exactly its assigned keys in order, strict JSON, one evaluation
    commit = the registration tag's commit, every row checked; verify: the registered commit and clean evaluation code now, the RESULT
    line, weight, config and data files re-hashed against the manifest and the row, and each row's base block recomputed from its
    checkpoint (Codex BC P1-2 / P1-3 / P1-6)."""
    reg = require_registered() if verify else None
    n, files = shard_files(outd)
    rows = []
    for i, _, f in files:
        rr = [CE.loads_strict(ln) for ln in open(os.path.join(outd, f)) if ln.strip()]
        ks = [tuple(r['key']) if isinstance(r, dict) and isinstance(r.get('key'), list) else None for r in rr]
        if ks != assigned(i, n):
            stop(f'{f}: keys {ks} != assigned {assigned(i, n)}')
        rows += rr
    shas = {r['eval_sha'] for r in rows}
    if len(shas) != 1 or (verify and shas != {reg}):
        stop(f'eval sha {shas} (registered {reg})')
    for r in rows:
        CE.walk_finite(r)
        key = tuple(r['key'])
        check_row(r, key, n_exp=NSAMP, reg=reg)
        if verify:
            _, line, d = result_row(key)
            check_files(key, line, d)
            rebase(key, r)
    order = {k: i for i, k in enumerate(KEYS)}
    return sorted(rows, key=lambda r: order[tuple(r['key'])])


@torch.no_grad()
def rebase(key, r):
    """recompute a row's base block (subset forecasts -> spread, MSE, MAE; query norms) from its checkpoint and compare (Codex BC P1-2:
    the forecast relations then tie every family block to this checkpoint)."""
    suite, line, d = result_row(key)
    m, body, a, ssa = build(key, d)
    check_files(key, line, d, a)
    X, Y = C.test_arrays('ett', m, a)
    ti = sample_idx(len(X))
    Xt, Yt = X[ti], Y[ti]
    with Hooks(ssa) as hk, NeoTok(body) as nt:
        z0, cap = forward(m, body, hk, nt, Xt, want=('q',))
    b = base_of(z0, Yt, heads(cap['q'].double(), ARCH[key[1]]['heads']))
    rb = r['base']
    bad = [k for k in ('spread', 'mse', 'mae') if not close(b[k], rb[k], 1e-9, 0)]
    bad += [f'q_norm[{t}]' for t in range(NTOK) if not close(b['q_norm'][t], rb['q_norm'][t], 1e-9, 0)]
    if bad:
        stop(f'{key}: recomputed base differs from the row: {bad}')
    del m, body
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------------------------------- readings
Q1_CEN, Q2_DZ = QI.Q1_CEN, QI.Q2_DZ
LAB = dict(  # registered label texts (Codex BC P1-5: literal descriptions of the measured comparison)
    Q3_pos='MSE higher with the perturbed-history nc queries than with the original queries',
    Q3_neg='MSE lower with the perturbed-history nc queries than with the original queries',
    Q5_pos='more reversals than matched-angle random rotations',
    Q5_neg='fewer reversals than matched-angle random rotations',
    Q3p_pos='nc MSE higher than the mean of the three matched-angle random rotations',
    Q3p_neg='nc MSE lower than the mean of the three matched-angle random rotations')


def pooled(r, fk, conds, lag=None):
    return QI.pooled(r, fk, conds, lag)


def rates(tot, qt, nsrc=None):
    """qint_eval.rates + the effective denominators (rows, centred-score rows, Z rows; Codex BC P3-1)"""
    return dict(QI.rates(tot, qt, nsrc), rows=tot['rows'], cen_n=tot['cen_n'], zrel_n=tot['zrel_n'])


def p_of(r, fk, c):
    rr = list(r['fam'][fk].values())
    return dict(dz_rel=float(np.mean([v['P'][c]['dz_rel'] for v in rr])), dz_row=float(np.mean([v['P'][c]['dz_row'] for v in rr])),
                n_dirflip=int(sum(v['P'][c]['n_dirflip'] for v in rr)), n_dirflip_robust=int(sum(v['P'][c]['n_dirflip_robust'] for v in rr)),
                n_pts=int(sum(v['P'][c]['n_pts'] for v in rr)),
                n_win_dirflip_robust=int(sum(v['P'][c]['n_win_dirflip_robust'] for v in rr)), n_win=int(sum(v['P'][c]['n'] for v in rr)),
                dmse_pct=float(np.mean([v['P'][c]['dmse_pct'] for v in rr])),
                dmae_pct=float(np.mean([v['P'][c]['dmae_pct'] for v in rr])), dmse=float(np.mean([v['P'][c]['dmse'] for v in rr])),
                dmae=float(np.mean([v['P'][c]['dmae'] for v in rr])), rel_norm=float(np.mean([v['P'][c]['rel_norm'] for v in rr])),
                rel_data=float(np.mean([v['P'][c]['rel_data'] for v in rr])),
                dz_hq=[float(np.mean([v['P'][c]['dz_hq'][i] for v in rr])) for i in range(NHQ)])


def label_all(npass, n):
    """n / n 'shown', 0 / n 'not shown', else 'mixed' (the qa19 rule with n checkpoints)"""
    return 'shown' if npass == n else ('not shown' if npass == 0 else 'mixed')


def need_dir(n):
    """directional majority: 5 of 6 (per dataset), 10 of 12 (both), 3 of 3 (per cell; report)"""
    return {3: 3, 6: 5, 12: 10}[n]


def dir_label(xs, pos_name, neg_name, need_mean=False):
    """all values exactly 0 -> 'all zero'; >= need_dir positive (and a positive mean when need_mean) -> pos_name; the same for negative;
    else 'mixed' (directional consistency not met; no further reading)."""
    neg, pos, zer = QI.signs(xs)
    k = need_dir(len(xs))
    mu = float(np.mean(xs))
    if zer == len(xs):
        lab = 'all zero'
    elif pos >= k and (not need_mean or mu > 0):
        lab = pos_name
    elif neg >= k and (not need_mean or mu < 0):
        lab = neg_name
    else:
        lab = 'mixed'
    return dict(n_pos=pos, n_neg=neg, n_zero=zer, mean=mu, label=lab)


def per_ckpt(r):
    nc = rates(*pooled(r, PRIMARY, ('nc',)))
    p = dict(key=r['key'], nc=nc, raw=rates(*pooled(r, PRIMARY, ('raw',))), rand=rates(*pooled(r, PRIMARY, RANDS)),
             other=rates(*pooled(r, PRIMARY, ('other',))),
             q1=dict(cen=bool(nc['cen'] is not None and nc['cen'] >= Q1_CEN), rev=bool(nc['rev'] >= 1), top1=bool(nc['top1_ch'] >= 1)),
             P={c: p_of(r, PRIMARY, c) for c in PCOND}, pair=r['pair'][PRIMARY])
    p['q1_pass'] = all(p['q1'].values())
    p['q2_pass'] = bool(p['P']['nc']['dz_rel'] >= Q2_DZ and p['P']['nc']['n_dirflip_robust'] >= 1)
    p['q2r_pass'] = bool(p['P']['nc_rel']['dz_rel'] >= Q2_DZ and p['P']['nc_rel']['n_dirflip_robust'] >= 1)
    p['near_threshold'] = [nm for nm, v, thr in (('Q1 cen', nc['cen'], Q1_CEN), ('Q2 dz_rel', p['P']['nc']['dz_rel'], Q2_DZ),
                                                 ('Q2r dz_rel', p['P']['nc_rel']['dz_rel'], Q2_DZ)) if QI.near(v, thr)]
    if nc['rev_rate'] is None or p['rand']['rev_rate'] is None:
        stop(f'{r["key"]}: reversal rate undefined')
    p['D_rev'] = nc['rev_rate'] - p['rand']['rev_rate']
    p['Q4_dz'] = QI.ratio(p['P']['nc']['dz_rel'], p['P']['raw']['dz_rel'])
    p['Q4_mse'] = QI.ratio(p['P']['nc']['dmse'], p['P']['raw']['dmse'])          # numerator, denominator (signs) and ratio (None if den 0)
    p['Q5_rev'] = QI.ratio(nc['rev_rate'], p['rand']['rev_rate'])
    p['flips'] = {c: dict(robust=p['P'][c]['n_dirflip_robust'], n_pts=p['P'][c]['n_pts'],
                          rate=p['P'][c]['n_dirflip_robust'] / p['P'][c]['n_pts'],
                          windows=p['P'][c]['n_win_dirflip_robust'], window_sources=p['P'][c]['n_win']) for c in ('nc', 'nc_rel')}
    p['head_lag'] = {ks: rr['head_lag'] for ks, rr in r['fam'][PRIMARY].items()}
    return p


def group(per):
    n = len(per)
    n1, n2, n2r = sum(p['q1_pass'] for p in per), sum(p['q2_pass'] for p in per), sum(p['q2r_pass'] for p in per)
    return dict(
        n=n,
        Q1=dict(n_pass=n1, label=label_all(n1, n), components=dict(cen=sum(p['q1']['cen'] for p in per), rev=sum(p['q1']['rev'] for p in per),
                                                                   top1=sum(p['q1']['top1'] for p in per))),
        Q2=dict(n_pass=n2, label=label_all(n2, n)),
        Q2r=dict(n_pass=n2r, label=label_all(n2r, n)),
        Q3=dir_label([p['P']['nc']['dmse_pct'] for p in per], LAB['Q3_pos'], LAB['Q3_neg']),
        Q5aux=dir_label([p['D_rev'] for p in per], LAB['Q5_pos'], LAB['Q5_neg'], need_mean=True),
        Q3p=dir_label([p['pair']['mean'] for p in per], LAB['Q3p_pos'], LAB['Q3p_neg']),
        near_threshold=[[p['key'], p['near_threshold']] for p in per if p['near_threshold']])


def readings(rows):
    F = [r for r in rows if r['key'][0] == 'F']
    if [tuple(r['key'][1:]) for r in F] != [(ds, pl, s) for ds, pl in CELLS for s in SEEDS]:
        stop(f'F keys {[r["key"] for r in F]}')
    M = [r for r in rows if r['key'][0] == 'M']
    if [tuple(r['key'][1:]) for r in M] != [(ds, pl, s) for ds, pl in CELLS for s in SEEDS] or len(rows) != len(KEYS):
        stop(f'M keys {[r["key"] for r in M]}')
    if not all(m_zero(r) for r in M):
        stop('a memoryless row has a later change that is not exactly 0')
    per = [per_ckpt(r) for r in F]
    out = dict(rule=dict(Q1=f'per checkpoint: nc pooled centred-score relative change >= {Q1_CEN}, >= 1 reversal and >= 1 top-1 change',
                         Q2=f'per checkpoint: nc later-only mean dz_rel >= {Q2_DZ} and >= 1 robust direction flip (summed over sources)',
                         Q2r=f'per checkpoint: nc_rel mean dz_rel >= {Q2_DZ} and >= 1 robust direction flip',
                         label='n / n shown, 0 / n not shown, else mixed; directional: 5 / 6 per dataset, 10 / 12 both, 3 / 3 per cell; '
                               'all values exactly 0 -> all zero',
                         Q3='seed value = nc later-only MSE change % (mean over sources); positive = MSE higher with the nc queries',
                         Q3p='seed value = mean over windows of the source mean of [squared-error change(nc) - mean over 3 draws (rand)]; '
                             'positive = nc MSE higher than the rand mean'),
               per_ckpt=per)
    for ds in DSETS:
        out[ds] = group([p for p in per if p['key'][1] == ds])
    out['both'] = group(per)
    out['both']['each_dataset_shown'] = {q: all(out[ds][q]['label'] == 'shown' for ds in DSETS) for q in ('Q1', 'Q2', 'Q2r')}
    out['cells_report'] = {f'{ds} H{pl}': group([p for p in per if p['key'][1] == ds and p['key'][2] == pl]) for ds, pl in CELLS}
    out['lags_report'] = {f'{ds}': {str(lag): [dict(key=r['key'], nc=rates(*pooled(r, PRIMARY, ('nc',), lag)), rand=rates(*pooled(r, PRIMARY, RANDS, lag)))
                                              for r in F if r['key'][1] == ds] for lag in range(1, NTOK - 1 - min(SRC) + 1)} for ds in DSETS}
    out['bump1_report'] = [dict(key=r['key'], nc=rates(*pooled(r, 'bump1', ('nc',))), P_nc=p_of(r, 'bump1', 'nc'), P_nc_rel=p_of(r, 'bump1', 'nc_rel'),
                                pair=r['pair']['bump1']) for r in F]
    out['M_gates'] = dict(n=len(M), later_all_zero=True)
    return out


def write_json(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(obj, fh, indent=1, allow_nan=False)
    os.replace(tmp, path)


def summarize():
    rows = load(verify=True)
    o = dict(n=len(rows), eval_sha=rows[0]['eval_sha'], keys=[r['key'] for r in rows], manifest_sha256=MANIFEST_SHA256, readings=readings(rows))
    write_json(os.path.join(OUTD, 'readings.json'), o)
    rd = o['readings']
    print(json.dumps({g: {q: rd[g][q] for q in ('Q1', 'Q2', 'Q2r', 'Q3', 'Q5aux', 'Q3p')} for g in DSETS + ('both',)}, indent=1, allow_nan=False))
    print(json.dumps(rd['M_gates']))


def preflight():
    """the manifest, all 24 stored rows (pinned raw files, strict), and every checkpoint / config / data file against the manifest
    (sha256 and real paths); no model is loaded (config.pt is read for the data path only)."""
    manifest()
    for k in KEYS:
        _, line, d = result_row(k)
        _, cf = check_files(k, line, d)
        cfg = torch.load(cf, map_location='cpu')
        check_files(k, line, d, NS(root_path=cfg['root_path'], data_path=cfg['data_path']))
    print(f'preflight: {len(KEYS)} stored rows, checkpoint / config / data files = the registration manifest '
          f'(concat sha256 {AUDIT_CONCAT_SHA256[:12]}... = Codex BC) OK')


def gate_summary(r, k):
    return dict(key=k, time_s=r['time_s'], n=r['n'], n_rows=r['n_rows'], arch=r['arch'], gates=r['gates'],
                peak_gpu_GB=torch.cuda.max_memory_allocated() / 2 ** 30, fam=sorted(r['fam']),
                positions={ks: len(rr['pos']) for ks, rr in r['fam'][PRIMARY].items()},
                m_zero=(m_zero(r) if k[0] == 'M' else None), row_check='PASS')


def smoke(keys, reg=None):
    """the gates and the full row check on 32 windows; prints gates, shapes, time and memory only (no metric value)."""
    for k in keys:
        torch.cuda.reset_peak_memory_stats()
        r = one_key(k, smoke=True, reg=reg)
        print(json.dumps(gate_summary(r, k), allow_nan=False), flush=True)


def pregate():
    """registered step before the shards (Codex BC P2-2): ETTm1 H720 F and M, 32 windows, gates and row check only."""
    smoke(PREGATE_KEYS, reg=require_registered())
    print(f'pregate: {len(PREGATE_KEYS)} ETTm1 checkpoints PASS')


def run(shard, nshard):
    """one shard: exclusive temporary file, the assigned keys in KEYS order, then an exclusive hard link to the final name (Codex BC P1-6)."""
    require_registered()
    os.makedirs(OUTD, exist_ok=True)
    final = os.path.join(OUTD, f'rows-shard{shard}of{nshard}.jsonl')
    tmp = final + '.part'
    if os.path.exists(final):
        stop(f'{final} exists')
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        stop(f'{tmp} exists (another or an unfinished run)')
    with os.fdopen(fd, 'w') as fh:
        for k in assigned(shard, nshard):
            r = one_key(k, reg=require_registered())
            fh.write(json.dumps(r, allow_nan=False) + '\n')
            fh.flush()
            print(f'done {k} {r["time_s"]} s (torch threads {torch.get_num_threads()})', flush=True)
        os.fsync(fh.fileno())
    require_registered()
    try:
        os.link(tmp, final)
    except FileExistsError:
        stop(f'{final} appeared during the run')
    os.unlink(tmp)


def parse_key(s):
    p = s.split(',') if isinstance(s, str) else []
    if len(p) != 4 or not p[2].isdigit() or not p[3].isdigit():
        stop(f'key {s!r}: want MODEL,DATASET,HORIZON,SEED')
    k = (p[0], p[1], int(p[2]), int(p[3]))
    if k not in KEYS or f'{k[2]}' != p[2] or f'{k[3]}' != p[3]:
        stop(f'key {s!r} is not one of the 24 keys')
    return k


def parse_args(argv):
    """exactly one mode (Codex BC P1-1): ('run', (shard, nshard)), ('smoke', keys), ('pregate' | 'preflight' | 'summarize', None)."""
    ap = argparse.ArgumentParser(description='qa25 ETT membrane-query intervention (see the module docstring)')
    ap.add_argument('--shard', type=int, default=None)
    ap.add_argument('--nshard', type=int, default=None)
    ap.add_argument('--summarize', action='store_true')
    ap.add_argument('--preflight', action='store_true')
    ap.add_argument('--pregate', action='store_true', help='ETTm1 H720 F and M on 32 windows, gates only (registered step before the shards)')
    ap.add_argument('--smoke', action='store_true', help=f'F and M ETTh1 H96 seed 42 on {NSMOKE} windows; gates only, no metric values')
    ap.add_argument('--smoke_key', default=None, help='smoke this one key instead (MODEL,DATASET,HORIZON,SEED); implies --smoke')
    a = ap.parse_args(argv)
    modes = [nm for nm, on in (('run', a.shard is not None or a.nshard is not None), ('smoke', a.smoke or a.smoke_key is not None),
                               ('pregate', a.pregate), ('preflight', a.preflight), ('summarize', a.summarize)) if on]
    if len(modes) != 1:
        stop(f'exactly one mode is required, got {modes or "none"}')
    mode = modes[0]
    if mode == 'run':
        if a.shard is None or a.nshard is None or not 1 <= a.nshard <= MAXSHARD or not 0 <= a.shard < a.nshard:
            stop(f'shard {a.shard} of {a.nshard}: want 0 <= shard < nshard <= {MAXSHARD}, both given')
        return 'run', (a.shard, a.nshard)
    if mode == 'smoke':
        return 'smoke', (SMOKE_KEYS if a.smoke_key is None else (parse_key(a.smoke_key),))
    return mode, None


def main(argv=None):
    mode, arg = parse_args(sys.argv[1:] if argv is None else argv)
    if mode == 'smoke':
        smoke(arg)
    elif mode == 'pregate':
        pregate()
    elif mode == 'preflight':
        preflight()
    elif mode == 'summarize':
        summarize()
    else:
        run(*arg)
    return 0


if __name__ == '__main__':
    sys.exit(main())
