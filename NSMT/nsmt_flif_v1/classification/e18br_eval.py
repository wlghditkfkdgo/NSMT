"""MODI 2026-12-23 (qa26 / E26, stream e18br; user request 12-23 "[4. 통합 실험 우선순위]에 적힌 내용대로 진행"; design = Codex AX 4.4 /
4.5 / 4.8, AW2 section 2 rows 4 and 9, PW2 6.4; revised after Codex plan audit AZ). No training. Fixed-weight state interventions
(state_iv.py) on stored checkpoints whose weight / config / RESULT-line hashes are fixed in qa26_ckpt_manifest.json.

Part A (E18 fixed-weight boundary reset and prefix replacement). Stored E18 runs (suite flif-v1-ett-qa17e18, training sha 713b3c335;
ETTh2 H96, input 336 = prefix 240 + recent 96, patch 8 / stride 4 -> 59 prefix + 24 recent Neocortex steps, relative position bias
on, validation-best weights checkpoint.pth = the registered E18 test metric), seeds 42 / 7 / 2026:
  F  (rd_pop_lif_memd, prefix_use neo, real)   primary     L (late fusion _lf, neo, real)   report     FC (neo, blank)   report (resets)
Conditions at the prefix / recent boundary b = 59 (every Neocortex population neuron: the embedding neuron and the Neocortex layer):
  orig; Rd (branches + their increment history), Rs (soma only), Rds (both = a fresh start at b); blank (all 59 prefix tokens 0 = FC's
  prefix); donor0..2 (the prefix of another test window j of the same channel, |i - j| >= 336 + 96, normalised and clipped as the model
  forms it for window j: its own recent statistics, +-sqrt(95)); shuf0..2 (the 59 prefix tokens in one fixed random order per draw);
  F only, report only: Rd_naive (branch states zeroed at b WITHOUT the history cut = the SpikeWeave-style reset carried over as is).
  The recent window, its normalisation statistics, the hippocampus input (K / V), the relative bias and the head are untouched (gates).
Part B (branch analysis). MIT-BIH F (11 tokens, bias off / on x seeds 42 / 7 / 2026 / 123 / 1024, the qa19 set, last-epoch weights) and
ETT F (24 tokens, ETTh1 / ETTm1 x H96 / H720 x 3 seeds, rule (a) validation-best weights, suites flif-v1-ett-hdrop0.1h96 /
flif-v1-ett-hdrop0.1). Readout suppression of branch tau_k = 4 / 8 / 16 / 32 in every Neocortex population neuron at once:
  full_k, carry_k, mfull_k / mcarry_k (RMS-matched: c_lk = min_j r_lj / r_lk on the training sample), rand0..4 (one branch per unit and
  neuron, uniform, fixed draws, full), carryall (all four carried parts) -- plus the weight description (trained and initial weights).
Gates, checked in this order and stopping at the first failure (Codex AZ P2-10): identity and provenance (manifest hashes, stored row,
configuration, neuron path and count) -> G1 (installed forward without options = the original forward, bitwise; hook calls; binary
K / V; Z reconstruction; A: the prefix tokens the model forms = norm_prefix + _prefix_tok) -> G0 (whole-test metric = RESULT; the base
condition through the condition path gives the same metric and a forecast change of exactly 0) -> A: G2 (Rds = the ORIGINAL forward
with the prefix not read, query and forecast each bitwise; Rds invariant to a shifted prefix and to another window's prefix), G3
(self-donor = orig; the tokens of every condition checked directly) / B: G6 (carry-all + soma reset every step = the ORIGINAL forward
on the model's memoryless path, output and query each bitwise), G7 (matched fractions, random masks) -> per condition G4 (K / V
unchanged, norm control exact) -> G5 (parameters and buffers unchanged).
usage (classification folder): python -B e18br_eval.py --make-manifest | --unit-paths | --smoke <out> | --e2e <out> |
                               --part A|B --shard i --nshard n | --summarize <decision json>
"""
import argparse
import contextlib
import glob
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from types import SimpleNamespace as NS

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.append(os.path.join(HERE, '..', 'forecasting'))
import causal_eval as CE  # noqa: E402  (one cuDNN policy: deterministic, no benchmark)
import cvp_eval as C  # noqa: E402
import qint_eval as Q  # noqa: E402
import order_eval_ordctl as OC  # noqa: E402
import state_iv as SI  # noqa: E402
from state_iv import StateIV  # noqa: E402
from spikingjelly.clock_driven import functional  # noqa: E402

DEV = 'cuda'
REG_TAG = 'exp/nsmt-flif-neo-20261223-qa26-prereg'      # coordinator decision 12-23: this name
MANIFEST = os.path.join(HERE, 'qa26_ckpt_manifest.json')
BACKUP_E18 = '/data/yschoi/claude_scratch_backup_20261223/wt-qa17/NSMT/nsmt_flif_v1/forecasting/log/flif-v1-ett-qa17e18'   # record only
OUT = {'A': os.path.join(C.FC, 'flif-v1-ett-qa26e18'), 'B': os.path.join(C.FC, 'flif-v1-qa26br-shards')}
E18_SUITE, E18_SHA = 'flif-v1-ett-qa17e18', '713b3c335'
E18_COND = {'F': ('rd_pop_lif_memd', 'neo', 'real'), 'L': ('rd_pop_lif_memd_lf', 'neo', 'real'), 'FC': ('rd_pop_lif_memd', 'neo', 'blank')}
SEEDS3 = (42, 7, 2026)
NPRE, NREC, PLEN, LREC, GAP = 59, 24, 240, 96, 336 + 96
CONDS_A = {'F': ('orig', 'Rd', 'Rs', 'Rds', 'blank', 'donor0', 'donor1', 'donor2', 'shuf0', 'shuf1', 'shuf2', 'Rd_naive'),
           'L': ('orig', 'Rd', 'Rs', 'Rds', 'blank', 'donor0', 'donor1', 'donor2', 'shuf0', 'shuf1', 'shuf2'),
           'FC': ('orig', 'Rd', 'Rs', 'Rds')}
TAUS = (4, 8, 16, 32)
NRAND = 5
CONDS_B = (('base',) + tuple(f'full{t}' for t in TAUS) + tuple(f'carry{t}' for t in TAUS) + tuple(f'mfull{t}' for t in TAUS)
           + tuple(f'mcarry{t}' for t in TAUS) + tuple(f'rand{r}' for r in range(NRAND)) + ('carryall',))
ETT_SUITES = {96: ('flif-v1-ett-hdrop0.1h96', '8b386324b'), 720: ('flif-v1-ett-hdrop0.1', '1bc86ed99')}
ETT_CELLS = tuple((ds, pl) for ds in ('ETTh1', 'ETTm1') for pl in (96, 720))
N_WIN = {('ETTh2', 96): 2785, ('ETTh1', 96): 2785, ('ETTh1', 720): 2161, ('ETTm1', 96): 11425, ('ETTm1', 720): 10801}
NNEU = {'A': 2, 'mb': 3, 'ett': 3}
NSUB = {'A': 256, 'ett': 512, 'mb': 4096}                # windows (ETT, x 7 channels) / beats (MIT-BIH) of the fixed score subset
NSMOKE = 32
NFIT = {'mb': 8192, 'ett': 2048}                         # training sample for the RMS-matched fractions
TOL_STORED = 5e-7 + 1e-9                                 # stored 6-decimal metrics (G0 only; the judge never reads them)
TOL_F1 = 1e-6
TOL_ZREC = 1e-4                                          # Z reconstruction (float64 from q, K, V, bias, scale) / (1 + max |Z|)
TOL_NC = 1e-9                                            # norm control: max | |nc| / |q| - 1 | per head (float64)


def stop(msg):
    raise RuntimeError(f'STOP: {msg}')


class GateFail(RuntimeError):
    def __init__(self, msg, row):
        super().__init__(f'STOP: gate failure: {msg}')
        self.row = row


def git(*args):
    r = subprocess.run(['git', '-C', HERE, *args], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def reg_sha():
    return git('rev-parse', '--short=9', f'{REG_TAG}^{{commit}}')


def dirty_code():
    """uncommitted / untracked code below the classification and forecasting folders (and the manifest); git failure stops"""
    out = []
    for d in (HERE, os.path.join(HERE, '..', 'forecasting')):
        r = subprocess.run(['git', '-C', d, 'status', '--porcelain', '--untracked-files=all', '--', '.'], capture_output=True, text=True)
        if r.returncode != 0:
            stop(f'git status failed in {d}')
        out += [ln for ln in r.stdout.splitlines() if ln.rstrip().endswith(('.py', '.sh')) or ln.rstrip().endswith(os.path.basename(MANIFEST))]
    return out


def require_registered():
    rs = reg_sha()
    if rs is None or C.EVAL_SHA != rs:
        stop(f'evaluation commit {C.EVAL_SHA} is not the registration tag {REG_TAG} ({rs})')
    bad = dirty_code()
    if bad:
        stop(f'uncommitted code: {bad[:5]}')
    return rs


def kv(ln):
    return dict(t.split('=', 1) for t in ln.split()[1:] if '=' in t)


def dumps(o):
    return json.dumps(o, allow_nan=False)


# ------------------------------------------------------------------------------------------------- stored rows, provenance
def e18_row(name, seed):
    cond, puse, pmode = E18_COND[name]
    hits = []
    for ln in open(os.path.join(C.FC, E18_SUITE, 'raw.txt')):
        if not ln.strip():
            continue
        if not ln.startswith('RESULT '):
            stop(f'{E18_SUITE}: non-RESULT line {ln[:60]}')
        d = kv(ln)
        if d.get('cond') == cond and d.get('puse') == puse and d.get('pmode') == pmode and d.get('seed') == str(seed):
            hits.append((ln.rstrip('\n'), d))
    if len(hits) != 1:
        stop(f'E18 {name} seed {seed}: {len(hits)} rows')
    line, d = hits[0]
    want = dict(ds='ETTh2', pl='96', seq_len='336', prefix='240', pe='1', hwd='10', drop='0.1', vpe='4', sha=E18_SHA, n='1871520')
    bad = {k: d.get(k) for k, v in want.items() if d.get(k) != v}
    if bad:
        stop(f'E18 {name} seed {seed}: {bad}')
    return E18_SUITE, line, d


def ett_row(ds, pl, seed):
    suite, sha = ETT_SUITES[pl]
    hits = []
    for ln in open(os.path.join(C.FC, suite, 'raw.txt')):
        if ln.startswith('SKIP'):
            stop(f'{suite}: SKIP line')
        if not ln.startswith('RESULT'):
            continue
        d = kv(ln)
        if d.get('cond') == 'rd_pop_lif_memd' and d.get('ds') == ds and d.get('pl') == str(pl) and d.get('seed') == str(seed):
            hits.append((ln.rstrip('\n'), d))
    if len(hits) != 1:
        stop(f'ETT {ds} {pl} {seed}: {len(hits)} rows')
    line, d = hits[0]
    OC.recipe_row(d, f'{suite} {ds} {pl} {seed}')
    if d['sha'] != sha or '_nope' not in os.path.basename(d['dir']) or int(d['n']) != N_WIN[(ds, pl)] * pl * 7:
        stop(f'ETT {ds} {pl} {seed}: sha {d["sha"]} / folder / n {d.get("n")}')
    return suite, line, d


def all_keys():
    return ([('A', nm, s) for nm in ('F', 'L', 'FC') for s in SEEDS3] + [('mb', (pe, s)) for pe in (0, 1) for s in Q.SEEDS]
            + [('ett', (ds, pl, s)) for ds, pl in ETT_CELLS for s in SEEDS3])


def mkey(kind, key):
    return '|'.join(str(x) for x in ((kind,) + tuple(key)))


def stored(kind, key):
    """(suite, RESULT line, row dict, weight file name)"""
    if kind == 'A':
        return e18_row(*key) + ('checkpoint.pth',)
    if kind == 'mb':
        suite, line, d = Q.result_row('F', *key)
        return suite, line, d, 'best+model.pt'
    return ett_row(*key) + ('checkpoint.pth',)


def identity(kind, key):
    """file hashes of the stored checkpoint at its ORIGINAL path (no fallback: a missing folder stops)."""
    suite, line, d, wname = stored(kind, key)
    ms = os.path.join(d['dir'], 'model_state')
    if not os.path.isdir(ms):
        stop(f'{mkey(kind, key)}: original checkpoint folder missing ({d["dir"]}); a backup copy may exist (A: {BACKUP_E18}) and is not read')
    wp, cp = os.path.join(ms, wname), os.path.join(ms, 'config.pt')
    if not (os.path.isfile(wp) and os.path.isfile(cp)):
        stop(f'{mkey(kind, key)}: missing {wname} / config.pt')
    ident = dict(dir=d['dir'], weight=wname, weight_sha256=Q.file_sha(wp), config_sha256=Q.file_sha(cp),
                 result_sha256=hashlib.sha256(line.encode()).hexdigest())
    return ident, suite, line, d


def load_manifest(path=MANIFEST):
    if not os.path.isfile(path):
        stop(f'manifest {path} missing')
    man = CE.loads_strict(open(path).read())
    want = {mkey(k[0], k[1:] if k[0] == 'A' else k[1]) for k in all_keys()}
    if set(man.get('ckpt', {})) != want:
        stop(f'manifest keys {sorted(set(man.get("ckpt", {})) ^ want)}')
    for k, v in man['ckpt'].items():
        if set(v) != {'dir', 'weight', 'weight_sha256', 'config_sha256', 'result_sha256', 'source'}:
            stop(f'manifest {k}: fields {sorted(v)}')
    return man


def verify_identity(kind, key, man=None):
    man = man or load_manifest()
    ident, suite, line, d = identity(kind, key)
    ref = man['ckpt'][mkey(kind, key)]
    bad = [f for f in ident if ident[f] != ref[f]]
    if bad:
        stop(f'{mkey(kind, key)}: differs from the manifest in {bad}')
    return ident, suite, line, d


def make_manifest(out=MANIFEST):
    """one-off, before registration: hashes of the 31 checkpoints; E18 cross-checked against the qa17 decision (6dd0070fc), MIT-BIH
    against the qa19 rows (model / config / RESULT hashes); ETT computed here (no earlier record of these files' hashes)."""
    q17 = CE.loads_strict(open(os.path.join(C.FC, 'flif-v1-qa17', 'flif-v1-qa17-decision.json')).read())['weights_sha256']
    q19 = {}
    for p in sorted(glob.glob(os.path.join(C.RES, 'flif-v1-mitbih-qint', 'rows-shard*.jsonl'))):
        for ln in open(p):
            r = CE.loads_strict(ln)
            q19[tuple(r['key'])] = r
    ck = {}
    for k in all_keys():
        kind, key = k[0], (k[1:] if k[0] == 'A' else k[1])
        ident, suite, line, d = identity(kind, key)
        if kind == 'A':
            ref = q17.get(d['dir'], {}).get('checkpoint.pth')
            if ref != ident['weight_sha256']:
                stop(f'{mkey(kind, key)}: checkpoint.pth sha256 differs from the qa17 decision ({ref})')
            src = 'checkpoint.pth sha256 = flif-v1-qa17-decision.json weights_sha256 (6dd0070fc); config / RESULT hashes computed 12-23'
        elif kind == 'mb':
            r = q19.get(('F',) + tuple(key))
            if r is None or (r['model_sha256'], r['config_sha256'], r['result_sha256']) != (ident['weight_sha256'], ident['config_sha256'],
                                                                                         ident['result_sha256']):
                stop(f'{mkey(kind, key)}: differs from the qa19 row')
            src = 'weight / config / RESULT sha256 = flif-v1-mitbih-qint rows (qa19)'
        else:
            src = 'computed 2026-12-23 (qa26 registration; no earlier hash record)'
        ck[mkey(kind, key)] = dict(ident, source=src)
    with open(out, 'x') as fh:
        fh.write(json.dumps(dict(made='2026-12-23 qa26', base='6dd0070fc', backup_e18=BACKUP_E18, ckpt=ck), indent=1, allow_nan=False) + '\n')
    return ck


# ------------------------------------------------------------------------------------------------------------------ build
def build_e18(name, d):
    from load_model import LOAD_MODEL
    from forecast_wrap import Forecaster
    cfg = torch.load(os.path.join(d['dir'], 'model_state', 'config.pt'), map_location='cpu')
    want = dict(prefix_len=PLEN, prefix_use='neo', prefix_tokens=NPRE, prefix_attn=0, seq_len=PLEN + LREC, ssa_pe=1, neo_neuron='pop_lif',
                neo_readout='memd', neo_res='ms', fc_head='flat', data='ETTh2', pred_len=96, patch_size=8)
    bad = {k: cfg.get(k) for k, v in want.items() if cfg.get(k) != v}
    if bad or int(cfg['seed']) != int(d['seed']):
        stop(f'{d["dir"]}: config {bad}')
    a = NS(**dict(cfg, device='cuda'))
    a.seq_len = LREC
    torch.manual_seed(0)
    inner = LOAD_MODEL[a.model](a, True)
    a.seq_len = PLEN + LREC
    m = Forecaster(inner, a.embed_dim, a.pred_len, bias=a.bias, head_kind='flat', head_dim=getattr(a, 'fc_head_dim', 8), seq_len=LREC,
                   head_dropout=float(a.head_dropout), prefix_len=PLEN, prefix_use='neo', prefix_mode=a.prefix_mode, shuffle_seed=int(a.seed))
    m.load_state_dict(torch.load(os.path.join(d['dir'], 'model_state', 'checkpoint.pth'), map_location='cpu'))   # strict
    m = m.cuda().eval()
    m.train_mode = 'testing'
    s = m.inner.data_block[0].ssa if len(m.inner.data_block) == 1 else None
    if (m.n_prefix != NPRE or m.inner.num_patches != NREC or s is None or m.prefix_mode != E18_COND[name][2]
            or bool(getattr(s, 'late_fuse', False)) != (name == 'L') or not getattr(s, 'q_direct', False) or not s.pe):
        stop(f'E18 {name}: model shape / prefix mode / attention form')
    return m, m.inner, a, s


def build_ett(d):
    m, body, a = OC.build(d['dir'])
    s = body.data_block[0].ssa if len(body.data_block) == 1 else None
    if m.prefix_len or body.num_patches != 24 or s is None or body.neo_memoryless or not getattr(s, 'q_direct', False) \
            or getattr(s, 'late_fuse', False):
        stop('ETT model shape / attention form')
    return m, body, a, s


_LD = {}


def ett_arrays(a):
    from train_forecast import data_args
    from data_provider.data_factory import data_provider
    key = (a.data, int(a.pred_len), int(a.seq_len))
    if key not in _LD:
        dl = data_provider(data_args(a, a), 'test')[1]
        xs, ys = [], []
        for x, y, _, _ in dl:
            xs.append(x.float()); ys.append(y.float()[:, -a.pred_len:, :])
        _LD[key] = (torch.cat(xs), torch.cat(ys))
    return _LD[key]


def subset_idx(n, k):
    return torch.as_tensor(np.unique(np.linspace(0, n - 1, min(k, n)).round().astype(int)))


# ------------------------------------------------------------------------------------------------------------- forwards
class Cap:
    """hooks: q (q_bn output [B', N, C]), k / v (spikes [T, B', N, C]), z (attention-LIF input [T, B', N, C]), f (the head output,
    normalised forecast [B', H], forecasters), lf (lf_bn output), tok (the tokens entering the Neocortex [Np + N, B', 1, P], prefix
    models), and per Neocortex neuron its spikes: sums over the steps < t0 (prefix) and >= t0 (recent) and per-unit counts. Every
    hook call is counted. 'want' keys are accumulated (take() stops on a wanted key that never arrived); 'latest' keys keep only the
    last tensor (consumed by the caller with pop_last, Codex AZ P1-1)."""
    def __init__(self, m, ssa, neurons, t0=0):
        self.m, self.ssa, self.neurons, self.t0 = m, ssa, neurons, t0
        self.reset(())

    def __enter__(self):
        s = self.ssa
        self.h = [s.q_bn.register_forward_hook(lambda mod, i, o: self._put('q', o.transpose(-1, -2))),
                  s.k_lif.register_forward_hook(lambda mod, i, o: self._put('k', o)),
                  s.v_lif.register_forward_hook(lambda mod, i, o: self._put('v', o)),
                  s.attn_lif.register_forward_pre_hook(lambda mod, i: self._put('z', i[0]))]
        if hasattr(self.m, 'head') and hasattr(self.m, 'pred_len'):
            self.h.append(self.m.head.register_forward_hook(lambda mod, i, o: self._put('f', o)))
        if getattr(s, 'lf_bn', None) is not None:
            self.h.append(s.lf_bn.register_forward_hook(lambda mod, i, o: self._put('lf', o.transpose(-1, -2))))
        for j, n in enumerate(self.neurons):
            self.h.append(n.register_forward_hook(lambda mod, i, o, j=j: self._spk(j, o)))
        self.inner = getattr(self.m, 'inner', None) if getattr(self.m, 'prefix_len', 0) else None
        if self.inner is not None:
            orig = type(self.inner).neo_prefix_forward.__get__(self.inner)

            def npf(neo_in, n_pre, org_seq=None):
                self._put('tok', neo_in)
                return orig(neo_in, n_pre, org_seq)
            self.inner.neo_prefix_forward = npf
        return self

    def _put(self, n, t):
        self.calls[n] = self.calls.get(n, 0) + 1
        if n in self.want:
            self.cap.setdefault(n, []).append(t.detach().clone())
        if n in self.latest:
            if n in self.last:
                stop(f'hook {n}: a second output before the last one was consumed')
            self.last[n] = t.detach()

    def pop_last(self, n):
        if n not in self.last:
            stop(f'hook {n}: no output in this batch')
        return self.last.pop(n)

    def _spk(self, j, o):
        self.calls[f'neuron{j}'] = self.calls.get(f'neuron{j}', 0) + 1
        s = (o[0] if isinstance(o, tuple) else o).detach()
        t0 = self.t0 if s.shape[0] > self.t0 else 0
        f = self.fire[j]
        f['pre'] += float(s[:t0].double().sum()); f['pre_n'] += s[:t0].numel()
        f['rec'] += float(s[t0:].double().sum()); f['rec_n'] += s[t0:].numel()
        u = s.double().sum((0, 1))
        f['unit'] = u if f['unit'] is None else f['unit'] + u

    def __exit__(self, *exc):
        for h in self.h:
            h.remove()
        if self.inner is not None:
            self.inner.__dict__.pop('neo_prefix_forward', None)
        return False

    def reset(self, want, latest=()):
        self.want, self.latest, self.cap, self.last, self.calls = set(want), set(latest), {}, {}, {}
        self.fire = [dict(pre=0., pre_n=0, rec=0., rec_n=0, unit=None) for _ in self.neurons]

    def take(self):
        if self.last:
            stop(f'unconsumed hook outputs {sorted(self.last)}')
        out = {}
        for n in self.want:
            v = self.cap.get(n)
            if not v:
                stop(f'hook {n}: wanted but never called')
            out[n] = torch.cat(v, 1) if n in ('k', 'v', 'z', 'tok') else torch.cat(v, 0)
        fire = [dict(pre=(f['pre'] / f['pre_n'] if f['pre_n'] else None), rec=(f['rec'] / f['rec_n'] if f['rec_n'] else None),
                     silent=(float((f['unit'] == 0).double().mean()) if f['unit'] is not None else None)) for f in self.fire]
        calls = dict(self.calls)
        self.reset(())
        return out, fire, calls


class PrefixCtl:
    """Forecaster._prefix_tok patched (instance attribute, removed on exit): mode 'donor' (ctx['zp'] = the donor rows' normalised
    prefixes), 'blank' (zeros), 'shuffle' (ctx['perm'] = one fixed token order), 'shift' (the formed tokens + 1; gate G2 only),
    None = unchanged."""
    def __init__(self, fc):
        self.fc, self.ctx = fc, {'mode': None}
        self.orig = type(fc)._prefix_tok.__get__(fc)

    def __enter__(self):
        orig, ctx = self.orig, self.ctx

        def tok(zp):
            md = ctx['mode']
            if md == 'donor':
                g = ctx['zp']
                if g.shape != zp.shape or g.dtype != zp.dtype:
                    stop(f'donor prefix {tuple(g.shape)} vs {tuple(zp.shape)}')
                zp = g
            t = orig(zp)
            if md == 'blank':
                return torch.zeros_like(t)
            if md == 'shuffle':
                return t.index_select(0, ctx['perm'].to(t.device))
            if md == 'shift':
                return t + 1.
            if md not in (None, 'donor'):
                stop(f'prefix mode {md}')
            return t
        self.fc._prefix_tok = tok
        return self

    def __exit__(self, *exc):
        self.fc.__dict__.pop('_prefix_tok', None)
        return False


@torch.no_grad()
def norm_prefix(X, bs=64):
    """the normalised, clipped prefix rows [W * C, 1, 240] of every window, exactly as Forecaster.forward forms them (same ops, batches)"""
    out = []
    for s in range(0, len(X), bs):
        x = X[s:s + bs].to(DEV)
        B, L, Cc = x.shape
        xr = x[:, PLEN:]
        means = xr.mean(1, keepdim=True)
        stdev = torch.sqrt(torch.var(xr - means, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x = (x - means) / stdev
        c = float(L - PLEN - 1) ** 0.5
        x = torch.cat([x[:, :PLEN].clamp(-c, c), x[:, PLEN:]], 1)
        out.append(x.permute(0, 2, 1).reshape(B * Cc, 1, L)[..., :PLEN].cpu())
    return torch.cat(out)


def donor_rows(zp_all, j, Cc):
    """the normalised prefix rows of windows j (same channel order), [len(j) * C, 1, 240]"""
    return zp_all.reshape(-1, Cc, 1, PLEN)[j].reshape(-1, 1, PLEN)


@torch.no_grad()
def ett_pass(m, X, Y, cap, want=(), pc=None, donor=None, zp_all=None, f0=None, bs=64):
    """forecasts over X: MSE / MAE, per-horizon-quarter MSE, captured tensors, firing, hook calls; f0 = the original normalised
    forecasts [W * C, H] of the same windows (then the forecast change P: mean over rows of |f' - f| / |f|, rows with |f| <= 1e-12
    left out and counted, plus the pooled ratio sum |f' - f| / sum |f|); donor = donor window index per window (part A)."""
    cap.reset(want, latest=(('f',) if f0 is not None else ()))
    se = ae = 0.
    cnt, nb = 0, 0
    H = Y.shape[1]
    segs = np.zeros(4)
    frel, fn, fz, dnum, dden, dmin = 0., 0, 0, 0., 0., math.inf
    Cc = X.shape[2]
    for s in range(0, len(X), bs):
        nb += 1
        x, y = X[s:s + bs].to(DEV), Y[s:s + bs].to(DEV)
        if donor is not None:
            pc.ctx['zp'] = donor_rows(zp_all, donor[s:s + bs], Cc).to(DEV)
        functional.reset_net(m)
        o = m(x)
        functional.reset_net(m)
        d = (o - y).double()
        se += float((d ** 2).sum()); ae += float(d.abs().sum()); cnt += d.numel()
        for qi in range(4):
            segs[qi] += float((d[:, qi * H // 4:(qi + 1) * H // 4] ** 2).sum())
        if f0 is not None:
            f = cap.pop_last('f').double()
            g = f0[s * Cc:s * Cc + f.shape[0]].to(DEV).double()
            if g.shape != f.shape:
                stop(f'reference forecasts {tuple(g.shape)} vs {tuple(f.shape)}')
            dn = g.norm(dim=-1)
            okr = dn > 1e-12
            dd = (f - g).norm(dim=-1)
            frel += float((dd[okr] / dn[okr]).sum()); fn += int(okr.sum()); fz += int((~okr).sum())
            dnum += float(dd.sum()); dden += float(dn.sum()); dmin = min(dmin, float(dn.min()))
    if donor is not None:
        pc.ctx.pop('zp', None)
    got, fire, calls = cap.take()
    P = dict(mse=se / cnt, mae=ae / cnt, n=cnt, seg_mse=(segs / (cnt / 4)).tolist(), frel=(frel / fn if fn else None), frel_n=fn,
             frel_zero=fz, frel_pooled=(dnum / dden if dden else None), f_den_min=(dmin if f0 is not None else None), fire=fire, nb=nb)
    return P, got, calls


@torch.no_grad()
def mb_pass(m, X, cap, want=(), bs=512, Y=None):
    """logits (float64, CPU), hook captures, firing, calls; with Y also the macro-F1 by the stored rule (utils.get_pred = GPU top-1 on
    the float32 logits, torcheval on the GPU; Codex AZ P2-7) and the number of exact top-2 logit ties."""
    from torcheval.metrics import MulticlassF1Score
    from utils import get_pred
    cap.reset(want)
    zs, nb, ties = [], 0, 0
    f1 = MulticlassF1Score(num_classes=5, average='macro').to(DEV) if Y is not None else None
    for s in range(0, len(X), bs):
        nb += 1
        functional.reset_net(m)
        z = m(X[s:s + bs].to(DEV))
        functional.reset_net(m)
        z = z[0] if isinstance(z, tuple) else z
        if f1 is not None:
            f1.update(get_pred(z), Y[s:s + bs].to(DEV))
        t2 = z.topk(2, dim=1).values
        ties += int((t2[:, 0] == t2[:, 1]).sum())
        zs.append(z.detach().double().cpu())
    got, fire, calls = cap.take()
    return dict(z=torch.cat(zs), f1=(f1.compute().item() if f1 is not None else None), ties=ties, nb=nb, fire=fire), got, calls


# -------------------------------------------------------------------------------------------------------------- metrics
def heads(t, H):
    return t.reshape(*t.shape[:-1], H, t.shape[-1] // H)


def bias_rows(ssa, N, H):
    if not ssa.pe:
        return torch.zeros(N, H, N, dtype=torch.float64, device=DEV)
    B = ssa.relative_bias_table.detach().double()[ssa.rel_pos_idx]          # [N (query), N (key), H]
    return B.permute(0, 2, 1).contiguous().to(DEV)


def kv_heads(K, H):
    """[T, n, N, C] -> [T, n, H, N, dh] float64"""
    T, n, N, Cc = K.shape
    return K.double().reshape(T, n, N, H, Cc // H).permute(0, 1, 3, 2, 4).contiguous()


def z_recon(q, K, V, ssa, H, Zc, chunk=512):
    """max |Z_reconstructed - Z_captured| and max |Z_captured|: Z = (scale q K^T + bias) V per head, float64 (Codex AZ P2-5)"""
    N = q.shape[1]
    Bq = bias_rows(ssa, N, H).permute(1, 0, 2)                              # [H, N(i), N(j)]
    err, zmax = 0., float(Zc.abs().max())
    for s in range(0, q.shape[0], chunk):
        Qh = heads(q[s:s + chunk].to(DEV).double(), H)                       # [n, N, H, dh]
        Kh, Vh = kv_heads(K[:, s:s + chunk].to(DEV), H), kv_heads(V[:, s:s + chunk].to(DEV), H)
        S_ = ssa.scale * torch.einsum('bihd,tbhjd->tbhij', Qh, Kh) + Bq[None, None]
        Zr = torch.einsum('tbhij,tbhjd->tbihd', S_, Vh).reshape(*Zc[:, s:s + chunk].shape)
        err = max(err, float((Zr - Zc[:, s:s + chunk].to(DEV).double()).abs().max()))
    return err, zmax


def score_metrics(q0, q1, K, V, ssa, H, chunk=1024):
    """pooled over the query positions and subset rows: Q.score_block sums (centred score, reversals, top-1, Z) and query-level sums;
    q [n, N, C]. Q = mean over (row, head, position) of |q' - q| / |q| (heads with |q| <= 1e-12 left out and counted), with the pooled
    ratio beside; S = Q.score_block centred-score relative change (rows with a zero centred score left out, counted); Z likewise."""
    N = q0.shape[1]
    Bt = bias_rows(ssa, N, H)
    tot, qtot, per_pos = {}, {}, []
    qz, qn, qnum, qden, qmin = 0, 0, 0., 0., math.inf
    for t in range(N):
        rs, cnt = 0., 0
        for s in range(0, q0.shape[0], chunk):
            a, b = heads(q0[s:s + chunk, t].to(DEV).double(), H), heads(q1[s:s + chunk, t].to(DEV).double(), H)
            Kh, Vh = kv_heads(K[:, s:s + chunk].to(DEV), H), kv_heads(V[:, s:s + chunk].to(DEV), H)
            sb = Q.score_block(a, b, Kh, Vh, Bt[t], ssa.scale)
            for k_, v_ in sb.items():
                tot[k_] = tot.get(k_, 0) + v_
            qb = Q.query_block(a, b)
            for k_, v_ in qb.items():
                qtot[k_] = (max(qtot.get(k_, 0), v_) if k_ == 'nrel_max' else qtot.get(k_, 0) + v_)
            an = a.norm(dim=-1)
            ok = an > 1e-12
            dd = (b - a).norm(dim=-1)
            rs += float((dd[ok] / an[ok]).sum()); cnt += int(ok.sum()); qz += int((~ok).sum())
            qnum += float(dd.sum()); qden += float(an.sum()); qmin = min(qmin, float(an.min()))
        per_pos.append(rs / cnt if cnt else None)
        qn += cnt
    valid = [x for x in per_pos if x is not None]
    return dict(score=tot, query=qtot, qrel_pos=per_pos, qrel=(float(np.mean(valid)) if len(valid) == N else None), q_zero=qz,
                q_den_min=qmin, qrel_pooled=(qnum / qden if qden else None))


def nc_query(q0, q1, H):
    """q1 rescaled to the per-head size of q0 (Q.norm_control: zero-norm heads stop; rows with q1 == q0 keep q0); returns the query and
    the max relative size error"""
    a, b = heads(q0.to(DEV).double(), H), heads(q1.to(DEV).double(), H)
    nc = Q.norm_control(a, b)
    err = float((nc.norm(dim=-1) / a.norm(dim=-1) - 1).abs().max())
    return nc.reshape(q0.shape), err


def rates(sc):
    s = sc['score']
    dv = lambda a, b: (a / b) if b else None
    return dict(cen=dv(s['cen_sum'], s['cen_n']), cen_n=s['cen_n'], rows=s['rows'], rev=dv(s['rev'], s['pairs']),
                rev_robust=dv(s['rev_robust'], s['pairs']), top1=dv(s['top1_ch'], s['top1_n']), zrel=dv(s['zrel_sum'], s['zrel_n']),
                zrel_n=s['zrel_n'], zang=dv(s['zang_sum'], s['zang_n']), qang=dv(sc['query']['ang_sum'], sc['query']['ang_n']),
                qnrel=dv(sc['query']['nrel_sum'], sc['query']['ang_n']), qrel=sc['qrel'], qrel_pos=sc['qrel_pos'],
                qrel_pos_max=max((x for x in sc['qrel_pos'] if x is not None), default=None), q_zero=sc['q_zero'], q_den_min=sc['q_den_min'],
                qrel_pooled=sc['qrel_pooled'])


def maxabs(a, b):
    return float((a.double() - b.double()).abs().max()) if a.numel() else 0.


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and bool(torch.equal(a, b))


def binary(t):
    return bool(((t == 0) | (t == 1)).all())


def calls_ok(calls, nb, names):
    return all(calls.get(n) == nb for n in names) and set(calls) == set(names)


def check_now(gates, names, row):
    """Codex AZ P2-10: stop at the first failed gate group (the partial row goes to a separate diagnostic file)"""
    bad = gate_fail_names({k: gates[k] for k in names if k in gates}, {k: GATES[k] for k in names})
    if bad:
        raise GateFail(bad, row)


# --------------------------------------------------------------------------------------------------------- part A one key
def apply_a(cond, iv, pc, nW, perms):
    """sets the state / prefix intervention of a part-A condition; returns the donor index per window (or None)."""
    iv.clear()
    pc.ctx['mode'] = None
    if cond in ('Rd', 'Rs', 'Rds'):
        iv.set_all(reset_at=NPRE, reset={'Rd': 'd', 'Rs': 's', 'Rds': 'ds'}[cond])
    elif cond == 'Rd_naive':
        iv.set_all(reset_at=NPRE, reset='d', naive=True)
    elif cond == 'blank':
        pc.ctx['mode'] = 'blank'
    elif cond.startswith('shuf'):
        pc.ctx['mode'] = 'shuffle'
        pc.ctx['perm'] = perms[int(cond[4:])]
    elif cond.startswith('donor') or cond == 'self':
        pc.ctx['mode'] = 'donor'
        return torch.arange(nW) if cond == 'self' else C.donors('ett', nW, int(cond[5:]), gap=GAP)
    elif cond != 'orig':
        stop(f'condition {cond}')
    return None


def token_check(cond, tc, to, pc, zp_all, sub, don, perm, Cc):
    """the tokens [Np + N, B', 1, P] the Neocortex received under a condition (tc) vs the original (to) on the subset (Codex AZ P2-4)"""
    rec_same = same(tc[NPRE:], to[NPRE:])
    if cond in ('orig', 'Rd', 'Rs', 'Rds', 'Rd_naive', 'self'):
        return dict(recent_same=rec_same, prefix_ok=same(tc[:NPRE], to[:NPRE]), differ_frac=0.)
    if cond == 'blank':
        return dict(recent_same=rec_same, prefix_ok=bool((tc[:NPRE] == 0).all()), differ_frac=None)
    if cond.startswith('shuf'):
        ok = (sorted(perm.tolist()) == list(range(NPRE)) and perm.tolist() != list(range(NPRE))
              and same(tc[:NPRE], to[:NPRE].index_select(0, perm.to(to.device))))
        return dict(recent_same=rec_same, prefix_ok=ok, differ_frac=None)
    exp = pc.orig(donor_rows(zp_all, don[sub], Cc).to(DEV))                  # the donor windows' own prefix tokens, same channel
    diff = (tc[:NPRE] != to[:NPRE]).flatten(2).any(-1).any(0).double().mean()
    return dict(recent_same=rec_same, prefix_ok=same(tc[:NPRE], exp), differ_frac=float(diff))


def one_a(name, seed, mode='full', conds=None, man=None):
    """mode 'full' (registered), 'smoke' (32-window subset; every condition's 'whole-test' pass runs on that subset), 'e2e' (the full
    subset and whole test for the given conditions only)"""
    t0 = time.time()
    kind, key = 'A', (name, seed)
    ident, suite, line, d = verify_identity(kind, key, man)
    m, body, a, ssa = build_e18(name, d)
    SI.check_args(a, body)
    st0 = Q.state_hash(m)
    X, Y = ett_arrays(a)
    nW, Cc = len(X), X.shape[2]
    H = ssa.num_heads
    conds = tuple(conds or CONDS_A[name])
    gates = {}
    row = dict(part='A', name=name, seed=seed, suite=suite, ckpt=ident, ckpt_sha=d['sha'], result=dict(mse=d['mse'], mae=d['mae']),
               eval_sha=C.EVAL_SHA, backend=CE.BACKEND, n_windows=nW, n_sub=None, gates=gates, conds={}, shapes={}, smoke=(mode != 'full'),
               mode=mode, time_s=None)
    with StateIV(body) as iv, PrefixCtl(m) as pc, Cap(m, ssa, iv.neurons, t0=NPRE) as cap:
        sub = subset_idx(nW, NSMOKE if mode == 'smoke' else NSUB['A'])
        row['n_sub'] = len(sub)
        Xs, Ys = X[sub], Y[sub]
        gates['G_struct'] = (len(iv.neurons) == NNEU['A'] and nW == N_WIN[('ETTh2', 96)] and X.shape[1:] == (PLEN + LREC, 7)
                             and Y.shape[1:] == (96, 7))
        check_now(gates, ['G_struct'], row)
        # G1: the original forward (no instance forward) vs the installed forward without options, on the subset
        wantg = ('q', 'k', 'v', 'z', 'f', 'tok') + (('lf',) if name == 'L' else ())
        with iv.original():
            P0, g0, c0 = ett_pass(m, Xs, Ys, cap, want=wantg)
        P1, g1, c1 = ett_pass(m, Xs, Ys, cap, want=wantg)
        names = set(wantg) | {f'neuron{j}' for j in range(len(iv.neurons))}
        gates['G1_identity'] = all(same(g0[k], g1[k]) for k in g0) and P0['mse'] == P1['mse']
        gates['G1_hook_calls'] = calls_ok(c0, P0['nb'], names) and calls_ok(c1, P1['nb'], names)
        gates['G1_kv_binary'] = binary(g1['k']) and binary(g1['v'])
        zerr, zmax = z_recon(g1['q'], g1['k'], g1['v'], ssa, H, g1['z'])
        gates['G1_z_recon_rel'] = zerr / (1. + zmax)
        zp_all = norm_prefix(X)
        zp_s = zp_all.reshape(-1, Cc, 1, PLEN)[sub].reshape(-1, 1, PLEN)
        gates['G1_tokens_own'] = same(g1['tok'][:NPRE], pc.orig(zp_s.to(DEV))) and g1['tok'].shape == (NPRE + NREC, len(sub) * Cc, 1, 8)
        row['shapes'] = {k: list(v.shape) for k, v in g1.items()}
        check_now(gates, ['G1_identity', 'G1_hook_calls', 'G1_kv_binary', 'G1_z_recon_rel', 'G1_tokens_own'], row)
        # G0: whole-test metric = RESULT; the orig condition through the condition path (f0) gives the same metric and P = 0 exactly
        Pw, gw, _ = ett_pass(m, X, Y, cap, want=('f',))
        gates['G0_mse_dev'] = abs(Pw['mse'] - float(d['mse']))
        gates['G0_mae_dev'] = abs(Pw['mae'] - float(d['mae']))
        gates['G0_n'] = Pw['n'] == int(d['n'])
        f0 = gw['f'].cpu()
        Xc, Yc, f0c, dsub = (Xs, Ys, g1['f'].cpu(), sub) if mode == 'smoke' else (X, Y, f0, torch.arange(nW))
        Pb, _, _ = ett_pass(m, Xc, Yc, cap, pc=pc, f0=f0c)
        gates['G0_base_path'] = Pb['mse'] == (P1['mse'] if mode == 'smoke' else Pw['mse']) and Pb['frel'] == 0.   # rows with a zero reference forecast (all-zero head input; the flat head has no bias) are counted in frel_zero
        check_now(gates, ['G0_mse_dev', 'G0_mae_dev', 'G0_n', 'G0_base_path'], row)
        # G2: Rds = the original forward with the prefix not read (query and forecast each bitwise); Rds invariant to the prefix
        apply_a('Rds', iv, pc, nW, None)
        _, gR, _ = ett_pass(m, Xs, Ys, cap, want=('q', 'f'))
        iv.clear()
        with iv.original():
            m.prefix_use = 'none'
            try:
                _, gN, _ = ett_pass(m, Xs, Ys, cap, want=('q', 'f'))
            finally:
                m.prefix_use = 'neo'
        gates['G2_rds_noprefix_q_bitwise'] = same(gR['q'], gN['q'])
        gates['G2_rds_noprefix_f_bitwise'] = same(gR['f'], gN['f'])
        gates['G2_rds_noprefix_maxabs_q'] = maxabs(gR['q'], gN['q'])
        gates['G2_rds_noprefix_maxabs_f'] = maxabs(gR['f'], gN['f'])
        iv.set_all(reset_at=NPRE, reset='ds')
        pc.ctx['mode'] = 'shift'
        _, gRs, _ = ett_pass(m, Xs, Ys, cap, want=('q', 'f', 'tok'))
        gates['G2_rds_prefix_invariant_shift'] = (same(gRs['f'], gR['f']) and same(gRs['q'], gR['q'])
                                                  and bool((gRs['tok'][:NPRE] != g1['tok'][:NPRE]).all()))
        pc.ctx['mode'] = 'donor'
        rev = torch.arange(len(Xs) - 1, -1, -1)                       # another window's prefix (reversed subset order)
        _, gRD, _ = ett_pass(m, Xs, Ys, cap, want=('q', 'f'), pc=pc, donor=rev, zp_all=zp_s)
        gates['G2_rds_prefix_invariant_donor'] = same(gRD['f'], gR['f']) and same(gRD['q'], gR['q'])   # vacuous for FC (blank prefix)
        # G3: self-donor = orig
        don = apply_a('self', iv, pc, len(Xs), None)
        _, gS, _ = ett_pass(m, Xs, Ys, cap, want=('q', 'f', 'tok'), pc=pc, donor=don, zp_all=zp_s)
        gates['G3_selfdonor_bitwise'] = same(gS['f'], g1['f']) and same(gS['q'], g1['q']) and same(gS['tok'], g1['tok'])
        check_now(gates, ['G2_rds_noprefix_q_bitwise', 'G2_rds_noprefix_f_bitwise', 'G2_rds_noprefix_maxabs_q', 'G2_rds_noprefix_maxabs_f',
                          'G2_rds_prefix_invariant_shift', 'G2_rds_prefix_invariant_donor', 'G3_selfdonor_bitwise'], row)
        perms = [torch.as_tensor(np.random.default_rng(100 + r).permutation(NPRE)) for r in range(3)]
        gates['G3_tokens'] = True
        gates['G3_donor_index'] = True
        gates['G4_kv_unchanged'] = True
        gates['G4_nc_norm_relerr_max'] = 0.
        for cond in conds:
            if cond == 'orig':
                row['conds'][cond] = dict(P=Pb, S=None, Snc=None, lf_rel=None, tok=None, fire_sub=None)
                continue
            don = apply_a(cond, iv, pc, nW, perms)
            if don is not None:
                gates['G3_donor_index'] = gates['G3_donor_index'] and bool((((don - torch.arange(nW)).abs() >= GAP) & (don >= 0) & (don < nW)).all())
            Ps, gs, _ = ett_pass(m, Xs, Ys, cap, want=('q', 'k', 'v', 'tok') + (('lf',) if name == 'L' else ()), pc=pc,
                                 donor=(None if don is None else don[sub]), zp_all=zp_all)
            tk = token_check(cond, gs['tok'], g1['tok'], pc, zp_all, sub, don, perms[int(cond[4:])] if cond.startswith('shuf') else None, Cc)
            tk_ok = tk['recent_same'] and tk['prefix_ok'] and (tk['differ_frac'] is None or not cond.startswith('donor') or name == 'FC'
                                                               or tk['differ_frac'] >= 0.99)
            gates['G3_tokens'] = gates['G3_tokens'] and tk_ok
            gates['G4_kv_unchanged'] = gates['G4_kv_unchanged'] and same(gs['k'], g1['k']) and same(gs['v'], g1['v'])
            S = rates(score_metrics(g1['q'], gs['q'], g1['k'], g1['v'], ssa, H))
            qn, nerr = nc_query(g1['q'], gs['q'], H)
            gates['G4_nc_norm_relerr_max'] = max(gates['G4_nc_norm_relerr_max'], nerr)
            Snc = rates(score_metrics(g1['q'], qn, g1['k'], g1['v'], ssa, H))
            lf = None
            if name == 'L':
                lf = float(((gs['lf'] - g1['lf']).double().norm(dim=-1) / g1['lf'].double().norm(dim=-1).clamp_min(1e-12)).mean())
            check_now(gates, ['G3_tokens', 'G3_donor_index', 'G4_kv_unchanged', 'G4_nc_norm_relerr_max'], row)
            Pc, _, _ = ett_pass(m, Xc, Yc, cap, pc=pc, donor=(None if don is None else don[dsub]), zp_all=zp_all, f0=f0c)
            row['conds'][cond] = dict(P=Pc, S=S, Snc=Snc, lf_rel=lf, tok=tk, fire_sub=Ps['fire'])
        iv.clear(); pc.ctx['mode'] = None
    gates['G5_state_same'] = Q.state_hash(m) == st0
    check_now(gates, ['G5_state_same'], row)
    row['time_s'] = round(time.time() - t0, 1)
    return row


# --------------------------------------------------------------------------------------------------------- part B one key
def weights_desc(iv, T, w0=None):
    """per neuron: soma weight stats per branch, window gains, effective impulse response h_d(n) = sum_k w_dk rho_k^n / tau_k (the
    linear response from a branch input to the soma input; not the memory length of the whole neuron) and its best single
    exponential. w0 = a constant weight (the initial value) instead of the trained weights."""
    out = []
    grid = torch.logspace(math.log10(1.05), math.log10(400.), 600, dtype=torch.float64, device=DEV)   # on the GPU: CPU MKL float64
    n_ = torch.arange(T, dtype=torch.float64, device=DEV)                                             # matmul crashes next to CUDA (12-11)
    E = (1. - 1. / grid).unsqueeze(1) ** n_.unsqueeze(0)                  # [G, T] single-exponential shapes
    En = E / E.norm(dim=1, keepdim=True)
    for name, n in zip(iv.names, iv.neurons):
        w = n.soma.weight.detach().double()                               # [D, K]
        if w0 is not None:
            w = torch.full_like(w, float(w0))
        tau = n.tau.double()
        rho = 1. - 1. / tau
        h = (w.unsqueeze(-1) * (rho.unsqueeze(-1) ** n_) / tau.unsqueeze(-1)).sum(1)   # [D, T]
        hn = h.norm(dim=1, keepdim=True).clamp_min(1e-30)
        proj = (h @ En.t())                                               # [D, G] best amplitude per shape
        best = proj.abs().argmax(1)
        resid = torch.sqrt((hn.squeeze(1) ** 2 - proj.gather(1, best[:, None]).squeeze(1) ** 2).clamp_min(0)) / hn.squeeze(1)
        win = w * (1. - rho ** T)                                         # window gain of each branch (unit step input over T steps)
        out.append(dict(name=name, w_mean=w.mean(0).tolist(), w_absmean=w.abs().mean(0).tolist(), w_neg_frac=(w < 0).double().mean(0).tolist(),
                        dc_signed=w.sum(1).mean().item(), win_mean=win.mean(0).tolist(), win_absmean=win.abs().mean(0).tolist(),
                        win_share=(win.abs().mean(0) / win.abs().mean(0).sum()).tolist(),
                        h_fit_resid_median=float(resid.median()), h_fit_resid_p90=float(resid.quantile(0.9)),
                        h_fit_tau_median=float(grid[best].median()), h_neg_sum_frac=float((h.sum(1) < 0).double().mean())))
    return out


def fit_fracs(m, iv, Xfit, bs):
    """RMS of the removed readout per neuron and branch on the training sample (full / carry), the soma-input RMS, and the matched
    fractions."""
    recs = [iv.new_record(i) for i in range(len(iv.neurons))]
    for i in range(len(iv.neurons)):
        iv.set(i, record=recs[i])
    with torch.no_grad():
        for s in range(0, len(Xfit), bs):
            functional.reset_net(m)
            m(Xfit[s:s + bs].to(DEV))
            functional.reset_net(m)
    iv.clear()
    out = []
    for r in recs:
        full = torch.sqrt(r['full_ss'] / r['n']).cpu()
        carry = torch.sqrt(r['carry_ss'] / r['n']).cpu()
        a = math.sqrt(r['a_ss'] / r['n'])
        out.append(dict(full_rms=full.tolist(), carry_rms=carry.tolist(), a_rms=a, full_frac=(full.min() / full).tolist(),
                        carry_frac=(carry.min() / carry).tolist(), full_rms_over_a=(full / a).tolist(), carry_rms_over_a=(carry / a).tolist()))
    return out


def apply_b(cond, iv, fr, rmasks):
    iv.clear()
    K = 4
    if cond == 'base':
        return
    if cond == 'carryall':
        iv.set_all(carry=torch.ones(K))
        return
    if cond == 'memoff_ref':                                         # gate G6 only
        iv.set_all(carry=torch.ones(K), soma_every=True)
        return
    if cond.startswith('rand'):
        for i, msk in enumerate(rmasks[int(cond[4:])]):
            iv.set(i, full=msk)
        return
    for pre, kind, matched in (('mfull', 'full', True), ('mcarry', 'carry', True), ('full', 'full', False), ('carry', 'carry', False)):
        if cond.startswith(pre) and cond[len(pre):].isdigit():
            k = TAUS.index(int(cond[len(pre):]))
            for i in range(len(iv.neurons)):
                c = torch.zeros(K)
                c[k] = fr[i][f'{kind}_frac'][k] if matched else 1.
                iv.set(i, **{kind: c})
            return
    stop(f'condition {cond}')


def rand_masks(iv, key):
    out = []
    for r in range(NRAND):
        h = hashlib.sha256(f'qa26|{key}|rand{r}'.encode()).hexdigest()
        g = torch.Generator().manual_seed(int(h[:15], 16))
        ms = []
        for n in iv.neurons:
            D, K = n.soma.weight.shape
            j = torch.randint(0, K, (D,), generator=g)
            ms.append(torch.zeros(D, K).scatter_(1, j[:, None], 1.))
        out.append(ms)
    return out


def with_record(iv):
    """adds a record to every neuron's current spec; returns the records"""
    recs = []
    for i, n in enumerate(iv.neurons):
        r = iv.new_record(i)
        iv.set(i, **dict(n._iv, record=r))
        recs.append(r)
    return recs


def one_b(task, key, mode='full', conds=None, man=None):
    t0 = time.time()
    key = tuple(key)
    ident, suite, line, d = verify_identity(task, key, man)
    if task == 'mb':
        pe, seed = key
        m, body, a, ssa = Q.build('F', pe, seed, d)
        X, Y = C.test_arrays('mb', m, a)
        Xfit = C.train_sample('mb', a, 512 if mode == 'smoke' else NFIT['mb']).float()
        bs, T, nexp = 512, 11, Q.NTEST_ALL
    else:
        ds, pl, seed = key
        m, body, a, ssa = build_ett(d)
        X, Y = ett_arrays(a)
        Xfit = C.train_sample('ett', a, 64 if mode == 'smoke' else NFIT['ett'])
        bs, T, nexp = 64, 24, N_WIN[(ds, pl)]
    SI.check_args(a, body)
    st0 = Q.state_hash(m)
    H = ssa.num_heads
    conds = tuple(conds or CONDS_B)
    gates = {}
    w0 = getattr(a, 'pop_soma_init', None)
    row = dict(part='B', task=task, key=list(key), suite=suite, ckpt=ident, ckpt_sha=d['sha'],
               result=(dict(f1=d['f1']) if task == 'mb' else dict(mse=d['mse'], mae=d['mae'])), eval_sha=C.EVAL_SHA, backend=CE.BACKEND,
               n=len(X), n_sub=None, gates=gates, fracs=None, desc=None, desc_init=None, soma_init=(None if w0 is None else float(w0)),
               conds={}, shapes={}, smoke=(mode != 'full'), mode=mode, time_s=None)

    def run(Xp, Yp, want=(), f0=None, labels=False):
        if task == 'mb':
            return mb_pass(m, Xp, cap, want=want, Y=(Yp if labels else None))
        return ett_pass(m, Xp, Yp, cap, want=want, f0=f0)

    with StateIV(body) as iv, Cap(m, ssa, iv.neurons, t0=0) as cap:
        sub = subset_idx(len(X), NSMOKE if mode == 'smoke' else NSUB[task])
        row['n_sub'] = len(sub)
        Xs, Ys = X[sub], Y[sub]
        gates['G_struct'] = (len(iv.neurons) == NNEU[task] and len(X) == nexp and bool(ssa.pe) == bool(int(getattr(a, 'ssa_pe', 0)))
                             and (task != 'mb' or bool(ssa.pe) == bool(key[0])))
        check_now(gates, ['G_struct'], row)
        wantg = ('q', 'k', 'v', 'z') + (('f',) if task == 'ett' else ())
        with iv.original():
            P0, g0, c0 = run(Xs, Ys, want=wantg)
        P1, g1, c1 = run(Xs, Ys, want=wantg)
        names = set(wantg) | {f'neuron{j}' for j in range(len(iv.neurons))}
        out0, out1 = (P0['z'], P1['z']) if task == 'mb' else (P0['mse'], P1['mse'])
        gates['G1_identity'] = all(same(g0[k], g1[k]) for k in g0) and (same(out0, out1) if task == 'mb' else out0 == out1)
        gates['G1_hook_calls'] = calls_ok(c0, P0['nb'], names) and calls_ok(c1, P1['nb'], names)
        gates['G1_kv_binary'] = binary(g1['k']) and binary(g1['v'])
        zerr, zmax = z_recon(g1['q'], g1['k'], g1['v'], ssa, H, g1['z'])
        gates['G1_z_recon_rel'] = zerr / (1. + zmax)
        row['shapes'] = {k: list(v.shape) for k, v in g1.items()}
        check_now(gates, ['G1_identity', 'G1_hook_calls', 'G1_kv_binary', 'G1_z_recon_rel'], row)
        # G0 whole test (stored metric); the base condition through the condition path
        if task == 'mb':
            f1, _ = C.evaluate('mb', m, body, a, X, Y)
            gates['G0_f1_dev'] = abs(f1 - float(d['f1']))
            Pw, _, _ = run(X, Y, labels=True)
            gates['G0_f1_rule_same'] = Pw['f1'] == f1                      # the condition path's F1 rule = the stored evaluation's
            zW0 = Pw['z']
            Xc, Yc, ref = (Xs, Ys, P1['z']) if mode == 'smoke' else (X, Y, zW0)
            Pb, _, _ = run(Xc, Yc, labels=True)
            gates['G0_base_path'] = same(Pb['z'], ref)
            check_now(gates, ['G0_f1_dev', 'G0_f1_rule_same', 'G0_base_path'], row)
        else:
            Pw, gw, _ = run(X, Y, want=('f',))
            gates['G0_mse_dev'] = abs(Pw['mse'] - float(d['mse']))
            gates['G0_mae_dev'] = abs(Pw['mae'] - float(d['mae']))
            f0 = gw['f'].cpu()
            Xc, Yc, f0c = (Xs, Ys, g1['f'].cpu()) if mode == 'smoke' else (X, Y, f0)
            Pb, _, _ = run(Xc, Yc, f0=f0c)
            gates['G0_base_path'] = Pb['mse'] == (P1['mse'] if mode == 'smoke' else Pw['mse']) and Pb['frel'] == 0.   # rows with a zero reference forecast (all-zero head input; the flat head has no bias) are counted in frel_zero
            check_now(gates, ['G0_mse_dev', 'G0_mae_dev', 'G0_base_path'], row)
        # G6: carry-all + soma reset every step = the ORIGINAL forward on the model's memoryless path (output and query each bitwise)
        apply_b('memoff_ref', iv, None, None)
        PA, gA, _ = run(Xs, Ys, want=('q',) + (('f',) if task == 'ett' else ()))
        iv.clear()
        keep = body.neo_memoryless
        with iv.original():
            body.neo_memoryless = True
            try:
                PM, gM, _ = run(Xs, Ys, want=('q',) + (('f',) if task == 'ett' else ()))
            finally:
                body.neo_memoryless = keep
        oA, oM = (PA['z'], PM['z']) if task == 'mb' else (gA['f'], gM['f'])
        gates['G6_memoff_out_bitwise'] = same(oA, oM)
        gates['G6_memoff_q_bitwise'] = same(gA['q'], gM['q'])
        gates['G6_memoff_maxabs_out'] = maxabs(oA, oM)
        gates['G6_memoff_maxabs_q'] = maxabs(gA['q'], gM['q'])
        fr = fit_fracs(m, iv, Xfit, bs)
        gates['G7_fracs'] = all(min(r[k]) > 0 and max(r[k]) <= 1 and abs(max(r[k]) - 1) < 1e-12 and all(math.isfinite(x) for x in r[k])
                                for r in fr for k in ('full_frac', 'carry_frac'))
        rm = rand_masks(iv, f'{task}|{list(key)}')
        gates['G7_rand_one_branch'] = all(bool((mk.sum(1) == 1).all()) for ms in rm for mk in ms)
        check_now(gates, ['G6_memoff_out_bitwise', 'G6_memoff_q_bitwise', 'G6_memoff_maxabs_out', 'G6_memoff_maxabs_q', 'G7_fracs',
                          'G7_rand_one_branch'], row)
        row['fracs'] = fr
        gates['G4_kv_unchanged'] = True
        for cond in conds:
            apply_b(cond, iv, fr, rm)
            recs = with_record(iv)
            Ps, gs, _ = run(Xs, Ys, want=('q', 'k', 'v'))
            rr = [dict(removed_over_a=(math.sqrt(r['rem_ss'] / r['a_ss']) if r['a_ss'] else None)) for r in recs]
            apply_b(cond, iv, fr, rm)                                  # the same condition without the record for the whole test
            gates['G4_kv_unchanged'] = gates['G4_kv_unchanged'] and same(gs['k'], g1['k']) and same(gs['v'], g1['v'])
            check_now(gates, ['G4_kv_unchanged'], row)
            S = rates(score_metrics(g1['q'], gs['q'], g1['k'], g1['v'], ssa, H)) if cond != 'base' else None
            if task == 'mb':
                Pc, _, _ = run(Xc, Yc, labels=True)
                ref = P1['z'] if mode == 'smoke' else zW0
                Pm = Q.pmetrics(ref, Pc['z'], Yc)
                Pm.update(f1=Pc['f1'], df1_main=100. * (Pc['f1'] - Pb['f1']), n_tie=Pc['ties'], n_tie_base=Pb['ties'], fire=Pc['fire'], nb=Pc['nb'])
            else:
                Pm, _, _ = run(Xc, Yc, f0=f0c)
            row['conds'][cond] = dict(P=Pm, S=S, fire_sub=Ps['fire'], rec=rr)
        iv.clear()
        row['desc'] = weights_desc(iv, T)
        row['desc_init'] = weights_desc(iv, T, w0=(0.25 if w0 is None else float(w0)))
    gates['G5_state_same'] = Q.state_hash(m) == st0
    check_now(gates, ['G5_state_same'], row)
    row['time_s'] = round(time.time() - t0, 1)
    return row


# ------------------------------------------------------------------------------------------------------------ row checks
GATES_A = dict(G_struct='true', G1_identity='true', G1_hook_calls='true', G1_kv_binary='true', G1_z_recon_rel='zrec', G1_tokens_own='true',
               G0_mse_dev='dev', G0_mae_dev='dev', G0_n='true', G0_base_path='true', G2_rds_noprefix_q_bitwise='true',
               G2_rds_noprefix_f_bitwise='true', G2_rds_noprefix_maxabs_q='zero', G2_rds_noprefix_maxabs_f='zero',
               G2_rds_prefix_invariant_shift='true', G2_rds_prefix_invariant_donor='true', G3_selfdonor_bitwise='true', G3_tokens='true',
               G3_donor_index='true', G4_kv_unchanged='true', G4_nc_norm_relerr_max='nc', G5_state_same='true')
GATES_B = dict(G_struct='true', G1_identity='true', G1_hook_calls='true', G1_kv_binary='true', G1_z_recon_rel='zrec', G0_base_path='true',
               G6_memoff_out_bitwise='true', G6_memoff_q_bitwise='true', G6_memoff_maxabs_out='zero', G6_memoff_maxabs_q='zero',
               G7_fracs='true', G7_rand_one_branch='true', G4_kv_unchanged='true', G5_state_same='true')
GATES_MB = dict(GATES_B, G0_f1_dev='f1', G0_f1_rule_same='true')
GATES_ETT = dict(GATES_B, G0_mse_dev='dev', G0_mae_dev='dev')
GATES = {**GATES_A, **GATES_MB, **GATES_ETT}                      # by name (the kinds agree where names are shared)
LIMIT = dict(dev=TOL_STORED, f1=TOL_F1, zrec=TOL_ZREC, nc=TOL_NC)


def isnum(x):
    return type(x) in (int, float) and math.isfinite(x)


def gate_fail_names(g, schema):
    """failed gate names; a missing gate counts as failed; NaN / wrong type fail (Codex AZ P1-3)"""
    bad = []
    for k, kind in schema.items():
        if k not in g:
            bad.append(f'{k} (missing)')
            continue
        v = g[k]
        if kind == 'true':
            if v is not True:
                bad.append(k)
        elif kind == 'zero':
            if type(v) is not float or v != 0.0:
                bad.append(k)
        elif not isnum(v) or isinstance(v, bool) or not (0 <= v <= LIMIT[kind]):
            bad.append(k)
    return bad


def walk_finite(x, path=''):
    """every number finite; None allowed; only dict / list / str / bool / int / float / None"""
    if isinstance(x, dict):
        for k, v in x.items():
            walk_finite(v, f'{path}.{k}')
    elif isinstance(x, list):
        for i, v in enumerate(x):
            walk_finite(v, f'{path}[{i}]')
    elif x is None or isinstance(x, (bool, str)):
        return
    elif isinstance(x, (int, float)):
        if not math.isfinite(x):
            stop(f'non-finite at {path}')
    else:
        stop(f'unexpected value type {type(x).__name__} at {path}')


ROWKEYS_A = {'part', 'name', 'seed', 'suite', 'ckpt', 'ckpt_sha', 'result', 'eval_sha', 'backend', 'n_windows', 'n_sub', 'gates', 'conds',
             'shapes', 'smoke', 'mode', 'time_s'}
ROWKEYS_B = {'part', 'task', 'key', 'suite', 'ckpt', 'ckpt_sha', 'result', 'eval_sha', 'backend', 'n', 'n_sub', 'gates', 'fracs', 'desc',
             'desc_init', 'soma_init', 'conds', 'shapes', 'smoke', 'mode', 'time_s'}
PKEYS_ETT = {'mse', 'mae', 'n', 'seg_mse', 'frel', 'frel_n', 'frel_zero', 'frel_pooled', 'f_den_min', 'fire', 'nb'}
SKEYS = {'cen', 'cen_n', 'rows', 'rev', 'rev_robust', 'top1', 'zrel', 'zrel_n', 'zang', 'qang', 'qnrel', 'qrel', 'qrel_pos', 'qrel_pos_max',
         'q_zero', 'q_den_min', 'qrel_pooled'}


def need(x, where):
    if not isnum(x) or isinstance(x, bool):
        stop(f'{where}: not a finite number ({x!r})')
    return x


def check_row(r, man, reg, conds=None, smoke_ok=False):
    """Codex AZ P1-3 / P1-5: exact fields, identity and provenance (manifest), registered commit, gates by schema, sample counts, the
    exact condition set and every value the judge reads; fail-closed. reg None: any non-empty sha (smoke / e2e only)."""
    walk_finite(r)
    part = r.get('part')
    if part == 'A':
        if set(r) != ROWKEYS_A:
            stop(f'row A fields {sorted(set(r) ^ ROWKEYS_A)}')
        name, seed = r['name'], r['seed']
        if name not in E18_COND or seed not in SEEDS3 or type(seed) is not int:
            stop(f'row A identity {name} {seed}')
        kind, key, where = 'A', (name, seed), f'A {name} {seed}'
        if r['suite'] != E18_SUITE or r['ckpt_sha'] != E18_SHA or r['n_windows'] != N_WIN[('ETTh2', 96)]:
            stop(f'{where}: suite / sha / n_windows')
        schema, want_conds = GATES_A, set(conds or CONDS_A[name])
    elif part == 'B':
        if set(r) != ROWKEYS_B:
            stop(f'row B fields {sorted(set(r) ^ ROWKEYS_B)}')
        task, key = r['task'], tuple(r['key'])
        where = f'B {task} {list(key)}'
        valid = {k[1] for k in all_keys() if k[0] == task}
        if task not in ('mb', 'ett') or key not in valid:
            stop(f'{where}: unexpected key')
        kind = task
        suite = Q.PARTS[('F', key[0], Q.part_of(key[1]))][0] if task == 'mb' else ETT_SUITES[key[1]][0]
        nexp = Q.NTEST_ALL if task == 'mb' else N_WIN[(key[0], key[1])]
        if r['suite'] != suite or r['n'] != nexp:
            stop(f'{where}: suite {r["suite"]} / n {r["n"]}')
        schema, want_conds = (GATES_MB if task == 'mb' else GATES_ETT), set(conds or CONDS_B)
    else:
        stop(f'row part {part!r}')
    ref = man['ckpt'][mkey(kind, key)]
    if r['ckpt'] != {k: ref[k] for k in ('dir', 'weight', 'weight_sha256', 'config_sha256', 'result_sha256')}:
        stop(f'{where}: checkpoint identity differs from the manifest')
    if not isinstance(r['eval_sha'], str) or not r['eval_sha'] or r['eval_sha'] == 'unknown' or (reg is not None and r['eval_sha'] != reg):
        stop(f'{where}: eval sha {r["eval_sha"]!r} (registered {reg})')
    if r['backend'] != CE.BACKEND:
        stop(f'{where}: backend')
    if (r['smoke'] is not False or r['mode'] != 'full') and not smoke_ok:
        stop(f'{where}: smoke / mode {r["mode"]}')
    nsub = NSMOKE if r['mode'] == 'smoke' else NSUB['A' if part == 'A' else kind]
    if r['n_sub'] != nsub:
        stop(f'{where}: n_sub {r["n_sub"]}')
    bad = gate_fail_names(r['gates'], schema)
    if bad or set(r['gates']) != set(schema):
        stop(f'{where}: gates {bad} {sorted(set(r["gates"]) ^ set(schema))}')
    if set(r['conds']) != want_conds:
        stop(f'{where}: conditions {sorted(set(r["conds"]) ^ want_conds)}')
    for c, v in r['conds'].items():
        w = f'{where} {c}'
        if part == 'A':
            if set(v) != {'P', 'S', 'Snc', 'lf_rel', 'tok', 'fire_sub'} or set(v['P']) != PKEYS_ETT:
                stop(f'{w}: fields')
            need(v['P']['mse'], f'{w}.P.mse'); need(v['P']['frel'], f'{w}.P.frel')
            if c == 'orig':
                if v['P']['frel'] != 0. or any(v[k] is not None for k in ('S', 'Snc', 'lf_rel', 'tok', 'fire_sub')):
                    stop(f'{w}: orig must be the base (P = 0, no subset readings)')
                continue
            if set(v['S']) != SKEYS or set(v['Snc']) != SKEYS:
                stop(f'{w}: S fields')
            for k in ('qrel', 'cen', 'zrel'):
                need(v['S'][k], f'{w}.S.{k}')
            need(v['Snc']['cen'], f'{w}.Snc.cen')
            if (v['lf_rel'] is None) != (r['name'] != 'L'):
                stop(f'{w}: lf_rel')
        else:
            if set(v) != {'P', 'S', 'fire_sub', 'rec'}:
                stop(f'{w}: fields')
            if kind == 'mb':
                need(v['P'].get('df1_main'), f'{w}.P.df1_main')
            else:
                if set(v['P']) != PKEYS_ETT:
                    stop(f'{w}: P fields')
                need(v['P']['mse'], f'{w}.P.mse')
            if c == 'base':
                if v['S'] is not None:
                    stop(f'{w}: base S')
                if (kind == 'mb' and v['P']['df1_main'] != 0.) or (kind == 'ett' and v['P']['frel'] != 0.):
                    stop(f'{w}: base change not 0')
            elif set(v['S']) != SKEYS:
                stop(f'{w}: S fields')
    return kind, key


def loads_rows(paths):
    rows = []
    for p in paths:
        for ln in open(p):
            if ln.strip():
                rows.append(CE.loads_strict(ln))
    return rows


def check_files(man):
    """re-hash every checkpoint at its original path against the manifest (summary stage)"""
    for k in all_keys():
        kind, key = k[0], (k[1:] if k[0] == 'A' else k[1])
        verify_identity(kind, key, man)


# ------------------------------------------------------------------------------------------------------------------ judge
EPS_PCT = 5e-7                                          # % / %p values (MSE R, F1 drop D, ETT D): mean within EPS of +-thr -> withheld
EPS_FRAC = 5e-9                                         # fractions (stage values Q / S / Z / P; = 5e-7 %): any seed within EPS of 1 %
STAGE_THR = 0.01                                        # transfer-chain stage: reached if every seed >= 1 %, negligible if every seed < 1 %


def verdict(xs, thr, need_n):
    """xs per seed / pair (unrounded floats of this run; the stored 6-decimal metrics are never read here, so no four-corner rounding
    check applies): 'pos' if mean >= thr and >= need_n values > 0, 'neg' if mean <= -thr and >= need_n values < 0, else 'ncd';
    'withheld' if the mean is within EPS_PCT of +-thr. NaN / missing stop."""
    if not xs or not all(isnum(x) for x in xs):
        stop(f'verdict on {xs}')
    mu = float(np.mean(xs))
    if abs(abs(mu) - thr) <= EPS_PCT:
        return 'withheld', mu
    npos, nneg = sum(1 for x in xs if x > 0), sum(1 for x in xs if x < 0)
    if mu >= thr and npos >= need_n:
        return 'pos', mu
    if mu <= -thr and nneg >= need_n:
        return 'neg', mu
    return 'ncd', mu


def stage(vals):
    if not vals or not all(isnum(v) for v in vals):
        stop(f'stage on {vals}')
    if any(abs(v - STAGE_THR) <= EPS_FRAC for v in vals):
        return 'withheld'
    if all(v >= STAGE_THR for v in vals):
        return 'reached'
    if all(v < STAGE_THR for v in vals):
        return 'negligible'
    return 'mixed'


CHAIN = (('Q', 'the mean later-query change was below 1 % in all three seeds under this intervention',
          'whether the change reached the later queries differed across seeds'),
         ('S', 'the queries changed but the centred-score change was below the threshold',
          'whether the query change reached the centred scores differed across seeds'),
         ('Z', 'the relative-score change weakened in the attention output',
          'whether the score change reached the attention output differed across seeds'),
         ('P', 'the attention-output change weakened in the forecast',
          'whether the attention-output change reached the forecast differed across seeds'))
END = {'no clear difference': 'the forecast changed without a clear error difference (access without a clear MSE effect)',
       'worse': 'the forecast changed and the error rose: the trained F depends on it (dependence, not utility)',
       'better': 'the forecast changed and the error fell: the learned prefix state / content may interfere'}
FR_READ = {'worse': 'the trained F depends on the boundary state; the separately trained FR is better (stored F - FR +2.19 %)',
           'better': 'in this F the boundary state may have increased the error',
           'no clear difference': 'the fixed-weight removal effect is unclear; the stored FR advantage stands',
           'withheld': 'fixed-weight effect withheld'}


def chain_label(stages, mse_v):
    """Codex AZ P1-4: the first stage that is not 'reached' decides the sentence; mixed never yields a 'reached' sentence; the MSE
    verdict is kept beside (independent); S negligible with Z reached is flagged (no softmax: a common score shift moves Z)."""
    if mse_v == 'withheld' or 'withheld' in stages.values():
        return 'withheld (threshold boundary: ' + ', '.join([k for k, v in stages.items() if v == 'withheld'] + (['MSE'] if mse_v == 'withheld' else [])) + ')'
    for k, neg, mix in CHAIN:
        if stages[k] == 'negligible':
            lab = neg
            break
        if stages[k] == 'mixed':
            lab = mix
            break
    else:
        return END[mse_v]
    lab += f'; MSE verdict (independent): {mse_v}'
    if stages['S'] == 'negligible' and stages['Z'] == 'reached':
        lab += '; flag: Z changed although the centred-score change was below the threshold (common score shift; no softmax)'
    return lab


def read_a(rows):
    """registered part-A readings on F (3 seeds); L and FC: the same numbers, report only; F Rd_naive: numbers only."""
    out = {}
    for name in ('F', 'L', 'FC'):
        rs = {r['seed']: r for r in rows if r['name'] == name}
        if sorted(rs) != sorted(SEEDS3) or len([r for r in rows if r['name'] == name]) != 3:
            stop(f'part A {name}: seeds {sorted(rs)}')
        groups = {'Rd': ('Rd',), 'Rs': ('Rs',), 'Rds': ('Rds',)}
        if name != 'FC':
            groups.update({'blank': ('blank',), 'donor': ('donor0', 'donor1', 'donor2'), 'shuffle': ('shuf0', 'shuf1', 'shuf2')})
        if name == 'F':
            groups['Rd_naive'] = ('Rd_naive',)
        res = {}
        for g, cs in groups.items():
            per = []
            st = {k: [] for k in ('Q', 'S', 'Snc', 'Z', 'P')}
            for sd in SEEDS3:
                c0 = rs[sd]['conds']
                m0 = c0['orig']['P']['mse']
                per.append(float(np.mean([100. * (c0[c]['P']['mse'] / m0 - 1.) for c in cs])))
                st['Q'].append(float(np.mean([c0[c]['S']['qrel'] for c in cs])))
                st['S'].append(float(np.mean([c0[c]['S']['cen'] for c in cs])))
                st['Snc'].append(float(np.mean([c0[c]['Snc']['cen'] for c in cs])))
                st['Z'].append(float(np.mean([c0[c]['S']['zrel'] for c in cs])))
                st['P'].append(float(np.mean([c0[c]['P']['frel'] for c in cs])))
            if g == 'Rd_naive':                                       # report only: numbers, no verdict, no label (coordinator 12-23)
                res[g] = dict(report_only=True, r_per_seed=per, R=float(np.mean(per)), stage_values=st)
                continue
            v, mu = verdict(per, 1.0, 3)
            mse_v = {'pos': 'worse', 'neg': 'better', 'ncd': 'no clear difference', 'withheld': 'withheld'}[v]
            stages = {k: stage(x) for k, x in st.items() if k != 'Snc'}
            res[g] = dict(r_per_seed=per, R=mu, mse_verdict=mse_v, stages=stages, stage_values=st, label=chain_label(stages, mse_v),
                          primary=(name == 'F'))
        if name == 'F':
            res['Rds']['vs_retrained_FR'] = FR_READ[res['Rds']['mse_verdict']]
            res['Rd_minus_Rs'] = [a - b for a, b in zip(res['Rd']['r_per_seed'], res['Rs']['r_per_seed'])]
        out[name] = res
    return out


def drops(rows, task, cond):
    """per key: MIT-BIH macro-F1 drop in %p (base - cond, positive = worse; the stored F1 rule); ETT MSE rise in % against the common
    base (positive = worse). D = drop_a - drop_b is a difference of rises against the same base, not the ratio of the two MSEs."""
    out = []
    for r in rows:
        c = r['conds']
        if task == 'mb':
            out.append(-c[cond]['P']['df1_main'])
        else:
            out.append(100. * (c[cond]['P']['mse'] / c['base']['P']['mse'] - 1.))
    return out


DIR = {'B1': ('larger relative loss when the slow branch (tau 32) is removed', 'larger relative loss when the fast branch (tau 4) is removed'),
       'B2': ('larger relative loss for tau 32 than for a random single-branch removal',
              'larger relative loss for a random single-branch removal than for tau 32'),
       'B3': ('larger relative loss when the slow branch is removed (RMS-matched)', 'larger relative loss when the fast branch is removed (RMS-matched)'),
       'B4': ('larger relative loss when the slow branch carry is removed', 'larger relative loss when the fast branch carry is removed'),
       'B5': ('larger relative loss when the slow branch carry is removed (RMS-matched)',
              'larger relative loss when the fast branch carry is removed (RMS-matched)')}


def gain_label(v1, v3):
    """Codex AZ P2-6: five outcomes; a weakening after matching is compatible with a gain effect, the cause is not identified"""
    if 'withheld' in (v1, v3):
        return 'withheld'
    if v1 != 'ncd' and v3 == v1:
        return 'maintained after RMS matching'
    if v1 != 'ncd' and v3 == 'ncd':
        return 'shown under full suppression, unclear after RMS matching (compatible with an effect of the removed signal size; cause not identified)'
    if v1 != 'ncd' and v3 != 'ncd':
        return 'direction reversed after RMS matching'
    if v3 != 'ncd':
        return 'only after RMS matching'
    return 'unclear under full suppression and after RMS matching'


def read_b(rows_mb, rows_ett):
    out = {}
    order = {mkey(k[0], k[1]): i for i, k in enumerate(all_keys()) if k[0] != 'A'}
    fams = [('mb_off', [r for r in rows_mb if r['key'][0] == 0], 'mb', 0.5, 4, 5),
            ('mb_on', [r for r in rows_mb if r['key'][0] == 1], 'mb', 0.5, 4, 5),
            ('ett', rows_ett, 'ett', 1.0, 8, 12)]
    for fam, rows, task, thr, need_n, n in fams:
        keys_ = [mkey(task, r['key']) for r in rows]
        want = sorted((k for k in order if k.startswith(task + '|') and (task == 'ett' or k.split('|')[1] == ('0' if fam == 'mb_off' else '1'))),
                      key=order.get)
        if sorted(keys_, key=order.get) != want or len(rows) != n:
            stop(f'part B {fam}: keys {sorted(keys_)} vs {want}')
        rows = sorted(rows, key=lambda r: order[mkey(task, r['key'])])
        keys_ = [r['key'] for r in rows]
        rand = [float(np.mean(x)) for x in zip(*[drops(rows, task, f'rand{i}') for i in range(NRAND)])]
        pairs = {'B1': (drops(rows, task, 'full32'), drops(rows, task, 'full4'), 'full32 - full4'),
                 'B2': (drops(rows, task, 'full32'), rand, 'full32 - mean(rand0..4)'),
                 'B3': (drops(rows, task, 'mfull32'), drops(rows, task, 'mfull4'), 'mfull32 - mfull4'),
                 'B4': (drops(rows, task, 'carry32'), drops(rows, task, 'carry4'), 'carry32 - carry4'),
                 'B5': (drops(rows, task, 'mcarry32'), drops(rows, task, 'mcarry4'), 'mcarry32 - mcarry4 (report only)')}
        res = {}
        for k, (a, b, what) in pairs.items():
            dx = [x - y for x, y in zip(a, b)]
            v, mu = verdict(dx, thr, need_n)
            res[k] = dict(what=what, per=[dict(key=kk, D=x, drop_a=xa, drop_b=xb) for kk, x, xa, xb in zip(keys_, dx, a, b)], mean=mu, code=v,
                          verdict={'pos': DIR[k][0], 'neg': DIR[k][1], 'ncd': 'no clear difference', 'withheld': 'withheld'}[v],
                          report_only=(k == 'B5'))
        res['gain_label'] = gain_label(res['B1']['code'], res['B3']['code'])
        rel = {}
        for cond in CONDS_B[1:]:
            v, mu = verdict(drops(rows, task, cond), thr, need_n)
            rel[cond] = dict(mean=mu, verdict={'pos': 'relies (worse when removed)', 'neg': 'better when removed', 'ncd': 'no clear difference',
                                               'withheld': 'withheld'}[v])
        res['per_condition'] = rel
        res['report'] = dict(
            removed_over_a={c: np.mean([[x['removed_over_a'] for x in r['conds'][c]['rec']] for r in rows], 0).tolist() for c in CONDS_B[1:]},
            silent_sub_base=np.mean([[f['silent'] for f in r['conds']['base']['fire_sub']] for r in rows], 0).tolist(),
            full_rms_over_a=np.mean([[f['full_rms_over_a'] for f in r['fracs']] for r in rows], 0).tolist(),
            win_share=np.mean([[x['win_share'] for x in r['desc']] for r in rows], 0).tolist(),
            win_share_init=np.mean([[x['win_share'] for x in r['desc_init']] for r in rows], 0).tolist(),
            h_fit_resid_median=np.mean([[x['h_fit_resid_median'] for x in r['desc']] for r in rows], 0).tolist(),
            h_fit_resid_median_init=np.mean([[x['h_fit_resid_median'] for x in r['desc_init']] for r in rows], 0).tolist())
        out[fam] = res
    return out


def summarize(paths_a, paths_b, out, man=None, reg=None, verify_files=True):
    """fail-closed: strict JSON (duplicate keys stop), every row checked (check_row), exactly the 9 + 22 registered keys, one eval
    commit = the registration tag, checkpoint files re-hashed (verify_files); the decision file is never overwritten."""
    man = man or load_manifest()
    if reg is None:
        reg = reg_sha()
        if reg is None:
            stop(f'registration tag {REG_TAG} not found')
    ra, rb = loads_rows(paths_a), loads_rows(paths_b)
    seen = []
    for r in ra + rb:
        seen.append(check_row(r, man, reg))
    if any(r['part'] != 'A' for r in ra) or any(r['part'] != 'B' for r in rb):
        stop('part A / B files mixed')
    want = [(k[0], k[1:] if k[0] == 'A' else k[1]) for k in all_keys()]
    if sorted(map(str, seen)) != sorted(map(str, want)) or len(seen) != len(want):
        stop(f'rows {len(seen)}: missing / duplicate / unexpected keys {sorted(set(map(str, seen)) ^ set(map(str, want)))}')
    if verify_files:
        check_files(man)
    dec = dict(A=read_a(ra), B=read_b([r for r in rb if r['task'] == 'mb'], [r for r in rb if r['task'] == 'ett']), eval_sha=reg,
               manifest_sha256=Q.file_sha(MANIFEST) if os.path.isfile(MANIFEST) else None)
    if out is not None:
        with open(out, 'x') as fh:
            fh.write(json.dumps(dec, indent=1, allow_nan=False) + '\n')
    return dec


# ------------------------------------------------------------------------------------------------------------------- runs
def run_part(part, shard, nshard):
    reg = require_registered()
    man = load_manifest()
    ks = [k for k in all_keys() if (k[0] == 'A') == (part == 'A')][shard::nshard]
    outd = OUT[part]
    os.makedirs(outd, exist_ok=True)
    path = os.path.join(outd, f'{part}_shard{shard}of{nshard}.jsonl')
    with open(path, 'x') as fh:                                       # a re-run never appends to an earlier shard (Codex AZ P2-10)
        for k in ks:
            try:
                row = one_a(k[1], k[2], man=man) if part == 'A' else one_b(k[0], k[1], man=man)
                check_row(row, man, reg)
            except GateFail as e:
                with open(path + f'.FAILED-{mkey(k[0], k[1:] if k[0] == "A" else k[1]).replace("|", "_")}.json', 'x') as fd:
                    fd.write(dumps(skeleton(e.row, keep_values=False)) + '\n')
                raise
            fh.write(dumps(row) + '\n'); fh.flush()
            print(f'{k} done {row["time_s"]} s', flush=True)


def skeleton(x, keep_values=False, top=True):
    """the row with every number below 'conds' / 'fracs' / 'desc*' replaced by its type (smoke / e2e / diagnostic outputs: no
    metric value leaves the process); gates, shapes, counts and identity stay."""
    if isinstance(x, dict):
        return {k: (v if (top and k in ('gates', 'shapes', 'ckpt', 'part', 'name', 'seed', 'task', 'key', 'suite', 'mode', 'n', 'n_windows',
                                        'n_sub', 'time_s', 'smoke', 'eval_sha', 'backend', 'ckpt_sha', 'soma_init'))
                    else skeleton(v, keep_values, False)) for k, v in x.items()}
    if isinstance(x, list):
        return [skeleton(v, keep_values, False) for v in x]
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return x
    if isinstance(x, (int, float)):
        return x if keep_values else type(x).__name__
    return type(x).__name__


def smoke(outp, which):
    """gates only (every condition runs, on the 32-window subset; no metric value is written or printed)"""
    man = load_manifest()
    torch.cuda.reset_peak_memory_stats()
    with open(outp, 'x') as fh:
        for kind, key in which:
            r = one_a(*key, mode='smoke', man=man) if kind == 'A' else one_b(kind, key, mode='smoke', man=man)
            check_row(r, man, None, smoke_ok=True)
            fh.write(dumps(skeleton(r)) + '\n')
            print(dumps(dict(part=r['part'], key=[kind] + list(key), gates=r['gates'], shapes=r['shapes'], time_s=r['time_s'])), flush=True)
    print(f'peak_mem_GB {torch.cuda.max_memory_allocated() / 2 ** 30:.2f}')


def e2e(outp):
    """Codex AZ P1-1 path check on real checkpoints: A F 42 with orig + Rd and B ETT ETTh1 H96 42 with base, full subset and whole
    test; gates, shapes, row structure and timing only (the metric values stay in memory)."""
    man = load_manifest()
    torch.cuda.reset_peak_memory_stats()
    with open(outp, 'x') as fh:
        for kind, key, conds in (('A', ('F', 42), ('orig', 'Rd')), ('ett', ('ETTh1', 96, 42), ('base',))):
            r = one_a(*key, mode='e2e', conds=conds, man=man) if kind == 'A' else one_b(kind, key, mode='e2e', conds=conds, man=man)
            check_row(r, man, None, conds=conds, smoke_ok=True)
            fh.write(dumps(skeleton(r)) + '\n')
            print(dumps(dict(part=r['part'], key=[kind] + list(key), conds=list(r['conds']), gates=r['gates'], shapes=r['shapes'],
                             P_fields=sorted(next(iter(r['conds'].values()))['P']), time_s=r['time_s'])), flush=True)
    print(f'peak_mem_GB {torch.cuda.max_memory_allocated() / 2 ** 30:.2f}')


SMOKE_KEYS = (('A', ('F', 42)), ('A', ('L', 42)), ('A', ('FC', 42)), ('mb', (0, 42)), ('mb', (1, 42)), ('ett', ('ETTh1', 96, 42)),
              ('ett', ('ETTm1', 720, 42)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--make-manifest', action='store_true', help='one-off before registration: write qa26_ckpt_manifest.json')
    ap.add_argument('--smoke', default=None, help='output jsonl: gates only on the 7 smoke checkpoints (32-window subset)')
    ap.add_argument('--e2e', default=None, help='output jsonl: A F 42 orig + Rd and B ETTh1 H96 42 base on the whole test, gates only')
    ap.add_argument('--part', choices=('A', 'B'))
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshard', type=int, default=1)
    ap.add_argument('--summarize', default=None, help='output decision json; reads every part-A / part-B shard file')
    a = ap.parse_args()
    if a.make_manifest:
        print(f'{len(make_manifest())} checkpoints -> {MANIFEST}')
    elif a.smoke:
        smoke(a.smoke, SMOKE_KEYS)
    elif a.e2e:
        e2e(a.e2e)
    elif a.part:
        if not (0 <= a.shard < a.nshard):
            ap.error('shard')
        run_part(a.part, a.shard, a.nshard)
    elif a.summarize:
        require_registered()
        pa = sorted(glob.glob(os.path.join(OUT['A'], 'A_shard*of*.jsonl')))
        pb = sorted(glob.glob(os.path.join(OUT['B'], 'B_shard*of*.jsonl')))
        if glob.glob(os.path.join(OUT['A'], '*.FAILED-*')) + glob.glob(os.path.join(OUT['B'], '*.FAILED-*')):
            stop('diagnostic (failed) rows present')
        dec = summarize(pa, pb, a.summarize)
        print(json.dumps(dec, indent=1, allow_nan=False)[:4000])
    else:
        ap.error('--make-manifest | --smoke <out> | --e2e <out> | --part A|B | --summarize <out>')


if __name__ == '__main__':
    main()
